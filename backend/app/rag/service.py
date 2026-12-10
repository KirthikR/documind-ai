"""Conversational RAG: one retrieval, at most one LLM call, server-side citations.

Flow: validate history -> retrieve (current question only) -> no LLM call when there is no
document or no result -> grounded prompt within budget -> chat completion -> status and
citations from server-side chunk metadata.

Citation validation establishes source provenance, not factual faithfulness.
Logs carry ids, counts, token usage and timings; never the question, history, sources or
answer text.
"""

import logging
import time
import uuid

from app.config import Settings
from app.ingestion.tokenizer import Tokenizer
from app.rag.citations import decide
from app.rag.prompt import CANARY, HistoryItem, build_messages, prepare_history
from app.rag.snippets import snippet_for_citation
from app.request_context import current_request_id
from app.retrieval.query import normalise_query
from app.retrieval.service import RetrievalService
from app.schemas.chat import (
    ChatContext,
    ChatModelInfo,
    ChatRequest,
    ChatResponse,
    ChatTimings,
    Citation,
)
from app.schemas.retrieval import RetrievalResult, RetrievedChunk
from app.services.chat import ChatProvider

logger = logging.getLogger(__name__)
SNIPPET_CHARS = 240


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 3)


def _citation(
    marker: int, chunk: RetrievedChunk, question: str = "", answer: str | None = None
) -> Citation:
    snippet = snippet_for_citation(chunk.text, question, answer, marker, SNIPPET_CHARS)
    return Citation(
        marker=marker,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page=chunk.page,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        snippet=snippet.text,
        snippet_offset=snippet.offset,
        distance=chunk.distance,
    )


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        retrieval: RetrievalService,
        provider: ChatProvider,
        tokenizer: Tokenizer,
    ) -> None:
        self.settings = settings
        self.retrieval = retrieval
        self.provider = provider
        self.tokenizer = tokenizer

    def chat(self, request: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        request_id = current_request_id() or uuid.uuid4().hex
        # Validate history before any provider call (no embedding cost on bad input).
        history = prepare_history(
            [HistoryItem(m.role, m.content) for m in request.history], self.settings
        )
        t0 = time.perf_counter()
        retrieved = self.retrieval.retrieve(
            request.question,
            document_ids=request.document_ids,
            depth=request.top_k or self.settings.chat_context_chunks,
        )
        retrieval_s = time.perf_counter() - t0

        if retrieved.status == "no_documents" or not retrieved.results:
            status = "no_documents" if retrieved.status == "no_documents" else "not_found"
            return self._respond(
                status, request_id, retrieved, None, [], 0, False, 0, 0, None,
                retrieval_s, 0.0, started, history_messages=len(history), llm_called=False,
            )  # fmt: skip

        question = normalise_query(request.question)  # already validated by retrieval
        prompt = build_messages(question, history, retrieved.results, self.settings, self.tokenizer)
        t1 = time.perf_counter()
        completion = self.provider.complete(
            prompt.messages,
            max_tokens=self.settings.chat_max_tokens,
            temperature=self.settings.chat_temperature,
        )
        generation_s = time.perf_counter() - t1

        decision = decide(completion.text, len(prompt.sources), CANARY)
        citations = [
            _citation(n, prompt.sources[n - 1], question, decision.answer) for n in decision.markers
        ]
        return self._respond(
            decision.status,
            request_id,
            retrieved,
            decision.answer,
            citations,
            decision.invalid_count,
            completion.finish_reason == "length",
            len(prompt.sources),
            prompt.dropped_for_budget,
            completion.usage,
            retrieval_s,
            generation_s,
            started,
            history_messages=len(history),
            llm_called=True,
            prompt_tokens_estimate=prompt.prompt_tokens,
        )

    def _respond(
        self,
        status: str,
        request_id: str,
        retrieved: RetrievalResult,
        answer: str | None,
        citations: list[Citation],
        invalid: int,
        truncated: bool,
        sources_used: int,
        dropped: int,
        usage: dict[str, float] | None,
        retrieval_s: float,
        generation_s: float,
        started: float,
        *,
        history_messages: int,
        llm_called: bool,
        prompt_tokens_estimate: int | None = None,
    ) -> ChatResponse:
        response = ChatResponse(
            status=status,  # type: ignore[arg-type]
            request_id=request_id,
            answer=answer,
            citations=citations,
            invalid_citation_count=invalid,
            truncated=truncated,
            context=ChatContext(
                sources_used=sources_used,
                sources_dropped_for_budget=dropped,
                searched_document_count=retrieved.searched_document_count,
            ),
            retrieval_diagnostics=retrieved.diagnostics,
            model=ChatModelInfo(provider=self.provider.provider, model=self.provider.model),
            usage=usage,
            timings_ms=ChatTimings(
                retrieval=_ms(retrieval_s),
                generation=_ms(generation_s),
                total=_ms(time.perf_counter() - started),
            ),
        )
        logger.info(
            "chat completed",
            extra={
                "status": status,
                "llm_called": llm_called,
                "history_messages": history_messages,
                "sources_used": sources_used,
                "sources_dropped_for_budget": dropped,
                "citations": len(citations),
                "invalid_citation_count": invalid,
                "truncated": truncated,
                "prompt_tokens_estimate": prompt_tokens_estimate,
                "usage": usage,
                "retrieval_ms": response.timings_ms.retrieval,
                "generation_ms": response.timings_ms.generation,
                "total_ms": response.timings_ms.total,
            },
        )
        return response
