"""Retrieval: question -> validated, ranked evidence from ready documents only.

Policy (docs/architecture.md, "Registry vs Chroma"):
* The SQLite registry decides eligibility; Chroma only supplies candidates.
* Every candidate is re-validated against the registry-derived scope; invalid evidence
  is never returned. Readiness is re-read after the search.
* Read requests never change document state.
* Retrieval does not verify complete index integrity (missing vectors can be masked by
  other candidates); it guarantees only that every returned chunk is valid.

Logs carry ids, counts, diagnostics, the rank-1 distance and timings; never the question
or chunk text.
"""

import logging
import re
import time
import uuid
from collections.abc import Sequence
from typing import Protocol

from app.config import Settings
from app.errors import (
    DocumentNotFound,
    DocumentNotReady,
    EmbeddingError,
    InvalidQuery,
    VectorStoreUnavailable,
)
from app.ingestion.tokenizer import Tokenizer
from app.request_context import current_request_id
from app.retrieval.query import validate_query
from app.retrieval.ranking import (
    Evidence,
    Rejected,
    candidates_to_request,
    compute_diagnostics,
    rank,
    validate_hit,
)
from app.schemas.retrieval import (
    RetrievalDiagnostics,
    RetrievalResult,
    RetrievalTimings,
    RetrievedChunk,
)
from app.services.embeddings import Embedder
from app.stores.registry import DocumentStatus, SQLiteRegistry
from app.stores.vector_store import RawHit

logger = logging.getLogger(__name__)
_DOC_ID = re.compile(r"^[0-9a-f]{64}$")


class CandidateStore(Protocol):
    def query(
        self, embedding: Sequence[float], document_ids: Sequence[str], n_results: int
    ) -> list[RawHit]: ...


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 3)


class RetrievalService:
    def __init__(
        self,
        *,
        settings: Settings,
        registry: SQLiteRegistry,
        vector_store: CandidateStore,
        embedder: Embedder,
        tokenizer: Tokenizer,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.vector_store = vector_store
        self.embedder = embedder
        self.tokenizer = tokenizer

    # ------------------------------------------------------------------ scope
    def _resolve_scope(self, document_ids: Sequence[str] | None) -> dict[str, int]:
        """Registry-validated ``{document_id: chunk_count}`` of ready documents."""
        if document_ids is None:
            return self.registry.ready_chunk_counts()
        if len(document_ids) > self.settings.retrieval_max_document_ids:
            raise InvalidQuery(
                f"At most {self.settings.retrieval_max_document_ids} document ids are allowed"
            )
        ids = sorted(set(document_ids))
        for doc_id in ids:
            if not isinstance(doc_id, str) or not _DOC_ID.fullmatch(doc_id):
                raise InvalidQuery("Document ids must be 64-character lowercase hex strings")
        if not ids:
            raise InvalidQuery("document_ids must not be empty when provided")
        statuses = self.registry.statuses(ids)
        scope: dict[str, int] = {}
        for doc_id in ids:
            entry = statuses.get(doc_id)
            if entry is None:
                raise DocumentNotFound(document_id=doc_id)
            status, chunk_count = entry
            if status is not DocumentStatus.READY:
                raise DocumentNotReady(document_id=doc_id)
            scope[doc_id] = int(chunk_count or 0)
        return scope

    # ------------------------------------------------------------------ main entry
    def retrieve(
        self,
        question: str,
        *,
        document_ids: Sequence[str] | None = None,
        depth: int | None = None,
    ) -> RetrievalResult:
        """Retrieve up to ``depth`` chunks.

        The public API passes ``depth = top_k`` (<= 20). Internal callers (evaluation)
        may pass up to ``RETRIEVAL_MAX_DEPTH``; this is not reachable over HTTP.
        """
        started = time.perf_counter()
        depth = self.settings.retrieval_top_k if depth is None else depth
        if not 1 <= depth <= self.settings.retrieval_max_depth:
            raise ValueError(f"depth must be within 1..{self.settings.retrieval_max_depth}")
        request_id = current_request_id() or uuid.uuid4().hex
        max_distance = self.settings.retrieval_max_distance

        q = validate_query(
            question,
            max_chars=self.settings.retrieval_max_query_chars,
            max_tokens=self.settings.retrieval_max_query_tokens,
            tokenizer=self.tokenizer,
        )
        scope = self._resolve_scope(document_ids)
        eligible = sum(scope.values())

        if eligible == 0:
            diag = compute_diagnostics(
                depth=depth,
                eligible=0,
                candidates_requested=0,
                candidates_returned=0,
                dropped_invalid=0,
                dropped_not_ready=0,
                filtered_by_distance=0,
            )
            result = self._result(
                "no_documents", request_id, max_distance, scope, [], diag, 0.0, 0.0, started
            )
            self._log(result, q)
            return result

        # Embed the query.
        t0 = time.perf_counter()
        query_vector = self.embedder.embed_query(q)
        embed_s = time.perf_counter() - t0
        if (
            not isinstance(query_vector, list)
            or len(query_vector) != self.settings.embedding_dimensions
        ):
            raise EmbeddingError(message="Query embedding had an unexpected shape")

        # Search.
        requested = candidates_to_request(eligible, depth)
        t1 = time.perf_counter()
        try:
            hits = self.vector_store.query(query_vector, sorted(scope), requested)
        except Exception as exc:
            logger.warning("retrieval search failed", extra={"error": type(exc).__name__})
            raise VectorStoreUnavailable() from exc
        search_s = time.perf_counter() - t1
        returned_candidates = len(hits)

        # Validate every candidate against the registry-derived scope.
        evidence: list[Evidence] = []
        rejected: list[Rejected] = []
        seen: set[str] = set()
        for hit in hits[:requested]:
            checked = validate_hit(hit, scope)
            if isinstance(checked, Evidence) and checked.chunk_id in seen:
                checked = Rejected(checked.chunk_id, checked.document_id, "duplicate_candidate")
            if isinstance(checked, Rejected):
                rejected.append(checked)
                self._log_rejection(checked)
                continue
            seen.add(checked.chunk_id)
            evidence.append(checked)
        if len(hits) > requested:  # a store must never return more than asked
            for hit in hits[requested:]:
                bad = Rejected(str(hit.id), None, "excess_candidate")
                rejected.append(bad)
                self._log_rejection(bad)
            returned_candidates = requested

        # Re-read readiness: documents may have left `ready` during the request.
        current = self.registry.statuses({e.document_id for e in evidence})
        still_ready = [
            e
            for e in evidence
            if current.get(e.document_id, (None, None))[0] is DocumentStatus.READY
        ]
        dropped_not_ready = len(evidence) - len(still_ready)

        # Optional configured distance threshold (unset by default).
        filtered = 0
        if max_distance is not None:
            kept = [e for e in still_ready if e.distance <= max_distance]
            filtered = len(still_ready) - len(kept)
            still_ready = kept

        ranked = rank(still_ready)[:depth]
        diag = compute_diagnostics(
            depth=depth,
            eligible=eligible,
            candidates_requested=requested,
            candidates_returned=returned_candidates,
            dropped_invalid=len(rejected),
            dropped_not_ready=dropped_not_ready,
            filtered_by_distance=filtered,
            inconsistent_document_ids=[r.document_id for r in rejected if r.document_id],
        )
        if "store_under_returned" in diag.warnings:
            logger.warning(
                "vector store returned fewer candidates than requested",
                extra={"requested": requested, "returned": returned_candidates},
            )
        status = "ok" if ranked else "no_results"
        result = self._result(
            status, request_id, max_distance, scope, ranked, diag, embed_s, search_s, started
        )
        self._log(result, q)
        return result

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _log_rejection(r: Rejected) -> None:
        extra = {"chunk_id": r.chunk_id, "document_id": r.document_id, "reason": r.reason}
        if r.out_of_scope:
            logger.error("retrieval candidate outside validated scope", extra=extra)
        else:
            logger.warning("retrieval candidate failed integrity check", extra=extra)

    @staticmethod
    def _result(
        status: str,
        request_id: str,
        max_distance: float | None,
        scope: dict[str, int],
        ranked: list[Evidence],
        diag,  # noqa: ANN001
        embed_s: float,
        search_s: float,
        started: float,
    ) -> RetrievalResult:
        return RetrievalResult(
            status=status,  # type: ignore[arg-type]
            request_id=request_id,
            max_distance_applied=max_distance,
            searched_document_count=len(scope),
            results=[
                RetrievedChunk(
                    rank=i + 1,
                    chunk_id=e.chunk_id,
                    document_id=e.document_id,
                    filename=e.filename,
                    page=e.page,
                    chunk_index=e.chunk_index,
                    char_start=e.char_start,
                    char_end=e.char_end,
                    text=e.text,
                    distance=e.distance,
                )
                for i, e in enumerate(ranked)
            ],
            diagnostics=RetrievalDiagnostics(
                depth=diag.depth,
                eligible_chunk_count=diag.eligible_chunk_count,
                expected_count=diag.expected_count,
                candidates_requested=diag.candidates_requested,
                candidates_returned=diag.candidates_returned,
                dropped_invalid=diag.dropped_invalid,
                dropped_not_ready=diag.dropped_not_ready,
                filtered_by_distance=diag.filtered_by_distance,
                inconsistent_document_ids=diag.inconsistent_document_ids,
                warnings=diag.warnings,
                truncated=diag.truncated,
                truncation_causes=diag.truncation_causes,
                truncation_limitations=diag.truncation_limitations,
            ),
            timings_ms=RetrievalTimings(
                embed=_ms(embed_s),
                search=_ms(search_s),
                total=_ms(time.perf_counter() - started),
            ),
        )

    def _log(self, result: RetrievalResult, question: str) -> None:
        d = result.diagnostics
        logger.info(
            "retrieval completed",
            extra={
                "status": result.status,
                "question_chars": len(question),
                "question_tokens": len(self.tokenizer.encode(question)),
                "depth": d.depth,
                "scope_documents": result.searched_document_count,
                "eligible_chunks": d.eligible_chunk_count,
                "results": len(result.results),
                "candidates_requested": d.candidates_requested,
                "candidates_returned": d.candidates_returned,
                "dropped_invalid": d.dropped_invalid,
                "dropped_not_ready": d.dropped_not_ready,
                "filtered_by_distance": d.filtered_by_distance,
                "truncated": d.truncated,
                "warnings": d.warnings,
                "rank1_distance": result.results[0].distance if result.results else None,
                "total_ms": result.timings_ms.total,
            },
        )
