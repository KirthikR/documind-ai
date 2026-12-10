from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.retrieval import RetrievalDiagnostics


class HistoryMessage(BaseModel):
    """One prior message. ``system`` (or any other role) is rejected."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=100_000)  # transport bound; real limits in settings


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(max_length=100_000)  # transport bound; real limits in retrieval
    # Limits (count, per-message and total characters, token budget) come from settings
    # and are enforced with 422 invalid_history; this is only a transport bound.
    history: list[HistoryMessage] = Field(default_factory=list, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class Citation(BaseModel):
    """Built ONLY from server-side retrieved-chunk metadata; the model supplies the marker
    number and nothing else. Establishes source provenance, not factual faithfulness."""

    marker: int
    document_id: str
    filename: str
    page: int | None
    chunk_id: str
    chunk_index: int
    char_start: int
    char_end: int
    snippet: str
    # Start of ``snippet`` within the cited chunk's text: the snippet is always
    # chunk_text[snippet_offset : snippet_offset + len(snippet)].
    snippet_offset: int = 0
    distance: float


class ChatContext(BaseModel):
    sources_used: int
    sources_dropped_for_budget: int
    searched_document_count: int


class ChatModelInfo(BaseModel):
    provider: str
    model: str


class ChatTimings(BaseModel):
    retrieval: float
    generation: float
    total: float


class ChatResponse(BaseModel):
    status: Literal["answered", "not_found", "no_documents", "ungrounded"]
    request_id: str
    answer: str | None  # non-null only when status == "answered" (ungrounded is withheld)
    citations: list[Citation]  # non-empty only when status == "answered"
    invalid_citation_count: int
    truncated: bool  # the provider stopped at CHAT_MAX_TOKENS
    context: ChatContext
    retrieval_diagnostics: RetrievalDiagnostics
    model: ChatModelInfo
    usage: dict[str, float] | None
    timings_ms: ChatTimings
