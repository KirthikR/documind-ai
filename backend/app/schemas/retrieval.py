from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import PUBLIC_MAX_TOP_K

RetrievalWarning = Literal[
    "store_under_returned", "inconsistent_vectors", "documents_no_longer_ready"
]
TruncationCause = Literal["integrity_dropped", "documents_no_longer_ready"]
TruncationLimitation = Literal["store_under_returned", "candidate_window_exhausted"]


class RetrievalRequest(BaseModel):
    """Public API request. ``top_k`` is capped at the public limit (20)."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(max_length=100_000)  # hard transport bound; real limits in service
    document_ids: list[str] | None = Field(default=None, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=PUBLIC_MAX_TOP_K)


class RetrievedChunk(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    distance: float  # raw cosine distance, full precision; lower = closer


class RetrievalDiagnostics(BaseModel):
    depth: int
    eligible_chunk_count: int
    expected_count: int
    candidates_requested: int
    candidates_returned: int
    dropped_invalid: int
    dropped_not_ready: int
    filtered_by_distance: int
    inconsistent_document_ids: list[str]
    warnings: list[RetrievalWarning]
    truncated: bool
    # Established by examining candidates; [] when not truncated.
    truncation_causes: list[TruncationCause]
    # Observed limits of the candidate set whose effect is not determined; [] when not truncated.
    truncation_limitations: list[TruncationLimitation]


class RetrievalTimings(BaseModel):
    embed: float
    search: float
    total: float


class RetrievalResult(BaseModel):
    status: Literal["ok", "no_documents", "no_results"]
    request_id: str
    distance_metric: Literal["cosine"] = "cosine"
    max_distance_applied: float | None
    searched_document_count: int
    results: list[RetrievedChunk]
    diagnostics: RetrievalDiagnostics
    timings_ms: RetrievalTimings
