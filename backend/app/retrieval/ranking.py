"""Candidate validation, deterministic ranking and retrieval diagnostics (pure functions).

Ranking key: ``(distance, document_id, chunk_index)`` on the raw, full-precision cosine
distance. The secondary keys only order exactly equal distances. No rounding happens here.

Diagnostics (see docs/architecture.md, "Retrieval diagnostics"):
    X = min(depth, eligible) ; R = min(eligible, 2 * depth) ; C = candidates returned
    truncated = (n + F) < X
    truncation_causes        established by examining candidates (I, N)
    truncation_limitations   observed constraints on the candidate set; their effect on
                             the result is NOT determined (C < R ; C == R < eligible)
    warnings                 observations, independent of truncation
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.stores.vector_store import RawHit

CANDIDATE_FACTOR = 2
DISTANCE_EPSILON = 1e-6
_CHUNK_ID = re.compile(r"^([0-9a-f]{64}):(0|[1-9][0-9]*)$")

WARNING_ORDER = ("store_under_returned", "inconsistent_vectors", "documents_no_longer_ready")


@dataclass(frozen=True)
class Evidence:
    chunk_id: str
    document_id: str
    chunk_index: int
    filename: str
    page: int | None
    char_start: int
    char_end: int
    text: str
    distance: float


@dataclass(frozen=True)
class Rejected:
    chunk_id: str
    document_id: str | None
    reason: str
    out_of_scope: bool = False


def candidates_to_request(eligible: int, depth: int) -> int:
    return min(eligible, CANDIDATE_FACTOR * depth)


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_hit(hit: RawHit, scope_chunk_counts: Mapping[str, int]) -> Evidence | Rejected:
    """Check one Chroma candidate against the registry-derived scope. Never raises."""
    raw_id = hit.id if isinstance(hit.id, str) else repr(hit.id)
    m = _CHUNK_ID.fullmatch(raw_id) if isinstance(hit.id, str) else None
    if m is None:
        return Rejected(raw_id, None, "malformed_id")
    doc_id, index = m.group(1), int(m.group(2))
    meta = hit.metadata
    meta_doc = meta.get("document_id") if isinstance(meta, Mapping) else None
    if doc_id not in scope_chunk_counts:
        if isinstance(meta_doc, str) and meta_doc in scope_chunk_counts:
            # Filter matched on in-scope metadata but the id names another document:
            # an integrity fault of the in-scope document's vectors.
            return Rejected(raw_id, meta_doc, "document_id_mismatch")
        return Rejected(raw_id, doc_id, "out_of_scope", out_of_scope=True)
    if not isinstance(meta, Mapping):
        return Rejected(raw_id, doc_id, "missing_metadata")
    if meta.get("document_id") != doc_id:
        return Rejected(raw_id, doc_id, "document_id_mismatch")
    if not _is_int(meta.get("chunk_index")) or meta["chunk_index"] != index:
        return Rejected(raw_id, doc_id, "chunk_index_mismatch")
    if index >= scope_chunk_counts[doc_id]:
        return Rejected(raw_id, doc_id, "chunk_index_out_of_range")
    if not isinstance(hit.text, str) or not hit.text:
        return Rejected(raw_id, doc_id, "missing_text")
    start, end = meta.get("char_start"), meta.get("char_end")
    if not (_is_int(start) and _is_int(end)) or not (0 <= start < end):
        return Rejected(raw_id, doc_id, "invalid_offsets")
    if end - start != len(hit.text):
        return Rejected(raw_id, doc_id, "offset_text_length_mismatch")
    page = meta.get("page")
    if page is not None and (not _is_int(page) or page < 1):
        return Rejected(raw_id, doc_id, "invalid_page")
    filename = meta.get("filename")
    if not isinstance(filename, str) or not filename:
        return Rejected(raw_id, doc_id, "missing_filename")
    d = hit.distance
    if (
        not isinstance(d, (int, float))
        or isinstance(d, bool)
        or not math.isfinite(d)
        or not (-DISTANCE_EPSILON <= d <= 2 + DISTANCE_EPSILON)
    ):
        return Rejected(raw_id, doc_id, "invalid_distance")
    return Evidence(
        chunk_id=raw_id,
        document_id=doc_id,
        chunk_index=index,
        filename=filename,
        page=page,
        char_start=start,
        char_end=end,
        text=hit.text,
        distance=float(d),
    )


def rank(evidence: Sequence[Evidence]) -> list[Evidence]:
    """Full-precision deterministic order; never rounds."""
    return sorted(evidence, key=lambda e: (e.distance, e.document_id, e.chunk_index))


@dataclass(frozen=True)
class Diagnostics:
    depth: int
    eligible_chunk_count: int
    expected_count: int
    candidates_requested: int
    candidates_returned: int
    dropped_invalid: int
    dropped_not_ready: int
    filtered_by_distance: int
    returned_count: int
    inconsistent_document_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    truncated: bool = False
    truncation_causes: list[str] = field(default_factory=list)
    truncation_limitations: list[str] = field(default_factory=list)


def compute_diagnostics(
    *,
    depth: int,
    eligible: int,
    candidates_requested: int,
    candidates_returned: int,
    dropped_invalid: int,
    dropped_not_ready: int,
    filtered_by_distance: int,
    inconsistent_document_ids: Sequence[str] = (),
) -> Diagnostics:
    d, e, r, c = depth, eligible, candidates_requested, candidates_returned
    i, n_drop, f = dropped_invalid, dropped_not_ready, filtered_by_distance
    if min(d, e, r, c, i, n_drop, f) < 0 or c > r or r > e or i + n_drop + f > c:
        raise ValueError("inconsistent retrieval counts")
    expected = min(d, e)
    valid = c - i - n_drop - f
    returned = min(valid, d)

    warnings: list[str] = []
    if c < r:
        warnings.append("store_under_returned")
    if i > 0:
        warnings.append("inconsistent_vectors")
    if n_drop > 0:
        warnings.append("documents_no_longer_ready")

    truncated = (returned + f) < expected
    causes: list[str] = []
    limitations: list[str] = []
    if truncated:
        if i > 0:
            causes.append("integrity_dropped")
        if n_drop > 0:
            causes.append("documents_no_longer_ready")
        if c < r:
            limitations.append("store_under_returned")
        elif c == r and r < e:
            limitations.append("candidate_window_exhausted")

    return Diagnostics(
        depth=d,
        eligible_chunk_count=e,
        expected_count=expected,
        candidates_requested=r,
        candidates_returned=c,
        dropped_invalid=i,
        dropped_not_ready=n_drop,
        filtered_by_distance=f,
        returned_count=returned,
        inconsistent_document_ids=sorted(set(inconsistent_document_ids)),
        warnings=warnings,
        truncated=truncated,
        truncation_causes=causes,
        truncation_limitations=limitations,
    )
