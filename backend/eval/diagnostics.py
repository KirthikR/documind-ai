"""Repeat-stability diagnostics for the evaluation runner (evaluation-only code).

Purpose: when the same question is retrieved several times, decide whether any variation
originates in the QUERY EMBEDDING (the provider returned different vectors) or DOWNSTREAM
(identical vectors, different retrieval/ranking).

* ``RecordingEmbedder`` wraps the run's embedder and records every query vector, so each
  repeat's exact vector is known. Documents pass through untouched.
* Vectors are compared by a SHA-256 fingerprint of their IEEE-754 float64 bytes
  (bit-identity) and numerically (max absolute difference, cosine distance).
* Ranked lists are compared by chunk ids (order and set) and by raw distances.
* Output uses question ids, chunk ids and numbers only: never question or chunk text.
"""

import hashlib
import math
import struct
from collections.abc import Sequence

from app.services.embeddings import Embedder

ORIGIN_NONE = "none"
ORIGIN_EMBEDDING = "query_embedding"
ORIGIN_RETRIEVAL = "retrieval"
ORIGIN_UNKNOWN = "unknown"


class RecordingEmbedder:
    """Transparent proxy that records query vectors (one entry per ``embed_query`` call)."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self._pending: list[list[float]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        vector = self.inner.embed_query(text)
        self._pending.append(list(vector))
        return vector

    def take(self) -> list[list[float]]:
        """Vectors recorded since the last call (normally exactly one per retrieval)."""
        taken, self._pending = self._pending, []
        return taken


def fingerprint(vector: Sequence[float]) -> str:
    """SHA-256 (first 16 hex chars) of the vector's float64 little-endian bytes."""
    packed = struct.pack(f"<{len(vector)}d", *vector)
    return hashlib.sha256(packed).hexdigest()[:16]


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 1.0 - dot / (na * nb) if na and nb else float("nan")


def compare_vectors(vectors: Sequence[Sequence[float] | None]) -> dict:
    """Compare every repeat's query vector with the first repeat's."""
    present = [v for v in vectors if v is not None]
    fps = [fingerprint(v) if v is not None else None for v in vectors]
    if len(present) != len(vectors) or not present:
        return {
            "fingerprints": fps,
            "bit_identical": None,  # some repeat made no query embedding call
            "max_abs_diff_vs_first": None,
            "cosine_distance_vs_first": None,
            "dimensions": sorted({len(v) for v in present}),
        }
    first = present[0]
    same_dims = all(len(v) == len(first) for v in present)
    max_abs = [
        max((abs(x - y) for x, y in zip(first, v, strict=True)), default=0.0) if same_dims else None
        for v in present
    ]
    cos = [_cosine_distance(first, v) if same_dims else None for v in present]
    return {
        "fingerprints": fps,
        "bit_identical": len(set(fps)) == 1,
        "max_abs_diff_vs_first": max_abs,
        "cosine_distance_vs_first": cos,
        "dimensions": sorted({len(v) for v in present}),
    }


def compare_rankings(ranked: Sequence[Sequence[dict]]) -> dict:
    """Compare ranked lists ({chunk, distance, ...} dicts) across repeats against repeat 1."""
    first = ranked[0]
    first_ids = [r["chunk"] for r in first]
    first_dist = {r["chunk"]: r["distance"] for r in first}
    per_repeat = []
    for run in ranked:
        ids = [r["chunk"] for r in run]
        divergence = next(
            (i + 1 for i, (a, b) in enumerate(zip(first_ids, ids, strict=False)) if a != b),
            None if len(ids) == len(first_ids) else min(len(ids), len(first_ids)) + 1,
        )
        common = [r for r in run if r["chunk"] in first_dist]
        dist_diffs = [abs(r["distance"] - first_dist[r["chunk"]]) for r in common]
        per_repeat.append(
            {
                "ids_identical": ids == first_ids,
                "same_id_set": set(ids) == set(first_ids),
                "first_divergence_rank": divergence,
                "positions_changed": sum(1 for a, b in zip(first_ids, ids, strict=False) if a != b),
                "max_distance_diff_common_chunks": max(dist_diffs, default=0.0),
            }
        )
    return {
        "ids_identical_all": all(p["ids_identical"] for p in per_repeat),
        "distances_identical_all": all(
            p["max_distance_diff_common_chunks"] == 0.0 and p["same_id_set"] for p in per_repeat
        ),
        "per_repeat": per_repeat,
    }


def classify_origin(vector_cmp: dict, ranking_cmp: dict) -> str:
    """Where did repeat-to-repeat variation come from?

    none            identical vectors and identical rankings/distances
    query_embedding vectors differ between repeats (downstream may or may not differ)
    retrieval       bit-identical vectors but rankings or distances differ
    unknown         vectors were not captured for every repeat
    """
    if vector_cmp["bit_identical"] is None:
        return ORIGIN_UNKNOWN
    rankings_stable = ranking_cmp["ids_identical_all"] and ranking_cmp["distances_identical_all"]
    if not vector_cmp["bit_identical"]:
        return ORIGIN_EMBEDDING
    return ORIGIN_NONE if rankings_stable else ORIGIN_RETRIEVAL


def metric_variation(per_repeat: Sequence[dict]) -> dict:
    """``{metric: {"per_repeat": [...], "min", "max", "range"}}`` for numeric metrics."""
    out: dict[str, dict] = {}
    for key in per_repeat[0] if per_repeat else {}:
        values = [block.get(key) for block in per_repeat]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            out[key] = {
                "per_repeat": values,
                "min": min(values),
                "max": max(values),
                "range": max(values) - min(values),
            }
    return out


def summarise_stability(query_diags: Sequence[dict]) -> dict:
    origins = [d["origin"] for d in query_diags]
    unstable = [d for d in query_diags if d["origin"] != ORIGIN_NONE]
    return {
        "queries": len(query_diags),
        "origin_counts": {o: origins.count(o) for o in sorted(set(origins))},
        "queries_with_embedding_variation": [
            d["id"] for d in query_diags if d["origin"] == ORIGIN_EMBEDDING
        ],
        "queries_with_retrieval_variation": [
            d["id"] for d in query_diags if d["origin"] == ORIGIN_RETRIEVAL
        ],
        "queries_with_ranking_change": [
            d["id"] for d in query_diags if not d["rankings"]["ids_identical_all"]
        ],
        "max_abs_vector_diff_overall": max(
            (
                max(d["vectors"]["max_abs_diff_vs_first"] or [0.0])
                for d in unstable
                if d["vectors"]["max_abs_diff_vs_first"]
            ),
            default=0.0,
        ),
    }
