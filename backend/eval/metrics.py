"""Retrieval metrics (pure functions; hand-checkable).

Definitions (A = answerable queries; ranks are 1-based over the list actually returned):
* Hit@K             fraction of A with >= 1 relevant chunk in the top K.
* MRR@D             mean over A of 1 / rank of the first relevant chunk within the
                    returned list (requested depth D); 0 when none is returned.
* Coverage@K        per query, fraction of expected evidence items matched by the top K;
                    reported as the mean over A, plus FullCoverage@K = fraction of A whose
                    items are all matched.
* Scope adherence   fraction of returned chunks (over all queries) inside the requested
                    scope; must be 1.0.
* HardNegAbove      among answerable queries that declare hard negatives, the fraction
                    where a hard-negative chunk is ranked above the first relevant chunk
                    (or a hard negative is returned and no relevant chunk is).
* Percentiles       nearest-rank method: the ceil(p/100 * n)-th smallest value.
Unanswerable queries are excluded from Hit/MRR/Coverage; only their rank-1 distance is
reported (no accuracy without a calibrated threshold).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryOutcome:
    query_id: str
    category: str
    answerable: bool
    requested_depth: int
    returned_depth: int
    # For each expected evidence item: 1-based ranks of matching chunks (may be empty).
    item_ranks: tuple[tuple[int, ...], ...]
    rank1_distance: float | None
    out_of_scope_results: int
    has_hard_negatives: bool = False
    first_hard_negative_rank: int | None = None


def first_relevant_rank(o: QueryOutcome) -> int | None:
    ranks = [r for item in o.item_ranks for r in item]
    return min(ranks) if ranks else None


def hit_at_k(outcomes: Sequence[QueryOutcome], k: int) -> float | None:
    answerable = [o for o in outcomes if o.answerable]
    if not answerable:
        return None
    hits = 0
    for o in answerable:
        first = first_relevant_rank(o)
        hits += first is not None and first <= k
    return hits / len(answerable)


def mrr(outcomes: Sequence[QueryOutcome]) -> float | None:
    answerable = [o for o in outcomes if o.answerable]
    if not answerable:
        return None
    total = 0.0
    for o in answerable:
        first = first_relevant_rank(o)
        total += 0.0 if first is None else 1.0 / first
    return total / len(answerable)


def coverage(o: QueryOutcome, k: int) -> float:
    if not o.item_ranks:
        return 0.0
    covered = sum(1 for ranks in o.item_ranks if any(r <= k for r in ranks))
    return covered / len(o.item_ranks)


def mean_coverage_at_k(outcomes: Sequence[QueryOutcome], k: int) -> float | None:
    answerable = [o for o in outcomes if o.answerable]
    if not answerable:
        return None
    return sum(coverage(o, k) for o in answerable) / len(answerable)


def full_coverage_at_k(outcomes: Sequence[QueryOutcome], k: int) -> float | None:
    answerable = [o for o in outcomes if o.answerable]
    if not answerable:
        return None
    return sum(1 for o in answerable if coverage(o, k) == 1.0) / len(answerable)


def scope_adherence(outcomes: Sequence[QueryOutcome]) -> float | None:
    returned = sum(o.returned_depth for o in outcomes)
    if returned == 0:
        return None
    leaked = sum(o.out_of_scope_results for o in outcomes)
    return (returned - leaked) / returned


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0 < p <= 100:
        raise ValueError("p must be in (0, 100]")
    ordered = sorted(values)
    index = math.ceil(p / 100 * len(ordered)) - 1
    return ordered[max(0, index)]


def distribution(values: Sequence[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    return {
        "n": len(values),
        "min": min(values),
        "q1": percentile(values, 25),
        "median": percentile(values, 50),
        "q3": percentile(values, 75),
        "max": max(values),
    }


def latency_summary(values_ms: Sequence[float]) -> dict[str, float | int] | None:
    if not values_ms:
        return None
    return {
        "n": len(values_ms),
        "p50": percentile(values_ms, 50),
        "p95": percentile(values_ms, 95),
        "max": max(values_ms),
    }


def hard_negative_outranks(outcomes: Sequence[QueryOutcome]) -> float | None:
    eligible = [o for o in outcomes if o.answerable and o.has_hard_negatives]
    if not eligible:
        return None
    bad = 0
    for o in eligible:
        hn, first = o.first_hard_negative_rank, first_relevant_rank(o)
        if hn is not None and (first is None or hn < first):
            bad += 1
    return bad / len(eligible)
