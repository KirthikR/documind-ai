"""Hand-computed checks for the evaluation metrics."""

import pytest

from eval.dataset import ExpectedItem, chunk_matches, collapse_ws
from eval.metrics import (
    QueryOutcome,
    coverage,
    distribution,
    first_relevant_rank,
    full_coverage_at_k,
    hard_negative_outranks,
    hit_at_k,
    latency_summary,
    mean_coverage_at_k,
    mrr,
    percentile,
    scope_adherence,
)


def oc(qid: str, item_ranks, answerable=True, returned=5, oos=0, depth=20) -> QueryOutcome:  # noqa: ANN001
    return QueryOutcome(
        query_id=qid,
        category="single",
        answerable=answerable,
        requested_depth=depth,
        returned_depth=returned,
        item_ranks=tuple(tuple(r) for r in item_ranks),
        rank1_distance=0.4,
        out_of_scope_results=oos,
    )


# Four answerable queries: first relevant at ranks 1, 3, none, 2; plus one unanswerable.
OUTCOMES = [
    oc("a", [[1]]),
    oc("b", [[3, 4]]),
    oc("c", [[]]),
    oc("d", [[2], [5]]),
    oc("u", [], answerable=False),
]


def test_first_relevant_rank() -> None:
    assert [first_relevant_rank(o) for o in OUTCOMES[:4]] == [1, 3, None, 2]


@pytest.mark.parametrize(("k", "expected"), [(1, 1 / 4), (2, 2 / 4), (3, 3 / 4), (5, 3 / 4)])
def test_hit_at_k(k: int, expected: float) -> None:
    assert hit_at_k(OUTCOMES, k) == pytest.approx(expected)


def test_mrr_counts_missing_as_zero_and_excludes_unanswerable() -> None:
    assert mrr(OUTCOMES) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)


def test_mrr_over_short_returned_list() -> None:
    # Returned only 2 of a requested 20: evaluated over what was returned (rank 2 -> 0.5).
    short = [oc("s", [[2]], returned=2, depth=20)]
    assert mrr(short) == 0.5


def test_coverage() -> None:
    d = OUTCOMES[3]  # items at ranks 2 and 5
    assert coverage(d, 1) == 0.0
    assert coverage(d, 2) == 0.5
    assert coverage(d, 5) == 1.0
    assert mean_coverage_at_k(OUTCOMES, 3) == pytest.approx((1 + 1 + 0 + 0.5) / 4)
    assert full_coverage_at_k(OUTCOMES, 5) == pytest.approx(3 / 4)


def test_no_answerable_queries() -> None:
    only_u = [oc("u", [], answerable=False)]
    assert hit_at_k(only_u, 5) is None and mrr(only_u) is None
    assert mean_coverage_at_k(only_u, 5) is None


def test_scope_adherence() -> None:
    assert scope_adherence([oc("a", [[1]], returned=4), oc("b", [[1]], returned=6)]) == 1.0
    assert scope_adherence([oc("a", [[1]], returned=4, oos=1)]) == 0.75
    assert scope_adherence([oc("a", [[]], returned=0)]) is None


def test_percentile_nearest_rank() -> None:
    assert percentile([7.0], 50) == 7.0
    assert percentile([1, 2, 3, 4], 50) == 2  # ceil(0.5*4)=2nd
    assert percentile([1, 2, 3, 4], 95) == 4
    assert percentile(list(range(1, 21)), 95) == 19
    with pytest.raises(ValueError):
        percentile([], 50)


def test_distribution_and_latency() -> None:
    assert distribution([]) is None
    d = distribution([0.5, 0.1, 0.3, 0.9])
    assert d == {"n": 4, "min": 0.1, "q1": 0.1, "median": 0.3, "q3": 0.5, "max": 0.9}
    lat = latency_summary([10.0, 20.0, 30.0])
    assert lat == {"n": 3, "p50": 20.0, "p95": 30.0, "max": 30.0}


def test_anchor_matching() -> None:
    item = ExpectedItem("h.pdf", 3, "fourteen days of paid leave")
    assert chunk_matches("h.pdf", 3, "receive fourteen days\nof   paid leave.", item)
    assert not chunk_matches("h.pdf", 4, "fourteen days of paid leave", item)  # wrong page
    assert not chunk_matches("x.pdf", 3, "fourteen days of paid leave", item)  # wrong file
    assert not chunk_matches("h.pdf", 3, "fourteen days of leave", item)
    txt = ExpectedItem("f.txt", None, "two-year limited warranty")
    assert chunk_matches("f.txt", None, "has a two-year limited warranty", txt)
    assert collapse_ws("  a \n\t b ") == "a b"


def test_hard_negative_outranks() -> None:
    def hn(qid, ranks, hn_rank, has=True, answerable=True):  # noqa: ANN001, ANN202
        o = oc(qid, ranks, answerable=answerable)
        return QueryOutcome(
            **{**o.__dict__, "has_hard_negatives": has, "first_hard_negative_rank": hn_rank}
        )

    outcomes = [
        hn("a", [[1]], 2),  # evidence above confuser: fine
        hn("b", [[3]], 1),  # confuser above evidence: bad
        hn("c", [[]], 4),  # confuser returned, no evidence: bad
        hn("d", [[2]], None),  # no confuser returned: fine
        hn("e", [[5]], 1, has=False),  # no declared hard negatives: excluded
        hn("u", [], 1, answerable=False),  # unanswerable: excluded
    ]
    assert hard_negative_outranks(outcomes) == pytest.approx(2 / 4)
    assert hard_negative_outranks([hn("x", [[1]], None, has=False)]) is None
