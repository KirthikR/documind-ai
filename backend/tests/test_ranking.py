"""Candidate validation, full-precision ranking and diagnostics (pure functions)."""

import itertools

import pytest

from app.retrieval.ranking import (
    Evidence,
    Rejected,
    candidates_to_request,
    compute_diagnostics,
    rank,
    validate_hit,
)
from app.stores.vector_store import RawHit

A, B = "a" * 64, "b" * 64


def ev(doc: str, idx: int, distance: float) -> Evidence:
    return Evidence(f"{doc}:{idx}", doc, idx, "f.txt", None, 0, 1, "x", distance)


# --------------------------------------------------------------------------- ranking


def test_full_precision_beats_document_id_order() -> None:
    # The closer hit belongs to the document id that sorts LATER; |delta| < 1e-6.
    near = ev(B, 0, 0.3000000)
    far = ev(A, 0, 0.3000004)
    assert abs(far.distance - near.distance) < 1e-6
    assert rank([far, near]) == [near, far]


def test_exact_ties_break_by_document_then_chunk() -> None:
    hits = [ev(B, 0, 0.5), ev(A, 2, 0.5), ev(A, 1, 0.5)]
    assert [h.chunk_id for h in rank(hits)] == [f"{A}:1", f"{A}:2", f"{B}:0"]


def test_rank_is_permutation_invariant() -> None:
    hits = [ev(A, 0, 0.2), ev(B, 1, 0.2), ev(A, 3, 0.1), ev(B, 0, 0.30000001), ev(A, 1, 0.3)]
    expected = rank(hits)
    for perm in itertools.permutations(hits):
        assert rank(list(perm)) == expected


def test_rank_does_not_round() -> None:
    hits = [ev(A, 0, 0.123456789123)]
    assert rank(hits)[0].distance == 0.123456789123


# --------------------------------------------------------------------------- validate_hit


def good_meta(doc: str = A, idx: int = 0, **over: object) -> dict:
    meta = {
        "document_id": doc,
        "chunk_index": idx,
        "filename": "f.txt",
        "char_start": 0,
        "char_end": 5,
        "token_count": 1,
    }
    meta.update(over)
    return meta


def hit(chunk_id: str = f"{A}:0", text: object = "hello", dist: object = 0.25, **meta: object):
    m = meta.pop("_meta", None)
    return RawHit(chunk_id, dist, m if m is not None else good_meta(**meta), text)


def test_id_prefix_mismatch_attributed_to_in_scope_document() -> None:
    out = validate_hit(RawHit(f"{B}:0", 0.1, good_meta(A), "hello"), {A: 3})
    assert isinstance(out, Rejected)
    assert (out.reason, out.document_id, out.out_of_scope) == ("document_id_mismatch", A, False)


def test_valid_hit() -> None:
    out = validate_hit(hit(page=2), {A: 3})
    assert isinstance(out, Evidence) and out.page == 2 and out.distance == 0.25


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (RawHit("not-an-id", 0.1, good_meta(), "hello"), "malformed_id"),
        (RawHit(f"{A}:01", 0.1, good_meta(), "hello"), "malformed_id"),
        (RawHit(123, 0.1, good_meta(), "hello"), "malformed_id"),
        (RawHit(f"{B}:0", 0.1, good_meta(B), "hello"), "out_of_scope"),
        (RawHit(f"{A}:0", 0.1, None, "hello"), "missing_metadata"),
        (RawHit(f"{A}:0", 0.1, good_meta(document_id=B), "hello"), "document_id_mismatch"),
        (RawHit(f"{A}:0", 0.1, good_meta(chunk_index=1), "hello"), "chunk_index_mismatch"),
        (RawHit(f"{A}:0", 0.1, good_meta(chunk_index=True), "hello"), "chunk_index_mismatch"),
        (RawHit(f"{A}:3", 0.1, good_meta(idx=3), "hello"), "chunk_index_out_of_range"),
        (RawHit(f"{A}:0", 0.1, good_meta(), ""), "missing_text"),
        (RawHit(f"{A}:0", 0.1, good_meta(), None), "missing_text"),
        (RawHit(f"{A}:0", 0.1, good_meta(char_start=5, char_end=5), "hello"), "invalid_offsets"),
        (RawHit(f"{A}:0", 0.1, good_meta(char_start="0"), "hello"), "invalid_offsets"),
        (RawHit(f"{A}:0", 0.1, good_meta(char_end=9), "hello"), "offset_text_length_mismatch"),
        (RawHit(f"{A}:0", 0.1, good_meta(page=0), "hello"), "invalid_page"),
        (RawHit(f"{A}:0", 0.1, good_meta(page="2"), "hello"), "invalid_page"),
        (RawHit(f"{A}:0", 0.1, good_meta(filename=""), "hello"), "missing_filename"),
        (RawHit(f"{A}:0", float("nan"), good_meta(), "hello"), "invalid_distance"),
        (RawHit(f"{A}:0", 2.5, good_meta(), "hello"), "invalid_distance"),
        (RawHit(f"{A}:0", None, good_meta(), "hello"), "invalid_distance"),
    ],
)
def test_invalid_hits(raw: RawHit, reason: str) -> None:
    out = validate_hit(raw, {A: 3})
    assert isinstance(out, Rejected) and out.reason == reason
    assert out.out_of_scope is (reason == "out_of_scope")


# --------------------------------------------------------------------------- diagnostics


def diag(e: int, d: int, c: int | None = None, i: int = 0, n: int = 0, f: int = 0):  # noqa: ANN201
    r = candidates_to_request(e, d)
    return compute_diagnostics(
        depth=d,
        eligible=e,
        candidates_requested=r,
        candidates_returned=r if c is None else c,
        dropped_invalid=i,
        dropped_not_ready=n,
        filtered_by_distance=f,
    )


@pytest.mark.parametrize(
    ("kwargs", "truncated", "causes", "limitations", "warnings"),
    [
        # Integrity drop with enough remaining valid candidates: NOT truncated.
        ({"e": 20, "d": 5, "i": 1}, False, [], [], ["inconsistent_vectors"]),
        # Chroma under-return with enough valid results: NOT truncated.
        ({"e": 20, "d": 5, "c": 7}, False, [], [], ["store_under_returned"]),
        # Genuine shortfall caused by invalid candidates (R == E, so no window limitation).
        ({"e": 3, "d": 3, "i": 1}, True, ["integrity_dropped"], [], ["inconsistent_vectors"]),
        # Genuine shortfall with the candidate window exhausted while eligible chunks remain.
        (
            {"e": 30, "d": 5, "i": 6},
            True,
            ["integrity_dropped"],
            ["candidate_window_exhausted"],
            ["inconsistent_vectors"],
        ),
        # Shortfall where the only observation is under-return (a limitation, not a cause).
        ({"e": 6, "d": 5, "c": 3}, True, [], ["store_under_returned"], ["store_under_returned"]),
        # Readiness drops that cause a shortfall.
        (
            {"e": 4, "d": 4, "n": 2},
            True,
            ["documents_no_longer_ready"],
            [],
            ["documents_no_longer_ready"],
        ),
        # Distance-filtered results fill the gap: NOT truncated despite warnings.
        (
            {"e": 20, "d": 5, "i": 1, "n": 1, "f": 4},
            False,
            [],
            [],
            ["inconsistent_vectors", "documents_no_longer_ready"],
        ),
        ({"e": 3, "d": 5}, False, [], [], []),  # naturally small corpus
        ({"e": 0, "d": 5}, False, [], [], []),  # empty scope
    ],
)
def test_diagnostic_scenarios(kwargs, truncated, causes, limitations, warnings) -> None:  # noqa: ANN001
    out = diag(**kwargs)
    assert out.truncated is truncated
    assert out.truncation_causes == causes
    assert out.truncation_limitations == limitations
    assert out.warnings == warnings


def test_naturally_small_corpus_values() -> None:
    out = diag(3, 5)
    assert (out.expected_count, out.candidates_requested, out.returned_count) == (3, 3, 3)


def test_inconsistent_counts_rejected() -> None:
    with pytest.raises(ValueError):
        compute_diagnostics(
            depth=5,
            eligible=10,
            candidates_requested=10,
            candidates_returned=11,
            dropped_invalid=0,
            dropped_not_ready=0,
            filtered_by_distance=0,
        )


def test_exhaustive_invariants() -> None:
    checked = 0
    for e in range(0, 9):
        for d in range(1, 7):
            r = candidates_to_request(e, d)
            for c in range(0, r + 1):
                for i in range(0, c + 1):
                    for n in range(0, c - i + 1):
                        for f in range(0, c - i - n + 1):
                            out = compute_diagnostics(
                                depth=d,
                                eligible=e,
                                candidates_requested=r,
                                candidates_returned=c,
                                dropped_invalid=i,
                                dropped_not_ready=n,
                                filtered_by_distance=f,
                            )
                            checked += 1
                            n_ret = min(c - i - n - f, d)
                            x = min(d, e)
                            assert out.truncated == ((n_ret + f) < x)
                            # truncated <=> at least one cause or limitation
                            assert out.truncated == bool(
                                out.truncation_causes or out.truncation_limitations
                            )
                            if not out.truncated:
                                assert out.truncation_causes == []
                                assert out.truncation_limitations == []
                            # causes depend only on I and N
                            exp_causes = [
                                name
                                for name, on in (
                                    ("integrity_dropped", i > 0),
                                    ("documents_no_longer_ready", n > 0),
                                )
                                if on and out.truncated
                            ]
                            assert out.truncation_causes == exp_causes
                            # limitations depend only on C<R and C==R<E
                            if out.truncated:
                                exp_lim = (
                                    ["store_under_returned"]
                                    if c < r
                                    else (["candidate_window_exhausted"] if r < e else [])
                                )
                                assert out.truncation_limitations == exp_lim
                            # window exhaustion never appears without an established cause
                            if "candidate_window_exhausted" in out.truncation_limitations:
                                assert out.truncation_causes
                            # warnings depend only on (C<R, I>0, N>0), fixed order
                            exp_w = [
                                w
                                for w, on in (
                                    ("store_under_returned", c < r),
                                    ("inconsistent_vectors", i > 0),
                                    ("documents_no_longer_ready", n > 0),
                                )
                                if on
                            ]
                            assert out.warnings == exp_w
    assert checked > 1000
