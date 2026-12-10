"""Repeat-stability diagnostics: pure comparison logic and runner integration (offline).

Fake embedders simulate the two hypotheses: query-embedding variation (a jittered vector
on one repeat) and downstream retrieval variation (identical vectors, perturbed results).
"""

import json
import math
from pathlib import Path

import pytest

from eval.dataset import EVAL_CHUNK_OVERLAP, EVAL_CHUNK_SIZE, load_dataset
from eval.diagnostics import (
    ORIGIN_EMBEDDING,
    ORIGIN_NONE,
    ORIGIN_RETRIEVAL,
    ORIGIN_UNKNOWN,
    RecordingEmbedder,
    classify_origin,
    compare_rankings,
    compare_vectors,
    fingerprint,
    metric_variation,
    summarise_stability,
)
from eval.runner import (
    LexicalFakeEmbedder,
    _settings,
    build_services,
    evaluate,
    ingest_corpus,
    run,
)

QUESTIONS = load_dataset()

# --------------------------------------------------------------------------- pure functions


def test_fingerprint_is_bit_exact() -> None:
    v = [0.1, 0.2, 0.3]
    assert fingerprint(v) == fingerprint([0.1, 0.2, 0.3])
    assert fingerprint(v) != fingerprint([0.1, 0.2, math.nextafter(0.3, 1.0)])  # 1 ulp
    assert len(fingerprint(v)) == 16


def test_compare_vectors() -> None:
    same = compare_vectors([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    assert same["bit_identical"] is True
    assert same["max_abs_diff_vs_first"] == [0.0, 0.0, 0.0]
    assert same["dimensions"] == [2]
    diff = compare_vectors([[1.0, 0.0], [1.0, 0.0], [1.0, 2e-6]])
    assert diff["bit_identical"] is False
    assert diff["max_abs_diff_vs_first"][2] == pytest.approx(2e-6)
    assert diff["cosine_distance_vs_first"][2] > 0
    missing = compare_vectors([[1.0], None])
    assert missing["bit_identical"] is None and missing["max_abs_diff_vs_first"] is None


def r(chunk: str, distance: float, rank: int) -> dict:
    return {"rank": rank, "chunk": chunk, "distance": distance}


def test_compare_rankings() -> None:
    base = [r("a:0", 0.1, 1), r("b:0", 0.2, 2), r("c:0", 0.3, 3)]
    stable = compare_rankings([base, list(base)])
    assert stable["ids_identical_all"] and stable["distances_identical_all"]
    swapped = compare_rankings([base, [r("b:0", 0.2, 1), r("a:0", 0.1, 2), r("c:0", 0.3, 3)]])
    rep2 = swapped["per_repeat"][1]
    assert not swapped["ids_identical_all"]
    assert (rep2["first_divergence_rank"], rep2["positions_changed"], rep2["same_id_set"]) == (
        1,
        2,
        True,
    )
    drift = compare_rankings([base, [r("a:0", 0.1000001, 1), r("b:0", 0.2, 2), r("c:0", 0.3, 3)]])
    assert drift["ids_identical_all"] and not drift["distances_identical_all"]
    assert drift["per_repeat"][1]["max_distance_diff_common_chunks"] == pytest.approx(1e-7)
    shorter = compare_rankings([base, base[:2]])
    assert shorter["per_repeat"][1]["first_divergence_rank"] == 3


def test_classify_origin() -> None:
    v_same = compare_vectors([[1.0], [1.0]])
    v_diff = compare_vectors([[1.0], [1.0 + 1e-9]])
    v_none = compare_vectors([None, None])
    stable = compare_rankings([[r("a:0", 0.1, 1)], [r("a:0", 0.1, 1)]])
    moved = compare_rankings([[r("a:0", 0.1, 1)], [r("b:0", 0.1, 1)]])
    assert classify_origin(v_same, stable) == ORIGIN_NONE
    assert classify_origin(v_same, moved) == ORIGIN_RETRIEVAL
    assert classify_origin(v_diff, moved) == ORIGIN_EMBEDDING
    assert classify_origin(v_diff, stable) == ORIGIN_EMBEDDING  # vectors differ, ranks held
    assert classify_origin(v_none, moved) == ORIGIN_UNKNOWN


def test_metric_variation_and_summary() -> None:
    var = metric_variation(
        [{"hit@1": 0.8, "mrr@20": 0.9, "x": None}, {"hit@1": 0.75, "mrr@20": 0.9}]
    )
    assert var["hit@1"]["range"] == pytest.approx(0.05)
    assert var["mrr@20"]["range"] == 0 and "x" not in var
    diags = [
        {
            "id": "q1",
            "origin": ORIGIN_NONE,
            "vectors": {"max_abs_diff_vs_first": [0.0]},
            "rankings": {"ids_identical_all": True},
        },
        {
            "id": "q2",
            "origin": ORIGIN_EMBEDDING,
            "vectors": {"max_abs_diff_vs_first": [0.0, 3e-4]},
            "rankings": {"ids_identical_all": False},
        },
    ]
    summary = summarise_stability(diags)
    assert summary["origin_counts"] == {ORIGIN_EMBEDDING: 1, ORIGIN_NONE: 1}
    assert summary["queries_with_embedding_variation"] == ["q2"]
    assert summary["queries_with_ranking_change"] == ["q2"]
    assert summary["max_abs_vector_diff_overall"] == pytest.approx(3e-4)


# --------------------------------------------------------------------------- integration


class JitterOnSecondQuery(LexicalFakeEmbedder):
    """Deterministic, except every 2nd embed_query call perturbs one component."""

    def __init__(self) -> None:
        super().__init__()
        self.query_calls = 0

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        v = super().embed_query(text)
        if self.query_calls % 3 == 2:  # repeat 2 of every question (repeats=3)
            v = list(v)
            v[0] += 0.05
            norm = math.sqrt(sum(x * x for x in v))
            v = [x / norm for x in v]
        return v


class ShuffleSecondRepeat:
    """Retrieval wrapper: identical vectors, but repeat 2 swaps the top two results."""

    def __init__(self, inner) -> None:  # noqa: ANN001
        self.inner = inner
        self.calls = 0

    def retrieve(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        self.calls += 1
        res = self.inner.retrieve(*args, **kwargs)
        if self.calls % 3 == 2 and len(res.results) >= 2:
            a, b = res.results[0], res.results[1]
            res.results[0] = b.model_copy(update={"rank": 1})
            res.results[1] = a.model_copy(update={"rank": 2})
        return res


def _stack(tmp: Path, embedder):  # noqa: ANN001, ANN202
    settings = _settings(
        tmp, api_key="fake-unused", dims=256, chunk_size=EVAL_CHUNK_SIZE, overlap=EVAL_CHUNK_OVERLAP
    )
    recorder = RecordingEmbedder(embedder)
    _reg, _store, docs, retrieval = build_services(settings, recorder)
    ids = ingest_corpus(docs)
    return recorder, retrieval, ids


QS = [q for q in QUESTIONS if q.id in {"q01", "q05", "q09", "q28"}]


def test_deterministic_embedder_reports_no_variation(tmp_path: Path) -> None:
    recorder, retrieval, ids = _stack(tmp_path, LexicalFakeEmbedder())
    _o, rows, extra = evaluate(QS, retrieval, ids, depth=5, repeats=3, recorder=recorder)
    diags = extra["query_diagnostics"]
    assert [d["origin"] for d in diags] == [ORIGIN_NONE] * len(QS)
    assert all(d["vectors"]["bit_identical"] for d in diags)
    assert all(len(d["ranked_by_repeat"]) == 3 for d in diags)
    assert all(row["deterministic_across_repeats"] for row in rows)


def test_embedding_variation_is_attributed_to_embeddings(tmp_path: Path) -> None:
    recorder, retrieval, ids = _stack(tmp_path, JitterOnSecondQuery())
    _o, _rows, extra = evaluate(QS, retrieval, ids, depth=5, repeats=3, recorder=recorder)
    for d in extra["query_diagnostics"]:
        assert d["origin"] == ORIGIN_EMBEDDING
        assert d["vectors"]["bit_identical"] is False
        diffs = d["vectors"]["max_abs_diff_vs_first"]
        assert diffs[0] == 0.0 and diffs[1] > 0 and diffs[2] == 0.0  # only repeat 2 differs
        fps = d["vectors"]["fingerprints"]
        assert fps[0] == fps[2] != fps[1]


def test_retrieval_variation_is_attributed_downstream(tmp_path: Path) -> None:
    recorder, retrieval, ids = _stack(tmp_path, LexicalFakeEmbedder())
    shuffled = ShuffleSecondRepeat(retrieval)
    _o, rows, extra = evaluate(QS, shuffled, ids, depth=5, repeats=3, recorder=recorder)  # type: ignore[arg-type]
    for d, row in zip(extra["query_diagnostics"], rows, strict=True):
        assert d["vectors"]["bit_identical"] is True
        assert d["origin"] == ORIGIN_RETRIEVAL
        assert d["rankings"]["per_repeat"][1]["first_divergence_rank"] == 1
        assert row["deterministic_across_repeats"] is False
    # per-repeat outcomes are computed independently for every repeat
    assert len(extra["per_repeat_outcomes"]) == 3


def test_headline_metrics_unchanged_and_variation_reported(tmp_path: Path) -> None:
    one = run(
        embedder_kind="fake",
        depth=20,
        repeats=1,
        chunk_size=EVAL_CHUNK_SIZE,
        overlap=EVAL_CHUNK_OVERLAP,
        out_dir=None,
    )
    three = run(
        embedder_kind="fake",
        depth=20,
        repeats=3,
        chunk_size=EVAL_CHUNK_SIZE,
        overlap=EVAL_CHUNK_OVERLAP,
        out_dir=tmp_path / "out",
    )
    assert one["summary"]["overall"] == three["summary"]["overall"]  # repeat-1 headline
    st = three["summary"]["repeat_stability"]
    assert st["repeats"] == 3 and st["origin_counts"] == {ORIGIN_NONE: len(QUESTIONS)}
    assert all(v["range"] == 0 for v in st["metric_variation_across_repeats"].values())
    assert len(three["repeat_diagnostics"]) == len(QUESTIONS)
    md = (tmp_path / "out" / "report.md").read_text()
    assert "## Repeat stability (diagnostics)" in md


def test_diagnostics_contain_ids_not_text(tmp_path: Path) -> None:
    report = run(
        embedder_kind="fake",
        depth=5,
        repeats=2,
        chunk_size=EVAL_CHUNK_SIZE,
        overlap=EVAL_CHUNK_OVERLAP,
        out_dir=tmp_path / "o",
    )
    blob = json.dumps(report["repeat_diagnostics"]) + json.dumps(report["summary"])
    for q in QUESTIONS:
        assert q.question not in blob
        for item in q.expected:
            assert item.anchor not in blob
    first = report["repeat_diagnostics"][0]
    assert set(first) == {
        "id",
        "category",
        "origin",
        "vectors",
        "rankings",
        "first_relevant_rank_by_repeat",
        "ranked_by_repeat",
    }
    assert set(first["ranked_by_repeat"][0][0]) == {
        "rank",
        "chunk",
        "document_id",
        "chunk_index",
        "distance",
    }
