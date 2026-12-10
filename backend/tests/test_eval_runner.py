"""Evaluation dataset consistency and an end-to-end fake-embedder run (no network)."""

import json
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion.extract import extract
from eval.dataset import (
    CORPUS_DIR,
    CORPUS_FILES,
    EVAL_CHUNK_OVERLAP,
    EVAL_CHUNK_SIZE,
    PRODUCTION_CHUNK_OVERLAP,
    PRODUCTION_CHUNK_SIZE,
    anchor_chunk_ids,
    collapse_ws,
    is_hard_negative,
    load_dataset,
)
from eval.pin_anchors import pipeline_chunks
from eval.runner import run

QUESTIONS = load_dataset()


EVAL_CHUNKS = pipeline_chunks()  # real ingestion pipeline at the evaluation profile


def test_production_defaults_unchanged() -> None:
    fields = Settings.model_fields
    assert (
        (fields["chunk_size_tokens"].default, fields["chunk_overlap_tokens"].default)
        == (
            PRODUCTION_CHUNK_SIZE,
            PRODUCTION_CHUNK_OVERLAP,
        )
        == (800, 120)
    )


def test_corpus_size_at_each_profile() -> None:
    assert 30 <= len(EVAL_CHUNKS) <= 50
    assert {c[0] for c in EVAL_CHUNKS} == set(CORPUS_FILES)
    assert len(pipeline_chunks(PRODUCTION_CHUNK_SIZE, PRODUCTION_CHUNK_OVERLAP)) < 30


def test_dataset_shape() -> None:
    cats = {q.category for q in QUESTIONS}
    assert cats == {"single", "multi", "paraphrase", "lexical", "scoped", "unanswerable"}
    assert len(QUESTIONS) >= 40
    assert sum(not q.answerable for q in QUESTIONS) >= 6
    assert sum(bool(q.hard_negatives) for q in QUESTIONS if q.answerable) >= 15
    assert any(q.scope and not q.answerable for q in QUESTIONS)  # scope excludes the answer
    assert all(len(q.expected) >= 2 for q in QUESTIONS if q.category == "multi")
    assert all(q.paraphrase_of for q in QUESTIONS if q.category == "paraphrase")


def test_each_anchor_occurs_exactly_once_in_its_document() -> None:
    texts: dict[tuple[str, int | None], str] = {}
    full: dict[str, str] = {}
    for filename, ctype in CORPUS_FILES.items():
        doc = extract(CORPUS_DIR / filename, ctype, max_pdf_pages=300)
        full[filename] = collapse_ws(" ".join(p.text for p in doc.pages))
        for p in doc.pages:
            texts[(filename, p.page)] = collapse_ws(p.text)
    for q in QUESTIONS:
        for item in q.expected:
            anchor = collapse_ws(item.anchor)
            assert full[item.filename].count(anchor) == 1, (q.id, item.anchor)
            if item.page is not None:
                assert anchor in texts[(item.filename, item.page)], (q.id, item.page)


def test_pinned_eval_chunk_ids_match_pipeline() -> None:
    for q in QUESTIONS:
        derived = sorted(
            {cid for item in q.expected for cid in anchor_chunk_ids(item, EVAL_CHUNKS)}
        )
        assert derived == sorted(q.expected_chunk_ids_eval), (
            f"{q.id}: corpus or chunking changed; run python -m eval.pin_anchors"
        )
        for item in q.expected:
            assert anchor_chunk_ids(item, EVAL_CHUNKS), (q.id, item.anchor)
        assert bool(q.expected_chunk_ids_eval) is q.answerable


def test_hard_negatives_exist_and_never_contain_the_answer() -> None:
    for q in QUESTIONS:
        for hn in q.hard_negatives:
            chunks = [
                c
                for c in EVAL_CHUNKS
                if c[0] == hn.filename and (hn.page is None or c[2] == hn.page)
            ]
            assert chunks, (q.id, hn)
            for filename, _idx, page, text in chunks:
                for item in q.expected:
                    assert collapse_ws(item.anchor) not in collapse_ws(text), (q.id, filename)
                assert is_hard_negative(filename, page, text, q)


def test_answer_anchors_unique_across_corpus() -> None:
    full = {
        f: collapse_ws(
            " ".join(p.text for p in extract(CORPUS_DIR / f, ct, max_pdf_pages=300).pages)
        )
        for f, ct in CORPUS_FILES.items()
    }
    for q in QUESTIONS:
        for item in q.expected:
            others = [
                f for f, t in full.items() if f != item.filename and collapse_ws(item.anchor) in t
            ]
            assert others == [], (q.id, item.anchor, others)


def test_invalid_dataset_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    line = {
        "id": "x1",
        "category": "single",
        "question": "q?",
        "scope": ["quillfen_sensor_faq.txt"],
        "answerable": True,
        "expected": [{"filename": "marrowby_air_monitor_faq.txt", "page": None, "anchor": "a"}],
    }
    bad.write_text(json.dumps(line) + "\n")
    with pytest.raises(ValueError, match="outside the question scope"):
        load_dataset(bad)
    line2 = {
        "id": "x2",
        "category": "single",
        "question": "q?",
        "scope": None,
        "answerable": True,
        "expected": [{"filename": "larkspur_handbook.pdf", "page": 3, "anchor": "a"}],
        "hard_negatives": [{"filename": "larkspur_handbook.pdf", "page": 3}],
    }
    bad.write_text(json.dumps(line2) + "\n")
    with pytest.raises(ValueError, match="hard negative overlaps"):
        load_dataset(bad)


@pytest.mark.parametrize("depth", [5, 50])
def test_fake_end_to_end_report(tmp_path: Path, depth: int) -> None:
    report = run(
        embedder_kind="fake",
        depth=depth,
        repeats=2,
        chunk_size=EVAL_CHUNK_SIZE,
        overlap=EVAL_CHUNK_OVERLAP,
        out_dir=tmp_path / "out",
    )
    meta, summary = report["meta"], report["summary"]
    assert meta["meaningful_quality_figures"] is False
    assert meta["chunking_profile"] == "evaluation"
    assert meta["corpus_chunks"] == len(EVAL_CHUNKS)
    for q in QUESTIONS:  # the runner derives the same pins from its own ingestion
        assert meta["expected_chunk_ids_current"][q.id] == sorted(q.expected_chunk_ids_eval)
    assert "hard_negative_outranks_evidence" in summary["overall"]
    assert meta["internal_depth"] is (depth > 20)
    assert summary["scope_adherence"] == 1.0
    assert summary["all_deterministic"] is True
    assert len(report["queries"]) == len(QUESTIONS)
    for row in report["queries"]:
        assert row["requested_depth"] == depth
        assert row["returned_depth"] <= min(depth, row["eligible_chunk_count"])
        assert row["out_of_scope_results"] == 0
        assert row["truncated"] is False
        assert set(row) >= {"warnings", "truncation_causes", "truncation_limitations"}
    # Hit@K is only reported for K actually reachable.
    assert all(
        int(k.split("@")[1]) <= summary["max_returned_depth"]
        for k in summary["overall"]
        if k.startswith("hit@")
    )
    assert f"mrr@{depth}" in summary["overall"]
    md = (tmp_path / "out" / "report.md").read_text()
    assert "Not a quality measurement" in md
    assert ("internal depth" in md) is (depth > 20)
    assert json.loads((tmp_path / "out" / "report.json").read_text())["meta"]["depth"] == depth


def test_openai_mode_requires_real_key(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        run(
            embedder_kind="openai",
            depth=5,
            repeats=1,
            chunk_size=800,
            overlap=120,
            out_dir=None,
            api_key="replace-with-your-openai-api-key",
        )
    with pytest.raises(SystemExit):
        run(
            embedder_kind="openai",
            depth=5,
            repeats=1,
            chunk_size=800,
            overlap=120,
            out_dir=None,
            api_key=None,
        )


def _cf_mock_transport(log: list[list[str]]):  # noqa: ANN202
    import hashlib
    import math

    import httpx

    def vec(text: str) -> list[float]:
        raw = [b / 255.0 + 0.01 for b in hashlib.sha256(text.encode()).digest()] * 24
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]  # 768 dims

    def handler(request: httpx.Request) -> httpx.Response:
        inputs = json.loads(request.content)["input"]
        log.append(inputs)
        data = [{"embedding": vec(t)} for t in inputs]
        return httpx.Response(200, json={"success": True, "result": {"data": data}})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cloudflare_mode_with_injected_transport_is_labelled_not_meaningful(
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []
    report = run(
        embedder_kind="cloudflare",
        depth=5,
        repeats=1,
        chunk_size=EVAL_CHUNK_SIZE,
        overlap=EVAL_CHUNK_OVERLAP,
        out_dir=tmp_path / "out",
        cloudflare_account_id="0123456789abcdef0123456789abcdef",
        cloudflare_api_token="cf-test-token-not-real-0000",
        http_client=_cf_mock_transport(calls),
    )
    meta = report["meta"]
    assert meta["embedder"] == "cloudflare"
    assert meta["embedding_model"] == "@cf/google/embeddinggemma-2"
    assert meta["transport"] == "injected"
    assert meta["meaningful_quality_figures"] is False
    assert meta["chunking_profile"] == "evaluation" and meta["corpus_chunks"] == len(EVAL_CHUNKS)
    assert report["summary"]["scope_adherence"] == 1.0
    doc_calls = [c for c in calls if c[0].startswith("title: none | text: ")]
    query_calls = [c for c in calls if c[0].startswith("task: search result | query: ")]
    assert doc_calls and len(query_calls) == len(QUESTIONS)  # one query call per question
    assert all(all(t.startswith("title: none | text: ") for t in c) for c in doc_calls)
    md = (tmp_path / "out" / "report.md").read_text()
    assert "Not a quality measurement" in md and "injected" in md
    assert "cf-test-token" not in md and "0123456789abcdef0123456789abcdef" not in md


def test_cloudflare_mode_requires_credentials(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="CLOUDFLARE_ACCOUNT_ID"):
        run(
            embedder_kind="cloudflare",
            depth=5,
            repeats=1,
            chunk_size=EVAL_CHUNK_SIZE,
            overlap=EVAL_CHUNK_OVERLAP,
            out_dir=None,
        )
