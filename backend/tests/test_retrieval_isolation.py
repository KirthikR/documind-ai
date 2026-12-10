"""Retrieval isolation and registry/Chroma consistency (real SQLite + Chroma).

Policy under test: the registry decides eligibility, Chroma only supplies candidates,
invalid evidence is never returned, and read requests never change document state.
"""

import itertools
import logging
from pathlib import Path

import pytest

from app.errors import DocumentNotReady
from app.stores.registry import DocumentStatus
from app.stores.vector_store import RawHit, VectorRecord
from tests.conftest import running_app
from tests.fakes import KeywordFakeEmbedder
from tests.retrieval_support import (
    DIMS,
    failing,
    make_deleting,
    make_failed_with_leftovers,
    make_processing_with_vectors,
    registry,
    retrieval_settings,
    service,
    store,
    upload,
)

QUERY = "zebra migration savanna"
STRONG = b"zebra migration savanna zebra migration savanna"  # nearest possible match
WEAK = b"the savanna has grass"
OTHER = b"quarterly finance report numbers"


def multi_chunk_text(word: str, n_words: int = 120) -> bytes:
    return " ".join(f"{word}{i % 7} {word}" for i in range(n_words)).encode()


@pytest.fixture
def emb() -> KeywordFakeEmbedder:
    return KeywordFakeEmbedder(DIMS)


def assert_valid_scope(res, scope: set[str], ready: set[str]) -> None:  # noqa: ANN001
    for r in res.results:
        assert r.document_id in scope
        assert r.document_id in ready
    d = res.diagnostics
    assert d.truncated == bool(d.truncation_causes or d.truncation_limitations)


# --------------------------------------------------------------------------- non-ready docs


def test_failed_with_leftovers_never_retrieved(tmp_path: Path, emb: KeywordFakeEmbedder) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        ready = upload(c, "weak.txt", WEAK)["id"]
        failed = make_failed_with_leftovers(c, "strong.txt", STRONG)
        res = service(c).retrieve(QUERY, depth=5)
        assert {r.document_id for r in res.results} == {ready}
        assert failed not in res.diagnostics.inconsistent_document_ids  # never a candidate
        with pytest.raises(DocumentNotReady) as exc:
            service(c).retrieve(QUERY, document_ids=[failed])
        assert exc.value.document_id == failed
        # read path did not repair or change state
        rec = registry(c).get(failed)
        assert rec is not None and rec.status is DocumentStatus.FAILED and rec.needs_vector_cleanup


def test_processing_and_deleting_excluded(tmp_path: Path, emb: KeywordFakeEmbedder) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        ready = upload(c, "weak.txt", WEAK)["id"]
        deleting = make_deleting(c, "strong.txt", STRONG)
        processing = make_processing_with_vectors(c, "zebra migration savanna again", emb.embed)
        res = service(c).retrieve(QUERY, depth=10)
        assert {r.document_id for r in res.results} == {ready}
        for doc in (deleting, processing):
            with pytest.raises(DocumentNotReady):
                service(c).retrieve(QUERY, document_ids=[doc])


# --------------------------------------------------------------------------- missing vectors


def test_missing_vectors_small_scope_is_observed(tmp_path: Path, emb: KeywordFakeEmbedder) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        doc = upload(c, "m.txt", multi_chunk_text("alpha"))
        n = doc["chunk_count"]
        assert n >= 4
        store(c).collection.delete(ids=[f"{doc['id']}:0", f"{doc['id']}:1"])
        res = service(c).retrieve("alpha3 alpha", document_ids=[doc["id"]], depth=n)
        d = res.diagnostics
        assert d.candidates_requested == n and d.candidates_returned == n - 2
        assert "store_under_returned" in d.warnings
        assert d.truncated is True
        assert d.truncation_causes == []  # not proven: only an observed limitation
        assert d.truncation_limitations == ["store_under_returned"]
        assert all(r.chunk_index >= 2 for r in res.results)


def test_missing_vectors_large_scope_is_not_detectable(
    tmp_path: Path, emb: KeywordFakeEmbedder
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        docs = [upload(c, f"{w}.txt", multi_chunk_text(w)) for w in ("alpha", "beta", "gamma")]
        store(c).collection.delete(ids=[f"{docs[0]['id']}:0"])
        res = service(c).retrieve("beta3 beta", depth=3)
        d = res.diagnostics
        # Other eligible chunks fill the candidate window: nothing is observable here.
        assert d.candidates_returned == d.candidates_requested
        assert d.warnings == [] and d.truncated is False
        assert len(res.results) == 3


# --------------------------------------------------------------------------- inconsistent vectors


def _corrupt(c, doc: str, idx: int, case: str) -> None:  # noqa: ANN001
    col = store(c).collection
    got = col.get(ids=[f"{doc}:{idx}"], include=["metadatas", "documents", "embeddings"])
    meta = dict(got["metadatas"][0])
    text = got["documents"][0]
    emb = list(got["embeddings"][0])
    if case == "id_prefix_mismatch":
        # Metadata still names the in-scope document (so Chroma's filter returns it),
        # but the record id claims a different document.
        col.delete(ids=[f"{doc}:{idx}"])
        col.upsert(ids=[f"{'f' * 64}:{idx}"], embeddings=[emb], documents=[text], metadatas=[meta])
        return
    if case == "index_out_of_range":
        meta["chunk_index"] = 999
        col.delete(ids=[f"{doc}:{idx}"])
        col.upsert(ids=[f"{doc}:999"], embeddings=[emb], documents=[text], metadatas=[meta])
        return
    elif case == "text_length_mismatch":
        text = text + " tampered"
    elif case == "empty_text":
        text = ""
    elif case == "non_integer_page":
        meta["page"] = "two"
    col.upsert(ids=[f"{doc}:{idx}"], embeddings=[emb], documents=[text], metadatas=[meta])


CASES = [
    "id_prefix_mismatch",
    "index_out_of_range",
    "text_length_mismatch",
    "empty_text",
    "non_integer_page",
]


@pytest.mark.parametrize("case", CASES)
def test_inconsistent_vector_dropped_without_shortfall(
    tmp_path: Path, emb: KeywordFakeEmbedder, case: str
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        doc = upload(c, "m.txt", multi_chunk_text("alpha"))
        n = doc["chunk_count"]
        assert n >= 3
        _corrupt(c, doc["id"], 0, case)
        # depth = n - 1  ->  R = min(n, 2(n - 1)) = n: every chunk is a candidate, so the
        # corrupted record is examined and enough valid ones remain to fill the depth.
        res = service(c).retrieve("alpha0 alpha", document_ids=[doc["id"]], depth=n - 1)
        d = res.diagnostics
        assert d.dropped_invalid == 1
        assert d.inconsistent_document_ids == [doc["id"]]
        assert d.warnings == ["inconsistent_vectors"]
        assert d.truncated is False
        assert d.truncation_causes == [] and d.truncation_limitations == []
        assert len(res.results) == n - 1
        for r in res.results:  # no invalid evidence returned
            assert r.chunk_index != 0 and r.text and r.char_end - r.char_start == len(r.text)


@pytest.mark.parametrize("case", CASES)
def test_inconsistent_vector_causing_shortfall(
    tmp_path: Path, emb: KeywordFakeEmbedder, case: str
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        doc = upload(c, "one.txt", b"single chunk about alpha")
        assert doc["chunk_count"] == 1
        _corrupt(c, doc["id"], 0, case)
        res = service(c).retrieve("alpha", document_ids=[doc["id"]], depth=1)
        d = res.diagnostics
        assert res.results == []
        assert res.status == "no_results"
        assert d.dropped_invalid == 1
        assert d.inconsistent_document_ids == [doc["id"]]
        assert d.truncated is True
        assert d.truncation_causes == ["integrity_dropped"]
        assert d.truncation_limitations == []


def test_metadata_naming_another_document_is_invisible_to_the_filter(
    tmp_path: Path, emb: KeywordFakeEmbedder
) -> None:
    """A vector whose metadata names another document is excluded by Chroma's `where`
    filter, so it cannot be returned at all; the gap is only observable as under-return
    (a limitation), never asserted as a proven cause."""
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        doc = upload(c, "one.txt", b"single chunk about alpha")
        col = store(c).collection
        got = col.get(ids=[f"{doc['id']}:0"], include=["metadatas", "documents", "embeddings"])
        meta = dict(got["metadatas"][0])
        meta["document_id"] = "f" * 64
        col.upsert(
            ids=[f"{doc['id']}:0"],
            embeddings=[list(got["embeddings"][0])],
            documents=[got["documents"][0]],
            metadatas=[meta],
        )
        res = service(c).retrieve("alpha", document_ids=[doc["id"]], depth=1)
        d = res.diagnostics
        assert res.results == []
        assert (d.candidates_returned, d.dropped_invalid) == (0, 0)
        assert d.truncated and d.truncation_causes == []
        assert d.truncation_limitations == ["store_under_returned"]


def test_inconsistent_vector_logged_without_text(
    tmp_path: Path, emb: KeywordFakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        doc = upload(c, "one.txt", b"single chunk about alpha SECRETMARKER")
        _corrupt(c, doc["id"], 0, "text_length_mismatch")
        service(c).retrieve("alpha", document_ids=[doc["id"]], depth=1)
    assert "failed integrity check" in caplog.text
    assert "SECRETMARKER" not in caplog.text


# --------------------------------------------------------------------------- under-return hook


def test_under_return_with_enough_results_not_truncated(
    tmp_path: Path, emb: KeywordFakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        upload(c, "m.txt", multi_chunk_text("alpha", 400))
        failing(c).query_hook = lambda hits: hits[:-3]
        res = service(c).retrieve("alpha1 alpha", depth=5)  # R = 10, C = 7
        d = res.diagnostics
        assert (d.candidates_requested, d.candidates_returned) == (10, 7)
        assert d.warnings == ["store_under_returned"]
        assert d.truncated is False
        assert d.truncation_causes == [] and d.truncation_limitations == []
        assert len(res.results) == 5
    assert "fewer candidates than requested" in caplog.text


# --------------------------------------------------------------------------- mid-request change


def test_document_leaving_ready_mid_request_shortfall(
    tmp_path: Path, emb: KeywordFakeEmbedder
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        doc = upload(c, "a.txt", STRONG)["id"]

        def hook(hits: list[RawHit]) -> list[RawHit]:
            registry(c).begin_delete(doc)
            return hits

        failing(c).query_hook = hook
        res = service(c).retrieve(QUERY, document_ids=[doc], depth=1)
        d = res.diagnostics
        assert res.results == []
        assert d.dropped_not_ready == 1
        assert d.warnings == ["documents_no_longer_ready"]
        assert d.truncated and d.truncation_causes == ["documents_no_longer_ready"]


def test_document_leaving_ready_mid_request_filled(
    tmp_path: Path, emb: KeywordFakeEmbedder
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        doomed = upload(c, "a.txt", STRONG)["id"]
        upload(c, "b.txt", WEAK)
        upload(c, "c.txt", OTHER)

        def hook(hits: list[RawHit]) -> list[RawHit]:
            assert hits[0].id == f"{doomed}:0"  # the doomed doc is the nearest candidate
            registry(c).begin_delete(doomed)
            return hits

        failing(c).query_hook = hook
        res = service(c).retrieve(QUERY, depth=1)  # R = 2
        d = res.diagnostics
        assert [r.document_id for r in res.results] != [doomed]
        assert len(res.results) == 1
        assert d.dropped_not_ready == 1 and "documents_no_longer_ready" in d.warnings
        assert d.truncated is False and d.truncation_causes == []


# --------------------------------------------------------------------------- scope leak


def test_scope_leak_dropped_and_logged(
    tmp_path: Path, emb: KeywordFakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        a = upload(c, "a.txt", multi_chunk_text("savanna"))["id"]  # several chunks: R = 2
        b = upload(c, "b.txt", STRONG)["id"]
        inner = store(c)

        def leak(hits: list[RawHit]) -> list[RawHit]:
            foreign = inner.query(emb.embed([QUERY])[0], [b], 1)
            return foreign + hits[: max(0, len(hits) - 1)]

        failing(c).query_hook = leak
        res = service(c).retrieve(QUERY, document_ids=[a], depth=1)
        assert [r.document_id for r in res.results] == [a]
        assert res.diagnostics.dropped_invalid == 1
        assert res.diagnostics.inconsistent_document_ids == [b]
    assert "outside validated scope" in caplog.text
    assert any(r.levelno == logging.ERROR for r in caplog.records)


# --------------------------------------------------------------------------- property


def test_property_results_always_in_scope_and_ready(
    tmp_path: Path, emb: KeywordFakeEmbedder
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        ready = [
            upload(c, "r1.txt", b"zebra savanna one")["id"],
            upload(c, "r2.txt", b"zebra migration two")["id"],
            upload(c, "r3.txt", multi_chunk_text("savanna"))["id"],
        ]
        make_failed_with_leftovers(c, "f.txt", STRONG)
        make_deleting(c, "d.txt", b"zebra migration savanna deleting copy")
        make_processing_with_vectors(c, "zebra migration savanna processing", emb.embed)
        ready_set = set(registry(c).ready_ids())
        assert ready_set == set(ready)
        scopes: list[list[str] | None] = [None]
        for k in range(1, len(ready) + 1):
            scopes.extend(list(s) for s in itertools.combinations(ready, k))
        for scope in scopes:
            for depth in (1, 3, 20):
                res = service(c).retrieve(QUERY, document_ids=scope, depth=depth)
                allowed = set(scope) if scope else ready_set
                assert_valid_scope(res, allowed, ready_set)
                assert res.diagnostics.dropped_invalid == 0
        # Leftover vectors of non-ready docs still exist: isolation came from the registry.
        assert store(c).count() > sum(
            registry(c).get(d).chunk_count or 0  # type: ignore[union-attr]
            for d in ready
        )
        # And nothing was repaired by reads.
        assert registry(c).pending_cleanup_count() >= 2


def test_vector_written_for_unknown_document_never_returned(
    tmp_path: Path, emb: KeywordFakeEmbedder
) -> None:
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        ready = upload(c, "a.txt", WEAK)["id"]
        ghost = "e" * 64
        text = "zebra migration savanna ghost"
        store(c).upsert(
            [
                VectorRecord(
                    f"{ghost}:0",
                    text,
                    emb.embed([text])[0],
                    {
                        "document_id": ghost,
                        "chunk_index": 0,
                        "filename": "ghost.txt",
                        "char_start": 0,
                        "char_end": len(text),
                    },
                )
            ]
        )
        res = service(c).retrieve(QUERY, depth=5)
        assert {r.document_id for r in res.results} == {ready}
