"""RetrievalService behaviour: ordering, limits, thresholds, empties and failures."""

import math
import sqlite3
from pathlib import Path

import pytest

from app.errors import EmbeddingError, VectorStoreUnavailable
from tests.conftest import running_app
from tests.fakes import FakeEmbedder, KeywordFakeEmbedder, MappedEmbedder
from tests.retrieval_support import (
    DIMS,
    failing,
    retrieval_settings,
    service,
    sha,
    upload,
)


def unit_at(cos: float, dims: int = 8) -> list[float]:
    """Vector at angle arccos(cos) from e0 in the e0/e1 plane."""
    v = [0.0] * dims
    v[0], v[1] = cos, math.sqrt(1 - cos * cos)
    return v


def test_sub_micro_distance_order_preserved_through_chroma(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data", embedding_dimensions=8)
    t1, t2 = "first evidence passage", "second evidence passage"
    id1, id2 = sha(t1.encode()), sha(t2.encode())
    later, earlier = (t1, t2) if id1 > id2 else (t2, t1)
    # The document whose id sorts LATER gets the closer vector (cos 0.7 vs 0.7 - 5e-7).
    emb = MappedEmbedder({"query": unit_at(1.0), later: unit_at(0.7), earlier: unit_at(0.7 - 5e-7)})
    with running_app(s, embedder=emb) as c:
        upload(c, "a.txt", t1.encode())
        upload(c, "b.txt", t2.encode())
        res = service(c).retrieve("query", depth=2)
        d0, d1 = res.results[0].distance, res.results[1].distance
        assert d0 < d1, (d0, d1)
        assert d1 - d0 < 1e-6
        assert res.results[0].document_id == sha(later.encode())
        assert res.results[0].document_id > res.results[1].document_id  # distance beat id order
        assert d0 == pytest.approx(0.3, abs=1e-6)


def test_cosine_order_and_determinism(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data", embedding_dimensions=8)
    texts = {f"passage number {i}": 1 - 0.1 * (i + 1) for i in range(4)}
    emb = MappedEmbedder({"query": unit_at(1.0), **{t: unit_at(c) for t, c in texts.items()}})
    with running_app(s, embedder=emb) as c:
        for i, t in enumerate(texts):
            upload(c, f"{i}.txt", t.encode())
        first = service(c).retrieve("query", depth=4)
        second = service(c).retrieve("query", depth=4)
        dists = [r.distance for r in first.results]
        assert dists == sorted(dists)
        for r, (_t, cos) in zip(first.results, texts.items(), strict=True):
            assert r.distance == pytest.approx(1 - cos, abs=1e-6)
        assert [r.chunk_id for r in first.results] == [r.chunk_id for r in second.results]
        assert [r.rank for r in first.results] == [1, 2, 3, 4]
        assert len(service(c).retrieve("query", depth=2).results) == 2


def test_internal_depth_limits(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data")
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS)) as c:
        upload(c, "a.txt", b"alpha beta gamma")
        assert service(c).retrieve("alpha", depth=21).diagnostics.depth == 21  # internal > 20
        assert service(c).retrieve("alpha", depth=50).diagnostics.depth == 50
        with pytest.raises(ValueError):
            service(c).retrieve("alpha", depth=51)
        with pytest.raises(ValueError):
            service(c).retrieve("alpha", depth=0)


def test_distance_threshold(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data", embedding_dimensions=8, retrieval_max_distance=0.35)
    emb = MappedEmbedder(
        {"query": unit_at(1.0), "near text": unit_at(0.9), "far text": unit_at(0.5)}
    )
    with running_app(s, embedder=emb) as c:
        upload(c, "n.txt", b"near text")
        upload(c, "f.txt", b"far text")
        res = service(c).retrieve("query", depth=2)
        assert [r.text for r in res.results] == ["near text"]
        assert res.max_distance_applied == 0.35
        assert res.diagnostics.filtered_by_distance == 1
        assert res.diagnostics.truncated is False  # intentional filtering is not truncation


def test_threshold_unset_filters_nothing(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data")
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS)) as c:
        upload(c, "a.txt", b"alpha")
        upload(c, "b.txt", b"completely unrelated words")
        res = service(c).retrieve("alpha", depth=5)
        assert len(res.results) == 2 and res.max_distance_applied is None
        assert res.diagnostics.filtered_by_distance == 0


def test_no_results_when_everything_filtered(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data", embedding_dimensions=8, retrieval_max_distance=0.0)
    emb = MappedEmbedder({"query": unit_at(1.0), "some text": unit_at(0.5)})
    with running_app(s, embedder=emb) as c:
        upload(c, "a.txt", b"some text")
        res = service(c).retrieve("query")
        assert (res.status, res.results, res.diagnostics.truncated) == ("no_results", [], False)


def test_no_documents_skips_embedding_and_search(tmp_path: Path) -> None:
    emb = KeywordFakeEmbedder(DIMS)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb, failing=True) as c:
        res = service(c).retrieve("anything at all")
        assert res.status == "no_documents"
        assert res.diagnostics.expected_count == 0 and res.diagnostics.truncated is False
        assert emb.calls == []
        assert failing(c).counts.get("query", 0) == 0


def test_embedding_wrong_shape_and_failure(tmp_path: Path) -> None:
    class WrongDims(KeywordFakeEmbedder):
        def embed(self, texts):  # noqa: ANN001, ANN201
            vecs = super().embed(texts)
            return [v[:-1] for v in vecs] if texts == ["alpha"] else vecs

    with running_app(retrieval_settings(tmp_path / "data"), embedder=WrongDims(DIMS)) as c:
        upload(c, "a.txt", b"alpha beta")
        with pytest.raises(EmbeddingError):
            service(c).retrieve("alpha")

    emb = FakeEmbedder(DIMS, fail_on_call=2)  # call 1 = ingestion, call 2 = query
    with running_app(retrieval_settings(tmp_path / "data2"), embedder=emb) as c:
        upload(c, "a.txt", b"alpha beta")
        with pytest.raises(EmbeddingError) as exc:
            service(c).retrieve("alpha")
        assert exc.value.code == "embedding_unavailable"


def test_chroma_query_failure(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data")
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS), failing=True) as c:
        upload(c, "a.txt", b"alpha beta")
        failing(c).fail_on["query"] = lambda n: True
        with pytest.raises(VectorStoreUnavailable):
            service(c).retrieve("alpha")


def test_registry_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        upload(c, "a.txt", b"alpha beta")

        def broken(*_a: object, **_k: object) -> None:
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(c.app.state.registry, "ready_chunk_counts", broken)
        with pytest.raises(sqlite3.OperationalError):
            service(c).retrieve("alpha")
