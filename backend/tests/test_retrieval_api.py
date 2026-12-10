"""POST /api/retrieval/search: contract, error codes, request ids and log hygiene."""

import logging
from pathlib import Path

import pytest

from tests.conftest import TEST_KEY, running_app
from tests.fakes import FakeEmbedder, KeywordFakeEmbedder
from tests.retrieval_support import (
    DIMS,
    failing,
    make_deleting,
    retrieval_settings,
    search,
    upload,
)


def test_end_to_end_search(tmp_path: Path) -> None:
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        a = upload(c, "zebra.txt", b"Zebras migrate across the savanna every year.")
        upload(c, "finance.txt", b"Quarterly finance figures rose by five percent.")
        r = search(c, "When do zebras migrate across the savanna?", top_k=2)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "ok"
        assert body["distance_metric"] == "cosine"
        top = body["results"][0]
        assert (top["rank"], top["document_id"], top["filename"]) == (1, a["id"], "zebra.txt")
        assert top["page"] is None and top["chunk_id"] == f"{a['id']}:0"
        assert body["results"][0]["distance"] <= body["results"][1]["distance"]
        assert set(body["diagnostics"]) == {
            "depth",
            "eligible_chunk_count",
            "expected_count",
            "candidates_requested",
            "candidates_returned",
            "dropped_invalid",
            "dropped_not_ready",
            "filtered_by_distance",
            "inconsistent_document_ids",
            "warnings",
            "truncated",
            "truncation_causes",
            "truncation_limitations",
        }
        assert set(body["timings_ms"]) == {"embed", "search", "total"}
        assert body["searched_document_count"] == 2


def test_default_top_k_and_no_documents(tmp_path: Path) -> None:
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        body = search(c, "anything").json()
        assert body["status"] == "no_documents" and body["results"] == []
        assert body["diagnostics"]["depth"] == 5  # RETRIEVAL_TOP_K default


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"question": ""}, 422, "invalid_query"),
        ({"question": "?!"}, 422, "invalid_query"),
        ({"question": "a" * 2001}, 422, "invalid_query"),
        ({"question": "ok", "top_k": 21}, 422, "validation_error"),  # public limit
        ({"question": "ok", "top_k": 0}, 422, "validation_error"),
        ({"question": "ok", "depth": 50}, 422, "validation_error"),  # internal knob not exposed
        ({"question": "ok", "extra": 1}, 422, "validation_error"),
        ({"question": "ok", "document_ids": ["NOT-HEX"]}, 422, "invalid_query"),
        ({"question": "ok", "document_ids": []}, 422, "invalid_query"),
        (
            {"question": "ok", "document_ids": ["a" * 64] * 1 + [f"{i:064x}" for i in range(50)]},
            422,
            "invalid_query",
        ),
        ({"question": "ok", "document_ids": ["e" * 64]}, 404, "not_found"),
    ],
)
def test_error_contract(tmp_path: Path, payload: dict, status: int, code: str) -> None:
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        upload(c, "a.txt", b"some text")
        r = c.post("/api/retrieval/search", json=payload)
        assert r.status_code == status, r.text
        assert r.json()["error"]["code"] == code
        if code == "not_found":
            assert r.json()["error"]["document_id"] == "e" * 64


def test_not_ready_scope_409(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data")
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS), failing=True) as c:
        doc = make_deleting(c, "d.txt", b"deleting document text")
        r = search(c, "text", document_ids=[doc])
        assert r.status_code == 409
        assert r.json()["error"] == {
            "code": "document_not_ready",
            "message": "Document is not ready for retrieval",
            "document_id": doc,
        }


def test_embedding_failure_502(tmp_path: Path) -> None:
    emb = FakeEmbedder(DIMS, fail_on_call=2)
    with running_app(retrieval_settings(tmp_path / "data"), embedder=emb) as c:
        upload(c, "a.txt", b"some text")
        r = search(c, "some")
        assert (r.status_code, r.json()["error"]["code"]) == (502, "embedding_unavailable")


def test_vector_store_failure_503(tmp_path: Path) -> None:
    s = retrieval_settings(tmp_path / "data")
    with running_app(s, embedder=KeywordFakeEmbedder(DIMS), failing=True) as c:
        upload(c, "a.txt", b"some text")
        failing(c).fail_on["query"] = lambda n: True
        r = search(c, "some")
        assert r.status_code == 503
        assert r.headers["retry-after"] == "5"
        assert r.json() == {
            "error": {
                "code": "vector_store_unavailable",
                "message": "The vector store is unavailable; retry later",
            }
        }


def test_request_id_header_matches_body(tmp_path: Path) -> None:
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        upload(c, "a.txt", b"some text")
        r = c.post(
            "/api/retrieval/search", json={"question": "some"}, headers={"X-Request-ID": "eval-42"}
        )
        assert r.headers["x-request-id"] == "eval-42"
        assert r.json()["request_id"] == "eval-42"
        r2 = search(c, "some")
        assert r2.json()["request_id"] == r2.headers["x-request-id"]
        assert len(r2.headers["x-request-id"]) == 32


def test_logs_never_contain_question_or_chunk_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level(logging.DEBUG)
    with running_app(
        retrieval_settings(tmp_path / "data"), embedder=KeywordFakeEmbedder(DIMS)
    ) as c:
        upload(c, "a.txt", b"DOCMARKER_5521 lives inside this document")
        r = search(c, "where is QUESTIONMARKER_9917 DOCMARKER_5521")
        assert r.status_code == 200
    out, err = capfd.readouterr()
    assert "retrieval completed" in caplog.text  # capture is genuinely active
    for blob in (caplog.text, out, err):
        assert "QUESTIONMARKER_9917" not in blob
        assert "DOCMARKER_5521" not in blob
        assert TEST_KEY not in blob
