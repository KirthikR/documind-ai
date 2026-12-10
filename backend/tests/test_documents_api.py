"""Document API: ingestion, duplicates, validation, failures, recovery and deletion.

Real SQLite + real Chroma on tmp_path; FakeEmbedder; FailingVectorStore for injected
Chroma faults. Functional tests use TestClient (body buffering is irrelevant here);
true streaming behaviour is covered by test_upload_streaming.py over raw ASGI.
"""

import hashlib
import logging
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import InvalidMultipart
from app.ingestion.validation import sanitise_filename
from app.stores.registry import DocumentStatus, SQLiteRegistry
from app.stores.vector_store import ChromaVectorStore, VectorRecord
from tests.conftest import TEST_DIMS, TEST_KEY, make_doc_settings, running_app
from tests.fakes import FailingVectorStore, FakeEmbedder, make_pdf, words

TXT = "text/plain"
PDF = "application/pdf"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:  # overrides conftest: Phase 2A test settings
    return make_doc_settings(tmp_path / "data")


def upload(c: TestClient, name: str, data: bytes, ctype: str = TXT):  # noqa: ANN201
    return c.post("/api/documents", files={"file": (name, data, ctype)})


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tmp_files(settings: Settings) -> list[Path]:
    return list(settings.tmp_dir.iterdir())


def store_of(c: TestClient):  # noqa: ANN201
    return c.app.state.vector_store


def registry_of(c: TestClient) -> SQLiteRegistry:
    return c.app.state.registry


def assert_invariants(c: TestClient) -> None:
    """Property: no non-ready unflagged row has vectors; ready rows have exactly theirs."""
    reg, store = registry_of(c), store_of(c)
    for rec in reg.list_all():
        ids = store.ids_for_document(rec.id)
        if rec.status is DocumentStatus.READY:
            assert not rec.needs_vector_cleanup
            assert ids == {f"{rec.id}:{i}" for i in range(rec.chunk_count or 0)}
        elif not rec.needs_vector_cleanup:
            assert ids == set(), f"{rec.status} row without flag still has vectors"
    assert reg.ready_ids() == {r.id for r in reg.list_all() if r.status is DocumentStatus.READY}


def assert_503(r, document_id: str) -> None:  # noqa: ANN001
    assert r.status_code == 503
    assert r.headers["retry-after"] == "5"
    assert r.json() == {
        "error": {
            "code": "vector_store_unavailable",
            "message": "The vector store is unavailable; retry later",
            "document_id": document_id,
        }
    }


TEXT = (words(1200, "alpha") + "\n\n" + words(300, "omega")).encode()


# --------------------------------------------------------------------------- happy paths


def test_upload_txt_ready(settings: Settings) -> None:
    with running_app(settings) as c:
        r = upload(c, "notes.txt", TEXT)
        assert r.status_code == 201, r.text
        body = r.json()
        assert body["id"] == sha(TEXT)
        assert body["status"] == "ready"
        assert body["duplicate"] is False
        assert body["page_count"] is None
        assert body["chunk_count"] >= 2
        assert body["embedding_model"] == "text-embedding-3-small"
        meta = store_of(c).collection.get(where={"document_id": body["id"]}, include=["metadatas"])
        assert all("page" not in m for m in meta["metadatas"])
        assert c.get(f"/api/documents/{body['id']}").json()["status"] == "ready"
        assert [d["id"] for d in c.get("/api/documents").json()["documents"]] == [body["id"]]
        assert c.app.state.document_service.ready_document_ids() == {body["id"]}
        assert tmp_files(settings) == []
        assert_invariants(c)


def test_upload_pdf_page_metadata(settings: Settings, tmp_path: Path) -> None:
    pages = ["Page one talks about apples.", "", "Page three is about cherries."]
    data = make_pdf(tmp_path / "f.pdf", pages)
    with running_app(settings) as c:
        r = upload(c, "fruit.pdf", data, PDF)
        assert r.status_code == 201, r.text
        assert (r.json()["page_count"], r.json()["chunk_count"]) == (3, 2)
        got = store_of(c).collection.get(
            where={"document_id": sha(data)}, include=["metadatas", "documents"]
        )
        by_page = {m["page"]: d for m, d in zip(got["metadatas"], got["documents"], strict=True)}
        assert by_page == {1: "Page one talks about apples.", 3: "Page three is about cherries."}
        assert all(m["filename"] == "fruit.pdf" for m in got["metadatas"])


def test_duplicate_is_idempotent(settings: Settings) -> None:
    embedder = FakeEmbedder(TEST_DIMS)
    with running_app(settings, embedder=embedder) as c:
        first = upload(c, "a.txt", TEXT)
        calls = len(embedder.calls)
        second = upload(c, "renamed.txt", TEXT)
        assert second.status_code == 200
        assert second.json()["duplicate"] is True
        assert second.json()["filename"] == "a.txt"  # original record returned
        assert second.json()["id"] == first.json()["id"]
        assert len(embedder.calls) == calls  # no re-embedding
        assert len(c.get("/api/documents").json()["documents"]) == 1
        assert tmp_files(settings) == []


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("name", "data", "ctype", "status", "code"),
    [
        ("a.docx", b"PK\x03\x04", "application/vnd.openxmlformats", 415, "unsupported_file_type"),
        ("a.txt", b"hello", PDF, 415, "unsupported_file_type"),
        ("a.pdf", b"%PDF-1.7 x", TXT, 415, "unsupported_file_type"),
        ("a.pdf", b"just text, no signature", PDF, 422, "invalid_file"),
        ("a.txt", b"%PDF-1.7\n...", TXT, 422, "invalid_file"),
        ("a.txt", b"", TXT, 422, "invalid_file"),
        ("a.txt", "caf\xe9".encode("latin-1"), TXT, 422, "invalid_file"),
    ],
)
def test_validation_rejections_leave_no_trace(
    settings: Settings, name: str, data: bytes, ctype: str, status: int, code: str
) -> None:
    with running_app(settings) as c:
        r = upload(c, name, data, ctype)
        assert r.status_code == status, r.text
        assert r.json()["error"]["code"] == code
        assert c.get("/api/documents").json()["documents"] == []
        assert tmp_files(settings) == []


def test_encrypted_and_page_limit(tmp_path: Path) -> None:
    s = make_doc_settings(tmp_path / "data", max_pdf_pages=2)
    enc = make_pdf(tmp_path / "e.pdf", ["secret"], encrypt=True)
    big = make_pdf(tmp_path / "b.pdf", ["a", "b", "c"])
    with running_app(s) as c:
        assert upload(c, "e.pdf", enc, PDF).json()["error"]["code"] == "encrypted_pdf"
        assert upload(c, "b.pdf", big, PDF).json()["error"]["code"] == "too_many_pages"
        assert c.get("/api/documents").json()["documents"] == []


def test_too_many_chunks(tmp_path: Path) -> None:
    s = make_doc_settings(tmp_path / "data", max_chunks_per_document=1)
    with running_app(s) as c:
        r = upload(c, "a.txt", TEXT)
        assert (r.status_code, r.json()["error"]["code"]) == (422, "too_many_chunks")
        assert c.get("/api/documents").json()["documents"] == []


def test_filename_path_components_stripped(settings: Settings) -> None:
    with running_app(settings) as c:
        r = upload(c, "../../etc/passwd.txt", b"hello world")
        assert r.json()["filename"] == "passwd.txt"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("pass\x07wd.txt", "passwd.txt"),
        ("C:\\Users\\me\\notes.txt", "notes.txt"),
        ("  spaced.txt  ", "spaced.txt"),
        ("a" * 300 + ".txt", "a" * 251 + ".txt"),
    ],
)
def test_sanitise_filename(raw: str, expected: str) -> None:
    assert sanitise_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", "dir/", "\x01\x02"])
def test_sanitise_filename_rejects(raw: str) -> None:
    with pytest.raises(InvalidMultipart):
        sanitise_filename(raw)


# --------------------------------------------------------------------------- embedding failure


def test_embedding_failure_then_retry(settings: Settings) -> None:
    embedder = FakeEmbedder(TEST_DIMS, fail_on_call=1)
    with running_app(settings, embedder=embedder) as c:
        r = upload(c, "a.txt", TEXT)
        assert r.status_code == 502
        assert r.json()["error"]["code"] == "embedding_unavailable"
        assert r.json()["error"]["document_id"] == sha(TEXT)
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.error_code, rec.needs_vector_cleanup) == (
            DocumentStatus.FAILED,
            "embedding_unavailable",
            False,
        )
        assert_invariants(c)

        r2 = upload(c, "a.txt", TEXT)
        assert r2.status_code == 201
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None and (rec.status, rec.attempts) == (DocumentStatus.READY, 2)
        assert_invariants(c)
        assert tmp_files(settings) == []


# --------------------------------------------------------------------------- Chroma failures


def test_upsert_failure_with_clean_cleanup(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        fs: FailingVectorStore = c.app.state.service_vector_store
        fs.fail_on["upsert"] = lambda n: n == 1
        r = upload(c, "a.txt", TEXT)
        assert_503(r, sha(TEXT))
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.error_code, rec.needs_vector_cleanup) == (
            DocumentStatus.FAILED,
            "vector_store_unavailable",
            False,
        )
        assert store_of(c).ids_for_document(sha(TEXT)) == set()
        assert_invariants(c)


def _dirty_failure(c: TestClient) -> FailingVectorStore:
    """Upsert partially writes then fails, and the follow-up cleanup delete fails too."""
    fs: FailingVectorStore = c.app.state.service_vector_store
    fs.write_then_fail_upsert = True
    fs.fail_on["upsert"] = lambda n: n == 1
    fs.fail_on["delete_document"] = lambda n: n >= 2  # 1st = stale cleanup ok, then fail
    r = upload(c, "a.txt", TEXT)
    assert_503(r, sha(TEXT))
    return fs


def test_upsert_and_cleanup_both_fail_then_restart_recovers(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        _dirty_failure(c)
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.needs_vector_cleanup) == (DocumentStatus.FAILED, True)
        assert store_of(c).ids_for_document(sha(TEXT))  # leftovers exist...
        assert registry_of(c).ready_ids() == set()  # ...but are never retrievable
        ready = c.get("/api/health/ready").json()
        assert (ready["status"], ready["pending_vector_cleanup"]) == ("ready", 1)
        assert_invariants(c)

    with running_app(settings) as c:  # restart with a healthy store
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.needs_vector_cleanup) == (DocumentStatus.FAILED, False)
        assert store_of(c).ids_for_document(sha(TEXT)) == set()
        assert c.get("/api/health/ready").json()["pending_vector_cleanup"] == 0
        assert_invariants(c)


def test_dirty_failure_recovered_by_retry_upload(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        fs = _dirty_failure(c)
        fs.heal()
        r = upload(c, "a.txt", TEXT)
        assert r.status_code == 201
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.attempts, rec.needs_vector_cleanup) == (
            DocumentStatus.READY,
            2,
            False,
        )
        assert_invariants(c)


def test_retry_cleanup_failure_never_embeds(settings: Settings) -> None:
    embedder = FakeEmbedder(TEST_DIMS)
    with running_app(settings, embedder=embedder, failing=True) as c:
        fs = _dirty_failure(c)
        calls = len(embedder.calls)
        fs.fail_on["delete_document"] = lambda n: True
        r = upload(c, "a.txt", TEXT)
        assert_503(r, sha(TEXT))
        assert len(embedder.calls) == calls
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.needs_vector_cleanup, rec.attempts) == (
            DocumentStatus.FAILED,
            True,
            2,
        )
        assert tmp_files(settings) == []
        assert_invariants(c)


def test_verification_mismatch_never_ready(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        c.app.state.service_vector_store.drop_one_on_upsert = True
        r = upload(c, "a.txt", TEXT)
        assert_503(r, sha(TEXT))
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.error_code, rec.needs_vector_cleanup) == (
            DocumentStatus.FAILED,
            "vector_verification_failed",
            False,
        )
        assert store_of(c).ids_for_document(sha(TEXT)) == set()
        assert_invariants(c)


def test_verification_read_failure(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        # 1st ids call = stale-cleanup verification; 2nd = post-upsert verification.
        c.app.state.service_vector_store.fail_on["ids_for_document"] = lambda n: n == 2
        assert_503(upload(c, "a.txt", TEXT), sha(TEXT))
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None and rec.status is DocumentStatus.FAILED
        assert_invariants(c)


def _seed_processing_with_vectors(settings: Settings, doc_id: str, n: int = 3) -> None:
    """Simulate a crash mid-ingest: a `processing` row plus partial vectors, no app running."""
    reg = SQLiteRegistry(settings.sqlite_path)
    reg.initialise()
    reg.claim(
        doc_id,
        filename="x.txt",
        content_type=TXT,
        size_bytes=1,
        embedding_model="text-embedding-3-small",
    )
    store = ChromaVectorStore(
        settings.chroma_dir,
        settings.chroma_collection,
        embedding_model=settings.openai_embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
    )
    store.initialise()
    store.upsert(
        [
            VectorRecord(f"{doc_id}:{i}", "t", [1.0] * TEST_DIMS, {"document_id": doc_id})
            for i in range(n)
        ]
    )


def test_interrupted_processing_with_failing_cleanup_at_startup(settings: Settings) -> None:
    doc = "c" * 64
    settings.data_dir.mkdir(parents=True)
    _seed_processing_with_vectors(settings, doc)

    def always_fail_delete(fs: FailingVectorStore) -> None:
        fs.fail_on["delete_document"] = lambda n: True

    with running_app(settings, configure=always_fail_delete) as c:  # startup still succeeds
        rec = registry_of(c).get(doc)
        assert rec is not None
        assert (rec.status, rec.error_code, rec.needs_vector_cleanup) == (
            DocumentStatus.FAILED,
            "interrupted",
            True,
        )
        ready = c.get("/api/health/ready")
        assert ready.status_code == 200
        assert ready.json()["pending_vector_cleanup"] == 1
        assert registry_of(c).ready_ids() == set()

    with running_app(settings) as c:
        rec = registry_of(c).get(doc)
        assert rec is not None and rec.needs_vector_cleanup is False
        assert store_of(c).ids_for_document(doc) == set()
        assert_invariants(c)


def test_per_request_sweep_is_bounded(settings: Settings) -> None:
    ids = [f"{i:064x}" for i in range(1, 8)]
    with running_app(settings) as c:
        reg, store = registry_of(c), store_of(c)
        for d in ids:
            reg.claim(
                d,
                filename="x.txt",
                content_type=TXT,
                size_bytes=1,
                embedding_model="text-embedding-3-small",
            )
            store.upsert([VectorRecord(f"{d}:0", "t", [1.0] * TEST_DIMS, {"document_id": d})])
            reg.mark_failed(d, error_code="e", error_message="m", vectors_clean=False)
        assert upload(c, "a.txt", b"small doc").status_code == 201
        flagged = [r.id for r in reg.flagged_for_cleanup()]
        assert flagged == ids[5:]  # oldest five resolved, two remain
        for d in ids[:5]:
            assert store.ids_for_document(d) == set()
        assert_invariants(c)


def test_sqlite_failure_after_chroma_success_recovers_on_restart(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running_app(settings, raise_server_exceptions=False) as c:
        reg = registry_of(c)

        def broken(*_a: object, **_k: object) -> None:
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(reg, "mark_ready", broken)
        monkeypatch.setattr(reg, "mark_failed", broken)
        r = upload(c, "a.txt", TEXT)
        assert (r.status_code, r.json()["error"]["code"]) == (500, "internal_error")
        rec = reg.get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.needs_vector_cleanup) == (DocumentStatus.PROCESSING, True)
        assert reg.ready_ids() == set()
        monkeypatch.undo()

    with running_app(settings) as c:
        rec = registry_of(c).get(sha(TEXT))
        assert rec is not None
        assert (rec.status, rec.error_code, rec.needs_vector_cleanup) == (
            DocumentStatus.FAILED,
            "interrupted",
            False,
        )
        assert_invariants(c)
        assert upload(c, "a.txt", TEXT).status_code == 201  # retry works


# --------------------------------------------------------------------------- deletion


def test_delete_ready(settings: Settings) -> None:
    with running_app(settings) as c:
        doc = upload(c, "a.txt", TEXT).json()["id"]
        assert c.delete(f"/api/documents/{doc}").status_code == 204
        assert c.get(f"/api/documents/{doc}").status_code == 404
        assert store_of(c).ids_for_document(doc) == set()
        assert_invariants(c)


def test_delete_failure_then_retry(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        doc = upload(c, "a.txt", TEXT).json()["id"]
        fs: FailingVectorStore = c.app.state.service_vector_store
        fs.fail_on["delete_document"] = lambda n: True
        assert_503(c.delete(f"/api/documents/{doc}"), doc)
        rec = registry_of(c).get(doc)
        assert rec is not None
        assert (rec.status, rec.needs_vector_cleanup) == (DocumentStatus.DELETING, True)
        assert c.get(f"/api/documents/{doc}").json()["status"] == "deleting"
        assert registry_of(c).ready_ids() == set()
        # Re-uploading while deleting is refused
        assert upload(c, "a.txt", TEXT).json()["error"]["code"] == "deletion_in_progress"
        fs.heal()
        assert c.delete(f"/api/documents/{doc}").status_code == 204
        assert registry_of(c).get(doc) is None
        assert_invariants(c)


def test_deleting_row_removed_by_startup_sweep(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        doc = upload(c, "a.txt", TEXT).json()["id"]
        c.app.state.service_vector_store.fail_on["delete_document"] = lambda n: True
        assert c.delete(f"/api/documents/{doc}").status_code == 503
    with running_app(settings) as c:
        assert registry_of(c).get(doc) is None  # removed, not left with a cleared flag
        assert store_of(c).ids_for_document(doc) == set()
        assert_invariants(c)


def test_deleting_row_removed_by_request_sweep(settings: Settings) -> None:
    with running_app(settings, failing=True) as c:
        doc = upload(c, "a.txt", TEXT).json()["id"]
        fs: FailingVectorStore = c.app.state.service_vector_store
        fs.fail_on["delete_document"] = lambda n: True
        assert c.delete(f"/api/documents/{doc}").status_code == 503
        fs.heal()
        assert upload(c, "b.txt", b"another doc").status_code == 201
        assert registry_of(c).get(doc) is None
        assert_invariants(c)


def test_delete_processing_conflict_and_not_found(settings: Settings) -> None:
    with running_app(settings) as c:
        doc = "d" * 64
        registry_of(c).claim(
            doc,
            filename="x.txt",
            content_type=TXT,
            size_bytes=1,
            embedding_model="text-embedding-3-small",
        )
        r = c.delete(f"/api/documents/{doc}")
        assert (r.status_code, r.json()["error"]["code"]) == (409, "ingestion_in_progress")
        assert c.delete(f"/api/documents/{'e' * 64}").status_code == 404
        assert c.delete("/api/documents/not-a-hash").status_code == 404
        assert c.get("/api/documents/NOTHEX").status_code == 404


def test_upload_while_processing_conflict(settings: Settings) -> None:
    with running_app(settings) as c:
        registry_of(c).claim(
            sha(TEXT),
            filename="a.txt",
            content_type=TXT,
            size_bytes=1,
            embedding_model="text-embedding-3-small",
        )
        r = upload(c, "a.txt", TEXT)
        assert r.status_code == 409
        assert r.json()["error"] == {
            "code": "ingestion_in_progress",
            "message": "Document is being processed",
            "document_id": sha(TEXT),
        }


# --------------------------------------------------------------------------- log hygiene


def test_logs_never_contain_document_text_or_key(
    settings: Settings, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    marker = "ZEBRA_SECRET_MARKER_7781"
    caplog.set_level(logging.DEBUG)
    with running_app(settings, failing=True) as c:
        upload(c, "a.txt", f"{marker} {words(50)}".encode())
        c.app.state.service_vector_store.fail_on["upsert"] = lambda n: True
        upload(c, "b.txt", f"{marker} other {words(50)}".encode())
    out, err = capfd.readouterr()
    for blob in (caplog.text, out, err):
        assert marker not in blob
        assert TEST_KEY not in blob
