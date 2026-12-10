"""Shared helpers for retrieval tests (real SQLite + real Chroma, fake embeddings)."""

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.retrieval.service import RetrievalService
from app.stores.registry import SQLiteRegistry
from app.stores.vector_store import ChromaVectorStore, VectorRecord
from tests.conftest import make_settings
from tests.fakes import FailingVectorStore

DIMS = 64
TXT = "text/plain"


def retrieval_settings(data_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "embedding_dimensions": DIMS,
        "chunk_size_tokens": 40,
        "chunk_overlap_tokens": 5,
    }
    values.update(overrides)
    return make_settings(data_dir, **values)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def upload(c: TestClient, name: str, data: bytes) -> dict:
    r = c.post("/api/documents", files={"file": (name, data, TXT)})
    assert r.status_code in (200, 201), r.text
    return r.json()


def search(c: TestClient, question: str, **body: object):  # noqa: ANN201
    return c.post("/api/retrieval/search", json={"question": question, **body})


def service(c: TestClient) -> RetrievalService:
    return c.app.state.retrieval_service


def registry(c: TestClient) -> SQLiteRegistry:
    return c.app.state.registry


def store(c: TestClient) -> ChromaVectorStore:
    return c.app.state.vector_store


def failing(c: TestClient) -> FailingVectorStore:
    return c.app.state.service_vector_store


def make_failed_with_leftovers(c: TestClient, name: str, data: bytes) -> str:
    """Phase 2A dirty failure: upsert writes then fails, and cleanup delete fails."""
    fs = failing(c)
    base_del = fs.counts.get("delete_document", 0)
    fs.write_then_fail_upsert = True
    fs.fail_on["upsert"] = lambda n: True
    fs.fail_on["delete_document"] = lambda n: n > base_del + 1  # stale cleanup ok, then fail
    r = c.post("/api/documents", files={"file": (name, data, TXT)})
    assert r.status_code == 503, r.text
    fs.heal()
    doc = sha(data)
    rec = registry(c).get(doc)
    assert rec is not None and rec.status.value == "failed" and rec.needs_vector_cleanup
    assert store(c).ids_for_document(doc), "expected leftover vectors"
    return doc


def make_deleting(c: TestClient, name: str, data: bytes) -> str:
    doc = upload(c, name, data)["id"]
    fs = failing(c)
    fs.fail_on["delete_document"] = lambda n: True
    assert c.delete(f"/api/documents/{doc}").status_code == 503
    fs.heal()
    assert registry(c).get(doc).status.value == "deleting"  # type: ignore[union-attr]
    return doc


def make_processing_with_vectors(c: TestClient, text: str, embed) -> str:  # noqa: ANN001
    data = text.encode()
    doc = sha(data)
    registry(c).claim(
        doc,
        filename="processing.txt",
        content_type=TXT,
        size_bytes=len(data),
        embedding_model="text-embedding-3-small",
    )
    store(c).upsert(
        [
            VectorRecord(
                f"{doc}:0",
                text,
                embed([text])[0],
                {
                    "document_id": doc,
                    "chunk_index": 0,
                    "filename": "processing.txt",
                    "char_start": 0,
                    "char_end": len(text),
                    "token_count": 1,
                },
            )
        ]
    )
    return doc
