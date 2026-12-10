import warnings
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings

from app.stores.vector_store import (
    EMBEDDING_FUNCTION_NAME,
    ChromaVectorStore,
    VectorRecord,
    VectorStoreConfigError,
)

NAME = "document_chunks"


def make(path: Path, model: str = "text-embedding-3-small", dims: int = 4) -> ChromaVectorStore:
    store = ChromaVectorStore(path, NAME, embedding_model=model, embedding_dimensions=dims)
    store.initialise()
    return store


def rec(doc: str, i: int) -> VectorRecord:
    return VectorRecord(
        id=f"{doc}:{i}",
        text=f"chunk {i}",
        embedding=[1.0, float(i), 0.0, 0.0],
        metadata={"document_id": doc, "chunk_index": i},
    )


def test_config_persisted_with_supported_embedding_function(tmp_path: Path) -> None:
    store = make(tmp_path)
    cfg = store._persisted()
    assert cfg["hnsw"]["space"] == "cosine"
    assert cfg["embedding_function"]["type"] == "known"
    assert cfg["embedding_function"]["name"] == EMBEDDING_FUNCTION_NAME
    assert cfg["embedding_function"]["config"] == {
        "model": "text-embedding-3-small",
        "dimensions": 4,
    }


def test_chroma_never_embeds(tmp_path: Path) -> None:
    store = make(tmp_path)
    with pytest.raises(Exception, match="supplies embeddings explicitly"):
        store.collection.add(ids=["x"], documents=["no embedding given"])


def test_upsert_ids_delete(tmp_path: Path) -> None:
    store = make(tmp_path)
    store.upsert([rec("a", i) for i in range(3)] + [rec("b", 0)])
    assert store.ids_for_document("a") == {"a:0", "a:1", "a:2"}
    store.upsert([rec("a", 1)])  # idempotent
    assert store.count() == 4
    store.delete_document("a")
    assert store.ids_for_document("a") == set()
    assert store.ids_for_document("b") == {"b:0"}


def test_upsert_batches_over_limit(tmp_path: Path) -> None:
    store = make(tmp_path)
    store.upsert([rec("a", i) for i in range(1203)])
    assert len(store.ids_for_document("a")) == 1203


def test_model_mismatch_refuses_start(tmp_path: Path) -> None:
    make(tmp_path)
    with pytest.raises(VectorStoreConfigError):
        make(tmp_path, model="text-embedding-3-large")
    with pytest.raises(VectorStoreConfigError):
        make(tmp_path, dims=8)


def _legacy_collection(path: Path, space: str = "cosine", add: bool = False) -> None:
    # Recreates the exact Phase 1B collection shape. Chroma warns about this legacy
    # config by design; the warning is expected here (setup only), not in the code under test.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        col = client.get_or_create_collection(
            NAME, configuration={"hnsw": {"space": space}}, embedding_function=None
        )
        if add:
            col.add(ids=["x:0"], embeddings=[[1.0, 0, 0, 0]], metadatas=[{"document_id": "x"}])


def test_empty_phase1b_collection_is_migrated(tmp_path: Path) -> None:
    _legacy_collection(tmp_path)
    store = make(tmp_path)
    assert store.migrated_legacy_collection is True
    assert store._persisted()["embedding_function"]["name"] == EMBEDDING_FUNCTION_NAME


def test_non_empty_legacy_collection_refuses(tmp_path: Path) -> None:
    _legacy_collection(tmp_path, add=True)
    with pytest.raises(VectorStoreConfigError, match="holds 1 vectors"):
        make(tmp_path)


def test_legacy_l2_collection_is_not_auto_replaced(tmp_path: Path) -> None:
    _legacy_collection(tmp_path, space="l2")
    with pytest.raises(VectorStoreConfigError, match="'l2'"):
        make(tmp_path)
