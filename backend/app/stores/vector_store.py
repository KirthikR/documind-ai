"""ChromaDB vector store.

Distance metric: cosine *distance* (``d = 1 - cos_sim``, range [0, 2], lower = more similar).
Chroma's default is L2, so the space is set explicitly and verified on every startup.

Embedding function: embeddings are always computed by our own ``Embedder`` and passed in
explicitly. To record that fact with Chroma's supported (non-legacy) API, the collection is
created with ``ExternalEmbeddingFunction``, a registered embedding function whose persisted
config holds the embedding model and dimensions and whose ``__call__`` refuses to embed.
Startup verifies that persisted config against the settings, so changing the embedding
model cannot silently mix vector spaces.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import register_embedding_function

DISTANCE_SPACE = "cosine"
EMBEDDING_FUNCTION_NAME = "documind-external"
UPSERT_BATCH_SIZE = 500

MetadataValue = str | int | float | bool


class VectorStoreConfigError(RuntimeError):
    """The persisted collection does not match the required configuration."""


@register_embedding_function
class ExternalEmbeddingFunction(EmbeddingFunction[Documents]):
    """Marker embedding function: vectors are supplied by the application, never by Chroma."""

    def __init__(self, model: str, dimensions: int) -> None:
        self.model = model
        self.dimensions = dimensions

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 (Chroma's signature)
        raise RuntimeError("DocuMind supplies embeddings explicitly; Chroma must not embed")

    @staticmethod
    def name() -> str:
        return EMBEDDING_FUNCTION_NAME

    def get_config(self) -> dict[str, Any]:
        return {"model": self.model, "dimensions": self.dimensions}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "ExternalEmbeddingFunction":
        return ExternalEmbeddingFunction(config["model"], int(config["dimensions"]))

    def is_legacy(self) -> bool:
        return False

    @staticmethod
    def validate_config(config: dict[str, Any]) -> None:
        if not isinstance(config.get("model"), str) or not isinstance(
            config.get("dimensions"), int
        ):
            raise ValueError("invalid documind-external config")


@dataclass(frozen=True)
class RawHit:
    """One candidate exactly as Chroma returned it (validated later, never trusted)."""

    id: object
    distance: object
    metadata: object
    text: object


@dataclass(frozen=True)
class VectorRecord:
    id: str
    text: str
    embedding: Sequence[float]
    metadata: dict[str, MetadataValue]


class ChromaVectorStore:
    def __init__(
        self,
        path: Path,
        collection_name: str,
        *,
        embedding_model: str,
        embedding_dimensions: int,
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        self._client: Any = None
        self._collection: Any = None
        self.migrated_legacy_collection = False

    # ---------------------------------------------------------------- lifecycle
    def _ef(self) -> ExternalEmbeddingFunction:
        return ExternalEmbeddingFunction(self.embedding_model, self.embedding_dimensions)

    def _existing_config_json(self) -> dict[str, Any] | None:
        # list_collections + configuration_json read the raw persisted config without
        # building (and warning about) a legacy embedding-function object.
        for col in self._client.list_collections():
            if col.name == self.collection_name:
                return dict(col.configuration_json or {})
        return None

    def initialise(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        existing = self._existing_config_json()
        if existing is not None:
            space = (existing.get("hnsw") or {}).get("space")
            if space != DISTANCE_SPACE:
                # Never auto-replace a collection with the wrong metric, even if empty.
                raise VectorStoreConfigError(
                    f"Chroma collection {self.collection_name!r} uses distance space "
                    f"{space!r}; {DISTANCE_SPACE!r} is required. Re-create the collection."
                )
            ef_cfg = existing.get("embedding_function") or {}
            if ef_cfg.get("name") != EMBEDDING_FUNCTION_NAME:
                self._migrate_legacy_collection()
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            configuration={"hnsw": {"space": DISTANCE_SPACE}},
            embedding_function=self._ef(),
        )
        self.verify_configuration()

    def _migrate_legacy_collection(self) -> None:
        """Replace a Phase 1B collection (legacy/no embedding-function config) if empty."""
        count = self._raw_count()
        if count != 0:
            raise VectorStoreConfigError(
                f"Chroma collection {self.collection_name!r} was created without the "
                f"{EMBEDDING_FUNCTION_NAME!r} configuration and holds {count} vectors. "
                "Refusing to modify it automatically; re-index into a new collection."
            )
        self._client.delete_collection(self.collection_name)
        self.migrated_legacy_collection = True

    def _raw_count(self) -> int:
        for col in self._client.list_collections():
            if col.name == self.collection_name:
                return int(col.count())
        return 0

    def _persisted(self) -> dict[str, Any]:
        cfg = self._existing_config_json()
        if cfg is None:
            raise VectorStoreConfigError(f"collection {self.collection_name!r} is missing")
        return cfg

    def distance_space(self) -> str | None:
        return (self._persisted().get("hnsw") or {}).get("space")

    def verify_configuration(self) -> None:
        cfg = self._persisted()
        space = (cfg.get("hnsw") or {}).get("space")
        if space != DISTANCE_SPACE:
            raise VectorStoreConfigError(
                f"Chroma collection {self.collection_name!r} uses distance space {space!r}; "
                f"{DISTANCE_SPACE!r} is required. Re-create the collection (re-index)."
            )
        ef = cfg.get("embedding_function") or {}
        stored = ef.get("config") or {}
        expected = {"model": self.embedding_model, "dimensions": self.embedding_dimensions}
        if ef.get("name") != EMBEDDING_FUNCTION_NAME or stored != expected:
            raise VectorStoreConfigError(
                f"Chroma collection {self.collection_name!r} was built for embeddings "
                f"{stored or ef!r}; settings require {expected!r}. Re-index required."
            )

    # Backwards-compatible name used by Phase 1B code/tests.
    def verify_distance_space(self) -> None:
        self.verify_configuration()

    def check(self) -> None:
        """Raise if Chroma is unreachable or the collection is misconfigured."""
        if self._client is None:
            raise RuntimeError("vector store not initialised")
        self._client.heartbeat()
        self.verify_configuration()

    # ---------------------------------------------------------------- data operations
    @property
    def collection(self) -> Any:
        if self._collection is None:
            raise RuntimeError("vector store not initialised")
        return self._collection

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[start : start + UPSERT_BATCH_SIZE]
            self.collection.upsert(
                ids=[r.id for r in batch],
                embeddings=[list(r.embedding) for r in batch],
                documents=[r.text for r in batch],
                metadatas=[dict(r.metadata) for r in batch],
            )

    def ids_for_document(self, document_id: str) -> set[str]:
        result = self.collection.get(where={"document_id": document_id}, include=[])
        return set(result["ids"])

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return int(self.collection.count())

    def query(
        self, embedding: Sequence[float], document_ids: Sequence[str], n_results: int
    ) -> list[RawHit]:
        """Nearest candidates restricted to ``document_ids`` (caller-validated)."""
        if n_results <= 0 or not document_ids:
            return []
        ids = sorted(document_ids)
        where = {"document_id": ids[0]} if len(ids) == 1 else {"document_id": {"$in": ids}}
        result = self.collection.query(
            query_embeddings=[list(embedding)],
            n_results=n_results,
            where=where,
            include=["distances", "metadatas", "documents"],
        )
        out_ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        hits: list[RawHit] = []
        for i, hit_id in enumerate(out_ids):
            hits.append(
                RawHit(
                    id=hit_id,
                    distance=distances[i] if i < len(distances) else None,
                    metadata=metadatas[i] if i < len(metadatas) else None,
                    text=documents[i] if i < len(documents) else None,
                )
            )
        return hits
