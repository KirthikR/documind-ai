"""Document ingestion, deletion and recovery orchestration.

Invariants (see docs/architecture.md):
1. Only ``ready`` documents are retrievable (``ready_document_ids``).
2. ``ready`` only after the stored vector id-set equals exactly {id:0 .. id:n-1}.
3. ``needs_vector_cleanup`` is set before every vector write and cleared only after a
   verified cleanup, or atomically with the transition to ``ready``.
4. A ``deleting`` row is removed only after a verified vector delete.

Logs carry document ids, sizes, counts and error codes only: never document text,
filenames or secrets.
"""

import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from app.config import Settings
from app.errors import (
    DocumentNotFound,
    EmbeddingError,
    IngestionInProgress,
    InvalidDocument,
    VectorStoreUnavailable,
)
from app.ingestion.chunking import Chunk, chunk_pages
from app.ingestion.extract import extract
from app.ingestion.tokenizer import Tokenizer
from app.ingestion.upload import ReceivedFile
from app.ingestion.validation import validate_file
from app.services.embeddings import Embedder
from app.stores.registry import (
    ClaimOutcome,
    DocumentRecord,
    DocumentStatus,
    SQLiteRegistry,
    TransitionConflict,
)
from app.stores.vector_store import VectorRecord

logger = logging.getLogger(__name__)
T = TypeVar("T")


class VectorStore(Protocol):
    def upsert(self, records: list[VectorRecord]) -> None: ...
    def ids_for_document(self, document_id: str) -> set[str]: ...
    def delete_document(self, document_id: str) -> None: ...


class _VectorStoreFailure(Exception):
    """Internal: any exception raised by the vector store, or a verification mismatch."""

    def __init__(self, registry_code: str) -> None:
        super().__init__(registry_code)
        self.registry_code = registry_code


@dataclass(frozen=True)
class IngestResult:
    document: DocumentRecord
    duplicate: bool


def chunk_id(document_id: str, index: int) -> str:
    return f"{document_id}:{index}"


class DocumentService:
    def __init__(
        self,
        *,
        settings: Settings,
        registry: SQLiteRegistry,
        vector_store: VectorStore,
        embedder: Embedder,
        tokenizer: Tokenizer,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.vector_store = vector_store
        self.embedder = embedder
        self.tokenizer = tokenizer

    # ------------------------------------------------------------------ helpers
    def _vs(self, fn: Callable[..., T], *args: Any) -> T:
        try:
            return fn(*args)
        except Exception as exc:
            logger.warning(
                "vector store operation failed",
                extra={"operation": getattr(fn, "__name__", "?"), "error": type(exc).__name__},
            )
            raise _VectorStoreFailure("vector_store_unavailable") from exc

    def cleanup_vectors(self, document_id: str) -> bool:
        """Delete all vectors for ``document_id`` and verify none remain."""
        try:
            self._vs(self.vector_store.delete_document, document_id)
            remaining = self._vs(self.vector_store.ids_for_document, document_id)
        except _VectorStoreFailure:
            return False
        if remaining:
            logger.warning(
                "vector cleanup incomplete",
                extra={"document_id": document_id, "remaining": len(remaining)},
            )
            return False
        return True

    def _fail(self, document_id: str, code: str, message: str) -> None:
        clean = self.cleanup_vectors(document_id)
        try:
            self.registry.mark_failed(
                document_id, error_code=code, error_message=message, vectors_clean=clean
            )
        except Exception:
            # Row stays `processing` (flag set); startup reconciliation recovers it.
            logger.exception("could not mark document failed", extra={"document_id": document_id})
            raise
        logger.warning(
            "ingestion failed",
            extra={"document_id": document_id, "error_code": code, "vectors_clean": clean},
        )

    # ------------------------------------------------------------------ queries
    def list_documents(self) -> list[DocumentRecord]:
        return self.registry.list_all()

    def get_document(self, document_id: str) -> DocumentRecord:
        rec = self.registry.get(document_id)
        if rec is None:
            raise DocumentNotFound()
        return rec

    def ready_document_ids(self) -> set[str]:
        """The only document ids retrieval (Phase 2B) may use."""
        return self.registry.ready_ids()

    # ------------------------------------------------------------------ ingestion
    def ingest(self, received: ReceivedFile) -> IngestResult:
        started = time.monotonic()
        validated = validate_file(
            received.path,
            raw_filename=received.filename,
            declared_type=received.declared_type,
            size=received.size,
        )
        document_id = received.sha256

        self.sweep(limit=self.settings.cleanup_sweep_limit)

        existing = self.registry.get(document_id)
        if existing is not None and existing.status is DocumentStatus.READY:
            return IngestResult(existing, duplicate=True)

        # Deterministic content work happens before any registry row exists.
        extracted = extract(
            received.path, validated.content_type, max_pdf_pages=self.settings.max_pdf_pages
        )
        chunks = chunk_pages(
            extracted.pages,
            self.tokenizer,
            chunk_size=self.settings.chunk_size_tokens,
            overlap=self.settings.chunk_overlap_tokens,
        )
        if not chunks:
            raise InvalidDocument(code="no_extractable_text", message="No extractable text found")
        if len(chunks) > self.settings.max_chunks_per_document:
            raise InvalidDocument(
                code="too_many_chunks",
                message="The document is too large to index",
            )

        outcome, record = self.registry.claim(
            document_id,
            filename=validated.filename,
            content_type=validated.content_type,
            size_bytes=received.size,
            embedding_model=self.settings.embedding_model,
        )
        if outcome is ClaimOutcome.ALREADY_READY:
            return IngestResult(record, duplicate=True)
        if outcome is ClaimOutcome.IN_PROGRESS:
            raise IngestionInProgress(document_id=document_id)
        if outcome is ClaimOutcome.DELETING:
            raise IngestionInProgress(
                code="deletion_in_progress",
                message="Document is being deleted; retry later",
                document_id=document_id,
            )

        self._index(record, chunks, extracted.page_count)
        final = self.get_document(document_id)
        logger.info(
            "document ingested",
            extra={
                "document_id": document_id,
                "size_bytes": received.size,
                "page_count": extracted.page_count,
                "chunk_count": len(chunks),
                "attempts": final.attempts,
                "duration_ms": round((time.monotonic() - started) * 1000),
            },
        )
        return IngestResult(final, duplicate=False)

    def _index(self, record: DocumentRecord, chunks: list[Chunk], page_count: int | None) -> None:
        document_id = record.id
        try:
            # 1. Remove any stale vectors (retry of a failed document) before embedding.
            if not self.cleanup_vectors(document_id):
                raise _VectorStoreFailure("vector_store_unavailable")

            # 2. Embed.
            vectors = self.embedder.embed_documents([c.text for c in chunks])
            if len(vectors) != len(chunks):
                raise EmbeddingError(message="Embedding count did not match chunk count")

            # 3. Flag, then write.
            self.registry.mark_vectors_pending(document_id)
            records = [
                VectorRecord(
                    id=chunk_id(document_id, c.chunk_index),
                    text=c.text,
                    embedding=v,
                    metadata=self._metadata(record, c),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ]
            self._vs(self.vector_store.upsert, records)

            # 4. Verify the exact id set, then ready (clears the flag atomically).
            stored = self._vs(self.vector_store.ids_for_document, document_id)
            expected = {chunk_id(document_id, c.chunk_index) for c in chunks}
            if stored != expected:
                logger.error(
                    "vector verification mismatch",
                    extra={
                        "document_id": document_id,
                        "expected": len(expected),
                        "stored": len(stored),
                    },
                )
                raise _VectorStoreFailure("vector_verification_failed")
            self.registry.mark_ready(document_id, page_count=page_count, chunk_count=len(chunks))
        except EmbeddingError as exc:
            self._fail(document_id, exc.code, exc.message)
            exc.document_id = document_id
            raise
        except _VectorStoreFailure as exc:
            self._fail(
                document_id, exc.registry_code, "The vector store was unavailable; retry the upload"
            )
            raise VectorStoreUnavailable(document_id=document_id) from exc
        except Exception:
            # If even this fails it is already logged; startup reconciliation recovers it.
            with contextlib.suppress(Exception):
                self._fail(document_id, "internal_error", "Unexpected processing error")
            raise

    @staticmethod
    def _metadata(record: DocumentRecord, chunk: Chunk) -> dict[str, str | int]:
        meta: dict[str, str | int] = {
            "document_id": record.id,
            "filename": record.filename,
            "chunk_index": chunk.chunk_index,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "token_count": chunk.token_count,
        }
        if chunk.page is not None:  # Chroma metadata cannot hold None; TXT omits `page`.
            meta["page"] = chunk.page
        return meta

    # ------------------------------------------------------------------ deletion
    def delete(self, document_id: str) -> None:
        try:
            self.registry.begin_delete(document_id)
        except KeyError:
            raise DocumentNotFound() from None
        except TransitionConflict:
            raise IngestionInProgress(document_id=document_id) from None
        if not self.cleanup_vectors(document_id):
            # Row stays `deleting` with the flag set; DELETE again or startup will finish.
            raise VectorStoreUnavailable(document_id=document_id)
        self.registry.remove_deleted(document_id)
        logger.info("document deleted", extra={"document_id": document_id})

    # ------------------------------------------------------------------ recovery
    def sweep(self, limit: int | None = None) -> int:
        """Clean flagged failed/deleting documents. Returns how many were fully resolved."""
        if limit == 0:
            return 0
        resolved = 0
        for rec in self.registry.flagged_for_cleanup(limit):
            if not self.cleanup_vectors(rec.id):
                continue
            try:
                if rec.status is DocumentStatus.DELETING:
                    self.registry.remove_deleted(rec.id)
                else:
                    self.registry.clear_cleanup_flag(rec.id)
                resolved += 1
            except TransitionConflict:
                continue  # state changed concurrently; the next sweep re-evaluates
        if resolved:
            logger.info("vector cleanup sweep", extra={"resolved": resolved})
        return resolved

    def reconcile_startup(self) -> dict[str, int]:
        """Interrupted processing -> failed (committed first), then a full sweep."""
        interrupted = self.registry.interrupt_processing()
        resolved = self.sweep(limit=None)
        pending = self.registry.pending_cleanup_count()
        summary = {"interrupted": len(interrupted), "resolved": resolved, "pending": pending}
        level = logging.WARNING if pending else logging.INFO
        logger.log(level, "startup reconciliation", extra=summary)
        return summary
