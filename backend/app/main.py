"""FastAPI application factory.

Startup sequence (fail fast; any exception aborts startup and the process exits non-zero):
1. ``Settings()`` validates all configuration (in ``create_app``).
2. Lifespan creates the data directories, migrates SQLite, refuses to start if ready
   documents were embedded with a different model (read-only guard), initialises the Chroma
   collection (cosine + embedding-model config) and verifies it.
3. Recovery: stale temp files are removed, interrupted ``processing`` documents become
   ``failed``, and flagged vectors are swept. Sweep failures are logged, not fatal.

Run with: ``uvicorn app.main:create_app --factory`` (single worker; see README).
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api import chat, documents, health, retrieval
from app.config import Settings
from app.errors import register_error_handlers
from app.ingestion.tokenizer import get_tokenizer
from app.logging_config import configure_logging
from app.rag.service import ChatService
from app.request_context import RequestIdMiddleware
from app.retrieval.service import RetrievalService
from app.services.chat import ChatProvider, build_chat_provider
from app.services.document_service import DocumentService
from app.services.embeddings import Embedder, build_embedder
from app.stores.registry import SQLiteRegistry
from app.stores.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

# Test seam: wrap the real vector store (e.g. with failure injection).
VectorStoreWrapper = Callable[[ChromaVectorStore], object]


class RegistryModelMismatchError(RuntimeError):
    """Ready documents were indexed with a different embedding model than configured."""


def _guard_registry_embedding_model(registry: SQLiteRegistry, model: str) -> None:
    """Read-only startup guard: refuse to serve if any ready document was embedded with a
    model other than the configured one (vectors from different models must never share
    a retrieval space). Remedy: point DATA_DIR at that model's own data directory, or
    re-index into a fresh one."""
    others = {m: n for m, n in registry.ready_counts_by_model().items() if m != model}
    if others:
        raise RegistryModelMismatchError(
            f"{sum(others.values())} ready document(s) in this data directory were embedded "
            f"with {sorted(others)}, but the configured embedding model is {model!r}. "
            "Use the data directory that matches the provider, or re-index into a new one."
        )


def _sweep_tmp(settings: Settings) -> int:
    removed = 0
    for path in settings.tmp_dir.glob("*"):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    vector_store_wrapper: VectorStoreWrapper | None = None,
    chat_provider: ChatProvider | None = None,
) -> FastAPI:
    settings = settings or Settings()  # raises ValidationError on invalid config
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.tmp_dir.mkdir(parents=True, exist_ok=True)

        registry = SQLiteRegistry(settings.sqlite_path)
        registry.initialise()
        _guard_registry_embedding_model(registry, settings.embedding_model)

        vector_store = ChromaVectorStore(
            settings.chroma_dir,
            settings.chroma_collection,
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
        )
        vector_store.initialise()  # raises VectorStoreConfigError on mismatch
        if vector_store.migrated_legacy_collection:
            logger.warning("replaced empty Phase 1B Chroma collection with current config")

        active_embedder = embedder or build_embedder(settings)
        store_for_service = (
            vector_store_wrapper(vector_store) if vector_store_wrapper else vector_store
        )
        service = DocumentService(
            settings=settings,
            registry=registry,
            vector_store=store_for_service,  # type: ignore[arg-type]
            embedder=active_embedder,
            tokenizer=get_tokenizer(),
        )

        removed_tmp = _sweep_tmp(settings)
        reconciliation = service.reconcile_startup()

        app.state.settings = settings
        app.state.registry = registry
        app.state.vector_store = vector_store
        app.state.service_vector_store = store_for_service
        app.state.document_service = service
        app.state.retrieval_service = RetrievalService(
            settings=settings,
            registry=registry,
            vector_store=store_for_service,  # type: ignore[arg-type]
            embedder=active_embedder,
            tokenizer=get_tokenizer(),
        )
        # Constructing the client makes no network call; credentials validated at startup.
        app.state.chat_service = ChatService(
            settings=settings,
            retrieval=app.state.retrieval_service,
            provider=chat_provider or build_chat_provider(settings),
            tokenizer=get_tokenizer(),
        )
        logger.info(
            "startup complete",
            extra={
                "version": __version__,
                "data_dir": str(settings.data_dir),
                "embedding_provider": settings.embedding_provider,
                "embedding_model": settings.embedding_model,
                "embedding_dimensions": settings.embedding_dimensions,
                "chat_provider": settings.chat_provider,
                "chat_model": settings.chat_model,
                "cors_origins": settings.cors_origins,
                "removed_tmp_files": removed_tmp,
                **{f"reconcile_{k}": v for k, v in reconciliation.items()},
            },
        )
        yield
        logger.info("shutdown")

    app = FastAPI(title="DocuMind AI", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    # Added last = outermost: every request (including CORS preflight) gets an id.
    app.add_middleware(RequestIdMiddleware)
    register_error_handlers(app)
    app.include_router(health.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(retrieval.router, prefix="/api")
    app.include_router(chat.router, prefix="/api")
    return app
