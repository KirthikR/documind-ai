"""Embedding generation.

Interface: ``embed_documents(texts)`` for chunk text at ingestion and ``embed_query(text)``
for questions at retrieval. Some models (Cloudflare EmbeddingGemma 2) need different
document/query prefixes; providers without that distinction implement both via ``embed``.

OpenAI: retries are the OpenAI SDK's built-in exponential backoff with jitter
(connection errors, 408/409/429/5xx, honouring Retry-After), bounded by
``OPENAI_MAX_RETRIES``; unchanged by the Cloudflare migration. The only intentional
change is that an exhausted quota (``insufficient_quota``) maps to
``embedding_quota_exhausted`` instead of ``embedding_unavailable``.
"""

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import httpx
import openai

from app.errors import EmbeddingError

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)


QUOTA_EXHAUSTED = "embedding_quota_exhausted"
MODEL_UNAVAILABLE = "embedding_model_unavailable"


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SymmetricEmbedder:
    """Base for providers whose documents and queries are embedded identically."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:  # pragma: no cover
        raise NotImplementedError

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed([text])
        if len(vectors) != 1:
            raise EmbeddingError(message="Query embedding response did not match the request")
        return vectors[0]


class OpenAIEmbedder(SymmetricEmbedder):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimensions: int,
        batch_size: int,
        timeout: float,
        max_retries: int,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._client = openai.OpenAI(
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(list(texts[start : start + self.batch_size])))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            response = self._client.embeddings.create(model=self.model, input=batch)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            logger.error("embedding auth failed", extra={"status": exc.status_code})
            raise EmbeddingError(
                code="embedding_auth_failed",
                message="The embedding service rejected the API credentials",
            ) from exc
        except openai.RateLimitError as e:
            if _is_openai_quota_error(e):
                logger.error("embedding quota exhausted", extra={"status": e.status_code})
                raise EmbeddingError(
                    code=QUOTA_EXHAUSTED,
                    message="The embedding provider quota is exhausted; add credits or wait",
                ) from e
            logger.error("embedding unavailable after retries", extra={"error": type(e).__name__})
            raise EmbeddingError(
                code="embedding_unavailable",
                message="The embedding service is unavailable; retry later",
            ) from e
        except (openai.InternalServerError, openai.APIConnectionError) as e:
            logger.error("embedding unavailable after retries", extra={"error": type(e).__name__})
            raise EmbeddingError(
                code="embedding_unavailable",
                message="The embedding service is unavailable; retry later",
            ) from e
        except openai.APIError as exc:
            logger.error("embedding request failed", extra={"error": type(exc).__name__})
            raise EmbeddingError(
                code="embedding_failed", message="The embedding request failed"
            ) from exc

        data = sorted(response.data, key=lambda d: d.index)
        if len(data) != len(batch) or [d.index for d in data] != list(range(len(batch))):
            raise EmbeddingError(
                code="embedding_failed", message="Embedding response did not match the request"
            )
        vectors = [list(d.embedding) for d in data]
        if any(len(v) != self.dimensions for v in vectors):
            raise EmbeddingError(
                code="embedding_failed",
                message="Embedding response had unexpected dimensions",
            )
        return vectors


def _is_openai_quota_error(e: openai.RateLimitError) -> bool:
    """OpenAI signals an exhausted balance as a 429 with type/code insufficient_quota."""
    markers = {"insufficient_quota", "credit_balance_exhausted"}
    if getattr(e, "type", None) in markers or getattr(e, "code", None) in markers:
        return True
    body = e.body if isinstance(e.body, dict) else {}
    err = body.get("error", body) if isinstance(body, dict) else {}
    return isinstance(err, dict) and (err.get("type") in markers or err.get("code") in markers)


def build_embedder(settings: "Settings", *, http_client: httpx.Client | None = None) -> Embedder:
    """The embedder for the configured EMBEDDING_PROVIDER (credentials already validated)."""
    if settings.embedding_provider == "cloudflare":
        from app.services.cloudflare import CloudflareEmbedder

        assert settings.cloudflare_account_id and settings.cloudflare_api_token
        return CloudflareEmbedder(
            account_id=settings.cloudflare_account_id,
            api_token=settings.cloudflare_api_token.get_secret_value(),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            timeout=settings.provider_timeout_seconds,
            max_retries=settings.cloudflare_max_retries,
            http_client=http_client,
        )
    assert settings.openai_api_key is not None
    return OpenAIEmbedder(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        batch_size=settings.embedding_batch_size,
        timeout=settings.provider_timeout_seconds,
        max_retries=settings.openai_max_retries,
        http_client=http_client,
    )
