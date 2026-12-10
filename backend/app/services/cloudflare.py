"""Cloudflare Workers AI: native embedding client and error classification.

Embeddings use the native REST endpoint (live-verified for @cf/google/embeddinggemma-2):

    POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}
    Authorization: Bearer {token}
    {"input": [text, ...]}

The OpenAI-compatible /v1/embeddings endpoint is NOT used: with the OpenAI Python SDK it
was rejected live (HTTP 400, Cloudflare code 5006), most likely because the SDK adds
``encoding_format=base64`` by default.

EmbeddingGemma 2 uses asymmetric prefixes (Cloudflare model documentation):
    document: "title: none | text: {chunk_text}"     ("none": embeddings must depend only on
                                                      content, which is what document ids hash)
    query:    "task: search result | query: {question}"
Prefixes are applied only to the request; stored chunk text and offsets are unchanged.

Response parsing is strict and validates the entire response before any vector is
returned. Only the documented shape is accepted:
    {"success": true, "result": {"data": [{"embedding": [float, ...]}, ...], ...}, ...}
An optional per-item ``index`` must be present on all items or none and form 0..n-1.
NOTE: the live item shape (object vs bare list) and the presence of ``index`` have not
yet been verified; the live smoke-test stage must confirm them.

Errors are classified from the HTTP status and Cloudflare ``errors[].code``. Only code
5006 has been observed live; the other codes come from Cloudflare documentation.
Credentials, the account-scoped URL, request text and provider messages are never logged.
"""

import json
import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

import httpx

from app.errors import EmbeddingError
from app.services.embeddings import MODEL_UNAVAILABLE, QUOTA_EXHAUSTED

logger = logging.getLogger(__name__)

API_BASE = "https://api.cloudflare.com/client/v4/accounts"
DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "
MAX_RETRY_AFTER_SECONDS = 30.0
BACKOFF_BASE_SECONDS = 0.5
BACKOFF_CAP_SECONDS = 8.0


class FailureKind(StrEnum):
    AUTH = "auth"
    MODEL_UNAVAILABLE = "model_unavailable"
    QUOTA = "quota"
    TRANSIENT = "transient"
    REJECTED = "rejected"  # request/schema incompatibility (e.g. 5006), oversized input
    MALFORMED = "malformed"


@dataclass(frozen=True)
class ProviderFailure:
    kind: FailureKind
    status: int | None
    cf_code: int | None
    retry_after: float | None = None

    @property
    def retryable(self) -> bool:
        return self.kind is FailureKind.TRANSIENT


# code -> kind, from Cloudflare's Workers AI error documentation (5006 observed live).
_CODE_KINDS: dict[int, FailureKind] = {
    3036: FailureKind.QUOTA,  # daily free allocation exhausted (HTTP 429)
    3040: FailureKind.TRANSIENT,  # capacity temporarily exceeded (HTTP 429)
    5035: FailureKind.MODEL_UNAVAILABLE,  # model requires Workers Paid (HTTP 403)
    5028: FailureKind.MODEL_UNAVAILABLE,  # model deprecated (HTTP 410)
    3042: FailureKind.MODEL_UNAVAILABLE,  # invalid model id (HTTP 404)
    5007: FailureKind.MODEL_UNAVAILABLE,  # no such model (HTTP 400)
    5006: FailureKind.REJECTED,  # input schema mismatch (HTTP 400) - observed live
    3006: FailureKind.REJECTED,  # request too large (HTTP 413)
    3007: FailureKind.TRANSIENT,  # timeout (HTTP 408)
}

_KIND_TO_ERROR = {
    FailureKind.AUTH: ("embedding_auth_failed", "The embedding provider rejected the credentials"),
    FailureKind.MODEL_UNAVAILABLE: (
        MODEL_UNAVAILABLE,
        "The embedding model is unavailable for this account (plan, deprecation or model id)",
    ),
    FailureKind.QUOTA: (
        QUOTA_EXHAUSTED,
        "The embedding provider quota is exhausted (Workers AI free allocation resets "
        "daily at 00:00 UTC)",
    ),
    FailureKind.TRANSIENT: (
        "embedding_unavailable",
        "The embedding service is unavailable; retry later",
    ),
    FailureKind.REJECTED: ("embedding_failed", "The embedding provider rejected the request"),
    FailureKind.MALFORMED: ("embedding_failed", "The embedding response was not valid"),
}


# Chat (Phase 2C): the same failure kinds, mapped to chat_* codes. The embedding mapping
# above is unchanged.
CHAT_KIND_TO_ERROR = {
    FailureKind.AUTH: ("chat_auth_failed", "The chat provider rejected the credentials"),
    FailureKind.MODEL_UNAVAILABLE: (
        "chat_model_unavailable",
        "The chat model is unavailable for this account (plan, deprecation or model id)",
    ),
    FailureKind.QUOTA: (
        "chat_quota_exhausted",
        "The chat provider quota is exhausted (Workers AI free allocation resets daily at "
        "00:00 UTC)",
    ),
    FailureKind.TRANSIENT: ("chat_unavailable", "The chat service is unavailable; retry later"),
    FailureKind.REJECTED: ("chat_failed", "The chat provider rejected the request"),
    FailureKind.MALFORMED: ("chat_failed", "The chat response was not valid"),
}


def _parse_json(response: httpx.Response) -> object:
    try:
        return response.json()
    except (json.JSONDecodeError, ValueError):
        return None


def cloudflare_error_code(body: object) -> int | None:
    """First integer ``errors[].code`` from a Cloudflare response body, if any."""
    if not isinstance(body, dict):
        return None
    errors = body.get("errors")
    if not isinstance(errors, list):
        return None
    for err in errors:
        if isinstance(err, dict):
            code = err.get("code")
            if isinstance(code, int) and not isinstance(code, bool):
                return code
    return None


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 and math.isfinite(seconds) else None


def classify_failure(
    status: int, body: object, retry_after: float | None = None
) -> ProviderFailure:
    """Classify a non-success Cloudflare response. Codes take precedence over status."""
    code = cloudflare_error_code(body)
    kind = _CODE_KINDS.get(code) if code is not None else None
    if kind is None:
        if status in (401, 403):
            kind = FailureKind.AUTH
        elif status in (404, 410):
            kind = FailureKind.MODEL_UNAVAILABLE
        elif status in (408, 429) or status >= 500:
            kind = FailureKind.TRANSIENT
        else:  # 400, 413, other 4xx, or a 2xx reporting success=false
            kind = FailureKind.REJECTED
    return ProviderFailure(kind=kind, status=status, cf_code=code, retry_after=retry_after)


def parse_embedding_response(body: object, *, expected: int, dimensions: int) -> list[list[float]]:
    """Strictly validate a successful native embedding response; raise on anything else."""

    def bad(reason: str) -> EmbeddingError:
        logger.error("cloudflare embedding response invalid", extra={"reason": reason})
        code, message = _KIND_TO_ERROR[FailureKind.MALFORMED]
        return EmbeddingError(code=code, message=message)

    if not isinstance(body, dict):
        raise bad("body_not_object")
    if body.get("success") is not True:
        raise bad("success_not_true")
    result = body.get("result")
    if not isinstance(result, dict):
        raise bad("result_not_object")
    data = result.get("data")
    if not isinstance(data, list):
        raise bad("data_not_list")
    if len(data) != expected:
        raise bad("count_mismatch")
    if not all(isinstance(item, dict) for item in data):
        raise bad("item_not_object")

    has_index = ["index" in item for item in data]
    if any(has_index):
        if not all(has_index):
            raise bad("index_partially_present")
        indexes = [item["index"] for item in data]
        if any(not isinstance(i, int) or isinstance(i, bool) for i in indexes):
            raise bad("index_not_int")
        if sorted(indexes) != list(range(expected)):
            raise bad("index_not_permutation")
        data = sorted(data, key=lambda item: item["index"])

    vectors: list[list[float]] = []
    for item in data:
        vec = item.get("embedding")
        if not isinstance(vec, list):
            raise bad("embedding_not_list")
        if len(vec) != dimensions:
            raise bad("dimension_mismatch")
        for x in vec:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise bad("non_finite_or_non_numeric")
        vectors.append([float(x) for x in vec])
    return vectors


class CloudflareEmbedder:
    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        model: str,
        dimensions: int,
        batch_size: int,
        timeout: float,
        max_retries: int,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._url = f"{API_BASE}/{account_id}/ai/run/{model}"
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._client = http_client or httpx.Client(timeout=timeout)
        self._timeout = timeout
        self._sleep = sleep
        self._jitter = jitter

    # ------------------------------------------------------------------ interface
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [DOCUMENT_PREFIX + t for t in texts[start : start + self.batch_size]]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([QUERY_PREFIX + text])[0]

    # ------------------------------------------------------------------ transport
    def _embed_batch(self, inputs: list[str]) -> list[list[float]]:
        attempt = 0
        while True:
            failure = self._attempt(inputs)
            if isinstance(failure, list):
                return failure
            logger.warning(
                "cloudflare embedding request failed",
                extra={
                    "provider": "cloudflare",
                    "model": self.model,
                    "status": failure.status,
                    "cf_code": failure.cf_code,
                    "kind": failure.kind.value,
                    "attempt": attempt + 1,
                    "batch_size": len(inputs),
                },
            )
            if failure.retryable and attempt < self.max_retries:
                delay = self._delay(attempt, failure.retry_after)
                if delay is not None:
                    self._sleep(delay)
                    attempt += 1
                    continue
            code, message = _KIND_TO_ERROR[failure.kind]
            raise EmbeddingError(code=code, message=message)

    def _attempt(self, inputs: list[str]) -> list[list[float]] | ProviderFailure:
        try:
            response = self._client.post(
                self._url, headers=self._headers, json={"input": inputs}, timeout=self._timeout
            )
        except httpx.TimeoutException:
            return ProviderFailure(FailureKind.TRANSIENT, None, None)
        except httpx.TransportError:
            return ProviderFailure(FailureKind.TRANSIENT, None, None)
        body = _parse_json(response)
        if response.status_code == 200 and isinstance(body, dict) and body.get("success") is True:
            return parse_embedding_response(body, expected=len(inputs), dimensions=self.dimensions)
        if response.status_code == 200 and cloudflare_error_code(body) is None:
            # 200 without success=true and without an error code: malformed, never
            # retried, never trusted.
            return ProviderFailure(FailureKind.MALFORMED, 200, None)
        return classify_failure(response.status_code, body, _retry_after(response))

    def _delay(self, attempt: int, retry_after: float | None) -> float | None:
        """Seconds to wait before the next attempt, or None to give up."""
        if retry_after is not None:
            return retry_after if retry_after <= MAX_RETRY_AFTER_SECONDS else None
        base = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * (2**attempt))
        return base * (1 + 0.25 * self._jitter())
