"""Chat completion providers (Phase 2C).

One OpenAI-SDK client serves both providers:
* Cloudflare Workers AI: OpenAI-compatible ``/ai/v1`` (live-verified for
  @cf/meta/llama-3.3-70b-instruct-fp8-fast). SDK retries are disabled; bounded application
  retries apply to transient failures only.
* OpenAI: default base URL; retries are the SDK's own (``OPENAI_MAX_RETRIES``), matching
  the OpenAI embedder.

Errors are classified with the shared Cloudflare classifier (HTTP status + Cloudflare
``errors[].code`` from ``APIStatusError.body``) and mapped to ``chat_*`` codes. Nothing
here logs prompts, answers, credentials or the account-scoped URL.
"""

import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import httpx
import openai

from app.errors import ChatError
from app.services.cloudflare import (
    API_BASE,
    BACKOFF_BASE_SECONDS,
    BACKOFF_CAP_SECONDS,
    CHAT_KIND_TO_ERROR,
    MAX_RETRY_AFTER_SECONDS,
    FailureKind,
    ProviderFailure,
    classify_failure,
)
from app.services.embeddings import _is_openai_quota_error

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class ChatCompletion:
    text: str
    finish_reason: str | None
    usage: dict[str, float] | None


class ChatProvider(Protocol):
    provider: str
    model: str

    def complete(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float
    ) -> ChatCompletion: ...


def _retry_after(exc: openai.APIStatusError) -> float | None:
    value = exc.response.headers.get("retry-after") if exc.response is not None else None
    try:
        seconds = float(value) if value is not None else None
    except ValueError:
        return None
    return seconds if seconds is not None and seconds >= 0 and math.isfinite(seconds) else None


def classify_chat_exception(exc: Exception) -> ProviderFailure:
    if isinstance(exc, openai.APITimeoutError | openai.APIConnectionError):
        return ProviderFailure(FailureKind.TRANSIENT, None, None)
    if isinstance(exc, openai.RateLimitError) and _is_openai_quota_error(exc):
        return ProviderFailure(FailureKind.QUOTA, exc.status_code, None)
    if isinstance(exc, openai.APIStatusError):
        return classify_failure(exc.status_code, exc.body, _retry_after(exc))
    return ProviderFailure(FailureKind.MALFORMED, None, None)


def _usage(response: object) -> dict[str, float] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    raw = usage.model_dump() if hasattr(usage, "model_dump") else {}
    picked = {
        k: v
        for k, v in raw.items()
        if k in {"prompt_tokens", "completion_tokens", "total_tokens", "neurons"}
        and isinstance(v, int | float)
        and not isinstance(v, bool)
    }
    return picked or None


def parse_completion(response: object) -> ChatCompletion:
    """Strictly validate a chat completion; raise ChatError(chat_failed) otherwise."""
    choices = getattr(response, "choices", None)
    if not isinstance(choices, list) or not choices:
        raise _malformed("no_choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise _malformed("empty_content")
    finish = getattr(choices[0], "finish_reason", None)
    return ChatCompletion(
        text=content,
        finish_reason=finish if isinstance(finish, str) else None,
        usage=_usage(response),
    )


def _malformed(reason: str) -> ChatError:
    logger.error("chat response invalid", extra={"reason": reason})
    code, message = CHAT_KIND_TO_ERROR[FailureKind.MALFORMED]
    return ChatError(code=code, message=message)


class OpenAICompatibleChatClient:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        base_url: str | None,
        timeout: float,
        sdk_max_retries: int,
        app_max_retries: int,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.provider = provider
        self.model = model
        self.app_max_retries = app_max_retries
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=sdk_max_retries,
            http_client=http_client,
        )
        self._sleep = sleep
        self._jitter = jitter

    def complete(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, temperature: float
    ) -> ChatCompletion:
        payload = [{"role": m.role, "content": m.content} for m in messages]
        attempt = 0
        while True:
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=payload,  # type: ignore[arg-type]
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=False,
                )
            except Exception as exc:  # noqa: BLE001 - classified below, never re-exposed
                failure = classify_chat_exception(exc)
                logger.warning(
                    "chat request failed",
                    extra={
                        "provider": self.provider,
                        "model": self.model,
                        "status": failure.status,
                        "cf_code": failure.cf_code,
                        "kind": failure.kind.value,
                        "attempt": attempt + 1,
                    },
                )
                if failure.retryable and attempt < self.app_max_retries:
                    delay = self._delay(attempt, failure.retry_after)
                    if delay is not None:
                        self._sleep(delay)
                        attempt += 1
                        continue
                code, message = CHAT_KIND_TO_ERROR[failure.kind]
                raise ChatError(code=code, message=message) from None
            return parse_completion(response)

    def _delay(self, attempt: int, retry_after: float | None) -> float | None:
        if retry_after is not None:
            return retry_after if retry_after <= MAX_RETRY_AFTER_SECONDS else None
        base = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * (2**attempt))
        return base * (1 + 0.25 * self._jitter())


def build_chat_provider(
    settings: "Settings", *, http_client: httpx.Client | None = None
) -> ChatProvider:
    """The chat client for CHAT_PROVIDER (credentials already validated at startup)."""
    if settings.chat_provider == "cloudflare":
        assert settings.cloudflare_account_id and settings.cloudflare_api_token
        return OpenAICompatibleChatClient(
            provider="cloudflare",
            model=settings.chat_model,
            api_key=settings.cloudflare_api_token.get_secret_value(),
            base_url=f"{API_BASE}/{settings.cloudflare_account_id}/ai/v1",
            timeout=settings.chat_timeout_seconds,
            sdk_max_retries=0,
            app_max_retries=settings.cloudflare_max_retries,
            http_client=http_client,
        )
    assert settings.openai_api_key is not None
    return OpenAICompatibleChatClient(
        provider="openai",
        model=settings.chat_model,
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=None,
        timeout=settings.chat_timeout_seconds,
        sdk_max_retries=settings.openai_max_retries,
        app_max_retries=0,
        http_client=http_client,
    )
