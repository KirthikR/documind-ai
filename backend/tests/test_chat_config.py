"""Phase 2C configuration: D6 chat credentials, prompt budget and context-window rules."""

import pytest
from pydantic import ValidationError

from app.config import (
    CHAT_TOKEN_SAFETY_MARGIN,
    KNOWN_CHAT_CONTEXT_TOKENS,
    Settings,
)
from tests.conftest import TEST_CF_ACCOUNT, TEST_CF_TOKEN, TEST_KEY


def settings(**kw: object) -> Settings:
    values: dict[str, object] = {
        "cloudflare_account_id": TEST_CF_ACCOUNT,
        "cloudflare_api_token": TEST_CF_TOKEN,
    }
    values.update(kw)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_defaults() -> None:
    s = settings()
    assert (s.chat_provider, s.chat_model) == (
        "cloudflare",
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    )
    assert s.chat_context_window == 24_000
    assert (s.chat_context_chunks, s.chat_max_context_tokens, s.chat_max_prompt_tokens) == (
        5,
        4000,
        8000,
    )
    assert (s.chat_max_tokens, s.chat_temperature, s.chat_timeout_seconds) == (1024, 0.0, 60.0)
    assert s.chat_history_max_turns == 10  # messages, unchanged meaning
    assert (s.chat_history_max_message_chars, s.chat_history_max_total_chars) == (2000, 8000)
    assert CHAT_TOKEN_SAFETY_MARGIN == 0.25


# --------------------------------------------------------------------------- D6


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        (
            {
                "embedding_provider": "openai",
                "openai_api_key": TEST_KEY,
                "cloudflare_account_id": None,
                "cloudflare_api_token": None,
            },
            "CHAT_PROVIDER=cloudflare requires CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN",
        ),
        ({"chat_provider": "openai"}, "CHAT_PROVIDER=openai requires OPENAI_API_KEY"),
    ],
)
def test_chat_provider_credentials_required(kw: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        settings(**kw)


def test_independent_selection_preserved() -> None:
    s = settings(embedding_provider="openai", openai_api_key=TEST_KEY)
    assert (s.embedding_provider, s.chat_provider) == ("openai", "cloudflare")
    s2 = settings(chat_provider="openai", openai_api_key=TEST_KEY)
    assert (s2.embedding_provider, s2.chat_provider) == ("cloudflare", "openai")
    assert s2.chat_model == "gpt-4o-mini" and s2.chat_context_window == 128_000


def test_no_secrets_in_chat_validation_errors() -> None:
    with pytest.raises(ValidationError) as exc:
        settings(chat_provider="openai", chat_max_tokens=0)
    text = str(exc.value)
    assert TEST_CF_TOKEN not in text and TEST_CF_ACCOUNT not in text


# --------------------------------------------------------------------------- context window


def test_context_windows_are_model_specific() -> None:
    assert KNOWN_CHAT_CONTEXT_TOKENS == {
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast": 24_000,
        "gpt-4o-mini": 128_000,  # documented assumption
    }


def test_unknown_chat_model_requires_explicit_window() -> None:
    with pytest.raises(ValidationError, match="CHAT_MODEL_CONTEXT_TOKENS must be set"):
        settings(chat_provider="openai", openai_api_key=TEST_KEY, openai_chat_model="gpt-x-new")
    s = settings(
        chat_provider="openai",
        openai_api_key=TEST_KEY,
        openai_chat_model="gpt-x-new",
        chat_model_context_tokens=16_000,
    )
    assert s.chat_context_window == 16_000


def test_explicit_window_overrides_known_default() -> None:
    assert settings(chat_model_context_tokens=40_000).chat_context_window == 40_000


# --------------------------------------------------------------------------- budget rules


def test_prompt_plus_margin_plus_output_must_fit_window() -> None:
    # ceil(8000 * 1.25) + 512 = 10,512 <= 24,000 (default passes)
    settings()
    # ceil(18000 * 1.25) + 512 = 23,012 fits; + 1500 output = 24,000 fits exactly
    settings(chat_max_prompt_tokens=18_000, chat_max_tokens=1_500)
    with pytest.raises(ValidationError, match="context window"):
        settings(chat_max_prompt_tokens=18_000, chat_max_tokens=1_501)
    with pytest.raises(ValidationError, match="context window"):
        settings(chat_model_context_tokens=10_000)  # 10,000 + 512 > 10,000


@pytest.mark.parametrize(
    ("kw", "message"),
    [
        ({"chat_max_context_tokens": 9000}, "must not exceed CHAT_MAX_PROMPT_TOKENS"),
        ({"chat_max_context_tokens": 850}, "CHUNK_SIZE_TOKENS"),  # 800 + 64 > 850
        (
            {"chat_history_max_message_chars": 9000},
            "CHAT_HISTORY_MAX_MESSAGE_CHARS must not exceed",
        ),
        ({"chat_context_chunks": 0}, "chat_context_chunks"),
        ({"chat_context_chunks": 11}, "chat_context_chunks"),
        ({"chat_temperature": 1.5}, "chat_temperature"),
        ({"chat_timeout_seconds": 0}, "chat_timeout_seconds"),
        ({"chat_max_tokens": 0}, "chat_max_tokens"),
    ],
)
def test_invalid_chat_limits(kw: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        settings(**kw)


def test_chat_limits_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", TEST_CF_ACCOUNT)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", TEST_CF_TOKEN)
    monkeypatch.setenv("CHAT_CONTEXT_CHUNKS", "3")
    monkeypatch.setenv("CHAT_MAX_TOKENS", "256")
    monkeypatch.setenv("CHAT_HISTORY_MAX_TURNS", "4")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (s.chat_context_chunks, s.chat_max_tokens, s.chat_history_max_turns) == (3, 256, 4)


def test_env_example_parses_with_chat_settings(tmp_path) -> None:  # noqa: ANN001
    from pathlib import Path

    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    s = Settings(_env_file=env_example, data_dir=tmp_path)  # type: ignore[call-arg]
    assert s.chat_model_context_tokens is None  # empty value -> model-specific default
    assert (s.chat_provider, s.chat_context_window) == ("cloudflare", 24_000)
    assert (s.chat_history_max_turns, s.chat_max_prompt_tokens) == (10, 8000)
