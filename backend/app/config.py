"""Application configuration, loaded from environment variables and validated at startup.

Any invalid value raises ``pydantic.ValidationError`` when ``Settings()`` is constructed,
which happens inside ``create_app``. The process therefore exits before serving a request.
Error messages name the offending variable; secret values are never echoed (``SecretStr``).
"""

import math
import re
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PositiveInt = Annotated[int, Field(gt=0)]
Provider = Literal["cloudflare", "openai"]

# Provider defaults. Cloudflare is the assessment default; OpenAI stays selectable.
CLOUDFLARE_EMBEDDING_MODEL = "@cf/google/embeddinggemma-2"
CLOUDFLARE_EMBEDDING_DIMENSIONS = 768
CLOUDFLARE_CHAT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_EMBEDDING_DIMENSIONS = 1536
OPENAI_CHAT_MODEL = "gpt-4o-mini"

# Model-specific chat context windows (tokens). Used only when CHAT_MODEL_CONTEXT_TOKENS
# is unset; any other chat model REQUIRES an explicit CHAT_MODEL_CONTEXT_TOKENS.
#   llama-3.3-70b-instruct-fp8-fast: 24,000 per Cloudflare's model page (not live-tested).
#   gpt-4o-mini: 128,000 is an ASSUMPTION; other OpenAI models differ.
KNOWN_CHAT_CONTEXT_TOKENS = {
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast": 24_000,
    "gpt-4o-mini": 128_000,
}
# Prompt budgets are counted with tiktoken cl100k_base, which only APPROXIMATES Llama's
# tokenizer; this margin (plus per-message overhead) keeps the real prompt inside the window.
CHAT_TOKEN_SAFETY_MARGIN = 0.25

# Public API ceiling for top_k. Internal evaluation depth is RETRIEVAL_MAX_DEPTH (>= this).
PUBLIC_MAX_TOP_K = 20


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
        # Validation errors must never echo input values (they can include credentials).
        hide_input_in_errors=True,
    )

    # --- Providers ---------------------------------------------------------------
    # Embeddings and chat are selected independently. Model settings are
    # provider-specific, so existing OPENAI_* variables keep their exact meaning and can
    # never leak into the Cloudflare configuration (or vice versa). Credentials are
    # required only for the selected EMBEDDING provider: chat is not implemented until
    # Phase 2C and is configuration only.
    embedding_provider: Provider = "cloudflare"
    chat_provider: Provider = "cloudflare"

    openai_api_key: SecretStr | None = None
    openai_embedding_model: str = OPENAI_EMBEDDING_MODEL
    # EMBEDDING_DIMENSIONS is the pre-migration name (it always described OpenAI vectors).
    openai_embedding_dimensions: PositiveInt = Field(
        default=OPENAI_EMBEDDING_DIMENSIONS,
        validation_alias=AliasChoices("openai_embedding_dimensions", "embedding_dimensions"),
    )
    openai_chat_model: str = OPENAI_CHAT_MODEL

    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None
    cloudflare_embedding_model: str = CLOUDFLARE_EMBEDDING_MODEL
    cloudflare_chat_model: str = CLOUDFLARE_CHAT_MODEL

    # --- Storage ---
    data_dir: Path = Path("./data")
    chroma_collection: str = "document_chunks"

    # --- HTTP ---
    # Comma-separated list of exact origins, e.g. "http://localhost:3000".
    cors_allow_origins: str = "http://localhost:3000"

    embedding_batch_size: Annotated[int, Field(ge=1, le=2048)] = 64
    # Shared request timeout; OPENAI_TIMEOUT_SECONDS remains an alias.
    provider_timeout_seconds: Annotated[float, Field(gt=0, le=600)] = Field(
        default=30.0,
        validation_alias=AliasChoices("provider_timeout_seconds", "openai_timeout_seconds"),
    )
    # OpenAI keeps its SDK retry behaviour unchanged (retries handled by the SDK).
    openai_max_retries: Annotated[int, Field(ge=0, le=10)] = 3
    # Cloudflare: bounded application-level retries for transient failures only.
    cloudflare_max_retries: Annotated[int, Field(ge=0, le=5)] = 2

    # --- Limits ---
    max_upload_bytes: PositiveInt = 10 * 1024 * 1024
    max_pdf_pages: PositiveInt = 300
    max_chunks_per_document: PositiveInt = 2000
    # Flagged documents cleaned opportunistically per upload request.
    cleanup_sweep_limit: Annotated[int, Field(ge=0, le=100)] = 5

    # --- Chunking (initial values, not proven optimal; evaluated in Phase 2) ---
    chunk_size_tokens: PositiveInt = 800
    chunk_overlap_tokens: Annotated[int, Field(ge=0)] = 120

    # --- Retrieval ---
    retrieval_top_k: Annotated[int, Field(ge=1, le=PUBLIC_MAX_TOP_K)] = 5
    # Cosine distance in [0, 2]. Unset by default: no threshold until evaluation justifies one.
    retrieval_max_distance: Annotated[float | None, Field(ge=0.0, le=2.0)] = None
    retrieval_max_query_chars: Annotated[int, Field(ge=1, le=20000)] = 2000
    retrieval_max_query_tokens: Annotated[int, Field(ge=1, le=8191)] = 512
    retrieval_max_document_ids: Annotated[int, Field(ge=1, le=1000)] = 50
    # Internal only (evaluation); never reachable through the HTTP API.
    retrieval_max_depth: Annotated[int, Field(ge=PUBLIC_MAX_TOP_K, le=200)] = 50
    # --- Chat (Phase 2C) ---------------------------------------------------------------
    # Maximum number of history MESSAGES (list entries), as originally defined; with
    # strict user/assistant alternation, 10 messages = 5 exchanges.
    chat_history_max_turns: Annotated[int, Field(ge=0, le=50)] = 10
    chat_history_max_message_chars: Annotated[int, Field(ge=1, le=20_000)] = 2000
    chat_history_max_total_chars: Annotated[int, Field(ge=1, le=200_000)] = 8000
    chat_context_chunks: Annotated[int, Field(ge=1, le=10)] = 5
    chat_max_context_tokens: Annotated[int, Field(ge=1, le=200_000)] = 4000
    chat_max_prompt_tokens: Annotated[int, Field(ge=1, le=500_000)] = 8000
    chat_max_tokens: Annotated[int, Field(ge=1, le=8192)] = 1024
    chat_temperature: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    chat_timeout_seconds: Annotated[float, Field(gt=0, le=600)] = 60.0
    # Unset -> model-specific default from KNOWN_CHAT_CONTEXT_TOKENS (required otherwise).
    chat_model_context_tokens: Annotated[int | None, Field(ge=1, le=2_000_000)] = None

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("openai_api_key", "cloudflare_api_token", mode="before")
    @classmethod
    def _empty_secret_is_unset(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("cloudflare_account_id", mode="before")
    @classmethod
    def _account_id(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.strip()
            if not v:
                return None
            if not re.fullmatch(r"[0-9a-f]{32}", v):
                # Never echo the value.
                raise ValueError("CLOUDFLARE_ACCOUNT_ID must be 32 lowercase hex characters")
        return v

    @field_validator(
        "openai_embedding_model",
        "openai_chat_model",
        "cloudflare_embedding_model",
        "cloudflare_chat_model",
        "chroma_collection",
    )
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()

    @field_validator("chat_model_context_tokens", mode="before")
    @classmethod
    def _empty_window_is_unset(cls, v: object) -> object:
        # `CHAT_MODEL_CONTEXT_TOKENS=` (empty, as in .env.example) means "model default".
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("retrieval_max_distance", mode="before")
    @classmethod
    def _empty_distance_is_unset(cls, v: object) -> object:
        # `RETRIEVAL_MAX_DISTANCE=` (empty, as in .env.example) means "no threshold".
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v

    @field_validator("cors_allow_origins")
    @classmethod
    def _valid_origins(cls, v: str) -> str:
        origins = [o.strip() for o in v.split(",") if o.strip()]
        if not origins:
            raise ValueError("at least one origin is required")
        for origin in origins:
            if origin == "*":
                raise ValueError("wildcard origin is not allowed; list exact origins")
            parts = urlsplit(origin)
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or parts.path
                or parts.query
                or parts.fragment
            ):
                raise ValueError(
                    f"invalid origin {origin!r}: expected scheme://host[:port] with no path"
                )
        return ",".join(origins)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        return self

    @model_validator(mode="after")
    def _validate_providers(self) -> "Settings":
        if self.embedding_provider == "cloudflare":
            missing = [
                name
                for name, value in (
                    ("CLOUDFLARE_ACCOUNT_ID", self.cloudflare_account_id),
                    ("CLOUDFLARE_API_TOKEN", self.cloudflare_api_token),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"EMBEDDING_PROVIDER=cloudflare requires {', '.join(missing)}")
            if self.cloudflare_embedding_model != CLOUDFLARE_EMBEDDING_MODEL:
                raise ValueError(
                    f"CLOUDFLARE_EMBEDDING_MODEL supports only {CLOUDFLARE_EMBEDDING_MODEL} "
                    "(its document/query prefixes are model-specific)"
                )
        elif self.openai_api_key is None:
            raise ValueError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")

        # D6: the selected CHAT provider's credentials are required too (independently).
        if self.chat_provider == "cloudflare":
            missing = [
                name
                for name, value in (
                    ("CLOUDFLARE_ACCOUNT_ID", self.cloudflare_account_id),
                    ("CLOUDFLARE_API_TOKEN", self.cloudflare_api_token),
                )
                if value is None
            ]
            if missing:
                raise ValueError(f"CHAT_PROVIDER=cloudflare requires {', '.join(missing)}")
        elif self.openai_api_key is None:
            raise ValueError("CHAT_PROVIDER=openai requires OPENAI_API_KEY")
        return self

    @model_validator(mode="after")
    def _validate_chat_budget(self) -> "Settings":
        if (
            self.chat_model_context_tokens is None
            and self.chat_model not in KNOWN_CHAT_CONTEXT_TOKENS
        ):
            raise ValueError(
                "CHAT_MODEL_CONTEXT_TOKENS must be set for chat models without a known "
                "context window"
            )
        if self.chat_max_context_tokens > self.chat_max_prompt_tokens:
            raise ValueError("CHAT_MAX_CONTEXT_TOKENS must not exceed CHAT_MAX_PROMPT_TOKENS")
        # Whole chunks only: the largest chunk must fit into the sources budget.
        if self.chat_max_context_tokens < self.chunk_size_tokens + 64:
            raise ValueError("CHAT_MAX_CONTEXT_TOKENS must exceed CHUNK_SIZE_TOKENS + 64")
        needed = math.ceil(self.chat_max_prompt_tokens * (1 + CHAT_TOKEN_SAFETY_MARGIN))
        if needed + self.chat_max_tokens > self.chat_context_window:
            raise ValueError(
                "CHAT_MAX_PROMPT_TOKENS x 1.25 + CHAT_MAX_TOKENS must fit the chat model's "
                "context window (CHAT_MODEL_CONTEXT_TOKENS)"
            )
        if self.chat_history_max_message_chars > self.chat_history_max_total_chars:
            raise ValueError(
                "CHAT_HISTORY_MAX_MESSAGE_CHARS must not exceed CHAT_HISTORY_MAX_TOTAL_CHARS"
            )
        return self

    @property
    def provider_configured(self) -> bool:
        """Credentials for the selected embedding provider are present (validated)."""
        if self.embedding_provider == "cloudflare":
            return bool(self.cloudflare_account_id and self.cloudflare_api_token)
        return self.openai_api_key is not None

    @property
    def embedding_model(self) -> str:
        if self.embedding_provider == "cloudflare":
            return self.cloudflare_embedding_model
        return self.openai_embedding_model

    @property
    def embedding_dimensions(self) -> int:
        if self.embedding_provider == "cloudflare":
            return CLOUDFLARE_EMBEDDING_DIMENSIONS  # fixed: the only validated size
        return self.openai_embedding_dimensions

    @property
    def chat_model(self) -> str:
        """Configured chat model. Credentials are validated at startup; access is not."""
        if self.chat_provider == "cloudflare":
            return self.cloudflare_chat_model
        return self.openai_chat_model

    @property
    def chat_context_window(self) -> int:
        """The chat model's context window: explicit setting, else the model-specific default."""
        if self.chat_model_context_tokens is not None:
            return self.chat_model_context_tokens
        return KNOWN_CHAT_CONTEXT_TOKENS[self.chat_model]

    @cached_property
    def cors_origins(self) -> list[str]:
        return self.cors_allow_origins.split(",")

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "registry.sqlite3"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"
