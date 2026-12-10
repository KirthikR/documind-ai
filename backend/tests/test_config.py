from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.main import create_app
from tests.conftest import TEST_KEY, make_settings


def test_defaults(tmp_path: Path) -> None:
    s = make_settings(tmp_path)  # OpenAI provider (see conftest)
    assert s.embedding_provider == "openai"
    assert s.openai_chat_model == "gpt-4o-mini"
    assert s.openai_embedding_model == "text-embedding-3-small"
    assert s.embedding_model == "text-embedding-3-small"
    assert s.embedding_dimensions == 1536
    assert s.max_upload_bytes == 10 * 1024 * 1024
    assert s.max_pdf_pages == 300
    assert (s.chunk_size_tokens, s.chunk_overlap_tokens) == (800, 120)
    assert s.retrieval_top_k == 5
    assert s.retrieval_max_distance is None  # no threshold until evaluated
    assert s.cors_origins == ["http://localhost:3000"]


def test_missing_api_key_fails() -> None:
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None, embedding_provider="openai")  # type: ignore[call-arg]
    assert "OPENAI_API_KEY" in str(exc.value)


def test_missing_api_key_prevents_app_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # create_app() with no explicit settings reads env + ./.env; run where no .env exists.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValidationError):
        create_app()


def test_blank_api_key_fails(tmp_path: Path) -> None:
    # A blank key is treated as missing, so the selected provider's check rejects it.
    with pytest.raises(ValidationError, match="requires OPENAI_API_KEY"):
        make_settings(tmp_path, openai_api_key="   ")


def test_api_key_not_exposed_in_repr_or_errors(tmp_path: Path) -> None:
    s = make_settings(tmp_path)
    assert TEST_KEY not in repr(s)
    with pytest.raises(ValidationError) as exc:
        make_settings(tmp_path, retrieval_top_k=0)
    assert TEST_KEY not in str(exc.value)


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(800, 800), (100, 200)],
)
def test_overlap_must_be_smaller_than_chunk(tmp_path: Path, size: int, overlap: int) -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP_TOKENS"):
        make_settings(tmp_path, chunk_size_tokens=size, chunk_overlap_tokens=overlap)


@pytest.mark.parametrize("top_k", [0, 21])
def test_top_k_bounds(tmp_path: Path, top_k: int) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, retrieval_top_k=top_k)


@pytest.mark.parametrize("distance", [-0.1, 2.5])
def test_max_distance_bounds(tmp_path: Path, distance: float) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, retrieval_max_distance=distance)


@pytest.mark.parametrize("field", ["max_upload_bytes", "max_pdf_pages", "chunk_size_tokens"])
def test_limits_must_be_positive(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, **{field: 0})


@pytest.mark.parametrize(
    "origins",
    ["*", "localhost:3000", "http://localhost:3000/", "http://localhost:3000/app", "", "ftp://x"],
)
def test_invalid_cors_origins(tmp_path: Path, origins: str) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, cors_allow_origins=origins)


def test_multiple_cors_origins(tmp_path: Path) -> None:
    s = make_settings(tmp_path, cors_allow_origins="http://localhost:3000, http://127.0.0.1:3000")
    assert s.cors_origins == ["http://localhost:3000", "http://127.0.0.1:3000"]


def test_reads_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("CHAT_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", TEST_KEY)
    monkeypatch.setenv("RETRIEVAL_TOP_K", "8")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    s = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert s.retrieval_top_k == 8
    assert s.log_level == "DEBUG"


def test_env_example_parses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The committed .env.example must produce a valid configuration as-is."""
    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    s = Settings(_env_file=env_example, data_dir=tmp_path)  # type: ignore[call-arg]
    assert s.retrieval_max_distance is None  # empty value means "no threshold"
    assert s.cors_origins == ["http://localhost:3000"]


def test_empty_max_distance_env_is_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("CHAT_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", TEST_KEY)
    monkeypatch.setenv("RETRIEVAL_MAX_DISTANCE", "")
    s = Settings(_env_file=None, data_dir=tmp_path)  # type: ignore[call-arg]
    assert s.retrieval_max_distance is None
