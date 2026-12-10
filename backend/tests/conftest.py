from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.stores.vector_store import ChromaVectorStore
from tests.fakes import FailingVectorStore, FakeEmbedder

TEST_KEY = "sk-test-not-a-real-key"


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure no developer environment variable (or alias) leaks into tests."""
    aliases = ("EMBEDDING_DIMENSIONS", "OPENAI_TIMEOUT_SECONDS")
    for name in [*(n.upper() for n in Settings.model_fields), *aliases]:
        monkeypatch.delenv(name, raising=False)


def make_settings(data_dir: Path, **overrides: object) -> Settings:
    """OpenAI-provider settings: the pre-migration suite keeps exercising the OpenAI path.
    Cloudflare-provider settings are built with ``make_cloudflare_settings``."""
    values: dict[str, object] = {
        "embedding_provider": "openai",
        # D6: the chat provider's credentials are validated too; OpenAI chat reuses the key.
        "chat_provider": "openai",
        "openai_api_key": TEST_KEY,
        "data_dir": data_dir,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


TEST_CF_ACCOUNT = "0123456789abcdef0123456789abcdef"
TEST_CF_TOKEN = "cf-test-token-not-real-0000"


def make_cloudflare_settings(data_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "embedding_provider": "cloudflare",
        "cloudflare_account_id": TEST_CF_ACCOUNT,
        "cloudflare_api_token": TEST_CF_TOKEN,
        "data_dir": data_dir,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path / "data")


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    # Entering the context runs the lifespan (startup) and exits it (shutdown).
    with TestClient(create_app(settings)) as c:
        yield c


# --------------------------------------------------------------------------- Phase 2A

TEST_DIMS = 8


def make_doc_settings(data_dir: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {"embedding_dimensions": TEST_DIMS}
    values.update(overrides)
    return make_settings(data_dir, **values)


@contextmanager
def running_app(
    settings: Settings,
    *,
    embedder: object | None = None,
    failing: bool = False,
    configure: Callable[[FailingVectorStore], None] | None = None,
    raise_server_exceptions: bool = True,
    chat_provider: object | None = None,
) -> Iterator[TestClient]:
    """Start (and on exit stop) an app over ``settings.data_dir`` with fake embeddings.

    With ``failing=True`` the service talks to Chroma through a FailingVectorStore,
    available as ``client.app.state.service_vector_store``; ``configure`` is applied
    before startup so failures can also be injected into startup reconciliation.
    """

    def wrap(inner: ChromaVectorStore) -> FailingVectorStore:
        store = FailingVectorStore(inner)
        if configure:
            configure(store)
        return store

    app = create_app(
        settings,
        embedder=embedder or FakeEmbedder(TEST_DIMS),  # type: ignore[arg-type]
        vector_store_wrapper=wrap if (failing or configure) else None,
        chat_provider=chat_provider,  # type: ignore[arg-type]
    )
    with TestClient(app, raise_server_exceptions=raise_server_exceptions) as c:
        yield c
