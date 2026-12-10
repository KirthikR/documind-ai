"""Provider configuration, startup registry guard, readiness contract, and Phase 2A
failure/cleanup behaviour with a Cloudflare embedder on a mocked transport (no network)."""

import json
import math
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import (
    CLOUDFLARE_CHAT_MODEL,
    CLOUDFLARE_EMBEDDING_MODEL,
    Settings,
)
from app.main import RegistryModelMismatchError, create_app
from app.services.cloudflare import CloudflareEmbedder
from app.services.embeddings import OpenAIEmbedder, build_embedder
from app.stores.registry import DocumentStatus, SQLiteRegistry
from tests.conftest import (
    TEST_CF_ACCOUNT,
    TEST_CF_TOKEN,
    TEST_KEY,
    make_cloudflare_settings,
    make_settings,
)

# --------------------------------------------------------------------------- configuration


def cf(**kw: object) -> Settings:
    values: dict[str, object] = {
        "cloudflare_account_id": TEST_CF_ACCOUNT,
        "cloudflare_api_token": TEST_CF_TOKEN,
    }
    values.update(kw)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def test_cloudflare_is_the_default_provider() -> None:
    s = cf()
    assert (s.embedding_provider, s.chat_provider) == ("cloudflare", "cloudflare")
    assert s.embedding_model == CLOUDFLARE_EMBEDDING_MODEL == "@cf/google/embeddinggemma-2"
    assert s.embedding_dimensions == 768
    assert s.chat_model == CLOUDFLARE_CHAT_MODEL == "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    assert s.provider_configured is True
    assert s.openai_api_key is None  # OpenAI key no longer required


@pytest.mark.parametrize(
    ("kw", "missing"),
    [
        ({"cloudflare_account_id": None}, "CLOUDFLARE_ACCOUNT_ID"),
        ({"cloudflare_api_token": None}, "CLOUDFLARE_API_TOKEN"),
        ({"cloudflare_api_token": "   "}, "CLOUDFLARE_API_TOKEN"),
        ({"cloudflare_account_id": "", "cloudflare_api_token": ""}, "CLOUDFLARE_ACCOUNT_ID"),
    ],
)
def test_cloudflare_requires_credentials(kw: dict, missing: str) -> None:
    with pytest.raises(ValidationError, match=missing):
        cf(**kw)


@pytest.mark.parametrize("bad", ["ABCDEF0123456789abcdef0123456789", "abc", "g" * 32, "0" * 33])
def test_account_id_format_never_echoed(bad: str) -> None:
    with pytest.raises(ValidationError) as exc:
        cf(cloudflare_account_id=bad)
    assert "32 lowercase hex" in str(exc.value)
    assert bad not in str(exc.value).replace("input_value", "") or bad == "abc"


@pytest.mark.parametrize(
    "kw",
    [
        {"chunk_size_tokens": 10, "chunk_overlap_tokens": 20},  # model-level error
        {"cloudflare_account_id": None},  # provider error (model-level)
        {"retrieval_top_k": 0},  # field-level error
    ],
)
def test_secrets_not_in_repr_or_errors(kw: dict) -> None:
    assert TEST_CF_TOKEN not in repr(cf())
    with pytest.raises(ValidationError) as exc:
        cf(openai_api_key=TEST_KEY, **kw)
    text = str(exc.value)
    for secret in (TEST_CF_TOKEN, TEST_CF_ACCOUNT, TEST_KEY, TEST_CF_TOKEN[:5], TEST_KEY[:5]):
        assert secret not in text


def test_cloudflare_only_supports_documented_embedding_model() -> None:
    with pytest.raises(ValidationError, match="supports only"):
        cf(cloudflare_embedding_model="@cf/baai/bge-small-en-v1.5")


def test_providers_are_independent() -> None:
    # Independent selection is preserved; under D6 (Phase 2C) each selected provider's
    # credentials must be present.
    s = Settings(
        _env_file=None,
        embedding_provider="openai",
        chat_provider="cloudflare",
        openai_api_key=TEST_KEY,
        cloudflare_account_id=TEST_CF_ACCOUNT,
        cloudflare_api_token=TEST_CF_TOKEN,
    )  # type: ignore[call-arg]
    assert (s.embedding_model, s.embedding_dimensions) == ("text-embedding-3-small", 1536)
    assert s.chat_model == CLOUDFLARE_CHAT_MODEL
    s2 = cf(chat_provider="openai", openai_api_key=TEST_KEY)
    assert s2.chat_model == "gpt-4o-mini" and s2.embedding_model == CLOUDFLARE_EMBEDDING_MODEL


def test_openai_variables_never_leak_into_cloudflare(monkeypatch: pytest.MonkeyPatch) -> None:
    # A pre-migration .env sets these; they must not affect the Cloudflare configuration.
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "1536")
    s = cf()
    assert (s.embedding_model, s.embedding_dimensions) == (CLOUDFLARE_EMBEDDING_MODEL, 768)
    assert s.chat_model == CLOUDFLARE_CHAT_MODEL


def test_backward_compatible_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("CHAT_PROVIDER", "openai")  # D6: chat credentials validated too
    monkeypatch.setenv("OPENAI_API_KEY", TEST_KEY)
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "256")  # pre-migration name
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "12")  # pre-migration name
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.embedding_dimensions == 256 and s.openai_embedding_dimensions == 256
    assert s.provider_timeout_seconds == 12
    monkeypatch.setenv("PROVIDER_TIMEOUT_SECONDS", "7")  # new name wins
    assert Settings(_env_file=None).provider_timeout_seconds == 7  # type: ignore[call-arg]


def test_env_example_selects_cloudflare_with_fake_placeholders(tmp_path: Path) -> None:
    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    s = Settings(_env_file=env_example, data_dir=tmp_path)  # type: ignore[call-arg]
    assert s.embedding_provider == "cloudflare"
    assert s.cloudflare_account_id == "0" * 32  # obviously fake placeholder
    text = env_example.read_text()
    assert "NEXT_PUBLIC_CLOUDFLARE" not in text and "NEXT_PUBLIC_OPENAI" not in text


def test_build_embedder_selects_provider(tmp_path: Path) -> None:
    assert isinstance(build_embedder(make_cloudflare_settings(tmp_path)), CloudflareEmbedder)
    assert isinstance(build_embedder(make_settings(tmp_path)), OpenAIEmbedder)


# --------------------------------------------------------------------------- readiness


def test_readiness_reports_provider_configured_for_cloudflare(tmp_path: Path) -> None:
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=_mock_cf_embedder([]))) as c:
        body = c.get("/api/health/ready").json()
    assert body["provider_configured"] is True
    assert "openai_configured" not in body
    assert not any("chat" in key for key in body)  # no chat readiness is claimed
    assert TEST_CF_TOKEN not in json.dumps(body) and TEST_CF_ACCOUNT not in json.dumps(body)


# --------------------------------------------------------------------------- startup guard


def _seed_ready(data_dir: Path, model: str) -> None:
    reg = SQLiteRegistry(data_dir / "registry.sqlite3")
    reg.initialise()
    doc = "a" * 64
    reg.claim(doc, filename="x.txt", content_type="text/plain", size_bytes=1, embedding_model=model)
    reg.mark_ready(doc, page_count=None, chunk_count=1)


def test_guard_refuses_ready_documents_from_another_model(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _seed_ready(data, "text-embedding-3-small")  # an OpenAI-era data directory
    before = (data / "registry.sqlite3").read_bytes()
    app = create_app(make_cloudflare_settings(data), embedder=_mock_cf_embedder([]))
    with pytest.raises(RegistryModelMismatchError, match="text-embedding-3-small"), TestClient(app):
        pass
    # Read-only: the registry still holds the document, untouched by the refused startup.
    rec = SQLiteRegistry(data / "registry.sqlite3").get("a" * 64)
    assert rec is not None and rec.status is DocumentStatus.READY
    assert rec.embedding_model == "text-embedding-3-small"
    assert len(before) > 0


def test_guard_allows_matching_model_and_ignores_non_ready_rows(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _seed_ready(data, "text-embedding-3-small")
    reg = SQLiteRegistry(data / "registry.sqlite3")
    reg.claim(
        "b" * 64,
        filename="y.txt",
        content_type="text/plain",
        size_bytes=1,
        embedding_model="@cf/google/embeddinggemma-2",
    )
    reg.mark_failed("b" * 64, error_code="e", error_message="m", vectors_clean=True)
    s = make_settings(data)  # OpenAI provider matches the ready row; failed rows ignored
    with TestClient(create_app(s)) as c:
        assert c.get("/api/health/live").status_code == 200


def test_ready_counts_by_model_is_read_only(tmp_path: Path) -> None:
    data = tmp_path / "d"
    data.mkdir()
    _seed_ready(data, "m1")
    reg = SQLiteRegistry(data / "registry.sqlite3")
    assert reg.ready_counts_by_model() == {"m1": 1}


# ------------------------------------------------------------- Phase 2A with Cloudflare


def _vector(text: str) -> list[float]:
    raw = [((hash(text) >> (i % 32)) & 0xFF) / 255.0 + 0.01 for i in range(768)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class CFScript:
    """Scripted Cloudflare responses: each entry is a status/body or 'ok' (echo)."""

    def __init__(self, script: list[object]) -> None:
        self.script = script
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        step = (
            self.script[min(len(self.requests) - 1, len(self.script) - 1)] if self.script else "ok"
        )
        if step == "ok":
            data = [{"embedding": _vector(t)} for t in body["input"]]
            return httpx.Response(200, json={"success": True, "result": {"data": data}})
        status, payload = step  # type: ignore[misc]
        return httpx.Response(status, json=payload)


def _mock_cf_embedder(script: list[object]) -> CloudflareEmbedder:
    return CloudflareEmbedder(
        account_id=TEST_CF_ACCOUNT,
        api_token=TEST_CF_TOKEN,
        model=CLOUDFLARE_EMBEDDING_MODEL,
        dimensions=768,
        batch_size=64,
        timeout=5,
        max_retries=2,
        http_client=httpx.Client(transport=httpx.MockTransport(CFScript(script))),
        sleep=lambda _s: None,
        jitter=lambda: 0.0,
    )


def _upload(c: TestClient, data: bytes):  # noqa: ANN202
    return c.post("/api/documents", files={"file": ("a.txt", data, "text/plain")})


TEXT = b"Zebras migrate across the savanna. " * 40


def test_cloudflare_end_to_end_offline_ingest_and_retrieve(tmp_path: Path) -> None:
    emb = _mock_cf_embedder(["ok"])
    script: CFScript = emb._client._transport.handler  # type: ignore[attr-defined]
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=emb)) as c:
        r = _upload(c, TEXT)
        assert r.status_code == 201, r.text
        assert r.json()["embedding_model"] == CLOUDFLARE_EMBEDDING_MODEL
        assert all(t.startswith("title: none | text: ") for t in script.requests[0]["input"])
        res = c.post("/api/retrieval/search", json={"question": "zebras"}).json()
        assert res["status"] == "ok" and res["results"]
        assert script.requests[-1]["input"] == ["task: search result | query: zebras"]
        cfg = c.app.state.vector_store._persisted()["embedding_function"]["config"]
        assert cfg == {"model": CLOUDFLARE_EMBEDDING_MODEL, "dimensions": 768}


def test_cloudflare_quota_failure_keeps_phase2a_cleanup(tmp_path: Path) -> None:
    quota = (429, {"success": False, "errors": [{"code": 3036, "message": "daily"}]})
    emb = _mock_cf_embedder([quota])
    script: CFScript = emb._client._transport.handler  # type: ignore[attr-defined]
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=emb)) as c:
        r = _upload(c, TEXT)
        assert r.status_code == 502
        assert r.json()["error"]["code"] == "embedding_quota_exhausted"
        assert len(script.requests) == 1  # never retried
        rec = c.app.state.registry.get(r.json()["error"]["document_id"])
        assert rec.status is DocumentStatus.FAILED and rec.error_code == "embedding_quota_exhausted"
        assert rec.needs_vector_cleanup is False
        assert c.app.state.vector_store.ids_for_document(rec.id) == set()
        assert list(s.tmp_dir.iterdir()) == []


def test_cloudflare_capacity_retry_then_ready(tmp_path: Path) -> None:
    busy = (429, {"success": False, "errors": [{"code": 3040, "message": "capacity"}]})
    emb = _mock_cf_embedder([busy, "ok"])
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=emb)) as c:
        r = _upload(c, TEXT)
        assert r.status_code == 201 and r.json()["status"] == "ready"


def test_cloudflare_paid_plan_and_retry_upload(tmp_path: Path) -> None:
    paid = (403, {"success": False, "errors": [{"code": 5035, "message": "paid"}]})
    emb = _mock_cf_embedder([paid, "ok"])
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=emb)) as c:
        r = _upload(c, TEXT)
        assert (r.status_code, r.json()["error"]["code"]) == (502, "embedding_model_unavailable")
        r2 = _upload(c, TEXT)  # Phase 2A retry path: failed -> processing -> ready
        assert r2.status_code == 201
        rec = c.app.state.registry.get(r2.json()["id"])
        assert (rec.status, rec.attempts) == (DocumentStatus.READY, 2)


def test_cloudflare_malformed_response_fails_cleanly(tmp_path: Path) -> None:
    bad = (200, {"success": True, "result": {"data": [{"embedding": [0.1] * 767}]}})
    emb = _mock_cf_embedder([bad])
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=emb)) as c:
        r = c.post("/api/documents", files={"file": ("a.txt", b"short text", "text/plain")})
        assert (r.status_code, r.json()["error"]["code"]) == (502, "embedding_failed")
        rec = c.app.state.registry.get(r.json()["error"]["document_id"])
        assert rec.status is DocumentStatus.FAILED and not rec.needs_vector_cleanup


def test_query_embedding_failure_maps_to_502(tmp_path: Path) -> None:
    emb = _mock_cf_embedder(["ok", (429, {"success": False, "errors": [{"code": 3036}]})])
    s = make_cloudflare_settings(tmp_path / "data")
    with TestClient(create_app(s, embedder=emb)) as c:
        assert _upload(c, TEXT).status_code == 201
        r = c.post("/api/retrieval/search", json={"question": "zebras"})
        assert (r.status_code, r.json()["error"]["code"]) == (502, "embedding_quota_exhausted")
