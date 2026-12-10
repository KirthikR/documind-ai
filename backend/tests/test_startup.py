from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.stores.vector_store import VectorStoreConfigError


def test_startup_creates_stores(client: TestClient, settings: Settings) -> None:
    assert settings.sqlite_path.is_file()
    assert settings.chroma_dir.is_dir()
    assert settings.tmp_dir.is_dir()


def test_collection_uses_cosine_distance(client: TestClient) -> None:
    assert client.app.state.vector_store.distance_space() == "cosine"


def test_cosine_persists_across_restart(settings: Settings) -> None:
    with TestClient(create_app(settings)):
        pass
    with TestClient(create_app(settings)) as c:
        assert c.app.state.vector_store.distance_space() == "cosine"
        assert c.get("/api/health/ready").status_code == 200


def test_startup_fails_on_existing_non_cosine_collection(settings: Settings) -> None:
    # Simulate a collection created earlier with Chroma's default (L2) space.
    Path(settings.chroma_dir).mkdir(parents=True)
    pre = chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    pre.create_collection(settings.chroma_collection, embedding_function=None)
    del pre

    with pytest.raises(VectorStoreConfigError, match="'l2'"), TestClient(create_app(settings)):
        pass


def test_unknown_route_uses_error_contract(client: TestClient) -> None:
    r = client.get("/api/does-not-exist")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_found", "message": "Not Found"}}


def test_cors_preflight_allowed_origin(client: TestClient) -> None:
    r = client.options(
        "/api/health/ready",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_preflight_denied_origin(client: TestClient) -> None:
    r = client.options(
        "/api/health/ready",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert r.status_code == 400
    assert "access-control-allow-origin" not in r.headers


def test_cors_simple_request_headers(client: TestClient) -> None:
    ok = client.get("/api/health/live", headers={"Origin": "http://localhost:3000"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.get("/api/health/live", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in bad.headers
