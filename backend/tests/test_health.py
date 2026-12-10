"""Liveness/readiness tests.

Startup vs readiness: invalid configuration or a mis-configured Chroma collection aborts
startup (tested in test_startup.py), so such a process never serves /ready. The 503 cases
here simulate dependencies that break *after* a successful startup.
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings


def test_live(client: TestClient) -> None:
    r = client.get("/api/health/live")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ready_all_ok(client: TestClient) -> None:
    r = client.get("/api/health/ready")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ready",
        "checks": {"config": "ok", "sqlite": "ok", "chroma": "ok", "tmp_dir": "ok"},
        "provider_configured": True,
        # Phase 2A (approved contract addition): informational cleanup backlog.
        "pending_vector_cleanup": 0,
    }


def test_ready_does_not_leak_key(client: TestClient) -> None:
    assert "sk-test" not in client.get("/api/health/ready").text


def _boom() -> None:
    raise RuntimeError("simulated failure")


@pytest.mark.parametrize(
    ("attr", "method", "check"),
    [("vector_store", "check", "chroma"), ("registry", "check_writable", "sqlite")],
)
def test_ready_503_when_dependency_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, attr: str, method: str, check: str
) -> None:
    monkeypatch.setattr(getattr(client.app.state, attr), method, _boom)
    r = client.get("/api/health/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"][check] == "error"
    # Liveness is independent of dependencies.
    assert client.get("/api/health/live").status_code == 200


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores chmod")
def test_ready_503_when_tmp_dir_unwritable(client: TestClient, settings: Settings) -> None:
    tmp_dir: Path = settings.tmp_dir
    tmp_dir.chmod(0o500)
    try:
        r = client.get("/api/health/ready")
        assert r.status_code == 503
        assert r.json()["checks"]["tmp_dir"] == "error"
    finally:
        tmp_dir.chmod(0o700)


def test_ready_503_when_sqlite_file_removed_and_dir_readonly(
    client: TestClient, settings: Settings
) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores chmod")
    # A real (not monkeypatched) SQLite failure: the db cannot be re-created.
    for suffix in ("", "-wal", "-shm"):
        Path(str(settings.sqlite_path) + suffix).unlink(missing_ok=True)
    settings.data_dir.chmod(0o500)
    try:
        r = client.get("/api/health/ready")
        assert r.status_code == 503
        assert r.json()["checks"]["sqlite"] == "error"
    finally:
        settings.data_dir.chmod(0o700)
