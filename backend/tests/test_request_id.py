import json

import pytest
from fastapi.testclient import TestClient

from app.request_context import resolve_request_id


@pytest.mark.parametrize("value", ["abc", "eval-run_1.2", "A" * 64])
def test_valid_ids_accepted(value: str) -> None:
    assert resolve_request_id(value) == value


@pytest.mark.parametrize("value", [None, "", "a" * 65, "has space", "inj\nected", "x;y", "é"])
def test_invalid_ids_replaced(value: str | None) -> None:
    out = resolve_request_id(value)
    assert out != value and len(out) == 32 and out.isalnum()


def test_request_id_in_structured_logs(tmp_path, capfd: pytest.CaptureFixture[str]) -> None:  # noqa: ANN001
    from tests.conftest import running_app
    from tests.fakes import KeywordFakeEmbedder
    from tests.retrieval_support import DIMS, retrieval_settings

    with running_app(retrieval_settings(tmp_path / "d"), embedder=KeywordFakeEmbedder(DIMS)) as c:
        capfd.readouterr()
        r = c.post(
            "/api/retrieval/search",
            json={"question": "hello"},
            headers={"X-Request-ID": "trace-123"},
        )
        assert r.headers["x-request-id"] == "trace-123"
    _, err = capfd.readouterr()
    lines = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    completed = [entry for entry in lines if entry.get("message") == "retrieval completed"]
    assert completed and completed[0]["request_id"] == "trace-123"


def test_invalid_header_replaced(client: TestClient) -> None:
    r = client.get("/api/health/live", headers={"X-Request-ID": "bad id with spaces"})
    assert r.headers["x-request-id"] != "bad id with spaces"
    assert len(r.headers["x-request-id"]) == 32


def test_error_responses_carry_request_id(client: TestClient) -> None:
    r = client.get("/api/documents/nope", headers={"X-Request-ID": "err-1"})
    assert r.status_code == 404 and r.headers["x-request-id"] == "err-1"


def test_cors_exposes_request_id(client: TestClient) -> None:
    r = client.get("/api/health/live", headers={"Origin": "http://localhost:3000"})
    assert "x-request-id" in r.headers["access-control-expose-headers"].lower()


def test_unhandled_500_carries_request_id(tmp_path) -> None:  # noqa: ANN001
    from app.main import create_app
    from tests.conftest import make_settings

    app = create_app(make_settings(tmp_path / "d"))

    @app.get("/api/test-boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/api/test-boom", headers={"X-Request-ID": "t-500"})
    assert r.status_code == 500
    assert r.json() == {"error": {"code": "internal_error", "message": "Internal server error"}}
    assert r.headers["x-request-id"] == "t-500"
