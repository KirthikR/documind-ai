"""OpenAIEmbedder against an in-process httpx.MockTransport (no network)."""

import json
from collections.abc import Callable

import httpx
import pytest

from app.errors import EmbeddingError
from app.services.embeddings import OpenAIEmbedder

KEY = "sk-test-embed-key"


def embedder(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    dims: int = 3,
    batch: int = 2,
    retries: int = 2,
) -> OpenAIEmbedder:
    return OpenAIEmbedder(
        api_key=KEY,
        model="text-embedding-3-small",
        dimensions=dims,
        batch_size=batch,
        timeout=5,
        max_retries=retries,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def ok_response(request: httpx.Request, *, dims: int = 3, reverse: bool = False) -> httpx.Response:
    inputs = json.loads(request.content)["input"]
    data = [
        {"object": "embedding", "index": i, "embedding": [float(i)] + [0.5] * (dims - 1)}
        for i in range(len(inputs))
    ]
    if reverse:
        data.reverse()
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": data,
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
    )


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep retry tests fast; the retry *decision* logic is still the SDK's own.
    monkeypatch.setattr("openai._base_client.time.sleep", lambda _s: None)


def test_batches_and_orders_by_index() -> None:
    seen: list[list[str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body["input"])
        assert body["model"] == "text-embedding-3-small"
        assert req.headers["authorization"] == f"Bearer {KEY}"
        return ok_response(req, reverse=True)

    vectors = embedder(handler).embed(["a", "b", "c"])
    assert seen == [["a", "b"], ["c"]]
    assert [v[0] for v in vectors] == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retries_transient_then_succeeds(status: int) -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(status, json={"error": {"message": "x"}})
        return ok_response(req)

    assert len(embedder(handler, retries=2).embed(["a"])) == 1
    assert calls["n"] == 3


def test_retries_exhausted_is_unavailable() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "down"}})

    with pytest.raises(EmbeddingError) as exc:
        embedder(handler, retries=2).embed(["a"])
    assert exc.value.code == "embedding_unavailable"
    assert calls["n"] == 3


@pytest.mark.parametrize(
    ("status", "code"), [(401, "embedding_auth_failed"), (400, "embedding_failed")]
)
def test_non_retryable_fail_fast(status: int, code: str) -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status, json={"error": {"message": "nope"}})

    with pytest.raises(EmbeddingError) as exc:
        embedder(handler, retries=3).embed(["a"])
    assert exc.value.code == code
    assert calls["n"] == 1
    assert KEY not in exc.value.message


def test_wrong_dimensions_rejected() -> None:
    with pytest.raises(EmbeddingError, match="dimensions"):
        embedder(lambda r: ok_response(r, dims=5), dims=3).embed(["a"])


def test_count_mismatch_rejected() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        resp = ok_response(req)
        body = resp.json()
        body["data"] = body["data"][:1]
        return httpx.Response(200, json=body)

    with pytest.raises(EmbeddingError, match="did not match"):
        embedder(handler).embed(["a", "b"])


# ---------------------------------------------------------------- Cloudflare-migration regressions


def test_plain_rate_limit_behaviour_unchanged() -> None:
    """A non-quota 429 is still retried by the SDK and still maps to embedding_unavailable."""
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"message": "slow down", "type": "requests"}})

    with pytest.raises(EmbeddingError) as exc:
        embedder(handler, retries=2).embed(["a"])
    assert exc.value.code == "embedding_unavailable"
    assert calls["n"] == 3  # SDK retry behaviour unchanged


@pytest.mark.parametrize(
    "error",
    [
        {"message": "no credits", "type": "insufficient_quota", "code": "credit_balance_exhausted"},
        {"message": "quota", "type": "insufficient_quota", "code": None},
    ],
)
def test_quota_exhaustion_maps_to_quota_exhausted(error: dict) -> None:
    """Intentional change: the observed OpenAI quota 429 maps to embedding_quota_exhausted.
    Retry count is unchanged (the SDK still decides retries)."""
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json={"error": error})

    with pytest.raises(EmbeddingError) as exc:
        embedder(handler, retries=2).embed(["a"])
    assert exc.value.code == "embedding_quota_exhausted"
    assert calls["n"] == 3
    assert KEY not in exc.value.message


def test_two_method_interface_is_symmetric() -> None:
    seen: list[list[str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content)["input"])
        return ok_response(req)

    e = embedder(handler)
    assert len(e.embed_documents(["a", "b", "c"])) == 3
    assert len(e.embed_query("q")) == 3  # dims=3 in this fixture
    assert seen == [["a", "b"], ["c"], ["q"]]  # no prefixes for OpenAI
