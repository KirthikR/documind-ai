"""CloudflareEmbedder against an in-process httpx.MockTransport (no network).

These tests verify the client against the DOCUMENTED response format. The live item
shape and optional ``index`` field are still unverified (live smoke-test stage).
Error codes other than 5006 are taken from Cloudflare documentation, not observed live.
"""

import json
import logging
import math
from collections.abc import Callable

import httpx
import pytest

from app.errors import EmbeddingError
from app.logging_config import configure_logging
from app.services.cloudflare import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    CloudflareEmbedder,
    FailureKind,
    classify_failure,
    parse_embedding_response,
)

ACCOUNT = "0123456789abcdef0123456789abcdef"
TOKEN = "cf-test-token-not-real-0000"
MODEL = "@cf/google/embeddinggemma-2"
DIMS = 768


def vec(seed: float = 1.0, dims: int = DIMS) -> list[float]:
    raw = [seed + i * 1e-3 for i in range(dims)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def ok_body(n: int, *, with_index: bool = False, reverse: bool = False) -> dict:
    data = [{"embedding": vec(i + 1.0)} for i in range(n)]
    if with_index:
        for i, item in enumerate(data):
            item["index"] = i
    if reverse:
        data.reverse()
    return {
        "success": True,
        "errors": [],
        "messages": [],
        "result": {"object": "list", "data": data, "model": MODEL, "usage": {}},
    }


def err_body(code: int, message: str = "provider message") -> dict:
    return {"success": False, "errors": [{"code": code, "message": message}], "result": {}}


class Recorder:
    def __init__(self, responses: list[Callable[[httpx.Request], httpx.Response]]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        return handler(request)

    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


def respond(status: int, body: object, headers: dict | None = None):  # noqa: ANN201
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, (dict, list)):
            return httpx.Response(status, json=body, headers=headers)
        return httpx.Response(status, content=str(body).encode(), headers=headers)

    return handler


def echo_ok(request: httpx.Request) -> httpx.Response:
    n = len(json.loads(request.content)["input"])
    return httpx.Response(200, json=ok_body(n))


def make(rec: Recorder, *, batch: int = 64, retries: int = 2):  # noqa: ANN201
    sleeps: list[float] = []
    emb = CloudflareEmbedder(
        account_id=ACCOUNT,
        api_token=TOKEN,
        model=MODEL,
        dimensions=DIMS,
        batch_size=batch,
        timeout=5,
        max_retries=retries,
        http_client=httpx.Client(transport=httpx.MockTransport(rec)),
        sleep=sleeps.append,
        jitter=lambda: 0.0,
    )
    return emb, sleeps


# --------------------------------------------------------------------------- requests


def test_request_url_auth_and_document_prefix() -> None:
    rec = Recorder([echo_ok])
    emb, _ = make(rec)
    out = emb.embed_documents(["chunk one", "chunk two"])
    req = rec.requests[0]
    assert req.method == "POST"
    assert str(req.url) == (
        f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai/run/{MODEL}"
    )
    assert req.headers["authorization"] == f"Bearer {TOKEN}"
    assert rec.bodies()[0] == {
        "input": [f"{DOCUMENT_PREFIX}chunk one", f"{DOCUMENT_PREFIX}chunk two"]
    }
    assert DOCUMENT_PREFIX == "title: none | text: "
    assert len(out) == 2 and all(len(v) == DIMS for v in out)


def test_query_prefix() -> None:
    rec = Recorder([echo_ok])
    emb, _ = make(rec)
    v = emb.embed_query("What is the capital of France?")
    assert rec.bodies()[0] == {"input": [f"{QUERY_PREFIX}What is the capital of France?"]}
    assert QUERY_PREFIX == "task: search result | query: "
    assert len(v) == DIMS


def test_batching_preserves_order() -> None:
    rec = Recorder([echo_ok])
    emb, _ = make(rec, batch=2)
    texts = [f"t{i}" for i in range(5)]
    out = emb.embed_documents(texts)
    assert [len(b["input"]) for b in rec.bodies()] == [2, 2, 1]
    assert [b["input"] for b in rec.bodies()] == [
        [DOCUMENT_PREFIX + "t0", DOCUMENT_PREFIX + "t1"],
        [DOCUMENT_PREFIX + "t2", DOCUMENT_PREFIX + "t3"],
        [DOCUMENT_PREFIX + "t4"],
    ]
    assert len(out) == 5


def test_index_reorders_when_present_on_all_items() -> None:
    rec = Recorder([respond(200, ok_body(3, with_index=True, reverse=True))])
    emb, _ = make(rec)
    out = emb.embed_documents(["a", "b", "c"])
    assert out == [vec(1.0), vec(2.0), vec(3.0)]


# --------------------------------------------------------------------------- strict parsing


def _malformed_cases() -> list[tuple[str, object]]:
    good = ok_body(2)
    cases: list[tuple[str, object]] = [
        ("not json", "<html>oops</html>"),
        ("body list", [1, 2]),
        ("success false no code", {**good, "success": False}),
        ("success missing", {k: v for k, v in good.items() if k != "success"}),
        ("result missing", {"success": True}),
        ("result not object", {"success": True, "result": []}),
        ("data missing", {"success": True, "result": {}}),
        ("count mismatch", ok_body(1)),
        ("bare list items", {"success": True, "result": {"data": [vec(), vec()]}}),
        (
            "partial index",
            {
                "success": True,
                "result": {"data": [{"embedding": vec(), "index": 0}, {"embedding": vec()}]},
            },
        ),
        (
            "index not permutation",
            {
                "success": True,
                "result": {
                    "data": [{"embedding": vec(), "index": 0}, {"embedding": vec(), "index": 0}]
                },
            },
        ),
        (
            "index bool",
            {
                "success": True,
                "result": {
                    "data": [{"embedding": vec(), "index": True}, {"embedding": vec(), "index": 0}]
                },
            },
        ),
        ("767 dims", {"success": True, "result": {"data": [{"embedding": vec(dims=767)}] * 2}}),
        ("769 dims", {"success": True, "result": {"data": [{"embedding": vec(dims=769)}] * 2}}),
        (
            "nan",
            '{"success": true, "result": {"data": [{"embedding": ['
            + ", ".join(["NaN"] * DIMS)
            + ']}, {"embedding": ['
            + ", ".join(["0.1"] * DIMS)
            + "]}]}}",
        ),
        ("bool values", {"success": True, "result": {"data": [{"embedding": [True] * DIMS}] * 2}}),
        (
            "string values",
            {"success": True, "result": {"data": [{"embedding": ["0.1"] * DIMS}] * 2}},
        ),
        ("embedding missing", {"success": True, "result": {"data": [{"vector": vec()}] * 2}}),
    ]
    return cases


@pytest.mark.parametrize(
    ("name", "body"), _malformed_cases(), ids=[c[0] for c in _malformed_cases()]
)
def test_malformed_200_responses_rejected_without_retry(name: str, body: object) -> None:
    rec = Recorder([respond(200, body)])
    emb, sleeps = make(rec)
    with pytest.raises(EmbeddingError) as exc:
        emb.embed_documents(["a", "b"])
    assert exc.value.code == "embedding_failed"
    assert len(rec.requests) == 1 and sleeps == []


def test_parse_accepts_infinite_check_and_returns_floats() -> None:
    body = {"success": True, "result": {"data": [{"embedding": [1] + [0] * (DIMS - 1)}]}}
    out = parse_embedding_response(body, expected=1, dimensions=DIMS)
    assert out == [[1.0] + [0.0] * (DIMS - 1)] and all(isinstance(x, float) for x in out[0])


def test_inf_rejected() -> None:
    body = {"success": True, "result": {"data": [{"embedding": [math.inf] * DIMS}]}}
    with pytest.raises(EmbeddingError):
        parse_embedding_response(body, expected=1, dimensions=DIMS)


# --------------------------------------------------------------------------- error mapping


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (
            400,
            err_body(5006, "AiError: Bad input: oneOf not met"),
            "embedding_failed",
        ),  # observed live
        (401, err_body(10000, "Authentication error"), "embedding_auth_failed"),
        (401, {"success": False}, "embedding_auth_failed"),
        (403, err_body(10000), "embedding_auth_failed"),
        (403, err_body(5035), "embedding_model_unavailable"),  # paid plan required
        (410, err_body(5028), "embedding_model_unavailable"),  # deprecated
        (404, err_body(3042), "embedding_model_unavailable"),  # invalid model id
        (400, err_body(5007), "embedding_model_unavailable"),  # no such model
        (429, err_body(3036), "embedding_quota_exhausted"),  # daily allocation
        (413, err_body(3006), "embedding_failed"),  # request too large
        (422, "not json", "embedding_failed"),
        (200, err_body(5006), "embedding_failed"),  # 200 but success=false with a code
    ],
)
def test_permanent_failures_not_retried(status: int, body: object, code: str) -> None:
    rec = Recorder([respond(status, body)])
    emb, sleeps = make(rec)
    with pytest.raises(EmbeddingError) as exc:
        emb.embed_documents(["a"])
    assert exc.value.code == code
    assert len(rec.requests) == 1 and sleeps == []


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (429, err_body(3040)),  # capacity
        (429, {"success": False}),  # rate limit without a code
        (408, err_body(3007)),
        (500, "server error"),
        (502, err_body(1)),
        (503, {"success": False, "errors": []}),
    ],
)
def test_transient_failures_retried_then_succeed(status: int, body: object) -> None:
    rec = Recorder([respond(status, body), respond(status, body), echo_ok])
    emb, sleeps = make(rec, retries=2)
    out = emb.embed_documents(["a"])
    assert len(out) == 1
    assert len(rec.requests) == 3
    assert sleeps == [0.5, 1.0]  # exponential backoff (jitter fixed at 0)


def test_transient_failures_exhaust_retries() -> None:
    rec = Recorder([respond(429, err_body(3040))])
    emb, sleeps = make(rec, retries=2)
    with pytest.raises(EmbeddingError) as exc:
        emb.embed_query("q")
    assert exc.value.code == "embedding_unavailable"
    assert len(rec.requests) == 3 and len(sleeps) == 2


def test_zero_retries_configured() -> None:
    rec = Recorder([respond(503, "down")])
    emb, sleeps = make(rec, retries=0)
    with pytest.raises(EmbeddingError):
        emb.embed_query("q")
    assert len(rec.requests) == 1 and sleeps == []


def test_retry_after_honoured_and_capped() -> None:
    rec = Recorder([respond(429, err_body(3040), {"Retry-After": "3"}), echo_ok])
    emb, sleeps = make(rec)
    emb.embed_query("q")
    assert sleeps == [3.0]

    rec2 = Recorder([respond(429, err_body(3040), {"Retry-After": "120"}), echo_ok])
    emb2, sleeps2 = make(rec2)
    with pytest.raises(EmbeddingError) as exc:
        emb2.embed_query("q")
    assert exc.value.code == "embedding_unavailable"
    assert len(rec2.requests) == 1 and sleeps2 == []  # too long: fail now, do not wait


@pytest.mark.parametrize("exc_type", [httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError])
def test_transport_errors_are_transient(exc_type: type[Exception]) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise exc_type("boom", request=request)
        return echo_ok(request)

    emb, sleeps = make(Recorder([handler]))
    assert len(emb.embed_query("q")) == DIMS
    assert len(sleeps) == 1


def test_classifier_codes_take_precedence_over_status() -> None:
    assert classify_failure(429, err_body(3036)).kind is FailureKind.QUOTA
    assert classify_failure(429, err_body(3040)).kind is FailureKind.TRANSIENT
    assert classify_failure(403, err_body(5035)).kind is FailureKind.MODEL_UNAVAILABLE
    assert classify_failure(403, None).kind is FailureKind.AUTH
    assert classify_failure(400, err_body(5006)).kind is FailureKind.REJECTED
    assert classify_failure(400, {"errors": [{"code": True}]}).kind is FailureKind.REJECTED


# --------------------------------------------------------------------------- secrecy


def test_app_logging_keeps_http_client_loggers_quiet() -> None:
    # httpx logs the full request URL at INFO, and the Cloudflare URL contains the
    # account id; the application's logging setup must keep these loggers at WARNING.
    configure_logging("DEBUG")
    for name in ("httpx", "httpcore", "openai"):
        assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING


def test_no_secret_or_text_in_errors_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    configure_logging("DEBUG")  # the application's logging setup, at its most verbose
    caplog.set_level(logging.DEBUG)
    secret_text = "PRIVATE_DOCUMENT_TEXT_42"
    leaky = err_body(5006, f"echo {secret_text} {TOKEN} {ACCOUNT}")
    for status, body in [(400, leaky), (429, err_body(3036)), (200, {"success": True})]:
        rec = Recorder([respond(status, body)])
        emb, _ = make(rec)
        with pytest.raises(EmbeddingError) as exc:
            emb.embed_documents([secret_text])
        rendered = f"{exc.value} {exc.value.message} {exc.value.code} {exc.value!r}"
        for s in (TOKEN, ACCOUNT, secret_text):
            assert s not in rendered
    for s in (TOKEN, ACCOUNT, secret_text, "api.cloudflare.com"):
        assert s not in caplog.text
    assert "cloudflare embedding request failed" in caplog.text  # logging is active
