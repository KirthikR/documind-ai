"""Chat provider client over httpx.MockTransport through the OpenAI SDK (no network).

Only the successful chat shape and Cloudflare error-body delivery via ``e.body`` were
observed live; the specific error codes below come from Cloudflare documentation.
"""

import json
import logging

import httpx
import pytest

from app.errors import ChatError
from app.logging_config import configure_logging
from app.services.chat import ChatMessage, OpenAICompatibleChatClient, build_chat_provider
from tests.conftest import (
    TEST_CF_ACCOUNT,
    TEST_CF_TOKEN,
    TEST_KEY,
    make_cloudflare_settings,
    make_settings,
)

MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
MSGS = [ChatMessage("system", "rules"), ChatMessage("user", "SECRET_PROMPT_TEXT question")]


def ok(content: object = "Answer [1].", finish: str = "stop", usage: dict | None = None):  # noqa: ANN201
    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ],
        "usage": usage
        or {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "neurons": 2.5},
    }
    return lambda req: httpx.Response(200, json=body)


def err(status: int, code: int | None = None, headers: dict | None = None):  # noqa: ANN201
    body = {
        "success": False,
        "errors": [{"code": code, "message": "m"}] if code else [],
        "result": {},
    }
    return lambda req: httpx.Response(status, json=body, headers=headers)


class Script:
    def __init__(self, steps: list) -> None:
        self.steps = steps
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.steps[min(len(self.requests) - 1, len(self.steps) - 1)]
        if isinstance(step, Exception):
            raise step
        return step(request)


def client(script: Script, *, provider: str = "cloudflare", app_retries: int = 2):  # noqa: ANN201
    sleeps: list[float] = []
    c = OpenAICompatibleChatClient(
        provider=provider,
        model=MODEL,
        api_key=TEST_CF_TOKEN,
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{TEST_CF_ACCOUNT}/ai/v1",
        timeout=5,
        sdk_max_retries=0,
        app_max_retries=app_retries,
        http_client=httpx.Client(transport=httpx.MockTransport(script)),
        sleep=sleeps.append,
        jitter=lambda: 0.0,
    )
    return c, sleeps


def complete(c):  # noqa: ANN001, ANN201
    return c.complete(MSGS, max_tokens=64, temperature=0.0)


def test_request_shape_and_parse() -> None:
    s = Script([ok()])
    c, _ = client(s)
    out = complete(c)
    req = s.requests[0]
    assert str(req.url) == (
        f"https://api.cloudflare.com/client/v4/accounts/{TEST_CF_ACCOUNT}/ai/v1/chat/completions"
    )
    assert req.headers["authorization"] == f"Bearer {TEST_CF_TOKEN}"
    body = json.loads(req.content)
    assert body["model"] == MODEL and body["stream"] is False
    assert body["max_tokens"] == 64 and body["temperature"] == 0.0
    assert body["messages"] == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "SECRET_PROMPT_TEXT question"},
    ]
    assert "tools" not in body and "functions" not in body
    assert out.text == "Answer [1]." and out.finish_reason == "stop"
    assert out.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "neurons": 2.5,
    }


def test_length_finish_reason_is_returned() -> None:
    c, _ = client(Script([ok(finish="length")]))
    assert complete(c).finish_reason == "length"


@pytest.mark.parametrize(
    "handler",
    [
        ok(content=""),
        ok(content="   "),
        ok(content=None),
        lambda req: httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": MODEL,
                "choices": [],
            },
        ),
        lambda req: httpx.Response(
            200, json={"id": "x", "object": "chat.completion", "created": 0, "model": MODEL}
        ),
    ],
    ids=["empty", "blank", "null", "no-choices", "missing-choices"],
)
def test_malformed_responses(handler) -> None:  # noqa: ANN001
    s = Script([handler])
    c, sleeps = client(s)
    with pytest.raises(ChatError) as exc:
        complete(c)
    assert exc.value.code == "chat_failed" and len(s.requests) == 1 and sleeps == []


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (401, 10000, "chat_auth_failed"),
        (403, None, "chat_auth_failed"),
        (403, 5035, "chat_model_unavailable"),
        (410, 5028, "chat_model_unavailable"),
        (404, 3042, "chat_model_unavailable"),
        (400, 5007, "chat_model_unavailable"),
        (429, 3036, "chat_quota_exhausted"),
        (400, 5006, "chat_failed"),
        (413, 3006, "chat_failed"),
    ],
)
def test_permanent_errors_not_retried(status: int, code: int | None, expected: str) -> None:
    s = Script([err(status, code)])
    c, sleeps = client(s)
    with pytest.raises(ChatError) as exc:
        complete(c)
    assert exc.value.code == expected
    assert len(s.requests) == 1 and sleeps == []


@pytest.mark.parametrize(
    "step",
    [
        err(429, 3040),
        err(429),
        err(408, 3007),
        err(500),
        err(503),
        httpx.ConnectError("boom"),
        httpx.ReadTimeout("slow"),
    ],
    ids=["capacity", "429-no-code", "timeout-3007", "500", "503", "connect", "read-timeout"],
)
def test_transient_errors_retried_then_succeed(step) -> None:  # noqa: ANN001
    s = Script([step, step, ok()])
    c, sleeps = client(s, app_retries=2)
    assert complete(c).text == "Answer [1]."
    assert len(s.requests) == 3 and sleeps == [0.5, 1.0]


def test_transient_exhaustion_and_retry_after() -> None:
    s = Script([err(429, 3040)])
    c, sleeps = client(s, app_retries=2)
    with pytest.raises(ChatError) as exc:
        complete(c)
    assert exc.value.code == "chat_unavailable" and len(s.requests) == 3
    s2 = Script([err(429, 3040, {"Retry-After": "120"})])
    c2, sleeps2 = client(s2)
    with pytest.raises(ChatError):
        complete(c2)
    assert len(s2.requests) == 1 and sleeps2 == []


def test_openai_quota_body_maps_to_quota() -> None:
    body = {
        "error": {
            "message": "no credits",
            "type": "insufficient_quota",
            "code": "credit_balance_exhausted",
        }
    }
    s = Script([lambda req: httpx.Response(429, json=body)])
    c, _ = client(s, provider="openai", app_retries=2)
    with pytest.raises(ChatError) as exc:
        complete(c)
    assert exc.value.code == "chat_quota_exhausted" and len(s.requests) == 1


def test_build_chat_provider(tmp_path) -> None:  # noqa: ANN001
    cf = build_chat_provider(make_cloudflare_settings(tmp_path))
    assert (cf.provider, cf.model, cf.app_max_retries) == ("cloudflare", MODEL, 2)
    assert cf._client.max_retries == 0  # type: ignore[attr-defined]
    assert str(cf._client.base_url).endswith(f"/accounts/{TEST_CF_ACCOUNT}/ai/v1/")  # type: ignore[attr-defined]
    oa = build_chat_provider(make_settings(tmp_path))
    assert (oa.provider, oa.model, oa.app_max_retries) == ("openai", "gpt-4o-mini", 0)
    assert oa._client.max_retries == 3  # type: ignore[attr-defined]  # SDK retries, as embeddings
    assert TEST_KEY not in repr(oa) and TEST_CF_TOKEN not in repr(cf)


def test_no_secrets_or_prompt_in_errors_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    configure_logging("DEBUG")
    caplog.set_level(logging.DEBUG)
    for step in (err(400, 5006), err(429, 3036), ok(content="")):
        c, _ = client(Script([step]))
        with pytest.raises(ChatError) as exc:
            complete(c)
        text = f"{exc.value} {exc.value.message!r} {exc.value!r}"
        for secret in (TEST_CF_TOKEN, TEST_CF_ACCOUNT, "SECRET_PROMPT_TEXT"):
            assert secret not in text
    for secret in (TEST_CF_TOKEN, TEST_CF_ACCOUNT, "SECRET_PROMPT_TEXT", "api.cloudflare.com"):
        assert secret not in caplog.text
    assert "chat request failed" in caplog.text
