"""Request IDs: accepted from ``X-Request-ID`` if well-formed, otherwise generated.

The id lives in a contextvar for the duration of the request, is attached to every log
record by ``RequestIdLogFilter`` and echoed in the ``X-Request-ID`` response header.
Implemented as pure ASGI middleware so it also covers streaming request bodies.
"""

import logging
import re
import uuid
from contextvars import ContextVar

from starlette.types import ASGIApp, Message, Receive, Scope, Send

HEADER = "x-request-id"
_VALID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def current_request_id() -> str | None:
    return _request_id.get()


def resolve_request_id(supplied: str | None) -> str:
    if supplied and _VALID.fullmatch(supplied):
        return supplied
    return uuid.uuid4().hex


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        supplied = None
        for name, value in scope.get("headers", []):
            if name == HEADER.encode():
                supplied = value.decode("latin-1")
                break
        request_id = resolve_request_id(supplied)
        token = _request_id.set(request_id)
        # Also kept in scope state: Starlette's ServerErrorMiddleware (unhandled 500s)
        # runs outside this middleware, after the contextvar has been reset.
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k != HEADER.encode()]
                headers.append((HEADER.encode(), request_id.encode()))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _request_id.reset(token)


class RequestIdLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = _request_id.get()
        return True
