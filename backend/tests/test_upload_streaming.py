"""True streaming upload tests, driving the real endpoint as a raw ASGI app.

Starlette's TestClient may buffer request bodies, which would hide buffering bugs, so
these tests call the application directly with a hand-written ``receive()`` that hands
out the body chunk by chunk from a lazy generator and records what was consumed.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import TEST_DIMS, make_doc_settings
from tests.fakes import FakeEmbedder

BOUNDARY = "----documindtestboundary"
CHUNK = 64 * 1024
MiB = 1024 * 1024


# --------------------------------------------------------------------------- harness


def part_head(
    name: str = "file", filename: str | None = "doc.txt", ctype: str | None = "text/plain"
) -> bytes:
    disp = f'form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
    head = f"--{BOUNDARY}\r\nContent-Disposition: {disp}\r\n"
    if ctype:
        head += f"Content-Type: {ctype}\r\n"
    return (head + "\r\n").encode()


TAIL = f"\r\n--{BOUNDARY}--\r\n".encode()


def text_payload(n_bytes: int) -> Iterator[bytes]:
    """Lazily generated plain text (sentences), CHUNK bytes at a time."""
    line = b"The quick brown fox jumps over the lazy dog near the river bank. "
    block = (line * (CHUNK // len(line) + 1))[:CHUNK]
    sent = 0
    while sent < n_bytes:
        piece = block[: min(CHUNK, n_bytes - sent)]
        sent += len(piece)
        yield piece


def multipart(payload: Iterator[bytes], **head_kwargs: object) -> Iterator[bytes]:
    yield part_head(**head_kwargs)  # type: ignore[arg-type]
    yield from payload
    yield TAIL


class Harness:
    """Raw ASGI client: lazy body, consumption accounting, temp-file observation."""

    def __init__(self, app: FastAPI, tmp_dir: Path) -> None:
        self.app = app
        self.tmp_dir = tmp_dir

    def run(
        self,
        body: Iterator[bytes],
        *,
        content_type: str | None = f"multipart/form-data; boundary={BOUNDARY}",
        content_length: int | None = None,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
        disconnect_after: int | None = None,
    ) -> dict:
        state: dict = {
            "receive_calls": 0,
            "bytes_consumed": 0,
            "exhausted": False,
            "tmp_sizes": [],  # temp-file size observed before each body message
            "status": None,
            "headers": {},
            "body": b"",
        }
        it = iter(body)

        async def receive() -> dict:
            state["receive_calls"] += 1
            state["tmp_sizes"].append(
                sum(p.stat().st_size for p in self.tmp_dir.glob("upload-*.part"))
            )
            if disconnect_after is not None and state["receive_calls"] > disconnect_after:
                return {"type": "http.disconnect"}
            try:
                chunk = next(it)
            except StopIteration:
                state["exhausted"] = True
                return {"type": "http.request", "body": b"", "more_body": False}
            state["bytes_consumed"] += len(chunk)
            return {"type": "http.request", "body": chunk, "more_body": True}

        async def send(message: dict) -> None:
            if message["type"] == "http.response.start":
                state["status"] = message["status"]
                state["headers"] = {k.decode(): v.decode() for k, v in message["headers"]}
            elif message["type"] == "http.response.body":
                state["body"] += message.get("body", b"")

        headers = []
        if content_type is not None:
            headers.append((b"content-type", content_type.encode()))
        if content_length is not None:
            headers.append((b"content-length", str(content_length).encode()))
        headers.extend(extra_headers or [])
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/documents",
            "raw_path": b"/api/documents",
            "query_string": b"",
            "root_path": "",
            "headers": headers,
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        asyncio.run(self.app(scope, receive, send))
        state["json"] = json.loads(state["body"]) if state["body"] else None
        return state


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_doc_settings(tmp_path / "data", max_upload_bytes=1 * MiB)


@pytest.fixture
def env(settings: Settings) -> Iterator[tuple[Harness, TestClient, Settings]]:
    app = create_app(settings, embedder=FakeEmbedder(TEST_DIMS))  # type: ignore[arg-type]
    with TestClient(app) as client:  # runs lifespan; requests below bypass TestClient
        yield Harness(app, settings.tmp_dir), client, settings


def no_trace(client: TestClient, settings: Settings) -> None:
    assert list(settings.tmp_dir.iterdir()) == [], "temporary upload file leaked"
    assert client.get("/api/documents").json()["documents"] == []


def code(result: dict) -> str:
    return result["json"]["error"]["code"]


# --------------------------------------------------------------------------- incremental read


def test_body_streamed_incrementally_to_disk(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    payload_size = 900 * 1024  # under the 1 MiB limit; ~15 body chunks
    result = harness.run(multipart(text_payload(payload_size)))
    assert result["status"] == 201, result["json"]
    assert result["json"]["size_bytes"] == payload_size

    sizes = result["tmp_sizes"]
    assert result["receive_calls"] > 10  # pulled message by message
    assert sizes == sorted(sizes)  # the temp file only grows while streaming
    growth = [b for a, b in zip(sizes, sizes[1:], strict=False) if b > a]
    assert len(growth) >= 10  # it grew repeatedly as payload bytes arrived...
    # ...and before the final payload chunk was even requested, most bytes were on disk.
    assert max(sizes) >= payload_size - 2 * CHUNK
    assert list(settings.tmp_dir.iterdir()) == []  # removed after ingestion


# --------------------------------------------------------------------------- early rejection


def _oversized() -> Iterator[bytes]:
    return multipart(text_payload(25 * MiB))


def _assert_rejected_early(result: dict, settings: Settings) -> None:
    assert result["status"] == 413
    assert code(result) == "file_too_large"
    raw_limit = settings.max_upload_bytes + 64 * 1024
    assert result["bytes_consumed"] <= raw_limit + 2 * CHUNK
    assert result["bytes_consumed"] < 25 * MiB
    assert result["exhausted"] is False  # the generator was never drained


def test_oversized_rejected_before_body_consumed(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    result = harness.run(_oversized())
    _assert_rejected_early(result, settings)
    no_trace(client, settings)


def test_misleading_content_length_does_not_bypass_limit(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    result = harness.run(_oversized(), content_length=1000)
    _assert_rejected_early(result, settings)
    no_trace(client, settings)


def test_honest_oversized_content_length_rejected_without_reading(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    result = harness.run(_oversized(), content_length=25 * MiB)
    assert result["status"] == 413
    assert result["bytes_consumed"] == 0
    assert result["receive_calls"] == 0
    no_trace(client, settings)


def test_large_junk_body_rejected_without_draining(env) -> None:  # noqa: ANN001
    # The parser rejects a body that does not open with the boundary on the first
    # chunk, so 25 MiB of junk is refused after one chunk (the raw-byte limit is a
    # second line of defence that valid multipart framing cannot reach first).
    harness, client, settings = env

    def body() -> Iterator[bytes]:
        for _ in range(400):
            yield b"x" * CHUNK

    result = harness.run(body())
    assert (result["status"], code(result)) == (400, "invalid_multipart")
    assert result["bytes_consumed"] <= 2 * CHUNK
    assert result["exhausted"] is False
    no_trace(client, settings)


# --------------------------------------------------------------------------- malformed bodies


def _two_files() -> Iterator[bytes]:
    yield part_head(filename="a.txt") + b"first" + b"\r\n"
    yield part_head(filename="b.txt") + b"second" + TAIL


def _file_and_field() -> Iterator[bytes]:
    yield part_head(filename="a.txt") + b"first" + b"\r\n"
    yield part_head(name="note", filename=None, ctype=None) + b"hello" + TAIL


@pytest.mark.parametrize(
    ("body", "kwargs", "status", "error"),
    [
        (
            lambda: iter([b'{"a": 1}']),
            {"content_type": "application/json"},
            400,
            "invalid_multipart",
        ),
        (lambda: iter([b"x"]), {"content_type": "multipart/form-data"}, 400, "invalid_multipart"),
        (lambda: iter([b"x"]), {"content_type": None}, 400, "invalid_multipart"),
        (lambda: iter([part_head() + b"no closing boundary"]), {}, 400, "invalid_multipart"),
        (
            lambda: iter([b"--" + BOUNDARY.encode() + b"\r\ngarbage\r\n\r\n"]),
            {},
            400,
            "invalid_multipart",
        ),
        (lambda: iter([b"\x00\x01 not multipart at all"]), {}, 400, "invalid_multipart"),
        (
            lambda: iter([f"--{BOUNDARY}\r\nX-Big: {'a' * 9000}\r\n\r\n".encode() + b"x" + TAIL]),
            {},
            400,
            "invalid_multipart",
        ),
        (_two_files, {}, 400, "invalid_multipart"),
        (_file_and_field, {}, 400, "invalid_multipart"),
        (lambda: multipart(iter([b"hi"]), name="upload"), {}, 400, "invalid_multipart"),
        (lambda: multipart(iter([b"hi"]), filename=None), {}, 400, "invalid_multipart"),
        (lambda: iter([]), {}, 400, "missing_file"),
        (lambda: iter([f"--{BOUNDARY}--\r\n".encode()]), {}, 400, "missing_file"),
        (
            lambda: iter([b"x"]),
            {"extra_headers": [(b"content-length", b"not-a-number")]},
            400,
            "invalid_multipart",
        ),
    ],
    ids=[
        "json",
        "no-boundary",
        "no-content-type",
        "truncated",
        "garbage-headers",
        "binary-junk",
        "oversized-header",
        "two-files",
        "file-plus-field",
        "wrong-field-name",
        "missing-filename",
        "empty-body",
        "no-parts",
        "bad-content-length",
    ],
)
def test_malformed_requests_rejected(env, body, kwargs, status: int, error: str) -> None:  # noqa: ANN001
    harness, client, settings = env
    result = harness.run(body(), **kwargs)
    assert (result["status"], code(result)) == (status, error), result["json"]
    no_trace(client, settings)


# --------------------------------------------------------------------------- disconnect & cleanup


def test_client_disconnect_mid_stream(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    result = harness.run(multipart(text_payload(900 * 1024)), disconnect_after=5)
    assert max(result["tmp_sizes"]) > 0  # a temp file had been written...
    no_trace(client, settings)  # ...and was removed; no registry row was created


def test_temp_removed_after_validation_failure(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    result = harness.run(multipart(iter([b"%PDF-1.4 pretending"]), filename="x.txt"))
    assert (result["status"], code(result)) == (422, "invalid_file")
    no_trace(client, settings)


def test_temp_removed_after_duplicate(env) -> None:  # noqa: ANN001
    harness, client, settings = env
    first = harness.run(multipart(iter([b"same content"])))
    second = harness.run(multipart(iter([b"same content"])))
    assert (first["status"], second["status"]) == (201, 200)
    assert list(settings.tmp_dir.iterdir()) == []
