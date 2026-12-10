"""Streaming multipart upload straight from the ASGI request stream to a temp file.

``request.form()`` / ``UploadFile`` are deliberately not used: Starlette would parse
(and spool) the whole multipart body before our code could enforce the size limit.
Here every body chunk is pulled with ``request.stream()`` and fed to python-multipart's
low-level ``MultipartParser``; limits are enforced as bytes arrive and reading stops
immediately when one is exceeded.

Two limits apply:
* file payload bytes  <= ``max_file_bytes``                      (413 file_too_large)
* raw body bytes      <= ``max_file_bytes + MULTIPART_OVERHEAD``  (413 file_too_large)
The raw limit catches huge preambles/epilogues and floods of small parts, and is checked
independently of any (possibly misleading) ``Content-Length`` header.

python-multipart's ``finalize()`` does not validate the end state in 0.0.x, so the
closing boundary is tracked via ``on_end``; a body without it is rejected as truncated.
"""

import hashlib
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import Request

from app.errors import FileTooLarge, InvalidMultipart, MissingFile

MULTIPART_OVERHEAD = 64 * 1024
MAX_HEADER_SIZE = 8 * 1024  # per part-header line
MAX_TOTAL_HEADER_BYTES = 16 * 1024  # all part headers together
MAX_PART_HEADERS = 8
FILE_FIELD = "file"


@dataclass(frozen=True)
class ReceivedFile:
    path: Path
    filename: str  # raw filename from Content-Disposition (sanitised later)
    declared_type: str | None  # part Content-Type, lower-cased, params stripped
    size: int
    sha256: str


class _State:
    def __init__(self, tmp_dir: Path, max_file_bytes: int) -> None:
        self.tmp_dir = tmp_dir
        self.max_file_bytes = max_file_bytes
        self.parts = 0
        self.ended = False
        self.part_ended = False
        self.header_bytes = 0
        self._field = bytearray()
        self._value = bytearray()
        self.headers: dict[str, bytes] = {}
        self.filename: str | None = None
        self.declared_type: str | None = None
        self.size = 0
        self.hasher = hashlib.sha256()
        self.path: Path | None = None
        self.fh: BinaryIO | None = None

    # -- callbacks -----------------------------------------------------------------
    def on_part_begin(self) -> None:
        self.parts += 1
        if self.parts > 1:
            raise InvalidMultipart("Exactly one file part named 'file' is allowed")
        self.headers.clear()

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._add_header_bytes(end - start)
        self._field += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._add_header_bytes(end - start)
        self._value += data[start:end]

    def on_header_end(self) -> None:
        self.headers[bytes(self._field).decode("latin-1").strip().lower()] = bytes(self._value)
        self._field.clear()
        self._value.clear()

    def on_headers_finished(self) -> None:
        disposition = self.headers.get("content-disposition")
        if disposition is None:
            raise InvalidMultipart("Part is missing Content-Disposition")
        kind, params = parse_options_header(disposition)
        if kind != b"form-data" or params.get(b"name") != FILE_FIELD.encode():
            raise InvalidMultipart("Exactly one file part named 'file' is allowed")
        raw_name = params.get(b"filename")
        if not raw_name:
            raise InvalidMultipart("The file part must include a filename")
        self.filename = raw_name.decode("utf-8", errors="replace")
        ctype = self.headers.get("content-type")
        if ctype is not None:
            mime, _ = parse_options_header(ctype)
            self.declared_type = mime.decode("latin-1").lower() or None
        self.path = self.tmp_dir / f"upload-{uuid.uuid4().hex}.part"
        self.fh = self.path.open("xb")

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self.fh is None:  # data before headers finished: malformed
            raise InvalidMultipart()
        n = end - start
        self.size += n
        if self.size > self.max_file_bytes:
            raise FileTooLarge()
        chunk = data[start:end]
        self.hasher.update(chunk)
        self.fh.write(chunk)

    def on_part_end(self) -> None:
        self.part_ended = True
        if self.fh is not None:
            self.fh.flush()

    def on_end(self) -> None:
        self.ended = True

    # -- helpers -------------------------------------------------------------------
    def _add_header_bytes(self, n: int) -> None:
        self.header_bytes += n
        if self.header_bytes > MAX_TOTAL_HEADER_BYTES:
            raise InvalidMultipart("Multipart headers are too large")

    def close(self) -> None:
        if self.fh is not None and not self.fh.closed:
            self.fh.close()

    def discard(self) -> None:
        self.close()
        if self.path is not None:
            self.path.unlink(missing_ok=True)


def _boundary(request: Request) -> bytes:
    content_type = request.headers.get("content-type")
    if not content_type:
        raise InvalidMultipart("Expected multipart/form-data")
    mime, params = parse_options_header(content_type)
    if mime != b"multipart/form-data":
        raise InvalidMultipart("Expected multipart/form-data")
    boundary = params.get(b"boundary")
    if not boundary or len(boundary) > 200:
        raise InvalidMultipart("Missing or invalid multipart boundary")
    return boundary


def _check_content_length(request: Request, raw_limit: int) -> None:
    header = request.headers.get("content-length")
    if header is None:
        return
    try:
        length = int(header)
    except ValueError as exc:
        raise InvalidMultipart("Invalid Content-Length") from exc
    if length > raw_limit:
        raise FileTooLarge()


@asynccontextmanager
async def streamed_upload(
    request: Request, *, tmp_dir: Path, max_file_bytes: int
) -> AsyncIterator[ReceivedFile]:
    """Yield the received file; the temp file is removed on exit, on every path."""
    raw_limit = max_file_bytes + MULTIPART_OVERHEAD
    boundary = _boundary(request)
    _check_content_length(request, raw_limit)  # honest oversize: reject before reading

    state = _State(tmp_dir, max_file_bytes)
    try:
        parser = MultipartParser(
            boundary,
            callbacks={
                "on_part_begin": state.on_part_begin,
                "on_part_data": state.on_part_data,
                "on_part_end": state.on_part_end,
                "on_header_field": state.on_header_field,
                "on_header_value": state.on_header_value,
                "on_header_end": state.on_header_end,
                "on_headers_finished": state.on_headers_finished,
                "on_end": state.on_end,
            },
            max_header_count=MAX_PART_HEADERS,
            max_header_size=MAX_HEADER_SIZE,
        )
        raw_total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            raw_total += len(chunk)
            if raw_total > raw_limit:
                raise FileTooLarge()
            try:
                parser.write(chunk)
            except MultipartParseError as exc:
                raise InvalidMultipart() from exc
            if state.ended:
                break  # ignore any epilogue; we have everything we need
        parser.finalize()
        if raw_total == 0 or state.parts == 0:
            raise MissingFile()
        if not (state.ended and state.part_ended) or state.path is None:
            raise InvalidMultipart("Multipart body is incomplete")
        state.close()
        yield ReceivedFile(
            path=state.path,
            filename=state.filename or "",
            declared_type=state.declared_type,
            size=state.size,
            sha256=state.hasher.hexdigest(),
        )
    finally:
        state.discard()
