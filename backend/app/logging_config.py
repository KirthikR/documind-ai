"""Structured (JSON-lines) logging on the standard library.

Each record is one JSON object: timestamp, level, logger, message, plus any
``extra={...}`` fields. Never pass secrets or document content as log fields.
"""

import json
import logging
from datetime import UTC, datetime
from typing import Any

from app.request_context import RequestIdLogFilter

_RESERVED = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime", "color_message"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdLogFilter())
    handler._documind = True  # type: ignore[attr-defined]
    root = logging.getLogger()
    # Replace only our own previous handler; keep handlers installed by others
    # (e.g. pytest's log capture), so repeated app creation never duplicates output.
    root.handlers = [h for h in root.handlers if not getattr(h, "_documind", False)]
    root.addHandler(handler)
    root.setLevel(level)
    # uvicorn installs its own handlers; route them through ours for one format.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    # Third-party clients can log request/response bodies at DEBUG/INFO; keep them quiet
    # so document text and credentials never reach the logs.
    for name in ("openai", "httpx", "httpcore", "chromadb", "pymupdf"):
        logging.getLogger(name).setLevel(logging.WARNING)
