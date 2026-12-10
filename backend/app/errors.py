"""Map all errors to the single contract shape ``{"error": {"code", "message"[, "document_id"]}}``.

Domain code raises ``DomainError`` subclasses with a stable ``code``. Messages are fixed,
user-safe strings; internal exception detail is logged server-side only.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.schemas.errors import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)

_STATUS_CODES = {404: "not_found", 405: "method_not_allowed"}


class DomainError(Exception):
    status_code: int = 400
    code: str = "bad_request"
    message: str = "Bad request"
    headers: dict[str, str] | None = None

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        document_id: str | None = None,
    ) -> None:
        self.message = message or self.message
        self.code = code or self.code
        self.document_id = document_id
        super().__init__(self.message)


class InvalidMultipart(DomainError):
    status_code, code, message = 400, "invalid_multipart", "Malformed multipart request"


class MissingFile(DomainError):
    status_code, code, message = 400, "missing_file", "No file part named 'file' was provided"


class DocumentNotFound(DomainError):
    status_code, code, message = 404, "not_found", "Document not found"


class IngestionInProgress(DomainError):
    status_code, code, message = 409, "ingestion_in_progress", "Document is being processed"


class FileTooLarge(DomainError):
    status_code, code, message = 413, "file_too_large", "File exceeds the maximum upload size"


class UnsupportedFileType(DomainError):
    status_code, code = 415, "unsupported_file_type"
    message = "Only PDF and TXT files are supported"


class InvalidDocument(DomainError):
    """Deterministic content problem (invalid_file, encrypted_pdf, too_many_pages, ...)."""

    status_code, code, message = 422, "invalid_file", "The file could not be read"


class InvalidQuery(DomainError):
    status_code, code, message = 422, "invalid_query", "The question is not valid"


class DocumentNotReady(DomainError):
    status_code, code, message = 409, "document_not_ready", "Document is not ready for retrieval"


class InvalidHistory(DomainError):
    status_code, code, message = 422, "invalid_history", "The conversation history is not valid"


class ChatError(DomainError):
    status_code, code, message = 502, "chat_failed", "The chat request failed"


class EmbeddingError(DomainError):
    status_code, code, message = 502, "embedding_failed", "Embedding request failed"


class VectorStoreUnavailable(DomainError):
    status_code, code = 503, "vector_store_unavailable"
    message = "The vector store is unavailable; retry later"
    headers = {"Retry-After": "5"}


def error_response(
    status: int,
    code: str,
    message: str,
    document_id: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, document_id=document_id))
    return JSONResponse(
        status_code=status, content=body.model_dump(exclude_none=True), headers=headers
    )


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def _domain(_: Request, exc: DomainError) -> JSONResponse:
        return error_response(exc.status_code, exc.code, exc.message, exc.document_id, exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _STATUS_CODES.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(422, "validation_error", "Request validation failed")

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Runs in ServerErrorMiddleware, outside RequestIdMiddleware: read the id from state.
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "unhandled error", extra={"path": request.url.path, "request_id": request_id}
        )
        headers = {"X-Request-ID": request_id} if request_id else None
        return error_response(500, "internal_error", "Internal server error", headers=headers)
