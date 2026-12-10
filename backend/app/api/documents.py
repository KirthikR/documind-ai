"""Document endpoints. Thin: HTTP concerns only; logic lives in DocumentService."""

import logging
import re

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from app.config import Settings
from app.errors import DocumentNotFound
from app.ingestion.upload import streamed_upload
from app.schemas.documents import Document, DocumentList, UploadResponse
from app.schemas.errors import ErrorResponse
from app.services.document_service import DocumentService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

_ID = re.compile(r"^[0-9a-f]{64}$")

_ERRORS = {code: {"model": ErrorResponse} for code in (400, 404, 409, 413, 415, 422, 500, 502, 503)}

# The body is parsed by our streaming parser, so FastAPI cannot infer the schema.
_UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "One PDF or TXT file (max MAX_UPLOAD_BYTES)",
                        }
                    },
                }
            }
        },
    }
}


def _service(request: Request) -> DocumentService:
    return request.app.state.document_service


def _checked_id(document_id: str) -> str:
    if not _ID.fullmatch(document_id):
        raise DocumentNotFound()
    return document_id


@router.post(
    "",
    response_model=UploadResponse,
    status_code=201,
    responses={200: {"model": UploadResponse, "description": "Duplicate upload"}, **_ERRORS},
    openapi_extra=_UPLOAD_OPENAPI,
)
async def upload_document(request: Request) -> Response:
    settings: Settings = request.app.state.settings
    service = _service(request)
    try:
        async with streamed_upload(
            request, tmp_dir=settings.tmp_dir, max_file_bytes=settings.max_upload_bytes
        ) as received:
            result = await run_in_threadpool(service.ingest, received)
    except ClientDisconnect:
        logger.info("client disconnected during upload")
        return Response(status_code=400)
    body = UploadResponse(
        **Document.from_record(result.document).model_dump(), duplicate=result.duplicate
    )
    return JSONResponse(status_code=200 if result.duplicate else 201, content=body.model_dump())


@router.get("", response_model=DocumentList)
def list_documents(request: Request) -> DocumentList:
    return DocumentList(
        documents=[Document.from_record(r) for r in _service(request).list_documents()]
    )


@router.get("/{document_id}", response_model=Document, responses=_ERRORS)
def get_document(document_id: str, request: Request) -> Document:
    return Document.from_record(_service(request).get_document(_checked_id(document_id)))


@router.delete("/{document_id}", status_code=204, responses=_ERRORS)
def delete_document(document_id: str, request: Request) -> Response:
    _service(request).delete(_checked_id(document_id))
    return Response(status_code=204)
