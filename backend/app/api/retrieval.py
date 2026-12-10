"""Retrieval endpoint: evidence only (no answer generation). Thin: HTTP concerns only."""

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from app.retrieval.service import RetrievalService
from app.schemas.errors import ErrorResponse
from app.schemas.retrieval import RetrievalRequest, RetrievalResult

router = APIRouter(prefix="/retrieval", tags=["retrieval"])

_ERRORS = {code: {"model": ErrorResponse} for code in (404, 409, 422, 500, 502, 503)}


@router.post("/search", response_model=RetrievalResult, responses=_ERRORS)
async def search(body: RetrievalRequest, request: Request) -> RetrievalResult:
    service: RetrievalService = request.app.state.retrieval_service
    # Public depth is top_k (<= 20, enforced by the schema); never the internal max depth.
    return await run_in_threadpool(
        service.retrieve,
        body.question,
        document_ids=body.document_ids,
        depth=body.top_k,
    )
