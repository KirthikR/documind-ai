"""Chat endpoint: grounded answers with server-side citations. Thin: HTTP concerns only.

Non-streaming by design: citations are validated on the complete answer, and ungrounded
answers are withheld, before anything is returned.
"""

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from app.rag.service import ChatService
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.errors import ErrorResponse

router = APIRouter(tags=["chat"])

_ERRORS = {code: {"model": ErrorResponse} for code in (404, 409, 422, 500, 502, 503)}


@router.post("/chat", response_model=ChatResponse, responses=_ERRORS)
async def chat(body: ChatRequest, request: Request) -> ChatResponse:
    service: ChatService = request.app.state.chat_service
    return await run_in_threadpool(service.chat, body)
