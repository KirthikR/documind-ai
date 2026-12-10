"""Liveness and readiness.

- ``/live``: the process is up and serving. No dependency checks, no provider call.
- ``/ready``: runtime dependencies are usable right now. Returns 503 if any check fails.
  It does not call the embedding provider (cost, rate limits, third-party coupling); it
  only reports whether the selected embedding provider's credentials are configured
  (``provider_configured``). It says nothing about chat, which is not implemented yet.
  Config validity is guaranteed by startup: an invalid config means the process never
  starts, so ``config`` is "ok" whenever this can answer.
"""

import logging
import tempfile

from fastapi import APIRouter, Request, Response

from app.config import Settings
from app.schemas.health import CheckStatus, LivenessResponse, ReadinessChecks, ReadinessResponse
from app.stores.registry import SQLiteRegistry
from app.stores.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", response_model=LivenessResponse)
def live() -> LivenessResponse:
    return LivenessResponse()


def _run(name: str, fn) -> CheckStatus:  # noqa: ANN001
    try:
        fn()
        return "ok"
    except Exception as exc:  # report, never crash the probe
        logger.warning("readiness check failed", extra={"check": name, "error": repr(exc)})
        return "error"


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
def ready(request: Request, response: Response) -> ReadinessResponse:
    settings: Settings = request.app.state.settings
    registry: SQLiteRegistry = request.app.state.registry
    vector_store: ChromaVectorStore = request.app.state.vector_store

    def tmp_writable() -> None:
        with tempfile.NamedTemporaryFile(dir=settings.tmp_dir):
            pass

    checks = ReadinessChecks(
        config="ok",
        sqlite=_run("sqlite", registry.check_writable),
        chroma=_run("chroma", vector_store.check),
        tmp_dir=_run("tmp_dir", tmp_writable),
    )
    all_ok = all(v == "ok" for v in checks.model_dump().values())
    if not all_ok:
        response.status_code = 503
    try:
        pending: int | None = registry.pending_cleanup_count()
    except Exception:
        pending = None
    if pending:
        logger.warning("vector cleanup pending", extra={"pending_vector_cleanup": pending})
    return ReadinessResponse(
        status="ready" if all_ok else "not_ready",
        checks=checks,
        provider_configured=settings.provider_configured,
        pending_vector_cleanup=pending,
    )
