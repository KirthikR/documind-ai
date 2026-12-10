from typing import Literal

from pydantic import BaseModel

CheckStatus = Literal["ok", "error"]


class LivenessResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessChecks(BaseModel):
    config: CheckStatus
    sqlite: CheckStatus
    chroma: CheckStatus
    tmp_dir: CheckStatus


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks
    # Credentials for the selected EMBEDDING provider are configured. Readiness never calls
    # the provider, and says nothing about chat (not implemented until Phase 2C).
    provider_configured: bool
    # Documents whose leftover vectors still await cleanup. Informational: leftover
    # vectors never affect retrieval (only `ready` documents are retrievable), so this
    # does not change the 200/503 status. None if the registry could not be read.
    pending_vector_cleanup: int | None
