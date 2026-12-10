from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str
    # Present only when the error concerns an existing document the client may retry.
    document_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
