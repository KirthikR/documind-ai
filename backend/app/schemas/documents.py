from typing import Literal

from pydantic import BaseModel

from app.stores.registry import DocumentRecord

DocumentStatusLiteral = Literal["processing", "ready", "failed", "deleting"]


class Document(BaseModel):
    id: str
    filename: str
    content_type: Literal["application/pdf", "text/plain"]
    size_bytes: int
    page_count: int | None
    chunk_count: int | None
    status: DocumentStatusLiteral
    error_code: str | None
    error_message: str | None
    embedding_model: str
    created_at: str
    updated_at: str

    @classmethod
    def from_record(cls, rec: DocumentRecord) -> "Document":
        return cls(
            id=rec.id,
            filename=rec.filename,
            content_type=rec.content_type,  # type: ignore[arg-type]
            size_bytes=rec.size_bytes,
            page_count=rec.page_count,
            chunk_count=rec.chunk_count,
            status=rec.status.value,
            error_code=rec.error_code,
            error_message=rec.error_message,
            embedding_model=rec.embedding_model,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )


class UploadResponse(Document):
    duplicate: bool


class DocumentList(BaseModel):
    documents: list[Document]
