"""Text extraction: PDF page by page (PyMuPDF), TXT as UTF-8.

Returns normalised, non-empty page texts. Any deterministic content problem raises
``InvalidDocument`` with a specific code; nothing here touches the registry or network.
"""

from dataclasses import dataclass
from pathlib import Path

from app.errors import InvalidDocument
from app.ingestion.normalise import normalise_text
from app.ingestion.pdf_backend import pymupdf

PDF = "application/pdf"
TXT = "text/plain"


@dataclass(frozen=True)
class PageText:
    page: int | None  # 1-based PDF page number; None for TXT
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    pages: list[PageText]
    page_count: int | None  # total PDF pages (including empty ones); None for TXT


def extract_pdf(path: Path, *, max_pages: int) -> ExtractedDocument:
    try:
        doc = pymupdf.open(path, filetype="pdf")
    except Exception as exc:
        raise InvalidDocument(code="invalid_file", message="The PDF could not be opened") from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise InvalidDocument(code="encrypted_pdf", message="Encrypted PDFs are not supported")
        if doc.page_count > max_pages:
            raise InvalidDocument(
                code="too_many_pages",
                message=f"The PDF has more than {max_pages} pages",
            )
        pages: list[PageText] = []
        try:
            for index in range(doc.page_count):
                text = normalise_text(doc.load_page(index).get_text("text", sort=True))
                if text:
                    pages.append(PageText(page=index + 1, text=text))
        except InvalidDocument:
            raise
        except Exception as exc:
            raise InvalidDocument(code="invalid_file", message="The PDF could not be read") from exc
        if not pages:
            raise InvalidDocument(
                code="no_extractable_text",
                message="No extractable text found (scanned or image-only PDFs are not supported)",
            )
        return ExtractedDocument(pages=pages, page_count=doc.page_count)
    finally:
        doc.close()


def extract_txt(path: Path) -> ExtractedDocument:
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise InvalidDocument(code="invalid_file", message="Text files must not contain NUL bytes")
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidDocument(code="invalid_file", message="Text files must be UTF-8") from exc
    text = normalise_text(decoded)
    if not text:
        raise InvalidDocument(code="no_extractable_text", message="The text file is empty")
    return ExtractedDocument(pages=[PageText(page=None, text=text)], page_count=None)


def extract(path: Path, content_type: str, *, max_pdf_pages: int) -> ExtractedDocument:
    if content_type == PDF:
        return extract_pdf(path, max_pages=max_pdf_pages)
    if content_type == TXT:
        return extract_txt(path)
    raise ValueError(f"unsupported content type {content_type!r}")
