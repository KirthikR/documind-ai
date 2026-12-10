"""File-type validation: extension, declared MIME type and file signature must all agree.

The signature is authoritative; extension and MIME type are cheap early filters.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from app.errors import InvalidDocument, InvalidMultipart, UnsupportedFileType
from app.ingestion.extract import PDF, TXT

ALLOWED = {".pdf": PDF, ".txt": TXT}
MAX_FILENAME_CHARS = 255
SIGNATURE_WINDOW = 1024
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ValidatedFile:
    filename: str
    content_type: str


def sanitise_filename(raw: str) -> str:
    """Display name only (never used as a path): basename, no control characters."""
    name = re.split(r"[\\/]", raw)[-1]
    name = _CONTROL.sub("", name).strip()
    if len(name) > MAX_FILENAME_CHARS:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: MAX_FILENAME_CHARS - len(ext) - 1] + dot + ext) if dot else name[:255]
    if not name or name in {".", ".."}:
        raise InvalidMultipart("The file part must include a valid filename")
    return name


def validate_file(
    path: Path, *, raw_filename: str, declared_type: str | None, size: int
) -> ValidatedFile:
    filename = sanitise_filename(raw_filename)
    ext = Path(filename).suffix.lower()
    expected_type = ALLOWED.get(ext)
    if expected_type is None:
        raise UnsupportedFileType()
    if declared_type != expected_type:
        raise UnsupportedFileType(
            f"Declared content type does not match a {ext} file (expected {expected_type})"
        )
    if size == 0:
        raise InvalidDocument(code="invalid_file", message="The file is empty")

    with path.open("rb") as fh:
        head = fh.read(SIGNATURE_WINDOW)
    is_pdf = b"%PDF-" in head
    if expected_type == PDF and not is_pdf:
        raise InvalidDocument(code="invalid_file", message="The file is not a valid PDF")
    if expected_type == TXT and (is_pdf or b"\x00" in head):
        raise InvalidDocument(code="invalid_file", message="The file is not a plain-text file")
    return ValidatedFile(filename=filename, content_type=expected_type)
