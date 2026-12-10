"""Page-bounded, token-window chunking.

Each page is chunked independently, so a chunk can never span two pages. Windows are
``chunk_size`` tokens long and advance by ``chunk_size - overlap`` tokens. Window edges
are moved to nearby whitespace so chunks do not start or end mid-word.

Every chunk's text is exactly ``page_text[char_start:char_end]`` (offsets into the
normalised page text), which makes citations reproducible in Phase 2B.
The 800/120 defaults are starting values to be evaluated, not proven optima.
"""

from dataclasses import dataclass

from app.ingestion.extract import PageText
from app.ingestion.tokenizer import Tokenizer

# How far (in characters) a window edge may move to reach whitespace.
_SNAP_CHARS = 40


@dataclass(frozen=True)
class Chunk:
    chunk_index: int  # 0-based, unique within the document
    page: int | None
    text: str
    char_start: int
    char_end: int
    token_count: int


def _snap_start(text: str, start: int, limit: int) -> int:
    if start == 0 or text[start - 1].isspace() or text[start].isspace():
        return start
    for i in range(start, min(start + _SNAP_CHARS, limit)):
        if text[i].isspace():
            return i
    return start


def _snap_end(text: str, end: int, floor: int) -> int:
    if end >= len(text) or text[end].isspace() or text[end - 1].isspace():
        return end
    for i in range(end, max(end - _SNAP_CHARS, floor), -1):
        if text[i - 1].isspace():
            return i
    return end


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def chunk_page(
    page: PageText, tokenizer: Tokenizer, *, chunk_size: int, overlap: int
) -> list[tuple[int, int]]:
    """Return (char_start, char_end) spans for one page."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    text = page.text
    tokens = tokenizer.encode(text)
    if not tokens:
        return []
    _, offsets = tokenizer.decode_with_offsets(tokens)
    n = len(tokens)
    stride = chunk_size - overlap
    spans: list[tuple[int, int]] = []
    i = 0
    while True:
        j = min(i + chunk_size, n)
        start = offsets[i]
        end = offsets[j] if j < n else len(text)
        if i > 0:
            start = _snap_start(text, start, end)
        if j < n:
            end = _snap_end(text, end, start + 1)
        start, end = _trim(text, start, end)
        if end > start and (not spans or end > spans[-1][1]):
            spans.append((start, end))
        if j >= n:
            break
        i += stride
    return spans


def chunk_pages(
    pages: list[PageText], tokenizer: Tokenizer, *, chunk_size: int, overlap: int
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for start, end in chunk_page(page, tokenizer, chunk_size=chunk_size, overlap=overlap):
            text = page.text[start:end]
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    page=page.page,
                    text=text,
                    char_start=start,
                    char_end=end,
                    token_count=len(tokenizer.encode(text)),
                )
            )
    return chunks
