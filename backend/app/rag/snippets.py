"""Evidence snippet selection (pure functions).

A citation's snippet is always an exact, contiguous substring of the cited chunk's stored
text: ``chunk.text[offset : offset + len(snippet)]``. Selection only chooses WHERE in the
chunk the window starts, so provenance is unchanged: document, chunk, offsets and text
still come from the server's retrieved chunk, never from model output.

Scoring is lexical and deterministic. Terms come from the question and from the answer
sentences that cite this marker (markers removed). Each window of consecutive sentences
that fits within ``limit`` characters is scored by the number of distinct terms it contains;
ties go to the earliest window. With no overlap at all, the chunk start is used (the
previous behaviour).

Lexical overlap is a heuristic for display. It does not prove the passage supports the
claim.
"""

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s)")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_MARKER = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "not",
        "of",
        "on",
        "or",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "our",
        "we",
        "about",
        "also",
        "any",
        "each",
        "per",
        "only",
        "more",
        "most",
        "other",
        "some",
        "should",
        "could",
    ]
)


@dataclass(frozen=True)
class Snippet:
    text: str
    offset: int  # start of ``text`` within the chunk text


def terms(text: str) -> set[str]:
    words = (w.casefold() for w in _WORD.findall(text))
    return {w for w in words if w not in _STOPWORDS and (len(w) >= 3 or w.isdigit())}


def citing_sentences(answer: str, marker: int) -> list[str]:
    """Sentences or lines of the answer that cite ``marker``, with all markers removed."""
    out: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", answer):
        for m in _MARKER.finditer(part):
            numbers = {int(n) for n in re.findall(r"\d+", m.group(0))}
            if marker in numbers:
                out.append(_MARKER.sub(" ", part))
                break
    return out


def _spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence; whitespace between sentences belongs to neither."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_END.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def select_snippet(chunk_text: str, query_terms: set[str], limit: int) -> Snippet:
    if limit <= 0 or not chunk_text:
        return Snippet("", 0)
    default = Snippet(chunk_text[:limit], 0)
    if not query_terms or len(chunk_text) <= limit:
        return default
    spans = _spans(chunk_text)
    best: tuple[int, int] | None = None  # (score, start)
    for i, (start, _) in enumerate(spans):
        end = spans[i][1]
        j = i
        while j + 1 < len(spans) and spans[j + 1][1] - start <= limit:
            j += 1
            end = spans[j][1]
        window = chunk_text[start : min(end, start + limit)]
        score = len(terms(window) & query_terms)
        if score and (best is None or score > best[0]):
            best = (score, start)
    if best is None:
        return default
    start = best[1]
    return Snippet(chunk_text[start : start + limit], start)


def snippet_for_citation(
    chunk_text: str, question: str, answer: str | None, marker: int, limit: int
) -> Snippet:
    query = terms(question)
    if answer:
        for sentence in citing_sentences(answer, marker):
            query |= terms(sentence)
    return select_snippet(chunk_text, query, limit)
