"""Query normalisation and validation (pure functions).

Deliberately NOT the document normaliser (``app.ingestion.normalise.normalise_text``):

* kept:      NFC; ligature expansion (U+FB00-FB04, matches indexed document text)
* replaced:  every whitespace run (incl. newlines, NBSP, all Unicode Zs) -> one space
* narrowed:  invisible-character removal keeps ZWJ/ZWNJ (meaningful in Persian, Indic
             scripts and emoji sequences); removes soft hyphen, ZWSP, word joiner, BOM
* extended:  bidirectional controls (U+202A-202E, U+2066-2069) are removed
* not done:  line-break de-hyphenation (a PDF artifact), NFKC, case folding,
             punctuation removal
Lone surrogates are rejected rather than repaired: they cannot be encoded as UTF-8.
"""

import re
import unicodedata

from app.errors import InvalidQuery
from app.ingestion.tokenizer import Tokenizer

_LIGATURES = str.maketrans(
    {chr(0xFB00 + i): s for i, s in enumerate(["ff", "fi", "fl", "ffi", "ffl"])}
)
_REMOVE = frozenset(
    map(chr, (0x00AD, 0x200B, 0x2060, 0xFEFF))  # soft hyphen, ZWSP, word joiner, BOM
) | frozenset(map(chr, [*range(0x202A, 0x202F), *range(0x2066, 0x206A)]))  # bidi
_SURROGATE = re.compile("[\ud800-\udfff]")


def _is_space(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    return unicodedata.category(ch) == "Cc"


def normalise_query(text: str) -> str:
    if _SURROGATE.search(text):
        raise InvalidQuery("The question contains invalid Unicode (unpaired surrogate)")
    text = unicodedata.normalize("NFC", text).translate(_LIGATURES)
    out: list[str] = []
    pending_space = False
    for ch in text:
        if ch in _REMOVE:
            continue
        if _is_space(ch) or _is_control(ch):
            # Whitespace collapses to one space; other controls vanish without
            # joining words (a control between words still separates them only if
            # whitespace was present).
            if _is_space(ch):
                pending_space = True
            continue
        if pending_space and out:
            out.append(" ")
        pending_space = False
        out.append(ch)
    return "".join(out)


def validate_query(text: str, *, max_chars: int, max_tokens: int, tokenizer: Tokenizer) -> str:
    """Normalise and validate; returns the normalised question or raises InvalidQuery."""
    question = normalise_query(text)
    if not any(unicodedata.category(ch)[0] in "LN" for ch in question):
        raise InvalidQuery("The question must contain at least one letter or digit")
    if len(question) > max_chars:
        raise InvalidQuery(f"The question exceeds {max_chars} characters")
    if len(tokenizer.encode(question)) > max_tokens:
        raise InvalidQuery(f"The question exceeds {max_tokens} tokens")
    return question
