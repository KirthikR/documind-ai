"""Query-specific normalisation and validation (pure; no network)."""

import pytest

from app.errors import InvalidQuery
from app.ingestion.tokenizer import get_tokenizer
from app.retrieval.query import normalise_query, validate_query

NBSP, ZWSP, ZWJ, ZWNJ, SHY, BOM, WJ = map(chr, (0xA0, 0x200B, 0x200D, 0x200C, 0xAD, 0xFEFF, 0x2060))
RLO, LRI, PDI = chr(0x202E), chr(0x2066), chr(0x2069)
IDEO_SPACE = chr(0x3000)
SUP2, SUB2 = chr(0xB2), chr(0x2082)
FFI = chr(0xFB03)
E_ACUTE_DECOMPOSED = "e" + chr(0x301)
E_ACUTE = chr(0xE9)
PERSIAN = "".join(map(chr, (0x0645, 0x06CC, 0x200C, 0x062E, 0x0648, 0x0627, 0x0647, 0x0645)))
FAMILY_EMOJI = chr(0x1F468) + ZWJ + chr(0x1F469) + ZWJ + chr(0x1F467)
TOK = get_tokenizer()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (f"  What\tis\nthe{NBSP}limit?  ", "What is the limit?"),
        (f"a{IDEO_SPACE}b\r\n\r\nc", "a b c"),
        (f"x{SUP2} + H{SUB2}O?", f"x{SUP2} + H{SUB2}O?"),  # no NFKC
        ("C++ vs C#? Is 3.5% > 2%?", "C++ vs C#? Is 3.5% > 2%?"),  # punctuation kept
        ("Is the US office open?", "Is the US office open?"),  # case kept
        (f"co{SHY}operate zero{ZWSP}width{WJ} {BOM}bom", "cooperate zerowidth bom"),
        (f"safe {RLO}txet{LRI}x{PDI} end", "safe txetx end"),  # bidi controls removed
        ("bell\x07char\x00here", "bellcharhere"),  # C0 controls removed
        ("well-\nknown", "well- known"),  # NO line-break de-hyphenation
        (f"e{FFI}cient", "efficient"),  # ligature expanded
        (E_ACUTE_DECOMPOSED + "t" + E_ACUTE_DECOMPOSED, E_ACUTE + "t" + E_ACUTE),  # NFC
    ],
)
def test_normalise_query(raw: str, expected: str) -> None:
    assert normalise_query(raw) == expected


def test_zwj_and_zwnj_preserved() -> None:
    assert normalise_query(f"word {PERSIAN}?") == f"word {PERSIAN}?"
    assert ZWNJ in normalise_query(PERSIAN)
    assert normalise_query(f"family {FAMILY_EMOJI}") == f"family {FAMILY_EMOJI}"


@pytest.mark.parametrize(
    "raw", ["  What\tis\nthe limit?", f"x{SUP2}", PERSIAN, f"e{FFI}cient  test"]
)
def test_idempotent(raw: str) -> None:
    once = normalise_query(raw)
    assert normalise_query(once) == once


def validate(raw: str, **kw: int) -> str:
    return validate_query(
        raw,
        max_chars=kw.get("max_chars", 2000),
        max_tokens=kw.get("max_tokens", 512),
        tokenizer=TOK,
    )


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   \n\t ",
        "?!...",
        FAMILY_EMOJI,  # no letter or digit
        "valid " + chr(0xD800) + " text",  # lone surrogate
    ],
)
def test_rejected(raw: str) -> None:
    with pytest.raises(InvalidQuery):
        validate(raw)


def test_length_limits() -> None:
    assert validate("a" * 2000) == "a" * 2000
    with pytest.raises(InvalidQuery, match="2000 characters"):
        validate("a" * 2001)
    many_tokens = " ".join(f"w{i}" for i in range(400))  # > 512 tokens, < 2000 chars? check
    assert len(TOK.encode(many_tokens)) > 512
    with pytest.raises(InvalidQuery, match="512 tokens"):
        validate(many_tokens, max_chars=100_000)


def test_digit_only_question_allowed() -> None:
    assert validate("2024") == "2024"
