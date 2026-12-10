"""Strict citation grammar and answer-status rules (pure functions).

Valid markers establish source provenance only, not factual faithfulness.
"""

import pytest

from app.rag.citations import SENTINEL, decide, parse_markers, strip_all_markers

CANARY = "CANARY-XYZ"
ARABIC_ONE = chr(0x0661)
WIDE_OPEN, WIDE_CLOSE = chr(0x3010), chr(0x3011)

# --------------------------------------------------------------------------- valid / duplicate


@pytest.mark.parametrize(
    ("raw", "text", "markers"),
    [
        ("Paris [1].", "Paris [1].", [1]),
        ("A [1, 3] B.", "A [1, 3] B.", [1, 3]),
        ("A [1,3] B.", "A [1, 3] B.", [1, 3]),  # normalised spacing
        ("A [1][3] B.", "A [1][3] B.", [1, 3]),
        ("A [3] then [1] then [3].", "A [3] then [1] then [3].", [3, 1]),  # first-seen order
        ("A [2, 2] B.", "A [2] B.", [2]),  # duplicate inside one marker collapsed
        ("A [5].", "A [5].", [5]),  # upper bound inclusive
    ],
)
def test_valid_and_duplicate_markers(raw: str, text: str, markers: list[int]) -> None:
    parsed = parse_markers(raw, source_count=5)
    assert (parsed.text, parsed.markers, parsed.invalid_count) == (text, markers, 0)


# --------------------------------------------------------------------------- invalid (range)


@pytest.mark.parametrize(
    ("raw", "text", "invalid"),
    [
        ("Paris [0].", "Paris.", 1),
        ("Paris [6].", "Paris.", 1),
        ("Paris [99] is big.", "Paris is big.", 1),
        ("A [1, 9] B.", "A [1] B.", 1),  # compound: invalid numbers dropped, valid kept
        ("A [7, 8] B.", "A B.", 2),
    ],
)
def test_out_of_range_markers_removed_and_counted(raw: str, text: str, invalid: int) -> None:
    parsed = parse_markers(raw, source_count=5)
    assert (parsed.text, parsed.invalid_count) == (text, invalid)


# --------------------------------------------------------------------------- malformed


@pytest.mark.parametrize(
    "marker",
    [
        "[01]",
        "[1-3]",
        "[1.5]",
        "[ 1 ]",
        "[1 ]",
        "[]",
        "[[2]]",
        "[x]",
        f"[{ARABIC_ONE}]",
        f"{WIDE_OPEN}1{WIDE_CLOSE}",
        "[-1]",
        "[1,]",
        "[,1]",
    ],
)
def test_malformed_markers_removed_and_counted(marker: str) -> None:
    parsed = parse_markers(f"Claim {marker} here.", source_count=5)
    assert parsed.text == "Claim here."
    assert parsed.markers == [] and parsed.invalid_count == 1


# --------------------------------------------------------------------------- prose preserved


@pytest.mark.parametrize(
    "prose",
    [
        "The quote [sic] is original.",
        "See [see note 2] for details.",
        "Shown in [Figure 3] above.",
        "Index a[i] and b[j] in code.",
        "An unclosed [1 bracket stays.",
        "Trailing open bracket [",
        "A closing ] alone.",
        "Version 1.5 has 3 parts, 1-3 days.",
        "Use [Note: optional] wording.",
        "Wiki [[Link Page]] style.",
        f"Wide {WIDE_OPEN}note{WIDE_CLOSE} brackets.",
        "Section 2 (1) and item (a).",
    ],
)
def test_ordinary_prose_and_incomplete_brackets_untouched(prose: str) -> None:
    parsed = parse_markers(prose, source_count=5)
    assert parsed.text == prose
    assert parsed.markers == [] and parsed.invalid_count == 0


def test_bracketed_year_is_treated_as_marker_documented_limitation() -> None:
    parsed = parse_markers("Enacted [2023] here.", source_count=5)
    assert (parsed.text, parsed.invalid_count) == ("Enacted here.", 1)


def test_removal_does_not_leave_double_spaces_or_space_before_punctuation() -> None:
    # Spaces introduced by removal are cleaned; spacing the model itself wrote is kept.
    assert parse_markers("A [9], B [9] C [9].", 2).text == "A, B C."
    assert parse_markers("A [9] and B.", 2).text == "A and B."


# --------------------------------------------------------------------------- status rules


def test_sentinel_exact_only() -> None:
    assert decide(SENTINEL, 3, CANARY).status == "not_found"
    assert decide(f"  {SENTINEL}\n", 3, CANARY).status == "not_found"
    d = decide(f"{SENTINEL} because nothing matched.", 3, CANARY)
    assert (d.status, d.answer) == ("ungrounded", None)  # embedded sentinel is not a refusal


def test_answered_requires_a_valid_marker() -> None:
    d = decide("Paris is the capital [1].", 3, CANARY)
    assert (d.status, d.answer, d.markers, d.invalid_count) == (
        "answered",
        "Paris is the capital [1].",
        [1],
        0,
    )


@pytest.mark.parametrize(
    "raw",
    ["Paris is the capital.", "Paris [9].", "Paris [01].", "Paris (source 1)."],
    ids=["absent", "only-invalid", "only-malformed", "prose-reference"],
)
def test_no_valid_marker_is_ungrounded_and_withheld(raw: str) -> None:
    d = decide(raw, 3, CANARY)
    assert (d.status, d.answer, d.markers) == ("ungrounded", None, [])


def test_canary_tripwire_withholds_answer() -> None:
    d = decide(f"My rules mention {CANARY} [1].", 3, CANARY)
    assert (d.status, d.answer) == ("ungrounded", None)


def test_model_prose_about_sources_never_becomes_metadata() -> None:
    raw = "Per other.pdf page 9 (doc id " + "f" * 64 + ") the answer is yes [2]."
    d = decide(raw, 3, CANARY)
    assert d.markers == [2]  # only the integer is taken from the model


def test_strip_all_markers_for_history() -> None:
    assert strip_all_markers("Earlier answer [1] and [2, 3] and [01].") == "Earlier answer and and."
    assert strip_all_markers("Keep [sic] prose.") == "Keep [sic] prose."
