"""Citation markers: strict grammar, validation and answer status (pure functions).

What a citation proves: SOURCE PROVENANCE only. A valid ``[n]`` refers to a chunk that was
retrieved for this request and supplied to the model. It does NOT establish factual
faithfulness (that the chunk supports the sentence); only evaluation can judge that.

Only marker INTEGERS are taken from model output. Document ids, filenames, pages, chunk
ids, offsets and snippets always come from the server's own retrieved chunks; anything
the model writes about sources in prose is never parsed.

Grammar (ASCII digits only):
    valid      [n] / [n, m] / [n,m]   n has no leading zero; no padding inside brackets
               (adjacent markers like [1][3] are simply two valid markers)
    invalid    valid syntax but a number outside 1..number_of_sources -> removed, counted
    malformed  bracketed text made only of digits (any script), spaces, commas, dots and
               hyphens, containing at least one digit:  [01] [1-3] [1.5] [ 1 ] [-1] [arabic 1]
               also  []  [[2]]  fullwidth-bracket digits, and a lone ASCII letter in marker
               position ([x] not preceded by a letter or digit)  -> removed, counted
    prose      everything else is left untouched: [sic], [see note 2], [Figure 3], a[i],
               an unclosed "[1", a bare number.
Limitation: a bracketed number such as "[2023]" is syntactically a marker and is removed
as out of range; the system prompt forbids brackets other than citations.
"""

import re
from dataclasses import dataclass, field

SENTINEL = "NOT_FOUND"

_CANDIDATE = re.compile(
    r"\[\[(?P<nested>[^\[\]\n]{0,16})\]\]"
    r"|\[(?P<plain>[^\[\]\n]{0,16})\]"
    "|【(?P<wide>[^【】\n]{0,16})】"
)
_VALID = re.compile(r"[1-9][0-9]*(?:\s*,\s*[1-9][0-9]*)*", re.ASCII)
_MARKER_LIKE = re.compile(r"[\d\s,.\-−]*\d[\d\s,.\-−]*")  # \d: any script


@dataclass
class ParsedAnswer:
    text: str
    markers: list[int] = field(default_factory=list)  # unique valid markers, first-seen order
    invalid_count: int = 0


def _has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def _lone_letter(raw: str, m: re.Match[str], inner: str) -> bool:
    """[x] in marker position (not preceded by a letter/digit, so a[i] stays prose)."""
    preceded = m.start() > 0 and raw[m.start() - 1].isalnum()
    return len(inner) == 1 and inner.isascii() and inner.isalpha() and not preceded


def parse_markers(raw: str, source_count: int) -> ParsedAnswer:
    out: list[str] = []
    markers: list[int] = []
    invalid = 0
    pos = 0
    for m in _CANDIDATE.finditer(raw):
        before = raw[pos : m.start()]
        replacement: str | None = None  # None = leave the original text untouched
        bracketed = m.group("nested") if m.group("nested") is not None else m.group("wide")
        if bracketed is not None:
            if _has_digit(bracketed):  # [[2]] or fullwidth-bracket digits: malformed
                replacement, invalid = "", invalid + 1
        else:
            inner = m.group("plain")
            if _VALID.fullmatch(inner):
                numbers = [int(x) for x in re.split(r"\s*,\s*", inner)]
                kept = [n for n in numbers if 1 <= n <= source_count]
                invalid += len(numbers) - len(kept)
                for n in kept:
                    if n not in markers:
                        markers.append(n)
                deduped = list(dict.fromkeys(kept))
                replacement = f"[{', '.join(map(str, deduped))}]" if deduped else ""
                if replacement == m.group(0):
                    replacement = None
            elif inner == "" or _MARKER_LIKE.fullmatch(inner) or _lone_letter(raw, m, inner):
                replacement, invalid = "", invalid + 1
        out.append(before)
        if replacement is None:
            out.append(m.group(0))
        elif replacement:
            out.append(replacement)
        else:  # removed: avoid leaving "word ." or double spaces behind
            nxt = raw[m.end() : m.end() + 1]
            if out and out[-1].endswith(" ") and (nxt == "" or nxt in " \t\n.,;:!?)"):
                out[-1] = out[-1][:-1]
        pos = m.end()
    out.append(raw[pos:])
    text = re.sub(r"[ \t]{2,}", " ", "".join(out))
    return ParsedAnswer(text=text, markers=markers, invalid_count=invalid)


def strip_all_markers(text: str) -> str:
    """Remove every valid or malformed marker (used for client-supplied history)."""
    return parse_markers(text, source_count=0).text


@dataclass(frozen=True)
class Decision:
    status: str  # "answered" | "not_found" | "ungrounded"
    answer: str | None
    markers: list[int]
    invalid_count: int


def decide(raw: str, source_count: int, canary: str) -> Decision:
    """Status rules, in order: exact sentinel -> canary tripwire -> valid markers -> else."""
    if raw.strip() == SENTINEL:
        return Decision("not_found", None, [], 0)
    if canary in raw:
        return Decision("ungrounded", None, [], 0)
    parsed = parse_markers(raw, source_count)
    if parsed.markers:
        return Decision("answered", parsed.text.strip(), parsed.markers, parsed.invalid_count)
    return Decision("ungrounded", None, [], parsed.invalid_count)
