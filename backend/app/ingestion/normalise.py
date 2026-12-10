"""Conservative text normalisation: remove extraction noise, keep meaning.

Deliberately NOT applied: NFKC (turns "x²" into "x2"), case folding, punctuation removal.
"""

import re
import unicodedata

# U+FB00..U+FB04: ff, fi, fl, ffi, ffl ligatures.
_LIGATURES = str.maketrans(
    {chr(0xFB00 + i): s for i, s in enumerate(["ff", "fi", "fl", "ffi", "ffl"])}
)
# Soft hyphen, zero-width space/joiners, word joiner, BOM.
_INVISIBLE = re.compile(
    "[" + "".join(map(chr, (0x00AD, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF))) + "]"
)
# C0/C1 control characters except \t and \n.
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# "exam-\nple" -> "example" only when both sides are lowercase letters.
_LINE_HYPHEN = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_SPACES = re.compile("[ \t" + chr(0x00A0) + "]+")  # space, tab, no-break space
_TRAILING = re.compile(r"[ \t]+\n")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def normalise_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_LIGATURES)
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    text = _LINE_HYPHEN.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _TRAILING.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()
