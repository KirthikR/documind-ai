"""Normalisation, extraction and chunking (deterministic, no network)."""

from pathlib import Path

import pytest

from app.errors import InvalidDocument
from app.ingestion.chunking import chunk_pages
from app.ingestion.extract import PageText, extract_pdf, extract_txt
from app.ingestion.normalise import normalise_text
from app.ingestion.tokenizer import get_tokenizer
from tests.fakes import make_image_only_pdf, make_pdf, words

# --------------------------------------------------------------------------- normalise


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("e\ufb03cient \ufb01le", "efficient file"),
        ("co\u00adoperate zero\u200bwidth", "cooperate zerowidth"),
        ("exam-\nple", "example"),
        ("Jean-\nPaul", "Jean-\nPaul"),  # uppercase side: keep hyphen and break
        ("x² + H₂O", "x² + H₂O"),  # NFKC would destroy these
        ("a  \t b\r\nc", "a b\nc"),
        ("para one\n\n\n\n\npara two", "para one\n\npara two"),
        ("line   \nnext", "line\nnext"),
        ("bell\x07char", "bellchar"),
        ("  padded  ", "padded"),
    ],
)
def test_normalise(raw: str, expected: str) -> None:
    assert normalise_text(raw) == expected


def test_normalise_preserves_numbers_and_punctuation() -> None:
    s = "Revenue rose 12.5% (Q3, 2024): $1,200.00 — see §4.2."
    assert normalise_text(s) == s


# --------------------------------------------------------------------------- extract


def test_pdf_pages_attributed_and_empty_pages_skipped(tmp_path: Path) -> None:
    p = tmp_path / "d.pdf"
    make_pdf(p, ["Alpha page text.", "", "Gamma page text."])
    doc = extract_pdf(p, max_pages=300)
    assert doc.page_count == 3
    assert [(pg.page, pg.text) for pg in doc.pages] == [
        (1, "Alpha page text."),
        (3, "Gamma page text."),
    ]


def test_pdf_encrypted(tmp_path: Path) -> None:
    p = tmp_path / "e.pdf"
    make_pdf(p, ["secret"], encrypt=True)
    with pytest.raises(InvalidDocument) as exc:
        extract_pdf(p, max_pages=300)
    assert exc.value.code == "encrypted_pdf"


def test_pdf_too_many_pages(tmp_path: Path) -> None:
    p = tmp_path / "big.pdf"
    make_pdf(p, ["x"] * 6)
    with pytest.raises(InvalidDocument) as exc:
        extract_pdf(p, max_pages=5)
    assert exc.value.code == "too_many_pages"


def test_pdf_image_only(tmp_path: Path) -> None:
    p = tmp_path / "img.pdf"
    make_image_only_pdf(p)
    with pytest.raises(InvalidDocument) as exc:
        extract_pdf(p, max_pages=300)
    assert exc.value.code == "no_extractable_text"


def test_pdf_corrupt(tmp_path: Path) -> None:
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"%PDF-1.7\nthis is not really a pdf")
    with pytest.raises(InvalidDocument) as exc:
        extract_pdf(p, max_pages=300)
    assert exc.value.code in {"invalid_file", "no_extractable_text"}


def test_txt_utf8_with_bom(tmp_path: Path) -> None:
    p = tmp_path / "a.txt"
    p.write_bytes("\ufeffHéllo wörld".encode())
    doc = extract_txt(p)
    assert doc.page_count is None
    assert doc.pages == [PageText(page=None, text="Héllo wörld")]


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"\xff\xfe\x00bad", "invalid_file"),
        (b"abc\x00def", "invalid_file"),
        ("caf\xe9".encode("latin-1"), "invalid_file"),
        (b"   \n\n  ", "no_extractable_text"),
    ],
)
def test_txt_rejections(tmp_path: Path, data: bytes, code: str) -> None:
    p = tmp_path / "a.txt"
    p.write_bytes(data)
    with pytest.raises(InvalidDocument) as exc:
        extract_txt(p)
    assert exc.value.code == code


# --------------------------------------------------------------------------- chunking

TOK = get_tokenizer()


def test_chunks_never_span_pages_and_offsets_exact() -> None:
    pages = [PageText(1, words(900, "a")), PageText(2, words(50, "b")), PageText(4, words(700))]
    chunks = chunk_pages(pages, TOK, chunk_size=200, overlap=30)
    by_page = {p.page: p.text for p in pages}
    for c in chunks:
        assert c.text == by_page[c.page][c.char_start : c.char_end]
        assert c.text == c.text.strip() and c.text
        assert c.token_count <= 200
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.page for c in chunks} == {1, 2, 4}
    # page-2 text appears only in page-2 chunks
    assert all(("b1" not in c.text.split()) for c in chunks if c.page != 2)


def test_overlap_and_coverage() -> None:
    text = words(1000)
    chunks = chunk_pages([PageText(1, text)], TOK, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.char_start < prev.char_end  # overlapping
        assert nxt.char_start > prev.char_start  # advancing
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(text)


def test_no_mid_word_boundaries() -> None:
    text = words(600)
    chunks = chunk_pages([PageText(1, text)], TOK, chunk_size=64, overlap=8)
    for c in chunks:
        assert c.char_start == 0 or text[c.char_start - 1].isspace()
        assert c.char_end == len(text) or text[c.char_end].isspace()


def test_short_page_single_chunk() -> None:
    chunks = chunk_pages([PageText(None, "Just a short note.")], TOK, chunk_size=800, overlap=120)
    assert len(chunks) == 1
    assert chunks[0].page is None
    assert chunks[0].text == "Just a short note."


def test_deterministic() -> None:
    pages = [PageText(1, words(1500))]
    a = chunk_pages(pages, TOK, chunk_size=800, overlap=120)
    b = chunk_pages(pages, TOK, chunk_size=800, overlap=120)
    assert a == b


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "x y z")], TOK, chunk_size=10, overlap=10)
