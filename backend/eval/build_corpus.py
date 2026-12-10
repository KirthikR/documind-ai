"""Regenerate sample_documents/larkspur_handbook.pdf from its page source.

The generated PDF is committed: PyMuPDF output embeds timestamps and identifiers, so
regenerating changes the bytes, hence the SHA-256 document id. Only run this when the
handbook source text itself changes, then re-pin the dataset's expected chunk ids.

    python -m eval.build_corpus
"""

from pathlib import Path

from app.ingestion.pdf_backend import pymupdf

ROOT = Path(__file__).resolve().parents[2] / "sample_documents"
SOURCE = ROOT / "sources" / "handbook_pages.txt"
OUTPUT = ROOT / "larkspur_handbook.pdf"
PAGE_BREAK = "===PAGE==="


def build(source: Path = SOURCE, output: Path = OUTPUT) -> Path:
    pages = [p.strip() for p in source.read_text(encoding="utf-8").split(PAGE_BREAK)]
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        spare = page.insert_textbox(pymupdf.Rect(56, 56, 539, 786), text, fontsize=11)
        if spare < 0:
            raise ValueError("page text does not fit on one page")
    doc.set_metadata({"title": "Larkspur Ridge Field Station - Staff Handbook (fictional)"})
    doc.save(output, garbage=4, deflate=True)
    doc.close()
    return output


if __name__ == "__main__":
    print(build())
