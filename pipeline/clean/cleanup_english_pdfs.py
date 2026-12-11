"""
Scan downloaded PDFs and delete any that contain no Ethiopic script.
Checks the first 5 pages of each PDF using PyMuPDF (fitz).

Usage:
  pip install pymupdf
  python scripts/cleanup_english_pdfs.py
"""

import io
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from pathlib import Path

SCAN_DIR = Path("data/raw/books/Telegram_Betemetsahfti")
ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟ⶀ-⷟ꬁ-꬯]")
PAGES_TO_CHECK = 5


def has_ethiopic(pdf_path: Path) -> bool:
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        for i, page in enumerate(doc):
            if i >= PAGES_TO_CHECK:
                break
            if ETHIOPIC_RE.search(page.get_text()):
                return True
        return False
    except Exception as e:
        print(f"  [ERROR reading] {pdf_path.name}: {e}")
        return True  # keep on error — don't delete files we can't read


def main():
    pdfs = sorted(SCAN_DIR.glob("*.pdf"))
    print(f"Scanning {len(pdfs)} PDFs in {SCAN_DIR}")
    print("=" * 60)

    kept = 0
    deleted = 0
    errors = 0

    for pdf in pdfs:
        if has_ethiopic(pdf):
            print(f"  KEEP  {pdf.name[:70]}")
            kept += 1
        else:
            size_mb = pdf.stat().st_size / 1_048_576
            print(f"  DELETE {pdf.name[:70]}  ({size_mb:.1f} MB)")
            pdf.unlink()
            deleted += 1

    print("=" * 60)
    print(f"  Kept   : {kept}")
    print(f"  Deleted: {deleted}")


if __name__ == "__main__":
    main()
