"""
Extract text from PDFs in data/raw/books/03_Telegram_Mixed/2/.

Auto-detects per PDF:
  DIGITAL — has embedded text → extract with PyMuPDF (fast, high quality)
  SCANNED — image-only pages  → OCR with Tesseract amh+tir (slow)

Output: data/extracted/telegram_mixed_2/<stem>.txt
Format: --- Page N ---\n<text>\n\n  (same as other extraction scripts)

Skips PDFs whose .txt output already exists (safe to stop and resume).
"""

import sys
import io
import time
import re
from pathlib import Path

import fitz          # PyMuPDF
import pytesseract
from PIL import Image, ImageOps

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Configuration ─────────────────────────────────────────────────────────────
TESSERACT_CMD  = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
DPI            = 300
LANG           = "amh+tir"
SPREAD_RATIO   = 1.05
MIN_OCR_CHARS  = 20
DIGITAL_THRESH = 50

# Pass the subfolder name as a command-line argument:
#   python scripts/extract_telegram_pdfs.py 2
#   python scripts/extract_telegram_pdfs.py 3
#   python scripts/extract_telegram_pdfs.py 4
_arg      = sys.argv[1] if len(sys.argv) > 1 else "2"
INPUT_DIR  = Path(f"data/raw/books/03_Telegram_Mixed/{_arg}")
OUTPUT_DIR = Path(f"data/extracted/telegram_mixed_{_arg}")
# ─────────────────────────────────────────────────────────────────────────────

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
ZOOM = DPI / 72.0


# ── Image helpers (used for scanned PDFs) ────────────────────────────────────

def page_to_pil(page: fitz.Page) -> Image.Image:
    mat = fitz.Matrix(ZOOM, ZOOM)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)

def preprocess(img: Image.Image) -> Image.Image:
    if img.mode != "L":
        img = img.convert("L")
    return ImageOps.autocontrast(img, cutoff=1)

def split_spread(img: Image.Image):
    w, h = img.size
    mid    = w // 2
    margin = max(10, int(w * 0.01))
    return img.crop((0, 0, mid - margin, h)), img.crop((mid + margin, 0, w, h))

def ocr_image(img: Image.Image) -> str:
    return pytesseract.image_to_string(
        preprocess(img), lang=LANG, config="--psm 3 --oem 1"
    ).strip()


# ── Text cleaning for digital PDFs ───────────────────────────────────────────

def clean_digital_text(text: str) -> str:
    """Light normalisation for embedded PDF text (not full OCR cleaning)."""
    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Per-PDF extraction ────────────────────────────────────────────────────────

def is_digital(doc: fitz.Document) -> bool:
    """Return True if the first page has enough embedded text."""
    if len(doc) == 0:
        return False
    return len(doc[0].get_text().strip()) > DIGITAL_THRESH


def extract_digital(doc: fitz.Document, out, pdf_name: str) -> dict:
    stats = {"pages": 0, "blank": 0}
    for page_num, page in enumerate(doc, start=1):
        raw = page.get_text()
        text = clean_digital_text(raw)
        if len(text) < MIN_OCR_CHARS:
            stats["blank"] += 1
            out.write(f"--- Page {page_num} --- [blank or unreadable]\n\n")
        else:
            out.write(f"--- Page {page_num} ---\n{text}\n\n")
        stats["pages"] += 1
    return stats


def extract_scanned(doc: fitz.Document, out, pdf_name: str) -> dict:
    stats = {"pages": 0, "blank": 0, "spreads": 0}
    logical = 0
    for scan_num, page in enumerate(doc, start=1):
        w, h   = page.rect.width, page.rect.height
        spread = (w / h if h > 0 else 1.0) >= SPREAD_RATIO
        img    = page_to_pil(page)

        if spread:
            stats["spreads"] += 1
            for side, half in (("L", split_spread(img)[0]), ("R", split_spread(img)[1])):
                logical += 1
                text = ocr_image(half)
                if len(text) < MIN_OCR_CHARS:
                    stats["blank"] += 1
                    out.write(f"--- Page {logical} --- [blank or unreadable]\n\n")
                else:
                    out.write(f"--- Page {logical} ---\n{text}\n\n")
        else:
            logical += 1
            text = ocr_image(img)
            if len(text) < MIN_OCR_CHARS:
                stats["blank"] += 1
                out.write(f"--- Page {logical} --- [blank or unreadable]\n\n")
            else:
                out.write(f"--- Page {logical} ---\n{text}\n\n")
        stats["pages"] = logical
    return stats


def process_pdf(pdf_path: Path, output_path: Path) -> None:
    doc = fitz.open(str(pdf_path))
    digital = is_digital(doc)
    mode = "DIGITAL" if digital else "SCANNED"

    print(f"\n  [{mode}] {pdf_path.name[:70]}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with open(output_path, "w", encoding="utf-8") as out:
        out.write(f"# Source: {pdf_path.name}\n# Mode: {mode}\n\n")
        if digital:
            stats = extract_digital(doc, out, pdf_path.name)
        else:
            stats = extract_scanned(doc, out, pdf_path.name)

    doc.close()
    elapsed = time.time() - t0
    size_kb = output_path.stat().st_size // 1024
    print(f"    Pages: {stats['pages']}  Blank: {stats['blank']}"
          f"  Time: {elapsed:.0f}s  Output: {size_kb} KB", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_pdfs = sorted(INPUT_DIR.glob("*.pdf"), key=lambda p: p.name.lower())
    if not all_pdfs:
        print(f"[ERROR] No PDFs found in {INPUT_DIR}")
        return

    pending = [p for p in all_pdfs if not (OUTPUT_DIR / (p.stem + ".txt")).exists()]
    done    = len(all_pdfs) - len(pending)

    print("=" * 70)
    print(f"  Telegram Mixed — PDF Extractor")
    print(f"  Input  : {INPUT_DIR}")
    print(f"  Output : {OUTPUT_DIR}")
    print("=" * 70)
    print(f"  Total PDFs   : {len(all_pdfs)}")
    print(f"  Already done : {done}  (skipping)")
    print(f"  To process   : {len(pending)}")

    if not pending:
        print("  Nothing to do.")
        return

    t_start   = time.time()
    completed = 0

    for pdf_path in pending:
        output_path = OUTPUT_DIR / (pdf_path.stem + ".txt")
        try:
            process_pdf(pdf_path, output_path)
            completed += 1
        except Exception as exc:
            print(f"  [ERROR] {pdf_path.name}: {exc}")
            output_path.write_text(f"# OCR FAILED: {exc}\n", encoding="utf-8")
            completed += 1

        elapsed_h = (time.time() - t_start) / 3600
        remaining = len(pending) - completed
        print(f"  Progress: {completed}/{len(pending)}  |  {remaining} left"
              f"  |  {elapsed_h:.1f} h elapsed", flush=True)

    print(f"\n{'='*70}")
    print(f"  Done — {completed} PDFs extracted in"
          f" {(time.time()-t_start)/60:.1f} min")
    print(f"  Output: {OUTPUT_DIR}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
