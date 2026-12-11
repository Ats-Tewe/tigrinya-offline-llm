"""
Test: Gemini Vision OCR on the two reference PDFs.

Approach B — sends each page as an image to Gemini and asks it to
extract clean Ethiopic text directly, bypassing Tesseract entirely.

Usage:
  python scripts/_test_gemini_vision.py
"""

import os
import sys
import time
import fitz          # PyMuPDF — renders PDF pages to images
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from google import genai
from google.genai import types

# ── Config ────────────────────────────────────────────────────────────────────
# ── API keys ──────────────────────────────────────────────────────────────────
# Order: GEMINI_API_KEY_1, _2, _3 ... then GEMINI_API_KEY, then the local file.
# The file is convenient on one machine and is listed in .gitignore. Nothing
# here is ever committed: a key in a file is a key one `git add -A` from being
# public.
KEYS_FILE = Path(__file__).parent / "gemini_keys.txt"


def _keys_from_env() -> list:
    out, i = [], 1
    while True:
        k = os.getenv(f"GEMINI_API_KEY_{i}")
        if not k:
            break
        out.append(k.strip())
        i += 1
    single = os.getenv("GEMINI_API_KEY")
    if single and single.strip() not in out:
        out.append(single.strip())
    return [k for k in out if k]


def _keys_from_file() -> list:
    if not KEYS_FILE.exists():
        return []
    return [ln.strip() for ln in KEYS_FILE.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def _collect_keys() -> list:
    keys = _keys_from_env() or _keys_from_file()
    if not keys:
        print("ERROR: no Gemini API key. Set GEMINI_API_KEY (or "
              "GEMINI_API_KEY_1, _2, ... for rotation), or place one key per "
              f"line in {KEYS_FILE}.", file=sys.stderr)
        sys.exit(1)
    return keys
MODEL     = "models/gemini-2.5-flash"
DPI       = 150        # 150 dpi is enough for Gemini Vision; higher = more tokens
DELAY     = 6.0        # seconds between API calls

LOGS = Path(__file__).parent.parent / "logs"

PDF_TEXT    = Path(r"f:\Amharic - Tigrigna Project\data\raw\books\Tigrinya_GoodAmharicBooks\doksa-13.pdf")
PDF_SCANNED = Path(r"f:\Amharic - Tigrigna Project\data\raw\books\Telegram_Betemetsahfti\#ረመፅ 1ይ ሕታም.pdf")

OUT_TEXT    = LOGS / "GEMINI_VISION__doksa-13.txt"
OUT_SCANNED = LOGS / "GEMINI_VISION__remetse-1.txt"

PROMPT = """\
This is a page from an Ethiopian book written in Ethiopic script.
The page may contain Amharic (አማርኛ), Tigrinya (ትግርኛ), or Ge'ez (ግዕዝ) text.
It may also have multiple columns.

Your task:
1. Read ALL the Ethiopic text on this page, left-to-right, top-to-bottom
2. If the page has multiple columns, read the left column first, then the right
3. Preserve paragraph breaks with a blank line between paragraphs
4. Correct any obvious OCR ambiguities using language context
5. Do NOT add headings, bullet points, page numbers, or any commentary
6. If the page contains no readable Ethiopic text, output only: [EMPTY PAGE]
7. Output ONLY the extracted text — nothing else
"""

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_keys() -> list[str]:
    return _collect_keys()


def page_to_png_bytes(page: fitz.Page, dpi: int) -> bytes:
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    return pix.tobytes("png")


def make_client(keys: list[str], idx: int) -> genai.Client:
    client = genai.Client(api_key=keys[idx])
    print(f"  [using key {idx + 1}/{len(keys)}]")
    return client


def extract_pdf_gemini(pdf_path: Path, out_path: Path, keys: list[str], max_pages: int = 999):
    doc        = fitz.open(str(pdf_path))
    pages      = min(len(doc), max_pages)
    key_idx    = 0
    client     = make_client(keys, key_idx)

    print(f"\n  PDF : {pdf_path.name}  ({pages} pages)")
    print(f"  Out : {out_path.name}\n")

    lines = []
    i = 0
    while i < pages:
        page     = doc[i]
        png      = page_to_png_bytes(page, DPI)
        img_part = types.Part.from_bytes(data=png, mime_type="image/png")

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[img_part, PROMPT],
            )
            text   = response.text.strip()
            status = "empty" if text == "[EMPTY PAGE]" or not text else f"{len(text)} chars"
            print(f"  p{i+1:>3}  {status}", flush=True)
            if text and text != "[EMPTY PAGE]":
                lines.append(f"── Page {i+1} ──\n{text}")
            i += 1
            if i < pages:
                time.sleep(DELAY)

        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                key_idx += 1
                if key_idx < len(keys):
                    print(f"\n  Key exhausted — rotating…")
                    client = make_client(keys, key_idx)
                    # retry same page without incrementing i
                else:
                    print(f"\n  All keys exhausted. Stopping.")
                    break
            else:
                print(f"\n  p{i+1:>3}  ERROR: {str(e)[:100]}")
                i += 1
                if i < pages:
                    time.sleep(DELAY)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(lines), encoding="utf-8")
    print(f"\n  Saved → {out_path}")
    return len(lines)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    keys = load_keys()

    print("=" * 60)
    print("Gemini Vision OCR — two reference PDFs")
    print("=" * 60)

    # Test on first 5 pages of each PDF to keep quota usage low
    MAX_PAGES = 5

    for pdf_path, out_path, label in [
        (PDF_TEXT,    OUT_TEXT,    "TEXT-BASED"),
        (PDF_SCANNED, OUT_SCANNED, "SCANNED"),
    ]:
        if not pdf_path.exists():
            print(f"\nSKIP {label}: file not found — {pdf_path}")
            continue
        print(f"\n{'─'*60}")
        print(f"  {label}: {pdf_path.name}")
        print(f"  (first {MAX_PAGES} pages only — adjust MAX_PAGES to do more)")
        extract_pdf_gemini(pdf_path, out_path, keys, max_pages=MAX_PAGES)

    print("\n" + "=" * 60)
    print("Done. Compare outputs in the logs/ folder:")
    print(f"  Gemini Vision : {OUT_TEXT.name}")
    print(f"  Gemini Vision : {OUT_SCANNED.name}")
    print(f"  Tesseract     : FULL_TEXT_BASED__doksa-13.txt")
    print(f"  Tesseract     : FULL_SCANNED_COLUMN_AWARE__remetse-1.txt")


if __name__ == "__main__":
    main()
