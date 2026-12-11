"""
Script 18: English PDF Text Extraction (for translation-source documents)

Companion to Script 17, but correctly tuned for ENGLISH-language PDFs
rather than Amharic/Tigrigna. Key differences from Script 17:

  - Classification is based on ANY extractable text (not Ethiopic-specific)
    since English academic PDFs/reports are almost always born-digital.
  - OCR fallback uses the "eng" Tesseract language pack, not "tir+amh".
  - Sentence-boundary joining uses standard English punctuation (. ! ?)
    instead of Ethiopic punctuation (። ፧).
  - Reads from data/raw/to_translate/ (not data/raw/books/).

For each PDF:
  - Type A (has real embedded text): PyMuPDF structured extraction
  - Type B (scanned / no extractable text): Tesseract OCR with "eng"

Outputs:
  data/extracted/to_translate/<mirrored-subfolder>/<name>.txt
  data/extracted/to_translate/_manifest.jsonl

Usage:
  python scripts/extract_english_text.py
  python scripts/extract_english_text.py --workers 4 --force
  python scripts/extract_english_text.py --folder 01_ethiopia_history_books
"""

import argparse
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import fitz
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
RAW_SOURCE = ROOT / "data" / "raw" / "to_translate"
OUT_DIR    = ROOT / "data" / "extracted" / "to_translate"
TESSDATA   = ROOT / "tessdata"
MANIFEST   = OUT_DIR / "_manifest.jsonl"

# ── Tuning constants ───────────────────────────────────────────────────────────
LANG              = "eng"        # English, not tir+amh
DPI               = 300
UPSCALE_FACTOR    = 2
MIN_CHARS_PER_PAGE = 20          # skip pages with almost no text at all
TYPE_A_THRESHOLD  = 50           # extractable chars in first 3 pages -> use PyMuPDF
FLAGS_BOLD        = 16

# ── Regexes (English punctuation, not Ethiopic) ───────────────────────────────
SENT_FINAL_RE = re.compile(r"[.!?]\s*$")
BULLET_RE     = re.compile(r"^[•·–—\-\*\+]\s+")
NUMBERED_RE   = re.compile(r"^\d+[.)]\s+")
LETTER_RE     = re.compile(r"^[a-zA-Z][.)]\s+")
ARTIFACT_RE   = re.compile(r"^[\s\|\-\=\.\,\;\:\!\@\#\$\%\^\/\\\(\)\[\]\{\}\"\'`~<>]{1,10}$")


# ══════════════════════════════════════════════════════════════════════════════
# ── Shared utilities ──────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def char_count(text: str) -> int:
    """Count meaningful (non-whitespace) characters."""
    return len([c for c in text if not c.isspace()])


def is_list_item(line: str) -> bool:
    return bool(BULLET_RE.match(line) or NUMBERED_RE.match(line) or LETTER_RE.match(line))


def page_quality(text: str) -> tuple:
    non_space = [c for c in text if not c.isspace()]
    total = len(non_space)
    # For English, "quality" = has enough real characters at all
    letters = sum(1 for c in non_space if c.isalpha())
    ratio = (letters / total) if total else 0.0
    return total, ratio


def clean_ocr_lines(text: str) -> str:
    """Remove obvious OCR noise lines; keep normal English text."""
    out = []
    for raw in text.split("\n"):
        ln = raw.strip()
        if not ln:
            out.append("")
            continue
        if ARTIFACT_RE.match(ln):
            continue
        total, ratio = page_quality(ln)
        if total >= 3 and ratio >= 0.3:
            out.append(raw)
        elif total > 0 and total <= 20:
            out.append(raw)  # short line (page number, label) — keep

    result = []
    blanks = 0
    for ln in out:
        if not ln.strip():
            blanks += 1
            if blanks <= 2:
                result.append(ln)
        else:
            blanks = 0
            result.append(ln)
    return "\n".join(result)


def normalise_punctuation(text: str) -> str:
    text = text.replace("\\", "")
    text = re.sub(r"\|+", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    # Fix common OCR hyphenation break: "exam-\nple" -> "example"
    text = re.sub(r"-\n(\w)", r"\1", text)
    return text


def join_lines(lines: list) -> str:
    """Join wrapped continuation lines into complete sentences (English punctuation)."""
    result = []
    buf = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            if buf:
                result.append(buf)
                buf = ""
            result.append("")
            continue
        if line.startswith("#") or is_list_item(line):
            if buf:
                result.append(buf)
                buf = ""
            result.append(line)
            continue
        buf = (buf + " " + line).strip() if buf else line
        parts = re.split(r'(?<=[.!?])\s+', buf)
        for sent in parts[:-1]:
            if sent.strip():
                result.append(sent.strip())
        buf = parts[-1].strip()
    if buf:
        result.append(buf)

    final = []
    prev_blank = False
    for ln in result:
        blank = not ln.strip()
        if blank and prev_blank:
            continue
        final.append(ln)
        prev_blank = blank
    return "\n".join(final).strip()


def post_process_ocr(raw: str) -> str:
    text = normalise_punctuation(raw)
    text = clean_ocr_lines(text)
    text = join_lines(text.split("\n"))
    return text


# ══════════════════════════════════════════════════════════════════════════════
# ── Image preprocessing (same proven pipeline, language-agnostic) ────────────
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = cv2.resize(gray, (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
                       interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, blockSize=15, C=8)
    return gray


def ocr_image(img_bgr: np.ndarray, tmp_path: str) -> str:
    processed = preprocess_for_ocr(img_bgr)
    cv2.imwrite(tmp_path, processed)
    r = subprocess.run(
        ["tesseract", tmp_path, "stdout", "-l", LANG, "--psm", "6", "--oem", "1",
         "--tessdata-dir", str(TESSDATA)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return r.stdout.strip()


def page_ocr(page, tmp_dir: str) -> str:
    """OCR a full page (no column-splitting needed for typical single-column reports)."""
    mat = fitz.Matrix(DPI / 72, DPI / 72)
    pix = page.get_pixmap(matrix=mat)
    buf = pix.tobytes("png")
    arr = np.frombuffer(buf, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    tmp = os.path.join(tmp_dir, "_ocr_page.png")
    raw = ocr_image(img, tmp)
    return post_process_ocr(raw)


# ══════════════════════════════════════════════════════════════════════════════
# ── Text-based (born-digital) PDF extraction ──────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def extract_page_structured(page) -> str:
    blocks = page.get_text("dict", flags=0).get("blocks", [])
    all_sizes = [span["size"] for b in blocks if b.get("type") == 0
                 for ln in b.get("lines", []) for span in ln.get("spans", [])
                 if span.get("text", "").strip()]
    body_size = statistics.median(all_sizes) if all_sizes else 12.0

    block_outputs = []
    for block in blocks:
        if block.get("type") != 0:
            continue
        raw_lines = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_sizes = [s["size"] for s in spans if s.get("text", "").strip()]
            if not line_sizes:
                continue
            max_size = max(line_sizes)
            parts = []
            for span in spans:
                t = span.get("text", "")
                if not t.strip():
                    parts.append(t)
                    continue
                is_bold = bool(span.get("flags", 0) & FLAGS_BOLD)
                parts.append(f"**{t.strip()}**" if (is_bold and max_size <= body_size * 1.3) else t)
            line_text = "".join(parts).strip()
            if not line_text:
                continue
            if max_size > body_size * 1.8:
                line_text = "# " + line_text.lstrip("# ").strip()
            elif max_size > body_size * 1.3:
                line_text = "## " + line_text.lstrip("# ").strip()
            raw_lines.append(line_text)
        if raw_lines:
            joined = join_lines(raw_lines)
            if joined.strip():
                block_outputs.append(joined)
    return "\n\n".join(block_outputs)


# ══════════════════════════════════════════════════════════════════════════════
# ── Classification and extraction ─────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def classify_and_extract(pdf_path: Path, tmp_dir: str) -> tuple:
    doc = fitz.open(str(pdf_path))
    page_texts = []

    sample_chars = sum(char_count(doc[i].get_text("text")) for i in range(min(3, len(doc))))

    if sample_chars >= TYPE_A_THRESHOLD:
        # Born-digital: use fast, accurate PyMuPDF extraction
        for page in doc:
            text = extract_page_structured(page)
            total, ratio = page_quality(text)
            page_texts.append(text if total >= MIN_CHARS_PER_PAGE else "")
        doc.close()
        return "text", page_texts

    # Scanned / no embedded text: OCR with English language pack
    for page in doc:
        text = page_ocr(page, tmp_dir)
        total, ratio = page_quality(text)
        page_texts.append(text if total >= MIN_CHARS_PER_PAGE else "")
    doc.close()
    return "ocr", page_texts


# ══════════════════════════════════════════════════════════════════════════════
# ── Worker ────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def process_pdf(args: tuple) -> dict:
    pdf_path_str, out_path_str, force = args
    pdf_path = Path(pdf_path_str)
    out_path = Path(out_path_str)

    if out_path.exists() and not force:
        return {"status": "skipped", "path": pdf_path_str}

    tmp_dir = tempfile.mkdtemp(prefix="eng_ocr_")
    try:
        t0 = time.time()
        pdf_type, page_texts = classify_and_extract(pdf_path, tmp_dir)
        kept = [t for t in page_texts if t]
        full_text = "\n\n".join(kept)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(full_text, encoding="utf-8")

        return {
            "status": "ok", "path": pdf_path_str, "out": out_path_str,
            "type": pdf_type, "pages": len(page_texts), "pages_kept": len(kept),
            "chars": len(full_text), "seconds": round(time.time() - t0, 1),
        }
    except Exception as e:
        return {"status": "error", "path": pdf_path_str, "error": str(e)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ══════════════════════════════════════════════════════════════════════════════
# ── Main ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Extract text from English PDFs (translation source)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--folder", default=None)
    cfg = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(stream=open(sys.stdout.fileno(), mode="w",
                  encoding="utf-8", closefd=False))],
    )
    log = logging.getLogger(__name__)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if cfg.folder:
        search_root = RAW_SOURCE / cfg.folder
        if not search_root.is_dir():
            log.error(f"Folder not found: {search_root}")
            sys.exit(1)
        pdf_files = sorted(search_root.rglob("*.pdf"))
    else:
        pdf_files = sorted(RAW_SOURCE.rglob("*.pdf"))

    log.info("=" * 60)
    log.info(f"  PDFs found : {len(pdf_files):,}")
    log.info(f"  Workers    : {cfg.workers}")
    log.info(f"  Language   : {LANG} (English)")
    log.info(f"  Output dir : {OUT_DIR}")
    log.info("=" * 60)

    tasks = [
        (str(p), str(OUT_DIR / p.relative_to(RAW_SOURCE).with_suffix(".txt")), cfg.force)
        for p in pdf_files
    ]

    total = len(tasks)
    done = skipped = errors = 0
    manifest_buf = []

    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        futures = {pool.submit(process_pdf, t): t[0] for t in tasks}
        for future in as_completed(futures):
            res = future.result()
            status = res["status"]
            name = Path(res["path"]).name[:60]

            if status == "skipped":
                skipped += 1
                log.info(f"  SKIP  {name}")
            elif status == "error":
                errors += 1
                log.warning(f"  FAIL  {name}  ->  {res['error'][:80]}")
            else:
                done += 1
                log.info(f"  OK  [{res['type']:4}] {name}  {res['chars']:,} chars  "
                          f"{res['pages_kept']}/{res['pages']} pages  {res['seconds']}s")
                manifest_buf.append(json.dumps(res, ensure_ascii=False))

            completed = done + skipped + errors
            if completed % 10 == 0 or completed == total:
                log.info(f"  -- {completed}/{total} complete --")

    if manifest_buf:
        with open(MANIFEST, "a", encoding="utf-8") as f:
            f.write("\n".join(manifest_buf) + "\n")

    log.info("")
    log.info("=" * 60)
    log.info(f"  Done     : {done:,}")
    log.info(f"  Skipped  : {skipped:,}")
    log.info(f"  Errors   : {errors:,}")
    log.info(f"  Manifest : {MANIFEST}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
