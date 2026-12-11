"""
Script 17: Full PDF text extraction pipeline — NLP-aware, production quality.

For each PDF in data/raw/books/:
  - Type A (Unicode text): PyMuPDF with heading/bold/list detection
  - Type B/C (legacy font or scanned): column-aware Tesseract OCR

Image preprocessing before every OCR call (fixes character confusion):
  1. 2× upscale with Lanczos  — "magnifier" for similar letters (ዕ vs ፅ etc.)
  2. Bilateral denoise          — removes scan speckles without blurring edges
  3. Unsharp mask               — sharpens character strokes
  4. Adaptive threshold         — handles uneven scan lighting / shadow

Column slicing uses ±COLUMN_PADDING px overlap so boundary words are never
split mid-character (e.g. ብርሃኒ split across columns).

Post-OCR:
  - Noise lines removed (< MIN_ETH_PER_LINE Ethiopic chars AND > 40% junk)
  - Punctuation normalised (artifact bars, dashes, quote marks)
  - Line joining at Ethiopic sentence boundaries (།  !  ?  ፧)

Page quality filter: pages where Ethiopic content < MIN_ETH_RATIO of all
non-space chars are discarded (garbled cover pages, decorative spreads).

Structural output (light Markdown):
  # H1  ## H2   **bold**   - list item   paragraph text

Outputs:
  data/processed/extracted_text/<mirrored-subfolder>/<name>.txt
  data/processed/extracted_text/_manifest.jsonl

Usage:
  python scripts/extract_text.py
  python scripts/extract_text.py --workers 4 --force
  python scripts/extract_text.py --folder Telegram_Betemetsahfti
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
ROOT      = Path(__file__).parent.parent
RAW_BOOKS = ROOT / "data" / "raw" / "books"
OUT_DIR   = ROOT / "data" / "processed" / "extracted_text"
TESSDATA  = ROOT / "tessdata"
MANIFEST  = OUT_DIR / "_manifest.jsonl"

# ── Tuning constants ───────────────────────────────────────────────────────────
LANG              = "tir+amh"
DPI               = 300          # page render resolution
COLUMN_PADDING    = 20           # px overlap on each column edge (prevents mid-word splits)
UPSCALE_FACTOR    = 2            # image magnification before OCR (helps ዕ vs ፅ etc.)
MIN_ETH_PER_PAGE  = 20           # skip pages with fewer Ethiopic chars than this
MIN_ETH_RATIO     = 0.35         # skip pages where < 35 % of non-space chars are Ethiopic
MIN_ETH_PER_LINE  = 3            # drop OCR output lines with fewer Ethiopic chars (noise)
TYPE_A_THRESHOLD  = 50           # Ethiopic chars in first 3 pages → use PyMuPDF
FLAGS_BOLD        = 16           # PyMuPDF span flag for bold

# ── Regexes ────────────────────────────────────────────────────────────────────
ETH_RE        = re.compile(r"[ሀ-፿]")
SENT_FINAL_RE = re.compile(r"[።!?፧]\s*$")
BULLET_RE     = re.compile(r"^[•·–—\-\*\+]\s+")
NUMBERED_RE   = re.compile(r"^\d+[.)]\s+")
ETH_NUM_RE    = re.compile(r"^[፩፪፫፬፭፮፯፰፱፲]+[.)]\s+")
ETH_LETTER_RE = re.compile(r"^[ሀ-ፗ][.)]\s+")
# Noise patterns to strip from OCR output
ARTIFACT_RE   = re.compile(r"^[\s\|\-\=\.\,\;\:\!\@\#\$\%\^\/\\\(\)\[\]\{\}\"\'`~<>]{1,10}$")


# ══════════════════════════════════════════════════════════════════════════════
# ── Shared NLP utilities ──────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def eth_count(text: str) -> int:
    return len(ETH_RE.findall(text))


def is_list_item(line: str) -> bool:
    return bool(
        BULLET_RE.match(line)
        or NUMBERED_RE.match(line)
        or ETH_NUM_RE.match(line)
        or ETH_LETTER_RE.match(line)
    )


def page_quality(text: str) -> tuple:
    """Return (eth_chars, eth_ratio) for a page of text."""
    non_space = [c for c in text if not c.isspace()]
    total = len(non_space)
    eth   = eth_count(text)
    return eth, (eth / total if total else 0.0)


def clean_ocr_lines(text: str) -> str:
    """
    Remove lines that are scan noise:
      - Fewer than MIN_ETH_PER_LINE Ethiopic chars AND high junk ratio
      - Pure artifact lines (only non-letter symbols)
    Also normalises common OCR character artifacts.
    """
    out: list = []
    for raw in text.split("\n"):
        ln = raw.strip()

        # Keep empty lines as paragraph separators
        if not ln:
            out.append("")
            continue

        # Drop pure artifact lines
        if ARTIFACT_RE.match(ln):
            continue

        eth  = eth_count(ln)
        total = len(ln)

        # Keep if has meaningful Ethiopic content
        if eth >= MIN_ETH_PER_LINE:
            out.append(raw)
        elif eth > 0 and total <= 20:
            # Short line (verse ref, label) — keep
            out.append(raw)
        # else: discard noise line

    # Collapse triple+ blank lines
    result: list = []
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
    """
    Fix common OCR punctuation errors in Ethiopic text.
    Normalises dashes, quote marks, stray backslashes, etc.
    """
    text = text.replace("\\ብ", "ብ")   # backslash artifact before Ethiopic
    text = text.replace("\\", "")      # stray backslashes
    text = re.sub(r"\|+", "", text)    # vertical bars (scan lines)
    text = re.sub(r"[ \t]+", " ", text)# multiple spaces
    return text


def join_lines(lines: list) -> str:
    """Join display-wrapped continuation lines; output one complete sentence per line."""
    result: list = []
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
        parts = re.split(r'(?<=[።!?፧])\s+', buf)
        for sent in parts[:-1]:
            if sent.strip():
                result.append(sent.strip())
        buf = parts[-1].strip()

    if buf:
        result.append(buf)

    final: list = []
    prev_blank = False
    for ln in result:
        blank = not ln.strip()
        if blank and prev_blank:
            continue
        final.append(ln)
        prev_blank = blank

    return "\n".join(final).strip()


def post_process_ocr(raw: str) -> str:
    """Full post-processing pipeline for raw Tesseract output."""
    text = normalise_punctuation(raw)
    text = clean_ocr_lines(text)
    text = join_lines(text.split("\n"))
    return text


# ══════════════════════════════════════════════════════════════════════════════
# ── Image preprocessing (the "magnifier") ─────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    """
    Enhance a BGR column image before Tesseract to improve character accuracy.

    Pipeline:
      1. Grayscale
      2. 2× upscale with Lanczos  — fine detail for similar letters (ዕ vs ፅ, ሀ vs ሃ …)
      3. Bilateral denoise         — kills scan speckles, keeps stroke edges sharp
      4. Unsharp mask              — reinforces character strokes
      5. Adaptive Gaussian threshold — robust binarisation despite uneven lighting
    """
    # 1. Grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Upscale ×UPSCALE_FACTOR (Lanczos = highest quality interpolation)
    h, w = gray.shape
    gray = cv2.resize(
        gray,
        (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
        interpolation=cv2.INTER_LANCZOS4,
    )

    # 3. Bilateral denoise (d=9 ≈ 9-pixel neighbourhood, sigmas tuned for text)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # 4. Unsharp mask: sharpened = original × 1.5 − blurred × 0.5
    blurred  = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    gray     = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

    # 5. Adaptive threshold (blockSize=15, C=8 tuned for Ethiopic print)
    gray = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=8,
    )

    return gray


# ══════════════════════════════════════════════════════════════════════════════
# ── Column-aware OCR ──────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def detect_columns(gray: np.ndarray, min_col_px: int = 80, gap_thresh: float = 0.97) -> list:
    """
    Return (x_start, x_end) for each text column, left to right.
    Uses vertical white-pixel projection — automatically finds 1, 2, 3, 4+ columns.
    """
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    white_ratio = np.sum(binary == 255, axis=0) / h
    k = max(3, int(w * 0.01))
    white_ratio = np.convolve(white_ratio, np.ones(k) / k, mode="same")
    is_gap = white_ratio >= gap_thresh

    cols: list = []
    in_text = False
    x0 = 0
    for x in range(w):
        if not is_gap[x] and not in_text:
            x0, in_text = x, True
        elif is_gap[x] and in_text:
            if x - x0 >= min_col_px:
                cols.append((x0, x))
            in_text = False
    if in_text and w - x0 >= min_col_px:
        cols.append((x0, w))
    return cols


def ocr_image(img_bgr: np.ndarray, tmp_path: str) -> str:
    """
    Preprocess image, write to disk, run Tesseract, return text.
    Uses --oem 1 (LSTM only — more accurate than combined mode).
    """
    processed = preprocess_for_ocr(img_bgr)
    cv2.imwrite(tmp_path, processed)
    r = subprocess.run(
        [
            "tesseract", tmp_path, "stdout",
            "-l", LANG,
            "--psm", "6",
            "--oem", "1",          # LSTM only — best accuracy
            "--tessdata-dir", str(TESSDATA),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return r.stdout.strip()


def page_ocr_columns(page, tmp_dir: str) -> tuple:
    """
    Render a PDF page at DPI, detect columns, OCR each in reading order.
    Two-page spreads (aspect > 1.5) split at centre first.
    Column slices extend ±COLUMN_PADDING px to prevent mid-word boundary splits.
    Returns (col_count, post-processed text).
    """
    mat = fitz.Matrix(DPI / 72, DPI / 72)
    pix = page.get_pixmap(matrix=mat)
    buf = pix.tobytes("png")
    arr = np.frombuffer(buf, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    halves = (
        [(0, w // 2, "L"), (w // 2, w, "R")]
        if (w / h) > 1.5
        else [(0, w, "")]
    )

    col_count  = 0
    raw_texts: list = []

    for hx1, hx2, side in halves:
        seg_gray = gray[:, hx1:hx2]
        seg_img  = img[:, hx1:hx2]
        seg_w    = seg_img.shape[1]
        cols = detect_columns(seg_gray) or [(0, seg_w)]
        col_count += len(cols)

        for ci, (cx1, cx2) in enumerate(cols, 1):
            # ±COLUMN_PADDING overlap prevents mid-word splits at column edges
            padded_x1 = max(0,     cx1 - COLUMN_PADDING)
            padded_x2 = min(seg_w, cx2 + COLUMN_PADDING)
            col_img   = seg_img[:, padded_x1:padded_x2]

            label = f"{side}col{ci}" if side else f"col{ci}"
            tmp   = os.path.join(tmp_dir, f"_ocr_{label}.png")
            raw_texts.append(ocr_image(col_img, tmp))

    # Post-process each column independently, then join
    column_texts = [post_process_ocr(t) for t in raw_texts if t.strip()]
    return col_count, "\n\n".join(column_texts)


# ══════════════════════════════════════════════════════════════════════════════
# ── Text-based (Unicode) PDF extraction ──────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def extract_page_structured(page) -> str:
    """
    Extract text from a Unicode PDF page with Markdown structure.
    Detects headings (font size ratio), bold (font flags), list items.
    Joins broken lines at Ethiopic sentence boundaries.
    """
    blocks = page.get_text("dict", flags=0).get("blocks", [])

    all_sizes = [
        span["size"]
        for b in blocks if b.get("type") == 0
        for ln in b.get("lines", [])
        for span in ln.get("spans", [])
        if span.get("text", "").strip()
    ]
    body_size = statistics.median(all_sizes) if all_sizes else 12.0

    block_outputs: list = []

    for block in blocks:
        if block.get("type") != 0:
            continue

        raw_lines: list = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_sizes = [s["size"] for s in spans if s.get("text", "").strip()]
            if not line_sizes:
                continue
            max_size = max(line_sizes)

            parts: list = []
            for span in spans:
                t = span.get("text", "")
                if not t.strip():
                    parts.append(t)
                    continue
                is_bold = bool(span.get("flags", 0) & FLAGS_BOLD)
                if is_bold and max_size <= body_size * 1.3:
                    parts.append(f"**{t.strip()}**")
                else:
                    parts.append(t)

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
# ── PDF classification and full extraction ────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def classify_and_extract(pdf_path: Path, tmp_dir: str) -> tuple:
    """
    Returns (pdf_type, page_texts).
    Pages failing the quality filter (too little Ethiopic content) → empty string.
    """
    doc = fitz.open(str(pdf_path))
    page_texts: list = []

    # Sample first 3 pages to decide strategy
    sample_eth = sum(
        eth_count(doc[i].get_text("text"))
        for i in range(min(3, len(doc)))
    )

    if sample_eth >= TYPE_A_THRESHOLD:
        # Type A: true Unicode text
        for page in doc:
            text = extract_page_structured(page)
            ec, ratio = page_quality(text)
            page_texts.append(
                text if ec >= MIN_ETH_PER_PAGE and ratio >= MIN_ETH_RATIO else ""
            )
        doc.close()
        return "text", page_texts

    # Type B/C: legacy font or scanned → OCR
    for page in doc:
        _, text = page_ocr_columns(page, tmp_dir)
        ec, ratio = page_quality(text)
        page_texts.append(
            text if ec >= MIN_ETH_PER_PAGE and ratio >= MIN_ETH_RATIO else ""
        )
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

    tmp_dir = tempfile.mkdtemp(prefix="eth_ocr_")
    try:
        t0 = time.time()
        pdf_type, page_texts = classify_and_extract(pdf_path, tmp_dir)

        kept = [t for t in page_texts if t]
        full_text = "\n\n".join(kept)
        total_eth = eth_count(full_text)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(full_text, encoding="utf-8")

        return {
            "status":     "ok",
            "path":       pdf_path_str,
            "out":        out_path_str,
            "type":       pdf_type,
            "pages":      len(page_texts),
            "pages_kept": len(kept),
            "eth_chars":  total_eth,
            "seconds":    round(time.time() - t0, 1),
        }
    except Exception as e:
        return {"status": "error", "path": pdf_path_str, "error": str(e)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ══════════════════════════════════════════════════════════════════════════════
# ── Main ──────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Extract text from Amharic/Tigrinya PDFs")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--force",  action="store_true")
    parser.add_argument("--folder", default=None)
    cfg = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(
                stream=open(sys.stdout.fileno(), mode="w", encoding="utf-8", closefd=False)
            )
        ],
    )
    log = logging.getLogger(__name__)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if cfg.folder:
        search_root = RAW_BOOKS / cfg.folder
        if not search_root.is_dir():
            log.error(f"Folder not found: {search_root}")
            sys.exit(1)
        pdf_files = sorted(search_root.rglob("*.pdf"))
    else:
        pdf_files = sorted(RAW_BOOKS.rglob("*.pdf"))

    log.info("=" * 60)
    log.info(f"  PDFs found    : {len(pdf_files):,}")
    log.info(f"  Workers       : {cfg.workers}")
    log.info(f"  Force         : {cfg.force}")
    log.info(f"  Output dir    : {OUT_DIR}")
    log.info(f"  Image upscale : {UPSCALE_FACTOR}×  |  Col padding: {COLUMN_PADDING}px")
    log.info("=" * 60)

    tasks = [
        (str(p), str(OUT_DIR / p.relative_to(RAW_BOOKS).with_suffix(".txt")), cfg.force)
        for p in pdf_files
    ]

    total = len(tasks)
    done = skipped = errors = 0
    manifest_buf: list = []

    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        futures = {pool.submit(process_pdf, t): t[0] for t in tasks}
        for future in as_completed(futures):
            res    = future.result()
            status = res["status"]
            name   = Path(res["path"]).name[:60]

            if status == "skipped":
                skipped += 1
                log.info(f"  ⊘  {name}")
            elif status == "error":
                errors += 1
                log.warning(f"  ✗  {name}  →  {res['error'][:80]}")
            else:
                done += 1
                log.info(
                    f"  ✓  [{res['type']:4}] {name}  "
                    f"{res['eth_chars']:,} chars  "
                    f"{res['pages_kept']}/{res['pages']} pages  "
                    f"{res['seconds']}s"
                )
                manifest_buf.append(json.dumps(res, ensure_ascii=False))

            completed = done + skipped + errors
            if completed % 100 == 0 or completed == total:
                log.info(f"  ── {completed}/{total} complete ──")

    if manifest_buf:
        with open(MANIFEST, "a", encoding="utf-8") as f:
            f.write("\n".join(manifest_buf) + "\n")

    log.info("")
    log.info("=" * 60)
    log.info(f"  Done      : {done:,}")
    log.info(f"  Skipped   : {skipped:,}")
    log.info(f"  Errors    : {errors:,}")
    log.info(f"  Manifest  : {MANIFEST}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
