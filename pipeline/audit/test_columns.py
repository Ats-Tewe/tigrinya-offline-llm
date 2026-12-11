import fitz
import cv2
import numpy as np
import subprocess
import sys
import os
import re

sys.stdout.reconfigure(encoding='utf-8')
os.environ["TESSDATA_PREFIX"] = r"f:\Amharic - Tigrigna Project\tessdata"

TESSDATA = r"f:\Amharic - Tigrigna Project\tessdata"
LANG     = "tir+amh"
TMP_DIR  = r"f:\Amharic - Tigrigna Project\logs"


def detect_columns(gray, min_col_px=80, gap_thresh=0.97):
    """
    Find column boundaries using vertical white-space projection.
    Returns list of (x_start, x_end) for each text column, left to right.
    """
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # White-pixel ratio per vertical strip
    white_ratio = np.sum(binary == 255, axis=0) / h

    # Smooth with ~1% of page width kernel
    k = max(3, int(w * 0.01))
    white_ratio = np.convolve(white_ratio, np.ones(k) / k, mode='same')

    is_gap = white_ratio >= gap_thresh

    # Walk across and collect text regions
    cols, in_text, x0 = [], False, 0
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


def ocr_img(img_bgr, tmp_path, psm=6):
    """Write image to disk and run Tesseract; return text."""
    cv2.imwrite(tmp_path, img_bgr)
    r = subprocess.run(
        ["tesseract", tmp_path, "stdout",
         "-l", LANG, f"--psm", str(psm),
         "--tessdata-dir", TESSDATA],
        capture_output=True, text=True, encoding='utf-8', errors='replace'
    )
    return r.stdout.strip()


def page_to_columns(page):
    """
    Render a PDF page and return ordered list of (column_label, text) tuples.
    Handles:
      - Single-page scans     → detect columns within full image
      - Two-page spreads      → split at centre, detect columns in each half
    """
    mat = fitz.Matrix(300 / 72, 300 / 72)   # 300 DPI
    pix = page.get_pixmap(matrix=mat)

    # fitz → OpenCV
    buf = pix.tobytes("png")
    arr = np.frombuffer(buf, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    aspect = w / h  # >1.5 ≈ two-page spread

    halves = [(0, w // 2, "L"), (w // 2, w, "R")] if aspect > 1.5 else [(0, w, "")]

    results = []
    for hx1, hx2, side in halves:
        seg_gray = gray[:, hx1:hx2]
        seg_img  = img [:, hx1:hx2]
        cols     = detect_columns(seg_gray)

        if not cols:          # entire half is one column
            cols = [(0, seg_img.shape[1])]

        for ci, (cx1, cx2) in enumerate(cols, 1):
            label    = f"{side}Col{ci}" if side else f"Col{ci}"
            col_img  = seg_img[:, cx1:cx2]
            tmp      = os.path.join(TMP_DIR, f"_col_{label}.png")
            text     = ocr_img(col_img, tmp)
            results.append((label, text))

    return results


# ── Demo: compare OLD vs NEW on page 3 of the magazine ─────────────────────
PDF_PATH = r"f:\Amharic - Tigrigna Project\data\raw\books\Telegram_Betemetsahfti\#ረመፅ 1ይ ሕታም.pdf"
PAGE_NUM = 2   # 0-indexed → page 3

doc = fitz.open(PDF_PATH)
page = doc[PAGE_NUM]

# ── OLD: single-block PSM 6 ──────────────────────────────────────────────
mat = fitz.Matrix(300/72, 300/72)
pix = page.get_pixmap(matrix=mat)
tmp_full = os.path.join(TMP_DIR, "_full_page.png")
pix.save(tmp_full)
old_text = ocr_img(cv2.imread(tmp_full), tmp_full, psm=6)

# ── NEW: column-aware ────────────────────────────────────────────────────
columns = page_to_columns(page)

doc.close()

# ── Save outputs ─────────────────────────────────────────────────────────
eth_re = re.compile(r'[ሀ-፿]')

old_path = os.path.join(TMP_DIR, "test_OLD_single_block.txt")
with open(old_path, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("OLD METHOD: single block (PSM 6) — columns NOT detected\n")
    f.write(f"Ethiopic chars: {len(eth_re.findall(old_text)):,}\n")
    f.write("=" * 60 + "\n\n")
    f.write(old_text)

new_path = os.path.join(TMP_DIR, "test_NEW_column_aware.txt")
total_eth = sum(len(eth_re.findall(t)) for _, t in columns)
with open(new_path, 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("NEW METHOD: column-aware extraction\n")
    f.write(f"Columns detected: {len(columns)}\n")
    f.write(f"Total Ethiopic chars: {total_eth:,}\n")
    f.write("=" * 60 + "\n")
    for label, text in columns:
        eth = len(eth_re.findall(text))
        f.write(f"\n{'─'*50}\n")
        f.write(f"  {label}  ({eth} Ethiopic chars)\n")
        f.write(f"{'─'*50}\n\n")
        f.write(text if text else "(no text detected)")
        f.write("\n")

print(f"OLD method — Ethiopic chars: {len(eth_re.findall(old_text)):,}")
print(f"NEW method — Columns found: {len(columns)}, Total Ethiopic chars: {total_eth:,}")
print()
for label, text in columns:
    eth = len(eth_re.findall(text))
    print(f"  {label}: {eth} Ethiopic chars | first 80: {text[:80].replace(chr(10),' ')}")
print()
print(f"Saved: test_OLD_single_block.txt")
print(f"Saved: test_NEW_column_aware.txt")
