"""
Re-extract both reference PDFs with the full production pipeline:
  - 2× upscale magnifier + bilateral denoise + unsharp mask + adaptive threshold
  - ±20px column padding (prevents mid-word boundary splits)
  - Noise line removal (drops lines with < 3 Ethiopic chars + high junk ratio)
  - Punctuation normalisation (artifact bars, backslashes, stray dashes)
  - Ethiopic sentence-boundary line joining
  - Page quality filter (drops pages where Ethiopic < 35% of non-space chars)
  - Heading/bold/list detection for text-based PDFs
"""
import os, re, sys, subprocess, tempfile, shutil, statistics
sys.stdout.reconfigure(encoding="utf-8")
import cv2, fitz, numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
TESSDATA       = r"f:\Amharic - Tigrigna Project\tessdata"
LANG           = "tir+amh"
DPI            = 300
COLUMN_PADDING = 20
UPSCALE_FACTOR = 2
MIN_ETH_PAGE   = 20
MIN_ETH_RATIO  = 0.35
MIN_ETH_LINE   = 3
FLAGS_BOLD     = 16
LOGS           = r"f:\Amharic - Tigrigna Project\logs"

PDF_TEXT    = r"f:\Amharic - Tigrigna Project\data\raw\books\Tigrinya_GoodAmharicBooks\doksa-13.pdf"
PDF_SCANNED = r"f:\Amharic - Tigrigna Project\data\raw\books\Telegram_Betemetsahfti\#ረመፅ 1ይ ሕታም.pdf"
OUT_TEXT    = os.path.join(LOGS, "FULL_TEXT_BASED__doksa-13.txt")
OUT_SCANNED = os.path.join(LOGS, "FULL_SCANNED_COLUMN_AWARE__remetse-1.txt")

# ── Regexes ───────────────────────────────────────────────────────────────────
ETH_RE        = re.compile(r"[ሀ-፿]")
SENT_FINAL_RE = re.compile(r"[።!?፧]\s*$")
BULLET_RE     = re.compile(r"^[•·–—\-\*\+]\s+")
NUMBERED_RE   = re.compile(r"^\d+[.)]\s+")
ETH_NUM_RE    = re.compile(r"^[፩፪፫፬፭፮፯፰፱፲]+[.)]\s+")
ETH_LETTER_RE = re.compile(r"^[ሀ-ፗ][.)]\s+")
ARTIFACT_RE   = re.compile(r"^[\s\|\-\=\.\,\;\:\!\@\#\$\%\^\/\\\(\)\[\]\{\}\"\'`~<>]{1,10}$")

def eth_count(t): return len(ETH_RE.findall(t))
def is_list_item(line):
    return bool(BULLET_RE.match(line) or NUMBERED_RE.match(line)
                or ETH_NUM_RE.match(line) or ETH_LETTER_RE.match(line))

def page_quality(text):
    non_space = [c for c in text if not c.isspace()]
    total = len(non_space)
    eth   = eth_count(text)
    return eth, (eth / total if total else 0.0)

# ── Post-OCR text cleaning ────────────────────────────────────────────────────
def clean_ocr_lines(text):
    out = []
    for raw in text.split("\n"):
        ln = raw.strip()
        if not ln:
            out.append(""); continue
        if ARTIFACT_RE.match(ln):
            continue
        eth   = eth_count(ln)
        total = len(ln)
        if eth >= MIN_ETH_LINE:
            out.append(raw)
        elif eth > 0 and total <= 20:
            out.append(raw)
    result, blanks = [], 0
    for ln in out:
        if not ln.strip():
            blanks += 1
            if blanks <= 2: result.append(ln)
        else:
            blanks = 0; result.append(ln)
    return "\n".join(result)

def normalise_punctuation(text):
    text = text.replace("\\ብ", "ብ").replace("\\", "")
    text = re.sub(r"\|+", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text

def join_lines(lines):
    """Join display-wrapped continuation lines; output one complete sentence per line."""
    result, buf = [], ""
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
    final, prev_blank = [], False
    for ln in result:
        blank = not ln.strip()
        if blank and prev_blank:
            continue
        final.append(ln)
        prev_blank = blank
    return "\n".join(final).strip()

def post_process_ocr(raw):
    text = normalise_punctuation(raw)
    text = clean_ocr_lines(text)
    text = join_lines(text.split("\n"))
    return text

# ── Image preprocessing ───────────────────────────────────────────────────────
def preprocess_for_ocr(img_bgr):
    """
    Magnifier pipeline for Tesseract accuracy:
    grayscale → 2× Lanczos upscale → bilateral denoise → unsharp mask → adaptive threshold
    Handles similar-looking Ethiopic letters (ዕ vs ፅ, ሀ vs ሃ, etc.)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = cv2.resize(gray, (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
                      interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=3)
    gray = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    gray = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 15, 8)
    return gray

# ── Column detection & OCR ────────────────────────────────────────────────────
def detect_columns(gray, min_col_px=80, gap_thresh=0.97):
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    wr = np.sum(binary == 255, axis=0) / h
    k  = max(3, int(w * 0.01))
    wr = np.convolve(wr, np.ones(k)/k, mode="same")
    is_gap = wr >= gap_thresh
    cols, in_text, x0 = [], False, 0
    for x in range(w):
        if not is_gap[x] and not in_text: x0, in_text = x, True
        elif is_gap[x] and in_text:
            if x - x0 >= min_col_px: cols.append((x0, x))
            in_text = False
    if in_text and w - x0 >= min_col_px: cols.append((x0, w))
    return cols

def ocr_image(img_bgr, tmp_path):
    processed = preprocess_for_ocr(img_bgr)
    cv2.imwrite(tmp_path, processed)
    r = subprocess.run(
        ["tesseract", tmp_path, "stdout", "-l", LANG,
         "--psm", "6", "--oem", "1", "--tessdata-dir", TESSDATA],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip()

def ocr_page_columns(page, tmp_dir):
    mat = fitz.Matrix(DPI/72, DPI/72)
    pix = page.get_pixmap(matrix=mat)
    img  = cv2.imdecode(np.frombuffer(pix.tobytes("png"), np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    halves = ([(0, w//2, "L"),(w//2, w, "R")] if w/h > 1.5 else [(0, w, "")])
    col_count, col_texts = 0, []
    for hx1, hx2, side in halves:
        sg, si = gray[:, hx1:hx2], img[:, hx1:hx2]
        seg_w  = si.shape[1]
        cols   = detect_columns(sg) or [(0, seg_w)]
        col_count += len(cols)
        for ci, (cx1, cx2) in enumerate(cols, 1):
            px1 = max(0, cx1 - COLUMN_PADDING)
            px2 = min(seg_w, cx2 + COLUMN_PADDING)
            label = f"{side}col{ci}" if side else f"col{ci}"
            tmp   = os.path.join(tmp_dir, f"_ocr_{label}.png")
            col_texts.append(post_process_ocr(ocr_image(si[:, px1:px2], tmp)))
    return col_count, "\n\n".join(t for t in col_texts if t)

# ── Text-based structured extraction ─────────────────────────────────────────
def extract_page_structured(page):
    blocks = page.get_text("dict", flags=0).get("blocks", [])
    all_sizes = [
        s["size"] for b in blocks if b.get("type") == 0
        for ln in b.get("lines", [])
        for s in ln.get("spans", []) if s.get("text","").strip()
    ]
    body = statistics.median(all_sizes) if all_sizes else 12.0
    block_outputs = []
    for block in blocks:
        if block.get("type") != 0: continue
        raw_lines = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_sizes = [s["size"] for s in spans if s.get("text","").strip()]
            if not line_sizes: continue
            max_size = max(line_sizes)
            parts = []
            for span in spans:
                t = span.get("text","")
                if not t.strip(): parts.append(t); continue
                is_bold = bool(span.get("flags",0) & FLAGS_BOLD)
                if is_bold and max_size <= body * 1.3:
                    parts.append(f"**{t.strip()}**")
                else:
                    parts.append(t)
            line_text = "".join(parts).strip()
            if not line_text: continue
            if max_size > body * 1.8:
                line_text = "# " + line_text.lstrip("# ").strip()
            elif max_size > body * 1.3:
                line_text = "## " + line_text.lstrip("# ").strip()
            raw_lines.append(line_text)
        if raw_lines:
            joined = join_lines(raw_lines)
            if joined.strip(): block_outputs.append(joined)
    return "\n\n".join(block_outputs)


# ── PDF 1: text-based ─────────────────────────────────────────────────────────
print("Extracting text-based PDF (instant)...")
doc = fitz.open(PDF_TEXT)
with open(OUT_TEXT, "w", encoding="utf-8") as f:
    f.write("=" * 70 + "\n")
    f.write("PDF: doksa-13.pdf\n")
    f.write(f"PATH: {PDF_TEXT}\n")
    f.write("TYPE: Text-based | PyMuPDF | Heading/Bold/List | Line joining\n")
    f.write(f"PAGES: {len(doc)}\n")
    f.write("=" * 70 + "\n\n")
    for i, page in enumerate(doc, 1):
        text = extract_page_structured(page)
        ec, ratio = page_quality(text)
        if ec >= MIN_ETH_PAGE and ratio >= MIN_ETH_RATIO:
            f.write(f"{'─'*70}\n  Page {i}  |  {ec:,} Ethiopic chars  |  ratio: {ratio:.0%}\n{'─'*70}\n\n")
            f.write(text)
            f.write("\n\n")
        else:
            f.write(f"{'─'*70}\n  Page {i}  |  SKIPPED (low quality: {ec} chars, {ratio:.0%} Ethiopic)\n{'─'*70}\n\n")
doc.close()
total_ec = eth_count(open(OUT_TEXT, encoding="utf-8").read())
print(f"  Done → {OUT_TEXT}  |  {total_ec:,} Ethiopic chars")


# ── PDF 2: scanned ────────────────────────────────────────────────────────────
print()
print("Extracting scanned PDF (magnifier OCR + column-aware + line joining)...")
doc     = fitz.open(PDF_SCANNED)
n_pages = len(doc)
tmp_dir = tempfile.mkdtemp(prefix="eth_ocr_")
try:
    with open(OUT_SCANNED, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("PDF: #ረመፅ 1ይ ሕታም.pdf\n")
        f.write(f"PATH: {PDF_SCANNED}\n")
        f.write("TYPE: Scanned | 2× upscale + denoise + sharpen + adaptive threshold\n")
        f.write("      Column-aware Tesseract (--oem 1 LSTM) | Line joining\n")
        f.write(f"PAGES: {n_pages}\n")
        f.write("=" * 70 + "\n\n")
        for i, page in enumerate(doc, 1):
            print(f"  Page {i}/{n_pages} ...", flush=True)
            col_count, text = ocr_page_columns(page, tmp_dir)
            ec, ratio = page_quality(text)
            if ec >= MIN_ETH_PAGE and ratio >= MIN_ETH_RATIO:
                f.write(f"{'─'*70}\n  Page {i}  |  Cols: {col_count}  |  {ec:,} chars  |  {ratio:.0%} Ethiopic\n{'─'*70}\n\n")
                f.write(text)
                f.write("\n\n")
            else:
                f.write(f"{'─'*70}\n  Page {i}  |  SKIPPED (low quality: {ec} chars, {ratio:.0%} Ethiopic)\n{'─'*70}\n\n")
    total_ec2 = eth_count(open(OUT_SCANNED, encoding="utf-8").read())
    print(f"  Done → {OUT_SCANNED}  |  {total_ec2:,} Ethiopic chars")
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    doc.close()

print("\nBoth files saved to logs/")
