#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/extract_clean_translate_chilot.py

Three-phase pipeline for Chilot PDFs:

  Phase 1 – Extract & clean text from every PDF (PyMuPDF + Tesseract OCR fallback)
  Phase 2 – Translate via NLLB-200: Amharic→Tigrinya and English→Tigrinya
  Phase 3 – Write parallel TSV corpora

Layout rules:
  Tigray_Nrs_Laws    left col = Tigrinya → save to final/tigrinya/Chilot_Laws/  (NO translation)
  all other folders  per-page detection:
      two-column Ethiopic+Latin → left col (Amharic)  → translate amh→tir
      single-col Ethiopic       → full page (Amharic)  → translate amh→tir
      single-col Latin/English  → full page (English)  → translate eng→tir
  Scanned pages: OCR via Tesseract (amh / tir / eng), then same logic above.

Usage:
    python scripts\\extract_clean_translate_chilot.py --dry-run
    python scripts\\extract_clean_translate_chilot.py --phase 1        # extract only
    python scripts\\extract_clean_translate_chilot.py --phase 2        # translate only
    python scripts\\extract_clean_translate_chilot.py                  # all phases
    python scripts\\extract_clean_translate_chilot.py --batch-size 8   # smaller GPU batches
"""

import argparse
import io
import json
import logging
import os
import re
import sys
import time
import warnings
from pathlib import Path
from collections import defaultdict

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TORCH_DISTRIBUTED_DISABLE_INIT", "1")
warnings.filterwarnings("ignore", message=".*Redirects.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(r"F:\Amharic - Tigrigna Project")

# ── Paths ──────────────────────────────────────────────────────────────────────
CHILOT_DIR   = ROOT / "data/raw/books/Chilot"
AM_OUT       = ROOT / "data/cleaned/final/amharic/Chilot"
TI_LAWS_OUT  = ROOT / "data/cleaned/final/tigrinya/Chilot_Laws"
TI_SYN_OUT   = ROOT / "data/cleaned/final/tigrinya/Chilot_synthetic"
PAR_DIR      = ROOT / "data/parallel"
AM_TI_TSV    = PAR_DIR / "AM_TI_Chilot.tsv"
EN_TI_TSV    = PAR_DIR / "EN_TI_Chilot.tsv"
EXTRACT_CKPT = CHILOT_DIR / ".ckpt_extract.json"
TRANS_CKPT   = CHILOT_DIR / ".ckpt_translate.json"
SKIPPED_LOG  = CHILOT_DIR / "skipped.txt"

# Folders known to contain Tigrinya on the left column
TIGRINYA_FOLDERS = {"Tigray_Nrs_Laws"}

MODEL_ID = "facebook/nllb-200-distilled-1.3B"

# Noise patterns to strip from extracted text
_WATERMARK_RE = re.compile(
    r"Abrham\s+Yohanes|chilot\.me|https?://chilot|"
    r"Negarit\s+G\.\s*P\.O\.Box|nU¶T\s+Uz¤È|ÃNÇ\s+êU|Unit\s+Price",
    re.IGNORECASE,
)
_PAGE_NUM_RE  = re.compile(r"^\s*\d{1,6}\s*$")
_HEADER_RE    = re.compile(
    r"Federal\s+Negarit\s+Gazette|ፌደራል\s+ነጋሪት\s+ጋዜጣ|"
    r"FEDERAL\s+NEGARIT\s+GAZETTE",
    re.IGNORECASE,
)


# ── Language / script helpers ──────────────────────────────────────────────────

def detect_script(text: str) -> str:
    """Return 'ethiopic', 'english', or 'unknown'."""
    chars = [c for c in text if c.isalpha()]
    if not chars:
        return "unknown"
    ethiopic = sum(1 for c in chars if "ሀ" <= c <= "፿")
    ratio = ethiopic / len(chars)
    if ratio > 0.45:
        return "ethiopic"
    if ratio < 0.10:
        return "english"
    return "mixed"   # treat mixed as Amharic — Ethiopic dominates meaningful content


def script_to_lang(script: str, is_tigray_folder: bool) -> str:
    if is_tigray_folder:
        return "tigrinya"
    if script in ("ethiopic", "mixed"):
        return "amharic"
    if script == "english":
        return "english"
    return "unknown"


# ── Text cleaning ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _WATERMARK_RE.search(line):
            continue
        if _PAGE_NUM_RE.match(line):
            continue
        if _HEADER_RE.search(line) and len(line) < 80:
            continue
        if len(line) < 8:
            continue
        lines.append(line)
    return "\n".join(lines)


# ── Layout detection ───────────────────────────────────────────────────────────

def get_layout(page) -> tuple[bool, str]:
    """
    Detect page layout using text-block bounding boxes, which are reliable
    even when font encoding is wrong (coordinates are always correct).

    Key insight:
      - Single-column: blocks span left→right across the page centre.
      - Two-column:    blocks sit fully in the left half OR fully in the
                       right half — almost none cross the centre line.
      - Three-column:  same logic; we take the leftmost column.

    Returns (crop_left, script) where
      crop_left = True  → take the left half of the page for OCR
      script ∈ {ethiopic, english, mixed, scanned}
    """
    try:
        # blocks: (x0, y0, x1, y1, text, block_no, block_type)
        # block_type 0 = text, 1 = image
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    except Exception:
        return False, "scanned"

    if not blocks:
        return False, "scanned"

    mid  = page.rect.width / 2
    pad  = page.rect.width * 0.08   # 8% tolerance around the centre line

    # Blocks whose bounding box crosses the centre → single-column evidence
    spanning   = [b for b in blocks if b[0] < mid - pad and b[2] > mid + pad]
    left_only  = [b for b in blocks if b[2] <= mid + pad]
    right_only = [b for b in blocks if b[0] >= mid - pad]

    # Two-column (or three-column): very few blocks span the centre,
    # and there are blocks on BOTH sides.
    two_col = (
        len(spanning) < len(blocks) * 0.10
        and len(left_only) > 0
        and len(right_only) > 0
    )

    script = detect_script(" ".join(b[4] for b in blocks))
    return two_col, script


# ── Language detection (Amharic vs Tigrinya) ───────────────────────────────────

def detect_ethiopic_lang(text: str, folder: str) -> str:
    """
    Distinguish Tigrinya from Amharic in Ethiopic-script text.
    Uses folder name as primary signal; langdetect as best-effort fallback.
    Returns 'tigrinya' or 'amharic'.
    """
    if folder in TIGRINYA_FOLDERS:
        return "tigrinya"
    try:
        from langdetect import detect
        lang = detect(text[:2000])   # sample first 2000 chars
        if lang == "ti":
            return "tigrinya"
    except Exception:
        pass
    return "amharic"


# ── OCR ────────────────────────────────────────────────────────────────────────

def _ocr_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


_OCR_OK = _ocr_available()


def ocr_page(page, tess_lang: str, crop_left: bool) -> str:
    """
    Render page via PyMuPDF at 300 DPI, optionally crop to left half,
    then OCR with Tesseract. Bypasses font encoding issues completely.
    """
    if not _OCR_OK:
        return ""
    try:
        import pymupdf
        import pytesseract
        from PIL import Image

        mat = pymupdf.Matrix(300 / 72, 300 / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        if crop_left:
            w, h = img.size
            img  = img.crop((0, 0, w // 2, h))

        text = pytesseract.image_to_string(img, lang=tess_lang, config="--psm 6")
        return clean_text(text)
    except Exception as e:
        print(f"      [OCR ERROR] {e}")
        return ""


def tess_lang_for(folder: str) -> str:
    # Known Tigrinya folders → tir only
    # All others → amh+tir so Tesseract handles both Amharic and Tigrinya correctly
    return "tir" if folder in TIGRINYA_FOLDERS else "amh+tir"


# ── Phase 1: Extract all PDFs ──────────────────────────────────────────────────

def load_ckpt(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_ckpt(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def phase1_extract(dry_run: bool, limit: int = 0) -> None:
    import pymupdf

    ckpt     = load_ckpt(EXTRACT_CKPT)
    skipped  = []
    stats    = defaultdict(int)

    all_pdfs = sorted(CHILOT_DIR.rglob("*.pdf"))
    if limit:
        all_pdfs = all_pdfs[:limit]
        print(f"Phase 1 — extracting {limit} PDFs (test mode)\n")
    else:
        print(f"Phase 1 — extracting {len(all_pdfs)} PDFs\n")

    for idx, pdf_path in enumerate(all_pdfs, 1):
        rel       = str(pdf_path.relative_to(CHILOT_DIR))
        folder    = pdf_path.parent.name
        is_tigray = (folder in TIGRINYA_FOLDERS)

        if rel in ckpt and ckpt[rel].get("done"):
            print(f"  [{idx:>3}/{len(all_pdfs)}] SKIP (done): {rel}")
            continue

        print(f"  [{idx:>3}/{len(all_pdfs)}] {rel}")

        if dry_run:
            print(f"         → [DRY RUN]")
            continue

        # ── Open PDF ─────────────────────────────────────────────────────────
        page_texts  : list[str] = []
        page_langs  : list[str] = []
        scanned_n   = 0

        try:
            doc    = pymupdf.open(str(pdf_path))
            tl     = tess_lang_for(folder)
            n_pages = len(doc)
            print(f"      pages: {n_pages}", flush=True)

            for page in doc:
                pg_num = page.number + 1
                print(f"      page {pg_num}/{n_pages} ...", end="\r", flush=True)

                crop_left, script = get_layout(page)

                if script == "scanned":
                    # True image page — OCR directly
                    scanned_n += 1
                    print(f"      page {pg_num}/{n_pages} [scanned → OCR]    ", end="\r", flush=True)
                    text = ocr_page(page, tl, crop_left)
                    if not text.strip():
                        continue
                    script = detect_script(text)

                elif script in ("ethiopic", "mixed"):
                    # Text layer has wrong font encoding → always OCR
                    layout = "two-col" if crop_left else "single"
                    print(f"      page {pg_num}/{n_pages} [{layout} → OCR]      ", end="\r", flush=True)
                    text = ocr_page(page, tl, crop_left)
                    if not text.strip():
                        continue

                else:
                    # English — text extraction is reliable for Latin fonts
                    import pymupdf as _mupdf
                    layout = "two-col" if crop_left else "single"
                    print(f"      page {pg_num}/{n_pages} [{layout} → text]     ", end="\r", flush=True)
                    if crop_left:
                        clip = _mupdf.Rect(0, 0, page.rect.width / 2, page.rect.height)
                        text = clean_text(page.get_text("text", clip=clip))
                    else:
                        text = clean_text(page.get_text("text"))
                    if not text.strip():
                        continue

                # Determine language from script + folder + langdetect
                if script == "english":
                    lang = "english"
                else:
                    lang = detect_ethiopic_lang(text, folder)

                if text.strip():
                    page_texts.append(text)
                    page_langs.append(lang)

            print()  # newline after the \r progress line
            doc.close()
        except Exception as e:
            print(f"      [ERROR] {e}")
            skipped.append(f"{rel}: {e}")
            ckpt[rel] = {"done": False, "error": str(e)}
            save_ckpt(EXTRACT_CKPT, ckpt)
            continue

        if not page_texts:
            print(f"      [EMPTY] no usable text extracted")
            skipped.append(f"{rel}: no usable text")
            ckpt[rel] = {"done": True, "lang": "empty", "out": None}
            save_ckpt(EXTRACT_CKPT, ckpt)
            continue

        # Majority language wins
        lang_counts = defaultdict(int)
        for l in page_langs:
            lang_counts[l] += 1
        doc_lang = max(lang_counts, key=lang_counts.get)

        full_text = "\n\n".join(page_texts)

        # ── Choose output directory ───────────────────────────────────────────
        if doc_lang == "tigrinya":
            out_dir = TI_LAWS_OUT / folder
        elif doc_lang == "amharic":
            out_dir = AM_OUT / folder
        else:  # english or mixed
            out_dir = AM_OUT / ("English_" + folder)

        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / (pdf_path.stem + ".txt")
        out_file.write_text(full_text, encoding="utf-8")

        n_lines = full_text.count("\n") + 1
        print(f"      [{doc_lang}] {n_lines} lines, {scanned_n} scanned pages → {out_file.relative_to(ROOT)}")
        stats[doc_lang] += 1

        ckpt[rel] = {
            "done": True,
            "lang": doc_lang,
            "out":  str(out_file),
            "scanned_pages": scanned_n,
        }
        save_ckpt(EXTRACT_CKPT, ckpt)

    # ── Write skipped log ─────────────────────────────────────────────────────
    if skipped:
        SKIPPED_LOG.write_text("\n".join(skipped) + "\n", encoding="utf-8")
        print(f"\n  {len(skipped)} PDFs skipped → {SKIPPED_LOG}")

    print(f"\nPhase 1 complete:")
    for lang, n in sorted(stats.items()):
        print(f"  {lang:12s}: {n} PDFs")


# ── Phase 2: Translate ─────────────────────────────────────────────────────────

def _load_nllb(src_lang: str, tgt_lang: str = "tir_Ethi"):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"  Loading NLLB ({src_lang} → {tgt_lang}) …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32

    tok   = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    tgt_id = tok.convert_tokens_to_ids(tgt_lang)

    if device == "cuda":
        mb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
        print(f"  GPU: {torch.cuda.get_device_name(0)}  ({mb:,.0f} MB)\n")

    def translate(texts: list[str], batch_size: int) -> list[str]:
        results = []
        for b in range(0, len(texts), batch_size):
            chunk = texts[b : b + batch_size]
            inp   = tok(chunk, return_tensors="pt", padding=True,
                        truncation=True, max_length=512).to(device)
            import torch as _torch
            with _torch.no_grad():
                out = model.generate(
                    **inp,
                    forced_bos_token_id=tgt_id,
                    max_new_tokens=256,
                    max_length=None,
                    num_beams=1,
                    no_repeat_ngram_size=3,
                )
            results.extend(tok.batch_decode(out, skip_special_tokens=True))
        return results

    return translate


def split_into_sentences(text: str, lang: str) -> list[str]:
    """Split a document into translation-sized sentences."""
    if lang in ("amharic", "tigrinya"):
        # Ethiopic full stop (።), semicolon (፤)
        parts = re.split(r"(?<=[።፤])\s*", text)
    else:
        # Latin — split on sentence-ending punctuation
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Zሀ-፿])", text)

    sentences = [s.strip() for s in parts if len(s.strip()) >= 10]
    return sentences


def phase2_translate(batch_size: int, dry_run: bool) -> None:
    extract_ckpt = load_ckpt(EXTRACT_CKPT)
    trans_ckpt   = load_ckpt(TRANS_CKPT)

    # Collect files to translate grouped by source language
    to_translate: dict[str, list[Path]] = defaultdict(list)
    for rel, info in extract_ckpt.items():
        if not info.get("done") or not info.get("out"):
            continue
        lang = info.get("lang", "unknown")
        if lang in ("tigrinya", "empty", "unknown"):
            continue  # Tigrinya already final; empty/unknown skip
        out_path = Path(info["out"])
        if not out_path.exists():
            continue
        if str(out_path) in trans_ckpt and trans_ckpt[str(out_path)].get("done"):
            continue
        to_translate[lang].append(out_path)

    total_files = sum(len(v) for v in to_translate.values())
    print(f"Phase 2 — translating {total_files} files")
    for lang, files in sorted(to_translate.items()):
        print(f"  {lang}: {len(files)} files")

    if dry_run:
        print("\n[DRY RUN] — no translation.")
        return

    # ── Translate each language group ─────────────────────────────────────────
    LANG_MAP = {
        "amharic": ("amh_Ethi", AM_TI_TSV),
        "english": ("eng_Latn", EN_TI_TSV),
        "mixed":   ("amh_Ethi", AM_TI_TSV),
    }

    for lang, files in sorted(to_translate.items()):
        if lang not in LANG_MAP:
            continue
        src_code, tsv_path = LANG_MAP[lang]
        translate = _load_nllb(src_code)

        # Prepare TSV
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        if not tsv_path.exists():
            tsv_path.write_text(
                ("amharic\ttigrinya\n" if lang != "english" else "english\ttigrinya\n"),
                encoding="utf-8",
            )

        for fi, src_file in enumerate(files, 1):
            print(f"\n  [{fi}/{len(files)}] [{lang}] {src_file.name}")

            text      = src_file.read_text(encoding="utf-8")
            sentences = split_into_sentences(text, lang)
            if not sentences:
                print("      [SKIP] no sentences after splitting")
                trans_ckpt[str(src_file)] = {"done": True, "ti": None}
                save_ckpt(TRANS_CKPT, trans_ckpt)
                continue

            print(f"      {len(sentences)} sentences …")
            t0          = time.time()
            translated  = translate(sentences, batch_size)
            elapsed     = time.time() - t0
            print(f"      done in {elapsed:.1f}s")

            # ── Save Tigrinya .txt ────────────────────────────────────────────
            # Mirror folder structure under Chilot_synthetic
            rel_to_am  = src_file.relative_to(AM_OUT) if src_file.is_relative_to(AM_OUT) else Path(src_file.name)
            ti_file    = TI_SYN_OUT / rel_to_am
            ti_file.parent.mkdir(parents=True, exist_ok=True)
            ti_file.write_text("\n".join(translated) + "\n", encoding="utf-8")
            print(f"      → {ti_file.relative_to(ROOT)}")

            # ── Append to TSV ─────────────────────────────────────────────────
            rows = "\n".join(f"{s}\t{t}" for s, t in zip(sentences, translated))
            with tsv_path.open("a", encoding="utf-8") as f:
                f.write(rows + "\n")

            trans_ckpt[str(src_file)] = {"done": True, "ti": str(ti_file)}
            save_ckpt(TRANS_CKPT, trans_ckpt)

        # Free GPU memory between language groups
        try:
            import torch, gc
            del translate
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    print("\nPhase 2 complete.")


# ── Phase 3: TSV summary ───────────────────────────────────────────────────────

def phase3_summary() -> None:
    print("\nPhase 3 — corpus summary")
    for tsv in [AM_TI_TSV, EN_TI_TSV]:
        if tsv.exists():
            lines = tsv.read_text(encoding="utf-8").splitlines()
            pairs = len(lines) - 1  # subtract header
            print(f"  {tsv.name}: {pairs:,} sentence pairs")
        else:
            print(f"  {tsv.name}: not created yet")

    print("\nOutput folders:")
    for d in [TI_LAWS_OUT, AM_OUT, TI_SYN_OUT]:
        if d.exists():
            n = sum(1 for _ in d.rglob("*.txt"))
            print(f"  {d.relative_to(ROOT)}: {n} .txt files")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract, clean, and translate Chilot PDFs"
    )
    ap.add_argument(
        "--phase", type=int, choices=[1, 2, 3],
        help="Run only this phase (default: all phases)"
    )
    ap.add_argument("--dry-run",    action="store_true", help="No files written")
    ap.add_argument("--limit",      type=int, default=0,
                    help="Process only the first N PDFs (0 = all). Use for testing.")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="NLLB GPU batch size (default 16; use 8 if out-of-memory)")
    args = ap.parse_args()

    try:
        import pymupdf  # noqa: F401
    except ImportError:
        print("[ERROR] pymupdf not installed. Run: pip install pymupdf")
        sys.exit(1)

    run_all = args.phase is None
    print("=== Chilot Extract-Clean-Translate Pipeline ===\n")

    if run_all or args.phase == 1:
        phase1_extract(dry_run=args.dry_run, limit=args.limit)

    if run_all or args.phase == 2:
        phase2_translate(batch_size=args.batch_size, dry_run=args.dry_run)

    if run_all or args.phase == 3:
        phase3_summary()


if __name__ == "__main__":
    main()
