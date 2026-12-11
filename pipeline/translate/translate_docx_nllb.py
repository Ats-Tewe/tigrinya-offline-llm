#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/translate_docx_nllb.py

Extract text from ALL English .docx files, clean it, and translate to
Tigrinya or Amharic using NLLB-200.

Pipeline per file:
  1. Extract paragraphs and table cells using python-docx
     (falls back to lxml recover mode for large files with oversized XML attributes)
  2. Clean: remove citations [1], URLs, page numbers, figure captions
  3. Split paragraphs into sentences
  4. Translate batches with NLLB-200
  5. Save per-file .txt + append to combined parallel TSV

Checkpoint: completed files are skipped on restart. For large files,
progress within the file is saved after every batch.

Required packages (install once):
    pip install python-docx transformers sentencepiece protobuf tqdm lxml

Input  : data/Translated/*.docx
Outputs (Tigrinya, default):
    data/cleaned/final/tigrinya/English_Documents_synthetic/Translated_<name>.txt
    data/parallel/EN_TI_Documents.tsv
Outputs (Amharic, --target amharic):
    data/cleaned/final/amharic/English_Documents_synthetic/Translated_<name>.txt
    data/parallel/EN_AM_Documents.tsv

Usage:
    # Translate to Tigrinya (default):
    python scripts\\translate_docx_nllb.py --dry-run
    python scripts\\translate_docx_nllb.py

    # Translate to Amharic:
    python scripts\\translate_docx_nllb.py --target amharic --dry-run
    python scripts\\translate_docx_nllb.py --target amharic

    # Higher quality model:
    python scripts\\translate_docx_nllb.py --model 3.3B

    # Reduce batch size if out-of-memory:
    python scripts\\translate_docx_nllb.py --batch-size 16
"""

import argparse
import json
import logging
import os
import re
import sys
import io
import time
import warnings
from pathlib import Path

# ── Suppress noisy but harmless warnings ──────────────────────────────────────
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
warnings.filterwarnings("ignore", message=".*Redirects.*")
warnings.filterwarnings("ignore", message=".*cpp extensions.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(r"F:\Amharic - Tigrigna Project")
DOC_DIR = ROOT / "data/Translated"

MODEL_IDS = {
    "600M": "facebook/nllb-200-distilled-600M",
    "1.3B": "facebook/nllb-200-distilled-1.3B",
    "3.3B": "facebook/nllb-200-3.3B",
}

SRC_LANG = "eng_Latn"

# Target-language config (resolved at runtime via --target argument)
TARGET_CFG = {
    "tigrinya": {
        "lang_code": "tir_Ethi",
        "out_dir":   ROOT / "data/cleaned/final/tigrinya/English_Documents_synthetic",
        "tsv":       ROOT / "data/parallel/EN_TI_Documents.tsv",
        "col_name":  "tigrinya",
        "label":     "TI",
    },
    "amharic": {
        "lang_code": "amh_Ethi",
        "out_dir":   ROOT / "data/cleaned/final/amharic/English_Documents_synthetic",
        "tsv":       ROOT / "data/parallel/EN_AM_Documents.tsv",
        "col_name":  "amharic",
        "label":     "AM",
    },
}


# ── Text extraction ────────────────────────────────────────────────────────────

def extract_text_blocks(docx_path: Path) -> list[str]:
    """
    Extract all text from a .docx file: paragraphs and table cells.
    Falls back to lxml recover mode for files that exceed Python's XML parser
    limit (e.g. large files with base64-encoded embedded images).
    Returns a flat list of non-empty text strings.
    """
    # ── Primary: python-docx ──────────────────────────────────────────────────
    try:
        from docx import Document
        doc  = Document(str(docx_path))
        seen = set()
        blocks: list[str] = []

        def _add(text: str) -> None:
            text = text.strip()
            if text and text not in seen:
                seen.add(text)
                blocks.append(text)

        for para in doc.paragraphs:
            _add(para.text)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    _add(cell.text)
        return blocks

    except Exception as e:
        if not ("AttValue" in str(e) or "too long" in str(e).lower()):
            raise  # unexpected error — re-raise

    # ── Fallback: lxml with recover=True (handles oversized XML attributes) ───
    import zipfile
    from lxml import etree
    print(f"  [lxml fallback] python-docx XML limit exceeded; using lxml recover mode …")
    W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(docx_path) as z:
        xml_bytes = z.read("word/document.xml")
    parser = etree.XMLParser(recover=True, huge_tree=True)
    root   = etree.fromstring(xml_bytes, parser)
    seen   = set()
    blocks = []
    for para in root.iter(f"{{{W}}}p"):
        text = " ".join(t.text or "" for t in para.iter(f"{{{W}}}t")).strip()
        if text and text not in seen:
            seen.add(text)
            blocks.append(text)
    return blocks


# ── Text cleaning ──────────────────────────────────────────────────────────────

_CITATION   = re.compile(r'\[\d+(?:[,\-–]\d+)*\]')          # [1], [2,3], [4-6]
_URL        = re.compile(r'https?://\S+|www\.\S+|doi:\S+')   # URLs and DOIs
_FIG_CAP    = re.compile(                                     # Figure/Table captions
    r'^(?:Figure|Fig\.|Table|Box|Map|Chart|Annex|Appendix)\s*\d+', re.IGNORECASE)
_SECTION_NO = re.compile(r'^\d+(?:\.\d+)*\.?\s+')            # "1.", "1.2", "2.3.1"
_PAGE_NO    = re.compile(r'^\s*\d{1,4}\s*$')                 # standalone page numbers
_HEADER_LIKE = re.compile(r'^[A-Z\s\d\-–:]{6,60}$')          # ALL-CAPS headings


def _alpha_ratio(text: str) -> float:
    ns = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in ns) / max(len(ns), 1)


def clean_block(text: str) -> str | None:
    """Clean one text block. Return None to discard entirely."""
    # Remove citation markers and URLs
    text = _CITATION.sub('', text)
    text = _URL.sub('', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Drop page numbers, figure captions, section number-only lines
    if _PAGE_NO.match(text):
        return None
    if _FIG_CAP.match(text):
        return None

    # Strip leading section numbers
    text = _SECTION_NO.sub('', text).strip()

    # Drop very short lines and low-alphabetic-content lines (tables with numbers, etc.)
    if len(text) < 20:
        return None
    if _alpha_ratio(text) < 0.45:
        return None

    return text


# ── Sentence splitting ────────────────────────────────────────────────────────

# Split at sentence-ending punctuation followed by a space and uppercase letter.
# Simple but effective for formal English documents.
_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z\"\(])')

# Common abbreviations — if a "sentence" ends with one of these, don't split
_ABBREV_END = re.compile(
    r'\b(?:Mr|Mrs|Ms|Dr|Prof|Rev|Gen|Col|Lt|vs|etc|cf|'
    r'e\.g|i\.e|al|Vol|No|pp|ed|eds|'
    r'Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec|'
    r'U\.S|U\.K|U\.N|E\.U|A\.U|HRW|AI|NGO|UN|OHCHR)$',
    re.IGNORECASE,
)


def split_sentences(text: str, min_len: int = 15) -> list[str]:
    """Split a paragraph into sentences."""
    raw = _SENT_SPLIT.split(text)
    merged: list[str] = []
    buf = ''
    for part in raw:
        if buf:
            last_token = buf.rstrip('.').rsplit(' ', 1)[-1]
            if _ABBREV_END.search(last_token):
                buf = buf + ' ' + part
                continue
        buf = (buf + ' ' + part).strip() if buf else part.strip()
        merged.append(buf)
        buf = ''
    if buf.strip():
        merged.append(buf.strip())
    return [s for s in merged if len(s) >= min_len]


# ── Per-file checkpoint ───────────────────────────────────────────────────────

def _ckpt_file(docx_path: Path, out_dir: Path) -> Path:
    return out_dir / f".ckpt_{docx_path.stem}.json"


def load_file_ckpt(docx_path: Path, out_dir: Path) -> dict:
    p = _ckpt_file(docx_path, out_dir)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def save_file_ckpt(docx_path: Path, data: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _ckpt_file(docx_path, out_dir).write_text(
        json.dumps(data, ensure_ascii=False), encoding='utf-8'
    )


def delete_file_ckpt(docx_path: Path, out_dir: Path) -> None:
    p = _ckpt_file(docx_path, out_dir)
    if p.exists():
        p.unlink()


# ── Main ──────────────────────────────────────────────────────────────────────

def main(model_key: str, batch_size: int, dry_run: bool, target: str) -> None:

    cfg      = TARGET_CFG[target]
    TGT_LANG = cfg["lang_code"]
    OUT_DIR  = cfg["out_dir"]
    PAR_FILE = cfg["tsv"]
    label    = cfg["label"]
    col_name = cfg["col_name"]

    docx_files = sorted(DOC_DIR.glob("*.docx"))
    if not docx_files:
        print(f"[ERROR] No .docx files found in {DOC_DIR}")
        return

    print(f"Files   : {len(docx_files)} .docx files in {DOC_DIR}")
    print(f"Target  : {target} ({TGT_LANG})")
    print(f"Output  : {OUT_DIR}")
    print(f"Model   : {MODEL_IDS[model_key]}")
    print(f"Batch   : {batch_size} sentences")
    print()

    # ── Dry-run: show extraction + translation sample from first file ─────────
    if dry_run:
        first = docx_files[0]
        print(f"[DRY RUN] File: {first.name}\n")
        blocks    = extract_text_blocks(first)
        sentences = []
        for b in blocks:
            c = clean_block(b)
            if c:
                sentences.extend(split_sentences(c))
            if len(sentences) >= 8:
                break

        sample = sentences[:5]
        print(f"  Extracted {len(blocks):,} blocks → showing first 5 sentences:\n")
        for i, s in enumerate(sample, 1):
            print(f"  [{i}] {s[:120]}")

        print(f"\n  Loading model to translate sample …")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device   = "cuda" if torch.cuda.is_available() else "cpu"
        dtype    = torch.float16 if device == "cuda" else torch.float32
        tok      = AutoTokenizer.from_pretrained(MODEL_IDS[model_key])
        mdl      = AutoModelForSeq2SeqLM.from_pretrained(
                       MODEL_IDS[model_key], dtype=dtype).to(device)
        mdl.eval()
        tgt_id   = tok.convert_tokens_to_ids(TGT_LANG)

        inp = tok(sample, return_tensors="pt", padding=True,
                  truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out = mdl.generate(**inp, forced_bos_token_id=tgt_id,
                               max_new_tokens=256, max_length=None, num_beams=1)
        tgts = tok.batch_decode(out, skip_special_tokens=True)

        print(f"\n  Sample translations (EN → {label}):\n")
        for src, tgt in zip(sample, tgts):
            print(f"  EN: {src[:110]}")
            print(f"  {label}: {tgt[:110]}")
            print()
        print("[DRY RUN complete — no files written]")
        return

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading NLLB model …")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device   = "cuda" if torch.cuda.is_available() else "cpu"
    dtype    = torch.float16 if device == "cuda" else torch.float32
    model_id = MODEL_IDS[model_key]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model     = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    tgt_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    if device == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**2
        print(f"GPU : {torch.cuda.get_device_name(0)}  ({vram:,.0f} MB VRAM)")
    print(f"Model loaded on {device.upper()}.\n")

    def translate_batch(texts: list[str]) -> list[str]:
        inp = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=512).to(device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                forced_bos_token_id=tgt_id,
                max_new_tokens=256,
                max_length=None,
                num_beams=1,              # greedy — 4x faster, fine for training data
                no_repeat_ngram_size=3,   # prevents repetition loops on long inputs
            )
        return tokenizer.batch_decode(out, skip_special_tokens=True)

    # ── Setup output ──────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAR_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not PAR_FILE.exists():
        PAR_FILE.write_text(f"english\t{col_name}\n", encoding="utf-8")

    total_files        = len(docx_files)
    total_sents_global = 0
    t_global           = time.time()

    # ── Process each file ─────────────────────────────────────────────────────
    for file_idx, docx_path in enumerate(docx_files, 1):
        out_path = OUT_DIR / f"Translated_{docx_path.stem}.txt"

        # Skip already-completed files
        if out_path.exists():
            n = sum(1 for l in out_path.read_text(encoding='utf-8').splitlines() if l.strip())
            print(f"[{file_idx:>2}/{total_files}] SKIP (done): {docx_path.name}  ({n:,} lines)")
            continue

        print(f"\n[{file_idx:>2}/{total_files}] {docx_path.name}")

        # ── Extract and clean ─────────────────────────────────────────────────
        t0 = time.time()
        try:
            blocks = extract_text_blocks(docx_path)
        except Exception as e:
            print(f"  [ERROR] Cannot read file: {e}")
            continue

        sentences: list[str] = []
        for b in blocks:
            c = clean_block(b)
            if c:
                sentences.extend(split_sentences(c))

        extract_sec = time.time() - t0
        print(f"  Extracted {len(blocks):,} blocks → {len(sentences):,} sentences  ({extract_sec:.1f}s)")

        if not sentences:
            print("  [SKIP] No usable sentences after cleaning.")
            out_path.write_text("", encoding='utf-8')
            continue

        # ── Resume within-file if checkpoint exists ───────────────────────────
        ckpt      = load_file_ckpt(docx_path, OUT_DIR)
        done_tgts = ckpt.get("translations", [])
        done      = len(done_tgts)
        pending   = sentences[done:]

        if done > 0:
            print(f"  Resuming from sentence {done:,} / {len(sentences):,}")

        # ── Translate ─────────────────────────────────────────────────────────
        try:
            from tqdm import tqdm as _tqdm
            pbar = _tqdm(total=len(pending), desc="  Translating",
                         unit="sent", leave=False)
        except ImportError:
            pbar = None

        t1 = time.time()
        for b_start in range(0, len(pending), batch_size):
            batch = pending[b_start : b_start + batch_size]
            try:
                tgts = translate_batch(batch)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n  [OOM] Re-run with: --batch-size {batch_size // 2}")
                raise

            done_tgts.extend(tgts)
            save_file_ckpt(docx_path, {"translations": done_tgts}, OUT_DIR)
            if pbar:
                pbar.update(len(batch))

        if pbar:
            pbar.close()

        elapsed = time.time() - t1
        spm     = len(sentences) / max(elapsed, 1)
        print(f"  Translated {len(sentences):,} sentences in "
              f"{elapsed/60:.1f} min  ({spm:.0f} sent/min)")

        # ── Write outputs ─────────────────────────────────────────────────────
        out_path.write_text("\n".join(done_tgts) + "\n", encoding="utf-8")

        with PAR_FILE.open("a", encoding="utf-8") as f:
            for src, tgt in zip(sentences, done_tgts):
                f.write(src.replace("\t", " ") + "\t" + tgt + "\n")

        delete_file_ckpt(docx_path, OUT_DIR)
        total_sents_global += len(sentences)
        print(f"  Saved → {out_path.name}")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_elapsed = time.time() - t_global
    completed = sum(1 for f in docx_files
                    if (OUT_DIR / f"Translated_{f.stem}.txt").exists())

    print(f"\n{'='*60}")
    print(f"  Completed      : {completed} / {total_files} files")
    print(f"  Total sentences: {total_sents_global:,}")
    print(f"  Total time     : {total_elapsed/60:.1f} min")
    print(f"  {target.capitalize()} files → {OUT_DIR}")
    print(f"  Parallel TSV         → {PAR_FILE}")
    print()
    print("  NOTE: This is synthetic (machine-translated) data.")
    print("        Label it as such in your thesis and exclude from the test set.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Translate English .docx files → Tigrinya or Amharic via NLLB-200"
    )
    ap.add_argument("--target", choices=list(TARGET_CFG), default="tigrinya",
                    help="Target language (default: tigrinya)")
    ap.add_argument("--model", choices=list(MODEL_IDS), default="1.3B",
                    help="NLLB model size (default: 1.3B)")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="Sentences per GPU batch (default: 32; use 16 if OOM)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Show extraction + translation sample; write nothing")
    args = ap.parse_args()
    main(args.model, args.batch_size, args.dry_run, args.target)
