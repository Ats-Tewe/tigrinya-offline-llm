#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/repair_repetitions.py

Detect and re-translate Tigrinya lines that contain repetition loops
caused by NLLB greedy decoding (num_beams=1 without no_repeat_ngram_size).

HOW IT WORKS
  1. Reads the parallel TSV (English/Amharic source + bad Tigrinya output)
  2. Detects rows where the Tigrinya column has repetition (any 4-word n-gram
     that appears more than 3 times in a row)
  3. Re-translates only those rows using no_repeat_ngram_size=3
  4. Writes a repaired TSV
  5. Scans each individual output .txt file and replaces the bad lines in-place

USAGE
  # Repair English→Tigrinya docs (run AFTER script 31 finishes all 30 files):
  python scripts\\repair_repetitions.py --mode docs --dry-run
  python scripts\\repair_repetitions.py --mode docs

  # Repair Amharic→Tigrinya Quran (run AFTER script 30 finishes):
  python scripts\\repair_repetitions.py --mode quran --dry-run
  python scripts\\repair_repetitions.py --mode quran

  # Reduce batch size if out-of-memory:
  python scripts\\repair_repetitions.py --mode docs --batch-size 8
"""

import argparse
import io
import logging
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

# ── Silence noisy warnings ─────────────────────────────────────────────────────
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TORCH_DISTRIBUTED_DISABLE_INIT", "1")
warnings.filterwarnings("ignore", message=".*Redirects are currently not supported.*")
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT     = Path(r"F:\Amharic - Tigrigna Project")
PAR_DIR  = ROOT / "data/parallel"
SYN_DIR  = ROOT / "data/cleaned/final/tigrinya"

# Quran paths
QURAN_SRC = ROOT / "data/cleaned/final/amharic/Bible_Scripture/Cleaned_Amharic_Quran.txt"
QURAN_TGT = SYN_DIR / "Bible_Scripture_synthetic/Translated_Tigrinya_Quran.txt"
QURAN_TSV = PAR_DIR / "Amharic_Tigrinya_Quran.tsv"

# English docs paths
DOCS_TGT_DIR = SYN_DIR / "English_Documents_synthetic"
DOCS_TSV     = PAR_DIR / "EN_TI_Documents.tsv"

MODEL_ID = "facebook/nllb-200-distilled-1.3B"


# ── Repetition detection ───────────────────────────────────────────────────────

def has_repetition(text: str, ngram: int = 4, max_repeats: int = 3) -> bool:
    """True if any n-gram of `ngram` words appears more than `max_repeats` times."""
    words = text.split()
    if len(words) < ngram * (max_repeats + 1):
        return False
    grams = [tuple(words[i : i + ngram]) for i in range(len(words) - ngram + 1)]
    return Counter(grams).most_common(1)[0][1] > max_repeats


# ── NLLB model (lazy load — only if bad lines exist) ──────────────────────────

def load_model(src_lang: str, tgt_lang: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"Loading {MODEL_ID} …")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    if device == "cuda":
        mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
        print(f"GPU: {torch.cuda.get_device_name(0)}  ({mb:,.0f} MB)")
    print(f"Model on {device.upper()}.\n")

    def translate(texts: list[str]) -> list[str]:
        inp = tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                forced_bos_token_id=tgt_id,
                max_new_tokens=256,
                max_length=None,
                num_beams=1,
                no_repeat_ngram_size=3,
            )
        return tokenizer.batch_decode(out, skip_special_tokens=True)

    return translate


# ── Shared repair core ─────────────────────────────────────────────────────────

def detect_and_retranslate(
    src_lines:  list[str],
    tgt_lines:  list[str],
    src_lang:   str,
    tgt_lang:   str,
    dry_run:    bool,
    batch_size: int,
) -> tuple[list[str], int]:
    """
    Find repetitive target lines, re-translate from source.
    Returns (fixed_tgt_lines, n_repaired).
    """
    bad_idx = [i for i, t in enumerate(tgt_lines) if has_repetition(t)]

    print(f"  Total pairs      : {len(tgt_lines):,}")
    print(f"  Repetitive lines : {len(bad_idx):,}")

    if not bad_idx:
        print("  No repetitive lines found.")
        return tgt_lines, 0

    print(f"\n  Sample bad lines (first 3 of {len(bad_idx)}):")
    for i in bad_idx[:3]:
        print(f"    [{i}] SRC: {src_lines[i][:90]}")
        print(f"          TGT: {tgt_lines[i][:110]} …")
        print()

    if dry_run:
        print("  [DRY RUN] — no files written.")
        return tgt_lines, 0

    translate = load_model(src_lang, tgt_lang)
    fixed = list(tgt_lines)

    for b_start in range(0, len(bad_idx), batch_size):
        chunk = bad_idx[b_start : b_start + batch_size]
        new   = translate([src_lines[i] for i in chunk])
        for i, t in zip(chunk, new):
            fixed[i] = t
        print(f"  Re-translated {min(b_start + batch_size, len(bad_idx))}/{len(bad_idx)} …")

    return fixed, len(bad_idx)


# ── Docs mode — uses EN_TI_Documents.tsv ──────────────────────────────────────

def repair_docs(dry_run: bool, batch_size: int) -> None:
    if not DOCS_TSV.exists():
        print(f"[ERROR] TSV not found: {DOCS_TSV}")
        print("  Wait for script 31 to finish all 30 files, then run repair.")
        return

    # ── Read TSV ──────────────────────────────────────────────────────────────
    rows = DOCS_TSV.read_text(encoding="utf-8").splitlines()
    header = rows[0]
    pairs  = [r.split("\t", 1) for r in rows[1:] if "\t" in r]
    en_lines = [p[0] for p in pairs]
    ti_lines = [p[1] for p in pairs]

    print(f"TSV: {DOCS_TSV.name}  ({len(pairs):,} sentence pairs)\n")

    fixed_ti, n_repaired = detect_and_retranslate(
        en_lines, ti_lines, "eng_Latn", "tir_Ethi", dry_run, batch_size
    )
    if dry_run or n_repaired == 0:
        return

    # ── Build repair map: bad_ti_text → fixed_ti_text ────────────────────────
    # Used to do fast in-place replacement in each .txt file
    repair_map = {
        ti_lines[i]: fixed_ti[i]
        for i in range(len(ti_lines))
        if ti_lines[i] != fixed_ti[i]
    }

    # ── Update TSV ────────────────────────────────────────────────────────────
    new_rows = [header] + [f"{en}\t{ti}" for en, ti in zip(en_lines, fixed_ti)]
    DOCS_TSV.write_text("\n".join(new_rows) + "\n", encoding="utf-8")
    print(f"\nUpdated TSV → {DOCS_TSV}")

    # ── Update each individual .txt file ──────────────────────────────────────
    txt_files = sorted(DOCS_TGT_DIR.glob("Translated_*.txt"))
    print(f"Scanning {len(txt_files)} output files …")
    total_fixed_lines = 0
    for txt in txt_files:
        original = txt.read_text(encoding="utf-8").splitlines()
        updated  = [repair_map.get(line, line) for line in original]
        n = sum(1 for a, b in zip(original, updated) if a != b)
        if n:
            txt.write_text("\n".join(updated) + "\n", encoding="utf-8")
            print(f"  {txt.name}: {n} lines fixed")
            total_fixed_lines += n

    print(f"\nDone — {n_repaired} pairs re-translated, {total_fixed_lines} lines updated in .txt files.")


# ── Quran mode — uses aligned source + output files ───────────────────────────

def repair_quran(dry_run: bool, batch_size: int) -> None:
    if not QURAN_TGT.exists():
        print(f"[ERROR] Quran output not found: {QURAN_TGT}")
        print("  Wait for script 30 to finish, then run repair.")
        return
    if not QURAN_SRC.exists():
        print(f"[ERROR] Amharic source not found: {QURAN_SRC}")
        return

    src_all = QURAN_SRC.read_text(encoding="utf-8").splitlines()
    tgt_all = QURAN_TGT.read_text(encoding="utf-8").splitlines()

    # Only pair non-blank lines
    src_text = [l for l in src_all if l.strip()]
    tgt_text = [l for l in tgt_all if l.strip()]

    if len(src_text) != len(tgt_text):
        n = min(len(src_text), len(tgt_text))
        print(f"[WARNING] Line count mismatch ({len(src_text)} src vs {len(tgt_text)} tgt) — using first {n}")
        src_text, tgt_text = src_text[:n], tgt_text[:n]

    print(f"Quran: {QURAN_TGT.name}\n")
    fixed_text, n_repaired = detect_and_retranslate(
        src_text, tgt_text, "amh_Ethi", "tir_Ethi", dry_run, batch_size
    )
    if dry_run or n_repaired == 0:
        return

    # Build repair map for blank-line-preserving reconstruction
    repair_map = {
        tgt_text[i]: fixed_text[i]
        for i in range(len(tgt_text))
        if tgt_text[i] != fixed_text[i]
    }

    # Rebuild output file (preserve blank lines)
    new_tgt_all = [repair_map.get(l, l) for l in tgt_all]
    QURAN_TGT.write_text("\n".join(new_tgt_all).strip() + "\n", encoding="utf-8")
    print(f"Repaired Tigrinya file → {QURAN_TGT}")

    # Rebuild parallel TSV
    tsv_rows = ["amharic\ttigrinya"] + [
        f"{s}\t{t}" for s, t in zip(src_text, fixed_text)
    ]
    QURAN_TSV.write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")
    print(f"Repaired parallel TSV  → {QURAN_TSV}")
    print(f"\nDone — {n_repaired} lines re-translated.")


# ── Amharic-docs mode — uses EN_AM_Documents.tsv ─────────────────────────────

def repair_amharic_docs(dry_run: bool, batch_size: int) -> None:
    AM_DOCS_TSV     = PAR_DIR / "EN_AM_Documents.tsv"
    AM_DOCS_TGT_DIR = ROOT / "data/cleaned/final/amharic/English_Documents_synthetic"

    if not AM_DOCS_TSV.exists():
        print(f"[ERROR] TSV not found: {AM_DOCS_TSV}")
        print("  Wait for script 31 --target amharic to finish, then run repair.")
        return

    rows   = AM_DOCS_TSV.read_text(encoding="utf-8").splitlines()
    header = rows[0]
    pairs  = [r.split("\t", 1) for r in rows[1:] if "\t" in r]
    en_lines = [p[0] for p in pairs]
    am_lines = [p[1] for p in pairs]

    print(f"TSV: {AM_DOCS_TSV.name}  ({len(pairs):,} sentence pairs)\n")

    fixed_am, n_repaired = detect_and_retranslate(
        en_lines, am_lines, "eng_Latn", "amh_Ethi", dry_run, batch_size
    )
    if dry_run or n_repaired == 0:
        return

    repair_map = {
        am_lines[i]: fixed_am[i]
        for i in range(len(am_lines))
        if am_lines[i] != fixed_am[i]
    }

    new_rows = [header] + [f"{en}\t{am}" for en, am in zip(en_lines, fixed_am)]
    AM_DOCS_TSV.write_text("\n".join(new_rows) + "\n", encoding="utf-8")
    print(f"\nUpdated TSV → {AM_DOCS_TSV}")

    txt_files = sorted(AM_DOCS_TGT_DIR.glob("Translated_*.txt"))
    print(f"Scanning {len(txt_files)} output files …")
    total_fixed = 0
    for txt in txt_files:
        original = txt.read_text(encoding="utf-8").splitlines()
        updated  = [repair_map.get(line, line) for line in original]
        n = sum(1 for a, b in zip(original, updated) if a != b)
        if n:
            txt.write_text("\n".join(updated) + "\n", encoding="utf-8")
            print(f"  {txt.name}: {n} lines fixed")
            total_fixed += n

    print(f"\nDone — {n_repaired} pairs re-translated, {total_fixed} lines updated in .txt files.")


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Repair repetitive NLLB translations (Tigrinya or Amharic)"
    )
    ap.add_argument(
        "--mode", choices=["docs", "quran", "amharic-docs"], required=True,
        help="'docs'         → repair English→Tigrinya docs (EN_TI_Documents.tsv)\n"
             "'quran'        → repair Amharic→Tigrinya Quran\n"
             "'amharic-docs' → repair English→Amharic docs (EN_AM_Documents.tsv)",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Show how many lines would be repaired without writing anything",
    )
    ap.add_argument(
        "--batch-size", type=int, default=16,
        help="GPU batch size (default 16; use 8 if you get an out-of-memory error)",
    )
    args = ap.parse_args()

    if args.mode == "docs":
        repair_docs(args.dry_run, args.batch_size)
    elif args.mode == "quran":
        repair_quran(args.dry_run, args.batch_size)
    else:
        repair_amharic_docs(args.dry_run, args.batch_size)


if __name__ == "__main__":
    main()
