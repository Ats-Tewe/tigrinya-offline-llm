#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/translate_quran_nllb.py

Translate the cleaned Amharic Quran → Tigrinya using Meta's NLLB-200.
Produces two output files:
  1. Tigrinya translation  (adds Quranic text to the Tigrinya corpus)
  2. Amharic↔Tigrinya parallel TSV  (for future SFT translation tasks)

Checkpoint: after every batch the translations are saved to a JSON file.
If the script is interrupted, re-running it resumes from where it stopped
without re-translating completed lines.

Required packages (install once):
    pip install transformers sentencepiece protobuf tqdm

Input:
    data/cleaned/final/amharic/Bible_Scripture/Cleaned_Amharic_Quran.txt

Outputs:
    data/cleaned/final/tigrinya/Bible_Scripture_synthetic/Translated_Tigrinya_Quran.txt
    data/parallel/Amharic_Tigrinya_Quran.tsv

Usage:
    # Preview 5 sample translations (loads model, writes nothing):
    python scripts\\translate_quran_nllb.py --dry-run

    # Full run with default 1.3B model:
    python scripts\\translate_quran_nllb.py

    # Better quality (needs ~8 GB VRAM, fine on RTX 4090):
    python scripts\\translate_quran_nllb.py --model 3.3B

    # Reduce batch size if you get an out-of-memory error:
    python scripts\\translate_quran_nllb.py --batch-size 8
"""

import argparse
import json
import logging
import os
import sys
import io
import time
import warnings
from pathlib import Path

# ── Silence noisy but harmless warnings ───────────────────────────────────────
# 1. Disable XET download protocol (crashes on Windows with newer huggingface_hub)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# 2. Suppress PyTorch distributed/redirects warning (irrelevant for single-GPU inference)
os.environ.setdefault("TORCH_DISTRIBUTED_DISABLE_INIT", "1")
warnings.filterwarnings("ignore", message=".*Redirects are currently not supported.*")
warnings.filterwarnings("ignore", message=".*Skipping import of cpp extensions.*")
# 3. Suppress transformers advisory warnings
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(r"F:\Amharic - Tigrigna Project")
INPUT   = ROOT / "data/cleaned/final/amharic/Bible_Scripture/Cleaned_Amharic_Quran.txt"
OUT_TIG = ROOT / "data/cleaned/final/tigrinya/Bible_Scripture_synthetic/Translated_Tigrinya_Quran.txt"
OUT_PAR = ROOT / "data/parallel/Amharic_Tigrinya_Quran.tsv"
CKPT    = ROOT / "data/parallel/.quran_translate_ckpt.json"

MODEL_IDS = {
    "600M": "facebook/nllb-200-distilled-600M",   # ~1.2 GB download, fastest
    "1.3B": "facebook/nllb-200-distilled-1.3B",   # ~2.6 GB, best speed/quality balance
    "3.3B": "facebook/nllb-200-3.3B",             # ~6.6 GB, highest quality
}

SRC_LANG = "amh_Ethi"   # Amharic (Ethiopic script)
TGT_LANG = "tir_Ethi"   # Tigrinya (Ethiopic script)


# ── Checkpoint helpers ─────────────────────────────────────────────────────────

def load_checkpoint() -> list[str]:
    """Return list of already-completed translation strings (empty list on fresh start)."""
    if CKPT.exists():
        data = json.loads(CKPT.read_text(encoding="utf-8"))
        return data.get("translations", [])
    return []


def save_checkpoint(translations: list[str]) -> None:
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    CKPT.write_text(
        json.dumps({"translations": translations}, ensure_ascii=False),
        encoding="utf-8",
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main(model_key: str, batch_size: int, dry_run: bool, preview_n: int) -> None:

    # ── Check input ───────────────────────────────────────────────────────────
    if not INPUT.exists():
        print(f"[ERROR] Input file not found: {INPUT}")
        print("  Run this first: python scripts\\clean_amharic_quran.py")
        return

    all_lines  = INPUT.read_text(encoding="utf-8").splitlines()
    text_lines = [(i, ln) for i, ln in enumerate(all_lines) if ln.strip()]
    total_text = len(text_lines)

    print(f"Input       : {INPUT}")
    print(f"Total lines : {len(all_lines):,}  |  {total_text:,} non-blank text lines")
    print(f"Model       : {MODEL_IDS[model_key]}")
    print(f"Batch size  : {batch_size}")
    print()

    # ── Load model (shared by both dry-run and full run) ──────────────────────
    print("Loading NLLB model … (first run downloads ~2–7 GB to HuggingFace cache)")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device   = "cuda" if torch.cuda.is_available() else "cpu"
    dtype    = torch.float16 if device == "cuda" else torch.float32
    model_id = MODEL_IDS[model_key]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model     = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype)
    model     = model.to(device)
    model.eval()

    tgt_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    if device == "cuda":
        vram_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
        print(f"GPU  : {torch.cuda.get_device_name(0)}  ({vram_mb:,.0f} MB VRAM)")
    print(f"Model loaded on {device.upper()}.\n")

    def translate_batch(texts: list[str]) -> list[str]:
        inp = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,        # truncate very long paragraphs
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **inp,
                forced_bos_token_id=tgt_token_id,
                max_new_tokens=256,
                max_length=None,
                num_beams=1,              # greedy — 4x faster, fine for training data
                no_repeat_ngram_size=3,   # prevents repetition loops on long inputs
            )
        return tokenizer.batch_decode(out, skip_special_tokens=True)

    # ── Dry-run: show sample translations and exit ────────────────────────────
    if dry_run:
        sample = text_lines[:preview_n]
        print(f"[DRY RUN] Sample translations (first {len(sample)} non-blank lines):\n")
        tgts = translate_batch([ln for _, ln in sample])
        for (_, src), tgt in zip(sample, tgts):
            print(f"  AM: {src[:110]}")
            print(f"  TI: {tgt[:110]}")
            print()
        print("[DRY RUN complete — no files written]")
        return

    # ── Resume from checkpoint ────────────────────────────────────────────────
    done_trans = load_checkpoint()
    done       = len(done_trans)

    if done > 0:
        pct = done / total_text * 100
        print(f"Resuming: {done:,} / {total_text:,} lines done ({pct:.1f}%)")
    else:
        print(f"Starting fresh translation of {total_text:,} lines …")

    pending = text_lines[done:]

    # ── Translation loop ──────────────────────────────────────────────────────
    if pending:
        try:
            from tqdm import tqdm as _tqdm
            pbar = _tqdm(total=len(pending), desc="Translating", unit="line")
        except ImportError:
            pbar = None

        t0 = time.time()

        for b_start in range(0, len(pending), batch_size):
            batch = pending[b_start : b_start + batch_size]
            try:
                tgts = translate_batch([ln for _, ln in batch])
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"\n[OOM] Batch too large. Re-run with: --batch-size {batch_size // 2}")
                raise

            done_trans.extend(tgts)
            save_checkpoint(done_trans)

            if pbar:
                pbar.update(len(batch))

        if pbar:
            pbar.close()

        elapsed = time.time() - t0
        spl     = elapsed / len(pending)
        print(f"\nTranslation complete: {elapsed/60:.1f} min  ({spl:.2f} sec/line)\n")
    else:
        print("All lines already translated — writing output files …\n")

    # ── Sanity check ─────────────────────────────────────────────────────────
    if len(done_trans) != total_text:
        print(f"[ERROR] Translation count mismatch: {len(done_trans)} vs {total_text} expected")
        return

    # ── Build and write output files ──────────────────────────────────────────
    # Map original line index → Tigrinya translation
    trans_map = {idx: tgt for (idx, _), tgt in zip(text_lines, done_trans)}

    tig_out  = []   # one entry per line in all_lines (blank lines preserved)
    par_rows = ["amharic\ttigrinya"]  # TSV header + data rows

    for i, line in enumerate(all_lines):
        if not line.strip():
            tig_out.append("")
        else:
            tgt = trans_map[i]
            tig_out.append(tgt)
            par_rows.append(f"{line}\t{tgt}")

    OUT_TIG.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAR.parent.mkdir(parents=True, exist_ok=True)

    OUT_TIG.write_text("\n".join(tig_out).strip() + "\n", encoding="utf-8")
    OUT_PAR.write_text("\n".join(par_rows) + "\n", encoding="utf-8")

    # Remove checkpoint on success
    CKPT.unlink(missing_ok=True)

    lines_out = sum(1 for l in tig_out if l.strip())
    pairs_out = len(par_rows) - 1  # exclude header

    print(f"Tigrinya corpus file  → {OUT_TIG}")
    print(f"  {lines_out:,} translated lines")
    print()
    print(f"Parallel TSV file     → {OUT_PAR}")
    print(f"  {pairs_out:,} Amharic↔Tigrinya sentence pairs")
    print()
    print("NOTE: This is synthetic (machine-translated) data.")
    print("      Label it as such in your thesis and exclude it from the test set.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Translate cleaned Amharic Quran → Tigrinya using NLLB-200"
    )
    ap.add_argument(
        "--model", choices=list(MODEL_IDS), default="1.3B",
        help="NLLB model size (default: 1.3B — good balance of speed and quality)",
    )
    ap.add_argument(
        "--batch-size", type=int, default=16,
        help="Lines per GPU batch (default: 16; use 8 if you get an out-of-memory error)",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Translate a few sample lines and print them; do not write any output files",
    )
    ap.add_argument(
        "--preview-n", type=int, default=5,
        help="How many lines to show in --dry-run mode (default: 5)",
    )
    args = ap.parse_args()
    main(args.model, args.batch_size, args.dry_run, args.preview_n)
