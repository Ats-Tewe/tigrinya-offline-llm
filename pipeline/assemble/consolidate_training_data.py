"""
Script 42: Consolidate All Processed Training-Ready JSONL Files
================================================================
Copies (NEVER moves or deletes) own-processed training-ready JSONL files
into a single consolidated tree:

    data/consolidated/ALL_TRAINING_READY/
        tigrinya/<source_folder>/<file>.jsonl
        amharic/<source_folder>/<file>.jsonl
        english/<source_folder>/<file>.jsonl
        project_root/<file>.jsonl      (files found in project root, not data/)
        MANIFEST.txt

Rules:
  - Copy only: originals are never touched.
  - Each dataset keeps its own subfolder (one folder per source).
  - Only own-processed files — downloaded-but-not-processed files are excluded.
  - Excluded for now (add later when scarcity allows):
      * data/Downloaded Datasets/Tigrinya/   (afriberta, alpaca, sib200, squad, afrisenti)
      * data/Downloaded Datasets/Bilingual_Parallel/ (dict, parallel pairs)
      * lrsum_tigrinya.jsonl                 (just downloaded, no processing)
  - MMLU Pro excluded: not yet downloaded from training server.
  - Both versions of telegram noted in manifest (root vs data/ differ by 0.03 MB).

Usage:
    python scripts/consolidate_training_data.py [--dry-run]
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
DEST = ROOT / "data/consolidated/ALL_TRAINING_READY"

# ─── Copy list ────────────────────────────────────────────────────────────────
# Tuples: (source_relative_path, dest_subfolder, dest_filename)
# dest_subfolder is relative to DEST (e.g. "tigrinya/BBC_s2")
# dest_filename  is the filename inside that subfolder.

COPY_LIST = [
    # ── Tigrinya: data/cleaned/final/tigrinya/ ────────────────────────────────
    # NOTE: YouTube_EthioForum and BBC_Amharic_synthetic entries are added here
    # automatically once scripts 43 and 44 produce their training_ready files.
    (
        "data/cleaned/final/tigrinya/BBC_s2/BBC_s2_training_ready.jsonl",
        "tigrinya/BBC_s2",
        "BBC_s2_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl",
        "tigrinya/BBC_Tigrinya",
        "bbc_tigrinya_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/Bible_Scripture_synthetic/Bible_Scripture_synthetic_training_ready.jsonl",
        "tigrinya/Bible_Scripture_synthetic",
        "Bible_Scripture_synthetic_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/Chilot_Laws/chilot_laws_training_ready.jsonl",
        "tigrinya/Chilot_Laws",
        "chilot_laws_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/docx_s2/docx_s2_training_ready.jsonl",
        "tigrinya/docx_s2",
        "docx_s2_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/Educational_Books_synthetic/educational_books_training_ready.jsonl",
        "tigrinya/Educational_Books_synthetic",
        "educational_books_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/ERIPM/eripm_tigrinya_training_ready.jsonl",
        "tigrinya/ERIPM",
        "eripm_tigrinya_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl",
        "tigrinya/GoodTigrignaBooks_s2",
        "GoodTigrignaBooks_s2_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl",
        "tigrinya/Haddas_Ertra_OCR",
        "haddas_ertra_ocr_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/InternetArchive_s2/InternetArchive_s2_training_ready.jsonl",
        "tigrinya/InternetArchive_s2",
        "InternetArchive_s2_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl",
        "tigrinya/Orthodox_left_s2",
        "Orthodox_left_s2_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/Orthodox_s2/Orthodox_s2_training_ready.jsonl",
        "tigrinya/Orthodox_s2",
        "Orthodox_s2_training_ready.jsonl",
    ),
    (
        # NOTE: telegram_s2_CLEANED_v2.jsonl (2026-07-26, 13,807 lines) is a later
        # cleaning pass. Swap the source path below if you prefer that version.
        # Also see project_root/telegram_s2_training_ready.jsonl (33.76 MB, same date).
        "data/cleaned/final/tigrinya/telegram_s2/telegram_s2_training_ready.jsonl",
        "tigrinya/telegram_s2",
        "telegram_s2_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/TGHAT/tghat_training_ready.jsonl",
        "tigrinya/TGHAT",
        "tghat_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/TigrayGenocide_synthetic/tigray_genocide_training_ready.jsonl",
        "tigrinya/TigrayGenocide_synthetic",
        "tigray_genocide_training_ready.jsonl",
    ),
    (
        # _clean suffix version: made 14 min after base version, further cleaned (658 lines vs 785)
        "data/cleaned/final/tigrinya/Wikipedia_s2/Wikipedia_s2_training_ready_clean.jsonl",
        "tigrinya/Wikipedia_s2",
        "Wikipedia_s2_training_ready_clean.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/wurayna_s2/wurayna_s2_training_ready.jsonl",
        "tigrinya/wurayna_s2",
        "wurayna_s2_training_ready.jsonl",
    ),
    (
        # CLEANED_v2 (stage-2 pass) + LLM_ASSISTED_CLEANED (stage-5 rescue) merged 2026-08-06
        "data/cleaned/final/tigrinya/various_s2/various_s2_training_ready.jsonl",
        "tigrinya/various_s2",
        "various_s2_training_ready.jsonl",
    ),
    (
        # CLEANED_v2 (stage-2 pass) + LLM_ASSISTED_CLEANED (stage-5 rescue) merged 2026-08-06
        "data/cleaned/final/tigrinya/various_left_s2/various_left_s2_training_ready.jsonl",
        "tigrinya/various_left_s2",
        "various_left_s2_training_ready.jsonl",
    ),
    # ── Tigrinya: data/Downloaded Datasets/Tigrinya_Native_Corpus/ (own-processed) ──
    (
        # Processed by script 40 (deep ERENA/democrasia/URL cleaning)
        # then script 46 (second pass: assenna.com, WordPress, Share this patterns)
        "data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready_v2.jsonl",
        "tigrinya/hplt",
        "hplt_tigrinya_training_ready_v2.jsonl",
    ),
    (
        "data/Downloaded Datasets/Tigrinya_Native_Corpus/wikipedia/wikipedia_tigrinya_cleaned.jsonl",
        "tigrinya/wikipedia_native",
        "wikipedia_tigrinya_cleaned.jsonl",
    ),
    (
        "data/Downloaded Datasets/Tigrinya_Native_Corpus/glocr/glocr_unsegmented_cleaned.jsonl",
        "tigrinya/glocr",
        "glocr_unsegmented_cleaned.jsonl",
    ),
    (
        "data/Downloaded Datasets/Tigrinya_Native_Corpus/masakhanews/masakhanews_tigrinya_cleaned.jsonl",
        "tigrinya/masakhanews",
        "masakhanews_tigrinya_cleaned.jsonl",
    ),
    # ── Tigrinya: data/cleaned/ misc ─────────────────────────────────────────
    (
        "data/cleaned/tigrigna_qa_cleaned.jsonl",
        "tigrinya/tigrigna_qa",
        "tigrigna_qa_cleaned.jsonl",
    ),
    # ── Tigrinya: synthetic from Amharic via NLLB (stored under tigrinya/) ───
    (
        "data/cleaned/final/tigrinya/YouTube_EthioForum_synthetic/youtube_ethioforum_training_ready.jsonl",
        "tigrinya/YouTube_EthioForum_synthetic",
        "youtube_ethioforum_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/BBC_Amharic_synthetic/bbc_amharic_synthetic_training_ready.jsonl",
        "tigrinya/BBC_Amharic_synthetic",
        "bbc_amharic_synthetic_training_ready.jsonl",
    ),
    (
        "data/cleaned/final/tigrinya/MMLU_Pro_synthetic/mmlu_pro_training_ready.jsonl",
        "tigrinya/MMLU_Pro_synthetic",
        "mmlu_pro_training_ready.jsonl",
    ),
]

# ─── Excluded (not yet included) ─────────────────────────────────────────────
EXCLUDED_NOTES = [
    # --- to be added later when scarcity allows ---
    "data/Downloaded Datasets/Tigrinya/SFT/alpaca_tigrinya_cleaned.jsonl   — simply downloaded, add later (52,002 lines)",
    "data/Downloaded Datasets/Tigrinya/SFT/sib200_tir.jsonl               — simply downloaded, add later (1,004 lines)",
    "data/Downloaded Datasets/Tigrinya/SFT/tigrinya_squad.jsonl            — simply downloaded, add later (46,737 lines)",
    "data/Downloaded Datasets/Tigrinya/Pretraining/afriberta_tigrinya.jsonl — simply downloaded, add later (17,076 lines)",
    "data/Downloaded Datasets/Tigrinya/Pretraining/afrisenti_tigrinya.jsonl — simply downloaded, add later (2,398 lines)",
    "data/Downloaded Datasets/Bilingual_Parallel/amharic_tigrinya_dict.jsonl — simply downloaded, add later (6,931 lines)",
    "data/Downloaded Datasets/Bilingual_Parallel/english_tigrinya_pairs.jsonl — simply downloaded, add later (320,856 lines)",
    "data/Downloaded Datasets/Tigrinya_Native_Corpus/lrsum/lrsum_tigrinya.jsonl — simply downloaded, add later (115 lines)",
    # --- pending server download + prep script ---
    "tigrinya/MMLU_Pro_synthetic (eval)    — wait for server PID 39898 to finish eval_HELD_OUT.jsonl, then add",
]


def count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        for _ in fh:
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be copied without writing anything",
    )
    args = parser.parse_args()

    if not args.dry_run:
        DEST.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    total_lines = 0
    total_mb = 0.0
    missing = []

    for src_rel, dest_sub, dest_name in COPY_LIST:
        src = ROOT / src_rel
        dest_dir = DEST / dest_sub
        dest_file = dest_dir / dest_name

        if not src.exists():
            print(f"  [MISSING] {src_rel}")
            missing.append(src_rel)
            continue

        size_mb = src.stat().st_size / 1_048_576
        lines = count_lines(src)
        total_lines += lines
        total_mb += size_mb

        manifest_rows.append((dest_sub + "/" + dest_name, lines, size_mb, src_rel))

        label = f"{dest_sub}/{dest_name}"
        if args.dry_run:
            print(f"  [DRY-RUN]  {label}  ({lines:,} lines, {size_mb:.2f} MB)")
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest_file)
            print(f"  Copied     {label}  ({lines:,} lines, {size_mb:.2f} MB)")

    # ── Write MANIFEST.txt ────────────────────────────────────────────────────
    manifest_lines = [
        "TRAINING DATA MANIFEST",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Destination: {DEST}",
        "",
        f"{'Destination (relative)':<75} {'Lines':>8} {'MB':>8}  Source",
        "-" * 155,
    ]
    for dest_rel, lines, mb, src_rel in manifest_rows:
        manifest_lines.append(
            f"{dest_rel:<75} {lines:>8,} {mb:>8.2f}  {src_rel}"
        )
    manifest_lines += [
        "-" * 155,
        f"{'TOTAL':<75} {total_lines:>8,} {total_mb:>8.2f} MB",
        "",
        "NOT INCLUDED (add when ready):",
    ]
    for note in EXCLUDED_NOTES:
        manifest_lines.append(f"  {note}")
    if missing:
        manifest_lines += ["", "MISSING SOURCE FILES (not copied):"]
        for m in missing:
            manifest_lines.append(f"  {m}")

    manifest_text = "\n".join(manifest_lines) + "\n"

    print()
    print(f"  Total: {total_lines:,} lines, {total_mb:.2f} MB  ({len(manifest_rows)} files)")
    if missing:
        print(f"  WARNING: {len(missing)} source file(s) were missing — check list above")
    print()

    if args.dry_run:
        print("[dry-run] Nothing written.")
        # Still show manifest preview
        print()
        print(manifest_text)
    else:
        manifest_path = DEST / "MANIFEST.txt"
        manifest_path.write_text(manifest_text, encoding="utf-8")
        print(f"Done. Consolidated data at: {DEST}")
        print(f"      Manifest written to  : {manifest_path}")


if __name__ == "__main__":
    main()
