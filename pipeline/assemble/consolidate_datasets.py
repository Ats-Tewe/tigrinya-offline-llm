"""
Script 38: Consolidate All Downloaded Datasets Into One Clean Folder
=========================================================================
Merges three previously-separate locations into one clearly-organized,
deduplicated folder:

  Source 1: data/raw/huggingface/   (exported, already-verified JSONL --
                                      amharic_corpus.jsonl, tigrinya_squad.jsonl)
  Source 2: data/raw/hf_datasets/    (exported JSONL -- alpaca_tigrinya x2,
                                      dict, english_tigrinya_pairs, sib200)
  Source 3: All datasets/            (raw HF cache format + CC-100 + GeezOrg)

Target structure:
  data/Downloaded Datasets/
    Amharic/
      Pretraining/
      SFT/
    Tigrinya/
      Pretraining/
      SFT/
    Bilingual_Parallel/

KNOWN DUPLICATE RESOLVED: fgaim___tigrinya-squad exists as raw HF cache
in BOTH All datasets/Fine_Tuning/ and All datasets/Pretraining/ (byte-
identical to each other, confirmed earlier in this project via matching
hash folder names), AND as an exported, already-verified-clean JSONL in
data/raw/huggingface/tigrinya_squad.jsonl. The exported version is used
as canonical; the two raw cache copies are intentionally NOT re-copied
(they remain untouched in their original location, just not duplicated
here).

AMHARIC_CORPUS NOTE: if Script 37's LID-cleaned output
(data/cleaned/amharic_corpus_lid_cleaned.jsonl) exists, it is used
instead of the raw amharic_corpus.jsonl. If Script 37 hasn't been run
yet, the raw version is copied WITH A CLEAR WARNING printed, since it
still contains the known Tigrinya-mixing/repetition/garbage issues.

SAFETY: this is a COPY operation. No original files are moved or
deleted. Datasets requiring export (Walia, AfriBERTa, Amharic News,
Amharic Sentiment, AfriSenti, CC-100) are exported fresh from the local
Hugging Face cache (no re-download) or extracted from source archives.

Usage:
    python scripts\\consolidate_datasets.py --dry-run
    python scripts\\consolidate_datasets.py
"""

import argparse
import json
import lzma
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
TARGET = ROOT / "data" / "Downloaded Datasets"

AMH_PRETRAIN = TARGET / "Amharic" / "Pretraining"
AMH_SFT = TARGET / "Amharic" / "SFT"
TIR_PRETRAIN = TARGET / "Tigrinya" / "Pretraining"
TIR_SFT = TARGET / "Tigrinya" / "SFT"
PARALLEL = TARGET / "Bilingual_Parallel"

for d in [AMH_PRETRAIN, AMH_SFT, TIR_PRETRAIN, TIR_SFT, PARALLEL]:
    d.mkdir(parents=True, exist_ok=True)


def report_line(msg):
    print(f"  {msg}")


# =============================================================================
# PART 1: Direct copies of already-exported files (fast, no re-processing)
# =============================================================================
DIRECT_COPIES = [
    # (source relative to ROOT, destination folder, new filename, category)
    ("data/raw/hf_datasets/alpaca_tigrinya_cleaned.jsonl", TIR_SFT, None, "Tigrinya SFT"),
    ("data/raw/hf_datasets/alpaca_tigrinya_taco.jsonl", TIR_SFT, None, "Tigrinya SFT"),
    ("data/raw/hf_datasets/sib200_tir.jsonl", TIR_SFT, None, "Tigrinya SFT"),
    ("data/raw/hf_datasets/amharic_tigrinya_dict.jsonl", PARALLEL, None, "Bilingual"),
    ("data/raw/hf_datasets/english_tigrinya_pairs.jsonl", PARALLEL, None, "Bilingual"),
    ("data/raw/huggingface/tigrinya_squad.jsonl", TIR_SFT, None, "Tigrinya SFT (canonical -- dedup'd against 2 raw HF cache copies in All datasets/)"),
    ("data/raw/amharic_dolly_15k.json", AMH_SFT, None, "Amharic SFT"),
    ("data/raw/amharic_story_qa.json", AMH_SFT, None, "Amharic SFT"),
]


def do_direct_copies(dry_run):
    print("\n" + "=" * 70)
    print("PART 1: Direct copies (already-exported files)")
    print("=" * 70)
    for src_rel, dest_dir, new_name, category in DIRECT_COPIES:
        src = ROOT / src_rel
        if not src.exists():
            report_line(f"SKIP (not found): {src_rel}")
            continue
        dest = dest_dir / (new_name or src.name)
        size_mb = src.stat().st_size / (1024 * 1024)
        report_line(f"[{category}] {src.name} ({size_mb:.1f} MB) -> {dest.relative_to(ROOT)}")
        if not dry_run:
            shutil.copy2(src, dest)


# =============================================================================
# PART 2: amharic_corpus.jsonl -- prefer LID-cleaned version if it exists
# =============================================================================
def do_amharic_corpus(dry_run):
    print("\n" + "=" * 70)
    print("PART 2: amharic_corpus.jsonl (checking for Script 37 cleaned version)")
    print("=" * 70)

    lid_cleaned = ROOT / "data" / "cleaned" / "amharic_corpus_lid_cleaned.jsonl"
    raw_version = ROOT / "data" / "raw" / "huggingface" / "amharic_corpus.jsonl"

    if lid_cleaned.exists():
        report_line(f"Using Script 37's LID-CLEANED version: {lid_cleaned.name}")
        dest = AMH_PRETRAIN / "amharic_corpus_lid_cleaned.jsonl"
        if not dry_run:
            shutil.copy2(lid_cleaned, dest)
    elif raw_version.exists():
        report_line("*** WARNING: Script 37 has not been run yet. ***")
        report_line("*** Copying the RAW, UNCLEANED version -- this still contains")
        report_line("*** known Tigrinya-mixing/repetition/garbage issues. Run Script 37")
        report_line("*** and re-run this consolidation afterward to get the clean version.")
        dest = AMH_PRETRAIN / "amharic_corpus_RAW_UNCLEANED.jsonl"
        if not dry_run:
            shutil.copy2(raw_version, dest)
    else:
        report_line("Neither version found -- skipping.")


# =============================================================================
# PART 3: Export raw HF-cache-only datasets to JSONL (no exported version exists)
# =============================================================================
HF_EXPORTS = [
    # (hf_dataset_id, dest_dir, output_filename, category)
    ("EthioNLP/Amharic_Instruction_dataset", AMH_SFT, "walia.jsonl", "Amharic SFT (Walia)"),
    ("castorini/afriberta-corpus", None, None, "AfriBERTa (special: two configs)"),
    ("israel/Amharic-News-Text-classification-Dataset", AMH_PRETRAIN, "amharic_news.jsonl", "Amharic Pretraining"),
    ("michsethowusu/amharic-sentiments-corpus", AMH_PRETRAIN, "amharic_sentiment_corpus.jsonl", "Amharic Pretraining"),
    ("HausaNLP/AfriSenti-Twitter", None, None, "AfriSenti (special: two configs)"),
]


def export_hf_dataset(hf_id, dest_dir, filename, dry_run):
    from datasets import load_dataset, concatenate_datasets
    report_line(f"Loading {hf_id} from local cache (no re-download if already cached)...")
    try:
        ds = load_dataset(hf_id)
    except Exception as e:
        if "Dataset scripts are no longer supported" in str(e):
            report_line("  Old-style loading script detected -- falling back to "
                       "Hugging Face's auto-converted Parquet branch...")
            try:
                ds = load_dataset(hf_id, revision="refs/convert/parquet")
            except Exception as e2:
                report_line(f"  ERROR (parquet fallback also failed): {e2}")
                return 0
        else:
            report_line(f"  ERROR: {e}")
            return 0
    all_data = concatenate_datasets([ds[s] for s in ds])
    dest = dest_dir / filename
    report_line(f"  {len(all_data):,} records -> {dest.relative_to(ROOT)}")
    if not dry_run:
        with open(dest, "w", encoding="utf-8") as f:
            for item in all_data:
                f.write(json.dumps(dict(item), ensure_ascii=False) + "\n")
    return len(all_data)


def do_hf_exports(dry_run):
    print("\n" + "=" * 70)
    print("PART 3: Exporting raw-HF-cache-only datasets to JSONL")
    print("=" * 70)

    for hf_id, dest_dir, filename, category in HF_EXPORTS:
        report_line(f"\n[{category}]")
        if hf_id == "castorini/afriberta-corpus":
            export_by_exact_files("castorini/afriberta-corpus", "amharic",
                                  ["train", "test"], AMH_PRETRAIN, "afriberta_amharic.jsonl", dry_run)
            export_by_exact_files("castorini/afriberta-corpus", "tigrinya",
                                  ["train", "test"], TIR_PRETRAIN, "afriberta_tigrinya.jsonl", dry_run)
        elif hf_id == "HausaNLP/AfriSenti-Twitter":
            export_by_exact_files("HausaNLP/AfriSenti-Twitter", "amh",
                                  ["train", "validation", "test"], AMH_PRETRAIN, "afrisenti_amharic.jsonl", dry_run)
            export_by_exact_files("HausaNLP/AfriSenti-Twitter", "tir",
                                  ["train", "validation", "test"], TIR_PRETRAIN, "afrisenti_tigrinya.jsonl", dry_run)
        else:
            export_hf_dataset(hf_id, dest_dir, filename, dry_run)


def export_by_exact_files(hf_id, lang_folder, split_names, dest_dir, filename, dry_run):
    """Loads specific parquet files by their EXACT confirmed path (e.g.
    'amharic/train/0000.parquet') rather than relying on config-name
    resolution, which failed twice for this dataset family. Loads each
    split INDEPENDENTLY and skips any that are empty or missing (some
    languages in this dataset family genuinely lack a train split, e.g.
    AfriSenti Tigrinya has 0 train rows -- this is real, not a bug),
    rather than requiring all requested splits to succeed together."""
    from datasets import load_dataset, concatenate_datasets

    collected_splits = []
    for split in split_names:
        file_path = f"{lang_folder}/{split}/0000.parquet"
        try:
            single = load_dataset(hf_id, data_files={split: file_path},
                                  revision="refs/convert/parquet")
            if len(single[split]) > 0:
                collected_splits.append(single[split])
                report_line(f"  {file_path}: {len(single[split]):,} rows")
            else:
                report_line(f"  {file_path}: 0 rows -- skipping (empty split, not an error)")
        except Exception as e:
            report_line(f"  {file_path}: could not load ({e}) -- skipping this split")

    if not collected_splits:
        report_line(f"  No usable data found for {hf_id}/{lang_folder} across any split.")
        return 0

    all_data = concatenate_datasets(collected_splits)
    dest = dest_dir / filename
    report_line(f"  TOTAL: {len(all_data):,} records -> {dest.relative_to(ROOT)}")
    if not dry_run:
        with open(dest, "w", encoding="utf-8") as f:
            for item in all_data:
                f.write(json.dumps(dict(item), ensure_ascii=False) + "\n")
    return len(all_data)


def diagnose_default_config(hf_id):
    """Loads the 'default' parquet config and prints real structure --
    split names, column names, and (if present) unique values in any
    language-like column -- so we know exactly how to filter/export
    without guessing at config names again."""
    from datasets import load_dataset
    report_line(f"Diagnosing real structure of {hf_id} (default config)...")
    try:
        ds = load_dataset(hf_id, revision="refs/convert/parquet")
    except Exception as e:
        report_line(f"  ERROR: {e}")
        return

    report_line(f"  Splits found: {list(ds.keys())}")
    for split_name in ds:
        split = ds[split_name]
        report_line(f"  Split '{split_name}': {len(split):,} rows, columns: {split.column_names}")

        lang_col = None
        for candidate in ["language", "lang", "Language", "config", "locale"]:
            if candidate in split.column_names:
                lang_col = candidate
                break

        if lang_col:
            values = {}
            for row in split.select(range(min(len(split), 5000))):
                v = row[lang_col]
                values[v] = values.get(v, 0) + 1
            report_line(f"    Found language-like column '{lang_col}', "
                       f"sample of unique values (first 5000 rows): {values}")
        else:
            report_line(f"    No obvious language column found -- split NAME itself "
                       f"may indicate language (e.g. split called 'amh' or 'am').")

        if len(split) > 0:
            report_line(f"    First row preview: { {k: str(v)[:80] for k, v in dict(split[0]).items()} }")
        break  # one split is enough to understand structure for this diagnostic


def export_hf_dataset_config(hf_id, config, dest_dir, filename, dry_run):
    from datasets import load_dataset, concatenate_datasets
    report_line(f"Loading {hf_id} (config: {config})...")
    try:
        ds = load_dataset(hf_id, config)
    except Exception as e:
        if "Dataset scripts are no longer supported" in str(e):
            report_line("  Old-style loading script detected -- falling back to "
                       "Hugging Face's auto-converted Parquet branch...")
            try:
                ds = load_dataset(hf_id, config, revision="refs/convert/parquet")
            except Exception as e2:
                report_line(f"  ERROR (parquet fallback also failed): {e2}")
                return 0
        else:
            report_line(f"  ERROR: {e}")
            return 0
    all_data = concatenate_datasets([ds[s] for s in ds])
    dest = dest_dir / filename
    report_line(f"  {len(all_data):,} records -> {dest.relative_to(ROOT)}")
    if not dry_run:
        with open(dest, "w", encoding="utf-8") as f:
            for item in all_data:
                f.write(json.dumps(dict(item), ensure_ascii=False) + "\n")
    return len(all_data)


# =============================================================================
# PART 4: Special cases -- CC-100 (extract .xz) and GeezOrg eBooks (copy tree)
# =============================================================================
def do_special_cases(dry_run):
    print("\n" + "=" * 70)
    print("PART 4: Special cases (CC-100 extraction, GeezOrg eBooks copy)")
    print("=" * 70)

    cc100_src = ROOT / "All datasets" / "I downloaded it but don't remember where to classify" / "am.txt.xz"
    if cc100_src.exists():
        dest = AMH_PRETRAIN / "cc100_amharic.txt"
        report_line(f"Extracting {cc100_src.name} -> {dest.relative_to(ROOT)}")
        if not dry_run:
            with lzma.open(cc100_src, "rt", encoding="utf-8") as f_in:
                with open(dest, "w", encoding="utf-8") as f_out:
                    shutil.copyfileobj(f_in, f_out)
    else:
        report_line("CC-100 am.txt.xz not found -- skipping.")

    geezorg_src = ROOT / "All datasets" / "Pretraining" / "GeezOrg eBooks"
    if geezorg_src.exists():
        dest = AMH_PRETRAIN / "GeezOrg_eBooks"
        report_line(f"Copying GeezOrg eBooks directory tree -> {dest.relative_to(ROOT)}")
        report_line("  (Note: contains both Amharic and Tigrinya/Ge'ez books mixed together --")
        report_line("   placed under Amharic/Pretraining/ as a shared reference collection;")
        report_line("   consider manually re-sorting by language later if needed.)")
        if not dry_run:
            shutil.copytree(geezorg_src, dest, dirs_exist_ok=True)
    else:
        report_line("GeezOrg eBooks not found -- skipping.")


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Consolidate all downloaded datasets into one clean folder")
    parser.add_argument("--dry-run", action="store_true", help="Show what would happen, copy/export nothing")
    args = parser.parse_args()

    print("=" * 70)
    print("DATASET CONSOLIDATION")
    print(f"Target folder: {TARGET}")
    if args.dry_run:
        print("*** DRY RUN -- nothing will be copied or exported ***")
    print("=" * 70)

    do_direct_copies(args.dry_run)
    do_amharic_corpus(args.dry_run)
    do_hf_exports(args.dry_run)
    do_special_cases(args.dry_run)

    print("\n" + "=" * 70)
    print("DONE")
    print(f"Consolidated folder: {TARGET}")
    print("Original files were NOT deleted or moved -- this was a copy operation.")
    print("Once you've verified the consolidated folder looks correct, you can")
    print("archive or delete data/raw/huggingface, data/raw/hf_datasets, and")
    print("All datasets/ yourself.")
    print("=" * 70)


if __name__ == "__main__":
    main()
