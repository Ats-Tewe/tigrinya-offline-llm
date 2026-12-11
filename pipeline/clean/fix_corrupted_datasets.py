"""
Fix Corrupted HuggingFace Datasets
====================================
DIAGNOSIS CORRECTION: The original progress report described this as a
Unicode ESCAPE bug (\\u1240\\u1270 literal text). That is incorrect.

The actual problem: both files contain literal U+FFFD replacement characters
(the "�" symbol) scattered throughout the Ge'ez text — real bytes were lost
during an earlier download/save step. This is permanent data corruption,
NOT an encoding/escaping issue, and cannot be "unescaped" or repaired in place.

Verified corruption rate (sampled):
  - tigrinya_squad.jsonl : 491 replacement chars in first 200 records
  - amharic_corpus.jsonl : 524 replacement chars in first 500 records

THE FIX: Both datasets are public and unmodified on HuggingFace Hub.
The correct fix is to re-download them fresh (not patch the corrupted
local copies) and overwrite with a clean, correctly-encoded version.

Run this in your project virtual environment:
    python scripts/fix_corrupted_datasets.py

Requirements: pip install datasets huggingface_hub
"""

import json
import os
import shutil
from datasets import load_dataset

BASE = r"F:\Amharic - Tigrigna Project"
HF_DIR = os.path.join(BASE, "data", "raw", "huggingface")

REPLACEMENT_CHAR = "\ufffd"


def count_replacement_chars(filepath, max_lines=None):
    """Count U+FFFD replacement characters in a JSONL file."""
    count = 0
    lines_checked = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            count += line.count(REPLACEMENT_CHAR)
            lines_checked += 1
            if max_lines and lines_checked >= max_lines:
                break
    return count, lines_checked


def backup_corrupted_file(filepath):
    """Move the corrupted file to a _corrupted_backup folder instead of deleting it."""
    backup_dir = os.path.join(HF_DIR, "_corrupted_backup")
    os.makedirs(backup_dir, exist_ok=True)
    filename = os.path.basename(filepath)
    backup_path = os.path.join(backup_dir, filename)
    if os.path.exists(filepath):
        shutil.move(filepath, backup_path)
        print(f"  Backed up corrupted file to: {backup_path}")


def redownload_tigrinya_squad():
    """Re-download Tigrinya-SQuAD fresh from HuggingFace, correctly encoded."""
    print("\n" + "=" * 70)
    print("Fixing: tigrinya_squad.jsonl")
    print("=" * 70)

    target_path = os.path.join(HF_DIR, "tigrinya_squad.jsonl")

    # Step 1: Verify the local file is actually corrupted before touching it
    if os.path.exists(target_path):
        bad_count, checked = count_replacement_chars(target_path, max_lines=500)
        print(f"  Current file: {bad_count} corrupted chars found in first {checked} lines")
        if bad_count == 0:
            print("  No corruption detected in sample — skipping re-download.")
            print("  (If you still suspect corruption elsewhere, run verify_all() below.)")
            return
        backup_corrupted_file(target_path)
    else:
        print("  No existing file found — downloading fresh copy.")

    # Step 2: Download fresh from HuggingFace
    print("  Downloading fresh copy from fgaim/tigrinya-squad ...")
    dataset = load_dataset("fgaim/tigrinya-squad")

    # Step 3: Save EVERY split, correctly encoded, no data loss
    all_records = []
    for split_name in dataset:
        for record in dataset[split_name]:
            all_records.append(record)

    with open(target_path, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Step 4: Verify the new file has zero corruption
    bad_count, checked = count_replacement_chars(target_path)
    print(f"  Saved {len(all_records):,} records to {target_path}")
    print(f"  Verification: {bad_count} replacement characters found "
          f"(should be 0) across all {checked:,} lines")
    if bad_count == 0:
        print("  CLEAN — fix successful.")
    else:
        print("  WARNING: corruption still present. The source dataset itself "
              "may contain some — this would need manual review.")


def redownload_amharic_corpus():
    """Re-download the Amharic corpus fresh from HuggingFace, correctly encoded."""
    print("\n" + "=" * 70)
    print("Fixing: amharic_corpus.jsonl")
    print("=" * 70)

    target_path = os.path.join(HF_DIR, "amharic_corpus.jsonl")

    if os.path.exists(target_path):
        bad_count, checked = count_replacement_chars(target_path, max_lines=500)
        print(f"  Current file: {bad_count} corrupted chars found in first {checked} lines")
        if bad_count == 0:
            print("  No corruption detected in sample — skipping re-download.")
            return
        backup_corrupted_file(target_path)
    else:
        print("  No existing file found — downloading fresh copy.")

    # NOTE: adjust this dataset name if your original source was different.
    # Based on project history this is most likely "surafelkindu/amharic_corpus".
    print("  Downloading fresh copy from surafelkindu/amharic_corpus ...")
    try:
        dataset = load_dataset("surafelkindu/amharic_corpus")
    except Exception as e:
        print(f"  ERROR: could not load 'surafelkindu/amharic_corpus': {e}")
        print("  If this is the wrong dataset name, edit this script with the "
              "correct HuggingFace dataset ID you originally downloaded from.")
        return

    all_records = []
    for split_name in dataset:
        for record in dataset[split_name]:
            all_records.append(record)

    with open(target_path, "w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    bad_count, checked = count_replacement_chars(target_path)
    print(f"  Saved {len(all_records):,} records to {target_path}")
    print(f"  Verification: {bad_count} replacement characters found "
          f"(should be 0) across all {checked:,} lines")
    if bad_count == 0:
        print("  CLEAN — fix successful.")
    else:
        print("  WARNING: corruption still present — see notes above.")


def verify_all():
    """Scan both files completely and report total corruption count."""
    print("\n" + "=" * 70)
    print("FULL VERIFICATION SCAN")
    print("=" * 70)
    for filename in ["tigrinya_squad.jsonl", "amharic_corpus.jsonl"]:
        path = os.path.join(HF_DIR, filename)
        if not os.path.exists(path):
            print(f"  {filename}: FILE NOT FOUND")
            continue
        bad_count, checked = count_replacement_chars(path)
        status = "CLEAN" if bad_count == 0 else f"{bad_count} CORRUPTED CHARS"
        print(f"  {filename}: {checked:,} lines scanned — {status}")


if __name__ == "__main__":
    redownload_tigrinya_squad()
    redownload_amharic_corpus()
    verify_all()
