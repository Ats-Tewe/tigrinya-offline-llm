"""
Deduplicate Redundant Dataset Copies
======================================
Confirmed duplicates found by direct inspection (2026-07-07):

1. All datasets\\Fine_Tuning\\fgaim___tigrinya-squad\\  and
   All datasets\\Pretraining\\fgaim___tigrinya-squad\\
   -> Byte-identical HF cache (same hash folder, same 66.70 MB .arrow file).
      One copy is 100% redundant.

2. New data\\Tigrinya-SQuAD\\train.parquet (14.12 MB)
   -> Same content already lives cleanly in
      data\\raw\\huggingface\\tigrinya_squad.jsonl (verified 0 corruption).

3. New data\\Amharic Corpus\\amh_data.txt (387.17 MB)
   -> Same content already lives cleanly in
      data\\raw\\huggingface\\amharic_corpus.jsonl (verified clean after
      quarantining 407 bad lines).

This script does NOT delete anything. It MOVES redundant copies into
a "_duplicates_removed" folder at the project root so you can verify
before permanently deleting. Review that folder, then delete it manually
once you're confident.

Run:
    python scripts/dedupe_datasets.py
"""

import os
import shutil

BASE = r"F:\Amharic - Tigrigna Project"
BACKUP_ROOT = os.path.join(BASE, "_duplicates_removed")

# (source_path, description)
ITEMS_TO_MOVE = [
    (
        os.path.join(BASE, "All datasets", "Fine_Tuning", "fgaim___tigrinya-squad"),
        "Duplicate HF cache — identical to the one in Pretraining/ (kept)"
    ),
    (
        os.path.join(BASE, "New data", "Tigrinya-SQuAD"),
        "Redundant — content already clean in data/raw/huggingface/tigrinya_squad.jsonl"
    ),
    (
        os.path.join(BASE, "New data", "Amharic Corpus"),
        "Redundant — content already clean in data/raw/huggingface/amharic_corpus.jsonl"
    ),
]


def get_folder_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def main():
    os.makedirs(BACKUP_ROOT, exist_ok=True)

    print("=" * 70)
    print("DEDUPLICATION — moving redundant copies to backup")
    print("=" * 70)

    total_freed = 0

    for src_path, description in ITEMS_TO_MOVE:
        if not os.path.exists(src_path):
            print(f"\n[SKIP] Not found: {src_path}")
            continue

        size_bytes = get_folder_size(src_path) if os.path.isdir(src_path) else os.path.getsize(src_path)
        size_mb = size_bytes / (1024 * 1024)

        # Build destination path preserving some folder context
        rel_name = os.path.basename(src_path)
        parent_hint = os.path.basename(os.path.dirname(src_path))
        dest_path = os.path.join(BACKUP_ROOT, f"{parent_hint}__{rel_name}")

        print(f"\n[MOVE] {src_path}")
        print(f"       Reason: {description}")
        print(f"       Size: {size_mb:.1f} MB")
        print(f"       -> {dest_path}")

        shutil.move(src_path, dest_path)
        total_freed += size_bytes

    print("\n" + "=" * 70)
    print(f"Done. Approximately {total_freed / (1024*1024):.1f} MB moved to:")
    print(f"  {BACKUP_ROOT}")
    print("=" * 70)
    print("\nNothing was permanently deleted. Review the backup folder,")
    print("then delete it manually once you've confirmed everything is fine:")
    print(f'  Remove-Item "{BACKUP_ROOT}" -Recurse -Force')


if __name__ == "__main__":
    main()
