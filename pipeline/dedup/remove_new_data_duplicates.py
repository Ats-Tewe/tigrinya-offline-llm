"""
Remove Redundant "New data" Copies
====================================
These two items were manually downloaded to independently verify a
data-corruption question. That verification is complete and both
canonical files are confirmed clean:

  - data/raw/huggingface/tigrinya_squad.jsonl   (46,737 records, verified clean)
  - data/raw/huggingface/amharic_corpus.jsonl   (707,242 records, verified clean
                                                  after quarantining 407 bad lines)

The "New data" copies below contain the same underlying content and are
no longer needed. This script does NOT delete anything — it MOVES both
items into a "_duplicates_removed" folder at the project root so you can
do a final check before permanently deleting.

NOTE: The "All datasets\\Fine_Tuning" and "All datasets\\Pretraining"
folders are intentionally left untouched — those are a deliberate
organizational choice (same dataset kept in both folders for clarity
on which training phase uses it) and are NOT touched by this script.

Run:
    python scripts/remove_new_data_duplicates.py
"""

import os
import shutil

BASE = r"F:\Amharic - Tigrigna Project"
BACKUP_ROOT = os.path.join(BASE, "_duplicates_removed")

ITEMS_TO_MOVE = [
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
    print("REMOVING REDUNDANT 'New data' COPIES")
    print("(All datasets/Fine_Tuning and Pretraining are NOT touched)")
    print("=" * 70)

    total_freed = 0

    for src_path, description in ITEMS_TO_MOVE:
        if not os.path.exists(src_path):
            print(f"\n[SKIP] Not found: {src_path}")
            continue

        size_bytes = get_folder_size(src_path) if os.path.isdir(src_path) else os.path.getsize(src_path)
        size_mb = size_bytes / (1024 * 1024)

        rel_name = os.path.basename(src_path)
        dest_path = os.path.join(BACKUP_ROOT, rel_name)

        print(f"\n[MOVE] {src_path}")
        print(f"       Reason: {description}")
        print(f"       Size: {size_mb:.1f} MB")
        print(f"       -> {dest_path}")

        shutil.move(src_path, dest_path)
        total_freed += size_bytes

    # Remove the now-empty "New data" folder itself, if empty
    new_data_folder = os.path.join(BASE, "New data")
    if os.path.exists(new_data_folder) and not os.listdir(new_data_folder):
        os.rmdir(new_data_folder)
        print(f"\n[CLEANUP] Removed now-empty folder: {new_data_folder}")

    print("\n" + "=" * 70)
    print(f"Done. {total_freed / (1024*1024):.1f} MB moved to:")
    print(f"  {BACKUP_ROOT}")
    print("=" * 70)
    print("\nNothing was permanently deleted yet. Once you've confirmed")
    print("everything is fine, permanently delete the backup with:")
    print(f'  Remove-Item "{BACKUP_ROOT}" -Recurse -Force')


if __name__ == "__main__":
    main()
