#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Corpus Deduplication Script
Scans cleaned txt folders and removes duplicates in two passes:

  Pass 1 — Filename duplicates
      Finds "name(1).txt" / "name(2).txt" pairs.
      Keeps the LARGER file under the canonical name.
      (Larger = more training content survived cleaning.)

  Pass 2 — Content duplicates
      Hashes every remaining file.
      If two files with DIFFERENT names share the same hash,
      keeps the first one found and deletes the rest.

Scans every category subfolder under CLEANED_DIR automatically.

Run:
  python scripts\\dedup_corpus.py
"""

import os
import re
import hashlib
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = r"F:\Amharic - Tigrigna Project"
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned", "ocr")
DRY_RUN     = False   # Set True to preview only, no files deleted/renamed

# ── Helpers ───────────────────────────────────────────────────────────────────
def file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_stem(name: str) -> str:
    """Strip Windows (1), (2) … suffixes from a stem."""
    return re.sub(r'\s*\(\d+\)$', '', name)


def resolve_filename_dupes(folder: Path, log: list) -> int:
    """
    Pass 1: find name(N).txt pairs, keep the larger file, delete the smaller.
    Returns number of files removed.
    """
    removed = 0
    txt_files = list(folder.glob('*.txt'))

    # Group by canonical stem
    groups: dict[str, list[Path]] = {}
    for f in txt_files:
        stem = canonical_stem(f.stem)
        groups.setdefault(stem, []).append(f)

    for stem, files in groups.items():
        if len(files) < 2:
            continue

        # Sort: largest first
        files.sort(key=lambda p: p.stat().st_size, reverse=True)
        keeper = files[0]
        canonical_name = stem + keeper.suffix  # e.g. Cleaned_head.txt

        # If the largest is not already named canonically, rename it
        if keeper.name != canonical_name:
            canonical_path = folder / canonical_name
            if canonical_path.exists():
                canonical_path.unlink() if not DRY_RUN else None
                log.append(f"  [P1] DELETED  {canonical_path.name} (smaller, replaced by {keeper.name})")
            if not DRY_RUN:
                keeper.rename(canonical_path)
            log.append(f"  [P1] RENAMED  {keeper.name} -> {canonical_name}")
            keeper = canonical_path

        # Delete all others
        for loser in files[1:]:
            if loser == keeper:
                continue
            log.append(f"  [P1] DELETED  {loser.name} "
                       f"({loser.stat().st_size} bytes < {keeper.stat().st_size} bytes)")
            if not DRY_RUN:
                loser.unlink()
            removed += 1

    return removed


def resolve_content_dupes(folder: Path, log: list) -> int:
    """
    Pass 2: hash every remaining file; delete content-identical files
    that have different names (true duplicates from multiple cleaning runs).
    Returns number of files removed.
    """
    removed = 0
    seen_hashes: dict[str, Path] = {}

    for f in sorted(folder.glob('*.txt')):
        h = file_hash(str(f))
        if h in seen_hashes:
            first = seen_hashes[h]
            log.append(f"  [P2] DELETED  {f.name}  (identical content to {first.name})")
            if not DRY_RUN:
                f.unlink()
            removed += 1
        else:
            seen_hashes[h] = f

    return removed


# ── Main ──────────────────────────────────────────────────────────────────────
def run():
    print(f"{'DRY RUN — ' if DRY_RUN else ''}Scanning: {CLEANED_DIR}\n")

    if not os.path.isdir(CLEANED_DIR):
        print(f"ERROR: Directory not found: {CLEANED_DIR}")
        return

    grand_p1 = grand_p2 = grand_total = 0

    # Walk every language and category subfolder
    for lang_entry in sorted(os.scandir(CLEANED_DIR), key=lambda e: e.name):
        if not lang_entry.is_dir():
            continue
        lang = lang_entry.name

        for cat_entry in sorted(os.scandir(lang_entry.path), key=lambda e: e.name):
            if not cat_entry.is_dir():
                continue
            folder = Path(cat_entry.path)
            total_before = len(list(folder.glob('*.txt')))
            log = []

            p1 = resolve_filename_dupes(folder, log)
            p2 = resolve_content_dupes(folder, log)
            total_after  = len(list(folder.glob('*.txt')))

            label = f"{lang}/{cat_entry.name}"
            if p1 + p2 == 0:
                print(f"  {label:<40} OK  ({total_before} files, no duplicates)")
            else:
                print(f"\n  {label}")
                print(f"  {'-'*55}")
                for line in log:
                    print(line)
                print(f"  Before: {total_before} files  →  After: {total_after} files  "
                      f"(removed {p1} filename dupes + {p2} content dupes)")

            grand_p1    += p1
            grand_p2    += p2
            grand_total += p1 + p2

    print(f"\n{'='*60}")
    print(f"Total removed: {grand_p1} filename duplicates + {grand_p2} content duplicates")
    print(f"Grand total  : {grand_total} files removed")
    if DRY_RUN:
        print("(DRY RUN — no files were actually changed)")


if __name__ == '__main__':
    run()
