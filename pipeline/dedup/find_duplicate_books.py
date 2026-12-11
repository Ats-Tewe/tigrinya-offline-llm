"""
Compare root files vs subfolder files in each books category.
Uses MD5 hash to confirm actual duplicates (same binary content).
Reports findings — does NOT delete anything.
"""

import io
import sys
import hashlib
from pathlib import Path
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

BOOKS_DIR = Path("data/raw/books")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    confirmed_duplicates: list[tuple[Path, Path]] = []   # (root_file, subfolder_file)
    subfolder_only: list[Path] = []
    root_only: list[Path] = []

    categories = [d for d in BOOKS_DIR.iterdir() if d.is_dir()]

    for cat in sorted(categories):
        root_files = [f for f in cat.iterdir() if f.is_file()]
        subfolder_files = [f for f in cat.rglob("*") if f.is_file() and f.parent != cat]

        if not subfolder_files:
            continue

        print(f"\n{'='*60}")
        print(f"  {cat.name}")
        print(f"  Root: {len(root_files)} files  |  Subfolders: {len(subfolder_files)} files")
        print(f"{'='*60}")

        # Build hash map of root files
        print("  Hashing root files...")
        root_hash_map: dict[str, Path] = {}
        for f in root_files:
            try:
                root_hash_map[md5(f)] = f
            except Exception as e:
                print(f"  [ERROR] {f.name}: {e}")

        # Compare each subfolder file against root hashes
        cat_confirmed = 0
        cat_unique = 0
        for sf in subfolder_files:
            try:
                h = md5(sf)
                if h in root_hash_map:
                    root_match = root_hash_map[h]
                    print(f"  DUP  {sf.relative_to(cat)}  ==  {root_match.name}")
                    confirmed_duplicates.append((root_match, sf))
                    cat_confirmed += 1
                else:
                    print(f"  UNIQUE (subfolder only): {sf.relative_to(cat)}")
                    subfolder_only.append(sf)
                    cat_unique += 1
            except Exception as e:
                print(f"  [ERROR] {sf.name}: {e}")

        print(f"  -> {cat_confirmed} duplicates, {cat_unique} unique subfolder files")

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"  Confirmed duplicates : {len(confirmed_duplicates)}")
    print(f"  Unique subfolder files (not in root): {len(subfolder_only)}")
    print(f"{'='*60}")

    if subfolder_only:
        print("\n  Files only in subfolders (would be LOST if subfolders deleted):")
        for f in subfolder_only:
            print(f"    {f.relative_to(BOOKS_DIR)}")


if __name__ == "__main__":
    main()
