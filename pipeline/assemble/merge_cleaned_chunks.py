"""
Script 42: Merge Cleaned Chunks Into Final Output Files
=======================================================
After manually cleaning each chunk with an LLM and saving the output as
chunk_*_of_*_DONE.txt, this script merges them back into complete files.

Reads  : AI_Corpus_Editor/CHUNKS/{name}/chunk_*_of_*_DONE.txt
Writes : AI_Corpus_Editor/OUTPUT/{name}.txt

Skips any folder where some _DONE.txt files are still missing.

Usage:
  python scripts/merge_cleaned_chunks.py             # merge all ready folders
  python scripts/merge_cleaned_chunks.py --status    # show progress only
  python scripts/merge_cleaned_chunks.py --name "Cleaned_foo"  # one folder
"""

import re
import sys
import argparse
from pathlib import Path

ROOT       = Path(__file__).parent.parent
CHUNKS_DIR = ROOT / "AI_Corpus_Editor" / "CHUNKS"
OUTPUT_DIR = ROOT / "AI_Corpus_Editor" / "OUTPUT"


def chunk_sort_key(path: Path) -> int:
    """Extract chunk number from filename for correct ordering."""
    m = re.search(r"chunk_(\d+)_of_", path.stem)
    return int(m.group(1)) if m else 0


def get_folder_status(folder: Path) -> dict:
    """Return status information for one chunk folder."""
    chunk_files = sorted(folder.glob("chunk_*_of_*.txt"),  key=chunk_sort_key)
    done_files  = sorted(folder.glob("chunk_*_of_*_DONE.txt"), key=chunk_sort_key)

    # Exclude DONE files from chunk_files list
    chunk_files = [f for f in chunk_files if "_DONE" not in f.name]

    total   = len(chunk_files)
    done    = len(done_files)
    missing = [
        f.name.replace(".txt", "_DONE.txt")
        for f in chunk_files
        if not (folder / f.name.replace(".txt", "_DONE.txt")).exists()
    ]

    return {
        "total":   total,
        "done":    done,
        "missing": missing,
        "ready":   total > 0 and done == total,
    }


def merge_folder(folder: Path, overwrite: bool = False) -> bool:
    """Merge all DONE files in a folder into one output file."""
    out_file = OUTPUT_DIR / (folder.name + ".txt")

    if out_file.exists() and not overwrite:
        print(f"  [SKIP] {folder.name} — output already exists. Use --overwrite to redo.")
        return False

    done_files = sorted(folder.glob("chunk_*_of_*_DONE.txt"), key=chunk_sort_key)

    parts = []
    for df in done_files:
        text = df.read_text(encoding="utf-8").strip()
        if text:
            parts.append(text)

    merged = "\n\n".join(parts)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file.write_text(merged, encoding="utf-8")

    char_count = len(merged)
    print(f"  ✓ {folder.name}")
    print(f"    {len(done_files)} chunks → {char_count:,} chars → {out_file.name}")
    return True


def show_status():
    """Print progress summary across all chunk folders."""
    folders = sorted(CHUNKS_DIR.iterdir()) if CHUNKS_DIR.exists() else []
    if not folders:
        print(f"No chunk folders found in {CHUNKS_DIR}")
        return

    total_files   = 0
    total_chunks  = 0
    done_chunks   = 0
    ready_folders = 0

    print(f"\n{'FOLDER':<50} {'DONE':>6} {'TOTAL':>6} {'STATUS'}")
    print("-" * 75)

    for folder in folders:
        if not folder.is_dir():
            continue
        st = get_folder_status(folder)
        if st["total"] == 0:
            continue

        total_files  += 1
        total_chunks += st["total"]
        done_chunks  += st["done"]

        if st["ready"]:
            status = "READY TO MERGE"
            ready_folders += 1
        elif st["done"] == 0:
            status = "not started"
        else:
            missing_nums = []
            for m in st["missing"]:
                n = re.search(r"chunk_(\d+)_of_", m)
                if n:
                    missing_nums.append(n.group(1))
            status = f"missing: {', '.join(missing_nums[:5])}"
            if len(st["missing"]) > 5:
                status += f" +{len(st['missing']) - 5} more"

        name = folder.name[:48]
        print(f"  {name:<48} {st['done']:>6}/{st['total']:<6} {status}")

    print("-" * 75)
    pct = f"{done_chunks/total_chunks:.0%}" if total_chunks else "0%"
    print(f"  Total: {total_files} files | {done_chunks}/{total_chunks} chunks done ({pct}) | "
          f"{ready_folders} ready to merge")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Merge LLM-cleaned chunk files into final output"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show progress status only, do not merge"
    )
    parser.add_argument(
        "--name", metavar="FOLDER_NAME",
        help="Merge only this specific chunk folder"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-merge even if output already exists"
    )
    args = parser.parse_args()

    if not CHUNKS_DIR.exists():
        print(f"[ERROR] CHUNKS folder not found: {CHUNKS_DIR}")
        print("  Run script 41 first: python scripts/split_for_manual_cleaning.py")
        sys.exit(1)

    if args.status:
        show_status()
        return

    if args.name:
        folder = CHUNKS_DIR / args.name
        if not folder.exists():
            print(f"[ERROR] Folder not found: {folder}")
            sys.exit(1)
        folders = [folder]
    else:
        folders = sorted([f for f in CHUNKS_DIR.iterdir() if f.is_dir()])

    show_status()

    print("Merging ready folders...")
    print("=" * 60)

    merged_count = 0
    skipped_incomplete = 0

    for folder in folders:
        st = get_folder_status(folder)
        if st["total"] == 0:
            continue
        if not st["ready"]:
            if not args.name:
                skipped_incomplete += 1
            else:
                print(f"  [INCOMPLETE] {folder.name}")
                print(f"    Missing: {', '.join(st['missing'])}")
            continue
        if merge_folder(folder, args.overwrite):
            merged_count += 1

    print("=" * 60)
    print(f"Merged: {merged_count} file(s)")
    if skipped_incomplete:
        print(f"Skipped (incomplete): {skipped_incomplete} folder(s)")
    if merged_count:
        print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
