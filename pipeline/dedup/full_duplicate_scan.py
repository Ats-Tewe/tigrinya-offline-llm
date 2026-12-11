"""
Full cross-folder MD5 duplicate detection across all PDFs in data/raw/books/.
Scans all ~5,000 PDFs and identifies identical files across all folders.
Does NOT modify any files — read-only scan.
Output: logs/full_duplicates_report.json
Run time: ~10-20 minutes for 5,000 PDFs on a normal machine.
"""

import hashlib
import json
import sys
import io
import time
from pathlib import Path
from collections import defaultdict

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

BOOKS_DIR = Path("data/raw/books")
OUTPUT_FILE = Path("logs/full_duplicates_report.json")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def keep_score(path: Path) -> int:
    """
    Higher score = prefer to keep this copy over others in the same duplicate group.
    Logic: organized/categorized folders > Telegram dump; longer descriptive names > short/garbled names.
    """
    score = 0
    name = path.stem
    parts = path.relative_to(BOOKS_DIR).parts

    top_folder = parts[0] if parts else ""

    # Strongly prefer files in organized folders over the Telegram dump
    if "Telegram" not in top_folder:
        score += 300

    # Prefer Amharic/Tigrinya categorized folders over generic ones
    organized = {"01_Amharic", "02_Tigrinya", "Bible_Scripture", "Fiction",
                 "Biography", "History", "Children", "Reference"}
    if top_folder in organized:
        score += 100

    # Longer descriptive name = better (capped at 60 chars to avoid runaway scoring)
    score += min(len(name), 60)

    # Penalize names starting with garbage/telegram formatting chars
    if name and name[0] in "#@={}.":
        score -= 60

    # Penalize Telegram bot/channel tags like @BookChannel or @OLDBOOKSPDF in name
    if "@" in name:
        score -= 40

    # Penalize file copy artifacts: (1), (2), _1, _271269075242, etc.
    if name.endswith(")") and "(" in name[-5:]:
        score -= 40
    if len(name) > 3 and name[-2:] in ("_1", "_2", "_3"):
        score -= 25
    if any(name.endswith(f"_{n}") for n in range(4, 20)):
        score -= 25

    # Penalize very short names (probably poorly named)
    if len(name) < 4:
        score -= 50

    return score


def format_size(bytes_val: int) -> str:
    if bytes_val > 1_073_741_824:
        return f"{bytes_val / 1_073_741_824:.2f} GB"
    return f"{bytes_val / (1024 * 1024):.1f} MB"


def main():
    print("=" * 65)
    print("  Full Duplicate Scan — data/raw/books/")
    print("=" * 65)

    if not BOOKS_DIR.exists():
        print(f"[ERROR] Books directory not found: {BOOKS_DIR}")
        return

    # Gather all PDFs, skip hidden/trash files
    print("\nCollecting PDF list...")
    all_pdfs = [
        f for f in BOOKS_DIR.rglob("*")
        if f.is_file()
        and f.suffix.lower() == ".pdf"
        and not f.name.startswith(".")
        and "_duplicates_backup" not in f.parts
    ]

    total = len(all_pdfs)
    print(f"Found {total} PDFs across all folders.\n")
    print("Hashing files (this takes 10–20 minutes for 5,000 PDFs)...")
    print("Progress is shown every 250 files.\n")

    hash_map: defaultdict[str, list[Path]] = defaultdict(list)
    errors: list[dict] = []
    start_time = time.time()

    for i, pdf in enumerate(all_pdfs):
        if i == 0 or (i + 1) % 250 == 0 or i + 1 == total:
            elapsed = time.time() - start_time
            pct = (i + 1) / total * 100
            eta = (elapsed / (i + 1)) * (total - i - 1) if i > 0 else 0
            print(f"  [{i+1:5d}/{total}]  {pct:5.1f}%  elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m")

        try:
            h = md5_file(pdf)
            hash_map[h].append(pdf)
        except Exception as e:
            errors.append({"file": str(pdf), "error": str(e)})

    elapsed_total = time.time() - start_time

    # Identify duplicate groups
    duplicate_groups = {h: paths for h, paths in hash_map.items() if len(paths) > 1}
    files_to_delete = sum(len(paths) - 1 for paths in duplicate_groups.values())

    # Calculate wasted space
    wasted_bytes = 0
    for paths in duplicate_groups.values():
        scored = sorted(paths, key=keep_score, reverse=True)
        for p in scored[1:]:  # all except the one we keep
            try:
                wasted_bytes += p.stat().st_size
            except Exception:
                pass

    # Count files per top-level folder
    folder_counts: dict[str, int] = {}
    for pdf in all_pdfs:
        top = pdf.relative_to(BOOKS_DIR).parts[0]
        folder_counts[top] = folder_counts.get(top, 0) + 1

    # Build the full report
    report: dict = {
        "summary": {
            "total_pdfs_scanned": total,
            "unique_content_items": len(hash_map),
            "duplicate_groups": len(duplicate_groups),
            "files_to_delete": files_to_delete,
            "space_wasted": format_size(wasted_bytes),
            "scan_errors": len(errors),
            "scan_time_minutes": round(elapsed_total / 60, 1),
        },
        "folder_counts": dict(sorted(folder_counts.items())),
        "groups": [],
        "errors": errors,
    }

    for h, paths in sorted(duplicate_groups.items(), key=lambda x: -len(x[1])):
        scored = sorted(paths, key=keep_score, reverse=True)
        keep_path = scored[0]
        delete_paths = scored[1:]

        try:
            size_mb = round(keep_path.stat().st_size / (1024 * 1024), 2)
        except Exception:
            size_mb = 0

        report["groups"].append({
            "copies": len(paths),
            "size_mb": size_mb,
            "keep": str(keep_path.relative_to(BOOKS_DIR)),
            "delete": [str(p.relative_to(BOOKS_DIR)) for p in delete_paths],
        })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Print summary
    print(f"\n{'='*65}")
    print(f"  SCAN COMPLETE")
    print(f"{'='*65}")
    print(f"  Total PDFs scanned    : {total:,}")
    print(f"  Unique content items  : {len(hash_map):,}")
    print(f"  Duplicate groups      : {len(duplicate_groups):,}")
    print(f"  Files to remove       : {files_to_delete:,}")
    print(f"  Space wasted          : {format_size(wasted_bytes)}")
    print(f"  Scan errors           : {len(errors)}")
    print(f"  Scan time             : {elapsed_total/60:.1f} minutes")
    print(f"  Report saved to       : {OUTPUT_FILE}")
    print(f"{'='*65}")
    print(f"\nFiles by folder:")
    for folder, count in sorted(folder_counts.items(), key=lambda x: -x[1]):
        print(f"  {count:5d}  {folder}")
    print(f"\nNext step: run  scripts/reorganize_and_clean.py")


if __name__ == "__main__":
    main()
