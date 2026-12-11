"""
Reorganizes data/raw/books/ into a clean language-based structure
and moves duplicates to a backup folder (NOT permanently deleted — reversible).

NEW STRUCTURE:
  data/raw/books/
  ├── 01_Amharic/
  │   ├── Bible_Scripture/       ← from Bible_Scripture/
  │   ├── Biography/             ← from Biography/
  │   ├── Children/              ← from Children/
  │   ├── Family_and_Marriage/   ← from Family_and_Marriage/
  │   ├── Fiction/               ← from Fiction/
  │   ├── History/               ← from History/
  │   ├── Islam/                 ← from Islam/
  │   ├── Reference/             ← from Reference/
  │   ├── Teachers/              ← from Teachers/
  │   └── Various/               ← merged: typicalethiopian_books + Various_Ethiopian_Languages
  ├── 02_Tigrinya/
  │   ├── GoodAmharicBooks/      ← from Tigrinya_GoodAmharicBooks/
  │   ├── InternetArchive/       ← from Tigrinya_InternetArchive/
  │   └── Orthodox/              ← merged: Tigrinya_MyOrthodoxBooks/ + geezorg_ebooks/
  └── 03_Telegram_Mixed/         ← from Telegram_Betemetsahfti/ (2,844 books, mixed language)

SAFETY:
  - Duplicates are moved to _duplicates_backup/ (NOT deleted). You can review and delete manually.
  - Run with DRY_RUN = True first (default) to preview all moves without touching files.
  - Set DRY_RUN = False to actually execute.

REQUIREMENT: Run full_duplicate_scan.py first to generate logs/full_duplicates_report.json
"""

import json
import shutil
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

BOOKS_DIR = Path("data/raw/books")
REPORT_FILE = Path("logs/full_duplicates_report.json")
BACKUP_DIR = BOOKS_DIR / "_duplicates_backup"

# ─── SET TO False TO ACTUALLY MOVE FILES ───────────────────────────────────
DRY_RUN = False
# ───────────────────────────────────────────────────────────────────────────

# Map: current folder name → new relative path inside BOOKS_DIR
FOLDER_MAP: dict[str, str] = {
    "Bible_Scripture":             "01_Amharic/Bible_Scripture",
    "Biography":                   "01_Amharic/Biography",
    "Children":                    "01_Amharic/Children",
    "Family_and_Marriage":         "01_Amharic/Family_and_Marriage",
    "Fiction":                     "01_Amharic/Fiction",
    "History":                     "01_Amharic/History",
    "Islam":                       "01_Amharic/Islam",
    "Reference":                   "01_Amharic/Reference",
    "Teachers":                    "01_Amharic/Teachers",
    "typicalethiopian_books":      "01_Amharic/Various",
    "Various_Ethiopian_Languages": "01_Amharic/Various",
    "Tigrinya_GoodAmharicBooks":   "02_Tigrinya/GoodAmharicBooks",
    "Tigrinya_InternetArchive":    "02_Tigrinya/InternetArchive",
    "Tigrinya_MyOrthodoxBooks":    "02_Tigrinya/Orthodox",
    "geezorg_ebooks":              "02_Tigrinya/Orthodox",
    "Telegram_Betemetsahfti":      "03_Telegram_Mixed",
}


def safe_move(src: Path, dst: Path) -> bool:
    """
    Move src → dst. If dst already exists, appends _2, _3, ... to avoid overwriting.
    In DRY_RUN mode, only prints what would happen.
    """
    if dst.exists():
        stem, suffix, counter = dst.stem, dst.suffix, 2
        while dst.exists():
            dst = dst.with_name(f"{stem}_{counter}{suffix}")
            counter += 1

    if DRY_RUN:
        rel_src = src.relative_to(BOOKS_DIR) if src.is_relative_to(BOOKS_DIR) else src
        rel_dst = dst.relative_to(BOOKS_DIR) if dst.is_relative_to(BOOKS_DIR) else dst
        print(f"    [DRY] {rel_src}  →  {rel_dst}")
        return True

    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return True
    except Exception as e:
        print(f"    [ERROR] Could not move {src.name}: {e}")
        return False


def main():
    mode = "DRY RUN — preview only, no files moved" if DRY_RUN else "LIVE — files will be moved"
    print("=" * 65)
    print(f"  Book Reorganization — {mode}")
    print("=" * 65)

    # ── Step 1: Load duplicate report ──────────────────────────────────────
    if not REPORT_FILE.exists():
        print(f"\n[ERROR] Duplicate report not found: {REPORT_FILE}")
        print("  Please run scripts/full_duplicate_scan.py first.")
        return

    with open(REPORT_FILE, "r", encoding="utf-8") as f:
        report = json.load(f)

    total_to_backup = report["summary"]["files_to_delete"]
    print(f"\nDuplicate report loaded: {total_to_backup} files to move to backup.\n")

    # ── Step 2: Move duplicates to backup ──────────────────────────────────
    print(f"Step 1 of 3: Moving duplicates → _duplicates_backup/")
    print(f"  (Files are NOT deleted — you can restore from backup at any time)\n")

    backed_up = 0
    already_gone = 0

    for group in report["groups"]:
        for del_rel in group["delete"]:
            src = BOOKS_DIR / del_rel
            if not src.exists():
                already_gone += 1
                continue
            dst = BACKUP_DIR / del_rel
            if safe_move(src, dst):
                backed_up += 1

    print(f"\n  → {backed_up} duplicates moved to backup")
    if already_gone:
        print(f"  → {already_gone} were already removed (skipped)")

    # ── Step 3: Reorganize folders ─────────────────────────────────────────
    print(f"\nStep 2 of 3: Reorganizing into clean folder structure...")

    moved_total = 0
    folder_stats: dict[str, int] = {}

    for old_folder, new_folder_rel in FOLDER_MAP.items():
        old_path = BOOKS_DIR / old_folder
        if not old_path.exists():
            print(f"\n  [SKIP] {old_folder}/ — not found")
            continue

        # Only move PDF files; skip hidden/trash files
        pdfs = [
            f for f in old_path.rglob("*")
            if f.is_file()
            and f.suffix.lower() == ".pdf"
            and not f.name.startswith(".")
        ]

        if not pdfs:
            print(f"\n  [EMPTY] {old_folder}/ — no PDFs to move")
            continue

        new_path = BOOKS_DIR / new_folder_rel
        print(f"\n  {old_folder}/  ({len(pdfs)} PDFs)  →  {new_folder_rel}/")

        count = 0
        for pdf in pdfs:
            dst = new_path / pdf.name
            if safe_move(pdf, dst):
                count += 1

        folder_stats[old_folder] = count
        moved_total += count

    # ── Step 4: Remove now-empty old folders ───────────────────────────────
    print(f"\nStep 3 of 3: Cleaning up empty source folders...")

    for old_folder in FOLDER_MAP.keys():
        old_path = BOOKS_DIR / old_folder
        if not old_path.exists():
            continue

        # Count all remaining files (non-hidden)
        remaining = [
            f for f in old_path.rglob("*")
            if f.is_file() and not f.name.startswith(".")
        ]

        if not remaining:
            if DRY_RUN:
                print(f"  [DRY] REMOVE empty folder: {old_folder}/")
            else:
                try:
                    shutil.rmtree(str(old_path))
                    print(f"  [REMOVED] {old_folder}/")
                except Exception as e:
                    print(f"  [ERROR] Could not remove {old_folder}/: {e}")
        else:
            print(f"  [KEPT] {old_folder}/ — {len(remaining)} non-PDF items remain (not moved)")

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  SUMMARY ({mode})")
    print(f"{'='*65}")
    print(f"  Duplicates moved to backup : {backed_up}")
    print(f"  PDFs reorganized           : {moved_total}")

    if DRY_RUN:
        print(f"""
  ┌─ NEXT STEP ──────────────────────────────────────────────┐
  │  If the preview above looks correct, open this script    │
  │  and change:  DRY_RUN = True  →  DRY_RUN = False         │
  │  Then run it again to apply all changes.                 │
  └──────────────────────────────────────────────────────────┘""")
    else:
        print(f"""
  New structure in data/raw/books/:
    01_Amharic/         — Amharic books organized by category
    02_Tigrinya/        — Tigrinya books
    03_Telegram_Mixed/  — 2,844 mixed books from Telegram
    _duplicates_backup/ — backup of removed duplicates (safe to delete later)

  Next step: run  scripts/17_extract_pdf_text.py""")

    print(f"{'='*65}")


if __name__ == "__main__":
    main()
