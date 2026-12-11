"""
Script 18: Per-folder cleanup of extracted text.

Run immediately after extract_text.py for each folder.

Two problems fixed:

  1. Garbage files — deleted automatically.
     Detection: a "clean line" has ≥ 2 Ethiopic words (3+ chars) and
     < 12% junk symbols (=<>%$#&|{}[]@~^*+/\\0-9).
     Files where < 30% of non-empty lines are clean → deleted.
     These are legacy-font PDFs where Tesseract produced meaningless output.

  2. Legacy A/E/I encoding — fixed in-place.
     Older Amharic PDFs used Latin A/E/I in place of አ/እ/ኢ.
     Replaced when the Latin char is immediately adjacent to Ethiopic chars.
     Example: "Aማርኛ" → "አማርኛ", "Eምነት" → "እምነት", "Iትዮጵያ" → "ኢትዮጵያ"

Usage:
  python scripts/clean_text.py --folder geezorg_ebooks
  python scripts/clean_text.py --folder geezorg_ebooks --dry-run
"""

import argparse
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT    = Path(__file__).parent.parent
OUT_DIR = ROOT / "data" / "processed" / "extracted_text"

ETH_RE      = re.compile(r"[ሀ-፿]")
ETH_WORD_RE = re.compile(r"[ሀ-፿]{3,}")
# Junk = symbols + digits that appear in OCR garbage but not in real Ethiopic text
JUNK_RE     = re.compile(r"[=<>%$#&|{}\[\]@~^*+/\\0-9]")
LEGACY_RE   = re.compile(r"[AEI]+(?=[ሀ-፿])|(?<=[ሀ-፿])[AEI]+")
LEGACY_MAP  = str.maketrans("AEI", "አእኢ")

DELETE_RATIO = 0.30   # < 30%  clean lines → delete automatically
REVIEW_RATIO = 0.60   # 30–60% clean lines → keep but warn (manual review)


def is_clean_line(line: str):
    """
    Returns True (clean), False (garbage), or None (blank — skip).
    Clean = ≥ 2 Ethiopic words (3+ chars)
            AND junk-symbol+digit ratio < 12%
            AND Ethiopic chars make up ≥ 55% of all chars on the line.
    """
    stripped = line.strip()
    if not stripped:
        return None
    eth_words = len(ETH_WORD_RE.findall(stripped))
    if eth_words < 2:
        return False
    total = len([c for c in stripped if not c.isspace()])
    if total == 0:
        return False
    junk     = len(JUNK_RE.findall(stripped))
    eth_chars = len(ETH_RE.findall(stripped))
    return (junk / total < 0.12) and (eth_chars / total >= 0.55)


def file_quality(text: str):
    """Returns (clean_count, total_nonempty, clean_ratio)."""
    results = [is_clean_line(ln) for ln in text.split("\n")]
    total   = sum(1 for r in results if r is not None)
    clean   = sum(1 for r in results if r is True)
    ratio   = clean / total if total else 0.0
    return clean, total, ratio


def classify(ratio: float) -> str:
    if ratio < DELETE_RATIO:  return "DELETE"
    if ratio < REVIEW_RATIO:  return "REVIEW"
    return "KEEP"


def fix_legacy_encoding(text: str) -> str:
    """Replace A/E/I → አ/እ/ኢ when immediately adjacent to Ethiopic chars."""
    return LEGACY_RE.sub(lambda m: m.group().translate(LEGACY_MAP), text)


def main():
    parser = argparse.ArgumentParser(
        description="Clean extracted text: remove garbage files, fix legacy A/E/I encoding"
    )
    parser.add_argument("--folder", required=True,
                        help="Subfolder name under data/processed/extracted_text/")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would happen without making any changes")
    cfg = parser.parse_args()

    folder_path = OUT_DIR / cfg.folder
    if not folder_path.exists():
        print(f"ERROR: Not found: {folder_path}")
        sys.exit(1)

    txt_files = sorted(folder_path.rglob("*.txt"))
    prefix = "[DRY RUN] " if cfg.dry_run else ""
    print(f"{prefix}Cleaning {len(txt_files)} files in {cfg.folder}/\n")

    deleted = fixed = kept = reviewed = 0

    for path in txt_files:
        text   = path.read_text(encoding="utf-8")
        clean, total, ratio = file_quality(text)
        name   = path.name
        action = classify(ratio)

        # ── Garbage → delete ──────────────────────────────────────────────
        if action == "DELETE":
            if not cfg.dry_run:
                path.unlink()
            deleted += 1
            print(f"  ✗  {name:<50}  {clean}/{total} lines ({ratio:.0%})  → DELETED")
            continue

        # ── Suspicious → keep but warn ────────────────────────────────────
        if action == "REVIEW":
            reviewed += 1
            print(f"  ?  {name:<50}  {clean}/{total} lines ({ratio:.0%})  → REVIEW (check manually)")
            # Still apply A/E/I fix on suspicious files
            cleaned = fix_legacy_encoding(text)
            changes = sum(1 for a, b in zip(text, cleaned) if a != b)
            if changes and not cfg.dry_run:
                path.write_text(cleaned, encoding="utf-8")
            continue

        # ── Good file → fix legacy A/E/I encoding ────────────────────────
        cleaned = fix_legacy_encoding(text)
        changes = sum(1 for a, b in zip(text, cleaned) if a != b)

        if changes:
            if not cfg.dry_run:
                path.write_text(cleaned, encoding="utf-8")
            fixed += 1
            print(f"  ✎  {name:<50}  {changes} A/E/I replacements  → FIXED")
        else:
            kept += 1
            print(f"  ✓  {name:<50}  {clean}/{total} lines ({ratio:.0%})")

    print(f"\n{prefix}Result:  {kept} kept  |  {fixed} fixed  |  {reviewed} review  |  {deleted} deleted")
    if reviewed:
        print(f"  ↳  Open REVIEW files and delete if content is unreadable garbage.")
    print(f"{prefix}Output:  {folder_path}")


if __name__ == "__main__":
    main()
