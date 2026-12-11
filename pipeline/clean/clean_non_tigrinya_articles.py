"""
One-Time Cleanup: Remove Non-Tigrinya (Mostly-English) Articles Already Saved
================================================================================
`clean_amharic_ocr`'s original language check tested "text + title" combined for
the presence of ANY Ethiopic character. VOA's 'VOA60' video-caption
pages have a Tigrinya TITLE but a fully English BODY -- so they passed
the old check purely because of the title, and were saved as if they
were real Tigrinya article data. `clean_amharic_ocr` itself has been fixed to
check the article text specifically, with a minimum Ethiopic-character
ratio (not just presence) -- but that fix does not retroactively clean
articles already saved before it existed.

Same safety pattern as dedupe_scraped_articles.py: NOTHING is deleted.
Writes:
  - <name>_language_cleaned.jsonl   -- records that pass the real check
  - <name>_non_tigrinya_removed.jsonl -- records that failed, for review

Your ORIGINAL file is left completely untouched.

Usage:
    python scripts/clean_non_tigrinya_articles.py data/raw/websites/voa_tigrinya/articles.jsonl
    python scripts/clean_non_tigrinya_articles.py data/raw/websites/bbc_tigrinya/articles.jsonl
    python scripts/clean_non_tigrinya_articles.py data/raw/websites/fana_tigrinya/articles.jsonl
"""

import sys
import json
import re
from pathlib import Path

ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f\u2d80-\u2ddf\uab01-\uab2f]")


def is_mostly_ethiopic(text: str, min_ratio: float = 0.3) -> bool:
    """Identical logic to `clean_amharic_ocr`'s is_mostly_ethiopic(), so results
    here are consistent with what the live scraper now enforces going
    forward."""
    if not text or not text.strip():
        return False
    ethiopic_count = len(ETHIOPIC_RE.findall(text))
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return False
    return (ethiopic_count / non_space) >= min_ratio


def clean_file(path: Path, min_ratio: float = 0.3):
    if not path.exists():
        print(f"File not found: {path}")
        return

    cleaned_path = path.with_name(path.stem + "_language_cleaned.jsonl")
    removed_path = path.with_name(path.stem + "_non_tigrinya_removed.jsonl")

    kept = 0
    removed = 0
    malformed = 0

    with open(path, "r", encoding="utf-8") as infile, \
         open(cleaned_path, "w", encoding="utf-8") as keep_file, \
         open(removed_path, "w", encoding="utf-8") as removed_file:

        for line in infile:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                text = record.get("text", "")
            except Exception:
                keep_file.write(line + "\n")
                malformed += 1
                continue

            if is_mostly_ethiopic(text, min_ratio):
                keep_file.write(line + "\n")
                kept += 1
            else:
                removed_file.write(line + "\n")
                removed += 1

    print(f"\n{path.name}:")
    print(f"  Kept (genuinely Tigrinya):     {kept:,}")
    print(f"  Removed (mostly non-Ethiopic): {removed:,}")
    if malformed:
        print(f"  Malformed (kept as-is, flagged): {malformed:,}")
    print(f"  -> {cleaned_path}")
    print(f"  -> {removed_path}  (audit copy of what was removed -- review before trusting)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/clean_non_tigrinya_articles.py <path_to_articles.jsonl> [more paths...]")
        sys.exit(1)

    for arg in sys.argv[1:]:
        clean_file(Path(arg))


if __name__ == "__main__":
    main()
