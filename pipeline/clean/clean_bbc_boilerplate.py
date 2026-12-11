"""
One-Time Cleanup: Strip BBC Boilerplate from Already-Scraped Articles
=========================================================================
`clean_amharic_ocr` (and `clean_left_files`) now strip known BBC website boilerplate
patterns at scrape time -- photo-credit captions (Tigrinya and Amharic
site UI label variants), the 'Most Read' widget marker, and the
trailing copyright/external-links footer. That fix does NOT
retroactively clean articles already saved before it existed (e.g.
your existing 6,991 BBC Tigrinya articles).

Same safety pattern as the earlier dedupe/language-cleanup scripts:
NOTHING is deleted. Writes:
  - <name>_boilerplate_cleaned.jsonl  -- every record, with boilerplate
                                          stripped from the "text" field
  - <name>_boilerplate_diff_sample.jsonl -- a sample of before/after
                                          pairs where something was
                                          actually removed, so you can
                                          spot-check the fix worked
                                          correctly before trusting it

Your ORIGINAL file is left completely untouched. Once you've reviewed
the diff sample and are satisfied, manually replace the original with
the _boilerplate_cleaned.jsonl version, same as the earlier cleanup
scripts.

Usage:
    python scripts/clean_bbc_boilerplate.py data/raw/websites/bbc_tigrinya/articles.jsonl
    python scripts/clean_bbc_boilerplate.py data/raw/websites/bbc_amharic/articles.jsonl
"""

import sys
import json
import re
from pathlib import Path


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_bbc_boilerplate(text: str) -> str:
    """Identical logic to `clean_amharic_ocr`/15's strip_bbc_boilerplate() (after
    the fix for the greedy 'End of' pattern that was found, via direct
    testing, to eat real article content), so results here are
    consistent with what the live scrapers now enforce going forward."""
    text = re.sub(r"ምንጪ\s*ስእሊ,\s*[A-Za-z0-9/&.,'\-\s]*", "", text)
    text = re.sub(r"የፎቶው\s*ባለመብት,\s*[A-Za-z0-9/&.,'\-\s]*", "", text)
    text = re.sub(r"End of\s+(?:ብዙ\s+የተነበቡ|ብዙሕ\s+ዝተነበበ(?:\s+ጽሑፍ)?)", "", text)
    text = re.sub(r"\u00a9\s*20\d\d.*$", "", text, flags=re.DOTALL)
    return clean_text(text)


def clean_file(path: Path, diff_sample_size: int = 30):
    if not path.exists():
        print(f"File not found: {path}")
        return

    cleaned_path = path.with_name(path.stem + "_boilerplate_cleaned.jsonl")
    diff_sample_path = path.with_name(path.stem + "_boilerplate_diff_sample.jsonl")

    total = 0
    changed = 0
    malformed = 0
    diff_samples = []

    with open(path, "r", encoding="utf-8") as infile, \
         open(cleaned_path, "w", encoding="utf-8") as out_file:

        for line in infile:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                record = json.loads(line)
                original_text = record.get("text", "")
            except Exception:
                out_file.write(line + "\n")
                malformed += 1
                continue

            cleaned = strip_bbc_boilerplate(original_text)

            if cleaned != original_text:
                changed += 1
                if len(diff_samples) < diff_sample_size:
                    diff_samples.append({
                        "url": record.get("url"),
                        "before": original_text,
                        "after": cleaned,
                    })
                record["text"] = cleaned

            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(diff_sample_path, "w", encoding="utf-8") as f:
        for sample in diff_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"\n{path.name}:")
    print(f"  Total records:        {total:,}")
    print(f"  Modified (boilerplate stripped): {changed:,}")
    print(f"  Unchanged:            {total - changed - malformed:,}")
    if malformed:
        print(f"  Malformed (kept as-is, flagged): {malformed:,}")
    print(f"  -> {cleaned_path}")
    print(f"  -> {diff_sample_path}  (up to {diff_sample_size} before/after examples -- review these)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/clean_bbc_boilerplate.py <path_to_articles.jsonl> [more paths...]")
        sys.exit(1)

    for arg in sys.argv[1:]:
        clean_file(Path(arg))


if __name__ == "__main__":
    main()
