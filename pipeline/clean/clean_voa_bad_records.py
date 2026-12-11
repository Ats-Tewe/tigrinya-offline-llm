"""
Remove Known Bad/Junk Records from VOA Tigrinya Raw Data
=====================================================================
Confirmed by direct inspection of the actual file: 4 bad records exist,
none of them real articles:
  1. Empty text field (extraction found literally nothing)
  2. Text that's just the title repeated/contained within it (no real
     content -- confirmed via a substring check, not just exact
     equality, since the real bad record had a title PREFIX the text
     didn't include)
  3-4. Text containing ONLY UI chrome ("Share" button label +
       copyright notice), picked up by the last-resort fallback tier
       before it had a minimum-length guard (now fixed in `clean_amharic_ocr`
       for future runs -- this cleans up what's already saved)

SAFETY: nothing is silently discarded -- removed records are written
to a companion file for audit, matching this project's convention.

Usage:
    python scripts/clean_voa_bad_records.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "websites" / "voa_tigrinya" / "articles.jsonl"
REMOVED_FILE = ROOT / "data" / "raw" / "websites" / "voa_tigrinya" / "articles_removed_junk.jsonl"


def is_bad_record(record: dict) -> str:
    """Returns a reason string if bad, empty string if fine."""
    text = (record.get("text") or "").strip()
    title = (record.get("title") or "").strip()

    if not text:
        return "empty_text"

    if title and len(text) < 60 and text in title:
        return "text_is_substring_of_title"

    # Known UI-chrome-only boilerplate (Share button + copyright notice),
    # with no real article content at all -- very short and matches
    # this exact confirmed pattern.
    if len(text) < 80 and ("ኣካፍል" in text) and ("ዝተሓለወ" in text):
        return "ui_chrome_only"

    return ""


def main():
    if not RAW_FILE.exists():
        print(f"[ERROR] {RAW_FILE} not found")
        return

    kept = []
    removed = []

    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            reason = is_bad_record(record)
            if reason:
                record["_removed_reason"] = reason
                removed.append(record)
            else:
                kept.append(record)

    with open(RAW_FILE, "w", encoding="utf-8") as f:
        for record in kept:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(REMOVED_FILE, "w", encoding="utf-8") as f:
        for record in removed:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Kept: {len(kept):,} records")
    print(f"Removed: {len(removed):,} records (see {REMOVED_FILE.name} for audit)")
    for r in removed:
        print(f"  [{r['_removed_reason']}] {r.get('url', '')}")


if __name__ == "__main__":
    main()
