"""
Flag Likely-Amharic Contamination in TGHAT Tigrinya Data
=====================================================================
FINDING: tghat.com's WordPress REST API returns posts from ALL of the
site's language sections at once (the site has parallel Tigrinya/
Amharic/English sections, e.g. '/home-tigrinya/'). The existing
is_mostly_ethiopic() check can't distinguish Amharic from Tigrinya --
both use the same Ethiopic script family -- so some Amharic articles
slipped through as if they were Tigrinya. Confirmed directly: at least
one saved article's title used unambiguous Amharic grammar (the "ye-"
possessive prefix combined with "newe"/"copula" or the "'ende-'"
subjunctive prefix -- patterns that don't occur this way in Tigrinya).

METHOD -- DELIBERATELY CONSERVATIVE: requires TWO DISTINCT strong
Amharic signal types to co-occur (a repeated word-initial prefix
pattern, PLUS a complete standalone copula or subjunctive-prefix word),
not just one ambiguous marker. Tested directly against real Tigrinya
text containing a coincidentally similar-looking word and confirmed
NOT to false-positive on it. This will not catch every Amharic
article that slipped through (a single weak signal is deliberately
not enough to flag) -- an under-catch is intentional and far
preferable to falsely discarding genuine Tigrinya content.

SAFETY: nothing is silently deleted. Flagged records are moved to a
separate audit file for your own review, since this is a genuinely
hard linguistic judgment call better made by a fluent reader than by
a heuristic alone.

Usage:
    python scripts/flag_tghat_amharic_contamination.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "websites" / "tghat_tigrinya" / "articles.jsonl"
FLAGGED_FILE = ROOT / "data" / "raw" / "websites" / "tghat_tigrinya" / "articles_flagged_amharic.jsonl"

AMHARIC_PREFIX_RE = re.compile(r'(?:^|\s)\u12e8[\u1200-\u137f]')
AMHARIC_COPULA_RE = re.compile(r'(?:^|\s)(?:\u1290\u12cd|\u1293\u1275|\u1293\u129b)(?=\s|$|[\u1362\u1363!?])')
AMHARIC_SUBJUNCTIVE_RE = re.compile(r'(?:^|\s)\u12a5\u1295\u12f5[\u1200-\u137f]')


def looks_amharic(text: str, min_words: int = 5) -> bool:
    words = text.split()
    if len(words) < min_words:
        return False
    has_prefix = len(AMHARIC_PREFIX_RE.findall(text)) >= 2
    has_copula = len(AMHARIC_COPULA_RE.findall(text)) >= 1
    has_subjunctive = len(AMHARIC_SUBJUNCTIVE_RE.findall(text)) >= 1
    return has_prefix and (has_copula or has_subjunctive)


def main():
    if not RAW_FILE.exists():
        print(f"[ERROR] {RAW_FILE} not found")
        return

    kept = []
    flagged = []

    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            check_text = record.get("title", "") + " " + record.get("text", "")
            if looks_amharic(check_text):
                flagged.append(record)
            else:
                kept.append(record)

    with open(RAW_FILE, "w", encoding="utf-8") as f:
        for record in kept:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(FLAGGED_FILE, "w", encoding="utf-8") as f:
        for record in flagged:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Kept: {len(kept):,} records (confirmed or likely Tigrinya)")
    print(f"Flagged as likely Amharic: {len(flagged):,} records -- moved to {FLAGGED_FILE.name}")
    print(f"\nNote: this is a conservative filter -- it catches confident cases only.")
    print(f"Worth skimming {FLAGGED_FILE.name} yourself to confirm, and worth a spot-check")
    print(f"of a few remaining 'kept' titles too, since weaker Amharic signals may still")
    print(f"have slipped through undetected.")
    for r in flagged[:20]:
        print(f"  [FLAGGED] {r.get('title', '')[:70]}")


if __name__ == "__main__":
    main()
