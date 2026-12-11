"""
`clean_hplt_second_pass`: Second Cleaning Pass for hplt_tigrinya_training_ready.jsonl
=======================================================================
Script 40 cleaned the main ERENA/democrasia.org boilerplate, but a
diagnostic after consolidation revealed three more site-specific patterns
that survived:

  1. assenna.com (23 records)
     - SliderPro widget: "- 300true dots bottomright ..." / "- 5000 random"
     - Sidebar: "Announcements", "Recent Comments", "Radio Assenna is best heard"
     - "Category Archives: [name]", "Subscribe to ASSENNA YouTube..."
     - Article footers: "Posted in [tags] N Comments", "… more"

  2. ttadesse.wordpress.com (~50+ records)
     - WordPress comment form: "Name *", "Email *", "Website", "Comment",
       "Notify me of new comments via email."
     - Calendar blocks: "M T W T F S S", "« Aug Oct »", digit-only rows
     - Sidebar: "Recent Posts", "Archives", "Categories", "View Full Site",
       "Blog at WordPress.com.", "Now Available! Download WordPress for Android"

  3. Other sites (farajat.net, eriforum.com, mahberemariamisrael.com)
     - "Share this:" / "Share List" / "Related posts:"
     - "May 29 2012 | Posted in News" style article-list footers
     - "Reply" (bare comment reply link)
     - "Leave a comment", "Book Review", "Published in" (hdrimedia.com)

Input:
  data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready.jsonl

Output:
  data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready_v2.jsonl

The same record-level thresholds from Script 40 are applied:
  - < 200 chars after cleaning → dropped
  - Ethiopic ratio < 0.50 → dropped
  - New exact duplicates created by the cleaning → dropped

No dictionary-based or spell-correction changes are made.

Usage:
    python scripts/clean_hplt_second_pass.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT     = Path(__file__).parent.parent
IN_FILE  = ROOT / "data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready.jsonl"
OUT_FILE = ROOT / "data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready_v2.jsonl"

MIN_TEXT_CHARS     = 200
MIN_ETHIOPIC_RATIO = 0.50

# ─── Line-level drop patterns (second pass) ──────────────────────────────────

_DROP2 = [
    # assenna.com SliderPro widget config
    re.compile(r'^\s*-\s*\d+true\b'),               # "- 300true dots bottomright ..."
    re.compile(r'^\s*-\s*\d+\s+random$'),            # "- 5000 random"

    # assenna.com sidebar blocks
    re.compile(r'^Announcements$'),
    re.compile(r'^Recent Comments$'),
    re.compile(r'^Radio Assenna\b', re.I),           # "Radio Assenna is best heard"
    re.compile(r'^Subscribe to ASSENNA\b', re.I),
    re.compile(r'^Category Archives:', re.I),

    # assenna.com / farajat.net article footers
    re.compile(r'^Posted in\b'),                     # "Posted in Eritrea, ትግርኛ, ፖለቲካ 40 Comments"
    re.compile(r'^[A-Za-z]+ \d{1,2} \d{4} \| Posted in\b'),  # "May 29 2012 | Posted in News"

    # Truncation marker appended to article teasers
    re.compile(r'^…\s*more$'),
    re.compile(r'^\.\.\.\s*more$', re.I),

    # WordPress comment form
    re.compile(r'^Name \*$'),
    re.compile(r'^Email \*$'),
    re.compile(r'^Website$'),
    re.compile(r'^Comment$'),
    re.compile(r'^Notify me of new comments via email\.$', re.I),
    re.compile(r'^Reply$'),
    re.compile(r'^Leave a comment$', re.I),

    # WordPress sidebar / footer
    re.compile(r'^Recent Posts$'),
    re.compile(r'^View Full Site$', re.I),
    re.compile(r'^Blog at WordPress\.com\.$', re.I),
    re.compile(r'^Now Available! Download WordPress', re.I),
    re.compile(r'^Archives$'),
    re.compile(r'^Categories$'),

    # WordPress calendar header and navigation rows
    re.compile(r'^M\s+T\s+W\s+T\s+F\s+S\s+S$'),      # calendar weekday row
    re.compile(r'^«\s+\w+\s+\w+\s+»$'),               # "« Aug Oct »"

    # Social sharing
    re.compile(r'^Share this:?$', re.I),
    re.compile(r'^Share List$', re.I),
    re.compile(r'^Related posts:?$', re.I),

    # hdrimedia.com book metadata labels
    re.compile(r'^Published in$'),
    re.compile(r'^Android Book App$', re.I),
    re.compile(r'^Pages in print$', re.I),
    re.compile(r'^Book Review$', re.I),
    re.compile(r'^Language$'),
]

# ─── Inline strip: remove "… more" / "... more" appended to sentence ends ────
_ELLIPSIS_MORE_RE = re.compile(r'\s*[…\.]{1,3}\s*more\s*$', re.I | re.M)

# ─── Calendar digit-only rows (e.g. "2 3 4 5 6 7 8") ─────────────────────────
_CALENDAR_ROW_RE = re.compile(r'^[\d\s]+$')   # only digits and spaces


def _is_calendar_row(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    # Only digits and spaces, no Ethiopic chars, length < 25
    return bool(_CALENDAR_ROW_RE.match(s)) and len(s) < 25


def drop_line2(line: str) -> bool:
    stripped = line.strip()
    if _is_calendar_row(stripped):
        return True
    for pat in _DROP2:
        if pat.search(stripped):
            return True
    return False


def script_ratios(text: str):
    eth   = len(re.findall(r'[ሀ-፿ᎀ-᎟]', text))
    latin = len(re.findall(r'[A-Za-z]', text))
    arab  = len(re.findall(r'[؀-ۿ]', text))
    total = eth + latin + arab
    if total == 0:
        return 0.0, 0.0, 0.0
    return eth / total, latin / total, arab / total


def clean_text2(text: str) -> str:
    text = unicodedata.normalize('NFC', text)

    lines = text.split('\n')
    kept = []
    for ln in lines:
        if drop_line2(ln):
            continue
        kept.append(ln)

    # Strip inline "… more" / "... more" from line endings
    cleaned = '\n'.join(kept)
    cleaned = _ELLIPSIS_MORE_RE.sub('', cleaned)

    # Collapse 3+ blank lines to 2
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true',
                        help='Print stats only; do not write output')
    args = parser.parse_args()

    stats = {
        'total_in':         0,
        'json_error':       0,
        'modified':         0,      # records where at least one line was dropped
        'dropped_short':    0,
        'dropped_eth_ratio':0,
        'dropped_dedup':    0,
        'unchanged':        0,
        'written':          0,
    }

    seen_hashes: set[str] = set()
    out_lines: list[str] = []

    print(f'Reading {IN_FILE} ...', flush=True)
    with IN_FILE.open(encoding='utf-8') as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            stats['total_in'] += 1
            if stats['total_in'] % 10000 == 0:
                print(f'  ... {stats["total_in"]:,} processed', flush=True)

            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                stats['json_error'] += 1
                print(f'  [WARN] line {stats["total_in"]}: {e}', file=sys.stderr)
                continue

            original_text = rec.get('text', '')
            cleaned = clean_text2(original_text)

            if cleaned != original_text:
                stats['modified'] += 1

            if len(cleaned) < MIN_TEXT_CHARS:
                stats['dropped_short'] += 1
                continue

            eth, _, _ = script_ratios(cleaned)
            if eth < MIN_ETHIOPIC_RATIO:
                stats['dropped_eth_ratio'] += 1
                continue

            h = hashlib.sha256(cleaned.encode()).hexdigest()
            if h in seen_hashes:
                stats['dropped_dedup'] += 1
                continue
            seen_hashes.add(h)

            if cleaned == original_text:
                stats['unchanged'] += 1

            out_rec = {
                'text':   cleaned,
                'id':     rec.get('id', ''),
                'url':    rec.get('url', ''),
                'source': rec.get('source', ''),
            }
            out_lines.append(json.dumps(out_rec, ensure_ascii=False))
            stats['written'] += 1

    print(f'\n=== HPLT second-pass cleaning summary ===')
    print(f'  Input records:                {stats["total_in"]:>7,}')
    print(f'  JSON errors:                  {stats["json_error"]:>7,}')
    print(f'  Records modified (boilerplate stripped): {stats["modified"]:>5,}')
    print(f'  Records unchanged:            {stats["unchanged"]:>7,}')
    print(f'  ---')
    print(f'  Dropped (too short after clean): {stats["dropped_short"]:>6,}')
    print(f'  Dropped (Ethiopic ratio < {MIN_ETHIOPIC_RATIO:.0%}): {stats["dropped_eth_ratio"]:>6,}')
    print(f'  Dropped (new duplicates):     {stats["dropped_dedup"]:>7,}')
    print(f'  ---')
    print(f'  Written:                      {stats["written"]:>7,}')

    if args.dry_run:
        print('\n[dry-run] No file written.')
        return

    print(f'\nWriting {OUT_FILE} ...', flush=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open('w', encoding='utf-8') as fh:
        for ln in out_lines:
            fh.write(ln + '\n')

    size_mb = OUT_FILE.stat().st_size / 1_048_576
    print(f'Done. {OUT_FILE.name}: {stats["written"]:,} records, {size_mb:.2f} MB')


if __name__ == '__main__':
    main()
