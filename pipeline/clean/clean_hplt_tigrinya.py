"""
Script 40: Clean HPLT Tigrinya Web Corpus for Model Training
=============================================================
Input:
  data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_cleaned.jsonl
  (46,506 records; prior pass only removed 43 near-empty records — most issues remain)

Output:
  data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready.jsonl

Problems found across the corpus (detailed in diagnostics):
  - ERENA (4,664): header "Erena on Facebook / Articles" + "Radio Erena: <date>" lines + "===" separators
  - English paragraphs (3,067): Flash Player notices, copyright boilerplate, bylines
  - Bare URLs in text (2,427 records)
  - Email addresses in text (1,679 records)
  - Repeated lines — comment boilerplate "ርእይቶ" ×15, article-listing repetitions (1,260 records)
  - democrasia.org nav blocks (319): "- Details / - Written by / - Published: / - Hits:"
  - Arabic-script paragraphs (170 records)
  - "READMORE" buttons, English date headers, symbol separator lines, copyright footers

Cleaning strategy:
  A. Line-level boilerplate: strip known patterns per line
  B. URL / email removal from within text
  C. Paragraph-level: drop paragraphs that are >70% Latin (>60 chars) or >70% Arabic (>30 chars)
  D. Repeated-line collapse: if same non-empty line appears ≥3×, keep only first
  E. Whitespace normalization + Unicode NFC
  F. Record drop: cleaned text < 200 chars OR Ethiopic ratio < 0.50

No dictionary-based or spell-correction changes are made to Tigrinya words.

Usage:
    python scripts/clean_hplt_tigrinya.py [--dry-run]
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT     = Path(__file__).parent.parent
IN_FILE  = ROOT / "data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_cleaned.jsonl"
OUT_FILE = ROOT / "data/Downloaded Datasets/Tigrinya_Native_Corpus/hplt/hplt_tigrinya_training_ready.jsonl"

MIN_TEXT_CHARS   = 200
MIN_ETHIOPIC_RATIO = 0.50

# ─── Compiled patterns ──────────────────────────────────────────────────────

# Lines to drop entirely (matched against stripped line)
_DROP_LINE_PATTERNS = [
    # ERENA site boilerplate
    re.compile(r'^Erena on Facebook$'),
    re.compile(r'^(Articles|Welcome to Radio Erena!)$'),
    re.compile(r'^Radio Erena:'),           # "Radio Erena: Jan 2, 2014" or "Radio Erena:12 May"
    re.compile(r'^Category:\s'),            # "Category: ሃገራዊ ዜና" (ERENA category header)

    # democrasia.org / Joomla CMS article-list metadata (both "- Key:" and bare "Key" variants)
    re.compile(r'^-?\s*Details$'),
    re.compile(r'^-?\s*Written by\b'),
    re.compile(r'^-?\s*Published:\s'),
    re.compile(r'^-?\s*Last Updated:\s'),
    re.compile(r'^-?\s*Hits:\s*\d+$'),
    re.compile(r'^-?\s*Category:\s'),      # "- Category: Ethiopia..." Joomla metadata
    re.compile(r'^-?\s*Created on\b'),     # "- Created on Saturday, 12 July 2014"

    # "Read more" web buttons
    re.compile(r'^READ ?MORE$', re.I),

    # Archive navigation headers
    re.compile(r'^Monthly Archives$'),
    re.compile(r'^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}$'),

    # English weekday+date lines (e.g. "Monday, September 21, 2009")
    re.compile(r'^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),\s+\w+\s+\d{1,2},\s+\d{4}$', re.I),

    # English month+day+year lines (e.g. "August 10th, 2014")
    re.compile(r'^(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(st|nd|rd|th)?,?\s+\d{4}$', re.I),

    # farajat.net bylines: "By farajat on 03/08/2015."
    re.compile(r'^By \w+ on \d{1,2}/\d{1,2}/\d{4}\.$', re.I),

    # Symbol separator lines (5+ of the same symbol)
    re.compile(r'^[=*_|]{5,}$'),
    re.compile(r'^-{5,}$'),
    re.compile(r'^[─━═]{3,}$'),             # Unicode horizontal rules

    # Bare URL lines
    re.compile(r'^https?://\S+$'),

    # English copyright / legal footer lines
    re.compile(r'^©\s'),
    re.compile(r'^Copyright\s*©', re.I),
    re.compile(r'^All rights reserved\.?$', re.I),
    re.compile(r'^Powered by\b', re.I),
    re.compile(r'^Created by\b', re.I),

    # Audio / Flash Player boilerplate
    re.compile(r'^Audio clip:\s', re.I),
    re.compile(r'^Adobe Flash Player', re.I),
    re.compile(r'^Download the latest version', re.I),
    re.compile(r'^You also need to have JavaScript', re.I),

    # Cookie / privacy policy lines
    re.compile(r'^(Cookie Policy|Privacy Policy|Terms of (Use|Service))\b', re.I),
]

# Inline patterns to remove from within a line (replace with empty string)
_INLINE_URL_RE    = re.compile(r'https?://\S+')
_INLINE_EMAIL_RE  = re.compile(r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b')
_HTML_TAG_RE      = re.compile(r'<[^>]{0,200}>')

# Zero-width / invisible chars
_INVISIBLE_RE = re.compile(
    r'[​‌‍\u200E\u200F﻿­⁠⁡⁢⁣]'
)


def script_ratios(text: str):
    """Return (ethiopic_ratio, latin_ratio, arabic_ratio) based on non-space chars."""
    eth   = len(re.findall(r'[ሀ-፿ᎀ-᎟]', text))
    latin = len(re.findall(r'[A-Za-z]', text))
    arab  = len(re.findall(r'[؀-ۿ]', text))
    total = eth + latin + arab
    if total == 0:
        return 0.0, 0.0, 0.0
    return eth / total, latin / total, arab / total


def drop_line(line: str) -> bool:
    """Return True if this line should be removed entirely."""
    stripped = line.strip()
    for pat in _DROP_LINE_PATTERNS:
        if pat.search(stripped):
            return True
    return False


def is_english_paragraph(para: str) -> bool:
    """True if para >60 chars and >70% of script chars are Latin."""
    if len(para) < 60:
        return False
    _, lat, _ = script_ratios(para)
    return lat > 0.70


def is_arabic_paragraph(para: str) -> bool:
    """True if para >30 chars and >70% of script chars are Arabic."""
    if len(para) < 30:
        return False
    _, _, arab = script_ratios(para)
    return arab > 0.70


def collapse_repeated_lines(lines: list[str], threshold: int = 3) -> list[str]:
    """If a non-empty line appears ≥ threshold times, keep only the first."""
    counts: Counter = Counter()
    result = []
    for ln in lines:
        key = ln.strip()
        if key:
            counts[key] += 1
            if counts[key] > threshold:
                continue  # drop this duplicate occurrence
        result.append(ln)
    return result


def clean_text(text: str) -> str:
    # 1. Unicode NFC normalization + remove invisible chars
    text = unicodedata.normalize('NFC', text)
    text = _INVISIBLE_RE.sub('', text)

    # 2. Process line by line
    lines = text.split('\n')
    kept_lines = []
    for ln in lines:
        if drop_line(ln):
            continue
        # Remove inline URLs, email addresses, and HTML tags
        ln = _INLINE_URL_RE.sub('', ln)
        ln = _INLINE_EMAIL_RE.sub('', ln)
        ln = _HTML_TAG_RE.sub('', ln)
        # Collapse repeated Ethiopic punctuation artifacts
        ln = re.sub(r'፡{2,}', '፡', ln)
        ln = re.sub(r'።{2,}', '።', ln)
        kept_lines.append(ln)

    # 3. Drop English and Arabic paragraphs
    # Treat each non-empty line as a paragraph unit
    kept_lines = [
        ln for ln in kept_lines
        if not (ln.strip() and (is_english_paragraph(ln.strip()) or is_arabic_paragraph(ln.strip())))
    ]

    # 4. Collapse repeated lines (comment boilerplate, repeated headers)
    kept_lines = collapse_repeated_lines(kept_lines, threshold=2)

    # 5. Collapse excessive blank lines (>2 consecutive)
    text = '\n'.join(kept_lines)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def ethiopic_ratio(text: str) -> float:
    eth, _, _ = script_ratios(text)
    return eth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Print stats only; do not write output')
    args = parser.parse_args()

    stats = {
        'total_in':         0,
        'json_error':       0,
        'dropped_short':    0,
        'dropped_eth_ratio':0,
        'dropped_dedup':    0,
        'written':          0,
        # counts of records where at least one cleaning action was applied
        'had_boilerplate':  0,
        'had_url':          0,
        'had_email':        0,
        'had_eng_para':     0,
        'had_arabic_para':  0,
        'had_repeated':     0,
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
            if stats['total_in'] % 5000 == 0:
                print(f'  ... {stats["total_in"]:,} records processed', flush=True)

            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                stats['json_error'] += 1
                print(f'  [WARN] line {stats["total_in"]}: {e}', file=sys.stderr)
                continue

            original_text = rec.get('text', '')

            # Diagnostic flags (before cleaning, to count what was fixed)
            if re.search(r'^(Erena on Facebook|Radio Erena:|Articles$|READMORE$|= Details$|- Written by|Monthly Archives$)', original_text, re.M):
                stats['had_boilerplate'] += 1
            if _INLINE_URL_RE.search(original_text):
                stats['had_url'] += 1
            if _INLINE_EMAIL_RE.search(original_text):
                stats['had_email'] += 1
            paras = [p.strip() for p in original_text.split('\n') if p.strip()]
            if any(is_english_paragraph(p) for p in paras):
                stats['had_eng_para'] += 1
            if any(is_arabic_paragraph(p) for p in paras):
                stats['had_arabic_para'] += 1
            c = Counter(p.strip() for p in paras if p.strip())
            if c and c.most_common(1)[0][1] >= 3:
                stats['had_repeated'] += 1

            cleaned = clean_text(original_text)

            # Record-level filters
            if len(cleaned) < MIN_TEXT_CHARS:
                stats['dropped_short'] += 1
                continue

            eth = ethiopic_ratio(cleaned)
            if eth < MIN_ETHIOPIC_RATIO:
                stats['dropped_eth_ratio'] += 1
                continue

            # Exact-duplicate deduplication by text hash
            h = hashlib.sha256(cleaned.encode()).hexdigest()
            if h in seen_hashes:
                stats['dropped_dedup'] += 1
                continue
            seen_hashes.add(h)

            out_rec = {
                'text':   cleaned,
                'id':     rec.get('id', ''),
                'url':    rec.get('url', ''),
                'source': rec.get('source', ''),
            }
            out_lines.append(json.dumps(out_rec, ensure_ascii=False))
            stats['written'] += 1

    print(f'\n=== HPLT Tigrinya cleaning summary ===')
    print(f'  Input records:                {stats["total_in"]:>7,}')
    print(f'  JSON errors:                  {stats["json_error"]:>7,}')
    print(f'  Records with boilerplate:     {stats["had_boilerplate"]:>7,}  (cleaned in-place)')
    print(f'  Records with URLs:            {stats["had_url"]:>7,}  (URLs stripped)')
    print(f'  Records with emails:          {stats["had_email"]:>7,}  (emails stripped)')
    print(f'  Records with English paras:   {stats["had_eng_para"]:>7,}  (paragraphs dropped)')
    print(f'  Records with Arabic paras:    {stats["had_arabic_para"]:>7,}  (paragraphs dropped)')
    print(f'  Records with repeated lines:  {stats["had_repeated"]:>7,}  (collapsed)')
    print(f'  ---')
    print(f'  Dropped (too short after clean): {stats["dropped_short"]:>6,}  (< {MIN_TEXT_CHARS} chars)')
    print(f'  Dropped (Ethiopic ratio < {MIN_ETHIOPIC_RATIO:.0%}): {stats["dropped_eth_ratio"]:>6,}')
    print(f'  Dropped (duplicates):            {stats["dropped_dedup"]:>6,}')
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
