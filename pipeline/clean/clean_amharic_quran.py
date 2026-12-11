#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/clean_amharic_quran.py

Clean the Amharic Quran (tafsir translation) text file:
  - Remove standalone Roman numeral section dividers (I, II, III … X)
  - Strip leading N. prefixes from verse/list lines — keep the content text
  - Remove footnote cross-reference lines (dense verse citations with 3+ slashes)
  - Strip special bullet markers (✴ etc.) at line start
  - Remove inline superscript footnote markers (digit immediately after ።)
  - Normalize Amharic angle quotation marks ‹‹ ›› → « »
  - Apply quality filter and deduplication

Input  : F:\Amharic - Tigrigna Project\Bibles in Amharic and Tigrigna\Amharic Quran.txt
Output : F:\Amharic - Tigrigna Project\data\cleaned\final\amharic\Bible_Scripture\Cleaned_Amharic_Quran.txt

Usage:
    python scripts\\clean_amharic_quran.py --dry-run
    python scripts\\clean_amharic_quran.py
"""

import argparse
import hashlib
import re
import sys
import io
import unicodedata
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

INPUT  = Path(r"F:\Amharic - Tigrigna Project\Bibles in Amharic and Tigrigna\Amharic Quran.txt")
OUTPUT = Path(r"F:\Amharic - Tigrigna Project\data\cleaned\final\amharic\Bible_Scripture\Cleaned_Amharic_Quran.txt")

# ── Ethiopic character helpers ─────────────────────────────────────────────────
_ETH = re.compile(r'[ሀ-፿ᎀ-᎟ⶀ-⷟]')

def eth_density(text: str) -> float:
    ns = [c for c in text if not c.isspace()]
    return len(_ETH.findall(text)) / len(ns) if ns else 0.0

# ── Pattern 1: Standalone Roman numeral lines ──────────────────────────────────
# Matches lines containing ONLY uppercase Roman numeral characters (I, V, X, L, C, D, M).
# These appear as section dividers in the introduction (II, III, IV … X).
_ROMAN_LINE = re.compile(r'^\s*[IVXLCDM]{1,8}\s*$')

# ── Pattern 2: Leading N. prefix ───────────────────────────────────────────────
# Verse/list lines: "109.\t ..." or "1.  ..." → strip prefix, keep text.
# Tab (\t) or space after the period both accepted.
_NUM_DOT_PREFIX = re.compile(r'^\s*\d+\.\s*')

# ── Pattern 3: Footnote cross-reference lines ──────────────────────────────────
# Lines that start with 1-2 digits + tab/space and contain 3 or more "/" separators.
# e.g. "1  በዚህ ጉዳይ አል-አንዓም፡7 ፣ 25 /አል-አንቢያእ፡ 5 / ሰበእ፡ 43 ..."
_FOOTNOTE_START = re.compile(r'^\s*\d{1,2}[\t ]')

# ── Pattern 4: Special bullet markers at line start ────────────────────────────
# ✴ (asterism), • (bullet), ◆, ▶, ► etc. followed by tab/spaces
_BULLET_PREFIX = re.compile(r'^[✴•◆▶►*·∙]+\s*')

# ── Pattern 5: Inline superscript footnote markers ─────────────────────────────
# A bare digit appearing immediately after Ethiopic sentence-end punctuation,
# before a space and then Ethiopic text.  e.g. "...ነበር።1 ኀያሉ..." → "...ነበር། ..."
_INLINE_FOOT = re.compile(r'([།?!።፡፤])\d{1,2}(?=\s+[ሀ-፿])')

# ── Pattern 6: Amharic double-angle quotation marks ───────────────────────────
# Normalize ‹‹ / « → « and ›› / › / » → »
_LQUOTE = re.compile(r'‹{1,2}|«')
_RQUOTE = re.compile(r'›{1,2}|»')


def _is_footnote_line(s: str) -> bool:
    """True if line looks like a footnote cross-reference (digit-prefixed + 3+ slashes)."""
    return bool(_FOOTNOTE_START.match(s)) and s.count('/') >= 3


def clean_line(line: str) -> str | None:
    """
    Return cleaned line text, or None to drop the line entirely.
    Empty string signals a blank separator line to keep.
    """
    s = line.strip()
    if not s:
        return ''

    # Drop Roman numeral section dividers
    if _ROMAN_LINE.match(s):
        return None

    # Drop footnote cross-reference lines
    if _is_footnote_line(s):
        return None

    # Strip special bullet markers at line start
    s = _BULLET_PREFIX.sub('', s).strip()
    if not s:
        return None

    # Strip leading verse/list number prefix ("109.  " or "1.\t ")
    s = _NUM_DOT_PREFIX.sub('', s).strip()
    if not s:
        return None

    # Remove inline superscript footnote markers after punctuation
    s = _INLINE_FOOT.sub(r'\1 ', s)

    # Normalize angle quotation marks
    s = _LQUOTE.sub('«', s)
    s = _RQUOTE.sub('»', s)

    # Collapse internal whitespace
    s = re.sub(r'[ \t]+', ' ', s).strip()

    return s if s else None


# ── Quality gate ───────────────────────────────────────────────────────────────
MIN_ETH_DENSITY = 0.40
MIN_LINE_LEN    = 10

def passes_quality(line: str) -> bool:
    return len(line) >= MIN_LINE_LEN and eth_density(line) >= MIN_ETH_DENSITY


# ── Deduplication ──────────────────────────────────────────────────────────────
def _key(line: str) -> str:
    return hashlib.md5(' '.join(line.lower().split()).encode()).hexdigest()

def dedup(lines: list) -> tuple:
    seen, out, removed = set(), [], 0
    for line in lines:
        if not line.strip():
            out.append('')
            continue
        k = _key(line)
        if k in seen:
            removed += 1
        else:
            seen.add(k)
            out.append(line)
    return out, removed


# ── Main ───────────────────────────────────────────────────────────────────────
def main(dry_run: bool) -> None:
    if not INPUT.exists():
        print(f"[ERROR] Input file not found: {INPUT}")
        return

    raw = INPUT.read_text(encoding='utf-8', errors='replace')
    raw = unicodedata.normalize('NFC', raw)
    all_lines = raw.splitlines()

    print(f"Input  : {INPUT}")
    print(f"Output : {OUTPUT}")
    print(f"Lines in raw file: {len(all_lines):,}")
    print()

    cleaned   = []
    n_roman   = 0   # standalone Roman numeral lines removed
    n_fn      = 0   # footnote cross-reference lines removed
    n_stripped = 0  # lines where N. prefix was stripped (content kept)
    n_quality = 0   # lines removed by quality filter
    n_bullet  = 0   # bullet markers stripped (content kept)

    for raw_line in all_lines:
        s = raw_line.strip()
        if not s:
            cleaned.append('')
            continue

        # -- Track and drop Roman numeral lines
        if _ROMAN_LINE.match(s):
            n_roman += 1
            continue

        # -- Track and drop footnote reference lines
        if _is_footnote_line(s):
            n_fn += 1
            continue

        # -- Track which lines will have prefixes stripped
        s_no_bullet = _BULLET_PREFIX.sub('', s).strip()
        if s_no_bullet != s:
            n_bullet += 1
        had_num_prefix = bool(_NUM_DOT_PREFIX.match(s_no_bullet))

        result = clean_line(raw_line)
        if result is None:
            continue
        if result == '':
            cleaned.append('')
            continue

        if had_num_prefix:
            n_stripped += 1

        if not passes_quality(result):
            n_quality += 1
            continue

        cleaned.append(result)

    # Collapse consecutive blank lines into one
    final: list[str] = []
    prev_blank = False
    for l in cleaned:
        if not l.strip():
            if not prev_blank:
                final.append('')
            prev_blank = True
        else:
            prev_blank = False
            final.append(l)

    final, n_dedup = dedup(final)

    text_out  = '\n'.join(final).strip() + '\n'
    lines_out = sum(1 for l in final if l.strip())

    print(f"  Roman numeral lines dropped      : {n_roman:>7,}")
    print(f"  Footnote ref lines dropped       : {n_fn:>7,}")
    print(f"  Bullet markers stripped          : {n_bullet:>7,}")
    print(f"  N. prefixes stripped (kept text) : {n_stripped:>7,}")
    print(f"  Quality filter dropped           : {n_quality:>7,}")
    print(f"  Dedup dropped                    : {n_dedup:>7,}")
    print()
    print(f"  Lines in  : {len(all_lines):>7,}")
    print(f"  Lines out : {lines_out:>7,}")
    print(f"  Eth density (output) : {eth_density(text_out):.3f}")

    if dry_run:
        print("\n  *** DRY RUN — no file written ***")
        print("\n  Sample output (first 30 non-empty lines):")
        shown = 0
        for l in final:
            if l.strip():
                print(f"    {l}")
                shown += 1
                if shown >= 30:
                    break
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(text_out, encoding='utf-8')
        print(f"\n  Written → {OUTPUT}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(
        description='Clean Amharic Quran tafsir text for LLM training'
    )
    ap.add_argument('--dry-run', action='store_true',
                    help='Preview statistics without writing output')
    args = ap.parse_args()
    main(args.dry_run)
