#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/clean_tigrinya_bible.py

Clean the Tigrinya Bible text file:
  - Remove chapter headings (ምዕራፍ N)
  - Remove book-name headers (ኦሪት ዘፍጥረት, መጽሓፍ መሣፍንቲ, etc.)
  - Remove standalone verse numbers (Arabic and Ethiopic numerals)
  - Remove inline verse numbers at the start of lines
  - Remove cross-reference markers like (1:1), [1], chapter:verse notation
  - Apply standard quality filter and deduplication

Input  : F:\\Amharic - Tigrigna Project\\Bibles in Amharic and Tigrigna\\Tigrinya Bible.txt
Output : F:\\Amharic - Tigrigna Project\\data\\cleaned\\final\\tigrinya\\GoodTigrignaBooks_s2\\Cleaned_Tigrinya_Bible.txt

Usage:
    python scripts\\clean_tigrinya_bible.py
    python scripts\\clean_tigrinya_bible.py --dry-run
"""

import argparse
import hashlib
import re
import sys
import io
import unicodedata
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

INPUT  = Path(r"F:\Amharic - Tigrigna Project\Bibles in Amharic and Tigrigna\Tigrinya Bible.txt")
OUTPUT = Path(r"F:\Amharic - Tigrigna Project\data\cleaned\final\tigrinya\GoodTigrignaBooks_s2\Cleaned_Tigrinya_Bible.txt")

# ── Ethiopic character helpers ────────────────────────────────────────────────
_ETH = re.compile(r'[ሀ-፿ᎀ-᎟ⶀ-⷟]')
_ETH_NUM = r'[፩፪፫፬፭፮፯፰፱፲፳፴፵፶፷፸፹፺፻፼]'     # Ethiopic numerals ፩–፼

def eth_density(text: str) -> float:
    ns = [c for c in text if not c.isspace()]
    return len(_ETH.findall(text)) / len(ns) if ns else 0.0

# ── Tigrinya Bible book names (Orthodox Tewahedo canon) ───────────────────────
# Every known book-title string that may appear as a standalone header line.
BOOK_NAMES = [
    # Pentateuch
    'ኦሪት ዘፍጥረት', 'ኦሪት ዘጸኣት', 'ኦሪት ዘሌዋውያን', 'ኦሪት ዘኍልቍ', 'ኦሪት ዘዳግም',
    # Historical
    'መጽሓፍ ኢያሱ', 'ኢያሱ', 'መጽሓፍ መሣፍንቲ', 'መሣፍንቲ',
    'መጽሓፍ ሩት', 'ሩት',
    'ቀዳማይ መጽሓፍ ሳሙኤል', 'ካልኣይ መጽሓፍ ሳሙኤል',
    'ቀዳማይ ሳሙኤል', 'ካልኣይ ሳሙኤል',
    'ቀዳማይ መጽሓፍ ነገስት', 'ካልኣይ መጽሓፍ ነገስት',
    'ቀዳማይ ነገስት', 'ካልኣይ ነገስት',
    'ቀዳማይ ዜናሐ', 'ካልኣይ ዜናሐ',
    'ቀዳማይ መጽሓፍ ዜናሐ', 'ካልኣይ መጽሓፍ ዜናሐ',
    'ዕዝራ', 'ነህምያ', 'እስቴር',
    # Wisdom / Poetry
    'ኢዮብ', 'መዝሙር', 'ምሳሌ', 'ምሳሌ ሰሎሞን', 'መክብብ', 'መኃልይ', 'መኃልየ መኃልይ',
    # Major Prophets
    'ኢሳይያስ', 'ኤርምያስ', 'ሰቆቃወ ኤርምያስ', 'ሕዝቅኤል', 'ዳኒኤል',
    # Minor Prophets
    'ሆሴዕ', 'ዮኤል', 'ዓሞስ', 'ዓብድዩ', 'ዮናስ', 'ሚክያስ',
    'ናሑም', 'ዕንባቆም', 'ሶፎኒያስ', 'ሓጌ', 'ዘካርያስ', 'ሚልክያስ',
    # Orthodox deuterocanon / Tewahedo extras
    'ቶቢት', 'ዮዲት', 'ጥበብ ሰሎሞን', 'ሲራቅ', 'ኤኖክ', 'ኩፋሌ',
    'ቀዳማይ ቀለምንጦስ', 'ካልኣይ ቀለምንጦስ',
    # New Testament Gospels
    'ወንጌል ማቴዎስ', 'ወንጌል ማርቆስ', 'ወንጌል ሉቃስ', 'ወንጌል ዮሓንስ',
    'ማቴዎስ', 'ማርቆስ', 'ሉቃስ', 'ዮሓንስ',
    # NT: Acts + Epistles + Revelation
    'ግብሪ ሃዋርያት', 'ሮሜ',
    'ቀዳምት ቆሮንቶስ', 'ካልኦት ቆሮንቶስ',
    'ቀዳማይ ቆሮንቶስ', 'ካልኣይ ቆሮንቶስ',
    'ገላትያ', 'ኤፌሶን', 'ፊሊጵስዩስ', 'ቆሎሴ',
    'ቀዳማይ ተሰሎንቄ', 'ካልኣይ ተሰሎንቄ',
    'ቀዳማይ ጢሞቴዎስ', 'ካልኣይ ጢሞቴዎስ',
    'ቲቶ', 'ፊልሞና', 'እብራውያን', 'ያዕቆብ',
    'ቀዳማይ ጴጥሮስ', 'ካልኣይ ጴጥሮስ',
    'ቀዳማይ ዮሓንስ', 'ካልኣይ ዮሓንስ', 'ሳልሳይ ዮሓንስ',
    'ይሁዳ', 'ራእይ',
]

# Sort longest-first so multi-word names match before shorter substrings
BOOK_NAMES_SORTED = sorted(set(BOOK_NAMES), key=len, reverse=True)

# Build a combined regex that matches a book-name as a FULL LINE (with optional
# surrounding whitespace and optional ምዕራፍ N suffix)
_BOOK_PAT = re.compile(
    r'^\s*(?:' + '|'.join(re.escape(b) for b in BOOK_NAMES_SORTED) + r')'
    r'(?:\s+ምዕራፍ\s*(?:\d+|' + _ETH_NUM + r'+))?\s*$'
)

# ── Patterns to remove ────────────────────────────────────────────────────────

# Chapter header: "ምዕራፍ 5" or "ምዕራፍ ፭" with or without leading book name
_CHAPTER_HDR = re.compile(
    r'^\s*.*ምዕራፍ\s*(?:\d+|' + _ETH_NUM + r'+)\s*$'
)

# Standalone number line (Arabic only or Ethiopic only)
_LONE_NUM = re.compile(
    r'^\s*(?:\d+|' + _ETH_NUM + r'+)\s*$'
)

# Chapter:verse reference notation, e.g. "1:1" or "2:15-17" (standalone line)
_CV_REF_LINE = re.compile(r'^\s*\d+\s*:\s*\d+(?:\s*[-–]\s*\d+)?\s*$')

# Inline verse number at LINE START: "1 ኣብ..." or "፩ ኣብ..."
# Remove the leading number, keep the verse text
_INLINE_VERSE_NUM = re.compile(
    r'^(\s*)(?:\d+|' + _ETH_NUM + r'+)\s+(?=[ሀ-፿ᎀ-᎟\w])'
)

# Inline cross-reference markers anywhere in the text: (1:5) [3] etc.
_CROSS_REF = re.compile(r'\(\d+\s*:\s*\d+(?:\s*[-–]\s*\d+)?\)|\[\d+\]')

# Any remaining standalone numbers mixed with colons/dashes (verse ranges)
_VERSE_RANGE = re.compile(r'^\s*[\d\s:;\-–,]+\s*$')

# ── Per-line cleaning ─────────────────────────────────────────────────────────

def clean_line(line: str) -> str | None:
    """
    Return the cleaned line, or None if the line should be dropped entirely.
    """
    s = line.strip()
    if not s:
        return ''

    # Drop chapter headings (ምዕራፍ N, with or without book name)
    if _CHAPTER_HDR.match(s):
        return None

    # Drop book-name headers (standalone book title lines)
    if _BOOK_PAT.match(s):
        return None

    # Drop standalone number lines
    if _LONE_NUM.match(s):
        return None

    # Drop chapter:verse reference lines
    if _CV_REF_LINE.match(s):
        return None

    # Drop pure-number/punctuation lines (verse ranges like "1-15")
    if _VERSE_RANGE.match(s):
        return None

    # Strip inline verse number from line start ("1 ኣብ..." → "ኣብ...")
    s = _INLINE_VERSE_NUM.sub(r'\1', s)

    # Remove inline cross-reference markers
    s = _CROSS_REF.sub('', s)

    # Remove ALL remaining Arabic digit sequences.
    # In Bible text every digit is a verse or chapter number — there are no
    # legitimate numbers written as digits (quantities are written in Ethiopic words).
    # This catches inline verse numbers embedded mid-paragraph after ።:
    #   "...ዽ ቀበርዎ። 29 ይስሃቅ ድማ..." → "...ዽ ቀበርዎ། ይስሃቅ ድማ..."
    s = re.sub(r'\d+', '', s)

    # Also remove any Ethiopic numeral characters that are standalone
    s = re.sub(r'(?<!\S)[፩-፼]+(?!\S)', '', s)

    # Normalize whitespace
    s = re.sub(r'[ \t]+', ' ', s).strip()

    # After stripping the verse number the line may now be empty
    if not s:
        return None

    return s


# ── Quality gate ──────────────────────────────────────────────────────────────

MIN_ETH_DENSITY = 0.40
MIN_LINE_LEN    = 10

def passes_quality(line: str) -> bool:
    return len(line) >= MIN_LINE_LEN and eth_density(line) >= MIN_ETH_DENSITY


# ── Deduplication ─────────────────────────────────────────────────────────────

def _key(line: str) -> str:
    return hashlib.md5(' '.join(line.lower().split()).encode()).hexdigest()

def dedup(lines: list) -> tuple:
    seen, out, removed = set(), [], 0
    for line in lines:
        if not line.strip():
            out.append(''); continue
        k = _key(line)
        if k in seen:
            removed += 1
        else:
            seen.add(k)
            out.append(line)
    return out, removed


# ── Main ──────────────────────────────────────────────────────────────────────

def main(dry_run: bool):
    if not INPUT.exists():
        print(f"[ERROR] Input file not found: {INPUT}")
        return
    if INPUT.stat().st_size == 0:
        print(f"[ERROR] Input file is empty (0 bytes): {INPUT}")
        print("        Please populate the file first, then re-run.")
        return

    raw = INPUT.read_text(encoding='utf-8', errors='replace')
    raw = unicodedata.normalize('NFC', raw)
    all_lines = raw.splitlines()

    print(f"Input  : {INPUT}")
    print(f"Output : {OUTPUT}")
    print(f"Lines in raw file: {len(all_lines)}")
    print()

    cleaned   = []
    n_chapter = n_book = n_lone_num = n_inline = n_quality = 0

    for raw_line in all_lines:
        s = raw_line.strip()
        if not s:
            cleaned.append(''); continue

        # Track what is being removed for reporting
        if _CHAPTER_HDR.match(s):
            n_chapter += 1; continue
        if _BOOK_PAT.match(s):
            n_book += 1; continue
        if _LONE_NUM.match(s) or _CV_REF_LINE.match(s) or _VERSE_RANGE.match(s):
            n_lone_num += 1; continue

        result = clean_line(raw_line)
        if result is None:
            continue
        if result == '':
            cleaned.append(''); continue

        was_inline = bool(_INLINE_VERSE_NUM.match(s))
        if was_inline:
            n_inline += 1

        if not passes_quality(result):
            n_quality += 1; continue

        cleaned.append(result)

    # Collapse blank-line runs
    final = []
    prev_blank = False
    for l in cleaned:
        if not l.strip():
            if not prev_blank:
                final.append('')
            prev_blank = True
        else:
            prev_blank = False
            final.append(l)

    # Dedup
    final, n_dedup = dedup(final)

    text_out  = '\n'.join(final).strip() + '\n'
    lines_out = sum(1 for l in final if l.strip())

    print(f"  Chapter headings removed  : {n_chapter:>7,}")
    print(f"  Book-name headers removed : {n_book:>7,}")
    print(f"  Standalone numbers removed: {n_lone_num:>7,}")
    print(f"  Inline verse nums stripped: {n_inline:>7,}")
    print(f"  Quality filter removed    : {n_quality:>7,}")
    print(f"  Dedup removed             : {n_dedup:>7,}")
    print()
    print(f"  Lines in  : {len(all_lines):>7,}")
    print(f"  Lines out : {lines_out:>7,}")
    print(f"  Eth density (output): {eth_density(text_out):.3f}")

    if dry_run:
        print("\n  *** DRY RUN — no file written ***")
        # Show 20 sample output lines
        print("\n  Sample output (first 20 non-empty lines):")
        shown = 0
        for l in final:
            if l.strip():
                print(f"    {l}")
                shown += 1
                if shown >= 20:
                    break
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(text_out, encoding='utf-8')
        print(f"\n  Written → {OUTPUT}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true',
                    help='Preview statistics and sample output without writing')
    args = ap.parse_args()
    main(args.dry_run)
