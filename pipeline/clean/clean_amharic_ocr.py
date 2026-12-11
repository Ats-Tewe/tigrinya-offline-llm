"""
Clean OCR-extracted Amharic text for LLM training.

Removes:
  - Page markers:  --- Page N --- [text]
  - Running headers embedded in page markers (e.g. "202 ክፍል አንድ")
  - Table-of-contents lines (dots, arrows, repeated digits)
  - OCR garbage lines (pipe/slash/percent mixed with Ethiopic, ISBN, etc.)
  - Very short fragments (< 5 Ethiopic characters)
  - Footnote prefix markers — strips the marker, keeps the content

Input : data/cleaned/ocr/amharic/Cleaned_extracted_amharic_text.txt
Output: data/cleaned/ocr/amharic/Final_cleaned_amharic_text.txt
"""

import re
import sys
import io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

INPUT  = Path("data/cleaned/ocr/amharic/Cleaned_extracted_amharic_text.txt")
OUTPUT = Path("data/cleaned/ocr/amharic/Final_cleaned_amharic_text.txt")

# ── Ethiopic Unicode ranges ───────────────────────────────────────────────────
def is_ethiopic(c):
    cp = ord(c)
    return (
        0x1200 <= cp <= 0x137F or  # Ethiopic core
        0x1380 <= cp <= 0x139F or  # Ethiopic Supplement
        0x2D80 <= cp <= 0x2DDF or  # Ethiopic Extended
        0xAB00 <= cp <= 0xAB2F     # Ethiopic Extended-A
    )

def ethiopic_count(text):
    return sum(1 for c in text if is_ethiopic(c))

def ethiopic_ratio(text):
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if is_ethiopic(c)) / len(non_ws)

# ── Detection functions ───────────────────────────────────────────────────────

PAGE_MARKER = re.compile(r'^---\s*Page\s+\d+\s*---')

def is_page_marker(line):
    """'--- Page 13 --- 2 ከምድራዊነታችን ባሻገር' → remove entirely."""
    return bool(PAGE_MARKER.match(line))

TOC_PATTERN = re.compile(
    r'[.›»]{5,}'      # five or more dots/arrows
    r'|\d{5,}'        # five or more consecutive digits (fill characters)
    r'|[5]{4,}'       # four or more 5s (common OCR fill)
    r'|[»›]{3,}'      # three or more arrow chars
)

def is_toc_garbage(line):
    """Table-of-contents lines with dot-leaders and repeated filler characters."""
    return bool(TOC_PATTERN.search(line))

# Characters that are legitimate OCR noise in an Amharic context
NOISE_CHARS = set('|/%\\^&*<>{}[]@#')

def is_ocr_garbage(line):
    """Lines dominated by non-Ethiopic noise."""
    # Structural noise characters
    noise = sum(1 for c in line if c in NOISE_CHARS)
    if noise > 2:
        return True
    # ISBN pattern
    if re.search(r'\d{3}[-‐]\d{1,5}[-‐]\d{1,7}[-‐]\d{1,7}[-‐]\d', line):
        return True
    # Same character repeated 7+ times (OCR fill artifact)
    if re.search(r'(.)\1{6,}', line):
        return True
    # Lines that are long but have very little Ethiopic content
    stripped = line.strip()
    if len(stripped) > 15 and ethiopic_ratio(stripped) < 0.25:
        return True
    return False

def is_too_short(line):
    """Fewer than 5 Ethiopic characters — fragment, page number, punctuation only."""
    return ethiopic_count(line.strip()) < 5

# Leading footnote / citation markers to strip
FOOTNOTE_PREFIX = re.compile(r'^[!:፡\*\s]+["""\']*\s*')

def strip_footnote_prefix(line):
    """Strip footnote marker from line; return cleaned text or None if too short."""
    cleaned = FOOTNOTE_PREFIX.sub('', line.strip())
    return cleaned if ethiopic_count(cleaned) >= 5 else None

# ── Main processing ───────────────────────────────────────────────────────────

def process_line(line):
    """
    Returns:
      None  — skip this line
      ""    — blank line (paragraph separator)
      str   — cleaned line to output
    """
    stripped = line.strip()

    if not stripped:
        return ""  # blank line (collapse duplicates later)

    if is_page_marker(stripped):
        return None

    if is_toc_garbage(stripped):
        return None

    if is_ocr_garbage(stripped):
        return None

    if is_too_short(stripped):
        return None

    # Strip footnote / citation prefix, keep content
    if re.match(r'^[!:፡\*]', stripped):
        cleaned = strip_footnote_prefix(stripped)
        return cleaned  # None if content too short → skipped by caller

    return stripped


def main():
    if not INPUT.exists():
        print(f"[ERROR] Input file not found: {INPUT}")
        return

    lines = INPUT.read_text(encoding="utf-8").splitlines()

    output_lines = []
    stats = {"kept": 0, "removed_page": 0, "removed_toc": 0,
             "removed_garbage": 0, "removed_short": 0}
    prev_blank = False

    for raw_line in lines:
        stripped = raw_line.strip()

        # ── Categorise removal reason for stats ──────────────────────────────
        if not stripped:
            if not prev_blank and output_lines:
                output_lines.append("")
                prev_blank = True
            continue

        if is_page_marker(stripped):
            stats["removed_page"] += 1
            continue

        if is_toc_garbage(stripped):
            stats["removed_toc"] += 1
            continue

        if is_ocr_garbage(stripped):
            stats["removed_garbage"] += 1
            continue

        if is_too_short(stripped):
            stats["removed_short"] += 1
            continue

        # Strip footnote prefix if present
        if re.match(r'^[!:፡\*]', stripped):
            cleaned = strip_footnote_prefix(stripped)
            if cleaned is None:
                stats["removed_short"] += 1
                continue
            output_lines.append(cleaned)
            prev_blank = False
            stats["kept"] += 1
            continue

        output_lines.append(stripped)
        prev_blank = False
        stats["kept"] += 1

    # Strip leading/trailing blank lines
    while output_lines and output_lines[0] == "":
        output_lines.pop(0)
    while output_lines and output_lines[-1] == "":
        output_lines.pop()

    OUTPUT.write_text("\n".join(output_lines) + "\n", encoding="utf-8")

    total_removed = sum(v for k, v in stats.items() if k.startswith("removed"))

    print("=" * 55)
    print("  Amharic OCR Text Cleaner")
    print("=" * 55)
    print(f"  Input file       : {INPUT}")
    print(f"  Input lines      : {len(lines)}")
    print()
    print(f"  Kept             : {stats['kept']}")
    print(f"  Removed (total)  : {total_removed}")
    print(f"    - Page markers : {stats['removed_page']}")
    print(f"    - TOC garbage  : {stats['removed_toc']}")
    print(f"    - OCR garbage  : {stats['removed_garbage']}")
    print(f"    - Too short    : {stats['removed_short']}")
    print()
    print(f"  Output file      : {OUTPUT}")
    print("=" * 55)


if __name__ == "__main__":
    main()
