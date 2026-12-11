"""
Remove Table-of-Contents Blocks from Translated Tigrigna .txt Files (v3)
============================================================================
Adds structural cleanup on top of the v2 mechanical/corruption fixes:

  - Detects and removes dot-leader TOC lines: "Some Title .......... 37"
  - Detects contiguous runs of such lines (a real TOC block) and
    removes the whole block, not just scattered matches
  - Leaves real section numbers ("1.1 Introduction") INSIDE the body
    text alone — those are legitimate structure, not TOC noise

Run this AFTER real_quality_fix_translated.py (v2):
    python scripts/remove_toc_blocks.py
"""

import os
import re

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_v2")
OUTPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_v3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# A TOC line: some text, then 5+ dots/periods (possibly spaced out),
# then a page number at the very end of the line.
TOC_LINE_RE = re.compile(r'.+?(?:\.\s*){5,}\s*\d{1,4}\s*$')

# Common table-of-contents heading labels (English + Tigrigna/Amharic)
TOC_HEADING_RE = re.compile(
    r'^\s*(table of contents|contents|ዝርዝር\s*ትሕዝቶ|ማውጫ|ትሕዝቶ)\s*$',
    re.IGNORECASE
)

MIN_TOC_BLOCK_LINES = 3  # need at least this many consecutive TOC-pattern
                          # lines to treat it as a real TOC block, not a
                          # coincidental match


def find_toc_blocks(lines):
    """Return a list of (start, end) index ranges that form TOC blocks."""
    blocks = []
    i = 0
    n = len(lines)

    while i < n:
        # Option A: an explicit "Table of Contents" heading — treat everything
        # until the pattern stops matching as part of the TOC
        if TOC_HEADING_RE.match(lines[i].strip()):
            start = i
            j = i + 1
            while j < n and (TOC_LINE_RE.match(lines[j]) or not lines[j].strip()):
                j += 1
            blocks.append((start, j))
            i = j
            continue

        # Option B: a run of dot-leader lines without an explicit heading
        if TOC_LINE_RE.match(lines[i]):
            start = i
            j = i
            match_count = 0
            while j < n and (TOC_LINE_RE.match(lines[j]) or not lines[j].strip()):
                if TOC_LINE_RE.match(lines[j]):
                    match_count += 1
                j += 1
            if match_count >= MIN_TOC_BLOCK_LINES:
                blocks.append((start, j))
            i = j
            continue

        i += 1

    return blocks


def remove_toc(text):
    lines = text.split('\n')
    blocks = find_toc_blocks(lines)

    if not blocks:
        return text, 0

    # Remove blocks in reverse order so earlier indices stay valid
    removed_lines = 0
    for start, end in reversed(blocks):
        removed_lines += (end - start)
        del lines[start:end]

    return '\n'.join(lines), removed_lines


def main():
    print("=" * 70)
    print("REMOVING TABLE-OF-CONTENTS BLOCKS")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith('.txt') and not f.startswith('_')]

    total_removed = 0

    for filename in sorted(txt_files):
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding='utf-8') as f:
            text = f.read()

        original_len = len(text)
        cleaned, removed_lines = remove_toc(text)
        new_len = len(cleaned)

        # Tidy up any resulting excess blank lines
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()

        out_path = os.path.join(OUTPUT_DIR, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(cleaned)

        if removed_lines:
            total_removed += removed_lines
            print(f"  {filename:55s}  removed {removed_lines} TOC lines "
                  f"({original_len:,} -> {new_len:,} chars)")
        else:
            print(f"  {filename:55s}  no TOC block detected")

    print(f"\nDone. {total_removed} total TOC lines removed across all files.")
    print(f"Output saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
