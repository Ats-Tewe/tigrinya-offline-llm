#!/usr/bin/env python3
"""
`clean_wikipedia_english`: Clean Wikipedia English articles for NLLB translation.

Input:  Wikipedia/ (22 category subfolders, 1682 files)
Output: Wikipedia_cleaned/ (same subfolder structure, cleaned files only)

Cleaning:
  1. Skip disambiguation, List_of_, Outline_of_, Regnal_lists_ filenames
  2. Truncate at first boilerplate tail section (See also / References / etc.)
  3. Strip == heading == markers, keep heading text
  4. Remove inline citation markers [1], [2], ...
  5. Normalize whitespace (max 1 consecutive blank line)
  6. Skip files with < MIN_CONTENT_LINES non-empty lines after cleaning
"""

import re
import sys
from pathlib import Path

INPUT_DIR  = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\To_be_Translated\Wikipedia")
OUTPUT_DIR = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\Wikipedia_cleaned")

MIN_CONTENT_LINES = 5

# ------------------------------------------------------------------
# Filename-based skip rules
# ------------------------------------------------------------------
_SKIP_PATTERNS = [
    re.compile(r'\(disambiguation\)', re.IGNORECASE),
    re.compile(r'^\d+_(?:List_of|Outline_of|Regnal_list|Index_of)', re.IGNORECASE),
]

def should_skip_file(name: str) -> bool:
    for pat in _SKIP_PATTERNS:
        if pat.search(name):
            return True
    return False

# ------------------------------------------------------------------
# Section-level boilerplate detection
# ------------------------------------------------------------------
_HEADING_RE  = re.compile(r'^(={2,6})\s*(.+?)\s*\1\s*$')
_CITATION_RE = re.compile(r'\[\d+\]')

_BOILERPLATE_SECTIONS = {
    'see also', 'references', 'external links', 'further reading',
    'notes', 'bibliography', 'citations', 'footnotes',
}

def _is_boilerplate_header(line: str) -> bool:
    m = _HEADING_RE.match(line)
    if not m:
        return False
    return m.group(2).strip().lower() in _BOILERPLATE_SECTIONS

# ------------------------------------------------------------------
# Core cleaning
# ------------------------------------------------------------------
def clean_text(text: str) -> str:
    lines = text.splitlines()

    # Step 1: truncate at first boilerplate section header
    cutoff = len(lines)
    for i, line in enumerate(lines):
        if _is_boilerplate_header(line):
            cutoff = i
            break
    lines = lines[:cutoff]

    # Step 2: transform each line
    out = []
    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            # Keep heading text, drop == markers
            out.append(m.group(2).strip())
            continue
        line = _CITATION_RE.sub('', line)
        out.append(line.rstrip())

    # Step 3: collapse consecutive blank lines to one
    result = []
    prev_blank = False
    for line in out:
        blank = not line.strip()
        if blank and prev_blank:
            continue
        result.append(line)
        prev_blank = blank

    # Strip leading/trailing blank lines
    while result and not result[0].strip():
        result.pop(0)
    while result and not result[-1].strip():
        result.pop()

    return '\n'.join(result)

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    counts = {'total': 0, 'skip_name': 0, 'skip_short': 0, 'written': 0}
    skipped_names = []

    for src in sorted(INPUT_DIR.rglob('*.txt')):
        counts['total'] += 1

        if should_skip_file(src.name):
            counts['skip_name'] += 1
            skipped_names.append(str(src.relative_to(INPUT_DIR)))
            continue

        raw = src.read_text(encoding='utf-8', errors='replace')
        cleaned = clean_text(raw)

        non_empty = sum(1 for l in cleaned.splitlines() if l.strip())
        if non_empty < MIN_CONTENT_LINES:
            counts['skip_short'] += 1
            continue

        dst = OUTPUT_DIR / src.relative_to(INPUT_DIR)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(cleaned, encoding='utf-8')
        counts['written'] += 1

    print(f"\n{'='*50}")
    print(f"Total input files : {counts['total']}")
    print(f"Skipped (name)    : {counts['skip_name']}")
    print(f"Skipped (too short): {counts['skip_short']}")
    print(f"Written           : {counts['written']}")
    print(f"{'='*50}")

    if skipped_names:
        print(f"\nSkipped by filename ({len(skipped_names)}):")
        for n in skipped_names:
            print(f"  {n}")

if __name__ == '__main__':
    main()
