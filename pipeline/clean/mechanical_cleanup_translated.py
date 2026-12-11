"""
Mechanical Cleanup Pass for Translated Tigrigna .txt Files
==============================================================
Run AFTER extract_translated_docx.py (and after any manual content
removal you've done in the Word documents). This catches pattern-based
noise that's tedious to hunt for manually:

  - Repeated/stray symbols and punctuation runs
  - Leftover page numbers on their own line
  - Repeated header/footer lines (same short line appearing many times
    across a document — a strong signal it's a running header/footer)
  - Excessive blank lines
  - Unicode normalization (same discipline as the rest of the project)

This does NOT make content judgment calls — it only removes mechanical
noise. Content-level decisions (removing an irrelevant section) still
belong in Word, done by you.

Run:
    python scripts/mechanical_cleanup_translated.py
"""

import os
import re
import unicodedata
from collections import Counter

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated")
OUTPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_final")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_text(text):
    # Unicode normalization (consistent with rest of project)
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]', '', text)

    # Collapse repeated Ethiopic punctuation
    text = re.sub(r'፡+', '፡', text)
    text = re.sub(r'።+', '።', text)
    text = re.sub(r'፣+', '፣', text)

    # Remove stray symbol runs (pipes, dashes, equals signs used as separators)
    text = re.sub(r'[|_=]{3,}', '', text)
    text = re.sub(r'-{3,}', '', text)

    # Remove standalone page-number lines (a line that's ONLY digits, short)
    lines = text.split('\n')
    lines = [ln for ln in lines
             if not re.match(r'^\s*\d{1,4}\s*$', ln)]

    # Collapse 3+ consecutive blank lines to max 1
    text = '\n'.join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def remove_repeated_headers_footers(text, min_repeats=5):
    """Detect short lines that repeat many times across the document —
    almost always a running header/footer, not real content."""
    lines = text.split('\n')
    short_line_counts = Counter(
        ln.strip() for ln in lines if 0 < len(ln.strip()) < 80
    )
    # A line repeating 5+ times in one document is almost certainly
    # a header/footer artifact, not organic repeated content
    header_footer_candidates = {
        ln for ln, count in short_line_counts.items() if count >= min_repeats
    }

    if header_footer_candidates:
        lines = [ln for ln in lines if ln.strip() not in header_footer_candidates]

    return '\n'.join(lines), header_footer_candidates


def main():
    print("=" * 70)
    print("MECHANICAL CLEANUP PASS")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith('.txt') and not f.startswith('_')]

    print(f"\nProcessing {len(txt_files)} files...\n")

    for filename in sorted(txt_files):
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding='utf-8') as f:
            text = f.read()

        original_len = len(text)

        text = clean_text(text)
        text, removed_headers = remove_repeated_headers_footers(text)
        text = re.sub(r'\n{3,}', '\n\n', text).strip()

        new_len = len(text)
        removed_pct = 100 * (original_len - new_len) / original_len if original_len else 0

        out_path = os.path.join(OUTPUT_DIR, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(text)

        header_note = f" | removed {len(removed_headers)} repeated header/footer pattern(s)" if removed_headers else ""
        print(f"  {filename:55s}  {original_len:>9,} -> {new_len:>9,} chars "
              f"({removed_pct:.1f}% removed){header_note}")

    print(f"\nDone. Cleaned files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
