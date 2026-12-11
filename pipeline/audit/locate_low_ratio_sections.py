"""
Locate WHERE low-Ethiopic-ratio content occurs within a document
====================================================================
For documents flagged with LOW_ETHIOPIC_RATIO, this splits the text
into segments and reports the Ethiopic ratio per segment — pinpointing
exactly where untranslated/problem content is concentrated, without
needing to manually read through the whole file.

Run:
    python scripts/locate_low_ratio_sections.py
"""

import os
import re

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated")

FILES_TO_CHECK = [
    "1974.txt",
    "cover.txt",
]

NUM_SEGMENTS = 20  # split each doc into 20 equal parts


def ethiopic_ratio(text):
    total = len(text.replace(' ', '').replace('\n', ''))
    if total == 0:
        return 0.0
    ethiopic = len(re.findall(r'[\u1200-\u137F]', text))
    return ethiopic / total


def main():
    for filename in FILES_TO_CHECK:
        filepath = os.path.join(INPUT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"NOT FOUND: {filename}")
            continue

        with open(filepath, encoding="utf-8") as f:
            text = f.read()

        total_len = len(text)
        segment_size = total_len // NUM_SEGMENTS

        print(f"\n{'='*70}")
        print(f"{filename}  ({total_len:,} total chars)")
        print(f"{'='*70}")
        print(f"{'Segment':<12}{'Position':<20}{'Ethiopic %':<12}{'Status'}")

        for i in range(NUM_SEGMENTS):
            start = i * segment_size
            end = start + segment_size if i < NUM_SEGMENTS - 1 else total_len
            segment = text[start:end]
            ratio = ethiopic_ratio(segment)
            pct_through = (start / total_len) * 100

            status = "OK" if ratio > 0.5 else ("LOW" if ratio > 0.2 else "PROBLEM")
            print(f"{i+1:<12}{pct_through:>5.0f}% through     {ratio*100:>6.1f}%      {status}")


if __name__ == "__main__":
    main()
