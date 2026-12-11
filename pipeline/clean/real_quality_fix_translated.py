"""
Real Quality Fix for Translated Tigrigna .txt Files (v2)
=============================================================
Fixes three concrete problems found by direct inspection:

  1. Replacement characters (U+FFFD) were being COUNTED but never
     actually removed from the saved text. Now they're stripped.
     (Note: this removes the garbage placeholder, it cannot recover
     the original character that was lost — same principle as our
     earlier amharic_corpus.jsonl fix.)

  2. Fragmented paragraph breaks: sentences that don't end in real
     sentence-ending punctuation get REJOINED with the next block,
     instead of leaving mid-sentence breaks as if they were paragraph
     boundaries. This restores proper flowing prose.

  3. Letter-spaced stylized headers (e.g. "R E S E A R C H") get
     collapsed back into normal words.

Run:
    python scripts/real_quality_fix_translated.py
"""

import os
import re
import unicodedata

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated")
OUTPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_v2")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SENTENCE_END_RE = re.compile(r'[።፧!?\.]\s*$')
LIST_MARKER_RE = re.compile(r'^\s*(?:[0-9]+[\.\)]|[a-zA-Z][\.\)]|[•·–—\-\*])\s')


def fix_letter_spaced_headers(text):
    """Collapse stylized letter-spaced text like 'R E S E A R C H' -> 'RESEARCH'."""
    def collapse(match):
        return match.group(0).replace(' ', '')
    # Match sequences of 4+ single letters/digits each separated by exactly one space
    pattern = re.compile(r'\b(?:[A-Za-z0-9]\s){3,}[A-Za-z0-9]\b')
    return pattern.sub(collapse, text)


def remove_replacement_chars(text):
    """Strip U+FFFD corruption markers. Cannot recover lost content,
    only removes the visible garbage placeholder."""
    # Remove the character and clean up any resulting double-spaces
    text = text.replace('\ufffd', '')
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text


def rejoin_fragmented_paragraphs(raw_blocks):
    """Merge paragraph blocks that don't end in real sentence-ending
    punctuation with the following block, restoring flowing prose."""
    merged = []
    buffer = ""

    for block in raw_blocks:
        block = block.strip()
        if not block:
            if buffer:
                merged.append(buffer)
                buffer = ""
            continue

        # Headers/list items stay as their own units — don't merge into these
        if block.startswith('#') or LIST_MARKER_RE.match(block):
            if buffer:
                merged.append(buffer)
                buffer = ""
            merged.append(block)
            continue

        if buffer:
            buffer = buffer.rstrip() + " " + block
        else:
            buffer = block

        # If this block ends with real sentence-ending punctuation,
        # the thought is complete — flush it
        if SENTENCE_END_RE.search(block):
            merged.append(buffer)
            buffer = ""

    if buffer:
        merged.append(buffer)

    return merged


def clean_document(text):
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]', '', text)
    text = remove_replacement_chars(text)
    text = fix_letter_spaced_headers(text)

    # Split on double-newline (paragraph blocks as extracted), rejoin fragments
    raw_blocks = text.split('\n\n')
    merged_blocks = rejoin_fragmented_paragraphs(raw_blocks)

    text = '\n\n'.join(merged_blocks)

    # Final tidy-up
    text = re.sub(r'፡+', '፡', text)
    text = re.sub(r'።+', '።', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def main():
    print("=" * 70)
    print("REAL QUALITY FIX (v2) — corruption removal + paragraph rejoining")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith('.txt') and not f.startswith('_')]

    for filename in sorted(txt_files):
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding='utf-8') as f:
            text = f.read()

        before_replacement_count = text.count('\ufffd')
        before_blocks = len(text.split('\n\n'))

        cleaned = clean_document(text)

        after_replacement_count = cleaned.count('\ufffd')
        after_blocks = len(cleaned.split('\n\n'))

        out_path = os.path.join(OUTPUT_DIR, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(cleaned)

        print(f"  {filename:55s}  corruption: {before_replacement_count}->{after_replacement_count}  "
              f"blocks: {before_blocks:,}->{after_blocks:,}")

    print(f"\nDone. Fixed files saved to: {OUTPUT_DIR}")
    print("Compare a few files against the originals before using this as your final version.")


if __name__ == "__main__":
    main()
