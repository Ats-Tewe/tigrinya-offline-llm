"""
Remove Untranslated English Blocks + Filesystem Junk (v5 - True Final)
============================================================================
Three fixes, evidence-based from diagnose_remaining_english.py results:

  1. Removes "mostly-English" blocks (>60% Latin script, >50 chars) —
     these are leftover untranslated content, not legitimate acronyms/
     proper nouns (which stay short and mixed into Tigrigna sentences,
     so they don't trigger this).

  2. NOTHING IS PERMANENTLY LOST: every removed English block is saved
     to a companion file so it can be sent through the NLLB translation
     pipeline later, rather than silently deleting real content —
     especially important for "Heritage Conservation..." (133 blocks)
     and "3899.txt" (45 blocks), which lost large untranslated sections.

  3. Filters out Windows filesystem/file-extraction artifacts
     (accidentally embedded paths like C:\\Users\\...\\AppData\\Local\\Temp,
     .rar references, "Next >", "Browse..." dialog text) — found
     specifically in cover.txt, a different problem from translation
     failure.

Run AFTER final_training_cleanup.py (v4):
    python scripts/remove_english_blocks_v5.py
"""

import os
import re

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_FINAL")
OUTPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_TRUE_FINAL")
REMOVED_DIR = os.path.join(BASE, "data", "cleaned", "removed_english_for_retranslation")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REMOVED_DIR, exist_ok=True)

MOSTLY_ENGLISH_RATIO = 0.6   # matches the diagnostic script's threshold
MIN_BLOCK_LEN = 50           # don't flag short blocks (likely just acronyms)

# Windows filesystem / file-extraction dialog artifacts
FILESYSTEM_JUNK_PATTERNS = [
    r'[A-Za-z]:\\[\w\s\\.\-()]+',          # C:\Users\...\AppData\...
    r'\bAppData\b', r'\bLocal\\Temp\b', r'\bLocal Temp\b',
    r'\.rar\b', r'\.zip\b(?!\s*[\u1200-\u137F])',
    r'\bNext\s*>+', r'\bBrowse\.\.\.', r'\bC:\\Users\\',
    r'\bTemp\\Rar\$', r'\bRar\$[A-Za-z]*\d*',
]
FILESYSTEM_JUNK_RE = re.compile('|'.join(FILESYSTEM_JUNK_PATTERNS))


def ethiopic_latin_ratio(text):
    eth = len(re.findall(r'[\u1200-\u137F]', text))
    latin = len(re.findall(r'[A-Za-z]', text))
    total = eth + latin
    if total == 0:
        return 0.0, 0.0
    return eth / total, latin / total


def is_mostly_english(block):
    if len(block.strip()) < MIN_BLOCK_LEN:
        return False
    eth_ratio, latin_ratio = ethiopic_latin_ratio(block)
    return latin_ratio > MOSTLY_ENGLISH_RATIO


def is_filesystem_junk(block):
    matches = FILESYSTEM_JUNK_RE.findall(block)
    # If filesystem junk makes up a large fraction of a short block,
    # treat the whole block as junk
    if matches and len(block.strip()) < 300:
        return True
    return False


def clean_document(text, filename):
    blocks = text.split('\n\n')
    kept_blocks = []
    removed_english_blocks = []
    removed_junk_count = 0

    for block in blocks:
        if is_filesystem_junk(block):
            removed_junk_count += 1
            continue
        if is_mostly_english(block):
            removed_english_blocks.append(block)
            continue
        kept_blocks.append(block)

    cleaned = '\n\n'.join(kept_blocks)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned).strip()

    return cleaned, removed_english_blocks, removed_junk_count


def main():
    print("=" * 70)
    print("REMOVING UNTRANSLATED ENGLISH BLOCKS + FILESYSTEM JUNK (v5)")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith('.txt') and not f.startswith('_')]

    total_english_blocks_saved = 0
    total_junk_removed = 0

    for filename in sorted(txt_files):
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding='utf-8') as f:
            text = f.read()

        original_len = len(text)
        cleaned, removed_english, junk_count = clean_document(text, filename)
        new_len = len(cleaned)

        # Save the final cleaned version
        out_path = os.path.join(OUTPUT_DIR, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(cleaned)

        # Save removed English blocks for future retranslation — nothing lost
        if removed_english:
            removed_path = os.path.join(REMOVED_DIR, filename.replace('.txt', '_english_blocks.txt'))
            with open(removed_path, 'w', encoding='utf-8') as f:
                f.write('\n\n---BLOCK SEPARATOR---\n\n'.join(removed_english))
            total_english_blocks_saved += len(removed_english)

        total_junk_removed += junk_count

        pct = 100 * (original_len - new_len) / original_len if original_len else 0
        flags = []
        if removed_english:
            flags.append(f"{len(removed_english)} English blocks -> saved for retranslation")
        if junk_count:
            flags.append(f"{junk_count} filesystem junk blocks removed")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""

        print(f"  {filename:55s}  {original_len:>9,} -> {new_len:>9,} chars "
              f"(-{pct:.1f}%){flag_str}")

    print("\n" + "=" * 70)
    print(f"DONE")
    print(f"  Final training-ready files: {OUTPUT_DIR}")
    print(f"  Removed English blocks (for retranslation): {REMOVED_DIR}")
    print(f"  Total English blocks saved for retranslation: {total_english_blocks_saved}")
    print(f"  Total filesystem-junk blocks removed: {total_junk_removed}")
    print("=" * 70)


if __name__ == "__main__":
    main()
