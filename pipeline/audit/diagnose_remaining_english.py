"""
Diagnose Remaining English Content After Cleaning
=====================================================
Before deciding how aggressively to remove English, this shows WHAT
kind of English content remains after the final_training_cleanup.py
pass — isolated acronyms/proper nouns vs. entire untranslated blocks.

Run:
    python scripts/diagnose_remaining_english.py
"""

import os
import re
from collections import Counter

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "data", "cleaned", "tigrigna_translated_FINAL")

ENGLISH_WORD_RE = re.compile(r'\b[A-Za-z]{2,}\b')


def analyze_file(filepath):
    with open(filepath, encoding='utf-8') as f:
        text = f.read()

    total_chars = len(text.replace(' ', '').replace('\n', ''))
    english_words = ENGLISH_WORD_RE.findall(text)
    english_char_count = sum(len(w) for w in english_words)

    # Find blocks that are MOSTLY English (likely untranslated content,
    # not just scattered acronyms)
    blocks = text.split('\n\n')
    mostly_english_blocks = 0
    for block in blocks:
        if len(block.strip()) < 50:
            continue
        eth = len(re.findall(r'[\u1200-\u137F]', block))
        latin = len(re.findall(r'[A-Za-z]', block))
        total = eth + latin
        if total > 0 and latin / total > 0.6:
            mostly_english_blocks += 1

    # Most common English tokens (helps identify: acronyms vs junk)
    word_counts = Counter(w for w in english_words if len(w) <= 15)

    return {
        "total_chars": total_chars,
        "english_word_count": len(english_words),
        "english_char_pct": round(100 * english_char_count / total_chars, 2) if total_chars else 0,
        "mostly_english_blocks": mostly_english_blocks,
        "top_english_words": word_counts.most_common(10),
    }


def main():
    print("=" * 70)
    print("REMAINING ENGLISH CONTENT DIAGNOSIS")
    print("=" * 70)

    txt_files = [f for f in os.listdir(INPUT_DIR)
                 if f.endswith('.txt') and not f.startswith('_')]

    total_mostly_english_blocks = 0

    for filename in sorted(txt_files):
        filepath = os.path.join(INPUT_DIR, filename)
        stats = analyze_file(filepath)
        total_mostly_english_blocks += stats["mostly_english_blocks"]

        flag = " <-- HAS FULLY-ENGLISH BLOCKS" if stats["mostly_english_blocks"] > 0 else ""
        print(f"\n{filename}")
        print(f"  English content: {stats['english_char_pct']}% of characters "
              f"({stats['english_word_count']} words)")
        print(f"  Mostly-English blocks (likely untranslated): {stats['mostly_english_blocks']}{flag}")
        print(f"  Most common English words: {[w for w, c in stats['top_english_words']]}")

    print("\n" + "=" * 70)
    print(f"TOTAL mostly-English blocks across all files: {total_mostly_english_blocks}")
    print("=" * 70)
    print("\nInterpretation guide:")
    print("  - If 'top English words' are mostly acronyms/proper nouns")
    print("    (UN, EU, TPLF, names) -> likely fine to KEEP, this is normal")
    print("    mixed-language usage.")
    print("  - If 'mostly-English blocks' > 0 -> these are likely leftover")
    print("    untranslated paragraphs, worth removing or flagging for")
    print("    retranslation.")


if __name__ == "__main__":
    main()
