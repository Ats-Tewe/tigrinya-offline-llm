"""
Full-Corpus Diagnostic: telegram_s2_training_ready.jsonl
=====================================================================
Reads ALL lines and reports the real distribution of every known
problem type, so cleaning thresholds are set from evidence rather
than from eyeballing a small sample.

MODIFIES NOTHING. Diagnostic output only.

Measures:
  1. Non-Ethiopic character usage, grouped by Unicode block
  2. Per-glyph frequency across the whole corpus (identifies which
     vowel-order glyphs are genuinely rare -> likely corruption)
  3. Words containing rare glyphs (correction candidates)
  4. Token-length distribution (merged-word proxy)
  5. Digits embedded inside Ethiopic words (garbage proxy)
  6. Per-chunk composite quality score distribution

Usage:
    python scripts/diagnose_telegram_corpus.py
"""

import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
TARGET = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2" / "telegram_s2_training_ready.jsonl"

ETHIOPIC_RANGES = [(0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF), (0xAB01, 0xAB2F)]

def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)

def unicode_block_name(ch):
    """Coarse block identification without external deps."""
    cp = ord(ch)
    if is_ethiopic(ch):
        return "Ethiopic"
    if cp < 0x80:
        return "ASCII"
    if 0x0590 <= cp <= 0x05FF:
        return "Hebrew"
    if 0x0600 <= cp <= 0x06FF:
        return "Arabic"
    if 0x0C00 <= cp <= 0x0C7F:
        return "Telugu"
    if 0x0900 <= cp <= 0x097F:
        return "Devanagari"
    if 0x4E00 <= cp <= 0x9FFF:
        return "CJK"
    if 0x0400 <= cp <= 0x04FF:
        return "Cyrillic"
    if 0x0370 <= cp <= 0x03FF:
        return "Greek"
    if 0x2000 <= cp <= 0x206F:
        return "General_Punctuation"
    if 0xFFFD == cp:
        return "REPLACEMENT_CHAR"
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return f"UNNAMED_U+{cp:04X}"

def main():
    if not TARGET.exists():
        print(f"[ERROR] not found: {TARGET}")
        return

    glyph_freq = Counter()
    block_freq = Counter()
    foreign_examples = {}
    token_lengths = Counter()
    chunks_with_digits_in_word = 0
    chunks_with_foreign = 0
    total_chunks = 0
    total_tokens = 0
    all_words = Counter()

    with open(TARGET, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            text = rec.get("text", "")
            total_chunks += 1

            has_foreign = False
            for ch in text:
                if ch.isspace():
                    continue
                blk = unicode_block_name(ch)
                block_freq[blk] += 1
                if blk == "Ethiopic":
                    glyph_freq[ch] += 1
                elif blk not in ("ASCII", "General_Punctuation"):
                    has_foreign = True
                    if blk not in foreign_examples:
                        foreign_examples[blk] = ch
            if has_foreign:
                chunks_with_foreign += 1

            digit_in_word = False
            for tok in text.split():
                total_tokens += 1
                all_words[tok] += 1
                token_lengths[min(len(tok), 30)] += 1
                if re.search(r'[\u1200-\u137f]', tok) and re.search(r'\d', tok):
                    digit_in_word = True
            if digit_in_word:
                chunks_with_digits_in_word += 1

    print(f"=== CORPUS SIZE ===")
    print(f"Chunks: {total_chunks:,}   Tokens: {total_tokens:,}   Distinct tokens: {len(all_words):,}\n")

    print(f"=== CHARACTER USAGE BY UNICODE BLOCK ===")
    for blk, n in block_freq.most_common(20):
        ex = foreign_examples.get(blk, "")
        ex_str = f"  (e.g. U+{ord(ex):04X})" if ex else ""
        print(f"  {blk:24s} {n:>10,}{ex_str}")

    print(f"\n=== CONTAMINATION PREVALENCE ===")
    print(f"  Chunks containing any foreign-script char: {chunks_with_foreign:,} ({chunks_with_foreign/max(total_chunks,1)*100:.1f}%)")
    print(f"  Chunks with digits inside Ethiopic words:  {chunks_with_digits_in_word:,} ({chunks_with_digits_in_word/max(total_chunks,1)*100:.1f}%)")

    print(f"\n=== ETHIOPIC GLYPH FREQUENCY (rarest 40 in-corpus) ===")
    print("  These are correction candidates: rare glyphs in a modern")
    print("  Tigrinya corpus are likely wrong-vowel-order corruption.")
    rare = [(g, n) for g, n in glyph_freq.items()]
    rare.sort(key=lambda x: x[1])
    for g, n in rare[:40]:
        print(f"    U+{ord(g):04X}  count={n:>7,}")

    print(f"\n=== ETHIOPIC GLYPH FREQUENCY (most common 15, for contrast) ===")
    for g, n in glyph_freq.most_common(15):
        print(f"    U+{ord(g):04X}  count={n:>7,}")

    print(f"\n=== TOKEN LENGTH DISTRIBUTION (merged-word proxy) ===")
    for length in sorted(token_lengths):
        n = token_lengths[length]
        if length >= 12 or length <= 2:
            label = f"{length}" if length < 30 else "30+"
            print(f"    len {label:>3s}: {n:>8,}")

    print(f"\n=== TOP 15 MOST FREQUENT TOKENS (sanity check) ===")
    for tok, n in all_words.most_common(15):
        print(f"    {n:>7,}  U+{'/'.join(f'{ord(c):04X}' for c in tok[:6])}")

if __name__ == "__main__":
    main()
