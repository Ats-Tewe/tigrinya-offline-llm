"""
Discover additional confirmed confusable-pairs by mining the full
corpus for single-character substitution patterns, broadened beyond
same-Ethiopic-row candidates (which is what generate_confusable_candidates
already covers) to ANY character -- specifically to catch cross-row
Ethiopic confusables (like TZOA/FA) and cross-script confusables (like
Hebrew Kaf / Ethiopic Ka) that the existing row-arithmetic search can
never reach, since it only ever searches within one consonant's own
8-wide Unicode row.

This is the SAME self-bootstrapped methodology already used once this
session (the original corpus-mining pass that found ge/gi, ze/zi,
etc.) -- broadened in scope, not loosened in rigor. Every candidate
pattern found here still requires independent evidence: many
DIFFERENT word-pairs must support the same character substitution
before it's surfaced, and it is presented for human review before
being trusted, exactly like the original pairs were.

This does NOT touch the LLM-assist prompt or any generation logic --
it only expands the deterministic, self-bootstrapped CONFIRMED_PAIRS
list once a pattern is manually confirmed as genuine correction
(not grammar, not coincidence).

Usage:
    python scripts/find_confusable_patterns.py
"""

import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2" / "telegram_s2_training_ready.jsonl"

ETHIOPIC_RANGES = [(0x1200, 0x137F), (0x1380, 0x139F)]
PUNCT_CODEPOINTS = [0x1361, 0x1362, 0x1363, 0x1364, 0x1365, 0x1366]
PUNCT_CHARS = set(chr(cp) for cp in PUNCT_CODEPOINTS) | set(".,!?")


def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def load_word_freq():
    word_freq = Counter()
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            for tok in d.get("text", "").split():
                core = strip_punct(tok)
                if core:
                    word_freq[core] += 1
    return word_freq


def main():
    print("Loading full corpus and building word-frequency table...")
    word_freq = load_word_freq()
    print(f"  {len(word_freq):,} unique words\n")

    print("Grouping same-length words by wildcard pattern (masking each")
    print("position in turn) to find single-character-substitution pairs,")
    print("with NO restriction to same-Ethiopic-row characters this time...")

    by_length = {}
    for w in word_freq:
        by_length.setdefault(len(w), []).append(w)

    substitution_events = Counter()
    examples = {}

    for length, words in by_length.items():
        if length < 2:
            continue
        pattern_groups = {}
        for w in words:
            for i in range(length):
                pattern = w[:i] + "\0" + w[i+1:]
                pattern_groups.setdefault(pattern, []).append((i, w))

        for pattern, entries in pattern_groups.items():
            if len(entries) < 2:
                continue
            for idx_a in range(len(entries)):
                for idx_b in range(idx_a + 1, len(entries)):
                    i1, w1 = entries[idx_a]
                    i2, w2 = entries[idx_b]
                    f1, f2 = word_freq[w1], word_freq[w2]
                    if f1 == 0 or f2 == 0:
                        continue
                    # Only interested in pairs where one side is common
                    # and the other is rare -- same evidence bar as before.
                    if f1 >= 15 * f2 and f2 <= 10:
                        rare_ch, common_ch = w2[i2], w1[i1]
                    elif f2 >= 15 * f1 and f1 <= 10:
                        rare_ch, common_ch = w1[i1], w2[i2]
                    else:
                        continue
                    if rare_ch == common_ch:
                        continue
                    substitution_events[(rare_ch, common_ch)] += 1
                    examples.setdefault((rare_ch, common_ch), [])
                    if len(examples[(rare_ch, common_ch)]) < 3:
                        pair = (w2, w1) if f1 >= f2 else (w1, w2)
                        examples[(rare_ch, common_ch)].append(pair)

    print(f"\nFound {len(substitution_events)} distinct substitution patterns\n")
    print("Top 40 by number of independent word-pairs supporting them")
    print("(marking whether each is same-Ethiopic-row, cross-row, or cross-script):\n")

    for (rare, common), count in substitution_events.most_common(40):
        rare_cp, common_cp = ord(rare), ord(common)
        rare_ethiopic = is_ethiopic(rare)
        common_ethiopic = is_ethiopic(common)

        if not rare_ethiopic:
            category = "CROSS-SCRIPT (not Ethiopic at all!)"
        elif not common_ethiopic:
            category = "target not Ethiopic (unusual)"
        else:
            rare_row = ((rare_cp - 0x1200) // 8) * 8
            common_row = ((common_cp - 0x1200) // 8) * 8
            category = "same-row (already reachable)" if rare_row == common_row else "CROSS-ROW"

        ex = examples[(rare, common)]
        ex_str = ", ".join(f"{a}->{b}" for a, b in ex)
        print(f"  {count:4d} pairs  U+{rare_cp:04X}->U+{common_cp:04X}  [{category}]  {rare}->{common}   e.g. {ex_str}")


if __name__ == "__main__":
    main()
