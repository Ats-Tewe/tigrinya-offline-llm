"""
Single-File Word-Segmentation Test
=====================================================================
Applies the dictionary-based word-segmentation fix to ONE file only
(Cleaned_statue.txt), writing the result to a NEW file next to the
original -- so you can open both side-by-side in a text editor and
compare directly, before running this across the full corpus.

Does NOT modify or overwrite the original file. Does NOT print large
amounts of text content to the console -- only summary statistics and
a small number of short before/after WORD-level examples (not full
sentences/paragraphs), so you can verify the fix is working without
needing large text dumped into the terminal either.

Usage:
    python scripts/test_segment_single_file.py
"""

import json
import re
import math
from pathlib import Path

ROOT = Path(__file__).parent.parent
FREQ_CACHE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / ".tigrinya_word_freq_cache.json"
TARGET_FILE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "GoodTigrignaBooks_s2" / "Cleaned_statue.txt"
OUTPUT_FILE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "GoodTigrignaBooks_s2" / "Cleaned_statue_SEGMENTED_TEST.txt"


def load_word_frequency_dict():
    print(f"Loading frequency cache ({FREQ_CACHE.stat().st_size / 1024 / 1024:.1f} MB)...")
    with open(FREQ_CACHE, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, dict):
        sample_val = next(iter(raw_data.values())) if raw_data else None
        if isinstance(sample_val, (int, float)):
            return raw_data
        elif isinstance(sample_val, dict):
            result = {}
            for k, v in raw_data.items():
                if isinstance(v, dict) and "count" in v:
                    result[k] = v["count"]
                elif isinstance(v, (int, float)):
                    result[k] = v
            if result:
                return result

    print("[WARN] Could not confidently normalize the frequency cache structure.")
    return {}


def segment_word(token: str, word_freq: dict, max_word_len: int = 15):
    n = len(token)
    if n == 0:
        return token

    NEG_INF = float("-inf")
    dp = [(NEG_INF, [])] * (n + 1)
    dp[0] = (0.0, [])

    total_freq = sum(word_freq.values()) or 1

    for i in range(1, n + 1):
        best = (NEG_INF, [])
        for j in range(max(0, i - max_word_len), i):
            if dp[j][0] == NEG_INF:
                continue
            candidate = token[j:i]
            freq = word_freq.get(candidate, 0)
            if freq == 0:
                continue
            log_prob = dp[j][0] + math.log(freq / total_freq)
            if log_prob > best[0]:
                best = (log_prob, dp[j][1] + [candidate])
        dp[i] = best

    if dp[n][0] == NEG_INF:
        return token
    return " ".join(dp[n][1])


def process_file(word_freq: dict, min_len: int = 8):
    with open(TARGET_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = re.split(r'(\s+)', text)  # keep whitespace to preserve formatting
    output_tokens = []
    changes = []

    for token in tokens:
        if token.strip() == "":
            output_tokens.append(token)
            continue

        clean_token = re.sub(r'[፡።፣፤፥፦!?\.\,]', '', token)
        trailing_punct = token[len(clean_token):] if token.startswith(clean_token) else ""

        if len(clean_token) < min_len or clean_token in word_freq:
            output_tokens.append(token)
            continue

        segmented = segment_word(clean_token, word_freq)
        if segmented != clean_token and len(segmented.split()) >= 2:
            output_tokens.append(segmented + trailing_punct)
            if len(changes) < 20:
                changes.append((token, segmented))
        else:
            output_tokens.append(token)

    result_text = "".join(output_tokens)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(result_text)

    return changes, len(tokens)


def main():
    word_freq = load_word_frequency_dict()
    print(f"Normalized word-frequency dictionary size: {len(word_freq):,} words\n")

    if not word_freq:
        print("Cannot proceed until the cache structure is confirmed. Stopping.")
        return

    if not TARGET_FILE.exists():
        print(f"[ERROR] Target file not found: {TARGET_FILE}")
        return

    print(f"Processing: {TARGET_FILE.name}")
    changes, total_tokens = process_file(word_freq)

    print(f"\nDone.")
    print(f"  Total tokens in file: {total_tokens:,}")
    print(f"  Words segmented: {len(changes)} (showing up to 20 examples below)")
    print(f"  Output written to: {OUTPUT_FILE}")
    print(f"\n  Open both files in a text editor to compare directly:")
    print(f"    Original:  {TARGET_FILE}")
    print(f"    Segmented: {OUTPUT_FILE}")
    print(f"\n  Sample word-level corrections found (not full sentences):")
    for original, fixed in changes:
        print(f"    {original!r} -> {fixed!r}")


if __name__ == "__main__":
    main()
