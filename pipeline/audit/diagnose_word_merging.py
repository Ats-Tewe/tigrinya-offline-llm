"""
Diagnose Word-Merging in Legacy .txt Files, Test Segmentation Approach
=====================================================================
Two things, in order:

1. Confirms the actual structure of the existing Tigrinya word-frequency
   cache (built earlier in this project for the Ge'ez letter-confusion
   correction work) -- rather than assume its schema, this prints real
   diagnostic info so the segmentation logic below can be built against
   the ACTUAL structure, not a guess.

2. Measures how common the word-merging problem (e.g. 'እንሆድማብእኡ'
   instead of 'እንሆ ድማ ብእኡ') actually is across a sample of the legacy
   .txt files, using a classic dictionary-based dynamic-programming
   word-segmentation algorithm: for each position in a token, find the
   split into known dictionary words that maximizes total word
   frequency (the same general technique behind tools like wordninja
   for English, adapted here using this project's own real Tigrinya
   frequency data instead of a generic English one).

This is diagnostic-only -- it does NOT modify any files. Run this
first to establish whether the problem is common enough to justify
building a full fix, and to confirm the segmentation approach actually
works on real merged-word examples, before committing to anything.

Usage:
    python scripts/diagnose_word_merging.py
"""

import json
import re
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).parent.parent
FREQ_CACHE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / ".tigrinya_word_freq_cache.json"
SAMPLE_FOLDER = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "BBC_s2"


def load_and_inspect_frequency_cache():
    print(f"Loading frequency cache ({FREQ_CACHE.stat().st_size / 1024 / 1024:.1f} MB)...")
    with open(FREQ_CACHE, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Top-level type: {type(data).__name__}")
    if isinstance(data, dict):
        print(f"Top-level key count: {len(data):,}")
        sample_items = list(data.items())[:5]
        print("Sample entries:")
        for k, v in sample_items:
            print(f"  {k!r}: {v!r} (value type: {type(v).__name__})")
    elif isinstance(data, list):
        print(f"List length: {len(data):,}")
        print(f"Sample entries: {data[:5]}")

    return data


def build_word_frequency_dict(raw_data):
    """Normalizes whatever the real cache structure turns out to be
    into a simple {word: frequency} dict for the segmentation
    algorithm below. Handles the most likely real structures."""
    if isinstance(raw_data, dict):
        # Could be {word: count} directly, or nested under a key
        sample_val = next(iter(raw_data.values())) if raw_data else None
        if isinstance(sample_val, (int, float)):
            return raw_data  # already {word: count}
        elif isinstance(sample_val, dict):
            # Might be {word: {"count": N, ...}} -- try to extract
            result = {}
            for k, v in raw_data.items():
                if isinstance(v, dict) and "count" in v:
                    result[k] = v["count"]
                elif isinstance(v, (int, float)):
                    result[k] = v
            if result:
                return result
    print("[WARN] Could not confidently normalize the frequency cache structure -- "
          "printed diagnostics above should clarify the real shape; adjust this "
          "function accordingly once confirmed.")
    return {}


def segment_word(token: str, word_freq: dict, max_word_len: int = 15):
    """Classic dictionary-based DP word segmentation: finds the split
    of a merged token into known words that maximizes total log-
    frequency. Returns the segmented string (space-separated) if a
    confident split is found, or the original token unchanged if not
    (never guesses blindly when uncertain)."""
    import math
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
                continue  # only split on KNOWN real words, never guess
            log_prob = dp[j][0] + math.log(freq / total_freq)
            if log_prob > best[0]:
                best = (log_prob, dp[j][1] + [candidate])
        dp[i] = best

    if dp[n][0] == NEG_INF:
        return token  # no confident segmentation found, leave unchanged
    return " ".join(dp[n][1])


def scan_for_merged_words(text: str, word_freq: dict, min_len: int = 8):
    """Finds tokens that are NOT in the known-word dictionary and are
    long enough to plausibly be multiple merged words, then attempts
    segmentation on each."""
    tokens = text.split()
    findings = []
    for token in tokens:
        clean_token = re.sub(r'[፡።፣፤፥፦!?።\.\,]', '', token)
        if len(clean_token) < min_len:
            continue
        if clean_token in word_freq:
            continue  # it's a real known word already, not merged
        segmented = segment_word(clean_token, word_freq)
        if segmented != clean_token and len(segmented.split()) >= 2:
            findings.append((token, segmented))
    return findings


def main():
    raw_data = load_and_inspect_frequency_cache()
    word_freq = build_word_frequency_dict(raw_data)
    print(f"\nNormalized word-frequency dictionary size: {len(word_freq):,} words")

    if not word_freq:
        print("Cannot proceed with segmentation testing until the cache structure is confirmed. Stopping.")
        return

    test_case = "እንሆድማብእኡ"
    result = segment_word(test_case, word_freq)
    print(f"\nTest case: {test_case!r} -> {result!r}")

    print(f"\nScanning a sample of {SAMPLE_FOLDER.name} for merged-word frequency...")
    txt_files = sorted(SAMPLE_FOLDER.glob("*.txt"))[:10]
    total_words_checked = 0
    total_merged_found = 0
    examples = []

    for txt_file in txt_files:
        with open(txt_file, "r", encoding="utf-8") as f:
            text = f.read()
        total_words_checked += len(text.split())
        findings = scan_for_merged_words(text, word_freq)
        total_merged_found += len(findings)
        examples.extend(findings[:3])

    print(f"\nChecked {len(txt_files)} files, {total_words_checked:,} total tokens")
    print(f"Likely merged-word instances found: {total_merged_found:,} "
          f"({total_merged_found / max(total_words_checked, 1) * 100:.2f}% of tokens)")
    print(f"\nSample corrections found:")
    for original, fixed in examples[:15]:
        print(f"  {original!r} -> {fixed!r}")


if __name__ == "__main__":
    main()
