"""
Random-sample spot-check of applied confusable-pair/segmentation corrections.
=====================================================================
Reads telegram_s2_corrections_log_v2.jsonl (written directly by
clean_telegram_corpus_v2.py --run as each correction happens -- not
reconstructed after the fact) and prints a random sample of
(before -> after) pairs for manual review. This is the overcorrection
check: confirms the script isn't quietly "fixing" words that were
already correct.

Not exhaustive -- a human spot-check of ~40 random examples across the
total correction count is a cheap, worthwhile sanity pass before
trusting this at full scale, same discipline used throughout this
project's other cleaning scripts.

Usage:
    python scripts/verify_random_sample.py [--n 40] [--seed 42] [--method confusable|segmentation|all]
"""

import json
import random
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
LOG_PATH = SRC_DIR / "telegram_s2_corrections_log_v2.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--method", choices=["confusable", "segmentation", "all"], default="all")
    args = parser.parse_args()

    if not LOG_PATH.exists():
        print(f"[ERROR] not found: {LOG_PATH}")
        print("Run clean_telegram_corpus_v2.py --run first (this log is written during that pass).")
        return

    entries = []
    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if args.method == "all" or d.get("method") == args.method:
                entries.append(d)

    print(f"{len(entries):,} logged corrections match filter '{args.method}'\n")

    random.seed(args.seed)
    sample = random.sample(entries, min(args.n, len(entries)))

    counts = {}
    for d in entries:
        counts[d["method"]] = counts.get(d["method"], 0) + 1
    print("Breakdown by method:", counts, "\n")

    print(f"Random sample of {len(sample)} corrections for manual review:\n")
    for d in sample:
        print(f"  [{d['method']}]  '{d['before']}'  ->  '{d['after']}'")


if __name__ == "__main__":
    main()
