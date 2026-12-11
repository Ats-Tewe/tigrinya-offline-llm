"""
Spot-check a random sample of LLM-assist resolutions with full context.
=====================================================================
Shows, for each sampled chunk: the full text, and every flagged word
alongside its candidates and the decision made -- enough to judge
whether each decision was reasonable without needing to re-derive
context by hand.

By default samples only from chunks at or above --min-index, so you
can focus review on freshly-added resolutions (e.g. from a resumed
Gemini run) rather than re-reviewing chunks already checked earlier.

Usage:
    python scripts/spot_check_llm_assist.py --n 20 --min-index 150
"""

import json
import random
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
BATCH_FILE = SRC_DIR / "telegram_s2_llm_assist_batches.jsonl"
RESOLUTIONS_FILE = SRC_DIR / "telegram_s2_llm_assist_resolutions.jsonl"


def load_jsonl(path):
    records = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                records[d["chunk_id"]] = d
    return records


def chunk_index(chunk_id):
    return int(chunk_id.split("_")[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--min-index", type=int, default=0, help="Only sample chunks with index >= this (focus on newly-added resolutions)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--only-with-changes", action="store_true", help="Only show chunks with at least one non-UNCHANGED decision")
    args = parser.parse_args()

    batches = load_jsonl(BATCH_FILE)
    resolutions = load_jsonl(RESOLUTIONS_FILE)

    candidates = [
        (cid, res) for cid, res in resolutions.items()
        if chunk_index(cid) >= args.min_index
    ]
    if args.only_with_changes:
        candidates = [
            (cid, res) for cid, res in candidates
            if any(r["decision"] not in ("UNCHANGED",) for r in res["resolutions"])
        ]

    print(f"{len(candidates)} chunks match filter (min_index={args.min_index})\n")

    if args.seed is not None:
        random.seed(args.seed)
    sample = random.sample(candidates, min(args.n, len(candidates)))

    for cid, res in sample:
        batch = batches.get(cid)
        if batch is None:
            continue
        print(f"=== {cid} ===")
        print(f"TEXT: {batch['text']}\n")
        decisions_by_pos = {r["position"]: r["decision"] for r in res["resolutions"]}
        for fw in batch["flagged_words"]:
            pos = fw["position"]
            decision = decisions_by_pos.get(pos, "???")
            print(f"  word='{fw['word']}'  candidates={fw['candidates']}  ->  DECISION: {decision}")

        split_by_pos = {r["position"]: r["decision"] for r in res.get("split_resolutions", [])}
        for mc in batch.get("merge_candidates", []):
            pos = mc["position"]
            decision = split_by_pos.get(pos, "???")
            print(f"  [merge?] word='{mc['word']}'  ->  DECISION: {decision}")
        print()


if __name__ == "__main__":
    main()
