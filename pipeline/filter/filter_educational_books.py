"""
filter_educational_books.py — prepare Educational_Books_synthetic for CPT
=============================================================================
Applies the correct salvage_ratio guard before adding this source to the
CPT Stage 1 TRANSLATED pile.

WHY A DEDICATED FILTER IS NEEDED
─────────────────────────────────
salvage_ratio is:
  (a) a STRING, not a float   ("4/5", not 0.8)
  (b) absent from 96.7% of records

Record type breakdown (measured by coworker 2026-08-10):
  direct    10,418  (77%)  — no salvage_ratio field; these are the cleanest
  standard   2,613  (19%)  — no salvage_ratio field
  salvaged     450  ( 3%)  — has salvage_ratio

A naïve `salvage_ratio >= 0.8` drops every record lacking the field, including
the 10,418 clean `direct` records. The correct logic:

  keep if record_type != "salvaged"
  OR  parse_ratio(salvage_ratio) >= 0.8

Observed salvage_ratio values: 1/2, 2/3, 2/4, 3/4, 4/5, 4/4, 5/5, 6/6.
At >= 0.8 this keeps: 4/5, 4/4, 5/5, 6/6  (~200 of 450 salvaged records).

Original file is NEVER modified. Output is a new file.

Usage
─────
    python scripts/filter_educational_books.py --diagnostic
    python scripts/filter_educational_books.py --run
"""

import os
import sys
import json
import argparse
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_SRC = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                           "tigrinya", "Educational_Books_synthetic",
                           "educational_books_training_ready.jsonl")
DEFAULT_OUT = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                           "tigrinya", "Educational_Books_synthetic",
                           "educational_books_FILTERED.jsonl")

MIN_SALVAGE_RATIO = 0.8   # applied only to record_type == "salvaged"


def parse_ratio(s: str):
    """Parse '4/5' → 0.8. Returns None on any parse error (malformed field →
    keep the record; a metadata defect is not evidence of poor salvage quality)."""
    try:
        a, b = s.split("/")
        return int(a) / int(b)
    except Exception:
        return None


def keep(rec: dict, rej_reasons: Counter):
    rt = rec.get("record_type", "")
    if rt != "salvaged":
        return True   # direct and standard always kept
    sr = rec.get("salvage_ratio")
    if sr is None:
        return True   # no field → not a salvaged record despite tag
    ratio = parse_ratio(sr)
    if ratio is None:
        rej_reasons["unparseable_salvage_ratio"] += 1
        return True   # keep; log for visibility
    if ratio < MIN_SALVAGE_RATIO:
        rej_reasons["salvaged_below_threshold"] += 1
        return False
    return True


def run(args):
    rows = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    print(f"[read] {len(rows):,} records from {os.path.basename(args.src)}")

    type_counts = Counter(r.get("record_type", "unknown") for r in rows)
    print("[types]", dict(type_counts))

    kept, rejected = [], []
    rej_reasons = Counter()

    for rec in rows:
        if keep(rec, rej_reasons):
            kept.append(rec)
        else:
            rejected.append(rec)

    chars_in  = sum(len(r.get("text") or "") for r in rows)
    chars_out = sum(len(r.get("text") or "") for r in kept)

    print(f"\n[result] kept {len(kept):,} / {len(rows):,} records "
          f"({100*len(kept)/max(1,len(rows)):.1f}%)")
    print(f"         {chars_out/1e6:.2f} M chars kept of {chars_in/1e6:.2f} M "
          f"({100*chars_out/max(1,chars_in):.1f}%)")
    for reason, n in rej_reasons.most_common():
        print(f"  rejected [{reason}]: {n:,}")

    if not args.diagnostic:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rp = args.out.replace(".jsonl", "_rejected.jsonl")
        with open(rp, "w", encoding="utf-8") as f:
            for r in rejected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[out]   {args.out}")
        print(f"[out]   {rp}")
    else:
        print("[diagnostic] no files written")


def main():
    p = argparse.ArgumentParser(description="Filter Educational_Books_synthetic for CPT")
    p.add_argument("--src", default=DEFAULT_SRC)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic first, then --run")
    if os.path.abspath(args.src) == os.path.abspath(args.out):
        sys.exit("refusing to overwrite source file")
    if not os.path.exists(args.src):
        sys.exit(f"source not found: {args.src}")
    run(args)


if __name__ == "__main__":
    main()
