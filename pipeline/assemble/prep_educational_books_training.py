"""
Script 39: Prepare Educational_Books_synthetic for Tigrinya Model Training
===========================================================================
Reads the raw translated.jsonl from the NLLB educational-books translation
pipeline and produces a clean, consistently-schemaed training-ready JSONL.

Input:
  data/cleaned/final/tigrinya/Educational_Books_synthetic/translated.jsonl
  (13,600 lines; two record types: standard + salvaged)

Output:
  data/cleaned/final/tigrinya/Educational_Books_synthetic/educational_books_training_ready.jsonl

Record types in the input
--------------------------
Standard (passed LaBSE roundtrip threshold):
  {"text": "...", "source": "synthetic:nllb_educational_books:...",
   "english_original": "...", "roundtrip_similarity": 0.878}

Salvaged (best sentences kept from low-similarity chunks):
  {"text": "...", "source": "synthetic:nllb_educational_books_salvaged:...",
   "english_original": "...", "salvage_kept_sentences": 4, "salvage_total_sentences": 5}

Direct (translated without LaBSE verification, majority of records):
  {"text": "...", "source": "synthetic:nllb_educational_books:...",
   "english_original": "..."}

Output schema (aligned with tigray_genocide_training_ready.jsonl):
  {"text": "...", "source": "...", "english_original": "...",
   "roundtrip_score": 0.878, "record_type": "standard"}
  {"text": "...", "source": "...", "english_original": "...",
   "roundtrip_score": 0.80, "record_type": "salvaged", "salvage_ratio": "4/5"}
  {"text": "...", "source": "...", "english_original": "...",
   "roundtrip_score": null, "record_type": "direct"}

Filtering applied:
  - text shorter than MIN_TEXT_CHARS characters → dropped
  - exact-duplicate text (sha256 hash) → dropped
  - salvaged records with roundtrip_score (salvage_ratio) below MIN_SALVAGE_RATIO → dropped

No word-level or dictionary-based modifications are made to the text.

Usage:
    python scripts/prep_educational_books_training.py [--dry-run]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
IN_FILE  = ROOT / "data/cleaned/final/tigrinya/Educational_Books_synthetic/translated.jsonl"
OUT_FILE = ROOT / "data/cleaned/final/tigrinya/Educational_Books_synthetic/educational_books_training_ready.jsonl"

MIN_TEXT_CHARS   = 40     # drop text shorter than this (OCR fragments, lone numbers)
MIN_SALVAGE_RATIO = 0.50  # drop salvaged records where <50% of sentences were kept


def normalize(rec: dict) -> dict | None:
    """Return a normalized record or None if the record should be dropped."""
    text = rec.get("text", "").strip()
    if len(text) < MIN_TEXT_CHARS:
        return None

    source = rec.get("source", "")
    english_original = rec.get("english_original", "")

    if "roundtrip_similarity" in rec:
        # Standard translation record
        return {
            "text":             text,
            "source":           source,
            "english_original": english_original,
            "roundtrip_score":  round(rec["roundtrip_similarity"], 4),
            "record_type":      "standard",
        }
    elif "salvage_kept_sentences" in rec:
        kept  = rec["salvage_kept_sentences"]
        total = rec["salvage_total_sentences"]
        ratio = kept / total if total > 0 else 0.0
        if ratio < MIN_SALVAGE_RATIO:
            return None
        return {
            "text":             text,
            "source":           source,
            "english_original": english_original,
            "roundtrip_score":  round(ratio, 4),
            "record_type":      "salvaged",
            "salvage_ratio":    f"{kept}/{total}",
        }
    else:
        # Direct translation — no LaBSE roundtrip was run
        return {
            "text":             text,
            "source":           source,
            "english_original": english_original,
            "roundtrip_score":  None,
            "record_type":      "direct",
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Print stats only, do not write output")
    args = parser.parse_args()

    counts = {
        "total_in":        0,
        "dropped_short":   0,
        "dropped_ratio":   0,
        "dropped_dedup":   0,
        "standard":        0,
        "salvaged":        0,
        "direct":          0,
        "total_out":       0,
    }

    seen_hashes: set[str] = set()
    out_records: list[str] = []

    print(f"Reading {IN_FILE} ...")
    with IN_FILE.open(encoding="utf-8") as fh:
        for raw_line in fh:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            counts["total_in"] += 1

            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError as e:
                print(f"  [WARN] JSON parse error on line {counts['total_in']}: {e}", file=sys.stderr)
                continue

            out = normalize(rec)

            if out is None:
                # Figure out why it was dropped
                text = rec.get("text", "").strip()
                if len(text) < MIN_TEXT_CHARS:
                    counts["dropped_short"] += 1
                else:
                    counts["dropped_ratio"] += 1
                continue

            text_hash = hashlib.sha256(out["text"].encode()).hexdigest()
            if text_hash in seen_hashes:
                counts["dropped_dedup"] += 1
                continue
            seen_hashes.add(text_hash)

            counts[out["record_type"]] += 1
            counts["total_out"] += 1
            out_records.append(json.dumps(out, ensure_ascii=False))

    print(f"\n=== Educational_Books preparation summary ===")
    print(f"  Input records:          {counts['total_in']:>6,}")
    print(f"  Dropped (too short):    {counts['dropped_short']:>6,}  (< {MIN_TEXT_CHARS} chars)")
    print(f"  Dropped (low ratio):    {counts['dropped_ratio']:>6,}  (salvage ratio < {MIN_SALVAGE_RATIO:.0%})")
    print(f"  Dropped (duplicates):   {counts['dropped_dedup']:>6,}")
    print(f"  ---")
    print(f"  Output: standard        {counts['standard']:>6,}  (passed LaBSE roundtrip ≥ 0.55)")
    print(f"  Output: salvaged        {counts['salvaged']:>6,}  (best sentences, ratio ≥ {MIN_SALVAGE_RATIO:.0%})")
    print(f"  Output: direct          {counts['direct']:>6,}  (no roundtrip score)")
    print(f"  Total output records:   {counts['total_out']:>6,}")

    if args.dry_run:
        print("\n[dry-run] No file written.")
        return

    print(f"\nWriting {OUT_FILE} ...")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as fh:
        for line in out_records:
            fh.write(line + "\n")

    size_mb = OUT_FILE.stat().st_size / 1_048_576
    print(f"Done. {OUT_FILE.name}: {counts['total_out']:,} records, {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
