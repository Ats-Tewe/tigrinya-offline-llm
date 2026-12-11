"""
`prep_mmlu_pro_training`: Prepare MMLU-Pro Tigrinya Translation for Model Training
====================================================================
Reads the completed NLLB-translated MMLU-Pro train file downloaded from
the training server and produces a training-ready JSONL.

Input:
  data/cleaned/final/tigrinya/MMLU_Pro_synthetic/train_server_full.jsonl.jsonl
  (5,872 records; TIGER-Lab/MMLU-Pro test split, 85% train portion,
   translated EN→TI with NLLB-1.3B + LaBSE roundtrip verification)

Output:
  data/cleaned/final/tigrinya/MMLU_Pro_synthetic/mmlu_pro_training_ready.jsonl

Record schema from server:
  {
    "question_id": 157,
    "question": "Tigrinya question text",
    "options": ["A text", "B text", ..., "J text"],   # 10 options
    "answer_index": 0,                                # 0-based index
    "answer": "A",                                    # letter A-J
    "category": "business",
    "english_original_question": "...",
    "english_original_options": ["...", ...],
    "roundtrip_scores": {
      "question_score": 0.879,
      "option_scores": [1.0, 0.84, ...]
    },
    "split": "train",
    "source": "synthetic:nllb_mmlu_pro_translated"
  }

Output format — each record becomes a structured instruction text:
  ሕቶ: {question}

  ኣማርጺያታት:
  A) {options[0]}
  B) {options[1]}
  ...
  J) {options[9]}

  ቅኑዕ መልሲ: {answer}

Quality filters applied:
  - question_score < MIN_QUESTION_SCORE → dropped (low translation quality)
  - min(option_scores) < MIN_OPTION_SCORE → dropped (at least one bad option)
  - duplicate question_id → dropped (keep first occurrence)
  NOTE: items already passed roundtrip at translation time (45.8% quarantine
  rate during translation), so thresholds here are a safety net only.

No word-level or dictionary-based modifications are made to the text.

Usage:
    python scripts/prep_mmlu_pro_training.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT     = Path(__file__).parent.parent
IN_FILE  = ROOT / "data/cleaned/final/tigrinya/MMLU_Pro_synthetic/train_server_full.jsonl.jsonl"
OUT_FILE = ROOT / "data/cleaned/final/tigrinya/MMLU_Pro_synthetic/mmlu_pro_training_ready.jsonl"

OPTION_LETTERS = list("ABCDEFGHIJ")   # MMLU-Pro uses 10 options

MIN_QUESTION_SCORE = 0.55
MIN_OPTION_SCORE   = 0.50   # slightly lower — numeric options score 1.0, so this catches only genuinely bad ones


def format_text(rec: dict) -> str:
    question = rec["question"].strip()
    options  = rec["options"]
    answer   = rec["answer"]

    lines = [f"ሕቶ: {question}", "", "ኣማርጺያታት:"]
    for i, opt in enumerate(options):
        letter = OPTION_LETTERS[i] if i < len(OPTION_LETTERS) else str(i)
        lines.append(f"{letter}) {opt.strip()}")
    lines.append("")
    lines.append(f"ቅኑዕ መልሲ: {answer}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print stats only, do not write output")
    args = parser.parse_args()

    counts = {
        "total_in":          0,
        "dropped_q_score":   0,
        "dropped_opt_score": 0,
        "dropped_dedup":     0,
        "total_out":         0,
    }
    by_category: dict[str, int] = {}

    seen_ids: set[int] = set()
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
                print(f"  [WARN] JSON error on line {counts['total_in']}: {e}", file=sys.stderr)
                continue

            # Quality: question roundtrip score
            rt = rec.get("roundtrip_scores", {})
            q_score = rt.get("question_score", 1.0)
            if q_score < MIN_QUESTION_SCORE:
                counts["dropped_q_score"] += 1
                continue

            # Quality: all option scores
            opt_scores = rt.get("option_scores", [])
            if opt_scores and min(opt_scores) < MIN_OPTION_SCORE:
                counts["dropped_opt_score"] += 1
                continue

            # Deduplication by question_id
            qid = rec.get("question_id")
            if qid in seen_ids:
                counts["dropped_dedup"] += 1
                continue
            seen_ids.add(qid)

            text = format_text(rec)
            category = rec.get("category", "unknown")
            by_category[category] = by_category.get(category, 0) + 1

            out_rec = {
                "text":                     text,
                "source":                   rec.get("source", "synthetic:nllb_mmlu_pro_translated"),
                "category":                 category,
                "question_id":              qid,
                "answer":                   rec.get("answer"),
                "answer_index":             rec.get("answer_index"),
                "roundtrip_question_score": round(q_score, 4),
                "english_original_question": rec.get("english_original_question", ""),
            }
            counts["total_out"] += 1
            out_records.append(json.dumps(out_rec, ensure_ascii=False))

    print(f"\n=== MMLU-Pro preparation summary ===")
    print(f"  Input records:               {counts['total_in']:>6,}")
    print(f"  Dropped (question score < {MIN_QUESTION_SCORE}): {counts['dropped_q_score']:>4,}")
    print(f"  Dropped (option score < {MIN_OPTION_SCORE}):   {counts['dropped_opt_score']:>4,}")
    print(f"  Dropped (duplicate ID):      {counts['dropped_dedup']:>6,}")
    print(f"  ---")
    print(f"  Total output:                {counts['total_out']:>6,}")
    print(f"\n  By category:")
    for cat, n in sorted(by_category.items(), key=lambda x: -x[1]):
        print(f"    {cat:<20} {n:>5,}")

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
