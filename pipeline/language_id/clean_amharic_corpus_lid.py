"""
Script 37: Clean amharic_corpus.jsonl with Real Language Identification
============================================================================
Cleans the source file directly (rather than filtering only during `translate_multi_source_pretraining`'s collection), so every future use of this dataset benefits, not just
one script.

Uses facebook/fasttext-language-identification (the "lid218e" model,
released as part of the NLLB project, covering 217 languages) instead of
hand-typed marker word lists. This was chosen specifically because:
  - It's a proper pretrained statistical model, not a guessed word list
  - It shares the same language coverage as NLLB itself, since it was
    built as part of that project -- a natural fit for a pipeline that
    already depends on NLLB for translation
  - Requires ZERO hand-typed Ethiopic text in this script, avoiding the
    repeated transcription errors found when marker words were typed
    directly in `translate_multi_source_pretraining`

Combines with the same repetition-loop, garbage-density, and
deduplication checks already proven in `translate_multi_source_pretraining`.

Output:
  data/cleaned/amharic_corpus_lid_cleaned.jsonl   (clean records)
  data/cleaned/amharic_corpus_quarantine.jsonl    (rejected, with reason)
  data/cleaned/amharic_corpus_clean_report.json   (summary stats)

Usage:
    python scripts\\clean_amharic_corpus_lid.py --dry-run
    python scripts\\clean_amharic_corpus_lid.py
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
INPUT_FILE = ROOT / "data" / "raw" / "huggingface" / "amharic_corpus.jsonl"
OUTPUT_DIR = ROOT / "data" / "cleaned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_OUTPUT = OUTPUT_DIR / "amharic_corpus_lid_cleaned.jsonl"
QUARANTINE_OUTPUT = OUTPUT_DIR / "amharic_corpus_quarantine.jsonl"
REPORT_OUTPUT = OUTPUT_DIR / "amharic_corpus_clean_report.json"

MIN_CHARS = 100
MIN_LID_CONFIDENCE = 0.65  # below this, the model itself is unsure --
                             # quarantine for review rather than guess


def load_lid_model():
    """Downloads (first run only, ~1.2 GB) and loads the NLLB-derived
    language identification model."""
    from huggingface_hub import hf_hub_download
    import fasttext

    print("Loading language identification model (facebook/fasttext-language-identification)...")
    print("First run downloads ~1.2 GB, cached afterward.")
    model_path = hf_hub_download(
        repo_id="facebook/fasttext-language-identification",
        filename="model.bin",
    )
    model = fasttext.load_model(model_path)
    print("Model loaded.")
    return model


def predict_language(model, text):
    """Returns (language_code, confidence). Language codes are FLORES-200
    style, e.g. 'amh_Ethi', 'tir_Ethi' -- the same codes used elsewhere
    in this project's NLLB translation scripts."""
    clean_text = text.replace("\n", " ").strip()
    if not clean_text:
        return "unknown", 0.0
    labels, scores = model.predict(clean_text, k=1)
    lang_code = labels[0].replace("__label__", "")
    confidence = float(scores[0])
    return lang_code, confidence


def is_repetitive(text):
    words = text.split()
    if len(words) < 10:
        return False
    five_grams = [" ".join(words[i:i+5]) for i in range(len(words) - 5)]
    if not five_grams:
        return False
    counts = Counter(five_grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return (repeated / len(five_grams)) > 0.25


def is_low_ethiopic_density(text):
    ethiopic = len(re.findall(r'[\u1200-\u137F]', text))
    total_non_space = len(text.replace(' ', '').replace('\n', ''))
    if total_non_space == 0:
        return True
    return (ethiopic / total_non_space) < 0.55


def unicode_normalize(text):
    import unicodedata
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]', '', text)
    text = re.sub(r'([\u1200-\u137F])\1{4,}', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    parser = argparse.ArgumentParser(description="Clean amharic_corpus.jsonl using real language ID")
    parser.add_argument("--dry-run", action="store_true", help="Process first 200 records only, print stats, write nothing")
    args = parser.parse_args()

    if not INPUT_FILE.exists():
        print(f"ERROR: {INPUT_FILE} not found.")
        return

    model = load_lid_model()

    print(f"\nReading {INPUT_FILE}...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"Total records: {len(lines):,}")

    if args.dry_run:
        lines = lines[:200]
        print(f"DRY RUN: processing first {len(lines)} records only\n")

    seen_hashes = set()
    rejection_counts = Counter()
    lang_distribution = Counter()
    clean_records = []
    quarantine_records = []

    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            rejection_counts["invalid_json"] += 1
            continue

        text = record.get("text") or record.get("content") or ""
        text = unicode_normalize(text)

        if len(text) < MIN_CHARS:
            rejection_counts["too_short"] += 1
            quarantine_records.append({"text": text, "reason": "too_short"})
            continue

        lang_code, confidence = predict_language(model, text)
        lang_distribution[lang_code] += 1

        if lang_code != "amh_Ethi" and confidence >= MIN_LID_CONFIDENCE:
            reason = f"wrong_language:{lang_code}"
            rejection_counts[reason] += 1
            quarantine_records.append({"text": text, "reason": reason, "confidence": confidence})
            continue

        if lang_code != "amh_Ethi" and confidence < MIN_LID_CONFIDENCE:
            rejection_counts["uncertain_language"] += 1
            quarantine_records.append({"text": text, "reason": "uncertain_language",
                                       "predicted": lang_code, "confidence": confidence})
            continue

        if is_repetitive(text):
            rejection_counts["repetitive"] += 1
            quarantine_records.append({"text": text, "reason": "repetitive"})
            continue

        if is_low_ethiopic_density(text):
            rejection_counts["low_ethiopic_density"] += 1
            quarantine_records.append({"text": text, "reason": "low_ethiopic_density"})
            continue

        text_hash = hash(text)
        if text_hash in seen_hashes:
            rejection_counts["exact_duplicate"] += 1
            quarantine_records.append({"text": text, "reason": "exact_duplicate"})
            continue
        seen_hashes.add(text_hash)

        clean_records.append({"text": text})

        if (i + 1) % 5000 == 0:
            print(f"  Processed {i+1:,}/{len(lines):,} | "
                  f"clean: {len(clean_records):,} | rejected: {sum(rejection_counts.values()):,}")

    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"  Total records processed: {len(lines):,}")
    print(f"  Clean (kept): {len(clean_records):,}")
    print(f"  Rejected (quarantined): {sum(rejection_counts.values()):,}")
    print(f"\n  Rejection breakdown:")
    for reason, count in rejection_counts.most_common():
        print(f"    {reason}: {count:,}")
    print(f"\n  Language distribution seen (top 10):")
    for lang, count in lang_distribution.most_common(10):
        print(f"    {lang}: {count:,}")

    if args.dry_run:
        print("\nDRY RUN -- nothing written. Re-run without --dry-run to process the full file.")
        return

    with open(CLEAN_OUTPUT, "w", encoding="utf-8") as f:
        for r in clean_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(QUARANTINE_OUTPUT, "w", encoding="utf-8") as f:
        for r in quarantine_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        json.dump({
            "total_processed": len(lines),
            "clean_count": len(clean_records),
            "rejected_count": sum(rejection_counts.values()),
            "rejection_breakdown": dict(rejection_counts),
            "language_distribution": dict(lang_distribution),
        }, f, ensure_ascii=False, indent=2)

    print(f"\nClean output: {CLEAN_OUTPUT}")
    print(f"Quarantine (for review, nothing deleted): {QUARANTINE_OUTPUT}")
    print(f"Report: {REPORT_OUTPUT}")


if __name__ == "__main__":
    main()
