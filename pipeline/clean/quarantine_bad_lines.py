"""
Quarantine Corrupted Lines in amharic_corpus.jsonl
====================================================
Ground truth (verified locally, 2026-07-07):
  - tigrinya_squad.jsonl : 0 corrupted lines — NO ACTION NEEDED, do not touch this file.
  - amharic_corpus.jsonl : 436 replacement characters (U+FFFD) and 39 literal
    "\\u" escapes found across 707,649 lines — a tiny fraction of the file.

Rather than re-downloading 707K records, this script scans the file once,
separates the small number of genuinely corrupted lines into a quarantine
file for your records, and writes a clean version with those lines removed.

Run:
    python scripts/quarantine_bad_lines.py
"""

import os

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_FILE = os.path.join(BASE, "data", "raw", "huggingface", "amharic_corpus.jsonl")
CLEAN_OUTPUT = os.path.join(BASE, "data", "raw", "huggingface", "amharic_corpus.jsonl")
QUARANTINE_OUTPUT = os.path.join(BASE, "data", "raw", "huggingface", "amharic_corpus_quarantined_lines.jsonl")
TEMP_OUTPUT = os.path.join(BASE, "data", "raw", "huggingface", "amharic_corpus_TEMP_clean.jsonl")


def main():
    total_lines = 0
    bad_lines = 0
    good_lines = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
         open(TEMP_OUTPUT, "w", encoding="utf-8") as clean_out, \
         open(QUARANTINE_OUTPUT, "w", encoding="utf-8") as bad_out:

        for line in infile:
            total_lines += 1
            has_replacement = "\ufffd" in line
            has_escape = "\\u" in line

            if has_replacement or has_escape:
                bad_lines += 1
                bad_out.write(line)
            else:
                good_lines += 1
                clean_out.write(line)

            if total_lines % 100000 == 0:
                print(f"  Processed {total_lines:,} lines so far "
                      f"({bad_lines} bad found)...")

    print(f"\nScan complete:")
    print(f"  Total lines:      {total_lines:,}")
    print(f"  Clean lines kept: {good_lines:,}")
    print(f"  Bad lines removed: {bad_lines}")
    print(f"  Percentage affected: {100 * bad_lines / total_lines:.4f}%")

    # Replace the original file with the clean version
    os.replace(TEMP_OUTPUT, CLEAN_OUTPUT)
    print(f"\nClean file saved to: {CLEAN_OUTPUT}")
    print(f"Quarantined (bad) lines saved to: {QUARANTINE_OUTPUT}")
    print(f"(Nothing was deleted — the {bad_lines} bad lines are preserved "
          f"in the quarantine file for your review if needed.)")


if __name__ == "__main__":
    main()
