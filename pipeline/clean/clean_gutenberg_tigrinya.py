"""
clean_gutenberg_tigrinya.py — Clean translated Gutenberg Tigrinya files.

Input:  F:\\...\\output\\gutenberg_tigrinya\\{subject}\\*.txt
Output: F:\\...\\output\\gutenberg_tigrinya_cleaned\\{subject}\\*.txt
        F:\\...\\output\\gutenberg_tigrinya_cleaned\\gutenberg_tigrinya.jsonl
        F:\\...\\output\\gutenberg_tigrinya_cleaned\\clean_report.txt

Paragraph-level filters:
  1. Too short        : < MIN_PARA_ETH_CHARS Ethiopic characters
  2. Latin-heavy      : Latin / all-alpha > LATIN_RATIO_MAX  (failed translation)
  3. Repetition loop  : 5-gram repeated > 30 % of grams

File-level filter:
  - Skip files with < MIN_FILE_ETH_CHARS Ethiopic chars after cleaning.

JSONL format:
  {"text": "...", "source": "gutenberg", "subject": "biography", "id": "10030_..."}

Originals are NEVER modified.
"""

import re
import json
import argparse
import sys
import statistics
from pathlib import Path
from collections import Counter

# ── Paths ─────────────────────────────────────────────────────────────────────
IN_BASE  = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\output\gutenberg_tigrinya")
OUT_BASE = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\output\gutenberg_tigrinya_cleaned")

# ── Thresholds ────────────────────────────────────────────────────────────────
MIN_PARA_ETH_CHARS = 30    # min Ethiopic chars a paragraph must have
LATIN_RATIO_MAX    = 0.40  # drop if Latin/alpha ratio exceeds this
MIN_FILE_ETH_CHARS = 500   # skip whole file if too little Ethiopic remains

# ── Regex ─────────────────────────────────────────────────────────────────────
ETH_RE   = re.compile(r'[\u1200-\u137f\u1380-\u139f\u2d80-\u2ddf]')
LAT_RE   = re.compile(r'[A-Za-z]')
ALPHA_RE = re.compile(r'[A-Za-z\u1200-\u137f\u1380-\u139f]')


def eth_chars(text: str) -> int:
    return len(ETH_RE.findall(text))


def latin_ratio(text: str) -> float:
    alpha = len(ALPHA_RE.findall(text))
    return len(LAT_RE.findall(text)) / alpha if alpha else 0.0


def is_rep_loop(text: str) -> bool:
    words = text.split()
    if len(words) < 10:
        return False
    grams = [" ".join(words[i:i+5]) for i in range(len(words) - 4)]
    counts = Counter(grams)
    repeated = sum(v - 1 for v in counts.values() if v > 1)
    return repeated / len(grams) > 0.30


def clean_file(text: str) -> tuple[str | None, dict]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    stats: dict = Counter()
    stats["total_paras"] = len(paras)
    kept = []

    for para in paras:
        ec = eth_chars(para)
        if ec < MIN_PARA_ETH_CHARS:
            stats["drop_short"] += 1
        elif latin_ratio(para) > LATIN_RATIO_MAX:
            stats["drop_latin"] += 1
        elif is_rep_loop(para):
            stats["drop_rep"] += 1
        else:
            kept.append(para)

    if not kept:
        return None, stats

    result = "\n\n".join(kept)
    if eth_chars(result) < MIN_FILE_ETH_CHARS:
        return None, stats

    stats["kept_paras"] = len(kept)
    return result, stats


def main():
    parser = argparse.ArgumentParser(description="Clean Gutenberg Tigrinya translation output")
    parser.add_argument("--input-dir",  type=Path, default=IN_BASE)
    parser.add_argument("--output-dir", type=Path, default=OUT_BASE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip files already present in output dir; append new records to JSONL")
    args = parser.parse_args()

    in_dir, out_dir = args.input_dir, args.output_dir

    if not in_dir.exists():
        print(f"[ERROR] {in_dir} not found", file=sys.stderr); sys.exit(1)

    txt_files = sorted(in_dir.rglob("*.txt"))
    print(f"Found {len(txt_files):,} files in {in_dir}")

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    total = kept_files = skipped = 0
    agg: Counter = Counter()
    skip_log: list[str] = []
    file_sizes_out: list[int] = []

    jsonl_handle = None
    if not args.dry_run:
        mode = "a" if args.skip_existing else "w"
        jsonl_handle = open(out_dir / "gutenberg_tigrinya.jsonl", mode, encoding="utf-8")

    already_done = 0

    for src in txt_files:
        total += 1
        try:
            rel = src.relative_to(in_dir)
            subject = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        except ValueError:
            rel = Path(src.name); subject = "unknown"

        out_path = out_dir / rel

        # Skip files already cleaned in a previous run
        if args.skip_existing and not args.dry_run and out_path.exists():
            already_done += 1
            continue

        try:
            raw = src.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"[WARN] {src.name}: {e}"); continue

        if not raw.strip():
            skipped += 1; continue

        cleaned, stats = clean_file(raw)
        agg.update(stats)

        if cleaned is None:
            skipped += 1
            skip_log.append(f"SKIP\t{subject}/{src.name}")
            continue

        kept_files += 1
        file_sizes_out.append(len(cleaned.encode("utf-8")))

        if not args.dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(cleaned, encoding="utf-8")

            record = {"text": cleaned, "source": "gutenberg",
                      "subject": subject, "id": src.stem}
            jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if jsonl_handle:
        jsonl_handle.close()

    # ── Report ─────────────────────────────────────────────────────────────
    total_in_paras  = agg["total_paras"]
    total_out_paras = agg["kept_paras"]
    med_kb = int(statistics.median(file_sizes_out)) // 1024 if file_sizes_out else 0

    lines = [
        "=" * 60,
        " gutenberg_tigrinya cleaning report",
        "=" * 60,
        f"Input files         : {total:,}",
        f"Already done        : {already_done:,}  (skipped — output exists)",
        f"Skipped (bad/empty) : {skipped:,}",
        f"Newly kept          : {kept_files:,}  ({kept_files/max(total-already_done,1)*100:.1f}% of new files)",
        f"Total paragraphs in : {total_in_paras:,}",
        f"Total paragraphs out: {total_out_paras:,}  ({total_out_paras/max(total_in_paras,1)*100:.1f}%)",
        f"  Dropped (short)   : {agg['drop_short']:,}",
        f"  Dropped (latin)   : {agg['drop_latin']:,}",
        f"  Dropped (rep loop): {agg['drop_rep']:,}",
        f"Median output file  : {med_kb} KB",
        "",
        "Skipped files:",
    ] + skip_log

    report = "\n".join(lines)
    print(report)

    if not args.dry_run:
        (out_dir / "clean_report.txt").write_text(report, encoding="utf-8")
        print(f"\nJSONL  -> {out_dir / 'gutenberg_tigrinya.jsonl'}")
        print(f"Report -> {out_dir / 'clean_report.txt'}")


if __name__ == "__main__":
    main()
