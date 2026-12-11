"""
clean_news_tigrinya.py — Clean translated news_tigrinya files and emit JSONL.

Reads:  F:\...\output\news_tigrinya\{AP_News,AlJazeera}\*.txt
Writes: F:\...\output\news_tigrinya_cleaned\{AP_News,AlJazeera}\*.txt   (one per article)
        F:\...\output\news_tigrinya_cleaned\news_tigrinya.jsonl          (training corpus)
        F:\...\output\news_tigrinya_cleaned\clean_report.txt             (QC summary)

Paragraph-level filters applied (in order):
  1. Drop paragraphs shorter than MIN_ETH_CHARS Ethiopic characters.
  2. Drop paragraphs where Latin chars > LATIN_RATIO_MAX of all alpha chars.
  3. Drop paragraphs that match English template headers (BOTTOM LINE, etc.).
  4. Drop paragraphs that are repetition loops (5-gram repeated >30%).

File-level filters:
  - Skip empty files (no content after cleaning).
  - Skip files where total Ethiopic chars < MIN_FILE_ETH_CHARS after cleaning.

JSONL format:
  {"text": "...", "source": "AP_News", "id": "010b9487f9efb3c1"}

Originals are NEVER modified or deleted.
"""

import re
import json
import argparse
import sys
from pathlib import Path
from collections import Counter

# ── Constants ─────────────────────────────────────────────────────────────────

MIN_ETH_CHARS   = 20      # min Ethiopic chars a paragraph must have
LATIN_RATIO_MAX = 0.40    # drop para if Latin/alpha > this
MIN_FILE_ETH_CHARS = 80   # drop whole file if <N Ethiopic chars remain after cleaning

ETH_RE  = re.compile(r'[\u1200-\u137f\u1380-\u139f\u2d80-\u2ddf]')
LAT_RE  = re.compile(r'[A-Za-z]')
ALPHA_RE = re.compile(r'[A-Za-z\u1200-\u137f\u1380-\u139f]')

# AP sports-wire English template headers — matches at start-of-line (block format)
ENG_HEADER_RE = re.compile(
    r'^\s*(?:'
    r'BOTTOM LINE'
    r'|TOP PERFORMERS?'
    r'|LAST \d+ GAMES?'
    r'|INJURIES'
    r'|KEY MATCHUPS?'
    r'|SERIES RECORDS?'
    r'|NOTABLE'
    r'|UPCOMING GAMES?'
    r'|NEXT UP'
    r'|POLL IMPLICATIONS?'
    r')\b',
    re.MULTILINE,
)

# Same labels when embedded inline (not at start of line): strip "LABEL: " from text
ENG_LABEL_INLINE_RE = re.compile(
    r'\b(?:'
    r'BOTTOM LINE'
    r'|TOP PERFORMERS?'
    r'|LAST \d+ GAMES?'
    r'|INJURIES'
    r'|KEY MATCHUPS?'
    r'|SERIES RECORDS?'
    r'|NOTABLE'
    r'|UPCOMING GAMES?'
    r'|NEXT UP'
    r'|POLL IMPLICATIONS?'
    r'):\s*',
)

# Any line that is ONLY Latin + digits + punctuation + spaces (no Ethiopic)
PURE_LATIN_LINE_RE = re.compile(r'^[A-Za-z0-9 ,.\-:;/()%\'\"!?@#$&*+=<>]+$')


def eth_chars(text: str) -> int:
    return len(ETH_RE.findall(text))


def latin_ratio(text: str) -> float:
    alpha = len(ALPHA_RE.findall(text))
    if alpha == 0:
        return 0.0
    return len(LAT_RE.findall(text)) / alpha


def is_rep_loop(text: str) -> bool:
    words = text.split()
    if len(words) < 10:
        return False
    grams = [" ".join(words[i:i+5]) for i in range(len(words) - 4)]
    counts = Counter(grams)
    repeated = sum(v - 1 for v in counts.values() if v > 1)
    return repeated / len(grams) > 0.30


def clean_paragraph(para: str) -> tuple[str | None, str]:
    """
    Returns (cleaned_text, drop_reason) where drop_reason is '' if kept.
    cleaned_text is None if the paragraph should be dropped.
    """
    text = para.strip()
    if not text:
        return None, "empty"

    # Filter 1: too few Ethiopic chars
    if eth_chars(text) < MIN_ETH_CHARS:
        return None, f"too_short_eth({eth_chars(text)})"

    # Filter 2: Latin-heavy (sports stats / untranslated lines)
    lr = latin_ratio(text)
    if lr > LATIN_RATIO_MAX:
        return None, f"latin_heavy({lr:.2f})"

    # Filter 3: English template header line present
    if ENG_HEADER_RE.search(text):
        # Try to salvage: keep only lines that have Ethiopic content
        kept_lines = []
        for line in text.splitlines():
            if ETH_RE.search(line) and not PURE_LATIN_LINE_RE.match(line):
                kept_lines.append(line)
        if not kept_lines:
            return None, "eng_header"
        salvaged = "\n".join(kept_lines)
        if eth_chars(salvaged) < MIN_ETH_CHARS:
            return None, "eng_header_nothing_left"
        return salvaged, ""

    # Filter 4: repetition loop
    if is_rep_loop(text):
        return None, "rep_loop"

    # Strip inline AP sports-wire labels (e.g. "BOTTOM LINE: " embedded mid-paragraph)
    if ENG_LABEL_INLINE_RE.search(text):
        text = ENG_LABEL_INLINE_RE.sub("", text).strip()
        if eth_chars(text) < MIN_ETH_CHARS:
            return None, "eng_label_nothing_left"

    return text, ""


def clean_file(text: str) -> tuple[str | None, dict]:
    """
    Returns (cleaned_text, stats_dict).
    cleaned_text is None if the whole file should be skipped.
    """
    paras = text.split("\n\n")
    kept = []
    stats = {"total_paras": len(paras), "dropped": Counter()}

    for para in paras:
        cleaned, reason = clean_paragraph(para)
        if cleaned is not None:
            kept.append(cleaned)
        else:
            stats["dropped"][reason] += 1

    if not kept:
        return None, stats

    result = "\n\n".join(kept)
    if eth_chars(result) < MIN_FILE_ETH_CHARS:
        return None, stats

    stats["kept_paras"] = len(kept)
    return result, stats


def main():
    parser = argparse.ArgumentParser(description="Clean news_tigrinya and emit JSONL")
    parser.add_argument("--input-dir",  type=Path,
        default=Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\output\news_tigrinya"))
    parser.add_argument("--output-dir", type=Path,
        default=Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\output\news_tigrinya_cleaned"))
    parser.add_argument("--dry-run", action="store_true",
        help="Print stats only, write nothing")
    args = parser.parse_args()

    in_dir  = args.input_dir
    out_dir = args.output_dir

    if not in_dir.exists():
        print(f"[ERROR] input dir not found: {in_dir}", file=sys.stderr)
        sys.exit(1)

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(in_dir.rglob("*.txt"))
    print(f"Found {len(txt_files):,} .txt files in {in_dir}")

    total = kept_files = skipped_empty = skipped_short = 0
    all_drops: Counter = Counter()
    jsonl_path = out_dir / "news_tigrinya.jsonl"
    report_path = out_dir / "clean_report.txt"
    report_lines = []

    jsonl_handle = None
    if not args.dry_run:
        jsonl_handle = open(jsonl_path, "w", encoding="utf-8")

    for src in txt_files:
        total += 1
        try:
            raw = src.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"[WARN] cannot read {src}: {e}")
            continue

        if not raw.strip():
            skipped_empty += 1
            continue

        cleaned, stats = clean_file(raw)
        all_drops.update(stats["dropped"])

        # Determine source tag from subfolder
        try:
            rel = src.relative_to(in_dir)
            source = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        except ValueError:
            source = "unknown"

        file_id = src.stem

        if cleaned is None:
            skipped_short += 1
            report_lines.append(f"SKIP\t{source}/{src.name}\t{stats['dropped']}")
            continue

        kept_files += 1

        if not args.dry_run:
            # Write cleaned .txt (preserve subfolder structure)
            try:
                rel = src.relative_to(in_dir)
            except ValueError:
                rel = Path(src.name)
            out_txt = out_dir / rel
            out_txt.parent.mkdir(parents=True, exist_ok=True)
            out_txt.write_text(cleaned, encoding="utf-8")

            # Append to JSONL
            record = {"text": cleaned, "source": source, "id": file_id}
            jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if jsonl_handle:
        jsonl_handle.close()

    # ── Report ─────────────────────────────────────────────────────────────
    lines = [
        "=" * 60,
        " news_tigrinya cleaning report",
        "=" * 60,
        f"Input files           : {total:,}",
        f"Skipped (empty)       : {skipped_empty:,}",
        f"Skipped (too short)   : {skipped_short:,}",
        f"Kept files            : {kept_files:,}  ({kept_files/total*100:.1f}%)",
        "",
        "Dropped paragraph reasons:",
    ]
    for reason, cnt in sorted(all_drops.items(), key=lambda x: -x[1]):
        lines.append(f"  {reason:<35} {cnt:>6}")
    lines += ["", "Per-file skip log:"] + report_lines
    report_text = "\n".join(lines)

    print(report_text)
    if not args.dry_run:
        report_path.write_text(report_text, encoding="utf-8")
        print(f"\nJSONL  -> {jsonl_path}")
        print(f"Report -> {report_path}")


if __name__ == "__main__":
    main()
