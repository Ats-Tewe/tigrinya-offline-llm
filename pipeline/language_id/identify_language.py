"""
Script 19: Per-folder language identification.

Run after clean_text.py for each folder.

Identifies each .txt file as one of:
  amh  — Amharic
  tir  — Tigrinya
  gez  — Ge'ez (classical liturgical)
  mix  — Mixed (no single language ≥ 70%)

Method:
  Sample up to SAMPLE_LINES clean Ethiopic lines from each file,
  run GeezSwitch detect_langs() on each, and aggregate confidence
  scores to determine the dominant language.

Output:
  - Console report (one line per file)
  - data/processed/lang_index/<folder>.json  (machine-readable index)

Usage:
  python scripts/identify_language.py --folder geezorg_ebooks
  python scripts/identify_language.py --folder geezorg_ebooks --dry-run
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

try:
    import geezswitch
except ImportError:
    print("ERROR: geezswitch not installed. Run: pip install geezswitch")
    sys.exit(1)

ROOT      = Path(__file__).parent.parent
OUT_DIR   = ROOT / "data" / "processed" / "extracted_text"
LANG_DIR  = ROOT / "data" / "processed" / "lang_index"

ETH_WORD_RE = re.compile(r"[ሀ-፿]{3,}")
JUNK_RE     = re.compile(r"[=<>%$#&|{}\[\]@~^*+/\\0-9]")
ETH_RE      = re.compile(r"[ሀ-፿]")

SAMPLE_LINES    = 60     # max lines to sample per file
MIN_SAMPLE_LINES = 5     # below this → not enough data → label "unk"
DOMINANT_THRESH  = 0.70  # one language must reach 70% share to not be "mix"

LANG_LABELS = {
    "amh": "Amharic",
    "tir": "Tigrinya",
    "gez": "Ge'ez",
    "mix": "Mixed",
    "unk": "Unknown",
}


def is_clean_line(line: str) -> bool:
    """Same criterion as clean_text.py — only sample high-quality lines."""
    stripped = line.strip()
    if not stripped:
        return False
    eth_words = len(ETH_WORD_RE.findall(stripped))
    if eth_words < 2:
        return False
    total = len([c for c in stripped if not c.isspace()])
    if total == 0:
        return False
    junk      = len(JUNK_RE.findall(stripped))
    eth_chars = len(ETH_RE.findall(stripped))
    return (junk / total < 0.12) and (eth_chars / total >= 0.55)


def sample_lines(text: str, n: int) -> list[str]:
    """Return up to n clean lines spread evenly across the file."""
    all_lines  = text.split("\n")
    clean      = [ln for ln in all_lines if is_clean_line(ln)]
    if len(clean) <= n:
        return clean
    # evenly spaced sample
    step = len(clean) / n
    return [clean[int(i * step)] for i in range(n)]


def detect_language(lines: list[str]) -> tuple[str, dict]:
    """
    Returns (lang_code, scores_dict).
    lang_code is one of amh/tir/gez/mix/unk.
    scores_dict maps each detected language to its aggregated share.
    """
    if len(lines) < MIN_SAMPLE_LINES:
        return "unk", {}

    totals: dict[str, float] = defaultdict(float)
    n_detected = 0

    for line in lines:
        try:
            probs = geezswitch.detect_langs(line.strip())
            for prob in probs:
                lang  = str(prob).split(":")[0]
                score = float(str(prob).split(":")[1])
                totals[lang] += score
            n_detected += 1
        except Exception:
            continue

    if n_detected == 0:
        return "unk", {}

    # normalise to percentages
    total_weight = sum(totals.values())
    scores = {lang: round(v / total_weight, 4) for lang, v in totals.items()}
    scores = dict(sorted(scores.items(), key=lambda x: -x[1]))

    top_lang, top_score = next(iter(scores.items()))
    lang_code = top_lang if top_score >= DOMINANT_THRESH else "mix"
    return lang_code, scores


def process_folder(folder_path: Path, dry_run: bool) -> list[dict]:
    txt_files = sorted(folder_path.rglob("*.txt"))
    if not txt_files:
        print("  No .txt files found.")
        return []

    results = []
    for path in txt_files:
        text   = path.read_text(encoding="utf-8")
        lines  = sample_lines(text, SAMPLE_LINES)
        lang, scores = detect_language(lines)

        label  = LANG_LABELS.get(lang, lang)
        rel    = path.relative_to(folder_path)
        top_score_str = f"{scores.get(lang, 0):.0%}" if lang not in ("mix", "unk") else ""

        icon = {"amh": "🇪🇹", "tir": "🇪🇷", "gez": "⛪", "mix": "🔀", "unk": "❓"}.get(lang, "")
        score_display = f"  ({top_score_str})" if top_score_str else ""
        print(f"  {icon}  {str(rel):<55}  {label}{score_display}")

        results.append({
            "file":   str(rel),
            "lang":   lang,
            "scores": scores,
            "lines_sampled": len(lines),
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Identify language of each extracted .txt file"
    )
    parser.add_argument("--folder", required=True,
                        help="Subfolder name under data/processed/extracted_text/")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print results without saving the index JSON")
    cfg = parser.parse_args()

    folder_path = OUT_DIR / cfg.folder
    if not folder_path.exists():
        print(f"ERROR: Not found: {folder_path}")
        sys.exit(1)

    prefix = "[DRY RUN] " if cfg.dry_run else ""
    print(f"{prefix}Language identification for {cfg.folder}/\n")

    results = process_folder(folder_path, cfg.dry_run)

    # Summary
    lang_counts: dict[str, int] = defaultdict(int)
    for r in results:
        lang_counts[r["lang"]] += 1

    print(f"\n{prefix}Summary:")
    for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
        print(f"  {LANG_LABELS.get(lang, lang):<12} {count}")

    # Save index
    if not cfg.dry_run and results:
        LANG_DIR.mkdir(parents=True, exist_ok=True)
        out_file = LANG_DIR / f"{cfg.folder}.json"
        payload = {
            "folder":  cfg.folder,
            "files":   results,
            "summary": dict(lang_counts),
        }
        out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nIndex saved → {out_file}")


if __name__ == "__main__":
    main()
