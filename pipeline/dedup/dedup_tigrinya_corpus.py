#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tigrinya Corpus Deduplication & Quality Control

Runs 6 passes over every .txt file under TIGRINYA_DIR (all subfolders):

  Pass 1 — Empty / trivially short files     (< MIN_LINES non-blank lines)
  Pass 2 — Filename duplicates               (name(1).txt / name(2).txt → keep larger)
  Pass 3 — Exact content duplicates          (MD5 of raw bytes → keep first)
  Pass 4 — Normalised content duplicates     (MD5 of whitespace-collapsed text → keep first)
  Pass 5 — Near-duplicate detection          (word-set containment coefficient ≥ NEAR_DUP_THRESHOLD)
              → logged and flagged; auto-deleted only if containment is very high (≥ 0.97)
  Pass 6 — Language quality check            (Ethiopic-character ratio < ETH_RATIO_MIN)
              → logged; auto-deleted only if ratio is very low (< ETH_RATIO_DELETE)

After all passes a full report is written to:
  logs/tigrinya_dedup_report.txt   (human-readable)
  logs/tigrinya_dedup_report.json  (machine-readable)

Usage:
  python scripts/dedup_tigrinya_corpus.py           # live run
  python scripts/dedup_tigrinya_corpus.py --dry-run # preview only
"""

import sys
import io
import os
import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(r"F:\Amharic - Tigrigna Project")
TIGRINYA_DIR   = BASE_DIR / "data" / "cleaned" / "ocr" / "tigrinya"
LOGS_DIR       = BASE_DIR / "logs"

MIN_LINES          = 5      # files with fewer non-blank lines → removed (Pass 1)
NEAR_DUP_THRESHOLD = 0.85   # word-set containment coefficient: flag as near-dup
NEAR_DUP_DELETE    = 0.97   # containment at or above this → auto-delete the smaller
ETH_RATIO_MIN      = 0.30   # Ethiopic-char ratio below this → quality warning
ETH_RATIO_DELETE   = 0.10   # ratio below this → auto-delete (nearly no Tigrinya content)
# ─────────────────────────────────────────────────────────────────────────────


# ── Ethiopic helpers ──────────────────────────────────────────────────────────

def is_ethiopic(c: str) -> bool:
    cp = ord(c)
    return (0x1200 <= cp <= 0x137F or
            0x1380 <= cp <= 0x139F or
            0x2D80 <= cp <= 0x2DDF or
            0xAB00 <= cp <= 0xAB2F)

def ethiopic_ratio(text: str) -> float:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if is_ethiopic(c)) / len(non_ws)

def ethiopic_words(text: str) -> set:
    """Return set of unique whitespace-separated tokens that contain any Ethiopic char."""
    return {w for w in text.split() if any(is_ethiopic(c) for c in w)}


# ── File helpers ──────────────────────────────────────────────────────────────

def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def normalised_md5(text: str) -> str:
    """MD5 of text with all whitespace collapsed — catches same content with different spacing."""
    normalised = " ".join(text.split()).encode("utf-8")
    return hashlib.md5(normalised).hexdigest()

def canonical_stem(name: str) -> str:
    """Strip Windows (1), (2) … suffixes:  'book (2)' → 'book'."""
    return re.sub(r'\s*\(\d+\)\s*$', '', name).strip()

def non_blank_lines(text: str) -> int:
    return sum(1 for ln in text.splitlines() if ln.strip())

def containment(words_a: set, words_b: set) -> float:
    """
    Containment coefficient: how much of the SMALLER set is covered by the larger.
    = |A ∩ B| / min(|A|, |B|)
    Returns 0.0 if either set is empty.
    """
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / min(len(words_a), len(words_b))


# ── Per-folder passes ─────────────────────────────────────────────────────────

def pass1_empty(files: list[Path], dry_run: bool, log: list) -> tuple[list[Path], int]:
    """Remove files that are too short to be useful training data."""
    kept, removed = [], 0
    for f in files:
        text  = read_text(f)
        lines = non_blank_lines(text)
        if lines < MIN_LINES:
            log.append({"pass": 1, "action": "DELETE", "file": f.name,
                        "reason": f"only {lines} non-blank lines (min={MIN_LINES})"})
            if not dry_run:
                f.unlink()
            removed += 1
        else:
            kept.append(f)
    return kept, removed


def pass2_filename_dupes(files: list[Path], dry_run: bool, log: list) -> tuple[list[Path], int]:
    """Collapse name(1).txt / name(2).txt groups: keep the largest file."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        groups[canonical_stem(f.stem)].append(f)

    kept_set, removed = set(files), 0
    for stem, group in groups.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda p: p.stat().st_size, reverse=True)
        winner = group[0]
        canonical_path = winner.parent / (stem + ".txt")

        if winner != canonical_path and not canonical_path.exists():
            log.append({"pass": 2, "action": "RENAME",
                        "file": winner.name, "to": canonical_path.name,
                        "reason": f"renamed to {canonical_path.name} (stripped dupe suffix)"})
            if not dry_run:
                winner.rename(canonical_path)
            kept_set.discard(winner)
            kept_set.add(canonical_path)
            winner = canonical_path

        for loser in group[1:]:
            log.append({"pass": 2, "action": "DELETE", "file": loser.name,
                        "reason": f"filename duplicate of {winner.name} "
                                  f"({loser.stat().st_size} B < {winner.stat().st_size} B)"})
            if not dry_run:
                loser.unlink()
            kept_set.discard(loser)
            removed += 1

    return [f for f in kept_set if f.exists()], removed


def pass3_exact_dupes(files: list[Path], dry_run: bool, log: list) -> tuple[list[Path], int]:
    """Delete files whose raw byte content is identical to a file already seen."""
    seen: dict[str, Path] = {}
    kept, removed = [], 0
    for f in sorted(files, key=lambda p: p.name):
        h = file_md5(f)
        if h in seen:
            log.append({"pass": 3, "action": "DELETE", "file": f.name,
                        "reason": f"exact duplicate of {seen[h].name}"})
            if not dry_run:
                f.unlink()
            removed += 1
        else:
            seen[h] = f
            kept.append(f)
    return kept, removed


def pass4_normalised_dupes(files: list[Path], dry_run: bool, log: list) -> tuple[list[Path], int]:
    """Delete files whose text is identical after whitespace normalisation."""
    seen: dict[str, Path] = {}
    kept, removed = [], 0
    for f in sorted(files, key=lambda p: p.name):
        text = read_text(f)
        h    = normalised_md5(text)
        if h in seen:
            log.append({"pass": 4, "action": "DELETE", "file": f.name,
                        "reason": f"normalised duplicate of {seen[h].name} "
                                  f"(same text, different whitespace/encoding)"})
            if not dry_run:
                f.unlink()
            removed += 1
        else:
            seen[h] = f
            kept.append(f)
    return kept, removed


def pass5_near_dupes(files: list[Path], dry_run: bool, log: list) -> tuple[list[Path], int]:
    """
    Word-set containment check.
    - containment >= NEAR_DUP_DELETE  → auto-delete the smaller file
    - containment >= NEAR_DUP_THRESHOLD → flag in log (human review)
    Skips pairs where both files are tiny (< 50 Ethiopic words) to avoid false positives.
    """
    word_sets: dict[Path, set] = {}
    for f in files:
        word_sets[f] = ethiopic_words(read_text(f))

    kept_set = set(files)
    removed  = 0

    files_sorted = sorted(files, key=lambda p: p.stat().st_size, reverse=True)
    for i, fa in enumerate(files_sorted):
        if fa not in kept_set:
            continue
        wa = word_sets[fa]
        if len(wa) < 50:
            continue
        for fb in files_sorted[i + 1:]:
            if fb not in kept_set:
                continue
            wb = word_sets[fb]
            if len(wb) < 50:
                continue
            # Skip if sizes differ by more than 10× (very unlikely near-dup)
            sa, sb = fa.stat().st_size, fb.stat().st_size
            if sa > 0 and sb > 0 and max(sa, sb) / min(sa, sb) > 10:
                continue
            coeff = containment(wa, wb)
            if coeff >= NEAR_DUP_DELETE:
                # Auto-delete smaller
                loser  = fb if sb <= sa else fa
                winner = fa if loser is fb else fb
                log.append({"pass": 5, "action": "DELETE", "file": loser.name,
                            "reason": f"near-duplicate of {winner.name} "
                                      f"(containment={coeff:.2f} ≥ {NEAR_DUP_DELETE})"})
                if not dry_run:
                    loser.unlink()
                kept_set.discard(loser)
                removed += 1
            elif coeff >= NEAR_DUP_THRESHOLD:
                log.append({"pass": 5, "action": "FLAG", "file": fb.name,
                            "reason": f"near-duplicate of {fa.name} "
                                      f"(containment={coeff:.2f}) — review manually"})

    return [f for f in kept_set if f.exists()], removed


def pass6_language_quality(files: list[Path], dry_run: bool, log: list) -> tuple[list[Path], int]:
    """
    Check Ethiopic-character ratio.
    - ratio < ETH_RATIO_DELETE  → auto-delete (almost no Tigrinya content)
    - ratio < ETH_RATIO_MIN     → flag for review
    """
    kept, removed = [], 0
    for f in files:
        text  = read_text(f)
        ratio = ethiopic_ratio(text)
        if ratio < ETH_RATIO_DELETE:
            log.append({"pass": 6, "action": "DELETE", "file": f.name,
                        "reason": f"Ethiopic ratio {ratio:.2%} < {ETH_RATIO_DELETE:.0%} "
                                  f"— almost no Tigrinya content"})
            if not dry_run:
                f.unlink()
            removed += 1
        elif ratio < ETH_RATIO_MIN:
            log.append({"pass": 6, "action": "FLAG", "file": f.name,
                        "reason": f"Ethiopic ratio {ratio:.2%} < {ETH_RATIO_MIN:.0%} "
                                  f"— low Tigrinya content, review manually"})
            kept.append(f)
        else:
            kept.append(f)
    return kept, removed


# ── Inventory ─────────────────────────────────────────────────────────────────

def build_inventory(files: list[Path]) -> list[dict]:
    rows = []
    for f in files:
        text  = read_text(f)
        rows.append({
            "file":        f.name,
            "size_kb":     round(f.stat().st_size / 1024, 1),
            "lines":       non_blank_lines(text),
            "eth_ratio":   round(ethiopic_ratio(text), 3),
            "eth_words":   len(ethiopic_words(text)),
        })
    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def run(dry_run: bool):
    label = "DRY RUN — preview only, no files changed" if dry_run else "LIVE RUN"
    print("=" * 70)
    print(f"  Tigrinya Corpus Dedup & QC  [{label}]")
    print(f"  Root : {TIGRINYA_DIR}")
    print("=" * 70)

    if not TIGRINYA_DIR.exists():
        print(f"[ERROR] Directory not found: {TIGRINYA_DIR}")
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    grand = {"p1": 0, "p2": 0, "p3": 0, "p4": 0, "p5": 0, "p6": 0, "total": 0}
    all_logs   = []
    folder_reports = []

    for folder in sorted(TIGRINYA_DIR.rglob("*")):
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.txt"))
        if not files:
            continue

        rel = folder.relative_to(TIGRINYA_DIR)
        print(f"\n  [{rel}]  {len(files)} files")

        folder_log: list[dict] = []

        # Build inventory before any changes
        inventory_before = build_inventory(files)

        # Run all passes sequentially (each pass feeds the next)
        files, r1 = pass1_empty           (files, dry_run, folder_log)
        files, r2 = pass2_filename_dupes  (files, dry_run, folder_log)
        files, r3 = pass3_exact_dupes     (files, dry_run, folder_log)
        files, r4 = pass4_normalised_dupes(files, dry_run, folder_log)
        files, r5 = pass5_near_dupes      (files, dry_run, folder_log)
        files, r6 = pass6_language_quality(files, dry_run, folder_log)

        removed_total = r1 + r2 + r3 + r4 + r5 + r6
        flags = [e for e in folder_log if e["action"] == "FLAG"]

        # Print per-folder summary
        if removed_total == 0 and not flags:
            print(f"    OK — no duplicates or issues found  ({len(files)} files kept)")
        else:
            for entry in folder_log:
                icon = {"DELETE": "🗑 ", "RENAME": "✎ ", "FLAG": "⚠ "}.get(entry["action"], "  ")
                print(f"    P{entry['pass']} {icon}{entry['action']:6s}  {entry['file']}")
                print(f"         → {entry['reason']}")
            print(f"    ─ Removed: {removed_total}  Flagged: {len(flags)}  "
                  f"Remaining: {len(files)}")

        grand["p1"] += r1
        grand["p2"] += r2
        grand["p3"] += r3
        grand["p4"] += r4
        grand["p5"] += r5
        grand["p6"] += r6
        grand["total"] += removed_total
        all_logs.extend(folder_log)

        folder_reports.append({
            "folder":          str(rel),
            "files_before":    len(inventory_before),
            "files_after":     len(files),
            "removed":         removed_total,
            "flagged":         len(flags),
            "inventory_before": inventory_before,
            "actions":         folder_log,
        })

    # ── Grand summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  GRAND TOTAL")
    print(f"  Pass 1 — empty files             : {grand['p1']} removed")
    print(f"  Pass 2 — filename duplicates      : {grand['p2']} removed")
    print(f"  Pass 3 — exact content dupes      : {grand['p3']} removed")
    print(f"  Pass 4 — normalised content dupes : {grand['p4']} removed")
    print(f"  Pass 5 — near-duplicates          : {grand['p5']} removed")
    print(f"  Pass 6 — language quality         : {grand['p6']} removed")
    print(f"  {'─'*45}")
    print(f"  Total removed  : {grand['total']}")
    print(f"  {'─'*45}")
    flags_total = sum(len([e for e in r["actions"] if e["action"] == "FLAG"])
                      for r in folder_reports)
    print(f"  Total flagged (review manually) : {flags_total}")
    if dry_run:
        print(f"\n  *** DRY RUN — no files were changed ***")
    else:
        print(f"\n  Cleaned files location : {TIGRINYA_DIR}/")
    print(f"{'='*70}")

    # ── Save reports ──────────────────────────────────────────────────────────
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "dryrun" if dry_run else "live"

    # Human-readable
    txt_report = LOGS_DIR / f"tigrinya_dedup_{mode}_{now}.txt"
    with open(txt_report, "w", encoding="utf-8") as fh:
        fh.write(f"Tigrinya Dedup Report — {now} — {label}\n")
        fh.write(f"Root: {TIGRINYA_DIR}\n\n")
        for entry in all_logs:
            fh.write(f"P{entry['pass']} {entry['action']:6s}  {entry['file']}\n")
            fh.write(f"  → {entry['reason']}\n")
        fh.write(f"\nTotal removed: {grand['total']}\n")
        fh.write(f"Total flagged: {flags_total}\n")

    # JSON
    json_report = LOGS_DIR / f"tigrinya_dedup_{mode}_{now}.json"
    with open(json_report, "w", encoding="utf-8") as fh:
        json.dump({
            "run_at":       now,
            "dry_run":      dry_run,
            "root":         str(TIGRINYA_DIR),
            "grand_totals": grand,
            "folders":      folder_reports,
        }, fh, ensure_ascii=False, indent=2)

    print(f"\n  Reports saved:")
    print(f"    {txt_report}")
    print(f"    {json_report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corpus dedup & QC (Tigrinya or Amharic)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview actions without deleting any files")
    parser.add_argument("--dir", type=Path, default=None,
                        help="Override root directory to scan (default: TIGRINYA_DIR)")
    args = parser.parse_args()
    if args.dir:
        TIGRINYA_DIR = args.dir.resolve()
    run(dry_run=args.dry_run)
