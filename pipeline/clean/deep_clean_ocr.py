#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deep OCR Artifact Cleaner — post-processor for Tesseract OCR outputs.

Fixes artifacts not caught by script 25, specific to scanned religious/historical
PDFs where decorative fonts, footnotes, and multi-column layouts cause OCR noise.

Root cause of why script 25 misses them:
  Stage 1 checks eth_count / alpha_chars — but symbols (=, |, [, .) are NOT
  alphabetic, so a line full of symbols + a few Ethiopic letters gets ratio=100%
  and passes. This script uses Ethiopic density = eth_count / ALL non-space chars.

Artifacts removed:
  1. Pipe | characters  (multi-column layout OCR artifact) — stripped then line re-tested
  2. Garbled ornamental header lines  (decorative fonts OCR'd as digit+syllable mix)
     detected by: contains '/ቪ', or starts with '$', or 'ር8' pattern with digits
  3. Symbol-cluster lines  (=, ·, [, ], {, }, <, > clusters from footnotes / page codes)
     detected by: ≥ 3 '=' signs, or ≥ 4 special chars
  4. Low Ethiopic-density lines  (Ethiopic letters < 45% of non-space characters)
  5. High digit-density lines  (digits > 20% of non-space chars — publication codes)
  6. Lines starting with footnote markers  (* † followed by non-Ethiopic content)

After filtering, re-runs:
  - Sentence reconstruction (Stage 3 from script 25)
  - Final audit (Stage 5 from script 25)
  - Deduplication

Usage:
  python scripts/deep_clean_ocr.py --input "data/cleaned/ocr/tigrinya/Orthodox_left" --output "data/cleaned/ocr/tigrinya/Orthodox_left_v2"
  python scripts/deep_clean_ocr.py --input "data/cleaned/ocr/tigrinya/Various_left"  --output "data/cleaned/ocr/tigrinya/Various_left_v2"
"""

import sys
import io
import re
import hashlib
import argparse
import unicodedata
from pathlib import Path
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Thresholds ────────────────────────────────────────────────────────────────
ETH_DENSITY_MIN  = 0.45   # Ethiopic letters must be ≥ 45% of all non-space chars
DIGIT_DENSITY_MAX = 0.20  # digits must be ≤ 20% of all non-space chars
MIN_LINE_LEN     = 20
MAX_LINE_LEN     = 3000
MIN_ETH_CHARS    = 5
SPLIT_LINE_LEN   = 200    # lines longer than this get split at sentence boundaries
# ─────────────────────────────────────────────────────────────────────────────

_ETH_LETTER_RE = re.compile(r'[ሀ-ፘᎀ-᎟ⶀ-⷟꬀-꬯]')
_SENT_END      = re.compile(r'[።፡፤?!]\s*$')
_SPLIT_AFTER   = re.compile(r'(?<=[።፤?!])\s+')

# Ornamental header detection
_SLASH_WICK    = re.compile(r'/ቪ')                          # /ቪ pattern in decorative font OCR
_ETH8_PATTERN  = re.compile(r'[ሀ-ፘ]8[ሀ-ፘ]')              # Ethiopic-8-Ethiopic (garbled)
_DOLLAR_START  = re.compile(r'^\$')

# Symbol cluster detection
_EQUALS_RE     = re.compile(r'=')
_SPECIAL_CHARS = re.compile(r'[=\+·\[\]{}<>\^&~/\\!@#%]')

# Footnote marker at line start
_FOOTNOTE_START = re.compile(r'^[*†\d]\s')


def eth_count(text):
    return len(_ETH_LETTER_RE.findall(text))

def has_ethiopic(text):
    return bool(_ETH_LETTER_RE.search(text))

def ethiopic_density(text):
    """Ethiopic letters / all non-space characters. Stricter than eth/alpha."""
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return 0.0
    return eth_count(text) / len(non_space)

def digit_density(text):
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return 0.0
    return sum(1 for c in non_space if c.isdigit()) / len(non_space)


# ── Per-line deep cleaning ────────────────────────────────────────────────────

def deep_clean_line(line, stats):
    """
    Returns (cleaned_line, kept:bool).
    Applies the artifact-specific rules this script adds on top of script 25.
    """
    s = line.strip()
    if not s:
        return '', True   # blank lines pass through

    # ── Rule 1: Strip pipe characters ────────────────────────────────────────
    if '|' in s:
        s = s.replace('|', ' ')
        s = re.sub(r'  +', ' ', s).strip()
        stats['pipes_stripped'] += 1
        if not s:
            stats['removed_empty_after_pipe'] += 1
            return '', False

    # ── Rule 2: Ornamental font garbage (garbled decorative chapter headers) ──
    if _DOLLAR_START.match(s):
        stats['removed_ornamental'] += 1
        return '', False
    if _SLASH_WICK.search(s):
        stats['removed_ornamental'] += 1
        return '', False
    if _ETH8_PATTERN.search(s) and any(c.isdigit() for c in s):
        stats['removed_ornamental'] += 1
        return '', False

    # ── Rule 3: Symbol cluster lines ─────────────────────────────────────────
    if len(_EQUALS_RE.findall(s)) >= 3:
        stats['removed_symbol_cluster'] += 1
        return '', False
    if len(_SPECIAL_CHARS.findall(s)) >= 4:
        stats['removed_symbol_cluster'] += 1
        return '', False

    # ── Rule 4: Footnote marker at start ─────────────────────────────────────
    if _FOOTNOTE_START.match(s):
        # Only remove if Ethiopic content is low (avoid removing legitimate list items)
        if ethiopic_density(s) < 0.50:
            stats['removed_footnote'] += 1
            return '', False

    # ── Rule 5: Ethiopic density check (key improvement over script 25) ──────
    dens = ethiopic_density(s)
    if not has_ethiopic(s) or dens < ETH_DENSITY_MIN:
        stats['removed_low_eth_density'] += 1
        return '', False

    # ── Rule 6: Digit density check (publication codes) ──────────────────────
    if digit_density(s) > DIGIT_DENSITY_MAX:
        stats['removed_high_digits'] += 1
        return '', False

    return s, True


def stage_reconstruct(lines):
    """Re-run sentence reconstruction (same as script 25 Stage 3)."""
    out, joined = [], 0
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        line = re.sub(r'[ \t]+', ' ', line)
        if not line:
            out.append('')
            i += 1
            continue
        safety = 0
        while i + 1 < len(lines) and not _SENT_END.search(line) and safety < 15:
            nxt = lines[i + 1].strip()
            if not nxt:
                break
            line = line + ' ' + nxt
            lines[i + 1] = ''
            i += 1
            safety += 1
            joined += 1
        out.append(line)
        i += 1
    return out, joined


def stage_split_long(lines):
    """Split lines longer than SPLIT_LINE_LEN at sentence-end markers (།, ፤, ?, !)."""
    out, splits = [], 0
    for line in lines:
        if not line.strip():
            out.append('')
            continue
        if len(line) <= SPLIT_LINE_LEN:
            out.append(line)
            continue
        parts = _SPLIT_AFTER.split(line.strip())
        if len(parts) > 1:
            splits += len(parts) - 1
            for part in parts:
                part = part.strip()
                if len(part) >= MIN_LINE_LEN:
                    out.append(part)
        else:
            out.append(line)  # no split point found — keep as-is
    return out, splits


def stage_audit(lines):
    """Re-run final audit (same as script 25 Stage 5)."""
    out, removed = [], 0
    for line in lines:
        s = line.strip()
        if not s:
            out.append('')
            continue
        if not has_ethiopic(s):
            removed += 1; continue
        if len(s) < MIN_LINE_LEN and not _SENT_END.search(s) and eth_count(s) < MIN_ETH_CHARS:
            removed += 1; continue
        if len(s) > MAX_LINE_LEN:
            removed += 1; continue
        out.append(s)
    # Collapse consecutive blanks
    final, prev_blank = [], False
    for line in out:
        if not line.strip():
            if not prev_blank:
                final.append('')
            prev_blank = True
        else:
            prev_blank = False
            final.append(line)
    return final, removed


def _norm_hash(text):
    return hashlib.md5(' '.join(text.split()).encode('utf-8')).hexdigest()

def stage_dedup(lines):
    out, dupes, seen = [], 0, set()
    for line in lines:
        if not line.strip():
            out.append(''); continue
        h = _norm_hash(line)
        if h in seen:
            dupes += 1
        else:
            seen.add(h)
            out.append(line)
    return out, dupes


# ── Per-file pipeline ─────────────────────────────────────────────────────────

def process_file(input_path, output_path, dry_run):
    raw_lines = input_path.read_text(encoding='utf-8', errors='replace').splitlines()
    input_lines = sum(1 for l in raw_lines if l.strip())

    stats = Counter()
    cleaned = []
    for line in raw_lines:
        new_line, kept = deep_clean_line(line, stats)
        if kept:
            cleaned.append(new_line)

    # Re-run sentence reconstruction, split long lines, then audit
    cleaned, joined  = stage_reconstruct(cleaned)
    cleaned, line_splits = stage_split_long(cleaned)
    cleaned, audit_r = stage_dedup(cleaned)
    cleaned, audit_f = stage_audit(cleaned)

    output_lines = sum(1 for l in cleaned if l.strip())
    output = '\n'.join(cleaned).strip() + '\n'

    if not dry_run and output.strip():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding='utf-8')

    return {
        'input_lines'          : input_lines,
        'output_lines'         : output_lines,
        'pipes_stripped'       : stats['pipes_stripped'],
        'removed_ornamental'   : stats['removed_ornamental'],
        'removed_symbol'       : stats['removed_symbol_cluster'],
        'removed_footnote'     : stats['removed_footnote'],
        'removed_low_density'  : stats['removed_low_eth_density'],
        'removed_high_digits'  : stats['removed_high_digits'],
        'rejoined'             : joined,
        'line_splits'          : line_splits,
        'audit_removed'        : audit_f,
        'dupes_removed'        : audit_r,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(input_dir, output_dir, dry_run):
    mode = "DRY RUN" if dry_run else "LIVE"
    print("=" * 70)
    print(f"  Deep OCR Artifact Cleaner  [{mode}]")
    print(f"  Input  : {input_dir}")
    print(f"  Output : {output_dir}")
    print("=" * 70)

    txt_files = sorted(input_dir.glob("*.txt"))
    if not txt_files:
        print(f"[ERROR] No .txt files in {input_dir}")
        return

    grand = Counter()
    for p in txt_files:
        out_name = p.name if p.name.startswith('Cleaned_') else f'Cleaned_{p.name}'
        s = process_file(p, output_dir / out_name, dry_run)
        kept   = s['output_lines']
        delta  = kept - s['input_lines']
        if s['input_lines']:
            sign = '+' if delta >= 0 else ''
            pct  = f"{sign}{100*delta/s['input_lines']:.0f}%"
        else:
            pct  = '—'
        print(f"\n  {p.name}")
        print(f"    Lines  : {s['input_lines']} → {kept}  ({pct})")
        print(f"    Pipes stripped       : {s['pipes_stripped']}")
        print(f"    Ornamental headers   : {s['removed_ornamental']}")
        print(f"    Symbol clusters      : {s['removed_symbol']}")
        print(f"    Footnote markers     : {s['removed_footnote']}")
        print(f"    Low Eth density      : {s['removed_low_density']}")
        print(f"    High digit density   : {s['removed_high_digits']}")
        print(f"    Sentence re-joins    : {s['rejoined']}")
        print(f"    Long lines split     : {s['line_splits']}")
        print(f"    Post-audit removed   : {s['audit_removed']}")
        for k, v in s.items():
            grand[k] += v

    total_in  = grand['input_lines']
    total_out = grand['output_lines']
    total_delta = total_out - total_in
    print(f"\n{'=' * 70}")
    print(f"  GRAND TOTAL  ({len(txt_files)} files)")
    print(f"  Input lines          : {total_in}")
    print(f"  Output lines         : {total_out}  ({total_delta:+d} lines, {100*total_delta/total_in:+.1f}%)" if total_in else f"  Output lines         : {total_out}")
    print(f"  Pipes stripped       : {grand['pipes_stripped']}")
    print(f"  Ornamental headers   : {grand['removed_ornamental']}")
    print(f"  Symbol clusters      : {grand['removed_symbol']}")
    print(f"  Low Eth density      : {grand['removed_low_density']}")
    print(f"  Sentence re-joins    : {grand['rejoined']}")
    print(f"  Long lines split     : {grand['line_splits']}")
    if dry_run:
        print(f"\n  *** DRY RUN — no files written ***")
    else:
        print(f"\n  Output : {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   type=Path, required=True)
    parser.add_argument("--output",  type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(args.input.resolve(), args.output.resolve(), args.dry_run)
