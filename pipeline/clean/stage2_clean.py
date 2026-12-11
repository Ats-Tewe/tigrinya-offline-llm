#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/stage2_clean.py

Second-stage deep cleaning for Amharic and Tigrinya corpora.

Resolves:
  1. Broken sentences spanning multiple lines (reconstruction after symbol cleanup)
  2. Mid-sentence punctuation symbols (፣ ፡ ፤ = - ') — ። is preserved
  3. OCR-split words (scattered chars) and OCR-merged words (long runs)
  4. Residual TOC, bibliography, page numbers, repeated headers

Stage order (critical — do NOT reorder):
  S1  Deep metadata removal
  S2  Symbol purge (replaces ፣ ፡ ፤ with space to prevent word merging)
  S3  Sentence reconstruction (works correctly only after S2)
  S4  Word error correction (S4a: split words, S4b: merged words)
  S5  Quality filter
  S6  Deduplication
  S7  Audit report

Usage:
  python scripts\\stage2_clean.py --lang amharic  --input "data\\cleaned\\ocr\\amharic"  --output "data\\cleaned\\final\\amharic"
  python scripts\\stage2_clean.py --lang tigrinya --input "data\\cleaned\\ocr\\tigrinya" --output "data\\cleaned\\final\\tigrinya"
  python scripts\\stage2_clean.py --lang amharic  --input "data\\cleaned\\ocr\\amharic"  --output "data\\cleaned\\final\\amharic" --dry-run
"""

import argparse
import datetime
import hashlib
import json
import re
import sys
import io
from collections import Counter
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Ethiopic Unicode range ────────────────────────────────────────────────────
_ETH_RE = re.compile(r'[ሀ-፿ᎀ-᎟ⶀ-⷟ꬁ-ꬮ]')
_ETH_BLOCK = re.compile(r'[ሀ-፿ᎀ-᎟ⶀ-⷟ꬁ-ꬮ]+')

def eth_density(text: str) -> float:
    ns = [c for c in text if not c.isspace()]
    return len(_ETH_RE.findall(text)) / len(ns) if ns else 0.0

# ── Language configuration ────────────────────────────────────────────────────
#
# word_starts: 2-4 char sequences that frequently begin a new word.
# Used in S4b to insert spaces inside merged-word tokens.
# Ordered longest-first so greedy matching picks the most specific pattern.
#
_AMH_WORD_STARTS = sorted([
    # Prepositions / relational prefixes
    'ስለዚህ', 'ወደዚህ', 'ከዚህ', 'ስለ', 'ወደ', 'ከሆ',
    # Relative-clause markers
    'የሚ', 'ለሚ', 'በሚ', 'ሲሆ', 'ሲያ',
    # Common noun stems
    'ሰዎ', 'ሰው', 'ሕዝ', 'አገ', 'ሃይ', 'ጊዜ', 'ቤተ', 'ሥራ', 'ሥር',
    'ዓለ', 'ደም', 'ምስ', 'ምክ', 'ሕግ', 'ሃሳ', 'ዜና',
    # Verb stems
    'ሆነ', 'ነበ', 'አለ', 'ሆኑ', 'ሆነ', 'አደ', 'አበ', 'ሰጠ',
    # Conjunctions / discourse markers
    'ስለ', 'ስላ', 'እና', 'ወይ', 'ነገ', 'ሌላ',
], key=len, reverse=True)

_TIG_WORD_STARTS = sorted([
    # Prepositions
    'ናብ', 'ካብ', 'ምስ', 'ኣብ', 'ናይ', 'ብሰ',
    # Relative-clause / verb prefixes
    'ዝተ', 'ዝኾ', 'ዝሰ', 'ዝነ', 'ዝበ', 'ዝሃ', 'ዝደ', 'ዝኣ', 'ዝፈ', 'ዝጸ',
    # Common noun stems
    'ሰብ', 'ሰባ', 'ሃገ', 'ዓለ', 'ምክ', 'ሕዝ', 'ቤተ', 'ሥራ',
    # Conjunctions / discourse
    'ድማ', 'እዚ', 'ስለ', 'ሓደ',
], key=len, reverse=True)

LANG_CFG = {
    "amharic": {
        "word_starts":        _AMH_WORD_STARTS,
        "min_line_chars":     10,
        "min_eth_density":    0.40,
        "merged_threshold":   15,   # Ethiopic chars in a row → suspect merged
        "max_joins":          25,   # max lines to join into one sentence
    },
    "tigrinya": {
        "word_starts":        _TIG_WORD_STARTS,
        "min_line_chars":     10,
        "min_eth_density":    0.40,
        "merged_threshold":   15,
        "max_joins":          25,
    },
}

# ═════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Deep metadata removal
# ═════════════════════════════════════════════════════════════════════════════

# TOC line: "Some title ............. 12"  or  "ምዕራፍ …… ፬"
_TOC = re.compile(r'^.{2,60}[.…\-_─]{3,}\s*[\d፩-፼]{1,4}\s*$')
# Lone page number (1-5 digits or Ethiopic numerals)
_PAGE_NUM = re.compile(r'^\s*[\d፩-፼]{1,5}\s*$')
# Roman numerals only
_ROMAN = re.compile(r'^\s*[IVXLCDMivxlcdm]{1,8}\s*$')
# Bibliography/reference entry starting with [1] (1) or "1. "
_BIBLIO = re.compile(r'^\s*(\[\d+\]|\(\d+\)|\d{1,3}\.\s)\S')
# Decorative separator: 5+ repeated punctuation chars
_DECOR = re.compile(r'^[\s\-=~*_+.#^|]{5,}$')
# Lines with no Ethiopic at all and shorter than 20 chars
_NO_ETH_SHORT = re.compile(r'^[^ሀ-፿ᎀ-᎟ⶀ-⷟]{1,19}$')

def _repeated_strings(lines: list, threshold: int = 3) -> set:
    """Return strings that appear >= threshold times (likely running headers/footers)."""
    counts = Counter(l.strip() for l in lines if l.strip())
    return {s for s, c in counts.items()
            if c >= threshold and 3 < len(s) <= 80}

def stage1_metadata(lines: list) -> tuple:
    repeated = _repeated_strings(lines)
    out, removed = [], 0
    for line in lines:
        s = line.strip()
        if not s:
            out.append(''); continue

        skip = (
            s in repeated
            or _TOC.match(s)
            or _PAGE_NUM.match(s)
            or _ROMAN.match(s)
            or _DECOR.match(s)
            or _NO_ETH_SHORT.match(s)
            or (_BIBLIO.match(s) and eth_density(s) < 0.25)
        )
        if skip:
            removed += 1
        else:
            out.append(line)
    return out, removed

# ═════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Symbol purge
# ═════════════════════════════════════════════════════════════════════════════
#
# KEY RULE: ፣ ፡ ፤ are replaced with SPACE (not deleted) to prevent adjacent
# words from merging. E.g. "ሥራ፣ሰዎች" → "ሥራ ሰዎች", not "ሥራሰዎች".
#
# ። (Ethiopic full stop) is NOT touched — it is the sentence terminator.

_MID_PUNCT   = re.compile(r'[፣፡፤]')
_FANCY_QUOTE = re.compile(r'[«»""''‹›„‟❝❞]')
_STRAIGHT_Q  = re.compile(r"(?<!\w)[`'\"]+(?!\w)")
_EQ_STANDALONE = re.compile(r'(?<![<>=!])=+(?![<>=])')
_DASH_STANDALONE = re.compile(r'(?<!\w)[-–—]{1,3}(?!\w)')
_DOT_RUN     = re.compile(r'(?<![።])\.{2,}')        # 2+ dots (not part of ።)
_PAREN_NUM   = re.compile(r'\(\d{1,3}\)')            # inline ref like (12)
_BRACKET_NUM = re.compile(r'\[\d{1,3}\]')            # inline ref like [12]

def stage2_symbols(text: str) -> str:
    text = _MID_PUNCT.sub(' ', text)
    text = _FANCY_QUOTE.sub('', text)
    text = _STRAIGHT_Q.sub('', text)
    text = _EQ_STANDALONE.sub(' ', text)
    text = _DASH_STANDALONE.sub(' ', text)
    text = _DOT_RUN.sub(' ', text)
    text = _PAREN_NUM.sub('', text)
    text = _BRACKET_NUM.sub('', text)
    # Normalize spaces within lines (preserve newlines)
    lines = [re.sub(r'[ \t]+', ' ', l).rstrip() for l in text.splitlines()]
    return '\n'.join(lines)

# ═════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Sentence reconstruction
# ═════════════════════════════════════════════════════════════════════════════
#
# After S2, sentence terminators (། ། ። ? !) are unambiguous.
# A line WITHOUT a terminator is a continuation → join with next line.
# Blank lines always flush the buffer (paragraph boundary).

_SENT_END = re.compile(r'[።?!]\s*$')
# Max line length after joining; split at ። if exceeded
_MAX_LINE = 400

def _split_long(line: str) -> list:
    """Split a very long joined sentence at ። boundaries."""
    if len(line) <= _MAX_LINE:
        return [line]
    parts = re.split(r'(།)', line)
    out, cur = [], ''
    for part in parts:
        cur += part
        if part == '།' and len(cur) >= 80:
            out.append(cur.strip())
            cur = ''
    if cur.strip():
        out.append(cur.strip())
    return out if out else [line]

def stage3_reconstruct(lines: list, max_joins: int = 25) -> list:
    out, buf, joins = [], [], 0
    for raw in lines:
        line = raw.strip()
        if not line:
            if buf:
                joined = ' '.join(buf)
                out.extend(_split_long(joined))
                buf, joins = [], 0
            out.append('')
            continue

        buf.append(line)

        if _SENT_END.search(line):
            joined = ' '.join(buf)
            out.extend(_split_long(joined))
            buf, joins = [], 0
        else:
            joins += 1
            if joins >= max_joins:          # safety flush
                out.append(' '.join(buf))
                buf, joins = [], 0

    if buf:
        out.append(' '.join(buf))
    return out

# ═════════════════════════════════════════════════════════════════════════════
# STAGE 4 — Word error correction
# ═════════════════════════════════════════════════════════════════════════════

# S4a — Fix scattered single-char Ethiopic tokens (OCR split one word into letters)
# Pattern: three or more consecutive (1-2 Ethiopic chars)(space) runs
# Example: "ሥ ን ዱ ር ስ" → "ሥንዱርስ"
_SCATTERED = re.compile(
    r'(?<!\S)'                                       # not preceded by non-space
    r'([ሀ-፿ᎀ-᎟]{1,2})'          # 1-2 Ethiopic chars
    r'((?:\s[ሀ-፿ᎀ-᎟]{1,2}){2,})'# 2+ more such tokens
    r'(?!\S)'                                        # not followed by non-space
)

def _merge_scattered(m: re.Match) -> str:
    return re.sub(r'\s', '', m.group())

# S4b — Split very long merged-word tokens using known word-start patterns
def _segment_merged(token: str, word_starts: list) -> str:
    """Insert spaces at probable word-start positions inside a merged token."""
    result = ''
    i = 0
    while i < len(token):
        if i > 0:
            for ws in word_starts:
                end = i + len(ws)
                if end <= len(token) and token[i:end] == ws:
                    result += ' '
                    break
        result += token[i]
        i += 1
    return result

def stage4_word_correction(text: str, lang: str) -> tuple:
    cfg = LANG_CFG[lang]
    word_starts   = cfg["word_starts"]
    threshold     = cfg["merged_threshold"]
    s4a_fixed = s4b_fixed = 0
    flagged = []

    long_eth_pat = re.compile(
        r'[ሀ-፿ᎀ-᎟ⶀ-⷟ꬁ-ꬮ]'
        r'{' + str(threshold) + r',}'
    )

    lines_out = []
    for line in text.splitlines():
        orig = line

        # S4a: merge scattered single/double chars
        new_line = _SCATTERED.sub(_merge_scattered, line)
        if new_line != line:
            s4a_fixed += 1
            line = new_line

        # S4b: split long merged-word runs
        def replace_merged(m):
            nonlocal s4b_fixed
            segmented = _segment_merged(m.group(), word_starts)
            if segmented != m.group():
                s4b_fixed += 1
                # Flag for audit if the original was very long
                if len(m.group()) > 20:
                    flagged.append({
                        "original": m.group(),
                        "segmented": segmented,
                    })
            return segmented

        line = long_eth_pat.sub(replace_merged, line)

        # Re-normalise spaces
        line = re.sub(r'[ \t]+', ' ', line).rstrip()
        lines_out.append(line)

    return '\n'.join(lines_out), s4a_fixed, s4b_fixed, flagged

# ═════════════════════════════════════════════════════════════════════════════
# STAGE 5 — Quality filter
# ═════════════════════════════════════════════════════════════════════════════

# Line is purely symbols/punctuation with no Ethiopic content
_PURE_SYM = re.compile(r'^[^ሀ-፿ᎀ-᎟\w]+$')

def stage5_quality(lines: list, lang: str) -> tuple:
    cfg = LANG_CFG[lang]
    min_chars   = cfg["min_line_chars"]
    min_eth_den = cfg["min_eth_density"]
    out, removed = [], 0
    for line in lines:
        s = line.strip()
        if not s:
            out.append(''); continue
        bad = (
            len(s) < min_chars
            or eth_density(s) < min_eth_den
            or _PURE_SYM.match(s)
        )
        if bad:
            removed += 1
        else:
            out.append(line)
    return out, removed

# ═════════════════════════════════════════════════════════════════════════════
# STAGE 6 — Deduplication
# ═════════════════════════════════════════════════════════════════════════════

def _dedup_key(line: str) -> str:
    return hashlib.md5(' '.join(line.lower().split()).encode('utf-8')).hexdigest()

def stage6_dedup(lines: list) -> tuple:
    seen, out, removed = set(), [], 0
    for line in lines:
        s = line.strip()
        if not s:
            out.append(''); continue
        k = _dedup_key(s)
        if k in seen:
            removed += 1
        else:
            seen.add(k)
            out.append(line)
    return out, removed

# ═════════════════════════════════════════════════════════════════════════════
# Pipeline
# ═════════════════════════════════════════════════════════════════════════════

def process_file(src: Path, dst: Path, lang: str, dry_run: bool) -> dict:
    text = src.read_text(encoding='utf-8', errors='replace')
    lines_raw = len([l for l in text.splitlines() if l.strip()])

    # S1
    lines, s1_removed = stage1_metadata(text.splitlines())
    text = '\n'.join(lines)

    # S2 — symbols BEFORE reconstruction (critical ordering)
    text = stage2_symbols(text)

    # S3
    cfg = LANG_CFG[lang]
    lines = stage3_reconstruct(text.splitlines(), cfg["max_joins"])
    text = '\n'.join(lines)

    # S4
    text, s4a, s4b, flagged = stage4_word_correction(text, lang)

    # S5
    lines, s5_removed = stage5_quality(text.splitlines(), lang)
    text = '\n'.join(lines)

    # Collapse 3+ blank lines → 2
    text = re.sub(r'\n{3,}', '\n\n', text).strip() + '\n'

    # S6
    lines, s6_removed = stage6_dedup(text.splitlines())
    text = '\n'.join(lines)

    lines_final = len([l for l in text.splitlines() if l.strip()])

    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding='utf-8')

    return {
        "file":              src.name,
        "lines_in":          lines_raw,
        "lines_out":         lines_final,
        "s1_metadata":       s1_removed,
        "s4a_split_fixed":   s4a,
        "s4b_merged_fixed":  s4b,
        "s5_quality":        s5_removed,
        "s6_dedup":          s6_removed,
        "eth_density":       round(eth_density(text), 3),
        "flagged_merges":    flagged,
    }

# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Stage 2 deep cleaner for Amharic / Tigrinya corpora"
    )
    ap.add_argument('--lang',    required=True, choices=['amharic', 'tigrinya'],
                    help='Language of the corpus')
    ap.add_argument('--input',   required=True, type=Path,
                    help='Input directory (all .txt files searched recursively)')
    ap.add_argument('--output',  required=True, type=Path,
                    help='Output directory (subdirectory structure is preserved)')
    ap.add_argument('--dry-run', action='store_true',
                    help='Preview statistics without writing any files')
    args = ap.parse_args()

    ts   = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    mode = 'DRY-RUN' if args.dry_run else 'LIVE RUN'

    print(f"\n{'═'*65}")
    print(f"  Stage 2 Deep Cleaner — {mode}")
    print(f"  Lang   : {args.lang}")
    print(f"  Input  : {args.input}")
    print(f"  Output : {args.output}")
    print(f"{'═'*65}\n")

    txt_files = sorted(args.input.rglob('*.txt'))
    if not txt_files:
        print(f"No .txt files found under {args.input}")
        return
    print(f"Files found: {len(txt_files)}\n")

    all_stats, errors = [], []

    for src in txt_files:
        rel      = src.relative_to(args.input)
        dst_name = rel.name if rel.name.startswith('Cleaned_') else f'Cleaned_{rel.name}'
        dst      = args.output / rel.parent / dst_name

        try:
            stats = process_file(src, dst, args.lang, args.dry_run)
            all_stats.append(stats)
            delta = stats["lines_in"] - stats["lines_out"]
            pct   = delta / stats["lines_in"] * 100 if stats["lines_in"] else 0.0
            print(
                f"  {'[DRY]' if args.dry_run else '[OK] '} "
                f"{rel.name:<52} "
                f"{stats['lines_in']:>5}→{stats['lines_out']:>5}  "
                f"(-{pct:4.0f}%)  "
                f"s1={stats['s1_metadata']:>3}  "
                f"s4a={stats['s4a_split_fixed']:>3}  "
                f"s4b={stats['s4b_merged_fixed']:>3}  "
                f"s5={stats['s5_quality']:>3}  "
                f"s6={stats['s6_dedup']:>3}  "
                f"eth={stats['eth_density']:.2f}"
            )
        except Exception as e:
            print(f"  [ERR] {rel.name}: {e}")
            errors.append({"file": str(rel), "error": str(e)})

    total_in  = sum(s["lines_in"]  for s in all_stats)
    total_out = sum(s["lines_out"] for s in all_stats)

    print(f"\n{'═'*65}")
    print(f"  Files processed  : {len(all_stats)}  ({len(errors)} errors)")
    print(f"  Total lines in   : {total_in:>10,}")
    print(f"  Total lines out  : {total_out:>10,}")
    print(f"  Total removed    : {total_in - total_out:>10,}  "
          f"({(total_in-total_out)/total_in*100:.1f}% of input)")
    print(f"  S1 metadata      : {sum(s['s1_metadata']      for s in all_stats):>10,}")
    print(f"  S4a split fixed  : {sum(s['s4a_split_fixed']  for s in all_stats):>10,}")
    print(f"  S4b merged fixed : {sum(s['s4b_merged_fixed'] for s in all_stats):>10,}")
    print(f"  S5 quality       : {sum(s['s5_quality']       for s in all_stats):>10,}")
    print(f"  S6 dedup         : {sum(s['s6_dedup']         for s in all_stats):>10,}")
    print(f"{'═'*65}")

    if not args.dry_run:
        Path("logs").mkdir(exist_ok=True)
        report = {
            "timestamp":       ts,
            "lang":            args.lang,
            "mode":            mode,
            "input":           str(args.input),
            "output":          str(args.output),
            "total_files":     len(all_stats),
            "errors":          len(errors),
            "total_lines_in":  total_in,
            "total_lines_out": total_out,
            "file_stats":      [{k: v for k, v in s.items() if k != "flagged_merges"}
                                for s in all_stats],
            "flagged_merges":  [m for s in all_stats for m in s["flagged_merges"]],
            "error_list":      errors,
        }
        log_path = Path("logs") / f"stage2_{args.lang}_{ts}.json"
        log_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding='utf-8')
        print(f"\n  Log written: {log_path}")

if __name__ == '__main__':
    main()
