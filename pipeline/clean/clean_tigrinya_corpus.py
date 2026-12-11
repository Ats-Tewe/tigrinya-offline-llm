#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tigrinya OCR Corpus Cleaner — 5 Stages + Deduplication
(mirrors the quality of clean_ocr_corpus.py used for Amharic,
 with Tigrinya-specific additions)

Stages:
  0  Normalize     — NFC, BOM, invisible chars, smart quotes, :: -> ።
  1  Coarse        — page numbers, separators, URLs, CJK, English-only,
                     TOC leaders, lone numbers, copyright
  2  Intermediate  — OCR stutter, mojibake, isolated headers, punctuation-only,
                     repeated Ethiopic punctuation, OCR in-word space repair
  3  Reconstruct   — join broken OCR lines into complete sentences
  4  Deduplication — exact + normalised-whitespace duplicates
  5  Audit         — final gate: mojibake, no-Ethiopic, too-short, too-long

Input  : data/cleaned/ocr/tigrinya/GoodTigrignaBooks_final/*.txt
Output : data/cleaned/ocr/tigrinya/GoodTigrignaBooks_v2/*.txt

Usage:
  python scripts/clean_tigrinya_corpus.py           # live run
  python scripts/clean_tigrinya_corpus.py --dry-run # stats only, no writes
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

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_DIR  = Path(r"F:\Amharic - Tigrigna Project\data\cleaned\ocr\tigrinya\GoodTigrignaBooks_final")
OUTPUT_DIR = Path(r"F:\Amharic - Tigrigna Project\data\cleaned\ocr\tigrinya\GoodTigrignaBooks_v2")

MIN_ETH_CHARS = 5    # minimum Ethiopic letters a line must have after all stages
MIN_LINE_LEN  = 20   # lines shorter than this with no sentence-end are fragments
MAX_LINE_LEN  = 3000 # lines longer than this are fused garbage
# ─────────────────────────────────────────────────────────────────────────────

# ── Shared regex constants ────────────────────────────────────────────────────

_ETH_LETTER_RE = re.compile(r'[ሀ-ፘᎀ-᎟ⶀ-⷟꬀-꬯]')
_SENT_END      = re.compile(r'[።፡፤?!]\s*$')   # ። ፡ ፤ ? !
_DOUBLE_COLON  = re.compile(r'::\s*')
_SENT_SPLIT    = re.compile(r'(?<=[።፡፤])\s*') # split at ། ፡ ፤

_ETH_SYL  = r'[ሀ-ፘᎀ-᎟]{1,3}'
_FRAG_SEQ = re.compile(r'(?<![^\s])(' + _ETH_SYL + r')(?: (' + _ETH_SYL + r')){2,}(?![^\s])')

_PAGE_MARKER = re.compile(r'^---\s*Page\s+\d+', re.IGNORECASE)
_PAGE_NUM    = re.compile(r'^[\[\(]?\d{1,4}[\]\)]?$')
_SEPARATOR   = re.compile(r'^[\.\-_=*~•–—]{3,}$')
_LONE_NUM    = re.compile(r'^[\d\s\.\,\:\;\-\/\(\)]+$')
_URL         = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
_EMAIL       = re.compile(r'\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b')
_COPYRIGHT   = re.compile(r'©|copyright|copy right', re.IGNORECASE)
_ISBN        = re.compile(r'\d{3}[-–]\d{1,5}[-–]\d{1,7}[-–]\d{1,7}[-–]\d')
_TOC_DOT     = re.compile(r'\.{4,}')
_TOC_DASH    = re.compile(r'[-_]{5,}')
_MOJIBAKE    = ('ï¿½', 'â€™', 'â€œ', 'â€', '�', '□')

_TIGR_HEADERS = [
    'ምዕራፍ', 'መእተዊ', 'ማጠቃለያ', 'ድምዳሜ', 'ማውጫ', 'ምስጋና',
    'ርእሲ', 'ምሕጽንያ', 'ተወሳኺ', 'ፈጻሚ',
    'References', 'Contents', 'Abstract', 'Introduction',
    'Conclusion', 'Appendix', 'Index',
]
_HEADER_RE = re.compile(
    r'^(' + '|'.join(re.escape(h) for h in _TIGR_HEADERS) + r')\s*\d*\.?\s*$',
    re.IGNORECASE
)


# ── Character helpers ─────────────────────────────────────────────────────────

def eth_count(text: str) -> int:
    return len(_ETH_LETTER_RE.findall(text))

def has_ethiopic(text: str) -> bool:
    return bool(_ETH_LETTER_RE.search(text))

def has_cjk(text: str) -> bool:
    return any(0x4E00 <= ord(c) <= 0x9FFF or 0x3000 <= ord(c) <= 0x303F for c in text)


# ── Stage 0: Normalization ────────────────────────────────────────────────────

def stage_0_normalize(text: str) -> str:
    text = unicodedata.normalize('NFC', text)
    for ch in ('﻿', '​', '‌', '‍', '­', '⁠'):
        text = text.replace(ch, '')
    text = (text
            .replace('“', '"').replace('”', '"')
            .replace('‘', "'").replace('’', "'"))
    text = text.replace(' ', ' ').replace(' ', ' ')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = _DOUBLE_COLON.sub('። ', text)   # :: -> ።
    return text


# ── Stage 1: Coarse noise removal ────────────────────────────────────────────

def _remove_cjk(line: str) -> str:
    cjk = sum(1 for c in line if 0x4E00 <= ord(c) <= 0x9FFF or 0x3000 <= ord(c) <= 0x303F)
    if cjk / max(len(line.strip()), 1) > 0.10:
        return ''
    return re.sub(r'[　-〿一-鿿豈-﫿＀-￯]', '', line)

def stage_1_coarse(lines: list) -> tuple:
    out, stats = [], Counter()
    for raw in lines:
        s = raw.strip()
        if not s:
            if out and out[-1] != '':
                out.append('')
            continue

        if _PAGE_MARKER.match(s):
            stats['page_marker'] += 1; continue
        if _PAGE_NUM.fullmatch(s):
            stats['page_number'] += 1; continue
        if _SEPARATOR.fullmatch(s):
            stats['separator'] += 1; continue
        if _URL.fullmatch(s):
            stats['url'] += 1; continue
        if _COPYRIGHT.search(s) or _ISBN.search(s):
            stats['copyright'] += 1; continue
        if _EMAIL.search(s) and not has_ethiopic(s):
            stats['email'] += 1; continue
        if _LONE_NUM.match(s) and len(s) < 30:
            stats['lone_number'] += 1; continue
        if _TOC_DOT.search(s) or _TOC_DASH.search(s):
            stats['toc_leader'] += 1; continue

        s = _remove_cjk(s)
        if not s:
            stats['cjk'] += 1; continue

        alpha = sum(1 for c in s if c.isalpha())
        if alpha > 5 and eth_count(s) / alpha < 0.15:
            stats['non_tigrinya'] += 1; continue

        out.append(s)
        stats['kept'] += 1
    return out, stats


# ── Stage 2: Intermediate refinement ─────────────────────────────────────────

def _fix_word_repeat(line: str) -> str:
    words = line.split()
    if not words:
        return line
    fixed = [words[0]]
    for w in words[1:]:
        if w != fixed[-1]:
            fixed.append(w)
    return ' '.join(fixed)

def _repair_ocr_spaces(line: str) -> str:
    def join_if_short(m: re.Match) -> str:
        joined = m.group(0).replace(' ', '')
        return joined if len(joined) <= 12 else m.group(0)
    return _FRAG_SEQ.sub(join_if_short, line)

def stage_2_intermediate(lines: list) -> tuple:
    out, stats = [], Counter()
    for line in lines:
        s = line.strip()
        if not s:
            out.append(''); continue

        if _HEADER_RE.match(s):
            stats['isolated_header'] += 1; continue

        if re.fullmatch(r'[፠-፿\s]+', s):
            stats['punct_only'] += 1; continue

        if any(sig in s for sig in _MOJIBAKE):
            stats['mojibake'] += 1; continue

        garbled = sum(1 for c in s if c in ('�', '□', '▯'))
        if garbled > len(s) * 0.25:
            stats['garbled'] += 1; continue

        fixed = _fix_word_repeat(s)
        if fixed != s:
            stats['stutter_fixed'] += 1
            s = fixed

        repaired = _repair_ocr_spaces(s)
        if repaired != s:
            stats['ocr_spaces_fixed'] += 1
            s = repaired

        s = re.sub(r'።{2,}', '።', s)   # །།  -> །
        s = re.sub(r'፣{2,}', '፣', s)   # ፣፣  -> ፣
        s = re.sub(r'፤{2,}', '፤', s)   # ፤፤  -> ፤
        s = re.sub(r'  +', ' ', s).strip()

        out.append(s)
        stats['kept'] += 1
    return out, stats


# ── Stage 3: Sentence reconstruction ─────────────────────────────────────────

def stage_3_reconstruct(lines: list) -> tuple:
    out, stats = [], Counter()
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
            stats['joined'] += 1

        out.append(line)
        i += 1

    stats['kept'] = sum(1 for l in out if l.strip())
    return out, stats


# ── Stage 4: Deduplication ────────────────────────────────────────────────────

def _norm_hash(text: str) -> str:
    return hashlib.md5(' '.join(text.split()).encode('utf-8')).hexdigest()

def stage_4_dedup(lines: list) -> tuple:
    out, stats = [], Counter()
    seen: set = set()
    for line in lines:
        if not line.strip():
            out.append(''); continue
        h = _norm_hash(line)
        if h in seen:
            stats['duplicates'] += 1
        else:
            seen.add(h)
            out.append(line)
            stats['kept'] += 1
    return out, stats


# ── Stage 5: Final audit ──────────────────────────────────────────────────────

def stage_5_audit(lines: list) -> tuple:
    out, stats = [], Counter()
    for line in lines:
        s = line.strip()
        if not s:
            out.append(''); continue

        if any(sig in s for sig in _MOJIBAKE):
            stats['mojibake'] += 1; continue
        if not has_ethiopic(s):
            stats['no_ethiopic'] += 1; continue
        if len(s) < MIN_LINE_LEN and not _SENT_END.search(s) and eth_count(s) < MIN_ETH_CHARS:
            stats['too_short'] += 1; continue
        if len(s) > MAX_LINE_LEN:
            stats['too_long'] += 1; continue

        out.append(s)
        stats['kept'] += 1

    final, prev_blank = [], False
    for line in out:
        if not line.strip():
            if not prev_blank:
                final.append('')
            prev_blank = True
        else:
            prev_blank = False
            final.append(line)

    return final, stats


# ── Per-file pipeline ─────────────────────────────────────────────────────────

def clean_file(input_path: Path, output_path: Path, dry_run: bool) -> dict:
    raw = input_path.read_text(encoding='utf-8', errors='replace')
    text = stage_0_normalize(raw)
    lines = text.splitlines()

    lines, s1 = stage_1_coarse(lines)
    lines, s2 = stage_2_intermediate(lines)
    lines, s3 = stage_3_reconstruct(lines)
    lines, s4 = stage_4_dedup(lines)
    lines, s5 = stage_5_audit(lines)

    output = '\n'.join(lines).strip() + '\n'

    if not dry_run and output.strip():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding='utf-8')

    return {
        'input_lines'  : raw.count('\n'),
        'output_lines' : sum(1 for l in lines if l.strip()),
        's1_removed'   : sum(v for k, v in s1.items() if k != 'kept'),
        's2_stutter'   : s2.get('stutter_fixed', 0),
        's2_ocr_spaces': s2.get('ocr_spaces_fixed', 0),
        's2_removed'   : sum(v for k, v in s2.items()
                             if k not in ('kept', 'stutter_fixed', 'ocr_spaces_fixed')),
        's3_joined'    : s3.get('joined', 0),
        's4_dupes'     : s4.get('duplicates', 0),
        's5_removed'   : sum(v for k, v in s5.items() if k != 'kept'),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main(dry_run: bool):
    mode = "DRY RUN" if dry_run else "LIVE"
    print("=" * 70)
    print(f"  Tigrinya Corpus Cleaner v2  [{mode}]")
    print(f"  Input : {INPUT_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70)

    txt_files = sorted(INPUT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"[ERROR] No .txt files in {INPUT_DIR}")
        return

    grand = Counter()
    for p in txt_files:
        out_name = p.name if p.name.startswith('Cleaned_') else f'Cleaned_{p.name}'
        stats = clean_file(p, OUTPUT_DIR / out_name, dry_run)
        print(f"\n  {p.name} → {out_name}")
        print(f"    Input -> Output  : {stats['input_lines']} -> {stats['output_lines']} lines")
        print(f"    S1 removed       : {stats['s1_removed']}")
        print(f"    S2 removed       : {stats['s2_removed']}  "
              f"(stutter:{stats['s2_stutter']} ocr-spaces:{stats['s2_ocr_spaces']})")
        print(f"    S3 joined frags  : {stats['s3_joined']}")
        print(f"    S4 dupes         : {stats['s4_dupes']}")
        print(f"    S5 removed       : {stats['s5_removed']}")
        for k, v in stats.items():
            grand[k] += v

    total_removed = (grand['s1_removed'] + grand['s2_removed'] +
                     grand['s4_dupes'] + grand['s5_removed'])
    print(f"\n{'=' * 70}")
    print(f"  GRAND TOTAL  ({len(txt_files)} files)")
    print(f"  Input lines          : {grand['input_lines']}")
    print(f"  Output lines         : {grand['output_lines']}")
    print(f"  Total removed        : {total_removed}")
    print(f"  OCR spaces repaired  : {grand['s2_ocr_spaces']}")
    print(f"  Line frags joined    : {grand['s3_joined']}")
    if dry_run:
        print(f"\n  *** DRY RUN -- no files written ***")
    else:
        print(f"\n  Output: {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--input",  type=Path, default=None,
                        help="Override input directory (default: GoodTigrignaBooks_final)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Override output directory (default: GoodTigrignaBooks_v2)")
    args = parser.parse_args()
    if args.input:
        INPUT_DIR = args.input.resolve()
    if args.output:
        OUTPUT_DIR = args.output.resolve()
    main(dry_run=args.dry_run)
