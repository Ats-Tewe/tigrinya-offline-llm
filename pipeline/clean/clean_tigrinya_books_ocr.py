#!/usr/bin/env python3
"""
clean_tigrinya_books_ocr.py
───────────────────────────────────────────────────────────────────────────────
Comprehensive multi-stage cleaning pipeline for Tigrinya OCR-extracted text.
Produces high-quality pre-training data for LLM training.

Source : F:\\Amharic - Tigrigna Project\\data\\extracted\\books\\02_Tigrinya\\GoodTigrignaBooks\\
Output : F:\\Amharic - Tigrigna Project\\data\\cleaned\\ocr\\tigrinya\\GoodTigrignaBooks\\

Cleaning stages
───────────────
  Stage 1 · Line-level filtering
            - Strip inline page-marker prefixes  (--- Page N --- content)
            - Drop standalone page-marker lines
            - Drop standalone page numbers (1-4 digit lines)
            - Drop pure separator lines  (--//--  ===  ---  * * *  ::  ...)
            - Drop emoji / arrow-only lines
            - Drop publisher/copyright boilerplate (only lines with no Ethiopic)
            - Drop OCR-garbage lines (no Ethiopic + high-density non-letter symbols)
            - Drop single-character artifact lines (e.g. lone "F" separators)

  Stage 2 · Scattered-space Ethiopic repair
            "ይ ስ ሓ ቅ" → "ይስሓቅ"
            Runs of ≥3 consecutive single-char Ethiopic tokens are merged.

  Stage 3 · Multiple-space normalisation
            Collapses interior runs of 2+ spaces to one.

  Stage 4 · Conservative sentence joining
            Joins a line to the previous when the previous line does NOT end with
            a sentence terminator (። . ? ! : ፡) and has ≥15 chars, and the next
            line is not blank. Preserves blank-line paragraph boundaries.

  Stage 5 · Whitespace normalisation
            Collapses 3+ consecutive blank lines → 1 blank line.
            Strips trailing spaces from every line.

  Stage 6 · Within-file paragraph deduplication
            MD5-hashes each paragraph; keeps only the first occurrence.

  Stage 7 · Quality gate
            Counts Ethiopic characters (U+1200-U+137F, U+1380-U+139F,
            U+2D80-U+2DDF, U+AB01-U+AB2E).
            Accept if:  (a) ≥ 1 000 Ethiopic chars  (absolute), OR
                        (b) ≥ 200 Ethiopic chars AND ratio ≥ 15%
                            (covers bilingual grammar/dictionary books)
            Hard reject if Ethiopic ratio < 5% regardless of char count.

Output
──────
  Accepted files  : Cleaned_<original-name>.txt   (UTF-8, one file per source)
  _rejected_files.txt    — files that failed the quality gate
  _cleaning_summary.txt  — per-file statistics for every accepted file

This script is idempotent; re-running it overwrites existing output.
New .txt files added to SRC_DIR are automatically picked up on the next run.
"""

import sys
import re
import hashlib
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

# ─── Paths ────────────────────────────────────────────────────────────────────

SRC_DIR = Path(r'F:\Amharic - Tigrigna Project\data\extracted\books\02_Tigrinya\GoodTigrignaBooks')
OUT_DIR = Path(r'F:\Amharic - Tigrigna Project\data\cleaned\ocr\tigrinya\GoodTigrignaBooks')
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_REJECTED = OUT_DIR / '_rejected_files.txt'
LOG_SUMMARY  = OUT_DIR / '_cleaning_summary.txt'


# ─── Ethiopic character utilities ─────────────────────────────────────────────

def is_ethiopic(ch):
    """True for any code-point in the Ethiopic / Ge'ez Unicode blocks."""
    cp = ord(ch)
    return (
        0x1200 <= cp <= 0x137F or   # Ethiopic core (Amharic & Tigrinya)
        0x1380 <= cp <= 0x139F or   # Ethiopic Supplement
        0x2D80 <= cp <= 0x2DDF or   # Ethiopic Extended
        0xAB01 <= cp <= 0xAB2E      # Ethiopic Extended-A
    )


def ethiopic_stats(text):
    """Return (ethiopic_count, nonwhitespace_count, ratio)."""
    eth   = sum(1 for c in text if is_ethiopic(c))
    total = sum(1 for c in text if not c.isspace())
    ratio = eth / total if total else 0.0
    return eth, total, ratio


# ─── Compiled patterns ────────────────────────────────────────────────────────

# Inline page-marker PREFIX — "--- Page 4 ---" at start of line followed by content
_RE_INLINE_PAGE_PREFIX = re.compile(
    r'^-{2,}\s*(?:Page|page|PAGE|ገጽ)\s*\d+\s*-{2,}\s*',
    re.IGNORECASE,
)

# Entire line is a page-marker (no trailing content)
_RE_PAGE_MARKER_LINE = re.compile(
    r'^\s*[-─═]*\s*(?:Page|page|PAGE|ገጽ)\s*\d+\s*[-─═]*\s*$',
    re.IGNORECASE,
)

# Standalone page number: line is only 1-4 digits
_RE_STANDALONE_NUM = re.compile(r'^\s*\d{1,4}\s*$')

# Pure separator lines
_RE_SEPARATOR = re.compile(
    r'^\s*(?:'
    r'[-─═_=+~#/\\|]{2,}'      # 2+ repeated rule chars
    r'|--/+--'                   # --//-- style
    r'|\*\s*\*(?:\s*\*)?'       # ** or * * or * * *
    r'|:{2,}'                    # ::  :::  ::::
    r'|\.{3,}'                   # ... (ellipsis as separator, not mid-sentence)
    r')\s*$',
)

# Lines with ONLY symbols / emoji — no word-characters and no Ethiopic
# \w in Python RE (UNICODE default) matches Unicode letters incl. Ethiopic,
# so [^\w] excludes both ASCII letters AND Ethiopic chars.
_RE_SYMBOL_ONLY = re.compile(r'^[^\w]+$')

# Publisher / legal boilerplate — applied ONLY to lines without any Ethiopic char
_RE_PUBLISHER = re.compile(
    r'(?:'
    r'all\s+rights\s+reserved'
    r'|copyright\s*[©Ⓒ(c)]'
    r'|\bcopyright\b'
    r'|ISBN\s*[\d\s\-]{5,}'
    r'|Tel\.?\s*(?:&|and)?\s*Fax'
    r'|P\.?\s*O\.?\s*Box'
    r'|First\s+(?:Printing|Edition)'
    r'|Library\s+of\s+Congress'
    r'|Printed\s+in'
    r'|Published\s+by'
    r'|Press,\s+Inc\.'
    r'|Publishers?\s+(?:&|and)\s+Distributors?'
    r')',
    re.IGNORECASE,
)

# Sentence-terminating characters (Ethiopic ። ፡ and Latin . ? !)
_SENTENCE_ENDERS = frozenset('።?!.፡')


# ─── Stage 1: Line-level filtering ───────────────────────────────────────────

def _is_garbage_line(line):
    """
    True if line has no Ethiopic chars and is dominated by non-letter symbols.
    These are pure OCR noise lines (e.g. "9\"ll1p*", "ffric*?", "og 0 bikt").
    Conservative: only flags lines where alpha count is 0 and >50% are symbols.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if any(is_ethiopic(c) for c in stripped):
        return False  # has Ethiopic — never garbage
    alpha    = sum(1 for c in stripped if c.isalpha())
    non_alnum = sum(1 for c in stripped if not c.isalnum() and c not in ' \t-–—')
    length   = len(stripped)
    return alpha == 0 and length > 0 and non_alnum / length > 0.5


def _clean_line(line):
    """
    Apply all line-level transforms.
    Returns (cleaned_line, None) or (None, drop_reason).
    """
    # Normalise line endings and strip BOM
    line = line.rstrip('\n\r').rstrip()
    line = line.lstrip('﻿')

    # Strip inline page-marker prefix (marker + content on same line)
    stripped_marker = _RE_INLINE_PAGE_PREFIX.sub('', line).strip()
    if stripped_marker != line.strip():
        line = stripped_marker  # marker was stripped; use remaining content

    stripped = line.strip()

    # Drop if now empty after stripping the marker
    if not stripped:
        return None, 'empty after marker strip'

    # Drop standalone page-marker lines (entire line is a marker)
    if _RE_PAGE_MARKER_LINE.match(stripped):
        return None, 'page marker'

    # Drop standalone page numbers
    if _RE_STANDALONE_NUM.match(stripped):
        return None, 'standalone number'

    # Drop separator-only lines
    if _RE_SEPARATOR.match(stripped):
        return None, 'separator'

    # Drop symbol/emoji-only lines (no word chars at all)
    if _RE_SYMBOL_ONLY.match(stripped):
        return None, 'symbol/emoji only'

    # Drop single-character artifact lines that are not Ethiopic, not alphanumeric
    if len(stripped) == 1 and not is_ethiopic(stripped) and not stripped.isalnum():
        return None, 'single symbol artifact'

    # Drop publisher boilerplate (only when line has no Ethiopic)
    if not any(is_ethiopic(c) for c in line):
        if _RE_PUBLISHER.search(line):
            return None, 'publisher boilerplate'

    # Drop OCR-garbage lines
    if _is_garbage_line(line):
        return None, 'ocr garbage'

    return line, None


def stage1_line_filter(lines):
    """Apply line-level cleaning. Returns (filtered_lines, num_dropped)."""
    result  = []
    dropped = 0
    for line in lines:
        cleaned, reason = _clean_line(line)
        if cleaned is None:
            dropped += 1
        else:
            result.append(cleaned)
    return result, dropped


# ─── Stage 2: Scattered-space Ethiopic repair ─────────────────────────────────

def _fix_scattered_ethiopic(line):
    """
    Merge runs of ≥3 consecutive single-syllable Ethiopic tokens separated by spaces.
    Example: "ይ ስ ሓ ቅ" (4 space-separated chars) → "ይስሓቅ"
    Shorter runs (1-2 chars) are left unchanged (might be legitimate abbreviations).
    """
    tokens = line.split(' ')
    result = []
    run    = []

    def flush():
        if len(run) >= 3:
            result.append(''.join(run))
        else:
            result.extend(run)
        run.clear()

    for tok in tokens:
        if len(tok) == 1 and is_ethiopic(tok):
            run.append(tok)
        else:
            flush()
            result.append(tok)
    flush()

    return ' '.join(result)


def stage2_scattered_fix(lines):
    return [_fix_scattered_ethiopic(line) for line in lines]


# ─── Stage 3: Multiple-space normalisation ────────────────────────────────────

_RE_MULTI_SPACE = re.compile(r'  +')

def stage3_multi_space(lines):
    """Collapse interior runs of 2+ spaces to a single space."""
    return [_RE_MULTI_SPACE.sub(' ', line) for line in lines]


# ─── Stage 4: Conservative sentence joining ───────────────────────────────────

def _ends_sentence(line):
    stripped = line.rstrip()
    return (not stripped) or (stripped[-1] in _SENTENCE_ENDERS)


def stage4_join_sentences(lines):
    """
    Join a line to the previous when:
      1. Previous line does NOT end with a sentence terminator
      2. Previous line has ≥ 15 non-whitespace chars (not a short heading)
      3. Current (next) line is not blank

    Blank lines are always preserved as paragraph boundaries.
    """
    if not lines:
        return lines

    result  = []
    current = lines[0]

    for next_line in lines[1:]:
        # Blank line: flush current and preserve the blank
        if not next_line.strip():
            if current.strip():
                result.append(current)
            result.append('')
            current = ''
            continue

        if not current.strip():
            current = next_line
            continue

        prev_ends_sentence    = _ends_sentence(current)
        prev_has_enough_chars = len(current.strip()) >= 15

        if not prev_ends_sentence and prev_has_enough_chars:
            current = current.rstrip() + ' ' + next_line.lstrip()
        else:
            result.append(current)
            current = next_line

    if current.strip():
        result.append(current)

    return result


# ─── Stage 5: Whitespace normalisation ───────────────────────────────────────

def stage5_whitespace(lines):
    """Collapse 3+ consecutive blank lines → 1 blank. Strip trailing spaces."""
    result    = []
    blank_run = 0
    for line in lines:
        if not line.strip():
            blank_run += 1
            if blank_run <= 1:      # keep at most 1 blank line between paragraphs
                result.append('')
        else:
            blank_run = 0
            result.append(line.rstrip())
    return result


# ─── Stage 6: Within-file paragraph deduplication ─────────────────────────────

def _para_hash(para_lines):
    text = ' '.join(' '.join(l.split()) for l in para_lines)
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def _split_paragraphs(lines):
    """Split lines into paragraphs. Blank lines yield sentinel None."""
    paras   = []
    current = []
    for line in lines:
        if not line.strip():
            if current:
                paras.append(current)
                current = []
            paras.append(None)
        else:
            current.append(line)
    if current:
        paras.append(current)
    return paras


def stage6_dedup_paragraphs(lines):
    """Remove duplicate paragraphs (keep first occurrence). Returns (lines, count)."""
    paras   = _split_paragraphs(lines)
    seen    = set()
    result  = []
    removed = 0

    for para in paras:
        if para is None:
            result.append('')
            continue
        h = _para_hash(para)
        if h in seen:
            removed += 1
        else:
            seen.add(h)
            result.extend(para)
            result.append('')

    # Strip trailing blank lines
    while result and not result[-1].strip():
        result.pop()

    return result, removed


# ─── Stage 7: Quality gate ────────────────────────────────────────────────────

_MIN_ETH_HARD      = 200    # Hard floor — fewer Ethiopic chars → always reject
_MIN_ETH_FULL      = 1000   # Above this → accept unconditionally
_MIN_ETH_RATIO     = 0.15   # For bilingual content: ratio must be ≥ 15%
_MIN_ETH_RATIO_HARD = 0.05  # Below this ratio → reject regardless of char count


def quality_gate(text):
    """Returns (accept: bool, reason: str)."""
    eth, total, ratio = ethiopic_stats(text)

    if eth < _MIN_ETH_HARD:
        return False, 'only {:,} Ethiopic chars (need ≥{:,})'.format(eth, _MIN_ETH_HARD)

    if ratio < _MIN_ETH_RATIO_HARD:
        return False, 'Ethiopic ratio {:.1%} < {:.0%} hard floor'.format(ratio, _MIN_ETH_RATIO_HARD)

    if eth >= _MIN_ETH_FULL:
        return True, '{:,} Ethiopic chars ({:.1%})'.format(eth, ratio)

    if ratio >= _MIN_ETH_RATIO:
        return True, '{:,} Ethiopic chars ({:.1%}) — bilingual content'.format(eth, ratio)

    return False, '{:,} Ethiopic chars at {:.1%} — below density threshold'.format(eth, ratio)


# ─── Per-file pipeline ────────────────────────────────────────────────────────

def process_file(src_path, out_dir):
    """Run the full cleaning pipeline on one file. Returns a stats dict."""
    stats = {
        'name'         : src_path.name,
        'size_in'      : src_path.stat().st_size,
        'accepted'     : False,
        'reject_reason': None,
        'lines_in'     : 0,
        'stage1_dropped': 0,
        'paras_deduped': 0,
        'lines_out'    : 0,
        'size_out'     : 0,
        'eth_chars'    : 0,
        'eth_ratio'    : 0.0,
    }

    # Read — allow replacement of undecodable bytes so we never crash on bad UTF-8
    try:
        raw = src_path.read_text(encoding='utf-8', errors='replace')
    except Exception as exc:
        stats['reject_reason'] = 'read error: {}'.format(exc)
        return stats

    # Early reject: file has almost no content
    if sum(1 for c in raw if not c.isspace()) < 100:
        stats['reject_reason'] = 'effectively empty (< 100 non-whitespace chars)'
        return stats

    lines = raw.splitlines()
    stats['lines_in'] = len(lines)

    # Stage 1
    lines, dropped1 = stage1_line_filter(lines)
    stats['stage1_dropped'] = dropped1

    # Stage 2
    lines = stage2_scattered_fix(lines)

    # Stage 3
    lines = stage3_multi_space(lines)

    # Stage 4
    lines = stage4_join_sentences(lines)

    # Stage 5
    lines = stage5_whitespace(lines)

    # Stage 6
    lines, deduped = stage6_dedup_paragraphs(lines)
    stats['paras_deduped'] = deduped

    # Build final text
    final_text = '\n'.join(lines).strip() + '\n'

    # Stage 7: quality gate
    eth, total, ratio = ethiopic_stats(final_text)
    stats['eth_chars'] = eth
    stats['eth_ratio'] = ratio

    accept, reason = quality_gate(final_text)
    if not accept:
        stats['reject_reason'] = reason
        return stats

    # Write accepted file
    out_path = out_dir / ('Cleaned_' + src_path.name)
    out_path.write_text(final_text, encoding='utf-8')

    stats['accepted'] = True
    stats['lines_out'] = final_text.count('\n')
    stats['size_out']  = out_path.stat().st_size

    return stats


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    src_files = sorted(SRC_DIR.glob('*.txt'))
    if not src_files:
        print('ERROR: No .txt files found in:')
        print('  ' + str(SRC_DIR))
        return

    print('Tigrinya corpus cleaner')
    print('Source : ' + str(SRC_DIR))
    print('Output : ' + str(OUT_DIR))
    print('Files  : {}'.format(len(src_files)))
    print()

    all_stats = []

    for src in src_files:
        s = process_file(src, OUT_DIR)
        all_stats.append(s)

        if s['accepted']:
            print('[ACCEPTED]  {}'.format(src.name))
            print('           {:,} Ethiopic ({:.1%})  {:,}→{:,} bytes  '
                  '-{} lines  -{} dup-paras'.format(
                      s['eth_chars'], s['eth_ratio'],
                      s['size_in'],   s['size_out'],
                      s['stage1_dropped'], s['paras_deduped']))
        else:
            print('[REJECTED]  {}'.format(src.name))
            print('           {}'.format(s['reject_reason']))

    accepted = [s for s in all_stats if     s['accepted']]
    rejected = [s for s in all_stats if not s['accepted']]

    # Console summary
    print()
    print('=' * 60)
    print('Processed : {}'.format(len(all_stats)))
    print('Accepted  : {}'.format(len(accepted)))
    print('Rejected  : {}'.format(len(rejected)))
    if accepted:
        total_eth  = sum(s['eth_chars'] for s in accepted)
        total_size = sum(s['size_out']  for s in accepted)
        print('Output size    : {:,} bytes ({:.1f} MB)'.format(
            total_size, total_size / 1024 / 1024))
        print('Ethiopic chars : {:,}'.format(total_eth))

    # Write rejected log
    with LOG_REJECTED.open('w', encoding='utf-8') as f:
        f.write('REJECTED FILES\n')
        f.write('=' * 60 + '\n\n')
        for s in rejected:
            f.write('{}\n'.format(s['name']))
            f.write('  size  : {:,} bytes\n'.format(s['size_in']))
            f.write('  reason: {}\n\n'.format(s['reject_reason']))

    # Write summary log
    with LOG_SUMMARY.open('w', encoding='utf-8') as f:
        f.write('TIGRINYA CORPUS CLEANING SUMMARY\n')
        f.write('=' * 60 + '\n')
        f.write('Source : {}\n'.format(SRC_DIR))
        f.write('Output : {}\n\n'.format(OUT_DIR))
        f.write('Files    : {}\n'.format(len(all_stats)))
        f.write('Accepted : {}\n'.format(len(accepted)))
        f.write('Rejected : {}\n\n'.format(len(rejected)))
        f.write('-' * 60 + '\n')
        f.write('ACCEPTED:\n\n')
        for s in sorted(accepted, key=lambda x: x['name']):
            f.write('  {}\n'.format(s['name']))
            f.write('    Size in/out    : {:,} → {:,} bytes\n'.format(s['size_in'], s['size_out']))
            f.write('    Lines in/out   : {} → {}\n'.format(s['lines_in'], s['lines_out']))
            f.write('    Ethiopic chars : {:,} ({:.1%})\n'.format(s['eth_chars'], s['eth_ratio']))
            f.write('    Stage1 dropped : {} lines\n'.format(s['stage1_dropped']))
            f.write('    Para deduped   : {}\n\n'.format(s['paras_deduped']))
        f.write('-' * 60 + '\n')
        f.write('REJECTED:\n\n')
        for s in rejected:
            f.write('  {}\n'.format(s['name']))
            f.write('    Reason: {}\n\n'.format(s['reject_reason']))

    print()
    print('Logs: {}'.format(OUT_DIR))


if __name__ == '__main__':
    main()
