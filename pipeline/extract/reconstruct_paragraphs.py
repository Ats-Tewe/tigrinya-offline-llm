#!/usr/bin/env python3
"""
Script 50: Paragraph reconstruction for NLLB translation.

Processes two folder types:
  1. Gutenberg_cleaned/     — Project Gutenberg books, double-spaced format:
       every line followed by 1 blank line (wrapped text within paragraph),
       real paragraph breaks marked by 2+ blank lines.
  2. OpenStax_cleaned_v2/   — PDF-extracted textbooks, no blank lines:
       lines wrap at ~100 chars, section headings are short standalone lines,
       page-number artifacts embedded throughout.

Problem: NLLB translates each line independently. Mid-sentence fragments → bad
         Tigrinya output. Fix: each output line must be ONE complete text unit.

Output folders:
  Gutenberg_reconstructed/  — one paragraph per line, blank lines between
  OpenStax_reconstructed/   — one section chunk per line, blank lines between
"""

import re
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────

BASE    = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\To_be_Translated")
GUT_IN  = BASE / "Gutenberg_cleaned"
OPX_IN  = BASE / "OpenStax_cleaned_v2"

WKP_IN  = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig\Wikipedia_cleaned")

OUT_ROOT = Path(r"F:\Amharic - Tigrigna Project\data\New folder\Workspace_Tig")
GUT_OUT  = OUT_ROOT / "Gutenberg_reconstructed"
OPX_OUT  = OUT_ROOT / "OpenStax_reconstructed"
WKP_OUT  = OUT_ROOT / "Wikipedia_reconstructed"

# ── Shared ────────────────────────────────────────────────────────────────

MULTI_SPACE = re.compile(r' {2,}')

def _join(lines: list[str]) -> str:
    return MULTI_SPACE.sub(' ', ' '.join(lines)).strip()


# ══════════════════════════════════════════════════════════════════════════
# GUTENBERG reconstruction
# ══════════════════════════════════════════════════════════════════════════

# Image/illustration placeholders inserted by transcribers
PICTURE_RE = re.compile(
    r'^\s*\[(?:Picture|Illustration|Image|Frontispiece|Plate)[^\]]*\]\s*$',
    re.IGNORECASE
)


def _is_table_line(s: str) -> bool:
    """Detect ASCII data-table lines (borders and data rows with pipe separators).
    NLLB cannot translate these meaningfully — they produce hallucinated garbage.
    Matches:
      --------+------+-------+------+-------- (border)
      | Males | Females |               (header row)
      | (5)   | 36.9  |               (data row)
      Paired  | (5)   | 36.9 |         (labelled data row)
    """
    if not s or len(s) < 6:
        return False
    # Border line: starts with '-' or '+', contains '+', mostly border chars
    if s[0] in '-+' and '+' in s and s.count('-') >= 3:
        return True
    # Row with 2+ pipe separators (table data or header)
    if s.count('|') >= 2:
        return True
    return False


def reconstruct_gutenberg(text: str) -> str:
    """
    Rule:
      - 1 blank line between two text lines  →  same paragraph (join with space)
      - 2+ blank lines                        →  real paragraph break
      - [Picture: ...] lines               →  remove silently
      - ASCII table lines (borders / pipe rows) → remove silently
    """
    lines = text.splitlines()

    raw_blocks: list[list[str]] = []   # each block = one paragraph's lines
    current: list[str] = []
    blank_run = 0

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            blank_run += 1
            if blank_run >= 2 and current:
                raw_blocks.append(current)
                current = []
        else:
            blank_run = 0
            if not PICTURE_RE.match(raw) and not _is_table_line(stripped):
                current.append(stripped)

    if current:
        raw_blocks.append(current)

    # Join each block into one line; discard near-empty blocks
    paras = [_join(b) for b in raw_blocks if _join(b).__len__() > 3]
    return '\n\n'.join(paras)


# ══════════════════════════════════════════════════════════════════════════
# OPENSTAX reconstruction
# ══════════════════════════════════════════════════════════════════════════

# "Chapter 3 | Lipids 77" or "78 Chapter 3 | Lipids"
_PAGE1 = re.compile(r'^Chapter\s+\d+\s*\|.+\d+\s*$', re.IGNORECASE)
_PAGE2 = re.compile(r'^\d+\s+Chapter\s+\d+\s*\|', re.IGNORECASE)
# "2 Preface", "4 Introduction" — lone page-number + section-name
_PAGE3 = re.compile(r'^\d{1,3}\s+[A-Z][a-zA-Z]{1,20}\s*$')

URL_RE = re.compile(r'https?://|openstaxcollege\.org|www\.', re.IGNORECASE)

# Sentence boundary: punctuation + whitespace + capital letter
SENT_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

MAX_CHUNK_WORDS = 150   # target max words per chunk (sentence-boundary split)
HARD_MAX_WORDS  = 120   # absolute ceiling — force word-boundary split if exceeded
                        # (handles glossary blocks that have no sentence punctuation)


def _is_page_artifact(s: str) -> bool:
    return bool(_PAGE1.match(s) or _PAGE2.match(s) or _PAGE3.match(s))


def _is_noise(s: str) -> bool:
    """Lines that carry no translatable information."""
    if len(s) < 4:
        return True
    # Figure attribution fragments: "Commons)", "(Figure 1.5)", "van Somer)"
    if len(s) < 30 and s.endswith(')'):
        return True
    return False


def _is_heading(s: str) -> bool:
    """
    OpenStax section heading heuristic:
      - length ≤ 70 chars
      - first character is uppercase
      - does NOT end with sentence-level punctuation or closing paren
    Contributor list lines ("Yael Avissar Rhode Island College Cell Biology")
    also satisfy this — they will be treated as headings (standalone lines),
    which is acceptable since there are very few of them.
    """
    if not s or len(s) > 70:
        return False
    if not s[0].isupper():
        return False
    if s[-1] in '.,:;?!)':
        return False
    return True


def _chunk_text(text: str) -> list[str]:
    """Split text into chunks ≤ MAX_CHUNK_WORDS at sentence boundaries.
    Any chunk still over HARD_MAX_WORDS (e.g. a glossary block with no sentence
    punctuation) is force-split at word boundaries so NLLB never hits its limit."""
    sentences = SENT_END.split(text.strip())

    # Pass 1: group sentences up to MAX_CHUNK_WORDS
    coarse: list[str] = []
    cur_sents, cur_words = [], 0
    for sent in sentences:
        wc = len(sent.split())
        if cur_words + wc > MAX_CHUNK_WORDS and cur_sents:
            coarse.append(' '.join(cur_sents))
            cur_sents, cur_words = [], 0
        cur_sents.append(sent)
        cur_words += wc
    if cur_sents:
        coarse.append(' '.join(cur_sents))

    # Pass 2: force-split any chunk still above HARD_MAX_WORDS
    final: list[str] = []
    for chunk in coarse:
        words = chunk.split()
        if len(words) <= HARD_MAX_WORDS:
            final.append(chunk)
        else:
            for i in range(0, len(words), HARD_MAX_WORDS):
                piece = ' '.join(words[i : i + HARD_MAX_WORDS])
                if piece.strip():
                    final.append(piece)

    return [c for c in final if c.strip()]


def reconstruct_openstax(text: str) -> str:
    """
    Pass 1 — per-line filtering:
      • Remove page-number artifacts, URL lines, noise fragments
      • Mark remaining lines as HEADING or CONTENT
      • Skip lowercase-starting orphan lines that immediately follow a heading
        or a removed URL line (these are figure captions split across lines)

    Pass 2 — grouping:
      • Each HEADING → flush current content, emit heading as standalone line
      • Consecutive CONTENT lines → accumulated into a buffer, flushed as
        one or more chunks (≤ MAX_CHUNK_WORDS words each)
    """
    lines = text.splitlines()
    out_paras: list[str] = []
    content_buf: list[str] = []
    prev_heading = False      # was previous emitted line a heading?
    skip_lowercase = False    # skip next line if it starts lowercase (URL tail)

    def flush():
        if not content_buf:
            return
        block = MULTI_SPACE.sub(' ', ' '.join(content_buf)).strip()
        if block:
            for chunk in _chunk_text(block):
                out_paras.append(chunk)
        content_buf.clear()

    for raw in lines:
        s = raw.strip()
        if not s:
            continue

        # ── Remove definite artifacts ──────────────────────────────────
        if _is_page_artifact(s):
            continue
        if _is_table_line(s):
            continue
        if URL_RE.search(s):
            skip_lowercase = True   # next line may be a continuation of URL text
            prev_heading = False
            continue
        if _is_noise(s):
            continue

        # ── Skip orphan fragments ──────────────────────────────────────
        # A lowercase-starting line right after a heading or URL line is
        # a figure-caption remnant (e.g. "minutes, the plant returns to normal.")
        if s[0].islower() and (prev_heading or skip_lowercase):
            skip_lowercase = False
            continue
        skip_lowercase = False

        # ── Classify and emit ─────────────────────────────────────────
        if _is_heading(s):
            flush()
            out_paras.append(s)
            prev_heading = True
        else:
            content_buf.append(s)
            prev_heading = False

    flush()
    return '\n\n'.join(out_paras)


# ══════════════════════════════════════════════════════════════════════════
# WIKIPEDIA reconstruction
# ══════════════════════════════════════════════════════════════════════════

def reconstruct_wikipedia(text: str) -> str:
    """
    Wikipedia cleaned format (script 49 output):
      - Paragraphs and headings separated by blank lines (max 1 consecutive)
      - Lines within a blank-line block are wrapped prose → join with space
      - No blank lines within a paragraph

    Strategy: split into blank-line-delimited blocks, filter table lines,
    join each block into one text unit, then chunk if over HARD_MAX_WORDS.
    Headings (short, no sentence punctuation) become standalone lines.
    """
    blocks: list[list[str]] = []
    current: list[str] = []

    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            if current:
                blocks.append(current)
                current = []
        else:
            if not _is_table_line(s):
                current.append(s)
    if current:
        blocks.append(current)

    out_paras: list[str] = []
    for block in blocks:
        joined = _join(block)
        if not joined or len(joined) < 4:
            continue
        # Short, clean-ending line → treat as heading (no chunking needed)
        if len(joined) <= 70 and joined[-1] not in '.,:;?!)' and joined[0].isupper():
            out_paras.append(joined)
        else:
            for chunk in _chunk_text(joined):
                out_paras.append(chunk)

    return '\n\n'.join(out_paras)


# ══════════════════════════════════════════════════════════════════════════
# Driver
# ══════════════════════════════════════════════════════════════════════════

def process_folder(in_dir: Path, out_dir: Path, mode: str) -> dict:
    stats = {'files': 0, 'in_lines': 0, 'out_lines': 0}
    dispatch = {
        'gutenberg': reconstruct_gutenberg,
        'openstax':  reconstruct_openstax,
        'wikipedia': reconstruct_wikipedia,
    }
    fn = dispatch[mode]
    for src in sorted(in_dir.rglob('*.txt')):
        raw = src.read_text(encoding='utf-8', errors='replace')
        result = fn(raw)
        dst = out_dir / src.relative_to(in_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(result, encoding='utf-8')
        stats['files']     += 1
        stats['in_lines']  += raw.count('\n')
        stats['out_lines'] += result.count('\n')
    return stats


def main():
    print("=" * 58)
    print("Gutenberg_cleaned  →  Gutenberg_reconstructed")
    print("=" * 58)
    s = process_folder(GUT_IN, GUT_OUT, 'gutenberg')
    print(f"  Files processed : {s['files']}")
    print(f"  Input lines     : {s['in_lines']:,}")
    print(f"  Output lines    : {s['out_lines']:,}  (paragraph lines + blank separators)")

    print()
    print("=" * 58)
    print("OpenStax_cleaned_v2  →  OpenStax_reconstructed")
    print("=" * 58)
    s = process_folder(OPX_IN, OPX_OUT, 'openstax')
    print(f"  Files processed : {s['files']}")
    print(f"  Input lines     : {s['in_lines']:,}")
    print(f"  Output lines    : {s['out_lines']:,}  (chunk lines + blank separators)")

    print()
    print("=" * 58)
    print("Wikipedia_cleaned  →  Wikipedia_reconstructed")
    print("=" * 58)
    s = process_folder(WKP_IN, WKP_OUT, 'wikipedia')
    print(f"  Files processed : {s['files']}")
    print(f"  Input lines     : {s['in_lines']:,}")
    print(f"  Output lines    : {s['out_lines']:,}  (chunk lines + blank separators)")

    print()
    print("Done. Each output line = one complete NLLB translation unit.")


if __name__ == '__main__':
    main()
