"""
Clean OpenStax textbook .txt files for English → Tigrinya translation.

Problems found (via corpus audit):
  • Running page headers:    "784 Chapter 18 • Electric Charge and Electric Field"
  • Section breadcrumbs:    "1.1 • Physics: An Introduction 7"
  • Figure caption lines:   "Figure 1.1 Galaxies are as immense as atoms are small."
  • Credit lines:           "(credit: NASA)"
  • Interactive URL lines:  "Click to view content (https://...)"
  • Bare URL lines
  • Appendix / Glossary back-matter (tables, symbol lists, answer keys)
  • Pure-formula lines with no real English words
  • Duplicate table-header stamps: "Table C1", "Appendix D • Glossary 1541"

Input:  data/Downloaded Datasets/English_Source_For_Translation/OpenStax_cleaned/
Output: data/Downloaded Datasets/English_Source_For_Translation/OpenStax_cleaned_v2/
        (same sub-folder structure; _excluded/ and empty folders are skipped)

Constraint: NO dictionary-based word fixing or spell correction.
            All cleaning is purely pattern-based.

Usage:
  python scripts/clean_openstax.py              # full run
  python scripts/clean_openstax.py --sample 3   # 3 files, show before/after
"""

import argparse
import re
from pathlib import Path

ROOT     = Path(__file__).parent.parent
BASE_IN  = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "OpenStax_cleaned"
BASE_OUT = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "OpenStax_cleaned_v2"

# Subfolders to process (skip _excluded, ciencia, math — empty or non-English)
PROCESS_FOLDERS = ["business", "general", "science", "social_sciences"]


# ─────────────────────────────────────────────────────────────────────────────
#  Compiled patterns
# ─────────────────────────────────────────────────────────────────────────────

# "784 Chapter 18 • Electric Charge" / "8 Chapter 1 | The Study of Life"
_PAGE_HEADER_RE = re.compile(
    r'^\d{1,4}\s+Chapter\s+\d+\s*[•|]', re.IGNORECASE)

# "Chapter 47 | Conservation Biology and Biodiversity 1425"
# (Chapter title at left, page number at right — Biology format)
_CHAPTER_STAMP_RE = re.compile(
    r'^Chapter\s+\d+\s*[|•]\s*.+\s+\d{3,4}\s*$', re.IGNORECASE)

# "27 | INTRODUCTION TO ANIMAL DIVERSITY"
# (chapter-number | ALL-CAPS-TITLE — chapter divider pages in Biology)
_CHAPTER_INTRO_RE = re.compile(
    r'^\d{1,3}\s*\|\s*[A-Z][A-Z\s\-\/]{4,}\s*$')

# "1.1 • Physics: An Introduction 7"   (section.subsection • title pagenumber)
_SECTION_CRUMB_RE = re.compile(
    r'^\d{1,3}\.\d{1,3}\s*[•·]\s*.{3,}\s+\d{1,4}\s*$')

# "Figure 1.1 Galaxies are…" — whole line is a figure caption
_FIGURE_LINE_RE = re.compile(r'^Figure\s+\d+\.\d+', re.IGNORECASE)

# "(credit: NASA)"  or  "(credit: Romaine, Wikimedia Commons)"  — standalone line
_CREDIT_LINE_RE = re.compile(r'^\s*\(credit:[^)]{0,120}\)\s*$', re.IGNORECASE)

# Inline trailing credit at end of line: "...chameleon. (credit: Frank Glaw, PLOS)"
# Strip this suffix from any line (figure caption continuations)
_INLINE_CREDIT_RE = re.compile(r'\s*\(credit:[^)]{0,200}\)\s*$', re.IGNORECASE)

# "Click to view content (https://…)"
_CLICK_URL_RE = re.compile(r'^Click to view content\s*\(https?://', re.IGNORECASE)

# Line that is ONLY a URL
_URL_ONLY_RE = re.compile(r'^\s*https?://\S+\s*$')

# Back-matter headings that signal the start of appendices / glossary
# (always treated as a cut-point — everything from here to EOF is removed)
_BACKMATTER_RE = re.compile(
    r'^(?:Appendix\s+[A-Z]|APPENDIX\s+[A-Z]|Glossary\s*$|GLOSSARY\s*$)',
    re.IGNORECASE)

# Appendix page stamp lines: "1540 Appendix D • Glossary" or "Appendix D • Glossary 1541"
_APPENDIX_STAMP_RE = re.compile(
    r'^(?:\d{2,}\s+Appendix\s+[A-Z]|Appendix\s+[A-Z][^a-z]{0,60}\d{3,})\s*$',
    re.IGNORECASE)

# Standalone table-reference headers: "Table C1"  "Table A1"
_TABLE_STAMP_RE = re.compile(r'^Table\s+[A-Z]\d+\s*$', re.IGNORECASE)

# "Preface 1"  "Preface 3"  (PDF page-count artefacts in the preface area)
_PREFACE_STAMP_RE = re.compile(r'^Preface\s+\d+\s*$', re.IGNORECASE)

# Pure-formula lines: no English word ≥ 4 chars, has math/Greek symbols
_MATH_SYMBOLS_RE = re.compile(
    r'[=÷×∑∫√∞≤≥≠±α-ωΑ-Ω→←↑↓∝∂∇∈∉⊂⊃∪∩]')
_REAL_WORD_RE    = re.compile(r'[A-Za-z]{4,}')


def _is_pure_formula(line: str) -> bool:
    """True if the line has math/Greek symbols but no real English words (≥4 chars)."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    if not _MATH_SYMBOLS_RE.search(stripped):
        return False
    return not bool(_REAL_WORD_RE.search(stripped))


# ─────────────────────────────────────────────────────────────────────────────
#  Per-file cleaner
# ─────────────────────────────────────────────────────────────────────────────

def clean_lines(lines: list[str]) -> tuple[list[str], dict]:
    """
    Apply all cleaning passes to a list of lines.
    Returns (cleaned_lines, stats_dict).
    Stats keys count removed lines per category.
    """
    stats = {k: 0 for k in [
        "page_headers", "chapter_stamps", "chapter_intros",
        "section_crumbs", "figure_lines",
        "credit_lines", "url_lines", "appendix_cut",
        "appendix_stamps", "table_stamps", "preface_stamps",
        "pure_formula", "inline_credits_stripped",
        "total_in", "total_out",
    ]}
    stats["total_in"] = len(lines)

    # Pass 1: Find appendix/glossary cut point (scan from 70% onward)
    cut_at = len(lines)
    scan_from = int(len(lines) * 0.70)
    for i in range(scan_from, len(lines)):
        if _BACKMATTER_RE.match(lines[i].strip()):
            cut_at = i
            stats["appendix_cut"] = len(lines) - i
            break

    working = lines[:cut_at]

    # Pass 2: Line-by-line removal
    result: list[str] = []
    for ln in working:
        stripped = ln.strip()

        if _PAGE_HEADER_RE.match(stripped):
            stats["page_headers"] += 1
            continue
        if _CHAPTER_STAMP_RE.match(stripped):
            stats["chapter_stamps"] += 1
            continue
        if _CHAPTER_INTRO_RE.match(stripped):
            stats["chapter_intros"] += 1
            continue
        if _SECTION_CRUMB_RE.match(stripped):
            stats["section_crumbs"] += 1
            continue
        if _FIGURE_LINE_RE.match(stripped):
            stats["figure_lines"] += 1
            continue
        if _CREDIT_LINE_RE.match(stripped):
            stats["credit_lines"] += 1
            continue
        # Strip trailing inline credit from figure caption continuations
        if _INLINE_CREDIT_RE.search(ln):
            ln = _INLINE_CREDIT_RE.sub('', ln).rstrip()
            stats["inline_credits_stripped"] += 1
            if not ln.strip():
                continue
        if _CLICK_URL_RE.match(stripped):
            stats["url_lines"] += 1
            continue
        if _URL_ONLY_RE.match(stripped):
            stats["url_lines"] += 1
            continue
        if _APPENDIX_STAMP_RE.match(stripped):
            stats["appendix_stamps"] += 1
            continue
        if _TABLE_STAMP_RE.match(stripped):
            stats["table_stamps"] += 1
            continue
        if _PREFACE_STAMP_RE.match(stripped):
            stats["preface_stamps"] += 1
            continue
        if _is_pure_formula(stripped):
            stats["pure_formula"] += 1
            continue

        result.append(ln)

    # Pass 3: Collapse runs of 3+ blank lines to 2
    final: list[str] = []
    blank_run = 0
    for ln in result:
        if ln.strip() == "":
            blank_run += 1
            if blank_run <= 2:
                final.append(ln)
        else:
            blank_run = 0
            final.append(ln)

    # Strip leading/trailing blank lines
    while final and not final[0].strip():
        final.pop(0)
    while final and not final[-1].strip():
        final.pop()

    stats["total_out"] = len(final)
    return final, stats


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def show_excerpt(label: str, lines: list[str], n: int = 20):
    print(f"\n{'─'*55}  {label}")
    for ln in lines[:n]:
        print(f"  {ln.rstrip()}")
    if len(lines) > n:
        print(f"  … [{len(lines):,} lines total]")
    print(f"  …TAIL:")
    for ln in lines[-10:]:
        print(f"  {ln.rstrip()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, metavar="N",
                        help="Process only first N files per folder (test mode)")
    args = parser.parse_args()

    grand = {
        "files": 0, "lines_in": 0, "lines_out": 0,
        "page_headers": 0, "chapter_stamps": 0, "chapter_intros": 0,
        "section_crumbs": 0, "figure_lines": 0,
        "credit_lines": 0, "url_lines": 0, "appendix_cut": 0,
        "appendix_stamps": 0, "table_stamps": 0, "preface_stamps": 0,
        "pure_formula": 0, "inline_credits_stripped": 0,
    }

    for folder in PROCESS_FOLDERS:
        src_dir = BASE_IN  / folder
        dst_dir = BASE_OUT / folder

        if not src_dir.exists():
            print(f"  SKIP {folder} — folder not found")
            continue

        files = sorted(src_dir.glob("*.txt"))
        if not files:
            print(f"  SKIP {folder} — no .txt files")
            continue

        if args.sample:
            files = files[:args.sample]

        dst_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'─'*60}")
        print(f"  {folder}  ({len(files)} files)")

        for src_path in files:
            lines = src_path.read_text(encoding="utf-8", errors="replace").splitlines()

            if args.sample:
                show_excerpt(f"BEFORE  {src_path.name}", lines)

            cleaned, stats = clean_lines(lines)

            if args.sample:
                show_excerpt(f"AFTER   {src_path.name}", cleaned)

            out_path = dst_dir / src_path.name
            out_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

            removed = stats["total_in"] - stats["total_out"]
            pct     = 100 * removed / stats["total_in"] if stats["total_in"] else 0
            print(f"  {src_path.name}")
            print(f"    {stats['total_in']:,} → {stats['total_out']:,} lines  "
                  f"({removed:,} removed, {pct:.1f}%)")
            print(f"    page_headers:{stats['page_headers']:,}  "
                  f"ch_stamps:{stats['chapter_stamps']:,}  "
                  f"ch_intros:{stats['chapter_intros']:,}  "
                  f"crumbs:{stats['section_crumbs']:,}  "
                  f"figures:{stats['figure_lines']:,}  "
                  f"urls:{stats['url_lines']:,}  "
                  f"appendix_cut:{stats['appendix_cut']:,}  "
                  f"formula:{stats['pure_formula']:,}  "
                  f"inline_credits:{stats['inline_credits_stripped']:,}")

            # Accumulate
            grand["files"]          += 1
            grand["lines_in"]       += stats["total_in"]
            grand["lines_out"]      += stats["total_out"]
            for k in ["page_headers","chapter_stamps","chapter_intros",
                      "section_crumbs","figure_lines",
                      "credit_lines","url_lines","appendix_cut",
                      "appendix_stamps","table_stamps","preface_stamps",
                      "pure_formula","inline_credits_stripped"]:
                grand[k] += stats[k]

    total_removed = grand["lines_in"] - grand["lines_out"]
    pct_total = 100 * total_removed / grand["lines_in"] if grand["lines_in"] else 0

    print(f"\n{'='*60}")
    print(f"=== OpenStax cleaning summary ===")
    print(f"  Files processed   : {grand['files']}")
    print(f"  Lines in          : {grand['lines_in']:,}")
    print(f"  Lines out         : {grand['lines_out']:,}")
    print(f"  Lines removed     : {total_removed:,}  ({pct_total:.1f}%)")
    print(f"  ─ page headers       : {grand['page_headers']:,}")
    print(f"  ─ chapter stamps     : {grand['chapter_stamps']:,}")
    print(f"  ─ chapter intros     : {grand['chapter_intros']:,}")
    print(f"  ─ section crumbs     : {grand['section_crumbs']:,}")
    print(f"  ─ figure captions    : {grand['figure_lines']:,}")
    print(f"  ─ credits/URLs       : {grand['credit_lines'] + grand['url_lines']:,}")
    print(f"  ─ inline credits     : {grand['inline_credits_stripped']:,}")
    print(f"  ─ appendix cut       : {grand['appendix_cut']:,}")
    print(f"  ─ appendix stamps    : {grand['appendix_stamps']:,}")
    print(f"  ─ table stamps       : {grand['table_stamps']:,}")
    print(f"  ─ preface stamps     : {grand['preface_stamps']:,}")
    print(f"  ─ pure formulas      : {grand['pure_formula']:,}")
    print(f"\n  Output: {BASE_OUT}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
