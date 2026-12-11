"""
Clean English-language news articles for translation into Tigrinya.

Sources processed:
  AlJazeera   (4 000 files, ~13.7 MB)  news + podcast content
  AP_News     (4 000 files, ~12.3 MB)  wire news  — ~800 junk files filtered
  BBC_News    (  865 files,  ~2.8 MB)  news
  CNN         (  124 files,  ~0.6 MB)  news + opinion
  DW_English  (  152 files,  ~0.8 MB)  international news
  Guardian    (  279 files,  ~1.7 MB)  long-form journalism
  UN_News     (   63 files,  ~0.2 MB)  UN briefs
  WHO         (   61 files,  ~0.2 MB)  health reports

Skipped (non-text content):
  Taiwan_Gov  — CSS stylesheet scraped by mistake
  WorldBank   — feedback-survey page

Empty folders (nothing to clean):
  France24, IMF, Reuters, UNHCR, VOA_English, WEF

Output:
  data/cleaned/english/english_news_cleaned.jsonl   — one JSON record per article
  data/cleaned/english/cleaning_report.json         — per-source statistics

Record schema:
  { "text": "...", "source": "<Source>:<filename>", "word_count": N, "lang": "en" }

Usage:
  python scripts/clean_english_news.py              # full run
  python scripts/clean_english_news.py --sample 20  # 20 files per source (test)
  python scripts/clean_english_news.py --sample 20 --show-excerpts
"""

import re
import json
import argparse
from pathlib import Path
from collections import defaultdict

ROOT     = Path(__file__).parent.parent
RAW_DIR  = ROOT / "data" / "raw" / "english"
OUT_DIR  = ROOT / "data" / "cleaned" / "english"
OUT_FILE = OUT_DIR / "english_news_cleaned.jsonl"
REPORT_FILE = OUT_DIR / "cleaning_report.json"

SOURCES = ["AlJazeera", "AP_News", "BBC_News", "CNN", "DW_English", "Guardian", "UN_News", "WHO"]

MIN_WORDS    = 80    # discard articles shorter than this
MIN_EN_RATIO = 0.70  # discard if fewer than 70 % of non-whitespace chars are ASCII letters


# ─────────────────────────────────────────────
#  Universal helpers
# ─────────────────────────────────────────────

def normalize(text: str) -> str:
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def strip_duplicate_title(lines: list[str]) -> list[str]:
    """
    All scraped sources repeat the article title after a blank line,
    and AP_News sometimes repeats it twice.  Some sources (AlJazeera
    podcasts) insert a category label between title and its repeat.

    Strategy: look for the last exact title match in the first 10 lines.
    Keep: line[0] (title) + one blank line + everything after the last match.
    """
    if not lines:
        return lines
    title = lines[0].strip()
    if not title:
        return lines

    last_dup = -1
    for i in range(1, min(10, len(lines))):
        if lines[i].strip() == title:
            last_dup = i

    if last_dup == -1:
        return lines

    return [lines[0], ''] + lines[last_dup + 1:]


def strip_date_metadata(lines: list[str]) -> list[str]:
    """Remove 'Published On [date]' lines (AlJazeera)."""
    _DATE_RE = re.compile(r'^Published\s+On\s+\d', re.IGNORECASE)
    return [ln for ln in lines if not _DATE_RE.match(ln.strip())]


def word_count(text: str) -> int:
    return len(re.findall(r'\b[a-zA-Z]{2,}\b', text))


def english_ratio(text: str) -> float:
    non_ws = re.sub(r'\s', '', text)
    if not non_ws:
        return 0.0
    return sum(1 for c in non_ws if c.isalpha() and ord(c) < 128) / len(non_ws)


# ─────────────────────────────────────────────
#  Source-specific cleaners
# ─────────────────────────────────────────────

# ── AlJazeera ──────────────────────────────

# Navigation block injected mid-article: "list of 4 items- list 1 of 4[title]"
_AJ_LIST_START_RE  = re.compile(r'^list\s+of\s+\d+\s+items?', re.IGNORECASE)
_AJ_LIST_ITEM_RE   = re.compile(r'^-\s*list\s+\d+\s+of\s+\d+', re.IGNORECASE)
# Social media / podcast handles at end: "@AJEPodcasts on Twitter, ..."
_AJ_SOCIAL_RE      = re.compile(r'^@\w[\w.]+\s+on\s+(?:Twitter|Facebook|Instagram|YouTube|Threads)', re.IGNORECASE)
# Production credits (podcast episodes)
_AJ_CREDIT_RE      = re.compile(
    r'^(?:This\s+episode\s+was\s+produced|Our\s+sound\s+designer|Our\s+lead\s+of|'
    r'Alexandra\s+Locke\s+is|Ney\s+Alvarez\s+is)',
    re.IGNORECASE,
)


def clean_aljazeera(lines: list[str]) -> list[str]:
    result = []
    in_list = False
    for ln in lines:
        s = ln.strip()
        if _AJ_LIST_START_RE.match(s):
            in_list = True
            continue
        if in_list:
            if _AJ_LIST_ITEM_RE.match(s):
                continue
            in_list = False          # first non-list-item line ends the block
        if _AJ_SOCIAL_RE.match(s):
            continue
        if _AJ_CREDIT_RE.match(s):
            continue
        result.append(ln)
    return result


# ── AP_News ────────────────────────────────

_AP_LOTTERY_RE     = re.compile(r'winning numbers|lottery results|jackpot\.com', re.IGNORECASE)
_AP_SCORES_RE      = re.compile(r'^\*+\s*Open\s*\*', re.IGNORECASE)  # commodity tables
_AP_WIRE_BOILER_RE = re.compile(
    r'^(?:For more (?:lottery|weather|results)|'
    r'The Associated Press is an independent global news organization)',
    re.IGNORECASE,
)


def is_ap_junk(text: str) -> bool:
    return bool(_AP_LOTTERY_RE.search(text) or _AP_SCORES_RE.search(text))


def clean_ap_news(lines: list[str]) -> list[str]:
    return [ln for ln in lines if not _AP_WIRE_BOILER_RE.match(ln.strip())]


# ── BBC_News ───────────────────────────────

_BBC_FOOTER_RE = re.compile(
    r'^(?:Follow BBC|Listen to highlights from|Download the BBC News app)',
    re.IGNORECASE,
)


def clean_bbc(lines: list[str]) -> list[str]:
    return [ln for ln in lines if not _BBC_FOOTER_RE.match(ln.strip())]


# ── CNN ────────────────────────────────────

def clean_cnn(lines: list[str]) -> list[str]:
    """Strip '| CNN' appended to the article title."""
    if lines:
        lines[0] = re.sub(r'\s*\|\s*CNN\s*$', '', lines[0], flags=re.IGNORECASE)
    return lines


# ── DW_English ─────────────────────────────

_DW_EDITED_RE      = re.compile(r'^Edited\s+by\s*:', re.IGNORECASE)
# DW fuses the scraped date with the first sentence:
# "July 6, 2026Quasars emit..." or "June 26, 2026Bayer is..."
_DW_DATE_FUSED_RE  = re.compile(
    r'^(?:January|February|March|April|May|June|July|August|September|'
    r'October|November|December)\s+\d{1,2},?\s+\d{4}(?=[A-Z])',
)


def clean_dw(lines: list[str]) -> list[str]:
    result = []
    for ln in lines:
        s = ln.strip()
        if _DW_EDITED_RE.match(s):
            continue
        # Fix date fused to sentence: strip the leading date fragment
        fixed = _DW_DATE_FUSED_RE.sub('', ln)
        result.append(fixed)
    return result


# ── WHO ────────────────────────────────────

_WHO_REGISTER_RE = re.compile(r'^For additional details and to register', re.IGNORECASE)
_WHO_WEBINAR_RE  = re.compile(r'^Experts from WHO will present these findings', re.IGNORECASE)


def clean_who(lines: list[str]) -> list[str]:
    """Trim trailing webinar / registration lines."""
    i = len(lines)
    while i > 0:
        s = lines[i - 1].strip()
        if not s or _WHO_REGISTER_RE.match(s) or _WHO_WEBINAR_RE.match(s):
            i -= 1
        else:
            break
    return lines[:i]


# ─────────────────────────────────────────────
#  Dispatch table
# ─────────────────────────────────────────────

_SOURCE_CLEANERS = {
    "AlJazeera":  clean_aljazeera,
    "AP_News":    clean_ap_news,
    "BBC_News":   clean_bbc,
    "CNN":        clean_cnn,
    "DW_English": clean_dw,
    "Guardian":   None,
    "UN_News":    None,
    "WHO":        clean_who,
}


# ─────────────────────────────────────────────
#  Per-file pipeline
# ─────────────────────────────────────────────

def process_file(path: Path, source: str):
    """
    Returns (cleaned_text, reason_string).
    reason is "ok" on success, or a short explanation of why it was discarded.
    """
    try:
        raw = path.read_text(encoding='utf-8', errors='replace')
    except Exception as e:
        return None, f"read_error:{e}"

    # Source-level junk filter (before any text processing)
    if source == "AP_News" and is_ap_junk(raw):
        return None, "junk_content"

    text  = normalize(raw)
    lines = text.split('\n')

    # Universal cleaning
    lines = strip_duplicate_title(lines)
    lines = strip_date_metadata(lines)

    # Source-specific cleaning
    cleaner = _SOURCE_CLEANERS.get(source)
    if cleaner:
        lines = cleaner(lines)

    # Rejoin and re-normalize
    text = '\n'.join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()

    # Quality gates
    wc = word_count(text)
    if wc < MIN_WORDS:
        return None, f"too_short({wc}w)"

    er = english_ratio(text)
    if er < MIN_EN_RATIO:
        return None, f"low_english({er:.2f})"

    return text, "ok"


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def show_excerpt(label: str, text: str, chars: int = 400):
    snippet = text[:chars].rstrip()
    print(f"\n{'─'*55}  {label}\n{snippet}")
    if len(text) > chars:
        print(f"  … [{len(text):,} chars total]")
    # Also show last 200 chars
    if len(text) > chars + 200:
        print(f"  …TAIL: {repr(text[-200:])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample",        type=int,  metavar="N",
                        help="Process only first N files per source (for testing)")
    parser.add_argument("--show-excerpts", action="store_true",
                        help="Print before/after excerpts when --sample is used")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    grand_stats: dict[str, dict] = {}
    total_written = 0

    with open(OUT_FILE, 'w', encoding='utf-8') as out_f:
        for source in SOURCES:
            src_dir = RAW_DIR / source
            if not src_dir.is_dir():
                print(f"  SKIP {source} — folder not found")
                continue

            files = sorted(src_dir.glob("*.txt"))
            if args.sample:
                files = files[: args.sample]

            n_total   = len(files)
            n_written = 0
            n_words   = 0
            skip_tally: dict[str, int] = defaultdict(int)

            print(f"\n{'─'*60}")
            print(f"  {source}  ({n_total} files)")

            for path in files:
                if args.show_excerpts and args.sample:
                    raw = path.read_text(encoding='utf-8', errors='replace')
                    show_excerpt(f"BEFORE  {path.name}", raw)

                text, status = process_file(path, source)

                if text is None:
                    skip_tally[status] += 1
                    continue

                wc = word_count(text)
                record = {
                    "text":       text,
                    "source":     f"{source}:{path.name}",
                    "word_count": wc,
                    "lang":       "en",
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + '\n')
                n_written  += 1
                n_words    += wc
                total_written += 1

                if args.show_excerpts and args.sample:
                    show_excerpt(f"AFTER   {path.name}", text)

            grand_stats[source] = {
                "processed": n_total,
                "written":   n_written,
                "skipped":   dict(skip_tally),
                "words":     n_words,
            }

            print(f"  Written : {n_written:,} / {n_total:,}")
            print(f"  Words   : {n_words:,}")
            if skip_tally:
                for reason, cnt in sorted(skip_tally.items(), key=lambda x: -x[1]):
                    print(f"    skipped [{reason}]: {cnt}")

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Total articles: {total_written:,}")
    total_words = sum(v["words"] for v in grand_stats.values())
    print(f"Total words   : {total_words:,}")
    print(f"Output        : {OUT_FILE}")

    # Estimate size
    out_size_mb = OUT_FILE.stat().st_size / 1e6
    print(f"File size     : {out_size_mb:.1f} MB")

    REPORT_FILE.write_text(
        json.dumps(grand_stats, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    print(f"Report        : {REPORT_FILE}")


if __name__ == "__main__":
    main()
