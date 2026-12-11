"""
Clean OpenStax PDF-Extracted Text Files
=========================================
Non-destructive cleanup pass for the OpenStax corpus: raw PDF-extracted
.txt files are left untouched in their original folders; cleaned
versions are written to a parallel OpenStax_cleaned/ tree. If anything
here needs revisiting, the raw text is still there.

WHAT THIS SCRIPT FIXES (mechanical, high-confidence):
  1. Front matter: title page, publisher address, full licensing
     boilerplate, donor/foundation list, donation appeal, and the
     dotted-leader Table of Contents -- all stripped up to where real
     content (Preface / Chapter 1) begins.
  2. Back matter: alphabetical Index and Answer Key sections, stripped
     from wherever they're detected near the end of the file.
  3. Repeated per-page self-attribution lines that OpenStax's license
     requires on every page (confirmed two template variants: "Access
     for free at openstax.org" and "This OpenStax book is available
     for free at http://cnx.org/content/...") -- these interrupt
     paragraphs mid-sentence throughout the body and are stripped
     wherever they occur, not just at the start/end.

WHAT THIS SCRIPT DOES *NOT* ATTEMPT:
  - Word-internal spacing corruption (e.g. "Fun ctions" for
    "Functions") found in some PDFs. Investigation showed this has no
    single consistent split-point rule, so a mechanical regex fix
    isn't reliable, and dictionary-based resegmentation risks silent
    wrong-word substitution on technical/math vocabulary -- worse
    than the visible corruption itself for a translation-source
    corpus. Instead, this script SCORES every file for this kind of
    corruption (see corruption_score below) so affected books can be
    identified and a decision made per-book, rather than guessing.
  - Generic running headers/footers beyond the two confirmed
    attribution-line templates above (e.g. bare "CHAPTER 3 | Title 42"
    style lines). These exist but are lower-volume noise than the
    per-page attribution line, and pattern-matching them reliably
    across every book's differing template risks false positives on
    real content. Left as a residual, lower-priority follow-up.

CORRUPTION SCORE:
Heuristic proxy for word-spacing corruption: fraction of 1-3 letter
alphabetic tokens that are NOT common short English words (a, is, of,
to, ...). Corrupted PDFs produce many short fragments like "s", "en",
"tion" split off from longer words; clean text has a low baseline rate
from genuine short words. This is a RELATIVE signal for comparing
files, not an absolute quality measure -- use it to rank/flag, not as
a pass/fail cutoff on its own.

Usage:
    python scripts/clean_openstax_text.py
"""

import re
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "OpenStax"
OUT_DIR = ROOT / "data" / "Downloaded Datasets" / "English_Source_For_Translation" / "OpenStax_cleaned"
REPORT_PATH = OUT_DIR / "cleaning_report.jsonl"

# --- Repeated per-page attribution line patterns (confirmed templates) ---
ATTRIBUTION_PATTERNS = [
    re.compile(r"^\s*Access for free at openstax\.org\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*This OpenStax book is available for free at https?://cnx\.org/content/\S+\s*$", re.IGNORECASE),
    re.compile(r"^\s*Download for free at https?://openstax\.org/\S+\.?\s*$", re.IGNORECASE),
    # Generic catch-all: short lines that are clearly the self-referential
    # attribution nag rather than real content citing OpenStax.
    re.compile(r"^.{0,120}\b(openstax\.org|cnx\.org)\b.{0,60}\bfree\b.{0,60}$", re.IGNORECASE),
]

FRONT_MATTER_MARKERS = [
    "Foundation Support",
    "I like free textbooks",
    "openstax.org/give",
    "Bill and Stephanie Sick Fund",
    "Calvin K. Kazanjian",
]

BACK_MATTER_HEADING_RE = re.compile(r"^\s*(Index|INDEX|Answer Key|ANSWER KEY)\s*$")

SHORT_WORD_WHITELIST = {
    "a", "i", "is", "it", "in", "on", "at", "to", "of", "or", "an", "as", "if",
    "be", "we", "he", "do", "no", "so", "up", "us", "my", "am", "by", "go",
    "me", "ex", "ok", "vs", "re", "ad", "id", "us", "hi", "oh", "um", "ah",
    "yo", "the", "and", "for", "you", "not", "but", "are", "was", "his",
    "her", "its", "our", "out", "who", "how", "why", "one", "two", "may",
    "can", "all", "any", "new", "use", "yes",
}
WORD_RE = re.compile(r"[A-Za-z]+")


def strip_attribution_lines(text):
    lines = text.split("\n")
    kept = []
    stripped_count = 0
    for line in lines:
        if any(p.match(line.strip()) for p in ATTRIBUTION_PATTERNS):
            stripped_count += 1
            continue
        kept.append(line)
    return "\n".join(kept), stripped_count


def trim_front_matter(text):
    search_zone_end = min(len(text), 30000)
    search_zone = text[:search_zone_end]

    marker_pos = -1
    for marker in FRONT_MATTER_MARKERS:
        idx = search_zone.rfind(marker)
        if idx > marker_pos:
            marker_pos = idx
    if marker_pos == -1:
        # No marker found -- conservative fallback, flag for review.
        return text, "fallback_no_marker"

    after_marker = text[marker_pos:]
    # Look for "Preface" as a heading after the marker. Relaxed
    # (2026-07-23 fix) to also match headings like "Preface and
    # Foreword" -- the original exact-line match missed this variant
    # and fell through to a much less reliable fallback, causing a
    # catastrophic over-trim on at least one book.
    preface_match = re.search(r"\n[ \t]*Preface\b[^\n]{0,60}\n", after_marker, re.IGNORECASE)
    if preface_match:
        cut_point = marker_pos + preface_match.start() + 1
        return text[cut_point:], "cut_at_preface"

    # Fall back to first "Chapter 1" heading after the marker.
    ch1_match = re.search(r"\n\s*(Chapter|CHAPTER)\s+1\b", after_marker)
    if ch1_match:
        cut_point = marker_pos + ch1_match.start() + 1
        return text[cut_point:], "cut_at_chapter1"

    return text, "fallback_marker_no_content_start"


def trim_back_matter(text):
    tail_zone_start = int(len(text) * 0.70)
    tail_zone = text[tail_zone_start:]
    lines = tail_zone.split("\n")
    for i, line in enumerate(lines):
        if BACK_MATTER_HEADING_RE.match(line.strip()):
            # Reconstruct absolute cut position
            cut_point = tail_zone_start + sum(len(l) + 1 for l in lines[:i])
            return text[:cut_point], "cut_found"
    return text, "none_found"


def corruption_score(text):
    words = WORD_RE.findall(text)
    if not words:
        return 0.0, 0
    short = [w for w in words if 1 <= len(w) <= 3]
    suspicious = [w for w in short if w.lower() not in SHORT_WORD_WHITELIST]
    return len(suspicious) / len(words), len(words)


def clean_file(path, rel_path):
    raw = path.read_text(encoding="utf-8", errors="replace")
    original_len = len(raw)

    trimmed_front, front_method = trim_front_matter(raw)
    trimmed_both, back_method = trim_back_matter(trimmed_front)
    cleaned, attribution_lines_stripped = strip_attribution_lines(trimmed_both)

    score, word_count = corruption_score(cleaned)

    out_path = OUT_DIR / rel_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cleaned, encoding="utf-8")

    pct_removed = 100 * (1 - len(cleaned) / max(original_len, 1))
    # Safety net (2026-07-23): a well-formed OpenStax book should never
    # lose more than ~30% to front/back-matter trimming. Anything past
    # that means a marker was matched in the wrong place (as happened
    # with the Chapter-1 fallback bug) -- flag it instead of silently
    # shipping a near-empty file.
    suspicious_overtrim = pct_removed > 30

    return {
        "file": str(rel_path),
        "original_chars": original_len,
        "cleaned_chars": len(cleaned),
        "pct_removed": round(pct_removed, 1),
        "front_matter_method": front_method,
        "back_matter_method": back_method,
        "attribution_lines_stripped": attribution_lines_stripped,
        "word_count": word_count,
        "corruption_score": round(score, 5),
        "suspicious_overtrim": suspicious_overtrim,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for path in sorted(SRC_DIR.rglob("*.txt")):
        rel_path = path.relative_to(SRC_DIR)
        if str(rel_path).startswith("_raw_pdfs"):
            continue
        print(f"Cleaning {rel_path} ...")
        report = clean_file(path, rel_path)
        reports.append(report)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        for r in reports:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{len(reports)} files cleaned. Report: {REPORT_PATH}\n")

    overtrimmed = [r for r in reports if r["suspicious_overtrim"]]
    if overtrimmed:
        print("!!! SUSPICIOUS OVER-TRIM (>30% removed) -- check these before trusting the output !!!")
        for r in overtrimmed:
            print(f"  {r['pct_removed']}% removed  {r['file']}")
        print()

    print("=== Ranked by corruption_score (highest first) ===")
    for r in sorted(reports, key=lambda x: -x["corruption_score"])[:15]:
        print(f"  {r['corruption_score']:.4f}  {r['file']}")

    print("\n=== Front-matter trim method breakdown ===")
    methods = {}
    for r in reports:
        methods[r["front_matter_method"]] = methods.get(r["front_matter_method"], 0) + 1
    for k, v in methods.items():
        print(f"  {k}: {v}")

    print("\n=== Back-matter trim method breakdown ===")
    methods = {}
    for r in reports:
        methods[r["back_matter_method"]] = methods.get(r["back_matter_method"], 0) + 1
    for k, v in methods.items():
        print(f"  {k}: {v}")

    total_original = sum(r["original_chars"] for r in reports)
    total_cleaned = sum(r["cleaned_chars"] for r in reports)
    print(f"\nTotal size: {total_original/1e6:.2f} MB -> {total_cleaned/1e6:.2f} MB "
          f"({100*(1-total_cleaned/max(total_original,1)):.1f}% removed)")


if __name__ == "__main__":
    main()
