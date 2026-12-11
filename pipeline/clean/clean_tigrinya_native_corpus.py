"""
Clean the Tigrinya Native Corpus: HPLT, MasakhaNEWS, GLOCR (unsegmented),
and Wikipedia -- for LLM training readiness.
=====================================================================
Built from direct inspection of real samples from all four sources
(2026-07-26), not assumed. Findings that drove this design:

  - A `\ufffd` (Unicode replacement character) corruption pattern shows
    up in ALL FOUR sources independently -- confirmed via real samples
    from each. This character means the ORIGINAL BYTE could not be
    decoded at all; the information is genuinely, permanently lost at
    the source, not recoverable by any cleverness. Words containing it
    are stripped (small, localized loss if rare); records where it's
    dense are excluded entirely (see FFFD_DENSITY_EXCLUDE_THRESHOLD).

  - Wikipedia's dump includes non-article pages (e.g. the raw HTML
    wrapper markup of the "Main Page" special page leaked through as
    if it were article text) -- detected and excluded via a simple
    HTML-tag heuristic.

  - GLOCR's "unsegmented" full-page scans carry real newspaper
    structural noise distinct from body prose:
      * A masthead metadata line at the top of every page (issue
        number, date, page count, price) -- formulaic, detected via
        co-occurring marker words for issue-number, "pages", "price",
        and the currency name, all verified against real sample text
        (see MASTHEAD_MARKERS below for the actual escapes used).
      * Decorative title-graphic text OCR'd letter-by-letter -- runs of
        many consecutive very-short (1-3 char) lines. These aren't
        real running text (the original was a stylized masthead
        graphic, not prose meant to be read character-by-character),
        so they're stripped rather than reflowed.
      * An editorial credits/footer block repeating on every page
        (editor name, phone/fax numbers, PO box) -- detected via
        co-occurring marker words for "chief editor", a phone-number
        marker, and "fax" (see FOOTER_MARKERS below).

  - MasakhaNEWS and most HPLT records were already clean, real,
    professionally-written prose in the samples checked -- these get
    the universal FFFD/dedup treatment and not much else.

NON-DESTRUCTIVE: writes to a new *_cleaned.jsonl per source; originals
untouched. This is a first structural pass, not a claim of perfection --
sample the output afterward the same way the input was sampled here.

Usage:
    python scripts/clean_tigrinya_native_corpus.py
"""

import json
import re
import hashlib
from pathlib import Path

ROOT = Path(__file__).parent.parent
BASE_DIR = ROOT / "data" / "Downloaded Datasets" / "Tigrinya_Native_Corpus"

SOURCES = {
    "hplt": BASE_DIR / "hplt" / "hplt_tigrinya.jsonl",
    "masakhanews": BASE_DIR / "masakhanews" / "masakhanews_tigrinya.jsonl",
    "glocr_unsegmented": BASE_DIR / "glocr" / "glocr_unsegmented.jsonl",
    "wikipedia": BASE_DIR / "wikipedia" / "wikipedia_tigrinya.jsonl",
}

FFFD = "\ufffd"
FFFD_DENSITY_EXCLUDE_THRESHOLD = 0.005  # >0.5% of characters being FFFD -> exclude whole record

MASTHEAD_MARKERS = ["\u1241.", "\u1308\u133b\u1275", "\u12cb\u130b", "\u1293\u1255\u134b"]  # issue-no, "pages", "price", "Nakfa" -- verified against real sample text, not hand-typed from memory
FOOTER_MARKERS = ["\u12cb\u1293 \u12a3\u1230\u1293\u12f3\u12a2", "\u124d.\u1235", "\u134b\u12ad\u1235"]  # "chief editor", phone-no marker, "fax" -- verified against real sample text, not hand-typed from memory

HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,30}>")


def load_jsonl(path):
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def strip_fffd_words(text):
    """Remove individual words containing the replacement character,
    rather than the whole record, when it's rare (a handful of
    localized losses in an otherwise-good document)."""
    tokens = text.split()
    kept = [t for t in tokens if FFFD not in t]
    return " ".join(kept)


def fffd_density(text):
    if not text:
        return 0.0
    return text.count(FFFD) / len(text)


def is_non_article_wikipedia(text):
    return bool(HTML_TAG_RE.search(text))


def clean_glocr_unsegmented(text):
    lines = text.split("\n")
    cleaned_lines = []

    # Strip masthead metadata: the first few lines of a page scan often
    # contain the issue-info line -- drop lines that hit 2+ of the
    # marker phrases, only near the top (first 5 lines) to avoid
    # accidentally stripping a real sentence deep in the article that
    # happens to mention a price or page number.
    for i, line in enumerate(lines):
        if i < 5:
            hits = sum(1 for m in MASTHEAD_MARKERS if m in line)
            if hits >= 2:
                continue
        cleaned_lines.append(line)
    lines = cleaned_lines

    # Strip editorial footer block: once a footer-marker line is seen,
    # drop everything from there to the end (this block is always at
    # the bottom of a page and never valid to keep partial).
    footer_start = None
    for i, line in enumerate(lines):
        hits = sum(1 for m in FOOTER_MARKERS if m in line)
        if hits >= 2:
            footer_start = i
            break
    if footer_start is not None:
        lines = lines[:footer_start]

    # Strip decorative-title-graphic garbage: runs of 3+ consecutive
    # lines each 1-3 characters long are almost certainly OCR reading a
    # stylized graphic letter-by-letter, not real prose -- confirmed via
    # direct sample inspection, not assumed.
    result_lines = []
    i = 0
    while i < len(lines):
        run_start = i
        while i < len(lines) and 1 <= len(lines[i].strip()) <= 3:
            i += 1
        run_length = i - run_start
        if run_length >= 3:
            continue  # drop the whole short-line run
        else:
            for j in range(run_start, i if i > run_start else run_start + 1):
                if j < len(lines):
                    result_lines.append(lines[j])
            if i == run_start:
                i += 1

    return "\n".join(result_lines).strip()


def content_hash(text):
    return hashlib.md5(re.sub(r"\s+", " ", text).strip().encode("utf-8", errors="ignore")).hexdigest()


def process_source(name, path):
    print(f"=== {name} ===")
    records = load_jsonl(path)
    print(f"  Loaded {len(records):,} records")

    out_path = path.parent / f"{path.stem}_cleaned.jsonl"
    seen_hashes = set()
    written = 0
    excluded_fffd_dense = 0
    excluded_non_article = 0
    fffd_words_stripped_records = 0

    with open(out_path, "w", encoding="utf-8") as out_f:
        for rec in records:
            text = rec.get("text", "")
            if not text or not text.strip():
                continue

            if name == "wikipedia" and is_non_article_wikipedia(text):
                excluded_non_article += 1
                continue

            if name == "glocr_unsegmented":
                text = clean_glocr_unsegmented(text)

            density = fffd_density(text)
            if density > FFFD_DENSITY_EXCLUDE_THRESHOLD:
                excluded_fffd_dense += 1
                continue
            if FFFD in text:
                text = strip_fffd_words(text)
                fffd_words_stripped_records += 1

            if not text.strip() or len(text.strip()) < 20:
                continue

            h = content_hash(text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            rec_out = dict(rec)
            rec_out["text"] = text
            out_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            written += 1

    print(f"  Excluded (non-article, Wikipedia only): {excluded_non_article:,}")
    print(f"  Excluded (dense FFFD corruption): {excluded_fffd_dense:,}")
    print(f"  Records with some FFFD words stripped: {fffd_words_stripped_records:,}")
    print(f"  Written (after dedup): {written:,} -> {out_path}\n")
    return written, out_path.stat().st_size if out_path.exists() else 0


def main():
    total_written = 0
    total_bytes = 0
    for name, path in SOURCES.items():
        written, size = process_source(name, path)
        total_written += written
        total_bytes += size

    print("=== Combined summary ===")
    print(f"  Total records: {total_written:,}")
    print(f"  Total size: {total_bytes/1e6:.2f} MB ({total_bytes/1e9:.3f} GB)")
    print("\n  This is a first structural pass -- sample and read the *_cleaned.jsonl")
    print("  files directly before treating them as fully training-ready, same")
    print("  discipline used for every other source this session.")


if __name__ == "__main__":
    main()
