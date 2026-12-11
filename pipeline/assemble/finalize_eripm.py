"""
Finalize ERIPM Tigrinya: Raw -> Training-Ready JSONL
=====================================================================
Takes the raw scraped ERIPM corpus (data/raw/websites/eripm_tigrinya/
articles.jsonl) and produces a properly cleaned, chunked, deduplicated
file ready for training, matching the same conventions used for BBC
Tigrinya/TV TBS and Chilot Laws. Kept as its own separate output file
(unlike TV TBS, which was small enough to merge into BBC's file) --
ERIPM's raw corpus is a substantial ~2MB, a real independent source in
its own right.

FIXES FOUND BY DIRECTLY READING THE ACTUAL FILE:

1. THE HOMEPAGE ITSELF WAS SCRAPED AS A FAKE "ARTICLE" via the
   Wayback archive path. URL 'https://eripm.org' (the bare homepage),
   title 'Meet the Team', but the actual extracted text was about an
   unrelated topic (a cycling race) -- a title/content mismatch caused
   by the homepage snapshot's h1 not matching its visible content at
   archive time. Same class of bug as TV TBS's homepage leak, except
   via the Wayback path (which wasn't protected before). Excluded
   entirely -- not cleaned, since it isn't a real dedicated article.

2. ENCODING CORRUPTION (U+FFFD replacement characters) confirmed
   present in most real articles read directly, e.g.
   'ዝኽእ\\ufffd\\ufffd' -- same fix as elsewhere: remove the individual
   corrupted word, keep the rest of the sentence (these are long,
   valuable real news articles).

3. NO SITE-SPECIFIC BOILERPLATE PATTERN was found in the reviewed
   sample (unlike TV TBS's WordPress comment form or BBC's widget
   labels) -- ERIPM's articles end cleanly with real content. Still
   applies the general safety-net checks (repetition, table-garbage)
   in case any exists elsewhere in the corpus not covered by the
   sample reviewed.

PIPELINE:
  1. Exclude non-article records (bare homepage URL, any protocol/www variant)
  2. Remove individually corrupted words (not whole articles)
  3. Chunk at Ge'ez sentence boundaries (150-500 chars)
  4. Cross-article deduplication
  5. Repetition + numeric-table-garbage safety-net checks (proven
     detectors reused from Chilot Laws, applied defensively)

SAFETY: reads from data/raw/ (untouched), writes to data/cleaned/final/.

Output:
  data/cleaned/final/tigrinya/ERIPM/eripm_tigrinya_training_ready.jsonl

Usage:
    python scripts/finalize_eripm.py
    python scripts/finalize_eripm.py --sample 20
"""

import sys
import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "websites" / "eripm_tigrinya" / "articles.jsonl"
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "ERIPM"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "eripm_tigrinya_training_ready.jsonl"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def bare_domain_form(url: str) -> str:
    u = (url or "").strip().rstrip("/").lower()
    u = re.sub(r'^https?://', '', u)
    u = re.sub(r'^www\.', '', u)
    return u


def remove_corrupted_words(text: str) -> str:
    """Drops only individual token(s) containing U+FFFD, keeping the
    rest of the sentence -- same approach proven on Chilot Laws/BBC."""
    tokens = text.split()
    kept = [t for t in tokens if '\ufffd' not in t]
    return " ".join(kept)


def chunk_long_text(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    sentences = re.split(r'(?<=[.!?።])\s+', text)
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) > max_chars and current:
            if len(current) >= min_chars:
                chunks.append(current.strip())
            current = sent
        else:
            current = (current + " " + sent).strip()
    if len(current) >= min_chars:
        chunks.append(current.strip())
    return chunks


def is_repetitive(text: str, threshold: float = 0.25) -> bool:
    words = text.split()
    if len(words) < 10:
        return False
    five_grams = [" ".join(words[i:i + 5]) for i in range(len(words) - 5)]
    if not five_grams:
        return False
    counts = Counter(five_grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return (repeated / len(five_grams)) > threshold


def is_numeric_table_garbage(text: str, threshold: float = 0.15, min_length: int = 80) -> bool:
    """Same detector proven on Chilot Laws volume 10, applied here
    defensively as a general safety net."""
    stripped = text.strip()
    non_space = stripped.replace(" ", "")
    if len(non_space) < min_length:
        return False
    digit_count = sum(1 for c in non_space if c.isdigit())
    symbol_count = sum(1 for c in non_space if c in "|[]{}=~^_<>()/\\.")
    total = len(non_space)
    return (digit_count + symbol_count) / total >= threshold


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Finalize ERIPM raw corpus for training")
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N articles, for a quick dry-run check")
    args = parser.parse_args()

    if not RAW_FILE.exists():
        print(f"[ERROR] Raw file not found: {RAW_FILE}")
        return

    seen_chunk_hashes = set()
    total_articles = 0
    total_chunks = 0
    corruption_fixed_count = 0
    excluded_homepage = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    table_garbage_chunks = 0

    with open(RAW_FILE, encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        for line in infile:
            line = line.strip()
            if not line:
                continue
            if args.sample and total_articles >= args.sample:
                break

            try:
                article = json.loads(line)
            except Exception:
                continue

            url = article.get("url", "")
            if bare_domain_form(url) == "eripm.org":
                excluded_homepage += 1
                continue

            total_articles += 1
            cleaned = clean_text(article.get("text", ""))

            if '\ufffd' in cleaned:
                fixed = remove_corrupted_words(cleaned)
                if fixed != cleaned:
                    corruption_fixed_count += 1
                cleaned = fixed

            chunks = chunk_long_text(cleaned)
            for chunk in chunks:
                if is_repetitive(chunk):
                    repetitive_chunks += 1
                    continue
                if is_numeric_table_garbage(chunk):
                    table_garbage_chunks += 1
                    continue
                h = content_hash(chunk)
                if h in seen_chunk_hashes:
                    duplicate_chunks += 1
                    continue
                seen_chunk_hashes.add(h)

                record = {
                    "text": chunk,
                    "source": f"eripm_tigrinya:{url}",
                    "date": article.get("date", ""),
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

            if total_articles % 500 == 0:
                print(f"  {total_articles:,} articles processed, {total_chunks:,} chunks so far...")

    print(f"\nDone.")
    print(f"  Articles processed: {total_articles:,}")
    print(f"  Homepage/non-article records excluded: {excluded_homepage:,}")
    print(f"  Articles with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Training-ready chunks written: {total_chunks:,}")
    print(f"  Cross-article duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Numeric/table-garbage chunks removed: {table_garbage_chunks:,}")
    print(f"  Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
