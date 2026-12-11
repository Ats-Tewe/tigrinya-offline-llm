"""
Finalize TGHAT: Raw -> Training-Ready JSONL
=====================================================================
Takes the raw scraped TGHAT corpus (data/raw/websites/tghat_tigrinya/
articles.jsonl) -- already Amharic-filtered at scrape time -- and
produces a properly chunked, deduplicated training-ready file, matching
the conventions used for BBC/ERIPM.

CONFIRMED BY DIRECTLY READING THE RAW FILE: a real contamination
pattern exists in the Wayback-archived portion. TGHAT's archive
discovery never filtered out non-article listing/category/pagination
URLs (unlike TV TBS/ERIPM, which already had this denylist) -- this
has been fixed in `clean_amharic_ocr` for future runs, but the ALREADY-SCRAPED
data still contains some contaminated records: listing pages that got
saved as if they were single articles, mixing preview snippets from
MULTIPLE different posts together, including large blocks of English
text interspersed with genuine Tigrinya.

TWO-LAYER FIX for the existing data:
  1. URL-pattern exclusion: any record whose URL matches a known
     non-article pattern (page/N, /category/, /tag/, /author/,
     /uncategorized/) is excluded entirely -- confirmed real example
     found directly: a '.../uncategorized/page/4' record.
  2. CHUNK-LEVEL Ethiopic re-check: is_mostly_ethiopic() was
     previously only checked once at the WHOLE-ARTICLE level during
     scraping, which a long mixed-language record could still pass on
     average even while containing substantial pure-English sections.
     Since chunking splits at sentence boundaries, re-applying the
     same check to each INDIVIDUAL CHUNK after chunking naturally
     separates out English-only chunks from Tigrinya-only chunks --
     verified directly against a simulated mixed-language pattern
     before deploying. Not perfect at very small chunk sizes, but
     reliable at the real 150-500 char production chunk size.

PIPELINE:
  1. Exclude non-article URL patterns
  2. Remove individually corrupted words
  3. Chunk at sentence boundaries (150-500 chars)
  4. Re-check is_mostly_ethiopic() per chunk (catches mixed-language contamination)
  5. Cross-article chunk-level deduplication
  6. Repetition safety-net check (5-gram)

Output:
  data/cleaned/final/tigrinya/TGHAT/tghat_training_ready.jsonl

Usage:
    python scripts/finalize_tghat.py
    python scripts/finalize_tghat.py --sample 50
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "websites" / "tghat_tigrinya" / "articles.jsonl"
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "TGHAT"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "tghat_training_ready.jsonl"
EXCLUDED_FILE = OUTPUT_DIR / "tghat_excluded_non_article.jsonl"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500

ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]")

NON_ARTICLE_URL_HINTS = (
    "/page/", "/category/", "/tag/", "/tags/", "/author/", "/uncategorized/",
    "/wp-admin/", "/wp-login/", "/feed/", "/wp-json/", "/search/",
)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_mostly_ethiopic(text: str, min_ratio: float = 0.3) -> bool:
    if not text or not text.strip():
        return False
    ethiopic_count = len(ETHIOPIC_RE.findall(text))
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return False
    return (ethiopic_count / non_space) >= min_ratio


def is_non_article_url(url: str) -> bool:
    lower = (url or "").lower()
    return any(hint in lower for hint in NON_ARTICLE_URL_HINTS)


def remove_corrupted_words(text: str) -> str:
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


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Finalize TGHAT raw corpus for training")
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N articles, for a quick dry-run check")
    args = parser.parse_args()

    if not RAW_FILE.exists():
        print(f"[ERROR] Raw file not found: {RAW_FILE}")
        return

    seen_chunk_hashes = set()
    total_articles = 0
    excluded_non_article = 0
    total_chunks = 0
    corruption_fixed_count = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    mixed_language_chunks_dropped = 0

    with open(RAW_FILE, encoding="utf-8") as infile, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as outfile, \
         open(EXCLUDED_FILE, "w", encoding="utf-8") as excluded_file:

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
            if is_non_article_url(url):
                excluded_non_article += 1
                excluded_file.write(json.dumps(article, ensure_ascii=False) + "\n")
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
                if not is_mostly_ethiopic(chunk):
                    mixed_language_chunks_dropped += 1
                    continue
                if is_repetitive(chunk):
                    repetitive_chunks += 1
                    continue
                h = content_hash(chunk)
                if h in seen_chunk_hashes:
                    duplicate_chunks += 1
                    continue
                seen_chunk_hashes.add(h)

                record = {
                    "text": chunk,
                    "source": f"tghat_tigrinya:{url}",
                    "date": article.get("date", ""),
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

            if total_articles % 500 == 0:
                print(f"  {total_articles:,} articles processed, {total_chunks:,} chunks so far...")

    print(f"\nDone.")
    print(f"  Articles processed: {total_articles:,}")
    print(f"  Non-article URLs excluded (listing/category/pagination pages): {excluded_non_article:,}")
    print(f"  Articles with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Training-ready chunks written: {total_chunks:,}")
    print(f"  Mixed-language chunks dropped (chunk-level Ethiopic re-check): {mixed_language_chunks_dropped:,}")
    print(f"  Cross-article duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Excluded non-article records: {EXCLUDED_FILE}")


if __name__ == "__main__":
    main()
