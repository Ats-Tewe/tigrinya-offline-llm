"""
Finalize BBC Tigrinya + TV TBS: Raw -> Merged Training-Ready JSONL
=====================================================================
Takes the raw scraped BBC Tigrinya AND TV TBS corpora and produces ONE
merged, properly cleaned, chunked, deduplicated file ready for
training. Merged rather than kept separate since TV TBS's dataset is
small -- provenance is still fully preserved per-record via the
'source' field (e.g. 'bbc_tigrinya:<url>' vs 'tvtbs_tigrinya:<url>'),
so nothing is lost by combining them into one file.

FIXES FOUND BY DIRECTLY RE-READING THE ACTUAL CURRENT FILES:

BBC TIGRINYA:
1. THE EARLIER "MOST READ" WIDGET FIX WAS INCOMPLETE. The previous fix
   guessed the Tigrinya phrase (adapted from the confirmed Amharic
   phrase), but the REAL phrase appearing throughout the actual BBC
   Tigrinya corpus is different -- confirmed identical across multiple
   real articles read directly from the file.
2. A WHATSAPP CHANNEL PROMOTIONAL BLOCK was found, not previously
   handled -- a subscription promo appended to some articles.
3. ENCODING CORRUPTION (U+FFFD replacement characters) was found
   present throughout -- `clean_amharic_ocr` (the scraper) never had this check.

TV TBS:
4. THE HOMEPAGE ITSELF WAS SCRAPED AS A FAKE "ARTICLE". Its URL was a
   protocol/www variant that didn't match the exact homepage-exclusion
   string. Its "text" was a mashed-together news-ticker feed ending in
   a hashtag block repeated 12 times. Excluded entirely (not cleaned --
   it isn't a real article).
5. EVERY REAL ARTICLE ends with WordPress's default English comment-
   form template, confirmed identical across multiple records.
6. Same encoding corruption issue as BBC.

PIPELINE (per source, then merged):
  1. Strip source-specific boilerplate
  2. Exclude non-article records (TV TBS homepage)
  3. Remove individually corrupted words (not whole chunks)
  4. Chunk at Ge'ez sentence boundaries (150-500 chars)
  5. Cross-source, cross-article chunk-level deduplication (one shared
     hash set across BOTH sources, so identical/syndicated content
     between BBC and TV TBS is also caught)
  6. Final repetition check (5-gram)

SAFETY: reads from data/raw/ (untouched), writes to data/cleaned/final/.

Output:
  data/cleaned/final/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl
  (contains both bbc_tigrinya: and tvtbs_tigrinya: tagged records)

Usage:
    python scripts/finalize_bbc_tigrinya.py
    python scripts/finalize_bbc_tigrinya.py --sample 20
"""

import sys
import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
BBC_RAW_FILE = ROOT / "data" / "raw" / "websites" / "bbc_tigrinya" / "articles.jsonl"
TVTBS_RAW_FILE = ROOT / "data" / "raw" / "websites" / "tvtbs_tigrinya" / "articles.jsonl"
VOA_RAW_FILE = ROOT / "data" / "raw" / "websites" / "voa_tigrinya" / "articles.jsonl"
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "BBC_Tigrinya"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "bbc_tigrinya_training_ready.jsonl"
DIFF_SAMPLE_FILE = OUTPUT_DIR / "bbc_tigrinya_diff_sample.txt"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def bare_domain_form(url: str) -> str:
    """Strips protocol and 'www.' prefix for comparing URLs that
    should be treated as equivalent regardless of those variants."""
    u = (url or "").strip().rstrip("/").lower()
    u = re.sub(r'^https?://', '', u)
    u = re.sub(r'^www\.', '', u)
    return u


def strip_bbc_boilerplate(text: str) -> str:
    """Corrected version -- see module docstring for what changed and why."""
    text = re.sub(r"ምንጪ\s*ስእሊ,\s*[A-Za-z0-9/&.,'\-\s]*", "", text)
    text = re.sub(r"የፎቶው\s*ባለመብት,\s*[A-Za-z0-9/&.,'\-\s]*", "", text)
    text = re.sub(r"End of\s+ብብዝሒ\s+ዝተነበ", "", text)  # real confirmed phrase
    text = re.sub(r"End of\s+(?:ብዙ\s+የተነበቡ|ብዙሕ\s+ዝተነበበ(?:\s+ጽሑፍ)?)", "", text)
    text = re.sub(
        r"ብቐጥታ\s*ኣብ\s*ዋትስኣፕ\s*ንምርካብ\s*ነዚ\s*መላግቦ\s*ብምጥዋቕ\s*ኣባል\s*ቻነልና\s*ኵኑ!\s*"
        r"መዛዘሚ\s*መወዓውዒ\s*ዋትስኣፕ\s*ቻነል",
        "", text
    )
    text = re.sub(r"\u00a9\s*20\d\d.*$", "", text, flags=re.DOTALL)
    return clean_text(text)


def strip_tvtbs_boilerplate(text: str) -> str:
    """Strips WordPress's default English comment-form template,
    confirmed identical across multiple real TV TBS article records."""
    text = re.sub(
        r"Your email address will not be published\.\s*Required fields are marked\s*\*\s*"
        r"Comment\s*\*\s*Name\s*\*\s*Email\s*\*\s*Website\s*"
        r"Save my name, email, and website in this browser for the next time I comment\.\s*\u0394",
        "", text
    )
    text = re.sub(r"Post Comment\s*$", "", text)
    return clean_text(text)


def strip_voa_boilerplate(text: str) -> str:
    """Strips VOA's video-player fallback message. Already applied at
    scrape time in `clean_amharic_ocr` for new records, but reapplied here as a
    safety net for older VOA records saved BEFORE that scraper fix was
    added -- this merge script always reads from scratch, so it needs
    to handle both eras of raw data consistently."""
    text = re.sub(r"\s*No media source currently available\s*$", "", text)
    return clean_text(text)


def remove_corrupted_words(text: str) -> str:
    """Drops only individual token(s) containing U+FFFD, keeping the
    rest of the sentence -- same approach proven on Chilot Laws."""
    tokens = text.split()
    kept = [t for t in tokens if '\ufffd' not in t]
    return " ".join(kept)


def chunk_long_text(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    """Same proven Ge'ez sentence-boundary chunker used throughout
    this project."""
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


def process_source(raw_file, source_name, boilerplate_fn, outfile, seen_chunk_hashes,
                    diff_samples, stats, sample_limit=None, exclude_url_check=None):
    if not raw_file.exists():
        print(f"[SKIP] {raw_file} not found")
        return

    processed = 0
    with open(raw_file, encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            if sample_limit and processed >= sample_limit:
                break

            try:
                article = json.loads(line)
            except Exception:
                continue

            url = article.get("url", "")
            if exclude_url_check and exclude_url_check(url):
                stats["excluded_non_article"] += 1
                continue

            processed += 1
            stats["articles"] += 1
            original_text = article.get("text", "")

            cleaned = boilerplate_fn(original_text)
            if cleaned != clean_text(original_text):
                stats["boilerplate_stripped"] += 1
                if len(diff_samples) < 30:
                    diff_samples.append(f"[{source_name} BOILERPLATE STRIPPED] {url}\n"
                                         f"  BEFORE: ...{original_text[-150:]}\n"
                                         f"  AFTER:  ...{cleaned[-150:]}\n")

            if '\ufffd' in cleaned:
                fixed = remove_corrupted_words(cleaned)
                if fixed != cleaned:
                    stats["corruption_fixed"] += 1
                cleaned = fixed

            chunks = chunk_long_text(cleaned)
            for chunk in chunks:
                if is_repetitive(chunk):
                    stats["repetitive"] += 1
                    continue
                h = content_hash(chunk)
                if h in seen_chunk_hashes:
                    stats["duplicates"] += 1
                    continue
                seen_chunk_hashes.add(h)

                record = {
                    "text": chunk,
                    "source": f"{source_name}:{url}",
                    "date": article.get("date", ""),
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                stats["chunks"] += 1

            if stats["articles"] % 500 == 0:
                print(f"  {stats['articles']:,} articles processed, {stats['chunks']:,} chunks so far...")


def main():
    parser = argparse.ArgumentParser(description="Finalize and merge BBC Tigrinya + TV TBS + VOA for training")
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N articles PER SOURCE, for a quick dry-run check")
    args = parser.parse_args()

    seen_chunk_hashes = set()
    diff_samples = []
    stats = {"articles": 0, "chunks": 0, "boilerplate_stripped": 0,
              "corruption_fixed": 0, "duplicates": 0, "repetitive": 0,
              "excluded_non_article": 0}

    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
        print("Processing BBC Tigrinya...")
        process_source(BBC_RAW_FILE, "bbc_tigrinya", strip_bbc_boilerplate,
                        outfile, seen_chunk_hashes, diff_samples, stats,
                        sample_limit=args.sample)

        print("\nProcessing TV TBS...")
        process_source(TVTBS_RAW_FILE, "tvtbs_tigrinya", strip_tvtbs_boilerplate,
                        outfile, seen_chunk_hashes, diff_samples, stats,
                        sample_limit=args.sample,
                        exclude_url_check=lambda u: bare_domain_form(u) == "tvtbs.com")

        print("\nProcessing VOA Tigrinya...")
        process_source(VOA_RAW_FILE, "voa_tigrinya", strip_voa_boilerplate,
                        outfile, seen_chunk_hashes, diff_samples, stats,
                        sample_limit=args.sample)

    with open(DIFF_SAMPLE_FILE, "w", encoding="utf-8") as f:
        f.write(f"Boilerplate-stripping diff sample (up to 30 examples)\n{'='*70}\n\n")
        for sample in diff_samples:
            f.write(sample + "\n")

    print(f"\nDone.")
    print(f"  Total articles processed: {stats['articles']:,}")
    print(f"  Non-article records excluded (e.g. TV TBS homepage): {stats['excluded_non_article']:,}")
    print(f"  Articles with boilerplate stripped: {stats['boilerplate_stripped']:,}")
    print(f"  Articles with corruption fixed: {stats['corruption_fixed']:,}")
    print(f"  Training-ready chunks written: {stats['chunks']:,}")
    print(f"  Cross-article/cross-source duplicate chunks removed: {stats['duplicates']:,}")
    print(f"  Repetitive/junk chunks removed: {stats['repetitive']:,}")
    print(f"  Output (merged): {OUTPUT_FILE}")
    print(f"  Diff sample: {DIFF_SAMPLE_FILE}  (review before trusting)")


if __name__ == "__main__":
    main()
