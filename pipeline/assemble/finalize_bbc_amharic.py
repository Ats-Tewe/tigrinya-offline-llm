"""
Finalize BBC Amharic: Raw -> Training-Ready JSONL
=====================================================================
Takes the raw scraped BBC Amharic corpus (data/raw/websites/bbc_amharic/
articles.jsonl) and produces a properly cleaned, chunked, deduplicated
file ready for training, matching the exact same conventions proven on
BBC Tigrinya (data/cleaned/final/tigrinya/BBC_Tigrinya/).

CONFIRMED BY DIRECTLY READING THE RAW FILE: this source has the exact
same known issue patterns already solved for BBC Tigrinya --
1. "Most Read" widget marker: "End of ብዙ የተነበቡ" (the Amharic phrasing,
   different from Tigrinya's "ብብዝሒ ዝተነበ" but same underlying widget).
2. Photo-credit captions: "የፎቶው ባለመብት, <org name>".
3. Copyright footer: "© 20XX BBC. ቢቢሲ ከሌሎች ድረ-ገጾች..." always at the
   article's very end.
4. Encoding corruption (U+FFFD replacement characters) present
   throughout, same as every other scraped source in this project.

PIPELINE (identical to BBC Tigrinya):
  1. Strip confirmed boilerplate patterns
  2. Remove individually corrupted words (keep the rest of the sentence)
  3. Chunk at sentence boundaries (150-500 chars)
  4. Cross-article chunk-level deduplication
  5. Repetition safety-net check (5-gram)

SAFETY: reads from data/raw/ (untouched), writes to data/cleaned/final/.

Output:
  data/cleaned/final/amharic/BBC_Amharic/bbc_amharic_training_ready.jsonl

Usage:
    python scripts/finalize_bbc_amharic.py
    python scripts/finalize_bbc_amharic.py --sample 20
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "data" / "raw" / "websites" / "bbc_amharic" / "articles.jsonl"
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "amharic" / "BBC_Amharic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "bbc_amharic_training_ready.jsonl"
DIFF_SAMPLE_FILE = OUTPUT_DIR / "bbc_amharic_diff_sample.txt"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_bbc_amharic_boilerplate(text: str) -> str:
    """Confirmed directly against real records in the raw file --
    see module docstring for what each pattern targets and why."""
    text = re.sub(r"የፎቶው\s*ባለመብት,\s*[A-Za-z0-9/&.,'\-\s]*", "", text)
    text = re.sub(r"End of\s+ብዙ\s+የተነበቡ", "", text)
    text = re.sub(r"\u00a9\s*20\d\d.*$", "", text, flags=re.DOTALL)
    return clean_text(text)


def remove_corrupted_words(text: str) -> str:
    """Drops only individual token(s) containing U+FFFD, keeping the
    rest of the sentence -- same approach proven throughout this
    project (Chilot Laws, BBC Tigrinya, ERIPM)."""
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
    parser = argparse.ArgumentParser(description="Finalize BBC Amharic raw corpus for training")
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
    boilerplate_stripped_count = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    diff_samples = []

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

            total_articles += 1
            original_text = article.get("text", "")

            cleaned = strip_bbc_amharic_boilerplate(original_text)
            if cleaned != clean_text(original_text):
                boilerplate_stripped_count += 1
                if len(diff_samples) < 30:
                    diff_samples.append(f"[BOILERPLATE STRIPPED] {article.get('url', '')}\n"
                                         f"  BEFORE: ...{original_text[-150:]}\n"
                                         f"  AFTER:  ...{cleaned[-150:]}\n")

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
                h = content_hash(chunk)
                if h in seen_chunk_hashes:
                    duplicate_chunks += 1
                    continue
                seen_chunk_hashes.add(h)

                record = {
                    "text": chunk,
                    "source": f"bbc_amharic:{article.get('url', '')}",
                    "date": article.get("date", ""),
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

            if total_articles % 500 == 0:
                print(f"  {total_articles:,} articles processed, {total_chunks:,} chunks so far...")

    with open(DIFF_SAMPLE_FILE, "w", encoding="utf-8") as f:
        f.write(f"Boilerplate-stripping diff sample (up to 30 examples)\n{'='*70}\n\n")
        for sample in diff_samples:
            f.write(sample + "\n")

    print(f"\nDone.")
    print(f"  Articles processed: {total_articles:,}")
    print(f"  Articles with boilerplate stripped: {boilerplate_stripped_count:,}")
    print(f"  Articles with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Training-ready chunks written: {total_chunks:,}")
    print(f"  Cross-article duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Diff sample: {DIFF_SAMPLE_FILE}  (review before trusting)")


if __name__ == "__main__":
    main()
