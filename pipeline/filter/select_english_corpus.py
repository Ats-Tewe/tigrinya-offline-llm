"""
Select and Chunk a Curated English Corpus for Translation
=============================================================
Pulls a diverse, size-controlled subset of English text from three
complementary sources:

  - PG-19          : complete public-domain books (long-form narrative)
  - Gutenberg English : large volume of public-domain books (fiction + non-fiction)
  - Wikipedia English : factual/educational articles (complements the
                         narrative-heavy Gutenberg content)

Rather than downloading everything (PG-19 alone is ~11 GB), this script
selects a TARGET_CHARACTERS budget, splits selected texts into paragraph-
sized chunks suitable for NLLB translation, and saves them as a single
chunked JSONL ready for the translation script.

Run:
    python scripts/select_english_corpus.py

Requirements: pip install datasets
"""

import json
import os
import random
import re

# =============================================================================
# CONFIGURATION — adjust this based on how much you want to translate
# =============================================================================
TARGET_CHARACTERS = 50_000_000   # ~50 MB of English source text (adjust as needed)
CHUNK_MIN_CHARS = 200             # minimum chunk size (avoid tiny fragments)
CHUNK_MAX_CHARS = 600             # maximum chunk size (NLLB works best on shorter inputs)

SOURCE_SPLIT = {
    "pg19_books": 0.45,           # 45% from complete classic books
    "gutenberg_english": 0.35,    # 35% from broader Gutenberg fiction/non-fiction
    "wikipedia": 0.20,            # 20% from factual/educational Wikipedia articles
}

BASE = r"F:\Amharic - Tigrigna Project"
OUTPUT_DIR = os.path.join(BASE, "data", "raw", "english_for_translation")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "english_chunks_to_translate.jsonl")
os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(42)


def split_into_chunks(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    """Split text into paragraph-sized chunks suitable for translation."""
    # Split on paragraph breaks first
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    buffer = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        # Skip Gutenberg boilerplate lines
        if para.startswith("***") or "PROJECT GUTENBERG" in para.upper()[:60]:
            continue

        if len(buffer) + len(para) < max_chars:
            buffer = (buffer + " " + para).strip()
        else:
            if len(buffer) >= min_chars:
                chunks.append(buffer)
            buffer = para

        while len(buffer) > max_chars:
            # Hard-split overly long paragraphs at a sentence boundary if possible
            split_point = buffer.rfind(". ", 0, max_chars)
            if split_point == -1:
                split_point = max_chars
            chunks.append(buffer[:split_point + 1].strip())
            buffer = buffer[split_point + 1:].strip()

    if len(buffer) >= min_chars:
        chunks.append(buffer)

    return chunks


def collect_from_pg19(char_budget):
    """Collect chunks from PG-19 complete books."""
    from datasets import load_dataset
    print(f"\nLoading PG-19 (target: {char_budget:,} characters)...")

    ds = load_dataset("pg19", split="train", streaming=True)
    collected_chars = 0
    all_chunks = []
    books_used = 0

    for record in ds:
        if collected_chars >= char_budget:
            break
        text = record.get("text", "")
        if not text:
            continue
        chunks = split_into_chunks(text)
        for c in chunks:
            all_chunks.append({"text": c, "source": "pg19",
                              "book": record.get("short_book_title", "unknown")})
            collected_chars += len(c)
            if collected_chars >= char_budget:
                break
        books_used += 1
        if books_used % 20 == 0:
            print(f"  {books_used} books processed, {collected_chars:,} chars collected...")

    print(f"  PG-19 done: {books_used} books, {len(all_chunks):,} chunks, "
          f"{collected_chars:,} characters")
    return all_chunks


def collect_from_gutenberg_english(char_budget):
    """Collect chunks from the broader Gutenberg English collection."""
    from datasets import load_dataset
    print(f"\nLoading Gutenberg English (target: {char_budget:,} characters)...")

    ds = load_dataset("sedthh/gutenberg_english", split="train", streaming=True)
    collected_chars = 0
    all_chunks = []
    books_used = 0

    for record in ds:
        if collected_chars >= char_budget:
            break
        text = record.get("TEXT", "") or record.get("text", "")
        if not text:
            continue
        chunks = split_into_chunks(text)
        for c in chunks:
            all_chunks.append({"text": c, "source": "gutenberg_english", "book": "unknown"})
            collected_chars += len(c)
            if collected_chars >= char_budget:
                break
        books_used += 1
        if books_used % 20 == 0:
            print(f"  {books_used} books processed, {collected_chars:,} chars collected...")

    print(f"  Gutenberg English done: {books_used} books, {len(all_chunks):,} chunks, "
          f"{collected_chars:,} characters")
    return all_chunks


def collect_from_wikipedia(char_budget):
    """Collect chunks from Wikipedia for factual/educational diversity."""
    from datasets import load_dataset
    print(f"\nLoading Wikipedia English (target: {char_budget:,} characters)...")

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    collected_chars = 0
    all_chunks = []
    articles_used = 0

    for record in ds:
        if collected_chars >= char_budget:
            break
        text = record.get("text", "")
        if not text or len(text) < 500:
            continue
        chunks = split_into_chunks(text)
        # Take only a few chunks per article for topic diversity
        for c in chunks[:5]:
            all_chunks.append({"text": c, "source": "wikipedia",
                              "book": record.get("title", "unknown")})
            collected_chars += len(c)
            if collected_chars >= char_budget:
                break
        articles_used += 1
        if articles_used % 200 == 0:
            print(f"  {articles_used} articles processed, {collected_chars:,} chars collected...")

    print(f"  Wikipedia done: {articles_used} articles, {len(all_chunks):,} chunks, "
          f"{collected_chars:,} characters")
    return all_chunks


def main():
    print("=" * 70)
    print("SELECTING CURATED ENGLISH CORPUS FOR TRANSLATION")
    print(f"Target total: {TARGET_CHARACTERS:,} characters")
    print("=" * 70)

    all_chunks = []

    pg19_budget = int(TARGET_CHARACTERS * SOURCE_SPLIT["pg19_books"])
    gutenberg_budget = int(TARGET_CHARACTERS * SOURCE_SPLIT["gutenberg_english"])
    wiki_budget = int(TARGET_CHARACTERS * SOURCE_SPLIT["wikipedia"])

    all_chunks.extend(collect_from_pg19(pg19_budget))
    all_chunks.extend(collect_from_gutenberg_english(gutenberg_budget))
    all_chunks.extend(collect_from_wikipedia(wiki_budget))

    random.shuffle(all_chunks)

    total_chars = sum(len(c["text"]) for c in all_chunks)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("\n" + "=" * 70)
    print(f"DONE: {len(all_chunks):,} chunks saved")
    print(f"Total characters: {total_chars:,}")
    print(f"Saved to: {OUTPUT_FILE}")
    print("=" * 70)
    print("\nNext step: run scripts/translate_english_to_tigrigna_batch.py")


if __name__ == "__main__":
    main()
