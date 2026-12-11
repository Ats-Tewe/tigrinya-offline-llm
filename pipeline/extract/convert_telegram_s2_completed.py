"""
Convert Gemini-cleaned telegram_s2 books to training-ready JSONL.

Reads from:  AI_Corpus_Editor/Completed/   (193 Gemini-cleaned .txt files)
Writes to:   data/cleaned/final/tigrinya/telegram_s2/telegram_s2_training_ready.jsonl

Uses the same cleaning and chunking logic as convert_legacy_txt_folders.py:
  - Chunk at Ge'ez sentence boundaries (150–500 chars)
  - Filter by Ethiopic-script density and minimum length
  - Count (but do not remove) unusually long tokens as a diagnostic
  - Cross-file deduplication by content hash

Usage:
    python scripts/convert_telegram_s2_completed.py
    python scripts/convert_telegram_s2_completed.py --sample 5
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
COMPLETED_DIR = ROOT / "AI_Corpus_Editor" / "Completed"
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
SOURCE_NAME = "telegram_s2"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500
ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟]")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def remove_corrupted_words(text: str) -> str:
    tokens = text.split()
    kept = [t for t in tokens if '�' not in t]
    return " ".join(kept)


def is_mostly_ethiopic(text: str, min_ratio: float = 0.5) -> bool:
    if not text.strip():
        return False
    ethiopic_count = len(ETHIOPIC_RE.findall(text))
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return False
    return (ethiopic_count / non_space) >= min_ratio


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


def is_repetitive(text: str, threshold: float = 0.3) -> bool:
    words = text.split()
    if len(words) < 8:
        return False
    four_grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 4)]
    if not four_grams:
        return False
    counts = Counter(four_grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return (repeated / len(four_grams)) > threshold


def count_long_tokens(text: str, max_reasonable_word_len: int = 15) -> int:
    tokens = text.split()
    long_count = 0
    for t in tokens:
        clean_t = re.sub(r'[፡።፣፤፥፦!?\.\,]', '', t)
        if len(clean_t) > max_reasonable_word_len:
            long_count += 1
    return long_count


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Convert Gemini-cleaned Completed/ books to telegram_s2 JSONL"
    )
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N files (dry-run check)")
    args = parser.parse_args()

    if not COMPLETED_DIR.exists():
        print(f"[ERROR] Completed folder not found: {COMPLETED_DIR}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / f"{SOURCE_NAME}_training_ready.jsonl"

    txt_files = sorted(COMPLETED_DIR.glob("*.txt"))
    if not txt_files:
        print("[ERROR] No .txt files found in Completed/")
        return

    if args.sample:
        txt_files = txt_files[:args.sample]

    seen_hashes = set()
    total_files = 0
    total_chunks_written = 0
    corruption_fixed_count = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    too_short_or_non_ethiopic = 0
    chunks_with_long_tokens = 0

    with open(output_file, "w", encoding="utf-8") as outfile:
        for txt_file in txt_files:
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    raw_text = f.read()
            except Exception as e:
                print(f"  [WARN] Could not read {txt_file.name}: {e}")
                continue

            total_files += 1
            reflowed = clean_text(raw_text)
            chunks = chunk_long_text(reflowed)

            for chunk in chunks:
                if '�' in chunk:
                    fixed = remove_corrupted_words(chunk)
                    if fixed != chunk:
                        corruption_fixed_count += 1
                    chunk = fixed

                if len(chunk) < CHUNK_MIN_CHARS or not is_mostly_ethiopic(chunk):
                    too_short_or_non_ethiopic += 1
                    continue

                if is_repetitive(chunk):
                    repetitive_chunks += 1
                    continue

                h = content_hash(chunk)
                if h in seen_hashes:
                    duplicate_chunks += 1
                    continue
                seen_hashes.add(h)

                long_count = count_long_tokens(chunk)
                if long_count > 0:
                    chunks_with_long_tokens += 1

                record = {
                    "text": chunk,
                    "source": f"{SOURCE_NAME}:{txt_file.stem}",
                    "long_token_count": long_count,
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks_written += 1

    print(f"\ntelegram_s2 (from AI_Corpus_Editor/Completed/):")
    print(f"  Files processed: {total_files}")
    print(f"  Chunks with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Too short / not mostly Ethiopic: {too_short_or_non_ethiopic:,}")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Training-ready chunks written: {total_chunks_written:,}")
    print(f"  Chunks with 1+ long tokens (metadata only): "
          f"{chunks_with_long_tokens:,} ({chunks_with_long_tokens / max(total_chunks_written, 1) * 100:.1f}%)")
    print(f"  Output: {output_file}")

    if args.sample:
        print(f"\n  [DRY RUN — only first {args.sample} files processed]")


if __name__ == "__main__":
    main()
