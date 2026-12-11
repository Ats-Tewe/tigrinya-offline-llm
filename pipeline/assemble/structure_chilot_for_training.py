"""
Structure Chilot Laws into Training-Ready JSONL
=====================================================================
Final step in the Chilot Laws cleaning pipeline. Takes the fully
cleaned + Ge'ez-corrected text (output of clean_chilot_bilingual_mixing.py
then correct_geez_letter_confusion.py) and converts it into properly
structured chunks suitable for LLM training, matching the same JSONL
format used by every other Tigrinya source in this project.

WHAT THIS FIXES: the text so far is still organized as raw PDF-extraction
LINES -- arbitrary mid-sentence breaks caused by column width, not real
sentence or paragraph boundaries. A line like:
    ህዝቢ ትግራይ ኣብ መልክዓ ምድራዊ
    ክልሉ ናይ ባዕሉ ጉዳይ ናይ ምምሕዳር፣
is one continuous sentence artificially split by the PDF layout, not
two separate lines. This script:

  1. REFLOWS lines back into continuous text (collapsing hard line-wraps
     into spaces), preserving genuine paragraph breaks (blank lines in
     the source) as paragraph boundaries.

  2. TWO-STAGE DEDUPLICATION (design note: an earlier single-stage
     version was tested and found NOT to catch repeated boilerplate,
     because chunking merges a short repeated paragraph with whatever
     different content follows it, making the merged chunk's hash
     different every time -- verified directly with real BBC boilerplate
     earlier in this project and confirmed again here with a synthetic
     test before deploying):
       Stage 1: dedup at the PARAGRAPH level, across ALL volumes, BEFORE
                any chunking/merging -- directly catches the confirmed
                repeated publisher front-matter (identical in volumes 1
                and 5, confirmed by direct reading).
       Stage 2: chunk the SURVIVING (deduplicated) paragraphs normally,
                allowing short paragraphs to merge with neighbors for
                proper training-appropriate sizing (150-500 characters),
                plus a chunk-level dedup safety net.

  3. Applies a final repetition/junk safety check (same proven 5-gram
     check used elsewhere in this project) in case any OCR stutter
     survived the earlier cleaning stages.

Output:
  data/cleaned/final/tigrinya/Chilot_Laws/chilot_laws_training_ready.jsonl
  Each record: {"text": ..., "source": "chilot_laws_tigray_nrs:volume_N", "scraped_at": ...}

Run this AFTER both clean_chilot_bilingual_mixing.py and
correct_geez_letter_confusion.py have been run on all volumes.

Usage:
    python scripts/structure_chilot_for_training.py --all-volumes
"""

import sys
import re
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path(__file__).parent.parent
CHILOT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Chilot_Laws" / "Tigray_Nrs_Laws"
OUTPUT_FILE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Chilot_Laws" / "chilot_laws_training_ready.jsonl"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def reflow_paragraphs(text: str):
    """Collapses PDF hard-wrapped lines into flowing text per
    paragraph, returning a LIST of paragraphs. Blank lines in the
    source (genuine paragraph breaks) are the split points; single
    line breaks (just column-width wraps) are collapsed into spaces."""
    raw_paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = []
    for para in raw_paragraphs:
        joined = re.sub(r'\s+', ' ', para).strip()
        if joined:
            paragraphs.append(joined)
    return paragraphs


def chunk_long_text(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    """Same proven sentence-boundary chunker used throughout this
    project (`clean_left_files`/17/36)."""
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
    """Same 5-gram repetition check used elsewhere in this project --
    a final safety net in case any OCR stutter survived earlier
    cleaning stages."""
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
    """Paragraph-level safety net, same detector as in
    clean_chilot_bilingual_mixing.py -- catches scrambled
    budget/financial TABLE content (confirmed present in volume 10)
    that may not have been caught at the line level if reflowing
    joined several lines together. Real table garbage scores 0.33-0.61
    combined digit+symbol density; genuine prose (even with legitimate
    numbers) scores 0.0-0.04. min_length guards against false-
    positiving on short legitimate citations/dates (confirmed via
    direct testing)."""
    stripped = text.strip()
    non_space = stripped.replace(" ", "")
    if len(non_space) < min_length:
        return False
    digit_count = sum(1 for c in non_space if c.isdigit())
    symbol_count = sum(1 for c in non_space if c in "|[]{}=~^_<>()/\\.")
    total = len(non_space)
    combined_ratio = (digit_count + symbol_count) / total
    return combined_ratio >= threshold


def process_volumes(paths):
    output_dir = OUTPUT_FILE.parent
    excluded_path = output_dir / "chilot_laws_excluded_table_garbage.jsonl"

    # STAGE 1: paragraph-level dedup across ALL volumes -- catches
    # exact repeated boilerplate (e.g. publisher front-matter) BEFORE
    # any chunking/merging happens, so it can't hide inside a merged
    # chunk with different neighboring content. ALSO excludes scrambled
    # budget/financial table content at this same paragraph-level stage
    # (confirmed present, notably in volume 10) -- with a full audit
    # trail, nothing is silently discarded.
    seen_paragraph_hashes = set()
    volume_surviving_paragraphs = {}
    paragraph_dupes_removed = 0
    table_garbage_removed = 0

    with open(excluded_path, "w", encoding="utf-8") as excluded_file:
        for path in paths:
            if not path.exists():
                print(f"  (skipping {path.name} -- not found)")
                continue
            with open(path, encoding="utf-8") as f:
                text = f.read()
            paragraphs = reflow_paragraphs(text)
            surviving = []
            for para in paragraphs:
                if is_numeric_table_garbage(para):
                    table_garbage_removed += 1
                    excluded_file.write(json.dumps({
                        "reason": "numeric_table_garbage",
                        "source_volume": path.name,
                        "text": para,
                    }, ensure_ascii=False) + "\n")
                    continue
                h = content_hash(para)
                if h in seen_paragraph_hashes:
                    paragraph_dupes_removed += 1
                    continue
                seen_paragraph_hashes.add(h)
                surviving.append(para)
            volume_surviving_paragraphs[path] = surviving

    print(f"Stage 1 (paragraph-level filtering): {paragraph_dupes_removed:,} "
          f"duplicate paragraphs removed, {table_garbage_removed:,} scrambled "
          f"table/budget paragraphs excluded (see {excluded_path.name})")

    # STAGE 2: chunk the surviving (deduplicated) paragraphs normally,
    # allowing short paragraphs to merge with neighbors for proper sizing.
    seen_chunk_hashes = set()
    total_chunks = 0
    chunk_duplicates = 0
    repetitive_chunks = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_file:
        for path in paths:
            if path not in volume_surviving_paragraphs:
                continue
            volume_name = path.stem.replace("_cleaned_geez_corrected", "")
            surviving = volume_surviving_paragraphs[path]
            combined_text = "\n\n".join(surviving)
            chunks = chunk_long_text(combined_text)

            volume_accepted = 0
            for chunk in chunks:
                if is_repetitive(chunk) or is_numeric_table_garbage(chunk):
                    repetitive_chunks += 1
                    continue
                h = content_hash(chunk)
                if h in seen_chunk_hashes:
                    chunk_duplicates += 1
                    continue
                seen_chunk_hashes.add(h)
                record = {
                    "text": chunk,
                    "source": f"chilot_laws_tigray_nrs:{volume_name}",
                    "scraped_at": now_iso(),
                }
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1
                volume_accepted += 1

            print(f"  {path.name}: {volume_accepted:,} chunks kept")

    print(f"\nStage 2 (chunk-level safety net dedup): {chunk_duplicates:,} more duplicates caught")
    print(f"Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"\nTotal: {total_chunks:,} training-ready chunks")
    print(f"Output: {OUTPUT_FILE}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "--all-volumes":
        print("Usage: python scripts/structure_chilot_for_training.py --all-volumes")
        sys.exit(1)

    paths = sorted(CHILOT_DIR.glob("volume_*__cleaned_geez_corrected.txt"))
    if not paths:
        print(f"No volume_*__cleaned_geez_corrected.txt files found in {CHILOT_DIR}")
        print("(Run clean_chilot_bilingual_mixing.py and correct_geez_letter_confusion.py first)")
        return

    print(f"Found {len(paths)} corrected volumes to structure")
    process_volumes(paths)


if __name__ == "__main__":
    main()
