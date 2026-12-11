"""
Build Pretraining-Ready Corpus from Cleaned Tigrigna Text (Mode A)
======================================================================
Takes the Gemini-cleaned .txt files and prepares them for continued
pretraining (Stage 2), matching the format the training notebook expects.

WHY THIS MATTERS (not just concatenating files):

  HuggingFace's load_dataset("text", ...) treats each NEWLINE-TERMINATED
  LINE as one training example row. If we just concatenate cleaned files
  as-is, paragraphs with embedded newlines would create broken/uneven
  rows, and single documents could become one absurdly long "line".

  This script instead:
    1. Splits each document into consistent, paragraph-respecting chunks
       (~1800 characters — sized comfortably under the 1024-token training
       context window, since Ge'ez script tokenizes less efficiently than
       English, roughly 2-3 characters per token in the base tokenizer)
    2. Ensures each chunk is written as EXACTLY ONE LINE (no embedded
       newlines) so load_dataset("text") reads it correctly
    3. Removes exact-duplicate chunks across the whole corpus (common
       when multiple reports share identical boilerplate/quoted text)
    4. Shuffles chunk order across documents, so the model doesn't read
       through one entire book/report before ever seeing another topic

Input:  Gemini Files cleaning/cleaned_data_folder/*.txt
Output: data/pretraining_corpus_translated.txt
        (one chunk per line — feed this into notebook 09, Stage 2)

Run:
    python scripts/build_pretraining_corpus.py
"""

import os
import re
import random
import hashlib

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_DIR = os.path.join(BASE, "Gemini Files cleaning", "cleaned_data_folder")
OUTPUT_PATH = os.path.join(BASE, "data", "pretraining_corpus_translated.txt")
REPORT_PATH = os.path.join(BASE, "data", "pretraining_corpus_translated_report.txt")

TARGET_CHUNK_CHARS = 1800   # comfortably under a 1024-token context window
MIN_CHUNK_CHARS = 200       # discard tiny leftover fragments
random.seed(42)


def chunk_document(text, target_size=TARGET_CHUNK_CHARS):
    """Split into paragraph-respecting chunks, each safe to write as one line."""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    current = []
    current_len = 0

    for para in paragraphs:
        # A single paragraph might itself contain stray newlines
        # (soft line-wraps) — normalize to spaces so the whole chunk
        # stays on one line in the final output.
        para = re.sub(r'\s*\n\s*', ' ', para).strip()
        para_len = len(para)

        if current_len + para_len > target_size and current:
            chunks.append(' '.join(current))
            current = [para]
            current_len = para_len
        else:
            current.append(para)
            current_len += para_len

        # Handle a single paragraph that's larger than the whole target
        # (rare, but split at a sentence boundary if it happens)
        while current_len > target_size * 1.5:
            joined = ' '.join(current)
            split_point = joined.rfind('።', 0, target_size)
            if split_point == -1:
                split_point = target_size
            chunks.append(joined[:split_point + 1].strip())
            remainder = joined[split_point + 1:].strip()
            current = [remainder] if remainder else []
            current_len = len(remainder)

    if current:
        joined = ' '.join(current).strip()
        if len(joined) >= MIN_CHUNK_CHARS:
            chunks.append(joined)

    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def main():
    print("=" * 70)
    print("BUILDING PRETRAINING CORPUS (Mode A)")
    print("=" * 70)

    if not os.path.isdir(INPUT_DIR):
        print(f"ERROR: Input folder not found: {INPUT_DIR}")
        print("Run the Gemini cleaning pipeline first.")
        return

    txt_files = sorted(f for f in os.listdir(INPUT_DIR)
                       if f.endswith('.txt') and not f.startswith('_'))
    print(f"\nFound {len(txt_files)} cleaned files\n")

    all_chunks = []
    seen_hashes = set()
    duplicates_removed = 0
    per_file_stats = []

    for filename in txt_files:
        filepath = os.path.join(INPUT_DIR, filename)
        with open(filepath, encoding='utf-8') as f:
            text = f.read()

        chunks = chunk_document(text)
        kept = 0

        for chunk in chunks:
            chunk_hash = hashlib.md5(chunk.encode('utf-8')).hexdigest()
            if chunk_hash in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(chunk_hash)
            all_chunks.append(chunk)
            kept += 1

        per_file_stats.append((filename, len(chunks), kept))
        print(f"  {filename:55s}  {len(chunks):>4} chunks  ({kept} unique)")

    # Shuffle so the model doesn't read one full document before seeing
    # another topic — helps generalization during pretraining
    random.shuffle(all_chunks)

    total_chars = sum(len(c) for c in all_chunks)

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        for chunk in all_chunks:
            f.write(chunk + '\n')

    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("PRETRAINING CORPUS BUILD REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Source files: {len(txt_files)}\n")
        f.write(f"Total chunks (unique): {len(all_chunks):,}\n")
        f.write(f"Duplicate chunks removed: {duplicates_removed}\n")
        f.write(f"Total characters: {total_chars:,}\n")
        f.write(f"Approx tokens (rough estimate): {total_chars // 3:,}\n\n")
        f.write("Per-file breakdown:\n")
        for fn, total, kept in per_file_stats:
            f.write(f"  {fn}: {total} chunks -> {kept} unique\n")

    print("\n" + "=" * 70)
    print(f"DONE")
    print(f"  Unique chunks: {len(all_chunks):,}")
    print(f"  Duplicates removed: {duplicates_removed}")
    print(f"  Total size: {total_chars:,} chars ({total_chars/(1024*1024):.1f} MB)")
    print(f"  Output: {OUTPUT_PATH}")
    print(f"  Report: {REPORT_PATH}")
    print("=" * 70)
    print("\nNext step: combine this with your other pretraining sources")
    print("(AfriBERTa, CC-100, GeezOrg ebooks, etc.) into the final")
    print("pretraining_corpus.txt used in notebook 09 (Stage 2).")


if __name__ == "__main__":
    main()
