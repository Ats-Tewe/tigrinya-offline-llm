"""
Finalize BBC_s2: Legacy Raw -> Training-Ready JSONL
=====================================================================
Cleans the BBC_s2 folder (81 files, an older BBC Tigrinya scrape from
an earlier project phase, distinct from this session's BBC_Tigrinya)
into a proper training-ready JSONL.

CONFIRMED VIA DIRECT INSPECTION of multiple real files across the
folder: genuine, substantive BBC journalism (Ethiopia-Sudan-TPLF
geopolitics, Eritrean political commentary, etc.), with the SAME
known issue patterns already solved for this session's BBC sources:
  - "Most Read" widget marker ("End of ብብዝሒ ዝተነበ")
  - Photo-credit captions ("ምንጪ ስእሊ, <org name>")
  - Encoding corruption (U+FFFD replacement characters)

AMHARIC CONTAMINATION CHECK: reuses the exact conservative, tested
multi-signal Amharic detector built for TGHAT (requires a repeated
Amharic possessive-prefix pattern CO-OCCURRING WITH a complete
copula/subjunctive word before flagging -- deliberately calibrated to
under-catch rather than risk discarding genuine Tigrinya, confirmed
via direct testing against a real Tigrinya false-positive case before
deployment there). Applied here as a safety-net check across the full
folder rather than skipped based on a small manual sample that
happened not to show any contamination.

NOT invented here: any new "is this a real word" or "meaningless
content" filter beyond what's already proven (Ethiopic-script-ratio
density, repetition detection). This project directly demonstrated
that word-level validity judgments without a fully reliable reference
dictionary can actively damage good content (the word-segmentation
attempt on GoodTigrignaBooks_s2) -- so no speculative new filter of
that kind is added here.

PIPELINE:
  1. Strip confirmed boilerplate (widget marker, photo captions)
  2. Remove individually corrupted words
  3. Chunk at Ge'ez sentence boundaries (150-500 chars)
  4. Amharic-contamination check per chunk (conservative, flags for
     audit rather than silently discarding)
  5. Ethiopic-density + repetition safety-net checks
  6. Cross-file deduplication

Output:
  data/cleaned/final/tigrinya/BBC_s2/BBC_s2_training_ready.jsonl
  data/cleaned/final/tigrinya/BBC_s2/BBC_s2_flagged_amharic.jsonl

Usage:
    python scripts/finalize_bbc_s2.py
    python scripts/finalize_bbc_s2.py --sample 5
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
FOLDER = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "BBC_s2"
OUTPUT_FILE = FOLDER / "BBC_s2_training_ready.jsonl"
FLAGGED_FILE = FOLDER / "BBC_s2_flagged_amharic.jsonl"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500
ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]")

# Same conservative, tested detector built for TGHAT -- see module
# docstring for why this specific two-signal design was chosen.
AMHARIC_PREFIX_RE = re.compile(r'(?:^|\s)\u12e8[\u1200-\u137f]')
AMHARIC_COPULA_RE = re.compile(r'(?:^|\s)(?:\u1290\u12cd|\u1293\u1275|\u1293\u129b)(?=\s|$|[\u1362\u1363!?])')
AMHARIC_SUBJUNCTIVE_RE = re.compile(r'(?:^|\s)\u12a5\u1295\u12f5[\u1200-\u137f]')


def looks_amharic(text: str, min_words: int = 5) -> bool:
    words = text.split()
    if len(words) < min_words:
        return False
    has_prefix = len(AMHARIC_PREFIX_RE.findall(text)) >= 2
    has_copula = len(AMHARIC_COPULA_RE.findall(text)) >= 1
    has_subjunctive = len(AMHARIC_SUBJUNCTIVE_RE.findall(text)) >= 1
    return has_prefix and (has_copula or has_subjunctive)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_bbc_s2_boilerplate(text: str) -> str:
    text = re.sub(r"ምንጪ\s*ስእሊ,\s*[A-Za-z0-9/&.,'\-\s]*", "", text)
    text = re.sub(r"End of\s+ብብዝሒ\s+ዝተነበ", "", text)
    text = re.sub(r"\u00a9\s*20\d\d.*$", "", text, flags=re.DOTALL)
    return clean_text(text)


def remove_corrupted_words(text: str) -> str:
    tokens = text.split()
    return " ".join(t for t in tokens if '\ufffd' not in t)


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


def content_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Finalize BBC_s2 for training")
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N files, for a quick dry-run check")
    args = parser.parse_args()

    txt_files = sorted(FOLDER.glob("*.txt"))
    if not txt_files:
        print(f"[ERROR] No .txt files found in {FOLDER}")
        return

    if args.sample:
        txt_files = txt_files[:args.sample]

    seen_hashes = set()
    total_files = 0
    total_chunks_written = 0
    corruption_fixed_count = 0
    boilerplate_stripped_count = 0
    amharic_flagged_count = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    too_short_or_non_ethiopic = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile, \
         open(FLAGGED_FILE, "w", encoding="utf-8") as flagged_file:

        for txt_file in txt_files:
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    raw_text = f.read()
            except Exception as e:
                print(f"  [WARN] Could not read {txt_file.name}: {e}")
                continue

            total_files += 1
            cleaned = strip_bbc_s2_boilerplate(raw_text)
            if cleaned != clean_text(raw_text):
                boilerplate_stripped_count += 1

            chunks = chunk_long_text(cleaned)

            for chunk in chunks:
                if '\ufffd' in chunk:
                    fixed = remove_corrupted_words(chunk)
                    if fixed != chunk:
                        corruption_fixed_count += 1
                    chunk = fixed

                if len(chunk) < CHUNK_MIN_CHARS or not is_mostly_ethiopic(chunk):
                    too_short_or_non_ethiopic += 1
                    continue

                if looks_amharic(chunk):
                    amharic_flagged_count += 1
                    flagged_file.write(json.dumps(
                        {"text": chunk, "source": f"BBC_s2:{txt_file.stem}"},
                        ensure_ascii=False) + "\n")
                    continue

                if is_repetitive(chunk):
                    repetitive_chunks += 1
                    continue

                h = content_hash(chunk)
                if h in seen_hashes:
                    duplicate_chunks += 1
                    continue
                seen_hashes.add(h)

                record = {
                    "text": chunk,
                    "source": f"BBC_s2:{txt_file.stem}",
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks_written += 1

    print(f"\nDone.")
    print(f"  Files processed: {total_files}")
    print(f"  Files with boilerplate stripped: {boilerplate_stripped_count:,}")
    print(f"  Chunks with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Too short / not mostly Ethiopic: {too_short_or_non_ethiopic:,}")
    print(f"  Flagged as likely Amharic: {amharic_flagged_count:,}")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Training-ready chunks written: {total_chunks_written:,}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Flagged (Amharic, for your review): {FLAGGED_FILE}")


if __name__ == "__main__":
    main()
