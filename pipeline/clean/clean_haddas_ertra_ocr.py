"""
Clean OCR'd Haddas Ertra Newspaper Archive
=====================================================================
Cleans ~250 OCR'd newspaper issues (data/raw/websites/OCR_Output/) for
use as pretraining text.

CONFIRMED VIA DIRECT COMPARISON against an already-verified vision-based
transcription of the exact same issue (July 9, 2026, transcribed earlier
in this project when the source PDF was uploaded directly): this OCR
output has two real, distinct problems --

1. PARAGRAPH-ORDER SCRAMBLING: the same multi-column newspaper reading-
   order problem already investigated extensively for this newspaper
   (three separate programmatic extraction methods were tested and
   confirmed to fail at this earlier in the project) is present here
   too. An article's last paragraph can appear before its first, and
   paragraphs from unrelated articles interleave.
2. FREQUENT CHARACTER-LEVEL OCR CORRUPTION: U+FFFD replacement
   characters appear scattered through nearly every paragraph,
   garbling individual words -- more frequent than the corruption
   pattern seen in any other source in this project so far.

FIXED (v2): the first version of this script tried to detect paragraph
boundaries using runs of 2+ whitespace characters. CONFIRMED VIA DIRECT
PRODUCTION EVIDENCE this was a serious bug, not a working heuristic:
every OCR'd line ends with ~2 trailing spaces before its newline (a
PDF-line-wrap artifact), which this regex misread as a paragraph
boundary -- shattering real paragraphs into tiny fragments (a single
paragraph broke into 5 pieces of ~20 characters each in direct testing).
Across the full 238-file archive this produced 576,671 fragments from
what should have been far fewer real paragraphs, with 99.97% then
failing the minimum-length filter -- catastrophic, unintended data loss,
not a sign the source content was actually mostly unusable.

FIX: paragraph-boundary detection is abandoned entirely for this OCR
source. Since the paragraph-ORDER problem (point 1 above) already means
inter-paragraph sequence isn't reliable regardless, there was never a
strong reason to preserve paragraph-level granularity specifically.
Instead, each file is fully reflowed (all whitespace, including the
line-wrap artifacts that caused the bug, collapsed into single spaces)
and then chunked at real SENTENCE boundaries using the same proven
Ge'ez-punctuation-aware chunker already used successfully for BBC
Tigrinya, TGHAT, and ERIPM elsewhere in this project.

METHODOLOGICAL NOTE: this cleans for pretraining-stage use (broad
language-fluency exposure) specifically. Individual sentence-boundary
chunks remain internally grammatically coherent even though inter-chunk
narrative order within an issue is not reliable. Every output record is
tagged with this caveat explicitly.

PIPELINE:
  1. Strip repeating page-header/masthead boilerplate (newspaper name,
     volume/issue number, date, page number -- confirmed present on
     every page)
  2. Reflow: collapse ALL whitespace into single spaces (fixes the v1 bug)
  3. Chunk at real sentence boundaries (150-500 chars), same proven
     approach as BBC/TGHAT/ERIPM
  4. Remove individually OCR-corrupted words (drop tokens containing
     U+FFFD, keep the rest of the sentence)
  5. Filter by minimum length and Ethiopic-script density
  6. Cross-file, cross-chunk deduplication (catches the repeating
     masthead fragments and any other recurring boilerplate)

Output:
  data/cleaned/final/tigrinya/Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl

Usage:
    python scripts/clean_haddas_ertra_ocr.py
    python scripts/clean_haddas_ertra_ocr.py --sample 5
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw" / "websites" / "OCR_Output"
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Haddas_Ertra_OCR"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / "haddas_ertra_ocr_training_ready.jsonl"

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500
ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_page_header(text: str) -> str:
    """Strips the repeating masthead/page-header pattern confirmed
    present on every page: newspaper name, volume/issue, date, page
    number."""
    return re.sub(r"ሓዳስ\s*ኤርትራ\s*መበል\s*\d+\s*ዓመት\s*ቁ\.\d+\s*[^-]*-\s*ገጽ\s*\d+", "", text)


def strip_duty_pharmacy_notice(text: str) -> str:
    """Strips the recurring 'duty pharmacy' service notice box that
    appears on every issue -- confirmed via direct inspection of real
    output: this box was getting glued onto the end of unrelated real
    news content by the sentence chunker, since it has no natural
    sentence-boundary separation from the preceding article. Not
    editorial content, just a recurring structural service notice."""
    return re.sub(r"ተረኛ\s*ፋርማሲ.*?ቁ\.ቴሌፎን\s*\d+", "", text, flags=re.DOTALL).strip()


def remove_corrupted_words(text: str) -> str:
    """Drops individual tokens containing the OCR corruption marker,
    keeping the rest of the sentence -- same proven approach used
    throughout this project."""
    tokens = text.split()
    kept = [t for t in tokens if '\ufffd' not in t]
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
    """Same proven Ge'ez sentence-boundary chunker used throughout
    this project (BBC Tigrinya, TGHAT, ERIPM). Operates on fully
    reflowed text -- NOT on raw OCR line-wrap structure, which is what
    caused the v1 bug."""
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


def extract_date_from_filename(filename: str) -> str:
    """Filenames follow 'haddas_eritra_DDMMYYYY[_N].txt'. Extracts and
    formats as ISO date where the pattern matches; falls back to the
    raw filename stem if it doesn't."""
    match = re.search(r'(\d{2})(\d{2})(\d{4})', filename)
    if match:
        day, month, year = match.groups()
        return f"{year}-{month}-{day}"
    return filename


def main():
    parser = argparse.ArgumentParser(description="Clean the OCR'd Haddas Ertra newspaper archive")
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N files, for a quick dry-run check")
    args = parser.parse_args()

    if not RAW_DIR.exists():
        print(f"[ERROR] Raw directory not found: {RAW_DIR}")
        return

    txt_files = sorted(RAW_DIR.glob("*.txt"))
    print(f"Found {len(txt_files)} OCR'd issue files")

    if args.sample:
        txt_files = txt_files[:args.sample]
        print(f"Limited to first {args.sample} files for this run")

    seen_chunk_hashes = set()
    total_files = 0
    total_chunks_before_filter = 0
    total_chunks_written = 0
    corruption_fixed_count = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    too_short_or_non_ethiopic = 0
    vacancy_ad_matches = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:
        for txt_file in txt_files:
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    raw_text = f.read()
            except Exception as e:
                print(f"  [WARN] Could not read {txt_file.name}: {e}")
                continue

            total_files += 1
            issue_date = extract_date_from_filename(txt_file.name)

            stripped = strip_page_header(raw_text)
            stripped = strip_duty_pharmacy_notice(stripped)
            reflowed = clean_text(stripped)  # collapses ALL whitespace -- fixes the v1 bug
            chunks = chunk_long_text(reflowed)
            total_chunks_before_filter += len(chunks)

            for chunk in chunks:
                if '\ufffd' in chunk:
                    fixed = remove_corrupted_words(chunk)
                    if fixed != chunk:
                        corruption_fixed_count += 1
                    chunk = fixed

                if len(chunk) < CHUNK_MIN_CHARS or not is_mostly_ethiopic(chunk):
                    too_short_or_non_ethiopic += 1
                    if re.search(r'VACANCY|Payroll|Department', chunk, re.IGNORECASE):
                        vacancy_ad_matches += 1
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
                    "source": f"shabait_haddas_ertra_ocr:{txt_file.name}",
                    "date": issue_date,
                    "quality_caveat": "ocr_extracted_paragraph_order_not_guaranteed",
                }
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks_written += 1

            if total_files % 50 == 0:
                print(f"  {total_files}/{len(txt_files)} files processed, "
                      f"{total_chunks_written:,} chunks written so far...")

    print(f"\nDone.")
    print(f"  Files processed: {total_files}")
    print(f"  Total chunks before filtering: {total_chunks_before_filter:,}")
    print(f"  Chunks with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Too short / not mostly Ethiopic: {too_short_or_non_ethiopic:,}")
    print(f"    (of which English vacancy-ad-pattern matches, correctly excluded: {vacancy_ad_matches:,})")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Cross-file duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Training-ready chunks written: {total_chunks_written:,}")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"\n  NOTE: every record is tagged 'quality_caveat: "
          f"ocr_extracted_paragraph_order_not_guaranteed' -- inter-chunk")
    print(f"  narrative order within an issue is NOT reliable (confirmed via direct")
    print(f"  comparison against a verified vision-based transcription of the same")
    print(f"  issue). Individual chunks remain internally coherent. Suitable for")
    print(f"  pretraining-stage use; NOT recommended for instruction-tuning tasks that")
    print(f"  require correct document-level narrative sequence.")


if __name__ == "__main__":
    main()
