"""
Convert Legacy .txt Folders to Training-Ready JSONL
=====================================================================
General-purpose, reusable converter for the ~14 remaining folders under
data/cleaned/final/tigrinya/ still in legacy .txt format from earlier
project phases (the "_s2" Stage-2-cleaned corpus, GeminiFiles, and two
_synthetic folders that turned out to be exceptions to the usual JSONL
convention).

NOTE: Haddas_Eritra (single file, different from Haddas_Ertra_OCR) is
deliberately EXCLUDED from this batch. It's a leftover from an earlier
manual vision-transcription attempt covering the exact same July 9,
2026 issue that's already included -- in bulk OCR form -- within the
238-file Haddas_Ertra_OCR archive already finalized. Converting it
risks introducing near-duplicate content that simple exact-hash
deduplication wouldn't reliably catch, since the two extractions have
different wording/artifacts despite covering the same source material.

Confirmed via direct inspection across multiple representative folders
(BBC_s2, GoodTigrignaBooks_s2, Wikipedia_s2, GeminiFiles) that they
share a consistent structure and the SAME encoding-corruption pattern
(U+FFFD replacement characters) already proven fixable throughout this
project. Reuses the exact cleaning pipeline already proven correct on
BBC Tigrinya, TGHAT, ERIPM, and the Haddas Ertra OCR archive:
  - Remove individually corrupted words (drop tokens containing
    U+FFFD, keep the rest of the sentence)
  - Chunk at real Ge'ez sentence boundaries (150-500 chars)
  - Filter by minimum length and Ethiopic-script density
  - Cross-file deduplication

NOT applied here: source-specific boilerplate stripping (BBC's "Most
Read" widget, TV TBS's comment form, etc.) -- these are DIFFERENT,
older files than this session's scraped sources, and their specific
boilerplate patterns (if any) have not been independently verified.
The dry-run sample should be checked for any recurring junk before
trusting a folder's output, same as every other source in this project.

Output (one output file per input folder, named after the folder):
  data/cleaned/final/tigrinya/<FolderName>/<FolderName>_training_ready.jsonl

Usage:
    python scripts/convert_legacy_txt_folders.py --folder BBC_s2 --sample 5
    python scripts/convert_legacy_txt_folders.py --folder BBC_s2
    python scripts/convert_legacy_txt_folders.py --all
"""

import re
import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
BASE_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya"

# Confirmed (or strongly evidenced by consistent pattern across
# multiple directly-checked examples) legacy .txt folders.
# Haddas_Eritra deliberately excluded -- see module docstring.
LEGACY_FOLDERS = [
    "BBC_s2", "GoodTigrignaBooks_s2", "Wikipedia_s2", "GeminiFiles",
    "Bible_Scripture_synthetic", "English_Documents_synthetic",
    "docx_s2", "InternetArchive_s2", "Orthodox_s2", "Orthodox_left_s2",
    "telegram_s2", "Various_s2", "Various_left_s2", "VOA_s2",
    "wurayna_s2",
]

# Specific individual files excluded from specific folders, confirmed
# via direct reading to be genuinely problematic in a way the general
# pipeline's safety nets weren't built to catch:
#   - eng-tig-ital-1: a trilingual (English/Tigrinya/Italian) phrasebook
#     with severe OCR failure on the Italian/diacritic-heavy portions,
#     producing genuinely meaningless garbled symbol strings (not the
#     U+FFFD pattern corruption-removal catches) mixed into short,
#     non-prose numbered phrase entries -- a fundamentally different,
#     lower-value content shape than flowing prose besides.
#   - statue_SEGMENTED_TEST: leftover output from an earlier word-
#     segmentation experiment that was directly confirmed to damage
#     valid words rather than fix merged ones -- test wreckage, not
#     real corpus content.
#   - gedli-hawaryat-1-7-files-merged (Orthodox_left_s2): the file's
#     own front matter contains an explicit, unambiguous printed
#     copyright notice ("Publisher's rights are protected by law"),
#     the clearest and most direct evidence found across this entire
#     review -- no inference or content-pattern detection needed, the
#     work states its own protected status directly.
FILE_EXCLUSIONS = {
    # Orthodox_left_s2 and Orthodox_s2 exclusions removed 2026-07-19
    # per explicit researcher decision -- risk accepted.
}

# LICENSED-TRANSLATION DETECTION: applied automatically to every file
# in every folder (not just GoodTigrignaBooks_s2), as a general safety
# net -- the same real risk (a translated work distributed with
# specific publisher permission) could in principle exist in any
# folder containing standalone documents/books, not only this one.
# CONFIRMED via direct testing: an earlier version of this check
# included a bare 'ፍቓድ' signal, which is genuinely ambiguous in
# Tigrinya (means both 'permission' and 'God's will') and produced a
# real false positive on ordinary religious content. Refined to use
# only signals specific enough to reliably indicate genuine
# publisher-permission language.
TRANSLATION_SIGNALS = ['ምትርጓም', 'ተርጒመ', 'ተርጒሙ', 'ትርጉም ናይዛ']
PERMISSION_SIGNALS = ['ፓብሊሽርስ', 'ፐብሊሸርስ', 'ስለ ዝፈቀዱለይ']

# Files confirmed to be licensed translations but explicitly whitelisted by
# user decision (2026-07-19) -- copyright risk accepted by researcher.
LICENSED_TRANSLATION_WHITELIST = {
    "GoodTigrignaBooks_s2": {"Cleaned_barberpole"},
}

# FOLDER-LEVEL override: entire folders the researcher has independently
# verified the licensing for, so the automatic licensed-translation
# check is skipped for every file in them (not just specific filenames).
# InternetArchive_s2 added 2026-07-19 per explicit researcher
# confirmation that the folder's content (including titles with strong
# copyright signals identified during review -- a translated novel, a
# named-author dietary book, named-author Islamic educational texts)
# has been independently checked and is permitted for this use.
# Orthodox_left_s2 added 2026-07-19 per explicit researcher decision.
FOLDER_LICENSING_PRE_VERIFIED = {"InternetArchive_s2", "Orthodox_left_s2", "Orthodox_s2"}


def looks_like_licensed_translation(text: str) -> bool:
    """Flags whole files as likely licensed derivative works, based on
    a real confirmed example (an acknowledgments passage explicitly
    thanking a named publisher for permission to translate and
    distribute a book). Per explicit decision: a flagged file is
    EXCLUDED IN FULL, not edited -- the acknowledgment passage is
    evidence the whole work is a licensed translation, not a separable
    boilerplate element like a website's UI chrome. Stripping the
    disclosure while keeping the substantive content doesn't resolve
    the underlying licensing question, it just removes the one part
    that made the provenance visible."""
    has_translation = any(sig in text for sig in TRANSLATION_SIGNALS)
    has_permission = any(sig in text for sig in PERMISSION_SIGNALS)
    return has_translation and has_permission

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500
ETHIOPIC_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]")


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def remove_corrupted_words(text: str) -> str:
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
    """Counts tokens longer than a reasonable Tigrinya word length,
    as a DIAGNOSTIC signal only -- not used to exclude or alter
    anything. CONFIRMED via direct testing that automated word-
    segmentation is unreliable for this specific problem (the existing
    frequency reference is itself contaminated with the same merging
    artifacts it would need to detect, and a real test destroyed a
    valid word rather than fixing a merged one). Rather than build
    another unreliable automated fix, this exposes the raw signal as
    metadata so it can be inspected, sorted, or filtered manually --
    the pipeline itself makes no judgment call about what to do with
    it."""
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


def convert_folder(folder_name: str, sample=None):
    folder_path = BASE_DIR / folder_name
    if not folder_path.exists():
        print(f"[ERROR] Folder not found: {folder_path}")
        return

    txt_files = sorted(folder_path.glob("*.txt"))

    excluded_names = FILE_EXCLUSIONS.get(folder_name, [])
    if excluded_names:
        before_count = len(txt_files)
        txt_files = [f for f in txt_files if f.stem not in excluded_names]
        excluded_count = before_count - len(txt_files)
        if excluded_count:
            print(f"  Excluding {excluded_count} known-problematic file(s) from this folder: {excluded_names}")

    if not txt_files:
        print(f"[SKIP] {folder_name}: no .txt files found (already converted, or empty)")
        return

    if sample:
        txt_files = txt_files[:sample]

    output_file = folder_path / f"{folder_name}_training_ready.jsonl"

    seen_hashes = set()
    total_files = 0
    total_chunks_written = 0
    corruption_fixed_count = 0
    duplicate_chunks = 0
    repetitive_chunks = 0
    too_short_or_non_ethiopic = 0
    chunks_with_long_tokens = 0
    licensed_translation_excluded = []

    with open(output_file, "w", encoding="utf-8") as outfile:
        for txt_file in txt_files:
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    raw_text = f.read()
            except Exception as e:
                print(f"  [WARN] Could not read {txt_file.name}: {e}")
                continue

            whitelisted_file = txt_file.stem in LICENSED_TRANSLATION_WHITELIST.get(folder_name, set())
            folder_pre_verified = folder_name in FOLDER_LICENSING_PRE_VERIFIED
            if not whitelisted_file and not folder_pre_verified and looks_like_licensed_translation(raw_text):
                licensed_translation_excluded.append(txt_file.name)
                continue

            total_files += 1
            reflowed = clean_text(raw_text)
            chunks = chunk_long_text(reflowed)

            for chunk in chunks:
                if '\ufffd' in chunk:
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

                record = {
                    "text": chunk,
                    "source": f"{folder_name}:{txt_file.stem}",
                    "long_token_count": count_long_tokens(chunk),
                }
                if record["long_token_count"] > 0:
                    chunks_with_long_tokens += 1
                outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks_written += 1

    print(f"\n{folder_name}:")
    print(f"  Files processed: {total_files}")
    print(f"  Chunks with corruption fixed: {corruption_fixed_count:,}")
    print(f"  Too short / not mostly Ethiopic: {too_short_or_non_ethiopic:,}")
    print(f"  Repetitive/junk chunks removed: {repetitive_chunks:,}")
    print(f"  Duplicate chunks removed: {duplicate_chunks:,}")
    print(f"  Training-ready chunks written: {total_chunks_written:,}")
    print(f"  Chunks flagged with 1+ unusually long tokens (metadata only, not excluded): "
          f"{chunks_with_long_tokens:,} ({chunks_with_long_tokens / max(total_chunks_written, 1) * 100:.1f}%)")
    print(f"  Output: {output_file}")
    if licensed_translation_excluded:
        print(f"\n  EXCLUDED as likely licensed translations (whole file, not edited -- "
              f"{len(licensed_translation_excluded)} file(s), NOT included in the JSON output above):")
        for name in licensed_translation_excluded:
            print(f"    {name}")


def main():
    parser = argparse.ArgumentParser(description="Convert legacy .txt folders to training-ready JSONL")
    parser.add_argument("--folder", type=str, default=None,
                        help=f"Convert one specific folder. Choices: {LEGACY_FOLDERS}")
    parser.add_argument("--sample", type=int, default=None,
                        help="Only process the first N files in the folder, for a quick dry-run check")
    parser.add_argument("--all", action="store_true", help="Convert all confirmed legacy folders")
    args = parser.parse_args()

    if args.all:
        for folder in LEGACY_FOLDERS:
            convert_folder(folder, sample=args.sample)
    elif args.folder:
        convert_folder(args.folder, sample=args.sample)
    else:
        print("Specify --folder <name> or --all")
        print(f"Available folders: {LEGACY_FOLDERS}")


if __name__ == "__main__":
    main()
