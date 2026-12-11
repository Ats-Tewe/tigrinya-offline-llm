"""
Correct Tsadai/Ayin (ፀ-series vs ዐ-series) OCR Confusion in Chilot Laws
=============================================================================
Fixes a real, well-known Ge'ez OCR error: the Tsadai series (ፀ ፁ ፂ ፃ ፄ ፅ ፆ)
and Ayin series (ዐ ዑ ዒ ዓ ዔ ዕ ዖ) are different consonants that look
visually similar in some fonts/scans, causing OCR software to swap them.
This is genuinely WORD-LEVEL ambiguous -- the same letter can be correct
in one word (ስሩዕ, ዝውዕል) and wrong in another (ዓንቀዕ should be ዓንቀፅ,
ገዕ should be ገፅ) -- so a blanket find-and-replace is not safe.

METHOD (deliberately NOT based on hand-typed "correct" spellings, which
this project has repeatedly found risky for Ge'ez script):
  1. Build a word-frequency dictionary from this project's OWN clean
     Tigrinya corpus (BBC/VOA/Fana Tigrinya news articles -- real,
     professionally/natively typed text, not OCR'd, so it should not
     have this confusion at all).
  2. For each ambiguous word found in the Chilot Laws text, mechanically
     generate every possible letter-swap variant (a reversible
     character operation, not a guess).
  3. Look up how often each variant actually appears in the trusted
     reference corpus.
  4. Only correct when a variant is MUCH more common than the original
     (5x+ more frequent, and appears at least 3 times) -- otherwise
     leave the word unchanged. This means well-attested real words
     (ስሩዕ, ዝውዕል) are correctly left alone, and rare/unattested words
     are never guessed at, only flagged for manual review.

Character pairing note: the Tsadai/Ayin letter pairs used here were
copied directly from the character lists the user provided in
conversation (not retyped from memory), paired by their shared
traditional Ge'ez vowel order (1st-7th), to avoid the exact
hand-transcription risk this project has been careful about throughout.

Run this AFTER clean_chilot_bilingual_mixing.py -- it operates on the
*_cleaned.txt output from that script.

SAFETY: nothing is deleted or overwritten. Writes:
  - <name>_geez_corrected.txt   -- the corrected output
  - <name>_geez_diff_sample.txt -- up to 100 word-level corrections made
  - <name>_geez_uncertain.txt   -- ambiguous words found but NOT
                                    confidently correctable (neither the
                                    original nor any variant is
                                    well-attested) -- worth a manual look

Usage:
    python scripts/correct_geez_letter_confusion.py <path_to_cleaned.txt> [more paths...]
    python scripts/correct_geez_letter_confusion.py --all-volumes
    python scripts/correct_geez_letter_confusion.py --rebuild-reference   (force-rebuild the cached frequency dictionary)
"""

import sys
import re
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
CHILOT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Chilot_Laws" / "Tigray_Nrs_Laws"

REFERENCE_JSONL_SOURCES = [
    ROOT / "data" / "raw" / "websites" / "bbc_tigrinya" / "articles.jsonl",
    ROOT / "data" / "raw" / "websites" / "voa_tigrinya" / "articles.jsonl",
    ROOT / "data" / "raw" / "websites" / "fana_tigrinya" / "articles.jsonl",
]

# Native (non-synthetic, non-translated) Tigrinya text folders already
# in this project -- excludes *_synthetic folders (NLLB-translated,
# would be circular to use as spelling ground truth) and Chilot_Laws
# itself (the thing being corrected). Each is a folder of plain .txt
# files, unlike the raw scrape sources above which are JSONL.
NATIVE_TEXT_DIRS = [
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Wikipedia_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "GoodTigrignaBooks_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Orthodox_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Orthodox_left_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Various_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Various_left_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "InternetArchive_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "docx_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "BBC_s2",
    ROOT / "data" / "cleaned" / "final" / "tigrinya" / "VOA_s2",
]

# A real, published English-Tigrinya dictionary (Tuquabo Aressi, Asmara,
# 1987) found among the GoodTigrignaBooks_s2 files. Authoritative --
# each entry is a genuine, edited, correctly-spelled Tigrinya word, so
# it's weighted more heavily than raw text frequency: a word appearing
# even ONCE in a real dictionary is stronger evidence of correctness
# than needing many occurrences in running text.
DICTIONARY_FILE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "GoodTigrignaBooks_s2" / "Cleaned_tig-dict-1.txt"
DICTIONARY_WEIGHT = 10
FREQ_CACHE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / ".tigrinya_word_freq_cache.json"

# Persistent, human-reviewed override files -- YOU build these by
# reviewing the *_geez_uncertain.txt output (already deduplicated and
# sorted by frequency, so a relatively small number of unique words
# covers most occurrences). Once saved here, every future run --
# this volume and all others -- automatically applies your judgments.
# This is the actual 'solve it once' mechanism: not full automation,
# but a one-time human review that compounds permanently.
#
# CONFIRMED_CORRECT_FILE: one word per line -- words you've personally
#   verified are correctly spelled AS-IS, even though they weren't
#   well-attested in the reference corpus. These get treated as fully
#   trusted (equivalent to a very high reference frequency).
# CONFIRMED_CORRECTIONS_FILE: one 'wrong -> right' pair per line --
#   words you've confirmed SHOULD be corrected, mapped directly.
CONFIRMED_CORRECT_FILE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "chilot_confirmed_correct_words.txt"
CONFIRMED_CORRECTIONS_FILE = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "chilot_confirmed_corrections.txt"
CONFIRMED_WEIGHT = 10_000  # human confirmation overrides everything else

# Copied directly from the character lists provided in conversation,
# paired by shared traditional Ge'ez vowel order (1st through 7th) --
# not retyped from memory.
TSADAI_SERIES = "ፀፁፂፃፄፅፆ"
AYIN_SERIES   = "ዐዑዒዓዔዕዖ"
CONFUSION_MAP = {}
for _t, _a in zip(TSADAI_SERIES, AYIN_SERIES):
    CONFUSION_MAP[_t] = _a
    CONFUSION_MAP[_a] = _t
AMBIGUOUS_CHARS = set(TSADAI_SERIES) | set(AYIN_SERIES)

WORD_RE = re.compile(r"[\u1200-\u137f\u1380-\u139f]+")


def tokenize(text: str):
    return WORD_RE.findall(text)


def load_confirmed_overrides():
    """Loads your human-reviewed confirmation files, if they exist.
    Returns (confirmed_correct: set, confirmed_corrections: dict)."""
    confirmed_correct = set()
    if CONFIRMED_CORRECT_FILE.exists():
        with open(CONFIRMED_CORRECT_FILE, encoding="utf-8") as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith("#"):
                    confirmed_correct.add(word)
        print(f"Loaded {len(confirmed_correct):,} confirmed-correct words from {CONFIRMED_CORRECT_FILE.name}")

    confirmed_corrections = {}
    if CONFIRMED_CORRECTIONS_FILE.exists():
        with open(CONFIRMED_CORRECTIONS_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "->" not in line:
                    continue
                wrong, right = line.split("->", 1)
                confirmed_corrections[wrong.strip()] = right.strip()
        print(f"Loaded {len(confirmed_corrections):,} confirmed corrections from {CONFIRMED_CORRECTIONS_FILE.name}")

    return confirmed_correct, confirmed_corrections


def build_chilot_self_frequency(cleaned_volume_paths):
    """Builds a SECOND frequency signal from the Chilot Laws corpus's
    OWN text (all available *_cleaned.txt volumes combined). Domain-
    specific legal/administrative vocabulary repeats constantly
    throughout a document set like this -- far more densely than in
    general news/Wikipedia/book text -- so correct spellings should
    vastly outnumber occasional OCR-flip errors of the SAME word
    within this same corpus. This directly covers the exact domain-
    vocabulary gap that an external, general-purpose reference corpus
    cannot."""
    counter = Counter()
    for path in cleaned_volume_paths:
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for word in tokenize(text):
            counter[word] += 1
    return counter


def build_reference_frequency_dict(force_rebuild: bool = False) -> Counter:
    if FREQ_CACHE.exists() and not force_rebuild:
        print(f"Loading cached reference frequency dictionary: {FREQ_CACHE}")
        with open(FREQ_CACHE, encoding="utf-8") as f:
            return Counter(json.load(f))

    print("Building reference word-frequency dictionary from this project's "
          "own clean Tigrinya corpus...")
    counter = Counter()

    for path in REFERENCE_JSONL_SOURCES:
        if not path.exists():
            print(f"  (skipping {path} -- not found)")
            continue
        record_count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    text = json.loads(line).get("text", "")
                except Exception:
                    continue
                for word in tokenize(text):
                    counter[word] += 1
                record_count += 1
        print(f"  {path.name}: {record_count:,} records processed")

    for text_dir in NATIVE_TEXT_DIRS:
        if not text_dir.exists():
            print(f"  (skipping {text_dir} -- not found)")
            continue
        file_count = 0
        word_count = 0
        for txt_path in text_dir.glob("*.txt"):
            try:
                with open(txt_path, encoding="utf-8") as f:
                    text = f.read()
            except Exception:
                continue
            weight = DICTIONARY_WEIGHT if txt_path.resolve() == DICTIONARY_FILE.resolve() else 1
            for word in tokenize(text):
                counter[word] += weight
                word_count += 1
            file_count += 1
        tag = " (dictionary, weighted x{})".format(DICTIONARY_WEIGHT) if any(
            f.resolve() == DICTIONARY_FILE.resolve() for f in text_dir.glob("*.txt")
        ) else ""
        print(f"  {text_dir.name}: {file_count:,} files, {word_count:,} word occurrences{tag}")

    FREQ_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(FREQ_CACHE, "w", encoding="utf-8") as f:
        json.dump(dict(counter), f, ensure_ascii=False)
    print(f"Reference dictionary built: {len(counter):,} unique words. Cached to {FREQ_CACHE}")
    return counter


def generate_candidates(word: str, max_positions: int = 6):
    """Mechanically generates every possible Tsadai<->Ayin swap variant
    of a word. This is a reversible character operation on text already
    in the file, not a guess at 'correct' spelling."""
    positions = [i for i, ch in enumerate(word) if ch in AMBIGUOUS_CHARS]
    if not positions or len(positions) > max_positions:
        return [word]
    candidates = set()
    n = len(positions)
    for mask in range(2 ** n):
        chars = list(word)
        for bit, pos in enumerate(positions):
            if (mask >> bit) & 1:
                chars[pos] = CONFUSION_MAP[chars[pos]]
        candidates.add("".join(chars))
    return list(candidates)


def correct_word(word: str, freq_dict: Counter, self_freq: Counter,
                  confirmed_correct: set, confirmed_corrections: dict,
                  min_confidence_ratio: int = 5, min_variant_freq: int = 3):
    """Returns (result_word, was_changed, is_uncertain).
    is_uncertain=True means the word had ambiguous letters but neither
    the original nor any variant was well-attested enough to decide --
    left unchanged, but worth a manual look.

    Checks four evidence sources, strongest first:
      1. Your own confirmed overrides (CONFIRMED_WEIGHT -- decisive)
      2. External reference corpus (news/Wikipedia/books/dictionary)
      3. The Chilot Laws corpus's OWN internal frequency (catches
         domain-specific legal vocabulary the external corpus misses)
      Evidence from (2) and (3) is summed, since both are real signal.
    """
    if word in confirmed_corrections:
        return confirmed_corrections[word], True, False
    if word in confirmed_correct:
        return word, False, False

    if not any(ch in AMBIGUOUS_CHARS for ch in word):
        return word, False, False

    candidates = generate_candidates(word)
    if len(candidates) == 1:
        return word, False, True  # too many ambiguous spots to safely try -- flag it

    def combined_freq(w):
        if w in confirmed_correct:
            return CONFIRMED_WEIGHT
        return freq_dict.get(w, 0) + self_freq.get(w, 0)

    original_freq = combined_freq(word)
    best_candidate, best_freq = word, original_freq
    for cand in candidates:
        f = combined_freq(cand)
        if f > best_freq:
            best_candidate, best_freq = cand, f

    if best_candidate == word:
        if original_freq == 0:
            return word, False, True  # neither original nor any variant attested -- uncertain
        return word, False, False  # original is well-attested, confidently correct as-is

    if best_freq >= min_variant_freq and best_freq >= min_confidence_ratio * max(original_freq, 1):
        return best_candidate, True, False

    return word, False, True  # some signal but not confident enough -- flag, don't guess


def correct_text(text: str, freq_dict: Counter, self_freq: Counter,
                  confirmed_correct: set, confirmed_corrections: dict):
    changes = []
    uncertain = []

    def repl(m):
        word = m.group(0)
        result, changed, is_uncertain = correct_word(
            word, freq_dict, self_freq, confirmed_correct, confirmed_corrections)
        if changed:
            changes.append((word, result))
        elif is_uncertain:
            uncertain.append(word)
        return result

    corrected = WORD_RE.sub(repl, text)
    return corrected, changes, uncertain


def process_file(path: Path, freq_dict: Counter, self_freq: Counter,
                  confirmed_correct: set, confirmed_corrections: dict,
                  diff_sample_size: int = 100):
    if not path.exists():
        print(f"File not found: {path}")
        return

    corrected_path = path.with_name(path.stem + "_geez_corrected.txt")
    diff_sample_path = path.with_name(path.stem + "_geez_diff_sample.txt")
    uncertain_path = path.with_name(path.stem + "_geez_uncertain.txt")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    corrected_text, changes, uncertain_words = correct_text(
        text, freq_dict, self_freq, confirmed_correct, confirmed_corrections)

    with open(corrected_path, "w", encoding="utf-8") as f:
        f.write(corrected_text)

    with open(diff_sample_path, "w", encoding="utf-8") as f:
        f.write(f"Word-level corrections made in {path.name} "
                f"(showing up to {diff_sample_size} of {len(changes)} total)\n")
        f.write("=" * 70 + "\n\n")
        for before, after in changes[:diff_sample_size]:
            f.write(f"  {before}  ->  {after}\n")

    uncertain_counts = Counter(uncertain_words)
    with open(uncertain_path, "w", encoding="utf-8") as f:
        f.write(f"Ambiguous words in {path.name} that could NOT be confidently "
                f"corrected (worth a manual look)\n")
        f.write("=" * 70 + "\n\n")
        for word, count in uncertain_counts.most_common():
            f.write(f"  {word}  (appears {count}x)\n")

    print(f"\n{path.name}:")
    print(f"  Words corrected:    {len(changes):,}")
    print(f"  Unique corrections: {len(set(changes)):,}")
    print(f"  Uncertain (flagged, not changed): {len(uncertain_counts):,} unique words")
    print(f"  -> {corrected_path}")
    print(f"  -> {diff_sample_path}  (review before trusting)")
    print(f"  -> {uncertain_path}  (words worth a manual look)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/correct_geez_letter_confusion.py <path_to_cleaned.txt> [more paths...]")
        print("       python scripts/correct_geez_letter_confusion.py --all-volumes")
        sys.exit(1)

    force_rebuild = "--rebuild-reference" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--rebuild-reference"]

    freq_dict = build_reference_frequency_dict(force_rebuild=force_rebuild)
    confirmed_correct, confirmed_corrections = load_confirmed_overrides()

    if not args:
        print("No files specified (only --rebuild-reference was given). Dictionary rebuilt, exiting.")
        return

    if args[0] == "--all-volumes":
        paths = sorted(CHILOT_DIR.glob("volume_*__cleaned.txt"))
        if not paths:
            print(f"No volume_*__cleaned.txt files found in {CHILOT_DIR}")
            print("(Run clean_chilot_bilingual_mixing.py --all-volumes first)")
            return
        print(f"Found {len(paths)} cleaned volumes to correct")
    else:
        paths = [Path(a) for a in args]

    # Self-frequency signal built from ALL available cleaned volumes
    # (not just the ones being processed this run), so even a single-
    # volume run benefits from vocabulary patterns visible elsewhere
    # in the same document set.
    all_cleaned_volumes = sorted(CHILOT_DIR.glob("volume_*__cleaned.txt"))
    print(f"Building Chilot self-frequency signal from {len(all_cleaned_volumes)} available cleaned volume(s)...")
    self_freq = build_chilot_self_frequency(all_cleaned_volumes)
    print(f"Self-frequency signal: {len(self_freq):,} unique words")

    for path in paths:
        process_file(path, freq_dict, self_freq, confirmed_correct, confirmed_corrections)


if __name__ == "__main__":
    main()
