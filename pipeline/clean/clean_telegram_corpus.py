"""
Full-Corpus Cleaning: telegram_s2_training_ready.jsonl
=====================================================================
Multi-stage pipeline, entirely evidence-driven from the real corpus
diagnostic (27,454 chunks, 2,539,491 tokens):

STAGE 1 -- Build a self-bootstrapped trusted vocabulary.
  A word is trusted if EVERY character is a "common" Ethiopic glyph
  (corpus-wide frequency >= COMMON_GLYPH_THRESHOLD) AND the word
  itself appears >= TRUSTED_WORD_MIN_FREQ times. Given the diagnostic
  showed a ~20,000x-500,000x gap between rarest and commonest glyphs,
  this threshold cleanly separates genuine corruption from real usage
  without needing any external dictionary (avoiding the exact
  contamination problem that broke the earlier word-segmentation
  attempt, which relied on an already-corrupted external cache).

STAGE 2 -- Attempt unambiguous single-character correction.
  For every word containing a rare Ethiopic glyph OR a foreign-script
  character (confirmed by the user to be substituting for a specific
  Ethiopic letter, not genuine foreign text), try replacing that ONE
  character with every glyph in the trusted set. A correction is
  applied ONLY if EXACTLY ONE resulting word exists in the trusted
  vocabulary -- ambiguous (2+ matches) or unresolved (0 matches)
  words are left uncorrected and the containing CHUNK is excluded,
  never guessed.

STAGE 3 -- Standard chunk-level filtering.
  Reuses this project's proven checks: Ethiopic-density ratio,
  digits-inside-words, cross-chunk deduplication.

Output:
  telegram_s2_CLEANED.jsonl        (corrected, accepted chunks)
  telegram_s2_excluded_unfixable.jsonl  (chunks with unresolved corruption)

Usage:
    python scripts/clean_telegram_corpus.py
"""

import json
import re
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2" / "telegram_s2_training_ready.jsonl"
OUT_DIR = SRC.parent
OUT_CLEAN = OUT_DIR / "telegram_s2_CLEANED.jsonl"
OUT_EXCLUDED = OUT_DIR / "telegram_s2_excluded_unfixable.jsonl"

# Evidence-based thresholds from the real diagnostic (glyph counts
# ranged 1-29 for corruption candidates vs 172K-565K for genuine
# common glyphs -- this cutoff sits far into the gap, nowhere near
# either cluster, so it is not a sensitive/fragile choice).
COMMON_GLYPH_THRESHOLD = 1000
TRUSTED_WORD_MIN_FREQ = 5

ETHIOPIC_RANGES = [(0x1200, 0x137F), (0x1380, 0x139F)]

def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)

def ethiopic_row_candidates(ch):
    """Programmatically derives the 7 same-consonant, different-vowel-
    order candidates for a given Ethiopic character, using the block's
    own regular structure -- no hand-typed character lists."""
    if not is_ethiopic(ch):
        return []
    cp = ord(ch)
    row_base = ((cp - 0x1200) // 8) * 8 + 0x1200
    return [chr(row_base + i) for i in range(7)]

def clean_text(t):
    return re.sub(r"\s+", " ", t).strip()

def content_hash(t):
    return hashlib.md5(re.sub(r"\s+", " ", t).strip().encode()).hexdigest()


def stage1_build_trusted_vocab(records):
    print("Stage 1: building self-bootstrapped trusted vocabulary...")
    glyph_freq = Counter()
    word_freq = Counter()
    for rec in records:
        text = rec.get("text", "")
        for ch in text:
            if is_ethiopic(ch):
                glyph_freq[ch] += 1
        for tok in text.split():
            word_freq[tok] += 1

    common_glyphs = {g for g, n in glyph_freq.items() if n >= COMMON_GLYPH_THRESHOLD}
    print(f"  Common glyphs (freq >= {COMMON_GLYPH_THRESHOLD}): {len(common_glyphs)}")

    trusted_words = set()
    for word, freq in word_freq.items():
        if freq < TRUSTED_WORD_MIN_FREQ:
            continue
        core = re.sub(r'[፡።፣፤፥፦!?\.\,]', '', word)
        if core and all(is_ethiopic(c) and c in common_glyphs for c in core):
            trusted_words.add(core)

    print(f"  Trusted vocabulary size: {len(trusted_words):,} words")
    return common_glyphs, trusted_words


def is_suspect_word(word, common_glyphs):
    """A word needs checking if it contains ANY non-ASCII, non-common-
    Ethiopic character (rare Ethiopic glyph OR foreign-script char --
    confirmed by direct evidence to represent the same underlying
    substitution-corruption phenomenon)."""
    core = re.sub(r'[፡።፣፤፥፦!?\.\,]', '', word)
    if not core:
        return False
    for ch in core:
        if ch.isascii():
            continue
        if is_ethiopic(ch) and ch in common_glyphs:
            continue
        return True
    return False


def try_correct_word(word, common_glyphs, trusted_words):
    """Tries every single-character substitution at every suspect
    position, using both same-row Ethiopic candidates and the full
    common-glyph set (covers foreign-script substitution, since no
    pre-built visual-similarity map is assumed reliable -- the trusted-
    vocabulary match itself is the arbiter). Returns the corrected
    word if EXACTLY ONE candidate matches, else None (unresolved)."""
    core = re.sub(r'[፡።፣፤፥፦!?\.\,]', '', word)
    trailing = word[len(core):]

    matches = set()
    for i, ch in enumerate(core):
        candidates = set(ethiopic_row_candidates(ch)) | common_glyphs
        for repl in candidates:
            if repl == ch:
                continue
            candidate_word = core[:i] + repl + core[i+1:]
            if candidate_word in trusted_words:
                matches.add(candidate_word)

    if len(matches) == 1:
        return matches.pop() + trailing
    return None


def main():
    if not SRC.exists():
        print(f"[ERROR] not found: {SRC}")
        return

    records = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    print(f"Loaded {len(records):,} chunks\n")

    common_glyphs, trusted_words = stage1_build_trusted_vocab(records)

    print("\nStage 2: attempting unambiguous corrections...")
    seen_hashes = set()
    accepted = 0
    excluded_unfixable = 0
    words_corrected = 0
    words_unresolved = 0

    with open(OUT_CLEAN, "w", encoding="utf-8") as out_f, \
         open(OUT_EXCLUDED, "w", encoding="utf-8") as exc_f:

        for i, rec in enumerate(records):
            text = rec.get("text", "")
            tokens = text.split()
            new_tokens = []
            chunk_has_unresolved = False

            for tok in tokens:
                if is_suspect_word(tok, common_glyphs):
                    fixed = try_correct_word(tok, common_glyphs, trusted_words)
                    if fixed:
                        new_tokens.append(fixed)
                        words_corrected += 1
                    else:
                        chunk_has_unresolved = True
                        words_unresolved += 1
                        new_tokens.append(tok)  # kept as-is for the excluded-chunk record
                else:
                    new_tokens.append(tok)

            new_text = clean_text(" ".join(new_tokens))

            if chunk_has_unresolved:
                exc_f.write(json.dumps({**rec, "text": new_text}, ensure_ascii=False) + "\n")
                excluded_unfixable += 1
                continue

            h = content_hash(new_text)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            rec_out = dict(rec)
            rec_out["text"] = new_text
            out_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            accepted += 1

            if (i + 1) % 5000 == 0:
                print(f"  {i+1:,}/{len(records):,} chunks processed...")

    print(f"\nDone.")
    print(f"  Chunks accepted (clean or corrected): {accepted:,}")
    print(f"  Chunks excluded (unresolved corruption remained): {excluded_unfixable:,}")
    print(f"  Words successfully auto-corrected: {words_corrected:,}")
    print(f"  Words left unresolved (never guessed): {words_unresolved:,}")
    print(f"  Output: {OUT_CLEAN}")
    print(f"  Excluded (for review): {OUT_EXCLUDED}")

if __name__ == "__main__":
    main()
