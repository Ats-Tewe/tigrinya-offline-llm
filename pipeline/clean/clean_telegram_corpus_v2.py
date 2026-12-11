"""
Full-Corpus Cleaning v2: telegram_s2_training_ready.jsonl
=====================================================================
Extends scripts/clean_telegram_corpus.py (v1) to fix a specific blind
spot discovered by direct corpus analysis (2026-07-23):

v1's detection trigger is "does this word contain a RARE Ethiopic
glyph?" -- correctly catches nonsense characters, but structurally
CANNOT catch true confusable-pair errors (e.g. de/dwa: 12F0/12EF,
same-consonant-family order confusions), because both members of a
genuine confusable pair are typically each individually common,
legitimate letters. Confirmed on real sample data: for 5 of 7 pairs
flagged by the project owner, BOTH characters exceed v1's
COMMON_GLYPH_THRESHOLD, making v1 blind to them by design, not bug.

WHAT'S NEW IN v2 (all still 100% self-bootstrapped from this corpus's
own statistics -- NO external dictionary, per this project's existing
precedent that external-dictionary-based correction caused a prior
contamination incident):

  1. WORD-FREQUENCY-RATIO CONFUSABLE CORRECTION (replaces the rarity
     trigger for this class of error). For every word, try every
     same-consonant-family ("same-row", derived by code-point
     arithmetic, never hand-typed) single- AND double-position
     substitution. If exactly one candidate has a full-corpus
     frequency ratio far above the empirically-determined threshold
     (see diagnostic step below) relative to the original word, and
     the original word's own frequency is below a "well-established"
     floor, apply the correction. A genuinely common word is never
     force-corrected just because a confusable substitution exists.

  2. TWO-POSITION SIMULTANEOUS SUBSTITUTION. v1 only tried one wrong
     character per word. Confirmed necessary on real data: e.g. a
     word with BOTH a wrong 4th-order-vs-2nd-order AND a wrong
     4th-order-vs-6th-order character in the same word (two
     simultaneous confusable substitutions) has ZERO single-position
     candidates that resolve it, but its correct 2-position-fixed form
     was 200x more frequent in the corpus sample used to validate this
     approach.

  3. SELF-BOOTSTRAPPED WORD SEGMENTATION for merged words (e.g. two or
     three real words concatenated with no space). Uses a dynamic-
     programming word-break search against the SAME trusted vocabulary
     Stage 1 already builds -- no external dictionary. A merged blob
     is only split if EVERY resulting piece is in the trusted
     vocabulary; ambiguous or partial segmentations are left alone.
     Only attempted on words unusually long relative to the corpus's
     own trusted-word length distribution (computed empirically, not
     guessed), to avoid mis-splitting legitimate long words.

DIAGNOSTIC-FIRST DESIGN (same discipline as v1 and this project's
other cleaning scripts): run with --diagnostic first. It reports the
actual distribution of frequency ratios and word-length statistics
from the FULL corpus so thresholds can be confirmed/adjusted BEFORE
any correction is applied at scale -- do not skip this step.

Output (new files, v1's outputs are left untouched):
  telegram_s2_CLEANED_v2.jsonl
  telegram_s2_excluded_unfixable_v2.jsonl
  telegram_s2_v2_diagnostic_report.json   (only in --diagnostic mode)

Usage:
    python scripts/clean_telegram_corpus_v2.py --diagnostic
    python scripts/clean_telegram_corpus_v2.py --run
"""

import json
import re
import sys
import hashlib
import argparse
import itertools
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2" / "telegram_s2_training_ready.jsonl"
OUT_DIR = SRC.parent
OUT_CLEAN = OUT_DIR / "telegram_s2_CLEANED_v2.jsonl"
OUT_EXCLUDED = OUT_DIR / "telegram_s2_excluded_unfixable_v2.jsonl"
OUT_CORRECTIONS_LOG = OUT_DIR / "telegram_s2_corrections_log_v2.jsonl"
DIAGNOSTIC_REPORT = OUT_DIR / "telegram_s2_v2_diagnostic_report.json"

ETHIOPIC_RANGES = [(0x1200, 0x137F), (0x1380, 0x139F)]
# Ethiopic numerals (verified via unicodedata, not assumed) -- these
# represent NUMBERS, not syllables, and must never go through same-row
# substitution: changing \u1373 (twenty) to \u1372 (ten) via the row-
# candidate mechanism silently changes a fact in the text, not a
# spelling. Confirmed as a real occurring bug (2026-07-23) via the
# random-sample overcorrection check: \u1373 -> \u1372 was applied to
# real corpus text before this exclusion was added.
ETHIOPIC_NUMERAL_RANGE = (0x1369, 0x137C)
PUNCT_CODEPOINTS = [0x1361, 0x1362, 0x1363, 0x1364, 0x1365, 0x1366]  # Ethiopic word/section/etc separators
PUNCT_CHARS = set(chr(cp) for cp in PUNCT_CODEPOINTS) | set(".,!?")

# Default thresholds -- CONFIRM against --diagnostic output before
# trusting a --run. These are starting points, not final values.
DEFAULT_RATIO_THRESHOLD = 150.0      # generic same-row candidates: strict (many row-variants are real distinct words, confirmed 2026-07-23 via corpus mining; raised again same day after finding a residual real-word confusion at 60x)
DEFAULT_CONFIRMED_PAIR_RATIO_THRESHOLD = 8.0   # confirmed-pair candidates: lenient (substitution itself already cross-validated)
DEFAULT_MIN_CANDIDATE_FREQ = 20     # candidate must appear at least this often corpus-wide
DEFAULT_MAX_ORIGINAL_FREQ = 50      # only correct words that are themselves this rare or rarer
DEFAULT_MERGE_MIN_LENGTH = 12       # only attempt word-segmentation on words at least this long
DEFAULT_SEGMENTATION_MIN_PIECE_FREQ = 30   # segmentation-eligible words need this corpus frequency, much higher than the old 5 -- raised 2026-07-23 after finding that low-frequency incidental fragments (repeated OCR/formatting artifacts, not real words) were qualifying as valid word-break targets under the old bar
DEFAULT_SEGMENTATION_MIN_PIECES = 3   # require at least 3 pieces, not 2 -- raised 2026-07-23: 2-piece splits are the highest-risk case for "two short real words coincidentally match" false positives; a genuinely merged blob is usually 3+ words anyway based on real examples reviewed

# Confirmed OCR-confusion pairs: characters copied verbatim from the
# project owner's messages (original bug report + corpus-mining review),
# never hand-typed from memory. Two categories combined here:
#   (a) the 7 pairs the project owner directly flagged as OCR corruption
#       in their original bug report
#   (b) pairs discovered via corpus mining (recurring substitution across
#       many independent word-pairs) and reviewed/confirmed 2026-07-23
# 2026-07-23 correction: an earlier version of this list only included
# category (b) and dropped several of category (a), including three
# pairs that are cross-row (verified via code-point arithmetic, not
# assumed) and therefore completely unreachable by the generic same-row
# candidate generator -- meaning they could never have been fixed at all
# until this correction. See each tuple's comment for which category and
# row-relationship it has; do not add human-readable glyph examples to
# these comments by hand -- an earlier attempt at exactly that introduced
# a second transcription error in this same file.
CONFIRMED_PAIRS = [
    ("\u12ef", "\u12f0"),  # cross-row, category (a)
    ("\u1207", "\u1208"),  # same-row, category (a) + (b)
    ("\u12d2", "\u12d3"),  # same-row, category (a)
    ("\u12dc", "\u12dd"),  # same-row, category (a) + (b)
    ("\u12b6", "\u12b8"),  # cross-row, category (a)
    ("\u12f4", "\u12f5"),  # same-row, category (a)
    ("\u12d7", "\u12d8"),  # cross-row, category (a) -- previously dropped by mistake
    ("\u1308", "\u130d"),  # category (b)
    ("\u12a8", "\u12ad"),  # category (b)
    ("\u12c9", "\u12cd"),  # category (b)
    ("\u12d8", "\u12dd"),  # category (b) -- note: distinct pair from the \u12d7/\u12d8 entry above
    ("\u1347", "\u1348"),  # cross-row, found via LLM-assist spot-check 2026-07-26 (common word for "general")
    ("\u05db", "\u12a8"),  # cross-SCRIPT (Hebrew Kaf vs Ethiopic Ka), same spot-check -- visually similar, not a row-arithmetic pair
]

# Patterns explicitly reviewed during corpus mining (2026-07-23) and
# judged LIKELY GENUINE TIGRINYA GRAMMAR (suffix/conjugation variants),
# not OCR corruption -- e.g. the \u1271/\u1275 pair turned out to be a
# possessive-vs-plain-plural suffix distinction, not a typo pair. These
# were correctly kept out of CONFIRMED_PAIRS, but the generic same-row
# candidate path could still independently reach the same substitution
# if its frequency ratio happened to clear the strict threshold --
# confirmed as a real occurring bug via random-sample review (a
# possessive suffix silently dropped from a real word). This blocklist
# stops the generic path from ever proposing these specific pairs,
# closing that gap explicitly rather than relying on the ratio
# threshold alone. Escapes below were verified programmatically against
# the original mining-table source text, not hand-typed -- an earlier
# draft of this exact list had errors in nearly every entry.
SUSPECTED_GRAMMAR_PAIRS = [
    ("\u12a0", "\u12a5"),
    ("\u1271", "\u1275"),
    ("\u1230", "\u1235"),
    ("\u12a0", "\u12a3"),
    ("\u120b", "\u12a3"),
    ("\u1260", "\u1265"),
    ("\u1273", "\u1275"),
    ("\u12dd", "\u1265"),
    ("\u1208", "\u120d"),
    ("\u1295", "\u1265"),
    ("\u120c", "\u120d"),
    ("\u1209", "\u120d"),
    ("\u1295", "\u12ed"),
    ("\u1275", "\u12ed"),
    ("\u1263", "\u1265"),
    ("\u1229", "\u122d"),
    ("\u1261", "\u1265"),
    ("\u120e", "\u1208"),
]


def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def is_ethiopic_numeral(ch):
    cp = ord(ch)
    return ETHIOPIC_NUMERAL_RANGE[0] <= cp <= ETHIOPIC_NUMERAL_RANGE[1]


def is_ethiopic_syllable(ch):
    """Ethiopic and not a numeral -- the only characters eligible for
    same-row substitution. Numerals must never be treated as syllable
    order-variants (see ETHIOPIC_NUMERAL_RANGE comment above)."""
    return is_ethiopic(ch) and not is_ethiopic_numeral(ch)


def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def ethiopic_row_candidates(ch):
    """Same-consonant-family, different-order candidates, derived
    purely from the block's regular 8-wide row structure -- no
    hand-typed character lists. Excludes numerals (see
    ETHIOPIC_NUMERAL_RANGE) -- numerals are not part of the syllable
    order system and must never be substituted like one."""
    if not is_ethiopic_syllable(ch):
        return []
    cp = ord(ch)
    row_base = ((cp - 0x1200) // 8) * 8 + 0x1200
    return [chr(row_base + i) for i in range(7)]


def content_hash(t):
    return hashlib.md5(re.sub(r"\s+", " ", t).strip().encode()).hexdigest()


def load_records():
    records = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    return records


def build_word_freq(records):
    word_freq = Counter()
    for rec in records:
        for tok in rec.get("text", "").split():
            core = strip_punct(tok)
            if core:
                word_freq[core] += 1
    return word_freq


def generate_confusable_candidates(word, max_positions=2):
    """All words reachable by substituting 1 or 2 positions with
    same-row alternatives. Kept to max 2 simultaneous positions --
    the combinatorial space is still small per word (each position
    has up to 6 alternatives), and 3+-simultaneous corruption in one
    word is rare enough that leaving those unresolved (never guessed)
    is the right call rather than expanding the search space further.

    Returns a dict: candidate_word -> "confirmed" | "generic", so the
    caller can apply the appropriate (lenient vs strict) threshold.
    Confirmed-pair substitutions take priority in the tag if a
    candidate is reachable both ways.
    """
    ethiopic_positions = [i for i, c in enumerate(word) if is_ethiopic(c)]
    candidates = {}

    def consider(cand, tag):
        if cand == word:
            return
        if candidates.get(cand) != "confirmed":
            candidates[cand] = tag

    # Single-position: generic same-row. Deliberately EXCLUDES the
    # word's final character position -- confirmed via two independent
    # random-sample reviews (2026-07-23) that essentially every
    # problematic generic-path overcorrection changed the LAST
    # character of the word (a possessive suffix dropped, a plural
    # marker changed, etc. -- see corrections_log entries flagged
    # during manual review for exact examples rather than retyping
    # them here).
    # This isn't coincidence: Tigrinya marks possession/number/person
    # via vowel-order alternation at the end of a word -- the exact
    # same mechanism (same-row substitution) that also describes OCR
    # confusion. A fixed blocklist of specific pairs can't keep up with
    # this (it's a positional pattern, not a finite pair list), so the
    # generic path is restricted to stem-internal positions only.
    # CONFIRMED_PAIRS still applies at any position, including final --
    # those have independent corpus evidence specifically distinguishing
    # them from grammar, unlike an unconfirmed same-row guess.
    for i in ethiopic_positions:
        if i == len(word) - 1:
            continue
        ch = word[i]
        for repl in ethiopic_row_candidates(ch):
            if repl == ch:
                continue
            if (ch, repl) in SUSPECTED_GRAMMAR_PAIRS or (repl, ch) in SUSPECTED_GRAMMAR_PAIRS:
                continue
            consider(word[:i] + repl + word[i+1:], "generic")

    # Single-position: confirmed pairs (bidirectional)
    for i in ethiopic_positions:
        ch = word[i]
        for rare, common in CONFIRMED_PAIRS:
            if ch == rare:
                consider(word[:i] + common + word[i+1:], "confirmed")
            elif ch == common:
                consider(word[:i] + rare + word[i+1:], "confirmed")

    # All-occurrences: confirmed pairs (handles a word where the SAME
    # confusable character appears more than once, e.g. two occurrences
    # of one bad glyph in one word -- a single-position search alone
    # can never resolve that case, but replacing every occurrence at
    # once is a natural, still-narrow extension since it only ever
    # applies a pair we already have independent corpus evidence for.
    for rare, common in CONFIRMED_PAIRS:
        if rare in word:
            consider(word.replace(rare, common), "confirmed")
        if common in word:
            consider(word.replace(common, rare), "confirmed")

    # All matching confirmed pairs applied simultaneously (handles a
    # word with two or more DIFFERENT confirmed-pair errors at once --
    # e.g. one word containing both a wrong \u12f4/\u12f5-type error AND
    # a wrong \u12d7/\u12d8-type error in different positions). Still
    # narrow and safe: only ever substitutes characters we already have
    # independent corpus evidence for, just all of them at once rather
    # than one at a time.
    combined = word
    any_applied = False
    for rare, common in CONFIRMED_PAIRS:
        if rare in combined:
            combined = combined.replace(rare, common)
            any_applied = True
    if any_applied:
        consider(combined, "confirmed")

    # Two-position simultaneous substitution is intentionally NOT
    # offered for generic (non-confirmed-pair) same-row candidates.
    # Confirmed via random-sample review (2026-07-23): this combination
    # produced real overcorrections on live corpus text -- e.g. a verb
    # form silently replaced by an unrelated noun ("world"), pronoun
    # gender changed, and grammatical suffixes silently dropped -- all
    # cases where two coincidental same-row substitutions happened to
    # land on a different real, common word rather than fixing a typo.
    # A single generic substitution is still comparatively low-risk
    # (needed for the objectively-rare-glyph trigger case); stacking
    # two unconfirmed guesses at once crossed from "correction" into
    # "coincidence-driven word replacement." Two-position substitution
    # remains available for CONFIRMED pairs above, where each individual
    # substitution already has independent corpus evidence behind it.

    return candidates


def run_diagnostic():
    print("Loading corpus...")
    records = load_records()
    print(f"Loaded {len(records):,} chunks\n")

    word_freq = build_word_freq(records)
    print(f"Unique words: {len(word_freq):,}\n")

    print("Sampling confusable-candidate frequency ratios across the corpus...")
    print("(This checks every word with 2+ Ethiopic characters against its")
    print(" same-row candidates -- may take a while on the full corpus.)\n")

    ratios = []
    checked = 0
    for word, freq in word_freq.items():
        core = strip_punct(word)
        if len(core) < 2 or freq > DEFAULT_MAX_ORIGINAL_FREQ * 4:
            continue  # skip already-common words, not correction targets
        checked += 1
        candidates = generate_confusable_candidates(core, max_positions=2)
        best_candidate_freq = 0
        for cand in candidates:
            f = word_freq.get(cand, 0)
            if f > best_candidate_freq:
                best_candidate_freq = f
        if best_candidate_freq > 0 and freq > 0:
            ratios.append(best_candidate_freq / freq)

    ratios.sort(reverse=True)
    print(f"Checked {checked:,} low-frequency words, found {len(ratios):,} with at least one candidate present in the vocabulary.\n")

    if ratios:
        import statistics
        print("Ratio distribution (best-candidate-freq / original-freq):")
        for pct in [50, 75, 90, 95, 99]:
            idx = int(len(ratios) * (1 - pct / 100))
            idx = max(0, min(idx, len(ratios) - 1))
            print(f"  {pct}th percentile (from top): {ratios[idx]:.1f}x")
        print(f"  max: {ratios[0]:.1f}x   median: {statistics.median(ratios):.1f}x")

    word_lengths = [len(strip_punct(w)) for w, f in word_freq.items() if f >= 5]
    word_lengths.sort()
    if word_lengths:
        import statistics
        print(f"\nTrusted-ish word length distribution (freq>=5 words):")
        print(f"  median: {statistics.median(word_lengths)}  95th pct: {word_lengths[int(len(word_lengths)*0.95)]}  99th pct: {word_lengths[int(len(word_lengths)*0.99)]}")
        print(f"  (informs DEFAULT_MERGE_MIN_LENGTH -- currently {DEFAULT_MERGE_MIN_LENGTH})")

    report = {
        "total_chunks": len(records),
        "unique_words": len(word_freq),
        "words_checked_for_confusable_candidates": checked,
        "words_with_candidate": len(ratios),
        "ratio_percentiles": {str(p): ratios[max(0, min(int(len(ratios)*(1-p/100)), len(ratios)-1))] for p in [50,75,90,95,99]} if ratios else {},
        "word_length_median": statistics.median(word_lengths) if word_lengths else None,
        "word_length_95pct": word_lengths[int(len(word_lengths)*0.95)] if word_lengths else None,
    }
    with open(DIAGNOSTIC_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nDiagnostic report written: {DIAGNOSTIC_REPORT}")
    print("\nREVIEW THIS before running --run. Adjust DEFAULT_RATIO_THRESHOLD,")
    print("DEFAULT_MAX_ORIGINAL_FREQ, and DEFAULT_MERGE_MIN_LENGTH at the top")
    print("of this script if the distribution suggests different values --")
    print("look for a natural gap between 'clearly a typo' ratios and")
    print("'plausibly two real words' ratios, the same way v1's")
    print("COMMON_GLYPH_THRESHOLD was chosen from a real gap in glyph counts.")


def try_confusable_correction(word, word_freq, common_glyphs, ratio_threshold, confirmed_ratio_threshold, min_candidate_freq, max_original_freq):
    core = strip_punct(word)
    trailing = word[len(core):]
    freq = word_freq.get(core, 0)

    # A word containing an objectively rare/foreign glyph can never be
    # "well-established" in the sense max_original_freq is meant to
    # protect (real Tigrinya words use common Tigrinya letters) -- so
    # the frequency ceiling only applies when the word looks entirely
    # normal at the glyph level and we're relying purely on relative
    # word-frequency evidence (the new, more speculative signal this
    # version adds). This matches v1's behavior for the objectively-rare-
    # glyph case (always attempt correction, no frequency ceiling) while
    # keeping the new ceiling for the new, riskier correction path.
    contains_rare_glyph = any(
        is_ethiopic(c) and c not in common_glyphs for c in core
    )
    if not contains_rare_glyph and freq > max_original_freq:
        return None  # only gate the purely-frequency-driven correction path

    candidates = generate_confusable_candidates(core, max_positions=2)
    best = None
    best_freq = 0
    best_tag = None
    tied = False
    for cand, tag in candidates.items():
        f = word_freq.get(cand, 0)
        if f < min_candidate_freq:
            continue
        if f > best_freq:
            best = cand
            best_freq = f
            best_tag = tag
            tied = False
        elif f == best_freq and f > 0:
            tied = True

    if best is None or tied:
        return None

    # Objectively-rare-glyph words: accept the unique best candidate
    # outright (matches v1's "exactly one match" logic) -- no ratio
    # gate needed since the trigger itself (a rare/foreign character)
    # is already strong evidence something is wrong.
    if contains_rare_glyph:
        return best + trailing

    # Otherwise (the new correction path): require the ratio threshold
    threshold = confirmed_ratio_threshold if best_tag == "confirmed" else ratio_threshold
    if freq > 0 and best_freq / freq < threshold:
        return None
    if freq == 0 and best_freq < min_candidate_freq:
        return None

    return best + trailing


def try_word_segmentation(word, trusted_words, min_length, min_pieces):
    core = strip_punct(word)
    if len(core) < min_length or core in trusted_words:
        return None

    n = len(core)
    # dp[i] = list of trusted words forming core[:i], or None if impossible
    dp = [None] * (n + 1)
    dp[0] = []
    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i):  # cap piece length at 20 for speed
            if dp[j] is None:
                continue
            piece = core[j:i]
            if piece in trusted_words:
                if dp[i] is None or len(dp[j]) + 1 < len(dp[i]):
                    dp[i] = dp[j] + [piece]
    if dp[n] is None or len(dp[n]) < min_pieces:
        return None
    return " ".join(dp[n])


def run_correction(ratio_threshold, confirmed_ratio_threshold, min_candidate_freq, max_original_freq, merge_min_length, segmentation_min_piece_freq, segmentation_min_pieces):
    print("Loading corpus...")
    records = load_records()
    print(f"Loaded {len(records):,} chunks\n")

    print("Stage 1: building self-bootstrapped trusted vocabulary...")
    word_freq = build_word_freq(records)
    common_glyphs = set()
    glyph_freq = Counter()
    for rec in records:
        for ch in rec.get("text", ""):
            if is_ethiopic(ch):
                glyph_freq[ch] += 1
    common_glyphs = {g for g, n in glyph_freq.items() if n >= 1000}

    trusted_words = set()
    for word, freq in word_freq.items():
        if freq < segmentation_min_piece_freq:
            continue
        core = strip_punct(word)
        # Minimum length 2 (garbage-split fix) and a much higher
        # frequency bar than the general trusted vocabulary (see
        # DEFAULT_SEGMENTATION_MIN_PIECE_FREQ) -- confirmed via
        # random-sample review (2026-07-23) that low-frequency
        # incidental fragments (repeated formatting/OCR artifacts that
        # happen to look word-shaped) were qualifying as segmentation
        # targets under the old freq>=5 bar, causing real words to be
        # wrongly split into nonsense or into other real-but-wrong
        # pieces.
        if core and len(core) >= 2 and all(is_ethiopic(c) and c in common_glyphs for c in core):
            trusted_words.add(core)
    print(f"  Trusted vocabulary (segmentation-eligible, freq>={segmentation_min_piece_freq}): {len(trusted_words):,} words\n")

    print("Stage 2: confusable-pair correction + word segmentation...")
    seen_hashes = set()
    accepted = 0
    excluded = 0
    confusable_fixes = 0
    segmentation_fixes = 0

    with open(OUT_CLEAN, "w", encoding="utf-8") as out_f, \
         open(OUT_EXCLUDED, "w", encoding="utf-8") as exc_f, \
         open(OUT_CORRECTIONS_LOG, "w", encoding="utf-8") as log_f:

        for i, rec in enumerate(records):
            text = rec.get("text", "")
            tokens = text.split()
            new_tokens = []
            chunk_has_unresolved = False

            for tok in tokens:
                core = strip_punct(tok)
                trailing = tok[len(core):]

                # Try segmentation first (only fires on unusually long,
                # not-already-trusted words)
                seg = try_word_segmentation(core, trusted_words, merge_min_length, segmentation_min_pieces)
                if seg:
                    new_tokens.append(seg + trailing)
                    segmentation_fixes += 1
                    log_f.write(json.dumps({"chunk": i, "method": "segmentation", "before": tok, "after": seg + trailing}, ensure_ascii=False) + "\n")
                    continue

                # Try confusable-pair correction
                fixed = try_confusable_correction(
                    tok, word_freq, common_glyphs, ratio_threshold, confirmed_ratio_threshold, min_candidate_freq, max_original_freq
                )
                if fixed:
                    new_tokens.append(fixed)
                    confusable_fixes += 1
                    log_f.write(json.dumps({"chunk": i, "method": "confusable", "before": tok, "after": fixed}, ensure_ascii=False) + "\n")
                    continue

                # Not corrected -- check if it's still suspect (foreign
                # script / rare uncommon-glyph character with no fix)
                if core and any((not c.isascii()) and not (is_ethiopic(c) and c in common_glyphs) for c in core):
                    chunk_has_unresolved = True
                new_tokens.append(tok)

            new_text = re.sub(r"\s+", " ", " ".join(new_tokens)).strip()

            if chunk_has_unresolved:
                exc_f.write(json.dumps({**rec, "text": new_text}, ensure_ascii=False) + "\n")
                excluded += 1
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
    print(f"  Chunks accepted: {accepted:,}")
    print(f"  Chunks excluded (unresolved corruption remained): {excluded:,}")
    print(f"  Words fixed via confusable-pair correction: {confusable_fixes:,}")
    print(f"  Words fixed via self-bootstrapped segmentation: {segmentation_fixes:,}")
    print(f"  Output: {OUT_CLEAN}")
    print(f"  Excluded (candidates for the LLM-assist pass): {OUT_EXCLUDED}")
    print(f"  Corrections log (for spot-checking): {OUT_CORRECTIONS_LOG}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", action="store_true", help="Report frequency-ratio distribution, do not modify anything")
    parser.add_argument("--run", action="store_true", help="Run the actual correction pass")
    parser.add_argument("--ratio-threshold", type=float, default=DEFAULT_RATIO_THRESHOLD)
    parser.add_argument("--confirmed-ratio-threshold", type=float, default=DEFAULT_CONFIRMED_PAIR_RATIO_THRESHOLD)
    parser.add_argument("--min-candidate-freq", type=int, default=DEFAULT_MIN_CANDIDATE_FREQ)
    parser.add_argument("--max-original-freq", type=int, default=DEFAULT_MAX_ORIGINAL_FREQ)
    parser.add_argument("--merge-min-length", type=int, default=DEFAULT_MERGE_MIN_LENGTH)
    parser.add_argument("--segmentation-min-piece-freq", type=int, default=DEFAULT_SEGMENTATION_MIN_PIECE_FREQ)
    parser.add_argument("--segmentation-min-pieces", type=int, default=DEFAULT_SEGMENTATION_MIN_PIECES)
    args = parser.parse_args()

    if not SRC.exists():
        print(f"[ERROR] not found: {SRC}")
        sys.exit(1)

    if args.diagnostic:
        run_diagnostic()
    elif args.run:
        run_correction(args.ratio_threshold, args.confirmed_ratio_threshold, args.min_candidate_freq, args.max_original_freq, args.merge_min_length, args.segmentation_min_piece_freq, args.segmentation_min_pieces)
    else:
        parser.error("Pass --diagnostic first, review the report, then --run")


if __name__ == "__main__":
    main()
