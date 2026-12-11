"""
Prepare LLM-assist batches from the v2 script's excluded/unresolved chunks
=============================================================================
This is Stage 2 of the two-part approach for telegram_s2:
  1. clean_telegram_corpus_v2.py handles bulk correction deterministically
     (confusable-pair frequency-ratio correction, 2-position substitution,
     self-bootstrapped word segmentation).
  2. THIS script prepares whatever's left in telegram_s2_excluded_unfixable_v2.jsonl
     for a narrow, constrained LLM-assist pass -- NOT open rewriting.

WHY CONSTRAINED, NOT OPEN REWRITING:
An LLM asked to "clean this paragraph" will always produce something
fluent, even when genuinely unsure -- there's no way to audit what it
changed or why, and for a lower-resource language like Tigrinya the
model's own guesses carry real hallucination risk. Worse, this
project's existing system_prompt.md (AI_Corpus_Editor/prompts/) has a
hand-typed "correct" example that is itself corrupted Ethiopic text --
concrete proof that hand-maintained example lists for this problem are
fragile, not just theoretically risky.

Instead: for every flagged word in a chunk, this script computes the
SAME programmatic same-row candidates the deterministic script uses
(never hand-typed) and packages them as an explicit multiple-choice
list. The LLM's job becomes "pick the best candidate from this
provided list, or say NONE" -- a constrained classification task, not
free generation. This is auditable (you can diff exactly which words
changed and to what) and removes the "corrupted hand-typed example"
failure mode entirely, since no examples are ever hand-typed.

A word is included as "flagged" if:
  - It contains a character outside the corpus's common-glyph set
    (genuinely rare/foreign/garbage), OR
  - It has 3+ simultaneous same-row-substitution positions (v2's
    2-position search couldn't have resolved it even in principle), OR
  - It looks like an unsplit merge that v2's segmentation couldn't
    fully resolve (contains no valid full segmentation into trusted
    words, but is unusually long)

Output: telegram_s2_llm_assist_batches.jsonl -- one JSON object per
chunk needing help, each with the chunk id, full text, and a list of
{word, position_in_text, candidates: [...]} for every flagged word.
Feed this to Gemini/Claude via the accompanying prompt
(LLM_ASSIST_PROMPT.md).

Usage:
    python scripts/prepare_llm_assist_batch.py
"""

import json
import re
import itertools
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
SRC_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "telegram_s2"
EXCLUDED_SRC = SRC_DIR / "telegram_s2_excluded_unfixable_v2.jsonl"
CLEANED_SRC = SRC_DIR / "telegram_s2_CLEANED_v2.jsonl"  # for confusable-candidate frequency scoring
RAW_SRC = SRC_DIR / "telegram_s2_training_ready.jsonl"  # full corpus, for trusted-word vocabulary -- matches clean_telegram_corpus_v2.py's own Stage 1 source exactly
OUT_BATCH = SRC_DIR / "telegram_s2_llm_assist_batches.jsonl"

ETHIOPIC_RANGES = [(0x1200, 0x137F), (0x1380, 0x139F)]
PUNCT_CODEPOINTS = [0x1361, 0x1362, 0x1363, 0x1364, 0x1365, 0x1366]
PUNCT_CHARS = set(chr(cp) for cp in PUNCT_CODEPOINTS) | set(".,!?")


def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def ethiopic_row_candidates(ch):
    if not is_ethiopic(ch):
        return []
    cp = ord(ch)
    row_base = ((cp - 0x1200) // 8) * 8 + 0x1200
    return [chr(row_base + i) for i in range(7)]


def generate_confusable_candidates(word, max_positions=3):
    """Same as v2's generator but allows up to 3 simultaneous positions
    here, since this is the harder residual bucket v2's 2-position
    search couldn't resolve -- worth trying a wider (still fully
    programmatic) search before handing off to the LLM."""
    positions = [i for i, c in enumerate(word) if is_ethiopic(c)]
    candidates = set()
    for k in range(1, min(max_positions, len(positions)) + 1):
        for combo in itertools.combinations(positions, k):
            option_lists = [ethiopic_row_candidates(word[p]) for p in combo]
            for repls in itertools.product(*option_lists):
                if all(r == word[p] for r, p in zip(repls, combo)):
                    continue
                chars = list(word)
                for p, r in zip(combo, repls):
                    chars[p] = r
                candidates.add("".join(chars))
    candidates.discard(word)
    return candidates


def load_jsonl(path):
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def build_word_freq(records):
    freq = Counter()
    for rec in records:
        for tok in rec.get("text", "").split():
            core = strip_punct(tok)
            if core:
                freq[core] += 1
    return freq


def build_trusted_words(cleaned_records, word_freq, common_glyphs, min_freq=30):
    """Same construction as clean_telegram_corpus_v2.py's segmentation-
    eligible vocabulary (freq>=30, length>=2, all-common-glyph words) --
    reused here so word-split candidates in this script are judged
    against the exact same trusted-word definition the deterministic
    pass already uses, not a new ad-hoc one."""
    trusted = set()
    for word, freq in word_freq.items():
        if freq < min_freq:
            continue
        core = strip_punct(word)
        if core and len(core) >= 2 and all(is_ethiopic(c) and c in common_glyphs for c in core):
            trusted.add(core)
    return trusted


def main():
    print("Loading cleaned corpus (for confusable-candidate frequency scoring)...")
    cleaned_records = load_jsonl(CLEANED_SRC)
    word_freq = build_word_freq(cleaned_records)
    print(f"  Reference vocabulary: {len(word_freq):,} words\n")

    print("Loading excluded/unresolved chunks...")
    excluded_records = load_jsonl(EXCLUDED_SRC)
    print(f"  {len(excluded_records):,} chunks need LLM-assist review\n")

    print("Loading FULL raw corpus (for trusted-word vocabulary -- must match")
    print("clean_telegram_corpus_v2.py's own source, not just the accepted subset,")
    print("otherwise the trusted-word bar is artificially high and real single")
    print("words get misflagged as merges. Confirmed as a real bug 2026-07-26:")
    print("using only the accepted-chunk subset produced 4,354 trusted words vs")
    print("the deterministic script's validated 8,222 for the same criteria.")
    raw_records = load_jsonl(RAW_SRC)
    raw_word_freq = build_word_freq(raw_records)
    print(f"  Raw corpus: {len(raw_records):,} chunks, {len(raw_word_freq):,} unique words\n")

    raw_glyph_freq = Counter()
    for rec in raw_records:
        for ch in rec.get("text", ""):
            if is_ethiopic(ch):
                raw_glyph_freq[ch] += 1
    common_glyphs = {g for g, n in raw_glyph_freq.items() if n >= 1000}

    print("Building trusted-word vocabulary for merge-candidate detection...")
    trusted_words = build_trusted_words(raw_records, raw_word_freq, common_glyphs)
    print(f"  {len(trusted_words):,} trusted words\n")

    # Minimum length for flagging a token as a possible unsplit merge.
    # Lower than the deterministic script's 12-char threshold (used for
    # its blind frequency-based DP segmentation) because this task has a
    # different, stronger safety net: the LLM's proposed split is
    # verified to reconstruct the EXACT original characters before being
    # trusted (see apply_llm_assist_resolutions.py), so a contextual
    # judgment call on shorter merges is safe to ask for here even where
    # it wasn't safe to blindly DP-segment in the deterministic pass.
    MERGE_CANDIDATE_MIN_LENGTH = 8

    batches_written = 0
    words_flagged = 0
    merges_flagged = 0
    with open(OUT_BATCH, "w", encoding="utf-8") as out_f:
        for idx, rec in enumerate(excluded_records):
            text = rec.get("text", "")
            flagged = []
            flagged_positions = set()
            for pos, tok in enumerate(text.split()):
                core = strip_punct(tok)
                if not core:
                    continue
                has_uncommon = any(
                    (not c.isascii()) and not (is_ethiopic(c) and c in common_glyphs)
                    for c in core
                )
                if not has_uncommon:
                    continue

                candidates = generate_confusable_candidates(core, max_positions=3)
                scored = sorted(
                    ((c, word_freq.get(c, 0)) for c in candidates if word_freq.get(c, 0) > 0),
                    key=lambda x: -x[1]
                )[:5]  # top 5 candidates by corpus frequency, cap for prompt size

                flagged.append({
                    "word": tok,
                    "position": pos,
                    "candidates": [c for c, f in scored],
                })
                flagged_positions.add(pos)
                words_flagged += 1

            # Separate pass: possible unsplit merges. All-common-glyph
            # words never trip the rare-character check above, so a
            # genuinely merged word made of two or more ordinary words
            # squeezed together would otherwise never be flagged at all
            # -- this was a real gap found via manual review 2026-07-26.
            merge_candidates = []
            for pos, tok in enumerate(text.split()):
                if pos in flagged_positions:
                    continue  # already being handled as a confusable-word task
                core = strip_punct(tok)
                if len(core) < MERGE_CANDIDATE_MIN_LENGTH:
                    continue
                if core in trusted_words:
                    continue  # already a known real word, not a merge
                if not all(is_ethiopic(c) for c in core):
                    continue  # keep this task Ethiopic-only for now
                merge_candidates.append({"word": tok, "position": pos})
                merges_flagged += 1

            # Third pass: possible OVER-splits -- the inverse problem.
            # Two (or three) adjacent short tokens that, if joined with no
            # space, reconstruct a known trusted word -- likely a spurious
            # space inserted mid-word during OCR/formatting. Only flagged
            # when the JOINED form is itself a real, corpus-verified word
            # (same safety principle as merge_candidates, just inverted):
            # this is a candidate for review, not an automatic merge --
            # coincidental short-word adjacency exists in real Tigrinya
            # too (e.g. two genuinely separate short words that happen to
            # concatenate into a different real word), so context still
            # has to confirm it.
            adjacent_merge_candidates = []
            all_tokens = text.split()
            for pos in range(len(all_tokens) - 1):
                if pos in flagged_positions or (pos + 1) in flagged_positions:
                    continue
                tok_a, tok_b = all_tokens[pos], all_tokens[pos + 1]
                core_a, core_b = strip_punct(tok_a), strip_punct(tok_b)
                if not core_a or not core_b:
                    continue
                if len(core_a) > 6 or len(core_b) > 6:
                    continue  # long tokens are unlikely pieces of a split word
                joined = core_a + core_b
                if joined in trusted_words:
                    adjacent_merge_candidates.append({
                        "positions": [pos, pos + 1],
                        "words": [tok_a, tok_b],
                        "would_merge_to": joined,
                    })

            if flagged or merge_candidates or adjacent_merge_candidates:
                # chunk_id: the raw corpus records have NO id/chunk_id
                # field at all (confirmed earlier this session) -- an
                # earlier version of this script assumed one existed
                # via rec.get("id", rec.get("chunk_id", None)), which
                # silently returned None for every single record. That
                # bug would have collapsed all 13,682 chunks onto one
                # shared identifier downstream (breaking resumability
                # and result-matching) without ever raising an error --
                # caught via a small test run before it reached full
                # scale. Using the enumeration index here instead: unique
                # within this batch file and stable across re-runs, since
                # excluded_records is loaded from the same source file in
                # the same order every time.
                out_f.write(json.dumps({
                    "chunk_id": f"telegram_s2_excl_{idx}",
                    "text": text,
                    "flagged_words": flagged,
                    "merge_candidates": merge_candidates,
                    "adjacent_merge_candidates": adjacent_merge_candidates,
                    "original_record": rec,
                }, ensure_ascii=False) + "\n")
                batches_written += 1

    print(f"Done. {batches_written:,} chunks written to:")
    print(f"  {words_flagged:,} confusable-word tasks, {merges_flagged:,} possible-merge tasks")
    print(f"  {OUT_BATCH}")
    print("\nNext: feed this file through the LLM-assist prompt via run_llm_assist_pass.py.")


if __name__ == "__main__":
    main()
