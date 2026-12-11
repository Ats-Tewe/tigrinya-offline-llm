"""
prepare_llm_assist_multi.py — multi-source LLM-assist batch preparation
===========================================================================
Generalised replacement for prepare_llm_assist_batch.py, which was hard-wired
to telegram_s2. Same task design, same output schema — server_ollama_llm_assist.py
and apply_llm_assist_resolutions.py read this file unchanged.

WHY THE TASK DESIGN IS UNCHANGED (from prepare_llm_assist_batch.py, still true)
──────────────────────────────────────────────────────────────────────────────
An LLM asked to "clean this paragraph" always produces something fluent, even
when it is guessing, and for a lower-resource language the guesses carry real
hallucination risk with no way to audit what changed. So every flagged word is
turned into an explicit multiple-choice list computed programmatically (same-row
code-point arithmetic, never hand-typed), and the model's job is constrained
classification: pick a candidate, confirm, or decline.

WHAT IS NEW HERE
────────────────
 1. --source / --excluded-file / --cleaned-file
    Nothing is hard-coded. Works for chilot_laws, orthodox_s2, orthodox_left_s2,
    various_s2, various_left_s2, or telegram_s2.

 2. --global-vocab-files — GLOBAL trusted vocabulary.
    prepare_llm_assist_batch.py scored candidates against one source's own word
    frequencies. That is a real problem at these corpus sizes: Orthodox_s2 has
    1.08 M Ethiopic glyph occurrences against telegram_s2's 9.82 M, so a word
    that is ordinary Tigrinya but happens to be rare *in this book* scores zero
    and is dropped from the candidate list entirely. Folding in the other
    cleaned corpora fixes that. Text from the global files is only ever counted;
    it never enters the batch file.

 3. Corpus-frequency-weighted candidate ranking (advanced improvement 1).
    Candidates are ordered by (global_freq, local_freq) — global first, so a
    candidate well attested across the whole project outranks one that merely
    happens to repeat inside this source. Ties broken deterministically by the
    word itself so re-runs are reproducible. `candidate_freq` is emitted
    alongside `candidates` so 48's snap-to-candidate tie-breaker can use it.

 4. Chunk-level corruption score (advanced improvement 2).
    `corruption_score` = flagged tokens / total tokens. Chunks above
    --heavy-score get `heavily_corrupted: true`, which 48 turns into a
    "be conservative, prefer UNCHANGED" note for that chunk.

 5. RATE-SCALED THRESHOLDS.
    The flat `glyph_freq >= 1000` common-glyph bar inherited from
    clean_telegram_corpus_v2.py is calibrated for telegram_s2 and flags 92–100 %
    of chunks on the smaller sources (measured 2026-08-04). Scaled by corpus
    size here, as in scripts 50 and 51.

 6. Punctuation-safe adjacent merges.
    An adjacent pair whose first token ends in sentence-final punctuation
    (። ፣ ፤ ? !) is not emitted at all — merging it would delete the mark.
    Measured 316 such pairs in telegram_s2 alone.

Inputs
──────
  --excluded-file   the chunks needing help
                      Group A: {source}_excluded_for_llm_assist.jsonl   (script 51)
                      Group B: {source}_excluded_unfixable_v2.jsonl     (script 50)
  --cleaned-file    the same source's clean text, for local frequency scoring
  --global-vocab-files  any number of other cleaned Tigrinya JSONL files

Output
──────
  {source}_llm_assist_batches.jsonl  — one JSON object per chunk:
      chunk_id, text, flagged_words[], merge_candidates[],
      adjacent_merge_candidates[], corruption_score, heavily_corrupted,
      original_record
  {source}_prepare_report.json

Usage
─────
    python scripts/prepare_llm_assist_multi.py --source orthodox_s2 \\
      --excluded-file data/cleaned/final/tigrinya/Orthodox_s2/orthodox_s2_excluded_for_llm_assist.jsonl \\
      --cleaned-file  data/consolidated/ALL_TRAINING_READY/tigrinya/Orthodox_s2/Orthodox_s2_training_ready.jsonl \\
      --global-vocab-files \\
        data/cleaned/final/tigrinya/telegram_s2/telegram_s2_CLEANED_v2.jsonl \\
        data/consolidated/ALL_TRAINING_READY/tigrinya/Chilot_Laws/chilot_laws_training_ready.jsonl \\
        data/consolidated/ALL_TRAINING_READY/tigrinya/GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl \\
        data/consolidated/ALL_TRAINING_READY/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl

    # what else is available for --global-vocab-files:
    python scripts/prepare_llm_assist_multi.py --list-vocab-candidates

On the server:
    /opt/conda/bin/conda run --no-capture-output -n training python -u \\
        prepare_llm_assist_multi.py --source orthodox_s2 ...
"""

import re
import sys
import json
import argparse
import itertools
import statistics
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
TR   = ROOT / "data" / "consolidated" / "ALL_TRAINING_READY" / "tigrinya"

ETHIOPIC_RANGES        = [(0x1200, 0x137F), (0x1380, 0x139F)]
ETHIOPIC_NUMERAL_RANGE = (0x1369, 0x137C)
PUNCT_CODEPOINTS       = [0x1361, 0x1362, 0x1363, 0x1364, 0x1365, 0x1366]
PUNCT_CHARS            = set(chr(cp) for cp in PUNCT_CODEPOINTS) | set(".,!?")
SENTENCE_FINAL         = set("።፣፤፥፦፧፨.!?")

GLYPH_RATE      = 1000 / 9_818_613
MIN_GLYPH_ABS   = 25
PIECE_FREQ_RATE = 30 / 1_284_093
MIN_PIECE_FREQ  = 5

DEFAULT_MERGE_MIN_LENGTH   = 8
DEFAULT_ADJACENT_MAX_PIECE = 6
DEFAULT_MAX_CANDIDATES     = 5
DEFAULT_MAX_POSITIONS      = 3
DEFAULT_HEAVY_SCORE        = 0.3


def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def is_ethiopic_numeral(ch):
    return ETHIOPIC_NUMERAL_RANGE[0] <= ord(ch) <= ETHIOPIC_NUMERAL_RANGE[1]


def is_ethiopic_syllable(ch):
    return is_ethiopic(ch) and not is_ethiopic_numeral(ch)


def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def ethiopic_row_candidates(ch):
    """Same-consonant-family alternatives from the block's regular 8-wide row
    structure. Numerals are excluded: \\u1373 -> \\u1372 would silently change
    'twenty' to 'ten', which is a fact change, not a spelling fix."""
    if not is_ethiopic_syllable(ch):
        return []
    row_base = ((ord(ch) - 0x1200) // 8) * 8 + 0x1200
    return [chr(row_base + i) for i in range(7)]


def generate_confusable_candidates(word, max_positions=DEFAULT_MAX_POSITIONS):
    """Up to `max_positions` simultaneous same-row substitutions. Wider than
    the deterministic pass's 2, because this is the harder residual bucket that
    2 positions could not resolve — and here the model still has to confirm the
    choice in context, so a wider list is a wider menu, not a wider risk."""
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
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def word_freq_of(records):
    freq = Counter()
    for r in records:
        for tok in r.get("text", "").split():
            core = strip_punct(tok)
            if core:
                freq[core] += 1
    return freq


def glyph_freq_of(records):
    freq = Counter()
    for r in records:
        for ch in r.get("text", ""):
            if is_ethiopic(ch):
                freq[ch] += 1
    return freq


def list_vocab_candidates():
    print("JSONL files available for --global-vocab-files:\n")
    if not TR.is_dir():
        print(f"  [not found] {TR}")
        return
    rows = []
    for d in sorted(TR.iterdir()):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.jsonl")):
            rows.append((f.stat().st_size, f))
    for size, f in sorted(rows, reverse=True):
        print(f"  {size / 1e6:9.1f} MB  {f.relative_to(ROOT)}")
    print("\nBigger is better for vocabulary coverage. Prefer files that are")
    print("already cleaned; a corrupted source contributes corrupted 'words'.")


# ═══════════════════════════════════════════════════════════════════════════
#  main preparation
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Prepare LLM-assist batches for any source")
    p.add_argument("--source", help="Short source name, e.g. orthodox_s2")
    p.add_argument("--excluded-file", help="Chunks needing LLM help")
    p.add_argument("--cleaned-file", help="Same source's clean text (local frequency)")
    p.add_argument("--global-vocab-files", nargs="*", default=[],
                   help="Other cleaned Tigrinya JSONL files (counts only, never emitted)")
    p.add_argument("--out-file", default=None,
                   help="Default: {source}_llm_assist_batches.jsonl next to --excluded-file")
    p.add_argument("--merge-min-length", type=int, default=DEFAULT_MERGE_MIN_LENGTH)
    p.add_argument("--adjacent-max-piece", type=int, default=DEFAULT_ADJACENT_MAX_PIECE)
    p.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    p.add_argument("--max-positions", type=int, default=DEFAULT_MAX_POSITIONS)
    p.add_argument("--heavy-score", type=float, default=DEFAULT_HEAVY_SCORE)
    p.add_argument("--glyph-threshold", type=int, default=None)
    p.add_argument("--min-piece-freq", type=int, default=None)
    p.add_argument("--list-vocab-candidates", action="store_true")
    args = p.parse_args()

    if args.list_vocab_candidates:
        list_vocab_candidates()
        return
    for req in ("source", "excluded_file", "cleaned_file"):
        if not getattr(args, req):
            p.error("--source, --excluded-file and --cleaned-file are all required")

    excluded_path = resolve(args.excluded_file)
    cleaned_path  = resolve(args.cleaned_file)
    if not excluded_path.exists():
        sys.exit(f"[ERROR] not found: {excluded_path}")
    if not cleaned_path.exists():
        sys.exit(f"[ERROR] not found: {cleaned_path}")

    out_path = Path(args.out_file) if args.out_file else \
        excluded_path.parent / f"{args.source}_llm_assist_batches.jsonl"
    report_path = out_path.parent / f"{args.source}_prepare_report.json"

    print(f"Source: {args.source}")
    print(f"Loading excluded chunks: {excluded_path.name}")
    excluded = load_jsonl(excluded_path)
    print(f"  {len(excluded):,} chunks need LLM-assist review")

    print(f"Loading cleaned text for local frequencies: {cleaned_path.name}")
    cleaned = load_jsonl(cleaned_path)
    local_freq = word_freq_of(cleaned)
    print(f"  local vocabulary: {len(local_freq):,} forms / {sum(local_freq.values()):,} tokens")

    # ── global vocabulary ────────────────────────────────────────────────────
    # Counted from every supplied corpus PLUS the local one, so a word that is
    # rare here but common project-wide still ranks. Nothing is emitted from it.
    # NOTE: `external_freq` is kept SEPARATE from `local_freq` rather than summed.
    # Summing them looks harmless but is not: the trusted-word bar is rate-scaled
    # off total token count, so adding vocab files raises the bar faster than it
    # supplies evidence and the trusted set SHRINKS (measured on Orthodox_s2:
    # 5,339 -> 4,213 trusted words after adding two files). Taking the union of
    # "clears its own pool's bar" makes --global-vocab-files monotonic: it can
    # only ever add trusted words.
    print("Building GLOBAL vocabulary...")
    external_freq = Counter()
    glyph_freq  = glyph_freq_of(cleaned) + glyph_freq_of(excluded)
    for gp in args.global_vocab_files or []:
        gpath = resolve(gp)
        if not gpath.exists():
            print(f"  [WARN] skipping missing {gpath}")
            continue
        recs = load_jsonl(gpath)
        external_freq += word_freq_of(recs)
        glyph_freq    += glyph_freq_of(recs)
        print(f"  + {gpath.name}: {len(recs):,} chunks")
    # For candidate RANKING we want one combined view; for the trusted-word
    # decision we use the two pools separately (above).
    global_freq = local_freq + external_freq
    print(f"  global vocabulary: {len(global_freq):,} forms / "
          f"{sum(global_freq.values()):,} tokens")

    # ── rate-scaled thresholds ───────────────────────────────────────────────
    total_glyphs  = sum(glyph_freq.values())
    local_tokens  = sum(local_freq.values())
    extern_tokens = sum(external_freq.values())
    total_words   = sum(global_freq.values())
    glyph_thr  = args.glyph_threshold or max(MIN_GLYPH_ABS, int(total_glyphs * GLYPH_RATE))
    local_bar  = args.min_piece_freq or max(MIN_PIECE_FREQ, int(local_tokens * PIECE_FREQ_RATE))
    extern_bar = args.min_piece_freq or max(MIN_PIECE_FREQ, int(extern_tokens * PIECE_FREQ_RATE))
    common_glyphs = {g for g, n in glyph_freq.items() if n >= glyph_thr}

    def _eligible(w):
        return len(w) >= 2 and all(is_ethiopic(c) and c in common_glyphs for c in w)

    trusted_words = {w for w, f in local_freq.items() if f >= local_bar and _eligible(w)}
    if extern_tokens:
        trusted_words |= {w for w, f in external_freq.items()
                          if f >= extern_bar and _eligible(w)}
    print(f"\nThresholds: common-glyph>={glyph_thr} ({len(common_glyphs)} glyphs), "
          f"trusted-word local>={local_bar}"
          + (f" or external>={extern_bar}" if extern_tokens else "")
          + f" ({len(trusted_words):,} words)")

    # ── build batches ────────────────────────────────────────────────────────
    stats = Counter()
    scores = []
    cand_sizes = Counter()

    with open(out_path, "w", encoding="utf-8") as out_f:
        for idx, rec in enumerate(excluded):
            text = rec.get("text", "")
            tokens = text.split()
            flagged, flagged_positions = [], set()

            for pos, tok in enumerate(tokens):
                core = strip_punct(tok)
                if not core:
                    continue
                has_uncommon = any(
                    (not c.isascii()) and not (is_ethiopic(c) and c in common_glyphs)
                    for c in core
                )
                if not has_uncommon:
                    continue

                cands = generate_confusable_candidates(core, args.max_positions)
                # ADVANCED IMPROVEMENT 1 — global-first frequency ranking.
                # Sort key: global frequency desc, then local frequency desc,
                # then the word itself so the order is reproducible run to run.
                scored = sorted(
                    ((c, global_freq.get(c, 0), local_freq.get(c, 0))
                     for c in cands if global_freq.get(c, 0) > 0),
                    key=lambda t: (-t[1], -t[2], t[0]),
                )[:args.max_candidates]

                flagged.append({
                    "word": tok,
                    "position": pos,
                    "candidates":     [c for c, _g, _l in scored],
                    "candidate_freq": [g for _c, g, _l in scored],
                })
                flagged_positions.add(pos)
                stats["flagged_words"] += 1
                cand_sizes[len(scored)] += 1

            # possible unsplit merges
            merge_candidates = []
            for pos, tok in enumerate(tokens):
                if pos in flagged_positions:
                    continue
                core = strip_punct(tok)
                if len(core) < args.merge_min_length:
                    continue
                if core in trusted_words:
                    continue
                if not all(is_ethiopic(c) for c in core):
                    continue
                merge_candidates.append({"word": tok, "position": pos})
                flagged_positions.add(pos)
                stats["merge_candidates"] += 1

            # possible over-splits
            adjacent = []
            for pos in range(len(tokens) - 1):
                if pos in flagged_positions or (pos + 1) in flagged_positions:
                    continue
                tok_a, tok_b = tokens[pos], tokens[pos + 1]
                # Merging across a sentence boundary would delete the mark.
                if tok_a and tok_a[-1] in SENTENCE_FINAL:
                    stats["adjacent_skipped_punct"] += 1
                    continue
                a, b = strip_punct(tok_a), strip_punct(tok_b)
                if not a or not b:
                    continue
                if len(a) > args.adjacent_max_piece or len(b) > args.adjacent_max_piece:
                    continue
                if (a + b) in trusted_words:
                    adjacent.append({
                        "positions": [pos, pos + 1],
                        "words": [tok_a, tok_b],
                        "would_merge_to": a + b,
                    })
                    stats["adjacent_merge_candidates"] += 1

            if not (flagged or merge_candidates or adjacent):
                stats["chunks_with_no_task"] += 1
                continue

            # ADVANCED IMPROVEMENT 2 — chunk-level corruption score.
            n_flagged = len(flagged) + len(merge_candidates) + 2 * len(adjacent)
            score = n_flagged / len(tokens) if tokens else 0.0
            scores.append(score)
            heavy = score > args.heavy_score
            if heavy:
                stats["heavily_corrupted"] += 1

            # chunk_id: prefer the id script 51 already assigned, so the same
            # chunk keeps one identity through the whole pipeline. Otherwise
            # fall back to the enumeration index (the convention
            # prepare_llm_assist_batch.py established — stable because the
            # input file is read in the same order every run).
            chunk_id = rec.get("chunk_id") or f"{args.source}_excl_{idx}"

            out_f.write(json.dumps({
                "chunk_id": chunk_id,
                "text": text,
                "flagged_words": flagged,
                "merge_candidates": merge_candidates,
                "adjacent_merge_candidates": adjacent,
                "corruption_score": round(score, 4),
                "heavily_corrupted": heavy,
                "original_record": rec,
            }, ensure_ascii=False) + "\n")
            stats["chunks_written"] += 1

    report = {
        "source": args.source,
        "excluded_file": str(excluded_path),
        "cleaned_file": str(cleaned_path),
        "global_vocab_files": [str(resolve(x)) for x in (args.global_vocab_files or [])],
        "excluded_chunks_in": len(excluded),
        "chunks_written": stats["chunks_written"],
        "chunks_with_no_task": stats["chunks_with_no_task"],
        "flagged_words": stats["flagged_words"],
        "merge_candidates": stats["merge_candidates"],
        "adjacent_merge_candidates": stats["adjacent_merge_candidates"],
        "adjacent_skipped_sentence_punct": stats["adjacent_skipped_punct"],
        "heavily_corrupted_chunks": stats["heavily_corrupted"],
        "heavy_score_threshold": args.heavy_score,
        "corruption_score_median": round(statistics.median(scores), 4) if scores else None,
        "candidates_per_flagged_word": {str(k): v for k, v in sorted(cand_sizes.items())},
        "thresholds": {
            "glyph_common_threshold": glyph_thr,
            "trusted_word_bar_local": local_bar,
            "trusted_word_bar_external": extern_bar if extern_tokens else None,
            "merge_min_length": args.merge_min_length,
            "adjacent_max_piece": args.adjacent_max_piece,
            "max_candidates": args.max_candidates,
            "max_positions": args.max_positions,
        },
        "vocabulary": {
            "local_forms": len(local_freq),
            "global_forms": len(global_freq),
            "global_tokens": total_words,
            "trusted_words": len(trusted_words),
            "common_glyphs": len(common_glyphs),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    zero = cand_sizes.get(0, 0)
    tot_fw = stats["flagged_words"]
    print(f"\n=== {args.source} batches prepared ===")
    print(f"  chunks written              : {stats['chunks_written']:,}")
    print(f"  chunks with no task (skipped): {stats['chunks_with_no_task']:,}")
    print(f"  flagged words               : {tot_fw:,}")
    if tot_fw:
        print(f"      with 0 candidates       : {zero:,} ({100 * zero / tot_fw:.1f}%)  "
              f"-> confirm-or-leave only")
    print(f"  merge candidates            : {stats['merge_candidates']:,}")
    print(f"  adjacent merges             : {stats['adjacent_merge_candidates']:,} "
          f"({stats['adjacent_skipped_punct']:,} skipped at sentence boundary)")
    print(f"  heavily corrupted chunks    : {stats['heavily_corrupted']:,} "
          f"(score > {args.heavy_score})")
    print(f"\n  {out_path}\n  {report_path}")
    if tot_fw and zero / tot_fw > 0.9:
        print("\n  [NOTE] >90 % of flagged words have no candidate. Add more")
        print("         --global-vocab-files — candidates are only kept when the")
        print("         corpus has actually seen them.")
    print(f"\nNext: copy {out_path.name} to the server /workspace/llm_assist/ and run")
    print(f"      server_ollama_llm_assist.py --domain <religious|legal|educational>")


if __name__ == "__main__":
    main()
