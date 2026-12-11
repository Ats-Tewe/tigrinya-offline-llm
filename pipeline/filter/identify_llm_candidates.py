"""
identify_llm_candidates.py — Group A: find the chunks that need LLM help
===========================================================================
Chilot_Laws, Orthodox_s2 and Orthodox_left_s2 are already at
*_training_ready.jsonl stage. Confirmed by direct search (2026-08-04): NONE of
them has a *_excluded_unfixable_v2.jsonl anywhere under data/cleaned/final/
tigrinya/ — clean_telegram_corpus_v2.py was only ever run on telegram_s2. So
Option A (reuse an existing excluded file) is not available and this script
implements Option B.

This script does NOT re-clean anything. It only IDENTIFIES which chunks carry
evidence of residual OCR damage, and writes just those to
{source}_excluded_for_llm_assist.jsonl for script 52 to turn into batches.
Already-clean chunks are left exactly where they are.


THE THRESHOLD BUG THIS SCRIPT EXISTS TO AVOID
─────────────────────────────────────────────
clean_telegram_corpus_v2.py decides "is this glyph uncommon?" with a flat
`glyph_freq >= 1000`. That number was calibrated on telegram_s2, which holds
9.82 M Ethiopic glyph occurrences. Applying the same flat number to these
smaller corpora marks ordinary Tigrinya letters as uncommon. Measured
2026-08-04 on the uncommon_char trigger alone:

    source              Ethiopic glyphs   flagged @1000   flagged @rate
    telegram_s2 (ref)         9,818,613             n/a             n/a
    Chilot_Laws               2,283,959           92.0 %          48.3 %
    Orthodox_s2               1,078,383          100.0 %          55.7 %
    Orthodox_left_s2            941,593          100.0 %          53.6 %

At 92–100 % the flag is not a filter at all — it would push the entire corpus
through the 32B model for nothing. Thresholds are therefore scaled by corpus
size: threshold = Ethiopic_glyphs * GLYPH_RATE, where GLYPH_RATE is
telegram_s2's own implied rate (1000 / 9,818,613). Override with
--glyph-threshold after looking at --diagnostic.

MONOTONICITY: --global-vocab-files must only ever ADD evidence. Local and
global pools are counted separately and each is judged against a bar scaled to
its own size; a glyph/word is common/trusted if it clears the bar in EITHER.
Summing the pools instead (the obvious implementation) inverts the behaviour —
measured, it pushed Orthodox_s2 from 5,339 to 4,213 trusted words and raised
its uncommon_char rate from 55.7 % to 82.5 % as more reference data was added.
With the union form, adding the same two files moves it the right way:
trusted 5,339 -> 7,404 and the overall flag rate 79.7 % -> 75.8 %.

Note the remaining rate is genuinely high for the Orthodox sources: liturgical
Ge'ez legitimately uses rare glyphs. That is what `--domain religious` in
script 48 is for — the model answers CONFIRMED_CORRECT rather than substituting.


THREE FLAG REASONS (a chunk is written out if ANY fires)
────────────────────────────────────────────────────────
  uncommon_char   a token contains a non-ASCII character that is not a
                  corpus-common Ethiopic glyph — the same trigger v2 uses to
                  populate its excluded file, just with the scaled threshold
  long_token      an all-Ethiopic token of >= --merge-min-length characters
                  that is not itself a trusted word — a probable unsplit merge
  adjacent_merge  two short neighbouring tokens whose concatenation IS a
                  trusted word — a probable spurious mid-word space

Each written record carries `llm_assist_flags` (the reasons) and
`corruption_score` (flagged tokens / total tokens). Script 52 reads the score
to decide whether the chunk gets the "be conservative" prompt note, and script
53 reports on it.


CROSS-SOURCE DUPLICATE GUARD (important for the Orthodox pair)
─────────────────────────────────────────────────────────────
Measured 2026-08-04: Orthodox_left_s2 is 95.8 % an EXACT-duplicate subset of
Orthodox_s2 (2,607 of its 2,722 chunks; all 5 of its source books are among
Orthodox_s2's 10). Sending both to the model would burn GPU twice on the same
text and could return two different resolutions for one string. Pass
--dedup-against with an already-processed source's excluded file and identical
chunks are skipped, recorded in {source}_crossdup_skipped.jsonl. Run
Orthodox_s2 FIRST, then Orthodox_left_s2 with --dedup-against.

Inputs
──────
  data/consolidated/ALL_TRAINING_READY/tigrinya/{Source}/*_training_ready.jsonl

Outputs (written next to this script's --out-dir, default = the source folder
under data/cleaned/final/tigrinya/{Source}/)
──────────────────────────────────────────────────────────────────────────────
  {source}_excluded_for_llm_assist.jsonl   only the flagged chunks
  {source}_crossdup_skipped.jsonl          chunks skipped as cross-source dupes
  {source}_identify_report.json            counts, thresholds, flag breakdown

Usage
─────
    python scripts/identify_llm_candidates.py --source chilot_laws --diagnostic
    python scripts/identify_llm_candidates.py --source chilot_laws --run

    python scripts/identify_llm_candidates.py --source orthodox_s2 --run
    python scripts/identify_llm_candidates.py --source orthodox_left_s2 --run \\
        --dedup-against data/cleaned/final/tigrinya/Orthodox_s2/orthodox_s2_excluded_for_llm_assist.jsonl

    # widen the trusted vocabulary with the bigger corpora (recommended)
    python scripts/identify_llm_candidates.py --source orthodox_s2 --run \\
        --global-vocab-files \\
          data/cleaned/final/tigrinya/telegram_s2/telegram_s2_CLEANED_v2.jsonl

On the server:
    /opt/conda/bin/conda run --no-capture-output -n training python -u \\
        identify_llm_candidates.py --source chilot_laws --run
"""

import re
import sys
import json
import hashlib
import argparse
import statistics
import unicodedata
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent
TR   = ROOT / "data" / "consolidated" / "ALL_TRAINING_READY" / "tigrinya"
FIN  = ROOT / "data" / "cleaned" / "final" / "tigrinya"

SOURCES = {
    "chilot_laws": {
        "input":   TR / "Chilot_Laws" / "chilot_laws_training_ready.jsonl",
        "out_dir": FIN / "Chilot_Laws",
        "domain":  "legal",
    },
    "orthodox_s2": {
        "input":   TR / "Orthodox_s2" / "Orthodox_s2_training_ready.jsonl",
        "out_dir": FIN / "Orthodox_s2",
        "domain":  "religious",
    },
    "orthodox_left_s2": {
        "input":   TR / "Orthodox_left_s2" / "Orthodox_left_s2_training_ready.jsonl",
        "out_dir": FIN / "Orthodox_left_s2",
        "domain":  "religious",
    },
}

ETHIOPIC_RANGES        = [(0x1200, 0x137F), (0x1380, 0x139F)]
ETHIOPIC_NUMERAL_RANGE = (0x1369, 0x137C)
PUNCT_CODEPOINTS       = [0x1361, 0x1362, 0x1363, 0x1364, 0x1365, 0x1366]
PUNCT_CHARS            = set(chr(cp) for cp in PUNCT_CODEPOINTS) | set(".,!?")

GLYPH_RATE      = 1000 / 9_818_613       # telegram_s2's own implied rate
MIN_GLYPH_ABS   = 25
PIECE_FREQ_RATE = 30 / 1_284_093
MIN_PIECE_FREQ  = 5

DEFAULT_MERGE_MIN_LENGTH   = 8   # task spec: long unspaced Ethiopic tokens >= 8
DEFAULT_ADJACENT_MAX_PIECE = 6   # same bar prepare_llm_assist_batch.py uses


def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def is_ethiopic_numeral(ch):
    return ETHIOPIC_NUMERAL_RANGE[0] <= ord(ch) <= ETHIOPIC_NUMERAL_RANGE[1]


def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def content_hash(text):
    return hashlib.md5(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()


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


def build_tables(records, global_vocab_files):
    """Local and global frequency tables are kept SEPARATE.

    They were originally merged into one counter, which produced a subtle bug:
    the trusted-word bar is rate-scaled off total token count, so pouring in
    global corpora raised the bar faster than it supplied evidence and the
    trusted set SHRANK (Orthodox_s2: 5,339 -> 4,213 trusted words after adding
    two vocab files). Keeping them apart and taking the union of "clears its
    own corpus's bar" makes adding a vocab file monotonic: it can only ever add
    trusted words, never remove them.
    """
    local_word, local_glyph = Counter(), Counter()
    global_word, global_glyph = Counter(), Counter()

    def absorb(text, wc, gc):
        for tok in text.split():
            core = strip_punct(tok)
            if core:
                wc[core] += 1
        for ch in text:
            if is_ethiopic(ch):
                gc[ch] += 1

    for r in records:
        absorb(r.get("text", ""), local_word, local_glyph)

    for gp in global_vocab_files or []:
        p = resolve(gp)
        n = 0
        for r in load_jsonl(p):
            absorb(r.get("text", ""), global_word, global_glyph)
            n += 1
        print(f"    + global vocab {p.name}: {n:,} chunks")

    return local_word, global_word, local_glyph, global_glyph


def build_common_glyphs(local_glyph, global_glyph, local_bar, global_bar):
    """A glyph is common if it clears the bar in EITHER pool.

    Union, not sum — for the same monotonicity reason as build_trusted(). When
    the two glyph counters were summed, adding vocab files pushed the rate-scaled
    threshold from 109 to 1017 on Orthodox_s2 and its own legitimate liturgical
    glyphs dropped below the new bar, so MORE chunks got flagged (55.7 % ->
    82.5 %) the more reference data was supplied. Supplying evidence must never
    make the filter stricter.
    """
    common = {g for g, n in local_glyph.items() if n >= local_bar}
    common |= {g for g, n in global_glyph.items() if n >= global_bar}
    return common


def build_trusted(local_word, global_word, common_glyphs, local_bar, global_bar):
    """A word is trusted if it clears the bar in EITHER pool. Union, not sum."""
    def eligible(w):
        return len(w) >= 2 and all(is_ethiopic(c) and c in common_glyphs for c in w)

    trusted = {w for w, f in local_word.items() if f >= local_bar and eligible(w)}
    trusted |= {w for w, f in global_word.items() if f >= global_bar and eligible(w)}
    return trusted


def derive_length_bar(records, floor):
    """Empirical long-token bar: the 99.5th percentile of this corpus's own
    token lengths, never below `floor`.

    A flat >=8 (the original spec value) is corpus-blind and over-fires badly:
    measured on the real files it alone flags 38.5 % of Chilot_Laws chunks and
    92.0 % of Orthodox_s2 chunks, because almost every ~70-token chunk contains
    at least one ordinary 8-character word. The p99.5 of actual token lengths is
    8 for Chilot_Laws and 11 for Orthodox_s2, which brings those to 16 % / 36 %.
    Same discipline as clean_telegram_corpus_v2.py's merge-length threshold:
    computed from the corpus, not guessed. Override with --merge-min-length.
    """
    lens = sorted(len(strip_punct(t))
                  for r in records for t in r.get("text", "").split()
                  if strip_punct(t))
    if not lens:
        return floor
    return max(floor, lens[int(len(lens) * 0.995)])


def flag_chunk(text, common_glyphs, trusted_words, args):
    """Returns (flags, corruption_score, detail_counts)."""
    tokens = text.split()
    if not tokens:
        return [], 0.0, Counter()

    flags, detail = set(), Counter()
    flagged_positions = set()

    for pos, tok in enumerate(tokens):
        core = strip_punct(tok)
        if not core:
            continue
        if any((not c.isascii()) and not (is_ethiopic(c) and c in common_glyphs)
               for c in core):
            flags.add("uncommon_char")
            detail["uncommon_char"] += 1
            flagged_positions.add(pos)
            continue
        if (len(core) >= args.merge_min_length
                and core not in trusted_words
                and all(is_ethiopic(c) and not is_ethiopic_numeral(c) for c in core)):
            flags.add("long_token")
            detail["long_token"] += 1
            flagged_positions.add(pos)

    for pos in range(len(tokens) - 1):
        if pos in flagged_positions or (pos + 1) in flagged_positions:
            continue
        a, b = strip_punct(tokens[pos]), strip_punct(tokens[pos + 1])
        if not a or not b:
            continue
        if len(a) > args.adjacent_max_piece or len(b) > args.adjacent_max_piece:
            continue
        if (a + b) in trusted_words:
            flags.add("adjacent_merge")
            detail["adjacent_merge"] += 1
            flagged_positions.add(pos)
            flagged_positions.add(pos + 1)

    return sorted(flags), len(flagged_positions) / len(tokens), detail


def analyse(cfg, args):
    records = load_jsonl(cfg["input"])
    if not records:
        sys.exit(f"[ERROR] no records read from {cfg['input']}")
    print(f"Loaded {len(records):,} chunks from {cfg['input'].name}")

    local_word, global_word, local_glyph, global_glyph = build_tables(
        records, args.global_vocab_files)
    own_glyphs    = sum(local_glyph.values())
    total_glyphs  = own_glyphs + sum(global_glyph.values())
    local_tokens  = sum(local_word.values())
    global_tokens = sum(global_word.values())

    # Each pool is judged against a bar scaled to ITS OWN size (see
    # build_common_glyphs / build_trusted for why this must not be summed).
    glyph_thr   = args.glyph_threshold or max(MIN_GLYPH_ABS, int(own_glyphs * GLYPH_RATE))
    g_glyph_thr = args.glyph_threshold or max(MIN_GLYPH_ABS,
                                              int(sum(global_glyph.values()) * GLYPH_RATE))
    local_bar   = args.min_piece_freq or max(MIN_PIECE_FREQ, int(local_tokens * PIECE_FREQ_RATE))
    global_bar  = args.min_piece_freq or max(MIN_PIECE_FREQ, int(global_tokens * PIECE_FREQ_RATE))

    common_glyphs = build_common_glyphs(local_glyph, global_glyph, glyph_thr, g_glyph_thr)
    trusted_words = build_trusted(local_word, global_word, common_glyphs,
                                  local_bar, global_bar)

    # empirical long-token bar (see derive_length_bar)
    if args.merge_min_length is None:
        args.merge_min_length = derive_length_bar(records, DEFAULT_MERGE_MIN_LENGTH)
        auto_len = True
    else:
        auto_len = False

    print(f"\nThresholds (rate-scaled — see header)")
    print(f"  Ethiopic glyph occurrences : {own_glyphs:,} own / {total_glyphs:,} incl. global")
    print(f"  common-glyph threshold     : local>={glyph_thr}"
          + (f" or global>={g_glyph_thr}" if global_glyph else "")
          + f"   (flat 1000 -> {len({g for g, n in local_glyph.items() if n >= 1000})} common glyphs)")
    print(f"  common glyphs              : {len(common_glyphs)} / "
          f"{len(set(local_glyph) | set(global_glyph))}")
    print(f"  trusted-word bar           : local>={local_bar}"
          + (f" or global>={global_bar}" if global_tokens else ""))
    print(f"  trusted words              : {len(trusted_words):,}")
    print(f"  long-token bar             : {args.merge_min_length}"
          f"{' (auto, p99.5 of token length)' if auto_len else ' (explicit)'}")

    return records, common_glyphs, trusted_words, {
        "glyph_threshold_local": glyph_thr,
        "glyph_threshold_global": g_glyph_thr if global_glyph else None,
        "trusted_bar_local": local_bar,
        "trusted_bar_global": global_bar if global_tokens else None,
        "common_glyphs": len(common_glyphs),
        "distinct_glyphs": len(set(local_glyph) | set(global_glyph)),
        "trusted_words": len(trusted_words),
        "own_ethiopic_glyphs": own_glyphs,
        "total_ethiopic_glyphs": total_glyphs,
        "long_token_bar": args.merge_min_length,
        "long_token_bar_auto": auto_len,
        "global_vocab_files": [str(x) for x in (args.global_vocab_files or [])],
    }


def run_diagnostic(cfg, args):
    records, common, trusted, thr = analyse(cfg, args)
    flag_counter, scores, per_reason = Counter(), [], Counter()
    for r in records:
        flags, score, detail = flag_chunk(r.get("text", ""), common, trusted, args)
        if flags:
            flag_counter["flagged"] += 1
            for f in flags:
                flag_counter[f] += 1
            scores.append(score)
        per_reason.update(detail)

    n = len(records)
    print(f"\nFLAGGING (would be sent to the LLM-assist pass)")
    print(f"  flagged chunks : {flag_counter['flagged']:,} / {n:,} "
          f"({100 * flag_counter['flagged'] / n:.1f}%)")
    for k in ("uncommon_char", "long_token", "adjacent_merge"):
        print(f"    by {k:15}: {flag_counter[k]:,} chunks / {per_reason[k]:,} tokens")
    if scores:
        scores.sort()
        print(f"\n  corruption score: median={statistics.median(scores):.3f} "
              f"p90={scores[int(len(scores) * 0.9)]:.3f} max={max(scores):.3f}")
        heavy = sum(1 for s in scores if s > args.heavy_score)
        print(f"  chunks over --heavy-score {args.heavy_score}: {heavy:,} "
              f"({100 * heavy / len(scores):.1f}% of flagged) -> conservative prompt")

    if n and flag_counter["flagged"] / n > 0.85:
        print("\n  [WARNING] >85 % of chunks flagged. Widen the vocabulary with")
        print("            --global-vocab-files, or raise --merge-min-length, before")
        print("            committing GPU time to this source.")
    print("\nReview, then re-run with --run.")


def run(cfg, args):
    records, common, trusted, thr = analyse(cfg, args)

    skip_hashes = set()
    for path in args.dedup_against or []:
        p = resolve(path)
        got = {content_hash(r.get("text", "")) for r in load_jsonl(p)}
        skip_hashes |= got
        print(f"  dedup-against {p.name}: {len(got):,} hashes")

    out_dir = Path(args.out_dir) if args.out_dir else cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    f_out  = out_dir / f"{args.source}_excluded_for_llm_assist.jsonl"
    f_dup  = out_dir / f"{args.source}_crossdup_skipped.jsonl"
    f_rep  = out_dir / f"{args.source}_identify_report.json"

    flag_counter, per_reason, scores = Counter(), Counter(), []
    written = skipped_dup = 0

    with open(f_out, "w", encoding="utf-8") as out_f, \
         open(f_dup, "w", encoding="utf-8") as dup_f:
        for idx, rec in enumerate(records):
            text = rec.get("text", "")
            flags, score, detail = flag_chunk(text, common, trusted, args)
            per_reason.update(detail)
            if not flags:
                continue
            flag_counter["flagged"] += 1
            for f in flags:
                flag_counter[f] += 1
            scores.append(score)

            if content_hash(text) in skip_hashes:
                dup_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                skipped_dup += 1
                continue

            out = dict(rec)
            # chunk_id must be stable across re-runs: the enumeration index of
            # the source file, which is read in the same order every time.
            # Same convention (and same reasoning) as prepare_llm_assist_batch.py.
            out["chunk_id"] = f"{args.source}_excl_{idx}"
            out["llm_assist_flags"] = flags
            out["corruption_score"] = round(score, 4)
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            written += 1

    n = len(records)
    report = {
        "source": args.source,
        "domain": cfg["domain"],
        "input": str(cfg["input"]),
        "total_chunks": n,
        "flagged_chunks": flag_counter["flagged"],
        "written": written,
        "skipped_cross_source_duplicate": skipped_dup,
        "flag_breakdown_chunks": {k: flag_counter[k] for k in
                                  ("uncommon_char", "long_token", "adjacent_merge")},
        "flag_breakdown_tokens": dict(per_reason),
        "corruption_score_median": round(statistics.median(scores), 4) if scores else None,
        "heavy_chunks_over_threshold": sum(1 for s in scores if s > args.heavy_score),
        "heavy_score_threshold": args.heavy_score,
        "thresholds": thr,
        "merge_min_length": args.merge_min_length,
        "adjacent_max_piece": args.adjacent_max_piece,
    }
    f_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== {args.source} ===")
    print(f"  total chunks               : {n:,}")
    print(f"  flagged                    : {flag_counter['flagged']:,} "
          f"({100 * flag_counter['flagged'] / n:.1f}%)")
    print(f"  written for LLM assist     : {written:,}")
    print(f"  skipped as cross-source dup: {skipped_dup:,}")
    for k in ("uncommon_char", "long_token", "adjacent_merge"):
        print(f"    {k:15}: {flag_counter[k]:,} chunks")
    print(f"\n  {f_out}\n  {f_rep}")
    print(f"\nNext:  python scripts/prepare_llm_assist_multi.py --source {args.source} \\")
    print(f"           --excluded-file {f_out} \\")
    print(f"           --cleaned-file {cfg['input']}")
    print(f"       then run 48 with --domain {cfg['domain']}")


def main():
    p = argparse.ArgumentParser(
        description="Identify chunks needing LLM assist in already-JSONL sources")
    p.add_argument("--source", required=True, choices=sorted(SOURCES))
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--global-vocab-files", nargs="*", default=[],
                   help="Extra JSONL files to widen the trusted vocabulary (counts only)")
    p.add_argument("--dedup-against", nargs="*", default=[],
                   help="Excluded files from already-processed sources; identical "
                        "chunks are skipped (use for Orthodox_left_s2)")
    p.add_argument("--glyph-threshold", type=int, default=None,
                   help="Override the rate-derived common-glyph threshold")
    p.add_argument("--min-piece-freq", type=int, default=None,
                   help="Override the rate-derived trusted-word frequency bar")
    p.add_argument("--merge-min-length", type=int, default=None,
                   help=f"Long-token bar. Default: auto — max({DEFAULT_MERGE_MIN_LENGTH}, "
                        "p99.5 of this corpus's token lengths). A flat 8 over-fires "
                        "badly on these sources; see derive_length_bar()")
    p.add_argument("--adjacent-max-piece", type=int, default=DEFAULT_ADJACENT_MAX_PIECE)
    p.add_argument("--heavy-score", type=float, default=0.3,
                   help="Corruption score above which a chunk is 'heavily corrupted'")
    args = p.parse_args()

    cfg = SOURCES[args.source]
    if not cfg["input"].exists():
        sys.exit(f"[ERROR] not found: {cfg['input']}")

    if args.diagnostic:
        run_diagnostic(cfg, args)
    elif args.run:
        run(cfg, args)
    else:
        p.error("Pass --diagnostic first, review the thresholds, then --run")


if __name__ == "__main__":
    main()
