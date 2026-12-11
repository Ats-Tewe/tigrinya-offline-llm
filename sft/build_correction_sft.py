"""
build_correction_sft.py — SFT records from verified OCR/segmentation fixes
=============================================================================
Phase 2a. Turns the cleaning pipeline's own correction log into supervised
text-correction data. No API cost, no generation: every pair here was already
verified by the v2 corrector and is real error/real fix, not synthesised noise.

Input
─────
  data/cleaned/final/tigrinya/telegram_s2/telegram_s2_corrections_log_v2.jsonl
      17,399 corrections: {"chunk": int, "method": "confusable"|"segmentation",
      "before": str, "after": str}
      -> 4,707 unique confusable pairs, 2,180 unique segmentation pairs.

  data/cleaned/final/tigrinya/telegram_s2/telegram_s2_training_ready.jsonl
      27,454 chunks. THIS is the file the log's `chunk` field indexes.

Output
──────
  data/sft_output/group_e_correction.jsonl
  data/sft_output/group_e_correction_rejected.jsonl


WHY THE CONTEXT LOOKUP TARGETS training_ready AND NOT THE CLEANED FILE
──────────────────────────────────────────────────────────────────────
The correction log stores a word pair and a chunk index, not a sentence. To
train on sentences rather than bare words the chunk text has to be recovered,
and the obvious candidate — telegram_s2_CLEANED_v2.jsonl — is the wrong file.
Measured, 400 corrections against each candidate:

    telegram_s2_CLEANED_v2.jsonl        13,807 lines    21/400 hits
    telegram_s2_CLEANED.jsonl           14,113 lines    17/400 hits
    telegram_s2_excluded_unfixable.jsonl 13,341 lines   18/400 hits
    telegram_s2_training_ready.jsonl    27,454 lines    62/400 hits  <-- and
                                                        max chunk index = 27,444

Only training_ready spans the index range. Its low `after` hit-rate is the
point: it holds the text BEFORE v2 correction. Re-measured against `before`
instead, the mapping is exact — 4,000/4,000 of the first 4,000 corrections
locate their `before` token in training_ready[chunk]. So training_ready is the
pre-correction snapshot and is exactly the right source for the user turn.

DESIGN NOTES
────────────
 1. ALL corrections for a sentence are applied, not one. A chunk often carries
    several fixes. Applying only the sampled one would leave real errors in the
    "corrected" assistant turn and teach the model to ignore them.
 2. Replacement is longest-`before`-first. Short tokens are frequently
    substrings of longer ones; naive ordering corrupts the longer match.
 3. Sentence-level, not chunk-level. Chunks run 150-500 chars; the sentence
    carrying the error is tighter supervision and cheaper context.
 4. Balanced 50/50 by method, classified by the dominant method actually
    applied to that sentence rather than by the sampled row.
 5. INSTRUCTIONS ARE ENGLISH BY DEFAULT. Authoring new Tigrinya instruction
    text here would violate the project's standing rule against writing
    Ethiopic from memory, and generate_sft.py has no correction-task
    template to borrow. Pass --ti-instruction "..." to supply a native-speaker
    Tigrinya instruction; it is then rotated in alongside the English ones.
 6. Filters are IMPORTED from generate_sft.py, never re-declared. The
    Amharic drift list, the Ethiopic regex and the Latin-token filter therefore
    stay single-sourced; removing a false positive there fixes it here too.
 7. KNOWN LIMITATION — READ BEFORE CITING THIS DATA.
    The log records only the fixes the v2 corrector actually FOUND. A sentence
    can therefore be improved and still contain merges the corrector missed, so
    some assistant turns are better than their input without being fully clean.
    Three gates reduce this (over-long token, known error form, rare glyph) but
    cannot eliminate it: no filter derived from the log can detect errors the
    log does not know about.
    Measured trade-off at --target 3000:
        default gates    3,000 records, targets improved but not all pristine
        --strict-vocab     573 records, every target token in trusted vocabulary
    The vocabulary gate is not a free win. Tigrinya is agglutinative, so most
    legitimate word forms are rare: a 1.26 M-token vocabulary at min_freq>=3
    yields only 45,076 trusted types, and the gate rejects valid morphology
    along with genuine corruption. Default is OFF; the quantity/quality call
    belongs to the project owner, not to this script.

Usage
─────
    python scripts/build_correction_sft.py --diagnostic
    python scripts/build_correction_sft.py --run
    python scripts/build_correction_sft.py --run --target 3000
"""

import os
import re
import sys
import json
import random
import hashlib
import argparse
import importlib.util
from collections import Counter, defaultdict

SEED = 20260808
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_LOG = os.path.join(ROOT, "data", "cleaned", "final", "tigrinya",
                           "telegram_s2", "telegram_s2_corrections_log_v2.jsonl")
DEFAULT_CTX = os.path.join(ROOT, "data", "cleaned", "final", "tigrinya",
                           "telegram_s2", "telegram_s2_training_ready.jsonl")
DEFAULT_OUT = os.path.join(ROOT, "data", "sft_output", "group_e_correction.jsonl")

TARGET_DEFAULT = 3000
MIN_SENT_WORDS = 4
MAX_SENT_WORDS = 80
MIN_ETHIOPIC   = 0.70

# English instruction templates. See design note 5 on why these are English.
EN_INSTRUCTIONS = [
    ("X1a", "Correct the spelling errors in this Tigrinya sentence:"),
    ("X1b", "Fix any misspelled or incorrectly joined words in this Tigrinya text:"),
    ("X1c", "This Tigrinya sentence contains OCR errors. Write the corrected version:"),
    ("X1d", "Rewrite this Tigrinya sentence with the spelling mistakes fixed:"),
    ("X1e", "Proofread and correct this Tigrinya text:"),
]


# ── import the project's filters rather than restating them ──────────────────
def load_gen_module(path):
    spec = importlib.util.spec_from_file_location("gen55", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def split_sentences(text, full_stop):
    """Split on the Ethiopic full stop, keeping the delimiter attached."""
    parts, buf = [], []
    for ch in text:
        buf.append(ch)
        if ch == full_stop:
            parts.append("".join(buf).strip())
            buf = []
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def derive_length_bar(chunks, floor=8, pct=99.5):
    """p99.5 of token length across the corpus, floored.

    Mirrors derive_length_bar() in identify_llm_candidates.py. A flat bar
    does not transfer between corpora — measured there, a hardcoded >=8 flagged
    38.5% and 92.0% of chunks on two different sources.
    """
    lengths = []
    for c in chunks:
        for tok in (c.get("text") or "").split():
            lengths.append(len(tok))
    if not lengths:
        return floor
    lengths.sort()
    idx = min(len(lengths) - 1, int(len(lengths) * pct / 100.0))
    return max(floor, lengths[idx])


def build_known_bad(log_rows):
    """Every `before` form the corrector has ever flagged, anywhere in the log.

    Evidence, not heuristic. If a token appears as a `before` in ANY chunk it is
    a verified error form, so a target still containing it is still wrong — the
    log simply did not record that instance for this chunk.
    """
    return {r["before"] for r in log_rows if r["before"]}


def build_rare_glyphs(chunks, ethiopic_re, rate=1000 / 9_818_613, floor=25):
    """Ethiopic glyphs below the project's calibrated commonness rate.

    Same mechanism as GLYPH_RATE in convert_various_to_jsonl.py: the
    threshold scales with corpus size rather than being a flat count, because a
    flat count calibrated on telegram_s2 flagged 92-100% of chunks elsewhere.
    Heavily OCR-corrupted text is full of these; length checks cannot see it.
    """
    freq = Counter()
    for c in chunks:
        for ch in (c.get("text") or ""):
            if ethiopic_re.match(ch):
                freq[ch] += 1
    total = sum(freq.values())
    bar = max(floor, int(total * rate))
    return {g for g, n in freq.items() if n < bar}, bar, total


def apply_corrections(sentence, fixes):
    """Apply every (before, after) whose `before` occurs. Longest first."""
    applied = []
    out = sentence
    for before, after, method in sorted(fixes, key=lambda x: -len(x[0])):
        if before and before in out:
            out = out.replace(before, after)
            applied.append(method)
    return out, applied


def build(args):
    rng = random.Random(SEED)
    m55 = load_gen_module(args.gen_script)
    full_stop = m55.ETH_FULL_STOP
    drift = m55.AMHARIC_ONLY
    print(f"[init] imported filters from {os.path.basename(args.gen_script)}: "
          f"{len(drift)} drift tokens, Ethiopic full stop U+{ord(full_stop):04X}")

    log = read_jsonl(args.log)
    ctx = read_jsonl(args.context)
    print(f"[read] {len(log):,} corrections | {len(ctx):,} context chunks")

    length_bar = derive_length_bar(ctx)
    print(f"[init] residual-merge bar derived from corpus: token length > "
          f"{length_bar} chars in a target rejects the record")

    trusted_vocab = None
    if args.strict_vocab:
        vc = Counter()
        for c in read_jsonl(args.vocab_file):
            for t in (c.get("text") or "").split():
                vc[t] += 1
        trusted_vocab = {w for w, n in vc.items() if n >= args.vocab_min_freq}
        print(f"[init] STRICT VOCAB on: {len(trusted_vocab):,} trusted types "
              f"(min_freq >= {args.vocab_min_freq}) from "
              f"{os.path.basename(args.vocab_file)}")
        print("[init] expect a large yield drop; see design note 7")

    known_bad = build_known_bad(log)
    rare_glyphs, glyph_bar, glyph_total = build_rare_glyphs(ctx, m55.ETHIOPIC_RE)
    print(f"[init] known error forms: {len(known_bad):,}")
    print(f"[init] rare-glyph set: {len(rare_glyphs)} glyphs below {glyph_bar:,} "
          f"occurrences out of {glyph_total:,} Ethiopic glyphs")

    by_chunk = defaultdict(list)
    method_totals = Counter()
    for r in log:
        by_chunk[r["chunk"]].append((r["before"], r["after"], r["method"]))
        method_totals[r["method"]] += 1
    print(f"[read] method totals: {dict(method_totals)} across "
          f"{len(by_chunk):,} distinct chunks")

    instructions = list(EN_INSTRUCTIONS)
    if args.ti_instruction:
        instructions.append(("X1t", args.ti_instruction))
        print("[init] native-speaker Tigrinya instruction supplied and rotated in")

    buckets = {"confusable": [], "segmentation": []}
    rejected = Counter()
    seen = set()
    missing_ctx = 0

    for chunk_id, fixes in by_chunk.items():
        if chunk_id >= len(ctx):
            missing_ctx += 1
            rejected["chunk_out_of_range"] += 1
            continue
        text = (ctx[chunk_id].get("text") or "").strip()
        if not text:
            rejected["empty_chunk"] += 1
            continue

        for sent in split_sentences(text, full_stop):
            relevant = [f for f in fixes if f[0] in sent]
            if not relevant:
                continue
            nw = len(sent.split())
            if nw < MIN_SENT_WORDS or nw > MAX_SENT_WORDS:
                rejected["sentence_length"] += 1
                continue
            corrected, applied = apply_corrections(sent, relevant)
            if not applied or corrected == sent:
                rejected["no_change"] += 1
                continue
            key = hashlib.md5(sent.encode("utf-8")).hexdigest()
            if key in seen:
                rejected["duplicate"] += 1
                continue
            if m55.ethiopic_ratio(corrected) < MIN_ETHIOPIC:
                rejected["low_ethiopic"] += 1
                continue
            if "�" in sent or "�" in corrected:
                rejected["replacement_char"] += 1
                continue
            # standing rule 5: drift check on the assistant turn
            hits = [t for t in drift if t in corrected.split()]
            if hits:
                rejected["amharic_drift"] += 1
                continue
            if m55.latin_token_count(corrected) > m55.LATIN_TOKEN_MAX_A:
                rejected["latin_tokens"] += 1
                continue
            # RESIDUAL CORRUPTION GATE. The log contains only the fixes the v2
            # corrector actually found, so a sentence can be improved and still
            # carry unfixed merges. Emitting those teaches the model that some
            # merged words are acceptable output, which is the opposite of the
            # lesson. Reject any target still holding an over-long token.
            ctoks = corrected.split()
            if any(len(t) > length_bar for t in ctoks):
                rejected["residual_merge_in_target"] += 1
                continue
            if any(t in known_bad for t in ctoks):
                rejected["known_error_form_in_target"] += 1
                continue
            if any(ch in rare_glyphs for ch in corrected):
                rejected["rare_glyph_in_target"] += 1
                continue
            if trusted_vocab is not None:
                eth = [t for t in ctoks if m55.ETHIOPIC_RE.search(t)]
                if any(t not in trusted_vocab for t in eth):
                    rejected["token_not_in_trusted_vocab"] += 1
                    continue

            seen.add(key)
            dominant = Counter(applied).most_common(1)[0][0]
            buckets[dominant].append({
                "sentence": sent, "corrected": corrected,
                "n_fixes": len(applied), "chunk": chunk_id,
            })

    print(f"[build] candidates: confusable {len(buckets['confusable']):,} | "
          f"segmentation {len(buckets['segmentation']):,}")
    if missing_ctx:
        print(f"[warn ] {missing_ctx} chunk ids fell outside the context file")

    # balanced draw, with shortfall in one bucket topped up from the other
    half = args.target // 2
    picked = []
    for name in ("confusable", "segmentation"):
        pool = buckets[name]
        rng.shuffle(pool)
        picked.append((name, pool[:half]))
    got = sum(len(p) for _n, p in picked)
    if got < args.target:
        deficit = args.target - got
        spare = []
        for name, taken in picked:
            spare += buckets[name][len(taken):]
        rng.shuffle(spare)
        picked.append(("topup", spare[:deficit]))
        print(f"[build] shortfall {deficit}; topped up from the larger bucket")

    records = []
    for name, items in picked:
        for it in items:
            tid, instr = rng.choice(instructions)
            sys_prompt = rng.choice(m55.SYSTEM_PROMPTS)
            msgs = []
            if sys_prompt:
                msgs.append({"role": "system", "content": sys_prompt})
            msgs.append({"role": "user", "content": f"{instr}\n{it['sentence']}"})
            msgs.append({"role": "assistant", "content": it["corrected"]})
            records.append({
                "messages": msgs,
                "source": "telegram_s2_corrections",
                "task_type": "text_correction",
                "template_id": tid,
                "has_cot": False,
                "domain": "mixed",
                "generated_by": "dataset",
                "correction_method": name if name != "topup" else "mixed",
                "n_fixes": it["n_fixes"],
                "chunk_id": it["chunk"],
            })
    rng.shuffle(records)

    if not args.diagnostic:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rej_path = args.out.replace(".jsonl", "_rejected.jsonl")
        with open(rej_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"reasons": dict(rejected)}, ensure_ascii=False) + "\n")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  corrections read      : {len(log):,}")
    print(f"  method breakdown      : {dict(method_totals)}")
    print(f"  distinct chunks       : {len(by_chunk):,}")
    print(f"  candidate sentences   : confusable {len(buckets['confusable']):,}, "
          f"segmentation {len(buckets['segmentation']):,}")
    print(f"  records emitted       : {len(records):,}")
    print(f"  emitted by method     : "
          f"{dict(Counter(r['correction_method'] for r in records))}")
    print(f"  rejected              : {sum(rejected.values()):,} {dict(rejected)}")
    print(f"  output                : "
          f"{args.out if not args.diagnostic else '(diagnostic, nothing written)'}")
    print("\n  SAMPLE OF 3 EMITTED RECORDS")
    for r in records[:3]:
        u = next(m["content"] for m in r["messages"] if m["role"] == "user")
        a = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        print(f"\n  [{r['correction_method']}, {r['n_fixes']} fix(es), "
              f"chunk {r['chunk_id']}]")
        print(f"    user : {u[:160]}")
        print(f"    asst : {a[:160]}")
    return records


def main():
    p = argparse.ArgumentParser(
        description="Build text-correction SFT records from the v2 correction log")
    p.add_argument("--log", default=DEFAULT_LOG)
    p.add_argument("--context", default=DEFAULT_CTX,
                   help="pre-correction chunk file the log's chunk field indexes")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--gen-script",
                   default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "sft", "generate_sft.py"),
                   help="filters and prompts are imported from here")
    p.add_argument("--target", type=int, default=TARGET_DEFAULT)
    p.add_argument("--strict-vocab", action="store_true",
                   help="require every Ethiopic token in the target to appear in "
                        "the trusted vocabulary (measured yield: ~573 records, "
                        "not 3,000 — see design note 7)")
    p.add_argument("--vocab-file",
                   default=os.path.join(ROOT, "data", "cleaned", "final", "tigrinya",
                                        "telegram_s2",
                                        "telegram_s2_CLEANED_v2.jsonl"))
    p.add_argument("--vocab-min-freq", type=int, default=3)
    p.add_argument("--ti-instruction", default=None,
                   help="optional native-speaker Tigrinya instruction string")
    p.add_argument("--diagnostic", action="store_true",
                   help="read and report, write nothing")
    p.add_argument("--run", action="store_true", help="write the output file")
    args = p.parse_args()

    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic first, then --run")
    for path in (args.log, args.context, args.gen_script):
        if not os.path.exists(path):
            sys.exit(f"missing input: {path}")
    build(args)


if __name__ == "__main__":
    main()
