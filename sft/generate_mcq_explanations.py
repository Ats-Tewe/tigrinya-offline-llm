"""
generate_mcq_explanations.py — add Tigrinya reasoning to letter-only MCQs
=============================================================================
Runs on the server against Ollama. WRITTEN BUT NOT RUN.

THE PROBLEM
───────────
group_b_synthetic_existing.jsonl holds 5,772 multiple-choice records whose
entire assistant turn is a correct-answer line naming a letter. Every one of
them teaches the same lesson: given a hard question, emit two tokens and stop.

That is not a harmless gap. It is 15.8% of the 36,555-record merged set, all
pulling in the same direction, and it directly contradicts what the CoT records
are trying to teach. A model trained on both sees "reason at length" and "answer
in one letter" attached to superficially similar academic prompts, and the
letter-only form is more frequent and far easier to fit.

WHAT THIS DOES
──────────────
Selects the top-quality subset, asks the model WHY the answer is correct, and
writes a NEW file where the assistant turn keeps the original answer line and
gains a short Tigrinya explanation beneath it. The original file is never
touched — it stays the fallback if this output is rejected on review.

SCORING: two complementary gates, rank on roundtrip when available
──────────────────────────────────────────────────────────────────
roundtrip_question_score and the Ethiopic options proxy measure DIFFERENT parts
of the record — they are NOT substitutes. A record can have a faithfully
translated question (high roundtrip) and half-English options. Both gates are
always applied; the record must pass both to be eligible.

  Gate 1 — Ethiopic completeness of the options block (always):
      Rejects records whose answer choices are incompletely translated.
      Threshold: MIN_OPTIONS_ETHIOPIC (0.70). v1 diagnostic found 3,082 of
      5,772 records (53%) failing this gate — it is catching a real defect.

  Gate 2 — roundtrip_question_score (when field is present):
      Rejects records with poor back-translation fidelity on the question.
      Threshold: MIN_ROUNDTRIP_SCORE = 0.65 (calibrated 2026-08-10 from 5,772
      records: P5=0.672, drops 3.5%). v1 records lack this field (script 55
      dropped it); for those, only Gate 1 applies.

Ranking: records that pass both gates are sorted by roundtrip score when
available, by Ethiopic proxy otherwise. Do NOT mix v1 and v2 records in one
file without checking for mixed-method bias (proxy scores cluster near 1.0;
roundtrip scores cluster near 0.8 — mixing makes proxy records outrank all
roundtrip records regardless of actual quality). The run() function warns when
this condition is detected.

Output records carry scored_by ("roundtrip_question_score" or
"options_ethiopic_ratio_proxy") for per-record audit.

WHY THE ANSWER LINE IS PRESERVED VERBATIM
──────────────────────────────────────────
The original answer line is reused exactly as it appears in the source record,
never reconstructed. Rebuilding it would mean authoring Tigrinya from memory,
which this project has banned after repeated real bugs (PROJECT_LOG Part XIV
Section 71). The line is split off the existing assistant turn and re-emitted
unchanged, with the explanation appended after a blank line.

Usage
─────
    python scripts/generate_mcq_explanations.py --diagnostic
    python scripts/generate_mcq_explanations.py --diagnostic --limit 5
    python scripts/generate_mcq_explanations.py --run --target 2000
"""

import os
os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")
import re
import sys
import json
import time
import random
import argparse
import threading
import importlib.util
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

SEED = 20260808
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_SRC = os.path.join(ROOT, "data", "sft_output",
                           "group_b_synthetic_existing.jsonl")
DEFAULT_OUT = os.path.join(ROOT, "data", "sft_output",
                           "group_b_with_explanations.jsonl")

TARGET_DEFAULT = 2000
MIN_OPTIONS_ETHIOPIC = 0.70      # Ethiopic completeness of options block — always applied
MIN_ROUNDTRIP_SCORE  = 0.65      # back-translation fidelity of the question — calibrated
                                 # 2026-08-10 from 5,772 MMLU_Pro records:
                                 # min=0.55  P5=0.672  P10=0.721  median=0.892  mean=0.866
                                 # 0.65 drops 3.5% (201 records), retains 96.5%.
                                 # Not raised to 0.70 (drops 7.4%) because corpus is small
                                 # and Gate 1 already removes 53% of records independently.
MIN_EXPL_WORDS = 12
MAX_EXPL_WORDS = 90
MIN_EXPL_ETHIOPIC = 0.70

GEN_PARAMS = {"num_predict": 512, "temperature": 0.3}

EXPLAIN_PROMPT = """Below is a multiple-choice question written in Tigrinya, its
options, and the correct answer.

{question_block}

CORRECT ANSWER: {letter}

Explain in Tigrinya, in 2-3 sentences, WHY that answer is correct. Explain the
reasoning; do not merely restate the option text. Write only the explanation,
in Tigrinya, with no preamble and no English."""

_THINK_STRIP = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_OPTION_RE = re.compile(r"^\s*([A-J])\)\s*(.+?)\s*$", re.MULTILINE)


def _safe_float(v):
    """Return float(v) or None on any error — used for roundtrip score parsing."""
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def load_gen_module(path):
    spec = importlib.util.spec_from_file_location("gen55", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ollama_chat(model, prompt, params, think=False):
    import ollama
    kw = {}
    if think is not None:
        kw["think"] = think
    try:
        r = ollama.chat(model=model,
                        messages=[{"role": "user", "content": prompt}],
                        options=params, **kw)
    except TypeError:
        r = ollama.chat(model=model,
                        messages=[{"role": "user", "content": prompt}],
                        options=params)
    return (r["message"]["content"] or "").strip()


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


def turns(rec):
    u = a = ""
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            u = m.get("content", "")
        elif m.get("role") == "assistant":
            a = m.get("content", "")
    return u, a


def parse_options(user_text):
    """Return {letter: option_text} parsed from the question block."""
    return {m.group(1): m.group(2).strip() for m in _OPTION_RE.finditer(user_text)}


def score_record(rec, m55):
    """Gate and rank a record for explanation generation.

    Both gates are always applied — they measure different things.
    Gate 1 (options Ethiopic) catches half-translated answer choices.
    Gate 2 (roundtrip question score) catches poor question fidelity.
    Returns (ranking_score, options_dict, reason_or_None).
    """
    u, a = turns(rec)
    if not u or not a:
        return 0.0, {}, "empty_turn"
    opts = parse_options(u)
    if len(opts) < 2:
        return 0.0, opts, "options_unparseable"
    letter = (rec.get("mcq_answer") or "").strip().upper()[:1]
    if not letter:
        return 0.0, opts, "no_mcq_answer"
    if letter not in opts:
        return 0.0, opts, "answer_letter_not_in_options"
    if len(set(opts.values())) < len(opts):
        return 0.0, opts, "duplicate_option_text"

    # Gate 1: options block Ethiopic completeness — always enforced
    opts_eth = m55.ethiopic_ratio(" ".join(opts.values()))
    if opts_eth < MIN_OPTIONS_ETHIOPIC:
        return opts_eth, opts, "options_incompletely_translated"

    # Gate 2: roundtrip question score — enforced when field is present
    rqs = rec.get("roundtrip_question_score")
    if rqs is not None:
        try:
            score = float(rqs)
            if score < MIN_ROUNDTRIP_SCORE:
                return score, opts, "low_roundtrip_question_score"
            return score, opts, None   # rank on roundtrip (more informative)
        except (TypeError, ValueError):
            pass

    return opts_eth, opts, None   # v1 record: rank on Ethiopic proxy


def run(args):
    rng = random.Random(SEED)
    m55 = load_gen_module(args.gen_script)
    print(f"[init] filters imported: {len(m55.AMHARIC_ONLY)} drift tokens")

    rows = read_jsonl(args.src)
    print(f"[read] {len(rows):,} MCQ records from {os.path.basename(args.src)}")

    # Print roundtrip_question_score distribution — calibrate MIN_ROUNDTRIP_SCORE here
    rqs_vals = sorted(
        v for v in (
            _safe_float(r.get("roundtrip_question_score")) for r in rows
        ) if v is not None
    )
    if rqs_vals:
        n = len(rqs_vals)
        print(f"[dist ] roundtrip_question_score present in {n:,}/{len(rows):,} records")
        print(f"         min={rqs_vals[0]:.3f}  p10={rqs_vals[n // 10]:.3f}  "
              f"median={rqs_vals[n // 2]:.3f}  p90={rqs_vals[int(n * 0.9)]:.3f}  "
              f"max={rqs_vals[-1]:.3f}")
        print(f"         MIN_ROUNDTRIP_SCORE={MIN_ROUNDTRIP_SCORE} "
              f"(calibrate from distribution above before --run)")
    else:
        print(f"[dist ] roundtrip_question_score absent from all records "
              f"(v1 file — Gate 1 Ethiopic proxy only)")

    scored, skipped = [], Counter()
    for i, rec in enumerate(rows):
        s, opts, why = score_record(rec, m55)
        if why:
            skipped[why] += 1
            continue
        scored.append((s, i, rec, opts))
    scored.sort(key=lambda x: -x[0])
    print(f"[score] eligible {len(scored):,} | skipped {sum(skipped.values()):,} "
          f"{dict(skipped)}")
    if scored:
        method_label = ("roundtrip" if scored[0][2].get("roundtrip_question_score")
                        else "options-Ethiopic-proxy")
        print(f"[score] ranking score ({method_label}): "
              f"best {scored[0][0]:.3f}, "
              f"median {scored[len(scored) // 2][0]:.3f}, "
              f"worst {scored[-1][0]:.3f}")

    selected = scored[:args.target]
    if args.limit:
        selected = selected[:args.limit]

    # Warn when v1 (proxy-scored) and v2 (roundtrip-scored) records are mixed —
    # proxy scores cluster near 1.0, roundtrip near 0.8, so proxy records would
    # dominate the top-N selection regardless of actual quality.
    methods = Counter(
        "roundtrip_question_score" if rec.get("roundtrip_question_score") is not None
        else "options_ethiopic_ratio_proxy"
        for _, _, rec, _ in selected
    )
    if len(methods) > 1:
        print(f"[WARN] MIXED SCORING METHODS in selected set — ranks are not comparable.")
        print(f"       {dict(methods)}")
        print(f"       Proxy scores cluster near 1.0; roundtrip scores near 0.8.")
        print(f"       Top-{args.target} selection is biased toward proxy-scored records.")
        print(f"       Fix: run on a pure v2 group_b file, or rank within each method.")

    print(f"[plan ] generating explanations for {len(selected):,} records")

    kept, rejected, rej = [], [], Counter()
    lock = threading.Lock()
    t0 = time.time()

    def attempt(item):
        score, idx, rec, opts = item
        u, a = turns(rec)
        letter = (rec.get("mcq_answer") or "").strip().upper()[:1]
        try:
            raw = ollama_chat(args.model,
                              EXPLAIN_PROMPT.format(question_block=u, letter=letter),
                              {"num_predict": args.num_predict,
                               "temperature": 0.3}, think=False)
        except Exception as e:
            return None, {"idx": idx, "reason": f"ollama_error:{str(e)[:120]}"}
        expl = _THINK_STRIP.sub("", raw).strip()
        nw = len(expl.split())
        if nw < MIN_EXPL_WORDS or nw > MAX_EXPL_WORDS:
            return None, {"idx": idx, "reason": "explanation_length", "n": nw}
        if m55.ethiopic_ratio(expl) < MIN_EXPL_ETHIOPIC:
            return None, {"idx": idx, "reason": "low_ethiopic"}
        if any(t in m55.AMHARIC_ONLY for t in expl.split()):
            return None, {"idx": idx, "reason": "amharic_drift"}
        if m55.latin_token_count(expl) > m55.LATIN_TOKEN_MAX_A:
            return None, {"idx": idx, "reason": "latin_tokens"}
        if expl.strip() in opts.get(letter, ""):
            return None, {"idx": idx, "reason": "restates_option"}
        answer_line = a.strip().split("\n")[0].strip()
        new_rec = json.loads(json.dumps(rec, ensure_ascii=False))
        for msg in new_rec["messages"]:
            if msg.get("role") == "assistant":
                msg["content"] = f"{answer_line}\n\n{expl}"
        new_rec["has_cot"] = True
        new_rec["cot_style"] = "mcq_explanation"
        new_rec["generated_by"] = args.model
        new_rec["template_id"] = str(rec.get("template_id", "")) + "+X"
        new_rec["options_ethiopic_ratio"] = round(score, 4)
        new_rec["scored_by"] = ("roundtrip_question_score"
                                if rec.get("roundtrip_question_score") is not None
                                else "options_ethiopic_ratio_proxy")
        return new_rec, None

    if args.dry_prompt:
        for score, idx, rec, opts in selected[: (args.limit or 3)]:
            u, _a = turns(rec)
            letter = (rec.get("mcq_answer") or "").strip().upper()[:1]
            print(f"\n--- prompt (score {score:.2f}) ---\n"
                  f"{EXPLAIN_PROMPT.format(question_block=u[:500], letter=letter)[:900]}")
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(attempt, it) for it in selected]
            for fut in as_completed(futures):
                r, bad = fut.result()
                with lock:
                    if r is not None:
                        kept.append(r)
                    else:
                        rejected.append(bad)
                        rej[bad["reason"].split(":")[0]] += 1
                    n = len(kept)
                if n and n % 25 == 0:
                    el = time.time() - t0
                    print(f"  [gen] {n:,}/{len(selected):,} kept, "
                          f"{len(rejected):,} rejected, "
                          f"{el / max(1, n):.2f}s/record "
                          f"({args.workers} workers)", flush=True)

    if not args.diagnostic and not args.dry_prompt:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rp = args.out.replace(".jsonl", "_rejected.jsonl")
        with open(rp, "w", encoding="utf-8") as f:
            for r in rejected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    scored_by_counts = Counter(r.get("scored_by", "unknown") for r in kept)
    print(f"  source records    : {len(rows):,}")
    print(f"  eligible          : {len(scored):,}")
    print(f"  skipped pre-gen   : {sum(skipped.values()):,} {dict(skipped)}")
    print(f"  selected          : {len(selected):,}")
    print(f"  emitted           : {len(kept):,}")
    print(f"  scored_by         : {dict(scored_by_counts)}")
    print(f"  rejected post-gen : {len(rejected):,} {dict(rej)}")
    print(f"  output            : "
          f"{args.out if (not args.diagnostic and not args.dry_prompt) else '(nothing written)'}")
    print(f"  ORIGINAL UNTOUCHED: {args.src}")
    return kept


def main():
    p = argparse.ArgumentParser(description="Add Tigrinya explanations to MCQ records")
    p.add_argument("--src", default=DEFAULT_SRC)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--gen-script", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "sft", "generate_sft.py"))
    p.add_argument("--model", default="qwen3:32b")
    p.add_argument("--target", type=int, default=TARGET_DEFAULT)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4,
                   help="concurrent Ollama requests; the 96 GB server has room")
    p.add_argument("--num-predict", type=int, default=512)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--dry-prompt", action="store_true",
                   help="print prompts and scoring only, never call Ollama")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not (args.diagnostic or args.run or args.dry_prompt):
        p.error("pass --diagnostic first, then --run")
    if os.path.abspath(args.src) == os.path.abspath(args.out):
        sys.exit("refusing to overwrite the source file")
    for path in (args.src, args.gen_script):
        if not os.path.exists(path):
            sys.exit(f"missing input: {path}")
    run(args)


if __name__ == "__main__":
    main()
