"""
ablation.py — did continued pre-training actually help?
==============================================================================
The thesis describes a two-stage method and reports one number for one
configuration. That is a description, not evidence. This script produces the
evidence, by scoring four arms on the same held-out questions and testing the
differences between them properly.

  base           google/gemma-4-E4B-it, untouched
  base + SFT     instruction tuning with no continued pre-training
  base + CPT     continued pre-training with no instruction tuning
  CPT + SFT      the system this thesis reports, already measured

WHY A PAIRED TEST AND NOT TWO CONFIDENCE INTERVALS
──────────────────────────────────────────────────
Every arm answers the same 865 questions. That makes the comparison paired,
and paired data must not be analysed as though it were two independent
samples. Overlapping confidence intervals on two arms do not mean the
difference is not significant, and non-overlapping ones overstate the
evidence. What matters is only the questions the two arms disagree about.

So this reports McNemar's test, exact rather than chi-squared, computed on the
discordant pairs alone. At the counts this evaluation produces, the exact
binomial is the right form and the chi-squared approximation is not reliably
so. The discordant counts are printed alongside the p-value, because they are
what a reader should actually look at: a difference of four percentage points
resting on eleven disagreements is a different claim from the same difference
resting on two hundred.

WHAT IT WILL NOT DO
───────────────────
It will not compare arms whose gold-answer sequences differ. If two runs did
not score the same items in the same order, pairing them silently would
produce a p-value about nothing. The script checks and refuses.

It will not invent an arm. Three of the four require a model that has to be
produced first, and for each missing one it prints the exact command.

USAGE
─────
    python scripts/ablation.py --diagnostic
    python scripts/ablation.py --run          # score the arms it can
    python scripts/ablation.py --collect      # analyse what exists

OUTPUT
──────
    logs/ablation.json    per-arm accuracy, pairwise tests, and the pairing
                          check that licenses them
    logs/ablation.txt     the same, readable

Figure 5.9 and Section 5.8 read the JSON.
"""

import io
import os
import sys
import json
import math
import argparse
import subprocess

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")

import collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "thesis_data_from_server", "logs")

# Server-side paths, matching the other runner scripts. Override with --root.
SERVER = _ROOT

ARMS = [
    {
        "key": "base",
        "label": "Base",
        "description": "google/gemma-4-E4B-it, no adaptation of any kind",
        "model": "google/gemma-4-E4B-it",
        "out": "mcq_accuracy_base.json",
        "prereq": None,
    },
    {
        "key": "base_sft",
        "label": "Base + SFT",
        "description": "instruction tuning applied directly to the base model",
        "model": f"{SERVER}/checkpoints/sft_base_only/final",
        "out": "mcq_accuracy_base_sft.json",
        # run_sft.py cannot produce this arm. Its resolve_model() treats
        # --model as a filesystem path, and --allow-base-model only applies
        # when no CPT checkpoint is found, which is not the case here. The
        # patched variant run_sft_ABLATION.py is the one that works, and
        # the flag is --output, not --output-dir.
        "prereq": (f"python {SERVER}/scripts/run_sft_ABLATION.py --run "
                   f"--model google/gemma-4-E4B-it --allow-base-model "
                   f"--output {SERVER}/checkpoints/sft_base_only"),
    },
    {
        "key": "base_cpt",
        "label": "Base + CPT",
        "description": "continued pre-training with no instruction tuning",
        "model": f"{SERVER}/checkpoints/cpt_combined/stage2_final",
        "out": "mcq_accuracy_base_cpt.json",
        "prereq": None,
    },
    {
        "key": "cpt_sft",
        "label": "CPT + SFT",
        "description": "the system this thesis reports",
        "model": f"{SERVER}/checkpoints/sft_v1/final",
        "out": "mcq_accuracy.json",
        "prereq": None,
    },
]


def die(msg):
    sys.exit(f"[fatal] {msg}")


def wilson(k, n, z=1.96):
    """Wilson score interval, as everywhere else in this thesis. Correct at
    small n and where p approaches 0, which the normal approximation is not."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar, on the discordant pairs only.

    b is the count of items the first arm got right and the second wrong,
    c the reverse. Under the null the b successes are Binomial(b + c, 0.5).
    Exact rather than chi-squared because the discordant total here is small
    enough that the approximation is not dependable, and because there is no
    reason to approximate a computation this cheap.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load_arm(path):
    if not os.path.exists(path):
        return None
    try:
        d = json.load(io.open(path, encoding="utf-8"))
    except ValueError as e:
        die(f"{path} is not readable JSON: {e}")
    if "predictions" not in d:
        die(f"{path} carries no per-question predictions, so it cannot be "
            f"paired with another arm. It was written by an older version of "
            f"eval_mcq_accuracy.py. Re-run that arm.")
    return d


def pairing_key(arm):
    """The gold sequence identifies the item set and its order.

    Two runs that produce the same gold sequence scored the same questions in
    the same order. That is the condition under which index pairing is valid,
    and it is checked rather than assumed.
    """
    return [p["gold"] for p in arm["predictions"]]


def correctness(arm):
    return [1 if p.get("pred") == p.get("gold") else 0
            for p in arm["predictions"]]


def main():
    p = argparse.ArgumentParser(
        description="Score and compare the four ablation arms.")
    p.add_argument("--diagnostic", action="store_true",
                   help="report what exists and what is missing, write nothing")
    p.add_argument("--run", action="store_true",
                   help="score any arm whose model exists and whose result "
                        "does not")
    p.add_argument("--collect", action="store_true",
                   help="analyse the arms that already have results")
    p.add_argument("--logs", default=LOGS)
    p.add_argument("--testset", default=None)
    p.add_argument("--eval-script", default=os.path.join(HERE,
                                                         "eval_mcq_accuracy.py"))
    a = p.parse_args()
    if not (a.diagnostic or a.run or a.collect):
        p.error("pass --diagnostic, --run, or --collect")

    print("=" * 74)
    print(" ABLATION" + ("  (diagnostic, nothing written)" if a.diagnostic
                         else ""))
    print("=" * 74)

    state = []
    for arm in ARMS:
        path = os.path.join(a.logs, arm["out"])
        d = load_arm(path)
        # A Hub identifier is always available; a filesystem path has to
        # exist. "google/gemma-4-E4B-it" contains a slash and is not a path.
        m = arm["model"]
        is_path = m.startswith(("/", ".", "~")) or (len(m) > 1 and m[1] == ":")
        model_here = os.path.exists(m) if is_path else True
        state.append({"arm": arm, "path": path, "data": d,
                      "model_present": model_here})
        mark = "scored" if d else ("ready" if model_here else "NO MODEL")
        print(f"  {arm['label']:<14} {mark:<10} {arm['out']}")
        if not d:
            if arm["prereq"] and not model_here:
                print(f"                 produce it first:  {arm['prereq']}")
            print(f"                 then:  python scripts/eval_mcq_accuracy.py "
                  f"--run \\\n"
                  f"                          --model {arm['model']} \\\n"
                  f"                          --out {path}")

    scored = [s for s in state if s["data"]]
    print(f"\n  {len(scored)} of {len(ARMS)} arms scored.")

    if a.diagnostic:
        print("\n" + "=" * 74)
        if len(scored) < 2:
            print(" Not enough arms to compare. Produce the models above, "
                  "then --run.")
        else:
            print(" Run with --collect to analyse, or --run to score the rest.")
        print("=" * 74)
        return 0

    if a.run:
        for s in state:
            if s["data"] or not s["model_present"]:
                continue
            cmd = [sys.executable, a.eval_script, "--run",
                   "--model", s["arm"]["model"], "--out", s["path"]]
            if a.testset:
                cmd += ["--testset", a.testset]
            print(f"\n  scoring {s['arm']['label']} ...")
            print("    " + " ".join(cmd))
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"    FAILED, exit {r.returncode}. Continuing with the "
                      f"other arms.")
                continue
            s["data"] = load_arm(s["path"])
        scored = [s for s in state if s["data"]]

    if len(scored) < 2:
        die("fewer than two arms have results, so there is nothing to "
            "compare. The commands above produce the missing ones.")

    # ── method check, before pairing ────────────────────────────────────────
    # A generatively-scored arm and a likelihood-scored arm answer different
    # questions about the model: one measures what it emits, the other what it
    # ranks. Their gold sequences are identical, so the pairing check below
    # would happily pair them and produce a McNemar p-value comparing two
    # different metrics. Files written before 78b existed carry no method
    # field; those are generative by definition.
    methods = {}
    for s in scored:
        methods.setdefault(s["data"].get("method", "generation"), []).append(
            s["arm"]["label"])
    if len(methods) > 1:
        print("\n  METHOD MISMATCH — nothing was compared.")
        for m, labels in sorted(methods.items()):
            print(f"    {m:<12} {', '.join(labels)}")
        die("arms scored by different methods cannot be compared. Score every "
            "arm with\n        eval_mcq_accuracy.py (generation) or every "
            "arm with\n        eval_mcq_likelihood.py (likelihood), and "
            "keep the two sets of\n        results in separate --logs "
            "directories.")
    method = next(iter(methods))
    print(f"\n  All {len(scored)} scored arms use method: {method}")

    # ── pairing check, before any comparison is made ────────────────────────
    ref = pairing_key(scored[0]["data"])
    comparable, incomparable = [], []
    for s in scored:
        if pairing_key(s["data"]) == ref:
            comparable.append(s)
        else:
            incomparable.append(s)
    if incomparable:
        print("\n  PAIRING FAILED for: "
              + ", ".join(s["arm"]["label"] for s in incomparable))
        print("    These arms did not score the same questions in the same "
              "order as\n    "
              f"{scored[0]['arm']['label']}, so they cannot be paired and are "
              "excluded from\n    the tests. Re-run them against the same "
              "test file.")
    if len(comparable) < 2:
        die("no two arms share an item set, so no paired test is valid.")

    n = len(ref)
    print(f"\n  Pairing verified across {len(comparable)} arms on {n:,} "
          f"questions.")

    results = {"n_questions": n, "arms": [], "pairwise": [],
               "excluded_from_pairing": [s["arm"]["label"]
                                         for s in incomparable]}

    print(f"\n  {'Arm':<14} {'correct':>9} {'accuracy':>10} "
          f"{'95% Wilson':>18}  unparsed")
    for s in comparable:
        d = s["data"]
        corr = correctness(d)
        k = sum(corr)
        lo, hi = wilson(k, n)
        unpars = sum(1 for x in d["predictions"] if x.get("pred") is None)
        row = {"key": s["arm"]["key"], "label": s["arm"]["label"],
               "description": s["arm"]["description"],
               "model": d.get("model"), "n_correct": k, "n": n,
               "accuracy_pct": round(100 * k / n, 2),
               "wilson_lo_pct": round(100 * lo, 2),
               "wilson_hi_pct": round(100 * hi, 2),
               "unparseable": unpars,
               "random_baseline_pct": d.get("random_baseline")}
        results["arms"].append(row)
        print(f"  {row['label']:<14} {k:>4}/{n:<4} {row['accuracy_pct']:>9.2f}% "
              f"  [{row['wilson_lo_pct']:>5.2f}, {row['wilson_hi_pct']:>5.2f}] "
              f"  {unpars:>6}")

    print(f"\n  Pairwise, McNemar exact on discordant pairs only:")
    print(f"  {'comparison':<32} {'diff':>7} {'b':>5} {'c':>5} {'p':>10}")
    for i in range(len(comparable)):
        for j in range(i + 1, len(comparable)):
            A, B = comparable[i], comparable[j]
            ca, cb = correctness(A["data"]), correctness(B["data"])
            b = sum(1 for x, y in zip(ca, cb) if x and not y)
            c = sum(1 for x, y in zip(ca, cb) if y and not x)
            pv = mcnemar_exact(b, c)
            diff = 100 * (sum(cb) - sum(ca)) / n
            name = f"{A['arm']['label']} vs {B['arm']['label']}"
            results["pairwise"].append({
                "a": A["arm"]["key"], "b": B["arm"]["key"], "label": name,
                "accuracy_diff_pp": round(diff, 2),
                "a_right_b_wrong": b, "b_right_a_wrong": c,
                "discordant": b + c, "p_value": round(pv, 6),
                "significant_at_05": bool(pv < 0.05),
                "test": "two-sided exact McNemar on the discordant pairs"})
            print(f"  {name:<32} {diff:>+6.2f} {b:>5} {c:>5} {pv:>10.4f}"
                  + ("  *" if pv < 0.05 else ""))

    # what each stage contributed, where both ends of the comparison exist
    have = {s["arm"]["key"]: s for s in comparable}
    contrib = {}
    for name, (lo_key, hi_key) in {
            "SFT on the base model": ("base", "base_sft"),
            "CPT on the base model": ("base", "base_cpt"),
            "SFT on top of CPT": ("base_cpt", "cpt_sft"),
            "CPT on top of SFT": ("base_sft", "cpt_sft")}.items():
        if lo_key in have and hi_key in have:
            k1 = sum(correctness(have[lo_key]["data"]))
            k2 = sum(correctness(have[hi_key]["data"]))
            contrib[name] = round(100 * (k2 - k1) / n, 2)
    results["stage_contributions_pp"] = contrib
    if contrib:
        print("\n  Attributable to each stage, in percentage points:")
        for k, v in contrib.items():
            print(f"    {k:<26} {v:>+7.2f}")
    missing = [x["arm"]["label"] for x in state if not x["data"]]
    if missing:
        print(f"\n  Not scored, so not attributable: {', '.join(missing)}.")
        results["missing_arms"] = missing

    os.makedirs(a.logs, exist_ok=True)
    jp = os.path.join(a.logs, "ablation.json")
    json.dump(results, io.open(jp, "w", encoding="utf-8"), indent=2,
              ensure_ascii=False)
    tp = os.path.join(a.logs, "ablation.txt")
    with io.open(tp, "w", encoding="utf-8") as f:
        f.write(f"Ablation on {n:,} held-out questions\n\n")
        for r in results["arms"]:
            f.write(f"{r['label']:<14} {r['n_correct']:>4}/{n:<4} "
                    f"{r['accuracy_pct']:>6.2f}%  "
                    f"[{r['wilson_lo_pct']:.2f}, {r['wilson_hi_pct']:.2f}]\n")
        f.write("\nPairwise, two-sided exact McNemar on discordant pairs\n")
        for q in results["pairwise"]:
            f.write(f"{q['label']:<32} {q['accuracy_diff_pp']:>+6.2f} pp   "
                    f"b={q['a_right_b_wrong']} c={q['b_right_a_wrong']}   "
                    f"p={q['p_value']:.4f}"
                    + ("  significant\n" if q["significant_at_05"] else "\n"))
        if contrib:
            f.write("\nAttributable to each stage, percentage points\n")
            for k, v in contrib.items():
                f.write(f"{k:<26} {v:>+7.2f}\n")
        if missing:
            f.write(f"\nNot scored: {', '.join(missing)}\n")

    print(f"\n{'=' * 74}")
    print(f"  -> {jp}")
    print(f"  -> {tp}")
    print("  Section 5.8 and Figure 5.9 read the JSON. Report the discordant\n"
          "  counts beside every p-value: they are what the claim rests on.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
