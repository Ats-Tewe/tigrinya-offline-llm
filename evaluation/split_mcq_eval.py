"""
split_mcq_eval.py — carve a held-out MCQ test set BEFORE any SFT training
=============================================================================
Accuracy on multiple-choice questions is the single metric a thesis reader
understands without explanation, and it is the natural headline result for the
instruction-tuned model. It is only meaningful on questions the model has never
been trained on.

This script produces that held-out set and, just as importantly, produces the
training files with those questions REMOVED, so the separation is enforced by
what is on disk rather than by remembering to do it later.

RUN THIS BEFORE SFT TRAINING, NOT AFTER
───────────────────────────────────────
The perplexity evaluation in Section 92 had to reconstruct a held-out split
after training had already finished. That worked only because the split was
computed from a fixed seed with a deterministic ordering, so it could be
regenerated exactly. That was luck, not design, and it is not a thing to rely
on twice. Here the split is written to disk up front.

WHY THE SPLIT IS BY QUESTION AND NOT BY RECORD
──────────────────────────────────────────────
The Group B files hold 8,465 records covering only 5,772 distinct questions.
2,217 questions appear twice: once as a plain multiple-choice record, and once
again as a record carrying a generated explanation. They are different training
examples but the SAME question with the SAME answer.

A record-level split would therefore routinely place one version of a question
in training and the other in test. The model would arrive at the test question
having already been trained on it, and the resulting accuracy would be inflated
by an unknown amount with nothing in the output to reveal it.

This script hashes the normalised user turn, groups every record sharing a
question, and assigns whole groups to one side or the other. A question that is
in the test set is in the test set in all of its forms.

WHY STRATIFIED BY CATEGORY
──────────────────────────
The 14 MMLU-Pro categories are unevenly represented (law 1,296 records, health
far fewer). An unstratified draw can leave a small category with a handful of
test questions, which makes any per-category accuracy meaningless and can skew
the overall figure if the model is uneven across subjects. Sampling within each
category keeps the test set's composition close to the corpus's.

CHOOSING THE TEST SIZE
──────────────────────
Accuracy is a proportion, so its uncertainty depends on the number of questions:
roughly +/- 1.96 * sqrt(p(1-p)/n). At p = 0.5, 500 questions gives about +/- 4.4
percentage points, 865 gives about +/- 3.3, and 2,000 gives about +/- 2.2. The
default of 0.15 yields ~865 questions, which supports a claim like "62% +/- 3"
while leaving ~85% of the questions for training. The script prints the actual
interval for the size chosen.

Usage
─────
    # inspect the split without writing anything
    python scripts/split_mcq_eval.py --diagnostic \\
        --in <group_b files...>

    # write the held-out test set and the reduced training files
    python scripts/split_mcq_eval.py --run \\
        --in <group_b files...> \\
        --out-dir <directory>

Outputs
───────
    mcq_test_heldout.jsonl        the test set — NEVER train on this
    <name>_TRAIN.jsonl            one per input, test questions removed
    mcq_split_manifest.json       hashes, counts, seed; makes the split auditable

Then, after SFT, score the model on mcq_test_heldout.jsonl by comparing its
answer letter against the `mcq_answer` field.
"""

import os
import sys
import json
import random
import hashlib
import argparse
import collections

SEED = 20260816
TEST_FRAC = 0.15
MIN_PER_CATEGORY = 10       # below this a per-category accuracy is not reportable


def qhash(rec):
    """Stable identity for a question, from its normalised user turn.

    Whitespace is collapsed because the same question reaches the two file
    families through different templates, which differ in line breaks and
    spacing while carrying identical wording. Hashing the raw string would
    treat those as distinct questions and defeat the whole purpose of grouping.
    """
    users = [m for m in rec.get("messages", []) if m.get("role") == "user"]
    if not users:
        return None
    return hashlib.md5(" ".join(users[0].get("content", "").split())
                       .encode("utf-8")).hexdigest()


def load(paths):
    recs = []
    for p in paths:
        if not os.path.exists(p):
            sys.exit(f"[error] input not found: {p}")
        n = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                r["_src_file"] = os.path.basename(p)
                recs.append(r)
                n += 1
        print(f"[load] {os.path.basename(p):45s} {n:6,} records")
    return recs


def ci95(n, p=0.5):
    return 1.96 * ((p * (1 - p) / n) ** 0.5) * 100 if n else float("nan")


def main():
    ap = argparse.ArgumentParser(
        description="Carve a question-level held-out MCQ test set")
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--test-frac", type=float, default=TEST_FRAC)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    if not (args.diagnostic or args.run):
        sys.exit("[error] pass --diagnostic or --run")
    if args.run and not args.out_dir:
        sys.exit("[error] --run requires --out-dir")

    recs = load(args.inputs)

    # ── group records by question ───────────────────────────────────────────
    groups = collections.defaultdict(list)
    no_q = 0
    for r in recs:
        h = qhash(r)
        if h is None:
            no_q += 1
            continue
        groups[h].append(r)
    if no_q:
        print(f"[warn] {no_q:,} records had no user turn and were dropped")

    n_multi = sum(1 for v in groups.values() if len(v) > 1)
    print(f"\n[group] {len(recs):,} records -> {len(groups):,} distinct questions")
    print(f"[group] {n_multi:,} questions appear in more than one record "
          f"(plain + explanation forms of the same question)")
    print( "[group] whole question groups are assigned together, so no question "
           "can straddle the split")

    # ── category of a question: the majority label among its records ────────
    qcat = {}
    for h, rs in groups.items():
        c = collections.Counter(str(r.get("category") or "unknown") for r in rs)
        qcat[h] = c.most_common(1)[0][0]

    by_cat = collections.defaultdict(list)
    for h, c in qcat.items():
        by_cat[c].append(h)

    # ── stratified draw ─────────────────────────────────────────────────────
    rng = random.Random(args.seed)
    test_q = set()
    print(f"\n[split] stratified by category, seed={args.seed}, "
          f"test_frac={args.test_frac}")
    print(f"  {'category':16s} {'questions':>10s} {'-> test':>8s}")
    for cat in sorted(by_cat):
        hs = sorted(by_cat[cat])          # sort first: dict order must not leak in
        rng.shuffle(hs)
        k = max(1, round(len(hs) * args.test_frac))
        test_q.update(hs[:k])
        flag = "" if k >= MIN_PER_CATEGORY else f"   (under {MIN_PER_CATEGORY} "
        if flag:
            flag += "— per-category accuracy not reportable here)"
        print(f"  {cat:16s} {len(hs):10,} {k:8,}{flag}")

    test_recs = [r for h in test_q for r in groups[h]]
    train_recs = [r for h, rs in groups.items() if h not in test_q for r in rs]

    print(f"\n[split] questions : {len(test_q):,} test / "
          f"{len(groups) - len(test_q):,} train")
    print(f"[split] records   : {len(test_recs):,} test / {len(train_recs):,} train")

    # ── what the test set can actually support ──────────────────────────────
    n = len(test_q)
    ans = collections.Counter(str(r.get("mcq_answer") or "?") for r in test_recs)
    n_opt = len([a for a in ans if a not in ("?", "None")])
    print(f"\n[power] {n:,} test questions -> 95% CI about +/- {ci95(n):.1f} "
          f"percentage points at 50% accuracy")
    print(f"[power] {n_opt} answer letters in use -> random-guess baseline "
          f"{100.0/max(1,n_opt):.1f}%")
    print(f"[power] answer distribution: {dict(sorted(ans.items()))}")

    # ── verification: the split must not leak ───────────────────────────────
    th = {qhash(r) for r in test_recs}
    rh = {qhash(r) for r in train_recs}
    overlap = th & rh
    print(f"\n[verify] question overlap between test and train: {len(overlap)}")
    if overlap:
        sys.exit("[verify] FAILED — a question appears on both sides. Do not use "
                 "this split.")
    if len(test_recs) + len(train_recs) != len(recs) - no_q:
        sys.exit("[verify] FAILED — record count does not reconcile.")
    print("[verify] OK: disjoint by question, and all records accounted for")

    if args.diagnostic:
        print("\n[diagnostic] nothing written. Re-run with --run --out-dir <dir>")
        return

    # ── write ───────────────────────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)

    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                r = {k: v for k, v in r.items() if k != "_src_file"}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[out] {len(rows):6,} -> {path}")

    dump(os.path.join(args.out_dir, "mcq_test_heldout.jsonl"), test_recs)

    # One training file per input, so the SFT mix keeps its existing shape and
    # only loses the held-out questions.
    per_file = collections.defaultdict(list)
    for r in train_recs:
        per_file[r["_src_file"]].append(r)
    for src, rows in sorted(per_file.items()):
        dump(os.path.join(args.out_dir, src.replace(".jsonl", "_TRAIN.jsonl")), rows)

    manifest = {
        "seed": args.seed,
        "test_frac": args.test_frac,
        "inputs": [os.path.abspath(p) for p in args.inputs],
        "n_questions_total": len(groups),
        "n_questions_test": len(test_q),
        "n_records_test": len(test_recs),
        "n_records_train": len(train_recs),
        "ci95_pp_at_50pct": round(ci95(len(test_q)), 2),
        "random_baseline_pct": round(100.0 / max(1, n_opt), 2),
        "test_question_hashes": sorted(test_q),
    }
    mp = os.path.join(args.out_dir, "mcq_split_manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[out] manifest -> {mp}")

    print("\n" + "=" * 68)
    print("  Train SFT on the *_TRAIN.jsonl files ONLY.")
    print("  mcq_test_heldout.jsonl must never enter training, at any stage.")
    print("  The manifest lists every held-out question hash, so contamination")
    print("  can be checked later against any training file.")
    print("=" * 68)


if __name__ == "__main__":
    main()
