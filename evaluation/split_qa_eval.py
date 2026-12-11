"""
split_qa_eval.py — held-out test sets for the Group A and Group C QA records
===============================================================================
Companion to split_mcq_eval.py, which did the same job for the multiple-
choice records. Same principle, different grouping key.

WHY A SEPARATE SCRIPT AND NOT A FLAG ON 73
──────────────────────────────────────────
`split_mcq_eval` groups by question hash because a Group B question can appear twice,
as a plain record and as an explanation record. Groups A and C leak through a
different route, so the grouping key differs, and folding both into one script
would have meant a strategy argument whose wrong setting fails silently. A
wrong grouping key does not raise — it produces a split that looks correct and
leaks. Two scripts with one explicit strategy each is safer than one script
with a mode.

THE TWO LEAK ROUTES
───────────────────
Group A (tigrigna_qa, 26,547 records): the user turn is a bare question of
35-50 characters with no passage attached. 5,038 questions occur more than
once, up to nine times. Grouping key is the normalised question text.

Group C (generated tasks, 12,926 records): records carry a `chunk_id` naming
the source passage they were generated from, and several task types are
generated from the same chunk. A record-level split would place a cloze item
built from a passage in training and a summarisation item built from the SAME
passage in test — the model would have been trained on the exact text it is
then asked about. Grouping key is `chunk_id`.

1,373 Group C records (BBC-derived title, summarisation, qa, cot and multiturn
tasks) carry `chunk_id: None`. Grouping all of them under the single key None
would place 11% of the group on one side of the split in a lump, so they fall
back to the normalised user-turn hash instead. That fallback is reported in the
output rather than applied quietly, because a large fallback count would mean
the provenance metadata is missing and the split is weaker than it appears.

WHAT THESE SETS ARE FOR
───────────────────────
Group A supports exact-match and token-level F1 against the reference answer.
Group C is heterogeneous — cloze, reordering, titling, summarisation,
cross-lingual explanation — and no single metric covers it; it is most useful
split by task_type, with exact-match on cloze and chrF or human judgement on
the generative types. Neither set carries a gold label as clean as Group B's
`mcq_answer`, so accuracy on the MCQ set remains the headline number.

Usage
─────
    python scripts/split_qa_eval.py --diagnostic --in <file> --group-key auto
    python scripts/split_qa_eval.py --run --in <file> --out-dir <dir> \\
        --group-key auto --test-frac 0.10
"""

import os
import sys
import json
import random
import hashlib
import argparse
import collections

SEED = 20260816
TEST_FRAC = 0.10
MIN_PER_STRATUM = 10


def norm_hash(text):
    return hashlib.md5(" ".join((text or "").split()).encode("utf-8")).hexdigest()


def user_turn(rec):
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def group_key(rec, strategy):
    """Return (key, used_fallback).

    'auto'    — chunk_id when it is present and not null, else the user turn.
    'chunk'   — chunk_id only; records without one are an error, not a fallback.
    'question'— the user turn always.
    """
    if strategy in ("auto", "chunk"):
        cid = rec.get("chunk_id")
        if cid not in (None, "", "None"):
            return f"chunk:{cid}", False
        if strategy == "chunk":
            return None, False
    return f"q:{norm_hash(user_turn(rec))}", True


def ci95(n, p=0.5):
    return 1.96 * ((p * (1 - p) / n) ** 0.5) * 100 if n else float("nan")


def main():
    ap = argparse.ArgumentParser(description="Held-out split for QA-style SFT data")
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--group-key", choices=["auto", "chunk", "question"],
                    default="auto")
    ap.add_argument("--stratify-by", default="auto",
                    help="record field to stratify on, or 'auto' / 'none'")
    ap.add_argument("--test-frac", type=float, default=TEST_FRAC)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    if not (args.diagnostic or args.run):
        sys.exit("[error] pass --diagnostic or --run")
    if args.run and not args.out_dir:
        sys.exit("[error] --run requires --out-dir")

    recs = []
    for p in args.inputs:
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
        print(f"[load] {os.path.basename(p):42s} {n:7,} records")

    # ── group ───────────────────────────────────────────────────────────────
    groups, n_fb, n_bad = collections.defaultdict(list), 0, 0
    for r in recs:
        k, fb = group_key(r, args.group_key)
        if k is None:
            n_bad += 1
            continue
        groups[k].append(r)
        n_fb += bool(fb and args.group_key == "auto")

    if n_bad:
        sys.exit(f"[error] {n_bad:,} records lack chunk_id under --group-key chunk")
    print(f"\n[group] strategy={args.group_key}: {len(recs):,} records -> "
          f"{len(groups):,} groups")
    n_multi = sum(1 for v in groups.values() if len(v) > 1)
    print(f"[group] {n_multi:,} groups hold more than one record; all records in "
          f"a group go to the same side")
    if n_fb:
        pct = 100.0 * n_fb / max(1, len(recs))
        print(f"[group] {n_fb:,} records ({pct:.1f}%) had no usable chunk_id and "
              f"fell back to the user-turn hash")
        if pct > 25:
            print("[group] WARNING: that fallback share is high. The split is "
                  "then only as good as question-level dedup, and passages "
                  "shared across those records can straddle it.")

    # ── stratify ────────────────────────────────────────────────────────────
    field = args.stratify_by
    if field == "auto":
        for cand in ("source", "task_type", "domain"):
            vals = {str(r.get(cand)) for r in recs}
            if len(vals) > 1:
                field = cand
                break
        else:
            field = "none"
        print(f"[strat] auto-selected field: {field}")

    if field == "none":
        strata = {"all": sorted(groups)}
    else:
        gs = {}
        for k, rs in groups.items():
            c = collections.Counter(str(r.get(field)) for r in rs)
            gs[k] = c.most_common(1)[0][0]
        strata = collections.defaultdict(list)
        for k, s in gs.items():
            strata[s].append(k)

    rng = random.Random(args.seed)
    test_k = set()
    print(f"\n[split] seed={args.seed}  test_frac={args.test_frac}  "
          f"stratify_by={field}")
    print(f"  {'stratum':22s} {'groups':>9s} {'-> test':>8s}")
    for s in sorted(strata):
        ks = sorted(strata[s])
        rng.shuffle(ks)
        n = max(1, round(len(ks) * args.test_frac))
        test_k.update(ks[:n])
        warn = "" if n >= MIN_PER_STRATUM else "   (thin — not reportable alone)"
        print(f"  {s:22s} {len(ks):9,} {n:8,}{warn}")

    test = [r for k in test_k for r in groups[k]]
    train = [r for k, rs in groups.items() if k not in test_k for r in rs]
    print(f"\n[split] groups  : {len(test_k):,} test / "
          f"{len(groups) - len(test_k):,} train")
    print(f"[split] records : {len(test):,} test / {len(train):,} train")
    print(f"[power] {len(test):,} test records -> 95% CI about "
          f"+/- {ci95(len(test)):.1f} pp at 50%")

    tk = {group_key(r, args.group_key)[0] for r in test}
    rk = {group_key(r, args.group_key)[0] for r in train}
    leak = tk & rk
    print(f"\n[verify] group overlap between test and train: {len(leak)}")
    if leak:
        sys.exit("[verify] FAILED — do not use this split.")
    if len(test) + len(train) != len(recs):
        sys.exit("[verify] FAILED — record counts do not reconcile.")
    print("[verify] OK: disjoint by group, all records accounted for")

    by_tt = collections.Counter(str(r.get("task_type")) for r in test)
    print(f"[verify] test task_type mix: {dict(by_tt.most_common(8))}")

    if args.diagnostic:
        print("\n[diagnostic] nothing written. Re-run with --run --out-dir <dir>")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.basename(args.inputs[0]).replace(".jsonl", "")

    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items()
                                    if k != "_src_file"},
                                   ensure_ascii=False) + "\n")
        print(f"[out] {len(rows):7,} -> {path}")

    dump(os.path.join(args.out_dir, f"{stem}_TEST.jsonl"), test)
    dump(os.path.join(args.out_dir, f"{stem}_TRAIN.jsonl"), train)

    with open(os.path.join(args.out_dir, f"{stem}_split_manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed, "test_frac": args.test_frac,
            "group_key": args.group_key, "stratify_by": field,
            "inputs": [os.path.abspath(p) for p in args.inputs],
            "n_groups": len(groups), "n_groups_test": len(test_k),
            "n_records_test": len(test), "n_records_train": len(train),
            "n_fallback_records": n_fb,
            "ci95_pp_at_50pct": round(ci95(len(test)), 2),
            "test_group_keys": sorted(test_k),
        }, f, indent=2)
    print(f"[out] manifest -> {args.out_dir}")
    print("\nTrain on *_TRAIN.jsonl only. *_TEST.jsonl must never enter training.")


if __name__ == "__main__":
    main()
