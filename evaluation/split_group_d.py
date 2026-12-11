"""
split_group_d.py — held-out test set for the Group D translation pairs
==============================================================================
Third in the series after split_mcq_eval.py (question hash) and
split_qa_eval.py (chunk_id / question hash). Same principle, third grouping
key, and — following the reasoning in 95.1 — a separate script rather than a
mode on 74, because a wrong grouping key does not raise. It produces a split
that reconciles, verifies as disjoint, and leaks.

SECTION 95.5 DEFERRED THIS SPLIT PENDING MEASUREMENT. HERE IS THE MEASUREMENT.
─────────────────────────────────────────────────────────────────────────────
Run over all 100,000 records:

    source payload   99,357 distinct   566 repeat, max 11   1.21% of records
    target text      99,143 distinct   788 repeat, max  9   1.65% of records
    (source,target)  99,421 distinct   535 repeat, max  8   1.11% of records

(The source figure is 573 under a case-folding normalisation and 566 under the
whitespace-only `norm_hash` used by scripts 73 and 74. This script keeps the
73/74 convention so the three splits are comparable; the seven-record
difference is English case variants and does not change any conclusion. The
numbers above are recomputed and printed on every run rather than trusted from
this comment.)

1.2% of records share a source sentence with another record. That is an order
of magnitude cleaner than Group A, where 5,036 of 21,503 questions repeated.
The expected damage from a plain record-level 10% split is about 25 test
records whose source text also sits in train — 0.25% of the test set, which
would not move a corpus-level chrF figure at all.

So grouping is NOT load-bearing here the way it was for Groups A and B. It is
cheap insurance, and it is applied because it costs nothing, not because the
measurement demanded it. Recording that distinction matters: the thesis should
not claim Group D needed group-level splitting on the same evidence that Groups
A and B did.

Two things the measurement DID change:

1. `direction` is uniform — all 100,000 records are en2ti. There is therefore no
   within-file risk of the same sentence appearing as both input and output.
   There IS a cross-file risk; see THE TI2EN TRAP below.

2. 412 repeated sources span more than one `template_id`. The same English
   passage is presented under different instruction wrappers. Stratifying by
   template without grouping would separate those; grouping by source hash
   handles it. `source` (the five corpora) is the stratification field, and
   repeated sources never cross it — 0 of 573 do.

THESE ARE PASSAGES, NOT SENTENCES
─────────────────────────────────
Median source length is 52 words / 327 characters, and 38% of records exceed 60
words. Sentence-level BLEU on units of this length is dominated by length and
brevity-penalty effects and is not comparable to any published MT number, all
of which are computed over sentences. chrF is the more defensible headline for
this set, with BLEU reported alongside if at all. This is a property of the
data, not of the split, and it belongs in the thesis's methods section rather
than being discovered at write-up.

WHY --test-frac DEFAULTS TO 0.02 AND NOT 0.10
─────────────────────────────────────────────
`split_mcq_eval` and 74 hold out 10-15%, correctly, because accuracy on 865 or 2,640
items needs every item it can get. A translation metric does not behave that
way: chrF and BLEU are corpus-level statistics that stabilise by a couple of
thousand segments — standard WMT test sets are around 2,000 — and adding
segments past that buys almost nothing.

At 10% this script would hold out 10,000 records and remove 8,000 usable
training pairs from the largest group in the corpus to measure nothing extra.
2% gives 2,000 test segments and returns those 8,000 to training. Raise it with
--test-frac if a per-source breakdown is wanted: 2% still leaves only ~400 per
source across the five corpora.

THE TI2EN TRAP — READ BEFORE BUILDING TI->EN RECORDS
────────────────────────────────────────────────────
`run_build_ti2en` in merge_and_fix_sft.py builds reverse-direction records
by walking this same file `for r in reversed(rows)` — tail-first — and already
guards against overlap with the FRONT of the file, which is what the en2ti
merge consumes. It has no knowledge of a held-out split.

So once this split exists, a later ti2en build will take test-side pairs from
the tail, reverse them, and put them in training. The model would then be
scored on translating English passages whose Tigrinya it had been trained to
produce, in the other direction, from the identical pair. The existing
`front_used` guard does not catch this because it only looks at the front.

This script therefore writes `group_d_TEST_source_hashes.json` beside the
split. Before running --build-ti2en, add the corresponding guard to
run_build_ti2en: load that file and skip any pair whose English hash is in it.
The hash construction is deliberately identical to the one that function
already uses on its own English side, so the two sets are directly comparable.

Usage
─────
    python scripts/split_group_d.py --diagnostic --in <file>
    python scripts/split_group_d.py --run --in <file> --out-dir <dir>
"""

import os
import re
import sys
import json
import random
import hashlib
import argparse
import collections

SEED = 20260816
TEST_FRAC = 0.02
MIN_PER_STRATUM = 10
WS = re.compile(r"\s+")


def norm_hash(text):
    return hashlib.md5(" ".join((text or "").split()).encode("utf-8")).hexdigest()


def user_turn(rec):
    for m in rec.get("messages", []):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def assistant_turn(rec):
    for m in rec.get("messages", []):
        if m.get("role") == "assistant":
            return m.get("content", "")
    return ""


def payload(u):
    """The source passage, stripped of the instruction wrapper.

    The user turn is an instruction line plus the English passage. Hashing the
    whole turn would still group correctly, but it would also make two records
    of the same passage under different templates look distinct — and 412
    repeated sources here do span more than one template_id. The payload is the
    longest line; instruction wrappers in this file are all short.
    """
    lines = [x for x in (u or "").split("\n") if x.strip()]
    return max(lines, key=len).strip() if lines else ""


def group_key(rec):
    return f"src:{norm_hash(payload(user_turn(rec)))}"


def ci95(n, p=0.5):
    return 1.96 * ((p * (1 - p) / n) ** 0.5) * 100 if n else float("nan")


def main():
    ap = argparse.ArgumentParser(
        description="Held-out split for the Group D translation pairs")
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--stratify-by", default="source")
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

    # ── structure report, printed every run ──────────────────────────────────
    # This is the evidence for the choice of key. It is recomputed rather than
    # quoted from the docstring so that it cannot silently go stale if the
    # input file changes.
    src_c = collections.Counter(group_key(r) for r in recs)
    tgt_c = collections.Counter(norm_hash(assistant_turn(r)) for r in recs)
    dup_src = {k: v for k, v in src_c.items() if v > 1}
    n_dup = sum(dup_src.values())
    print(f"\n[struct] source sentences : {len(src_c):,} distinct, "
          f"{len(dup_src):,} repeated ({n_dup:,} records, "
          f"{100 * n_dup / len(recs):.2f}%)")
    print(f"[struct] target sentences : {len(tgt_c):,} distinct")
    dirs = collections.Counter(str(r.get("direction")) for r in recs)
    print(f"[struct] direction        : {dict(dirs)}")
    if len(dirs) > 1:
        print("[struct] WARNING: more than one direction present. Check whether "
              "any source text appears as both input and output before trusting "
              "this split.")
    words = sorted(len(payload(user_turn(r)).split()) for r in recs)
    print(f"[struct] source length    : p50={words[len(words)//2]} "
          f"p90={words[int(len(words)*.9)]} max={words[-1]} words")
    if words[len(words) // 2] > 30:
        print("[struct] NOTE: these are passages, not sentences. Prefer chrF "
              "over BLEU; sentence-level BLEU on this length is not comparable "
              "to published MT figures.")

    groups = collections.defaultdict(list)
    for r in recs:
        groups[group_key(r)].append(r)

    field = args.stratify_by
    strata = collections.defaultdict(set)
    for k, rows in groups.items():
        strata[str(rows[0].get(field))].add(k)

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
    print(f"[power] {len(test):,} test segments — ample for corpus chrF; "
          f"WMT test sets are about 2,000")

    # ── verification ─────────────────────────────────────────────────────────
    tk = {group_key(r) for r in test}
    rk = {group_key(r) for r in train}
    leak = tk & rk
    print(f"\n[verify] source-key overlap test/train : {len(leak)}")
    if leak:
        sys.exit("[verify] FAILED — do not use this split.")
    if len(test) + len(train) != len(recs):
        sys.exit("[verify] FAILED — record counts do not reconcile.")

    # The target side is checked separately. Two different English passages can
    # legitimately share a Tigrinya translation (short or formulaic segments),
    # so this is reported rather than fatal — but a large number would mean the
    # metric is being computed against references the model has produced before.
    t_tgt = {norm_hash(assistant_turn(r)) for r in test}
    r_tgt = {norm_hash(assistant_turn(r)) for r in train}
    shared_tgt = t_tgt & r_tgt
    print(f"[verify] target-side overlap test/train: {len(shared_tgt)} "
          f"({100 * len(shared_tgt) / max(1, len(t_tgt)):.2f}% of test targets)")
    if len(shared_tgt) > 0.02 * len(t_tgt):
        print("[verify] WARNING: over 2% of test references also appear as "
              "training references. chrF will be optimistic by roughly that "
              "share. Consider grouping on the pair rather than the source.")
    print("[verify] OK: disjoint by source, all records accounted for")

    by_src = collections.Counter(str(r.get("source")) for r in test)
    print(f"[verify] test source mix: {dict(by_src.most_common())}")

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

    # Exclusion list for run_build_ti2en. See THE TI2EN TRAP in the header: that
    # function walks this file tail-first and would otherwise pull held-out
    # pairs into training in the reverse direction. The hash here is over the
    # English payload, matching what that function computes on its own side.
    ti2en_path = os.path.join(args.out_dir, "group_d_TEST_source_hashes.json")
    with open(ti2en_path, "w", encoding="utf-8") as f:
        json.dump({
            "purpose": "English source hashes held out of Group D training. "
                       "run_build_ti2en must skip any pair whose English side "
                       "hashes to one of these, or the reverse-direction "
                       "records will contain the held-out pairs.",
            "hash": "md5 of the whitespace-collapsed English payload",
            "n": len(tk),
            "hashes": sorted(k.split(":", 1)[1] for k in tk),
        }, f, indent=1)
    print(f"[out] ti2en exclusion list -> {ti2en_path}")

    with open(os.path.join(args.out_dir, f"{stem}_split_manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed, "test_frac": args.test_frac,
            "group_key": "source_payload_hash", "stratify_by": field,
            "inputs": [os.path.abspath(p) for p in args.inputs],
            "n_groups": len(groups), "n_groups_test": len(test_k),
            "n_records_test": len(test), "n_records_train": len(train),
            "n_source_repeats": len(dup_src),
            "n_target_overlap": len(shared_tgt),
            "median_source_words": words[len(words) // 2],
            "recommended_metric": "chrF (passages, not sentences)",
            "test_group_keys": sorted(test_k),
        }, f, indent=2)
    print(f"[out] manifest -> {args.out_dir}")
    print("\nTrain on *_TRAIN.jsonl only. *_TEST.jsonl must never enter "
          "training, in either direction — see THE TI2EN TRAP.")


if __name__ == "__main__":
    main()
