"""
dump_val_split.py — reproduce and persist the CPT held-out validation set
=============================================================================
`run_cpt` builds its 5% validation split in memory and never writes it out, so
after training there is no file containing the text the model did not see. That
makes an honest generalisation number impossible to produce after the fact.

This script regenerates that exact split and writes it to disk.

WHY THIS IS THE RIGHT HELD-OUT SET
──────────────────────────────────
Two other candidates were considered and rejected:

  tigrigna_qa          — has no "text" field at all (only "messages"), so the
                         evaluator reads nothing from it.
  MMLU_Pro_synthetic   — has "text", but it is multiple-choice question format
                         ("Question: ... Options: A) ..."), not prose, and it is
                         NLLB output. Perplexity on it measures neither native
                         Tigrinya nor the register the model is deployed for.

The validation split has neither problem: it is the same native prose the model
was trained on, drawn from the same 21 sources, and it is the exact text held
out during training.

WHY IT REPRODUCES EXACTLY
─────────────────────────
`train_val_split` shuffles with `random.Random(SEED)` at a fixed seed and takes
a fixed prefix, and `load_texts` iterates patterns in the given order with
`sorted(glob(...))` inside each. Same globs in the same order therefore produce
the same list, the same shuffle, and the same split — bit for bit.

**Pass the globs in the SAME ORDER as the training run.** A different order
gives a different (still valid, but different) split, and the resulting number
would no longer be "text this model never saw".

Usage
─────
    python scripts/dump_val_split.py \\
        --cpt-script scripts/run_cpt.py \\
        --out /workspace/atsbaha_tigrinya/eval/native_val_heldout.jsonl \\
        --native-glob <the same 21 paths, same order, as the training run>

Then:
    python scripts/eval_cpt_stage1.py --eval-file <that file> ...
"""

import os
import sys
import json
import argparse
import random

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cpt_functions(path):
    """Extract load_texts / train_val_split from run_cpt.py WITHOUT importing it.

    Importing the module would pull in torch, which is not present on every
    machine that needs to produce this split. Instead the two function
    definitions and the two constants are lifted out of the source by AST and
    exec'd in a clean namespace.

    This is not a reimplementation: it is the original source text, executed.
    A hand-written copy that drifted from the original by even one shuffle call
    would silently yield a different split, and the resulting perplexity would
    be quietly wrong while looking fine.
    """
    import ast, glob as _g
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    want_fn = {"load_texts", "train_val_split"}
    want_const = {"SEED", "VAL_FRAC"}
    picked = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want_fn:
            picked.append(node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in want_const:
                    picked.append(node)
    missing = want_fn - {n.name for n in picked if isinstance(n, ast.FunctionDef)}
    if missing:
        sys.exit(f"could not find {missing} in {path}")
    ns = {"glob_module": _g, "json": json, "os": os, "random": random,
          "log": _QuietLog(), "List": list}
    exec(compile(ast.Module(body=picked, type_ignores=[]), path, "exec"), ns)
    return ns


class _QuietLog:
    def info(self, *a, **k): pass
    def warning(self, msg, *a, **k): print(f"  WARNING {msg}")


def main():
    p = argparse.ArgumentParser(
        description="Dump the CPT held-out validation split to JSONL")
    p.add_argument("--cpt-script", default=os.path.join(HERE, "run_cpt.py"))
    p.add_argument("--native-glob", nargs="+", required=True,
                   help="SAME paths in the SAME ORDER as the training run")
    p.add_argument("--out", required=True)
    p.add_argument("--val-frac", type=float, default=None,
                   help="defaults to VAL_FRAC in the CPT script")
    p.add_argument("--seed", type=int, default=None,
                   help="defaults to SEED in the CPT script")
    args = p.parse_args()

    cpt = load_cpt_functions(args.cpt_script)
    val_frac = args.val_frac if args.val_frac is not None else cpt["VAL_FRAC"]
    seed = args.seed if args.seed is not None else cpt["SEED"]
    print(f"[cfg] val_frac={val_frac}  seed={seed}  "
          f"(from {os.path.basename(args.cpt_script)})")

    texts = cpt["load_texts"](args.native_glob, label="native")
    if not texts:
        sys.exit("no texts loaded — check --native-glob")
    train, val = cpt["train_val_split"](texts, val_frac, seed)
    print(f"[split] {len(texts):,} documents -> "
          f"train {len(train):,} / val {len(val):,}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_chars = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for t in val:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
            n_chars += len(t)
    print(f"[out] {len(val):,} held-out documents, {n_chars/1e6:.1f} M chars "
          f"-> {args.out}")
    print("\nThis is text the CPT model never saw. Perplexity on it is a "
          "generalisation figure and is the number that belongs in the thesis.")


if __name__ == "__main__":
    main()
