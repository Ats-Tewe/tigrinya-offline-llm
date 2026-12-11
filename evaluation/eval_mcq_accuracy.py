"""
eval_mcq_accuracy.py — accuracy on the held-out MCQ test set
==============================================================================
The instruction-tuning metric, and the thesis headline. Scores the SFT model on
the 1,273 held-out records from Section 94, deduplicated to their 865 distinct
questions so a question appearing twice cannot count twice.

No Ethiopic is written in this file. The gold letter and the predicted letter
are both located structurally, by matching a standalone [A-J] after a colon or
at the start of a line, so nothing depends on a hand-typed string (rule 1).

    python eval_mcq_accuracy.py --diagnostic          # 20 items, no scoring claim
    python eval_mcq_accuracy.py --run
    python eval_mcq_accuracy.py --run --model <path>  # e.g. a base-model ablation
"""
import io, os, re, sys, json, math, argparse, collections
import os

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")


MODEL   = os.path.join(_ROOT, 'checkpoints/sft_v1/final')
TESTSET = os.path.join(_ROOT, 'sft_data/eval/mcq_split/mcq_test_heldout.jsonl')
OUT     = os.path.join(_ROOT, 'logs/mcq_accuracy.json')

# A choice letter standing alone: after a colon, or opening a line. MMLU-Pro
# uses ten options, so A-J.
LETTER = re.compile(r"(?:^|[:\n])\s*\(?([A-J])\)?(?:\s|[.)\]]|$)")


def letter(text):
    m = LETTER.search(text or "")
    return m.group(1) if m else None


def turns(rec):
    u = a = ""
    for m in rec.get("messages") or []:
        if m.get("role") == "user" and not u:
            u = m.get("content") or ""
        elif m.get("role") == "assistant" and not a:
            a = m.get("content") or ""
    return u, a


def ci95(n, p):
    return 1.96 * math.sqrt(p * (1 - p) / n) * 100 if n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--testset", default=TESTSET)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if not (a.diagnostic or a.run):
        sys.exit("[error] pass --diagnostic or --run")

    # ── load and deduplicate by question ─────────────────────────────────────
    rows, skipped = {}, 0
    with io.open(a.testset, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            u, gold_txt = turns(r)
            g = letter(gold_txt)
            if not g:
                skipped += 1
                continue
            k = " ".join(u.split())
            if k not in rows:
                rows[k] = {"user": u, "gold": g, "cat": r.get("category")
                           or r.get("mmlu_category") or r.get("source")}
    items = list(rows.values())
    print(f"[data] {len(items):,} distinct questions "
          f"({skipped} record(s) with no parseable gold letter)")
    dist = collections.Counter(x["gold"] for x in items)
    print(f"[data] gold letter distribution: {dict(sorted(dist.items()))}")
    print(f"[data] random-guess baseline: {100/len(dist):.1f}%")
    if a.diagnostic:
        items = items[:20]
        print("[diagnostic] scoring 20 items only — NOT a reportable figure")

    # ── model ────────────────────────────────────────────────────────────────
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"[model] {a.model}")
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, device_map="cuda")
    except Exception:
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(
            a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    # ── generate ─────────────────────────────────────────────────────────────
    n_ok = n_unparsed = 0
    preds = []
    for i in range(0, len(items), a.batch_size):
        batch = items[i:i + a.batch_size]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": x["user"]}],
            tokenize=False, add_generation_prompt=True) for x in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=4096).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                               skip_special_tokens=True)
        for x, g in zip(batch, gen):
            p = letter(g)
            if p is None:
                n_unparsed += 1
            elif p == x["gold"]:
                n_ok += 1
            preds.append({"gold": x["gold"], "pred": p, "cat": x["cat"],
                          "raw": g[:60]})
        done = min(i + a.batch_size, len(items))
        print(f"  [eval] {done:,}/{len(items):,}  "
              f"acc so far {100*n_ok/done:.1f}%", flush=True)

    n = len(items)
    acc = n_ok / n
    print("\n" + "=" * 60)
    print(f"  correct              : {n_ok:,} / {n:,}")
    print(f"  ACCURACY             : {100*acc:.2f}%  +/- {ci95(n, acc):.2f} pp")
    print(f"  random baseline      : {100/len(dist):.1f}%")
    print(f"  unparseable outputs  : {n_unparsed:,} "
          f"({100*n_unparsed/n:.1f}%)  <- counted as wrong")
    print("=" * 60)

    by = collections.defaultdict(lambda: [0, 0])
    for p in preds:
        c = str(p["cat"])
        by[c][1] += 1
        by[c][0] += int(p["pred"] == p["gold"])
    print("\n  by category (>=10 items only; smaller strata not reportable):")
    for c, (ok, tot) in sorted(by.items(), key=lambda x: -x[1][1]):
        if tot >= 10:
            print(f"    {c:<28}{ok:>5}/{tot:<5}  {100*ok/tot:5.1f}%")

    if a.diagnostic:
        print("\n[diagnostic] nothing written.")
        return
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "testset": a.testset,
                   "n_questions": n, "n_correct": n_ok,
                   "accuracy": round(acc, 4),
                   "ci95_pp": round(ci95(n, acc), 2),
                   "random_baseline": round(100 / len(dist), 1),
                   "unparseable": n_unparsed,
                   "predictions": preds}, f, indent=1, ensure_ascii=False)
    print(f"\n[out] {a.out}")


if __name__ == "__main__":
    main()
