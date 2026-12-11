"""
eval_cpt_stage1.py — did continued pretraining actually help?
================================================================
Compares the BASE model against the CPT checkpoint on identical text and
writes side-by-side continuations for native-speaker review.

WHAT THIS IS AND IS NOT TESTING
───────────────────────────────
CPT produces a BASE language model, not an assistant. It does not follow
instructions and it will not answer questions — asking it "what is the
capital of Eritrea?" tests nothing and will look like failure. The correct
probe is TEXT CONTINUATION: give it the opening of a real Tigrinya passage
and see whether what follows is fluent Tigrinya.

Two measurements, in order of evidential weight:

  1. HELD-OUT PERPLEXITY, base vs CPT, on the SAME text.
     This is the quantitative result for the thesis. The Stage 1 training
     log alone does not establish it: `eval_loss 1.607` is meaningless
     without the base model's number on the same data. Section 88.1 makes
     this the decision gate for whether CPT continues at all.

  2. GENERATION QUALITY, judged by a native speaker.
     Perplexity can improve while output remains unnatural. The project
     owner is a native Tigrinya speaker; ten minutes reading the pairs in
     the output file is worth more than any automatic metric here.

Also reports Amharic-drift rate on generated text, using the same
AMHARIC_ONLY list the data pipeline uses, so drift introduced by training
is visible rather than assumed absent.

HARDWARE
────────
bf16 weights are ~15 GB, so this fits a 24 GB card. Run it on the RTX 4090
while the pro6000 is busy with Stage 2, or before launching Stage 2.
Use --device cpu if no GPU is free (slow but works).

Usage
─────
    python scripts/eval_cpt_stage1.py \\
        --base google/gemma-4-E4B-it \\
        --cpt  /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage1_final \\
        --eval-file /workspace/sft_data/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl \\
        --out /workspace/atsbaha_tigrinya/eval/stage1_eval
"""

import os
import sys
import json
import math
import argparse
import importlib.util

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
N_PPL_CHUNKS = 40        # 40 x 1024 tokens is a stable PPL estimate
N_GEN = 12               # continuations for human review
GEN_TOKENS = 120
SEQ = 1024


def load_gen_module(path):
    spec = importlib.util.spec_from_file_location("gen55", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_texts(path, want_chars):
    out, total = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                t = (json.loads(line).get("text") or "").strip()
            except json.JSONDecodeError:
                continue
            if len(t) < 300:
                continue
            out.append(t)
            total += len(t)
            if total > want_chars:
                break
    return out


def load_model(path, device):
    import transformers as _tf
    for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText",
                     "AutoModelForCausalLM"):
        cls = getattr(_tf, cls_name, None)
        if cls is None:
            continue
        try:
            kw = dict(device_map=device if device != "cpu" else None)
            try:
                m = cls.from_pretrained(path, torch_dtype=torch.bfloat16, **kw)
            except TypeError:
                m = cls.from_pretrained(path, dtype=torch.bfloat16, **kw)
            if device == "cpu":
                m = m.to("cpu")
            print(f"  loaded {m.__class__.__name__} via {cls_name}")
            return m.eval()
        except Exception as e:
            print(f"  {cls_name}: {type(e).__name__}: {str(e)[:100]}")
    sys.exit(f"could not load {path}")


@torch.no_grad()
def perplexity(model, tok, texts, device, n_chunks=N_PPL_CHUNKS):
    """Total NLL over fixed windows -> perplexity and bits per character."""
    ids = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False)["input_ids"])
        ids.append(tok.eos_token_id)
        if len(ids) > n_chunks * SEQ:
            break
    n = min(n_chunks, len(ids) // SEQ)
    if n == 0:
        sys.exit("not enough eval text")
    nll, n_tok = 0.0, 0
    for i in range(n):
        w = torch.tensor(ids[i * SEQ:(i + 1) * SEQ],
                         dtype=torch.long, device=model.device).unsqueeze(0)
        loss = model(w, labels=w).loss.item()
        nll += loss * (SEQ - 1)
        n_tok += SEQ - 1
    mean_nll = nll / n_tok
    chars = sum(len(t) for t in texts[:n])
    return {
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "tokens_scored": n_tok,
        "windows": n,
    }


@torch.no_grad()
def continuations(model, tok, texts, device, n=N_GEN):
    out = []
    for t in texts[:n]:
        prompt = t[:200]
        ids = tok(prompt, return_tensors="pt",
                  add_special_tokens=False).input_ids.to(model.device)
        g = model.generate(ids, max_new_tokens=GEN_TOKENS, do_sample=True,
                           temperature=0.8, top_p=0.95,
                           pad_token_id=tok.eos_token_id)
        out.append({"prompt": prompt,
                    "continuation": tok.decode(g[0][ids.shape[-1]:],
                                               skip_special_tokens=True)})
    return out


def drift_rate(samples, m55):
    """Share of generations containing an Amharic-only token."""
    hits = sum(1 for s in samples
               if any(w in m55.AMHARIC_ONLY for w in s["continuation"].split()))
    return hits / max(1, len(samples))


def main():
    p = argparse.ArgumentParser(description="Evaluate CPT Stage 1 against base")
    p.add_argument("--base", default="google/gemma-4-E4B-it")
    p.add_argument("--cpt", required=True)
    p.add_argument("--eval-file", required=True,
                   help="held-out native Tigrinya JSONL (do NOT use a training file "
                        "if you can avoid it — prefer a source excluded from CPT)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--device", default="auto")
    p.add_argument("--gen-script", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "sft", "generate_sft.py"))
    p.add_argument("--skip-generation", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    m55 = load_gen_module(args.gen_script)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.cpt)

    texts = read_texts(args.eval_file, N_PPL_CHUNKS * SEQ * 5)
    print(f"[data] {len(texts)} passages from {os.path.basename(args.eval_file)}")

    results = {}
    for label, path in (("base", args.base), ("cpt_stage1", args.cpt)):
        print(f"\n=== {label}: {path}")
        model = load_model(path, args.device)
        r = perplexity(model, tok, texts, args.device)
        print(f"  NLL {r['mean_nll']:.4f}   PPL {r['perplexity']:.2f}   "
              f"({r['tokens_scored']:,} tokens)")
        if not args.skip_generation:
            gens = continuations(model, tok, texts, args.device)
            r["amharic_drift_rate"] = drift_rate(gens, m55)
            with open(os.path.join(args.out, f"generations_{label}.json"),
                      "w", encoding="utf-8") as f:
                json.dump(gens, f, ensure_ascii=False, indent=2)
            print(f"  Amharic drift in generations: {r['amharic_drift_rate']:.1%}")
        results[label] = r
        del model
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    b, c = results["base"], results["cpt_stage1"]
    delta = (b["perplexity"] - c["perplexity"]) / b["perplexity"]
    results["summary"] = {
        "ppl_base": b["perplexity"], "ppl_cpt": c["perplexity"],
        "ppl_reduction_frac": delta,
        "verdict": ("CPT helped" if delta > 0.05 else
                    "no meaningful change" if delta > -0.05 else
                    "CPT HURT — investigate"),
    }
    with open(os.path.join(args.out, "ppl_comparison.json"),
              "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 62)
    print(f"  base       PPL {b['perplexity']:9.2f}")
    # BUGFIX: printed "+99.3%" for a 99.3% REDUCTION. `delta` is
    # (base-cpt)/base, positive when perplexity IMPROVES, so the "+" sign read
    # as an increase. Label it explicitly instead of relying on a sign.
    print(f"  CPT stage1 PPL {c['perplexity']:9.2f}   "
          f"({delta:.1%} reduction)")
    print(f"  -> {results['summary']['verdict']}")
    print("=" * 62)
    if not args.skip_generation:
        print(f"\nNEXT: read generations_base.json vs generations_cpt_stage1.json")
        print("side by side. Perplexity can improve while output stays unnatural —")
        print("a native speaker reading 12 pairs settles that in ten minutes.")


if __name__ == "__main__":
    main()
