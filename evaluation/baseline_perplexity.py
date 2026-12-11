"""
baseline_perplexity.py — Baseline Tigrinya perplexity for all candidate models
===================================================================================
Measures held-out native Tigrinya perplexity on all 6 candidate models WITHOUT
any fine-tuning. This is the evidence that justifies model selection.

MOTIVATION (coworker P0.3)
───────────────────────────
Tokenizer fertility eliminated Qwen3 (6.172 tok/word vs Gemma's 3.623) but had
zero discriminating power among the four Gemma variants — all scored identically.
The actual choice (Gemma 4 E4B) rested on licence and release date, which is
weak thesis evidence. Pre-training perplexity on native Tigrinya measures how much
each model already "knows" the language, providing the missing justification.
Lower PPL = more Tigrinya exposure in pre-training = less work for CPT.

IMPORTANT — TWO METRICS REPORTED (coworker correction)
───────────────────────────────────────────────────────
Raw perplexity (PPL) = exp(mean NLL per token). Because Qwen3 uses 6.172 tok/word
and Gemma uses 3.623 tok/word, Qwen spreads its loss over ~1.70× more tokens for
identical text. This mechanically lowers Qwen's per-token PPL even if its Tigrinya
understanding is worse — an unfair comparison that would not survive review.

Fix: normalise total NLL by total characters, not tokens → bits-per-character (BPC):

    bpc = total_nll_nats / (n_chars * log(2))

BPC is tokenizer-agnostic and the only valid cross-family metric. Use it in the thesis.

Within the four Gemma variants (identical tokenizer), raw PPL is also fine and
directly comparable to luel's published PPL of 2.50. Report both metrics; state why.

DATA
────
Held-out split: BBC_Tigrinya + Chilot_Laws. These files are NOT used in CPT.
The script reads from them directly and never writes to them.

Expected runtime: ~5–10 minutes per model on GPU, ~1 hour total for 6 models.

Usage
─────
    # Diagnostic — show data stats, list models, exit
    python scripts/baseline_perplexity.py --diagnostic

    # Full benchmark (all 6 models)
    python scripts/baseline_perplexity.py --run \\
        --bbc-glob   "$TIGRINYA_CORPUS/native/bbc*.jsonl" \\
        --chilot-glob "$TIGRINYA_CORPUS/native/chilot*.jsonl" \\
        --output $TIGRINYA_ROOT/eval/baseline_ppl.json

    # Single model (for quick check)
    python scripts/baseline_perplexity.py --run \\
        --bbc-glob "..." --chilot-glob "..." \\
        --models google/gemma-3-4b-it \\
        --output $TIGRINYA_ROOT/eval/baseline_ppl.json
"""

import os
import sys
import glob
import json
import math
import argparse
import logging
import time
from typing import List, Dict

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SEED = 20260808

# The 6 candidate models evaluated in the tokenizer benchmark (script 60).
# Verify exact HuggingFace IDs before running — especially Gemma 4 variants.
DEFAULT_MODELS = [
    "Qwen/Qwen3-4B-Instruct",
    "Qwen/Qwen3-14B-Instruct",
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-4-E4B-it",   # verify this ID at huggingface.co/google
    "google/gemma-4-12b-it",   # verify this ID at huggingface.co/google
]

MAX_SEQ_LEN  = 2048
MAX_TOKENS   = 500_000   # cap total tokens evaluated per model (~10 min)
STRIDE       = 512       # sliding window stride for perplexity (avoids boundary bias)


def load_texts(patterns: List[str], label: str) -> List[str]:
    texts = []
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if not files:
            log.warning(f"no files matched: {pat}")
        for fp in files:
            n = 0
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = rec.get("text") or rec.get("content") or ""
                    if txt.strip():
                        texts.append(txt.strip())
                        n += 1
            log.info(f"  [{label}] {os.path.basename(fp)}: {n:,} texts")
    return texts


def compute_perplexity(model, tokenizer, texts: List[str],
                       max_seq_len: int, max_tokens: int) -> Dict:
    """Sliding-window perplexity + bits-per-character on a list of texts.

    Reports two metrics:
      - raw_ppl: exp(mean NLL per token). Valid for within-family comparison
        (e.g. Gemma variants vs each other, comparable to luel's 2.50).
      - bpc: total_nll_nats / (n_chars * log2). Tokenizer-agnostic. Use this
        for the cross-family comparison (Qwen vs Gemma) in the thesis — raw PPL
        mechanically favours models with more tokens per word.
    """
    model.eval()
    device = next(model.parameters()).device

    total_nll_nats = 0.0   # sum of (loss * n_tokens) across all chunks
    total_tokens   = 0
    total_chars    = 0     # character count of consumed text (for BPC)
    n_chunks       = 0
    t0 = time.time()

    for text in texts:
        if total_tokens >= max_tokens:
            break
        ids = tokenizer(text, add_special_tokens=False,
                        return_tensors="pt")["input_ids"][0]
        if len(ids) < 2:
            continue
        text_chars = len(text)   # count chars for this document

        # Sliding window — only accumulate chars for the first window to avoid
        # double-counting characters on overlapping windows.
        first_window = True
        for start in range(0, len(ids) - 1, STRIDE):
            if total_tokens >= max_tokens:
                break
            end = min(start + max_seq_len, len(ids))
            chunk = ids[start:end].unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(chunk, labels=chunk)
            loss = out.loss.item()
            n_toks = (end - start - 1)   # labels shifted by 1
            total_nll_nats += loss * n_toks
            total_tokens   += n_toks
            n_chunks       += 1
            if first_window:
                total_chars += text_chars
                first_window = False

    elapsed = time.time() - t0
    avg_loss = total_nll_nats / max(1, total_tokens)
    raw_ppl  = math.exp(avg_loss)
    # BPC: nats → bits via /log(2), normalised per character
    bpc = (total_nll_nats / math.log(2)) / max(1, total_chars)
    return {
        "raw_ppl":      round(raw_ppl, 4),
        "bpc":          round(bpc, 6),     # use this for cross-family comparison
        "avg_loss":     round(avg_loss, 6),
        "total_tokens": total_tokens,
        "total_chars":  total_chars,
        "n_chunks":     n_chunks,
        "elapsed_s":    round(elapsed, 1),
    }


def benchmark_model(model_id: str, texts: List[str], args) -> Dict:
    from transformers import AutoTokenizer, AutoModelForCausalLM

    log.info(f"\n{'='*60}")
    log.info(f"MODEL: {model_id}")
    log.info(f"{'='*60}")

    try:
        log.info("  loading tokenizer...")
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        log.info("  loading model (bf16, device_map=auto)...")
        t0 = time.time()

        # Try text-only class first (mirrors run_cpt.py P1.4 logic)
        model = None
        for cls_name in ("Gemma3ForCausalLM", "Gemma4ForCausalLM", "GemmaForCausalLM"):
            try:
                import transformers as _tf
                cls = getattr(_tf, cls_name)
                if cls_name.lower().replace("forcausallm", "") in model_id.lower():
                    model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                                device_map="auto")
                    log.info(f"  loaded via {cls_name}")
                    break
            except (AttributeError, ImportError, OSError):
                pass

        if model is None:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto"
            )
            log.info("  loaded via AutoModelForCausalLM")

        load_time = time.time() - t0
        n_params = sum(p.numel() for p in model.parameters()) / 1e9
        log.info(f"  load time: {load_time:.1f}s, params: {n_params:.2f}B")

        log.info(f"  computing perplexity + BPC (max {args.max_tokens:,} tokens)...")
        result = compute_perplexity(model, tok, texts, args.max_seq_len, args.max_tokens)
        result["model"] = model_id
        result["load_time_s"] = round(load_time, 1)
        result["n_params_B"] = round(n_params, 3)

        log.info(f"  raw_ppl = {result['raw_ppl']:.4f}  (token-normalised; within-family only)")
        log.info(f"  bpc     = {result['bpc']:.6f}  (char-normalised; use for cross-family)")
        log.info(f"  loss    = {result['avg_loss']:.6f}")
        log.info(f"  tokens  : {result['total_tokens']:,}  chars: {result['total_chars']:,}")
        log.info(f"  elapsed : {result['elapsed_s']:.1f}s")

        del model
        torch.cuda.empty_cache()
        return result

    except Exception as e:
        log.error(f"  FAILED: {e}")
        return {"model": model_id, "error": str(e)}


def main():
    p = argparse.ArgumentParser(
        description="Baseline Tigrinya perplexity for all candidate models"
    )
    p.add_argument("--bbc-glob", nargs="+", default=[],
                   help="glob pattern(s) for BBC_Tigrinya JSONL files (held-out, NOT in CPT)")
    p.add_argument("--chilot-glob", nargs="+", default=[],
                   help="glob pattern(s) for Chilot_Laws JSONL files (held-out, NOT in CPT)")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help="HuggingFace model IDs to benchmark (default: all 6 candidates)")
    p.add_argument("--output", default=None,
                   help="path for JSON results file")
    p.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                   help="max tokens evaluated per model (controls runtime)")
    p.add_argument("--diagnostic", action="store_true",
                   help="show data stats and model list; do not run inference")
    p.add_argument("--run", action="store_true",
                   help="run the benchmark")
    args = p.parse_args()

    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic or --run")

    # ── Load held-out texts ───────────────────────────────────────────────────
    log.info("[data] loading BBC_Tigrinya (held-out)...")
    bbc_texts = load_texts(args.bbc_glob, "bbc") if args.bbc_glob else []
    log.info("[data] loading Chilot_Laws (held-out)...")
    chilot_texts = load_texts(args.chilot_glob, "chilot") if args.chilot_glob else []

    all_texts = bbc_texts + chilot_texts
    if not all_texts:
        if args.diagnostic:
            log.warning("[data] no texts loaded — pass --bbc-glob and/or --chilot-glob")
        else:
            sys.exit("[error] no texts loaded — check --bbc-glob / --chilot-glob")

    # Rough token estimate (Ethiopic ≈ 4 chars/token)
    est_tokens = sum(len(t) for t in all_texts[:1000]) / max(1, min(1000, len(all_texts))) * len(all_texts) / 4
    log.info(f"[data] {len(all_texts):,} texts, est. {est_tokens:,.0f} tokens")

    if args.diagnostic:
        log.info("\n=== DIAGNOSTIC ===")
        log.info(f"  bbc texts      : {len(bbc_texts):,}")
        log.info(f"  chilot texts   : {len(chilot_texts):,}")
        log.info(f"  total texts    : {len(all_texts):,}")
        log.info(f"  est tokens     : ~{est_tokens:,.0f}")
        log.info(f"  max_tokens/run : {args.max_tokens:,}")
        log.info(f"  max_seq_len    : {args.max_seq_len}")
        log.info(f"\n  Models to benchmark:")
        for m in args.models:
            log.info(f"    {m}")
        log.info("\n[diagnostic] done — pass --run to benchmark")
        return

    # ── Benchmark ─────────────────────────────────────────────────────────────
    results = []
    for model_id in args.models:
        r = benchmark_model(model_id, all_texts, args)
        results.append(r)
        # Save after each model so a crash doesn't lose prior results
        if args.output:
            os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            log.info(f"  -> saved to {args.output}")

    # ── Summary table ─────────────────────────────────────────────────────────
    log.info("\n" + "=" * 80)
    log.info("BASELINE RESULTS — sorted by BPC (tokenizer-agnostic; use for thesis)")
    log.info("=" * 80)
    log.info(f"  {'Model':<38} {'BPC':>8}  {'raw_PPL':>8}  {'Tokens':>8}  {'Time':>6}")
    log.info(f"  {'-'*38} {'-'*8}  {'-'*8}  {'-'*8}  {'-'*6}")
    ok = [r for r in results if "bpc" in r]
    ok.sort(key=lambda r: r["bpc"])   # rank by BPC, not raw PPL
    for r in ok:
        name = r["model"].split("/")[-1][:38]
        log.info(f"  {name:<38} {r['bpc']:>8.6f}  {r['raw_ppl']:>8.4f}  "
                 f"{r['total_tokens']:>8,}  {r['elapsed_s']:>5.0f}s")
    log.info("")
    log.info("  NOTE: raw_ppl is comparable within a tokenizer family (e.g. Gemma vs")
    log.info("  Gemma, or vs luel's published PPL of 2.50). BPC is the only valid")
    log.info("  cross-family metric. Qwen3 spreads loss over ~1.70x more tokens —")
    log.info("  raw PPL undercounts its error and would rank it artificially well.")
    errs = [r for r in results if "error" in r]
    if errs:
        log.info("\nFailed models:")
        for r in errs:
            log.info(f"  {r['model']}: {r['error']}")
    log.info("\nOriginal files: UNTOUCHED")
    log.info(f"Results file  : {args.output or '(not saved)'}")


if __name__ == "__main__":
    main()
