"""
make_thesis_figures.py — every figure the thesis actually needs
==================================================================
Generates publication figures as vector PDF (for LaTeX) plus PNG previews.

WHY THIS FIGURE SET AND NOT THE GENERIC ONE
────────────────────────────────────────────
A standard "deep learning thesis figures" checklist asks for confusion
matrices, ROC curves, Grad-CAM heatmaps, t-SNE of the latent space, an
augmentation pipeline, and a layer-by-layer architecture diagram. Most of
those are wrong for this project, and including them would pad the thesis
with figures that carry no finding:

  - Confusion matrix / ROC     : need discrete class labels. This is
                                 generative language modelling. (The ONE
                                 exception is the Amharic detector, which is
                                 a real classifier — figure 14.)
  - Grad-CAM                   : vision-specific. No images anywhere.
  - t-SNE of embeddings        : nothing to cluster that answers a research
                                 question here.
  - Augmentation pipeline      : no augmentation is performed.
  - Layer/architecture diagram : the architecture is Gemma 4, unmodified. A
                                 diagram of someone else's model is padding.
                                 What IS worth showing is which parts were
                                 frozen vs trained (figure 10).

The figures below are chosen from what this project actually measured and
what its contributions actually are: a data-quality pipeline, a tokenizer
fertility finding, and a CPU deployment constraint.

FONT WARNING
────────────
No Ge'ez-capable font is installed in the plotting environment, so Ethiopic
text in a label renders as empty boxes. Every label here is deliberately
English. If you want Tigrinya in a figure, install Noto Sans Ethiopic or
Abyssinica SIL and set FONT_ETHIOPIC below.

Usage
─────
    python scripts/make_thesis_figures.py --list
    python scripts/make_thesis_figures.py --all
    python scripts/make_thesis_figures.py --only fertility sft_stop_signals
"""

import os
import re
import json
import glob
import argparse
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORPUS = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY", "tigrinya")
SFT = os.path.join(ROOT, "data", "sft_output")
OUT = os.path.join(ROOT, "thesis_figures")

FONT_ETHIOPIC = None          # e.g. "Noto Sans Ethiopic" once installed
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": ":",
    "figure.autolayout": True,
})
C_NATIVE, C_TRANS, C_SYNTH = "#2b6cb0", "#dd6b20", "#718096"
C_GOOD, C_BAD, C_ACCENT = "#2f855a", "#c53030", "#6b46c1"

_made, _skipped = [], []


def save(fig, name, caption):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    _made.append((name, caption))
    print(f"  [ok]   {name}")


def skip(name, why):
    _skipped.append((name, why))
    print(f"  [skip] {name}: {why}")


# ══════════════════════════════════════════════════════════════════════════
#  A. CORPUS AND DATA PROVENANCE  — the thesis's central contribution
# ══════════════════════════════════════════════════════════════════════════

def fig_corpus_composition():
    """Native vs machine-translated vs synthetic. The headline honesty figure."""
    cats = ["Natively written", "Machine-translated", "Synthetic"]
    mb = [563, 1687, 55]
    tot = sum(mb)
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    left = 0
    for c, v, col in zip(cats, mb, (C_NATIVE, C_TRANS, C_SYNTH)):
        ax.barh(0, v, left=left, color=col, edgecolor="white")
        ax.text(left + v / 2, 0, f"{c}\n{v:,} MB ({100*v/tot:.1f}%)",
                ha="center", va="center", color="white", fontsize=8.5, weight="bold")
        left += v
    ax.set_xlim(0, tot); ax.set_yticks([]); ax.set_xlabel("Corpus size (MB)")
    ax.set_title("Tigrinya corpus composition by provenance "
                 f"(total {tot:,} MB)", loc="left", weight="bold")
    ax.grid(False)
    save(fig, "01_corpus_composition",
         "Corpus is 73% machine-translated. Reporting the total alone would mislead.")


def fig_native_by_source():
    """Per-source native sizes. Shows how completely hplt dominates."""
    src = [("hplt", 327), ("BBC_Tigrinya", 54), ("Haddas_Ertra_OCR", 40),
           ("news_tigrinya", 26), ("telegram_s2", 18), ("GoodTigrignaBooks_s2", 14),
           ("various_left_s2", 12), ("Chilot_Laws", 10), ("masakhanews", 8),
           ("tigrigna_qa", 8), ("glocr", 6), ("Orthodox_s2", 4),
           ("Orthodox_left_s2", 4), ("ERIPM", 3), ("Bible/other", 3),
           ("wurayna_s2", 2), ("various_s2", 2), ("TGHAT", 2),
           ("InternetArchive_s2", 2), ("wikipedia_native", 1), ("docx_s2", 1)]
    names = [s[0] for s in src][::-1]
    vals = [s[1] for s in src][::-1]
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.barh(names, vals, color=[C_ACCENT if v > 100 else C_NATIVE for v in vals])
    ax.set_xscale("log"); ax.set_xlabel("Size (MB, log scale)")
    ax.set_title("Native Tigrinya sources (21)", loc="left", weight="bold")
    for i, v in enumerate(vals):
        ax.text(v * 1.1, i, f"{v}", va="center", fontsize=7.5)
    save(fig, "02_native_sources",
         "hplt is 58% of native text; the remaining 20 sources share 42%.")


def fig_estimate_revisions():
    """The corpus was measured three times. Each estimate was low."""
    labels = ["Estimate 1\n11 sources\n3.99 chars/token\n(assumed)",
              "Estimate 2\n21 sources\n1.40 chars/token\nfirst-500 sampling",
              "Measured\n21 sources\nfull corpus scan\nfrom training log"]
    vals = [13.3, 59.8, 144.6]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(labels, vals, color=[C_BAD, C_TRANS, C_GOOD])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f}M",
                ha="center", weight="bold")
    ax.set_ylabel("Native corpus (million tokens)")
    ax.set_ylim(0, 170)
    ax.set_title("Corpus size was estimated three times before being measured",
                 loc="left", weight="bold")
    ax.text(0.5, 0.92, "each estimate was LOW; all three causes were "
            "assumptions that were never measured",
            transform=ax.transAxes, ha="center", fontsize=8, style="italic")
    save(fig, "03_estimate_revisions",
         "Measurement-discipline figure. Belongs in a limitations/method-pitfalls "
         "subsection, not the main methodology narrative.")


def fig_cleaning_yield():
    """Rejection reasons from a real cleaning run (TigrayGenocide)."""
    p = os.path.join(CORPUS, "TigrayGenocide_synthetic",
                     "tigray_genocide_CLEANED_rejected.jsonl")
    if not os.path.exists(p):
        return skip("04_cleaning_yield", "run clean_tigray_genocide.py first")
    c = Counter()
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                c[json.loads(line).get("reason", "?")] += 1
            except json.JSONDecodeError:
                pass
    if not c:
        return skip("04_cleaning_yield", "rejects file is empty")
    items = c.most_common()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color=C_BAD)
    ax.set_xlabel("Records rejected")
    ax.set_title("Cleaning rejections by reason — TigrayGenocide_synthetic",
                 loc="left", weight="bold")
    for i, (_, v) in enumerate(items[::-1]):
        ax.text(v + max(c.values()) * 0.01, i, f"{v:,}", va="center", fontsize=7.5)
    save(fig, "04_cleaning_yield",
         "9,492 of 10,871 kept (87.3%). Per-reason counts make the filter auditable.")


# ══════════════════════════════════════════════════════════════════════════
#  B. TOKENIZER — the model-selection evidence
# ══════════════════════════════════════════════════════════════════════════

MODELS = [("Qwen3 4B", 6.172), ("Qwen3 14B", 6.10),
          ("Gemma 3 4B", 3.623), ("Gemma 3 12B", 3.623),
          ("Gemma 4 E4B", 3.505), ("Gemma 4 12B", 3.505)]
CHARS_PER_WORD = 3.505 * 1.3604      # 4.77, measured


def fig_fertility():
    """Tokens per Tigrinya word, and the chars/token that explains it."""
    names = [m[0] for m in MODELS]
    fert = [m[1] for m in MODELS]
    cpt = [CHARS_PER_WORD / f for f in fert]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.2))
    cols = [C_BAD if "Qwen" in n else C_GOOD for n in names]
    a1.bar(names, fert, color=cols)
    a1.set_ylabel("Tokens per Tigrinya word"); a1.tick_params(axis="x", rotation=35)
    a1.set_title("(a) Tokenizer fertility", loc="left", weight="bold")
    for i, v in enumerate(fert):
        a1.text(i, v + 0.1, f"{v:.3f}", ha="center", fontsize=7.5)
    a2.bar(names, cpt, color=cols)
    # annotations sit ON TOP of the bars, so give them an opaque backing box —
    # without it the text is unreadable wherever a bar crosses the line
    _box = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=1.5)
    a2.axhline(1.0, color="black", lw=1, ls="--")
    a2.text(0.99, 1.02, "1 char/token", transform=a2.get_yaxis_transform(),
            fontsize=7.5, ha="right", bbox=_box, zorder=5)
    a2.axhline(0.333, color=C_BAD, lw=1, ls=":")
    a2.text(0.99, 0.35, "pure UTF-8 byte fallback", transform=a2.get_yaxis_transform(),
            fontsize=7.5, color=C_BAD, ha="right", bbox=_box, zorder=5)
    a2.set_ylabel("Characters per token"); a2.tick_params(axis="x", rotation=35)
    a2.set_title("(b) Below 1.0 = splitting Ge'ez syllables", loc="left", weight="bold")
    for i, v in enumerate(cpt):
        a2.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=7.5)
    save(fig, "05_tokenizer_fertility",
         "Qwen sits at 0.773 chars/token — below one character per token, i.e. it "
         "splits individual Ethiopic syllables. This is what eliminated it.")


def fig_answer_cost():
    """Token cost and effective context — what fertility means operationally."""
    sel = [("Qwen3 4B", 6.172), ("Gemma 3 4B", 3.623), ("Gemma 4 E4B", 3.505)]
    names = [s[0] for s in sel]
    toks = [s[1] * 150 for s in sel]
    ctx = [4096 / s[1] for s in sel]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    cols = [C_BAD if "Qwen" in n else C_GOOD for n in names]
    a1.bar(names, toks, color=cols); a1.set_ylabel("Tokens generated")
    a1.set_title("(a) Cost of a 150-word answer", loc="left", weight="bold")
    for i, v in enumerate(toks):
        a1.text(i, v + 10, f"{v:.0f}", ha="center", weight="bold", fontsize=8)
    a2.bar(names, ctx, color=cols); a2.set_ylabel("Tigrinya words")
    a2.set_title("(b) Effective context at 4,096 tokens", loc="left", weight="bold")
    for i, v in enumerate(ctx):
        a2.text(i, v + 15, f"{v:.0f}", ha="center", weight="bold", fontsize=8)
    save(fig, "06_answer_cost_and_context",
         "Qwen needs 926 tokens vs Gemma 4's 526 for identical output (+76%), "
         "and sees 43% less Tigrinya in the same window.")


# ══════════════════════════════════════════════════════════════════════════
#  C. SFT COMPOSITION — the short-answer finding
# ══════════════════════════════════════════════════════════════════════════

SFT_TASKS = {  # records, assistant-turn median tokens
    "extractive_qa": (26529, 9), "mcq": (7913, 7), "conversational": (969, 119),
    "summarization": (394, 436), "reorder": (575, 374), "cot": (346, 229),
}


def fig_sft_two_views():
    """Records and assistant tokens tell opposite stories."""
    names = list(SFT_TASKS)
    recs = [SFT_TASKS[k][0] for k in names]
    toks = [SFT_TASKS[k][0] * SFT_TASKS[k][1] for k in names]
    rp = [100 * r / sum(recs) for r in recs]
    tp = [100 * t / sum(toks) for t in toks]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.bar([i - 0.2 for i in x], rp, 0.4, label="share of records", color=C_NATIVE)
    ax.bar([i + 0.2 for i in x], tp, 0.4, label="share of assistant tokens",
           color=C_TRANS)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Percent"); ax.legend(frameon=False)
    ax.set_title("SFT composition: two views that disagree", loc="left", weight="bold")
    save(fig, "07_sft_two_views",
         "Short-form is 59.5% of records but only 33.6% of tokens. Token share "
         "governs what the model learns to say; record share governs when it stops.")


def fig_stop_signals():
    """Each record contributes exactly one end-of-turn. This sets answer length."""
    short = SFT_TASKS["extractive_qa"][0] + SFT_TASKS["mcq"][0]
    long_ = sum(SFT_TASKS[k][0] for k in
                ("conversational", "summarization", "reorder", "cot"))
    fig, ax = plt.subplots(figsize=(6.2, 1.9))
    tot = short + long_
    ax.barh(0, short, color=C_BAD, edgecolor="white")
    ax.barh(0, long_, left=short, color=C_GOOD, edgecolor="white")
    ax.text(short / 2, 0, f"stop after ≤9 tokens\n{short:,}  ({100*short/tot:.1f}%)",
            ha="center", va="center", color="white", weight="bold", fontsize=8.5)
    ax.text(short + long_ / 2, 0, f"stop after ≥119\n{long_:,}  ({100*long_/tot:.1f}%)",
            ha="center", va="center", color="white", weight="bold", fontsize=8)
    ax.set_xlim(0, tot); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("End-of-turn demonstrations")
    ax.set_title("Where the model learns to stop", loc="left", weight="bold")
    save(fig, "08_stop_signals",
         "93.8% of stop signals say 'stop almost immediately', against a "
         "deployment target of 100-200 word answers.")


# ══════════════════════════════════════════════════════════════════════════
#  D. TRAINING — reads trainer_state.json, no instrumentation needed
# ══════════════════════════════════════════════════════════════════════════

def _load_states(ckpt_root):
    """Newest trainer_state.json per stage directory."""
    out = {}
    for stage in ("stage1_ckpts", "stage2_ckpts"):
        cands = glob.glob(os.path.join(ckpt_root, stage, "checkpoint-*",
                                       "trainer_state.json"))
        if not cands:
            continue
        newest = max(cands, key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
        with open(newest, encoding="utf-8") as f:
            out[stage] = json.load(f)
    return out


def fig_training_curves(ckpt_root):
    """Train and eval loss per stage. HF Trainer already logs this."""
    st = _load_states(ckpt_root)
    if not st:
        return skip("09_training_curves",
                    f"no trainer_state.json under {ckpt_root} — run CPT first")
    fig, axes = plt.subplots(1, len(st), figsize=(4.2 * len(st), 3.2), squeeze=False)
    for ax, (stage, s) in zip(axes[0], st.items()):
        log = s.get("log_history", [])
        tr = [(e["step"], e["loss"]) for e in log if "loss" in e]
        ev = [(e["step"], e["eval_loss"]) for e in log if "eval_loss" in e]
        if tr:
            ax.plot(*zip(*tr), color=C_NATIVE, lw=1.2, label="train")
        if ev:
            ax.plot(*zip(*ev), color=C_BAD, lw=1.4, marker="o", ms=3, label="eval")
        ax.axhline(12.47, color="gray", ls=":", lw=1)
        ax.text(0.02, 12.6, "ln(262144) = random init", fontsize=7, color="gray")
        ax.set_xlabel("step"); ax.set_ylabel("loss")
        ax.set_title(stage.replace("_ckpts", ""), loc="left", weight="bold")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "09_training_curves",
         "The random-init reference line is deliberate: a silent zero-weight load "
         "once produced eval_loss 12.39 and looked like ordinary training.")


def fig_split_perplexity(ppl_json):
    """Native vs translated held-out perplexity — the translationese signal."""
    if not os.path.exists(ppl_json):
        return skip("10_split_perplexity",
                    f"{os.path.basename(ppl_json)} not found — have script 61 dump "
                    "quick_ppl results to JSON rather than only logging them")
    with open(ppl_json, encoding="utf-8") as f:
        d = json.load(f)
    pts = ["base", "after_stage1", "after_stage2"]
    nat = [d.get(p, {}).get("native") for p in pts]
    tra = [d.get(p, {}).get("translated") for p in pts]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(pts, nat, marker="o", color=C_NATIVE, lw=1.6, label="native held-out")
    ax.plot(pts, tra, marker="s", color=C_TRANS, lw=1.6, label="translated held-out")
    ax.set_ylabel("Perplexity"); ax.legend(frameon=False)
    ax.set_title("Split perplexity across CPT stages", loc="left", weight="bold")
    save(fig, "10_split_perplexity",
         "Native falling while translated rises is the desired outcome. The reverse "
         "is the translationese warning.")


def fig_trainable_split():
    """What was trained vs frozen — the architecture figure that carries a finding."""
    parts = [("Main matrix weights", 3.94, C_GOOD),
             ("Per-layer embeddings (PLE)", 2.82, C_GOOD),
             ("Conventional embeddings", 0.67, C_GOOD),
             ("Vision tower (frozen)", 0.15, C_SYNTH),
             ("Audio tower (frozen)", 0.30, C_SYNTH)]
    fig, ax = plt.subplots(figsize=(6.4, 2.0))
    left = 0
    for name, v, col in parts:
        ax.barh(0, v, left=left, color=col, edgecolor="white")
        if v > 0.5:
            ax.text(left + v / 2, 0, f"{name}\n{v:.2f}B", ha="center", va="center",
                    color="white", fontsize=8, weight="bold")
        left += v
    ax.set_xlim(0, left); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("Parameters (billions)")
    ax.set_title("Gemma 4 E4B: 7.46B trainable of 7.94B total", loc="left",
                 weight="bold")
    save(fig, "11_trainable_vs_frozen",
         "PLE is 37% of the model and IS trained — freezing it would defeat "
         "language adaptation. Vision and audio towers are frozen.")


# ══════════════════════════════════════════════════════════════════════════
#  E. EVALUATION — needs measurements not yet taken
# ══════════════════════════════════════════════════════════════════════════

def fig_cpu_latency(path):
    if not os.path.exists(path):
        return skip("12_cpu_latency",
                    "run the CPU benchmark (llama-bench, 16 GB machine) and write "
                    "JSON: {model: {tok_s: float, ram_gb: float}}")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    fert = dict((m[0], m[1]) for m in MODELS)
    names = list(d)
    secs = [150 * fert.get(n, 3.505) / d[n]["tok_s"] for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.bar(names, secs, color=[C_BAD if s > 60 else C_GOOD for s in secs])
    ax.axhline(60, color=C_BAD, ls="--", lw=1)
    ax.text(0.02, 62, "1 minute", fontsize=7.5, color=C_BAD)
    ax.set_ylabel("Seconds per 150-word answer")
    ax.set_title("CPU latency on 16 GB target hardware", loc="left", weight="bold")
    save(fig, "12_cpu_latency", "The deployment claim rests entirely on this figure.")


def fig_amharic_leakage(path):
    if not os.path.exists(path):
        return skip("13_amharic_leakage",
                    "head-to-head vs luel/gemma-3-4b-tigrinya-qa not yet run; write "
                    "JSON: {model: {leak_rate: float, n: int}}")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    names = list(d)
    rates = [100 * d[n]["leak_rate"] for n in names]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.bar(names, rates, color=[C_GOOD if "ours" in n.lower() else C_TRANS
                                for n in names])
    ax.set_ylabel("Responses containing Amharic or English (%)")
    ax.set_title("Language-purity comparison against prior work", loc="left",
                 weight="bold")
    save(fig, "13_amharic_leakage",
         "Targets a weakness the prior author documents in his own model card.")


def fig_detector_roc(path):
    if not os.path.exists(path):
        return skip("14_detector_roc",
                    "export ROC points from train_amharic_detector.py as JSON: "
                    "{fpr: [...], tpr: [...], auc: float}")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot(d["fpr"], d["tpr"], color=C_ACCENT, lw=1.8,
            label=f"AUC = {d['auc']:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Amharic drift detector", loc="left", weight="bold")
    save(fig, "14_detector_roc",
         "Document-level performance. State clearly that the deployed task is "
         "sub-sentence injection, which this curve does not measure.")


# ══════════════════════════════════════════════════════════════════════════

FIGS = {
    "corpus":            fig_corpus_composition,
    "native_sources":    fig_native_by_source,
    "estimates":         fig_estimate_revisions,
    "cleaning":          fig_cleaning_yield,
    "fertility":         fig_fertility,
    "answer_cost":       fig_answer_cost,
    "sft_views":         fig_sft_two_views,
    "sft_stop_signals":  fig_stop_signals,
    "trainable":         fig_trainable_split,
}


def main():
    p = argparse.ArgumentParser(description="Generate thesis figures")
    p.add_argument("--all", action="store_true")
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--list", action="store_true")
    p.add_argument("--ckpt-root",
                   default=os.path.join(_ROOT, 'checkpoints/cpt_combined'))
    p.add_argument("--ppl-json", default=os.path.join(OUT, "split_ppl.json"))
    p.add_argument("--latency-json", default=os.path.join(OUT, "cpu_latency.json"))
    p.add_argument("--leakage-json", default=os.path.join(OUT, "amharic_leakage.json"))
    p.add_argument("--roc-json", default=os.path.join(OUT, "detector_roc.json"))
    args = p.parse_args()

    if args.list:
        for k in list(FIGS) + ["training_curves", "split_perplexity",
                               "cpu_latency", "amharic_leakage", "detector_roc"]:
            print(" ", k)
        return
    if not (args.all or args.only):
        p.error("pass --all, --only <names>, or --list")

    print(f"[out] {OUT}")
    names = args.only or list(FIGS)
    for n in names:
        if n in FIGS:
            FIGS[n]()
    if args.all or (args.only and "training_curves" in args.only):
        fig_training_curves(args.ckpt_root)
    if args.all or (args.only and "split_perplexity" in args.only):
        fig_split_perplexity(args.ppl_json)
    if args.all or (args.only and "cpu_latency" in args.only):
        fig_cpu_latency(args.latency_json)
    if args.all or (args.only and "amharic_leakage" in args.only):
        fig_amharic_leakage(args.leakage_json)
    if args.all or (args.only and "detector_roc" in args.only):
        fig_detector_roc(args.roc_json)

    print(f"\n{len(_made)} figures written, {len(_skipped)} skipped")
    if _skipped:
        print("\nPENDING (need measurements not yet taken):")
        for n, w in _skipped:
            print(f"  {n}: {w}")
    cap = os.path.join(OUT, "CAPTIONS.md")
    os.makedirs(OUT, exist_ok=True)
    with open(cap, "w", encoding="utf-8") as f:
        f.write("# Figure captions\n\n")
        for n, c in _made:
            f.write(f"**{n}** — {c}\n\n")
    print(f"\ncaptions -> {cap}")


if __name__ == "__main__":
    main()
