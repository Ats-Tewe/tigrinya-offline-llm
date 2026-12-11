"""
train_amharic_detector.py — character n-gram Amharic/Tigrinya drift detector
================================================================================
Trains a logistic regression classifier on character 3–5-grams to give a
continuous Amharic-drift probability (0 = Tigrinya, 1 = Amharic) for any text.

WHY (coworker P2.1)
───────────────────
The 45-token AMHARIC_ONLY word list in script 55 catches only exact whitespace
tokens. It misses: inflected Amharic forms, Amharic syntax with Tigrinya lexis,
and register drift. Track record: 4 confirmed false positives removed, plus gaps
surfaced only in native review.

Character n-grams capture script-level and morphological patterns without
hand-specifying any Ethiopic tokens — bypassing the project's known failure mode
of hand-typing Ethiopic characters. The classifier produces a continuous drift
score; the word list stays as an interpretable secondary check for token-level
audit.

Reporting classifier accuracy is itself a small publishable contribution: it
quantifies how distinguishable the two scripts are at the character level, which
is directly relevant to the "Amharic contamination" failure mode described in the
limitations chapter.

DATA
────
Positive class (Tigrinya): native corpus files — BBC_Tigrinya, Chilot_Laws, etc.
Negative class (Amharic) : BBC_Amharic_synthetic or any Amharic JSONL corpus.
Classes are balanced by downsampling the larger one.

NEGATIVE CLASS — IMPORTANT CAVEAT
──────────────────────────────────
The default negative class is BBC_Amharic_synthetic (machine-generated). Two risks:

1. The classifier may learn "synthetic text patterns" rather than "Amharic patterns",
   and fail on real Amharic that doesn't share those patterns.
2. The actual failure mode is a few Amharic words inside a Tigrinya sentence — a very
   different distribution from whole Amharic documents. A document-level classifier
   can be 99% accurate and still miss every real injection case.

Mitigations (do before trusting the classifier for thesis claims):
- Add real Amharic: Amharic Wikipedia dump, real BBC Amharic, or the masakhanews
  Amharic split — all are freely available. Replace or supplement BBC_Amharic_synthetic.
- Build a hard evaluation set: Tigrinya sentences with 1–3 Amharic words injected,
  plus any confirmed drift examples from native speaker review. If classifier fails on
  these, the word-list (AMHARIC_ONLY) remains the primary instrument.
- Tune the threshold for precision, not accuracy — false negatives (missed Amharic)
  are cheaper than false positives (good Tigrinya rejected). Report the operating
  threshold, precision, recall, and AUC in the thesis. Do not default to 0.5.

INTEGRATION WITH OTHER SCRIPTS
───────────────────────────────
Import the scorer in scripts 55 / 56 once the model file exists:

    from scripts.63_train_amharic_detector import load_model, score_text
    _detector = load_model(os.path.join(_ROOT, "models/amharic_detector.pkl"))

    prob, is_drift = score_text(text, _detector)
    if is_drift:
        ...  # treat like an AMHARIC_ONLY hit

Usage
─────
    # Train
    python scripts/train_amharic_detector.py train \\
        --tigrinya-glob "$TIGRINYA_CORPUS/native/*.jsonl" \\
        --amharic-glob  "$TIGRINYA_CORPUS/amharic/BBC_Amharic_synthetic.jsonl" \\
        --model-out /workspace/atsbaha_tigrinya/models/amharic_detector.pkl

    # Score an SFT output file — see drift rates across groups
    python scripts/train_amharic_detector.py score \\
        --model /workspace/atsbaha_tigrinya/models/amharic_detector.pkl \\
        --input /workspace/sft_data/SFT_output/all_sft_final.jsonl

    # Diagnostic — show data stats, skip training
    python scripts/train_amharic_detector.py train --diagnostic \\
        --tigrinya-glob "..." --amharic-glob "..."
"""

import os

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")

import sys
import glob as glob_module
import json
import pickle
import random
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SEED          = 20260808
MODEL_VERSION = "1.0"
NGRAM_RANGE   = (3, 5)       # char_wb 3–5-grams
MAX_FEATURES  = 50_000
MIN_DF        = 3
DEFAULT_THRESHOLD = 0.50     # prob_amharic >= this → flagged as drift


# ─── Data loading ─────────────────────────────────────────────────────────────

def _load_texts(patterns, label, max_chars=2000):
    """Load 'text' or 'content' field from JSONL files matching glob patterns.

    Truncates each text to max_chars to prevent single large documents from
    dominating the feature space during vectorisation.
    """
    texts = []
    for pat in patterns:
        files = sorted(glob_module.glob(pat))
        if not files:
            log.warning(f"  [{label}] no files matched: {pat}")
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
                        texts.append(txt.strip()[:max_chars])
                        n += 1
            log.info(f"  [{label}] {os.path.basename(fp)}: {n:,} texts")
    return texts


# ─── Public API (importable by scripts 55 / 56) ───────────────────────────────

def load_model(model_path: str) -> dict:
    """Load a pickled detector payload from disk."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def score_text(text: str, payload: dict, threshold: float = None):
    """Score a single text string.

    Returns (prob_amharic: float, is_drift: bool).
    prob_amharic: 0.0 = confidently Tigrinya, 1.0 = confidently Amharic.
    is_drift: True when prob_amharic >= threshold.

    Example:
        payload = load_model("models/amharic_detector.pkl")
        prob, flagged = score_text(assistant_turn, payload)
    """
    thr = threshold if threshold is not None else payload["threshold"]
    X = payload["vectorizer"].transform([text])
    prob = float(payload["classifier"].predict_proba(X)[0][1])
    return prob, prob >= thr


def score_batch(texts, payload, threshold=None):
    """Score a list of texts. Returns list of (prob, is_drift) tuples."""
    thr = threshold if threshold is not None else payload["threshold"]
    X = payload["vectorizer"].transform(texts)
    probs = payload["classifier"].predict_proba(X)[:, 1].tolist()
    return [(float(p), p >= thr) for p in probs]


# ─── Training ─────────────────────────────────────────────────────────────────

def _train(args):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import classification_report, accuracy_score
    except ImportError:
        sys.exit("[error] scikit-learn not installed — run: pip install scikit-learn")

    log.info("[data] loading Tigrinya texts (label=0, Tigrinya)...")
    ti = _load_texts(args.tigrinya_glob, "tigrinya")
    log.info(f"[data] Tigrinya: {len(ti):,}")

    log.info("[data] loading Amharic texts (label=1, Amharic)...")
    am = _load_texts(args.amharic_glob, "amharic")
    log.info(f"[data] Amharic: {len(am):,}")

    if not ti or not am:
        sys.exit("[error] need both Tigrinya and Amharic text files")

    if args.diagnostic:
        log.info("\n=== DIAGNOSTIC ===")
        log.info(f"  Tigrinya texts : {len(ti):,}")
        log.info(f"  Amharic texts  : {len(am):,}")
        cap = getattr(args, "max_per_class", 30_000)
        log.info(f"  Balance        : will use {min(len(ti), len(am), cap):,} per class (cap={cap:,})")
        log.info(f"  n-gram range   : {NGRAM_RANGE}")
        log.info(f"  max_features   : {MAX_FEATURES:,}")
        log.info(f"  threshold      : {DEFAULT_THRESHOLD}")
        log.info("[diagnostic] done — remove --diagnostic to train")
        return

    # Balance classes, capped to avoid MemoryError during TF-IDF fitting.
    # 30K per class (60K total) is ample for char n-gram logistic regression.
    rng = random.Random(SEED)
    n = min(len(ti), len(am), getattr(args, "max_per_class", 30_000))
    X = rng.sample(ti, n) + rng.sample(am, n)
    y = [0] * n + [1] * n

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    log.info(f"[split] train={len(X_tr):,}  test={len(X_te):,}  ({n:,}/class)")

    log.info("[vec] fitting TF-IDF (char_wb, 3–5-grams)...")
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=NGRAM_RANGE,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        sublinear_tf=True,
    )
    X_tr_v = vec.fit_transform(X_tr)
    X_te_v = vec.transform(X_te)
    log.info(f"[vec] vocabulary size: {len(vec.vocabulary_):,}")

    log.info("[clf] fitting logistic regression (class_weight='balanced')...")
    # class_weight='balanced' handles imbalanced negative-class data automatically.
    # Tune threshold for precision (not 0.5 default) — false negatives are cheaper
    # than false positives for this filter. Report AUC + precision/recall in thesis.
    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED,
                             class_weight="balanced")
    clf.fit(X_tr_v, y_tr)

    from sklearn.metrics import roc_auc_score
    y_pred      = clf.predict(X_te_v)
    y_prob      = clf.predict_proba(X_te_v)[:, 1]
    acc         = accuracy_score(y_te, y_pred)
    auc         = roc_auc_score(y_te, y_prob)
    report      = classification_report(y_te, y_pred,
                                        target_names=["Tigrinya", "Amharic"])
    log.info(f"\n[eval] accuracy={acc:.4f}  AUC={auc:.4f}")
    log.info("  (Report both in thesis. AUC is threshold-independent and more informative.)")
    print(report)
    # Threshold sensitivity — show precision/recall at a few operating points
    log.info("[threshold] precision/recall at candidate thresholds:")
    from sklearn.metrics import precision_score, recall_score
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        y_t = (y_prob >= thr).astype(int)
        p = precision_score(y_te, y_t, zero_division=0)
        r = recall_score(y_te, y_t, zero_division=0)
        log.info(f"  threshold={thr:.1f}  precision={p:.3f}  recall={r:.3f}")

    # Top n-grams by weight (interpretability check)
    feat_names = vec.get_feature_names_out()
    coefs = clf.coef_[0]
    top_amharic  = [feat_names[i] for i in coefs.argsort()[-10:][::-1]]
    top_tigrinya = [feat_names[i] for i in coefs.argsort()[:10]]
    log.info(f"[interpret] top Amharic n-grams  : {top_amharic}")
    log.info(f"[interpret] top Tigrinya n-grams : {top_tigrinya}")

    payload = {
        "version": MODEL_VERSION,
        "vectorizer": vec,
        "classifier": clf,
        "ngram_range": NGRAM_RANGE,
        "threshold": DEFAULT_THRESHOLD,
        "n_per_class": n,
        "accuracy": round(acc, 4),
        "auc": round(auc, 4),
    }
    out = args.model_out
    os.makedirs(os.path.dirname(out) if os.path.dirname(out) else ".", exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(payload, f)
    log.info(f"\n[save] model saved: {out}  (accuracy={acc:.4f})")
    log.info("  Import in scripts 55/56 with:")
    log.info("    from scripts.63_train_amharic_detector import load_model, score_text")


# ─── Scoring ──────────────────────────────────────────────────────────────────

def _score(args):
    payload = load_model(args.model)
    thr = args.threshold
    log.info(f"[model] loaded: accuracy={payload.get('accuracy','?')}, "
             f"threshold={thr}, n-grams={payload['ngram_range']}")

    group_stats = {}   # task_type → list of probs
    all_probs   = []

    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Score the assistant turn — that is what the filter guards
            text = ""
            for msg in rec.get("messages", []):
                if msg.get("role") == "assistant":
                    text = msg.get("content", "")
            if not text:
                text = rec.get("text", "")
            if not text.strip():
                continue
            prob, _ = score_text(text, payload, thr)
            all_probs.append(prob)
            tt = rec.get("task_type", "unknown")
            group_stats.setdefault(tt, []).append(prob)

    if not all_probs:
        log.info("[score] no scoreable records found")
        return

    flagged = sum(1 for p in all_probs if p >= thr)
    log.info(f"\n{'='*60}")
    log.info(f"AMHARIC DRIFT SCORES — {os.path.basename(args.input)}")
    log.info(f"{'='*60}")
    log.info(f"  total records  : {len(all_probs):,}")
    log.info(f"  flagged ≥{thr:.2f}  : {flagged:,} ({100*flagged/len(all_probs):.2f}%)")
    sp = sorted(all_probs, reverse=True)
    log.info(f"  p99={sp[max(0,len(sp)//100)]:.4f}  "
             f"p95={sp[max(0,len(sp)//20)]:.4f}  "
             f"p50={sp[len(sp)//2]:.4f}  "
             f"mean={sum(all_probs)/len(all_probs):.4f}")
    log.info(f"\n  By task_type:")
    for tt, probs in sorted(group_stats.items(),
                            key=lambda kv: -sum(kv[1])/len(kv[1])):
        n_flag = sum(1 for p in probs if p >= thr)
        log.info(f"    {tt:<30} n={len(probs):>5,}  "
                 f"flagged={n_flag:>4,} ({100*n_flag/len(probs):4.1f}%)  "
                 f"mean={sum(probs)/len(probs):.4f}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Character n-gram Amharic drift detector (P2.1)"
    )
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("train", help="train the classifier")
    t.add_argument("--tigrinya-glob", nargs="+", required=True,
                   help="glob(s) for native Tigrinya JSONL files (label=Tigrinya)")
    t.add_argument("--amharic-glob", nargs="+", required=True,
                   help="glob(s) for Amharic JSONL files (label=Amharic); "
                        "use BBC_Amharic_synthetic or similar")
    t.add_argument("--model-out", default="models/amharic_detector.pkl",
                   help="output path for the pickled model")
    t.add_argument("--max-per-class", type=int, default=30_000,
                   help="cap samples per class before TF-IDF (default 30000). "
                        "30K per class is ample for char n-gram logistic regression; "
                        "190K+ causes MemoryError on typical machines.")
    t.add_argument("--diagnostic", action="store_true",
                   help="show data stats and exit without training")

    s = sub.add_parser("score", help="score assistant turns in a JSONL file")
    s.add_argument("--model", required=True, help="path to pickled model")
    s.add_argument("--input", required=True, help="JSONL file to score")
    s.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"drift flag threshold (default {DEFAULT_THRESHOLD})")

    args = p.parse_args()
    if args.cmd == "train":
        _train(args)
    elif args.cmd == "score":
        _score(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
