#!/usr/bin/env python3
"""
Script 51: Post-hoc semantic filtering of NLLB parallel EN-TI pairs.

Motivation
----------
Gutenberg and Wikipedia are translated WITHOUT --verify (round-trip LaBSE is
too slow at 1,477-book scale). The in-run QC gates in translate_nllb.py catch
script contamination and repetition loops, but they cannot catch NLLB's other
failure mode: fluent, pure-Ethiopic output that summarizes or hallucinates
instead of translating.

Measured on Gutenberg/abyssinia/1436_A_Voyage_to_Abyssinia (633 aligned pairs):

    SRC: So of we who went by land, two took the way of Zeila, and my
         companion and I that of Melinda.
    OUT: ኣብ ኣዲስ ኣበባ ዝገበርናዮ ምብጻሕ          ("Our visit to Addis Ababa")

That pair passes every existing gate. As raw pretraining text it is harmless
(still valid Tigrinya); as a PARALLEL PAIR it actively teaches hallucination.
This script filters the .tsv side only. Pretraining text is left alone.

Two scoring modes
-----------------
  direct     — LaBSE embeds EN and TI, cosine similarity. One encode pass, fast.
               Caveat: Tigrinya is not in LaBSE's official 109-language list.
               Ge'ez script and Amharic ARE covered, so scores are partially
               meaningful, but the separation must be validated before trusting
               it. Run --calibrate first.
  roundtrip  — NLLB translates TI back to EN, LaBSE compares EN vs EN. Same
               method as translate_nllb.py --verify. Reliable but needs GPU
               generation over every pair.

Always run --calibrate before committing to a threshold. It prints the score
distribution and sample pairs per band so the cut-off is chosen from the data
rather than guessed — which is also what makes it defensible in Chapter 3.

Originals are never modified. All output goes to --out-dir.

Usage
-----
  # 1. inspect the score distribution, pick a threshold
  python filter_parallel_tsv.py \
      --tsv /home/<user>/Workspace_Tig/output/gutenberg_tigrinya/parallel_en_ti.tsv \
      --out-dir /home/<user>/Workspace_Tig/output/filtered \
      --calibrate

  # 2. apply it
  python filter_parallel_tsv.py \
      --tsv /home/<user>/Workspace_Tig/output/gutenberg_tigrinya/parallel_en_ti.tsv \
      --tsv /home/<user>/Workspace_Tig/output/wikipedia_tigrinya/parallel_en_ti.tsv \
      --out-dir /home/<user>/Workspace_Tig/output/filtered \
      --threshold 0.65
"""

import argparse
import re
import statistics
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

LABSE_MODEL = "sentence-transformers/LaBSE"
NLLB_MODEL  = "facebook/nllb-200-3.3B"

# Empirical EN→TI character-length ratio, measured over 633 verified-aligned
# pairs from 1436_A_Voyage_to_Abyssinia. Flat at 0.59 across every source-length
# bucket (82→500 chars), so it is a stable per-pair expectation, not an artifact
# of chunk size.
LEN_RATIO_NORM = 0.59

# A pair whose length ratio deviates this far from the norm is suspicious
# regardless of its semantic score. Catches truncation and summarization;
# blind to same-length fabrication, which is what LaBSE is for.
LEN_RATIO_LO = 0.35
LEN_RATIO_HI = 1.10

ETHIOPIC_RE = re.compile(r'[ሀ-፿]')

BATCH = 64


# ─────────────────────────────────────────────────────────────────────────────
#  TSV I/O
# ─────────────────────────────────────────────────────────────────────────────

def read_pairs(path: Path) -> tuple[list[tuple[str, str]], int]:
    """Read an EN\\tTI tsv. Returns (pairs, n_malformed).

    translate_nllb.py writes f"{chunk}\\t{translated}\\n". A source chunk may
    itself contain a tab, so split from the RIGHT — the Tigrinya side is always
    the final field.
    """
    pairs, malformed = [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.rsplit("\t", 1)
        if len(parts) != 2:
            malformed += 1
            continue
        en, ti = parts[0].strip(), parts[1].strip()
        if not en or not ti:
            malformed += 1
            continue
        pairs.append((en, ti))
    return pairs, malformed


def write_tsv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write("\t".join(str(c) for c in row) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Cheap structural features (no model needed)
# ─────────────────────────────────────────────────────────────────────────────

def len_ratio(en: str, ti: str) -> float:
    return len(ti) / max(len(en), 1)


def ethiopic_ratio(text: str) -> float:
    non_ws = len(text.replace(" ", "").replace("\n", ""))
    return len(ETHIOPIC_RE.findall(text)) / non_ws if non_ws else 0.0


def lost_numbers(en: str, ti: str) -> bool:
    """A multi-digit number present in EN but absent from TI signals dropped
    content. Verified reliable: only 1 of 21 number-bearing pairs in the
    Abyssinia sample tripped this, and that one was a genuine omission."""
    src = set(re.findall(r"\d{2,}", en))
    return bool(src - set(re.findall(r"\d{2,}", ti))) if src else False


# ─────────────────────────────────────────────────────────────────────────────
#  Scoring
# ─────────────────────────────────────────────────────────────────────────────

def score_direct(pairs, labse) -> list[float]:
    """LaBSE cosine between EN and TI embeddings."""
    import numpy as np

    en = [p[0] for p in pairs]
    ti = [p[1] for p in pairs]
    print(f"  encoding {len(en):,} EN segments...")
    e_en = labse.encode(en, batch_size=BATCH, normalize_embeddings=True,
                        show_progress_bar=True)
    print(f"  encoding {len(ti):,} TI segments...")
    e_ti = labse.encode(ti, batch_size=BATCH, normalize_embeddings=True,
                        show_progress_bar=True)
    return (np.asarray(e_en) * np.asarray(e_ti)).sum(axis=1).tolist()


def score_roundtrip(pairs, labse, batch_size: int) -> list[float]:
    """Translate TI→EN with NLLB, then LaBSE cosine EN vs back-translated EN.
    Mirrors translate_nllb.py --verify."""
    import numpy as np
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  loading {NLLB_MODEL} on {device} for back-translation...")
    tok = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang="tir_Ethi")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    model.generation_config.max_length = None

    eng_id = tok.convert_tokens_to_ids("eng_Latn")
    back: list[str] = []
    for i in range(0, len(pairs), batch_size):
        batch = [p[1] for p in pairs[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", truncation=True,
                  max_length=256, padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, forced_bos_token_id=eng_id,
                                 max_new_tokens=300, num_beams=1,
                                 no_repeat_ngram_size=3)
        back.extend(tok.batch_decode(out, skip_special_tokens=True))
        done = min(i + batch_size, len(pairs))
        print(f"    back-translated {done:,}/{len(pairs):,}", end="\r", flush=True)
    print()

    en = [p[0] for p in pairs]
    e_a = labse.encode(en,   batch_size=BATCH, normalize_embeddings=True,
                       show_progress_bar=True)
    e_b = labse.encode(back, batch_size=BATCH, normalize_embeddings=True,
                       show_progress_bar=True)
    return (np.asarray(e_a) * np.asarray(e_b)).sum(axis=1).tolist()


# ─────────────────────────────────────────────────────────────────────────────
#  Calibration report
# ─────────────────────────────────────────────────────────────────────────────

def calibrate(rows, n_samples: int = 4) -> None:
    """Print the score distribution and sample pairs per band, so the operator
    picks a threshold by reading actual translations at each score level."""
    scores = sorted(r["score"] for r in rows)
    n = len(scores)

    print()
    print("=" * 70)
    print("SCORE DISTRIBUTION")
    print("=" * 70)
    print(f"  n            : {n:,}")
    print(f"  mean         : {statistics.mean(scores):.4f}")
    print(f"  median       : {statistics.median(scores):.4f}")
    for p in (1, 5, 10, 25, 50, 75, 90, 95, 99):
        print(f"  p{p:<11}: {scores[min(int(n * p / 100), n - 1)]:.4f}")

    print()
    print("PAIRS RETAINED AT EACH CANDIDATE THRESHOLD")
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        k = sum(1 for s in scores if s >= thr)
        print(f"  >= {thr:.2f} : {k:>8,} kept  ({k / n * 100:>5.1f}%)  "
              f"{n - k:>7,} dropped")

    print()
    print("=" * 70)
    print("SAMPLE PAIRS BY SCORE BAND  — read these to choose the cut-off")
    print("=" * 70)
    bands = [(0.0, 0.45), (0.45, 0.55), (0.55, 0.65),
             (0.65, 0.75), (0.75, 0.85), (0.85, 1.01)]
    for lo, hi in bands:
        band = [r for r in rows if lo <= r["score"] < hi]
        print(f"\n─── score {lo:.2f}–{hi:.2f}  ({len(band):,} pairs) "
              f"{'─' * 24}")
        if not band:
            print("    (none)")
            continue
        step = max(len(band) // n_samples, 1)
        for r in band[::step][:n_samples]:
            print(f"  [{r['score']:.3f}] len_ratio={r['len_ratio']:.2f}")
            print(f"    EN: {r['en'][:150]}")
            print(f"    TI: {r['ti'][:150]}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Semantically filter NLLB EN-TI parallel pairs.")
    ap.add_argument("--tsv", action="append", required=True, type=Path,
                    help="parallel_en_ti.tsv to filter (repeatable)")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="output folder (originals are never modified)")
    ap.add_argument("--mode", choices=("direct", "roundtrip"), default="direct",
                    help="direct = LaBSE EN vs TI (fast); "
                         "roundtrip = NLLB TI->EN then LaBSE EN vs EN (reliable)")
    ap.add_argument("--threshold", type=float,
                    help="keep pairs with score >= this. Omit to calibrate only.")
    ap.add_argument("--calibrate", action="store_true",
                    help="print score distribution and samples, write nothing")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="NLLB back-translation batch size (roundtrip mode)")
    ap.add_argument("--no-length-filter", action="store_true",
                    help="disable the length-ratio and lost-number heuristics")
    args = ap.parse_args()

    if not args.calibrate and args.threshold is None:
        ap.error("give --threshold to filter, or --calibrate to inspect first")

    # ── Load pairs ──────────────────────────────────────────────────────────
    all_rows = []
    for tsv in args.tsv:
        if not tsv.exists():
            print(f"!! missing, skipping: {tsv}")
            continue
        pairs, malformed = read_pairs(tsv)
        print(f"{tsv}")
        print(f"   pairs {len(pairs):,}   malformed {malformed:,}")
        for en, ti in pairs:
            all_rows.append({"src": tsv.name, "en": en, "ti": ti})

    if not all_rows:
        print("No pairs loaded. Nothing to do.")
        return 1

    # ── Structural features (free) ──────────────────────────────────────────
    for r in all_rows:
        r["len_ratio"] = len_ratio(r["en"], r["ti"])
        r["eth"]       = ethiopic_ratio(r["ti"])
        r["lost_num"]  = lost_numbers(r["en"], r["ti"])

    print(f"\nTotal pairs: {len(all_rows):,}")

    # ── Semantic scoring ────────────────────────────────────────────────────
    print(f"\nScoring mode: {args.mode}")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("!! sentence-transformers not installed:  pip install sentence-transformers")
        return 1

    print(f"  loading {LABSE_MODEL}...")
    labse = SentenceTransformer(LABSE_MODEL)

    pairs = [(r["en"], r["ti"]) for r in all_rows]
    scores = (score_direct(pairs, labse) if args.mode == "direct"
              else score_roundtrip(pairs, labse, args.batch_size))
    for r, s in zip(all_rows, scores):
        r["score"] = float(s)

    # ── Calibrate and stop ──────────────────────────────────────────────────
    if args.calibrate:
        calibrate(all_rows)
        print()
        print("Nothing written. Re-run with --threshold <value> to apply.")
        return 0

    # ── Apply filter ────────────────────────────────────────────────────────
    kept, rejected = [], []
    for r in all_rows:
        reasons = []
        if r["score"] < args.threshold:
            reasons.append(f"score<{args.threshold}")
        if not args.no_length_filter:
            if not (LEN_RATIO_LO <= r["len_ratio"] <= LEN_RATIO_HI):
                reasons.append("len_ratio")
            if r["lost_num"]:
                reasons.append("lost_number")
        (rejected if reasons else kept).append((r, ";".join(reasons)))

    out = args.out_dir
    write_tsv(out / "parallel_kept.tsv",
              [(r["en"], r["ti"]) for r, _ in kept])
    write_tsv(out / "parallel_rejected.tsv",
              [(r["en"], r["ti"], f"{r['score']:.4f}",
                f"{r['len_ratio']:.3f}", why) for r, why in rejected])
    write_tsv(out / "parallel_scored.tsv",
              [(r["en"], r["ti"], f"{r['score']:.4f}",
                f"{r['len_ratio']:.3f}", f"{r['eth']:.3f}", r["src"])
               for r in all_rows])

    n = len(all_rows)
    report = [
        "=" * 60,
        "PARALLEL PAIR FILTERING REPORT",
        "=" * 60,
        f"inputs        : {', '.join(str(t) for t in args.tsv)}",
        f"mode          : {args.mode}",
        f"threshold     : {args.threshold}",
        f"length filter : {'off' if args.no_length_filter else f'{LEN_RATIO_LO}-{LEN_RATIO_HI} (norm {LEN_RATIO_NORM})'}",
        "",
        f"total pairs   : {n:,}",
        f"kept          : {len(kept):,}  ({len(kept) / n * 100:.1f}%)",
        f"rejected      : {len(rejected):,}  ({len(rejected) / n * 100:.1f}%)",
        "",
        "rejection reasons (a pair may trip several):",
    ]
    for reason in ("score", "len_ratio", "lost_number"):
        c = sum(1 for _, why in rejected if reason in why)
        report.append(f"  {reason:<12}: {c:,}")
    report += [
        "",
        f"mean score kept     : {statistics.mean([r['score'] for r, _ in kept]):.4f}"
        if kept else "  (nothing kept)",
        f"mean score rejected : {statistics.mean([r['score'] for r, _ in rejected]):.4f}"
        if rejected else "  (nothing rejected)",
    ]
    text = "\n".join(report)
    print("\n" + text)
    (out / "filter_report.txt").write_text(text + "\n", encoding="utf-8")

    print(f"\nWritten to {out}/")
    print("  parallel_kept.tsv      — use this for fine-tuning")
    print("  parallel_rejected.tsv  — with score + reason, for inspection")
    print("  parallel_scored.tsv    — every pair scored, nothing dropped")
    print("  filter_report.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
