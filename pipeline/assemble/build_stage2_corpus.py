"""
build_stage2_corpus.py — deduplicate and cap the Stage 2 native corpus
==============================================================================
Stage 2 is the anneal. Section 89: "What a model sees last disproportionately
shapes its output register." That makes the COMPOSITION of the native mix a
first-order decision for Stage 2 in a way it was not for Stage 1.

Measured on the current native list (21 files, 555 MB):

    hplt                 342.3 MB   61.6%   <- web crawl, dominates the anneal
    BBC_Tigrinya          56.6 MB   10.2%
    Haddas_Ertra_OCR      41.7 MB    7.5%
    news_tigrinya         26.3 MB    4.7%
    ... 17 more                     16.0%

and 12.7% of hplt records share a 120-character prefix with another hplt
record. Web boilerplate repeated at 62% weight is what the model sees last.

This script does three things, in this order, and reports each:

    1. QUALITY GATE   drop records failing a floor on Ethiopic ratio, Latin
                      ratio or length. Applied to hplt only by default,
                      because that is the source whose provenance warrants it.
    2. DEDUPLICATE    exact, then near-duplicate by MinHash/LSH over character
                      5-grams. Keeps the longest member of each cluster.
    3. CAP            sample the deduplicated source down to a target share of
                      the total native corpus, at a fixed seed.

WHAT THIS DOES NOT CLAIM
------------------------
That capping hplt improves output quality. Nobody has measured that. The
argument is from what the source IS — crawled web text with 12.7% near-
duplication — not from an observed effect on generations. It is a defensible
prior, and it is disclosed as a prior. The measurement that would settle it is
the native-speaker reading of generations_cpt_stage1.json, which is still
outstanding and which should happen BEFORE this script is used in anger. If
Stage 1's output already reads as natural Tigrinya, run Stage 2 unchanged and
skip this entirely.

STANDING RULES OBSERVED
-----------------------
  - Original files are never modified. Output is a new file plus a manifest.
  - No Ethiopic is authored here; script is identified by Unicode character
    NAME, so a lookalike cannot silently substitute (Section 79.6).
  - --diagnostic runs the full analysis and writes nothing.

Usage
-----
    python build_stage2_corpus.py --diagnostic --root <native corpus dir>
    python build_stage2_corpus.py --run --root <dir> --out-dir <dir> \\
        --cap-share 0.30
"""

import io
import os
import sys
import json
import zlib
import random
import argparse
import unicodedata
from collections import defaultdict

try:
    import numpy as np
except ImportError:
    sys.exit("[error] needs numpy:  pip install numpy")

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")

SEED = 20260816
SHINGLE = 5
N_HASH = 64
N_BANDS = 8                     # rows = N_HASH // N_BANDS = 8
                                # detection threshold ~ (1/8)^(1/8) ~ 0.77
STRIDE = 3                      # sample every 3rd shingle; 3x cheaper, and the
                                # signature is an estimator either way

# ── quality floors, applied to the capped source only ────────────────────────
MIN_CHARS      = 200
MIN_ETHIOPIC   = 0.80
MAX_LATIN      = 0.15
MAX_DIGIT      = 0.10


def _is_ethiopic(ch):
    try:
        return unicodedata.name(ch).startswith("ETHIOPIC")
    except ValueError:
        return False


ETHIOPIC = frozenset(
    chr(c) for c in list(range(0x1200, 0x1400)) + list(range(0x2D80, 0x2E00))
    + list(range(0xAB00, 0xAB30)) if _is_ethiopic(chr(c))
)

# The 21 native sources, as passed to --native-glob by stage2_pro6000.sh.
NATIVE = [
    ("BBC_Tigrinya",         "BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl"),
    ("BBC_s2",               "BBC_s2/BBC_s2_training_ready.jsonl"),
    ("Chilot_Laws",          "Chilot_Laws/chilot_laws_training_ready.jsonl"),
    ("ERIPM",                "ERIPM/eripm_tigrinya_training_ready.jsonl"),
    ("GoodTigrignaBooks_s2", "GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl"),
    ("Haddas_Ertra_OCR",     "Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl"),
    ("InternetArchive_s2",   "InternetArchive_s2/InternetArchive_s2_training_ready.jsonl"),
    ("Orthodox_left_s2",     "Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl"),
    ("Orthodox_s2",          "Orthodox_s2/Orthodox_s2_training_ready.jsonl"),
    ("TGHAT",                "TGHAT/tghat_training_ready.jsonl"),
    ("Wikipedia_s2",         "Wikipedia_s2/Wikipedia_s2_training_ready_clean.jsonl"),
    ("docx_s2",              "docx_s2/docx_s2_training_ready.jsonl"),
    ("glocr",                "glocr/glocr_unsegmented_cleaned.jsonl"),
    ("hplt",                 "hplt/hplt_tigrinya_training_ready_v2.jsonl"),
    ("masakhanews",          "masakhanews/masakhanews_tigrinya_cleaned.jsonl"),
    ("news_tigrinya",        "news_tigrinya/news_tigrinya.jsonl"),
    ("telegram_s2",          "telegram_s2/telegram_s2_training_ready.jsonl"),
    ("various_left_s2",      "various_left_s2/various_left_s2_training_ready.jsonl"),
    ("various_s2",           "various_s2/various_s2_training_ready.jsonl"),
    ("wikipedia_native",     "wikipedia_native/wikipedia_tigrinya_cleaned.jsonl"),
    ("wurayna_s2",           "wurayna_s2/wurayna_s2_training_ready.jsonl"),
]


def read_jsonl(path):
    """utf-8-sig, not utf-8: chilot_laws_training_ready.jsonl carries a BOM and
    load_texts in run_cpt.py silently drops its first record because of it."""
    out = []
    with io.open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def text_of(rec):
    return (rec.get("text") or rec.get("content") or "").strip()


def profile(t):
    ns = [c for c in t if not c.isspace()]
    if not ns:
        return 0.0, 0.0, 0.0
    eth = sum(1 for c in ns if c in ETHIOPIC)
    lat = sum(1 for c in ns if c.isascii() and c.isalpha())
    dig = sum(1 for c in ns if c.isdigit())
    n = len(ns)
    return eth / n, lat / n, dig / n


def signature(t, masks):
    """MinHash signature over strided character 5-grams."""
    if len(t) < SHINGLE:
        return np.full(N_HASH, np.uint32(-1), dtype=np.uint32)
    grams = [t[i:i + SHINGLE] for i in range(0, len(t) - SHINGLE + 1, STRIDE)]
    if not grams:
        return np.full(N_HASH, np.uint32(-1), dtype=np.uint32)
    h = np.fromiter((zlib.crc32(g.encode("utf-8")) for g in set(grams)),
                    dtype=np.uint32, count=-1)
    # XOR with a mask is a universal permutation family; min over grams per mask
    return (h[:, None] ^ masks[None, :]).min(axis=0)


def dedupe(texts, log=print):
    """Exact then near-duplicate. Returns (keep_indices, stats)."""
    rng = np.random.RandomState(SEED)
    masks = rng.randint(0, 2 ** 32, size=N_HASH, dtype=np.uint64).astype(np.uint32)

    # ── exact ────────────────────────────────────────────────────────────────
    seen, keep = {}, []
    n_exact = 0
    for i, t in enumerate(texts):
        k = zlib.crc32(" ".join(t.split()).encode("utf-8"))
        if k in seen:
            n_exact += 1
            if len(t) > len(texts[seen[k]]):
                seen[k] = i          # keep the longer copy
        else:
            seen[k] = i
    keep = sorted(seen.values())
    log(f"  exact duplicates removed      : {n_exact:,}")

    # ── near-duplicate ───────────────────────────────────────────────────────
    sigs = np.zeros((len(keep), N_HASH), dtype=np.uint32)
    for j, i in enumerate(keep):
        sigs[j] = signature(texts[i], masks)
        if j and j % 10000 == 0:
            log(f"    signatures {j:,}/{len(keep):,}")

    rows = N_HASH // N_BANDS
    parent = list(range(len(keep)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n_pairs = 0
    for b in range(N_BANDS):
        buckets = defaultdict(list)
        band = sigs[:, b * rows:(b + 1) * rows]
        for j in range(len(keep)):
            buckets[band[j].tobytes()].append(j)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 500:
                continue          # a huge bucket is a hash collision, not a
                                  # cluster; skip rather than union everything
            head = members[0]
            for m in members[1:]:
                agree = np.count_nonzero(sigs[head] == sigs[m]) / N_HASH
                if agree >= 0.75:
                    union(head, m)
                    n_pairs += 1

    clusters = defaultdict(list)
    for j in range(len(keep)):
        clusters[find(j)].append(j)
    final = []
    n_near = 0
    for members in clusters.values():
        best = max(members, key=lambda j: len(texts[keep[j]]))
        final.append(keep[best])
        n_near += len(members) - 1
    final.sort()
    log(f"  near-duplicates removed       : {n_near:,} "
        f"({n_pairs:,} candidate pairs merged)")
    return final, {"exact": n_exact, "near": n_near}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True,
                   help="native corpus dir, e.g. " + os.path.join(_ROOT, "sft_data/tigrinya"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--cap-source", default="hplt",
                   help="which source to gate, dedupe and cap")
    p.add_argument("--cap-share", type=float, default=0.30,
                   help="target share of total native CHARACTERS for the "
                        "capped source after deduplication (default 0.30, "
                        "down from a measured 0.62)")
    p.add_argument("--no-quality-gate", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if not (a.diagnostic or a.run):
        sys.exit("[error] pass --diagnostic or --run")
    if a.run and not a.out_dir:
        sys.exit("[error] --run requires --out-dir")

    # ── inventory ────────────────────────────────────────────────────────────
    print("=" * 74)
    print("BEFORE")
    print("=" * 74)
    chars, missing = {}, []
    for name, rel in NATIVE:
        fp = os.path.join(a.root, rel)
        if not os.path.exists(fp):
            missing.append(rel)
            continue
        if name == a.cap_source:
            continue
        n = 0
        with io.open(fp, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    n += len(text_of(json.loads(line)))
                except json.JSONDecodeError:
                    continue
        chars[name] = n
    if missing:
        print("  MISSING (Stage 2 would load nothing for these):")
        for m in missing:
            print(f"      {m}")
        sys.exit(1)

    cap_rel = dict(NATIVE)[a.cap_source]
    cap_path = os.path.join(a.root, cap_rel)
    print(f"  reading {a.cap_source} ...")
    recs = read_jsonl(cap_path)
    texts = [text_of(r) for r in recs]
    cap_chars_before = sum(len(t) for t in texts)
    total_before = sum(chars.values()) + cap_chars_before
    print(f"  {a.cap_source:<22}{cap_chars_before/1e6:>9.1f} M chars"
          f"{100*cap_chars_before/total_before:>8.1f}%   {len(recs):,} records")
    print(f"  {'all other sources':<22}{sum(chars.values())/1e6:>9.1f} M chars"
          f"{100*sum(chars.values())/total_before:>8.1f}%")
    print(f"  {'TOTAL':<22}{total_before/1e6:>9.1f} M chars")

    # ── 1. quality gate ──────────────────────────────────────────────────────
    print()
    print("=" * 74)
    print(f"PROCESSING {a.cap_source}")
    print("=" * 74)
    idx = list(range(len(texts)))
    gate_drop = {"short": 0, "ethiopic": 0, "latin": 0, "digit": 0}
    if not a.no_quality_gate:
        kept = []
        for i in idx:
            t = texts[i]
            if len(t) < MIN_CHARS:
                gate_drop["short"] += 1
                continue
            e, l, d = profile(t)
            if e < MIN_ETHIOPIC:
                gate_drop["ethiopic"] += 1
                continue
            if l > MAX_LATIN:
                gate_drop["latin"] += 1
                continue
            if d > MAX_DIGIT:
                gate_drop["digit"] += 1
                continue
            kept.append(i)
        idx = kept
        print(f"  quality gate: dropped {sum(gate_drop.values()):,} "
              f"({dict(gate_drop)})")
        print(f"  remaining                     : {len(idx):,}")

    # ── 2. dedupe ────────────────────────────────────────────────────────────
    sub = [texts[i] for i in idx]
    keep_local, dstats = dedupe(sub)
    idx = [idx[j] for j in keep_local]
    dedup_chars = sum(len(texts[i]) for i in idx)
    print(f"  after dedupe                  : {len(idx):,} records, "
          f"{dedup_chars/1e6:.1f} M chars")

    # ── 3. cap ───────────────────────────────────────────────────────────────
    other = sum(chars.values())
    # want cap_chars / (cap_chars + other) == cap_share
    target = int(a.cap_share / (1 - a.cap_share) * other) if a.cap_share < 1 else dedup_chars
    print(f"\n  target for {a.cap_share:.0%} share      : {target/1e6:.1f} M chars")
    if dedup_chars <= target:
        print(f"  deduplication alone already reaches the target — no sampling "
              f"needed.")
        final = idx
    else:
        rng = random.Random(a.seed)
        order = idx[:]
        rng.shuffle(order)
        final, acc = [], 0
        for i in order:
            if acc >= target:
                break
            final.append(i)
            acc += len(texts[i])
        final.sort()
        print(f"  sampled at seed {a.seed}       : {len(final):,} of "
              f"{len(idx):,} records")

    cap_after = sum(len(texts[i]) for i in final)
    total_after = other + cap_after

    print()
    print("=" * 74)
    print("AFTER")
    print("=" * 74)
    print(f"  {a.cap_source:<22}{cap_after/1e6:>9.1f} M chars"
          f"{100*cap_after/total_after:>8.1f}%   {len(final):,} records")
    print(f"  {'all other sources':<22}{other/1e6:>9.1f} M chars"
          f"{100*other/total_after:>8.1f}%")
    print(f"  {'TOTAL':<22}{total_after/1e6:>9.1f} M chars   "
          f"({100*total_after/total_before:.0f}% of before)")
    steps_before = total_before / 1.40 / 4096 / 32
    steps_after = total_after / 1.40 / 4096 / 32
    print(f"\n  Stage 2, 1 epoch: {steps_before:,.0f} steps -> "
          f"{steps_after:,.0f} steps")
    print(f"  at the measured 42.9 s/step: {steps_before*42.9/3600:.1f} h -> "
          f"{steps_after*42.9/3600:.1f} h")

    if a.diagnostic:
        print("\n[diagnostic] nothing written. Re-run with --run --out-dir <dir>")
        return

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, f"{a.cap_source}_stage2.jsonl")
    with io.open(out_path, "w", encoding="utf-8") as f:
        for i in final:
            f.write(json.dumps(recs[i], ensure_ascii=False) + "\n")
    print(f"\n[out] {len(final):,} records -> {out_path}")

    man = os.path.join(a.out_dir, f"{a.cap_source}_stage2_manifest.json")
    with io.open(man, "w", encoding="utf-8") as f:
        json.dump({
            "source": a.cap_source, "input": os.path.abspath(cap_path),
            "seed": a.seed, "cap_share": a.cap_share,
            "quality_gate": (None if a.no_quality_gate else
                             {"min_chars": MIN_CHARS, "min_ethiopic": MIN_ETHIOPIC,
                              "max_latin": MAX_LATIN, "max_digit": MAX_DIGIT,
                              "dropped": gate_drop}),
            "dedupe": dstats,
            "records_in": len(recs), "records_out": len(final),
            "chars_in": cap_chars_before, "chars_out": cap_after,
            "share_before": round(cap_chars_before / total_before, 4),
            "share_after": round(cap_after / total_after, 4),
            "note": "Capping is a disclosed prior about register, not a "
                    "measured quality improvement. See the module docstring.",
        }, f, indent=2)
    print(f"[out] manifest -> {man}")

    print("\nReplace the hplt line in stage2_pro6000.sh's NATIVE array with:")
    print(f'    "{out_path}"')


if __name__ == "__main__":
    main()
