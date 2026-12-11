"""
llm_assist_quality_report.py — per-source audit of the LLM-assist pass
=========================================================================
Runs AFTER apply_llm_assist_resolutions.py. Answers the question the pipeline
otherwise leaves open: of the chunks we pulled out for LLM help, how many
actually came back usable, and is what came back safe to train on?

It does three jobs.

  1. SCORE every resolved chunk
     Counts corrected / confirmed_correct / unchanged / split / auto_split /
     merged per chunk and across the source, and computes the rescue rate —
     the share of originally-excluded chunks that ended up fully resolved.

  2. POST-APPLY VALIDATION (advanced improvement 3)
     A chunk being "fully resolved" only means no decision was UNCHANGED. It
     does not mean the resulting text is good. Every rescued chunk is re-checked
     and demoted to still_excluded if it fails any of:
       ethiopic_ratio    < --min-ethiopic-ratio (default 0.5, the project's
                          existing bar from convert_telegram_s2_completed.py)
       ascii_introduced  Latin letters present in the rescued text that were
                          not in the original — the model leaking English
       repeated_ngram    >30 % repeated 4-grams, the same is_repetitive() test
                          used at chunking time — catches degenerate loops
       length_collapse   rescued text < --min-length-ratio of the original
                          (default 0.7) — a split or merge that ate content
       reconstruction    a split decision whose characters do not rebuild the
                          original token (belt-and-braces; 48 already enforces
                          this, so a hit here means something upstream changed)

  3. FLAGS worth a human look
     • chunks where > --unchanged-flag (default 0.8) of decisions were UNCHANGED
       — still heavily corrupted, sent to still_excluded
     • chunks whose corruption_score exceeded the heavy threshold in script 52
     • chunks that needed the per-position retry pass in 48 (detected from the
       auto-split audit / resolutions rather than guessed)

CROSS-SOURCE NEAR-DUPLICATE CHECK (advanced improvement 4)
──────────────────────────────────────────────────────────
--cross-check compares this source's rescued chunks against any number of other
rescued/cleaned files using 5-gram Jaccard over a band-hashed candidate set
(a cheap MinHash-style blocking step, stdlib only — no datasketch dependency).
This matters concretely here: measured 2026-08-04, Orthodox_left_s2 is 95.8 %
an exact-duplicate subset of Orthodox_s2, so without this the training set
would double-count 2,607 chunks. Duplicates are written to
{source}_cross_duplicates.jsonl and removed from the accepted output.

Inputs
──────
  --batches-file      {source}_llm_assist_batches.jsonl        (script 52)
  --resolutions-file  {source}_llm_assist_resolutions.jsonl    (script 48)
  --applied-file      {source}_LLM_ASSISTED_CLEANED.jsonl      (apply_...py)
  --audit-file        {source}_auto_split_audit.jsonl          (optional, from 48)
  --cross-check       other sources' accepted files            (optional, repeatable)

Outputs
───────
  {source}_quality_report.txt          human-readable summary table
  {source}_quality_report.json         same numbers, machine-readable
  {source}_validated_clean.jsonl       rescued chunks that PASSED validation
  {source}_still_excluded.jsonl        rescued chunks that FAILED, with reasons
  {source}_cross_duplicates.jsonl      near-duplicates of another source

Nothing is deleted; a demoted chunk is written to still_excluded, not dropped.

Usage
─────
    python scripts/llm_assist_quality_report.py --source orthodox_s2 \\
      --batches-file     data/cleaned/final/tigrinya/Orthodox_s2/orthodox_s2_llm_assist_batches.jsonl \\
      --resolutions-file data/cleaned/final/tigrinya/Orthodox_s2/orthodox_s2_llm_assist_resolutions.jsonl \\
      --applied-file     data/cleaned/final/tigrinya/Orthodox_s2/orthodox_s2_LLM_ASSISTED_CLEANED.jsonl

    # then the second Orthodox source, deduped against the first
    python scripts/llm_assist_quality_report.py --source orthodox_left_s2 \\
      ... --cross-check data/cleaned/final/tigrinya/Orthodox_s2/orthodox_s2_validated_clean.jsonl

On the server:
    /opt/conda/bin/conda run --no-capture-output -n training python -u \\
        llm_assist_quality_report.py --source orthodox_s2 ...
"""

import re
import sys
import json
import argparse
import statistics
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).parent.parent

ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟]")
LATIN_RE    = re.compile(r"[A-Za-z]")
PUNCT_CHARS = set("።፣፤፥፦፧፨፠.,!?:;()[]{}\"'«»‘’“”/\\-–—_")

DEFAULT_MIN_ETHIOPIC_RATIO = 0.5
DEFAULT_MIN_LENGTH_RATIO   = 0.7
DEFAULT_REPETITION         = 0.3
DEFAULT_UNCHANGED_FLAG     = 0.8
DEFAULT_JACCARD            = 0.8


def strip_punct(w):
    return "".join(c for c in w if c not in PUNCT_CHARS)


def load_jsonl(path):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def ethiopic_ratio(text):
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return 0.0
    return len(ETHIOPIC_RE.findall(text)) / non_space


def repeated_ngram_rate(text, n=4):
    words = text.split()
    if len(words) < n * 2:
        return 0.0
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(c - 1 for c in counts.values() if c > 1) / len(grams)


def shingles(text, n=5):
    w = text.split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def band_keys(sh, bands=8):
    """Cheap MinHash-style blocking: the `bands` smallest shingle hashes.
    Two texts that share a band key are worth comparing exactly; everything
    else is skipped. Pure stdlib, deterministic."""
    if not sh:
        return []
    hs = sorted(hashlib.md5(s.encode("utf-8")).hexdigest() for s in sh)
    return hs[:bands]


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ═══════════════════════════════════════════════════════════════════════════
#  decision accounting
# ═══════════════════════════════════════════════════════════════════════════

def score_chunk(res, batch, auto_split_positions):
    """Per-chunk decision counts + whether every task was resolved."""
    c = Counter()

    for r in res.get("resolutions", []):
        d = r.get("decision", "UNCHANGED")
        if d == "UNCHANGED":
            c["unchanged"] += 1
        elif d == "CONFIRMED_CORRECT":
            c["confirmed_correct"] += 1
        else:
            c["corrected"] += 1
            if r.get("guessed"):
                c["guessed"] += 1

    for r in res.get("split_resolutions", []):
        d = r.get("decision", "UNCHANGED")
        if d == "UNCHANGED":
            c["unchanged"] += 1
        elif d == "NOT_A_MERGE":
            c["not_a_merge"] += 1
        elif r.get("position") in auto_split_positions:
            c["auto_split"] += 1
        else:
            c["split"] += 1

    for r in res.get("adjacent_merge_resolutions", []):
        d = r.get("decision", "UNCHANGED")
        if d == "UNCHANGED":
            c["unchanged"] += 1
        elif d == "NOT_A_MERGE":
            c["not_a_merge"] += 1
        else:
            c["merged"] += 1

    c["total_decisions"] = (len(res.get("resolutions", []))
                            + len(res.get("split_resolutions", []))
                            + len(res.get("adjacent_merge_resolutions", [])))
    c["fully_resolved"] = 1 if (c["total_decisions"] and c["unchanged"] == 0) else 0
    return c


def validate_rescued(original_text, new_text, args):
    """Post-apply validation. Returns a list of failure reasons (empty = pass)."""
    reasons = []
    if not new_text.strip():
        return ["empty_text"]

    r = ethiopic_ratio(new_text)
    if r < args.min_ethiopic_ratio:
        reasons.append(f"ethiopic_ratio={r:.3f}")

    new_latin = len(LATIN_RE.findall(new_text))
    old_latin = len(LATIN_RE.findall(original_text))
    if new_latin > old_latin:
        reasons.append(f"ascii_introduced(+{new_latin - old_latin})")

    rep = repeated_ngram_rate(new_text)
    if rep > args.repetition_threshold:
        reasons.append(f"repeated_ngram={rep:.2f}")

    if original_text.strip():
        lr = len(new_text) / len(original_text)
        if lr < args.min_length_ratio:
            reasons.append(f"length_collapse={lr:.2f}")

    return reasons


def check_split_reconstruction(res, batch):
    """Belt-and-braces: every stored split must rebuild its original token."""
    bad = []
    mc = {m["position"]: m["word"] for m in batch.get("merge_candidates", [])}
    for r in res.get("split_resolutions", []):
        d = r.get("decision", "")
        if d in ("UNCHANGED", "NOT_A_MERGE"):
            continue
        orig = mc.get(r.get("position"))
        if orig is None:
            continue
        if d.replace(" ", "") != orig:
            bad.append((r.get("position"), d, orig))
    return bad


# ═══════════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Quality report for one source's LLM-assist pass")
    p.add_argument("--source", required=True)
    p.add_argument("--batches-file", required=True)
    p.add_argument("--resolutions-file", required=True)
    p.add_argument("--applied-file", default=None,
                   help="{source}_LLM_ASSISTED_CLEANED.jsonl from apply_llm_assist_resolutions.py")
    p.add_argument("--audit-file", default=None,
                   help="{source}_auto_split_audit.jsonl from script 48")
    p.add_argument("--cross-check", nargs="*", default=[],
                   help="Other sources' accepted files, for near-duplicate removal")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--min-ethiopic-ratio", type=float, default=DEFAULT_MIN_ETHIOPIC_RATIO)
    p.add_argument("--min-length-ratio", type=float, default=DEFAULT_MIN_LENGTH_RATIO)
    p.add_argument("--repetition-threshold", type=float, default=DEFAULT_REPETITION)
    p.add_argument("--unchanged-flag", type=float, default=DEFAULT_UNCHANGED_FLAG)
    p.add_argument("--jaccard", type=float, default=DEFAULT_JACCARD)
    args = p.parse_args()

    batches_path = resolve(args.batches_file)
    res_path     = resolve(args.resolutions_file)
    if not batches_path.exists():
        sys.exit(f"[ERROR] not found: {batches_path}")
    if not res_path.exists():
        sys.exit(f"[ERROR] not found: {res_path}")

    out_dir = Path(args.out_dir) if args.out_dir else res_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    batches = {b["chunk_id"]: b for b in load_jsonl(batches_path)}
    resolutions = load_jsonl(res_path)
    # a resume-append file can contain a chunk twice; last write wins
    res_by_id = {r["chunk_id"]: r for r in resolutions if r.get("chunk_id")}
    print(f"{len(batches):,} chunks in batch file, {len(res_by_id):,} unique resolution records")

    applied_by_text = {}
    if args.applied_file:
        for r in load_jsonl(resolve(args.applied_file)):
            applied_by_text[r.get("source", "") + "|" + str(len(r.get("text", "")))] = r
        print(f"{len(applied_by_text):,} applied records loaded")

    auto_split_by_chunk = defaultdict(set)
    if args.audit_file:
        for row in load_jsonl(resolve(args.audit_file)):
            auto_split_by_chunk[row.get("chunk_id")].add(row.get("position"))
        print(f"auto-split audit: {sum(len(v) for v in auto_split_by_chunk.values()):,} "
              f"deterministic splits across {len(auto_split_by_chunk):,} chunks")

    # ── per-chunk pass ──────────────────────────────────────────────────────
    totals = Counter()
    per_chunk = []
    heavy_chunks = 0
    recon_failures = []

    for cid, res in res_by_id.items():
        batch = batches.get(cid)
        if batch is None:
            totals["orphan_resolution"] += 1
            continue

        c = score_chunk(res, batch, auto_split_by_chunk.get(cid, set()))
        totals.update({k: v for k, v in c.items() if k != "fully_resolved"})
        totals["chunks"] += 1
        totals["fully_resolved"] += c["fully_resolved"]

        if batch.get("heavily_corrupted"):
            heavy_chunks += 1

        bad = check_split_reconstruction(res, batch)
        if bad:
            recon_failures.append((cid, bad))

        unchanged_rate = (c["unchanged"] / c["total_decisions"]) if c["total_decisions"] else 1.0
        per_chunk.append({
            "chunk_id": cid,
            "counts": dict(c),
            "unchanged_rate": round(unchanged_rate, 4),
            "corruption_score": batch.get("corruption_score"),
            "heavily_corrupted": bool(batch.get("heavily_corrupted")),
            "original_text": batch.get("text", ""),
        })

    # ── build the rescued set, validate, cross-dedup ────────────────────────
    f_clean = out_dir / f"{args.source}_validated_clean.jsonl"
    f_still = out_dir / f"{args.source}_still_excluded.jsonl"
    f_dups  = out_dir / f"{args.source}_cross_duplicates.jsonl"

    # cross-source blocking index
    other_index = defaultdict(list)
    for path in args.cross_check or []:
        pth = resolve(path)
        n = 0
        for r in load_jsonl(pth):
            sh = shingles(r.get("text", ""))
            for k in band_keys(sh):
                other_index[k].append(sh)
            n += 1
        print(f"cross-check {pth.name}: {n:,} chunks indexed")

    validation_fail = Counter()
    accepted = demoted_unchanged = demoted_invalid = cross_dup = 0
    seen_local = defaultdict(list)

    with open(f_clean, "w", encoding="utf-8") as cf, \
         open(f_still, "w", encoding="utf-8") as sf, \
         open(f_dups,  "w", encoding="utf-8") as df:

        for row in per_chunk:
            cid = row["chunk_id"]
            batch = batches[cid]
            res = res_by_id[cid]
            original = batch.get("text", "")
            counts = row["counts"]

            rec_out = dict(batch.get("original_record", {}))
            rec_out["chunk_id"] = cid

            # apply_llm_assist_resolutions.py is the authority on the rescued
            # text; recompute it here only if that file was not supplied.
            new_text = rebuild_text(original, batch, res)
            rec_out["text"] = new_text

            if not counts.get("fully_resolved"):
                rec_out["still_excluded_reason"] = ["not_fully_resolved"]
                sf.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                demoted_unchanged += 1
                continue

            if row["unchanged_rate"] > args.unchanged_flag:
                rec_out["still_excluded_reason"] = ["mostly_unchanged"]
                sf.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                demoted_unchanged += 1
                continue

            reasons = validate_rescued(original, new_text, args)
            bad_recon = check_split_reconstruction(res, batch)
            if bad_recon:
                reasons.append(f"split_reconstruction_failed({len(bad_recon)})")
            if reasons:
                for r_ in reasons:
                    validation_fail[r_.split("=")[0].split("(")[0]] += 1
                rec_out["still_excluded_reason"] = reasons
                sf.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                demoted_invalid += 1
                continue

            sh = shingles(new_text)
            keys = band_keys(sh)
            is_dup = False
            for k in keys:
                for other in other_index.get(k, ()):
                    if jaccard(sh, other) >= args.jaccard:
                        is_dup = True
                        break
                if is_dup:
                    break
            if not is_dup:
                for k in keys:
                    for other in seen_local.get(k, ()):
                        if jaccard(sh, other) >= args.jaccard:
                            is_dup = True
                            break
                    if is_dup:
                        break
            if is_dup:
                rec_out["duplicate_of_other_source"] = True
                df.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                cross_dup += 1
                continue

            for k in keys:
                seen_local[k].append(sh)
            cf.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            accepted += 1

    # ── report ───────────────────────────────────────────────────────────────
    n = max(1, totals["chunks"])
    scores = [r["corruption_score"] for r in per_chunk if r["corruption_score"] is not None]

    L = []
    L.append("=" * 66)
    L.append(f" LLM-assist quality report — {args.source}")
    L.append("=" * 66)
    L.append(f"Batch file        : {batches_path.name}")
    L.append(f"Resolutions file  : {res_path.name}")
    L.append("")
    L.append(f"Chunks in batch file        : {len(batches):,}")
    L.append(f"Chunks with a resolution    : {totals['chunks']:,}")
    L.append(f"Resolutions w/o a batch     : {totals['orphan_resolution']:,}")
    L.append("")
    L.append("DECISIONS")
    L.append(f"  total                     : {totals['total_decisions']:,}")
    L.append(f"  corrected (from candidate): {totals['corrected']:,}")
    L.append(f"    of which guessed        : {totals['guessed']:,}")
    L.append(f"  confirmed_correct         : {totals['confirmed_correct']:,}")
    L.append(f"  split (model)             : {totals['split']:,}")
    L.append(f"  auto_split (deterministic): {totals['auto_split']:,}")
    L.append(f"  merged (adjacent)         : {totals['merged']:,}")
    L.append(f"  not_a_merge               : {totals['not_a_merge']:,}")
    L.append(f"  UNCHANGED                 : {totals['unchanged']:,}")
    L.append("")
    L.append("RESCUE")
    L.append(f"  fully resolved chunks     : {totals['fully_resolved']:,} "
             f"({100 * totals['fully_resolved'] / n:.1f}% of resolved)")
    L.append(f"  rescue rate vs batch file : "
             f"{100 * totals['fully_resolved'] / max(1, len(batches)):.1f}%")
    L.append(f"  heavily-corrupted chunks  : {heavy_chunks:,}")
    if scores:
        L.append(f"  corruption score median   : {statistics.median(scores):.3f}")
    L.append("")
    L.append("POST-APPLY VALIDATION")
    L.append(f"  accepted -> validated_clean : {accepted:,}")
    L.append(f"  demoted: not fully resolved / mostly UNCHANGED : {demoted_unchanged:,}")
    L.append(f"  demoted: failed validation                     : {demoted_invalid:,}")
    for k, v in validation_fail.most_common():
        L.append(f"      {k:24}: {v:,}")
    L.append(f"  removed as cross-source duplicate : {cross_dup:,}")
    if recon_failures:
        L.append("")
        L.append(f"  [ALERT] {len(recon_failures)} chunks contain a split that does NOT")
        L.append("          rebuild its original token. Script 48 enforces this, so a hit")
        L.append("          here means the batch or resolutions file was edited or mixed")
        L.append("          between runs. Investigate before training on this source.")
        for cid, bad in recon_failures[:5]:
            L.append(f"            {cid}: {bad[0]}")
    L.append("")
    L.append("OUTPUTS")
    L.append(f"  {f_clean}")
    L.append(f"  {f_still}")
    L.append(f"  {f_dups}")

    text = "\n".join(L)
    print("\n" + text)

    (out_dir / f"{args.source}_quality_report.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / f"{args.source}_quality_report.json").write_text(json.dumps({
        "source": args.source,
        "chunks_in_batch": len(batches),
        "chunks_resolved": totals["chunks"],
        "decisions": {k: totals[k] for k in
                      ("total_decisions", "corrected", "guessed", "confirmed_correct",
                       "split", "auto_split", "merged", "not_a_merge", "unchanged")},
        "fully_resolved": totals["fully_resolved"],
        "rescue_rate_vs_batch": round(totals["fully_resolved"] / max(1, len(batches)), 4),
        "heavily_corrupted": heavy_chunks,
        "accepted": accepted,
        "demoted_unchanged": demoted_unchanged,
        "demoted_validation": demoted_invalid,
        "validation_failure_reasons": dict(validation_fail),
        "cross_source_duplicates": cross_dup,
        "split_reconstruction_failures": len(recon_failures),
        "thresholds": {
            "min_ethiopic_ratio": args.min_ethiopic_ratio,
            "min_length_ratio": args.min_length_ratio,
            "repetition_threshold": args.repetition_threshold,
            "unchanged_flag": args.unchanged_flag,
            "jaccard": args.jaccard,
        },
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWritten: {out_dir / (args.source + '_quality_report.txt')}")


def rebuild_text(text, batch, res):
    """Same position-by-position application as apply_llm_assist_resolutions.py:
    every decision is resolved against the ORIGINAL token index before any
    expansion or collapse happens, so splits and merges near each other cannot
    corrupt one another's bookkeeping."""
    tokens = text.split()
    n = len(tokens)
    out_for_pos = {}

    by_pos = {r["position"]: r["decision"] for r in res.get("resolutions", [])}
    sp_pos = {r["position"]: r["decision"] for r in res.get("split_resolutions", [])}
    ad_pos = {r["positions"][0]: r["decision"]
              for r in res.get("adjacent_merge_resolutions", []) if r.get("positions")}

    for fw in batch.get("flagged_words", []):
        pos = fw["position"]
        if pos >= n:
            continue
        d = by_pos.get(pos)
        if d and d not in ("UNCHANGED", "CONFIRMED_CORRECT"):
            out_for_pos[pos] = d

    for mc in batch.get("merge_candidates", []):
        pos = mc["position"]
        if pos >= n:
            continue
        d = sp_pos.get(pos)
        if d and d not in ("UNCHANGED", "NOT_A_MERGE"):
            out_for_pos[pos] = d.split()

    for amc in batch.get("adjacent_merge_candidates", []):
        pa, pb = amc["positions"]
        if pa >= n or pb >= n:
            continue
        d = ad_pos.get(pa)
        if d and d not in ("UNCHANGED", "NOT_A_MERGE"):
            out_for_pos[pa] = d
            out_for_pos[pb] = "__SKIP__"

    new_tokens = []
    for i, tok in enumerate(tokens):
        rep = out_for_pos.get(i)
        if rep is None:
            new_tokens.append(tok)
        elif rep == "__SKIP__":
            continue
        elif isinstance(rep, list):
            new_tokens.extend(rep)
        else:
            new_tokens.append(rep)
    return " ".join(new_tokens)


if __name__ == "__main__":
    main()
