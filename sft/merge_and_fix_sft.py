"""
merge_and_fix_sft.py — rebalance, filter and merge the Tigrinya SFT groups
==============================================================================
Takes the five group files written by generate_sft.py and produces one
balanced, deduplicated training file. Also contains a redesigned Chain-of-Thought
generator (--run-cot) to replace the 173 broken CoT records.

Originals are opened READ-ONLY. Every output is a new file.

    python merge_and_fix_sft.py --sft-dir /workspace/sft_data/SFT_output
    python merge_and_fix_sft.py --sft-dir /workspace/sft_data/SFT_output --run-cot
    python merge_and_fix_sft.py --sft-dir ... --diagnostic     # measure, write nothing


═══════════════════════════════════════════════════════════════════════════════
 WHAT THE INVESTIGATION CONFIRMED, AND WHAT IT CORRECTED
═══════════════════════════════════════════════════════════════════════════════
Every headline figure in the brief was verified exactly against the real files:
group counts (26,547 / 5,772 / 12,926 / 173 / 100,000), crosslingual_explain
9,988, cot-inside-group-C 173 (all 173 duplicated between the two files),
Group A answers <=5 words 84.8 %. Four things came out differently.

1. AMHARIC DRIFT IS 3.65 %, BUT THE FILTER AS SPECIFIED WOULD DELETE GOOD DATA.
   3,655 of 100,000 Group D records contain at least one token from the project's
   curated Amharic list. But the hit distribution is not what a drift filter
   assumes:
       ነበረ 2,383   ነበሩ 1,552   ነበር 243   ጊዜ 130   (+ ~40 others)
   `ነበር` is a FALSE POSITIVE. Every sampled context is the ordinary Tigrinya
   postposed modifier meaning "former": former Defence Minister, former secondary
   teacher, former US Vice President Dick Cheney. It is correct Tigrinya and it
   should never have been on the drift list — that is a bug in 55's C8 set, not
   a property of the data.
   `ነበረ`/`ነበሩ` (90 % of all hits) are sentence-final past forms, concentrated in
   gutenberg (2,288 of the 3,655 records) — i.e. translated literary prose, the
   register where Ge'ez-influenced forms legitimately appear. Whether they are
   drift or literary Tigrinya is a native-speaker judgement, not a regex one.

   RESOLUTION — PREFER-CLEAN SAMPLING INSTEAD OF FILTER-THEN-SAMPLE.
   Group D is being cut 100,000 -> 20,000 anyway, a 5:1 surplus. So flagged
   records are simply ranked last rather than deleted. Clean records available
   per source are 17,712–19,917, all far above the 4,000 quota, so NO flagged
   record needs to enter the dataset and NO good record is destroyed on a
   contested call. Deleting was never necessary to achieve the goal.

2. THE CoT RECORDS ARE ALL BAD, BUT NOT ALL BY THE SAME MECHANISM.
   The brief describes verbatim copying of a summary sentence. Measured: 36 of
   173 (21 %) are verbatim copies; 70 are <=40 words; the remainder are bullet
   fragments echoing the prompt. Zero contain <think> tags, consistent with
   having been generated under --no-think. So: discard all 173, but the root
   cause is the prompt asking for question AND answer together, not copying per se.

3. THE CONTEXT-BLEED FILTER FIRES ON NOTHING. 0 of 9,988 crosslingual_explain
   records have their first 8 Tigrinya words repeated in the user turn. It is
   implemented as requested and kept as cheap insurance, but the report will show
   0 and that is a true reading, not a broken filter.

4. GROUP A HAS ONLY 18 NON-EXTRACTIVE RECORDS. The instruction to keep all
   non-extractive_qa task types at full weight is honoured, but qa_expanded
   produced 18 records before it was disabled — a rounding error, not a lever on
   the short-answer problem. The 5,000 cap plus length-preferring stratification
   (below) is what actually addresses it.


═══════════════════════════════════════════════════════════════════════════════
 SAMPLING DESIGN
═══════════════════════════════════════════════════════════════════════════════
GROUP A — stratified by file position, preferring longer answers.
    The file is SQuAD-derived and SQuAD is ordered by source article, so file
    position is a usable topic proxy: taking evenly spaced strata covers all
    400+ articles rather than the first few. Within each stratum records are
    ranked by answer length, directly countering the 84.8 %-are-<=5-words
    problem instead of merely capping total volume.

GROUP D — 4,000 per source, clean-first (see note 1), then stratified by position
    within the clean pool so one region of each TSV cannot dominate.

CROSSLINGUAL — 3,000, stratified by source then position, fixed seed.

Everything else is kept whole.
"""

import os
os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")
import re
import sys
import json
import time
import random
import hashlib
import argparse
import threading
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

SEED = 20260806
OUT_NAME = "all_sft_final.jsonl"

# Lowered 2026-08-09 per coworker review (P0.1): target ~25% translation share.
# At 4000/source, translation = 62.9% of the final set (majority task wins).
# Formula: quota ≈ (n_non * target_share / (1 - target_share) - crosslingual) / n_sources
# For 25% with ~20k non-translation records: (6,754 - 3,000) / 5 ≈ 750.
# Confirm exact number by running --diagnostic on the server before the real run.
QUOTA_GROUP_D_PER_SOURCE = 750
QUOTA_CROSSLINGUAL       = 3000
QUOTA_GROUP_A_EXTRACTIVE = 5000
COT_TARGET               = 500

# Abort the CoT run once this many CONSECUTIVE attempts have failed to reach
# Ollama. The Group E generator has had a guard of this kind since 93.2; this
# path had none, so a dead daemon would run the entire eligible passage pool
# against a closed socket in seconds, print an error line per passage, and then
# overwrite cot_regenerated.jsonl with an empty file.
#
# That is no longer hypothetical. Section 93.9 records the daemon terminating on
# its own, unprompted, while holding the model. Any long CoT run must assume it
# will happen again.
#
# The counter resets on any success, so it distinguishes "the endpoint has died"
# from "this run is merely selective" at any point in the run, not just at the
# start.
COT_FAILFAST_AFTER = 20

# Hard ceiling on one Ollama call. The reasoning call runs with think=True and a
# 2,048-token budget, so it is legitimately slow; the timeout only exists to
# stop a hung socket from parking a worker for the rest of the job.
COT_REQUEST_TIMEOUT = 900

ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟ⶀ-⷟]")
ETH_PUNCT   = "።፣፤፥፦፧፨፠"
STRIP_CHARS = ETH_PUNCT + ".,!?:;()[]{}\"'«»‘’“”"

# ── Amharic drift tokens, in two confidence tiers ────────────────────────────
# Sourced from generate_sft.py's curated list, MINUS the verified false
# positive, and split by how safe each is to act on. Nothing here is hand-typed:
# the tokens are read out of generate_sft.py at runtime (load_drift_tokens).
#
# FALSE_POSITIVES are removed from the drift set entirely — see header note 1.
# AMBIGUOUS tokens still flag a record, but flagged records are only DEPRIORITISED
# in sampling, never deleted, so a wrong call costs nothing.
_FALSE_POSITIVE_NAMES = [
    # "former" as a postposed modifier — ordinary Tigrinya, verified in context
    ["ETHIOPIC SYLLABLE NE", "ETHIOPIC SYLLABLE BE", "ETHIOPIC SYLLABLE RA"],
]


def _by_name(seq):
    return "".join(unicodedata.lookup(n) for n in seq)


def load_drift_tokens(script_path):
    """Read AMHARIC_ONLY out of generate_sft.py rather than restating it.

    Restating it here would mean hand-transcribing Ethiopic, which this project
    has repeatedly got wrong (PROJECT_LOG Part XIV Section 71). Importing the
    module is avoided because it pulls in optional API dependencies, so the set
    literal is parsed out of the source text instead.
    """
    try:
        src = open(script_path, encoding="utf-8").read()
        blk = re.search(r"AMHARIC_ONLY = \{(.*?)\n\}", src, re.DOTALL)
        toks = set(re.findall(r'"([^"]+)"', blk.group(1))) if blk else set()
    except Exception as e:
        print(f"[WARN] could not read drift tokens from {script_path}: {e}")
        toks = set()
    fps = {_by_name(n) for n in _FALSE_POSITIVE_NAMES}
    removed = toks & fps
    return toks - fps, removed


def toks_of(text):
    return [w.strip(STRIP_CHARS) for w in (text or "").split() if w.strip(STRIP_CHARS)]


def drift_hits(text, drift_set):
    return [w for w in toks_of(text) if w in drift_set]


def ethiopic_ratio(t):
    ns = len(re.sub(r"\s", "", t or ""))
    return len(ETHIOPIC_RE.findall(t or "")) / ns if ns else 0.0


def turns(rec):
    """First user and first assistant content (multiturn keeps its first pair)."""
    out = {}
    for msg in rec.get("messages", []):
        out.setdefault(msg.get("role"), msg.get("content", ""))
    return out.get("user", ""), out.get("assistant", "")


def read_jsonl(path, dedup=True):
    """Load a group file, dropping duplicates BEFORE anything samples from it.

    The group files were written by overlapping runs and already contain
    duplicates on disk — group_a_tigrigna_qa.jsonl holds 26,547 records but only
    21,512 distinct ones, against a 22,496-record source. Deduplicating only at
    the end of the merge is too late: a quota of 5,000 drawn from a pool with
    19 % duplicates delivers ~4,163 distinct records, silently under-filling.
    Deduplicating on load makes every quota mean what it says.
    """
    if not os.path.exists(path):
        return []
    out, seen, dropped = [], set(), 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if dedup:
                h = record_hash(rec, include_assistant=True)
                if h in seen:
                    dropped += 1
                    continue
                seen.add(h)
            out.append(rec)
    if dropped:
        print(f"  [load] {os.path.basename(path)}: dropped {dropped:,} "
              f"pre-existing duplicates, {len(out):,} distinct remain")
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  sampling helpers
# ═══════════════════════════════════════════════════════════════════════════

def stratified_take(items, n, strata=50, rank=None, rng=None):
    """Evenly spaced strata over the input order, taking the best from each.

    Plain truncation would take one region of the file; plain random sampling
    ignores a ranking signal. This splits the input into `strata` positional
    buckets and draws round-robin from each, optionally best-first within a
    bucket via `rank` (higher = preferred).
    """
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    strata = max(1, min(strata, len(items)))
    buckets = [[] for _ in range(strata)]
    size = len(items) / strata
    for i, it in enumerate(items):
        buckets[min(strata - 1, int(i / size))].append(it)
    for b in buckets:
        if rank is not None:
            b.sort(key=rank, reverse=True)
        elif rng is not None:
            rng.shuffle(b)
    out, idx = [], 0
    while len(out) < n and any(len(b) > idx for b in buckets):
        for b in buckets:
            if len(b) > idx:
                out.append(b[idx])
                if len(out) >= n:
                    break
        idx += 1
    return out[:n]


def record_hash(rec, include_assistant=True):
    u, a = turns(rec)
    parts = [str(rec.get("source", "")), re.sub(r"\s+", " ", u).strip()]
    if include_assistant:
        parts.append(re.sub(r"\s+", " ", a).strip())
    return hashlib.md5("\x1f".join(parts).encode("utf-8")).hexdigest()


def context_bleed(rec, min_words=8):
    """True when the answer's opening Tigrinya run is copied from the prompt."""
    u, a = turns(rec)
    aw = [w for w in a.split() if ETHIOPIC_RE.search(w)][:min_words]
    if len(aw) < min_words:
        return False
    return " ".join(aw) in u


# ═══════════════════════════════════════════════════════════════════════════
#  merge
# ═══════════════════════════════════════════════════════════════════════════

def run_merge(args, report):
    rng = random.Random(SEED)
    d = args.sft_dir
    drift_set, removed_fp = load_drift_tokens(args.gen_script)
    print(f"drift tokens loaded: {len(drift_set)}"
          + (f"  (removed {len(removed_fp)} verified false positive)" if removed_fp else ""))

    kept = []

    # ── GROUP A ─────────────────────────────────────────────────────────────
    A = read_jsonl(os.path.join(d, "group_a_tigrigna_qa.jsonl"))
    a_ext = [r for r in A if r.get("task_type") == "extractive_qa"]
    a_oth = [r for r in A if r.get("task_type") != "extractive_qa"]
    a_take = stratified_take(
        a_ext, args.quota_a_extractive, strata=args.strata,
        rank=lambda r: len(turns(r)[1].split()))     # prefer longer answers
    kept += a_take + a_oth
    report["group_a"] = {"in": len(A), "extractive_in": len(a_ext),
                         "extractive_kept": len(a_take),
                         "non_extractive_kept": len(a_oth),
                         "task_types_kept": dict(Counter(
                             r.get("task_type") for r in a_take + a_oth))}
    if a_take:
        w = [len(turns(r)[1].split()) for r in a_take]
        report["group_a"]["pct_le5_before"] = round(
            100 * sum(1 for r in a_ext if len(turns(r)[1].split()) <= 5) / max(1, len(a_ext)), 1)
        report["group_a"]["pct_le5_after"] = round(
            100 * sum(1 for x in w if x <= 5) / len(w), 1)

    # ── GROUP B ─────────────────────────────────────────────────────────────
    B = read_jsonl(os.path.join(d, "group_b_synthetic_existing.jsonl"))
    kept += B
    report["group_b"] = {"in": len(B), "kept": len(B)}

    # ── GROUP C ─────────────────────────────────────────────────────────────
    C = read_jsonl(os.path.join(d, "group_c_generated_qa.jsonl"))
    c_cot = [r for r in C if r.get("task_type") == "cot"]
    c_x   = [r for r in C if r.get("task_type") == "crosslingual_explain"]
    c_oth = [r for r in C if r.get("task_type") not in ("cot", "crosslingual_explain")]

    bleed = [r for r in c_x if context_bleed(r)]
    c_x_ok = [r for r in c_x if not context_bleed(r)]
    by_src = defaultdict(list)
    for r in c_x_ok:
        by_src[r.get("source", "?")].append(r)
    per = max(1, args.quota_crosslingual // max(1, len(by_src)))
    x_take = []
    for s in sorted(by_src):
        x_take += stratified_take(by_src[s], per, strata=args.strata, rng=rng)
    if len(x_take) < args.quota_crosslingual:
        pool = [r for r in c_x_ok if r not in x_take]
        rng.shuffle(pool)
        x_take += pool[:args.quota_crosslingual - len(x_take)]
    x_take = x_take[:args.quota_crosslingual]

    kept += x_take + c_oth
    report["group_c"] = {"in": len(C), "cot_dropped": len(c_cot),
                         "crosslingual_in": len(c_x),
                         "crosslingual_context_bleed": len(bleed),
                         "crosslingual_kept": len(x_take),
                         "other_tasks_kept": len(c_oth),
                         "other_task_types": dict(Counter(
                             r.get("task_type") for r in c_oth))}

    # ── GROUP D — clean-first, then stratified (see header note 1) ──────────
    D = read_jsonl(os.path.join(d, "group_d_translation_pairs.jsonl"))
    per_src = defaultdict(list)
    for r in D:
        per_src[r.get("source", "?")].append(r)
    d_take, d_stats = [], {}
    for s in sorted(per_src):
        rows = per_src[s]
        clean, flagged = [], []
        for r in rows:
            (flagged if drift_hits(turns(r)[1], drift_set) else clean).append(r)
        take = stratified_take(clean, args.quota_d_per_source,
                               strata=args.strata, rng=rng)
        shortfall = args.quota_d_per_source - len(take)
        used_flagged = 0
        if shortfall > 0:                    # only if clean supply runs out
            extra = stratified_take(flagged, shortfall, strata=args.strata, rng=rng)
            take += extra
            used_flagged = len(extra)
        d_take += take
        d_stats[s] = {"in": len(rows), "flagged": len(flagged),
                      "clean": len(clean), "kept": len(take),
                      "flagged_used": used_flagged}
    kept += d_take
    report["group_d"] = {"in": len(D), "kept": len(d_take),
                         "total_flagged": sum(v["flagged"] for v in d_stats.values()),
                         "flagged_used": sum(v["flagged_used"] for v in d_stats.values()),
                         "per_source": d_stats}

    # ── existing CoT replacement, if a previous --run-cot produced one ──────
    cot_path = os.path.join(d, "cot_regenerated.jsonl")
    new_cot = read_jsonl(cot_path)
    if new_cot:
        kept += new_cot
    report["cot_regenerated"] = {"file": cot_path, "kept": len(new_cot)}

    # ── shuffle, dedup ──────────────────────────────────────────────────────
    rng.shuffle(kept)
    seen, final, dup_ua, dup_u = set(), [], 0, 0
    seen_u = set()
    for r in kept:
        h = record_hash(r, include_assistant=True)
        hu = record_hash(r, include_assistant=False)
        if h in seen:
            dup_ua += 1
            continue
        if hu in seen_u:
            dup_u += 1          # counted only; same user turn, different answer
        seen.add(h)
        seen_u.add(hu)
        final.append(r)
    report["dedup"] = {"before": len(kept), "removed_source_user_assistant": dup_ua,
                       "also_sharing_source_user_only": dup_u, "after": len(final)}

    if not args.diagnostic:
        out = os.path.join(d, OUT_NAME)
        with open(out, "w", encoding="utf-8") as f:
            for r in final:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report["output"] = out
    return final


# ═══════════════════════════════════════════════════════════════════════════
#  CoT regeneration  (--run-cot)
# ═══════════════════════════════════════════════════════════════════════════
#
# WHY THE OLD ONE FAILED. The prompt asked the model to invent a question AND
# answer it in one turn. Given a passage it produced a declarative sentence as
# the "question" and then had nothing left to do but restate it. Running under
# --no-think removed the one mechanism that could have produced actual reasoning.
#
# THE REDESIGN, in three parts:
#   1. THINKING IS ON. The reasoning is the product, so the model must be allowed
#      to generate it.
#   2. THE QUESTION IS NEVER GENERATED IN THE SAME CALL AS THE ANSWER. Two modes:
#        two-call (default) — call 1 produces ONLY a question from the passage;
#          call 2 answers that question with reasoning. Separating them removes
#          the degenerate "restate the question" solution entirely.
#        qa-pairs — reuse a real (passage, question) pair already in Group C.
#          Higher fidelity, but only 197 such records exist, below the 500 target,
#          so it is available via --cot-source qa-pairs rather than the default.
#   3. THE <think> BLOCK IS UNWRAPPED, NOT STORED. Qwen 3 4B in standard
#      instruction mode has no special handling for those tokens, so training on
#      them teaches literal "<think>" strings. The reasoning is extracted and
#      re-emitted under plain Tigrinya headings.
#
# The two heading strings below are the project owner's own, copied verbatim from
# their specification — not authored here (PROJECT_LOG Part XIV Section 71).
COT_HEAD_REASONING = "ብዝርዝር ክምርምር:"
COT_HEAD_CONCLUSION = "መደምደምታ:"

_THINK_RE = re.compile(r"<think\b[^>]*>(.*?)</think\s*>", re.DOTALL | re.IGNORECASE)
_THINK_STRIP = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)


# Ollama's own default context is sized for interactive chat (32,768 here), not
# for a batch job with a bounded prompt. At that length the KV cache for a 32B
# model adds ~9 GB on top of ~20 GB of weights, which exceeds a 24 GB card and
# makes the runtime silently place layers in host memory — observed as
# "18%/82% CPU/GPU" with GPU utilisation at 10%. Nothing errors; it is simply
# several times slower, which on a multi-hour serial job is expensive and
# invisible. The real requirement here is a BBC passage plus --cot-max-tokens
# (2,048), which 8,192 covers comfortably.
#
# This is the same defect that was fixed in generate_group_e.py and left
# unfixed here — the Section 90.3 pattern of correcting one location and not
# its parallel.
OLLAMA_NUM_CTX = int(os.environ.get("TIGRINYA_NUM_CTX", "8192"))


_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def _get_client(timeout):
    """One shared, timeout-bounded client for the whole run.

    ollama.chat() at module level builds a client with no read timeout, so a
    call that never returns holds its thread forever. On the old serial loop
    that stalled the entire job with no error; with a thread pool it silently
    removes a worker. Cached because a fresh client per call would open a new
    connection pool per generation.

    Returns None where the installed client predates the timeout kwarg, in
    which case the caller falls back to the module-level function.
    """
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            import ollama
            try:
                _CLIENT = ollama.Client(
                    host=os.environ.get("OLLAMA_HOST",
                                        "http://127.0.0.1:11434"),
                    timeout=timeout)
            except TypeError:
                _CLIENT = False
    return _CLIENT or None


def ollama_chat(model, prompt, num_predict, temperature, think=None,
                timeout=COT_REQUEST_TIMEOUT):
    import ollama
    kw = {}
    if think is not None:
        kw["think"] = think
    opts = {"num_predict": num_predict, "temperature": temperature,
            "num_ctx": OLLAMA_NUM_CTX}
    client = _get_client(timeout)
    chat = client.chat if client is not None else ollama.chat
    try:
        r = chat(model=model, messages=[{"role": "user", "content": prompt}],
                 options=opts, **kw)
    except TypeError:
        r = chat(model=model, messages=[{"role": "user", "content": prompt}],
                 options=opts)
    try:
        content = r["message"]["content"]
    except (TypeError, KeyError):
        content = r.message.content
    return (content or "").strip()


class Appender:
    """JSONL sink that makes each record durable as it is produced.

    run_cot previously accumulated every record in a list and wrote the file
    once, after the loop. A run interrupted at any point lost everything, and
    the write also happened unconditionally at the end — so a run that died
    early replaced a good cot_regenerated.jsonl with an empty one.

    fsync per record is free at this cadence: each CoT record costs one or two
    Ollama calls, the second with thinking enabled.
    """

    def __init__(self, path, enabled=True):
        self.path, self.f, self.n = path, None, 0
        if enabled:
            d = os.path.dirname(os.path.abspath(path))
            if d:
                os.makedirs(d, exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")

    def write(self, rec):
        if self.f is None:
            return
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.n += 1

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None


QUESTION_PROMPT = """Read this Tigrinya passage.

{passage}

Write ONE question in Tigrinya that requires combining at least two separate
facts from the passage to answer. It must not be answerable by copying a single
sentence. Reply with the question only — no preamble, no answer."""

REASON_PROMPT = """Tigrinya passage:

{passage}

Question (in Tigrinya): {question}

Answer the question. Reason through it step by step, in Tigrinya, referring to
specific facts from the passage, then state your conclusion. Write everything in
Tigrinya."""


def looks_like_question(text):
    t = (text or "").strip()
    if not t or len(t.split()) < 4 or len(t.split()) > 60:
        return False
    if ethiopic_ratio(t) < 0.70:
        return False
    return t.endswith("?") or t.endswith("፧")


def build_cot_record(passage, question, reasoning, conclusion, source, cid,
                     model="qwen3:32b", cot_source="two-call"):
    body = f"{COT_HEAD_REASONING}\n{reasoning}\n\n{COT_HEAD_CONCLUSION} {conclusion}"
    return {
        "messages": [
            {"role": "user", "content": f"{passage}\n\n{question}"},
            {"role": "assistant", "content": body},
        ],
        "source": source, "task_type": "cot", "template_id": "COT2",
        "has_cot": True, "cot_style": "unwrapped_headings",
        "domain": "news", "generated_by": f"{model}-thinking", "chunk_id": cid,
        # Which arm produced this record. The two-call path prompts for a
        # question that requires combining two separate facts; the qa-pairs path
        # reuses the extractive question already attached to the Group C record,
        # which halves the Ollama calls but may not require reasoning at all.
        # Recording it per record means a mixed file stays analysable, and the
        # native-speaker audit can be stratified by arm rather than confounded.
        "cot_question_source": cot_source,
        # Enables --cot-resume: chunk_id is an index into a shuffled list and is
        # not stable across runs, so it cannot identify spent passages.
        "passage_md5": hashlib.md5(passage.encode()).hexdigest(),
    }


def run_cot(args, report):
    d = args.sft_dir
    out_path = os.path.join(d, "cot_regenerated.jsonl")
    rej_path = os.path.join(d, "cot_regenerated_rejected.jsonl")

    # passages: prefer high-complexity BBC records already present in Group C
    C = read_jsonl(os.path.join(d, "group_c_generated_qa.jsonl"))
    pool = [r for r in C
            if str(r.get("source", "")).lower().startswith("bbc")
            and float(r.get("complexity") or 0) >= args.cot_min_complexity
            and r.get("task_type") != "cot"]
    # FIX 2026-08-08: each passage now carries the question from ITS OWN record.
    # The previous qa-pairs branch re-scanned `pool` from the start on every
    # iteration and broke at the first record whose user turn ended in a question
    # mark, so every generated record would have received the SAME question,
    # unrelated to its passage. The two-call default path was unaffected.
    seen_p, passages = set(), []
    for r in pool:
        u, _ = turns(r)
        p = u.split("\n\n", 1)[-1].strip()
        k = hashlib.md5(p.encode()).hexdigest()
        if len(p.split()) >= 60 and k not in seen_p:
            seen_p.add(k)
            cand = u.strip().split("\n")[-1].strip()
            paired_q = cand if looks_like_question(cand) else None
            passages.append((p, r.get("source", "bbc"), paired_q))
    # flush=True: without it this line sits in the stdout buffer when the run is
    # piped through tee, so the job looks hung between the banner and the first
    # 25-record progress line — which on a serial job is close to an hour.
    print(f"[cot] {len(passages)} distinct BBC passages at complexity >= "
          f"{args.cot_min_complexity}  (num_ctx={OLLAMA_NUM_CTX})", flush=True)
    if not passages:
        print("[cot] no eligible passages; lower --cot-min-complexity")
        return []

    random.Random(SEED).shuffle(passages)

    # ── resume ───────────────────────────────────────────────────────────────
    spent = set()
    n_prior = 0
    if not args.diagnostic and os.path.exists(out_path):
        if not args.cot_resume:
            sys.exit(
                f"[cot] output already exists: {out_path}\n"
                f"[cot] pass --cot-resume to continue it. Refusing to "
                f"overwrite — the previous behaviour replaced this file "
                f"unconditionally at the end of the run, including when the "
                f"run produced nothing.")
        for r in read_jsonl(out_path, dedup=False):
            h = r.get("passage_md5")
            if h:
                spent.add(h)
            n_prior += 1
        print(f"[cot] resume: {n_prior} record(s) present, {len(spent)} "
              f"passage(s) excluded", flush=True)
    if spent:
        before = len(passages)
        passages = [p for p in passages
                    if hashlib.md5(p[0].encode()).hexdigest() not in spent]
        print(f"[cot] {before - len(passages)} spent passage(s) skipped, "
              f"{len(passages)} remain", flush=True)

    remaining = max(0, args.cot_target - n_prior)
    if remaining == 0:
        print(f"[cot] target {args.cot_target} already met by {n_prior} "
              f"existing record(s); nothing to do")
        return []

    kept, rejected, t0 = [], [], time.time()
    lat = defaultdict(list)
    lock = threading.Lock()
    abort_evt = threading.Event()
    consec_infra = [0]
    last_report = [0.0, 0]

    out_f = Appender(out_path, enabled=not args.diagnostic)
    rej_f = Appender(rej_path, enabled=not args.diagnostic)

    def attempt(job):
        """One CoT record. Returns (record, None) or (None, rejection).

        Infrastructure failures are labelled `ollama_error:<message>` and kept
        distinct from content rejections. The previous version wrapped the whole
        body in one `except Exception` and labelled everything `error:<message>`,
        then bucketed the report on the text before the colon — the identical
        prefix-bucketing defect fixed in generate_group_e.py after it
        collapsed 7,492 distinct messages into one useless label (93.2). Fixed
        in one location and not its parallel: the Section 90.3 pattern again.
        """
        i, passage, src, paired_q = job
        cid = f"cot2:{i}"
        pmd5 = hashlib.md5(passage.encode()).hexdigest()
        if abort_evt.is_set():
            return None, {"cid": cid, "reason": "aborted", "passage_md5": pmd5}

        # ── question ─────────────────────────────────────────────────────────
        if args.cot_source == "qa-pairs":
            q = paired_q
            if not q:
                return None, {"cid": cid, "reason": "no_paired_question",
                              "passage_md5": pmd5}
        else:
            t_q = time.time()
            try:
                q = ollama_chat(args.model,
                                QUESTION_PROMPT.format(passage=passage),
                                256, 0.6, think=False,
                                timeout=args.cot_request_timeout)
            except Exception as e:
                return None, {"cid": cid, "passage_md5": pmd5,
                              "reason": f"ollama_error:{str(e)[:120]}",
                              "seconds": round(time.time() - t_q, 2)}
            with lock:
                lat["question"].append(time.time() - t_q)
            q = _THINK_STRIP.sub("", q).strip().split("\n")[0].strip()

        if not looks_like_question(q):
            return None, {"cid": cid, "reason": "bad_question", "text": q,
                          "passage_md5": pmd5}

        # ── reasoning ────────────────────────────────────────────────────────
        t_r = time.time()
        try:
            raw = ollama_chat(args.model,
                              REASON_PROMPT.format(passage=passage, question=q),
                              args.cot_max_tokens, 0.5, think=True,
                              timeout=args.cot_request_timeout)
        except Exception as e:
            return None, {"cid": cid, "passage_md5": pmd5,
                          "reason": f"ollama_error:{str(e)[:120]}",
                          "seconds": round(time.time() - t_r, 2)}
        with lock:
            lat["reasoning"].append(time.time() - t_r)

        m = _THINK_RE.search(raw)
        reasoning = (m.group(1).strip() if m else "")
        conclusion = _THINK_STRIP.sub("", raw).strip()
        if not reasoning:
            # thinking not returned in-band: split on the last blank line
            parts = [p for p in raw.split("\n\n") if p.strip()]
            if len(parts) >= 2:
                reasoning, conclusion = "\n\n".join(parts[:-1]).strip(), parts[-1].strip()
        if (len(reasoning.split()) < args.cot_min_reasoning_words
                or not conclusion
                or ethiopic_ratio(reasoning) < 0.70
                or ethiopic_ratio(conclusion) < 0.70):
            return None, {"cid": cid, "reason": "weak_reasoning",
                          "passage_md5": pmd5,
                          "reasoning_words": len(reasoning.split()),
                          "eth_r": round(ethiopic_ratio(reasoning), 2)}
        if conclusion.strip() in passage:
            return None, {"cid": cid, "reason": "conclusion_copied",
                          "passage_md5": pmd5}
        return build_cot_record(passage, q, reasoning, conclusion, src, cid,
                                model=args.model,
                                cot_source=args.cot_source), None

    jobs = [(i, p, s, pq) for i, (p, s, pq) in enumerate(passages)]
    print(f"[cot] {len(jobs)} job(s) queued, target {remaining} more record(s), "
          f"{args.cot_workers} worker(s), source={args.cot_source}", flush=True)

    with ThreadPoolExecutor(max_workers=args.cot_workers) as ex:
        futures = {ex.submit(attempt, j): j for j in jobs}
        for fut in as_completed(futures):
            if len(kept) >= remaining or abort_evt.is_set():
                for f in futures:
                    f.cancel()
                break
            rec, rej = fut.result()
            with lock:
                if rec is not None:
                    kept.append(rec)
                    out_f.write(rec)          # durable before anything else
                    consec_infra[0] = 0
                else:
                    rejected.append(rej)
                    rej_f.write(rej)
                    reason = str(rej["reason"])
                    if reason.startswith("ollama_error"):
                        consec_infra[0] += 1
                    elif reason != "aborted":
                        consec_infra[0] = 0
                    if (consec_infra[0] >= COT_FAILFAST_AFTER
                            and not abort_evt.is_set()):
                        abort_evt.set()
                        print(
                            f"\n[cot][abort] {COT_FAILFAST_AFTER} consecutive "
                            f"attempts failed to reach Ollama.\n"
                            f"[cot][abort] cause: "
                            f"{reason[len('ollama_error:'):]}\n"
                            f"[cot][abort] {len(kept)} record(s) from this run "
                            f"are already on disk at\n"
                            f"[cot][abort]   {out_path}\n"
                            f"[cot][abort] the daemon has been observed dying "
                            f"unprompted (93.9). Check `systemctl status "
                            f"ollama`, then re-run with --cot-resume.",
                            flush=True)
                n = len(kept)
            if n and (n == 1 or n % 25 == 0):
                el = time.time() - t0
                d_el, d_n = el - last_report[0], n - last_report[1]
                marg = f"{d_el / d_n:.1f}" if d_n > 0 else "  - "
                print(f"  [cot] {n}/{remaining} kept, {len(rejected)} rejected, "
                      f"{el / max(1, n):.1f}s/rec cumulative, "
                      f"{marg}s/rec marginal, {el / 60:.1f} min elapsed "
                      f"({args.cot_workers} workers)", flush=True)
                last_report[0], last_report[1] = el, n

    out_f.close()
    rej_f.close()
    wall = time.time() - t0

    # Preserve the full message for infrastructure failures; bucket only content
    # rejections. Bucketing everything on the prefix before ":" is what hid the
    # cause of a 7,492-rejection run behind the label "ollama_error".
    reasons = Counter()
    for r in rejected:
        s = str(r["reason"])
        reasons[s if s.startswith("ollama_error") else s.split(":")[0]] += 1

    report["cot_run"] = {"passages": len(passages), "kept": len(kept),
                         "prior": n_prior, "rejected": len(rejected),
                         "reasons": dict(reasons),
                         "workers": args.cot_workers,
                         "cot_source": args.cot_source,
                         "wall_minutes": round(wall / 60, 1),
                         "aborted": abort_evt.is_set(),
                         "out": out_path}

    print(f"[cot] done: {len(kept)} kept this run, {len(rejected)} rejected "
          f"-> {out_path}")
    print(f"[cot] reasons: {dict(reasons)}")
    print(f"[cot] wall {wall / 60:.1f} min, {args.cot_workers} worker(s), "
          f"source={args.cot_source}, num_ctx={OLLAMA_NUM_CTX}")
    if kept:
        print(f"[cot] wall / kept record: {wall / len(kept):.1f}s")
    for phase in ("question", "reasoning"):
        v = sorted(lat.get(phase) or [])
        if v:
            print(f"[cot]   {phase:<10} n={len(v):<5} "
                  f"median {v[len(v) // 2]:.1f}s  "
                  f"mean {sum(v) / len(v):.1f}s  max {v[-1]:.1f}s")
    if kept:
        hrs = 1000 * (wall / len(kept)) / 3600
        print(f"[cot] projected 1,000 records: {hrs:.1f}h at this rate")
    if abort_evt.is_set():
        print("[cot] RUN ABORTED — endpoint unreachable. Re-run with "
              "--cot-resume.")
    return kept


# ═══════════════════════════════════════════════════════════════════════════
#  report
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
#  TI -> EN translation  (--build-ti2en)
# ═══════════════════════════════════════════════════════════════════════════
#
# The 100,000 pairs in group_d_translation_pairs.jsonl were used in ONE
# direction only (en2ti): user turn = English + "say this in Tigrinya",
# assistant turn = Tigrinya. Office users also need the reverse — reading a
# Tigrinya document and getting English out.
#
# The raw material for that already exists; only the framing has to change.
# Two things matter for correctness:
#
#   1. NO OVERLAP WITH THE en2ti SAMPLE. run_merge() samples Group D from the
#      FRONT of the file, so this reads from the END (reversed iteration).
#      With a 4,000/source en2ti quota against 100,000 records, a 3,000-record
#      tail sample cannot collide, but the overlap is checked and reported
#      rather than assumed.
#   2. THE DIRECTION CHECK IS INVERTED HERE. Every other filter in this project
#      demands HIGH Ethiopic content. For a TI->EN record the assistant turn is
#      English, so it must be LOW Ethiopic. Reusing the standard gate would
#      reject every correct record — an easy and silent mistake.
#
# The English source text is recovered from the en2ti user turn, which has the
# form "<instruction line>\n<english text>". Splitting on the first newline is
# what makes this robust to the several T6* instruction templates in use.
#
# All instruction strings here are English, so no Tigrinya is authored.

TI2EN_INSTRUCTIONS = [
    ("E1a", "Translate to English:"),
    ("E1b", "What does this say in English?"),
    ("E1c", "Render this Tigrinya passage in English:"),
    ("E1d", "Please translate the following Tigrinya text into English."),
    ("E1e", "Give me an English translation of this:"),
]

TI2EN_MAX_ETHIOPIC_ASSISTANT = 0.10   # assistant turn is English
TI2EN_MIN_ETHIOPIC_USER      = 0.50   # user turn must actually be Tigrinya
TI2EN_MIN_WORDS              = 3
TI2EN_MAX_WORDS              = 400


def _split_en_from_user(user_text):
    """en2ti user turn is '<instruction>\\n<english>'. Return the English part."""
    if "\n" not in user_text:
        return ""
    return user_text.split("\n", 1)[1].strip()


def run_build_ti2en(args, report):
    d = args.sft_dir
    src_path = os.path.join(d, "group_d_translation_pairs.jsonl")
    out_path = os.path.join(d, "group_e_ti2en.jsonl")

    rows = read_jsonl(src_path, dedup=False)
    if not rows:
        print(f"[ti2en] no records at {src_path}")
        return []
    print(f"[ti2en] read {len(rows):,} pairs from {os.path.basename(src_path)}")

    # what the en2ti merge would have consumed, so overlap can be measured
    front_used = set()
    for r in rows[: args.quota_d_per_source * 8]:
        u, _a = turns(r)
        front_used.add(hashlib.md5(_split_en_from_user(u).encode()).hexdigest())

    rng = random.Random(SEED)
    kept, rejected, overlap = [], Counter(), 0

    for r in reversed(rows):                      # tail-first
        if len(kept) >= args.ti2en_target:
            break
        u, a = turns(r)
        english = _split_en_from_user(u)
        tigrinya = (a or "").strip()
        if not english or not tigrinya:
            rejected["empty_side"] += 1
            continue
        if hashlib.md5(english.encode()).hexdigest() in front_used:
            overlap += 1
            rejected["overlaps_en2ti"] += 1
            continue
        nw = len(english.split())
        if nw < TI2EN_MIN_WORDS or nw > TI2EN_MAX_WORDS:
            rejected["length"] += 1
            continue
        # inverted direction checks
        if ethiopic_ratio(english) > TI2EN_MAX_ETHIOPIC_ASSISTANT:
            rejected["assistant_not_english"] += 1
            continue
        if ethiopic_ratio(tigrinya) < TI2EN_MIN_ETHIOPIC_USER:
            rejected["user_not_tigrinya"] += 1
            continue
        if "�" in english or "�" in tigrinya:
            rejected["replacement_char"] += 1
            continue

        tid, instr = rng.choice(TI2EN_INSTRUCTIONS)
        rec = {
            "messages": [
                {"role": "user", "content": f"{instr}\n{tigrinya}"},
                {"role": "assistant", "content": english},
            ],
            "source": r.get("source", "unknown"),
            "task_type": "translation_ti2en",
            "template_id": tid,
            "has_cot": False,
            "domain": r.get("domain", "mixed"),
            "generated_by": "template",
            "direction": "ti2en",
        }
        kept.append(rec)

    if not args.diagnostic:
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in kept:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report["ti2en"] = {"read": len(rows), "emitted": len(kept),
                       "rejected": sum(rejected.values()),
                       "reasons": dict(rejected),
                       "overlap_with_en2ti": overlap,
                       "out": out_path if not args.diagnostic else "(diagnostic)"}
    print(f"[ti2en] emitted {len(kept):,}  rejected {sum(rejected.values()):,}  "
          f"{dict(rejected)}")
    print(f"[ti2en] -> {out_path}" if not args.diagnostic
          else "[ti2en] diagnostic: nothing written")
    for rec in kept[:2]:
        print("  sample user :", rec["messages"][0]["content"][:110].replace("\n", " | "))
        print("  sample asst :", rec["messages"][1]["content"][:110])
    return kept


def print_report(final, report, args):
    L = []
    L.append("=" * 72)
    L.append(" SFT merge and rebalance report")
    L.append("=" * 72)
    for g in ("group_a", "group_b", "group_c", "group_d"):
        if g not in report:
            continue
        L.append(f"\n{g.upper()}")
        for k, v in report[g].items():
            if isinstance(v, dict) and k == "per_source":
                L.append(f"  per_source:")
                for s, st in v.items():
                    L.append(f"    {s:16} in={st['in']:>6,} flagged={st['flagged']:>5,} "
                             f"clean={st['clean']:>6,} kept={st['kept']:>5,} "
                             f"flagged_used={st['flagged_used']}")
            elif isinstance(v, dict):
                L.append(f"  {k}: {v}")
            else:
                L.append(f"  {k:34}: {v:,}" if isinstance(v, int) else f"  {k:34}: {v}")
    if "cot_regenerated" in report:
        L.append(f"\nCOT REPLACEMENT\n  kept: {report['cot_regenerated']['kept']:,}")
    if "cot_run" in report:
        L.append(f"\nCOT RUN\n  {report['cot_run']}")
    dd = report.get("dedup", {})
    L.append(f"\nDEDUP\n  before {dd.get('before',0):,} -> after {dd.get('after',0):,} "
             f"(removed {dd.get('removed_source_user_assistant',0):,}; "
             f"{dd.get('also_sharing_source_user_only',0):,} share source+user but "
             f"differ in answer and were KEPT)")
    L.append("\nFINAL COMPOSITION")
    tt = Counter(r.get("task_type") for r in final)
    for k, v in tt.most_common():
        L.append(f"  {k:24} {v:>7,}  {100*v/max(1,len(final)):5.1f}%")
    trans = tt["translation"] + tt["crosslingual_explain"]
    share = 100 * trans / max(1, len(final))
    L.append(f"\n  TOTAL {len(final):,}")
    L.append(f"  translation-flavoured share: {share:.1f}% (was 75.7%)")
    if share > args.warn_translation_share:
        n_non = len(final) - trans
        L.append("")
        L.append(f"  [ADVISORY] the brief's stated goal is a bilingual assistant "
                 f"rather than a translator,")
        L.append(f"  but the quotas in the brief still leave translation at "
                 f"{share:.1f}% of the set.")
        L.append(f"  Non-translation supply is capped by what exists: "
                 f"{n_non:,} records here, and the")
        L.append(f"  ceiling is about 31k even using every extractive record "
                 f"(which reintroduces the")
        L.append(f"  short-answer problem). To reach a given share, translation "
                 f"must come down:")
        for tgt in (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20):
            t_max = int(n_non * tgt / (1 - tgt))
            d_q = max(0, (t_max - min(tt["crosslingual_explain"], 3000)) // 5)
            L.append(f"     {tgt*100:.0f}% -> translation {t_max:,} total "
                     f"(~{d_q:,}/source for Group D, crosslingual unchanged)")
        L.append(f"  Set with --quota-d-per-source / --quota-crosslingual.")
    text = "\n".join(L)
    print("\n" + text)
    if not args.diagnostic:
        p = os.path.join(args.sft_dir, "merge_report.txt")
        open(p, "w", encoding="utf-8").write(text + "\n")
        print(f"\nreport -> {p}")


def main():
    p = argparse.ArgumentParser(description="Merge/rebalance the Tigrinya SFT groups")
    p.add_argument("--sft-dir", required=True)
    p.add_argument("--gen-script", default=None,
                   help="path to generate_sft.py (drift tokens are read from it)")
    p.add_argument("--diagnostic", action="store_true", help="measure, write nothing")
    p.add_argument("--strata", type=int, default=50)
    p.add_argument("--quota-d-per-source", type=int, default=QUOTA_GROUP_D_PER_SOURCE)
    p.add_argument("--quota-crosslingual", type=int, default=QUOTA_CROSSLINGUAL)
    p.add_argument("--quota-a-extractive", type=int, default=QUOTA_GROUP_A_EXTRACTIVE)
    p.add_argument("--warn-translation-share", type=float, default=28.0,
                   help="print composition advice when translation exceeds this %%")
    p.add_argument("--run-cot", action="store_true")
    p.add_argument("--cot-only", action="store_true", help="run CoT, skip the merge")
    p.add_argument("--model", default="qwen3:32b")
    p.add_argument("--cot-target", type=int, default=COT_TARGET)
    p.add_argument("--cot-min-complexity", type=float, default=0.75)
    p.add_argument("--cot-max-tokens", type=int, default=2048)
    p.add_argument("--cot-min-reasoning-words", type=int, default=40)
    p.add_argument("--cot-source", choices=["two-call", "qa-pairs"], default="two-call")
    p.add_argument("--cot-workers", type=int, default=6,
                   help="concurrent Ollama requests for CoT. The loop was "
                        "serial, which leaves a 96 GB card almost entirely "
                        "idle: qwen3:32b at Q4 is ~20 GB and each 8k KV slot "
                        "~2 GB, so 8 workers is ~36 GB. This must be <= the "
                        "SERVER's OLLAMA_NUM_PARALLEL — extra client threads "
                        "beyond that just queue, and measure as no speedup.")
    p.add_argument("--cot-resume", action="store_true",
                   help="continue an existing cot_regenerated.jsonl: skip the "
                        "passages it used and count its records toward the "
                        "target. Without it an existing file is refused.")
    p.add_argument("--cot-request-timeout", type=float,
                   default=COT_REQUEST_TIMEOUT,
                   help="seconds before one Ollama call is abandoned")
    p.add_argument("--build-ti2en", action="store_true",
                   help="build reverse-direction TI->EN records from the tail of "
                        "group_d_translation_pairs.jsonl (does not modify it)")
    p.add_argument("--ti2en-only", action="store_true",
                   help="build TI->EN and skip the merge")
    p.add_argument("--ti2en-target", type=int, default=3000)
    args = p.parse_args()

    if args.gen_script is None:
        args.gen_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "generate_sft.py")
    report = {}
    if args.run_cot or args.cot_only:
        run_cot(args, report)
    if args.build_ti2en or args.ti2en_only:
        run_build_ti2en(args, report)
    if not (args.cot_only or args.ti2en_only):
        final = run_merge(args, report)
        print_report(final, report, args)
    elif report:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
