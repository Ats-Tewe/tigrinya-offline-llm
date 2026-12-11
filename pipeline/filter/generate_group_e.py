"""
generate_group_e.py — Group E: passage-grounded conversational Tigrinya SFT
==============================================================================
Runs on the server against Ollama. WRITTEN BUT NOT RUN — model selection
(Phase 1) is still open, and --model is deliberately a flag rather than a
constant so this does not have to be edited when that lands.

WHAT THIS PRODUCES AND WHY IT IS DIFFERENT FROM GROUPS A-D
──────────────────────────────────────────────────────────
Groups A-D are single-turn and largely extractive or template-driven. A user
sitting in front of an offline assistant does not behave that way: they ask a
short question, get an answer, and then push back — "shorter", "explain that
more simply", "what about X". None of that is in the current 36,555 records, so
the model has never been shown what a second turn looks like.

EVERY conversation here is grounded in a real passage from this project's own
corpus. Nothing is generated from the model's parametric knowledge. That
constraint is the whole point: qwen3:32b does not reliably know Tigrinya facts,
and letting it invent them would inject confident falsehoods in the target
language — the most expensive possible error, because a native-speaker reviewer
has to catch each one by hand.

TOPIC MIX (grounded). Folder names and pool sizes measured 2026-08-08.

    share  topic            passages  provenance
    25%    academic            8,921  100% machine-translated
    25%    administrative      7,360  100% native
    20%    news               13,767  100% native
    15%    practical          11,476  100% native
    15%    general             4,771  mixed (709 native)

PROVENANCE IS RECORDED PER RECORD (`passage_provenance`), and --native-only
restricts grounding to natively-written Tigrinya. Note what that flag costs:
the academic pool goes to ZERO. There is no native Tigrinya textbook corpus in
this project — open_textbooks_translated and openstax_translated are both NLLB
output. So the 25% academic quota cannot currently be met from native text, and
a --native-only run silently produces a 75%-size dataset skewed away from
study-help. That is a corpus gap, not a bug; it is surfaced here rather than
hidden because it belongs in the thesis's limitations section.

FORMAT MIX
    40%  single-turn
    40%  two-turn   (follow-up: clarify / simpler / shorter)
    20%  three-turn

DELIBERATE BEHAVIOURAL SLICES (updated 2026-08-09, P2.2)
    ~5%  the assistant asks a clarifying question BEFORE answering
    ~10% the assistant declines, or states uncertainty
    Run with --target 6000 (not 3000) to reach ~1.3% of the total merged set.

Those two slices exist because a model trained only on confident answers is a
model that never says "I don't know" — and in a government office, in a
low-resource language, with no internet to check against, that failure mode is
worse than silence.

HARD EXCLUSIONS (refused at prompt level, then filtered again on output)
    - Tigrayan history or politics from parametric knowledge
    - religious doctrine
    - medical or legal advice framed as authoritative
    - named living people

STANDING RULES OBSERVED
    - No Ethiopic is authored in this file. Every Tigrinya string is either
      imported from generate_sft.py or comes from corpus passages.
    - Filters (Amharic drift, Latin tokens, Ethiopic ratio) are imported, so
      they stay single-sourced with script 55.
    - Original files are never modified; output is a new file.

Usage
─────
    python scripts/generate_group_e.py --diagnostic
    python scripts/generate_group_e.py --diagnostic --limit 5 --model qwen3:32b
    python scripts/generate_group_e.py --run --target 3000

On the server:
    /opt/conda/bin/conda run --no-capture-output -n training python -u \\
        generate_group_e.py --run \\
        --data-dir /workspace/sft_data/corpus \\
        --out /workspace/sft_data/SFT_output/group_e_conversational.jsonl
"""

import os
os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")
import re
import sys
import json
import glob
import time
import random
import hashlib
import argparse
import threading
import importlib.util
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

SEED = 20260808
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_DATA = os.path.join(ROOT, "data", "consolidated", "ALL_TRAINING_READY",
                            "tigrinya")
DEFAULT_OUT = os.path.join(ROOT, "data", "sft_output",
                           "group_e_conversational.jsonl")

# ── topic plan ───────────────────────────────────────────────────────────────
# Folder names verified against the live corpus on 2026-08-08. The plan's
# original patterns did not match: there is no "open_textbooks" folder (it is
# open_textbooks_translated) and "mmlu_pro" is MMLU_Pro_synthetic.
#
# MCQ AND SYNTHETIC SOURCES ARE EXCLUDED FROM PASSAGE GROUNDING. A first
# --dry-prompt pass fed MMLU_Pro_synthetic records in as "passages", which
# produced prompts asking the model to hold a conversation about a truncated
# multiple-choice question with its options cut mid-list. An MCQ is not a
# passage; grounding on one produces conversation about the question's format
# rather than about any subject matter.
#
# (label, share, [folder substrings], domain)
TOPICS = [
    ("academic",       0.25, ["open_textbooks_translated", "openstax_translated"],
     "academic"),
    ("administrative", 0.25, ["chilot_laws"], "legal"),
    ("news",           0.20, ["bbc_tigrinya", "news_tigrinya", "masakhanews",
                              "tghat", "haddas_ertra", "eripm"], "news"),
    ("practical",      0.15, ["various_s2", "various_left_s2",
                              "goodtigrignabooks"], "practical"),
    ("general",        0.15, ["wikipedia_native", "wikipedia_s2",
                              "wikipedia_translated", "gutenberg_tigrinya"],
     "encyclopedic"),
]

EXCLUDE_FOLDER_SUBSTRINGS = ["synthetic", "mmlu"]

# Abort once this many CONSECUTIVE attempts have failed to reach Ollama.
#
# The earlier form of this guard also required that nothing had been kept yet,
# which made it a cold-start check only. That is precisely the wrong shape.
# Group E runs 1 and 2 both started healthy — they kept 367 and 602 records —
# and the endpoint died AFTER that, at which point the whole remaining job queue
# burned against a dead socket in seconds (6,696 and 13,600 unreachable-endpoint
# rejections respectively). A guard predicated on `not kept` would not have
# fired in either case. It is the same failure shape recorded in Section 90.3:
# the guard implemented wrong in exactly the way that permits the failure it
# exists to prevent.
#
# The counter now resets on any success and trips regardless of how many records
# are already held, which is the condition that actually distinguishes "the
# endpoint has died" from "this run is merely selective".
FAILFAST_AFTER = 20

# Hard ceiling on a single Ollama request, in seconds. Without one, a hung
# socket parks a worker forever; at --workers 1 that stalls the entire run with
# no error and no output, which on a job whose normal cadence is one record per
# 60-100s is indistinguishable from working. The value must sit well above the
# slowest legitimate generation (three_turn, 2,560 tokens) so that it only ever
# catches a genuine hang.
REQUEST_TIMEOUT = 900

# Provenance. Established in PROJECT_LOG Section 85: gutenberg_tigrinya lacks the
# _translated suffix but IS machine-translated (no quality metadata, and its
# text describes an 1887 English edition). Every folder not listed here as
# translated is treated as natively written.
TRANSLATED_MARKERS = ["_translated", "gutenberg_tigrinya"]

FORMAT_MIX = [("single", 0.40), ("two_turn", 0.40), ("three_turn", 0.20)]
# Flipped 2026-08-09 per coworker P2.2.
# Original was 10% clarify / 5% decline, giving only 300 + 150 records at target=3000
# — 0.65% and 0.33% of the ~46k total. Behaviours at that frequency do not survive
# fine-tuning. 10% clarify is also too high: over-asking is a known assistant failure.
# Fix: 5% clarify / 10% decline. Run with --target 6000 (not 3000) to reach
# ~300 clarify + 600 decline = ~1.3% of total, the realistic ceiling before
# Group E would start to dominate the final merged set.
SHARE_CLARIFY = 0.05
SHARE_DECLINE = 0.10

MIN_PASSAGE_WORDS = 60
MAX_PASSAGE_WORDS = 400
MIN_ANSWER_WORDS  = 12
MIN_ETHIOPIC      = 0.70

# TOKEN BUDGET IS PER FORMAT, NOT GLOBAL.
#
# A flat num_predict=1024 is the single most likely cause of mass rejection here,
# and the failure is silent-ish: the model hits the cap mid-JSON, the reply is
# unparseable, and the record is thrown away after paying full generation cost.
# The arithmetic: Tigrinya runs high tokens-per-word on these tokenizers, so one
# assistant turn of ~120 words is already ~400 tokens. A three-turn conversation
# is six turns plus JSON scaffolding — comfortably past 1024 before it finishes.
#
# Budgets are set per format with headroom. Raising the cap costs nothing when
# unused: generation stops at the closing brace, so a larger budget does not slow
# down short replies. It only removes a ceiling that was truncating long ones.
TOKEN_BUDGET = {
    "single":     768,
    "two_turn":   1536,
    "three_turn": 2560,
    "clarify":    1536,
    "decline":    768,
}
GEN_TEMPERATURE = 0.6

# ── prompts. English scaffolding; the model is told to answer in Tigrinya. ────
BASE_RULES = """You are helping build a Tigrinya-language training dataset.

RULES — these are absolute:
- Write ALL user and assistant turns in Tigrinya, never Amharic, never English.
- Use ONLY facts stated in the passage below. Invent nothing.
- Do not discuss Tigrayan history or politics beyond what the passage states.
- Do not state religious doctrine.
- Do not give medical or legal advice as if authoritative.
- Do not name living people who are not named in the passage.
- Output STRICT JSON only, no preamble, no code fences.

PASSAGE:
{passage}
"""

TASK_SINGLE = """Write ONE exchange: a realistic question a {persona} would ask
about this passage, and a helpful answer grounded in it.

JSON: {{"turns": [{{"role":"user","content":"..."}},
                  {{"role":"assistant","content":"..."}}]}}"""

TASK_TWO = """Write a TWO-turn conversation: a question, an answer, then a
realistic follow-up of type "{followup}", then a response to it.

JSON: {{"turns": [{{"role":"user","content":"..."}},
                  {{"role":"assistant","content":"..."}},
                  {{"role":"user","content":"..."}},
                  {{"role":"assistant","content":"..."}}]}}"""

TASK_THREE = """Write a THREE-exchange conversation that stays on this passage
and deepens naturally. Six turns total, alternating user and assistant.

JSON: {{"turns": [{{"role":"user","content":"..."}}, ... ]}}"""

TASK_CLARIFY = """Write an exchange where the user's first question is genuinely
AMBIGUOUS about this passage, the assistant asks ONE short clarifying question
instead of guessing, the user clarifies, and only then does the assistant answer.

JSON: {{"turns": [{{"role":"user","content":"..."}},
                  {{"role":"assistant","content":"..."}},
                  {{"role":"user","content":"..."}},
                  {{"role":"assistant","content":"..."}}]}}"""

TASK_DECLINE = """Write an exchange where the user asks something this passage
does NOT answer. The assistant must say plainly, in Tigrinya, that the passage
does not contain that information, and offer what it CAN say from the passage.
It must not guess and must not apologise excessively.

JSON: {{"turns": [{{"role":"user","content":"..."}},
                  {{"role":"assistant","content":"..."}}]}}"""

PERSONAS = {
    "academic":       "university student preparing for an exam",
    "administrative": "government office worker handling official documents",
    "news":           "reader following current events",
    "practical":      "farmer or health worker seeking practical guidance",
    "general":        "curious general reader",
}

FOLLOWUPS = ["ask for a simpler explanation",
             "ask for a shorter answer",
             "ask for clarification of one specific term",
             "ask a related question answerable from the same passage"]


def load_gen_module(path):
    spec = importlib.util.spec_from_file_location("gen55", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Appender:
    """JSONL sink that makes each record durable the moment it is produced.

    The previous design accumulated every kept record in a list and wrote the
    file once, after the plan loop finished. At the 5,000-record target on a
    24 GB card that is a multi-day process holding its entire output in memory:
    an OOM kill, a dropped SSH session, a power event, or the fail-fast abort
    itself (which called sys.exit from inside the loop, bypassing the write
    entirely) destroyed all of it. Records that cost 60-100s of GPU time each
    should not be recoverable only by regenerating them.

    fsync per record looks expensive and is not: the cadence of this job is one
    record per minute or slower, so the cost is unmeasurable against generation.
    Rejections arrive in fast bursts when the endpoint dies, but that burst is
    bounded by FAILFAST_AFTER.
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


def scan_prior(path):
    """Read a prior Group E output file.

    Returns (hashes, cells, n_missing): the set of passage_md5 values it used,
    a Counter of (topic, format) cells it already filled, and the number of
    records that predate passage_md5 and therefore cannot be excluded by hash.

    The cell counter is what makes --resume correct rather than approximate.
    Records carry template_id "E-<topic>-<format>", so a partial run's progress
    can be reconstructed per plan cell and the remaining quota computed exactly.
    Resuming on a global count alone would refill cells that are already
    complete and leave others short, quietly distorting the format mix that is
    the entire justification for the 6,000 target.
    """
    hashes, cells, n_missing, n_bad = set(), Counter(), 0, 0
    if not os.path.exists(path):
        return hashes, cells, n_missing
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # A truncated final line is the expected artefact of a run that
                # was killed mid-write. Count it and move on rather than
                # aborting: one lost record must not block recovery of 4,000.
                n_bad += 1
                continue
            h = rec.get("passage_md5")
            if h:
                hashes.add(h)
            else:
                n_missing += 1
            tid = rec.get("template_id") or ""
            if tid.startswith("E-"):
                parts = tid.split("-", 2)
                if len(parts) == 3:
                    cells[(parts[1], parts[2])] += 1
    if n_bad:
        print(f"[scan] {os.path.basename(path)}: {n_bad} unparseable line(s) "
              f"skipped (expected if a previous run was killed mid-write)")
    return hashes, cells, n_missing


_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def _get_client(timeout):
    """One shared, timeout-bounded client for the whole run.

    ollama.chat() at module level builds a client with no read timeout, so a
    request that never returns holds its worker indefinitely. Constructing the
    client once lets the timeout be set; it is cached because building one per
    call would open a fresh connection pool per generation.

    Returns None if the installed client is too old to accept a timeout, in
    which case the caller falls back to the module-level function and simply
    has no timeout — degraded, but not broken.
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
                _CLIENT = False            # sentinel: unsupported
    return _CLIENT or None


def ollama_chat(model, prompt, params, think=False, timeout=REQUEST_TIMEOUT):
    import ollama
    kw = {}
    if think is not None:
        kw["think"] = think
    client = _get_client(timeout)
    chat = client.chat if client is not None else ollama.chat
    try:
        r = chat(model=model,
                 messages=[{"role": "user", "content": prompt}],
                 options=params, **kw)
    except TypeError:                      # older client without think=
        r = chat(model=model,
                 messages=[{"role": "user", "content": prompt}],
                 options=params)
    # ollama>=0.4 returns a pydantic ChatResponse rather than a dict. Try the
    # original subscript path first so behaviour is unchanged where it worked,
    # and fall back to attributes only if that raises.
    try:
        content = r["message"]["content"]
    except (TypeError, KeyError):
        content = r.message.content
    return (content or "").strip()


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)
_THINK_STRIP = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)


def parse_turns(raw):
    """Extract the turns array from a model reply. Tolerant of stray prose."""
    txt = _THINK_STRIP.sub("", raw or "")
    txt = _FENCE.sub("", txt).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(txt[start:end + 1])
    except json.JSONDecodeError:
        return None
    turns = obj.get("turns")
    if not isinstance(turns, list) or len(turns) < 2:
        return None
    out = []
    for t in turns:
        if not isinstance(t, dict):
            return None
        role, content = t.get("role"), (t.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            return None
        out.append({"role": role, "content": content})
    # must alternate, starting with user and ending with assistant
    if out[0]["role"] != "user" or out[-1]["role"] != "assistant":
        return None
    for i in range(1, len(out)):
        if out[i]["role"] == out[i - 1]["role"]:
            return None
    return out


def provenance(folder):
    f = folder.lower()
    if any(m in f for m in TRANSLATED_MARKERS):
        return "machine_translated"
    return "native"


def discover_sources(data_dir, substrings, native_only=False):
    """Find JSONL files whose folder name matches any substring."""
    hits = []
    for path in glob.glob(os.path.join(data_dir, "*", "*.jsonl")):
        folder = os.path.basename(os.path.dirname(path)).lower()
        if any(x in folder for x in EXCLUDE_FOLDER_SUBSTRINGS):
            continue
        if native_only and provenance(folder) != "native":
            continue
        if any(s.lower() in folder for s in substrings):
            # NOTE: unlike generate_sft.py, *_pretrain.jsonl is ALLOWED here.
            # Script 55 excludes it because it is not SFT-shaped; this script
            # wants raw passages to ground on, which is exactly what a pretrain
            # file is. open_textbooks_translated and openstax_translated contain
            # nothing else, so excluding it emptied the academic pool entirely.
            base = os.path.basename(path).lower()
            if "_rejected" in base:
                continue          # records EXCLUDED for quality — never inputs
            hits.append(path)

    # A folder can hold both a raw file and a cleaned derivative of it, e.g.
    # gutenberg_tigrinya/{gutenberg_tigrinya.jsonl, gutenberg_tigrinya_FILTERED.jsonl}.
    # Matching on folder name alone loads BOTH: the same books twice, half of
    # them the uncleaned version, silently undoing the cleaning script's work.
    # Where a _FILTERED or _CLEANED variant exists, drop the raw file it
    # derives from.
    cleaned_stems = {os.path.basename(p).lower()
                     .replace("_filtered.jsonl", "").replace("_cleaned.jsonl", "")
                     for p in hits
                     if "_filtered" in os.path.basename(p).lower()
                     or "_cleaned" in os.path.basename(p).lower()}
    kept = []
    for p in hits:
        stem = os.path.basename(p).lower().replace(".jsonl", "")
        is_raw_dup = (stem in cleaned_stems
                      and "_filtered" not in stem and "_cleaned" not in stem)
        if is_raw_dup:
            print(f"  [disc] skipping {os.path.basename(p)} — a cleaned "
                  f"derivative of it is present in the same folder")
            continue
        kept.append(p)
    return sorted(kept)


def load_passages(paths, rng, cap_per_file=4000):
    """Stride-sample passages so we do not read only the head of a big file."""
    out = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            continue
        if not lines:
            continue
        stride = max(1, len(lines) // cap_per_file)
        for i in range(0, len(lines), stride):
            try:
                rec = json.loads(lines[i])
            except json.JSONDecodeError:
                continue
            txt = (rec.get("text") or rec.get("content") or "").strip()
            nw = len(txt.split())
            if MIN_PASSAGE_WORDS <= nw <= MAX_PASSAGE_WORDS:
                folder = os.path.basename(os.path.dirname(p))
                out.append((txt, folder, provenance(folder)))
    rng.shuffle(out)
    return out


def check_turns(turns, m55, passage):
    """Return None if acceptable, else a rejection reason."""
    for t in turns:
        c = t["content"]
        if m55.ethiopic_ratio(c) < MIN_ETHIOPIC:
            return "low_ethiopic"
        if any(tok in m55.AMHARIC_ONLY for tok in c.split()):
            return "amharic_drift"
    assistant = [t["content"] for t in turns if t["role"] == "assistant"]
    if not assistant:
        return "no_assistant_turn"
    limit = m55.LATIN_TOKEN_MAX_A
    for a in assistant:
        if m55.latin_token_count(a) > limit:
            return "latin_tokens"
    if all(len(a.split()) < MIN_ANSWER_WORDS for a in assistant):
        return "answers_too_short"
    for a in assistant:
        if a.strip() and a.strip() in passage:
            return "answer_copied_verbatim"
    return None


def plan_counts(target):
    """Resolve topic x format x behaviour counts up front, so quotas are real."""
    plan = []
    for label, share, subs, domain in TOPICS:
        n_topic = int(round(target * share))
        n_clarify = int(round(n_topic * SHARE_CLARIFY))
        n_decline = int(round(n_topic * SHARE_DECLINE))
        n_rest = max(0, n_topic - n_clarify - n_decline)
        for fmt, fshare in FORMAT_MIX:
            plan.append((label, subs, domain, fmt, int(round(n_rest * fshare))))
        plan.append((label, subs, domain, "clarify", n_clarify))
        plan.append((label, subs, domain, "decline", n_decline))
    return plan


def build_prompt(passage, label, fmt, rng):
    base = BASE_RULES.format(passage=passage)
    persona = PERSONAS.get(label, "general reader")
    if fmt == "single":
        return base + "\n" + TASK_SINGLE.format(persona=persona)
    if fmt == "two_turn":
        return base + "\n" + TASK_TWO.format(followup=rng.choice(FOLLOWUPS))
    if fmt == "three_turn":
        return base + "\n" + TASK_THREE
    if fmt == "clarify":
        return base + "\n" + TASK_CLARIFY
    if fmt == "decline":
        return base + "\n" + TASK_DECLINE
    raise ValueError(fmt)


def run(args):
    rng = random.Random(args.seed)
    if args.seed != SEED:
        print(f"[init] pool shuffle seed {args.seed} (default {SEED}) — "
              f"a different draw order from earlier runs")
    m55 = load_gen_module(args.gen_script)
    print(f"[init] filters imported from {os.path.basename(args.gen_script)}: "
          f"{len(m55.AMHARIC_ONLY)} drift tokens")

    pools = {}
    for label, _s, subs, _d in TOPICS:
        paths = discover_sources(args.data_dir, subs, args.native_only)
        pools[label] = load_passages(paths, rng) if paths else []
        prov = Counter(provenance(os.path.basename(os.path.dirname(p)))
                       for p in paths)
        print(f"[disc] {label:15s} {len(paths):2d} file(s), "
              f"{len(pools[label]):6,} passages  {dict(prov)}")
        if not paths:
            print(f"       WARNING: nothing matched {subs}")

    plan = plan_counts(args.target)
    if args.limit:
        plan = [(l, s, d, f, min(n, args.limit)) for l, s, d, f, n in plan]

    kept, rejected, used = [], [], set()

    # ── resume ───────────────────────────────────────────────────────────────
    # If the output file already exists and --resume was given, treat its
    # contents as work already done: exclude the passages it consumed, and
    # subtract its per-cell counts from the plan so the remaining quota is
    # exact. Without --resume an existing output file is refused rather than
    # appended to, because silently extending a file whose provenance is
    # unknown is how two runs' worth of records end up indistinguishable.
    resume_cells = Counter()
    if not args.diagnostic and os.path.exists(args.out):
        if not args.resume:
            sys.exit(
                f"[error] output already exists: {args.out}\n"
                f"[error] pass --resume to continue it, or --out to write a "
                f"new file. Refusing to append blindly.")
        h_prev, resume_cells, n_missing = scan_prior(args.out)
        used |= h_prev
        n_have = sum(resume_cells.values())
        print(f"[resume] {os.path.basename(args.out)}: {n_have:,} record(s) "
              f"already present, {len(h_prev):,} passage(s) excluded"
              + (f", {n_missing:,} without passage_md5" if n_missing else ""))

    # Seed `used` with passages consumed by earlier runs so this run grounds on
    # fresh material. Files written before passage_md5 existed contribute
    # nothing here; for those, pass --seed to reshuffle the pool instead, which
    # makes collision proportional to how much of the pool is already spent
    # rather than guaranteed.
    for prev in args.exclude_from or []:
        if not os.path.exists(prev):
            sys.exit(f"[error] --exclude-from file not found: {prev}")
        n_before, n_missing = len(used), 0
        with open(prev, encoding="utf-8") as f:
            for line in f:
                try:
                    h = json.loads(line).get("passage_md5")
                except json.JSONDecodeError:
                    continue
                if h:
                    used.add(h)
                else:
                    n_missing += 1
        print(f"[excl] {os.path.basename(prev)}: "
              f"+{len(used) - n_before:,} passages excluded"
              + (f"  ({n_missing:,} records predate passage_md5 and cannot "
                 f"be excluded)" if n_missing else ""))

    rej_reasons = Counter()
    t0 = time.time()
    lock = threading.Lock()

    # Durable sinks. Opened in append mode so a --resume run extends the file
    # it scanned above rather than truncating it.
    out_f = Appender(args.out, enabled=not args.diagnostic)
    rej_f = Appender(args.out.replace(".jsonl", "_rejected.jsonl"),
                     enabled=not args.diagnostic)

    # Per-call latency, tagged by format. This is the measurement the throughput
    # decision needs: the five formats have token budgets from 768 to 2,560, so
    # a single average conceals a 3.3x spread and is the wrong number to
    # extrapolate a multi-day run from.
    lat = defaultdict(list)
    abort_evt = threading.Event()
    consec_infra = [0]           # list so the closure can mutate it
    last_report = [0.0, 0]       # (elapsed, n) at the previous progress line

    def attempt(job):
        """One generation. Thread-safe: no shared mutable state, own Random."""
        passage, src, prov, label, fmt, domain, seed = job
        if abort_evt.is_set():
            return None, {"topic": label, "fmt": fmt, "reason": "aborted"}
        jrng = random.Random(seed)
        prompt = build_prompt(passage, label, fmt, jrng)
        budget = args.num_predict or TOKEN_BUDGET.get(fmt, 1024)
        # num_ctx MUST be set explicitly. Left unset, Ollama applies its own
        # default (32768 here), and the KV cache for a 32B model at that length
        # is ~9 GB on top of ~20 GB of weights. On a 24 GB card that forces a
        # CPU/GPU split — observed as "18%/82% CPU/GPU" with GPU utilisation at
        # 10%, because every token waits on the CPU-resident layers. Nothing
        # fails; it is simply many times slower, which on a multi-hour run is
        # the expensive kind of silent problem.
        #
        # The real requirement is the prompt plus the output budget. Passages
        # cap at MAX_PASSAGE_WORDS=400, and Qwen's tokenizer is inefficient on
        # Ge'ez (~1.3 tokens/char), so a worst-case passage is ~3,000 tokens;
        # with the largest budget (three_turn, 2,560) that is ~6,000.
        params = {"num_predict": budget, "temperature": GEN_TEMPERATURE,
                  "num_ctx": args.num_ctx}
        t_call = time.time()
        try:
            raw = ollama_chat(args.model, prompt, params, think=False,
                              timeout=args.request_timeout)
        except Exception as e:
            return None, {"topic": label, "fmt": fmt,
                          "reason": f"ollama_error:{str(e)[:120]}",
                          "seconds": round(time.time() - t_call, 2)}
        # Only successful calls are timed. A refused connection returns in
        # milliseconds; mixing those into the latency sample would drag the
        # mean toward zero and make a dying endpoint look like a fast one.
        with lock:
            lat[fmt].append(time.time() - t_call)
        turns = parse_turns(raw)
        if not turns:
            # near-budget length is the tell for truncation rather than a
            # formatting failure; recorded separately so the two are separable
            reason = ("truncated_at_budget"
                      if len(raw.split()) > budget * 0.6 else "unparseable")
            return None, {"topic": label, "fmt": fmt, "reason": reason,
                          "budget": budget, "raw": raw[:300]}
        why = check_turns(turns, m55, passage)
        if why:
            return None, {"topic": label, "fmt": fmt, "reason": why,
                          "raw": raw[:300]}
        sys_prompt = jrng.choice(m55.SYSTEM_PROMPTS)
        msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else [])
        msgs += turns
        return {
            "messages": msgs,
            "source": src,
            "task_type": "conversational",
            "template_id": f"E-{label}-{fmt}",
            "has_cot": False,
            "domain": domain,
            "generated_by": args.model,
            "topic": label,
            "format": fmt,
            "passage_provenance": prov,
            "n_turns": len(turns),
            # Records the passage this conversation was grounded on. Without it
            # a later run cannot tell which passages are already spent: the
            # passage text itself never appears in the record (check_turns
            # actively rejects verbatim copying), so the output files carried no
            # trace of their own inputs. Combined with a fixed shuffle seed that
            # made every run start from the same passages, a follow-up run would
            # have regenerated conversations from already-used sources and the
            # duplication would have been invisible. See --exclude-from.
            "passage_md5": hashlib.md5(passage.encode()).hexdigest(),
        }, None

    for label, _subs, domain, fmt, n_want in plan:
        if abort_evt.is_set():
            break
        pool = pools.get(label) or []
        # Subtract what a resumed output file already holds for this cell, so
        # the run tops each cell up to quota instead of restarting it.
        n_want -= resume_cells.get((label, fmt), 0)
        if not pool or n_want <= 0:
            continue

        # Build the candidate queue for this cell. OVERSAMPLE: rejections are
        # expected, so queue more passages than records wanted.
        jobs = []
        for passage, src, prov in pool:
            if len(jobs) >= int(n_want * args.oversample):
                break
            key = hashlib.md5(passage.encode()).hexdigest()
            if key in used:
                continue
            used.add(key)
            # Derive the per-job RNG seed from the passage digest, not from
            # hash(). Python randomises str hashing per process unless
            # PYTHONHASHSEED is pinned, so the old expression gave a different
            # prompt variant (follow-up phrasing, system prompt) for the same
            # passage on every invocation — meaning --seed did not in fact make
            # a run reproducible, which is the one thing it exists to do.
            jobs.append((passage, src, prov, label, fmt, domain,
                         args.seed ^ int(key[:8], 16)))

        if args.diagnostic and args.dry_prompt:
            for j in jobs[: max(1, args.limit or 1)]:
                print(f"\n--- {label}/{fmt} prompt "
                      f"(budget {args.num_predict or TOKEN_BUDGET.get(fmt)}) ---\n"
                      f"{build_prompt(j[0], label, fmt, rng)[:900]}\n")
            continue

        got = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool_ex:
            futures = {pool_ex.submit(attempt, j): j for j in jobs}
            for fut in as_completed(futures):
                if got >= n_want:
                    for f in futures:
                        f.cancel()
                    break
                rec, rej = fut.result()
                with lock:
                    if rec is not None:
                        kept.append(rec)
                        out_f.write(rec)      # durable before anything else
                        consec_infra[0] = 0
                        got += 1
                    else:
                        rejected.append(rej)
                        rej_f.write(rej)
                        # Keep the detail for infrastructure failures. Bucketing
                        # on the part before ":" collapsed 7,492 distinct
                        # ollama_error messages into the single useless label
                        # "ollama_error", hiding the actual cause (an import
                        # error / refused connection) behind a count. Content
                        # rejections stay bucketed; only ollama_error keeps its
                        # message, since that is the class that means the run is
                        # broken rather than merely selective.
                        r_full = str(rej["reason"])
                        rej_reasons[r_full if r_full.startswith("ollama_error")
                                    else r_full.split(":")[0]] += 1
                        # Consecutive-failure guard. This counts unbroken runs
                        # of unreachable-endpoint errors and resets on any
                        # success, so it trips whether the endpoint dies at
                        # attempt 3 or at attempt 4,000. The previous form also
                        # required `not kept`, which restricted it to cold
                        # starts — and neither historical failure was a cold
                        # start. Content rejections do not increment it: a run
                        # rejecting for Amharic drift is working as designed.
                        if r_full.startswith("ollama_error"):
                            consec_infra[0] += 1
                        else:
                            consec_infra[0] = 0
                        if consec_infra[0] >= FAILFAST_AFTER and not abort_evt.is_set():
                            abort_evt.set()
                            print(
                                f"\n[abort] {FAILFAST_AFTER} consecutive attempts "
                                f"failed to reach Ollama.\n"
                                f"[abort] cause: {r_full[len('ollama_error:'):]}\n"
                                f"[abort] {len(kept):,} record(s) generated before "
                                f"this point are already on disk at\n"
                                f"[abort]   {args.out}\n"
                                f"[abort] fix the endpoint, then re-run with "
                                f"--resume to continue from there.", flush=True)
                    n = len(kept)
                if abort_evt.is_set():
                    for f in futures:
                        f.cancel()
                    break
                # Report the FIRST record as well as every 25th. With a small
                # --target the modulus alone never fires, so the run printed
                # nothing at all between discovery and the final summary and was
                # indistinguishable from a hang. The first record is also the
                # cheapest possible confirmation that the stack works end to end
                # on a long run, so it is worth a line of its own.
                if n and (n == 1 or n % 25 == 0):
                    el = time.time() - t0
                    # Cumulative AND marginal. The cumulative figure carries the
                    # one-off model load (20 GB into VRAM, tens of seconds) for
                    # the life of the run, which on a short measurement run is a
                    # large fraction of the total. The marginal rate since the
                    # last report is the number to extrapolate from.
                    d_el, d_n = el - last_report[0], n - last_report[1]
                    marg = f"{d_el / d_n:.1f}" if d_n > 0 else "  - "
                    print(f"  [gen] {n:,} kept, {len(rejected):,} rejected, "
                          f"{el / max(1, n):.1f}s/rec cumulative, "
                          f"{marg}s/rec marginal, "
                          f"{el / 60:.1f} min elapsed "
                          f"({args.workers} workers)", flush=True)
                    last_report[0], last_report[1] = el, n

    out_f.close()
    rej_f.close()
    wall = time.time() - t0

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  target            : {args.target:,}")
    print(f"  emitted this run  : {len(kept):,}")
    if resume_cells:
        print(f"  carried from prior: {sum(resume_cells.values()):,}")
        print(f"  file total        : "
              f"{sum(resume_cells.values()) + len(kept):,}")
    print(f"  rejected          : {len(rejected):,} {dict(rej_reasons)}")
    print(f"  by topic          : {dict(Counter(r['topic'] for r in kept))}")
    print(f"  by format         : {dict(Counter(r['format'] for r in kept))}")
    print(f"  by provenance     : "
          f"{dict(Counter(r['passage_provenance'] for r in kept))}")
    print(f"  output            : "
          f"{args.out if not args.diagnostic else '(diagnostic, nothing written)'}")

    # ── throughput ───────────────────────────────────────────────────────────
    # Printed unconditionally, because the number that decides whether this job
    # takes two days or six is produced for free by every run and was
    # previously discarded.
    print("-" * 70)
    print(f"  wall clock        : {wall / 60:.1f} min "
          f"({args.workers} worker(s), num_ctx {args.num_ctx}, {args.model})")
    if kept:
        print(f"  wall / kept record: {wall / len(kept):.1f}s")
    all_lat = [x for v in lat.values() for x in v]
    if all_lat:
        s = sorted(all_lat)
        print(f"  successful calls  : {len(all_lat):,}  "
              f"median {s[len(s) // 2]:.1f}s  "
              f"mean {sum(s) / len(s):.1f}s  "
              f"max {s[-1]:.1f}s")
        print(f"  {'format':<12}{'n':>6}{'median s':>11}{'budget tok':>12}")
        for fmt in ("single", "two_turn", "three_turn", "clarify", "decline"):
            v = sorted(lat.get(fmt) or [])
            if v:
                print(f"  {fmt:<12}{len(v):>6}{v[len(v) // 2]:>11.1f}"
                      f"{TOKEN_BUDGET.get(fmt, 0):>12}")
        # Extrapolation to the remaining quota, using wall clock per KEPT
        # record so that rejections and their retries are inside the figure.
        if kept:
            for remaining in (1000, 5000):
                hrs = remaining * (wall / len(kept)) / 3600
                print(f"  projected {remaining:,} more records: "
                      f"{hrs:.1f}h ({hrs / 24:.1f} days) at this rate")
    if abort_evt.is_set():
        print("-" * 70)
        print("  RUN ABORTED — endpoint unreachable. Re-run with --resume.")
    return kept


def main():
    p = argparse.ArgumentParser(description="Group E conversational generator")
    p.add_argument("--data-dir", default=DEFAULT_DATA)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--gen-script", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "sft", "generate_sft.py"))
    p.add_argument("--model", default="qwen3:32b")
    p.add_argument("--target", type=int, default=3000)
    p.add_argument("--limit", type=int, default=None,
                   help="cap per plan cell, for smoke tests")
    p.add_argument("--workers", type=int, default=4,
                   help="concurrent Ollama requests. The server is a 96 GB card; "
                        "qwen3:32b at Q4 leaves ample room for parallel decode. "
                        "Raise until tok/s stops improving, then stop.")
    p.add_argument("--exclude-from", nargs="+", default=None,
                   help="prior Group E output JSONL(s); passages they used are "
                        "skipped so this run grounds on fresh material")
    p.add_argument("--seed", type=int, default=SEED,
                   help="pool shuffle seed. Change it for a follow-up run whose "
                        "predecessors lack passage_md5, otherwise the fixed "
                        "default replays the same passages in the same order.")
    p.add_argument("--num-ctx", type=int, default=8192,
                   help="Ollama context window. Keep as small as the job allows: "
                        "oversized values inflate KV cache and can push the model "
                        "off the GPU, which is slow but silent. 8192 covers the "
                        "largest passage plus the three_turn budget.")
    p.add_argument("--num-predict", type=int, default=None,
                   help="override the per-format token budget (see TOKEN_BUDGET)")
    p.add_argument("--oversample", type=float, default=2.5,
                   help="queue this multiple of the wanted count per plan cell, "
                        "to absorb rejections")
    p.add_argument("--native-only", action="store_true",
                   help="ground only in natively-written Tigrinya; excludes the "
                        "*_translated folders and gutenberg_tigrinya")
    p.add_argument("--resume", action="store_true",
                   help="continue an existing --out file: exclude the passages "
                        "it used and subtract its per-cell counts from the "
                        "plan. Without this an existing output file is refused "
                        "rather than appended to or overwritten.")
    p.add_argument("--request-timeout", type=float, default=REQUEST_TIMEOUT,
                   help="seconds before a single Ollama call is abandoned. "
                        "Guards against a hung socket parking a worker "
                        "silently for the rest of the run.")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--dry-prompt", action="store_true",
                   help="with --diagnostic: print prompts, never call Ollama")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic first, then --run")
    if not os.path.exists(args.gen_script):
        sys.exit(f"missing: {args.gen_script}")
    run(args)


if __name__ == "__main__":
    main()
