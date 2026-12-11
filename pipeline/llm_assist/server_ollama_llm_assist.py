"""
Script 48 (Server/Ollama): LLM Assist Pass via Local Ollama  —  v2
==================================================================
Run ON THE SERVER inside /workspace/llm_assist/.
Calls the local Ollama instance (qwen2.5:32b) via the OpenAI-compatible API.
All data files are expected in the same directory as this script.

Usage:
    python server_ollama_llm_assist.py --limit 20 --workers 2 --batch-size 5
    python server_ollama_llm_assist.py                      # full run
    python server_ollama_llm_assist.py --no-auto-split      # LLM decides every merge
    python server_ollama_llm_assist.py --allow-free-guess   # legacy: free-guess flagged words

Requires:  pip install openai
           Ollama running:  nohup ollama serve > ~/ollama_logs/ollama.log 2>&1 &


WHAT CHANGED IN v2  (and why)
─────────────────────────────
The v1 run produced almost no corrections. Diagnosis against the real
batch file (13,647 chunks / 41,923 flagged words / 33,357 merge
candidates / 3,724 adjacent merges) found five separate causes:

 1. The model answered with the NAME of a decision type ("CORRECTED",
    "UNCORRECTED", "UNMERGE_NEEDED", "CHANGED") instead of the value.
    v1 threw those away.  →  normalize_decision() now maps them.

 2. Invalid positions were silently downgraded to UNCHANGED with no
    second chance.  →  per-position single-item RETRY pass.

 3. 88.4 % of flagged words have an EMPTY candidate list. Asking a
    32B model to free-guess Tigrinya orthography there produces
    unauditable hallucination in a low-resource training corpus. It is
    also why the model looked "conservative" — it was mostly right to
    be.  →  zero-candidate words are now a CONFIRMED_CORRECT / UNCHANGED
    binary decision (--allow-free-guess restores v1 behaviour).

 4. 37.5 % of merge candidates have exactly ONE valid segmentation into
    corpus-frequent words, and the split is verified by exact character
    reconstruction. Those need no model at all.  →  auto-split pass
    resolves them deterministically before any API call, writing an
    audit line per decision to *_auto_split_audit.jsonl.

 5. Candidates are punctuation-stripped but the flagged token is not
    (`ኣወጁ።` with candidate `ኣወጀ`). v1 wrote the bare candidate, so
    apply_llm_assist_resolutions.py silently deleted the sentence
    punctuation of 5,518 tokens.  →  punctuation is re-attached.

Output format is UNCHANGED (same fields, one JSON object per line), the
batch file is opened read-only, and resume-by-chunk_id is preserved.
"""

import json
import re
import sys
import time
import threading
import argparse
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from openai import OpenAI
except ImportError:
    print("[ERROR] openai package not installed. Run:  pip install openai")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths — all files live next to this script on the server
# ---------------------------------------------------------------------------
HERE             = Path(__file__).parent
BATCH_FILE       = HERE / "telegram_s2_llm_assist_batches.jsonl"
RESOLUTIONS_FILE = HERE / "telegram_s2_llm_assist_resolutions.jsonl"
AUDIT_FILE       = HERE / "telegram_s2_auto_split_audit.jsonl"

OLLAMA_BASE_URL    = "http://localhost:11434/v1"
DEFAULT_MODEL      = "qwen2.5:32b"
MAX_TOKENS         = 8192
RETRY_MAX_TOKENS   = 256      # single-item retry needs almost nothing
DEFAULT_BATCH_SIZE = 5
DEFAULT_WORKERS    = 2
CALL_DELAY         = 0.5
RETRY_THRESHOLD    = 2        # >2 invalid decisions in a batch → per-position retry
RETRY_CAP          = 12       # never retry more than this many positions per batch

# Ethiopic punctuation + ASCII punctuation that can cling to a token
PUNCT_CHARS = set("።፣፤፥፦፧፨፠.,!?:;()[]{}\"'«»‘’“”/\\-–—_")

write_lock = threading.Lock()
stats_lock = threading.Lock()

# ---------------------------------------------------------------------------
# System prompt  (few-shot, task-separated, explicit about the value/name trap)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You repair OCR errors in Tigrinya (ትግርኛ) text. You are a careful proof-reader, not a rewriter.

You receive a JSON array of chunks. You return a JSON array of resolutions — one object per
chunk, same order, same chunk_id. Output JSON only: no prose, no markdown, no code fences.

═══════════════════════════════════════════════════════════════════════
THE SINGLE MOST IMPORTANT RULE
═══════════════════════════════════════════════════════════════════════
The "decision" field holds the ANSWER ITSELF — the actual Ge'ez text.
It never holds a description of what you did.

  WRONG:  "decision": "CORRECTED"        WRONG:  "decision": "UNCORRECTED"
  WRONG:  "decision": "FIXED"            WRONG:  "decision": "CHANGED"
  WRONG:  "decision": "UNMERGE_NEEDED"   WRONG:  "decision": "NEEDS_SPLIT"
  RIGHT:  "decision": "መፂእና"            RIGHT:  "decision": "ኣብ ፈለማ ሕታም"

The only non-Ge'ez values ever allowed are the exact keywords listed per task below.

═══════════════════════════════════════════════════════════════════════
TASK 1 — flagged_words  (a token containing a suspicious character)
═══════════════════════════════════════════════════════════════════════
Each item has "word", "position", and "candidates".
Candidates are REAL words verified to exist in this corpus. They are your answer options.

  • candidates is NON-EMPTY → pick the ONE candidate that fits the sentence, and put that
    candidate verbatim in "decision". This is the main job. Read the surrounding text.
    Only if the original word is plainly correct as written, answer "CONFIRMED_CORRECT".
    Only if the sentence is too corrupted to tell, answer "UNCHANGED".

  • candidates is EMPTY → you have exactly two options:
        "CONFIRMED_CORRECT"  the word is fine as written — a loanword, a name, a place,
                             a number, or ordinary Tigrinya that was flagged by mistake
        "UNCHANGED"          it is damaged beyond safe repair
    Do NOT invent a spelling. An invented word poisons the training corpus.

Allowed "decision" values: one of the candidates | "CONFIRMED_CORRECT" | "UNCHANGED"

Example A — pick the candidate that fits:
  input : {"word": "መፄአና", "position": 14, "candidates": ["መፃኢና","መፂእና","መፃእን"]}
  text  : "... ንኽልተ ዕዱማት ገይርና ሒዝናልኩም መፄአና ኣለና።"
  → the sentence is past tense "we have come with", so:
  output: {"position": 14, "decision": "መፂእና", "guessed": false}

Example B — flagged but actually correct (loanword):
  input : {"word": "ጄኖሳይድ", "position": 67, "candidates": ["ጀኖሳይድ","ጂኖሳይድ"]}
  → "ጄኖሳይድ" is the normal spelling of this loanword here; no candidate is better:
  output: {"position": 67, "decision": "CONFIRMED_CORRECT", "guessed": false}

Example C — no candidates, word is a normal word wrongly flagged:
  input : {"word": "ቻይናን", "position": 49, "candidates": []}
  output: {"position": 49, "decision": "CONFIRMED_CORRECT", "guessed": false}

Example D — no candidates, genuinely destroyed by OCR:
  input : {"word": "ፐክክዩክር)", "position": 25, "candidates": []}
  output: {"position": 25, "decision": "UNCHANGED", "guessed": false}

═══════════════════════════════════════════════════════════════════════
TASK 2 — merge_candidates  (several words printed with no space between)
═══════════════════════════════════════════════════════════════════════
Insert spaces. Never add, delete or alter a single character.
Your answer with all spaces removed MUST equal the input word exactly, character for character.
A split therefore ALWAYS contains at least one space. A one-word answer is never a valid split.

Allowed "decision" values: the word with spaces inserted | "NOT_A_MERGE" | "UNCHANGED"

Example E — a real merge:
  input : {"word": "ኣብፈለማሕታም", "position": 0}
  → ኣብ (in) + ፈለማ (first) + ሕታም (edition)
  output: {"position": 0, "decision": "ኣብ ፈለማ ሕታም", "guessed": false}
  check : "ኣብ ፈለማ ሕታም" without spaces = "ኣብፈለማሕታም" = input. Correct.

Example F — long, but one genuine word:
  input : {"word": "ኣስተማቒረዮ", "position": 31}
  output: {"position": 31, "decision": "NOT_A_MERGE", "guessed": false}

Example G — you can see it is merged but cannot place the boundary without
            changing a character (the OCR damaged the seam):
  input : {"word": "ከምእተሰራሰሩ", "position": 12}
  output: {"position": 12, "decision": "UNCHANGED", "guessed": false}

═══════════════════════════════════════════════════════════════════════
TASK 3 — adjacent_merge_candidates  (one word printed with a space inside it)
═══════════════════════════════════════════════════════════════════════
Two neighbouring tokens that may be one word. "would_merge_to" is their plain
concatenation and is already confirmed to be a real corpus word.

Allowed "decision" values: the merged word | "NOT_A_MERGE" | "UNCHANGED"

Example H — really one word:
  input : {"positions": [4,5], "words": ["ከም","ዝነበሩ"], "would_merge_to": "ከምዝነበሩ"}
  output: {"positions": [4,5], "decision": "ከምዝነበሩ", "guessed": false}

Example I — two genuinely separate words that merely happen to concatenate
            into a real word, or a sentence boundary sits between them:
  input : {"positions": [8,9], "words": ["እዩ?","ኣብ"], "would_merge_to": "እዩኣብ"}
  output: {"positions": [8,9], "decision": "NOT_A_MERGE", "guessed": false}

═══════════════════════════════════════════════════════════════════════
OUTPUT SHAPE
═══════════════════════════════════════════════════════════════════════
[
  {
    "chunk_id": "telegram_s2_excl_0",
    "resolutions":                [{"position": 14, "decision": "መፂእና", "guessed": false}],
    "split_resolutions":          [{"position": 0,  "decision": "ኣብ ፈለማ ሕታም", "guessed": false}],
    "adjacent_merge_resolutions": [{"positions": [4,5], "decision": "ከምዝነበሩ", "guessed": false}]
  }
]

• Exactly one entry per input item, in the input order, with the input's own position value.
• A list is [] when the chunk has no items of that type.
• "guessed" is false whenever the answer came from candidates, from would_merge_to, or is a
  keyword. Set it true only for a correction you reasoned out yourself.
• No trailing commas. No commentary. JSON array only.\
"""

# ---------------------------------------------------------------------------
# Domain hints (--domain).  Prepended to SYSTEM_PROMPT and to the retry system
# prompt.  Purpose: stop the model "correcting" specialist vocabulary that is
# rare corpus-wide but correct in its own domain — the exact failure mode that
# makes CONFIRMED_CORRECT under-fire on the Orthodox and Chilot_Laws sources.
# A hint never widens what the model is allowed to output; the allowed-value
# lists in SYSTEM_PROMPT still govern.
# ---------------------------------------------------------------------------
DOMAIN_HINTS = {
    "religious": (
        "DOMAIN: This text is from Ethiopian Orthodox religious books — prayers, psalms, "
        "liturgical and patristic texts. Specialised religious vocabulary such as ፓትሪያርክ, "
        "ቅዱስ, ምስጢር, ምሕረት, ዝማሬ, ዲያቆን, ቅዳሴ, ጸሎት, መልኣኽ is CORRECT AS WRITTEN even when it "
        "looks rare, and so are Ge'ez liturgical forms, saints' names and place names from "
        "scripture. Prefer CONFIRMED_CORRECT over a candidate substitution for this "
        "vocabulary. Archaic spellings in quoted scripture are intentional, not OCR damage."
    ),
    "legal": (
        "DOMAIN: This text is from Ethiopian and Tigrayan legal documents — proclamations, "
        "regulations, court orders and gazette volumes. Legal vocabulary, article and "
        "sub-article numbering, cross-references, dates and cited proclamation numbers are "
        "expected and CORRECT AS WRITTEN. Never alter a digit, an Ethiopic numeral, or an "
        "article number: changing a number changes the law, not a spelling. Formal legal "
        "register and long compound official titles are normal here."
    ),
    "educational": (
        "DOMAIN: This text is from Ethiopian school textbooks — chemistry, biology, physics, "
        "mathematics and civics modules. Technical and scientific terms, transliterated "
        "loanwords, element and unit names, formulae and exercise numbering appear alongside "
        "ordinary Tigrinya and are CORRECT AS WRITTEN. Prefer CONFIRMED_CORRECT for "
        "scientific terminology rather than substituting a more common everyday word."
    ),
    "general": "",
}


def build_system_prompt(domain):
    """SYSTEM_PROMPT with an optional one-paragraph domain hint on the front."""
    hint = DOMAIN_HINTS.get(domain, "")
    return f"{hint}\n\n{SYSTEM_PROMPT}" if hint else SYSTEM_PROMPT


def build_retry_system_prompt(domain):
    hint = DOMAIN_HINTS.get(domain, "")
    return f"{hint}\n\n{RETRY_SYSTEM_PROMPT}" if hint else RETRY_SYSTEM_PROMPT


# Note for chunks that script 52 marked heavily_corrupted (corruption_score >
# --heavy-score). Appended to the user message, not the system prompt, so it
# applies only to the batch that actually contains such a chunk.
HEAVY_CORRUPTION_NOTE = (
    "\n\nNOTE: the chunk(s) listed above with \"heavily_corrupted\": true have a high "
    "proportion of damaged tokens. For those chunks be conservative — prefer UNCHANGED "
    "over a risky guess, and only pick a candidate when the surrounding words clearly "
    "support it. A wrong correction in a badly damaged chunk is worse than no correction."
)

# ---------------------------------------------------------------------------
# Per-position retry prompts (single item, no JSON array, minimal surface)
# ---------------------------------------------------------------------------
RETRY_SYSTEM_PROMPT = """\
You repair OCR errors in Tigrinya. You answer with ONE line and nothing else.
Never explain. Never use markdown. Never answer with a word like CORRECTED or FIXED —
your answer is either the actual Ge'ez text or one of the exact keywords you are offered.\
"""

RETRY_FLAGGED_WITH_CANDS = """\
Tigrinya sentence:
{context}

The word at issue is: {word}
It may be an OCR error. These are the only real words it could be:
{cand_lines}

Which one fits this sentence? Answer with exactly one line:
 • the chosen word, copied exactly, OR
 • CONFIRMED_CORRECT  if {word} is already right, OR
 • UNCHANGED          if you cannot tell.
Answer:\
"""

RETRY_FLAGGED_NO_CANDS = """\
Tigrinya sentence:
{context}

The word at issue is: {word}
There are no known correction candidates for it.

Answer with exactly one line — one of these two keywords only:
 • CONFIRMED_CORRECT  if {word} is a normal, correctly spelled word, name, place or loanword
 • UNCHANGED          if it is OCR damage
Do not write any other text.
Answer:\
"""

RETRY_SPLIT = """\
Tigrinya sentence:
{context}

This token has no spaces and may be several words run together: {word}

Insert spaces only. Do not add, remove or change any character.
Your answer with the spaces removed must be exactly: {word}

Answer with exactly one line:
 • the same characters with spaces inserted (e.g. "ኣብ ፈለማ ሕታም"), OR
 • NOT_A_MERGE  if it is a single genuine word, OR
 • UNCHANGED    if you cannot place the boundaries.
Answer:\
"""

RETRY_ADJACENT = """\
Tigrinya sentence:
{context}

These two neighbouring tokens may be one word split by a stray space:
  "{word_a}"  "{word_b}"
Joined they form: {merged}   (this is a real word in the corpus)

Answer with exactly one line:
 • {merged}      if they are one word here, OR
 • NOT_A_MERGE   if they are two separate words here, OR
 • UNCHANGED     if you cannot tell.
Answer:\
"""

# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def split_affixes(token):
    """('«ኣወጁ።') -> ('«', 'ኣወጁ', '።').  Leading punct, core, trailing punct."""
    i, j = 0, len(token)
    while i < j and token[i] in PUNCT_CHARS:
        i += 1
    while j > i and token[j - 1] in PUNCT_CHARS:
        j -= 1
    return token[:i], token[i:j], token[j:]


def is_geez(text):
    """True if every character is Ethiopic script or a space (and there is at least one char)."""
    if not text or not text.strip():
        return False
    return all(
        "\u1200" <= c <= "\u137f" or   # Ethiopic
        "\u1380" <= c <= "\u139f" or   # Ethiopic Supplement
        "\u2d80" <= c <= "\u2ddf" or   # Ethiopic Extended
        "\uab00" <= c <= "\uab2f" or   # Ethiopic Extended-A
        c == " "
        for c in text
    )


def edit_distance(a, b, cap=4):
    """Levenshtein with early exit. Returns cap+1 if the true distance exceeds cap."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def context_window(text, position, span=12):
    """The sentence neighbourhood of a token index, for the single-item retry prompt."""
    toks = text.split()
    lo = max(0, position - span)
    hi = min(len(toks), position + span + 1)
    out = " ".join(toks[lo:hi])
    if lo > 0:
        out = "... " + out
    if hi < len(toks):
        out = out + " ..."
    return out


# ---------------------------------------------------------------------------
# Corpus vocabulary — built from the batch file's own text, read-only.
# Used ONLY as a soft signal: candidate tie-breaking and merge segmentation.
# ---------------------------------------------------------------------------

class Vocab:
    def __init__(self, chunks, min_freq=20, min_len=2):
        freq = Counter()
        for c in chunks:
            for tok in c.get("text", "").split():
                core = strip_punct(tok)
                if core:
                    freq[core] += 1
        self.freq = freq
        self.trusted = {w for w, n in freq.items() if n >= min_freq and len(w) >= min_len}

    def segmentations(self, word, max_parts=5, limit=3):
        """All ways to cut `word` into >=2 trusted words. Stops after `limit` hits."""
        out = []

        def rec(i, parts):
            if len(out) >= limit or len(parts) > max_parts:
                return
            if i == len(word):
                if len(parts) >= 2:
                    out.append(list(parts))
                return
            for j in range(i + 2, len(word) + 1):
                if word[i:j] in self.trusted:
                    parts.append(word[i:j])
                    rec(j, parts)
                    parts.pop()

        rec(0, [])
        return out


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def load_already_done(path):
    done = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cid = json.loads(line).get("chunk_id")
                if cid:
                    done.add(cid)
            except Exception:
                pass
    return done


def build_user_message(batch, presolved):
    """Only unsolved items are shown to the model; auto-split ones are omitted.

    Chunks that script 52 marked `heavily_corrupted` keep that flag here, and
    the batch gets HEAVY_CORRUPTION_NOTE appended so the caution applies to the
    specific chunks rather than to the whole run.
    """
    slim = []
    any_heavy = False
    for chunk in batch:
        pre = presolved.get(chunk["chunk_id"], {})
        done_splits = pre.get("splits", {})
        done_adj    = pre.get("adjacent", {})
        heavy = bool(chunk.get("heavily_corrupted", False))
        any_heavy = any_heavy or heavy
        slim.append({
            "chunk_id": chunk.get("chunk_id"),
            "heavily_corrupted": heavy,
            "text":     chunk.get("text", ""),
            "flagged_words": [
                {"word": fw["word"], "position": fw["position"],
                 "candidates": fw.get("candidates", [])}
                for fw in chunk.get("flagged_words", [])
            ],
            "merge_candidates": [
                {"word": mc["word"], "position": mc["position"]}
                for mc in chunk.get("merge_candidates", [])
                if mc["position"] not in done_splits
            ],
            "adjacent_merge_candidates": [
                {"positions": amc["positions"], "words": amc.get("words", []),
                 "would_merge_to": amc.get("would_merge_to", "")}
                for amc in chunk.get("adjacent_merge_candidates", [])
                if tuple(amc["positions"]) not in done_adj
            ],
        })
    msg = json.dumps(slim, ensure_ascii=False)
    return msg + HEAVY_CORRUPTION_NOTE if any_heavy else msg


# ---------------------------------------------------------------------------
# IMPROVEMENT 1 — decision normalisation, before validation
# ---------------------------------------------------------------------------

# Things the model says when it means "I changed it" / "I did not change it".
_NAME_UNCHANGED = {
    "UNCORRECTED", "UNCORRECTED_WORD", "UNCHANGED_WORD", "NO_CHANGE", "NOCHANGE",
    "NONE", "NULL", "N/A", "NA", "SKIP", "UNKNOWN", "UNSURE", "AMBIGUOUS",
    "CHANGED", "FIXED", "MODIFIED", "EDITED", "REPAIRED", "REPLACED",
    "UNMERGE_NEEDED", "MERGE_NEEDED", "NEEDS_SPLIT", "SPLIT_NEEDED",
    "SPLIT", "MERGE", "UNMERGE", "TRUE", "FALSE",
}
_NAME_CORRECTED   = {"CORRECTED", "CORRECT", "CORRECTION", "CORRECTED_WORD"}
_NAME_CONFIRMED   = {"CONFIRMED", "CONFIRMED_CORRECT", "ALREADY_CORRECT", "OK", "VALID"}
_NAME_NOT_A_MERGE = {"NOT_A_MERGE", "NOTAMERGE", "NOT_MERGE", "NO_MERGE",
                     "SINGLE_WORD", "ONE_WORD", "NOT_MERGED"}


def normalize_decision(decision, kind, candidates=None, original=None, counters=None):
    """Map the model's known bad habits onto legal values BEFORE validation.

    kind: "flagged" | "split" | "adjacent"

    Returns (decision, state) where state is one of:
      "clean"     the model gave a usable answer
      "recovered" a mangled answer was salvaged into a real value
      "degraded"  the answer carried NO information and became UNCHANGED

    The distinction matters: a "degraded" UNCHANGED is a FAILED position that
    must go to the per-position retry pass, whereas an UNCHANGED the model
    deliberately chose is a real, respected answer. v1 could not tell these
    apart, which is why bogus answers silently became permanent UNCHANGEDs.
    Never raises.
    """
    def bump(key):
        if counters is not None:
            counters[key] += 1

    if not isinstance(decision, str):
        bump("norm:non_string")
        return "UNCHANGED", "degraded"

    d = decision.strip().strip('"').strip("'").strip()
    if not d:
        bump("norm:empty")
        return "UNCHANGED", "degraded"

    # Model sometimes answers "decision: ኣብ ፈለማ ሕታም" or "Answer: ..."
    m = re.match(r"^(?:decision|answer|output|result)\s*[:=]\s*(.+)$", d, re.IGNORECASE)
    if m:
        d = m.group(1).strip().strip('"').strip("'").strip()
        bump("norm:label_prefix")

    upper = re.sub(r"[\s\-]+", "_", d.upper())

    if upper in _NAME_CONFIRMED:
        return ("CONFIRMED_CORRECT" if kind == "flagged" else "NOT_A_MERGE"), "clean"

    if upper in _NAME_NOT_A_MERGE:
        if kind == "flagged":
            bump("norm:not_a_merge_on_flagged")
            return "CONFIRMED_CORRECT", "recovered"
        return "NOT_A_MERGE", "clean"

    if upper in _NAME_CORRECTED:
        # "CORRECTED" carries no information. Recover it only when the answer
        # is forced: exactly one candidate exists.
        if kind == "flagged" and candidates and len(candidates) == 1:
            bump("norm:corrected_to_sole_candidate")
            return candidates[0], "recovered"
        bump("norm:corrected_unrecoverable")
        return "UNCHANGED", "degraded"

    if upper in _NAME_UNCHANGED:
        bump("norm:type_name_to_unchanged")
        return "UNCHANGED", "degraded"

    if upper == "UNCHANGED":
        return "UNCHANGED", "clean"

    # A split answer with no space is not a split. Two sub-cases:
    if kind == "split" and " " not in d:
        if original is not None and d in (original, strip_punct(original)):
            bump("norm:split_echo_to_not_a_merge")   # model echoed the input word
            return "NOT_A_MERGE", "recovered"
        bump("norm:split_single_word_to_unchanged")
        return "UNCHANGED", "degraded"

    # Strip stray markdown/quotes the model wraps around Ge'ez answers
    d = d.strip("*` ").strip()
    # Collapse repeated inner spaces (splits only ever need single spaces)
    d = re.sub(r"\s+", " ", d)
    return d, "clean"


# ---------------------------------------------------------------------------
# IMPROVEMENT 4 — candidate-first selection
# ---------------------------------------------------------------------------

def snap_to_candidate(decision, candidates, vocab=None, counters=None, max_dist=2):
    """If `decision` is a Ge'ez word that is not in `candidates`, snap it to the
    nearest candidate (edit distance <= max_dist). Returns (decision, snapped)."""
    if not candidates or decision in candidates:
        return decision, False
    if not is_geez(decision) or " " in decision:
        return decision, False

    scored = []
    for c in candidates:
        dist = edit_distance(decision, c, cap=max_dist)
        if dist <= max_dist:
            freq = vocab.freq.get(c, 0) if vocab else 0
            scored.append((dist, -freq, c))
    if not scored:
        return decision, False
    scored.sort()
    # A tie on both distance and corpus frequency means the model's word is
    # equally close to two different real words — snapping would be a coin flip.
    if len(scored) > 1 and scored[0][:2] == scored[1][:2]:
        if counters is not None:
            counters["snap:ambiguous_tie"] += 1
        return decision, False
    best = scored[0][2]
    if counters is not None:
        counters["snap:to_candidate"] += 1
    return best, True


# ---------------------------------------------------------------------------
# IMPROVEMENT: punctuation preservation
# ---------------------------------------------------------------------------

def reattach_punct(original_token, replacement):
    """Candidates are punctuation-stripped; the flagged token is not.
    'ኣወጁ።' + 'ኣወጀ'  ->  'ኣወጀ።'   (v1 dropped the '።' for 5,518 tokens)"""
    lead, _core, trail = split_affixes(original_token)
    if not lead and not trail:
        return replacement
    if replacement.startswith(lead) and replacement.endswith(trail) and (lead or trail):
        return replacement
    return f"{lead}{replacement}{trail}"


# ---------------------------------------------------------------------------
# Fallback record
# ---------------------------------------------------------------------------

def _all_unchanged(chunk):
    return {
        "chunk_id": chunk["chunk_id"],
        "resolutions": [
            {"position": fw["position"], "decision": "UNCHANGED", "guessed": False}
            for fw in chunk.get("flagged_words", [])
        ],
        "split_resolutions": [
            {"position": mc["position"], "decision": "UNCHANGED", "guessed": False}
            for mc in chunk.get("merge_candidates", [])
        ],
        "adjacent_merge_resolutions": [
            {"positions": list(amc["positions"]), "decision": "UNCHANGED", "guessed": False}
            for amc in chunk.get("adjacent_merge_candidates", [])
        ],
    }


# ---------------------------------------------------------------------------
# Deterministic pre-resolution (auto-split + punctuation guard)
# ---------------------------------------------------------------------------

def presolve_chunk(chunk, vocab, allow_auto_split, counters, audit_rows):
    """Resolve what can be proved without the model.

    - merge_candidates with exactly ONE segmentation into trusted corpus words
      (reconstruction-exact by construction) -> that split.
    - adjacent_merge_candidates where the first token ends in sentence-final
      punctuation -> NOT_A_MERGE (merging would delete the punctuation mark).
    """
    splits, adjacent = {}, {}
    cid = chunk["chunk_id"]

    if allow_auto_split:
        for mc in chunk.get("merge_candidates", []):
            token = mc["word"]
            lead, core, trail = split_affixes(token)
            if len(core) < 6 or not is_geez(core):
                continue
            segs = vocab.segmentations(core, limit=3)
            if len(segs) != 1:
                continue
            pieces = segs[0]
            decision = f"{lead}{' '.join(pieces)}{trail}"
            # Paranoia: the reconstruction contract must hold exactly.
            if decision.replace(" ", "") != token:
                counters["auto_split:reconstruction_mismatch"] += 1
                continue
            splits[mc["position"]] = decision
            counters["auto_split:resolved"] += 1
            audit_rows.append({
                "chunk_id": cid, "position": mc["position"], "word": token,
                "decision": decision, "pieces": pieces,
                "piece_freq": [vocab.freq.get(p, 0) for p in pieces],
            })

    for amc in chunk.get("adjacent_merge_candidates", []):
        words = amc.get("words", ["", ""])
        if words and words[0] and words[0][-1] in "።፣፤፥፦፧፨.!?":
            adjacent[tuple(amc["positions"])] = "NOT_A_MERGE"
            counters["auto_adj:punct_boundary"] += 1

    return {"splits": splits, "adjacent": adjacent}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_one(item, chunk, pre, vocab, args, counters):
    """Returns (record, warnings, failed_positions).
    failed_positions drives the per-position retry pass."""
    warnings, failed = [], []
    cid = chunk["chunk_id"]

    fw_by_pos  = {fw["position"]: fw for fw in chunk.get("flagged_words", [])}
    mc_by_pos  = {mc["position"]: mc for mc in chunk.get("merge_candidates", [])}
    amc_by_key = {tuple(amc["positions"]): amc
                  for amc in chunk.get("adjacent_merge_candidates", [])}

    # ---------------- flagged words ----------------
    res_out, seen = {}, set()
    for r in item.get("resolutions", []) or []:
        pos = r.get("position")
        if pos not in fw_by_pos:
            continue
        seen.add(pos)
        fw         = fw_by_pos[pos]
        candidates = fw.get("candidates", []) or []
        guessed    = bool(r.get("guessed", False))

        decision, state = normalize_decision(r.get("decision"), "flagged",
                                             candidates=candidates, original=fw["word"],
                                             counters=counters)

        if state == "degraded":
            # The model said nothing usable. Do not accept this as an answer —
            # bank UNCHANGED provisionally and send the position to retry.
            res_out[pos] = {"position": pos, "decision": "UNCHANGED", "guessed": False}
            counters["fw:degraded"] += 1
            failed.append(("flagged", pos))
            warnings.append(f"{cid}: pos {pos}: uninformative answer -> retry")
            continue

        if decision in ("UNCHANGED", "CONFIRMED_CORRECT"):
            res_out[pos] = {"position": pos, "decision": decision, "guessed": False}
            counters["fw:" + decision.lower()] += 1
            continue

        decision, snapped = snap_to_candidate(decision, candidates, vocab, counters)

        if decision in candidates:
            res_out[pos] = {"position": pos,
                            "decision": reattach_punct(fw["word"], decision),
                            "guessed": False}
            counters["fw:corrected"] += 1
            if snapped:
                warnings.append(f"{cid}: pos {pos}: snapped to candidate {decision!r}")
            continue

        # Not a candidate. Only reachable with --allow-free-guess.
        if args.allow_free_guess and guessed and is_geez(decision) \
                and " " not in decision and len(decision) <= 50:
            res_out[pos] = {"position": pos,
                            "decision": reattach_punct(fw["word"], decision),
                            "guessed": True}
            counters["fw:free_guess"] += 1
            continue

        if candidates:
            warnings.append(f"{cid}: pos {pos}: {decision!r:.30} not in candidates -> retry")
            failed.append(("flagged", pos))
        else:
            # No candidates and no legal keyword -> nothing to retry towards
            # except the CONFIRMED/UNCHANGED binary; that is worth one retry.
            warnings.append(f"{cid}: pos {pos}: {decision!r:.30} with no candidates -> retry")
            failed.append(("flagged", pos))
        res_out[pos] = {"position": pos, "decision": "UNCHANGED", "guessed": False}
        counters["fw:invalid"] += 1

    for pos in fw_by_pos:
        if pos not in seen:
            res_out[pos] = {"position": pos, "decision": "UNCHANGED", "guessed": False}
            counters["fw:missing"] += 1
            failed.append(("flagged", pos))

    # ---------------- splits ----------------
    split_out, seen_s = {}, set()
    for pos, decision in pre.get("splits", {}).items():
        split_out[pos] = {"position": pos, "decision": decision, "guessed": False}
        seen_s.add(pos)

    for r in item.get("split_resolutions", []) or []:
        pos = r.get("position")
        if pos not in mc_by_pos or pos in pre.get("splits", {}):
            continue
        seen_s.add(pos)
        original = mc_by_pos[pos]["word"]
        decision, state = normalize_decision(r.get("decision"), "split",
                                             original=original, counters=counters)

        if state == "degraded":
            split_out[pos] = {"position": pos, "decision": "UNCHANGED", "guessed": False}
            counters["sp:degraded"] += 1
            failed.append(("split", pos))
            warnings.append(f"{cid}: split pos {pos}: uninformative answer -> retry")
            continue

        if decision in ("UNCHANGED", "NOT_A_MERGE"):
            split_out[pos] = {"position": pos, "decision": decision, "guessed": False}
            counters["sp:" + decision.lower()] += 1
            continue

        accepted = accept_split(decision, original, vocab)
        if accepted:
            split_out[pos] = {"position": pos, "decision": accepted, "guessed": False}
            counters["sp:split"] += 1
            continue

        warnings.append(f"{cid}: split pos {pos}: reconstruction failed "
                        f"({decision!r:.40} vs {original!r:.20}) -> retry")
        split_out[pos] = {"position": pos, "decision": "UNCHANGED", "guessed": False}
        counters["sp:invalid"] += 1
        failed.append(("split", pos))

    for pos in mc_by_pos:
        if pos not in seen_s:
            split_out[pos] = {"position": pos, "decision": "UNCHANGED", "guessed": False}
            counters["sp:missing"] += 1
            failed.append(("split", pos))

    # ---------------- adjacent merges ----------------
    adj_out, seen_a = {}, set()
    for key, decision in pre.get("adjacent", {}).items():
        adj_out[key] = {"positions": list(key), "decision": decision, "guessed": False}
        seen_a.add(key)

    for r in item.get("adjacent_merge_resolutions", []) or []:
        key = tuple(r.get("positions", []) or [])
        if key not in amc_by_key or key in pre.get("adjacent", {}):
            continue
        seen_a.add(key)
        amc            = amc_by_key[key]
        would_merge_to = amc.get("would_merge_to", "")
        decision, state = normalize_decision(r.get("decision"), "adjacent",
                                             original=would_merge_to, counters=counters)

        if state == "degraded":
            adj_out[key] = {"positions": list(key), "decision": "UNCHANGED", "guessed": False}
            counters["adj:degraded"] += 1
            failed.append(("adjacent", key))
            warnings.append(f"{cid}: adj {key}: uninformative answer -> retry")
            continue

        if decision in ("UNCHANGED", "NOT_A_MERGE"):
            adj_out[key] = {"positions": list(key), "decision": decision, "guessed": False}
            counters["adj:" + decision.lower()] += 1
            continue
        if decision == would_merge_to or strip_punct(decision) == would_merge_to:
            adj_out[key] = {"positions": list(key),
                            "decision": merged_with_punct(amc),
                            "guessed": False}
            counters["adj:merged"] += 1
            continue

        warnings.append(f"{cid}: adj {key}: {decision!r:.30} != would_merge_to -> retry")
        adj_out[key] = {"positions": list(key), "decision": "UNCHANGED", "guessed": False}
        counters["adj:invalid"] += 1
        failed.append(("adjacent", key))

    for key in amc_by_key:
        if key not in seen_a:
            adj_out[key] = {"positions": list(key), "decision": "UNCHANGED", "guessed": False}
            counters["adj:missing"] += 1
            failed.append(("adjacent", key))

    record = {
        "chunk_id": cid,
        "resolutions":                [res_out[p]   for p in sorted(res_out)],
        "split_resolutions":          [split_out[p] for p in sorted(split_out)],
        "adjacent_merge_resolutions": [adj_out[k]   for k in sorted(adj_out)],
    }
    return record, warnings, failed


def accept_split(decision, original, vocab=None, min_piece_freq=5):
    """Return the split to store, or None.

    Contract 1 (hard): removing spaces from the answer must reproduce the
    original token exactly. Punctuation-only slack is repaired, not rejected.

    Contract 2 (soft, corpus evidence): reconstruction alone does not make a
    split CORRECT — "ካርቦንዳይኦክሳይድን" can be cut as "ካርቦ ንዳይኦክሳይድን" and still
    reconstruct perfectly. So at least one piece must be a word the corpus
    actually contains, and at least half the pieces must be attested at all.
    Skipped when no vocabulary is supplied.
    """
    if not isinstance(decision, str) or " " not in decision:
        return None

    joined = decision.replace(" ", "")
    if joined == original:
        result = decision
    else:
        # Model dropped the token's leading/trailing punctuation while splitting.
        lead, core, trail = split_affixes(original)
        if (lead or trail) and joined == core:
            result = f"{lead}{decision}{trail}"
        else:
            return None

    if vocab is not None:
        pieces = [strip_punct(p) for p in result.split() if strip_punct(p)]
        if pieces:
            strong = sum(1 for p in pieces if vocab.freq.get(p, 0) >= min_piece_freq)
            attested = sum(1 for p in pieces if vocab.freq.get(p, 0) > 0)
            if strong == 0 or attested * 2 < len(pieces):
                return None
    return result


def merged_with_punct(amc):
    """Merging ['ደሓን','ዶ?'] must yield 'ደሓንዶ?', not 'ደሓንዶ'."""
    words = amc.get("words", []) or []
    base  = amc.get("would_merge_to", "")
    if len(words) != 2:
        return base
    lead_a, _, _      = split_affixes(words[0])
    _, _, trail_b     = split_affixes(words[1])
    return f"{lead_a}{base}{trail_b}"


# ---------------------------------------------------------------------------
# JSON extraction / repair
# ---------------------------------------------------------------------------

def _repair_json(raw):
    raw = re.sub(r",(\s*[}\]])", r"\1", raw)          # trailing commas
    raw = re.sub(r"//[^\n]*", "", raw)                # // comments
    raw = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    m = re.search(r"\[.*\]", raw, re.DOTALL)          # the array inside prose
    return m.group(0) if m else raw


def parse_model_json(raw_text):
    import ast
    last_error = None
    for candidate in (raw_text, _repair_json(raw_text)):
        try:
            return json.loads(candidate), None
        except Exception as e:
            last_error = e
        try:
            return ast.literal_eval(candidate), None
        except Exception:
            pass
    return None, last_error


def validate_batch_response(raw_text, batch, presolved, vocab, args, counters):
    parsed, err = parse_model_json(raw_text)
    if parsed is None:
        counters["batch:parse_fail"] += 1
        results, failed = [], []
        for c in batch:
            pre = presolved.get(c["chunk_id"], {})
            rec, _w, f = _validate_one({}, c, pre, vocab, args, counters)
            results.append(rec)
            failed.append((c["chunk_id"], f))
        return results, [f"JSON parse failed: {err}"], failed

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        counters["batch:parse_fail"] += 1
        parsed = []

    by_id       = {c["chunk_id"]: c for c in batch}
    item_by_id  = {}
    for it in parsed:
        if isinstance(it, dict) and it.get("chunk_id") in by_id:
            item_by_id[it["chunk_id"]] = it

    results, all_warnings, all_failed = [], [], []
    for chunk in batch:
        cid  = chunk["chunk_id"]
        item = item_by_id.get(cid)
        if item is None:
            all_warnings.append(f"chunk {cid} missing from response")
            counters["batch:chunk_missing"] += 1
            item = {}
        pre = presolved.get(cid, {})
        rec, warns, failed = _validate_one(item, chunk, pre, vocab, args, counters)
        results.append(rec)
        all_warnings.extend(warns)
        if failed:
            all_failed.append((cid, failed))
    return results, all_warnings, all_failed


# ---------------------------------------------------------------------------
# IMPROVEMENT 2 — per-position retry, one item per call, sequential
# ---------------------------------------------------------------------------

def _ask_single(client, model, prompt, domain="general"):
    resp = client.chat.completions.create(
        model=model,
        max_tokens=RETRY_MAX_TOKENS,
        temperature=0,
        messages=[
            {"role": "system", "content": build_retry_system_prompt(domain)},
            {"role": "user",   "content": prompt},
        ],
    )
    text = (resp.choices[0].message.content or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    # first non-empty line only
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def retry_failed_positions(client, model, batch, records, failed_list, vocab, args, counters):
    """Re-ask the model one item at a time. Only upgrades UNCHANGED -> a real answer;
    never downgrades an already-valid decision."""
    rec_by_id   = {r["chunk_id"]: r for r in records}
    chunk_by_id = {c["chunk_id"]: c for c in batch}
    repaired = 0

    for cid, failed in failed_list:
        chunk = chunk_by_id.get(cid)
        rec   = rec_by_id.get(cid)
        if chunk is None or rec is None:
            continue
        text = chunk.get("text", "")

        for kind, key in failed[:RETRY_CAP]:
            try:
                time.sleep(CALL_DELAY)
                if kind == "flagged":
                    fw = next((f for f in chunk.get("flagged_words", [])
                               if f["position"] == key), None)
                    if fw is None:
                        continue
                    cands = fw.get("candidates", []) or []
                    if cands:
                        prompt = RETRY_FLAGGED_WITH_CANDS.format(
                            context=context_window(text, key),
                            word=fw["word"],
                            cand_lines="\n".join(f"  {i}. {c}" for i, c in enumerate(cands, 1)),
                        )
                    else:
                        prompt = RETRY_FLAGGED_NO_CANDS.format(
                            context=context_window(text, key), word=fw["word"])
                    ans, state = normalize_decision(_ask_single(client, model, prompt, args.domain),
                                                    "flagged", candidates=cands,
                                                    original=fw["word"], counters=counters)
                    if state == "degraded":
                        continue          # keep the provisional UNCHANGED
                    if ans == "CONFIRMED_CORRECT":
                        new = {"position": key, "decision": "CONFIRMED_CORRECT", "guessed": False}
                    else:
                        ans, _ = snap_to_candidate(ans, cands, vocab, counters)
                        if ans in cands:
                            new = {"position": key,
                                   "decision": reattach_punct(fw["word"], ans),
                                   "guessed": False}
                        elif args.allow_free_guess and is_geez(ans) and " " not in ans:
                            new = {"position": key,
                                   "decision": reattach_punct(fw["word"], ans),
                                   "guessed": True}
                        else:
                            continue
                    _replace(rec["resolutions"], "position", key, new)
                    counters["retry:flagged_fixed"] += 1
                    repaired += 1

                elif kind == "split":
                    mc = next((m for m in chunk.get("merge_candidates", [])
                               if m["position"] == key), None)
                    if mc is None:
                        continue
                    prompt = RETRY_SPLIT.format(
                        context=context_window(text, key), word=mc["word"])
                    ans, state = normalize_decision(_ask_single(client, model, prompt, args.domain),
                                                    "split", original=mc["word"],
                                                    counters=counters)
                    if state == "degraded":
                        continue
                    if ans == "NOT_A_MERGE":
                        new = {"position": key, "decision": "NOT_A_MERGE", "guessed": False}
                    else:
                        accepted = accept_split(ans, mc["word"], vocab)
                        if not accepted:
                            continue
                        new = {"position": key, "decision": accepted, "guessed": False}
                    _replace(rec["split_resolutions"], "position", key, new)
                    counters["retry:split_fixed"] += 1
                    repaired += 1

                else:  # adjacent
                    amc = next((a for a in chunk.get("adjacent_merge_candidates", [])
                                if tuple(a["positions"]) == key), None)
                    if amc is None:
                        continue
                    words = amc.get("words", ["", ""])
                    prompt = RETRY_ADJACENT.format(
                        context=context_window(text, key[0]),
                        word_a=words[0] if words else "",
                        word_b=words[1] if len(words) > 1 else "",
                        merged=amc.get("would_merge_to", ""),
                    )
                    ans, state = normalize_decision(_ask_single(client, model, prompt, args.domain),
                                                    "adjacent",
                                                    original=amc.get("would_merge_to", ""),
                                                    counters=counters)
                    if state == "degraded":
                        continue
                    if ans == "NOT_A_MERGE":
                        new = {"positions": list(key), "decision": "NOT_A_MERGE", "guessed": False}
                    elif ans == amc.get("would_merge_to", "") or \
                            strip_punct(ans) == amc.get("would_merge_to", ""):
                        new = {"positions": list(key),
                               "decision": merged_with_punct(amc), "guessed": False}
                    else:
                        continue
                    _replace(rec["adjacent_merge_resolutions"], "positions", list(key), new)
                    counters["retry:adjacent_fixed"] += 1
                    repaired += 1

            except Exception as e:
                counters["retry:error"] += 1
                print(f"  [RETRY ERROR] {cid} {kind} {key}: {e}")

    return repaired


def _replace(entries, key_name, key_value, new_entry):
    for i, e in enumerate(entries):
        if e.get(key_name) == key_value:
            entries[i] = new_entry
            return
    entries.append(new_entry)


# ---------------------------------------------------------------------------
# IMPROVEMENT 5 — run-wide progress / ETA
# ---------------------------------------------------------------------------

class RunStats:
    def __init__(self, total_calls):
        self.total_calls = total_calls
        self.calls       = 0
        self.counters    = Counter()
        self.durations   = []
        self.start       = time.time()

    def finish_call(self, duration, batch_counters):
        with stats_lock:
            self.calls += 1
            self.counters.update(batch_counters)
            self.durations.append(duration)
            if len(self.durations) > 20:
                self.durations.pop(0)
            return self.calls

    def eta(self):
        if not self.durations:
            return "?"
        # wall-clock per call across the last <=20 calls, adjusted for workers
        avg = sum(self.durations) / len(self.durations)
        remaining = self.total_calls - self.calls
        secs = remaining * avg / max(1, self.workers)
        h, rem = divmod(int(secs), 3600)
        m, s = divmod(rem, 60)
        return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"

    workers = 1

    def line(self):
        c = self.counters
        return (f"  [{self.calls:,}/{self.total_calls:,}] "
                f"fw: {c['fw:corrected']:,} fixed / {c['fw:confirmed_correct']:,} ok / "
                f"{c['fw:unchanged'] + c['fw:invalid'] + c['fw:missing'] + c['fw:degraded']:,} unchanged | "
                f"split: {c['sp:split']:,} + {c['auto_split:resolved']:,} auto / "
                f"{c['sp:not_a_merge']:,} single | "
                f"adj: {c['adj:merged']:,} merged | "
                f"retry-fixed: {c['retry:flagged_fixed'] + c['retry:split_fixed'] + c['retry:adjacent_fixed']:,} | "
                f"ETA {self.eta()}")


# ---------------------------------------------------------------------------
# Batch worker
# ---------------------------------------------------------------------------

def process_batch(client, batch, out_f, audit_f, model, vocab, args, run):
    t0 = time.time()
    counters   = Counter()
    audit_rows = []
    presolved  = {c["chunk_id"]: presolve_chunk(c, vocab, args.auto_split, counters, audit_rows)
                  for c in batch}

    time.sleep(CALL_DELAY)
    user_msg = build_user_message(batch, presolved)

    results, failed_list = None, []
    for attempt in range(1, args.max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=MAX_TOKENS,
                temperature=0,
                messages=[
                    {"role": "system", "content": build_system_prompt(args.domain)},
                    {"role": "user",   "content": user_msg},
                ],
            )
            raw = (response.choices[0].message.content or "").strip()
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1] if len(parts) > 1 else raw
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            results, warns, failed_list = validate_batch_response(
                raw, batch, presolved, vocab, args, counters)
            if args.verbose:
                for w in warns[:5]:
                    print(f"  [WARN] {w}")
                if len(warns) > 5:
                    print(f"  [WARN] ...{len(warns) - 5} more")
            break
        except Exception as e:
            print(f"  [ERROR] attempt {attempt}/{args.max_retries}: {e}")
            if attempt < args.max_retries:
                time.sleep(10 * attempt)

    if results is None:
        # Every API attempt failed. Emit UNCHANGED for the whole batch so the
        # chunk_ids are still recorded (resume stays consistent) and count the
        # items so the final totals remain honest.
        results = [_all_unchanged(c) for c in batch]
        counters["batch:api_fail"] += 1
        for c in batch:
            counters["fw:missing"]  += len(c.get("flagged_words", []))
            counters["sp:missing"]  += len(c.get("merge_candidates", []))
            counters["adj:missing"] += len(c.get("adjacent_merge_candidates", []))
        failed_list = []

    # ---- per-position retry, only when the batch was substantially broken ----
    n_failed = sum(len(f) for _cid, f in failed_list)
    if failed_list and n_failed > RETRY_THRESHOLD and not args.no_retry:
        counters["retry:batches"] += 1
        try:
            retry_failed_positions(client, model, batch, results,
                                   failed_list, vocab, args, counters)
        except Exception as e:
            print(f"  [RETRY FATAL] {e}")

    with write_lock:
        for res in results:
            out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
        out_f.flush()
        if audit_f and audit_rows:
            for row in audit_rows:
                audit_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            audit_f.flush()

    n = run.finish_call(time.time() - t0, counters)
    if n % args.log_every == 0 or n == run.total_calls:
        print(run.line(), flush=True)
    return len(results)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Ollama LLM-assist pass for telegram_s2 (v2)")
    p.add_argument("--workers",     type=int, default=DEFAULT_WORKERS)
    p.add_argument("--batch-size",  type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--limit",       type=int, default=None, help="Process at most N chunks")
    p.add_argument("--model",       default=DEFAULT_MODEL)
    p.add_argument("--max-retries", type=int, default=3, help="API retries per batch call")
    p.add_argument("--log-every",   type=int, default=5, help="Progress line every N calls")
    p.add_argument("--no-retry",    action="store_true", help="Disable per-position retry pass")
    p.add_argument("--no-auto-split", dest="auto_split", action="store_false",
                   help="Do not deterministically resolve unambiguous merges")
    p.add_argument("--allow-free-guess", action="store_true",
                   help="Let the model invent corrections for words with no candidates (v1 behaviour)")
    p.add_argument("--min-vocab-freq", type=int, default=20,
                   help="Corpus frequency for a word to count as trusted in auto-split")
    p.add_argument("--verbose",     action="store_true", help="Print per-batch warnings")
    # ── v2.1 additions for the 5-source extension ───────────────────────────
    p.add_argument("--domain", default="general", choices=sorted(DOMAIN_HINTS),
                   help="Prepend a domain hint to the system prompt so specialist "
                        "vocabulary is confirmed rather than 'corrected'. "
                        "religious=Orthodox_s2/Orthodox_left_s2, legal=Chilot_Laws, "
                        "educational=Various_s2/Various_left_s2")
    p.add_argument("--batch-file", default=None,
                   help="Override the batch file (needed when running a source "
                        "other than telegram_s2)")
    p.add_argument("--resolutions-file", default=None,
                   help="Override the resolutions output file")
    p.set_defaults(auto_split=True)
    args = p.parse_args()

    # Path overrides — everything still lives next to this script on the server.
    global BATCH_FILE, RESOLUTIONS_FILE, AUDIT_FILE
    if args.batch_file:
        BATCH_FILE = Path(args.batch_file)
        if not BATCH_FILE.is_absolute():
            BATCH_FILE = HERE / args.batch_file
    if args.resolutions_file:
        RESOLUTIONS_FILE = Path(args.resolutions_file)
        if not RESOLUTIONS_FILE.is_absolute():
            RESOLUTIONS_FILE = HERE / args.resolutions_file
    elif args.batch_file:
        # keep the resolutions file beside its batch file and named after it
        RESOLUTIONS_FILE = BATCH_FILE.parent / BATCH_FILE.name.replace(
            "_llm_assist_batches.jsonl", "_llm_assist_resolutions.jsonl")
    if args.batch_file or args.resolutions_file:
        AUDIT_FILE = RESOLUTIONS_FILE.parent / RESOLUTIONS_FILE.name.replace(
            "_llm_assist_resolutions.jsonl", "_auto_split_audit.jsonl")

    if not BATCH_FILE.exists():
        print(f"[ERROR] Batch file not found: {BATCH_FILE}")
        sys.exit(1)

    try:
        client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
        client.models.list()
    except Exception as e:
        print(f"[ERROR] Cannot reach Ollama at {OLLAMA_BASE_URL}: {e}")
        print("Start Ollama first:  nohup ollama serve > ~/ollama_logs/ollama.log 2>&1 &")
        sys.exit(1)

    chunks = load_jsonl(BATCH_FILE)          # read-only, never rewritten
    print(f"Loaded {len(chunks):,} chunks from batch file")

    vocab = Vocab(chunks, min_freq=args.min_vocab_freq)
    print(f"Corpus vocabulary: {len(vocab.freq):,} forms, "
          f"{len(vocab.trusted):,} trusted (freq>={args.min_vocab_freq})")

    already_done = load_already_done(RESOLUTIONS_FILE)
    print(f"{len(already_done):,} already resolved -- skipping")

    todo = [c for c in chunks if c.get("chunk_id") not in already_done]
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        print("Nothing to do.")
        return

    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    print(f"{len(todo):,} chunks  →  {len(batches):,} API calls  "
          f"(workers={args.workers}, batch_size={args.batch_size}, model={args.model})")
    print(f"auto-split={'on' if args.auto_split else 'off'}  "
          f"per-position-retry={'off' if args.no_retry else 'on'}  "
          f"free-guess={'on' if args.allow_free_guess else 'off'}  "
          f"domain={args.domain}")
    n_heavy = sum(1 for c in todo if c.get("heavily_corrupted"))
    if n_heavy:
        print(f"heavily-corrupted chunks getting the conservative note: {n_heavy:,}")
    print()

    run = RunStats(len(batches))
    run.workers = args.workers

    audit_f = open(AUDIT_FILE, "a", encoding="utf-8") if args.auto_split else None
    try:
        with open(RESOLUTIONS_FILE, "a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futures = {
                    ex.submit(process_batch, client, b, out_f, audit_f,
                              args.model, vocab, args, run): b
                    for b in batches
                }
                for fut in as_completed(futures):
                    try:
                        fut.result()
                    except Exception as e:
                        print(f"  [FATAL] {e}")
    finally:
        if audit_f:
            audit_f.close()

    c = run.counters
    fw_unchanged  = c['fw:unchanged'] + c['fw:invalid'] + c['fw:missing'] + c['fw:degraded']
    sp_unchanged  = c['sp:unchanged'] + c['sp:invalid'] + c['sp:missing'] + c['sp:degraded']
    adj_unchanged = c['adj:unchanged'] + c['adj:invalid'] + c['adj:missing'] + c['adj:degraded']
    total_fw  = c['fw:corrected'] + c['fw:confirmed_correct'] + c['fw:free_guess'] + fw_unchanged
    total_sp  = c['sp:split'] + c['auto_split:resolved'] + c['sp:not_a_merge'] + sp_unchanged
    total_adj = c['adj:merged'] + c['adj:not_a_merge'] + c['auto_adj:punct_boundary'] + adj_unchanged

    print("\n" + "=" * 62)
    print(" LLM-assist pass complete")
    print("=" * 62)
    print(f"  API calls              : {run.calls:,}   "
          f"elapsed {int(time.time() - run.start) // 60}m")
    print(f"\n  flagged_words ({total_fw:,})")
    print(f"    corrected from candidates : {c['fw:corrected']:,}")
    print(f"    confirmed already correct : {c['fw:confirmed_correct']:,}")
    print(f"    free guesses              : {c['fw:free_guess']:,}")
    print(f"    left UNCHANGED            : {fw_unchanged:,}")
    print(f"\n  merge_candidates ({total_sp:,})")
    print(f"    auto-split (deterministic): {c['auto_split:resolved']:,}")
    print(f"    split by model            : {c['sp:split']:,}")
    print(f"    NOT_A_MERGE               : {c['sp:not_a_merge']:,}")
    print(f"    left UNCHANGED            : {sp_unchanged:,}")
    print(f"\n  adjacent_merge ({total_adj:,})")
    print(f"    merged                    : {c['adj:merged']:,}")
    print(f"    NOT_A_MERGE               : {c['adj:not_a_merge'] + c['auto_adj:punct_boundary']:,}")
    print(f"    left UNCHANGED            : {adj_unchanged:,}")
    print(f"\n  repairs")
    print(f"    decisions normalised      : {sum(v for k, v in c.items() if k.startswith('norm:')):,}")
    print(f"    snapped to candidate      : {c['snap:to_candidate']:,}")
    print(f"    retry batches / fixed     : {c['retry:batches']:,} / "
          f"{c['retry:flagged_fixed'] + c['retry:split_fixed'] + c['retry:adjacent_fixed']:,}")
    print(f"    JSON parse failures       : {c['batch:parse_fail']:,}")
    print(f"    chunks missing in reply   : {c['batch:chunk_missing']:,}")
    for k in sorted(k for k in c if k.startswith("norm:")):
        print(f"      {k:<40} {c[k]:,}")
    print(f"\n  Output : {RESOLUTIONS_FILE}")
    if args.auto_split:
        print(f"  Audit  : {AUDIT_FILE}")
    print("\nCopy results back to Windows:")
    print(f"  scp -P <port> <user>@<server-ip>:{RESOLUTIONS_FILE} "
          '"F:\\Amharic - Tigrigna Project\\data\\cleaned\\final\\tigrinya\\telegram_s2\\"')


if __name__ == "__main__":
    main()
