"""
generate_sft.py — build the Tigrinya SFT dataset
====================================================
Turns the consolidated Tigrinya corpora into instruction-tuning data in standard
chat-JSONL form for fine-tuning Qwen 3 4B Instruct.

Runs ON THE SERVER (Linux, 96 GB VRAM). Every path is built with os.path.join()
from --data-dir / --env-file / --output-dir; nothing is hardcoded and there are
no drive letters. Originals are opened read-only; all output is new files.

Generation uses a 61-key Gemini pool with automatic backoff, falling back to
Ollama qwen2.5:32b on localhost:11434 when every Gemini key is cooling. The
script never exits because an API is unavailable: work items that cannot be
served are re-enqueued and retried.


═══════════════════════════════════════════════════════════════════════════════
 INVESTIGATION FINDINGS (2026-08-05) — these drove the design; read before
 changing thresholds or group routing
═══════════════════════════════════════════════════════════════════════════════

GROUP A — tigrigna_qa_cleaned.jsonl   7.9 MB, 22,496 records, already `messages`
  Valid 3-message chat records (system/user/assistant). BUT the answers are
  SQuAD-style extractive spans, not conversation:
      assistant words: p5=1  median=2  p95=7  max=30
      86.5 % of answers are under 5 words; 96.9 % are under 10.
  Examples: "እቲ ቀንዲ ህንጻ", "1987". Training a chat model mostly on this teaches
  it to answer in two words. Group A is included, but its share of terse answers
  is capped and a slice is expanded into full-sentence answers. See ADDITION C2.
  The system prompt also carries a nonstandard "<lang:tigrigna>" tag, which is
  normalised to the project's standard system prompts.

GROUP B — "may already be SFT-ready". Measured: ONLY 1 OF 5 ACTUALLY IS.
  mmlu_pro          9.3 MB   5,772 recs — 5,772/5,772 parse into
                    "ሕቶ: … ኣማርጺያታት: A) … " with an `answer` key. Directly
                    convertible to MCQ SFT with a verifiable correct option.
                    No LLM needed. Carries roundtrip_question_score.
  educational      17.1 MB  13,481 recs — plain prose, `text` key. NOT Q&A.
  genocide          9.7 MB  10,871 recs — prose fragments, some garbled
                    ("ፖላንድ ዌስትድ ኢፓልስ +728"). NOT Q&A.
  youtube          16.1 MB   7,606 recs — prose translated from Amharic. NOT Q&A.
  bible             2.4 MB   2,045 recs — NOT Q&A, and MISLABELLED: the folder
                    is Bible_Scripture_synthetic but the content is the QURAN
                    (source field: Translated_Tigrinya_Quran; text mentions
                    ቅዱስ ቁርኣን, መሓመድ, መስጊድ). Flagged in the report; the domain is
                    tagged "religious", not "bible".
  So four of the five Group B files are really Group-C-style raw text and are
  routed through text generation, not passed through. See ADDITION C3.
  Quality signal available: roundtrip_score (median 0.81–0.92; 5–8 % below 0.6).

GROUP C — raw text, 10 sources, all `text` key, Ethiopic ratio 0.93–1.00
  source          MB     recs*    words p5/med/p95
  bbc_tigrinya    56.6   25,001+   59/92/105
  news_tigrinya   26.3    4,730   103/365/1072
  masakhanews      8.0    1,355    97/344/1112     (has headline + category!)
  haddas_ertra    41.7   25,001+   63/91/105
  telegram_s2     18.7   14,786    60/94/108
  good_books      14.4   11,482    68/94/110
  chilot_laws      8.5    6,889    61/94/113       (0.93 eth — OCR noise present)
  orthodox_s2      4.0    3,108    69/94/105
  wurayna_s2       1.9    1,373    51/86/169
  hplt           342.3   25,001+  111/282/1691     (sampled to 30 MB per spec)
  * counted to a 25,000-record cap during profiling

  THE KEY STRUCTURAL FINDING: most chunks are ~92-word FRAGMENTS of a larger
  document, and consecutive records belong to the same document:
      bbc     1,170 docs, median 6 chunks/doc, max 34, 85 % consecutive-same-doc
      chilot     10 docs, median 592 chunks/doc, 100 % consecutive
      hplt    7,635 docs, median 1 chunk/doc, 0 % consecutive
  A 92-word fragment can only support shallow Q&A. Grouping chunks back into
  documents before generating yields real summarisation, CoT and multi-turn
  material. See ADDITION C1.
  masakhanews additionally ships a human `headline` and `category` — free
  gold-standard title-generation pairs with no LLM call. See ADDITION C12.

GROUP D — parallel TSVs, EN<TAB>TI
  english_news  25 MB  34,920 lines but only 26,451 have both fields
                (24 % untranslated — the source folder is English_not_completed)
  wikipedia     71 MB  93,560 lines, 93,559 complete
  openstax      87 MB 121,808 lines, 121,808 complete
  Capped at 20,000 pairs per source as specified. Malformed/one-field rows are
  rejected as `untranslated`, not treated as pairs.


═══════════════════════════════════════════════════════════════════════════════
 CREATIVE ADDITIONS (all fully implemented)
═══════════════════════════════════════════════════════════════════════════════
C1 DOCUMENT RECONSTRUCTION BEFORE GENERATION
   a) Groups consecutive chunks sharing a document key (source URL / url / id)
      into a single passage of up to MAX_DOC_WORDS, preserving file order.
   b) Measured: bbc has median 6 chunks per document and 85 % of consecutive
      records share a document. Generating from isolated 92-word fragments
      produces trivial Q&A and unusable summaries; a reconstructed ~550-word
      article supports genuine summarisation, CoT and follow-up turns — which
      is precisely what the conversational target model needs.
   c) Stable grouping on the metadata key, capped at MAX_DOC_WORDS words and
      MAX_DOC_CHUNKS chunks so a 1,291-chunk legal volume is split into
      workable passages rather than one giant blob.

C2 GROUP A ANSWER-LENGTH REBALANCING
   a) Caps terse (<5-word) Group A records at SHORT_ANSWER_CAP of that group's
      output and sends a sample of the rest through the model with an
      "answer in a complete Tigrinya sentence" instruction.
   b) 86.5 % of Group A answers are under five words. Left unbalanced, the
      single largest ready-made SFT source would teach the model that the
      correct register for any question is a two-word noun phrase. Expansion
      keeps the factual content while restoring conversational form.
   c) Deterministic hash-based selection so re-runs are reproducible; the
      expanded records are tagged task_type="qa_expanded" and remain auditable
      against their originals.

C3 FORMAT AUTO-DETECTION INSTEAD OF TRUSTING GROUP LABELS
   a) Sniffs each file: chat-messages / MCQ-parseable / raw-text, and routes on
      what it finds rather than on the group letter it was filed under.
   b) The brief lists five Group B files as "may already be SFT-ready"; only one
      is. Trusting the label would have emitted 39,003 malformed records.
   c) detect_format() reads the first N records and votes.

C4 METADATA-DRIVEN DIFFICULTY ROUTING
   a) Computes a 0–1 complexity score per passage from length, Ethiopic ratio,
      lexical diversity, digit density and any roundtrip_score, then routes:
      low -> T1/T5 (simple), mid -> T2/T4, high -> T3 CoT and T7 multi-turn.
   b) Chain-of-thought over a garbled OCR fragment produces confident nonsense;
      chilot_laws averages 0.93 Ethiopic ratio and its first record is pure OCR
      noise. Reserving expensive task types for passages that can support them
      raises quality and cuts wasted API calls.
   c) complexity_score(); thresholds COMPLEXITY_LOW / COMPLEXITY_HIGH.

C5 INSTRUCTION PARAPHRASE BANK
   a) 5+ distinct Tigrinya phrasings per task type, chosen by
      hash(chunk_id + task) so the distribution is uniform and reproducible.
   b) A model fine-tuned on one phrasing per task learns the phrasing, not the
      task. Tigrinya has no instruction-tuning corpus to inherit diversity
      from, so it has to be built in deliberately.
   c) INSTRUCTIONS dict; template_id recorded on every record (e.g. "T2c").

C6 RESPONSE-LENGTH CALIBRATION
   a) Requests short / medium / long in equal thirds and verifies the answer
      lands in the requested band, rejecting wild misses.
   b) Teaches length controllability — a user asking "ብሓጺሩ" (briefly) should
      get a brief answer. Also stops the model defaulting to one output length.
   c) LENGTH_BANDS with word ranges injected into the prompt and checked in
      quality_check().

C7 OUTPUT-FORMAT VARIETY
   a) Rotates flowing prose / bullet list / numbered steps.
   b) Real users ask for lists. Without format variety the model produces prose
      for everything.
   c) FORMAT_HINTS, rotated by the same deterministic hash.

C8 AMHARIC-DRIFT VALIDATOR ON GENERATED OUTPUT
   a) Rejects responses whose Amharic-only function-word rate exceeds
      AMHARIC_MAX.
   b) Amharic shares the Ethiopic script, so the specified Ethiopic-ratio filter
      passes Amharic completely. All three generators (Gemini, Qwen, and the
      NLLB text they are reading) drift to Amharic on Tigrinya prompts; measured
      0.78–1.58 % of Group B records are already Amharic-heavy. This is the only
      filter in the pipeline that can see it.
   c) Closed list of ~40 Amharic-only grammatical tokens; language ID only,
      nothing is ever rewritten.

C9 MCQ SELF-CONSISTENCY CHECK
   a) For MMLU records, verifies a generated CoT actually concludes with the
      known-correct option letter; rejects it otherwise.
   b) 5,772 records ship with a verified answer key — a free correctness signal
      that turns unverifiable generation into checkable generation. CoT that
      reasons its way to the wrong answer is worse than no CoT.
   c) Answer letter extracted from the tail of the response and compared to the
      `answer` field.

C10 CROSS-PASSAGE REASONING
   a) Pairs two passages from the same document into one comparative question.
   b) Teaches synthesis across context rather than single-span lookup — the
      weakness Group A would otherwise bake in. Only possible because C1
      reconstructed document membership.
   c) task_type="cross_passage", emitted for high-complexity documents that
      yielded at least two passages.

C11 INSTRUCTION-DUPLICATION SUPPRESSION
    a) Tracks how often each exact user instruction string has been emitted and
       resamples the template once a phrasing exceeds its share.
    b) Prevents a handful of phrasings dominating the dataset even with a
       paraphrase bank, which happens when one task type is far more common.
    c) Counter keyed on the instruction string; MAX_INSTRUCTION_SHARE.

C12 ZERO-COST GOLD TITLE PAIRS
    a) masakhanews ships a human-written `headline` and `category`; these become
       T5 title-generation records with no API call, and category becomes a
       classification task.
    b) Human titles are better supervision than model-generated ones and cost
       nothing. 1,355 free high-quality records.
    c) Emitted during the Group C pass whenever the metadata is present.


═══════════════════════════════════════════════════════════════════════════════
 OUTPUT FILES (all under --output-dir)
═══════════════════════════════════════════════════════════════════════════════
  group_a_tigrigna_qa.jsonl          validated + rebalanced Group A
  group_b_synthetic_existing.jsonl   MCQ conversions + validated Group B
  group_c_generated_qa.jsonl         generated Q&A from raw text
  group_c_generated_cot.jsonl        CoT-tagged subset only
  group_d_translation_pairs.jsonl    EN->TI template pairs
  all_sft_combined.jsonl             everything, shuffled
  sft_generation_report.txt          counts by source / task / model / rejection
  api_errors.log                     timestamped API errors with key index
  rejected_samples.jsonl             every rejected generation with its reason
  {source}_sft_progress.json         per-source resume checkpoint

Record shape:
  {"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant",...}],
   "source":"bbc_tigrinya","task_type":"summarization","template_id":"T2b",
   "has_cot":false,"domain":"news","generated_by":"gemini-2.0-flash",
   "complexity":0.62,"length_band":"medium"}


═══════════════════════════════════════════════════════════════════════════════
 USAGE
═══════════════════════════════════════════════════════════════════════════════
  python scripts/generate_sft.py --data-dir /workspace/tigrinya_data \\
      --env-file /workspace/.env --output-dir /workspace/SFT --test-keys

  python scripts/generate_sft.py --data-dir /workspace/tigrinya_data \\
      --env-file /workspace/.env --output-dir /workspace/SFT \\
      --source group_c --diagnostic

  python scripts/generate_sft.py --data-dir /workspace/tigrinya_data \\
      --env-file /workspace/.env --output-dir /workspace/SFT --source all

  # groups a, b(mcq) and d need no API at all:
  python scripts/generate_sft.py ... --source group_d


API BUDGET — why --per-source-limit defaults to 3000
────────────────────────────────────────────────────
Group C sources differ in size by three orders of magnitude. gutenberg_tigrinya
stores WHOLE BOOKS in one record (median 74,879 words, max 116,984), so after
passage splitting its 80 MB read budget yields roughly 78,000 work items —
against a few thousand for every other source combined. Left uncapped it would
absorb the entire 61-key daily quota (61 x 1,450 = 88,450 requests) on a single
source, and the other 18 would never be reached.

The default of 3000 items per source gives about 57,000 requests across the 19
discovered sources: comfortably inside one day's quota, with every source
represented. Raise it once a full pass has completed, or set 0 for unlimited.

When the cap binds, items are sampled EVENLY across the source rather than
truncated from the front — see cap_work_items(). Truncation would have meant
fine-tuning on the first three books of the Gutenberg collection instead of all
of them.

Server:
  /opt/conda/bin/conda run --no-capture-output -n training python -u \\
      scripts/generate_sft.py --data-dir /workspace/tigrinya_data \\
      --env-file /workspace/.env --output-dir /workspace/SFT --source all
"""

import os
os.environ.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")
import re
import sys
import glob
import json
import time
import random
import hashlib
import argparse
import threading
import unicodedata
from collections import Counter, deque, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# set by main() before any worker thread is spawned
_LOCAL_MODEL = "qwen3:32b"
_BACKEND = "ollama"

# ── FIX 1: thinking-mode suppression ────────────────────────────────────────
# Qwen3 is a hybrid reasoning model with thinking ENABLED by default. Nothing in
# this script handled that, and it accounted for the observed quality collapse
# on every model-generated task while the zero-LLM tasks (no model call) stayed
# clean. Three separate consequences, all from one cause:
#   * num_predict caps TOTAL generated tokens, so reasoning and answer shared one
#     1024-token budget -> answers truncated mid-sentence.
#   * Harder task -> longer reasoning -> less budget left, which is exactly the
#     reported ordering (summarization degrading after 1-2 bullets, multiturn and
#     cross_passage worst).
#   * For summarization/title the raw response was stored verbatim, so a <think>
#     block landed directly in the assistant turn -> "incoherent title".
# The Ethiopic-ratio filter did not catch these because the prompts are in
# Tigrinya, so the model reasons in Tigrinya too and the block passes the check.
_NO_THINK = [True]          # set from --no-think / --think in main()

# `/no_think` is Qwen3's documented soft switch and works on any Ollama version;
# the `think=False` API parameter only exists in newer ollama-python. Both are
# applied, and the API parameter is dropped automatically if unsupported.
_NO_THINK_TOKEN = "/no_think"
_THINK_KWARG_OK = [True]    # flipped off once if the installed client rejects it

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think\b[^>]*>.*\Z", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text):
    """FIX 2 — remove reasoning blocks from any response before it is stored.

    Applied unconditionally to every model response regardless of backend, so a
    future reasoning model cannot leak its scratchpad into the training data the
    way qwen3 did. Also handles the truncated case where the budget ran out
    mid-reasoning and `</think>` never arrived — that leaves an unterminated
    block which would otherwise be stored whole.
    """
    if not text:
        return text
    out = _THINK_BLOCK_RE.sub(" ", text)
    out = _THINK_OPEN_RE.sub(" ", out)      # unterminated block (budget exhausted)
    return re.sub(r"\s+", " ", out).strip()


def extract_reasoning(text):
    """Return the FIRST reasoning block's inner text, or "" if there is none.

    Used for the CoT task so native reasoning can be reused rather than
    discarded when thinking is left enabled (see FIX 6).
    """
    if not text:
        return ""
    m = re.search(r"<think\b[^>]*>(.*?)</think\s*>", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


# ── FIX 3 + 4: per-task generation budget and temperature ───────────────────
# A flat num_predict=1024 was both too small for explanation/multiturn and
# wasteful for title. Temperature is dropped for the structured tasks: these are
# extraction and transformation, not creative writing, and 0.7-0.8 was adding
# format drift with no upside. Generative/conversational tasks keep more warmth.
TASK_GEN_PARAMS = {
    "title":              {"max_tokens": 192,  "temperature": 0.3},
    "summarization":      {"max_tokens": 768,  "temperature": 0.3},
    "explanation":        {"max_tokens": 1024, "temperature": 0.3},
    "qa":                 {"max_tokens": 768,  "temperature": 0.4},
    "cot":                {"max_tokens": 1536, "temperature": 0.4},
    "multiturn":          {"max_tokens": 1280, "temperature": 0.6},
    "cross_passage":      {"max_tokens": 1024, "temperature": 0.4},
    "qa_expanded":        {"max_tokens": 384,  "temperature": 0.4},
}
DEFAULT_GEN_PARAMS = {"max_tokens": 1024, "temperature": 0.5}


def gen_params(task):
    return TASK_GEN_PARAMS.get(task, DEFAULT_GEN_PARAMS)

# ═══════════════════════════════════════════════════════════════════════════
#  constants
# ═══════════════════════════════════════════════════════════════════════════

ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟ⶀ-⷟]")
ETH_PUNCT   = "።፣፤፥፦፧፨፠"

MIN_RESPONSE_WORDS   = 10
MIN_ETHIOPIC_RATIO   = 0.70
AMHARIC_MAX          = 0.05      # ADDITION C8
MAX_DOC_WORDS        = 900       # ADDITION C1
MAX_DOC_CHUNKS       = 10        # ADDITION C1
MIN_PASSAGE_WORDS    = 40
SHORT_ANSWER_CAP     = 0.40      # ADDITION C2
COMPLEXITY_LOW       = 0.35      # ADDITION C4
COMPLEXITY_HIGH      = 0.62      # ADDITION C4
MAX_INSTRUCTION_SHARE = 0.06     # ADDITION C11
HPLT_SAMPLE_BYTES    = 30 * 1024 * 1024
GROUP_D_LIMIT        = 20000

REFUSAL_MARKERS = [
    "i cannot", "i can't", "i'm sorry", "i am sorry", "as an ai",
    "as a language model", "i do not have", "unable to provide",
    "ይቕሬታ፡ ኣይክእልን", "ከም ኤአይ",
]

# ADDITION C8 — Amharic-only grammatical tokens. Deliberately excludes forms
# genuinely shared with Tigrinya (ግን, ማለት, ነገር, ሰብ, ኩሉ). Language ID only;
# nothing is ever rewritten using this list.
# REMOVAL 2026-08-08 (Phase 2c): the NA+BA+RE form was removed from the set
# below. Verified false positive - it is an ordinary Tigrinya postposed
# modifier meaning 'former' ('former Defence Minister', 'former Vice
# President'), not an Amharic word, and it was flagging legitimate Tigrinya
# as drift in every sampled record.
#
# UNRESOLVED - the NA+BA+RA and NA+BA+RU forms that remain in the set are
# literary past tense, concentrated in the gutenberg register, and account
# for ~90% of the remaining drift hits. Retained pending a native-speaker
# ruling; deprioritised in sampling by merge_and_fix_sft.py, not deleted.
AMHARIC_ONLY = {
    "እና", "ነው", "ናቸው", "ናት", "ነበሩ", "አይደለም", "አይደሉም",
    "ይሆናል", "ይችላል", "አላቸው", "አለው", "አላት", "ሆኗል", "ነበረ",
    "እንደ", "እንዲህ", "እንጂ", "ስለሆነ", "ሲሆን", "ሆኖም", "በተጨማሪ",
    "ውስጥ", "ጋር", "ላይ", "በኋላ", "በፊት", "ድረስ",
    "ሌላ", "ሁሉ", "በጣም", "ትልቅ", "አዲስ", "ጊዜ", "ሰዎች", "ሰው",
    "ወይም", "ብቻ", "ደግሞ", "መሆኑን", "አድርጎ", "ይህ", "ያ", "እኔ", "እኛ",
}
# Confirmed as Amharic drift by the project owner (native speaker),
# 2026-08-06, after it appeared opening a generated Tigrinya response and
# was found to be ABSENT from the curated list above — i.e. the list that
# the whole C8 Amharic defence rests on had a real gap. Added by Unicode
# NAME rather than as a literal or an escape, per the technique recorded
# in PROJECT_LOG Part XV Section 84.1.
AMHARIC_ONLY = AMHARIC_ONLY | {
    unicodedata.lookup("ETHIOPIC SYLLABLE THE")
    + unicodedata.lookup("ETHIOPIC SYLLABLE RU"),
}

SYSTEM_PROMPTS = [
    "ሓጋዚ ረዳኢ ኢኻ። ብትግርኛ መልሲ ሃብ።",
    "You are a helpful assistant. Respond in Tigrinya.",
    None,                                    # some records carry no system turn
]

# ── ADDITION C5: instruction paraphrase bank ────────────────────────────────
INSTRUCTIONS = {
    "qa": [
        ("T1a", "ካብዚ ጽሑፍ እዚ ሓደ ሕቶ ሕተተኒ ንዓይ ኸኣ መልሲ ሃበኒ።"),
        ("T1b", "ኣብዚ ዘሎ ሓቅታት መሰረት ብምግባር ሕቶን መልስን ኣዳሉ።"),
        ("T1c", "ኣብዚ ዘሎ ሓቅታት ብሓጺሩ ሃበኒ።"),
        ("T1d", "ካብዚ ዓንቀጽ ሓደ ኣገዳሲ ሕቶ ኣውጺእካ መልሲ ሃበሉ።"),
        ("T1e", "እዚ ጽሑፍ ኣንቢብካ ሓደ ሕቶ ፍጠርን መልስን።"),
    ],
    "summarization": [
        ("T2a", "ነዚ ጽሑፍ እዚ ኣጠቓሊልካ ሃበኒ።"),
        ("T2b", "እዚ ዓንቀጽ እዚ እንታይ ይዛረብ? ብሓጺሩ ግለጽ።"),
        ("T2c", "ናይዚ ጽሑፍ ቀንዲ ነጥብታት ኣቕርብ።"),
        ("T2d", "ብሓጺር ቃላት እዚ ዓንቀጽ ጸሚቕካ ግለጽ።"),
        ("T2e", "ትሕዝቶ ናይዚ ጽሑፍ ብዓጭር ኣቕርበለይ።"),
    ],
    "cot": [
        ("T3a", "ነዚ ሕቶ ስጉምቲ ብስጉምቲ ኣሲብካ መልሲ ሃብ።"),
        ("T3b", "ብዝርዝር ኣገናዚብካ ናብ መደምደምታ በጽሕ።"),
        ("T3c", "ቅድሚ መልሲ ምሃብካ ኣተሓሳስባኻ ኣቕርብ።"),
        ("T3d", "ነዚ ጉዳይ እዚ ብዕምቆት መርሚርካ መልሲ ሃብ።"),
    ],
    "explanation": [
        ("T4a", "ብዛዕባ እዚ ኣርእስቲ ብዝርዝር ግለጸለይ።"),
        ("T4b", "እዚ ጉዳይ እዚ ብሰፊሑ ኣብራህርሃለይ።"),
        ("T4c", "ብዛዕባ እዚ ዝያዳ ሓበሬታ ሃበኒ።"),
        ("T4d", "እዚ እንታይ ማለት ምዃኑ ኣረድኣኒ።"),
    ],
    "title": [
        ("T5a", "ንዚ ጽሑፍ ዝሰማማዕ ኣርእስቲ ሃበኒ።"),
        ("T5b", "ነዚ ዓንቀጽ ሓጺር ኣርእስቲ ጽሓፈሉ።"),
        ("T5c", "እንታይ ኣርእስቲ ይሰማምዖ?"),
    ],
    "multiturn": [
        ("T7a", "ብዛዕባ እዚ ጽሑፍ ክዘራረብ እደሊ።"),
        ("T7b", "ነዚ ኣርእስቲ ብዝርርብ ንርኣዮ።"),
    ],
    "classification": [
        ("T8a", "እዚ ዜና ኣብ ኣየናይ ዓይነት ምድብ ይኣቱ?"),
        ("T8b", "ናይዚ ዓንቀጽ ምድብ እንታይ እዩ?"),
    ],
    "cross_passage": [
        ("T9a", "እዞም ክልተ ክፋላት ኣነጻጺርካ ሓደ ሕቶ መሊስካ ኣቕርብ።"),
        ("T9b", "ካብ ክልቲኡ ክፋላት ተበጊስካ ሓደ ዝተኣሳሰረ መልሲ ሃብ።"),
    ],
    "qa_expanded": [
        ("TAa", "ነዚ ሕቶ ብምሉእ ዓረፍተ ነገር ብትግርኛ መልሲ ሃብ።"),
        ("TAb", "ነዚ ሕቶ ብዝርዝርን ብምሉእ ሓሳብን መልሶ።"),
    ],
}

# ADDITION C6 — length calibration bands
LENGTH_BANDS = [
    ("short",  25,  70,  "ኣብ ውሽጢ 2-3 ዓረፍተ ነገር ጥራይ መልስ።"),
    ("medium", 60, 160,  "ኣብ ውሽጢ ሓደ ሕጡበ ጽሑፍ መልስ።"),
    ("long",  140, 400,  "ብዝርዝርን ብሰፊሑን ኣብ ክልተ ሕጡበ ጽሑፍ መልስ።"),
]

# ADDITION C7 — output format variety
FORMAT_HINTS = [
    ("prose",     ""),
    ("bullets",   "መልስኻ ብነጥብታት (bullet points) ኣቕርብ።"),
    ("numbered",  "መልስኻ ብቑጽሪ ዝተመልከተ ስጉምትታት ኣቕርብ።"),
]

# ── source registry: folder, filename, domain, task mix ─────────────────────
GROUP_A = [("tigrigna_qa", "tigrigna_qa", "tigrigna_qa_cleaned.jsonl", "general")]

# ── Disabled sources ─────────────────────────────────────────────────────────
# Sources withdrawn on provenance or quality grounds. Recorded here with the
# reason rather than deleted, so the decision stays visible, auditable and
# reversible — `--enable-source NAME` puts one back for a single run.
#
# Currently empty. See the tigrigna_qa note below for a withdrawal that was
# proposed, investigated, and then reversed on measurement.
DISABLED_SOURCES = {}

# ── tigrigna_qa: a withdrawal proposed and then REVERSED (2026-08-06) ────────
# Recorded because the reasoning was wrong twice before it was right, and the
# correction matters more than the conclusion.
#
# The source is machine-translated SQuAD v1.1. Review of a 46-record sample
# found translated (rather than transliterated) proper nouns and content about
# Notre Dame football and Beyoncé, and the source was withdrawn wholesale.
#
# THAT SAMPLE WAS THE FIRST 0.9 % OF THE FILE, which is exactly where SQuAD's
# opening two articles sit. Random sampling from the remaining 99 % shows the
# expected SQuAD spread across 400+ Wikipedia articles — Warner Bros archives,
# the Luftwaffe, US city statistics, 17th-century missionaries, Delhi airport.
# General Anglophone world knowledge, not two topics.
#
# A follow-up claim that the damage was "concentrated at the head" was ALSO
# wrong, and was made from 200-record slices. A proper by-decile scan of all
# 22,496 records shows Latin-token contamination is essentially FLAT:
#     decile  1    2    3    4    5    6    7    8    9   10
#     any%   7.7  6.8  6.2  6.4  3.8  7.7  6.0  5.7  4.4  6.6
# File-wide: 1,380 records (6.1 %) contain an untranslated Latin token. There is
# no head to cut, so the proposed positional filter was dropped in favour of the
# uniform content filter below.
#
# TWO DISTINCT PROBLEMS, only one of which is machine-detectable:
#   * Untranslated English left in the text — leaves Latin characters, so
#     LATIN_TOKEN_MAX_Q catches it. 6.1 % of records.
#   * Proper nouns TRANSLATED instead of transliterated (a film title rendered
#     as a Tigrinya phrase) — leaves NO Latin trace whatsoever, so no automatic
#     filter can see it. This is the residual risk of keeping the source, and it
#     is accepted knowingly rather than silently.
#
# Re-enabled at the project owner's direction; the qa_expanded task built on it
# stays disabled on its own (separate) evidence. See PROJECT_LOG Part XV.

# Task types withdrawn independently of their source, so re-enabling a source
# does not silently re-enable a task that failed on its own merits.
DISABLED_TASKS = {
    "qa_expanded": "~1 usable record in 18 on tigrigna_qa; prompt field labels "
                   "leak into the answer and the question is echoed",
}

GROUP_B = [
    ("mmlu_pro",    "MMLU_Pro_synthetic",           "mmlu_pro_training_ready.jsonl",              "academic"),
    ("educational", "Educational_Books_synthetic",  "educational_books_training_ready.jsonl",     "education"),
    ("genocide",    "TigrayGenocide_synthetic",     "tigray_genocide_training_ready.jsonl",       "history"),
    ("youtube",     "YouTube_EthioForum_synthetic", "youtube_ethioforum_training_ready.jsonl",    "commentary"),
    ("scripture",   "Bible_Scripture_synthetic",    "Bible_Scripture_synthetic_training_ready.jsonl", "religious"),
]

# ── CHANGE 1: Group C is DISCOVERED at runtime, not hardcoded ───────────────
# The old hardcoded list held 10 folders and silently missed 9 that exist in the
# tigrinya directory (gutenberg_tigrinya, Orthodox_left_s2, ERIPM, TGHAT,
# InternetArchive_s2, BBC_s2, wikipedia_native, Wikipedia_s2, docx_s2).
# discover_group_c_sources() scans instead, so a folder added later is picked up
# without editing this file. Filenames are never assumed — wikipedia_native's
# file is wikipedia_tigrinya_cleaned.jsonl, which does not match its folder name.

# Folders handled by another group, or known-bad. Substring match on the folder.
DISCOVERY_EXCLUDE_SUBSTR = ["_translated", "_synthetic"]
DISCOVERY_EXCLUDE_EXACT  = {"tigrigna_qa", "glocr"}
DISCOVERY_EXCLUDE_SUFFIX = ["_pretrain.jsonl"]

# Quality gates — a file must clear ALL of these to be included.
DISCOVER_MIN_ETHIOPIC   = 0.75
DISCOVER_MAX_AMHARIC    = 0.06
DISCOVER_MIN_AVG_WORDS  = 15
DISCOVER_SAMPLE_RECORDS = 20
DISCOVER_SMALL_MB       = 3          # under this: read every record
DISCOVER_LARGE_MB       = 100        # over this: proportional sample
DISCOVER_LARGE_CAP      = 80 * 1024 * 1024

# Closed list used ONLY by discovery's amharic_rate metric, exactly as specified.
# REMOVAL 2026-08-08: the NA+BA+RE form was also here. Parallel to AMHARIC_ONLY
# Task 1 removal — confirmed Tigrinya false positive (postposed modifier 'former').
# Leaving it in this gate silently excluded corpora with high 'former official'
# usage from corpus discovery; removing it so those files are re-evaluated.
# REMOVAL 2026-08-09 (Coworker measurement, 4.6M verified-native tokens):
# GE+NE (ግን): 311.6/100k in native — also named in AMHARIC_ONLY comment line 377
# SE+LA (ስለ): 89.2/100k in native — Tigrinya preposition 'about/because of'
# NA+GA+RE (ነገር): 80.4/100k in native — also named in AMHARIC_ONLY comment line 377
# WA+YE+ME (ወይም): 9.6/100k — suspect, retained pending more data
DISCOVERY_AMHARIC_WORDS = {
    "ነው", "ናት", "ይሆናል", "እና", "ወይም", "ሲሆን", "ሆኖም",
}

# Domain inference for discovered folders. Keys are matched case-insensitively
# as substrings of the folder name; first match wins, else "mixed".
DOMAIN_HINTS = [
    ("bbc", "news"), ("news", "news"), ("masakha", "news"), ("haddas", "news"),
    ("tghat", "news"), ("eripm", "news"),
    ("chilot", "legal"), ("law", "legal"),
    ("gutenberg", "literature"), ("book", "literature"),
    ("orthodox", "religious"), ("bible", "religious"), ("quran", "religious"),
    ("wikipedia", "encyclopedic"), ("internetarchive", "encyclopedic"),
    ("hplt", "web"), ("telegram", "mixed"), ("wurayna", "culture"),
    ("docx", "mixed"),
]

# CHANGE 2: per-source task priority. gutenberg is native Tigrinya literature —
# the most valuable comprehension material in the corpus — so it leads with T3
# CoT, then T1 Q&A, then T2 summarization rather than the generic mix.
SOURCE_TASK_PRIORITY = {
    "gutenberg_tigrinya": ["cot", "qa", "summarization"],
}

GROUP_D = [
    ("english_news",   "news"),
    ("wikipedia",      "encyclopedic"),
    ("openstax",       "academic"),
    # Both folders below exist under data/output/ and were being skipped because
    # they were never listed here — the filename was only half the problem.
    ("gutenberg",      "literature"),
    ("open_textbooks", "education"),
]

# T6 translation templates
TRANSLATION_TEMPLATES = [
    ("T6a", "ናብ ትግርኛ ተርጎም፦\n{en}"),
    ("T6b", "Translate to Tigrinya:\n{en}"),
    ("T6c", "How do you say this in Tigrinya?\n{en}"),
    ("T6d", "Translate this {domain} text to Tigrinya:\n{en}"),
    ("T6e", "English: {en}\nTigrinya:"),
]


# ═══════════════════════════════════════════════════════════════════════════
#  text helpers
# ═══════════════════════════════════════════════════════════════════════════

def norm_text(t):
    t = unicodedata.normalize("NFC", t or "")
    t = "".join(c for c in t if c in "\n\t" or ord(c) >= 32)
    return re.sub(r"[ \t]+", " ", t).strip()


def ethiopic_ratio(t):
    ns = len(re.sub(r"\s", "", t or ""))
    return len(ETHIOPIC_RE.findall(t or "")) / ns if ns else 0.0


def amharic_rate(t):
    """ADDITION C8."""
    toks = [w.strip(ETH_PUNCT + ".,!?\"'()[]:;") for w in (t or "").split()]
    toks = [w for w in toks if w]
    if not toks:
        return 0.0
    return sum(1 for w in toks if w in AMHARIC_ONLY) / len(toks)


def stable_hash(*parts):
    return int(hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:8], 16)


def pick(seq, *seed_parts):
    return seq[stable_hash(*seed_parts) % len(seq)]


def complexity_score(text, meta=None):
    """ADDITION C4. 0-1; drives which task types a passage is eligible for."""
    words = text.split()
    n = len(words)
    if n == 0:
        return 0.0
    length_c = min(1.0, n / 400.0)
    diversity = len(set(words)) / n
    eth = ethiopic_ratio(text)
    digits = sum(1 for c in text if c.isdigit())
    digit_pen = min(1.0, digits / max(1, len(text)) * 8)
    score = 0.40 * length_c + 0.25 * diversity + 0.25 * eth - 0.15 * digit_pen
    if meta:
        for k in ("roundtrip_score", "roundtrip_question_score"):
            if meta.get(k):
                try:
                    score = score * (0.6 + 0.4 * float(meta[k]))
                except (TypeError, ValueError):
                    pass
                break
    return max(0.0, min(1.0, score))


# ═══════════════════════════════════════════════════════════════════════════
#  KeyPool  (spec Step 3)
# ═══════════════════════════════════════════════════════════════════════════

class KeyPool:
    DAILY_LIMIT = 1450  # stay under the 1500/day free-tier limit

    def __init__(self, keys):
        self.keys = deque(keys)
        self.lock = threading.Lock()
        self.backoff = {}
        self.daily_count = {}

    def get(self):
        with self.lock:
            now = time.time()
            for _ in range(len(self.keys)):
                key = self.keys[0]
                self.keys.rotate(-1)
                if now < self.backoff.get(key, 0):
                    continue
                if self.daily_count.get(key, 0) >= self.DAILY_LIMIT:
                    continue
                self.daily_count[key] = self.daily_count.get(key, 0) + 1
                return key
            return None

    def report_error(self, key, status_code):
        with self.lock:
            if status_code == 429:
                self.backoff[key] = time.time() + 65
            elif status_code in (401, 403):
                self.backoff[key] = float("inf")
            # 5xx: transient, no backoff

    def next_available_in(self):
        now = time.time()
        times = [max(0, self.backoff.get(k, 0) - now) for k in self.keys
                 if self.daily_count.get(k, 0) < self.DAILY_LIMIT]
        return min(times) if times else None

    def status(self):
        now = time.time()
        active = sum(1 for k in self.keys
                     if now >= self.backoff.get(k, 0)
                     and self.daily_count.get(k, 0) < self.DAILY_LIMIT)
        used = sum(self.daily_count.values())
        return f"{active} keys active · {used} req used today"

    def active_count(self):
        now = time.time()
        return sum(1 for k in self.keys
                   if now >= self.backoff.get(k, 0)
                   and self.daily_count.get(k, 0) < self.DAILY_LIMIT)


ERROR_LOG_LOCK = threading.Lock()
ERROR_LOG_PATH = None


def log_api_error(key, err, status):
    if not ERROR_LOG_PATH:
        return
    idx = hashlib.md5((key or "").encode()).hexdigest()[:6]
    with ERROR_LOG_LOCK:
        with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tkey:{idx}\t"
                    f"status:{status}\t{str(err)[:400]}\n")


def load_keys(env_file):
    try:
        from dotenv import dotenv_values
    except ImportError:
        sys.exit("[ERROR] pip install python-dotenv")
    env = dotenv_values(env_file)
    keys = [env[k] for k in sorted(env) if k.startswith("GEMINI_API_KEY_") and env[k]]
    return keys


def validate_key(key):
    try:
        import google.generativeai as genai
        genai.configure(api_key=key)
        model = genai.GenerativeModel("gemini-2.0-flash")
        model.generate_content(
            "Hi",
            generation_config=genai.types.GenerationConfig(max_output_tokens=5),
            request_options={"timeout": 20},
        )
        return True, ""
    except Exception as e:
        return False, str(e)[:120]


# ═══════════════════════════════════════════════════════════════════════════
#  continuous fallback chain  (spec Step 3)
# ═══════════════════════════════════════════════════════════════════════════

def call_with_fallback(prompt_text, pool, max_gemini_retries=3, task=None):
    """Gemini first, rotating keys; then local backend (_BACKEND / _LOCAL_MODEL);
    then wait and return (None, None) so the caller re-enqueues. Never exits.

    `task` selects the per-task token budget and temperature (FIX 3/4). When
    thinking suppression is active (FIX 1) the Qwen3 soft switch is appended to
    the prompt and, where the client supports it, think=False is passed too.
    """
    gp = gen_params(task)
    local_prompt = prompt_text
    if _NO_THINK[0]:
        local_prompt = f"{prompt_text}\n{_NO_THINK_TOKEN}"

    for _attempt in range(max_gemini_retries):
        key = pool.get() if pool else None
        if key is None:
            break
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            model = genai.GenerativeModel("gemini-2.0-flash")
            resp = model.generate_content(
                prompt_text,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=gp["max_tokens"],
                    temperature=gp["temperature"]),
                request_options={"timeout": 30},
            )
            txt = getattr(resp, "text", None)
            if txt:
                return txt, "gemini-2.0-flash"
            raise RuntimeError("empty response")
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None) or 500
            try:
                code = int(code)
            except (TypeError, ValueError):
                code = 500
            pool.report_error(key, code)
            log_api_error(key, e, code)
            continue

    try:
        if _BACKEND == "vllm":
            import openai
            client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="x")
            kw = {}
            if _NO_THINK[0]:
                # vLLM exposes Qwen3's switch through the chat template
                kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            resp = client.chat.completions.create(
                model=_LOCAL_MODEL,
                messages=[{"role": "user", "content": local_prompt}],
                max_tokens=gp["max_tokens"],
                temperature=gp["temperature"],
                **kw,
            )
            return resp.choices[0].message.content, _LOCAL_MODEL
        else:
            import ollama
            kw = {}
            if _NO_THINK[0] and _THINK_KWARG_OK[0]:
                kw["think"] = False
            try:
                resp = ollama.chat(
                    model=_LOCAL_MODEL,
                    messages=[{"role": "user", "content": local_prompt}],
                    options={"num_predict": gp["max_tokens"],
                             "temperature": gp["temperature"]},
                    **kw,
                )
            except TypeError:
                # Older ollama-python has no think= parameter. Fall back for the
                # rest of the run; the /no_think prompt token still applies.
                if _THINK_KWARG_OK[0]:
                    _THINK_KWARG_OK[0] = False
                    print("[INFO] installed ollama client has no think= parameter; "
                          "relying on the /no_think prompt token only.")
                resp = ollama.chat(
                    model=_LOCAL_MODEL,
                    messages=[{"role": "user", "content": local_prompt}],
                    options={"num_predict": gp["max_tokens"],
                             "temperature": gp["temperature"]},
                )
            return resp["message"]["content"], _LOCAL_MODEL
    except Exception as e:
        wait = (pool.next_available_in() if pool else None) or 30
        print(f"[WARN] {_BACKEND} ({_LOCAL_MODEL}) failed: {e}. "
              f"Waiting {wait:.0f}s ...", flush=True)
        log_api_error(_BACKEND, e, 0)
        time.sleep(min(wait, 60))
        return None, None


# ═══════════════════════════════════════════════════════════════════════════
#  quality filters  (spec Step 6 + C6 + C8 + C9)
# ═══════════════════════════════════════════════════════════════════════════

def quality_check(response, passage, task_type, has_cot, length_band=None,
                  mcq_answer=None):
    """Returns None when the record passes, else a rejection reason string."""
    if not response or not response.strip():
        return "empty"
    r = response.strip()
    if len(r.split()) < MIN_RESPONSE_WORDS:
        return "too_short"
    # Refusal is checked BEFORE the script ratio. An English refusal fails both
    # tests, but "refusal" is the actionable label for the audit log —
    # "low_ethiopic" would hide the fact that the model declined.
    low = r.lower()
    for mk in REFUSAL_MARKERS:
        if mk in low:
            return "refusal"
    er = ethiopic_ratio(r)
    if er < MIN_ETHIOPIC_RATIO:
        return f"low_ethiopic({er:.2f})"
    if amharic_rate(r) > AMHARIC_MAX:                       # ADDITION C8
        return "amharic_drift"
    if passage and r.replace(" ", "") == passage.replace(" ", ""):
        return "copy_of_input"
    if has_cot and ("<think>" not in r or "</think>" not in r):
        return "missing_think_block"
    if length_band:                                          # ADDITION C6
        lo, hi = length_band[1], length_band[2]
        wc = len(re.sub(r"<think>.*?</think>", "", r, flags=re.DOTALL).split())
        if wc < lo * 0.5 or wc > hi * 2.0:
            return f"length_band_miss({wc}!~{lo}-{hi})"
    if mcq_answer:                                           # ADDITION C9
        tail = r[-200:]
        found = re.findall(r"\b([A-J])\b", tail)
        if found and found[-1].upper() != str(mcq_answer).upper():
            return f"mcq_wrong_answer({found[-1]}!={mcq_answer})"
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  record construction
# ═══════════════════════════════════════════════════════════════════════════

INSTR_COUNTS = Counter()
INSTR_LOCK = threading.Lock()
TOTAL_EMITTED = [0]


def choose_instruction(task, seed):
    """ADDITION C5 + C11: paraphrase bank with duplication suppression."""
    bank = INSTRUCTIONS.get(task) or INSTRUCTIONS["qa"]
    tid, text = pick(bank, task, seed)
    with INSTR_LOCK:
        total = max(1, TOTAL_EMITTED[0])
        if INSTR_COUNTS[text] / total > MAX_INSTRUCTION_SHARE and len(bank) > 1:
            alt = sorted(bank, key=lambda b: INSTR_COUNTS[b[1]])[0]
            tid, text = alt
        INSTR_COUNTS[text] += 1
        TOTAL_EMITTED[0] += 1
    return tid, text


def build_record(user, assistant, source, task_type, template_id, domain,
                 has_cot=False, generated_by="template", extra=None, seed=""):
    sys_prompt = pick(SYSTEM_PROMPTS, "sys", source, seed)
    msgs = []
    if sys_prompt:
        msgs.append({"role": "system", "content": sys_prompt})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": assistant})
    rec = {
        "messages": msgs,
        "source": source,
        "task_type": task_type,
        "template_id": template_id,
        "has_cot": bool(has_cot),
        "domain": domain,
        "generated_by": generated_by,
    }
    if extra:
        rec.update(extra)
    return rec


# ═══════════════════════════════════════════════════════════════════════════
#  IO
# ═══════════════════════════════════════════════════════════════════════════

def read_jsonl(path, limit=None, max_bytes=None):
    if not os.path.exists(path):
        return
    read = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                return
            read += len(line.encode("utf-8", "ignore"))
            if max_bytes and read > max_bytes:
                return
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def record_key(rec):
    """Content hash of a chat record, ignoring the system turn and metadata.

    The system prompt is excluded deliberately: `pick(SYSTEM_PROMPTS, ...)` is
    deterministic on the record's seed, so a genuine re-emission always carries
    the same system turn anyway, while excluding it also catches the case where
    the same question/answer pair reaches the writer by two different routes.
    Metadata is excluded so a record is not written twice merely because a
    complexity score or template id differs.
    """
    parts = []
    for msg in rec.get("messages", []):
        if msg.get("role") == "system":
            continue
        norm = re.sub(r"\s+", " ", msg.get("content", "")).strip()
        parts.append(f"{msg.get('role')}\x1f{norm}")
    return hashlib.md5("\x1e".join(parts).encode("utf-8")).hexdigest()


class Writer:
    """Append-mode JSONL writer, thread-safe, with content-level deduplication.

    WHY THIS EXISTS. A test run produced 46 records of which 14 were exact
    duplicates. The source file was not at fault (22,496 records, 22,474 unique
    pairs, and zero duplicates in the slice involved) and neither was the
    generator: two processes had been left running against the same output
    directory, both holding append handles on the same file.

    Checkpointing could not prevent that, because it keys on chunk INDEX within
    a single process's view. This writer keys on CONTENT, and on append it first
    reads back what the file already contains — so re-running, resuming after a
    kill, or two processes racing the same path can no longer produce duplicate
    training records. That property is worth having regardless of what caused
    any individual incident.
    """

    def __init__(self, path, append, dedup=True):
        self.path = path
        self.lock = threading.Lock()
        self.dedup = dedup
        self.seen = set()
        self.n = 0
        self.n_dup = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if dedup and append and os.path.exists(path):
            # Re-read what is already on disk so an append cannot duplicate it.
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            self.seen.add(record_key(json.loads(line)))
                        except Exception:
                            continue
            except OSError:
                pass
        self.f = open(path, "a" if append else "w", encoding="utf-8")

    def write(self, rec):
        """Returns True when written, False when skipped as a duplicate."""
        with self.lock:
            if self.dedup:
                k = record_key(rec)
                if k in self.seen:
                    self.n_dup += 1
                    return False
                self.seen.add(k)
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.n += 1
            if self.n % 200 == 0:
                self.f.flush()
            return True

    def close(self):
        with self.lock:
            self.f.flush()
            self.f.close()


def load_checkpoint(path):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            d["completed_ids"] = set(d.get("completed_ids", []))
            return d
        except Exception:
            pass
    return {"completed_ids": set(), "accepted": 0, "rejected": 0}


def save_checkpoint(path, ck):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"completed_ids": sorted(ck["completed_ids"]),
                   "accepted": ck["accepted"], "rejected": ck["rejected"]}, f)
    os.replace(tmp, path)


REJECT_LOCK = threading.Lock()


def log_rejection(reject_writer, source, chunk_id, task_type, reason, response=""):
    if reject_writer is None:
        return
    reject_writer.write({"source": source, "chunk_id": chunk_id,
                         "task_type": task_type, "reason": reason,
                         "response": (response or "")[:600]})


# ═══════════════════════════════════════════════════════════════════════════
#  ADDITION C3 — format detection
# ═══════════════════════════════════════════════════════════════════════════

def detect_format(path, probe=200):
    """chat | mcq | raw | empty — routes on what the file IS, not its label."""
    chat = mcq = raw = 0
    for rec in read_jsonl(path, limit=probe):
        if isinstance(rec.get("messages"), list) and rec["messages"]:
            chat += 1
            continue
        t = rec.get("text", "")
        if "ሕቶ:" in t and "ኣማርጺያታት:" in t and rec.get("answer"):
            mcq += 1
        elif t:
            raw += 1
    if chat == mcq == raw == 0:
        return "empty"
    return max((("chat", chat), ("mcq", mcq), ("raw", raw)), key=lambda x: x[1])[0]


# ═══════════════════════════════════════════════════════════════════════════
#  CHANGE 1 — runtime discovery of Group C sources
# ═══════════════════════════════════════════════════════════════════════════

def _infer_domain(folder):
    low = folder.lower()
    for key, dom in DOMAIN_HINTS:
        if key in low:
            return dom
    return "mixed"


def _sample_records(path, size_bytes):
    """Records sampled from the beginning, middle and end of the file.

    Reading only the head would judge a file by its front matter — chilot_laws
    opens with pure OCR garbage and gutenberg with title pages — so the sample
    is spread across the file. Small files are read whole; very large ones are
    seek-sampled so a 370 MB book corpus is not streamed to score it."""
    n = DISCOVER_SAMPLE_RECORDS
    small = size_bytes <= DISCOVER_SMALL_MB * 1024 * 1024
    if small:
        return list(read_jsonl(path)), True

    out = []
    try:
        with open(path, "rb") as fb:
            # three probe points: 0 %, 45 %, 88 %
            for frac in (0.0, 0.45, 0.88):
                fb.seek(int(size_bytes * frac))
                if frac > 0:
                    fb.readline()            # discard the partial line
                got = 0
                while got < max(1, n // 3):
                    raw = fb.readline()
                    if not raw:
                        break
                    try:
                        rec = json.loads(raw.decode("utf-8", "replace"))
                    except Exception:
                        continue
                    out.append(rec)
                    got += 1
    except OSError:
        return list(read_jsonl(path, limit=n)), False
    return out, False


def _discovery_amharic_rate(text):
    """Uses the closed list specified for discovery, not the generation-time
    AMHARIC_ONLY set, so the inclusion decision is reproducible from the spec."""
    toks = [w.strip(ETH_PUNCT + ".,!?\"'()[]:;") for w in (text or "").split()]
    toks = [w for w in toks if w]
    if not toks:
        return 0.0
    return sum(1 for w in toks if w in DISCOVERY_AMHARIC_WORDS) / len(toks)


def discover_group_c_sources(tigrinya_dir):
    """Scan every subdirectory of tigrinya_dir. For each .jsonl file found,
    compute quality metrics from sampled records (beginning + middle + end).
    Return only files that pass all quality thresholds.

    Each returned dict:
      name, folder, filename, domain, path, size_mb, ethiopic_ratio,
      amharic_rate, avg_word_count, is_chat_format, max_bytes, include, reason,
      task_priority
    """
    results = []
    if not os.path.isdir(tigrinya_dir):
        return results

    for folder in sorted(os.listdir(tigrinya_dir)):
        fdir = os.path.join(tigrinya_dir, folder)
        if not os.path.isdir(fdir):
            continue

        skip_reason = None
        low = folder.lower()
        if folder in DISCOVERY_EXCLUDE_EXACT:
            skip_reason = ("group_a" if folder == "tigrigna_qa" else "known-bad OCR")
        else:
            for sub in DISCOVERY_EXCLUDE_SUBSTR:
                if sub in low:
                    skip_reason = ("group_d (already translated)" if sub == "_translated"
                                   else "group_b (synthetic)")
                    break

        try:
            names = sorted(os.listdir(fdir))
        except OSError:
            continue

        for fn in names:
            if not fn.endswith(".jsonl"):
                continue
            if any(fn.endswith(sfx) for sfx in DISCOVERY_EXCLUDE_SUFFIX):
                results.append({"name": folder, "folder": folder, "filename": fn,
                                "path": os.path.join(fdir, fn), "size_mb": 0.0,
                                "ethiopic_ratio": 0.0, "amharic_rate": 0.0,
                                "avg_word_count": 0.0, "is_chat_format": False,
                                "domain": _infer_domain(folder), "max_bytes": None,
                                "include": False, "reason": "pre-training format",
                                "task_priority": None})
                continue

            path = os.path.join(fdir, fn)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            size_mb = size / (1024.0 * 1024.0)

            row = {"name": folder, "folder": folder, "filename": fn, "path": path,
                   "size_mb": size_mb, "domain": _infer_domain(folder),
                   "task_priority": SOURCE_TASK_PRIORITY.get(folder),
                   "ethiopic_ratio": 0.0, "amharic_rate": 0.0,
                   "avg_word_count": 0.0, "is_chat_format": False,
                   "include": False, "reason": ""}

            if skip_reason:
                row["reason"] = skip_reason
                results.append(row)
                continue

            recs, read_all = _sample_records(path, size)
            if not recs:
                row["reason"] = "unreadable/empty"
                results.append(row)
                continue

            eths, ams, wcs, chat = [], [], [], 0
            for r in recs:
                if isinstance(r.get("messages"), list) and r["messages"]:
                    chat += 1
                    t = " ".join(m.get("content", "") for m in r["messages"])
                else:
                    t = r.get("text", "")
                if not t:
                    continue
                eths.append(ethiopic_ratio(t))
                ams.append(_discovery_amharic_rate(t))
                wcs.append(len(t.split()))

            if not eths:
                row["reason"] = "no text field"
                results.append(row)
                continue

            row["ethiopic_ratio"] = sum(eths) / len(eths)
            row["amharic_rate"] = sum(ams) / len(ams)
            row["avg_word_count"] = sum(wcs) / len(wcs)
            row["is_chat_format"] = chat > len(recs) / 2

            # read budget: hplt keeps its existing 30 MB cap; anything over
            # DISCOVER_LARGE_MB is capped at 80 MB; small files read whole.
            if folder == "hplt":
                row["max_bytes"] = HPLT_SAMPLE_BYTES
            elif size_mb > DISCOVER_LARGE_MB:
                row["max_bytes"] = DISCOVER_LARGE_CAP
            else:
                row["max_bytes"] = None

            fails = []
            if row["ethiopic_ratio"] < DISCOVER_MIN_ETHIOPIC:
                fails.append(f"ethiopic {row['ethiopic_ratio']:.2f}<{DISCOVER_MIN_ETHIOPIC}")
            if row["amharic_rate"] > DISCOVER_MAX_AMHARIC:
                fails.append(f"amharic {row['amharic_rate']:.3f}>{DISCOVER_MAX_AMHARIC}")
            if row["avg_word_count"] < DISCOVER_MIN_AVG_WORDS:
                fails.append(f"avg_words {row['avg_word_count']:.0f}<{DISCOVER_MIN_AVG_WORDS}")
            if row["is_chat_format"]:
                fails.append("chat format (not raw text)")

            row["include"] = not fails
            row["reason"] = "OK" if not fails else "; ".join(fails)
            results.append(row)

    return results


def print_discovery_table(rows):
    print("\n" + "=" * 104)
    print(" GROUP C AUTO-DISCOVERY")
    print("=" * 104)
    print(f"{'Source folder':<30}{'File':<44}{'MB':>8}{'Eth%':>7}"
          f"{'Amh%':>7}{'Words':>7}  Include?")
    print("-" * 104)
    for r in sorted(rows, key=lambda x: (not x["include"], x["name"].lower())):
        mark = "YES" if r["include"] else "no"
        note = "" if r["include"] else f"  ({r['reason']})"
        print(f"{r['name'][:29]:<30}{r['filename'][:43]:<44}{r['size_mb']:>8.1f}"
              f"{r['ethiopic_ratio'] * 100:>7.1f}{r['amharic_rate'] * 100:>7.2f}"
              f"{r['avg_word_count']:>7.0f}  {mark}{note}")
    inc = [r for r in rows if r["include"]]
    print("-" * 104)
    print(f"{len(inc)} of {len(rows)} .jsonl files included "
          f"({sum(r['size_mb'] for r in inc):,.0f} MB total)")
    caps = [r for r in inc if r["max_bytes"]]
    for r in caps:
        print(f"  read cap: {r['name']} -> {r['max_bytes'] / 1024 / 1024:.0f} MB "
              f"of {r['size_mb']:.0f} MB")
    prio = [r for r in inc if r["task_priority"]]
    for r in prio:
        print(f"  task priority: {r['name']} -> {' > '.join(r['task_priority'])}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
#  ADDITION C1 — document reconstruction
# ═══════════════════════════════════════════════════════════════════════════

def doc_key(rec):
    for k in ("url", "source", "id"):
        v = rec.get(k)
        if v:
            return str(v)
    return "_"


def build_passages(records):
    """Group consecutive chunks of the same document into passages.

    bbc: median 6 chunks/doc, 85 % of consecutive records share a document.
    chilot: 592 chunks/doc, so passages are capped by words AND chunk count."""
    passages = []
    cur, cur_words, cur_key, cur_meta = [], 0, None, None

    def emit_oversized(text, key, meta):
        """A SINGLE chunk can already exceed the cap — hplt contains chunks of
        up to 15,336 words (median 1 chunk per document, so they are never
        split by the accumulator). Left whole they would overflow the
        generation context and produce garbage, so they are cut into
        MAX_DOC_WORDS pieces on word boundaries."""
        words = text.split()
        for i in range(0, len(words), MAX_DOC_WORDS):
            piece = " ".join(words[i:i + MAX_DOC_WORDS])
            if len(piece.split()) >= MIN_PASSAGE_WORDS:
                passages.append({"text": piece, "key": key, "meta": meta,
                                 "n_chunks": 1})

    for rec in records:
        t = norm_text(rec.get("text", ""))
        if not t:
            continue
        k = doc_key(rec)
        w = len(t.split())
        if w > MAX_DOC_WORDS:
            if cur:
                passages.append({"text": " ".join(cur), "key": cur_key,
                                 "meta": cur_meta, "n_chunks": len(cur)})
                cur, cur_words = [], 0
            emit_oversized(t, k, rec)
            continue
        if cur and (k != cur_key or cur_words + w > MAX_DOC_WORDS
                    or len(cur) >= MAX_DOC_CHUNKS):
            passages.append({"text": " ".join(cur), "key": cur_key,
                             "meta": cur_meta, "n_chunks": len(cur)})
            cur, cur_words = [], 0
        if not cur:
            cur_key, cur_meta = k, rec
        cur.append(t)
        cur_words += w
    if cur:
        passages.append({"text": " ".join(cur), "key": cur_key,
                         "meta": cur_meta, "n_chunks": len(cur)})
    return [p for p in passages if len(p["text"].split()) >= MIN_PASSAGE_WORDS]


# ═══════════════════════════════════════════════════════════════════════════
#  prompt construction for generation
# ═══════════════════════════════════════════════════════════════════════════

# ── FIX 5: corpus-derived few-shot bank ─────────────────────────────────────
# In-context examples are the single highest-leverage prompt change for a
# low-resource target language, but hand-authoring Tigrinya examples is barred
# by this project's standing rule (PROJECT_LOG Part XIV Section 71). The
# resolution: build them from the zero-LLM records, which are already verified
# good and are lifted verbatim from the corpus. Nothing is authored — a cloze
# record's context and its gold continuation ARE a demonstration of Tigrinya
# sentence completion, and a crosslingual record IS a demonstration of
# English-in / Tigrinya-out.
#
# The bank is built once per run from the first source's passages and reused,
# so it costs one pass over a few hundred passages and no API calls.
_FEWSHOT = {"cloze": None, "xling": None}


def build_fewshot_bank(passages, source, paths=None, used_ids=None):
    """Populate the few-shot bank from verified zero-LLM output. Idempotent."""
    if _FEWSHOT["cloze"] is None:
        for i, p in enumerate(passages[:200]):
            recs = generate_cloze(p["text"], f"_fewshot:{i}", source, "mixed",
                                  max_per_passage=1)
            if recs:
                r = recs[0]
                ctx = r["messages"][-2]["content"].split("\n\n", 1)[-1]
                _FEWSHOT["cloze"] = (ctx, r["messages"][-1]["content"])
                break
    if _FEWSHOT["xling"] is None and paths is not None:
        try:
            recs = generate_crosslingual(paths, used_ids or set(), limit=1)
            if recs:
                r = recs[0]
                en = r["messages"][-2]["content"].split("\n\n")[0]
                _FEWSHOT["xling"] = (en, r["messages"][-1]["content"])
        except Exception:
            pass


def _fewshot_block(task):
    """One worked example, drawn from corpus text, for the prompts that benefit.

    Only tasks whose output shape a demonstration can actually convey get one.
    Structured-format tasks (cot, multiturn) are driven by their explicit output
    template instead, and adding a mismatched example there hurt more than it
    helped in the earlier design review.
    """
    if task in ("summarization", "explanation", "qa") and _FEWSHOT["cloze"]:
        ctx, gold = _FEWSHOT["cloze"]
        return ("\n\nNote how Tigrinya prose continues naturally in this corpus "
                f"example:\n{ctx} {gold}\n")
    if task == "cross_passage" and _FEWSHOT["xling"]:
        _en, ti = _FEWSHOT["xling"]
        return f"\n\nExample of well-formed Tigrinya output:\n{ti}\n"
    return ""


def make_prompt(task, passage, instruction, band, fmt_hint, domain):
    common = ("ኩሉ መልስኻ ብቋንቋ ትግርኛ ጥራይ ይኹን። ኣምሓርኛ ወይ እንግሊዝኛ ኣይትጠቐም። "
              "ትርጉም ዘለዎ፡ ልክዕን ካብቲ ዝተዋህበ ጽሑፍ ዝወጸን ይኹን።\n")
    common += _fewshot_block(task)          # FIX 5 — corpus-derived example
    length_hint = band[3]
    fmt = ("\n" + fmt_hint[1]) if fmt_hint[1] else ""
    if task == "qa":
        return (f"{common}ካብዚ ዝስዕብ ናይ ትግርኛ ጽሑፍ ሓደ ጠቓሚ ሕቶን ልክዕ መልስን ኣውጽእ።\n"
                f"{length_hint}{fmt}\n\nጽሑፍ:\n{passage}\n\n"
                f"ውጽኢት ኣብዚ ቅርጺ ሃብ:\nሕቶ: <ሕቶ>\nመልሲ: <መልሲ>")
    if task == "summarization":
        return (f"{common}ነዚ ናይ ትግርኛ ጽሑፍ ብትግርኛ ኣጠቓሊልካ ጽሓፍ።\n{length_hint}{fmt}\n\n"
                f"ጽሑፍ:\n{passage}\n\nመጠቓለሊ:")
    if task == "cot":
        # FIX A — the prompt must match the thinking mode. Asking for <think>
        # tags while the /no_think token is also being sent gives the model two
        # contradictory instructions; it obeyed /no_think, produced no block,
        # and quality_check then rejected every CoT record as
        # missing_think_block. Clause 2 and the <think> output marker are
        # therefore included only when thinking is actually enabled. Both
        # variants reuse strings already present in this file; no new Tigrinya
        # is authored (PROJECT_LOG Part XIV Section 71).
        if _NO_THINK[0]:
            return (f"{common}ካብዚ ጽሑፍ ሓደ ዝተሓላለኸ ሕቶ ኣውጺእካ፡ ስጉምቲ ብስጉምቲ ብምምዛን መልሲ ሃብ።\n"
                    f"{fmt}\n\nጽሑፍ:\n{passage}\n\n"
                    f"ውጽኢት ኣብዚ ቅርጺ:\nሕቶ: <ሕቶ>\nመልሲ: <መልሲ>")
        return (f"{common}ካብዚ ጽሑፍ ሓደ ዝተሓላለኸ ሕቶ ኣውጺእካ፡ ስጉምቲ ብስጉምቲ ብምምዛን መልሲ ሃብ።\n"
                f"እቲ ኣተሓሳስባኻ ኣብ <think> </think> ውሽጢ ብትግርኛ ጽሓፎ፡ ድሕሪኡ ናይ መወዳእታ መልሲ ሃብ።\n"
                f"{fmt}\n\nጽሑፍ:\n{passage}\n\n"
                f"ውጽኢት ኣብዚ ቅርጺ:\nሕቶ: <ሕቶ>\nመልሲ: <think>...</think>\n<መልሲ>")
    if task == "explanation":
        return (f"{common}ካብዚ ጽሑፍ ቀንዲ ኣርእስቲ ኣለሊኻ ብዛዕባኡ ብዝርዝር ብትግርኛ ግለጽ።\n"
                f"{length_hint}{fmt}\n\nጽሑፍ:\n{passage}\n\n"
                f"ውጽኢት:\nኣርእስቲ: <ኣርእስቲ>\nመግለጺ: <መግለጺ>")
    if task == "title":
        return (f"{common}ነዚ ጽሑፍ ሓጺርን ዝሰማማዕን ናይ ትግርኛ ኣርእስቲ ሃብ። "
                f"ኣርእስቲ ጥራይ ጽሓፍ።\n\nጽሑፍ:\n{passage}\n\nኣርእስቲ:")
    if task == "multiturn":
        return (f"{common}ካብዚ ጽሑፍ ናይ ክልተ ዙር ዝርርብ ኣዳሉ። ተጠቃማይ ሓደ ሕቶ ይሓትት፡ ረዳኢ ይምልስ፡ "
                f"ተጠቃማይ ተወሳኺ ሕቶ ይሓትት፡ ረዳኢ ድማ ይምልስ። ኩሉ ብትግርኛ።\n{fmt}\n\n"
                f"ጽሑፍ:\n{passage}\n\nውጽኢት ኣብዚ ቅርጺ:\n"
                f"ተጠቃማይ1: <...>\nረዳኢ1: <...>\nተጠቃማይ2: <...>\nረዳኢ2: <...>")
    if task == "cross_passage":
        return (f"{common}እዞም ክልተ ክፋላት ኣነጻጺርካ ሓደ ሕቶን ዝተዋሃሃደ መልስን ብትግርኛ ኣቕርብ።\n"
                f"{length_hint}{fmt}\n\n{passage}\n\n"
                f"ውጽኢት:\nሕቶ: <ሕቶ>\nመልሲ: <መልሲ>")
    if task == "qa_expanded":
        return (f"{common}ነዚ ሕቶ ብምሉእ ዓረፍተ ነገር ብትግርኛ መልሲ ሃብ። እቲ ሓቂ ኣይትቀይሮ።\n\n{passage}\n\nመልሲ:")
    return f"{common}{instruction}\n\n{passage}"


def parse_qa(txt):
    q = re.search(r"ሕቶ\s*[:：]\s*(.+?)(?:\n|መልሲ\s*[:：])", txt, re.DOTALL)
    a = re.search(r"መልሲ\s*[:：]\s*(.+)", txt, re.DOTALL)
    if q and a:
        return q.group(1).strip(), a.group(1).strip()
    return None, None


def parse_multiturn(txt):
    pat = (r"ተጠቃማይ1\s*[:：]\s*(.+?)\s*ረዳኢ1\s*[:：]\s*(.+?)\s*"
           r"ተጠቃማይ2\s*[:：]\s*(.+?)\s*ረዳኢ2\s*[:：]\s*(.+)")
    m = re.search(pat, txt, re.DOTALL)
    return [x.strip() for x in m.groups()] if m else None


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP A
# ═══════════════════════════════════════════════════════════════════════════

def run_group_a(args, paths, pool, stats, writers):
    name, folder, fname, domain = GROUP_A[0]
    if name in DISABLED_SOURCES and name not in (args.enable_source or []):
        print(f"\n=== GROUP A  {name}: DISABLED — {DISABLED_SOURCES[name]}")
        print(f"    re-enable for one run with:  --enable-source {name}")
        stats["disabled"][name] += 1
        return
    path = os.path.join(paths["tigrinya"], folder, fname)
    if not os.path.exists(path):
        print(f"[SKIP] group_a: {path} not found")
        return
    fmt = detect_format(path)
    print(f"\n=== GROUP A  {name}  (detected format: {fmt})")

    w = writers["a"]
    rejects = writers["rej"]
    ck_path = os.path.join(args.output_dir, f"{name}_sft_progress.json")
    ck = load_checkpoint(ck_path) if args.resume else \
        {"completed_ids": set(), "accepted": 0, "rejected": 0}

    short_emitted = total_emitted = 0
    expand_queue = []
    for i, rec in enumerate(read_jsonl(path, limit=args.limit)):
        cid = f"{name}:{i}"
        if cid in ck["completed_ids"]:
            continue
        msgs = rec.get("messages")
        if not msgs:
            stats["rejected"][f"{name}/not_chat"] += 1
            log_rejection(rejects, name, cid, "group_a", "not_chat_format")
            continue
        by_role = {m.get("role"): m.get("content", "") for m in msgs}
        user = norm_text(by_role.get("user", ""))
        asst = norm_text(by_role.get("assistant", ""))
        if not user or not asst:
            stats["rejected"][f"{name}/incomplete"] += 1
            log_rejection(rejects, name, cid, "group_a", "incomplete")
            continue
        if ethiopic_ratio(user) < 0.5:
            stats["rejected"][f"{name}/user_not_tigrinya"] += 1
            log_rejection(rejects, name, cid, "group_a", "user_not_tigrinya")
            continue
        # Untranslated-English filter. Uniform across the file (~6.1 % of
        # records), not positional — see the tigrigna_qa note above.
        if not args.no_latin_filter:
            nq, na = latin_token_count(user), latin_token_count(asst)
            if nq > LATIN_TOKEN_MAX_Q or na > LATIN_TOKEN_MAX_A:
                stats["rejected"][f"{name}/untranslated_english"] += 1
                log_rejection(rejects, name, cid, "group_a",
                              f"untranslated_english(q={nq},a={na})", user)
                continue

        n_words = len(asst.split())
        is_short = n_words < 5
        # ADDITION C2 — cap terse answers, queue the overflow for expansion
        if is_short:
            if total_emitted and short_emitted / max(1, total_emitted) >= SHORT_ANSWER_CAP:
                expand_queue.append((cid, user, asst))
                continue
            short_emitted += 1

        if not args.diagnostic:
            w.write(build_record(user, asst, name, "extractive_qa", "T0",
                                 domain, generated_by="dataset", seed=cid,
                                 extra={"answer_words": n_words}))
        total_emitted += 1
        stats["accepted"][name] += 1
        stats["tasks"]["extractive_qa"] += 1
        ck["completed_ids"].add(cid)
        ck["accepted"] += 1

    print(f"  kept as-is: {total_emitted:,}  (short {short_emitted:,}, "
          f"cap {SHORT_ANSWER_CAP:.0%})")
    print(f"  queued for sentence expansion (ADDITION C2): {len(expand_queue):,}")

    n_exp = 0
    if ("qa_expanded" in DISABLED_TASKS
            and "qa_expanded" not in (args.enable_task or [])):
        if expand_queue:
            print(f"  qa_expanded DISABLED — {DISABLED_TASKS['qa_expanded']}")
            print(f"    {len(expand_queue):,} queued records will be emitted as-is "
                  f"instead of expanded")
        expand_queue_disabled = True
    else:
        expand_queue_disabled = False

    if expand_queue and not expand_queue_disabled \
            and not args.diagnostic and not args.no_api:
        n_exp = min(len(expand_queue), args.expand_limit)
        chosen = expand_queue[:n_exp]
        print(f"  expanding {n_exp:,} via API ...")

        def expand_one(item):
            cid, user, asst = item
            tid, instr = choose_instruction("qa_expanded", cid)
            band = pick(LENGTH_BANDS, "band", cid)
            prompt = make_prompt("qa_expanded",
                                 f"ሕቶ: {user}\nሓጺር መልሲ: {asst}",
                                 instr, band, ("prose", ""), domain)
            resp, model = call_with_fallback(prompt, pool, task="qa_expanded")
            if resp is None:
                return None
            resp = norm_text(strip_reasoning(resp))          # FIX 2
            reason = quality_check(resp, None, "qa_expanded", False, band)
            if reason:
                return ("REJ", cid, reason, resp)
            return ("OK", build_record(
                f"{instr}\n\n{user}", resp, name, "qa_expanded", tid, domain,
                generated_by=model, seed=cid,
                extra={"complexity": 0.3, "length_band": band[0],
                       "original_answer": asst}), cid)

        run_parallel(chosen, expand_one, args, pool, name, w, rejects, stats,
                     ck, ck_path, domain)

    # Anything the expander could not reach is emitted AS-IS rather than lost.
    # The cap is a balancing device, not a reason to discard 17k real Q&A pairs:
    # with --no-api or a low --expand-limit the queue is far larger than the
    # expansion budget (measured 17,361 queued vs a 4,000 default budget), and
    # silently dropping the remainder would throw away three quarters of the
    # single largest ready-made SFT source.
    leftover = expand_queue[n_exp:]
    if leftover and not args.diagnostic:
        for cid, user, asst in leftover:
            if cid in ck["completed_ids"]:
                continue
            w.write(build_record(user, asst, name, "extractive_qa", "T0", domain,
                                 generated_by="dataset", seed=cid,
                                 extra={"answer_words": len(asst.split()),
                                        "short_answer_overflow": True}))
            stats["accepted"][name] += 1
            stats["tasks"]["extractive_qa"] += 1
            ck["completed_ids"].add(cid)
            ck["accepted"] += 1
        print(f"  emitted {len(leftover):,} unexpanded records as-is "
              f"(tagged short_answer_overflow) — nothing discarded")

    if not args.diagnostic:
        save_checkpoint(ck_path, ck)


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP B
# ═══════════════════════════════════════════════════════════════════════════

MCQ_INSTRUCTIONS = [
    ("T8c", "ነዚ ናይ ምርጫ ሕቶ ትኽክለኛ መልሲ ምረጽ።"),
    ("T8d", "ካብዞም ኣማራጺታት እቲ ቅኑዕ መልሲ ኣየናይ እዩ?"),
    ("T8e", "ነዚ ሕቶ መሊስካ እቲ ዝመረጽካዮ ፊደል ግለጽ።"),
]


def parse_mcq(text):
    q = re.search(r"ሕቶ\s*[:：]\s*(.+?)\n\s*ኣማርጺያታት\s*[:：]", text, re.DOTALL)
    opts = re.search(r"ኣማርጺያታት\s*[:：]\s*(.+?)(?:\n\s*ቅኑዕ መልሲ|$)", text, re.DOTALL)
    if not q or not opts:
        return None, None
    return q.group(1).strip(), opts.group(1).strip()


def run_group_b(args, paths, pool, stats, writers):
    w = writers["b"]
    rejects = writers["rej"]
    raw_sources = []
    for name, folder, fname, domain in GROUP_B:
        path = os.path.join(paths["tigrinya"], folder, fname)
        if not os.path.exists(path):
            print(f"[SKIP] group_b {name}: not found")
            continue
        fmt = detect_format(path)          # ADDITION C3
        print(f"\n=== GROUP B  {name}  (detected: {fmt}, domain={domain})")
        if name == "scripture":
            print("  [NOTE] folder is Bible_Scripture_synthetic but the content is "
                  "the QURAN (source: Translated_Tigrinya_Quran). Tagged domain="
                  "'religious', not 'bible'.")
        if fmt == "chat":
            for i, rec in enumerate(read_jsonl(path, limit=args.limit)):
                by = {m.get("role"): m.get("content", "") for m in rec.get("messages", [])}
                u, a = norm_text(by.get("user", "")), norm_text(by.get("assistant", ""))
                if not u or not a:
                    continue
                if not args.diagnostic:
                    w.write(build_record(u, a, name, "existing_chat", "T0",
                                         domain, generated_by="dataset", seed=f"{name}:{i}"))
                stats["accepted"][name] += 1
        elif fmt == "mcq":
            n = 0
            for i, rec in enumerate(read_jsonl(path, limit=args.limit)):
                cid = f"{name}:{i}"
                q, opts = parse_mcq(rec.get("text", ""))
                ans = rec.get("answer")
                if not q or not opts or not ans:
                    stats["rejected"][f"{name}/mcq_unparsed"] += 1
                    log_rejection(rejects, name, cid, "mcq", "unparsed")
                    continue
                tid, instr = choose_instruction("classification", cid)
                tid, instr = pick(MCQ_INSTRUCTIONS, "mcq", cid)
                user = f"{instr}\n\n{q}\n\nኣማራጺታት:\n{opts}"
                assistant = f"ቅኑዕ መልሲ: {ans}"
                if not args.diagnostic:
                    _extra = {"mcq_answer": ans, "category": rec.get("category", "")}
                    _rqs = rec.get("roundtrip_question_score")
                    if _rqs is not None:
                        _extra["roundtrip_question_score"] = _rqs
                    w.write(build_record(user, assistant, name, "mcq", tid, domain,
                                         generated_by="template", seed=cid,
                                         extra=_extra))
                stats["accepted"][name] += 1
                stats["tasks"]["mcq"] += 1
                n += 1
            print(f"  converted {n:,} MCQ records (no API needed)")
        else:
            # raw text — route through the Group C generator
            raw_sources.append((name, folder, fname, domain))
            print("  raw text -> routed to the Group C generation path "
                  "(ADDITION C3: the group label said SFT-ready, the data says otherwise)")
    return raw_sources


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP C — generation
# ═══════════════════════════════════════════════════════════════════════════

def choose_task(complexity, domain, seed, task_priority=None):
    """ADDITION C4 — difficulty-stratified routing.

    CHANGE 2: `task_priority` lets a source override the generic mix. It is
    weighted, not absolute — the first listed task is drawn ~3x as often as the
    third — so gutenberg leads with CoT comprehension while still producing
    some Q&A and summarization. Low-complexity passages ignore the priority,
    because CoT over a title page is worthless whatever the source."""
    if task_priority and complexity >= COMPLEXITY_LOW:
        weighted = []
        for i, t in enumerate(task_priority):
            weighted.extend([t] * max(1, len(task_priority) - i))
        return pick(weighted, "task", seed)
    if complexity >= COMPLEXITY_HIGH:
        pool_ = ["cot", "multiturn", "summarization", "explanation", "qa"]
    elif complexity >= COMPLEXITY_LOW:
        pool_ = ["summarization", "explanation", "qa", "title"]
    else:
        pool_ = ["qa", "title"]
    if domain == "legal" and complexity >= COMPLEXITY_HIGH:
        pool_ = ["cot", "explanation", "summarization"]
    if domain == "news":
        pool_ = pool_ + ["title"]
    return pick(pool_, "task", seed)


CROSS_BUDGET_SHARE = 0.10   # share of a capped budget reserved for C10 items


def _stride_sample(items, n):
    """Evenly spaced subsample, order preserved, fully deterministic."""
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    step = len(items) / float(n)
    return [items[min(len(items) - 1, int(i * step))] for i in range(n)]


def cap_work_items(work, limit):
    """Apply --per-source-limit by EVEN SAMPLING, not head truncation.

    `work[:limit]` was the obvious implementation and the wrong one. Passages
    are emitted in file order, so on a large source the head is one corner of
    the corpus: gutenberg yields ~78,000 passages from hundreds of books, and
    the first 3,000 of those are roughly the first three books. The model would
    be fine-tuned on three books instead of the whole literature collection.
    Striding across the full list keeps the same budget while covering every
    document.

    Cross-passage (C10) items are appended after the regular ones, so plain
    truncation would also delete all of them on any source large enough for the
    cap to bind. They are sampled separately against a reserved share of the
    budget so the task type survives.
    """
    if limit <= 0 or len(work) <= limit:
        return work
    cross = [w for w in work if w.get("task") == "cross_passage"]
    plain = [w for w in work if w.get("task") != "cross_passage"]
    n_cross = min(len(cross), max(1, int(limit * CROSS_BUDGET_SHARE))) if cross else 0
    kept_cross = _stride_sample(cross, n_cross)
    kept_plain = _stride_sample(plain, limit - len(kept_cross))
    return kept_plain + kept_cross


def run_parallel(items, worker, args, pool, source, writer, rejects, stats,
                 ck, ck_path, domain, cot_writer=None):
    """ThreadPoolExecutor with re-enqueue on (None, None) — spec Step 3."""
    n_workers = args.workers
    t0 = time.time()
    done = 0
    pending = list(items)
    rounds = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        while pending and rounds < args.max_rounds:
            rounds += 1
            futures = {ex.submit(worker, it): it for it in pending}
            pending = []
            for f in as_completed(futures):
                try:
                    res = f.result()
                except Exception as e:
                    log_api_error("worker", e, 0)
                    pending.append(futures[f])
                    continue
                done += 1
                if res is None:
                    pending.append(futures[f])       # re-enqueue: zero data loss
                    continue
                if res[0] == "REJ":
                    _, cid, reason, resp = res
                    stats["rejected"][f"{source}/{reason.split('(')[0]}"] += 1
                    log_rejection(rejects, source, cid, "gen", reason, resp)
                    ck["rejected"] += 1
                    ck["completed_ids"].add(cid)
                    continue
                _, rec, cid = res
                writer.write(rec)
                if cot_writer is not None and rec.get("has_cot"):
                    cot_writer.write(rec)
                stats["accepted"][source] += 1
                stats["tasks"][rec["task_type"]] += 1
                stats["models"][rec["generated_by"]] += 1
                ck["accepted"] += 1
                ck["completed_ids"].add(cid)

                if ck["accepted"] % 100 == 0:
                    el = time.time() - t0
                    rate = done / max(el, 1e-6)
                    remain = (len(pending) + len(futures) - done) / max(rate, 1e-6)
                    print(f"  [{source}] {done}/{len(items)} | accepted "
                          f"{ck['accepted']} rejected {ck['rejected']} | pool: "
                          f"{pool.status() if pool else 'no-api'} | "
                          f"ETA ~{max(0, remain) / 60:.0f}m", flush=True)
                    save_checkpoint(ck_path, ck)
            if pending:
                print(f"  [{source}] re-enqueuing {len(pending)} items "
                      f"(round {rounds}) …", flush=True)
                time.sleep(5)
    if pending:
        print(f"  [{source}] WARNING: {len(pending)} items unprocessed after "
              f"{args.max_rounds} rounds; they stay out of the checkpoint and "
              f"will be retried on the next run.")


# ═══════════════════════════════════════════════════════════════════════════
#  ZERO-LLM TASK GENERATORS  (T_CLOZE / T_REORDER / T_CROSSLINGUAL /
#  T_HEADLINE2BODY) — template-only, no model call on any path
# ═══════════════════════════════════════════════════════════════════════════
#
# Ethiopic punctuation is resolved through unicodedata.lookup() by Unicode NAME
# rather than written as a literal character or a hex escape. Per the project's
# standing rule (PROJECT_LOG Part XIV Section 71, reconfirmed Part XV Section
# 79.6), Ethiopic text must never be hand-typed into code — including escapes,
# which have been wrong at the same rate as literals. Name lookup removes the
# failure mode entirely: it cannot silently resolve to a visually-similar
# character, and it fails loudly at import if a name is wrong.
#
# The three characters below were verified against real corpus text before use:
# in a 3,000-chunk BBC Tigrinya sample, FULL STOP occurs 15,051 times (the
# sentence terminator) while COMMA and SEMICOLON occur 799 and 812 times (the
# internal pauses this design depends on).
ETH_FULL_STOP = unicodedata.lookup("ETHIOPIC FULL STOP")
ETH_PAUSES    = (unicodedata.lookup("ETHIOPIC COMMA"),
                 unicodedata.lookup("ETHIOPIC SEMICOLON"))

_LATIN_CHAR = re.compile(r"[A-Za-z]")

CLOZE_MIN_SENTENCE_WORDS = 10
CLOZE_MIN_AFTER_PAUSE    = 4
CLOZE_MIN_BEFORE_PAUSE   = 6
CLOZE_MAX_NOISE_RATIO    = 0.30
CLOZE_MAX_PER_PASSAGE    = 2
CLOZE_DEFAULT_LIMIT      = 20000
CLOZE_DEFAULT_PER_SOURCE = 1000

# Cloze is budgeted TWICE, and both bounds are needed for different reasons.
#
# The per-passage cap alone does not bound the task at all: measured yield is
# 1.54 cloze records per passage, so 150,000 Group C passages would produce
# ~231,000 records — roughly 60 % of the entire SFT set, for one mechanical
# task.
#
# A global cap alone fixes the volume but not the DISTRIBUTION. Measured with a
# global-only cap of 300 across the real source set, the spend was:
#     gutenberg_tigrinya 201, BBC_Tigrinya 29, Chilot_Laws 26, TGHAT 26,
#     Haddas_Ertra_OCR 17, ERIPM 1, and nothing at all for the rest.
# gutenberg took 67 % because sources are processed in discovery order and it
# yields ~2.0 cloze per passage across thousands of book passages, so by the
# time the loop reached later sources the budget was gone. Every source after it
# alphabetically — hplt, masakhanews, news_tigrinya, telegram_s2,
# wikipedia_native, wurayna_s2 — would have had zero cloze representation.
#
# So: a PER-SOURCE quota guarantees breadth, and the global limit remains as a
# hard ceiling. At the defaults (1,000 per source, 19 discovered sources) the
# per-source quotas total 19,000 and the global ceiling of 20,000 is not
# normally the binding constraint — it exists to bound the total if sources are
# added later.
#
# Counting happens against records RETURNED, which gives correct total-dataset
# semantics under --resume: a resumed run deterministically re-derives the
# already-written records, counts them against the budget, and the caller then
# skips them as checkpoint-completed — so the dataset total converges on the
# limit rather than the limit being re-spent on every run.
_CLOZE_LIMIT      = [CLOZE_DEFAULT_LIMIT]        # 0 = unlimited
_CLOZE_PER_SOURCE = [CLOZE_DEFAULT_PER_SOURCE]   # 0 = unlimited
_CLOZE_EMITTED    = [0]
_CLOZE_BY_SOURCE  = Counter()
_CLOZE_LOCK       = threading.Lock()
_CLOZE_CAP_ANNOUNCED = [False]
_CLOZE_SRC_ANNOUNCED = set()


def _cloze_budget_left(source):
    """Cheap pre-check so an exhausted source skips sentence-splitting work."""
    with _CLOZE_LOCK:
        if _CLOZE_LIMIT[0] and _CLOZE_EMITTED[0] >= _CLOZE_LIMIT[0]:
            return False
        if _CLOZE_PER_SOURCE[0] and _CLOZE_BY_SOURCE[source] >= _CLOZE_PER_SOURCE[0]:
            return False
        return True


def _cloze_reserve(source):
    """Take one slot from BOTH budgets. False when either is exhausted."""
    with _CLOZE_LOCK:
        if _CLOZE_LIMIT[0] and _CLOZE_EMITTED[0] >= _CLOZE_LIMIT[0]:
            if not _CLOZE_CAP_ANNOUNCED[0]:
                _CLOZE_CAP_ANNOUNCED[0] = True
                print(f"  [cloze] global --cloze-limit of {_CLOZE_LIMIT[0]:,} "
                      f"reached; no further cloze records will be emitted")
            return False
        if _CLOZE_PER_SOURCE[0] and _CLOZE_BY_SOURCE[source] >= _CLOZE_PER_SOURCE[0]:
            if source not in _CLOZE_SRC_ANNOUNCED:
                _CLOZE_SRC_ANNOUNCED.add(source)
                print(f"  [cloze] {source}: per-source quota of "
                      f"{_CLOZE_PER_SOURCE[0]:,} reached")
            return False
        _CLOZE_EMITTED[0] += 1
        _CLOZE_BY_SOURCE[source] += 1
        return True

REORDER_MIN_SENTENCE_WORDS = 12
REORDER_MIN_SENTENCES      = 4
REORDER_MAX_SENTENCES      = 7

H2B_MIN_BODY_WORDS = 80
H2B_GOLD_WORDS     = 100

CROSSLINGUAL_MIN_WORDS = 6

# Untranslated-English filter for dataset-sourced QA (see the tigrigna_qa note).
# A Tigrinya question carrying English words teaches the model that code-mixing
# is acceptable in the target language. Counts Latin runs of 3+ letters, so
# initials, digits and single stray characters do not trip it.
LATIN_TOKEN_MAX_Q = 0            # zero tolerance in the question
LATIN_TOKEN_MAX_A = 1            # one allowed in the answer (acronyms, codes)
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]{2,}")


def latin_token_count(text):
    return len(_LATIN_TOKEN_RE.findall(text or ""))

# ── Instruction banks for the four zero-LLM task types ──────────────────────
#
# THESE ARE DELIBERATELY IN ENGLISH, AND THAT IS A KNOWN, TEMPORARY COMPROMISE.
#
# A first version reused existing Tigrinya strings from the INSTRUCTIONS dict,
# to comply with the standing rule that Ethiopic text must never be authored
# from memory (PROJECT_LOG Part XIV Section 71 / Part XV Section 79.6). Reading
# the generated output showed why that was wrong: the closest available reuse
# for cloze read "give me the facts here, briefly" while the gold answer was a
# sentence continuation. A semantically WRONG instruction paired with a correct
# gold is worse than no record at all — it teaches the model the wrong mapping
# between request and response, which is exactly what an SFT set exists to fix.
#
# The rule forbids inventing Tigrinya; it does not require using Tigrinya. So
# these four task types ship with English instructions that state the task
# accurately. There is precedent in this file: the T6 translation templates
# already use English user turns ("Translate to Tigrinya:"), and the system
# prompt rotation already includes an English variant.
#
# TO REPLACE WITH TIGRINYA: the project owner (a native speaker) supplies the
# strings, they are pasted in verbatim, and their code points are verified
# programmatically against the corpus before the run — the Part XIV Section 70
# pattern. This block is the only place that needs editing.
_CLOZE_INSTR = [
    ("TZ1", "Complete the following Tigrinya sentence. Reply with the continuation only."),
    ("TZ2", "Continue this Tigrinya sentence from where it stops."),
    ("TZ3", "Finish this sentence in Tigrinya."),
]
_REORDER_INSTR = [
    ("TR1", "These Tigrinya sentences are out of order. Put them back in the "
            "correct order and reply with the ordered, numbered list."),
    ("TR2", "Reorder the numbered Tigrinya sentences below into their original "
            "sequence."),
]
_H2B_INSTR = [
    ("TH1", "News headline. Write the opening paragraph of this news article in "
            "Tigrinya."),
    ("TH2", "Given this Tigrinya headline, write how the article opens."),
]
_XLING_INSTR = [
    ("TX1", "Explain this in Tigrinya."),
    ("TX2", "Read the English above and explain it in Tigrinya."),
]


def _zero_llm_record(user, gold, source, task_type, template_id, chunk_id,
                     domain="mixed", extra=None):
    """Build one zero-LLM record, applying ADDITION C8 to the gold answer.

    Returns None when the gold fails the Amharic-drift or Ethiopic-script check,
    so callers can skip it. Every zero-LLM gold is corpus text rather than model
    output, but the C8 check still applies: the underlying corpora themselves
    carry measured Amharic drift (PROJECT_LOG Part XV Section 80), so a gold
    lifted verbatim from a passage can be Amharic even though no model was
    involved.
    """
    gold = norm_text(gold)
    if not gold or len(gold.split()) < 3:
        return None
    if ethiopic_ratio(gold) < MIN_ETHIOPIC_RATIO:
        return None
    if amharic_rate(gold) > AMHARIC_MAX:            # ADDITION C8
        return None
    rec = build_record(user, gold, source, task_type, template_id, domain,
                       generated_by="template", seed=chunk_id,
                       extra=extra)
    rec["chunk_id"] = chunk_id
    return rec


def _split_sentences(passage):
    return [s.strip() for s in (passage or "").split(ETH_FULL_STOP) if s.strip()]


def _is_noisy(tokens):
    """True when digits/Latin dominate — formulas, tables, reference lists."""
    if not tokens:
        return True
    bad = sum(1 for t in tokens
              if any(c.isdigit() for c in t) or _LATIN_CHAR.search(t))
    return bad / len(tokens) > CLOZE_MAX_NOISE_RATIO


def generate_cloze(passage, chunk_id, source, domain="mixed",
                   max_per_passage=CLOZE_MAX_PER_PASSAGE):
    """T_CLOZE — complete the sentence after its last internal pause.

    Teaches Tigrinya clause continuation with a gold answer taken verbatim from
    the corpus, so there is nothing to hallucinate. The split point is the LAST
    internal pause, which keeps the visible context maximal and the blank a
    single coherent clause rather than a mid-phrase fragment.

    Bounded three ways: `max_per_passage` locally, the per-source quota
    (--cloze-per-source), and the global ceiling (--cloze-limit). Once either
    budget is exhausted this returns [] immediately for the affected passages,
    without doing any sentence-splitting work.
    """
    if not _cloze_budget_left(source):
        return []
    out = []
    for si, sent in enumerate(_split_sentences(passage)):
        if len(out) >= max_per_passage:
            break
        toks = sent.split()
        if len(toks) < CLOZE_MIN_SENTENCE_WORDS or _is_noisy(toks):
            continue
        pos = max(sent.rfind(p) for p in ETH_PAUSES)
        if pos < 0:
            continue
        before = sent[:pos + 1].strip()
        after = sent[pos + 1:].strip()
        if (len(after.split()) < CLOZE_MIN_AFTER_PAUSE
                or len(before.split()) < CLOZE_MIN_BEFORE_PAUSE):
            continue
        cid = f"{chunk_id}:cloze:{si}"
        tid, instr = pick(_CLOZE_INSTR, "cloze", cid)
        rec = _zero_llm_record(f"{instr}\n\n{before} ...",
                               after + ETH_FULL_STOP,
                               source, "cloze", tid, cid, domain)
        if rec:
            # Reserve only for records that actually passed the C8/script
            # checks, so rejected candidates never consume budget.
            if not _cloze_reserve(source):
                break
            out.append(rec)
    return out


def generate_reorder(passage, chunk_id, source, domain="mixed"):
    """T_REORDER — restore the original order of shuffled sentences.

    Emits at most one record per passage, and only when the passage has between
    REORDER_MIN_SENTENCES and REORDER_MAX_SENTENCES sentences of at least
    REORDER_MIN_SENTENCE_WORDS words: fewer is trivial, more makes the gold
    answer long enough to dominate the loss for a task that is structural rather
    than linguistic. Shuffling is seeded on chunk_id so a re-run reproduces the
    identical record.
    """
    sents = [s for s in _split_sentences(passage)
             if len(s.split()) >= REORDER_MIN_SENTENCE_WORDS]
    if not (REORDER_MIN_SENTENCES <= len(sents) <= REORDER_MAX_SENTENCES):
        return []

    order = list(range(len(sents)))
    rng = random.Random(chunk_id)
    rng.shuffle(order)
    if order == sorted(order):          # shuffle happened to be identity
        return []

    shuffled = "\n".join(f"{n}. {sents[o]}{ETH_FULL_STOP}"
                         for n, o in enumerate(order, 1))
    gold = "\n".join(f"{n}. {s}{ETH_FULL_STOP}" for n, s in enumerate(sents, 1))

    cid = f"{chunk_id}:reorder"
    tid, instr = pick(_REORDER_INSTR, "reorder", cid)
    rec = _zero_llm_record(f"{instr}\n\n{shuffled}", gold, source,
                           "reorder", tid, cid, domain,
                           extra={"n_sentences": len(sents)})
    return [rec] if rec else []


def generate_headline2body(record, chunk_id, source="masakhanews",
                           domain="news"):
    """T_HEADLINE2BODY — headline in, opening paragraph out.

    The inverse of ADDITION C12, which uses the same human-written headline as
    the GOLD for a body->headline task. Both directions are emitted from the
    same metadata, so the pair costs nothing beyond what C12 already reads.
    """
    head = norm_text(record.get("headline", ""))
    body = norm_text(record.get("text", ""))
    if not head or len(body.split()) < H2B_MIN_BODY_WORDS:
        return []
    gold = " ".join(body.split()[:H2B_GOLD_WORDS])
    cid = f"{chunk_id}:h2b"
    tid, instr = pick(_H2B_INSTR, "h2b", cid)
    user = f"{instr}\n\n{head}"
    rec = _zero_llm_record(user, gold, source, "headline2body", tid, cid, domain,
                           extra={"headline": head})
    return [rec] if rec else []


def generate_crosslingual(paths, already_used_ids, limit=10000,
                          sources=None):
    """T_CROSSLINGUAL — English passage in, Tigrinya explanation out.

    Called once per run, not per passage. Streams the Group D TSVs and takes
    pairs that Group D did NOT consume, so the two task types never train on the
    same pair. Measured usable remainder across the five TSVs is ~2.96 million
    pairs, so `limit` is the binding constraint and the budget is spread evenly
    across sources rather than exhausting the first file.

    The TSVs total 2.28 GB; they are streamed line by line and never loaded
    whole, and the per-source quota stops each file early.
    """
    out = []
    srcs = sources or [s for s, _d in GROUP_D]
    per_source = max(1, limit // max(1, len(srcs)))

    for source in srcs:
        domain = next((d for s, d in GROUP_D if s == source), "mixed")
        tsv = find_tsv(paths["output"], f"{source}_tigrinya")
        if not tsv:
            continue
        taken = 0
        with open(tsv, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if taken >= per_source or len(out) >= limit:
                    break
                pair_id = f"{source}:{i}"
                if pair_id in already_used_ids:
                    continue
                parts = line.rstrip("\n").rstrip("\r").split("\t")
                if len(parts) < 2:
                    continue
                en, ti = parts[0].strip(), norm_text(parts[1])
                if (len(en.split()) < CROSSLINGUAL_MIN_WORDS
                        or len(ti.split()) < CROSSLINGUAL_MIN_WORDS):
                    continue
                tid, instr = pick(_XLING_INSTR, "xling", pair_id)
                rec = _zero_llm_record(f"{en}\n\n{instr}", ti, source,
                                       "crosslingual_explain", tid, pair_id,
                                       domain, extra={"direction": "en2ti"})
                if rec:
                    out.append(rec)
                    taken += 1
        if len(out) >= limit:
            break
    return out


def run_group_c(args, paths, pool, stats, writers, extra_sources=None):
    # CHANGE 1: sources come from runtime discovery, not a hardcoded list.
    discovered = discover_group_c_sources(paths["tigrinya"])
    if args.diagnostic or args.verbose:
        print_discovery_table(discovered)
    sources = [(r["name"], r["folder"], r["filename"], r["domain"],
                r["max_bytes"], r["task_priority"])
               for r in discovered if r["include"]]
    # Group B files that format-detection found to be raw text are appended
    # here exactly as before; they carry no read cap or task priority.
    for tup in (extra_sources or []):
        sources.append((tup[0], tup[1], tup[2], tup[3], None, None))

    w, cot_w, rejects = writers["c"], writers["cot"], writers["rej"]

    # ── T_CROSSLINGUAL — once per run, before the per-source loop ───────────
    # Group D consumes the first GROUP_D_LIMIT rows of each TSV; those pair_ids
    # are excluded here so the two task types never see the same pair.
    if not args.diagnostic and not args.no_crosslingual:
        used = {f"{s}:{i}" for s, _d in GROUP_D for i in range(GROUP_D_LIMIT)}
        xling = generate_crosslingual(paths, used, limit=args.crosslingual_limit)
        for rec in xling:
            w.write(rec)
            stats["accepted"][rec["source"]] += 1
            stats["tasks"]["crosslingual_explain"] += 1
        if xling:
            print(f"\n  T_CROSSLINGUAL: {len(xling):,} EN->TI explanation records "
                  f"(zero-LLM, from pairs Group D did not use)")

    for name, folder, fname, domain, max_bytes, task_priority in sources:
        path = os.path.join(paths["tigrinya"], folder, fname)
        if not os.path.exists(path):
            print(f"[SKIP] group_c {name}: not found")
            continue
        records = list(read_jsonl(path, limit=args.limit, max_bytes=max_bytes))
        passages = build_passages(records)          # ADDITION C1
        print(f"\n=== GROUP C  {name}  ({domain})  "
              f"{len(records):,} chunks -> {len(passages):,} passages "
              f"(ADDITION C1: median {len(records)/max(1,len(passages)):.1f} chunks/passage)")

        ck_path = os.path.join(args.output_dir, f"{name}_sft_progress.json")
        ck = load_checkpoint(ck_path) if args.resume else \
            {"completed_ids": set(), "accepted": 0, "rejected": 0}

        # ADDITION C12 — free gold title/classification pairs from metadata
        n_gold = 0
        for i, p in enumerate(passages):
            meta = p["meta"] or {}
            head = norm_text(meta.get("headline", ""))
            if head and len(head.split()) >= 2 and ethiopic_ratio(head) >= 0.6:
                cid = f"{name}:gold_title:{i}"
                if cid not in ck["completed_ids"]:
                    tid, instr = choose_instruction("title", cid)
                    if not args.diagnostic:
                        w.write(build_record(f"{instr}\n\n{p['text']}", head, name,
                                             "title", tid, domain,
                                             generated_by="dataset-gold", seed=cid))
                    stats["accepted"][name] += 1
                    stats["tasks"]["title"] += 1
                    ck["completed_ids"].add(cid)
                    n_gold += 1
            cat = norm_text(meta.get("category", ""))
            if cat:
                cid = f"{name}:gold_cat:{i}"
                if cid not in ck["completed_ids"]:
                    tid, instr = choose_instruction("classification", cid)
                    if not args.diagnostic:
                        w.write(build_record(f"{instr}\n\n{p['text']}", cat, name,
                                             "classification", tid, domain,
                                             generated_by="dataset-gold", seed=cid))
                    stats["accepted"][name] += 1
                    stats["tasks"]["classification"] += 1
                    ck["completed_ids"].add(cid)
                    n_gold += 1
        if n_gold:
            print(f"  ADDITION C12: {n_gold:,} zero-cost gold records from metadata")

        # FIX 5 — seed the few-shot bank from this source's verified zero-LLM
        # output, before any model call is made for it.
        build_fewshot_bank(passages, name, paths,
                           {f"{s}:{i}" for s, _d in GROUP_D
                            for i in range(GROUP_D_LIMIT)})

        # ── T_CLOZE / T_REORDER / T_HEADLINE2BODY — zero-LLM, per passage ───
        # These run before the work queue is built and write straight to the
        # same "c" writer, so they need no config change and never touch the
        # model path. Their chunk_ids are namespaced (":cloze:", ":reorder",
        # ":h2b") so they cannot collide with the generation queue's "{name}:{i}".
        n_cloze = n_reorder = n_h2b = 0
        if not args.no_zero_llm:
            for i, p in enumerate(passages):
                base = f"{name}:{i}"
                for rec in generate_cloze(p["text"], base, name, domain):
                    if rec["chunk_id"] in ck["completed_ids"]:
                        continue
                    if not args.diagnostic:
                        w.write(rec)
                    stats["accepted"][name] += 1
                    stats["tasks"]["cloze"] += 1
                    ck["completed_ids"].add(rec["chunk_id"])
                    n_cloze += 1
                for rec in generate_reorder(p["text"], base, name, domain):
                    if rec["chunk_id"] in ck["completed_ids"]:
                        continue
                    if not args.diagnostic:
                        w.write(rec)
                    stats["accepted"][name] += 1
                    stats["tasks"]["reorder"] += 1
                    ck["completed_ids"].add(rec["chunk_id"])
                    n_reorder += 1
                # inverse of ADDITION C12; same metadata, opposite direction
                for rec in generate_headline2body(p["meta"] or {}, base,
                                                  source=name, domain=domain):
                    if rec["chunk_id"] in ck["completed_ids"]:
                        continue
                    if not args.diagnostic:
                        w.write(rec)
                    stats["accepted"][name] += 1
                    stats["tasks"]["headline2body"] += 1
                    ck["completed_ids"].add(rec["chunk_id"])
                    n_h2b += 1
            if n_cloze or n_reorder or n_h2b:
                print(f"  ZERO-LLM: {n_cloze:,} cloze, {n_reorder:,} reorder, "
                      f"{n_h2b:,} headline2body")

        # build the work queue
        work = []
        by_doc = defaultdict(list)
        for i, p in enumerate(passages):
            cid = f"{name}:{i}"
            if cid in ck["completed_ids"]:
                continue
            cx = complexity_score(p["text"], p["meta"])
            task = choose_task(cx, domain, cid, task_priority)
            work.append({"cid": cid, "text": p["text"], "task": task,
                         "complexity": cx, "domain": domain, "source": name})
            by_doc[p["key"]].append(i)

        # ADDITION C10 — cross-passage items for multi-passage documents
        n_cross = 0
        for k, idxs in by_doc.items():
            if len(idxs) < 2 or n_cross >= args.cross_limit:
                continue
            a, b = passages[idxs[0]], passages[idxs[1]]
            cid = f"{name}:cross:{idxs[0]}_{idxs[1]}"
            if cid in ck["completed_ids"]:
                continue
            combo = f"ክፋል 1:\n{a['text']}\n\nክፋል 2:\n{b['text']}"
            work.append({"cid": cid, "text": combo, "task": "cross_passage",
                         "complexity": max(complexity_score(a["text"]),
                                           complexity_score(b["text"])),
                         "domain": domain, "source": name})
            n_cross += 1
        if n_cross:
            print(f"  ADDITION C10: {n_cross:,} cross-passage reasoning items")

        if args.per_source_limit and len(work) > args.per_source_limit:
            before = len(work)
            work = cap_work_items(work, args.per_source_limit)
            print(f"  budget cap: {before:,} -> {len(work):,} items "
                  f"(evenly sampled across the whole source, not truncated)")
        print(f"  work items: {len(work):,}  "
              f"(task mix: {dict(Counter(x['task'] for x in work))})")

        if args.diagnostic or args.no_api:
            stats["planned"][name] += len(work)
            continue

        def worker(item):
            cid, task = item["cid"], item["task"]
            tid, instr = choose_instruction(task, cid)
            band = pick(LENGTH_BANDS, "band", cid)          # ADDITION C6
            fmt_hint = pick(FORMAT_HINTS, "fmt", cid)       # ADDITION C7
            prompt = make_prompt(task, item["text"], instr, band, fmt_hint,
                                 item["domain"])
            resp, model = call_with_fallback(prompt, pool, task=task)
            if resp is None:
                return None                                  # re-enqueue
            has_cot = (task == "cot")

            # FIX 6 — CoT collision. The prompt asks for an explicit <think>
            # block while Qwen3 may emit its own, giving two blocks and a parser
            # that picks the wrong one. With --no-think (the default) the model
            # emits none and the explicit request stands. If thinking is left
            # enabled, the native block IS the reasoning: reuse it rather than
            # discarding it, then rebuild the record in the documented shape.
            # FIX B — the reasoning block must end up INSIDE the answer field.
            # The previous rebuild prepended it to the whole response, i.e. ahead
            # of the "question:" line, so parse_qa returned an answer that never
            # contained it and quality_check rejected every CoT record as
            # missing_think_block even when the reasoning was present. The block
            # is therefore captured here and re-attached to the parsed ANSWER
            # further down, not to the raw response.
            native = extract_reasoning(resp) if has_cot else ""
            resp = norm_text(strip_reasoning(resp))     # FIX 2, always

            # Whether a <think> block is REQUIRED is a property of the prompt we
            # actually sent, not of the task name. With thinking suppressed the
            # prompt asks for inline step-by-step reasoning and no tags, so
            # requiring the block would reject every well-formed record.
            expect_think = has_cot and not _NO_THINK[0]

            if task == "multiturn":
                parts = parse_multiturn(resp)
                if not parts:
                    return ("REJ", cid, "multiturn_unparsed", resp)
                u1, a1, u2, a2 = parts
                for seg in (a1, a2):
                    r = quality_check(seg, item["text"], task, False, None)
                    if r:
                        return ("REJ", cid, r, resp)
                sysp = pick(SYSTEM_PROMPTS, "sys", item["source"], cid)
                msgs = ([{"role": "system", "content": sysp}] if sysp else []) + [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": a2},
                ]
                return ("OK", {"messages": msgs, "source": item["source"],
                               "task_type": "multiturn", "template_id": tid,
                               "has_cot": False, "domain": item["domain"],
                               "generated_by": model,
                               "complexity": round(item["complexity"], 3),
                               "length_band": band[0]}, cid)

            if task in ("qa", "cot", "explanation", "cross_passage"):
                q, a = parse_qa(resp)
                if task == "explanation" and not q:
                    m1 = re.search(r"ኣርእስቲ\s*[:：]\s*(.+?)\n", resp)
                    m2 = re.search(r"መግለጺ\s*[:：]\s*(.+)", resp, re.DOTALL)
                    if m1 and m2:
                        q, a = m1.group(1).strip(), m2.group(1).strip()
                if not q or not a:
                    return ("REJ", cid, "qa_unparsed", resp)
                user = f"{instr}\n\n{item['text']}\n\n{q}" if task != "explanation" \
                    else f"{instr.replace('እዚ ኣርእስቲ', q)}\n\n{item['text']}"

                # FIX B — re-attach the captured reasoning to the ANSWER, which is
                # what gets stored and what quality_check inspects.
                if expect_think and native and "<think>" not in a:
                    a = f"<think>{native}</think>\n{a}"

                r = quality_check(a, item["text"], task, expect_think, band)
                if r:
                    return ("REJ", cid, r, resp)
                # `has_cot` stays true for either style so the record still routes
                # to the CoT writer; `cot_style` records HOW the reasoning is
                # expressed, so the two subsets remain separable downstream.
                extra = {"complexity": round(item["complexity"], 3),
                         "length_band": band[0],
                         "n_words_passage": len(item["text"].split())}
                if has_cot:
                    extra["cot_style"] = "think_block" if expect_think else "inline"
                return ("OK", build_record(user, a, item["source"], task, tid,
                                           item["domain"], has_cot=has_cot,
                                           generated_by=model, seed=cid,
                                           extra=extra),
                        cid)

            # summarization / title
            body = resp
            r = quality_check(body, item["text"], task, False,
                              band if task != "title" else None)
            if task == "title":
                if len(body.split()) > 25:
                    body = " ".join(body.split()[:25])
                r = None if (body and ethiopic_ratio(body) >= 0.6) else "title_bad"
            if r:
                return ("REJ", cid, r, resp)
            return ("OK", build_record(f"{instr}\n\n{item['text']}", body,
                                       item["source"], task, tid, item["domain"],
                                       generated_by=model, seed=cid,
                                       extra={"complexity": round(item["complexity"], 3),
                                              "length_band": band[0]}), cid)

        run_parallel(work, worker, args, pool, name, w, rejects, stats, ck,
                     ck_path, domain, cot_writer=cot_w)
        save_checkpoint(ck_path, ck)


# ═══════════════════════════════════════════════════════════════════════════
#  GROUP D — translation, no LLM
# ═══════════════════════════════════════════════════════════════════════════

def find_tsv(output_dir, folder):
    """Locate the parallel TSV inside a data/output/ source folder by glob.

    The filename is not uniform: four folders hold `parallel.tsv` while
    gutenberg_tigrinya holds BOTH `parallel.tsv` (824.5 MB, the full 565-file
    run) and `parallel_en_ti.tsv` (29.1 MB, a later 9-file re-run that has its
    own progress.jsonl and quarantine.jsonl). Hardcoding the name skipped
    folders; taking glob()[0] would have been worse, because glob does not
    guarantee an order, so the same command could pick the 824 MB corpus on one
    machine and the 29 MB partial on another.

    Selection is therefore deterministic: exact `parallel.tsv` wins if present,
    otherwise the largest .tsv, with ties broken by sorted name. When more than
    one candidate exists the alternatives are printed so the choice is visible
    rather than silent.
    """
    d = os.path.join(output_dir, folder)
    cands = sorted(glob.glob(os.path.join(d, "*.tsv")))
    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]

    canonical = os.path.join(d, "parallel.tsv")
    chosen = canonical if canonical in cands else max(
        cands, key=lambda p: (os.path.getsize(p), os.path.basename(p)))
    others = [c for c in cands if c != chosen]
    print(f"  [NOTE] {folder}: {len(cands)} .tsv files found; using "
          f"{os.path.basename(chosen)} "
          f"({os.path.getsize(chosen) / 1e6:.1f} MB). Not used: "
          + ", ".join(f"{os.path.basename(o)} ({os.path.getsize(o) / 1e6:.1f} MB)"
                      for o in others))
    return chosen


def run_group_d(args, paths, stats, writers):
    w, rejects = writers["d"], writers["rej"]
    for source, domain in GROUP_D:
        tsv = find_tsv(paths["output"], f"{source}_tigrinya")
        if not tsv:
            print(f"[SKIP] group_d {source}: no .tsv in "
                  f"{os.path.join(paths['output'], source + '_tigrinya')}")
            continue
        print(f"\n=== GROUP D  {source}  ({domain})  {tsv}")
        # Group D is append-mode like every other group, so it needs the same
        # checkpoint. Without it a second `--source all` run silently appended a
        # duplicate copy of all 60,000 translation pairs (measured: 1,500 ->
        # 3,000 lines on a repeat run).
        ck_path = os.path.join(args.output_dir, f"{source}_sft_progress.json")
        ck = load_checkpoint(ck_path) if args.resume else \
            {"completed_ids": set(), "accepted": 0, "rejected": 0}
        n = bad = skipped = 0
        limit = min(GROUP_D_LIMIT, args.limit or GROUP_D_LIMIT)
        # The cap is on TOTAL pairs per source, not per run. Counting only
        # newly-written pairs made a resumed run walk another `limit` records
        # deeper into the file (measured: 60,000 -> 106,217 lines on a second
        # pass), so already-checkpointed pairs count against the budget.
        already = len(ck["completed_ids"])
        if already >= limit:
            print(f"  already at the {limit:,}-pair cap for this source; nothing to do")
            continue
        with open(tsv, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if n + already >= limit:
                    break
                if f"{source}:{i}" in ck["completed_ids"]:
                    skipped += 1
                    continue
                parts = line.rstrip("\n").rstrip("\r").split("\t")
                if len(parts) < 2:
                    bad += 1
                    stats["rejected"][f"{source}/untranslated"] += 1
                    continue
                en, ti = parts[0].strip(), norm_text(parts[1])
                if not en or not ti:
                    bad += 1
                    stats["rejected"][f"{source}/empty_side"] += 1
                    continue
                if len(en.split()) < 4 or len(ti.split()) < 3:
                    bad += 1
                    stats["rejected"][f"{source}/too_short"] += 1
                    continue
                if ethiopic_ratio(ti) < MIN_ETHIOPIC_RATIO:
                    bad += 1
                    stats["rejected"][f"{source}/low_ethiopic"] += 1
                    continue
                if amharic_rate(ti) > AMHARIC_MAX:            # ADDITION C8
                    bad += 1
                    stats["rejected"][f"{source}/amharic_drift"] += 1
                    continue
                cid = f"{source}:{i}"
                tid, tpl = pick(TRANSLATION_TEMPLATES, "t6", cid)
                user = tpl.format(en=en, domain=domain)
                if not args.diagnostic:
                    w.write(build_record(user, ti, source, "translation", tid,
                                         domain, generated_by="template", seed=cid,
                                         extra={"direction": "en2ti"}))
                stats["accepted"][source] += 1
                stats["tasks"]["translation"] += 1
                ck["completed_ids"].add(cid)
                ck["accepted"] += 1
                n += 1
        if not args.diagnostic:
            save_checkpoint(ck_path, ck)
        print(f"  wrote {n:,} translation pairs, rejected {bad:,}"
              + (f", already-done {skipped:,}" if skipped else ""))


# ═══════════════════════════════════════════════════════════════════════════
#  reporting
# ═══════════════════════════════════════════════════════════════════════════

def write_report(args, stats, paths, key_info):
    L = []
    L.append("=" * 74)
    L.append(" Tigrinya SFT generation report")
    L.append("=" * 74)
    L.append(f"data-dir   : {args.data_dir}")
    L.append(f"output-dir : {args.output_dir}")
    L.append(f"source     : {args.source}   workers={args.workers}   "
             f"diagnostic={args.diagnostic}")
    L.append(f"gemini keys: {key_info}")
    L.append("")
    tot_a = sum(stats["accepted"].values())
    tot_r = sum(stats["rejected"].values())
    L.append(f"TOTAL accepted : {tot_a:,}")
    L.append(f"TOTAL rejected : {tot_r:,}"
             + (f"   ({100.0 * tot_r / (tot_a + tot_r):.1f}% rejection rate)"
                if (tot_a + tot_r) else ""))
    L.append("")
    L.append("BY SOURCE")
    for k in sorted(stats["accepted"]):
        L.append(f"  {k:24}: {stats['accepted'][k]:>9,}")
    if stats["planned"]:
        L.append("")
        L.append("PLANNED (diagnostic / no-api)")
        for k in sorted(stats["planned"]):
            L.append(f"  {k:24}: {stats['planned'][k]:>9,}")
    L.append("")
    L.append("BY TASK TYPE")
    for k, v in stats["tasks"].most_common():
        L.append(f"  {k:24}: {v:>9,}")
    L.append("")
    L.append("BY GENERATING MODEL")
    for k, v in stats["models"].most_common():
        L.append(f"  {k:24}: {v:>9,}")
    L.append("")
    L.append("REJECTIONS BY SOURCE/REASON")
    for k, v in stats["rejected"].most_common(60):
        L.append(f"  {k:44}: {v:>8,}")
    L.append("")
    L.append("NOTES FROM THE INVESTIGATION")
    L.append("  - Group A answers are 86.5% under five words (median 2). Terse")
    L.append("    records are capped at {:.0%} of Group A and the overflow is".format(SHORT_ANSWER_CAP))
    L.append("    expanded into full sentences (ADDITION C2).")
    L.append("  - Only 1 of 5 Group B files was actually SFT-ready (mmlu_pro).")
    L.append("    The other four are raw text and were routed through the Group C")
    L.append("    generator by format auto-detection (ADDITION C3).")
    L.append("  - Bible_Scripture_synthetic actually contains the QURAN")
    L.append("    (source: Translated_Tigrinya_Quran). Tagged domain='religious'.")
    L.append("  - english_news parallel.tsv is 24% one-field (untranslated); those")
    L.append("    rows are rejected, not treated as pairs.")
    L.append("  - Amharic drift is invisible to an Ethiopic-ratio check; ADDITION C8")
    L.append("    is the only filter here that catches it.")
    text = "\n".join(L)
    print("\n" + text)
    p = os.path.join(args.output_dir, "sft_generation_report.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nReport: {p}")


def combine_all(args):
    """Shuffle every group file into all_sft_combined.jsonl."""
    names = ["group_a_tigrigna_qa.jsonl", "group_b_synthetic_existing.jsonl",
             "group_c_generated_qa.jsonl", "group_d_translation_pairs.jsonl"]
    rows = []
    for n in names:
        p = os.path.join(args.output_dir, n)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(line)
    random.Random(1234).shuffle(rows)
    out = os.path.join(args.output_dir, "all_sft_combined.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(r + "\n")
    print(f"\nCombined {len(rows):,} records -> {out}")


# ═══════════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Generate Tigrinya SFT data")
    p.add_argument("--data-dir", required=True,
                   help="root containing tigrinya/ and output/ subdirectories")
    p.add_argument("--env-file", default="",
                   help="path to .env with GEMINI_API_KEY_1..61")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--source", default="all",
                   choices=["group_a", "group_b", "group_c", "group_d", "all"])
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--limit", type=int, default=0,
                   help="max input records read per source (test runs)")
    p.add_argument("--per-source-limit", type=int, default=3000,
                   help="max generation work items per Group C source "
                        "(default 3000; 0 = unlimited). Prevents one large "
                        "source absorbing the whole daily key quota — see the "
                        "API BUDGET note in the module docstring. When the cap "
                        "binds, items are sampled evenly across the source, "
                        "not truncated from the front.")
    p.add_argument("--expand-limit", type=int, default=4000,
                   help="max Group A answers to expand (ADDITION C2)")
    p.add_argument("--cross-limit", type=int, default=500,
                   help="max cross-passage items per source (ADDITION C10)")
    p.add_argument("--max-rounds", type=int, default=8,
                   help="max re-enqueue rounds before giving up for this run")
    p.add_argument("--diagnostic", action="store_true",
                   help="dry run: report what would be generated, no API calls")
    p.add_argument("--no-api", action="store_true",
                   help="run only the template/dataset paths (no generation)")
    p.add_argument("--test-keys", action="store_true",
                   help="validate every key, print a table, exit")
    # CHANGE 3
    p.add_argument("--discover", action="store_true",
                   help="scan all tigrinya/ subfolders, print the Group C quality "
                        "table, then exit (verify inclusion before a full run)")
    p.add_argument("--verbose", action="store_true",
                   help="print the Group C discovery table during a normal run")
    # ── zero-LLM task types (no model call on any path) ─────────────────────
    p.add_argument("--no-zero-llm", action="store_true",
                   help="skip the per-passage zero-LLM tasks (cloze, reorder, "
                        "headline2body)")
    p.add_argument("--no-crosslingual", action="store_true",
                   help="skip the EN->TI crosslingual_explain task")
    p.add_argument("--crosslingual-limit", type=int, default=10000,
                   help="max crosslingual_explain records per run (default 10000; "
                        "~2.96M usable pairs are available beyond Group D's share)")
    p.add_argument("--cloze-limit", type=int, default=CLOZE_DEFAULT_LIMIT,
                   help=f"Hard ceiling on TOTAL cloze records across all sources "
                        f"(default {CLOZE_DEFAULT_LIMIT}; 0 = unlimited). Measured "
                        f"yield is 1.54 per passage, so an uncapped run over ~150,000 "
                        f"Group C passages would emit ~231,000 cloze records and "
                        f"dominate the dataset. With the default per-source quota "
                        f"this is not normally the binding constraint.")
    p.add_argument("--cloze-per-source", type=int, default=CLOZE_DEFAULT_PER_SOURCE,
                   help=f"Cloze records per Group C source (default "
                        f"{CLOZE_DEFAULT_PER_SOURCE}; 0 = unlimited). Guarantees every "
                        f"source gets representation: with a global cap alone, "
                        f"gutenberg took 67%% of the budget and six sources got none, "
                        f"because the budget is spent in source-discovery order.")
    p.add_argument("--local-model", default="qwen3:32b",
                   help="Ollama / vLLM model for local inference "
                        "(default: qwen3:32b). Use qwen3:72b on 96GB VRAM for "
                        "higher quality; qwen2.5:32b if qwen3 is not pulled.")
    p.add_argument("--no-think", dest="no_think", action="store_true", default=None,
                   help="Suppress the model's reasoning mode. DEFAULT ON for any "
                        "qwen3* model: thinking shares the token budget with the "
                        "answer and was the cause of the truncation/degradation "
                        "seen on every model-generated task.")
    p.add_argument("--think", dest="no_think", action="store_false",
                   help="Allow reasoning mode. For a CoT run this reuses the "
                        "model's native reasoning as the <think> block.")
    p.add_argument("--skip-model-check", action="store_true",
                   help="Do not verify the local model exists before running")
    p.add_argument("--enable-source", nargs="*", default=[],
                   help="Re-enable a source listed in DISABLED_SOURCES for this "
                        "run (currently disabled: " + ", ".join(DISABLED_SOURCES) + ")")
    p.add_argument("--enable-task", nargs="*", default=[],
                   help="Re-enable a task listed in DISABLED_TASKS for this run "
                        "(currently disabled: " + ", ".join(DISABLED_TASKS) + ")")
    p.add_argument("--no-latin-filter", action="store_true",
                   help="Do not reject dataset QA records containing untranslated "
                        "English (default: reject; ~6.1%% of tigrigna_qa)")
    p.add_argument("--no-dedup", action="store_true",
                   help="Disable content-hash deduplication on the write path "
                        "(not recommended; it is what makes re-runs idempotent)")
    p.add_argument("--backend", choices=["ollama", "vllm"], default="ollama",
                   help="local inference backend: 'ollama' (default, single-threaded) "
                        "or 'vllm' (OpenAI-compat endpoint at localhost:8000, "
                        "supports --workers 8+).")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    args = p.parse_args()

    global _LOCAL_MODEL, _BACKEND
    _LOCAL_MODEL = args.local_model
    _BACKEND = args.backend

    # FIX 1 — thinking suppression defaults ON for qwen3, which is a hybrid
    # reasoning model. Left explicit rather than always-on so a non-reasoning
    # model is not sent a stray /no_think token.
    if args.no_think is None:
        args.no_think = _LOCAL_MODEL.lower().startswith("qwen3")
    _NO_THINK[0] = bool(args.no_think)
    if not args.diagnostic and not args.no_api:
        print(f"[INFO] local model: {_LOCAL_MODEL} via {_BACKEND}; "
              f"thinking {'SUPPRESSED' if _NO_THINK[0] else 'ENABLED'}")

    # Verify the model actually exists before spending hours discovering it does
    # not. Qwen3's dense line tops out at 32B — a `qwen3:72b` tag, if it resolves
    # at all, is not a Qwen3 dense model.
    if (_BACKEND == "ollama" and not args.skip_model_check
            and not args.diagnostic and not args.no_api):
        try:
            import ollama
            have = {m.get("model") or m.get("name")
                    for m in ollama.list().get("models", [])}
            if have and _LOCAL_MODEL not in have:
                print(f"[ERROR] model {_LOCAL_MODEL!r} is not present in Ollama.")
                print(f"        available: {', '.join(sorted(x for x in have if x))}")
                print(f"        pull it, pick another with --local-model, or pass "
                      f"--skip-model-check.")
                sys.exit(1)
        except Exception as e:
            print(f"[WARN] could not verify the model list ({e}); continuing.")
    # Cloze budgets — set once, consumed across every source in the run.
    _CLOZE_LIMIT[0] = max(0, args.cloze_limit)
    _CLOZE_PER_SOURCE[0] = max(0, args.cloze_per_source)
    if args.backend == "vllm" and args.workers == 1:
        args.workers = 8
        print(f"[INFO] --backend vllm: auto-set --workers 8 for parallel throughput.")

    os.makedirs(args.output_dir, exist_ok=True)
    global ERROR_LOG_PATH
    ERROR_LOG_PATH = os.path.join(args.output_dir, "api_errors.log")

    paths = {
        "tigrinya": os.path.join(args.data_dir, "tigrinya"),
        "output":   os.path.join(args.data_dir, "output"),
    }

    # ── CHANGE 3: --discover scans and exits, touching no API and no output ──
    if args.discover:
        rows = discover_group_c_sources(paths["tigrinya"])
        if not rows:
            print(f"[ERROR] no subfolders found under {paths['tigrinya']}")
            return
        print_discovery_table(rows)
        return

    # ── key validation ──────────────────────────────────────────────────────
    keys, working = [], []
    if args.env_file:
        keys = load_keys(args.env_file)
        print(f"Loaded {len(keys)} GEMINI_API_KEY_* entries from {args.env_file}")

    if args.test_keys:
        if not keys:
            sys.exit("[ERROR] --test-keys needs --env-file")
        print(f"\n{'idx':>4} {'key prefix':<16} {'status':<8} detail")
        print("-" * 72)
        for i, k in enumerate(keys, 1):
            ok, err = validate_key(k)
            if ok:
                working.append(k)
            print(f"{i:>4} {k[:14]:<16} {'PASS' if ok else 'FAIL':<8} {err}")
        print("-" * 72)
        print(f"{len(working)}/{len(keys)} Gemini keys validated and ready.")
        return

    pool = None
    if keys and not args.diagnostic and not args.no_api:
        print("Validating keys ...")
        for k in keys:
            ok, _ = validate_key(k)
            if ok:
                working.append(k)
        print(f"{len(working)}/{len(keys)} Gemini keys validated and ready.")
        pool = KeyPool(working)
        args.workers = min(args.workers, max(4, len(working)))
    elif not args.diagnostic and not args.no_api:
        print(f"[WARN] no --env-file; generation will use {_BACKEND} ({_LOCAL_MODEL}) only.")
        pool = KeyPool([])

    key_info = f"{len(working)}/{len(keys)} validated"

    stats = {"accepted": Counter(), "rejected": Counter(), "tasks": Counter(),
             "models": Counter(), "planned": Counter(), "disabled": Counter()}

    append = args.resume
    dedup = not args.no_dedup
    writers = {
        "a":   Writer(os.path.join(args.output_dir, "group_a_tigrigna_qa.jsonl"), append, dedup),
        "b":   Writer(os.path.join(args.output_dir, "group_b_synthetic_existing.jsonl"), append, dedup),
        "c":   Writer(os.path.join(args.output_dir, "group_c_generated_qa.jsonl"), append, dedup),
        "cot": Writer(os.path.join(args.output_dir, "group_c_generated_cot.jsonl"), append, dedup),
        "d":   Writer(os.path.join(args.output_dir, "group_d_translation_pairs.jsonl"), append, dedup),
        # The rejection log is an audit trail: a repeated rejection is a real
        # signal about how often a failure mode recurs, so it is NOT deduped.
        "rej": Writer(os.path.join(args.output_dir, "rejected_samples.jsonl"), append, False),
    }
    preloaded = sum(len(w.seen) for w in writers.values())
    if dedup and preloaded:
        print(f"[dedup] loaded {preloaded:,} existing record hashes from "
              f"{args.output_dir} — re-runs cannot duplicate them")

    try:
        extra_raw = []
        if args.source in ("group_a", "all"):
            run_group_a(args, paths, pool, stats, writers)
        if args.source in ("group_b", "all"):
            extra_raw = run_group_b(args, paths, pool, stats, writers)
        if args.source in ("group_c", "all"):
            run_group_c(args, paths, pool, stats, writers,
                        extra_sources=extra_raw if args.source == "all" else None)
        if args.source in ("group_d", "all"):
            run_group_d(args, paths, stats, writers)
    finally:
        for wr in writers.values():
            wr.close()

    if not args.diagnostic:
        combine_all(args)
    write_report(args, stats, paths, key_info)


if __name__ == "__main__":
    main()
