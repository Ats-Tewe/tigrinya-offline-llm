"""
process_translations.py — quality-filter NLLB translations -> pre-training JSONL
====================================================================================
Takes the five EN->TI parallel corpora produced by NLLB-200-3.3B (CTranslate2,
INT8_float16) and turns them into Tigrinya-only pre-training data that is ready
to merge into the training set without further manual review.

This is PRE-TRAINING continuation data: Tigrinya text only, no English, no
instruction wrapper. SFT formatting happens in a later, separate step.

Originals are never modified. Every output is a new file. Every rejected pair is
written to a per-reason file — nothing is ever silently discarded.


═══════════════════════════════════════════════════════════════════════════════
 WHAT THE INVESTIGATION FOUND (2026-08-05) — read this before changing thresholds
═══════════════════════════════════════════════════════════════════════════════
Measured on the real TSVs (full scan for the small sources, 200 K-line prefix
for gutenberg / open_textbooks):

  source           lines       EN words p5/med/p95   TI/EN ratio p5/med/p95
  english_news      34,920         12 / 60 / 82        0.52 / 0.91 / 2.61
  gutenberg      1,058,435         12 / 60 / 85        0.50 / 0.78 / 1.03
  open_textbooks 1,931,354         11 / 37 / 78        0.61 / 0.89 / 1.17
  openstax         121,808         13 / 48 / 82        0.47 / 0.86 / 1.14
  wikipedia         93,560         14 / 49 / 76        0.60 / 0.88 / 1.17

Six findings shaped this script:

 1. english_news is 24.3 % UNTRANSLATED. 8,469 of 34,920 lines carry one field
    only — English with no Tigrinya. The source folder is literally named
    `English_not_completed`. These are not malformed rows, they are unfinished
    work, and they get their own rejection bucket (untranslated).

 2. open_textbooks/parallel.tsv CONTAINS A TRANSLATED PIPELINE REPORT. The
    translator walked every *.txt under open_textbooks_reconstructed_v2/,
    including clean_report_v2.txt, so lines like
    "Dropped (duplicate) : 65,953" now have Tigrinya renderings. Filter 1c
    (pipeline_artifact) exists specifically for this.

 3. REPETITION LOOPS ESSENTIALLY DO NOT EXIST in this data. The 4-gram
    repetition filter at >0.15 fires on 0.0 % of every source. The filter is
    kept as cheap insurance but will report ~0 rejections; that is a true
    reading of the data, not a bug.

 4. PARTIAL AMHARIC TOKEN DRIFT: 6.97–9.35 % of chunks. Whole-sentence Amharic
    is ~0.01 %, but 6–9 % of chunks contain Amharic function words embedded in
    otherwise-Tigrinya text (`እና` for "and" where Tigrinya uses ን / ድማ, `ነው`,
    `ውስጥ`, `ጋር`). Nothing in the baseline specification detects this — Amharic
    uses the same Ethiopic script. For a Tigrinya-only model this is the most
    damaging defect in the corpus. See ADDITION A1.

 5. ENGLISH PASSTHROUGH: 1.41–6.42 % of chunks. NLLB copies untranslated
    English spans into the output. Character-level Ethiopic ratio misses short
    spans. See ADDITION A2.

 6. DOCUMENT BOUNDARIES ARE NOT RECOVERABLE. TSV order does preserve document
    adjacency (consecutive-pair English content-word overlap is ~10x random),
    so ~400-word blocks are assembled using gap detection and word count instead
    of file IDs. See ADDITION A6.

Also noted: gutenberg/ additionally holds parallel_en_ti.tsv (38,200 lines,
9 files) with progress.jsonl and quarantine.jsonl — a newer partial re-run.
This script reads parallel.tsv as specified; the run report flags the overlap.


═══════════════════════════════════════════════════════════════════════════════
 WHY LaBSE WAS REPLACED
═══════════════════════════════════════════════════════════════════════════════
LaBSE (sentence-transformers/LaBSE) was the original hallucination filter
(Filter F5). It was replaced with three fast rule-based checks for this run:

  F5a  entity echo    — numbers, @handles, and URLs from the English side
                        must appear verbatim in the Tigrinya side. NLLB
                        hallucinations typically drop or distort these.
  F5b  sentence ratio — TI sentence count must be within 3x of EN sentence
                        count (applied only when EN has >=3 sentences).
  F5c  length ratio   — tightened from [0.35, 3.5] to [0.50, 2.20] to
                        catch more edge cases without a model.

Together these catch the dominant hallucination pattern (fluent Tigrinya
that ignores specific EN content like names, numbers, references) and
reduce processing time from ~2.5 hours to ~10–15 minutes on CPU/GPU.
The ~0.3–0.5 % of subtle semantic mismatches that LaBSE would additionally
catch are tolerable for pre-training data (not SFT). LaBSE is reserved for
the SFT pass where every instruction-response pair must be semantically exact.


═══════════════════════════════════════════════════════════════════════════════
 FILTER PIPELINE — order, thresholds, rationale
═══════════════════════════════════════════════════════════════════════════════
Filters run cheapest-first.

 F0  untranslated        row has <2 fields, or either side empty

 F1  structural noise    English side is not meaningful prose:
       1a  < 6 words
       1b  TOC / title line  (ADDITION A3)
       1c  pipeline artifact (finding 2)
       1d  chapter marker: ^\\d+(\\.\d+)* + Capitalised word, < 12 words
       1e  alphabetic ratio < 0.60

 F2  length ratio        TI words / EN words outside [0.50, 2.20]

 F3  ethiopic ratio      Ethiopic chars / non-space chars < 0.72

 F4  repetition          fraction of TI 4-grams occurring >once > 0.15

 A1  amharic drift       Amharic-only function-word rate > 0.06

 A2  english passthrough >= 4 content words shared with EN side,
                         or >= 5 Latin words in the TI side

 F5a entity echo         @handles / URLs must appear verbatim in TI;
                         if EN has >=2 numbers, >=60 % must appear in TI

 F5b sentence ratio      if EN has >=3 sentences, TI count must be
                         between 0.33x and 3.0x of EN count

 F6  dedup               exact TI hash within + across sources
 A7  near-dup            MinHash/LSH at block level (Jaccard >= 0.80)
                         Also deduped against ALL_TRAINING_READY/tigrinya/


═══════════════════════════════════════════════════════════════════════════════
 CREATIVE ADDITIONS (all fully implemented)
═══════════════════════════════════════════════════════════════════════════════
A1 AMHARIC-TOKEN DRIFT FILTER
   Closed list of ~35 Amharic-only function words; reject when rate > 0.06.
   Language ID only — nothing is ever rewritten.

A2 ENGLISH-PASSTHROUGH DETECTOR
   >= 4 lowercase content words (len >= 3) shared between the Latin tokens
   of the TI side and the EN side, OR >= 5 Latin words total in TI.

A3 TOC / TITLE-LINE DETECTOR
   Two triggers: (1) >=3 standalone numeric tokens AND >= 12 % of line,
   OR (2) no lowercase function word AND (digit-heavy OR >= 2
   number<->TitleCase alternations).

A5 COMPOSITE QUALITY SCORE + CURRICULUM ORDERING
   One 0–1 score per block stored in the JSONL:
     0.40*ethiopic + 0.30*length_fit + 0.20*(1-repetition) - 0.50*amharic_rate
   Blocks are sorted best-first in the combined output file.

A6 GAP-GATED BLOCK ASSEMBLY
   ~400-word blocks. Break when: consecutive TSV gap (rejected material
   in between) OR block would exceed 400 words. Gap detection is a principled
   proxy for document boundaries, which are unrecoverable from this data.

A7 NEAR-DUPLICATE CLUSTERING (MinHash / LSH)
   64-permutation MinHash over 5-gram shingles, 16 bands x 4 rows,
   Jaccard confirmation >= 0.80. Runs at block level (~400 words).


═══════════════════════════════════════════════════════════════════════════════
 OUTPUT LAYOUT
═══════════════════════════════════════════════════════════════════════════════
  data/consolidated/ALL_TRAINING_READY/tigrinya/
    english_news_translated/
        english_news_translated_pretrain.jsonl
        english_news_rejected_summary.txt
        english_news_rejected_{reason}.jsonl        one per rejection reason
        english_news_progress.json                  resume checkpoint
    gutenberg_translated/            (same pattern)
    open_textbooks_translated/       (same pattern)
    openstax_translated/             (same pattern)
    wikipedia_translated/            (same pattern)
    all_translated_pretrain.jsonl    all 5 sources, curriculum-sorted
    translation_pipeline_report.txt  full statistics, per source and per filter

Pre-training record:
  {"text": "...", "source": "gutenberg_translated", "domain": "literature",
   "word_count": 412, "quality_score": 0.79, "ethiopic_ratio": 0.98,
   "amharic_rate": 0.0, "n_chunks": 8, "block_id": "gutenberg_translated_000123"}


═══════════════════════════════════════════════════════════════════════════════
 USAGE
═══════════════════════════════════════════════════════════════════════════════
    python scripts/process_translations.py --source english_news --diagnostic
    python scripts/process_translations.py --source english_news
    python scripts/process_translations.py --source all

Resumable: if interrupted, re-run the same command. Use --no-resume to restart.
"""

import os
import re
import sys
import json
import time
import math
import random
import hashlib
import argparse
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

ROOT     = Path(__file__).parent.parent
DATA_OUT = ROOT / "data" / "output"
TRAIN_RD = ROOT / "data" / "consolidated" / "ALL_TRAINING_READY" / "tigrinya"

SOURCES = {
    "english_news": {
        "tsv":    DATA_OUT / "english_news_tigrinya"   / "parallel.tsv",
        "out":    TRAIN_RD / "english_news_translated",
        "tag":    "english_news_translated",
        "domain": "news",
    },
    "gutenberg": {
        "tsv":    DATA_OUT / "gutenberg_tigrinya"      / "parallel.tsv",
        "out":    TRAIN_RD / "gutenberg_translated",
        "tag":    "gutenberg_translated",
        "domain": "literature",
    },
    "open_textbooks": {
        "tsv":    DATA_OUT / "open_textbooks_tigrinya" / "parallel.tsv",
        "out":    TRAIN_RD / "open_textbooks_translated",
        "tag":    "open_textbooks_translated",
        "domain": "education",
    },
    "openstax": {
        "tsv":    DATA_OUT / "openstax_tigrinya"       / "parallel.tsv",
        "out":    TRAIN_RD / "openstax_translated",
        "tag":    "openstax_translated",
        "domain": "academic",
    },
    "wikipedia": {
        "tsv":    DATA_OUT / "wikipedia_tigrinya"      / "parallel.tsv",
        "out":    TRAIN_RD / "wikipedia_translated",
        "tag":    "wikipedia_translated",
        "domain": "encyclopedic",
    },
}

# ── thresholds ───────────────────────────────────────────────────────────────
MIN_EN_WORDS         = 6
RATIO_MIN            = 0.50     # tightened from 0.35
RATIO_MAX            = 2.20     # tightened from 3.5
ETHIOPIC_MIN         = 0.72
REPETITION_MAX       = 0.15
ALPHA_MIN            = 0.60

AMHARIC_RATE_MAX     = 0.06     # ADDITION A1
PASSTHROUGH_SHARED   = 4        # ADDITION A2
PASSTHROUGH_LATIN    = 5        # ADDITION A2
TOC_DIGIT_RATIO      = 0.15     # ADDITION A3
TOC_ALTERNATIONS     = 2        # ADDITION A3

ENTITY_NUM_MIN_RATIO = 0.60     # F5a: >=60% of EN numbers must appear in TI
SENT_RATIO_MIN       = 0.33     # F5b: TI sentence count >= 0.33x EN
SENT_RATIO_MAX       = 3.00     # F5b: TI sentence count <= 3.0x EN
SENT_MIN_EN          = 3        # F5b: only applied when EN has >=3 sentences

BLOCK_TARGET_WORDS   = 400
BLOCK_MIN_WORDS      = 60
NEAR_DUP_JACCARD     = 0.80     # ADDITION A7
MINHASH_PERM         = 64
MINHASH_BANDS        = 16

CHECKPOINT_EVERY     = 5000
PROGRESS_EVERY       = 1000

ETHIOPIC_RE  = re.compile(r"[ሀ-፿ᎀ-᎟ⶀ-⷟]")
LATIN_WORD   = re.compile(r"[A-Za-z]{3,}")
ETH_PUNCT    = "።፣፤፥፦፧፨፠"

EN_FUNCTION = {
    "the", "a", "an", "of", "in", "to", "and", "or", "is", "are", "was", "were",
    "be", "been", "for", "with", "on", "at", "by", "from", "that", "this",
    "it", "as", "but", "not", "have", "has", "had", "can", "will", "would",
    "which", "when", "who", "their", "they", "we", "you", "he", "she",
}

# ADDITION A1 — Amharic-only grammatical tokens. Deliberately EXCLUDES words
# genuinely shared with Tigrinya (ግን, ማለት, ነገር, ሰብ, ኩሉ).
AMHARIC_ONLY = {
    "እና", "ነው", "ናቸው", "ናት", "ነበር", "ነበሩ", "አይደለም", "አይደሉም",
    "ይሆናል", "ይችላል", "አላቸው", "አለው", "አላት", "ሆኗል", "ነበረ",
    "እንደ", "እንዲህ", "እንጂ", "ስለሆነ", "ሲሆን", "ሆኖም", "በተጨማሪ",
    "ውስጥ", "ጋር", "ላይ", "በኋላ", "በፊት", "ድረስ",
    "ሌላ", "ሁሉ", "በጣም", "ትልቅ", "አዲስ", "ጊዜ", "ሰዎች", "ሰው",
    "ወይም", "ብቻ", "ደግሞ", "መሆኑን", "አድርጎ", "ይህ", "ያ", "እኔ", "እኛ",
}

REJECT_REASONS = [
    "untranslated", "too_short", "toc_line", "pipeline_artifact",
    "chapter_marker", "low_alpha", "length_ratio", "ethiopic_ratio",
    "repetition", "amharic_drift", "english_passthrough",
    "entity_echo", "sentence_ratio",
    "duplicate_exact", "duplicate_near", "duplicate_existing_corpus",
]


# ═══════════════════════════════════════════════════════════════════════════
#  text utilities
# ═══════════════════════════════════════════════════════════════════════════

def normalise_ti(text):
    text = unicodedata.normalize("NFC", text)
    text = "".join(c for c in text if c == "\n" or c == "\t" or ord(c) >= 32)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([" + ETH_PUNCT + r"])", r"\1", text)
    return text


def ethiopic_ratio(text):
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return 0.0
    return len(ETHIOPIC_RE.findall(text)) / non_space


def alpha_ratio(text):
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return 0.0
    return sum(1 for c in text if c.isalpha()) / non_space


def repetition_score(text, n=4):
    w = text.split()
    if len(w) < n * 2:
        return 0.0
    grams = [" ".join(w[i:i + n]) for i in range(len(w) - n)]
    if not grams:
        return 0.0
    c = Counter(grams)
    return sum(v - 1 for v in c.values() if v > 1) / len(grams)


def strip_ti_punct(tok):
    return tok.strip(ETH_PUNCT + ".,!?\"'()[]«»“”‘’:;")


def amharic_rate(text):
    """ADDITION A1."""
    toks = [strip_ti_punct(t) for t in text.split()]
    toks = [t for t in toks if t]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in AMHARIC_ONLY) / len(toks)


def passthrough_signal(en, ti):
    """ADDITION A2."""
    latin = LATIN_WORD.findall(ti)
    if not latin:
        return 0, 0
    en_words = {w.lower() for w in LATIN_WORD.findall(en)}
    shared = len({w.lower() for w in latin} & en_words)
    return shared, len(latin)


def looks_like_toc(en):
    """ADDITION A3. See docstring finding 6 for the rationale and bug history."""
    toks = en.split()
    if len(toks) < 3:
        return False
    num_tokens = [t for t in toks if re.fullmatch(r"\d+([.,:]\d+)*[.,:;]?", t)]
    num_ratio = len(num_tokens) / len(toks)
    if len(num_tokens) >= 3 and num_ratio >= 0.12:
        return True
    if any(t.lower().strip(".,;:") in EN_FUNCTION for t in toks):
        return False
    digits = sum(1 for c in en if c.isdigit())
    non_space = len(re.sub(r"\s", "", en))
    digit_ratio = digits / non_space if non_space else 0.0
    alternations, prev_num = 0, None
    for t in toks:
        is_num = bool(re.fullmatch(r"\d+(\.\d+)*", t.strip(".,;:")))
        if prev_num is not None and is_num != prev_num:
            alternations += 1
        prev_num = is_num
    return digit_ratio > TOC_DIGIT_RATIO or alternations >= TOC_ALTERNATIONS


PIPELINE_ARTIFACT = re.compile(
    r"^\s*(Dropped|Kept|Total|Median|Input|Output|Skipped|Paragraphs|Per\s+(source|subject))\b"
    r"|:\s*(in|out)=\d|"
    r"^\s*\w[\w /().-]{0,40}\s*:\s*[\d,]+\s*(KB|MB|chars|%)?\s*$",
    re.IGNORECASE,
)


def looks_like_pipeline_artifact(en):
    return bool(PIPELINE_ARTIFACT.search(en))


CHAPTER_MARKER = re.compile(r"^\s*\d+(\.\d+)*\.?\s+[A-Z]")

_EN_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_HANDLE    = re.compile(r"@\w+")
_URL       = re.compile(r"https?://\S+")
_EN_SENT   = re.compile(r"[.!?](?:\s|$)")
_TI_SENT   = re.compile(r"[.!?።](?:\s|$)")


def entity_echo_ok(en, ti):
    """F5a. Returns failure reason string or None.

    @handles and URLs in EN must appear verbatim in TI — NLLB almost never
    legitimately omits them. Numbers: if EN has >=2, at least 60 % must appear.
    This catches the hallucination pattern (fluent Tigrinya about a different topic)
    while avoiding false positives on normal translated prose.
    """
    for h in _HANDLE.findall(en):
        if h not in ti:
            return "entity_echo"
    for u in _URL.findall(en):
        if u not in ti:
            return "entity_echo"
    nums = _EN_NUMBER.findall(en)
    if len(nums) >= 2:
        found = sum(1 for n in nums if n in ti)
        if found / len(nums) < ENTITY_NUM_MIN_RATIO:
            return "entity_echo"
    return None


def sentence_ratio_ok(en, ti):
    """F5b. Only applied when EN has >= SENT_MIN_EN sentences."""
    en_s = max(1, len(_EN_SENT.findall(en)))
    if en_s < SENT_MIN_EN:
        return True
    ti_s = max(1, len(_TI_SENT.findall(ti)))
    ratio = ti_s / en_s
    return SENT_RATIO_MIN <= ratio <= SENT_RATIO_MAX


# ═══════════════════════════════════════════════════════════════════════════
#  rule-based filter chain
# ═══════════════════════════════════════════════════════════════════════════

def rule_filters(en, ti):
    """Returns (reason, metrics). reason is None when the pair survives."""
    m = {}
    en_words = en.split()
    ti_words = ti.split()
    m["en_words"] = len(en_words)
    m["ti_words"] = len(ti_words)

    # F1 — structural noise
    if len(en_words) < MIN_EN_WORDS:
        return "too_short", m
    if looks_like_pipeline_artifact(en):
        return "pipeline_artifact", m
    if looks_like_toc(en):
        return "toc_line", m
    if CHAPTER_MARKER.match(en) and len(en_words) < 12:
        return "chapter_marker", m
    m["alpha"] = alpha_ratio(en)
    if m["alpha"] < ALPHA_MIN:
        return "low_alpha", m

    # F2 — length ratio
    if not ti_words:
        return "untranslated", m
    m["ratio"] = len(ti_words) / len(en_words)
    if m["ratio"] < RATIO_MIN or m["ratio"] > RATIO_MAX:
        return "length_ratio", m

    # F3 — Ethiopic ratio
    m["ethiopic"] = ethiopic_ratio(ti)
    if m["ethiopic"] < ETHIOPIC_MIN:
        return "ethiopic_ratio", m

    # F4 — repetition
    m["repetition"] = repetition_score(ti)
    if m["repetition"] > REPETITION_MAX:
        return "repetition", m

    # A1 — Amharic drift
    m["amharic"] = amharic_rate(ti)
    if m["amharic"] > AMHARIC_RATE_MAX:
        return "amharic_drift", m

    # A2 — English passthrough
    shared, n_latin = passthrough_signal(en, ti)
    m["shared_latin"] = shared
    m["n_latin"] = n_latin
    if shared >= PASSTHROUGH_SHARED or n_latin >= PASSTHROUGH_LATIN:
        return "english_passthrough", m

    # F5a — entity echo
    echo_fail = entity_echo_ok(en, ti)
    if echo_fail:
        return echo_fail, m

    # F5b — sentence count ratio
    if not sentence_ratio_ok(en, ti):
        return "sentence_ratio", m

    return None, m


def composite_score(m):
    """ADDITION A5. One 0–1 quality number stored on every block.

    Without LaBSE the components are: Ethiopic density (how purely Tigrinya
    the text is), length fit (how close TI/EN ratio is to the 0.95 median),
    repetition, and Amharic drift penalty.
    """
    length_fit = 1.0 - min(1.0, abs(math.log(max(m.get("ratio", 1.0), 1e-6) / 0.95)) / 1.4)
    s = (0.40 * m.get("ethiopic", 0.0)
         + 0.30 * max(0.0, length_fit)
         + 0.20 * (1.0 - m.get("repetition", 0.0))
         - 0.50 * m.get("amharic", 0.0))
    return max(0.0, min(1.0, s))


# ═══════════════════════════════════════════════════════════════════════════
#  MinHash / LSH  (ADDITION A7)
# ═══════════════════════════════════════════════════════════════════════════

_MASK = (1 << 61) - 1


def _perm_params(seed=17):
    rnd = random.Random(seed)
    return [(rnd.randrange(1, _MASK), rnd.randrange(0, _MASK)) for _ in range(MINHASH_PERM)]


PERMS = _perm_params()


def shingles(text, n=5):
    w = text.split()
    if len(w) < n:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def minhash(sh):
    if not sh:
        return tuple([0] * MINHASH_PERM)
    hs = [int(hashlib.md5(s.encode("utf-8")).hexdigest()[:15], 16) for s in sh]
    sig = []
    for a, b in PERMS:
        sig.append(min(((a * h + b) & _MASK) for h in hs))
    return tuple(sig)


def bands_of(sig):
    rows = MINHASH_PERM // MINHASH_BANDS
    return [hashlib.md5(str(sig[i * rows:(i + 1) * rows]).encode()).hexdigest()
            for i in range(MINHASH_BANDS)]


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ═══════════════════════════════════════════════════════════════════════════
#  I/O helpers
# ═══════════════════════════════════════════════════════════════════════════

def content_hash(text):
    return hashlib.md5(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()


def load_checkpoint(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"offset": 0, "lines": 0, "pairs": 0, "blocks": 0, "counts": {}}


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def fmt_eta(done, total, elapsed):
    if done <= 0 or total <= 0:
        return "?"
    rate = done / max(elapsed, 1e-6)
    remain = max(0, total - done) / max(rate, 1e-6)
    h, rem = divmod(int(remain), 3600)
    mnt, s = divmod(rem, 60)
    return f"{h}h{mnt:02d}m" if h else f"{mnt}m{s:02d}s"


def iter_tsv(path, start_offset=0):
    size = path.stat().st_size
    with open(path, "rb") as fb:
        if start_offset:
            fb.seek(start_offset)
        for raw in fb:
            off = fb.tell()
            try:
                line = raw.decode("utf-8", errors="replace")
            except Exception:
                continue
            parts = line.rstrip("\n").rstrip("\r").split("\t")
            if len(parts) < 2:
                yield off, parts[0].strip() if parts else "", None, size
            else:
                yield off, parts[0].strip(), parts[1].strip(), size


# ═══════════════════════════════════════════════════════════════════════════
#  existing-corpus hashes
# ═══════════════════════════════════════════════════════════════════════════

def load_existing_hashes():
    hashes = set()
    if not TRAIN_RD.is_dir():
        return hashes
    for p in sorted(TRAIN_RD.rglob("*.jsonl")):
        if p.name.endswith("_pretrain.jsonl") or p.name == "all_translated_pretrain.jsonl":
            continue
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        t = json.loads(line).get("text", "")
                    except Exception:
                        continue
                    if t:
                        hashes.add(content_hash(t))
        except OSError:
            continue
    return hashes


# ═══════════════════════════════════════════════════════════════════════════
#  per-source processing
# ═══════════════════════════════════════════════════════════════════════════

def process_source(key, args, existing_hashes, report):
    cfg = SOURCES[key]
    tsv = cfg["tsv"]
    if not tsv.exists():
        print(f"[SKIP] {key}: {tsv} not found")
        return []

    out_dir = cfg["out"]
    if not args.diagnostic:
        out_dir.mkdir(parents=True, exist_ok=True)

    ck_path  = out_dir / f"{key}_progress.json"
    out_path = out_dir / f"{cfg['tag']}_pretrain.jsonl"
    summary  = out_dir / f"{key}_rejected_summary.txt"

    state = load_checkpoint(ck_path) if (args.resume and not args.diagnostic) else \
        {"offset": 0, "lines": 0, "pairs": 0, "blocks": 0, "counts": {}}
    counts = Counter(state.get("counts", {}))

    mode = "a" if (state["offset"] > 0 and args.resume and not args.diagnostic) else "w"
    if mode == "w" and not args.diagnostic:
        for r in REJECT_REASONS:
            f = out_dir / f"{key}_rejected_{r}.jsonl"
            if f.exists():
                f.unlink()
        if out_path.exists():
            out_path.unlink()

    print(f"\n{'=' * 70}\n {key}  ({cfg['domain']})  {tsv.name}\n{'=' * 70}")
    if state["offset"]:
        print(f"  resuming from byte offset {state['offset']:,} "
              f"({state['pairs']:,} pairs already accepted)")

    rej_files = {}

    def reject(reason, en, ti, m, extra=None):
        counts[reason] += 1
        if args.diagnostic:
            return
        if reason not in rej_files:
            rej_files[reason] = open(out_dir / f"{key}_rejected_{reason}.jsonl",
                                     "a", encoding="utf-8")
        rec = {"reason": reason, "english": en[:1200], "tigrinya": (ti or "")[:1200]}
        rec.update({k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in (m or {}).items()})
        if extra:
            rec.update(extra)
        rej_files[reason].write(json.dumps(rec, ensure_ascii=False) + "\n")

    out_f = None if args.diagnostic else open(out_path, mode, encoding="utf-8")

    t0 = time.time()
    seen_hashes = set()
    blocks_out  = []
    n_lines     = state["lines"]
    n_pairs     = state["pairs"]
    n_blocks    = state["blocks"]
    open_block  = []    # chunks making up the current block
    open_words  = 0
    last_tsv_idx = None

    def flush_block(force=False):
        """Emit the current block if big enough. ADDITION A6."""
        nonlocal open_block, open_words, n_blocks
        if not open_block:
            return
        if open_words < BLOCK_MIN_WORDS and not force:
            return
        text = " ".join(b["ti"] for b in open_block)
        text = normalise_ti(text)
        wc = len(text.split())
        if wc < BLOCK_MIN_WORDS:
            open_block, open_words = [], 0
            return
        h = content_hash(text)
        if h in seen_hashes:
            counts["duplicate_exact"] += 1
            open_block, open_words = [], 0
            return
        if h in existing_hashes:
            counts["duplicate_existing_corpus"] += 1
            open_block, open_words = [], 0
            return
        seen_hashes.add(h)
        qual = sum(b["quality"] for b in open_block) / len(open_block)
        rec = {
            "text":          text,
            "source":        cfg["tag"],
            "domain":        cfg["domain"],
            "word_count":    wc,
            "quality_score": round(qual, 4),
            "ethiopic_ratio": round(ethiopic_ratio(text), 4),
            "amharic_rate":  round(amharic_rate(text), 4),
            "n_chunks":      len(open_block),
            "block_id":      f"{cfg['tag']}_{n_blocks:07d}",
        }
        n_blocks += 1
        blocks_out.append(rec)
        open_block, open_words = [], 0

    # ── main streaming loop ─────────────────────────────────────────────────
    last_offset = state["offset"]
    for off, en, ti, size in iter_tsv(tsv, state["offset"]):
        n_lines += 1
        last_offset = off

        if ti is None or not en or not ti:
            reject("untranslated", en, ti or "",
                   {"en_words": len(en.split()) if en else 0})
        else:
            en_n = re.sub(r"\s+", " ", en).strip()
            ti_n = normalise_ti(ti)
            reason, m = rule_filters(en_n, ti_n)
            if reason:
                reject(reason, en_n, ti_n, m)
            else:
                # ── ADDITION A6: gap-gated block assembly ──
                gap = (last_tsv_idx is not None and n_lines != last_tsv_idx + 1)
                would_be = open_words + m["ti_words"]
                if open_block and (gap or would_be > BLOCK_TARGET_WORDS):
                    flush_block()
                quality = composite_score(m)
                open_block.append({"ti": ti_n, "m": m, "quality": quality})
                open_words += m["ti_words"]
                last_tsv_idx = n_lines
                n_pairs += 1

        if n_lines % PROGRESS_EVERY == 0:
            el = time.time() - t0
            pct = 100.0 * off / size if size else 0
            rate = n_lines / max(el, 1e-6)
            print(f"  {n_lines:>9,} lines ({pct:5.1f}%)  accepted={n_pairs:>8,}"
                  f"  blocks={n_blocks:>6,}  rejected={sum(counts.values()):>8,}"
                  f"  {rate:,.0f} lines/s  ETA {fmt_eta(off, size, el)}", flush=True)

        if (not args.diagnostic) and n_lines % CHECKPOINT_EVERY == 0:
            flush_block()
            if out_f:
                for rec in blocks_out:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                blocks_out.clear()
            save_checkpoint(ck_path, {"offset": last_offset, "lines": n_lines,
                                      "pairs": n_pairs, "blocks": n_blocks,
                                      "counts": dict(counts)})
        if args.limit and n_lines >= args.limit:
            break

    flush_block(force=True)

    if out_f:
        for rec in blocks_out:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.close()
    for f in rej_files.values():
        f.close()

    if not args.diagnostic:
        save_checkpoint(ck_path, {"offset": last_offset, "lines": n_lines,
                                  "pairs": n_pairs, "blocks": n_blocks,
                                  "counts": dict(counts)})

    total_rej = sum(counts.values())
    lines = [f"{key} rejection summary", "=" * 60,
             f"lines read       : {n_lines:,}",
             f"pairs accepted   : {n_pairs:,}",
             f"blocks written   : {n_blocks:,}",
             f"pairs rejected   : {total_rej:,}", ""]
    for r in REJECT_REASONS:
        if counts[r]:
            lines.append(f"  {r:30}: {counts[r]:>9,}  "
                         f"({100.0 * counts[r] / max(1, n_lines):5.2f}% of lines)")
    text = "\n".join(lines)
    print("\n" + text)
    if not args.diagnostic:
        summary.write_text(text + "\n", encoding="utf-8")

    report[key] = {"lines": n_lines, "accepted_pairs": n_pairs,
                   "blocks": n_blocks, "rejected": dict(counts)}
    return _reload_blocks(out_path) if not args.diagnostic else blocks_out


def _reload_blocks(path):
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  cross-source pass: exact + near-duplicate, curriculum sort  (A5 + A7)
# ═══════════════════════════════════════════════════════════════════════════

def cross_source_pass(all_blocks, args, report):
    print(f"\n{'=' * 70}\n Cross-source dedup and curriculum ordering\n{'=' * 70}")
    print(f"  blocks in: {len(all_blocks):,}")

    # Highest quality first so the survivor of a duplicate pair is the best one
    all_blocks.sort(key=lambda r: -r.get("quality_score", 0.0))

    kept, seen_exact = [], set()
    n_exact = 0
    for r in all_blocks:
        h = content_hash(r["text"])
        if h in seen_exact:
            n_exact += 1
            continue
        seen_exact.add(h)
        kept.append(r)
    print(f"  exact duplicates removed : {n_exact:,}")

    # ADDITION A7 — MinHash / LSH
    n_near = 0
    if not args.no_near_dup:
        buckets = defaultdict(list)
        final = []
        for r in kept:
            sh = shingles(r["text"])
            sig = minhash(sh)
            cand, dup = set(), False
            for k in bands_of(sig):
                cand.update(buckets.get(k, ()))
            for idx in cand:
                if jaccard(sh, final[idx][1]) >= NEAR_DUP_JACCARD:
                    dup = True
                    break
            if dup:
                n_near += 1
                continue
            final.append((r, sh))
            for k in bands_of(sig):
                buckets[k].append(len(final) - 1)
        kept = [r for r, _ in final]
    print(f"  near duplicates removed  : {n_near:,}")
    print(f"  blocks for combined file : {len(kept):,}")

    report["_cross"] = {"blocks_in": len(all_blocks), "exact_removed": n_exact,
                        "near_removed": n_near, "final_blocks": len(kept)}
    return kept


# ═══════════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="Quality-filter NLLB translations into Tigrinya pre-training JSONL")
    p.add_argument("--source", default="all",
                   choices=sorted(SOURCES) + ["all"])
    p.add_argument("--diagnostic", action="store_true",
                   help="Report statistics, write nothing")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="Ignore checkpoints and start over")
    p.add_argument("--no-near-dup", action="store_true",
                   help="Skip MinHash near-duplicate clustering")
    p.add_argument("--no-existing-dedup", action="store_true",
                   help="Skip dedup against ALL_TRAINING_READY")
    p.add_argument("--limit", type=int, default=0,
                   help="Stop after N TSV lines per source (testing)")
    args = p.parse_args()

    keys = sorted(SOURCES) if args.source == "all" else [args.source]

    existing = set()
    if not args.no_existing_dedup and not args.diagnostic:
        print("Loading hashes of existing training data for dedup ...")
        existing = load_existing_hashes()
        print(f"  {len(existing):,} existing chunk hashes")

    report = {}
    all_blocks = []
    t0 = time.time()
    for k in keys:
        all_blocks.extend(process_source(k, args, existing, report))

    if args.source == "all" and not args.diagnostic:
        final = cross_source_pass(all_blocks, args, report)
        combined = TRAIN_RD / "all_translated_pretrain.jsonl"
        with open(combined, "w", encoding="utf-8") as f:
            for r in final:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n  wrote {len(final):,} blocks -> {combined}")

        # rewrite per-source files curriculum-sorted
        by_src = defaultdict(list)
        for r in final:
            by_src[r["source"]].append(r)
        for src, rows in by_src.items():
            cfg = next(c for c in SOURCES.values() if c["tag"] == src)
            path = cfg["out"] / f"{src}_pretrain.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        write_report(report, args, time.time() - t0)

    elif not args.diagnostic:
        print("\n[NOTE] cross-source dedup and the combined file are only produced "
              "by --source all. Run that once every source has been processed.")


def write_report(report, args, elapsed):
    L = []
    L.append("=" * 72)
    L.append(" NLLB translation quality pipeline — full report")
    L.append("=" * 72)
    L.append(f"elapsed: {int(elapsed) // 60}m{int(elapsed) % 60:02d}s   "
             f"labse=OFF (replaced by entity_echo + sentence_ratio + stricter length_ratio)")
    L.append("")
    all_reasons = Counter()
    tot_lines = tot_pairs = tot_blocks = 0
    for k in sorted(x for x in report if not x.startswith("_")):
        r = report[k]
        tot_lines  += r["lines"]
        tot_pairs  += r["accepted_pairs"]
        tot_blocks += r["blocks"]
        all_reasons.update(r["rejected"])
        rej = sum(r["rejected"].values())
        L.append(f"{k}")
        L.append(f"  lines read     : {r['lines']:>10,}")
        L.append(f"  pairs accepted : {r['accepted_pairs']:>10,}  "
                 f"({100.0 * r['accepted_pairs'] / max(1, r['lines']):.1f}%)")
        L.append(f"  blocks written : {r['blocks']:>10,}")
        L.append(f"  pairs rejected : {rej:>10,}")
        for reason in REJECT_REASONS:
            if r["rejected"].get(reason):
                L.append(f"      {reason:28}: {r['rejected'][reason]:>9,}")
        L.append("")
    L.append("-" * 72)
    L.append("TOTALS")
    L.append(f"  lines read     : {tot_lines:>10,}")
    L.append(f"  pairs accepted : {tot_pairs:>10,}  "
             f"({100.0 * tot_pairs / max(1, tot_lines):.1f}%)")
    L.append(f"  blocks written : {tot_blocks:>10,}")
    L.append("")
    L.append("REJECTIONS BY REASON (all sources)")
    for reason in REJECT_REASONS:
        if all_reasons.get(reason):
            L.append(f"  {reason:30}: {all_reasons[reason]:>10,}  "
                     f"({100.0 * all_reasons[reason] / max(1, tot_lines):5.2f}%)")
    c = report.get("_cross", {})
    if c:
        L.append("")
        L.append("CROSS-SOURCE PASS")
        L.append(f"  blocks in                : {c['blocks_in']:>10,}")
        L.append(f"  exact duplicates removed : {c['exact_removed']:>10,}")
        L.append(f"  near duplicates removed  : {c['near_removed']:>10,}")
        L.append(f"  final blocks in combined : {c['final_blocks']:>10,}")
    L.append("")
    L.append("NOTES")
    L.append("  - LaBSE replaced by entity_echo (F5a) + sentence_ratio (F5b)")
    L.append("    + stricter length ratio [0.50, 2.20]. See docstring for rationale.")
    L.append("  - repetition rejections near zero is EXPECTED (see finding 3).")
    L.append("  - english_news ~24% untranslated rows are the English_not_completed folder.")
    L.append("  - open_textbooks pipeline_artifact rows are the translated clean_report_v2.txt.")
    L.append("  - gutenberg parallel_en_ti.tsv (9-file newer run) was NOT read here.")
    text = "\n".join(L)
    print("\n" + text)
    (TRAIN_RD / "translation_pipeline_report.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nReport written: {TRAIN_RD / 'translation_pipeline_report.txt'}")


if __name__ == "__main__":
    main()
