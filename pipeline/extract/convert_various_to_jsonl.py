"""
convert_various_to_jsonl.py — Various_s2 / Various_left_s2: .txt -> JSONL -> cleaned
=======================================================================================
Group B of the 5-source LLM-assist extension. These two folders are still raw
.txt (they carry a `Cleaned_` prefix from an earlier hand pass, but were never
chunked, never converted to JSONL, and never run through the v2 corrector).

This script does BOTH stages in one pass so the intermediate never drifts:

  Stage A  txt -> chunks -> {source}_raw.jsonl
           Chunking is the project's existing convention, taken verbatim from
           convert_telegram_s2_completed.py (which is what produced
           telegram_s2_training_ready.jsonl):
             • whitespace reflowed to single spaces
             • split at Ge'ez/Latin sentence boundaries  (?<=[.!?።])\\s+
             • accumulate to 150..500 chars per chunk
             • drop chunks < 150 chars or < 50 % Ethiopic characters
             • drop repetitive chunks (>30 % repeated 4-grams)
             • drop '�'-corrupted tokens, then cross-file dedup by md5

  Stage B  chunks -> {source}_CLEANED_v2.jsonl + {source}_excluded_unfixable_v2.jsonl
           Same two correction mechanisms as clean_telegram_corpus_v2.py
           (self-bootstrapped, no external dictionary):
             • same-row / confirmed-pair confusable correction
             • dynamic-programming word segmentation for merged blobs
           A chunk that still contains an unresolved uncommon glyph is written
           to the excluded file, which is the input to script 52.


WHAT WAS ADAPTED FOR THESE SOURCES (and why — do not "restore" these to the
telegram_s2 values without re-measuring)
────────────────────────────────────────────────────────────────────────────
 1. COMMON-GLYPH THRESHOLD IS NOW A RATE, NOT AN ABSOLUTE COUNT.
    clean_telegram_corpus_v2.py uses `glyph_freq >= 1000`. That constant was
    calibrated on telegram_s2, which has 9.82 M Ethiopic glyph occurrences —
    i.e. an implied rate of 1.02e-4. Various_s2 has ~1.4 M and Various_left_s2
    ~4.5 M, so a flat 1000 marks perfectly ordinary Tigrinya letters as
    "uncommon" and every chunk trips the exclusion trigger. Measured on the
    Group A files, the flat constant flags 92–100 % of chunks; the rate-based
    equivalent flags 30–55 %. Threshold here = corpus_glyphs * GLYPH_RATE,
    floored at MIN_GLYPH_ABS so a tiny corpus cannot produce a silly bar.

 2. MERGE_MIN_LENGTH lowered 12 -> 10.
    The real merges in this content are shorter than telegram book prose:
    "ነዚሞጁልከመይ" (9), "እዚጥራዝእዙይኣብ" (11), "እዚሞጁልካብሞጁልሓደ" (13). A bar of 12
    silently skips the first two. Lowering it is safe because segmentation
    acceptance is unchanged: every piece must be in the trusted vocabulary and
    there must be at least SEGMENTATION_MIN_PIECES of them.

 3. SEGMENTATION_MIN_PIECE_FREQ is rate-scaled for the same reason as (1).
    A flat 30 on a 4.5 K-chunk corpus leaves almost no trusted vocabulary.

 4. --global-vocab-files (new).
    Various_s2 is only ~4.5 K chunks — too small to bootstrap a good trusted
    vocabulary from itself. Extra cleaned JSONL files can be folded into the
    frequency table used for segmentation and candidate scoring. Text from
    those files is NEVER written to the output; it only informs the counts.

 5. AMHARIC ROUTING (new, and specific to Various_left_s2).
    These folders contain bilingual material — Tigrinya proverbs printed with
    their Amharic equivalents, and an English/Tigrinya/Italian phrasebook.
    Amharic is written in the same Ethiopic script, so the 50 %-Ethiopic ratio
    filter cannot see it: measured 0.2 % (Various_s2) and 0.4 %
    (Various_left_s2) of chunks are predominantly Amharic. For a Tigrinya-only
    model that is contamination. Detection is a closed list of ~40 Amharic
    grammatical function words (AMHARIC_FUNCTION_WORDS) — this is language
    identification, NOT dictionary-based word correction, and nothing is ever
    rewritten by it. Suspected chunks are DIVERTED to
    {source}_suspected_amharic.jsonl, never deleted, so the call is auditable
    and reversible. Use --keep-amharic to disable the diversion.

Originals are never modified. Every output is a new file.

Inputs
──────
  data/cleaned/final/tigrinya/Various_s2/*.txt          (71 files)
  data/cleaned/final/tigrinya/Various_left_s2/*.txt     (75 files)

Outputs (per source, in that source's own folder)
─────────────────────────────────────────────────
  {source}_raw.jsonl                    chunked, filtered, deduped
  {source}_CLEANED_v2.jsonl             corrections applied, no residual corruption
  {source}_excluded_unfixable_v2.jsonl  -> feed to prepare_llm_assist_multi.py
  {source}_corrections_log_v2.jsonl     every correction, for spot-checking
  {source}_suspected_amharic.jsonl      diverted bilingual/Amharic chunks
  {source}_convert_report.json          all counts + the thresholds actually used

Usage
─────
    # ALWAYS look at the diagnostic before trusting a run
    python scripts/convert_various_to_jsonl.py --source various_s2 --diagnostic
    python scripts/convert_various_to_jsonl.py --source various_s2 --run
    python scripts/convert_various_to_jsonl.py --source various_left_s2 --run

    # recommended: borrow vocabulary from the larger cleaned corpora
    python scripts/convert_various_to_jsonl.py --source various_s2 --run \\
        --global-vocab-files \\
          data/cleaned/final/tigrinya/telegram_s2/telegram_s2_CLEANED_v2.jsonl \\
          data/consolidated/ALL_TRAINING_READY/tigrinya/Chilot_Laws/chilot_laws_training_ready.jsonl

On the server:
    /opt/conda/bin/conda run --no-capture-output -n training python -u \\
        convert_various_to_jsonl.py --source various_s2 --run
"""

import re
import sys
import json
import hashlib
import argparse
import statistics
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent.parent

SOURCES = {
    "various_s2": {
        "txt_dir": ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Various_s2",
        "out_dir": ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Various_s2",
        "tag": "Various_s2",
    },
    "various_left_s2": {
        "txt_dir": ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Various_left_s2",
        "out_dir": ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Various_left_s2",
        "tag": "Various_left_s2",
    },
}

# ── chunking: identical to convert_telegram_s2_completed.py ──────────────────
CHUNK_MIN_CHARS   = 150
CHUNK_MAX_CHARS   = 500
MIN_ETHIOPIC_RATIO = 0.5
REPETITION_THRESHOLD = 0.3
ETHIOPIC_RE = re.compile(r"[ሀ-፿ᎀ-᎟]")

# ── correction thresholds ────────────────────────────────────────────────────
ETHIOPIC_RANGES         = [(0x1200, 0x137F), (0x1380, 0x139F)]
ETHIOPIC_NUMERAL_RANGE  = (0x1369, 0x137C)
PUNCT_CODEPOINTS        = [0x1361, 0x1362, 0x1363, 0x1364, 0x1365, 0x1366]
PUNCT_CHARS             = set(chr(cp) for cp in PUNCT_CODEPOINTS) | set(".,!?")

# telegram_s2: 1000 absolute over 9,818,613 Ethiopic glyph occurrences
GLYPH_RATE       = 1000 / 9_818_613
MIN_GLYPH_ABS    = 25
# telegram_s2: 30 absolute over 1,284,093 word tokens
PIECE_FREQ_RATE  = 30 / 1_284_093
MIN_PIECE_FREQ   = 5

DEFAULT_RATIO_THRESHOLD             = 150.0
DEFAULT_CONFIRMED_PAIR_RATIO_THRESHOLD = 8.0
DEFAULT_MIN_CANDIDATE_FREQ          = 20
DEFAULT_MAX_ORIGINAL_FREQ           = 50
DEFAULT_MERGE_MIN_LENGTH            = 10   # 12 on telegram_s2 — see header note 2
DEFAULT_SEGMENTATION_MIN_PIECES     = 3

# Copied verbatim from clean_telegram_corpus_v2.py — escapes, never glyphs.
CONFIRMED_PAIRS = [
    ("\u12ef", "\u12f0"),
    ("\u1207", "\u1208"),
    ("\u12d2", "\u12d3"),
    ("\u12dc", "\u12dd"),
    ("\u12b6", "\u12b8"),
    ("\u12f4", "\u12f5"),
    ("\u12d7", "\u12d8"),
    ("\u1308", "\u130d"),
    ("\u12a8", "\u12ad"),
    ("\u12c9", "\u12cd"),
    ("\u12d8", "\u12dd"),
    ("\u1347", "\u1348"),
    ("\u05db", "\u12a8"),
]
SUSPECTED_GRAMMAR_PAIRS = [
    ("\u12a0", "\u12a5"),
    ("\u1271", "\u1275"),
    ("\u1230", "\u1235"),
    ("\u12a0", "\u12a3"),
    ("\u120b", "\u12a3"),
    ("\u1260", "\u1265"),
    ("\u1273", "\u1275"),
    ("\u12dd", "\u1265"),
    ("\u1208", "\u120d"),
    ("\u1295", "\u1265"),
    ("\u120c", "\u120d"),
    ("\u1209", "\u120d"),
    ("\u1295", "\u12ed"),
    ("\u1275", "\u12ed"),
    ("\u1263", "\u1265"),
    ("\u1229", "\u122d"),
    ("\u1261", "\u1265"),
    ("\u120e", "\u1208"),
]

# Amharic grammatical function words. Language ID only — never used to rewrite
# a word. Kept deliberately short and purely grammatical (copulas, pronouns,
# conjunctions, postpositions) so it cannot accidentally match Tigrinya
# content vocabulary. See header note 5.
AMHARIC_FUNCTION_WORDS = {
    "ነው", "ናቸው", "ናት", "ነበር", "ነበሩ", "አይደለም", "አይደሉም", "ይሆናል", "ሆነ",
    "አለ", "አለው", "አላት", "አልነበረም", "ይላል", "አሉ", "ብሎ", "ተብሎ",
    "እንደ", "እንዲህ", "እንጂ", "ግን", "ስለ", "ብቻ", "ደግሞ", "ወይም", "እና",
    "ይህ", "ይህም", "ያ", "እኔ", "እኛ", "እርሱ", "እርሷ", "እነሱ", "አንተ", "አንቺ",
    "ላይ", "ውስጥ", "ጋር", "በኋላ", "በፊት", "ድረስ", "ሁሉ", "ሰው", "ነገር",
    "ማለት", "ሲሆን", "ስለሆነ", "እስከ", "ከሆነ",
}
AMHARIC_MIN_HITS  = 3
AMHARIC_MIN_RATE  = 0.045   # >=4.5 % of tokens are Amharic function words


# ═══════════════════════════════════════════════════════════════════════════
#  primitives
# ═══════════════════════════════════════════════════════════════════════════

def is_ethiopic(ch):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ETHIOPIC_RANGES)


def is_ethiopic_numeral(ch):
    return ETHIOPIC_NUMERAL_RANGE[0] <= ord(ch) <= ETHIOPIC_NUMERAL_RANGE[1]


def is_ethiopic_syllable(ch):
    return is_ethiopic(ch) and not is_ethiopic_numeral(ch)


def strip_punct(word):
    return "".join(c for c in word if c not in PUNCT_CHARS)


def ethiopic_row_candidates(ch):
    if not is_ethiopic_syllable(ch):
        return []
    row_base = ((ord(ch) - 0x1200) // 8) * 8 + 0x1200
    return [chr(row_base + i) for i in range(7)]


def content_hash(text):
    return hashlib.md5(re.sub(r"\s+", " ", text).strip().encode("utf-8")).hexdigest()


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def remove_corrupted_words(text):
    return " ".join(t for t in text.split() if "�" not in t)


def is_mostly_ethiopic(text, min_ratio=MIN_ETHIOPIC_RATIO):
    if not text.strip():
        return False
    non_space = len(re.sub(r"\s", "", text))
    if non_space == 0:
        return False
    return (len(ETHIOPIC_RE.findall(text)) / non_space) >= min_ratio


def is_repetitive(text, threshold=REPETITION_THRESHOLD):
    words = text.split()
    if len(words) < 8:
        return False
    grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 4)]
    if not grams:
        return False
    counts = Counter(grams)
    return (sum(c - 1 for c in counts.values() if c > 1) / len(grams)) > threshold


def count_long_tokens(text, max_len=15):
    n = 0
    for t in text.split():
        if len(re.sub(r"[፡።፣፤፥፦!?\.\,]", "", t)) > max_len:
            n += 1
    return n


def chunk_long_text(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    sentences = re.split(r"(?<=[.!?።])\s+", text)
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) > max_chars and current:
            if len(current) >= min_chars:
                chunks.append(current.strip())
            current = sent
        else:
            current = (current + " " + sent).strip()
    if len(current) >= min_chars:
        chunks.append(current.strip())
    return chunks


def amharic_score(text):
    """(hits, rate). Language ID only — see header note 5."""
    toks = [strip_punct(t) for t in text.split()]
    toks = [t for t in toks if t]
    if not toks:
        return 0, 0.0
    hits = sum(1 for t in toks if t in AMHARIC_FUNCTION_WORDS)
    return hits, hits / len(toks)


def looks_amharic(text):
    hits, rate = amharic_score(text)
    return hits >= AMHARIC_MIN_HITS and rate >= AMHARIC_MIN_RATE


# ═══════════════════════════════════════════════════════════════════════════
#  Stage A — txt -> chunks
# ═══════════════════════════════════════════════════════════════════════════

def build_chunks(txt_dir, tag, stats, keep_amharic):
    """Returns (records, amharic_records). Neither list is written yet."""
    files = sorted(txt_dir.glob("*.txt"))
    if not files:
        sys.exit(f"[ERROR] no .txt files in {txt_dir}")

    seen = set()
    records, amharic = [], []

    for path in files:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"  [WARN] cannot read {path.name}: {e}")
            continue
        stats["files"] += 1

        for chunk in chunk_long_text(clean_text(raw)):
            if "�" in chunk:
                fixed = remove_corrupted_words(chunk)
                if fixed != chunk:
                    stats["corruption_token_removed"] += 1
                chunk = fixed

            if len(chunk) < CHUNK_MIN_CHARS or not is_mostly_ethiopic(chunk):
                stats["dropped_short_or_non_ethiopic"] += 1
                continue
            if is_repetitive(chunk):
                stats["dropped_repetitive"] += 1
                continue

            h = content_hash(chunk)
            if h in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(h)

            rec = {
                "text": chunk,
                "source": f"{tag}:{path.stem}",
                "long_token_count": count_long_tokens(chunk),
            }

            if not keep_amharic and looks_amharic(chunk):
                hits, rate = amharic_score(chunk)
                rec_a = dict(rec)
                rec_a["amharic_function_word_hits"] = hits
                rec_a["amharic_function_word_rate"] = round(rate, 4)
                amharic.append(rec_a)
                stats["diverted_suspected_amharic"] += 1
                continue

            records.append(rec)
            stats["chunks"] += 1

    return records, amharic


# ═══════════════════════════════════════════════════════════════════════════
#  Vocabulary
# ═══════════════════════════════════════════════════════════════════════════

def load_jsonl(path):
    out = []
    if not Path(path).exists():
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


def build_frequency_tables(records, global_vocab_files):
    """Word frequencies and glyph frequencies. Global files widen the counts
    only — none of their text reaches the output."""
    word_freq, glyph_freq = Counter(), Counter()

    def absorb(text):
        for tok in text.split():
            core = strip_punct(tok)
            if core:
                word_freq[core] += 1
        for ch in text:
            if is_ethiopic(ch):
                glyph_freq[ch] += 1

    for r in records:
        absorb(r.get("text", ""))
    own_words = sum(word_freq.values())
    own_glyphs = sum(glyph_freq.values())

    for gp in global_vocab_files or []:
        p = Path(gp)
        if not p.is_absolute():
            p = ROOT / gp
        n = 0
        for r in load_jsonl(p):
            absorb(r.get("text", ""))
            n += 1
        print(f"    + global vocab {p.name}: {n:,} chunks")

    return word_freq, glyph_freq, own_words, own_glyphs


def derive_thresholds(glyph_freq, word_freq, args):
    """Rate-scaled equivalents of telegram_s2's absolute constants."""
    total_glyphs = sum(glyph_freq.values())
    total_words  = sum(word_freq.values())
    glyph_thr = args.glyph_threshold if args.glyph_threshold else \
        max(MIN_GLYPH_ABS, int(total_glyphs * GLYPH_RATE))
    piece_thr = args.segmentation_min_piece_freq if args.segmentation_min_piece_freq else \
        max(MIN_PIECE_FREQ, int(total_words * PIECE_FREQ_RATE))
    return glyph_thr, piece_thr, total_glyphs, total_words


# ═══════════════════════════════════════════════════════════════════════════
#  Stage B — correction (mirrors clean_telegram_corpus_v2.py)
# ═══════════════════════════════════════════════════════════════════════════

def generate_confusable_candidates(word):
    positions = [i for i, c in enumerate(word) if is_ethiopic(c)]
    candidates = {}

    def consider(cand, tag):
        if cand == word:
            return
        if candidates.get(cand) != "confirmed":
            candidates[cand] = tag

    # generic same-row, stem-internal only (never the final character —
    # Tigrinya marks possession/number/person by final-vowel alternation)
    for i in positions:
        if i == len(word) - 1:
            continue
        ch = word[i]
        for repl in ethiopic_row_candidates(ch):
            if repl == ch:
                continue
            if (ch, repl) in SUSPECTED_GRAMMAR_PAIRS or (repl, ch) in SUSPECTED_GRAMMAR_PAIRS:
                continue
            consider(word[:i] + repl + word[i + 1:], "generic")

    for i in positions:
        ch = word[i]
        for rare, common in CONFIRMED_PAIRS:
            if ch == rare:
                consider(word[:i] + common + word[i + 1:], "confirmed")
            elif ch == common:
                consider(word[:i] + rare + word[i + 1:], "confirmed")

    for rare, common in CONFIRMED_PAIRS:
        if rare in word:
            consider(word.replace(rare, common), "confirmed")
        if common in word:
            consider(word.replace(common, rare), "confirmed")

    combined, applied = word, False
    for rare, common in CONFIRMED_PAIRS:
        if rare in combined:
            combined = combined.replace(rare, common)
            applied = True
    if applied:
        consider(combined, "confirmed")

    return candidates


def try_confusable_correction(word, word_freq, common_glyphs, args):
    core = strip_punct(word)
    trailing = word[len(core):]
    freq = word_freq.get(core, 0)

    contains_rare_glyph = any(is_ethiopic(c) and c not in common_glyphs for c in core)
    if not contains_rare_glyph and freq > args.max_original_freq:
        return None

    best, best_freq, best_tag, tied = None, 0, None, False
    for cand, tag in generate_confusable_candidates(core).items():
        f = word_freq.get(cand, 0)
        if f < args.min_candidate_freq:
            continue
        if f > best_freq:
            best, best_freq, best_tag, tied = cand, f, tag, False
        elif f == best_freq and f > 0:
            tied = True

    if best is None or tied:
        return None
    if contains_rare_glyph:
        return best + trailing

    threshold = args.confirmed_ratio_threshold if best_tag == "confirmed" else args.ratio_threshold
    if freq > 0 and best_freq / freq < threshold:
        return None
    if freq == 0 and best_freq < args.min_candidate_freq:
        return None
    return best + trailing


def try_word_segmentation(word, trusted_words, min_length, min_pieces):
    core = strip_punct(word)
    if len(core) < min_length or core in trusted_words:
        return None
    n = len(core)
    dp = [None] * (n + 1)
    dp[0] = []
    for i in range(1, n + 1):
        for j in range(max(0, i - 20), i):
            if dp[j] is None:
                continue
            piece = core[j:i]
            if piece in trusted_words:
                if dp[i] is None or len(dp[j]) + 1 < len(dp[i]):
                    dp[i] = dp[j] + [piece]
    if dp[n] is None or len(dp[n]) < min_pieces:
        return None
    return " ".join(dp[n])


# ═══════════════════════════════════════════════════════════════════════════
#  Diagnostic
# ═══════════════════════════════════════════════════════════════════════════

def run_diagnostic(cfg, args):
    stats = Counter()
    records, amharic = build_chunks(cfg["txt_dir"], cfg["tag"], stats, args.keep_amharic)
    print(f"\nStage A: {stats['files']} files -> {len(records):,} chunks")
    for k in ("dropped_short_or_non_ethiopic", "dropped_repetitive",
              "dropped_duplicate", "corruption_token_removed",
              "diverted_suspected_amharic"):
        print(f"  {k:32}: {stats[k]:,}")

    word_freq, glyph_freq, own_w, own_g = build_frequency_tables(records, args.global_vocab_files)
    glyph_thr, piece_thr, tot_g, tot_w = derive_thresholds(glyph_freq, word_freq, args)
    print(f"\nVocabulary: {len(word_freq):,} forms  ({own_w:,} own tokens, {tot_w:,} incl. global)")
    print(f"Glyphs    : {len(glyph_freq)} distinct ({own_g:,} own occurrences, {tot_g:,} incl. global)")
    print(f"\nDERIVED THRESHOLDS (rate-scaled from telegram_s2 — see header note 1)")
    print(f"  common-glyph threshold      : {glyph_thr}      (flat 1000 would be wrong here)")
    print(f"  segmentation min piece freq : {piece_thr}      (flat 30 on telegram_s2)")
    common = {g for g, n in glyph_freq.items() if n >= glyph_thr}
    print(f"  glyphs considered common    : {len(common)} / {len(glyph_freq)}")

    trusted = {w for w, f in word_freq.items()
               if f >= piece_thr and len(w) >= 2
               and all(is_ethiopic(c) and c in common for c in w)}
    print(f"  trusted (segmentable) words : {len(trusted):,}")

    would_exclude = sum(
        1 for r in records
        if any((not c.isascii()) and not (is_ethiopic(c) and c in common)
               for c in strip_punct(r["text"]))
    )
    print(f"\nChunks that would go to the LLM-assist pass: {would_exclude:,} "
          f"({100 * would_exclude / max(1, len(records)):.1f}%)")
    if would_exclude / max(1, len(records)) > 0.85:
        print("  [WARNING] >85 % flagged — the glyph threshold is probably still too")
        print("            strict for this corpus. Add --global-vocab-files or set")
        print("            --glyph-threshold explicitly before running --run.")

    seg_hits = sum(
        1 for r in records for t in r["text"].split()
        if try_word_segmentation(strip_punct(t), trusted,
                                 args.merge_min_length, args.segmentation_min_pieces)
    )
    print(f"Tokens the segmenter would split: {seg_hits:,}")
    lens = [len(r["text"]) for r in records]
    if lens:
        print(f"Chunk length: median={statistics.median(lens):.0f} max={max(lens)}")
    print("\nReview the above, then re-run with --run.")


# ═══════════════════════════════════════════════════════════════════════════
#  Run
# ═══════════════════════════════════════════════════════════════════════════

def run(cfg, args):
    out_dir = cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    src = args.source

    f_raw       = out_dir / f"{src}_raw.jsonl"
    f_clean     = out_dir / f"{src}_CLEANED_v2.jsonl"
    f_excluded  = out_dir / f"{src}_excluded_unfixable_v2.jsonl"
    f_log       = out_dir / f"{src}_corrections_log_v2.jsonl"
    f_amharic   = out_dir / f"{src}_suspected_amharic.jsonl"
    f_report    = out_dir / f"{src}_convert_report.json"

    stats = Counter()
    print("Stage A: converting .txt -> chunks ...")
    records, amharic = build_chunks(cfg["txt_dir"], cfg["tag"], stats, args.keep_amharic)
    print(f"  {stats['files']} files -> {len(records):,} chunks "
          f"({stats['diverted_suspected_amharic']:,} diverted as Amharic)")

    with open(f_raw, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f_amharic, "w", encoding="utf-8") as f:
        for r in amharic:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\nStage B: building vocabulary ...")
    word_freq, glyph_freq, own_w, own_g = build_frequency_tables(records, args.global_vocab_files)
    glyph_thr, piece_thr, tot_g, tot_w = derive_thresholds(glyph_freq, word_freq, args)
    common_glyphs = {g for g, n in glyph_freq.items() if n >= glyph_thr}
    trusted_words = {w for w, f in word_freq.items()
                     if f >= piece_thr and len(w) >= 2
                     and all(is_ethiopic(c) and c in common_glyphs for c in w)}
    print(f"  common-glyph threshold={glyph_thr}  piece-freq threshold={piece_thr}")
    print(f"  {len(common_glyphs)} common glyphs, {len(trusted_words):,} trusted words")

    print("\nStage B: correcting ...")
    seen_hashes = set()
    accepted = excluded = conf_fix = seg_fix = dup = 0

    with open(f_clean, "w", encoding="utf-8") as out_f, \
         open(f_excluded, "w", encoding="utf-8") as exc_f, \
         open(f_log, "w", encoding="utf-8") as log_f:

        for i, rec in enumerate(records):
            new_tokens, unresolved = [], False
            for tok in rec["text"].split():
                core = strip_punct(tok)
                trailing = tok[len(core):]

                seg = try_word_segmentation(core, trusted_words,
                                            args.merge_min_length,
                                            args.segmentation_min_pieces)
                if seg:
                    new_tokens.append(seg + trailing)
                    seg_fix += 1
                    log_f.write(json.dumps(
                        {"chunk": i, "method": "segmentation",
                         "before": tok, "after": seg + trailing},
                        ensure_ascii=False) + "\n")
                    continue

                fixed = try_confusable_correction(tok, word_freq, common_glyphs, args)
                if fixed:
                    new_tokens.append(fixed)
                    conf_fix += 1
                    log_f.write(json.dumps(
                        {"chunk": i, "method": "confusable",
                         "before": tok, "after": fixed},
                        ensure_ascii=False) + "\n")
                    continue

                if core and any((not c.isascii()) and
                                not (is_ethiopic(c) and c in common_glyphs) for c in core):
                    unresolved = True
                new_tokens.append(tok)

            new_text = re.sub(r"\s+", " ", " ".join(new_tokens)).strip()
            rec_out = dict(rec)
            rec_out["text"] = new_text

            if unresolved:
                exc_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                excluded += 1
                continue

            h = content_hash(new_text)
            if h in seen_hashes:
                dup += 1
                continue
            seen_hashes.add(h)
            out_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            accepted += 1

            if (i + 1) % 2000 == 0:
                print(f"  {i + 1:,}/{len(records):,} ...")

    report = {
        "source": src,
        "txt_files": stats["files"],
        "chunks_built": len(records),
        "dropped_short_or_non_ethiopic": stats["dropped_short_or_non_ethiopic"],
        "dropped_repetitive": stats["dropped_repetitive"],
        "dropped_duplicate_at_chunking": stats["dropped_duplicate"],
        "diverted_suspected_amharic": stats["diverted_suspected_amharic"],
        "thresholds": {
            "glyph_common_threshold": glyph_thr,
            "segmentation_min_piece_freq": piece_thr,
            "merge_min_length": args.merge_min_length,
            "segmentation_min_pieces": args.segmentation_min_pieces,
            "ratio_threshold": args.ratio_threshold,
            "confirmed_ratio_threshold": args.confirmed_ratio_threshold,
            "global_vocab_files": list(args.global_vocab_files or []),
        },
        "vocabulary": {
            "forms": len(word_freq), "own_tokens": own_w, "total_tokens": tot_w,
            "common_glyphs": len(common_glyphs), "trusted_words": len(trusted_words),
        },
        "accepted": accepted,
        "excluded_for_llm_assist": excluded,
        "duplicates_after_correction": dup,
        "confusable_fixes": conf_fix,
        "segmentation_fixes": seg_fix,
    }
    f_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== {src} done ===")
    print(f"  chunks built                 : {len(records):,}")
    print(f"  accepted (clean)             : {accepted:,}")
    print(f"  excluded -> LLM assist       : {excluded:,}")
    print(f"  suspected Amharic (diverted) : {stats['diverted_suspected_amharic']:,}")
    print(f"  confusable fixes             : {conf_fix:,}")
    print(f"  segmentation fixes           : {seg_fix:,}")
    print(f"\n  {f_raw}\n  {f_clean}\n  {f_excluded}\n  {f_amharic}\n  {f_report}")
    print(f"\nNext:  python scripts/prepare_llm_assist_multi.py --source {src} \\")
    print(f"           --excluded-file {f_excluded} --cleaned-file {f_clean}")


def main():
    p = argparse.ArgumentParser(description="Various_s2 / Various_left_s2: txt -> JSONL -> cleaned")
    p.add_argument("--source", required=True, choices=sorted(SOURCES))
    p.add_argument("--diagnostic", action="store_true", help="Report only, write nothing")
    p.add_argument("--run", action="store_true", help="Write all outputs")
    p.add_argument("--global-vocab-files", nargs="*", default=[],
                   help="Extra cleaned JSONL files to widen the vocabulary (counts only)")
    p.add_argument("--keep-amharic", action="store_true",
                   help="Do not divert suspected-Amharic chunks")
    p.add_argument("--glyph-threshold", type=int, default=None,
                   help="Override the rate-derived common-glyph threshold")
    p.add_argument("--segmentation-min-piece-freq", type=int, default=None,
                   help="Override the rate-derived trusted-word frequency bar")
    p.add_argument("--merge-min-length", type=int, default=DEFAULT_MERGE_MIN_LENGTH)
    p.add_argument("--segmentation-min-pieces", type=int, default=DEFAULT_SEGMENTATION_MIN_PIECES)
    p.add_argument("--ratio-threshold", type=float, default=DEFAULT_RATIO_THRESHOLD)
    p.add_argument("--confirmed-ratio-threshold", type=float,
                   default=DEFAULT_CONFIRMED_PAIR_RATIO_THRESHOLD)
    p.add_argument("--min-candidate-freq", type=int, default=DEFAULT_MIN_CANDIDATE_FREQ)
    p.add_argument("--max-original-freq", type=int, default=DEFAULT_MAX_ORIGINAL_FREQ)
    args = p.parse_args()

    cfg = SOURCES[args.source]
    if not cfg["txt_dir"].is_dir():
        sys.exit(f"[ERROR] not found: {cfg['txt_dir']}")

    if args.diagnostic:
        run_diagnostic(cfg, args)
    elif args.run:
        run(cfg, args)
    else:
        p.error("Pass --diagnostic first, review the thresholds, then --run")


if __name__ == "__main__":
    main()
