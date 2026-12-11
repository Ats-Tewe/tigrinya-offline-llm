"""
`translate_multi_source_pretraining`: Multi-Source Amharic Pretraining Text -> Tigrinya (Diversity Sampling)
====================================================================================
Rather than exhaustively translating one 707,242-record dataset (a multi-day
GPU commitment for a single register of text), this samples a capped,
proportioned mix across SEVERAL Amharic sources -- closing the Amharic/
Tigrinya pretraining-volume gap while adding register diversity a single
source cannot provide on its own.

Sources sampled (proportions configurable below):
  - amharic_corpus.jsonl        (news/current-affairs register, HF cache)
  - Amharic News dataset        (news register, HF cache)
  - Local OCR'd History books   (literary/historical register, already on disk)
  - Local OCR'd Fiction books   (narrative/literary register, already on disk)
  - Local OCR'd Biography books (narrative/biographical register, already on disk)

Follows the proven `translate_quran_nllb`-35 pattern: NLLB-200, no_repeat_ngram_size=3
from the start, checkpoint/resume, REAL measured throughput reported live
(not a pre-promised time estimate, since actual speed depends on your
specific hardware).

Output:
  data/cleaned/final/tigrinya/Pretraining_synthetic/multi_source_tigrinya.jsonl
  data/parallel/AM_TI_MultiSource.tsv
  (checkpoint: .ckpt_multi_source.json in the same output folder)

Usage:
    python scripts\\translate_multi_source_pretraining.py --dry-run
    python scripts\\translate_multi_source_pretraining.py --target-chars 25000000
    python scripts\\translate_multi_source_pretraining.py --batch-size 24
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Pretraining_synthetic"
PARALLEL_DIR = ROOT / "data" / "parallel"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PARALLEL_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "multi_source_tigrinya.jsonl"
QUARANTINE_FILE = OUTPUT_DIR / "multi_source_tigrinya_quarantine.jsonl"
TSV_FILE = PARALLEL_DIR / "AM_TI_MultiSource.tsv"
CHECKPOINT_FILE = OUTPUT_DIR / ".ckpt_multi_source.json"

# Default total character budget across ALL sources combined.
# Adjust with --target-chars based on observed throughput after --dry-run.
DEFAULT_TARGET_CHARS = 25_000_000

# Proportion of the budget drawn from each source -- tune for the register
# balance you want. Local book folders need no download and add the most
# stylistic diversity relative to the HF news-style datasets.
SOURCE_WEIGHTS = {
    "amharic_corpus_hf": 0.35,
    "amharic_news_hf": 0.15,
    "local_history_books": 0.20,
    "local_fiction_books": 0.15,
    "local_biography_books": 0.15,
}

LOCAL_BOOK_DIRS = {
    "local_history_books": ROOT / "data" / "cleaned" / "final" / "amharic" / "History",
    "local_fiction_books": ROOT / "data" / "cleaned" / "final" / "amharic" / "Fiction",
    "local_biography_books": ROOT / "data" / "cleaned" / "final" / "amharic" / "Biography",
}

CHUNK_MIN_CHARS = 150
CHUNK_MAX_CHARS = 500  # NLLB works best on shorter inputs; keeps chunk-per-call cheap


def load_model(model_size="1.3B"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    model_map = {
        "600M": "facebook/nllb-200-distilled-600M",
        "1.3B": "facebook/nllb-200-distilled-1.3B",
        "3.3B": "facebook/nllb-200-3.3B",
    }
    model_name = model_map.get(model_size, model_map["1.3B"])
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded on {device}.")
    return model, tokenizer, device


def translate_batch(model, tokenizer, device, texts, src_lang="amh_Ethi", tgt_lang="tir_Ethi", num_beams=1):
    tokenizer.src_lang = src_lang
    inputs = tokenizer(texts, return_tensors="pt", truncation=True,
                       max_length=256, padding=True).to(device)
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, forced_bos_token_id=tgt_id,
            max_new_tokens=256, max_length=None,
            num_beams=num_beams, no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def load_labse_model():
    """LaBSE (Language-agnostic BERT Sentence Embedding) -- covers 109
    languages including both Amharic and Tigrinya. Chosen specifically
    because it measures MEANING, not surface form: two sentences with
    completely different vocabulary (e.g. Amharic 'today' vs Tigrinya
    'today', which share almost no characters) should still embed close
    together if they mean the same thing -- exactly the property
    surface-form comparison (word overlap, character n-grams) lacks.

    Honest caveat, from a published evaluation: LaBSE's accuracy is
    measurably lower for Tigrinya (~20% degradation) than for
    better-resourced languages, and somewhat lower for Amharic too
    (~10%). It is still expected to outperform surface-form matching
    for this specific problem, but is not a perfect signal -- treat its
    threshold as something to calibrate against real observed data,
    not a fixed ground truth."""
    from sentence_transformers import SentenceTransformer
    print("Loading LaBSE semantic similarity model (first run downloads "
          "~1.8 GB, cached afterward)...")
    labse = SentenceTransformer("sentence-transformers/LaBSE")
    print("LaBSE loaded.")
    return labse


def semantic_similarity(labse_model, text_a, text_b):
    """Cosine similarity between LaBSE sentence embeddings. Returns a
    value in roughly [0, 1] for same-meaning-oriented comparisons
    (LaBSE embeddings are L2-normalized, so cosine similarity here is
    just the dot product)."""
    import numpy as np
    embeddings = labse_model.encode([text_a, text_b], normalize_embeddings=True)
    similarity = float(np.dot(embeddings[0], embeddings[1]))
    return similarity


MIN_ROUNDTRIP_SIMILARITY = 0.55  # LaBSE cosine similarity starting estimate --
                                    # MUST be recalibrated against real dry-run
                                    # data (known-good vs known-bad samples)
                                    # before trusting this number at scale


def verify_roundtrip(model, tokenizer, device, labse_model, original_amharic, translated_tigrinya):
    """Translates the Tigrigna output BACK to Amharic and compares
    against the real original using LaBSE semantic similarity (not
    surface-form matching). Returns (is_trustworthy, similarity)."""
    back_translated = translate_batch(
        model, tokenizer, device, [translated_tigrinya],
        src_lang="tir_Ethi", tgt_lang="amh_Ethi")[0]
    similarity = semantic_similarity(labse_model, original_amharic, back_translated)
    return similarity >= MIN_ROUNDTRIP_SIMILARITY, similarity


PUNCT_CHARS = ".,;:!?'\"()-/*+=[]{}<>&@#" + chr(0x25) + chr(0x24) + \
    chr(0x2013) + chr(0x2014) + \
    chr(0x1361) + chr(0x1362) + chr(0x1363) + chr(0x1364) + chr(0x1365) + chr(0x1366) + chr(0x1367)
ALLOWED_CHARS_RE = re.compile(
    r'[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2FA-Za-z0-9\s'
    + re.escape(PUNCT_CHARS) + r']'
)


def has_foreign_script_contamination(text: str):
    """Detects characters outside Ethiopic script, Latin letters/digits,
    and common punctuation/whitespace. Catches cases where NLLB
    hallucinates characters from an unrelated script into otherwise-
    Tigrinya text (e.g. Tamil characters mid-word, or Bengali characters
    mid-word, both confirmed in real dry-run output from `clean_left_files` and
    17). This is a real, recurring failure mode -- not a one-off -- and
    critically, at least one confirmed instance PASSED LaBSE round-trip
    verification despite the contamination, since LaBSE measures overall
    semantic closeness, not script validity. This is a second,
    independent gate alongside LaBSE, not a replacement for it.

    Returns (has_contamination: bool, offending_characters: str)."""
    stripped = ALLOWED_CHARS_RE.sub('', text)
    return len(stripped) > 0, stripped


def translate_via_english_pivot(model, tokenizer, device, original_amharic):
    """Alternative path: AM -> EN -> TI instead of direct AM -> TI.
    Rationale (researcher-proposed, see project log Part VIII): NLLB has
    far more AM<->EN and TI<->EN parallel training data than direct
    AM<->TI data, so each individual hop may be more reliable than the
    single direct hop -- at the cost of two chances for hallucination/
    omission instead of one, and of bypassing NLLB's specific design
    goal of translating low-resource pairs WITHOUT an English pivot.
    This is exploratory: kept only when it empirically outscores the
    direct path on the same LaBSE round-trip metric (see
    translate_best_of_both), never assumed superior."""
    english = translate_batch(model, tokenizer, device, [original_amharic],
                               src_lang="amh_Ethi", tgt_lang="eng_Latn")[0]
    tigrinya = translate_batch(model, tokenizer, device, [english],
                                src_lang="eng_Latn", tgt_lang="tir_Ethi")[0]
    return tigrinya, english


def translate_best_of_both(model, tokenizer, device, labse_model, original_amharic):
    """Runs BOTH the direct AM->TI path and the AM->EN->TI pivot path,
    scores each via the same LaBSE round-trip verification already used
    elsewhere in this script, and keeps whichever one scores higher.
    This is a per-chunk decision, not a global architecture choice --
    the log explicitly records both scores so the win-rate split between
    the two paths can be reported honestly (e.g. in a thesis methodology
    section) rather than picking one path on intuition.

    Returns a dict with the winning translation, which path won, and
    both individual scores for full provenance/logging."""
    direct_translation = translate_batch(model, tokenizer, device, [original_amharic])[0]
    _, direct_similarity = verify_roundtrip(
        model, tokenizer, device, labse_model, original_amharic, direct_translation)

    pivot_translation, pivot_english = translate_via_english_pivot(
        model, tokenizer, device, original_amharic)
    _, pivot_similarity = verify_roundtrip(
        model, tokenizer, device, labse_model, original_amharic, pivot_translation)

    if pivot_similarity > direct_similarity:
        winner = "pivot"
        best_translation = pivot_translation
        best_similarity = pivot_similarity
    else:
        winner = "direct"
        best_translation = direct_translation
        best_similarity = direct_similarity

    return {
        "best_translation": best_translation,
        "best_similarity": best_similarity,
        "path_used": winner,
        "direct_translation": direct_translation,
        "direct_similarity": direct_similarity,
        "pivot_translation": pivot_translation,
        "pivot_english_intermediate": pivot_english,
        "pivot_similarity": pivot_similarity,
    }


def salvage_chunk_sentence_by_sentence(model, tokenizer, device, labse_model, original_chunk):
    """When a whole chunk fails round-trip verification, don't discard
    it entirely -- split into individual sentences, translate and verify
    EACH one separately, and keep only the sentences that individually
    pass. This rescues the good parts of a chunk instead of losing
    everything because one sentence caused a problem. Also rejects
    sentences with foreign-script contamination, same as the main path.

    Returns (salvaged_text_or_None, kept_sentence_count, total_sentence_count)."""
    sentences = re.split(r'(?<=[.!?።፧])\s+', original_chunk)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    if len(sentences) <= 1:
        return None, 0, len(sentences)  # nothing smaller to salvage

    kept_sentences = []
    for sent in sentences:
        translated = translate_batch(model, tokenizer, device, [sent])[0]
        is_trustworthy, _ = verify_roundtrip(model, tokenizer, device, labse_model, sent, translated)
        contaminated, _ = has_foreign_script_contamination(translated)
        if is_trustworthy and not contaminated:
            kept_sentences.append(translated)

    if not kept_sentences:
        return None, 0, len(sentences)

    salvaged = " ".join(kept_sentences)
    return salvaged, len(kept_sentences), len(sentences)


def clean_text(text):
    if not text:
        return ""
    return re.sub(r'\s+', ' ', text).strip()


import sys

# NOTE: the Tigrinya/Amharic marker-word-based language filter is
# TEMPORARILY DISABLED. It depended on a file (language_detector.py)
# that turned out not to actually exist on disk, and repeated attempts
# to hand-type the marker word lists directly produced subtle character
# errors that couldn't be reliably self-corrected. Rather than risk a
# wrong-but-confident filter, this check is skipped for now -- the other
# three quality checks (deduplication, repetition-loop detection,
# garbage/low-Ethiopic-density filtering) remain fully active below and
# do not depend on any hand-typed word lists.
#
# TO RE-ENABLE: add correct TIGRINYA_MARKERS / AMHARIC_MARKERS word lists
# to scripts/language_detector.py yourself (you can verify correctness
# immediately since you read the language), then flip
# LANGUAGE_FILTER_ENABLED to True below.
LANGUAGE_FILTER_ENABLED = False


# --- Pre-cleaning: applied to ALL HuggingFace-sourced text before it is
# ever considered for translation. Confirmed necessary after direct
# inspection of amharic_corpus.jsonl found repetitions, Tigrinya text
# mixed into the "Amharic" corpus, and OCR/scrape-artifact symbols. ---


def detect_language_ratio(text):
    """Only active if LANGUAGE_FILTER_ENABLED is True and
    scripts/language_detector.py exists with correct marker word lists
    you have personally verified."""
    if not LANGUAGE_FILTER_ENABLED:
        return "unknown", 0.0
    sys.path.insert(0, str(Path(__file__).parent))
    from language_detector import detect_language
    return detect_language(text)


def is_clean_amharic_source_text(text, seen_hashes):
    """Combined quality gate for HF-sourced Amharic text before it is
    eligible for translation: language check, garbage/repetition check,
    exact-duplicate check."""
    if len(text.strip()) < CHUNK_MIN_CHARS:
        return False, "too_short"

    # Reject if this looks more Tigrinya than Amharic -- do NOT translate
    # real Tigrinya text as if it were an Amharic source.
    lang, confidence = detect_language_ratio(text)
    if lang == "tigrinya" and confidence > 0.55:
        return False, "tigrinya_contamination"

    # Reject obvious repetition-loop / stutter text (same short phrase
    # repeating many times -- a known scrape/OCR artifact pattern)
    words = text.split()
    if len(words) >= 10:
        five_grams = [" ".join(words[i:i+5]) for i in range(len(words) - 5)]
        if five_grams:
            from collections import Counter as _Counter
            counts = _Counter(five_grams)
            repeated = sum(c - 1 for c in counts.values() if c > 1)
            if repeated / len(five_grams) > 0.25:
                return False, "repetitive"

    # Reject if garbage-symbol-heavy (low real-letter density)
    ethiopic = len(re.findall(r'[\u1200-\u137F]', text))
    total_non_space = len(text.replace(' ', '').replace('\n', ''))
    if total_non_space > 0 and (ethiopic / total_non_space) < 0.55:
        return False, "low_ethiopic_density"

    # Reject exact duplicates (hash-based, cheap)
    text_hash = hash(text.strip())
    if text_hash in seen_hashes:
        return False, "exact_duplicate"
    seen_hashes.add(text_hash)

    return True, "ok"


def unicode_normalize(text):
    import unicodedata
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad]', '', text)
    text = re.sub(r'([\u1200-\u137F])\1{4,}', r'\1', text)  # collapse OCR stutter
    return text


def chunk_long_text(text, min_chars=CHUNK_MIN_CHARS, max_chars=CHUNK_MAX_CHARS):
    """Split a longer text (e.g. a book file) into translation-sized chunks."""
    sentences = re.split(r'(?<=[.!?።])\s+', text)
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


def collect_from_local_jsonl(filepath, text_field_candidates, char_budget, seen_hashes, source_label):
    """Reads an already-cleaned local JSONL file (e.g. Script 37's
    LID-cleaned amharic_corpus, or Script 38's exported amharic_news)
    instead of hitting the HF API fresh. Still applies the same
    repetition/density/dedup safety net as a final check, since this
    file may contain longer articles that need chunking."""
    print(f"\nCollecting from local file: {filepath} (budget: {char_budget:,} chars)")
    if not filepath.exists():
        print(f"  File not found -- skipping. (Run scripts 37/38 first?)")
        return []

    collected = []
    total_chars = 0
    rejection_counts = {}

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if total_chars >= char_budget:
                break
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = ""
            for field in text_field_candidates:
                if item.get(field):
                    text = item[field]
                    break
            text = unicode_normalize(clean_text(text))
            if len(text) < CHUNK_MIN_CHARS:
                continue

            for chunk in chunk_long_text(text):
                is_clean, reason = is_clean_amharic_source_text(chunk, seen_hashes)
                if not is_clean:
                    rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                    continue
                collected.append({"text": chunk, "source": source_label})
                total_chars += len(chunk)
                if total_chars >= char_budget:
                    break

    print(f"  Collected {len(collected):,} chunks, {total_chars:,} chars")
    print(f"  Rejected (safety-net re-check): {rejection_counts}")
    return collected


def collect_from_hf_dataset(hf_id, text_field_candidates, char_budget, seen_hashes):
    from datasets import load_dataset, concatenate_datasets
    print(f"\nCollecting from HF dataset: {hf_id} (budget: {char_budget:,} chars)")
    try:
        ds = load_dataset(hf_id)
    except Exception as e:
        print(f"  ERROR loading {hf_id}: {e}")
        return []

    all_data = concatenate_datasets([ds[s] for s in ds])
    collected = []
    total_chars = 0
    rejection_counts = {}

    for item in all_data:
        text = ""
        for field in text_field_candidates:
            if item.get(field):
                text = item[field]
                break
        text = unicode_normalize(clean_text(text))
        if len(text) < CHUNK_MIN_CHARS:
            continue
        for chunk in chunk_long_text(text):
            is_clean, reason = is_clean_amharic_source_text(chunk, seen_hashes)
            if not is_clean:
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                continue
            collected.append({"text": chunk, "source": hf_id})
            total_chars += len(chunk)
            if total_chars >= char_budget:
                print(f"  Collected {len(collected):,} chunks, {total_chars:,} chars")
                print(f"  Rejected: {rejection_counts}")
                return collected

    print(f"  Collected {len(collected):,} chunks, {total_chars:,} chars (source exhausted)")
    print(f"  Rejected: {rejection_counts}")
    return collected


def collect_from_local_books(folder, char_budget, source_label, seen_hashes):
    print(f"\nCollecting from local books: {folder} (budget: {char_budget:,} chars)")
    if not folder.exists():
        print(f"  Folder not found, skipping.")
        return []

    collected = []
    total_chars = 0
    rejection_counts = {}
    files = list(folder.rglob("*.txt"))
    random.shuffle(files)

    for filepath in files:
        if total_chars >= char_budget:
            break
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            continue
        text = unicode_normalize(clean_text(text))
        for chunk in chunk_long_text(text):
            is_clean, reason = is_clean_amharic_source_text(chunk, seen_hashes)
            if not is_clean:
                rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                continue
            collected.append({"text": chunk, "source": f"{source_label}:{filepath.name}"})
            total_chars += len(chunk)
            if total_chars >= char_budget:
                break

    print(f"  Collected {len(collected):,} chunks, {total_chars:,} chars from {len(files)} files")
    print(f"  Rejected: {rejection_counts}")
    return collected


DOWNLOADED_DATASETS = ROOT / "data" / "Downloaded Datasets"


def build_corpus(target_chars):
    all_chunks = []
    seen_hashes = set()  # shared across ALL sources, so a duplicate
                          # appearing in two different datasets is still caught
    for source_name, weight in SOURCE_WEIGHTS.items():
        budget = int(target_chars * weight)
        if source_name == "amharic_corpus_hf":
            # Uses Script 37's LID-cleaned, deduplicated local file --
            # already verified free of Tigrinya contamination, rather
            # than re-loading raw from the HF API.
            all_chunks.extend(collect_from_local_jsonl(
                DOWNLOADED_DATASETS / "Amharic" / "Pretraining" / "amharic_corpus_lid_cleaned.jsonl",
                ["text", "content"], budget, seen_hashes, "amharic_corpus_lid_cleaned"))
        elif source_name == "amharic_news_hf":
            # Uses Script 38's already-exported local copy instead of
            # hitting the HF API again.
            all_chunks.extend(collect_from_local_jsonl(
                DOWNLOADED_DATASETS / "Amharic" / "Pretraining" / "amharic_news.jsonl",
                ["article", "text", "headline"], budget, seen_hashes, "amharic_news"))
        elif source_name in LOCAL_BOOK_DIRS:
            all_chunks.extend(collect_from_local_books(
                LOCAL_BOOK_DIRS[source_name], budget, source_name, seen_hashes))

    random.seed(42)
    random.shuffle(all_chunks)
    return all_chunks


def recover_quarantined(model, tokenizer, device, labse_model):
    """Re-attempts every quarantined chunk using beam search (num_beams=4)
    instead of greedy decoding -- a genuinely different search strategy,
    not a repeat of the same deterministic call, giving a real chance at
    a different (hopefully better) outcome. Re-verifies with LaBSE
    semantic similarity AND the foreign-script contamination check.
    Recovered chunks are promoted into the main output; chunks that
    still fail go to a final 'unrecoverable' file."""
    if not QUARANTINE_FILE.exists():
        print("No quarantine file found -- nothing to recover.")
        return

    with open(QUARANTINE_FILE, "r", encoding="utf-8") as f:
        quarantined = [json.loads(line) for line in f if line.strip()]

    print(f"Attempting recovery on {len(quarantined):,} quarantined chunks "
          f"using beam search (num_beams=4)...\n")

    unrecoverable_file_path = OUTPUT_DIR / "multi_source_tigrinya_unrecoverable.jsonl"
    jsonl_file = open(OUTPUT_FILE, "a", encoding="utf-8")
    tsv_file = open(TSV_FILE, "a", encoding="utf-8")
    unrecoverable_file = open(unrecoverable_file_path, "w", encoding="utf-8")

    recovered_count = 0
    still_failed_count = 0

    for i, entry in enumerate(quarantined):
        original = entry["amharic_original"]

        retried = translate_batch(model, tokenizer, device, [original], num_beams=4)[0]
        back_translated = translate_batch(
            model, tokenizer, device, [retried],
            src_lang="tir_Ethi", tgt_lang="amh_Ethi", num_beams=4)[0]
        similarity = semantic_similarity(labse_model, original, back_translated)
        contaminated, bad_chars = has_foreign_script_contamination(retried)

        if similarity >= MIN_ROUNDTRIP_SIMILARITY and not contaminated:
            record = {
                "text": retried,
                "source": f"synthetic:nllb_multi_source_recovered:{entry['source']}",
            }
            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            tsv_file.write(f"{original}\t{retried}\t{entry['source']}\n")
            recovered_count += 1
        else:
            entry["beam_search_retry"] = retried
            entry["beam_search_similarity"] = round(similarity, 3)
            entry["beam_search_foreign_script_contamination"] = contaminated
            if contaminated:
                entry["beam_search_contaminating_characters"] = bad_chars
            unrecoverable_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            still_failed_count += 1

        if (i + 1) % 50 == 0 or i == len(quarantined) - 1:
            print(f"  {i+1:,}/{len(quarantined):,} processed | "
                  f"recovered: {recovered_count:,} | still failed: {still_failed_count:,}")

    jsonl_file.close()
    tsv_file.close()
    unrecoverable_file.close()

    recovery_rate = 100 * recovered_count / len(quarantined) if quarantined else 0
    print(f"\nRECOVERY DONE: {recovered_count:,}/{len(quarantined):,} recovered "
          f"({recovery_rate:.1f}%) via beam search")
    print(f"Still unrecoverable (genuinely bad source or persistent NLLB "
          f"issue): {still_failed_count:,} -- see {unrecoverable_file_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-source diverse Amharic->Tigrinya pretraining translation")
    parser.add_argument("--target-chars", type=int, default=DEFAULT_TARGET_CHARS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Collect + translate N samples only (see --sample-size), no output written")
    parser.add_argument("--sample-size", type=int, default=5,
                       help="Number of samples to use in --dry-run (with or without --pivot-compare). Default 5.")
    parser.add_argument("--pivot-compare", action="store_true",
                       help="Dry-run only: for each sample, also try the AM->EN->TI pivot path "
                            "and report both LaBSE scores side by side, so the two architectures "
                            "can be compared on real data before deciding whether to wire the "
                            "pivot into the full production run (see project log Part VIII).")
    parser.add_argument("--recover-quarantine", action="store_true",
                       help="Retry all quarantined chunks with beam search instead of collecting/translating new data")
    parser.add_argument("--model", choices=["600M", "1.3B", "3.3B"], default="1.3B")
    args = parser.parse_args()

    if args.recover_quarantine:
        model, tokenizer, device = load_model(args.model)
        labse_model = load_labse_model()
        recover_quarantined(model, tokenizer, device, labse_model)
        return

    print("=" * 70)
    print("BUILDING DIVERSE MULTI-SOURCE AMHARIC CORPUS")
    print(f"Target: {args.target_chars:,} characters across {len(SOURCE_WEIGHTS)} sources")
    print("=" * 70)

    chunks = build_corpus(args.target_chars)
    total_chars = sum(len(c["text"]) for c in chunks)
    print(f"\nTotal collected: {len(chunks):,} chunks, {total_chars:,} characters")

    source_counts = {}
    for c in chunks:
        key = c["source"].split(":")[0]
        source_counts[key] = source_counts.get(key, 0) + 1
    print("Source breakdown:")
    for src, count in source_counts.items():
        print(f"  {src}: {count:,} chunks")

    model, tokenizer, device = load_model(args.model)
    labse_model = load_labse_model()

    if args.dry_run and args.pivot_compare:
        print(f"\nDRY RUN + PIVOT COMPARE -- translating {args.sample_size} samples via BOTH the direct "
              "AM->TI path and the AM->EN->TI pivot path, scoring each with the same "
              "LaBSE round-trip metric\n")
        direct_wins, pivot_wins = 0, 0
        sample_chunks = chunks[:args.sample_size]
        for c in sample_chunks:
            result = translate_best_of_both(model, tokenizer, device, labse_model, c["text"])
            if result["path_used"] == "pivot":
                pivot_wins += 1
            else:
                direct_wins += 1
            print(f"  Source: {c['source']}")
            print(f"  AM:              {c['text'][:100]}")
            print(f"  TI (direct):     {result['direct_translation'][:100]}")
            print(f"  Direct LaBSE similarity: {result['direct_similarity']:.2f}")
            print(f"  EN (pivot hop):  {result['pivot_english_intermediate'][:100]}")
            print(f"  TI (pivot):      {result['pivot_translation'][:100]}")
            print(f"  Pivot LaBSE similarity:  {result['pivot_similarity']:.2f}")
            print(f"  WINNER: {result['path_used']}  (kept similarity {result['best_similarity']:.2f})")
            print()
        n = len(sample_chunks)
        print(f"Win-rate on this {n}-sample pilot -- direct: {direct_wins}/{n}, pivot: {pivot_wins}/{n}")
        if n < 20:
            print("(Small-sample result -- interpret cautiously. Consider --sample-size 25+ "
                  "for a sturdier read before deciding whether to wire pivot into production.)")
        return

    if args.dry_run:
        print(f"\nDRY RUN -- translating {args.sample_size} samples only, with LaBSE-based round-trip verification\n")
        for c in chunks[:args.sample_size]:
            translated = translate_batch(model, tokenizer, device, [c["text"]])[0]
            is_trustworthy, similarity = verify_roundtrip(model, tokenizer, device, labse_model, c["text"], translated)
            contaminated, bad_chars = has_foreign_script_contamination(translated)
            if contaminated:
                flag = f"*** FOREIGN-SCRIPT CONTAMINATION: {bad_chars!r} ***"
            elif is_trustworthy:
                flag = "OK"
            else:
                flag = "*** WOULD BE QUARANTINED ***"
            print(f"  Source: {c['source']}")
            print(f"  AM: {c['text'][:100]}")
            print(f"  TI: {translated[:100]}")
            print(f"  LaBSE semantic similarity: {similarity:.2f}  [{flag}]")
            print()
        return

    start_index = 0
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            start_index = json.load(f).get("completed_index", -1) + 1
        print(f"\nResuming from chunk {start_index:,}")

    pending = chunks[start_index:]
    out_mode = "a" if start_index > 0 else "w"
    jsonl_file = open(OUTPUT_FILE, out_mode, encoding="utf-8")
    quarantine_file = open(QUARANTINE_FILE, out_mode, encoding="utf-8")
    tsv_file = open(TSV_FILE, out_mode, encoding="utf-8")
    if out_mode == "w":
        tsv_file.write("amharic\ttigrinya\tsource\n")

    total_batches = (len(pending) + args.batch_size - 1) // args.batch_size
    start_time = time.time()
    batch_times = []
    accepted_count = 0
    quarantined_count = 0
    salvaged_count = 0
    contamination_caught_count = 0

    print(f"\nTranslating {len(pending):,} chunks in {total_batches:,} batches "
          f"(with round-trip verification -- roughly 2x NLLB calls per chunk, "
          f"since this is the safeguard that catches hallucinated content "
          f"like the Bismarck/Hitler case found during testing, plus a "
          f"foreign-script contamination check on top)...\n")

    for batch_num in range(total_batches):
        batch_start_time = time.time()
        batch_start = batch_num * args.batch_size
        batch = pending[batch_start:batch_start + args.batch_size]
        texts = [c["text"] for c in batch]

        translated = translate_batch(model, tokenizer, device, texts)

        # Round-trip verification: translate each result back to Amharic
        # and compare against the real original, batched for efficiency
        back_translated = translate_batch(
            model, tokenizer, device, translated,
            src_lang="tir_Ethi", tgt_lang="amh_Ethi")

        for c, ti_text, back_text in zip(batch, translated, back_translated):
            similarity = semantic_similarity(labse_model, c["text"], back_text)
            is_trustworthy = similarity >= MIN_ROUNDTRIP_SIMILARITY
            contaminated, bad_chars = has_foreign_script_contamination(ti_text)
            if contaminated:
                contamination_caught_count += 1

            if is_trustworthy and not contaminated:
                record = {
                    "text": ti_text,
                    "source": f"synthetic:nllb_multi_source:{c['source']}",
                }
                jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                tsv_file.write(f"{c['text']}\t{ti_text}\t{c['source']}\n")
                accepted_count += 1
            else:
                # Whole chunk failed -- try sentence-level salvage before
                # giving up entirely, so one bad sentence doesn't cost us
                # the good sentences sitting right next to it in the chunk
                salvaged, kept, total = salvage_chunk_sentence_by_sentence(
                    model, tokenizer, device, labse_model, c["text"])

                if salvaged and kept > 0:
                    record = {
                        "text": salvaged,
                        "source": f"synthetic:nllb_multi_source_salvaged:{c['source']}",
                    }
                    jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    tsv_file.write(f"{c['text']}\t{salvaged}\t{c['source']}_salvaged_{kept}of{total}\n")
                    accepted_count += 1
                    salvaged_count += 1
                else:
                    quarantine_record = {
                        "amharic_original": c["text"],
                        "tigrinya_translation": ti_text,
                        "back_translated_amharic": back_text,
                        "similarity": round(similarity, 3),
                        "foreign_script_contamination": contaminated,
                        "contaminating_characters": bad_chars if contaminated else None,
                        "source": c["source"],
                        "salvage_attempted": True,
                        "salvage_kept_sentences": kept,
                        "salvage_total_sentences": total,
                    }
                    quarantine_file.write(json.dumps(quarantine_record, ensure_ascii=False) + "\n")
                    quarantined_count += 1

        jsonl_file.flush()
        quarantine_file.flush()
        tsv_file.flush()

        completed_index = start_index + batch_start + len(batch) - 1
        with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
            json.dump({"completed_index": completed_index}, f)

        batch_times.append(time.time() - batch_start_time)

        if (batch_num + 1) % 10 == 0 or batch_num == total_batches - 1:
            avg_batch_time = sum(batch_times[-20:]) / len(batch_times[-20:])
            chunks_per_sec = args.batch_size / avg_batch_time
            remaining_batches = total_batches - batch_num - 1
            eta_hours = (remaining_batches * avg_batch_time) / 3600
            elapsed_min = (time.time() - start_time) / 60

            done = batch_start + len(batch)
            print(f"  {done:,}/{len(pending):,} chunks | "
                  f"{chunks_per_sec:.1f} chunks/sec | "
                  f"accepted: {accepted_count:,} (incl. {salvaged_count:,} salvaged) | "
                  f"quarantined: {quarantined_count:,} | "
                  f"contamination caught: {contamination_caught_count:,} | "
                  f"elapsed: {elapsed_min:.1f} min | "
                  f"ETA: {eta_hours:.1f} hours remaining")

    jsonl_file.close()
    quarantine_file.close()
    tsv_file.close()
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

    total_time = (time.time() - start_time) / 3600
    quarantine_rate = 100 * quarantined_count / (accepted_count + quarantined_count) if (accepted_count + quarantined_count) else 0
    print(f"\nDONE: {accepted_count:,} accepted ({salvaged_count:,} via sentence-level salvage), "
          f"{quarantined_count:,} quarantined "
          f"({quarantine_rate:.1f}% quarantine rate) in {total_time:.1f} hours")
    print(f"Foreign-script contamination instances caught: {contamination_caught_count:,}")
    print(f"Output (trustworthy): {OUTPUT_FILE}")
    print(f"Quarantine (for review, nothing deleted): {QUARANTINE_FILE}")


if __name__ == "__main__":
    main()
