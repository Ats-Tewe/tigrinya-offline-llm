"""
Script: Translate MMLU-Pro into Tigrinya, with a Held-Out Eval Split
=====================================================================
Translates TIGER-Lab/MMLU-Pro's 'test' split (the real dataset -- see
mmlu_pro_diagnostic.py findings: no auxiliary_train split exists) into
Tigrinya, producing two clearly separated outputs:

  1. A TRAINING portion -- translated question+answer instruction data
  2. A held-out EVAL portion -- reserved, never touched by training,
     for measuring the trained model's actual Tigrinya reasoning
     ability later (addresses this project's already-flagged need for
     a real evaluation benchmark, PROJECT_LOG_AND_THESIS_NOTES.md
     Part VI Section 19 item 3 / Part VIII Section 29 item 5)

SPLIT METHODOLOGY: stratified by 'category' (14 subjects confirmed via
diagnostic), NOT a naive random split -- verified directly before
deployment that a naive split could leave some categories
underrepresented or entirely absent from eval, which would undermine
its validity as a genuine capability benchmark. Fixed random seed
(42) for full reproducibility; the exact split is deterministic and
citable in methodology writeups.

VERIFICATION ARCHITECTURE: reuses the proven NLLB + LaBSE round-trip
approach from `translate_multi_source_pretraining` / 19b, adapted for multiple-choice structure:
  - no_repeat_ngram_size=3 set on every NLLB generation call (found
    mandatory to prevent repetition-loop hallucination, Part IV
    Section 10.2)
  - The question AND every answer option are each independently
    translated, then each independently verified via LaBSE round-trip
    similarity against their own true English original
  - UNLIKE `translate_multi_source_pretraining`'s prose chunks, a multiple-choice item is not
    naturally salvageable at sub-sentence granularity -- if ANY
    component (the question or any single option) fails verification,
    the WHOLE item is quarantined rather than partially kept, since a
    multiple-choice question with even one badly-mistranslated option
    is a corrupted item, not a genuine multiple-choice question
    anymore.
  - answer_index (the integer answer pointer) and category are NEVER
    translated or modified, preserved exactly as-is, so training data
    and eval scoring remain aligned to the true answer.

Output:
  data/cleaned/final/tigrinya/MMLU_Pro_synthetic/train.jsonl
  data/cleaned/final/tigrinya/MMLU_Pro_synthetic/eval_HELD_OUT.jsonl
  data/cleaned/final/tigrinya/MMLU_Pro_synthetic/quarantine.jsonl

Usage:
    python scripts/translate_mmlu_pro.py --dry-run --sample 10
    python scripts/translate_mmlu_pro.py --all
"""

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import warnings
warnings.filterwarnings("ignore", message=".*max_new_tokens.*max_length.*")

import re
import json
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import torch
from datasets import load_dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "MMLU_Pro_synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
EVAL_FILE = OUTPUT_DIR / "eval_HELD_OUT.jsonl"
QUARANTINE_FILE = OUTPUT_DIR / "quarantine.jsonl"

EVAL_FRACTION = 0.15  # 15% held out per category -- adjust if a different ratio is wanted
SPLIT_SEED = 42
MIN_ROUNDTRIP_SIMILARITY = 0.55  # same starting estimate as `translate_multi_source_pretraining`; recalibrate against real scores

NLLB_MODEL = "facebook/nllb-200-3.3B"
QUESTION_BATCH_SIZE = 2   # questions per GPU call; 2 × ~11 texts = ~22 texts per NLLB call


def is_pure_numeric_option(text: str) -> bool:
    """Detects options that are purely numeric/currency values (e.g.
    '$2.70', '35%', '1,234.56') -- these should never go through NLLB
    translation at all. Confirmed necessary via direct dry-run evidence:
    NLLB silently corrupted '$2.70' into '2.', a different wrong value,
    not merely awkward phrasing. A number's value is language-agnostic;
    translating it only adds corruption risk for zero benefit."""
    stripped = text.strip()
    return bool(re.fullmatch(r'[\$\u20ac\u00a3]?[\d,]+\.?\d*%?', stripped))


def contains_formal_logic_notation(text: str) -> bool:
    """Detects formal logical/mathematical notation, including both
    special symbols and short predicate-logic letter shorthand (e.g.
    'Tdc', 'cTd'). CONFIRMED NECESSARY via direct category-check
    evidence, in two separate rounds:
      1. Special symbols: a real philosophy question using formal
         logic symbols (implication, etc) came back from NLLB with
         those symbols dropped or garbled.
      2. Short letter-shorthand: a real predicate-logic question
         ('Tdc', 'cTd', etc, no special symbols at all) still slipped
         past the first fix, since it's plain Latin letters -- NLLB
         tried to translate these as words and added hallucinated
         explanatory commentary around the mistranslation.
    Same underlying principle either way: this is language-agnostic
    formal notation, not natural language, and should never be run
    through a natural-language translation model. The short-letter
    check (max 4 chars) is a known imperfect heuristic -- very short
    real English words (e.g. 'DNA', 'Cell') could false-positive and
    get preserved untranslated rather than translated, an accepted
    tradeoff given the confirmed alternative (mistranslation with
    hallucinated commentary) is worse."""
    logic_symbols = ['\u2283', '\u2261', '\u2228', '\u2227', '\u2192', '\u2194', '\u2200', '\u2203', '\u2295', '\u00ac']
    if any(sym in text for sym in logic_symbols):
        return True
    stripped = text.strip()
    return bool(re.fullmatch(r'[A-Za-z]{1,4}', stripped))


def remove_corrupted_words(text: str) -> str:
    """Drops individual tokens containing the OCR/encoding corruption
    marker, keeping the rest of the sentence -- same proven approach
    used throughout this project. CONFIRMED NECESSARY via direct
    category-check evidence: a real translated physics option showed
    U+FFFD corruption that this pipeline had never checked for, unlike
    every other finalization script in this project."""
    tokens = text.split()
    return " ".join(t for t in tokens if '\ufffd' not in t)


def stratified_split(dataset, eval_fraction=EVAL_FRACTION, seed=SPLIT_SEED):
    """Splits indices by category so every subject is proportionally
    represented in both train and eval -- verified directly before
    deployment against a simulated realistic category distribution."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for i, cat in enumerate(dataset["category"]):
        by_cat[cat].append(i)

    train_idx, eval_idx = [], []
    for cat, indices in by_cat.items():
        rng.shuffle(indices)
        n_eval = max(1, int(len(indices) * eval_fraction))
        eval_idx.extend(indices[:n_eval])
        train_idx.extend(indices[n_eval:])

    print(f"Stratified split (seed={seed}, eval_fraction={eval_fraction}):")
    print(f"  Total: {len(dataset)}, Train: {len(train_idx)}, Eval: {len(eval_idx)}")
    print(f"  Categories represented -- train: {len(set(dataset['category'][i] for i in train_idx))}, "
          f"eval: {len(set(dataset['category'][i] for i in eval_idx))}")
    return train_idx, eval_idx


class Translator:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"Loading NLLB ({NLLB_MODEL}) on {self.device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, torch_dtype=dtype).to(self.device)
        self.model.generation_config.max_length = None

        print("Loading LaBSE for round-trip verification...")
        from sentence_transformers import SentenceTransformer
        self.labse = SentenceTransformer("sentence-transformers/LaBSE")

    def translate(self, text: str, target_lang: str) -> str:
        if not text or not text.strip():
            return text
        self.tokenizer.src_lang = "eng_Latn" if target_lang == "tir_Ethi" else "tir_Ethi"
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(target_lang),
            max_new_tokens=256,
            max_length=None,
            no_repeat_ngram_size=3,
        )
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0]

    def translate_batch(self, texts: list, src_lang: str, target_lang: str) -> list:
        """Translate a list of texts in a single GPU call (padding batch).
        Reduces N×22 serial NLLB calls to 2 batched calls per question group."""
        if not texts:
            return []
        self.tokenizer.src_lang = src_lang
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(target_lang),
            max_new_tokens=256,
            max_length=None,
            no_repeat_ngram_size=3,
        )
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)

    def labse_scores_batch(self, originals: list, back_translated: list) -> list:
        """Cosine similarity for a batch of (original, back-translated) pairs.
        Encodes all texts in one SentenceTransformer call instead of per-item."""
        if not originals:
            return []
        all_texts = originals + back_translated
        all_embs = self.labse.encode(all_texts, convert_to_tensor=True)
        emb1 = all_embs[:len(originals)]
        emb2 = all_embs[len(originals):]
        return torch.nn.functional.cosine_similarity(emb1, emb2).tolist()

    def roundtrip_verify(self, english_original: str, tigrinya_translation: str) -> float:
        """Single-item round-trip (used only for --dry-run / --sample paths)."""
        if not english_original.strip():
            return 1.0
        back_translated = self.translate(tigrinya_translation, "eng_Latn")
        emb1 = self.labse.encode(english_original, convert_to_tensor=True)
        emb2 = self.labse.encode(back_translated, convert_to_tensor=True)
        return torch.nn.functional.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()


def translate_and_verify_item(translator: Translator, question: str, options: list):
    """Translates and verifies a full multiple-choice item. Returns
    (translated_question, translated_options, all_passed: bool,
    scores: dict) -- if ANY component fails verification, the whole
    item should be quarantined rather than partially kept (see module
    docstring for why sub-item salvage isn't applied here).

    FIXED: confirmed real corruption via direct dry-run inspection --
    pure numeric/currency options (e.g. '$2.70') were being silently
    corrupted by NLLB into a DIFFERENT WRONG VALUE (e.g. '2.') rather
    than merely 'awkward phrasing'. NLLB is a sentence-oriented
    translation model and handles isolated short numeric tokens poorly
    without surrounding sentence context. A number's value is
    language-agnostic, so such options now skip translation entirely
    and are preserved exactly as-is, with an automatic pass score
    (nothing was translated, so there is nothing to verify).

    FIXED (category-check evidence, two rounds): the same principle
    now also applies to formal logical/mathematical notation -- both
    special symbols AND short letter-shorthand (e.g. predicate logic
    'Tdc') -- which NLLB likewise mishandles by attempting natural-
    language translation on language-agnostic symbols. Also now
    applies the same corruption-word removal already proven throughout
    this project to every translated question and option, closing a
    real gap where this pipeline was the only one in the project
    without that safety net."""
    if contains_formal_logic_notation(question):
        tig_question = question  # preserved exactly, formal notation is language-agnostic
        q_score = 1.0
    else:
        tig_question = translator.translate(question, "tir_Ethi")
        tig_question = remove_corrupted_words(tig_question)
        q_score = translator.roundtrip_verify(question, tig_question)

    tig_options = []
    option_scores = []
    for opt in options:
        if is_pure_numeric_option(opt) or contains_formal_logic_notation(opt):
            tig_options.append(opt)  # preserved exactly, never translated
            option_scores.append(1.0)
        else:
            tig_opt = translator.translate(opt, "tir_Ethi")
            tig_opt = remove_corrupted_words(tig_opt)
            opt_score = translator.roundtrip_verify(opt, tig_opt)
            tig_options.append(tig_opt)
            option_scores.append(opt_score)

    all_scores = [q_score] + option_scores
    all_passed = all(s >= MIN_ROUNDTRIP_SIMILARITY for s in all_scores)

    return tig_question, tig_options, all_passed, {"question_score": q_score, "option_scores": option_scores}


def translate_and_verify_batch(translator: Translator, rows: list) -> list:
    """Process a batch of MMLU-Pro rows using 3 GPU calls total instead of
    22 serial calls per row.  Returns a list of
    (tig_question, tig_options, all_passed, scores) tuples — same interface
    as translate_and_verify_item so process_items needs only a small change.

    Algorithm:
      Phase 1 — classify every text as passthrough or to-translate.
      Phase 2 — one batched NLLB call: all non-passthrough texts → Tigrinya.
      Phase 3 — one batched NLLB call: all Tigrinya translations → English.
      Phase 4 — one batched LaBSE call: score all (original, back) pairs.
      Phase 5 — reassemble per-row results from the flat result arrays."""

    # ── Phase 1: classify ────────────────────────────────────────────────
    passthrough_q   = []   # bool per row
    passthrough_opts = []  # list[bool] per row

    # Parallel flat lists — index i corresponds to one translatable text
    translate_keys   = []  # (row_idx, "q" | "o<n>")
    translate_texts  = []  # original English text to forward-translate

    for r_idx, row in enumerate(rows):
        q_pass = contains_formal_logic_notation(row["question"])
        passthrough_q.append(q_pass)
        if not q_pass:
            translate_keys.append((r_idx, "q"))
            translate_texts.append(row["question"])

        opt_flags = []
        for o_idx, opt in enumerate(row["options"]):
            o_pass = is_pure_numeric_option(opt) or contains_formal_logic_notation(opt)
            opt_flags.append(o_pass)
            if not o_pass:
                translate_keys.append((r_idx, f"o{o_idx}"))
                translate_texts.append(opt)
        passthrough_opts.append(opt_flags)

    # ── Phase 2: forward translation (eng → tir), one GPU call ──────────
    if translate_texts:
        tig_texts = translator.translate_batch(translate_texts, "eng_Latn", "tir_Ethi")
        tig_texts = [remove_corrupted_words(t) for t in tig_texts]
    else:
        tig_texts = []

    tig_map = {key: tig_texts[i] for i, key in enumerate(translate_keys)}

    # ── Phase 3: back-translation (tir → eng), one GPU call ─────────────
    if tig_texts:
        back_texts = translator.translate_batch(tig_texts, "tir_Ethi", "eng_Latn")
    else:
        back_texts = []

    # ── Phase 4: LaBSE scoring, one encode call ──────────────────────────
    scores_flat = translator.labse_scores_batch(translate_texts, back_texts)
    score_map = {key: scores_flat[i] for i, key in enumerate(translate_keys)}

    # ── Phase 5: assemble per-row results ────────────────────────────────
    results = []
    for r_idx, row in enumerate(rows):
        if passthrough_q[r_idx]:
            tig_q   = row["question"]
            q_score = 1.0
        else:
            tig_q   = tig_map[(r_idx, "q")]
            q_score = score_map[(r_idx, "q")]

        tig_opts   = []
        opt_scores = []
        for o_idx, opt in enumerate(row["options"]):
            if passthrough_opts[r_idx][o_idx]:
                tig_opts.append(opt)
                opt_scores.append(1.0)
            else:
                tig_opts.append(tig_map[(r_idx, f"o{o_idx}")])
                opt_scores.append(score_map[(r_idx, f"o{o_idx}")])

        all_passed = all(s >= MIN_ROUNDTRIP_SIMILARITY for s in [q_score] + opt_scores)
        results.append((tig_q, tig_opts, all_passed, {
            "question_score": q_score,
            "option_scores":  opt_scores,
        }))

    return results


def build_stratified_diagnostic_sample(dataset, per_category: int = 3):
    """Selects a small number of items from EVERY category, not just
    whichever category a plain --sample N happens to draw from first.
    Built specifically because the initial dry-run tests only ever drew
    from the 'business' category, leaving open the real possibility
    that STEM categories (math, chemistry, physics, engineering --
    likely to contain equations, chemical formulas, or mixed
    alphanumeric notation the numeric-option fix doesn't catch) behave
    differently and were never actually checked."""
    by_cat = defaultdict(list)
    for i, cat in enumerate(dataset["category"]):
        if len(by_cat[cat]) < per_category:
            by_cat[cat].append(i)
    all_indices = []
    for cat in sorted(by_cat.keys()):
        all_indices.extend(by_cat[cat])
    print(f"Stratified diagnostic sample: {len(all_indices)} items across {len(by_cat)} categories "
          f"({per_category} per category)")
    return all_indices, by_cat


def count_lines(path: Path) -> int:
    """Count non-empty lines in a JSONL file (resume support)."""
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def process_items(translator, dataset, indices, output_file, quarantine_file,
                  split_name, sample=None, skip=0):
    if sample:
        indices = indices[:sample]

    if skip > 0:
        print(f"  [{split_name}] Resuming — skipping first {skip} already-done items.")
        indices = indices[skip:]

    accepted = 0
    quarantined = 0
    count = 0
    category_stats = defaultdict(lambda: {"accepted": 0, "quarantined": 0})

    import time
    with open(output_file, "a", encoding="utf-8") as out_f, \
         open(quarantine_file, "a", encoding="utf-8") as q_f:

        for batch_start in range(0, len(indices), QUESTION_BATCH_SIZE):
            batch_idx  = indices[batch_start:batch_start + QUESTION_BATCH_SIZE]
            batch_rows = [dataset[idx] for idx in batch_idx]

            global_pos = skip + count + 1
            print(f"  [{split_name}] batch {batch_start//QUESTION_BATCH_SIZE + 1} "
                  f"(items {global_pos}–{global_pos + len(batch_idx) - 1} of {skip + len(indices)}) "
                  f"cat={batch_rows[0]['category']} — translating...", flush=True)
            t0 = time.time()

            batch_results = translate_and_verify_batch(translator, batch_rows)

            elapsed = time.time() - t0
            print(f"  [{split_name}] batch done in {elapsed:.1f}s", flush=True)

            for row, (tig_question, tig_options, passed, scores) in zip(batch_rows, batch_results):
                question = row["question"]
                options  = row["options"]
                category = row["category"]

                record = {
                    "question_id":            row["question_id"],
                    "question":               tig_question,
                    "options":                tig_options,
                    "answer_index":           row["answer_index"],
                    "answer":                 row["answer"],
                    "category":               category,
                    "english_original_question": question,
                    "english_original_options":  options,
                    "roundtrip_scores":       scores,
                    "split":                  split_name,
                    "source":                 "synthetic:nllb_mmlu_pro_translated",
                }

                if passed:
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()
                    accepted += 1
                    category_stats[category]["accepted"] += 1
                else:
                    q_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    q_f.flush()
                    quarantined += 1
                    category_stats[category]["quarantined"] += 1

                count += 1

            if count % 10 == 0 or count == len(indices):
                print(f"  [{split_name}] {count}/{len(indices)} processed "
                      f"({accepted} accepted, {quarantined} quarantined) "
                      f"[+{skip} previously done]", flush=True)

    print(f"  -> {split_name}: {accepted} accepted, {quarantined} quarantined "
          f"({quarantined / max(accepted + quarantined, 1) * 100:.1f}% quarantine rate)")

    if len(category_stats) > 1:
        print(f"  Per-category breakdown:")
        for cat in sorted(category_stats.keys()):
            stats = category_stats[cat]
            total = stats["accepted"] + stats["quarantined"]
            rate = stats["quarantined"] / max(total, 1) * 100
            print(f"    {cat:20s}: {stats['accepted']}/{total} accepted ({rate:.0f}% quarantined)")

    return category_stats


def merge_shards(num_shards: int):
    """Merge shard files into final train.jsonl / quarantine.jsonl / eval_HELD_OUT.jsonl."""
    print(f"\nMerging {num_shards} shards...")

    for final_file, pattern in [
        (TRAIN_FILE,      "train_shard_{}.jsonl"),
        (QUARANTINE_FILE, "quarantine_shard_{}.jsonl"),
    ]:
        total = 0
        with open(final_file, "w", encoding="utf-8") as out_f:
            for i in range(num_shards):
                shard_path = OUTPUT_DIR / pattern.format(i)
                if not shard_path.exists():
                    print(f"  WARNING: {shard_path.name} not found — skipping.")
                    continue
                with open(shard_path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            out_f.write(line)
                            total += 1
        print(f"  {final_file.name}: {total} records merged from {num_shards} shards")

    # eval is written directly to EVAL_FILE (only one shard writes it)
    if EVAL_FILE.exists():
        n = count_lines(EVAL_FILE)
        print(f"  {EVAL_FILE.name}: {n} records (already final)")

    print(f"\nFinal outputs:")
    print(f"  {TRAIN_FILE}")
    print(f"  {EVAL_FILE}")
    print(f"  {QUARANTINE_FILE}")


def main():
    print("[SCRIPT VERSION CHECK] Running with formal-logic-notation (v2: incl. letter-shorthand) + corruption-removal fixes (2026-07-19)")
    parser = argparse.ArgumentParser(description="Translate MMLU-Pro into Tigrinya with a held-out eval split")
    parser.add_argument("--dry-run", action="store_true", help="Small test run")
    parser.add_argument("--sample", type=int, default=None, help="Limit items per split, for --dry-run")
    parser.add_argument("--category-check", action="store_true",
                        help="Diagnostic: test a small sample from EVERY category")
    parser.add_argument("--per-category", type=int, default=3,
                        help="Items per category for --category-check (default 3)")
    parser.add_argument("--all", action="store_true", help="Full production run")
    # ── sharding ──────────────────────────────────────────────────────────────
    parser.add_argument("--shard-id", type=int, default=0,
                        help="Which shard to process (0-indexed). Default: 0")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total number of shards. Default: 1 (no sharding)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only process the eval split (run after all training shards finish)")
    parser.add_argument("--merge", action="store_true",
                        help="Merge all shard files into final outputs (run after all shards finish)")
    args = parser.parse_args()

    # ── merge mode ────────────────────────────────────────────────────────────
    if args.merge:
        merge_shards(args.num_shards)
        return

    if not args.dry_run and not args.all and not args.category_check and not args.eval_only:
        print("Specify --dry-run --sample N, --category-check, --eval-only, or --all")
        return

    print("Loading TIGER-Lab/MMLU-Pro 'test' split...")
    dataset = load_dataset("TIGER-Lab/MMLU-Pro", "default", split="test")
    print(f"Loaded {len(dataset)} questions across {len(set(dataset['category']))} categories")

    translator = Translator()

    if args.category_check:
        print(f"\n{'='*60}\nCategory-coverage diagnostic\n{'='*60}")
        sample_idx, _ = build_stratified_diagnostic_sample(dataset, per_category=args.per_category)
        process_items(translator, dataset, sample_idx, TRAIN_FILE, QUARANTINE_FILE, "category_check")
        print(f"\nReview the per-category breakdown above before running --all.")
        return

    train_idx, eval_idx = stratified_split(dataset)
    sample = args.sample if args.dry_run else None

    # ── eval-only mode ────────────────────────────────────────────────────────
    if args.eval_only:
        print(f"\n{'='*60}\nProcessing EVAL portion (HELD OUT)\n{'='*60}")
        skip = count_lines(EVAL_FILE) + count_lines(QUARANTINE_FILE.parent / "quarantine_eval.jsonl")
        process_items(translator, dataset, eval_idx, EVAL_FILE, QUARANTINE_FILE, "eval",
                      sample=sample, skip=skip)
        print(f"\nEval done. {EVAL_FILE}")
        return

    # ── shard training portion ────────────────────────────────────────────────
    n   = args.num_shards
    sid = args.shard_id

    if n < 1 or sid < 0 or sid >= n:
        print(f"Invalid shard args: --shard-id {sid} --num-shards {n}")
        return

    # Divide train_idx evenly; last shard absorbs remainder
    total_train = len(train_idx)
    shard_size  = total_train // n
    shard_start = shard_size * sid
    shard_end   = shard_size * (sid + 1) if sid < n - 1 else total_train
    shard_idx   = train_idx[shard_start:shard_end]

    # Shard-specific output files (single shard → use canonical filenames)
    if n == 1:
        shard_train_file = TRAIN_FILE
        shard_q_file     = QUARANTINE_FILE
    else:
        shard_train_file = OUTPUT_DIR / f"train_shard_{sid}.jsonl"
        shard_q_file     = OUTPUT_DIR / f"quarantine_shard_{sid}.jsonl"

    # Resume: count items already written to this shard's files
    already_done = count_lines(shard_train_file) + count_lines(shard_q_file)

    print(f"\n{'='*60}")
    print(f"SHARD {sid+1} of {n} — items {shard_start}–{shard_end-1} of train_idx ({len(shard_idx)} items)")
    if already_done:
        print(f"  Resuming from item {already_done} ({already_done} already written)")
    print(f"  Output: {shard_train_file.name}")
    print(f"{'='*60}")

    process_items(translator, dataset, shard_idx,
                  shard_train_file, shard_q_file,
                  f"train_shard_{sid}", sample=sample, skip=already_done)

    print(f"\nShard {sid} done.")
    if n > 1:
        remaining = [i for i in range(n) if i != sid]
        if remaining:
            print(f"  Still needed: shards {remaining}")
            print(f"  After ALL shards finish, run:")
            print(f"    python scripts\\translate_mmlu_pro.py --eval-only")
            print(f"    python scripts\\translate_mmlu_pro.py --merge --num-shards {n}")


if __name__ == "__main__":
    main()
