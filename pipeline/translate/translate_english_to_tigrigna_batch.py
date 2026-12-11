"""
Batch-Translate English Chunks to Tigrigna (NLLB)
====================================================
Translates the chunked English corpus (from select_english_corpus.py)
into Tigrigna using Meta's NLLB-200-1.3B model.

Key features:
  - BATCHED translation (not one-at-a-time) for real GPU throughput
  - Resume-safe: saves progress every N chunks, safe to interrupt/restart
  - Reports REAL measured throughput and a live ETA after the first
    few batches, rather than guessing in advance

Run:
    python scripts/translate_english_to_tigrigna_batch.py

Requirements: pip install transformers torch sentencepiece
"""

import json
import os
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE = r"F:\Amharic - Tigrigna Project"
INPUT_FILE = os.path.join(BASE, "data", "raw", "english_for_translation",
                           "english_chunks_to_translate.jsonl")
OUTPUT_FILE = os.path.join(BASE, "data", "raw", "custom", "gemini_generated",
                            "english_to_tigrigna_translated.jsonl")
PROGRESS_FILE = os.path.join(BASE, "data", "raw", "english_for_translation",
                              "_translation_progress.json")

BATCH_SIZE = 16          # chunks translated per GPU call — tune based on VRAM
MAX_INPUT_LENGTH = 256   # tokens
MAX_OUTPUT_LENGTH = 300  # tokens
SAVE_EVERY_N_BATCHES = 20  # checkpoint frequency


def load_progress():
    """Load the index of the last completed chunk, if resuming."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f).get("last_completed_index", -1)
    return -1


def save_progress(index):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump({"last_completed_index": index}, f)


def main():
    print("=" * 70)
    print("BATCH TRANSLATION: English -> Tigrigna (NLLB-200-1.3B)")
    print("=" * 70)

    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found.")
        print("Run scripts/select_english_corpus.py first.")
        return

    # Load all chunks into memory (JSONL is line-based, manageable even at
    # tens of MB; only the raw text, not the model, needs to fit in RAM)
    print("Loading chunks...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    print(f"Total chunks to translate: {len(chunks):,}")

    start_index = load_progress() + 1
    if start_index > 0:
        print(f"Resuming from chunk {start_index:,} (already completed)")

    remaining = chunks[start_index:]
    if not remaining:
        print("Nothing left to translate — already complete!")
        return

    # Load NLLB model
    print("\nLoading NLLB-200-1.3B model onto GPU...")
    model_name = "facebook/nllb-200-1.3B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, torch_dtype=torch.float16
    ).to("cuda")
    model.eval()
    print("Model loaded.")

    tokenizer.src_lang = "eng_Latn"
    target_lang_id = tokenizer.convert_tokens_to_ids("tir_Ethi")

    # Open output in append mode so resumed runs don't lose prior results
    out_mode = "a" if start_index > 0 else "w"
    outfile = open(OUTPUT_FILE, out_mode, encoding="utf-8")

    total_batches = (len(remaining) + BATCH_SIZE - 1) // BATCH_SIZE
    processed = 0
    batch_times = []
    overall_start = time.time()

    print(f"\nStarting translation: {len(remaining):,} chunks in "
          f"{total_batches:,} batches of {BATCH_SIZE}")
    print("(First few batches establish real throughput — ETA appears after batch 5)\n")

    with torch.no_grad():
        for batch_num in range(total_batches):
            batch_start_time = time.time()

            batch_start = batch_num * BATCH_SIZE
            batch_end = min(batch_start + BATCH_SIZE, len(remaining))
            batch = remaining[batch_start:batch_end]
            texts = [item["text"] for item in batch]

            try:
                inputs = tokenizer(
                    texts, return_tensors="pt", truncation=True,
                    max_length=MAX_INPUT_LENGTH, padding=True
                ).to("cuda")

                outputs = model.generate(
                    **inputs,
                    forced_bos_token_id=target_lang_id,
                    max_new_tokens=MAX_OUTPUT_LENGTH,
                    num_beams=1,  # greedy — much faster than beam search at this scale
                )

                translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)

                for original, translation in zip(batch, translations):
                    record = {
                        "messages": [
                            {"role": "system",
                             "content": "You are a translator. Translate English to Tigrigna."},
                            {"role": "user",
                             "content": f"Translate to Tigrigna: {original['text']}"},
                            {"role": "assistant", "content": translation}
                        ],
                        "source": f"translated:english_{original.get('source', 'unknown')}"
                    }
                    outfile.write(json.dumps(record, ensure_ascii=False) + "\n")

                processed += len(batch)

            except torch.cuda.OutOfMemoryError:
                print(f"  [OOM] Batch {batch_num} too large, skipping this batch. "
                      f"Consider lowering BATCH_SIZE.")
                torch.cuda.empty_cache()
                continue

            batch_time = time.time() - batch_start_time
            batch_times.append(batch_time)

            # Checkpoint
            if (batch_num + 1) % SAVE_EVERY_N_BATCHES == 0:
                outfile.flush()
                save_progress(start_index + batch_end - 1)

            # Report progress with real ETA after enough samples
            if batch_num == 4 or (batch_num + 1) % 20 == 0:
                avg_batch_time = sum(batch_times[-20:]) / len(batch_times[-20:])
                chunks_per_sec = BATCH_SIZE / avg_batch_time
                remaining_batches = total_batches - batch_num - 1
                eta_seconds = remaining_batches * avg_batch_time
                eta_hours = eta_seconds / 3600

                elapsed = time.time() - overall_start
                print(f"  Batch {batch_num+1:,}/{total_batches:,} | "
                      f"{processed:,} chunks done | "
                      f"{chunks_per_sec:.1f} chunks/sec | "
                      f"elapsed: {elapsed/60:.1f} min | "
                      f"ETA: {eta_hours:.1f} hours remaining")

    outfile.close()
    save_progress(len(chunks) - 1)

    total_time = time.time() - overall_start
    print("\n" + "=" * 70)
    print(f"TRANSLATION COMPLETE")
    print(f"  Total chunks translated: {processed:,}")
    print(f"  Total time: {total_time/3600:.1f} hours")
    print(f"  Output saved to: {OUTPUT_FILE}")
    print("=" * 70)


if __name__ == "__main__":
    main()
