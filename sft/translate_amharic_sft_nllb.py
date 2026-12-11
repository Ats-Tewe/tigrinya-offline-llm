"""
`translate_amharic_sft_nllb`: Translate Amharic Instruction Datasets to Tigrinya (NLLB)
========================================================================
Continues the `translate_quran_nllb`-33 NLLB pipeline pattern. Translates Amharic
Dolly and AmharicStoryQA instruction datasets into Tigrinya, growing
the Tigrinya SFT corpus with content diverse from the existing
Alpaca-Tigrinya data (general-purpose instructions + narrative QA).

Includes the critical fix already discovered in `repair_repetitions`:
no_repeat_ngram_size=3, applied from the start this time (not needed
as a repair pass afterward).

Input:
  data/raw/finetuning/amharic_dolly_15k.json
  data/raw/finetuning/amharic_story_qa.json

Output:
  data/cleaned/final/tigrinya/SFT_synthetic/dolly_tigrinya.jsonl
  data/cleaned/final/tigrinya/SFT_synthetic/storyqa_tigrinya.jsonl
  data/parallel/AM_TI_Dolly.tsv
  data/parallel/AM_TI_StoryQA.tsv

Checkpoints (resume-safe, same pattern as `translate_quran_nllb`/31):
  data/cleaned/final/tigrinya/SFT_synthetic/.ckpt_dolly.json
  data/cleaned/final/tigrinya/SFT_synthetic/.ckpt_storyqa.json

Usage:
    python scripts\\translate_amharic_sft_nllb.py --dry-run
    python scripts\\translate_amharic_sft_nllb.py
    python scripts\\translate_amharic_sft_nllb.py --dataset dolly
    python scripts\\translate_amharic_sft_nllb.py --batch-size 8
"""

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Windows XET crash fix

import argparse
import json
import re
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
FINETUNING_DIR = ROOT / "data" / "raw" / "finetuning"
# Reclassified: per the project's own established synthetic-data policy
# (Section 9.8 of PREPROCESSING_DOCUMENTATION.md), NLLB-translated content
# belongs in the PRETRAINING synthetic corpus, not treated as primary SFT
# data -- same treatment as the existing Quran/English-document
# translations, given the same class of translation noise observed here.
OUTPUT_DIR = ROOT / "data" / "cleaned" / "final" / "tigrinya" / "Instructions_synthetic"
PARALLEL_DIR = ROOT / "data" / "parallel"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PARALLEL_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "dolly": {
        "hf_id": "iocuydi/amharic-dolly-15k",
        "output_jsonl": OUTPUT_DIR / "dolly_tigrinya.jsonl",
        "output_tsv": PARALLEL_DIR / "AM_TI_Dolly.tsv",
        "checkpoint": OUTPUT_DIR / ".ckpt_dolly.json",
    },
    "storyqa": {
        "hf_id": "israel/AmharicStoryQA_instruction-tuning",
        "output_jsonl": OUTPUT_DIR / "storyqa_tigrinya.jsonl",
        "output_tsv": PARALLEL_DIR / "AM_TI_StoryQA.tsv",
        "checkpoint": OUTPUT_DIR / ".ckpt_storyqa.json",
    },
    "walia": {
        "hf_id": "EthioNLP/Amharic_Instruction_dataset",
        "output_jsonl": OUTPUT_DIR / "walia_tigrinya.jsonl",
        "output_tsv": PARALLEL_DIR / "AM_TI_Walia.tsv",
        "checkpoint": OUTPUT_DIR / ".ckpt_walia.json",
    },
}

MODEL_NAME = "facebook/nllb-200-distilled-1.3B"


def load_model(model_size="1.3B"):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_map = {
        "600M": "facebook/nllb-200-distilled-600M",
        "1.3B": "facebook/nllb-200-distilled-1.3B",
        "3.3B": "facebook/nllb-200-3.3B",
    }
    model_name = model_map.get(model_size, MODEL_NAME)
    print(f"Loading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"Model loaded on {device}.")
    return model, tokenizer, device


def translate_batch(model, tokenizer, device, texts, src_lang="amh_Ethi", tgt_lang="tir_Ethi"):
    """Batch translation with the repetition-loop fix (no_repeat_ngram_size=3)
    applied from the start -- learned from `repair_repetitions`'s repair work."""
    tokenizer.src_lang = src_lang
    inputs = tokenizer(texts, return_tensors="pt", truncation=True,
                       max_length=256, padding=True).to(device)
    tgt_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tgt_id,
            max_new_tokens=256,
            max_length=None,
            num_beams=1,
            no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


MIN_OUTPUT_CHARS_GENERATIVE = 20  # outputs shorter than this are almost
                                    # certainly classification labels
                                    # (e.g. "positive"/"negative"), not
                                    # natural generative responses -- skip them


def clean_amharic_text(text):
    """Light cleaning before translation -- strip stray whitespace/artifacts."""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def parse_storyqa_record(item):
    """StoryQA has a different structure than Dolly: a multiple-choice
    reading-comprehension format with a bare answer LETTER, not a
    natural-language response. This extracts the actual text of the
    correct choice instead of just translating a meaningless letter,
    and filters out non-Amharic records (this dataset is bilingual)."""
    if item.get("language", "").strip().lower() != "amharic":
        return None

    raw_input = item.get("input", "")
    response_letter = item.get("response", "").strip()
    if not raw_input or not response_letter:
        return None

    # Split off the story+question portion from the "Choices:" section
    choices_match = re.search(r'Choices:\s*(.*?)(?:Your answer|$)', raw_input, re.DOTALL)
    if not choices_match:
        return None
    choices_block = choices_match.group(1)
    instruction_part = raw_input[:choices_match.start()].strip()

    # Find the text of the option matching the response letter, e.g. "B) ..."
    option_pattern = re.compile(
        rf'{re.escape(response_letter)}\)\s*(.*?)(?=\n\s*[A-D]\)|\Z)', re.DOTALL)
    option_match = option_pattern.search(choices_block)
    if not option_match:
        return None

    answer_text = clean_amharic_text(option_match.group(1))
    instruction_text = clean_amharic_text(instruction_part)

    if len(instruction_text) < 20 or len(answer_text) < 3:
        return None

    return {"instruction": instruction_text, "output": answer_text}


def load_records(dataset_name, cfg):
    """Loads directly from the Hugging Face cache (already downloaded
    earlier via download_datasets.py) -- no manual export step needed."""
    from datasets import load_dataset, concatenate_datasets

    hf_id = cfg["hf_id"]
    print(f"  Loading from Hugging Face cache: {hf_id}")
    try:
        ds = load_dataset(hf_id)
    except Exception as e:
        print(f"  ERROR loading {hf_id}: {e}")
        return []

    all_data = concatenate_datasets([ds[split] for split in ds])

    records = []
    skipped_empty = 0
    skipped_non_amharic = 0

    for item in all_data:
        if dataset_name == "storyqa":
            parsed = parse_storyqa_record(item)
            if parsed is None:
                if item.get("language", "").strip().lower() != "amharic":
                    skipped_non_amharic += 1
                else:
                    skipped_empty += 1
                continue
            records.append(parsed)
        elif dataset_name == "walia":
            # Walia combines instruction + optional input (Alpaca-style
            # extra context), and mixes in classification sub-tasks
            # (e.g. datasource="afrisent") whose outputs are single
            # labels, not natural language -- filtered out by length.
            instruction = item.get("instruction") or ""
            extra_input = item.get("input") or ""
            output = item.get("output") or ""

            if extra_input.strip():
                full_instruction = f"{instruction.strip()}\n{extra_input.strip()}"
            else:
                full_instruction = instruction.strip()

            full_instruction = clean_amharic_text(full_instruction)
            output = clean_amharic_text(output)

            if len(output) < MIN_OUTPUT_CHARS_GENERATIVE:
                skipped_empty += 1
                continue
            if len(full_instruction) < 5:
                skipped_empty += 1
                continue
            records.append({"instruction": full_instruction, "output": output})
        else:
            instruction = item.get("instruction") or item.get("question") or ""
            output = item.get("output") or item.get("response") or item.get("answer") or ""
            instruction = clean_amharic_text(instruction)
            output = clean_amharic_text(output)
            if len(instruction) < 5 or len(output) < 3:
                skipped_empty += 1
                continue
            records.append({"instruction": instruction, "output": output})

    if dataset_name == "storyqa":
        print(f"  Filtered: {skipped_non_amharic} non-Amharic records skipped, "
              f"{skipped_empty} unparseable records skipped")

    if not records and skipped_empty > 0:
        print(f"  WARNING: 0 usable records -- all {skipped_empty} filtered out.")
        print(f"  This means the field names ('instruction'/'question', "
              f"'output'/'response'/'answer') don't match this dataset's "
              f"actual columns. Here is the real structure:")
        print(f"  Actual column names: {all_data.column_names}")
        if len(all_data) > 0:
            print(f"  First raw record: {dict(all_data[0])}")

    return records


def preview_dataset(dataset_name, cfg, n=5):
    """Quick inspection helper -- prints raw records and field names
    before any cleaning or translation, so you can see exactly what
    the source data looks like."""
    from datasets import load_dataset, concatenate_datasets

    hf_id = cfg["hf_id"]
    print(f"\n{'='*70}")
    print(f"PREVIEW: {dataset_name}  ({hf_id})")
    print(f"{'='*70}")

    ds = load_dataset(hf_id)
    print(f"Splits available: {list(ds.keys())}")
    all_data = concatenate_datasets([ds[split] for split in ds])
    print(f"Total records: {len(all_data):,}")
    print(f"Field names: {all_data.column_names}\n")

    for i in range(min(n, len(all_data))):
        item = all_data[i]
        print(f"--- Record {i+1} ---")
        for key, value in item.items():
            preview_value = str(value)[:200]
            print(f"  {key}: {preview_value}")
        print()


def load_checkpoint(checkpoint_path):
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_index": -1}


def save_checkpoint(checkpoint_path, index):
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump({"completed_index": index}, f)


def process_dataset(dataset_name, cfg, model, tokenizer, device, batch_size, dry_run, max_records=None):
    print(f"\n{'='*70}")
    print(f"Processing: {dataset_name}")
    print(f"{'='*70}")

    records = load_records(dataset_name, cfg)
    if not records:
        return
    print(f"  Loaded {len(records):,} records")

    if max_records and len(records) > max_records:
        records = records[:max_records]
        print(f"  Capped to first {max_records:,} records for this run")

    if dry_run:
        print("  DRY RUN -- translating 3 samples only (both instruction AND output)")
        sample_instructions = [r["instruction"] for r in records[:3]]
        sample_outputs = [r["output"] for r in records[:3]]
        translated_instructions = translate_batch(model, tokenizer, device, sample_instructions)
        translated_outputs = translate_batch(model, tokenizer, device, sample_outputs)
        for i in range(len(records[:3])):
            print(f"  --- Sample {i+1} ---")
            print(f"    Instruction AM: {sample_instructions[i][:100]}")
            print(f"    Instruction TI: {translated_instructions[i][:100]}")
            print(f"    Output AM:      {sample_outputs[i][:100]}")
            print(f"    Output TI:      {translated_outputs[i][:100]}")
            print()
        return

    checkpoint = load_checkpoint(cfg["checkpoint"])
    start_index = checkpoint["completed_index"] + 1

    if start_index > 0:
        print(f"  Resuming from record {start_index:,}")

    jsonl_mode = "a" if start_index > 0 else "w"
    tsv_mode = "a" if start_index > 0 else "w"

    jsonl_file = open(cfg["output_jsonl"], jsonl_mode, encoding="utf-8")
    tsv_file = open(cfg["output_tsv"], tsv_mode, encoding="utf-8")
    if tsv_mode == "w":
        tsv_file.write("amharic\ttigrinya\n")

    pending = records[start_index:]
    total_batches = (len(pending) + batch_size - 1) // batch_size

    for batch_num in range(total_batches):
        batch_start = batch_num * batch_size
        batch = pending[batch_start:batch_start + batch_size]

        instructions = [r["instruction"] for r in batch]
        outputs = [r["output"] for r in batch]

        translated_instructions = translate_batch(model, tokenizer, device, instructions)
        translated_outputs = translate_batch(model, tokenizer, device, outputs)

        for i, r in enumerate(batch):
            ti_instruction = translated_instructions[i]
            ti_output = translated_outputs[i]

            chatml_record = {
                "messages": [
                    {"role": "system", "content": "<lang:tigrigna>\nRespond in Tigrigna."},
                    {"role": "user", "content": ti_instruction},
                    {"role": "assistant", "content": ti_output},
                ],
                "source": f"synthetic:nllb_{dataset_name}",
            }
            jsonl_file.write(json.dumps(chatml_record, ensure_ascii=False) + "\n")
            tsv_file.write(f"{r['instruction']}\t{ti_instruction}\n")
            tsv_file.write(f"{r['output']}\t{ti_output}\n")

        jsonl_file.flush()
        tsv_file.flush()

        completed_index = start_index + batch_start + len(batch) - 1
        save_checkpoint(cfg["checkpoint"], completed_index)

        if (batch_num + 1) % 10 == 0 or batch_num == total_batches - 1:
            done = batch_start + len(batch)
            print(f"  {done:,}/{len(pending):,} records translated "
                  f"(batch {batch_num+1}/{total_batches})")

    jsonl_file.close()
    tsv_file.close()

    if cfg["checkpoint"].exists():
        cfg["checkpoint"].unlink()

    print(f"  DONE: {dataset_name} -> {cfg['output_jsonl']}")


def main():
    parser = argparse.ArgumentParser(description="Translate Amharic SFT datasets to Tigrinya via NLLB")
    parser.add_argument("--dry-run", action="store_true", help="Preview 3 translations, no output written")
    parser.add_argument("--preview", action="store_true", help="Show raw dataset records, no model loaded, no translation")
    parser.add_argument("--dataset", choices=["dolly", "storyqa", "walia", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-records", type=int, default=None,
                       help="Cap translation to the first N records (useful for large datasets like Walia)")
    parser.add_argument("--model", choices=["600M", "1.3B", "3.3B"], default="1.3B")
    args = parser.parse_args()

    targets = DATASETS.items() if args.dataset == "all" else [(args.dataset, DATASETS[args.dataset])]

    if args.preview:
        for name, cfg in targets:
            preview_dataset(name, cfg)
        return

    model, tokenizer, device = load_model(args.model)

    for name, cfg in targets:
        process_dataset(name, cfg, model, tokenizer, device, args.batch_size, args.dry_run, args.max_records)

    print("\nAll requested datasets processed.")


if __name__ == "__main__":
    main()
