#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/atsbaha_tigrinya

D=/workspace/sft_data/tigrinya
CK=/workspace/atsbaha_tigrinya/checkpoints/cpt_combined

python scripts/run_cpt.py --run --full-finetune \
  --model google/gemma-4-E4B-it \
  --output "$CK" \
  --resume-from "$CK/stage1_ckpts/checkpoint-200" \
  --eval-max-chunks 500 \
  --batch-size 2 --grad-accum 16 \
  --probe-file "$D/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl" \
  --native-glob \
    "$D/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl" \
    "$D/BBC_s2/BBC_s2_training_ready.jsonl" \
    "$D/Chilot_Laws/chilot_laws_training_ready.jsonl" \
    "$D/ERIPM/eripm_tigrinya_training_ready.jsonl" \
    "$D/GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl" \
    "$D/Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl" \
    "$D/InternetArchive_s2/InternetArchive_s2_training_ready.jsonl" \
    "$D/Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl" \
    "$D/Orthodox_s2/Orthodox_s2_training_ready.jsonl" \
    "$D/TGHAT/tghat_training_ready.jsonl" \
    "$D/Wikipedia_s2/Wikipedia_s2_training_ready_clean.jsonl" \
    "$D/docx_s2/docx_s2_training_ready.jsonl" \
    "$D/glocr/glocr_unsegmented_cleaned.jsonl" \
    "$D/hplt/hplt_tigrinya_training_ready_v2.jsonl" \
    "$D/masakhanews/masakhanews_tigrinya_cleaned.jsonl" \
    "$D/news_tigrinya/news_tigrinya.jsonl" \
    "$D/telegram_s2/telegram_s2_training_ready.jsonl" \
    "$D/various_left_s2/various_left_s2_training_ready.jsonl" \
    "$D/various_s2/various_s2_training_ready.jsonl" \
    "$D/wikipedia_native/wikipedia_tigrinya_cleaned.jsonl" \
    "$D/wurayna_s2/wurayna_s2_training_ready.jsonl" \
  --translated-glob \
    "$D/english_news_translated/english_news_translated_pretrain.jsonl" \
    "$D/gutenberg_translated/gutenberg_translated_pretrain.jsonl" \
    "$D/open_textbooks_translated/open_textbooks_translated_pretrain.jsonl" \
    "$D/openstax_translated/openstax_translated_pretrain.jsonl" \
    "$D/wikipedia_translated/wikipedia_translated_pretrain.jsonl"
