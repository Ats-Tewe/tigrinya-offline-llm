#!/bin/bash
# stage2_pro6000.sh — Stage 2 native-only anneal, corrected for the real layout
# =============================================================================
# Rebuilt from resume_cpt.sh, which is the invocation that actually completed
# Stage 1. Only two things changed, and both were necessary:
#
#   1. D=/workspace/sft_data/tigrinya  ->  /workspace/atsbaha_tigrinya/sft_data/tigrinya
#      /workspace/sft_data no longer exists (confirmed 2026-08 on the server:
#      "ls: cannot access '/workspace/sft_data': No such file or directory").
#      resume_cpt.sh as it stands would fail on every one of its 26 paths.
#
#   2. --eval-max-chunks 500 -> 200. See THE EVALUATION COST below.
#
# The 21 native and 5 translated filenames are unchanged and were each verified
# to exist under the new base. The translated glob is omitted entirely because
# Stage 2 is native-only; passing it would load ~1.3 GB for nothing.
#
# WHY THE EXPLICIT FILE LIST AND NOT A WILDCARD
# ---------------------------------------------
# Stage 2's first launch died on the placeholder from the script's own
# docstring, "/workspace/corpus/native/*.jsonl", which matched nothing:
#
#     WARNING no files matched pattern: /workspace/corpus/native/*.jsonl
#     [error] no native texts loaded — check --native-glob patterns
#
# That is the fourth incident in the path-specification class of Section 90.6.
# A wildcard over sft_data/tigrinya/*/ would also silently pull in the
# synthetic and MMLU folders, and both halves of gutenberg_tigrinya — the raw
# 388 MB file AND its 376 MB _FILTERED derivative, the duplicate-source defect
# from 93.1. An explicit list cannot do either. It is longer to read and it is
# the reason this run is reproducible.
#
# THE EVALUATION COST — READ BEFORE CHOOSING --stage2-epochs
# ----------------------------------------------------------
# Measured from Stage 1's trainer_state.json: eval_runtime was 1,553 s PER
# EVALUATION, at --eval-max-chunks 500. Stage 1 ran 11 evaluations, so 4.7 h of
# its ~31 h went to evaluation alone.
#
# Stage 2 sets eval_steps = total_steps // 25, i.e. 25 evaluations REGARDLESS
# of how long the stage is. At 500 chunks that is 10.8 h of evaluation whether
# you train for 300 steps or 3,334. Dropping to 200 chunks brings it to ~4.3 h
# and still evaluates on ~800 k tokens of held-out native text, which is far
# more than enough to drive early stopping.
#
# Measured cost at 42.9 s/optimizer-step (from cpt_combined_run.log):
#
#     --stage2-epochs 1   1,111 steps   13.2 h train  + 4.3 h eval  ~= 18 h
#     --stage2-epochs 2   2,222 steps   26.5 h train  + 4.3 h eval  ~= 31 h
#     --stage2-epochs 3   3,334 steps   39.7 h train  + 4.3 h eval  ~= 44 h
#
# Section 89 defines the anneal as "the final 10 to 15 percent of steps", which
# is ~300 steps — a third of one epoch. The script default is 3 epochs, about
# 12x that and 1.5x the entire Stage 1 run. One epoch is the compromise set
# below; change it deliberately, not by accident.

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT=/workspace/atsbaha_tigrinya
D=$ROOT/sft_data/tigrinya
CK=$ROOT/checkpoints/cpt_combined
EPOCHS=${EPOCHS:-1}
EVAL_CHUNKS=${EVAL_CHUNKS:-200}

cd "$ROOT"
mkdir -p logs

# ── preflight: every path, before the GPU is touched ────────────────────────
echo "=== preflight ==="
[ -d "$CK/stage1_final" ] || { echo "MISSING: $CK/stage1_final"; exit 1; }
echo "  OK   $CK/stage1_final"
n=$(ls "$CK/stage1_final"/model-*.safetensors 2>/dev/null | wc -l)
[ "$n" -eq 7 ] || { echo "  stage1_final has $n shards, expected 7"; exit 1; }
echo "  OK   7 safetensors shards present"

NATIVE=(
  "$D/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl"
  "$D/BBC_s2/BBC_s2_training_ready.jsonl"
  "$D/Chilot_Laws/chilot_laws_training_ready.jsonl"
  "$D/ERIPM/eripm_tigrinya_training_ready.jsonl"
  "$D/GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl"
  "$D/Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl"
  "$D/InternetArchive_s2/InternetArchive_s2_training_ready.jsonl"
  "$D/Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl"
  "$D/Orthodox_s2/Orthodox_s2_training_ready.jsonl"
  "$D/TGHAT/tghat_training_ready.jsonl"
  "$D/Wikipedia_s2/Wikipedia_s2_training_ready_clean.jsonl"
  "$D/docx_s2/docx_s2_training_ready.jsonl"
  "$D/glocr/glocr_unsegmented_cleaned.jsonl"
  "$D/hplt/hplt_tigrinya_training_ready_v2.jsonl"
  "$D/masakhanews/masakhanews_tigrinya_cleaned.jsonl"
  "$D/news_tigrinya/news_tigrinya.jsonl"
  "$D/telegram_s2/telegram_s2_training_ready.jsonl"
  "$D/various_left_s2/various_left_s2_training_ready.jsonl"
  "$D/various_s2/various_s2_training_ready.jsonl"
  "$D/wikipedia_native/wikipedia_tigrinya_cleaned.jsonl"
  "$D/wurayna_s2/wurayna_s2_training_ready.jsonl"
)

missing=0
for f in "${NATIVE[@]}"; do
  if [ -f "$f" ]; then
    printf "  OK   %-52s %s\n" "$(basename "$f")" "$(du -h "$f" | cut -f1)"
  else
    echo "  MISS $f"; missing=1
  fi
done
[ "$missing" -eq 0 ] || {
  echo
  echo "  One or more corpus files are missing. Stage 2 loads NOTHING and exits"
  echo "  with 'no native texts loaded' — the same failure as the first attempt."
  exit 1
}
echo "  ${#NATIVE[@]} native files present"

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | sed 's/^/  /'
if pgrep -f "ollama serve" >/dev/null; then
  echo
  echo "  *** OLLAMA IS RUNNING — it holds ~20 GB the trainer needs. ***"
  echo "  sudo systemctl stop ollama    (or: systemctl --user stop ollama)"
  exit 1
fi

echo
echo "=== Stage 2: native-only anneal, ${EPOCHS} epoch(s), eval on ${EVAL_CHUNKS} chunks ==="
echo "    resuming weights from : $CK/stage1_final"
echo "    writing to            : $CK/stage2_final"
echo

python -u scripts/run_cpt.py --run --full-finetune --stage2-only \
  --model google/gemma-4-E4B-it \
  --output "$CK" \
  --resume-from "$CK/stage1_final" \
  --stage2-epochs "$EPOCHS" \
  --eval-max-chunks "$EVAL_CHUNKS" \
  --batch-size 2 --grad-accum 16 \
  --probe-file "$D/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl" \
  --native-glob "${NATIVE[@]}" \
  2>&1 | tee "logs/stage2_$(date +%Y%m%d_%H%M).log"

echo
echo "=== done ==="
ls -la "$CK/stage2_final" 2>/dev/null || echo "stage2_final not written — check the log"
echo
echo "Sanity check before SFT: the first eval_loss should be near Stage 1's"
echo "1.6072. A value close to 12.4766 is ln(262144) and means the transformer"
echo "weights loaded as zeros — stop and do not proceed."
