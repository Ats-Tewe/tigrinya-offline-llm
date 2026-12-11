#!/bin/bash
# run_group_e_pro6000.sh — Group E conversational generation on the 96 GB card
# =============================================================================
# WHY THIS MOVED OFF THE 4090
# ---------------------------
# qwen3:32b at Q4_K_M is ~20 GB of weights against the 4090's 24 GB. It fits,
# but with almost nothing spare, so a single stream saturates the card and
# extra workers buy little. On 96 GB the weights plus 6-8 concurrent KV caches
# all fit, and workers scale roughly linearly.
#
# WHY --target 5000 AND NOT 6000
# ------------------------------
# The plan target is 6,000 records TOTAL. Runs 1 and 2 produced 367 + 602 = 969
# that are kept and merged, so this run needs 5,031 more. 5,000 is the round
# number; the merge step reports the exact total.
#
# WHAT THE HISTORICAL SHORTFALL ACTUALLY WAS
# ------------------------------------------
# Runs 1 and 2 look like they suffered massive rejection: 6,785 and 13,747
# rejected against a few hundred kept. They did not. Of those 20,532
# rejections, 20,296 were "Failed to connect to Ollama" — the endpoint died
# partway through and every remaining job failed instantly against it. Genuine
# content rejections were 224 in total.
#
# Acceptance rate on calls that REACHED the model is 969/1,202 = 80.6%. So
# 5,000 records needs roughly 6,200 successful generations, not the tens of
# thousands the raw rejection counts imply. --oversample 2.5 (the default)
# queues far more than enough.
#
# WHY --seed AND --exclude-from
# -----------------------------
# The passage pool is shuffled with a FIXED seed and jobs are taken from the
# head of it, while `used` is rebuilt empty each run. A run at the default seed
# therefore starts from exactly the passages runs 1 and 2 already consumed.
# Records written before this fix carry no passage_md5, so they cannot be
# excluded by hash; changing the seed reshuffles the draw instead, which makes
# collision proportional to the spent fraction (969 of 46,295 passages, ~2%)
# rather than guaranteed. --exclude-from is passed anyway so that any file that
# DOES carry passage_md5 is honoured, and so the next run after this one can
# exclude this one exactly.

set -euo pipefail

ROOT=${ROOT:-~/tigrinya_gen}          # override if the pro6000 layout differs
CORPUS=$ROOT/corpus
SCRIPTS=$ROOT/scripts
OUT=$ROOT/out
LOGS=$ROOT/logs
SFT=$ROOT/sft_output
MODEL=qwen3:32b

mkdir -p "$OUT" "$LOGS"
export OLLAMA_HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}
export OLLAMA_NUM_PARALLEL=6

echo "=== preflight ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ollama list | grep -q "$MODEL" || { echo "ERROR: $MODEL not pulled"; exit 1; }
python -c "import ollama" 2>/dev/null || { echo "ERROR: pip install ollama"; exit 1; }

# Force a reload at the context this job needs. An already-resident model keeps
# whatever context it was loaded with, so without this the num_ctx below is
# ignored for the life of the existing instance.
ollama stop "$MODEL" 2>/dev/null || true

echo
echo "=== Group E conversational (target 5,000) ==="
python "$SCRIPTS/generate_group_e.py" --run \
  --data-dir "$CORPUS" \
  --out "$OUT/group_e_conversational_run4.jsonl" \
  --gen-script "$SCRIPTS/generate_sft.py" \
  --model "$MODEL" \
  --target 5000 \
  --workers 6 \
  --num-ctx 8192 \
  --seed 20260817 \
  --exclude-from "$SFT/group_e_conversational.jsonl" \
                 "$SFT/group_e_conversational_run2.jsonl" \
  2>&1 | tee "$LOGS/group_e_pro6000.log"

echo
echo "=== done ==="
wc -l "$OUT"/group_e_conversational_run4.jsonl \
      "$SFT"/group_e_conversational.jsonl \
      "$SFT"/group_e_conversational_run2.jsonl 2>/dev/null || true
echo
echo "NEXT: merge all three run files, then dedupe. A ~2% passage collision"
echo "with the earlier runs is expected and is why the merge must dedupe."
