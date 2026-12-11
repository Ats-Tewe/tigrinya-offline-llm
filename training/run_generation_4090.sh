#!/bin/bash
# run_generation_4090.sh — fill the two SFT data gaps on the RTX 4090
# =====================================================================
# Group E conversational :   969 of a 6,000 target
# Chain-of-thought       :   173 broken records, 0 regenerated
#
# Both need Ollama + a GPU. The 4090 is idle, so this runs there while
# pro6000 is reserved for Stage 2.
#
# WHY --workers 2 AND NOT 4
# -------------------------
# qwen3:32b at Q4_K_M is ~20 GB against the 4090's 24 GB, leaving roughly
# 4 GB for KV cache. Group E's three-turn format has a 2,560-token budget,
# so each concurrent request costs real cache. On the 96 GB pro6000 four or
# eight workers were safe; here two is the ceiling. If you see Ollama
# evicting the model between calls, drop to 1.
#
# WHY NOT A SMALLER MODEL
# -----------------------
# qwen3:14b would fit comfortably, but the existing 969 Group E records
# were generated with qwen3:32b. Switching models mid-dataset means half
# the group comes from a different generator, which is a confound you would
# have to disclose and could not undo. Keep 32b.

set -euo pipefail

ROOT=~/tigrinya_gen
CORPUS=$ROOT/corpus
SCRIPTS=$ROOT/scripts
OUT=$ROOT/out
LOGS=$ROOT/logs
MODEL=qwen3:32b

mkdir -p "$OUT" "$LOGS"
export OLLAMA_HOST=http://127.0.0.1:11434
# 1, not 2. Each parallel slot gets its own KV cache; at two slots the 32B
# weights plus caches exceeded 24 GB and Ollama silently split the model across
# CPU and GPU ("18%/82% CPU/GPU", GPU utilisation 10%). Nothing errors — it is
# just many times slower, which is the expensive way to find out.
export OLLAMA_NUM_PARALLEL=1

# Group E has MOVED to run_group_e_pro6000.sh. A 32B model on a 24 GB card is
# saturated by a single stream, so workers do not scale here and 5,000 records
# would take days. This script now runs CoT only, which is ~1,000 records and
# is a reasonable fit for the 4090 while Group E runs on the 96 GB card.

echo "=== preflight ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ollama list | grep -q "$MODEL" || { echo "ERROR: $MODEL not pulled"; exit 1; }
python - <<'PY'
import os,sys
for p in ("corpus","scripts/generate_group_e.py","scripts/generate_sft.py",
          "scripts/merge_and_fix_sft.py","sft_output/group_c_generated_qa.jsonl"):
    full=os.path.expanduser(f"~/tigrinya_gen/{p}")
    print(f"  {'OK  ' if os.path.exists(full) else 'MISS'}  {p}")
    if not os.path.exists(full): sys.exit(1)
PY

# ── 1. Chain-of-thought first: shorter, so it validates the stack cheaply ────
# ~1,000 records x 2 Ollama calls. Threshold lowered from 0.75 to 0.65 because
# the pool at 0.75 was only 671 BBC passages — too few to reach the target
# after rejections. The real quality control is the downstream output gates.
echo
echo "=== CoT regeneration ==="
python "$SCRIPTS/merge_and_fix_sft.py" \
  --sft-dir "$ROOT/sft_output" \
  --cot-only \
  --model "$MODEL" \
  --cot-min-complexity 0.65 \
  --cot-target 1000 \
  2>&1 | tee "$LOGS/cot.log"

echo
echo "=== done ==="
wc -l "$ROOT/sft_output/cot_regenerated.jsonl" 2>/dev/null || true
echo
echo "Group E is NOT run here — see run_group_e_pro6000.sh."
