# Server Commands — Ready to Copy

## When SSH Access is Restored

### Step 1 — Upload setup script + CPT script
```powershell
# Run from local PowerShell
scp "F:\Amharic - Tigrigna Project\scripts\setup_server.sh" pro6000-training:/workspace/sft_data/scripts/
scp "F:\Amharic - Tigrigna Project\scripts\run_cpt.py"  pro6000-training:/workspace/sft_data/scripts/
```

### Step 2 — Run server setup (creates folder + conda env)
```bash
# On the server
bash /workspace/sft_data/scripts/setup_server.sh
```
Expected output: folder tree + CUDA detection + package install + verification printout.

### Step 3 — Check what corpus files exist on the server
```bash
# Find native corpus JSONL files
find /workspace -name "*.jsonl" | grep -v SFT_output | grep -v sft_output | head -30

# Check the main corpus locations
ls /workspace/sft_data/
ls /workspace/ | head -20
```

### Step 4 — Run CPT diagnostic (no GPU needed, just reads data)
```bash
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/run_cpt.py \
    --diagnostic \
    --native-glob "/workspace/corpus/native/*.jsonl" \
    --translated-glob "/workspace/corpus/translated/*.jsonl" \
    --output /workspace/atsbaha_tigrinya/checkpoints/cpt_v1
```
Paste output to Claude — adjust glob paths based on Step 3 results.

### Step 5 — Download script 59 output (if it finished while locked out)
```powershell
# Run from local PowerShell
scp pro6000-training:/workspace/sft_data/SFT_output/group_b_with_explanations.jsonl "F:\Amharic - Tigrigna Project\data\sft_output\"
scp pro6000-training:/workspace/sft_data/logs/59_run2.log "F:\Amharic - Tigrigna Project\logs\"
```

### Step 6 — Check what SFT scripts still need to run
Scripts that were pending when SSH was lost:
- Script 58: `--workers 4 --target 6000` (target raised from 3000; slices flipped to 5% clarify / 10% decline per P2.2)
- Script 56 CoT: `--cot-only --cot-min-complexity 0.65 --cot-target 1000 --workers 4`

```bash
# Check if script 59 finished
tail -30 /workspace/sft_data/logs/59_run2.log

# Check SFT output files
ls -lh /workspace/sft_data/SFT_output/
```

### Step 7 — Train the Amharic drift classifier (script 63)

First upload the new script:
```powershell
# Run from local PowerShell
scp "F:\Amharic - Tigrigna Project\scripts\train_amharic_detector.py" pro6000-training:/workspace/sft_data/scripts/
```

Run diagnostic to verify data paths:
```bash
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/train_amharic_detector.py train \
    --diagnostic \
    --tigrinya-glob "/workspace/sft_data/corpus/BBC_Tigrinya_cleaned_dedup.jsonl" \
                   "/workspace/sft_data/corpus/Chilot_Laws_cleaned_dedup.jsonl" \
    --amharic-glob "/workspace/sft_data/SFT_output/BBC_Amharic_synthetic.jsonl"
```
Adjust globs to match actual file locations from Step 3.

Train the classifier (fast — sklearn, no GPU):
```bash
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/train_amharic_detector.py train \
    --tigrinya-glob "/workspace/sft_data/corpus/BBC_Tigrinya_cleaned_dedup.jsonl" \
                   "/workspace/sft_data/corpus/Chilot_Laws_cleaned_dedup.jsonl" \
    --amharic-glob "/workspace/sft_data/SFT_output/BBC_Amharic_synthetic.jsonl" \
    --model-out /workspace/atsbaha_tigrinya/models/amharic_detector.pkl
```
Expected output: vocabulary size, test accuracy (target ≥95%), top n-gram tables.
Save the accuracy number — it goes into the thesis methods chapter.

Score the merged SFT file after script 56 final merge:
```bash
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/train_amharic_detector.py score \
    --model /workspace/atsbaha_tigrinya/models/amharic_detector.pkl \
    --input /workspace/sft_data/SFT_output/all_sft_final.jsonl
```
Look at flagged% per task_type. Any group above 5% flagged warrants review.

---

## CPT Training Commands (after diagnostic is reviewed)

### Full two-stage CPT run (in tmux)
```bash
tmux new-session -s cpt_run
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/run_cpt.py \
    --run \
    --model google/gemma-3-4b-it \
    --native-glob "/workspace/corpus/native/*.jsonl" \
    --translated-glob "/workspace/corpus/translated/*.jsonl" \
    --output /workspace/atsbaha_tigrinya/checkpoints/cpt_v1 \
    2>&1 | tee /workspace/atsbaha_tigrinya/logs/cpt_v1.log
```
Detach: Ctrl+B then D.

### Check CPT progress
```bash
tail -f /workspace/atsbaha_tigrinya/logs/cpt_v1.log
```

### Stage 1 only (then pause to evaluate before Stage 2)
```bash
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/run_cpt.py \
    --run --stage1-only \
    --model google/gemma-3-4b-it \
    --native-glob "/workspace/corpus/native/*.jsonl" \
    --translated-glob "/workspace/corpus/translated/*.jsonl" \
    --output /workspace/atsbaha_tigrinya/checkpoints/cpt_v1
```

### Stage 2 only (after reviewing Stage 1)
```bash
/opt/conda/bin/conda run -n ti_llm python /workspace/sft_data/scripts/run_cpt.py \
    --run --stage2-only \
    --model google/gemma-3-4b-it \
    --native-glob "/workspace/corpus/native/*.jsonl" \
    --resume-from /workspace/atsbaha_tigrinya/checkpoints/cpt_v1/stage1_final \
    --output /workspace/atsbaha_tigrinya/checkpoints/cpt_v1
```

---

## Gemma 4 E4B — Confirm Model ID Before Training

Before Step 5, verify the correct HuggingFace model ID:
```bash
/opt/conda/bin/conda run -n ti_llm python -c "
from huggingface_hub import list_models
for m in list_models(author='google', search='gemma', limit=20):
    print(m.modelId)
"
```
Look for the 4B instruct variant. Pass the correct ID via --model.
