# Pro6000 runbook — copy-paste, in order

Paths verified against `F:\Amharic - Tigrigna Project\Backup\WORKSPACE` and the
VS Code screenshot. SSH alias from the screenshot is `pro6000-training`.

**The real layout is not what the earlier scripts assumed.** Everything below
uses the actual one:

```
/workspace/atsbaha_tigrinya/
├── checkpoints/cpt_combined/{stage1_ckpts, stage1_final}   <- NOT cpt_v1
├── checkpoints/sft_v1/
├── scripts/run_cpt.py
├── sft_data/
│   ├── generate_sft.py  merge_and_fix_sft.py  generate_group_e.py
│   ├── run_sft.py
│   ├── SFT_output/     <- group_a..e jsonl live here
│   ├── tigrinya/       <- the corpus, one folder per source
│   └── logs/
└── logs/
```

---

## STOP — three things are wrong right now

Fix these before running anything. Each is silent.

> **Note for readers of this repository.** The patches described below are
> already applied to the scripts here. The pre-patch versions are not
> published, because running one would overwrite the evaluation splits.
> This section is kept as the record of what the patches changed.

**1. `run_sft.py` would destroy your evaluation sets.** Its `DATA_FILES`
still names the original unsplit files, so SFT would train on all 1,273 MCQ
test records, all 2,640 Group A test records and all 1,293 Group C test
records. Nothing in the output would show it; the accuracy figure afterwards
would look fine and mean nothing.

**2. `run_sft.py` would train from the base model.** `CPT_BASE` points at
`checkpoints/cpt_v1`, which does not exist — the real directory is
`cpt_combined`. `resolve_model()` logs a *warning* and falls back to stock
Gemma 4, then trains to completion. You would get a normal-looking checkpoint
with none of Stage 1 in it. This is the Section 90 failure class exactly.

**3. `SFT_DIR` is `/workspace/sft_data/SFT_output`, which does not exist.** The
real path is under `atsbaha_tigrinya/`. Files are skipped, not errored.

`65_run_sft.patch` fixes all three, makes the missing-checkpoint case fatal
unless you pass `--allow-base-model`, and adds an upfront check that every
`_TRAIN` file is present.

Also note: `scripts/run_cpt.py` (53,774 B) and `sft_data/run_cpt.py`
(38,537 B) are two **different** versions of the same script. Your local copy
is newer than both. Use `scripts/` and delete or rename the `sft_data/` one.

---

## 0. Apply the patches locally (Windows, PowerShell)

```powershell
cd "F:\Amharic - Tigrigna Project\scripts"
python -c "import shutil; [shutil.copy(f, f.replace('.py','_BEFORE_PATCH.py')) for f in ['merge_and_fix_sft.py','generate_group_e.py','run_sft.py']]"
git apply --verbose 56_merge_and_fix_sft.patch 2>$null; if ($LASTEXITCODE -ne 0) { patch -p0 merge_and_fix_sft.py < 56_merge_and_fix_sft.patch }
git apply --verbose 58_generate_group_e.patch  2>$null; if ($LASTEXITCODE -ne 0) { patch -p0 generate_group_e.py  < 58_generate_group_e.patch }
git apply --verbose 65_run_sft.patch           2>$null; if ($LASTEXITCODE -ne 0) { patch -p0 run_sft.py           < 65_run_sft.patch }
python -m py_compile merge_and_fix_sft.py generate_group_e.py run_sft.py
```

If `patch` is not installed, just use the `*_PATCHED.py` files I sent and copy
them over the originals after backing them up.

---

## 1. Upload — scripts and the evaluation splits

```powershell
$R = "pro6000-training:/workspace/atsbaha_tigrinya"

# scripts
scp "F:\Amharic - Tigrigna Project\scripts\generate_sft.py"        "$R/sft_data/"
scp "F:\Amharic - Tigrigna Project\scripts\merge_and_fix_sft.py"   "$R/sft_data/"
scp "F:\Amharic - Tigrigna Project\scripts\generate_group_e.py"    "$R/sft_data/"
scp "F:\Amharic - Tigrigna Project\scripts\run_sft.py"             "$R/sft_data/"
scp "F:\Amharic - Tigrigna Project\scripts\run_cpt.py"             "$R/scripts/"
scp "F:\Amharic - Tigrigna Project\scripts\split_group_d.py"       "$R/sft_data/"

# the held-out splits — SFT will refuse to start without these
ssh pro6000-training "mkdir -p /workspace/atsbaha_tigrinya/sft_data/eval/{mcq_split,qa_split,d_split}"
scp "F:\Amharic - Tigrigna Project\data\eval\mcq_split\*" "$R/sft_data/eval/mcq_split/"
scp "F:\Amharic - Tigrigna Project\data\eval\qa_split\*"  "$R/sft_data/eval/qa_split/"

# Ollama supervision kit
scp "F:\Amharic - Tigrigna Project\probe_ollama.sh"  "pro6000-training:/workspace/"
scp "F:\Amharic - Tigrigna Project\ollama.service"   "pro6000-training:/workspace/"
scp "F:\Amharic - Tigrigna Project\run_pro6000.sh"   "pro6000-training:/workspace/"
```

Verify the transfer landed intact:

```bash
ssh pro6000-training
cd /workspace/atsbaha_tigrinya/sft_data
wc -l eval/mcq_split/*.jsonl eval/qa_split/*.jsonl
# expect: mcq_test_heldout 1273, group_b_synthetic_existing_TRAIN 4907,
#         group_b_with_explanations_TRAIN 1824+, run3_TRAIN 1824+,
#         group_a_TEST 2640, group_a_TRAIN 23907,
#         group_c_TEST 1293, group_c_TRAIN 11633
wc -l SFT_output/group_c_generated_qa.jsonl     # must be 12926
```

---

## 2. Split Group D, then upload nothing — do it on the server

```bash
ssh pro6000-training
cd /workspace/atsbaha_tigrinya/sft_data

python split_group_d.py --diagnostic --in SFT_output/group_d_translation_pairs.jsonl

python split_group_d.py --run \
  --in SFT_output/group_d_translation_pairs.jsonl \
  --out-dir eval/d_split
```

Expect 2,000 test / 98,000 train and `source-key overlap test/train : 0`.

---

## 3. Make Ollama a supervised service — before any generation

The daemon was observed dying on its own (log 93.9). This is the step that
stops that from wasting a multi-hour run.

```bash
ssh pro6000-training
chmod +x /workspace/probe_ollama.sh
/workspace/probe_ollama.sh
```

Read section 2 of its output. If `OLLAMA_NUM_PARALLEL` is not listed there, it
is not in force no matter what any shell exports.

```bash
sudo cp /workspace/ollama.service /etc/systemd/system/ollama.service
sudo systemctl daemon-reload
sudo systemctl enable --now ollama
/workspace/probe_ollama.sh          # confirm Restart=always and the env took
```

No sudo? Use the `--user` unit instead and enable lingering:

```bash
mkdir -p ~/.config/systemd/user
cp /workspace/ollama-user.service ~/.config/systemd/user/ollama.service
systemctl --user daemon-reload && systemctl --user enable --now ollama
sudo loginctl enable-linger $USER    # needs an admin once; without it the
loginctl show-user $USER -p Linger   # daemon dies when you disconnect
```

Then:

```bash
ollama pull qwen3:32b
python -c "import ollama; print(ollama.__version__)"   # if this fails: pip install ollama
```

---

## 4. Generation — CoT and Group E

Set the root once; the runner defaults were written for a different layout.

```bash
ssh pro6000-training
tmux new -s gen
export ROOT=/workspace/atsbaha_tigrinya
export CORPUS=$ROOT/sft_data/tigrinya
export SFT=$ROOT/sft_data/SFT_output
export SCRIPTS=$ROOT/sft_data
export TIGRINYA_NUM_CTX=8192
```

**4a. Dry-prompt check — no GPU, seconds.** Confirms the corpus pools are found
and the `gutenberg_tigrinya` duplicate guard fires.

```bash
python $SCRIPTS/generate_group_e.py --diagnostic --dry-prompt --limit 1 \
  --data-dir $CORPUS --gen-script $SCRIPTS/generate_sft.py --target 100 \
  2>&1 | grep -E '^\[init\]|^\[disc\]|^  \[disc\]|WARNING'
```

Every topic must show a non-zero passage count, and
`gutenberg_tigrinya.jsonl` must be reported as skipped in favour of its
`_FILTERED` sibling.

**4b. CoT, both arms, 40 records each.** Arm B halves the Ollama calls.

```bash
mkdir -p $ROOT/out/cot_a $ROOT/out/cot_b
ln -sf $SFT/group_c_generated_qa.jsonl $ROOT/out/cot_a/
ln -sf $SFT/group_c_generated_qa.jsonl $ROOT/out/cot_b/

python -u $SCRIPTS/merge_and_fix_sft.py --cot-only \
  --sft-dir $ROOT/out/cot_a --model qwen3:32b \
  --cot-target 40 --cot-min-complexity 0.65 \
  --cot-workers 6 --cot-source two-call 2>&1 | tee $ROOT/logs/cot_a.log

python -u $SCRIPTS/merge_and_fix_sft.py --cot-only \
  --sft-dir $ROOT/out/cot_b --model qwen3:32b \
  --cot-target 40 --cot-min-complexity 0.65 \
  --cot-workers 6 --cot-source qa-pairs 2>&1 | tee $ROOT/logs/cot_b.log
```

Compare the two `[cot] wall / kept record` lines — then **read ten records from
each** before choosing. The clock cannot decide this one: the qa-pairs question
is extractive and may not require reasoning at all, which passes every
automated gate and fails the only test that matters.

**4c. CoT production** (set `--cot-source` to whichever arm you chose):

```bash
python -u $SCRIPTS/merge_and_fix_sft.py --cot-only \
  --sft-dir $SFT --model qwen3:32b \
  --cot-target 1000 --cot-min-complexity 0.65 \
  --cot-workers 6 --cot-source two-call --cot-resume \
  2>&1 | tee -a $ROOT/logs/cot_produce.log
```

**4d. Group E — measure first, 100 records.** `--target 100` is the smallest
that produces the real format mix; at 20 the clarify and decline formats are
never generated at all.

```bash
rm -f $SFT/group_e_conversational_run3.jsonl   # 0-byte leftover on the server

python -u $SCRIPTS/generate_group_e.py --run --resume \
  --data-dir $CORPUS \
  --out $ROOT/out/group_e_measure.jsonl \
  --gen-script $SCRIPTS/generate_sft.py \
  --model qwen3:32b --target 100 --workers 6 --num-ctx 8192 --seed 20260815 \
  --exclude-from $SFT/group_e_conversational.jsonl \
                 $SFT/group_e_conversational_run2.jsonl \
  2>&1 | tee $ROOT/logs/group_e_measure.log
```

While it runs, in another pane: `ollama ps` must show **100% GPU**. Any CPU
split makes the timing meaningless.

**4e. Group E production, 5,000 records:**

```bash
python -u $SCRIPTS/generate_group_e.py --run --resume \
  --data-dir $CORPUS \
  --out $SFT/group_e_conversational_run3.jsonl \
  --gen-script $SCRIPTS/generate_sft.py \
  --model qwen3:32b --target 5000 --workers 6 --num-ctx 8192 --seed 20260817 \
  --exclude-from $SFT/group_e_conversational.jsonl \
                 $SFT/group_e_conversational_run2.jsonl \
                 $ROOT/out/group_e_measure.jsonl \
  2>&1 | tee -a $ROOT/logs/group_e_produce.log
```

Killed at any point, re-run the identical command — `--resume` continues from
what is on disk and skips the passages already used.

---

## 5. Stage 2 CPT

Stop Ollama first: the 32B model holds ~20 GB that training needs.

```bash
ssh pro6000-training
sudo systemctl stop ollama          # or: systemctl --user stop ollama
tmux new -s cpt
```

**5a. Read the Stage 1 runtime — this converts every time estimate into a
measurement:**

```bash
python - <<'PY'
import json, glob
for p in sorted(glob.glob("/workspace/atsbaha_tigrinya/checkpoints/cpt_combined/**/trainer_state.json", recursive=True)):
    st = json.load(open(p))
    last = st["log_history"][-1]
    for e in st["log_history"]:
        if "train_runtime" in e:
            print(f"{p}\n  runtime {e['train_runtime']/3600:.2f} h   "
                  f"{e.get('train_steps_per_second',0):.4f} steps/s")
    print(f"  last step {last.get('step')}  epoch {last.get('epoch')}")
PY
```

**5b. Smoke run, 20 steps** — catches a broken checkpoint load in minutes
rather than hours, and gives the real seconds-per-step:

```bash
python -u /workspace/atsbaha_tigrinya/scripts/run_cpt.py --run --stage2-only \
  --resume-from /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage1_final \
  --output /workspace/atsbaha_tigrinya/checkpoints/cpt_smoke \
  --max-steps 20 --full-finetune \
  2>&1 | tee /workspace/atsbaha_tigrinya/logs/stage2_smoke.log
```

Check `eval_loss` is near Stage 1's 1.607 and **not** ≈ 12.4766 — that value is
`ln(262144)` and means the transformer weights loaded as zeros.

**5c. Stage 2 proper — use `stage2_pro6000.sh`, not a bare command.**

`run_cpt.py` requires `--native-glob`, and the example in its own docstring
(`/workspace/corpus/native/*.jsonl`) matches nothing — that placeholder is what
killed the first Stage 2 launch. `resume_cpt.sh` has the correct 21-file list
but its base path `/workspace/sft_data/tigrinya` no longer exists. The script
below is `resume_cpt.sh` rebased onto `/workspace/atsbaha_tigrinya/sft_data`,
with every one of the 21 files verified present, and it checks all of them
before touching the GPU.

```bash
scp "F:\Amharic - Tigrigna Project\stage2_pro6000.sh" pro6000-training:/workspace/atsbaha_tigrinya/
ssh pro6000-training
chmod +x /workspace/atsbaha_tigrinya/stage2_pro6000.sh
tmux new -s cpt
EPOCHS=1 EVAL_CHUNKS=200 /workspace/atsbaha_tigrinya/stage2_pro6000.sh
```

Epoch count is your biggest lever. Section 89 defines the anneal as "the final
10 to 15 percent of steps" ≈ 300 steps; the script default of 3 epochs is 3,334
steps, about 12× that and 1.5× your entire Stage 1 run.

`EVAL_CHUNKS=200` matters as much. Measured from Stage 1's `trainer_state.json`,
each evaluation took **1,553 s at 500 chunks**, and Stage 2 runs 25 of them
regardless of length — 10.8 h of pure evaluation. At 200 chunks that falls to
~4.3 h, still over ~800 k held-out tokens.

Crashed? Resume mid-stage:

```bash
python -u /workspace/atsbaha_tigrinya/scripts/run_cpt.py --run --stage2-only \
  --resume-from /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage1_final \
  --resume-stage2 /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage2_ckpts/checkpoint-XXX \
  --output /workspace/atsbaha_tigrinya/checkpoints/cpt_combined --full-finetune
```

---

## 6. SFT

```bash
ssh pro6000-training
tmux new -s sft
cd /workspace/atsbaha_tigrinya/sft_data

python -u run_sft.py --diagnostic
```

The diagnostic must print `[data] all 6 *_TRAIN files present` and
`[model] CPT checkpoint: .../stage2_final`. If it prints `NO CPT CHECKPOINT`
it now exits rather than quietly training from stock Gemma 4.

```bash
python -u run_sft.py --run 2>&1 | tee /workspace/atsbaha_tigrinya/logs/sft_v1.log
```

Before the real run, check the assistant-length histogram in the diagnostic
output. Section 87.5 flagged that the SFT median was 116 tokens against a
100–200 word deployment target; the CoT and Group E records generated in step 4
are what corrects that, so confirm the median moved before committing.

---

## Order and duration — measured, not estimated

Anchored on **42.9 s/optimizer-step**, read from `cpt_combined_run.log`, and
**1,553 s/evaluation at 500 chunks**, read from Stage 1's `trainer_state.json`.

| Step | Needs GPU | Duration |
|---|---|---|
| 1–2 upload + Group D split | no | ~30 min |
| 3 Ollama service | no | ~15 min |
| 4b CoT arms (2 × 40 records) | yes | ~1 h |
| 4c CoT production (1,000) | yes | ~½ day |
| 4d–e Group E (5,000) | yes | ~1–2 days |
| **5 Stage 2** | yes | see below |
| 6 SFT (3,704 steps) | yes | **~5–7 h** |

Stage 2, by epoch count, at `EVAL_CHUNKS=200`:

| | steps | training | evaluation | total |
|---|---:|---:|---:|---:|
| Stage 1 (what actually happened) | 2,195 | 26.2 h | 4.7 h | **30.9 h** |
| ~300 steps (Section 89 design) | 300 | 3.6 h | 4.3 h | **7.9 h** |
| 1 epoch | 1,111 | 13.2 h | 4.3 h | **17.6 h** |
| 2 epochs | 2,222 | 26.5 h | 4.3 h | **30.8 h** |
| 3 epochs (script default) | 3,334 | 39.7 h | 4.3 h | **44.0 h** |

At the design-conformant 300 steps, **evaluation costs more than the training**
— which is why `EVAL_CHUNKS` is a parameter of `stage2_pro6000.sh`.

Generation and training cannot overlap: Ollama's ~20 GB and the trainer compete
for the same card, and `stage2_pro6000.sh` refuses to start while `ollama serve`
is running.

**Total: roughly 3–4 days of GPU time** with Stage 2 at one epoch.
