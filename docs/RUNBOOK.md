# Tigrinya LLM — Pro6000 runbook

Supersedes `GROUP_E_MEASUREMENT_PROTOCOL.md`, `PRO6000_RUN_PROTOCOL.md` and
`PRO6000_RUNBOOK.md`. **Delete `run_pro6000.sh` and `run_group_e_4090.sh`** —
both were written against `~/tigrinya_gen`, which does not exist on this
server, and `run_group_e_4090.sh` targets the retired 4090.

Verified layout (`/workspace/sft_data` does **not** exist — `resume_cpt.sh`
still points there and must not be used):

```
/workspace/atsbaha_tigrinya/            <- ROOT
├── scripts/run_cpt.py               <- use this copy, not sft_data/run_cpt.py
├── sft_data/
│   ├── 55_ 56_ 58_ 65_*.py
│   ├── tigrinya/                       <- corpus, 21 native + 5 translated
│   ├── SFT_output/                     <- group_a..e jsonl
│   └── eval/                           <- you create this in step 2
├── checkpoints/cpt_combined/           <- NOT cpt_v1
│   ├── stage1_ckpts/checkpoint-2195/   <- keep: holds trainer_state.json
│   └── stage1_final/                   <- 7 safetensors shards
└── logs/
```

Measured constants, from your own run: **42.9 s/optimizer-step**
(`cpt_combined_run.log`), **1,553 s/evaluation at 500 chunks**
(`trainer_state.json`), Stage 1 = 2,195 steps ≈ 31 h.

---

## Where each step runs

| step | where | what |
|---|---|---|
| 0 | **you** | native-speaker reading — no command |
| 1 | **Windows PowerShell** | upload everything |
| 2–9 | **Pro6000 server** | everything else |

Only step 1 runs on Windows. Once you `ssh pro6000-training` in step 2 you stay
there to the end. Steps 5–6 and 8–9 open `tmux` sessions so a dropped SSH
connection does not kill a multi-hour job.

**If you reconnect at any point, re-export first** — these are shell variables,
not files, and they die with the session:

```bash
# ON THE SERVER, after any reconnect
export ROOT=/workspace/atsbaha_tigrinya
export SFT=$ROOT/sft_data/SFT_output
export CORPUS=$ROOT/sft_data/tigrinya
export SCRIPTS=$ROOT/sft_data
export TIGRINYA_NUM_CTX=8192
tmux attach -t gen     # or: tmux ls
```

---

## Step 0 — the ten minutes that decides Stage 2

> ### ▶ RUN ON: **NOTHING — THIS ONE IS YOU**
> Read the file with your own eyes. No command to copy.

Read `generations_cpt_stage1.json` — 12 continuation pairs. Outstanding for
weeks, and it gates everything below.

- Reads as natural Tigrinya → run Stage 2 as-is, skip step 7.
- Reads as translationese → do step 7, and the corpus mix is worth the effort.

Nobody else can do this. Running Stage 2 first means spending 7–13 hours
correcting a problem you have not confirmed exists.

---

## Step 1 — upload

> ### ▶ RUN ON: **WINDOWS POWERSHELL**
> Your laptop. Working directory `F:\Amharic - Tigrigna Project`.

> **Note for readers of this repository.** The patches described below are
> already applied to the scripts here. The pre-patch versions are not
> published, because running one would overwrite the evaluation splits.
> This section is kept as the record of what the patches changed.

The `*_PATCHED.py` files are uploaded **under the real filenames**. No `patch`
tool needed, and your Windows originals stay untouched.

```powershell
# ═══ WINDOWS POWERSHELL ═══
$P = "F:\Amharic - Tigrigna Project"
$R = "pro6000-training:/workspace/atsbaha_tigrinya"

# patched scripts -> real names
scp "$P\scripts\generate_group_e.py"   "$R/sft_data/generate_group_e.py"
scp "$P\scripts\merge_and_fix_sft.py"  "$R/sft_data/merge_and_fix_sft.py"
scp "$P\scripts\run_sft.py"            "$R/sft_data/run_sft.py"

# unpatched but newer than the server copies
scp "$P\scripts\generate_sft.py"               "$R/sft_data/"
scp "$P\scripts\run_cpt.py"                    "$R/scripts/"

# new tooling
scp "$P\scripts\split_group_d.py"              "$R/sft_data/"
scp "$P\scripts\audit_corpus_quality.py"       "$R/sft_data/"
scp "$P\scripts\build_stage2_corpus.py"        "$R/sft_data/"
scp "$P\stage2_pro6000.sh"                        "$R/"
scp "$P\probe_ollama.sh"                          "pro6000-training:/workspace/"
scp "$P\ollama_keepalive.sh"                      "pro6000-training:/workspace/"

# held-out eval splits — SFT now refuses to start without these
ssh pro6000-training "mkdir -p /workspace/atsbaha_tigrinya/sft_data/eval/{mcq_split,qa_split,d_split}"
scp "$P\data\eval\mcq_split\*" "$R/sft_data/eval/mcq_split/"
scp "$P\data\eval\qa_split\*"  "$R/sft_data/eval/qa_split/"
```

---

## Step 2 — verify, and clear two known traps

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

```bash
# ═══ THIS FIRST LINE IS RUN FROM YOUR LAPTOP — it takes you to the server.
# ═══ EVERYTHING AFTER IT, AND EVERY BLOCK FROM HERE TO STEP 9, IS ON THE PRO6000.
ssh pro6000-training

export ROOT=/workspace/atsbaha_tigrinya
export SFT=$ROOT/sft_data/SFT_output
export CORPUS=$ROOT/sft_data/tigrinya
export SCRIPTS=$ROOT/sft_data
cd $ROOT

# the CoT input has failed transfer once before
wc -l $SFT/group_c_generated_qa.jsonl        # must be 12926

# eval splits
wc -l $SCRIPTS/eval/mcq_split/*.jsonl $SCRIPTS/eval/qa_split/*.jsonl

# trap 1: a 0-byte leftover collides with the new overwrite guard
rm -f $SFT/group_e_conversational_run3.jsonl

# trap 2: two diverged copies of run_cpt.py. Use scripts/, retire the other.
mv $SCRIPTS/run_cpt.py $SCRIPTS/run_cpt.py.STALE 2>/dev/null || true
ls -la $ROOT/scripts/run_cpt.py

# NOTE: the ollama client and model checks moved to step 4. `ollama list`
# needs a running daemon, and the daemon is not set up until then.
python -c "import ollama, inspect; print('client at', ollama.__file__); \
  print('has Client:', hasattr(ollama, 'Client')); \
  print('Client accepts timeout:', 'timeout' in inspect.signature(ollama.Client).parameters)"
```

Older builds of the `ollama` package have no `__version__` attribute — that
alone is harmless. What matters is the two booleans above. If either prints
`False`, run `pip install -U ollama`: the generators construct a
timeout-bounded `ollama.Client`, and on a build without it they fall back to an
untimed call, so a hung socket parks a worker for the rest of the run.

---

## Step 3 — split Group D

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
cd $SCRIPTS
python split_group_d.py --diagnostic --in SFT_output/group_d_translation_pairs.jsonl
python split_group_d.py --run \
  --in SFT_output/group_d_translation_pairs.jsonl \
  --out-dir eval/d_split
```

Expect 2,000 test / 98,000 train, `source-key overlap test/train : 0`.

**Before you ever run `--build-ti2en`:** it walks Group D tail-first and would
pull held-out pairs into training in reverse. The exclusion list is written to
`eval/d_split/group_d_TEST_source_hashes.json`; the guard to add is in
`EVAL_SPLIT_AUDIT.md` §2.

---

## Step 4 — supervise Ollama (no systemd on this host)

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

**`sudo systemctl` does not exist here.** `divc-h-training` is a container:
no PID 1 systemd, no `systemctl`, no `journalctl`. `ollama.service` and
`ollama-user.service` cannot be installed — delete both.

The requirement from log 93.9 stands regardless: the daemon was observed
terminating on its own while holding the model, and a multi-day job must
survive that. `ollama_keepalive.sh` is the supervisor that works here — a
restart loop that owns `ollama serve`, timestamps every exit, and comes back
automatically. It replaces `Restart=always`.

Upload it first (this one line is from Windows):

```powershell
# ═══ WINDOWS POWERSHELL ═══
scp "F:\Amharic - Tigrigna Project\ollama_keepalive.sh" "pro6000-training:/workspace/"
scp "F:\Amharic - Tigrigna Project\probe_ollama.sh"     "pro6000-training:/workspace/"
```

Then, on the server, give it its **own** tmux session — not the `gen` one:

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
chmod +x /workspace/ollama_keepalive.sh /workspace/probe_ollama.sh
rm -f /workspace/ollama.service /workspace/ollama-user.service   # unusable here

tmux new -s ollama
/workspace/ollama_keepalive.sh
#   ... leave it running, then press Ctrl-b then d to detach
```

Back at the shell, confirm and pull the model:

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
/workspace/probe_ollama.sh
```

Section 2 must now list `OLLAMA_NUM_PARALLEL=8` and `OLLAMA_KEEP_ALIVE=24h`,
read from the running process's own `/proc` entry. Section 3 must say
`ollama_keepalive.sh IS running`.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
ollama list | grep qwen3:32b || ollama pull qwen3:32b
```

**A correction to something I told you earlier.** I warned that
`export OLLAMA_NUM_PARALLEL=6` in a runner script is a no-op because Ollama
reads it in `ollama serve`, which under systemd never sees the exporting
shell. That is true on a systemd host and **false here** — with no systemd, the
shell that launches `ollama serve` is its parent and the daemon inherits
exactly what that shell exported. Exporting inside `ollama_keepalive.sh` is
therefore the correct mechanism, not a workaround. What still holds is the
narrower claim: exporting in a *different* shell from the one that starts the
daemon does nothing. `probe_ollama.sh` reads `/proc` either way, so it settles
the question without either of us having to be right.

**To stop it before Stage 2** (the trainer needs the ~20 GB):

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
tmux kill-session -t ollama
pkill -f 'ollama serve'
```

**If the container is restarted**, the loop dies with it — nothing inside a
container can prevent that. Re-run the tmux block above, then resume the
generator with the same command; `--resume` / `--cot-resume` pick up from disk.

---

## Step 5 — chain-of-thought generation

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
tmux new -s gen
export ROOT=/workspace/atsbaha_tigrinya SFT=$ROOT/sft_data/SFT_output
export CORPUS=$ROOT/sft_data/tigrinya SCRIPTS=$ROOT/sft_data
export TIGRINYA_NUM_CTX=8192

# 5a. dry-prompt check: seconds, no GPU, no Ollama call
python $SCRIPTS/generate_group_e.py --diagnostic --dry-prompt --limit 1 \
  --data-dir $CORPUS --gen-script $SCRIPTS/generate_sft.py --target 100 \
  2>&1 | grep -E '^\[init\]|^\[disc\]|^  \[disc\]|WARNING'
```

Every topic must show a non-zero passage count and `gutenberg_tigrinya.jsonl`
must be reported as skipped in favour of its `_FILTERED` sibling.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
# 5b. two arms, 40 records each. Arm B halves the Ollama calls.
mkdir -p $ROOT/out/cot_a $ROOT/out/cot_b
ln -sf $SFT/group_c_generated_qa.jsonl $ROOT/out/cot_a/
ln -sf $SFT/group_c_generated_qa.jsonl $ROOT/out/cot_b/

python -u $SCRIPTS/merge_and_fix_sft.py --cot-only --sft-dir $ROOT/out/cot_a \
  --model qwen3:32b --cot-target 40 --cot-min-complexity 0.65 \
  --cot-workers 6 --cot-source two-call 2>&1 | tee $ROOT/logs/cot_a.log

python -u $SCRIPTS/merge_and_fix_sft.py --cot-only --sft-dir $ROOT/out/cot_b \
  --model qwen3:32b --cot-target 40 --cot-min-complexity 0.65 \
  --cot-workers 6 --cot-source qa-pairs 2>&1 | tee $ROOT/logs/cot_b.log
```

Compare the two `wall / kept record` lines — **then read ten records from
each.** The clock cannot decide this: `qa-pairs` reuses an extractive question
that may not require reasoning at all, which passes every automated gate and
fails the only test that matters. `cot_question_source` is on every record.

### 5c — CoT production  (MEASURED, corrected 2026-08-25)

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
# TRAIN-ONLY VIEW. run_cot reads <sft-dir>/group_c_generated_qa.jsonl, and the
# unsplit file contains the 1,293 held-out Group C test records — 79 of the 860
# eligible BBC passages came from them. Symlinking the _TRAIN file is what
# stops CoT records being built on test passages and then trained on.
mkdir -p $ROOT/out/cot_prod
ln -sf $SCRIPTS/eval/qa_split/group_c_generated_qa_TRAIN.jsonl \
       $ROOT/out/cot_prod/group_c_generated_qa.jsonl

python -u $SCRIPTS/merge_and_fix_sft.py --cot-only --sft-dir $ROOT/out/cot_prod \
  --model qwen3:32b --cot-target 700 --cot-min-complexity 0.65 \
  --cot-workers 8 --cot-source two-call --cot-resume \
  2>&1 | tee -a $ROOT/logs/cot_produce.log
```

**The first line must read `781 distinct BBC passages`, not 860.** 860 means the
symlink did not take and you are generating from held-out test passages.

`--cot-source qa-pairs` is not viable and should not be retried: it produced
**4 records from 860 passages**, all other 856 rejected `no_paired_question`.
The pool builder takes the last line of the user turn and keeps it only if it
looks like a question; for BBC records that line is an instruction. This is
structural, not a threshold to tune.

**Expect to fall short of 700 and to top up.** Measured acceptance was 95.2%
on the 42-attempt arm but 73.5% at scale, and 781 passages at 73.5% yields
about 574. The top-up rebuilds the pool at the lower threshold (918 passages)
and `--cot-resume` skips everything already spent:

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
python -u $SCRIPTS/merge_and_fix_sft.py --cot-only --sft-dir $ROOT/out/cot_prod \
  --model qwen3:32b --cot-target 700 --cot-min-complexity 0.55 \
  --cot-workers 8 --cot-source two-call --cot-resume \
  2>&1 | tee -a $ROOT/logs/cot_produce.log
```

Read the `reasons:` histogram before topping up. `bad_question` is the question
generator missing; `weak_reasoning` is the output gate biting and means the
extra records will be no better than the ones just rejected.

Then hand it to SFT and discard the measurement arms — their records came from
the unsplit pool:

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
cp $ROOT/out/cot_prod/cot_regenerated.jsonl $SFT/cot_regenerated.jsonl
rm -rf $ROOT/out/cot_a $ROOT/out/cot_b
```

**Worker count: 8 is the ceiling, and it is nearly flat.** 6 workers gave 12.3
s/record, 8 gave 11.6 — about 6%, not the 33% linear scaling would predict. The
card is effectively saturated at 6 with a 32B model. Do not raise
`OLLAMA_NUM_PARALLEL` past 8 expecting more; measure before assuming, and note
that client workers above the server slot count queue silently.

| | measured |
|---|---|
| reasoning call, median | 74.0 s |
| question call, median | 8.4 s |
| marginal, 6 workers | 12.3 s/record |
| marginal, 8 workers | 11.6 s/record |
| acceptance, 42-attempt arm | 95.2% |
| acceptance, at scale | 73.5% |
| eligible pool, TRAIN only, thr 0.65 | 781 passages |
| eligible pool, TRAIN only, thr 0.55 | 918 passages |

---

## Step 6 — Group E generation

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
# 6a. measure, 100 records. Target 100 is the smallest that produces the real
#     format mix; at 20 the clarify and decline formats never generate at all.
python -u $SCRIPTS/generate_group_e.py --run --resume \
  --data-dir $CORPUS --out $ROOT/out/group_e_measure.jsonl \
  --gen-script $SCRIPTS/generate_sft.py \
  --model qwen3:32b --target 100 --workers 6 --num-ctx 8192 --seed 20260815 \
  --exclude-from $SFT/group_e_conversational.jsonl \
                 $SFT/group_e_conversational_run2.jsonl \
  2>&1 | tee $ROOT/logs/group_e_measure.log
```

In another pane while it runs: `ollama ps` must show **100% GPU**. Any CPU
split makes the timing meaningless.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
# 6b. production, 5,000 records
python -u $SCRIPTS/generate_group_e.py --run --resume \
  --data-dir $CORPUS --out $SFT/group_e_conversational_run3.jsonl \
  --gen-script $SCRIPTS/generate_sft.py \
  --model qwen3:32b --target 5000 --workers 6 --num-ctx 8192 --seed 20260817 \
  --exclude-from $SFT/group_e_conversational.jsonl \
                 $SFT/group_e_conversational_run2.jsonl \
                 $ROOT/out/group_e_measure.jsonl \
  2>&1 | tee -a $ROOT/logs/group_e_produce.log
```

Killed at any point, re-run the identical command. `--resume` continues from
disk and skips spent passages.

---

## Step 7 — corpus rebalance — **SKIP THIS**

> ### ▶ SKIPPED — the step 0 reading came back good (2026-08-25).
> Stage 2 runs on the corpus as it stands. Kept here only in case a later
> Stage 2 result argues for rebalancing.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
cd $SCRIPTS
python build_stage2_corpus.py --diagnostic --root tigrinya
python build_stage2_corpus.py --run --root tigrinya \
  --out-dir tigrinya_stage2 --cap-share 0.30
```

Measured on your data: hplt 130.3 M chars (63.0%) → 32.8 M (30.0%); 635
records dropped for failing an 80% Ethiopic floor; 4.5% near-duplicates
removed. Stage 2 falls from 1,128 steps (13.4 h) to 597 (7.1 h).

Then edit `stage2_pro6000.sh` and replace the hplt line in the `NATIVE` array
with `"$ROOT/sft_data/tigrinya_stage2/hplt_stage2.jsonl"`.

**This is a disclosed prior about register, not a measured quality gain.** The
original file is untouched, so it is reversible.

---

## Step 8 — Stage 2 CPT

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
tmux kill-session -t ollama    # no systemd here; this is the stop
pkill -f 'ollama serve'        # it holds ~20 GB the trainer needs
tmux new -s cpt
# stage2_pro6000.sh was uploaded in step 1
chmod +x /workspace/atsbaha_tigrinya/stage2_pro6000.sh

# 8a. smoke, 20 steps — catches a broken checkpoint load in minutes
python -u /workspace/atsbaha_tigrinya/scripts/run_cpt.py --run --stage2-only \
  --full-finetune --model google/gemma-4-E4B-it \
  --resume-from /workspace/atsbaha_tigrinya/checkpoints/cpt_combined/stage1_final \
  --output /workspace/atsbaha_tigrinya/checkpoints/cpt_smoke \
  --max-steps 20 --eval-max-chunks 100 \
  --probe-file /workspace/atsbaha_tigrinya/sft_data/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl \
  --native-glob /workspace/atsbaha_tigrinya/sft_data/tigrinya/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl \
  2>&1 | tee /workspace/atsbaha_tigrinya/logs/stage2_smoke.log
```

`eval_loss` must land near Stage 1's **1.6072**. A value near **12.4766** is
`ln(262144)` — the transformer weights loaded as zeros. Stop if you see it.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
# 8b. the real thing. Never a bare run_cpt.py command: --native-glob is
#     required and the docstring's example path matches nothing, which is
#     exactly what killed the first Stage 2 launch.
EPOCHS=1 EVAL_CHUNKS=200 /workspace/atsbaha_tigrinya/stage2_pro6000.sh
```

Crashed mid-stage? Add `--resume-stage2 <.../stage2_ckpts/checkpoint-NNN>`.

| `--stage2-epochs` | steps | train | eval | total |
|---|---:|---:|---:|---:|
| ~300 steps (§89 design) | 300 | 3.6 h | 4.3 h | 7.9 h |
| **1 (recommended)** | 1,111 | 13.2 h | 4.3 h | **17.6 h** |
| 3 (script default) | 3,334 | 39.7 h | 4.3 h | 44.0 h |

`EVAL_CHUNKS=200` matters: Stage 2 runs 25 evaluations regardless of length,
and at the 500 chunks Stage 1 used that is 10.8 h of pure evaluation.

---

## Step 9 — SFT

> ### ▶ RUN ON: **THE PRO6000 SERVER**
> `ssh pro6000-training` — user `researcher`, host `divc-h-training`, conda env `(training)`.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
tmux new -s sft
cd /workspace/atsbaha_tigrinya/sft_data
python -u run_sft.py --diagnostic
```

Must print `[data] all 5 *_TRAIN files present`, `[dedup] group_b reconciles: 4,907 = base file count`, and
`[model] CPT checkpoint: .../stage2_final`. If it prints `NO CPT CHECKPOINT` it
now exits — previously it warned and trained from stock Gemma 4 to completion,
discarding every hour of pretraining.

Check the assistant-length histogram before committing: §87.5 recorded a median
of 116 tokens against a 100–200 word deployment target. The CoT and Group E
records from steps 5–6 are what corrects that; confirm the median moved.

```bash
# ═══ ON THE PRO6000 (ssh pro6000-training) ═══
python -u run_sft.py --run 2>&1 | tee /workspace/atsbaha_tigrinya/logs/sft_v1.log
```

~3,704 steps, **5–7 h**.

---

## Total

| step | where | GPU | duration |
|---|---|---|---|
| 0 native-speaker reading | you | no | 10 min |
| 1 upload | **Windows PowerShell** | no | ~15 min |
| 2 verify + clear traps | Pro6000 | no | ~10 min |
| 3 split Group D | Pro6000 | no | ~5 min |
| 4 supervise Ollama | Pro6000, `tmux ollama` | no | ~15 min |
| 5 CoT (arms + 1,000) | Pro6000, `tmux gen` | yes | ~½ day |
| 6 Group E (5,000) | Pro6000, `tmux gen` | yes | ~1–2 days |
| 7 corpus rebalance | **SKIPPED** | — | — |
| 8 Stage 2 (1 epoch) | Pro6000, `tmux cpt` | yes | 17.6 h (7.1 h if step 7 ran) |
| 9 SFT | Pro6000, `tmux sft` | yes | 5–7 h |

**≈ 3–4 days of GPU time.** Generation and training cannot overlap — Ollama's
~20 GB and the trainer compete for the card, and `stage2_pro6000.sh` refuses to
start while `ollama serve` is running.

---

## Known issues not yet fixed

- **MCQ option-permutation leak.** 6 of 1,273 test records are the same
  question with options reordered, so ≤0.47 pp of inflation — inside your
  ±3.3 pp CI. Fix by keying `split_mcq_eval.py` on stem + *sorted* option
  set. Details in `EVAL_SPLIT_AUDIT.md` §3.
- **Group C passage duplicates.** 8 of 1,293 test records share an assistant
  turn with train, via one passage carrying two `chunk_id`s (one pair differs
  only by a mojibake variant of the same text).
- **`chilot_laws_training_ready.jsonl` has a UTF-8 BOM** and `load_texts` opens
  with `utf-8`, silently losing its first record. One-line fix: `utf-8-sig`.
- **CPU tokens-per-second benchmark** — still blocks every latency and
  deployment claim, still needs no GPU, and the 4090 is idle.
