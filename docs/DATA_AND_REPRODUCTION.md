# What the code needs, and where it comes from

An honest account of what a stranger can and cannot run today, written from an
audit of all 213 scripts in this repository.

## The three classes of input

**1. Already in this repository.** Evaluation splits and their manifests,
every benchmark result file, the trainer states behind the loss curves, the
captured transcripts, the deployment measurements. Nothing needs downloading
for the figure script or for any analysis of the results.

**2. On Hugging Face, deliberately not here.** The corpus and the model
weights. They are too large for a code repository and several corpus sources
do not permit redistribution as a single archive.

| What the scripts call it | Where to get it |
|---|---|
| `/workspace/corpus/native/*.jsonl` | <https://huggingface.co/datasets/Ha-Te-21/tigrinya-corpus> |
| `/workspace/corpus/translated/*.jsonl` | same dataset, translated split |
| `/workspace/atsbaha_tigrinya/checkpoints/cpt_combined` | <https://huggingface.co/Ha-Te-21/tigrinya-Gemma_4_E4B> |
| `/workspace/atsbaha_tigrinya/checkpoints/sft_v1/final` | same |
| `/workspace/atsbaha_tigrinya/gguf` | <https://huggingface.co/Ha-Te-21/sft_v1_q4km> |
| `/workspace/llama.cpp` | <https://github.com/ggml-org/llama.cpp>, commit `0190529e` |

**3. Not published anywhere yet.** One artefact, and it is small:

| File | What it is | Why it matters |
|---|---|---|
| `/workspace/atsbaha_tigrinya/models/amharic_detector.pkl` | The trained same-script Amharic drift detector | Section 3.2 credits it with rejecting 1,771 records that no script-level filter would have caught. Without it, `pipeline/train_amharic_detector.py` has to be retrained. |
| `/workspace/corpus/amharic/BBC_Amharic_synthetic.jsonl` | Its training data | Needed to retrain the detector |

Everything else the scripts reference is either in this repository or on
Hugging Face.

## The real obstacle is paths, not data

Of the 213 scripts here:

- **113** already take their paths from `argparse`, an environment variable or
  a config file. These run anywhere.
- **50** contain an absolute Windows path, 75 occurrences in total, mostly in
  the one-off cleaning scripts written against a specific drive letter.
- **17** contain an absolute server path under `/workspace/...`, 38
  occurrences, and these are the ones that matter: the pre-training runner,
  both evaluation harnesses, the ablation harness, the fine-tuning harness and
  the GGUF export.

The 17 server-path files have since been changed: every path they use now
comes from an environment variable, defaulting to the original machine's
layout, so the author's own runs behave exactly as before and anyone else can
point them somewhere different. All 205 Python files compile. See
`.env.example`.

The 50 Windows-path files were left alone on purpose. They are single-use
cleaning scripts written against one drive letter for sources that have
already been processed, and they are kept for the record rather than for
re-running. Editing them blind would be churn with no way to test it.

**What is still untested:** nothing in this repository has been executed
end to end since the paths changed, because that needs the corpus, the
weights and a GPU. The changes are mechanical and the diff is small, but
treat the first run as a shakedown rather than a guarantee.

## If you want to run something now

The analysis scripts work with what is here:

```bash
pip install -r requirements-pinned.txt
python figures/make_thesis_figures.py      # regenerates every paper figure
```

Every value plotted is read from `evaluation/results/` and `trainer_state/` at
build time. No figure contains a transcribed constant, so this is a real check
on the numbers in the paper.

## Pulling the missing artefact from the training server

The detector and its training data are still only on the machine the project
ran on. On that machine:

```bash
cd /workspace/atsbaha_tigrinya
ls -la models/amharic_detector.pkl
ls -la /workspace/corpus/amharic/BBC_Amharic_synthetic.jsonl

mkdir -p /tmp/missing
cp models/amharic_detector.pkl /tmp/missing/
cp /workspace/corpus/amharic/BBC_Amharic_synthetic.jsonl /tmp/missing/
du -sh /tmp/missing
tar czf /tmp/missing.tgz -C /tmp missing
```

Then from your own machine:

```powershell
scp <your-user>@<your-server>:/tmp/missing.tgz "F:\Amharic - Tigrigna Project\"
```

If the detector is under a few megabytes it can live in this repository under
`models/`. If the BBC file is large, it belongs in the Hugging Face dataset
instead.

## Checking nothing else is missing

This repository was assembled by copying from a local mirror of the server
(`thesis_data_from_server/`). To confirm that mirror is complete, run on the
server:

```bash
find /workspace/atsbaha_tigrinya -maxdepth 2 -type d | sort
du -sh /workspace/atsbaha_tigrinya/* /workspace/corpus/* 2>/dev/null
```

and compare against the table above. Anything that is neither a checkpoint,
the corpus, nor already here is worth a second look.
