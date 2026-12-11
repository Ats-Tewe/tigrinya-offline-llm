# Reproducing this work

This repository holds the code and the measurement artefacts behind an MSc
thesis on an offline Tigrinya language model. It does **not** hold the corpus,
the model weights, or the checkpoints. What it does hold is every script that
produced them, every evaluation log the thesis quotes, and enough instruction
to run the pipeline again from your own data.

Read this before running anything. Several steps take hours and one takes
five.

---

## What you will need

| | |
|---|---|
| Training | One GPU with at least 96 GB. The runs here used an RTX PRO 6000 Blackwell (97,887 MiB). |
| Inference and evaluation | Any machine. CPU is enough; the deployment measurements were taken on CPU only. |
| Disk | About 400 GB for checkpoints if you keep them, 15 GB per checkpoint. |
| Python | 3.11 or 3.12. |

**Full fine-tuning of this model does not fit on 24 GB.** The model has 7.469B
trainable parameters; weights and gradients alone are 30.8 GB in bf16 before
optimiser state or activations. A 24 GB card can do LoRA or QLoRA, which is a
different method and will not reproduce these numbers.

```bash
pip install -r requirements.txt
```

`requirements-pinned.txt` carries the exact versions the reported runs used.
Use it if you want to reproduce rather than extend. One version matters more
than the rest: **transformers 5.14.1**. Earlier versions accept
`group_by_length`, which 5.14.1 removed, and the training scripts refuse to
start rather than silently dropping a training-relevant argument.

---

## The pipeline, in order

The numeric prefixes are the running order. Not every script is needed for
every path, and many of the early ones are specific to sources that no longer
resolve.

### 1. Corpus collection and cleaning — `scripts/01` to `scripts/54`

Downloaders, OCR, extraction, language identification, de-duplication and
cleaning for 21 native Tigrinya sources and five translated ones. These are
the least reusable scripts in the repository: they encode the quirks of
particular websites and particular PDFs, and several of those sources have
changed or disappeared since. Read `PREPROCESSING_DOCUMENTATION.md` for what
each one did and why.

Scripts that call the Gemini API read credentials from the environment:

```bash
export GEMINI_API_KEY=...          # or GEMINI_API_KEY_1, _2, ... to rotate
```

### 2. Instruction data — `scripts/55` to `scripts/59`

Builds the supervised fine-tuning set: 57,100 records across five groups.
`generate_sft.py` is the largest script here and the one worth reading
first.

### 3. Tokenizer selection — `scripts/tokenizer_benchmark.py`

Measures fertility across six candidate models. This is what produced
Table 4.1 and the 3.623 tokens-per-word figure the thesis uses throughout.

### 4. Continued pre-training — `scripts/run_cpt.py`

Two stages. Stage 1 mixes native and translated text 50/50 by characters;
Stage 2 anneals on native text only. Launched by `run_pro6000.sh` and
`stage2_pro6000.sh`; `stage2_preflight.sh` checks the environment first and
`resume_cpt.sh` restarts from the last checkpoint.

### 5. Held-out splits — `scripts/73` to `scripts/75`, `leakroutes.py`

Builds the evaluation splits and audits them for leakage. Run
`leakroutes.py` and `nearcheck.py` before trusting any evaluation number.
`EVAL_SPLIT_AUDIT.md` records what they found.

### 6. Supervised fine-tuning — `scripts/run_sft_ABLATION.py`

```bash
python scripts/run_sft_ABLATION.py --diagnostic      # check, change nothing
python scripts/run_sft_ABLATION.py --run
```

About five hours. Two flags matter:

- `--eval-steps 100` evaluates on a step interval rather than once per epoch.
  The reported run used per-epoch evaluation and produced two points, which
  cannot show overfitting. Use this.
- `--accept-dropped-args` is required on transformers 5.14.1, which does not
  accept `group_by_length`. Verify with `compare_training_args.py` that
  the run you are comparing against also lacked it before passing this.

### 7. Export and quantisation — `scripts/export_gguf.py`

Converts to GGUF and quantises to Q4_K_M: 5,041.55 MiB at 5.67 bits per
weight. `llama.cpp` at commit `0190529ec450659b541ff608449401e68c27d098`.

### 8. Evaluation

```bash
python scripts/eval_mcq_accuracy.py --run     # generative, 865 questions
python scripts/eval_mcq_likelihood.py --run  # likelihood, calibrated
python scripts/ablation.py --run              # four arms, paired tests
```

The two harnesses measure different things and the thesis reports both. The
likelihood scorer needed two corrections before it could be trusted, both
documented in its header: the scoring position, and a prior over the letter
tokens. Without the first it scored 14 percent, a figure that would have been
reportable and wrong.

### 9. Deployment measurement — `gguf/`

```bash
pip install llama-cpp-python psutil
python gguf/bench_ram.py --out result.json       # throughput, memory, paging
python gguf/run_model.py                      # interactive chat
python gguf/batch_session.py --questions gguf/questions.txt --out t.md
```

`DEPLOY_RUNBOOK.md` has the procedure for a machine that is not this one.
`DEPLOYMENT_MEASUREMENTS.md` has the results from three: 32 GB, 16 GB and
8 GB, including the one that paged.

### 10. Figures, tables and the document

```bash
python thesis_figures/scripts/71_thesis_figures_v2.py --all
python thesis_figures/scripts/72_thesis_tables.py --all
python thesis_figures/scripts/84_remaining_figures.py --all
python thesis_figures/scripts/75_assemble_thesis.py --mode clean
python scripts/build_docx.py --build
```

Every figure and table is computed at build time from the JSON in
`thesis_data_from_server/`. No number is typed into a figure script. A script
that cannot compute a value skips the figure and says why, rather than
drawing a placeholder.

---

## Two rules the code follows

**No Ethiopic is written into any source file.** Every Tigrinya string in a
figure, a table or a chapter is extracted from the corpus or from an
evaluation log at run time. A script that needs one and cannot find it
refuses to draw rather than falling back on a typed literal.

**A script that cannot compute a value does not draw one.** This is why
several figures the thesis originally planned are absent rather than
approximate, and why their absence is stated in the text.

---

## Failures kept on purpose

These cost time. The next person should not pay it again.

- **Adafactor.** Hugging Face defaults `scale_parameter=True,
  relative_step=True`, which silently ignores the learning rate you set. The
  runs here pass `scale_parameter=False,relative_step=False,warmup_init=False`.
- **The encoder strip that stripped nothing.** `export_gguf.py` matched
  `vision_tower.` while the tensors were named `model.vision_tower.`, so it
  reported zero removed and looked successful. It was also unnecessary:
  `convert_hf_to_gguf.py` extracts the text tower on its own.
- **Scoring the wrong token.** The first likelihood harness read logits at the
  first position after the prompt. Every generation opens with a fixed
  Tigrinya preamble, so that position carried the preamble, and the model
  appeared to answer one letter on 828 of 865 questions.
- **A letter prior mistaken for knowledge.** Even at the right position, raw
  scores were dominated by a prior over the letter tokens. Contextual
  calibration is not optional here.
- **A chat script with no chat template.** `gguf/run_model.py` sent raw
  text instead of the Gemma turn format, which put the model into
  continuation mode and made it look far worse than it is. It is kept in the
  repository for that reason. Use `run_model.py`.

---

## What is not here, and why

**Model weights, GGUF builds and checkpoints.** Too large for a repository,
and the adapted model is a derivative of Gemma whose redistribution is
governed by the Gemma Terms of Use.

**The corpus.** Released per source under each source's own licence. Sources
that do not permit redistribution are represented by their collection scripts
and identifiers rather than by their text.

**Credentials.** `scripts/gemini_keys.txt` is excluded by the release
packager and named in `.gitignore`. Every script that used it now reads the
environment first.

---

## A condition on use

This model should not be presented as a source of factual information about
the world. Its hallucination rate has not been measured and its decline
behaviour has not been characterised. It is a Tigrinya language model that
follows instructions and formats output reliably, and it is at its best when
the answer is in the text you give it rather than in its weights. Describing
it as more than that, to users who cannot verify what it says, would misuse
the work.
