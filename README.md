# An offline Tigrinya language model

Code, evaluation splits and measurements for *An offline Tigrinya language
model: corpus construction, staged adaptation, and deployment-aware
evaluation*.

Tigrinya is spoken by about ten million people and has very little language
technology. Most modern systems need a network connection and capable
hardware, and across much of the region where Tigrinya is spoken neither can
be assumed. This repository holds the pipeline, harnesses and measurements
behind a Tigrinya model that runs offline on an ordinary laptop with no
graphics card.

**Status: in progress.** The paper is under review.

## What is here

| Folder | Contents |
|---|---|
| `pipeline/` | Corpus construction, in twelve stages. See `pipeline/README.md` for what each does: `extract`, `ocr`, `clean`, `language_id`, `dedup`, `translate`, `filter`, `llm_assist`, `assemble`, `audit`, `benchmarks`, `scratch` |
| `training/` | Both continued-pre-training stages, their configs, and the run-time argument check |
| `sft/` | Instruction-set construction and the supervised fine-tuning harness |
| `evaluation/` | Both evaluation harnesses, the ablation harness, the split builders and the tokenizer-fertility benchmark |
| `evaluation/splits/` | The held-out evaluation sets and their split manifests |
| `evaluation/results/` | Benchmark result files: generative and calibrated-likelihood scoring, all ablation arms |
| `trainer_state/` | Loss curves for both pre-training stages and for instruction tuning |
| `quantization/` | The four-bit GGUF export step |
| `deployment/` | The CPU benchmark, the memory probe, the interactive runner and the deployment measurements on three machines |
| `transcripts/` | Captured open-ended exchanges and the coding sheet |
| `figures/` | The figure-generating script |
| `models/` | Where the trained Amharic drift detector belongs |
| `docs/` | Reproduction guide, run protocols, preprocessing documentation, split audit, script-name map |

Where a script had several versions, only the one that produced the published
results is here. The raw training console logs are not: the result files they
summarise are in `evaluation/results/`.

## Where the data and weights live

Not in this repository, by design.

- **Corpus** — <https://huggingface.co/datasets/Ha-Te-21/tigrinya-corpus>, released per source because the constituent sources carry different licences and several do not permit redistribution as a single archive.
- **Model weights** — <https://huggingface.co/Ha-Te-21/tigrinya-Gemma_4_E4B>
- **Four-bit build used for the deployment measurements** — <https://huggingface.co/Ha-Te-21/sft_v1_q4km>

The training halves of the instruction splits are also excluded; only the
held-out evaluation halves are here. The model is a derivative of Gemma and
its redistribution is governed by the Gemma Terms of Use.

## Reproducing the figures

Every value plotted in the paper is read from a measurement file at build
time rather than transcribed. `figures/make_thesis_figures.py` reads the
files in `evaluation/results/` and `trainer_state/` and regenerates the
figures. No figure contains a hand-copied constant.

## Credentials

No API key, token or credential belongs in this repository. Scripts that need
one read it from the environment:

```bash
export GEMINI_API_KEY="..."
```

`.gitignore` blocks key files, tokens, session files and service-account JSON.
If you fork this and add a script, keep secrets out of the source.

## Collection scripts

The scripts that downloaded or scraped each source are not published here.
For every source, the Hugging Face dataset repository provides the collection
script, the source identifier and the cleaning code that produced the text
used, so a reader with access to the same sources can rebuild an equivalent
corpus. `docs/_excluded_collectors.txt` lists what was held back.

## Licence

MIT, for the code and the evaluation splits in this repository. See `LICENSE`.
The corpus sources carry their own licences; see the dataset repository.

## Citation

See `CITATION.cff`.
