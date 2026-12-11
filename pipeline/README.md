# pipeline/

The corpus construction pipeline, grouped by what each script does rather
than by the order it happened to be written in.

Roughly, text flows top to bottom through these stages:

| Folder | What happens here |
|---|---|
| `extract/` | Getting raw text out of sources: PDFs, DOCX, scanned print, legacy encodings, Telegram archives |
| `ocr/` | Optical character recognition repair for Ge'ez script, including the Private Use Area artefacts that survive naive normalisation |
| `clean/` | The bulk of the work: boilerplate removal, OCR stutter, mojibake, punctuation repair, sentence reconstruction, per-source cleaners |
| `language_id/` | Separating Tigrinya from Amharic. They share the Ge'ez script, so a script-level filter cannot tell them apart; this is where the trained detector lives |
| `dedup/` | Exact and near-duplicate removal, MinHash and LSH over character n-grams |
| `translate/` | Machine translation into Tigrinya with NLLB, and the filters applied to its output |
| `filter/` | Source-level selection and the quality gates that decide what survives |
| `llm_assist/` | The LLM-assisted cleanup pass, including its audit and spot-check tools |
| `assemble/` | Building the final corpora and training sets from the cleaned parts |
| `audit/` | Measuring what came out: corpus quality, language ratios, leakage routes, token counts |
| `benchmarks/` | MMLU-Pro preparation and the tokenizer comparison |
| `scratch/` | Exploratory one-off probes, kept for the record. Nothing downstream depends on them |

Most scripts take their paths from `argparse`. The ones that run on a GPU
server read roots from environment variables; see `../.env.example`.
