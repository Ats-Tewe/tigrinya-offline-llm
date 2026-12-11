# CPT combined run — instructions
### Paste into Claude Code. Supersedes the v1/v2 split.

---

## STATUS

TigrayGenocide_synthetic has been **cleaned and is ready**. Script
`clean_tigray_genocide.py` is written, run, and verified locally.

```
read     10,871 records   1.43 M chars
kept      9,492 records   1.22 M chars   (87.3% / 85.2%)   ~0.90 M tokens
output   .../TigrayGenocide_synthetic/tigray_genocide_CLEANED.jsonl
rejects  .../TigrayGenocide_synthetic/tigray_genocide_CLEANED_rejected.jsonl
original tigray_genocide_training_ready.jsonl UNTOUCHED
```

Rejection breakdown:

| reason | n | % |
|---|---|---|
| low_ethiopic_letters | 533 | 4.90% |
| low_roundtrip (<0.75) | 375 | 3.45% |
| dot_leader_toc | 141 | 1.30% |
| too_short (<40 chars) | 128 | 1.18% |
| english_source_ocr_garbage (>10%) | 109 | 1.00% |
| insufficient_prose (<30 Ethiopic letters) | 53 | 0.49% |
| latin_ocr_sludge | 32 | 0.29% |
| replacement_artefact | 7 | 0.06% |
| amharic_drift | 1 | 0.01% |

### Correcting an earlier assessment

This source was previously recommended for exclusion on the grounds of
"double degradation — OCR garbage into NLLB." **That was wrong**, and it was
generalised from record #1, which happens to be a title page. Measured across
all 10,871 records:

```
roundtrip_score        min 0.554  p10 0.815  median 0.923  p90 0.972
English OCR-garbage    median 0.000  p90 0.037  p99 0.120
records >10% garbage   165  (1.5%)
```

The corpus is predominantly clean. The same error — concluding from a single
record — was made earlier about hplt and corrected the same way.

### Two filter decisions worth knowing

**Latin runs: acronyms are content.** A first pass rejected any run of 4+ Latin
letters and discarded 2,216 records (20%). The top runs are `endf` (493) and
`citg` (416) — the Ethiopian National Defense Force and the Commission of
Inquiry on Tigray Genocide, the two central named entities in the source.
Rejecting them would gut the corpus of its subject matter. The filter now
discriminates on character variety instead: a run is sludge if it is >12 chars
with <35% unique characters, or has ≤2 distinct letters. `CITG` and `ENDF`
pass; `ceccccccsecccccsssssssess...` does not.

**Ethiopic ratio is computed over letters only.** The project's standard
`ethiopic_ratio()` divides by all characters, penalising prose that quotes
figures. A sentence like "... ENDF (2.27 million USD), EDF (1.75 ...)" scores
0.600 all-character and is rejected despite being ordinary prose. Letter-only
scoring gives it 0.78 and keeps it, while statistical tables still fail.
This lifted yield from 82.9% to 87.3%.

### Residual limitation — record for the thesis

Some OCR garbage was **transliterated into Ethiopic script** by NLLB and
therefore passes every script-based filter. The clearest example survives in
the output:

```
ፖላንድ ዌስትድ ኢፓልስ +728 …   ← "POLAY WEsdt EPALLS +728" rendered in Ge'ez
```

Detecting this needs a Tigrinya vocabulary check, and the trusted-vocabulary
approach was measured in script 57 to be far too aggressive on an
agglutinative language (573 records retained from 3,000). It is confined
mainly to title and header records. Report it as a known residual rather than
claiming the source is fully clean.

---

## TASK 1 — Full-path smoke run BEFORE the real launch

Three crashes have all been memory faults, and **no run has ever completed
Stage 1.** Untested: Stage 1 completion, the `stage1_final` save, the
Stage 1 → Stage 2 transition, Stage 2, the `stage2_final` save. That is most
of the code path, and it is where run 1 was wrongly presumed to have failed.

Run the whole pipeline on a tiny subset first:

```bash
python -u run_cpt.py --run --full-finetune \
  --output /workspace/atsbaha_tigrinya/checkpoints/smoke \
  --native-glob /workspace/sft_data/tigrinya/BBC_s2/BBC_s2_training_ready.jsonl \
  --translated-glob /workspace/sft_data/tigrinya/wikipedia_translated/wikipedia_translated_pretrain.jsonl \
  --batch-size 2 --grad-accum 16 --stage2-epochs 1 --max-steps 20
```

Confirm `smoke/stage1_final` **and** `smoke/stage2_final` both exist before
launching the real run. ~30 minutes to de-risk 60% of the pipeline.

Also verify `--resume-stage1` actually resumes, on this same smoke run. A
65-hour job without working resume is how the last two failures became total
losses.

---

## TASK 2 — Corpus additions for the combined run

**Add to the TRANSLATED pile** (Stage 1 only — none of these are native):

| source | file | prep |
|---|---|---|
| TigrayGenocide_synthetic | `tigray_genocide_CLEANED.jsonl` | **done** |
| BBC_Amharic_synthetic | as-is | none |
| YouTube_EthioForum_synthetic | as-is | none |
| Bible_Scripture_synthetic | as-is | none — **note: contents are a Quran translation, not Bible** |
| Educational_Books_synthetic | as-is | salvage filter, see below |
| gutenberg_tigrinya | needs chunking | see below |

**Permanently excluded:** `MMLU_Pro_synthetic` — it is a benchmark (Part XIII
used MMLU-Pro for calibration, so training on it risks evaluation
contamination), it is MCQ format rather than prose, and it is already in the
SFT set as group_b.

### Educational_Books_synthetic — guard the salvage filter

`salvage_ratio` is **per record**, is a **string** (`"4/5"`), and is **absent
from 96.7% of records**:

```
direct    10,418  (77%)  no salvage_ratio field
standard   2,613  (19%)  no salvage_ratio field
salvaged     450  ( 3%)  has salvage_ratio
```

A naive `salvage_ratio >= 0.8` filter deletes everything lacking the field —
including the 10,418 `direct` records, which are the cleanest. Apply it only
to salvaged records:

```python
def keep(rec):
    if rec.get("record_type") != "salvaged":
        return True
    a, b = rec["salvage_ratio"].split("/")
    return int(a) / int(b) >= 0.8
```

Observed values: `2/3, 3/4, 4/5, 1/2, 4/4, 2/4, 5/5, 6/6`. At ≥0.8 this drops
roughly 200 of the 450.

### gutenberg_tigrinya — script 54 mostly does not apply

Keys are `[text, source, subject, id]` — **there is no English original**.
Script 54's core gate is LaBSE margin scoring between source and translation,
and there is no source side to score against. Only the monolingual filters
apply: Ethiopic ratio, Amharic drift, repetition, MinHash. No model inference,
so this is minutes, not hours. Time it on 10 records first.

What actually matters for this source is the **orthographic-variant detector** —
non-identical words within a sentence sharing a long prefix, or with normalised
edit distance ≤ 0.25. That is the artefact demonstrably present (four spellings
of one root in a single clause in record #1) and the one script 54 was never
built to catch. Report the per-source rate.

**Chunk the 490 books before sampling.** At ~134K chars each they are roughly
46.9 M tokens — some 78% of the native corpus by volume in only 490 records.
Any mixture matched by record count rather than tokens or characters will be
badly miscalibrated by this source alone.

---

## TASK 3 — Launch configuration

Carry forward from the fixes already made:

```
--batch-size 2 --grad-accum 16        # effective batch 32; logits 12.9 GB not 25.8
per_device_eval_batch_size = 1        # this caused crash 2 (default is 8 → 32 GiB)
load_best_model_at_end = False        # STAGE 1 ONLY — see below
save_steps  = 100                     # decoupled from eval so a failed eval
eval_steps  = 220                     #   does not also cost you the checkpoint
```

Stage 1 is one epoch, so best-model selection is not meaningful there — you
want the end of the LR schedule. Disabling it is also what frees you to save
more often than you evaluate; Trainer otherwise requires the two coupled.
**Keep `load_best_model_at_end` and early stopping for Stage 2**, where
overfitting is the real concern.

Set the allocator config in the **shell**, not in Python — it must precede CUDA
initialisation, and the run-2 error ("32.03 GiB reserved but fragmented")
suggests it was not in effect:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Assert it at startup: `log.info(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))`.

Two cheap safeguards: `torch.cuda.empty_cache()` immediately before evaluation,
and log `torch.cuda.max_memory_allocated()` at each eval so you have the
headroom trend rather than discovering the ceiling by hitting it.

**Mixture stays 50/50 native:translated.** Char-balanced sampling means the new
sources increase the *diversity* of the translated half without changing its
*share*. Note honestly in the methodology that 50/50 was chosen when native was
believed to be 59.8 M tokens; it is actually 144.6 M, so the ratio is more
conservative than it needed to be. Stage 2's native-only anneal is the
corrective, and split perplexity will show whether translationese materialised.

---

## TASK 4 — Before launching, confirm three numbers

1. **Diagnostic reports ~50/50** after the stride-sampling fix. The first-500
   sampling bug understated native by 2.4× and propagated into the project log
   and into a wrong ratio inference.
2. **Validation split is document-level, before chunking.** If it splits at
   chunk level, validation chunks share source documents with training chunks,
   perplexity is optimistically biased, and Stage 2 early stopping will not
   protect against the overfitting it exists to catch.
3. **Re-estimate runtime after 20 steps.** The 65-hour figure was for batch 4.

---

## What the combined run does not replace

The **SFT-only ablation** is still required. Section 88.1: without it there is
no evidence that continued pretraining contributed anything, and base→final
perplexity alone cannot separate the CPT effect from the SFT effect.

Still outstanding and not addressable by any training run: the CPU
tokens-per-second benchmark on 16 GB hardware, the native-speaker audit of 200
generated records, and the blind generator comparison. Those remain the binding
constraints on what the thesis can claim.
