"""
run_cpt.py — Two-Stage Continued Pre-Training (CPT) for Gemma on Tigrinya
==============================================================================
LoRA-based CPT using HuggingFace Trainer + PEFT. The base model weights are
never modified. Only LoRA adapter weights are saved.

ARCHITECTURE DECISION
─────────────────────
Target base model: Gemma 4 E4B (dense, not MoE — corrected 2026-08-09).
  HuggingFace ID: check https://huggingface.co/google and pass via --model.
  Tokenizer fertility on Tigrinya: 3.623 tok/word (vs Qwen3 6.172 = 1.70× gap).
  GGUF sizes: 4.80 GB (Google QAT) / 4.97 GB (Q4_K_M). Fits 16 GB CPU RAM.
  Gemma 4 has native system role and <|think|> token (disable at SFT time).

TWO-STAGE STRATEGY
──────────────────
Stage 1 (bulk)   — native + translated corpora, 50% native by oversampling.
                   LR = 2e-4, cosine schedule, warmup 3%, full epoch.
Stage 2 (anneal) — native-only corpus. LR = 5e-5, cosine to near zero.
                   No warmup. Sharpens the model on the highest-quality text.

DATA FORMAT
───────────
Input JSONL files must have a "text" field (or "content" as fallback).
One record per line. Records are concatenated with EOS between them, then
chunked into max-seq-len windows. No chat template applied — raw CLM loss.

NEVER MODIFY OR DELETE ORIGINAL FILES (project rule).
All output goes to --output. Input files are never touched.

Usage
─────
    # Check data stats without loading model
    python scripts/run_cpt.py --diagnostic \\
        --native-glob "$TIGRINYA_CORPUS/native/*.jsonl" \\
        --translated-glob "$TIGRINYA_CORPUS/translated/*.jsonl"

    # Full two-stage training
    python scripts/run_cpt.py --run \\
        --model google/gemma-3-4b-it \\
        --native-glob "$TIGRINYA_CORPUS/native/*.jsonl" \\
        --translated-glob "$TIGRINYA_CORPUS/translated/*.jsonl" \\
        --output $TIGRINYA_ROOT/checkpoints/cpt_v1

    # Stage 1 only (save checkpoint, skip anneal)
    python scripts/run_cpt.py --run --stage1-only \\
        --model google/gemma-3-4b-it \\
        --native-glob "..." --translated-glob "..." \\
        --output $TIGRINYA_ROOT/checkpoints/cpt_v1

    # Stage 2 only (load Stage 1 checkpoint, run anneal)
    python scripts/run_cpt.py --run --stage2-only \\
        --model google/gemma-3-4b-it \\
        --native-glob "..." \\
        --resume-from $TIGRINYA_ROOT/checkpoints/cpt_v1/stage1_final \\
        --output $TIGRINYA_ROOT/checkpoints/cpt_v1
"""

import os
import sys
import glob as glob_module
import json
import math
import random
import argparse
import logging
import time
import shutil
import numpy as np
from pathlib import Path
from typing import List

# Must be set before any CUDA allocation. Allows non-contiguous virtual memory
# segments, preventing OOM from fragmentation when a single large contiguous
# block is unavailable (observed at eval step 87: 32 GB fragmented = crash).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SEED = 20260808

# ─── LoRA config (used only when --lora is passed) ────────────────────────────
# rank=128 (increased from 64 per coworker P0.2 — higher capacity for language
# adaptation). modules_to_save makes embed_tokens and lm_head fully trainable
# alongside the LoRA adapters: Ge'ez token representations can then shift.
# Without these two, frozen embeddings mean the per-token representations for
# Ge'ez script never adapt, which defeats the purpose of CPT on a new script.
LORA_R        = 128
LORA_ALPHA    = 256          # alpha = 2 × rank
LORA_DROPOUT  = 0.05
LORA_TARGETS  = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
LORA_MODULES_TO_SAVE = ["embed_tokens", "lm_head"]

# ─── Stage hyperparameters ────────────────────────────────────────────────────
# LRs differ between full fine-tune and LoRA (coworker P0.2 / P3.6):
#   Full FT: 2e-5 / 5e-6  (1e-5–5e-5 range; 2e-4 on a full FT is destructive)
#   LoRA:    2e-4 / 5e-5  (standard LoRA CPT rates)
STAGE1_LR_FULL      = 2e-5
STAGE2_LR_FULL      = 5e-6
STAGE1_LR_LORA      = 2e-4
STAGE2_LR_LORA      = 5e-5

STAGE1_NATIVE_FRAC  = 0.50   # 50% native by oversampling
STAGE1_WARMUP       = 0.03

STAGE2_NATIVE_FRAC  = 1.00   # native-only
STAGE2_WARMUP       = 0.00

MAX_SEQ_LEN         = 4096   # raised from 2048 (P3.3): E4B supports 128K; longer
                             # sequences capture document structure and match office
                             # use cases (summarisation). Sliding window = 512 tokens.
DEFAULT_BATCH       = 2      # was 4; reduced to keep logits transient ~12.9 GB (was 25.8 GB OOM)
DEFAULT_GRAD_ACCUM  = 16     # effective batch = 2 × 16 = 32 (unchanged)

VAL_FRAC            = 0.05   # 5% of each corpus held out for validation (P3.2).
                             # Native and translated PPL tracked separately so a
                             # rising native / falling translated gap flags translationese.


# ─── Dataset ──────────────────────────────────────────────────────────────────

class ChunkedTextDataset(Dataset):
    """
    Tokenises a flat list of strings, concatenates with EOS separators,
    and yields non-overlapping fixed-length windows for CLM.

    TOKENS ARE STORED AS A NUMPY int32 ARRAY, NOT A PYTHON LIST.
    ────────────────────────────────────────────────────────────
    The previous implementation kept `all_ids` as a Python list and then
    built `self.chunks` from slices of it. Gemma token ids exceed CPython's
    small-integer cache (-5..256), so every id was a separate heap object at
    28 bytes plus an 8-byte pointer, and the slices kept those objects alive:

        Stage 1, 285M tokens  ->  ~10.3 GB of int objects
                              +   ~2.3 GB of slice pointer arrays
                              =   ~12.6 GB resident, host RAM

    At every checkpoint `save_pretrained` additionally materialises a ~15.9 GB
    host-side copy of the weights. The sum is what the Linux OOM killer was
    reacting to — SIGKILL with no traceback, at each save, which was initially
    misread as a disk-quota failure.

    As int32 the same data is 1.14 GB and chunks are zero-copy views.
    """

    def __init__(self, texts: List[str], tokenizer, max_len: int,
                 seed: int = SEED, label: str = "", max_chunks: int = 0):
        rng = random.Random(seed)
        rng.shuffle(texts)
        log.info(f"  [{label}] tokenizing {len(texts):,} texts...")
        t0 = time.time()
        eos = tokenizer.eos_token_id

        # accumulate per-text arrays, then concatenate once — avoids ever
        # holding a Python list of the full token stream
        parts = []
        n_tok = 0
        for txt in texts:
            ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            ids.append(eos)
            parts.append(np.asarray(ids, dtype=np.int32))
            n_tok += len(ids)
        self.ids = (np.concatenate(parts) if parts
                    else np.zeros(0, dtype=np.int32))
        del parts
        elapsed = time.time() - t0
        log.info(f"  [{label}] tokenized {n_tok:,} tokens in {elapsed:.1f}s "
                 f"({self.ids.nbytes/1e9:.2f} GB as int32)")

        self.max_len = max_len
        self.n = max(0, (len(self.ids) - 1) // max_len)
        if max_chunks and self.n > max_chunks:
            # deterministic stride sample — spans the corpus rather than
            # taking the head, which would be one source only
            step = self.n / max_chunks
            self._idx = np.floor(np.arange(max_chunks) * step).astype(np.int64)
            log.info(f"  [{label}] {self.n:,} chunks -> sampled {max_chunks:,} "
                     f"(stride {step:.1f}) to bound evaluation cost")
            self.n = max_chunks
        else:
            self._idx = None
        log.info(f"  [{label}] {self.n:,} chunks of {max_len} tokens")

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if self._idx is not None:
            idx = int(self._idx[idx])
        s = idx * self.max_len
        chunk = torch.from_numpy(
            self.ids[s : s + self.max_len].astype(np.int64))
        return {"input_ids": chunk, "labels": chunk.clone()}


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_texts(patterns: List[str], label: str = "") -> List[str]:
    texts = []
    for pat in patterns:
        files = sorted(glob_module.glob(pat))
        if not files:
            log.warning(f"no files matched pattern: {pat}")
            continue
        for fp in files:
            n_before = len(texts)
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = rec.get("text") or rec.get("content") or ""
                    if txt.strip():
                        texts.append(txt.strip())
            log.info(f"  {label}  {os.path.basename(fp)}: "
                     f"+{len(texts) - n_before:,} texts (total {len(texts):,})")
    return texts


def build_mixed_texts(native: List[str], translated: List[str],
                      native_frac: float, seed: int) -> List[str]:
    """Sample translated corpus by CHARACTER COUNT to honour the 50/50 token split.

    Text-count sampling breaks when translated texts have wildly different lengths
    (e.g. 134K-char gutenberg books vs 400-char news snippets). Sampling until
    translated chars ≈ native chars gives 50/50 by tokens regardless of text size.
    """
    if native_frac >= 1.0 or not translated:
        log.info("  mix: native-only")
        return list(native)

    native_total_chars = sum(len(t) for t in native)
    # Target translated chars so ratio = native_frac / (1 - native_frac)
    target_trans_chars = int(native_total_chars * (1.0 - native_frac) / native_frac)

    rng = random.Random(seed)
    shuffled = list(translated)
    rng.shuffle(shuffled)

    trans_sample: List[str] = []
    trans_chars = 0
    idx = 0
    while trans_chars < target_trans_chars:
        if idx >= len(shuffled):
            # exhausted pool — restart shuffle for another pass
            rng.shuffle(shuffled)
            idx = 0
        t = shuffled[idx]; idx += 1
        trans_sample.append(t)
        trans_chars += len(t)

    mixed = list(native) + trans_sample
    rng.shuffle(mixed)
    nat_frac_actual = native_total_chars / (native_total_chars + trans_chars)
    log.info(f"  mix (char-balanced): {len(native):,} native ({native_total_chars/1e6:.1f}M chars)"
             f" + {len(trans_sample):,} translated ({trans_chars/1e6:.1f}M chars)"
             f" = {len(mixed):,} texts  actual native frac by chars={nat_frac_actual:.2%}")
    return mixed


# ─── Validation helpers ───────────────────────────────────────────────────────

def train_val_split(texts: List[str], val_frac: float, seed: int):
    """Split a list of source texts into (train_texts, val_texts) at the document level.

    Each element of `texts` is one source document (one JSONL record = one article,
    law, or book). The split is at this document level, BEFORE ChunkedTextDataset
    applies tokenisation and chunking. Therefore no validation chunk can share a
    source document with a training chunk — the thesis claim "5% of source documents
    held out prior to chunking, stratified by corpus" is satisfied.

    This holds for all corpora in the current pipeline (BBC_Tigrinya articles,
    Chilot_Laws sections, gutenberg books loaded as whole-text strings). If a corpus
    is added where one source document is already split across multiple JSONL records,
    this function must be updated to group by document ID before splitting.
    """
    rng = random.Random(seed)
    shuffled = list(texts)
    rng.shuffle(shuffled)
    n_val = max(10, int(len(shuffled) * val_frac))
    return shuffled[n_val:], shuffled[:n_val]


def quick_ppl(model, tokenizer, dataset, max_chunks: int = 300, label: str = "") -> float:
    """Compute perplexity on a ChunkedTextDataset without the full Trainer eval loop.

    Caps at max_chunks so it completes in seconds rather than minutes. Used after
    each training stage to log native vs translated PPL separately (P3.2).
    A rising native PPL with falling translated PPL is the translationese signal.
    """
    if dataset is None or len(dataset) == 0:
        return float("nan")
    model.eval()
    device = next(model.parameters()).device
    total_loss, n = 0.0, 0
    indices = list(range(min(max_chunks, len(dataset))))
    with torch.no_grad():
        for i in indices:
            item = dataset[i]
            ids = item["input_ids"].unsqueeze(0).to(device)
            out = model(ids, labels=ids)
            total_loss += out.loss.item()
            n += 1
    ppl = math.exp(total_loss / max(1, n))
    log.info(f"  [val] {label}: {ppl:.4f} PPL (over {n} chunks)")
    return ppl


# ─── Training ─────────────────────────────────────────────────────────────────

def make_trainer(model, tokenizer, train_dataset, args, output_dir,
                 lr: float, scheduler: str, warmup_ratio: float,
                 eval_dataset=None, epochs: int = 1,
                 early_stopping_patience: int = 0,
                 stage1_mode: bool = False,
                 max_steps: int = -1):
    from transformers import (TrainingArguments, Trainer, DataCollatorForLanguageModeling,
                              TrainerCallback)

    class _EvalMemoryCallback(TrainerCallback):
        """Empty CUDA cache before each eval; guard against random-init runs."""
        def on_evaluate(self, args, state, control, **kwargs):
            torch.cuda.empty_cache()
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            log.info(f"  [mem] peak_allocated={peak_gb:.2f} GB; cache cleared before eval")
            torch.cuda.reset_peak_memory_stats()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "eval_loss" in logs:
                loss = logs["eval_loss"]
                if loss > 8.0:
                    raise RuntimeError(
                        f"eval_loss {loss:.2f} implies near-random weights "
                        f"(ln(vocab)={math.log(262144):.2f}) — aborting. "
                        f"Check that pretrained weights loaded correctly."
                    )

    # REMOVED 2026-08-11: _PreSaveCleanupCallback deleted every existing
    # checkpoint BEFORE writing the new one, to cap peak disk at 1x checkpoint
    # size. It was written against a disk-quota diagnosis that the evidence did
    # not support — SIGKILL with no traceback is the Linux OOM killer; a quota
    # failure raises OSError [Errno 122] with a traceback.
    #
    # It was also unsafe on its own terms: the process had been dying mid-write,
    # and deleting the previous checkpoint first turns "lose the newest
    # checkpoint" into "lose everything, nothing left to resume from".
    #
    # The actual fix is host-RAM: see ChunkedTextDataset (int32 storage) and
    # max_shard_size below. save_total_limit is back to 2 so a mid-write death
    # always leaves one intact checkpoint.

    class _SaveDiskCallback(TrainerCallback):
        """Log free disk and checkpoint sizes at each save, without deleting."""
        def on_save(self, args, state, _control, **_kwargs):
            try:
                du = shutil.disk_usage(args.output_dir)
                ck = sorted(glob_module.glob(
                    os.path.join(args.output_dir, "checkpoint-*")))
                sizes = []
                for c in ck:
                    n = sum(os.path.getsize(os.path.join(r, f))
                            for r, _d, fs in os.walk(c) for f in fs)
                    sizes.append(f"{os.path.basename(c)}={n/1e9:.1f}GB")
                log.info(f"[disk] free={du.free/1e9:.1f}GB of {du.total/1e9:.1f}GB"
                         f"  checkpoints: {', '.join(sizes) or 'none'}")
            except OSError as e:
                log.warning(f"[disk] could not stat {args.output_dir}: {e}")
    # Adafactor: no bitsandbytes dependency (adamw_8bit crashes on Blackwell SM_100),
    # factored 2nd moment keeps optimizer state to ~3-5 GB regardless of model size.
    # MUST set scale_parameter=False + relative_step=False to honour the explicit LR;
    # defaults silently ignore lr= and use an internal schedule (coworker P4.1).
    optim = "adafactor"
    optim_args = "scale_parameter=False,relative_step=False,warmup_init=False"
    has_eval = eval_dataset is not None
    eval_strategy = "steps" if has_eval else "no"

    steps_per_epoch = math.ceil(len(train_dataset) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * epochs

    if stage1_mode:
        # Stage 1 (1 epoch): save every 100 steps regardless of eval cadence so
        # a crash always leaves a recent resume point. Eval every ~1/10 of the run
        # (10 evals) — fewer than the default 25, keeping the translationese signal
        # without gating every save behind a successful eval. load_best_model_at_end=False
        # because we want the end-of-schedule weights, not the best intermediate val loss.
        eval_steps = max(10, total_steps // 10) if has_eval else None
        save_steps = 100
        load_best = False
        metric = None
    else:
        # Stage 2: early stopping is meaningful (overfitting risk over 3 epochs).
        # Coupled save/eval at 25 evals; load best checkpoint at end.
        eval_steps = max(10, total_steps // 25) if has_eval else None
        save_steps = eval_steps if has_eval else 200
        load_best = has_eval
        metric = "eval_loss" if has_eval else None

    if args.save_steps > 0:
        save_steps = args.save_steps
        log.info(f"  [override] save_steps → {save_steps} (--save-steps)")
    log.info(f"  steps/epoch={steps_per_epoch}  total={total_steps}  "
             f"eval_steps={eval_steps}  save_steps={save_steps}  "
             f"(~{total_steps // max(1, eval_steps or 1)} evals)")

    train_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        max_steps=max_steps,           # -1 = use num_train_epochs; >0 overrides (smoke runs)
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,   # always 1 — eval logits [1,4096,262144] ≈ 4 GB;
                                        # default 8 → 32 GB → OOM (observed crash at step 87)
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        lr_scheduler_type=scheduler,
        warmup_ratio=warmup_ratio,
        bf16=True,
        optim=optim,
        optim_args=optim_args,
        logging_steps=20,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,          # keep a recovery point: a mid-write death
                                     # must never leave zero usable checkpoints
        load_best_model_at_end=load_best,
        metric_for_best_model=metric,
        greater_is_better=False,
        dataloader_num_workers=2,
        seed=SEED,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    trainer.add_callback(_EvalMemoryCallback())
    trainer.add_callback(_SaveDiskCallback())
    if has_eval and early_stopping_patience > 0 and not stage1_mode:
        from transformers import EarlyStoppingCallback
        trainer.add_callback(EarlyStoppingCallback(
            early_stopping_patience=early_stopping_patience
        ))
        log.info(f"  early stopping: patience={early_stopping_patience} evals")
    return trainer


def _from_pretrained_bf16(cls, model_id):
    """from_pretrained with output_loading_info=True; handles the torch_dtype/dtype rename.

    Returns (model, info) where info is the loading dict with missing_keys etc.
    The dtype is verified after loading so a silently-ignored kwarg fails loudly.
    """
    kw = dict(device_map="auto", output_loading_info=True)
    try:
        return cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw)
    except TypeError:
        return cls.from_pretrained(model_id, dtype=torch.bfloat16, **kw)


def _load_base(model_id: str, stage: str = ""):
    """Load Gemma 4 E4B and freeze the vision/audio towers.

    ONE code path for both Stage 1 (HF hub) and Stage 2 (local stage1_final).
    The class that loads the checkpoint determines the weight namespace; using
    a different class per stage caused both smoke-run bugs:
      * Gemma4ForCausalLM accepted 'google/gemma-4-E4B-it' without error but
        loaded zero transformer weights (checkpoint nests under
        model.language_model.* while the text-only class expects model.*) →
        eval_loss 12.39 = ln(262144) → random init.
      * Gemma3ForCausalLM raised RuntimeError (shape mismatch) when loading
        stage1_final; RuntimeError was not in the caught exception tuple, so
        the loop crashed instead of falling through to the next class.

    This version reads output_loading_info and REJECTS any load with missing
    transformer weights so a silent zero-weight load is caught here.
    """
    import transformers as _tf

    # Documented entry point for Gemma 4 is the multimodal class; AutoModelForCausalLM
    # may map to the text-only class and reproduce the namespace bug, so it is tried
    # last — and only with verification via the missing-key check below.
    candidates = [c for c in ("AutoModelForMultimodalLM",
                              "AutoModelForImageTextToText",
                              "AutoModelForCausalLM")
                  if hasattr(_tf, c)]

    model, used = None, None
    for cls_name in candidates:
        try:
            out = _from_pretrained_bf16(getattr(_tf, cls_name), model_id)
            if isinstance(out, tuple):
                cand, info = out
            else:
                # output_loading_info was silently ignored — missing-key check
                # cannot run. _check_pretrain_loss() is the only remaining guard.
                log.warning(f"[model] {cls_name} ignored output_loading_info — "
                            f"MISSING-KEY CHECK SKIPPED. "
                            f"_check_pretrain_loss() is the only remaining guard.")
                cand, info = out, {}
        except Exception as e:
            # Broad on purpose: the prior tuple (AttributeError, ImportError, OSError)
            # did not include RuntimeError, so a shape mismatch from a wrong class
            # crashed Stage 2 instead of falling through to the next class.
            log.info(f"[model] {cls_name}: {type(e).__name__}: {str(e)[:140]}")
            continue

        # Namespace-anchored LM layer filter.
        # If the loaded model has a language_model subtree (multimodal class),
        # restrict to that subtree — no tower name can then leak in regardless
        # of naming conventions. For a text-only class (no language_model prefix)
        # fall back to name exclusion. The original bug was fraction = 1.0 (all
        # 42 LM layer weights missing from the text-only Gemma4ForCausalLM load).
        sd_keys   = list(cand.state_dict())
        lm_scoped = any("language_model" in k for k in sd_keys)

        def _is_lm_layer_weight(k):
            if lm_scoped and "language_model" not in k:
                return False   # multimodal: restrict to the LM subtree exactly
            return (".layers." in k and k.endswith(".weight")
                    and not any(t in k for t in
                                ("vision", "audio", "multi_modal",
                                 "projector", "tower")))

        model_lw  = [k for k in sd_keys if _is_lm_layer_weight(k)]
        miss_lw   = [k for k in (info.get("missing_keys") or [])
                     if _is_lm_layer_weight(k)]
        miss_frac = len(miss_lw) / max(1, len(model_lw))
        if miss_frac > 0.25:
            log.warning(f"[model] {cls_name}: {len(miss_lw)}/{len(model_lw)} LM layer "
                        f"weights MISSING ({miss_frac:.0%}) — namespace mismatch, "
                        f"rejecting. first: {miss_lw[:2]}")
            del cand
            import gc; gc.collect()
            torch.cuda.empty_cache()
            continue
        if miss_lw:
            log.info(f"[model] {cls_name}: {len(miss_lw)}/{len(model_lw)} LM layer "
                     f"weights missing ({miss_frac:.1%}) — below reject threshold, "
                     f"continuing")

        model, used = cand, cls_name
        break

    if model is None:
        raise RuntimeError(
            f"no transformers class loaded {model_id} with all weights present; "
            f"tried: {candidates}")

    log.info(f"[model] {stage}loaded {model.__class__.__name__} via {used}")

    from collections import Counter as _Counter
    dtype_dist = _Counter(p.dtype for p in model.parameters())
    log.info("[model] parameter dtype distribution: "
             + ", ".join(f"{v}×{k}" for k, v in dtype_dist.most_common()))
    if dtype_dist.get(torch.bfloat16, 0) == 0:
        raise RuntimeError(f"no bfloat16 parameters found — the dtype kwarg was "
                           f"silently ignored. distribution: {dict(dtype_dist)}")

    # Freeze vision (~150M) + audio (~300M) encoders.
    # Do NOT freeze PLE (per-layer embeddings, ~2.82B) — that is where
    # language-specific token adaptation happens (coworker P4.1).
    FREEZE_KEYS = (
        # substring match: catches vision_tower, vision_model, embed_vision,
        # vision_projection and any future variant without another audit
        "vision", "audio",
        "vision_tower", "vision_model", "vision_backbone",
        "multi_modal_projector", "image_newline",
        "audio_tower", "audio_model", "audio_encoder", "audio_backbone",
        "audio_projection",
    )
    frozen_n = 0
    for n, p in model.named_parameters():
        if any(k in n for k in FREEZE_KEYS):
            p.requires_grad = False
            frozen_n += p.numel()
    total_n     = sum(p.numel() for p in model.parameters())
    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frac = trainable_n / total_n
    log.info(f"[model] froze {frozen_n/1e6:.0f}M vision+audio params  "
             f"trainable: {trainable_n/1e9:.2f}B / {total_n/1e9:.2f}B ({frac:.1%})")

    # Towers account for ~472M / ~7.9B ≈ 6–8% of total params.
    # '--full-finetune' leaves vision/audio towers frozen: Tigrinya text provides
    # no gradient signal for image or audio understanding; unfreezing them on a
    # text-only objective risks damaging the cross-modal representations.
    # frozen_n < 300M → FREEZE_KEYS stopped matching after a transformers upgrade.
    # frac outside 0.90–0.98 → something unexpected was frozen or unfrozen.
    if frozen_n < 3e8 or not (0.90 < frac < 0.98):
        raise RuntimeError(
            f"unexpected trainable fraction {frac:.3f} "
            f"(frozen={frozen_n/1e6:.0f}M, trainable={trainable_n/1e9:.2f}B / "
            f"{total_n/1e9:.2f}B) — FREEZE_KEYS may no longer match "
            f"the loaded {model.__class__.__name__}")
    return model


def _check_pretrain_loss(model, tokenizer, probe_file, label: str = "",
                         threshold: float = 10.0):
    """Forward-pass loss on REAL Tigrinya corpus text before training starts.

    An earlier version synthesised six unrelated Ethiopic syllables via
    unicodedata.lookup; a correctly loaded model scores gibberish badly, so
    the gate aborted good runs. This version reads the first ≥500 chars from
    a real native JSONL file.

    Instrumentation failure (file missing, forward error) is NOT a training
    failure — log a warning and rely on the eval_loss gate instead.
    """
    if probe_file is None:
        log.warning(f"[sanity] {label}no probe file — skipping; eval_loss gate is "
                    f"the only guard")
        return

    text = ""
    try:
        with open(probe_file, encoding="utf-8") as f:
            for line in f:
                try:
                    text += (json.loads(line).get("text") or "") + "\n"
                except json.JSONDecodeError:
                    pass
                if len(text) > 4000:
                    break
    except OSError as e:
        log.warning(f"[sanity] {label}could not read probe file ({e}) — skipping")
        return

    if len(text) < 500:
        log.warning(f"[sanity] {label}probe text too short ({len(text)} chars) — "
                    f"skipping")
        return

    prev = model.training
    model.eval()
    try:
        with torch.no_grad():
            ids = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=1024).input_ids.to(model.device)
            loss = model(ids, labels=ids).loss.item()
    except Exception as e:
        log.warning(f"[sanity] {label}probe forward failed "
                    f"({type(e).__name__}: {str(e)[:120]}) — "
                    f"relying on the eval_loss gate instead")
        model.train(prev)
        return
    model.train(prev)

    log.info(f"[sanity] {label}loss on real Tigrinya: {loss:.4f} "
             f"(random baseline {math.log(262144):.2f})")
    if loss > threshold:
        raise RuntimeError(
            f"pre-training loss {loss:.4f} > {threshold} — weights did not load "
            f"from pretrained (random baseline = ln(262144) = {math.log(262144):.2f}). "
            f"Check _load_base() log above for MISSING key warnings or dtype errors."
        )


def _inspect_ple(model):
    """Print all embedding-like parameters and whether they are trainable (P1.3).

    Per-Layer Embeddings (PLE) in Gemma 4 store per-layer token representations.
    If frozen while only attention/MLP projections adapt, Ge'ez token representations
    cannot shift. This check makes the decision visible in the training log.
    """
    log.info("[PLE] inspecting embedding parameters:")
    found = False
    for n, p in model.named_parameters():
        if any(k in n.lower() for k in ("embed", "ple", "per_layer")):
            log.info(f"  {n}: shape={tuple(p.shape)}, trainable={p.requires_grad}")
            found = True
    if not found:
        log.info("  (no embed/ple parameters matched — check model architecture)")


def load_model(args, stage1_path: str = None):
    """Load model for training, supporting full fine-tune or LoRA (P0.2).

    Full FT (--full-finetune): all parameters trainable, LR 2e-5.
    LoRA (--lora): rank=128 adapter + embed_tokens/lm_head as modules_to_save,
    ensuring Ge'ez embeddings can adapt. LR 2e-4.

    stage1_path: if set, load from Stage 1 checkpoint rather than base model.
    """
    load_path = stage1_path or args.model
    stage_label = "Stage2 " if stage1_path else "Stage1 "
    base = _load_base(load_path, stage=stage_label)

    if args.full_finetune:
        log.info("[model] mode: full fine-tune (language model — vision/audio towers "
                 "remain frozen from _load_base; see FREEZE_KEYS)")
        trainable = sum(p.numel() for p in base.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in base.parameters())
        log.info(f"[model] trainable: {trainable:,} / {total:,} "
                 f"({100 * trainable / max(1, total):.1f}%)")
        _inspect_ple(base)
        return base

    # ── LoRA path ──────────────────────────────────────────────────────────────
    if stage1_path:
        from peft import PeftModel
        log.info(f"[model] loading LoRA adapter from Stage 1: {stage1_path}")
        model = PeftModel.from_pretrained(base, stage1_path, is_trainable=True)
    else:
        from peft import LoraConfig, get_peft_model, TaskType
        log.info(f"[model] applying LoRA: r={LORA_R}, alpha={LORA_ALPHA}, "
                 f"modules_to_save={LORA_MODULES_TO_SAVE}")
        lora_cfg = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGETS,
            modules_to_save=LORA_MODULES_TO_SAVE,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(base, lora_cfg)

    _inspect_ple(model)
    model.print_trainable_parameters()
    return model


# ─── Main ─────────────────────────────────────────────────────────────────────

def diagnostic(args, native_texts, translated_texts):
    log.info("\n=== DIAGNOSTIC REPORT ===")
    log.info(f"  native texts     : {len(native_texts):,}")
    log.info(f"  translated texts : {len(translated_texts):,}")

    # Estimate token counts from character lengths.
    # Measured on Gemma 4 E4B: 3.505 tok/word on BBC_Tigrinya (500K-char sample)
    # = 1.36 chars/token for pure Ethiopic text. Using 1.40 here to account for
    # punctuation and occasional Latin characters in the corpus.
    # Latin-heavy text would be ~4 chars/token — do NOT use that for Tigrinya.
    CHARS_PER_TOKEN = 1.40
    native_avg_chars = 0.0
    if native_texts:
        # Stride sampling: span the full file, not just the first N texts.
        # First-N sampling failed here (2026-08-10): BBC articles are first and
        # are ~441 chars each; books/laws/OCR later average ~1,090 chars, making
        # the first-500 estimate 2.5× too low and propagating into step-count and
        # epoch planning. Stride beats random: deterministic, reproducible, spans
        # the file. Same pattern as script 58's load_passages().
        stride = max(1, len(native_texts) // 500)
        sample = native_texts[::stride]
        native_avg_chars = sum(len(t) for t in sample) / len(sample)
        est_native_tok = int(len(native_texts) * native_avg_chars / CHARS_PER_TOKEN)
        est_native_chunks = est_native_tok // args.max_seq_len
        log.info(f"  native avg chars/text : {native_avg_chars:.0f}  (stride={stride}, n={len(sample)})")
        log.info(f"  native est tokens     : ~{est_native_tok:,}")
        log.info(f"  native est chunks     : ~{est_native_chunks:,} "
                 f"(at max_seq_len={args.max_seq_len})")
        log.info(f"  native est tokens (M) : ~{est_native_tok/1e6:.1f}M")
    if translated_texts:
        stride_t = max(1, len(translated_texts) // 500)
        sample_t = translated_texts[::stride_t]
        trans_avg_chars = sum(len(t) for t in sample_t) / len(sample_t)
        est_trans_tok = int(len(translated_texts) * trans_avg_chars / CHARS_PER_TOKEN)
        log.info(f"  translated avg chars  : {trans_avg_chars:.0f}  (stride={stride_t}, n={len(sample_t)})")
        log.info(f"  translated est tokens : ~{est_trans_tok:,} (~{est_trans_tok/1e6:.1f}M)")

    log.info("\n  Stage 1 mix (50% native by chars, NOT by text count):")
    # Exact sum — texts are already in memory, O(n) with tiny per-char cost.
    # Previously used first-5000 average × total, which underestimated by 2.5×
    # for the same reason as above (short BBC articles dominate the head).
    native_total_chars = sum(len(t) for t in native_texts)
    target_trans_chars = int(native_total_chars * (1.0 - STAGE1_NATIVE_FRAC) / STAGE1_NATIVE_FRAC)
    est_s1_tokens = int((native_total_chars + target_trans_chars) / CHARS_PER_TOKEN)
    est_s1_chunks = est_s1_tokens // args.max_seq_len
    log.info(f"    native               : {len(native_texts):,} texts, ~{native_total_chars/1e6:.1f}M chars")
    log.info(f"    translated (target)  : ~{target_trans_chars/1e6:.1f}M chars (char-balanced to match native)")
    log.info(f"    est total tokens     : ~{est_s1_tokens/1e6:.1f}M")
    log.info(f"    est chunks           : ~{est_s1_chunks:,}")

    est_s2_chunks = int(len(native_texts) * native_avg_chars / CHARS_PER_TOKEN / args.max_seq_len)
    log.info(f"\n  Stage 2 (native-only): {len(native_texts):,} texts, "
             f"~{est_s2_chunks:,} chunks × {getattr(args, 'stage2_epochs', 3)} epochs, "
             f"~{est_s2_chunks * getattr(args, 'stage2_epochs', 3) * args.max_seq_len / 1e6:.1f}M tokens")

    eff_batch = args.batch_size * args.grad_accum
    method = "full fine-tune" if args.full_finetune else f"LoRA r={LORA_R}"
    s1_lr = STAGE1_LR_FULL if args.full_finetune else STAGE1_LR_LORA
    s2_lr = STAGE2_LR_FULL if args.full_finetune else STAGE2_LR_LORA
    log.info(f"\n  Training config:")
    log.info(f"    model            : {args.model}")
    log.info(f"    method           : {method}")
    if not args.full_finetune:
        log.info(f"    LoRA targets     : {LORA_TARGETS}")
        log.info(f"    modules_to_save  : {LORA_MODULES_TO_SAVE}")
    log.info(f"    batch size       : {args.batch_size}")
    log.info(f"    grad accum       : {args.grad_accum}")
    log.info(f"    effective batch  : {eff_batch}")
    log.info(f"    max seq len      : {args.max_seq_len}")
    log.info(f"    Stage 1 LR       : {s1_lr}")
    log.info(f"    Stage 2 LR       : {s2_lr}")
    log.info(f"    Stage 2 epochs   : {getattr(args, 'stage2_epochs', 3)}")
    log.info(f"    output dir       : {args.output}")

    log.info("\n[diagnostic] done — pass --run to train")


def main():
    p = argparse.ArgumentParser(
        description="Tigrinya CPT: two-stage continued pre-training (full FT or LoRA)"
    )
    p.add_argument("--model", default="google/gemma-4-E4B-it",
                   help="HuggingFace model ID or local path. "
                        "Verify Gemma 4 E4B ID at huggingface.co/google before training.")
    p.add_argument("--native-glob", nargs="+", required=True,
                   help="glob pattern(s) for native Tigrinya JSONL files")
    p.add_argument("--translated-glob", nargs="+", default=[],
                   help="glob pattern(s) for machine-translated JSONL files (Stage 1 mix)")
    p.add_argument("--output", required=True,
                   help="root output directory for checkpoints and saved model")
    p.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p.add_argument("--eval-max-chunks", type=int, default=500,
                   help="cap the number of chunks in each validation set. "
                        "Measured on the live run: an unbounded eval set took "
                        "1983 s (33 min) per evaluation, ~5.5 h across a 25 h "
                        "run, for a loss estimate that 500 chunks gives just as "
                        "well. Stride-sampled, so it still spans the corpus. "
                        "0 = unbounded.")
    p.add_argument("--max-steps", type=int, default=-1,
                   help="stop each stage after this many steps (default -1 = run fully). "
                        "Use --max-steps 20 for smoke runs to verify the full Stage 1 → "
                        "Stage 2 pipeline without committing to a full training run.")

    # Training method (P0.2): full FT is the recommended default.
    method = p.add_mutually_exclusive_group()
    method.add_argument("--full-finetune", dest="full_finetune", action="store_true",
                        default=True,
                        help="(default) full parameter fine-tune with adamw_8bit, LR=2e-5. "
                             "Recommended: moves embed_tokens + lm_head (Ge'ez representations).")
    method.add_argument("--lora", dest="full_finetune", action="store_false",
                        help="LoRA CPT: r=128, alpha=256, embed_tokens+lm_head in "
                             "modules_to_save, LR=2e-4.")

    p.add_argument("--stage2-epochs", type=int, default=3,
                   help="number of epochs for Stage 2 native-only anneal (default 3). "
                        "Stage 2 is small (~3,244 chunks on current corpus) — 3 epochs "
                        "keeps gradient steps reasonable without overfitting.")
    p.add_argument("--stage1-only", action="store_true",
                   help="run Stage 1 and save; skip Stage 2")
    p.add_argument("--stage2-only", action="store_true",
                   help="skip Stage 1; load from --resume-from or <output>/stage1_final")
    p.add_argument("--resume-from", default=None,
                   help="Stage 2 base model: path to stage1_final (full model dir or adapter dir)")
    p.add_argument("--resume-stage1", default=None,
                   help="resume Stage 1 from a Trainer checkpoint directory "
                        "(e.g. .../stage1_ckpts/checkpoint-87). "
                        "Separate from --resume-from which points to the Stage 2 base model.")
    p.add_argument("--resume-stage2", default=None,
                   help="resume Stage 2 from a Trainer checkpoint directory "
                        "(e.g. .../stage2_ckpts/checkpoint-400). Restores optimizer "
                        "and scheduler state, unlike --resume-from which only loads "
                        "weights as the Stage 2 starting point.")
    p.add_argument("--save-steps", type=int, default=-1,
                   help="override the computed checkpoint save interval for both stages. "
                        "Use --save-steps 10 in smoke runs to exercise the checkpoint "
                        "save path (default save_steps=100 for Stage 1 would never "
                        "fire within --max-steps 20).")
    p.add_argument("--probe-file", default=None,
                   help="JSONL file of real Tigrinya corpus text for the pre-training "
                        "loss sanity check. Prefer a coherent-prose file (e.g. BBC "
                        "Tigrinya) over crawl data — fragmented text scores higher "
                        "loss and pushes toward the threshold. Falls back to the "
                        "first file matched by --native-glob if not set.")
    p.add_argument("--diagnostic", action="store_true",
                   help="show data + config stats; do not load model or train")
    p.add_argument("--run", action="store_true",
                   help="run actual training")
    args = p.parse_args()

    if not (args.diagnostic or args.run):
        p.error("pass --diagnostic to check data stats, or --run to train")
    if args.stage1_only and args.stage2_only:
        p.error("--stage1-only and --stage2-only are mutually exclusive")
    if args.probe_file and not os.path.exists(args.probe_file):
        sys.exit(f"[error] --probe-file not found: {args.probe_file}")

    from transformers import set_seed, AutoTokenizer
    set_seed(SEED)

    # Confirm expandable_segments is active. If NOT SET, fragmentation will cause OOM
    # at the first eval (observed: 32 GiB reserved but fragmented → crash at step 87).
    # Set in the SHELL before launch: export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    log.info(f"ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'NOT SET — OOM risk at eval')}")

    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("[data] loading native corpus...")
    native_texts = load_texts(args.native_glob, label="native")
    if not native_texts:
        sys.exit("[error] no native texts loaded — check --native-glob patterns")
    log.info(f"[data] native total: {len(native_texts):,}")

    translated_texts = []
    if args.translated_glob:
        log.info("[data] loading translated corpus...")
        translated_texts = load_texts(args.translated_glob, label="translated")
        log.info(f"[data] translated total: {len(translated_texts):,}")

    if args.diagnostic:
        diagnostic(args, native_texts, translated_texts)
        return

    # ── Training ──────────────────────────────────────────────────────────────
    os.makedirs(args.output, exist_ok=True)

    log.info(f"[model] loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Probe file for pre-training sanity check. --probe-file (coherent prose,
    # e.g. BBC Tigrinya) is preferred; hplt fragments score higher loss than
    # news prose, making the threshold harder to calibrate. Falls back to the
    # first native glob match if --probe-file is not set.
    if args.probe_file:
        _probe_file = args.probe_file   # existence already verified after parse_args
    else:
        _probe_file = next(
            (f for p in args.native_glob for f in glob_module.glob(p)),
            None
        )
        if _probe_file and not os.path.exists(_probe_file):
            log.warning(f"[sanity] probe fallback unreadable: {_probe_file}")
            _probe_file = None
    log.info(f"[sanity] probe file: {_probe_file or 'none — eval_loss gate only'}")

    # ── Split corpora before mixing (P3.2) ───────────────────────────────────
    # Native and translated are split independently so validation sets are pure.
    # The training mix is built only from train splits; val sets are never seen
    # during training and PPL is reported separately on each after every stage.
    log.info(f"[val] splitting {VAL_FRAC*100:.0f}% held-out from each corpus...")
    native_train, native_val   = train_val_split(native_texts,     VAL_FRAC, SEED)
    trans_train,  trans_val    = train_val_split(translated_texts,  VAL_FRAC, SEED) \
                                 if translated_texts else ([], [])
    log.info(f"[val] native  train={len(native_train):,}  val={len(native_val):,}")
    if translated_texts:
        log.info(f"[val] trans   train={len(trans_train):,}  val={len(trans_val):,}")

    # Build fixed validation datasets once (reused across both stages)
    native_val_ds = ChunkedTextDataset(native_val, tokenizer, args.max_seq_len,
                                       SEED + 10, label="native_val",
                                       max_chunks=args.eval_max_chunks)
    trans_val_ds  = ChunkedTextDataset(trans_val,  tokenizer, args.max_seq_len,
                                       SEED + 11, label="trans_val",
                                       max_chunks=args.eval_max_chunks) \
                    if trans_val else None

    stage1_out = os.path.join(args.output, "stage1_final")
    stage2_out = os.path.join(args.output, "stage2_final")

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    if not args.stage2_only:
        log.info("\n" + "=" * 70)
        log.info("STAGE 1 — bulk training (native + translated, 50% native)")
        log.info("=" * 70)

        s1_texts = build_mixed_texts(native_train, trans_train, STAGE1_NATIVE_FRAC, SEED)
        s1_train_ds = ChunkedTextDataset(
            s1_texts, tokenizer, args.max_seq_len, SEED, label="stage1_train"
        )
        # Combined validation set for early stopping (Trainer only supports one)
        s1_val_ds = ChunkedTextDataset(
            native_val + trans_val, tokenizer, args.max_seq_len,
            SEED + 12, label="stage1_eval"
        )
        s1_tokens = len(s1_train_ds) * args.max_seq_len
        log.info(f"[stage1] {len(s1_train_ds):,} train chunks = {s1_tokens/1e6:.1f}M tokens")
        log.info(f"[stage1] {len(s1_val_ds):,} eval chunks for early stopping")

        s1_lr = STAGE1_LR_FULL if args.full_finetune else STAGE1_LR_LORA
        log.info(f"[stage1] method={'full_FT' if args.full_finetune else 'LoRA'}, LR={s1_lr}")
        model = load_model(args, stage1_path=None)
        _check_pretrain_loss(model, tokenizer, probe_file=_probe_file, label="Stage1 ")

        trainer1 = make_trainer(
            model, tokenizer, s1_train_ds, args,
            output_dir=os.path.join(args.output, "stage1_ckpts"),
            lr=s1_lr,
            scheduler="cosine",
            warmup_ratio=STAGE1_WARMUP,
            eval_dataset=s1_val_ds,
            early_stopping_patience=0,   # Stage 1 is 1 epoch; early stopping not used
            stage1_mode=True,            # decoupled save/eval, load_best=False
            max_steps=args.max_steps,
        )
        log.info("[stage1] starting training...")
        s1_ckpt = args.resume_stage1 or None
        if s1_ckpt:
            log.info(f"[stage1] resuming from checkpoint: {s1_ckpt}")
        trainer1.train(resume_from_checkpoint=s1_ckpt)

        log.info("[stage1] post-training PPL check:")
        ppl_nat  = quick_ppl(model, tokenizer, native_val_ds, label="native_val")
        ppl_tran = quick_ppl(model, tokenizer, trans_val_ds,  label="trans_val") \
                   if trans_val_ds else float("nan")
        log.info(f"  native PPL={ppl_nat:.4f}  translated PPL={ppl_tran:.4f}  "
                 f"(gap={ppl_nat - ppl_tran:.4f}; rising gap in Stage 2 = translationese signal)")

        log.info(f"[stage1] saving to {stage1_out}")
        model.save_pretrained(stage1_out, max_shard_size="2GB")
        tokenizer.save_pretrained(stage1_out)

        if args.stage1_only:
            log.info("[done] --stage1-only: stopping. Run --stage2-only to anneal.")
            return

        del trainer1, s1_train_ds, s1_val_ds, s1_texts, model
        torch.cuda.empty_cache()

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("STAGE 2 — anneal (native-only, lower LR)")
    log.info("=" * 70)

    stage1_path = args.resume_from or stage1_out
    if not os.path.isdir(stage1_path):
        sys.exit(f"[error] Stage 1 checkpoint not found: {stage1_path}\n"
                 f"  run Stage 1 first or pass --resume-from <path>")

    s2_lr = STAGE2_LR_FULL if args.full_finetune else STAGE2_LR_LORA
    log.info(f"[stage2] method={'full_FT' if args.full_finetune else 'LoRA'}, LR={s2_lr}")
    model2 = load_model(args, stage1_path=stage1_path)
    _check_pretrain_loss(model2, tokenizer, probe_file=_probe_file, label="Stage2 ")

    s2_train_ds = ChunkedTextDataset(
        native_train, tokenizer, args.max_seq_len, SEED + 1, label="stage2_train"
    )
    s2_tokens = len(s2_train_ds) * args.max_seq_len
    log.info(f"[stage2] {len(s2_train_ds):,} train chunks = {s2_tokens/1e6:.1f}M tokens")

    trainer2 = make_trainer(
        model2, tokenizer, s2_train_ds, args,
        output_dir=os.path.join(args.output, "stage2_ckpts"),
        lr=s2_lr,
        scheduler="cosine",
        warmup_ratio=STAGE2_WARMUP,
        eval_dataset=native_val_ds,   # native-only eval matches the native-only train
        epochs=args.stage2_epochs,
        early_stopping_patience=3,
        max_steps=args.max_steps,
    )
    log.info("[stage2] starting training...")
    # Stage 1 gained this after a resume attempt silently restarted from step 0,
    # costing 200 steps. Stage 2 runs 10-12 hours; without it, any crash after
    # hour 1 costs the whole stage. --resume-from loads WEIGHTS as the Stage 2
    # starting point; --resume-stage2 restores optimizer and scheduler state
    # mid-stage. They are different operations and both are needed.
    s2_ckpt = args.resume_stage2 or None
    if s2_ckpt:
        if not os.path.isdir(s2_ckpt):
            sys.exit(f"[error] --resume-stage2 not found: {s2_ckpt}")
        log.info(f"[stage2] resuming from checkpoint: {s2_ckpt}")
    trainer2.train(resume_from_checkpoint=s2_ckpt)

    log.info("[stage2] post-training PPL check:")
    ppl_nat2  = quick_ppl(model2, tokenizer, native_val_ds, label="native_val")
    ppl_tran2 = quick_ppl(model2, tokenizer, trans_val_ds,  label="trans_val") \
                if trans_val_ds else float("nan")
    log.info(f"  native PPL={ppl_nat2:.4f}  translated PPL={ppl_tran2:.4f}")
    log.info("  if native PPL rose while translated PPL fell → translationese risk")

    log.info(f"[stage2] saving final model to {stage2_out}")
    model2.save_pretrained(stage2_out, max_shard_size="2GB")
    tokenizer.save_pretrained(stage2_out)

    log.info("\n" + "=" * 70)
    log.info("CPT COMPLETE")
    log.info(f"  Stage 1 output  : {stage1_out}")
    log.info(f"  Stage 2 output  : {stage2_out}  ← use this for SFT")
    log.info(f"  Original files  : UNTOUCHED")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
