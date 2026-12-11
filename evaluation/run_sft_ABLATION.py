"""
64_run_sft.py — SFT instruction fine-tuning for Gemma 4 E4B on Tigrinya.

Starts from the CPT v1 checkpoint (stage2_final if present, else base model).
No LoRA — Gemma4ClippableLinear (vision encoder) is incompatible with PEFT.
Optimizer: Adafactor.  Vision + audio frozen.  PLE stays trainable.

Data groups (all from /workspace/sft_data/SFT_output/):
  A  group_a_tigrigna_qa.jsonl            26,547  native QA
  B  group_b_synthetic_existing.jsonl      5,772  MCQ templates
  B  group_b_with_explanations_run3.jsonl  2,141  MCQ + CoT explanation
  C  group_c_generated_cot.jsonl             173  long CoT
  C  group_c_generated_qa.jsonl           12,926  generated QA
  D  group_d_translation_pairs.jsonl    → 10,000  sampled (100 K total)
  E  group_e_conversational.jsonl            367  conversational
  E  group_e_conversational_run2.jsonl       602  conversational run2
                                          ──────
                                          58,528  total (before length filter)

Label masking: assistant turns predicted; system + user → -100.
Generation config: eos_token_id = [1, 106]  (<eos> and <turn|>).

Usage:
    python run_sft.py --diagnostic
    python run_sft.py --run [--model PATH] [--output DIR]
"""

import argparse, json, logging, math, pathlib, random, sys
from collections import Counter, defaultdict
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer,
)
from datasets import Dataset
import os

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────────
# CORRECTED 2026-08 against the real Pro6000 layout. All three of the previous
# values were wrong for this server, and two of them failed silently:
#
#   The real one is under atsbaha_tigrinya/. load_all() skips missing files, so
#   the run would have proceeded with an empty or near-empty dataset.
#
#   CPT_BASE was .../checkpoints/cpt_v1 — the real directory is cpt_combined.
#   resolve_model() falls back to the BASE model with only a log.warning when
#   the checkpoint is absent, so supervised fine-tuning would have started from
#   stock Gemma 4 with no continued pretraining at all, run to completion, and
#   produced a plausible-looking model carrying none of the Stage 1 work. That
#   is the Section 90 failure class exactly: a silent success is worse than a
#   crash. The fallback is now fatal unless --allow-base-model is passed.
SFT_DIR  = pathlib.Path(_ROOT) / 'sft_data/SFT_output'
EVAL_DIR = pathlib.Path(_ROOT) / 'sft_data/eval'
OUT_BASE = pathlib.Path(_ROOT) / 'checkpoints/sft_v1'
CPT_BASE = pathlib.Path(_ROOT) / 'checkpoints/cpt_combined'
BASE_MDL = "google/gemma-4-E4B-it"

# ── hyper-parameters ───────────────────────────────────────────────────────────
SEQ_LEN      = 4096   # raised from 2048: at 2048, 60% of CoT and 52% of summarization were dropped
BATCH_SIZE   = 2
GRAD_ACCUM   = 16       # effective batch = 32
LR           = 1e-5
EPOCHS       = 2
WARMUP_RATIO = 0.05
GROUP_D_CAP  = 10_000   # sample 10 K from 100 K translation pairs
SEED         = 42

# ── data files (path, max_records or None = all) ───────────────────────────────
# EVERY SPLIT GROUP NOW READS ITS *_TRAIN FILE.
#
# Sections 94-95 carved three held-out test sets before supervised fine-tuning,
# specifically so that accuracy on the MCQ set is measurable. This list still
# named the ORIGINAL, unsplit files. Training from it would have consumed all
# 1,273 MCQ test records, all 2,640 Group A test records and all 1,293 Group C
# test records, silently destroying every evaluation set in the project — and
# nothing in the training output would have shown it. The accuracy figure
# afterwards would have looked good and meant nothing.
#
# The eval directory is uploaded from data/eval on the Windows machine; see the
# runbook. Files that legitimately do not exist yet (cot_regenerated,
# group_e run3) are skipped by load_all with a printed line; the *_TRAIN files
# are checked for existence explicitly below, because a missing one there is a
# silent loss of a whole group rather than an expected absence.
DATA_FILES = [
    (EVAL_DIR / "qa_split"  / "group_a_tigrigna_qa_TRAIN.jsonl",            None),
    (EVAL_DIR / "mcq_split" / "group_b_synthetic_existing_TRAIN.jsonl",     None),
    # group_b_with_explanations_TRAIN.jsonl (run 1) is DELIBERATELY NOT loaded.
    # Measured on the split files: 402 of its 461 records are the same questions
    # that run3 re-explains, and all 461 are already covered by the base file.
    # Loading both puts 402 questions in twice with two different explanations,
    # to gain 59 questions run3 lacks. The original DATA_FILES loaded run3 only
    # and was right to. Reconciliation with run3 alone is exact:
    #     3,083 bare-letter + 1,824 explained = 4,907 = the base file.
    (EVAL_DIR / "mcq_split" / "group_b_with_explanations_run3_TRAIN.jsonl", None),
    (EVAL_DIR / "qa_split"  / "group_c_generated_qa_TRAIN.jsonl",           None),
    (EVAL_DIR / "d_split"   / "group_d_translation_pairs_TRAIN.jsonl", GROUP_D_CAP),
    # regenerated CoT replaces the 173 broken group_c_generated_cot records
    (SFT_DIR  / "cot_regenerated.jsonl",                                    None),
    (SFT_DIR  / "group_e_conversational.jsonl",                             None),
    (SFT_DIR  / "group_e_conversational_run2.jsonl",                        None),
    (SFT_DIR  / "group_e_conversational_run3.jsonl",                        None),
]

# A missing *_TRAIN file means a whole group vanishes from training with only a
# skipped-file line to show for it. Fail instead.
REQUIRED_TRAIN_FILES = [p for p, _ in DATA_FILES if "_TRAIN" in p.name]

FREEZE_KEYS = (
    "vision_tower", "vision_model", "vision_backbone",
    "multi_modal_projector", "image_newline",
    "audio_tower", "audio_model", "audio_encoder", "audio_backbone",
    "audio_projection",
)

TI_SYSTEM = "ሓጋዚ ረዳኢ ኢኻ። ብትግርኛ መልሲ ሃብ።"


# ── model path resolution ──────────────────────────────────────────────────────

# ── TrainingArguments compatibility ────────────────────────────────────────────
# Arguments whose value changes what the optimiser actually sees. Losing one of
# these silently turns an ablation arm into a differently-trained model, which
# is worse than a crash because the number still looks reportable.
MATERIAL_ARGS = {
    "num_train_epochs", "per_device_train_batch_size",
    "gradient_accumulation_steps", "learning_rate", "warmup_ratio",
    "warmup_steps", "lr_scheduler_type", "optim", "optim_args",
    "weight_decay", "max_grad_norm", "group_by_length", "seed",
    "bf16", "fp16", "label_smoothing_factor",
    # Not material to the weights, but material to what the run can be used
    # to claim. A dropped eval_steps yields two evaluation points after five
    # hours, which is the exact failure this script exists to prevent.
    "eval_strategy", "eval_steps",
}


def build_training_arguments(desired, allow_dropped=False):
    """Construct TrainingArguments, dropping keys this transformers rejects.

    Transformers removes and renames TrainingArguments parameters across major
    versions, and an unknown one raises TypeError AFTER the model has been
    loaded, so the failure costs several minutes of GPU time to discover. The
    accepted set is read from the class at run time rather than guessed from a
    version number.

    A dropped argument is not cosmetic. `group_by_length` decides which
    examples share a batch, so a run without it is not the same run as one
    with it. Anything material stops the script unless the caller has said, in
    so many words, that the difference is acceptable and will be recorded.
    """
    import inspect
    import dataclasses
    import transformers

    accepted = set()
    try:
        accepted |= {f.name for f in dataclasses.fields(TrainingArguments)}
    except TypeError:
        pass
    try:
        accepted |= set(inspect.signature(TrainingArguments.__init__).parameters)
    except (TypeError, ValueError):
        pass
    if not accepted:
        log.warning("[args] could not read the TrainingArguments signature; "
                    "passing every argument through unchecked")
        return TrainingArguments(**desired)

    kept = {k: v for k, v in desired.items() if k in accepted}
    dropped = {k: v for k, v in desired.items() if k not in accepted}

    # Known rename: eval_strategy was evaluation_strategy before v4.41.
    for new, old in (("eval_strategy", "evaluation_strategy"),
                     ("evaluation_strategy", "eval_strategy")):
        if new in dropped and old in accepted:
            kept[old] = dropped.pop(new)
            log.info(f"[args] {new} -> {old} (this transformers spells it that way)")

    if not dropped:
        log.info(f"[args] transformers {transformers.__version__} accepts every "
                 f"argument in the recipe")
        return TrainingArguments(**kept)

    material = sorted(k for k in dropped if k in MATERIAL_ARGS)
    log.warning("=" * 78)
    log.warning(f"[args] transformers {transformers.__version__} does not accept "
                f"{len(dropped)} argument(s):")
    for k in sorted(dropped):
        tag = "CHANGES TRAINING" if k in MATERIAL_ARGS else "cosmetic"
        log.warning(f"[args]   {k} = {dropped[k]!r}   [{tag}]")
    log.warning("=" * 78)

    if material and not allow_dropped:
        log.error("")
        log.error("Refusing to start. Each argument above marked CHANGES "
                  "TRAINING makes this")
        log.error("run something other than the run it is meant to be compared "
                  "with, and")
        log.error("five hours of training that cannot be compared is five hours "
                  "wasted.")
        log.error("")
        log.error("Check what the finished run actually used:")
        log.error("  python scripts/compare_training_args.py --compare \\")
        log.error("      /workspace/atsbaha_tigrinya/checkpoints/sft_v1/final")
        log.error("")
        log.error("If the finished run did not use them either, the arms match "
                  "and you can")
        log.error("pass --accept-dropped-args. If it did, record the difference "
                  "in Section")
        log.error("5.8 and Appendix A.3 before passing it.")
        sys.exit(2)

    if material:
        log.warning("[args] --accept-dropped-args given: proceeding without "
                    f"{', '.join(material)}.")
        log.warning("[args] This difference MUST be stated in Section 5.8 and "
                    "Appendix A.3.")
    return TrainingArguments(**kept)


def resolve_model(override=None):
    if override:
        # A Hub identifier is not a filesystem path. "google/gemma-4-E4B-it"
        # must not be tested for existence, or the base-model ablation
        # reported in Section 5.8 cannot be run at all.
        looks_local = override.startswith(("/", ".", "~")) or (
            len(override) > 1 and override[1] == ":")
        if not looks_local and not pathlib.Path(override).exists():
            log.info(f"[model] Hub identifier: {override}")
            return override
        p = pathlib.Path(override)
        if not p.exists():
            log.error(f"--model path not found: {p}"); sys.exit(1)
        log.info(f"[model] local path: {p}")
        return str(p)
    for candidate in ("stage2_final", "stage2", "final"):
        p = CPT_BASE / candidate
        if p.exists():
            log.info(f"[model] CPT checkpoint: {p}")
            return str(p)
    for sub in ("stage2_ckpts", "stage1_ckpts", ""):
        d = CPT_BASE / sub if sub else CPT_BASE
        if not d.exists():
            continue
        ckpts = sorted(
            d.glob("checkpoint-*"),
            key=lambda x: int(x.name.split("-")[1]),
        )
        if ckpts:
            log.info(f"[model] latest CPT checkpoint: {ckpts[-1]}")
            return str(ckpts[-1])
    # Falling back to the base model here USED TO BE A WARNING AND A CONTINUE.
    # That is the most expensive failure available to this script: it trains to
    # completion, writes a normal-looking checkpoint, and reports normal-looking
    # losses, while having thrown away every hour of continued pretraining. The
    # only way to notice afterwards is to evaluate and wonder why the Tigrinya
    # is bad. Section 90.3 / 91.1: a silent success is worse than a crash.
    msg = (f"[model] NO CPT CHECKPOINT under {CPT_BASE}.\n"
           f"  Looked for: stage2_final, stage2, final, then "
           f"stage2_ckpts/checkpoint-*, stage1_ckpts/checkpoint-*.\n"
           f"  Run Stage 2 first, or pass --model <path> explicitly.\n"
           f"  Pass --allow-base-model ONLY for a deliberate SFT-only ablation.")
    if getattr(resolve_model, "_allow_base", False):
        log.warning(msg.replace("NO CPT CHECKPOINT", "no CPT checkpoint"))
        log.warning("[model] proceeding from the BASE model by explicit request")
        return BASE_MDL
    log.error(msg)
    sys.exit(1)


# ── data loading ───────────────────────────────────────────────────────────────

def load_all():
    rng = random.Random(SEED)
    batches: dict[str, list] = {}

    for path, cap in DATA_FILES:
        if not path.exists():
            log.warning(f"[data] missing — skipping: {path.name}")
            continue
        batch = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    batch.append(json.loads(line))
        if cap and len(batch) > cap:
            batch = rng.sample(batch, cap)
        log.info(f"[data]  {path.name:<52s}  {len(batch):>6,}")
        batches[path.name] = batch

    # Remove bare-letter MCQ records that have an explained version in run3.
    # Fingerprint = last 80 chars of the user turn: the answer-options block is
    # identical across template variants T8c and T8d+X, giving 100% match rate
    # (verified: check_mcq_dedup.py). Without this step every explained record
    # appears twice — once with reasoning, once as a bare letter — and the
    # duplicate teaches the model to stop almost immediately.
    # MATCHED BY SUBSTRING, NOT BY EXACT FILENAME, AND FATAL IF UNMATCHED.
    #
    # This block previously tested `"group_b_synthetic_existing.jsonl" in batches`
    # against keys taken from path.name. Renaming the inputs to their *_TRAIN
    # forms for the held-out split made that condition False, so the whole dedup
    # silently did not run and printed nothing at all. The consequence is the
    # defect Section 87.8 was written to fix: every explained record keeps its
    # bare-letter twin, the model sees the same question answered in 3 words and
    # in 33, and the 3-word form wins. That is precisely the short-answer failure
    # Section 87.5 already names as the biggest risk in this dataset, against a
    # 100-200 word deployment target.
    #
    # Two changes. Roles are identified by substring so a rename cannot detach
    # them again, and ALL explanation files contribute fingerprints rather than
    # run3 alone. And if group_b files are present but the two roles cannot both
    # be identified, this exits instead of continuing quietly — a silent skip
    # here is indistinguishable from success and costs an entire SFT run.
    base_keys = [k for k in batches if "group_b_synthetic_existing" in k]
    expl_keys = [k for k in batches if "group_b_with_explanations" in k]
    if base_keys or expl_keys:
        if not (base_keys and expl_keys):
            log.error("[dedup] group_b files loaded but the base/explanation "
                      "pair could not be identified:")
            log.error(f"[dedup]   base found        : {base_keys}")
            log.error(f"[dedup]   explanations found: {expl_keys}")
            log.error("[dedup] Refusing to continue. Without this dedup every "
                      "explained MCQ keeps a bare-letter twin and the model "
                      "learns to answer in three words.")
            sys.exit(1)

        def _fp(rec):
            for msg in rec.get("messages", []):
                if msg["role"] == "user":
                    return msg["content"][-80:].strip()
            return ""

        expl_fps = {_fp(r) for k in expl_keys for r in batches[k]}
        n_expl = sum(len(batches[k]) for k in expl_keys)
        removed_total = 0
        for bk in base_keys:
            before = len(batches[bk])
            batches[bk] = [r for r in batches[bk] if _fp(r) not in expl_fps]
            removed_total += before - len(batches[bk])
        n_base_left = sum(len(batches[k]) for k in base_keys)
        log.info(f"[dedup] group_b: {n_expl:,} explained records from "
                 f"{len(expl_keys)} file(s); removed {removed_total:,} "
                 f"bare-letter twins; {n_base_left:,} bare-letter remain")
        log.info(f"[dedup] group_b total after dedup: "
                 f"{n_base_left + n_expl:,} records")
        if removed_total < 0.5 * n_expl:
            log.warning(
                f"[dedup] only {removed_total:,} of {n_expl:,} explained "
                f"records matched a bare-letter twin. Section 87.8 measured "
                f"100% overlap, so a low rate means the 80-character "
                f"fingerprint has stopped matching — check the templates "
                f"before trusting this run.")

        # Reconciliation. Every explained record replaces exactly one bare
        # record, so the group_b total must come back to the base count. It
        # will not if two explanation files cover overlapping questions, which
        # is how loading run1 alongside run3 was caught: 402 of run1's 461
        # records re-explain questions run3 already covers.
        n_base_orig = n_base_left + removed_total
        if n_base_left + n_expl != n_base_orig:
            log.warning(
                f"[dedup] group_b does not reconcile: {n_base_left:,} bare + "
                f"{n_expl:,} explained = {n_base_left + n_expl:,}, expected "
                f"{n_base_orig:,}. {n_base_left + n_expl - n_base_orig:,} "
                f"question(s) appear more than once — check whether two "
                f"explanation files cover the same questions.")
        else:
            log.info(f"[dedup] group_b reconciles: "
                     f"{n_base_left + n_expl:,} = base file count")

    out = [rec for batch in batches.values() for rec in batch]
    log.info(f"[data] total records loaded: {len(out):,}")
    return out


# ── tokenization + label masking ───────────────────────────────────────────────

def _normalize_system(messages):
    """Replace an English-only system prompt with the Tigrinya equivalent."""
    if not messages or messages[0]["role"] != "system":
        return messages
    has_ti = any("ሀ" <= c <= "፿" for c in messages[0]["content"])
    if not has_ti:
        return [{"role": "system", "content": TI_SYSTEM}] + messages[1:]
    return messages


def tokenize_and_mask(record, tok):
    """
    Return {"input_ids": [...], "labels": [...]} with non-assistant tokens
    set to -100 so the loss only covers the model's own responses.

    Returns None if the sequence exceeds SEQ_LEN or has no assistant tokens.
    """
    messages = _normalize_system(record.get("messages", []))
    if not messages:
        return None

    full_text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    full_ids = tok.encode(full_text, add_special_tokens=False)
    if len(full_ids) > SEQ_LEN:
        return None

    labels = [-100] * len(full_ids)

    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue

        # Token index of start of this assistant turn (including its role marker)
        if i > 0:
            prev = tok.apply_chat_template(
                messages[:i], tokenize=False, add_generation_prompt=False
            )
            start = len(tok.encode(prev, add_special_tokens=False))
        else:
            start = 0

        # Token index of end of this assistant turn (inclusive of <turn|>)
        curr = tok.apply_chat_template(
            messages[:i + 1], tokenize=False, add_generation_prompt=False
        )
        end = len(tok.encode(curr, add_special_tokens=False))

        for j in range(start, min(end, len(full_ids))):
            labels[j] = full_ids[j]

    if all(lbl == -100 for lbl in labels):
        return None  # nothing to predict

    return {"input_ids": full_ids, "labels": labels}


# ── data collator (dynamic padding) ───────────────────────────────────────────

class SFTCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        ids  = pad_sequence(
            [torch.tensor(x["input_ids"]) for x in batch],
            batch_first=True, padding_value=self.pad_id,
        )
        lbls = pad_sequence(
            [torch.tensor(x["labels"]) for x in batch],
            batch_first=True, padding_value=-100,
        )
        mask = (ids != self.pad_id).long()
        return {"input_ids": ids, "attention_mask": mask, "labels": lbls}


# ── model ──────────────────────────────────────────────────────────────────────

def load_model(path):
    log.info(f"[model] loading {path}")
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda"
    )
    n_total = sum(p.numel() for p in model.parameters())
    frozen  = 0
    for n, p in model.named_parameters():
        if any(k in n for k in FREEZE_KEYS):
            p.requires_grad = False
            frozen += p.numel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(
        f"[model] total={n_total/1e9:.2f}B  "
        f"frozen={frozen/1e6:.0f}M  "
        f"trainable={trainable/1e9:.3f}B"
    )
    # Verify PLE trainability (coworker requirement — must never be frozen)
    for n, p in model.named_parameters():
        if "embed_tokens" in n:
            log.info(f"[PLE]  {n}  shape={tuple(p.shape)}  requires_grad={p.requires_grad}")
    return model


# ── main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SFT for Gemma 4 E4B on Tigrinya")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--diagnostic", action="store_true",
                   help="Count records, estimate steps — no model load")
    g.add_argument("--run",        action="store_true",
                   help="Full training run")
    p.add_argument("--model",      default=None,
                   help="Override checkpoint/model path")
    p.add_argument("--output",     default=str(OUT_BASE))
    p.add_argument("--batch-size", type=int,   default=BATCH_SIZE)
    p.add_argument("--grad-accum", type=int,   default=GRAD_ACCUM)
    p.add_argument("--epochs",     type=float, default=EPOCHS)
    p.add_argument("--lr",         type=float, default=LR)
    p.add_argument("--accept-dropped-args", action="store_true",
                   help="proceed even when this transformers rejects an "
                        "argument that changes training; the difference must "
                        "then be recorded in Section 5.8 and Appendix A.3")
    p.add_argument("--eval-steps", type=int, default=0,
                   help="evaluate every N optimiser steps instead of once per "
                        "epoch. The original run used per-epoch evaluation and "
                        "produced two points across 3,502 steps, which cannot "
                        "show overfitting within an epoch. --eval-steps 100 "
                        "gives 35 points. Evaluation does not update weights, "
                        "so with the same seed the training trajectory is "
                        "unchanged.")
    p.add_argument("--no-save", action="store_true",
                   help="write only the final model, no periodic checkpoints. "
                        "Use with --eval-steps when the purpose of the run is "
                        "the evaluation curve rather than the weights; saves "
                        "15 GB per checkpoint and leaves existing checkpoints "
                        "untouched.")
    p.add_argument("--allow-base-model", action="store_true",
                   help="permit starting from stock Gemma 4 when no CPT "
                        "checkpoint is found. Only for a deliberate SFT-only "
                        "ablation — otherwise a missing checkpoint is fatal, "
                        "because training from base silently discards every "
                        "hour of continued pretraining.")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(SEED)

    # Every *_TRAIN file must exist. A missing one removes a whole group from
    # training behind a single skipped-file line — see the DATA_FILES comment.
    missing = [p for p in REQUIRED_TRAIN_FILES if not p.exists()]
    if missing:
        log.error("[data] required *_TRAIN file(s) missing — upload data/eval "
                  "to the server before running:")
        for p in missing:
            log.error(f"          {p}")
        sys.exit(1)
    log.info(f"[data] all {len(REQUIRED_TRAIN_FILES)} *_TRAIN files present "
             f"— held-out test records are excluded by construction")

    resolve_model._allow_base = args.allow_base_model
    model_path = resolve_model(args.model)

    log.info(f"[tok] loading tokenizer from {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    log.info(f"[tok] vocab={len(tok):,}  eos_id={tok.eos_token_id}")

    # ── load & tokenize ────────────────────────────────────────────────────
    records = load_all()
    log.info("[tok] tokenizing + masking labels…")
    examples, n_long, n_empty = [], 0, 0
    dropped_long_types: Counter = Counter()
    for rec in records:
        r = tokenize_and_mask(rec, tok)
        if r is None:
            if not rec.get("messages"):
                n_empty += 1
            else:
                n_long += 1
                dropped_long_types[rec.get("task_type", "unknown")] += 1
        else:
            examples.append(r)

    lengths = sorted(len(e["input_ids"]) for e in examples)
    log.info(
        f"[tok] kept={len(examples):,}  "
        f"skipped_long={n_long:,}  skipped_empty={n_empty:,}"
    )
    if dropped_long_types:
        log.info("[tok] skipped_long by task_type (raise SEQ_LEN if long-form dominates):")
        for tt, cnt in dropped_long_types.most_common():
            log.info(f"  {tt:<32s}  {cnt:>4}")
    log.info(
        f"[tok] seq  min={lengths[0]}  "
        f"p50={lengths[len(lengths)//2]}  "
        f"p95={lengths[int(len(lengths)*.95)]}  "
        f"max={lengths[-1]}"
    )

    eff_batch   = args.batch_size * args.grad_accum
    steps_ep    = len(examples) // eff_batch
    total_steps = int(steps_ep * args.epochs)
    log.info(
        f"[train] epochs={args.epochs}  steps/epoch={steps_ep:,}  "
        f"total_steps={total_steps:,}  eff_batch={eff_batch}"
    )

    if args.diagnostic:
        # ── composition by task_type + assistant-turn length histogram ─────
        task_counts:    Counter           = Counter()
        src_counts:     Counter           = Counter()
        task_asst_lens: dict[str, list]   = defaultdict(list)
        for rec in records:
            tt  = rec.get("task_type", "unknown")
            src = rec.get("source",    "unknown")
            task_counts[tt] += 1
            src_counts[src] += 1
            asst_toks = sum(
                len(tok.encode(m["content"], add_special_tokens=False))
                for m in rec.get("messages", [])
                if m["role"] == "assistant"
            )
            task_asst_lens[tt].append(asst_toks)

        log.info("[composition] by task_type  (asst = assistant-turn tokens only):")
        for tt, cnt in task_counts.most_common():
            lens = sorted(task_asst_lens[tt])
            p50  = lens[len(lens) // 2]
            p90  = lens[int(len(lens) * .90)]
            log.info(f"  {tt:<32s}  {cnt:>6,}   asst p50={p50:>4}  p90={p90:>4} tok")
        log.info("[composition] by source:")
        for src, cnt in src_counts.most_common():
            log.info(f"  {src:<42s}  {cnt:>6,}")
        log.info("[diagnostic] pass --run to start training")
        return

    # ── load model ─────────────────────────────────────────────────────────
    model = load_model(model_path)

    ds  = Dataset.from_list(examples)
    ds  = ds.train_test_split(test_size=0.02, seed=SEED)
    log.info(f"[split] train={len(ds['train']):,}  val={len(ds['test']):,}")

    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    ta = build_training_arguments(dict(
        output_dir                  = str(out),
        num_train_epochs            = args.epochs,
        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size  = args.batch_size,
        gradient_accumulation_steps = args.grad_accum,
        learning_rate               = args.lr,
        bf16                        = True,
        optim                       = "adafactor",
        optim_args                  = "scale_parameter=False,relative_step=False,warmup_init=False",
        warmup_ratio                = WARMUP_RATIO,
        gradient_checkpointing      = True,
        # Per-epoch by default, which is what the reported run used. With
        # --eval-steps the schedule becomes step-based; evaluation is a
        # forward pass under no_grad and does not touch the weights, so the
        # training trajectory is the same for the same seed.
        eval_strategy               = "steps" if args.eval_steps else "epoch",
        eval_steps                  = args.eval_steps or None,
        save_strategy               = "no" if args.no_save else "epoch",
        save_total_limit            = None if args.no_save else 2,
        logging_steps               = 10,
        report_to                   = "none",
        dataloader_num_workers      = 2,
        group_by_length             = True,
        seed                        = SEED,
    ), allow_dropped=args.accept_dropped_args)

    # Verify on the constructed object, not on the request. Checking that the
    # keyword was accepted is not the same as checking that it took effect.
    if args.eval_steps:
        got_strategy = str(getattr(ta, "eval_strategy",
                                   getattr(ta, "evaluation_strategy", "")))
        got_steps = getattr(ta, "eval_steps", None)
        if "steps" not in got_strategy.lower() or got_steps != args.eval_steps:
            sys.exit(f"[fatal] asked for evaluation every {args.eval_steps} "
                     f"steps; TrainingArguments reports strategy="
                     f"{got_strategy!r} eval_steps={got_steps!r}.\n"
                     f"        The run would produce the wrong number of "
                     f"evaluation points. Refusing to start a five-hour job "
                     f"that cannot answer\n        the question it is being "
                     f"run for.")
        n_expect = None
        try:
            steps_total = math.ceil(
                len(ds["train"]) / (args.batch_size * args.grad_accum)
            ) * args.epochs
            n_expect = int(steps_total // args.eval_steps)
        except Exception:
            pass
        log.info(f"[sft] evaluation every {args.eval_steps} steps"
                 + (f", about {n_expect} points expected" if n_expect else ""))
        if args.no_save:
            log.info("[sft] save_strategy=no: only the final model is written")

    trainer = Trainer(
        model         = model,
        args          = ta,
        train_dataset = ds["train"],
        eval_dataset  = ds["test"],
        data_collator = SFTCollator(tok.pad_token_id),
    )

    log.info("[sft] starting training…")
    trainer.train()

    # ── save final model with correct generation config ────────────────────
    final = out / "final"
    log.info(f"[sft] saving to {final}")
    trainer.save_model(str(final))
    model.generation_config.eos_token_id = [1, 106]
    model.generation_config.save_pretrained(str(final))
    log.info("[sft] eos_token_id=[1, 106] written to generation_config.json")
    log.info("[sft] DONE")


if __name__ == "__main__":
    main()
