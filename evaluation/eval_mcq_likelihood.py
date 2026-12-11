"""
eval_mcq_likelihood.py — MCQ accuracy scored by likelihood, not generation
==============================================================================
WHY THIS EXISTS
───────────────
`eval_mcq_accuracy.py` scores the model the way a user experiences it: the
model generates, and a letter is parsed out of what it wrote. That is the right
metric for the deployed system and it is where the thesis headline comes from.

It is the wrong metric for an ablation. Run against the base model it returned
0.12 percent with 98.5 percent of outputs unparseable; against the CPT model,
0.00 percent with 99.9 percent unparseable. Neither number measures knowledge.
Both measure whether the model happens to emit a bare letter in the first
twelve tokens, which is a skill only the instruction-tuned arm was trained to
have. A model that scores 69.4 percent on English MMLU-Pro does not score 0.12
percent because it knows nothing.

This script removes format from the measurement. For each question it runs one
forward pass, reads the model's logits at the position where the answer would
begin, and takes the highest-scoring letter among A-J. Nothing is generated and
nothing is parsed, so `unparseable` is zero by construction for every arm.

The two metrics answer different questions, and the thesis reports both:

    generative accuracy   what the deployed system does
    likelihood accuracy   what the model knows, format aside
    the gap between them  what instruction tuning contributed

SCORING POSITION, WHICH IS WHERE THE FIRST VERSION WENT WRONG
─────────────────────────────────────────────────────────────
The first version of this script read the logits at the first position after
the generation prompt, on the assumption that a model trained to answer with a
bare letter would emit one there. It does not. Every one of the 865 generations
from the instruction-tuned model opens with a fixed Tigrinya preamble and only
then gives the letter, so position one carries the first token of that preamble
and the letter probabilities read there are noise. Uncalibrated, that produced
a model answering "C" on 828 of 865 questions and a score built almost entirely
from "C" happening to be the gold answer 103 times.
import os

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")


The preamble is not typed into this file. It is derived at run time from the
gold assistant turns in the test set, as the text preceding the gold letter,
and the most common such prefix is used. The prompt handed to the model is
therefore the chat template plus the exact preamble the data itself uses, and
the logits are read at the position where the letter actually falls.

--no-answer-prefix disables this and reproduces the broken first version.

CONTEXTUAL CALIBRATION, AND WHY IT IS NOT OPTIONAL
──────────────────────────────────────────────────
Raw likelihood ranking failed on this model family. Scored without calibration,
the base model answered "I" on 703 of 865 questions and the instruction-tuned
arms answered "C" on more than 800. Their scores were then almost entirely the
accident of one fixed letter matching the gold distribution: Base + SFT got 123
right while answering "C" 828 times, and "C" is the gold answer 103 times. That
is a prior over letter tokens, not knowledge, and comparing two arms on it
compares whose fixed letter matched the answer key better.

The fix is the standard one. The same ten letters are scored against a
content-free prompt carrying no question and no options. Whatever probability
mass the model puts on a letter there is bias, because there is nothing to
answer. That bias is divided out before ranking. What remains is the part of
the score the question is responsible for.

--raw disables it and reproduces the uncalibrated numbers, which is how the
collapse above was found. The output records which mode produced it, and
ablation refuses to pair arms scored differently.

WHAT THIS SCRIPT DELIBERATELY DOES NOT DO
─────────────────────────────────────────
It does not restrict the candidate letters to the options a given question
actually offers. MMLU-Pro items vary in option count, so a four-option question
scored against all ten letters is being scored slightly harshly. Detecting the
offered labels means parsing the prompt, and a detection miss would silently
change the candidate set for some questions and not others — a worse failure
than a uniform, stated conservatism. All ten letters are used for every item,
which matches the 10.0 percent random baseline the generative harness reports,
so the two metrics remain directly comparable.

It does not modify or replace `eval_mcq_accuracy.py`. The headline 37.23
percent must stay reproducible exactly as it was reported.

COMPARABILITY
─────────────
The item set, the deduplication rule and the output schema are identical to
script 78, so `ablation.py` can pair arms across the two. Every arm in a
comparison must be scored by the SAME method: the output carries a `method`
field, and ablation refuses to pair arms whose methods differ.

USAGE
─────
    python eval_mcq_likelihood.py --diagnostic
    python eval_mcq_likelihood.py --run --model <path or hub id> --out <json>
"""
import io, os, sys, json, math, argparse, collections

MODEL   = os.path.join(_ROOT, 'checkpoints/sft_v1/final')
TESTSET = os.path.join(_ROOT, 'sft_data/eval/mcq_split/mcq_test_heldout.jsonl')
OUT     = os.path.join(_ROOT, 'logs/mcq_likelihood.json')

LETTERS = [chr(ord("A") + i) for i in range(10)]   # A-J, derived not typed

# Identical to script 78, so the two harnesses deduplicate to the same items
# and locate the same gold letters.
import re
LETTER = re.compile(r"(?:^|[:\n])\s*\(?([A-J])\)?(?:\s|[.)\]]|$)")


def letter(text):
    m = LETTER.search(text or "")
    return m.group(1) if m else None


def turns(rec):
    u = a = ""
    for m in rec.get("messages") or []:
        if m.get("role") == "user" and not u:
            u = m.get("content") or ""
        elif m.get("role") == "assistant" and not a:
            a = m.get("content") or ""
    return u, a


def ci95(n, p):
    return 1.96 * math.sqrt(p * (1 - p) / n) * 100 if n else float("nan")


def load_items(testset):
    rows, skipped = {}, 0
    with io.open(testset, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            u, gold_txt = turns(r)
            g = letter(gold_txt)
            if not g:
                skipped += 1
                continue
            k = " ".join(u.split())
            if k not in rows:
                m = LETTER.search(gold_txt or "")
                # everything the gold answer says before the letter itself
                pre = (gold_txt or "")[:m.start(1)] if m else ""
                rows[k] = {"user": u, "gold": g, "gold_prefix": pre,
                           "cat": r.get("category") or r.get("mmlu_category")
                           or r.get("source")}
    return list(rows.values()), skipped


def answer_prefix(items):
    """The preamble the gold answers put before the letter.

    Derived from the data, never typed. If the gold answers carry no common
    preamble this returns the empty string and the letter is scored at the
    first position, which is the correct behaviour for a bare-letter dataset.
    """
    c = collections.Counter(x["gold_prefix"] for x in items)
    pre, n = c.most_common(1)[0]
    return pre, n, len(c)


def letter_token_ids(tok):
    """Map each letter to the single token the model would emit for it.

    Two spellings are possible depending on where the generation prompt ends:
    the bare letter, or the letter preceded by a space. Both are tried and the
    first that is a single token wins. If any letter has no single-token
    spelling the caller is told which, rather than the script quietly scoring
    something else.
    """
    ids, how, bad = {}, {}, []
    for L in LETTERS:
        chosen = None
        for spelling, label in ((L, "bare"), (" " + L, "space")):
            t = tok.encode(spelling, add_special_tokens=False)
            if len(t) == 1:
                chosen = (t[0], label)
                break
        if chosen is None:
            bad.append(L)
        else:
            ids[L], how[L] = chosen
    if len(set(ids.values())) != len(ids):
        dup = [L for L in ids if list(ids.values()).count(ids[L]) > 1]
        bad.extend(dup)
    return ids, how, sorted(set(bad))


def build_prompt(tok, user_text, use_template, prefix=""):
    if use_template:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True) + prefix
    return user_text + prefix


def main():
    ap = argparse.ArgumentParser(
        description="Score held-out MCQ by likelihood ranking over A-J.")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--testset", default=TESTSET)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-chat-template", action="store_true",
                    help="feed the raw question instead of the chat template")
    ap.add_argument("--no-answer-prefix", action="store_true",
                    help="score at the first position instead of after the "
                         "answer preamble; reproduces the broken first version")
    ap.add_argument("--raw", action="store_true",
                    help="skip contextual calibration; reproduces the "
                         "uncalibrated run, which collapses onto one letter")
    ap.add_argument("--diagnostic", action="store_true",
                    help="20 items, reports the token mapping, writes nothing")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if not (a.diagnostic or a.run):
        sys.exit("[error] pass --diagnostic or --run")

    items, skipped = load_items(a.testset)
    print(f"[data] {len(items):,} distinct questions "
          f"({skipped} record(s) with no parseable gold letter)")
    dist = collections.Counter(x["gold"] for x in items)
    print(f"[data] gold letter distribution: {dict(sorted(dist.items()))}")
    print(f"[data] random-guess baseline: {100/len(LETTERS):.1f}%")
    if a.diagnostic:
        items = items[:20]
        print("[diagnostic] scoring 20 items only — NOT a reportable figure")

    prefix, n_pre, n_distinct = answer_prefix(items)
    if a.no_answer_prefix:
        prefix = ""
        print("[prefix] --no-answer-prefix given: scoring at position one. "
              "This reproduces\n         the broken first version and should "
              "not be reported.")
    elif prefix:
        print(f"[prefix] answer preamble derived from the gold answers: "
              f"{prefix!r}")
        print(f"[prefix] used by {n_pre:,} of {len(items):,} gold answers; "
              f"{n_distinct} distinct prefixes seen")
    else:
        print("[prefix] the gold answers carry no preamble; scoring at "
              "position one")

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"[model] {a.model}")
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    ids, how, bad = letter_token_ids(tok)
    if bad:
        print(f"[fatal] these letters have no distinct single-token spelling: "
              f"{', '.join(bad)}")
        print("[fatal] likelihood ranking over single tokens is not valid for "
              "this tokenizer.")
        print("[fatal] nothing scored, nothing written. Report this output.")
        return 1
    spellings = collections.Counter(how.values())
    print(f"[tok] letter token ids: "
          + ", ".join(f"{L}={ids[L]}" for L in LETTERS))
    print(f"[tok] spelling used: {dict(spellings)}")

    has_template = getattr(tok, "chat_template", None) is not None
    use_template = has_template and not a.no_chat_template
    print(f"[prompt] chat template present: {has_template}   "
          f"used: {use_template}")
    if not use_template:
        print("[prompt] scoring the raw question. This is recorded in the "
              "output so the thesis can state it.")

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    order = torch.tensor([ids[L] for L in LETTERS], device=model.device)

    # ── contextual calibration ──────────────────────────────────────────────
    # Three content-free prompts, averaged. A single probe is one sample of the
    # model's letter prior and is noisier than the thing it is correcting.
    calib = None
    if not a.raw:
        probes = ["", "N/A", "Answer:"]
        acc = []
        for text in probes:
            pr = build_prompt(tok, text, use_template, prefix)
            e = tok([pr], return_tensors="pt").to(model.device)
            with torch.no_grad():
                lg = model(**e).logits[:, -1, :].float()
            acc.append(torch.softmax(lg.index_select(1, order), dim=-1)[0])
        calib = torch.stack(acc).mean(0)
        calib = calib / calib.sum()
        top = int(torch.argmax(calib))
        print(f"[calib] letter prior from {len(probes)} content-free prompts: "
              + ", ".join(f"{L}={calib[i]:.3f}" for i, L in enumerate(LETTERS)))
        print(f"[calib] strongest prior: {LETTERS[top]} at "
              f"{calib[top]:.3f} against {1/len(LETTERS):.3f} for a flat prior")
        if calib[top] > 0.5:
            print("[calib] the prior is severe. Calibration is doing most of "
                  "the work here,\n        and the uncalibrated numbers should "
                  "not be reported at all.")
    else:
        print("[calib] --raw given: NO calibration. Expect letter collapse.")

    n_ok = 0
    preds = []
    for i in range(0, len(items), a.batch_size):
        batch = items[i:i + a.batch_size]
        prompts = [build_prompt(tok, x["user"], use_template, prefix)
                   for x in batch]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  truncation=True, max_length=4096).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        sub = logits.index_select(1, order)
        prob = torch.softmax(sub, dim=-1)
        if calib is not None:
            # Divide out the content-free prior, then renormalise. Division
            # rather than subtraction because these are probabilities: it is
            # the likelihood ratio of the letter given the question against
            # the letter given nothing.
            prob = prob / calib.unsqueeze(0)
            prob = prob / prob.sum(dim=-1, keepdim=True)
        top = torch.argsort(prob, dim=-1, descending=True)
        for j, x in enumerate(batch):
            rank = [LETTERS[k] for k in top[j].tolist()]
            p = rank[0]
            if p == x["gold"]:
                n_ok += 1
            margin = (prob[j, top[j][0]] - prob[j, top[j][1]]).item()
            preds.append({
                "gold": x["gold"], "pred": p, "cat": x["cat"],
                "raw": f"{rank[0]}>{rank[1]}>{rank[2]} "
                       f"p={prob[j, top[j][0]].item():.3f} d={margin:.3f}",
            })
        done = min(i + a.batch_size, len(items))
        print(f"  [eval] {done:,}/{len(items):,}  "
              f"acc so far {100*n_ok/done:.1f}%", flush=True)

    method_label = ("likelihood ranking over A-J, uncalibrated"
                    if a.raw else
                    "likelihood ranking over A-J, contextually calibrated")
    n = len(items)
    acc = n_ok / n
    print("\n" + "=" * 60)
    print(f"  method               : {method_label}")
    print(f"  correct              : {n_ok:,} / {n:,}")
    print(f"  ACCURACY             : {100*acc:.2f}%  +/- {ci95(n, acc):.2f} pp")
    print(f"  random baseline      : {100/len(LETTERS):.1f}%")
    print(f"  unparseable outputs  : 0  (zero by construction)")
    print("=" * 60)

    by = collections.defaultdict(lambda: [0, 0])
    for p in preds:
        c = str(p["cat"])
        by[c][1] += 1
        by[c][0] += int(p["pred"] == p["gold"])
    print("\n  by category (>=10 items only; smaller strata not reportable):")
    for c, (ok, tot) in sorted(by.items(), key=lambda x: -x[1][1]):
        if tot >= 10:
            print(f"    {c:<28}{ok:>5}/{tot:<5}  {100*ok/tot:5.1f}%")

    chosen = collections.Counter(p["pred"] for p in preds)
    print("\n  predicted letter distribution "
          "(a flat one means the model is guessing structurally):")
    print("    " + ", ".join(f"{L}={chosen.get(L, 0)}" for L in LETTERS))

    if a.diagnostic:
        print("\n[diagnostic] nothing written.")
        return 0

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump({"method": "likelihood_raw" if a.raw else "likelihood_calibrated",
                   "calibration_prior": (None if calib is None else
                                         {L: round(float(calib[i]), 4)
                                          for i, L in enumerate(LETTERS)}),
                   "model": a.model, "testset": a.testset,
                   "chat_template_used": bool(use_template),
                   "answer_prefix": prefix,
                   "answer_prefix_coverage": n_pre,
                   "letter_token_ids": {L: ids[L] for L in LETTERS},
                   "n_questions": n, "n_correct": n_ok,
                   "accuracy": round(acc, 4),
                   "ci95_pp": round(ci95(n, acc), 2),
                   "random_baseline": round(100 / len(LETTERS), 1),
                   "unparseable": 0,
                   "predictions": preds}, f, indent=1, ensure_ascii=False)
    print(f"\n[out] {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
