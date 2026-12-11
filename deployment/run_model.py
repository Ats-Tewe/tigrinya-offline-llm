#!/usr/bin/env python3
"""
run_model.py — v7, plus likelihood scoring for multiple choice
==============================================================================
v7 generates an answer. For multiple choice that is the wrong mechanism: the
model can echo the prompt instead of answering, which it did, reproducibly,
on the arithmetic question. Scoring cannot echo. When two or more options are
detected in the input, this ranks the option letters by likelihood and reports
the ranking, which is the method script 78b uses for the thesis numbers.

Generation is unchanged for everything else.

    python run_model.py
    /context <passage> END <question>     /clear   /show   quit
    --no-mcq     always generate, never score
"""

import re
import argparse
from llama_cpp import Llama

BOT, EOT = "<start_of_turn>", "<end_of_turn>"
# "<|" catches malformed special tokens that the tokenizer emits as text —
# e.g. a trailing "<|turn>" — which the exact-match stops above do not.
STOP = [EOT, BOT, "<eos>", "<|"]
SENT = re.compile(r"[^።?!\n]+[።?!\n]?")
ARTEFACT = re.compile(r"<\s*መጽሐፍ\s*ገጽ\s*\d+\s*>|ኣብ\s+ስእሊ\s+[\d.]+\s*[^።]*።?")
JUNK = re.compile(r"[A-Za-z]{4,}|[؀-ۿ]{2,}")
OPTION = re.compile(r"(?:^|\s)([A-J])[).]\s")
# The preamble every one of the 865 SFT answers opens with. Scoring happens
# immediately after it, which is where the letter actually appears.
PREFIX = "ቅኑዕ መልሲ: "

p = argparse.ArgumentParser()
p.add_argument("--model", default="sft_v1_q4km.gguf")
p.add_argument("--raw", action="store_true")
p.add_argument("--no-mcq", action="store_true")
p.add_argument("--max-tokens", type=int, default=768)
p.add_argument("--temp", type=float, default=0.6)
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()

print("Loading model...")
llm = Llama(model_path=a.model, n_ctx=8192, n_threads=a.threads,
            n_gpu_layers=0, verbose=False)
print("Model loaded.  Multiple choice is scored, not generated.")
print("  /context <passage> END <question>   /clear  /show  quit")
print("-" * 60)

context = ""


def norm(s):
    return re.sub(r"\s+", " ", s).strip().strip("።?! ").lower()


def turn(user):
    return f"{BOT}user\n{user}{EOT}\n{BOT}model\n"


def cut_loop(text):
    out, seen, parts = [], set(), SENT.findall(text)
    for s in parts:
        k = norm(s)
        if len(k) < 12:
            out.append(s)
            continue
        if k in seen:
            return "".join(out).strip(), len(parts) - len(out)
        seen.add(k)
        out.append(s)
    return text.strip(), 0


def stem(q):
    """The question without its options."""
    m = OPTION.search(q)
    return q[:m.start()] if m else q


def drop_echo(text, question, passage):
    parts = SENT.findall(text)
    if not parts:
        return text, False
    first = norm(parts[0])
    if first in (norm(question), norm(stem(question))):
        return "".join(parts[1:]).strip(), True
    if passage and len(first) > 30 and norm(passage).startswith(first[:40]):
        return "".join(parts[1:]).strip(), True
    return text, False


def letter_token_ids(letters):
    """Map each option letter to the single token that spells it.

    The preamble ends in a space, so the letter is tokenized on its own. A
    letter that does not encode to exactly one token is skipped rather than
    scored on a fragment.
    """
    ids = {}
    for L in letters:
        try:
            t = llm.tokenize(L.encode("utf-8"), add_bos=False, special=False)
        except TypeError:                     # older signature
            t = llm.tokenize(L.encode("utf-8"), add_bos=False)
        if len(t) == 1:
            ids[L] = t[0]
    return ids


def last_logits(toks):
    """The logit row for the position after the prompt, or None.

    `llm.scores` is only filled when logits_all=True, and logits_all over a
    262,144-token vocabulary at an 8,192 context would allocate about 8 GB —
    absurd for a project about running in 8 GB of RAM. So the row is read
    from the context directly. A row that is constant means the read failed;
    None is returned rather than a flat distribution, because a flat
    distribution is indistinguishable from a real one at a glance and would
    be reported as a measurement.
    """
    import numpy as np
    llm.reset()
    llm.eval(toks)

    try:
        row = np.asarray(llm.scores[len(toks) - 1], dtype=np.float32)
        if row.size and float(row.max()) != float(row.min()):
            return row
    except Exception:
        pass

    try:
        import llama_cpp
        ctx = getattr(getattr(llm, "_ctx", None), "ctx", None) or \
            getattr(llm, "ctx", None)
        if ctx is None:
            return None
        ptr = llama_cpp.llama_get_logits(ctx)
        if not ptr:
            return None
        n = llm.n_vocab()
        row = np.ctypeslib.as_array(ptr, shape=(n,)).copy()
        if float(row.max()) == float(row.min()):
            return None
        return row
    except Exception:
        return None


def score_mcq(q, letters):
    """Rank the option letters by the model's probability of each.

    Returns (letter, ordering) on success, or (None, []) so the caller can
    fall back to generating an answer. It never returns a uniform ranking.
    """
    import math
    ids = letter_token_ids(letters)
    if not ids:
        return None, []
    user = f"{context}\n\n{q}" if context else q
    toks = llm.tokenize((turn(user) + PREFIX).encode("utf-8"),
                        add_bos=True, special=True)
    if len(toks) >= llm.n_ctx():
        return None, []
    row = last_logits(toks)
    if row is None:
        return None, []
    raw = {L: float(row[i]) for L, i in ids.items()}
    if max(raw.values()) == min(raw.values()):
        return None, []
    hi = max(raw.values())
    exp = {L: math.exp(v - hi) for L, v in raw.items()}
    tot = sum(exp.values())
    # log-probability within the option set, so the numbers are comparable
    order = sorted(((L, math.log(e / tot)) for L, e in exp.items()),
                   key=lambda x: -x[1])
    return order[0][0], order


def greedy_letter(q, letters):
    """Fall back to generating the answer and reading the letter out of it."""
    user = f"{context}\n\n{q}" if context else q
    out = llm(turn(user) + PREFIX, max_tokens=8, temperature=0.0,
              stop=STOP, echo=False)
    text = out["choices"][0]["text"]
    m = re.search(r"\b([A-J])\b", text.upper())
    return (m.group(1) if m and m.group(1) in letters else None), text.strip()


def generate(q):
    user = f"{context}\n\n{q}" if context else q
    out = llm(turn(user), max_tokens=a.max_tokens, temperature=a.temp,
              top_p=0.9, top_k=40, repeat_penalty=1.15,
              frequency_penalty=0.4, presence_penalty=0.2,
              stop=STOP, echo=False)
    c = out["choices"][0]
    return c["text"].strip(), c.get("finish_reason")


def read_block():
    print("Paste the passage. Finish with a line containing only END.")
    lines = []
    while True:
        try:
            ln = input()
        except (EOFError, KeyboardInterrupt):
            break
        if ln.strip() == "END":
            break
        lines.append(ln)
    return "\n".join(lines).strip()


while True:
    try:
        line = input("You: ").strip()
        if not line:
            continue
        if line.lower() in ("quit", "exit", "ወጣ"):
            break
        if line == "/clear":
            context = ""
            print("  [passage cleared]\n")
            continue
        if line == "/show":
            print(f"  {context or '(no passage set)'}\n")
            continue

        q = line
        if line.startswith("/context"):
            rest = line[len("/context"):].strip()
            if not rest:
                context = read_block()
                q = input("Question: ").strip()
            elif "END" in rest:
                before, after = rest.split("END", 1)
                context, q = before.strip(), after.strip().lstrip(".").strip()
            else:
                context = rest
                q = input("Question: ").strip()
            n = len(context.split())
            print(f"  [passage set: {n} words, ~{int(n * 3.623)} tokens]")
            bad = JUNK.findall(context)
            if bad:
                print(f"  [warning: non-Ethiopic fragments in the passage: "
                      f"{', '.join(sorted(set(bad))[:4])}]")
            if not q:
                print()
                continue

        letters = sorted(set(OPTION.findall(" " + q)))
        if len(letters) >= 2 and not a.no_mcq:
            pick, order = score_mcq(q, letters)
            if pick is None:
                pick, shown = greedy_letter(q, letters)
                if pick:
                    print(f"Assistant: {pick}")
                    print("  [generated greedily, not scored: the logit row "
                          "could not be read on this build, so no margin over "
                          "the alternatives is available]")
                else:
                    print(f"Assistant: {shown or '(no letter produced)'}")
                    print("  [no option letter found in the output]")
                print()
                continue
            rank = "  ".join(f"{k}:{v:+.2f}" for k, v in order)
            print(f"Assistant: {pick}")
            print(f"  [scored, not generated. {rank}]")
            if len(order) > 1 and abs(order[0][1] - order[1][1]) < 0.5:
                print("  [close call: the top two are within 0.5 logprob]")
            print()
            continue

        text, reason = generate(q)
        notes = []
        if not a.raw:
            text, echoed = drop_echo(text, q, context)
            if echoed:
                notes.append("removed an opening restatement")
            n_art = len(ARTEFACT.findall(text))
            if n_art:
                text = ARTEFACT.sub("", text).strip()
                notes.append(f"removed {n_art} training artefact(s)")
            text, dropped = cut_loop(text)
            if dropped:
                notes.append(f"cut {dropped} looping sentence(s)")
            if reason == "length" and not dropped:
                notes.append(f"hit the {a.max_tokens}-token limit")
        if not text:
            notes.append("the model produced only a restatement — it has no "
                         "answer for this question")
        if context:
            notes.append("answered with a passage in context")
        print("Assistant:", text if text else "(no answer)")
        for x in notes:
            print(f"  [{x}]")
        print()
    except (KeyboardInterrupt, EOFError):
        break
    except Exception as e:
        print(f"\nError: {e}\n")
print("\nGoodbye!")
