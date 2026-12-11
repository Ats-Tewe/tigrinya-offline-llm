#!/usr/bin/env python3
"""
batch_session.py — run a fixed list of questions and write a clean transcript
==============================================================================
The interactive script needs a console that can render Ethiopic. The legacy
Windows console cannot, so the session appears as boxes even though the bytes
are correct. This runs the same pipeline from a file instead: questions in,
UTF-8 transcript out, and only ASCII progress on screen.

It is also the better instrument. Start-Transcript captures what was printed;
this records per-answer wall-clock time and token counts, so the transcript
is evidence about speed as well as quality, and the same file can be run on
every machine for an exact comparison.

    python batch_session.py --questions questions.txt --out transcript8.md

QUESTIONS FILE
──────────────
One question per line, UTF-8. Blank lines and lines starting with # are
skipped. A grounded question uses the same syntax as the interactive script:

    /context <passage> END <question>

Multiple choice is detected from the options and scored rather than
generated, exactly as in run_model.py.
"""

import io
import os
import re
import sys
import time
import math
import argparse
from llama_cpp import Llama

BOT, EOT = "<start_of_turn>", "<end_of_turn>"
STOP = [EOT, BOT, "<eos>", "<|"]
SENT = re.compile(r"[^።?!\n]+[።?!\n]?")
ARTEFACT = re.compile(r"<\s*መጽሐፍ\s*ገጽ\s*\d+\s*>|ኣብ\s+ስእሊ\s+[\d.]+\s*[^።]*።?")
OPTION = re.compile(r"(?:^|\s)([A-J])[).]\s")
PREFIX = "ቅኑዕ መልሲ: "

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="sft_v1_q4km.gguf")
ap.add_argument("--questions", default="questions.txt")
ap.add_argument("--out", default="transcript.md")
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--max-tokens", type=int, default=384)
ap.add_argument("--temp", type=float, default=0.6)
ap.add_argument("--ctx", type=int, default=4096)
a = ap.parse_args()

if not os.path.exists(a.model):
    sys.exit(f"[fatal] {a.model} not found next to this script.")
if not os.path.exists(a.questions):
    sys.exit(f"[fatal] {a.questions} not found.")

threads = a.threads or min(8, os.cpu_count() or 4)
print("Loading model...")
t0 = time.perf_counter()
llm = Llama(model_path=a.model, n_ctx=a.ctx, n_threads=threads,
            n_gpu_layers=0, verbose=False)
load_s = time.perf_counter() - t0
print(f"Loaded in {load_s:.1f} s. threads={threads} ctx={a.ctx}")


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


def last_logits(toks):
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
        row = np.ctypeslib.as_array(ptr, shape=(llm.n_vocab(),)).copy()
        return None if float(row.max()) == float(row.min()) else row
    except Exception:
        return None


def score_mcq(prompt_user, letters):
    ids = {}
    for L in letters:
        t = llm.tokenize(L.encode("utf-8"), add_bos=False, special=False)
        if len(t) == 1:
            ids[L] = t[0]
    if not ids:
        return None, []
    toks = llm.tokenize((turn(prompt_user) + PREFIX).encode("utf-8"),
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
    e = {L: math.exp(v - hi) for L, v in raw.items()}
    tot = sum(e.values())
    order = sorted(((L, math.log(x / tot)) for L, x in e.items()),
                   key=lambda z: -z[1])
    return order[0][0], order


def parse_line(line):
    """Return (context, question) for one line of the questions file."""
    if not line.startswith("/context"):
        return "", line
    rest = line[len("/context"):].strip()
    if "END" in rest:
        before, after = rest.split("END", 1)
        return before.strip(), after.strip().lstrip(".").strip()
    return rest, ""


items = []
for raw in io.open(a.questions, encoding="utf-8"):
    s = raw.strip()
    if s and not s.startswith("#"):
        items.append(s)
print(f"{len(items)} question(s) to run.\n")

rows = []
for n, line in enumerate(items, 1):
    ctx_text, q = parse_line(line)
    if not q:
        print(f"  [{n}] skipped: no question after END")
        continue
    user = f"{ctx_text}\n\n{q}" if ctx_text else q
    letters = sorted(set(OPTION.findall(" " + q)))
    kind = "multiple choice" if len(letters) >= 2 else \
           ("grounded" if ctx_text else "open")
    print(f"  [{n}/{len(items)}] {kind} ... ", end="", flush=True)

    t = time.perf_counter()
    notes = []
    if len(letters) >= 2:
        pick, order = score_mcq(user, letters)
        if pick:
            answer = pick
            notes.append("scored, not generated: " +
                         "  ".join(f"{k}:{v:+.2f}" for k, v in order))
        else:
            out = llm(turn(user) + PREFIX, max_tokens=8, temperature=0.0,
                      stop=STOP, echo=False)
            answer = out["choices"][0]["text"].strip()
            notes.append("logit read unavailable; generated greedily")
        n_tok = 1
    else:
        out = llm(turn(user), max_tokens=a.max_tokens, temperature=a.temp,
                  top_p=0.9, top_k=40, repeat_penalty=1.15,
                  frequency_penalty=0.4, presence_penalty=0.2,
                  stop=STOP, echo=False)
        c = out["choices"][0]
        answer = c["text"].strip()
        n_tok = out["usage"]["completion_tokens"]
        n_art = len(ARTEFACT.findall(answer))
        if n_art:
            answer = ARTEFACT.sub("", answer).strip()
            notes.append(f"removed {n_art} training artefact(s)")
        answer, dropped = cut_loop(answer)
        if dropped:
            notes.append(f"cut {dropped} looping sentence(s)")
        if c.get("finish_reason") == "length" and not dropped:
            notes.append(f"hit the {a.max_tokens}-token limit")
    secs = time.perf_counter() - t
    rate = n_tok / secs if secs else 0.0
    print(f"{secs:.1f} s, {n_tok} tokens ({rate:.1f} tok/s)")
    rows.append(dict(n=n, kind=kind, context=ctx_text, q=q, a=answer,
                     secs=secs, tokens=n_tok, rate=rate, notes=notes))

host = os.environ.get("COMPUTERNAME", "unknown")
with io.open(a.out, "w", encoding="utf-8") as f:
    f.write(f"# Interactive session transcript\n\n")
    f.write(f"| | |\n|---|---|\n")
    f.write(f"| Host | {host} |\n")
    f.write(f"| Date | {time.strftime('%Y-%m-%d %H:%M')} |\n")
    f.write(f"| Model | {os.path.basename(a.model)} |\n")
    f.write(f"| Threads | {threads} |\n")
    f.write(f"| Context | {a.ctx} |\n")
    f.write(f"| Max tokens | {a.max_tokens} |\n")
    f.write(f"| Temperature | {a.temp} |\n")
    f.write(f"| Model load | {load_s:.1f} s |\n\n")

    gen = [r for r in rows if r["kind"] != "multiple choice"]
    if gen:
        tot = sum(r["secs"] for r in gen)
        tok = sum(r["tokens"] for r in gen)
        f.write(f"Generated answers: {len(gen)}, {tok} tokens in "
                f"{tot:.1f} s = {tok / tot:.1f} tokens per second.\n\n")

    f.write("| # | Type | Seconds | Tokens | tok/s |\n|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['n']} | {r['kind']} | {r['secs']:.1f} | "
                f"{r['tokens']} | {r['rate']:.1f} |\n")
    f.write("\n---\n\n")

    for r in rows:
        f.write(f"## {r['n']}. {r['kind'].capitalize()}\n\n")
        if r["context"]:
            f.write(f"**Passage supplied** ({len(r['context'].split())} "
                    f"words):\n\n> {r['context']}\n\n")
        f.write(f"**Question:** {r['q']}\n\n")
        f.write(f"**Answer:** {r['a']}\n\n")
        f.write(f"*{r['secs']:.1f} s, {r['tokens']} tokens, "
                f"{r['rate']:.1f} tok/s*\n\n")
        for x in r["notes"]:
            f.write(f"- {x}\n")
        if r["notes"]:
            f.write("\n")

print(f"\n-> {os.path.abspath(a.out)}")
print("Open it in Notepad or copy it back; it is UTF-8.")
