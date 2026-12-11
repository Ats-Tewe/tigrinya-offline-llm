import os
"""
audit_corpus_quality.py — merged-word detection for the native corpus
==============================================================================
Written to answer "are these sources too damaged to anneal on". Two earlier
versions of this test were wrong, both in the direction of a false all-clear,
and the way they were wrong is the point of the file.

ATTEMPT 1 — token length threshold. Flag Ethiopic runs over 15 characters.
Reported 0.00% for all ten sources tested, including ones with visibly merged
text in record 1. Tigrinya words are 4 characters at the median, so two merged
words land at 8-9 and sit inside the normal tail of every corpus. The threshold
was calibrated on an intuition from English.

ATTEMPT 2 — splittability. Flag any out-of-vocabulary token that splits into
two known words. Reported 0.10% on BBC, which is clean, and offered
ኣይትግበሩ -> ኣይት + ግበሩ as a merge. It is not a merge; it is one negated
imperative verb. Tigrinya is agglutinative, so nearly any inflected form
"splits", and the test was measuring morphology.

ATTEMPT 3 — what this file does. A genuine merge differs from an inflected form
in three ways that can each be measured against a reference corpus:

    1. both halves are FREQUENT STANDALONE words (a prefix like ኣይት- is not,
       so ordinary morphology fails this),
    2. the joined form is RARE (an inflected form recurs across the corpus; a
       spacing accident does not),
    3. both halves are long enough to be content words rather than affixes.

Requiring all three is strict. What survives is a FLOOR on the true merge rate,
not an estimate of it, and the control matters: BBC_Tigrinya returns exactly 0.
A source returning 0 is not proven clean; a source returning much more than BBC
has a real problem.

Ethiopic is identified by Unicode CHARACTER NAME, never by a hand-written
literal or escape — standing rule 1, and the technique Section 79.6 records as
preferred, because a name lookup cannot silently resolve to a lookalike.

Usage
-----
    python audit_corpus_quality.py <reference.jsonl>... -- <suspect.jsonl>...

With no arguments it runs the built-in comparison used for the Stage 2 audit.
"""

import io, json, unicodedata
from collections import Counter

def is_eth(c):
    try: return unicodedata.name(c).startswith("ETHIOPIC")
    except ValueError: return False
ETH_L = {chr(c) for c in list(range(0x1200,0x1400))+list(range(0x2D80,0x2E00))
         if is_eth(chr(c)) and unicodedata.category(chr(c)) == "Lo"}

def toks(t):
    out, cur = [], []
    for c in t:
        if c in ETH_L: cur.append(c)
        else:
            if cur: out.append("".join(cur)); cur = []
    if cur: out.append("".join(cur))
    return out

def load_tokens(path):
    c = Counter()
    with io.open(path, encoding="utf-8-sig") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try: r=json.loads(line)
            except json.JSONDecodeError: continue
            c.update(toks(r.get("text") or r.get("content") or ""))
    return c

B=os.environ.get("TIGRINYA_CONSOLIDATED",
    "/mnt/user-data/uploads/Amharic - Tigrigna Project/data/consolidated/ALL_TRAINING_READY/tigrinya")
ref = Counter()
for p in (f"{B}/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl",
          f"{B}/wikipedia_native/wikipedia_tigrinya_cleaned.jsonl",
          f"{B}/TGHAT/tghat_training_ready.jsonl"):
    ref.update(load_tokens(p))
VOCAB=set(ref)
MIN_HALF_FREQ=50; MIN_HALF_LEN=4; MAX_JOINED_FREQ=3

def merge_candidate(w, cnt):
    if cnt > MAX_JOINED_FREQ or w in VOCAB or len(w) < 2*MIN_HALF_LEN: return None
    best=None
    for i in range(MIN_HALF_LEN, len(w)-MIN_HALF_LEN+1):
        a,b=w[:i],w[i:]
        fa,fb=ref.get(a,0),ref.get(b,0)
        if fa>=MIN_HALF_FREQ and fb>=MIN_HALF_FREQ:
            s=min(fa,fb)
            if best is None or s>best[0]: best=(s,a,b)
    return best

FILES=[("chilot_laws",f"{B}/Chilot_Laws/chilot_laws_training_ready.jsonl"),
 ("GoodTigrignaBooks",f"{B}/GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl"),
 ("InternetArchive",f"{B}/InternetArchive_s2/InternetArchive_s2_training_ready.jsonl"),
 ("Orthodox_left",f"{B}/Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl"),
 ("Orthodox_s2",f"{B}/Orthodox_s2/Orthodox_s2_training_ready.jsonl"),
 ("-- BBC (control)",f"{B}/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl"),
 ("-- various_s2",f"{B}/various_s2/various_s2_training_ready.jsonl"),
 ("-- docx_s2",f"{B}/docx_s2/docx_s2_training_ready.jsonl")]

print(f"{'source':<20}{'tokens':>11}{'merge cand':>12}{'rate %':>9}{'x BBC':>8}")
print("-"*60)
base=None; store={}
for label,path in FILES:
    c=load_tokens(path); tot=sum(c.values())
    cands={w:(k,merge_candidate(w,k)) for w,k in c.items()}
    cands={w:v for w,v in cands.items() if v[1]}
    ntok=sum(v[0] for v in cands.values())
    rate=100*ntok/max(1,tot); store[label]=cands
    if label.startswith("-- BBC"): base=rate
    print(f"{label:<20}{tot:>11,}{ntok:>12,}{rate:>9.3f}"
          f"{(rate/base if base else 0):>8.1f}" if base else
          f"{label:<20}{tot:>11,}{ntok:>12,}{rate:>9.3f}{'':>8}")
print("\nHIGH-CONFIDENCE MERGE CANDIDATES — for your judgement, not mine:")
for label in ("GoodTigrignaBooks","Orthodox_s2","Orthodox_left","chilot_laws","InternetArchive","-- BBC (control)"):
    cs=store.get(label,{})
    top=sorted(cs.items(), key=lambda x:-x[1][1][0])[:8]
    print(f"\n  {label}  ({len(cs):,} distinct candidates)")
    for w,(k,(s,a,b)) in top:
        print(f"      {w:<22} -> {a} + {b}    (halves seen {ref[a]:,} / {ref[b]:,} times)")
