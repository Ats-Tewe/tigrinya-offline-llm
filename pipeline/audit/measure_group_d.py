#!/usr/bin/env python3
"""Measure the leak structure of Group D before splitting it.

Section 95.5 defers the Group D split until its structure has been examined,
explicitly to avoid repeating the Group A error of assuming a structure rather
than measuring it. This measures it.

The question is: what is the unit that, if split at record level, would put the
same material on both sides? For Groups A and B that was the question; for
Group C the source passage. For a translation set the candidates are the source
sentence, the target sentence, and the pair.
"""
import re
import sys
import json
import hashlib
import unicodedata
from collections import Counter, defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else "group_d_translation_pairs.jsonl"

WS = re.compile(r"\s+")
# Ethiopic punctuation plus ASCII punctuation, for the normalisation-invariant
# key. Derived from the Unicode category, never hand-typed: rule 1.
def strip_punct(s):
    return "".join(c for c in s if not unicodedata.category(c).startswith("P"))

def norm(s):
    """Whitespace-normalised, case-folded. The project's existing key style."""
    return WS.sub(" ", (s or "").strip()).lower()

def norm_hard(s):
    """Also punctuation-stripped. Catches pairs that differ only in a comma."""
    return WS.sub(" ", strip_punct(norm(s))).strip()

def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def turns(rec):
    u = a = ""
    for m in rec.get("messages") or []:
        if m.get("role") == "user" and not u:
            u = m.get("content") or ""
        elif m.get("role") == "assistant" and not a:
            a = m.get("content") or ""
    return u, a

# The user turn is an instruction wrapper plus the payload sentence. Splitting
# the instruction off matters: if every record in a template shares the same
# first line, hashing the whole user turn still separates them correctly, but
# the *payload* is what actually leaks, and that is what must be counted.
def payload(u):
    lines = [x for x in (u or "").split("\n") if x.strip()]
    if not lines:
        return ""
    # the payload is the longest line; instruction wrappers here are short
    return max(lines, key=len).strip()

rows = []
with open(PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        u, a = turns(r)
        rows.append({
            "src": payload(u), "tgt": a.strip(),
            "source": r.get("source"), "template_id": r.get("template_id"),
            "direction": r.get("direction"), "task_type": r.get("task_type"),
            "domain": r.get("domain"),
        })

n = len(rows)
print("=" * 72)
print(f"GROUP D STRUCTURE — {n:,} records")
print("=" * 72)

for field in ("source", "direction", "template_id", "task_type", "domain"):
    c = Counter(r[field] for r in rows)
    top = ", ".join(f"{k}={v:,}" for k, v in c.most_common(8))
    print(f"  {field:<12} {len(c):>3} distinct  {top}"
          + (" ..." if len(c) > 8 else ""))

print()
print("-" * 72)
print("DUPLICATION — the leak route")
print("-" * 72)


def report(label, keys):
    c = Counter(keys)
    distinct = len(c)
    dupes = {k: v for k, v in c.items() if v > 1}
    n_in_dupes = sum(dupes.values())
    print(f"  {label}")
    print(f"      {distinct:>7,} distinct over {len(keys):,} records")
    print(f"      {len(dupes):>7,} appear more than once "
          f"({n_in_dupes:,} records = {100 * n_in_dupes / len(keys):.1f}% of the group)")
    if dupes:
        mx = max(dupes.values())
        top = Counter(dupes).most_common(1)[0]
        print(f"      max repeats: {mx}")
    return c, dupes


src_c, src_d = report("source sentence (normalised)",
                      [h(norm(r["src"])) for r in rows])
print()
tgt_c, tgt_d = report("target sentence (normalised)",
                      [h(norm(r["tgt"])) for r in rows])
print()
pair_c, pair_d = report("(source, target) pair",
                        [h(norm(r["src"]) + "\x00" + norm(r["tgt"])) for r in rows])
print()
hard_c, hard_d = report("source, punctuation-stripped too",
                        [h(norm_hard(r["src"])) for r in rows])

print()
print("-" * 72)
print("WHAT A RECORD-LEVEL SPLIT WOULD LEAK")
print("-" * 72)
# Expected number of duplicate-groups straddling a 90/10 record-level split.
import math
p_test = 0.10
straddle = 0
leaked_records = 0
for k, v in src_d.items():
    p_all_train = (1 - p_test) ** v
    p_all_test = p_test ** v
    p_split = 1 - p_all_train - p_all_test
    straddle += p_split
    leaked_records += p_split * v
print(f"  Source sentences repeated across records : {len(src_d):,}")
print(f"  Expected to straddle a 10% record split  : {straddle:,.0f}")
print(f"  Expected test records whose source text")
print(f"  also appears in train                    : "
      f"{leaked_records * p_test:,.0f}")

print()
print("-" * 72)
print("DOES DUPLICATION CROSS A STRATUM BOUNDARY?")
print("-" * 72)
# If a repeated source only ever repeats WITHIN one source/template, then
# stratifying by that field plus grouping is enough. If it crosses, the group
# key must be global.
by_src = defaultdict(set)
by_tpl = defaultdict(set)
by_dir = defaultdict(set)
for r in rows:
    k = h(norm(r["src"]))
    if k in src_d:
        by_src[k].add(r["source"])
        by_tpl[k].add(r["template_id"])
        by_dir[k].add(r["direction"])
cross_src = sum(1 for v in by_src.values() if len(v) > 1)
cross_tpl = sum(1 for v in by_tpl.values() if len(v) > 1)
cross_dir = sum(1 for v in by_dir.values() if len(v) > 1)
print(f"  repeated sources spanning >1 `source`      : {cross_src:,}")
print(f"  repeated sources spanning >1 `template_id` : {cross_tpl:,}")
print(f"  repeated sources spanning >1 `direction`   : {cross_dir:,}")
print()
print("  A repeated source spanning >1 direction means the SAME sentence is")
print("  present as both en2ti input and ti2en output. Splitting by direction")
print("  alone would then put the sentence on both sides in different roles.")

print()
print("-" * 72)
print("LENGTH PROFILE (is a 'sentence' actually a sentence?)")
print("-" * 72)
for f in ("src", "tgt"):
    L = sorted(len(r[f]) for r in rows)
    W = sorted(len(r[f].split()) for r in rows)
    print(f"  {f}: chars p50={L[len(L)//2]:,} p90={L[int(len(L)*.9)]:,} "
          f"max={L[-1]:,}   words p50={W[len(W)//2]} p90={W[int(len(W)*.9)]} "
          f"max={W[-1]:,}")
n_multi = sum(1 for r in rows if len(r["src"].split()) > 60)
print(f"  source turns over 60 words: {n_multi:,} "
      f"({100*n_multi/n:.1f}%) — these are passages, not sentences")

print()
print("=" * 72)
print("VERDICT")
print("=" * 72)
share = 100 * sum(src_d.values()) / n
if share < 1:
    print(f"  Source duplication is {share:.2f}% of records. A record-level")
    print(f"  split would leak a negligible amount. Grouping is optional;")
    print(f"  a plain stratified record split is defensible.")
else:
    print(f"  {share:.1f}% of records share a source sentence with another")
    print(f"  record. Split by SOURCE-SENTENCE HASH, not by record.")
    print(f"  Stratify by `source` (and check `direction` balance after).")
