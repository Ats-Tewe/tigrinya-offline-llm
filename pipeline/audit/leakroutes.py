#!/usr/bin/env python3
"""Two leak routes the exact-key splits do not cover. Measured, not asserted.

ROUTE 1 — MCQ options in a different order.
The question hash normalises the whole user turn, which contains the options in
their presented order. The same MMLU-Pro question with its options permuted
hashes differently, so the two copies can be assigned to opposite sides. The
stem is identical and the option TEXTS are identical; only the letters move.
A model trained on one has seen the question and the correct option's text.

ROUTE 2 — the same Group C passage under two chunk_ids.
chunk_id is the grouping key for Group C. If one source passage was ingested
twice and received two chunk_ids, grouping by chunk_id separates them. Section
95.2 checked the 1,373 chunk_id=None records and found 1,373 distinct passages,
which is correct for that subset — it does not test whether two NON-None
chunk_ids denote the same text.

Structure is derived programmatically (option lines are matched as ^[A-J]\\)),
never by matching hand-written Ethiopic. Standing rule 1.
"""
import re
import sys
import json
import hashlib
import unicodedata
from collections import defaultdict, Counter

WS = re.compile(r"\s+")
OPT = re.compile(r"^\s*([A-J])\)\s*(.+?)\s*$")


def norm(s):
    s = unicodedata.normalize("NFC", s or "")
    s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    return WS.sub(" ", s.strip()).lower()


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def turns(r):
    u = a = ""
    for m in r.get("messages") or []:
        if m.get("role") == "user" and not u:
            u = m.get("content") or ""
        elif m.get("role") == "assistant" and not a:
            a = m.get("content") or ""
    return u, a


def load(paths):
    out = []
    for p in paths:
        try:
            f = open(p, encoding="utf-8")
        except OSError:
            continue
        with f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    u, a = turns(r)
                    out.append((u, a, r))
    return out


def split_mcq(u):
    """(stem, frozenset of option texts). Options located by ^[A-J]) shape."""
    lines = u.split("\n")
    first = None
    opts = []
    for i, ln in enumerate(lines):
        m = OPT.match(ln)
        if m:
            if first is None:
                first = i
            opts.append(norm(m.group(2)))
    stem = "\n".join(lines[:first]) if first is not None else u
    return norm(stem), frozenset(opts)


E = sys.argv[1] + "/data/eval"
print("=" * 74)
print("ROUTE 1 — MCQ: same question, options permuted")
print("=" * 74)
test = load([f"{E}/mcq_split/mcq_test_heldout.jsonl"])
train = load([f"{E}/mcq_split/group_b_synthetic_existing_TRAIN.jsonl",
              f"{E}/mcq_split/group_b_with_explanations_TRAIN.jsonl",
              f"{E}/mcq_split/group_b_with_explanations_run3_TRAIN.jsonl"])
print(f"  test {len(test):,} records, train {len(train):,} records")

tr_stem = defaultdict(list)
tr_opts = defaultdict(list)
tr_full = set()
for u, a, r in train:
    s, o = split_mcq(u)
    tr_stem[h(s)].append((u, a))
    if o:
        tr_opts[h(s + "|" + "\x00".join(sorted(o)))].append((u, a))
    tr_full.add(h(norm(u)))

n_full = n_stem = n_stem_opts = 0
examples = []
for u, a, r in test:
    s, o = split_mcq(u)
    if h(norm(u)) in tr_full:
        n_full += 1
    if h(s) in tr_stem:
        n_stem += 1
        if o and h(s + "|" + "\x00".join(sorted(o))) in tr_opts:
            n_stem_opts += 1
            if len(examples) < 3:
                tu, ta = tr_opts[h(s + "|" + "\x00".join(sorted(o)))][0]
                examples.append((u, a, tu, ta))

n = len(test)
print()
print(f"  whole user turn identical to a train record : {n_full:>5,}  "
      f"({100*n_full/n:.2f}%)   <- what the split already guarantees is 0")
print(f"  STEM identical to a train record            : {n_stem:>5,}  "
      f"({100*n_stem/n:.2f}%)")
print(f"  STEM *and* option SET identical             : {n_stem_opts:>5,}  "
      f"({100*n_stem_opts/n:.2f}%)  <- same question, letters moved")
for u, a, tu, ta in examples:
    print(f"\n  --- example ---")
    print(f"      TEST  answer line : {a.splitlines()[0][:60]!r}")
    print(f"      TRAIN answer line : {ta.splitlines()[0][:60]!r}")
    print(f"      option sets equal : {split_mcq(u)[1] == split_mcq(tu)[1]}")

print()
print("=" * 74)
print("ROUTE 2 — Group C: one passage, two chunk_ids")
print("=" * 74)
ctest = load([f"{E}/qa_split/group_c_generated_qa_TEST.jsonl"])
ctrain = load([f"{E}/qa_split/group_c_generated_qa_TRAIN.jsonl"])
print(f"  test {len(ctest):,} records, train {len(ctrain):,} records")

# The assistant turn of a crosslingual_explain / translation record IS the
# passage rendered in Tigrinya. An identical answer across the split means the
# same underlying text sits on both sides regardless of chunk_id.
tr_ans = defaultdict(list)
tr_chunk = set()
for u, a, r in ctrain:
    if a.strip():
        tr_ans[h(norm(a))].append(r)
    if r.get("chunk_id"):
        tr_chunk.add(r["chunk_id"])

hits = Counter()
shown = 0
for u, a, r in ctest:
    if a.strip() and h(norm(a)) in tr_ans:
        hits[r.get("task_type")] += 1
        if shown < 4:
            other = tr_ans[h(norm(a))][0]
            print(f"\n  --- identical ANSWER across the split ---")
            print(f"      test  chunk_id={r.get('chunk_id')!r} task={r.get('task_type')!r}")
            print(f"      train chunk_id={other.get('chunk_id')!r} task={other.get('task_type')!r}")
            print(f"      answer[:90]: {a[:90]!r}")
            shown += 1
tot = sum(hits.values())
print()
print(f"  test records whose assistant turn appears verbatim in train: "
      f"{tot:,} ({100*tot/max(1,len(ctest)):.2f}% of the Group C test set)")
if hits:
    print(f"  by task_type: {dict(hits)}")
print(f"  chunk_id overlap across the split (should be 0): "
      f"{len({r.get('chunk_id') for _,_,r in ctest if r.get('chunk_id')} & tr_chunk)}")
