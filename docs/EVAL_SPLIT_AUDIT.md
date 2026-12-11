# Evaluation split audit — findings

Measured against the files on disk 2026-08-15, log sections 94–95. Everything
below was computed, not reasoned about; the scripts are attached so each number
can be reproduced.

---

## Summary

| Question | Answer |
|---|---|
| Does Group D need a group-level split? | Only barely — 1.2% duplication, vs 23% in Group A |
| Do the A/B/C splits leak exact duplicates? | No. Confirmed independently |
| Do they leak near-duplicates? | Group A no; Group B 6 records; Group C 8 records |
| Is the MCQ headline number at risk? | 0.47% inflation at worst — inside the ±3.3 pp CI |
| Anything that will bite later? | Yes — `run_build_ti2en` will pull Group D test pairs into training |

---

## 1. Group D structure — the measurement 95.5 deferred

100,000 records, all `en2ti`, five sources at exactly 20,000 each, five
templates.

| key | distinct | repeated | records in repeats |
|---|---:|---:|---:|
| source payload | 99,357 | 566 | 1,209 (1.21%) |
| target text | 99,143 | 788 | 1,645 (1.65%) |
| (source, target) pair | 99,421 | 535 | 1,114 (1.11%) |

**Group D is not Group A.** Group A had 5,036 of 21,503 questions repeating,
up to nine times. Group D has 566 of 99,357, and the expected damage from a
plain record-level 10% split is about **25 test records** whose source text also
appears in train — 0.25% of the test set, which would not move a corpus-level
chrF figure.

So: group by source hash because it costs nothing, but the honest statement in
the thesis is that Group D *did not need* group-level splitting on the same
evidence that Groups A and B did. Claiming otherwise overstates the finding.

Two things the measurement did change:

**412 repeated sources span more than one `template_id`.** The same English
passage appears under different instruction wrappers. Stratifying by template
without grouping would separate them. Grouping by source payload handles it,
and `source` is the safe stratification field — 0 of 566 repeats cross it.

**These are passages, not sentences.** Median source is 52 words / 327
characters; 38% exceed 60 words. Sentence-level BLEU on units this long is
dominated by length and brevity-penalty effects and is not comparable to any
published MT number, all of which are computed over sentences. **chrF is the
defensible headline for Group D**; report BLEU alongside, or not at all. This
is a property of the data rather than of the split, and it belongs in the
methods section rather than being discovered at write-up.

`split_group_d.py` is attached, matching the 73/74 conventions. It defaults
to `--test-frac 0.02`, not 0.10: chrF and BLEU are corpus statistics that
stabilise around 2,000 segments (standard WMT test sets are that size), so a
10% split would hold out 10,000 records and remove 8,000 usable training pairs
to measure nothing extra. Diagnostic run:

```
[split] records : 2,000 test / 98,000 train
[verify] source-key overlap test/train : 0
[verify] target-side overlap test/train: 14 (0.70% of test targets)
[verify] test source mix: english_news 401, gutenberg 400, open_textbooks 400,
                          openstax 400, wikipedia 399
```

---

## 2. The thing that will bite later: `run_build_ti2en`

`run_build_ti2en` in `merge_and_fix_sft.py` builds reverse-direction records
by walking Group D **tail-first** (`for r in reversed(rows)`), and it already
guards against overlap with the *front* of the file — what the en2ti merge
consumes:

```python
front_used = set()
for r in rows[: args.quota_d_per_source * 8]:
    ...
if hashlib.md5(english.encode()).hexdigest() in front_used:
    overlap += 1
```

That guard has no knowledge of a held-out split, and it only looks at the
front. Once a Group D test set exists, a later `--build-ti2en` run will take
test-side pairs out of the tail, reverse them, and put them into training. The
model would then be scored on translating English passages whose Tigrinya it
had been trained to produce, from the identical pair.

At `--ti2en-target 3000` against a 2% split, roughly 60–70 test pairs would
land in ti2en training. Small, and completely invisible — the existing
`overlap` counter would report zero, because the collision is with the test
set, not with the front.

`split_group_d.py` writes `group_d_TEST_source_hashes.json` next to the
split. The guard to add to `run_build_ti2en`, using the hash it already
computes on its own English side:

```python
# after front_used is built
held_out = set()
_ho = os.path.join(d, "group_d_TEST_source_hashes.json")
if os.path.exists(_ho):
    held_out = set(json.load(open(_ho, encoding="utf-8"))["hashes"])
    print(f"[ti2en] {len(held_out):,} held-out source hashes loaded")
else:
    print("[ti2en] WARNING: no held-out hash list found. If a Group D test "
          "split exists, this run will leak it into training in reverse.")

# in the loop, beside the existing front_used check
if hashlib.md5(english.encode()).hexdigest() in held_out:
    rejected["held_out_test_pair"] += 1
    continue
```

The `else` branch matters as much as the guard: silence when the file is
missing is how this defect returns.

---

## 3. Near-duplicate audit of the three existing splits

Sections 94.4 and 95.4 verify that no test key **equals** a train key, twice
over and independently. That is correct for what it tests. It cannot see a test
item that is the same question as a train item but differs by a character — a
comma, an Ethiopic full stop, a rephrasing. Those hash differently, pass
disjointness, and still mean the model has met the item.

I measured distance to the nearest train neighbour instead of equality, using
character 5-gram Jaccard.

### The detector was wrong first, and said everything was clean

The first version reported **zero near-duplicates in all three splits**. That
was a false all-clear: it capped retrieval by document frequency and skipped
grams above the cap, which emptied the candidate set for short items whose
grams were all common. A positive control with 30 planted leaks found 9.

This is the 90.3 pattern arriving in my own work, and the only reason it was
caught is that a zero result on three independent splits was too clean to
accept without a control. `nearcheck.py --selftest` is now part of the script
and asserts two claims separately:

- **retrieval recall** — 20 planted copies that normalise to J = 1.000 must all
  be found. Currently 20/20.
- **sensitivity floor** — measured on 300 real Group A questions, not asserted:

  | edit | Jaccard (p50) |
  |---|---:|
  | exact copy / whitespace / punctuation | 1.000 |
  | one word deleted | 0.900 |
  | one character deleted | 0.812 |

  So the 0.80 bucket is sensitive down to a single character on questions of
  Group A's length (p50 = 49 chars). Conflating these two claims is what let
  the first self-test pass while the detector missed 21 of 30 leaks.

### Results, with a working detector

| split | ≥1.00 | ≥0.95 | ≥0.90 | ≥0.80 |
|---|---:|---:|---:|---:|
| Group A (2,640 test) | 0 | 0 | 1 | 4 |
| Group C (1,293 test) | 0 | 0 | 0 | 5 |
| Group B / MCQ (1,273 test) | 0 | 0 | 4 | 6 |

**Group A: all four are false positives.** Template-generated variants that
differ in exactly the entity the question is about — "seven" vs "nine",
"Japan" vs "Germany", "21.3%" vs "14.3%". Different questions with different
answers. The Group A split is clean.

**Group B: 6 of 1,273 are real leaks.** The same MMLU-Pro question with its
**options permuted**. The stem is identical and the option *set* is identical;
only the letter assignment moves, so one copy answers `B` and the other `A`.
The question hash covers the whole user turn including option order, so the two
copies hash differently and were assigned to opposite sides.

A further 23 records (1.81%) share a stem with a train record but not the full
option set — same question, different distractors. Those are weaker leaks but
still expose the stem and the correct answer text.

**Impact on the headline: at most 0.47 pp**, well inside the ±3.3 pp
confidence interval you already computed. It does not invalidate the MCQ set.
It is worth fixing because it is cheap, and worth disclosing because "we
verified zero leakage" is a stronger claim than the evidence supports unless
option-order is part of the key.

The fix in `split_mcq_eval.py` is to build the grouping key from the stem
plus the *sorted* option set rather than the raw user turn — order-invariant by
construction. Option lines can be located structurally as `^[A-J]\)`, with no
Ethiopic matched, so standing rule 1 is not touched.

**Group C: 8 of 1,293 test records have an assistant turn appearing verbatim in
train.** Breakdown by task type: 5 `cloze`, 2 `crosslingual_explain`, 1
`title`. The mechanism differs from Group B:

- The two `crosslingual_explain` cases are **the same passage ingested twice
  under different chunk_ids** (`english_news:22292` / `english_news:21133`).
  One pair differs only in the instruction wrapper; another differs only by
  `Storm Éowyn` versus `Storm Ãowyn` — a mojibake variant of the same text
  under a second chunk_id. `chunk_id` grouping cannot see this.
- The 5 `cloze` cases are short answer fragments from adjacent chunks
  (`BBC_Tigrinya:682:cloze:20` / `:681:cloze:18`). Some are likely coincidental
  short-string collisions rather than shared passages.

95.2 checked the 1,373 `chunk_id: None` records and found 1,373 distinct
passages. That check is correct for that subset and does not test whether two
*non-null* chunk_ids denote the same text. They sometimes do.

0.62% of the Group C test set, and Group C is not the headline metric.

### One thing I checked and it was fine

The `title` record whose gold answer was site boilerplate suggested systemic
contamination. Measured: **zero** assistant turns repeat 5 or more times
anywhere in Group C's 12,926 records. It was a one-off, not a pattern.

---

## 4. On the metrics paragraph in 94.5

The reasoning there is right, and one addition follows from section 1 above:
Group D's BLEU/chrF entry should specify **chrF**, because the units are
passages. A BLEU figure computed over 52-word segments and placed next to
published MT numbers would not be comparing like with like, and a reader who
knows MT will notice.

On precision and recall for the pipeline filters — the framing is correct, and
the measurement is more tractable than it looks. The Amharic-drift filter,
Latin-token gate and Ethiopic-ratio gate all already log their rejections. A
stratified sample of ~200 rejected and ~200 accepted records, hand-labelled by
you, gives both numbers with usable confidence intervals and would be the first
quantitative statement about filter quality in the project. That is a
half-day's labelling, and it converts three unmeasured components into a
reportable table.

---

## Attached

| file | what it does |
|---|---|
| `split_group_d.py` | The Group D split. Recomputes the structure evidence on every run; writes the ti2en exclusion list |
| `measure_group_d.py` | The structure measurement on its own, for the log |
| `nearcheck.py` | Near-duplicate audit with `--selftest`. Run the self-test first; a zero result from an unvalidated detector is worthless |
| `leakroutes.py` | The two specific routes: MCQ option permutation, Group C duplicate passages |
