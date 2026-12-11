# Group E on the 4090 — audit findings and measurement protocol

Prepared against `generate_group_e.py` as of 2026-08-14, log section 93.

---

## 1. Three defects found before writing the runner

These are ordered by what they cost if left alone. None of them produces an
error message, which is why they are listed before any throughput number.

### 1.1 Nothing is written to disk until the run ends

`run()` accumulates every kept record in a Python list and writes the output
file once, after the plan loop completes:

```python
    if not args.diagnostic:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
```

At the 5,000-record target on a 24 GB card that is a multi-day process holding
its entire output in memory and nothing on disk. An OOM kill, a dropped SSH
session, a reboot, or a `Ctrl-C` at hour 100 loses all of it. There is no
partial output and no way to resume.

The fail-fast path made this strictly worse: it called `sys.exit()` from inside
the loop, which skips the write entirely. So the one code path that *knows* the
run has failed was also the one guaranteed to discard everything produced
before the failure.

### 1.2 The fail-fast guard cannot catch the failure it was written for

```python
    if (len(rejected) >= FAILFAST_AFTER
            and not kept                                 # <-- here
            and all(str(x["reason"]).startswith("ollama_error")
                    for x in rejected[:FAILFAST_AFTER])):
```

`not kept` restricts the guard to cold starts — it can only fire if the run has
never produced a single record. Both historical Group E runs kept records first
and died afterwards:

| | kept before death | unreachable-endpoint rejections |
|---|---:|---:|
| run 1 | 367 | 6,696 |
| run 2 | 602 | 13,600 |

Neither would have tripped this guard. Nor would the 7,492-rejection diagnostic
in 93.2, had it produced even one record before the client import failed.

It also inspects `rejected[:FAILFAST_AFTER]` — the *first* twenty rejections
ever recorded — rather than the most recent twenty, so once a run accumulates
any non-infrastructure rejection in its opening slice, the `all(...)` can never
be true again for the rest of the run.

This is the pattern documented in section 90.3: the guard implemented wrong in
exactly the way that permits the failure it exists to prevent. Four of five
were caught by measurement rather than review, and this one was not caught by
either.

### 1.3 `OLLAMA_NUM_PARALLEL` is a server variable, and the runner exports it as a client variable

`run_generation_4090.sh` and `run_group_e_pro6000.sh` both contain:

```bash
export OLLAMA_NUM_PARALLEL=1
```

Ollama reads this in `ollama serve`, not in the client. Exporting it in the
shell that runs the Python script has no effect unless that same shell started
the server. On a normal Linux install Ollama runs under systemd and never sees
it.

This bears directly on 93.5. The CPU/GPU split was attributed to `num_ctx`
defaulting to 32,768, and the fix sets `num_ctx` explicitly — that part is
correct, because `num_ctx` is a per-request option and does take effect. But
the accompanying "parallel slots reduced to 1" was done by shell export. If the
server never received it, the slot count is still the server default and the KV
cache is still being multiplied by it. **The context fix alone may not be
sufficient, and the 93.5 arithmetic assumes a slot count that may not be in
force.**

Verify it directly rather than trusting the export — this is the first thing
`preflight` does:

```bash
pid=$(pgrep -f "ollama serve" | head -1)
tr '\0' '\n' < /proc/$pid/environ | grep OLLAMA_
```

If nothing prints, every `OLLAMA_*` setting is at its built-in default. Under
systemd, to actually set it:

```bash
sudo systemctl edit ollama       # [Service] / Environment="OLLAMA_NUM_PARALLEL=1"
sudo systemctl restart ollama
```

---

## 2. What the patch changes

`58_generate_group_e.patch` — 12 hunks, no behavioural change to prompts,
filters, gates, or the plan. Every Ethiopic string still comes from the corpus
or from script 55; nothing was authored here.

| Change | Why |
|---|---|
| `Appender` class; each kept and rejected record `write` + `flush` + `fsync`d immediately | 1.1. fsync per record is free at a one-record-per-minute cadence |
| `--resume`: scans an existing `--out`, excludes its passages, subtracts its per-cell counts from the plan | Resume must be per-cell, not per-total, or a partial run's format mix is silently distorted on continuation |
| Existing `--out` without `--resume` is refused | Appending blindly to a file of unknown provenance is how two runs become indistinguishable |
| Fail-fast counts *consecutive* infra failures, resets on success, no `not kept` condition | 1.2 |
| Abort now sets an event and unwinds cleanly instead of `sys.exit` mid-loop | So the abort path does not discard the run's output |
| `--request-timeout` (default 900s) via a shared `ollama.Client` | A hung socket parked a worker forever; at `--workers 1` that stalls the run with no error, indistinguishable from slow |
| Per-job RNG seed from `int(passage_md5[:8], 16)` instead of `hash(key)` | `hash()` on `str` is randomised per process unless `PYTHONHASHSEED` is pinned, so `--seed` did not actually make a run reproducible |
| Per-format latency table, marginal rate, and wall-clock projection in the summary | The number that decides two days versus six was being computed and discarded |

### Verified offline before it touches the 4090

Against a stub Ollama and a synthetic Ge'ez corpus, in this container:

- target 100 reproduces the production mix exactly — single 35, two_turn 35, three_turn 15, clarify 5, decline 10, zero empty cells
- both discovery guards fire: `gutenberg_tigrinya.jsonl` skipped in favour of its `_FILTERED` sibling, `*_rejected.jsonl` refused
- endpoint killed after 40 successful calls → aborts after exactly 20 consecutive failures, **34 records already durable on disk** (previously: 0)
- `--resume` on that aborted file → 34 carried + 167 new = 201, **zero duplicate passages** across the boundary
- five sequential chunks of 40 produce the same 201 records and the same format mix as one target-200 run
- `--diagnostic --dry-prompt` makes no Ollama call and creates no file

---

## 3. Measurement protocol

### Why not `--diagnostic --target 20`

Two problems with the command in the handoff.

`--diagnostic` discards every record. At 60–100s each, a 20-record diagnostic
throws away half an hour of 4090 time for a number that `--run` produces for
free while keeping the records.

And `plan_counts(20)` does not exercise the job:

| target | single | two_turn | three_turn | clarify | decline | empty cells |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8 | 8 | 5 | **0** | **0** | 10 / 25 |
| 60 | 20 | 20 | 10 | 3 | 7 | 2 / 25 |
| 100 | 35 | 35 | 15 | 5 | 10 | 0 / 25 |
| 5000 | 1700 | 1700 | 850 | 250 | 500 | 0 / 25 |

At target 20 **both behavioural formats are never generated at all**. Those two
slices are the reason the target is 6,000 rather than 3,000 (93.7) — they are
the "I don't know" behaviour that section 88 argues is the difference between a
usable offline assistant and a dangerous one. Discovering on day four that
`decline` generates at 20% acceptance would be an expensive way to find out.

The mix is also wrong: target 20 is 24% three_turn against a production 17%,
weighting the average toward the 2,560-token format by about 8%.

### The three commands

```bash
cd ~/tigrinya_gen
./run_group_e_4090.sh preflight     # seconds, no GPU
tmux new -s ge
./run_group_e_4090.sh measure-a     # ~2-3h, 1 worker, f16 KV
./run_group_e_4090.sh measure-b     # ~1-2h, 2 workers, q8_0 KV  (see below)
./run_group_e_4090.sh compare
```

`preflight` fails loudly on the three things that have actually gone wrong
before: the missing `ollama` Python package (93.2), a corpus pool that matches
nothing, and the raw/`_FILTERED` duplicate (93.1). It also prints the server's
real environment, per 1.3.

Both measurement arms use `--run`, so their ~200 records are kept and count
toward the 5,000. Arm b excludes arm a's passages, and `produce` excludes both.

### The second arm, and why it exists

The handoff frames the choice as: accept 5–6 days on `qwen3:32b`, cut the
target, or switch to `qwen3:14b` and take the generator confound. There is a
fourth option that has not been tested — keep `qwen3:32b` and buy concurrency
by quantising the KV cache rather than the weights.

| configuration | weights | KV cache | total | 24 GB? |
|---|---:|---:|---:|:--:|
| f16 KV, 8192 ctx, 1 slot | 20.0 GB | 2.0 GB | 22.0 GB | fits |
| f16 KV, 8192 ctx, 2 slots | 20.0 GB | 4.1 GB | 24.1 GB | no |
| q8_0 KV, 8192 ctx, 2 slots | 20.0 GB | 2.1 GB | 22.1 GB | should fit |

**These are arithmetic, not measurements** — derived from qwen3-32b's 64
layers × 8 KV heads × 128 head dim, which I have not verified against the model
you have pulled. That is exactly why arm b is a measured arm and not a
recommendation. If it holds 100% GPU, the wall clock roughly halves and the
14b question goes away with no confound. If it splits to CPU, you have measured
that, and arm a's number stands.

Arm b requires the **server** to be restarted with:

```
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
OLLAMA_NUM_PARALLEL=2
```

Set as client-shell exports these do nothing (1.3). Confirm via `/proc` before
believing the arm's result — an unconfigured arm b returns a plausible number
that measures two client threads contending for one server slot.

### Placement, checked continuously

A single `ollama ps` at the start does not cover a multi-hour run: a model that
loads resident can still be evicted and reloaded split. The runner starts a
watchdog that samples `ollama ps` and `nvidia-smi` every 10 minutes into
`logs/group_e_measure_*_placement.log`, and `compare` counts the samples that
show a CPU split. **Any sample showing CPU invalidates that arm's timing.**

### Reading the result

The summary now prints, per arm:

```
  wall clock        : 148.3 min (1 worker(s), num_ctx 8192, qwen3:32b)
  wall / kept record: 88.9s
  successful calls  : 137  median 71.2s  mean 74.8s  max 190.1s
  format           n   median s  budget tok
  single          48       41.3         768
  two_turn        49       78.0        1536
  three_turn      21      126.4        2560
  ...
  projected 5,000 more records: 123.5h (5.1 days) at this rate
```

Use **both** figures, because each is biased in a known direction.

`wall / kept record` is pessimistic at target 100. The plan has 25 cells of
3–14 records each, and each cell overshoots its quota by roughly one in-flight
call per worker before the executor can cancel the remainder. Measured against
the stub at one worker this was about one wasted call per cell — call it
10–25% inflation. Production cells are 250–850 records, where the same fixed
overhead is negligible.

The unbiased figure comes from the per-format medians, weighted by the
production mix and divided by the corrected acceptance rate from 93.3:

```
s/record = (0.34·t_single + 0.34·t_two + 0.17·t_three
            + 0.05·t_clarify + 0.10·t_decline) / 0.806
```

The two should bracket the truth. Extrapolate 5,000 from the weighted figure.

### The decision, once you have numbers

- Arm b held 100% GPU on every sample and is materially faster → use it.
  `PROD_WORKERS=2`, server at `q8_0`. No generator change, no confound.
- Arm b split to CPU at any sample → discard it, use arm a.
- Only if arm a alone projects past what you can afford does `qwen3:14b` come
  into it. One thing the handoff understates: `generated_by` is written on
  every record, so a mixed generator is a **labelled covariate**, not a hidden
  confound — you can report acceptance rate by generator and stratify the
  native-speaker audit by it, which partly answers the "blind generator
  comparison" item already on your outstanding list. It is still worse than not
  mixing. It is not unrecoverable.

---

## 4. Production

```bash
PROD_WORKERS=1 ./run_group_e_4090.sh produce      # or 2, per the decision
```

Writes `out/group_e_conversational_run3.jsonl` in resumable chunks of 500.
Every record is durable the moment it is produced; the chunk loop exists so a
stall aborts and restarts a bounded amount of work automatically rather than
waiting for someone to notice. Six consecutive chunks with no progress stops
the loop and says so — it does not retry forever.

Killed at any point, re-running the same command continues from the record
count on disk.

---

## 5. Two things this does not address

**The CPU tokens-per-second benchmark.** Still outstanding, still blocking
every latency and deployment claim in the thesis, and still does not need a
server. `CPU_BENCHMARK_PROTOCOL.md` is already written. Group E generation
occupies the 4090 for days during which that benchmark could run in parallel on
any 16 GB machine — they do not compete for anything.

**Native-speaker reading of `generations_cpt_stage1.json`.** Twelve
continuation pairs, ten minutes, and the 99.3% perplexity reduction is not
defensible without it. It gates a headline result; Group E gates a dataset that
is not yet trained on. If only one of the two happens this week it should be
this one.
