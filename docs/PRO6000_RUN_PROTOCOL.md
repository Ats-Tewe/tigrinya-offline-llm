# Pro6000 run protocol — CoT and Group E

Supersedes `GROUP_E_MEASUREMENT_PROTOCOL.md`, which was written for the 4090.
Prepared against `merge_and_fix_sft.py` and `generate_group_e.py` as on
disk 2026-08-15, log sections 93.1–93.9.

---

## 0. Order of operations

```bash
./probe_ollama.sh                 # what supervises Ollama, and with what
# install ollama.service, restart, re-probe until it passes
./run_pro6000.sh verify           # transfer + environment
./run_pro6000.sh preflight        # discovery guards, no GPU
./run_pro6000.sh scale            # how many workers this card wants
./run_pro6000.sh measure-cot-a    # CoT, two-call
./run_pro6000.sh measure-cot-b    # CoT, qa-pairs
./run_pro6000.sh measure-ge       # Group E, 100 records
./run_pro6000.sh compare
# set GE_WORKERS / COT_WORKERS / COT_SOURCE, then:
./run_pro6000.sh produce-cot
./run_pro6000.sh produce-ge
```

Everything from `scale` onward keeps its records. Nothing is a throwaway
`--diagnostic` run.

---

## 1. The daemon comes first

93.9 upgraded "the endpoint died" from inference to direct observation: the
daemon terminated on its own, while holding the model, with nothing acting
against it. Every plan below assumes it will happen again.

**`Restart=always`, not `on-failure`.** A daemon that exits cleanly on its own
returns status 0, which systemd does not consider a failure. `on-failure` would
leave it dead — the exact outcome the unit exists to prevent. `ollama.service`
also sets `StartLimitIntervalSec=0`, because the default start limit gives up
after five restarts in ten seconds and then leaves the daemon down for the rest
of a multi-day job.

### The thing that is probably already wrong

`OLLAMA_NUM_PARALLEL`, `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_FLASH_ATTENTION` and
`OLLAMA_KEEP_ALIVE` are read by `ollama serve`, **not by the client**. Both
existing runners set them like this:

```bash
export OLLAMA_NUM_PARALLEL=6      # in the shell that runs the Python script
```

That has no effect unless the same shell started the server. Under systemd it
did not. So on a systemd host the slot count has been at its default
throughout, and every KV-cache calculation in the log premised on a chosen slot
count is computing with the wrong multiplier.

This also bears on 93.5. The CPU/GPU split was attributed to `num_ctx`
defaulting to 32,768, and that fix is correct — `num_ctx` is a per-request
option and does take effect. But the accompanying "parallel slots reduced to 1"
was done by shell export, and if the server never received it, the KV cache was
still being multiplied by the server default. The context fix alone may not
have been the whole cause.

`probe_ollama.sh` reads the server process's own environment out of `/proc`,
which is the only trustworthy source. `run_pro6000.sh` then **refuses to start**
a stage whose client worker count exceeds the server's slots — surplus threads
do not error, they queue, and the run measures as though the GPU had saturated
when it had not.

Four conditions before any long run:

- [ ] an `ollama` unit exists (system or user)
- [ ] `Restart=always`
- [ ] `OLLAMA_NUM_PARALLEL` visible in the probe's section 2, ≥ your workers
- [ ] `OLLAMA_KEEP_ALIVE` long, so a 20 GB model is not reloaded per call

If you end up on the `--user` unit: it dies at logout unless
`loginctl enable-linger $USER` is set, which needs an admin once. Verify with
`loginctl show-user $USER -p Linger` before starting anything long.

---

## 2. What changed in `merge_and_fix_sft.py`

`56_merge_and_fix_sft.patch` — 7 hunks, confined to the CoT path. Prompts,
gates, thresholds and the merge logic are untouched. No Ethiopic authored.

### 2.1 Threading

`run_cot` was a serial `for` loop. Now `ThreadPoolExecutor` with
`--cot-workers` (default 6), mirroring `generate_group_e.py` so both
generation paths behave identically.

Memory is not the constraint on 96 GB: qwen3:32b at Q4 is ~20 GB and each 8k
f16 KV slot is ~2 GB, so 8 workers is ~36 GB of 96. Compute is the constraint,
and where it binds is a property of this card that I have not measured — hence
the `scale` stage rather than a recommended number.

### 2.2 Three defects found while threading it

**No fail-fast.** `58` has had one since 93.2; this path had none. A dead
daemon would run the entire eligible passage pool against a closed socket in
seconds, print an error line per passage, and then **overwrite
`cot_regenerated.jsonl` with an empty file** — the end-of-run write was
unconditional. Now: abort after 20 consecutive `ollama_error`s, counter resets
on success, records already produced stay on disk.

**Write-at-end.** Same defect as `58`. `kept` accumulated in memory and was
written once after the loop. Now each record is `write` + `flush` + `fsync`d as
produced, with `--cot-resume` to continue.

**The prefix-bucketing histogram bug is still here.** This line:

```python
"reasons": dict(Counter(r["reason"].split(":")[0] for r in rejected)),
```

is the identical defect fixed in `58` after it collapsed 7,492 distinct
messages into the single label `ollama_error` (93.2). Here every exception was
labelled `error:<message>` and bucketed to `error`. You fixed `num_ctx` in both
files but the histogram in only one — the Section 90.3 pattern, in the same
pair of files, in the same week. Infrastructure failures now keep their full
message; content rejections stay bucketed.

That one is worth a log entry on its own. The 90.3 pattern is not "guards are
sometimes wrong"; it is that a fix applied to one of two parallel
implementations is the *normal* outcome unless something forces the check.

### 2.3 Verified offline

Against a stub Ollama and a synthetic Ge'ez Group C file, in this container:

- 6 workers, 40 records, both `--cot-source` arms
- refuses to overwrite an existing output without `--cot-resume`
- resume 40 → 80 → zero duplicate passages
- daemon killed after 30 calls mid-run → aborts at exactly 20 consecutive
  failures, **14 records already durable on disk** (previously: 0, and the
  empty-file overwrite on top)
- rejection histogram shows `ollama_error:Failed to connect to Ollama`, not
  `error`
- three sequential `--cot-resume` passes at targets 20/40/60 converge to 60
  records, 60 distinct passages
- `qa-pairs` arm makes no `question` calls at all — the latency table shows
  only the `reasoning` phase, confirming the halved call count

---

## 3. The CoT arms — and the part the clock cannot decide

Two calls per record become one if the question is reused rather than
generated. `measure-cot-a` (two-call) and `measure-cot-b` (qa-pairs) each
produce 40 records.

If arm b is roughly half the wall clock at a comparable acceptance rate, that
is a free 2x on top of threading. **But do not choose on the clock.**

The two-call prompt asks explicitly for a question that *requires combining at
least two separate facts and cannot be answered by copying a single sentence*.
That property is the entire reason these are CoT records. The reused question
is an extractive QA question from Group C, written for a different purpose. If
it can be answered by copying one sentence, the reasoning call will produce
reasoning-shaped text for a question that never needed reasoning — and that
passes every automated gate in the file. Length, Ethiopic ratio, not-copied,
minimum reasoning words: all satisfied. Nothing catches it.

Every record now carries `cot_question_source`, so a mixed file stays
analysable and the eventual native-speaker audit can be stratified by arm. Pull
ten records from each and read them before setting `COT_SOURCE`. That reading
is yours; it is a few minutes and it decides whether ~1,000 records are worth
having.

---

## 4. Group E measurement

`--target 100`, not 20. `plan_counts` distributes across 25 cells:

| target | single | two_turn | three_turn | clarify | decline | empty cells |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 8 | 8 | 5 | **0** | **0** | 10 / 25 |
| 100 | 35 | 35 | 15 | 5 | 10 | 0 / 25 |
| 5000 | 1700 | 1700 | 850 | 250 | 500 | 0 / 25 |

At target 20 both behavioural formats are never generated. Those slices are why
the target is 6,000 rather than 3,000 (93.7) — the "I don't know" behaviour
that section 88 argues separates a usable offline assistant from a dangerous
one. Finding out on day three that `decline` generates at 20% acceptance is an
expensive way to learn it.

Reading the result: `wall / kept record` is pessimistic at target 100, because
each of 25 small cells overshoots by roughly one in-flight call per worker
before the executor cancels the rest. Production cells are 250–850 records
where that overhead vanishes. The unbiased figure is the per-format medians
weighted by the production mix, over the 80.6% acceptance rate from 93.3:

```
s/record = (0.34·t_single + 0.34·t_two + 0.17·t_three
            + 0.05·t_clarify + 0.10·t_decline) / 0.806
```

Both are printed. They should bracket the truth; extrapolate from the weighted
one.

---

## 5. Transfer

Windows → Pro6000, with a manifest, because a truncated JSONL loads and parses
without complaint and the CoT input has failed transfer once already.

```bash
# on Windows
python verify_transfer.py make "F:\Amharic - Tigrigna Project\data\consolidated\ALL_TRAINING_READY\tigrinya" -o corpus_manifest.json
# upload the tree and the manifest, then on the Pro6000
python verify_transfer.py check ~/tigrinya_gen/corpus -m corpus_manifest.json
```

It compares sha256, size, and — for text files — line count. A size match with
a line-count mismatch means line endings were rewritten in transit, which on
Windows → Linux is real and would silently move every record boundary. It also
flags filenames differing only in case, which the case-insensitive Windows
mount collapses on the way out (a pitfall already in your log, four times).

`run_pro6000.sh verify` runs the check, confirms
`group_c_generated_qa.jsonl` is exactly 12,926 lines, confirms `import ollama`
works, and refuses to continue if the daemon is not supervised.

Also needed on the Pro6000 before anything runs: `pip install ollama`,
`ollama pull qwen3:32b`, and the two existing Group E output files in
`sft_output/` for `--exclude-from`.

---

## 6. Still true, still outstanding

**The 4090 is now idle.** It has a verified corpus copy and no running job. The
CPU tokens-per-second benchmark does not need a GPU at all and blocks every
latency and deployment claim in the thesis; it has been outstanding for weeks
and `CPU_BENCHMARK_PROTOCOL.md` is already written. There is now no resource
contention argument against starting it today, in parallel with everything
above.

**The native-speaker reading of `generations_cpt_stage1.json`** — twelve
continuation pairs, ten minutes — still gates the headline 99.3% perplexity
result. Group E and CoT gate a dataset that has not been trained on yet. If one
thing happens this week, it should still be that.

---

## 7. What I need from you

The Pro6000 host, port and username, so the transfer and run commands in
section 5 can be written out concretely rather than left as placeholders. Note
I cannot reach either server from here — this session has no route to your
network — so these scripts are for you to run, and I read the output you paste
back.
