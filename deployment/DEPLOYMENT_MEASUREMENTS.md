# Deployment measurements — three hosts

Complete record of the CPU deployment experiments run 5 September 2026.
Everything needed to write Section 5.9 is here. Nothing in this file is
estimated; every number traces to a JSON result file named in Section 8.

---

## 1. What was measured, and how

The quantised model was run on three machines spanning the range a Tigrinya
user is likely to own: a 32 GB workstation-class laptop, a 16 GB thin
ultrabook, and an 8 GB nine-year-old business laptop. The same model file,
the same script and the same context length were used on all three, so the
comparison isolates hardware.

| | |
|---|---|
| Model file | `sft_v1_q4km.gguf`, 4.94 GB, Q4_K_M, 5.67 bits per weight |
| Harness | `bench_ram.py` via `llama-cpp-python` 0.3.35, CPU only (`n_gpu_layers=0`) |
| `llama.cpp` | commit `0190529ec450659b541ff608449401e68c27d098` |
| Context | 4,096 tokens (2,048 on the 8 GB host — see §4) |
| Prefill probe | 512-token Tigrinya prompt, tokenised by the model itself |
| Generation probe | 128 tokens |
| Repeats | 3 or 5 per configuration; median reported |
| Real-answer probe | one Tigrinya question, generated end to end, wall-clock timed |

Measurement decisions worth recording, because each rules out a specific way
of being wrong:

- **Throughput is a median, not a mean**, and every individual run is kept in
  the result files. The first run of every configuration is consistently the
  outlier (cold page cache, unsettled turbo), so a mean would be dragged by
  a warm-up artefact.
- **Paging is decided by peak working set, not page-fault count.** The 32 GB
  host recorded 1,378,052 page faults and did not page: fault counts include
  soft faults on first touch of memory-mapped pages. Had fault count been the
  test, every machine would have been reported as paging.
- **Failed memory reads report failure, not zero.** An earlier version of the
  harness ignored the return value of `GetProcessMemoryInfo`; a failed call
  left a zeroed struct that was written out as though measured, and the
  paging test then evaluated to `false` on those zeros. That run was
  discarded. The current harness raises on a failed read.
- **The GPU was never used.** The 32 GB host has an RTX 4060; `n_gpu_layers`
  is 0 throughout. The figures are CPU-only.

---

## 2. The three hosts

| | 32 GB host | 16 GB host | 8 GB host |
|---|---|---|---|
| Processor | Intel i5-13420H | Intel i5-1335U | Intel i7-7600U |
| Class | 45 W H-series | 15 W U-series | 15 W, 7th generation (2017) |
| Cores | 8 physical, 12 logical | 10 physical, 12 logical | 2 physical, 2 logical |
| Installed memory | 31.7 GB | 15.6 GB | 7.8 GB |
| Free before load | 16.6 GB | 8.9 GB | 3.2 GB |
| Graphics | RTX 4060 (unused) + UHD | Iris Xe | HD Graphics 620 |
| OS | Windows 10 | Windows 10 | Windows 10 |
| Power | mains | mains, High Performance | mains |

---

## 3. Headline results

All at 4,096 context except the 8 GB host, and 8 threads except where noted.

| | 32 GB | 16 GB | 8 GB |
|---|---|---|---|
| Model load | 2.5 s | 2.4 s | 18.2 s |
| Prefill | 57.5 tok/s | 17.8 tok/s | 12.4 tok/s |
| Generation | **14.0 tok/s** | **4.4 tok/s** | **4.2 tok/s** |
| Peak resident | 5.14 GB | 5.14 GB | 3.92 GB |
| Lowest free memory | 11.34 GB | 3.76 GB | 0.21 GB |
| Paged to disk | no | no | **yes** |
| Page faults | 1,378,052 | — | 1,556,185 |
| Real answer | 15.5 s / 213 tok | 35.7 s / 148 tok | 59.5 s / 213 tok |
| Real-answer rate | 13.7 tok/s | 4.1 tok/s | 3.6 tok/s |
| 150-word Tigrinya answer | 38.8 s | 123.4 s | 129.3 s |

The 150-word figure is 543 tokens divided by the generation rate; 543 comes
from the measured fertility of 3.623 tokens per Tigrinya word (Section 4.2).

### The memory envelope

**Peak resident memory is 5.14 GB on both hosts that did not page** —
identical to two decimal places on different processors, different memory
configurations and different context conditions. This is the model's true
working-set requirement: the 4.94 GB file plus roughly 200 MB of key-value
cache and runtime.

That number is what makes the 8 GB result interpretable. There, peak resident
was 3.92 GB — the machine never held the whole model, faulting the remainder
from the model file continuously.

---

## 4. The 8 GB host in detail

This is the most informative of the three, because it is the only one that
fails to hold the model.

- Run at 2,048 context rather than 4,096, chosen in advance for headroom.
- Free memory with all applications closed was 3.2 GB of 7.8 GB installed —
  the normal idle state of that machine, not a contended one. The harness
  refuses to start below model size + 1 GB; this run used `--allow-tight`
  deliberately and the result file records `"allow_tight": true`.
- Peak resident 3.92 GB against a 4.94 GB model, 1,556,185 page faults, free
  memory falling to 0.21 GB.
- Because `llama.cpp` memory-maps the GGUF, most of that traffic is
  re-reading clean pages from the model file rather than pagefile
  thrashing. That is why throughput degrades to 4.2 tok/s rather than
  collapsing.

**Statement for the thesis:** the model runs on an 8 GB machine, and it runs
by paging. A 150-word Tigrinya answer takes about two minutes.

**Caveat that must accompany it:** the drop from 14.0 to 4.2 tok/s cannot be
attributed to paging alone. The 8 GB host is a 2-core 2017 processor against
an 8-core 2023 one. Memory pressure and a four-fold core deficit are
confounded in this comparison and this experiment cannot separate them. The
16 GB host is what partially separates them — see below.

---

## 5. Thread count on a hybrid processor

The 16 GB host has 2 performance cores and 8 efficiency cores. `llama.cpp`
synchronises threads at each layer, so the slowest thread paces the layer,
and spreading threads onto efficiency cores should cost throughput. Tested
directly:

| Threads | Repeats | Median gen | Individual runs |
|---|---|---|---|
| 2 | 3 | 4.8 | 3.5, 4.8, 4.9 |
| 4 | 3 | 5.3 | 5.3, 4.8, 5.3 |
| 4 | 5 | **4.8** | 4.2, 4.7, 4.8, 5.1, 4.9 |
| 8 | 5 | **4.4** | 3.3, 4.4, 4.4, 4.6, 4.5 |

Comparing the two five-repeat runs, which is the only fair comparison:
4 threads gives 4.8 tok/s against 4.4 at 8 threads, about 9% faster.
Discarding the warm-up run from each, the ranges do not overlap at all —
4.7–5.1 against 4.4–4.6.

**Finding:** on a hybrid processor, matching thread count to performance
cores rather than logical processors gives a modest but reproducible gain.
The effect is around 9%, not the 20% the three-repeat runs first suggested;
the larger figure came from a comparison in which one set happened to have no
slow first run.

**Deployment note:** set threads to the performance-core count. It is free
and it never hurts.

### Power state

Checked, because it would otherwise confound the 16 GB figures. The first
16 GB run was on battery (`PowerOnline = False`). Re-running on mains with the
High Performance scheme gave 4.4 tok/s against 5.2 on battery — no
improvement, so power state is not the explanation for this machine's
throughput. The 5.2 was a favourable three-sample median; the five-sample
figure of 4.4 is the honest one.

### Why a 12-thread laptop loses to an 8-core one

4.4 against 14.0 tok/s, a factor of 3.2, despite the same logical processor
count. Two causes, neither of which this experiment fully separates: the
i5-1335U has 2 performance cores against the i5-13420H's 4, and it is a 15 W
part against a 45 W one. The thread sweep above establishes that core type
matters here; it does not quantify how much of the 3.2× is core count and how
much is sustained power.

---

## 6. Determinism across hosts

The three benchmark runs at 3 repeats produced **byte-identical** Tigrinya
answers on all three machines, 213 tokens each. The interactive transcripts on
the 16 GB and 32 GB hosts likewise match exactly, exchange for exchange.

Mechanism: `llama-cpp-python` seeds its sampler once at model load, and
quantised CPU inference is deterministic. Identical weights, prompt, sampling
parameters and call sequence therefore give an identical token sequence
regardless of processor.

The control that confirms it: the five-repeat runs produced a *different*
answer (148 tokens) on the same machines. Five repeats advance the sampler's
RNG two generations further than three before the real-answer probe, so the
state at that call differs. Output changes when the call sequence changes and
not otherwise — which is what a fixed seed predicts, and which rules out the
answers being fixed strings.

**Statement for the thesis:** the same GGUF file produces byte-identical
output on three different processors under an identical call sequence.

---

## 7. Interactive transcripts

Captured on the 16 GB and 32 GB hosts with `run_model.py --max-tokens 512`.
Identical prompts in identical order; the answers are identical, only the
timing differs. **Not yet captured on the 8 GB host — see Section 9.**

### Exchange 1 — multiple choice, scored rather than generated

> **Q** ተኽልታት መግቦም ብምንታይ የዳልዉ?  A) ብምስትንፋስ  B) ብፎቶሲንተሲስ  C) ብምድቃስ  D) ብምንቅስቓስ
> *(How do plants prepare their food? A) respiration B) photosynthesis C) sleeping D) movement)*
>
> **A** B  — `[scored: B:-0.00  A:-15.98  C:-18.75  D:-21.12]`

Correct, and near-certain: about 16 log units of margin over the nearest
alternative. Multiple choice is scored by ranking the option letters at the
position after the answer preamble, not by generating text, so the model
cannot decline by echoing the prompt.

### Exchanges 2–4 — open questions, no passage

> **Q** ተኽሊ ንምዕባዩ እንታይ የድልዮ? *(What does a plant need to grow?)*
> **A** Lists sunlight, water and nutrients, then drifts into a confused
> statement about CO₂ and fuel.

> **Q** ማይ ካብ ፈሳሲ ናብ ጋዝ ብኸመይ ይቕየር? *(How does water change from liquid to gas?)*
> **A** Answers about **carbon dioxide**, not water. Wrong subject entirely.

> **Q** ሰብ ንጥዕንኡ እንታይ ዓይነት መግቢ ክበልዕ ኣለዎ? *(What food should a person eat for health?)*
> **A** Vague, self-contradictory, and ends by asking a question back.

### Exchange 5 — grounded summarisation, 99-word passage supplied

> **Q** `/context <99-word Tigrinya passage> END ካብዚ ጽሑፍ ሰለስተ ቀንዲ ነጥብታት ጸሚቕካ ንገረኒ`
> *(Summarise three key points from this text)*
>
> **A** Three numbered points, each drawn from the passage, actors correctly
> attributed, no invented content.

**This contrast is the qualitative result.** In a single session, on one
machine, the model fails three ungrounded questions and succeeds at a
grounded summarisation task. That is exactly what a corpus-limited adaptation
predicts: competence at operating on supplied text, weakness at recall from
weights. It supports the argument in Section 5.8.4 with a demonstration
rather than an aggregate.

**Framing requirement.** The passage used concerns the 2020–2022 Tigray war
and contains contested historical claims. If this transcript is reproduced in
the thesis it must be presented explicitly as *the model summarising a
supplied passage*, never as the model asserting facts about the war. A
neutral passage demonstrates the same capability if that framing is
unwelcome.

**Known artefact.** The 32 GB transcript ends one answer with a stray
`<|turn>念` — a malformed special token emitted as text. Fixed in the current
`run_model.py` by adding `<|` to the stop list; the captured transcript
predates the fix.

---

## 8. Provenance

All files in `F:\Amharic - Tigrigna Project\gguf\To be copied to the testing computers\`.

| File | Host | Threads | Repeats | Purpose |
|---|---|---|---|---|
| `result32.json` | 32 GB | 8 | 3 | headline 32 GB |
| `result16.json` | 16 GB | 8 | 3 | first run, on battery — superseded |
| `result16_ac.json` | 16 GB | 8 | 5 | **headline 16 GB**, mains |
| `result16_t2.json` | 16 GB | 2 | 3 | thread sweep |
| `result16_t4.json` | 16 GB | 4 | 3 | thread sweep |
| `result16_t4_r5.json` | 16 GB | 4 | 5 | thread sweep, matched repeats |
| `result8.json` | 8 GB | 2 | 3 | **headline 8 GB**, `allow_tight` |
| `transcript16.txt` | 16 GB | — | — | interactive session |
| `transcript32.txt` | 32 GB | — | — | interactive session |

Superseded and **not to be reported**: the first `result8.json` (memory
counters returned zeros) and `result16.json` (battery power, three repeats).

Harness: `bench_ram.py`, `run_model.py`, both in
`F:\Amharic - Tigrigna Project\gguf\`.

### Relationship to the existing Section 5.9 figures

The thesis currently reports 14.1 tok/s generation and 66.5 tok/s prefill on
the i5-13420H, measured with `llama-bench.exe`. This campaign measured the
same machine at 14.0 and 57.5 through `llama-cpp-python`.

Generation agrees to within 1%. Prefill is 13% lower, because the Python
harness times tokenisation and one sampling step inside the prefill probe
while the native binary does not.

Consequence for reporting: use the three `bench_ram.py` figures for the
cross-machine comparison, since one harness across three hosts is worth more
than three numbers from different tools, and cite the `llama-bench` figure
separately as the native-binary result on the reference machine. The 1%
agreement on generation is what licenses treating them as compatible.

---

## 9. Open items

1. **No transcript from the 8 GB host.** The benchmark ran there but the
   interactive session was not captured. It is the machine whose usability is
   least obvious and therefore the one where a transcript is worth most.
   To capture it:

   ```powershell
   D:
   cd Model
   Start-Transcript -Path transcript8.txt
   python run_model.py --threads 2 --max-tokens 384
   ```

   Same five exchanges in the same order, then `quit`, then `Stop-Transcript`.
   Copy the current `run_model.py` to that machine first. Expect roughly
   two minutes per generated answer.

2. **Warm-up run not discarded by the harness.** The first repeat of every
   configuration is systematically slow. Medians absorb this at 5 repeats but
   not reliably at 3. If any configuration is re-run, use 5 repeats.

3. **Core count and memory pressure are confounded** in the 8 GB comparison,
   and core type and sustained power are confounded in the 16 GB one. Both
   are stated as limitations rather than resolved.
