# CPU Inference Benchmark Protocol
## Thesis §87.2 — Closing the "throughput as a free variable" gap

**Goal:** Measure real tok/s on a representative 16 GB office machine under realistic load.
This number supports the deployment claim and converts the Qwen-elimination argument
from derived arithmetic into measured fact.

---

## 1. Machine setup (BEFORE touching anything)

- Open: Word (with a document), a browser (2–3 tabs), Excel
- Do NOT reboot to "clean" the machine — deployment condition is a running OS
- Record: CPU model, RAM amount, Windows version

---

## 2. Download llama.cpp prebuilt Windows binary

Go to: https://github.com/ggml-org/llama.cpp/releases/latest

Download the CPU-only build — look for a filename like:
- `llama-b????-bin-win-avx2-x64.zip`  ← prefer this (AVX2 is faster on most modern CPUs)
- `llama-b????-bin-win-cpu-x64.zip`   ← fallback if AVX2 fails

**Do NOT download the CUDA/CUBLAS/Vulkan build.** The target machines have no GPU.
A CUDA build would silently measure different hardware than your claim covers.

Extract the zip to a folder, e.g. `C:\llama\`.

Record the build tag (the `b????` number) — this goes in the thesis table.

---

## 3. Download the two model files

### Model A — Gemma 4 E4B (primary thesis model)

From Hugging Face: `google/gemma-4-E4B-it-qat-q4_0-gguf`

Download the `.gguf` file (there is typically one file in the repo).
Size: approximately 4.8 GB. This is Google's official quantized release.

**Quantization note for thesis:** This is q4_0, not Q4_K_M (your trained model will be Q4_K_M).
q4_0 is typically slightly faster, so this number is a mild upper bound for your fine-tune.
State this explicitly in the thesis: *"Benchmark uses the official q4_0 QAT GGUF; our
fine-tuned model will use Q4_K_M, which is marginally slower but higher quality."*

### Model B — Qwen3 4B (for elimination comparison)

From Hugging Face: search for a Qwen3 4B Q4 or Q4_K_M GGUF.
Any community Q4_K_M GGUF of Qwen3-4B-Instruct works. Size: approximately 2.5 GB.

The point is not quality — it is tok/s on the same machine for the same output length.

---

## 4. Get a Tigrinya benchmark prompt

Do NOT use the default English prompt — Ge'ez fertility makes Tigrinya prompts
more token-heavy, so an English prompt understates real processing time.

Extract one question from the SFT data. On the server (or locally):
```
head -1 "/workspace/sft_data/SFT_output/group_a_tigrigna_qa.jsonl"
```
Copy the `content` field of the first `user` message. This is a real Tigrinya question.
Paste it into a text file as `prompt.txt` in your llama folder.

If you cannot access the server, ask the researcher to provide any Tigrinya sentence
of 20–40 words for use as the prompt.

---

## 5. Run llama-bench (token generation measurement)

Open a Command Prompt in `C:\llama\`. Run the thread sweep — one command per thread count:

```bat
rem Thread sweep — run all three, record all results
llama-bench.exe -m PATH_TO_GEMMA_GGUF -t 4 -n 526 -p 0 -r 3
llama-bench.exe -m PATH_TO_GEMMA_GGUF -t 6 -n 526 -p 0 -r 3
llama-bench.exe -m PATH_TO_GEMMA_GGUF -t 8 -n 526 -p 0 -r 3
```

**Parameter explanation:**
- `-t N`   — thread count (sweep 4, 6, 8; stop if performance falls)
- `-n 526` — generate 526 tokens (= Gemma's token count for a 150-word Tigrinya answer)
- `-p 0`   — skip prompt processing for the tg measurement (use realistic prompt test below)
- `-r 3`   — repeat 3 times; llama-bench reports mean ± σ

**Then repeat for Qwen (adjust -n for Qwen's token count):**
```bat
rem Qwen generates 926 tokens for the same 150-word answer (from fertility measurement)
llama-bench.exe -m PATH_TO_QWEN_GGUF -t 6 -n 926 -p 0 -r 3
```
(Use whatever thread count was best for Gemma — same hardware.)

---

## 6. Run llama-cli with real Tigrinya prompt (prompt processing test)

```bat
llama-cli.exe -m PATH_TO_GEMMA_GGUF -t 6 -n 526 --no-display-prompt ^
    -f prompt.txt
```

This measures prompt processing (pp) on real Tigrinya text.
Run it twice, discard first run (cold cache), record second run's stats from stderr.

---

## 7. Record this table for each model/thread combination

| Field | Value |
|---|---|
| Model | Gemma 4 E4B / Qwen3 4B |
| Quantization | q4_0 / Q4_K_M |
| llama.cpp build | b???? (from filename) |
| CPU model | e.g. Intel Core i7-12700 |
| RAM | e.g. 16 GB DDR4 |
| Thread count | 4 / 6 / 8 |
| tg tok/s (mean) | from llama-bench output |
| tg tok/s (σ) | from llama-bench output |
| Seconds per 150-word answer | 526 ÷ tg_mean (Gemma) / 926 ÷ tg_mean (Qwen) |
| Memory at load | from Task Manager — model + OS + apps |

---

## 8. Expected results and thesis interpretation

**Gemma 4 E4B Q4 on a typical 8-core 16 GB machine:**
Expect 5–15 tok/s depending on CPU generation. At 10 tok/s:
- 526 tokens ÷ 10 tok/s = **52.6 seconds** per 150-word answer
- This is the deployment latency claim

**Qwen3 4B Q4 on the same machine:**
Expect similar tok/s range. At 10 tok/s:
- 926 tokens ÷ 10 tok/s = **92.6 seconds** — 1.76× slower for identical output
- This converts the fertility arithmetic into a measured claim

**If throughput differs between models** (Qwen's smaller non-embedding size may help it):
The measured latency difference is still the defensible number. State both tok/s and seconds.

**Benchmark on multiple machines if possible.** For a deployment claim,
the range (best/worst hardware in the target environment) is more informative
than a single point estimate. Lab machines of different generations are ideal.

---

## 9. What goes in the thesis

Section §87.2 currently reads: *"Also unresolved: no tokens-per-second measurement exists."*
Replace with a table:

> | Model | Quant | CPU | Threads | tg (tok/s) | Seconds/150-word answer |
> |---|---|---|---|---|---|
> | Gemma 4 E4B | q4_0 QAT | Intel i7-XXXX | 6 | X.X ± Y.Y | Z.Z s |
> | Qwen3 4B | Q4_K_M | Intel i7-XXXX | 6 | X.X ± Y.Y | Z.Z s |
>
> *Measured under realistic load (Word, browser, Excel open). llama.cpp build bXXXX.*
> *Gemma Q4_K_M fine-tune expected to be marginally slower than QAT q4_0 baseline.*

This closes the latency gap in §87.2 and makes the Qwen-elimination table (§87.2 ¶3)
a measured result rather than a derived inference.
