# Deployment test — 16 GB and 8 GB machines

Everything needed is in this folder. Copy four files to a USB stick, run one
command on each machine, send back one JSON file per machine.

---

## What to copy to the USB stick

| File | Size | Why |
|---|---|---|
| `sft_v1_q4km.gguf` | 4.92 GB | the model |
| `bench_ram.py` | 12 KB | the benchmark; writes the result file |
| `run_model.py` | 9 KB | interactive chat, for the qualitative check |
| `CAPABILITIES.html` | 14 KB | what to ask it, if you want to demonstrate |

Nothing else. No llama.cpp build, no CUDA, no checkpoints.

```powershell
# on your machine, with the stick as E:
Copy-Item "F:\Amharic - Tigrigna Project\gguf\sft_v1_q4km.gguf"  E:\
Copy-Item "F:\Amharic - Tigrigna Project\gguf\bench_ram.py"      E:\
Copy-Item "F:\Amharic - Tigrigna Project\gguf\run_model.py"   E:\
Copy-Item "F:\Amharic - Tigrigna Project\gguf\CAPABILITIES.html" E:\
```

---

## On each test machine

### 1. Copy the folder off the stick first

Do not run from the USB stick. Reading a 5 GB model over USB 2.0 makes the
load time meaningless and can look like paging.

```powershell
mkdir C:\tigrinya
Copy-Item E:\* C:\tigrinya\
cd C:\tigrinya
```

### 2. Install one package

```powershell
python --version
pip install llama-cpp-python
```

If pip tries to compile and fails (no Visual C++ build tools), use the
prebuilt wheel instead:

```powershell
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Optional but useful — it improves the free-memory readings:

```powershell
pip install psutil
```

### 3. Close everything else

Browsers especially. On the 8 GB machine a browser can be the difference
between fitting and paging, and you want to measure the model, not Chrome.

### 4. Run the benchmark

**16 GB machine:**

```powershell
cd C:\tigrinya
python bench_ram.py --out result16.json
```

**8 GB machine:**

```powershell
cd C:\tigrinya
python bench_ram.py --ctx 2048 --out result8.json
```

The smaller context on the 8 GB machine is deliberate — see the note below.

Each run takes 5–15 minutes. It prints progress; let it finish.

### 5. Send back the JSON file

`result16.json` and `result8.json`. That is all I need. They are
self-describing: processor, cores, installed memory, graphics, date,
throughput, peak memory, whether it paged, and one real Tigrinya answer with
its wall-clock time.

---

## If something goes wrong

**The process is killed, or Windows reports out of memory.** Most likely on
the 8 GB machine. Retry with a smaller context:

```powershell
python bench_ram.py --ctx 1024 --out result8.json
```

If 1024 also fails, try `--ctx 512`. **Tell me which context finally worked.**
Needing a smaller context is not a failed test — it is the result. "The model
runs on 8 GB but only at a 1,024-token context" is a precise, reportable
finding, and more useful than a number that hides the constraint.

**It runs but is extremely slow — under 3 tokens per second.** That is paging.
Let it finish anyway. The benchmark detects paging and records it, and a
measured paging case is exactly what the 8 GB section should say.

**`python` is not recognised.** Install Python 3.10 or later from python.org
and tick "Add python.exe to PATH" during setup.

**`pip install llama-cpp-python` fails with a compiler error.** Use the
prebuilt-wheel command in step 2.

---

## Optional: the qualitative check

Worth five minutes on the 16 GB machine, to show it working rather than only
benchmarked:

```powershell
python run_model.py
```

Then ask a few from `CAPABILITIES.html`. Three good ones:

```
ተኽልታት መግቦም ብምንታይ የዳልዉ?  A) ብምስትንፋስ  B) ብፎቶሲንተሲስ  C) ብምድቃስ  D) ብምንቅስቓስ
ተኽሊ ንምዕባዩ እንታይ የድልዮ?
/context <a Tigrinya paragraph> END ካብዚ ጽሑፍ ሰለስተ ቀንዲ ነጥብታት ጸሚቕካ ንገረኒ
```

Copy the transcript into a text file and send it with the JSON if you want it
in the thesis.

---

## What happens with the results

**16 GB.** Section 5.9.5 currently carries a prediction — 5.55 GB resident,
11.5 tokens per second, a 150-word answer in 47 seconds — clearly labelled as
a prediction. Script 87 replaces it with your measurement, recomputes the
latencies from the real throughput, and states which predictions held.

```powershell
cd "F:\Amharic - Tigrigna Project"
python "thesis_figures\scripts\87_apply_16gb_result.py" result16.json --check
python "thesis_figures\scripts\87_apply_16gb_result.py" result16.json --apply
```

**8 GB.** There is no section for this yet — it is new work, below the
configuration the thesis currently discusses. Send me `result8.json` and I
will write Section 5.9.6, extend the deployment table in Chapter 5, add the
memory-envelope figure, and update the deployment claim in Chapters 6 and 7.
Then rebuild:

```powershell
python "thesis_figures\scripts\75_assemble_thesis.py" --mode clean
python "scripts\build_docx.py" --build --no-front-matter
```

A result showing the model runs on 8 GB would strengthen the thesis
considerably — it is a claim about who can actually run this, and 8 GB is the
machine a student in Mekelle is more likely to own than 16.

A result showing it *doesn't* is equally worth having, and I will write it
that way. The honest boundary of a deployment claim is a finding. An
overstated one is a defect an examiner can find in ten minutes.
