#!/usr/bin/env python3
"""
bench_ram.py — measure the model on a target machine and write a result file
==============================================================================
Copy this next to sft_v1_q4km.gguf on the machine under test, run it, and send
back the JSON it writes. It measures what Section 5.9 of the thesis reports:

    prefill throughput, generation throughput, peak resident set, whether the
    machine paged to disk, and the wall-clock latency of one real Tigrinya
    answer.

It records the host itself — processor, cores, installed memory, graphics —
so the result file is self-describing and cannot be attributed to the wrong
machine later.

DEPENDENCIES
────────────
    pip install llama-cpp-python
psutil is used if present and is not required; on Windows the same numbers are
read from the OS directly.

USAGE
─────
    python bench_ram.py                     # auto-names the output file
    python bench_ram.py --out result8.json  # or name it yourself
    python bench_ram.py --ctx 2048          # smaller context if memory is tight

If the machine runs out of memory and the process is killed, run again with
--ctx 1024. Report that you had to: needing a smaller context IS a result.
"""

import io
import os
import gc
import sys
import json
import time
import platform
import argparse
import statistics
import subprocess

# ── host description ─────────────────────────────────────────────────────────


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=25).stdout.strip()
    except Exception:
        return ""


def host_info():
    d = {"os": f"{platform.system()} {platform.release()}",
         "python": platform.python_version(),
         "host": platform.processor() or os.environ.get(
             "PROCESSOR_IDENTIFIER", "unknown"),
         "cores": "", "ram_gb": 0.0, "gpu": ""}
    if platform.system() == "Windows":
        n = sh(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1)."
                "Name"])
        c = sh(["powershell", "-NoProfile", "-Command",
                "$p=Get-CimInstance Win32_Processor|Select-Object -First 1;"
                "\"$($p.NumberOfCores) physical, "
                "$($p.NumberOfLogicalProcessors) logical\""])
        r = sh(["powershell", "-NoProfile", "-Command",
                "[math]::Round((Get-CimInstance Win32_ComputerSystem)."
                "TotalPhysicalMemory/1GB,1)"])
        g = sh(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController).Name -join '; '"])
        if n:
            d["host"] = n
        if c:
            d["cores"] = c
        if g:
            d["gpu"] = g
        try:
            d["ram_gb"] = float(r)
        except ValueError:
            pass
    if not d["cores"]:
        d["cores"] = f"{os.cpu_count()} logical"
    if not d["ram_gb"]:
        try:
            import psutil
            d["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
        except Exception:
            d["ram_gb"] = 0.0
    if not d["gpu"]:
        d["gpu"] = "unknown"
    return d


# ── memory, without requiring psutil on Windows ──────────────────────────────

def win_mem():
    """Read this process's memory counters from the OS.

    The first version of this function ignored the return value of
    GetProcessMemoryInfo. When the call failed the struct stayed zeroed and
    the zeros were written into the result file as though they were a
    measurement — which then made `paged` read as false because the paging
    test is arithmetic on those zeros. Every call is now checked, and a
    failure raises rather than returning a plausible-looking zero.
    """
    import ctypes
    import ctypes.wintypes as w

    class PMC(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = None
    for dll, name in ((k32, "K32GetProcessMemoryInfo"),
                      (ctypes.WinDLL("psapi", use_last_error=True),
                       "GetProcessMemoryInfo")):
        try:
            fn = getattr(dll, name)
            break
        except AttributeError:
            continue
    if fn is None:
        raise OSError("GetProcessMemoryInfo not found in kernel32 or psapi")
    fn.restype = w.BOOL
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), w.DWORD]

    p = PMC()
    p.cb = ctypes.sizeof(PMC)
    if not fn(k32.GetCurrentProcess(), ctypes.byref(p), p.cb):
        raise OSError(f"GetProcessMemoryInfo failed, "
                      f"GetLastError={ctypes.get_last_error()}")
    if p.PeakWorkingSetSize == 0:
        raise OSError("GetProcessMemoryInfo returned a zero working set")
    return {"peak_rss_gb": p.PeakWorkingSetSize / 2 ** 30,
            "rss_gb": p.WorkingSetSize / 2 ** 30,
            "peak_pagefile_gb": p.PeakPagefileUsage / 2 ** 30,
            "page_faults": int(p.PageFaultCount)}


def psutil_mem():
    import psutil
    m = psutil.Process().memory_info()
    peak = getattr(m, "peak_wset", 0) or m.rss
    if not peak:
        raise OSError("psutil reported a zero working set")
    return {"peak_rss_gb": peak / 2 ** 30,
            "rss_gb": m.rss / 2 ** 30,
            "peak_pagefile_gb": getattr(m, "peak_pagefile", 0) / 2 ** 30,
            "page_faults": getattr(m, "num_page_faults", 0)}


MEM_ERRORS = []


def mem():
    """Memory counters, or an explicit failure — never a silent zero."""
    for fn in ((psutil_mem, win_mem) if platform.system() == "Windows"
               else (psutil_mem,)):
        try:
            return fn()
        except Exception as e:
            MEM_ERRORS.append(f"{fn.__name__}: {e}")
    return {"peak_rss_gb": None, "rss_gb": None,
            "peak_pagefile_gb": None, "page_faults": None}


def free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes
            import ctypes.wintypes as w

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", w.DWORD), ("dwMemoryLoad", w.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            s = MS()
            s.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.ullAvailPhys / 2 ** 30
        except Exception:
            return 0.0
    return 0.0


# ── the benchmark ────────────────────────────────────────────────────────────

BOT, EOT = "<start_of_turn>", "<end_of_turn>"
# A real question, so the latency figure describes real use rather than a
# synthetic prompt.
QUESTION = "ትምህርቲ ኣብ ህይወት ሰብ እንታይ ኣገዳስነት ኣለዎ?"


def main():
    ap = argparse.ArgumentParser(description="Benchmark the model on this host.")
    ap.add_argument("--model", default="sft_v1_q4km.gguf")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prefill-tokens", type=int, default=512)
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--allow-tight", action="store_true",
                    help="run even when free memory is below the model size "
                         "plus 1 GB; the result then measures contention with "
                         "other software as well as the model")
    a = ap.parse_args()

    if not os.path.exists(a.model):
        sys.exit(f"[fatal] {a.model} not found. Put this script in the same "
                 f"folder as the .gguf file, or pass --model.")

    info = host_info()
    threads = a.threads or min(8, os.cpu_count() or 4)
    size_gb = os.path.getsize(a.model) / 2 ** 30

    print("=" * 70)
    print(" BENCHMARK")
    print("=" * 70)
    print(f"  host        : {info['host']}")
    print(f"  cores       : {info['cores']}")
    print(f"  memory      : {info['ram_gb']} GB installed, "
          f"{free_gb():.1f} GB free before load")
    print(f"  graphics    : {info['gpu']}")
    print(f"  model       : {os.path.basename(a.model)}  {size_gb:.2f} GB")
    print(f"  threads     : {threads}   context: {a.ctx}")
    print("-" * 70)

    free_before = free_gb()
    if free_before and free_before < size_gb + 1.0 and not a.allow_tight:
        print(f"  REFUSING TO RUN.")
        print(f"  Free memory is {free_before:.1f} GB and the model needs "
              f"{size_gb:.2f} GB.")
        print(f"  Windows would have to evict other software to fit it, and "
              f"the throughput\n  you measured would be contention with that "
              f"software, not the model.\n")
        print(f"  Close everything — browser, Teams, OneDrive — and check "
              f"with:")
        print(f"    Get-Process | Sort WorkingSet64 -Desc | Select -First 10 "
              f"Name,@{{n='MB';e={{[int]($_.WorkingSet64/1MB)}}}}\n")
        print(f"  You want at least {size_gb + 1.0:.1f} GB free before "
              f"starting.")
        print(f"  To measure the contended case deliberately, pass "
              f"--allow-tight.")
        print("=" * 70)
        return 2

    # Sample system-wide free memory throughout the run. The minimum is what
    # says whether the machine was ever close to the edge.
    import threading
    state = {"min_free": free_before or 0.0, "stop": False}

    def sampler():
        while not state["stop"]:
            f = free_gb()
            if f and f < state["min_free"]:
                state["min_free"] = f
            time.sleep(0.25)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    from llama_cpp import Llama

    t0 = time.perf_counter()
    llm = Llama(model_path=a.model, n_ctx=a.ctx, n_threads=threads,
                n_gpu_layers=0, verbose=False)
    load_s = time.perf_counter() - t0
    after_load = mem()
    print(f"  loaded in {load_s:.1f} s   resident {after_load['rss_gb']:.2f} GB"
          f"   free now {free_gb():.1f} GB")

    # A prompt of about --prefill-tokens tokens, built from the model's own
    # tokenizer so the count is real rather than assumed.
    unit = "ትምህርቲ ንህይወትና ዝቕይር ዓቢ ሓይሊ እዩ። "
    text = unit
    while len(llm.tokenize(text.encode("utf-8"))) < a.prefill_tokens:
        text += unit
    n_prompt = len(llm.tokenize(text.encode("utf-8")))
    prompt = f"{BOT}user\n{text}{EOT}\n{BOT}model\n"

    pre, gen = [], []
    for i in range(a.repeats):
        llm.reset()
        t = time.perf_counter()
        llm(prompt, max_tokens=1, temperature=0.0, echo=False)
        p_s = time.perf_counter() - t
        pre.append(n_prompt / p_s)

        llm.reset()
        t = time.perf_counter()
        out = llm(prompt, max_tokens=a.gen_tokens, temperature=0.7,
                  top_p=0.9, top_k=40, repeat_penalty=1.15, echo=False)
        total_s = time.perf_counter() - t
        n_gen = out["usage"]["completion_tokens"]
        g_s = max(total_s - p_s, 1e-6)
        gen.append(n_gen / g_s)
        print(f"  run {i + 1}/{a.repeats}: prefill {pre[-1]:6.1f} tok/s   "
              f"generation {gen[-1]:5.1f} tok/s")

    prefill_tps = statistics.median(pre)
    gen_tps = statistics.median(gen)

    # One real answer, timed end to end.
    llm.reset()
    t = time.perf_counter()
    ans = llm(f"{BOT}user\n{QUESTION}{EOT}\n{BOT}model\n",
              max_tokens=768, temperature=0.6, top_p=0.9, top_k=40,
              repeat_penalty=1.15, frequency_penalty=0.4,
              presence_penalty=0.2, stop=[EOT, BOT, "<eos>"], echo=False)
    answer_s = time.perf_counter() - t
    answer_tokens = ans["usage"]["completion_tokens"]
    answer_text = ans["choices"][0]["text"].strip()

    state["stop"] = True
    th.join(timeout=2)
    m = mem()
    peak = m["peak_rss_gb"]
    min_free = round(state["min_free"], 2)

    # Paging. Reported as true, false, or unknown — never guessed. If the
    # counters could not be read, the question is left open rather than
    # answered by arithmetic on missing numbers.
    if peak is None:
        paged = None
        paged_why = "memory counters unavailable: " + "; ".join(MEM_ERRORS)
    elif peak < size_gb * 0.85:
        paged = True
        paged_why = (f"peak working set {peak:.2f} GB never held the "
                     f"{size_gb:.2f} GB model")
    elif m["peak_pagefile_gb"] and m["peak_pagefile_gb"] > peak * 1.25:
        paged = True
        paged_why = (f"pagefile peak {m['peak_pagefile_gb']:.2f} GB exceeded "
                     f"resident {peak:.2f} GB")
    else:
        paged = False
        paged_why = (f"peak working set {peak:.2f} GB held the whole model; "
                     f"free memory never fell below {min_free:.2f} GB")

    result = {
        "host": info["host"],
        "cores": info["cores"],
        "ram_gb": info["ram_gb"],
        "gpu": info["gpu"],
        "os": info["os"],
        "date": time.strftime("%Y-%m-%d"),
        "llama_cpp": "0190529ec450659b541ff608449401e68c27d098",
        "model_file": os.path.basename(a.model),
        "model_size_gb": round(size_gb, 2),
        "n_ctx": a.ctx,
        "threads": threads,
        "repeats": a.repeats,
        "load_seconds": round(load_s, 1),
        "prefill_tps": round(prefill_tps, 1),
        "gen_tps": round(gen_tps, 1),
        "prefill_tps_all": [round(x, 1) for x in pre],
        "gen_tps_all": [round(x, 1) for x in gen],
        "peak_rss_gb": round(peak, 2) if peak is not None else None,
        "peak_pagefile_gb": (round(m["peak_pagefile_gb"], 2)
                             if m["peak_pagefile_gb"] is not None else None),
        "page_faults": m["page_faults"],
        "free_gb_before": round(free_before, 1) if free_before else None,
        "min_free_gb_during": min_free,
        "free_gb_after": round(free_gb(), 1),
        "paged": paged,
        "paged_evidence": paged_why,
        "memory_counter_errors": MEM_ERRORS or None,
        "allow_tight": bool(a.allow_tight),
        "real_answer_seconds": round(answer_s, 1),
        "real_answer_tokens": answer_tokens,
        "real_answer_question": QUESTION,
        "real_answer_text": answer_text,
    }

    out = a.out or f"result{int(round(info['ram_gb'] or 0))}.json"
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("-" * 70)
    print(f"  prefill        {prefill_tps:8.1f} tokens/second  (median of "
          f"{a.repeats})")
    print(f"  generation     {gen_tps:8.1f} tokens/second  (median of "
          f"{a.repeats})")
    if peak is None:
        print(f"  peak resident   UNAVAILABLE — {'; '.join(MEM_ERRORS)}")
    else:
        print(f"  peak resident  {peak:8.2f} GB   of {info['ram_gb']} GB "
              f"installed")
    print(f"  free memory    {min_free:8.2f} GB   lowest point during the run")
    label = {True: "YES", False: "no", None: "UNKNOWN"}[paged]
    print(f"  paged to disk  {label:>8}   {paged_why}")
    print(f"  real answer    {answer_s:8.1f} s for {answer_tokens} tokens")
    print(f"  150-word Tigrinya answer would take "
          f"{543 / gen_tps:.1f} s at this rate")
    print("-" * 70)
    print(f"  -> {os.path.abspath(out)}")
    print("  Send that file back. It is the only thing needed.")
    print("=" * 70)

    del llm
    gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
