"""
cpu_benchmark.py — the measurement the thesis title depends on
==============================================================================
The title claims CPU-only deployment. Nothing in the project measures it. This
script does, on the hardware the thesis is actually about: an office laptop
with no discrete graphics processor.

WHAT IT MEASURES, AND WHY IN THIS FORM
──────────────────────────────────────
Throughput on a language model is usually quoted as tokens per second, and for
Tigrinya that number is misleading on its own. Chapter 4 measured 3.623 tokens
per word against roughly 1.3 for English, so a model producing 10 tokens per
second produces 2.8 words per second of Tigrinya against 7.7 words per second
of English. The same hardware, the same model, and a user-visible difference of
almost three times.

So this script measures two things and derives a third.

  1. TOKENS PER SECOND, split into prefill and generation. These are properties
     of the hardware and the quantisation, not of the language, and they are
     what makes results comparable with any other llama.cpp benchmark.

  2. END-TO-END WALL CLOCK on real Tigrinya prompts drawn from the corpus.
     This catches anything the synthetic path misses, and it is the number a
     user experiences.

  3. SECONDS PER 150-WORD TIGRINYA ANSWER, derived from (1) and the measured
     fertility. Chapter 4 already uses the 150-word answer as its unit of
     work, so the deployment claim and the tokenizer claim are stated in the
     same currency and can be read against each other.

It also computes the memory budget exactly: the weights from the GGUF file on
disk, and the key-value cache from the architecture, which for this model is
far smaller than the layer count suggests because 35 of 42 layers attend over
a 512-token window and 18 more share their projections.

STANDING RULES THIS OBEYS
─────────────────────────
No Ethiopic appears in this source. Every Tigrinya prompt is extracted from a
corpus file at run time (rule 1). A missing input is a loud failure naming the
path, never a substituted default (rule 2). `--diagnostic` writes nothing and
is the first thing to run (rule 3). Nothing here is estimated that could be
measured, and anything that must be computed rather than measured says so in
its own field (rule 4).

BEFORE YOU RUN THIS
───────────────────
The GGUF export has to exist. It does not yet.

    python scripts/export_gguf.py --diagnostic
    python scripts/export_gguf.py --baseline-convert
    python scripts/export_gguf.py --all

Then build llama.cpp for CPU and point this script at it.

USAGE
─────
    python scripts/cpu_benchmark.py --diagnostic
    python scripts/cpu_benchmark.py --run
    python scripts/cpu_benchmark.py --run --threads 4 8 --ctx 2048 4096
    python scripts/cpu_benchmark.py --run --gguf a.gguf b.gguf --reps 5

OUTPUT
──────
    logs/cpu_benchmark.json      every measurement, with the host it ran on
    logs/cpu_benchmark.txt       the same, readable

Figure 5.10 and Section 5.9 read the JSON. Nothing in the thesis should quote
a throughput figure that is not in that file.
"""

import io
import os
import re
import sys
import csv
import json
import glob
import time
import shutil

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")

import argparse
import platform
import subprocess
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_GGUF_DIRS = [
    os.path.join(ROOT, "gguf"),
    os.path.join(_ROOT, "gguf"),
]
DEFAULT_CORPUS = [
    os.path.join(ROOT, "thesis_data_from_server", "sft_data", "eval", "**", "*.jsonl"),
    os.path.join(ROOT, "thesis_data_from_server", "sft_data", "SFT_output", "*.jsonl"),
]
DEFAULT_CONFIG = os.path.join(ROOT, "thesis_data_from_server", "checkpoints",
                              "sft_v1", "final", "config.json")
DEFAULT_OUT = os.path.join(ROOT, "thesis_data_from_server", "logs")

# Chapter 4's unit of work. Not a guess: it is the answer length the
# deployment section targets, and the fertility figure it is multiplied by is
# read from the tokenizer benchmark rather than typed here.
ANSWER_WORDS = 150

_notes = []


def die(msg):
    sys.exit(f"[fatal] {msg}")


def note(s):
    _notes.append(s)


def need(path, why):
    if not os.path.exists(path):
        die(f"missing input: {path}\n        needed for: {why}\n"
            f"        This script does not substitute a default value for a "
            f"measurement.")
    return path


# ── the host, recorded so a number can never float free of its machine ──────

def host_facts():
    """Everything about the machine that a reader would need to reproduce."""
    h = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "logical_cores": os.cpu_count(),
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    # A physical core count and a RAM size, where the platform will give them.
    try:
        import psutil
        h["physical_cores"] = psutil.cpu_count(logical=False)
        h["ram_bytes"] = psutil.virtual_memory().total
        h["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        note("psutil is not installed, so physical core count and RAM size "
             "are not recorded. `pip install psutil` before the real run: the "
             "16 GB claim is the point of this benchmark and the machine's "
             "actual RAM belongs in the record.")
    if sys.platform.startswith("linux"):
        try:
            for line in io.open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    h["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return h


def llamacpp_build(binary):
    """Identify the build. This is what closes reference 50 in the
    bibliography, which currently reads `[ACTION: record a commit hash]`."""
    info = {"binary": binary}
    d = os.path.dirname(os.path.abspath(binary))
    for probe in (d, os.path.dirname(d), os.path.dirname(os.path.dirname(d))):
        if os.path.isdir(os.path.join(probe, ".git")):
            try:
                info["commit"] = subprocess.run(
                    ["git", "-C", probe, "rev-parse", "HEAD"],
                    capture_output=True, text=True, timeout=20
                ).stdout.strip() or None
                info["describe"] = subprocess.run(
                    ["git", "-C", probe, "describe", "--tags", "--always"],
                    capture_output=True, text=True, timeout=20
                ).stdout.strip() or None
                info["repo"] = probe
            except (OSError, subprocess.SubprocessError):
                pass
            break
    try:
        out = subprocess.run([binary, "--version"], capture_output=True,
                             text=True, timeout=30)
        info["version_output"] = ((out.stdout or "") + (out.stderr or "")).strip()[:400]
    except (OSError, subprocess.SubprocessError) as e:
        info["version_output"] = f"could not run --version: {e}"
    if not info.get("commit"):
        note("llama.cpp commit hash not found. The binary is not inside a git "
             "checkout, so record the build identifier by hand for the "
             "reproducibility appendix and for reference 50.")
    return info


def find_binary(name, override):
    if override:
        return need(override, f"the {name} binary")
    found = shutil.which(name)
    if found:
        return found
    for d in DEFAULT_GGUF_DIRS + [ROOT]:
        for cand in glob.glob(os.path.join(d, "**", name), recursive=True) + \
                    glob.glob(os.path.join(d, "**", name + ".exe"), recursive=True):
            if os.path.isfile(cand):
                return cand
    return None


# ── the memory budget, computed from the architecture ───────────────────────

def kv_cache_bytes(cfg, ctx, bits=16):
    """Key-value cache size at a given context, from the configuration.

    Reported as a range rather than a single number, and the reason is worth
    stating. The configuration says 18 layers share key-value projections but
    does not say which 18, so the exact figure depends on a fact the file does
    not carry. The upper bound assumes no sharing at all. The lower bound
    assumes the shared layers are the last 18 in layer_types order, which is
    the usual arrangement. The thesis should quote the range.
    """
    t = cfg.get("text_config", {})
    layers = t.get("num_hidden_layers")
    kv_heads = t.get("num_key_value_heads")
    head_dim = t.get("head_dim")
    window = t.get("sliding_window")
    shared = t.get("num_kv_shared_layers") or 0
    types = t.get("layer_types") or []
    if not all((layers, kv_heads, head_dim, window)) or len(types) != layers:
        die("config.json does not carry the fields the cache calculation "
            "needs (num_hidden_layers, num_key_value_heads, head_dim, "
            "sliding_window, layer_types).")

    per_token_per_layer = 2 * (bits // 8) * kv_heads * head_dim

    def total(active):
        n = 0
        for i, kind in enumerate(types):
            if not active[i]:
                continue
            n += per_token_per_layer * (min(ctx, window)
                                        if kind == "sliding_attention" else ctx)
        return n

    upper = total([True] * layers)
    keep = [True] * layers
    for i in range(layers - shared, layers):
        keep[i] = False
    lower = total(keep)
    return {
        "context": ctx,
        "cache_dtype_bits": bits,
        "upper_bound_bytes": upper,
        "lower_bound_bytes": lower,
        "upper_bound_mb": round(upper / 1e6, 1),
        "lower_bound_mb": round(lower / 1e6, 1),
        "assumption": (f"{shared} layers share KV projections. The upper bound "
                       f"ignores that sharing; the lower bound assumes the "
                       f"shared layers are the last {shared} in layer_types "
                       f"order. config.json does not say which they are."),
        "sliding_layers": sum(1 for k in types if k == "sliding_attention"),
        "full_layers": sum(1 for k in types if k == "full_attention"),
        "window": window,
    }


# ── Tigrinya prompts, extracted and never typed ─────────────────────────────

def extract_prompts(patterns, n_per_band=2):
    """Pull real Tigrinya user turns out of the corpus, in three length bands.

    Prefill cost scales with prompt length, so one prompt length would measure
    one point on a curve and report it as the curve. Three bands, chosen by
    measured character length rather than by which file a record came from.
    """
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat, recursive=True))
    if not files:
        die("no corpus files matched, so no Tigrinya prompts can be "
            "extracted.\n        patterns tried:\n"
            + "\n".join(f"          {p}" for p in patterns)
            + "\n        Pass --corpus-glob. This script does not fall back "
              "to an English prompt: the tokenizer cost is the thing being "
              "measured.")
    found = []
    for path in sorted(files):
        try:
            with io.open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    for m in rec.get("messages") or []:
                        if m.get("role") == "user":
                            c = (m.get("content") or "").strip()
                            if 40 <= len(c) <= 6000:
                                found.append((len(c), c, os.path.basename(path)))
                            break
                    if len(found) > 40000:
                        break
        except OSError:
            continue
        if len(found) > 40000:
            break
    if not found:
        die("corpus files were read but no user turns were found in them.")

    found.sort()
    n = len(found)
    # Separated percentiles, not neighbours in the sorted list. Taking two
    # adjacent entries would produce two prompts of the same length and call
    # it a band.
    bands = {"short": (0.02, 0.08), "medium": (0.45, 0.55),
             "long": (0.90, 0.97)}
    out = []
    for band, pcts in bands.items():
        for pct in pcts[:max(1, n_per_band)]:
            L, txt, src = found[min(n - 1, int(pct * n))]
            out.append({"band": band, "percentile": pct, "chars": L,
                        "words": len(txt.split()), "source_file": src,
                        "text": txt})
    return out


def fertility(root, model_id="google/gemma-4-E4B-it"):
    """Tokens per Tigrinya word for the deployed model, and the token cost of
    a 150-word answer, both read from the tokenizer benchmark's own output.

    Neither is typed here. `tokenizer_benchmark.py` writes a list of
    per-model records to data/model_selection/tokenizer_benchmark.json and
    already computes tokens_per_150w_answer, which is exactly the quantity
    Chapter 4 uses as its unit of work. If that file is absent the derived
    seconds-per-answer figure is omitted rather than reconstructed from a
    remembered constant.
    """
    for cand in (os.path.join(root, "data", "model_selection",
                              "tokenizer_benchmark.json"),
                 os.path.join(root, "thesis_data_from_server", "logs",
                              "tokenizer_benchmark.json"),
                 os.path.join(root, "logs", "tokenizer_benchmark.json")):
        if not os.path.exists(cand):
            continue
        try:
            recs = json.load(io.open(cand, encoding="utf-8"))
        except ValueError:
            continue
        if not isinstance(recs, list):
            continue
        for r in recs:
            if r.get("model_id") != model_id:
                continue
            tpw = (r.get("bbc") or {}).get("tok_per_word")
            per_answer = r.get("tokens_per_150w_answer")
            if tpw:
                return {"tok_per_word": float(tpw),
                        "tokens_per_answer": per_answer,
                        "english_tok_per_word": (r.get("english") or {}).get(
                            "tok_per_word"),
                        "fertility_ratio_ti_en": r.get("fertility_ratio_ti_en"),
                        "source": os.path.relpath(cand, root),
                        "sample": "BBC Tigrinya"}
        note(f"{os.path.basename(cand)} was read but carries no entry for "
             f"{model_id}. Models present: "
             + ", ".join(str(r.get("model_id")) for r in recs))
        return None
    note("tokenizer_benchmark.json not found, so seconds per 150-word answer "
         "is not derived. It is written by scripts/tokenizer_benchmark.py "
         "into data/model_selection/. Section 4.2 already asks for that "
         "benchmark to be re-run on one common sample, and this script picks "
         "the figure up when it is.")
    return None


# ── the two measurement tracks ──────────────────────────────────────────────

PP_RE = re.compile(r"\bpp(\d+)\b")
TG_RE = re.compile(r"\btg(\d+)\b")
NUM_RE = re.compile(r"([0-9]+\.[0-9]+)\s*(?:±|\+/-)\s*([0-9]+\.[0-9]+)")


def run_llama_bench(binary, gguf, threads, ctx, reps, timeout):
    """Track A. Synthetic tokens, so the figure is hardware and quantisation
    rather than language, and is comparable with any published llama.cpp
    number."""
    cmd = [binary, "-m", gguf, "-t", str(threads), "-p", "512", "-n", "128",
           "-r", str(reps), "-o", "csv"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s", "cmd": " ".join(cmd)}
    except OSError as e:
        return {"error": str(e), "cmd": " ".join(cmd)}
    if out.returncode != 0:
        return {"error": f"exit {out.returncode}",
                "stderr": (out.stderr or "")[-800:], "cmd": " ".join(cmd)}

    rows, text = [], out.stdout or ""
    try:
        rd = csv.DictReader(io.StringIO(text))
        for r in rd:
            rows.append({k: v for k, v in r.items() if k})
    except csv.Error:
        pass
    res = {"cmd": " ".join(cmd), "raw_rows": rows}
    for r in rows:
        label = (r.get("n_prompt") and int(r["n_prompt"]) > 0)
        key = "prefill_tok_per_s" if label else "generate_tok_per_s"
        for field in ("avg_ts", "t/s", "tokens_per_second"):
            if r.get(field):
                try:
                    res[key] = float(r[field])
                except ValueError:
                    pass
                break
        for field in ("stddev_ts", "stddev"):
            if r.get(field):
                try:
                    res[key.replace("_tok_per_s", "_stddev")] = float(r[field])
                except ValueError:
                    pass
                break
    if "prefill_tok_per_s" not in res and "generate_tok_per_s" not in res:
        res["error"] = ("llama-bench ran but its output could not be parsed. "
                        "The raw stdout is kept below so the numbers are not "
                        "lost.")
        res["stdout"] = text[-2000:]
    return res


TIMING_RE = re.compile(
    r"(prompt eval time|eval time)\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*"
    r"(?:tokens|runs)?.*?([0-9.]+)\s*tokens per second", re.I)


def run_llama_cli(binary, gguf, prompt, threads, ctx, n_predict, timeout):
    """Track B. A real Tigrinya prompt, end to end, with the wall clock the
    user would experience and the token counts llama.cpp reports for it."""
    cmd = [binary, "-m", gguf, "-t", str(threads), "-c", str(ctx),
           "-n", str(n_predict), "--temp", "0", "-no-cnv", "-p", prompt]
    t0 = time.perf_counter()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s"}
    except OSError as e:
        return {"error": str(e)}
    wall = time.perf_counter() - t0
    blob = (out.stdout or "") + (out.stderr or "")
    res = {"wall_seconds": round(wall, 3), "returncode": out.returncode}
    for kind, ms, ntok, tps in TIMING_RE.findall(blob):
        k = "prefill" if kind.lower().startswith("prompt") else "generate"
        res[f"{k}_tokens"] = int(ntok)
        res[f"{k}_ms"] = float(ms)
        res[f"{k}_tok_per_s"] = float(tps)
    if out.returncode != 0:
        res["stderr_tail"] = (out.stderr or "")[-600:]
    if "prefill_tokens" not in res and "generate_tokens" not in res:
        res["warning"] = ("llama.cpp timing lines were not found in the "
                          "output. wall_seconds is still a real measurement "
                          "and the per-phase split is not.")
    return res


# ── driver ──────────────────────────────────────────────────────────────────

def gguf_candidates(dirs, explicit):
    if explicit:
        return [need(g, "a GGUF model to benchmark") for g in explicit]
    found = []
    for d in dirs:
        if os.path.isdir(d):
            found.extend(sorted(glob.glob(os.path.join(d, "**", "*.gguf"),
                                          recursive=True)))
    return found


def quant_label(path):
    """The quantisation level, read from the filename llama.cpp wrote."""
    m = re.search(r"(Q\d+_[A-Z0-9_]+|IQ\d+_[A-Z0-9_]+|f16|f32|bf16)",
                  os.path.basename(path), re.I)
    return m.group(1).upper() if m else "unlabelled"


def main():
    p = argparse.ArgumentParser(
        description="Measure CPU inference for the offline deployment claim.")
    p.add_argument("--diagnostic", action="store_true",
                   help="find everything, report it, write nothing")
    p.add_argument("--run", action="store_true")
    p.add_argument("--gguf", nargs="+", default=None,
                   help="explicit GGUF paths. Default: everything found")
    p.add_argument("--gguf-dir", nargs="+", default=DEFAULT_GGUF_DIRS)
    p.add_argument("--llama-bench", dest="bench", default=None)
    p.add_argument("--llama-cli", dest="cli", default=None)
    p.add_argument("--threads", nargs="+", type=int, default=None,
                   help="thread counts to sweep. Default: 4 and all cores")
    p.add_argument("--ctx", nargs="+", type=int, default=[2048, 4096])
    p.add_argument("--reps", type=int, default=3,
                   help="llama-bench repetitions, for a standard deviation")
    p.add_argument("--n-predict", type=int, default=128)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--corpus-glob", nargs="+", default=DEFAULT_CORPUS)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", dest="outdir", default=DEFAULT_OUT)
    a = p.parse_args()

    if not (a.diagnostic or a.run):
        p.error("pass --diagnostic or --run")

    cores = os.cpu_count() or 4
    threads = a.threads or sorted({4, cores})

    print("=" * 74)
    print(" CPU INFERENCE BENCHMARK" + ("  (diagnostic, nothing written)"
                                        if a.diagnostic else ""))
    print("=" * 74)

    host = host_facts()
    for k in ("cpu_model", "processor", "logical_cores", "physical_cores",
              "ram_gb", "platform"):
        if host.get(k) is not None:
            print(f"  {k:<16} {host[k]}")

    ggufs = gguf_candidates(a.gguf_dir, a.gguf)
    print(f"\n  GGUF models found: {len(ggufs)}")
    for g in ggufs:
        print(f"    {quant_label(g):<10} {os.path.getsize(g)/1e9:6.2f} GB  {g}")
    if not ggufs:
        print("    none.")
        print("    Run scripts/export_gguf.py --all first. It exists and "
              "has not been run.")

    bench = find_binary("llama-bench", a.bench)
    cli = find_binary("llama-cli", a.cli)
    print(f"\n  llama-bench : {bench or 'NOT FOUND'}")
    print(f"  llama-cli   : {cli or 'NOT FOUND'}")
    build = llamacpp_build(bench or cli) if (bench or cli) else {}
    if build.get("commit"):
        print(f"  build       : {build.get('describe')}  {build['commit'][:12]}")

    cfg = None
    if os.path.exists(a.config):
        cfg = json.load(io.open(a.config, encoding="utf-8"))
        print("\n  Key-value cache, computed from config.json:")
        for c in a.ctx:
            kv = kv_cache_bytes(cfg, c)
            print(f"    context {c:>6}: {kv['lower_bound_mb']:>8.1f} to "
                  f"{kv['upper_bound_mb']:>8.1f} MB   "
                  f"({kv['sliding_layers']} sliding at {kv['window']}, "
                  f"{kv['full_layers']} full)")
    else:
        note(f"config.json not found at {a.config}, so the cache budget is "
             f"not computed.")

    prompts = extract_prompts(a.corpus_glob)
    print(f"\n  Tigrinya prompts extracted: {len(prompts)}")
    for pr in prompts:
        print(f"    {pr['band']:<7} {pr['chars']:>5} chars, "
              f"{pr['words']:>4} words   from {pr['source_file']}")

    fert = fertility(ROOT)
    if fert:
        print(f"\n  Fertility {fert['tok_per_word']:.3f} tok/word on "
              f"{fert['sample']}, from {fert['source']}.")
        print(f"  English is {fert['english_tok_per_word']:.3f}, a ratio of "
              f"{fert['fertility_ratio_ti_en']}. A {ANSWER_WORDS}-word "
              f"Tigrinya answer costs {fert['tokens_per_answer']} tokens.")

    print(f"\n  Sweep: threads {threads}, context {a.ctx}, "
          f"{a.reps} repetitions")
    if ggufs:
        runs = len(ggufs) * len(threads) * (1 + len(a.ctx) * len(prompts))
        print(f"  That is {runs} model invocations. Expect this to take a "
              f"while on a CPU.")

    if _notes:
        print("\n  NOTES:")
        for n in _notes:
            print(f"    - {n}")

    if a.diagnostic:
        missing = []
        if not ggufs:
            missing.append("a GGUF export")
        if not bench and not cli:
            missing.append("a llama.cpp binary")
        print("\n" + "=" * 74)
        if missing:
            print(" NOT READY. Missing: " + ", ".join(missing))
        else:
            print(" READY. Run again with --run.")
        print("=" * 74)
        return 1 if missing else 0

    if not ggufs:
        die("nothing to benchmark. Run scripts/export_gguf.py --all first.")
    if not bench and not cli:
        die("no llama.cpp binary found. Build it and pass --llama-bench "
            "and --llama-cli, or put them on PATH.")

    results = {
        "host": host,
        "llama_cpp": build,
        "answer_words": ANSWER_WORDS,
        "fertility": fert,
        "prompts": [{k: v for k, v in pr.items() if k != "text"}
                    for pr in prompts],
        "kv_cache": ({str(c): kv_cache_bytes(cfg, c) for c in a.ctx}
                     if cfg else None),
        "models": [],
        "notes": _notes,
    }

    for g in ggufs:
        entry = {"path": g, "quantisation": quant_label(g),
                 "file_bytes": os.path.getsize(g),
                 "file_gb": round(os.path.getsize(g) / 1e9, 3),
                 "bench": [], "end_to_end": []}
        print(f"\n{'-' * 74}\n  {entry['quantisation']}  "
              f"{entry['file_gb']} GB  {os.path.basename(g)}")

        for th in threads:
            if bench:
                print(f"    llama-bench, {th} threads ...", end="", flush=True)
                r = run_llama_bench(bench, g, th, a.ctx[0], a.reps, a.timeout)
                r["threads"] = th
                entry["bench"].append(r)
                if r.get("error"):
                    print(f" FAILED: {r['error']}")
                else:
                    print(f" prefill {r.get('prefill_tok_per_s', float('nan')):.1f} "
                          f"tok/s, generate "
                          f"{r.get('generate_tok_per_s', float('nan')):.1f} tok/s")

            if not cli:
                continue
            for c in a.ctx:
                for pr in prompts:
                    print(f"    llama-cli, {th}t ctx {c}, {pr['band']} "
                          f"prompt ...", end="", flush=True)
                    r = run_llama_cli(cli, g, pr["text"], th, c,
                                      a.n_predict, a.timeout)
                    r.update({"threads": th, "ctx": c, "band": pr["band"],
                              "prompt_chars": pr["chars"],
                              "prompt_words": pr["words"],
                              "prompt_source": pr["source_file"]})
                    entry["end_to_end"].append(r)
                    if r.get("error"):
                        print(f" FAILED: {r['error']}")
                    else:
                        print(f" {r['wall_seconds']:.1f} s wall")

        # the derived figure, and only where its inputs were measured
        gens = [b.get("generate_tok_per_s") for b in entry["bench"]
                if b.get("generate_tok_per_s")]
        if gens and fert:
            best = max(gens)
            tokens = fert["tokens_per_answer"] or round(
                fert["tok_per_word"] * ANSWER_WORDS)
            entry["answer_seconds_best_case"] = round(tokens / best, 1)
            entry["answer_seconds_note"] = (
                f"{tokens} tokens for a {ANSWER_WORDS}-word Tigrinya answer, "
                f"from {fert['source']}, divided by {best:.1f} tokens per "
                f"second at the best thread count measured. Generation only, "
                f"prefill excluded.")
            if fert.get("english_tok_per_word"):
                en_tokens = round(fert["english_tok_per_word"] * ANSWER_WORDS)
                entry["answer_seconds_english_equivalent"] = round(
                    en_tokens / best, 1)
                entry["answer_seconds_english_note"] = (
                    f"the same hardware producing {ANSWER_WORDS} words of "
                    f"English, at {en_tokens} tokens. The gap between this and "
                    f"the Tigrinya figure is the tokenizer cost from Section "
                    f"4.2 expressed as latency.")
        elif gens and not fert:
            entry["answer_seconds_best_case"] = None
            entry["answer_seconds_note"] = (
                "not derived: the fertility measurement was not found. "
                "Re-run scripts/tokenizer_benchmark.py.")
        results["models"].append(entry)

    os.makedirs(a.outdir, exist_ok=True)
    jp = os.path.join(a.outdir, "cpu_benchmark.json")
    with io.open(jp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    tp = os.path.join(a.outdir, "cpu_benchmark.txt")
    with io.open(tp, "w", encoding="utf-8") as f:
        f.write("CPU inference benchmark\n")
        f.write(f"measured {host['measured_at']} on "
                f"{host.get('cpu_model') or host.get('processor')}\n")
        f.write(f"{host.get('logical_cores')} logical cores, "
                f"{host.get('ram_gb', 'unrecorded')} GB RAM\n")
        if build.get("commit"):
            f.write(f"llama.cpp {build.get('describe')} {build['commit']}\n")
        f.write("\n")
        for m in results["models"]:
            f.write(f"{m['quantisation']}  {m['file_gb']} GB\n")
            for b in m["bench"]:
                if b.get("error"):
                    f.write(f"  {b['threads']:>3} threads   FAILED "
                            f"{b['error']}\n")
                    continue
                f.write(f"  {b['threads']:>3} threads   "
                        f"prefill {b.get('prefill_tok_per_s', 0):8.1f} tok/s   "
                        f"generate {b.get('generate_tok_per_s', 0):8.1f} tok/s\n")
            if m.get("answer_seconds_best_case"):
                f.write(f"  a {ANSWER_WORDS}-word Tigrinya answer: "
                        f"{m['answer_seconds_best_case']} s\n")
            f.write("\n")
        if results.get("kv_cache"):
            f.write("Key-value cache, computed from config.json\n")
            for c, kv in results["kv_cache"].items():
                f.write(f"  context {c:>6}: {kv['lower_bound_mb']} to "
                        f"{kv['upper_bound_mb']} MB\n")
            f.write(f"  {list(results['kv_cache'].values())[0]['assumption']}\n\n")
        if _notes:
            f.write("Notes\n")
            for n in _notes:
                f.write(f"  - {n}\n")

    print(f"\n{'=' * 74}")
    print(f"  -> {jp}")
    print(f"  -> {tp}")
    print("  Figure 5.10 and Section 5.9 read the JSON. Do not quote a "
          "throughput\n  figure that is not in it.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
