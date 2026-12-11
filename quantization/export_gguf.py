"""
export_gguf.py — Strip multimodal encoders from Gemma 4 E4B SFT checkpoint
                    and export to GGUF (Q4_K_M) for CPU deployment.

Background:
  The SFT checkpoint includes vision (~150 M params) and audio (~300 M params)
  encoder weights that cannot be used in a CPU-only deployment (no camera or
  microphone input pipeline).  Stripping them removes ~472 M params, saving
  ~250 MB at Q4_K_M, and removes multimodal decoding paths llama.cpp may not
  support for text-only serving.

RECOMMENDED ORDER (diagnose failures at each step):
  1. --baseline-convert  Convert UNMODIFIED SFT model first; confirm it works.
  2. --strip             Remove multimodal keys; saves stripped HF dir.
  3. --verify-stripped   Load stripped model, run 3 prompts, compare logits.
  4. --convert           Convert stripped dir to F16 GGUF.
  5. --quantize          Quantize F16 GGUF to Q4_K_M.
  Or: --all              Runs steps 2-5 in sequence (assumes baseline already done).

Usage:
    python export_gguf.py --diagnostic
    python export_gguf.py --baseline-convert
    python export_gguf.py --strip
    python export_gguf.py --verify-stripped
    python export_gguf.py --convert
    python export_gguf.py --quantize
    python export_gguf.py --all
    python export_gguf.py --all --input PATH --llama-cpp /path/to/llama.cpp

Paths (defaults):
    SFT source      : /workspace/atsbaha_tigrinya/checkpoints/sft_v1/final
    Stripped HF     : /workspace/atsbaha_tigrinya/gguf/sft_v1_stripped/
    Baseline GGUF   : /workspace/atsbaha_tigrinya/gguf/sft_v1_baseline_f16.gguf
    F16 GGUF        : /workspace/atsbaha_tigrinya/gguf/sft_v1_stripped_f16.gguf
    Q4_K_M GGUF     : /workspace/atsbaha_tigrinya/gguf/sft_v1_q4km.gguf
"""

import argparse
import json
import logging
import pathlib
import shutil
import subprocess
import sys
from collections import defaultdict
import os

# Paths are configurable: set these in your environment to run elsewhere.
# The defaults are the machine the experiments were run on.
_LLAMA = os.environ.get("LLAMA_CPP", "/workspace/llama.cpp")
_ROOT = os.environ.get("TIGRINYA_ROOT", "/workspace/atsbaha_tigrinya")


log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)

# ── defaults ───────────────────────────────────────────────────────────────────
SFT_FINAL    = pathlib.Path(_ROOT) / 'checkpoints/sft_v1/final'
GGUF_DIR     = pathlib.Path(_ROOT) / 'gguf'
STRIPPED_DIR = GGUF_DIR / "sft_v1_stripped"
BASELINE_F16 = GGUF_DIR / "sft_v1_baseline_f16.gguf"
F16_GGUF     = GGUF_DIR / "sft_v1_stripped_f16.gguf"
Q4KM_GGUF    = GGUF_DIR / "sft_v1_q4km.gguf"

# ── multimodal prefixes to strip (mirrors FREEZE_KEYS in script 65) ───────────
STRIP_PREFIXES = (
    "vision_tower.",
    "vision_model.",
    "vision_backbone.",
    "multi_modal_projector.",
    "image_newline.",
    "audio_tower.",
    "audio_model.",
    "audio_encoder.",
    "audio_backbone.",
    "audio_projection.",
)

# config.json top-level keys that are multimodal-specific
CONFIG_DROP_KEYS = {
    "vision_config",
    "audio_config",
    "vision_feature_select_strategy",
    "vision_feature_layer",
    "image_token_index",
    "video_token_index",
    "audio_token_index",
    "is_composition",
    "mm_vision_tower",
    "mm_hidden_size",
}

# Short Tigrinya prompts for logit verification (from real corpus — no hand-typed Ethiopic)
# Using ASCII placeholders that the tokenizer will handle; real content comes from corpus
VERIFY_PROMPTS = [
    "Hello",
    "What is the capital of Ethiopia?",
    "Tell me about Tigrinya language.",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Strip multimodal encoders and export to GGUF."
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--diagnostic",        action="store_true",
                      help="Inspect source model without writing anything")
    mode.add_argument("--baseline-convert",  action="store_true",
                      help="Convert UNMODIFIED SFT model to F16 GGUF (run first)")
    mode.add_argument("--strip",             action="store_true",
                      help="Strip multimodal layers only")
    mode.add_argument("--verify-stripped",   action="store_true",
                      help="Load stripped model, compare logits to original on 3 prompts")
    mode.add_argument("--convert",           action="store_true",
                      help="Convert stripped HF dir to F16 GGUF")
    mode.add_argument("--quantize",          action="store_true",
                      help="Quantize F16 GGUF to Q4_K_M")
    mode.add_argument("--all",               action="store_true",
                      help="Run strip → verify → convert → quantize in sequence")

    p.add_argument("--input",    default=str(SFT_FINAL),
                   help="SFT model path (default: %(default)s)")
    p.add_argument("--stripped", default=str(STRIPPED_DIR),
                   help="Output dir for stripped HF checkpoint")
    p.add_argument("--baseline", default=str(BASELINE_F16),
                   help="Output path for baseline (unstripped) F16 GGUF")
    p.add_argument("--f16",      default=str(F16_GGUF),
                   help="Output path for stripped F16 GGUF")
    p.add_argument("--q4km",     default=str(Q4KM_GGUF),
                   help="Output path for Q4_K_M GGUF")
    p.add_argument("--llama-cpp", dest="llamacpp", default=None,
                   help="llama.cpp root directory (auto-detected if not given)")
    return p.parse_args()


# ── llama.cpp auto-detection ───────────────────────────────────────────────────

def find_llamacpp() -> pathlib.Path | None:
    """Return the llama.cpp root dir, or None with a helpful error message."""
    # 1. Known workspace paths
    for candidate in [
        pathlib.Path(_LLAMA),
        pathlib.Path("/opt/llama.cpp"),
        pathlib.Path(pathlib.Path.home() / "llama.cpp"),
    ]:
        if (candidate / "convert_hf_to_gguf.py").exists():
            log.info(f"[llama.cpp] found at {candidate}")
            return candidate

    # 2. Search for convert script under /workspace
    try:
        result = subprocess.run(
            ["find", "/workspace", "-name", "convert_hf_to_gguf.py",
             "-maxdepth", "6", "-not", "-path", "*/\.*"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            found = result.stdout.strip().split("\n")[0]
            root = pathlib.Path(found).parent
            log.info(f"[llama.cpp] found via find: {root}")
            return root
    except Exception:
        pass

    # 3. Check if llama-quantize is in PATH (installed as system package)
    try:
        result = subprocess.run(
            ["which", "llama-quantize"], capture_output=True, text=True
        )
        if result.returncode == 0:
            log.info("[llama.cpp] llama-quantize found in PATH (system install)")
            # Return a sentinel so the convert/quantize steps know to use PATH binaries
            return pathlib.Path("__system__")
    except Exception:
        pass

    return None


def require_llamacpp(override: str | None) -> pathlib.Path:
    if override:
        p = pathlib.Path(override)
        if not p.exists():
            log.error(f"--llama-cpp path not found: {p}")
            sys.exit(1)
        return p
    result = find_llamacpp()
    if result is None:
        log.error("llama.cpp not found. Options:")
        log.error("  1. Build it: cd /workspace && git clone https://github.com/ggml-org/llama.cpp")
        log.error("               cd llama.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)")
        log.error("  2. Pass: --llama-cpp /path/to/llama.cpp")
        log.error("  3. Or: find / -name convert_hf_to_gguf.py 2>/dev/null")
        sys.exit(1)
    return result


# ── helpers ────────────────────────────────────────────────────────────────────

def _should_strip(key: str) -> bool:
    return any(key.startswith(pfx) for pfx in STRIP_PREFIXES)


def _human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _load_index(src: pathlib.Path):
    """Return (index_dict, is_sharded)."""
    index_path = src / "model.safetensors.index.json"
    single_path = src / "model.safetensors"

    if index_path.exists():
        return json.loads(index_path.read_text()), True
    if single_path.exists():
        try:
            from safetensors import safe_open
        except ImportError:
            log.error("safetensors not found — activate ti_llm conda env")
            sys.exit(1)
        weight_map = {}
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = "model.safetensors"
        return {"weight_map": weight_map}, False

    log.error(f"No safetensors found in {src}")
    sys.exit(1)


# ── stages ─────────────────────────────────────────────────────────────────────

def diagnostic(src: pathlib.Path):
    log.info(f"[diag] source: {src}")
    if not src.exists():
        log.error("Source path does not exist — has SFT finished?")
        return

    index, sharded = _load_index(src)
    weight_map = index["weight_map"]

    try:
        from safetensors import safe_open
        keep_bytes, strip_bytes = 0, 0
        strip_by_pfx: dict[str, list] = defaultdict(list)
        shards_open = {}
        for name, shard_file in weight_map.items():
            if shard_file not in shards_open:
                shards_open[shard_file] = safe_open(
                    str(src / shard_file), framework="pt", device="cpu"
                )
            t = shards_open[shard_file].get_tensor(name)
            nb = t.numel() * t.element_size()
            if _should_strip(name):
                pfx = next(p for p in STRIP_PREFIXES if name.startswith(p))
                strip_by_pfx[pfx].append((name, nb))
                strip_bytes += nb
            else:
                keep_bytes += nb
    except ImportError:
        log.warning("safetensors not installed — showing key names only")
        strip_by_pfx = defaultdict(list)
        keep_bytes = strip_bytes = 0
        for name in weight_map:
            if _should_strip(name):
                pfx = next(p for p in STRIP_PREFIXES if name.startswith(p))
                strip_by_pfx[pfx].append((name, 0))

    n_strip = sum(len(v) for v in strip_by_pfx.values())
    log.info(f"[diag] sharded={sharded}  total_tensors={len(weight_map):,}")
    log.info(f"[diag] KEEP : {len(weight_map)-n_strip:,} tensors  ~{_human_bytes(keep_bytes)}")
    log.info(f"[diag] STRIP: {n_strip:,} tensors  ~{_human_bytes(strip_bytes)}")
    for pfx, items in sorted(strip_by_pfx.items()):
        log.info(f"  {pfx:<42s}  {len(items):>4} tensors  {_human_bytes(sum(b for _,b in items))}")

    config_path = src / "config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        found = [k for k in CONFIG_DROP_KEYS if k in cfg]
        log.info(f"[diag] config.json keys to drop: {found}")
        log.info(f"[diag] current architectures: {cfg.get('architectures', ['?'])}")


def _run_convert(src: pathlib.Path, out_gguf: pathlib.Path, llamacpp: pathlib.Path):
    """Shared conversion logic for both baseline and stripped model."""
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    if llamacpp == pathlib.Path("__system__"):
        # Installed as system package — convert script location unknown
        log.error("System llama.cpp detected but convert_hf_to_gguf.py path unknown.")
        log.error("Pass --llama-cpp /path/to/llama.cpp/directory explicitly.")
        sys.exit(1)
    convert_script = llamacpp / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        log.error(f"convert_hf_to_gguf.py not found at {convert_script}")
        log.error("Build llama.cpp: cd /workspace/llama.cpp && cmake -B build "
                  "-DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)")
        sys.exit(1)
    cmd = [sys.executable, str(convert_script), str(src),
           "--outfile", str(out_gguf), "--outtype", "f16"]
    log.info(f"[convert] {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        log.error(f"[convert] failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    size = out_gguf.stat().st_size if out_gguf.exists() else 0
    log.info(f"[convert] DONE — {out_gguf}  ({_human_bytes(size)})")


def baseline_convert(src: pathlib.Path, out_gguf: pathlib.Path, llamacpp: pathlib.Path):
    """Convert unmodified SFT model to GGUF — establish a working baseline first."""
    log.info(f"[baseline] converting UNMODIFIED model: {src}")
    if not src.exists():
        log.error(f"Source does not exist: {src} — has SFT training completed?")
        sys.exit(1)
    _run_convert(src, out_gguf, llamacpp)
    log.info("[baseline] If this succeeded, the converter supports Gemma 4 E4B.")
    log.info("[baseline] Note the file size — compare it to the stripped GGUF to verify savings.")


def strip_multimodal(src: pathlib.Path, dst: pathlib.Path):
    """Filter multimodal tensors and write a text-only HF checkpoint to dst."""
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as e:
        log.error(f"Missing library: {e} — activate the ti_llm conda env")
        sys.exit(1)

    if not src.exists():
        log.error(f"Source does not exist: {src} — has SFT training completed?")
        sys.exit(1)

    dst.mkdir(parents=True, exist_ok=True)
    log.info(f"[strip] {src} → {dst}")

    index, sharded = _load_index(src)
    weight_map = index["weight_map"]

    shard_to_keys: dict[str, list] = defaultdict(list)
    for name, shard_file in weight_map.items():
        shard_to_keys[shard_file].append(name)

    n_stripped = 0
    new_weight_map = {}

    for shard_file, all_keys in sorted(shard_to_keys.items()):
        keep_keys  = [k for k in all_keys if not _should_strip(k)]
        strip_keys = [k for k in all_keys if     _should_strip(k)]
        n_stripped += len(strip_keys)

        if strip_keys:
            log.info(f"[strip]  {shard_file}: dropping {len(strip_keys)}, keeping {len(keep_keys)}")

        tensors = {}
        with safe_open(str(src / shard_file), framework="pt", device="cpu") as f:
            for k in keep_keys:
                tensors[k] = f.get_tensor(k)

        save_file(tensors, str(dst / shard_file))
        for k in keep_keys:
            new_weight_map[k] = shard_file

    log.info(f"[strip] removed {n_stripped} multimodal tensors")

    new_index = dict(index)
    new_index["weight_map"] = new_weight_map
    (dst / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))

    # Copy all non-weight files
    for f in src.iterdir():
        if f.name.startswith("model.safetensors") or f.is_dir():
            continue
        shutil.copy2(f, dst / f.name)
        log.info(f"[strip]  copied {f.name}")

    # Update config.json
    config_path = dst / "config.json"
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        dropped = [k for k in CONFIG_DROP_KEYS if k in cfg]
        for k in dropped:
            del cfg[k]
        if dropped:
            log.info(f"[strip] config.json: dropped {dropped}")
        try:
            from transformers import Gemma4ForCausalLM  # noqa: F401
            cfg["architectures"] = ["Gemma4ForCausalLM"]
            log.info("[strip] config.json: architectures → ['Gemma4ForCausalLM']")
        except ImportError:
            log.info("[strip] config.json: architectures unchanged (Gemma4ForCausalLM not in transformers)")
        config_path.write_text(json.dumps(cfg, indent=2))

    log.info(f"[strip] DONE — {dst}")


def verify_stripped(src: pathlib.Path, stripped: pathlib.Path):
    """Load both models, run identical prompts, confirm text-tower logits match."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        log.error(f"Missing: {e}")
        sys.exit(1)

    if not stripped.exists():
        log.error(f"Stripped dir not found: {stripped} — run --strip first")
        sys.exit(1)

    log.info("[verify] loading original model (text layers only)…")
    tok = AutoTokenizer.from_pretrained(str(src))

    # Load just enough to get logits — use bfloat16 to save memory
    log.info("[verify] loading original model…")
    orig = AutoModelForCausalLM.from_pretrained(str(src), torch_dtype="auto",
                                                 device_map="cpu")
    log.info("[verify] loading stripped model…")
    stripped_model = AutoModelForCausalLM.from_pretrained(str(stripped),
                                                           torch_dtype="auto",
                                                           device_map="cpu")

    orig.eval()
    stripped_model.eval()

    import torch
    all_match = True
    for prompt in VERIFY_PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            lo = orig(ids).logits[0, -1]
            ls = stripped_model(ids).logits[0, -1]
        max_diff = (lo - ls).abs().max().item()
        top_match = (lo.topk(5).indices == ls.topk(5).indices).all().item()
        ok = max_diff < 1e-3 and top_match
        all_match = all_match and ok
        status = "OK" if ok else "MISMATCH"
        log.info(f"[verify]  {status}  prompt={repr(prompt[:40])}  "
                 f"max_logit_diff={max_diff:.2e}  top5_match={top_match}")

    if all_match:
        log.info("[verify] PASS — stripping did not change text-tower logits. Safe to convert.")
    else:
        log.error("[verify] FAIL — logit mismatch detected. Do NOT proceed to convert.")
        sys.exit(1)


def convert_to_gguf(stripped: pathlib.Path, f16_gguf: pathlib.Path,
                    llamacpp: pathlib.Path):
    if not stripped.exists():
        log.error(f"Stripped dir not found: {stripped} — run --strip first")
        sys.exit(1)
    log.info(f"[convert] converting stripped model: {stripped}")
    _run_convert(stripped, f16_gguf, llamacpp)


def quantize(f16_gguf: pathlib.Path, q4km_gguf: pathlib.Path,
             llamacpp: pathlib.Path):
    if not f16_gguf.exists():
        log.error(f"F16 GGUF not found: {f16_gguf} — run --convert first")
        sys.exit(1)

    if llamacpp == pathlib.Path("__system__"):
        quant_bin_str = "llama-quantize"
    else:
        quant_bin = llamacpp / "build" / "bin" / "llama-quantize"
        if not quant_bin.exists():
            quant_bin = llamacpp / "build" / "llama-quantize"
        if not quant_bin.exists():
            log.error(f"llama-quantize not found under {llamacpp}/build/")
            sys.exit(1)
        quant_bin_str = str(quant_bin)

    cmd = [quant_bin_str, str(f16_gguf), str(q4km_gguf), "Q4_K_M"]
    log.info(f"[quantize] {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        log.error(f"[quantize] failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    size = q4km_gguf.stat().st_size
    log.info(f"[quantize] DONE — {q4km_gguf}  ({_human_bytes(size)})")
    log.info("[quantize] Quick test: llama-cli -m sft_v1_q4km.gguf "
             "-p 'What is Tigrinya?' -n 200 --no-display-prompt")


def main():
    args = parse_args()

    src      = pathlib.Path(args.input)
    stripped = pathlib.Path(args.stripped)
    baseline = pathlib.Path(args.baseline)
    f16_gguf = pathlib.Path(args.f16)
    q4km     = pathlib.Path(args.q4km)

    if args.diagnostic:
        diagnostic(src)
        return

    if args.baseline_convert:
        llamacpp = require_llamacpp(args.llamacpp)
        baseline_convert(src, baseline, llamacpp)
        return

    if args.verify_stripped:
        verify_stripped(src, stripped)
        return

    # Stages that need llama.cpp
    if args.convert or args.quantize or args.all:
        llamacpp = require_llamacpp(args.llamacpp)

    if args.strip or args.all:
        strip_multimodal(src, stripped)

    if args.all:
        verify_stripped(src, stripped)

    if args.convert or args.all:
        convert_to_gguf(stripped, f16_gguf, llamacpp)

    if args.quantize or args.all:
        quantize(f16_gguf, q4km, llamacpp)


if __name__ == "__main__":
    main()
