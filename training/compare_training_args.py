"""
compare_training_args.py — is the new arm trained the same way as the old?
==============================================================================
An ablation is only interpretable if the arms differ in the one thing under
test. The Base + SFT arm is meant to differ from CPT + SFT in its starting
weights and nothing else. That claim is worth checking rather than asserting,
because the training environment has moved since the original run: the recipe
in run_sft asks for `group_by_length=True`, and the transformers now
installed on the server rejects that argument outright.

This script reads the TrainingArguments actually recorded by a completed run
and compares them to what a second run is about to request. It reads them
without torch: torch.save writes a zip whose data.pkl is an ordinary pickle,
and every class it references is replaced by a stub, so the recorded values
come back on any machine.

    python compare_training_args.py --show  checkpoints/sft_v1/final
    python compare_training_args.py --compare checkpoints/sft_v1/final

--show     prints the recipe a finished run used
--compare  prints it beside what run_sft_ABLATION.py would request now,
           flagging every difference and naming which ones change training

Nothing is written and no model is loaded.
"""
import io
import os
import sys
import glob
import argparse

# Arguments whose value changes what the optimiser sees. A difference in any
# of these makes two runs non-comparable, and the reason is given so the
# thesis can state it rather than wave at it.
MATERIAL = {
    "num_train_epochs":            "how many passes over the data",
    "per_device_train_batch_size": "batch composition",
    "gradient_accumulation_steps": "effective batch size",
    "learning_rate":               "step size",
    "warmup_ratio":                "the shape of the opening schedule",
    "warmup_steps":                "the shape of the opening schedule",
    "lr_scheduler_type":           "the shape of the whole schedule",
    "optim":                       "the optimiser itself",
    "optim_args":                  "whether Adafactor honours the given LR",
    "weight_decay":                "regularisation",
    "max_grad_norm":               "gradient clipping",
    "group_by_length":             "which examples share a batch",
    "seed":                        "the data order and every random draw",
    "bf16":                        "numerical precision",
    "fp16":                        "numerical precision",
    "label_smoothing_factor":      "the loss itself",
}

# Some arguments were renamed rather than removed, so an absence is not
# automatically a difference. `group_by_length=True` became
# `train_sampling_strategy="length_grouped"`; a recorded run that carries
# train_sampling_strategy and not group_by_length is telling us which sampler
# it used, not hiding it.
EQUIVALENT = {
    "group_by_length": ("train_sampling_strategy",
                        {"length_grouped": True, "random": False}),
}

# Transformers defaults for the material arguments. Needed for the reverse
# direction: an argument the finished run recorded but the new run does not
# set will fall back to the default, and if the recorded value differs from
# that default the two runs differ -- even though nothing "mismatched".
DEFAULTS = {
    "num_train_epochs": 3.0,
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "learning_rate": 5e-05,
    "warmup_ratio": 0.0,
    "warmup_steps": 0,
    "lr_scheduler_type": "linear",
    "optim": "adamw_torch",
    "optim_args": None,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "group_by_length": False,
    "seed": 42,
    "bf16": False,
    "fp16": False,
    "label_smoothing_factor": 0.0,
}

# Reported for completeness but not treated as making runs incomparable.
COSMETIC = ("output_dir", "logging_steps", "save_strategy", "save_total_limit",
            "eval_strategy", "evaluation_strategy", "report_to",
            "dataloader_num_workers", "run_name", "logging_dir",
            "per_device_eval_batch_size", "gradient_checkpointing")


class _ArgStub(object):
    """Stands in for any class named inside training_args.bin.

    `_stub_args` is a CLASS attribute, not only an instance one, because
    pickle does not always call __init__. An enum such as SchedulerType is
    rebuilt by calling the class, so __init__ runs and the value lands in
    _stub_args. A dataclass such as AcceleratorConfig is rebuilt by creating
    a bare instance and assigning its __dict__, so __init__ never runs at all.
    Without the class-level default, every dataclass field raised
    AttributeError on the way out and the whole file appeared unreadable.
    """
    _stub_args = ()

    def __init__(self, *a, **k):
        object.__setattr__(self, "_stub_args", a)


def _stub_class(module, name):
    return type(str(name), (_ArgStub,), {"__module__": module})


class _ArgUnpickler(__import__("pickle").Unpickler):
    def find_class(self, module, name):
        return _stub_class(module, name)

    def persistent_load(self, pid):
        return None


def _unwrap(v):
    """Turn a stub back into something printable, recursively.

    A stub can be nested inside a list or a dict, so containers are walked
    rather than returned as-is.
    """
    if isinstance(v, _ArgStub):
        args = getattr(v, "_stub_args", ())
        if len(args) == 1 and isinstance(args[0], (str, int, float, bool)):
            return args[0]
        return f"<{type(v).__name__}>"
    if isinstance(v, (list, tuple, set)):
        return type(v)(_unwrap(x) for x in v)
    if isinstance(v, dict):
        return {k: _unwrap(x) for k, x in v.items()}
    return v


def unwrap_all(rec):
    """Unwrap every field, and never let one bad field hide the rest.

    The point of this script is to report a recipe. A field that cannot be
    decoded is worth naming, but it is not worth losing the other seventy.
    """
    out = {}
    for k, v in rec.items():
        try:
            out[k] = _unwrap(v)
        except Exception as e:
            out[k] = f"<unreadable: {type(e).__name__}>"
    return out


def read_training_args(path):
    """Read a training_args.bin without torch installed."""
    import zipfile
    if not zipfile.is_zipfile(path):
        with io.open(path, "rb") as f:
            return dict(getattr(_ArgUnpickler(f).load(), "__dict__", {}))
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("data.pkl")]
        if not names:
            raise ValueError(f"no data.pkl inside {path}")
        obj = _ArgUnpickler(io.BytesIO(z.read(names[0]))).load()
    return dict(getattr(obj, "__dict__", {}))


def find_args_file(where):
    """Accept a checkpoint dir, a run dir, or the file itself."""
    if os.path.isfile(where):
        return where
    direct = os.path.join(where, "training_args.bin")
    if os.path.exists(direct):
        return direct
    hits = sorted(glob.glob(os.path.join(where, "**", "training_args.bin"),
                            recursive=True))
    return hits[0] if hits else None


def requested_now(script):
    """What the training script asks for, read from the script itself.

    Restating the recipe here would create a second copy that drifts from the
    first. Instead the module-level constants and the TrainingArguments call
    are parsed out of the source, so this comparison is wrong only if the
    script is.
    """
    import ast
    src = io.open(script, encoding="utf-8").read()
    tree = ast.parse(src)

    consts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass

    # Two shapes are accepted. run_sft.py builds the arguments
    # directly, `TrainingArguments(a=1, ...)`. run_sft_ABLATION.py routes
    # them through the compatibility filter, `build_training_arguments(dict(
    # a=1, ...))`, and its own `TrainingArguments(**kept)` carries no named
    # keywords at all. Matching only the second would silently parse an empty
    # recipe and then report that everything matches, which is the worst
    # possible outcome for a script whose job is to catch a mismatch.
    call = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and \
                getattr(node.func, "id", None) == "build_training_arguments":
            inner = node.args[0] if node.args else None
            if isinstance(inner, ast.Call) and \
                    getattr(inner.func, "id", None) == "dict":
                call = inner
                break
            if isinstance(inner, ast.Dict):
                call = inner
                break
    if call is None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and \
                    getattr(node.func, "id", None) == "TrainingArguments" and \
                    any(kw.arg for kw in node.keywords):
                call = node
                break
    if call is None:
        raise ValueError(
            f"no TrainingArguments(...) or build_training_arguments(dict(...)) "
            f"call with named arguments found in {script}")

    want = {}
    if isinstance(call, ast.Dict):
        pairs = [(k.value if isinstance(k, ast.Constant) else None, v)
                 for k, v in zip(call.keys, call.values)]
        call = type("_KW", (), {"keywords": [
            type("_K", (), {"arg": k, "value": v})() for k, v in pairs]})()

    for kw in call.keywords:
        if kw.arg is None:
            continue
        try:
            want[kw.arg] = ast.literal_eval(kw.value)
            continue
        except (ValueError, SyntaxError):
            pass
        # args.epochs and friends resolve to the module constant behind the
        # matching command-line default; a bare NAME resolves directly.
        v = kw.value
        if isinstance(v, ast.Name) and v.id in consts:
            want[kw.arg] = consts[v.id]
        elif isinstance(v, ast.Attribute) and \
                getattr(v.value, "id", None) == "args":
            key = {"epochs": "EPOCHS", "batch_size": "BATCH_SIZE",
                   "grad_accum": "GRAD_ACCUM", "lr": "LR"}.get(v.attr)
            if key and key in consts:
                want[kw.arg] = consts[key]
    want.pop("output_dir", None)
    if not want:
        raise ValueError(
            f"parsed zero arguments out of {script}. An empty recipe would "
            f"compare as 'everything matches', so this is an error rather "
            f"than a result.")
    return want


def fmt(v):
    """Canonical form, used for COMPARISON. Never truncate here."""
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def disp(v, width=25):
    """Form used for DISPLAY only.

    Kept separate from fmt() on purpose: truncating the compared string would
    make two different long values, such as two different optim_args, look
    identical.
    """
    s = fmt(v)
    return s if len(s) <= width else s[:width - 1] + "\u2026"


def main():
    p = argparse.ArgumentParser(
        description="Read and compare recorded TrainingArguments.")
    p.add_argument("path", help="checkpoint dir, run dir, or training_args.bin")
    p.add_argument("--show", action="store_true",
                   help="print the recorded recipe")
    p.add_argument("--compare", action="store_true",
                   help="print it beside what the ablation run would request")
    p.add_argument("--all", action="store_true",
                   help="with --show, print every recorded field")
    p.add_argument("--script", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "run_sft_ABLATION.py"),
        help="the training script whose recipe to compare against")
    a = p.parse_args()
    if not (a.show or a.compare):
        p.error("pass --show or --compare")

    path = find_args_file(a.path)
    if path is None:
        print(f"[fatal] no training_args.bin under {a.path}")
        print("[fatal] Trainer writes it beside the checkpoint. If it is not "
              "there, this\n        run's recipe was not recorded and the two "
              "arms cannot be shown\n        to match.")
        return 1

    try:
        rec = unwrap_all(read_training_args(path))
    except Exception as e:
        print(f"[fatal] could not read {path}: {e}")
        return 1

    print("=" * 74)
    print(f" RECORDED RECIPE   {path}")
    print("=" * 74)
    print(f"  fields recorded : {len(rec)}")

    if a.show:
        keys = sorted(rec) if a.all else sorted(
            k for k in rec if k in MATERIAL or k in COSMETIC)
        for k in keys:
            tag = "  *" if k in MATERIAL else "   "
            print(f"{tag} {k:<32} {disp(rec[k], 40)}")
        if not a.all:
            print(f"\n  * changes what the optimiser sees. "
                  f"Pass --all for every field.")
        print("=" * 74)
        return 0

    if not os.path.exists(a.script):
        print(f"[fatal] training script not found: {a.script}")
        print("[fatal] pass --script /path/to/run_sft_ABLATION.py")
        return 1
    try:
        want = requested_now(a.script)
    except Exception as e:
        print(f"[fatal] could not read the recipe from {a.script}: {e}")
        return 1
    print(f"  recipe read from: {a.script}")
    # What the new run will REQUEST is not always what it will GET. The
    # compatibility filter in run_sft_ABLATION.py drops any argument the
    # installed transformers does not accept, and the run then takes that
    # argument's default. Comparing the requested value would report a
    # difference that will not exist in the finished model. Transformers is
    # imported only if it happens to be installed, so this script still runs
    # on a laptop that has no deep-learning stack.
    env_dropped = {}
    try:
        import dataclasses as _dc
        import inspect as _isp
        import transformers as _tf
        from transformers import TrainingArguments as _TA
        accepted = set()
        try:
            accepted |= {f.name for f in _dc.fields(_TA)}
        except TypeError:
            pass
        accepted |= set(_isp.signature(_TA.__init__).parameters)
        for k in sorted(want):
            if k not in accepted:
                env_dropped[k] = (want[k], DEFAULTS.get(k, "(unknown default)"))
        if env_dropped:
            print(f"\n  transformers {_tf.__version__} will DROP these, so the "
                  f"run takes the default:")
            for k, (req, dflt) in env_dropped.items():
                print(f"    {k:<28} requested {fmt(req)}   effective {fmt(dflt)}")
            for k, (_req, dflt) in env_dropped.items():
                if dflt != "(unknown default)":
                    want[k] = dflt
                else:
                    want.pop(k, None)
    except ImportError:
        print("\n  [note] transformers is not installed here, so the comparison "
              "uses the\n         requested values. Run this on the training "
              "server for the\n         effective ones.")

    # Resolve renames before anything is called missing.
    resolved = {}
    for k, (other, mapping) in EQUIVALENT.items():
        if k not in rec and other in rec:
            v = rec[other]
            if v in mapping:
                rec[k] = mapping[v]
                resolved[k] = f"{other}={v!r}"
    if resolved:
        print("\n  resolved by rename:")
        for k, why in sorted(resolved.items()):
            print(f"    {k} read from {why}  ->  {fmt(rec[k])}")

    same, differ, absent = [], [], []
    for k in sorted(want):
        if k not in rec:
            absent.append(k)
        elif fmt(rec[k]) == fmt(want[k]):
            same.append(k)
        else:
            differ.append(k)

    print(f"\n  {'argument':<32}{'recorded':<26}{'about to request'}")
    print("  " + "-" * 70)
    for k in sorted(want):
        r = disp(rec[k]) if k in rec else "(not recorded)"
        w = disp(want[k])
        mark = "  " if k in same else ("!!" if k in MATERIAL else " ~")
        print(f"{mark}{k:<32}{r:<26}{w}")

    print("\n  " + "-" * 70)
    print(f"  identical : {len(same)}")
    print(f"  different : {len(differ)}")
    print(f"  not recorded in the finished run : {len(absent)}")

    material_diff = [k for k in differ if k in MATERIAL]
    material_absent = [k for k in absent if k in MATERIAL]

    # The reverse direction, which a naive comparison misses entirely. An
    # argument the finished run RECORDED but the new run never sets does not
    # show up as a mismatch -- there is nothing to mismatch against. The new
    # run silently takes this transformers' default instead, and if that
    # default differs from what was recorded, the two runs differ.
    #
    # This is not hypothetical: sft_v1 recorded warmup_steps=0.05 alongside
    # warmup_ratio=0.05, and warmup_steps takes precedence over warmup_ratio
    # whenever it is greater than zero.
    reverse = []
    for k in sorted(MATERIAL):
        if k in want or k not in rec or k not in DEFAULTS:
            continue
        if fmt(rec[k]) != fmt(DEFAULTS[k]):
            reverse.append(k)
    if reverse:
        print("\n  RECORDED BUT NOT REQUESTED — the new run takes the default:")
        for k in reverse:
            print(f"    {k:<28} recorded {fmt(rec[k])}   "
                  f"default {fmt(DEFAULTS[k])}")
        print("    Each of these is a difference between the runs even though "
              "nothing\n    mismatched, because the new run never asks for the "
              "recorded value.")

    if material_diff or material_absent or reverse:
        print("\n" + "=" * 74)
        print(" NOT COMPARABLE AS THINGS STAND")
        print("=" * 74)
        for k in material_diff:
            print(f"  {k}")
            print(f"      recorded {fmt(rec[k])}")
            print(f"      about to request {fmt(want[k])}")
            print(f"      this changes {MATERIAL[k]}")
        for k in material_absent:
            print(f"  {k}")
            print(f"      the finished run did not record it; "
                  f"about to request {fmt(want[k])}")
            print(f"      this changes {MATERIAL[k]}")
        for k in reverse:
            print(f"  {k}")
            print(f"      the finished run recorded {fmt(rec[k])}")
            print(f"      the new run does not set it and takes the default, "
                  f"{fmt(DEFAULTS[k])}")
            print(f"      this changes {MATERIAL[k]}")
        print("\n  An ablation attributes a difference in score to the one "
              "thing that\n  differs between arms. Each line above is a second "
              "thing. Either make\n  the new run match, or state the difference "
              "in Section 5.8 and in\n  Appendix A.3 and argue it is immaterial. "
              "Do not leave it unstated.")
    else:
        print("\n  Every argument that changes training matches. The arms "
              "differ only in\n  their starting weights, which is what the "
              "ablation is testing.")
    print("=" * 74)
    return 1 if (material_diff or material_absent or reverse) else 0


if __name__ == "__main__":
    sys.exit(main())
