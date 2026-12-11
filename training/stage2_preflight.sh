#!/bin/bash
# stage2_preflight.sh — everything Stage 2 needs, checked WITHOUT the GPU
# =============================================================================
# Safe to run while Group E generation is in progress. It reads files, counts
# lines and inspects the argument surface. It does not touch the GPU, does not
# load a model, and does not stop Ollama.
#
# Purpose: when Group E finishes, the only thing left should be typing the
# launch command. Every failure mode that can be found on a cold filesystem
# should be found now, not two minutes into a 17-hour job.
#
#   ./stage2_preflight.sh
#
# The one check it CANNOT do without the GPU is the actual checkpoint load, and
# that is the most dangerous one — Section 90 records `from_pretrained()`
# silently returning zero transformer weights. That is what the 20-step smoke
# run is for, after Group E is done.

set -u
ROOT=${ROOT:-/workspace/atsbaha_tigrinya}
D=$ROOT/sft_data/tigrinya
CK=$ROOT/checkpoints/cpt_combined
fail=0
ok()   { printf "  \033[32mOK\033[0m    %s\n" "$1"; }
bad()  { printf "  \033[31mFAIL\033[0m  %s\n" "$1"; fail=1; }
warn() { printf "  \033[33mWARN\033[0m  %s\n" "$1"; }

echo "════════════════════════════════════════════════════════════════"
echo " 1. Stage 1 checkpoint — the thing Stage 2 resumes from"
echo "════════════════════════════════════════════════════════════════"
if [ -d "$CK/stage1_final" ]; then
  n=$(ls "$CK/stage1_final"/model-*.safetensors 2>/dev/null | wc -l)
  [ "$n" -eq 7 ] && ok "stage1_final: $n safetensors shards" \
                 || bad "stage1_final: $n shards, expected 7"
  for f in config.json model.safetensors.index.json tokenizer.json \
           tokenizer_config.json generation_config.json; do
    [ -s "$CK/stage1_final/$f" ] && ok "stage1_final/$f" || bad "stage1_final/$f missing or empty"
  done
  sz=$(du -sb "$CK/stage1_final" 2>/dev/null | cut -f1)
  echo "        total size: $(numfmt --to=iec "$sz" 2>/dev/null || echo "$sz bytes")"
  # the index must reference exactly the shards present
  python - "$CK/stage1_final" <<'PY'
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
want = sorted(set(idx["weight_map"].values()))
have = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
if want == have:
    print(f"  OK    index references exactly the {len(have)} shards present "
          f"({len(idx['weight_map']):,} tensors)")
else:
    print(f"  FAIL  index/shard mismatch\n        index wants: {want}\n        on disk    : {have}")
    sys.exit(1)
PY
  [ $? -ne 0 ] && fail=1
else
  bad "$CK/stage1_final does not exist"
fi

echo
echo "  Stage 1's trainer_state.json — the only record of what the run cost:"
for c in "$CK"/stage1_ckpts/checkpoint-*/trainer_state.json; do
  [ -f "$c" ] && echo "        $(dirname "$c" | xargs basename)  $(stat -c%s "$c") bytes"
done
echo "        (do not prune stage1_ckpts/ — stage1_final has no trainer_state)"

echo
echo "════════════════════════════════════════════════════════════════"
echo " 2. The 21 native corpus files"
echo "════════════════════════════════════════════════════════════════"
NATIVE=(
  "$D/BBC_Tigrinya/bbc_tigrinya_training_ready.jsonl"
  "$D/BBC_s2/BBC_s2_training_ready.jsonl"
  "$D/Chilot_Laws/chilot_laws_training_ready.jsonl"
  "$D/ERIPM/eripm_tigrinya_training_ready.jsonl"
  "$D/GoodTigrignaBooks_s2/GoodTigrignaBooks_s2_training_ready.jsonl"
  "$D/Haddas_Ertra_OCR/haddas_ertra_ocr_training_ready.jsonl"
  "$D/InternetArchive_s2/InternetArchive_s2_training_ready.jsonl"
  "$D/Orthodox_left_s2/Orthodox_left_s2_training_ready.jsonl"
  "$D/Orthodox_s2/Orthodox_s2_training_ready.jsonl"
  "$D/TGHAT/tghat_training_ready.jsonl"
  "$D/Wikipedia_s2/Wikipedia_s2_training_ready_clean.jsonl"
  "$D/docx_s2/docx_s2_training_ready.jsonl"
  "$D/glocr/glocr_unsegmented_cleaned.jsonl"
  "$D/hplt/hplt_tigrinya_training_ready_v2.jsonl"
  "$D/masakhanews/masakhanews_tigrinya_cleaned.jsonl"
  "$D/news_tigrinya/news_tigrinya.jsonl"
  "$D/telegram_s2/telegram_s2_training_ready.jsonl"
  "$D/various_left_s2/various_left_s2_training_ready.jsonl"
  "$D/various_s2/various_s2_training_ready.jsonl"
  "$D/wikipedia_native/wikipedia_tigrinya_cleaned.jsonl"
  "$D/wurayna_s2/wurayna_s2_training_ready.jsonl"
)
miss=0
for f in "${NATIVE[@]}"; do
  if [ -s "$f" ]; then :; else echo "  FAIL  missing/empty: $f"; miss=1; fail=1; fi
done
[ "$miss" -eq 0 ] && ok "all ${#NATIVE[@]} native files present and non-empty"

# Loadability, not just existence. load_texts opens with utf-8 and swallows
# JSONDecodeError, so a corrupt file loses records silently rather than erroring.
echo "        parsing every file (this is what load_texts will actually get):"
python - "${NATIVE[@]}" <<'PY'
import io, json, sys, os
tot_ok = tot_bad = tot_chars = 0
bom = []
for p in sys.argv[1:]:
    good = bad = chars = 0
    with open(p, "rb") as fh:
        if fh.read(3) == b"\xef\xbb\xbf":
            bom.append(os.path.basename(p))
    # utf-8, NOT utf-8-sig — this reproduces load_texts exactly
    with io.open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            t = (r.get("text") or r.get("content") or "").strip()
            if t:
                good += 1
                chars += len(t)
    tot_ok += good; tot_bad += bad; tot_chars += chars
    flag = f"   <-- {bad} unparseable" if bad else ""
    print(f"          {os.path.basename(p):<48} {good:>8,} texts  "
          f"{chars/1e6:>7.1f} M chars{flag}")
print(f"\n          TOTAL {tot_ok:,} texts, {tot_chars/1e6:,.1f} M chars, "
      f"{tot_bad} unparseable line(s)")
if bom:
    print(f"          NOTE: UTF-8 BOM in {', '.join(bom)} — load_texts opens with")
    print(f"          utf-8 not utf-8-sig, so the FIRST record of each is lost silently.")
# Stage 2 step count at the project's own constants
steps = tot_chars / 1.40 / 4096 / 32
print(f"\n          Stage 2, 1 epoch: {steps:,.0f} steps x 42.9 s = "
      f"{steps*42.9/3600:.1f} h training")
print(f"          + 25 evaluations at --eval-max-chunks 200 ~ 4.3 h")
print(f"          = {steps*42.9/3600 + 4.3:.1f} h total")
PY

echo
echo "════════════════════════════════════════════════════════════════"
echo " 3. Disk — the failure that looks like an OOM but is not"
echo "════════════════════════════════════════════════════════════════"
avail=$(df -B1 --output=avail "$ROOT" 2>/dev/null | tail -1 | tr -d ' ')
echo "        free under $ROOT: $(numfmt --to=iec "$avail" 2>/dev/null || echo "$avail")"
echo
echo "        Stage 2 writes, with save_total_limit=2:"
echo "          2 rolling checkpoints  ~32 GB   (16 GB each: 15.9 GB weights)"
echo "          stage2_final           ~15 GB"
echo "          headroom for a save in flight ~16 GB"
echo "                                 --------"
echo "          required               ~63 GB"
need=$((63 * 1024 * 1024 * 1024))
if [ "${avail:-0}" -gt "$need" ]; then
  ok "sufficient disk"
elif [ "${avail:-0}" -gt $((47 * 1024 * 1024 * 1024)) ]; then
  warn "tight: enough for the checkpoints but little margin for a save in flight"
  echo "        Free space by deleting cpt_smoke/ after the smoke run, or"
  echo "        lower --save-steps so fewer checkpoints coexist."
else
  bad "NOT ENOUGH DISK. A quota failure mid-run raises OSError [Errno 122],"
  echo "        which resembles an OOM kill but is not (see the pitfalls list)."
fi

echo
echo "════════════════════════════════════════════════════════════════"
echo " 4. Scripts and environment"
echo "════════════════════════════════════════════════════════════════"
[ -s "$ROOT/scripts/run_cpt.py" ] && ok "scripts/run_cpt.py ($(stat -c%s "$ROOT/scripts/run_cpt.py") bytes)" \
  || bad "scripts/run_cpt.py missing"
[ -f "$ROOT/sft_data/run_cpt.py" ] && warn "sft_data/run_cpt.py still present — the diverged copy. Rename it."
if [ -x "$ROOT/stage2_pro6000.sh" ]; then ok "stage2_pro6000.sh present and executable"
elif [ -f "$ROOT/stage2_pro6000.sh" ]; then warn "stage2_pro6000.sh present but not executable — chmod +x it"
else bad "stage2_pro6000.sh not uploaded"; fi

echo "        argument surface (argparse only, no model load):"
python "$ROOT/scripts/run_cpt.py" --help 2>&1 | grep -oE -- "--(stage2-only|stage2-epochs|resume-from|resume-stage2|eval-max-chunks|probe-file|native-glob|full-finetune|max-steps|save-steps)" | sort -u | sed 's/^/          /'

python - <<'PY'
import importlib
for m in ("torch", "transformers", "accelerate", "safetensors"):
    try:
        mod = importlib.import_module(m)
        print(f"  OK    {m} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  FAIL  {m}: {e}")
PY

echo
echo "════════════════════════════════════════════════════════════════"
if [ "$fail" -eq 0 ]; then
  echo " READY. When Group E finishes:"
  echo "   tmux kill-session -t ollama && pkill -f 'ollama serve'"
  echo "   # 20-step smoke first — it is the only check of the actual weight load"
  echo "   # eval_loss must land near 1.6072, NOT near 12.4766 (= ln 262144)"
  echo "   EPOCHS=1 EVAL_CHUNKS=200 $ROOT/stage2_pro6000.sh"
else
  echo " NOT READY — fix the FAIL lines above."
fi
echo "════════════════════════════════════════════════════════════════"
exit "$fail"
