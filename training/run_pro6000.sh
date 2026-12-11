#!/bin/bash
# run_pro6000.sh — CoT and Group E generation on the 96 GB Pro6000
# =============================================================================
# Replaces run_group_e_pro6000.sh and run_generation_4090.sh. The 4090 is
# stopped and kept as a corpus fallback; everything runs here.
#
# STAGES — run in order.
#
#   ./run_pro6000.sh verify        # transfer + environment. Nothing generates.
#   ./run_pro6000.sh preflight     # seconds. No GPU.
#   ./run_pro6000.sh scale         # ~40 min. How many workers this card wants.
#   ./run_pro6000.sh measure-cot-a # ~30 min. CoT, two-call, 40 records.
#   ./run_pro6000.sh measure-cot-b # ~20 min. CoT, qa-pairs, 40 records.
#   ./run_pro6000.sh measure-ge    # ~1h.    Group E, 100 records.
#   ./run_pro6000.sh compare       # seconds.
#   ./run_pro6000.sh produce-cot   # hours.
#   ./run_pro6000.sh produce-ge    # hours to a day.
#
# All measurement stages use --run, not --diagnostic: their records are real,
# kept, and count toward the targets. --diagnostic discards them, which on a
# 32B thinking model is hours of GPU time spent for a number that --run gives
# free.
#
# ─────────────────────────────────────────────────────────────────────────────
# BEFORE ANY OF THIS: THE DAEMON MUST BE SUPERVISED
# ─────────────────────────────────────────────────────────────────────────────
# Section 93.9 records the Ollama daemon terminating on its own, unprompted,
# while holding the model. That is the confirmed cause of the 20,296
# unreachable-endpoint rejections in Group E runs 1 and 2. A foreground
# `ollama serve` in a terminal does not come back.
#
#   ./probe_ollama.sh          # reports what supervises it and with what env
#   sudo cp ollama.service /etc/systemd/system/ && \
#     sudo systemctl daemon-reload && sudo systemctl enable --now ollama
#   ./probe_ollama.sh          # confirm Restart=always and the env took
#
# `verify` refuses to pass until the probe's four conditions hold.
#
# AND NOTE WHY THE ENV LIVES IN THE UNIT, NOT HERE
# ------------------------------------------------
# OLLAMA_NUM_PARALLEL is read by `ollama serve`, not by the client. The
# `export OLLAMA_NUM_PARALLEL=6` in the previous runners was a no-op on any
# systemd host. This script therefore does NOT export it — it reads what the
# server actually has and refuses to run with more client workers than the
# server has slots, because extra threads do not error, they queue, and the
# result measures as "more workers bought nothing".
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── CONFIG ───────────────────────────────────────────────────────────────────
ROOT=${ROOT:-$HOME/tigrinya_gen}
CORPUS=$ROOT/corpus
SCRIPTS=$ROOT/scripts
OUT=$ROOT/out
LOGS=$ROOT/logs
SFT=$ROOT/sft_output
MODEL=${MODEL:-qwen3:32b}
NUM_CTX=${NUM_CTX:-8192}

GE_WORKERS=${GE_WORKERS:-6}          # set from `scale`
COT_WORKERS=${COT_WORKERS:-6}        # set from `scale`
COT_SOURCE=${COT_SOURCE:-two-call}   # set from `compare`
COT_TOTAL=${COT_TOTAL:-1000}
GE_TOTAL=${GE_TOTAL:-5000}
GE_CHUNK=${GE_CHUNK:-500}

SEED_M=${SEED_M:-20260815}
SEED_P=${SEED_P:-20260817}

GEN=$SCRIPTS/generate_group_e.py
MERGE=$SCRIPTS/merge_and_fix_sft.py
G55=$SCRIPTS/generate_sft.py
export OLLAMA_HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}
export TIGRINYA_NUM_CTX=$NUM_CTX     # merge_and_fix_sft.py reads this
mkdir -p "$OUT" "$LOGS"

PRIOR=("$SFT/group_e_conversational.jsonl" "$SFT/group_e_conversational_run2.jsonl")

# ── helpers ──────────────────────────────────────────────────────────────────

server_slots() {
  # Echo the server's real OLLAMA_NUM_PARALLEL, or "unset".
  local pid v
  pid=$(pgrep -f "ollama serve" | head -1 || true)
  [ -z "$pid" ] && { echo "noserver"; return; }
  v=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
      | sed -n 's/^OLLAMA_NUM_PARALLEL=//p' | head -1)
  echo "${v:-unset}"
}

require_slots() {
  # $1 = client workers we are about to use.
  local want=$1 have
  have=$(server_slots)
  case "$have" in
    noserver)
      echo "  FATAL: no 'ollama serve' process. Run ./probe_ollama.sh."
      exit 1 ;;
    unset)
      echo "  WARNING: the server has no OLLAMA_NUM_PARALLEL set, so it is at"
      echo "  its built-in default. Any client worker count above that default"
      echo "  will queue rather than run concurrently, and this run will"
      echo "  measure as if the GPU had saturated when it had not."
      echo "  Set it in the unit file and restart before trusting any timing."
      ;;
    *)
      echo "  server slots: $have, client workers: $want"
      if [ "$want" -gt "$have" ]; then
        echo "  FATAL: more client workers than server slots. The surplus"
        echo "  threads would queue silently. Lower the workers, or raise"
        echo "  OLLAMA_NUM_PARALLEL in the unit and restart the daemon."
        exit 1
      fi ;;
  esac
}

gpu_placement() {
  local ps_out
  ps_out=$(ollama ps 2>/dev/null || true)
  echo "$ps_out" | sed 's/^/    /'
  if echo "$ps_out" | grep -qi "CPU"; then
    echo "    *** MODEL SPLIT ACROSS CPU AND GPU — timing is meaningless ***"
    return 1
  fi
  return 0
}

watchdog() {
  # 96 GB does not make placement self-evident: a model can still be reloaded
  # split after an eviction, and the daemon can still die (93.9). Sample both.
  local logfile=$1
  while true; do
    sleep 300
    { date -Is
      if pgrep -f "ollama serve" >/dev/null; then echo "daemon: alive"
      else echo "daemon: DEAD"; fi
      ollama ps 2>/dev/null || echo "ollama ps failed"
      nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu \
        --format=csv,noheader 2>/dev/null
      echo; } >> "$logfile"
  done
}

start_watchdog() { watchdog "$1" & WPID=$!; trap 'kill ${WPID:-} 2>/dev/null || true' EXIT; }
stop_watchdog()  { kill "${WPID:-}" 2>/dev/null || true; trap - EXIT; }

# ── stages ───────────────────────────────────────────────────────────────────

stage_verify() {
  echo "=== 1. transfer integrity ==="
  if [ -f "$ROOT/corpus_manifest.json" ]; then
    python "$SCRIPTS/verify_transfer.py" check "$CORPUS" \
      -m "$ROOT/corpus_manifest.json" || exit 1
  else
    echo "  NO MANIFEST at $ROOT/corpus_manifest.json"
    echo "  Make one on Windows and upload it alongside the corpus:"
    echo "    python verify_transfer.py make \"F:\\...\\ALL_TRAINING_READY\\tigrinya\" -o corpus_manifest.json"
    echo "  Skipping — but a truncated JSONL loads and parses without complaint,"
    echo "  and the CoT input has failed transfer once already."
  fi

  echo
  echo "=== 2. required files ==="
  local missing=0
  for p in "$CORPUS" "$GEN" "$MERGE" "$G55" \
           "$SFT/group_c_generated_qa.jsonl"; do
    if [ -e "$p" ]; then echo "    OK    $p"; else echo "    MISS  $p"; missing=1; fi
  done
  for p in "${PRIOR[@]}"; do
    [ -e "$p" ] && echo "    OK    $p ($(wc -l < "$p") records)" \
                || echo "    WARN  $p absent — earlier Group E runs cannot be excluded"
  done
  [ "$missing" -eq 0 ] || { echo "  aborting"; exit 1; }

  echo
  echo "=== 3. the CoT input, which has failed transfer before ==="
  local n
  n=$(wc -l < "$SFT/group_c_generated_qa.jsonl")
  echo "    group_c_generated_qa.jsonl: $n records (must be 12926)"
  [ "$n" -eq 12926 ] || { echo "    WRONG COUNT — re-send this file."; exit 1; }

  echo
  echo "=== 4. python client ==="
  python -c "import ollama; print('    ollama', ollama.__version__)" \
    || { echo "    MISSING — pip install ollama. Absent on the 4090, and cost"
         echo "    a full diagnostic run producing 7,492 useless rejections."; exit 1; }

  echo
  echo "=== 5. model ==="
  ollama list | grep -q "${MODEL%%:*}" || { echo "    $MODEL not pulled"; exit 1; }
  ollama list | grep "${MODEL%%:*}" | sed 's/^/    /'

  echo
  echo "=== 6. daemon supervision (93.9) ==="
  local slots
  slots=$(server_slots)
  echo "    OLLAMA_NUM_PARALLEL on the server: $slots"
  local restart
  restart=$(systemctl show ollama -p Restart --value 2>/dev/null \
            || systemctl --user show ollama -p Restart --value 2>/dev/null || echo "")
  echo "    Restart= : ${restart:-<no unit found>}"
  if [ "$restart" != "always" ]; then
    echo
    echo "    *** NOT SUPERVISED WITH Restart=always ***"
    echo "    The daemon has been observed dying on its own while holding the"
    echo "    model. Without automatic restart a multi-hour run will lose its"
    echo "    endpoint and stop. Install ollama.service first."
    echo "    Run ./probe_ollama.sh for the full picture."
    exit 1
  fi
  echo
  echo "  VERIFY PASSED."
}

stage_preflight() {
  echo "=== GPU ==="
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader \
    | sed 's/^/    /'
  echo
  echo "=== dry-prompt diagnostic: no GPU, no Ollama call ==="
  python "$GEN" --diagnostic --dry-prompt --limit 1 \
    --data-dir "$CORPUS" --gen-script "$G55" --target 100 \
    2>&1 | grep -E '^\[init\]|^\[disc\]|^  \[disc\]|WARNING' || true
  echo
  echo "    Every topic must show a non-zero passage count, and"
  echo "    gutenberg_tigrinya.jsonl must be skipped in favour of its"
  echo "    _FILTERED sibling. If it is not, the 93.1 duplicate-source defect"
  echo "    is live and the general pool is half uncleaned."
}

stage_scale() {
  # The one thing 96 GB actually changes is that workers can scale. How far is
  # a property of this card and this model, and every throughput estimate in
  # this project so far has been wrong in both directions. Measure it.
  echo "=== worker scaling sweep, Group E, 20 records per point ==="
  echo "    Memory is not the binding constraint here: qwen3:32b at Q4 is"
  echo "    ~20 GB and each 8k f16 KV slot is ~2 GB, so 8 slots is ~36 GB of"
  echo "    96. Compute is. The sweep finds where added workers stop paying."
  echo
  local slots
  slots=$(server_slots)
  echo "    server slots: $slots  (points above this will queue, not scale)"
  echo
  for w in 1 2 4 8; do
    if [ "$slots" != "unset" ] && [ "$slots" != "noserver" ] \
       && [ "$w" -gt "$slots" ]; then
      echo "--- workers $w: SKIPPED, exceeds server slots ($slots) ---"
      continue
    fi
    local o=$OUT/scale_w${w}.jsonl
    rm -f "$o" "${o%.jsonl}_rejected.jsonl"
    echo "--- workers $w ---"
    ollama stop "$MODEL" 2>/dev/null || true
    sleep 3
    python -u "$GEN" --run \
      --data-dir "$CORPUS" --out "$o" --gen-script "$G55" \
      --model "$MODEL" --target 20 --workers "$w" --num-ctx "$NUM_CTX" \
      --seed $((SEED_M + w)) \
      2>&1 | tee "$LOGS/scale_w${w}.log" \
      | grep -E "wall clock|wall / kept|successful calls" || true
    gpu_placement || true
    echo
  done
  echo "=== summary ==="
  for w in 1 2 4 8; do
    [ -f "$LOGS/scale_w${w}.log" ] || continue
    printf "  workers %-2s  %s\n" "$w" \
      "$(grep 'wall / kept' "$LOGS/scale_w${w}.log" | head -1 | sed 's/^ *//')"
  done
  echo
  echo "  Pick the smallest worker count within ~15% of the best rate."
  echo "  Beyond that you are adding queueing and variance, not throughput."
  echo "  Set GE_WORKERS and COT_WORKERS to it. Note the scale_*.jsonl records"
  echo "  are real and can be merged in; they used distinct seeds."
}

stage_measure_cot() {
  local arm=$1 src=$2
  local o=$SFT/cot_measure_${arm}.jsonl
  echo "=== CoT arm $arm : --cot-source $src, $COT_WORKERS worker(s) ==="
  require_slots "$COT_WORKERS"
  rm -f "$o" "${o%.jsonl}_rejected.jsonl"
  ollama stop "$MODEL" 2>/dev/null || true
  sleep 3
  start_watchdog "$LOGS/cot_measure_${arm}_placement.log"

  # run_cot writes to <sft-dir>/cot_regenerated.jsonl, so each arm gets its own
  # sft-dir view via a symlinked scratch directory. Simpler: run, then rename.
  local scratch=$OUT/cot_arm_$arm
  mkdir -p "$scratch"
  # Clear any previous arm output, or the overwrite guard will (correctly)
  # refuse to run. This is a measurement arm, so discarding its previous
  # attempt is intended; production never does this.
  rm -f "$scratch/cot_regenerated.jsonl" "$scratch/cot_regenerated_rejected.jsonl"
  ln -sf "$SFT/group_c_generated_qa.jsonl" "$scratch/group_c_generated_qa.jsonl"

  python -u "$MERGE" --cot-only \
    --sft-dir "$scratch" \
    --model "$MODEL" \
    --cot-target 40 \
    --cot-min-complexity 0.65 \
    --cot-workers "$COT_WORKERS" \
    --cot-source "$src" \
    2>&1 | tee "$LOGS/cot_measure_${arm}.log"

  stop_watchdog
  [ -f "$scratch/cot_regenerated.jsonl" ] && cp "$scratch/cot_regenerated.jsonl" "$o"
  echo "  arm $arm: $(wc -l < "$o" 2>/dev/null || echo 0) records -> $o"
}

stage_measure_ge() {
  local o=$OUT/group_e_measure.jsonl
  echo "=== Group E measurement: 100 records, $GE_WORKERS worker(s) ==="
  echo "    target 100 is the smallest that reproduces the production format"
  echo "    mix exactly (single 35 / two_turn 35 / three_turn 15 / clarify 5 /"
  echo "    decline 10, zero empty cells). At target 20 both behavioural"
  echo "    formats round to zero and are never generated at all."
  require_slots "$GE_WORKERS"
  local excl=()
  for p in "${PRIOR[@]}"; do [ -f "$p" ] && excl+=("$p"); done
  ollama stop "$MODEL" 2>/dev/null || true
  sleep 3
  start_watchdog "$LOGS/group_e_measure_placement.log"
  python -u "$GEN" --run --resume \
    --data-dir "$CORPUS" --out "$o" --gen-script "$G55" \
    --model "$MODEL" --target 100 --workers "$GE_WORKERS" \
    --num-ctx "$NUM_CTX" --seed "$SEED_M" \
    ${excl[@]+--exclude-from "${excl[@]}"} \
    2>&1 | tee "$LOGS/group_e_measure.log"
  stop_watchdog
}

stage_compare() {
  echo "════════════ CoT arms ════════════"
  for arm in a b; do
    local l=$LOGS/cot_measure_${arm}.log
    [ -f "$l" ] || { echo; echo "--- arm $arm: not run ---"; continue; }
    echo
    echo "--- arm $arm ---"
    grep -E "^\[cot\] (done|reasons|wall|  |projected)|^\[cot\]   " "$l" \
      | sed 's/^/  /' || true
    echo "  placement samples showing CPU or a dead daemon: \
$(grep -ciE 'cpu|DEAD' "$LOGS/cot_measure_${arm}_placement.log" 2>/dev/null || echo 0)"
  done
  echo
  echo "════════════ Group E ════════════"
  if [ -f "$LOGS/group_e_measure.log" ]; then
    sed -n '/^-\{60,\}$/,$p' "$LOGS/group_e_measure.log" \
      | grep -vE '^-{60,}$' | sed 's/^/  /' || true
  else
    echo "  not run"
  fi
  cat <<'NOTE'

════════════ how to read this ════════════

CoT: arm a (two-call) spends two Ollama calls per record — one to invent a
question that requires combining two separate facts, one to reason. Arm b
(qa-pairs) reuses the question already attached to the Group C record, so it
spends one. If b is roughly half the wall clock at a comparable acceptance
rate, it is a free 2x on top of whatever threading bought.

But read the ACCEPTANCE RATE and then read the records, not just the clock.
The reused question is an extractive QA question. If it can be answered by
copying one sentence, the reasoning call will produce reasoning-shaped text
for a question that never needed reasoning — which passes every automated gate
here (length, Ethiopic ratio, not-copied) and fails the only test that matters.
`cot_question_source` is written on every record, so pull ten of each arm and
compare them directly before choosing. This is a judgement you have to make as
a native speaker; the clock cannot make it for you.

Group E: use "wall / kept record", but note it is pessimistic at target 100 —
25 cells of 3-14 records each, and each cell overshoots by roughly one
in-flight call per worker before the executor cancels the rest. Production
cells are 250-850 records where that fixed overhead vanishes. The unbiased
figure is the per-format medians weighted by the production mix, divided by
the 80.6% acceptance rate from 93.3:

    s/record = (0.34*t_single + 0.34*t_two + 0.17*t_three
                + 0.05*t_clarify + 0.10*t_decline) / 0.806

Then set GE_WORKERS, COT_WORKERS and COT_SOURCE and run the produce stages.
NOTE
}

stage_produce_cot() {
  echo "=== CoT production: $COT_TOTAL records, $COT_WORKERS worker(s), $COT_SOURCE ==="
  require_slots "$COT_WORKERS"
  start_watchdog "$LOGS/cot_produce_placement.log"
  local tries=0
  while [ "$tries" -lt 8 ]; do
    tries=$((tries + 1))
    local before
    before=$(wc -l < "$SFT/cot_regenerated.jsonl" 2>/dev/null || echo 0)
    [ "$before" -ge "$COT_TOTAL" ] && break
    echo "--- attempt $tries, $before/$COT_TOTAL held, $(date -Is) ---"
    python -u "$MERGE" --cot-only \
      --sft-dir "$SFT" --model "$MODEL" \
      --cot-target "$COT_TOTAL" --cot-min-complexity 0.65 \
      --cot-workers "$COT_WORKERS" --cot-source "$COT_SOURCE" \
      --cot-resume \
      2>&1 | tee -a "$LOGS/cot_produce.log" || true
      # --cot-resume unconditionally: it is a no-op when the output does not
      # exist yet, and on every attempt after the first it is exactly what is
      # wanted. (Do not write ${before:+--cot-resume} here — `before` is "0" on
      # the first pass, which is a non-empty string, so :+ expands anyway. It
      # would happen to be correct for the wrong reason.)
    local after
    after=$(wc -l < "$SFT/cot_regenerated.jsonl" 2>/dev/null || echo 0)
    if [ "$after" -le "$before" ]; then
      echo "  no progress. Endpoint likely down — check systemctl status"
      echo "  ollama. Sleeping 5 min."
      sleep 300
    fi
  done
  stop_watchdog
  echo "=== CoT done: $(wc -l < "$SFT/cot_regenerated.jsonl" 2>/dev/null || echo 0) records ==="
}

stage_produce_ge() {
  local out=$OUT/group_e_conversational_run3.jsonl
  echo "=== Group E production: $GE_TOTAL records, $GE_WORKERS worker(s) ==="
  require_slots "$GE_WORKERS"
  local excl=()
  for p in "${PRIOR[@]}" "$OUT/group_e_measure.jsonl" \
           "$OUT"/scale_w*.jsonl; do
    # Skip the *_rejected.jsonl siblings the glob also matches: they carry no
    # kept records, so they exclude nothing and only print a misleading
    # "records predate passage_md5" line.
    case "$p" in *_rejected.jsonl) continue ;; esac
    [ -f "$p" ] && excl+=("$p")
  done
  echo "    excluding passages from: ${excl[*]:-none}"
  ollama stop "$MODEL" 2>/dev/null || true
  sleep 3
  start_watchdog "$LOGS/group_e_produce_placement.log"

  local done_n stalls=0
  done_n=$(wc -l < "$out" 2>/dev/null || echo 0)
  [ "$done_n" -gt 0 ] && echo "    resuming from $done_n record(s)"
  while [ "$done_n" -lt "$GE_TOTAL" ]; do
    [ "$stalls" -ge 6 ] && { echo "  STOPPING: 6 stalled chunks. $done_n safe in $out."; break; }
    local want=$(( done_n + GE_CHUNK ))
    [ "$want" -gt "$GE_TOTAL" ] && want=$GE_TOTAL
    echo "--- up to $want, $(date -Is) ---"
    python -u "$GEN" --run --resume \
      --data-dir "$CORPUS" --out "$out" --gen-script "$G55" \
      --model "$MODEL" --target "$want" --workers "$GE_WORKERS" \
      --num-ctx "$NUM_CTX" --seed "$SEED_P" \
      ${excl[@]+--exclude-from "${excl[@]}"} \
      2>&1 | tee -a "$LOGS/group_e_produce.log" || true
    local now
    now=$(wc -l < "$out" 2>/dev/null || echo 0)
    if [ "$now" -le "$done_n" ]; then
      stalls=$((stalls + 1))
      echo "  no progress (stall $stalls/6). Sleeping 5 min."
      sleep 300
    else
      stalls=0
    fi
    done_n=$now
    echo "  total: $done_n / $GE_TOTAL"
  done
  stop_watchdog
  echo "=== done: $done_n records in $out ==="
}

case "${1:-}" in
  verify)         stage_verify ;;
  preflight)      stage_preflight ;;
  scale)          stage_scale ;;
  measure-cot-a)  stage_measure_cot a two-call ;;
  measure-cot-b)  stage_measure_cot b qa-pairs ;;
  measure-ge)     stage_measure_ge ;;
  compare)        stage_compare ;;
  produce-cot)    stage_produce_cot ;;
  produce-ge)     stage_produce_ge ;;
  *) sed -n '5,25p' "$0"; exit 1 ;;
esac
