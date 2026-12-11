#!/bin/bash
# run_group_e_4090.sh — Group E conversational generation on the RTX 4090 (24 GB)
# =============================================================================
# Replaces run_group_e_pro6000.sh. The 96 GB card is not in service, so the
# whole job runs on the 4090 and the plan has to be built around 24 GB rather
# than around 96.
#
# THIS SCRIPT HAS STAGES. Run them in order; do not skip to `produce`.
#
#   ./run_group_e_4090.sh preflight    # seconds, no GPU. Verifies the stack.
#   ./run_group_e_4090.sh measure-a    # ~2-3h. 100 records, 1 worker, f16 KV.
#   ./run_group_e_4090.sh measure-b    # ~1-2h. 100 records, 2 workers, q8_0 KV.
#   ./run_group_e_4090.sh compare      # seconds. Prints both results.
#   ./run_group_e_4090.sh produce      # days. Reads CONFIG below.
#
# measure-a and measure-b both use --run, not --diagnostic: the ~200 records
# they produce are real, kept, and count toward the 5,000. A --diagnostic run
# would throw away 3-5 hours of 4090 time for a number that --run gives free.
#
# WHY --target 100 FOR THE MEASUREMENT
# ------------------------------------
# plan_counts() distributes the target across 25 cells (5 topics x 5 formats).
# At --target 20, ten of those cells round to zero and BOTH behavioural formats
# — clarify and decline — are never generated at all:
#
#     target  single  two_turn  three_turn  clarify  decline  empty cells
#         20       8         8           5        0        0       10/25
#         60      20        20          10        3        7        2/25
#        100      35        35          15        5       10        0/25
#       5000    1700      1700         850      250      500        0/25
#
# 100 is the smallest target that reproduces the production mix exactly. It is
# also the smallest that tells you whether clarify and decline generate
# acceptably at all — which you would otherwise discover on day four.
#
# WHY THE MEASUREMENT HAS TWO ARMS
# --------------------------------
# The open question is whether to accept ~5-6 days on qwen3:32b at one worker,
# or switch to qwen3:14b and admit a generator confound into half of Group E.
# There is a third option that has not been tested: keep qwen3:32b and buy
# concurrency by quantising the KV cache instead of the weights.
#
#   qwen3:32b Q4_K_M weights          ~20.0 GB
#   KV cache, f16, 8192 ctx, 1 slot    ~2.0 GB   -> ~22.0 GB   fits
#   KV cache, f16, 8192 ctx, 2 slots   ~4.1 GB   -> ~24.1 GB   does NOT fit
#   KV cache, q8_0, 8192 ctx, 2 slots  ~2.1 GB   -> ~22.1 GB   should fit
#
# Those are arithmetic, not measurements, which is why measure-b exists. If it
# holds 100% GPU the wall clock roughly halves and the 14b question disappears.
# If it splits to CPU, you have measured that rather than assumed it, and
# measure-a's number stands.
#
# ─────────────────────────────────────────────────────────────────────────────
# READ THIS BEFORE ANYTHING ELSE: OLLAMA_NUM_PARALLEL IS A SERVER VARIABLE
# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA_NUM_PARALLEL, OLLAMA_KV_CACHE_TYPE and OLLAMA_FLASH_ATTENTION are read
# by `ollama serve`, NOT by the client. Exporting them in the shell that runs
# the Python script has no effect whatsoever unless that same shell started the
# server. If Ollama was installed the normal way it runs under systemd, and the
# `export OLLAMA_NUM_PARALLEL=1` in the previous runners was a no-op.
#
# That matters here specifically. Section 93.5 attributes the 18%/82% CPU/GPU
# split to num_ctx being left at 32,768, and sets it explicitly — correctly,
# because num_ctx IS a client-side request option and does take effect. But the
# accompanying "parallel slots reduced to 1" was done by shell export. If the
# server never saw it, the slot count is still whatever the server defaults to,
# and the KV cache is still being multiplied by that number. The context fix
# alone may therefore not be sufficient.
#
# `preflight` reads the server process's actual environment out of /proc and
# tells you what it is really running with. Do not skip it.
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

# Set these from the `compare` output before running `produce`.
PROD_WORKERS=${PROD_WORKERS:-1}
PROD_CHUNK=${PROD_CHUNK:-500}      # records per chunk; each is resumable
PROD_TOTAL=${PROD_TOTAL:-5000}

# Distinct seeds per arm. The pool is shuffled by seed and jobs drawn from the
# head, so two arms at the same seed would contend for the same passages.
SEED_A=${SEED_A:-20260815}
SEED_B=${SEED_B:-20260816}
SEED_P=${SEED_P:-20260817}

GEN=$SCRIPTS/generate_group_e.py
G55=$SCRIPTS/generate_sft.py
export OLLAMA_HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}
mkdir -p "$OUT" "$LOGS"

PRIOR=("$SFT/group_e_conversational.jsonl" "$SFT/group_e_conversational_run2.jsonl")

# ── helpers ──────────────────────────────────────────────────────────────────

server_env() {
  # The only trustworthy source for what the server is running with.
  local pid
  pid=$(pgrep -f "ollama serve" | head -1 || true)
  if [ -z "$pid" ]; then
    echo "    (no 'ollama serve' process found — is it running under a"
    echo "     different command line, or in a container?)"
    return
  fi
  echo "    server pid $pid"
  if ! tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep '^OLLAMA_' | sed 's/^/    /'; then
    echo "    (no OLLAMA_* variables set on the server process — every one of"
    echo "     them is at its built-in default, whatever this shell exports)"
  fi
}

gpu_placement() {
  # `ollama ps` PROCESSOR column reads "100% GPU" when resident, or
  # "NN%/NN% CPU/GPU" when split. A split is the silent failure from 93.5.
  local ps_out
  ps_out=$(ollama ps 2>/dev/null || true)
  echo "$ps_out"
  if echo "$ps_out" | grep -qi "CPU"; then
    echo
    echo "  *** MODEL IS SPLIT ACROSS CPU AND GPU ***"
    echo "  This does not raise an error. It is simply several times slower,"
    echo "  and any timing measured in this state is meaningless. Stop, lower"
    echo "  NUM_CTX (try 6144) or the server's parallel slot count, and restart."
    return 1
  fi
  return 0
}

watchdog() {
  # Sample placement every 10 min for the life of a run. A model that starts
  # resident can still be evicted and reloaded split; a single check at the
  # start does not cover a multi-hour job.
  local logfile=$1
  while true; do
    sleep 600
    { date -Is; ollama ps 2>/dev/null; nvidia-smi \
        --query-gpu=memory.used,memory.total,utilization.gpu \
        --format=csv,noheader 2>/dev/null; echo; } >> "$logfile"
  done
}

require_files() {
  local missing=0
  for p in "$CORPUS" "$GEN" "$G55"; do
    if [ -e "$p" ]; then echo "    OK    $p"; else echo "    MISS  $p"; missing=1; fi
  done
  for p in "${PRIOR[@]}"; do
    if [ -e "$p" ]; then echo "    OK    $p ($(wc -l < "$p") records)"
    else echo "    WARN  $p absent — earlier runs cannot be excluded"; fi
  done
  [ "$missing" -eq 0 ] || { echo "  aborting: required paths missing"; exit 1; }
}

# ── stages ───────────────────────────────────────────────────────────────────

stage_preflight() {
  echo "=== 1. files ==="
  require_files

  echo
  echo "=== 2. python client ==="
  python -c "import ollama, sys; print('    ollama client', ollama.__version__)" \
    || { echo "    MISSING. pip install ollama — this is what produced 7,492"
         echo "    'ollama_error' rejections in the run described in 93.2."; exit 1; }

  echo
  echo "=== 3. model ==="
  ollama list | grep -q "${MODEL%%:*}" || { echo "    $MODEL not pulled"; exit 1; }
  ollama list | grep "${MODEL%%:*}" | sed 's/^/    /'

  echo
  echo "=== 4. GPU ==="
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader \
    | sed 's/^/    /'

  echo
  echo "=== 5. what the SERVER is actually configured with ==="
  server_env
  echo
  echo "    If OLLAMA_NUM_PARALLEL does not appear above, the server is using"
  echo "    its default slot count and every KV-cache calculation in the"
  echo "    project log that assumes 1 slot is wrong. To fix it under systemd:"
  echo "      sudo systemctl edit ollama"
  echo "        [Service]"
  echo "        Environment=\"OLLAMA_NUM_PARALLEL=1\""
  echo "      sudo systemctl restart ollama"
  echo "    Then re-run preflight and confirm it appears."

  echo
  echo "=== 6. dry-prompt diagnostic (no GPU, no Ollama call) ==="
  python "$GEN" --diagnostic --dry-prompt --limit 1 \
    --data-dir "$CORPUS" --gen-script "$G55" --target 100 \
    2>&1 | grep -E '^\[init\]|^\[disc\]|^  \[disc\]|WARNING' || true
  echo
  echo "    Check above: every topic has a non-zero passage count, and"
  echo "    gutenberg_tigrinya.jsonl is skipped in favour of its _FILTERED"
  echo "    sibling. If the raw file is NOT skipped, the 93.1 duplicate-source"
  echo "    defect is still live and the general pool is half uncleaned."
}

measure() {
  local arm=$1 workers=$2 seed=$3 kv=$4
  local out="$OUT/group_e_measure_${arm}.jsonl"
  local log="$LOGS/group_e_measure_${arm}.log"
  local wlog="$LOGS/group_e_measure_${arm}_placement.log"

  echo "=== measure-$arm : $workers worker(s), KV $kv, num_ctx $NUM_CTX ==="
  echo
  if [ "$kv" != "f16" ]; then
    echo "  This arm needs the SERVER started with:"
    echo "    OLLAMA_FLASH_ATTENTION=1  OLLAMA_KV_CACHE_TYPE=$kv"
    echo "    OLLAMA_NUM_PARALLEL=$workers"
    echo "  Confirming what the server actually has:"
    server_env
    echo
    echo "  If those are absent the arm is invalid — it will just repeat"
    echo "  measure-a with extra client threads contending for one slot."
    if [ -t 0 ]; then
      ok=""
      read -r -p "  Server configured as above? [y/N] " ok || true
      [ "$ok" = "y" ] || { echo "  stopping."; exit 1; }
    else
      echo "  (non-interactive: proceeding. Verify the server env above"
      echo "   yourself — an unconfigured arm b produces a valid-looking"
      echo "   number that measures the wrong thing.)"
    fi
  fi

  local mexcl=()
  for p in "${PRIOR[@]}"; do [ -f "$p" ] && mexcl+=("$p"); done
  # Arm b must also exclude arm a, or the two arms measure overlapping passages.
  [ "$arm" = "b" ] && [ -f "$OUT/group_e_measure_a.jsonl" ] \
    && mexcl+=("$OUT/group_e_measure_a.jsonl")

  # A resident model keeps the context and cache type it was loaded with.
  ollama stop "$MODEL" 2>/dev/null || true
  sleep 3

  echo "  starting placement watchdog -> $wlog"
  watchdog "$wlog" & local wpid=$!
  trap 'kill '"$wpid"' 2>/dev/null || true' EXIT

  python -u "$GEN" --run \
    --data-dir "$CORPUS" \
    --out "$out" \
    --gen-script "$G55" \
    --model "$MODEL" \
    --target 100 \
    --workers "$workers" \
    --num-ctx "$NUM_CTX" \
    --seed "$seed" \
    --resume \
    ${mexcl[@]+--exclude-from "${mexcl[@]}"} \
    2>&1 | tee "$log" &
  local ppid=$!

  # Placement must be checked while the model is loaded, not before.
  sleep 120
  echo
  echo "  --- placement check, 2 min in ---"
  gpu_placement || true
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu \
    --format=csv,noheader | sed 's/^/  /'
  echo "  --------------------------------"
  echo
  wait $ppid
  kill $wpid 2>/dev/null || true
  trap - EXIT

  echo
  echo "  arm $arm complete. Records: $(wc -l < "$out" 2>/dev/null || echo 0)"
}

stage_compare() {
  echo "=== measurement results ==="
  for arm in a b; do
    local log=$LOGS/group_e_measure_${arm}.log
    [ -f "$log" ] || { echo; echo "--- arm $arm: not run ---"; continue; }
    echo
    echo "--- arm $arm ---"
    sed -n '/^-\{60,\}$/,$p' "$log" | grep -vE '^-{60,}$' || true
    echo "  placement samples showing a CPU split: \
$(grep -ci 'cpu' "$LOGS/group_e_measure_${arm}_placement.log" 2>/dev/null || echo 0)"
  done
  cat <<'NOTE'

DECISION RULE
-------------
Use "wall / kept record" from each arm, but correct it first. At --target 100
the plan has 25 cells of 3-14 records each, and each cell overshoots its quota
by roughly one in-flight call per worker before the executor can cancel the
rest. Measured on a stub at 1 worker this was ~1 wasted call per cell, so a
target-100 run overstates seconds-per-record by very roughly 10-25% relative to
the production run, whose cells are 250-850 records and where the same overhead
is negligible.

The unbiased figure is the per-format median latency, weighted by the
production mix and divided by the acceptance rate:

    s/record = (0.34*t_single + 0.34*t_two + 0.17*t_three
                + 0.05*t_clarify + 0.10*t_decline) / 0.806

where t_* are the per-format medians printed in the summary, and 0.806 is the
corrected acceptance rate from Section 93.3. Compute both; they should bracket
the truth. Extrapolate 5,000 records from the weighted figure.

THEN:
  - If arm b held 100% GPU throughout and is materially faster, use it.
    PROD_WORKERS=2, server at OLLAMA_KV_CACHE_TYPE=q8_0. No confound.
  - If arm b split to CPU at any sample, discard it. Use arm a.
  - Only if arm a alone projects past what you can afford is qwen3:14b worth
    considering — and note that `generated_by` is recorded per record, so a
    mixed generator is a labelled covariate you can stratify the native-speaker
    audit by, not an unrecoverable confound. It is still worse than not mixing.
NOTE
}

stage_produce() {
  local out=$OUT/group_e_conversational_run3.jsonl

  # --exclude-from aborts on a missing path, so build the list from files that
  # actually exist. measure-b may legitimately never have been run.
  local excl=()
  for p in "${PRIOR[@]}" "$OUT/group_e_measure_a.jsonl" \
           "$OUT/group_e_measure_b.jsonl"; do
    [ -f "$p" ] && excl+=("$p")
  done
  echo "    excluding passages used by: ${excl[*]:-none}"

  echo "=== production: $PROD_TOTAL records, $PROD_WORKERS worker(s) ==="
  echo "    output : $out"
  echo "    chunks : $PROD_CHUNK records each, resumable"
  echo
  server_env
  echo
  ollama stop "$MODEL" 2>/dev/null || true
  sleep 3

  watchdog "$LOGS/group_e_produce_placement.log" & local wpid=$!
  trap 'kill '"$wpid"' 2>/dev/null || true' EXIT

  # Chunking is belt-and-braces on top of the generator's own append-as-you-go
  # writing. Every record is already durable the moment it is produced, and
  # --resume recovers exactly; the chunk loop exists so that a stall aborts
  # and restarts a bounded amount of work automatically rather than waiting
  # for a human to notice.
  local done_n=0 chunk_i=0 stalls=0
  done_n=$(wc -l < "$out" 2>/dev/null || echo 0)
  [ "$done_n" -gt 0 ] && echo "    resuming from $done_n existing record(s)"
  while [ "$done_n" -lt "$PROD_TOTAL" ]; do
    if [ "$stalls" -ge 6 ]; then
      echo
      echo "  STOPPING: 6 consecutive chunks made no progress (~30 min of"
      echo "  retries). The endpoint is down, not slow. $done_n record(s) are"
      echo "  safe in $out — restart this stage once Ollama is back."
      break
    fi
    chunk_i=$((chunk_i + 1))
    local want=$(( done_n + PROD_CHUNK ))
    [ "$want" -gt "$PROD_TOTAL" ] && want=$PROD_TOTAL

    echo
    echo "--- chunk $chunk_i : up to $want total, $(date -Is) ---"
    if ! python -u "$GEN" --run --resume \
        --data-dir "$CORPUS" \
        --out "$out" \
        --gen-script "$G55" \
        --model "$MODEL" \
        --target "$want" \
        --workers "$PROD_WORKERS" \
        --num-ctx "$NUM_CTX" \
        --seed "$SEED_P" \
        ${excl[@]+--exclude-from "${excl[@]}"} \
        2>&1 | tee -a "$LOGS/group_e_produce.log"; then
      echo "  chunk $chunk_i exited non-zero — retrying after 5 min"
    fi

    local now
    now=$(wc -l < "$out" 2>/dev/null || echo 0)
    if [ "$now" -le "$done_n" ]; then
      stalls=$((stalls + 1))
      echo "  no progress in chunk $chunk_i ($now records, stall $stalls/6)."
      echo "  Endpoint is probably down. Sleeping 5 min before retry."
      sleep 300
    else
      stalls=0
    fi
    done_n=$now
    echo "  total so far: $done_n / $PROD_TOTAL"
  done

  kill $wpid 2>/dev/null || true
  trap - EXIT
  echo
  echo "=== done: $(wc -l < "$out") records in $out ==="
  echo "NEXT: merge run1 + run2 + measure_a + measure_b + run3, then dedupe on"
  echo "passage_md5. A residual collision with runs 1 and 2 is expected — those"
  echo "969 records predate the field and cannot be excluded by hash."
}

case "${1:-}" in
  preflight) stage_preflight ;;
  measure-a) measure a 1 "$SEED_A" f16 ;;
  measure-b) measure b 2 "$SEED_B" q8_0 ;;
  compare)   stage_compare ;;
  produce)   stage_produce ;;
  *) sed -n '3,20p' "$0"; exit 1 ;;
esac
