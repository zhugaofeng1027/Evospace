#!/bin/bash
# Guarded launch for the GPT-5.1 MemBench LowLevel-504 EvolveMem+SG memory phase.
#
# The memory phase is resumable: completed rounds and their API ledgers are
# reused, so a restart after a provider outage continues instead of redoing
# finished work.  The guard waits for a healthy chat completion before each
# launch attempt and gives up after MAX_ATTEMPTS.
set -u

PROJECT_DIR="/Users/zhugaofeng/project/EvolveMemory-cluster"
OUT_DIR="$PROJECT_DIR/exp/gpt51/membench/lowlevel504/seed_20260915"
CONFIG_SUMMARY="$PROJECT_DIR/exp/main result/membench/qwen3.6-flash/lowlevel504/membench_lowlevel504_qwen_evolvemem2_rollout1/native_config_loop/evolution_summary.json"
PY="$PROJECT_DIR/.venv/bin/python"
LOG="$OUT_DIR/launch_guard.log"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-8}"
BACKOFF_SECONDS="${BACKOFF_SECONDS:-120}"

cd "$PROJECT_DIR" || exit 1
mkdir -p "$OUT_DIR"

log() {
  printf '[guard] %s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$1" >>"$LOG"
}

probe() {
  "$PY" - "$PROJECT_DIR/gpt_key.yaml" <<'PY'
import sys

sys.path.insert(0, "/Users/zhugaofeng/project/EvolveMemory-cluster")
from evolvemem.api_cache import make_tracked_llm_call
from run_benchmark import _load_key_config

cfg = dict(_load_key_config(sys.argv[1]))
cfg.update({
    "model": "gpt-5.1",
    "temperature": 0.0,
    "seed": 20260915,
    "cache_bypass": False,
})
call = make_tracked_llm_call(cfg)
out = call([{"role": "user", "content": "Reply with OK."}], 16, 0.0)
print("CHAT_HEALTHY content=", repr(out))
PY
}

run_once() {
  "$PY" scripts/run_membench504_gpt51_sg.py \
    --output-dir "$OUT_DIR" \
    --config-summary "$CONFIG_SUMMARY" \
    --model gpt-5.1 \
    --seed 20260915 \
    --concurrency 8 \
    --locator-concurrency 8 \
    --extraction-concurrency 8 \
    --extraction-batch-size 8 \
    --memory-rounds 3 \
    --no-shadow
}

log "started (max attempts: $MAX_ATTEMPTS)"
attempt=1
while [ "$attempt" -le "$MAX_ATTEMPTS" ]; do
  log "health probe attempt $attempt"
  if ! probe >>"$LOG" 2>&1; then
    log "CHAT_UNHEALTHY; backing off ${BACKOFF_SECONDS}s"
    attempt=$((attempt + 1))
    sleep "$BACKOFF_SECONDS"
    continue
  fi
  log "launching MemBench GPT-5.1 EvolveMem+SG (attempt $attempt)"
  run_once >>"$LOG" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    log "COMPLETE attempt $attempt exited 0"
    exit 0
  fi
  log "COMPLETE-FAILURE attempt $attempt exited $code"
  # A failed process on a healthy gateway is a code or data fault, not an
  # outage: report it instead of burning the remaining launch attempts.
  if probe >>"$LOG" 2>&1; then
    log "gateway healthy after failure; stopping for inspection"
    exit "$code"
  fi
  attempt=$((attempt + 1))
  sleep "$BACKOFF_SECONDS"
done

log "FATAL exhausted $MAX_ATTEMPTS attempts"
exit 1
