#!/usr/bin/env bash
# Start laiath-api with the case's exact server.argv/env, drive host_tier_live.py, judge with s7_verdict.py, always kill.
# Usage: run_live.sh <canary|cheap|scaled|full>      |      run_live.sh --selftest
# The argv/env tables below are the testset's server: blocks (V10-V13); keep them in sync (lint rule S3 checks the testset).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
PY="$(command -v python3 || command -v python)"
MODEL_DIR="${LAIATH_MODEL_DIR:-/models}"
GGUF="$MODEL_DIR/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf"
RUST_LOG_VAL="info,laiath_cache::radix=debug,laiath_engine=debug"

if [ "${1:-}" = "--selftest" ]; then
  # Contract check: the launcher builds the argv/env per rung and the stub-driven driver+verdict chain passes.
  out="$(RUNLIVE_DRYRUN=1 bash "$0" scaled 2>&1)" || { echo "LIVE SELFTEST FAIL: dry run: $out"; exit 1; }
  echo "$out" | grep -q '^SERVER_ARGV .*--pool-blocks 320' || { echo "LIVE SELFTEST FAIL: scaled argv: $out"; exit 1; }
  out="$(RUNLIVE_DRYRUN=1 bash "$0" full 2>&1)" || { echo "LIVE SELFTEST FAIL: dry run full: $out"; exit 1; }
  echo "$out" | grep -q -- '--nvme-offload-dir /.*/offload' || { echo "LIVE SELFTEST FAIL: full argv lacks offload dir: $out"; exit 1; }
  echo "$out" | grep -q -- '--max-concurrent 4 --max-ctx 17920 --pool-blocks 1280' || { echo "LIVE SELFTEST FAIL: full argv: $out"; exit 1; }
  "$PY" "$HERE/host_tier_live.py" --selftest >"$SCRATCH/run_live_selftest.$$" 2>&1 || { tail -5 "$SCRATCH/run_live_selftest.$$"; rm -f "$SCRATCH/run_live_selftest.$$"; echo "LIVE SELFTEST FAIL: driver"; exit 1; }
  rm -f "$SCRATCH/run_live_selftest.$$"
  echo "LIVE SELFTEST PASS"
  exit 0
fi

RUNG="${1:?usage: run_live.sh <canary|cheap|scaled|full>}"
PORT=$(( 20000 + ($$ % 20000) ))
WORK="$(mktemp -d "$SCRATCH/live1490.XXXXXX")"
LOG="$WORK/server.log"; REC="$WORK/record.json"
ENV_ARGS=(NO_COLOR=1 RUST_LOG="$RUST_LOG_VAL")
case "$RUNG" in
  canary) ARGV=(--no-mtp --max-concurrent 2 --max-ctx 8192 --pool-blocks 320 --kv-cache-dtype bf16)
          ENV_ARGS+=(LAIATH_KV_HOST_TIER_BYTES=201326592 LAIATH_USM_TRACE=1); MAXCTX=8192 ;;
  cheap|scaled) ARGV=(--no-mtp --max-concurrent 2 --max-ctx 8192 --pool-blocks 320 --kv-cache-dtype bf16)
          ENV_ARGS+=(LAIATH_KV_HOST_TIER_BYTES=201326592 LAIATH_HARD_PIN_BUDGET_BYTES=134217728); MAXCTX=8192 ;;
  full)   mkdir -p "$WORK/offload"
          ARGV=(--no-mtp --max-concurrent 4 --max-ctx 17920 --pool-blocks 1280 --kv-cache-dtype bf16 --nvme-offload-dir "$WORK/offload")
          ENV_ARGS+=(LAIATH_KV_HOST_TIER_BYTES=268435456 LAIATH_HARD_PIN_BUDGET_BYTES=268435456); MAXCTX=17920 ;;
  *) echo "unknown rung $RUNG"; exit 2 ;;
esac
FULL_ARGV=(--gguf "$GGUF" --host 127.0.0.1 --port "$PORT" "${ARGV[@]}")
echo "SERVER_ARGV ${FULL_ARGV[*]}"
echo "SERVER_ENV ${ENV_ARGS[*]}"
if [ -n "${RUNLIVE_DRYRUN:-}" ]; then
  rm -rf "$WORK"; exit 0
fi

if [ -z "${LAIATH_SKIP_BUILD:-}" ]; then bash "$HERE/ensure_build.sh" || { echo "build failed"; exit 1; }; fi
if ! command -v icpx >/dev/null 2>&1 && [ -f /opt/intel/oneapi/setvars.sh ]; then
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
fi
BIN="$REPO/laiath/target/release/laiath-api"
# laiath-api has no rpath: liblaiath_kernels.so / liblaiath_engine.so sit next to it (server_env contract).
export LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SRV_PID=""
cleanup() { [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null && sleep 2 && kill -9 "$SRV_PID" 2>/dev/null; rm -rf "$WORK/offload"; }
trap cleanup EXIT

env "${ENV_ARGS[@]}" "$BIN" "${FULL_ARGV[@]}" >"$LOG" 2>&1 &
SRV_PID=$!
URL="http://127.0.0.1:$PORT"
"$PY" "$HERE/host_tier_live.py" --wait-health "$URL" --timeout 900 --pid "$SRV_PID" || { echo "server did not become healthy"; tail -40 "$LOG"; exit 1; }
"$PY" "$HERE/host_tier_live.py" "$RUNG" --base-url "$URL" --server-log "$LOG" --record "$REC" --max-ctx "$MAXCTX"
DRV=$?
[ "$DRV" -eq 0 ] || { echo "driver exited $DRV"; tail -40 "$LOG"; exit "$DRV"; }
sleep 1
"$PY" "$HERE/s7_verdict.py" --rung "$RUNG" --log "$LOG" --record "$REC"
RC=$?
[ "$RC" -eq 0 ] || { echo "--- server log tail ---"; tail -30 "$LOG"; cp "$LOG" "$REPO/.laiath/tasks/10-16-issue-1490/runs/server-$RUNG.log" 2>/dev/null || true; }
exit "$RC"
