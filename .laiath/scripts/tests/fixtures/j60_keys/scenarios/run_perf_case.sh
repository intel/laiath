#!/usr/bin/env bash
# Usage: run_perf_case.sh 'test_perf_sweep_qwen38[1k]'   |   run_perf_case.sh --selftest
# Starts laiath-api with the Q4_K_M-PERF-QWEN38-27B profile argv (== V15/V16 server.argv), runs the perf-sweep
# pytest case, saves metrics + greedy output. LAIATH_VALIDATION_ROLE=base -> writes baselines/<id>.json;
# otherwise compares to it via perf_compare.py (PERF_RATIO / QUALITY_MATCH).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE" && git rev-parse --show-toplevel)"
# Tree-independent default: --at-base runs in a separate synced tree (<repo>-base), so a baseline under the
# task dir would be invisible to the HEAD run.
BASELINES="${BASELINE_DIR:-${HOME:-/tmp}/.cache/laiath-validation-baselines/$(basename "$(cd "$HERE/.." && pwd)")}"

# 'test_perf_sweep_qwen38[1k]' -> id 'qwen38_1k'
case_id() { printf '%s' "$1" | sed -E 's/^test_perf_sweep_//; s/\[([^]]*)\]$/_\1/'; }

# finish <metrics.json> <quality.json|-> <id> <role>
finish() {
  local metrics="$1" quality="$2" id="$3" role="$4" out="$BASELINES/$3.json"
  mkdir -p "$BASELINES"
  if [ "$role" = base ]; then
    python3 "$HERE/perf_compare.py" extract "$metrics" "$quality" "$out" || return 1
    echo "BASELINE_WRITTEN $out"
    return 0
  fi
  if [ ! -f "$out" ]; then echo "NO_BASELINE $out (run --at-base first)"; return 1; fi
  local head; head="$(mktemp -p "$SCRATCH")"
  python3 "$HERE/perf_compare.py" extract "$metrics" "$quality" "$head" || return 1
  python3 "$HERE/perf_compare.py" compare "$out" "$head"
  local rc=$?; rm -f "$head"; return $rc
}

if [ "${1:-}" = "--selftest" ]; then
  T="$(mktemp -d -p "$SCRATCH")"; BASELINES="$T/b"
  [ "$(case_id 'test_perf_sweep_qwen38[32k]')" = qwen38_32k ] || { echo "SELFTEST FAIL case_id"; exit 1; }
  python3 "$HERE/perf_compare.py" --selftest >/dev/null || exit 1
  echo '{"comparison":{"decode_tps_unthrottled":4.0,"ttft_warm_ms":500.0},"phase5_radix_hit":{"output_text":"abc"}}' > "$T/m.json"
  finish "$T/m.json" - qwen38_1k base >/dev/null || { echo "SELFTEST FAIL base"; exit 1; }
  finish "$T/m.json" - qwen38_1k head | grep -q 'QUALITY_MATCH identical' || { echo "SELFTEST FAIL head"; exit 1; }
  echo '{"comparison":{"decode_tps_unthrottled":4.0,"ttft_warm_ms":500.0},"phase5_radix_hit":{"output_text":"abd"}}' > "$T/m2.json"
  if finish "$T/m2.json" - qwen38_1k head >/dev/null; then echo "SELFTEST FAIL differs not detected"; exit 1; fi
  bash -n "$0" || exit 1
  echo "PERF WRAPPER SELFTEST PASS"
  exit 0
fi

NODE="${1:?usage: run_perf_case.sh 'test_perf_sweep_qwen38[1k]'}"
ID="$(case_id "$NODE")"
ROLE="${LAIATH_VALIDATION_ROLE:-head}"
BIN="${LAIATH_API_BIN:-$ROOT/laiath/target/release/laiath-api}"
GGUF="${LAIATH_MODEL_DIR:-/models}/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf"
PORT="$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')"
WORK="$(mktemp -d -p "$SCRATCH")"; LOG="$WORK/server.log"
ARGV=(--no-mtp --max-concurrent 1 --max-ctx 37888 --kv-cache-dtype bf16)
echo "SERVER_ARGV ${ARGV[*]} (role=$ROLE)"
# The GPU sync ships source only (role=base syncs into a separate, never-built tree): build the synced tree
# unless a prebuilt binary is supplied. Same contract as run_live.sh.
if [ -z "${LAIATH_API_BIN:-}" ] && [ -z "${LAIATH_SKIP_BUILD:-}" ]; then
  bash "$HERE/ensure_build.sh" || { echo "build failed"; exit 1; }
fi
if ! command -v icpx >/dev/null 2>&1 && [ -f /opt/intel/oneapi/setvars.sh ]; then
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
fi
# laiath-api has no rpath: liblaiath_kernels.so / liblaiath_engine.so sit next to it (server_env contract).
export LD_LIBRARY_PATH="$(dirname "$BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$BIN" --gguf "$GGUF" --host 127.0.0.1 --port "$PORT" "${ARGV[@]}" >"$LOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
for _ in $(seq 1 300); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 $SPID 2>/dev/null || { echo "server died"; tail -30 "$LOG"; exit 1; }
  sleep 2
done
grep -E '\[kv_host_tier\]|\[kv_pool\]' "$LOG" | sed 's/^.*\(\[kv_\)/\1/'

cd "$ROOT"
export LAIATH_WL_REPORT_DIR="$WORK/report"; mkdir -p "$LAIATH_WL_REPORT_DIR"
python3 -m pytest "workloads/tests_e2e/test_perf_sweep.py::$NODE" --base-url "http://127.0.0.1:$PORT/v1" -v 2>&1 | tee "$WORK/pytest.log"
PRC=${PIPESTATUS[0]}
LABEL="$(printf '%s' "$NODE" | sed -E 's/.*\[([^]]*)\]/\1/')"
STEM="perf-sweep-${LABEL}_qwen38"
M="$LAIATH_WL_REPORT_DIR/$STEM.json"; Q="$LAIATH_WL_REPORT_DIR/quality-$STEM.json"
[ -f "$Q" ] || Q=-
if [ ! -f "$M" ]; then echo "no metrics file $M"; exit 1; fi
cp "$M" "$WORK/metrics-$ID.json"; echo "METRICS_SAVED $WORK/metrics-$ID.json"
finish "$M" "$Q" "$ID" "$ROLE"; FRC=$?
[ "$PRC" -eq 0 ] && [ "$FRC" -eq 0 ]
