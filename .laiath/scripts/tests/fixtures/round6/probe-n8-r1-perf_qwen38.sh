# ANONYMIZED from agent-ac484355806fd9fb9.jsonl:53 (newtest8 r1 driver perf_qwen38.sh heredoc)
#!/usr/bin/env bash
# Usage: perf_qwen38.sh <1k|32k>
# Runs test_perf_sweep_qwen38[<pt>] against a server launched with the
# Q4_K_M-PERF-QWEN38-27B profile argv. Only parses output the base engine
# already produces (perf report JSON), so it runs unchanged at the base commit.
set -uo pipefail
PT="$1"
REPO="${LAIATH_REPO_ROOT:-$PWD}"
PORT="${LAIATH_PORT:-18090}"
MODEL_DIR="${LAIATH_MODEL_DIR:-/opt/laiath-models}"
PROFILE="$REPO/workloads/ci-profiles/Q4_K_M-PERF-QWEN38-27B.json"
EXE="${LAIATH_API_EXE:-$REPO/laiath/target/release/laiath-api}"

(cd "$REPO/laiath" && cargo build --release -p laiath-api -p laiath-engine --features sycl) || exit 2

# Fallback resolution (CI provider dir not available): read the profile JSON directly.
read -r GGUF SARGS < <(python3 - "$PROFILE" "$MODEL_DIR" <<'PY'
import json, sys
p = json.load(open(sys.argv[1])); d = sys.argv[2]
print(f"{d}/{p['model_dir']}/{p['gguf']}", p["server_args"])
PY
)
export LD_LIBRARY_PATH="$(dirname "$EXE")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "SERVER_ARGV --gguf $GGUF --host 127.0.0.1 --port $PORT $SARGS"
# shellcheck disable=SC2086
"$EXE" --gguf "$GGUF" --host 127.0.0.1 --port "$PORT" $SARGS >"${TMPDIR:-/tmp}/perf_qwen38_$PT.server.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
T0=$(date +%s)
for _ in $(seq 1 300); do
  curl -sf --noproxy '*' "http://127.0.0.1:$PORT/ready" >/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server exited early"; exit 3; }
  sleep 2
done
echo "PHASE server-ready $(( $(date +%s) - T0 )).0s"

export LAIATH_WL_REPORT_DIR="${TMPDIR:-/tmp}/perf_qwen38_report_$PT"
rm -rf "$LAIATH_WL_REPORT_DIR"; mkdir -p "$LAIATH_WL_REPORT_DIR"
(cd "$REPO" && python3 -m pytest -s workloads/tests_e2e/test_perf_sweep.py \
  -k "test_perf_sweep_qwen38 and $PT" --base-url "http://127.0.0.1:$PORT/v1")
RC=$?

python3 - "$LAIATH_WL_REPORT_DIR/perf-sweep-${PT}_qwen38.json" <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    c = r["comparison"]
    print(f"PERF decode_tps={c['decode_tps_unthrottled']:.3f} ttft_ms={c['ttft_warm_ms']:.3f}")
    print(f"PERF prompt_tokens={r['phase3_warm']['prompt_tokens']}")
except Exception as e:
    print(f"PERF report unreadable: {e}")
PY
exit $RC
