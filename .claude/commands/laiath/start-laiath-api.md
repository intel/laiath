---
description: "Start an already-built laiath-api HTTP server with Windows/Linux environment setup, KV-cache hygiene, and readiness checks."
---

# Start LAIATH API Runbook

Operational entry point for **starting** an already-built `laiath-api` HTTP server (use `/laiath:build-laiath-api` first if `laiath-api` or `laiath_engine` is missing or stale).

**Slash command**: `/laiath:start-laiath-api [--gguf <path>] [--port <N>] [--max-concurrent <N>] [--max-ctx <N>] [--max-tokens <N>] [--no-mtp] [--kv-cache-dtype <T>] [--prefill-chunk-size <N>] [--disable-cb] [--clean-kv-cache | --keep-kv-cache] [--smoke]`

> For flags outside the common set (`--pool-cushion`, `--pool-blocks`, `--gdn-snapshot-slots`, `--gdn-snapshot-policy`, `--nvme-offload-dir`, etc.), pass `RAW_SERVER_ARGS` (Step 0) or check `laiath-api.exe --help` / `crates/laiath-api/src/bin/laiath-api.rs`.

---

## The four footguns (read before launching)

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | Immediate exit `-1073741515` (`0xC0000135` `STATUS_DLL_NOT_FOUND`) after `setvars.bat` | `setvars.bat` dispatcher broken on 2026.1 layout | Skip `setvars.bat`; append `oneAPI/<component>/latest/bin` dirs directly in `run_laiath_api.bat` (Step 0). |
| 2 | `api-ms-win-*.dll` missing / `STATUS_DLL_NOT_FOUND` when invoking `cmd.exe` from git-bash | MSYS strips `%SystemRoot%\System32` from `PATH` | Restore `%SystemRoot%\System32;...` at top of `run_laiath_api.bat` (Step 0). |
| 3 | Recent `laiath-engine` / `laiath-engine-base` edits missing at runtime | `cargo build -p laiath-api` does not rebuild `laiath_engine.dll` cdylib | Build both `-p laiath-api -p laiath-engine --features sycl,http` or run `/laiath:build-laiath-api`. |
| 4 | First HTTP request returns `HTTP 404` `model_not_found` (or `HTTP 403` from the Python `urllib` default User-Agent) | Request used `"model": "default"`, which is not a served id | Query `curl http://127.0.0.1:<port>/v1/models` for the canonical GGUF-stem model ID and use `curl`; or run `tools/server/laiath_server.sh probe`. |

---

## Agent launch rule

Owner of the launch and probe rule for every agent type (registry ids `P-LAUNCH-LIBPATH`, `P-MODEL-ID-UNSERVED`, `P-SMOKE-FIRST`).

- Never hand-write a server launch or a probe request. Use `tools/server/laiath_server.sh start|probe|smoke|stop` (it wraps `tools/server/lib_laiath_server.sh`): it puts `target/release` on the library path, waits for `/ready`, reads the served model id from `/v1/models` (never send `"model": "default"`, which returns 404 `model_not_found`), aborts on the first non-200 chat response (exit 4; exit 3 when no id is served), allows one server at a time and kills it on exit.
- Before any run that takes more than a few minutes, run `tools/server/laiath_server.sh smoke <gguf>` once in the foreground (start, one request, stop). It prints `SMOKE-OK model=<id>` and writes a marker under `.laiath/tmp/shared/smoke/`.
- A binary built after the rpath change finds `liblaiath_kernels.so` through rpath `$ORIGIN`. An older binary does not (exit 127, `liblaiath_kernels.so` not found): a hand launch must put the executable directory on `LD_LIBRARY_PATH`.

---

## Required context `[AI]`

- `LAIATH_WS="${LAIATH_WS:-$(git rev-parse --show-toplevel)/laiath}"` (current repo checkout, never a sibling clone).
- `LAIATH_ONEAPI` — Windows default `C:/Program Files (x86)/Intel/oneAPI`.
- `LAIATH_GGUF` — default `$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (`LAIATH_MODEL_DIR` is the model root and has no default: with neither `LAIATH_GGUF` nor `LAIATH_MODEL_DIR` set, stop on `LAIATH_MODEL_DIR unset`); stop on `MISSING: $GGUF`.
- Defaults: `--port 18090`, `--max-concurrent 2`, `--max-ctx 4096`, `--max-tokens 64`, `--kv-cache-dtype bf16`, `--prefill-chunk-size 0` (auto: qwen35moe→4096, gemma4→2048, others→512; check `debug_decision_tree` Branch E for chunk-boundary bugs), `MTP_FLAG=--no-mtp`, `LAIATH_DISABLE_CB=0`.

---

## Step 0 — Generate the launch wrapper `[AI]`

Write `$LAIATH_WS/run_laiath_api.bat` (`RAW_SERVER_ARGS` skips fixed flags for exact CI-profile launches):

```bat
@echo off
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0;%PATH%"
set "ONEAPI=C:\Program Files (x86)\Intel\oneAPI"
set "PATH=%ONEAPI%\compiler\latest\bin;%ONEAPI%\dnnl\latest\bin;%ONEAPI%\mkl\latest\bin;%ONEAPI%\tbb\latest\bin;%ONEAPI%\ocloc\latest\bin;%ONEAPI%\umf\latest\bin;%ONEAPI%\tcm\latest\bin;%ONEAPI%\ipp\latest\bin;%ONEAPI%\ippcp\latest\bin;%PATH%"
cd /d "%~dp0"
set RUST_LOG=info
set LAIATH_LOG_FORMAT=text
echo [start-laiath-api] LAIATH_DISABLE_CB=%LAIATH_DISABLE_CB% kv_dtype=%KV_DTYPE% raw_args=%RAW_SERVER_ARGS%
if defined RAW_SERVER_ARGS (
  target\release\laiath-api.exe --gguf %GGUF% --host 127.0.0.1 --port %PORT% --enable-admin %RAW_SERVER_ARGS%
) else (
  target\release\laiath-api.exe --gguf %GGUF% --max-ctx %MAX_CTX% --max-concurrent %MAX_CONCURRENT% --max-tokens %MAX_TOKENS% --kv-cache-dtype %KV_DTYPE% --prefill-chunk-size %PREFILL_CHUNK_SIZE% --host 127.0.0.1 --port %PORT% --enable-admin %MTP_FLAG%
)
REM --enable-admin mounts /shutdown and /v1/admin/*: drop it when nothing will call admin routes; never combine it with a non-loopback --host unless the network is trusted. A non-loopback --host also needs --tls-cert <PEM chain, leaf first, no root> and --tls-key <PEM key> (both or neither; the server refuses to start otherwise; certificate from your organization's PKI; add --allowed-host <dns-name> when binding a specific IP with a DNS name in the cert). Loopback stays plain HTTP. TLS adds no authentication.
echo [start-laiath-api] exit code: %ERRORLEVEL%
```

---

## Step 1 — Verify fresh binaries & Step 1.5 — KV cache hygiene `[AI]`

1. Check `ls -la "$LAIATH_WS/target/release/laiath-api.exe" "$LAIATH_WS/target/release/laiath_engine.dll"` mtimes against recent `laiath-engine*/src/` edits.
2. **Default-clean `~/.laiath/kv_cache` without prompting** (unless `--keep-kv-cache` was passed), refusing if `laiath-api.exe` is currently running:

```bash
KV_DIR="${USERPROFILE:-$HOME}/.laiath/kv_cache"
if tasklist 2>/dev/null | grep -qi "laiath-api.exe"; then
    echo "[start-laiath-api] REFUSING to clean: laiath-api.exe still running."
    exit 1
fi
[ -d "$KV_DIR" ] && rm -rf "${KV_DIR:?}"/* "${KV_DIR:?}"/.laiath.lock 2>/dev/null && echo "[start-laiath-api] cleaned $KV_DIR"
```

---

## Step 2 — Launch the server & Step 3 — Wait for `/ready` `[AI]`

```bash
cd "$LAIATH_WS"
[ -n "${LAIATH_GGUF:-}${LAIATH_MODEL_DIR:-}" ] || { echo "LAIATH_MODEL_DIR unset: set it to the model root (or set LAIATH_GGUF)"; exit 1; }
export GGUF="${LAIATH_GGUF:-$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
[ -f "$GGUF" ] || { echo "MISSING: $GGUF"; exit 1; }
export PORT="${PORT:-18090}" MAX_CTX="${MAX_CTX:-4096}" MAX_CONCURRENT="${MAX_CONCURRENT:-2}"
export MAX_TOKENS="${MAX_TOKENS:-64}" KV_DTYPE="${KV_DTYPE:-bf16}" PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-0}"
export MTP_FLAG="${MTP_FLAG:---no-mtp}" LAIATH_DISABLE_CB="${LAIATH_DISABLE_CB:-0}"

MSYS_NO_PATHCONV=1 cmd.exe /c "${LAIATH_WS//\//\\}\\run_laiath_api.bat" > "$LAIATH_WS/laiath_api_server.log" 2>&1 &

for i in $(seq 1 90); do
    ready=$(curl -s --max-time 2 "http://127.0.0.1:${PORT}/ready" 2>/dev/null)
    echo "$ready" | grep -q '"ready":true' && { echo "[start-laiath-api] ready after ${i}s: $ready"; break; }
    sleep 1
done
MODEL_ID=$(curl -s "http://127.0.0.1:${PORT}/v1/models" | python -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])")
echo "[start-laiath-api] MODEL_ID=$MODEL_ID"
```

---

## Smoke Test, Safe Stop, Feature-Flag Recipes & Anti-Patterns

Read `.claude/commands/laiath/references/start-laiath-api-recipes.md` for **Step 4** (`--smoke` concurrent `m3_batched_*` check), **Step 5** (`/shutdown` via `/laiath:stop-laiath-api`), **Common feature-flag quick recipes** (including `Q4_K_M-pruned-v2.json`), and **Anti-patterns**.

## See also

- `/laiath:build-laiath-api` (S-551) · `/laiath:stop-laiath-api` (S-555) · `laiath/crates/laiath-api/src/bin/laiath-api.rs`
