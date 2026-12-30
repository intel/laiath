#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# lib_laiath_server.sh — start/stop a local LAIATH OpenAI-compatible server.
#
# Sourced by the runner scripts under tools/ (Benchmarks repo runners).
# Distilled from the canonical runbooks /laiath:start-laiath-api and /laiath:stop-laiath-api. Windows /
# git-bash, or Linux (binary `laiath-api`; rpath `$ORIGIN` for binaries built after
# the rpath change, and the launch below still puts target/release on the library
# path for older binaries; oneAPI env is expected to already be provided by the caller
# via setvars.sh on Linux — this lib does not reproduce the Windows oneAPI
# PATH block there).
#
# Tunables (env, all overridable):
#   LAIATH_WS           workspace dir containing target/release/laiath-api.exe
#                       (REQUIRED — no default; set before sourcing)
#   LAIATH_ONEAPI       oneAPI install root (default: C:/Program Files (x86)/Intel/oneAPI)
#   LAIATH_GGUF         model GGUF path (default: $LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/
#                       Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; laiath_preflight fails when both are unset)
#   LAIATH_PORT         server port (default 18090)
#   LAIATH_CONCURRENCY  --max-concurrent; sizes scheduler/pool (default 4)
#   LAIATH_MAX_CTX      --max-ctx per-session context (default 8192)
#   LAIATH_MAX_TOKENS   --max-tokens default cap (default 512)
#   LAIATH_KV_DTYPE     bf16 | turboquant_k3v4 (default bf16)
#   LAIATH_MTP_MODE     on|off (default off) — preferred over LAIATH_MTP_FLAG
#   LAIATH_MTP_FLAG     --no-mtp (default) or "" to enable MTP if sibling exists
#   LAIATH_MTP_GGUF     explicit MTP head GGUF path -> --mtp-gguf. Bypasses the
#                       engine's <stem>-MTP.gguf sibling autodetect; required
#                       when the head filename doesn't match the main GGUF stem
#                       (e.g. shared head qwen3.6-35b-Q4_0-pure-MTP.gguf vs main
#                       Qwen3.6-35B-A3B-UD-Q4_K_M.gguf). Only honored with MTP on.
#   LAIATH_BENCH_DFLASH2 on|off (default off) — gates DFlash2 speculative
#                       decoding, same on/off semantics as LAIATH_BENCH_MTP.
#   LAIATH_DFLASH2_GGUF explicit DFlash2 draft checkpoint GGUF path ->
#                       --dflash2-draft. Only honored with LAIATH_BENCH_DFLASH2
#                       on. off/unset => --no-dflash2.
#   LAIATH_MMPROJ       explicit vision-tower (mmproj) GGUF path -> --mmproj.
#                       OPT-IN; unset => text-only (current/default
#                       behavior). No sibling autodetect (engine requires an
#                       explicit path, laiath-api.rs:63-69) — set this to
#                       exercise multimodal-image fixtures.
#                       Resolved at start-time (see _laiath_resolve_mmproj_flag)
#                       like MTP, for the same source-then-export robustness.
#   LAIATH_HOST         bind address (default 127.0.0.1). Set 0.0.0.0 when a
#                       Docker harness must reach it via host.docker.internal
#                       (e.g. a Docker-based harness) — exposes the port,
#                       dev-box only. A non-loopback host (anything but
#                       127.0.0.1, ::1, localhost) now REQUIRES LAIATH_TLS_CERT
#                       and LAIATH_TLS_KEY: laiath-api refuses to start without
#                       TLS there, and laiath_start fails before launching.
#   LAIATH_TLS_CERT     PEM certificate chain -> --tls-cert. Set together with
#   LAIATH_TLS_KEY      PEM private key -> --tls-key (both or neither). When set,
#                       the server serves HTTPS and every URL this lib builds
#                       uses https:// and curl verifies against the cert:
#                       curl --cacert "$LAIATH_TLS_CERT" (the cert chain is its
#                       own trust anchor for a self-signed deployer cert).
#   LAIATH_TLS_SERVER_NAME  host name the certificate covers (default localhost).
#                       Probes use it via curl --resolve <name>:<port>:127.0.0.1
#                       so the name matches the cert.
#   LAIATH_TLS_INSECURE_LOOPBACK  1 = curl -k, honoured ONLY when LAIATH_HOST is
#                       loopback (127.0.0.1, ::1, localhost); prints a warning.
#                       Default unset: certificate verification stays on.
#
# Exports after laiath_start: LAIATH_BASE_URL, LAIATH_MODEL.
# With TLS, LAIATH_BASE_URL is https://$LAIATH_TLS_SERVER_NAME:<port>/v1 when that
# variable is set, else https://$LAIATH_PROBE_HOST:<port>/v1 (the probe host,
# default localhost; a client needs that name to resolve to the server). Never disable verification in a
# client: pass the certificate as the CA (curl --cacert, REQUESTS_CA_BUNDLE,
# LAIATH_CA_BUNDLE for workloads/tests_e2e) and connect to a name the cert covers.

set -o pipefail

# This box may have HTTP_PROXY set (corp proxy). Ensure local + container-host
# calls bypass it — otherwise curl /ready and the BFCL OpenAI client get
# intercepted by the proxy and never reach LAIATH on 127.0.0.1.
export NO_PROXY="127.0.0.1,localhost,::1,host.docker.internal${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

if [ -z "$LAIATH_WS" ]; then
    echo "[laiath] ERROR: LAIATH_WS is not set." >&2
    echo "[laiath]   Export LAIATH_WS pointing to the laiath/ workspace dir containing target/release/laiath-api.exe" >&2
    echo "[laiath]   Example (from the repo root): export LAIATH_WS=\"\$PWD/laiath\"" >&2
    return 1 2>/dev/null || exit 1
fi
LAIATH_ONEAPI="${LAIATH_ONEAPI:-C:/Program Files (x86)/Intel/oneAPI}"
LAIATH_GGUF="${LAIATH_GGUF:-${LAIATH_MODEL_DIR:+$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}}"
LAIATH_PORT="${LAIATH_PORT:-18090}"
LAIATH_CONCURRENCY="${LAIATH_CONCURRENCY:-4}"
LAIATH_MAX_CTX="${LAIATH_MAX_CTX:-8192}"
LAIATH_MAX_TOKENS="${LAIATH_MAX_TOKENS:-512}"
LAIATH_KV_DTYPE="${LAIATH_KV_DTYPE:-bf16}"
# MTP control. Prefer LAIATH_BENCH_MTP=on|off (robust: non-empty values survive
# Windows env passing). on => enable the embedded NextN MTP head; off/
# unset => --no-mtp. Legacy LAIATH_MTP_FLAG still honored when LAIATH_BENCH_MTP
# is unset. With MTP on AND LAIATH_MTP_GGUF set, pass --mtp-gguf <head> so the
# engine loads that head directly (skips the <stem>-MTP.gguf autodetect, which
# silently misses a mis-named shared head). Resolved at start-time (in
# _laiath_resolve_mtp_flag, called from _laiath_write_bat) so it is robust to
# whether LAIATH_BENCH_MTP / LAIATH_MTP_GGUF were exported before OR after this
# lib was sourced -- the recipe-D pattern (source then export) relies on this.
# NOTE: deliberately NOT named LAIATH_MTP_MODE -- the engine already reads that
# var with DIFFERENT semantics (concurrent|single pool mode,
# mtp_scratch_pool.rs); reusing it would shadow the engine knob.
_laiath_resolve_mtp_flag() {
  if [ -n "${LAIATH_BENCH_MTP:-}" ]; then
    case "$(printf '%s' "$LAIATH_BENCH_MTP" | tr '[:upper:]' '[:lower:]')" in
      on|1|true|yes)
        [ -n "${LAIATH_MTP_GGUF:-}" ] && printf -- '--mtp-gguf %s' "$(_laiath_winpath "$LAIATH_MTP_GGUF")"
        ;;
      *) printf -- '--no-mtp' ;;
    esac
  else
    printf '%s' "${LAIATH_MTP_FLAG:---no-mtp}"
  fi
  # Explicit `return 0` (see _laiath_resolve_mmproj_flag): with LAIATH_BENCH_MTP
  # =on AND LAIATH_MTP_GGUF UNSET (the qwen38_mtp profile -- embedded NextN head,
  # no explicit head path), the `[ -n ... ] &&` above short-circuits and this
  # function would return exit 1. Callers assign `local mtp_flag;
  # mtp_flag="$(_laiath_resolve_mtp_flag)"` under run_bfcl.sh's `set -euo
  # pipefail`, so that exit 1 aborts laiath_start right after "[laiath]
  # launching" (EXIT trap then POSTs /shutdown) -- confirmed BFCL-Linux failure
  # on the qwen38_mtp profile. The printf output is unaffected.
  return 0
}
# DFlash2 control. Mirrors _laiath_resolve_mtp_flag exactly: LAIATH_BENCH_DFLASH2
# on|off (default off) => --no-dflash2. With DFLASH2 on AND LAIATH_DFLASH2_GGUF
# set, pass --dflash2-draft <path> so the engine loads that draft checkpoint.
# Resolved at start-time (in _laiath_resolve_dflash2_flag, called from
# _laiath_write_bat) so it is robust to whether LAIATH_BENCH_DFLASH2 /
# LAIATH_DFLASH2_GGUF were exported before OR after this lib was sourced.
_laiath_resolve_dflash2_flag() {
  if [ -n "${LAIATH_BENCH_DFLASH2:-}" ]; then
    case "$(printf '%s' "$LAIATH_BENCH_DFLASH2" | tr '[:upper:]' '[:lower:]')" in
      on|1|true|yes)
        [ -n "${LAIATH_DFLASH2_GGUF:-}" ] && printf -- '--dflash2-draft %s' "$(_laiath_winpath "$LAIATH_DFLASH2_GGUF")"
        ;;
      *) printf -- '--no-dflash2' ;;
    esac
  else
    printf -- '--no-dflash2'
  fi
  # Same footgun guard as _laiath_resolve_mtp_flag: LAIATH_BENCH_DFLASH2=on with
  # LAIATH_DFLASH2_GGUF unset would short-circuit `[ -n ... ] &&` to exit 1 and
  # abort laiath_start under `set -e`. The printf output is unaffected.
  return 0
}
# Vision (mmproj / ViT tower). OPT-IN, mirrors the MTP resolver's start-time
# resolution. Unlike MTP there's no gate or negative flag: set => --mmproj
# <path>; unset/empty => no flag (text-only default, keeps the
# BFCL runner unaffected since it never sets this var).
_laiath_resolve_mmproj_flag() {
  # Explicit `return 0`: the `[ -n ... ] &&` short-circuits (exit 1, no
  # printf) whenever LAIATH_MMPROJ is unset -- the common case, since
  # run_bfcl.sh never sets it. Callers assign
  # this via `local mmproj_flag; mmproj_flag="$(_laiath_resolve_mmproj_flag)"`
  # under a runner's `set -euo pipefail`, so that exit 1 would abort the
  # whole script right here with no error message.
  [ -n "${LAIATH_MMPROJ:-}" ] && printf -- '--mmproj %s' "$(_laiath_winpath "$LAIATH_MMPROJ")"
  return 0
}
# DropKV KV eviction ratio. OPT-IN: LAIATH_DROPKV_BUDGET set => laiath-api
# --dropkv-budget <ratio>; unset/empty => no flag (existing launches unchanged).
# Requires --kv-cache-dtype bf16 and --max-concurrent 1, else the engine exits
# DROPKV_REJECT. No value validation here (the engine rejects out-of-range).
_laiath_resolve_dropkv_flag() {
  # Explicit `return 0`: same `set -e` footgun as _laiath_resolve_mmproj_flag
  # (the `[ -n ... ] &&` exits 1 when the var is unset).
  [ -n "${LAIATH_DROPKV_BUDGET:-}" ] && printf -- '--dropkv-budget %s' "$LAIATH_DROPKV_BUDGET"
  return 0
}
# Admin routes (/shutdown, /v1/admin/*) are mounted only with --enable-admin.
# Pass it when the binary lists the flag, so an older binary still launches.
# Explicit `return 0`: same `set -e` footgun as the resolvers above.
_laiath_resolve_admin_flag() {
  if "$LAIATH_WS/target/release/$_LAIATH_BIN" --help 2>/dev/null | grep -q -- '--enable-admin'; then
    printf -- '--enable-admin'
  fi
  return 0
}
LAIATH_HOST="${LAIATH_HOST:-127.0.0.1}"

# TLS pre-launch check. Sets LAIATH_SCHEME / LAIATH_CURL_TLS_OPTS / LAIATH_PROBE_HOST
# (read by every client-side URL in this lib) from LAIATH_TLS_CERT/LAIATH_TLS_KEY at
# call time. With TLS on, curl verifies against the configured cert (--cacert) and
# probes the name the cert covers (LAIATH_TLS_SERVER_NAME, default localhost, mapped
# to 127.0.0.1 with --resolve). No -k unless LAIATH_TLS_INSECURE_LOOPBACK=1 and the
# host is loopback.
# Returns 1 (message on stderr) when exactly one of cert/key is set, or when the
# host is non-loopback (same list as laiath-api tls.rs listen_mode) with no cert.
_laiath_tls_check() {
    LAIATH_SCHEME="http"; LAIATH_CURL_TLS_OPTS=""; LAIATH_CURL_TLS_ARGS=(); LAIATH_PROBE_HOST="127.0.0.1"
    if [ -n "${LAIATH_TLS_CERT:-}" ] && [ -n "${LAIATH_TLS_KEY:-}" ]; then
        LAIATH_SCHEME="https"
        local _loop=""
        case "${LAIATH_HOST:-127.0.0.1}" in
            127.0.0.1|::1|localhost) _loop=1;;
        esac
        if [ "${LAIATH_TLS_INSECURE_LOOPBACK:-}" = "1" ]; then
            if [ -n "$_loop" ]; then
                echo "[laiath] WARNING: LAIATH_TLS_INSECURE_LOOPBACK=1: curl -k, server certificate NOT verified (loopback only)." >&2
                LAIATH_CURL_TLS_OPTS="-k"
                LAIATH_CURL_TLS_ARGS=(-k)
                return 0
            fi
            echo "[laiath] WARNING: LAIATH_TLS_INSECURE_LOOPBACK ignored: LAIATH_HOST=${LAIATH_HOST} is not loopback; certificate stays verified." >&2
        fi
        local _name="${LAIATH_TLS_SERVER_NAME:-localhost}"
        LAIATH_PROBE_HOST="$_name"
        LAIATH_CURL_TLS_OPTS="--cacert ${LAIATH_TLS_CERT} --resolve ${_name}:${LAIATH_PORT}:127.0.0.1"
        LAIATH_CURL_TLS_ARGS=(--cacert "$LAIATH_TLS_CERT" --resolve "${_name}:${LAIATH_PORT}:127.0.0.1")
        return 0
    fi
    if [ -n "${LAIATH_TLS_CERT:-}" ] || [ -n "${LAIATH_TLS_KEY:-}" ]; then
        echo "[laiath] ERROR: LAIATH_TLS_CERT and LAIATH_TLS_KEY must be set together (got only one)." >&2
        return 1
    fi
    case "${LAIATH_HOST:-127.0.0.1}" in
        127.0.0.1|::1|localhost) return 0;;
    esac
    echo "[laiath] ERROR: LAIATH_HOST=${LAIATH_HOST} is not a loopback address, and laiath-api refuses a non-loopback bind without TLS." >&2
    echo "[laiath]   Set LAIATH_TLS_CERT and LAIATH_TLS_KEY (PEM files), or set LAIATH_HOST=127.0.0.1." >&2
    return 1
}
# TLS flags for the launch commands ("" when TLS is off).
_laiath_resolve_tls_flag() {
    if [ -n "${LAIATH_TLS_CERT:-}" ] && [ -n "${LAIATH_TLS_KEY:-}" ]; then
        printf -- '--tls-cert %s --tls-key %s' "$(_laiath_winpath "$LAIATH_TLS_CERT")" "$(_laiath_winpath "$LAIATH_TLS_KEY")"
    fi
    return 0
}

# True (0) on Windows/git-bash (uname reports MINGW*/MSYS*/CYGWIN*), false on
# Linux. Same idiom as runners/lib_env.sh:_bench_is_windows.
_laiath_is_windows() {
    case "$(uname -s 2>/dev/null)" in
        MINGW*|MSYS*|CYGWIN*) return 0;;
        *) return 1;;
    esac
}

# Convert a forward-slash path to backslash form on Windows only (no-op on
# Linux, where paths stay forward-slash).
_laiath_winpath() {
    if _laiath_is_windows; then printf '%s' "${1//\//\\}"; else printf '%s' "$1"; fi
}

_LAIATH_BIN="laiath-api"; _laiath_is_windows && _LAIATH_BIN="laiath-api.exe"

_LAIATH_BAT="$LAIATH_WS/run_laiath_api_bench.bat"
_LAIATH_LOG="${LAIATH_LOG:-$LAIATH_WS/laiath_api_bench.log}"

laiath_preflight() {
    if [ ! -f "$LAIATH_WS/target/release/$_LAIATH_BIN" ]; then
        echo "[laiath] ERROR: $LAIATH_WS/target/release/$_LAIATH_BIN not found." >&2
        echo "[laiath]   Build first: /laiath:build-laiath-api (dev build: cargo build -p laiath-engine --features sycl,diagnostics --release && -p laiath-api --features sycl,http,diagnostics --release)" >&2
        return 1
    fi
    if [ -z "$LAIATH_GGUF" ]; then
        echo "[laiath] ERROR: LAIATH_GGUF and LAIATH_MODEL_DIR are unset: set LAIATH_MODEL_DIR to the model root (or LAIATH_GGUF)" >&2
        return 1
    fi
    if [ ! -f "$LAIATH_GGUF" ]; then
        echo "[laiath] ERROR: GGUF not found: $LAIATH_GGUF (set LAIATH_GGUF)" >&2
        return 1
    fi
}

_laiath_write_bat() {
    # Footgun 1+2: MSYS strips System32; setvars.bat dispatcher is broken on
    # this PTL box — restore Windows core PATH and add oneAPI bins directly.
    local oneapi_win="${LAIATH_ONEAPI//\//\\}"
    local mtp_flag; mtp_flag="$(_laiath_resolve_mtp_flag)"
    local dflash2_flag; dflash2_flag="$(_laiath_resolve_dflash2_flag)"
    local mmproj_flag; mmproj_flag="$(_laiath_resolve_mmproj_flag)"
    local dropkv_flag; dropkv_flag="$(_laiath_resolve_dropkv_flag)"
    local admin_flag; admin_flag="$(_laiath_resolve_admin_flag)"
    local tls_flag; tls_flag="$(_laiath_resolve_tls_flag)"
    cat > "$_LAIATH_BAT" <<BAT
@echo off
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0;%PATH%"
set "ONEAPI=${oneapi_win}"
set "PATH=%ONEAPI%\compiler\latest\bin;%ONEAPI%\dnnl\latest\bin;%ONEAPI%\mkl\latest\bin;%ONEAPI%\tbb\latest\bin;%ONEAPI%\ocloc\latest\bin;%ONEAPI%\umf\latest\bin;%ONEAPI%\tcm\latest\bin;%ONEAPI%\ippcp\latest\bin;%PATH%"
cd /d ${LAIATH_WS//\//\\}
set RUST_LOG=info
set LAIATH_LOG_FORMAT=text
target\release\laiath-api.exe ^
  --gguf ${LAIATH_GGUF//\//\\} ^
  --max-ctx ${LAIATH_MAX_CTX} ^
  --max-concurrent ${LAIATH_CONCURRENCY} ^
  --max-tokens ${LAIATH_MAX_TOKENS} ^
  --kv-cache-dtype ${LAIATH_KV_DTYPE} ^
  --host ${LAIATH_HOST} ^
  --port ${LAIATH_PORT} ^
  ${mtp_flag} ^
  ${dflash2_flag} ^
  ${mmproj_flag}${dropkv_flag:+ ${dropkv_flag}}${admin_flag:+ ${admin_flag}}${tls_flag:+ ${tls_flag}}
echo [laiath] exit code: %ERRORLEVEL%
BAT
}

_laiath_launch_linux() {
    local mtp_flag; mtp_flag="$(_laiath_resolve_mtp_flag)"
    local dflash2_flag; dflash2_flag="$(_laiath_resolve_dflash2_flag)"
    local mmproj_flag; mmproj_flag="$(_laiath_resolve_mmproj_flag)"
    local dropkv_flag; dropkv_flag="$(_laiath_resolve_dropkv_flag)"
    local admin_flag; admin_flag="$(_laiath_resolve_admin_flag)"
    local tls_flag; tls_flag="$(_laiath_resolve_tls_flag)"
    # Pin the SYCL device to the Level-Zero view of the GPU. On Linux the box
    # exposes the same physical GPU on BOTH the level_zero and opencl UR
    # backends, and the engine selects with a bare `sycl::gpu_selector_v`
    # (gpu_runtime.cpp:laiath_gpu_init) whose backend tiebreak is
    # non-deterministic across environments. When it lands on the opencl GPU,
    # ESIMD init aborts with UR_RESULT_ERROR_UNSUPPORTED_FEATURE (error 44) —
    # ESIMD is a Level-Zero-only feature. Filtering enumeration to
    # level_zero:gpu makes selection deterministic and ESIMD-capable. Respect a
    # caller-provided value so callers can still override. Linux-only: the
    # Windows path (_laiath_write_bat) already defaults to Level Zero and is
    # left byte-for-byte unchanged.
    local device_selector="${ONEAPI_DEVICE_SELECTOR:-level_zero:gpu}"
    ( cd "$LAIATH_WS" \
      && LD_LIBRARY_PATH="$LAIATH_WS/target/release${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
         ONEAPI_DEVICE_SELECTOR="$device_selector" \
         RUST_LOG=info LAIATH_LOG_FORMAT=text \
         nohup "$LAIATH_WS/target/release/$_LAIATH_BIN" \
           --gguf "$LAIATH_GGUF" --max-ctx "$LAIATH_MAX_CTX" --max-concurrent "$LAIATH_CONCURRENCY" \
           --max-tokens "$LAIATH_MAX_TOKENS" --kv-cache-dtype "$LAIATH_KV_DTYPE" \
           --host "$LAIATH_HOST" --port "$LAIATH_PORT" \
           $mtp_flag $dflash2_flag $mmproj_flag $dropkv_flag $admin_flag $tls_flag \
           > "$_LAIATH_LOG" 2>&1 & )
}

laiath_start() {
    laiath_preflight || return 1
    _laiath_tls_check || return 1
    if curl -s ${LAIATH_CURL_TLS_ARGS[@]+"${LAIATH_CURL_TLS_ARGS[@]}"} --max-time 2 "${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/ready" 2>/dev/null | grep -q '"ready":true'; then
        echo "[laiath] server already ready on :${LAIATH_PORT}"
    else
        echo "[laiath] launching (concurrency=${LAIATH_CONCURRENCY} ctx=${LAIATH_MAX_CTX} kv=${LAIATH_KV_DTYPE}); log: $_LAIATH_LOG"
        if _laiath_is_windows; then
            _laiath_write_bat
            MSYS_NO_PATHCONV=1 cmd.exe /c "${_LAIATH_BAT//\//\\}" > "$_LAIATH_LOG" 2>&1 &
        else
            _laiath_launch_linux
        fi
        echo "[laiath] waiting for /ready (model load 60s warm, several minutes with a cold page cache)..."
        # `i` MUST be local: run_bfcl.sh's chunk loop uses a global `i` as its
        # counter, and an un-local `i` here would clobber it (infinite loop).
        local ok="" i
        for i in $(seq 1 "${LAIATH_READY_TIMEOUT:-600}"); do
            if curl -s ${LAIATH_CURL_TLS_ARGS[@]+"${LAIATH_CURL_TLS_ARGS[@]}"} --max-time 2 "${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/ready" 2>/dev/null | grep -q '"ready":true'; then
                echo "[laiath] ready after ${i}s"; ok=1; break
            fi
            # Linux: stop waiting as soon as the engine process is gone (bad library path, crash on load),
            # instead of idling to the full timeout.
            if [ "$i" -ge 10 ] && ! _laiath_is_windows && ! pgrep -f "^$LAIATH_WS/target/release/${_LAIATH_BIN} " >/dev/null 2>&1; then
                echo "[laiath] ERROR: engine process exited during startup" >&2; break
            fi
            sleep 1
        done
        [ -n "$ok" ] || { echo "[laiath] ERROR: server not ready (waited up to ${LAIATH_READY_TIMEOUT:-600}s); see $_LAIATH_LOG" >&2; tail -20 "$_LAIATH_LOG" >&2; return 1; }
    fi
    # Canonical served id (footgun 4) — used as the request "model" field.
    export LAIATH_MODEL="$(_laiath_served_model_id 2>/dev/null)"
    if [ -z "$LAIATH_MODEL" ]; then
        echo "[laiath] ERROR: could not read the served model id from /v1/models (python used: ${BENCH_PY:-$(command -v python || command -v python3 || echo none)})" >&2
        return 1
    fi
    local _base_host="127.0.0.1"
    [ "$LAIATH_SCHEME" = "https" ] && _base_host="${LAIATH_TLS_SERVER_NAME:-$LAIATH_PROBE_HOST}"
    export LAIATH_BASE_URL="${LAIATH_SCHEME}://${_base_host}:${LAIATH_PORT}/v1"
    echo "[laiath] LAIATH_MODEL=$LAIATH_MODEL  LAIATH_BASE_URL=$LAIATH_BASE_URL"
}

# _laiath_served_model_id -- print the first model id served on LAIATH_PORT, or nothing.
# Interpreter: BENCH_PY (set by bench_stdlib_python; may be a launcher with args, so it is
# used unquoted), else `python` (the BFCL venv), else `python3`. The stdlib-only
# suites run without a venv and the Linux bench agent has no `python`, only `python3`.
_laiath_served_model_id() {
    local py="${BENCH_PY:-}"
    [ -n "$py" ] || py="$(command -v python || command -v python3)" || return 1
    _laiath_tls_check >/dev/null 2>&1 || true
    curl -s ${LAIATH_CURL_TLS_ARGS[@]+"${LAIATH_CURL_TLS_ARGS[@]}"} "${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/v1/models" | $py -c "import sys,json;print(json.load(sys.stdin)['data'][0]['id'])"
}

laiath_stop() {
    # `i` MUST be local (see laiath_start) — un-local it clobbers run_bfcl.sh's
    # chunk-loop counter and the chunked run never advances.
    local resp i
    _laiath_tls_check >/dev/null 2>&1 || true
    # /shutdown is mounted only with --enable-admin; the kill fallback below handles an older binary or a server started without it.
    resp=$(curl -s ${LAIATH_CURL_TLS_ARGS[@]+"${LAIATH_CURL_TLS_ARGS[@]}"} -X POST --max-time 5 "${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/shutdown" 2>&1)
    echo "[laiath] POST /shutdown -> $resp"
    for i in $(seq 1 30); do
        if _laiath_is_windows; then
            tasklist 2>/dev/null | grep -qi "laiath-api.exe" || { echo "[laiath] stopped after ${i}s"; return 0; }
        else
            pgrep -x laiath-api >/dev/null 2>&1 || { echo "[laiath] stopped after ${i}s"; return 0; }
        fi
        sleep 1
    done
    echo "[laiath] WARN: still running after 30s; force-killing" >&2
    if _laiath_is_windows; then
        taskkill //IM laiath-api.exe //F >/dev/null 2>&1 || true
    else
        pkill -x laiath-api >/dev/null 2>&1 || true
    fi
}

# _laiath_py -- print the interpreter words used for JSON work (BENCH_PY, python, python3).
_laiath_py() {
    local py="${BENCH_PY:-}"
    [ -n "$py" ] || py="$(command -v python || command -v python3)" || return 1
    printf '%s' "$py"
}

# laiath_probe_once -- exactly one chat request against the running server, with the
# served id read from /v1/models (never `default`).
#   exit 0  ok (200)               exit 3  /v1/models unreadable or empty
#   exit 4  first non-200 on the chat request (status and body printed, no retry)
laiath_probe_once() {
    local id py payload out status body
    _laiath_tls_check || return 1
    py="$(_laiath_py)" || { echo "[laiath] PROBE-FAIL no python interpreter" >&2; return 3; }
    id="$(_laiath_served_model_id 2>/dev/null)" || id=""
    if [ -z "$id" ]; then
        echo "[laiath] PROBE-FAIL no served model id from ${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/v1/models" >&2
        return 3
    fi
    payload="$(printf '%s' "$id" | $py -c 'import sys,json;print(json.dumps({"model":sys.stdin.read(),"messages":[{"role":"user","content":"Say hi."}],"max_tokens":4,"stream":False}))')" || return 3
    out="$(curl -s ${LAIATH_CURL_TLS_ARGS[@]+"${LAIATH_CURL_TLS_ARGS[@]}"} --max-time "${LAIATH_PROBE_TIMEOUT:-120}" \
        -w $'\n%{http_code}' -X POST -H 'Content-Type: application/json' -d "$payload" \
        "${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/v1/chat/completions" 2>&1)"
    status="${out##*$'\n'}"
    body="${out%$'\n'*}"
    if [ "$status" != "200" ]; then
        echo "[laiath] PROBE-FAIL status=$status model=$id body=$body" >&2
        return 4
    fi
    export LAIATH_PROBE_MODEL="$id"
    echo "[laiath] PROBE-OK model=$id"
}

# laiath_smoke <gguf> -- one foreground start + models + one chat request + stop. Writes the
# marker <root>/.laiath/tmp/shared/smoke/<sha1(binary path, binary mtime, gguf)>.ok only after a
# 200 and a clean stop. Refuses to start when a laiath-api of this checkout already runs.
# The server is killed on any exit of the smoke subshell (trap).
laiath_smoke() {
    local gguf="${1:-$LAIATH_GGUF}"
    [ -n "$gguf" ] || { echo "[laiath] ERROR: smoke needs a gguf path" >&2; return 2; }
    LAIATH_GGUF="$gguf"
    laiath_preflight || return 1
    _laiath_tls_check || return 1
    local bin="$LAIATH_WS/target/release/$_LAIATH_BIN"
    if curl -s ${LAIATH_CURL_TLS_ARGS[@]+"${LAIATH_CURL_TLS_ARGS[@]}"} --max-time 2 "${LAIATH_SCHEME}://${LAIATH_PROBE_HOST}:${LAIATH_PORT}/ready" 2>/dev/null | grep -q '"ready":true' \
       || { ! _laiath_is_windows && pgrep -f "^$bin " >/dev/null 2>&1; }; then
        echo "[laiath] ERROR: a laiath-api of this checkout is already running; stop it first (laiath_server.sh stop)" >&2
        return 5
    fi
    local root="${LAIATH_ROOT:-$(cd "$LAIATH_WS/.." && pwd)}"
    local dir="${LAIATH_SMOKE_DIR:-$root/.laiath/tmp/shared/smoke}"
    local mtime key
    mtime="$(stat -c %Y "$bin" 2>/dev/null || stat -f %m "$bin" 2>/dev/null || echo 0)"
    key="$(printf '%s|%s|%s' "$bin" "$mtime" "$gguf" | sha1sum | cut -d' ' -f1)"
    (
        trap 'laiath_stop >/dev/null 2>&1' EXIT
        trap 'exit 143' INT TERM
        laiath_start || exit 1
        laiath_probe_once || exit $?
        id="$LAIATH_PROBE_MODEL"
        laiath_stop || exit 6
        trap - EXIT
        if ! _laiath_is_windows && pgrep -f "^$bin " >/dev/null 2>&1; then
            echo "[laiath] ERROR: server still running after stop; no marker written" >&2
            laiath_stop >/dev/null 2>&1
            exit 6
        fi
        mkdir -p "$dir" || exit 1
        printf 'SMOKE-OK model=%s ts=%s\n' "$id" "$(date +%s)" > "$dir/$key.ok"
        echo "SMOKE-OK model=$id"
    )
}
