#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# lib_env.sh — auto-detect / on-demand provision the Python tooling the runners need.
#
# Idempotent `bench_ensure_*` helpers. Sourced by the Benchmarks repo runners.
# Windows / git-bash, or Linux.
#
# Tunables (env):
#   BFCL_VENV               default: the cache dir venvs/bfcl (laiath_tmp.py --cache-dir) (repo root resolved from this file)
#   BFCL_ROOT               checkout of the upstream BFCL package (required by bench_ensure_bfcl)

# Prepend a dir to PATH in MSYS form, so git-bash's `command -v` actually
# searches it (a "C:/..." entry is NOT searched; it must be "/c/...").
_bench_prepend_path() {
    local p="$1"
    command -v cygpath >/dev/null 2>&1 && p="$(cygpath -u "$p")"
    case ":$PATH:" in *":$p:"*) ;; *) export PATH="$p:$PATH";; esac
}

# True (0) on Windows/git-bash (uname reports MINGW*/MSYS*/CYGWIN*), false on Linux.
_bench_is_windows() {
    case "$(uname -s 2>/dev/null)" in
        MINGW*|MSYS*|CYGWIN*) return 0;;
        *) return 1;;
    esac
}

# pip's install step stats every dir on PATH (entry-point conflict checks);
# a Scoop "current" shim (e.g. miniforge3) is a directory symlink/junction
# and Windows sometimes refuses to traverse it ("WinError 448: ... 不受信任的
# 装入点" / untrusted mount point), aborting the whole `pip install`. Strip
# those entries only for the duration of the pip call — PATH is restored
# right after, so this can't affect anything else running on the box (other
# stages, WSL, interactive shells).
_bench_run_pip() {
    local saved_path="$PATH" clean="" p
    IFS=':' read -ra _bench_path_parts <<< "$PATH"
    for p in "${_bench_path_parts[@]}"; do
        case "$p" in *"/scoop/apps/"*"/current"*) continue;; esac
        clean="${clean:+$clean:}$p"
    done
    PATH="$clean" "$@"
    local rc=$?
    PATH="$saved_path"
    return $rc
}

# Echo a usable Python 3.10–3.12 launcher command (py-launcher form or path).
_bench_find_python() {
    # BFCL_PYTHON override (used on Linux CI to pin a py3.12 outside system python).
    if [ -n "${BFCL_PYTHON:-}" ] && "$BFCL_PYTHON" -c "import sys" >/dev/null 2>&1; then
        echo "$BFCL_PYTHON"; return 0
    fi
    if _bench_is_windows; then
        local v
        for v in 3.10 3.11 3.12; do
            if py -$v -c "import sys" >/dev/null 2>&1; then echo "py -$v"; return 0; fi
        done
        local p
        for p in /c/Python310/python.exe /c/Python311/python.exe /c/Python312/python.exe; do
            [ -x "$p" ] && { echo "$p"; return 0; }
        done
    else
        local v
        for v in python3.12 python3.11 python3.10; do
            command -v "$v" >/dev/null 2>&1 && { echo "$v"; return 0; }
        done
    fi
    return 1
}

# bench_stdlib_python — set BENCH_PY to the interpreter for a stdlib-only runner
# (no venv, no pip). May hold a launcher with args ("py -3.12"): call it unquoted.
bench_stdlib_python() {
    BENCH_PY="$(_bench_find_python)" || {
        echo "[env] ERROR: no Python 3.10-3.12 found (set BFCL_PYTHON)." >&2
        return 1; }
    export BENCH_PY
}

# bench_ensure_venv <venv-dir> [pip install args...]
bench_ensure_venv() {
    local venv="$1"; shift
    local bin pybin
    if _bench_is_windows; then
        bin="$venv/Scripts"; pybin="$bin/python.exe"
    else
        bin="$venv/bin"; pybin="$bin/python"
    fi
    if [ ! -x "$pybin" ]; then
        local py; py="$(_bench_find_python)" || {
            echo "[env] ERROR: no Python 3.10-3.12 found (need it for $venv). Install one or set the venv up manually." >&2
            return 1; }
        echo "[env] creating venv: $venv  (python: $py)"
        $py -m venv "$venv" || return 1
        _bench_run_pip "$pybin" -m pip install --upgrade pip 2>&1 | tail -1
    fi
    if [ "$#" -gt 0 ]; then
        echo "[env] pip install into $venv: $*"
        _bench_run_pip "$pybin" -m pip install "$@" || return 1
    fi
    _bench_prepend_path "$bin"
}

# BFCL: venv with `pip install -e $BFCL_ROOT` + soundfile (transitive dep of qwen_agent).
# BFCL_ROOT is a checkout of the upstream BFCL package (see the Benchmarks repo docs).
bench_ensure_bfcl() {
    local bfcl venv
    bfcl="${BFCL_ROOT:?set BFCL_ROOT to the upstream BFCL package checkout (see the Benchmarks repo docs)}"
    bfcl="$(cd "$bfcl" && pwd)"
    local root
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    venv="${BFCL_VENV:-$(python3 "$root/.laiath/scripts/laiath_tmp.py" --cache-dir venvs/bfcl 2>/dev/null || echo "$root/.laiath/cache/venvs/bfcl")}"
    local bfcl_bin
    if _bench_is_windows; then bfcl_bin="$venv/Scripts/bfcl.exe"; else bfcl_bin="$venv/bin/bfcl"; fi
    if [ -x "$bfcl_bin" ]; then
        _bench_prepend_path "$(dirname "$bfcl_bin")"
    else
        echo "[env] BFCL not provisioned — setting up $venv"
        # mkdir lock: two runs must not pip-install into one venv at once
        local lock="$venv.lock" waited=0
        mkdir -p "$(dirname "$venv")"
        while ! mkdir "$lock" 2>/dev/null; do
            [ "$waited" -ge 600 ] && { echo "[env] ERROR: lock $lock held for 600 s" >&2; return 1; }
            sleep 5; waited=$((waited + 5))
        done
        if [ ! -x "$bfcl_bin" ]; then
            bench_ensure_venv "$venv" -e "$bfcl" soundfile || { rmdir "$lock"; return 1; }
        fi
        rmdir "$lock"
        _bench_prepend_path "$(dirname "$bfcl_bin")"
    fi
    command -v bfcl >/dev/null 2>&1 || { echo "[env] ERROR: bfcl not on PATH after setup" >&2; return 1; }
    echo "[env] bfcl OK: $(command -v bfcl)"
}
