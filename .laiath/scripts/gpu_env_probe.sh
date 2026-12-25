#!/bin/sh
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Deterministic GPU-box environment probe. Prints "PROBE <check> ok|fail <detail>" per check.
# Runs no product build, test, server or driver.
# Usage: gpu_env_probe.sh [--lib NAME]... [--model PATH]... [--env VAR]... [--py MODULE]...
# Host preflight ("host:" names, read-only, report-only: the parser ignores them; a fail line ends with "| fix: ...").
# Thresholds and lists live here only.
HOST_MIN_DISK_GB=25
HOST_HUB_URL="https://huggingface.co"
# Public third-party mirror, used only when neither HF_ENDPOINT nor LAIATH_HF_MIRRORS (space separated) names a candidate.
HOST_HUB_MIRROR_DEFAULT="https://hf-mirror.com"
HOST_HUB_MIRRORS=
[ -n "$HF_ENDPOINT" ] && [ "$HF_ENDPOINT" != "$HOST_HUB_URL" ] && HOST_HUB_MIRRORS="$HF_ENDPOINT"
for m in $LAIATH_HF_MIRRORS; do HOST_HUB_MIRRORS="$HOST_HUB_MIRRORS $m"; done
[ -n "$HOST_HUB_MIRRORS" ] || HOST_HUB_MIRRORS="$HOST_HUB_MIRROR_DEFAULT"
# Toolchain directories a non-login shell lacks; test_gpu_env_probe.py pins this list to machine_facts.TOOLCHAIN_DIRS.
HOST_TOOLCHAIN_DIRS='/opt/intel/oneapi/compiler/latest/bin $HOME/intel/oneapi/compiler/latest/bin $HOME/.cargo/bin'
# oneAPI install roots searched for an icpx that is installed but off PATH (fix text only).
HOST_ONEAPI_ROOTS='/opt/intel/oneapi $HOME/intel/oneapi'
emit() { printf 'PROBE %s %s %s\n' "$1" "$2" "$3"; }
home_expand() { case "$1" in '$HOME'/*) printf '%s/%s' "$HOME" "${1#\$HOME/}" ;; *) printf '%s' "$1" ;; esac; }
# List entries: $HOME expanded; an absolute entry gets the prefix $LAIATH_PROBE_SYSROOT (unset in real use; tests set it so a system oneAPI cannot change a result).
list_expand() { case "$1" in /*) printf '%s%s' "${LAIATH_PROBE_SYSROOT:-}" "$1" ;; *) home_expand "$1" ;; esac; }

# Box OS (report-only host: line): validation_status reads it to pick the cargo tree its --lib checks come from.
emit host:os ok "$(uname -s 2>/dev/null || echo unknown)"
if command -v python3 >/dev/null 2>&1; then emit python3 ok "$(command -v python3)"; else emit python3 fail "not on PATH"; fi
if python3 -V >/dev/null 2>&1; then PY=python3; elif python -V >/dev/null 2>&1; then PY=python; else PY=; fi
if [ -n "$PY" ]; then emit python ok "$PY"; else emit python fail "no working python3 or python"; fi
# Extend PATH with the toolchain directories that exist and are not on PATH yet (the checks below see the same tools as a login shell).
for d in $HOST_TOOLCHAIN_DIRS; do
  d=$(list_expand "$d")
  [ -d "$d" ] || continue
  case ":$PATH:" in *":$d:"*) ;; *) PATH="$PATH:$d" ;; esac
done
export PATH
if command -v cargo >/dev/null 2>&1; then emit cargo ok "$(command -v cargo)"; else emit cargo fail "not on PATH"; fi

if command -v cargo >/dev/null 2>&1; then
  # The cd stays inside the command substitution: later checks (relative --model paths) run in the caller's directory.
  if out=$( if [ -d laiath ]; then cd laiath; fi; cargo fetch --locked --offline 2>&1 ); then
    emit cargo-fetch ok "locked offline"
  else
    err=$(printf '%s\n' "$out" | grep -m 1 '^error' || printf '%s' "$out" | tail -n 1)
    emit cargo-fetch fail "$err | fix: the user runs 'cd laiath && cargo fetch --locked' once online with the proxy set (docs/setup/PREFLIGHT_GUIDE.md, Linux step 5), then re-run the probe"
  fi
else
  emit cargo-fetch fail "cargo missing"
fi

# Host preflight: one read-only command per check; nothing builds, tests or starts a server.
root=$(git rev-parse --show-toplevel 2>/dev/null) || root=$(pwd)
TMO=; if command -v timeout >/dev/null 2>&1; then TMO="timeout 5"; fi
pin=$(sed -n 's/^channel *= *"\([^"]*\)".*$/\1/p' "$root/laiath/rust-toolchain.toml" "$root/rust-toolchain.toml" 2>/dev/null | head -n 1)
if [ -z "$pin" ]; then
  emit host:rust-pin fail "no rust-toolchain.toml channel found | fix: run the probe from the repo checkout"
elif command -v rustup >/dev/null 2>&1 && rustup toolchain list 2>/dev/null | grep -q "^$pin"; then
  emit host:rust-pin ok "$pin installed"
elif (cd "$root" && rustc --version 2>/dev/null) | grep -q "^rustc $pin "; then
  emit host:rust-pin ok "rustc $pin"
else
  # The fix text follows the disk: a toolchain directory of the pin means rustup or cargo is off PATH, not that the pin is missing.
  tcdir=; for t in "${RUSTUP_HOME:-$HOME/.rustup}/toolchains/$pin"*; do [ -d "$t" ] && { tcdir="$t"; break; }; done
  if [ -n "$tcdir" ]; then
    emit host:rust-pin fail "pinned $pin is installed at $tcdir but rustup or cargo is off PATH | fix: add $tcdir/bin (or \$HOME/.cargo/bin) to PATH"
  else
    emit host:rust-pin fail "pinned $pin not found | fix: the user installs it by hand (docs/setup/PREFLIGHT_GUIDE.md, Linux step 5), then sources ~/.cargo/env"
  fi
fi
if command -v icpx >/dev/null 2>&1; then
  emit host:oneapi ok "$(command -v icpx)"
else
  # icpx may exist under an install root without a latest link or without being on PATH.
  roots=; for r in $HOST_ONEAPI_ROOTS; do roots="$roots $(list_expand "$r")"; done
  icpx_at=; for r in $roots ${ONEAPI_ROOT:+"$ONEAPI_ROOT"}; do
    for f in "$r"/compiler/*/bin/icpx; do [ -x "$f" ] && { icpx_at="$f"; break 2; }; done
  done
  if [ -n "$icpx_at" ]; then
    emit host:oneapi fail "icpx exists at $icpx_at but is off PATH | fix: source the oneAPI setvars.sh (under $(dirname "$(dirname "$(dirname "$icpx_at")")"))"
  else
    emit host:oneapi fail "icpx not found under the known oneAPI directories and not on PATH | fix: the user installs oneAPI by hand (docs/setup/PREFLIGHT_GUIDE.md, Linux step 6; the user accepts the Intel licence)"
  fi
fi
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists dnnl; then
  emit host:dnnl ok "pkg-config dnnl"
elif [ -n "$ONEAPI_ROOT" ] && [ -n "$($TMO find "$ONEAPI_ROOT" -name dnnl.hpp 2>/dev/null | head -n 1)" ]; then
  emit host:dnnl ok "dnnl.hpp under ONEAPI_ROOT"
else
  emit host:dnnl fail "no dnnl pkg-config entry and no dnnl.hpp under ONEAPI_ROOT | fix: the user installs oneAPI by hand with the dnnl component (docs/setup/PREFLIGHT_GUIDE.md, Linux step 6)"
fi
miss=; for t in cmake pkg-config; do command -v "$t" >/dev/null 2>&1 || miss="$miss $t"; done
if [ -z "$miss" ]; then emit host:cmake ok "cmake and pkg-config on PATH"; else emit host:cmake fail "missing:$miss | fix: install in user mode (no sudo)"; fi
if [ -n "$(ls -A "$root/skills/optimization/kernel_optimizer/tools" 2>/dev/null)" ]; then emit host:kernel-optimizer ok "tools non-empty"; else emit host:kernel-optimizer fail "kernel_optimizer/tools empty | fix: restore the tracked tree: git checkout -- skills/optimization/kernel_optimizer"; fi
if $TMO sycl-ls 2>/dev/null | grep -Eqi 'level_zero:gpu|opencl:gpu'; then
  emit host:gpu-runtime ok "sycl-ls lists a GPU platform"
elif command -v clinfo >/dev/null 2>&1 && $TMO clinfo 2>/dev/null | grep -qi 'device type.*gpu'; then
  emit host:gpu-runtime ok "clinfo lists a GPU device"
else
  emit host:gpu-runtime fail "no Level Zero or OpenCL GPU listed by sycl-ls or clinfo | fix: the user installs the GPU runtime packages by hand (docs/setup/PREFLIGHT_GUIDE.md, Linux step 4), then logs in again and checks the driver"
fi
miss=; for g in render video; do id -nG 2>/dev/null | tr ' ' '\n' | grep -qx "$g" || miss="$miss $g"; done
# A container user may hold the render node's group only as a bare gid (no name for it in /etc/group).
rgid=$(stat -c %g /dev/dri/renderD128 2>/dev/null)
if [ -z "$miss" ]; then emit host:gpu-groups ok "member of render and video"
elif [ -n "$rgid" ] && [ "$rgid" != 0 ] && id -G 2>/dev/null | tr ' ' '\n' | grep -qx "$rgid"; then
  emit host:gpu-groups ok "member of the renderD128 group (gid $rgid)"
else emit host:gpu-groups fail "not in group:$miss | fix: the user adds the account to render,video by hand (docs/setup/PREFLIGHT_GUIDE.md, Linux step 4), then logs in again"; fi
if command -v curl >/dev/null 2>&1 && $TMO curl -sI -o /dev/null -m 5 "$HOST_HUB_URL"; then
  emit host:proxy ok "$HOST_HUB_URL reachable"
else
  hub_up=
  if command -v curl >/dev/null 2>&1; then
    for m in $HOST_HUB_MIRRORS; do
      if $TMO curl -skI -o /dev/null -m 5 "$m"; then hub_up="$m"; break; fi
    done
  fi
  if [ -n "$hub_up" ]; then
    emit host:proxy ok "$HOST_HUB_URL did not answer, HF mirror $hub_up reachable: download HF files with HF_ENDPOINT=$hub_up"
  elif [ -n "$HTTPS_PROXY$https_proxy" ]; then
    emit host:proxy ok "proxy variable set (external endpoint check timed out)"
  else
    emit host:proxy fail "no proxy variable and $HOST_HUB_URL did not answer (tried mirrors: $HOST_HUB_MIRRORS) | fix: keep the route text flagged 'to be confirmed' until a route is known"
  fi
fi
free=$(df -Pk "$root" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
if [ -n "$free" ] && [ "$free" -ge "$HOST_MIN_DISK_GB" ]; then
  emit host:disk ok "${free} GB free"
else
  emit host:disk fail "${free:-unknown} GB free, need $HOST_MIN_DISK_GB | fix: free space or mount a larger volume"
fi

while [ $# -gt 0 ]; do
  kind="$1"; val="$2"; shift 2 || break
  case "$kind" in
    --lib)
      if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists "$val"; then
        emit "pkg-config:$val" ok "found"
      else
        emit "pkg-config:$val" fail "pkg-config --exists $val failed"
      fi ;;
    --model)
      # ${NAME:-default}rest: expand against the box env (no eval); any other val is tested literally.
      mname=$(printf '%s' "$val" | sed -n 's/^[$]{\([A-Za-z_][A-Za-z0-9_]*\):-\([^}]*\)}.*$/\1/p')
      path="$val"
      if [ -n "$mname" ]; then
        mdef=$(printf '%s' "$val" | sed -n 's/^[$]{\([A-Za-z_][A-Za-z0-9_]*\):-\([^}]*\)}.*$/\2/p')
        mrest=$(printf '%s' "$val" | sed -n 's/^[$]{[^}]*}\(.*\)$/\1/p')
        mval=$(printenv "$mname" 2>/dev/null)
        path="${mval:-$mdef}$mrest"
      fi
      if [ -e "$path" ]; then emit "model:$val" ok "exists $path"; else emit "model:$val" fail "missing $path"; fi ;;
    --env)
      if [ -n "$(printenv "$val" 2>/dev/null)" ]; then emit "env:$val" ok "set"; else emit "env:$val" fail "not set"; fi ;;
    --py)
      # report only (never a required check): "$PY" is the interpreter picked above by running it.
      if [ -n "$PY" ] && "$PY" -c "import $val" >/dev/null 2>&1; then emit "py:$val" ok "import"; else emit "py:$val" missing "import $val failed"; fi ;;
  esac
done
