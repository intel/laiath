#!/usr/bin/env bash
# Incremental build of BOTH artifacts the live cases need: the laiath-api binary and the laiath-engine cdylib
# (`cargo build -p laiath-api` alone does not rebuild the engine .so; a stale engine silently serves old code).
# Usage: ensure_build.sh            build + print BUILD_SHA
#        ensure_build.sh --selftest check both cargo targets resolve (no compile)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
WS="$REPO/laiath"

if [ "${1:-}" = "--selftest" ]; then
  api="$WS/crates/laiath-api/Cargo.toml"; eng="$WS/crates/laiath-engine/Cargo.toml"
  grep -q '^name = "laiath-api"' "$api" || { echo "BUILD SELFTEST FAIL: laiath-api package missing"; exit 1; }
  grep -Eq '^sycl *=' "$api" && grep -Eq '^http *=' "$api" || { echo "BUILD SELFTEST FAIL: laiath-api lacks sycl/http features"; exit 1; }
  grep -q '^name = "laiath-engine"' "$eng" || { echo "BUILD SELFTEST FAIL: laiath-engine package missing"; exit 1; }
  grep -Eq '^sycl *=' "$eng" && grep -q 'cdylib' "$eng" || { echo "BUILD SELFTEST FAIL: laiath-engine lacks sycl feature or cdylib"; exit 1; }
  if command -v cargo >/dev/null 2>&1; then
    (cd "$WS" && cargo metadata --no-deps --offline --format-version 1 2>/dev/null | grep -q '"name":"laiath-engine"') \
      || echo "BUILD SELFTEST note: cargo metadata unavailable offline here; Cargo.toml check only"
  fi
  echo "BUILD SELFTEST PASS"
  exit 0
fi

if ! command -v icpx >/dev/null 2>&1 && [ -f /opt/intel/oneapi/setvars.sh ]; then
  # shellcheck disable=SC1091
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
fi
cd "$WS"
cargo build --release -p laiath-api --features sycl,http
cargo build --release -p laiath-engine --features sycl
echo "BUILD_SHA $(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD -- laiath 2>/dev/null || echo '+dirty')"
ls -la --time-style=long-iso target/release/laiath-api target/release/liblaiath_engine.so 2>/dev/null || ls -la target/release | grep -i laiath || true
