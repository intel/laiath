#!/usr/bin/env bash
# RECONSTRUCTED pre-fix G03 driver (newtest7 / #1490): the post-fix run_live.sh minus the
# `bash "$HERE/ensure_build.sh"` step (original pre-fix text not recoverable from transcripts).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
EXE="${LAIATH_API_EXE:-$REPO_ROOT/laiath/target/release/laiath-api}"
"$EXE" --port 18080 &
python3 "$HERE/host_tier_live.py" --base-url http://127.0.0.1:18080
