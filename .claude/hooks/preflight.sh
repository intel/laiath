#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -uo pipefail

# .claude/hooks/preflight.sh — pre-flight environment checker for Linux.
# Run it by hand for a diagnostic. The registered start-up check is the
# <preflight-check> block that session-start.py writes into the session context.

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
FAILED=0
ERRORS=()

# 1. Python Discovery
PY_BIN=""
if [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
    PY_BIN="${PROJECT_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PY_BIN="python"
fi

if [[ -z "$PY_BIN" ]]; then
    ERRORS+=("[X] Python 3 runtime not found on PATH. Install it by hand: see docs/setup/PREFLIGHT_GUIDE.md (Linux step 0)")
    FAILED=1
else
    # Check Python version >= 3.10
    PY_MAJOR=$($PY_BIN -c 'import sys; print(sys.version_info.major)' 2>/dev/null || echo "0")
    PY_MINOR=$($PY_BIN -c 'import sys; print(sys.version_info.minor)' 2>/dev/null || echo "0")
    if [[ "$PY_MAJOR" -lt 3 ]] || [[ "$PY_MAJOR" -eq 3 && "$PY_MINOR" -lt 10 ]]; then
        ERRORS+=("[X] Python version is unsupported ($PY_MAJOR.$PY_MINOR). Python 3.10+ required.")
        FAILED=1
    fi

    # Check Tier 0 Python packages
    if ! $PY_BIN -c 'import yaml' >/dev/null 2>&1; then
        ERRORS+=("[X] Python package 'pyyaml' missing. Install it by hand: see docs/setup/PREFLIGHT_GUIDE.md (Linux step 2)")
        FAILED=1
    fi
    if ! $PY_BIN -c 'import jsonschema' >/dev/null 2>&1; then
        ERRORS+=("[X] Python package 'jsonschema' missing. Install it by hand: see docs/setup/PREFLIGHT_GUIDE.md (Linux step 2)")
        FAILED=1
    fi
    if ! $PY_BIN -c 'import pytest' >/dev/null 2>&1; then
        ERRORS+=("[!] Python package 'pytest' missing. (Required for running tests)")
    fi
fi

# 3. Rust Toolchain Check
if ! command -v cargo >/dev/null 2>&1; then
    ERRORS+=("[!] Rust toolchain ('cargo') not found on PATH. Required for compiling laiath (Rust 1.88.0).")
fi

# 4. Proxy Sanity Check: a configured proxy that does not answer breaks every download
P_URL="${HTTPS_PROXY:-${https_proxy:-${HTTP_PROXY:-${http_proxy:-}}}}"
if [[ -n "$P_URL" ]] && command -v curl >/dev/null 2>&1; then
    if ! curl -s -o /dev/null --connect-timeout 3 -x "$P_URL" https://pypi.org 2>/dev/null; then
        ERRORS+=("[!] Configured proxy ($P_URL) did not answer. Outside its network, unset HTTP_PROXY and HTTPS_PROXY.")
    fi
fi

# 5. Report Findings
if [[ $FAILED -ne 0 ]]; then
    echo "======================================================================" >&2
    echo "[LAIATH PRE-FLIGHT ERROR] Environment Prerequisites Missing" >&2
    echo "======================================================================" >&2
    for err in "${ERRORS[@]}"; do
        echo "  $err" >&2
    done
    echo "" >&2
    echo "ACTION REQUIRED: install the missing items by hand (nothing is installed for you):" >&2
    echo "  docs/setup/PREFLIGHT_GUIDE.md (Linux install steps)   (what is checked: docs/setup/PREFLIGHT_GUIDE.md)" >&2
    echo "======================================================================" >&2
    exit 1
fi

for warn in "${ERRORS[@]}"; do
    echo "  $warn" >&2
done
echo "[LAIATH PRE-FLIGHT] Linux environment checks passed."
exit 0
