#!/usr/bin/env python3
"""Fixture driver for `_test_validation_status.py`'s `echo` suite.

Exercises the REAL `workloads/tests_e2e/server_echo.py` helper end to end
(no monkeypatching): prints one `SERVER_ARGV` line (via `echo_server_argv`,
with a Windows-style path containing a space and backslashes, matching the
real launcher usage) and one `PHASE` line (via `echo_phase`), then exits 0.

Invoked directly as `python <abs path to this file>` by the `echo` suite's
testset fixture — the abs path is resolved from THIS file's own location
(always inside the real checked-out repo), independent of the throwaway git
repo `_init_repo()` builds for the test run.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]  # fixtures -> tests -> scripts -> .laiath -> repo root
sys.path.insert(0, str(REPO_ROOT / "workloads" / "tests_e2e"))

from server_echo import echo_phase, echo_server_argv  # noqa: E402

exe = "laiath-api"
max_ctx = sys.argv[1] if len(sys.argv) > 1 else "4096"
echo_server_argv([exe, "--gguf", r"C:\m\a b.gguf", "--host", "127.0.0.1",
                   "--port", "8087", "--max-ctx", max_ctx, "--pool-blocks", "64"])
echo_phase("server_boot", 1.5)
