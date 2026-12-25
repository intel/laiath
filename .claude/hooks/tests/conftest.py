# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pytest conftest for the hook tests.

`run_tests.py` names the checkout under test in LAIATH_HOOK_TEST_CHECKOUT, and `_hook_errors` writes no telemetry
line (hook.error, hook.deny) into that checkout. A pytest run that does not go through `run_tests.py` (a developer or
an agent running one file) has no such variable, so a hook run with CLAUDE_PROJECT_DIR at the real repo would append
to the real `.laiath/telemetry/events.ndjson`. Give a direct pytest run the same guard (`setdefault` keeps the runner's value).

`run_tests.py` also pins two variables for every child: the first-denial text (`LAIATH_HOOK_REPEAT_OFF=1`) and the claim-audit mode
`full` (`LAIATH_CLAIM_AUDIT`, which defaults to `off`). A direct pytest run gets the same pins before every test, so a test that
pops or sets one of them (several do, to test the other value; `LAIATH_HOOK_DETAIL_INLINE` is restored the same way) cannot leak the change into the
tests that run after it.
"""
import contextlib
import os
import sys

import pytest

os.environ.setdefault("LAIATH_HOOK_TEST_CHECKOUT",
                      os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))


_PINNED = ("LAIATH_HOOK_REPEAT_OFF", "LAIATH_CLAIM_AUDIT", "LAIATH_HOOK_DETAIL_INLINE")


@contextlib.contextmanager
def pinned_env():
    """Pin the runner's values for the body and put every pinned variable back to its exact state before it (unset stays unset)."""
    saved = {k: os.environ.get(k) for k in _PINNED}
    os.environ.setdefault("LAIATH_HOOK_REPEAT_OFF", "1")
    os.environ.setdefault("LAIATH_CLAIM_AUDIT", "full")
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(autouse=True)
def _runner_env_pins():
    with pinned_env():
        yield


@pytest.fixture(autouse=True)
def _sys_path_restored():
    """Put `sys.path` back after every test. A test that loads a hook file again and again (each load runs the hook's
    `sys.path.insert(0, hooks_dir)`) grows the list by one entry per load; the multiprocessing forkserver of a later test
    passes `sys.path` on its `-c` command line, and past the 128 KB single-argument limit its exec fails
    (BrokenPipeError in `ProcessPoolExecutor`)."""
    saved = list(sys.path)
    try:
        yield
    finally:
        sys.path[:] = saved
