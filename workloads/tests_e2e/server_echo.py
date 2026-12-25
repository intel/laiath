#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared launcher helpers: driver-stdout echo for the SERVER_ARGV / PHASE
contract (`validation-testset.md` s5a "Driver output contract") plus
`server_env` (engine-lib search path) and `wait_ready` (fail-fast readiness).

Every shared launcher that spawns a laiath-api server for a validation case
with a declared `server.argv` must call `echo_server_argv` immediately before
its `subprocess.Popen(...)`, and `echo_phase` at real phase boundaries (e.g.
server-ready). `validation_status.py run` parses these lines out of the
run log (`_SERVER_ARGV_RE` / `_PHASE_RE`) to lift the argv-mismatch and
phase-timing checks off INCONCLUSIVE(no-argv-echo).

Lives in `tests_e2e/` (not `.laiath/scripts/`) so the workload drivers stay
the layer that knows their own Popen argv; the harness only parses stdout.
"""
from __future__ import annotations

import os
import shlex
import time
import urllib.request


def server_env(exe, base=None) -> dict:
    """Copy of `base` (default `os.environ`) with `dirname(exe)` prepended to
    `PATH` on Windows, else `LD_LIBRARY_PATH`, so the engine cdylib next to
    the exe is found.
    """
    env = dict(os.environ if base is None else base)
    key, sep = ("PATH", os.pathsep) if os.name == "nt" else ("LD_LIBRARY_PATH", ":")
    d = os.path.dirname(str(exe))
    env[key] = d + sep + env[key] if env.get(key) else d
    return env


def wait_ready(base_url, proc, timeout=None, interval=2.0) -> bool:
    """Poll `<base_url>/ready` until 200 (True). Returns False as soon as
    `proc` exits (fail fast on a crashed server). `timeout=None` (default) sets
    no deadline: wait until ready or the server process exits; a number keeps
    a deadline of that many seconds (False on expiry).
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = None if timeout is None else time.time() + timeout
    while deadline is None or time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            # basis: one poll; the loop re-polls
            with opener.open(base_url.rstrip("/") + "/ready", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(interval)
    return False


def echo_server_argv(argv) -> None:
    """Print `SERVER_ARGV <shell-quoted argv>` for the exact list about to be
    passed to `subprocess.Popen`. `argv[0]` (the exe path) is NOT echoed —
    only `argv[1:]`. Call this once per server start, right before Popen.
    """
    print("SERVER_ARGV " + shlex.join(str(a) for a in argv[1:]), flush=True)


def echo_phase(name: str, seconds: float) -> None:
    """Print `PHASE <name> <seconds>s` at a real phase boundary. `name` must
    be whitespace-free (matches `_PHASE_RE`'s `\\S+`); use a distinct name per
    call within one run log, since `_parse_phases` keys a dict by name.
    """
    print(f"PHASE {name} {seconds:.1f}s", flush=True)
