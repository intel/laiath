# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers of the stale-binary guard for remote exec (stdlib only, import-light).

Parses the LAIATH_GPU_SYNC hook output (SYNCED / EXEC / STAMP lines), reads and compares the remote
`.synced_commit` stamp, measures local-vs-remote clock skew, and runs a sync hook command.
`run(cmd) -> (rc, out)` is always the caller's callable (out = stdout + stderr merged); wrapper banner lines
(`REMOTE-TEST box=...`, `SHIP-DIR ...`) are ignored by every parser here.
"""
from __future__ import annotations

import os
import posixpath
import re
import subprocess
import time

STAMP_FILE = ".synced_commit"
MANIFEST_FILE = ".synced_manifest"
SHIP_FILE = ".synced_ship"
SKEW_WARN_S = 60  # prd.md:11 "warn above ~60 s"

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_EXEC_RE = re.compile(r"^(?:EXEC\s+)?cd\s+'([^']*)'")
_FLOAT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")


def parse_sync(out: str) -> dict:
    """Last value of each SYNCED / EXEC / STAMP line; None when absent."""
    res = {"synced": None, "exec": None, "stamp": None}
    for raw in (out or "").splitlines():
        line = raw.strip()
        for key, prefix in (("synced", "SYNCED "), ("exec", "EXEC "), ("stamp", "STAMP ")):
            if line.startswith(prefix):
                res[key] = line[len(prefix):].strip()
    return res


def exec_tree(exec_line) -> "str | None":
    """The dir of an `EXEC cd '<dir>' && ...` line (the `EXEC ` prefix is optional)."""
    if not exec_line:
        return None
    m = _EXEC_RE.match(exec_line.strip())
    return m.group(1) if m else None


def stamp_read_cmd(path: str) -> str:
    if "'" in path:
        raise ValueError(f"stamp path must not contain a single quote: {path!r}")
    return f"cat '{path}' 2>/dev/null || echo STAMP-MISSING"


def check_stamp(run, path: str, want: str) -> tuple:
    """Return (verdict, got): ok | mismatch | missing | unreachable (rc 255)."""
    rc, out = run(stamp_read_cmd(path))
    if rc == 255:
        return "unreachable", None
    got = None
    for raw in (out or "").splitlines():
        line = raw.strip()
        if _SHA_RE.match(line) or line == "STAMP-MISSING":
            got = line
            break
    if got is None or got == "STAMP-MISSING":
        return "missing", None
    return ("ok" if got == want else "mismatch"), got


def ship_path(stamp_path: str) -> str:
    return posixpath.dirname(stamp_path) + "/" + SHIP_FILE


def check_stamp_ship(run, path: str, want: str, want_ship=None, compare_ship: bool = False) -> tuple:
    """Return (verdict, got, ship): check_stamp verdicts plus `reshipped` (sha ok, ship id differs from want_ship)."""
    # RT-48: stamp FIRST, then the id. The writer removes stamp and id at its first change and writes the id before
    # the stamp, so a stamp-then-id read can never pair an old id with a re-written stamp (readers take no flock).
    rc, out = run(stamp_read_cmd(path) + "; echo \"SHIP-ID $(cat '" + ship_path(path) + "' 2>/dev/null)\"")
    if rc == 255:
        return "unreachable", None, None
    got = None
    ship = None
    for raw in (out or "").splitlines():
        line = raw.strip()
        if got is None and (_SHA_RE.match(line) or line == "STAMP-MISSING"):
            got = line
        elif line.startswith("SHIP-ID "):
            ship = line[len("SHIP-ID "):].strip() or None
        elif line == "SHIP-ID":
            ship = None
    if got is None or got == "STAMP-MISSING":
        return "missing", None, ship
    if got != want:
        return "mismatch", got, ship
    if compare_ship and ship != want_ship:
        return "reshipped", got, ship
    return "ok", got, ship


def clock_skew(run, clock=time.time) -> "tuple | None":
    """(skew_s, rtt_s) = remote clock minus the local midpoint of the call; None when unreadable."""
    t0 = clock()
    rc, out = run("date +%s.%N | grep -v N || date +%s")
    t1 = clock()
    if rc == 255:
        return None
    remote = None
    for raw in (out or "").splitlines():
        line = raw.strip()
        if _FLOAT_RE.match(line):
            remote = float(line)
    if remote is None:
        return None
    return remote - (t0 + t1) / 2.0, t1 - t0


def skew_line(skew: float, rtt: float, target: str) -> str:
    level = "warn" if abs(skew) > SKEW_WARN_S else "ok"
    return (f"CLOCK-SKEW {level} skew_s={skew:+.1f} rtt_s={rtt:.1f} "
            f"threshold_s={SKEW_WARN_S} target={target}")


def run_sync(sync_cmd, commit, case_cmd, cwd, env, task_rel="", base=False) -> dict:
    """Run the LAIATH_GPU_SYNC hook command (bash -c, stdin closed) and parse its output."""
    e = dict(os.environ)
    if env:
        e.update(env)
    e["LAIATH_SYNC_COMMIT"] = commit
    e["LAIATH_CASE_CMD"] = case_cmd
    if task_rel:
        e["LAIATH_TASK_DIR"] = task_rel
    if base:
        e["LAIATH_SYNC_TREE"] = "base"
    p = subprocess.run(["bash", "-c", sync_cmd], cwd=cwd, env=e, stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    out = p.stdout or ""
    res = {"rc": p.returncode, "out": out}
    res.update(parse_sync(out))
    return res
