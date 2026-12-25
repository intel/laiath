#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PostToolUse hook: advise when a background shell has gone silent.

A background shell (Bash `run_in_background`) that has been alive longer than N minutes, whose output file has not changed for N
minutes, gets a one-line `additionalContext` notice at the agent's next tool call. N is env `LAIATH_BG_IDLE_MIN` (default 15;
a non-integer or a value <= 0 switches the hook off). The check runs at most once per 60 s per session (throttle = mtime of the
state file `<runs dir>/<sid>.idle.json`), and one shell is announced at most once per N minutes. Advisory only: never denies,
fails open, writes only the state file.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from _hook_errors import hook_error
    import _run_registry as reg
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR bg-idle-notice helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "bg-idle-notice"
THROTTLE_S = 60
MAX_LINES = 2
LINE = ("[bg-idle] shell {id} alive {age}m, no output for {idle}m ({out} size {size} B). Inspect it (read the output file, "
        "ps -p <pid> if you know it). Stop only a program you started, by its id; never a blanket kill (TaskStop is denied).")
_PAYLOAD = None


def _load_state(path):
    try:
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except FileNotFoundError:
        return {}
    except ValueError:
        return None    # corrupt state: stay silent


def main():
    global _PAYLOAD
    raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
    if not raw.strip():
        return
    p = json.loads(raw)
    _PAYLOAD = p
    if not isinstance(p, dict):
        return
    try:
        n = int(os.environ.get("LAIATH_BG_IDLE_MIN", "15"))
    except ValueError:
        return
    if n <= 0:
        return
    sid = p.get("session_id")
    if reg.path_of("x", sid) is None:
        return
    owner = p.get("agent_id") or None
    base = os.environ.get("CLAUDE_PROJECT_DIR") or p.get("cwd") or os.getcwd()
    now = time.time()
    state_path = os.path.join(reg.runs_dir(base), sid + ".idle.json")
    try:
        if now - os.stat(state_path).st_mtime < THROTTLE_S:
            return
    except FileNotFoundError:
        pass
    state = _load_state(state_path)
    if state is None:
        return
    lines = []
    for rid, row in reg.live_rows(base, sid, owner, now).items():
        out = row.get("out")
        if row.get("kind") != "shell" or not isinstance(out, str) or not out:
            continue
        try:
            st = os.stat(out)
        except OSError:
            continue
        age, idle = now - row["ts"], now - st.st_mtime
        last = state.get(rid)
        if age > n * 60 and idle > n * 60 and (not isinstance(last, (int, float)) or now - last > n * 60) and len(lines) < MAX_LINES:
            lines.append(LINE.format(id=rid, age=int(age // 60), idle=int(idle // 60), out=out[-60:], size=st.st_size))
            state[rid] = now
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:    # also refreshes the throttle mtime
        json.dump(state, f)
    if lines:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "\n".join(lines)}}))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
