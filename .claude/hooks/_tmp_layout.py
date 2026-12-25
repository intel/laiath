# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hook-side twin of `.laiath/scripts/laiath_tmp.py` (session and task temp dirs), stdlib only.

Hooks cannot import `laiath_tmp` (the hook snapshot carries too few `.laiath/scripts` files), so they load this module
from the hooks dir. The algorithms and constants equal those of `laiath_tmp`; `tests/meta/test_tmp_layout_drift.py`
pins the equality. Layout: `docs/harness/tmp-cache-layout.md`.
"""
import json
import os
import re
import time
from pathlib import Path

SID_LEN = 8
OWNER_NAME = ".owner"
NO_TASK_PREFIX = "no-task-"
_SESSION_ENV = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")


def _base(root):
    override = os.environ.get("LAIATH_TMP_ROOT")
    return Path(override) if override else Path(root) / ".laiath" / "tmp"


def _safe_sid(sid):
    return "".join(c if (c.isalnum() and c.isascii()) or c in "_-" else "_" for c in str(sid))[:64]


def _proc_start(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            data = fh.read()
        return int(data[data.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _owner_pid():
    """Pid stamped on `s/` and `t/`: the parent, or this process when orphaned (ppid <= 1)."""
    pp = os.getppid()
    return os.getpid() if pp <= 1 else pp


def write_owner(path, sid=None, pid=None):
    """Stamp `<path>/.owner`. A CLI caller stamps its invoking shell, so a CLI-only dir is protected by TTL (7 d / 30 d, refreshed by every call)."""
    path = Path(path)
    pid = os.getpid() if pid is None else pid
    body = {"v": 1, "pid": pid, "sid": sid, "start": int(time.time()), "pid_start": _proc_start(pid)}
    tmp = path / (OWNER_NAME + f".{pid}.tmp")
    try:
        tmp.write_text(json.dumps(body), encoding="utf-8")
        os.replace(tmp, path / OWNER_NAME)
    except OSError:
        pass
    return path


def session_id(payload=None):
    vals = {os.environ.get(k, "").strip() for k in _SESSION_ENV}
    vals.discard("")
    if len(vals) == 1:
        return vals.pop()
    if isinstance(payload, dict):
        sid = payload.get("session_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
    return None


def session_key(payload=None):
    sid = session_id(payload)
    return _safe_sid(sid)[:SID_LEN] if sid else f"p{os.getppid()}"


def _task_ref(root, sid):
    laiath = os.path.join(str(root), ".laiath")
    paths = []
    if sid:
        paths.append(os.path.join(laiath, ".sessions", _safe_sid(sid)[:64] + ".task"))
        if os.environ.get("LAIATH_HEADLESS_GOAL", "") == "1":
            paths.append(os.path.join(laiath, ".current-task"))
    else:
        paths.append(os.path.join(laiath, ".current-task"))
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                ref = fh.read(4096).strip()
        except OSError:
            continue
        if ref:
            return ref
    return ""


def task_key(root, payload=None):
    sid = session_id(payload)
    ref = _task_ref(root, sid).replace("\\", "/").rstrip("/")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", ref.rsplit("/", 1)[-1])[:64] if ref else ""
    if name in ("", ".", ".."):
        return NO_TASK_PREFIX + session_key(payload)
    return name


def _ensure(path, sid):
    path.mkdir(parents=True, exist_ok=True)
    write_owner(path, sid, _owner_pid())
    return path


def session_dir(root, payload=None):
    return _ensure(_base(root) / "s" / session_key(payload), session_id(payload))


def task_dir(root, payload=None):
    return _ensure(_base(root) / "t" / task_key(root, payload), session_id(payload))
