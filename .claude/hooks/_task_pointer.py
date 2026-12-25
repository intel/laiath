# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Session-scoped current-task pointer for hooks (stdlib only, bounded reads via `_safe_io`).

Storage: `.laiath/.sessions/<safe-sid>.task` holds a repo-relative task path (same format as the legacy
`.laiath/.current-task`). Resolution: a known session id reads ONLY its own session file (absent -> None, never the
legacy file, so one session never inherits another's task); an unknown id reads the legacy `.current-task`
(tests, humans). Exception: a headless run (`LAIATH_HEADLESS_GOAL=1`) whose launcher wrote the legacy pointer before
`claude` started falls back to it when the session has no file of its own.

Resume support (`resume_candidates`, read only): lists prior tasks from `<task>/session-log.jsonl` and `meta.worktree`
so a conversation without a pointer can continue one deliberately; nothing here ever binds a task.
"""
import json
import os
import re
import time
from datetime import datetime, timezone

try:
    import _safe_io as _sio
except Exception:  # pragma: no cover - hooks dir always on sys.path
    _sio = None

_ENV_KEYS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")
_MAX = 4096
_SUB_RE = re.compile(r"/([^/\\]+)/subagents/")


def _safe(sid):
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(sid))[:64]


def _read(path):
    try:
        if _sio is not None:
            return _sio.read_text(path, _MAX).strip()
        with open(path, encoding="utf-8") as fh:
            return fh.read(_MAX).strip()
    except OSError:
        return ""


_PAYLOAD = None


def set_payload(payload):
    """Remember the hook payload of this process so deep helpers (which take only a root) resolve the same session."""
    global _PAYLOAD
    _PAYLOAD = payload if isinstance(payload, dict) else None


def session_id(payload=None):
    """Payload session id (parent sid for a sidechain payload), else the single env value, else None."""
    if payload is None:
        payload = _PAYLOAD
    if isinstance(payload, dict):
        tp = payload.get("agent_transcript_path")
        if isinstance(tp, str) and tp:
            m = _SUB_RE.search(tp.replace("\\", "/"))
            if m and m.group(1):
                return m.group(1)
        sid = payload.get("session_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
    vals = {os.environ.get(k, "").strip() for k in _ENV_KEYS}
    vals.discard("")
    if len(vals) == 1:
        return vals.pop()
    return None


def _sessions_dir(root):
    return os.path.join(str(root), ".laiath", ".sessions")


def pointer_path(root, payload=None):
    """The file a `start` would write for this session: the session file with a sid, else the legacy file."""
    sid = session_id(payload)
    if sid:
        return os.path.join(_sessions_dir(root), _safe(sid) + ".task")
    return os.path.join(str(root), ".laiath", ".current-task")


def _legacy(root):
    return os.path.join(str(root), ".laiath", ".current-task")


def read_pointer_strict(root, payload=None):
    """Pointer text; raises FileNotFoundError when absent and another OSError when present but unreadable (callers that
    fail closed on an unreadable pointer). Same resolution rule as `read_current_task`."""
    if _sio is None:
        raise FileNotFoundError("_safe_io unavailable: pointer unreadable (fail closed)")
    sid = session_id(payload)
    if sid:
        try:
            return _sio.read_text(os.path.join(_sessions_dir(root), _safe(sid) + ".task"), _MAX).strip()
        except FileNotFoundError:
            if os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
                return _sio.read_text(_legacy(root), _MAX).strip()
            raise
    return _sio.read_text(_legacy(root), _MAX).strip()


def read_current_task(root, payload=None):
    """Repo-relative task path (as stored) or None."""
    sid = session_id(payload)
    if sid:
        ref = _read(os.path.join(_sessions_dir(root), _safe(sid) + ".task"))
        if not ref and os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
            ref = _read(_legacy(root))
        return ref or None
    return _read(_legacy(root)) or None


def read_current_task_abs(root, payload=None):
    """Absolute task directory path (str) or None. Existence is not checked."""
    ref = read_current_task(root, payload)
    if not ref:
        return None
    ref = ref.replace("\\", "/")
    if os.path.isabs(ref):
        return ref
    return os.path.join(str(root), ref)


def clear_own(root, payload=None):
    """Remove only this session's pointer (with no sid: the legacy file). Never touches another session's file."""
    try:
        os.unlink(pointer_path(root, payload))
    except OSError:
        pass


def sweep_stale(root, max_age_days=7):
    """Delete session pointer files, and the per-sid `.audit-loop-state/*.json` and `.ralph-state/*.json` files, untouched for `max_age_days`."""
    cutoff = time.time() - max_age_days * 86400
    laiath = os.path.dirname(_sessions_dir(root))
    for d, ext in ((_sessions_dir(root), ".task"), (os.path.join(laiath, ".audit-loop-state"), ".json"),
                   (os.path.join(laiath, ".ralph-state"), ".json")):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            if not n.endswith(ext):
                continue
            p = os.path.join(d, n)
            try:
                if os.path.isfile(p) and os.stat(p).st_mtime < cutoff:
                    os.unlink(p)
            except OSError:
                pass


def current_task_path(root, payload=None):
    """`pathlib.Path` of the session's task directory, or None (drop-in for `common.paths.get_current_task_abs`)."""
    from pathlib import Path
    p = read_current_task_abs(root, payload)
    return Path(p) if p else None


LIVE_WINDOW_S = 30 * 60
_DONE = ("completed", "archived", "cancelled", "done")


def _parse_ts(text):
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (ValueError, TypeError):
        return 0.0


def _same_dir(a, b):
    try:
        a = os.path.realpath(str(a))
        b = os.path.realpath(str(b))
    except (OSError, ValueError):
        return False
    return bool(a) and bool(b) and (a == b or a.startswith(b.rstrip("/") + "/"))


def _last_log(task_dir):
    """Last parsable row of `<task>/session-log.jsonl` (tail read, bounded), else {}."""
    path = os.path.join(task_dir, "session-log.jsonl")
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 8192))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return {}
    for ln in reversed(lines):
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if isinstance(row, dict):
            return row
    return {}


def holder_state(root, task_rel, my_sid=None, now=None):
    """(holder sid or "", age seconds or None, live bool) of the freshest OTHER session bound to `task_rel`.

    Live = that session's pointer file names the task and is newer than 30 minutes (the session-log row of the last
    binding is checked by the caller)."""
    now = time.time() if now is None else now
    want = str(task_rel).replace("\\", "/").rstrip("/")
    mine = _safe(my_sid) if my_sid else ""
    best = ("", None, False)
    d = _sessions_dir(root)
    try:
        names = os.listdir(d)
    except OSError:
        return best
    for n in names:
        if not n.endswith(".task") or n[:-5] == mine:
            continue
        p = os.path.join(d, n)
        if _read(p).replace("\\", "/").rstrip("/") != want:
            continue
        try:
            age = now - os.stat(p).st_mtime
        except OSError:
            continue
        if best[1] is None or age < best[1]:
            best = (n[:-5], age, age < LIVE_WINDOW_S)
    return best


def resume_candidates(root, cwd=None, my_sid=None, now=None, limit=0):
    """Ranked resume candidates: same cwd/worktree first, then newest binding. Each row is a dict with keys
    task, rel, title, status, last_sid, age_s, live, same_cwd, worktree. Read only; never binds."""
    now = time.time() if now is None else now
    cwd = cwd or os.getcwd()
    tdir = os.path.join(str(root), ".laiath", "tasks")
    rows = []
    try:
        names = os.listdir(tdir)
    except OSError:
        return rows
    for name in names:
        td = os.path.join(tdir, name)
        tj = os.path.join(td, "task.json")
        if not os.path.isfile(tj):
            continue
        try:
            info = json.loads(_read(tj) or "{}")
        except ValueError:
            continue
        if not isinstance(info, dict) or str(info.get("status", "")) in _DONE:
            continue
        meta = info.get("meta") if isinstance(info.get("meta"), dict) else {}
        wt = meta.get("worktree") if isinstance(meta.get("worktree"), dict) else {}
        last = _last_log(td)
        if not last and not wt:
            continue
        rel = ".laiath/tasks/" + name
        at = _parse_ts(last.get("at")) if last else 0.0
        hsid, hage, hlive = holder_state(root, rel, my_sid, now)
        last_sid = str(last.get("sid") or "")
        if hsid:
            last_sid = hsid
        elif at and last_sid and last_sid != (my_sid or "") and now - at < LIVE_WINDOW_S:
            hlive = True
        age = hage if hage is not None else (now - at if at else None)
        wpath = str(wt.get("path") or "") if wt and not wt.get("removed_at") else ""
        same = bool(wpath and _same_dir(cwd, wpath)) or bool(last.get("cwd") and _same_dir(cwd, last.get("cwd")))
        rows.append({"task": name, "rel": rel, "title": str(info.get("title") or ""), "status": str(info.get("status") or ""),
                     "last_sid": last_sid, "age_s": age, "live": bool(hlive), "same_cwd": same, "worktree": wpath,
                     "_at": at})
    rows.sort(key=lambda r: (not r["same_cwd"], -(r["_at"] or 0.0)))
    for r in rows:
        r.pop("_at", None)
    return rows[:limit] if limit else rows


def _fmt_age(sec):
    if sec is None:
        return "age unknown"
    sec = int(sec)
    if sec < 3600:
        return f"{sec // 60} min ago"
    if sec < 86400:
        return f"{sec // 3600} h ago"
    return f"{sec // 86400} d ago"


def format_candidates(rows):
    """One line per candidate for `task.py resume` and the SessionStart block."""
    out = []
    for r in rows:
        live = "LIVE holder" if r["live"] else "holder idle"
        where = " same-cwd" if r["same_cwd"] else ""
        sid = r["last_sid"][:8] or "?"
        wt = f" worktree={r['worktree']}" if r["worktree"] else ""
        out.append(f"- {r['task']} [{r['status']}] last holder {sid} {_fmt_age(r['age_s'])}, {live}{where}{wt}")
    return "\n".join(out)
