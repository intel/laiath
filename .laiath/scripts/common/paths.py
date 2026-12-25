# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Locations of LAIATH workflow state under ``<repo>/.laiath`` and small accessors for it."""
from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

DIR_WORKFLOW = ".laiath"
DIR_TASKS = "tasks"
DIR_ARCHIVE = "archive"
DIR_SPEC = "spec"
DIR_SCRIPTS = "scripts"
FILE_DEVELOPER = ".developer"
FILE_CURRENT_TASK = ".current-task"
FILE_TASK_JSON = "task.json"

_ENV_NAME_VARS = ("USER", "USERNAME", "LOGNAME")


def get_repo_root(start=None):
    """Nearest ancestor of ``start`` (default: cwd) that holds a ``.laiath`` folder, else the cwd."""
    here = Path(start).resolve() if start else Path.cwd()
    for candidate in (here, *here.parents):
        if (candidate / DIR_WORKFLOW).is_dir():
            return candidate
    return Path.cwd()


def repo_relative(path, root=None):
    """Posix path of ``path`` relative to the code root, or None when outside every known root.

    Code root = ``root`` (default: the checkout holding cwd). In a worktree ``.laiath/tasks`` is a
    symlink to the primary checkout, so a path under it resolves outside the code root; it still
    counts when it resolves under the resolved ``<root>/.laiath/tasks`` and is returned in its
    ``.laiath/tasks/...`` form.
    """
    base = Path(root) if root else get_repo_root()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(base.resolve()).as_posix()
    except ValueError:
        pass
    tasks = base / DIR_WORKFLOW / DIR_TASKS
    try:
        rest = resolved.relative_to(tasks.resolve())
    except (ValueError, OSError):
        return None
    return (Path(DIR_WORKFLOW) / DIR_TASKS / rest).as_posix()


def _state_file(name, root):
    """Path of a file inside the workflow folder of ``root`` (repo root when omitted)."""
    base = Path(root) if root else get_repo_root()
    return base / DIR_WORKFLOW / name


def _read_text(path):
    """Stripped text of ``path`` or None when unreadable or blank."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def get_developer(root=None):
    """Name saved in ``.laiath/.developer`` (first ``name=`` entry), None when absent."""
    raw = _read_text(_state_file(FILE_DEVELOPER, root))
    if raw is None:
        return None
    for line in raw.splitlines():
        key, sep, value = line.partition("=")
        if sep and key == "name":
            return value.strip()
    return None


def default_developer(root):
    """Fallback identity: git user.name in ``root``, else the first set login variable."""
    try:
        done = subprocess.run(
            ["git", "config", "user.name"],
            cwd=root, capture_output=True, text=True, encoding="utf-8",
        )
        configured = done.stdout.strip()
    except OSError:
        configured = ""
    if configured:
        return configured
    values = (os.environ.get(var, "").strip() for var in _ENV_NAME_VARS)
    return next((v for v in values if v), None)


def get_developer_or_default(root=None):
    """Saved developer if any, otherwise the fallback identity."""
    base = root if root else get_repo_root()
    return get_developer(base) or default_developer(base)


def check_developer(root=None):
    return get_developer(root) is not None


def get_tasks_dir(root=None):
    base = Path(root) if root else get_repo_root()
    return base / DIR_WORKFLOW / DIR_TASKS


_SESSION_ENV_VARS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")
DIR_SESSIONS = ".sessions"


def session_id(env=None):
    """The single distinct session id from the environment, else None (conflicting values -> None)."""
    env = os.environ if env is None else env
    values = {str(env.get(var, "")).strip() for var in _SESSION_ENV_VARS}
    values.discard("")
    return values.pop() if len(values) == 1 else None


def _safe_sid(sid):
    return "".join(c if (c.isalnum() and c.isascii()) or c in "_-" else "_" for c in sid)[:64]


HOLDER_WINDOW_S = 30 * 60


def recent_creator(task_dir, window_s=HOLDER_WINDOW_S):
    """(safe sid, age s) of the session named by the task's `meta.created_by_sid` when that session's
    last session-log row is younger than `window_s`, else None (an orphan of a long-gone session)."""
    import json
    from datetime import timezone
    task_dir = Path(task_dir)
    try:
        sid = ((json.loads((task_dir / FILE_TASK_JSON).read_text(encoding="utf-8")).get("meta") or {}).get("created_by_sid") or "")
        lines = (task_dir / "session-log.jsonl").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError, AttributeError):
        return None
    if not sid:
        return None
    last = None
    for line in lines:
        try:
            row = json.loads(line)
            if row.get("sid") == sid:
                at = datetime.fromisoformat(str(row.get("at")))
                last = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
        except (ValueError, AttributeError, TypeError):
            continue
    if last is None:
        return None
    age = (datetime.now(timezone.utc) - last).total_seconds()
    return (_safe_sid(sid), max(age, 0.0)) if age < window_s else None


def _sessions_dir(root):
    return _state_file(DIR_SESSIONS, root)


def _pointer_file(root, session):
    """Pointer file for ``session`` (None = auto-detect from env); legacy file when no sid."""
    sid = session if session else session_id()
    if sid:
        return _sessions_dir(root) / (_safe_sid(sid) + ".task")
    return _state_file(FILE_CURRENT_TASK, root)


def get_current_task(root=None, session=None):
    """Repo-relative task path of this session, or None.

    With a known session id only that session's pointer counts (never the legacy file);
    without one the legacy ``.current-task`` is used.
    """
    own = _read_text(_pointer_file(root, session))
    if own is not None:
        return own
    sid = session if session else session_id()
    if not sid:
        return None  # no sid: the legacy file is the only pointer; never borrowed from the primary
    primary = _primary_of_linked_worktree(Path(root) if root else get_repo_root())
    if primary is None:
        return None
    return _read_text(_sessions_dir(primary) / (_safe_sid(sid) + ".task"))


def _primary_of_linked_worktree(base):
    """The primary checkout when ``base`` is a linked git worktree (its `.git` is a file `gitdir: <primary>/.git/worktrees/<n>`), else None.

    A session that bound its task in the primary checkout and later runs a script with cwd in the task's worktree
    has no pointer file there (`.sessions` is per checkout); the same sid's primary pointer names its task.
    """
    try:
        gitfile = Path(base) / ".git"
        if not gitfile.is_file():
            return None
        text = gitfile.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            return None
        gitdir = Path(text[len("gitdir:"):].strip())
        if not gitdir.is_absolute():
            gitdir = (Path(base) / gitdir).resolve()
        primary = gitdir.parent.parent.parent  # <primary>/.git/worktrees/<name>
        if gitdir.parent.name != "worktrees" or not (primary / DIR_WORKFLOW).is_dir():
            return None
        return primary
    except OSError:
        return None


def harness_state_root(start=None):
    """Root whose `.laiath/.sessions|.entries|.option-pipeline` a script should read.

    A linked worktree whose own `.laiath/` holds no session-binding dir (`.sessions`, `.entries`) resolves to the
    primary checkout (a session bound there has its state there); otherwise the checkout itself, as hooks use it.
    `.option-pipeline` is not a marker: hooks create it in every worktree, so it says nothing about where the session lives.
    """
    base = Path(start) if start else get_repo_root()
    primary = _primary_of_linked_worktree(base)
    if primary is not None and not any((base / DIR_WORKFLOW / d).exists() for d in (".sessions", ".entries")):
        return primary
    return base


def get_current_task_abs(root=None, session=None):
    pointed = get_current_task(root, session)
    if pointed is None:
        return None
    return (Path(root) if root else get_repo_root()) / pointed


def set_current_task(path, root=None, session=None):
    """Point the session at ``path`` (must be an existing directory under the root)."""
    base = Path(root) if root else get_repo_root()
    if not path or not (base / path).is_dir():
        return False
    target = _pointer_file(base, session)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(path, encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        return False
    return True


def clear_current_task(root=None, session=None):
    pointer = _pointer_file(root, session)
    try:
        if pointer.exists():
            pointer.unlink()
    except OSError:
        return False
    return True


def clear_pointers_to(task_rel, root=None):
    """Remove every session and legacy pointer that names ``task_rel`` (used by archive)."""
    want = str(task_rel).strip().replace("\\", "/").rstrip("/")
    files = [_state_file(FILE_CURRENT_TASK, root)]
    sdir = _sessions_dir(root)
    if sdir.is_dir():
        files += sorted(sdir.glob("*.task"))
    for f in files:
        got = _read_text(f)
        if got and got.replace("\\", "/").rstrip("/") == want:
            try:
                f.unlink()
            except OSError:
                pass


def sweep_stale_sessions(root=None, max_age_days=7):
    """Delete session pointer files, and the per-sid `.audit-loop-state/*.json` and `.ralph-state/*.json` files, untouched for ``max_age_days``; returns the count."""
    import time
    sdir = _sessions_dir(root)
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    for d, pat in ((sdir, "*.task"), (sdir.parent / ".audit-loop-state", "*.json"), (sdir.parent / ".ralph-state", "*.json")):
        if not d.is_dir():
            continue
        for f in d.glob(pat):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
                    removed += 1
            except OSError:
                pass
    return removed


def has_current_task(root=None, session=None):
    return get_current_task(root, session) is not None


def generate_task_date_prefix():
    return datetime.now().strftime("%m-%d")
