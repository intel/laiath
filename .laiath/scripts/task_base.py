# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validation base = the code base before the task's changes.

The task start commit is recorded in task.json under ``base_commit`` (writers:
``task.py create`` / ``task.py set-base-commit``).
Every base reader resolves it through :func:`resolve_base`; readers never write
task.json. Stdlib only (a hook loads this file by path). No path reads
``main`` / ``origin/main`` for a task with a record.

Record shape (plan.md section 7.1)::

    "base_commit": {"sha": "<40-hex>" | null, "how": "create|start|manual",
                    "branch": "<branch at capture>" | null}
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

FIELD = "base_commit"
_GIT_TIMEOUT = 5

_FIX = ("fix: python .laiath/scripts/task.py set-base-commit <task-dir> <sha>, "
        "or pass --base / set $LAIATH_VALIDATION_BASE")


class BaseStop(Exception):
    """The recorded base does not fit HEAD; ``str(e)`` is the stop line."""

    def __init__(self, code: str, reason: str) -> None:
        self.code = code
        self.reason = reason
        super().__init__(f"BASE-STOP {code}: {reason}; {_FIX}")


class Resolved(NamedTuple):
    sha: str | None
    source: str
    note: str


def _git(repo: Path, *args: str) -> tuple[int, str]:
    """Run git in ``repo``; returns ``(rc, stdout)``. A timeout gives rc 124."""
    try:
        p = subprocess.run(
            ["git", "-c", "i18n.logOutputEncoding=UTF-8", *args],
            cwd=str(repo), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=_GIT_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return 124, ""
    return p.returncode, p.stdout.strip()


def _current_branch(repo: Path) -> str:
    rc, out = _git(repo, "branch", "--show-current")
    return out if rc == 0 else ""


def capture(repo: Path, how: str, rev: str = "HEAD") -> dict:
    """Build a C-REC record for ``rev``. Unborn HEAD -> ``sha`` None."""
    rc, out = _git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}")
    if rc == 0 and out:
        sha: str | None = out
    elif rev == "HEAD":
        sha = None
    else:
        raise ValueError(f"cannot resolve revision {rev!r} to a commit")
    return {"sha": sha, "how": how, "branch": _current_branch(repo) or None}


def observe(repo: Path, rec: dict) -> str:
    """Return the effective base sha for ``rec``; read-only. Raises BaseStop."""
    sha = rec.get("sha")
    if not sha:
        raise BaseStop("unborn", "the base was recorded while HEAD was unborn (no commit)")
    rec_branch = rec.get("branch")
    if rec_branch:
        cur = _current_branch(repo)
        if cur and cur != rec_branch:
            raise BaseStop(
                "branch-changed",
                f"the base was recorded on branch {rec_branch}, HEAD is on {cur}; "
                f"if {cur} was made after the record, run set-base-commit with its initial commit")
    rc, _ = _git(repo, "cat-file", "-e", f"{sha}^{{commit}}")
    if rc != 0:
        raise BaseStop("missing-sha", "the recorded base commit is not in this clone (shallow or other clone)")
    rc, _ = _git(repo, "merge-base", "--is-ancestor", sha, "HEAD")
    if rc != 0:
        raise BaseStop("not-ancestor", "the recorded base commit is not an ancestor of HEAD (rebased onto another head)")
    return sha


def _configured_base_branch(repo: Path) -> str:
    """Branch part of the resolved base (`laiath_resolve.base_branch`); `main` is the documented default."""
    import laiath_resolve  # lazy: hooks and tests copy task_base.py alone into scratch trees

    return laiath_resolve.base_branch(repo)


def checkout_root(task_dir: Path) -> Path | None:
    """Checkout root for a path inside a task dir. `.laiath/tasks` is a symlink to the primary in a worktree, so
    `git rev-parse --show-toplevel` on the task dir names the primary; when the cwd is a worktree of the same
    repository (same git common dir) the cwd's toplevel wins (same rule as repo_ult._repo_root). None: not in git."""
    rc, top = _git(Path(task_dir), "rev-parse", "--show-toplevel")
    if rc != 0 or not top:
        return None
    root = Path(top)
    crc, ctop = _git(Path.cwd(), "rev-parse", "--show-toplevel")
    if crc == 0 and ctop and Path(ctop).resolve() != root.resolve():
        r1, c1 = _git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")
        r2, c2 = _git(Path(ctop), "rev-parse", "--path-format=absolute", "--git-common-dir")
        if r1 == 0 and r2 == 0 and c1 and Path(c1).resolve() == Path(c2).resolve():
            return Path(ctop)
    return root


def _legacy_note(repo: Path, tj: dict, base_branch: str) -> str:
    parts = ["no base_commit recorded; run python .laiath/scripts/task.py set-base-commit <task-dir> "
             "to pin the base"]
    cur = _current_branch(repo)
    if base_branch == tj.get("branch") or (cur and base_branch == cur):
        parts.append(f"base_branch '{base_branch}' is the task's own branch")
    # the base branch is the one configured in worktree.yaml (fallback 'main')
    if not cur and base_branch == _configured_base_branch(repo):
        parts.append(f"HEAD is detached and base_branch is '{base_branch}'")
    return "; ".join(parts)


def resolve_base(repo: Path, task_dir: Path | None, cli_base: str | None = None) -> Resolved:
    """flag > env > recorded base_commit > legacy merge-base with base_branch > none."""
    if cli_base:
        return Resolved(cli_base, "flag", "")
    env = os.environ.get("LAIATH_VALIDATION_BASE")
    if env:
        return Resolved(env, "env", "")
    if task_dir is None:
        return Resolved(None, "none", "no task dir")
    try:
        tj = json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Resolved(None, "none", "task.json unreadable")
    if not isinstance(tj, dict):
        return Resolved(None, "none", "task.json is not an object")
    if FIELD in tj:
        rec = tj[FIELD]
        try:
            if not isinstance(rec, dict):
                raise BaseStop("unborn", "the base_commit record is not an object")
            return Resolved(observe(repo, rec), f"recorded:{rec.get('how')}", "")
        except BaseStop as e:
            return Resolved(None, "stop", str(e))
        except Exception as e:  # noqa: BLE001 - any git/IO failure is a stop, never a traceback
            return Resolved(None, "stop", f"BASE-STOP git-error: {type(e).__name__}: {e}; {_FIX}")
    base_branch = tj.get("base_branch")
    if not base_branch:
        return Resolved(None, "none", "no base_commit recorded and no base_branch")
    try:
        rc, out = _git(repo, "merge-base", "HEAD", base_branch)
        note = _legacy_note(repo, tj, base_branch)
    except Exception as e:  # noqa: BLE001
        return Resolved(None, "stop", f"BASE-STOP git-error: {type(e).__name__}: {e}; {_FIX}")
    if rc != 0 or not out:
        return Resolved(None, "none", note)
    return Resolved(out, f"legacy:{base_branch}", note)
