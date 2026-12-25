# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Session context: developer, git state, current task and active tasks."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .paths import (
    get_current_task,
    get_developer,
    get_developer_or_default,
    get_repo_root,
    get_tasks_dir,
)

_BANNER = "=" * 40


def _run_git_command(args, cwd=None):
    """Run git; return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            ["git", "-c", "i18n.logOutputEncoding=UTF-8", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return proc.returncode, proc.stdout, proc.stderr
    except Exception as exc:  # noqa: BLE001
        return 1, "", str(exc)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _git_state(root: Path) -> dict:
    _, branch, _ = _run_git_command(["branch", "--show-current"], root)
    _, status, _ = _run_git_command(["status", "--short"], root)
    _, log, _ = _run_git_command(["log", "--oneline", "-5"], root)
    changes = [ln for ln in status.splitlines() if ln.strip()]
    commits = []
    for ln in log.splitlines():
        if not ln.strip():
            continue
        h, _, msg = ln.partition(" ")
        commits.append({"hash": h, "message": msg})
    return {
        "branch": branch.strip() or "unknown",
        "changes": changes,
        "commits": commits,
    }


def _load_active_tasks(root: Path) -> list[dict]:
    tasks_dir = get_tasks_dir(root)
    found = []
    if not tasks_dir.is_dir():
        return found
    for d in sorted(tasks_dir.iterdir()):
        if not d.is_dir() or d.name == "archive":
            continue
        tj = _read_json(d / "task.json")
        if not tj:
            continue
        found.append({
            "dir": d.name,
            "name": tj.get("name") or tj.get("id") or d.name,
            "status": tj.get("status", "unknown"),
            "children": list(tj.get("children") or []),
            "parent": tj.get("parent"),
            "assignee": tj.get("assignee"),
            "priority": tj.get("priority", "P2"),
            "title": tj.get("title") or tj.get("name") or d.name,
            "updated": str(tj.get("updated_at") or tj.get("createdAt") or ""),
        })
    return found


def _tree(tasks: list[dict]):
    """Yield (depth, task) with children under parents."""
    by_dir = {t["dir"]: t for t in tasks}
    seen = set()

    def walk(t, depth):
        if t["dir"] in seen:
            return
        seen.add(t["dir"])
        yield depth, t
        for c in t["children"]:
            if c in by_dir:
                yield from walk(by_dir[c], depth + 1)

    for t in tasks:
        if not t["parent"] or t["parent"] not in by_dir:
            yield from walk(t, 0)
    for t in tasks:  # cycles / leftovers
        yield from walk(t, 0)


def get_context_json(root: Path | None = None) -> dict:
    root = root or get_repo_root()
    git = _git_state(root)
    tasks = _load_active_tasks(root)
    return {
        "developer": get_developer_or_default(root),
        "git": {
            "branch": git["branch"],
            "isClean": not git["changes"],
            "uncommittedChanges": len(git["changes"]),
            "recentCommits": git["commits"],
        },
        "tasks": {
            "active": [
                {k: t[k] for k in ("dir", "name", "status", "children", "parent")}
                for t in tasks
            ],
            "directory": ".laiath/tasks",
        },
    }


def _current_task_lines(root: Path) -> list[str]:
    cur = get_current_task(root)
    if not cur:
        return ["(none)"]
    lines = [f"Path: {cur}"]
    tdir = root / cur
    if not tdir.is_dir():
        lines.append(
            "WARNING: stale pointer, the task directory is missing. "
            "Fix: python .laiath/scripts/task.py finish"
        )
        return lines
    tj = _read_json(tdir / "task.json")
    lines.append(f"Name: {tj.get('name', tdir.name)}")
    lines.append(f"Status: {tj.get('status', 'unknown')}")
    lines.append(f"Created: {tj.get('createdAt', 'unknown')}")
    lines.append(f"Description: {tj.get('description', '')}")
    if (tdir / "prd.md").is_file():
        lines.append("[!] This task has prd.md - read it for task details")
    return lines


_TASK_LIST_CAP = 5


def _capped(tasks: list[dict], bound: str) -> list[dict]:
    """The bound task first, then the most recently updated ones, capped."""
    first = [t for t in tasks if t["dir"] == bound]
    rest = sorted(
        (t for t in tasks if t["dir"] != bound),
        key=lambda t: t["updated"],
        reverse=True,
    )
    return first + rest[:_TASK_LIST_CAP]


def _more_line(n: int, tasks: int | None = None) -> str:
    head = f"Total: {tasks} active task(s). " if tasks is not None else ""
    if n <= 0:
        return head.strip() or ""
    return f"{head}{n} more: python3 .laiath/scripts/task.py list"


def get_context_text(root: Path | None = None) -> str:
    root = root or get_repo_root()
    out = [_BANNER, "SESSION CONTEXT", _BANNER, "", "## DEVELOPER"]
    saved = get_developer(root)
    dev = saved or get_developer_or_default(root)
    if not dev:
        out.append(
            "ERROR: Not initialized. Run: python3 ./.laiath/scripts/init_developer.py <name>"
        )
        return "\n".join(out)
    if saved:
        out.append(f"Name: {dev}")
    else:
        out.append(
            f"Name: {dev} (default from git config; save it with: "
            "python3 ./.laiath/scripts/init_developer.py <name>)"
        )

    git = _git_state(root)
    out += ["", "## GIT STATUS", f"Branch: {git['branch']}"]
    n = len(git["changes"])
    if n == 0:
        out.append("Working directory: Clean")
    else:
        out.append(f"Working directory: {n} uncommitted change(s)")
        out.append("Changes:")
        out += [f"  {ln}" for ln in git["changes"][:10]]

    out += ["", "## RECENT COMMITS"]
    if git["commits"]:
        out += [f"{c['hash']} {c['message']}" for c in git["commits"]]
    else:
        out.append("(no commits)")

    out += ["", "## CURRENT TASK"] + _current_task_lines(root)

    tasks = _load_active_tasks(root)
    by_dir = {t["dir"]: t for t in tasks}
    cur = get_current_task(root)
    bound = Path(cur).name if cur else ""
    shown = _capped(tasks, bound)
    out += ["", f"## ACTIVE TASKS (bound task + {_TASK_LIST_CAP} most recently updated)"]
    for t in shown:
        line = f"- {t['dir']}/ ({t['status']})"
        kids = [c for c in t["children"] if c in by_dir]
        if t["children"]:
            done = sum(1 for c in kids if by_dir[c]["status"] == "completed")
            line += f" [{done}/{len(t['children'])} done]"
        if t["assignee"]:
            line += f" @{t['assignee']}"
        out.append(line)
    out.append(_more_line(len(tasks) - len(shown), tasks=len(tasks)))

    out += ["", "## MY TASKS (Assigned to me)"]
    mine = [t for t in tasks if t["assignee"] == dev]
    if mine:
        mshown = _capped(mine, bound)
        out += [f"- [{t['priority']}] {t['title']} ({t['status']})" for t in mshown]
        if len(mine) > len(mshown):
            out.append(_more_line(len(mine) - len(mshown)))
    else:
        out.append("(none)")

    out += ["", "## PATHS", "Tasks: .laiath/tasks/", "Spec: .laiath/spec/", "", _BANNER]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Show session context")
    ap.add_argument("--json", "-j", action="store_true", help="output JSON")
    args = ap.parse_args()
    if args.json:
        print(json.dumps(get_context_json(), indent=2, ensure_ascii=False))
    else:
        print(get_context_text())


if __name__ == "__main__":
    main()
