#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the task.py command family: task.json I/O, task-directory
resolution, slug building, tasks-dir setup and console colours."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from common.paths import DIR_ARCHIVE, FILE_TASK_JSON, get_tasks_dir
from common.task_utils import find_task_by_name


def _colour(code: str) -> str:
    return code if sys.stderr.isatty() else ""


RED = _colour("\033[0;31m")
GREEN = _colour("\033[0;32m")
YELLOW = _colour("\033[1;33m")
BLUE = _colour("\033[0;34m")
NC = _colour("\033[0m")


def log_error(msg: str) -> None:
    print(f"{RED}{msg}{NC}", file=sys.stderr)


def log_warn(msg: str) -> None:
    print(f"{YELLOW}{msg}{NC}", file=sys.stderr)


def log_ok(msg: str) -> None:
    print(f"{GREEN}{msg}{NC}", file=sys.stderr)


def log_info(msg: str) -> None:
    print(f"{BLUE}{msg}{NC}", file=sys.stderr)


def load_task(task_dir: Path) -> dict | None:
    """Return the parsed task.json of `task_dir`, or None when missing/unreadable."""
    path = Path(task_dir) / FILE_TASK_JSON
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def save_task(task_dir: Path, data: dict) -> bool:
    """Write task.json (indent 2, non-ASCII kept). False on an OS error."""
    path = Path(task_dir) / FILE_TASK_JSON
    try:
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except OSError:
        return False
    return True


def resolve_task_dir(arg: str, root: Path) -> Path:
    """Map a user-supplied task argument to a directory path (existence not checked)."""
    p = Path(arg)
    if p.is_absolute():
        return p
    norm = arg.replace("\\", "/")
    if "/" in norm or norm.startswith(".laiath"):
        return root / arg
    found = find_task_by_name(arg, get_tasks_dir(root))
    if found is not None:
        return found
    return root / arg


def slugify(title: str) -> str:
    """Lowercase, collapse each run of non-alphanumerics into one '-', strip the ends."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def ensure_tasks_dir(root: Path) -> Path:
    """Create `.laiath/tasks/` and its `archive/` subdirectory; return the tasks dir."""
    tasks = get_tasks_dir(root)
    (tasks / DIR_ARCHIVE).mkdir(parents=True, exist_ok=True)
    return tasks
