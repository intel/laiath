# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task directory lookup and archiving helpers."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

from .paths import DIR_ARCHIVE, get_tasks_dir


def find_task_by_name(name: str, tasks_dir: Path) -> Path | None:
    """Return the task directory called `name`, or the first ending in `-<name>`."""
    tasks_dir = Path(tasks_dir)
    if not tasks_dir.is_dir():
        return None
    exact = tasks_dir / name
    if exact.is_dir():
        return exact
    suffix = f"-{name}"
    for child in sorted(tasks_dir.iterdir()):
        if child.is_dir() and child.name.endswith(suffix):
            return child
    return None


def archive_task_complete(task_dir: Path, root: Path | None = None) -> dict:
    """Move `task_dir` under `<tasks>/archive/<YYYY-MM>/`; return the new location."""
    task_dir = Path(task_dir)
    try:
        month = datetime.now().strftime("%Y-%m")
        dest_parent = get_tasks_dir(root) / DIR_ARCHIVE / month
        dest_parent.mkdir(parents=True, exist_ok=True)
        dest = dest_parent / task_dir.name
        shutil.move(str(task_dir), str(dest))
        return {"archived_to": str(dest)}
    except (OSError, shutil.Error) as exc:
        print(f"Error: cannot archive {task_dir}: {exc}", file=sys.stderr)
        return {}
