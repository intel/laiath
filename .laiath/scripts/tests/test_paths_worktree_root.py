# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""repo_relative / normalize_brief accept a brief under a symlinked .laiath/tasks (worktree layout)."""
import shutil
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from common.paths import repo_relative  # noqa: E402
import subtasks  # noqa: E402


@pytest.fixture
def layout():
    import laiath_tmp
    tmp_path = Path(laiath_tmp.mkdtemp("wtroot-"))
    yield from _layout(tmp_path)
    shutil.rmtree(tmp_path, ignore_errors=True)


def _layout(tmp_path):
    primary = tmp_path / "primary"
    wt = tmp_path / "wt"
    brief = primary / ".laiath" / "tasks" / "t1" / "wp" / "WP1.md"
    brief.parent.mkdir(parents=True)
    brief.write_text("x", encoding="utf-8")
    (wt / ".laiath").mkdir(parents=True)
    (wt / ".laiath" / "tasks").symlink_to(primary / ".laiath" / "tasks", target_is_directory=True)
    (wt / "code.py").write_text("x", encoding="utf-8")
    (tmp_path / "outside.md").write_text("x", encoding="utf-8")
    yield primary, wt


def test_brief_under_symlinked_tasks_passes(layout):
    _, wt = layout
    rel = ".laiath/tasks/t1/wp/WP1.md"
    assert repo_relative(wt / rel, wt) == rel
    assert subtasks.normalize_brief(rel, wt) == rel
    assert subtasks.normalize_brief(str(wt / rel), wt) == rel


def test_code_file_in_worktree_relative_to_worktree(layout):
    _, wt = layout
    assert repo_relative(wt / "code.py", wt) == "code.py"


def test_outside_path_rejected(layout):
    _, wt = layout
    assert repo_relative(wt.parent / "outside.md", wt) is None
    with pytest.raises(subtasks.SubtasksError, match="outside repo"):
        subtasks.normalize_brief(str(wt.parent / "outside.md"), wt)


def test_primary_checkout_unchanged(layout):
    primary, _ = layout
    rel = ".laiath/tasks/t1/wp/WP1.md"
    assert repo_relative(primary / rel, primary) == rel
