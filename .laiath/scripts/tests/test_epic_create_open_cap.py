# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`epic.py create` makes every stage child of a roadmap even past the open-task cap of `task.py create`."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def _five_stages(s):
    s["roadmap"].append({"id": "S4", "title": "Batched 2", "depends_on": ["S3"], "exit_criteria": ["x"],
                         "capabilities": ["batched_decode"]})
    s["roadmap"].append({"id": "S5", "title": "Radix 2", "depends_on": ["S4"], "exit_criteria": ["x"],
                         "capabilities": ["radix_cache"]})


def test_epic_create_makes_ten_children_past_open_cap(tmp_path):
    import _test_epic_stage as t
    env, root, parent, prel = t.new_epic(tmp_path, mutate_scope=_five_stages, perf_skip=False)
    t.commit(root)
    cp = env.epic("create", prel)
    assert cp.returncode == 0, cp.stderr
    h = t.rj(parent / "handoff.json")
    children = [e["task"] for e in h["stages"] if e["task"]]
    assert len(children) == 10
    assert (parent / "session-prompts.md").is_file()
    for c in children:
        td = t.rj(root / ".laiath" / "tasks" / c / "task.json")
        assert td["parent"] == parent.name
