# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_lint: a `general` task may carry a lite token; path checks resolve under the task's own worktree."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import validation_lint as vl  # noqa: E402


def _case(cid="V1", cmd="echo ok", **kw):
    case = {"id": cid, "title": "t", "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
            "new": True, "prompt_source": "n/a", "tier": "tier0", "est_min": 1,
            "run": {"cmd": cmd}, "pass": "exit 0"}
    case.update(kw)
    return case


def _task(tmp_path, meta):
    td = tmp_path / "task"
    td.mkdir()
    (td / "task.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
    return td


def _rules(res, rule):
    return [m for r, _c, m in (res[0] + res[1]) if r == rule]


def _lite(task_type, tmp_path):
    td = _task(tmp_path, {"task_type": task_type})
    ts = {"task_type": ["FL"], "time_cap": {"case_min": 5, "total_min": 10}, "cases": [_case()]}
    return _rules(vl.lint_testset(ts, task_dir=td), "lite-type-mismatch")


def test_lite_token_on_general_task_is_accepted(tmp_path):
    assert _lite("general", tmp_path) == []


def test_lite_token_on_doc_task_is_still_reported(tmp_path):
    assert _lite("doc", tmp_path)


def test_cmd_path_under_task_worktree_is_not_missing(tmp_path):
    wt = tmp_path / "wt"
    (wt / "tools").mkdir(parents=True)
    (wt / "tools" / "only_in_worktree.py").write_text("", encoding="utf-8")
    td = _task(tmp_path, {"worktree": {"path": str(wt)}})
    res = vl.lint_testset({"cases": [_case(cmd="python3 tools/only_in_worktree.py")]}, task_dir=td)
    assert not [m for m in _rules(res, "drivers-missing-file") if "only_in_worktree.py" in m], res


def test_cmd_path_is_missing_without_worktree_meta(tmp_path):
    td = _task(tmp_path, {})
    res = vl.lint_testset({"cases": [_case(cmd="python3 tools/only_in_worktree.py")]}, task_dir=td)
    assert [m for m in _rules(res, "drivers-missing-file") if "only_in_worktree.py" in m], res
