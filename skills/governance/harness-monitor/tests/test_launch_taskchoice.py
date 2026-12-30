# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""launch.py without --task: one task or one epic family binds, unrelated tasks exit 5 with TASK-CHOICE."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("launch_tc", HERE.parent / "launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


class _Bound(Exception):
    pass


def _task(repo, name, status="in_progress", parent=None):
    d = repo / ".laiath" / "tasks" / name
    d.mkdir(parents=True)
    (d / "task.json").write_text(json.dumps({"status": status, "parent": parent, "children": []}), encoding="utf-8")


def _run(monkeypatch, repo, extra=()):
    monkeypatch.delenv("LAIATH_MONITOR_TASK_BIND", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    monkeypatch.delenv("CLAUDE_SESSION_ID", raising=False)
    monkeypatch.delenv("LAIATH_SESSION_ID", raising=False)
    seen = {}

    def fake_spawn(mon, ns, *a, **k):
        seen["task"] = ns.task
        raise _Bound

    monkeypatch.setattr(launch, "spawn_monitor", fake_spawn)
    monkeypatch.setattr(launch, "find_monitor", lambda: Path("x"))
    try:
        rc = launch.main(["--repo", str(repo), "--keep-old", "--state-dir", str(repo / "st"), *extra])
    except _Bound:
        rc = "bound"
    return rc, seen.get("task")


def test_two_standalone_tasks_exit_5(tmp_path, monkeypatch, capsys):
    _task(tmp_path, "a-one")
    _task(tmp_path, "b-two")
    rc, task = _run(monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert rc == 5 and task is None
    assert "TASK-CHOICE" in out and "1. .laiath/tasks/a-one" in out and "2. .laiath/tasks/b-two" in out


def test_epic_parent_and_child_bind_parent(tmp_path, monkeypatch):
    _task(tmp_path, "epic-p")
    _task(tmp_path, "epic-c", parent="epic-p")
    assert _run(monkeypatch, tmp_path) == ("bound", ".laiath/tasks/epic-p")


def test_single_task_binds_and_done_ignored(tmp_path, monkeypatch):
    _task(tmp_path, "only")
    _task(tmp_path, "old", status="completed")
    assert _run(monkeypatch, tmp_path) == ("bound", ".laiath/tasks/only")


def test_explicit_task_honored(tmp_path, monkeypatch):
    _task(tmp_path, "a-one")
    _task(tmp_path, "b-two")
    assert _run(monkeypatch, tmp_path, ["--task", ".laiath/tasks/b-two"]) == ("bound", ".laiath/tasks/b-two")
