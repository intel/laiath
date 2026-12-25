# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`task.py finish` hold message form: verdict, facts, then ONE `NEXT:` action as the last sentence."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".laiath" / "scripts"
TASK = ".laiath/tasks/t1"


@pytest.fixture
def project(tmp_path):
    """Throwaway project: a copy of the scripts, a current task and a register with one open P1 entry."""
    shutil.copytree(SCRIPTS, tmp_path / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    task = tmp_path / TASK
    task.mkdir(parents=True)
    (tmp_path / ".laiath" / ".current-task").write_text(TASK, encoding="utf-8")
    row = {"v": 1, "op": "add", "ts": 1.0, "id": "I1", "text": "open work", "prio": "P1", "group": "",
           "depends_on": [], "ref": "",
           "origin": {"kind": "user", "pid": "", "excerpt": "", "intent": "direct", "arrival": "initial"}}
    (task / "entries.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return tmp_path


def _finish(project):
    env = {k: v for k, v in __import__("os").environ.items() if k != "LAIATH_HEADLESS_GOAL"}
    return subprocess.run([sys.executable, str(project / ".laiath/scripts/task.py"), "finish"],
                          cwd=project, capture_output=True, text=True, env=env, timeout=60)


def test_hold_message_form(project):
    r = _finish(project)
    assert r.returncode == 1, r.stdout + r.stderr
    out = r.stdout.rstrip("\n")
    assert out.startswith("task.py finish: held (RC22)"), out
    assert "I1 P1" in out, out
    assert "running finish again with the register unchanged proceeds." in out, out
    lines = out.split("\n")
    nexts = [i for i, ln in enumerate(lines) if "NEXT:" in ln]
    assert len(nexts) == 1, out
    assert out.count("NEXT:") == 1, out
    # the NEXT line is the last line and its sentence is the last sentence
    assert nexts[0] == len(lines) - 1, out
    assert lines[-1].startswith("NEXT: start the highest-priority open entry"), out
    assert lines[-1].endswith("--evidence <pointer>."), out
    # the "proceeds" clause precedes NEXT
    assert out.index("proceeds.") < out.index("NEXT:"), out


def test_second_finish_proceeds(project):
    """Positive control for the held path: the register unchanged, finish again clears the current task."""
    assert _finish(project).returncode == 1
    r = _finish(project)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Cleared current task" in r.stdout


def _entries_set(project, reason):
    env = {k: v for k, v in os.environ.items() if k != "LAIATH_HEADLESS_GOAL"}
    return subprocess.run([sys.executable, str(project / ".laiath/scripts/entries.py"), "set", "I1", "blocked",
                           "--reason", reason, "--evidence", TASK],
                          cwd=project, capture_output=True, text=True, env=env, timeout=60)


def test_hint_example_accepted_by_entries_set(project):
    """The hint names the class list of entries.BLOCKER_CLASSES and its example is accepted by `entries.py set`."""
    spec = importlib.util.spec_from_file_location("_entries_hint", SCRIPTS / "entries.py")
    entries = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entries)
    r = _finish(project)
    assert r.returncode == 1, r.stdout + r.stderr
    last = r.stdout.rstrip("\n").split("\n")[-1]
    m = re.search(r"class one of ([^)]*)\)", last)
    assert m, last
    classes = m.group(1).split(", ")
    assert classes == list(entries.BLOCKER_CLASSES), last
    ex = re.search(r'entries\.py set (\S+) blocked --reason "([^"]+)" --evidence (\S+?)\.$', last)
    assert ex, last
    assert ex.group(1) == "<id>" and ex.group(2) == "<class>: <why>", last
    for cls in (classes[0], classes[-1]):
        reason = ex.group(2).replace("<class>", cls).replace("<why>", "stuck")
        ok = _entries_set(project, reason)
        assert ok.returncode == 0, ok.stdout + ok.stderr
    # negative control: a reason without a class is refused and the refusal names the class list
    bad = _entries_set(project, "stuck")
    assert bad.returncode != 0
    assert "class one of" in bad.stdout + bad.stderr


def test_finish_prints_next_when_no_active_task_remains(project):
    """After finish clears the pointer the output ends with one NEXT line naming how to start a task."""
    assert _finish(project).returncode == 1
    r = _finish(project)
    assert r.returncode == 0, r.stdout + r.stderr
    last = r.stdout.rstrip("\n").split("\n")[-1]
    assert last.startswith("NEXT: no active task") and "task.py start" in last, last
