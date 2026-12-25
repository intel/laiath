# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""B5 pins: stage_io waiting text (I-09), S5 hint and consumes (I-16 R1-A-5), `capabilities.py roadmap` (I-18 R1-A-12c)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"


def _stage(name):
    d = json.loads((REPO_ROOT / ".laiath" / "stage-io.json").read_text(encoding="utf-8"))
    rows = d["stages"] if isinstance(d, dict) and "stages" in d else d
    return [r for r in rows if r.get("stage") == name][0]


def test_waiting_text_names_run_in_background_not_a_bare_phrase():
    note = "run it with the Bash tool's run_in_background option, never nohup, setsid or a trailing &"
    assert note in (SCRIPTS / "stage_io.py").read_text(encoding="utf-8")
    assert note in _stage("S1")["hint"]
    assert "run it in the background" not in (SCRIPTS / "stage_io.py").read_text(encoding="utf-8")


def test_s5_hint_names_the_confirm_command_and_s5_consumes_summary_drift():
    s5 = _stage("S5")
    assert "epic.py confirm <parent> --by user" in s5["hint"]
    assert s5["hint"].index("epic.py confirm") < s5["hint"].index("run epic.py create")
    assert "summary-drift" in [c["id"] for c in s5["consumes"]]


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPTS / "capabilities.py"), *args], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)


def test_capabilities_roadmap_prints_stages_for_a_task(tmp_path):
    (tmp_path / "scope").mkdir()
    rows = [{"id": i, "state": "include"} for i in ("ar_decode", "long_context")]
    (tmp_path / "scope" / "scope.json").write_text(json.dumps({"capabilities": rows, "platforms": []}), encoding="utf-8")
    p = _run("roadmap", "--task", str(tmp_path))
    assert p.returncode == 0, p.stderr
    stages = json.loads(p.stdout)
    assert stages and set(stages[0]["capabilities"]) == {"ar_decode", "long_context"}


def test_capabilities_roadmap_usage_and_unreadable_scope(tmp_path):
    assert _run("roadmap").returncode == 2
    p = _run("roadmap", "--task", str(tmp_path))
    assert p.returncode == 1 and "cannot read capability rows" in p.stderr


def test_hooks_readme_inventory_lists_the_gap_file_write_gate():
    t = (REPO_ROOT / ".claude/hooks/README.md").read_text(encoding="utf-8")
    assert "| `gap-file-write-gate.py`" in t
