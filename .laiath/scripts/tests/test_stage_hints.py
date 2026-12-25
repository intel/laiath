# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stage hint texts (HG-001 stage text, extra-2) and the user-confirm step list (HG-013/HG-014, O half).
Text and table reads only; no network."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import stage_io  # noqa: E402

TABLE = json.loads(stage_io.TABLE.read_text(encoding="utf-8"))


def _row(stage):
    return next(r for r in TABLE["stages"] if r["stage"] == stage)


def _missing_profile_reason(tmp_path):
    (tmp_path / ".laiath" / "platforms").mkdir(parents=True)
    task = tmp_path / ".laiath" / "tasks" / "t"
    task.mkdir(parents=True)
    (task / "platforms-input.json").write_text(json.dumps([
        {"id": "ptl", "os": "linux", "exec_target": {"kind": "local", "ref": "local"}, "source": "tool"}]),
        encoding="utf-8")
    ok, why = stage_io._platforms_input_ok(stage_io.Ctx(task), [])
    assert not ok
    return why


def test_stage_hint_measure_command_names_kind(tmp_path):
    assert "--kind" in _missing_profile_reason(tmp_path)


def test_stage_hint_measure_runs_in_the_background_with_the_path_line(tmp_path):
    why = _missing_profile_reason(tmp_path)
    assert "background" in why and "several minutes" in why
    assert "machine_facts.py --path-export" in why


def test_stage_hint_s1_row_says_background_and_path_line():
    hint = _row("S1")["hint"]
    assert "background" in hint and "several minutes" in hint
    assert "machine_facts.py --path-export" in hint
    assert "--kind iGFX|dGFX" in hint


# ---- user-confirm steps ----

def test_stage_user_confirm_steps_lists_platform_and_roadmap():
    steps = stage_io.user_confirm_steps()
    assert [s["id"] for s in steps] == ["platform-confirm", "roadmap-confirm", "pr-run-confirm"]
    assert [s["stage"] for s in steps] == ["S1", "S5", "R4"]
    assert steps[0]["text"] == "confirm the declared platform profile"
    assert steps[2]["text"].startswith("confirm running the PR's code on the target box")
    assert "R0b" in steps[2]["text"] and "R4 asks nothing" in steps[2]["text"]


def test_stage_user_confirm_cli_prints_one_line_per_step_with_the_escalation_form():
    r = subprocess.run([sys.executable, "-I", str(SCRIPTS / "stage_io.py"), "order", "--user-confirm"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert [ln.split()[:2] for ln in lines] == [["USER-CONFIRM", "platform-confirm"], ["USER-CONFIRM", "roadmap-confirm"],
                                                ["USER-CONFIRM", "pr-run-confirm"]]
    for ln in lines:
        assert "reason authorization" in ln and "user-confirm " in ln


def test_stage_user_confirm_hints_name_the_escalation_form():
    for stage, sid in (("S1", "platform-confirm"), ("S5", "roadmap-confirm")):
        hint = _row(stage)["hint"]
        assert "authorization" in hint and f"user-confirm {sid}" in hint, stage


def test_stage_order_without_the_flag_is_unchanged():
    r = subprocess.run([sys.executable, "-I", str(SCRIPTS / "stage_io.py"), "order", "--brief"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and not any(ln.startswith("USER-CONFIRM") for ln in r.stdout.splitlines())
    assert r.stdout.splitlines()[0].startswith("S0 typed entry -> ")
