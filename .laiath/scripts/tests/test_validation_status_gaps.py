# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for four validation_status.py fixes: bulleted red-team clear lines, several disposition
headings, the lite-plan fallback of the runtime-assumption reader, and the probe key taken after lib resolution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import validation_status as vs  # noqa: E402


def test_list_marker_stripped_before_rt_cleared_match():
    for line in ("RT-CLEARED RT-1", "  RT-CLEARED RT-1", "- RT-CLEARED RT-1", "  * RT-CLEARED RT-1", "1. RT-CLEARED RT-1"):
        assert vs._strip_list_marker(line).startswith("RT-CLEARED "), line
    # positive control: a line that is not a finding or clear line stays unmatched
    assert not vs._strip_list_marker("- note RT-CLEARED RT-1").startswith(("FINDING ", "RT-CLEARED "))
    assert vs._rt_has("\n".join(vs._strip_list_marker(x) for x in ["  - RT-CLEARED RT-1"]), "RT-1")


def test_all_disposition_sections_collected(tmp_path):
    plan = tmp_path / "plan.md"
    plan.write_text(
        "# Plan\n\n## Red-team disposition A\nRT-1 accepted\n\n## Other\ntext\n\n"
        "## Red-team disposition B\nRT-2 accepted\n",
        encoding="utf-8",
    )
    first = vs._extract_plan_section(plan, vs._REDTEAM_DISP_HEADING_RE)
    both = vs._extract_plan_section(plan, vs._REDTEAM_DISP_HEADING_RE, all_sections=True)
    assert any("RT-1" in ln for ln in first) and not any("RT-2" in ln for ln in first)
    assert any("RT-1" in ln for ln in both) and any("RT-2" in ln for ln in both)
    assert not any("text" in ln for ln in both)


def test_ra_load_falls_back_to_plan_lite(tmp_path):
    assert vs._ra_load(tmp_path) == ([], [])  # neither file
    (tmp_path / "plan-lite.md").write_text("# Lite plan\n\nno runtime block here\n", encoding="utf-8")
    assert vs._ra_load(tmp_path) == ([], [])  # lite plan only: no error


def test_probe_key_recorded_after_lib_resolution(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "laiath").mkdir(parents=True)
    lock = repo / "laiath" / "Cargo.lock"
    lock.write_text("before\n", encoding="utf-8")
    task = repo / "task"
    task.mkdir()
    (task / vs.TESTSET_FILE).write_text("cases: []\n", encoding="utf-8")

    def fake_libs(testset, root, tree_fail, task_dir=None):
        lock.write_text("after\n", encoding="utf-8")  # the dependency tree resolution rewrites the lock
        return {}

    monkeypatch.setattr(vs, "get_repo_root", lambda: repo)
    monkeypatch.setattr(vs, "_resolve_task_dir", lambda arg, root: task)
    monkeypatch.setattr(vs, "_pr_enter", lambda td, rr, confirm: (rr, None))
    monkeypatch.setattr(vs, "_probe_libs", fake_libs)
    monkeypatch.delenv("LAIATH_GPU_EXEC", raising=False)
    vs.cmd_probe(argparse.Namespace(task_dir=str(task)))
    rec = json.loads((task / vs.PROBE_FILE).read_text(encoding="utf-8"))
    assert rec["key"] == vs._probe_key(task, repo)
