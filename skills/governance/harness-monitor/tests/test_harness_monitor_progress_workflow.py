# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Workflow() agents count as progress events (header progress timer)."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect  # noqa: E402

NOW = 1_800_000_000.0


def _ctx(td, sub):
    return SimpleNamespace(task_dir=td, now=NOW, mode="dump", layout={"subagent_dirs": [sub]},
                           run=SimpleNamespace(agents={}), resolve_start=NOW - 2400 - 400)


def _hdr(ctx):
    h = collect.default_header()
    collect._infra_progress(ctx, h)
    return h


def test_workflow_agents_are_progress(tmp_path):
    sub = tmp_path / "subagents"
    sub.mkdir()
    td = tmp_path / "task"
    td.mkdir()
    h = _hdr(_ctx(td, sub))
    assert h["progress_level"] == "stall"  # no workflow dir: 40+ min since start
    wf = sub / "workflows" / "wf_x"
    wf.mkdir(parents=True)
    a = wf / "agent-a1.jsonl"
    a.write_text("{}\n", encoding="utf-8")
    (wf / "agent-a1.meta.json").write_text(json.dumps({"description": "verify_agent"}), encoding="utf-8")
    j = wf / "journal.jsonl"
    j.write_text('{"type":"started","agentId":"a0","label":"design_agent"}\n{"type":"started","agentId":"a1","label":"verify_agent"}\n', encoding="utf-8")
    os.utime(a, (NOW - 60, NOW - 60))
    os.utime(j, (NOW - 120, NOW - 120))
    h = _hdr(_ctx(td, sub))
    assert h["progress_level"] == "ok" and "verify_agent" in h["progress_what"]
    assert h["progress_age_s"] == 60
