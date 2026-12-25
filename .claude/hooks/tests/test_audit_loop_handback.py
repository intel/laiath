# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""audit-loop-enforcer reads the SubagentHandback (C3); pytest, current payload shape."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HOOK = Path(__file__).resolve().parent.parent / "audit-loop-enforcer.py"


def _run(tmp, last_msg, handback=None):
    root = Path(tmp)
    (root / ".git").mkdir()
    (root / ".laiath").mkdir()
    (root / ".laiath" / ".current-task").write_text(".laiath/tasks/dummy", encoding="utf-8")
    payload = {"hook_event_name": "SubagentStop", "agent_type": "task-done-audit",
               "last_assistant_message": last_msg, "cwd": str(root)}
    if handback is not None:
        tp = root / "tr.jsonl"
        rec = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "SubagentHandback", "input": {"message": handback}}]}}
        tp.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        payload["agent_transcript_path"] = str(tp)
    env = {k: v for k, v in os.environ.items() if k != "SKIP_AUDIT_LOOP"}
    r = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload),
                       capture_output=True, text=True, encoding="utf-8", env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_handback_source_fail_loops():
    with tempfile.TemporaryDirectory() as t:
        out = _run(t, "", handback="# Report\n\n**Verdict:** FAIL\n")
    assert "ITERATE" in out and "FAIL" in out


def test_handback_source_pass_no_loop():
    with tempfile.TemporaryDirectory() as t:
        out = _run(t, "", handback="# Report\n\n**Verdict:** PASS\n")
    assert "ITERATE" not in out and "PASS" in out


def test_no_transcript_uses_last_message():
    with tempfile.TemporaryDirectory() as t:
        out = _run(t, "# Report\n\n**Verdict:** FAIL\n")
    assert "ITERATE" in out
