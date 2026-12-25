# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for scope_change.py (laiath.scope-changes/v1 ledger CLI)."""
from __future__ import annotations

import io
import json
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import scope_change  # noqa: E402


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = scope_change.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue().strip(), err.getvalue().strip()


def add_args(task, **over):
    kw = dict(agent="check", phase="FIX1", before="before", after="after", reason="r",
              scope_missed="m", evidence="a.py:1")
    kw.update(over)
    argv = ["add", "--task", str(task)]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), v]
    return argv


def read(task):
    return json.loads((Path(task) / "scope-changes.json").read_text(encoding="utf-8"))


def test_add_review_roundtrip(tmp_path):
    rc, out, _ = run_cli(add_args(tmp_path))
    assert rc == 0 and out == "SC1"
    rc, out, _ = run_cli(add_args(tmp_path, agent="debug"))
    assert out == "SC2"
    rc, _, _ = run_cli(["review", "SC1", "--status", "confirmed", "--by", "plan",
                        "--note", "ok", "--task", str(tmp_path)])
    assert rc == 0
    data = read(tmp_path)
    assert data["schema"] == "laiath.scope-changes/v1"
    assert data["task"] == tmp_path.name and "updated_at" in data
    first, second = data["items"]
    assert first["review"] == "confirmed" and first["review_by"] == "plan" and first["review_note"] == "ok"
    assert second["review"] == "pending" and second["agent"] == "debug"
    assert first["evidence"] == ["a.py:1"] and first["task"] == tmp_path.name
    rc, out, _ = run_cli(["list", "--task", str(tmp_path)])
    assert rc == 0 and "SC1\tconfirmed" in out and "SC2\tpending" in out
    rc, _, err = run_cli(["review", "SC9", "--status", "pending", "--by", "x", "--task", str(tmp_path)])
    assert rc == 1 and "SC9" in err


def test_review_rejects_bad_status(tmp_path):
    run_cli(add_args(tmp_path))
    rc, _, err = run_cli(["review", "SC1", "--status", "approved", "--by", "x", "--task", str(tmp_path)])
    assert rc != 0 and "invalid choice" in err
    assert read(tmp_path)["items"][0]["review"] == "pending"


def test_add_atomic_replace(tmp_path, monkeypatch):
    run_cli(add_args(tmp_path))
    calls = []
    real = os.replace

    def spy(s, d):
        calls.append((Path(s).name, Path(d).name))
        real(s, d)

    monkeypatch.setattr(os, "replace", spy)
    run_cli(add_args(tmp_path))
    assert calls == [("scope-changes.json.tmp", "scope-changes.json")]
    assert not (tmp_path / "scope-changes.json.tmp").exists()
    assert not (tmp_path / "scope-changes.json.lock").exists()
    assert len(read(tmp_path)["items"]) == 2


def test_nemotron_example_fits(tmp_path):
    rc, _, _ = run_cli(add_args(
        tmp_path, agent="check", phase="FIX1",
        before="NemotronH rows batched decode", after="single-path decode",
        reason="batched decode path not supported for NemotronH rows",
        scope_missed="scope did not enumerate decode paths per row",
        evidence="laiath/crates/laiath-engine/src/lib.rs:1"))
    assert rc == 0
    item = read(tmp_path)["items"][0]
    assert item["agent"] == "check" and item["phase"] == "FIX1"
    assert item["before"].startswith("NemotronH") and item["after"] == "single-path decode"
    assert item["review"] == "pending" and item["evidence"][0].count(":") == 1


def test_agent_rules_name_scope_change():
    for name in ("check", "debug", "implement"):
        text = (REPO_ROOT / ".claude" / "agents" / f"{name}.md").read_text(encoding="utf-8")
        assert "scope_change.py add" in text and "DEFERRED" in text, name


BASE_SUBTASK_LINE = (
    "In headless runs every other subagent dispatch carries one `SUBTASK: t<N>` line for an item "
    "registered with `subtasks.py add --owner <agent> [--kind ...]` (`implement-dispatch-gate.py`);")


def subtask_rule_ok(text):
    bullets, cur = [], []
    for line in text.splitlines():
        if line.startswith("- "):
            bullets.append("\n".join(cur))
            cur = []
        cur.append(line)
    bullets.append("\n".join(cur))
    for b in bullets:
        if "`SUBTASK: t<N>`" not in b:
            continue
        flat = " ".join(b.split())
        i = flat.index("`SUBTASK: t<N>`")
        start = max(flat.rfind(". ", 0, i), flat.rfind("; ", 0, i)) + 1
        sentence = flat[start:i + 400]
        if "In headless runs" in flat[start:i]:
            return False
        if not all(a in flat for a in ("scope", "plan", "red-team", "research", "runner")):
            return False
        if "subtasks.py add --owner <agent>" not in flat:
            return False
        if "rule only" not in flat and "no hook" not in flat:
            return False
        # RT-31: no owner enforcement claim outside headless, judged on the SUBTASK rule text only
        rule = flat[start:i + 700]
        for gate in ("implement-dispatch-gate.py", "subtask-autoclose.py"):
            for m in re.finditer(re.escape(gate), rule):
                before = rule[max(0, m.start() - 80):m.start()]
                if ("enforced by" in before or "checks" in before) and "headless" not in before.lower():
                    return False
        return True
    return False


def test_claude_md_subtask_owner_rule():
    head = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert subtask_rule_ok(head) is True
    assert subtask_rule_ok(head.replace(
        head[head.index("Every other subagent dispatch"):head.index("`subtask-autoclose.py` completes")],
        BASE_SUBTASK_LINE + "\n  ")) is False
    base = "- x\n  Each\n  " + BASE_SUBTASK_LINE + "\n  `subtask-autoclose.py` completes it.\n- y\n"
    assert subtask_rule_ok(base) is False


def test_flow_hashes_current():
    fv = REPO_ROOT / "skills" / "governance" / "harness-monitor" / "scripts"
    sys.path.insert(0, str(fv))
    import flow_verify
    assert flow_verify.main(["--laiath", str(REPO_ROOT)]) == 0


def _rev(tmp_path, sid, status):
    return run_cli(["review", sid, "--status", status, "--by", "plan", "--task", str(tmp_path)])


def test_review_transitions(tmp_path):
    run_cli(add_args(tmp_path))
    for st in ("confirmed", "overturned", "pending"):
        rc, _, _ = _rev(tmp_path, "SC1", st)
        assert rc == 0 and read(tmp_path)["items"][0]["review"] == st


def test_review_unknown_id(tmp_path):
    run_cli(add_args(tmp_path))
    f = tmp_path / "scope-changes.json"
    before = f.read_bytes()
    rc, _, _ = _rev(tmp_path, "SC7", "confirmed")
    assert rc != 0 and f.read_bytes() == before
