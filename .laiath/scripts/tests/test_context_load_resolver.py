# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""context_load.render takes its on-demand doc list from the resolver and falls back to `files:` hints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import context_load  # noqa: E402
import doc_resolve  # noqa: E402

WORKFLOW = "## Quick Start\nqs body\n"


@pytest.fixture
def state(tmp_path):
    st = tmp_path / ".laiath"
    st.mkdir()
    (st / "workflow.md").write_text(WORKFLOW, encoding="utf-8")
    (st / "context-types.json").write_text(json.dumps({
        "schema": "laiath.context-types/v1",
        "types": {"debug": {"headings": ["## Quick Start"], "files": ["hint-a.md", "hint-b.md"]}},
    }), encoding="utf-8")
    task = st / "tasks" / "demo"
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps({"meta": {"type": "debug"}}), encoding="utf-8")
    return st, task


def _fake(monkeypatch, result=None, exc=None):
    def fake(task_dir, agent, stage=None, wp=None, repo_root=None):
        assert agent == "main"
        if exc:
            raise exc
        return result
    monkeypatch.setattr(doc_resolve, "resolve", fake)


def test_resolver_list_replaces_hints(state, monkeypatch):
    st, task = state
    _fake(monkeypatch, {"rows": [{"path": "docs/a.md"}, {"path": "docs/b.md"}], "missing": [], "notes": []})
    out = context_load.render("debug", st, str(st / "context-types.json"), task_dir=str(task))
    assert "- docs/a.md" in out and "- docs/b.md" in out
    assert "hint-a.md" not in out and "LOAD-FALLBACK" not in out


@pytest.mark.parametrize("result,reason", [
    ({"rows": [], "missing": [], "notes": []}, "empty"),
    ({"rows": [], "missing": [], "notes": ["LOAD-FALLBACK index-missing docs/_doc-index.yaml"]}, "index-missing"),
])
def test_fallback_to_files_with_marker(state, monkeypatch, result, reason):
    st, task = state
    _fake(monkeypatch, result)
    out = context_load.render("debug", st, str(st / "context-types.json"), task_dir=str(task))
    assert f"LOAD-FALLBACK {reason}" in out
    assert "- hint-a.md" in out and "- hint-b.md" in out


def test_resolver_exception_falls_back(state, monkeypatch):
    st, task = state
    _fake(monkeypatch, exc=RuntimeError("boom"))
    out = context_load.render("debug", st, str(st / "context-types.json"), task_dir=str(task))
    assert "LOAD-FALLBACK resolver-error RuntimeError" in out
    assert "- hint-a.md" in out


def test_no_task_keeps_hints_without_marker(state):
    st, _task = state
    out = context_load.render("debug", st, str(st / "context-types.json"))
    assert "- hint-a.md" in out and "LOAD-FALLBACK" not in out


def test_real_resolver_on_task_without_index_falls_back(state):
    st, task = state
    out = context_load.render("debug", st, str(st / "context-types.json"), task_dir=str(task))
    assert "LOAD-FALLBACK" in out and "- hint-a.md" in out
