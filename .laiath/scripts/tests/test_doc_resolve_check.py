# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for `doc_resolve.py check` and the context-plan staleness note."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import doc_resolve  # noqa: E402

TASK = ".laiath/tasks/t1"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _repo(tmp_path: Path, plan_edit=None) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    _write(root, "docs/a.md", "a\n")
    _write(root, f"{TASK}/task.json", json.dumps({"meta": {}}))
    _write(root, f"{TASK}/scope/scope.json", "{}")
    _write(root, f"{TASK}/plan.md", "plan")
    _write(root, f"{TASK}/wp/wp-a.md", "brief")
    plan = {
        "schema": "laiath.context-plan/v1",
        "inputs": {"scope_sha": _sha("{}"), "plan_sha": _sha("plan"), "wp_sha": {"wp-a": _sha("brief")}},
        "stages": {"implement": {"wp-a": {"pins": [{"path": "docs/a.md", "why": "edits it"}]}}},
    }
    if plan_edit:
        plan_edit(plan)
    _write(root, f"{TASK}/context-plan.yaml", yaml.safe_dump(plan))
    return root, root / TASK


def test_valid_file_passes(tmp_path):
    root, task = _repo(tmp_path)
    assert doc_resolve.check_plan(task, root) == []


def test_missing_pin_path(tmp_path):
    root, task = _repo(tmp_path, lambda p: p["stages"]["implement"]["wp-a"]["pins"].append(
        {"path": "docs/nope.md", "why": "x"}))
    assert any("pin path missing docs/nope.md" in p for p in doc_resolve.check_plan(task, root))


def test_empty_why(tmp_path):
    root, task = _repo(tmp_path, lambda p: p["stages"]["implement"]["wp-a"]["pins"][0].update(why="  "))
    assert any("empty why" in p for p in doc_resolve.check_plan(task, root))


def test_too_many_pins(tmp_path):
    root, task = _repo(tmp_path, lambda p: p["stages"]["implement"]["wp-a"].update(
        pins=[{"path": "docs/a.md", "why": f"w{i}"} for i in range(6)]))
    assert any("6 pins, max 5" in p for p in doc_resolve.check_plan(task, root))


def test_stale_hash_check_and_resolver_note(tmp_path):
    root, task = _repo(tmp_path)
    (task / "plan.md").write_text("changed", encoding="utf-8")
    assert any("stale input plan.md" in p for p in doc_resolve.check_plan(task, root))
    result = doc_resolve.resolve(task, "implement", wp="wp-a", repo_root=root)
    assert any(n.startswith("CONTEXT-PLAN-STALE plan.md") for n in result["notes"])
    assert any(r["path"] == "docs/a.md" for r in result["rows"])


def test_bad_schema_and_missing_file(tmp_path):
    root, task = _repo(tmp_path, lambda p: p.update(schema="nope"))
    assert any("schema must be" in p for p in doc_resolve.check_plan(task, root))
    (task / "context-plan.yaml").unlink()
    assert any("missing" in p for p in doc_resolve.check_plan(task, root))


def test_lite_plan_without_inputs_passes_and_plan_lite_staleness(tmp_path):
    root, task = _repo(tmp_path, lambda p: p.pop("inputs"))
    assert doc_resolve.check_plan(task, root) == []
    _write(root, f"{TASK}/plan-lite.md", "lite")
    plan = yaml.safe_load((task / "context-plan.yaml").read_text(encoding="utf-8"))
    plan["inputs"] = {"plan_lite_sha": _sha("lite")}
    assert doc_resolve.stale_inputs(plan, task) == []
    (task / "plan-lite.md").write_text("changed", encoding="utf-8")
    assert doc_resolve.stale_inputs(plan, task) == ["plan-lite.md"]
