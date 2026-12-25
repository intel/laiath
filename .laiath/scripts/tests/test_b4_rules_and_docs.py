# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""B4 pins (I-19 .. I-22): scope device text, prd-amendments, deferred placement, bootstrap gh, registry ids, feasibility wording, S1 quote text."""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))


def _txt(rel):
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def test_scope_device_unknown_message_names_the_linux_route():
    import scope_validate as sv
    with tempfile.TemporaryDirectory() as d:
        out = sv._device_findings({"platforms": [{"kind": "iGFX"}]}, d)
    assert out and out[0][0] == "scope-device-unknown" and "sg render -c" in out[0][1]
    assert "sg render -c" in sv.RULES["scope-device-unknown"]
    assert "sg render -c" in _txt(".claude/agents/scope.md")


def test_scope_agent_documents_prd_amendments_and_deferred_placement():
    s = _txt(".claude/agents/scope.md")
    assert "scope/prd-amendments.md" in s and "You never edit prd.md" in s
    assert "**Deferred placement (one rule).**" in s
    assert "its component stays\n  `include`" in s
    assert "Deferred placement: a later-stage item is a capability row `deferred`" in _txt("docs/harness/scope-stage.md")


def test_prd_amendments_path_is_allowed_by_the_scope_write_gate():
    import importlib.util

    gate_path = REPO_ROOT / ".claude" / "hooks" / "plan-write-gate.py"
    spec = importlib.util.spec_from_file_location("plan_write_gate_b4", gate_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    saved_path = sys.path[:]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved_path
    assert mod.SCOPE_RE.fullmatch(".laiath/tasks/t1/scope/prd-amendments.md")
    assert mod._is_allowed(".laiath/tasks/t1/scope/prd-amendments.md", "scope")
    assert mod.SCOPE_RE.fullmatch(".laiath/tasks/t1/claims/scope-b1.yaml")
    assert not mod.SCOPE_RE.fullmatch(".laiath/tasks/t1/claims/plan-b1.yaml")


def test_install_guide_lists_gh_because_the_harness_calls_it():
    m = re.search(r'apt install -y [^\n]*\bgh\b', _txt("docs/setup/PREFLIGHT_GUIDE.md"))
    assert m
    assert '"gh",' in _txt(".laiath/scripts/pr_review.py")


def test_registry_has_the_four_capability_ids():
    import yaml
    d = yaml.safe_load(_txt("docs/features/feature-registry.yaml"))
    ids = [f["feature_id"] for f in (d["features"] if isinstance(d, dict) else d)]
    for fid in ("logprobs", "thinking-budget", "tool-call-render-parse", "sse-streaming"):
        assert ids.count(fid) == 1, fid


def test_feasibility_counts_code_the_task_adds():
    rev = _txt(".claude/agents/option-reviewer.md")
    assert "by this task's own work within its scope" in rev and "or that the task adds" in rev
    assert "Can each candidate be done now with the code, tools and tests that exist?" not in rev
    pipe = _txt(".claude/commands/laiath/option-pipeline.md")
    assert "Operable means this task's own work, within its scope, can do it" in pipe
    assert "`why_operable_now`" in pipe  # field name kept: hooks read it
    assert "the first plan target is the model's published weights when they exist" in _txt(".claude/agents/plan.md")


def test_s1_text_and_declare_accept_the_decision_quote():
    d = json.loads(_txt(".laiath/stage-io.json"))
    rows = d["stages"] if isinstance(d, dict) and "stages" in d else d
    s1 = [r for r in rows if r.get("stage") == "S1"][0]
    assert "--quote-from-decision <d-id>" in s1["hint"]
    assert "--quote-from-decision" in _txt(".laiath/scripts/platform_measure.py")


def test_claude_md_points_to_gap_record():
    s = _txt("CLAUDE.md")
    for needle in ("gap_record.py add", "add --corrects", "gap_record.py check", "gap_record.py scan-denies"):
        assert needle in s, needle


def test_capability_model_quotes_the_current_intake_message():
    import model_intake
    doc = _txt("docs/architecture/capability-model.md")
    assert model_intake.NO_CONVERTER_MSG in doc, "capability-model.md must quote model_intake.NO_CONVERTER_MSG verbatim"
    assert "user must supply GGUF or converter" not in doc
