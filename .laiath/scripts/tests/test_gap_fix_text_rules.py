# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Text rules for the harness-gap-fix wording (WP6): each test fails on the base text."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _read_doc(rel: str) -> str:
    p = ROOT / rel
    parts = [p.read_text(encoding="utf-8")]
    refs_dir = p.parent / "references"
    if p.parent.name in ("laiath", "agents") and refs_dir.is_dir():
        for ref in sorted(refs_dir.glob(f"{p.stem}-*.md")):
            parts.append(ref.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


CHECK = _read_doc(".claude/agents/check.md")
PLAN = _read_doc(".claude/agents/plan.md")
IMPL = _read_doc(".claude/agents/implement.md")
VT = _read_doc(".claude/commands/laiath/validation-testset.md")
LINT = (ROOT / ".laiath/scripts/validation_lint.py").read_text(encoding="utf-8")


def _para(text, needle):
    hits = [p for p in text.split("\n\n") if needle in p]
    assert hits, needle
    return hits[0]


def test_check_md_cap_route_text():
    for n in ("REFUSED fix-loop-cap", "REFUSED fix-loop-ceiling", "REFUSED escalate-unresolved", "bookkeeping",
              "check_verdict.py resolve", "user-answer"):
        assert n in CHECK, n


def test_check_md_classifier_command():
    assert "python .laiath/scripts/planned_paths.py <task> <base>" in CHECK
    assert "import json, re, subprocess, sys" not in CHECK
    for n in ("conftest.py", "__init__.py", "PLANNED", "UNPLANNED", "Cargo.toml"):
        assert n in CHECK, n


def test_plan_md_escalation_resolution_grammar():
    p = _para(PLAN, "**Escalation resolution.**")
    assert p.startswith("**Escalation resolution.**")
    for n in ("ESCALATION-RESOLVED <ts>", "check_verdict.py resolve", "--escalate-ts", "ESCALATE_PLAN_LIMIT",
              "user-answer", "ask-user", "LAIATH_HEADLESS_GOAL=1", "--no-fix"):
        assert n in p, n


def test_implement_md_stage_ult_rows_table():
    p = _para(IMPL, "**Build+ULT stage.**")
    for n in ("python .laiath/scripts/ult_rows.py <task>", "### ULT rows", "`LINT` included", "NOT-MINE: <why>"):
        assert n in p, n


def test_validation_testset_rule_rows():
    rows = set(re.findall(r"^\| ([a-z0-9-]+) \| (?:error|warn)", VT, re.M))
    for rid in ("pid-slug-unknown", "pytest-q-cancels-driver-v"):
        assert rid in rows, rid
        assert '"%s"' % rid in LINT, rid
    assert "python .laiath/scripts/ult_rows.py" in VT
    assert "(U1 + the ULT-ROWS rows + lint;" in VT
