# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rule and card wording: the sentences the second harness-gap batch added are present."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FULL = ".claude/hooks/tests/run_tests.py"
PIN = "When a WP edits a table that a test pins to a doc (for example `validation_lint.RULES`"


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_claude_md_escalate_record_clause():
    text = _read("CLAUDE.md")
    assert "an `--escalate` record is T0 when its one alternative is R0" in text
    assert "every other record lists at least two alternatives" in text


def test_dispatch_inputs_research_path():
    text = _read(".claude/rules/environment-and-shell.md")
    assert "a `research` dispatch names `<task>/scope/research-<name>.md`" in text
    assert "the dispatch hint only warns" in text


def test_worktree_base_lag_sentence():
    text = _read("docs/architecture/task-isolation-worktree.md")
    assert "git rev-list --count <base>..main" in text
    assert "run from the primary checkout" in text


def test_cards_mirror_sentence():
    for rel in (".claude/agents/plan.md", ".claude/agents/plan-lite.md"):
        assert PIN in _read(rel), rel
        assert "list that doc in `## Files`" in _read(rel), rel


def test_run_tests_full_path_on_cited_lines():
    cited = {
        ".claude/rules/environment-and-shell.md": "runtime check",
        ".claude/agents/plan.md": "<manifest key>",
        ".claude/agents/implement.md": "those two",
        ".claude/agents/runner.md": "from that worktree",
        ".claude/agents/debug.md": "A full hook suite",
        "skills/governance/telemetry-forensics/SKILL.md": "repository suites",
    }
    for rel, marker in cited.items():
        lines = [l for l in _read(rel).splitlines() if marker in l and "run_tests.py" in l]
        assert lines, (rel, marker)
        assert all(FULL in l for l in lines), rel
