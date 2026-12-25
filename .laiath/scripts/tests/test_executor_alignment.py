# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Executor vs runner: the routing rule stays reachable from the startup files and the action map stays in sync."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOC = "docs/harness/executor-vs-runner.md"
POINTER_FILES = (
    "AGENTS.md",
    ".laiath/workflow-digest.md",
    ".claude/commands/laiath/rules-reminder.md",
    "docs/_doc-index.yaml",
    ".claude/agents/runner.md",
    ".claude/agents/executor.md",
)
CLAUDE_MD_MAX_LINES = 200

# Stale-wording patterns that must have no hit (git grep -E), with the paths searched.
MANIFEST = {
    "model-rule": (
        r"never downgrade .runner. to haiku|not haiku|standing pin|runner. \(haiku\)|never haiku"
        r"|runner. = sonnet|runner. -> .\*\*sonnet",
        [".claude", ".laiath/workflow.md", "AGENTS.md", "CLAUDE.md", "docs", "skills", ".harness"],
    ),
    "fresh-runner-wait": (
        r"a fresh .runner. with .wait|fresh runner",
        [".claude", "docs", "CLAUDE.md"],
    ),
}
# Files allowed to quote the old wording: the runner card, the canonical doc, history rows of the long-run article.
ALLOWED = (".claude/agents/runner.md", DOC, "docs/harness/long-validation-runs.md")


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def _git_grep(pattern, paths):
    res = subprocess.run(["git", "grep", "-n", "-E", pattern, "--", *paths], cwd=ROOT,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode in (0, 1), res.stderr
    return [ln for ln in res.stdout.splitlines() if ln]


def test_canonical_doc_exists():
    assert (ROOT / DOC).is_file()


def test_startup_files_point_to_the_canonical_doc():
    for rel in POINTER_FILES:
        assert DOC in _read(rel), f"{rel} must name {DOC}"


def test_claude_md_stays_within_its_line_cap():
    assert len(_read("CLAUDE.md").splitlines()) <= CLAUDE_MD_MAX_LINES


def _action_map():
    hooks = ROOT / ".claude" / "hooks"
    sys.path.insert(0, str(hooks))
    try:
        spec = importlib.util.spec_from_file_location("op_alignment", hooks / "_option_pipeline.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(hooks))
    return {cid: tool for cid, _rx, tool in mod.ACTION_TOOL_MAP}


def test_validation_run_action_text_matches_the_hook():
    prefix = "validation-run: announced validation-run step -> "
    lines = [ln for ln in _read("AGENTS.md").splitlines() if ln.startswith(prefix)]
    assert len(lines) == 1
    assert lines[0][len(prefix):].strip() == _action_map()["validation-run"]
    assert "executor" in lines[0] and "runner" in lines[0]


def test_no_stale_model_or_wait_wording():
    for name, (pattern, paths) in MANIFEST.items():
        hits = [h for h in _git_grep(pattern, paths) if not h.startswith(ALLOWED)]
        assert not hits, f"{name}: {hits[:5]}"


def test_manifest_pattern_is_not_vacuous():
    """Positive control: the model-rule pattern matches the old wording it forbids."""
    pattern = re.compile(MANIFEST["model-rule"][0])
    assert pattern.search("never downgrade `runner` to haiku")
    assert re.search(MANIFEST["fresh-runner-wait"][0], "dispatch a fresh `runner` with `wait`")


SCOPE_CARDS = (".claude/agents/implement.md", ".claude/agents/debug.md", ".claude/agents/check.md")
# HOOK-CHANGE-TRIAGE 2026-12-24 cards and docs now say "at or above the executor threshold" instead of a minute count (single home: docs/harness/waiting-time-playbook.md); failure was the old phrase missing; verdict: TEST-WRONG; action: assertions follow the new phrase, intent unchanged.
SCOPE_SENTENCE = (
    "You are not given a command expected to run at or above the executor threshold (playbook section 5), and you do not run one. "
    "If you find that a step needs one, do not start it, do not message main, do not dispatch an agent and do not wait: "
    "finish what does not need it and end your turn with your final report, naming the command, its expected minutes "
    "and the output path. Main decides and dispatches `executor`."
)
# A card line that has the subagent dispatch, await or ask main for an executor.
SUBAGENT_EXECUTOR_RE = re.compile(
    r"(you|implement|debug|check)\b[^.\n]{0,40}\b(dispatch(es)?|await(s)?|wait(s)? for|ask(s)? main (to dispatch|for))\b[^.\n]{0,40}`?executor`?",
    re.I)


def test_cards_carry_the_scope_section():
    for rel in SCOPE_CARDS:
        text = _read(rel)
        assert "## Scope: no long execution" in text, rel
        assert SCOPE_SENTENCE in text, rel


def test_no_card_tells_a_subagent_to_dispatch_or_await_executor():
    for rel in SCOPE_CARDS:
        for ln in _read(rel).splitlines():
            if ln.startswith(("You are not given", "- ")) and "do not dispatch an agent" in ln:
                continue
            assert not SUBAGENT_EXECUTOR_RE.search(ln), f"{rel}: {ln}"


def test_scope_rule_is_documented_once_in_the_canonical_doc():
    text = _read(DOC)
    assert text.count("## 12. Scope is fixed at dispatch") == 1
    assert "stage-long-row" in text
    assert "SCOPE: no command at or above the executor threshold" in text

