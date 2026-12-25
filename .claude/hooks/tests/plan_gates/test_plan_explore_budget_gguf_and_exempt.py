#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression coverage for `plan-explore-budget.py` GGUF-ANALYSIS completion lift, exempt Bash regex, and research boundary card.

Covers:
  - `_is_gguf_analysis_spawn` detection on `agent_transcript_path` (`GGUF-ANALYSIS:` prompt).
  - Completion lift in `GGUF-ANALYSIS:` mode when `<task>/gguf-analysis.md` exists with 0 findings (even without `plan.md`), and `ANALYSIS_DENY` when `gguf-analysis.md` is missing or incomplete.
  - `EXEMPT_BASH_RE` allowing `.claude/hooks/implement-dispatch-gate.py --check-briefs`, `validation_status.py lint|redteam`, quoted `;`/`()`, and `| tail -n N` / `| head -n N`, while still rejecting unquoted `;`, `&&`, `$()`, redirection, and `validation_status.py run`.
  - `.claude/agents/research.md` carrying `### Always Forbidden (hook-enforced — never overridden by a prompt)`.

Run with:
    python3 .claude/hooks/tests/plan_gates/test_plan_explore_budget_gguf_and_exempt.py -v
    python3 .claude/hooks/tests/run_tests.py --file plan_gates/test_plan_explore_budget_gguf_and_exempt.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT, load_hook  # noqa: E402


def _run_hook(mod, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    code = 0
    old_stdin = sys.stdin
    sys.stdin = stdin
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mod.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.stdin = old_stdin
    out = stdout.getvalue().strip()
    return code, (json.loads(out) if out else None)

VALID_GGUF_ANALYSIS = """# GGUF Analysis

## Inputs
Model shard path.

## Metadata diff
Architecture keys.

## Tensor diff
Tensor list.

## Layer pattern
Hybrid blocks.

## Tokenizer and chat template
Tool call template.

## Nearest integrated model
Qwen3 MoE.

## Engine impact
GDN state buffer.

## Kernel impact
Quantized matmul.

## Risks
Memory ceiling.
"""


def _write_transcript(path: str, first_prompt: str) -> str:
    rows = [{"type": "user", "message": {"role": "user", "content": first_prompt}}]
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


# HOOK-CHANGE-TRIAGE 2026-11-28: plan-explore-budget.py counter moved from <system tmp>/laiath-plan-explore to <root>/.laiath/tmp/plan-explore;
# failure was "none (the seed wrote the old path, so the seeded budget would not be read)"; verdict: TEST-WRONG;
# evidence: plan-explore-budget.py:592 (d = os.path.join(root, ".laiath", "tmp", "plan-explore")); action: test edited (seed takes the project root).
def _seed_budget(root: str, aid: str, count: int = 45) -> str:
    d = os.path.join(root, ".laiath", "tmp", "plan-explore")
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, aid + ".json")
    with open(fp, "w", encoding="utf-8") as fh:
        json.dump({"count": count}, fh)
    return fp


class TestPlanExploreBudgetGgufAndExempt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hook = load_hook("plan-explore-budget.py")
        with open(os.path.join(REPO_ROOT, ".claude", "agents", "research.md"), encoding="utf-8") as fh:
            cls.research_md = fh.read()

    @contextlib.contextmanager
    def _tmp_root(self):
        # The hook chdirs into the project root (plan-explore-budget.py main); Windows cannot remove a cwd, so leave it first.
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as root:
            try:
                yield root
            finally:
                os.chdir(old_cwd)

    def _prepare_root(self, root: str, task_rel: str) -> str:
        task_dir = os.path.join(root, task_rel)
        os.makedirs(task_dir, exist_ok=True)
        src, dst = os.path.join(REPO_ROOT, ".laiath", "scripts"), os.path.join(root, ".laiath", "scripts")
        try:
            os.symlink(src, dst)
        except OSError:  # Windows without the symlink privilege (WinError 1314): a copy serves the same reads
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
            fh.write(task_rel + "\n")
        return task_dir

    def test_gguf_analysis_spawn_lifts_cap_when_analysis_file_is_complete(self):
        aid = "test-gguf-spawn-aid-901"
        old_cwd = os.getcwd()
        self.addCleanup(lambda: os.chdir(old_cwd))
        with self._tmp_root() as root:
            task_rel = ".laiath/tasks/11-16-gguf"
            _seed_budget(root, aid, 45)
            task_dir = self._prepare_root(root, task_rel)
            tp = _write_transcript(
                os.path.join(root, "agent-plan.jsonl"),
                f"GGUF-ANALYSIS: {task_rel}\nAnalyze candidate model.",
            )
            payload = {
                "hook_event_name": "PreToolUse",
                "agent_type": "plan",
                "agent_id": aid,
                "agent_transcript_path": tp,
                "cwd": root,
                "tool_name": "Read",
                "tool_input": {"file_path": "extra.rs"},
            }
            with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": root}, clear=False):
                # Without gguf-analysis.md -> denied with ANALYSIS_DENY (not plan.md DENY)
                rc, parsed = _run_hook(self.hook, payload)
                self.assertEqual(rc, 0)
                self.assertIsNotNone(parsed)
                deny_msg = parsed["hookSpecificOutput"]["permissionDecisionReason"]
                self.assertIn("gguf-analysis.md", deny_msg)
                self.assertNotIn("write <task>/plan.md now", deny_msg)

                # With incomplete gguf-analysis.md (missing anchor headings) -> still denied
                with open(os.path.join(task_dir, "gguf-analysis.md"), "w", encoding="utf-8") as fh:
                    fh.write("# Partial\n")
                rc2, parsed2 = _run_hook(self.hook, payload)
                self.assertEqual(rc2, 0)
                self.assertIsNotNone(parsed2)

                # With complete gguf-analysis.md (0 findings) -> cap lifted (silent pass) even without plan.md
                with open(os.path.join(task_dir, "gguf-analysis.md"), "w", encoding="utf-8") as fh:
                    fh.write(VALID_GGUF_ANALYSIS)
                rc3, parsed3 = _run_hook(self.hook, payload)
                self.assertEqual(rc3, 0)
                self.assertIsNone(parsed3)

    def test_normal_plan_spawn_still_requires_plan_md_even_if_gguf_analysis_exists(self):
        aid = "test-norm-spawn-aid-902"
        old_cwd = os.getcwd()
        self.addCleanup(lambda: os.chdir(old_cwd))
        with self._tmp_root() as root:
            task_rel = ".laiath/tasks/11-16-norm"
            _seed_budget(root, aid, 45)
            task_dir = self._prepare_root(root, task_rel)
            with open(os.path.join(task_dir, "gguf-analysis.md"), "w", encoding="utf-8") as fh:
                fh.write(VALID_GGUF_ANALYSIS)
            tp = _write_transcript(
                os.path.join(root, "agent-plan-l1.jsonl"),
                f"Write level-1 plan for {task_rel}.",
            )
            payload = {
                "hook_event_name": "PreToolUse",
                "agent_type": "plan",
                "agent_id": aid,
                "agent_transcript_path": tp,
                "cwd": root,
                "tool_name": "Read",
                "tool_input": {"file_path": "extra.rs"},
            }
            with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": root}, clear=False):
                rc, parsed = _run_hook(self.hook, payload)
                self.assertEqual(rc, 0)
                self.assertIsNotNone(parsed)
                deny_msg = parsed["hookSpecificOutput"]["permissionDecisionReason"]
                self.assertIn("write <task>/plan.md now", deny_msg)

    # HOOK-CHANGE-TRIAGE 2026-12-03: plan-explore-budget.py caps `plan-lite` like `plan` (via _agent_types); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, plan-explore-budget.py; this test only adds checks; action: test added.
    def test_plan_lite_spawn_capped_like_plan_until_plan_lite_md_exists(self):
        aid = "test-lite-spawn-aid-903"
        old_cwd = os.getcwd()
        self.addCleanup(lambda: os.chdir(old_cwd))
        with self._tmp_root() as root:
            task_rel = ".laiath/tasks/12-03-lite"
            _seed_budget(root, aid, 45)
            task_dir = self._prepare_root(root, task_rel)
            tp = _write_transcript(
                os.path.join(root, "agent-plan-lite.jsonl"),
                f"Write the lite plan for {task_rel}.",
            )
            payload = {
                "hook_event_name": "PreToolUse",
                "agent_type": "plan-lite",
                "agent_id": aid,
                "agent_transcript_path": tp,
                "cwd": root,
                "tool_name": "Read",
                "tool_input": {"file_path": "extra.rs"},
            }
            with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": root}, clear=False):
                rc, parsed = _run_hook(self.hook, payload)
                self.assertEqual(rc, 0)
                self.assertIsNotNone(parsed)
                self.assertIn("plan-lite.md", parsed["hookSpecificOutput"]["permissionDecisionReason"])
                with open(os.path.join(task_dir, "plan-lite.md"), "w", encoding="utf-8") as fh:
                    fh.write("# lite plan")
                rc2, parsed2 = _run_hook(self.hook, payload)
                self.assertEqual(rc2, 0)
                self.assertIsNone(parsed2)

    def test_exempt_bash_regex_admits_safe_validators_quoted_chars_and_posix_head_tail(self):
        rx = self.hook.EXEMPT_BASH_RE
        admitted = [
            "python3 .claude/hooks/implement-dispatch-gate.py --check-briefs .laiath/tasks/t1",
            "python .laiath/scripts/validation_status.py lint .laiath/tasks/t1",
            "python3 .laiath/scripts/validation_status.py redteam .laiath/tasks/t1 --verify --only plan",
            'python3 .laiath/scripts/decide.py record --subject "fix(a);b" | tail -n 25',
            "python3 .laiath/scripts/gap_record.py add --reason 'a(b);c' | head -n 40",
        ]
        for cmd in admitted:
            with self.subTest(cmd=cmd):
                self.assertIsNotNone(rx.fullmatch(cmd), f"expected exempt match for: {cmd}")

        rejected = [
            "python3 .laiath/scripts/decide.py list; rm -rf /tmp/x",
            "python3 .laiath/scripts/decide.py list && whoami",
            "python3 .laiath/scripts/decide.py status $(whoami)",
            "python3 .laiath/scripts/validation_status.py run .laiath/tasks/t1",
            "python3 .laiath/scripts/decide.py list > /tmp/out.json",
            "python3 -c 'import os; print(1)'",
        ]
        for cmd in rejected:
            with self.subTest(cmd=cmd):
                self.assertIsNone(rx.fullmatch(cmd), f"expected non-exempt for: {cmd}")

    def test_research_card_contains_always_forbidden_write_boundary_section(self):
        self.assertIn("### Always Forbidden (hook-enforced — never overridden by a prompt)", self.research_md)
        self.assertIn("plan-write-gate.py", self.research_md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
