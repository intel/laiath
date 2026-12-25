#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
plan-write-gate: pr-review write rule (plan.md D5).

On a pr-review task implement/debug/check may write only under .laiath/tasks/<current task>/.
Every other task type keeps today's behaviour (implement/debug/check are not in the closed scope).

Run with:
    python .claude/hooks/tests/run_tests.py --file plan_gates/test_plan_write_gate_pr_review.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "plan-write-gate.py")


def _make_root(task_type):
    """Repo root with a current task of the given type (None = no current task)."""
    root = tempfile.mkdtemp(prefix="pwg-prreview-")
    task_rel = ".laiath/tasks/t"
    os.makedirs(os.path.join(root, task_rel))
    if task_type is not None:
        with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(task_rel + "\n")
        with open(os.path.join(root, task_rel, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": {"task_type": task_type}}, f)
    return root


def _run(root, agent, path, tool="Write"):
    payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "agent_type": agent,
               "tool_input": {"file_path": path, "content": "x"}}
    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = root
    env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(root, "hook-errors.jsonl")
    env["LAIATH_HOOK_REPEAT_OFF"] = "1"  # run_tests.py sets it; pin it so a direct pytest run (any test order) also gets the first-denial text
    p = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), capture_output=True,
                       text=True, env=env, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    if not p.stdout.strip():
        return "allow", ""
    out = json.loads(p.stdout)["hookSpecificOutput"]
    return out["permissionDecision"], out["permissionDecisionReason"]


class PrReviewWriteRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pr = _make_root("pr-review")
        cls.fe = _make_root("feature-enable")
        cls.worktree = tempfile.mkdtemp(prefix="pwg-worktree-")

    @classmethod
    def tearDownClass(cls):
        for d in (cls.pr, cls.fe, cls.worktree):
            shutil.rmtree(d, ignore_errors=True)

    def test_pr_review_repo_code_denied(self):
        for agent in ("implement", "debug", "check"):
            for tool in ("Write", "Edit"):
                dec, why = _run(self.pr, agent, "laiath/crates/x/src/lib.rs", tool)
                self.assertEqual(dec, "deny", (agent, tool, why))
                self.assertIn("D5", why)
                dec, _ = _run(self.pr, agent, os.path.join(self.pr, "laiath", "a.rs"), tool)
                self.assertEqual(dec, "deny", (agent, tool))

    def test_pr_review_task_dir_allowed(self):
        for agent in ("implement", "debug", "check"):
            for path in (".laiath/tasks/t/review-report.md",
                         os.path.join(self.pr, ".laiath", "tasks", "t", "scenarios", "d.py")):
                self.assertEqual(_run(self.pr, agent, path)[0], "allow", (agent, path))

    def test_pr_review_fix_state_files_denied(self):
        for agent, name in (("check", "pr-fix.json"), ("debug", "pr-publish-confirm.json"),
                            ("implement", "PR-Fix.json.tmp")):
            for tool in ("Write", "Edit"):
                dec, why = _run(self.pr, agent, ".laiath/tasks/t/" + name, tool)
                self.assertEqual(dec, "deny", (agent, name, tool, why))
                self.assertIn("pr-review-fix-state", why)
        self.assertEqual(_run(self.pr, "check", ".laiath/tasks/t/check-findings.md")[0], "allow")

    def test_pr_review_other_task_dir_and_escape_denied(self):
        self.assertEqual(_run(self.pr, "debug", ".laiath/tasks/other/x.md")[0], "deny")
        self.assertEqual(_run(self.pr, "debug", ".laiath/tasks/t/../../../laiath/a.rs")[0], "deny")

    def test_pr_review_worktree_outside_repo_denied(self):
        for agent in ("implement", "debug", "check"):
            dec, why = _run(self.pr, agent, os.path.join(self.worktree, "src", "lib.rs"))
            self.assertEqual(dec, "deny", (agent, why))
            self.assertIn("D5", why)

    def test_other_task_type_unchanged(self):
        for agent in ("implement", "debug", "check"):
            self.assertEqual(_run(self.fe, agent, "laiath/crates/x/src/lib.rs")[0], "allow", agent)

    def test_pr_review_other_agents_unchanged(self):
        # main (no agent_type) is not in the three-agent rule
        self.assertEqual(_run(self.pr, None, "laiath/crates/x/src/lib.rs")[0], "allow")


def _open_fix(root, worktree, state="open", raw=None):
    p = os.path.join(root, ".laiath", "tasks", "t", "pr-fix.json")
    with open(p, "w", encoding="utf-8") as f:
        f.write(raw if raw is not None else json.dumps({"state": state, "worktree": worktree}))


class PrReviewFixWorktree(unittest.TestCase):
    """pr-fix.json state open: debug (only) may write product code under its worktree (WPF4a)."""

    def setUp(self):
        self.pr = _make_root("pr-review")
        self.wt = tempfile.mkdtemp(prefix="pwg-fixwt-")
        self.trusted = tempfile.mkdtemp(prefix="pwg-trusted-")
        os.makedirs(os.path.join(self.wt, ".laiath"))
        _open_fix(self.pr, self.wt)

    def tearDown(self):
        for d in (self.pr, self.wt, self.trusted):
            shutil.rmtree(d, ignore_errors=True)

    def _src(self):
        return os.path.join(self.wt, "laiath", "crates", "x", "src", "lib.rs")

    def test_debug_allowed_in_open_worktree(self):
        self.assertEqual(_run(self.pr, "debug", self._src())[0], "allow")

    def test_others_denied_in_worktree(self):
        # kernel-design-impl is not in PR_REVIEW_AGENTS (RTR-17): this gate adds no allowance for it
        self.assertNotIn("kernel-design-impl", ("implement", "debug", "check"))
        for agent in ("implement", "check"):
            dec, why = _run(self.pr, agent, self._src())
            self.assertEqual(dec, "deny", (agent, why))

    def test_grader_path_denied(self):
        for rel in (".laiath/scripts/x.py", ".claude/hooks/x.py", "skills/a.md", ".github/w.yml",
                    "workloads/perf-sweep/prompts.json", "workloads/ci-profiles/a.yaml"):
            dec, why = _run(self.pr, "debug", os.path.join(self.wt, *rel.split("/")))
            self.assertEqual(dec, "deny", (rel, why))
            self.assertIn("pr-review-fix-grader", why)

    def test_state_done_bad_json_missing_worktree_denied(self):
        for kw in ({"state": "done"}, {"raw": "{not json"}, {"raw": json.dumps({"state": "open"})}):
            _open_fix(self.pr, self.wt, **kw)
            self.assertEqual(_run(self.pr, "debug", self._src())[0], "deny", kw)

    def test_escape_denied(self):
        self.assertEqual(_run(self.pr, "debug", os.path.join(self.wt, "..", "elsewhere", "a.rs"))[0], "deny")
        self.assertEqual(_run(self.pr, "debug", os.path.join(self.trusted, "a.rs"))[0], "deny")

    def _symlink(self, link, dest):
        try:
            os.symlink(dest, link, target_is_directory=True)
        except (OSError, NotImplementedError, AttributeError):
            self.skipTest("symlink creation unavailable")

    def test_symlink_into_trusted_root_denied(self):
        self._symlink(os.path.join(self.wt, "lnk"), self.trusted)
        self.assertEqual(_run(self.pr, "debug", os.path.join(self.wt, "lnk", "a.rs"))[0], "deny")

    def test_symlink_into_worktree_laiath_denied(self):
        self._symlink(os.path.join(self.wt, "lnk2"), os.path.join(self.wt, ".laiath"))
        dec, why = _run(self.pr, "debug", os.path.join(self.wt, "lnk2", "x.py"))
        self.assertEqual(dec, "deny", why)
        self.assertIn("pr-review-fix-grader", why)

    def test_constants_equal_pr_review(self):
        import ast
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
        sys.path.insert(0, os.path.join(root, ".laiath", "scripts"))
        try:
            import pr_review
        finally:
            sys.path.pop(0)
        with open(HOOK, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        vals = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id.startswith("PR_FIX_GRADER")}
        self.assertEqual(tuple(vals["PR_FIX_GRADER_PATHS"]), tuple(pr_review.GRADER_PATHS))
        self.assertEqual(tuple(vals["PR_FIX_GRADER_INPUTS"]), tuple(pr_review.GRADER_INPUTS))
        self.assertEqual(tuple(vals["PR_FIX_GRADER_INPUT_DIRS"]), tuple(pr_review.GRADER_INPUT_DIRS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
