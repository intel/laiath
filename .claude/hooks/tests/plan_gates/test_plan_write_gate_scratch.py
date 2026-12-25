#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
plan-write-gate: sanctioned scratch roots outside the repo for model-enable tasks.

A plan or scope agent working on a model-enable task may write ad-hoc probe scripts
under the in-repo `.laiath/tmp/` and `.laiath/cache/` roots and under roots named by env
LAIATH_SCRATCH_ROOTS; the system temp directories and mount points are denied by default
(also when the checkout itself lives under one). Every other task type, every other agent and every other outside path keeps the
"path escapes repo root" denial; a denied research, red-team or profiling write to
`.laiath/tmp/` names the paths that agent may write.

Run with:
    python3 .claude/hooks/tests/plan_gates/test_plan_write_gate_scratch.py -v
    python3 .claude/hooks/tests/run_tests.py --file plan_gates/test_plan_write_gate_scratch.py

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

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "plan-write-gate.py")


def _make_root(task_type):
    """Repo root with a current task of the given type (None = no current task)."""
    root = tempfile.mkdtemp(prefix="pwg-scratch-")
    task_rel = ".laiath/tasks/t"
    os.makedirs(os.path.join(root, task_rel))
    if task_type is not None:
        with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(task_rel + "\n")
        with open(os.path.join(root, task_rel, "task.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": {"task_type": task_type}}, f)
    return root


def _run(root, agent, path, tool="Write", agent_id=None, extra_env=None):
    payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "agent_type": agent,
               "tool_input": {"file_path": path, "content": "x"}}
    if agent_id is not None:
        payload["agent_id"] = agent_id
    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = root
    env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(root, "hook-errors.jsonl")
    env.pop("LAIATH_SCRATCH_ROOTS", None)
    env.pop("LAIATH_CACHE_DIR", None)
    env.update(extra_env or {})
    p = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), capture_output=True,
                       text=True, env=env, encoding="utf-8")
    assert p.returncode == 0, p.stderr
    if not p.stdout.strip():
        return "allow", ""
    out = json.loads(p.stdout)["hookSpecificOutput"]
    return out["permissionDecision"], out["permissionDecisionReason"]


class ScratchRoots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.me = _make_root("model-enable")
        cls.general = _make_root("general")
        cls.none = _make_root(None)

    @classmethod
    def tearDownClass(cls):
        for r in (cls.me, cls.general, cls.none):
            shutil.rmtree(r, ignore_errors=True)

    def test_system_tmp_and_mnt_denied_by_default_on_model_enable_task(self):
        # no system temp directory and no mount point is a scratch root by default
        for path in ("/tmp/sl_scripts/at_check.py",
                     "/var/tmp/probe/hdr.py",
                     "/mnt/cached_oses/decision-model/scripts/gguf_header.py"):
            with self.subTest(path=path):
                dec, why = _run(self.me, "plan", path)
                self.assertEqual(dec, "deny")
                self.assertIn("path escapes repo root", why)

    def test_plan_may_write_repo_cache_dir_on_model_enable_task(self):
        self.assertEqual(_run(self.me, "plan", ".laiath/cache/scratch/t/probe.py")[0], "allow")
        self.assertEqual(_run(self.general, "plan", ".laiath/cache/scratch/t/probe.py")[0], "deny")

    def test_plan_may_write_under_env_scratch_root(self):
        extra = tempfile.mkdtemp(prefix="pwg-extra-")
        try:
            env = {"LAIATH_SCRATCH_ROOTS": extra}
            self.assertEqual(_run(self.me, "plan", os.path.join(extra, "x.py"), extra_env=env)[0], "allow")
            # positive control: the same path is denied without the env root, and a sibling outside it stays denied
            self.assertEqual(_run(self.me, "plan", os.path.join(extra, "x.py"))[0], "deny")
            self.assertEqual(_run(self.me, "plan", extra + "-other/x.py", extra_env=env)[0], "deny")
            # a non-model-enable task keeps the denial even with the env root
            self.assertEqual(_run(self.general, "plan", os.path.join(extra, "x.py"), extra_env=env)[0], "deny")
        finally:
            shutil.rmtree(extra, ignore_errors=True)

    @unittest.skipIf(sys.platform == "win32", "POSIX mount-point path")
    def test_checkout_under_mnt_grants_nothing(self):
        # the repo root is passed as a path under the mount point via a symlink-free literal: a write to a
        # sibling of the checkout under /mnt stays denied (the roots are resolved, never prefix-matched)
        dec, why = _run(self.me, "plan", "/mnt/" + os.path.basename(self.me) + "/x.py")
        self.assertEqual(dec, "deny")
        self.assertIn("path escapes repo root", why)

    def test_plan_may_write_repo_tmp_dir_on_model_enable_task(self):
        self.assertEqual(_run(self.me, "plan", ".laiath/tmp/probe/x.py")[0], "allow")
        self.assertEqual(_run(self.general, "plan", ".laiath/tmp/probe/x.py")[0], "deny")

    def test_scope_may_write_repo_tmp_script_on_model_enable_task(self):
        self.assertEqual(_run(self.me, "scope", ".laiath/tmp/sl_scripts/x.py")[0], "allow")

    def test_other_task_types_keep_the_denial(self):
        for root in (self.general, self.none):
            with self.subTest(root=os.path.basename(root)):
                dec, why = _run(root, "plan", "/tmp/sl_scripts/at_check.py")
                self.assertEqual(dec, "deny")
                self.assertIn("path escapes repo root", why)

    def test_other_agents_keep_the_denial(self):
        for agent in ("research", "red-team"):
            with self.subTest(agent=agent):
                dec, why = _run(self.me, agent, "/tmp/sl_scripts/at_check.py")
                self.assertEqual(dec, "deny")
                self.assertIn("path escapes repo root", why)

    def test_gated_agents_denied_repo_tmp_scratch_name_an_allowed_path(self):
        # research, red-team and profiling have no scratch directory: the deny names a path they may write
        # (a distinct agent id per call keeps every denial a first denial, not the shortened repeat form)
        expect = {
            "research": ("research-path", "scope/research-*.md"),
            "red-team": ("redteam-path", "testset-redteam*.md"),
            "profiling": ("profiling-path", "claims/profiling-<slug>.yaml"),
        }
        for root_name in ("me", "general"):
            root = getattr(self, root_name)
            for agent, (token, allowed) in expect.items():
                with self.subTest(root=root_name, agent=agent):
                    # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: the deny text of a gated agent's write now names a path the agent may write; verdict: HOOK-WRONG (kept as the contract: a deny that named no allowed path was the defect);
                    # evidence: the allowed paths in the table above, and the control test below shows each is allowed; action: test added.
                    dec, why = _run(root, agent, ".laiath/tmp/x.tsv", agent_id=f"scratch-{root_name}-{agent}")
                    self.assertEqual(dec, "deny")
                    self.assertIn(token, why)
                    self.assertIn(allowed, why)
                    self.assertIn("no scratch directory", why)

    def test_gated_agents_denied_repo_tmp_scratch_mutation_control(self):
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: an allowed path of the same agent is not denied, next to the deny text that names it; verdict: HOOK-WRONG (kept as the contract: a deny that named no allowed path was the defect);
        # evidence: the named allowed paths in the test above; action: test added.
        # positive control: an allowed path of the same agent is not denied, so the assertions above are not vacuous
        self.assertEqual(_run(self.general, "research", ".laiath/tasks/t/scope/research-x.md", agent_id="ctl-r")[0], "allow")
        self.assertEqual(_run(self.general, "red-team", ".laiath/tasks/t/testset-redteam.md", agent_id="ctl-rt")[0], "allow")
        self.assertEqual(_run(self.general, "profiling", ".laiath/tasks/t/claims/profiling-b1.yaml", agent_id="ctl-p")[0], "allow")

    def test_research_deny_names_scope_research_report_path(self):
        # a research deny lists the allowed report path, and that path is in fact allowed
        self.assertEqual(_run(self.general, "research", ".laiath/tasks/t/scope/research-e2.md", agent_id="a1")[0], "allow")
        dec, why = _run(self.general, "research", ".laiath/tasks/t/scope/other.md", agent_id="a1")
        self.assertEqual(dec, "deny")
        self.assertIn("scope/research-*.md", why)

    # HOOK-CHANGE-TRIAGE 2026-11-28: plan-write-gate.py deny text names the design-doc and research-report paths; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, plan-write-gate.py; this test only adds checks; action: test added.
    def test_plan_deny_states_design_doc_and_research_report_paths(self):
        # a denied plan write says design docs go under the task dir (never .laiath/docs/design/) and where a research report goes
        dec, why = _run(self.general, "plan", "laiath/src/x.rs", agent_id="p-doc")
        self.assertEqual(dec, "deny")
        self.assertIn("never .laiath/docs/design/", why)
        self.assertIn(".laiath/tasks/<task>/scope/research-<name>.md", why)
        # control: the task-dir design doc the sentence points to is allowed
        self.assertEqual(_run(self.general, "plan", ".laiath/tasks/t/design-notes.md", agent_id="p-doc2")[0], "allow")

    # HOOK-CHANGE-TRIAGE 2026-12-03: plan-write-gate.py gates `plan-lite` like `plan` (via _agent_types); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, plan-write-gate.py; this test only adds checks; action: test added.
    def test_plan_lite_gets_plan_write_allowlist(self):
        for path in (".laiath/tasks/t/plan-lite.md", ".laiath/tasks/t/wp/WP1.md"):
            with self.subTest(path=path):
                self.assertEqual(_run(self.general, "plan-lite", path, agent_id="pl-1")[0], "allow")
        dec, why = _run(self.general, "plan-lite", ".claude/hooks/x.py", agent_id="pl-2")
        self.assertEqual(dec, "deny")
        self.assertIn(".md/.yaml/.yml files under .laiath/tasks/", why)
        # control: research keeps its own allowlist and deny text
        dec, why = _run(self.general, "research", ".claude/hooks/x.py", agent_id="pl-3")
        self.assertEqual(dec, "deny")
        self.assertIn("scope/research-*.md", why)

    def test_unsanctioned_outside_paths_stay_denied(self):
        for path in ("/home/user/x.py", "/etc/passwd", "/tmpfoo/x.py", "/tmp/../etc/passwd",
                     "/mnt/../root/x.py"):
            with self.subTest(path=path):
                dec, why = _run(self.me, "plan", path)
                self.assertEqual(dec, "deny")
                self.assertIn("path escapes repo root", why)

    def test_in_repo_rule_unchanged(self):
        dec, _ = _run(self.me, "plan", ".laiath/tasks/t/plan.md")
        self.assertEqual(dec, "allow")
        dec, why = _run(self.me, "plan", "laiath/src/x.rs")
        self.assertEqual(dec, "deny")
        self.assertIn("allowlist", why)

    def test_claims_subdir_prefix_equals_caller_and_retired_top_level_denied(self):
        old_top = ".laiath/tasks/t/" + "claims" + ".yaml"
        # plan subagent may write claims/plan-<slug>.yaml, NOT the retired top-level file
        self.assertEqual(_run(self.general, "plan", ".laiath/tasks/t/claims/plan-b1.yaml", agent_id="a1")[0], "allow")
        dec_p, why_p = _run(self.general, "plan", old_top, agent_id="a1")
        self.assertEqual(dec_p, "deny")
        self.assertIn("claims-file-layout", why_p)
        # red-team subagent may write claims/red-team-<slug>.yaml, NOT the retired top-level file
        self.assertEqual(_run(self.general, "red-team", ".laiath/tasks/t/claims/red-team-b1.yaml", agent_id="a2")[0], "allow")
        dec_rt, why_rt = _run(self.general, "red-team", old_top, agent_id="a2")
        self.assertEqual(dec_rt, "deny")
        self.assertIn("claims-file-layout", why_rt)
        # non-_closed_scope subagents (e.g., kernel-design-impl) may write their own prefix, NOT foreign or retired top-level
        self.assertEqual(_run(self.general, "kernel-design-impl", ".laiath/tasks/t/claims/kernel-design-impl-wp1.yaml", agent_id="a3")[0], "allow")
        dec_kdi, why_kdi = _run(self.general, "kernel-design-impl", old_top, agent_id="a3")
        self.assertEqual(dec_kdi, "deny")
        self.assertIn("claims-file-layout", why_kdi)
        dec_for, _ = _run(self.general, "kernel-design-impl", ".laiath/tasks/t/claims/plan-b1.yaml", agent_id="a3")
        self.assertEqual(dec_for, "deny")
        # main (empty agent_type) retains administrative write access
        self.assertEqual(_run(self.general, "", ".laiath/tasks/t/claims/main-b1.yaml")[0], "allow")


class RedTeamPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.general = _make_root("general")
        cls.pr_review = _make_root("pr-review")

    @classmethod
    def tearDownClass(cls):
        for r in (cls.general, cls.pr_review):
            shutil.rmtree(r, ignore_errors=True)

    def test_redteam_path_matrix(self):
        cases = [
            (self.general, ".laiath/tasks/t/report-redteam.md", "allow", ()),
            (self.pr_review, ".laiath/tasks/t/report-redteam.md", "allow", ()),
            (self.general, ".laiath/tasks/t/testset-redteam-delta4.md", "allow", ()),
            (self.general, ".laiath/tasks/t/claims/red-team-b1.yaml", "allow", ()),
            (
                self.general,
                ".laiath/tasks/t/notes.md",
                "deny",
                ("redteam-path", "testset-redteam*.md", "report-redteam*.md", "claims/red-team-<slug>.yaml"),
            ),
        ]
        for root, path, expected_dec, expected_tokens in cases:
            with self.subTest(path=path, root=os.path.basename(root)):
                dec, why = _run(root, "red-team", path, agent_id="rt1")
                self.assertEqual(dec, expected_dec)
                for tok in expected_tokens:
                    self.assertIn(tok, why)

    def test_redteam_card_names_gate_allowed_paths(self):
        card_path = os.path.join(REPO_ROOT, ".claude", "agents", "red-team.md")
        with open(card_path, encoding="utf-8") as f:
            card = f.read()
        for pat in ("testset-redteam*.md", "report-redteam*.md", "claims/red-team-<slug>.yaml"):
            self.assertIn(pat, card)
        self.assertNotIn("or the file name the dispatch gives", card)


if __name__ == "__main__":
    unittest.main(verbosity=2)
