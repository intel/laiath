#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Validation for the debug/diagnose agent merge + TaskUpdate gate-hook fixes.

Run with:
    python3 .claude/hooks/tests/core_gates/test_core_gates.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_core_gates.py

No external dependencies — stdlib only. No cargo/git invoked (the gate logic is
exercised by monkeypatching the subprocess-backed helpers), so this runs
anywhere the repo is checked out.

Covers three harness changes:
  1. diagnose agent merged into debug (one opus diagnose+fix agent).
  2. test-suite-gate.py: timeout/launch-error is non-blocking; a failure is
     confirmed by a single-threaded rerun before it blocks (flake filter).
  3. kernel-validation-gate.py: the requirement is scoped to kernels defined in
     .cpp files actually changed on the branch, not every repo-wide kernel.

EXTENDING: to validate a new hook, load it with `load_hook("my-hook.py")` and
drive its `main()` with `run_main(mod, payload, patches={...})` (both from
`_hookharness`). Add a new TestCase class.
"""

from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import (  # noqa: E402
    load_hook, run_main, _patched, HOOKS_DIR, REPO_ROOT)


# =============================================================================
# 1. diagnose → debug merge invariants (repo-level lint; extend the file set)
# =============================================================================

class DiagnoseMergeInvariants(unittest.TestCase):
    def test_diagnose_agent_removed(self):
        self.assertFalse(
            os.path.exists(os.path.join(REPO_ROOT, ".claude", "agents", "diagnose.md")),
            "diagnose.md should have been removed (merged into debug.md)",
        )

    def test_debug_agent_is_combined_opus_with_skill(self):
        debug_md = os.path.join(REPO_ROOT, ".claude", "agents", "debug.md")
        self.assertTrue(os.path.exists(debug_md))
        with open(debug_md, encoding="utf-8") as fh:
            text = fh.read()
        self.assertRegex(text, r"model:\s*opus", "debug must stay on opus")
        # Skill tool is required so debug can invoke debug-decision-tree / build skills
        header = text.split("---", 2)[1] if text.count("---") >= 2 else text
        self.assertIn("Skill", header, "debug must carry the Skill tool")
        self.assertRegex(text.lower(), r"diagnose.*fix|reproduce.*fix",
                         "debug.md must describe the combined diagnose+fix arc")

    def test_no_agent_reference_to_diagnose_in_active_harness(self):
        """The `diagnose` backtick token / 'agent type: diagnose' must not
        survive in active harness files (agents, laiath commands, hooks, the
        debug decision tree, AGENTS.md, CLAUDE.md). Generic use of the verb
        'diagnose' in prose is fine; an *agent reference* is the regression."""
        pat = re.compile(
            r"`diagnose`|agent type:\s*diagnose|subagent_type.{0,5}diagnose|type:\s*diagnose"
        )
        scan_dirs = [
            os.path.join(REPO_ROOT, ".claude", "agents"),
            os.path.join(REPO_ROOT, ".claude", "rules"),
            os.path.join(REPO_ROOT, ".claude", "commands", "laiath"),
            HOOKS_DIR,
            os.path.join(REPO_ROOT, "skills", "debug", "debug_decision_tree"),
        ]
        scan_files = [os.path.join(REPO_ROOT, "AGENTS.md"),
                      os.path.join(REPO_ROOT, "CLAUDE.md")]
        for d in scan_dirs:
            for dp, _, fns in os.walk(d):
                norm = dp.replace("\\", "/")
                if "__pycache__" in norm or norm.endswith("/tests") or "/tests/" in norm:
                    continue
                for fn in fns:
                    if fn.endswith((".md", ".py")):
                        scan_files.append(os.path.join(dp, fn))
        offenders = []
        for f in scan_files:
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if pat.search(line):
                    offenders.append(f"{os.path.relpath(f, REPO_ROOT)}:{i}")
        self.assertEqual(offenders, [], f"stale diagnose agent refs: {offenders}")


class InjectSubagentContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("inject-subagent-context.py")

    def test_debug_in_all_diagnose_gone(self):
        self.assertIn("debug", self.mod.AGENTS_ALL)
        self.assertNotIn("diagnose", self.mod.AGENTS_ALL)
        self.assertFalse(hasattr(self.mod, "AGENT_DIAGNOSE"))
        self.assertFalse(hasattr(self.mod, "get_diagnose_context"))

    def test_debug_not_task_required(self):
        # combined debug must be able to run ad-hoc (Task Force, no task dir)
        self.assertNotIn(self.mod.AGENT_DEBUG, self.mod.AGENTS_REQUIRE_TASK)

    def test_debug_does_not_force_phase_update(self):
        self.assertIn("debug", self.mod.AGENTS_NO_PHASE_UPDATE)
        self.assertNotIn("diagnose", self.mod.AGENTS_NO_PHASE_UPDATE)

    def test_diagnose_subagent_type_is_rejected(self):
        # A spawn still asking for subagent_type=diagnose is not recognized →
        # silent pass-through (exit 0, no rewritten prompt).
        code, decision = run_main(self.mod, {
            "tool_name": "Task",
            "tool_input": {"subagent_type": "diagnose", "prompt": "x"},
            "cwd": REPO_ROOT,
        })
        self.assertEqual(code, 0)
        self.assertIsNone(decision)


# =============================================================================
# 2. test-suite-gate.py — timeout non-blocking + flaky single-thread rerun
# =============================================================================

def _stub_run_unit_tests(parallel, single=None):
    """Build a run_unit_tests stub. `parallel`/`single` are (status, detail).
    Records the single_thread flag of each call on `.calls`."""
    calls = []

    def stub(repo_root, single_thread=False):
        calls.append(single_thread)
        return single if single_thread else parallel

    stub.calls = calls
    return stub


class TestSuiteGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("test-suite-gate.py")

    def _drive(self, run_stub):
        return run_main(self.mod, {
            "hook_event_name": "PreToolUse",
            "tool_name": "TaskUpdate",
            "tool_input": {"status": "completed"},
            "cwd": REPO_ROOT,
        }, patches={
            "find_repo_root": lambda s: REPO_ROOT,
            "has_rs_changes": lambda r: True,
            "run_unit_tests": run_stub,
        })

    def test_pass_is_silent(self):
        code, d = self._drive(_stub_run_unit_tests(("pass", "295 passed")))
        self.assertEqual(code, 0)
        self.assertIsNone(d)  # a pass prints nothing and grants no permission

    def test_timeout_is_non_blocking(self):
        stub = _stub_run_unit_tests(("timeout", "timed out after 300s"))
        code, d = self._drive(stub)
        self.assertNotIn("decision", d)
        # HOOK-CHANGE-TRIAGE: was assertIn WARNING in systemMessage; verdict: TEST-WRONG (user-only systemMessage omitted; agent gets additionalContext).
        self.assertNotIn("systemMessage", d)
        self.assertIn("NEXT:", d["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(stub.calls, [False])  # no rerun on timeout

    def test_launch_error_is_non_blocking(self):
        code, d = self._drive(_stub_run_unit_tests(("error", "cargo not found in PATH")))
        self.assertNotIn("decision", d)
        # HOOK-CHANGE-TRIAGE: was assertIn WARNING in systemMessage; verdict: TEST-WRONG.
        self.assertNotIn("systemMessage", d)
        self.assertIn("NEXT:", d["hookSpecificOutput"]["additionalContext"])

    def test_parallel_flake_passes_on_single_thread_rerun(self):
        stub = _stub_run_unit_tests(
            parallel=("fail", "disk_backing FAILED"),
            single=("pass", "295 passed"),
        )
        code, d = self._drive(stub)
        # HOOK-CHANGE-TRIAGE: was assertIn("flake", d["systemMessage"]); verdict: TEST-WRONG: pinned a user-only flake-pass notice no standard
        # requires; a flake pass is silent now (record_note telemetry), so no output and no permission granted.
        self.assertIsNone(d)
        self.assertEqual(stub.calls, [False, True])  # reran single-threaded

    def test_reproducible_failure_blocks(self):
        stub = _stub_run_unit_tests(
            parallel=("fail", "real FAILED"),
            single=("fail", "real FAILED"),
        )
        code, d = self._drive(stub)
        hso = d["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        self.assertIn("single-threaded rerun", hso["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE: was assertIn/assertNotIn on d["systemMessage"]; verdict: TEST-WRONG: user-only companion no standard requires; the deny has none now.
        self.assertNotIn("systemMessage", d)
        self.assertIn("SKIP_UNIT_TESTS", hso["permissionDecisionReason"])
        self.assertEqual(stub.calls, [False, True])

    def test_rerun_inconclusive_does_not_block(self):
        stub = _stub_run_unit_tests(
            parallel=("fail", "FAILED"),
            single=("timeout", "timed out"),
        )
        code, d = self._drive(stub)
        self.assertNotIn("decision", d)
        # HOOK-CHANGE-TRIAGE: was assertIn WARNING in systemMessage; verdict: TEST-WRONG.
        self.assertNotIn("systemMessage", d)
        self.assertIn("NEXT:", d["hookSpecificOutput"]["additionalContext"])

    def test_skip_marker_bypasses(self):
        code, d = run_main(self.mod, {
            "hook_event_name": "PreToolUse",
            "tool_name": "TaskUpdate",
            "tool_input": {"status": "completed", "description": "docs only SKIP_UNIT_TESTS"},
            "cwd": REPO_ROOT,
        })
        self.assertEqual(code, 0)
        self.assertIsNone(d)

    def test_non_completed_status_ignored(self):
        code, d = run_main(self.mod, {
            "hook_event_name": "PreToolUse",
            "tool_name": "TaskUpdate",
            "tool_input": {"status": "in_progress"},
            "cwd": REPO_ROOT,
        })
        self.assertIsNone(d)

    def test_gate_timeout_env_parsing(self):
        m = self.mod
        base = {k: v for k, v in os.environ.items() if k != "LAIATH_TEST_GATE_TIMEOUT"}
        with _patched(os, {"environ": {**base, "LAIATH_TEST_GATE_TIMEOUT": "42"}}):
            self.assertEqual(m._gate_timeout(), 42)
        with _patched(os, {"environ": base}):
            self.assertEqual(m._gate_timeout(), m.DEFAULT_TIMEOUT_S)
        with _patched(os, {"environ": {**base, "LAIATH_TEST_GATE_TIMEOUT": "oops"}}):
            self.assertEqual(m._gate_timeout(), m.DEFAULT_TIMEOUT_S)
        with _patched(os, {"environ": {**base, "LAIATH_TEST_GATE_TIMEOUT": "-5"}}):
            self.assertEqual(m._gate_timeout(), m.DEFAULT_TIMEOUT_S)


# =============================================================================
# 3. kernel-validation-gate.py — scope to changed .cpp files
# =============================================================================

def _first(mod, pair):
    return pair is None or pair == mod.PAIRS[0]


class KernelValidationGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("kernel-validation-gate.py")

    def _drive(self, changed, all_kernels, validated, desc=""):
        return run_main(self.mod, {
            "hook_event_name": "PreToolUse",
            "tool_name": "TaskUpdate",
            "tool_input": {"status": "completed", "description": desc},
            "cwd": REPO_ROOT,
        }, patches={
            "find_repo_root": lambda s: REPO_ROOT,
            # pair-aware patches: the stubbed data belongs to the laiath-kernels pair only
            "get_changed_kernel_files": lambda r, pair=None: changed if _first(self.mod, pair) else set(),
            "get_all_kernels": lambda r, pair=None: all_kernels if _first(self.mod, pair) else {},
            "get_validated_kernels": lambda r, pair=None: validated if _first(self.mod, pair) else set(),
            "test_file_exists": lambda r, pair: True,
        })

    def test_unvalidated_kernel_in_changed_file_blocks(self):
        code, d = self._drive(
            changed={"attention.cpp"},
            all_kernels={"laiath_attn": "attention.cpp"},
            validated=set(),
        )
        self.assertIsNotNone(d)
        hso = d["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        # kernel list / required steps are in the reason Claude reads, not in the user notice
        self.assertIn("laiath_attn", hso["permissionDecisionReason"])
        self.assertIn("PENDING_PYTORCH_VALIDATION", hso["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE: was assertNotIn on d["systemMessage"]; verdict: TEST-WRONG: user-only companion no standard requires; the deny has none now.
        self.assertNotIn("systemMessage", d)

    def test_validated_kernel_in_changed_file_passes(self):
        code, d = self._drive(
            changed={"attention.cpp"},
            all_kernels={"laiath_attn": "attention.cpp"},
            validated={"laiath_attn"},
        )
        self.assertIsNone(d)  # silent pass

    def test_unvalidated_kernel_in_UNCHANGED_file_not_blocked(self):
        # THE core scoping fix: a repo-wide unvalidated kernel in a file this
        # branch never touched must NOT block completion.
        code, d = self._drive(
            changed={"attention.cpp"},
            all_kernels={
                "laiath_attn": "attention.cpp",          # changed + validated
                "laiath_bitmask": "element_wise.cpp",     # unvalidated but UNCHANGED
            },
            validated={"laiath_attn"},
        )
        self.assertIsNone(d, "must not block on kernels outside the changed files")

    def test_no_kernel_changes_skips(self):
        code, d = self._drive(
            changed=set(),
            all_kernels={"laiath_attn": "attention.cpp"},
            validated=set(),
        )
        self.assertIsNone(d)

    def test_git_unavailable_falls_back_repo_wide(self):
        # changed=None (git error) → require ALL kernels (safe default)
        code, d = self._drive(
            changed=None,
            all_kernels={"laiath_x": "a.cpp", "laiath_y": "b.cpp"},
            validated={"laiath_x"},
        )
        self.assertIsNotNone(d)
        self.assertEqual(d["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("laiath_y", d["hookSpecificOutput"]["permissionDecisionReason"])

    def test_pending_marker_bypasses(self):
        code, d = self._drive(
            changed={"attention.cpp"},
            all_kernels={"laiath_attn": "attention.cpp"},
            validated=set(),
            desc="PENDING_PYTORCH_VALIDATION user approved",
        )
        self.assertIsNone(d)


class KernelGatePairTests(unittest.TestCase):
    """Pair list: each kernel crate's .cpp needs a row in that crate's own test file."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("kernel-validation-gate.py")

    def _drive(self, mc_changed, lk_changed, mc_kernels, lk_kernels, mc_valid, lk_valid,
               mc_file=True, lk_file=True):
        mod = self.mod
        mc = mod.PAIRS[1]

        def pick(pair, a, b):
            return a if pair == mc else b

        return run_main(mod, {
            "hook_event_name": "PreToolUse",
            "tool_name": "TaskUpdate",
            "tool_input": {"status": "completed", "description": ""},
            "cwd": REPO_ROOT,
        }, patches={
            "find_repo_root": lambda s: REPO_ROOT,
            "get_changed_kernel_files": lambda r, pair=None: pick(pair, mc_changed, lk_changed),
            "get_all_kernels": lambda r, pair=None: pick(pair, mc_kernels, lk_kernels),
            "get_validated_kernels": lambda r, pair=None: pick(pair, mc_valid, lk_valid),
            "test_file_exists": lambda r, pair: pick(pair, mc_file, lk_file),
        })

    # HOOK-CHANGE-TRIAGE 2026-12-16 FIX8 verdict: ADDED (missing-test-file rule, MC pattern on real mc_peer.cpp)
    def test_missing_mc_test_file_blocks_and_names_it(self):
        code, d = self._drive({"a.cpp"}, set(), {}, {}, set(), set(), mc_file=False)
        hso = d["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        self.assertIn("laiath-multicard-kernels/tests/pytorch_reference_test.rs",
                      hso["permissionDecisionReason"])

    def test_present_mc_test_file_no_kernels_allows(self):
        code, d = self._drive({"a.cpp"}, set(), {}, {}, set(), set(), mc_file=True)
        self.assertIsNone(d)

    def test_lk_pair_unchanged_when_file_exists(self):
        code, d = self._drive(set(), {"k.cpp"}, {}, {"laiath_k": "k.cpp"}, set(), {"laiath_k"})
        self.assertIsNone(d)
        code, d = self._drive(set(), {"k.cpp"}, {}, {"laiath_k": "k.cpp"}, set(), set())
        self.assertIn("laiath_k", d["hookSpecificOutput"]["permissionDecisionReason"])

    def test_mc_mock_only_change_does_not_block_missing_file(self):
        code, d = self._drive({"mc_mock.cpp"}, set(), {}, {}, set(), set(), mc_file=False)
        self.assertIsNone(d)

    def _mc_peer_text(self):
        path = os.path.join(REPO_ROOT, "laiath", "crates", "laiath-multicard-kernels",
                            "sycl", "mc_peer.cpp")
        with open(path, "r", encoding="utf-8") as f:  # hard requirement: no skip
            return f.read()

    def test_mc_pattern_sees_every_export_of_real_mc_peer(self):
        text = self._mc_peer_text()
        found = {m.group(1) for m in self.mod.MC_FFI_PATTERN.finditer(text)}
        n_lines = sum(1 for ln in text.splitlines() if ln.startswith("LAIATH_MC_API"))
        self.assertGreater(n_lines, 0)
        self.assertEqual(len(found), n_lines)
        self.assertIn("laiath_mc_add_f32", found)
        # a stale skip name fails here
        self.assertTrue(self.mod.MC_SKIP_KERNELS <= found,
                        sorted(self.mod.MC_SKIP_KERNELS - found))
        self.assertNotIn("laiath_mc_add_f32", self.mod.MC_SKIP_KERNELS)

    def test_mc_get_all_kernels_on_real_copies(self):
        import shutil
        sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
        try:
            import laiath_tmp
        finally:
            sys.path.pop(0)
        root = laiath_tmp.mkdtemp("kgate_mcreal_")
        self.addCleanup(shutil.rmtree, root, True)
        sycl = os.path.join(root, *self.mod.PAIRS[1][0].split("/"))
        os.makedirs(sycl)
        src = os.path.join(REPO_ROOT, *self.mod.PAIRS[1][0].split("/"))
        for name in ("mc_peer.cpp", "mc_mock.cpp"):
            shutil.copy(os.path.join(src, name), os.path.join(sycl, name))
        self.assertEqual(self.mod.get_all_kernels(root, self.mod.PAIRS[1]),
                         {"laiath_mc_add_f32": "mc_peer.cpp"})

    def test_pairs_carry_export_macro(self):
        self.assertEqual([p[2] for p in self.mod.PAIRS], ["LAIATH_API", "LAIATH_MC_API"])

    def test_mc_cpp_without_row_blocks_and_names_pair(self):
        code, d = self._drive(
            {"a.cpp"}, set(), {"laiath_mc_ar": "a.cpp"}, {}, set(), set())
        reason = d["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertEqual(d["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("laiath_mc_ar", reason)
        self.assertIn("laiath-multicard-kernels/tests/pytorch_reference_test.rs", reason)

    def test_mc_cpp_with_row_passes(self):
        code, d = self._drive(
            {"a.cpp"}, set(), {"laiath_mc_ar": "a.cpp"}, {}, {"laiath_mc_ar"}, set())
        self.assertIsNone(d)

    def test_lk_row_only_in_mc_file_still_blocks(self):
        code, d = self._drive(
            set(), {"k.cpp"}, {}, {"laiath_k": "k.cpp"}, {"laiath_k"}, set())
        reason = d["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertEqual(d["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("laiath_k", reason)
        self.assertIn("laiath-kernels/tests/pytorch_reference_test.rs", reason)

    def test_mc_macro_export_is_scanned(self):
        import shutil
        import tempfile
        root = tempfile.mkdtemp(prefix="kgate_mc_")
        self.addCleanup(shutil.rmtree, root, True)
        d = os.path.join(root, *self.mod.PAIRS[1][0].split("/"))
        os.makedirs(d)
        with open(os.path.join(d, "x.cpp"), "w", encoding="utf-8") as f:
            f.write('extern "C" LAIATH_MC_API int laiath_mc_x(int a) { return a; }\n')
        self.assertEqual(self.mod.get_all_kernels(root, self.mod.PAIRS[1]), {"laiath_mc_x": "x.cpp"})
        # the laiath-kernels macro pattern does not see an MC export
        self.assertEqual(self.mod.get_all_kernels(root, self.mod.PAIRS[0]), {})


class KernelGateRecordedBaseTests(unittest.TestCase):
    """get_changed_kernel_files diffs from the task's recorded base (real git).

    Temp repo: main@c0 (no kernel cpp); branch feat: c1 adds old.cpp, c2 adds
    new.cpp. `main...HEAD` lists both; a base recorded at c1 lists new.cpp only.
    """

    SYCL = "laiath/crates/laiath-kernels/sycl"

    @classmethod
    def setUpClass(cls):
        cls.mod = load_hook("kernel-validation-gate.py")

    def setUp(self):
        import shutil
        import subprocess
        import tempfile
        from unittest import mock

        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("LAIATH_VALIDATION_BASE", None)

        self.root = tempfile.mkdtemp(prefix="kgate_base_")

        def _rmtree_rw(func, path, exc):
            os.chmod(path, 0o700)
            func(path)

        self.addCleanup(shutil.rmtree, self.root, onerror=_rmtree_rw)

        def g(*a):
            return subprocess.run(
                ["git", "-c", "commit.gpgsign=false", *a], cwd=self.root,
                capture_output=True, text=True, check=True).stdout.strip()

        def write(rel, text):
            p = os.path.join(self.root, *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)

        self.g, self.write = g, write
        g("init", "-q", "-b", "main")
        g("config", "user.email", "t@t")
        g("config", "user.name", "t")
        write("laiath/README.md", "x\n")
        g("add", ".")
        g("commit", "-qm", "c0")
        self.c0 = g("rev-parse", "HEAD")
        g("checkout", "-q", "-b", "feat")
        write(f"{self.SYCL}/old.cpp", "// old\n")
        g("add", ".")
        g("commit", "-qm", "c1")
        self.c1 = g("rev-parse", "HEAD")
        write(f"{self.SYCL}/new.cpp", "// new\n")
        g("add", ".")
        g("commit", "-qm", "c2")
        self.c2 = g("rev-parse", "HEAD")

        scripts = os.path.join(self.root, ".laiath", "scripts")
        os.makedirs(scripts, exist_ok=True)
        shutil.copy(
            os.path.join(REPO_ROOT, ".laiath", "scripts", "task_base.py"),
            os.path.join(scripts, "task_base.py"))
        write(".laiath/.current-task", ".laiath/tasks/t1")

    def _task_json(self, **fields):
        self.write(".laiath/tasks/t1/task.json", json.dumps(fields))

    def test_recorded_base_diff(self):
        self._task_json(base_branch="main", base_commit={
            "sha": self.c1, "how": "manual", "branch": "feat"})
        self.assertEqual(
            self.mod.get_changed_kernel_files(self.root), {"new.cpp"})

    def test_env_base_wins(self):
        self._task_json(base_branch="main", base_commit={
            "sha": self.c1, "how": "manual", "branch": "feat"})
        os.environ["LAIATH_VALIDATION_BASE"] = self.c2
        self.assertEqual(self.mod.get_changed_kernel_files(self.root), set())

    def test_legacy_falls_back_to_trunk(self):
        self._task_json(base_branch="main")
        self.assertEqual(
            self.mod.get_changed_kernel_files(self.root), {"old.cpp", "new.cpp"})

    def test_stop_falls_back_to_trunk(self):
        # BASE-STOP not-ancestor: the recorded sha is on a side branch, not in HEAD.
        self.g("checkout", "-q", "-b", "side", self.c0)
        self.write("laiath/side.txt", "s\n")
        self.g("add", ".")
        self.g("commit", "-qm", "side")
        side = self.g("rev-parse", "HEAD")
        self.g("checkout", "-q", "feat")
        self._task_json(base_branch="main", base_commit={
            "sha": side, "how": "manual", "branch": "feat"})
        self.assertEqual(
            self.mod.get_changed_kernel_files(self.root), {"old.cpp", "new.cpp"})


# =============================================================================
# 4. inject-subagent-context.py: jsonl entries with mode "read" (required reads)
# =============================================================================

class RequiredReadsBlock(unittest.TestCase):
    HEAD = "Required reads (open each file with the Read tool before acting (for a directory, its .md files), then print a line 'Loaded: <paths>')"

    def setUp(self):
        import shutil
        import tempfile
        self.mod = load_hook("inject-subagent-context.py")
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        os.makedirs(os.path.join(self.root, ".git"))
        self.task = ".laiath/tasks/t1"
        os.makedirs(os.path.join(self.root, self.task))
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w") as fh:
            fh.write(self.task)
        with open(os.path.join(self.root, "inl.md"), "w") as fh:
            fh.write("INLINE-BODY-MARK")
        with open(os.path.join(self.root, "rd.md"), "w") as fh:
            fh.write("READ-BODY-MARK-12345")
        with open(os.path.join(self.root, self.task, "prd.md"), "w") as fh:
            fh.write("prd")

    def _jsonl(self, rows):
        with open(os.path.join(self.root, self.task, "check.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def _run(self):
        payload = {"tool_name": "Agent", "cwd": self.root,
                   "tool_input": {"subagent_type": "check", "prompt": "do it"}}
        code, dec = run_main(self.mod, payload)
        self.assertEqual(code, 0)
        self.assertIsNotNone(dec)
        return dec["hookSpecificOutput"]["updatedInput"]["prompt"]

    def _jsonl_named(self, name, rows):
        with open(os.path.join(self.root, self.task, name), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def _run_as(self, subagent_type, prompt="do it"):
        payload = {"tool_name": "Agent", "cwd": self.root,
                   "tool_input": {"subagent_type": subagent_type, "prompt": prompt}}
        code, dec = run_main(self.mod, payload)
        self.assertEqual(code, 0)
        self.assertIsNotNone(dec)
        return dec["hookSpecificOutput"]["updatedInput"]["prompt"]

    def test_read_only_list_does_not_fall_back_to_spec(self):
        # a list with only read entries must not inline spec.jsonl
        self._jsonl([{"file": "rd.md", "reason": "rr", "mode": "read"}])
        self._jsonl_named("spec.jsonl", [{"file": "inl.md", "reason": "s"}])
        prompt = self._run()
        self.assertNotIn("INLINE-BODY-MARK", prompt)
        self.assertIn("- rd.md | rr | 20 bytes", prompt)

    def test_read_only_implement_list_does_not_fall_back_to_spec(self):
        self._jsonl_named("implement.jsonl", [{"file": "rd.md", "reason": "rr", "mode": "read"}])
        self._jsonl_named("spec.jsonl", [{"file": "inl.md", "reason": "s"}])
        prompt = self._run_as("implement")
        self.assertNotIn("INLINE-BODY-MARK", prompt)
        self.assertIn("- rd.md | rr | 20 bytes", prompt)

    def test_empty_list_still_falls_back_to_spec(self):
        # regression guard: legacy fallback for an empty list is unchanged
        self._jsonl([])
        self._jsonl_named("spec.jsonl", [{"file": "inl.md", "reason": "s"}])
        prompt = self._run()
        self.assertIn("INLINE-BODY-MARK", prompt)

    def test_missing_path_dropped(self):
        #
        self._jsonl([{"file": "rd.md", "reason": "rr", "mode": "read"},
                     {"file": "gone.md", "reason": "gg", "mode": "read"}])
        prompt = self._run()
        self.assertIn("- rd.md | rr | 20 bytes", prompt)
        self.assertNotIn("- gone.md", prompt)
        self.assertIn("Not found (skipped, report in your Loaded line): gone.md", prompt)

    def test_spec_read_entry_listed_when_agent_list_missing(self):
        # D1: spec.jsonl read entries are listed when the agent list is absent
        self._jsonl_named("spec.jsonl", [{"file": "rd.md", "reason": "sp", "mode": "read"}])
        prompt = self._run()
        self.assertIn("- rd.md | sp | 20 bytes", prompt)

    def test_spec_read_entry_not_listed_when_agent_list_has_entries(self):
        self._jsonl([{"file": "inl.md", "reason": "ri"}])
        self._jsonl_named("spec.jsonl", [{"file": "rd.md", "reason": "sp", "mode": "read"}])
        prompt = self._run()
        self.assertNotIn("- rd.md | sp", prompt)

    def test_read_entry_paths_reach_skill_menu_skip_set(self):
        # D4: a path listed as a required read is passed to the menu as already injected
        self._jsonl([{"file": "inl.md", "reason": "ri"},
                     {"file": "rd.md", "reason": "rr", "mode": "read"}])
        seen = []
        real = self.mod.get_harness_auto_context
        self.mod.get_harness_auto_context = lambda r, t, inj: (seen.append(set(inj)) or "")
        try:
            self._run()
        finally:
            self.mod.get_harness_auto_context = real
        self.assertTrue(seen)
        self.assertIn("rd.md", seen[0])
        self.assertIn("inl.md", seen[0])

    def test_bad_read_entry_does_not_crash_menu_paths(self):
        # a list-valued path must not raise out of the hook
        self._jsonl([{"file": ["x"], "reason": "r", "mode": "read"},
                     {"file": "rd.md", "reason": "rr", "mode": "read"}])
        self.assertIn("rd.md", self._run())

    def test_spec_reads_not_listed_for_plan(self):
        # plan inlines no spec fallback
        self._jsonl_named("spec.jsonl", [{"file": "rd.md", "reason": "sp", "mode": "read"}])
        self.assertNotIn("- rd.md | sp", self._run_as("plan"))

    # HOOK-CHANGE-TRIAGE 2026-12-03: inject-subagent-context.py treats `plan-lite` like `plan` (via _agent_types); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, inject-subagent-context.py; this test only adds checks; action: test added.
    def test_plan_lite_gets_plan_context_and_plan_jsonl_reads(self):
        # C3: a plan-lite dispatch lists required reads from plan.jsonl (never plan-lite.jsonl); plan is unchanged
        self._jsonl_named("plan.jsonl", [{"file": "rd.md", "reason": "pl", "mode": "read"}])
        self._jsonl_named("plan-lite.jsonl", [{"file": "inl.md", "reason": "wrong", "mode": "read"}])
        for agent in ("plan-lite", "plan"):
            with self.subTest(agent=agent):
                prompt = self._run_as(agent)
                self.assertIn(f"# Injected Task Context ({agent})", prompt)
                self.assertIn("- rd.md | pl | 20 bytes", prompt)
                self.assertNotIn("| wrong |", prompt)

    def test_finish_phase_ignores_spec_reads(self):
        self._jsonl_named("spec.jsonl", [{"file": "rd.md", "reason": "sp", "mode": "read"}])
        prompt = self._run_as("check", "[finish] wrap up")
        self.assertNotIn("- rd.md | sp", prompt)

    def test_outside_repo_path_dropped(self):
        #
        outside = os.path.join(os.path.dirname(self.root), "outside-read.md")
        self._jsonl([{"file": "rd.md", "reason": "rr", "mode": "read"},
                     {"file": outside, "reason": "abs", "mode": "read"},
                     {"file": "../outside-read.md", "reason": "dots", "mode": "read"}])
        prompt = self._run()
        self.assertIn("- rd.md | rr | 20 bytes", prompt)
        self.assertNotIn("outside-read.md", prompt)

    def test_finish_phase_lists_finish_jsonl_only(self):
        self._jsonl([{"file": "inl.md", "reason": "chk", "mode": "read"}])
        self._jsonl_named("finish.jsonl", [{"file": "rd.md", "reason": "fin", "mode": "read"}])
        prompt = self._run_as("check", "[finish] wrap up")
        self.assertIn("- rd.md | fin | 20 bytes", prompt)
        self.assertNotIn("| chk |", prompt)

    def test_directory_entry_listed(self):
        # regression guard
        os.makedirs(os.path.join(self.root, "dd"))
        self._jsonl([{"file": "dd/", "type": "directory", "reason": "dr", "mode": "read"}])
        prompt = self._run()
        self.assertIn("- dd/ | dr | directory", prompt)

    def test_kernel_reads_implement_jsonl(self):
        # regression guard: documents the kernel-design-impl -> implement.jsonl mapping
        self._jsonl_named("implement.jsonl", [{"file": "rd.md", "reason": "k", "mode": "read"}])
        prompt = self._run_as("kernel-design-impl")
        self.assertIn("- rd.md | k | 20 bytes", prompt)

    def test_read_entry_listed_not_inlined(self):
        self._jsonl([{"file": "inl.md", "reason": "ri"},
                     {"file": "rd.md", "reason": "rr", "mode": "read"}])
        prompt = self._run()
        self.assertIn(self.HEAD, prompt)
        self.assertIn("- rd.md | rr | 20 bytes", prompt)
        self.assertNotIn("READ-BODY-MARK", prompt)

    def test_inline_entry_still_inlined(self):
        self._jsonl([{"file": "inl.md", "reason": "ri"},
                     {"file": "rd.md", "reason": "rr", "mode": "read"}])
        prompt = self._run()
        self.assertIn("INLINE-BODY-MARK", prompt)

    def test_no_read_entries_no_block(self):
        self._jsonl([{"file": "inl.md", "reason": "ri"}])
        prompt = self._run()
        self.assertNotIn("Required reads", prompt)

    def test_debug_loop_lists_files_named_by_failing_check(self):
        # failure loop: debug skips plan, so the files the failing check names are listed
        prompt = self._run_as("debug", "tier0 FAIL in rd.md and ghost.py")
        self.assertIn(self.HEAD, prompt)
        self.assertIn("- rd.md | named by the failing check in this dispatch | 20 bytes", prompt)
        self.assertNotIn("ghost.py |", prompt)

    def test_loop_files_appended_without_repeating_listed_path(self):
        self._jsonl_named("implement.jsonl", [{"file": "rd.md", "reason": "rr", "mode": "read"}])
        prompt = self._run_as("implement", "FIX-READY after FAIL in rd.md and inl.md")
        self.assertEqual(prompt.count("- rd.md |"), 1)
        self.assertIn("- inl.md | named by the failing check in this dispatch | 16 bytes", prompt)

    def test_implement_without_failure_cue_gets_no_loop_files(self):
        prompt = self._run_as("implement", "build the change in rd.md")
        self.assertNotIn("named by the failing check", prompt)

    def test_loop_files_outside_repo_dropped(self):
        prompt = self._run_as("debug", "FAIL in ../../etc/hostname and rd.md")
        self.assertNotIn("hostname |", prompt)
        self.assertIn("- rd.md |", prompt)

    def test_fail_open_when_block_builder_raises(self):
        self._jsonl([{"file": "inl.md", "reason": "ri"},
                     {"file": "rd.md", "reason": "rr", "mode": "read"}])
        real = self.mod.os.path.getsize

        def boom(_p):
            raise OSError("boom")
        self.mod.os.path.getsize = boom
        try:
            prompt = self._run()
        finally:
            self.mod.os.path.getsize = real
        self.assertIn("INLINE-BODY-MARK", prompt)
        self.assertNotIn("Required reads", prompt)

    def test_large_file_over_200kb_gets_targeted_read_hint_keeping_head_exact(self):
        big_rel = "big_spec.md"
        with open(os.path.join(self.root, big_rel), "w", encoding="utf-8") as fh:
            fh.write("x" * 205_000)
        self._jsonl([{"file": "rd.md", "reason": "small", "mode": "read"},
                     {"file": big_rel, "reason": "large", "mode": "read"}])
        prompt = self._run()
        self.assertIn(self.HEAD, prompt)
        self.assertIn("- rd.md | small | 20 bytes", prompt)
        self.assertNotIn("rd.md | small | 20 bytes (large file", prompt)
        self.assertIn("- big_spec.md | large | 205000 bytes (large file: read targeted sections via Grep + Read offset/limit)", prompt)
        loop_prompt = self._run_as("debug", "tier0 FAIL in big_spec.md")
        self.assertIn("205000 bytes (large file: read targeted sections via Grep + Read offset/limit)", loop_prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
