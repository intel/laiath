#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for kernel-routing-gate.py.

Run with either:
    python -m unittest .claude/hooks/tests/test_kernel_routing_gate.py -v
    python -m pytest .claude/hooks/tests/test_kernel_routing_gate.py -v

No external dependencies -- stdlib only.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_PATH = os.path.join(HERE, "..", "kernel-routing-gate.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("kernel_routing_gate", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hook = _load_module()


class FeatureFlagFalsePositiveTests(unittest.TestCase):
    """The bug this fix targets: a Cargo/cfg `sycl` FEATURE FLAG must NOT be read
    as kernel work (harness-test run)."""

    def setUp(self) -> None:
        # Empty repo_root so the filename scan matches nothing -- isolate the
        # path/token logic.
        self._tmp = tempfile.TemporaryDirectory()
        self.repo_root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _work(self, prompt: str) -> bool:
        return hook.is_sycl_kernel_work(prompt, self.repo_root)

    def test_cargo_features_flag_not_kernel_work(self) -> None:
        self.assertFalse(self._work(
            "Run cargo build -p laiath-api --features sycl,http and add a [mem] log line"))

    def test_cfg_feature_attr_not_kernel_work(self) -> None:
        self.assertFalse(self._work(
            'Add #[cfg(all(feature = "sycl", feature = "http"))] around the new fn'))

    def test_cargo_toml_features_array_not_kernel_work(self) -> None:
        self.assertFalse(self._work('features = ["sycl", "http"] in Cargo.toml'))

    def test_cargo_test_features_flag_not_kernel_work(self) -> None:
        self.assertFalse(self._work("cargo test -p laiath-api --features sycl,http"))


class CrossRepoFalsePositiveTests(unittest.TestCase):
    """The bug this fix targets: a task explicitly scoped to a DIFFERENT repo
    (stated via "Repo: <path>") that merely discusses SYCL as a build-toolchain
    dependency (not kernel design/impl) must NOT be read as kernel work. Real
    repro: a CI-tooling-repo `check` dispatch describing a Dockerfile's oneAPI/
    icpx/ocloc packaging tripped the bare `sycl` token check."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo_root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _work(self, prompt: str) -> bool:
        return hook.is_sycl_kernel_work(prompt, self.repo_root)

    def test_other_repo_sycl_toolchain_prose_not_kernel_work(self) -> None:
        self.assertFalse(self._work(
            "Repo: C:\\work\\ci-tooling. Review docker/Dockerfile.harness-b70: "
            "confirm it keeps intel-ocloc+patchelf (needed for SYCL AOT compile) while "
            "the oneAPI compiler package (icpx/dpcpp) does NOT bundle ocloc -- that's "
            "the separate Intel GPU compute-runtime (NEO/IGC) stack. No SYCL/ESIMD "
            "kernel source is designed, implemented, or touched here."))

    def test_other_repo_unix_path_also_exempts_bare_token(self) -> None:
        self.assertFalse(self._work(
            "Repo: /home/user/ci-tooling. Add sycl AOT device-link tooling to the "
            "build image."))

    def test_other_repo_but_real_kernel_path_still_blocks(self) -> None:
        # Path/filename signals are NOT suppressed by the other-repo exemption --
        # a stated-elsewhere repo can't launder an actual kernel edit.
        self.assertTrue(self._work(
            "Repo: C:\\work\\ci-tooling. Also patch "
            "laiath/crates/laiath-kernels/sycl/attention.cpp while you're at it."))

    def test_same_repo_sycl_token_still_blocks(self) -> None:
        # No "Repo:" hint at all (or one pointing at this repo) -- bare token
        # detection is unaffected by this fix.
        self.assertTrue(self._work("Design the ESIMD kernel for softmax"))

    def test_repo_hint_matching_this_repo_still_blocks(self) -> None:
        self.assertTrue(self._work(
            f"Repo: {self.repo_root}. Design the ESIMD kernel for softmax"))


class GenuineKernelWorkStillBlocksTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo_root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _work(self, prompt: str) -> bool:
        return hook.is_sycl_kernel_work(prompt, self.repo_root)

    def test_kernel_source_path_blocks(self) -> None:
        self.assertTrue(self._work(
            "Edit laiath/crates/laiath-kernels/sycl/attention.cpp to fix tiling"))

    def test_esimd_token_denies(self) -> None:
        self.assertTrue(self._work("Rewrite the ESIMD GEMM microkernel tiling"))

    def test_bare_sycl_prose_allows(self) -> None:
        # R6f: bare `sycl` in prose is no longer a kernel signal on its own
        self.assertFalse(self._work("Design the SYCL kernel for softmax"))
        self.assertFalse(self._work("V03 (HTTP handlers; needs sycl,http features per testset)"))

    def test_feature_flag_plus_real_path_still_blocks(self) -> None:
        # scrubbing the flag must not hide a genuine kernel path in the same prompt
        self.assertTrue(self._work(
            "build with --features sycl,http then edit "
            "laiath/crates/laiath-kernels/sycl/gemm.cpp"))

    def test_scrub_spans_do_not_swallow_a_nested_path(self) -> None:
        # The feature-flag scrub is tightened to real feature syntax, so a kernel
        # path that (contrived) sits inside cfg(...) / features=[...] is NOT eaten.
        self.assertTrue(self._work(
            "cfg(edit laiath/crates/laiath-kernels/sycl/x.cpp)"))
        self.assertTrue(self._work(
            "features = [edit laiath/crates/laiath-kernels/sycl/x.cpp]"))


class NegatedMentionFalsePositiveTests(unittest.TestCase):
    """The bug this fix targets: a NEGATED sycl/esimd prose mention (e.g.
    "non-sycl", "no SYCL/.sycl/.cpp kernel source") must NOT be read as kernel
    work, while path/filename signals and genuine (non-negated) tokens still
    deny (harness-test #1490 WP2b false-positive deny)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo_root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _work(self, prompt: str) -> bool:
        return hook.is_sycl_kernel_work(prompt, self.repo_root)

    def test_wp2b_prompt_allowed(self) -> None:
        # Verbatim denied dispatch prompt from the 1490 transcript
        # (toolu_01CFe12ikt1unZVEHeQ5tZv4), saved at
        # C:/Users/user/AppData/Local/Temp/hs/denied_toolu_01CFe12ikt1unZVEHeQ5tZv4.txt.
        prompt = (
            "Fix the workspace build for issue #1490's WP2b (subtask t5, parent t2, "
            "LAIATH_SUBTASKS_FILE ledger). Repo root is /work/laiath, cargo workspace "
            "is at /work/laiath/laiath (run cargo from there).\n\n"
            "Background: WP2a (already committed) added "
            "`PrefixEntry.kv_host_id: Option<HostId>` and a new "
            "`PinOutcome::ModeConflict { existing: PinMode }` enum variant to "
            "`laiath/crates/laiath-cache/src/radix.rs`. It updated laiath-cache's own "
            "tests but the rest of the workspace now fails to build:\n"
            "- `cargo build --workspace` (run from /work/laiath/laiath) fails with "
            "exactly one error: `laiath-engine/src/cache_session_verbs.rs:516` — a "
            "`match rt.pin_with_ttl(path, effective_ttl)` on `PinOutcome` is "
            "non-exhaustive because it doesn't handle `PinOutcome::ModeConflict`.\n"
            "- Additionally, per the design in "
            "<task>/plan.md §8 (work package "
            "WP2b row), any `PrefixEntry { .. }` struct literal elsewhere in the "
            "workspace (outside laiath-cache, which WP2a already handled) needs a "
            "`kv_host_id: None` field added wherever it doesn't compile. Candidate "
            "locations per the plan: `laiath-bench/src/int4_pure.rs`, "
            "`laiath-engine/src/state.rs` (check around lines 7612, 9699, 10430, "
            "17515 — the file may have shifted, use the compiler errors to find "
            "them), `laiath-engine/src/cache_session_verbs.rs` tests, and "
            "`laiath-engine-base/tests/*.rs`.\n\n"
            "Your task:\n"
            "1. Run `cargo build --workspace` from /work/laiath/laiath and fix every "
            "resulting compile error. For the `PinOutcome::ModeConflict` "
            "non-exhaustive match at `cache_session_verbs.rs:516`: this is a "
            "STOPGAP ONLY — add a match arm that treats `ModeConflict` the same way "
            "the existing code treats a rejection/failure to pin (look at what the "
            "surrounding match arms do for e.g. `PinOutcome::NotResident` or similar "
            "rejection outcomes, and mirror that — do NOT implement real pin-mode "
            "threading, ABI, or HTTP changes; that is a separately-dispatched work "
            "package (WP5) that will replace this stopgap with a proper "
            "implementation). Add a `// TODO(WP5)` comment on the stopgap arm "
            "noting it will be replaced.\n"
            "2. For every other compile error caused by the new `kv_host_id` field "
            "on `PrefixEntry`, add `kv_host_id: None,` to the struct literal — "
            "mechanical only, no other change to that code.\n"
            "3. Do NOT touch anything in `laiath-cache/` (already done by WP2a) or "
            "make any design decision — if you hit a compile error that ISN'T "
            "explained by \"missing kv_host_id field\" or \"non-exhaustive match on "
            "the new PinOutcome variant\", STOP and report it rather than "
            "improvising a fix (it may indicate a real design gap that needs the "
            "plan agent, not a mechanical patch).\n"
            "4. Once `cargo build --workspace` is clean, run `cargo test -p "
            "laiath-bench -p laiath-engine -p laiath-engine-base --lib` (and any "
            "other non-sycl, non-GPU test targets in the touched crates) twice and "
            "confirm identical pass results (GPU-gated tests will report `ok`/skip "
            "without `LAIATH_TEST_GPU=1` — that's expected, don't set that env "
            "var).\n\n"
            "You do not have git commit access. Report back: exact list of "
            "files/lines changed, and the final `cargo build --workspace` + test "
            "summary."
        )
        self.assertFalse(self._work(prompt))

    def test_negated_phrasings_allowed(self) -> None:
        # The three verbatim negations from the plan's Correction 2 (used as the
        # `[kernel-routing:override]` marker's justification text on 4 later
        # 1490 dispatches).
        self.assertFalse(self._work(
            "Python harness hook edit only; no SYCL/.sycl/.cpp kernel source "
            "is authored here."))
        self.assertFalse(self._work(
            "No .sycl/.cpp kernel source is authored; this is a Rust-only change."))
        self.assertFalse(self._work(
            "This dispatch does not touch any .sycl/.cpp kernel source."))

    def test_negation_scrub_keeps_path_and_positive_token(self) -> None:
        # A negation phrase earlier in the prompt must not launder a genuine
        # path/token mention later in the same prompt.
        self.assertTrue(self._work(
            "no SYCL changes; edit laiath/crates/laiath-kernels/sycl/attention.cpp"))
        self.assertTrue(self._work(
            "write a new ESIMD kernel; there is no SYCL kernel for gelu yet"))

    def test_this_dispatchs_own_prompt_allowed(self) -> None:
        # Regression case: this exact task's own dispatch prompt (minus the
        # override marker) was denied by the pre-fix gate.
        prompt = (
            "Implement WP-C (fix F6) ... `.claude/hooks/kernel-routing-gate.py` "
            "ignores negated sycl/esimd mentions (e.g. \"non-sycl\", \"no "
            "SYCL/.sycl/.cpp kernel source\") while path/filename signals and "
            "positive tokens still deny"
        )
        self.assertFalse(self._work(prompt))


class MainDispatchTests(unittest.TestCase):
    """End-to-end: only implement/check are gated, and only on real kernel work."""

    def _run(self, tool_input: dict, cwd: str | None = None) -> tuple[int, str]:
        payload = {"tool_name": "Agent", "tool_input": tool_input,
                   "cwd": cwd or tempfile.gettempdir()}
        buf = io.StringIO()
        old_stdin = sys.stdin
        sys.stdin = io.StringIO(json.dumps(payload))
        code = 0
        try:
            with redirect_stdout(buf):
                try:
                    hook.main()
                except SystemExit as e:
                    code = e.code or 0
        finally:
            sys.stdin = old_stdin
        return code, buf.getvalue()

    def test_feature_flag_dispatch_to_implement_allowed(self) -> None:
        _code, out = self._run({
            "subagent_type": "implement",
            "prompt": "Add a [mem] log; build with --features sycl,http"})
        self.assertEqual(out.strip(), "", "feature-flag prompt must NOT be denied")

    def test_kernel_path_dispatch_to_implement_denied(self) -> None:
        _code, out = self._run({
            "subagent_type": "implement",
            "prompt": "Edit laiath/crates/laiath-kernels/sycl/attention.cpp"})
        self.assertTrue(out.strip(), "kernel-path prompt must be denied")
        decision = json.loads(out)["hookSpecificOutput"]["permissionDecision"]
        self.assertEqual(decision, "deny")

    def test_override_marker_allows_kernel_path(self) -> None:
        _code, out = self._run({
            "subagent_type": "implement",
            "prompt": ("Edit laiath/crates/laiath-kernels/sycl/attention.cpp "
                       + hook.OVERRIDE_MARKER)})
        self.assertEqual(out.strip(), "", "override marker must allow through")

    def test_debug_agent_not_gated(self) -> None:
        _code, out = self._run({
            "subagent_type": "debug",
            "prompt": "Edit laiath/crates/laiath-kernels/sycl/attention.cpp"})
        self.assertEqual(out.strip(), "", "debug is never gated")

    def test_pr_review_check_mode_allowed(self) -> None:
        body = "Review laiath/crates/laiath-kernels/sycl/attention.cpp diff."
        pr = "CHECK-MODE: pr-review abc123\n" + body
        def deny(out: str) -> bool:
            return json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"

        def repo(task_type: str | None, current: bool = True) -> tempfile.TemporaryDirectory:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            os.makedirs(os.path.join(tmp.name, ".git"))
            tdir = os.path.join(tmp.name, ".laiath", "tasks", "t")
            os.makedirs(tdir)
            if task_type is not None:
                with open(os.path.join(tdir, "task.json"), "w", encoding="utf-8") as f:
                    json.dump({"meta": {"task_type": task_type}}, f)
            if current:
                with open(os.path.join(tmp.name, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
                    f.write(".laiath/tasks/t")
            return tmp

        pr_repo = repo("pr-review")
        _code, out = self._run({"subagent_type": "check", "prompt": pr}, cwd=pr_repo.name)
        self.assertEqual(out.strip(), "", "pr-review check on a pr-review task must pass")
        # negative controls: same prompt, other task type / no current task / unreadable task.json
        for label, tmp in (("feature-enable", repo("feature-enable")),
                           ("no current-task", repo("pr-review", current=False)),
                           ("no task.json", repo(None))):
            _code, out = self._run({"subagent_type": "check", "prompt": pr}, cwd=tmp.name)
            self.assertTrue(out.strip() and deny(out), f"{label}: exemption must not apply")
        # positive control: implement with the same prompt, and check without the line
        _code, out = self._run({"subagent_type": "implement", "prompt": pr}, cwd=pr_repo.name)
        self.assertTrue(deny(out))
        _code, out = self._run({"subagent_type": "check", "prompt": body}, cwd=pr_repo.name)
        self.assertTrue(deny(out))


class BuiltinAgentDenyTests(MainDispatchTests):
    """A: built-in Claude Code agent types (and a missing/empty subagent_type)
    are always denied, regardless of prompt content -- #38 forensics: all 5
    general-purpose agents dispatched with no subagent_type at all."""

    def test_each_builtin_agent_denied(self) -> None:
        for builtin in sorted(hook.BUILTIN_AGENTS):
            with self.subTest(builtin=builtin):
                _code, out = self._run({
                    "subagent_type": builtin,
                    "prompt": "do something unrelated to kernels"})
                self.assertTrue(out.strip(), f"{builtin} must be denied")
                decision = json.loads(out)["hookSpecificOutput"]["permissionDecision"]
                self.assertEqual(decision, "deny")

    def test_missing_subagent_type_denied(self) -> None:
        _code, out = self._run({"prompt": "do something"})
        self.assertTrue(out.strip(), "missing subagent_type must be denied")
        decision = json.loads(out)["hookSpecificOutput"]["permissionDecision"]
        self.assertEqual(decision, "deny")

    def test_empty_subagent_type_denied(self) -> None:
        _code, out = self._run({"subagent_type": "", "prompt": "do something"})
        decision = json.loads(out)["hookSpecificOutput"]["permissionDecision"]
        self.assertEqual(decision, "deny")

    def test_whitespace_subagent_type_denied(self) -> None:
        _code, out = self._run({"subagent_type": "  ", "prompt": "do something"})
        decision = json.loads(out)["hookSpecificOutput"]["permissionDecision"]
        self.assertEqual(decision, "deny")

    def test_task_tool_name_with_general_purpose_denied(self) -> None:
        payload = {"tool_name": "Task",
                   "tool_input": {"subagent_type": "general-purpose", "prompt": "x"},
                   "cwd": tempfile.gettempdir()}
        buf = io.StringIO()
        old_stdin = sys.stdin
        sys.stdin = io.StringIO(json.dumps(payload))
        try:
            with redirect_stdout(buf):
                try:
                    hook.main()
                except SystemExit:
                    pass
        finally:
            sys.stdin = old_stdin
        out = buf.getvalue()
        decision = json.loads(out)["hookSpecificOutput"]["permissionDecision"]
        self.assertEqual(decision, "deny")

    def test_deny_reason_lists_repo_agents(self) -> None:
        _code, out = self._run({"subagent_type": "general-purpose", "prompt": "x"})
        parsed = json.loads(out)
        hso = parsed["hookSpecificOutput"]
        # the repo-agent list is in the reason Claude reads, not in the user notice
        self.assertIn("implement", hso["permissionDecisionReason"])
        self.assertIn("kernel-design-impl", hso["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: kernel-routing-gate.py dropped its user-only
        # systemMessage; failure was KeyError 'systemMessage'; verdict: TEST-WRONG (pinned the removed notice);
        # evidence: SID-009 M3; action: test edited (the agent text is asserted above).
        self.assertNotIn("systemMessage", parsed)
        self.assertNotIn("additionalContext", hso)

    def test_kernel_route_deny_carries_full_recovery(self) -> None:
        _code, out = self._run({
            "subagent_type": "implement",
            "prompt": "Implement the new SYCL ESIMD kernel in laiath-kernels/sycl"})
        parsed = json.loads(out)
        hso = parsed["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        reason = hso["permissionDecisionReason"]
        lines = reason.split("\n")
        # hook message contract: verdict with reason id on line 1, NEXT on line 2, STOP present, first message <= 1300 B
        self.assertTrue(lines[0].startswith("kernel-routing-gate: denied (kernel-route) "), lines[0])
        self.assertTrue(lines[1].startswith("NEXT: re-dispatch"), lines[1])
        self.assertTrue(any(x.startswith("STOP:") for x in lines))
        self.assertLessEqual(len(reason.encode()), 1300)
        self.assertIn("kernel-design-impl", reason)
        # HOOK-CHANGE-TRIAGE hook-message-contract: kernel-routing-gate.py dropped its user-only
        # systemMessage; failure was KeyError 'systemMessage'; verdict: TEST-WRONG (pinned the removed notice);
        # evidence: SID-009 M3; action: test edited (the agent text is asserted above).
        self.assertNotIn("systemMessage", parsed)
        self.assertNotIn("additionalContext", hso)

    def test_plan_lowercase_non_kernel_prompt_allowed(self) -> None:
        _code, out = self._run({
            "subagent_type": "plan",
            "prompt": "write a plan for the harness fix"})
        self.assertEqual(out.strip(), "", "repo's own lowercase plan agent must not be denied")

    def test_research_allowed(self) -> None:
        _code, out = self._run({
            "subagent_type": "research",
            "prompt": "research the existing behaviour"})
        self.assertEqual(out.strip(), "", "research must not be denied")




class NewTest7ReplayTests(unittest.TestCase):
    def test_wp8_prompt_replay_allows(self) -> None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "newtest7", "WP8_prompt.md")
        with open(p, encoding="utf-8") as f:
            prompt = f.read().replace("[kernel-routing:override]", "")
        self.assertFalse(hook.is_sycl_kernel_work(prompt, tempfile.gettempdir()))

    def test_path_denies(self) -> None:
        self.assertTrue(hook.is_sycl_kernel_work("fix laiath-kernels/sycl/x.cpp", tempfile.gettempdir()))


if __name__ == "__main__":
    unittest.main()
