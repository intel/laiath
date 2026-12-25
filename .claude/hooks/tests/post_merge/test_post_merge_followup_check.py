#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for post-merge-followup-check.py.

Run with either:
    python -m unittest .claude/hooks/test_post_merge_followup_check.py -v
    python -m pytest .claude/hooks/test_post_merge_followup_check.py -v

No external dependencies — stdlib only.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, _scratch_repo  # noqa: E402

MODULE_PATH = os.path.join(HOOKS_DIR, "post-merge-followup-check.py")


def _load_module():
    """Import the hook module by path (hyphenated filename is not importable
    as a package name)."""
    spec = importlib.util.spec_from_file_location("post_merge_followup_check", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hook = _load_module()


class ExtractCommitMessageTests(unittest.TestCase):
    def test_extracts_double_quoted_m_arg(self) -> None:
        msg = hook.extract_commit_message({"command": 'git commit -m "hello world"'})
        self.assertEqual(msg, "hello world")

    def test_extracts_single_quoted_m_arg(self) -> None:
        msg = hook.extract_commit_message({"command": "git commit -m 'hello world'"})
        self.assertEqual(msg, "hello world")

    def test_joins_multiple_m_flags(self) -> None:
        msg = hook.extract_commit_message({"command": 'git commit -m "title" -m "body"'})
        self.assertIn("title", msg)
        self.assertIn("body", msg)

    def test_non_git_commit_returns_none(self) -> None:
        self.assertIsNone(hook.extract_commit_message({"command": "ls -la"}))
        self.assertIsNone(hook.extract_commit_message({"command": "git push origin main"}))
        self.assertIsNone(hook.extract_commit_message({"command": "git status"}))

    def test_commit_without_m_flag_returns_none(self) -> None:
        self.assertIsNone(hook.extract_commit_message({"command": "git commit --amend"}))

    def test_invalid_input_returns_none(self) -> None:
        self.assertIsNone(hook.extract_commit_message({}))
        self.assertIsNone(hook.extract_commit_message({"command": None}))  # type: ignore[arg-type]
        self.assertIsNone(hook.extract_commit_message("not a dict"))  # type: ignore[arg-type]


class ScanForDeferredMarkersTests(unittest.TestCase):
    def test_commit_with_deviation_and_issue_ref_passes(self) -> None:
        msg = "feat: add X\n\nDeviation #1 - tracked in #80"
        self.assertEqual(hook.scan_for_deferred_markers(msg), [])

    def test_commit_with_deviation_no_issue_ref_blocks(self) -> None:
        msg = "feat: add X\n\nDeviation: skipped validator step entirely"
        results = hook.scan_for_deferred_markers(msg)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].marker, "Deviation")

    def test_commit_with_todo_and_issue_ref_passes(self) -> None:
        msg = "chore: cleanup\n\nTODO: refactor this helper — see #42"
        self.assertEqual(hook.scan_for_deferred_markers(msg), [])

    def test_commit_with_todo_no_issue_ref_blocks(self) -> None:
        msg = "chore: cleanup\n\nTODO: refactor this helper next sprint"
        results = hook.scan_for_deferred_markers(msg)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].marker, "TODO")

    def test_todo_with_inline_issue_form_passes(self) -> None:
        # TODO(#NN) is itself a tracker reference.
        msg = "chore: cleanup\n\nTODO(#81): rewrite perf_e2e_test.rs"
        self.assertEqual(hook.scan_for_deferred_markers(msg), [])

    def test_followup_variants(self) -> None:
        for variant in ("Follow-up", "followup", "Follow up"):
            with self.subTest(variant=variant):
                # No ref -> blocks.
                blocked = hook.scan_for_deferred_markers(f"feat: x\n\n{variant}: do thing later")
                self.assertEqual(len(blocked), 1)
                # Ref nearby -> passes.
                passed = hook.scan_for_deferred_markers(f"feat: x\n\n{variant}: do thing, see #55")
                self.assertEqual(passed, [])

    def test_deferred_variant(self) -> None:
        blocked = hook.scan_for_deferred_markers("feat: x\n\nDeferred the perf gate for now")
        self.assertEqual(len(blocked), 1)
        passed = hook.scan_for_deferred_markers(
            "feat: x\n\nDeferred the perf gate (see #55)"
        )
        self.assertEqual(passed, [])

    def test_issue_ref_passes(self) -> None:
        msg = "feat: x\n\nDeviation: relaxed bound — see #70 for ADR"
        self.assertEqual(hook.scan_for_deferred_markers(msg), [])

    def test_knowledge_article_ref_no_longer_accepted(self) -> None:
        # The K-NNN knowledge-article ID scheme is retired (issue #1177); a
        # bare K-NNN reference can never resolve to a real doc again, so it
        # must no longer satisfy the tracker-reference check.
        msg = "feat: x\n\nDeviation: relaxed bound — see K-070 for ADR"
        self.assertEqual(len(hook.scan_for_deferred_markers(msg)), 1)

    def test_empty_commit_message_passes(self) -> None:
        self.assertEqual(hook.scan_for_deferred_markers(""), [])
        self.assertEqual(hook.scan_for_deferred_markers("just a subject"), [])

    def test_multiple_markers_some_referenced_blocks(self) -> None:
        # Space markers > CONTEXT_WINDOW (80 chars) apart so adjacent
        # tracker refs don't bleed into unreferenced markers.
        pad = "-" * 90
        msg = (
            "feat: big change\n\n"
            f"Deviation #1: handled, see #80 for details\n{pad}\n"
            # Follow-up below has no tracker within 80 chars either side.
            f"Follow-up: rewrite the perf regression detector later\n{pad}\n"
            f"TODO(#82): extract cache layer\n{pad}\n"
            # Deferred below has no tracker within 80 chars either side.
            f"Deferred: the durability test, no ref here\n"
        )
        results = hook.scan_for_deferred_markers(msg)
        markers = sorted(m.marker for m in results)
        self.assertEqual(markers, ["Deferred", "Follow-up"])

    def test_marker_does_not_match_substring(self) -> None:
        # "following" should NOT match \bfollow[- ]?up\b.
        msg = "feat: x\n\nThe following lines add fixes."
        self.assertEqual(hook.scan_for_deferred_markers(msg), [])
        # "deviations" does match \bdeviation\b (stem of the same word).
        # But "deviated" should not match the literal "deviation" word.
        # Here we just confirm no false alarm on unrelated words.
        msg2 = "feat: x\n\nWe defended the invariant."
        self.assertEqual(hook.scan_for_deferred_markers(msg2), [])

    def test_case_insensitive_match(self) -> None:
        msg = "feat: x\n\nDEVIATION: caps lock detected"
        self.assertEqual(len(hook.scan_for_deferred_markers(msg)), 1)

    def test_context_line_captured(self) -> None:
        msg = "feat: x\n\nline 1\nDeviation without ref on line 4\nline 5"
        results = hook.scan_for_deferred_markers(msg)
        self.assertEqual(len(results), 1)
        self.assertIn("Deviation", results[0].context)
        self.assertEqual(results[0].line_no, 4)


class MainIntegrationTests(unittest.TestCase):
    """Drive main() via stdin JSON, assert pass/block behavior."""

    def setUp(self) -> None:
        # Tests don't run inside a staged-diff repo; bypass the gate.
        self._prev_env = os.environ.get("LAIATH_HOOK_SKIP_STAGED_CHECK")
        os.environ["LAIATH_HOOK_SKIP_STAGED_CHECK"] = "1"
        # Scratch repo root: payload cwd, so the override log lands here and
        # never in the live checkout's .claude/hook-overrides.log.
        self._root = _scratch_repo()
        self.addCleanup(shutil.rmtree, self._root, True)

    def tearDown(self) -> None:
        if self._prev_env is None:
            os.environ.pop("LAIATH_HOOK_SKIP_STAGED_CHECK", None)
        else:
            os.environ["LAIATH_HOOK_SKIP_STAGED_CHECK"] = self._prev_env

    def _run_main(self, payload: dict) -> tuple[str, int]:
        """Invoke hook.main() with `payload` on stdin. Return (stdout, exit_code)."""
        payload = dict(payload)
        payload.setdefault("cwd", self._root)
        old_stdin = sys.stdin
        sys.stdin = io.StringIO(json.dumps(payload))
        buf = io.StringIO()
        exit_code = 0
        try:
            with redirect_stdout(buf):
                try:
                    hook.main()
                except SystemExit as e:
                    exit_code = int(e.code or 0)
        finally:
            sys.stdin = old_stdin
        return buf.getvalue(), exit_code

    def test_non_git_bash_command_skips(self) -> None:
        out, _ = self._run_main({
            "tool_name": "Bash",
            "tool_input": {"command": "ls -la"},
        })
        self.assertEqual(out, "")

    def test_non_bash_tool_skips(self) -> None:
        out, _ = self._run_main({
            "tool_name": "Write",
            "tool_input": {"command": "git commit -m 'Deviation without ref'"},
        })
        self.assertEqual(out, "")

    def test_commit_with_ref_passes_silently(self) -> None:
        out, _ = self._run_main({
            "tool_name": "Bash",
            "tool_input": {"command": 'git commit -m "feat: add X\n\nDeviation: see #80"'},
        })
        # Silent pass: no output on success.
        self.assertEqual(out, "")

    def test_commit_without_ref_blocks(self) -> None:
        out, _ = self._run_main({
            "tool_name": "Bash",
            "tool_input": {"command": 'git commit -m "feat: add X\n\nDeviation: skipped the validator"'},
        })
        self.assertTrue(out.strip(), "expected JSON block output, got empty string")
        parsed = json.loads(out)
        hso = parsed["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertEqual(hso["permissionDecision"], "deny")
        # the fix instructions are in the reason Claude reads; the user notice is short
        self.assertIn("tracker", hso["permissionDecisionReason"].lower())
        self.assertNotIn("tracker", parsed["systemMessage"].lower())
        self.assertLess(len(parsed["systemMessage"]), 200)

    def test_override_bypasses_check(self) -> None:
        out, _ = self._run_main({
            "tool_name": "Bash",
            "tool_input": {"command": 'git commit -m "Deviation bypass\n\noverride: no-tracker-check"'},
        })
        # Override → silent pass.
        self.assertEqual(out, "")
        # The override row went to the scratch root's log, not the live one.
        log_path = os.path.join(self._root, ".claude", "hook-overrides.log")
        self.assertTrue(os.path.isfile(log_path), log_path)
        with open(log_path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        self.assertEqual(len(lines), 1, lines)
        self.assertTrue(lines[0].endswith("\toverride: no-tracker-check"), lines[0])
        self.assertEqual(len(lines[0].split("\t")), 3, lines[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
