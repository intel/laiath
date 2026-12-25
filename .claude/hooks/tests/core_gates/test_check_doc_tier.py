#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
check-doc-tier.py: repo-relative docs/ prefix matching and warning action text.

Run with:
    python3 .claude/hooks/tests/core_gates/test_check_doc_tier.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_check_doc_tier.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import load_hook, run_main  # noqa: E402


class CheckDocTierPrefixTests(unittest.TestCase):
    """hook_main gates on repo-relative docs/ prefix and gives actionable warnings."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = load_hook("check-doc-tier.py")

    def _invoke(self, payload: dict, env: dict | None = None):
        with mock.patch.object(sys, "argv", ["check-doc-tier.py"]):
            return run_main(self.mod, payload, env=env)

    def test_doc_tier_prefix_not_substring(self) -> None:
        """`.laiath/docs/design/x.md` is silent; untyped `docs/` files match by prefix."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Substring `.laiath/docs/design/x.md` must stay silent and untouched
            # (both relative to cwd and absolute under CLAUDE_PROJECT_DIR or outside).
            laiath_doc = Path(tmp) / ".laiath" / "docs" / "design" / "x.md"
            laiath_doc.parent.mkdir(parents=True)
            original = "# Design note\n\nBody.\n"
            laiath_doc.write_text(original, encoding="utf-8")

            with self.subTest(case="absolute_.laiath_docs_silent"):
                code, out = self._invoke(
                    {"hook_event_name": "PostToolUse", "tool_name": "Write",
                     "tool_input": {"file_path": str(laiath_doc)}},
                    env={"CLAUDE_PROJECT_DIR": tmp},
                )
                self.assertEqual(code, 0)
                self.assertIsNone(out)
                self.assertEqual(laiath_doc.read_text(encoding="utf-8"), original)

            with self.subTest(case="outside_roots_.laiath_docs_silent"):
                code, out = self._invoke(
                    {"hook_event_name": "PostToolUse", "tool_name": "Write",
                     "tool_input": {"file_path": str(laiath_doc)}},
                )
                self.assertEqual(code, 0)
                self.assertIsNone(out)
                self.assertEqual(laiath_doc.read_text(encoding="utf-8"), original)

            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                with self.subTest(case="relative_.laiath_docs_silent"):
                    code, out = self._invoke(
                        {"hook_event_name": "PostToolUse", "tool_name": "Edit",
                         "tool_input": {"file_path": ".laiath/docs/design/x.md"}},
                    )
                    self.assertEqual(code, 0)
                    self.assertIsNone(out)
                    self.assertEqual(laiath_doc.read_text(encoding="utf-8"), original)
            finally:
                os.chdir(old_cwd)

            # 2. `docs/harness/x.md` matches the `docs/` prefix and DIRECTORY_RULES.
            harness_doc = Path(tmp) / "docs" / "harness" / "x.md"
            harness_doc.parent.mkdir(parents=True)
            harness_doc.write_text("# Harness doc\n", encoding="utf-8")
            with self.subTest(case="docs_harness_auto_classified"):
                code, out = self._invoke(
                    {"hook_event_name": "PostToolUse", "tool_name": "Write",
                     "tool_input": {"file_path": str(harness_doc)}},
                    env={"CLAUDE_PROJECT_DIR": tmp},
                )
                self.assertEqual(code, 0)
                # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. SID-009 M3/M4: an auto-classify is a silent pass
                # (telemetry note only); the systemMessage "auto-wrote" was dropped.
                # Evidence: check-doc-tier.py auto-classified branch (record_note only).
                self.assertIsNone(out)
                self.assertIn("type: reference", harness_doc.read_text(encoding="utf-8"))

            # 3. Untyped `docs/misc/x.md` (unmatched rule) warns with exact action, no CI claim.
            unmatched_doc = Path(tmp) / "docs" / "misc" / "x.md"
            unmatched_doc.parent.mkdir(parents=True)
            unmatched_doc.write_text("# Unmatched\n", encoding="utf-8")
            with self.subTest(case="docs_misc_untyped_warns_with_action"):
                code, out = self._invoke(
                    {"hook_event_name": "PostToolUse", "tool_name": "Edit",
                     "tool_input": {"file_path": str(unmatched_doc)}},
                    env={"CLAUDE_PROJECT_DIR": tmp},
                )
                self.assertEqual(code, 0)
                self.assertIsNotNone(out)
                # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. SID-009 M1/M3: the warning is a verdict line plus
                # one NEXT in additionalContext only (no systemMessage, no scope_tag essay).
                # Evidence: check-doc-tier.py no-rule branch.
                self.assertNotIn("systemMessage", out)
                msg = out["hookSpecificOutput"]["additionalContext"]
                self.assertIn("check-doc-tier: warned (no-tier-rule)", msg)
                self.assertNotIn("CI gate", msg)
                self.assertNotIn("PR-merge", msg)
                self.assertIn("NEXT: add frontmatter `type:", msg)
                self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "PostToolUse")

    def test_playbooks_dir_is_classified_silently_unknown_dir_warns(self) -> None:
        """`docs/playbooks/x.md` is already-classified (no warning, no block written); `docs/unknown-dir/x.md` still warns."""
        with tempfile.TemporaryDirectory() as tmp:
            playbook = Path(tmp) / "docs" / "playbooks" / "x.md"
            playbook.parent.mkdir(parents=True)
            original = "# Playbook\n\nNo frontmatter by design.\n"
            playbook.write_text(original, encoding="utf-8")
            unknown = Path(tmp) / "docs" / "unknown-dir" / "x.md"
            unknown.parent.mkdir(parents=True)
            unknown.write_text(original, encoding="utf-8")
            env = {"CLAUDE_PROJECT_DIR": tmp}

            with self.subTest(case="playbooks_classification"):
                # HOOK-CHANGE-TRIAGE 2026-11-29: check-doc-tier.py docs/playbooks/ is an already-classified pass;
                # failure was "none (new coverage)"; verdict: ADDED;
                # evidence: docs/playbooks/hook-script-playbook.md:28; action: test edited.
                with mock.patch.dict(os.environ, env):
                    result = self.mod.classify_and_apply(playbook, write=True)
                self.assertEqual(result["status"], "already-classified")
                self.assertNotEqual(result["status"], "no-rule-matched")
                self.assertEqual(playbook.read_text(encoding="utf-8"), original)

            with self.subTest(case="playbooks_hook_silent"):
                code, out = self._invoke(
                    {"hook_event_name": "PostToolUse", "tool_name": "Edit",
                     "tool_input": {"file_path": str(playbook)}},
                    env=env,
                )
                # HOOK-CHANGE-TRIAGE 2026-11-29: check-doc-tier.py: a docs/playbooks/ edit emits no output and leaves the file unchanged;
                # failure was "none (new coverage)"; verdict: ADDED;
                # evidence: docs/playbooks/hook-script-playbook.md:28; action: test added.
                self.assertEqual(code, 0)
                self.assertIsNone(out)
                self.assertEqual(playbook.read_text(encoding="utf-8"), original)

            with self.subTest(case="unknown_dir_positive_control_warns"):
                with mock.patch.dict(os.environ, env):
                    result = self.mod.classify_and_apply(unknown, write=True)
                # HOOK-CHANGE-TRIAGE 2026-11-29: check-doc-tier.py: positive control: docs/unknown-dir/ is still not classified (no-rule-matched);
                # failure was "none (new coverage)"; verdict: ADDED;
                # evidence: docs/playbooks/hook-script-playbook.md:28; action: test added.
                self.assertEqual(result["status"], "no-rule-matched")
                code, out = self._invoke(
                    {"hook_event_name": "PostToolUse", "tool_name": "Edit",
                     "tool_input": {"file_path": str(unknown)}},
                    env=env,
                )
                # HOOK-CHANGE-TRIAGE 2026-11-29: check-doc-tier.py: positive control: the unknown directory still warns no-tier-rule on the hook path;
                # failure was "none (new coverage)"; verdict: ADDED;
                # evidence: docs/playbooks/hook-script-playbook.md:28; action: test added.
                self.assertEqual(code, 0)
                self.assertIsNotNone(out)
                self.assertIn("check-doc-tier: warned (no-tier-rule)",
                              out["hookSpecificOutput"]["additionalContext"])

    def test_non_prefix_and_already_typed_pass_silently(self) -> None:
        """Other substring/prefix-lookalike paths and typed docs pass silently."""
        with tempfile.TemporaryDirectory() as tmp:
            cases = {
                "notes/docs/design/x.md": "# Nested docs\n",
                "docs_extra/x.md": "# Prefix lookalike\n",
                "docs/misc/typed.md": "---\ntype: reference\n---\n# Already typed\n",
            }
            for rel, content in cases.items():
                p = Path(tmp) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
                with self.subTest(rel=rel):
                    code, out = self._invoke(
                        {"hook_event_name": "PostToolUse", "tool_name": "Write",
                         "tool_input": {"file_path": str(p)}},
                        env={"CLAUDE_PROJECT_DIR": tmp},
                    )
                    self.assertEqual(code, 0)
                    self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
