#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for post-test-marker-reminder.py and post-code-review-reminder.py
(plan.md F5 of the harness orchestration-cost task).

Run with either:
    python -m unittest .claude/hooks/tests/test_post_reminder_hooks.py -v
    python -m pytest .claude/hooks/tests/test_post_reminder_hooks.py -v

No external dependencies -- stdlib only.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
import uuid
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER_MODULE_PATH = os.path.join(HERE, "..", "post-test-marker-reminder.py")
REVIEW_MODULE_PATH = os.path.join(HERE, "..", "post-code-review-reminder.py")


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


marker_hook = _load_module("post_test_marker_reminder", MARKER_MODULE_PATH)
review_hook = _load_module("post_code_review_reminder", REVIEW_MODULE_PATH)


def _run_hook(hook_module, payload: dict) -> tuple[str, dict]:
    buf = io.StringIO()
    old_stdin = sys.stdin
    sys.stdin = io.StringIO(json.dumps(payload))
    try:
        with redirect_stdout(buf):
            hook_module.main()
    finally:
        sys.stdin = old_stdin
    out = buf.getvalue().strip()
    return out, (json.loads(out) if out else {})


class MarkerReminderScopeTests(unittest.TestCase):
    """A1: the marker reminder only fires when the edit ADDS a test site."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.rust_file = os.path.join(
            self._tmp.name, "laiath", "crates", "foo", "tests", "bar.rs"
        )
        os.makedirs(os.path.dirname(self.rust_file), exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_file(self, text: str) -> None:
        with open(self.rust_file, "w", encoding="utf-8") as f:
            f.write(text)

    def test_edit_without_new_test_site_emits_nothing(self) -> None:
        # File already has an existing (unmarked) test; this Edit only
        # touches an unrelated line inside it -- must NOT fire.
        existing = (
            "#[test]\n"
            "fn existing_test() {\n"
            "    let x = 1;\n"
            "    assert_eq!(x, 1);\n"
            "}\n"
        )
        self._write_file(existing)
        payload = {
            "tool_name": "Edit",
            "tool_input": {
                "file_path": self.rust_file,
                "old_string": "let x = 1;",
                "new_string": "let x = 2;",
            },
        }
        out, result = _run_hook(marker_hook, payload)
        self.assertEqual(result, {}, f"expected no reminder, got: {out}")

    def test_edit_adding_new_test_site_emits_reminder(self) -> None:
        existing = (
            "#[test]\n"
            "fn existing_test() {\n"
            "    let x = 1;\n"
            "}\n"
            "// anchor\n"
        )
        new_test = (
            "#[test]\n"
            "fn brand_new_test() {\n"
            "    assert!(true);\n"
            "}\n"
        )
        # new_string is only the appended block (real Edit-tool semantics);
        # write the resulting whole file separately so the offender scan
        # (which reads the file from disk post-edit) sees it too.
        self._write_file(existing + new_test)
        payload = {
            "tool_name": "Edit",
            "tool_input": {
                "file_path": self.rust_file,
                "old_string": "// anchor\n",
                "new_string": "// anchor\n" + new_test,
            },
        }
        out, result = _run_hook(marker_hook, payload)
        self.assertIn("hookSpecificOutput", result, f"expected reminder, got: {out}")
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. The pinned "MARKER REMINDER" header was the
        # old banner; the marker reminder now starts "New test sites lack markers".
        # Evidence: post-test-marker-reminder.py msg text.
        self.assertIn(
            "New test sites lack markers",
            result["hookSpecificOutput"]["additionalContext"],
        )

    def test_multiedit_block_adding_test_site_emits_reminder(self) -> None:
        self._write_file("#[test]\nfn brand_new_test() {\n    assert!(true);\n}\n")
        payload = {
            "tool_name": "MultiEdit",
            "tool_input": {
                "file_path": self.rust_file,
                "edits": [
                    {"old_string": "a", "new_string": "b"},
                    {
                        "old_string": "old",
                        "new_string": "#[test]\nfn brand_new_test() {}\n",
                    },
                ],
            },
        }
        out, result = _run_hook(marker_hook, payload)
        self.assertIn("hookSpecificOutput", result, f"expected reminder, got: {out}")


class MarkerReminderFeatureTests(unittest.TestCase):
    """R1-rework-13 (gaps 45b, 49b): the reminder names the legal `feature=` values, read from the vocabulary spec."""

    def test_marker_reminder_names_legal_features(self) -> None:
        spec = os.path.join(HERE, "..", "..", "..", "laiath", "crates", "laiath-test-macros", "docs", "marker-vocabulary-spec.md")
        with open(spec, encoding="utf-8") as f:
            m = re.search(r"\*\*Feature axis\*\*[^(]*\(([^)]*)\)", f.read())
        self.assertIsNotNone(m, "the spec no longer lists the feature axis values")
        want = m.group(1).strip()
        self.assertTrue(want)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "laiath", "crates", "foo", "tests", "bar.rs")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write("#[test]\nfn brand_new_test() {\n    assert!(true);\n}\n")
            payload = {"tool_name": "Write", "tool_input": {"file_path": path, "content": "#[test]\nfn brand_new_test() {}\n"}}
            out, result = _run_hook(marker_hook, payload)
        ctx = result.get("hookSpecificOutput", {}).get("additionalContext", "")
        self.assertIn("feature=", ctx, out)
        self.assertIn(want, ctx, out)

    def test_missing_spec_gives_no_values(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(marker_hook.legal_features(td), "")


class ReviewReminderSilentTests(unittest.TestCase):
    """HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. The dedupe tests pinned a once-per-file pass-path
    reminder; the hook contract removed that notification, so the hook must print nothing.
    Evidence: post-code-review-reminder.py main() emits no output."""

    def test_source_edit_emits_nothing(self) -> None:
        payload = {
            "tool_name": "Edit",
            "tool_input": {"file_path": "laiath/crates/foo/src/bar.rs"},
            "session_id": f"test-session-{uuid.uuid4().hex}",
        }
        out, result = _run_hook(review_hook, payload)
        # HOOK-CHANGE-TRIAGE hook-message-contract: post-code-review-reminder.py no longer prints a reminder on a source edit, so the replaced dedupe class has one silence case left;
        # failure was "KeyError 'hookSpecificOutput' on the first-call reminder the removed dedupe tests expected";  verdict: TEST-WRONG;
        # evidence: SID-009 M4 (a hook with nothing to deny prints nothing) and the class docstring above that names post-code-review-reminder.py main(); action: test edited.
        self.assertEqual(result, {}, f"expected silence, got: {out}")


if __name__ == "__main__":
    unittest.main()
