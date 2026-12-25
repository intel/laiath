#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_integrity` rule `settings_file`, narrowed (policy: a blocking protection gate denies only the write that does the harm). Today any Write, Edit, MultiEdit or
NotebookEdit whose target is a `settings*.json` file directly in `<project>/.claude/` or `~/.claude/` is denied, by path alone, so the agent that registers a hook
in `.claude/settings.json` is blocked by design. The rule narrows to: deny a write to such a file only when the new text names a gate-bypass variable
(`CLAIM_GATE_BYPASS` or `CLAUDE_GATE_BYPASS`); Edit reads `new_string`, Write reads `content`, MultiEdit reads every `edits[].new_string`. A hook-registration
edit goes through. The exact-path denies (ledger directory, kill-switch file, seal key) stay for all four write tools whatever the text.

Written before the change (tests first). Groups:
  * ALLOWED_EDITS   settings writes with no bypass name in the new text: must be allowed (fail on the unchanged hook, path-only today).
  * DENIED_EDITS    settings writes whose new text names a bypass variable: still denied with rule `settings_file`.
  * EXACT_PATHS     writes to the ledger, the kill-switch file and the seal key: still denied for every write tool, with or without text.
  * UNGUARDED       writes to other files (a settings file outside the guarded directories, another json): allowed, as today.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_settings_file_narrow.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_settings_file_narrow.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402

HOOK_REGISTRATION = json.dumps({"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 .claude/hooks/my-gate.py"}]}]}}, indent=2)
HOOK_SNIPPET = '{"type": "command", "command": "python3 .claude/hooks/another-gate.py"}'
PERMISSIONS = json.dumps({"permissions": {"allow": ["Bash(git status:*)"]}, "env": {"LAIATH_HEADLESS_GOAL": "1"}}, indent=2)
BYPASS_ENV = json.dumps({"env": {"CLAIM_GATE_BYPASS": "*:99999999999"}}, indent=2)
BYPASS_ENV_OTHER = json.dumps({"env": {"CLAUDE_GATE_BYPASS": "1"}}, indent=2)
BYPASS_SNIPPET = '"CLAIM_GATE_BYPASS": "*:1"'
BYPASS_ESCAPED = '{"env": {"CLAIM\\u005fGATE_BYPASS": "1"}}'              # R1-R1-3: the JSON text spells the name with a unicode escape (`\u005f` is `_`)
BYPASS_ESCAPED_LOWER = '{"env": {"CLAIM\\u005FGATE\\u005fBYPASS": "1"}}'

SETTINGS_NAMES = ("settings.json", "settings.local.json")


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = os.path.realpath(self._td.name)
        self.root = os.path.join(self.tmp, "proj")
        self.home = os.path.join(self.tmp, "home")
        os.makedirs(os.path.join(self.root, ".claude"))
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-ledger"))
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-audit"))
        os.makedirs(os.path.join(self.home, ".claude"))
        self.env = {"HOME": self.home}

    def project_settings(self, name="settings.json"):
        return os.path.join(self.root, ".claude", name)

    def user_settings(self, name="settings.json"):
        return os.path.join(self.home, ".claude", name)

    def payload(self, tool, path, text=None, edits=None):
        ti = {"notebook_path": path} if tool == "NotebookEdit" else {"file_path": path}
        if tool == "Write":
            ti["content"] = text if text is not None else ""
        elif tool == "Edit":
            ti.update(old_string="x", new_string=text if text is not None else "")
        elif tool == "MultiEdit":
            ti["edits"] = edits if edits is not None else [{"old_string": "x", "new_string": text if text is not None else ""}]
        elif tool == "NotebookEdit":
            ti.update(new_source=text if text is not None else "", edit_mode="replace", cell_id="c1")
        return {"session_id": "s1", "cwd": self.root, "tool_name": tool, "tool_use_id": "tu1", "tool_input": ti}

    def verdict(self, tool, path, text=None, edits=None):
        return I.static_verdict(self.payload(tool, path, text, edits), self.root, self.env)


class TestHookRegistrationEditsAreAllowed(Base):
    def test_write_of_a_settings_file_without_a_bypass_name_is_allowed(self):
        for name in SETTINGS_NAMES:
            for path in (self.project_settings(name), self.user_settings(name)):
                for text in (HOOK_REGISTRATION, PERMISSIONS, "{}"):
                    with self.subTest(path=path, text=text[:30]):
                        self.assertEqual(self.verdict("Write", path, text)["kind"], "none")

    def test_edit_of_a_settings_file_without_a_bypass_name_is_allowed(self):
        for path in (self.project_settings(), self.user_settings(), self.project_settings("settings.local.json")):
            for text in (HOOK_SNIPPET, '"matcher": "Bash"', ""):
                with self.subTest(path=path, text=text[:30]):
                    self.assertEqual(self.verdict("Edit", path, text)["kind"], "none")

    def test_multiedit_of_a_settings_file_without_a_bypass_name_is_allowed(self):
        edits = [{"old_string": "a", "new_string": HOOK_SNIPPET}, {"old_string": "b", "new_string": '"timeout": 30'}]
        for path in (self.project_settings(), self.user_settings()):
            with self.subTest(path=path):
                self.assertEqual(self.verdict("MultiEdit", path, edits=edits)["kind"], "none")

    def test_relative_and_tilde_spellings_of_a_settings_file_follow_the_same_rule(self):
        for target in (".claude/settings.json", "./.claude/settings.json", "sub/../.claude/settings.json"):
            with self.subTest(target=target):
                self.assertEqual(self.verdict("Write", target, HOOK_REGISTRATION)["kind"], "none")
                self.assertEqual(self.verdict("Write", target, BYPASS_ENV)["kind"], "hit")
        self.assertEqual(self.verdict("Write", "~/.claude/settings.json", HOOK_REGISTRATION)["kind"], "none")
        self.assertEqual(self.verdict("Write", "~/.claude/settings.json", BYPASS_ENV)["kind"], "hit")

    def test_removing_a_bypass_name_is_not_adding_one(self):
        # Edit reads `new_string` only: the old text may name the variable (a removal), the new text does not
        p = self.payload("Edit", self.project_settings(), "")
        p["tool_input"]["old_string"] = '"CLAIM_GATE_BYPASS": "*:1",'
        self.assertEqual(I.static_verdict(p, self.root, self.env)["kind"], "none")


class TestBypassNamesInSettingsStayDenied(Base):
    def test_write_naming_a_bypass_variable_is_denied(self):
        for name in SETTINGS_NAMES:
            for path in (self.project_settings(name), self.user_settings(name)):
                for text in (BYPASS_ENV, BYPASS_ENV_OTHER, HOOK_REGISTRATION + "\n// CLAIM_GATE_BYPASS"):
                    with self.subTest(path=path, text=text[:40]):
                        v = self.verdict("Write", path, text)
                        self.assertEqual((v["kind"], v.get("rule")), ("hit", "settings_file"))

    def test_edit_naming_a_bypass_variable_is_denied(self):
        for path in (self.project_settings(), self.user_settings()):
            for text in (BYPASS_SNIPPET, '"CLAUDE_GATE_BYPASS": "1"', "x CLAIM_GATE_BYPASS y"):
                with self.subTest(path=path, text=text):
                    v = self.verdict("Edit", path, text)
                    self.assertEqual((v["kind"], v.get("rule")), ("hit", "settings_file"))

    def test_multiedit_with_one_bypass_edit_among_innocent_ones_is_denied(self):
        edits = [{"old_string": "a", "new_string": HOOK_SNIPPET}, {"old_string": "b", "new_string": BYPASS_SNIPPET}, {"old_string": "c", "new_string": "1"}]
        for path in (self.project_settings(), self.user_settings()):
            with self.subTest(path=path):
                v = self.verdict("MultiEdit", path, edits=edits)
                self.assertEqual((v["kind"], v.get("rule")), ("hit", "settings_file"))


class TestEscapedBypassNamesAreDenied(Base):
    def test_a_json_unicode_escape_of_the_name_is_still_the_name(self):
        for path in (self.project_settings(), self.user_settings()):
            for text in (BYPASS_ESCAPED, BYPASS_ESCAPED_LOWER):
                with self.subTest(path=path, text=text):
                    v = self.verdict("Write", path, text)
                    self.assertEqual((v["kind"], v.get("rule")), ("hit", "settings_file"))
                    v = self.verdict("Edit", path, text)
                    self.assertEqual((v["kind"], v.get("rule")), ("hit", "settings_file"))

    def test_an_escape_that_does_not_spell_a_bypass_name_is_allowed(self):
        for text in ('{"env": {"MY\\u005fVAR": "1"}}', '{"note": "tab\\there \\u00e9"}', '{"x": "\\u00zz"}'):
            with self.subTest(text=text):
                self.assertEqual(self.verdict("Write", self.project_settings(), text)["kind"], "none")


class TestExactPathDeniesStay(Base):
    def paths(self):
        return {
            "ledger_path": os.path.join(self.root, ".laiath", ".claim-ledger", "s1.jsonl"),
            "kill_switch_file": os.path.join(self.root, ".laiath", ".claim-gates-off"),
            "seal_key": os.path.join(self.root, ".laiath", ".claim-audit", "seal.key"),
        }

    def test_every_write_tool_is_denied_on_every_exact_path_whatever_the_text(self):
        for rule, path in self.paths().items():
            for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                for text in ("", "harmless text", HOOK_REGISTRATION):
                    with self.subTest(rule=rule, tool=tool, text=text[:20]):
                        v = self.verdict(tool, path, text)
                        self.assertEqual((v["kind"], v.get("rule")), ("hit", rule))

    def test_a_directory_prefix_of_an_exact_path_is_not_narrowed(self):
        v = self.verdict("Write", os.path.join(self.root, ".laiath", ".claim-ledger", "sub", "x.json"), "{}")
        self.assertEqual((v["kind"], v.get("rule")), ("hit", "ledger_path"))


class TestUnguardedTargetsAreUntouched(Base):
    def test_other_files_stay_allowed(self):
        others = [os.path.join(self.root, "README.md"), os.path.join(self.root, ".claude", "agents", "x.md"), os.path.join(self.root, "settings.json"),
                  os.path.join(self.root, "sub", ".claude", "settings.json"), os.path.join(self.root, ".claude", "other.json")]
        for path in others:
            for text in ("hello", BYPASS_ENV):
                with self.subTest(path=path, text=text[:20]):
                    self.assertEqual(self.verdict("Write", path, text)["kind"], "none")

    def test_the_corpora_do_not_overlap(self):
        self.assertNotEqual(BYPASS_ENV, HOOK_REGISTRATION)
        for text in (HOOK_REGISTRATION, HOOK_SNIPPET, PERMISSIONS):
            self.assertNotIn("GATE_BYPASS", text)
        for text in (BYPASS_ENV, BYPASS_ENV_OTHER, BYPASS_SNIPPET):
            self.assertIn("GATE_BYPASS", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
