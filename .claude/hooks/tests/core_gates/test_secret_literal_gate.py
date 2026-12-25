#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
secret-literal-gate.py: deny a Write/Edit/MultiEdit that puts a credential-looking literal into a
task file, a `.laiath/` document or `docs/`; allow placeholders, role references and other paths.

Run with:
    python3 .claude/hooks/tests/core_gates/test_secret_literal_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_secret_literal_gate.py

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
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import load_hook, run_main, HOOKS_DIR  # noqa: E402

PRD = ".laiath/tasks/t/prd.md"
SECRET = "sudo password is hunter2example"
ROLE = "sudo credential supplied by the user in chat"
GHP = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
AKIA = "AKIA" + "ABCDEFGHIJKLMNOP"
PEM = "-----BEGIN RSA " + "PRIVATE KEY-----"


class SecretGateBase(unittest.TestCase):
    def setUp(self):
        self.mod = load_hook("secret-literal-gate.py")
        self.root = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.root, ".laiath"))

    def call(self, tool, path, tool_input=None, **extra):
        ti = {"file_path": path}
        ti.update(tool_input or {})
        payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": ti,
                   "session_id": "s1", "agent_id": "a1", "agent_type": "plan"}
        payload.update(extra)
        return run_main(self.mod, payload, env={"CLAUDE_PROJECT_DIR": self.root})

    def write(self, path, content):
        return self.call("Write", path, {"content": content})

    def assert_denied(self, result, value=None):
        code, out = result
        self.assertEqual(code, 0)
        self.assertIsNotNone(out, "expected a deny, got pass-through")
        hso = out["hookSpecificOutput"]
        self.assertEqual(hso["permissionDecision"], "deny")
        self.assertIn("by its role", hso["permissionDecisionReason"])
        if value:
            self.assertNotIn(value, json.dumps(out))

    def assert_allowed(self, result):
        code, out = result
        self.assertEqual(code, 0)
        self.assertIsNone(out, out)


class SecretLiteralGateTests(SecretGateBase):
    def test_labelled_password_in_task_file_is_denied_without_echoing_it(self):
        self.assert_denied(self.write(PRD, "Notes\n" + SECRET + "\n"), "hunter2example")

    def test_role_reference_is_allowed(self):
        self.assert_allowed(self.write(PRD, ROLE))

    def test_absolute_path_in_scope_is_checked(self):
        self.assert_denied(self.write(os.path.join(self.root, PRD), SECRET), "hunter2example")

    def test_out_of_scope_paths_are_not_checked(self):
        for path in ("laiath/src/main.rs", ".claude/hooks/x.py", ".laiath/scripts/x.py", "README.md"):
            with self.subTest(path=path):
                self.assert_allowed(self.write(path, SECRET))

    def test_edit_and_multiedit_new_text_is_checked(self):
        self.assert_denied(self.call("Edit", "docs/setup/x.md",
                                     {"old_string": "a", "new_string": "token: " + GHP}), GHP)
        self.assert_denied(self.call("MultiEdit", ".laiath/workflow.md",
                                     {"edits": [{"old_string": "a", "new_string": "ok"},
                                                {"old_string": "b", "new_string": "key " + AKIA}]}), AKIA)

    def test_private_key_header_is_denied(self):
        self.assert_denied(self.write(".laiath/tasks/t/notes.txt", PEM + "\nMIIE\n"))

    def test_placeholders_and_prose_are_allowed(self):
        for text in ("password: <password>", "token = ${GITHUB_TOKEN}", "secret: ***",
                     "the token is passed in the Authorization header", "max_tokens: 4096",
                     "password: (ask the user)", "pwd: /home/user/work",
                     "Time per token: 17,760 MB / 135,000 MB/s = 131.6 ms",
                     "20,480 bytes/token = 0.02049 MB/token.",
                     "token = last_confirmed, draft_pos = session.pos",
                     "token = tokens[i+1]", "password is not-set",
                     "let token = 2usize;", "let mut token = 0x1fu32;", "token: 1.5f32,",
                     "let token = 0b101u8;", "let token = 0o17u16;"):
            with self.subTest(text=text):
                self.assert_allowed(self.write("docs/harness/x.md", text))

    def test_credential_shaped_values_are_still_denied_after_a_label(self):
        for text in ("password: Hunter2Example!", "secret = s3cr3tValue99", "token: abc123def456",
                     "pwd is P@ssw0rd2024", '{"x": "sudo password is hunter2example"}',
                     "[password: hunter2example]", "token = 2usizeX9", "password: abc123u32",
                     "secret = 0x" + "a1b2c3d4" * 8 + "f32"):
            with self.subTest(text=text):
                self.assertTrue(self.mod.findings(text), text)

    def test_the_docs_tree_holds_no_false_positive(self):
        """Ordinary numeric and code text after a label such as `token` (roofline tables, speculative-decoding
        notes) must not be read as a credential: scan every .md file under docs/ of the real tree."""
        from _hookharness import REPO_ROOT
        hits = []
        for dirpath, _dirs, files in os.walk(os.path.join(REPO_ROOT, "docs")):
            for name in files:
                if name.endswith(".md"):
                    p = os.path.join(dirpath, name)
                    with open(p, encoding="utf-8", errors="replace") as f:
                        hits += [f"{os.path.relpath(p, REPO_ROOT)}:{n}" for n, _k in self.mod.findings(f.read())]
        self.assertEqual(hits, [])

    def test_internal_error_record_holds_neither_payload_nor_error_text(self):
        log = os.path.join(self.root, "errors.jsonl")
        value = "hunter2example"

        def boom(_text):
            raise ValueError("bad text " + value)

        payload = {"hook_event_name": "PreToolUse", "tool_name": "Write", "session_id": "s1",
                   "tool_input": {"file_path": PRD, "content": "password is " + value}}
        code, out = run_main(self.mod, payload, patches={"findings": boom},
                             env={"CLAUDE_PROJECT_DIR": self.root, "LAIATH_HOOK_ERROR_LOG": log})
        self.assertEqual(code, 0)
        with open(log, encoding="utf-8") as f:
            text = f.read()
        self.assertTrue(text.strip(), "the error must still be recorded")
        rec = json.loads(text.splitlines()[0])
        self.assertEqual(rec["hook"], "secret-literal-gate")
        self.assertEqual(rec["exc_type"], "GateInternalError")
        self.assertIsNone(rec["payload"])
        self.assertNotIn(value, text)
        self.assertNotIn(value, json.dumps(out))

    def test_other_tools_pass(self):
        self.assert_allowed(self.call("Read", PRD))

    def test_deny_leaves_one_hook_deny_line_without_the_value(self):
        self.write(PRD, SECRET)
        path = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        lines = [json.loads(x) for x in text.splitlines()]
        self.assertEqual([x["event_name"] for x in lines], ["hook.deny"])
        self.assertEqual(lines[0]["hook"], "secret-literal-gate")
        self.assertNotIn("hunter2example", text)

    def test_findings_api_reports_line_numbers_only(self):
        hits = self.mod.findings("a\n" + SECRET + "\nb\n" + GHP + "\n")
        self.assertEqual([n for n, _name in hits], [2, 4])
        self.assertFalse(any("hunter2" in name or GHP in name for _n, name in hits))

    def test_registered_in_exec_form_for_write_edit_multiedit(self):
        settings = os.path.join(os.path.dirname(HOOKS_DIR), "settings.json")
        with open(settings, encoding="utf-8") as f:
            entries = json.load(f)["hooks"]["PreToolUse"]
        regs = [(e["matcher"], h) for e in entries for h in e["hooks"]
                if any(str(a).endswith("/.claude/hooks/secret-literal-gate.py") for a in h.get("args", []))]
        self.assertEqual(len(regs), 1, regs)
        matcher, h = regs[0]
        self.assertEqual(set(matcher.split("|")), {"Write", "Edit", "MultiEdit"})
        self.assertEqual(h["command"], "python")
        self.assertEqual(h["args"][:2], ["-I", "-S"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
