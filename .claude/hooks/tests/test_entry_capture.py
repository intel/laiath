#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""_entry_capture: row shape, redaction (T18), silence, fail-open canary (T17), ledger output unchanged.

Run with:
    python3 .claude/hooks/tests/run_tests.py --hook test_entry_capture.py
    python3 .claude/hooks/tests/test_entry_capture.py -v
Stdlib only. Every subprocess is a single bounded call (timeout 20 s), none re-invokes itself.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(HOOKS))
sys.path.insert(0, HOOKS)
import _entry_capture as ec  # noqa: E402

LEDGER = os.path.join(HOOKS, "claim-handback-ledger.py")
SECRETS = {
    "private-key": "-----BEGIN RSA " + "PRIVATE KEY-----\nabcdef\n-----END RSA PRIVATE KEY-----",
    "token": "use sk-abcdefgh12345678 now",
    "token2": "ghp_abcdefgh12345678 and hf_abcdefgh12345678 and AKIAABCDEFGH12345",
    "bearer": "Authorization: Bearer abcdefgh12345678",
    "password": "pass" + "word: hunter2xyz",
}


def _payload(root, prompt="hello", sid="sess-1"):
    return {"hook_event_name": "UserPromptSubmit", "session_id": sid, "cwd": root, "prompt": prompt}


def _rows(root, sid="sess-1"):
    p = os.path.join(root, ".laiath", ".entries", sid + ".jsonl")
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = self.td.name
        self.addCleanup(self.td.cleanup)

    def test_honest_row(self):  # T1
        ec.capture(_payload(self.root, "please fix X"), root=self.root)
        (r,) = _rows(self.root)
        self.assertEqual((r["op"], r["text"], r["session"], r["auto"]), ("prompt", "please fix X", "sess-1", False))
        self.assertRegex(r["pid"], r"^P\d+-[0-9a-f]{8}$")
        self.assertEqual(r["payload_keys"], ["cwd", "hook_event_name", "prompt", "session_id"])
        self.assertTrue(os.path.isfile(os.path.join(self.root, ".laiath", ".entries", ".canary")))
        mode = os.stat(os.path.join(self.root, ".laiath", ".entries", "sess-1.jsonl")).st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_session_file_independent_of_current_task(self):  # T2
        os.makedirs(os.path.join(self.root, ".laiath"))
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w") as f:
            f.write(".laiath/tasks/does-not-exist\n")
        ec.capture(_payload(self.root), root=self.root)
        self.assertEqual(len(_rows(self.root)), 1)

    def test_auto_and_truncation(self):
        ec.capture(_payload(self.root, "<task-notification>x</task-notification>"), root=self.root)
        big = "A" * 9000 + "MID" + "B" * 5000 + "TAILEND"
        ec.capture(_payload(self.root, big), root=self.root)
        a, b = _rows(self.root)
        self.assertTrue(a["auto"])
        self.assertTrue(b["trunc"] and b["len"] == len(big) and b["tail"].endswith("TAILEND"))
        self.assertLessEqual(len(json.dumps(b)), 12288)

    def test_malformed_payload(self):
        for bad in (None, [], "x", {}, {"prompt": 5}, {"prompt": ""}):
            self.assertIsNone(ec.capture(bad, root=self.root))
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".entries")))

    def test_cwd_outside_repo_skipped(self):
        with tempfile.TemporaryDirectory() as other:
            self.assertIsNone(ec.capture(_payload(other), root=self.root))
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".entries")))

    def test_redaction_t18(self):
        for name, text in SECRETS.items():
            ec.capture(_payload(self.root, "before " + text + " after"), root=self.root)
        ec.capture(_payload(self.root, "plain prompt, nothing secret"), root=self.root)
        rows = _rows(self.root)
        for (name, text), r in zip(SECRETS.items(), rows):
            self.assertIn("[REDACTED:", r["text"], name)
            for frag in ("abcdefgh12345678", "hunter2xyz", "abcdef\n"):
                self.assertNotIn(frag, r["text"], name)
        self.assertEqual(rows[-1]["text"], "plain prompt, nothing secret")

    def test_gitignore_t18(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 in a worktree .laiath/tasks is a symlink and git check-ignore refuses a path beyond it; verdict: TEST-WRONG
        # The rules are checked in a scratch repo that carries the repo's own ignore files and a real tasks dir.
        with tempfile.TemporaryDirectory(dir=os.path.join(self.root)) as d:
            subprocess.run(["git", "init", "-q", d], check=True, timeout=20)
            os.makedirs(os.path.join(d, ".laiath"))
            for rel in (".gitignore", os.path.join(".laiath", ".gitignore")):
                with open(os.path.join(REPO, rel), "rb") as src, open(os.path.join(d, rel), "wb") as dst:
                    dst.write(src.read())
            for p in (".laiath/.entries/s.jsonl", ".laiath/tasks/t/entries.jsonl"):
                r = subprocess.run(["git", "check-ignore", "-q", p], cwd=d, timeout=20)
                self.assertEqual(r.returncode, 0, p)

    def test_permission_denied_session_file_falls_back_to_alt(self):
        # HOOK-CHANGE-TRIAGE 2026-12-13 per-file ACCESS_DENIED on <sid>.jsonl (Windows) made capture() raise; verdict: ADDED
        d = os.path.join(self.root, ".laiath", ".entries")
        primary = os.path.join(d, "sess-1.jsonl")
        real = ec._append

        def deny_primary(path, data):
            if os.path.abspath(path) == os.path.abspath(primary):
                raise PermissionError(13, "Permission denied", path)
            return real(path, data)

        ec._append = deny_primary
        try:
            self.assertIsNotNone(ec.capture(_payload(self.root, "first"), root=self.root))
            self.assertIsNotNone(ec.capture(_payload(self.root, "second"), root=self.root))
        finally:
            ec._append = real
        self.assertEqual([r["text"] for r in _rows(self.root, "sess-1.alt")], ["first", "second"])
        self.assertEqual(ec.session_path(d, "sess-1"), os.path.join(d, "sess-1.alt.jsonl"))
        ec.capture(_payload(self.root, "third"), root=self.root)          # sticky: the alt file stays the live one
        self.assertEqual(len(_rows(self.root, "sess-1.alt")), 3)
        self.assertFalse(os.path.exists(primary))

    def test_failopen_records_error_t17(self):
        os.makedirs(os.path.join(self.root, ".laiath"))
        with open(os.path.join(self.root, ".laiath", ".entries"), "w") as f:  # a file where the dir must be
            f.write("x")
        log = os.path.join(self.root, "errs.jsonl")
        # _hook_errors also appends a telemetry row under CLAUDE_PROJECT_DIR (else the cwd): point both at the temp root
        saved = {k: os.environ.get(k) for k in ("LAIATH_HOOK_ERROR_LOG", "CLAUDE_PROJECT_DIR")}
        os.environ["LAIATH_HOOK_ERROR_LOG"] = log
        os.environ["CLAUDE_PROJECT_DIR"] = self.root
        try:
            self.assertIsNone(ec.capture(_payload(self.root), root=self.root))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        with open(log) as f:
            recs = [json.loads(x) for x in f if x.strip()]
        self.assertEqual(len(recs), 1)
        self.assertIn(ec.HOOK, json.dumps(recs[0]))


class LedgerHookTest(unittest.TestCase):
    def _run(self, payload, env_extra=None):
        env = dict(os.environ, **(env_extra or {}))
        return subprocess.run([sys.executable, LEDGER], input=json.dumps(payload), capture_output=True, text=True,
                              timeout=20, env=env, cwd=HOOKS)

    def test_no_stdout_with_capture(self):
        with tempfile.TemporaryDirectory() as td:  # cwd outside the repo: capture skips, output stays empty
            r = self._run(_payload(td))
        self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_capture_call_precedes_head_return_and_is_silent(self):
        src = open(LEDGER, encoding="utf-8").read()
        self.assertLess(src.index("capture(payload)"), src.index("startswith(HEAD)"))
        # "\n        _handle..." matches the call site in main(), not the `def _handle_user_prompt(` line
        self.assertLess(src.index("capture(payload)"), src.index("\n        _handle_user_prompt(payload, prompt)"))

    def test_malformed_stdin_silent(self):
        r = subprocess.run([sys.executable, LEDGER], input="{not json", capture_output=True, text=True, timeout=20)
        self.assertEqual((r.returncode, r.stdout), (0, ""))


if __name__ == "__main__":
    unittest.main()
