#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""post-step-done-audit-reminder keeps its todo state per session under the session tmp dir, reads the legacy
shared file only as a fallback and never writes it."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _hookharness as H  # noqa: E402

HOOK = Path(H.HOOKS_DIR) / "post-step-done-audit-reminder.py"
_DROP = ("LAIATH_HEADLESS_GOAL", "SKIP_STEP_AUDIT", "LAIATH_TMP_ROOT", "CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")


def _todos(status):
    return [{"content": "step one", "activeForm": "doing one", "status": status}]


class StepAuditState(unittest.TestCase):
    def setUp(self):
        base = Path(H.REPO_ROOT) / ".laiath" / "tmp" / "run"
        base.mkdir(parents=True, exist_ok=True)
        self._td = tempfile.TemporaryDirectory(prefix="t-stepaudit-", dir=str(base))
        self.root = Path(self._td.name) / "co"
        (self.root / ".git").mkdir(parents=True)
        (self.root / ".laiath").mkdir()
        self.tmp = self.root / ".laiath" / "tmp"

    def tearDown(self):
        self._td.cleanup()

    def _run(self, sid, status):
        env = {k: v for k, v in os.environ.items() if k not in _DROP}
        env["LAIATH_TMP_ROOT"] = str(self.tmp)
        payload = {"hook_event_name": "PostToolUse", "tool_name": "TodoWrite", "cwd": str(self.root),
                   "tool_input": {"todos": _todos(status)}}
        if sid:
            payload["session_id"] = sid
        r = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True,
                           env=env, encoding="utf-8", cwd=self.root, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def _files(self):
        return sorted(self.tmp.rglob("step-audit-state.json"))

    def test_two_sessions_two_files(self):
        self._run("sess-aaaa", "pending")
        self._run("sess-bbbb", "pending")
        files = self._files()
        self.assertEqual(len(files), 2)
        self.assertEqual(len({f.parent for f in files}), 2)
        # session A completing the item is judged against A's own state
        self.assertIn("done-audit-missing", self._run("sess-aaaa", "completed"))
        # session B's state is untouched by A: still pending, so it also reports its own transition
        self.assertIn("done-audit-missing", self._run("sess-bbbb", "completed"))

    def test_legacy_read_fallback_never_written(self):
        legacy = self.root / ".laiath" / ".step-audit-state.json"
        legacy.write_text(json.dumps({"todos": _todos("completed")}), encoding="utf-8")
        before = legacy.read_text(encoding="utf-8")
        out = self._run("sess-cccc", "completed")
        self.assertEqual(out.strip(), "")            # already completed in the legacy state: no reminder
        self.assertEqual(legacy.read_text(encoding="utf-8"), before)
        self.assertEqual(len(self._files()), 1)

    def test_new_file_wins_over_legacy(self):
        legacy = self.root / ".laiath" / ".step-audit-state.json"
        legacy.write_text(json.dumps({"todos": _todos("completed")}), encoding="utf-8")
        self._run("sess-dddd", "pending")             # legacy fallback, then writes the new file with pending
        self.assertIn("done-audit-missing", self._run("sess-dddd", "completed"))

    def test_no_sid_uses_ppid_key_not_shared_name(self):
        self._run(None, "pending")
        files = self._files()
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0].parent.name, r"^p\d+$")
        self.assertFalse((self.root / ".laiath" / ".step-audit-state.json").exists())

    def test_no_shared_literal_write(self):
        src = HOOK.read_text(encoding="utf-8")
        self.assertFalse([ln for ln in src.splitlines() if ln.startswith('STATE_FILE = ')])


if __name__ == "__main__":
    unittest.main()
