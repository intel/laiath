# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""task-done-audit hooks are silent under LAIATH_HEADLESS_GOAL=1, active otherwise."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOOKS = Path(__file__).resolve().parent.parent


def _run(hook, payload, headless):
    env = os.environ.copy()
    for k in ("LAIATH_HEADLESS_GOAL", "SKIP_STEP_AUDIT", "SKIP_DONE_AUDIT"):
        env.pop(k, None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    return subprocess.run(
        [sys.executable, str(HOOKS / hook)], input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
    )


class HeadlessDoneAuditOff(unittest.TestCase):
    def _check(self, hook, payload):
        on = _run(hook, payload, False)
        self.assertIn("task-done-audit", on.stdout)
        off = _run(hook, payload, True)
        self.assertEqual(off.returncode, 0)
        self.assertEqual(off.stdout.strip(), "")

    def test_post_task(self):
        self._check("post-task-done-audit-reminder.py", {
            "hook_event_name": "PostToolUse", "tool_name": "TaskUpdate",
            "tool_input": {"status": "completed", "subject": "x"}})

    def test_post_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".git").mkdir()
            self._check("post-step-done-audit-reminder.py", {
                "hook_event_name": "PostToolUse", "tool_name": "TodoWrite",
                "cwd": tmp, "tool_input": {"todos": [
                    {"content": "a", "activeForm": "a", "status": "completed"}]}})

    def test_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "t.jsonl"
            entries = [
                {"type": "user", "message": {"role": "user", "content": [
                    {"type": "text", "text": "wrap up"}]}},
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "text", "text": "All P1-P5 implemented. Nothing to complete. The work has already shipped."}]}},
            ]
            tp.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
            payload = {"hook_event_name": "Stop", "session_id": "test",
                       "transcript_path": str(tp), "cwd": str(HOOKS.parent),
                       "stop_hook_active": False}
            on = _run("stop-audit-enforcer.py", payload, False)
            self.assertIn("block", on.stdout)
            self.assertIn("task-done-audit", on.stdout)
            off = _run("stop-audit-enforcer.py", payload, True)
            self.assertEqual(off.returncode, 0)
            self.assertEqual(off.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
