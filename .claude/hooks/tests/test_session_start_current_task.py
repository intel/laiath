# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""session-start.py drops a stale .laiath/.current-task on a fresh session,
but keeps it under LAIATH_HEADLESS_GOAL=1, where the headless launcher
ran `task.py start` right before
`claude` started (a CI run lost its pointer this way).

inject-workflow-context.py uses pure read-only _is_stale_current_task() so
parallel SessionStart execution never races .current-task unlinking.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

HOOK = Path(HOOKS_DIR) / "session-start.py"
WF_HOOK = Path(HOOKS_DIR) / "inject-workflow-context.py"
TASK = ".laiath/tasks/10-15-issue-1569"


def _run(root, source, headless, hook_path=HOOK):
    env = os.environ.copy()
    for k in ("LAIATH_HEADLESS_GOAL", "CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(k, None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    env["CLAUDE_PROJECT_DIR"] = str(root)
    return subprocess.run(
        [sys.executable, "-I", "-S", str(hook_path)], input=json.dumps({"source": source}),
        capture_output=True, text=True, env=env, encoding="utf-8", cwd=root, timeout=60,
    )


class SessionStartCurrentTask(unittest.TestCase):
    def _case(self, source, headless):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / TASK).mkdir(parents=True)
            ptr = root / ".laiath" / ".current-task"
            ptr.write_text(TASK, encoding="utf-8")
            r = _run(root, source, headless)
            self.assertEqual(r.returncode, 0, r.stderr)
            return ptr.is_file()

    def test_interactive_startup_clears_pointer(self):
        self.assertFalse(self._case("startup", headless=False))

    def test_interactive_compact_keeps_pointer(self):
        self.assertTrue(self._case("compact", headless=False))

    def test_headless_startup_keeps_pointer(self):
        self.assertTrue(self._case("startup", headless=True))

    def test_workflow_line_and_reread(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".laiath").mkdir(parents=True)
            (root / ".laiath" / "workflow.md").write_text("one\ntwo\nthree\n", encoding="utf-8")
            r = _run(root, "startup", headless=False)
            self.assertEqual(r.returncode, 0, r.stderr)
            ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
            self.assertIn("workflow.md: 3 lines, ends with </workflow>", ctx)
            self.assertIn("Read .laiath/workflow.md once", ctx)

    def test_inject_workflow_context_never_unlinks_current_task(self):
        import shutil
        for source in ("startup", "clear", "compact"):
            for headless in (False, True):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    shutil.copytree(
                        Path(REPO_ROOT) / ".laiath",
                        root / ".laiath",
                        ignore=shutil.ignore_patterns(
                            "tasks", "__pycache__", "tests", "telemetry", "tmp",
                            ".option-pipeline", ".claim-ledger", ".current-task",
                        ),
                    )
                    (root / TASK).mkdir(parents=True)
                    (root / TASK / "task.json").write_text(
                        json.dumps({"status": "in_progress", "meta": {"task_type": "debug"}}),
                        encoding="utf-8",
                    )
                    ptr = root / ".laiath" / ".current-task"
                    ptr.write_text(TASK, encoding="utf-8")
                    r = _run(root, source, headless, hook_path=WF_HOOK)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    # File on disk is NEVER unlinked by inject-workflow-context.py
                    self.assertTrue(ptr.is_file(), (source, headless))
                    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
                    if source in ("startup", "clear") and not headless:
                        # Treated as absent in memory -> startup untyped flow (has enable-flow, no Rule 4)
                        self.assertIn("<enable-flow>", ctx)
                        self.assertNotIn("### Rule 4", ctx)
                    else:
                        # Active debug task honored -> light debug slice (has Rule 4, no enable-flow)
                        self.assertIn("### Rule 4", ctx)
                        self.assertNotIn("<enable-flow>", ctx)


if __name__ == "__main__":
    unittest.main()
