# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stop hooks skip a research task (meta.workflow == "research"); others unchanged."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOOKS = Path(__file__).resolve().parent.parent
HOOK_NAMES = ("stop-audit-enforcer.py", "phase-audit-enforcer.py")
TEXT = "任务已完成\n阶段完成"


def _run(hook, root, tp):
    env = os.environ.copy()
    for k in ("LAIATH_HEADLESS_GOAL", "SKIP_DONE_AUDIT", "SKIP_PHASE_AUDIT"):
        env.pop(k, None)
    env["CLAUDE_PROJECT_DIR"] = str(root)
    # phase-audit-enforcer blocks a real transition only when the audit cannot be computed (missing transcript)
    if hook == "phase-audit-enforcer.py":
        tp = Path(root) / "missing.jsonl"
    payload = {"hook_event_name": "Stop", "session_id": "t",
               "transcript_path": str(tp), "cwd": str(root),
               "stop_hook_active": False, "last_assistant_message": TEXT}
    return subprocess.run(
        [sys.executable, str(HOOKS / hook)], input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8", timeout=60)


class ResearchTaskStop(unittest.TestCase):
    def _setup(self, tmp, pointer, task_json, make_dir=True):
        root = Path(tmp)
        tp = root / "t.jsonl"
        entries = [
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "text", "text": "go on"}]}},
            {"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "text", "text": TEXT}]}},
        ]
        tp.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n",
                      encoding="utf-8")
        tdir = root / ".laiath" / "tasks" / "r1"
        if make_dir:
            tdir.mkdir(parents=True)
            if task_json is not None:
                (tdir / "task.json").write_text(task_json, encoding="utf-8")
        if pointer is not None:
            (root / ".laiath" / ".current-task").parent.mkdir(parents=True, exist_ok=True)
            (root / ".laiath" / ".current-task").write_text(
                pointer.replace("<abs>", str(tdir)) + "\n", encoding="utf-8")
            # HOOK-CHANGE-TRIAGE 2026-12-21 task-isolation WP1-WP8: pointer is session-scoped when the payload has a session_id; fixture writes the session file too; verdict: TEST-WRONG
            (root / ".laiath" / ".sessions").mkdir(exist_ok=True)
            (root / ".laiath" / ".sessions" / "t.task").write_text(
                pointer.replace("<abs>", str(tdir)) + "\n", encoding="utf-8")
        return root, tp

    def _case(self, pointer, task_json, expect_skip, make_dir=True):
        for hook in HOOK_NAMES:
            with tempfile.TemporaryDirectory() as tmp:
                root, tp = self._setup(tmp, pointer, task_json, make_dir)
                r = _run(hook, root, tp)
                self.assertEqual(r.returncode, 0, hook)
                if expect_skip:
                    self.assertEqual(r.stdout.strip(), "", hook)
                else:
                    self.assertIn('"decision": "block"', r.stdout, hook)

    def test_marker_pointer_forms(self):
        tj = json.dumps({"meta": {"workflow": "research"}})
        for ptr in ("r1", ".laiath/tasks/r1", "<abs>"):
            self._case(ptr, tj, True)

    def test_meta_empty(self):
        self._case("r1", json.dumps({"meta": {}}), False)

    def test_meta_null(self):
        self._case("r1", json.dumps({"meta": None}), False)

    def test_other_workflow(self):
        self._case("r1", json.dumps({"meta": {"workflow": "other"}}), False)

    def test_no_pointer(self):
        self._case(None, json.dumps({"meta": {"workflow": "research"}}), False)

    def test_missing_dir(self):
        self._case("r1", None, False, make_dir=False)

    def test_malformed_task_json(self):
        self._case("r1", "{not json", False)


if __name__ == "__main__":
    unittest.main()
