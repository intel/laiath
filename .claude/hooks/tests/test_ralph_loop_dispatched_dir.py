#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ralph-loop: the verdict is looked up in the dispatched task dir; a childless-of-testset parent is exempt."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
from _hookharness import LIVE_HOOKS_DIR, REPO_ROOT  # noqa: E402  (live tree: the hook finds .laiath/scripts from its own place)
HOOK = os.path.join(LIVE_HOOKS_DIR, "ralph-loop.py")
REPO = Path(REPO_ROOT)
sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
import check_verdict  # noqa: E402

T0 = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)
P = ".laiath/tasks/parent"
C = ".laiath/tasks/child"


def iso(d):
    return d.isoformat().replace("+00:00", "Z")


class T(unittest.TestCase):
    def run_hook(self, prompt, record_in=None, parent_children=("child",), parent_testset=False,
                 verify=None, child_exists=True):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / ".git").mkdir()
            (root / ".laiath").mkdir()
            (root / ".laiath" / ".current-task").write_text(P)
            pd = root / P
            pd.mkdir(parents=True)
            (pd / "task.json").write_text(json.dumps({"children": list(parent_children)}))
            if parent_testset:
                (pd / "validation-testset.yaml").write_text("cases: []\n")
            if child_exists:
                cd = root / C
                cd.mkdir(parents=True)
                (cd / "task.json").write_text(json.dumps({"children": []}))
            if verify:
                (root / ".laiath" / "worktree.yaml").write_text("verify:\n  - " + verify + "\n")
            if record_in:
                rec = {"ts": iso(T0 + timedelta(seconds=1)), "mode": "review",
                       "sha": "abc1234", "verdict": "not_clear", "reason": "x" * 20}
                rd = root / record_in
                rd.mkdir(parents=True, exist_ok=True)
                (rd / check_verdict.FILE).write_text(json.dumps(rec) + "\n")
            tp = root / "agent.jsonl"
            tp.write_text(json.dumps({"type": "user", "timestamp": iso(T0), "message": {"content": prompt}}) + "\n")
            payload = {"hook_event_name": "SubagentStop", "agent_type": "check", "agent_id": "a1",
                       "cwd": str(root), "last_assistant_message": "done", "agent_transcript_path": str(tp)}
            r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload),
                               capture_output=True, text=True, encoding="utf-8")
            return r.stdout

    def blocked(self, out):
        return '"block"' in out

    def test_t16_verdict_in_dispatched_dir_allows(self):
        out = self.run_hook(f"CHECK-MODE: review abc1234\nTask dir: {C}", record_in=C)
        self.assertEqual(out.strip(), "")
        self.assertFalse(self.blocked(out))

    def test_t16_no_verdict_in_dispatched_dir_blocks_naming_child(self):
        out = self.run_hook(f"CHECK-MODE: review abc1234\nTask dir: {C}", parent_testset=True)
        self.assertTrue(self.blocked(out))
        reason = json.loads(out)["reason"]
        self.assertIn(C, reason)
        self.assertNotIn(P, reason)

    def test_prompt_path_without_task_dir_line(self):
        out = self.run_hook(f"CHECK-MODE: review abc1234 for {C}/plan.md", record_in=C)
        self.assertFalse(self.blocked(out))

    def test_unknown_prompt_dir_falls_back_to_current_task(self):
        out = self.run_hook("CHECK-MODE: review abc1234\nTask dir: .laiath/tasks/ghost", parent_testset=True)
        self.assertTrue(self.blocked(out))
        self.assertIn(P, json.loads(out)["reason"])

    def test_parent_coordination_exempt(self):
        out = self.run_hook("CHECK-MODE: review abc1234")
        self.assertFalse(self.blocked(out))
        self.assertEqual(out.strip(), "")
        self.assertTrue(self.blocked(self.run_hook("CHECK-MODE: review abc1234", verify="exit 1")))

    def test_parent_with_testset_not_exempt(self):
        self.assertTrue(self.blocked(self.run_hook("CHECK-MODE: review abc1234", parent_testset=True)))

    def test_task_without_children_not_exempt(self):
        self.assertTrue(self.blocked(self.run_hook("CHECK-MODE: review abc1234", parent_children=())))

    def test_hb34_still_fail_closed_on_child(self):
        out = self.run_hook(f"check-mode review abc1234\nTask dir: {C}")
        self.assertTrue(self.blocked(out))
        self.assertIn(C, json.loads(out)["reason"])


class StateSweep(unittest.TestCase):
    def test_save_state_sweeps_stale_per_sid_files(self):
        import importlib.util
        import time
        spec = importlib.util.spec_from_file_location("ralph_loop_mod", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            sd = Path(d) / ".laiath" / ".ralph-state"
            sd.mkdir(parents=True)
            old, old_tmp, fresh = sd / "old.json", sd / "old.json.tmp7", sd / "fresh.json"
            for f in (old, old_tmp, fresh):
                f.write_text("{}")
            for f in (old, old_tmp):
                os.utime(f, (time.time() - 90000, time.time() - 90000))
            mod._state_path = lambda root: str(sd / "cur.json")
            mod.save_state(d, {"task": "x"})
            self.assertFalse(old.exists() or old_tmp.exists())
            self.assertTrue(fresh.exists() and (sd / "cur.json").exists())


if __name__ == "__main__":
    unittest.main()
