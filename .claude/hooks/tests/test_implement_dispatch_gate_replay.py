#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V19: replay the 14 real newtest5 implement dispatches through implement-dispatch-gate.py.

    python -m pytest .claude/hooks/tests/test_implement_dispatch_gate_replay.py -v -s
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, "..", "implement-dispatch-gate.py")
FIXTURE = os.path.join(HERE, "fixtures", "newtest5", "implement_dispatches.jsonl")
TASK = "09-28-issue-1490"
BRIEFS = ["WP1", "WP2a", "WP2b", "WP3", "WP4", "WP5", "WP6a", "WP6b", "WP7", "WP-V",
          "FIX1", "FIX2", "FIX3", "FIX4"]


def brief_rel(b):
    return ".laiath/tasks/%s/wp/%s.md" % (TASK, b)


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        items = {}
        for i, b in enumerate(BRIEFS, 1):
            p = os.path.join(self.root, brief_rel(b))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write("# %s\n\nest_calls: 20\n" % b)
            items["t%d" % i] = {
                "id": "t%d" % i, "title": b, "parent": None, "depends_on": [],
                "status": "pending", "owner": "implement", "inputs": [], "outputs": [],
                "pass_criteria": [], "evidence": None, "note": None, "brief": brief_rel(b),
                "est_calls": 20, "actual_calls": None, "agent_calls": {}, "split_from": None,
                "created_at": "2026-09-29T00:00:00", "started_at": None, "ended_at": None,
            }
        self.ledger = os.path.join(self.root, "subtasks.json")
        with open(self.ledger, "w", encoding="utf-8") as f:
            json.dump({"schema": "laiath.subtasks/v1", "scope": TASK, "next_id": len(BRIEFS) + 1,
                       "updated_at": "2026-09-29T00:00:00", "items": items}, f)
        with open(FIXTURE, encoding="utf-8") as f:
            self.rows = [json.loads(l) for l in f if l.strip()]

    def tearDown(self):
        self.tmp.cleanup()

    def verdict(self, description, prompt):
        payload = {"tool_name": "Agent", "tool_input": {
            "subagent_type": "implement", "description": description, "prompt": prompt}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger)
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        if r.stdout.strip():
            out = json.loads(r.stdout)
            if out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny":
                return "deny"
        return "allow"

    def test_replay_raw_prompts_denied(self):
        self.assertEqual(len(self.rows), 14)
        res = [self.verdict(r["description"], r["prompt"]) for r in self.rows]
        d = res.count("deny")
        print("REPLAY-A deny=%d allow=%d" % (d, len(res) - d))
        self.assertEqual(d, 14)

    def test_replay_with_brief_lines(self):
        deny = allow = mismatch = 0
        denied_lines = []
        for r in self.rows:
            extra = "".join("\n\nWP-BRIEF: /work/laiath/%s" % brief_rel(b) for b in r["own_briefs"])
            v = self.verdict(r["description"], r["prompt"] + extra)
            if v == "deny":
                deny += 1
                denied_lines.append(r["line"])
            else:
                allow += 1
            if v != r["expect"]:
                mismatch += 1
                print("MISMATCH line %s %s: got %s expect %s" % (r["line"], r["description"], v, r["expect"]))
        print("REPLAY-B deny=%d allow=%d mismatch=%d denied_lines=%s"
              % (deny, allow, mismatch, sorted(denied_lines)))
        self.assertEqual(mismatch, 0)
        self.assertEqual((deny, allow), (2, 12))
        self.assertEqual(sorted(denied_lines), [165, 515])


class TestReplayNewtest6(unittest.TestCase):
    """WP1 V02/V08: recorded newtest6 WP3 brief and ad-hoc runner sweeps."""
    T6 = "09-29-issue-1490"
    DIR = os.path.join(HERE, "fixtures", "newtest6")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.rel = ".laiath/tasks/%s/wp/WP3.md" % self.T6
        os.makedirs(os.path.dirname(os.path.join(self.root, self.rel)))
        with open(os.path.join(self.DIR, "WP3.md"), encoding="utf-8") as f:
            self.brief = f.read()
        self.ledger = os.path.join(self.root, "subtasks.json")
        item = {"id": "t1", "title": "WP3", "status": "pending", "owner": "implement", "brief": self.rel}
        sub = {"id": "t14", "title": "x", "status": "pending", "owner": "runner"}
        for t in ("t15", "t18"):
            pass
        items = {"t1": item, "t14": sub, "t15": dict(sub, id="t15"), "t18": dict(sub, id="t18")}
        with open(self.ledger, "w", encoding="utf-8") as f:
            json.dump({"schema": "laiath.subtasks/v1", "next_id": 30, "items": items}, f)

    def tearDown(self):
        self.tmp.cleanup()

    def run_gate(self, agent, prompt, headless=False):
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": agent, "prompt": prompt}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger)
        env.pop("LAIATH_HEADLESS_GOAL", None)
        if headless:
            env["LAIATH_HEADLESS_GOAL"] = "1"
        r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        if r.stdout.strip():
            return json.loads(r.stdout)["hookSpecificOutput"]["permissionDecisionReason"]
        return None

    def write_brief(self, text):
        with open(os.path.join(self.root, self.rel), "w", encoding="utf-8") as f:
            f.write(text)

    def wp3_verdicts(self):
        self.write_brief(self.brief)
        raw = self.run_gate("implement", "WP-BRIEF: /work/laiath/%s\n" % self.rel)
        k = self.brief.index("_(research fills")
        self.write_brief(self.brief[:k] + "Section map done.\nRe-estimate: 44\n\nRe-estimate (final): 44\n")
        decided = self.run_gate("implement", "WP-BRIEF: /work/laiath/%s\n" % self.rel)
        return raw, decided

    def test_wp3_replay(self):
        raw, decided = self.wp3_verdicts()
        mismatch = (0 if raw is not None and "research" in raw else 1) + (0 if decided is None else 1)
        print("REPLAY newtest6 wp3_raw=%s wp3_decided=%s mismatch=%d"
              % ("deny" if raw else "allow", "deny" if decided else "allow", mismatch))
        self.assertEqual(mismatch, 0)

    def test_recorded_runner_sweeps_denied(self):
        with open(os.path.join(self.DIR, "runner_dispatches.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        denied = 0
        for r in rows:
            d = self.run_gate("runner", r["prompt"], headless=True)
            if d is not None and "validation_status.py" in d:
                denied += 1
        print("REPLAY newtest6 runner denied=%d/%d" % (denied, len(rows)))
        self.assertEqual((denied, len(rows)), (3, 3))

    # HOOK-CHANGE-TRIAGE 2026-12-23: executor twin of the recorded runner sweeps (implement-dispatch-gate.py gates agent in ("runner", "executor")); failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff; fixtures newtest6 unchanged; action: test added.
    def test_recorded_runner_sweeps_denied_for_executor(self):
        with open(os.path.join(self.DIR, "runner_dispatches.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        denied = 0
        for r in rows:
            d = self.run_gate("executor", r["prompt"], headless=True)
            if d is not None and "validation_status.py" in d:
                denied += 1
        self.assertEqual((denied, len(rows)), (3, 3))




class TestNewtest7WP2a(unittest.TestCase):
    def test_wp2a_final_reestimate_allows(self):
        with tempfile.TemporaryDirectory() as root:
            rel = ".laiath/tasks/t/wp/WP2a.md"
            p = os.path.join(root, rel)
            os.makedirs(os.path.dirname(p))
            with open(os.path.join(HERE, "fixtures", "newtest7", "WP2a.md"), encoding="utf-8") as f:
                body = f.read()
            with open(p, "w", encoding="utf-8") as f:
                f.write(body)
            payload = {"tool_name": "Agent", "tool_input": {
                "subagent_type": "implement", "description": "d", "prompt": "WP-BRIEF: %s\n" % rel}}
            env = dict(os.environ, CLAUDE_PROJECT_DIR=root)
            r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload), text=True,
                               capture_output=True, env=env)
            self.assertNotIn("re-estimate", r.stdout.lower())


if __name__ == "__main__":
    unittest.main()
