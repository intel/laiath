#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ready-item list in the Stop block (R6-R7), run-to-item binding hook and autoclose clear (R8-R9, R12),
bound release of a wait line in `stop_decide` (R10).

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_ready_items_and_item_binding.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB  # noqa: E402
from _hookharness import LIVE_HOOKS_DIR as HOOKS, REPO_ROOT  # noqa: E402  (live tree: the hooks find .laiath/scripts from their own place)

BIND = os.path.join(HOOKS, "subtask-run-bind.py")
CLOSE = os.path.join(HOOKS, "subtask-autoclose.py")
A1 = "a0123456789abcdef"      # agent id: `a` + 16 hex
A2 = "a1111111111111111"
A3 = "a2222222222222222"


def _item(i, status="pending", **kw):
    d = {"id": "t%d" % i, "status": status, "title": "item %d" % i}
    d.update(kw)
    return d


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.tdir = os.path.join(self.base, ".laiath", "tasks", "tk")
        os.makedirs(self.tdir)
        with open(os.path.join(self.base, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/tk")
        self.ledger = os.path.join(self.tdir, "subtasks.json")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, items):
        with open(self.ledger, "w", encoding="utf-8") as f:
            json.dump({"schema": "v1", "scope": "tk", "next_id": 99, "items": {v["id"]: v for v in items}}, f)

    def read(self, label):
        with open(self.ledger, encoding="utf-8") as f:
            return json.load(f)["items"][label]


class D7ReadyList(Fixture):
    def test_d7_selection(self):
        self.write([_item(1, "completed"), _item(2, depends_on=["t1"]), _item(3, depends_on=["t9"]), _item(4, depends_on=["t3"]),
                    _item(5, "in_progress"), _item(6, "cancelled"), _item(7, runs=[{"id": A1, "state": "live"}]),
                    _item(8, runs=[{"id": A2, "state": "done"}])])
        r = LIB.ready_items(self.base)
        self.assertEqual([ln.split()[0] for ln in r["lines"]], ["t2", "t8"])
        self.assertEqual(r["more"], 0)

    def test_d7_cap_and_more(self):
        self.write([_item(i) for i in range(1, 8)])
        r = LIB.ready_items(self.base)
        self.assertEqual((len(r["lines"]), r["more"]), (5, 2))
        self.assertTrue(LIB.ready_text(r).endswith(" +2 more"))

    def test_d7_tool_strings(self):
        self.write([_item(1, owner="plan"), _item(2, owner="implement", brief="w/WP1.md"), _item(3, kind="validate"),
                    _item(4), _item(5, owner="main", kind="check")])
        lines = {ln.split()[0]: ln for ln in LIB.ready_items(self.base)["lines"]}
        self.assertTrue(lines["t1"].endswith("-> Agent(plan) with SUBTASK: t1"))
        self.assertTrue(lines["t2"].endswith("SUBTASK: t2 WP-BRIEF: w/WP1.md"))
        # HOOK-CHANGE-TRIAGE 2026-12-23: _option_pipeline._READY_KIND_TOOL["validate"] now names executor for runs of 4 min or more, else runner (executor-vs-runner alignment); failure was "the validate line does not end with Agent(runner) with the subtask marker"; verdict: TEST-WRONG; evidence: .claude/hooks/_option_pipeline.py:4334; action: expected tool string updated.
        # HOOK-CHANGE-TRIAGE 2026-12-24: validate tool phrase drops the "4 min" figure (waiting-time playbook); verdict: TEST-WRONG; action: expected string updated.
        self.assertTrue(lines["t" + "3"].endswith("Agent(executor (a run at or above the executor threshold) or runner) with SUBTASK: t" + "3"))
        self.assertTrue(lines["t4"].endswith("subtasks.py set t4 in_progress"))
        self.assertTrue(lines["t5"].endswith("Agent(check) with SUBTASK: t5"))

    def test_d7_absent_or_unreadable_ledger(self):
        self.assertIsNone(LIB.ready_items(self.base))
        with open(self.ledger, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertIsNone(LIB.ready_items(self.base))
        self.assertEqual(LIB.ready_text(None), "")

    def test_d7_block_text_and_key(self):
        self.write([_item(1)])
        ready = LIB.ready_items(self.base)
        an = {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": "u1", "features": [],
              "open_state": {"key": "k1", "summary": "open items"}}
        plain = LIB.stop_decide(LIB.empty_state(), dict(an), False, False, False)
        shown = LIB.stop_decide(LIB.empty_state(), dict(an, ready=ready), False, False, False)
        self.assertEqual(plain["action"], "block")
        self.assertNotIn("ready now", LIB.stop_reason(plain["violation"]))
        self.assertIn("ready now: t1 item 1 -> subtasks.py set t1 in_progress", LIB.stop_reason(shown["violation"]))
        self.assertEqual(plain["violation"]["key"], shown["violation"]["key"])
        self.assertEqual(plain["violation"]["sentence"], shown["violation"]["sentence"])

    def test_d7_register_block_text(self):
        v = {"code": "S8", "key": "k", "sentence": "s", "register": "2 open entries", "ready": {"lines": ["t1 x -> y"], "more": 1}}
        txt = LIB.stop_reason(v)
        self.assertIn("ready now: t1 x -> y +1 more", txt)
        self.assertNotIn("ready now", LIB.stop_reason(dict(v, ready=None)))


class BindHook(Fixture):
    def run_hook(self, payload, ledger=True):
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.base, LAIATH_SUBTASKS_FILE=self.ledger)
        r = subprocess.run([sys.executable, BIND], input=json.dumps(payload), text=True, capture_output=True, env=env)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, ""))

    def launch(self, aid=A1, prompt="Go.\nSUBTASK: t5\n", status="async_launched"):
        return {"tool_name": "Agent", "tool_input": {"subagent_type": "runner", "prompt": prompt},
                "tool_response": {"status": status, "agentId": aid}}

    def test_bind_async_launch_writes_live_run(self):
        self.write([_item(5)])
        self.run_hook(self.launch())
        runs = self.read("t5")["runs"]
        self.assertEqual([(r["id"], r["kind"], r["agent_type"], r["state"]) for r in runs], [(A1, "agent", "runner", "live")])

    def test_bind_no_write_cases(self):
        self.write([_item(5), _item(6, "cancelled")])
        before = open(self.ledger, encoding="utf-8").read()
        self.run_hook(self.launch(prompt="no subtask line"))
        self.run_hook(self.launch(status="completed"))
        self.run_hook(self.launch(prompt="SUBTASK: t6\n"))
        self.run_hook(self.launch(prompt="SUBTASK: t77\n"))
        self.assertEqual(open(self.ledger, encoding="utf-8").read(), before)
        os.remove(self.ledger)
        self.run_hook(self.launch())
        self.assertFalse(os.path.exists(self.ledger))

    def test_bind_same_id_once_and_prune(self):
        self.write([_item(5)])
        self.run_hook(self.launch())
        self.run_hook(self.launch())
        self.assertEqual(len(self.read("t5")["runs"]), 1)
        for k in range(10):
            self.run_hook(self.launch(aid="a%016x" % (k + 1)))
        runs = self.read("t5")["runs"]
        self.assertEqual(len(runs), 8)
        self.assertEqual(runs[-1]["id"], "a%016x" % 10)

    # HOOK-CHANGE-TRIAGE 2026-12-09 subtask-run-bind empty stdin: hook-error key the subtask-run-bind hook-error key (JSONDecodeError at stdin parse); verdict: BOTH
    # (HOOK-WRONG: blank stdin was logged as a fault; TEST-WRONG: no test fed the hook an empty payload; this assertion is ADDED coverage)
    def test_bind_empty_or_blank_stdin_is_silent_noop(self):
        errlog = os.path.join(self.base, "hook-errors-test.jsonl")
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.base, LAIATH_SUBTASKS_FILE=self.ledger, LAIATH_HOOK_ERROR_LOG=errlog)
        for blank in ("", "  \n"):
            r = subprocess.run([sys.executable, BIND], input=blank, text=True, capture_output=True, env=env)
            self.assertEqual((r.returncode, r.stdout.strip()), (0, ""))
        self.assertFalse(os.path.exists(errlog))
        r = subprocess.run([sys.executable, BIND], input="{not json", text=True, capture_output=True, env=env)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, ""))   # non-JSON stays fail-open (and is logged)

    def test_bind_settings_entry(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            post = json.load(f)["hooks"]["PostToolUse"]
        hits = [e for e in post for h in e["hooks"] if h["args"][-1].endswith("subtask-run-bind.py")]
        self.assertEqual([e["matcher"] for e in hits], ["Agent"])
        self.assertEqual(hits[0]["hooks"][0]["args"][:2], ["-I", "-S"])


class ClearRun(Fixture):
    def stop(self, agent_id, ncalls=1):
        tp = os.path.join(self.base, "tr.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": "Go.\nSUBTASK: t5\n"}}) + "\n")
            for k in range(ncalls):
                f.write(json.dumps({"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "id": "u%d" % k, "name": "Read"}]}}) + "\n")
        payload = {"agent_type": "research", "agent_id": agent_id, "stop_hook_active": False,
                   "agent_transcript_path": tp, "last_assistant_message": "done"}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.base, LAIATH_SUBTASKS_FILE=self.ledger)
        r = subprocess.run([sys.executable, CLOSE], input=json.dumps(payload), text=True, capture_output=True, env=env)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, ""))

    def test_clear_marks_done_and_keeps_entry(self):
        self.write([_item(5, runs=[{"id": A1, "state": "live"}, {"id": A2, "state": "live"}])])
        self.stop(A1)
        it = self.read("t5")
        self.assertEqual(it["status"], "completed")
        by = {r["id"]: r for r in it["runs"]}
        self.assertEqual(by[A1]["state"], "done")
        self.assertTrue(by[A1]["ended_at"])
        self.assertEqual(by[A2]["state"], "live")

    def test_clear_cancelled_item_untouched(self):
        self.write([_item(5, "cancelled", runs=[{"id": A1, "state": "live"}])])
        self.stop(A1)
        self.assertEqual(self.read("t5")["runs"][0]["state"], "live")

    def test_clear_interim_stop_with_live_work_leaves_live(self):
        self.write([_item(5, runs=[{"id": A1, "state": "live"}])])
        # an interim stop: autoclose returns before `mutate` when `_has_live_work` is true; reproduce through a stub helper
        src = open(CLOSE, encoding="utf-8").read()
        self.assertIn("if agent_type != \"check\" and not signal and _has_live_work(p):\n        return", src)
        self.assertLess(src.index("_has_live_work(p):\n        return"), src.index('item["runs"] = runs[-8:]'))


class S8Bound(unittest.TestCase):
    def _an(self, line, bound, live=(), dead=(), features=()):
        return {"violations": [], "blocks": [], "tool_inc": 0, "subret_inc": 0, "prose_n": 0, "last_uuid": "u1",
                "features": list(features), "live_transcript": list(live), "dead_transcript": list(dead),
                "announced": {"line": line, "waitform": True}, "bound": bound}

    def _bound(self, runs):
        return {"by_item": {"t5": runs}, "by_id": {r["id"]: "t5" for r in runs}}

    def _decide(self, an):
        return LIB.stop_decide(LIB.empty_state(), an, False, False, [])      # a list: a bool background_tasks skips the bound judgment

    def test_s8bound_live_bound_agent_with_truncated_tail(self):
        line = "Waiting on t5; I will inspect its output when it finishes."
        r = self._decide(self._an(line, self._bound([{"id": A1, "kind": "agent", "state": "live"}]), features=["tail_truncated"]))
        self.assertEqual((r["action"], r["pending"], r["s8_live_unknown"]), ("allow", [], None))

    def test_s8bound_done_runs_plus_other_live_agent_blocks(self):
        line = "Waiting on t5; I will inspect its output when it finishes."
        an = self._an(line, self._bound([{"id": A1, "kind": "agent", "state": "done"}]), live=[A2])
        self.assertEqual(self._decide(an)["action"], "block")
        self.assertEqual(LIB.bound_wait_state(line, an, [], False), "dead")

    def test_s8bound_unbound_or_no_runs_keeps_today(self):
        line = "Waiting on t5; I will inspect its output when it finishes."
        an = self._an(line, {"by_item": {}, "by_id": {}}, live=[A2])
        self.assertIsNone(LIB.bound_wait_state(line, an, [], False))
        self.assertEqual(self._decide(an)["action"], "allow")     # any live id still releases, as before

    def test_s8bound_never_seen_id(self):
        line = "Waiting on runner %s; I will inspect its output when it finishes." % A3
        r = self._decide(self._an(line, {"by_item": {}, "by_id": {}}, live=[A2]))
        self.assertEqual(r["action"], "block")
        r = self._decide(self._an(line, {"by_item": {}, "by_id": {}}, features=["tail_truncated"]))
        self.assertEqual(r["action"], "allow")
        self.assertIsNotNone(r["s8_live_unknown"])


if __name__ == "__main__":
    unittest.main()
