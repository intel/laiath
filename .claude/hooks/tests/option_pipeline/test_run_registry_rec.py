#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run registry recorder (`run-registry-record.py`) and module (`_run_registry.py`): launch/stop rows from captured payload shapes.

Run with: python3 .claude/hooks/tests/run_tests.py --file .claude/hooks/tests/option_pipeline/test_run_registry_rec.py
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook, run_main  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as reg  # noqa: E402
import _subagent_live  # noqa: E402

# HOOK-CHANGE-TRIAGE 2026-12-09 DECLARED lists the new pending_* cases (and test_declared_names counts PendingRowTests); verdict: ADDED
DECLARED = {
    "agent_launch_with_and_without_subtask", "resume_row_from_resumedAgentId", "resume_no_row_main_name_unknown_upward",
    "resume_owner_is_caller_subsubagent", "resume_without_prior_launch_row", "shell_row_backgroundTaskId",
    "shell_row_text_fallback_moved", "shell_non_launch_writes_nothing", "garbage_payload_and_bad_session_id_silent",
    "stop_row_and_interim_stop_skipped", "lifecycle_launch_stop_resume_stop", "lifecycle_launch_interim_stop_final_stop",
    "session_id_same_file_main_subagent_subagentstop", "concurrent_8x200_all_rows_readable", "cap_2mib_skips_launch_rows",
    "rows_under_400_bytes", "sweep_only_old_files", "truncated_last_line_and_stale_rows_skipped",
    "unregistered_recorder_old_rows_ignored",
    "pending_pretool_pending", "pending_subagent_start", "pending_close_rows", "pending_no_out_expiry", "pending_owner_filter", "pending_fail_open",
    "pending_live_rows_omits_pending",
    "pending_moved_shell_task_id_without_text", "pending_workflow_launch_recorded",
}
SID = "sess-1"
A1, A2, A3 = "a0123456789abcdef", "a1111111111111111", "a2222222222222222"
MOVED = ("Command did not complete within its 120s timeout and was moved to the background (ID: bx9a1b2c3). "
         "Output is being written to: /x/tasks/bx9a1b2c3.output")


class Base(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="p18rec-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.mod = load_hook("run-registry-record.py")

    def fire(self, payload, stop_ids=()):
        orig = _subagent_live.stop_live_ids
        _subagent_live.stop_live_ids = lambda *_a, **_k: list(stop_ids)
        try:
            return run_main(self.mod, payload, env={"CLAUDE_PROJECT_DIR": self.root})
        finally:
            _subagent_live.stop_live_ids = orig

    def rows(self, sid=SID):
        return reg.rows(self.root, sid)

    @staticmethod
    def agent(aid, prompt="do it", sid=SID, owner=None, status="async_launched"):
        p = {"session_id": sid, "tool_name": "Agent", "tool_input": {"subagent_type": "debug", "prompt": prompt},
             "tool_response": {"status": status, "agentId": aid}}
        if owner:
            p["agent_id"] = owner
        return p

    @staticmethod
    def send(to, resumed, sid=SID, owner=None):
        tr = {"success": True}
        if resumed:
            tr["resumedAgentId"] = resumed
        p = {"session_id": sid, "tool_name": "SendMessage", "tool_input": {"to": to, "summary": "s", "message": "m"}, "tool_response": tr}
        if owner:
            p["agent_id"] = owner
        return p

    @staticmethod
    def bash(bg=True, task=None, text="", sid=SID):
        tr = {"stdout": text, "stderr": "", "interrupted": False, "isImage": False, "noOutputExpected": False}
        if task:
            tr["backgroundTaskId"] = task
        return {"session_id": sid, "tool_name": "Bash", "tool_input": {"command": "sleep 1", "run_in_background": bg}, "tool_response": tr}

    @staticmethod
    def stop(aid, sid=SID):
        return {"session_id": sid, "hook_event_name": "SubagentStop", "agent_id": aid}


class RecorderTests(Base):
    def test_declared_names(self):
        have = {n[5:] for n in dir(RecorderTests) if n.startswith("test_")} | {n[5:] for n in dir(BoundTests) if n.startswith("test_")}
        # HOOK-CHANGE-TRIAGE 2026-12-09 the declared-name check also counts the PendingRowTests class; verdict: ADDED
        have |= {n[5:] for n in dir(PendingRowTests) if n.startswith("test_")}
        self.assertEqual(have - {"declared_names"}, DECLARED)

    def test_agent_launch_with_and_without_subtask(self):
        self.assertEqual(self.fire(self.agent(A1, "SUBTASK: t3\nwork"))[0], 0)
        self.fire(self.agent(A2))
        self.fire(self.agent(A3, status="completed"))
        r = {x["id"]: x for x in self.rows()}
        self.assertEqual(set(r), {A1, A2})
        self.assertEqual(r[A1]["item"], "t3")
        self.assertNotIn("item", r[A2])
        self.assertEqual((r[A1]["kind"], r[A1]["ev"], r[A1]["owner"]), ("agent", "launch", None))

    def test_resume_row_from_resumedAgentId(self):
        self.fire(self.send("agent-" + A1, A1))
        r = self.rows()
        self.assertEqual((len(r), r[0]["id"], r[0]["via"], r[0]["ev"]), (1, A1, "resume", "launch"))

    def test_resume_no_row_main_name_unknown_upward(self):
        self.fire(self.send("main", None))
        self.fire(self.send("team-lead", A1))
        self.fire(self.send("some-name", None))
        self.fire(self.send("zzzz", None))
        self.fire(self.send(A1, None, owner=A2))
        self.assertEqual(self.rows(), [])

    def test_resume_owner_is_caller_subsubagent(self):
        self.fire(self.send(A3, A3, owner=A2))
        self.assertEqual(self.rows()[0]["owner"], A2)

    def test_resume_without_prior_launch_row(self):
        self.fire(self.send(A1, A1))
        self.assertEqual([x["id"] for x in self.rows()], [A1])

    def test_shell_row_backgroundTaskId(self):
        self.fire(self.bash(True, "bq1w2e3r4"))
        r = self.rows()
        self.assertEqual((r[0]["kind"], r[0]["id"], r[0]["via"]), ("shell", "bq1w2e3r4", "launch"))
        self.assertNotIn("out", r[0])

    def test_shell_row_text_fallback_moved(self):
        self.fire(self.bash(False, None, MOVED))
        r = self.rows()
        self.assertEqual((r[0]["id"], r[0]["via"], r[0]["out"]), ("bx9a1b2c3", "moved", "/x/tasks/bx9a1b2c3.output"))
        self.fire(self.bash(True, None, "Command running in background with ID: bk77. Output is being written to: /y/bk77.output"))
        self.assertEqual(self.rows()[-1]["id"], "bk77")

    # HOOK-CHANGE-TRIAGE 2026-12-10 recorder gap: a timeout-moved shell with empty stdout has only backgroundTaskId (no "background" text) and was dropped; verdict: ADDED
    def test_pending_moved_shell_task_id_without_text(self):
        self.fire(self.bash(False, "bm5n6o7p8", ""))
        r = self.rows()
        self.assertEqual((len(r), r[0]["kind"], r[0]["id"]), (1, "shell", "bm5n6o7p8"))
        self.fire(self.bash(False, None, ""))
        self.assertEqual(len(self.rows()), 1)

    # HOOK-CHANGE-TRIAGE 2026-12-10 recorder gap: Workflow launches (status async_launched, taskId) were never recorded; verdict: ADDED
    def test_pending_workflow_launch_recorded(self):
        ok = {"session_id": SID, "tool_name": "Workflow", "tool_input": {"scriptPath": "w.js", "args": {}},
              "tool_response": {"status": "async_launched", "taskId": "wf1a2b3c4", "taskType": "local_workflow"}}
        self.fire(ok)
        bad = dict(ok, tool_response={"status": "completed", "taskId": "wf9"})
        self.fire(bad)
        r = self.rows()
        self.assertEqual((len(r), r[0]["id"], r[0]["ev"], r[0]["owner"], r[0].get("atype")), (1, "wf1a2b3c4", "launch", None, "workflow"))

    def test_shell_non_launch_writes_nothing(self):
        self.fire(self.bash(False, None, "hello world"))
        self.fire(self.bash(False, None, "this mentions background only"))
        self.fire(self.bash(True, None, "no id anywhere"))
        # check FIX: launch wording mid-output of a foreground command (test run, source listing) is no launch
        self.fire(self.bash(False, None, "ok\n" + MOVED))
        self.fire(self.bash(False, None, 'src: re.compile(r"Command was moved to the background \\(ID:\\s*([\\w-]+)") Output is being written to: x'))
        self.assertEqual(self.rows(), [])

    def test_garbage_payload_and_bad_session_id_silent(self):
        for bad in ("not json", "[]", "{}", json.dumps({"session_id": "../x", "tool_name": "Agent"})):
            old = sys.stdin
            sys.stdin = io.StringIO(bad)
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    try:
                        self.mod.main()
                    except SystemExit as e:
                        self.assertIn(e.code, (0, None))
            finally:
                sys.stdin = old
            self.assertEqual(buf.getvalue().strip(), "")
        for sid in ("../x", "a/b", "", "x" * 121, None):
            self.assertEqual(self.fire(self.agent(A1, sid=sid)), (0, None))
        self.assertFalse(os.path.isdir(reg.runs_dir(self.root)) and os.listdir(reg.runs_dir(self.root)))

    def test_stop_row_and_interim_stop_skipped(self):
        self.fire(self.stop(A1))
        self.fire(self.stop(A2), stop_ids=["b1"])
        r = self.rows()
        self.assertEqual([(x["ev"], x["id"]) for x in r], [("stop", A1)])

    def test_lifecycle_launch_stop_resume_stop(self):
        self.fire(self.agent(A1))
        self.assertIn(A1, reg.live_rows(self.root, SID, None))
        self.fire(self.stop(A1))
        self.assertNotIn(A1, reg.live_rows(self.root, SID, None))
        self.fire(self.send(A1, A1))
        self.assertIn(A1, reg.live_rows(self.root, SID, None))
        self.fire(self.stop(A1))
        self.assertEqual(reg.live_rows(self.root, SID, None), {})

    def test_lifecycle_launch_interim_stop_final_stop(self):
        self.fire(self.agent(A1))
        self.fire(self.stop(A1), stop_ids=["child"])
        self.assertIn(A1, reg.live_rows(self.root, SID, None))
        self.fire(self.stop(A1))
        self.assertEqual(reg.live_rows(self.root, SID, None), {})

    def test_session_id_same_file_main_subagent_subagentstop(self):
        self.fire(self.agent(A1))
        self.fire(self.agent(A2, owner=A1))
        self.fire(self.stop(A2))
        # HOOK-CHANGE-TRIAGE 2026-12-10 the owner=A1 row now goes to <sid>.sub.jsonl,
        # so the stale single-file listing assertion is replaced by the two-file listing; verdict: TEST-WRONG
        self.assertEqual(sorted(os.listdir(reg.runs_dir(self.root))), [SID + ".jsonl", SID + ".sub.jsonl"])
        r = {(x["ev"], x["id"]): x for x in self.rows()}
        self.assertIsNone(r[("launch", A1)]["owner"])
        self.assertEqual(r[("launch", A2)]["owner"], A1)
        self.assertEqual(list(reg.live_rows(self.root, SID, A1)), [])
        self.assertEqual(list(reg.live_rows(self.root, SID, None)), [A1])


class BoundTests(Base):
    def test_concurrent_8x200_all_rows_readable(self):
        if os.name == "nt":
            self.skipTest("POSIX O_APPEND atomicity")
        code = ("import sys,time;sys.path.insert(0,%r);import _run_registry as r\n"
                "w=sys.argv[1]\n"
                "for i in range(200): r.append(%r,%r,{'v':1,'ts':time.time(),'ev':'launch','kind':'shell','id':'w%%s-%%d'%%(w,i),'owner':None})\n"
                % (HOOKS_DIR, self.root, SID))
        ps = [subprocess.Popen([sys.executable, "-I", "-c", code, str(w)]) for w in range(8)]
        for p in ps:
            self.assertEqual(p.wait(timeout=50), 0)
        ids = {x["id"] for x in self.rows()}
        self.assertEqual(ids, {"w%d-%d" % (w, i) for w in range(8) for i in range(200)})

    def test_cap_2mib_skips_launch_rows(self):
        p = reg.path_of(self.root, SID)
        os.makedirs(os.path.dirname(p))
        with open(p, "wb") as f:
            f.write(b"\n" * reg.CAP_BYTES)
        row = {"v": 1, "ts": time.time(), "ev": "launch", "kind": "agent", "id": A1, "owner": None}
        self.assertFalse(reg.append(self.root, SID, row))
        self.assertEqual(os.path.getsize(p), reg.CAP_BYTES)
        self.assertTrue(reg.append(self.root, SID, dict(row, ev="stop")))
        size = os.path.getsize(p)
        self.assertEqual(self.fire(self.agent(A2)), (0, None))
        self.assertEqual(os.path.getsize(p), size)

    def test_rows_under_400_bytes(self):
        long = "z" * 5000
        r = {"v": 1, "ts": time.time(), "ev": "launch", "kind": "shell", "id": "i" * 120, "owner": "o" * 120, "atype": long, "out": long}
        self.assertTrue(reg.append(self.root, SID, r))
        self.assertFalse(reg.append(self.root, SID, dict(r, owner=long, item=long)))
        # HOOK-CHANGE-TRIAGE 2026-12-10 a row with owner "o"*120 is a sub row and is
        # written to <sid>.sub.jsonl, so the file read moves from path_of to sub_path_of; verdict: TEST-WRONG
        with open(reg.sub_path_of(self.root, SID), "rb") as f:
            lines = f.read().split(b"\n")[:-1]
        self.assertEqual(len(lines), 1)
        self.assertTrue(all(len(x) + 1 < 400 for x in lines))

    def test_sweep_only_old_files(self):
        d = reg.runs_dir(self.root)
        os.makedirs(d)
        old, new = [], os.path.join(d, "new.jsonl")
        for i in range(25):
            p = os.path.join(d, "old%d.jsonl" % i)
            open(p, "w").close()
            os.utime(p, (time.time() - 8 * 86400,) * 2)
            old.append(p)
        open(new, "w").close()
        self.assertEqual(reg.sweep(self.root), 20)
        self.assertTrue(os.path.exists(new))
        self.assertEqual(sum(os.path.exists(p) for p in old), 5)

    def test_truncated_last_line_and_stale_rows_skipped(self):
        now = time.time()
        good = {"v": 1, "ts": now, "ev": "launch", "kind": "agent", "id": A1, "owner": None}
        stale = dict(good, id=A2, ts=now - 25 * 3600)
        p = reg.path_of(self.root, SID)
        os.makedirs(os.path.dirname(p))
        with open(p, "w") as f:
            f.write(json.dumps(stale) + "\n" + json.dumps(good) + "\n" + '{"v":1,"ts":1,"ev":"lau')
        self.assertEqual([x["id"] for x in reg.rows(self.root, SID)], [A1])

    def test_unregistered_recorder_old_rows_ignored(self):
        old = time.time() - 30 * 3600
        p = reg.path_of(self.root, SID)
        os.makedirs(os.path.dirname(p))
        with open(p, "w") as f:
            for i in (A1, A2):
                f.write(json.dumps({"v": 1, "ts": old, "ev": "launch", "kind": "agent", "id": i, "owner": None}) + "\n")
        self.assertEqual(reg.rows(self.root, SID), [])
        self.assertEqual(reg.live_rows(self.root, SID, None), {})


class PendingRowTests(Base):
    # HOOK-CHANGE-TRIAGE 2026-12-09 new cases for the pending / start / stop-tool rows, merge and expiry; verdict: ADDED
    @staticmethod
    def pre(tool, tu, bg=True, owner=None):
        p = {"session_id": SID, "hook_event_name": "PreToolUse", "tool_name": tool, "tool_use_id": tu,
             "tool_input": {"command": "sleep 1", "run_in_background": bg} if tool == "Bash" else {"subagent_type": "debug", "prompt": "x"}}
        if owner:
            p["agent_id"] = owner
        return p

    def post(self, payload, tu):
        payload = dict(payload, hook_event_name="PostToolUse", tool_use_id=tu)
        return payload

    def test_pending_pretool_pending(self):
        self.fire(self.pre("Agent", "toolu_1"))
        self.fire(self.pre("Bash", "toolu_2", bg=True))
        self.fire(self.pre("Bash", "toolu_3", bg=False))
        ids = sorted(r["id"] for r in self.rows())
        self.assertEqual(ids, ["tu:toolu_1", "tu:toolu_2"])
        self.assertTrue(all(r["via"] == "pending" for r in self.rows()))
        self.assertEqual(sorted(reg.main_live(self.root, SID)), ["tu:toolu_1", "tu:toolu_2"])
        self.fire(self.post(self.agent(A1), "toolu_1"))            # the launch row closes the pending id of the same call
        self.assertEqual(sorted(reg.main_live(self.root, SID)), [A1, "tu:toolu_2"])
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=time.time() + reg.PENDING_S + 5)), [A1, ])
        self.fire(self.pre("Agent", "toolu_4"))                    # no tool_use_id: nothing written
        p = self.pre("Agent", "x")
        del p["tool_use_id"]
        before = len(self.rows())
        self.fire(p)
        self.assertEqual(len(self.rows()), before)

    def test_pending_live_rows_omits_pending(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate readers must not see a PreToolUse pending row; verdict: ADDED
        self.fire(self.pre("Agent", "toolu_1"))
        self.assertEqual(sorted(reg.main_live(self.root, SID)), ["tu:toolu_1"])     # shadow view keeps it
        self.assertEqual(reg.live_rows(self.root, SID, None), {})                   # gate view omits it
        self.fire(self.post(self.agent(A1), "toolu_1"))                             # the launch row (non-pending) is live for both
        self.assertEqual(sorted(reg.live_rows(self.root, SID, None)), [A1])
        self.assertEqual(sorted(reg.main_live(self.root, SID)), [A1])

    def test_pending_subagent_start(self):
        start = {"session_id": SID, "hook_event_name": "SubagentStart", "agent_id": A2, "agent_type": "debug"}
        self.fire(start)
        r = self.rows()[-1]
        self.assertEqual((r["ev"], r["kind"], r["id"], r["via"], r.get("owner")), ("launch", "agent", A2, "start", None))
        self.assertEqual(reg.main_live(self.root, SID), {})        # owner unknown: not a main-thread run
        self.fire(self.agent(A2, owner=A1))                         # nested launch supplies the owner
        self.assertEqual(reg.main_live(self.root, SID), {})
        self.assertEqual(sorted(reg.live_rows(self.root, SID, A1)), [A2])
        self.fire({"session_id": SID, "hook_event_name": "SubagentStart", "agent_id": A3, "agent_type": "debug"})
        self.fire(self.agent(A3))
        self.fire({"session_id": SID, "hook_event_name": "SubagentStart", "agent_id": A3, "agent_type": "debug"})   # start after launch merges too
        self.assertEqual(sorted(reg.main_live(self.root, SID)), [A3])

    def test_pending_close_rows(self):
        self.fire(self.agent(A1))
        self.fire(self.bash(task="bx1", text=""))
        self.assertEqual(sorted(reg.main_live(self.root, SID)), [A1, "bx1"])
        stop = {"session_id": SID, "hook_event_name": "PostToolUse", "tool_name": "TaskStop", "tool_input": {"task_id": A1},
                "tool_response": {"message": "Successfully stopped task: x", "task_id": A1, "task_type": "local_agent"}}
        self.fire(stop)
        self.assertEqual(self.rows()[-1]["via"], "stop-tool")
        self.assertEqual(sorted(reg.main_live(self.root, SID)), ["bx1"])
        self.fire(dict(stop, tool_input={"task_id": "unknown1"}, tool_response={"task_id": "unknown1"}))   # unknown id: row, nothing breaks
        self.assertEqual(sorted(reg.main_live(self.root, SID)), ["bx1"])
        n = len(self.rows())
        self.fire(dict(stop, tool_response={}))                     # an error result echoes no task_id: no row
        self.fire({"session_id": SID, "hook_event_name": "PostToolUse", "tool_name": "Monitor", "tool_input": {"command": "until x; do :; done"},
                   "tool_response": {"task_id": "m1"}})            # Monitor is not recorded
        self.assertEqual(len(self.rows()), n)

    def _put(self, rows_):
        p = reg.path_of(self.root, SID)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            for r in rows_:
                f.write(json.dumps(dict({"v": 1, "ev": "launch", "owner": None}, **r)) + "\n")

    def test_pending_no_out_expiry(self):
        now = time.time()
        # HOOK-CHANGE-TRIAGE 2026-12-10 NO_OUT_S raised from 7200 to STALE_S; failure was "bold/bout/A1 aged NO_OUT_S+60 now dropped by the 24 h read filter"; verdict: TEST-WRONG (stale value pinned); evidence: a quiet shell seen live for 21.5 h; action: ages re-based on STALE_S
        self._put([{"ts": now - reg.STALE_S - 60, "kind": "shell", "id": "bold"}, {"ts": now - 60, "kind": "shell", "id": "bnew"},
                   {"ts": now - 60, "kind": "shell", "id": "bout", "out": "/nonexistent/x.output"},
                   {"ts": now - 60, "kind": "agent", "id": A1}])
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=now)), sorted(["bnew", "bout", A1]))
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=now + reg.STALE_S + 120)), [])   # 24 h rule untouched

    def test_pending_owner_filter(self):
        now = time.time()
        self._put([{"ts": now, "kind": "agent", "id": A1, "owner": None}, {"ts": now, "kind": "agent", "id": A2, "owner": A1},
                   {"ts": now, "kind": "shell", "id": "bn1", "owner": A2}])
        self.assertEqual(sorted(reg.main_live(self.root, SID, now=now)), [A1])
        self.assertEqual(sorted(reg.live_rows(self.root, SID, A1, now)), [A2])
        self.assertEqual(sorted(reg.live_rows(self.root, SID, A2, now)), ["bn1"])

    def test_pending_fail_open(self):
        for raw in (b"{not json", b"[]", b""):
            r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, "run-registry-record.py")], input=raw,
                               capture_output=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=self.root), timeout=30)
            self.assertEqual(r.returncode, 0)
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, "run-registry-record.py")],
                           input=json.dumps(self.pre("Agent", "t1")).replace('"sess-1"', 'null').encode(),
                           capture_output=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=self.root), timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, b""))
        blocked_root = os.path.join(self.root, "blocked")           # fresh root: self.root/.laiath is already a directory
        os.makedirs(blocked_root)
        blocker = os.path.join(blocked_root, ".laiath")
        with open(blocker, "w") as f:                               # a file where the runs dir parent should be: unwritable
            f.write("x")
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, "run-registry-record.py")],
                           input=json.dumps(self.pre("Agent", "t1")).encode(), capture_output=True,
                           env=dict(os.environ, CLAUDE_PROJECT_DIR=blocked_root), timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, b""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
