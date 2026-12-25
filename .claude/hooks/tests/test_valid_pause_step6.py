#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`headless-goal-guard` gets NO `_valid_pause` call. Pins the G2 inversion and the guard's
unchanged hard blocks on real transcripts, real job files and the guard run as a subprocess (no mock of `_valid_pause`,
`_subagent_live`, the guard or time).
Reachability: no pause kind is honoured by `headless-goal-guard`; it is a hard backstop that consults nothing.
Every spawn below is bounded: each guard run is one `subprocess.run(timeout=30)`; the live job child sleeps 60 s at most and is
killed in cleanup; no loop spawns anything.
Run with: python3 .claude/hooks/tests/run_tests.py --file test_valid_pause_step6.py
"""
from __future__ import annotations

import ast
import datetime
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _valid_pause as VP  # noqa: E402

GUARD = os.path.join(HOOKS_DIR, "headless-goal-guard.py")
SID = "sess-vp6"


def iso(age_s):
    return (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=age_s)).isoformat()


def shell_launch(tid, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + tid, "content": "Command running in background with ID: %s" % tid}]}}


def agent_launch(aid, age=5):
    return {"type": "user", "timestamp": iso(age), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tu-" + aid,
         "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}


def user_text(text):
    return {"type": "user", "timestamp": iso(1), "message": {"role": "user", "content": text}}


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.tp = os.path.join(self.root, "proj", SID + ".jsonl")
        os.makedirs(os.path.dirname(self.tp))

    def write(self, *recs):
        with open(self.tp, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def payload(self, bg, stop_hook_active=False):
        return {"session_id": SID, "cwd": self.root, "transcript_path": self.tp, "hook_event_name": "Stop",
                "stop_hook_active": stop_hook_active, "background_tasks": bg}

    def guard(self, bg, ceiling=None, inside=None, stop_hook_active=False):
        env = {k: v for k, v in os.environ.items()
               if k not in ("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", "LAIATH_VS_JOB", "LAIATH_HEADLESS_GOAL", "CLAUDE_PROJECT_DIR")}
        env["LAIATH_HEADLESS_GOAL"] = "1"
        env["CLAUDE_PROJECT_DIR"] = self.root
        if ceiling is not None:
            env["CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS"] = ceiling
        if inside is not None:
            env["LAIATH_VS_JOB"] = inside
        r = subprocess.run([sys.executable, "-I", "-S", GUARD], input=json.dumps(self.payload(bg, stop_hook_active)), text=True,
                           capture_output=True, timeout=30, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip()

    def job(self, pid, exit_code=None, name=".validation-job.json"):
        tdir = os.path.join(self.root, ".laiath", "tasks", "t1")
        os.makedirs(tdir, exist_ok=True)
        with open(os.path.join(tdir, name), "w") as f:
            json.dump({"pid": pid, "argv": ["run"], "log": "runs/job.log", "case": "V1", "exit_code": exit_code, "ended_at": None}, f)

    def live_pid(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # bounded: 60 s, killed in cleanup
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p.pid

    def pause(self, role, bg):
        return VP.valid_pause(self.payload(bg), role, base=self.root)


AGENT = [{"id": "agt1", "type": "local_agent", "status": "running", "agent_type": "runner"}]
SHELL = [{"id": "sh1", "type": "shell", "status": "running", "command": "sleep 90"}]


class Step6(Base):
    def test_1_shell_inversion(self):
        self.write(shell_launch("sh1"))
        p = self.pause("main", SHELL)
        self.assertEqual((p.kind, p.ids), ("live-shell", ("sh1",)))      # live set is non-empty for main
        self.assertIsNone(self.pause("main-headless", SHELL))             # G2 inversion
        d = json.loads(self.guard(SHELL))
        self.assertEqual(d["decision"], "block")
        self.assertIn("stop-shell-running", d["reason"])
        # HOOK-CHANGE-TRIAGE valid-pause-step6-pins: the guard blocks a live shell also on a re-stop (stop_hook_active true); verdict: ADDED;
        # evidence: headless-goal-guard.py:226 blocks even when stop_hook_active is true; action: subcase added (register row CF:381).
        d = json.loads(self.guard(SHELL, stop_hook_active=True))
        self.assertEqual(d["decision"], "block")
        self.assertIn("stop-shell-running", d["reason"])

    def test_2_agent_guard_passes(self):
        self.write(agent_launch("agt1"))
        p = self.pause("main-headless", AGENT)
        self.assertEqual((p.kind, p.ids), ("live-agent", ("agt1",)))
        self.assertEqual(self.guard(AGENT), "")

    def test_3_validation_job(self):
        self.write(user_text("go"))                                       # no agent launch: the job is the only live thing
        pid = self.live_pid()
        self.job(pid)
        # no agent in the payload: live set empty for agents; the job is the only live thing
        p = self.pause("main-headless", [])
        self.assertEqual((p.kind, p.ids), ("validation-job", ("t1",)))
        d = json.loads(self.guard([]))
        self.assertEqual(d["decision"], "block")
        self.assertIn("stop-validation-job", d["reason"])
        self.write(user_text("go"), agent_launch("agt1"))                 # now a live agent exists in transcript and payload
        # with a running agent: the pause is live-agent, the guard still blocks without the ceiling env (no new release)
        self.assertEqual(self.pause("main-headless", AGENT).kind, "live-agent")
        d = json.loads(self.guard(AGENT))
        self.assertIn("stop-validation-job", d["reason"])
        # the one existing release: running agent AND ceiling "0"
        self.assertEqual(self.guard(AGENT, ceiling="0"), "")
        # ceiling "0" without a running agent does not release
        self.assertIn("stop-validation-job", json.loads(self.guard([], ceiling="0"))["reason"])
        # inside-job skip: identity equals the env
        self.assertEqual(self.guard([], inside="%d:" % pid), "")

    def test_3c_secondary_box_job(self):
        self.write(user_text("go"))
        self.job(self.live_pid(), name=".validation-job.lnl.json")       # only the lnl box marker exists
        p = self.pause("main-headless", [])
        self.assertEqual((p.kind, p.ids), ("validation-job", ("t1",)))
        self.assertIn("stop-validation-job", json.loads(self.guard([]))["reason"])

    def test_3b_finished_job(self):
        self.write(user_text("go"))
        self.job(self.live_pid(), exit_code=0)
        self.assertIsNone(self.pause("main-headless", []))
        self.assertEqual(self.guard([]), "")

    def test_4_single_source(self):
        fn = VP._live_job_import()
        self.job(self.live_pid())
        spec = importlib.util.spec_from_file_location("hgg_s6", GUARD)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # HOOK-CHANGE-TRIAGE valid-pause-step6-pins: the imported function is the guard's own `_live_job` (same source file,
        # same code object by value), not only a file-name suffix; verdict: TEST-WRONG; evidence: register row CF:380 (co_filename
        # suffix only); action: stronger pin; the replace() line is the positive control that the code-object comparison can fail.
        self.assertTrue(os.path.samefile(fn.__code__.co_filename, GUARD))
        self.assertEqual((fn.__name__, fn.__code__), ("_live_job", mod._live_job.__code__))
        self.assertNotEqual(fn.__code__, mod._live_job.__code__.replace(co_firstlineno=fn.__code__.co_firstlineno + 1))
        data = {"cwd": self.root}
        old = os.environ.pop("CLAUDE_PROJECT_DIR", None)
        old_in = os.environ.pop("LAIATH_VS_JOB", None)
        try:
            a, b = fn(data), mod._live_job(data)
        finally:
            for k, v in (("CLAUDE_PROJECT_DIR", old), ("LAIATH_VS_JOB", old_in)):
                if v is not None:
                    os.environ[k] = v
        self.assertEqual(a["_task_dir"], "t1")
        self.assertEqual(a["_task_dir"], b["_task_dir"])
        self.assertIn("task %s," % a["_task_dir"], json.loads(self.guard([]))["reason"])

    def test_5_no_valid_pause_call(self):
        with open(GUARD, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        bad = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                bad += [a.name for a in n.names if "valid_pause" in a.name]
            elif isinstance(n, ast.ImportFrom):
                if "valid_pause" in (n.module or "") or any("valid_pause" in a.name for a in n.names):
                    bad.append(n.module)
            elif isinstance(n, ast.Call):
                fn = n.func
                name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if "valid_pause" in name:
                    bad.append(name)
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
