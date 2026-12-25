#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for debug-capture-gate.py (V02): the capture-first SubagentStop gate for `debug`.

    python <this file>

Every case drives the hook as registered (`python -I -S <hook>`) against a scratch repo
(CLAUDE_PROJECT_DIR) and a scratch transcript. Each hook run is one subprocess call; the only loop
that repeats a run is bounded by `range(3)` in test_unmet_blocks_every_stop.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from _hookharness import HOOKS_DIR, _scratch_repo

HOOK = os.path.join(HOOKS_DIR, "debug-capture-gate.py")
CAP_NAME = "V10-20261031T135151Z-capture"
LIVENESS = "runs/V10-20261031T135151Z-liveness.jsonl"
PROMPT = ("Debug the V10 FAIL. .laiath/tasks/t1 run log runs/V10-20261031T135151Z.log\n"
          "[validation_status] TIMEOUT after 2520s state=quiet-progressing; no stuck evidence; "
          "process tree killed")
SRC_LINE = "    LIVE-CAPTURE kind=<k> status=<s> dir=<DIR|-> summary=<DIR>/summary.json|- reason=<token|-> [pid=<pid>]"


def user(text, meta=False):
    rec = {"type": "user", "message": {"role": "user", "content": text}}
    if meta:
        rec.update({"isMeta": True, "origin": {"kind": "coordinator"}})
    return rec


def use(tid, name, inp):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": tid, "name": name, "input": inp}]}}


def result(tid, text):
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": tid, "content": text}]}}


def handback(msg):
    return use("hb", "SubagentHandback", {"message": msg})


EDIT = use("e1", "Edit", {"file_path": "src/fix.py", "old_string": "a", "new_string": "b"})
READ_LIVENESS = use("r0", "Read", {"file_path": LIVENESS})
READ_CAPTURE = use("r1", "Read", {"file_path": "G:/x/runs/" + CAP_NAME + "/summary.json"})
SNAP = "python skills/debug/live_capture/proc_snapshot.py hang --case-tag t --out runs/" + CAP_NAME


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = _scratch_repo()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.work = self._tmp.name
        self.scratch_tmp = os.path.join(self.work, "systmp")
        os.makedirs(self.scratch_tmp)
        task = os.path.join(self.root, ".laiath", "tasks", "t1")
        os.makedirs(task)
        with open(os.path.join(task, "validation-testset.yaml"), "w", encoding="utf-8") as f:
            f.write("cases:\n  - id: V10\n    provenance: {pid: new/unit}\n")
        rec = {"case": "V10", "timestamp": "2026-10-31T13:51:51+00:00",
               "inconclusive_reason": "timeout-no-stuck-evidence:quiet-progressing",
               "capture": [{"kind": "hang", "dir": "runs/" + CAP_NAME}]}
        with open(os.path.join(task, "validation-runs.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.task = task

    def hook(self, records, prompt=PROMPT, agent="debug", active=False, env_extra=None, raw=False):
        tp = os.path.join(self.work, "agent-a1.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            for r in ([user(prompt)] + list(records)):
                f.write(json.dumps(r) + "\n")
        payload = {"agent_type": agent, "agent_id": "a1", "stop_hook_active": active,
                   "agent_transcript_path": tp, "last_assistant_message": ""}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, TMP=self.scratch_tmp,
                   TEMP=self.scratch_tmp, TMPDIR=self.scratch_tmp, **(env_extra or {}))
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), text=True,
                           capture_output=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        if raw:
            return r.stdout
        return json.loads(r.stdout) if r.stdout.strip() else None

    def assertBlocks(self, out, *needles):
        self.assertIsNotNone(out)
        self.assertEqual(out.get("decision"), "block")
        # HOOK-CHANGE-TRIAGE hook-message-contract: debug-capture-gate.py dropped its user-only
        # systemMessage; failure was KeyError 'systemMessage' / "[DEBUG CAPTURE-FIRST] prefix"; verdict: TEST-WRONG
        # (pinned the removed user-only notice; the block facts stay asserted on `reason`); evidence: SID-009 M3,
        # debug-capture-gate.py main() print; action: test edited.
        self.assertNotIn("systemMessage", out)
        self.assertTrue(out["reason"].strip())
        for n in needles:
            self.assertIn(n, out["reason"])


class TestDebugCaptureGate(Base):
    def test_v10_series_only_blocks(self):
        out = self.hook([READ_LIVENESS, EDIT, handback("cause not yet pinned: CPU-pool join timeout")])
        self.assertBlocks(out, "timeout", "V10", CAP_NAME, "(a)", "(e)")

    def test_allow_ways(self):
        waiting = "WAITING ON EXPERIMENT exp-1 - graph\nproc_snapshot.py hang --case-tag t --out d"
        graph = os.path.join(self.task, "debug-graph.json")
        with open(graph, "w", encoding="utf-8") as f:
            json.dump({"experiments": [{"id": "exp-1", "command": SNAP, "status": "done",
                                        "raw_data_path": "runs/exp-1.log"}]}, f)
        rows = {
            "capture-dir-read": ([READ_CAPTURE, EDIT, handback("fix")], PROMPT),
            "own-proc-snapshot": ([use("b1", "Bash", {"command": SNAP}),
                                   result("b1", "LIVE-CAPTURE kind=hang status=ok dir=runs/" + CAP_NAME
                                          + " summary=runs/" + CAP_NAME + "/summary.json reason=- pid=7"),
                                   EDIT, handback("fix")], PROMPT),
            "waiting-on-experiment": ([READ_LIVENESS, handback(waiting)], PROMPT),
            "resumed-leg-after-waiting": ([handback(waiting),
                                           user("The coordinator sent a message while you were working:\n"
                                                "SUBTASK: t9. experiment done", meta=True),
                                           EDIT, handback("fix")], PROMPT),
            "graph-done-with-raw-data": ([EDIT, handback("fix")], PROMPT + "\nGraph: " + graph),
            "refused-report": ([READ_LIVENESS, handback(
                "no live process left\nCAPTURE-FIRST-UNMET: server already gone\n"
                "NEXT: debug V10 runs/V10-20261031T135151Z.log")], PROMPT),
        }
        for name, (records, prompt) in rows.items():
            with self.subTest(way=name):
                self.assertIsNone(self.hook(records, prompt=prompt))

    def test_proc_snapshot_source_read_blocks(self):
        rows = {
            "grep": ("grep -n hang skills/debug/live_capture/proc_snapshot.py", "19:" + SRC_LINE),
            "cat": ("cat skills/debug/live_capture/proc_snapshot.py", SRC_LINE),
            "help": ("python skills/debug/live_capture/proc_snapshot.py hang --help",
                     "usage: proc_snapshot.py hang\n" + SRC_LINE),
        }
        for name, (cmd, res) in rows.items():
            with self.subTest(read=name):
                out = self.hook([use("b1", "Bash", {"command": cmd}), result("b1", res), EDIT,
                                 handback("fix")])
                self.assertBlocks(out, "timeout")

    def test_prose_hang_no_trigger_allows(self):
        prose = "The case hung, then timed out with a TIMEOUT and looks like a deadlock; hang suspected."
        self.assertIsNone(self.hook([READ_LIVENESS, EDIT, handback("fix")], prompt=prose))

    def test_evidence_after_edit_blocks(self):
        multi = use("e2", "MultiEdit", {"file_path": "src/fix.py",
                                        "edits": [{"old_string": "a", "new_string": "b"}]})
        for name, first in (("Edit", EDIT), ("MultiEdit", multi)):
            with self.subTest(edit=name):
                self.assertBlocks(self.hook([first, READ_CAPTURE, handback("fix")]), "timeout")
        graph_write = use("w1", "Write", {"file_path": "G:/x/.laiath/tasks/t1/debug-graph.json",
                                          "content": "{\"experiments\": []}"})
        with self.subTest(edit="debug-graph.json write is not an edit"):
            self.assertIsNone(self.hook([graph_write, READ_CAPTURE, EDIT, handback("fix")]))

    def test_testset_wrong_without_capture_blocks(self):
        out = self.hook([READ_LIVENESS, handback(
            "est_min is too short\nNEXT: plan TESTSET-WRONG V10 raise est_min")])
        self.assertBlocks(out, "V10")

    def test_unmet_blocks_every_stop(self):
        records = [READ_LIVENESS, EDIT, handback("fix")]
        last = None
        for _ in range(3):  # bounded: three stops, each one hook subprocess
            last = self.hook(records, active=True)
            self.assertBlocks(last)
            self.assertRegex(last["reason"].split("\n")[0], r"^debug-capture-gate: blocked again \(CAPTURE-FIRST\) \u2014 ")
            self.assertTrue(last["reason"].split("\n")[1].startswith("NEXT: "), last["reason"][:200])
        self.assertEqual(os.listdir(self.scratch_tmp), [])
        lines = last["reason"].splitlines()
        i0 = next(i for i, ln in enumerate(lines) if ln.startswith("CAPTURE-FIRST-UNMET:"))
        two_lines = "\n".join(lines[i0:i0 + 2])
        self.assertIn("NEXT: debug V10", two_lines)
        self.assertIsNone(self.hook([READ_LIVENESS, handback(two_lines)], active=True))

    def test_tree_unread_claim_blocks_once_and_allowed_forms_pass(self):
        plain = "no trigger here: a plain bug"
        claim = "## Debug Report\n### Symptom Routing\n- Tree read: yes\n- Branch matched: A"
        na = "## Debug Report\n### Symptom Routing\n- Tree read: N/A - build/compile error\n- Branch matched: N/A"
        tree = use("t1", "Read", {"file_path": "skills/debug/debug_decision_tree/SKILL.md"})
        cat = use("t2", "Bash", {"command": "cat skills/debug/debug_decision_tree/branches/branch-a.md"})
        out = self.hook([EDIT, handback(claim)], prompt=plain)
        self.assertBlocks(out, "TREE-UNREAD", "Tree read: yes", "NEXT:")
        self.assertIsNone(self.hook([EDIT, handback(claim)], prompt=plain, active=True))  # shown once
        for name, recs in (("read", [tree, EDIT, handback(claim)]), ("cat", [cat, EDIT, handback(claim)]),
                           ("na", [EDIT, handback(na)]), ("no-claim", [EDIT, handback("fixed it")]),
                           ("waiting", [handback("WAITING ON EXPERIMENT exp-1 - graph")])):
            with self.subTest(allowed=name):
                self.assertIsNone(self.hook(recs, prompt=plain))

    # HOOK-CHANGE-TRIAGE 2026-11-28: debug-capture-gate.py blocks once (TREE-UNREAD) a full report with no Tree read line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, debug-capture-gate.py; this test only adds checks; action: test added.
    def test_full_report_without_a_tree_read_line_blocks_once(self):
        plain = "no trigger here: a plain bug"
        missing = "## Debug Report: x\n### Symptom Routing\n- Branch matched: A\n### Fix Applied\nnone"
        out = self.hook([EDIT, handback(missing)], prompt=plain)
        self.assertBlocks(out, "TREE-UNREAD", "no `Tree read:` line", "NEXT:")
        self.assertIsNone(self.hook([EDIT, handback(missing)], prompt=plain, active=True))  # shown once
        with_na = missing.replace("- Branch matched", "- Tree read: N/A - root cause already pinned: x\n- Branch matched")
        for name, recs in (("na-line", [EDIT, handback(with_na)]),
                           ("short-return", [EDIT, handback("Verdict: fixed\nNEXT: build-ult wp/WP1.md")])):
            with self.subTest(allowed=name):
                # HOOK-CHANGE-TRIAGE 2026-11-28: debug-capture-gate.py blocks once (TREE-UNREAD) a full report with no Tree read line; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, debug-capture-gate.py; this test only adds checks; action: test added.
                self.assertIsNone(self.hook(recs, prompt=plain))

    def test_non_debug_ignored(self):
        for agent in ("implement", "check"):
            with self.subTest(agent=agent):
                self.assertIsNone(self.hook([READ_LIVENESS, EDIT, handback("fix")], agent=agent))

    def test_fail_open_on_error(self):
        log = os.path.join(self.work, "errors.jsonl")
        out = self.hook([READ_LIVENESS, EDIT, handback("fix")], raw=True,
                        env_extra={"LAIATH_HOOK_FAULT": "debug-capture-gate", "LAIATH_HOOK_ERROR_LOG": log})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR debug-capture-gate' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); the fault log below is asserted; action: test edited.
        self.assertEqual(out, "")
        with open(log, encoding="utf-8") as f:
            self.assertEqual(json.loads(f.readline())["hook"], "debug-capture-gate")


if __name__ == "__main__":
    unittest.main(verbosity=1)
