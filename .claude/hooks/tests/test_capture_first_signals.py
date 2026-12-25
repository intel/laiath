#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the capture-first triggers of debug-capture-gate.py (V15, plan.md 16.4).

    python <this file>

Each case drives the hook as registered (`python -I -S <hook>`) against a scratch repo
(CLAUDE_PROJECT_DIR) and a scratch transcript, reusing the builders of test_debug_capture_gate.
One hook subprocess per call; the only loops are the bounded `subTest` tables below.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest

import test_debug_capture_gate as tdg

LOG_REL = ".laiath/tasks/t1/runs/V10-20261031T191235Z.log"
TIMEOUT_LINE = ("[validation_status] TIMEOUT after 2520s state=quiet-progressing; no stuck evidence; "
                "process tree killed")
JOIN_LINE = "cpu_pool join_timeouts=1 join_us_max=20000 latched=1 (CPU-pool join timeout at rows=6)"
DISPATCH = "Debug the V10 FAIL. .laiath/tasks/t1"
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
LIVE = tdg.result("b1", "LIVE-CAPTURE kind=hang status=ok dir=runs/V10-cap summary=runs/V10-cap/summary.json reason=- pid=7")


class NoRecord(tdg.Base):
    """Base without the V10 run record, so only the signals under test can arm the gate."""

    log_text = TIMEOUT_LINE + "\n"

    def setUp(self):
        super().setUp()
        os.remove(os.path.join(self.task, "validation-runs.jsonl"))
        runs = os.path.join(self.task, "runs")
        os.makedirs(runs)
        with open(os.path.join(runs, "V10-20261031T191235Z.log"), "w", encoding="utf-8") as f:
            f.write(self.log_text)


class TestCaptureFirstSignals(NoRecord):
    def test_own_run_log_timeout_triggers(self):
        read_abs = tdg.use("r2", "Read", {"file_path": self.task.replace("\\", "/") + "/runs/V10-20261031T191235Z.log"})
        rows = {
            "bash-cat-run-log": [tdg.use("b1", "Bash", {"command": "cat " + LOG_REL}),
                                 tdg.result("b1", "start\n" + TIMEOUT_LINE)],
            "read-run-log": [read_abs, tdg.result("r2", TIMEOUT_LINE)],
            "validation-status-run": [
                tdg.use("b2", "Bash", {"command": "python .laiath/scripts/validation_status.py run "
                                                  ".laiath/tasks/t1 V10"}),
                tdg.result("b2", TIMEOUT_LINE)],
        }
        for name, recs in rows.items():
            with self.subTest(source=name):
                out = self.hook(recs + [tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH)
                self.assertBlocks(out, "timeout")
        with self.subTest(source="user-line-in-own-log"):
            out = self.hook([tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH + "\nLog tail:\n  " + TIMEOUT_LINE)
            self.assertBlocks(out, "timeout")

    def test_join_timeouts_no_trigger(self):
        with open(os.path.join(self.task, "runs", "V10-20261031T191235Z.log"), "w", encoding="utf-8") as f:
            f.write(JOIN_LINE + "\n")  # a run log with only the join/deadline miss
        recs = [tdg.use("b1", "Bash", {"command": "cat " + LOG_REL}), tdg.result("b1", JOIN_LINE),
                tdg.EDIT, tdg.handback("fix")]
        self.assertIsNone(self.hook(recs, prompt=DISPATCH + "\n" + JOIN_LINE))

    def test_other_build_quoted_line_no_trigger(self):
        other = "[validation_status] STUCK state=stuck-io (build #79)"
        recs = [tdg.use("b1", "Bash", {"command": "cat G:/other/build79/runs/V10.log"}),
                tdg.result("b1", other + "\n" + TIMEOUT_LINE), tdg.EDIT, tdg.handback("fix")]
        # the quoted lines are in no file of this task's runs/, and the tool did not read this task's runs/
        self.assertIsNone(self.hook(recs, prompt=DISPATCH + "\n" + other + "\nBuild 79 said: "
                                    + TIMEOUT_LINE.replace("2520", "9999")))

    def test_source_read_no_trigger(self):
        src = "    print('[validation_status] TIMEOUT after %ds' % s)  # state=suspect\n"
        rows = {
            "read-source": [tdg.use("r3", "Read", {"file_path": ".laiath/scripts/validation_status.py"}),
                            tdg.result("r3", src)],
            "grep-source": [tdg.use("b3", "Bash", {"command": "grep -n TIMEOUT .laiath/scripts/validation_status.py"}),
                            tdg.result("b3", "6806:" + src)],
        }
        for name, recs in rows.items():
            with self.subTest(source=name):
                self.assertIsNone(self.hook(recs + [tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH))

    def test_resume_leg_trigger_blocks(self):
        resume = tdg.user("The coordinator sent a message while you were working:\n"
                          "SUBTASK: t9. the run ended:\n" + TIMEOUT_LINE, meta=True)
        self.assertIsNone(self.hook([tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH))  # first leg alone: no signal
        out = self.hook([resume, tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH)
        self.assertBlocks(out, "timeout")
        recs = [resume, tdg.use("b1", "Bash", {"command": "cat " + LOG_REL}), tdg.result("b1", TIMEOUT_LINE),
                tdg.EDIT, tdg.handback("fix")]
        self.assertBlocks(self.hook(recs, prompt=DISPATCH), "timeout")


class TestTeammateAndRawGraph(NoRecord):
    def _graph(self, entries, name="debug-graph-2.json"):
        content = json.dumps({"bug": "V10", "experiments": entries})
        return tdg.use("g1", "Write", {"file_path": name, "content": content})

    def _teammate(self, name, records, prompt=DISPATCH + "\n" + TIMEOUT_LINE):
        """One TeammateIdle hook subprocess; returns the CompletedProcess (exit code and stderr are read)."""
        tp = os.path.join(self.work, "teammate.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            for r in [tdg.user(prompt)] + list(records):
                f.write(json.dumps(r) + "\n")
        payload = {"hook_event_name": "TeammateIdle", "teammate_name": name, "transcript_path": tp,
                   "session_id": "s1", "cwd": self.root}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, TMP=self.scratch_tmp,
                   TEMP=self.scratch_tmp, TMPDIR=self.scratch_tmp)
        return subprocess.run([sys.executable, "-I", "-S", tdg.HOOK], input=json.dumps(payload), text=True,
                              capture_output=True, env=env, timeout=60)

    def test_teammate_idle_blocks_exit2(self):
        r = self._teammate("debugger", [tdg.EDIT])
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("debug-capture-gate: blocked (CAPTURE-FIRST)", r.stderr)
        self.assertIn("timeout", r.stderr)
        self.assertEqual(r.stdout.strip(), "")
        with self.subTest(met="own-proc-snapshot"):
            r = self._teammate("debugger", [tdg.use("b1", "Bash", {"command": tdg.SNAP}), LIVE, tdg.EDIT])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stderr.strip(), "")

    def test_teammate_non_debug_ignored(self):
        r = self._teammate("reviewer", [tdg.EDIT])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip() + r.stderr.strip(), "")

    def test_raw_graph_entry_blocks(self):
        entries = [
            {"id": "exp-1", "command": tdg.SNAP, "status": "pending"},
            {"id": "exp-2", "command": "python repro.py --rows 6", "status": "pending"},
            {"id": "exp-3", "command": "cat runs/V10.log", "status": "pending", "launches": False},
            {"id": "exp-4", "command": "python old.py", "status": "done", "raw_data_path": "x"},
        ]
        recs = [tdg.use("b1", "Bash", {"command": tdg.SNAP}), LIVE, self._graph(entries), tdg.handback("fix")]
        out = self.hook(recs, prompt=DISPATCH + "\n" + TIMEOUT_LINE)
        self.assertBlocks(out, "RAW-EXPERIMENT exp-2")
        for other in ("exp-1", "exp-3", "exp-4"):
            self.assertNotIn("RAW-EXPERIMENT " + other, out["reason"])
        with self.subTest(source="graph-file-on-disk"):
            disk = os.path.join(self.task, "debug-graph-2.json")
            with open(disk, "w", encoding="utf-8") as f:
                json.dump({"experiments": [{"id": "exp-9", "command": "./run_server.sh", "status": "running"}]}, f)
            w = tdg.use("g2", "Edit", {"file_path": disk.replace("\\", "/"), "old_string": "a", "new_string": "b"})
            out = self.hook([tdg.use("b1", "Bash", {"command": tdg.SNAP}), LIVE, w, tdg.handback("fix")],
                            prompt=DISPATCH + "\n" + TIMEOUT_LINE)
            self.assertBlocks(out, "RAW-EXPERIMENT exp-9")

    def test_wrapped_graph_entry_allows(self):
        entries = [
            {"id": "exp-1", "command": tdg.SNAP, "status": "pending"},
            {"id": "exp-2", "command": "python .laiath/scripts/validation_status.py exec .laiath/tasks/t1 "
                                       "--tag x --cap-min 5 -- python repro.py", "status": "pending"},
            {"id": "exp-3", "command": "python .laiath/scripts/validation_status.py run .laiath/tasks/t1 V10",
             "status": "running"},
            {"id": "exp-4", "command": "grep join runs/V10.log", "status": "pending", "launches": False},
        ]
        recs = [tdg.use("b1", "Bash", {"command": tdg.SNAP}), LIVE, self._graph(entries), tdg.handback("fix")]
        self.assertIsNone(self.hook(recs, prompt=DISPATCH + "\n" + TIMEOUT_LINE))

    def test_settings_teammate_registration(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            entries = json.load(f)["hooks"]["TeammateIdle"]
        found = [h for m in entries for h in m.get("hooks", [])
                 if "debug-capture-gate.py" in " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])
                 and "-I -S" in " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])]
        self.assertEqual(len(found), 1, entries)
        self.assertIsNone(re.search(r"\S", "".join(m.get("matcher", "") for m in entries)))


MOMENT_DIR = "runs/V10-20261031T191235Z-capture/moment"
MOMENT_OK = ("[validation_status] CAPTURE kind=moment status=ok dir=" + MOMENT_DIR
             + " reason=engine signals=1 moments=1 sites=cpu_expert.join")
FAILED_REASON = "engine-failed:cpu_expert.join:panic"
MOMENT_FAILED = ("[validation_status] CAPTURE kind=moment status=failed dir=" + MOMENT_DIR + " reason="
                 + FAILED_REASON + " signals=1 moments=0 sites=cpu_expert.join")
READ_DUMP = tdg.use("rd", "Read", {"file_path": ".laiath/tasks/t1/" + MOMENT_DIR + "/moment-1.txt"})


def atext(text):
    return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}


class TestMomentGate(NoRecord):
    """D44 dump-cite gate and D46 TIMEOUT-SIGNAL trigger (plan.md 17.5)."""

    log_text = MOMENT_OK + "\n"
    _teammate = TestTeammateAndRawGraph._teammate

    def _log(self, text):
        with open(os.path.join(self.task, "runs", "V10-20261031T191235Z.log"), "w", encoding="utf-8") as f:
            f.write(text + "\n")

    def test_moment_line_triggers_and_dump_read_meets(self):
        prompt = DISPATCH + "\n" + MOMENT_OK
        out = self.hook([tdg.EDIT, tdg.handback("fix")], prompt=prompt)
        self.assertBlocks(out, "MOMENT-UNREAD " + MOMENT_DIR)
        self.assertNotIn("Trigger(s)", out["reason"])  # no live capture-first trigger: only the dump gate
        with self.subTest(source="own-run-tool-result"):
            recs = [tdg.use("b1", "Bash", {"command": "cat " + LOG_REL}), tdg.result("b1", MOMENT_OK),
                    tdg.EDIT, tdg.handback("fix")]
            self.assertBlocks(self.hook(recs, prompt=DISPATCH), "MOMENT-UNREAD")
        with self.subTest(source="run-record-moment-field"):
            rec = {"case": "V10", "timestamp": "2026-11-01T01:00:00+00:00",
                   "moment": {"status": "ok", "reason": "engine", "signals": 1, "moments": 1, "dir": MOMENT_DIR}}
            with open(os.path.join(self.task, "validation-runs.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            self.assertBlocks(self.hook([tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH), "MOMENT-UNREAD")
            os.remove(os.path.join(self.task, "validation-runs.jsonl"))
        met = {
            "read-dump-file": [READ_DUMP, tdg.EDIT, tdg.handback("fix")],
            "bash-cat-dump-dir": [tdg.use("b2", "Bash", {"command": "cat .laiath/tasks/t1/" + MOMENT_DIR
                                                                    + "/moment-1.txt"}), tdg.EDIT],
            "moment-row-result": [tdg.use("b3", "Bash", {"command": "grep MOMENT server.log"}),
                                  tdg.result("b3", "[laiath] MOMENT-ROW site=cpu_expert.join w=0 phase=p3"),
                                  tdg.EDIT],
        }
        for name, recs in met.items():
            with self.subTest(met=name):
                self.assertIsNone(self.hook(recs, prompt=prompt))

    def test_moment_failed_reason_cited_meets(self):
        self._log(MOMENT_FAILED)
        prompt = DISPATCH + "\n" + MOMENT_FAILED
        self.assertBlocks(self.hook([tdg.EDIT, tdg.handback("fix")], prompt=prompt),
                          "MOMENT-UNREAD " + FAILED_REASON)
        with self.subTest(read="reading the dir does not cite the reason"):
            self.assertBlocks(self.hook([READ_DUMP, tdg.EDIT, tdg.handback("fix")], prompt=prompt),
                              "MOMENT-UNREAD")
        met = {
            "assistant-text": [atext("no engine dump: " + FAILED_REASON), tdg.EDIT, tdg.handback("fix")],
            "first-write-content": [tdg.use("e2", "Edit", {"file_path": "notes.md", "old_string": "a",
                                                           "new_string": "cause open, " + FAILED_REASON})],
            "handback-no-write": [tdg.handback("dump missing, reason=" + FAILED_REASON)],
        }
        for name, recs in met.items():
            with self.subTest(met=name):
                self.assertIsNone(self.hook(recs, prompt=prompt))

    def test_moment_theory_before_dump_blocks(self):
        prompt = DISPATCH + "\n" + MOMENT_OK
        graph = tdg.use("g1", "Write", {"file_path": "debug-graph.json", "content": "{}"})
        for name, recs in {"edit-first": [tdg.EDIT, READ_DUMP, tdg.handback("fix")],
                           "graph-write-first": [graph, READ_DUMP, tdg.handback("fix")]}.items():
            with self.subTest(order=name):
                self.assertBlocks(self.hook(recs, prompt=prompt), "MOMENT-UNREAD")
        with self.subTest(order="edit-first-then-refusal"):  # the order cannot be undone: refusal (e) hands back
            refusal = tdg.handback("CAPTURE-FIRST-UNMET: wrote before the dump\nNEXT: debug V10 " + LOG_REL)
            self.assertIsNone(self.hook([tdg.EDIT, READ_DUMP, refusal], prompt=prompt))
            self.assertBlocks(self.hook([tdg.EDIT, tdg.handback("CAPTURE-FIRST-UNMET: x")], prompt=prompt),
                              "MOMENT-UNREAD")
        with self.subTest(leg="teammate-idle"):
            r = self._teammate("debugger", [tdg.EDIT, READ_DUMP], prompt=prompt)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("MOMENT-UNREAD", r.stderr)
            r = self._teammate("debugger", [READ_DUMP, tdg.EDIT], prompt=prompt)
            self.assertEqual(r.returncode, 0, r.stderr)
        with self.subTest(leg="resumed-debug"):
            resume = tdg.user("The coordinator sent a message while you were working:\nSUBTASK: t9. "
                              "the run ended:\n" + MOMENT_OK, meta=True)
            self._log("start")
            self.assertIsNone(self.hook([tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH))
            self._log(MOMENT_OK)
            self.assertBlocks(self.hook([resume, tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH),
                              "MOMENT-UNREAD")

    def test_timeout_signal_line_triggers(self):
        line = "[validation_status] TIMEOUT-SIGNAL source=exit rc=124"
        self._log(line)
        self.assertBlocks(self.hook([tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH + "\n" + line), "timeout")
        with self.subTest(source="own-run-tool-result"):
            recs = [tdg.use("b1", "Bash", {"command": "cat " + LOG_REL}), tdg.result("b1", line),
                    tdg.EDIT, tdg.handback("fix")]
            self.assertBlocks(self.hook(recs, prompt=DISPATCH), "timeout")
        with self.subTest(source="driver-line-and-prose-never-trigger"):
            prose = "[case] TIMEOUT waited 30s\nthe request timed out after the join"
            self._log(prose)
            self.assertIsNone(self.hook([tdg.EDIT, tdg.handback("fix")], prompt=DISPATCH + "\n" + prose))


if __name__ == "__main__":
    unittest.main(verbosity=1)
