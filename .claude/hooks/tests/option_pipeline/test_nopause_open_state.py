#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""STATE-based S8 hold. A main closing that ends the turn with open work (an unchecked
`- [ ]` line of the active task's reports/STATUS.md register, or gap rows with no plan entry) and names no live agent
or task id is held once per stop chain, whatever its wording. Raw pending subtasks are NOT an open signal (autoclose leaves
done items pending). Free on a live id, a live child, a user question, a requested pause, an empty or absent register, no
active task, any lookup error, and the second stop of a chain.

Run with:
    env -u LAIATH_SUBTASKS_FILE python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_nopause_open_state.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CLOSING = ("I have not yet read the two remaining logs, and reading them would settle which row is wrong. "
           "The fix is applied and the tests pass.")
GAP_ROW = ("| HG-001 | s | a/b | workaround | rule | seen | ev | cause | wa | prop | open |\n")
GAP_HEAD = ("# Harness gaps: t\n\n| Id | Stage | Area | Severity | Instruction | Observed | Evidence | Cause | Workaround | Proposal | Status |\n"
            "| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |\n")


def build(base, register=None, gaps=False, task=True, subtasks=None, sid="sess-open-state"):
    os.makedirs(os.path.join(base, ".laiath", "scripts"), exist_ok=True)
    shutil.copy(os.path.join(REPO, ".laiath", "scripts", "gap_record.py"), os.path.join(base, ".laiath", "scripts", "gap_record.py"))
    shutil.copy(os.path.join(REPO, ".laiath", "scripts", "entries.py"), os.path.join(base, ".laiath", "scripts", "entries.py"))
    tdir = os.path.join(base, ".laiath", "tasks", "t")
    os.makedirs(os.path.join(tdir, "reports"), exist_ok=True)
    if task:
        with open(os.path.join(base, ".laiath", ".current-task"), "w") as fh:
            fh.write(".laiath/tasks/t")
        # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: TEST-WRONG (fixture bound only the legacy .current-task while the Stop payload carries a session id; a known session reads only its own .sessions/<sid>.task by design, _task_pointer.py); failure was none; evidence: stop-gate.py set_payload, _task_pointer.read_current_task; action: fixture also binds the session pointer.
        os.makedirs(os.path.join(base, ".laiath", ".sessions"), exist_ok=True)
        with open(os.path.join(base, ".laiath", ".sessions", sid + ".task"), "w") as fh:
            fh.write(".laiath/tasks/t")
    if register is not None:
        # HOOK-CHANGE-TRIAGE : the item signal is the entries register, no longer STATUS.md section 10; the fixtures keep their
        # STATUS-style text and this helper maps each section-10 checkbox line to an entry row (`[ ]` open P0, `[x]` closed with evidence).
        with open(os.path.join(tdir, "entries.jsonl"), "w") as fh:
            fh.write(_entries_rows(register))
    if subtasks:
        with open(os.path.join(tdir, "subtasks.json"), "w") as fh:
            json.dump({"items": {k: {"status": v} for k, v in subtasks.items()}}, fh)
    if gaps:
        with open(os.path.join(tdir, "harness-gaps.md"), "w") as fh:
            fh.write(GAP_HEAD + GAP_ROW)


def _entries_rows(register):
    import re
    sec = re.search(r"^## 10\..*?$(.*?)(?=^## |\Z)", register, re.M | re.S)
    rows, n = [], 0
    for m in re.finditer(r"^[ \t]*[-*][ \t]+\[( |x)\][ \t]+(\S[^\n]*)", sec.group(1) if sec else "", re.M):
        n += 1
        rows.append({"v": 1, "op": "add", "ts": n, "id": "I%d" % n, "text": m.group(2), "prio": "P0"})
        if m.group(1) == "x":
            rows.append({"v": 1, "op": "set", "ts": n + 0.5, "id": "I%d" % n, "status": "closed", "evidence": "done"})
    return "".join(json.dumps(r) + "\n" for r in rows)


def reg(body):
    """A STATUS.md whose section 10 holds `body`; section 6 and 11 carry unchecked lines that must not count."""
    return ("## 6. Open claim items\n- [ ] not the register\n\n## 10. Open work register (x)\n\n" + body +
            "\n## 11. Other\n- [ ] after the section\n")


OPEN = reg("- [x] done one\n- [ ] run the second pass\n")


class OpenStateTests(unittest.TestCase):
    def run_stop(self, register=None, gaps=False, task=True, closing=CLOSING, user="continue", subtasks=None,
                 background=None, sid="sess-open-state", twice=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        build(tmp.name, register, gaps, task, subtasks, sid)
        hr = HookRunner(tmp.name)
        tr = hr.transcript([TB._entry("user", user, 1), TB._entry("assistant", [{"type": "text", "text": closing}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": sid, "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": closing, "background_tasks": background or []}
        res = [hr.run(payload, headless=False)]
        if twice:
            res.append(hr.run(dict(payload, stop_hook_active=True), headless=False))
        return hr, res

    def held(self, res):
        return (res[0][1] or {}).get("decision") == "block"

    def test_open_register_item_holds_with_next_line(self):
        hr, res = self.run_stop(OPEN)
        self.assertTrue(self.held(res), res)
        reason = res[0][1]["reason"]
        self.assertIn("open work", reason)
        self.assertIn("entries.jsonl", reason)    # HOOK-CHANGE-TRIAGE : summary names the register file, not STATUS.md
        self.assertIn("NEXT", reason)
        self.assertEqual([e["outcome"] for e in hr.events() if e.get("stage") == "S8"], ["open-work-pause"])

    def test_star_bullet_register_item_holds(self):
        _hr, res = self.run_stop(reg("### 10.1 sub\n* [ ] the README row\n"))
        self.assertTrue(self.held(res), res)

    def test_unplanned_gap_row_holds(self):
        _hr, res = self.run_stop(reg("- [x] all done\n"), gaps=True)
        self.assertTrue(self.held(res), res)

    def test_wording_does_not_matter(self):
        for text in ("Done with the part you asked for.", "All set for now; the report is above.", "The summary table is updated."):
            with self.subTest(text=text):
                _hr, res = self.run_stop(OPEN, closing=text)
                self.assertTrue(self.held(res), res)

    def test_free_forms(self):
        stale = {"t%d" % i: "pending" for i in range(5)}
        cases = {
            "live agent id": dict(register=OPEN, closing="Audit running in agent a8ea0c829839d3d0f; I wait for it."),
            "live background task": dict(register=OPEN, background=[{"id": "bq1x9", "status": "running"}]),
            "user asked a question": dict(register=OPEN, user="why did the hook fire?"),
            "user asked with question mark": dict(register=OPEN, user="status?"),
            "user requested pause": dict(register=OPEN, user="pause here and wait for my review"),
            "register all checked": dict(register=reg("- [x] a\n- [x] b\n")),
            "register empty": dict(register=""),
            "unchecked lines outside section 10 only": dict(register="## 6. x\n- [ ] a\n\n## 10. r\n\n## 11. y\n- [ ] b\n"),
            "no section 10": dict(register="## 6. x\n- [ ] a\n"),
            "register absent": dict(register=None),
            "register absent, stale pending subtasks alone": dict(register=None, subtasks=stale),
            "register closed, stale pending subtasks": dict(register=reg("- [x] a\n"), subtasks=stale),
            "no active task": dict(register=OPEN, task=False),
            "unchecked marker without text": dict(register=reg("- [ ]\n")),
        }
        for name, kw in cases.items():
            with self.subTest(name=name):
                _hr, res = self.run_stop(**kw)
                self.assertFalse(self.held(res), (name, res))

    def test_closing_question_is_not_an_open_state_hold(self):
        hr, _res = self.run_stop(OPEN, closing="Which row do you want first?")
        self.assertEqual([e for e in hr.events() if e.get("stage") == "S8"], [])

    def test_register_read_error_fails_open(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        build(tmp.name, None)
        os.makedirs(os.path.join(tmp.name, ".laiath", "tasks", "t", "entries.jsonl"))    # a directory, not a file (HOOK-CHANGE-TRIAGE)
        self.assertIsNone(LIB.open_work_state(tmp.name))
        with open(os.path.join(tmp.name, ".laiath", "tasks", "t", "harness-gaps.md"), "w") as fh:
            fh.write("\x00not a table")
        self.assertIsNone(LIB.open_work_state(tmp.name))

    def test_second_stop_in_chain_is_free(self):
        _hr, res = self.run_stop(OPEN, twice=True)
        self.assertTrue(self.held(res), res)
        self.assertFalse(self.held(res[1:]), res[1])

    def test_last_real_user_text_skips_synthetic_entries(self):
        e = [TB._entry("user", "continue", 1), TB._entry("user", "<system-reminder>x</system-reminder>", 2),
             TB._entry("assistant", [{"type": "text", "text": "ok"}], 3)]
        self.assertEqual(LIB.last_real_user_text(e), "continue")
        self.assertIsNone(LIB.last_real_user_text([TB._entry("assistant", [{"type": "text", "text": "ok"}], 1)]))


if __name__ == "__main__":
    unittest.main()
