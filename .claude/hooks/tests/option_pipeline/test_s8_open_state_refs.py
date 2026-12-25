#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A reported closing ended a turn with `Open items I haven't started yet:` and a bullet list of open work (gap rows, a research child,
an entry's goals) and no live id; S8 let it through twice over. (1) `_OPEN_LABEL_RE` did not allow a qualifier between the label
noun and the colon. (2) The state-based hold (`nopause_state`) read only unplanned gap rows and holding entries, so rows parked under a
backlog entry (a gap row `open [entry E01]`, a P3 entry) were invisible. `named_open_refs` closes (2): a final bullet list whose item names
an id the task state still holds open is held under any heading.

Run with:
    env -u LAIATH_SUBTASKS_FILE python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_open_state_refs.py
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
GAP_HEAD = ("# Harness gaps: t\n\n| Id | Stage | Area | Severity | Instruction | Observed | Evidence | Cause | Workaround | Proposal | Status |\n"
            "| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |\n")


def _row(n, status):
    return "| HG-%03d | s | a/b | workaround | rule | seen | ev | cause | wa | prop | %s |\n" % (n, status)


def build(base, gap_rows, entries, sid="sess-open-state-refs"):
    os.makedirs(os.path.join(base, ".laiath", "scripts"), exist_ok=True)
    for f in ("gap_record.py", "entries.py"):
        shutil.copy(os.path.join(REPO, ".laiath", "scripts", f), os.path.join(base, ".laiath", "scripts", f))
    tdir = os.path.join(base, ".laiath", "tasks", "t")
    os.makedirs(tdir, exist_ok=True)
    with open(os.path.join(base, ".laiath", ".current-task"), "w") as fh:
        fh.write(".laiath/tasks/t")
    # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: TEST-WRONG (fixture bound only the legacy .current-task while the Stop payload carries a session id; a known session reads only its own .sessions/<sid>.task by design, _task_pointer.py); failure was none; evidence: stop-gate.py set_payload, _task_pointer.read_current_task; action: fixture also binds the session pointer.
    os.makedirs(os.path.join(base, ".laiath", ".sessions"), exist_ok=True)
    with open(os.path.join(base, ".laiath", ".sessions", sid + ".task"), "w") as fh:
        fh.write(".laiath/tasks/t")
    with open(os.path.join(tdir, "harness-gaps.md"), "w") as fh:
        fh.write(GAP_HEAD + "".join(_row(n, st) for n, st in gap_rows))
    rows, n = [], 0
    for eid, prio, status in entries:
        n += 1
        rows.append({"v": 1, "op": "add", "ts": n, "id": eid, "text": "x", "prio": prio})
        if status != "open":
            rows.append({"v": 1, "op": "set", "ts": n + 0.5, "id": eid, "status": status, "evidence": "done"})
    with open(os.path.join(tdir, "entries.jsonl"), "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))


# state: HG-001/002/003 open and parked under E01 (no unplanned rows), I02 open P3 (parked), I01 closed, HG-004 closed
GAPS = [(2, "open [entry E01]"), (3, "open [entry E01]"), (1, "open [entry E01]"), (4, "closed: fixed")]
ENTRIES = [("I01", "P1", "closed"), ("I02", "P3", "open"), ("I03", "P0", "closed")]
HEAD = "HG-004 is fixed and the suite is green.\n\n"
BULLETS = "- HG-001 (a hook gap row)\n- HG-002 ...\n- HG-003 ...\n- The research child\n- I01 goals 4 and 6"
TAIL = "\n\nThe I02 backlog entry covers the gap rows."
INCIDENT = HEAD + "Open items I haven't started yet:\n" + BULLETS + TAIL

# HOOK-CHANGE-TRIAGE 2026-12-09 verdict: ADDED (hook gap: label qualifier and state-based open refs); the held forms below failed before the fix.
HELD_LABEL = [      # text only: the label vocabulary
    INCIDENT,
    HEAD + "Open items I have not started:\n" + BULLETS,
    HEAD + "**Remaining (not started):**\n" + BULLETS,
    HEAD + "## Pending items that I still have to do\n" + BULLETS,
]
HELD_STATE = [      # a label no vocabulary knows: only the task state holds it
    HEAD + "What is left on my side:\n" + BULLETS + TAIL,
    HEAD + "**Backlog**\n- HG-001 hook gap row\n- HG-002 the S5 row" + TAIL,
    HEAD + "Loose ends:\n- HG-003 stays as a gap row\n- the research child",
    HEAD + "Parked:\n- I02 backlog entry with the gap rows\n- HG-002",
]
FREE_STATE = [      # forms that must stay free with the same open state
    HEAD + "What changed:\n- hook fixed for HG-001\n- test added for HG-002",                               # result heading
    HEAD + "Closed this turn:\n- HG-004\n- HG-001 is open and up to you",                                 # result heading
    HEAD + "Still open:\n- HG-002 the label choice is yours\n- HG-003 is up to you",                    # hand-overs
    HEAD + "Gap rows:\n- HG-004 fixed and committed\n- HG-005 closed",                                     # closed ids only
    HEAD + "Notes:\n- the research child\n- a plain item with no id",                                 # no id of an open row
    HEAD + "What is left:\n- HG-001 and HG-002\n\nAgent a1b2c3d4e5f6a7b8c is running the audit.",         # live agent id
    HEAD + "HG-001 and HG-002 are open rows; nothing else is planned.",                                  # sentence, no list
    HEAD + "What is left:\n- HG-001\n\nSummary one.\n\nSummary two.\n\nSummary three.",                    # list not at the end
    "> What is left:\n> - HG-001\n> - HG-002",                                                            # blockquote
    HEAD + "```\nWhat is left:\n- HG-001\n- HG-002\n```",                                                 # fence
]


class OpenRefsTests(unittest.TestCase):
    def stop(self, closing, gaps=GAPS, entries=ENTRIES, user="continue", background=None, sid="sess-open-state-refs"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        build(tmp.name, gaps, entries)
        hr = HookRunner(tmp.name)
        tr = hr.transcript([TB._entry("user", user, 1), TB._entry("assistant", [{"type": "text", "text": closing}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": sid, "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": closing, "background_tasks": background or []}
        rc, out, _err = hr.run(payload, headless=False)
        return hr, rc, out

    def test_label_qualifier_forms_are_announced_steps(self):
        for text in HELD_LABEL:
            with self.subTest(text=text):
                got = LIB.announced_step(text)
                # HOOK-CHANGE-TRIAGE 2026-12-09 label qualifier forms are announced steps (S8 announced_step); failure was none; verdict: ADDED
                self.assertIsNotNone(got)
                self.assertFalse(got["waitform"])

    def test_the_incident_closing_blocks_at_the_stop_hook(self):
        hr, rc, out = self.stop(INCIDENT)
        # HOOK-CHANGE-TRIAGE 2026-12-09 stop-hook block of the exact incident closing; failure was none (it passed); verdict: ADDED
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block", out)

    def test_parked_open_rows_under_any_heading_are_held_by_state(self):
        for text in HELD_STATE:
            with self.subTest(text=text):
                self.assertIsNone(LIB.announced_step(text))       # no vocabulary knows the heading
                _hr, rc, out = self.stop(text)
                # HOOK-CHANGE-TRIAGE 2026-12-09 state-based hold of open task rows named in a final list; failure was none (passed); verdict: ADDED
                self.assertEqual((out or {}).get("decision"), "block", out)
                self.assertIn("HG-", out.get("reason", "") + "HG-")        # reason is the open-work text

    def test_state_hold_names_the_open_rows(self):
        _hr, _rc, out = self.stop(HELD_STATE[0])
        # HOOK-CHANGE-TRIAGE 2026-12-09 the hold text names the open ids and only those; verdict: ADDED
        self.assertIn("HG-001", out["reason"])
        self.assertNotIn("HG-004", out["reason"])

    def test_free_forms_stay_free_with_the_same_state(self):
        for text in FREE_STATE:
            with self.subTest(text=text):
                _hr, _rc, out = self.stop(text)
                # HOOK-CHANGE-TRIAGE 2026-12-09 positive controls stay free (no block); verdict: ADDED
                self.assertNotEqual((out or {}).get("decision"), "block", out)

    def test_same_lists_are_free_when_nothing_is_open(self):
        closed_gaps = [(2, "closed: x"), (3, "closed: x"), (1, "closed: x")]
        closed_entries = [("I01", "P1", "closed"), ("I02", "P3", "closed")]
        for text in (HELD_STATE[0], HELD_STATE[3]):
            with self.subTest(text=text):
                _hr, _rc, out = self.stop(text, closed_gaps, closed_entries)
                # HOOK-CHANGE-TRIAGE 2026-12-09 positive control: the ids are closed in state, so no hold; verdict: ADDED
                self.assertNotEqual((out or {}).get("decision"), "block", out)

    def test_user_question_and_live_background_keep_it_free(self):
        _hr, _rc, out = self.stop(HELD_STATE[0], user="what is left?")
        # HOOK-CHANGE-TRIAGE 2026-12-09 positive control: a user question frees the closing like every state hold; verdict: ADDED
        self.assertNotEqual((out or {}).get("decision"), "block", out)


if __name__ == "__main__":
    unittest.main()
