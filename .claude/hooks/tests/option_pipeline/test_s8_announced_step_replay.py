#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Replay of the S8 announced-step classifier on representative assistant closing texts (with backtick spans kept).
Each announced step must block as S8 `announced-step` when nothing live backs it, and a wait-form closing that
names a live agent/task must stay allowed. Also tests the anchored `up to` control:
`next step is up to <you|the user|date>` is not a step, `Next up to dispatch is...` is.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_s8_announced_step_replay.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402

# complaint line -> closing text of the assistant turn before it (no live work existed at that time, per the user's complaints)
BLOCK = {
    2218: "The claim audit is still partly open. c37 passed, and c36 and c38 are PENDING in round 2. They still hold `plan`, so I'm not sending t44 yet. "
          "The earlier hold lasted about half an hour before its claims resolved, and the hook caps it at 1800 s.\n\n"
          "I'm waiting on the audit and will dispatch t44 as soon as c36 and c38 clear.",
    2273: "is a harness gap to record: the by-id form needs a `CLAIM-BLOCKS:` line, and nothing tells main where the block directory is. I found it by searching.\n\n"
          "I'm waiting on that dispatcher's completion notification, which now has a live agent behind it. When c36 and c38 resolve in the ledger, "
          "I dispatch t44, the `plan` disposition of review items 32 to 41.",
    2374: "- **Blocks path:** the dispatcher and by-id cards, and the mechanism doc, state the `CLAIM-BLOCKS` path.\n\n"
          "The plan is edited by me directly, as an addendum. `plan` t44 will fold §14 into the plan.\n\n"
          "I'm not waiting on anything now. Nothing is running. c36 and c38 are still PENDING round 2 with no seat, and they hold the `plan` dispatch. "
          "I'll dispatch t44 now. If the step gate denies it, I'll report the deny text as-is.",
    3568: "I'm waiting on c59 (the last claim holding `plan`) to finish round 2. Its T2 timeout is near, so I'll re-check the claim states on the next wake-up.",
    7453: "**Not yet done**\n- A fresh round of cold-start audits on the repaired plan.\n- Registering the work packages and dependency edges in the ledger.\n\n"
          "My plan is to re-register the G3 premises as a plan-owned claim, since my own audit rounds are used up. After that I'll run the round-4 audits, "
          "then the delta red-team. Once the design stage is done, I'll stop and give you a prose summary for your approval.",
    14876: "Remaining backlog:\n- the escalation plan (t291)\n- the harness gaps plan and others reported but not yet recorded\n"
           "- the non-PASS claim backlog, including the unsatisfied plan claims that make the step check deny implement once the S4 window closes\n\n"
           "I'm starting the gap recording first.",
    16139: "I haven't run a dispatch to prove it yet, so the null check is unconfirmed until one goes through. The next step is the remaining harness-gap "
           "backlog (items 1 through 10). I'm taking those one at a time and will start a tool call for each in this same turn.",
}
# a wait-form closing that names the live agent ids: allowed while those agents are live
LIVE = {
    16741: ("ac528a5a9e9345c81", "`debug` agent ac528a5a9e9345c81 is fixing the S8 false positive (subtask t340). It is making the S8 detector ignore quoted and code-span "
                                 "text, with tests and a full-suite run. I'm waiting on that agent. When it hands back, the code gate and commit are still to do."),
    16765: ("ac4906849b520a419", "Two agents are running. `debug` ac528a5a9e9345c81 is fixing S8, and `research` ac4906849b520a419 is triaging all gap rows "
                                 "into groups with verified status. I'm waiting on both. The triage result decides which gap groups get fixed and in what order."),
}
# turns that end in a report or a claim-decisions block and announce no step of their own: not an S8 matter
NOT_S8 = {
    19237: "- **Untracked test directories:** the three `.claude/hooks/tests/**/.laiath/` directories are untracked and unstaged, and the audit asked for a decision on them.\n"
           "- **Disposition evidence:** the `per-plan` rows in the `t377` table still need their `file:line` evidence verified.",
    15864: "Done.\n\n```json\n{\"claim-decisions\":[{\"claim_id\":\"c194\",\"chosen\":\"defer\"}]}\n```",
}


class S8ReplayTests(unittest.TestCase):
    def _stop(self, text, entries=None, bg=None):
        hr = HookRunner(tempfile.mkdtemp(dir=self.tmp.name))      # a fresh state per case: S8 has a per-chain flag
        tr = hr.transcript(list(entries or [TB._entry("user", "proceed", 1), TB._entry("assistant", [{"type": "text", "text": text}], 2)]))
        payload = {"hook_event_name": "Stop", "session_id": "sess-s8", "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": text}
        if bg is not None:
            payload["background_tasks"] = bg
        rc, out, _err = hr.run(payload, headless=False)
        self.assertEqual(rc, 0)
        return out, [e for e in hr.events() if e.get("stage") == "S8"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_every_replayed_closing_blocks_as_announced_step_when_nothing_is_live(self):
        for line, text in BLOCK.items():
            with self.subTest(line=line):
                self.assertIsNotNone(LIB.announced_step(text))
                out, s8 = self._stop(text, bg=[])
                self.assertEqual((out or {}).get("decision"), "block", out)
                self.assertEqual([e["outcome"] for e in s8], ["announced-step"])

    def test_a_wait_form_closing_is_allowed_only_while_its_named_agent_is_live(self):
        for line, (aid, text) in LIVE.items():
            with self.subTest(line=line, live=True):
                out, s8 = self._stop(text, bg=[{"id": aid, "status": "running"}])
                self.assertIsNone(out)
                self.assertEqual(s8, [])
            with self.subTest(line=line, live=False):
                out, _s8 = self._stop(text, bg=[{"id": aid, "status": "completed"}])
                self.assertEqual((out or {}).get("decision"), "block", out)

    def test_reports_with_no_own_step_are_not_s8(self):
        for line, text in NOT_S8.items():
            with self.subTest(line=line):
                self.assertIsNone(LIB.announced_step(text))

    def test_hg043_up_to_exemption_is_anchored(self):
        for ok in ("The next step is up to you.", "The next step is up to the user.", "The next step is up to date.", "Next step is up to me, not the hook.", "The next step is up to your call."):
            with self.subTest(ok=ok):
                self.assertIsNone(LIB.announced_step(ok))
        for bad in ("Next up to dispatch is t44.", "The next step is up to running the gate now."):
            with self.subTest(bad=bad):
                self.assertIsNotNone(LIB.announced_step(bad))


if __name__ == "__main__":
    unittest.main()
