#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: what happens to the decisions a subagent lists but never records (BD-5, BD-6).

- BD-5 (a): a listed id the decision hold no longer holds (it was held once before) gets an allow event released_by `cap`,
  outcome `subagent-decisions:unrecorded-released`, one per id; before the fix the release wrote nothing.
- BD-5 (c): a return delivered by SubagentHandback is not held (the run has ended and cannot answer a hold); its ids go to main.
- BD-5 (b): every unrecorded id that is not held is named in the next main Stop's systemMessage, a non-blocking notice (no
  `decision: block`), once, and an id main recorded meanwhile is dropped from it.
- BD-6: the subagent conduct text and the hold text carry the same recording rule (key `subagent_decision_recording` of
  `_option_pipeline_conduct.json`), and that rule names both remedies the hold routes by (`decide.py record` for an agent that
  can run it, a decisions json block otherwise).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_subagent_decisions.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, HookRunner, load  # noqa: E402

SID = "sess-subd-handoff"
REPORT = """\
## Return

### Decisions I made myself

- `d-sizes` (T1): the sizes come from the API only.
- `d-overlong` (T0): an overlong prompt is cut, not refused.

NEXT: plan
"""


def card(base, name, tools):
    d = os.path.join(base, ".claude", "agents")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write("---\nname: %s\ndescription: test card\ntools: %s\n---\n\nbody\n" % (name, tools))


class SubagentDecisionHandoff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name
        self.hr = HookRunner(self.base)
        card(self.base, "scope", "Read, Glob, Grep, Bash, Write, Edit")

    def sub_stop(self, transcript=None):
        p = {"hook_event_name": "SubagentStop", "session_id": SID, "transcript_path": None, "stop_hook_active": False,
             "agent_id": "agscope01", "agent_type": "scope", "last_assistant_message": REPORT}
        if transcript:
            p["agent_transcript_path"] = transcript
        return self.hr.run(p, False)

    def main_stop(self):
        tp = self.hr.transcript([{"type": "assistant", "message": {"role": "assistant",
                                                                   "content": [{"type": "text", "text": "Done."}]}}])
        return self.hr.run({"hook_event_name": "Stop", "session_id": SID, "transcript_path": tp, "stop_hook_active": False,
                            "last_assistant_message": "Done."}, False)

    def outcomes(self, prefix="subagent-decisions:"):
        return [(e["outcome"], e["released_by"], e["key"]) for e in self.hr.events() if str(e.get("outcome")).startswith(prefix)]

    def test_release_writes_event(self):
        self.assertEqual(self.sub_stop()[1]["decision"], "block")
        rc, out, _ = self.sub_stop()
        self.assertEqual((rc, out), (0, None))
        released = [o for o in self.outcomes() if o[0] == "subagent-decisions:unrecorded-released"]
        self.assertEqual([(o[1], o[2]) for o in released],
                         [("cap", "subd:agscope01:d-sizes"), ("cap", "subd:agscope01:d-overlong")])
        for e in self.hr.events():
            self.assertEqual(LIB.check_event(e), [], e)

    def test_after_handback_hands_ids_to_main(self):
        tp = self.hr.transcript([{"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu1", "name": "SubagentHandback", "input": {"message": REPORT}}]}}])
        rc, out, _ = self.sub_stop(transcript=tp)
        self.assertEqual((rc, out), (0, None), "a return delivered by SubagentHandback was held")
        self.assertEqual([o[0] for o in self.outcomes()], ["subagent-decisions:handed-to-main"] * 2)
        rc, out, _ = self.main_stop()
        self.assertEqual(rc, 0)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (SID-009 M3/M4). The main Stop notice was a non-blocking systemMessage,
        # which only the user sees (the model never got it); it was dropped. The handoff itself is unchanged and still pinned:
        # one `notice-main` event per id (the telemetry record), given once, and no model-facing or user output.
        self.assertTrue(out is None or (out.get("decision") != "block" and "systemMessage" not in out), out)
        self.assertEqual(len([o for o in self.outcomes() if o[0] == "subagent-decisions:notice-main"]), 2)
        _rc, out2, _ = self.main_stop()                # the notice event is given once
        self.assertEqual(len([o for o in self.outcomes() if o[0] == "subagent-decisions:notice-main"]), 2)

    def test_released_ids_reach_main_and_a_recorded_one_is_dropped(self):
        self.sub_stop()
        self.sub_stop()
        LIB.append_ledger(self.hr.root, SID, None, {"v": 1, "id": "d-sizes", "subject": "recorded by main", "chosen": "a",
                                                     "tier": {"level": "T1"}})
        _rc, out, _ = self.main_stop()
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG (SID-009 M3): the user-only systemMessage notice is gone; the per-id
        # `notice-main` events carry the same fact, so a recorded id is dropped from them and the open one stays.
        self.assertTrue(out is None or "systemMessage" not in out, out)
        notified = [o[2] for o in self.outcomes() if o[0] == "subagent-decisions:notice-main"]
        self.assertIn("d-overlong", notified)
        self.assertNotIn("d-sizes", notified)

    def test_conduct_subagent_text_matches_decision_hold(self):
        conduct = load("opc_under_test", os.path.join(HOOKS_DIR, "option-pipeline-conduct.py"))
        _full, _short, sub_text = conduct.load_texts()
        rule = LIB.subagent_decision_rule()
        with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
            self.assertEqual(rule, json.load(fh)["subagent_decision_recording"])
        self.assertIn(rule, sub_text)
        reason = LIB.subagent_decision_reason(["d-x-one"])
        rel = re.search(r"^DETAIL: see (\S+)", reason, re.M)
        if rel:                                         # playbook R12: the one recording rule lives in the detail file
            with open(os.path.join(LIB.project_dir(), rel.group(1)), encoding="utf-8") as fh:
                self.assertIn(rule, fh.read())
        else:
            self.assertIn(rule, " ".join(ln[len("DETAIL: "):] for ln in reason.split("\n") if ln.startswith("DETAIL: ")))
        self.assertNotIn("{subagent_decision_recording}", sub_text)
        # the rule names both routes the hold takes (agent_has_bash: decide.py record; no Bash or refused: the json block)
        self.assertIn("decide.py record", rule)
        self.assertIn("decisions json block", rule)
        self.assertIn("no Bash", rule)


if __name__ == "__main__":
    unittest.main()
