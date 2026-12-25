#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subprocess tests: the SubagentStop check of the decisions a subagent lists in its final report.

A subagent that lists decisions it made itself ("Decisions I made myself") but never ran `decide.py record` for them is held
once per unrecorded decision id; an agent whose definition grants no Bash cannot run the command, so it is not held (it returns a
`decisions` json block and the main agent records it).

The report fixture is rebuilt from the recorded facts of a live run (the raw logs are not kept): a plan-type agent listed the ids
`d-gguf-analysis-nocompare` (T0) and `d-readout-surface` (T1) under "Decisions I made myself", while the decision ledger held
only the main agent's own `d-first-variant` and `d-gguf-quant`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_subagent_decision_hold.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import LIB, REPO_ROOT, HookRunner  # noqa: E402

SID = "sess-sub-decisions"
SUBAGENT_REPORT = """\
## Return

Plan written to the task folder; the design is complete.

### Decisions I made myself

- `d-gguf-analysis-nocompare` (T0): the analysis stage does not compare against a second quantization.
- `d-readout-surface` (T1): the readout surface is the final-norm output, not the pre-norm one.

NEXT: implement
"""
PROSE_MENTION_REPORT = """\
## Return

The design builds on the earlier choice d-first-variant and the choice d-gguf-quant.

NEXT: implement
"""
JSON_BLOCK_REPORT = """\
## Return

Design complete.

```json
{"decisions": [{"id": "d-readout-surface", "tier": "T1"}]}
```

NEXT: implement
"""


def card(base, name, tools):
    d = os.path.join(base, ".claude", "agents")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write("---\nname: %s\ndescription: test card\ntools: %s\n---\n\nbody\n" % (name, tools))


class SubagentDecisionHold(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name
        self.hr = HookRunner(self.base)
        card(self.base, "plan", "Read, Glob, Grep, Bash, Write, Edit, Agent")
        card(self.base, "research", "Read, Edit, Glob, Grep, Skill")
        card(self.base, "scout", "Read, Glob, Grep")
        for did, tier in (("d-first-variant", "T1"), ("d-gguf-quant", "T0")):
            self.record(did, tier)

    def record(self, did, tier="T1"):
        LIB.append_ledger(self.hr.root, SID, None, {"v": 1, "id": did, "subject": "recorded by the main agent", "chosen": "a",
                                                    "tier": {"level": tier}})

    def sub_stop(self, text, agent_id="agent-plan01", agent_type="plan"):
        p = {"hook_event_name": "SubagentStop", "session_id": SID, "transcript_path": None, "stop_hook_active": False,
             "agent_id": agent_id, "agent_type": agent_type, "last_assistant_message": text}
        return self.hr.run(p, True)

    def test_unrecorded_decisions_of_a_bash_agent_are_held_once_naming_both_ids(self):
        rc, out, _err = self.sub_stop(SUBAGENT_REPORT)
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out, "the return that lists two unrecorded decisions was not held")
        self.assertEqual(out["decision"], "block")
        for needle in ("d-gguf-analysis-nocompare", "d-readout-surface", "decide.py record"):
            self.assertIn(needle, out["reason"])
        self.assertNotIn("d-first-variant", out["reason"])
        # the same return again is held no second time (once per id)
        rc2, out2, _ = self.sub_stop(SUBAGENT_REPORT)
        self.assertEqual((rc2, out2), (0, None))

    def test_hold_text_offers_the_decisions_json_block_to_an_agent_with_bash(self):
        # R1-xcheckS-15 (NF-04): a Bash agent whose decide.py call is denied at run time (plan budget) needs the fallback too
        _rc, out, _ = self.sub_stop(SUBAGENT_REPORT)
        flat = " ".join(out["reason"].split())
        self.assertIn("decisions json block", flat)
        self.assertIn("decide.py record", flat)
        self.assertIn("refused", flat)

    def test_a_decision_recorded_after_the_hold_is_not_asked_again_and_the_other_is_not_held_twice(self):
        self.assertEqual(self.sub_stop(SUBAGENT_REPORT)[1]["decision"], "block")
        self.record("d-gguf-analysis-nocompare", "T0")
        self.assertEqual(self.sub_stop(SUBAGENT_REPORT)[1], None)

    def test_only_the_unrecorded_id_is_named_when_one_is_in_the_ledger(self):
        self.record("d-gguf-analysis-nocompare", "T0")
        _rc, out, _ = self.sub_stop(SUBAGENT_REPORT)
        self.assertIsNotNone(out)
        self.assertIn("d-readout-surface", out["reason"])
        self.assertNotIn("d-gguf-analysis-nocompare", out["reason"])

    def test_every_listed_decision_recorded_passes_silently(self):
        self.record("d-gguf-analysis-nocompare", "T0")
        self.record("d-readout-surface", "T1")
        self.assertEqual(self.sub_stop(SUBAGENT_REPORT), (0, None, ""))

    def test_an_agent_whose_definition_grants_no_bash_is_not_held(self):
        for agent_type in ("research", "scout"):
            with self.subTest(agent_type=agent_type):
                self.assertEqual(self.sub_stop(SUBAGENT_REPORT, "agent-" + agent_type, agent_type), (0, None, ""))

    def test_a_bash_less_agent_returning_a_decisions_json_block_is_not_held(self):
        self.assertEqual(self.sub_stop(JSON_BLOCK_REPORT, "agent-research02", "research"), (0, None, ""))

    def test_an_agent_type_without_a_definition_card_is_held_like_a_bash_agent(self):
        _rc, out, _ = self.sub_stop(SUBAGENT_REPORT, "agent-gp01", "general-purpose")
        self.assertIsNotNone(out)
        self.assertEqual(out["decision"], "block")

    def test_a_decision_id_mentioned_in_prose_outside_the_list_is_not_a_decision_listing(self):
        self.assertEqual(self.sub_stop(PROSE_MENTION_REPORT), (0, None, ""))

    def test_the_real_author_cards_split_into_bash_and_bash_less_agents(self):
        root = REPO_ROOT
        for name in ("plan", "check", "debug", "kernel-design-impl"):
            self.assertTrue(LIB.agent_has_bash(root, name), name)
        for name in ("red-team", "research", "option-scout", "option-reviewer", "kernel-implement"):
            self.assertFalse(LIB.agent_has_bash(root, name), name)


if __name__ == "__main__":
    unittest.main()
