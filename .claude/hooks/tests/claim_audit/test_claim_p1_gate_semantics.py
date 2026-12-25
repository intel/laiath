#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Remediation P1, claim-audit gate semantics: the F-10 gap check names the main decision (DEF-R3A-1/2), a `round` launch refusal is
never bypassed by a spent C2 (REG-I016), a bypass writes a row per call (one per call id, a repeat of the same call writes none) and a guard deny a row per owner (DEF-R3A-9), the
reviewer launch row carries `model` (CLM-G12), the C4 cap text, and the cite regex.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_p1_gate_semantics.py -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led as AuthorLed  # noqa: E402
from test_claim_author_hold_hook import HookCase  # noqa: E402
from test_claim_gate_decision import Led, NOW, PROVE, decide, kinds  # noqa: E402


class TestYamlGaps(unittest.TestCase):
    TEXT = "text of c1"

    def gaps(self, led):
        return SG._yaml_claim_gaps(F.fold(led.rows, 5000.0), [self.TEXT])

    def test_an_unresolved_claim_with_no_decision_names_the_ladder_block_not_the_dispatcher(self):
        led = AuthorLed().unresolved("c1")
        self.assertEqual(self.gaps(led), ([], ["c1"], []))
        self.assertIn("claim-decisions", SG._yaml_gap_detail("implement", [], ["c1"]))
        self.assertNotIn("run claim-audit-dispatcher", SG._yaml_gap_detail("implement", [], ["c1"]))

    def test_a_decision_row_moves_it_to_the_wait_but_does_not_release_it(self):                 # CA-2 (G7): F-10 accepts a PASS only, a decision is not one
        led = AuthorLed().unresolved("c1")
        led.add("decision", "c1", 4000.0, chosen="fix-full")
        self.assertEqual(self.gaps(led), ([], [], ["c1 (AWAITING_MAIN)"]))

    def test_a_pending_claim_waits_and_an_unknown_text_goes_to_the_dispatcher(self):             # CA-2 (G7): a PENDING claim is not a PASS, the deny names the wait
        self.assertEqual(self.gaps(AuthorLed().pending("c1")), ([], [], ["c1 (PENDING)"]))
        self.assertEqual(SG._yaml_claim_gaps(F.fold([], 5000.0), [self.TEXT]), ([self.TEXT], [], []))
        self.assertIn("claim-audit-dispatcher", SG._yaml_gap_detail("implement", [self.TEXT], []))


class TestRoundRefusalIsFinal(unittest.TestCase):
    """R3a ledger seq 241, 243: a relaunch of a round that is not open is refused however many refusals C2 counted."""

    def launch(self, led, rnd):
        d = led.fold().dossier("c1")
        p = {"session_id": "s1", "tool_use_id": "t9", "tool_name": "Agent", "agent_id": "d1", "agent_type": "claim-audit-dispatcher",
             "tool_input": {"subagent_type": "claim-reviewer", "prompt": R.reviewer_prompt([d], rnd), "model": "haiku"}}
        return decide(p, led)

    def test_round_deny_stands_after_c2_is_spent(self):
        led = Led().declare().dispatch().refusals(3, owner="s1:d1")
        res, specs = self.launch(led, 2)
        self.assertEqual((res["decision"], res["kind"], kinds(specs)), ("deny", "round", ["launch_denied"]))

    def test_other_counted_refusals_still_pass_through_one_bypass(self):
        led = Led().declare().dispatch().refusals(3, owner="s1:d1")
        p = {"session_id": "s1", "tool_use_id": "b0", "tool_name": "Agent", "agent_id": "d1", "agent_type": "claim-audit-dispatcher",
             "tool_input": {"subagent_type": "claim-reviewer", "prompt": "nonsense"}}
        res, specs = decide(p, led)
        self.assertEqual((res["decision"], kinds(specs)), ("allow", ["bypass"]))

    def _nonsense(self, call):
        return {"session_id": "s1", "tool_use_id": call, "tool_name": "Agent", "agent_id": "d1", "agent_type": "claim-audit-dispatcher",
                "tool_input": {"subagent_type": "claim-reviewer", "prompt": "nonsense"}}

    def test_each_bypassed_call_writes_its_own_bypass_row(self):
        led = Led().declare().dispatch().refusals(3, owner="s1:d1")
        for call in ("b0", "b1"):
            res, specs = decide(self._nonsense(call), led)
            self.assertEqual((res["decision"], kinds(specs)), ("allow", ["bypass"]), call)
            self.assertEqual(specs[0][3], {"kind": specs[0][3]["kind"], "call": call})
            led.add("bypass", None, owner="s1:d1", **specs[0][3])
        res, specs = decide(self._nonsense("b1"), led)        # the same call again: already recorded
        self.assertEqual((res["decision"], kinds(specs)), ("allow", []))

    def test_a_bypassed_call_without_an_id_keeps_the_one_row_per_episode(self):
        led = Led().declare().dispatch().refusals(3, owner="s1:d1")
        p = self._nonsense("x")
        del p["tool_use_id"]
        res, specs = decide(p, led)
        self.assertEqual(kinds(specs).count("bypass"), 1)
        led.add("bypass", None, owner="s1:d1", **specs[0][3])
        res, specs = decide(p, led)
        self.assertNotIn("bypass", kinds(specs))

    def test_a_vote_launch_row_carries_the_seat_model(self):
        led = Led().declare().dispatch()
        res, specs = self.launch(led, 1)
        self.assertEqual((res["decision"], specs[0][3]["model"]), ("allow", "haiku"))
        self.assertEqual(S.model_of({}), None)


class TestSeatStopWritesVerdictRow(unittest.TestCase):
    """CLM-G12 (accepted gap, see E/100): every seat that STOPS writes a verdict row, an answer with no parseable report included.
    A seat cut off by the harness before it stops produces no stop event, so there is nothing to record."""

    def test_a_stop_with_an_empty_report_still_writes_an_insufficient_verdict_row(self):
        import test_claim_record_decision as T
        led = T.Led().pending()
        v = T.view(led, "", agent="a3")
        specs, _out = REC.section_specs(v, led.rows, led.fold(), T.NOW)
        got = [(k, d.get("verdict"), d.get("seat")) for k, _c, _o, d, _a in specs if k == "verdict"]
        self.assertEqual(got, [("verdict", "INSUFFICIENT", "a3")])


class TestC4CapText(unittest.TestCase):
    def test_a_ceiling_orphan_says_the_round_cap_was_hit(self):
        led = AuthorLed().registered("c1")
        led.add("ceiling", "c1", 1001.0)
        fold = F.fold(led.rows, 1002.0)
        c = fold.claims["c1"]
        self.assertEqual((c.state, c.cause), ("ORPHANED", "ceiling"))        # the fixture reaches the ceiling orphan: no skip path
        kind, detail = R.check_launch(R.reviewer_prompt([fold.dossier("c1")], 1), fold)
        self.assertEqual(kind, "round")
        self.assertIn(f"reached the cap of {S.const('C4_rounds_per_owner')} open audit debt rounds (C4_rounds_per_owner)", detail)      # the text names the cap value
        self.assertIn("before this claim could open a round", detail)
        self.assertIn("decide or amend the claim", detail)                                                  # the exits that exist
        self.assertIn("closing an open claim (PASS, REFUTED, DEFERRED, or CORRECTED) or a never-audited hand-off releases open audit debt", detail)                  # the refunds the fold makes
        self.assertIn("once the owner has room again, a ceiling orphan no reviewer ever judged takes main decision re-audit", detail)
        self.assertNotIn("not yet orphaned", detail)
        self.assertTrue(F.Fold.never_audited(c))                                                            # the text matches reaudit_open: a
        self.assertLess(fold.rounds_by_owner.get(c.owner, 0), S.const("C4_rounds_per_owner"))              # never-audited ceiling orphan whose
        self.assertTrue(F.Fold.reaudit_open(c, fold))                                                       # owner has room takes re-audit
        self.assertIn("re-audit", fold.decision_options(c))
        self.assertNotIn("none is free", detail)                                                            # no current count: closing a claim lowers open debt
        self.assertNotIn(" used ", detail)


class TestCiteRegex(unittest.TestCase):
    def test_line_n_and_line_ranges_count_as_a_cite(self):
        for t in ("see line 42", "lines 10-20 of the file", "a.py:12", "read:a.py:1-3"):
            self.assertTrue(REC.EVIDENCE_RE.search(t), t)
        for t in ("no locator here", "the line is long"):
            self.assertFalse(REC.EVIDENCE_RE.search(t), t)

    def test_r4_h2_reviewer_shapes_count_as_a_cite(self):
        """DEF- (E/102): the reviewer template lists `cmd:<command>` as evidence, and a seat wrote `Line 286:` with a capital; both were INSUFFICIENT."""
        for t in ("cmd: grep -c lineage_id .laiath/scripts/decide.py: returns 3", "cmd:grep -c x f", "Line 286: d['x'] = y", "Lines 3-9 of f"):
            self.assertTrue(REC.EVIDENCE_RE.search(t), t)
            d = REC.verdict_data(("c1", "CONFIRM", None, True, t), 1, 1, "a1", True, None)
            self.assertEqual(d["verdict"], "CONFIRM", t)
        d = REC.verdict_data(("c1", "CONFIRM", None, True, "Source: the grep run above."), 1, 1, "a1", True, None)
        self.assertEqual((d["verdict"], d.get("unparsed")), ("INSUFFICIENT", True))


class TestHoldCapHeadless(HookCase):
    """HOLD-CAP through the real SubagentStop hook under LAIATH_HEADLESS_GOAL=1: three INSUFFICIENT verdicts, `C8_author_hold_ceiling` (5) blocks, then the release (CA-3 replaced the 3-block count)."""

    def test_ceiling_blocks_then_allow_with_insufficient_verdicts(self):
        self.pending()
        self.verdicts("c1", ["INSUFFICIENT", "INSUFFICIENT", "INSUFFICIENT"], self.t0 + 2)
        tp = self.transcript("no return")
        with open(tp, "w", encoding="utf-8") as f:      # no SubagentHandback was delivered (NF-03: after one, an idle round goes to main at once)
            f.write(json.dumps({"type": "user", "message": {"role": "user", "content": "work"}}) + "\n")
        env = {"LAIATH_HEADLESS_GOAL": "1"}
        for n in range(S.const("C8_author_hold_ceiling")):
            self.block_of(self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message="no return"), env))
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message="no return"), env), "")
        self.assertEqual(self.kinds()[-2:], ["author_released_unverified", "handed_to_main"])


class TestUnresolvedIdleAfterReport(unittest.TestCase):
    """a delivered SubagentHandback with an UNRESOLVED own claim and no child goes to main at once
    (`idle-after-report`); a live background task or a non-audit child keeps the block, as for a REGISTERED claim."""

    def led(self):
        import test_claim_author_decision as AD
        return AD, AD.Led().unresolved("c1")

    def test_unresolved_idle_after_report_is_handed(self):
        AD, led = self.led()
        res, specs = AD.decide(led, AD.ret(), handback=True)
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"))
        self.assertNotIn("hold_block", AD.kinds(specs))

    def test_unresolved_live_background_is_not_handed(self):
        AD, led = self.led()
        res, _specs = AD.decide(led, AD.ret(), handback=True, background=True)
        self.assertNotEqual(res.get("cause"), "idle-after-report")
        self.assertEqual(res["decision"], "block")

    def test_unresolved_without_delivered_handback_is_not_handed(self):
        AD, led = self.led()
        res, _specs = AD.decide(led, AD.ret(), handback=False)
        self.assertEqual(res["decision"], "block")


if __name__ == "__main__":
    unittest.main()
