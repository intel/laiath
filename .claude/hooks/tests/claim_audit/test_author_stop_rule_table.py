#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Rule table of the author stop and hand-back (rows: registered but never dispatched, no claim, unresolved correction, live child), in-process on `_claim_author`:
one test per row. A stop or hand-back before the required steps are complete is blocked with a correction naming the missing step;
a valid pause passes silent; at the C10 cap the hand-back goes through and the next stop is plain.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_author_stop_rule_table.py
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa
import _claim_schema as S  # noqa
from test_claim_author_decision import Led, OWNER, T0, ret, decide  # noqa
from test_claim_handback_gate import payload, run as run_handback  # noqa

NOW = T0 + 600


def denies(led, ids, n):
    for i in range(n):
        led.add("handback_denied", None, T0 + 100 + i, OWNER, ids=list(ids))
    return led


class TestRuleTable(unittest.TestCase):
    def test_t3_registered_claim_handback_denied_with_the_missing_step(self):
        """A claim registered but never dispatched: the hand-back is denied and the NEXT names the dispatch."""
        res, _ = run_handback(Led().registered("c1"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: new rule-table test for the rewritten hand-back deny (verdict line, one NEXT from handback_fix);
        # failure was "none: new file, no earlier assertion; a deny text with two NEXT lines or no schema fix text would fail it";
        # verdict: HOOK-WRONG (assertion kept as the contract, the hook is corrected if it breaks it); evidence: SID-009 M1 (one NEXT), claim_schema.json:144 handback_fix; action: none, test added.
        self.assertEqual((res["decision"], res["kind"]), ("deny", "handback_open"), res)
        self.assertIn(S.schema()["handback_fix"]["registered"], res["text"])
        self.assertEqual(res["text"].count("NEXT:"), 1)
        # positive control: with the claim closed (PASS) nothing is missing and the hand-back is silent
        res, _ = run_handback(Led().passed("c1"))
        self.assertEqual(res["decision"], "allow", res)

    def test_t4_no_claim_denied_capped_then_plain_stop(self):
        """No claim: deny, cap allows with hook_gap; an open claim past the cap: the next stop is released, not blocked."""
        led = Led()
        res, _ = run_handback(led)
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test for the no-claim hand-back deny, the C10 deny cap and the plain stop after it;
        # failure was "none: new file; the cap case would fail as 'deny' if the hook kept denying past C10_handback_denies";
        # verdict: HOOK-WRONG (assertions kept as the contract for a capped deny: allow with a hook_gap, never an endless deny); evidence: _claim_author.py:557-558 (deny_cap allow); action: none, test added.
        self.assertEqual((res["decision"], res["why"]), ("deny", "no-claim"), res)
        denies(led, [], S.const("C10_handback_denies"))
        res, specs = run_handback(led)
        self.assertEqual((res["decision"], res["why"]), ("allow", "ceiling"), res)
        self.assertTrue(any(s[0] == "hook_gap" and s[3].get("what") == "deny_cap" for s in specs))
        # no-claim stop after the delivered hand-back is plain (no counted author-no-claim block)
        res, specs = decide(Led(), ret(), handback=True)
        self.assertEqual(res["decision"], "allow", res)
        self.assertNotIn("hold_block", [s[0] for s in specs])
        res, specs = decide(Led(), ret(), handback=False)
        self.assertEqual(res["decision"], "block", res)          # positive control: before the hand-back it is a block
        # open claim, cap spent, hand-back delivered: plain stop, claims to main as NOT-PASS
        led = Led().registered("c1").add("hold_opened_author", None, T0 + 2, OWNER, claims=["c1"])
        denies(led, ["c1"], S.const("C10_handback_denies"))
        res, specs = decide(led, ret(), handback=True)
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test for the open-claim stop after the capped hand-back (released to main, no counted block);
        # failure was "none: new file; a hold_block here would mean the author is blocked again after the hook already let the hand-back through";
        # verdict: HOOK-WRONG (kept as the contract: past the cap the stop is plain); evidence: _claim_author.py:770 (author_released_unverified cause handback-cap); action: none, test added.
        self.assertEqual(res["decision"], "handed", res)
        rel = [s for s in specs if s[0] == "author_released_unverified"]
        self.assertEqual(rel[0][3]["cause"], "handback-cap")
        self.assertNotIn("hold_block", [s[0] for s in specs])
        led2 = Led().registered("c1").add("hold_opened_author", None, T0 + 2, OWNER, claims=["c1"])
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. A delivered hand-back with a REGISTERED claim and a spent-or-unspent cap goes to main at once
        # (`idle-after-report`, `_claim_author.py` L830-835: no later stop can dispatch), so `handback=True` never blocks; the
        # control for "held below the cap" is the stop BEFORE the hand-back (`handback=False`), which is the counted block.
        res, _ = decide(led2, ret(), handback=False)
        self.assertEqual(res["decision"], "block", res)

    def test_t6_unresolved_text_names_amendment_reason_cap_and_ceiling(self):
        """The unresolved correction has one NEXT naming `amendment:` and `reason:`, and one DETAIL line each for C7 and C8 (values from the schema)."""
        text = A.block_text("author-outstanding-claims", claim_ids=["c1"], unresolved=True)
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test for the unresolved-claim correction (one NEXT, DETAIL lines with the schema caps);
        # failure was "none: new file; the old text said 'one word' and had no amendment/reason fields or cap lines, which these asserts reject";
        # verdict: HOOK-WRONG (kept as the contract: the NEXT names the amendment form, the DETAIL lines come from the schema); evidence: claim_schema.json:425-426, SID-009 M1; action: none, test added.
        lines = text.split("\n")
        self.assertEqual(sum(1 for x in lines if x.startswith("NEXT:")), 1, text)
        nxt = [x for x in lines if x.startswith("NEXT:")][0]
        self.assertIn('"amendment:"', nxt)
        self.assertIn('"reason:"', nxt)
        self.assertIn("docs/harness/claim-authoring-unified.md", nxt)
        self.assertNotIn("one word", text)
        c7, c8 = S.const("C7_amend_cap"), S.const("C8_author_hold_ceiling")
        self.assertIn("DETAIL: Amendment cap C7 is %d per claim; amendment %d is refused." % (c7, c7 + 1), lines)
        self.assertIn("DETAIL: After C8=%d held stops your claims count NOT-PASS and the return goes to main NOT RELIABLE." % c8, lines)
        # positive control: a non-unresolved block of the same kind carries neither line
        self.assertNotIn("Amendment cap", A.block_text("author-outstanding-claims", claim_ids=["c1"], unresolved=False))

    def test_t9_waiting_with_child_is_silent_here(self):
        """Live child: the hand-back gate answers a `waiting` hand-back with a live non-audit child silently (the live gate owns the one text);
        the same message with no child is denied."""
        led = Led().pending("c1").add("child_launched", None, T0 + 5, OWNER, tool="Agent", child_type="debug", tool_use_id="t1")
        res, _ = run_handback(led, payload(ret(state="waiting")))
        # HOOK-CHANGE-TRIAGE hook-message-contract: new test that the hand-back gate stays silent for a waiting hand-back with a live child;
        # failure was "none: new file; a second text from this gate would duplicate the live gate's one text and fail the allow";
        # verdict: HOOK-WRONG (kept as the contract: one hook owns one message); evidence: _claim_author.py:552 and :568 (allow waiting-with-child), SID-009 M4 (silent pass); action: none, test added.
        self.assertEqual((res["decision"], res["why"]), ("allow", "waiting-with-child"), res)
        res, _ = run_handback(Led().pending("c1"), payload(ret(state="waiting")))
        self.assertEqual(res["decision"], "deny", res)


if __name__ == "__main__":
    unittest.main()
