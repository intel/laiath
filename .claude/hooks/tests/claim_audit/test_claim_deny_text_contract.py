# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Mechanical part of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009) for the
claim-audit deny texts in `claim_schema.json` `deny_text`: every kind has a non-empty cause and fix within budget, one system sentence
derives from the cause, and no two kinds share the same cause AND fix. Judging whether the fix is the right action is the cold-read check."""
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_schema as S  # noqa: E402

CAUSE_FIX_MAX_BYTES = 600        # playbook R4: cause + fix of one kind, before any tail (id map, reviewer blocks, exact prompt)
KIND_COUNT_PINNED = 54           # a new kind must come with a row here and a test that fires it (R9): bump this with that test (44 + amend_decided, amend_pending, lifetime_cap, not_material, +handback_open, +upward_background_live, handback_spent, +upward_message_open, upward_message_none, +entry_downstream_agent fired by test_w7_b6_gate.py TestEntryDownstreamAgentVariant)


class ClaimDenyTextContract(unittest.TestCase):
    def test_every_kind_has_a_cause_and_a_fix_within_budget(self):
        for kind, pair in S.schema()["deny_text"].items():
            with self.subTest(kind=kind):
                self.assertEqual(len(pair), 2)
                cause, fix = pair
                self.assertTrue(cause.strip() and fix.strip())
                self.assertLessEqual(len((cause + fix).encode("utf-8")), CAUSE_FIX_MAX_BYTES)
                self.assertNotIn("\n", cause + fix)                  # one line each: the hook prints cause and fix as lines 2 and 3

    def test_handback_texts_are_short_and_carry_no_retry_advice(self):
        """Each hand-back text (cause + fix, placeholders filled) is under 200 chars, one NEXT, no repeat/again/retry; the first denial
        stays inside the 1300 B / 400 B line caps. Positive control: a text with 'retry' or a long text is caught by the same predicate."""
        sch = S.schema()
        texts = {k: " ".join(sch["deny_text"][k]) for k in ("upward_background_live", "handback_spent")}
        for k, fix in sch["handback_fix"].items():
            texts["handback_open." + k] = sch["deny_text"]["handback_open"][0] + " " + fix
        import _claim_author as A
        texts["handback_open.fail"] = sch["deny_text"]["handback_open"][0] + " " + A.HANDBACK_FIX_FAIL

        def bad(t):
            t = t.replace("{ids}", "c56, c57").replace("{states}", "c56 PENDING, c57 REGISTERED").replace("{left}", "1320")
            low = t.lower()
            return len(t) >= 200 or any(w in low for w in ("repeat", "again", "retry"))
        for k, t in texts.items():
            with self.subTest(kind=k):
                self.assertFalse(bad(t), t)
        self.assertTrue(bad("Do not retry this call."))                     # positive controls
        self.assertTrue(bad("x" * 200))
        msg = S.contract_message("claim-handback-gate", "denied", "handback_open", "Open claim c1 PENDING.", texts["handback_open.pending"])
        self.assertLessEqual(len(msg.encode()), S.HOOK_FIRST_MAX_BYTES)
        self.assertTrue(all(len(x.encode()) <= S.HOOK_LINE_MAX_BYTES for x in msg.split("\n")))
        self.assertNotIn("STOP:", msg)
        self.assertIn("STOP:", S.contract_message("claim-handback-gate", "denied", "other_kind", "c.", "f."))

    def test_owner_text_names_the_drift_repair(self):
        """The `owner` deny names how to repair another agent's drifted PASS and that a drifted design_premise PASS stands at the null check."""
        cause, fix = S.schema()["deny_text"]["owner"]
        self.assertIn("main may name any", fix)
        self.assertIn("drifted PASS declare a new claim under a fresh label", fix)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json owner fix drops the null-check sentence (one NEXT, M2);
        # failure was "'drifted design_premise PASS stands at the null check' not found in "name only y"; verdict: TEST-WRONG;
        # evidence: SID-009 M2; test_claim_deny_text_contract.py:58 keeps the repair pin; action: test edited.
        self.assertLessEqual(len((cause + fix).encode("utf-8")), CAUSE_FIX_MAX_BYTES)

    def test_no_two_kinds_share_cause_and_fix(self):
        seen = {}
        for kind, pair in S.schema()["deny_text"].items():
            self.assertNotIn(tuple(pair), seen, "%s and %s carry the same text" % (kind, seen.get(tuple(pair))))
            seen[tuple(pair)] = kind

    def test_kind_count_is_pinned_so_a_new_kind_is_reviewed(self):
        self.assertEqual(len(S.schema()["deny_text"]), KIND_COUNT_PINNED)


if __name__ == "__main__":
    unittest.main()
