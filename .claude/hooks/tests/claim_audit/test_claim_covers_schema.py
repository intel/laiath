#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`covers_wp` schema validation, fixed-at-registration amendment rule, fold/dossier round-trip, and fix-successor inheritance.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_covers_schema.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_covers_schema.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_schema as S  # noqa: E402

T0 = 10_000.0
OWNER = "s1:plan"
MAIN = "s1:main"
FINDING = {"scope": "core", "impact": "part", "cost": "S", "detail": "missing check"}


def _entry(**kw):
    e = {
        "claim": "The implement stage checks every branch condition",
        "label": "impl-check",
        "claim_kind": "design_premise",
        "criticality": "critical",
        "irreversible_downstream": False,
        "downstream_agent": "implement",
        "evidence": ["cmd:pytest -q"],
    }
    e.update(kw)
    return e


def _declared_row(seq, cid, owner=OWNER, **data):
    d = {
        "label": f"lbl-{cid}",
        "text": f"claim text for {cid}",
        "evidence": ["cmd:pytest -q"],
        "evidence_hash": {},
        "claim_kind": "design_premise",
        "critical": True,
        "irrev": False,
        "downstream": "implement",
        "task": "t1",
    }
    d.update(data)
    return {"seq": seq, "at": T0 + seq, "kind": "declared", "claim_id": cid, "owner": owner, "data": d}


def _fail_claim_rows(seq_start, cid, owner=OWNER, **declared_kw):
    rows = [_declared_row(seq_start, cid, owner=owner, **declared_kw)]
    s = seq_start + 1
    rows.append({"seq": s, "at": T0 + s, "kind": "dispatched", "claim_id": cid, "owner": owner, "data": {"round": 1}})
    s += 1
    rows.append({
        "seq": s, "at": T0 + s, "kind": "reviewer_launched", "claim_id": cid, "owner": owner,
        "data": {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True},
    })
    s += 1
    rows.append({
        "seq": s, "at": T0 + s, "kind": "verdict", "claim_id": cid, "owner": owner,
        "data": {"round": 1, "revision": 1, "seat": "s0", "verdict": "REFUTE", "prompt_ok": True,
                 "finding": FINDING, "reason": "bad"},
    })
    s += 1
    rows.append({
        "seq": s, "at": T0 + s, "kind": "verdict", "claim_id": cid, "owner": owner,
        "data": {"round": 1, "revision": 1, "seat": "s1", "verdict": "REFUTE", "prompt_ok": True,
                 "finding": FINDING, "reason": "bad"},
    })
    return rows


class TestCoversWpSchemaAndFold(unittest.TestCase):
    def test_covers_wp_grammar_table(self):
        sch = S.schema()
        self.assertEqual(sch["schema_version"], 2)
        self.assertIn("covers_wp", sch["claim_fields"]["optional"])
        self.assertIn("covers_wp", sch["event_data"]["declared"])

        valid_cases = [
            ("WP1", ["WP1"]),
            ("WP-HOLD,FIX*", ["WP-HOLD", "FIX*"]),
        ]
        for raw, expected_tokens in valid_cases:
            with self.subTest(valid=raw):
                self.assertEqual(S.covers_tokens(raw), expected_tokens)
                self.assertEqual(S.validate_claim(_entry(covers_wp=raw)), [])

        invalid_tokens = ["*", "", "a b", "a,,b", 123, ["WP1"], None]
        for raw in invalid_tokens:
            with self.subTest(invalid_token=raw):
                self.assertIsNone(S.covers_tokens(raw))
                probs = S.validate_claim(_entry(covers_wp=raw))
                self.assertTrue(probs, raw)
                self.assertEqual(S.refusal_kind(probs), "entry")
                self.assertTrue(any("covers_wp" in p for p in probs), probs)

        over_cap = "a" * (S.const("supplement_item_max_chars") + 1)
        probs = S.validate_claim(_entry(covers_wp=over_cap))
        self.assertTrue(probs)
        self.assertEqual(S.refusal_kind(probs), "entry")
        self.assertTrue(any("covers_wp" in p and "longer than" in p for p in probs), probs)

    def test_covers_wp_refused_for_non_implement(self):
        for ds in ("kernel-design-impl", "plan", "check", "none"):
            with self.subTest(downstream_agent=ds):
                probs = S.validate_claim(_entry(downstream_agent=ds, covers_wp="WP1"))
                self.assertTrue(probs)
                self.assertEqual(S.refusal_kind(probs), "entry")
                self.assertTrue(any("covers_wp" in p for p in probs), probs)

    def test_covers_wp_fixed_at_registration(self):
        self.assertIn("covers_wp", S.schema()["deny_text"]["fixed_attribute"][0])

        cur_with = {
            "text": "The implement stage checks every branch condition",
            "evidence": ["cmd:pytest -q"],
            "reason": "",
            "claim_kind": "design_premise",
            "criticality": "critical",
            "irreversible_downstream": False,
            "downstream_agent": "implement",
            "covers_wp": "WP1",
        }
        cur_without = dict(cur_with)
        cur_without.pop("covers_wp")

        # Amend carrying a different or added value is refused both before and after round 1.
        for opened_ever in (False, True):
            for base_cur, bad_val, desc in (
                (cur_with, "WP2", "different"),
                (cur_without, "WP1", "added"),
            ):
                with self.subTest(opened_ever=opened_ever, case=desc):
                    cur = dict(base_cur, opened_ever=opened_ever)
                    amend = _entry(
                        claim="Updated claim text after review",
                        covers_wp=bad_val,
                        amendment={"reason": "clarified scope"},
                    )
                    probs = S.validate_amendment(amend, cur)
                    self.assertEqual([S.problem_kind(p) for p in probs], ["fixed_attribute"])
                    self.assertEqual(probs, ["fixed_attribute: covers_wp fixed at registration"])

            # Amend omitting covers_wp is accepted (both pre-round and post-round).
            with self.subTest(opened_ever=opened_ever, case="omit_accepted"):
                cur = dict(cur_with, opened_ever=opened_ever)
                amend = _entry(
                    claim="Updated claim text after review",
                    amendment={"reason": "clarified scope"},
                )
                self.assertEqual(S.validate_amendment(amend, cur), [])

        # Re-declaration omitting covers_wp is not a difference and classifies as `same`.
        redecl_omit = _entry()
        self.assertEqual(S._differences(redecl_omit, cur_with), [])
        self.assertEqual(S.classify_redeclaration(redecl_omit, cur_with), "same")

        # Re-declaration carrying the same value is also `same`.
        redecl_same = _entry(covers_wp="WP1")
        self.assertEqual(S._differences(redecl_same, cur_with), [])
        self.assertEqual(S.classify_redeclaration(redecl_same, cur_with), "same")

        # Folding an `amended` row keeps the declared `covers_wp` unchanged.
        rows = [
            _declared_row(1, "c1", covers_wp="WP1", text="Original claim text"),
            {"seq": 2, "at": T0 + 2, "kind": "amended", "claim_id": "c1", "owner": OWNER,
             "data": {"text": "Updated claim text", "evidence": ["cmd:pytest -q"], "evidence_hash": {},
                      "claim_kind": "design_premise", "critical": True, "irrev": False,
                      "downstream": "implement", "reason": "clarified"}},
        ]
        f = F.fold(rows, T0 + 10)
        self.assertEqual(f.claims["c1"].decl["covers_wp"], "WP1")
        self.assertEqual(f.dossier("c1")["declared"]["covers_wp"], "WP1")

    def test_covers_wp_roundtrips_declared_dossier_current(self):
        entry_with = _entry(covers_wp="WP-HOLD,FIX*")
        data_with = S.entry_to_data(entry_with, "declared", {"a.py": "deadbeef"}, task="t1")
        self.assertEqual(data_with["covers_wp"], "WP-HOLD,FIX*")
        self.assertLessEqual(set(data_with), set(S.schema()["event_data"]["declared"]))

        entry_without = _entry()
        data_without = S.entry_to_data(entry_without, "declared", {"a.py": "deadbeef"}, task="t1")
        self.assertNotIn("covers_wp", data_without)

        rows = [
            {"seq": 1, "at": T0 + 1, "kind": "declared", "claim_id": "c1", "owner": OWNER, "data": data_with},
            {"seq": 2, "at": T0 + 2, "kind": "declared", "claim_id": "c2", "owner": OWNER, "data": data_without},
        ]
        f = F.fold(rows, T0 + 10)

        d1 = f.dossier("c1")
        self.assertEqual(d1["declared"]["covers_wp"], "WP-HOLD,FIX*")
        cur1 = S.current_from_dossier(d1)
        self.assertEqual(cur1["covers_wp"], "WP-HOLD,FIX*")
        self.assertEqual(S._differences(entry_with, cur1), [])

        d2 = f.dossier("c2")
        self.assertNotIn("covers_wp", d2["declared"])
        cur2 = S.current_from_dossier(d2)
        self.assertNotIn("covers_wp", cur2)
        self.assertEqual(S._differences(entry_without, cur2), [])

    def test_covers_wp_invalid_stored_value_binds_nothing(self):
        for idx, bad in enumerate((123, None, ["WP1"], "*", "", "a b", "a,,b"), start=1):
            cid = f"c{idx}"
            with self.subTest(bad=bad):
                f = F.fold([_declared_row(1, cid, covers_wp=bad)], T0 + 10)
                self.assertEqual(f.claims[cid].decl["covers_wp"], "")
                self.assertEqual(f.dossier(cid)["declared"]["covers_wp"], "")

    def test_covers_wp_inherited_by_fix_successor(self):
        def check_auto_link():
            rows = _fail_claim_rows(1, "c1", covers_wp="WP1")
            rows.append({"seq": 6, "at": T0 + 6, "kind": "decision", "claim_id": "c1", "owner": MAIN,
                         "data": {"chosen": "fix-full"}})
            rows.append(_declared_row(7, "c2", owner=MAIN, text="Fix applied for c1", succeeds="c1"))
            f = F.fold(rows, T0 + 10)
            return f.claims["c2"], f.dossier("c2")

        def check_decision_link():
            rows = _fail_claim_rows(1, "c1", covers_wp="WP1")
            rows.append(_declared_row(6, "c2", owner=MAIN, text="Fix applied for c1"))
            rows.append({"seq": 7, "at": T0 + 7, "kind": "decision", "claim_id": "c1", "owner": MAIN,
                         "data": {"chosen": "fix-full", "successor": "c2"}})
            f = F.fold(rows, T0 + 10)
            return f.claims["c2"], f.dossier("c2")

        def check_own_value_kept():
            rows = _fail_claim_rows(1, "c1", covers_wp="WP1")
            rows.append({"seq": 6, "at": T0 + 6, "kind": "decision", "claim_id": "c1", "owner": MAIN,
                         "data": {"chosen": "fix-full"}})
            rows.append(_declared_row(7, "c2", owner=MAIN, text="Fix applied for c1", succeeds="c1", covers_wp="WP3"))
            f = F.fold(rows, T0 + 10)
            return f.claims["c2"], f.dossier("c2")

        def check_pred_without_key():
            rows = _fail_claim_rows(1, "c1")
            rows.append({"seq": 6, "at": T0 + 6, "kind": "decision", "claim_id": "c1", "owner": MAIN,
                         "data": {"chosen": "fix-full"}})
            rows.append(_declared_row(7, "c2", owner=MAIN, text="Fix applied for c1", succeeds="c1"))
            f = F.fold(rows, T0 + 10)
            return f.claims["c2"], f.dossier("c2")

        def check_two_preds(cov1, cov2, own=None):
            rows = _fail_claim_rows(1, "c1", **({"covers_wp": cov1} if cov1 is not None else {}))
            rows += _fail_claim_rows(6, "c2", **({"covers_wp": cov2} if cov2 is not None else {}))
            rows.append({"seq": 11, "at": T0 + 11, "kind": "decision", "claim_id": "c1", "owner": MAIN,
                         "data": {"chosen": "fix-full"}})
            extra = {"succeeds": "c1"}
            if own is not None:
                extra["covers_wp"] = own
            rows.append(_declared_row(12, "c3", owner=MAIN, text="Combined fix for c1 and c2", **extra))
            rows.append({"seq": 13, "at": T0 + 13, "kind": "decision", "claim_id": "c2", "owner": MAIN,
                         "data": {"chosen": "fix-full", "successor": "c3"}})
            f = F.fold(rows, T0 + 20)
            return f.claims["c3"], f.dossier("c3")

        cases = [
            ("auto_link_inherits", check_auto_link, True, "WP1", True),
            ("decision_fix_full_inherits", check_decision_link, True, "WP1", True),
            ("own_value_kept", check_own_value_kept, True, "WP3", False),
            ("pred_without_key", check_pred_without_key, False, None, False),
            ("two_preds_union_distinct", lambda: check_two_preds("WP1", "WP2"), True, "WP1,WP2", True),
            ("two_preds_union_dedup", lambda: check_two_preds("WP1", "WP1,WP2"), True, "WP1,WP2", True),
            ("own_plus_two_preds", lambda: check_two_preds("WP1", "WP2", own="WP3"), True, "WP3", False),
            ("second_pred_invalid", lambda: check_two_preds("WP1", "*"), True, "WP1", True),
        ]
        for name, fn, has_key, want_val, want_inherited in cases:
            with self.subTest(case=name):
                c, d = fn()
                self.assertEqual(c.covers_inherited, want_inherited)
                if has_key:
                    self.assertEqual(c.decl["covers_wp"], want_val)
                    self.assertEqual(d["declared"]["covers_wp"], want_val)
                else:
                    self.assertNotIn("covers_wp", c.decl)
                    self.assertNotIn("covers_wp", d["declared"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
