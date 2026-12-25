#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Claim dossier, renderings, amendment validation and upcasters (claim-audit plan section 6.1): the dossier is a pure fold
of the ledger (revisions oldest first, latest last); the DOWNSTREAM rendering carries the full history, the
REVIEWER rendering never carries verdict labels, outcomes or PASS data; size caps and determinism; unknown
schema versions fail open; amendment rules in the fold.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_dossier_render.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_dossier_render.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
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
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

FIND = {"scope": "core", "impact": "part", "cost": "S", "detail": "missing rollback path"}


class Ledger:
    def __init__(self):
        self.rows, self.t = [], 1000

    def add(self, kind, cid, owner="a", **data):
        self.t += 1
        self.rows.append({"seq": len(self.rows) + 1, "at": self.t, "kind": kind, "claim_id": cid,
                          "owner": owner, "data": data})
        return self

    def declare(self, cid="c1", text="v1 text", **kw):
        return self.add("declared", cid, text=text, claim_kind="other", **kw)

    def open_round(self, cid="c1"):
        return self.add("dispatched", cid, round=1)

    def verdict(self, cid, seat, v, rnd=1, rev=None, finding=None, prompt_ok=True):
        d = {"round": rnd, "seat": seat, "verdict": v, "prompt_ok": prompt_ok}
        if rev is not None:
            d["revision"] = rev
        if finding:
            d["finding"] = finding
        return self.add("verdict", cid, **d)

    def fold(self):
        return F.fold(self.rows)


def passed():
    lg = Ledger().declare(evidence=["ev-a"]).open_round()
    for s in ("s0", "s1", "s2"):
        lg.verdict("c1", s, "CONFIRM", rev=1)
    return lg


class TestDossier(unittest.TestCase):
    def test_revisions_oldest_first_latest_last(self):
        lg = Ledger().declare().open_round().verdict("c1", "s0", "REFUTE", rev=1, finding=FIND)
        lg.add("amended", "c1", text="v2 text", reason="added rollback", evidence=["ev-b"])
        d = lg.fold().dossier("c1")
        self.assertEqual([r["rev"] for r in d["revisions"]], [1, 2])
        self.assertEqual(d["revisions"][-1]["text"], "v2 text")
        self.assertEqual(d["revisions"][0]["text"], "v1 text")
        self.assertEqual(d["revisions"][0]["outcome"], "VOIDED")
        self.assertEqual(d["revision_current"], 2)

    def test_dossier_is_a_pure_function_of_the_rows(self):
        lg = passed()
        self.assertEqual(lg.fold().dossier("c1"), lg.fold().dossier("c1"))

    def test_pass_record_and_frozen_text(self):
        d = passed().fold().dossier("c1")
        self.assertEqual(d["state"], "PASS")
        self.assertEqual(d["pass"]["revision"], 1)
        lg = passed().add("amended", "c1", text="sneaky", reason="try")
        f = lg.fold()
        self.assertEqual(f.dossier("c1")["revisions"][-1]["text"], "v1 text")
        self.assertTrue(any(p.startswith("amended_invalid") for p in f.problems))

    def test_amend_cap_is_enforced_in_the_fold(self):
        lg = Ledger().declare()
        for i in range(S.const("C7_amend_cap") + 1):
            lg.add("amended", "c1", text=f"t{i}", reason=f"r{i}")
        f = lg.fold()
        self.assertEqual(f.dossier("c1")["revision_current"], 1 + S.const("C7_amend_cap"))
        self.assertTrue(any(p.startswith("amended_invalid") for p in f.problems))

    def test_amend_requires_reason_and_floors_only_rise(self):
        lg = Ledger().declare(critical=True).add("amended", "c1", text="x", reason="")
        lg.add("amended", "c1", text="y", reason="lower floor", critical=False)
        f = lg.fold()
        self.assertEqual(f.dossier("c1")["revision_current"], 1)
        self.assertEqual(len([p for p in f.problems if p.startswith("amended_invalid")]), 2)

    def test_supersede_flags_the_old_pass_and_ends_its_credit(self):
        lg = passed().add("declared", "c2", text="corrected", supersedes="c1", reason="first pass missed X",
                          claim_kind="other")
        f = lg.fold()
        self.assertEqual(f.dossier("c1")["pass_superseded_by"], "c2")
        self.assertEqual(f.dossier("c1")["state"], "PASS")
        self.assertEqual(f.dossier("c2")["lineage"]["supersedes"], "c1")

    def test_supersede_of_a_non_pass_is_recorded_and_not_applied(self):
        lg = Ledger().declare().add("declared", "c2", text="t", supersedes="c1", reason="r", claim_kind="other")
        f = lg.fold()
        self.assertTrue(any(p.startswith("supersedes_invalid") for p in f.problems))
        self.assertIsNone(f.dossier("c1")["pass_superseded_by"])


class TestRender(unittest.TestCase):
    def amended(self):
        lg = Ledger().declare(evidence=["ev-a"]).open_round()
        lg.verdict("c1", "s0", "REFUTE", rev=1, finding=FIND)
        lg.add("amended", "c1", text="v2 text", reason="added rollback", evidence=["ev-b"])
        return lg.fold().dossier("c1")

    def test_downstream_carries_full_history_with_outcomes(self):
        out = R.render(self.amended(), "downstream")
        for needle in ("v1 text", "v2 text", "ev-a", "ev-b", "missing rollback path", "added rollback", "VOIDED"):
            self.assertIn(needle, out)
        self.assertLess(out.index("v2 text"), out.index("v1 text"))          # latest first, then newest earlier

    def test_downstream_shows_pass_and_superseded_state(self):
        lg = passed().add("declared", "c2", text="t", supersedes="c1", reason="r", claim_kind="other")
        out = R.render(lg.fold().dossier("c1"), "downstream")
        self.assertIn("PASS at revision 1", out)
        self.assertIn("superseded by claim c2", out)

    def test_reviewer_never_sees_verdict_labels_outcomes_or_pass_data(self):
        out = R.render(self.amended(), "reviewer")
        for needle in ("v1 text", "ev-a", "missing rollback path", "added rollback"):
            self.assertIn(needle, out)
        for banned in ("VOIDED", "REFUTE", "CONFIRM", "PASS", "outcome", "verdicts:"):
            self.assertNotIn(banned, out)
        lg = passed().add("declared", "c2", text="t", supersedes="c1", reason="r", claim_kind="other")
        rv = R.render(lg.fold().dossier("c2"), "reviewer")
        self.assertNotIn("PASS", rv)
        self.assertNotIn("confirmer", rv)

    def test_size_cap_and_named_omission(self):
        lg = Ledger().declare(text="x" * 5000, evidence=[f"first-{i} " + "e" * 400 for i in range(12)])
        for i in range(S.const("C7_amend_cap")):
            lg.add("amended", "c1", text=f"latest-{i}", reason=f"reason {i}",
                   evidence=[f"rev{i}-{j} " + "e" * 400 for j in range(12)])
        out = R.render(lg.fold().dossier("c1"), "downstream")
        self.assertLessEqual(len(out), S.const("supplement_max_chars"))
        self.assertRegex(out, r"\d+ earlier revision\(s\) omitted, see ledger")
        self.assertIn("latest-2", out)                                     # the latest revision is never dropped
        self.assertNotIn("first-0 ", out)                                  # the oldest is the one omitted

    def test_item_and_text_clipping(self):
        lg = Ledger().declare(text="y" * 5000, evidence=["z" * 5000])
        out = R.render(lg.fold().dossier("c1"), "downstream")
        self.assertIn(R.MARK.strip(), out)
        self.assertLess(len(out), S.const("supplement_max_chars"))

    def test_determinism_and_audience_check(self):
        d = self.amended()
        self.assertEqual(R.render(d, "downstream"), R.render(d, "downstream"))
        with self.assertRaises(ValueError):
            R.render(d, "everyone")


class TestSchemaVersions(unittest.TestCase):
    def test_unknown_newer_row_version_is_a_problem_not_a_crash(self):
        lg = Ledger().declare()
        lg.rows.append({"seq": 2, "at": 2000, "kind": "amended", "claim_id": "c1", "owner": "a", "v": 999,
                        "data": {"text": "x", "reason": "r"}})
        f = lg.fold()
        self.assertEqual(f.problems, ["unknown_version:seq2"])                          # the row identity is kept
        self.assertEqual(f.dossier("c1")["revision_current"], 1)

    def test_upcaster_chain_runs_in_memory_only(self):
        cur = S.schema()["schema_version"]
        row = {"v": cur - 1, "kind": "declared", "data": {}}
        orig = {**row, "data": dict(row["data"])}
        out = S.upcast_row(row, {cur - 1: lambda r: {**r, "data": {**r["data"], "up": 1}}})
        self.assertEqual((out["v"], out["data"]["up"]), (cur, 1))
        self.assertEqual(row, orig)                                        # the stored row is never rewritten

    def test_current_version_passes_through_and_missing_upcaster_is_none(self):
        cur = S.schema()["schema_version"]
        self.assertEqual(S.upcast_row({"v": cur, "kind": "x"}, {})["kind"], "x")
        self.assertIsNone(S.upcast_row({"v": cur - 1}, {}))


class TestValidateAmendment(unittest.TestCase):
    CUR = {"text": "old", "evidence": ["e"], "reason": "first", "claim_kind": "other", "criticality": "routine",
           "irreversible_downstream": False, "downstream_agent": "none", "opened_ever": False}

    def entry(self, **kw):
        e = {"claim": "new", "evidence": ["e"], "claim_kind": "other", "criticality": "routine",
             "irreversible_downstream": False, "downstream_agent": "none", "amendment": {"reason": "fix"}}
        e.update(kw)
        return e

    def test_valid(self):
        self.assertEqual(S.validate_amendment(self.entry(), self.CUR), [])

    def test_empty_or_placeholder_reason(self):
        for r in ("", "  ", "<why>"):
            self.assertTrue(S.validate_amendment(self.entry(amendment={"reason": r}), self.CUR))

    def test_unchanged_reason_and_identical_content(self):
        self.assertTrue(S.validate_amendment(self.entry(amendment={"reason": "first"}), self.CUR))
        # identical content is never an amendment (classify_redeclaration answers `same`, the id is returned):
        # validate_amendment has no "changes nothing" outcome
        self.assertEqual(S.classify_redeclaration(self.entry(claim="old"), self.CUR), "same")
        self.assertEqual(S.validate_amendment(self.entry(claim="old"), self.CUR), [])


class TestFoldTotality(unittest.TestCase):
    """The four malformed rows of the round-9 review plus more: the fold never raises, records a problem, goes on."""

    def test_malformed_rows_are_recorded_and_skipped(self):
        lg = Ledger().declare()
        bad = [{"seq": 2, "at": 1, "kind": "amended", "claim_id": "c1", "owner": "a", "v": "x", "data": {}},
               {"seq": 3, "at": 1, "claim_id": "c1", "data": {}},
               {"seq": 4, "at": "soon", "kind": "amended", "claim_id": "c1", "data": {}},
               {"seq": 5, "at": 1, "kind": "amended", "claim_id": "c1", "data": "text"},
               "not a dict", None, {"seq": 9, "kind": 7}]
        lg.rows += bad
        lg.add("dispatched", "c1", round=1)
        f = lg.fold()
        self.assertEqual(len([p for p in f.problems if p.startswith("malformed_row")]), len(bad))
        self.assertEqual(f.claims["c1"].state, "PENDING")                      # the good rows after the bad ones applied

    def test_missing_version_is_version_one_and_older_without_upcaster_is_named(self):
        row = {"seq": 2, "at": 1, "kind": "dispatched", "claim_id": "c1", "data": {"round": 1}}
        self.assertEqual(S.upcast(dict(row))[1], None)
        cur = S.schema()["schema_version"]
        self.assertEqual(S.upcast({"v": cur + 1}), (None, "unknown_version"))
        self.assertEqual(S.upcast({"v": True}), (None, "malformed_row"))
        if cur > 1:
            self.assertEqual(S.upcast({"v": cur - 1}, {}), (None, "no_upcaster"))

    def test_input_rows_are_not_mutated(self):
        lg = Ledger().declare()
        row = {"seq": 2, "at": 5, "kind": "dispatched", "claim_id": "c1", "data": {"round": 1}}
        before = dict(row)
        F.fold(lg.rows + [row])
        self.assertEqual(row, before)


class TestRevisionBinding(unittest.TestCase):
    def test_a_verdict_without_revision_is_never_counted(self):
        lg = Ledger().declare().open_round()
        for s in ("s0", "s1"):
            lg.verdict("c1", s, "CONFIRM")                                     # no revision field
        f = lg.fold()
        self.assertEqual(f.claims["c1"].state, "PENDING")

    def test_stale_revision_verdicts_do_not_pass_the_amended_claim(self):
        lg = Ledger().declare().open_round()
        lg.add("amended", "c1", text="v2", reason="r")
        lg.open_round()
        for s in ("s0", "s1"):
            lg.verdict("c1", s, "CONFIRM", rev=1)
        self.assertEqual(lg.fold().claims["c1"].state, "PENDING")

    def test_rev_exhausted_voids_the_open_round_and_no_late_quorum_follows(self):
        lg = Ledger().declare()
        for i in range(S.const("C7_amend_cap")):
            lg.add("amended", "c1", text=f"t{i}", reason=f"r{i}")
        lg.open_round()
        lg.add("rev_exhausted", "c1", revision=4)
        for s in ("s0", "s1"):
            lg.verdict("c1", s, "CONFIRM", rev=4)
        f = lg.fold(); c = f.claims["c1"]
        self.assertEqual((c.state, c.rev_exhausted, c.round_void), ("AWAITING_MAIN", True, True))
        f = F.fold(lg.rows, now=10 ** 7)                                       # rests ORPHANED, still no late PASS
        self.assertEqual(f.claims["c1"].state, "ORPHANED")
        self.assertEqual(f.dossier("c1")["revisions"][-1]["outcome"], "VOIDED")

    def test_reg_denied_no_longer_carries_a_state_change(self):
        lg = Ledger().declare()
        lg.rows.append({"seq": 2, "at": 1002, "kind": "reg_denied", "claim_id": None, "owner": "a",
                        "data": {"revision_cap_target": "c1", "kind": "rev_exhausted"}})
        self.assertEqual(lg.fold().claims["c1"].state, "REGISTERED")

    def test_quorate_is_per_revision(self):
        lg = Ledger().declare().open_round()
        for s in ("s0", "s1"):
            lg.verdict("c1", s, "REFUTE", rev=1, finding=FIND)
        lg.add("amended", "c1", text="v2", reason="r")
        c = lg.fold().claims["c1"]
        self.assertEqual((c.state, c.quorate), ("REGISTERED", False))


class TestCriticalityRecompute(unittest.TestCase):
    def test_kind_or_downstream_change_before_the_first_round_recomputes_and_is_sticky(self):
        lg = Ledger().declare().add("amended", "c1", claim_kind="root_cause", reason="really a root cause")
        self.assertTrue(lg.fold().claims["c1"].critical)
        lg.add("amended", "c1", downstream="kernel-implement", reason="r2")
        c = lg.fold().claims["c1"]
        self.assertEqual((c.critical, c.downstream), (True, "kernel-implement"))

    def test_kind_fixed_after_the_first_round(self):
        lg = Ledger().declare().open_round().add("amended", "c1", claim_kind="root_cause", reason="r")
        f = lg.fold()
        self.assertEqual(f.claims["c1"].claim_kind, "other")
        self.assertTrue(any(p.startswith("amended_invalid") for p in f.problems))

    def test_derived_criticality_is_sticky_and_a_routine_entry_is_not_a_floor_breach(self):
        lg = Ledger().declare(downstream="kernel-implement").add("amended", "c1", critical=False, text="t", reason="r")
        f = lg.fold()
        self.assertEqual((f.claims["c1"].critical, f.claims["c1"].revision), (True, 2))     # declared flag was never raised
        self.assertEqual(f.problems, [])
        self.assertEqual(f.dossier("c1")["declared"]["critical"], False)                    # the guard compares declared values

    def test_declared_flag_cannot_be_lowered(self):
        lg = Ledger().declare(critical=True).add("amended", "c1", critical=False, text="t", reason="r")
        f = lg.fold()
        self.assertEqual(f.claims["c1"].revision, 1)
        self.assertTrue(any(p.startswith("amended_invalid") for p in f.problems))


class TestDossierShape(unittest.TestCase):
    def test_plan_61_fields(self):
        lg = Ledger().declare(evidence=["ev-a"], evidence_hash={"ev-a": "ab"}).open_round()
        lg.add("reviewer_launched", "c1", round=1, revision=1, launcher="claim-audit-dispatcher")
        lg.verdict("c1", "s0", "REFUTE", rev=1, finding=FIND)
        lg.add("amended", "c1", text="v2", reason="added rollback", addresses=["f1"], evidence=["ev-b"])
        d = lg.fold().dossier("c1")
        r1, r2 = d["revisions"]
        self.assertEqual(r1["evidence_hash"], {"ev-a": "ab"})
        self.assertEqual(r1["metadata"]["claim_kind"], "other")
        self.assertEqual(r1["rounds"][0]["launchers"], ["claim-audit-dispatcher"])
        self.assertEqual(r1["rounds"][0]["seats"][0]["verdict"], "REFUTE")
        self.assertEqual(r1["rounds"][0]["seats"][0]["launcher"], "claim-audit-dispatcher")
        self.assertEqual(r1["outcome"], "VOIDED")
        self.assertIsNone(r1["amendment"])
        self.assertEqual(r2["amendment"], {"reason": "added rollback", "addresses": ["f1"],
                                           "changed_fields": ["text", "evidence"]})
        self.assertEqual(r2["outcome"], "OPEN")

    def test_pass_quorum_and_outcome_enum(self):
        d = passed().fold().dossier("c1")
        self.assertEqual(d["pass"]["quorum"], {"confirm": 2, "seats": 2})
        self.assertEqual(d["revisions"][-1]["outcome"], "PASS")
        lg = Ledger().declare().open_round()
        for s in ("s0", "s1"):
            lg.verdict("c1", s, "REFUTE", rev=1, finding=FIND)
        self.assertEqual(lg.fold().dossier("c1")["revisions"][-1]["outcome"], "FAIL")

    def test_ext_ref_inheritance_comes_from_the_declared_row(self):
        lg = Ledger().declare(ext_ref="old:c3", reason="old pass wrong",
                              ext_inherit={"critical": True, "irrev": True, "floor": 3, "downstream": "kernel-implement"})
        c = lg.fold().claims["c1"]
        self.assertEqual((c.critical, c.irrev, c.sev_floor, c.downstream), (True, True, 3, "kernel-implement"))


class TestRenderHardCap(unittest.TestCase):
    def test_four_revisions_with_twelve_evidence_items_each_stay_under_the_cap_in_both_audiences(self):
        lg = Ledger().declare(text="a " * 900, evidence=[f"e{i} " + "x" * 600 for i in range(12)])
        lg.open_round().verdict("c1", "s0", "REFUTE", rev=1, finding={**FIND, "detail": "d" * 900})
        for i in range(S.const("C7_amend_cap")):
            lg.add("amended", "c1", text=("b%d " % i) * 900, reason="r" * 900,
                   evidence=[f"rev{i}-{j} " + "y" * 600 for j in range(12)])
        d = lg.fold().dossier("c1")
        cap = S.const("supplement_max_chars")
        for aud in ("downstream", "reviewer"):
            out = R.render(d, aud)
            self.assertLessEqual(len(out), cap, aud)
            self.assertIn("claim c1", out)

    def test_extreme_head_fields_still_respect_the_cap(self):
        lg = Ledger().declare()
        d = lg.fold().dossier("c1")
        d["claim_id"] = "c" * 20000
        self.assertLessEqual(len(R.render(d, "downstream")), S.const("supplement_max_chars"))

    def test_item_caps_are_named(self):
        lg = Ledger().declare(evidence=[f"e{i}" for i in range(12)])
        out = R.render(lg.fold().dossier("c1"), "downstream")
        self.assertIn("4 more evidence item(s) omitted, see ledger", out)


class TestRenderContract(unittest.TestCase):
    """Round 12 (L13): the generated header template, the stamps and the layout are pinned by tests."""

    @staticmethod
    def two_claims():
        lg = Ledger().declare("c1", "first claim", evidence=["ev-a", "cmd:x"]).declare("c2", "second", evidence=["ev-b"])
        lg.open_round("c1").open_round("c2")
        return lg.fold()

    def test_b6_the_reviewer_prompt_has_the_shape_of_the_schema_header_format_template(self):
        """The agent files carry `text["header-format"]` and an LLM reproduces it; the hook builds the prompt with
        `reviewer_prompt`. `template_problems` matches the template to the built prompt line by line (`gen_claim_text.py`
        refuses to run while it reports one), so a change to either side alone fails here."""
        tpl = S.schema()["text"]["header-format"]
        self.assertEqual(R.template_problems(), [])
        self.assertEqual(len(tpl), 7)
        for i, drift in ((1, "turn: <1|2>"), (2, "x"), (3, "--- block <id1> ---"), (5, "proof:"), (6, "* <path>")):
            bad = tpl[:i] + [drift] + tpl[i + 1:]
            self.assertTrue(R.template_problems(bad), (i, drift))
        self.assertTrue(R.template_problems(tpl[:-1]))                            # an item line is part of the template
        f = self.two_claims()
        prompt = R.reviewer_prompt([f.dossier("c1"), f.dossier("c2")], 1)
        self.assertEqual(R._BLK.findall(prompt), [("c1", "1"), ("c2", "1")])
        self.assertEqual(R.parse_reviewer_header(prompt), (["c1", "c2"], 1, {"c1": 1, "c2": 1}))

    def test_b7_a_reviewer_prompt_does_not_depend_on_dossier_version(self):
        """The launch check and the S2 recorder rebuild the prompt: only `render_version` may change its text."""
        lg = Ledger().declare(evidence=["ev-a"]).open_round()
        lg.verdict("c1", "s0", "REFUTE", rev=1, finding=FIND)
        lg.add("amended", "c1", text="v2 text", reason="why", evidence=["ev-b"])
        lg.open_round()
        d = lg.fold().dossier("c1")
        bumped = {**d, "dossier_version": d["dossier_version"] + 7}
        self.assertEqual(R.render(d, "reviewer"), R.render(bumped, "reviewer"))
        self.assertEqual(R.reviewer_prompt([d], 1), R.reviewer_prompt([bumped], 1))
        self.assertNotIn("dossier_version", R.reviewer_prompt([d], 1))
        self.assertIn(f"dossier_version {d['dossier_version']}", R.render(d, "downstream"))   # the downstream stamp stays
        self.assertNotEqual(R.render(d, "downstream"), R.render(bumped, "downstream"))
        self.assertIn(f"render_version {S.schema()['versions']['render_version']}", R.render(d, "reviewer"))

    def test_b8_the_render_layout_and_the_dossier_shape_are_pinned_to_their_versions(self):
        """A layout or shape change without a bump fails here. Bump `render_version` (or `dossier_version`) in the schema
        file and add the new hash; the old entries stay (history). The render-affecting caps live in the schema
        constants, so `constants_version` pins them too."""
        lg = Ledger().declare(text="v1 text", evidence=["ev-a", "cmd:x"]).open_round()
        lg.verdict("c1", "s0", "REFUTE", rev=1, finding=FIND)
        lg.verdict("c1", "s1", "CONFIRM", rev=1)
        lg.add("amended", "c1", text="v2 text", reason="added rollback", evidence=["ev-b"])
        lg.open_round()
        d = lg.fold().dossier("c1")
        layout = "\n=====\n".join([R.render(d, "downstream"), R.render(d, "reviewer"), R.reviewer_prompt([d], 1)])
        shape = json.dumps(d, sort_keys=True)
        v = S.schema()["versions"]
        render_pins = {2: "8aabf0a5accd", 3: "074877b432c8"}
        shape_pins = {1: "7d8061d98db2"}
        self.assertEqual(hashlib.sha256(layout.encode()).hexdigest()[:12], render_pins[v["render_version"]])
        self.assertEqual(hashlib.sha256(shape.encode()).hexdigest()[:12], shape_pins[v["dossier_version"]])
        for name, const in (("MAX_EVIDENCE", "evidence_max_items"), ("MAX_FINDINGS", "render_max_findings"),
                            ("MARK", "render_cut_mark")):
            self.assertEqual(getattr(R, name), S.const(const), name)


class TestVerdictSeatJoin(unittest.TestCase):
    def test_a4_1_a_verdict_counts_only_with_the_reviewers_agent_id_as_seat(self):
        """The seat is the reviewer's `agent_id`, the one join key of a verdict: a verdict row with no usable seat can
        never be one of the two that make a quorum (it is audit-only `seat_invalid`)."""
        for bad in (None, "", "  ", 7, "__noseat0"):
            lg = Ledger().declare().open_round()
            lg.verdict("c1", "s0", "CONFIRM", rev=1)
            lg.verdict("c1", bad, "CONFIRM", rev=1)
            f = lg.fold()
            self.assertEqual(f.claims["c1"].state, "PENDING", bad)
            self.assertIn("seat_invalid", [a[1] for a in f.audit], bad)
            lg.verdict("c1", "s1", "CONFIRM", rev=1)                               # a second real seat decides it
            self.assertEqual(lg.fold().claims["c1"].state, "PASS", bad)


class TestDownstreamFieldConsumers(unittest.TestCase):
    """render_version 3: downstream rendering surfaces kind, supersedes reason, current/prior amendment reason,
    and amendment addresses; reviewer rendering keeps blind anti-anchoring fields untouched; render_version is 3."""

    def test_downstream_renders_kind_supersedes_reason_and_amendment_addresses_while_reviewer_stays_blind(self):
        self.assertEqual(S.schema()["versions"]["render_version"], 3)
        lg = passed()
        lg.add("declared", "c2", text="successor v1", supersedes="c1", reason="prior pass missed edge case",
               claim_kind="design_premise", evidence=["ev-s1"])
        lg.open_round("c2").verdict("c2", "s0", "REFUTE", rev=1, finding=FIND)
        lg.add("amended", "c2", text="successor v2", reason="tightened invariant",
               addresses=["f1.1.1"], evidence=["ev-s2"])
        d = lg.fold().dossier("c2")

        ds = R.render(d, "downstream")
        self.assertIn("kind: design_premise;", ds)
        self.assertIn("supersedes reason: prior pass missed edge case", ds)
        self.assertIn("amendment reason: tightened invariant", ds)
        self.assertIn("amendment addresses: f1.1.1", ds)

        rv = R.render(d, "reviewer")
        blk = R.reviewer_block(d)
        for blind_text in (rv, blk):
            self.assertNotIn("kind:", blind_text)
            self.assertNotIn("design_premise", blind_text)
            self.assertNotIn("supersedes reason:", blind_text)
            self.assertNotIn("amendment addresses:", blind_text)
            self.assertNotIn("critical:", blind_text)
            self.assertNotIn("verdicts:", blind_text)
        self.assertIn("amendment reason: prior pass missed edge case", rv)


if __name__ == "__main__":
    unittest.main()
