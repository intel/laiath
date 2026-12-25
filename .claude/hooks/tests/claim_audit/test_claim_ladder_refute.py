#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Main-thread ladder `refute` decision, executable options, I6 at cap, and funnel amend text.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_ladder_refute.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_ladder_refute.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ladder as LD  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402

SCRIPTS_DIR = os.path.join(REPO_ROOT, ".laiath", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import claim_funnel as CF  # noqa: E402

SESSION = "s1"
MAIN = "s1:main"
AUTHOR = "s1:a1"
T0 = 10_000.0
FINDING = {
    1: {"scope": "wording", "impact": "none", "cost": "S", "detail": "minor wording"},
    2: {"scope": "core", "impact": "part", "cost": "S", "detail": "partial flaw"},
    3: {"scope": "core", "impact": "irreversible", "cost": "M", "detail": "critical flaw"},
}
VIEW = {
    "state": "FAIL",
    "decided": False,
    "blocking": False,
    "downstream": None,
    "irrev": False,
    "rev_exhausted": False,
    "blocks_target": False,
    "judged_current": True,
    "lineage_room": True,
}


class Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid=None, at=T0, owner=MAIN, **data):
        self.rows.append({
            "seq": len(self.rows) + 1,
            "at": at,
            "kind": kind,
            "claim_id": cid,
            "owner": owner,
            "data": data,
        })
        return self

    def declared(self, cid, at=T0, owner=MAIN, task="t1", **kw):
        data = {
            "claim_kind": "other",
            "label": f"lbl-{cid}",
            "text": f"text of {cid}",
            "evidence": ["cmd:true"],
            "task": task,
        }
        data.update(kw)
        return self.add("declared", cid, at, owner, **data)

    def pending(self, cid, at=T0, owner=MAIN, **kw):
        self.declared(cid, at, owner, **kw)
        self.add("dispatched", cid, at + 1, owner, round=1)
        return self.add("reviewer_launched", cid, at + 1, owner, round=1, revision=1,
                        launcher="claim-audit-dispatcher", vote=True)

    def verdicts(self, cid, at, vs, sev=2, owner=MAIN, rnd=1, rev=1):
        for i, v in enumerate(vs):
            d = {"round": rnd, "revision": rev, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = FINDING[sev]
                d["reason"] = "checked"
            else:
                d["reason"] = "confirmed"
            self.add("verdict", cid, at + i, owner, **d)
        return self

    def fail(self, cid, sev=2, at=T0, owner=MAIN, **kw):
        self.pending(cid, at, owner, **kw)
        return self.verdicts(cid, at + 2, ["REFUTE", "REFUTE"], sev, owner)


def opt(name="fix-full", risk="LOW", income="FULL", cost="S", reversible=True, **extra):
    d = {"option": name, "risk": risk, "income": income, "cost": cost, "reversible": reversible}
    d.update(extra)
    return d


def rec(cid="c1", chosen="fix-full", options=None, **kw):
    opts = options if options is not None else [opt(chosen)]
    return {"claim_id": cid, "options": opts, "chosen": chosen, **kw}


def rec_refute(cid="c1", reason="claim is false", options=None, **kw):
    if options is None:
        ropt = opt("refute")
        if reason is not None:
            ropt["reason"] = reason
        options = [ropt]
    return rec(cid, "refute", options=options, **kw)


def carrier(*records):
    return "done\n```claim-decisions\n" + json.dumps({"claim_followups": list(records)}) + "\n```\n"


def stop(led, text="no block here", now=T0 + 600):
    fold = F.fold(led.rows, now)
    payload = {"session_id": SESSION, "last_assistant_message": text}
    return ST.stop_decision(payload, led.rows, fold, now, ks=(False, "", []), env={},
                            carrier=ST.UNSET, root="/nonexistent")


def run(led, text="no block here", now=T0 + 600):
    res, specs = stop(led, text, now)
    led.rows = L.pseudo_rows(led.rows, specs, now)
    return res, specs, F.fold(led.rows, now)


def _claim_line(reason, cid="c1"):
    return next(ln for ln in reason.splitlines() if f"- claim {cid} " in ln)


class TestClaimLadderRefute(unittest.TestCase):
    def test_decidable_imported_from_fold(self):
        self.assertIs(LD.DECIDABLE, F.DECIDABLE)

    def test_refute_ref_is_ledger_row_only(self):
        # 1. Decision row with non-blank refute-option reason is accepted (reason read from raw options)
        ok_rec = rec_refute(reason="evidence disproves claim")
        v_ok = LD.validate_record(ok_rec, VIEW)
        self.assertIsNone(v_ok["why"])
        self.assertEqual(v_ok["chosen"], "refute")
        self.assertEqual(v_ok["options"], [opt("refute")])  # OPTION_KEYS projection unchanged

        # 2. Blank / whitespace / missing refute-option reason -> record_shape (round 7 B7-5)
        for bad_reason in ("", "   ", None):
            with self.subTest(bad_reason=bad_reason):
                v = LD.validate_record(rec_refute(reason=bad_reason), VIEW)
                self.assertEqual(v["why"], "record_shape")

        # 3. `ref` key (including <repo path>:<line>) -> record_shape
        for bad_ref in ("ledger:1", "src/mod.py:42", ""):
            with self.subTest(bad_ref=bad_ref):
                v = LD.validate_record(rec_refute(ref=bad_ref), VIEW)
                self.assertEqual(v["why"], "record_shape")

        # 4. `refute` not refutable -> not selected in select, refused in validate_record
        self.assertEqual(
            LD.select([opt("refute")], False, False, has_downstream=False, refutable=False),
            ("malformed", "no_eligible"),
        )
        self.assertEqual(
            LD.select([opt("refute"), opt("fix-full", income="PARTIAL")], False, False,
                      has_downstream=False, refutable=False),
            ("winner", "fix-full"),
        )
        self.assertEqual(
            LD.validate_record(rec_refute(), {**VIEW, "judged_current": False})["why"],
            "no_eligible",
        )
        self.assertEqual(
            LD.validate_record(
                rec_refute(options=[opt("refute", reason="bad"), opt("fix-full", income="PARTIAL")]),
                {**VIEW, "judged_current": False},
            )["why"],
            "winner_mismatch",
        )

        # 5. `fix-full` with lineage_room=False -> not selected and winner_mismatch/no_eligible (round 7 B7-6)
        self.assertEqual(
            LD.select([opt("fix-full")], False, False, has_downstream=False, lineage_room=False),
            ("malformed", "no_eligible"),
        )
        self.assertEqual(
            LD.select([opt("fix-full"), opt("contain", income="PARTIAL")], False, False,
                      has_downstream=False, lineage_room=False),
            ("winner", "contain"),
        )
        self.assertEqual(
            LD.validate_record(rec("c1", "fix-full"), {**VIEW, "lineage_room": False})["why"],
            "no_eligible",
        )
        v_cap_down = LD.validate_record(
            rec("c1", "fix-full"), {**VIEW, "downstream": "implement", "lineage_room": False}
        )
        self.assertEqual((v_cap_down["why"], v_cap_down["winner"]), ("winner_mismatch", "hold-step"))
        v_cap_alt = LD.validate_record(
            rec("c1", "fix-full", options=[opt("fix-full"), opt("refute", reason="false")]),
            {**VIEW, "lineage_room": False},
        )
        self.assertEqual((v_cap_alt["why"], v_cap_alt["winner"]), ("winner_mismatch", "refute"))

        # 6. `successor` id on refute -> successor_invalid (direct validate_record and via stop_decision)
        self.assertEqual(LD.validate_record(rec_refute(successor="c2"), VIEW)["why"], "successor_invalid")
        led_succ = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        led_succ.pending("c2", at=T0 + 10, owner=MAIN)
        led_succ.verdicts("c2", T0 + 12, ["CONFIRM", "CONFIRM"], owner=MAIN)
        run(led_succ, now=T0 + 20)
        _res_s, sp_s, f_s = run(led_succ, carrier(rec_refute("c1", successor="c2")), now=T0 + 21)
        self.assertTrue(any(s[0] == "ladder_rejected" and s[3]["why"] == "successor_invalid" for s in sp_s), sp_s)
        self.assertEqual(f_s.claims["c1"].state, "AWAITING_MAIN")

        # 7. Round 5 rows (B5-3): blocking=True with blocks_target=False needs containment + revisit
        blk_view = {**VIEW, "blocking": True, "blocks_target": False}
        for extra in ({}, {"containment": "c"}, {"revisit": "r"}, {"containment": " ", "revisit": "r"}):
            with self.subTest(blocking_missing=extra):
                v = LD.validate_record(rec_refute(**extra), blk_view)
                self.assertEqual(v["why"], "containment_required")
        v_blk_ok = LD.validate_record(rec_refute(containment="held manually", revisit="recheck"), blk_view)
        self.assertIsNone(v_blk_ok["why"])
        self.assertEqual((v_blk_ok["containment"], v_blk_ok["revisit"]), ("held manually", "recheck"))

        # 8. Round 5 row (B5-2): judged_current=False -> refused
        self.assertEqual(LD.validate_record(rec_refute(), {**VIEW, "judged_current": False})["why"], "no_eligible")

    def test_funnel_amend_text_matches_canon(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            cid = L.append(root, "s1", "declared", owner="s1:a",
                           data={"claim_kind": "other", "text": "open claim", "evidence": ["cmd:true"]},
                           at=1)["claim_id"]
            L.append(root, "s1", "dispatched", cid, "s1:a", {"round": 1}, at=2)
            lines = CF.status(root, cid, "s1", now=10)
            amend_lines = [ln for ln in lines if ln.startswith("amend:")]
            self.assertEqual(len(amend_lines), 1, lines)
            self.assertIn("amend_pending", amend_lines[0])
            self.assertIn("amend a REGISTERED or decided claim only", amend_lines[0])
            self.assertNotIn("voids open round", amend_lines[0])

        with open(os.path.join(HOOKS_DIR, "_claim_gate.py"), encoding="utf-8") as fh:
            gate_src = fh.read()
        self.assertIn("amend_pending", gate_src)

        canon_path = os.path.join(REPO_ROOT, "docs", "harness", "claim-authoring-unified.md")
        with open(canon_path, encoding="utf-8") as fh:
            canon_src = fh.read()
        self.assertIn("amend_pending", canon_src)

    def test_refute_row_names_claim_id(self):
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        run(led, now=T0 + 20)
        res, specs, fold = run(led, carrier(rec_refute("c1", reason="claim refuted by test")), now=T0 + 21)
        self.assertEqual(res["decision"], "allow")
        dec_rows = [s for s in specs if s[0] == "decision"]
        self.assertEqual(len(dec_rows), 1)
        self.assertEqual(dec_rows[0][1], "c1")
        self.assertEqual(dec_rows[0][3]["chosen"], "refute")
        self.assertEqual(dec_rows[0][3]["options"][0]["reason"], "claim refuted by test")
        self.assertEqual(fold.claims["c1"].state, "REFUTED")
        ref_row = next(r for r in led.rows if r["seq"] == fold.claims["c1"].refute_ref)
        self.assertEqual((ref_row["kind"], ref_row["claim_id"]), ("decision", "c1"))

    def test_refute_unaudited_refused(self):
        # 1. Never-dispatched ORPHANED claim
        led1 = Led().declared("c1", at=T0, owner=AUTHOR)
        led1.add("handed_to_main", None, T0 + 5, AUTHOR, cause="ceiling", claims=["c1"])
        f1 = F.fold(led1.rows, T0 + 10)
        self.assertEqual(f1.claims["c1"].state, "ORPHANED")
        self.assertNotIn("refute", f1.decision_options(f1.claims["c1"]))

        # 2. All-NOSEAT UNRESOLVED / AWAITING_MAIN claim (never judged despite reaching round 2 end)
        led2 = Led().pending("c1", at=T0, owner=MAIN)
        t_noseat = T0 + 1 + 2 * S.const("T2_round_s") + 5
        f2 = F.fold(led2.rows, t_noseat)
        self.assertEqual(f2.claims["c1"].state, "UNRESOLVED")
        self.assertTrue(all(v == "NOSEAT" for v in f2.claims["c1"].seats.values()))
        self.assertNotIn("refute", f2.decision_options(f2.claims["c1"]))
        _res, specs, f2_after = run(led2, carrier(rec_refute("c1")), now=t_noseat + 1)
        self.assertEqual(f2_after.claims["c1"].state, "AWAITING_MAIN")
        rejs = [s for s in specs if s[0] == "ladder_rejected"]
        self.assertEqual(len(rejs), 1)
        self.assertEqual(rejs[0][3]["why"], "no_eligible")
        self.assertNotEqual(f2_after.claims["c1"].state, "REFUTED")

    def test_refute_with_contain_refused(self):
        self.assertEqual(LD.validate_record(rec_refute(contain="defer check"), VIEW)["why"], "record_shape")
        blk_view = {**VIEW, "blocking": True, "blocks_target": False}
        self.assertEqual(
            LD.validate_record(rec_refute(contain="defer check", containment="c", revisit="r"), blk_view)["why"],
            "record_shape",
        )
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        run(led, now=T0 + 20)
        _res, specs, fold = run(led, carrier(rec_refute("c1", contain="hold")), now=T0 + 21)
        self.assertTrue(any(s[0] == "ladder_rejected" and s[3]["why"] == "record_shape" for s in specs), specs)
        self.assertEqual(fold.claims["c1"].state, "AWAITING_MAIN")

    def test_refute_offered_after_handed_to_main(self):
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        res, specs, fold = run(led, now=T0 + 20)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "notice"))
        self.assertEqual(fold.claims["c1"].state, "AWAITING_MAIN")
        self.assertTrue(any(s[0] == "handed_to_main" and s[1] == "c1" for s in specs), specs)
        self.assertIn("refute", fold.decision_options(fold.claims["c1"]))
        self.assertIn("refute", _claim_line(res["reason"]))

        res2, _sp2, fold2 = run(led, carrier(rec_refute("c1", reason="disproved")), now=T0 + 21)
        self.assertEqual(res2["decision"], "allow")
        self.assertEqual(fold2.claims["c1"].state, "REFUTED")

    def test_refute_refused_on_unreviewed_revision(self):
        # Row 1: amended revision handed to AWAITING_MAIN before re-audit -> not offered, refused
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        led.add("amended", "c1", T0 + 10, MAIN, text="amended claim text", reason="reworded")
        led.add("rev_exhausted", "c1", T0 + 12, MAIN, revision=2)
        res1, _sp1, f1 = run(led, now=T0 + 20)
        self.assertEqual(f1.claims["c1"].state, "AWAITING_MAIN")
        self.assertNotIn("refute", f1.decision_options(f1.claims["c1"]))
        self.assertNotIn("refute", _claim_line(res1["reason"]))
        _res_bad, sp_bad, f_bad = run(led, carrier(rec_refute("c1")), now=T0 + 21)
        self.assertTrue(any(s[0] == "ladder_rejected" and s[3]["why"] == "no_eligible" for s in sp_bad), sp_bad)
        self.assertEqual(f_bad.claims["c1"].state, "AWAITING_MAIN")

        # Row 2: same claim after a re-audit FAIL on the new revision -> offered and accepted
        led2 = Led().fail("c1", sev=2, at=T0, owner=MAIN)
        led2.add("amended", "c1", T0 + 10, MAIN, text="amended claim text", reason="reworded")
        led2.add("dispatched", "c1", T0 + 12, MAIN, round=1)
        led2.add("reviewer_launched", "c1", T0 + 12, MAIN, round=1, revision=2,
                 launcher="claim-audit-dispatcher", vote=True)
        led2.verdicts("c1", T0 + 14, ["REFUTE", "REFUTE"], sev=2, owner=MAIN, rnd=1, rev=2)
        res2, _sp2, f2 = run(led2, now=T0 + 20)
        self.assertIn("refute", f2.decision_options(f2.claims["c1"]))
        self.assertIn("refute", _claim_line(res2["reason"]))
        res_ok, _sp_ok, f_ok = run(led2, carrier(rec_refute("c1", reason="still false after re-audit")), now=T0 + 21)
        self.assertEqual(res_ok["decision"], "allow")
        self.assertEqual(f_ok.claims["c1"].state, "REFUTED")

    def test_refute_refused_while_blocks_target(self):
        # Blocking claim with active step hold -> blocks_target True -> refute not listed & refused
        led = Led().fail("c1", sev=2, at=T0, owner=MAIN, critical=True, irrev=False, downstream="implement")
        led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        f_live = F.fold(led.rows, T0 + 10)
        self.assertTrue(f_live.blocks_target(f_live.claims["c1"]))
        self.assertNotIn("refute", f_live.decision_options(f_live.claims["c1"]))
        v_live = {**VIEW, "blocking": True, "downstream": "implement", "blocks_target": True}
        self.assertEqual(LD.validate_record(rec_refute("c1"), v_live)["why"], "winner_mismatch")

        _res_r, sp_r, f_r = run(led, carrier(rec_refute("c1", containment="c", revisit="r")), now=T0 + 11)
        self.assertTrue(any(s[0] == "ladder_rejected" and s[3]["why"] == "winner_mismatch" for s in sp_r), sp_r)
        self.assertNotEqual(f_r.claims["c1"].state, "REFUTED")

        # After step hold is released -> blocks_target False -> refute listed & accepted with containment/revisit
        for n in range(1, S.const("C3_main_blocks") + 1):
            led.add("main_block", "c1", T0 + 15 + n, MAIN, target="implement", n=n, cause="step_hold", headless=False)
        led.add("hold_expired", "c1", T0 + 20, MAIN, type="implement", cause="c3")
        res_open, _sp_open, f_open = run(led, now=T0 + 25)
        self.assertFalse(f_open.blocks_target(f_open.claims["c1"]))
        self.assertIn("refute", f_open.decision_options(f_open.claims["c1"]))
        self.assertIn("refute", _claim_line(res_open["reason"]))

        res_ok, _sp_ok, f_ok = run(
            led, carrier(rec_refute("c1", reason="disproved", containment="manual guard", revisit="next release")),
            now=T0 + 26,
        )
        self.assertEqual(res_ok["decision"], "allow")
        self.assertEqual(f_ok.claims["c1"].state, "REFUTED")

    def test_options_executable_after_handoff(self):
        # 1. blocks_target False on a blocking claim whose hold was released -> contain/defer listed & accepted
        led = Led().fail("c1", sev=2, at=T0, owner=AUTHOR, critical=True, irrev=False, downstream="implement")
        led.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        for n in range(1, S.const("C3_main_blocks") + 1):
            led.add("main_block", "c1", T0 + 5 + n, MAIN, target="implement", n=n, cause="step_hold", headless=False)
        led.add("hold_expired", "c1", T0 + 10, MAIN, type="implement", cause="c3")
        led.add("handed_to_main", None, T0 + 12, AUTHOR, cause="ceiling", claims=["c1"])
        f_rel = F.fold(led.rows, T0 + 15)
        opts_rel = f_rel.decision_options(f_rel.claims["c1"])
        for o in ("contain", "defer"):
            self.assertIn(o, opts_rel)
            v_ok = LD.validate_record(
                rec("c1", o, containment="containment note", revisit="revisit note"),
                {**VIEW, "blocking": True, "downstream": "implement", "blocks_target": False},
            )
            self.assertIsNone(v_ok["why"], o)

        # 2. blocks_target True -> contain/defer not listed & refused
        led_blk = Led().fail("c1", sev=2, at=T0, owner=AUTHOR, critical=True, irrev=False, downstream="implement")
        led_blk.add("hold_opened_step", "c1", T0 + 5, MAIN, type="implement", source="deny")
        led_blk.add("handed_to_main", None, T0 + 10, AUTHOR, cause="ceiling", claims=["c1"])
        f_blk = F.fold(led_blk.rows, T0 + 15)
        opts_blk = f_blk.decision_options(f_blk.claims["c1"])
        for o in ("contain", "defer"):
            self.assertNotIn(o, opts_blk)
            v_bad = LD.validate_record(
                rec("c1", o, containment="c", revisit="r"),
                {**VIEW, "blocking": True, "downstream": "implement", "blocks_target": True},
            )
            self.assertEqual(v_bad["why"], "winner_mismatch", o)

        # 3. fix-full listed at C4 cap and accepted
        c4 = S.const("C4_rounds_per_owner")
        led_c4 = Led()
        for i in range(1, c4 + 1):
            led_c4.fail(f"c{i}", sev=2, at=T0 + 10 * i, owner=MAIN)
        f_c4 = F.fold(led_c4.rows, T0 + 500)
        self.assertEqual(f_c4.debt.get((MAIN, "t1")), c4)
        self.assertIn("fix-full", f_c4.decision_options(f_c4.claims["c1"]))
        self.assertIsNone(LD.validate_record(rec("c1", "fix-full"), VIEW)["why"])

    def test_ladder_select_i6_at_cap(self):
        # At C4 cap, select/validate_record offer & accept debt-lowering/transferring options
        c4 = S.const("C4_rounds_per_owner")
        led = Led()
        for i in range(1, c4 + 1):
            led.fail(f"c{i}", sev=2, at=T0 + 10 * i, owner=MAIN)
        f = F.fold(led.rows, T0 + 500)
        self.assertTrue(f.at_cap(f.claims["c1"]))

        for debt_opt in ("refute", "contain", "defer", "fix-full", "fix-staged"):
            with self.subTest(option=debt_opt):
                self.assertIn(debt_opt, f.decision_options(f.claims["c1"]))
                self.assertEqual(
                    LD.select([opt("hold-step", income="NONE"), opt(debt_opt)], False, False, has_downstream=True),
                    ("winner", debt_opt),
                )
                r = rec_refute("c1") if debt_opt == "refute" else rec("c1", debt_opt)
                self.assertIsNone(LD.validate_record(r, VIEW)["why"])

        # At C5 cap (lineage_room=False), fix-* is ineligible while debt-lowering refute/contain/defer remain selectable
        self.assertEqual(
            LD.select([opt("fix-full"), opt("refute", income="PARTIAL")], False, False,
                      has_downstream=False, refutable=True, lineage_room=False),
            ("winner", "refute"),
        )
        v_c5 = LD.validate_record(
            rec_refute("c1", options=[opt("fix-full"), opt("refute", income="PARTIAL", reason="false")]),
            {**VIEW, "lineage_room": False},
        )
        self.assertIsNone(v_c5["why"])

    def test_record_on_refuted_already_decided(self):
        cases = [
            ("REFUTED", False, "already_decided"),
            ("DEFERRED", False, "already_decided"),
            ("CORRECTED", False, "already_decided"),
            ("REFUTED", True, "not_decidable"),  # ignore_decided=True bypasses :202, hits :204 not_decidable
            ("PASS", False, "not_decidable"),
        ]
        for state, ignore_decided, want_why in cases:
            with self.subTest(state=state, ignore_decided=ignore_decided):
                v = LD.validate_record(
                    rec("c1", "fix-full"),
                    {**VIEW, "state": state, "ignore_decided": ignore_decided},
                )
                self.assertEqual(v["why"], want_why)


if __name__ == "__main__":
    unittest.main(verbosity=2)
