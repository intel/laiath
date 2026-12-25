#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lifecycle parity rows between the production fold/gate/ladder and `claim_reference_model`:
P-C9 (hand-off keeps lifetime on author), P-REF (refute row, no path:line ref, blocks_target,
never_judged(current=True), blocking containment/revisit, UNRESOLVED INSUFFICIENT vs NOSEAT),
P-WD (PENDING withdraw), P-LATE (late vote on withdrawn ignored), P-MAT (one is_material home and
gate/model parity), P-XFER-KEY (main audit_owner inheritance, agent debt unchanged, carried once),
and P-LIN (C5 succeeds registration/decision lineage, never-judged skip, cap refusal).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_fold_lifecycle_parity.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fold_lifecycle_parity.py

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
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ladder as LD  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402

SESSION = "s1"
AGENT = f"{SESSION}:a"
AGENT_B = f"{SESSION}:b"
MAIN = f"{SESSION}:main"
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}


def _opt(name="fix-full", risk="LOW", income="FULL", cost="S", reversible=True, **extra):
    d = {"option": name, "risk": risk, "income": income, "cost": cost, "reversible": reversible}
    d.update(extra)
    return d


def _refute_rec(cid, reason="disproved by check", options=None, **kw):
    if options is None:
        ropt = _opt("refute")
        if reason is not None:
            ropt["reason"] = reason
        options = [ropt]
    return {"claim_id": cid, "options": options, "chosen": "refute", **kw}


def _gate_yaml_payload(rel_path, owner=AGENT, caller_type="plan", agent_id="a", tool_use_id="tu-1"):
    payload = {
        "session_id": SESSION,
        "tool_use_id": tool_use_id,
        "tool_name": "Agent",
        "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_path}"},
    }
    if not F._is_main_owner(owner):
        payload["agent_id"] = agent_id
        payload["agent_type"] = caller_type
    return payload


def _gate_id_payload(fold, cids, owner=AGENT, caller_type="plan", agent_id="a", tool_use_id="tu-id"):
    payload = {
        "session_id": SESSION,
        "tool_use_id": tool_use_id,
        "tool_name": "Agent",
        "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": G.dispatch_prompt(fold, cids)},
    }
    if not F._is_main_owner(owner):
        payload["agent_id"] = agent_id
        payload["agent_type"] = caller_type
    return payload


def _write_claims_yaml(root, rel_path, entries):
    lines = ["claims:"]
    for e in entries:
        if "claim" in e:
            lines.append(f"  - claim: {json.dumps(e['claim'])}")
        else:
            lines.append(f"  - claim_id: {e['claim_id']}")
        for key in ("claim_id", "label"):
            if key in e and not (key == "claim_id" and "claim" not in e):
                lines.append(f"    {key}: {e[key]}")
        if "withdraw" in e:
            lines.append("    withdraw:")
            lines.append(f"      reason: {json.dumps(e['withdraw']['reason'])}")
            continue
        lines.append(f"    claim_kind: {e.get('claim_kind', 'other')}")
        lines.append(f"    criticality: {e.get('criticality', 'routine')}")
        lines.append(f"    irreversible_downstream: {'true' if e.get('irreversible_downstream') else 'false'}")
        lines.append(f"    downstream_agent: {json.dumps(e.get('downstream_agent', 'none'))}")
        if e.get("supersedes"):
            lines.append(f"    supersedes: {e['supersedes']}")
            lines.append(f"    reason_pass_wrong: {json.dumps(e.get('reason_pass_wrong', 'pass was wrong'))}")
        lines.append("    evidence:")
        for ev in e.get("evidence", []):
            lines.append(f"      - {json.dumps(ev)}")
        if "amendment" in e:
            lines.append("    amendment:")
            lines.append(f"      reason: {json.dumps(e['amendment']['reason'])}")
    full = os.path.join(root, rel_path)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _stop_view(fold, rows, cid, now):
    st = ST._Stop(SESSION, now, fold, rows, [], False)
    return st.view(fold.claims[cid])


class _ParityDriver(D.Driver):
    """Extends `test_claim_fold_differential.Driver` with helpers to test refused decisions and step holds."""

    def step_deny(self, ts, cid, typ):
        self.m.expire(ts)
        c = self.m.claims[cid]
        if typ not in c.step:
            c.step[typ] = {"opened": ts, "blocks": 0, "state": "open"}
        self._row(ts, "hold_opened_step", f"c{cid}", MAIN, {"type": typ, "source": "deny"})

    def step_expire_c3(self, ts, cid, typ):
        self.m.expire(ts)
        c = self.m.claims[cid]
        for n in range(1, M.HOLD_BLOCKS + 1):
            c.step[typ]["blocks"] = n
            self._row(ts + n, "main_block", f"c{cid}", MAIN,
                      {"target": typ, "n": n, "cause": "step_hold", "headless": False})
        t_exp = ts + M.HOLD_BLOCKS + 1
        self.m.expire(t_exp)
        self.m._step_expire(c, typ)
        self._row(t_exp, "hold_expired", f"c{cid}", MAIN, {"type": typ, "cause": "c3"})
        return t_exp

    def assert_refuse_decision_both(self, ts, cid, option, containment=None, revisit=None,
                                    successor=None, reason="attempted", record=None):
        """Assert both Model.decision and Fold._decision (plus Ladder if `record` given) refuse alike."""
        self.m.expire(ts)
        f_before = F.fold(self.rows, ts)
        m_out = self.m.decision(ts, cid, option, containment=containment, revisit=revisit,
                                successor=successor, reason=reason)
        assert m_out == "refused", f"expected Model.decision refused, got {m_out}"
        data = {"chosen": option}
        if option == "refute":
            data["options"] = [{"option": "refute", "reason": reason}]
        if containment is not None:
            data["containment"] = containment
        if revisit is not None:
            data["revisit"] = revisit
        if successor is not None:
            data["successor"] = f"c{successor}"
        trial = self.rows + [{"seq": len(self.rows) + 1, "at": ts, "kind": "decision",
                              "claim_id": f"c{cid}", "owner": MAIN, "data": data}]
        f_after = F.fold(trial, ts)
        fc_before = f_before.claims[f"c{cid}"]
        fc_after = f_after.claims[f"c{cid}"]
        assert (fc_after.state, fc_after.cause, fc_after.decided, fc_after.refute_ref, fc_after.successor) == (
            fc_before.state, fc_before.cause, fc_before.decided, fc_before.refute_ref, fc_before.successor
        )
        assert len(f_after.audit) == len(f_before.audit) + 1
        if record is not None:
            view = _stop_view(f_before, self.rows, cid if isinstance(cid, str) else f"c{cid}", ts)
            v_res = LD.validate_record(record, view)
            assert v_res["why"] is not None, f"expected Ladder reject, got {v_res}"
            m_rec_out = self.m.record_outcome(ts, cid, dict(record))
            assert m_rec_out[0] == "reject", f"expected Model.record_outcome reject, got {m_rec_out}"
            # Keep model rec_seen clean so subsequent tests can still submit records on this claim.
            self.m.claims[cid].rec_seen.clear()
            return v_res["why"], m_rec_out[1]
        return None


class TestModelRev36Pin(unittest.TestCase):
    def test_model_rev_is_36_and_header_matches(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29: claim_reference_model.py MODEL_REV 37 to 38 (the `decided_seq` mirror);
        # failure was "37 != 38" (the rev pin); verdict: TEST-WRONG; evidence: .claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py:129;
        # action: test edited (the pin follows the bumped rev, nothing loosened).
        self.assertEqual(M.MODEL_REV, 38)
        self.assertIn("MODEL REV 38.", M.__doc__)


class TestParityV23(unittest.TestCase):
    """Parity rows P-C9, P-REF, P-WD, P-LATE, P-MAT, P-XFER-KEY, P-LIN."""

    def test_p_c9_handoff_keeps_lifetime_on_author(self):
        d = _ParityDriver()
        # Author charges 23 rounds, leaving 1 below C9_LIFETIME, and closes them PASS so C4 debt stays 0.
        for i in range(M.C9_LIFETIME - 1):
            t = i * 10
            c = d.declare(t, AGENT, False, False, 1, None, None, AGENT, f"c9-pass-{i}", "", task="tk", evidence=(f"e{i}",))
            self.assertEqual(d.dispatch(t + 1, c.cid, AGENT), "ok")
            d.verdict(t + 2, c.cid, 1, 0, "CONFIRM", True, 1)
            d.verdict(t + 3, c.cid, 1, 1, "CONFIRM", True, 1)
        D.compare_now(d, 300, "P-C9 before 24th")
        self.assertEqual(d.m.lifetime[(AGENT, "tk")], M.C9_LIFETIME - 1)

        # 24th claim: dispatched by author (reaches C9_LIFETIME = 24), fails, and is handed to main.
        c24 = d.declare(310, AGENT, False, False, 2, "implement", None, AGENT, "c9-24th", "", task="tk", evidence=("e24",))
        self.assertEqual(d.dispatch(311, c24.cid, AGENT), "ok")
        d.verdict(312, c24.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(313, c24.cid, 1, 1, "REFUTE", True, 1)
        d.release_owner_hold(314, AGENT, "ceiling")
        D.compare_now(d, 314, "P-C9 after handoff")
        self.assertEqual(c24.audit_owner, MAIN)
        self.assertEqual(d.m.debt.get((AGENT, "tk"), 0), 0)
        self.assertEqual(d.m.debt.get((MAIN, "tk"), 0), 1)
        # Hand-off moved debt to main, never lifetime.
        self.assertEqual(d.m.lifetime.get((AGENT, "tk"), 0), M.C9_LIFETIME)
        self.assertEqual(d.m.lifetime.get((MAIN, "tk"), 0), 0)

        # Agent declares a fresh claim (audit_owner=AGENT) while lifetime[(AGENT, tk)] == 24 -> lifetime_cap in both gate and model.
        c_agent = d.declare(320, AGENT, False, False, 1, "implement", None, AGENT, "c9-over", "", task="tk", evidence=("e25",))
        f_cap = F.fold(d.rows, 321)
        g_res, _ = G.gate_decision(_gate_id_payload(f_cap, [f"c{c_agent.cid}"], owner=AGENT), d.rows, f_cap, 321, {}, root=None, env=PROVE)
        self.assertEqual((g_res["decision"], g_res["kind"]), ("deny", "lifetime_cap"))
        self.assertEqual(d.dispatch(321, c_agent.cid, AGENT), "lifetime_cap")
        D.compare_now(d, 321, "P-C9 agent lifetime_cap")

        # Inherited main audit_owner (fix successor of handed c24) is exempt from lifetime_cap even when authored by AGENT,
        # and dispatching it still charges lifetime to the authoring owner (AGENT, tk) -> 25!
        d.main_decision(322, c24.cid, "fix-full")
        c_succ = d.declare(323, AGENT, False, False, 1, "implement", None, AGENT, "c9-succ-fix", "",
                           task="tk", evidence=("e24",), succeeds=c24.cid)
        self.assertEqual(c_succ.audit_owner, MAIN)
        f_succ = F.fold(d.rows, 324)
        g_succ, _ = G.gate_decision(_gate_id_payload(f_succ, [f"c{c_succ.cid}"], owner=AGENT), d.rows, f_succ, 324, {}, root=None, env=PROVE)
        self.assertEqual(g_succ["decision"], "allow")
        self.assertEqual(d.dispatch(324, c_succ.cid, AGENT), "ok")
        D.compare_now(d, 324, "P-C9 main audit_owner successor exempt")
        self.assertEqual(d.m.lifetime[(AGENT, "tk")], M.C9_LIFETIME + 1)

        # Main-owned claim is exempt at >= C9_LIFETIME.
        for i in range(M.C9_LIFETIME):
            t = 400 + i * 10
            cm = d.declare(t, MAIN, False, False, 1, None, None, MAIN, f"main-c9-{i}", "", task="tk2", evidence=(f"em{i}",))
            self.assertEqual(d.dispatch(t + 1, cm.cid, MAIN), "ok")
            d.verdict(t + 2, cm.cid, 1, 0, "CONFIRM", True, 1)
            d.verdict(t + 3, cm.cid, 1, 1, "CONFIRM", True, 1)
        cm_extra = d.declare(700, MAIN, False, False, 1, None, None, MAIN, "main-c9-25", "", task="tk2", evidence=("em25",))
        f_main = F.fold(d.rows, 701)
        g_main, _ = G.gate_decision(_gate_id_payload(f_main, [f"c{cm_extra.cid}"], owner=MAIN), d.rows, f_main, 701, {}, root=None, env=PROVE)
        self.assertEqual(g_main["decision"], "allow")
        self.assertEqual(d.dispatch(701, cm_extra.cid, MAIN), "ok")
        D.compare_now(d, 701, "P-C9 main exempt")

        # Mixed dispatch_batch parity: [main-audit_owner claim, agent-audit_owner claim] of same (AGENT_B, tk3) at C9-1
        # refuses the whole batch in both _claim_gate._dispatch and Model.dispatch_batch.
        d2 = _ParityDriver()
        for i in range(M.C9_LIFETIME - 2):
            t = i * 10
            cb = d2.declare(t, AGENT_B, False, False, 1, None, None, AGENT_B, f"b-pass-{i}", "", task="tk3", evidence=(f"eb{i}",))
            d2.dispatch(t + 1, cb.cid, AGENT_B)
            d2.verdict(t + 2, cb.cid, 1, 0, "CONFIRM", True, 1)
            d2.verdict(t + 3, cb.cid, 1, 1, "CONFIRM", True, 1)
        # 23rd round on AGENT_B, handed off to MAIN -> c_pre.audit_owner = MAIN, lifetime = 23
        c_pre = d2.declare(300, AGENT_B, False, False, 2, "implement", None, AGENT_B, "b-23", "", task="tk3", evidence=("eb23",))
        d2.dispatch(301, c_pre.cid, AGENT_B)
        d2.verdict(302, c_pre.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(303, c_pre.cid, 1, 1, "REFUTE", True, 1)
        d2.release_owner_hold(304, AGENT_B, "ceiling")
        d2.main_decision(305, c_pre.cid, "fix-full")
        c_main_ao = d2.declare(306, AGENT_B, False, False, 1, "implement", None, AGENT_B, "b-fix", "",
                               task="tk3", evidence=("eb23",), succeeds=c_pre.cid)
        c_agent_ao = d2.declare(307, AGENT_B, False, False, 1, "implement", None, AGENT_B, "b-own", "",
                                task="tk3", evidence=("eb24",))
        f_mix = F.fold(d2.rows, 308)
        g_mix, _ = G.gate_decision(
            _gate_id_payload(f_mix, [f"c{c_main_ao.cid}", f"c{c_agent_ao.cid}"], owner=AGENT_B, agent_id="b"),
            d2.rows, f_mix, 308, {}, root=None, env=PROVE,
        )
        self.assertEqual((g_mix["decision"], g_mix["kind"]), ("deny", "lifetime_cap"))
        self.assertEqual(d2.m.dispatch_batch(308, [c_main_ao.cid, c_agent_ao.cid], caller=AGENT_B, proved=True),
                         "refused-lifetime-cap")
        D.compare_now(d2, 308, "P-C9 mixed batch")

    def test_p_ref_refute_row_blocks_target_current_rev_containment_and_unresolved(self):
        # 1. path:line ref and contain key refused in Ladder and Model; decision row closes REFUTED
        d = _ParityDriver()
        c1 = d.declare(0, MAIN, False, False, 2, None, None, MAIN, "refute non-blocking", "", task="t")
        d.dispatch(1, c1.cid, MAIN)
        d.verdict(2, c1.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(3, c1.cid, 1, 1, "REFUTE", True, 1)
        d.main_handoff(4, c1.cid)
        for bad_rec in (_refute_rec(f"c{c1.cid}", ref="src/mod.py:42"), _refute_rec(f"c{c1.cid}", contain="x")):
            f_cur = F.fold(d.rows, 5)
            v_res = LD.validate_record(bad_rec, _stop_view(f_cur, d.rows, f"c{c1.cid}", 5))
            m_res = d.m.record_outcome(5, c1.cid, dict(bad_rec))
            d.m.claims[c1.cid].rec_seen.clear()
            self.assertEqual((v_res["why"], m_res), ("record_shape", ("reject", "record_shape")))
        self.assertEqual(d.main_decision(6, c1.cid, "refute", reason="disproved by test"), "ok")
        f1 = F.fold(d.rows, 6)
        D.compare_now(d, 6, "P-REF decision row closes")
        self.assertEqual((f1.claims["c1"].state, f1.claims["c1"].cause), ("REFUTED", "refute"))
        self.assertEqual(f1.claims["c1"].refute_ref, len(d.rows))
        self.assertEqual(d.m.debt.get((MAIN, "t"), 0), 0)

        # 2. Author refuted disposition on non-blocking S1/S2 FAIL closes without reading a file; blocking refused
        da = _ParityDriver()
        ca = da.declare(0, AGENT, False, False, 2, None, None, AGENT, "author refute ok", "", task="t")
        da.dispatch(1, ca.cid, AGENT)
        da.verdict(2, ca.cid, 1, 0, "REFUTE", True, 1)
        da.verdict(3, ca.cid, 1, 1, "REFUTE", True, 1)
        self.assertEqual(da.author_refute(4, ca.cid), "closed")
        D.compare_now(da, 4, "P-REF author non-blocking refuted")
        fa = F.fold(da.rows, 4)
        self.assertEqual((fa.claims["c1"].state, fa.claims["c1"].cause, fa.claims["c1"].refute_ref),
                         ("REFUTED", "refuted", len(da.rows)))
        # Author hook _claim_author accepts refuted on non-blocking S2 with empty ref (no repo file check)
        # and refuses blocking S2 with author-ack-not-allowed.
        cb_blk = da.declare(10, AGENT, True, False, 2, "implement", None, AGENT, "author refute blocked", "", task="t")
        da.dispatch(11, cb_blk.cid, AGENT)
        da.verdict(12, cb_blk.cid, 1, 0, "REFUTE", True, 1)
        da.verdict(13, cb_blk.cid, 1, 1, "REFUTE", True, 1)
        self.assertEqual(da.author_refute(14, cb_blk.cid), "refused")
        fb = F.fold(da.rows, 14)
        self.assertEqual(A._disposition_defect(fb, AGENT, None,
                                               {"claim_id": f"c{cb_blk.cid}", "finding_id": fb.finding_ids(f"c{cb_blk.cid}")[1][0],
                                                "action": "refuted", "ref": ""}),
                         "author-ack-not-allowed")

        # 3. Blocking claim with live step hold (blocks_target=True) refuses refute; after hold ends (blocks_target=False),
        # refute without containment/revisit is refused (containment_required, B5-3), and with both is accepted.
        db = _ParityDriver()
        b = db.declare(0, MAIN, True, False, 3, "implement", None, MAIN, "blocking claim", "", task="t")
        db.dispatch(1, b.cid, MAIN)
        db.verdict(2, b.cid, 1, 0, "REFUTE", True, 1)
        db.verdict(3, b.cid, 1, 1, "REFUTE", True, 1)
        db.step_deny(4, b.cid, "implement")
        f_blk = F.fold(db.rows, 5)
        self.assertTrue(f_blk.blocks_target(f_blk.claims["c1"]))
        self.assertTrue(db.m.blocks_target(b))
        self.assertNotIn("refute", f_blk.decision_options(f_blk.claims["c1"]))
        self.assertNotIn("refute", db.m.decision_options(b))
        whys = db.assert_refuse_decision_both(
            5, b.cid, "refute", containment="c", revisit="r", reason="blocked",
            record=_refute_rec(f"c{b.cid}", reason="blocked", containment="c", revisit="r"),
        )
        self.assertEqual(whys, ("winner_mismatch", "winner_mismatch"))

        # End step hold via C3 -> blocks_target becomes False
        t_rel = db.step_expire_c3(6, b.cid, "implement")
        f_rel = F.fold(db.rows, t_rel)
        self.assertFalse(f_rel.blocks_target(f_rel.claims["c1"]))
        self.assertFalse(db.m.blocks_target(b))
        self.assertIn("refute", f_rel.decision_options(f_rel.claims["c1"]))
        self.assertIn("refute", db.m.decision_options(b))

        # Blocking refute without containment/revisit -> refused containment_required (B5-3, )
        whys_c = db.assert_refuse_decision_both(
            t_rel + 1, b.cid, "refute", reason="no containment",
            record=_refute_rec(f"c{b.cid}", reason="no containment"),
        )
        self.assertEqual(whys_c, ("containment_required", "containment_required"))
        whys_c2 = db.assert_refuse_decision_both(
            t_rel + 2, b.cid, "refute", containment="c only", reason="missing revisit",
            record=_refute_rec(f"c{b.cid}", reason="missing revisit", containment="c only"),
        )
        self.assertEqual(whys_c2, ("containment_required", "containment_required"))

        # With containment + revisit -> accepted, contain=True, step released
        self.assertEqual(db.main_decision(t_rel + 3, b.cid, "refute", containment="guard added",
                                          revisit="next task", reason="disproved"), "ok")
        D.compare_now(db, t_rel + 3, "P-REF blocking refute with containment+revisit")
        f_done = F.fold(db.rows, t_rel + 3)
        self.assertEqual((f_done.claims["c1"].state, f_done.claims["c1"].contain,
                          f_done.step_effective(f_done.claims["c1"], "implement")),
                         ("REFUTED", True, "released"))

        # 4. Amended revision with no re-audit (never_judged(current=True) == True) -> refused; after re-audit -> accepted.
        dr = _ParityDriver()
        cr = dr.declare(0, AGENT, False, False, 2, None, None, AGENT, "rev1 claim", "", task="t")
        dr.dispatch(1, cr.cid, AGENT)
        dr.verdict(2, cr.cid, 1, 0, "REFUTE", True, 1)
        dr.verdict(3, cr.cid, 1, 1, "REFUTE", True, 1)
        self.assertEqual(dr.amend(4, cr.cid, AGENT, "rev2 claim", "reworded", None, None, None), "ok")
        dr.release_owner_hold(5, AGENT, "ceiling")
        f_unrev = F.fold(dr.rows, 6)
        self.assertTrue(f_unrev.never_judged(f_unrev.claims["c1"], current=True))
        self.assertTrue(dr.m.never_judged(cr, current=True))
        self.assertNotIn("refute", f_unrev.decision_options(f_unrev.claims["c1"]))
        self.assertNotIn("refute", dr.m.decision_options(cr))
        whys_rev = dr.assert_refuse_decision_both(
            6, cr.cid, "refute", reason="stale rev",
            record=_refute_rec(f"c{cr.cid}", reason="stale rev"),
        )
        self.assertEqual(whys_rev, ("no_eligible", "no_eligible"))
        # Re-audit rev 2 -> REFUTE -> now refutable
        self.assertEqual(dr.main_decision(6, cr.cid, "re-audit"), "ok")
        self.assertEqual(dr.dispatch(7, cr.cid, MAIN), "ok")
        dr.verdict(8, cr.cid, 1, 0, "REFUTE", True, 2)
        dr.verdict(9, cr.cid, 1, 1, "REFUTE", True, 2)
        dr.main_handoff(10, cr.cid)
        self.assertEqual(dr.main_decision(11, cr.cid, "refute", reason="rev2 also false"), "ok")
        D.compare_now(dr, 11, "P-REF after rev2 re-audit")

        # 5. UNRESOLVED with INSUFFICIENT answers is refutable vs UNRESOLVED with NOSEAT-only is NOT refutable (B5-10).
        du = _ParityDriver()
        u_ins = du.declare(0, MAIN, False, False, 2, None, None, MAIN, "insuff claim", "", task="t")
        du.dispatch(1, u_ins.cid, MAIN)
        for s in range(3):
            du.verdict(2 + s, u_ins.cid, 1, s, "INSUFF", True, 1)
        for s in range(3):
            du.verdict(10 + s, u_ins.cid, 2, s, "INSUFF", True, 1)
        u_nos = du.declare(20, MAIN, False, False, 2, None, None, MAIN, "noseat claim", "", task="t")
        du.dispatch(21, u_nos.cid, MAIN)
        t_nos = 21 + 2 * M.T_ROUND + 1
        du.m.expire(t_nos)
        f_u = F.fold(du.rows, t_nos)
        self.assertEqual((f_u.claims[f"c{u_ins.cid}"].state, f_u.claims[f"c{u_nos.cid}"].state),
                         ("UNRESOLVED", "UNRESOLVED"))
        # u_nos has NOSEAT only -> never_judged(current=True) -> refute refused
        self.assertNotIn("refute", f_u.decision_options(f_u.claims[f"c{u_nos.cid}"]))
        self.assertNotIn("refute", du.m.decision_options(u_nos))
        whys_nos = du.assert_refuse_decision_both(
            t_nos, u_nos.cid, "refute", reason="noseat",
            record=_refute_rec(f"c{u_nos.cid}", reason="noseat"),
        )
        self.assertEqual(whys_nos, ("no_eligible", "no_eligible"))
        # u_ins has INSUFFICIENT answers -> refutable in both
        self.assertIn("refute", f_u.decision_options(f_u.claims[f"c{u_ins.cid}"]))
        self.assertIn("refute", du.m.decision_options(u_ins))
        self.assertEqual(du.main_decision(t_nos + 1, u_ins.cid, "refute", reason="insufficient evidence"), "ok")
        D.compare_now(du, t_nos + 1, "P-REF UNRESOLVED INSUFFICIENT refutable")

    def test_p_wd_pending_withdraw_voids_round_and_refunds_unaudited_only(self):
        for with_vote_launch in (False, True):
            with self.subTest(with_vote_launch=with_vote_launch):
                d = _ParityDriver()
                c = d.declare(0, AGENT, False, False, 1, None, None, AGENT, "pending withdraw", "", task="tk", evidence=("a.py",))
                d.dispatch(1, c.cid, AGENT)
                if with_vote_launch:
                    d.launch(2, c.cid)
                D.compare_now(d, 3, "P-WD before withdraw")
                self.assertEqual((d.m.debt.get((AGENT, "tk"), 0), d.m.lifetime.get((AGENT, "tk"), 0)), (1, 1))

                # Gate and Model both accept withdraw on PENDING never-judged claim
                with tempfile.TemporaryDirectory() as td:
                    rel = ".laiath/tasks/tk/claims/plan-wd.yaml"
                    _write_claims_yaml(td, rel, [{"claim_id": f"c{c.cid}", "withdraw": {"reason": "no longer relevant"}}])
                    f_pre = F.fold(d.rows, 4)
                    g_res, g_specs = G.gate_decision(
                        _gate_yaml_payload(rel, owner=AGENT), d.rows, f_pre, 4, root=td, env=PROVE,
                    )
                    self.assertEqual(g_res["decision"], "allow")
                    self.assertEqual([(s[0], s[1]) for s in g_specs], [("withdrawn", f"c{c.cid}")])

                self.assertEqual(d.withdraw(4, c.cid, caller=AGENT, reason="no longer relevant"), "ok")
                D.compare_now(d, 4, "P-WD after withdraw")
                f_after = F.fold(d.rows, 4)
                self.assertEqual((c.state, c.cause, c.round_void, c.charge_due), ("CORRECTED", "withdrawn", True, False))
                self.assertEqual((f_after.claims["c1"].state, f_after.claims["c1"].cause, f_after.claims["c1"].round_void),
                                 ("CORRECTED", "withdrawn", True))
                self.assertEqual(f_after.debt.get((AGENT, "tk"), 0), 0)
                self.assertEqual(f_after.lifetime.get((AGENT, "tk"), 0), 1)

        # Refusals parity: foreign owner, judged-history after amend, and carrying predecessor debt
        d_ref = _ParityDriver()
        c_judged = d_ref.declare(0, AGENT, False, False, 2, None, None, AGENT, "judged claim", "", task="tk", evidence=("a.py",))
        d_ref.dispatch(1, c_judged.cid, AGENT)
        d_ref.verdict(2, c_judged.cid, 1, 0, "REFUTE", True, 1)
        d_ref.verdict(3, c_judged.cid, 1, 1, "REFUTE", True, 1)
        d_ref.amend(4, c_judged.cid, AGENT, "amended judged", "clarify", None, None, None)
        d_ref.dispatch(5, c_judged.cid, AGENT)
        self.assertEqual(d_ref.withdraw(6, c_judged.cid, caller=AGENT, reason="try withdraw"), "refused")
        c_reg = d_ref.declare(7, AGENT, False, False, 1, None, None, AGENT, "foreign target", "", task="tk", evidence=("b.py",))
        self.assertEqual(d_ref.withdraw(8, c_reg.cid, caller=AGENT_B, reason="not mine"), "refused")

        # Carrying predecessor charge -> withdraw refused in both gate and model
        c_fail = d_ref.declare(9, AGENT, True, False, 3, "implement", None, AGENT, "failed pred", "", task="tk", evidence=("a.py",))
        d_ref.dispatch(10, c_fail.cid, AGENT)
        d_ref.verdict(11, c_fail.cid, 1, 0, "REFUTE", True, 1)
        d_ref.verdict(12, c_fail.cid, 1, 1, "REFUTE", True, 1)
        d_ref.release_owner_hold(13, AGENT, "ceiling")
        d_ref.main_decision(14, c_fail.cid, "fix-full")
        c_carry = d_ref.declare(15, AGENT, False, False, 1, None, None, AGENT, "carrying succ", "",
                                task="tk", evidence=("a.py",), succeeds=c_fail.cid)
        self.assertEqual(d_ref.withdraw(16, c_carry.cid, caller=AGENT, reason="drop carry"), "refused")
        with tempfile.TemporaryDirectory() as td:
            f_r = F.fold(d_ref.rows, 16)
            for bad_cid, bad_caller, bad_id in ((f"c{c_judged.cid}", AGENT, "a"), (f"c{c_reg.cid}", AGENT_B, "b"), (f"c{c_carry.cid}", AGENT, "a")):
                rel = f".laiath/tasks/tk/claims/plan-bad-{bad_cid}.yaml"
                _write_claims_yaml(td, rel, [{"claim_id": bad_cid, "withdraw": {"reason": "bad"}}])
                res_bad, _ = G.gate_decision(
                    _gate_yaml_payload(rel, owner=f"{SESSION}:{bad_id}", agent_id=bad_id),
                    d_ref.rows, f_r, 16, root=td, env=PROVE,
                )
                self.assertEqual(res_bad["decision"], "deny", (bad_cid, res_bad))

    def test_p_late_vote_on_withdrawn_claim_ignored(self):
        d = _ParityDriver()
        c = d.declare(0, AGENT, False, False, 1, None, None, AGENT, "withdrawn before late votes", "", task="tk")
        d.dispatch(1, c.cid, AGENT)
        d.launch(2, c.cid)
        self.assertEqual(d.withdraw(3, c.cid, caller=AGENT, reason="moot"), "ok")
        D.compare_now(d, 3, "P-LATE after withdraw")

        # Late votes arrive for round 1, current revision, prompt_ok=True (both CONFIRM and REFUTE)
        d.verdict(4, c.cid, 1, 0, "CONFIRM", True, 1)
        d.verdict(5, c.cid, 1, 1, "CONFIRM", True, 1)
        d.verdict(6, c.cid, 1, 2, "REFUTE", True, 1)
        D.compare_now(d, 6, "P-LATE after late votes")
        f = F.fold(d.rows, 6)
        fc = f.claims["c1"]
        self.assertEqual((fc.state, fc.cause, fc.seats), ("CORRECTED", "withdrawn", {}))
        self.assertEqual((c.state, c.cause, c.seats), ("CORRECTED", "withdrawn", {}))
        self.assertEqual(f.debt.get((AGENT, "tk"), 0), 0)
        self.assertEqual(f.lifetime.get((AGENT, "tk"), 0), 1)
        self.assertEqual(sum(1 for _s, k, _id in f.audit if k == "late_verdict"), 3)
        # Explicit _recompute_late also changes nothing
        f._recompute_late(fc)
        d.m._recompute_late(c)
        self.assertEqual((fc.state, fc.cause), ("CORRECTED", "withdrawn"))
        self.assertEqual((c.state, c.cause), ("CORRECTED", "withdrawn"))

    def test_p_mat_single_home_and_gate_model_parity(self):
        # Single home of is_material: _claim_schema.is_material imported by both gate and model
        self.assertIs(M.is_material, S.is_material)
        self.assertIs(G.is_material, S.is_material)

        base_words = [f"w{i}" for i in range(20)]
        base_text = " ".join(base_words)
        near_text = " ".join(base_words[:-1] + ["near"])        # 19/21 = 0.9047 >= 0.9 -> not_material
        far_text = " ".join(base_words[:-3] + ["x1", "x2", "x3"])  # 17/23 = 0.739 < 0.9 -> material

        with tempfile.TemporaryDirectory() as td:
            for rel in ("a.py", "b.py"):
                with open(os.path.join(td, rel), "w", encoding="utf-8") as fh:
                    fh.write("# initial\n")

            # Seed judged peer (PASS) and never-judged peer (withdrawn) in task tmat
            m = M.Model()
            rows = []

            def add_row(at, kind, cid, owner, data):
                rows.append({"seq": len(rows) + 1, "at": at, "kind": kind, "claim_id": cid, "owner": owner, "data": data})

            h_a = S.evidence_hashes(["a.py"], td)
            task_tmat = ".laiath/tasks/tmat"
            c1 = m.register(1, AGENT, label="peer-judged", text=base_text, evidence=("a.py",),
                            downstream="implement", claim_kind="other", task=task_tmat, evidence_hash=h_a)
            m.dispatch(2, c1.cid)
            m.verdict(3, c1.cid, 1, 0, "CONFIRM")
            m.verdict(4, c1.cid, 1, 1, "CONFIRM")
            add_row(1, "declared", "c1", AGENT, {
                "label": "peer-judged", "text": base_text, "evidence": ["a.py"], "evidence_hash": dict(h_a),
                "downstream": "implement", "claim_kind": "other", "critical": False, "irrev": False, "task": task_tmat,
            })
            add_row(2, "dispatched", "c1", AGENT, {"round": 1})
            add_row(3, "verdict", "c1", AGENT, {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True})
            add_row(4, "verdict", "c1", AGENT, {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True})

            c2 = m.register(5, AGENT, label="peer-wd", text="withdrawn claim text unique alpha", evidence=("b.py",),
                            downstream="implement", claim_kind="other", task=task_tmat,
                            evidence_hash=S.evidence_hashes(["b.py"], td))
            m.dispatch(6, c2.cid)
            m.withdraw(7, c2.cid, caller=AGENT, reason="moot")
            add_row(5, "declared", "c2", AGENT, {
                "label": "peer-wd", "text": "withdrawn claim text unique alpha", "evidence": ["b.py"],
                "evidence_hash": S.evidence_hashes(["b.py"], td),
                "downstream": "implement", "claim_kind": "other", "critical": False, "irrev": False, "task": task_tmat,
            })
            add_row(6, "dispatched", "c2", AGENT, {"round": 1})
            add_row(7, "withdrawn", "c2", AGENT, {"reason": "moot"})

            # Also a judged FAIL claim decided fix-full with evidence ["b.py"] so auto-link succeeds can be tested
            h_b = S.evidence_hashes(["b.py"], td)
            c3 = m.register(8, AGENT, label="pred-fix", text="failed claim for auto link test", evidence=("b.py",),
                            downstream="implement", claim_kind="other", task=task_tmat, evidence_hash=h_b)
            m.dispatch(9, c3.cid)
            m.verdict(10, c3.cid, 1, 0, "REFUTE")
            m.verdict(11, c3.cid, 1, 1, "REFUTE")
            m.release_hold(AGENT)
            m.decision(12, c3.cid, "fix-full")
            add_row(8, "declared", "c3", AGENT, {
                "label": "pred-fix", "text": "failed claim for auto link test", "evidence": ["b.py"],
                "evidence_hash": dict(h_b), "downstream": "implement", "claim_kind": "other",
                "critical": False, "irrev": False, "task": task_tmat,
            })
            add_row(9, "dispatched", "c3", AGENT, {"round": 1})
            add_row(10, "verdict", "c3", AGENT, {"round": 1, "revision": 1, "seat": "s0", "verdict": "REFUTE",
                                                "finding": D.FINDING[2], "prompt_ok": True})
            add_row(11, "verdict", "c3", AGENT, {"round": 1, "revision": 1, "seat": "s1", "verdict": "REFUTE",
                                                 "finding": D.FINDING[2], "prompt_ok": True})
            add_row(12, "handed_to_main", None, AGENT, {"cause": "ceiling"})
            add_row(12, "decision", "c3", MAIN, {"chosen": "fix-full"})

            # Matrix of candidate registrations compared across Gate (_claim_gate) and Model (register)
            cases = [
                ("label_only_copy", {"label": "p-copy", "claim": base_text, "evidence": ["a.py"],
                                     "downstream_agent": "implement", "claim_kind": "other"}, False, "not_material"),
                ("near_jaccard_ge_09", {"label": "p-near", "claim": near_text, "evidence": ["a.py"],
                                        "downstream_agent": "implement", "claim_kind": "other"}, False, "not_material"),
                ("far_jaccard_lt_09", {"label": "p-far", "claim": far_text, "evidence": ["a.py"],
                                       "downstream_agent": "implement", "claim_kind": "other"}, True, None),
                ("different_claim_kind", {"label": "p-kind", "claim": base_text, "evidence": ["a.py"],
                                          "downstream_agent": "implement", "claim_kind": "root_cause"}, True, None),
                ("different_evidence", {"label": "p-ev", "claim": base_text, "evidence": ["b.py"],
                                        "downstream_agent": "implement", "claim_kind": "other"}, True, None),
                ("different_task", {"label": "p-task", "claim": base_text, "evidence": ["a.py"],
                                    "downstream_agent": "implement", "claim_kind": "other"}, True, None),
                ("different_downstream", {"label": "p-ds", "claim": base_text, "evidence": ["a.py"],
                                          "downstream_agent": "kernel-implement", "claim_kind": "other"}, True, None),
                ("withdrawn_peer_reraise", {"label": "p-wd-re", "claim": "withdrawn claim text unique alpha",
                                            "evidence": ["b.py"], "downstream_agent": "implement",
                                            "claim_kind": "other"}, True, None),
                ("supersedes_non_material", {"label": "p-sup-nm", "claim": near_text, "evidence": ["a.py"],
                                             "downstream_agent": "implement", "claim_kind": "other",
                                             "supersedes": "c1", "reason_pass_wrong": "wrong"}, False, "not_material"),
                ("succeeds_material_over_pred",
                 {"label": "p-succ-peer", "claim": base_text, "evidence": ["b.py"],
                  "downstream_agent": "implement", "claim_kind": "other"}, True, None),
            ]
            f_base = F.fold(rows, 15)
            # Empty-evidence no-claim exemption: classify_redeclaration and Model.register both allow unchanged
            nc_entry = {"label": "p-nc", "claim": "No claim: verified workspace files stayed unchanged",
                        "evidence": [], "downstream_agent": "implement", "claim_kind": "other"}
            nc_cls = S.classify_redeclaration(
                nc_entry, None, peers=[c for c in f_base.claims.values() if not f_base.never_judged(c)],
                task=task_tmat, owner=AGENT, downstream="implement",
            )
            self.assertEqual(nc_cls, "new")
            import copy as _copy
            m_nc = _copy.deepcopy(m)
            nc1 = m_nc.register(16, AGENT, label="p-nc1", text=nc_entry["claim"], evidence=(),
                                downstream="implement", claim_kind="other", task=task_tmat)
            m_nc.dispatch(17, nc1.cid); m_nc.verdict(18, nc1.cid, 1, 0, "CONFIRM"); m_nc.verdict(19, nc1.cid, 1, 1, "CONFIRM")
            nc2 = m_nc.register(20, AGENT, label="p-nc2", text=nc_entry["claim"], evidence=(),
                                downstream="implement", claim_kind="other", task=task_tmat)
            self.assertEqual(nc2.state, "REGISTERED")
            for idx, (name, entry, want_allow, want_kind) in enumerate(cases):
                with self.subTest(case=name):
                    dir_name = "other_task" if name == "different_task" else "tmat"
                    task_name = f".laiath/tasks/{dir_name}"
                    rel = f"{task_name}/claims/plan-m{idx}.yaml"
                    _write_claims_yaml(td, rel, [entry])
                    g_res, _ = G.gate_decision(
                        _gate_yaml_payload(rel, owner=AGENT, tool_use_id=f"tu-m-{idx}"),
                        rows, f_base, 16, root=td, env=PROVE,
                    )
                    self.assertEqual(g_res["decision"] == "allow", want_allow, (name, g_res))
                    if want_kind:
                        self.assertEqual(g_res.get("kind"), want_kind, (name, g_res))

                    import copy
                    m_trial = copy.deepcopy(m)
                    eh = S.evidence_hashes(entry["evidence"], td)
                    sup_id = c1.cid if entry.get("supersedes") else None
                    if want_allow:
                        res_m = m_trial.register(
                            16, AGENT, label=entry["label"], text=entry["claim"],
                            evidence=tuple(entry["evidence"]), downstream=entry["downstream_agent"],
                            claim_kind=entry["claim_kind"], task=task_name, evidence_hash=eh,
                            supersedes=sup_id, reason=entry.get("reason_pass_wrong", ""),
                        )
                        self.assertIsNotNone(res_m)
                    else:
                        with self.assertRaises(ValueError) as ctx:
                            m_trial.register(
                                16, AGENT, label=entry["label"], text=entry["claim"],
                                evidence=tuple(entry["evidence"]), downstream=entry["downstream_agent"],
                                claim_kind=entry["claim_kind"], task=task_name, evidence_hash=eh,
                                supersedes=sup_id, reason=entry.get("reason_pass_wrong", ""),
                            )
                        self.assertEqual(str(ctx.exception), want_kind, name)

            # Explicit evidence_hash change makes same text/evidence material in both Gate and Model
            with open(os.path.join(td, "a.py"), "w", encoding="utf-8") as fh:
                fh.write("# modified content\n")
            rel_eh = ".laiath/tasks/tmat/claims/plan-eh.yaml"
            eh_entry = {"label": "p-eh", "claim": base_text, "evidence": ["a.py"],
                        "downstream_agent": "implement", "claim_kind": "other"}
            _write_claims_yaml(td, rel_eh, [eh_entry])
            g_eh, _ = G.gate_decision(_gate_yaml_payload(rel_eh, owner=AGENT, tool_use_id="tu-eh"),
                                      rows, f_base, 17, root=td, env=PROVE)
            self.assertEqual(g_eh["decision"], "allow")
            m_eh = m.register(17, AGENT, label="p-eh", text=base_text, evidence=("a.py",),
                              downstream="implement", claim_kind="other", task=task_tmat,
                              evidence_hash=S.evidence_hashes(["a.py"], td))
            self.assertEqual(m_eh.state, "REGISTERED")

            # Also test auto-link succeeds material over pred yet non-material over another judged peer
            # (Model.register `if not exempt:` vs old `elif not exempt:`)
            m2 = M.Model()
            rows2 = []
            task_t2 = ".laiath/tasks/t2"
            words20 = " ".join(f"tok{i}" for i in range(20))
            p_peer = m2.register(1, AGENT, label="jp", text=words20, evidence=("b.py",),
                                 downstream="implement", claim_kind="other", task=task_t2, evidence_hash=h_b)
            m2.dispatch(2, p_peer.cid); m2.verdict(3, p_peer.cid, 1, 0, "CONFIRM"); m2.verdict(4, p_peer.cid, 1, 1, "CONFIRM")
            p_pred = m2.register(5, AGENT, label="fp", text="completely distinct predecessor text", evidence=("b.py",),
                                 downstream="implement", claim_kind="other", task=task_t2, evidence_hash=h_b)
            m2.dispatch(6, p_pred.cid); m2.verdict(7, p_pred.cid, 1, 0, "REFUTE"); m2.verdict(8, p_pred.cid, 1, 1, "REFUTE")
            m2.release_hold(AGENT)
            m2.decision(9, p_pred.cid, "fix-full")
            rows2.extend([
                {"seq": 1, "at": 1, "kind": "declared", "claim_id": "c1", "owner": AGENT,
                 "data": {"label": "jp", "text": words20, "evidence": ["b.py"], "evidence_hash": dict(h_b),
                          "downstream": "implement", "claim_kind": "other", "critical": False, "irrev": False, "task": task_t2}},
                {"seq": 2, "at": 2, "kind": "dispatched", "claim_id": "c1", "owner": AGENT, "data": {"round": 1}},
                {"seq": 3, "at": 3, "kind": "verdict", "claim_id": "c1", "owner": AGENT,
                 "data": {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True}},
                {"seq": 4, "at": 4, "kind": "verdict", "claim_id": "c1", "owner": AGENT,
                 "data": {"round": 1, "revision": 1, "seat": "s1", "verdict": "CONFIRM", "prompt_ok": True}},
                {"seq": 5, "at": 5, "kind": "declared", "claim_id": "c2", "owner": AGENT,
                 "data": {"label": "fp", "text": "completely distinct predecessor text", "evidence": ["b.py"],
                          "evidence_hash": dict(h_b), "downstream": "implement", "claim_kind": "other",
                          "critical": False, "irrev": False, "task": task_t2}},
                {"seq": 6, "at": 6, "kind": "dispatched", "claim_id": "c2", "owner": AGENT, "data": {"round": 1}},
                {"seq": 7, "at": 7, "kind": "verdict", "claim_id": "c2", "owner": AGENT,
                 "data": {"round": 1, "revision": 1, "seat": "s0", "verdict": "REFUTE", "finding": D.FINDING[2], "prompt_ok": True}},
                {"seq": 8, "at": 8, "kind": "verdict", "claim_id": "c2", "owner": AGENT,
                 "data": {"round": 1, "revision": 1, "seat": "s1", "verdict": "REFUTE", "finding": D.FINDING[2], "prompt_ok": True}},
                {"seq": 9, "at": 9, "kind": "handed_to_main", "claim_id": None, "owner": AGENT, "data": {"cause": "ceiling"}},
                {"seq": 10, "at": 9, "kind": "decision", "claim_id": "c2", "owner": MAIN, "data": {"chosen": "fix-full"}},
            ])
            rel2 = f"{task_t2}/claims/plan-succ-peer.yaml"
            _write_claims_yaml(td, rel2, [{"label": "sp2", "claim": words20, "evidence": ["b.py"],
                                           "downstream_agent": "implement", "claim_kind": "other"}])
            g_sp, _ = G.gate_decision(_gate_yaml_payload(rel2, owner=AGENT, tool_use_id="tu-sp"),
                                      rows2, F.fold(rows2, 10), 10, root=td, env=PROVE)
            self.assertEqual((g_sp["decision"], g_sp["kind"]), ("deny", "not_material"))
            with self.assertRaises(ValueError) as ctx_sp:
                m2.register(10, AGENT, label="sp2", text=words20, evidence=("b.py",),
                            downstream="implement", claim_kind="other", task=task_t2, evidence_hash=h_b)
            self.assertEqual(str(ctx_sp.exception), "not_material")

    def test_p_xfer_key_inherited_owner_and_single_carried_count(self):
        # 1. Agent-authored successor of a handed-off predecessor inherits audit_owner=MAIN,
        # leaves agent debt unchanged at 0, and charges round 1 to MAIN.
        d = _ParityDriver()
        pred = d.declare(0, AGENT, True, False, 3, "implement", None, AGENT, "handed pred", "", task="tk", evidence=("e1",))
        d.dispatch(1, pred.cid, AGENT)
        d.verdict(2, pred.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(3, pred.cid, 1, 1, "REFUTE", True, 1)
        d.release_owner_hold(4, AGENT, "ceiling")
        self.assertEqual(pred.audit_owner, MAIN)
        self.assertEqual(d.m.debt.get((AGENT, "tk"), 0), 0)
        self.assertEqual(d.m.debt.get((MAIN, "tk"), 0), 1)

        d.main_decision(5, pred.cid, "fix-full")
        succ = d.declare(6, AGENT, False, False, 1, "implement", None, AGENT, "agent fix", "",
                         task="tk", evidence=("e1",), succeeds=pred.cid)
        D.compare_now(d, 6, "P-XFER-KEY at link")
        self.assertEqual(succ.audit_owner, MAIN)
        self.assertEqual(succ.carried, {(MAIN, "tk"): 1})
        self.assertEqual(d.m.debt.get((AGENT, "tk"), 0), 0)
        self.assertEqual(d.m.debt.get((MAIN, "tk"), 0), 1)

        # Fill remaining C4 - 1 slots on (MAIN, "tk") so debt[(MAIN, "tk")] == MAX_ROUNDS (8) WITH succ's carried=1.
        for i in range(M.MAX_ROUNDS - 1):
            t = 10 + i * 2
            filler = d.declare(t, MAIN, False, False, 1, None, None, MAIN, f"fill-{i}", "", task="tk", evidence=(f"ef{i}",))
            self.assertEqual(d.dispatch(t + 1, filler.cid, MAIN), "ok")
        D.compare_now(d, 30, "P-XFER-KEY at C4 with carried=1")
        self.assertEqual(d.m.debt[(MAIN, "tk")], M.MAX_ROUNDS)

        # Carried charge is counted ONCE: at_cap subtracts carried (8 - 1 < 8), so planner, gate, and model all ALLOW succ.
        f_at_cap = F.fold(d.rows, 31)
        self.assertFalse(f_at_cap.at_cap(f_at_cap.claims[f"c{succ.cid}"]))
        self.assertFalse(d.m.at_cap(succ))
        self.assertEqual(L.plan_open_batch(f_at_cap, [f"c{succ.cid}"], 31)[0], ["opened"])
        g_open, _ = G.gate_decision(_gate_id_payload(f_at_cap, [f"c{succ.cid}"], owner=AGENT),
                                    d.rows, f_at_cap, 31, {}, root=None, env=PROVE)
        self.assertEqual(g_open["decision"], "allow")
        self.assertEqual(d.dispatch(31, succ.cid, AGENT), "ok")
        D.compare_now(d, 31, "P-XFER-KEY after succ round 1")
        # Debt stayed at MAX_ROUNDS (released 1 carried, charged 1 round to MAIN); agent key debt stayed 0;
        # lifetime incremented on authoring owner (AGENT, "tk").
        self.assertEqual(d.m.debt.get((AGENT, "tk"), 0), 0)
        self.assertEqual(d.m.debt.get((MAIN, "tk"), 0), M.MAX_ROUNDS)
        self.assertEqual(succ.carried, {})
        self.assertEqual(succ.charged, 1)
        self.assertEqual(d.m.lifetime[(AGENT, "tk")], 2)

        # 2. Handed-off predecessor linked to an agent-authored PENDING successor via decision(successor=...)
        # moves the successor's charge from (AGENT, tk2) to (MAIN, tk2) and releases carried immediately.
        d2 = _ParityDriver()
        mpred = d2.declare(0, AGENT, True, False, 3, "implement", None, AGENT, "handed pred2", "", task="tk2", evidence=("em",))
        d2.dispatch(1, mpred.cid, AGENT)
        d2.verdict(2, mpred.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(3, mpred.cid, 1, 1, "REFUTE", True, 1)
        d2.release_owner_hold(4, AGENT, "ceiling")
        apending = d2.declare(5, AGENT, False, False, 1, "implement", None, AGENT, "agent pending fix", "", task="tk2", evidence=("em",))
        d2.dispatch(6, apending.cid, AGENT)
        D.compare_now(d2, 6, "P-XFER-KEY before decision link")
        self.assertEqual(d2.m.debt, {(MAIN, "tk2"): 1, (AGENT, "tk2"): 1})
        self.assertEqual(d2.main_decision(7, mpred.cid, "fix-full", successor=apending.cid), "ok")
        D.compare_now(d2, 7, "P-XFER-KEY after decision link to PENDING")
        self.assertEqual(apending.audit_owner, MAIN)
        self.assertEqual(apending.carried, {})
        self.assertEqual(d2.m.debt.get((AGENT, "tk2"), 0), 0)
        self.assertEqual(d2.m.debt.get((MAIN, "tk2"), 0), 1)

    def test_p_lin_c5_succeeds_lineage_and_cap_parity(self):
        # 1. Registration-link (`succeeds=`) chain reaches C5=2 and refuses over cap.
        d = _ParityDriver()
        p0 = d.declare(0, MAIN, True, False, 3, "implement", None, MAIN, "lin reg 0", "", task="tl", evidence=("e0",))
        d.dispatch(1, p0.cid, MAIN)
        d.verdict(2, p0.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(3, p0.cid, 1, 1, "REFUTE", True, 1)
        d.main_handoff(4, p0.cid)
        d.main_decision(5, p0.cid, "fix-full")

        p1 = d.declare(6, MAIN, False, False, 1, "implement", None, MAIN, "lin reg 1", "",
                       task="tl", evidence=("e0",), succeeds=p0.cid)
        d.dispatch(7, p1.cid, MAIN)
        d.verdict(8, p1.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(9, p1.cid, 1, 1, "REFUTE", True, 1)
        d.main_handoff(10, p1.cid)
        d.main_decision(11, p1.cid, "fix-full")

        p2 = d.declare(12, MAIN, False, False, 1, "implement", None, MAIN, "lin reg 2", "",
                       task="tl", evidence=("e0",), succeeds=p1.cid)
        d.dispatch(13, p2.cid, MAIN)
        d.verdict(14, p2.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(15, p2.cid, 1, 1, "REFUTE", True, 1)
        d.main_handoff(16, p2.cid)
        D.compare_now(d, 16, "P-LIN reg chain at cap")
        f_cap = F.fold(d.rows, 16)
        self.assertEqual(([f_cap.claims[f"c{x.cid}"].lineage_len for x in (p0, p1, p2)],
                          [x.lineage_len for x in (p0, p1, p2)]),
                         ([0, 1, 2], [0, 1, 2]))
        self.assertFalse(f_cap.lineage_room(f_cap.claims["c3"]))
        self.assertFalse(d.m.lineage_room(p2))
        self.assertFalse(f_cap.blocks_target(f_cap.claims["c3"]))
        self.assertFalse(d.m.blocks_target(p2))
        self.assertNotIn("fix-full", f_cap.decision_options(f_cap.claims["c3"]))
        self.assertNotIn("fix-full", d.m.decision_options(p2))
        whys = d.assert_refuse_decision_both(
            17, p2.cid, "fix-full", reason="at cap",
            record={"claim_id": f"c{p2.cid}", "options": [_opt("fix-full")], "chosen": "fix-full"},
        )
        self.assertEqual(whys, ("winner_mismatch", "winner_mismatch"))
        # Close p2 via refute (I6 cap exit)
        self.assertEqual(d.main_decision(18, p2.cid, "refute", containment="c", revisit="r", reason="cap exit"), "ok")
        D.compare_now(d, 18, "P-LIN reg cap exit")

        # 2. Decision-link (`decision(successor=...)`) chain + multi-predecessor max (a1 ll=1 -> 2, b0 ll=0 -> 1).
        d2 = _ParityDriver()
        a0 = d2.declare(0, MAIN, False, False, 2, "implement", None, MAIN, "dec a0", "", task="tl", evidence=("ea",))
        d2.dispatch(1, a0.cid, MAIN)
        d2.verdict(2, a0.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(3, a0.cid, 1, 1, "REFUTE", True, 1)
        d2.main_handoff(4, a0.cid)
        a1 = d2.declare(5, MAIN, False, False, 2, "implement", None, MAIN, "dec a1", "", task="tl", evidence=("ea",))
        d2.dispatch(6, a1.cid, MAIN)
        self.assertEqual(d2.main_decision(7, a0.cid, "fix-full", successor=a1.cid), "ok")
        d2.verdict(8, a1.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(9, a1.cid, 1, 1, "REFUTE", True, 1)
        d2.main_handoff(10, a1.cid)

        b0 = d2.declare(11, MAIN, False, False, 2, "implement", None, MAIN, "dec b0", "", task="tl", evidence=("ea",))
        d2.dispatch(12, b0.cid, MAIN)
        d2.verdict(13, b0.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(14, b0.cid, 1, 1, "REFUTE", True, 1)
        d2.main_handoff(15, b0.cid)

        fix = d2.declare(16, MAIN, False, False, 1, "implement", None, MAIN, "dec fix", "", task="tl", evidence=("ea",))
        d2.dispatch(17, fix.cid, MAIN)
        d2.verdict(18, fix.cid, 1, 0, "CONFIRM", True, 1)
        d2.verdict(19, fix.cid, 1, 1, "CONFIRM", True, 1)
        self.assertEqual(d2.main_decision(20, a1.cid, "fix-full", successor=fix.cid), "ok")
        self.assertEqual(d2.main_decision(21, b0.cid, "fix-full", successor=fix.cid), "ok")
        D.compare_now(d2, 21, "P-LIN decision-link multi-pred")
        f2 = F.fold(d2.rows, 21)
        self.assertEqual((f2.claims[f"c{a1.cid}"].lineage_len, f2.claims[f"c{fix.cid}"].lineage_len), (1, 2))
        self.assertEqual((a1.lineage_len, fix.lineage_len), (1, 2))
        # Also test refusing fix-full at C5=2 on a non-closed decision-linked claim (`fix2` FAILing at ll=2)
        fix2 = d2.declare(22, MAIN, False, False, 2, "implement", None, MAIN, "dec fix2", "", task="tl", evidence=("ea",))
        d2.dispatch(23, fix2.cid, MAIN)
        # Re-open a fresh ll=1 claim c_mid -> decision-link to PENDING fix2 (ll=2) -> fix2 FAILs -> fix-full refused at C5=2
        c_mid0 = d2.declare(24, MAIN, False, False, 2, "implement", None, MAIN, "mid0", "", task="tl", evidence=("emid",))
        d2.dispatch(25, c_mid0.cid, MAIN)
        d2.verdict(26, c_mid0.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(27, c_mid0.cid, 1, 1, "REFUTE", True, 1)
        d2.main_handoff(28, c_mid0.cid)
        d2.main_decision(29, c_mid0.cid, "fix-full")
        c_mid1 = d2.declare(30, MAIN, False, False, 2, "implement", None, MAIN, "mid1", "", task="tl", evidence=("emid",), succeeds=c_mid0.cid)
        d2.dispatch(31, c_mid1.cid, MAIN)
        d2.verdict(32, c_mid1.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(33, c_mid1.cid, 1, 1, "REFUTE", True, 1)
        d2.main_handoff(34, c_mid1.cid)
        fix2_e = d2.declare(35, MAIN, False, False, 2, "implement", None, MAIN, "fix2 e", "", task="tl", evidence=("emid",))
        d2.dispatch(36, fix2_e.cid, MAIN)
        self.assertEqual(d2.main_decision(37, c_mid1.cid, "fix-full", successor=fix2_e.cid), "ok")
        d2.verdict(38, fix2_e.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(39, fix2_e.cid, 1, 1, "REFUTE", True, 1)
        d2.main_handoff(40, fix2_e.cid)
        D.compare_now(d2, 40, "P-LIN decision-link at C5 cap")
        self.assertEqual(fix2_e.lineage_len, 2)
        d2.assert_refuse_decision_both(
            41, fix2_e.cid, "fix-full", reason="at cap",
            record={"claim_id": f"c{fix2_e.cid}", "options": [_opt("fix-full")], "chosen": "fix-full"},
        )

        # 3. Never-judged predecessor skipped on BOTH registration-link and decision-link; judged UNRESOLVED(INSUFF) counted.
        d3 = _ParityDriver()
        # (a) ORPHANED(never-dispatched) at ll=0 -> link_len 0
        u_orph = d3.declare(0, MAIN, True, False, 3, "implement", None, MAIN, "never disp", "", task="tl", evidence=("eu1",))
        t_o = M.T_IDLE + 1
        d3.m.expire(t_o)
        d3.main_decision(t_o + 1, u_orph.cid, "fix-full")
        s_orph = d3.declare(t_o + 2, MAIN, False, False, 1, "implement", None, MAIN, "succ orph", "",
                            task="tl", evidence=("eu1",), succeeds=u_orph.cid)
        self.assertEqual(s_orph.lineage_len, 0)

        # (b) UNRESOLVED(NOSEAT-only) at ll=0 -> decision-link skips increment (stays 0)
        t0_b = t_o + 10
        u_nos = d3.declare(t0_b, MAIN, False, False, 2, "implement", None, MAIN, "noseat unres", "", task="tl", evidence=("eu2",))
        d3.dispatch(t0_b + 1, u_nos.cid, MAIN)
        t_nos = t0_b + 1 + 2 * M.T_ROUND + 1
        d3.m.expire(t_nos)
        s_nos = d3.declare(t_nos + 1, MAIN, False, False, 1, "implement", None, MAIN, "succ noseat", "",
                           task="tl", evidence=("eu2",))
        d3.main_decision(t_nos + 2, u_nos.cid, "fix-full", successor=s_nos.cid)
        self.assertEqual(s_nos.lineage_len, 0)

        # (c) UNRESOLVED(INSUFFICIENT) IS judged -> adds 1 (0 -> 1)
        t0_c = t_nos + 10
        u_ins = d3.declare(t0_c, MAIN, False, False, 2, "implement", None, MAIN, "insuff unres", "", task="tl", evidence=("eu3",))
        d3.dispatch(t0_c + 1, u_ins.cid, MAIN)
        for s in range(3):
            d3.verdict(t0_c + 2 + s, u_ins.cid, 1, s, "INSUFF", True, 1)
        for s in range(3):
            d3.verdict(t0_c + 10 + s, u_ins.cid, 2, s, "INSUFF", True, 1)
        d3.main_handoff(t0_c + 15, u_ins.cid)
        d3.main_decision(t0_c + 16, u_ins.cid, "fix-full")
        s_ins = d3.declare(t0_c + 17, MAIN, False, False, 1, "implement", None, MAIN, "succ ins", "",
                           task="tl", evidence=("eu3",), succeeds=u_ins.cid)
        self.assertEqual(s_ins.lineage_len, 1)

        D.compare_now(d3, t0_c + 17, "P-LIN never-judged skip vs judged count")
        f3 = F.fold(d3.rows, t0_c + 17)
        self.assertEqual((f3.claims[f"c{s_orph.cid}"].lineage_len,
                          f3.claims[f"c{s_nos.cid}"].lineage_len,
                          f3.claims[f"c{s_ins.cid}"].lineage_len),
                         (0, 0, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
