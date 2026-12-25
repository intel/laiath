#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Gate liveness cases for claim-audit lifecycle decisions over real gate, step, stop, author, and hand-back hooks:
- G-I6: reversible step hold ending as "released" offers contain/defer and frees C4 debt (I6);
- G-C9: agent at C9 lifetime cap handed off to main still has a decision that frees the step;
- G-REF: refute decision row releases its step hold and satisfies plan-claim resolution like every closed state (canon 16);
- G-WD: withdraw of never-judged PENDING claim frees the step hold, refunds C4 only, ignores late votes;
- G-MAT: non-material entry refused `not_material`, material entry proceeds and settles;
- G-HB: real `claim-handback-ledger.py` on a FAIL-claim sender emits no `decision` key and includes `NOT RELIABLE`;
- G-XFER: table for handed vs non-handed predecessor at C4 and C9 (audit_owner inherit, lifetime_cap, carried once).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_lifecycle_liveness.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_lifecycle_liveness.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (TESTS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_gate as G  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_stall_liveness import (  # noqa: E402
    AUTHOR,
    C3_CAP,
    C8_CAP,
    C9_CAP,
    CAP,
    MAIN,
    PROVE,
    SESSION,
    T3,
    _EnvSim,
    _assert_i1,
    _distinct_text,
    _fenced_return,
    _record_for,
    _setup_workspace,
)

HANDBACK_HOOK = os.path.join(HOOKS_DIR, "claim-handback-ledger.py")


def _task_key(sim):
    return f".laiath/tasks/{sim.task}"


def _entry(label, text, *, ds="implement", crit="routine", irrev=False, ev=("src/a.py",), kind="other"):
    return {
        "label": label,
        "claim": text,
        "claim_kind": kind,
        "criticality": crit,
        "irreversible_downstream": irrev,
        "downstream_agent": ds,
        "evidence": list(ev),
    }


def _withdraw_yaml(sim, agent_type, agent_id, cid, reason, rel):
    """Write a withdraw-only entry without a disallowed `claim` key and drive the real gate."""
    full = os.path.join(sim.root, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as fh:
        fh.write(f"claims:\n  - claim_id: {cid}\n    withdraw:\n      reason: {json.dumps(reason)}\n")
    payload = {
        "session_id": sim.session,
        "tool_use_id": sim._call_id(),
        "tool_name": "Agent",
        "cwd": sim.root,
        "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}"},
    }
    if agent_id is not None:
        payload["agent_id"] = agent_id
        payload["agent_type"] = agent_type
    return sim._run_tx(lambda rows, fold: G.gate_decision(payload, rows, fold, sim.now, root=sim.root, env=PROVE))


def _handoff_fail_via_r1(tc, sim, agent_type, agent_id):
    """Hand off an author's FAIL claim to main via R1 (C8 ceiling)."""
    for _ in range(C8_CAP + 1):
        res, _ = sim.author_stop(agent_type, agent_id, report="")
        if res.get("decision") == "handed":
            return res
    tc.fail("expected R1 ceiling handoff")


def _open_two_round_pending(tc, sim, agent_type, agent_id, owner, entry, slug):
    """Register `entry`, split round 1 across 3 seats so `_eval` opens round 2, and launch round 2."""
    r_decl, w = sim.declare_yaml(agent_type, agent_id, entry, slug=slug)
    tc.assertEqual(r_decl["decision"], "allow", r_decl)
    cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
    r_l1, _ = sim.launch_reviewer(cid, 1)
    tc.assertEqual(r_l1["decision"], "allow", r_l1)
    sim.record_verdict(cid, owner, 1, 1, "s0", "CONFIRM")
    sim.record_verdict(cid, owner, 1, 1, "s1", "REFUTE", sev=2)
    sim.record_verdict(cid, owner, 1, 1, "s2", "INSUFFICIENT", sev=2)
    r_l2, _ = sim.launch_reviewer(cid, 2)
    tc.assertEqual(r_l2["decision"], "allow", r_l2)
    return cid


def _fill_lifetime(tc, sim, agent_type, agent_id, owner, target_lt, start_idx=100):
    """Drive `owner` to `target_lt` lifetime rounds with PASS claims (0 open debt), bounded and progress-checked."""
    tkey = _task_key(sim)
    for step_idx in range(C9_CAP + 5):
        _, f = sim.rows_and_fold()
        prev_lt = f.lifetime.get((owner, tkey), 0)
        if prev_lt >= target_lt:
            tc.assertEqual(prev_lt, target_lt)
            return prev_lt
        idx = start_idx + step_idx
        entry = _entry(f"lt-{idx}", _distinct_text(idx), ds="runner", ev=("src/b.py",))
        if target_lt - prev_lt >= 2:
            cid = _open_two_round_pending(tc, sim, agent_type, agent_id, owner, entry, slug=f"lt-{idx}")
            sim.record_verdict(cid, owner, 2, 1, "s0", "CONFIRM")
            sim.record_verdict(cid, owner, 2, 1, "s1", "CONFIRM")
        else:
            r_decl, w = sim.declare_yaml(agent_type, agent_id, entry, slug=f"lt-{idx}")
            tc.assertEqual(r_decl["decision"], "allow", r_decl)
            cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
            r_l1, _ = sim.launch_reviewer(cid, 1)
            tc.assertEqual(r_l1["decision"], "allow", r_l1)
            sim.record_verdict(cid, owner, 1, 1, "s0", "CONFIRM")
            sim.record_verdict(cid, owner, 1, 1, "s1", "CONFIRM")
        _, f_after = sim.rows_and_fold()
        cur_lt = f_after.lifetime.get((owner, tkey), 0)
        tc.assertGreater(cur_lt, prev_lt, f"lifetime stalled at {prev_lt}")
    tc.fail(f"failed to reach target_lt={target_lt} in {C9_CAP + 5} iterations")


class TestClaimLivenessV23(unittest.TestCase):
    """seven g8 liveness cases over real hook decision paths."""

    def test_g_i6_reversible_released_hold_offers_contain_and_defer_at_cap(self):
        """G-I6: a reversible hold that ended as 'released' (C3 or T3) still offers contain/defer and frees C4 debt (I6)."""
        for chosen in ("contain", "defer"):
            with self.subTest(chosen=chosen):
                with tempfile.TemporaryDirectory() as td:
                    key_file = _setup_workspace(td)
                    with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                        sim = _EnvSim(td, now=time.time())
                        tkey = _task_key(sim)
                        # Fill C4 debt on (MAIN, tkey): c1 is blocking+reversible on implement; c2..cCAP fail on runner.
                        _, w1 = sim.declare_yaml(
                            None, None,
                            _entry("i6-blk", _distinct_text(1), ds="implement", crit="critical", irrev=False),
                            slug="i6-blk",
                        )
                        c1 = next(r["claim_id"] for r in w1 if r["kind"] == "declared")
                        sim.launch_reviewer(c1, 1)
                        sim.record_verdict(c1, MAIN, 1, 1, "s0", "REFUTE", sev=2)
                        sim.record_verdict(c1, MAIN, 1, 1, "s1", "REFUTE", sev=2)

                        for i in range(2, CAP + 1):
                            _, wi = sim.declare_yaml(
                                None, None,
                                _entry(f"i6-fill-{i}", _distinct_text(i), ds="runner", ev=("src/b.py",)),
                                slug=f"i6-fill-{i}",
                            )
                            ci = next(r["claim_id"] for r in wi if r["kind"] == "declared")
                            sim.launch_reviewer(ci, 1)
                            sim.record_verdict(ci, MAIN, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(ci, MAIN, 1, 1, "s1", "REFUTE", sev=2)

                        # Step hold opens on c1; while open, blocks_target is True and contain/defer are withheld.
                        r_step, _ = sim.step_check("implement", prompt=f"Task: .laiath/tasks/{sim.task}/")
                        self.assertEqual(r_step["decision"], "deny")
                        _, f_open = sim.rows_and_fold()
                        self.assertEqual(f_open.step_effective(f_open.claims[c1], "implement"), "open")
                        self.assertTrue(f_open.blocks_target(f_open.claims[c1]))
                        self.assertNotIn("contain", f_open.decision_options(f_open.claims[c1]))
                        self.assertNotIn("defer", f_open.decision_options(f_open.claims[c1]))

                        # Release reversible hold via C3 (when chosen == "contain") or T3 (when chosen == "defer").
                        if chosen == "contain":
                            for _ in range(C3_CAP + 1):
                                sim.main_stop()
                        else:
                            sim.now += T3 + 5
                            sim.main_stop()

                        _, f_rel = sim.rows_and_fold()
                        self.assertEqual(f_rel.problems, [])
                        _assert_i1(self, f_rel, "G-I6 released")
                        self.assertEqual(f_rel.debt.get((MAIN, tkey), 0), CAP)
                        self.assertEqual(f_rel.step_effective(f_rel.claims[c1], "implement"), "released")
                        self.assertFalse(f_rel.blocks_target(f_rel.claims[c1]))
                        opts = f_rel.decision_options(f_rel.claims[c1])
                        self.assertIn("contain", opts)
                        self.assertIn("defer", opts)

                        # Fresh claim c_wait is refused round_cap while at CAP, then allowed once chosen closes c1.
                        _, ww = sim.declare_yaml(
                            None, None,
                            _entry("i6-wait", _distinct_text(99), ds="runner", ev=("src/c.py",)),
                            slug="i6-wait",
                        )
                        c_wait = next(r["claim_id"] for r in ww if r["kind"] == "declared")
                        r_cap, _ = sim.dispatch_by_id(None, None, c_wait)
                        self.assertEqual((r_cap["decision"], r_cap["kind"]), ("deny", "round_cap"))

                        sim.main_stop([_record_for(f_rel, c1, chosen)])
                        _, f_done = sim.rows_and_fold()
                        self.assertEqual(f_done.problems, [])
                        _assert_i1(self, f_done, "G-I6 after decision")
                        self.assertEqual((f_done.claims[c1].state, f_done.claims[c1].cause), ("DEFERRED", chosen))
                        self.assertEqual(f_done.debt.get((MAIN, tkey), 0), CAP - 1)
                        r_ok, _ = sim.dispatch_by_id(None, None, c_wait)
                        self.assertEqual(r_ok["decision"], "allow", r_ok)

    def test_g_c9_agent_at_lifetime_cap_handoff_frees_step(self):
        """G-C9: agent at C9 lifetime cap is refused `lifetime_cap`, hands off to main, and main's decision frees the step."""
        with tempfile.TemporaryDirectory() as td:
            key_file = _setup_workspace(td)
            with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                sim = _EnvSim(td, now=time.time())
                tkey = _task_key(sim)
                lt = _fill_lifetime(self, sim, "plan", "a1", AUTHOR, C9_CAP, start_idx=100)
                self.assertEqual(lt, C9_CAP)

                # Blocking implement claim in claims/plan-c9.yaml hits lifetime_cap on agent dispatch.
                _, w_blk = sim.declare_yaml(
                    "plan", "a1",
                    _entry("c9-blk", _distinct_text(201), ds="implement", crit="critical", ev=("src/a.py",)),
                    slug="c9",
                )
                c_blk = next(r["claim_id"] for r in w_blk if r["kind"] == "declared")
                r_c9, _ = sim.dispatch_by_id("plan", "a1", c_blk)
                self.assertEqual((r_c9["decision"], r_c9["kind"]), ("deny", "lifetime_cap"))

                # Step gate for implement is held by REGISTERED c_blk.
                r_hold, _ = sim.step_check("implement", prompt=f"Task: .laiath/tasks/{sim.task}/")
                self.assertEqual((r_hold["decision"], r_hold["kind"]), ("deny", "step_wait"))

                # Hand off to main (R3 idle-after-report): audit_owner becomes MAIN.
                r_hb, _ = sim.author_stop("plan", "a1", report="", handback=True)
                self.assertEqual((r_hb["decision"], r_hb["cause"]), ("handed", "idle-after-report"))
                _, f_hand = sim.rows_and_fold()
                self.assertEqual(f_hand.problems, [])
                _assert_i1(self, f_hand, "G-C9 handed")
                self.assertEqual((f_hand.claims[c_blk].state, f_hand.claims[c_blk].audit_owner), ("ORPHANED", MAIN))

                # Main decides re-audit -> dispatches (MAIN audit_owner is C9-exempt) -> PASS -> step allows.
                sim.main_stop([_record_for(f_hand, c_blk, "re-audit")])
                r_main_disp, _ = sim.dispatch_by_id(None, None, c_blk)
                self.assertEqual(r_main_disp["decision"], "allow")
                sim.launch_reviewer(c_blk, 1)
                sim.record_verdict(c_blk, MAIN, 1, 1, "s0", "CONFIRM")
                sim.record_verdict(c_blk, MAIN, 1, 1, "s1", "CONFIRM")

                _, f_pass = sim.rows_and_fold()
                self.assertEqual(f_pass.problems, [])
                _assert_i1(self, f_pass, "G-C9 pass")
                self.assertEqual(f_pass.claims[c_blk].state, "PASS")
                # Lifetime was counted on authoring owner at charge time (C9_CAP + 1), debt released to 0.
                self.assertEqual(f_pass.lifetime.get((AUTHOR, tkey), 0), C9_CAP + 1)
                self.assertEqual(f_pass.debt.get((MAIN, tkey), 0), 0)

                r_step_ok, _ = sim.step_check("implement", prompt=f"claim_ids: {c_blk}\nTask: .laiath/tasks/{sim.task}/")
                self.assertEqual(r_step_ok["decision"], "allow", r_step_ok)

    def test_g_ref_refute_row_releases_hold_like_every_closed_state(self):
        """G-REF: refute decision row closes claim REFUTED, releases step hold, and satisfies F-10 without a successor."""
        for irrev in (False, True):
            with self.subTest(irrev=irrev):
                with tempfile.TemporaryDirectory() as td:
                    key_file = _setup_workspace(td)
                    with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                        sim = _EnvSim(td, now=time.time())
                        tkey = _task_key(sim)
                        # Standing PASS plan claim to cite once the blocking claim closes.
                        _, wp = sim.declare_yaml(
                            "plan", "a1",
                            _entry("ref-pass", _distinct_text(301), ds="implement", crit="routine", ev=("src/b.py",)),
                            slug="pass",
                        )
                        c_pass = next(r["claim_id"] for r in wp if r["kind"] == "declared")
                        sim.launch_reviewer(c_pass, 1)
                        sim.record_verdict(c_pass, AUTHOR, 1, 1, "s0", "CONFIRM")
                        sim.record_verdict(c_pass, AUTHOR, 1, 1, "s1", "CONFIRM")
                        sim.author_stop("plan", "a1", report=_fenced_return({
                            "claims": [c_pass], "claim-dispositions": [], "status": {"state": "done", "artifact": "out.md"},
                        }))

                        # Blocking claim in claims/plan-ref.yaml fails audit and enters AWAITING_MAIN.
                        _, wr = sim.declare_yaml(
                            "plan", "a1",
                            _entry("ref-blk", _distinct_text(302), ds="implement", crit="critical", irrev=irrev, ev=("src/a.py",)),
                            slug="ref",
                        )
                        c_ref = next(r["claim_id"] for r in wr if r["kind"] == "declared")
                        sim.launch_reviewer(c_ref, 1)
                        sim.record_verdict(c_ref, AUTHOR, 1, 1, "s0", "REFUTE", sev=3 if irrev else 2)
                        sim.record_verdict(c_ref, AUTHOR, 1, 1, "s1", "REFUTE", sev=3 if irrev else 2)
                        sim.author_stop("plan", "a1", report="", handback=True)

                        # Open step hold and verify refute is blocked while blocks_target is True.
                        r_deny, _ = sim.step_check("implement", prompt=f"claim_ids: {c_pass}\nTask: .laiath/tasks/{sim.task}/")
                        self.assertEqual(r_deny["decision"], "deny")
                        _, f_blk = sim.rows_and_fold()
                        self.assertTrue(f_blk.blocks_target(f_blk.claims[c_ref]))
                        self.assertNotIn("refute", f_blk.decision_options(f_blk.claims[c_ref]))

                        # End step hold via C3 ("dropped" if irrev, "released" if reversible) -> refute opens.
                        for _ in range(C3_CAP + 1):
                            sim.main_stop()
                        _, f_end = sim.rows_and_fold()
                        want_eff = "dropped" if irrev else "released"
                        self.assertEqual(f_end.step_effective(f_end.claims[c_ref], "implement"), want_eff)
                        self.assertFalse(f_end.blocks_target(f_end.claims[c_ref]))
                        self.assertIn("refute", f_end.decision_options(f_end.claims[c_ref]))

                        # While still AWAITING_MAIN, F-10 / step gate still denies implement.
                        r_still, _ = sim.step_check("implement", prompt=f"claim_ids: {c_pass}\nTask: .laiath/tasks/{sim.task}/")
                        self.assertEqual(r_still["decision"], "deny")

                        # Main records refute decision row (with containment/revisit since blocking) -> REFUTED releases hold & debt.
                        sim.main_stop([_record_for(f_end, c_ref, "refute", reason="disproved by check")])
                        _, f_done = sim.rows_and_fold()
                        self.assertEqual(f_done.problems, [])
                        _assert_i1(self, f_done, "G-REF closed")
                        fc = f_done.claims[c_ref]
                        self.assertEqual((fc.state, fc.cause), ("REFUTED", "refute"))
                        self.assertIsNotNone(fc.refute_ref)
                        self.assertEqual(f_done.step_effective(fc, "implement"), "released")
                        self.assertEqual(f_done.debt.get((MAIN, tkey), 0), 0)

                        # No successor needed: step_check allows implement with c_pass cited.
                        r_allow, _ = sim.step_check("implement", prompt=f"claim_ids: {c_pass}\nTask: .laiath/tasks/{sim.task}/")
                        self.assertEqual(r_allow["decision"], "allow", r_allow)

    def test_g_wd_withdraw_of_pending_frees_hold(self):
        """G-WD: withdraw of never-judged PENDING claim voids round, refunds C4 only, ignores late votes, and frees step hold."""
        with tempfile.TemporaryDirectory() as td:
            key_file = _setup_workspace(td)
            with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                sim = _EnvSim(td, now=time.time())
                tkey = _task_key(sim)
                # Standing PASS claim in claims/plan-ok.yaml so F-10 has a live claim after withdrawal.
                _, wp = sim.declare_yaml(
                    "plan", "a1",
                    _entry("wd-pass", _distinct_text(401), ds="implement", crit="routine", ev=("src/b.py",)),
                    slug="ok",
                )
                c_pass = next(r["claim_id"] for r in wp if r["kind"] == "declared")
                sim.launch_reviewer(c_pass, 1)
                sim.record_verdict(c_pass, AUTHOR, 1, 1, "s0", "CONFIRM")
                sim.record_verdict(c_pass, AUTHOR, 1, 1, "s1", "CONFIRM")
                sim.author_stop("plan", "a1", report=_fenced_return({
                    "claims": [c_pass], "claim-dispositions": [], "status": {"state": "done", "artifact": "out.md"},
                }))

                # Blocking PENDING claim from debug (a2) in claims/debug-wd.yaml holds implement.
                author_a2 = f"{SESSION}:a2"
                _, w_wd = sim.declare_yaml(
                    "debug", "a2",
                    _entry("wd-pend", _distinct_text(402), ds="implement", crit="critical", ev=("src/a.py",)),
                    slug="wd",
                )
                c_wd = next(r["claim_id"] for r in w_wd if r["kind"] == "declared")
                sim.launch_reviewer(c_wd, 1)
                _, f_pend = sim.rows_and_fold()
                self.assertEqual(f_pend.claims[c_wd].state, "PENDING")
                self.assertEqual(f_pend.debt.get((author_a2, tkey), 0), 1)
                r_held, _ = sim.step_check("implement", prompt=f"claim_ids: {c_pass}\nTask: .laiath/tasks/{sim.task}/")
                self.assertEqual((r_held["decision"], r_held["kind"]), ("deny", "step_wait"))

                # Owner withdraws the PENDING never-judged claim.
                r_wd, specs_wd = _withdraw_yaml(
                    sim, "debug", "a2", c_wd, "superseded before review",
                    rel=f".laiath/tasks/{sim.task}/claims/debug-wd.yaml",
                )
                self.assertEqual(r_wd["decision"], "allow", r_wd)
                self.assertTrue(any(r.get("kind") == "withdrawn" and r.get("claim_id") == c_wd for r in specs_wd), specs_wd)

                # Late verdict on the voided round changes no state.
                sim.record_verdict(c_wd, author_a2, 1, 1, "s0", "CONFIRM")
                _, f_after = sim.rows_and_fold()
                self.assertEqual(f_after.problems, [])
                _assert_i1(self, f_after, "G-WD after withdraw + late vote")
                fc = f_after.claims[c_wd]
                self.assertEqual((fc.state, fc.cause, fc.round_void), ("CORRECTED", "withdrawn", True))
                self.assertEqual(fc.seats, {})
                self.assertEqual(f_after.debt.get((author_a2, tkey), 0), 0)
                self.assertEqual(f_after.lifetime.get((author_a2, tkey), 0), 1)

                # Step hold is released and implement dispatch allows.
                r_ok, _ = sim.step_check("implement", prompt=f"claim_ids: {c_pass}\nTask: .laiath/tasks/{sim.task}/")
                self.assertEqual(r_ok["decision"], "allow", r_ok)

    def test_g_mat_non_material_refused_material_proceeds(self):
        """G-MAT: non-material redeclaration over judged claim refused `not_material`, material one registers and passes."""
        self.assertIs(G.is_material, S.is_material)
        base_words = [f"tok{i}" for i in range(20)]
        base_text = " ".join(base_words)
        near_text = " ".join(base_words[:-1] + ["near"])        # Jaccard = 19/21 >= 0.9 -> non-material
        far_text = " ".join(base_words[:-3] + ["x1", "x2", "x3"])  # Jaccard = 17/23 < 0.9 -> material

        with tempfile.TemporaryDirectory() as td:
            key_file = _setup_workspace(td)
            with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                sim = _EnvSim(td, now=time.time())
                _, w1 = sim.declare_yaml(
                    "plan", "a1",
                    _entry("mat-1", base_text, ds="implement", crit="routine", ev=("src/a.py",)),
                    slug="mat1",
                )
                c1 = next(r["claim_id"] for r in w1 if r["kind"] == "declared")
                sim.launch_reviewer(c1, 1)
                sim.record_verdict(c1, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                sim.record_verdict(c1, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)
                sim.author_stop("plan", "a1", report="", handback=True)
                _, f1 = sim.rows_and_fold()
                sim.main_stop([_record_for(f1, c1, "refute", reason="false")])

                # Non-material entry (only 1 of 20 tokens changed, same evidence/downstream/kind) is refused `not_material`.
                r_nm, _ = sim.declare_yaml(
                    "plan", "a1",
                    _entry("mat-near", near_text, ds="implement", crit="routine", ev=("src/a.py",)),
                    slug="mat2",
                )
                self.assertEqual((r_nm["decision"], r_nm["kind"]), ("deny", "not_material"))

                # Replace rejected batch file with material entry -> registers, passes audit, and allows implement step.
                r_ok, w2 = sim.declare_yaml(
                    "plan", "a1",
                    _entry("mat-far", far_text, ds="implement", crit="routine", ev=("src/a.py",)),
                    slug="mat2",
                )
                self.assertEqual(r_ok["decision"], "allow")
                c2 = next(r["claim_id"] for r in w2 if r["kind"] == "declared")
                sim.launch_reviewer(c2, 1)
                sim.record_verdict(c2, AUTHOR, 1, 1, "s0", "CONFIRM")
                sim.record_verdict(c2, AUTHOR, 1, 1, "s1", "CONFIRM")
                _, f2 = sim.rows_and_fold()
                self.assertEqual(f2.problems, [])
                _assert_i1(self, f2, "G-MAT pass")
                self.assertEqual(f2.claims[c2].state, "PASS")

                r_step, _ = sim.step_check("implement", prompt=f"claim_ids: {c2}\nTask: .laiath/tasks/{sim.task}/")
                self.assertEqual(r_step["decision"], "allow", r_step)

    def test_g_hb_real_handback_hook_on_fail_sender(self):
        """G-HB: real `claim-handback-ledger.py` on FAIL-claim sender has no `decision` key and `NOT RELIABLE` in additionalContext."""
        with tempfile.TemporaryDirectory() as td:
            key_file = _setup_workspace(td)
            with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                sim = _EnvSim(td, now=time.time())
                _, w = sim.declare_yaml(
                    "plan", "a1",
                    _entry("hb-fail", _distinct_text(501), ds="implement", crit="critical", ev=("src/a.py",)),
                    slug="hb",
                )
                cid = next(r["claim_id"] for r in w if r["kind"] == "declared")
                sim.launch_reviewer(cid, 1)
                sim.record_verdict(cid, AUTHOR, 1, 1, "s0", "REFUTE", sev=3)
                sim.record_verdict(cid, AUTHOR, 1, 1, "s1", "REFUTE", sev=3)

                env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT")}
                env["CLAUDE_PROJECT_DIR"] = td

                # 1. PostToolUse(Agent) completed foreground sender
                ptu_payload = {
                    "session_id": SESSION,
                    "hook_event_name": "PostToolUse",
                    "tool_name": "Agent",
                    "cwd": td,
                    "tool_input": {"subagent_type": "plan", "prompt": "design"},
                    "tool_response": {"status": "completed", "agentId": "a1", "content": "All claims PASS."},
                }
                proc_ptu = subprocess.run(
                    [sys.executable, "-I", "-S", HANDBACK_HOOK],
                    input=json.dumps(ptu_payload).encode("utf-8"),
                    capture_output=True, env=env, timeout=30,
                )
                self.assertEqual(proc_ptu.returncode, 0, proc_ptu.stderr.decode())
                out_ptu = json.loads(proc_ptu.stdout.decode("utf-8"))
                self.assertNotIn("decision", out_ptu)
                ctx_ptu = out_ptu["hookSpecificOutput"]["additionalContext"]
                self.assertIn("NOT RELIABLE", ctx_ptu)
                self.assertIn("[FAIL", ctx_ptu)

                # 2. Background async_launched followed by UserPromptSubmit agent-message
                async_payload = {
                    "session_id": SESSION,
                    "hook_event_name": "PostToolUse",
                    "tool_name": "Agent",
                    "cwd": td,
                    "tool_input": {"subagent_type": "plan", "prompt": "design"},
                    "tool_response": {"status": "async_launched", "agentId": "a1"},
                }
                proc_async = subprocess.run(
                    [sys.executable, "-I", "-S", HANDBACK_HOOK],
                    input=json.dumps(async_payload).encode("utf-8"),
                    capture_output=True, env=env, timeout=30,
                )
                self.assertEqual(proc_async.returncode, 0, proc_async.stderr.decode())
                self.assertEqual(proc_async.stdout.decode("utf-8").strip(), "")

                ups_payload = {
                    "session_id": SESSION,
                    "hook_event_name": "UserPromptSubmit",
                    "cwd": td,
                    "prompt": 'Another Claude session sent a message:\n<agent-message from="a1">\nDone.\n</agent-message>',
                }
                proc_ups = subprocess.run(
                    [sys.executable, "-I", "-S", HANDBACK_HOOK],
                    input=json.dumps(ups_payload).encode("utf-8"),
                    capture_output=True, env=env, timeout=30,
                )
                self.assertEqual(proc_ups.returncode, 0, proc_ups.stderr.decode())
                out_ups = json.loads(proc_ups.stdout.decode("utf-8"))
                self.assertNotIn("decision", out_ups)
                ctx_ups = out_ups["hookSpecificOutput"]["additionalContext"]
                self.assertIn("NOT RELIABLE", ctx_ups)
                self.assertIn("[FAIL", ctx_ups)

    def test_g_xfer_transfer_and_c9_table(self):
        """G-XFER: handed vs non-handed predecessor at C4 and C9."""
        cases = (
            "c4_handed_pred_charges_main",
            "c9_not_handed_refuses_lifetime_cap",
            "c9_handed_allows_main_charge_grows_lifetime",
            "c4_not_handed_carried_counted_once",
        )
        for case in cases:
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as td:
                    key_file = _setup_workspace(td)
                    with mock.patch.dict(os.environ, {"HOME": td, "CLAIM_AUDIT_SEAL_KEY_FILE": key_file}):
                        sim = _EnvSim(td, now=time.time())
                        tkey = _task_key(sim)

                        if case == "c4_handed_pred_charges_main":
                            # Handed predecessor c_pred (audit_owner=MAIN, debt on MAIN=1), decided fix-full.
                            _, wp = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x1-pred", _distinct_text(601), ds="implement", crit="critical", ev=("src/a.py",)),
                                slug="x1-pred",
                            )
                            c_pred = next(r["claim_id"] for r in wp if r["kind"] == "declared")
                            sim.launch_reviewer(c_pred, 1)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)
                            _handoff_fail_via_r1(self, sim, "plan", "a1")
                            _, f_h = sim.rows_and_fold()
                            sim.main_stop([_record_for(f_h, c_pred, "fix-full")])

                            # Fill agent a1 to C4=8 open debt on (AUTHOR, tkey) with distinct evidence src/b.py.
                            for i in range(CAP // 2):
                                _open_two_round_pending(
                                    self, sim, "plan", "a1", AUTHOR,
                                    _entry(f"x1-fill-{i}", _distinct_text(610 + i), ds="runner", ev=("src/b.py",)),
                                    slug=f"x1-fill-{i}",
                                )

                            _, f_cap = sim.rows_and_fold()
                            self.assertEqual(f_cap.debt.get((AUTHOR, tkey), 0), CAP)
                            self.assertEqual(f_cap.debt.get((MAIN, tkey), 0), 1)

                            # Register fix successor (auto-links to c_pred via evidence=["src/a.py"], downstream="implement").
                            r_reg, ws = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x1-succ", _distinct_text(650), ds="implement", crit="routine", ev=("src/a.py",)),
                                slug="x1-succ",
                            )
                            self.assertEqual(r_reg["decision"], "allow")
                            c_succ = next(r["claim_id"] for r in ws if r["kind"] == "declared")
                            _, f_link = sim.rows_and_fold()
                            self.assertEqual(f_link.claims[c_succ].audit_owner, MAIN)
                            self.assertEqual(f_link.debt.get((AUTHOR, tkey), 0), CAP)

                            # Dispatching successor opens round 1 on MAIN charge; agent debt stays unchanged at CAP.
                            r_disp, _ = sim.dispatch_by_id("plan", "a1", c_succ)
                            self.assertEqual(r_disp["decision"], "allow", r_disp)
                            _, f_open = sim.rows_and_fold()
                            self.assertEqual(f_open.problems, [])
                            _assert_i1(self, f_open, case)
                            self.assertEqual((f_open.claims[c_succ].state, f_open.claims[c_succ].audit_owner), ("PENDING", MAIN))
                            self.assertEqual(f_open.debt.get((AUTHOR, tkey), 0), CAP)
                            self.assertEqual(f_open.debt.get((MAIN, tkey), 0), 1)

                        elif case == "c9_not_handed_refuses_lifetime_cap":
                            # Reach C9_CAP - 1 with PASS claims, then 1 FAIL claim c_pred (NOT handed off).
                            _fill_lifetime(self, sim, "plan", "a1", AUTHOR, C9_CAP - 1, start_idx=700)

                            _, wp = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x2-pred", _distinct_text(780), ds="implement", crit="critical", ev=("src/a.py",)),
                                slug="x2-pred",
                            )
                            c_pred = next(r["claim_id"] for r in wp if r["kind"] == "declared")
                            sim.launch_reviewer(c_pred, 1)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)

                            _, f_pre = sim.rows_and_fold()
                            self.assertEqual(f_pre.lifetime.get((AUTHOR, tkey), 0), C9_CAP)
                            self.assertEqual(f_pre.claims[c_pred].audit_owner, AUTHOR)

                            # Main decides fix-full in step 3 BEFORE any handed_to_main -> c_pred stays audit_owner=AUTHOR.
                            sim.main_stop([_record_for(f_pre, c_pred, "fix-full")])
                            _, f_dec = sim.rows_and_fold()
                            self.assertEqual((f_dec.claims[c_pred].state, f_dec.claims[c_pred].audit_owner), ("AWAITING_MAIN", AUTHOR))

                            # Successor inherits AUTHOR audit_owner -> dispatch refused `lifetime_cap`.
                            _, ws = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x2-succ", _distinct_text(781), ds="implement", crit="routine", ev=("src/a.py",)),
                                slug="x2-succ",
                            )
                            c_succ = next(r["claim_id"] for r in ws if r["kind"] == "declared")
                            _, f_succ = sim.rows_and_fold()
                            self.assertEqual(f_succ.claims[c_succ].audit_owner, AUTHOR)
                            r_c9, _ = sim.dispatch_by_id("plan", "a1", c_succ)
                            self.assertEqual((r_c9["decision"], r_c9["kind"]), ("deny", "lifetime_cap"))
                            _assert_i1(self, sim.rows_and_fold()[1], case)

                        elif case == "c9_handed_allows_main_charge_grows_lifetime":
                            # Reach C9_CAP - 1, then 24th claim c_pred fails and is handed off to MAIN.
                            _fill_lifetime(self, sim, "plan", "a1", AUTHOR, C9_CAP - 1, start_idx=800)

                            _, wp = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x3-pred", _distinct_text(880), ds="implement", crit="critical", ev=("src/a.py",)),
                                slug="x3-pred",
                            )
                            c_pred = next(r["claim_id"] for r in wp if r["kind"] == "declared")
                            sim.launch_reviewer(c_pred, 1)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)
                            _handoff_fail_via_r1(self, sim, "plan", "a1")
                            _, f_h = sim.rows_and_fold()
                            self.assertEqual(f_h.lifetime.get((AUTHOR, tkey), 0), C9_CAP)
                            self.assertEqual(f_h.claims[c_pred].audit_owner, MAIN)

                            sim.main_stop([_record_for(f_h, c_pred, "fix-full")])
                            _, ws = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x3-succ", _distinct_text(881), ds="implement", crit="routine", ev=("src/a.py",)),
                                slug="x3-succ",
                            )
                            c_succ = next(r["claim_id"] for r in ws if r["kind"] == "declared")
                            _, f_succ = sim.rows_and_fold()
                            self.assertEqual(f_succ.claims[c_succ].audit_owner, MAIN)

                            # Allowed despite agent at C9; charges MAIN debt and grows authoring owner lifetime past C9.
                            r_ok, _ = sim.dispatch_by_id("plan", "a1", c_succ)
                            self.assertEqual(r_ok["decision"], "allow", r_ok)
                            _, f_open = sim.rows_and_fold()
                            self.assertEqual(f_open.problems, [])
                            _assert_i1(self, f_open, case)
                            self.assertEqual(f_open.claims[c_succ].state, "PENDING")
                            self.assertEqual(f_open.debt.get((MAIN, tkey), 0), 1)
                            self.assertEqual(f_open.debt.get((AUTHOR, tkey), 0), 0)
                            self.assertEqual(f_open.lifetime.get((AUTHOR, tkey), 0), C9_CAP + 1)

                        elif case == "c4_not_handed_carried_counted_once":
                            # Predecessor c_pred (1 round) + 7 other open PENDING rounds on (AUTHOR, tkey) = CAP (8).
                            _, wp = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x4-pred", _distinct_text(901), ds="implement", crit="critical", ev=("src/a.py",)),
                                slug="x4-pred",
                            )
                            c_pred = next(r["claim_id"] for r in wp if r["kind"] == "declared")
                            sim.launch_reviewer(c_pred, 1)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s0", "REFUTE", sev=2)
                            sim.record_verdict(c_pred, AUTHOR, 1, 1, "s1", "REFUTE", sev=2)

                            # Add 7 more open rounds on (AUTHOR, tkey) across 4 PENDING claims (3x2 + 1x1).
                            for i in range(3):
                                _open_two_round_pending(
                                    self, sim, "plan", "a1", AUTHOR,
                                    _entry(f"x4-r2-{i}", _distinct_text(910 + i), ds="runner", ev=("src/b.py",)),
                                    slug=f"x4-r2-{i}",
                                )

                            _, wf1 = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x4-r1", _distinct_text(920), ds="runner", ev=("src/c.py",)),
                                slug="x4-r1",
                            )
                            cf1 = next(r["claim_id"] for r in wf1 if r["kind"] == "declared")
                            sim.launch_reviewer(cf1, 1)

                            _, f_pre = sim.rows_and_fold()
                            self.assertEqual(f_pre.debt.get((AUTHOR, tkey), 0), CAP)
                            self.assertEqual(f_pre.claims[c_pred].audit_owner, AUTHOR)

                            # Main decides fix-full on c_pred without handing off -> audit_owner stays AUTHOR.
                            sim.main_stop([_record_for(f_pre, c_pred, "fix-full")])
                            _, f_dec = sim.rows_and_fold()
                            self.assertEqual((f_dec.claims[c_pred].state, f_dec.claims[c_pred].audit_owner), ("AWAITING_MAIN", AUTHOR))

                            # Register fix successor -> REGISTERED, carries (AUTHOR, tkey): 1; debt stays CAP.
                            _, ws = sim.declare_yaml(
                                "plan", "a1",
                                _entry("x4-succ", _distinct_text(930), ds="implement", crit="routine", ev=("src/a.py",)),
                                slug="x4-succ",
                            )
                            c_succ = next(r["claim_id"] for r in ws if r["kind"] == "declared")
                            _, f_before_open = sim.rows_and_fold()
                            debt_before = f_before_open.debt.get((AUTHOR, tkey), 0)
                            self.assertEqual(debt_before, CAP)
                            self.assertEqual(f_before_open.claims[c_succ].state, "REGISTERED")
                            self.assertEqual(f_before_open.claims[c_succ].audit_owner, AUTHOR)
                            self.assertEqual(f_before_open.claims[c_succ].carried, {(AUTHOR, tkey): 1})

                            # Round 1 opens because carried charge is counted once; debt after open equals debt before it.
                            r_open, _ = sim.dispatch_by_id("plan", "a1", c_succ)
                            self.assertEqual(r_open["decision"], "allow", r_open)
                            _, f_after_open = sim.rows_and_fold()
                            self.assertEqual(f_after_open.problems, [])
                            _assert_i1(self, f_after_open, case)
                            self.assertEqual(f_after_open.claims[c_succ].state, "PENDING")
                            self.assertEqual(f_after_open.claims[c_succ].carried, {})
                            self.assertEqual(f_after_open.claims[c_succ].charged, 1)
                            self.assertEqual(f_after_open.debt.get((AUTHOR, tkey), 0), debt_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
