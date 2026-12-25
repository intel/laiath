#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
step-hold / step-wait deny text chosen from fold facts, G4 unresolved wording,
F13c kill-switch sentence when a hold outlasts `hold_until`, and T2 pin for seatless round 2.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_deny_text.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_deny_text.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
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
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
MAIN = "s1:main"
OWNER = "s1:a1"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}


class StepDenyTextBase(unittest.TestCase):
    """Test-less harness base with temp repo and ledger helpers."""

    def setUp(self):
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="step-deny-text-"))
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1"), exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, True)

    def write(self, rel, content):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def call(self, led, prompt="do work", typ="implement", agent_id=None, now=NOW, fold=None, env=PROVE):
        payload = {
            "session_id": "s1",
            "cwd": self.root,
            "tool_name": "Agent",
            "tool_use_id": "tu1",
            "tool_input": {"subagent_type": typ, "prompt": prompt},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
        else:
            payload["agent_type"] = "main"
        f = fold if fold is not None else F.fold(led.rows, now)
        return SG.step_decision(payload, led.rows, f, now, ks=(False, "", []), env=env, root=self.root)

    @staticmethod
    def seatless_pending(cid="c1", at=T0, irrev=False, rnd=1, vote_false=False):
        led = Led()
        led.registered(cid, at, OWNER, critical=True, irrev=irrev, downstream="implement", text=f"claim {cid}")
        if rnd == 1:
            led.add("dispatched", cid, at + 1, OWNER, round=1)
            if vote_false:
                led.add("reviewer_launched", cid, at + 2, OWNER, round=1, revision=1,
                        launcher="claim-audit-dispatcher", vote=False)
        else:
            led.add("dispatched", cid, at + 1, OWNER, round=1)
            for i in range(3):
                led.add("verdict", cid, at + 2 + i, OWNER, round=1, revision=1,
                        seat=f"s{i}", verdict="INSUFFICIENT", prompt_ok=True,
                        finding={"scope": "core", "impact": "part", "cost": "S"})
        return led

    @staticmethod
    def decided_claim(cid="c1", at=T0, irrev=False, chosen="fix-full", evidence=None):
        led = Led()
        led.fail(cid, 2, at, OWNER, critical=True, irrev=irrev, downstream="implement",
                 text=f"old failing claim {cid} with enough distinct words",
                 evidence=evidence if evidence is not None else ["cmd:pytest -q"])
        led.add("handed_to_main", cid, at + 10, MAIN, cause="main-stop", claims=[cid])
        led.add("hold_opened_main", cid, at + 10, MAIN, state="AWAITING_MAIN")
        led.add("decision", cid, at + 20, MAIN, chosen=chosen, winner=chosen,
                accepted_risk=False, forced=False, containment="", revisit="",
                downstream_type="implement" if chosen == "hold-step" else None,
                options=[], rec_hash="a" * 16)
        return led


class TestStepDenyText(StepDenyTextBase):
    def test_seatless_pending_deny_has_deadline_not_review_wording(self):
        t2 = S.const("T2_round_s")
        t3 = S.const("T3_hold_step_s")
        for label, led, at_open, now in (
            ("round1-no-launch", self.seatless_pending("c1", T0, rnd=1), T0 + 1, NOW),
            ("round1-vote-false", self.seatless_pending("c1", T0, rnd=1, vote_false=True), T0 + 1, NOW),
            ("round2-no-launch", self.seatless_pending("c1", T0, rnd=2), T0 + 4, T0 + 50),
        ):
            with self.subTest(label=label):
                res, _ = self.call(led, now=now)
                self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"))
                want_dl = SG._utc(at_open + t2)
                want_hu = SG._utc(now + t3)
                self.assertIn(want_dl, res["text"])
                self.assertIn("UNRESOLVED and decidable", res["text"])
                self.assertNotIn("review returns", res["text"])
                self.assertNotIn("review", res["text"].lower())
                # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_step.py deny system is None (no user-only copy); the no-wording check reads `or ""`;
                # failure was "TypeError/AttributeError: NoneType has no attribute lower / not iterable"; verdict: TEST-WRONG;
                # evidence: SID-009 M3; action: test edited.
                self.assertNotIn("review", (res["system"] or "").lower())
                self.assertIn("hold_until", res["text"])
                self.assertIn(want_hu, res["text"])
                self.assertIn("claim_funnel.py status", res["text"])
                self.assertNotIn(".claim-gates-off", res["text"])

    def test_decided_deny_names_replacement_route(self):
        for chosen in ("fix-full", "fix-staged", "hold-step"):
            with self.subTest(chosen=chosen):
                led = self.decided_claim("c1", T0, irrev=False, chosen=chosen)
                res, _ = self.call(led)
                self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"))
                self.assertIn("register a replacement claim through claim-audit-dispatcher with the same downstream agent", res["text"])
                self.assertIn("after fix-full or fix-staged, a fix claim with the same evidence set links itself at registration and needs no second decision", res["text"])
                self.assertIn("after hold-step, or for a fix with other evidence, record fix-full or fix-staged with successor=<id> once the fix claim is PASS", res["text"])
                self.assertIn("in a task whose claims carry covers_wp the fix inherits the failed claim's covers_wp at the link unless it states its own, the union when it fixes several claims", res["text"])
                self.assertIn("otherwise the hold ends at hold_until", res["text"])
                self.assertIn("claim_funnel.py status", res["text"])
                self.assertNotIn("review returns", res["text"])
                self.assertNotIn("record a decision", res["text"])
                self.assertNotIn(".claim-gates-off", res["text"])

    def test_replacement_text_same_evidence_links_itself(self):
        self.write("src/a.py", "CAP = 4\n")
        led = self.decided_claim("c1", T0, irrev=False, chosen="fix-full", evidence=["src/a.py"])
        res_wait, _ = self.call(led)
        self.assertEqual((res_wait["decision"], res_wait["kind"]), ("deny", "step_wait"))
        self.assertIn("links itself at registration and needs no second decision", res_wait["text"])

        yaml_rel = ".laiath/tasks/t1/claims/main-fix.yaml"
        self.write(yaml_rel, (
            "claims:\n"
            "  - label: fix-c1\n"
            "    claim: replacement fix text verified on updated module logic\n"
            "    claim_kind: other\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    evidence:\n"
            "      - src/a.py\n"
        ))
        reg_payload = {
            "session_id": "s1",
            "cwd": self.root,
            "tool_name": "Agent",
            "tool_use_id": "tu_reg",
            "agent_type": "main",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {yaml_rel}"},
        }
        reg_res, reg_specs = G.gate_decision(reg_payload, led.rows, F.fold(led.rows, NOW), NOW, {}, root=self.root, env=PROVE)
        self.assertEqual(reg_res["decision"], "allow", reg_res)
        decl = [s for s in reg_specs if s[0] == "declared"]
        self.assertEqual(len(decl), 1, reg_specs)
        self.assertEqual(decl[0][3].get("succeeds"), "c1")
        led.rows = L.pseudo_rows(led.rows, reg_specs, NOW)
        f_after = F.fold(led.rows, NOW + 1)
        self.assertEqual(f_after.claims["c1"].state, "CORRECTED")
        self.assertEqual(f_after.claims["c1"].cause, "superseded")

    def test_deny_variant_table(self):
        t2 = S.const("T2_round_s")
        t3 = S.const("T3_hold_step_s")

        # (c) review wording only when vote:true of CURRENT round and T2 not elapsed
        led_vote = Led().pending("c1", T0, OWNER, critical=True, downstream="implement")
        res_c, _ = self.call(led_vote)
        self.assertEqual(res_c["kind"], "step_wait")
        self.assertIn("review returns", res_c["text"])
        self.assertIn("hold_until", res_c["text"])
        self.assertIn("claim_funnel.py status", res_c["text"])
        self.assertNotIn(".claim-gates-off", res_c["text"])

        # round 1 had vote:true, round 2 has no vote launch -> never says "review returns"
        led_r2 = self.seatless_pending("c1", T0, rnd=2)
        led_r2.rows.insert(2, {"seq": 0, "at": T0 + 1, "kind": "reviewer_launched", "claim_id": "c1", "owner": OWNER,
                               "data": {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}})
        res_r2, _ = self.call(led_r2, now=T0 + 50)
        self.assertEqual(res_r2["kind"], "step_wait")
        self.assertNotIn("review returns", res_r2["text"])

        # (d) REGISTERED: "no round is open for it; launch the dispatcher again or decide"
        led_reg = Led().registered("c1", T0, OWNER, critical=True, downstream="implement")
        res_d, _ = self.call(led_reg)
        self.assertEqual(res_d["kind"], "step_wait")
        self.assertIn("no round is open for it; launch the dispatcher again or decide", res_d["text"])
        self.assertIn("CLAIM-BLOCKS:", res_d["text"])
        self.assertIn("hold_until", res_d["text"])
        self.assertIn("claim_funnel.py status", res_d["text"])
        self.assertNotIn("review returns", res_d["text"])
        self.assertNotIn(".claim-gates-off", res_d["text"])

        # (e) irreversible hold: no hold_until sentence, F13c present without a ready-made command
        for label, led_irr in (
            ("irrev-decided", self.decided_claim("c1", T0, irrev=True, chosen="fix-full")),
            ("irrev-registered", Led().registered("c1", T0, OWNER, irrev=True, downstream="implement")),
            ("irrev-pending-nolaunch", self.seatless_pending("c1", T0, irrev=True, rnd=1)),
            ("irrev-pending-vote", Led().pending("c1", T0, OWNER, irrev=True, downstream="implement")),
        ):
            with self.subTest(label=label):
                res_e, _ = self.call(led_irr)
                self.assertEqual(res_e["kind"], "step_wait")
                self.assertNotIn("hold_until", res_e["text"])
                # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_step.py deny system is None (no user-only copy); the no-wording check reads `or ""`;
                # failure was "TypeError/AttributeError: NoneType has no attribute lower / not iterable"; verdict: TEST-WRONG;
                # evidence: SID-009 M3; action: test edited.
                self.assertNotIn("hold_until", (res_e["system"] or ""))
                self.assertIn("if this is a gate defect, ask the user for the kill switch", res_e["text"])
                self.assertIn("S4", res_e["text"])
                self.assertIn(".laiath/.claim-gates-off", res_e["text"])
                self.assertNotIn("claim_funnel.py flag", res_e["text"])
                self.assertNotIn("CLAIM_GATE_BYPASS=", res_e["text"])

        # Dropped reversible? No, dropped is irreversible after T3 -> no hold_until, F13c present
        led_drop = Led()
        led_drop.fail("c1", 3, T0, OWNER, irrev=True, downstream="implement")
        res_open_irr, _ = self.call(led_drop, now=NOW)
        self.assertEqual(res_open_irr["kind"], "step_hold")
        self.assertIn("if this is a gate defect, ask the user for the kill switch", res_open_irr["text"])
        self.assertNotIn("hold_until", res_open_irr["text"])
        led_drop.add("hold_opened_step", "c1", NOW, MAIN, type="implement", source="deny")
        res_dropped, _ = self.call(led_drop, now=NOW + t3 + 5)
        self.assertEqual(res_dropped["kind"], "step_dropped")
        self.assertIn("if this is a gate defect, ask the user for the kill switch", res_dropped["text"])
        self.assertNotIn("hold_until", res_dropped["text"])

        # headless run: the same irreversible deny names the flag command instead of asking the user; each line and the whole stay in budget
        headless = dict(PROVE, LAIATH_HEADLESS_GOAL="1")
        for label, led_h, at in (("dropped", led_drop, NOW + t3 + 5),
                                 ("irrev-registered", Led().registered("c1", T0, OWNER, irrev=True, downstream="implement"), NOW)):
            with self.subTest(label="headless-" + label):
                res_h, _ = self.call(led_h, now=at, env=headless)
                self.assertIn('claim_funnel.py flag S4 --minutes N --reason "<denial code or text>"', res_h["text"])
                self.assertNotIn("ask the user for the kill switch", res_h["text"])
                self.assertLessEqual(len(res_h["text"].encode("utf-8")), 1300)
                self.assertTrue(all(len(ln.encode("utf-8")) <= 400 for ln in res_h["text"].splitlines()))

        # (f) mixed blockers in reverse creation order -> ordered decided > REGISTERED > PENDING no-launch > PENDING vote-launch
        led_mix = Led()
        led_mix.pending("c_vote", T0, OWNER, critical=True, downstream="implement")
        led_mix.registered("c_nolaunch", T0 + 5, OWNER, critical=True, downstream="implement")
        led_mix.add("dispatched", "c_nolaunch", T0 + 6, OWNER, round=1)
        led_mix.registered("c_reg", T0 + 10, OWNER, critical=True, downstream="implement")
        led_mix.fail("c_dec", 2, T0 + 15, OWNER, critical=True, downstream="implement")
        led_mix.add("handed_to_main", "c_dec", T0 + 20, MAIN, cause="main-stop", claims=["c_dec"])
        led_mix.add("hold_opened_main", "c_dec", T0 + 20, MAIN, state="AWAITING_MAIN")
        led_mix.add("decision", "c_dec", T0 + 25, MAIN, chosen="fix-full", winner="fix-full",
                    accepted_risk=False, forced=False, containment="", revisit="",
                    downstream_type=None, options=[], rec_hash="b" * 16)
        res_mix, _ = self.call(led_mix, now=T0 + 50)
        self.assertEqual(res_mix["kind"], "step_wait")
        txt = res_mix["text"]
        pos = [txt.index(f"{cid} (") for cid in ("c_dec", "c_reg", "c_nolaunch", "c_vote")]
        self.assertEqual(pos, sorted(pos), (pos, txt))
        self.assertIn("register a replacement claim through claim-audit-dispatcher", txt)
        self.assertIn(f"ends by {SG._utc(T0 + 1 + t2)}", txt)

    def test_step_hold_unresolved_has_no_audit_wording(self):
        # Undecided UNRESOLVED claim
        led_u = Led().unresolved("c1", T0, OWNER)
        led_u.rows[0]["data"].update(critical=True, downstream="implement")
        res_u, _ = self.call(led_u, now=T0 + 100)
        self.assertEqual((res_u["decision"], res_u["kind"]), ("deny", "step_hold"))
        self.assertNotIn("let its audit pass", res_u["text"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_step.py deny system is None (no user-only copy); the no-wording check reads `or ""`;
        # failure was "TypeError/AttributeError: NoneType has no attribute lower / not iterable"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; action: test edited.
        self.assertNotIn("let its audit pass", (res_u["system"] or ""))
        self.assertIn("record a decision for it at your next stop", res_u["text"])
        for opt in ("fix-full", "fix-staged", "hold-step"):
            self.assertIn(opt, res_u["text"])
        self.assertIn("register a replacement claim through claim-audit-dispatcher", res_u["text"])
        self.assertIn("hold_until", res_u["text"])
        self.assertIn("claim_funnel.py status", res_u["text"])
        self.assertNotIn(".claim-gates-off", res_u["text"])

        # Undecided ORPHANED claim (never-dispatched)
        led_o = Led().registered("c1", T0, OWNER, critical=True, downstream="implement")
        res_o, _ = self.call(led_o, now=T0 + S.const("T1_idle_s") + 50)
        self.assertEqual((res_o["decision"], res_o["kind"]), ("deny", "step_hold"))
        self.assertNotIn("let its audit pass", res_o["text"])
        for opt in ("fix-full", "fix-staged", "hold-step", "re-audit"):
            self.assertIn(opt, res_o["text"])
        self.assertIn("register a replacement claim through claim-audit-dispatcher", res_o["text"])

    def test_other_step_wait_paths_use_schema_text(self):
        # Unexpired fold passed directly with PENDING + vote:true after T2 elapsed -> no variant applies -> schema step_wait verbatim
        t2 = S.const("T2_round_s")
        led = Led().pending("c1", T0, OWNER, critical=True, downstream="implement")
        now_past = T0 + 1 + t2 + 10
        stale_fold = F.fold(led.rows, T0 + 10)
        self.assertEqual(stale_fold.claims["c1"].state, "PENDING")
        res, _ = self.call(led, now=now_past, fold=stale_fold)
        self.assertEqual((res["decision"], res["kind"]), ("deny", "step_wait"))
        cause, fix = S.schema()["deny_text"]["step_wait"]
        self.assertIn(cause, res["text"])
        self.assertIn(f"NEXT: {fix}", res["text"])

    def test_seatless_pending_round2_unresolved_at_t2(self):
        t2 = S.const("T2_round_s")
        led = self.seatless_pending("c1", T0, rnd=2)
        f1 = F.fold(led.rows, T0 + 10)
        c1 = f1.claims["c1"]
        self.assertEqual((c1.state, c1.round), ("PENDING", 2))
        self.assertFalse(c1.votes.get(2))
        self.assertFalse(F.Fold.decision_open(c1))

        end_r2 = c1.opened[2] + t2
        f2 = F.fold(led.rows, end_r2 + 1)
        c2 = f2.claims["c1"]
        self.assertEqual(c2.state, "UNRESOLVED")
        self.assertTrue(F.Fold.decision_open(c2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
