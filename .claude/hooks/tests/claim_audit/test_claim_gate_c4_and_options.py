#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
dispatch gate C4 open debt (`round_cap`), C9 lifetime (`lifetime_cap`), per-owner C2, withdraw, edit window, materiality, C5 lineage, and `_launch` at cap.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_gate_c4_and_options.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_gate_c4_and_options.py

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

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION = "s1"
MAIN = f"{SESSION}:main"
AGENT1 = f"{SESSION}:a1"
AGENT2 = f"{SESSION}:a2"
NOW = 10_000.0
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
FINDING = {"scope": "premise", "impact": "part", "cost": "M"}


def entry(**kw):
    e = {
        "label": "l1",
        "claim": "alpha beta gamma delta epsilon zeta eta theta iota kappa",
        "claim_kind": "other",
        "criticality": "routine",
        "irreversible_downstream": False,
        "downstream_agent": "none",
        "evidence": ["cmd:pytest -q"],
    }
    e.update(kw)
    return e


def skill(entries, **kw):
    p = {
        "session_id": SESSION,
        "tool_use_id": "t1",
        "tool_name": "Skill",
        "tool_input": {
            "skill": "claim-audit",
            "args": entries if isinstance(entries, str) else json.dumps(entries),
        },
    }
    p.update(kw)
    return p


def agent(entries, agent_id=None, **kw):
    p = {
        "session_id": SESSION,
        "tool_use_id": "t1",
        "tool_name": "Agent",
        "tool_input": {
            "subagent_type": "claim-audit-dispatcher",
            "prompt": entries if isinstance(entries, str) else json.dumps(entries),
        },
    }
    if agent_id is not None:
        p["agent_id"] = agent_id
    p.update(kw)
    return p


def launch_call(led, ids, rnd=1, launcher="claim-audit-dispatcher", agent_id="d1", **kw):
    prompt = R.reviewer_prompt([led.fold().dossier(cid) for cid in ids], rnd)
    p = {
        "session_id": SESSION,
        "tool_use_id": "t-launch",
        "tool_name": "Agent",
        "agent_id": agent_id,
        "agent_type": launcher,
        "tool_input": {"subagent_type": "claim-reviewer", "prompt": prompt},
    }
    p.update(kw)
    return p


class Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid=None, /, owner=MAIN, at=None, **data):
        seq = len(self.rows) + 1
        self.rows.append({
            "v": 2,
            "seq": seq,
            "at": (NOW - 500.0 + 0.1 * seq) if at is None else at,
            "kind": kind,
            "claim_id": cid,
            "owner": owner,
            "data": data,
        })
        return self

    def declare(self, cid="c1", label="l1", owner=MAIN, text="alpha beta gamma delta epsilon zeta eta theta iota kappa",
                ev=("cmd:pytest -q",), downstream="none", task="t1", **kw):
        return self.add(
            "declared", cid, owner=owner, text=text, evidence=list(ev),
            claim_kind=kw.pop("claim_kind", "other"), label=label,
            downstream=downstream, task=task, **kw,
        )

    def dispatch(self, cid="c1", owner=MAIN, rnd=1):
        return self.add("dispatched", cid, owner=owner, round=rnd)

    def vote_launch(self, cid="c1", owner=MAIN, rnd=1, rev=1):
        return self.add(
            "reviewer_launched", cid, owner=owner, round=rnd, revision=rev,
            launcher="claim-audit-dispatcher", vote=True,
        )

    def verdicts(self, cid, vs, owner=MAIN, rnd=1, rev=1, finding=FINDING):
        for i, v in enumerate(vs):
            d = {"round": rnd, "revision": rev, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = finding
            self.add("verdict", cid, owner=owner, **d)
        return self

    def passed(self, cid="c1", label="l1", owner=MAIN, text=None, **kw):
        if text is not None:
            kw["text"] = text
        self.declare(cid, label, owner=owner, **kw)
        self.dispatch(cid, owner=owner)
        self.vote_launch(cid, owner=owner)
        return self.verdicts(cid, ["CONFIRM"] * S.const("quorum"), owner=owner)

    def failed(self, cid="c1", label="l1", owner=MAIN, text=None, **kw):
        if text is not None:
            kw["text"] = text
        self.declare(cid, label, owner=owner, **kw)
        self.dispatch(cid, owner=owner)
        self.vote_launch(cid, owner=owner)
        return self.verdicts(cid, ["REFUTE"] * S.const("quorum"), owner=owner)

    def refusals(self, n, owner=MAIN, kind="entry"):
        for i in range(n):
            self.add("reg_denied", None, owner=owner, kind=kind, call=f"ref-{owner}-{i}")
        return self

    def fold(self, now=NOW):
        return F.fold(self.rows, now)


def decide(payload, led=None, root=None, env=PROVE):
    led = led or Led()
    return G.gate_decision(payload, led.rows, led.fold(), NOW, {}, root=root, env=env)


def kinds(specs):
    return [s[0] for s in specs]


def by_id_prompt(led, ids):
    f = led.fold()
    return "```json\n" + json.dumps([{"claim_id": c} for c in ids]) + "\n```\n\n" + "\n\n".join(
        R.reviewer_block(f.dossier(c)) for c in ids
    )


class TestClaimGateC4AndOptions(unittest.TestCase):
    def test_spent_c2_round_cap_still_refused(self):
        c4 = S.const("C4_rounds_per_owner")
        c2 = S.const("C2_validation_denies")

        with self.subTest(case="spent_c2_still_refused_round_cap"):
            led = Led()
            for i in range(c4):
                led.declare(f"c{i + 1}", f"l{i + 1}", owner=AGENT1, text=f"open claim {i + 1}").dispatch(f"c{i + 1}", owner=AGENT1)
            led.declare("c20", "l20", owner=AGENT1, text="capped claim")
            led.refusals(c2, owner=AGENT1)
            r, specs = decide(agent([{"claim_id": "c20"}], agent_id="a1"), led)
            self.assertEqual((r["decision"], r["kind"]), ("deny", "round_cap"))
            self.assertEqual(kinds(specs), ["reg_denied"])
            self.assertEqual(specs[0][3]["kind"], "round_cap")
            self.assertNotIn("ceiling", kinds(specs))
            self.assertNotIn("bypass", kinds(specs))

        with self.subTest(case="owner_a_spent_c2_does_not_bypass_owner_b"):
            led = Led().refusals(c2, owner=AGENT1)
            # Owner A's counted refusal is bypassed
            r_a, sp_a = decide(agent([entry(claim="<bad")], agent_id="a1"), led)
            self.assertEqual((r_a["decision"], kinds(sp_a)), ("allow", ["bypass"]))
            # Owner B's counted refusal is still denied
            r_b, sp_b = decide(agent([entry(claim="<bad")], agent_id="a2"), led)
            self.assertEqual((r_b["decision"], r_b["kind"], kinds(sp_b)), ("deny", "entry", ["reg_denied"]))

    def test_lifetime_cap_agent_only(self):
        c9 = S.const("C9_rounds_lifetime")
        with self.subTest(case="agent_at_c9_refused_even_with_zero_debt"):
            led = Led()
            for i in range(c9):
                led.passed(f"p{i + 1}", f"lp{i + 1}", owner=AGENT1, task="t1", text=f"passed claim {i + 1}")
            led.declare("c_next", "lnext", owner=AGENT1, task="t1", text="next claim")
            led.refusals(S.const("C2_validation_denies"), owner=AGENT1)
            self.assertEqual(led.fold().debt.get((AGENT1, "t1"), 0), 0)
            self.assertEqual(led.fold().lifetime.get((AGENT1, "t1")), c9)
            r, specs = decide(agent(by_id_prompt(led, ["c_next"]), agent_id="a1"), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "lifetime_cap", ["reg_denied"]))
            self.assertEqual(specs[0][3]["kind"], "lifetime_cap")

        with self.subTest(case="agent_different_task_allowed"):
            led = Led()
            for i in range(c9):
                led.passed(f"p{i + 1}", f"lp{i + 1}", owner=AGENT1, task="t1", text=f"passed claim {i + 1}")
            led.declare("c_t2", "lt2", owner=AGENT1, task="t2", text="other task claim")
            r, specs = decide(agent(by_id_prompt(led, ["c_t2"]), agent_id="a1"), led)
            self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched"]))

        with self.subTest(case="main_exempt_at_c9"):
            led = Led()
            for i in range(c9 + 2):
                led.passed(f"m{i + 1}", f"lm{i + 1}", owner=MAIN, task="t1", text=f"main claim {i + 1}")
            led.declare("c_m", "lcm", owner=MAIN, task="t1", text="main next claim")
            r, specs = decide(skill(by_id_prompt(led, ["c_m"])), led)
            self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched"]))

    def test_c9_handoff_no_launder(self):
        c9 = S.const("C9_rounds_lifetime")
        led = Led()
        for i in range(c9 - 1):
            led.passed(f"p{i + 1}", f"lp{i + 1}", owner=AGENT1, task="t1", text=f"passed {i + 1}")
        # 24th round on AGENT1 (t1), handed off to main via R1/R5 -> debt moves to main, lifetime stays 24 on AGENT1
        led.declare("c_hand", "lhand", owner=AGENT1, task="t1", text="handed claim")
        led.dispatch("c_hand", owner=AGENT1)
        led.vote_launch("c_hand", owner=AGENT1)
        led.verdicts("c_hand", ["REFUTE", "REFUTE"], owner=AGENT1)
        led.add("hold_opened_author", None, owner=AGENT1)
        led.add("handed_to_main", None, owner=AGENT1, cause="ceiling")
        # Agent's new claim in t1 has audit_owner = AGENT1, lifetime = 24 -> refused even if main dispatches it
        led.declare("c_new", "lnew", owner=AGENT1, task="t1", text="new agent claim after handoff")
        f = led.fold()
        self.assertEqual(f.lifetime.get((AGENT1, "t1")), c9)
        self.assertEqual(f.claims["c_hand"].audit_owner, MAIN)
        self.assertEqual(f.claims["c_new"].audit_owner, AGENT1)

        r_new_agent, sp1 = decide(agent(by_id_prompt(led, ["c_new"]), agent_id="a1"), led)
        self.assertEqual((r_new_agent["decision"], r_new_agent["kind"], kinds(sp1)), ("deny", "lifetime_cap", ["reg_denied"]))
        r_new_main, sp2 = decide(skill(by_id_prompt(led, ["c_new"])), led)
        self.assertEqual((r_new_main["decision"], r_new_main["kind"], kinds(sp2)), ("deny", "lifetime_cap", ["reg_denied"]))

        # A fix successor of a handed-off claim inherits main audit_owner, so main is not blocked by C9
        led.add("decision", "c_hand", owner=MAIN, chosen="fix-full")
        led.declare("c_fix", "lfix", owner=AGENT1, task="t1", text="fix for handed claim", succeeds="c_hand")
        self.assertEqual(led.fold().claims["c_fix"].audit_owner, MAIN)
        r_fix, sp3 = decide(skill(by_id_prompt(led, ["c_fix"])), led)
        self.assertEqual((r_fix["decision"], kinds(sp3)), ("allow", ["dispatched"]))

    def test_withdraw_never_judged_only(self):
        with self.subTest(case="registered_withdraw_allowed"):
            led = Led().declare("c1", "l1", owner=AGENT1)
            r, specs = decide(agent([{"claim_id": "c1", "label": "l1", "withdraw": {"reason": "no longer needed"}}], agent_id="a1"), led)
            self.assertEqual((r["decision"], kinds(specs)), ("allow", ["withdrawn"]))
            self.assertEqual(specs[0][1], "c1")
            self.assertEqual(specs[0][3], {"reason": "no longer needed"})

        with self.subTest(case="judged_fail_withdraw_refused_entry"):
            led = Led().failed("c1", "l1", owner=AGENT1)
            r, specs = decide(agent([{"claim_id": "c1", "withdraw": {"reason": "try hide fail"}}], agent_id="a1"), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "entry", ["reg_denied"]))

        with self.subTest(case="amended_after_judged_history_refused_entry"):
            led = Led().failed("c1", "l1", owner=AGENT1)
            led.add("amended", "c1", owner=AGENT1, text="new text", evidence=["cmd:pytest -q"], reason="revised")
            r, specs = decide(agent([{"claim_id": "c1", "withdraw": {"reason": "rev1 was judged"}}], agent_id="a1"), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "entry", ["reg_denied"]))

        with self.subTest(case="withdraw_carrying_predecessor_charge_refused"):
            led = Led().failed("p1", "lp1", owner=AGENT1, task="t1")
            led.add("decision", "p1", owner=MAIN, chosen="fix-full")
            led.declare("s1", "ls1", owner=AGENT1, task="t1", text="successor fix text", succeeds="p1")
            r, specs = decide(agent([{"claim_id": "s1", "withdraw": {"reason": "drop carried"}}], agent_id="a1"), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "entry", ["reg_denied"]))

        with self.subTest(case="withdraw_with_extra_claim_key_refused_entry"):
            led = Led().declare("c1", "l1", owner=AGENT1)
            bad = {"claim_id": "c1", "label": "l1", "claim": "extra field", "withdraw": {"reason": "moot"}}
            r, specs = decide(agent([bad], agent_id="a1"), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "entry", ["reg_denied"]))

        with self.subTest(case="a6r6_claims_yaml_withdraw_plus_new_entry"):
            with tempfile.TemporaryDirectory() as td:
                root = os.path.realpath(td)
                claims_dir = os.path.join(root, ".laiath", "tasks", "t1", "claims")
                os.makedirs(claims_dir, exist_ok=True)
                rel = ".laiath/tasks/t1/claims/red-team-wd.yaml"
                with open(os.path.join(root, rel), "w", encoding="utf-8") as fh:
                    fh.write(
                        "claims:\n"
                        "  - claim_id: c1\n"
                        "    label: wd-lbl\n"
                        "    withdraw:\n"
                        '      reason: "superseded before review"\n'
                        "  - claim: \"fresh claim after withdrawing c1\"\n"
                        "    label: new-lbl\n"
                        "    claim_kind: other\n"
                        "    criticality: routine\n"
                        "    irreversible_downstream: false\n"
                        "    downstream_agent: none\n"
                        "    evidence:\n"
                        "      - \"cmd:pytest -q\"\n"
                    )
                led = Led().declare("c1", "wd-lbl", owner=AGENT1, task=".laiath/tasks/t1")
                p = agent(f"CLAIMS-YAML: {rel}", agent_id="a1", agent_type="red-team")
                r, specs = decide(p, led, root=root)
                self.assertEqual(r["decision"], "allow")
                self.assertIn("updated_input", r)
                self.assertEqual(kinds(specs), ["withdrawn", "declared"])
                self.assertEqual(specs[0][1], "c1")
                self.assertEqual(specs[0][3], {"reason": "superseded before review"})
                self.assertEqual(specs[1][3]["task"], ".laiath/tasks/t1")

    def test_withdraw_pending_voids_round(self):
        led = Led().declare("c1", "l1", owner=AGENT1, task="t1").dispatch("c1", owner=AGENT1).vote_launch("c1", owner=AGENT1)
        r, specs = decide(agent([{"claim_id": "c1", "withdraw": {"reason": "withdrawn mid-round"}}], agent_id="a1"), led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["withdrawn"]))
        rows_after = L.pseudo_rows(led.rows, specs, NOW)
        f = F.fold(rows_after, NOW)
        c = f.claims["c1"]
        self.assertEqual((c.state, c.cause, c.round_void), ("CORRECTED", "withdrawn", True))
        self.assertEqual(f.debt.get((AGENT1, "t1"), 0), 0)
        self.assertEqual(f.lifetime.get((AGENT1, "t1")), 1)
        # Late vote on voided round changes nothing
        late_rows = rows_after + [{
            "v": 2, "seq": len(rows_after) + 1, "at": NOW + 5, "kind": "verdict", "claim_id": "c1",
            "owner": AGENT1, "data": {"round": 1, "revision": 1, "seat": "s0", "verdict": "CONFIRM", "prompt_ok": True},
        }]
        f_late = F.fold(late_rows, NOW + 5)
        self.assertEqual((f_late.claims["c1"].state, f_late.claims["c1"].cause), ("CORRECTED", "withdrawn"))

    def test_withdraw_foreign_refused(self):
        led = Led().declare("c1", "l1", owner=AGENT1)
        for caller_name, payload in (
            ("other_agent", agent([{"claim_id": "c1", "withdraw": {"reason": "steal"}}], agent_id="a2")),
            ("main_on_agent_claim", skill([{"claim_id": "c1", "withdraw": {"reason": "main withdraw"}}])),
        ):
            with self.subTest(caller=caller_name):
                r, specs = decide(payload, led)
                self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "entry", ["reg_denied"]))

    def test_amend_pending_refused(self):
        led = Led().declare("c1", "l1", owner=MAIN).dispatch("c1", owner=MAIN)
        e = dict(entry(claim="completely rewritten pending claim text", amendment={"reason": "fix while pending"}), claim_id="c1")
        r, specs = decide(skill([e]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "amend_pending", ["reg_denied"]))
        self.assertEqual(specs[0][3]["kind"], "amend_pending")
        # Identical resubmission of PENDING remains not_registered
        r_same, specs_same = decide(skill([entry()]), led)
        self.assertEqual((r_same["decision"], r_same["kind"], kinds(specs_same)), ("deny", "not_registered", ["reg_denied"]))

    def test_amend_decided_refused_unless_fix(self):
        def awaiting_with(chosen):
            led = Led().failed("c1", "l1", owner=MAIN, downstream="implement")
            led.add("handed_to_main", "c1", owner=MAIN, cause="main-stop")
            if chosen:
                led.add("decision", "c1", owner=MAIN, chosen=chosen, downstream_type="implement")
            return led

        amend_entry = dict(entry(
            claim="completely rewritten claim text after decision",
            downstream_agent="implement",
            amendment={"reason": "material rewrite"},
        ), claim_id="c1")

        r_hold, sp_hold = decide(skill([amend_entry]), awaiting_with("hold-step"))
        self.assertEqual((r_hold["decision"], r_hold["kind"], kinds(sp_hold)), ("deny", "amend_decided", ["reg_denied"]))

        for ok_dec in ("fix-full", "fix-staged", ""):
            with self.subTest(decided=ok_dec or "undecided"):
                r_ok, sp_ok = decide(skill([amend_entry]), awaiting_with(ok_dec))
                self.assertEqual((r_ok["decision"], r_ok["kind"], kinds(sp_ok)), ("deny", "amended", ["amended"]))

    def test_succeeds_chain_over_c5_refused(self):
        c5 = S.const("C5_lineage_cap")
        with self.subTest(case="supersedes_of_pass_counting_succeeds_refused_at_cap"):
            led = Led().failed("p0", "lp0", owner=MAIN, downstream="implement")
            led.add("decision", "p0", owner=MAIN, chosen="fix-full")
            led.passed("c1", "lc1", owner=MAIN, text="first fix successor claim", downstream="implement", succeeds="p0")
            self.assertEqual(led.fold().claims["c1"].lineage_len, 1)
            led.passed("c2", "lc2", owner=MAIN, text="second superseded claim", downstream="implement", supersedes="c1", reason="c1 was wrong")
            self.assertEqual(led.fold().claims["c2"].lineage_len, c5)
            r, specs = decide(
                skill([entry(label="lc3", claim="third link over c5 cap", downstream_agent="implement",
                             supersedes="c2", reason_pass_wrong="c2 was wrong")]),
                led,
            )
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "lineage_cap", ["lineage_cap"]))

        with self.subTest(case="auto_link_candidate_at_cap_skipped_registers_new"):
            led = Led().failed("p0", "lp0", owner=MAIN, downstream="implement")
            led.add("decision", "p0", owner=MAIN, chosen="fix-full")
            led.passed("c1", "lc1", owner=MAIN, text="first fix successor claim", downstream="implement", succeeds="p0")
            led.failed("c2", "lc2", owner=MAIN, text="second link claim that failed", downstream="implement", supersedes="c1", reason="c1 was wrong")
            led.add("handed_to_main", "c2", owner=MAIN, cause="main-stop")
            led.add("decision", "c2", owner=MAIN, chosen="fix-full")
            self.assertEqual(led.fold().claims["c2"].lineage_len, c5)
            r, specs = decide(
                skill([entry(label="fresh-new", claim="fresh standalone claim at cap", downstream_agent="implement")]),
                led,
            )
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "registered", ["declared"]))
            self.assertNotIn("succeeds", specs[0][3])

    def test_closed_text_names_refuted(self):
        led = Led().failed("c1", "l1", owner=MAIN)
        led.add("handed_to_main", "c1", owner=MAIN, cause="main-stop")
        led.add("decision", "c1", owner=MAIN, chosen="refute",
                options=[{"option": "refute", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True, "reason": "disproved"}])
        self.assertEqual(led.fold().claims["c1"].state, "REFUTED")
        r, specs = decide(skill([dict(entry(claim="reopen refuted claim", amendment={"reason": "try"}), claim_id="c1")]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "closed", ["reg_denied"]))
        self.assertIn("REFUTED", S.schema()["deny_text"]["closed"][0])
        self.assertIn("REFUTED", r["text"])

    def test_non_material_successor_refused(self):
        t10 = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        t11 = t10 + " lambda"
        t_mat = "completely distinct fix statement with new assertions"

        with self.subTest(case="non_material_amend_of_judged_claim_refused"):
            led = Led().failed("c1", "l1", owner=MAIN, text=t10, ev=("a.py", "b.py"))
            r_jac, sp_jac = decide(skill([dict(entry(claim=t11, evidence=["b.py", "a.py"], amendment={"reason": "reword"}), claim_id="c1")]), led)
            self.assertEqual((r_jac["decision"], r_jac["kind"], kinds(sp_jac)), ("deny", "not_material", ["reg_denied"]))
            r_crit, sp_crit = decide(skill([dict(entry(claim=t10, evidence=["b.py", "a.py"], criticality="critical", amendment={"reason": "raise"}), claim_id="c1")]), led)
            self.assertEqual((r_crit["decision"], r_crit["kind"], kinds(sp_crit)), ("deny", "not_material", ["reg_denied"]))
            r_ok, sp_ok = decide(skill([dict(entry(claim=t_mat, evidence=["a.py", "b.py"], amendment={"reason": "real fix"}), claim_id="c1")]), led)
            self.assertEqual((r_ok["decision"], r_ok["kind"], kinds(sp_ok)), ("deny", "amended", ["amended"]))

        with self.subTest(case="evidence_hash_change_makes_amend_material"):
            with tempfile.TemporaryDirectory() as td:
                root = os.path.realpath(td)
                ev_path = os.path.join(root, "mod.py")
                with open(ev_path, "w", encoding="utf-8") as fh:
                    fh.write("v1\n")
                led = Led().failed("c1", "l1", owner=MAIN, text=t10, ev=("mod.py",), evidence_hash=S.evidence_hashes(["mod.py"], root))
                with open(ev_path, "w", encoding="utf-8") as fh:
                    fh.write("v2 changed content\n")
                r, specs = decide(
                    skill([dict(entry(claim=t10, evidence=["mod.py"], criticality="critical", amendment={"reason": "updated mod.py"}), claim_id="c1")]),
                    led, root=root,
                )
                self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "amended", ["amended"]))

        with self.subTest(case="non_material_succeeds_refused_even_across_main_owner"):
            led = Led().failed("c1", "l1", owner=AGENT1, text=t10, downstream="implement")
            led.add("handed_to_main", "c1", owner=AGENT1, cause="main-stop")
            led.add("decision", "c1", owner=MAIN, chosen="fix-full")
            r_nm, sp_nm = decide(skill([entry(label="fix-lbl", claim=t11, downstream_agent="implement")]), led)
            self.assertEqual((r_nm["decision"], r_nm["kind"], kinds(sp_nm)), ("deny", "not_material", ["reg_denied"]))
            r_ok, sp_ok = decide(skill([entry(label="fix-lbl", claim=t_mat, downstream_agent="implement")]), led)
            self.assertEqual((r_ok["decision"], r_ok["kind"], kinds(sp_ok)), ("deny", "registered", ["declared"]))
            self.assertEqual(sp_ok[0][3].get("succeeds"), "c1")

        with self.subTest(case="non_material_new_entry_against_closed_judged_claim_refused"):
            led = Led().failed("c1", "l1", owner=MAIN, text=t10, downstream="implement", task="")
            led.add("handed_to_main", "c1", owner=MAIN, cause="main-stop")
            led.add("decision", "c1", owner=MAIN, chosen="refute",
                    options=[{"option": "refute", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True, "reason": "false"}])
            r, specs = decide(skill([entry(label="retry-copy", claim=t11, downstream_agent="implement")]), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "not_material", ["reg_denied"]))

    def test_material_not_applied_to_unjudged_predecessor(self):
        t10 = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        t11 = t10 + " lambda"

        with self.subTest(case="unjudged_amend_allowed"):
            led = Led().declare("c1", "l1", owner=MAIN, text=t10)
            r, specs = decide(skill([dict(entry(claim=t10, criticality="critical", amendment={"reason": "mark critical"}), claim_id="c1")]), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "amended", ["amended"]))

        with self.subTest(case="unjudged_fix_full_predecessor_not_refused_not_material"):
            led = Led().declare("c1", "l1", owner=AGENT1, text=t10, downstream="implement", task="")
            led.dispatch("c1", owner=AGENT1)
            led.add("hold_opened_author", None, owner=AGENT1)
            led.add("handed_to_main", None, owner=AGENT1, cause="idle-after-report")
            led.add("decision", "c1", owner=MAIN, chosen="fix-full")
            self.assertTrue(led.fold().never_judged(led.fold().claims["c1"]))
            r, specs = decide(skill([entry(label="succ-lbl", claim=t11, downstream_agent="implement")]), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "registered", ["declared"]))
            self.assertEqual(specs[0][3].get("succeeds"), "c1")

        with self.subTest(case="withdrawn_claim_text_reraised_unchanged_registered"):
            led = Led().declare("c1", "l1", owner=AGENT1, text=t10, downstream="implement", task="")
            led.add("withdrawn", "c1", owner=AGENT1, reason="retracted before judgment")
            self.assertEqual((led.fold().claims["c1"].state, led.fold().claims["c1"].cause), ("CORRECTED", "withdrawn"))
            r, specs = decide(agent([entry(label="re-raised", claim=t10, downstream_agent="implement")], agent_id="a1"), led)
            self.assertEqual(r["decision"], "allow")
            self.assertIn("updated_input", r)
            self.assertEqual(kinds(specs), ["declared"])

    def test_launch_uses_at_cap(self):
        c4 = S.const("C4_rounds_per_owner")
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}

        def cap_led(spent_c2=False):
            led = Led()
            for i in range(c4):
                led.declare(f"c{i + 1}", f"l{i + 1}", owner=AGENT1, text=f"open {i + 1}").dispatch(f"c{i + 1}", owner=AGENT1)
            led.declare("c20", "l20", owner=AGENT1, text="registered at cap")
            if spent_c2:
                led.refusals(S.const("C2_validation_denies"), owner="s1:d1")
            return led

        with self.subTest(row="A_unproved_combo_at_cap_lazy_round1"):
            led = cap_led(spent_c2=False)
            r, specs = decide(launch_call(led, ["c20"], rnd=1), led, env=unprov)
            self.assertEqual((r["decision"], kinds(specs)), ("allow", ["hook_gap"]))
            self.assertEqual(specs[0][3]["kind"], "combo_unproved")
            self.assertNotIn("dispatched", kinds(specs))
            self.assertNotIn("reviewer_launched", kinds(specs))
            self.assertEqual(led.fold().claims["c20"].state, "REGISTERED")

        with self.subTest(row="B_c2_spent_at_cap_still_refused"):
            led_unprov = cap_led(spent_c2=True)
            r_u, sp_u = decide(launch_call(led_unprov, ["c20"], rnd=1), led_unprov, env=unprov)
            self.assertEqual((r_u["decision"], kinds(sp_u)), ("allow", ["hook_gap"]))
            self.assertNotIn("dispatched", kinds(sp_u))
            self.assertNotIn("reviewer_launched", kinds(sp_u))

            led_prov = cap_led(spent_c2=True)
            r_p, sp_p = decide(launch_call(led_prov, ["c20"], rnd=1), led_prov, env=PROVE)
            self.assertEqual((r_p["decision"], r_p["kind"], kinds(sp_p)), ("deny", "round", ["launch_denied"]))
            # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json round deny wording;
            # failure was "'open audit debt' not found in "claim-dispatch-gate: denied (round) — a claim in"; verdict: TEST-WRONG;
            # evidence: SID-009 M1; claim_schema.json:round_cap; action: test edited.
            self.assertIn("open audit rounds", r_p["text"])
            self.assertEqual(led_prov.fold().claims["c20"].state, "REGISTERED")

        with self.subTest(row="C_round2_vote_at_cap_and_c9_not_checked_at_launch"):
            led = Led()
            # Open c_r2 into round 2 (fold-derived, charge_due=True), then fill remaining C4 slots
            led.declare("c_r2", "lr2", owner=AGENT1, text="round 2 claim").dispatch("c_r2", owner=AGENT1)
            for s in ("s0", "s1", "s2"):
                led.add("verdict", "c_r2", owner=AGENT1, round=1, revision=1, seat=s, verdict="INSUFFICIENT",
                        finding=FINDING, prompt_ok=True)
            for i in range(c4 - 1):
                led.declare(f"f{i + 1}", f"lf{i + 1}", owner=AGENT1, text=f"fill {i + 1}").dispatch(f"f{i + 1}", owner=AGENT1)
            f = led.fold()
            self.assertEqual((f.claims["c_r2"].state, f.claims["c_r2"].round, f.claims["c_r2"].charge_due),
                             ("PENDING", 2, True))
            # Pre-seed combo_unproved gap so unproved round-2 vote at cap writes no row at all
            led.add("hook_gap", None, owner=None, kind="combo_unproved", combo="subagent:Agent", slice="S1")
            r_u, sp_u = decide(launch_call(led, ["c_r2"], rnd=2), led, env=unprov)
            self.assertEqual((r_u["decision"], sp_u), ("allow", []))
            f_after = F.fold(L.pseudo_rows(led.rows, sp_u, NOW), NOW)
            self.assertEqual((f_after.claims["c_r2"].state, f_after.claims["c_r2"].charge_due), ("PENDING", True))

            # Proved combo: refused round / round_cap, no reviewer_launched row, stays PENDING with charge_due
            r_p, sp_p = decide(launch_call(led, ["c_r2"], rnd=2), led, env=PROVE)
            self.assertEqual((r_p["decision"], r_p["kind"], kinds(sp_p)), ("deny", "round", ["launch_denied"]))
            self.assertNotIn("reviewer_launched", kinds(sp_p))

            # C9 is NOT checked at launch (round 2 vote allowed when debt < C4 even at C9 lifetime)
            c9 = S.const("C9_rounds_lifetime")
            led_c9 = Led()
            for i in range(c9 - 1):
                led_c9.passed(f"p{i + 1}", f"lp{i + 1}", owner=AGENT1, text=f"c9 fill {i + 1}")
            led_c9.declare("c_r2", "lr2", owner=AGENT1, text="r2 at c9").dispatch("c_r2", owner=AGENT1)
            for s in ("s0", "s1", "s2"):
                led_c9.add("verdict", "c_r2", owner=AGENT1, round=1, revision=1, seat=s, verdict="INSUFFICIENT",
                           finding=FINDING, prompt_ok=True)
            self.assertEqual(led_c9.fold().lifetime.get((AGENT1, "t1")), c9)
            r_c9, sp_c9 = decide(launch_call(led_c9, ["c_r2"], rnd=2), led_c9, env=PROVE)
            self.assertEqual((r_c9["decision"], kinds(sp_c9)), ("allow", ["reviewer_launched"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
