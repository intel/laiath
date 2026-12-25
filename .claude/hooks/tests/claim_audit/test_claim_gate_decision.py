#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_gate.gate_decision` against every row of the S1 outcome table and the deferred backlog items
that S1 closes (R20-A-4, R20-C-5, R21-A-1, R21-A-2, R21-B-1, R21-B-2, R21-B-4, R21-C-2).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_gate_decision.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_gate_decision.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT as REPO  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

sys.path.insert(0, os.path.join(TESTS_DIR, "fixtures", "claim_audit"))      # claim_reference_model, for the differential test

OWNER = "s1:main"
NOW = 1100.0
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}


def entry(**kw):
    e = {"label": "l1", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
         "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
    e.update(kw)
    return e


def skill(entries, **kw):
    p = {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Skill",
         "tool_input": {"skill": "claim-audit", "args": entries if isinstance(entries, str) else json.dumps(entries)}}
    p.update(kw)
    return p


def agent(entries, tool="Agent", **kw):
    p = {"session_id": "s1", "tool_use_id": "t1", "tool_name": tool,
         "tool_input": {"subagent_type": "claim-audit-dispatcher",
                        "prompt": entries if isinstance(entries, str) else json.dumps(entries)}}
    p.update(kw)
    return p


class Led:
    """A ledger of raw rows (the shape `read_rows` returns)."""

    def __init__(self):
        self.rows = []

    def add(self, _k, cid=None, owner=OWNER, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": 1000 + len(self.rows), "kind": _k, "claim_id": cid,
                          "owner": owner, "data": data})
        return self

    def declare(self, cid="c1", label="l1", owner=OWNER, text="the cache is bounded", ev=("cmd:pytest -q",), **kw):
        return self.add("declared", cid, owner=owner, text=text, evidence=list(ev), claim_kind="other", label=label, **kw)

    def dispatch(self, cid="c1", rnd=1):
        return self.add("dispatched", cid, round=rnd)

    def refusals(self, n, kind="entry", owner=OWNER):
        for i in range(n):
            self.add("reg_denied", None, owner=owner, kind=kind, call=f"x{i}")
        return self

    def fold(self):
        return F.fold(self.rows, NOW)


def decide(payload, led=None, ext=None, env=PROVE, ks=None):
    led = led or Led()
    return G.gate_decision(payload, led.rows, led.fold(), NOW, ext or {}, root=None, ks=ks, env=env)


def kinds(specs):
    return [s[0] for s in specs]


def by_id_prompt(led, ids):
    """The by-id dispatch prompt the hooks hand out: a fenced json block with the id array, then the hook-built block of each id."""
    f = led.fold()
    return "```json\n" + json.dumps([{"claim_id": c} for c in ids]) + "\n```\n\n" + "\n\n".join(R.reviewer_block(f.dossier(c)) for c in ids)


class TestRows(unittest.TestCase):
    # ---- registration outcomes -------------------------------------------------------------------------------------
    def test_new_valid_label_denies_with_id_map_and_blocks_and_writes_declared(self):
        r, specs = decide(skill([entry()]))
        self.assertEqual((r["decision"], r["kind"]), ("deny", "registered"))
        self.assertEqual(kinds(specs), ["declared"])
        lines = r["text"].split("\n")
        self.assertTrue(lines[0].startswith("claim-dispatch-gate: denied (registered) \u2014 "), lines[0])
        self.assertIn("l1 -> c1 (REGISTERED)", lines)
        self.assertIn("CLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1", lines)            # the blocks are hook-written files
        self.assertTrue(r["block_files"]["c1"].startswith("--- claim c1 revision 1 ---"))

    def test_two_new_labels_get_two_ids_and_blocks_one_blank_line_apart(self):
        r, specs = decide(skill([entry(), entry(label="l2", claim="a different claim")]))
        self.assertEqual([s[1] for s in specs], ["c1", "c2"])
        self.assertIn(json.dumps([{"claim_id": "c1"}, {"claim_id": "c2"}]), r["text"])
        self.assertEqual(sorted(r["block_files"]), ["c1", "c2"])
        self.assertTrue(r["block_files"]["c2"].startswith("--- claim c2 revision 1 ---"))

    def test_ids_continue_above_the_highest_existing_id(self):          # R21-B-2, R21-C-2
        led = Led().declare("c7", "old").dispatch("c7")
        r, specs = decide(skill([entry(label="new", claim="other text")]), led)
        self.assertEqual(specs[0][1], "c8")
        self.assertIn("new -> c8 (REGISTERED)", r["text"])

    def test_identical_resubmission_of_a_registered_claim_is_unchanged_and_writes_nothing(self):
        r, specs = decide(skill([entry()]), Led().declare())
        self.assertEqual((r["decision"], r["kind"], specs), ("deny", "unchanged", []))
        self.assertIn("l1 -> c1 (REGISTERED)", r["text"])

    def test_identical_plus_new_writes_only_the_new_rows(self):
        r, specs = decide(skill([entry(), entry(label="l2", claim="second claim")]), Led().declare())
        self.assertEqual((r["kind"], kinds(specs), specs[0][1]), ("registered", ["declared"], "c2"))
        self.assertIn("l1 -> c1 (REGISTERED)", r["text"])

    def test_valid_amendment_writes_amended_and_shows_the_new_revision(self):
        r, specs = decide(skill([entry(claim="the cache is bounded at 10", amendment={"reason": "added the bound"})]),
                          Led().declare())
        self.assertEqual((r["kind"], kinds(specs)), ("amended", ["amended"]))
        self.assertTrue(r["block_files"]["c1"].startswith("--- claim c1 revision 2 ---"))

    def test_amendment_without_reason_is_refused_amend_no_reason(self):
        r, specs = decide(skill([entry(claim="changed text")]), Led().declare())
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "amend_no_reason", ["reg_denied"]))

    def test_identical_resubmission_of_a_pending_claim_is_not_registered_and_counts(self):
        led = Led().declare().dispatch()
        r, specs = decide(skill([entry()]), led)
        self.assertEqual((r["kind"], specs[0][0], specs[0][3]["kind"]), ("not_registered", "reg_denied", "not_registered"))
        self.assertIn("l1 -> c1 (PENDING)", r["text"])

    def test_supersede_of_own_pass_writes_declared_and_pass_superseded(self):
        led = Led().declare().dispatch()
        for seat in ("s0", "s1", "s2"):
            led.add("verdict", "c1", round=1, seat=seat, verdict="CONFIRM", prompt_ok=True, revision=1)
        self.assertEqual(led.fold().claims["c1"].state, "PASS")
        r, specs = decide(skill([entry(label="l2", claim="the follow-up claim", supersedes="c1", reason_pass_wrong="it was wrong")]), led)
        self.assertEqual((r["kind"], kinds(specs)), ("superseded", ["declared", "pass_superseded"]))

    def test_third_supersede_in_a_lineage_is_lineage_cap_and_counts(self):
        led = Led().declare()
        led.rows[0]["data"]["lineage_len"] = 2
        led.dispatch()
        for seat in ("s0", "s1", "s2"):
            led.add("verdict", "c1", round=1, seat=seat, verdict="CONFIRM", prompt_ok=True, revision=1)
        f = led.fold()
        f.claims["c1"].lineage_len = S.const("C5_lineage_cap")
        r, specs = G.gate_decision(skill([entry(label="l2", claim="third link", supersedes="c1", reason_pass_wrong="it was wrong")]),
                                   led.rows, f, NOW, {}, env=PROVE)
        self.assertEqual((r["kind"], kinds(specs)), ("lineage_cap", ["lineage_cap"]))

    def test_ext_ref_unreadable_is_refused_with_a_gap_row(self):
        r, specs = decide(skill([entry(ext_ref="other:c1", reason_pass_wrong="the old claim was wrong")]), ext={"other:c1": (None, None, "no_ledger")})
        self.assertEqual((r["kind"], kinds(specs)), ("ext_ref", ["hook_gap", "reg_denied"]))
        self.assertEqual(specs[0][3], {"kind": "ext_ref_unreadable", "what": "no_ledger", "slice": "S1"})

    def test_fourth_amendment_first_time_is_rev_exhausted_row_not_counted_then_counted(self):
        led = Led().declare()
        for i in range(S.const("C7_amend_cap")):
            led.add("amended", "c1", text=f"v{i + 2}", reason="r", evidence=["cmd:pytest -q"])
        e = entry(claim="v-final", amendment={"reason": "again"})
        r, specs = decide(skill([e]), led)
        self.assertEqual((r["kind"], kinds(specs)), ("rev_exhausted", ["rev_exhausted"]))
        led.add("rev_exhausted", "c1", revision=4)
        r2, specs2 = decide(skill([e]), led)
        self.assertEqual((r2["kind"], kinds(specs2), specs2[0][3]["kind"]), ("rev_exhausted", ["reg_denied"], "rev_exhausted"))

    def test_entry_guard_kinds(self):
        cases = {
            "entry": "not json at all",
            "batch": [],
            "mixed": [entry(), {"claim_id": "c1"}],
        }
        for kind, arg in cases.items():
            r, specs = decide(skill(arg))
            self.assertEqual((r["decision"], r["kind"], specs[0][0]), ("deny", kind, "reg_denied"), kind)
        r, _ = decide(skill([entry(), entry()]))                         # same label twice
        self.assertEqual(r["kind"], "label")
        r, _ = decide(agent([entry(label="l2")], agent_id="a2"), Led().declare(owner="s1:a1"))       # same text, evidence and downstream, other label, another author
        self.assertEqual(r["kind"], "duplicate")
        r, _ = decide(skill([entry(label="  ")]))
        self.assertEqual(r["kind"], "label")
        r, _ = decide(skill([entry(claim="<starts with an angle")]))
        self.assertEqual(r["kind"], "entry")

    def test_closed_claim_by_id_is_refused_closed_even_when_identical(self):    # R20-A-4,
        led = Led().declare().dispatch()
        for seat in ("s0", "s1", "s2"):
            led.add("verdict", "c1", round=1, seat=seat, verdict="CONFIRM", prompt_ok=True, revision=1)
        self.assertEqual(led.fold().claims["c1"].state, "PASS")
        r, _ = decide(skill([dict(entry(), claim_id="c1")]), led)
        self.assertEqual(r["kind"], "closed")

    def test_label_and_claim_text_caps_r21_b1(self):
        r, _ = decide(skill([entry(label="x" * 401)]))
        self.assertEqual(r["kind"], "entry")
        self.assertIn("longer than", r["text"])

    def test_fa1_a_label_of_the_form_c_number_is_denied(self):
        for bad in ("c3", "c12", " c3 "):
            r, specs = decide(skill([entry(label=bad)]))
            self.assertEqual((r["decision"], specs[0][0]), ("deny", "reg_denied"), bad)
            self.assertIn("must not look like a claim id", r["text"], bad)
        r, specs = decide(skill([entry(label="dstream-a")]))
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "registered", ["declared"]))
        self.assertNotIn("must not look like a claim id", r["text"])
        for ok in ("c", "cx3", "c3a", "dstream-c3"):                    # only the whole-label form c<number> is a claim id
            r, _ = decide(skill([entry(label=ok)]))
            self.assertEqual(r["kind"], "registered", ok)

    # ---- second dispatch -------------------------------------------------------------------------------------------
    def test_eligible_second_dispatch_allows_and_writes_dispatched_second(self):
        led = Led().declare()
        r, specs = decide(skill(by_id_prompt(led, ["c1"])), led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched"]))
        self.assertTrue(specs[0][3]["second"])

    def test_eligible_second_dispatch_in_an_unproved_combination_writes_no_round(self):
        # BD-2: an unproved combination changes no claim state; main:Skill and subagent:Agent are proved by default
        led = Led().declare()
        r, specs = decide(skill(by_id_prompt(led, ["c1"])), led, env={})
        self.assertEqual(kinds(specs), ["dispatched"])
        led_live = Led().declare(owner="s1:a")
        self.assertEqual(kinds(decide(agent(by_id_prompt(led_live, ["c1"]), agent_id="a"), led_live, env={})[1]), ["dispatched"])
        led = Led().declare(owner="s1:a")
        r, specs = decide(agent(by_id_prompt(led, ["c1"]), agent_id="a"), led, env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"})
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["hook_gap"]))

    def test_bd2_unproved_id_dispatch_opens_no_round_and_the_claim_stays_registered(self):
        """BD-2 / NF-02 ( case 1): under unproved fallback (`_CLAIM_TEST_UNPROVE`), a subagent's by-id call whose prompt holds
        only the id array plus YAML writes no `dispatched` row, so no round opens that nobody can run."""
        led = Led().declare(owner="s1:a1")
        prompt = json.dumps([{"claim_id": "c1"}]) + "\n\nclaims:\n  - claim: the cache is bounded\n    label: l1\n"
        for gap_seen in (False, True):
            r, specs = decide(agent(prompt, agent_id="a1"), led, env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"})
            self.assertEqual(r["decision"], "allow")
            self.assertNotIn("dispatched", kinds(specs))
            led.rows += [{"seq": len(led.rows) + 1, "at": 1050, "kind": k, "claim_id": c, "owner": o, "data": d} for k, c, o, d, _a in specs]
            self.assertEqual(led.fold().claims["c1"].state, "REGISTERED", gap_seen)

    def test_rcs1b_proved_id_dispatch_without_the_blocks_is_denied_blocks_missing(self):
        """a proved by-id call must carry the hook-built block of every id; otherwise deny `blocks_missing` with the prompt
        to use (the id array, then the blocks) and open no round."""
        led = Led().declare()
        for payload in (skill([{"claim_id": "c1"}]), agent([{"claim_id": "c1"}])):
            r, specs = decide(payload, led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "blocks_missing", ["reg_denied"]))
            self.assertEqual(specs[0][3]["kind"], "blocks_missing")
            self.assertEqual(r["block_files"], {"c1": R.reviewer_block(led.fold().dossier("c1"))})     # rewritten by the shell
            self.assertIn('{"claim_id": "c1"}', r["text"])
            self.assertIn("CLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1", r["text"])
        r, specs = decide(agent(by_id_prompt(led, ["c1"])), led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched"]))

    def test_rcs1b_an_updated_input_proved_combination_still_needs_the_blocks(self):
        """the S7 update proof (`updated_input_proved`) no longer waives the blocks of a by-id call."""
        led = Led().declare()
        env = dict(PROVE, CLAIM_GATE_PROVE_UPDATE="main:Agent")
        r, specs = decide(agent([{"claim_id": "c1"}]), led, env=env)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "blocks_missing", ["reg_denied"]))

    def test_second_dispatch_refusals_check_identity_before_state(self):
        led = Led().declare("c1").declare("c2", "l2", text="t2").declare("c3", "l3", owner="s1:other", text="t3").dispatch("c2")
        r, specs = decide(skill([{"claim_id": "c9"}]), led)
        self.assertEqual((r["kind"], specs[0][3]["kind"]), ("unknown_id", "unknown_id"))
        r, _ = decide(agent([{"claim_id": "c1"}, {"claim_id": "c3"}], agent_id="a"), led, env=PROVE)
        self.assertEqual(r["kind"], "owner")
        other = Led().declare("c3", "l3", owner="s1:other", text="t3")
        r, _ = decide(skill(by_id_prompt(other, ["c3"])), other)
        self.assertEqual(r["decision"], "allow")                            # main may dispatch any id
        r, specs = decide(skill([{"claim_id": "c1"}, {"claim_id": "c2"}]), led)
        self.assertEqual((r["kind"], kinds(specs)), ("no_eligible", ["reg_denied"]))
        self.assertIn("l2 -> c2 (PENDING)", r["text"])                            # the state of each id with the exit

    def _led_at_the_cap(self, owner=OWNER):
        led = Led()
        for i in range(S.const("C4_rounds_per_owner")):
            led.declare(f"c{i + 1}", f"l{i}", owner=owner, text=f"t{i}").dispatch(f"c{i + 1}")
        led.add("declared", "c20", owner=owner, text="t-last", evidence=["cmd:pytest -q"], claim_kind="other", label="last")
        return led

    def test_round_cap_dispatch_by_main_at_the_cap_is_denied_with_reg_denied_row(self):
        # a registered id at C4 debt is refused `round_cap`; it stays REGISTERED with no ORPHANED row
        cap = S.const("C4_rounds_per_owner")
        led = self._led_at_the_cap()
        r, specs = decide(skill([{"claim_id": "c20"}]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "round_cap", ["reg_denied"]))
        self.assertEqual(specs[0][3]["kind"], "round_cap")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json round_cap cause says 'open audit rounds';
        # failure was ""exceed the owner's cap of 8 open audit rounds" not found in "claim-dispatc"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:round_cap; action: test edited.
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json round_cap cause says 'open audit rounds';
        # failure was ""exceed the owner's cap of 8 open audit debt rounds" not found in "claim-dispatc"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:round_cap; action: test edited.
        self.assertIn(f"exceed the owner's cap of {cap} open audit rounds", r["text"])      # the cap value, substituted from C4_rounds_per_owner
        self.assertIn("close an open claim at the cap", r["text"])                         # the exits that exist
        self.assertNotIn("none of the claims named is verified", r["text"])
        self.assertNotIn("dispatch again with only", r["text"].split("\n")[3])        # an all-capped call has no id that fits: no retry line
        self.assertIn(f"{cap}/{cap}", r["text"])                     # the owner's count
        self.assertIn("c20", r["text"].split("\n")[3])             # the detail line names the id that hit the cap
        self.assertEqual((led.fold().claims["c20"].state, led.fold().claims["c20"].cause), ("REGISTERED", ""))
        r, specs = decide(agent([{"claim_id": "c20"}]), self._led_at_the_cap())
        self.assertEqual((r["kind"], kinds(specs)), ("round_cap", ["reg_denied"]))     # main:Agent is the proved combination

    def test_round_cap_denial_of_a_mixed_call_writes_no_dispatched_row_for_the_id_that_still_fits(self):
        cap = S.const("C4_rounds_per_owner")
        led = Led()
        for i in range(cap - 1):
            led.declare(f"c{i + 1}", f"l{i}", text=f"t{i}").dispatch(f"c{i + 1}")
        led.declare("c20", "fits", text="t-fits")
        led.declare("c21", "capped", text="t-capped")
        r, specs = decide(skill([{"claim_id": "c20"}, {"claim_id": "c21"}]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "round_cap", ["reg_denied"]))
        self.assertEqual(specs[0][3]["kind"], "round_cap")          # no dispatched or ORPHANED row; c20 and c21 stay REGISTERED
        self.assertIn("at the cap: c21", r["text"])
        self.assertEqual(r["text"].split("\n")[3].rsplit("; ", 1)[1], "dispatch again with only: c20")     # F1: the retry line names the id that fits
        self.assertNotIn("none of the claims named is verified", r["text"])   # the cause is true for a mixed call too

    def test_round_cap_retry_line_lists_the_ids_that_fit_in_call_order(self):
        cap = S.const("C4_rounds_per_owner")
        led = Led()
        for i in range(cap - 2):
            led.declare(f"c{i + 1}", f"l{i}", text=f"t{i}").dispatch(f"c{i + 1}")
        for cid in ("c20", "c21", "c22"):
            led.declare(cid, "l-" + cid, text="t-" + cid)
        r, _ = decide(skill([{"claim_id": "c22"}, {"claim_id": "c20"}, {"claim_id": "c21"}]), led)
        self.assertEqual((r["kind"], r["text"].split("\n")[3].rsplit("; ", 1)[1]), ("round_cap", "dispatch again with only: c22, c20"))

    def test_round_cap_denial_of_an_all_capped_call_has_no_retry_line(self):
        led = self._led_at_the_cap()
        led.declare("c21", "capped2", text="t-capped2")
        r, specs = decide(skill([{"claim_id": "c20"}, {"claim_id": "c21"}]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "round_cap", ["reg_denied"]))
        self.assertIn("at the cap: c20, c21", r["text"].split("\n")[3])
        self.assertNotIn("dispatch again with only", r["text"].split("\n")[3])

    def test_round_cap_refusal_of_the_gate_equals_the_reference_model(self):
        """F3 (differential): the gate and the model's `dispatch_batch(proved=True)` answer a mixed call and an all-capped call
        alike: the call is refused whole (`round_cap`), every id stays REGISTERED with no ORPHANED row, the id that still fits gets no dispatch."""
        import claim_reference_model as M
        cap = S.const("C4_rounds_per_owner")
        for used, ids, label in ((cap - 1, ("c20", "c21"), "mixed"), (cap, ("c20", "c21"), "all capped")):
            led = Led()
            for i in range(used):
                led.declare(f"c{i + 1}", f"l{i}", text=f"t{i}").dispatch(f"c{i + 1}")
            led.declare("c20", "x20", text="t20")
            led.declare("c21", "x21", text="t21")
            r, specs = decide(skill([{"claim_id": i} for i in ids]), led)
            m = M.Model()
            for i in range(used):
                m.dispatch(i, m.declare(i, "a").cid)
            mids = [m.declare(20, "a").cid, m.declare(20, "a").cid]
            out = m.dispatch_batch(21, mids, caller="a", proved=True)
            model_dispatched = [i for i, cid in enumerate(mids) if m.claims[cid].state == "PENDING"]
            self.assertEqual((r["kind"], out), ("round_cap", "refused-round-cap"), label)
            self.assertEqual(kinds(specs), ["reg_denied"], label)
            self.assertEqual([(m.claims[cid].state, m.claims[cid].cause) for cid in mids],
                             [("REGISTERED", ""), ("REGISTERED", "")], label)
            self.assertEqual(model_dispatched, [], label)                       # the gate writes no `dispatched` row either
            self.assertNotIn("dispatched", kinds(specs), label)
        # unproved combination (BD-2): the model changes no state at the call, as the gate allows with no row; the launches open what fits and leave the capped id REGISTERED
        m = M.Model()
        for i in range(cap - 1):
            m.dispatch(i, m.declare(i, "a").cid)
        mids = [m.declare(20, "a").cid, m.declare(20, "a").cid]
        self.assertEqual(m.dispatch_batch(21, mids, caller="a"), "unproved")
        self.assertEqual([m.claims[cid].state for cid in mids], ["REGISTERED", "REGISTERED"])
        self.assertEqual([m.launch(22, cid, proved=False) for cid in mids], ["vote", "unmatched"])
        self.assertEqual([(m.claims[cid].state, m.claims[cid].cause) for cid in mids], [("PENDING", ""), ("REGISTERED", "")])

    def test_round_cap_on_an_unproved_combination_writes_no_row_at_the_dispatch_and_refuses_round_cap_when_proved_at_the_launch(self):
        led = self._led_at_the_cap(owner="s1:a1")                  # unproved via dict-only override
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        r, specs = decide(agent([{"claim_id": "c20"}], agent_id="a1"), led, env=unprov)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["hook_gap"]))      # BD-2: an unproved call changes no claim state
        p = self.launch(led, R.reviewer_prompt([led.fold().dossier("c20")], 1))
        r, specs = decide(p, led, env=unprov)                          # unproved launch at C4 cap: allow with combo_unproved gap, no dispatched/vote/ORPHANED row
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["hook_gap"]))
        self.assertEqual(specs[0][3]["kind"], "combo_unproved")
        self.assertNotIn("dispatched", kinds(specs))
        self.assertFalse(any(sp[0] == "reviewer_launched" and sp[3].get("vote") for sp in specs))
        # proved launch at C4 cap: refused `round` (text_key `round_cap`), claim stays REGISTERED with no ORPHANED row
        r_prov, specs_prov = decide(p, led)
        self.assertEqual((r_prov["decision"], r_prov["kind"], kinds(specs_prov)), ("deny", "round", ["launch_denied"]))
        self.assertIn("exceed the owner's cap", r_prov["text"])
        self.assertEqual((led.fold().claims["c20"].state, led.fold().claims["c20"].cause), ("REGISTERED", ""))

    # ---- precedence and fail-open rows -----------------------------------------------------------------------------
    def test_unproved_combination_allows_every_would_be_refusal_with_one_gap(self):
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        for payload in (agent([entry()], agent_id="a1"), agent("garbage", agent_id="a1"), agent([{"claim_id": "zz"}], agent_id="a1")):
            r, specs = decide(payload, env=unprov)
            self.assertEqual((r["decision"], kinds(specs)), ("allow", ["hook_gap"]))
        led = Led()
        led.add("hook_gap", None, kind="combo_unproved", combo="subagent:Agent")
        r, specs = decide(agent([entry()], agent_id="a1"), led, env=unprov)
        self.assertEqual((r["decision"], specs), ("allow", []))             # once per session and combination
        self.assertEqual(decide(agent([entry()]), env={})[0]["decision"], "allow")      # [T4] single-call updatedInput rewrite
        self.assertEqual(decide(agent([entry()]), env={"_CLAIM_TEST_UNPROVE_REG_UPDATE": "main:Agent"})[0]["decision"], "deny")

    def test_default_proved_set_is_main_skill_and_env_adds_combinations(self):
        r, _ = decide(skill([entry()]), env={})
        self.assertEqual(r["decision"], "deny")
        r_live, _ = decide(agent([entry()]), env={})
        self.assertEqual((r_live["decision"], "updated_input" in r_live), ("allow", True))
        r, _ = decide(agent([entry()]), env={"CLAIM_GATE_PROVE": "main:Agent", "_CLAIM_TEST_UNPROVE_REG_UPDATE": "main:Agent"})
        self.assertEqual(r["decision"], "deny")

    def test_task_is_the_same_combination_as_agent(self):                  # R20-C-5
        r, specs = decide(agent([entry()], tool="Task", agent_id="a1"), env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"})
        self.assertEqual(specs[0][3]["combo"], "subagent:Agent")

    def test_kill_switch_active_allows_and_writes_flag_off(self):
        ks = (True, "env", [("flag_off", {"slice": "S1", "source": "env", "value": "S1:9"}, ("S1", "S1:9"))])
        r, specs = decide(skill([entry()]), ks=ks)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["flag_off"]))

    def test_kill_switch_invalid_value_joins_the_decision_append(self):
        ks = (False, "", [("bypass", {"kind": "flag-invalid", "source": "env", "value": "zz"}, ("flag-invalid", "zz"))])
        r, specs = decide(skill([entry()]), ks=ks)
        self.assertEqual((r["kind"], kinds(specs)), ("registered", ["declared", "bypass"]))

    def test_chain_break_fails_open_and_writes_only_the_bounded_gap_row(self):
        # CA-4 (G32, ): the chain break still fails open, now bounded and recorded: one `chain_break_failopen` gap row, no other row.
        # the number is pinned. The call runs on a temp project root and a temp key folder (the seal-key override beside it), so its counter
        # file is the only count: call 1 is n=1, call 2 is n=2, call 3 is n=3 and call 4 is the deny.
        with tempfile.TemporaryDirectory() as td:
            root = os.path.join(os.path.realpath(td), "proj")
            os.makedirs(os.path.join(root, ".laiath", ".claim-ledger"))
            env = dict(PROVE, **{L.KEY_FILE_ENV: os.path.join(os.path.realpath(td), "keys", "seal.key")})
            led = Led().declare()
            f = led.fold()
            f.ledger_problems = ["chain_break:seq3"]
            for want in (1, 2, 3):
                r, specs = G.gate_decision(skill([entry(label="zz")]), led.rows, f, NOW, {}, root=root, env=env)
                self.assertEqual(r["decision"], "allow")
                self.assertEqual([s[0] for s in specs], ["hook_gap"])
                self.assertEqual(specs[0][3], {"kind": "chain_break_failopen", "what": "gate", "slice": "S1", "n": want})
            r, specs = G.gate_decision(skill([entry(label="zz")]), led.rows, f, NOW, {}, root=root, env=env)
            self.assertEqual((r["decision"], r["kind"], specs), ("deny", "chain_break_denied", []))

    def test_unreadable_skill_args_allows_with_one_field_gap_and_no_combo_row(self):
        p = skill([entry()])
        p["tool_input"]["args"] = None
        r, specs = decide(p, env={})
        self.assertEqual((r["decision"], specs[0][3]), ("allow", {"kind": "field_unreadable", "what": "skill_args", "slice": "S1"}))
        self.assertEqual(len(specs), 1)

    def test_missing_tool_use_id_records_one_gap_and_rows_carry_no_call(self):
        p = skill([entry(claim="<x")])
        del p["tool_use_id"]
        r, specs = decide(p)
        self.assertEqual(sorted(kinds(specs)), ["hook_gap", "reg_denied"])
        self.assertTrue(all("call" not in s[3] for s in specs if s[0] == "reg_denied"))
        led = Led().add("hook_gap", None, kind="field_unreadable", what="tool_use_id")
        _, specs2 = decide(p, led)
        self.assertEqual(kinds(specs2), ["reg_denied"])                     # once per (session, field)

    def test_unreadable_session_id_is_allowed_with_no_rows(self):
        for sid in (None, "", "  ", 5, ["x"]):
            r, specs = decide(skill([entry()], session_id=sid))
            self.assertEqual((r["decision"], specs), ("allow", []))

    def test_other_tools_and_agent_types_are_not_decided(self):
        for p in ({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                  {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "research"}},
                  {"session_id": "s1", "tool_name": "Skill", "tool_input": {"skill": "other"}},
                  "not a dict", None, [], {"tool_name": ["Agent"]}):
            r, specs = decide(p)
            self.assertEqual((r["decision"], specs), ("allow", []))

    # ---- C2 ---------------------------------------------------------------------------------------------------------
    def test_would_be_refusal_while_c2_spent_allows_and_writes_one_bypass_per_call(self):
        led = Led().refusals(3)
        r, specs = decide(skill([entry(claim="<x")]), led)
        self.assertEqual((r["decision"], kinds(specs), specs[0][3]["kind"]), ("allow", ["bypass"], "entry"))
        led.add("bypass", None, **specs[0][3])
        r, specs = decide(skill([entry(claim="<x")]), led)           # the same call again: its row exists
        self.assertEqual((r["decision"], specs), ("allow", []))
        r, specs = decide(dict(skill([entry(claim="<x")]), tool_use_id="t2"), led)    # another call: its own row (DEF-R3A-9)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["bypass"]))

    def test_c2_never_hides_a_valid_registration(self):
        r, specs = decide(skill([entry()]), Led().refusals(3))
        self.assertEqual((r["kind"], kinds(specs)), ("registered", ["declared"]))

    def test_one_call_registration_injects_the_prompt_and_round_1_opens_at_the_first_launch(self):   # F-8 run 1;
        env = dict(PROVE, CLAIM_GATE_PROVE_REG_UPDATE="main:Agent")
        led = Led()
        r, specs = decide(agent([entry()]), led, env=env)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["declared"]))
        led.rows += [{"seq": 1, "at": 1000, "kind": k, "claim_id": c, "owner": o, "data": d} for k, c, o, d, _a in specs]
        self.assertEqual(led.fold().claims["c1"].state, "REGISTERED")

    def test_reset_rows_end_the_spent_state(self):
        led = Led().declare().refusals(3).dispatch("c1")
        r, specs = decide(skill([entry(claim="<x")]), led)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"))

    # ---- reviewer launch --------------------------------------------------------------------------------------------
    def launch(self, led, prompt=None, launcher="claim-audit-dispatcher", agent_id="d1", **kw):
        d = led.fold().dossier("c1")
        p = {"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "agent_id": agent_id,
             "agent_type": launcher,
             "tool_input": {"subagent_type": "claim-reviewer",
                            "prompt": prompt if prompt is not None else R.reviewer_prompt([d], 1)}}
        p.update(kw)
        return p

    def test_conforming_launch_by_the_dispatcher_allows_and_writes_a_vote_row(self):
        led = Led().declare().dispatch()
        r, specs = decide(self.launch(led), led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["reviewer_launched"]))
        self.assertEqual((specs[0][3]["vote"], specs[0][3]["launcher"], specs[0][3]["call"]),
                         (True, "claim-audit-dispatcher", "t2"))

    def test_rcs1c_first_vote_seat_of_a_registered_claim_opens_round_1(self):
        """ (c), lazy round open: no round opens at the dispatcher call; the dispatcher's first conforming launch of a REGISTERED
        claim writes the `dispatched` row and the vote row in one append, in a proved and in an unproved combination alike."""
        for env in (PROVE, {}):
            led = Led().declare(owner="s1:a1")
            r, specs = decide(self.launch(led, R.reviewer_prompt([led.fold().dossier("c1")], 1)), led, env=env)
            self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched", "reviewer_launched"]), env)
            self.assertEqual((specs[0][1], specs[0][2], specs[0][3]), ("c1", "s1:a1", {"round": 1, "second": True}))
            self.assertTrue(specs[1][3]["vote"])
            led.rows += [{"seq": len(led.rows) + 1, "at": 1050, "kind": k, "claim_id": c, "owner": o, "data": d} for k, c, o, d, _a in specs]
            c = led.fold().claims["c1"]
            self.assertEqual((c.state, c.round, c.votes.get(1)), ("PENDING", 1, 1))

    def test_rcs1c_a_non_conforming_launch_of_a_registered_claim_opens_no_round(self):
        led = Led().declare()
        r, specs = decide(self.launch(led, R.reviewer_prompt([led.fold().dossier("c1")], 1) + " extra"), led)
        # the round would open, so the refusal is the prompt mismatch carrying the fresh prompt, never "no open round"
        self.assertEqual((r["decision"], r["kind"]), ("deny", "prompt_mismatch"))
        self.assertIn("--- claim c1 revision 1 ---", r["text"])
        self.assertNotIn("no open round", r["text"])
        self.assertEqual(kinds(specs), ["launch_denied"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the prompt_mismatch launch_denied ledger row carried neither the tool name nor a cause, so a later reader could not tell why a launch was refused;
        # failure was "none observed: the old row had no tool_name or cause key, so specs[0][3]['tool_name'] would raise KeyError"; verdict: HOOK-WRONG (assertions are new and kept as the row contract, the hook was fixed to write both);
        # evidence: _claim_gate.py:807 (row has tool_name and cause capped at 80 chars); action: hook fixed, test added.
        self.assertEqual(specs[0][3]["tool_name"], "Agent")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the cause pin was only truthy plus a length cap; verdict: TEST-WRONG; evidence: register row CF:623,
        # _claim_gate.py:807 (cause is the first 80 chars of the DETAIL line of the refusal text); action: stronger pin, the cause is the text's DETAIL line.
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_render.py check_launch prompt_mismatch detail now carries the first differing line, so the 80-char cause is its head, not the whole fixed text;
        # failure was "the prompt differs from the hook-built prompt"; verdict: TEST-WRONG; evidence: the old equality pinned the fixed text the fix replaces; the DETAIL-line pin and the 80-char cap stay;
        # action: test edited (equality to the fixed text became a prefix check).
        self.assertTrue(specs[0][3]["cause"].startswith("the prompt differs from the hook-built prompt"))
        self.assertIn("DETAIL: " + specs[0][3]["cause"], r["text"])
        self.assertLessEqual(len(specs[0][3]["cause"]), 80)
        self.assertNotIn("dispatched", kinds(specs))
        # a stale round (round 2 of a REGISTERED claim) is still the plain `round` refusal
        r, specs = decide(self.launch(led, R.reviewer_prompt([led.fold().dossier("c1")], 2)), led)
        self.assertEqual((r["decision"], r["kind"]), ("deny", "round"))
        r, specs = decide(self.launch(led, launcher="research"), led)
        self.assertNotIn("dispatched", kinds(specs))

    def test_prompt_mismatch_detail_names_the_first_differing_line(self):
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_render.py check_launch prompt_mismatch detail now names the first differing normalized line and both lines;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: a first-launch deny of an agent call had no readable cause;
        # action: test added.
        led = Led().declare()
        built = R.reviewer_prompt([led.fold().dossier("c1")], 1)
        lines = built.split("\n")
        self.assertEqual(lines[2], "")                                   # the blank line between the header and the first block
        lines[2] = "stray"
        r, specs = decide(self.launch(led, "\n".join(lines)), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "prompt_mismatch", ["launch_denied"]))
        self.assertIn("line 3 is 'stray' but the hook built ''", r["text"])
        self.assertNotIn("line 4 is", r["text"])
        self.assertIn("--- claim c1 revision 1 ---", r["text"])           # the fresh prompt still rides in the deny
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_render.py check_launch prompt_mismatch detail, prefix cases (one prompt a prefix of the other); verdict: ADDED;
        # failure was "none (new coverage)"; evidence: a first-launch deny of an agent call had no readable cause; action: test added.
        # one prompt a prefix of the other: the first line past the shorter one is shown against the end of the prompt
        r, _ = decide(self.launch(led, built + "\nextra tail"), led)
        self.assertIn(f"line {len(lines) + 1} is 'extra tail' but the hook built '(end of prompt)'", r["text"])
        lines[2] = ""
        r, _ = decide(self.launch(led, "\n".join(lines[:-1])), led)
        self.assertIn(f"line {len(lines)} is '(end of prompt)' but the hook built '{' '.join(lines[-1].split())[:20]}", r["text"])
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_render.py check_launch prompt_mismatch detail, long differing line cut inside the detail bound; verdict: ADDED;
        # failure was "none (new coverage)"; evidence: S.DETAIL_MAX_CHARS; action: test added.
        # a long line is cut so the whole detail stays inside the gate's detail bound and the difference stays visible
        led2 = Led().declare().dispatch()
        lines2 = R.reviewer_prompt([led2.fold().dossier("c1")], 1).split("\n")
        lines2[2] = "stray " * 100
        kind, detail = R.check_launch("\n".join(lines2), led2.fold())
        self.assertEqual(kind, "prompt_mismatch")
        self.assertLessEqual(len(detail), S.DETAIL_MAX_CHARS)
        self.assertIn("line 3 is 'stray stray", detail)
        self.assertIn("but the hook built ''", detail)

    def test_first_launch_of_a_registered_claim_never_mismatches_in_two_shapes(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 first-launch-no-mismatch: no hook change; pinned no-mismatch fixture for the first dispatcher launch of a REGISTERED claim (round opens lazily), prompt built as the dispatcher builds it (header, blank line, block texts joined by a blank line), not by reviewer_prompt;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: a reported first-launch deny of a dispatcher call did not reproduce in ASCII, non-ASCII, NBSP, trailing-space, CRLF, 1-3 claim and 8-evidence shapes run through the real claim-dispatch-gate.py and check_launch);
        # action: test added, hook unchanged.
        shapes = {
            "ascii": Led().declare(),
            "non-ascii-nbsp-trailing-space-multi-claim": Led().declare(text="café — bounded cache  ", ev=("cmd:echo 'é'   ", "cmd:pytest -q"))
                                                              .declare("c2", "l2", text="second   claim\twith tab", ev=tuple("cmd:e%d" % n for n in range(8))),
        }
        for name, led in shapes.items():
            ids = sorted(led.fold().claims)
            blocks = [R.reviewer_block(led.fold().dossier(c)) for c in ids]
            dispatcher = f"claim_ids: {','.join(ids)}\nround: 1\n\n" + "\n\n".join(blocks)
            for variant, prompt in (("as-built", dispatcher),
                                    ("crlf", dispatcher.replace("\n", "\r\n")),
                                    ("trailing-space", dispatcher.replace("\n", "  \n")),
                                    ("trailing-blank-lines", dispatcher + "\n\n")):
                r, specs = decide(self.launch(led, prompt), led)
        # HOOK-CHANGE-TRIAGE 2026-11-29 first-launch-allow-shapes: no hook change; the dispatcher prompt shapes (as-built, CRLF, trailing space, trailing blank lines) are allowed and a one-word change still denies as prompt_mismatch;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/_claim_render.py check_launch; action: test added, hook unchanged.
                self.assertEqual(r["decision"], "allow", (name, variant, r.get("text")))
                self.assertEqual(kinds(specs).count("launch_denied"), 0, (name, variant))
                self.assertIn("dispatched", kinds(specs), (name, variant))               # the lazy round 1 opened on this first launch
            # positive control: a real one-word change still denies and names the first differing line
            bad = dispatcher.replace("claim c1 revision 1", "claim c1 revision 2", 1)
            r, specs = decide(self.launch(led, bad), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "prompt_mismatch", ["launch_denied"]), name)
            self.assertIn("line 4 is '--- claim c1 revision 2 ---' but the hook built '--- claim c1 revision 1 ---'", r["text"], name)

    def test_launch_by_a_batch_writes_one_row_per_claim(self):
        led = Led().declare().declare("c2", "l2", text="t2").dispatch("c1").dispatch("c2")
        prompt = R.reviewer_prompt([led.fold().dossier("c1"), led.fold().dossier("c2")], 1)
        r, specs = decide(self.launch(led, prompt), led)
        self.assertEqual([s[1] for s in specs], ["c1", "c2"])

    def test_non_conforming_launch_denies_by_kind_and_counts(self):
        led = Led().declare().dispatch()
        for prompt, kind in (("nonsense", "header"),
                             (R.reviewer_prompt([led.fold().dossier("c1")], 2).replace("round: 2", "round: 2"), "round"),
                             (R.reviewer_prompt([led.fold().dossier("c1")], 1) + " extra", "prompt_mismatch")):
            r, specs = decide(self.launch(led, prompt), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", kind, ["launch_denied"]), kind)
        r, _ = decide(self.launch(led, R.reviewer_prompt([led.fold().dossier("c1")], 1) + " extra"), led)
        self.assertIn("--- claim c1 revision 1 ---", r["text"])             # the exact fresh prompt rides in the deny

    def test_seat_cap_denies_the_third_vote_launch_of_a_plain_claim(self):
        # HOOK-CHANGE-TRIAGE 2026-12-24: the gate caps a plain claim at launch_cap (two seats) until the seats disagree; verdict: TEST-WRONG;
        # evidence: _claim_render.py check_launch; action: test edited (name and loop bound).
        led = Led().declare().dispatch()
        for i in range(led.fold().launch_cap(next(iter(led.fold().claims.values())))):
            led.add("reviewer_launched", "c1", round=1, launcher="claim-audit-dispatcher", vote=True, call=f"v{i}")
        r, _ = decide(self.launch(led), led)
        self.assertEqual(r["kind"], "seat_cap")

    def test_hg127_prompt_mismatch_deny_carries_the_current_block_file_and_counts_no_vote(self):
        """a stale block file (dispatcher Reads it and relaunches) is refused prompt_mismatch; the deny makes the shell rewrite
        the file to the hook-built block, and the refusal writes only `launch_denied`, never a vote launch."""
        led = Led().declare().dispatch()
        stale = R.reviewer_prompt([led.fold().dossier("c1")], 1).replace("the cache is bounded", "the cache was bounded")
        r, specs = decide(self.launch(led, stale), led)
        self.assertEqual((r["kind"], kinds(specs)), ("prompt_mismatch", ["launch_denied"]))
        self.assertEqual(r["block_files"], {"c1": R.reviewer_block(led.fold().dossier("c1"))})
        for i in range(S.const("seat_cap")):                     # denied launches never fill the cap: three real ones still pass
            led.add("reviewer_launched", "c1", round=1, launcher="claim-audit-dispatcher", vote=True, call=f"v{i}")
            led.add("launch_denied", None, kind="prompt_mismatch", call=f"pm{i}")
        self.assertEqual(led.fold().claims["c1"].votes, {1: S.const("seat_cap")})

    def test_hg127_denied_launches_do_not_count_toward_seat_cap(self):
        led = Led().declare().dispatch()
        for i in range(S.const("seat_cap") + 2):
            led.add("launch_denied", None, kind="prompt_mismatch", call=f"pm{i}")
        self.assertEqual(led.fold().claims["c1"].votes, {})
        r, specs = decide(self.launch(led), led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["reviewer_launched"]))

    def test_non_conforming_launch_in_an_unproved_combination_is_a_non_vote_with_unmatched(self):
        led = Led().declare().dispatch()
        self.assertEqual(decide(self.launch(led, "nonsense"), led, env={})[0]["decision"], "deny")
        unprov = {"_CLAIM_TEST_UNPROVE": "subagent:Agent"}
        r, specs = decide(self.launch(led, "nonsense"), led, env=unprov)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["unmatched"]))
        self.assertEqual(specs[0][3]["kind"], "launch_header")
        r, specs = decide(self.launch(led, R.reviewer_prompt([led.fold().dossier("c1")], 1) + "x"), led, env=unprov)
        self.assertEqual((kinds(specs), specs[0][3]["vote"], specs[1][3]["kind"]),
                         (["reviewer_launched", "unmatched"], False, "launch_prompt_mismatch"))

    def test_launch_by_a_non_dispatcher_is_a_non_vote_with_unmatched_launcher(self):
        led = Led().declare().dispatch()
        r, specs = decide(self.launch(led, launcher="research"), led)
        self.assertEqual((r["decision"], kinds(specs), specs[0][3]["vote"], specs[1][3]["kind"]),
                         ("allow", ["reviewer_launched", "unmatched"], False, "launcher"))

    def test_unknown_launcher_adds_the_agent_type_gap_in_the_same_append(self):
        led = Led().declare().dispatch()
        p = self.launch(led)
        del p["agent_type"]
        r, specs = decide(p, led)
        self.assertEqual(kinds(specs), ["reviewer_launched", "unmatched", "hook_gap"])
        self.assertEqual((specs[1][3]["launcher"], specs[2][3]["what"]), ("unknown", "agent_type"))

    def test_non_conforming_launch_while_c2_spent_writes_only_the_bypass(self):
        led = Led().declare().dispatch().refusals(3, owner="s1:d1")
        r, specs = decide(self.launch(led, "nonsense"), led)
        self.assertEqual((r["decision"], kinds(specs), specs[0][3]["kind"]), ("allow", ["bypass"], "header"))

    # ---- backlog closed in the libraries ---------------------------------------------------------------------------
    def test_r21_a1_reviewer_header_with_huge_digit_runs_is_none_not_an_exception(self):
        self.assertIsNone(R.parse_reviewer_header("claim_ids: c1\nround: " + "9" * 5000 + "\n"))
        big = "claim_ids: c1\nround: 1\n--- claim c1 revision " + "9" * 5000 + " ---"
        self.assertIsNone(R.parse_reviewer_header(big))

    def test_r21_a2_ledger_text_readers_survive_non_utf8(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            with open(os.path.join(root, ".laiath", ".claim-gates-off"), "wb") as f:
                f.write(b"\xff\xfe\x00 S1:99999999999\n\xc3\x28\n")
            off, _why, wanted = L.kill_switch_eval(root, "S1", NOW, {})
            self.assertFalse(off)
            self.assertTrue(all(w[0] == "bypass" for w in wanted))

    def test_r21_b4_expiry_is_deadline_ordered(self):
        led = Led().declare("c1", "a", text="ta").declare("c2", "b", text="tb").dispatch("c2")
        a = F.fold(led.rows, NOW + 10 ** 7)
        b = F.fold(led.rows, NOW + 10 ** 7)
        self.assertEqual({k: c.state for k, c in a.claims.items()}, {k: c.state for k, c in b.claims.items()})
        self.assertEqual(a.claims["c1"].state, "ORPHANED")


SUB = {"CLAIM_GATE_PROVE": "main:Skill,subagent:Skill"}


class TestDuplicateKey(unittest.TestCase):
    """ and -4: the duplicate key holds `downstream_agent`; the owner or main re-sending an entry of an open claim gets its id."""

    def test_same_text_other_downstream_is_not_duplicate(self):
        r, specs = decide(skill([entry(label="l2", downstream_agent="kernel-implement")]), Led().declare(downstream="implement"))
        self.assertEqual((r["kind"], kinds(specs).count("declared")), ("registered", 1))
        self.assertEqual(S.batch_problems([entry(downstream_agent="implement"), entry(label="l2", downstream_agent="kernel-implement")]), [])
        self.assertTrue(S.batch_problems([entry(downstream_agent="implement"), entry(label="l2", downstream_agent="implement")]))
        r, _ = decide(agent([entry(label="l2", downstream_agent="implement")], agent_id="a2"), Led().declare(owner="s1:a1", downstream="implement"))
        self.assertEqual(r["kind"], "duplicate")
        self.assertIn("c1", r["text"])

    def test_owner_resend_of_identical_entry_returns_existing_id(self):
        r, specs = decide(skill([entry(label="l2", downstream_agent="implement")]), Led().declare(owner="s1:a1", downstream="implement"))   # main
        self.assertEqual(r["kind"], "unchanged")
        self.assertNotIn("declared", kinds(specs))
        self.assertIn("l2 -> c1", r["text"])
        r, specs = decide(agent([entry(label="l2", downstream_agent="implement")], agent_id="a1"), Led().declare(owner="s1:a1", downstream="implement"))
        self.assertEqual(r["kind"], "unchanged")                                  # the owner
        self.assertNotIn("declared", kinds(specs))


def passed(led, cid="c1"):
    """The ledger with claim `cid` dispatched and confirmed by three seats: state PASS."""
    led.dispatch(cid)
    for seat in ("s0", "s1", "s2"):
        led.add("verdict", cid, round=1, seat=seat, verdict="CONFIRM", prompt_ok=True, revision=1)
    return led


class TestFixPass1(unittest.TestCase):
    """Code review round 1 (fix pass 1): one test per row; each fails with its fix reverted (fix-pass-1-report.md)."""

    # ---- T1 totality of untrusted input ----------------------------------------------------------------------------
    def test_t1_evidence_of_a_non_list_type_is_refused_entry_never_raises(self):          # A-1 / B-1
        for ev in (5, True, 1.5, {"a": 1}, "cmd:x", None, [5], [[1]], [None]):
            r, specs = decide(skill([entry(evidence=ev)]))
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "entry", ["reg_denied"]), repr(ev))

    def test_t1_evidence_of_a_non_list_type_in_an_id_amendment_batch_never_raises(self):   # A-1 class: _differences
        led = Led().declare()
        for ev in (5, True, 1.5, {"a": 1}):
            r, _ = decide(skill([dict(entry(evidence=ev), claim_id="c1")]), led)
            self.assertEqual(r["kind"], "entry", repr(ev))

    def test_t1_forged_claim_id_and_owner_rows_do_not_raise(self):                        # B-2
        for cid in (5, True, 1.5, [1], {"a": 1}):
            led = Led().declare().add("declared", cid, text="t", evidence=["cmd:x"], label="z", claim_kind="other")
            r, specs = decide(skill([entry(label="n", claim="another claim")]), led)
            self.assertEqual((r["kind"], specs[0][1]), ("registered", "c2"), repr(cid))
        for owner in ([1], {"a": 1}, 5, True):
            led = Led().declare().dispatch()
            led.rows[0]["owner"] = owner
            for payload in (skill([{"claim_id": "c1"}]), skill([entry()]), skill([entry(label="n", claim="another claim")])):
                r, _ = decide(payload, led)                                                # a decision, not a TypeError
                self.assertIn(r["decision"], ("allow", "deny"))
            led = Led().declare()
            led.rows[0]["owner"] = owner
            r, _ = decide(skill([{"claim_id": "c1"}]), led)                                # plan_open_round on a forged owner
            self.assertIn(r["decision"], ("allow", "deny"))

    def test_t1_evidence_file_that_is_not_a_regular_file_or_is_huge_is_not_hashed(self):   # B-3
        import time
        with tempfile.TemporaryDirectory() as root:
            os.mkfifo(os.path.join(root, "pipe"))
            with open(os.path.join(root, "big"), "wb") as f:
                f.truncate(S.EVIDENCE_READ_MAX_BYTES + 1)
            with open(os.path.join(root, "ok"), "wb") as f:
                f.write(b"x")
            t = time.time()
            got = S.evidence_hashes(["pipe", "big", "ok", "missing"], root)
            self.assertLess(time.time() - t, 5)
            self.assertEqual(sorted(got), ["ok"])

    # ---- T2 silent fail-open ---------------------------------------------------------------------------------------
    def test_t2_transact_reports_an_unexpected_decide_fault_to_the_caller(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            errs = []

            def boom(rows, fold):
                raise RuntimeError("decide fault")
            self.assertEqual(L.transact(root, "s1", boom, errors=errs), (None, None))
            self.assertEqual([type(e).__name__ for e in errs], ["RuntimeError"])
            errs2 = []
            self.assertEqual(L.transact(root, "s1", lambda rows, fold: ("ok", []), errors=errs2)[0], "ok")
            self.assertEqual(errs2, [])

    # ---- T3 identity aliasing --------------------------------------------------------------------------------------
    def test_t3_label_entry_and_claim_id_entry_for_one_claim_are_refused_label(self):      # A-2
        led = Led().declare()
        both = [entry(claim="the cache is bounded at 10", amendment={"reason": "added the bound"}),
                dict(entry(claim="the cache is bounded at 11", amendment={"reason": "another bound"}), claim_id="c1")]
        for order in (both, both[::-1]):
            r, specs = decide(skill(order), led)
            self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "label", ["reg_denied"]))
            self.assertIn("names the same claim (c1)", r["text"])
        r, specs = decide(skill([entry(), dict(entry(), claim_id="c1")]), led)            # identical content, still one claim twice
        self.assertEqual((r["kind"], kinds(specs)), ("label", ["reg_denied"]))

    def test_t3_two_distinct_claims_by_label_and_by_id_are_not_aliased(self):
        led = Led().declare().declare("c2", "l2", text="second claim")
        r, specs = decide(skill([entry(claim="the cache is bounded at 10", amendment={"reason": "added the bound"}),
                                 dict(entry(label="l2", claim="second claim at 5", amendment={"reason": "added 5"}), claim_id="c2")]), led)
        self.assertEqual((r["kind"], kinds(specs)), ("amended", ["amended", "amended"]))

    # ---- T4 unbounded rows -----------------------------------------------------------------------------------------
    def test_t4_a_reviewer_header_naming_more_than_the_batch_cap_is_no_header(self):        # A-3 / B-4
        n = S.const("batch_cap") + 1
        led = Led()
        for i in range(1, n + 1):
            led.declare(f"c{i}", f"l{i}", text=f"t{i}")
        prompt = "claim_ids: " + ",".join(f"c{i}" for i in range(1, n + 1)) + "\nround: 1\n" + "\n".join(
            f"--- claim c{i} revision 1 ---" for i in range(1, n + 1))
        self.assertIsNone(R.parse_reviewer_header(prompt))
        p = {"session_id": "s1", "tool_use_id": "t9", "tool_name": "Agent", "agent_type": "research",
             "tool_input": {"subagent_type": "claim-reviewer", "prompt": prompt}}
        r, specs = decide(p, led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["unmatched"]))          # one row, not one per named id
        big = "claim_ids: " + ",".join(f"c{i}" for i in range(1, 501)) + "\nround: 1\n"
        p["tool_input"]["prompt"] = big
        self.assertEqual(kinds(decide(p, led)[1]), ["unmatched"])

    # ---- T5 test gaps (rows the first pass did not pin) ------------------------------------------------------------
    def test_t5_label_in_use_refuses_a_supersede_under_a_live_label(self):                  # C1-C-1 (a)
        led = passed(Led().declare().declare("c2", "l2", text="other"))
        r, _ = decide(skill([entry(label="l2", claim="a follow-up", supersedes="c1", reason_pass_wrong="was wrong")]), led)
        self.assertEqual(r["kind"], "label_in_use")
        self.assertIn("label_in_use: l2", r["text"])

    def test_t5_supersede_target_must_be_your_own_unsuperseded_pass(self):                   # C1-C-1 (b)
        sup = dict(label="l9", claim="follow-up", supersedes="c1", reason_pass_wrong="was wrong")
        r, _ = decide(skill([entry(**sup)]), Led().declare().dispatch())                       # not a PASS
        self.assertEqual(r["kind"], "supersedes")
        other = passed(Led().declare("c1", "l1", owner="s1:agent-x"))
        r, _ = decide(skill([entry(**sup)]), other)                                             # main may supersede any PASS
        self.assertEqual(r["kind"], "superseded")
        r, _ = decide(skill([entry(**sup)], agent_id="agent-y"), other, env=SUB)                # a subagent, not the owner
        self.assertEqual(r["kind"], "supersedes")
        done = passed(Led().declare())
        r, specs = decide(skill([entry(**sup)]), done)
        self.assertEqual(r["kind"], "superseded")
        for k, cid, o, d, _at in specs:
            done.add(k, cid, owner=o, **d)
        r, _ = decide(skill([entry(**dict(sup, label="l10", claim="another follow-up"))]), done)   # already has a successor
        self.assertEqual(r["kind"], "supersedes")

    def test_t5_readable_ext_ref_target_is_inherited_into_the_declared_row(self):           # C1-C-1 (c)
        other = passed(Led().declare("c1", "o1", owner="o:main"))
        of = other.fold()
        ext = {"o:c1": (of.dossier("c1"), of.ext_inherit("c1"), None)}
        r, specs = decide(skill([entry(ext_ref="o:c1", reason_pass_wrong="the old claim was wrong")]), ext=ext)
        self.assertEqual((r["kind"], kinds(specs)), ("superseded", ["declared"]))
        self.assertEqual(set(specs[0][3]["ext_inherit"]), set(S.schema()["ext_inherit_fields"]))
        self.assertEqual(specs[0][3]["ext_inherit"]["lineage_len"], of.ext_inherit("c1")["lineage_len"])
        self.assertIsNotNone(specs[0][3]["ext_inherit"]["lineage_len"])

    def test_t5_registration_by_id_of_another_agents_claim_is_refused_owner(self):          # C1-C-1 (d), C2-C-1
        led = Led().declare("c1", "l1", owner="s1:agent-x")
        r, specs = decide(skill([dict(entry(claim="changed", amendment={"reason": "r"}), claim_id="c1")], agent_id="agent-y"), led,
                          env=SUB)
        self.assertEqual((r["kind"], kinds(specs)), ("owner", ["reg_denied"]))
        r, _ = decide(skill([dict(entry(claim="changed", amendment={"reason": "r"}), claim_id="c1")]), led)     # main may name any
        self.assertEqual(r["kind"], "amended")

    def test_t5_owner_deny_fix_line_covers_amendment_and_dispatch(self):                    # C2-C-1
        fix = S.schema()["deny_text"]["owner"][1]
        self.assertIn("amend", fix)
        self.assertIn("dispatch", fix)

    def test_t5_r21_b4_two_claims_compete_for_the_last_round_cap_slot_by_deadline(self):       # C5-C-1
        n = S.const("C4_rounds_per_owner") - 1
        led = Led()
        for i in range(1, n + 1):
            led.declare(f"c{i}", f"l{i}", text=f"t{i}")
        for i in range(n, 0, -1):                       # dispatched in reverse creation order: c<n> has the earliest deadline
            led.dispatch(f"c{i}")
        f = F.fold(led.rows, led.rows[-1]["at"] + S.const("T2_round_s") + 5)
        self.assertEqual((f.claims[f"c{n}"].state, f.claims[f"c{n}"].round), ("PENDING", 2))
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].round), ("PENDING", 2))         # CAND-02: opening charges nothing
        t = led.rows[-1]["at"] + S.const("T2_round_s") + 6
        for i in range(n, 0, -1):                       # the first vote launch of round 2 pays the charge, in launch order
            led.rows.append({"seq": len(led.rows) + 1, "at": t, "kind": "reviewer_launched", "claim_id": f"c{i}", "owner": OWNER,
                             "data": {"round": 2, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}})
        f = F.fold(led.rows, t)
        self.assertEqual((f.claims[f"c{n}"].state, f.claims[f"c{n}"].round, f.claims[f"c{n}"].charge_due), ("PENDING", 2, False))
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause, f.claims["c1"].charge_due), ("PENDING", "round2", True))
        self.assertEqual(f.claims["c1"].votes.get(2, 0), 0)
        p = {"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "agent_id": "d1",
             "agent_type": "claim-audit-dispatcher",
             "tool_input": {"subagent_type": "claim-reviewer", "prompt": R.reviewer_prompt([f.dossier("c1")], 2)}}
        r, specs = G.gate_decision(p, led.rows, f, t, {}, root=None, env=PROVE)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "round", ["launch_denied"]))
        self.assertIn("exceed the owner's cap", r["text"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the round-cap launch_denied row had no cause or tool_name field (the row kind alone was pinned before);
        # failure was "none observed: the old round-cap row had no cause key, so specs[0][3]['cause'] would raise KeyError"; verdict: HOOK-WRONG (assertion new and kept as the row contract for the round cap, the hook was fixed to write both);
        # evidence: _claim_gate.py:770 and :798 (cause "round_cap", tool_name ctx.tool); action: hook fixed, test added.
        self.assertEqual((specs[0][3]["cause"], specs[0][3]["tool_name"]), ("round_cap", "Agent"))
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("PENDING", "round2"))

    def test_t5_r21_b1_reason_pass_wrong_is_capped_like_the_label(self):                    # C5-C-3
        cap = S.const("supplement_item_max_chars")
        r, _ = decide(skill([entry(label="l2", claim="follow-up", supersedes="c1", reason_pass_wrong="x" * (cap + 1))]),
                      passed(Led().declare()))
        self.assertEqual(r["kind"], "entry")
        self.assertIn("reason_pass_wrong longer than", r["text"])
        r, _ = decide(skill([entry(label="l2", claim="follow-up", supersedes="c1", reason_pass_wrong="x" * cap)]),
                      passed(Led().declare()))
        self.assertEqual(r["kind"], "superseded")

    def test_t5_r21_a2_every_text_reader_survives_non_utf8(self):                           # C5-C-2
        """Each reader gets a valid record BEHIND non-UTF-8 bytes (or inside a valid JSON value): decoding with
        errors="replace" still finds it, a strict decode loses it, so reverting any one reader fails here."""
        bad = b"\xff\xfe\xc3\x28\n"
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(L.ledger_dir(root))
            gaps = os.path.join(L.ledger_dir(root), "gaps.jsonl")
            line = json.dumps({"kind": "kx", "session": "s1", "what": "w", "ts": 1.0}).encode() + b"\n"
            with open(gaps, "wb") as f:                                                   # the spool, `_spooled`
                f.write(bad + line)
            self.assertTrue(L._spooled(root, "s1", "kx", "w"))
            specs, _restore = L._drain(root, "s1", [], [])                                # `_drain` mirrors the same line
            self.assertEqual([(s_[0], s_[3].get("kind")) for s_ in specs], [("hook_gap", "kx")])
            L.append(root, "s1", "hook_gap", None, None, {"kind": "seed"})                # a real row, then a foreign anchor
            row = L.read_rows(root, "s1")[0][-1]
            with open(os.path.join(L.ledger_dir(root), "s1.anchor"), "wb") as f:
                f.write(b'{"seq": %d, "h": "%s", "x": "\xff\xfe"}' % (row["seq"], row["h"].encode()))
            self.assertEqual(L.read_rows(root, "s1")[1], [])                              # the anchor is read, not "unreadable"
            sys.path.insert(0, os.path.join(REPO, ".laiath", "scripts"))
            import claim_funnel
            path = os.path.join(root, "f.txt")
            with open(path, "wb") as f:
                f.write(bad + b"after\n")
            self.assertEqual(claim_funnel._lines(path)[-1], "after")                      # the funnel reader

    def test_t1_library_functions_are_total_over_wrong_typed_fields(self):                  # A-1 class, direct calls
        for v in (5, True, 1.5, "abc", {"a": 1}, [5], None):
            S.evidence_hashes(v, "/nonexistent")
            self.assertEqual(S.evidence_hashes(v, "/nonexistent"), {})
            S._differences({"claim": "x", "evidence": v}, {"text": "x", "evidence": v})
            S._differences({"claim": "x", "evidence": v}, {"text": "x", "evidence": []})
            S.batch_problems([{"label": "a", "claim": "x", "evidence": v}, {"label": "b", "claim": "x", "evidence": v}])
            S.validate_addresses({"amendment": v}, {"revisions": [{"findings": []}]})
            S.validate_addresses({"amendment": {"addresses": v}}, {"revisions": [{"findings": []}]})
            S.validate_amendment({"amendment": v}, {"reason": "", "criticality": "routine"})
            G._norm_ev(v)
        self.assertEqual(S.norm_text(10 ** 5000), "")                          # str() of a huge int raises ValueError
        led = Led().add("declared", "c1", text=10 ** 5000, evidence=["cmd:x"], label="l1", claim_kind="other")
        decide(skill([entry()]), led)                                          # a forged row holding it is only a decision

    # ---- T6 text ---------------------------------------------------------------------------------------------------
    def test_t6_replay_without_a_corpus_argument_prints_the_usage_line_and_exits_2(self):   # B-6
        r = TestReplay().run_replay_args([])
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage: replay <corpus dir>", r.stderr)
        self.assertNotIn("index", r.stderr)

    def test_t6_replay_usage_text_says_an_unreadable_entry_is_a_mismatch(self):             # C3-C-1
        with open(os.path.join(REPO, ".laiath", "scripts", "claim_funnel.py"), encoding="utf-8") as f:
            doc = f.read()
        self.assertIn("an unreadable or raising entry is a mismatch", doc)
        self.assertNotIn("no corpus or an unreadable entry", doc)


class TestClassify(unittest.TestCase):
    def test_skill_name_forms(self):
        for name, ok in (("claim-audit", True), ("laiath:claim-audit", True), (" claim-audit ", True),
                         ("claim-audit-x", False), ("a b:claim-audit", False), ("", False), (5, False)):
            p = {"tool_name": "Skill", "tool_input": {"skill": name}}
            self.assertEqual(G.classify(p) is not None, ok, name)

    def test_ext_refs_lists_each_target_once(self):
        p = skill([entry(ext_ref="o:c1"), entry(label="l2", claim="b", ext_ref="o:c1"), entry(label="l3", claim="c")])
        self.assertEqual(G.ext_refs(p), ["o:c1"])
        self.assertEqual(G.ext_refs(skill("garbage")), [])
        self.assertEqual(G.ext_refs({"tool_name": "Skill", "tool_input": {"args": 5}}), [])


class TestReplay(unittest.TestCase):
    """`claim_funnel.py replay` over the corpus in fixtures/claim_audit/replay (the seven-claim guard corpus: seven real claims of one earlier session as registration and launch
    cases, free-form ids, probe-5 shaped payloads, synthetics)."""

    CORPUS = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")

    def run_replay(self, corpus):
        return self.run_replay_args([corpus])

    def run_replay_args(self, args):
        import subprocess
        return subprocess.run([sys.executable, os.path.join(REPO, ".laiath", "scripts", "claim_funnel.py"), "replay", *args],
                              capture_output=True, text=True, timeout=60)

    def test_corpus_replays_clean_and_holds_the_seven_claims_in_both_shapes(self):
        r = self.run_replay(self.CORPUS)
        # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_stop.py the hand-off note carries `cause <word>` and the already_decided refusal names the recorded option;
        # failure was "reason claim-main-stop: blocked (...) expected claim-main-stop: blocked (...)" (30 stop-*.json corpus pins); verdict: TEST-WRONG;
        # evidence: (the old pins are the exact text the edit replaces; only `reason` changed, `claim_funnel.py replay --rewrite --explain` showed 30 changed fields, 0 residual);
        # action: test edited (the 30 corpus entries rewritten with `claim_funnel.py replay --rewrite --in-place`; this assertion is unchanged).
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rep = json.loads(r.stdout)
        self.assertEqual((rep["mismatches"], rep["cases"], rep["passed"]), ([], rep["cases"], rep["cases"]))
        names = os.listdir(self.CORPUS)
        for n in range(1, 8):
            # HOOK-CHANGE-TRIAGE hook-message-contract: the guard corpus files are renamed from a session-local id to seven-claim-guard-<n>;
            # failure was "the old file names named a task session id"; verdict: TEST-WRONG;
            # evidence: .claude/hooks/tests/fixtures/claim_audit/replay holds seven-claim-guard-1..7 registration and launch files (git mv, content unchanged apart from labels); action: test edited.
            self.assertIn(f"seven-claim-guard-{n}-registration.json", names)
            self.assertIn(f"seven-claim-guard-{n}-launch.json", names)

    # HOOK-CHANGE-TRIAGE ADDED 2026-11-30: _claim_stop.py line 1 of a main stop block names the lead kind only; failure was "none (new coverage)";
    # verdict: ADDED; evidence: the stop fixtures' first line is checked by one pattern, the same lead word the cause and NEXT lines already use; action: test added (no existing assertion changed).
    LINE1 = re.compile(r"^claim-main-stop: blocked \([a-z_]+\) — ")

    def stop_line1s(self, corpus):
        out = {}
        for n in sorted(os.listdir(corpus)):
            if not n.endswith(".json"):
                continue
            with open(os.path.join(corpus, n), encoding="utf-8") as f:
                e = json.load(f)
            if e.get("kind") == "stop" and isinstance(e.get("expect", {}).get("reason"), str):
                out[n] = e["expect"]["reason"].split("\n", 1)[0]
        return out

    # HOOK-CHANGE-TRIAGE ADDED 2026-11-30: _claim_stop.py line 1 of a main stop block names the lead kind only; failure was "none (new coverage)";
    # verdict: ADDED; evidence: every stop fixture line 1 must match the single-kind pattern and a composite line is rejected; action: test added (no existing assertion changed).
    def test_every_stop_fixture_pins_a_single_lead_kind_on_line_1(self):
        lines = self.stop_line1s(self.CORPUS)
        self.assertGreaterEqual(len(lines), 1)
        bad = {n: l[:80] for n, l in lines.items() if not self.LINE1.match(l)}
        self.assertEqual(bad, {})
        # positive control: a composite line 1 is rejected by the same pattern
        self.assertIsNone(self.LINE1.match("claim-main-stop: blocked (notice+step_hold) — x"))

    def test_the_line_1_check_fails_on_a_composite_fixture_in_a_copied_corpus(self):
        with tempfile.TemporaryDirectory() as d:
            name = "stop-step-hold-block.json"
            with open(os.path.join(self.CORPUS, name), encoding="utf-8") as f:
                e = json.load(f)
            e["expect"]["reason"] = re.sub(r"blocked \(([a-z_]+)\)", r"blocked (\1+other)", e["expect"]["reason"], count=1)
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                json.dump(e, f)
            lines = self.stop_line1s(d)
            # HOOK-CHANGE-TRIAGE ADDED 2026-11-30: _claim_stop.py line 1 of a main stop block names the lead kind only; failure was "none (new coverage)";
            # verdict: ADDED; evidence: a fixture copied with a composite line 1 must be reported by the same check; action: test added (no existing assertion changed).
            self.assertEqual([n for n, l in lines.items() if not self.LINE1.match(l)], [name])

    def test_a_mismatch_exits_1_and_names_the_entry_and_a_missing_corpus_exits_2(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(os.path.join(self.CORPUS, "seven-claim-guard-1-registration.json"), d)
            with open(os.path.join(d, "seven-claim-guard-1-registration.json"), encoding="utf-8") as f:
                e = json.load(f)
            e["expect"]["kind"] = "amended"
            with open(os.path.join(d, "seven-claim-guard-1-registration.json"), "w", encoding="utf-8") as f:
                json.dump(e, f)
            with open(os.path.join(d, "broken.json"), "w") as f:
                f.write("{not json")
            r = self.run_replay(d)
            rep = json.loads(r.stdout)
            self.assertEqual((r.returncode, sorted(m["name"] for m in rep["mismatches"])),
                             (1, ["broken.json", "seven-claim-guard-1-registration.json"]))
            empty = tempfile.mkdtemp(dir=d)
            self.assertEqual(self.run_replay(empty).returncode, 2)
            self.assertEqual(self.run_replay(os.path.join(d, "nope")).returncode, 2)


BLOCKS_S1 = ".laiath/.claim-ledger/blocks/s1"      # the hook-owned block directory of session s1 (inside the write-protected ledger directory)


class TestRegistrationDelivery(unittest.TestCase):
    """K1: the second call costs no hand copy (an id-only prompt with one `CLAIM-BLOCKS:` line), the registration reply says it is
    step 1 of 2, and the single-call rewrite has its own proof key and opens no round at registration (round 1 opens at the first conforming
    reviewer launch, so a rewrite that never arrives leaves the claim REGISTERED, not a PENDING round nobody runs)."""

    def test_by_id_prompt_ids_only_allowed(self):
        led = Led().declare()
        prompt = "```json\n" + json.dumps([{"claim_id": "c1"}]) + "\n```\n\nCLAIM-BLOCKS: " + BLOCKS_S1
        r, specs = decide(agent(prompt), led)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched"]))
        r, specs = decide(agent(prompt.replace(BLOCKS_S1, ".laiath/tasks/t1/blocks")), led)      # another directory is not the hook's
        self.assertEqual((r["decision"], r["kind"]), ("deny", "blocks_missing"))

    def test_registration_rewrite_opens_no_round(self):
        env = dict(PROVE, CLAIM_GATE_PROVE_REG_UPDATE="main:Agent")
        led = Led()
        r, specs = decide(agent([entry()]), led, env=env)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["declared"]))
        led.rows += [{"seq": i, "at": 1000, "kind": k, "claim_id": c, "owner": o, "data": d} for i, (k, c, o, d, _a) in enumerate(specs, 1)]
        self.assertEqual(r["updated_input"]["prompt"], G.dispatch_prompt(led.fold(), ["c1"], "s1"))
        self.assertEqual(r["updated_input"]["subagent_type"], "claim-audit-dispatcher")
        self.assertEqual(led.fold().claims["c1"].state, "REGISTERED")
        launch = {"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "agent_id": "d1", "agent_type": "claim-audit-dispatcher",
                  "tool_input": {"subagent_type": "claim-reviewer", "prompt": R.reviewer_prompt([led.fold().dossier("c1")], 1)}}
        r, specs = decide(launch, led, env=env)
        self.assertEqual((r["decision"], kinds(specs)), ("allow", ["dispatched", "reviewer_launched"]))

    def test_s7_update_key_does_not_rewrite_the_registration(self):
        r, specs = decide(agent([entry()]), Led(), env=dict(PROVE, CLAIM_GATE_PROVE_UPDATE="main:Agent", _CLAIM_TEST_UNPROVE_REG_UPDATE="main:Agent"))
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "registered", ["declared"]))
        self.assertNotIn("updated_input", r)

    def test_registered_reply_is_step_one(self):
        r, _specs = decide(agent([entry()]), env={"_CLAIM_TEST_UNPROVE_REG_UPDATE": "main:Agent"})
        lines = r["text"].split("\n")
        self.assertTrue(lines[0].startswith("claim-dispatch-gate: denied (registered) \u2014 "), lines[0])
        self.assertIn("step 1 of 2", r["text"])
        self.assertNotIn("could not replace", r["text"])
        self.assertEqual([ln for ln in lines if ln.startswith("--- claim ")], [])          # no block in the reply: nothing to hand-copy
        self.assertIn("CLAIM-BLOCKS: " + BLOCKS_S1, lines)
        self.assertIn('[{"claim_id": "c1"}]', lines)

    def test_block_files_of_a_registration_are_the_rendered_blocks(self):
        led = Led()
        r, specs = decide(agent([entry()]), led)
        led.rows += [{"seq": i, "at": 1000, "kind": k, "claim_id": c, "owner": o, "data": d} for i, (k, c, o, d, _a) in enumerate(specs, 1)]
        self.assertEqual(r["block_files"], {"c1": R.reviewer_block(led.fold().dossier("c1"))})


class TestFixSuccessor(unittest.TestCase):
    """a new entry whose evidence (as a set, whitespace folded) and downstream agent equal those of a claim that main decided
    `fix-full` or `fix-staged` and that is not closed succeeds that claim: the `declared` row carries `succeeds: <old id>`, the reply names
    the closed claim, and the fold closes it CORRECTED with cause `superseded`. Main, or the decided claim's owner, makes the link; another
    caller, another evidence set or downstream agent, a closed or an undecided claim gives a plain new claim."""

    REFUTE = {"scope": "core", "impact": "part", "cost": "S"}

    def decided(self, chosen="fix-full", owner=OWNER, ev=("cmd:pytest -q", "out/a.log"), downstream="check"):
        led = Led().declare("c1", "old", owner=owner, ev=ev, downstream=downstream).dispatch("c1")
        for seat in ("s0", "s1"):
            led.add("verdict", "c1", owner=owner, round=1, seat=seat, verdict="REFUTE", prompt_ok=True, revision=1, finding=self.REFUTE)
        return led.add("decision", "c1", chosen=chosen, containment="kept off the main path", revisit="next run")

    def fix(self, **kw):
        e = entry(label="fix", claim="the fixed kernel passes the two negative controls", downstream_agent="check",
                  evidence=["out/a.log", "cmd:pytest  -q"])
        e.update(kw)
        return e

    @staticmethod
    def after(led, specs):
        return F.fold(L.pseudo_rows(led.rows, specs, NOW), NOW)

    def test_fix_entry_with_the_same_evidence_and_downstream_succeeds_the_decided_claim(self):
        led = self.decided()
        self.assertEqual((led.fold().claims["c1"].state, led.fold().claims["c1"].decided), ("AWAITING_MAIN", "fix-full"))
        r, specs = decide(skill([self.fix()]), led)
        self.assertEqual((r["kind"], kinds(specs)), ("registered", ["declared"]))
        self.assertEqual(specs[0][3].get("succeeds"), "c1")
        self.assertIn("old -> c1 (CORRECTED: superseded by c2)", r["text"].split("\n"))
        f = self.after(led, specs)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("CORRECTED", "superseded"))
        self.assertEqual((f.claims["c2"].state, f.claims["c2"].succeeds, f.claims["c2"].sev_floor), ("REGISTERED", "c1", 2))
        self.assertEqual(f.problems, [])

    def test_fix_staged_and_the_owner_of_the_decided_claim_link_too(self):
        led = self.decided("fix-staged", owner="s1:a1")
        r, specs = decide(agent([self.fix()], agent_id="a1"), led)
        self.assertEqual(specs[0][3].get("succeeds"), "c1")
        self.assertEqual(self.after(led, specs).claims["c1"].state, "CORRECTED")

    def test_no_link_without_a_decided_fix_claim_with_that_evidence_and_downstream(self):
        cases = {"other evidence": (self.decided(), self.fix(evidence=["out/a.log"]), {}),
                 "other downstream": (self.decided(), self.fix(downstream_agent="runner"), {}),
                 "decided defer (closed)": (self.decided("defer"), self.fix(), {}),
                 "another agent's claim": (self.decided(owner="s1:a1"), self.fix(), {"agent_id": "a2"}),
                 "undecided": (Led().declare("c1", "old", ev=("cmd:pytest -q", "out/a.log"), downstream="check"), self.fix(), {})}
        for name, (led, e, kw) in cases.items():
            with self.subTest(name):
                r, specs = decide(agent([e], **kw) if kw else skill([e]), led)
                self.assertEqual(kinds(specs), ["declared"], r)
                self.assertNotIn("succeeds", specs[0][3])
                self.assertNotEqual(self.after(led, specs).claims["c1"].cause, "superseded")

    def test_one_successor_per_decided_claim_in_one_batch(self):
        led = self.decided()
        r, specs = decide(skill([self.fix(), self.fix(label="fix2", claim="a second claim on the same logs")]), led)
        self.assertEqual([s[3].get("succeeds") for s in specs if s[0] == "declared"], ["c1", None])

    def test_a_batch_that_also_names_the_decided_claim_links_nothing(self):
        led = self.decided()
        resend = entry(label="old", evidence=["cmd:pytest -q", "out/a.log"], downstream_agent="check")
        r, specs = decide(skill([self.fix(), resend]), led)
        self.assertEqual([s[3].get("succeeds") for s in specs if s[0] == "declared"], [None])
        self.assertEqual(self.after(led, specs).claims["c1"].state, "AWAITING_MAIN")

    def test_an_identical_resend_of_the_decided_claim_is_no_successor(self):
        led = self.decided()
        r, specs = decide(skill([entry(label="old", evidence=["cmd:pytest -q", "out/a.log"], downstream_agent="check")]), led)
        self.assertNotIn("declared", kinds(specs))
        self.assertEqual(self.after(led, specs).claims["c1"].state, "AWAITING_MAIN")


class TestEvidencePathRule(unittest.TestCase):
    """an evidence path outside the repo root is refused `entry` with its own cause and fix sentence (the repo-relative
    rule, `deny_text_variants`). The entry sent again with the path fixed registers; the base registered it before too (its
    evidence differs, so it is no repeat), so that test is a regression guard and not a proof of the change."""

    OUTSIDE = "/opt/ref/src/file.cpp:1"                # any absolute path outside the root exercises the rule ( no machine path)

    def test_outside_root_evidence_is_worded_by_its_cause(self):
        r, specs = decide(skill([entry(evidence=[self.OUTSIDE])]))
        self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"))
        lines = r["text"].split("\n")
        self.assertEqual([lines[0].split(" \u2014 ", 1)[1], lines[1]], [list(S.schema()["deny_text"]["entry_evidence_outside_root"])[0], "NEXT: " + list(S.schema()["deny_text"]["entry_evidence_outside_root"])[1]])
        self.assertIn("repo-relative", r["text"])
        self.assertIn("evidence path outside the repo root: " + self.OUTSIDE, r["text"])         # the detail still names the path
        self.assertEqual(kinds(specs), ["reg_denied"])

    def test_another_entry_problem_keeps_the_kind_sentence(self):
        r, _specs = decide(skill([entry(evidence=[self.OUTSIDE], claim_kind="nonsense")]))
        self.assertEqual([r["text"].split("\n")[0].split(" \u2014 ", 1)[1], r["text"].split("\n")[1]], [list(S.schema()["deny_text"]["entry"])[0], "NEXT: " + list(S.schema()["deny_text"]["entry"])[1]])
    def test_fixed_evidence_path_still_registers_regression_guard(self):
        led = Led()
        r, specs = decide(skill([entry(evidence=[self.OUTSIDE])]), led)
        self.assertEqual(r["kind"], "entry")
        led.rows = L.pseudo_rows(led.rows, specs, NOW)
        r, specs = decide(skill([entry(evidence=["cmd:pytest -q"])], tool_use_id="t2"), led)
        self.assertEqual((r["kind"], kinds(specs)), ("registered", ["declared"]))


if __name__ == "__main__":
    unittest.main()
