#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The main thread's executable path for a claim that rests and was never audited ( rest, NF-05, BD-10,
extra-1, extra-5 of the claim-audit telemetry cross-check):

  * an author hold that ends while a claim of the author is PENDING with no vote seat in any round orphans the claim with
    cause `never-audited` instead of handing it to main as AWAITING_MAIN(handed); a claim that had a vote seat keeps the old hand-off.
  * RC-S2: decision option `re-audit` returns a resting claim (AWAITING_MAIN or ORPHANED, not at the round cap) that never had a vote
    seat to REGISTERED, so a by-id dispatch is eligible again; it is refused for an audited claim (`reaudit_refused`).
  * BD-10: a decided fix-full or fix-staged claim that was never audited still takes `re-audit` (the decided fix has no executable
    path while the by-id dispatch is refused in AWAITING_MAIN).
  * The main notice and the step-hold line list per claim only the options the fold accepts, the notice lists the label to id map,
    and the step-hold text no longer offers a by-id dispatch for states where it is refused.
  * The deny texts `no_eligible`, `duplicate` and `entry` name the state tool, `claim_funnel.py ids <task>` (per-batch claim files) and the dispatcher card state table;
    the duplicate reply names the matching claim id and state.
  * The dispatcher card's state table offers a by-id dispatch exactly for the states `dispatch_problems` accepts.
  * The CLAUDE.md Claim Audit bullet states the two-call flow and the ledger path.
  * The MANIFEST covers of every test file that covers `claim-author-hold.py` list the register gate and `_claim_render.py`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_main_reaudit.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import claim_reference_model as M  # noqa: E402

SESSION = "s1"
MAIN = "s1:main"
AUTHOR = "s1:plan"
T0 = 10_000.0
NOW = T0 + 300
PROVE = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent"}
REFUTE = {"scope": "core", "impact": "part", "cost": "S"}


def opt(name, risk="LOW", income="FULL", cost="S", reversible=True):
    return {"option": name, "risk": risk, "income": income, "cost": cost, "reversible": reversible}


def rec(cid, chosen, **kw):
    return {"claim_id": cid, "options": [opt(chosen)], "chosen": chosen, **kw}


def carrier(*records):
    return "done\n```claim-decisions\n" + json.dumps({"claim_followups": list(records)}) + "\n```\n"


class Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid, owner=MAIN, at=None, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": T0 + len(self.rows) if at is None else at, "kind": kind,
                          "claim_id": cid, "owner": owner, "data": data})
        return self

    def declare(self, cid="c1", owner=MAIN, label=None, text=None, **kw):
        return self.add("declared", cid, owner, text=text or f"text of {cid}", evidence=["cmd:pytest -q"], claim_kind="other",
                        label=label or f"l-{cid}", **kw)

    def seatless_handed(self, cid="c1", owner=AUTHOR, **kw):
        """A claim of an author whose round 1 opened with no vote seat, then the author hold ended at the ceiling."""
        self.declare(cid, owner, **kw)
        self.add("dispatched", cid, owner, round=1)
        return self.add("handed_to_main", None, owner, cause="ceiling")

    def failed(self, cid="c1", owner=MAIN, **kw):
        self.declare(cid, owner, **kw)
        self.add("dispatched", cid, owner, round=1)
        self.add("reviewer_launched", cid, owner, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
        for i in range(2):
            self.add("verdict", cid, owner, round=1, revision=1, seat=f"s{i}", verdict="REFUTE", prompt_ok=True, finding=REFUTE)
        return self

    def rev_capped(self, cid="c1", owner=MAIN, **kw):
        """A REGISTERED claim whose amendment cap was spent: AWAITING_MAIN(revision-cap) with no round ever opened."""
        self.declare(cid, owner, **kw)
        return self.add("rev_exhausted", cid, owner, revision=1)

    def fold(self, now=NOW):
        return F.fold(self.rows, now)


def stop(led, text="no block here", now=NOW):
    fold = led.fold(now)
    return ST.stop_decision({"session_id": SESSION, "last_assistant_message": text}, led.rows, fold, now, ks=(False, "", []), env={},
                            carrier=ST.UNSET, root="/nonexistent")


def run(led, text="no block here", now=NOW):
    res, specs = stop(led, text, now)
    led.rows = L.pseudo_rows(led.rows, specs, now)
    return res, specs, led.fold(now)


def notice_line(reason, cid):
    return next(line for line in (ln.removeprefix("DETAIL: ") for ln in reason.split("\n")) if line.startswith(f"- claim {cid} ("))


# ----
class HoldReleaseOfASeatlessRound(unittest.TestCase):
    def test_hg007_a_never_audited_pending_claim_at_hold_release_is_orphaned_never_audited(self):
        c = Led().seatless_handed().fold().claims["c1"]
        self.assertEqual((c.state, c.cause), ("ORPHANED", "never-audited"))

    def test_hg007_a_claim_that_had_a_vote_seat_keeps_the_hand_off_to_main(self):
        led = Led().declare("c1", AUTHOR)
        led.add("dispatched", "c1", AUTHOR, round=1)
        for i in range(3):          # round 1 with three vote seats and no quorum: the fold opens round 2, which has no seat yet
            led.add("reviewer_launched", "c1", AUTHOR, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
        for i, v in enumerate(("CONFIRM", "REFUTE", "INSUFFICIENT")):
            led.add("verdict", "c1", AUTHOR, round=1, revision=1, seat=f"s{i}", verdict=v, prompt_ok=True,
                    **({} if v == "CONFIRM" else {"finding": REFUTE}))
        self.assertEqual(led.fold().claims["c1"].state, "PENDING")
        led.add("handed_to_main", None, AUTHOR, cause="ceiling")
        c = led.fold().claims["c1"]
        self.assertEqual((c.state, c.cause), ("AWAITING_MAIN", "handed"))

    def test_hg007_the_reference_model_releases_the_same_way(self):
        m = M.Model()
        c = m.declare(0, "a1")
        m.dispatch_batch(1, [c.cid], proved=True)
        self.assertEqual(c.state, "PENDING")
        m.release_hold("a1")
        self.assertEqual((c.state, c.cause), ("ORPHANED", "never-audited"))


# ---- RC-S2 re-audit and BD-10 ----------------------------------------------------------------------------------------------------
class ReAuditDecision(unittest.TestCase):
    def test_rcs2_the_schema_lists_re_audit(self):
        self.assertIn("re-audit", S.schema()["enums"]["decision_option"])
        self.assertIn("reaudit_refused", S.schema()["ladder_rejected_kinds"])

    def test_rcs2_a_re_audit_row_on_a_never_audited_awaiting_main_claim_gives_registered(self):
        led = Led().rev_capped()
        self.assertEqual(led.fold().claims["c1"].state, "AWAITING_MAIN")
        led.add("decision", "c1", chosen="re-audit")
        c = led.fold().claims["c1"]
        self.assertEqual((c.state, c.cause, c.decided), ("REGISTERED", "re-audit", ""))

    def test_rcs2_a_re_audit_row_on_an_orphaned_never_audited_claim_gives_registered_and_the_by_id_dispatch_is_eligible(self):
        led = Led().seatless_handed()
        led.add("decision", "c1", owner=MAIN, chosen="re-audit")
        f = led.fold()
        self.assertEqual(f.claims["c1"].state, "REGISTERED")
        self.assertEqual(S.dispatch_problems({"c1": f.claims["c1"].state}), [])

    def test_rcs2_re_audit_is_refused_for_an_audited_claim(self):
        led = Led().failed(critical=True, downstream="implement")
        led.add("decision", "c1", chosen="re-audit")
        self.assertEqual(led.fold().claims["c1"].state, "FAIL")

    def test_rcs2_through_the_main_stop_a_re_audit_record_is_accepted_for_a_never_audited_claim(self):
        led = Led().rev_capped()
        res, specs, f = run(led, carrier(rec("c1", "re-audit")))
        self.assertIn("decision", [s[0] for s in specs])
        self.assertEqual(f.claims["c1"].state, "REGISTERED")

    def test_rcs2_through_the_main_stop_a_re_audit_record_for_an_audited_claim_is_refused_reaudit_refused(self):
        led = Led().failed(critical=True)
        _res, specs, f = run(led, carrier(rec("c1", "re-audit")))
        rej = [s[3] for s in specs if s[0] == "ladder_rejected"]
        self.assertEqual([r["why"] for r in rej], ["reaudit_refused"])
        self.assertNotEqual(f.claims["c1"].state, "REGISTERED")

    def test_bd10_a_decided_fix_full_claim_that_was_never_audited_takes_re_audit(self):
        led = Led().rev_capped()
        _r, _s, f = run(led, carrier(rec("c1", "fix-full")))
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].decided), ("AWAITING_MAIN", "fix-full"))
        _r, specs, f = run(led, carrier(rec("c1", "re-audit")), now=NOW + 10)
        self.assertEqual([s[0] for s in specs if s[0] in ("decision", "ladder_rejected")], ["decision"])
        self.assertEqual(f.claims["c1"].state, "REGISTERED")

    def test_bd10_the_reference_model_takes_the_same_exit(self):
        m = M.Model()
        c = m.declare(0, "main")
        m._set(c, "AWAITING_MAIN", "revision-cap")
        c.rev_exhausted = True
        self.assertEqual(m.record_outcome(1, c.cid, rec(c.cid, "fix-full")), ("accept", "fix-full"))
        self.assertEqual(m.record_outcome(2, c.cid, rec(c.cid, "re-audit")), ("accept", "re-audit"))
        self.assertEqual((c.state, c.decided), ("REGISTERED", ""))


# ---- notice, step hold and label map -------------------------------------------------------------------------------------------
class NoticeOptions(unittest.TestCase):
    def test_rcs2_the_notice_of_a_blocking_claim_with_a_downstream_does_not_list_contain(self):
        led = Led().failed(critical=True, downstream="implement")
        res, _s, _f = run(led)
        line = notice_line(res["reason"], "c1")
        self.assertIn("options: fix-full, fix-staged, hold-step", line)
        opts_part = line.split("; options:", 1)[1]
        self.assertNotIn("contain", opts_part)
        self.assertNotIn("re-audit", opts_part)

    def test_rcs2_the_notice_of_a_never_audited_claim_lists_re_audit(self):
        led = Led().rev_capped(critical=True)
        res, _s, _f = run(led)
        self.assertIn("re-audit", notice_line(res["reason"], "c1"))

    def test_nf05_the_notice_lists_the_label_to_id_map_and_the_ids_command(self):
        led = Led().failed(critical=True, label="cache-bound")
        res, _s, _f = run(led)
        self.assertIn("cache-bound -> c1", res["reason"])
        self.assertIn("claim_funnel.py ids", res["reason"])

    def test_rcs2_the_step_hold_text_does_not_offer_a_by_id_dispatch_for_a_failed_claim(self):
        led = Led().failed(critical=True, downstream="implement")
        led.add("hold_opened_step", "c1", type="implement", source="deny")
        res, _s, _f = run(led)
        self.assertIn("[step_hold]", res["reason"])
        self.assertNotIn("dispatch it by id", res["reason"])


# ---- deny texts ( NF-05) --------------------------------------------------------------------------------------------------
def entry(**kw):
    e = {"label": "l1", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
         "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
    e.update(kw)
    return e


def sub_agent(entries, agent_id="a2"):
    """A dispatcher call by a subagent that does not own the claims (main and the owner get the id of an open duplicate back, )."""
    return {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Agent", "agent_id": agent_id,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps(entries)}}


def skill(entries):
    return {"session_id": SESSION, "tool_use_id": "t1", "tool_name": "Skill",
            "tool_input": {"skill": "claim-audit", "args": entries if isinstance(entries, str) else json.dumps(entries)}}


def gate(payload, led):
    return G.gate_decision(payload, led.rows, led.fold(), NOW, {}, root=None, ks=None, env=PROVE)


class DenyTexts(unittest.TestCase):
    POINTERS = {
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json no_eligible/duplicate no longer point at the agent card file (text owned once);
        # failure was "'claim-audit-dispatcher.md' not found in 'claim-dispatch-gate: denied (no_eligib"; verdict: TEST-WRONG;
        # evidence: SID-009 M2; action: test edited.
        "no_eligible": ("claim_funnel.py status", "claim_funnel.py ids"),
        "duplicate": ("claim_funnel.py status", "claim_funnel.py ids"),
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json entry cause names the ids tool only (status is for the id kinds);
        # failure was "'claim_funnel.py status' not found in 'claim-dispatch-gate: denied (entry) — the"; verdict: TEST-WRONG;
        # evidence: SID-009 M2; action: test edited.
        "entry": ("claim_funnel.py ids", "CLAIMS-YAML:"),
    }

    def test_hg017_no_eligible_duplicate_and_entry_name_the_state_tool_the_id_map_and_the_card(self):
        led = Led().declare("c1", MAIN, label="l1", text="the cache is bounded")
        led.add("dispatched", "c1", round=1)
        cases = {
            "no_eligible": skill([{"claim_id": "c1"}]),
            "duplicate": sub_agent([entry(label="l2")]),
            "entry": skill("not json at all"),
        }
        for kind, payload in cases.items():
            r, _specs = gate(payload, led)
            self.assertEqual(r["kind"], kind)
            for p in self.POINTERS[kind]:
                self.assertIn(p, r["text"], (kind, p))

    def test_nf05_the_duplicate_reply_names_the_matching_claim_id_and_state(self):
        led = Led().declare("c1", MAIN, label="l1", text="the cache is bounded")
        r, _specs = gate(sub_agent([entry(label="l2")]), led)
        self.assertEqual(r["kind"], "duplicate")
        self.assertIn("is claim c1 (REGISTERED)", r["text"])


# ---- dispatcher card, CLAUDE.md, MANIFEST ----------------------------------------------------------------------------------------
def _read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


class CardAndBullet(unittest.TestCase):
    def test_extra1_the_card_offers_a_by_id_dispatch_exactly_for_the_states_dispatch_problems_accepts(self):
        rows = {}
        for line in _read(".claude", "agents", "claim-audit-dispatcher.md").split("\n"):
            m = re.match(r"\| `([A-Z_]+)` \|(.*)\|(.*)\|\s*$", line)
            if m:
                rows[m.group(1)] = m.group(3)
        self.assertIn("ORPHANED", rows)
        for state, may in rows.items():
            offers = re.search(r"dispatch it( again)? by id", may, re.I) is not None
            self.assertEqual(offers, S.dispatch_problems({"x": state}) == [], (state, may))
        self.assertIn("never-audited", rows["ORPHANED"] + _read(".claude", "agents", "claim-audit-dispatcher.md"))
        self.assertIn("re-audit", rows["ORPHANED"])

    def test_extra5_the_claude_md_bullet_states_the_two_call_flow_and_the_ledger_path(self):
        lines = _read("CLAUDE.md").split("\n")
        at = next(k for k, line in enumerate(lines) if line.startswith("- **Claim Audit Verification"))
        steps = []
        for line in lines[at + 1:]:
            if not line.startswith("  "):
                break
            steps.append(line)
        bullet = "\n".join([lines[at]] + steps)
        self.assertNotIn("the dispatcher launches the reviewers in that call", bullet)
        self.assertIn(".laiath/.claim-ledger/", bullet)
        self.assertRegex(bullet, r"second call|two calls")
        self.assertIn("by id", bullet)


class ManifestCovers(unittest.TestCase):
    def test_s_impl_1_the_hold_tests_cover_the_register_gate_and_the_renderer(self):
        spec = importlib.util.spec_from_file_location("run_tests_manifest", os.path.join(TESTS_DIR, "run_tests.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        hold = [k for k, v in mod.MANIFEST.items() if ".claude/hooks/claim-author-hold.py" in v["covers"]]
        self.assertTrue(hold)
        render_only = {"claim_audit/test_claim_author_text.py", "claim_audit/test_claim_handoff_notice.py", "claim_audit/test_claim_author_hold_bg.py",
                       "claim_audit/test_handback_denied_not_delivered.py"}          # the last one names claim-author-hold.py as a `_handback` reader and never runs the register gate
        for k in hold:
            need = (".claude/hooks/_claim_render.py",) if k in render_only else (".claude/hooks/claim-author-register-gate.py", ".claude/hooks/_claim_render.py")
            for n in need:
                self.assertIn(n, mod.MANIFEST[k]["covers"], k)


# ---- claim_funnel status ------------------------------------------------------------------------------------------------------------
class FunnelStatus(unittest.TestCase):
    def test_rcs2_status_prints_the_options_the_fold_accepts(self):
        spec = importlib.util.spec_from_file_location("claim_funnel_t", os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py"))
        cf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cf)
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            L.append(root, SESSION, "declared", "c1", MAIN, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "l1"}, at=T0)
            L.append(root, SESSION, "rev_exhausted", "c1", MAIN, {"revision": 1}, at=T0 + 1)
            lines = cf.status(root, "c1", now=T0 + 2)
        self.assertIn("options: fix-full, fix-staged, contain, defer, re-audit", lines)


if __name__ == "__main__":
    unittest.main()
