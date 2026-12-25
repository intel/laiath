#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Outcome table of `claim-author-hold` (S3 plan section 3): one test per row, H-01 to H-29 plus H-02b, H-04b, H-04c, H-07b and
H-23b, run on `_claim_author.author_decision` over ledgers built row by row (the same decide function the hook shell hands to
`_claim_ledger.transact` and `claim_funnel.py replay` calls). Each test asserts the decision, the block kind, the rows written
(kind and fields) and, where the row changes state, the fold of the ledger after the rows. Also here: the grammar parser
(`parse_author_return`) and the fold rules of the hold (`Fold.holds`, `hold_state`, `owner_hold_live`, `finding_ids`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_decision.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_decision.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION, AGENT = "s1", "a1"
OWNER = f"{SESSION}:{AGENT}"
OTHER = f"{SESSION}:a2"
T0 = 10_000.0
FINDING = {1: {"scope": "wording", "impact": "none", "cost": "S"},
           2: {"scope": "core", "impact": "part", "cost": "S"},
           3: {"scope": "core", "impact": "irreversible", "cost": "M"}}


class Led:
    """A ledger built row by row; `fail`, `passed`, `pending`, `registered` and `unresolved` leave the claim in that state."""

    def __init__(self):
        self.rows = []

    def add(self, _kind, cid, at, owner=OWNER, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": at, "kind": _kind, "claim_id": cid, "owner": owner, "data": data})
        return self

    def registered(self, cid, at=T0, owner=OWNER, **kw):
        return self.add("declared", cid, at, owner, **{"claim_kind": "other", "text": f"text of {cid}", **kw})

    def pending(self, cid, at=T0, owner=OWNER, **kw):
        self.registered(cid, at, owner, **kw)
        self.add("dispatched", cid, at + 1, owner, round=1)
        return self.add("reviewer_launched", cid, at + 1, owner, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)

    def verdicts(self, cid, at, vs, sev=2, owner=OWNER, rnd=1):
        for i, v in enumerate(vs):
            d = {"round": rnd, "revision": 1, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = FINDING[sev]
            self.add("verdict", cid, at + i, owner, **d)
        return self

    def passed(self, cid, at=T0, owner=OWNER, **kw):
        self.pending(cid, at, owner, **kw)
        return self.verdicts(cid, at + 2, ["CONFIRM", "CONFIRM"], owner=owner)

    def fail(self, cid, sev=2, at=T0, owner=OWNER, **kw):
        self.pending(cid, at, owner, **kw)
        return self.verdicts(cid, at + 2, ["REFUTE", "REFUTE"], sev, owner)

    def unresolved(self, cid, at=T0, owner=OWNER):
        self.pending(cid, at, owner)
        self.verdicts(cid, at + 2, ["CONFIRM", "REFUTE", "INSUFFICIENT"])
        return self.verdicts(cid, at + 10, ["CONFIRM", "REFUTE", "INSUFFICIENT"], rnd=2)


class Files:
    """The file facts the decision asks for: `exists` (path in the set) and `newer_than` (modification time after `ts`)."""

    def __init__(self, **mtimes):
        self.m = {k.replace("__", "/").replace("_", "."): v for k, v in mtimes.items()}

    def exists(self, path):
        return path in self.m

    def newer_than(self, path, ts):
        return path in self.m and self.m[path] > ts


FILES = Files(out_md=T0 + 500, fix_py=T0 + 500, old_py=T0 - 100)       # "out.md", "fix.py" (after the verdicts), "old.py" (before)


def ret(claims=("c1",), disp=(), state="done", artifact="out.md"):
    """A final report ending in the author-return block."""
    block = {"claims": list(claims), "claim-dispositions": list(disp), "status": {"state": state, "artifact": artifact}}
    return "I finished.\n\n```json\n" + json.dumps(block) + "\n```\n"


def disp(cid, fid, action="corrected", ref="fix.py"):
    return {"claim_id": cid, "finding_id": fid, "action": action, "ref": ref}


def dall(led, cid, action="corrected", ref="fix.py", now=T0 + 600):
    """One disposition for every finding of the claim: a claim closes only when all its open findings are disposed of."""
    return [disp(cid, i, action, ref) for i in F.fold(led.rows, now).finding_ids(cid)[1]]


def decide(led, report, now=T0 + 600, fs=FILES, waited=False, background=False, ks=None, reconcile=None, agent="debug", agent_id=AGENT,
           session=SESSION, rows=None, handback=False):
    rows = led.rows if rows is None else rows
    fold = F.fold(rows, now)
    view = {"agent_type": agent, "agent_id": agent_id, "session_id": session, "report": report, "fs": fs, "background": background,
            "waited": waited, "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
            "handback_delivered": handback}
    return A.author_decision(view, rows, fold, now, ks, reconcile)


def kinds(specs):
    return [s[0] for s in specs]


def after(led, specs, now=T0 + 600):
    return F.fold(L.pseudo_rows(led.rows, specs, now), now)


def fid(led, cid, now=T0 + 600):
    return F.fold(led.rows, now).finding_ids(cid)[0]


def row_of(specs, kind):
    return [s for s in specs if s[0] == kind][0]


class Base(unittest.TestCase):
    def assertBlock(self, out, kind, counted=True, **block_kw):
        res, specs = out
        self.assertEqual((res["decision"], res.get("kind")), ("block", kind), out)
        blk = row_of(specs, "hold_block")
        self.assertEqual(blk[3]["kind"], kind)
        self.assertEqual(res["reason"], A.block_text(kind, **block_kw))
        self.assertNotIn("additionalContext", json.dumps(res))
        self.assertEqual(res["free"], not counted)
        return blk

    def state(self, led, specs, cid="c1"):
        c = after(led, specs).claims[cid]
        return c.state, c.cause


class TestOpenAndClose(Base):
    def test_h01_no_claim_is_blocked_once_and_a_row_is_written(self):
        """G14, G43 (CA-3, UD-1: a claim is mandatory): an author that stops with no claim of its own is held, it is no longer let go in silence."""
        led = Led()
        res, specs = decide(led, ret())
        self.assertEqual(kinds(specs), ["hold_opened_author", "hold_block"])
        self.assertEqual(row_of(specs, "hold_opened_author")[3], {"owner": OWNER, "claims": []})
        blk = self.assertBlock((res, specs), "author-no-claim")
        self.assertEqual(blk[3], {"n": 1, "kind": "author-no-claim", "claims": []})
        led = Led().passed("c9", owner=OTHER)               # another agent's claim is not this agent's claim
        res, specs = decide(led, "")
        self.assertBlock((res, specs), "author-no-claim")
        self.assertIsNone(F.fold(led.rows, T0 + 600).hold_state(OWNER))
        self.assertEqual(after(led, specs).hold_state(OWNER)["stops"], 1)

    def test_an_agent_that_is_no_author_or_has_no_usable_session_is_none(self):
        led = Led().fail("c1")
        for agent in ("claim-reviewer", "implement", "", None, 7):
            self.assertEqual(decide(led, "", agent=agent), ({"decision": "none"}, []), agent)
        for session in ("", None, 5, ["s"]):
            self.assertEqual(decide(led, "", session=session), ({"decision": "none"}, []), session)

    def test_the_author_agents_of_the_schema_are_the_nine_of_the_plan_and_no_audit_agent_is_one(self):
        sch = S.schema()
        self.assertEqual(sch["author_agents"], ["red-team", "check", "kernel-design-impl", "plan", "debug", "kernel-perf-optimization", "profiling", "scope", "research"])
        self.assertFalse(set(sch["author_agents"]) & set(sch["audit_agents"]))
        led = Led().passed("c1")
        for agent in sch["author_agents"]:
            self.assertEqual(decide(led, ret(), agent=agent)[0]["decision"], "allow", agent)

    def test_h02_all_claims_closed_allows_and_ends_the_hold(self):
        led = Led().passed("c1").registered("c2", owner=OTHER)
        led.registered("c3").add("ceiling", "c3", T0 + 5, round=1)         # ORPHANED(ceiling)
        led.fail("c4", sev=2, at=T0 + 20)
        led.add("handed_to_main", None, T0 + 30, cause="c1", claims=[])    # evidence only: the hold is live, so it hands c4 off
        res, specs = decide(led, "")
        self.assertEqual(res["decision"], "allow")
        f = after(led, specs)
        self.assertEqual(kinds(specs), [])                                 # the hold is already over: nothing more to write
        self.assertFalse(f.owner_hold_live(OWNER))
        led2 = Led().passed("c1")
        led2.registered("c3").add("ceiling", "c3", T0 + 5, round=1)
        res, specs = decide(led2, ret())                                   # G18: the closed return is read too
        self.assertEqual((res["decision"], res["why"]), ("allow", "closed"))
        self.assertEqual(kinds(specs), ["hold_opened_author", "closed_disposition"])
        self.assertEqual(row_of(specs, "closed_disposition")[3], {"dispositions": [], "state": "done"})
        f = after(led2, specs)
        self.assertEqual((f.claims["c1"].state, f.claims["c3"].state), ("PASS", "ORPHANED"))
        self.assertFalse(f.owner_hold_live(OWNER))

    def test_h02_awaiting_main_and_orphaned_claims_are_no_defect(self):
        led = Led().registered("c1").add("ceiling", "c1", T0 + 1, round=1)
        led.unresolved("c2", at=T0 + 10)
        f = F.fold(led.rows, T0 + 600)
        self.assertEqual(f.claims["c1"].state, "ORPHANED")
        self.assertEqual(f.claims["c2"].state, "UNRESOLVED")              # the defect that keeps this ledger open
        led.rows = [r for r in led.rows if r["claim_id"] != "c2"]
        led.registered("c3", at=T0 + 10).fail("c3", at=T0 + 10)
        led.rows = [r for r in led.rows if r["claim_id"] != "c3"]
        res, specs = decide(led, ret())
        self.assertEqual(res["decision"], "allow")

    def test_h03_the_first_stop_opens_the_hold_once(self):
        led = Led().fail("c1")
        res, specs = decide(led, "no block at all")
        self.assertEqual(kinds(specs), ["hold_opened_author", "hold_block"])
        opened = row_of(specs, "hold_opened_author")
        self.assertEqual((opened[2], opened[3]), (OWNER, {"owner": OWNER, "claims": ["c1"]}))
        f = after(led, specs)
        self.assertEqual((f.hold_state(OWNER)["row"], f.hold_state(OWNER)["blocks"]), (True, 1))
        led.rows = L.pseudo_rows(led.rows, specs, T0 + 600)               # the second stop finds the row
        res, specs = decide(led, "no block at all", now=T0 + 601)
        self.assertEqual(kinds(specs), ["hold_block"])
        self.assertEqual(row_of(specs, "hold_block")[3]["n"], 2)

    def test_h28_a_duplicate_stop_after_the_close_allows_and_writes_nothing(self):
        led = Led().fail("c1")
        res, specs = decide(led, ret(disp=dall(led, "c1")))
        self.assertEqual(res["decision"], "allow")
        led.rows = L.pseudo_rows(led.rows, specs, T0 + 600)
        res2, specs2 = decide(led, ret(disp=dall(led, "c1")), now=T0 + 601)
        self.assertEqual((res2["decision"], res2["why"], specs2), ("allow", "ended", []))

    def test_h24_stop_hook_active_is_no_release_signal(self):
        led = Led().fail("c1")
        res, _s = decide(led, "")
        out = decide(led, "", agent=None)                                  # the flag is no field of the decision's view
        self.assertEqual(res["decision"], "block")
        import _claim_author
        with open(_claim_author.__file__, encoding="utf-8") as f:
            code = [ln for ln in f.read().splitlines() if not ln.lstrip().startswith("#")]
        body = "\n".join(code[code.index("def author_decision(view, rows, fold, now, ks=None, reconcile=None):"):])
        self.assertNotIn("stop_hook_active", body.split('"""')[2] + body.split("def _decide")[1])    # no code of the decision reads the flag
        self.assertEqual(out[0]["decision"], "none")


class TestReturnDefects(Base):
    def setUp(self):
        self.led = Led().fail("c1", sev=2)
        self.f1 = fid(self.led, "c1")[0]

    def test_h02b_an_outstanding_claim_blocks_whatever_the_status_says(self):
        for st, art in (("done", "out.md"), ("blocked", "out.md")):
            blk = self.assertBlock(decide(self.led, ret(state=st, artifact=art)), "author-outstanding-claims")
            self.assertEqual(blk[3]["claims"], ["c1"])
        led = Led().registered("c1")
        self.assertBlock(decide(led, ret()), "author-outstanding-claims")
        led = Led().unresolved("c1")
        self.assertEqual(F.fold(led.rows, T0 + 600).claims["c1"].state, "UNRESOLVED")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the unresolved-claim block text was rewritten (amendment form, C7 and C8 DETAIL lines) and differs from the plain outstanding text;
        # failure was "none: the old assertBlock(kind) passed and so could not tell the unresolved text from the plain one"; verdict: TEST-WRONG (assertion too weak, now compares the exact text);
        # evidence: assertBlock at test_claim_author_decision.py:150 compares res["reason"] with A.block_text(kind, **block_kw); action: test edited (claim_ids and unresolved passed through).
        self.assertBlock(decide(led, ret(state="blocked")), "author-outstanding-claims", claim_ids=["c1"], unresolved=True)   # the unresolved text

    def test_h20_unresolved_and_failed_claims_block_and_never_hand_off_at_once(self):
        led = Led().unresolved("c1").fail("c2", at=T0 + 20)
        res, specs = decide(led, ret(claims=("c1", "c2")))
        self.assertEqual((res["decision"], res["kind"]), ("block", "author-outstanding-claims"))
        self.assertEqual(row_of(specs, "hold_block")[3]["claims"], ["c1", "c2"])
        self.assertNotIn("handed_to_main", kinds(specs))

    def test_h04_an_empty_claims_array_blocks(self):
        self.assertBlock(decide(self.led, ret(claims=())), "author-empty-claims")

    def test_h04b_an_id_the_agent_does_not_own_blocks_even_when_it_is_a_pass(self):
        led = Led().passed("c9", owner=OTHER).fail("c1", at=T0 + 20)
        blk = self.assertBlock(decide(led, ret(claims=("c1", "c9"))), "author-foreign-id")
        self.assertEqual(blk[3]["claims"], ["c9"])
        self.assertBlock(decide(led, ret(claims=("c1", "zzz"))), "author-foreign-id")      # an id of no claim at all

    def test_h04c_an_orphaned_by_ceiling_claim_is_admitted_the_other_defects_still_hold(self):
        led = Led().registered("c1").add("ceiling", "c1", T0 + 1, round=1)
        led.registered("c2", at=T0 + 2)
        self.assertEqual(F.fold(led.rows, T0 + 600).claims["c1"].cause, "ceiling")
        blk = self.assertBlock(decide(led, ret(claims=("c1", "c2"))), "author-outstanding-claims")
        self.assertEqual(blk[3]["claims"], ["c2"])                          # c1 is no defect
        led.add("dispatched", "c2", T0 + 3, round=1).add("verdict", "c2", T0 + 4, round=1, revision=1, seat="s0", verdict="CONFIRM", prompt_ok=True)
        led.add("verdict", "c2", T0 + 5, round=1, revision=1, seat="s1", verdict="CONFIRM", prompt_ok=True)
        res, specs = decide(led, ret(claims=("c1", "c2")))
        self.assertEqual(res["decision"], "allow")

    def test_h05_a_return_without_the_three_parts_is_a_grammar_block(self):
        bad = ["", "all done", "```json\n{}\n```", "```json\n[1]\n```", "```json\n{\"claims\": [\"c1\"]}\n```",
               "```json\nnot json\n```",
               json.dumps({"claims": ["c1"], "claim-dispositions": [], "status": {"state": "done"}})]       # unfenced
        for report in bad:
            self.assertBlock(decide(self.led, report), "author-grammar")
        notlast = ret() + "\n```\nprint(1)\n```\n"                         # the return is the LAST block of the report
        self.assertBlock(decide(self.led, notlast), "author-grammar")

    def test_h06_a_disposition_with_an_unknown_finding_or_a_foreign_claim_blocks(self):
        self.assertBlock(decide(self.led, ret(disp=[disp("c1", "f1.9.9")])), "author-unknown-finding")
        led = Led().fail("c1").fail("c2", at=T0 + 20, owner=OTHER)
        theirs = fid(led, "c2")[0]
        self.assertBlock(decide(led, ret(disp=[disp("c2", theirs)])), "author-unknown-finding")
        self.assertBlock(decide(led, ret(disp=[disp("nope", theirs)])), "author-unknown-finding")

    def test_h07_corrected_with_an_empty_ref_blocks(self):
        for ref in ("", "   "):
            self.assertBlock(decide(self.led, ret(disp=[disp("c1", self.f1, ref=ref)])), "author-no-ref")

    def test_h07b_corrected_outside_a_non_blocking_grade_2_fail_or_with_a_stale_or_foreign_ref_blocks(self):
        k = "author-corrected-not-allowed"
        self.assertBlock(decide(self.led, ret(disp=dall(self.led, "c1", ref="old.py"))), k)          # older than the verdict
        self.assertBlock(decide(self.led, ret(disp=[disp("c1", self.f1, ref="missing.py")])), k)
        self.assertBlock(decide(self.led, ret(disp=[disp("c1", self.f1, ref="../x")]), fs=A.RepoFs(os.path.dirname(HERE))), k)
        self.assertBlock(decide(self.led, ret(disp=[disp("c1", self.f1)]), fs=None), k)               # no file facts: not admitted
        for sev, kw in ((1, {}), (3, {}), (2, {"critical": True}), (2, {"irrev": True})):             # grade 1, 3, blocking class
            led = Led().fail("c1", sev=sev, **kw)
            f = F.fold(led.rows, T0 + 600)
            self.assertEqual(f.claims["c1"].state, "FAIL")
            self.assertBlock(decide(led, ret(disp=[disp("c1", f.finding_ids("c1")[0][0])])), k)
        led = Led().registered("c1")
        led.fail("c2", at=T0 + 20)                                        # `corrected` on a claim that has not failed
        f2 = fid(led, "c2")[0]
        self.assertBlock(decide(led, ret(claims=("c1", "c2"), disp=[disp("c1", f2)])), "author-unknown-finding")

    def test_h08_acknowledged_outside_a_non_blocking_grade_1_fail_blocks(self):
        k = "author-ack-not-allowed"
        self.assertBlock(decide(self.led, ret(disp=[disp("c1", self.f1, "acknowledged", "")])), k)    # grade 2
        for sev, kw in ((3, {}), (1, {"critical": True}), (1, {"irrev": True})):
            led = Led().fail("c1", sev=sev, **kw)
            f = F.fold(led.rows, T0 + 600)
            self.assertEqual(f.claims["c1"].state, "FAIL")
            self.assertBlock(decide(led, ret(disp=[disp("c1", f.finding_ids("c1")[0][0], "acknowledged", "")])), k)

    def test_the_first_defect_in_the_listed_order_is_the_one_block_of_the_stop(self):
        res, specs = decide(self.led, ret(claims=(), disp=[disp("c1", "f9"), disp("c1", self.f1, ref="")], state="waiting", artifact=""))
        self.assertEqual(kinds(specs), ["hold_opened_author", "hold_block"])
        self.assertEqual(res["kind"], "author-empty-claims")


class TestAdmitted(Base):
    def test_h09_valid_dispositions_with_a_done_status_close_the_claims_and_the_hold(self):
        led = Led().fail("c1", sev=2).fail("c2", sev=1, at=T0 + 20)
        d = dall(led, "c1") + dall(led, "c2", "acknowledged", "")
        res, specs = decide(led, ret(claims=("c1", "c2"), disp=d))
        self.assertEqual((res["decision"], res["why"]), ("allow", "done"))
        self.assertEqual(kinds(specs), ["hold_opened_author", "handed_to_main", "closed_disposition"])     # G21: the WARN and NOTE go to main
        self.assertEqual(row_of(specs, "closed_disposition")[3], {"dispositions": d, "state": "done"})
        f = after(led, specs)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("CORRECTED", "corrected"))
        self.assertEqual((f.claims["c2"].state, f.claims["c2"].cause), ("DEFERRED", "acknowledged"))
        self.assertFalse(f.owner_hold_live(OWNER))

    def test_h09_a_claim_closes_only_when_every_open_finding_is_disposed(self):
        led = Led().pending("c1").verdicts("c1", T0 + 2, ["REFUTE", "REFUTE"], sev=2)
        ids = fid(led, "c1")
        self.assertEqual(len(ids), 2)
        res, specs = decide(led, ret(disp=[disp("c1", ids[0])]))
        self.assertEqual(res["kind"], "author-outstanding-claims")        # one of two findings: the claim stays failed
        res, specs = decide(led, ret(disp=[disp("c1", i) for i in ids]))
        self.assertEqual(res["decision"], "allow")
        self.assertEqual(self.state(led, specs), ("CORRECTED", "corrected"))

    def test_h10_a_done_status_needs_an_existing_artifact_inside_the_repository(self):
        led = Led().fail("c1")
        d = dall(led, "c1")
        for art in ("", "nothing.md", "../etc/passwd", "/etc/passwd"):
            self.assertBlock(decide(led, ret(disp=d, artifact=art)), "author-artifact-missing")
        led1 = Led().fail("c1", sev=1)
        self.assertBlock(decide(led1, ret(disp=dall(led1, "c1", "acknowledged", "")), fs=None), "author-artifact-missing")
        self.assertBlock(decide(led, ret(disp=d, artifact="x" * 5000)), "author-grammar")      # an over-long field is a grammar error
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "d"))
            real = A.RepoFs(td)
            self.assertTrue(real.exists("d"))                              # a directory is an artifact too
            self.assertFalse(real.exists(".."))
            os.symlink("/etc", os.path.join(td, "lnk"))
            self.assertFalse(real.exists("lnk/passwd"))                    # a symlink out of the repository does not count

    def test_h11_waiting_with_a_non_audit_child_allows_and_the_hold_stays_live(self):
        led = Led().fail("c1")
        d = dall(led, "c1")
        led.add("child_launched", None, T0 + 30, tool="Agent", child_type="implement")
        res, specs = decide(led, ret(disp=d, state="waiting", artifact=""))
        self.assertEqual((res["decision"], res["why"]), ("allow", "waiting"))
        self.assertEqual(kinds(specs), ["hold_opened_author", "handed_to_main", "closed_disposition"])      # G19: the dispositions are written
        self.assertEqual(row_of(specs, "closed_disposition")[3], {"dispositions": d, "state": "waiting"})
        self.assertTrue(after(led, specs).owner_hold_live(OWNER))
        led2 = Led().fail("c1")                                            # the payload's background list is the other signal
        res, specs = decide(led2, ret(disp=dall(led2, "c1"), state="waiting", artifact=""), background=True)
        self.assertEqual((res["decision"], res["why"]), ("allow", "waiting"))
        led3 = Led().fail("c1").add("child_launched", None, T0 + 30, tool="Agent", child_type="implement")
        self.assertBlock(decide(led3, ret(state="waiting", artifact="")), "author-outstanding-claims", child_launched=True)   # a defect stays a defect

    def test_h12_waiting_with_an_own_open_round_is_never_admissible(self):
        led = Led().pending("c1").add("child_launched", None, T0 + 3, tool="Agent", child_type="implement")
        self.assertBlock(decide(led, ret(state="waiting", artifact=""), now=T0 + 60), "author-waiting-own-round")
        self.assertBlock(decide(led, ret(state="waiting", artifact=""), now=T0 + 60, background=True), "author-waiting-own-round")

    def test_h12b_waiting_on_an_own_live_round_is_counted_and_released_at_the_c8_ceiling(self):
        """a `waiting` return while the author's own seated round is open is a counted block
        (not free), so `C8_author_hold_ceiling` of them release the author with the claim handed to main although the round still runs."""
        led = Led().pending("c1")
        now = T0 + 60
        for n in range(1, A._ceiling() + 1):
            res, specs = decide(led, ret(state="waiting", artifact=""), now=now)
            self.assertEqual((res["decision"], res["kind"], res["free"], row_of(specs, "hold_block")[3]["n"]), ("block", "author-waiting-own-round", False, n))
            led.rows = L.pseudo_rows(led.rows, specs, now)
            now += 1
        res, specs = decide(led, ret(state="waiting", artifact=""), now=now)
        self.assertEqual((res["decision"], res["cause"]), ("handed", "ceiling"))
        self.assertEqual(kinds(specs), ["author_released_unverified", "handed_to_main"])
        self.assertEqual(after(led, specs, now).claims["c1"].state, "PENDING")      # the round stays open: its reviewer still decides it

    def test_h13_waiting_without_a_non_audit_child_blocks(self):
        led = Led().fail("c1")
        d = dall(led, "c1")
        self.assertBlock(decide(led, ret(disp=d, state="waiting", artifact="")), "author-waiting-no-child")
        for owner, ctype in ((OWNER, "claim-reviewer"), (OWNER, "claim-audit-dispatcher"), (OTHER, "implement"), (OWNER, 5), (OWNER, None)):
            l2 = Led().fail("c1")
            l2.add("child_launched", None, T0 + 30, owner=owner, tool="Agent", child_type=ctype)
            self.assertBlock(decide(l2, ret(disp=d, state="waiting", artifact="")), "author-waiting-no-child")
        l3 = Led().fail("c1").add("child_launched", None, T0 + 30, tool="Agent", child_type="")      # a Task call without a type is a child too
        self.assertEqual(decide(l3, ret(disp=d, state="waiting", artifact=""))[0]["why"], "waiting")
        self.assertBlock(decide(led, ret(disp=d, state="waiting", artifact=""), background=False), "author-waiting-no-child")

    def test_h14_a_blocked_status_with_an_artifact_allows_and_records_the_state(self):
        led = Led().fail("c1")
        res, specs = decide(led, ret(disp=dall(led, "c1"), state="blocked"))
        self.assertEqual((res["decision"], res["why"]), ("allow", "blocked"))
        self.assertEqual(row_of(specs, "closed_disposition")[3]["state"], "blocked")
        self.assertBlock(decide(led, ret(disp=dall(led, "c1"), state="blocked", artifact="gone.md")), "author-artifact-missing")

    def test_h19_a_claim_closed_by_quorum_while_the_author_was_away_follows_the_normal_path(self):
        led = Led().fail("c1", sev=2)
        self.assertEqual(F.fold(led.rows, T0 + 600).claims["c1"].cause, "quorum")
        res, specs = decide(led, ret(disp=dall(led, "c1")))
        self.assertEqual(res["decision"], "allow")
        self.assertBlock(decide(led, ret(disp=[disp("c1", "f9")])), "author-unknown-finding")


class TestWaitAndCaps(Base):
    def test_h15_an_open_round_makes_the_hook_wait_and_writes_no_block(self):
        led = Led().pending("c1")
        res, specs = decide(led, ret(), now=T0 + 60)
        self.assertEqual((res["decision"], kinds(specs)), ("wait", ["hold_opened_author"]))
        led.rows = L.pseudo_rows(led.rows, specs, T0 + 60)
        res, specs = decide(led, "", now=T0 + 62)
        self.assertEqual((res["decision"], specs), ("wait", []))            # the wait writes nothing more

    def test_h15_a_round_that_completes_during_the_wait_is_judged_on_the_new_state(self):
        led = Led().pending("c1")
        self.assertEqual(decide(led, ret(), now=T0 + 60)[0]["decision"], "wait")
        led.verdicts("c1", T0 + 61, ["CONFIRM", "CONFIRM"])
        res, specs = decide(led, ret(), now=T0 + 63)
        self.assertEqual((res["decision"], res["why"]), ("allow", "closed"))
        led2 = Led().pending("c1")
        led2.verdicts("c1", T0 + 61, ["REFUTE", "REFUTE"], sev=2)
        self.assertBlock(decide(led2, ret(), now=T0 + 63), "author-outstanding-claims")

    def test_h16_a_wait_that_ends_with_the_round_open_is_a_free_block(self):
        led = Led().pending("c1")
        now150 = T0 + 150
        left150 = max(0, int(S.const("T4_author_wait_s") - (now150 - F.fold(led.rows, now150).hold_state(OWNER)["opened"])))
        res, specs = decide(led, ret(), now=now150, waited=True)
        blk = self.assertBlock((res, specs), "author-round-open", counted=False, claim_ids=["c1"], seconds_left=left150)
        self.assertEqual(blk[3]["n"], 0)
        hs = after(led, specs, T0 + 150).hold_state(OWNER)
        self.assertEqual((hs["blocks"], hs["stops"]), (0, 0))              # neither the old count nor the ceiling counts a seated free block
        for i in range(1, A._ceiling()):                                   # free blocks up to the ceiling leave the hold live
            led.rows = L.pseudo_rows(led.rows, specs, T0 + 150 + i)
            res, specs = decide(led, ret(), now=T0 + 151 + i, waited=True)
            self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-open"))
        self.assertTrue(F.fold(L.pseudo_rows(led.rows, specs, T0 + 200), T0 + 200).owner_hold_live(OWNER))

    def test_rca_fix2_a_wait_that_ends_with_the_round_open_after_a_delivered_handback_goes_to_main(self):
        """RCA fix 2 (H2/H3): after the one-shot SubagentHandback a free `author-round-open` block cannot be answered; the claim goes to main
        (`idle-after-report`, no `hold_block`), the round stays open for its reviewer. Before the wait ends it still waits; a running child keeps the block."""
        led = Led().pending("c1")
        self.assertEqual(decide(led, ret(), now=T0 + 60, handback=True)[0]["decision"], "wait")
        res, specs = decide(led, ret(), now=T0 + 150, waited=True, handback=True)
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"))
        self.assertNotIn("hold_block", kinds(specs))
        self.assertIn("handed_to_main", kinds(specs))
        left150 = max(0, int(S.const("T4_author_wait_s") - (T0 + 150 - F.fold(led.rows, T0 + 150).hold_state(OWNER)["opened"])))
        self.assertBlock(decide(led, ret(), now=T0 + 150, waited=True, handback=False), "author-round-open", counted=False, claim_ids=["c1"], seconds_left=left150)
        self.assertBlock(decide(led, ret(), now=T0 + 150, waited=True, handback=True, background=True), "author-round-open", counted=False, claim_ids=["c1"], seconds_left=left150)

    def test_rca_fix3_a_done_report_over_an_orphaned_claim_is_flagged_to_main_and_never_blocked(self):
        """RCA fix 3 (c4 narrated confirmed, the ledger orphaned it): the stop is allowed as before, one evidence-only `handed_to_main` row of cause
        `status-mismatch` names the claim main still has to decide; a state other than `done`, or no such claim, writes nothing."""
        led = Led().passed("c1").registered("c3", at=T0 + 20).add("ceiling", "c3", T0 + 25, round=1)    # c3 ORPHANED(ceiling)
        res, specs = decide(led, ret(("c1", "c3")), now=T0 + 600)
        self.assertEqual(res["decision"], "allow")
        notes = [sp for sp in specs if sp[0] == "handed_to_main"]
        self.assertEqual([(n[3]["cause"], n[3]["claims"]) for n in notes], [("status-mismatch", ["c3"])])
        res, specs = decide(Led().passed("c1"), ret(("c1",)), now=T0 + 600)
        self.assertEqual(res["decision"], "allow")
        self.assertNotIn("handed_to_main", kinds(specs))                                              # all closed: nothing to flag
        after_fold = F.fold(L.pseudo_rows(led.rows, decide(led, ret(("c1", "c3")), now=T0 + 600)[1], T0 + 601), T0 + 601)
        self.assertEqual(after_fold.claims["c3"].state, "ORPHANED")                                   # evidence only: no state change

    def test_h17_the_attempt_after_the_ceiling_is_released_to_the_main_thread(self):
        """G20, the release is the safety ceiling `C8_author_hold_ceiling` (5), not the count of 3 (`c1`); it writes two rows."""
        led = Led().fail("c1", sev=3).registered("c2", at=T0 + 30).unresolved("c3", at=T0 + 40)
        now = T0 + 700
        for n in range(1, A._ceiling() + 1):
            res, specs = decide(led, "", now=now)
            self.assertEqual((res["decision"], row_of(specs, "hold_block")[3]["n"]), ("block", n))
            led.rows = L.pseudo_rows(led.rows, specs, now)
            now += 1
        res, specs = decide(led, "", now=now)
        self.assertEqual((res["decision"], res["cause"]), ("handed", "ceiling"))
        self.assertEqual(kinds(specs), ["author_released_unverified", "handed_to_main"])
        self.assertEqual(row_of(specs, "handed_to_main")[3]["cause"], "ceiling")
        self.assertEqual(row_of(specs, "author_released_unverified")[3]["stops"], A._ceiling())
        f = after(led, specs, now)
        self.assertFalse(f.owner_hold_live(OWNER))
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("AWAITING_MAIN", "handed"))
        self.assertEqual((f.claims["c2"].state, f.claims["c2"].cause), ("ORPHANED", "never-dispatched"))
        self.assertEqual((f.claims["c3"].state, f.claims["c3"].cause), ("AWAITING_MAIN", "handed"))
        led.rows = L.pseudo_rows(led.rows, specs, now)                     # a later stop is allowed, nothing written
        res, specs = decide(led, "", now=now + 1)
        self.assertEqual(res["decision"], "allow")
        self.assertTrue(set(kinds(specs)) <= {"orphaned"}, kinds(specs))      # only the lazy rows that fell due meanwhile

    def test_h17_free_blocks_do_not_count_toward_the_ceiling(self):
        """free blocks of a seated round count toward neither the ceiling nor the old block number; the counted blocks that follow still reach it."""
        led = Led().pending("c1")
        for i in range(A._ceiling() + 2):
            res, specs = decide(led, "", now=T0 + 100 + i, waited=True)
            self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-open"))
            led.rows = L.pseudo_rows(led.rows, specs, T0 + 100 + i)
        self.assertEqual(F.fold(led.rows, T0 + 110).hold_state(OWNER)["stops"], 0)
        led.verdicts("c1", T0 + 110, ["REFUTE", "REFUTE"], sev=2)
        for n in range(1, A._ceiling() + 1):                                 # counted defect blocks: `n` is the old count, stops equals it
            res, specs = decide(led, "", now=T0 + 119 + n)
            self.assertEqual((res["decision"], row_of(specs, "hold_block")[3]["n"]), ("block", n))
            led.rows = L.pseudo_rows(led.rows, specs, T0 + 119 + n)
        res, specs = decide(led, "", now=T0 + 140)
        self.assertEqual((res["decision"], res["cause"]), ("handed", "ceiling"))

    def test_h18_a_hold_older_than_t4_since_its_latest_round_opening_is_released_even_with_a_defect(self):
        sch = S.schema()
        old = sch["constants"]["T4_author_wait_s"]
        sch["constants"]["T4_author_wait_s"] = 200                         # T4 is above the T2 expiry of the fold: a test must lower it
        try:
            led = Led().pending("c1")
            res, specs = decide(led, "", now=T0 + 199, waited=True)
            self.assertEqual(res["decision"], "block")                     # not yet
            res, specs = decide(led, "", now=T0 + 201, waited=True)
            self.assertEqual((res["decision"], res["cause"]), ("handed", "t4"))
            self.assertEqual(kinds(specs), ["hold_opened_author", "handed_to_main"])
            led2 = Led().registered("c9").pending("c1", at=T0 + 150)       # a later opening restarts the age
            self.assertEqual(decide(led2, "", now=T0 + 300, waited=True)[0]["decision"], "block")
            led2.registered("c0", at=T0 + 20)
            res, specs = decide(led2, ret(claims=("c1", "c9", "c0")), now=T0 + 351, waited=True)
            self.assertEqual((res["decision"], res.get("cause")), ("handed", "t4"))
            f = after(led2, specs, T0 + 351)
            self.assertEqual(f.claims["c9"].state, "ORPHANED")
            self.assertEqual(f.claims["c1"].state, "PENDING")              # an open round stays what it is
        finally:
            sch["constants"]["T4_author_wait_s"] = old

    def test_h18_the_age_is_the_latest_opening_so_round_two_restarts_it(self):
        led = Led().pending("c1").verdicts("c1", T0 + 2, ["CONFIRM", "REFUTE", "INSUFFICIENT"])
        f = F.fold(led.rows, T0 + 10)
        self.assertEqual((f.claims["c1"].round, f.hold_state(OWNER)["opened"]), (2, T0 + 1))   # CAND-02: an empty round 2 restarts nothing
        led.add("reviewer_launched", "c1", T0 + 4, round=2, revision=1, launcher="claim-audit-dispatcher", vote=True)
        f = F.fold(led.rows, T0 + 10)
        self.assertEqual((f.claims["c1"].round, f.hold_state(OWNER)["opened"]), (2, T0 + 4))   # the first vote launch of round 2 restarts T4

    def test_h23_due_lazy_rows_are_written_by_the_hook(self):
        led = Led().registered("c1", at=T0)
        now = T0 + 1900                                                    # T1 passed: ORPHANED(never-dispatched)
        res, specs = decide(led, ret(), now=now)
        self.assertIn("orphaned", kinds(specs))
        self.assertEqual(row_of(specs, "orphaned")[3], {"cause": "never-dispatched"})
        self.assertEqual(res["decision"], "allow")
        led2 = Led().pending("c1").verdicts("c1", T0 + 2, ["CONFIRM"])
        res, specs = decide(led2, ret(), now=T0 + 700)                     # T2 passed with a missing seat: no_seat rows
        self.assertTrue({"no_seat", "round_complete"} <= set(kinds(specs)), kinds(specs))

    def test_h23b_reconcile_is_called_once_per_decision_and_its_rows_are_judged(self):
        led = Led().pending("c1").add("reviewer_launched", "c1", T0 + 3, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
        calls = []

        def rec(root, session, fold, now, rows, sub):
            calls.append((session, sub, fold.claims["c1"].state))
            return [("verdict", "c1", OWNER, {"round": 1, "revision": 1, "seat": "r1", "verdict": "CONFIRM", "prompt_ok": True}, T0 + 40),
                    ("verdict", "c1", OWNER, {"round": 1, "revision": 1, "seat": "r2", "verdict": "CONFIRM", "prompt_ok": True}, T0 + 41)]
        rows = led.rows
        fold = F.fold(rows, T0 + 300)
        view = {"agent_type": "debug", "agent_id": AGENT, "session_id": SESSION, "report": ret(), "fs": FILES, "waited": False,
                "reconcile_now": True, "root": "/x", "subagents_dir": "/x/sub"}
        res, specs = A.author_decision(view, rows, fold, T0 + 300, None, rec)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:2], (SESSION, "/x/sub"))
        self.assertEqual((res["decision"], res["why"]), ("allow", "closed"))     # the repaired quorum closed the round: H-19 applies
        self.assertEqual(kinds(specs)[:2], ["verdict", "verdict"])
        view2 = dict(view, reconcile_now=False)
        calls.clear()
        A.author_decision(view2, rows, fold, T0 + 300, None, rec)
        self.assertEqual(calls, [])                                          # the wait loop scans only on its turns
        view3 = dict(view, subagents_dir=None)
        A.author_decision(view3, rows, fold, T0 + 300, None, rec)
        self.assertEqual(calls, [])


class TestSwitchesAndFailures(Base):
    def test_h25_the_kill_switch_allows_silently_and_records_flag_off_once(self):
        led = Led().fail("c1")
        wanted = [("flag_off", {"slice": "S3", "source": "env", "value": "S3:9999999999"}, ("S3", "S3:9999999999"))]
        res, specs = decide(led, "", ks=(True, "env", wanted))
        self.assertEqual((res["decision"], kinds(specs)), ("flag_off", ["flag_off"]))
        self.assertEqual(specs[0][3]["slice"], "S3")
        led.rows = L.pseudo_rows(led.rows, specs, T0 + 600)
        res, specs = decide(led, "", ks=(True, "env", wanted))
        self.assertEqual((res["decision"], specs), ("flag_off", []))
        bad = [("bypass", {"kind": "flag-invalid", "source": "env", "value": "x"}, ("flag-invalid", "x"))]
        res, specs = decide(Led().fail("c1"), "", ks=(False, "", bad))
        self.assertEqual(kinds(specs)[0], "bypass")                         # an invalid value is recorded and the hold still decides
        self.assertEqual(res["decision"], "block")

    def test_h26_a_chain_break_or_a_non_finite_clock_fails_open(self):
        led = Led().fail("c1")
        fold = F.fold(led.rows, T0 + 600)
        fold.ledger_problems = ["chain_break:seq3"]
        view = {"agent_type": "debug", "agent_id": AGENT, "session_id": SESSION, "report": "", "fs": FILES}
        res, specs = A.author_decision(view, led.rows, fold, T0 + 600)                # CA-4 (G32): bounded and recorded, one gap row
        self.assertEqual(res, {"decision": "fail_open"})
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "chain_break_failopen", "what": "author", "n": 1, "slice": "S3"})])
        for now in (float("nan"), float("inf"), None, "x"):
            self.assertEqual(A.author_decision(view, led.rows, F.fold(led.rows, T0), now), ({"decision": "none"}, []))

    def test_h26_a_file_check_that_runs_out_of_budget_fails_open(self):
        led = Led().fail("c1")
        ticks = iter(range(0, 1000, 5))
        fs = A.RepoFs("/", wall_s=2.0, clock=lambda: next(ticks))
        res, specs = decide(led, ret(disp=dall(led, "c1")), fs=fs)
        self.assertEqual(res["decision"], "fail_open")
        self.assertEqual(kinds(specs), ["hold_opened_author", "hook_gap"])        # never silent: the gap names the skipped hold
        self.assertEqual(row_of(specs, "hook_gap")[3], {"kind": "hold_not_judged", "what": "fs_budget", "slice": "S3"})

    def test_h29_each_hook_decides_independently_so_the_decision_does_not_read_other_hooks(self):
        led = Led().fail("c1")
        a = decide(led, "")
        b = decide(led, "[ralph-loop] CHECK not finished")                  # another blocker's text in the report changes nothing
        self.assertEqual((a[0]["kind"], b[0]["kind"]), ("author-grammar", "author-grammar"))
        self.assertEqual(a[0]["reason"], b[0]["reason"])
        self.assertEqual(A.block_text("author-grammar"), a[0]["reason"])

    def test_h21_h22_tier_m_is_deferred_a_cmd_evidence_item_is_never_run(self):
        led = Led().fail("c1", claim_kind="verification_result", evidence=["cmd:touch /nonexistent-dir/never"])
        res, specs = decide(led, ret(disp=dall(led, "c1")))
        self.assertEqual(res["decision"], "allow")                          # no check ran, nothing blocks on a command
        self.assertNotIn("author-check-failed", json.dumps(specs))


class TestGrammar(unittest.TestCase):
    def test_the_return_is_the_last_fenced_block_with_the_three_parts(self):
        good = {"claims": ["c1"], "claim-dispositions": [{"claim_id": "c1", "finding_id": "f1.1.1", "action": "corrected", "ref": "a.py"}],
                "status": {"state": "waiting"}}
        text = "x\n```\nfirst\n```\ntext\n````json\n" + json.dumps(good) + "\n````\n"
        r, e = A.parse_author_return(text)
        self.assertIsNone(e)
        self.assertEqual(r["status"], {"state": "waiting", "artifact": ""})
        self.assertEqual(r["dispositions"][0]["ref"], "a.py")
        self.assertEqual(A.parse_author_return("```\n" + json.dumps(good))[1], "author-grammar")        # an unclosed fence is no block
        self.assertEqual(A.parse_author_return(None), (None, "author-grammar"))

    def test_every_forged_field_type_is_a_grammar_error_never_an_exception(self):
        base = {"claims": ["c1"], "claim-dispositions": [], "status": {"state": "done", "artifact": "a"}}
        variants = []
        for k in ("claims", "claim-dispositions", "status"):
            for bad in (None, 1, "s", {}, [[]], True) if k != "claims" else (None, 1, "s", {}, [1], [None], [[]], [""], ["x" * 2000]):
                variants.append({**base, k: bad})
        variants += [{**base, "status": {"state": s, "artifact": a}} for s in ("", "DONE", 1, None, ["done"]) for a in ("a",)]
        variants += [{**base, "status": {"state": "done", "artifact": a}} for a in (1, [], {}, "x" * 2000, "a\x00b")]
        variants += [{**base, "claim-dispositions": [d]} for d in (
            {"claim_id": "c", "finding_id": "f", "action": "x"}, {"claim_id": 1, "finding_id": "f", "action": "corrected"},
            {"claim_id": "c", "finding_id": None, "action": "corrected"}, {"claim_id": "c", "finding_id": "f", "action": "corrected", "ref": 5},
            "str", None, [], {"claim_id": "", "finding_id": "f", "action": "corrected"})]
        variants += [{**base, "claims": ["c"] * 201}, {**base, "claim-dispositions": [{"claim_id": "c", "finding_id": "f", "action": "corrected"}] * 201}]
        for v in variants:
            self.assertEqual(A.parse_author_return("```json\n" + json.dumps(v) + "\n```"), (None, "author-grammar"), v)

    def test_a_null_ref_or_artifact_is_empty_and_extra_keys_are_ignored(self):
        v = {"claims": ["c1"], "extra": [1], "claim-dispositions": [{"claim_id": "c", "finding_id": "f", "action": "acknowledged", "ref": None, "z": 1}],
             "status": {"state": "blocked", "artifact": None, "note": 3}}
        r, e = A.parse_author_return("```json\n" + json.dumps(v) + "\n```")
        self.assertIsNone(e)
        self.assertEqual((r["dispositions"][0]["ref"], r["status"]["artifact"]), ("", ""))


class TestFoldRules(unittest.TestCase):
    def test_a_hold_is_live_from_the_first_declared_and_never_for_main(self):
        led = Led().registered("c1").registered("c2", owner="s1:main")
        f = F.fold(led.rows, T0 + 1)
        self.assertEqual(f.hold_state(OWNER), {"opened": T0, "stops": 0, "blocks": 0, "live": True, "row": False})
        self.assertIsNone(f.hold_state("s1:main"))
        self.assertTrue(f.owner_hold_live(OWNER))
        self.assertFalse(f.owner_hold_live("s1:main"))
        for bad in (None, 5, [], {}):
            self.assertIsNone(F.fold([], 0).hold_state(bad))
            self.assertFalse(F.fold([], 0).owner_hold_live(bad))
        self.assertEqual(F.fold([], 0).finding_ids(["x"]), ([], []))
        self.assertEqual(F.fold([], 0).finding_ids("nope"), ([], []))

    def test_forged_hold_rows_change_nothing(self):
        led = Led().registered("c1")
        for kind, data in (("hold_block", {"n": 1, "kind": "author-grammar"}), ("closed_disposition", {"dispositions": [], "state": "done"}),
                           ("handed_to_main", {"cause": "c1"}), ("hold_opened_author", {"claims": []})):
            led.add(kind, None, T0 + 5, OTHER, **data)                     # an owner with no hold
        led.add("hold_block", None, T0 + 6, n=1, **{"kind": "author-round-open"})  # free: not counted
        led.add("handed_to_main", None, T0 + 7, cause="main-stop")         # an S5 cause is not S3's: audit only
        led.add("closed_disposition", None, T0 + 8, dispositions="x", state="waiting")
        f = F.fold(led.rows, T0 + 10)
        h = f.hold_state(OWNER)
        self.assertEqual((h["blocks"], h["live"]), (0, True))
        self.assertEqual(f.claims["c1"].state, "REGISTERED")
        led.add("closed_disposition", None, T0 + 9, dispositions=[None, 5, {"claim_id": [], "action": []}], state="done")
        f = F.fold(led.rows, T0 + 10)
        self.assertFalse(f.owner_hold_live(OWNER))
        self.assertEqual(f.claims["c1"].state, "REGISTERED")

    def test_finding_ids_are_the_fold_ids_of_the_current_revision_and_the_open_round(self):
        led = Led().pending("c1").verdicts("c1", T0 + 2, ["CONFIRM", "REFUTE", "INSUFFICIENT"])
        led.verdicts("c1", T0 + 10, ["REFUTE", "REFUTE"], rnd=2)
        f = F.fold(led.rows, T0 + 20)
        allf, openf = f.finding_ids("c1")
        self.assertEqual(len(allf), 4)
        self.assertEqual(len(openf), 2)
        self.assertTrue(set(openf) <= set(allf))
        self.assertTrue(all(i.startswith("f1.") for i in allf))


class TestRound1Fixes(Base):
    """Fix pass 1 of the S3 code review (rows A-4, A-5, A-6, C-4, C-5, C-6, C-12), each pinned so that reverting its fix fails."""

    def test_r1_a_2_every_block_kind_of_the_schema_is_one_the_decision_can_produce(self):
        """H-21 (a `cmd:` check of a verification result) is deleted: no kind exists for it, and the schema holds exactly
        the kinds the decision emits, so a kind nothing emits cannot sit in the schema again."""
        produced = set(A.RETURN_KINDS) | {"author-waiting-own-round", "author-round-open", "author-round-idle", "author-no-claim",
                                                "author-background-live"}
        self.assertEqual(set(S.schema()["author_block_kinds"]), produced)
        self.assertEqual(set(S.schema()["author_block_text"]), produced)
        self.assertEqual(len(A.RETURN_KINDS), len(set(A.RETURN_KINDS)))

    def test_r1_a_4_the_kind_of_the_block_is_the_first_in_return_kinds_whatever_the_list_order(self):
        import itertools
        led = Led().fail("c1", sev=2)
        f1 = fid(led, "c1")[0]
        cases = {"author-unknown-finding": disp("c1", "f9.9.9"),
                 "author-no-ref": disp("c1", f1, "corrected", ""),
                 "author-corrected-not-allowed": disp("c1", f1, "corrected", "old.py"),
                 "author-ack-not-allowed": disp("c1", f1, "acknowledged", "")}
        self.assertEqual([k for k in A.RETURN_KINDS if k in cases], list(cases))        # the dict is written in RETURN_KINDS order
        for n in (2, 3, 4):
            for combo in itertools.combinations(cases, n):
                for perm in itertools.permutations(combo):
                    res, specs = decide(led, ret(disp=[cases[k] for k in perm]))
                    self.assertEqual(res["kind"], combo[0], perm)                          # `combo` keeps RETURN_KINDS order
                    self.assertEqual(row_of(specs, "hold_block")[3]["claims"], ["c1"])
        led = Led().fail("c1", sev=2).fail("c2", sev=2, at=T0 + 20)
        d = [disp("c1", fid(led, "c1")[0], "acknowledged", ""), disp("c2", fid(led, "c2")[0], "corrected", ""),
             disp("c1", fid(led, "c1")[1], "acknowledged", "")]
        res, specs = decide(led, ret(claims=("c1", "c2"), disp=d))
        self.assertEqual((res["kind"], row_of(specs, "hold_block")[3]["claims"]), ("author-no-ref", ["c2"]))
        res, specs = decide(led, ret(claims=("c1", "c2"), disp=[disp("c2", fid(led, "c2")[0], "acknowledged", ""),
                                                              disp("c1", fid(led, "c1")[0], "acknowledged", ""),
                                                              disp("c2", fid(led, "c2")[1], "acknowledged", "")]))
        self.assertEqual((res["kind"], row_of(specs, "hold_block")[3]["claims"]), ("author-ack-not-allowed", ["c2", "c1"]))

    def test_r1_a_6_a_corrected_ref_is_a_regular_file_the_system_does_not_touch_on_its_own(self):
        import tempfile
        led = Led().fail("c1", sev=2)
        d = dall(led, "c1", ref="REF")
        with tempfile.TemporaryDirectory() as td:
            root = os.path.realpath(td)

            def put(rel, text="x"):
                path = os.path.join(root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)
            os.makedirs(os.path.join(root, "d", "sub"))
            for rel in (".laiath/.claim-ledger/s1.jsonl", ".git/HEAD", "hook-errors.jsonl", ".laiath/.hook-errors.jsonl", "x/hook-errors.jsonl"):
                put(rel)
            put("fix.py")
            put(".github/workflow.yml")
            put(".laiath/.claim-ledgerx")
            put(".gitignore")
            fs = A.RepoFs(root)
            for ref in ("d", "d/sub", ".", ".laiath/.claim-ledger", ".laiath/.claim-ledger/s1.jsonl", ".git", ".git/HEAD", "hook-errors.jsonl",
                        ".laiath/.hook-errors.jsonl", "x/hook-errors.jsonl"):
                dl = [dict(x, ref=ref) for x in d]
                self.assertBlock(decide(led, ret(disp=dl), fs=fs), "author-corrected-not-allowed")
            for ref in ("fix.py", ".github/workflow.yml", ".laiath/.claim-ledgerx", ".gitignore", os.path.join(root, "fix.py")):
                dl = [dict(x, ref=ref) for x in d]
                self.assertEqual(decide(led, ret(disp=dl, artifact="fix.py"), fs=A.RepoFs(root))[0]["decision"], "allow", ref)
            self.assertTrue(fs.exists("d"))                                                   # an artifact may still be a directory

    def test_r1_c_6_the_owner_of_a_stop_without_a_usable_agent_id_is_agent_unknown(self):
        unknown = f"{SESSION}:agent-unknown"
        led = Led().fail("c1", owner=unknown)
        for agent_id in (None, "", 0):
            res, specs = decide(led, "", agent_id=agent_id)
            self.assertEqual((res["decision"], res.get("kind")), ("block", "author-grammar"), agent_id)
            self.assertEqual(row_of(specs, "hold_block")[2], unknown)
        # a non-string id is `agent-unreadable` for every claim hook (`owner_key`), so the hold of its claims is found
        unreadable = f"{SESSION}:agent-unreadable"
        led2 = Led().fail("c1", owner=unreadable)
        for agent_id in (5, ["x"], {"a": 1}):
            res, specs = decide(led2, "", agent_id=agent_id)
            self.assertEqual((res["decision"], res.get("kind")), ("block", "author-grammar"), agent_id)
            self.assertEqual(row_of(specs, "hold_block")[2], unreadable)
        self.assertEqual(decide(led, "", agent_id=AGENT)[0].get("kind"), "author-no-claim")   # another agent owns no claim here: held to register one (G14)

    def test_r1_c_6_a_disposition_may_name_a_finding_of_an_earlier_round_of_the_claim(self):
        led = Led().pending("c1").verdicts("c1", T0 + 2, ["CONFIRM", "REFUTE", "INSUFFICIENT"], sev=2)
        led.verdicts("c1", T0 + 10, ["REFUTE", "REFUTE"], sev=2, rnd=2)
        f = F.fold(led.rows, T0 + 600)
        self.assertEqual(f.claims["c1"].state, "FAIL")
        every, openf = f.finding_ids("c1")
        older = [i for i in every if i not in openf]
        self.assertTrue(older and openf)
        res, specs = decide(led, ret(disp=[disp("c1", i) for i in openf] + [disp("c1", older[0])]))
        self.assertEqual((res["decision"], res["why"]), ("allow", "done"))                    # known to H-06, harmless, no unknown-finding
        self.assertEqual(decide(led, ret(disp=[disp("c1", i) for i in openf]))[0]["decision"], "allow")
        self.assertBlock(decide(led, ret(disp=[disp("c1", older[0])])), "author-outstanding-claims")    # an old finding closes nothing

    def test_r1_c_2_a_view_without_reconcile_now_scans_and_one_with_false_does_not(self):
        led = Led().pending("c1")
        calls = []

        def rec(root, session, fold, now, rows, sub):
            calls.append(sub)
            return []
        rows = led.rows
        fold = F.fold(rows, T0 + 300)
        view = {"agent_type": "debug", "agent_id": AGENT, "session_id": SESSION, "report": "", "fs": FILES, "waited": False,
                "root": "/x", "subagents_dir": "/x/sub"}
        A.author_decision(view, rows, fold, T0 + 300, None, rec)
        self.assertEqual(calls, ["/x/sub"])                                  # the default is: scan
        A.author_decision(dict(view, reconcile_now=False), rows, fold, T0 + 300, None, rec)
        A.author_decision(dict(view, reconcile_now=None), rows, fold, T0 + 300, None, rec)
        self.assertEqual(calls, ["/x/sub"])
        A.author_decision(dict(view, reconcile_now=True, subagents_dir=""), rows, fold, T0 + 300, None, rec)
        A.author_decision(dict(view, reconcile_now=True, subagents_dir=5), rows, fold, T0 + 300, None, rec)
        self.assertEqual(calls, ["/x/sub"])
        A.author_decision(dict(view, reconcile_now=True), rows, fold, T0 + 300, None, None)       # no reconcile function: nothing to call


def block_json(**kw):
    doc = {"claims": ["c1"], "claim-dispositions": [], "status": {"state": "done", "artifact": "a"}}
    doc.update(kw)
    return json.dumps(doc)


class TestRound1Parser(unittest.TestCase):
    """Rows and fence semantics and the size bounds at their boundary (one over and exactly at the limit)."""
    Q = "`" * 3

    def parses(self, text):
        r, e = A.parse_author_return(text)
        self.assertTrue((r is None) != (e is None))
        return r is not None

    def test_r1_a_5_an_inline_triple_backtick_span_opens_no_fence(self):
        q = self.Q
        self.assertTrue(self.parses("Notes\n" + q + "x" + q + " inline span\nmore\n" + q + "json\n" + block_json() + "\n" + q + "\n"))
        self.assertTrue(self.parses(q + "a` b" + q + "\n" + q + "\n" + block_json() + "\n" + q + "\n"))
        self.assertFalse(self.parses(q + "x" + q + "\n"))                          # such a line alone is no fence at all
        self.assertTrue(self.parses("text " + q + " not at the line start\n" + q + "\n" + block_json() + "\n" + q))
        self.assertTrue(self.parses("   " + q + "json\n" + block_json() + "\n   " + q + "   \n"))        # indentation and trailing blanks

    def test_r1_a_5_an_earlier_block_never_flips_the_parity_however_long_the_report(self):
        q = self.Q
        good = q + "json\n" + block_json() + "\n" + q + "\n"
        big = q + "\n" + "line\n" * 1_100_000 + q + "\nprose\n" + good           # an earlier block longer than a million characters
        self.assertGreater(len(big), 1_000_000)
        self.assertTrue(self.parses(big))
        self.assertTrue(self.parses((q + "\nx\n" + q + "\n") * 40000 + good))      # more fence lines than any line window
        self.assertTrue(self.parses((q + "\nx\n" + q + "\n") * 40000 + good + q + "\nopen and never closed"))     # an unclosed fence is no block
        self.assertFalse(self.parses((q + "\nx\n" + q + "\n") * 40000))                    # the last closed block is x: not a return
        self.assertFalse(self.parses("x" * (A.REPORT_SCAN_CHARS + 1) + good))             # over the scan cap: no block
        self.assertTrue(self.parses("x" * (A.REPORT_SCAN_CHARS - len(good) - 1) + "\n" + good))     # exactly at the cap: scanned

    def test_r1_c_5_a_shorter_or_info_fence_line_inside_a_fence_does_not_close_it(self):
        q = self.Q
        valid = block_json()
        # a four-backtick fence holds a three-backtick line: content, so the block is not JSON
        self.assertFalse(self.parses("````\n" + valid + "\n" + q + "\nmore\n````\n"))
        self.assertTrue(self.parses("````json\n" + valid + "\n````\n"))
        self.assertTrue(self.parses("`````json\n" + valid + "\n`````````\n"))      # a longer closing line closes
        # a line with an info string is never a closing line
        self.assertFalse(self.parses(q + "\n" + valid + "\n" + q + "json\nxx\n" + q + "\n"))
        self.assertTrue(self.parses(q + "\n" + valid + "\n" + q + "\n"))
        self.assertTrue(self.parses(q + "json\n" + valid + "\n" + q + "\r\n"))          # CRLF line ends
        self.assertTrue(self.parses(q + "json\n" + valid + "\n" + q))                      # no newline after the closing line
        self.assertFalse(self.parses(q + "json\n" + valid + "\n"))                          # never closed

    def test_r1_c_5_a_field_a_block_and_the_item_lists_at_their_limits(self):
        n = A.FIELD_MAX_CHARS
        q = self.Q
        ok = {"claims": ["c" * n], "claim-dispositions": [{"claim_id": "c" * n, "finding_id": "f" * n, "action": "corrected", "ref": "r" * n}],
              "status": {"state": "done", "artifact": "a" * n}}
        self.assertTrue(self.parses(q + "json\n" + json.dumps(ok) + "\n" + q))
        over = []
        over.append({**ok, "claims": ["c" * (n + 1)]})
        over.append({**ok, "claim-dispositions": [dict(ok["claim-dispositions"][0], claim_id="c" * (n + 1))]})
        over.append({**ok, "claim-dispositions": [dict(ok["claim-dispositions"][0], finding_id="f" * (n + 1))]})
        over.append({**ok, "claim-dispositions": [dict(ok["claim-dispositions"][0], ref="r" * (n + 1))]})
        over.append({**ok, "status": {"state": "done", "artifact": "a" * (n + 1)}})
        for doc in over:
            self.assertFalse(self.parses(q + "json\n" + json.dumps(doc) + "\n" + q))
        k = A.ITEMS_MAX
        d1 = {"claim_id": "c", "finding_id": "f", "action": "corrected"}
        self.assertTrue(self.parses(q + "json\n" + block_json(claims=["c"] * k) + "\n" + q))
        self.assertFalse(self.parses(q + "json\n" + block_json(claims=["c"] * (k + 1)) + "\n" + q))
        self.assertTrue(self.parses(q + "json\n" + json.dumps({"claims": ["c"], "claim-dispositions": [d1] * k, "status": {"state": "done"}}) + "\n" + q))
        self.assertFalse(self.parses(q + "json\n" + json.dumps({"claims": ["c"], "claim-dispositions": [d1] * (k + 1), "status": {"state": "done"}}) + "\n" + q))
        # the block: exactly BLOCK_MAX_CHARS characters between the fences parses, one more is a grammar error
        base = block_json()
        pad = " " * (A.BLOCK_MAX_CHARS - len(base))
        self.assertTrue(self.parses(q + "json\n" + base + pad + "\n" + q))
        self.assertFalse(self.parses(q + "json\n" + base + pad + " \n" + q))

    def test_r1_c_5_the_limits_are_the_documented_values_and_a_fence_may_start_the_text(self):
        """The limit tests above are written against the constants; this pins the constants (a changed value is a decision) and
        the row's id list, and the first fence of a text that starts with it."""
        self.assertEqual((A.BLOCK_MAX_CHARS, A.ITEMS_MAX, A.FIELD_MAX_CHARS, A.IDS_IN_ROW_MAX), (262144, 200, 1024, 50))
        self.assertEqual(A._ids([f"c{i}" for i in range(60)]), [f"c{i}" for i in range(50)])
        self.assertEqual(A._last_fenced_block("```\nx\n```"), "x")
        self.assertEqual(A._last_fenced_block("```json\n{}\n```\n"), "{}")
        self.assertEqual(A._last_fenced_block("\n```\ny\n```"), "y")

    def test_r1_c_5_a_repository_path_of_exactly_the_field_limit_is_looked_at_one_more_is_not(self):
        import tempfile
        n = A.FIELD_MAX_CHARS
        with tempfile.TemporaryDirectory() as td:
            root = os.path.realpath(td)
            for name in ("ff", "fff"):
                with open(os.path.join(root, name), "w", encoding="utf-8") as fh:
                    fh.write("x")
            at = "./" * ((n - 2) // 2) + "ff"
            over = "./" * ((n - 2) // 2) + "fff"
            self.assertEqual((len(at), len(over)), (n, n + 1))
            fs = A.RepoFs(root)
            self.assertTrue(fs.exists(at))
            self.assertFalse(fs.exists(over))
            self.assertTrue(fs.newer_than(at, 0))
            self.assertFalse(fs.newer_than(over, 0))


class TestRound1Fold(unittest.TestCase):
    """Row the fold rules of the hold off the happy path."""

    def closed(self, led, cid, action, sev):
        f = F.fold(led.rows, T0 + 600)
        led.add("closed_disposition", None, T0 + 100, dispositions=[{"claim_id": cid, "finding_id": f.finding_ids(cid)[1][0], "action": action}],
                state="done")
        return F.fold(led.rows, T0 + 600)

    def test_a_hold_row_of_an_ended_hold_is_evidence_only(self):
        led = Led().registered("c1")
        led.add("closed_disposition", None, T0 + 5, dispositions=[], state="done")
        led.add("hold_block", None, T0 + 6, n=1, kind="author-grammar", claims=["c1"])
        f = F.fold(led.rows, T0 + 10)
        self.assertEqual((f.hold_state(OWNER)["live"], f.hold_state(OWNER)["blocks"]), (False, 0))
        led.add("handed_to_main", None, T0 + 7, cause="c1", claims=["c1"])
        self.assertEqual(F.fold(led.rows, T0 + 10).claims["c1"].state, "REGISTERED")          # an ended hold is not released again

    def test_corrected_closes_only_a_grade_2_failure_and_acknowledged_only_a_grade_1_failure(self):
        for sev, action, state in ((2, "corrected", "CORRECTED"), (1, "acknowledged", "DEFERRED"), (1, "corrected", "FAIL"),
                                   (2, "acknowledged", "FAIL"), (3, "corrected", "FAIL"), (3, "acknowledged", "FAIL")):
            led = Led().fail("c1", sev=sev)
            f = self.closed(led, "c1", action, sev)
            self.assertEqual(f.claims["c1"].state, state, (sev, action))
        led = Led().fail("c1", sev=2)
        led.add("closed_disposition", None, T0 + 100, dispositions=[{"claim_id": "c1", "finding_id": "x", "action": "other"}], state="done")
        self.assertEqual(F.fold(led.rows, T0 + 600).claims["c1"].state, "FAIL")

    def hold(self, led):
        return F.fold(led.rows, T0 + 600)

    def test_every_hold_row_has_an_effect_only_where_the_fold_applies_it_else_it_is_audited(self):
        led = Led().registered("c1")
        led.add("hold_opened_author", None, T0 + 1, owner=OWNER, claims=["c1"])
        f = self.hold(led)
        self.assertEqual((f.hold_state(OWNER)["row"], f.audit), (True, []))                      # an opening row has an effect
        led.add("hold_opened_author", None, T0 + 2, owner=OWNER, claims=["c1"])
        self.assertEqual([a[1] for a in self.hold(led).audit], ["hold_opened_author"])          # a second one has none
        led.add("hold_opened_author", None, T0 + 3, owner="s1:main", claims=[])
        self.assertEqual(len(self.hold(led).audit), 2)                                           # nor one of main
        led.add("hold_opened_author", None, T0 + 4, owner="s1:nobody", claims=[])
        self.assertEqual(len(self.hold(led).audit), 2)                                           # an owner with no claim gets a hold of its own (G14)
        self.assertEqual(self.hold(led).hold_state("s1:nobody"), {"opened": T0 + 4, "stops": 0, "blocks": 0, "live": True, "row": True})
        led = Led().registered("c1")
        led.add("hold_block", None, T0 + 1, n=1, kind="author-grammar", claims=["c1"])
        f = self.hold(led)
        self.assertEqual((f.hold_state(OWNER)["blocks"], f.audit), (1, []))
        led.add("hold_block", None, T0 + 2, n=1, kind="author-round-open", claims=["c1"])
        f = self.hold(led)
        self.assertEqual((f.hold_state(OWNER)["blocks"], [a[1] for a in f.audit]), (1, ["hold_block"]))   # a free block counts nothing (audit only)
        led.add("hold_block", None, T0 + 3, owner="s1:nobody", n=1, kind="author-grammar", claims=[])
        self.assertEqual(len(self.hold(led).audit), 2)                                           # one of an owner with no hold

    def test_the_hand_off_moves_only_the_claims_the_main_thread_must_see(self):
        led = Led().registered("c1")                                                              # REGISTERED -> ORPHANED
        led.unresolved("c2")                                                                      # UNRESOLVED -> AWAITING_MAIN
        led.fail("c3", sev=3)                                                                     # grade 3 -> AWAITING_MAIN
        led.fail("c4", sev=2)                                                                     # grade 2 -> AWAITING_MAIN
        led.fail("c5", sev=1)                                                                     # grade 1, not blocking: stays FAIL
        led.fail("c6", sev=2)                                                                     # corrected while the hold stays live
        f = F.fold(led.rows, T0 + 600)
        led.add("closed_disposition", None, T0 + 100, state="waiting",
                dispositions=[{"claim_id": "c6", "finding_id": f.finding_ids("c6")[1][0], "action": "corrected"}])
        led.passed("c7", at=T0 + 20)                                                              # a settled claim of a higher grade is never handed
        led.add("handed_to_main", None, T0 + 200, cause="c1", claims=["c1"])
        f = F.fold(led.rows, T0 + 600)
        self.assertEqual({c: f.claims[c].state for c in f.claims},
                         {"c1": "ORPHANED", "c2": "AWAITING_MAIN", "c3": "AWAITING_MAIN", "c4": "AWAITING_MAIN", "c5": "FAIL",
                          "c6": "CORRECTED", "c7": "PASS"})
        self.assertEqual(f.hold_state(OWNER)["live"], False)


if __name__ == "__main__":
    unittest.main()
