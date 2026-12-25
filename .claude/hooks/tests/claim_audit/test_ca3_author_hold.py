#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
CA-3 (wave 3): the author hold (`claim-author-hold`, `_claim_author.author_decision`) and the verdict hand-off, rows G14, G18, G19, G20, G21,
G23 and G43 of the gap register, plus the rule half of note N10 (decision ).

  * G14, G43  an author agent that owns no claim and stops is held (UD-1: a claim is mandatory, red-team included);
  * G18       the return of an author is parsed even when nothing is outstanding;
  * G19       a return that says `waiting` writes its closed dispositions, the hold stays live, the resumed author may restate them;
  * G20       no count release: the safety ceiling `C8_author_hold_ceiling` = 5 is per hold: the first 5 blocks (free blocks counted) are given
              and the sixth stop is released unverified (a resumed author with a new claim opens a new hold and a new budget), with the rows `author_released_unverified` and `handed_to_main` (cause `ceiling`);
  * G21       a WARN or NOTE verdict that a disposition closes is handed to main (`handed_to_main`, cause `verdict-notice`);
  * G23       the quorum text of the dispatcher counts the verdicts the way the hooks record them (the fold's count);
  * N10       F10 single path: every author carries Agent and registers via the dispatcher (unintercepted launches take route R4).

Each test is shown to fail with its fix reverted by `shared/scripts/revert-proof.py` (cases under the session scratch folder `scratch/ca3/`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_ca3_author_hold.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_ca3_author_hold.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import FILES, OWNER, SESSION, T0, Led, after, dall, decide, disp, kinds, ret, row_of  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

REPLAY_DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
MAIN = f"{SESSION}:main"
KERNEL_AND_PROFILING_AUTHORS = ("kernel-design-impl", "kernel-perf-optimization", "profiling")


def apply(led, specs, now):
    led.rows = L.pseudo_rows(led.rows, specs, now)


class TestNoClaimAndParse(unittest.TestCase):
    def test_author_no_claim_return_blocked(self):
        """G14, G43: every one of the author agents, with no claim of its own, is blocked (no allow in silence), and the hold row says so."""
        for agent in S.schema()["author_agents"]:
            res, specs = decide(Led(), ret(claims=()), agent=agent)
            self.assertEqual((res["decision"], res["kind"]), ("block", "author-no-claim"), agent)
            self.assertEqual(kinds(specs), ["hold_opened_author", "hold_block"], agent)
            self.assertEqual(row_of(specs, "hold_opened_author")[3], {"owner": OWNER, "claims": []}, agent)
            self.assertEqual(row_of(specs, "hold_block")[3], {"n": 1, "kind": "author-no-claim", "claims": []}, agent)
        led = Led().passed("c9", owner=f"{SESSION}:a2")                    # the claim of another agent is no claim of this agent
        self.assertEqual(decide(led, ret(claims=("c9",)), agent="red-team")[0]["kind"], "author-no-claim")
        res, specs = decide(Led(), "", agent="debug")                      # no report at all: the same block
        self.assertEqual(res["kind"], "author-no-claim")
        self.assertEqual(res["reason"], A.block_text("author-no-claim"))
        led = Led().passed("c1")                                           # with a claim of its own the same stop is allowed
        self.assertEqual(decide(led, ret(), agent="red-team")[0]["decision"], "allow")

    def test_closed_return_parsed(self):
        """G18: a claim that is already closed no longer lets a malformed return through; each defect of the return is its own block kind."""
        led = Led().passed("c1")
        for report, kind in (("no block at all", "author-grammar"),
                             ("", "author-grammar"),
                             (ret(claims=()), "author-empty-claims"),
                             (ret(claims=("c1", "zz")), "author-foreign-id"),
                             (ret(artifact="nothing.md"), "author-artifact-missing"),
                             (ret(disp=[disp("c1", "f1.1.1")]), "author-unknown-finding")):
            res, specs = decide(led, report)
            self.assertEqual((res["decision"], res["kind"]), ("block", kind), report)
            self.assertEqual(row_of(specs, "hold_block")[3]["kind"], kind)
        res, specs = decide(led, ret())                                    # a good return of a closed claim: allowed, and recorded
        self.assertEqual((res["decision"], res["why"]), ("allow", "closed"))
        self.assertEqual(row_of(specs, "closed_disposition")[3], {"dispositions": [], "state": "done"})
        self.assertFalse(after(led, specs).owner_hold_live(OWNER))


class TestWaitingReturn(unittest.TestCase):
    def test_waiting_return_writes_closed(self):
        """G19: a `waiting` return writes its closed dispositions, the claim is closed at once, the hold stays live; the resumed author may
        restate the same dispositions (no block, no second notice) and its `done` return ends the hold."""
        led = Led().fail("c1", sev=2)
        d = dall(led, "c1")
        now = T0 + 600
        res, specs = decide(led, ret(disp=d, state="waiting", artifact=""), background=True, now=now)
        self.assertEqual((res["decision"], res["why"]), ("allow", "waiting"))
        self.assertEqual(row_of(specs, "closed_disposition")[3], {"dispositions": d, "state": "waiting"})
        f = after(led, specs, now)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("CORRECTED", "corrected"))
        self.assertTrue(f.owner_hold_live(OWNER))                          # the stop is let go, the hold stays: the author comes back
        apply(led, specs, now)
        res, specs = decide(led, ret(disp=d), now=now + 60)                # the resumed author restates the dispositions
        self.assertEqual((res["decision"], res["why"]), ("allow", "done"))
        self.assertEqual(kinds(specs), ["closed_disposition"])             # no block, and no second `handed_to_main` notice
        self.assertEqual(row_of(specs, "closed_disposition")[3]["state"], "done")
        self.assertFalse(after(led, specs, now + 60).owner_hold_live(OWNER))

    def test_r1_ca3_5_restatement_runs_the_ref_check(self):
        """the restatement of a closed `corrected` disposition meets the same ref check as the first closure: a ref that names a
        missing file, or a file older than the verdict, is blocked; a restatement of the same existing ref stays allowed."""
        led = Led().fail("c1", sev=2)
        now = T0 + 600
        res, specs = decide(led, ret(disp=dall(led, "c1"), state="waiting", artifact=""), background=True, now=now)
        self.assertEqual(res["why"], "waiting")
        apply(led, specs, now)
        for ref in ("missing.py", "old.py"):                               # not a file / a file from before the verdict
            res, specs = decide(led, ret(disp=dall(led, "c1", ref=ref)), now=now + 60)
            self.assertEqual((res["decision"], res["kind"]), ("block", "author-corrected-not-allowed"), ref)
        res, specs = decide(led, ret(disp=dall(led, "c1")), now=now + 60)
        self.assertEqual((res["decision"], res["why"]), ("allow", "done"))

    def test_a_waiting_return_with_a_defect_or_no_child_is_still_blocked(self):
        led = Led().fail("c1")
        d = dall(led, "c1")
        self.assertEqual(decide(led, ret(disp=d, state="waiting", artifact=""))[0]["kind"], "author-waiting-no-child")
        self.assertEqual(decide(led, ret(state="waiting", artifact=""), background=True)[0]["kind"], "author-outstanding-claims")

    def test_replay_waiting_author_resumes(self):
        """The replay corpus holds the resumed author after a waiting return (`hold-waiting-author-resumes.json`)."""
        path = os.path.join(REPLAY_DIR, "hold-waiting-author-resumes.json")
        with open(path, encoding="utf-8") as fh:
            entry = json.load(fh)
        self.assertEqual(CF._replay_one(copy.deepcopy(entry)), [])
        led = entry["ledger"]
        self.assertEqual([r["kind"] for r in led][-2:], ["hold_opened_author", "closed_disposition"])
        self.assertEqual(led[-1]["data"]["state"], "waiting")              # the ledger already holds the waiting return
        self.assertEqual((entry["expect"]["decision"], entry["expect"]["why"]), ("allow", "done"))
        self.assertEqual([r[0] for r in entry["expect"]["rows"]], ["closed_disposition"])
        bad = copy.deepcopy(entry)
        bad["expect"]["rows"] = [["closed_disposition", None, "s1:a1", {"dispositions": [], "state": "waiting"}, 1200.0]]
        self.assertTrue(CF._replay_one(bad))                               # the replay really compares the rows
        self.assertEqual(CF.replay(REPLAY_DIR)["mismatches"], [])


class TestCeiling(unittest.TestCase):
    def test_author_not_released_by_count(self):
        """G20: the count of blocks (`C1_author_blocks` = 3) no longer releases; the ceiling `C8_author_hold_ceiling` (the first 5 blocks of a
        hold, free blocks counted) does, with two rows. A hold of free blocks only (a round with a seat that never answers) is bounded by it too."""
        ceiling = S.const("C8_author_hold_ceiling")
        self.assertEqual(ceiling, 5)
        self.assertGreater(ceiling, S.const("C1_author_blocks"))
        led = Led().fail("c1", sev=3)
        now = T0 + 700
        for n in range(1, ceiling + 1):                                    # 5 counted blocks: the old count would have released at the 4th
            res, specs = decide(led, "", now=now)
            self.assertEqual((res["decision"], row_of(specs, "hold_block")[3]["n"]), ("block", n))
            apply(led, specs, now)
            now += 1
        res, specs = decide(led, "", now=now)
        self.assertEqual((res["decision"], res["cause"]), ("handed", "ceiling"))
        self.assertEqual(kinds(specs), ["author_released_unverified", "handed_to_main"])
        self.assertEqual(row_of(specs, "author_released_unverified")[3], {"cause": "ceiling", "claims": ["c1"], "stops": ceiling,
                                                                             "round": 1, "seat_verdicts": 2, "lost_seat": False})
        self.assertEqual(row_of(specs, "handed_to_main")[3]["cause"], "ceiling")
        f = after(led, specs, now)
        self.assertFalse(f.owner_hold_live(OWNER))
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].cause), ("AWAITING_MAIN", "handed"))
        # a free-block-only author (the round has a seat, the wait ends with the round open): free blocks count toward neither the ceiling nor
        # `blocks`, so the hold is never released by the count; T4 bounds it (c52 of session 741f6a73: 4 free blocks + 1 grammar released at 5/5)
        led = Led().pending("c1")
        now = T0 + 100
        for i in range(ceiling + 3):
            res, specs = decide(led, ret(), now=now, waited=True)
            self.assertEqual((res["decision"], res["kind"], res["free"]), ("block", "author-round-open", True), i)
            self.assertEqual(row_of(specs, "hold_block")[3]["n"], 0)
            apply(led, specs, now)
            now += 1
        hs = F.fold(led.rows, now).hold_state(OWNER)
        self.assertEqual((hs["blocks"], hs["stops"], hs["live"]), (0, 0, True))
        # the c52 sequence: one defect block (stop 1) then free blocks, then the counted blocks that remain up to the ceiling
        led = Led().pending("c1")
        now = T0 + 100
        res, specs = decide(led, ret(state="waiting", artifact=""), now=now, waited=True)
        self.assertEqual(res["decision"], "block")
        apply(led, specs, now)
        for i in range(4):
            now += 1
            res, specs = decide(led, ret(), now=now, waited=True)
            self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-open"))
            apply(led, specs, now)
        now += 1
        res, specs = decide(led, ret(), now=now, waited=True)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "author-round-open"))           # stop 6 of the c52 shape: no release
        self.assertEqual(F.fold(L.pseudo_rows(led.rows, specs, now), now).hold_state(OWNER)["stops"], 1)

    def test_ceiling_release_carries_audit_depth(self):
        """the release rows name the round, the real seat verdicts of the open round and a lost seat; routing is unchanged."""
        def release(led):
            now = T0 + 100                                                  # inside round 1 (T2 not reached)
            for _ in range(S.const("C8_author_hold_ceiling")):
                res, specs = decide(led, ret(state="waiting", artifact=""), now=now, waited=True)      # counted blocks (a free seated block is not)
                self.assertEqual(res["decision"], "block")
                apply(led, specs, now)
                now += 1
            res, specs = decide(led, ret(), now=now, waited=True)
            self.assertEqual((res["decision"], res["cause"]), ("handed", "ceiling"))
            return row_of(specs, "author_released_unverified")[3], row_of(specs, "handed_to_main")[3]
        # 0 verdicts: seatless claim (a failed claim that never got a seat verdict in the fixture)
        rel, hand = release(Led().pending("c1"))
        self.assertEqual((rel["round"], rel["seat_verdicts"], rel["lost_seat"]), (1, 0, False))
        self.assertEqual((hand["round"], hand["seat_verdicts"], hand["lost_seat"]), (1, 0, False))
        # partial verdicts: one confirm of three seats
        led = Led().pending("c1")
        led.verdicts("c1", T0 + 10, ["CONFIRM"])
        rel, _ = release(led)
        self.assertEqual((rel["round"], rel["seat_verdicts"], rel["lost_seat"]), (1, 1, False))
        # lost seat: T2 of round 1 passed with no verdict (no_seat), so round 2 is open at the release
        led = Led().pending("c1")
        now = T0 + 700
        for _ in range(S.const("C8_author_hold_ceiling")):
            res, specs = decide(led, ret(state="waiting", artifact=""), now=now, waited=True)      # counted blocks (a free seated block is not)
            apply(led, specs, now)
            now += 1
        res, specs = decide(led, ret(), now=now, waited=True)
        self.assertEqual((res["decision"], res["cause"]), ("handed", "ceiling"))
        rel, hand = row_of(specs, "author_released_unverified")[3], row_of(specs, "handed_to_main")[3]
        self.assertEqual((rel["seat_verdicts"], rel["lost_seat"]), (0, True))
        self.assertTrue(hand["lost_seat"])

    def test_the_ceiling_is_read_from_the_schema_with_a_default_of_five(self):
        self.assertEqual(A._ceiling(), S.const("C8_author_hold_ceiling"))
        self.assertEqual(A.C8_DEFAULT, 5)
        self.assertIn("author_released_unverified", S.schema()["event_data"])
        self.assertEqual(S.schema()["event_data"]["author_released_unverified"], ["cause", "claims", "stops", "round", "seat_verdicts", "lost_seat"])


class TestVerdictNotice(unittest.TestCase):
    def test_warn_note_handed_to_main(self):
        """G21: the WARN (grade 2, corrected) and NOTE (grade 1, acknowledged) verdicts that the dispositions close are handed to main, once,
        as evidence (`handed_to_main`, cause `verdict-notice`); the hold ends with the close, a FAIL of grade 3 is no notice."""
        led = Led().fail("c1", sev=2).fail("c2", sev=1, at=T0 + 20)
        d = dall(led, "c1") + dall(led, "c2", "acknowledged", "")
        res, specs = decide(led, ret(claims=("c1", "c2"), disp=d))
        self.assertEqual((res["decision"], res["why"]), ("allow", "done"))
        self.assertEqual(kinds(specs), ["hold_opened_author", "handed_to_main", "closed_disposition"])
        notice = row_of(specs, "handed_to_main")[3]
        self.assertEqual(notice["cause"], "verdict-notice")
        self.assertEqual(notice["claims"], ["c1", "c2"])
        self.assertEqual([(v["claim_id"], v["grade"], v["action"]) for v in notice["verdicts"]],
                         [(x["claim_id"], "WARN" if x["claim_id"] == "c1" else "NOTE", x["action"]) for x in d])
        f = after(led, specs)
        self.assertEqual((f.claims["c1"].state, f.claims["c2"].state), ("CORRECTED", "DEFERRED"))
        self.assertFalse(f.owner_hold_live(OWNER))                         # a notice ends nothing and starts nothing: evidence only
        self.assertTrue(all(c.state != "AWAITING_MAIN" for c in f.claims.values()))
        led = Led().passed("c1")                                           # nothing disposed of: no notice
        self.assertEqual(kinds(decide(led, ret())[1]), ["hold_opened_author", "closed_disposition"])
        self.assertIn("verdicts", S.schema()["event_data"]["handed_to_main"])


class TestDispatcherQuorum(unittest.TestCase):
    SENTENCE = ("Count the verdicts as the hooks record them, the same count the claim ledger makes: a CONFIRM with no cite is recorded as "
                "INSUFFICIENT, and so is a REFUTE or an INSUFFICIENT with no finding.")

    def test_dispatcher_quorum_uses_fold(self):
        """G23: the dispatcher decides a claim by the count the hooks record and the fold makes (a CONFIRM with no cite and a REFUTE with no
        finding are INSUFFICIENT, never a vote); the schema text and the dispatcher agent text say so, and the recorded rows give that count."""
        rule = S.schema()["text"]["quorum-rule"]
        self.assertIn(self.SENTENCE, rule)
        with open(os.path.join(REPO_ROOT, ".claude", "agents", "claim-audit-dispatcher.md"), encoding="utf-8") as fh:
            agent = fh.read()
        begin, end = agent.index("<!-- claim-schema:begin quorum-rule -->"), agent.index("<!-- claim-schema:end quorum-rule -->")
        self.assertIn(self.SENTENCE, agent[begin:end])                     # the generated block of the agent file carries it
        # the same count in the code: what the recorder writes for a CONFIRM with no cite and for a REFUTE with no finding
        confirm_no_cite = REC.verdict_data(("c1", "CONFIRM", None, True, "looks fine"), 1, 1, "s1", True, None)
        refute_no_finding = REC.verdict_data(("c1", "REFUTE", None, True, "wrong"), 1, 1, "s2", True, None)
        confirm_cited = REC.verdict_data(("c1", "CONFIRM", None, True, "see store.py:12"), 1, 1, "s3", True, None)
        self.assertEqual((confirm_no_cite["verdict"], refute_no_finding["verdict"], confirm_cited["verdict"]),
                         ("INSUFFICIENT", "INSUFFICIENT", "CONFIRM"))
        led = Led().pending("c1")
        for i, vd in enumerate((confirm_no_cite, REC.verdict_data(("c1", "CONFIRM", None, True, "ok"), 1, 1, "s2", True, None))):
            led.add("verdict", "c1", T0 + 2 + i, **vd)
        c = F.fold(led.rows, T0 + 10).claims["c1"]
        self.assertNotEqual(c.state, "PASS")                               # two CONFIRMs with no cite make no quorum
        led = Led().pending("c1")
        for i in range(2):
            led.add("verdict", "c1", T0 + 2 + i, **REC.verdict_data(("c1", "CONFIRM", None, True, f"see store.py:{i + 1}"), 1, 1, f"s{i}", True, None))
        self.assertEqual(F.fold(led.rows, T0 + 10).claims["c1"].state, "PASS")      # two cited CONFIRMs do


class TestUninterceptedDispatcher(unittest.TestCase):
    """G1 (CA-10): an author whose dispatcher call went out and registered nothing (the dispatch gate lets a subagent caller
    through unenforced, `hook_gap combo_unproved subagent:Agent`) cannot register by calling again. After that launch its stop
    takes route R4: it names its claims in the `claims` array of its final return block (`needs-main`)."""

    def launched(self, agent_type="dispatcher"):
        return Led().add("child_launched", None, T0 + 1, OWNER, child_type=agent_type, tool="Agent")

    def test_launched_dispatcher_without_claim_takes_the_return_path(self):
        report = ret(claims=("the cache is bounded",), artifact="out.md")
        led = self.launched("claim-audit-dispatcher")
        res, specs = decide(led, report, agent="plan")                     # route R4: handed to main at once
        self.assertEqual((res["decision"], res["cause"], kinds(specs)), ("handed", "needs-main", ["hold_opened_author", "handed_to_main"]))
        led = self.launched("claim-audit-dispatcher")
        res, specs = decide(led, "no block", agent="plan", now=T0 + 100)  # a hold opened by an earlier stop (a grammar block)
        self.assertEqual(res["kind"], "author-grammar")
        apply(led, specs, T0 + 100)
        led.registered("m1", at=T0 + 610, owner=MAIN, label="the cache is bounded")
        res, specs = decide(led, report, agent="plan", now=T0 + 620)
        self.assertEqual((res["decision"], res["why"]), ("allow", "registered-by-main"))

    def test_no_launch_keeps_the_dispatcher_demand(self):
        """The switch needs the launch row: an author that never called the dispatcher is still told to call it, whatever its return names."""
        report = ret(claims=("the cache is bounded",), artifact="out.md")
        self.assertEqual(decide(Led(), report, agent="plan")[0]["kind"], "author-no-claim")
        led = Led().add("child_launched", None, T0 + 1, OWNER, child_type="research", tool="Agent")   # a non-audit child is no dispatcher call
        self.assertEqual(decide(led, report, agent="plan")[0]["kind"], "author-no-claim")
        led = Led().add("child_launched", None, T0 + 1, f"{SESSION}:a2", child_type="claim-audit-dispatcher", tool="Agent")
        self.assertEqual(decide(led, report, agent="plan")[0]["kind"], "author-no-claim")           # the launch of another agent

    def test_launched_dispatcher_return_without_claims_is_still_blocked(self):
        """The return path still demands a claim: an empty `claims` array is `author-no-claim`, and the text now names the way out."""
        res, _specs = decide(self.launched("claim-audit-dispatcher"), ret(claims=()), agent="plan")
        self.assertEqual(res["kind"], "author-no-claim")
        self.assertIn("do not call it again", res["reason"])
        self.assertIn("claims array of the final json block", res["reason"])

    def test_the_launch_switches_the_branch_not_only_the_text(self):
        """with no launch the first branch blocks `author-no-claim` before the return is read; with a launch the return is read, so a report with
        no return block reaches the return error and not `author-no-claim`. Reverting the switch makes the second assertion fail."""
        bare = "I finished, no return block."
        self.assertEqual(decide(Led(), bare, agent="plan")[0]["kind"], "author-no-claim")
        self.assertNotEqual(decide(self.launched("claim-audit-dispatcher"), bare, agent="plan")[0]["kind"], "author-no-claim")

    def test_a_refused_dispatcher_call_is_no_unintercepted_launch(self):
        """the dispatch gate intercepted and refused the call (a `reg_denied` row beside the launch row): the author must repeat a corrected
        call, so it stays held with `author-no-claim` and is not sent to the return path."""
        report = ret(claims=("the cache is bounded",), artifact="out.md")
        led = Led().add("reg_denied", None, T0 + 1, OWNER, kind="header").add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")
        self.assertFalse(A.dispatcher_launched(led.rows, OWNER))
        self.assertEqual(decide(led, report, agent="plan")[0]["kind"], "author-no-claim")

    def test_a_step_denied_launch_is_no_launch_for_the_hold_and_the_gate_alike(self):
        """a launch that the step gate denied is no launch, in the hold helper and in the register-gate helper (one rule)."""
        led = Led().add("step_denied", None, T0 + 1, OWNER, kind="x", type="claim-audit-dispatcher").add(
            "child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")
        self.assertFalse(A.dispatcher_launched(led.rows, OWNER))


class TestSinglePathAndRouteR4(unittest.TestCase):
    """N10, F10 single path: every author (including `kernel-design-impl`, `kernel-perf-optimization` and `profiling`) carries Agent
    and registers via the dispatcher; route R4 (`needs-main` / `registered-by-main`) applies only after an unintercepted dispatcher launch."""

    def assertHanded(self, res, msg=None):
        """a named claim main has not registered hands the stop to main at once (no wait, no block)."""
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "needs-main"), msg)

    def unintercepted(self, led=None, at=T0 + 1, session=SESSION):
        led = Led() if led is None else led
        return led.add("child_launched", None, at, f"{session}:a1", child_type="claim-audit-dispatcher", tool="Agent")

    def run_agent(self, agent):
        report = ret(claims=("kdi-claim",), artifact="out.md")
        res, specs = decide(self.unintercepted(), report, agent=agent)     # main is not running while this stop is held: hand off at once
        self.assertHanded(res, agent)
        self.assertEqual(kinds(specs), ["hold_opened_author", "handed_to_main"], agent)
        led = self.held(agent=agent)                                       # a hold opened by an earlier stop
        self.assertTrue(F.fold(led.rows, T0 + 601).owner_hold_live(OWNER))
        led.registered("m1", at=T0 + 610, owner=MAIN, label="kdi-claim")                  # main registered the named claim (by its label)
        res, specs = decide(led, report, agent=agent, now=T0 + 620)
        self.assertEqual((res["decision"], res["why"]), ("allow", "registered-by-main"), agent)
        self.assertEqual(kinds(specs), ["closed_disposition"])
        self.assertFalse(after(led, specs, T0 + 620).owner_hold_live(OWNER), agent)

    def test_single_path_and_route_r4_registered_by_main(self):
        self.assertEqual(len(S.schema()["author_agents"]), 9)
        self.assertTrue(set(KERNEL_AND_PROFILING_AUTHORS) <= set(S.schema()["author_agents"]))
        # Single path: without an unintercepted dispatcher launch, every author requires own registration (main's claim does not release it)
        for agent in KERNEL_AND_PROFILING_AUTHORS + ("debug",):
            led = Led().registered("m1", at=T0 + 5, owner=MAIN, label="kdi-claim")
            self.assertEqual(decide(led, ret(claims=("kdi-claim",)), agent=agent)[0]["kind"], "author-no-claim", agent)
            self.assertEqual(decide(Led().passed("c1"), ret(), agent=agent)[0]["decision"], "allow", agent)
        # Route R4: after an unintercepted dispatcher launch, main's registration after the hold opened closes the hold
        for agent in KERNEL_AND_PROFILING_AUTHORS:
            self.run_agent(agent)
        for key, kw in (("the kernel is race free", {"text": "The  kernel is RACE free"}), ("m7", {})):
            led = self.held()
            led.registered("m7", at=T0 + 200, owner=MAIN, **kw)
            res, specs = decide(led, ret(claims=(key,)), agent="profiling", now=T0 + 300)
            self.assertEqual((res["decision"], res["why"]), ("allow", "registered-by-main"), key)
        # a claim of another author, or of main in another session, is not the claim main registered
        led = self.held()
        led.registered("m7", at=T0 + 200, owner=f"{SESSION}:a2", label="kdi-claim")
        self.assertHanded(decide(led, ret(claims=("kdi-claim",)), agent="profiling")[0])
        led = self.held()
        led.registered("m7", at=T0 + 200, owner="s9:main", label="kdi-claim")
        self.assertHanded(decide(led, ret(claims=("kdi-claim",)), agent="profiling")[0])
        # one named claim not registered is enough to hand it to main
        led = self.held()
        led.registered("m1", at=T0 + 200, owner=MAIN, label="a")
        self.assertHanded(decide(led, ret(claims=("a", "b")), agent="profiling")[0])
        # no return, or a return that names no claim: the claim is mandatory
        self.assertEqual(decide(self.unintercepted(), ret(claims=()), agent="profiling")[0]["kind"], "author-no-claim")
        self.assertEqual(decide(self.unintercepted(), "", agent="profiling")[0]["kind"], "author-grammar")
        self.assertEqual(decide(self.unintercepted(), "no block", agent="profiling")[0]["kind"], "author-grammar")

    def held(self, agent="profiling", at=T0 + 100, session=SESSION):
        """A ledger in which an author with an unintercepted dispatcher launch has opened its hold at `at`: its first stop had no
        return block (`author-grammar`), so the hold stays live and the next stop reads the claims array."""
        led = self.unintercepted(at=at - 10, session=session)
        res, specs = decide(led, "no block", agent=agent, now=at, session=session)
        self.assertEqual((res["decision"], res["kind"], kinds(specs)), ("block", "author-grammar", ["hold_opened_author", "hold_block"]))
        apply(led, specs, at)
        return led

    def test_r1_ca3_2_every_author_card_carries_agent_tool(self):
        """every `author_agents` card carries `Agent` and `Write` (only authors and `claim-audit-dispatcher` carry `Agent`,
        while leaf cards and executors do not)."""
        for agent in S.schema()["author_agents"]:
            path = os.path.join(REPO_ROOT, ".claude", "agents", f"{agent}.md")
            with open(path, encoding="utf-8") as fh:
                head = fh.read().split("---")[1]                   # the front matter
            tools = [ln for ln in head.splitlines() if ln.startswith("tools:")]
            self.assertEqual(len(tools), 1, agent)
            tlist = [t.strip() for t in tools[0][len("tools:"):].split(",")]
            self.assertIn("Agent", tlist, agent)
            self.assertIn("Write", tlist, agent)
            if agent == "profiling":
                self.assertNotIn("Edit", tlist)
        # HOOK-CHANGE-TRIAGE t236: plan-lite.md card; failure was "'Agent' not found in plan-lite tools"; verdict: TEST-WRONG; evidence: plan-lite.md:23 "launch no agent" and it is not an author_agents member; action: plan-lite added to no_agent.
        # HOOK-CHANGE-TRIAGE 2026-12-23: the `executor` agent type joins the `runner` rows (a non-author leaf type: no Agent tool, may dispatch nothing); failure was "none (new coverage)"; verdict: ADDED; evidence: .claude/agents/executor.md tools line, claim_schema.json author_agents; action: executor added next to runner.
        no_agent = {"claim-reviewer", "task-done-audit", "option-scout", "option-reviewer", "implement", "runner", "executor", "kernel-implement", "plan-lite"}
        agents_dir = os.path.join(REPO_ROOT, ".claude", "agents")
        for fname in sorted(os.listdir(agents_dir)):
            if not fname.endswith(".md"):
                continue
            stem = fname[:-3]
            with open(os.path.join(agents_dir, fname), encoding="utf-8") as fh:
                head = fh.read().split("---")[1]
            tools = [ln for ln in head.splitlines() if ln.startswith("tools:")][0]
            tlist = [t.strip() for t in tools[len("tools:"):].split(",")]
            if stem in no_agent:
                self.assertNotIn("Agent", tlist, stem)
            else:
                self.assertIn("Agent", tlist, stem)

    def test_r1_ca3_3_older_or_final_main_claim_does_not_release(self):
        """only a claim that main declared after this author's hold opened and that the audit has not yet decided releases an author
        on route R4; an older claim of main with the same label, or one that is already confirmed or failed, does not."""
        report = ret(claims=("kdi-claim",))
        led = self.unintercepted().registered("m1", at=T0 + 5, owner=MAIN, label="kdi-claim")   # main registered it before the hold opened
        res, specs = decide(led, report, agent="profiling", now=T0 + 100)
        self.assertHanded(res)                                                                  # not released: handed to main
        self.assertEqual(row_of(specs, "handed_to_main")[3]["names"], ["kdi-claim"])
        for how in ("passed", "fail"):                                                          # declared after the hold opened but already decided
            led = self.held()
            getattr(led, how)("m2", at=T0 + 200, owner=MAIN, label="kdi-claim")
            self.assertHanded(decide(led, report, agent="profiling")[0], how)
        led = self.held()                                                                       # control: registered after the hold, still open
        led.registered("m1", at=T0 + 5, owner=MAIN, label="kdi-claim")
        led.pending("m3", at=T0 + 200, owner=MAIN, label="kdi-claim")
        res, specs = decide(led, report, agent="profiling")
        self.assertEqual((res["decision"], res["why"]), ("allow", "registered-by-main"))

    def test_r1_ca3_4_session_id_with_colon_matches_main(self):
        """the session of an owner `<session>:<agent>` is everything before the last colon, as everywhere else: a session id
        that holds a colon finds its own main thread, and the main thread of the session `s` is not the main of `s:1`."""
        report = ret(claims=("kdi-claim",))
        sess = "s:1"
        led = self.held(session=sess)
        led.registered("m1", at=T0 + 200, owner="s:main", label="kdi-claim")             # the main thread of the session `s`
        self.assertHanded(decide(led, report, agent="profiling", session=sess)[0])
        led.registered("m2", at=T0 + 210, owner=f"{sess}:main", label="kdi-claim")       # its own main thread
        res, specs = decide(led, report, agent="profiling", session=sess)
        self.assertEqual((res["decision"], res["why"]), ("allow", "registered-by-main"))

    def test_unintercepted_author_whose_main_never_registers_is_never_held_to_the_ceiling(self):
        """before, the stop of an author on route R4 was blocked until the ceiling (main is not running while it is held, so
        it could not register); now its stop is handed to main at once and spends no block, while without a launch the single path holds it."""
        res, specs = decide(self.unintercepted(), ret(claims=("kdi-claim",)), agent="kernel-design-impl", now=T0 + 600)
        self.assertHanded(res)
        self.assertNotIn("hold_block", kinds(specs))
        self.assertNotIn("author_released_unverified", kinds(specs))
        res_single, specs_single = decide(Led(), ret(claims=("kdi-claim",)), agent="kernel-design-impl", now=T0 + 600)
        self.assertEqual((res_single["decision"], res_single["kind"]), ("block", "author-no-claim"))
        self.assertIn("hold_block", kinds(specs_single))

    def test_the_agent_texts_state_the_claims_block_rule(self):
        """The block text of `author-no-claim` names the main thread and the ceiling by its constant, with no number written in it; the
        `author-claims-unregistered` kind is gone and the main Stop's `register` text names the dispatcher."""
        text = A.block_text("author-no-claim")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-no-claim names no main thread, ceiling or release (agent text names no internal constant);
        # failure was "'main thread' not found in 'claim-author-hold: blocked (author-no-claim) — you s"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; the claim-audit-dispatcher pointer assertion below is kept; action: test edited.
        self.assertNotIn(str(S.const("C8_author_hold_ceiling")) + " held", text)
        # HOOK-CHANGE-TRIAGE author-no-claim-pin: the negative pin above is near-vacuous alone; the text must say what the author does; verdict: TEST-WRONG;
        # evidence: register row CF:477; action: positive pins on the cause and the NEXT line added, the negative pin kept.
        self.assertIn("(author-no-claim)", text)
        self.assertIn("no claim registered", text)
        self.assertIn("NEXT: register a claim with claim-audit-dispatcher", text)
        self.assertNotIn("author-claims-unregistered", S.schema()["author_block_text"])
        self.assertIn("claim-audit-dispatcher", " ".join(S.schema()["block_text"]["register"]))


class TestNeedsMain(unittest.TestCase):
    """an author whose dispatcher launch was unintercepted (route R4) and names claims that main has not
    registered is not held: main is not running while the author's stop is held, so a hold could only run to the ceiling. The
    first stop hands to main at once (`handed_to_main`, cause `needs-main`, the unregistered names in `names`), and the main Stop blocks
    main until it has registered them (`test_claim_main_stop.py`)."""

    def test_unregistered_claims_hand_to_main_at_once(self):
        for agent in KERNEL_AND_PROFILING_AUTHORS:
            led = Led().add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")
            res, specs = decide(led, ret(claims=("kdi-claim", "second claim")), agent=agent)
            self.assertEqual((res["decision"], res.get("cause")), ("handed", "needs-main"), agent)      # the shell allows the stop
            self.assertEqual(kinds(specs), ["hold_opened_author", "handed_to_main"], agent)
            self.assertEqual(row_of(specs, "handed_to_main")[3],
                             {"cause": "needs-main", "claims": [], "names": ["kdi-claim", "second claim"]}, agent)
            self.assertFalse(after(led, specs).owner_hold_live(OWNER), agent)
            apply(led, specs, T0 + 600)
            self.assertEqual(decide(led, ret(claims=("kdi-claim",)), agent=agent, now=T0 + 700)[0], {"decision": "allow", "why": "ended"})

    def test_only_the_unregistered_names_are_handed(self):
        led = Led().add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")
        res, specs = decide(led, "no block", agent="profiling", now=T0 + 100)      # a hold opened by an earlier stop (a grammar block)
        apply(led, specs, T0 + 100)
        led.registered("m1", at=T0 + 200, owner=MAIN, label="a")
        res, specs = decide(led, ret(claims=("a", "b")), agent="profiling")
        self.assertEqual(row_of(specs, "handed_to_main")[3]["names"], ["b"])

    def test_an_unintercepted_dispatcher_launch_hands_off_too(self):
        led = Led().add("child_launched", None, T0 + 1, OWNER, child_type="claim-audit-dispatcher", tool="Agent")
        res, specs = decide(led, ret(claims=("the cache is bounded",)), agent="red-team")
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "needs-main"))
        self.assertNotIn("hold_block", kinds(specs))


if __name__ == "__main__":
    unittest.main()
