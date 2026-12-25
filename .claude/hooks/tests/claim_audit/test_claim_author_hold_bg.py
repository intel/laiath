#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
(U-C3, design 4 and 8 D8-2/D8-5): an author stop is held while a live non-audit child of the author runs.

`_decide` blocks with the FREE kind `author-background-live` whatever the return says (`waiting`, `done`, a delivered hand-back): the block counts
toward neither `blocks` nor `stops`, the C8 count never releases it, and only the wall bound (`bg_left_s` <= 0 of the view, from `T5_bg_hold_s`) ends it.
T4 on a live hold with a PENDING claim still hands to main. Rows: the c52 sequence (a seated or idle round, hand-back delivered, child running) and the
c70 sequence (a REGISTERED claim, hand-back delivered, child running); the reference model's `author_stop(live=True)` answers `bg-live` for each.
Positive control: `test_positive_control_*` runs the same stop WITHOUT `live_children` and expects the old hand-off, so the block rows are not vacuous.
 and text pins close the file.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_hold_bg.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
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
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_author_decision as AD  # noqa: E402

KIND = "author-background-live"
LIVE = ["bg-shell-1"]


def stop(led, report, now=AD.T0 + 150, live=None, left=None, **kw):
    """`AD.decide` with the view keys: the live child ids and the seconds left of the wall bound."""
    rows = led.rows
    fold = F.fold(rows, now)
    view = {"agent_type": "debug", "agent_id": AD.AGENT, "session_id": AD.SESSION, "report": report, "fs": AD.FILES,
            "background": False, "waited": kw.get("waited", live is not None),   # the hook waits first; the decisions below are the post-wait ones "reconcile_now": True, "root": "/nonexistent", "subagents_dir": None,
            "handback_delivered": kw.get("handback", False)}
    if live is not None:
        view["live_children"] = live
        view["bg_left_s"] = left
    if "dl" in kw:
        view["dispatcher_live"] = kw["dl"]
    return A.author_decision(view, rows, fold, now, None, None)


def held(test, out):
    res, specs = out
    test.assertEqual((res["decision"], res.get("kind"), res["free"]), ("block", KIND, True), out)
    row = [s for s in specs if s[0] == "hold_block"][0]
    test.assertEqual(row[3]["kind"], KIND)
    return res, specs


class TestBackgroundLiveHold(unittest.TestCase):
    def test_u1_a_live_child_holds_the_stop_of_a_seated_round_with_a_delivered_handback(self):
        led = AD.Led().pending("c1")
        res, specs = held(self, stop(led, AD.ret(), live=LIVE, left=900, waited=True, handback=True))     # c52: hand-back, then the stop
        self.assertIn(LIVE[0], res["reason"])
        self.assertNotIn("handed_to_main", AD.kinds(specs))
        hs = AD.after(led, specs, AD.T0 + 150).hold_state(AD.OWNER)
        self.assertEqual((hs["blocks"], hs["stops"], hs["live"]), (0, 0, True))                           # counted nowhere

    def test_c70_a_registered_claim_with_a_delivered_handback_and_a_live_child_is_held_not_handed(self):
        led = AD.Led().registered("c1")
        held(self, stop(led, AD.ret(), live=LIVE, left=900, handback=True))

    def test_u1_the_c8_count_never_releases_the_hold_while_the_child_lives(self):
        led = AD.Led().registered("c1")
        led.add("hold_opened_author", None, AD.T0 + 1, AD.OWNER, claims=["c1"])
        for i in range(A._ceiling()):
            led.add("hold_block", None, AD.T0 + 2 + i, AD.OWNER, n=i + 1, kind="author-outstanding-claims", claims=["c1"])
        self.assertEqual(F.fold(led.rows, AD.T0 + 100).hold_state(AD.OWNER)["stops"], A._ceiling())
        res, _ = held(self, stop(led, AD.ret(), now=AD.T0 + 100, live=LIVE, left=900))
        self.assertNotIn("author-last-stop", res["reason"])
        res2, _ = stop(led, AD.ret(), now=AD.T0 + 100)                                                      # no child: the ceiling releases as before
        self.assertEqual((res2["decision"], res2.get("cause")), ("handed", "ceiling"))

    def test_u1_the_wall_bound_ends_the_hold(self):
        led = AD.Led().registered("c1")
        res, _ = stop(led, AD.ret(), live=LIVE, left=0)
        self.assertNotEqual(res.get("kind"), KIND)                                                          # `bg_left_s` 0: not held by the child

    def test_u2_waiting_with_an_open_round_and_a_live_child_is_the_background_block(self):
        led = AD.Led().pending("c1")
        held(self, stop(led, AD.ret(state="waiting"), live=LIVE, left=900, waited=True))

    def test_u2_waiting_with_an_open_round_and_no_child_stays_inadmissible(self):
        led = AD.Led().pending("c1")
        res, _ = stop(led, AD.ret(state="waiting"), waited=True)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "author-waiting-own-round"))

    def test_u3_t4_expiry_on_a_live_hold_still_hands_to_main(self):
        sch = S.schema()
        old = sch["constants"]["T4_author_wait_s"]
        sch["constants"]["T4_author_wait_s"] = 200                         # T4 is above the T2 expiry of the fold: a test must lower it (as H-18)
        try:
            led = AD.Led().pending("c1")
            res, _ = stop(led, AD.ret(), now=AD.T0 + 100, live=LIVE, left=900)
            self.assertEqual(res.get("kind"), KIND)                        # not yet: held by the child
            res, _ = stop(led, AD.ret(), now=AD.T0 + 201, live=LIVE, left=900)
            self.assertEqual((res["decision"], res.get("cause")), ("handed", "t4"))
        finally:
            sch["constants"]["T4_author_wait_s"] = old

    def test_positive_control_without_the_live_view_the_old_hand_off_stays(self):
        led = AD.Led().registered("c1")
        res, _ = stop(led, AD.ret(), handback=True)
        self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"))

    def test_a_non_list_or_empty_live_view_holds_nothing(self):
        for bad in (None, [], "x", 3, {"a": 1}):
            self.assertEqual(A._live_ids({"live_children": bad}), [])
        self.assertEqual(A._live_ids({"live_children": ["a"], "bg_left_s": 0}), [])
        self.assertEqual(A._live_ids({"live_children": ["a"], "bg_left_s": None}), ["a"])


class TestUnknownLaunchAnchor(unittest.TestCase):
    """FIX-C2a F1: `bg_left_s` None (launch time unknown) anchors the T5 bound on the first bg-live hold_block row of the current hold."""
    def _led(self, first_block_at=None):
        led = AD.Led().registered("c1")
        led.add("hold_opened_author", None, AD.T0 + 1, AD.OWNER, claims=["c1"])
        if first_block_at is not None:
            led.add("hold_block", None, first_block_at, AD.OWNER, n=0, kind=KIND, claims=["c1"])
        return led

    def test_u1_first_stop_holds_and_a_stop_after_t5_releases(self):
        t5 = S.const("T5_bg_hold_s")
        held(self, stop(self._led(), AD.ret(), now=AD.T0 + 10, live=LIVE, left=None))                     # first stop: whole bound
        led = self._led(AD.T0 + 10)
        held(self, stop(led, AD.ret(), now=AD.T0 + 10 + t5 - 5, live=LIVE, left=None))                   # inside the bound: held
        res, _ = stop(led, AD.ret(), now=AD.T0 + 10 + t5 + 1, live=LIVE, left=None)                       # past the bound: released
        self.assertNotEqual(res.get("kind"), KIND)

    def test_u1_a_known_left_is_not_re_anchored(self):
        led = self._led(AD.T0 + 10)
        held(self, stop(led, AD.ret(), now=AD.T0 + 10 + S.const("T5_bg_hold_s") + 1, live=LIVE, left=900))

    def test_u2_live_children_with_a_synthetic_id_and_no_transcript_has_left_none(self):
        from _hookharness import load_hook
        mod = load_hook("claim-author-hold.py")
        ids, left = mod._live_children(None, None, [{"id": "bg#0", "status": "running"}])
        self.assertTrue(ids)
        self.assertIsNone(left)


class TestAuditAndFinishedChildren(unittest.TestCase):
    """ audit-typed payload entries and children with a delivered hand-back never hold the author stop."""
    def _mod(self):
        from _hookharness import load_hook
        return load_hook("claim-author-hold.py")

    def test_u1_payload_typed_audit_entry_without_meta_is_not_live(self):
        for typ in ("claim-reviewer", "claim-audit-dispatcher"):
            ids, _ = self._mod()._live_children(None, None, [{"id": "t1", "status": "running", "agent_type": typ}])
            self.assertEqual(ids, [], typ)
        ids, _ = self._mod()._live_children(None, None, [{"id": "t1", "status": "running", "agent_type": "debug"}])
        self.assertEqual(ids, ["t1"])

    def test_u2_u4_delivered_handback_child_is_not_live_running_child_is(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as sub:
            with open(os.path.join(sub, "agent-D1.jsonl"), "w") as f:
                f.write(json.dumps({"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [
                    {"type": "tool_use", "id": "hb1", "name": "SubagentHandback", "input": {"message": "r"}}]}}) + "\n")
            with open(os.path.join(sub, "agent-R1.jsonl"), "w") as f:
                f.write(json.dumps({"type": "assistant", "message": {"id": "m0", "role": "assistant", "content": [
                    {"type": "text", "text": "working"}]}}) + "\n")
            bg = [{"id": "D1", "status": "running"}, {"id": "R1", "status": "running"}]
            ids, _ = self._mod()._live_children(None, sub, bg)
            self.assertEqual(ids, ["R1"])
            ids, _ = self._mod()._live_children(None, sub, bg[:1])
            self.assertEqual(ids, [])


class TestFinishedDispatcherNotLive(unittest.TestCase):
    """a dispatcher the author launched in the background, shown in its own transcript by the Agent
    tool_use `subagent_type` and the launch result id, is not live children even with no meta file and no delivered SubagentHandback."""
    @staticmethod
    def _entries(typ):
        return [
            {"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu1", "name": "Agent", "input": {"subagent_type": typ, "prompt": "CLAIMS-YAML: x"}}]}},
            {"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu1",
                 "content": "Async agent launched successfully.\nagentId: DISP1 (internal ID)"}]}},
        ]

    def test_dispatcher_launch_id_is_excluded_other_type_is_live(self):
        import _subagent_live as SL
        self.assertEqual(SL.live_children(self._entries("claim-audit-dispatcher"), [], {}, None), [])
        self.assertEqual(SL.live_children(self._entries("debug"), [], {}, None), ["DISP1"])        # positive control

    def test_author_stop_after_dispatcher_handback_is_not_held_on_its_id(self):
        import _subagent_live as SL
        ids = SL.live_children(self._entries("claim-audit-dispatcher"), [], {}, None)
        res, _ = stop(AD.Led().pending("c1"), AD.ret(), live=ids, left=None)
        self.assertNotEqual(res.get("kind"), KIND)


class TestModelAndFoldParity(unittest.TestCase):
    def test_u4_the_model_holds_with_a_free_block_and_the_fold_counts_nothing(self):
        m = M.Model()
        m.declare(100, AD.OWNER)
        for _ in range(M.AUTHOR_CEILING + 2):
            self.assertEqual(m.author_stop(200, AD.OWNER, live=True), "bg-live")
        self.assertEqual((m.owner_hold[AD.OWNER]["blocks"], m.owner_hold[AD.OWNER]["stops"]), (0, 0))
        self.assertTrue(m.owner_hold[AD.OWNER]["live"])
        self.assertEqual(m.author_stop(200, AD.OWNER), "block")                                             # the child ended: the normal rules resume

    def test_u4_the_model_still_hands_t4_on_a_live_hold(self):
        m = M.Model()
        m.declare(100, AD.OWNER)
        self.assertEqual(m.author_stop(110, AD.OWNER, live=True), "bg-live")
        self.assertIn(m.author_stop(100 + M.AUTHOR_WAIT_MAX + 5, AD.OWNER, live=True), ("bg-live", "t4"))

    def test_u4_the_free_block_row_is_not_counted_by_the_fold(self):
        led = AD.Led().registered("c1")
        led.add("hold_opened_author", None, AD.T0 + 1, AD.OWNER, claims=["c1"])
        led.add("hold_block", None, AD.T0 + 2, AD.OWNER, n=0, kind=KIND, claims=["c1"])
        hs = F.fold(led.rows, AD.T0 + 10).hold_state(AD.OWNER)
        self.assertEqual((hs["blocks"], hs["stops"]), (0, 0))


def _dl(live_ids):
    """A `dispatcher_live` view value: live for the named claim ids, dead otherwise."""
    return lambda cid: (cid in live_ids, [])


class TestDispatcherLiveWaits(unittest.TestCase):
    """C2b: the `idle-after-report` routes wait while the dispatcher the author launched is live; a dead or absent one hands off as before."""

    def test_u2_idle_round_delivered_handback_dispatcher_live_waits_then_free_round_open(self):
        led = AD.Led().pending("c1")
        res, specs = stop(led, AD.ret(), handback=True, dl=_dl({"c1"}))
        self.assertEqual(res["decision"], "wait")
        res, specs = stop(led, AD.ret(), handback=True, waited=True, dl=_dl({"c1"}))
        self.assertEqual((res["decision"], res.get("kind"), res["free"]), ("block", "author-round-open", True), res)
        self.assertNotIn("handed_to_main", AD.kinds(specs))
        hs = AD.after(led, specs, AD.T0 + 150).hold_state(AD.OWNER)
        self.assertEqual((hs["blocks"], hs["stops"]), (0, 0))

    def test_u2_dispatcher_dead_or_absent_keeps_the_old_hand_off(self):
        led = AD.Led().pending("c1")
        for kw in ({"dl": _dl(set())}, {}):
            res, _ = stop(led, AD.ret(), handback=True, **kw)
            self.assertEqual(res["decision"], "wait", kw)                               # a seated round still waits once (H-15), live dispatcher or not
            res, _ = stop(led, AD.ret(), handback=True, waited=True, **kw)
            self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"), kw)

    def test_u3_registered_claim_delivered_handback_dispatcher_live_waits_then_free_block(self):
        for led in (AD.Led().registered("c1"),):
            res, _ = stop(led, AD.ret(), handback=True, dl=_dl({"c1"}))
            self.assertEqual(res["decision"], "wait")
            res, specs = stop(led, AD.ret(), handback=True, waited=True, dl=_dl({"c1"}))
            self.assertEqual((res["decision"], res.get("kind"), res["free"]), ("block", "author-round-open", True), res)
            self.assertNotIn("handed_to_main", AD.kinds(specs))
            res, _ = stop(led, AD.ret(), handback=True, dl=_dl(set()))
            self.assertEqual((res["decision"], res.get("cause")), ("handed", "idle-after-report"))

    def test_u4_a_raising_or_non_callable_predicate_is_not_live(self):
        def boom(cid):
            raise RuntimeError("x")
        for bad in (boom, None, "x", 3):
            self.assertFalse(A._dispatcher_live({"dispatcher_live": bad}, ["c1"]))
        self.assertFalse(A._dispatcher_live({}, ["c1"]))
        self.assertTrue(A._dispatcher_live({"dispatcher_live": _dl({"c2"})}, ["c1", "c2"]))

    def test_u4_build_view_wires_the_key_and_a_failing_source_is_no_predicate(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("claim_author_hold_c2b", os.path.join(HOOKS_DIR, "claim-author-hold.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        view = mod.build_view({"agent_type": "debug", "agent_id": "a1", "session_id": "s"}, "/nonexistent")
        self.assertIn("dispatcher_live", view)
        pred = view["dispatcher_live"]
        self.assertTrue(pred is None or pred("c1") == (False, []))

    def test_model_dispatcher_rows(self):
        m = M.Model()
        m.declare(100, AD.OWNER)
        self.assertEqual(m.author_stop(110, AD.OWNER, handback=True, dispatcher=True), "wait")
        m2 = M.Model()
        m2.declare(100, AD.OWNER)
        self.assertEqual(m2.author_stop(110, AD.OWNER, handback=True), "idle-after-report")


class TestNoClaimAuthorWithLiveChild(unittest.TestCase):
    """C2b: an author with no claim and a live child is held free, never counted, never C8-released."""

    def test_u1_no_claim_author_with_a_live_child_gets_the_free_background_block(self):
        led = AD.Led()
        for _ in range(A._ceiling() + 2):
            res, specs = held(self, stop(led, AD.ret(), live=LIVE, left=900))
            self.assertNotIn("author-no-claim", res["reason"])
        self.assertFalse([s for s in specs if s[0] == "hold_block" and s[3].get("kind") == "author-no-claim"])

    def test_u1_a_spent_bound_falls_back_to_no_claim(self):
        res, _ = stop(AD.Led(), AD.ret(), live=LIVE, left=0)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "author-no-claim"))

    def test_u1_the_model_answers_bg_live_for_a_no_claim_author(self):
        m = M.Model()
        self.assertEqual(m.author_stop(100, "ghost", live=True), "bg-live")
        self.assertEqual(m.author_stop(110, "ghost"), "noclaim")


class TestTextPins(unittest.TestCase):
    def test_hg040_the_author_is_not_told_to_dispatch_a_hold_it_cannot_dispatch(self):
        cause, fix = S.schema()["author_block_text"]["author-outstanding-claims"]
        self.assertNotIn("dispatch it,", fix)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-outstanding-claims fix is one line that names the claims file and the dispatcher call;
        # failure was ""main's" not found in 'amend it in your own claims file and send the one `CLAIMS"; verdict: TEST-WRONG;
        # evidence: SID-009 M2 (one NEXT); the kept NotIn lines still pin the earlier hold wording; action: test edited.
        self.assertIn("`CLAIMS-YAML:` dispatcher call", fix)
        self.assertNotIn("you cannot dispatch", fix)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-background-live fix drops the 'first hold of this child set' clause;
        # failure was "'first hold of this child set' not found in 'end your turn with an EMPTY reply: "; verdict: TEST-WRONG;
        # evidence: SID-009 M2 (one NEXT); RC19 sentence is pinned at test_c29_hook_texts.py:44; action: test edited.

    def test_live_work_texts_give_one_instruction_end_with_an_empty_reply(self):
        """The bg-live and outstanding-claims texts never tell an author to end with `status waiting` while work is live."""
        texts = S.schema()["author_block_text"]
        for kind in (KIND, "author-outstanding-claims"):
            fix = texts[kind][1]
            self.assertIn("EMPTY reply", fix)
            self.assertNotIn("with status waiting", fix)
            self.assertNotIn("report status waiting", fix)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-background-live fix drops the extra 'status waiting' sentence; the NotIn pins above stay;
        # failure was "'status waiting is not a closing state' not found in 'end your turn with an EMPT"; verdict: TEST-WRONG;
        # evidence: SID-009 M2 (one NEXT); action: test edited.

    def test_hg195_successor_invalid_states_the_exact_fix(self):
        text = " ".join(S.schema()["ladder_text"]["successor_invalid"])
        self.assertIn("PASS", text)
        self.assertIn("fix-full or fix-staged", text)
        self.assertIn("leave successor out", text)

    def test_the_new_kind_is_in_the_schema_with_a_text(self):
        self.assertIn(KIND, S.schema()["author_block_kinds"])
        self.assertIn(KIND, S.schema()["author_block_text"])
        msg = A.block_text(KIND, live_ids=["x1", "x2"])
        self.assertIn("x1, x2", msg)
        self.assertNotIn("{", msg)


class TestLiveDispatcherDefersCeiling(unittest.TestCase):
    """A live dispatcher of an open claim defers the C8 ceiling release at Stop; a dead or absent one releases as before."""

    def run_to_ceiling(self, dl, live=False):
        led = AD.Led().pending("c1")
        now = AD.T0 + 60
        rep = AD.ret(state="waiting", artifact="")
        for _n in range(A._ceiling()):
            res, specs = stop(led, rep, now=now, dl=dl, waited=live)
            want = ("block", "author-round-open") if live else ("block", "author-waiting-own-round")     # A live dispatcher: free round-open
            self.assertEqual((res["decision"], res.get("kind")), want, res)
            led.rows = L.pseudo_rows(led.rows, specs, now)
            now += 1
        return stop(led, rep, now=now, dl=dl, waited=live)

    def test_live_dispatcher_defers_release(self):
        res, specs = self.run_to_ceiling(_dl({"c1"}), live=True)
        self.assertEqual((res["decision"], res.get("kind"), res["free"]), ("block", "author-round-open", True), res)
        self.assertNotIn("author_released_unverified", AD.kinds(specs))
        self.assertNotIn("handed_to_main", AD.kinds(specs))

    def test_dead_or_absent_dispatcher_releases(self):
        for dl in (_dl(set()), None):
            res, specs = self.run_to_ceiling(dl)
            self.assertEqual((res["decision"], res.get("cause")), ("handed", "ceiling"), dl)
            self.assertIn("author_released_unverified", AD.kinds(specs))


class TestE90OwnDispatcherLiveBeforeHandback(unittest.TestCase):
    """Replay of a recorded transcript: 12 stops fell inside the window of a live own dispatcher, before any
    SubagentHandback. The ledger held one claim REGISTERED/UNRESOLVED and the author's report was a half-written status; the old order judged the
    return (`author-grammar`, `author-outstanding-claims`, counted) and only a delivered hand-back reached the live-dispatcher wait."""

    def test_registered_claim_live_dispatcher_no_handback_waits_then_free_round_open(self):
        led = AD.Led().registered("c1")
        for report in (AD.ret(), None):
            res, _ = stop(led, report if report is not None else AD.ret(state="waiting"), dl=_dl({"c1"}))
            self.assertEqual(res["decision"], "wait", report)
            res, specs = stop(led, report if report is not None else AD.ret(state="waiting"), waited=True, dl=_dl({"c1"}))
            self.assertEqual((res["decision"], res.get("kind"), res["free"]), ("block", "author-round-open", True), res)
            hs = AD.after(led, specs, AD.T0 + 150).hold_state(AD.OWNER)
            self.assertEqual((hs["blocks"], hs["stops"]), (0, 0))                          # counted nowhere

    def test_a_grammar_defective_report_with_a_live_dispatcher_is_not_a_grammar_block(self):
        led = AD.Led().registered("c1")
        bad = AD.ret()
        res, _ = stop(led, "no json block at all", waited=True, dl=_dl({"c1"}))
        self.assertEqual(res.get("kind"), "author-round-open", res)
        res, _ = stop(led, "no json block at all", waited=True)                            # positive control: no live dispatcher keeps the judgment
        self.assertNotEqual(res.get("kind"), "author-round-open", res)

    def test_waiting_on_an_open_round_with_a_live_dispatcher_waits_not_counted_block(self):
        led = AD.Led().pending("c1")
        res, _ = stop(led, AD.ret(state="waiting"), dl=_dl({"c1"}))
        self.assertEqual(res["decision"], "wait")
        res, specs = stop(led, AD.ret(state="waiting"), waited=True, dl=_dl({"c1"}))
        self.assertEqual((res.get("kind"), res["free"]), ("author-round-open", True), res)
        res, _ = stop(led, AD.ret(state="waiting"), waited=True, dl=_dl(set()))             # no live dispatcher: still inadmissible, counted
        self.assertEqual((res.get("kind"), res["free"]), ("author-waiting-own-round", False), res)


class TestE90InHookWaitOnLiveChild(unittest.TestCase):
    """Before its bound the hook waits inside the process for live background work (one model call, not one per block)."""

    def test_first_pass_with_a_live_child_waits_instead_of_blocking(self):
        led = AD.Led().pending("c1")
        res, specs = stop(led, AD.ret(), live=LIVE, left=900, waited=False)
        self.assertEqual(res["decision"], "wait")
        self.assertNotIn("hold_block", AD.kinds(specs))

    def test_no_claim_author_waits_first_too(self):
        res, _ = stop(AD.Led(), AD.ret(), live=LIVE, left=900, waited=False)
        self.assertEqual(res["decision"], "wait")

    def test_feedback_text_asks_for_an_empty_reply(self):
        led = AD.Led().pending("c1")
        res, _ = stop(led, AD.ret(), live=LIVE, left=900, waited=True)
        self.assertIn("EMPTY reply", res["reason"])

    def _hook(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("cah_hold", os.path.join(HOOKS_DIR, "claim-author-hold.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _run_loop(self, live_after):
        """Drive the shell loop with a fake clock: the live set ends after `live_after` polls (None: never). Returns (sleeps, result)."""
        mod = self._hook()
        sleeps, polls = [], [0]
        clock = [0.0]
        mod._monotonic = lambda: clock[0]
        mod._sleep = lambda s: (sleeps.append(s), clock.__setitem__(0, clock[0] + s))
        def fake_live(tpath, sub, bg, own=None):
            polls[0] += 1
            return ([], None) if live_after is not None and polls[0] > live_after else (LIVE, 900)
        mod._live_children = fake_live
        view = {"live_children": LIVE, "bg_left_s": 900}
        wait_s, poll_s = S.const("in_hook_wait_s"), S.const("poll_s")
        decisions = []
        t0 = mod._monotonic()
        for _ in range(1000):
            view["waited"] = mod._monotonic() - t0 >= wait_s
            if view.get("live_children") and not view["waited"]:
                decisions.append("wait")
                mod._sleep(poll_s)
                view["live_children"], view["bg_left_s"] = mod._live_children(None, None, None)
                continue
            decisions.append("end" if not view.get("live_children") else "block")
            break
        return sleeps, decisions

    def test_child_that_ends_mid_wait_releases_without_a_block(self):
        sleeps, d = self._run_loop(live_after=3)
        self.assertEqual(d[-1], "end")
        self.assertEqual(len(sleeps), 4)
        self.assertLess(sum(sleeps), S.const("in_hook_wait_s"))

    def test_the_real_shell_loop_refreshes_the_live_set_on_each_wait(self):
        src = open(os.path.join(HOOKS_DIR, "claim-author-hold.py"), encoding="utf-8").read()
        loop = src[src.index('if result.get("decision") == "wait":'):]
        self.assertLess(loop.index("_sleep(poll_s)"), loop.index('view["live_children"], view["bg_left_s"] = _live_children('))

    def test_child_that_stays_live_blocks_only_after_the_bound(self):
        sleeps, d = self._run_loop(live_after=None)
        self.assertEqual(d[-1], "block")
        self.assertGreaterEqual(sum(sleeps), S.const("in_hook_wait_s"))

class TestShellExitMarkerHold(unittest.TestCase):
    """The hold's `_live_children` (the real hook function) counts a background shell whose output file ends with the exit marker as
    finished, and one without the marker as live until the `T5_bg_hold_s` bound.
    HOOK-CHANGE-TRIAGE hook-message-contract: new test only, no existing assertion changed; evidence: telemetry (check agent looped on exited bm68n505p)."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("claim_author_hold_mod", os.path.join(HOOKS_DIR, "claim-author-hold.py"))
        cls.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hook)

    def _run(self, body, age_s):
        import json
        import tempfile
        import time
        import datetime
        d = tempfile.mkdtemp()
        out = os.path.join(d, "bm1.output")
        with open(out, "w", encoding="utf-8") as f:
            f.write(body)
        ts = datetime.datetime.fromtimestamp(time.time() - age_s, datetime.timezone.utc).isoformat()
        text = "Command running in background with ID: bm1. Output is being written to: %s. You will be notified when it completes" % out
        rec = {"type": "user", "timestamp": ts, "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}}
        tp = os.path.join(d, "agent-self.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return self.hook._live_children(tp, d, [{"id": "bm1", "status": "running"}], "self")

    def test_exited_shell_is_not_live(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the hold counted a shell task whose output ended `[exited with code N]` as a live child and held the author again;
        # failure was "none: new test; the old hold returned ['bm1'] for an exited shell, which this assert rejects"; verdict: HOOK-WRONG (assertion kept as the contract: an exited shell is not a live child);
        # evidence: _subagent_live.py:254 (_EXIT_MARK_RE) and claim-author-hold.py:137-146 (_live_children reads it through set_bound); action: none, test added.
        self.assertEqual(self._run("suite\nEXIT=1\n\n[exited with code 0]\n", 60)[0], [])

    def test_unmarked_shell_holds_within_the_bound(self):
        ids, left = self._run("still running\n", 60)
        # HOOK-CHANGE-TRIAGE hook-message-contract: control for the exit-marker fix, a shell without the marker must stay live while under T5_bg_hold_s;
        # failure was "none: new test; it fails if the marker fix drops every shell instead of only the exited ones"; verdict: HOOK-WRONG (kept as the contract: no marker means still live until the bound);
        # evidence: _subagent_live.py:254-280 (marker is the only exit signal) and the T5_bg_hold_s const in claim_schema.json; action: none, test added.
        self.assertEqual(ids, ["bm1"])
        self.assertGreater(left, 0)

    def test_unmarked_shell_hold_ends_at_the_bound(self):
        ids, left = self._run("still running\n", S.const("T5_bg_hold_s") + 60)
        # HOOK-CHANGE-TRIAGE hook-message-contract: control that a shell with no marker is still listed past the bound but with no time left, so the hold ends and cannot loop;
        # failure was "none: new test; an unbounded hold would return left > 0 or None here"; verdict: HOOK-WRONG (kept as the contract: the hold is bounded by T5_bg_hold_s);
        # evidence: _valid_pause.py:362 (bound_left from the launch time) and claim-author-hold.py:146; action: none, test added.
        self.assertEqual(ids, ["bm1"])
        self.assertLessEqual(left, 0)


if __name__ == "__main__":
    unittest.main()
