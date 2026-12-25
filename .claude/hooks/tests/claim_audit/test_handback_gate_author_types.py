#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Early hand-back re-test and lock-free non-author / pending-handback fixes of `claim-handback-gate.py`.

Non-author callers (claim-reviewer seat, main) never take the ledger lock (eliminating seat hand-back lock-timeout errors).
Pending deny text answers the platform's handback-send-enforce reminder.
A hand-back with an open round and no ceiling denies; after the verdict, or at the ceiling, it is allowed.

Run with: python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_handback_gate_author_types.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import unittest

try:
    import fcntl
except ImportError:  # Windows: msvcrt byte-range lock stands in for flock
    fcntl = None
    import msvcrt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from test_claim_handback_gate_hook import HookCase, L  # noqa: E402
import test_claim_author_hold_hook as HOLD  # noqa: E402
import _claim_schema as S  # noqa: E402

AUTHOR_TYPES = list(S.schema()["author_agents"])      # read from the schema, so a type added to the list is covered with no edit here


class LockHeld(HookCase):
    def hold(self):
        fd = os.open(os.path.join(L.ledger_dir(self.root), "s1.lock"), os.O_CREAT | os.O_RDWR)
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        self.addCleanup(os.close, fd)

    def test_hg017_seat_and_main_handbacks_take_no_lock_and_log_no_error(self):
        self.pending()
        self.hold()
        for name, p in (("seat", self.payload(agent_type="claim-reviewer", agent_id="r1")),
                        ("main", {k: v for k, v in self.payload().items() if k not in ("agent_type", "agent_id")})):
            with self.subTest(name):
                t = time.time()
                out = self.run_hook(p)
                self.assertLess(time.time() - t, 2.5)       # the lock wait is 3 s: an early return does not wait
                self.assertEqual(out, "")
        self.assertEqual(self.errors(), [])

    def test_hg017_author_under_a_held_lock_still_fails_open_with_an_error_row(self):
        self.pending()
        self.hold()
        self.only_hook_error_output(self.run_hook(self.payload()))
        self.assertGreaterEqual(len(self.errors()), 1)


class EarlyHandback(HookCase):
    def registered(self, cid="c1"):
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid})

    def gaps(self, what):
        return [r for r in self.rows() if r["kind"] == "hook_gap" and r["data"].get("kind") == "handback_gate_ceiling" and r["data"].get("what") == what]

    def test_open_round_no_ceiling_denies_then_ceiling_releases_with_a_gap_row(self):
        self.registered()                                     # a claim with no seated round is charged against C10
        for _ in range(2):                                    # C10_handback_denies = 2
            self.assert_deny(self.run_hook(self.payload()))
        self.assertEqual(self.kinds().count("handback_denied"), 2)
        self.assertEqual(self.run_hook(self.payload()), "")   # ceiling: allowed, unverified by design
        self.assertEqual(len(self.gaps("deny_cap")), 1)

    def test_seated_pending_round_is_not_released_at_the_c10_count(self):
        self.pending()
        for _ in range(S.const("C8_author_hold_ceiling")):    # past C10 (2): still denied; only the C8 valve releases
            self.assert_deny(self.run_hook(self.payload()))
        self.assertEqual(self.gaps("deny_cap"), [])
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertEqual(len(self.gaps("valve")), 1)

    def test_handback_after_the_verdict_is_allowed_and_writes_no_deny(self):
        self.passed()
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertEqual(self.kinds().count("handback_denied"), 0)

    def test_hg197_pending_deny_text_answers_the_platform_reminder(self):
        self.pending()
        t = self.assert_deny(self.run_hook(self.payload()))
        self.assertIn("report not delivered", t)           # the platform reminder (handback-send-enforce) is answered by name of its text
        self.assertIn("End the turn", t)


class UpwardSendMessage(HookCase):
    """The platform's handback-send-enforce path is an upward SendMessage; it is judged by the same decision as a hand-back."""

    def chain(self, parent=None):
        """A transcript path whose `subagents/` folder holds the meta of agent a1 (a depth-1 child of main, or a child of `parent`) and of its own child b1."""
        sdir = os.path.join(self.root, "sess", "subagents")
        os.makedirs(sdir)
        meta = {"agentType": "plan", "spawnDepth": 1} if parent is None else {"agentType": "plan", "parentAgentId": parent}
        with open(os.path.join(sdir, "agent-a1.meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f)
        with open(os.path.join(sdir, "agent-b1.meta.json"), "w", encoding="utf-8") as f:
            json.dump({"agentType": "research", "parentAgentId": "a1"}, f)
        return os.path.join(self.root, "sess.jsonl")

    def send(self, to, tp):
        return self.payload(tool_name="SendMessage", transcript_path=tp, tool_input={"to": to, "message": "done"})

    # HOOK-CHANGE-TRIAGE handback-send-kind: the SendMessage deny carries its own kind and a "Message refused" text; failure was "denied (upward_message_open) != denied (handback_open)"; verdict: TEST-WRONG; evidence: WP-S5-S changed the upward-send deny deliberately (hand-back keeps handback_open).
    def test_upward_send_to_main_is_denied_with_its_own_kind(self):
        self.pending()
        tp = self.chain()
        t_send = self.assert_deny(self.run_hook(self.send("main", tp)))
        self.assertTrue(t_send.startswith("claim-handback-gate: denied (upward_message_open) "), t_send)
        t_hb = self.assert_deny(self.run_hook(self.payload()))
        self.assertTrue(t_hb.startswith("claim-handback-gate: denied (handback_open) "), t_hb)

    def test_downward_send_to_own_child_is_never_denied(self):
        self.pending()
        tp = self.chain()
        self.assertEqual(self.run_hook(self.send("b1", tp)), "")
        self.assertEqual(self.kinds().count("handback_denied"), 0)

    def test_upward_send_with_no_open_claim_is_allowed(self):
        self.passed()
        self.assertEqual(self.run_hook(self.send("main", self.chain())), "")

    def test_settings_matcher_covers_send_message(self):
        with open(os.path.join(os.path.dirname(HERE), "..", "..", "settings.json"), encoding="utf-8") as f:
            st = json.load(f)
        ms = [g["matcher"] for g in st["hooks"]["PreToolUse"]
              if any("claim-handback-gate.py" in " ".join(h.get("args", [])) for h in g["hooks"])]
        self.assertEqual([sorted(m.split("|")) for m in ms], [["SendMessage", "SubagentHandback"]])


class EveryAuthorType(HookCase):
    """claim-handback-gate blocks each `author_agents` type while its own round is open (one owner and one claim id per type)."""

    def open_round(self, i):
        cid, owner = f"c{i}", f"s1:a{i}"
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid}, owner=owner)
        self.add("dispatched", cid, self.t0 + 1, {"round": 1}, owner=owner)
        self.add("reviewer_launched", cid, self.t0 + 1, {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, owner=owner)

    def test_the_nine_known_author_types_are_in_the_schema(self):
        self.assertEqual(sorted(AUTHOR_TYPES), sorted(["red-team", "check", "kernel-design-impl", "plan", "debug", "kernel-perf-optimization",
                                                       "profiling", "scope", "research"]))

    def test_every_author_type_is_denied_while_its_own_round_is_open(self):
        for i, t in enumerate(AUTHOR_TYPES):
            with self.subTest(t):
                self.open_round(i)
                p = self.payload(agent_type=t, agent_id=f"a{i}")
                reason = self.assert_deny(self.run_hook(p))
                self.assertIn(f"c{i}", reason)
        self.assertEqual(self.kinds().count("handback_denied"), len(AUTHOR_TYPES))
        self.assertEqual(self.errors(), [])

    def test_every_author_type_is_allowed_with_no_open_round_of_its_own(self):
        # HOOK-CHANGE-TRIAGE: was allow with zero claims; verdict: TEST-WRONG, evidence: _claim_author.py _handback_decision (a zero-claim hand-back is denied, why no-claim).
        # Each type now owns a closed (PASS) claim of its own, so the original intent holds: another owner's open round never blocks these callers.
        self.open_round(99)
        for i, t in enumerate(AUTHOR_TYPES):
            owner, cid = f"s1:a{i}", f"c{i}"
            self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid}, owner=owner)
            self.add("dispatched", cid, self.t0 + 1, {"round": 1}, owner=owner)
            self.add("reviewer_launched", cid, self.t0 + 1, {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, owner=owner)
            for k in range(2):
                self.add("verdict", cid, self.t0 + 2 + k, {"round": 1, "revision": 1, "seat": f"s{k}", "verdict": "CONFIRM", "prompt_ok": True}, owner=owner)
        for i, t in enumerate(AUTHOR_TYPES):
            with self.subTest(t):
                self.assertEqual(self.run_hook(self.payload(agent_type=t, agent_id=f"a{i}")), "")


class HoldEveryAuthorType(HOLD.HookCase):
    """claim-author-hold blocks each `author_agents` type at stop while its own claim is open (a failed round, no return)."""

    def test_every_author_type_is_held_at_stop(self):
        for i, t in enumerate(AUTHOR_TYPES):
            with self.subTest(t):
                cid, owner = f"c{i}", f"s1:a{i}"
                self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid}, owner=owner)
                self.add("dispatched", cid, self.t0 + 1, {"round": 1}, owner=owner)
                self.add("reviewer_launched", cid, self.t0 + 1, {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, owner=owner)
                for k in range(2):
                    self.add("verdict", cid, self.t0 + 2 + k, {"round": 1, "revision": 1, "seat": f"s{k}", "verdict": "REFUTE", "prompt_ok": True,
                                                              "finding": HOLD.FINDING}, owner=owner)
                tp = self.transcript("no return", agent=f"a{i}")
                out = self.run_hook(self.payload(agent_type=t, agent_id=f"a{i}", agent_transcript_path=tp))
                self.assertEqual(self.block_of(out), HOLD.A.block_text("author-grammar"))


if __name__ == "__main__":
    unittest.main()
