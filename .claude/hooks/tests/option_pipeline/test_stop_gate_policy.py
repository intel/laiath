#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Stop-gate policy tests.

  session_cap_per_family  the session cap of the stop checks counts per violation family (S5, S3b, V3, V4); S8 stays uncapped
  user_only_keyword  a user-only keyword alone no longer frees a pending-decision line; a cited d- id does
  wait_note  advisory note after WAIT_NOTE_THRESHOLD consecutive wait closings on one live id (never a block)
  wait_exemption  a wait closing needs a live id bound in its paragraph; dead, unknown or absent ids keep the S8 block

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_stop_gate_policy.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_gate_policy.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import datetime
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (TESTS_DIR, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa: E402


def _viol(code, key):
    return {"code": code, "key": key, "lineage": None, "tier": None, "errors": []}


def _an(*viols):
    """The smallest analysis `stop_decide` reads when the transcript is not read (`transcript_ok` false)."""
    return {"transcript_ok": False, "blocks": [], "violations": list(viols), "features": [], "prose_n": 0}


def _decide(state, *viols, active=False):
    return LIB.stop_decide(state, _an(*viols), True, active, [])


class CapPerFamily(unittest.TestCase):
    def test_session_cap_per_family_other_family_budget_does_not_release(self):
        st = LIB.empty_state()
        for n in range(LIB.STOP_SESSION_CAP):
            r = _decide(st, _viol("S5", "s5-%d" % n))
            self.assertEqual(r["action"], "block", n)
        self.assertEqual(st["session"]["family_blocks"], {"S5": LIB.STOP_SESSION_CAP})
        # the S5 family is exhausted: a new S5 item is released by the cap ...
        r = _decide(st, _viol("S5", "s5-new"))
        self.assertEqual((r["action"], r["released_by"]), ("allow", "cap"))
        # ... but a V3 candidate (another family) is still blocked once, and the family is counted
        r = _decide(st, _viol("V3", "v3-a"))
        self.assertEqual((r["action"], r["violation"]["code"]), ("block", "V3"))
        self.assertEqual(st["session"]["family_blocks"]["V3"], 1)
        self.assertEqual(st["session"]["stop_blocks"], LIB.STOP_SESSION_CAP + 1)

    def test_session_cap_per_family_family_reaches_cap_on_its_own_blocks(self):
        st = LIB.empty_state()
        for n in range(LIB.STOP_SESSION_CAP):
            self.assertEqual(_decide(st, _viol("V4", "v4-%d" % n))["action"], "block")
        r = _decide(st, _viol("V4", "v4-x"))
        self.assertEqual((r["action"], r["released_by"]), ("allow", "cap"))

    def test_session_cap_per_family_chain_flag_still_releases_the_retry(self):
        st = LIB.empty_state()
        self.assertEqual(_decide(st, _viol("V3", "v3-a"))["action"], "block")
        r = _decide(st, _viol("V3", "v3-b"), active=True)       # same chain: stop_hook_active keeps chain_blocked
        self.assertEqual((r["action"], r["released_by"]), ("allow", "chain"))

    def test_session_cap_per_family_s8_stays_uncapped_and_counted_apart(self):
        st = LIB.empty_state()
        n_blocks = LIB.STOP_SESSION_CAP + 3
        for n in range(n_blocks):
            r = _decide(st, _viol("S8", "s8-%d" % n))
            self.assertEqual(r["action"], "block", n)
        self.assertEqual(st["session"]["s8_stop_blocks"], n_blocks)
        self.assertEqual(st["session"]["stop_blocks"], 0)
        self.assertNotIn("S8", st["session"]["family_blocks"])

    def test_session_cap_per_family_old_state_without_family_blocks_validates_and_migrates(self):
        st = LIB.empty_state()
        del st["session"]["family_blocks"]
        LIB.normalise_state(st)
        self.assertEqual(st["session"]["family_blocks"], {})
        self.assertEqual(LIB.validate_state(st), (True, ""))
        st["session"]["family_blocks"] = {"S5": "x"}
        self.assertFalse(LIB.validate_state(st)[0])

    def test_session_cap_per_family_deny_text_says_per_family(self):
        text = LIB.stop_reason(_viol("V3", "v3-a"))
        self.assertIn("per session for this check family", text)


class RequireDId(unittest.TestCase):
    def test_user_only_keyword_keyword_only_pending_line_is_caught(self):
        for t in ("Pending owner decision: the token for the box.",
                  "Pending owner decision: the sudo password for the install.",
                  "Open technical question: authorization to push the branch."):
            with self.subTest(text=t):
                self.assertTrue(LIB._s5_pending_hit(t), t)
                self.assertIsNotNone(LIB.s5_match(t), t)
        self.assertIsNotNone(LIB.s5_match("May I use the token?"))

    def test_user_only_keyword_line_with_d_id_stays_free(self):
        for t in ("Pending owner decision: the token for the box (d-box-token).",
                  "Open technical question: authorization to push the branch (d-push-branch).",
                  "Pending decisions: the credential for the box (d-box-cred)."):
            with self.subTest(text=t):
                self.assertFalse(LIB._s5_pending_hit(t), t)
                self.assertIsNone(LIB.s5_match(t), t)

    def test_user_only_keyword_negation_menu_and_if_you_want_unaffected(self):
        self.assertFalse(LIB._s5_pending_hit("Pending owner decisions: none."))
        self.assertFalse(LIB._s5_pending_hit("Open design questions: handled."))
        menu = "Options considered:\n- Say if you want A\n- Say if you want B"
        self.assertEqual(LIB._s5_prose_candidates(menu), [])
        self.assertIsNone(LIB.s5_match("If you want more detail, ask."))


class _HookBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.hr = HookRunner(self.tmp.name)
        self.n = 0

    @staticmethod
    def _now():
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def _stamp(self, entries):
        for e in entries:
            e["timestamp"] = self._now()
        return entries

    def _launch(self, agent_id):
        return [
            TB._entry("user", "start work", 1),
            TB._entry("assistant", [{"type": "tool_use", "id": "tu-%s" % agent_id, "name": "Agent",
                                     "input": {"subagent_type": "check", "prompt": "check it", "run_in_background": True}}], 2),
            TB._entry("user", [{"type": "tool_result", "tool_use_id": "tu-%s" % agent_id,
                                "content": [{"type": "text", "text": "Async agent launched successfully.\nagentId: %s\noutput_file: .laiath/tmp/x" % agent_id}]}], 3),
        ]

    def _stop(self, text, entries, bg=None, sid="sess-policy"):
        """One interactive Stop; the transcript is written fresh so its size differs per call (the pause cap caches by size)."""
        tr = self.hr.transcript(self._stamp(entries))
        payload = {"hook_event_name": "Stop", "session_id": sid, "transcript_path": tr,
                   "stop_hook_active": False, "last_assistant_message": text}
        if bg is not None:
            payload["background_tasks"] = bg
        return self.hr.run(payload, headless=False)

    def _wait_stop(self, agent_id, bg=True, sid="sess-policy"):
        self.n += 1
        text = "Waiting on %s; I will inspect its output when it finishes." % agent_id
        entries = self._launch(agent_id) + [TB._entry("assistant", [{"type": "text", "text": "progress " * self.n}], 4 + i)
                                            for i in range(self.n)]
        entries.append(TB._entry("assistant", [{"type": "text", "text": text}], 50))
        return self._stop(text, entries, bg=[{"id": agent_id, "status": "running"}] if bg else None, sid=sid)

    def _s8_events(self):
        evs = [e for e in self.hr.events() if e.get("stage") == "S8"]
        for e in evs:
            self.assertEqual(LIB.check_event(e), [], e)
        return evs


class WaitNote(_HookBase):
    def test_wait_note_note_wait_counts_per_id_and_notes_once(self):
        st = LIB.empty_state()
        for n in range(1, LIB.WAIT_NOTE_THRESHOLD):
            self.assertEqual(LIB.note_wait(st, ["ag-1"]), [], n)
        self.assertEqual(LIB.note_wait(st, ["ag-1"]), ["ag-1"])          # the threshold-th closing
        self.assertEqual(LIB.note_wait(st, ["ag-1"]), [])                # once per id
        self.assertEqual(LIB.validate_state(st), (True, ""))

    def test_wait_note_five_closings_give_no_note_and_a_non_wait_resets(self):
        st = LIB.empty_state()
        for _ in range(LIB.WAIT_NOTE_THRESHOLD - 1):
            self.assertEqual(LIB.note_wait(st, ["ag-1"]), [])
        self.assertEqual(LIB.note_wait(st, []), [])                      # not a live wait: every count resets
        self.assertEqual(st["wait_counts"], {})
        for _ in range(LIB.WAIT_NOTE_THRESHOLD - 1):
            self.assertEqual(LIB.note_wait(st, ["ag-1"]), [])            # starts over: still below the threshold
        self.assertEqual(LIB.note_wait(st, ["ag-1"]), ["ag-1"])

    def test_wait_note_counts_are_per_id(self):
        st = LIB.empty_state()
        for _ in range(LIB.WAIT_NOTE_THRESHOLD - 1):
            LIB.note_wait(st, ["ag-1"])
        self.assertEqual(LIB.note_wait(st, ["ag-2"]), [])                # a different id starts at 1 and drops the old count
        self.assertEqual(st["wait_counts"], {"ag-2": 1})

    def test_wait_note_sixth_hook_closing_notes_and_still_allows_the_stop(self):
        for k in range(1, LIB.WAIT_NOTE_THRESHOLD):
            rc, out, _ = self._wait_stop("ag-w1")
            self.assertEqual((rc, out), (0, None), k)                    # no note, no block below the threshold
        rc, out, _ = self._wait_stop("ag-w1")
        self.assertEqual(rc, 0)
        self.assertIsNotNone(out)
        self.assertNotIn("decision", out)                                # advisory only: the stop is allowed
        self.assertIn("ag-w1", out["systemMessage"])
        self.assertIn("without a completion", out["systemMessage"])
        self.assertEqual(self._s8_events(), [])
        rc, out, _ = self._wait_stop("ag-w1")                            # once per id
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self.hr.state("sess-policy")["wait_noted"], ["ag-w1"])

    def test_wait_note_non_wait_closing_resets_the_hook_count(self):
        for _ in range(3):
            self._wait_stop("ag-w1")
        self.assertEqual(self.hr.state("sess-policy")["wait_counts"], {"ag-w1": 3})
        text = "Done. All checks pass."
        rc, out, _ = self._stop(text, self._launch("ag-w1") + [TB._entry("assistant", [{"type": "text", "text": text}], 60)],
                                bg=[{"id": "ag-w1", "status": "running"}])
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self.hr.state("sess-policy")["wait_counts"], {})


class VerifyClosed(_HookBase):
    """The wait-closing exemption needs a live id bound in the closing paragraph (code already does; regression only)."""

    def _assert_s8_block(self, rc, out):
        self.assertEqual(rc, 0)
        self.assertEqual((out or {}).get("decision"), "block")
        s8 = self._s8_events()
        self.assertEqual((s8[0]["action"], s8[0]["outcome"]), ("block", "announced-step"))

    def test_wait_exemption_dead_id_stays_blocked(self):
        text = "Waiting on ag-dead; I will inspect its output when it finishes."
        entries = self._launch("ag-dead")
        done = TB._entry("user", "<task-notification>\n<task-id>ag-dead</task-id>\n<status>completed</status>\n"
                                 "<result>done</result>\n</task-notification>", 5)
        done["origin"] = {"kind": "task-notification"}
        entries += [done, TB._entry("assistant", [{"type": "text", "text": text}], 6)]
        self._assert_s8_block(*self._stop(text, entries, bg=[{"id": "ag-dead", "status": "completed"}])[:2])

    def test_wait_exemption_unknown_id_stays_blocked(self):
        text = "Waiting on ag-ghost; I will inspect its output when it finishes."
        entries = [TB._entry("user", "go", 1), TB._entry("assistant", [{"type": "text", "text": text}], 2)]
        self._assert_s8_block(*self._stop(text, entries, bg=[])[:2])

    def test_wait_exemption_no_id_at_all_stays_blocked(self):
        text = "I will wait for the result and then report."
        entries = [TB._entry("user", "go", 1), TB._entry("assistant", [{"type": "text", "text": text}], 2)]
        self._assert_s8_block(*self._stop(text, entries, bg=[])[:2])

    def test_wait_exemption_live_id_in_the_closing_paragraph_is_a_pause(self):
        rc, out, _ = self._wait_stop("ag-live")
        self.assertEqual((rc, out), (0, None))
        self.assertEqual(self._s8_events(), [])


if __name__ == "__main__":
    unittest.main()
