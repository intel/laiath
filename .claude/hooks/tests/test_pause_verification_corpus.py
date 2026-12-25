#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pause verification. Pins the stop-pause oracle and the hook gaps it exposed, with small fixtures taken from the transcripts:
  oracle: a main stop with open work is valid only with (a) a live background id, (b) no open work, (c) a user-only question with a d-id, (d) a user pause/opinion request.
  1. S5: "Tell me whether ..." and a question sentence followed by more text are prose questions; negatives stay free.
  2. nopause_state: a closing that names a dead agent id (completion notice seen) is held; a live id, a resumed id and a bare `task id` stay exempt.
  3. the stop hook and the compile check create no cwd-relative `.laiath` when CLAUDE_PROJECT_DIR is unset.
Run with: python3 .claude/hooks/tests/run_tests.py --file test_pause_verification_corpus.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "option_pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB  # noqa
from test_nopause_register_user_text import build, OPEN_P0, SID  # noqa

from _hookharness import HOOKS_DIR as HOOKS  # noqa: E402  (the snapshot harness path, never a freshly built one)
DEAD = "a1b2c3d4e5f60718"
LIVE = "a9988776655443322"

S5_BLOCK = [
    "Tell me whether to proceed with A or B.",
    "Please tell me whether you want it.",
    "Should I keep the old cap? Raising it is cheaper.",
    "Could you download the log? Then I can check.",
]
S5_FREE = [
    "I will tell me whether it works.",
    "Which test failed? It was foo.",
    "Which do you prefer? The first one is kept.",   # pinned free by test_midline_choice_s5
    'The reviewer asked "Which way do you want to go? Then the build." and I answered.',
    "Done. All tests pass.",
]


def notice(tid):
    return TB._entry("user", [{"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % tid}], 1)


def launch(tid):
    return TB._entry("user", [{"type": "tool_result", "tool_use_id": "t", "content": "Async agent launched successfully. agentId: %s (background)" % tid}], 1)


class PauseVerification(unittest.TestCase):
    def test_s5_prose_question(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: S5_REQUEST_RE gained the sentence-start "tell me whether" ask and _s5_qsent_hit flags a `?` sentence with a choice word that the line continues past;
        # failure was "two recorded closing texts passed S5 because the ask had no final `?`"; verdict: BOTH; evidence: s5_match now returns a hit for each S5_BLOCK line and none for S5_FREE; action: hook changed and test added.
        for t in S5_BLOCK:
            with self.subTest(block=t):
                self.assertTrue(LIB.s5_match(t))
        for t in S5_FREE:
            with self.subTest(free=t):
                self.assertFalse(LIB.s5_match(t))

    def _held(self, closing, entries):
        with tempfile.TemporaryDirectory() as d:
            build(d, task_rows=OPEN_P0)
            return LIB.nopause_state(closing, entries, d, SID) is not None

    def test_dead_id_closing_is_held(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: nopause_state ignores a named agent id that live_and_dead reports dead; live_and_dead marks an id dead on any completed notice;
        # failure was "the 11 closings that wait on a finished agent id passed the open-work check"; verdict: BOTH; evidence: held for the dead id, exempt for live, resumed, unknown and `task id`; action: hook changed and test added.
        wait = "Waiting for agent %s to report back."
        user = TB._entry("user", "continue", 0)
        self.assertTrue(self._held(wait % DEAD, [user, launch(DEAD), notice(DEAD)]))
        self.assertTrue(self._held(wait % DEAD, [user, notice(DEAD)]))                      # launch outside the tail
        self.assertFalse(self._held(wait % LIVE, [user, launch(LIVE)]))                     # live
        self.assertFalse(self._held(wait % DEAD, [user, launch(DEAD), notice(DEAD),
                                                  TB._entry("assistant", [{"type": "tool_use", "name": "SendMessage", "id": "x", "input": {"to": DEAD, "message": "go"}}], 2)]))  # resumed
        self.assertFalse(self._held("Waiting for agent a0000000000000ff.", [user]))        # unknown id: fail open
        self.assertFalse(self._held("Waiting on the task id.", [user, notice(DEAD)]))      # no named id

    def test_live_and_dead_notice_only(self):
        live, dead = LIB.live_and_dead([notice(DEAD)])
        self.assertIn(DEAD, dead)
        self.assertNotIn(DEAD, live)

    def test_no_cwd_relative_laiath(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: project_dir and hook-compile-check main() resolve the nearest ancestor holding `.laiath` when CLAUDE_PROJECT_DIR is unset;
        # failure was "a stray .claude/hooks/.laiath/ appeared when the hook ran with cwd .claude/hooks"; verdict: BOTH; evidence: after both hooks run from a subdirectory no `.laiath` exists there; action: hook changed and test added.
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            sub = os.path.join(root, ".claude", "scratch-cwd")
            os.makedirs(sub)
            env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
            for hook, payload in (("stop-gate.py", {"session_id": "s", "stop_hook_active": False, "last_assistant_message": "ok", "transcript_path": ""}),
                                  ("hook-compile-check.py", {})):
                subprocess.run([sys.executable, os.path.join(HOOKS, hook)], input=json.dumps(payload), text=True, cwd=sub, env=env, capture_output=True, timeout=60)
            self.assertFalse(os.path.exists(os.path.join(sub, ".laiath")), os.listdir(sub))

S5_PHRASING_BLOCK = [
    "Shall I proceed.", "Let me know whether to rename.", "Your call.", "Any preference on the name?", "Choose one of: A, B, C.",
    "Decision needed: A or B.", "Reply with A or B.", "Proceed with option B?", "A or B?",
    "No issues found. Please confirm the rename.",                      # the negation sits in another sentence
    "Pending owner decisions:\n- seat channel\n- kill switch",          # heading-only list
]
S5_PHRASING_FREE = [
    "Pending owner decisions:\n- none", "No confirmation needed from you.", "The tests pass. Let me know if you want more.",
    "Your call to make was recorded as d-x.", "Done. Next I will run the tests.",
]


class PhrasingFixtures(unittest.TestCase):
    def test_s5_phrasings_and_scoped_negation(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: S5_REQUEST_RE gained the decision-audit phrasings, the negation guard of a request reads only its own sentence, a heading-only pending list joins its first bullet;
        # failure was "each line below returned no S5 hit"; verdict: BOTH; evidence: s5_match is truthy for every S5_PHRASING_BLOCK line and falsy for every S5_PHRASING_FREE line; action: hook changed and test added.
        for t in S5_PHRASING_BLOCK:
            with self.subTest(block=t):
                self.assertTrue(LIB.s5_match(t))
        for t in S5_PHRASING_FREE:
            with self.subTest(free=t):
                self.assertFalse(LIB.s5_match(t))

    def test_hook_feedback_is_no_user_pause(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: analyze_stop reads user_pause from last_real_user_text, not last_user_text (stop-gate audit);
        # failure was "a Stop hook feedback line containing 'valid pause' became the last user entry and switched S8 off"; verdict: BOTH;
        # evidence: last_real_user_text is None for the feedback entry, so USER_PAUSE_RE has no text to match; action: hook changed and test added.
        fb = TB._entry("user", "Stop hook feedback: valid pause, stop here", 1)
        self.assertFalse(hasattr(LIB, "last_user_text"))                     # one last-user function
        self.assertIsNone(LIB.last_real_user_text([fb]))
        typed = TB._entry("user", "pause here please", 1)
        self.assertTrue(LIB.USER_PAUSE_RE.search(LIB.last_real_user_text([typed])))


def _an(tools, open_state=None, violations=(), s5_open=False):
    """A minimal `analyze_stop` result for `stop_decide`."""
    return {"blocks": [], "violations": list(violations), "last_uuid": None, "tool_inc": tools, "subret_inc": 0, "prose_n": 0,
            "prose_open": 0, "choices": 0, "announced": None, "open_state": open_state, "register_open": None,
            "transcript_ok": True, "features": [], "s5_open_work": s5_open}


def _state():
    st = LIB.empty_state()
    st["decisions"] = {"d-x": [None, "abcd1234", 1, None, None]}      # a recorded decision keeps S3b out of these cases
    return st


OPEN_ST = {"key": "k-open", "summary": "open entries X1 P0"}


class ReleaseFixtures(unittest.TestCase):
    """Stop-gate release policy cases."""

    def test_progress_rearm(self):
        st = _state()
        r1 = LIB.stop_decide(st, _an(1, OPEN_ST), False, False, [])
        self.assertEqual(r1["action"], "block")
        r2 = LIB.stop_decide(st, _an(1, OPEN_ST), False, True, [])          # one more tool call, same idle closing
        self.assertEqual(r2["action"], "block")
        r3 = LIB.stop_decide(st, _an(0, OPEN_ST), False, True, [])          # no tool call since the block
        self.assertEqual(r3["action"], "allow")
        self.assertTrue(r3.get("notice"))

    def test_user_question_narrowed(self):
        self.assertFalse(LIB._user_asks_question("Can you fix X."))
        self.assertTrue(LIB._user_asks_question("why did it fire?"))
        self.assertTrue(LIB._user_asks_question("status?"))
        self.assertFalse(LIB._user_asks_question("see https://example.com/a?b=1 and fix it"))
        self.assertFalse(LIB._user_asks_question("run this\n```\nwhat is x?\n```\nthen continue"))

    def test_label_and_bare_did_are_held(self):
        user = TB._entry("user", "continue", 0)
        self.assertTrue(self._held_closing("Waiting on t4 to finish.", [user]))
        self.assertTrue(self._held_closing("Recorded as d-pick-model.", [user]))
        self.assertFalse(self._held_closing("Waiting for agent %s to report back." % LIVE, [user, launch(LIVE)]))

    def _held_closing(self, closing, entries):
        with tempfile.TemporaryDirectory() as d:
            build(d, task_rows=OPEN_P0)
            return LIB.nopause_state(closing, entries, d, SID) is not None

    def test_s5_family_cap_rearms_on_progress(self):
        st = _state()
        def viol(i):
            return [{"code": "S5", "key": "q%d" % i, "sentence": "Should I?", "lineage": None, "tier": None, "errors": [], "why": "x"}]
        for i in range(LIB.STOP_SESSION_CAP):
            self.assertEqual(LIB.stop_decide(st, _an(1, violations=viol(i), s5_open=True), False, False, [])["action"], "block")
        self.assertEqual(LIB.stop_decide(st, _an(1, violations=viol(9), s5_open=True), False, False, [])["action"], "block")
        r = LIB.stop_decide(st, _an(0, violations=viol(10), s5_open=True), False, False, [])
        self.assertEqual(r["action"], "allow")
        self.assertTrue(r.get("notice"))

    def _run_hook(self, base, payload):
        env = {k: v for k, v in os.environ.items() if k not in ("LAIATH_HEADLESS_GOAL", "OPTION_PIPELINE_BYPASS")}
        env["CLAUDE_PROJECT_DIR"] = base
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
        return subprocess.run([sys.executable, os.path.join(HOOKS, "stop-gate.py")], input=json.dumps(payload), text=True,
                              env=env, capture_output=True, timeout=60)

    def test_invalid_state_quarantined_once(self):
        with tempfile.TemporaryDirectory() as base:
            root = LIB.pipeline_root(base)
            path = LIB.state_path(root, "sess-release")
            os.makedirs(os.path.dirname(path))
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            self._run_hook(base, {"session_id": "sess-release", "stop_hook_active": False, "last_assistant_message": "ok", "transcript_path": ""})
            self.assertTrue(os.path.isfile(path + ".bad"))
            self.assertFalse(os.path.exists(path))
            self._run_hook(base, {"session_id": "sess-release", "stop_hook_active": False, "last_assistant_message": "ok", "transcript_path": ""})
            self.assertEqual(LIB.read_state(root, "sess-release")[1], "ok")          # the next stop evaluated normally

    def test_no_task_untriaged_prompt_holds(self):
        row = {"v": 1, "op": "prompt", "pid": "P1-x", "ts": 5.0, "session": SID, "auto": False, "text": "continue"}
        with tempfile.TemporaryDirectory() as base:
            build(base, task_rows=None, session_rows=[row])
            os.remove(os.path.join(base, ".laiath", ".current-task"))
            self.assertIsNotNone(LIB.nopause_state("The fix is applied.", [TB._entry("user", "continue", 1)], base, SID))
        with tempfile.TemporaryDirectory() as base:
            build(base, task_rows=None, session_rows=None)
            os.remove(os.path.join(base, ".laiath", ".current-task"))
            self.assertIsNone(LIB.nopause_state("The fix is applied.", [TB._entry("user", "continue", 1)], base, SID))

    def test_open_state_block_names_rc22_and_checked(self):
        v = {"code": "S8", "key": "k1", "sentence": "open entries X1 P0", "kind": "open-state", "lineage": None, "tier": None, "errors": []}
        text = LIB.stop_reason(v)
        lines = text.split("\n")
        self.assertIn("RC22", text)
        self.assertIn("checked", text)
        self.assertTrue(lines[1].startswith("NEXT:"), lines[:2])

    def _events(self, base):
        p = LIB.events_path(LIB.pipeline_root(base))
        if not os.path.isfile(p):
            return []
        with open(p, encoding="utf-8") as fh:
            return [json.loads(l) for l in fh if l.strip()]

    def test_enforced_drops_expired_live(self):          # the T5 bound now applies to live_transcript
        self.assertTrue(LIB.RELEASE_ENFORCE["F12"])
        with tempfile.TemporaryDirectory() as base:
            es = [TB._entry("user", "continue", 0), launch(LIVE)]
            an = LIB.analyze_stop("Waiting for agent %s." % LIVE, es, None, LIB.pipeline_root(base), SID, base, state=LIB.empty_state())
            self.assertNotIn("F12", an.get("release_shadow") or [])
            self.assertNotIn(LIVE, an["live_transcript"])          # no launch in the tail counts as expired

    def test_shadow_event_no_block(self):
        self.assertFalse(LIB.RELEASE_ENFORCE["F15"])
        with tempfile.TemporaryDirectory() as base:
            r = self._run_hook(base, {"session_id": "sess-release", "hook_event_name": "SubagentStop", "agent_id": "a1b2c3d4e5f60718",
                                      "agent_type": "implement", "last_assistant_message": "Next I will run the tests.", "transcript_path": ""})
            self.assertNotIn('"decision"', r.stdout)
            self.assertIn("release-shadow:F15", [e.get("outcome") for e in self._events(base)])


VERIFIED_S5_BLOCK = [      # S5 prose offer: real asks stay blocked after the rhetorical-question exemption
    "Shall I proceed with the rename.",
    "Which option do you prefer?",
    "Can you paste the log? Then I can check.",
]
VERIFIED_S5_FREE = [       # a rhetorical question the line answers itself
    "Which gate applies here? The S8 gate: it fires on the closing line.",
    "Can you see the failure in log line 3? It is the empty ledger read.",
]
_VERIFIED_STATUS_LIST = (      # every item is a status statement
    "Still open:\n- HG-001, HG-009 and HG-010 are unfixed.\n- The P6 claim-audit fixes are held.\n\n"
    "I have no live agents or background tasks running.")
VERIFIED_S8_FREE = [       # status list, read-only/interpretive I'll, report-back contingency
    _VERIFIED_STATUS_LIST,
    "I'll treat its findings as read-only evidence.",                                                              
    "Subagent a1b2c3d4e5f60718 is running.\n\nI'll treat its findings as read-only evidence.",                     # with a live id
    "Done.\nIf the resume gets another 429, I'll tell you, since nothing more will run.",                           
    "Done.\nIf V19 can't, I'll tell you, because that is a scope question.",
]
VERIFIED_S8_BLOCK = [      # own announced step, open-work list, own step under a list item
    "I'll run the check next.",
    "Next I will run the tests.",
    "Open work:\n- P9 is still waiting on `plan-lite`'s WP2.\n- HG-013 needs the fix, deferred from last round.\n\nNo agent is running now.",
    "Still open:\n- HG-001 is unfixed, and I'll dispatch debug on it next.\n\nNo agent is running now.",
]


class VerifyRows(unittest.TestCase):
    """Verified stop-gate findings: fixtures are minimal texts, no transcript copies."""

    def test_s5_rows(self):
        for t in VERIFIED_S5_BLOCK:
            with self.subTest(block=t):
                self.assertTrue(LIB.s5_match(t))
        for t in VERIFIED_S5_FREE:
            with self.subTest(free=t):
                self.assertFalse(LIB.s5_match(t))

    def test_s8_rows(self):
        for t in VERIFIED_S8_FREE:
            with self.subTest(free=t):
                self.assertIsNone(LIB.announced_step(t))
        for t in VERIFIED_S8_BLOCK:
            with self.subTest(block=t):
                self.assertIsNotNone(LIB.announced_step(t))


if __name__ == "__main__":
    unittest.main()
