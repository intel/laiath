#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Author-hold block texts (G6, G7, ) and live background_tasks counting.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_text.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_text.py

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

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_schema as S  # noqa: E402

# HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: the stop line named the internal ceiling constant (C8) and a count the author cannot act on; no standard pins that wording.
WAIT_STOP = "STOP: ending the turn again is expected; the hook re-checks at each stop"
SESSION = "s1"
AGENT = "a1"
OWNER = f"{SESSION}:{AGENT}"
T0 = 1000.0


class _Facts:
    def __init__(self, files=None):
        self.files = files or {"out.md": T0 + 500}

    def exists(self, path):
        return path in self.files

    def newer_than(self, path, since):
        return path in self.files and self.files[path] > since


def _ret(claims=("c1",), disp=(), state="done", artifact="out.md"):
    doc = {"claims": list(claims), "claim-dispositions": list(disp), "status": {"state": state, "artifact": artifact}}
    return "Summary.\n\n```json\n" + json.dumps(doc) + "\n```\n"


def _row(seq, kind, cid, data, at=T0):
    return {"v": 2, "seq": seq, "at": at, "kind": kind, "claim_id": cid, "owner": OWNER, "data": data}


def _fail_rows(sev=2):
    return [
        _row(1, "declared", "c1", {"text": "claim one", "claim_kind": "other", "label": "c1"}, T0),
        _row(2, "dispatched", "c1", {"round": 1}, T0 + 1),
        _row(3, "verdict", "c1", {"round": 1, "revision": 1, "seat": "s0", "verdict": "REFUTE", "prompt_ok": True,
                                  "finding": {"scope": "core", "impact": "part", "cost": "S"}}, T0 + 2),
        _row(4, "verdict", "c1", {"round": 1, "revision": 1, "seat": "s1", "verdict": "REFUTE", "prompt_ok": True,
                                  "finding": {"scope": "core", "impact": "part", "cost": "S"}}, T0 + 3),
    ]


def _pending_rows(with_vote=True):
    rows = [
        _row(1, "declared", "c1", {"text": "claim one", "claim_kind": "other", "label": "c1"}, T0),
        _row(2, "dispatched", "c1", {"round": 1}, T0 + 1),
    ]
    if with_vote:
        rows.append(_row(3, "reviewer_launched", "c1", {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, T0 + 2))
    return rows


def _view(report="", **kw):
    v = {
        "agent_type": "debug",
        "agent_id": AGENT,
        "session_id": SESSION,
        "report": report,
        "fs": _Facts(),
        "background": False,
        "waited": False,
        "reconcile_now": False,
        "root": "/nonexistent",
        "subagents_dir": None,
    }
    v.update(kw)
    return v


class TestClaimAuthorText(unittest.TestCase):
    def test_author_wait_block_stop_line_not_contradictory(self):
        cases = (
            # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-open cause rewritten (round open, reviewer running);
            # failure was "'your dispatcher call for this round was made' not found in 'claim-author-hold: "; verdict: TEST-WRONG;
            # evidence: SID-009 M1; the WAIT_STOP line assertions below are kept; action: test edited.
            ("author-round-open", True, "an audit round of your own claim", {"claim_ids": ["c1"], "seconds_left": 1200}),
            ("author-waiting-own-round", True, "stop again and the hook waits for the round", {}),
            ("author-waiting-no-child", True, "launch the work you wait for before you stop", {}),
            ("author-round-idle", False, "send your second registration call (claim-audit-dispatcher, once)", {}),
        )
        for kind, is_wait, expected_phrase, kwargs in cases:
            with self.subTest(kind=kind):
                txt = A.block_text(kind, **kwargs)
                self.assertIn(expected_phrase, txt)
                self.assertNotIn("CLAUDE.md", txt)
                self.assertNotIn("AGENTS.md", txt)
                lines = txt.split("\n")
                if is_wait:
                    self.assertIn(WAIT_STOP, lines)
                    self.assertNotIn(S.HOOK_STOP_BLOCK, txt)
                else:
                    self.assertIn("STOP: " + S.HOOK_STOP_BLOCK, lines)
                    self.assertNotIn(WAIT_STOP, txt)

        # Verify through author_decision for the three wait kinds as well.
        open_res, _ = A.author_decision(_view(_ret(), waited=True), _pending_rows(True), F.fold(_pending_rows(True), T0 + 100), T0 + 100)
        self.assertEqual(open_res["kind"], "author-round-open")
        self.assertIn(WAIT_STOP, open_res["reason"])
        self.assertNotIn(S.HOOK_STOP_BLOCK, open_res["reason"])

        wait_round_res, _ = A.author_decision(_view(_ret(state="waiting", artifact="")), _pending_rows(True), F.fold(_pending_rows(True), T0 + 50), T0 + 50)
        self.assertEqual(wait_round_res["kind"], "author-waiting-own-round")
        self.assertIn(WAIT_STOP, wait_round_res["reason"])

        fail_rows = _fail_rows()
        f_fail = F.fold(fail_rows, T0 + 50)
        disp = [{"claim_id": "c1", "finding_id": fid, "action": "corrected", "ref": "out.md"} for fid in f_fail.finding_ids("c1")[1]]
        no_child_res, _ = A.author_decision(_view(_ret(disp=disp, state="waiting", artifact="")), fail_rows, f_fail, T0 + 50)
        self.assertEqual(no_child_res["kind"], "author-waiting-no-child")
        self.assertIn(WAIT_STOP, no_child_res["reason"])

    def test_completed_background_not_a_child(self):
        """Covers the payload (`background_tasks`) path only: non_audit_child still counts non-audit `child_launched` ledger rows."""
        mod = load_hook("claim-author-hold.py")
        with tempfile.TemporaryDirectory() as root:
            tp = os.path.join(root, "agent-a1.jsonl")
            with open(tp, "w", encoding="utf-8") as fh:
                fh.write("")
            base_payload = {"session_id": SESSION, "agent_type": "debug", "agent_id": AGENT, "cwd": root, "agent_transcript_path": tp}
            for bg, want in (
                ([{"id": "b1", "status": "completed"}], False),
                ([{"id": "b1", "status": "failed"}], False),
                ([{"id": "b1", "status": "stopped"}], False),
                ([{"id": "b1", "status": ""}], False),
                ([{"id": "b1", "status": "running"}], True),
                ([{"id": "b1"}], True),
                ([{"id": "b1", "status": None}], True),
                ([1, 2], True),
                (["x"], True),
                ([{"id": "b1", "status": "completed"}, {"id": "b2", "status": "running"}], True),
            ):
                with self.subTest(bg=bg):
                    view = mod.build_view({**base_payload, "background_tasks": bg}, root)
                    self.assertIs(view["background"], want)
                    self.assertIs(A.entry_live(bg[0]) if len(bg) == 1 else any(A.entry_live(x) for x in bg), want)

        fail_rows = _fail_rows()
        f_fail = F.fold(fail_rows, T0 + 50)
        disp = [{"claim_id": "c1", "finding_id": fid, "action": "corrected", "ref": "out.md"} for fid in f_fail.finding_ids("c1")[1]]
        completed_bg = [{"id": "b1", "status": "completed"}]
        self.assertFalse(A.non_audit_child(fail_rows, OWNER, {"background_tasks": completed_bg}))
        res, _ = A.author_decision(
            _view(_ret(disp=disp, state="waiting", artifact=""), background_tasks=completed_bg),
            fail_rows,
            f_fail,
            T0 + 50,
        )
        self.assertEqual((res["decision"], res.get("kind")), ("block", "author-waiting-no-child"))

        # Ledger child_launched row (non-audit) still counts even when payload background_tasks are completed.
        with_launch = fail_rows + [_row(5, "child_launched", None, {"tool": "Agent", "child_type": "implement"}, T0 + 10)]
        self.assertTrue(A.non_audit_child(with_launch, OWNER, {"background_tasks": completed_bg}))

    def test_grammar_text_offers_waiting(self):
        txt = A.block_text("author-grammar")
        self.assertIn("status", txt)
        # HOOK-CHANGE-TRIAGE 2026-11-29 author-grammar: claim_schema.json author-grammar fix drops the EMPTY-reply clause;
        # failure was "'EMPTY reply' not found in 'claim-author-hold: blocked (author-grammar) -"; verdict: TEST-WRONG;
        # evidence: .claude/hooks/_claim_author.py:782-815 (live child and pending round return before the grammar judge, so an empty reply never fits it); action: test edited.
        self.assertNotIn("EMPTY reply", txt)       # the grammar block is sent only when nothing runs: it never asks for an empty reply
        self.assertNotIn("status waiting", txt)
        self.assertIn("done", txt)
        self.assertIn("blocked", txt)
        fail_rows = _fail_rows()
        res, _ = A.author_decision(_view("no json block"), fail_rows, F.fold(fail_rows, T0 + 50), T0 + 50)
        self.assertEqual(res["kind"], "author-grammar")
        # HOOK-CHANGE-TRIAGE 2026-11-29 author-grammar: same change as above, the rendered reason (not only the schema text) drops the EMPTY-reply clause;
        # failure was "'EMPTY reply' not found in 'claim-author-hold: blocked (author-grammar) -"; verdict: TEST-WRONG;
        # evidence: .claude/hooks/_claim_author.py:782-815; action: test edited.
        self.assertNotIn("EMPTY reply", res["reason"])
        for line in res["reason"].split("\n"):
            self.assertLessEqual(len(line.encode("utf-8")), S.HOOK_LINE_MAX_BYTES)
        self.assertLessEqual(len(res["reason"].encode("utf-8")), S.HOOK_FIRST_MAX_BYTES)

    def test_outstanding_text_no_dispatch_after_launch(self):
        default_txt = A.block_text("author-outstanding-claims")
        self.assertIn("EMPTY reply", default_txt)
        self.assertIn("amend it", default_txt)

        fail_rows = _fail_rows()
        no_launch_res, _ = A.author_decision(_view(_ret()), fail_rows, F.fold(fail_rows, T0 + 50), T0 + 50)
        self.assertEqual(no_launch_res["kind"], "author-outstanding-claims")
        self.assertIn("EMPTY reply", no_launch_res["reason"])

        with_non_audit = fail_rows + [_row(5, "child_launched", None, {"tool": "Agent", "child_type": "implement"}, T0 + 10)]
        launched_res, _ = A.author_decision(_view(_ret()), with_non_audit, F.fold(with_non_audit, T0 + 50), T0 + 50)
        self.assertEqual(launched_res["kind"], "author-outstanding-claims")
        self.assertIn("dispatched: end your turn with an EMPTY reply: no text or one word, no report, no poll; the completion wakes you", launched_res["reason"])
        self.assertNotIn("dispatch it", launched_res["reason"])

        # Audit-only child launch does not switch to the non-audit-child variant.
        with_audit = fail_rows + [_row(5, "child_launched", None, {"tool": "Agent", "child_type": "claim-audit-dispatcher"}, T0 + 10)]
        audit_res, _ = A.author_decision(_view(_ret()), with_audit, F.fold(with_audit, T0 + 50), T0 + 50)
        self.assertEqual(audit_res["kind"], "author-outstanding-claims")
        self.assertEqual(audit_res["reason"], default_txt)

    def test_outstanding_text_names_no_non_audit_child_without_a_launch_row(self):
        """An unrecognized live `background_tasks` entry (view `background` true: it may be the author's own audit dispatcher, as the comment at
        `_decide` says) with only audit launches in the ledger must not get the text that says a non-audit child was dispatched."""
        # HOOK-CHANGE-TRIAGE 2026-11-29 child-launch-text: _claim_author.py names a non-audit child only from a non-audit child_launched row;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .laiath/telemetry/events.ndjson claim.child_launched seq 44,70,88 (only claim-audit-dispatcher) then hold_block seq 86 author-outstanding-claims; action: hook fixed.
        default_txt = A.block_text("author-outstanding-claims")
        with_audit = _fail_rows() + [_row(5, "child_launched", None, {"tool": "Agent", "child_type": "claim-audit-dispatcher"}, T0 + 10)]
        res, _ = A.author_decision(_view(_ret(), background=True), with_audit, F.fold(with_audit, T0 + 50), T0 + 50)
        self.assertEqual(res["kind"], "author-outstanding-claims")
        self.assertEqual(res["reason"], default_txt)
        self.assertNotIn("non-audit child", res["reason"])
        # the same view with no launch row at all: the same default text
        bare = _fail_rows()
        res, _ = A.author_decision(_view(_ret(), background=True), bare, F.fold(bare, T0 + 50), T0 + 50)
        self.assertEqual(res["reason"], default_txt)
        # positive control: a non-audit launch row still selects the launched text, with or without the background flag
        with_non_audit = _fail_rows() + [_row(5, "child_launched", None, {"tool": "Agent", "child_type": "implement"}, T0 + 10)]
        for bg in (False, True):
            res, _ = A.author_decision(_view(_ret(), background=bg), with_non_audit, F.fold(with_non_audit, T0 + 50), T0 + 50)
            self.assertIn("a non-audit child of yours was already dispatched", res["reason"])
        # HOOK-CHANGE-TRIAGE 2026-11-29 child-launch-text: same change as the mark at the top of this test, covering the assertions around this line;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .laiath/telemetry/events.ndjson claim.child_launched seq 44,70,88 (only claim-audit-dispatcher) then hold_block seq 86 author-outstanding-claims; action: hook fixed.
        # the launch predicate itself
        self.assertFalse(A.non_audit_launched(with_audit, OWNER))
        self.assertTrue(A.non_audit_launched(with_non_audit, OWNER))
        self.assertTrue(A.non_audit_child(with_audit, OWNER, {"background": True}))        # unchanged: the decision predicates still count the entry


if __name__ == "__main__":
    unittest.main(verbosity=2)
