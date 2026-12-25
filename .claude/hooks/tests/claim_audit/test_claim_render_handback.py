#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Per-owner hand-back claim rendering (`_claim_render.handback_lines`): header, per-state markers,
<= 3 lines per claim, zero-claim handling, release lines, non-PASS-first ordering, and per-channel caps.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_render_handback.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_render_handback.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import inspect
import os
import re
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _claim_fold as F  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

OWNER = "s1:a1"
FIND_BLK = {"scope": "core", "impact": "part", "cost": "S", "detail": "missing guard on null branch"}
FIND_NONBLK = {"scope": "wording", "impact": "doc", "cost": "S", "detail": "typo in summary wording"}


class _Ledger:
    def __init__(self, start=1000):
        self.rows = []
        self.t = start

    def add(self, _kind, cid=None, owner=OWNER, dt=1, **data):
        self.t += dt
        self.rows.append({
            "seq": len(self.rows) + 1,
            "at": self.t,
            "kind": _kind,
            "claim_id": cid,
            "owner": owner,
            "data": data,
        })
        return self

    def declare(self, cid, label=None, text="claim text", evidence=None, critical=False,
                irrev=False, downstream=None, **extra):
        data = {
            "claim_kind": "other",
            "label": label or f"lbl-{cid}",
            "text": text,
            "evidence": evidence if evidence is not None else ["docs/a.md:10"],
            "critical": critical,
            "irrev": irrev,
            "downstream": downstream,
        }
        data.update(extra)
        return self.add("declared", cid, **data)

    def dispatch(self, cid, rnd=1):
        return self.add("dispatched", cid, round=rnd)

    def launch(self, cid, rnd=1, rev=1, vote=True):
        return self.add("reviewer_launched", cid, owner="s1:d1", round=rnd, revision=rev,
                        launcher="claim-audit-dispatcher", vote=vote)

    def verdict(self, cid, seat, v, rnd=1, rev=1, reason="checked", finding=None):
        data = {"round": rnd, "revision": rev, "seat": seat, "verdict": v,
                "prompt_ok": True, "reason": reason}
        if finding is not None:
            data["finding"] = finding
        return self.add("verdict", cid, owner="s1:d1", **data)

    def pass_claim(self, cid, label=None, text="verified claim", evidence=None, reason="verified in file"):
        self.declare(cid, label=label, text=text, evidence=evidence)
        self.dispatch(cid)
        self.launch(cid)
        self.launch(cid)
        self.verdict(cid, "r1", "CONFIRM", reason=reason)
        self.verdict(cid, "r2", "CONFIRM", reason="second seat agrees")
        return self

    def fail_claim(self, cid, blocking=True, finding=FIND_BLK, text="failing claim"):
        self.declare(cid, text=text, critical=blocking)
        self.dispatch(cid)
        self.launch(cid)
        self.launch(cid)
        self.verdict(cid, "r1", "REFUTE", reason="refuted", finding=finding)
        self.verdict(cid, "r2", "REFUTE", reason="refuted too", finding=finding)
        return self


class TestClaimRenderHandback(unittest.TestCase):
    def test_pass_marker_names_verdicted_text_and_evidence(self):
        lg = _Ledger()
        lg.pass_claim(
            "c1",
            label="bounded-cache",
            text="The LRU cache evicts entries once size exceeds 256 items.",
            evidence=["src/cache.py:42", "tests/test_cache.py:15", "cmd:pytest -q"],
            reason="read src/cache.py:42 eviction branch",
        )
        fold = F.fold(lg.rows)
        lines = R.handback_lines(fold, OWNER)
        text = "\n".join(lines)

        self.assertTrue(lines[0].startswith("[claim-result] agent a1: 1 claim; PASS 1, open 0; hold "))
        self.assertIn("RELIABLE", lines[0])
        self.assertNotIn("NOT RELIABLE", lines[0])
        self.assertIn("[PASS] c1", text)
        self.assertIn('"bounded-cache"', text)
        self.assertIn("2/2 confirm", text)
        self.assertIn("round 1", text)
        self.assertIn("rev 1", text)
        self.assertIn("The LRU cache evicts entries once size exceeds 256 items.", text)
        self.assertIn("src/cache.py:42", text)
        self.assertIn("tests/test_cache.py:15", text)
        self.assertIn("(+1)", text)
        self.assertIn("read src/cache.py:42 eviction branch", text)
        self.assertLessEqual(len(lines) - 1, 3)

    def test_marker_per_state(self):
        def mk_fail():
            lg = _Ledger().fail_claim("c1", blocking=True, finding=FIND_BLK, text="fail claim")
            return F.fold(lg.rows)

        def mk_unresolved():
            lg = _Ledger()
            lg.declare("c1", text="unresolved claim", critical=True)
            lg.dispatch("c1")
            for i in range(1, 4):
                lg.launch("c1", rnd=1)
                lg.verdict("c1", f"r1_{i}", "INSUFFICIENT", rnd=1, finding=FIND_BLK)
            for i in range(1, 4):
                lg.launch("c1", rnd=2)
            lg.verdict("c1", "r2_1", "CONFIRM", rnd=2)
            lg.verdict("c1", "r2_2", "REFUTE", rnd=2, finding=FIND_BLK)
            lg.verdict("c1", "r2_3", "INSUFFICIENT", rnd=2, finding=FIND_BLK)
            return F.fold(lg.rows)

        def mk_pending():
            lg = _Ledger()
            lg.declare("c1", text="pending claim")
            lg.dispatch("c1")
            lg.launch("c1")
            lg.launch("c1")
            lg.verdict("c1", "r1", "CONFIRM")
            return F.fold(lg.rows)

        def mk_registered():
            lg = _Ledger().declare("c1", text="registered claim")
            return F.fold(lg.rows)

        def mk_awaiting_main():
            lg = _Ledger().fail_claim("c1", blocking=True, finding=FIND_BLK, text="handed claim")
            lg.add("handed_to_main", None, OWNER, cause="ceiling", claims=["c1"])
            return F.fold(lg.rows)

        def mk_orphaned():
            lg = _Ledger().declare("c1", text="orphaned claim")
            lg.add("handed_to_main", None, OWNER, cause="ceiling", claims=["c1"])
            return F.fold(lg.rows)

        def mk_deferred():
            lg = _Ledger().fail_claim("c1", blocking=False, finding=FIND_NONBLK, text="grade1 claim")
            lg.add("handed_to_main", None, OWNER, cause="ceiling", claims=["c1"])
            lg.add("closed_hook_rule", "c1", "s1:main", rule="grade1-nonblocking")
            return F.fold(lg.rows)

        def mk_corrected():
            lg = _Ledger().fail_claim("c1", blocking=True, finding=FIND_BLK, text="old claim")
            lg.add("handed_to_main", None, OWNER, cause="ceiling", claims=["c1"])
            lg.add("decision", "c1", "s1:main", chosen="fix-full", winner="fix-full",
                   accepted_risk="LOW", forced=False, containment="", revisit="",
                   downstream_type=None, options=[{"option": "fix-full", "risk": "LOW",
                                                   "income": "FULL", "cost": "S", "reversible": True}])
            lg.declare("c2", text="replacement claim", succeeds="c1")
            lg.dispatch("c2")
            lg.launch("c2")
            lg.launch("c2")
            lg.verdict("c2", "r1", "CONFIRM")
            lg.verdict("c2", "r2", "CONFIRM")
            return F.fold(lg.rows)

        def mk_refuted():
            fold = mk_fail()
            fold.claims["c1"].state = "REFUTED"
            fold.claims["c1"].cause = "refuted-by-decision"
            return fold

        cases = [
            ("FAIL", mk_fail, "[FAIL grade ", ("missing guard on null branch", "next:")),
            ("UNRESOLVED", mk_unresolved, "[UNRESOLVED]", ("split votes", "next:")),
            ("PENDING", mk_pending, "[INTERIM]", ("1 of 2 seats answered", "round 1")),
            ("REGISTERED", mk_registered, "[NOT AUDITED]", ("never dispatched", "dispatch by id")),
            ("AWAITING_MAIN", mk_awaiting_main, "[AWAITING_MAIN]", ("cause handed", "next:")),
            ("ORPHANED", mk_orphaned, "[ORPHANED never-dispatched]", ("next:",)),
            ("DEFERRED", mk_deferred, "[DEFERRED]", ("hook-rule", "closed without PASS")),
            ("CORRECTED", mk_corrected, "[CORRECTED]", ("-> c2 (PASS)", "next:")),
            ("REFUTED", mk_refuted, "[REFUTED]", ("refuted-by-decision", "do not rely on it")),
        ]

        for state, builder, marker, snippets in cases:
            with self.subTest(state=state):
                fold = builder()
                self.assertEqual(fold.claims["c1"].state, state)
                lines = R.handback_lines(fold, OWNER)
                self.assertTrue(lines, state)
                text = "\n".join(lines)
                self.assertIn("NOT RELIABLE", lines[0])
                self.assertIn(marker, text)
                for sn in snippets:
                    self.assertIn(sn, text)

        # Schema handback_markers override is read when present
        custom_schema = dict(S.schema())
        custom_markers = dict(R.HANDBACK_MARKERS, PENDING="IN PROGRESS")
        custom_schema["handback_markers"] = custom_markers
        with mock.patch.object(S, "schema", return_value=custom_schema):
            lines = R.handback_lines(mk_pending(), OWNER)
            self.assertIn("[IN PROGRESS]", "\n".join(lines))

    def test_zero_claim_not_reliable(self):
        author_type = S.schema()["author_agents"][0]
        empty_fold = F.fold([])

        lines_author = R.handback_lines(empty_fold, OWNER, author_type=author_type)
        text_author = "\n".join(lines_author)
        self.assertIn("[claim-result] agent a1: 0 claims; PASS 0, open 0;", lines_author[0])
        self.assertIn("NOT RELIABLE", lines_author[0])
        self.assertIn("[NO CLAIM]", text_author)
        self.assertIn("unverified", text_author)

        lg_hold = _Ledger().add("hold_opened_author", None, OWNER, claims=[])
        lines_hold = R.handback_lines(F.fold(lg_hold.rows), OWNER)
        text_hold = "\n".join(lines_hold)
        self.assertIn("NOT RELIABLE", lines_hold[0])
        self.assertIn("[NO CLAIM]", text_hold)

        self.assertEqual(R.handback_lines(empty_fold, OWNER, author_type="implement"), [])
        self.assertEqual(R.handback_lines(empty_fold, OWNER), [])

    def test_release_line(self):
        c8 = S.const("C8_author_hold_ceiling")
        lg = _Ledger().fail_claim("c1", blocking=True, finding=FIND_BLK, text="unverified claim")
        lg.add("hold_opened_author", None, OWNER, claims=["c1"])
        for i in range(1, c8 + 1):
            lg.add("hold_block", None, OWNER, n=i, kind="author-outstanding-claims", claims=["c1"])
        lg.add("author_released_unverified", None, OWNER, cause="ceiling", claims=["c1"], stops=c8)
        lg.add("handed_to_main", None, OWNER, cause="ceiling", claims=["c1"])
        fold = F.fold(lg.rows)
        lines = R.handback_lines(fold, OWNER)
        text = "\n".join(lines)
        self.assertIn("hold released:ceiling", lines[0])
        self.assertIn("NOT RELIABLE", lines[0])
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_render.py [RELEASED] line no longer repeats the cause (lines[0] carries hold released:ceiling);
        # failure was "False is not true : [claim-result] agent a1: 1 claim; PASS 0, open 1; hold relea"; verdict: TEST-WRONG;
        # evidence: SID-009 M1; test_claim_render_handback.py:266; action: test edited.
        self.assertTrue(any(ln.startswith("[RELEASED]") and "unverified" in ln for ln in lines), text)

        lg_nm = _Ledger().add("hold_opened_author", None, OWNER, claims=[])
        lg_nm.add("handed_to_main", None, OWNER, cause="needs-main", claims=[], names=["alpha premise", "beta premise"])
        lines_nm = R.handback_lines(F.fold(lg_nm.rows), OWNER)
        text_nm = "\n".join(lines_nm)
        self.assertIn("hold released:needs-main", lines_nm[0])
        self.assertIn("alpha premise", text_nm)
        self.assertTrue(any(ln.startswith("[RELEASED]") and "needs-main" in ln for ln in lines_nm), text_nm)

    def test_output_capped_per_channel(self):
        self.assertEqual(inspect.signature(R.handback_lines).parameters["cap"].default, 8500)

        lg = _Ledger()
        long_text = "word " * 80
        long_ev = ["src/module_alpha_beta_gamma.py:10", "tests/test_module_alpha_beta_gamma.py:20", "cmd:pytest"]
        for i in range(1, 26):
            lg.pass_claim(f"c{i}", label=f"pass-claim-{i}", text=f"PASS {i}: {long_text}", evidence=long_ev)
        # Declare non-PASS claims AFTER PASS claims to verify non-PASS-first ordering
        lg.fail_claim("c26", blocking=True, finding=FIND_BLK, text=f"FAIL 26: {long_text}")
        lg.declare("c27", label="reg-27", text=f"REG 27: {long_text}")
        fold = F.fold(lg.rows)

        for cap in (4000, 6000, 8500):
            with self.subTest(cap=cap):
                lines = R.handback_lines(fold, OWNER, cap=cap)
                joined = "\n".join(lines)
                self.assertLessEqual(len(joined), cap)
                self.assertRegex(lines[-1], r"^\(\+\d+ more claims\)$")
                fail_idx = next(i for i, ln in enumerate(lines) if "[FAIL grade " in ln and " c26 " in ln)
                reg_idx = next(i for i, ln in enumerate(lines) if "[NOT AUDITED]" in ln and " c27 " in ln)
                pass_idxs = [i for i, ln in enumerate(lines) if ln.startswith("[PASS] ")]
                self.assertTrue(pass_idxs)
                self.assertLess(fail_idx, pass_idxs[0])
                self.assertLess(reg_idx, pass_idxs[0])

        # Short claims: 20-claim cap applies even when total chars < 8500
        lg_short = _Ledger()
        for i in range(1, 25):
            lg_short.pass_claim(f"c{i}", label=f"s{i}", text=f"short {i}")
        lines_20 = R.handback_lines(F.fold(lg_short.rows), OWNER, cap=8500)
        self.assertLessEqual(len("\n".join(lines_20)), 8500)
        self.assertEqual(lines_20[-1], "(+4 more claims)")
        self.assertEqual(sum(1 for ln in lines_20 if ln.startswith("[PASS] ")), 20)

    def test_three_lines_per_claim_max(self):
        lg = _Ledger()
        noisy = "line1\nline2\r\n" + ("x" * 1000)
        lg.pass_claim("c1", label="lbl\nnewline", text=noisy,
                      evidence=["a\nb.py:1", "c\nd.py:2", "e.py:3"], reason=noisy)
        lg.fail_claim("c2", blocking=True,
                      finding={"scope": "core", "impact": "irreversible", "cost": "L", "detail": noisy},
                      text=noisy)
        lg.declare("c3", label="reg3", text=noisy)
        fold = F.fold(lg.rows)

        for cid in ("c1", "c2", "c3"):
            clines = R._handback_claim_lines(fold, fold.claims[cid], R._handback_markers())
            self.assertGreaterEqual(len(clines), 1)
            self.assertLessEqual(len(clines), 3)
            for ln in clines:
                self.assertNotIn("\n", ln)
                self.assertNotIn("\r", ln)

        all_lines = R.handback_lines(fold, OWNER)
        # 1 header + at most 3 lines per claim (3 claims -> <= 10 lines)
        self.assertLessEqual(len(all_lines), 1 + 3 * 3)
        for ln in all_lines:
            self.assertNotIn("\n", ln)
            self.assertNotIn("\r", ln)


    # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the no-relaunch sentence on an UNRESOLVED hand-back line; failure was "none: new coverage"; verdict: ADDED;
    # evidence: an UNRESOLVED claim whose quorum lacked seats names that no hook relaunches it; a FAIL claim does not; action: test added.
    def test_unresolved_without_quorum_says_no_automatic_relaunch(self):
        lg = _Ledger()
        lg.declare("c1", text="unresolved claim", critical=True)
        lg.dispatch("c1")
        for i in range(1, 4):
            lg.launch("c1", rnd=1)
            lg.verdict("c1", f"r1_{i}", "INSUFFICIENT", rnd=1, finding=FIND_BLK)
        for i in range(1, 4):
            lg.launch("c1", rnd=2)
        lg.verdict("c1", "r2_1", "CONFIRM", rnd=2)
        lg.verdict("c1", "r2_2", "REFUTE", rnd=2, finding=FIND_BLK)
        lg.verdict("c1", "r2_3", "INSUFFICIENT", rnd=2, finding=FIND_BLK)
        fold = F.fold(lg.rows)
        self.assertEqual(fold.claims["c1"].state, "UNRESOLVED")
        self.assertIn("no automatic relaunch", "\n".join(R.handback_lines(fold, OWNER)))
        # positive control: the sentence belongs to the UNRESOLVED line, not to every non-PASS line
        fold2 = F.fold(_Ledger().fail_claim("c1", blocking=True, finding=FIND_BLK).rows)
        self.assertEqual(fold2.claims["c1"].state, "FAIL")
        self.assertNotIn("no automatic relaunch", "\n".join(R.handback_lines(fold2, OWNER)))


class TestBlockDirPrune(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE hook-message-contract: new coverage of the block directory cleanup; failure was "none: block directories of finished sessions were never removed"; verdict: ADDED;
    # evidence: write_block_files removes another session's block directory untouched for over the age bound and keeps a fresh one, the own one and a symlink; action: test added.
    def test_write_block_files_prunes_only_stale_other_sessions(self):
        with tempfile.TemporaryDirectory() as root:
            def mk(session, age_s):
                d = os.path.join(root, S.blocks_dir_rel(session))
                os.makedirs(d)
                f = os.path.join(d, "c1.txt")
                with open(f, "w", encoding="utf-8") as fh:
                    fh.write("block")
                t = time.time() - age_s
                os.utime(f, (t, t))
                os.utime(d, (t, t))
                return d
            old = mk("old", R.BLOCK_DIR_MAX_AGE_S + 3600)
            fresh = mk("fresh", 3600)
            mine = mk("mine", R.BLOCK_DIR_MAX_AGE_S + 3600)
            R.write_block_files(root, "mine", {"c2": "text"})
            # HOOK-CHANGE-TRIAGE hook-message-contract: same new coverage as the mark above, the checks below belong to that new test; failure was "none: new coverage"; verdict: ADDED;
            # evidence: every line below is part of the added test, no old check changed or removed; action: comment added.
            self.assertFalse(os.path.exists(old), "a stale other session's directory is removed")
            self.assertTrue(os.path.exists(fresh), "positive control: a fresh other session's directory stays")
            self.assertTrue(os.path.exists(os.path.join(mine, "c2.txt")), "the writing session's own directory stays")
            self.assertEqual(R.block_file_text(root, "mine", "c2"), "text")
            self.assertEqual(R.prune_block_dirs(os.path.join(root, "nowhere"), "x"), [], "total on a missing folder")


if __name__ == "__main__":
    unittest.main(verbosity=2)
