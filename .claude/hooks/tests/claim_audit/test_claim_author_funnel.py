#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S3 in `claim_funnel.py`: the `s3_counters` metric (holds opened, counted and free blocks, endings once per owner, hold duration
p95, live and beyond-cap holds), the `hold` replay kind and the replay corpus of `claim-author-hold` (one entry per decision row
a replay can express). The counters are computed from the ledger rows the hook wrote, never from the hook.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_funnel.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_funnel.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
KEYS = ("holds_opened", "author_blocks", "hold_waits", "closed_disposition", "blocked_admitted", "handed_to_main", "handed_by_cause", "blocks_by_kind",
        "hold_duration_p95", "holds_ended", "holds_live", "holds_beyond_cap", "holds_unseen", "author_holds_opened")


class TestS3Counters(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def add(self, s, kind, cid, owner, data, at):
        L.append(self.root, s, kind, cid, owner, data, at=at)

    def declare(self, s, owner, at):
        return L.append(self.root, s, "declared", owner=owner, data={"claim_kind": "other"}, at=at)["claim_id"]

    def test_the_keys_and_the_empty_case(self):
        m = CF.compute(self.root, now=1000)
        self.assertEqual(sorted(m["s3_counters"]), sorted(KEYS))
        self.assertEqual(m["s3_counters"]["hold_duration_p95"], None)
        self.assertEqual(sum(v for k, v in m["s3_counters"].items() if isinstance(v, int)), 0)

    def test_blocks_free_blocks_and_endings_are_counted_per_row_and_once_per_owner(self):
        cid = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [cid]}, 101)
        self.add("s1", "hold_block", None, "s1:a", {"n": 1, "kind": "author-grammar", "claims": [cid]}, 110)
        self.add("s1", "hold_block", None, "s1:a", {"n": 2, "kind": "author-grammar", "claims": [cid]}, 120)
        self.add("s1", "hold_block", None, "s1:a", {"n": 2, "kind": "author-round-open", "claims": [cid]}, 125)
        self.add("s1", "handed_to_main", None, "s1:a", {"cause": "c1", "claims": [cid]}, 130)
        self.add("s1", "closed_disposition", None, "s1:a", {"dispositions": [], "state": "done"}, 140)     # a second ending: not a second hold
        c = CF.compute(self.root, now=200)["s3_counters"]
        self.assertEqual((c["holds_opened"], c["author_blocks"], c["hold_waits"]), (1, 2, 1))
        self.assertEqual(c["blocks_by_kind"], {"author-grammar": 2})
        self.assertEqual((c["handed_to_main"], c["handed_by_cause"], c["closed_disposition"]), (1, {"c1": 1}, 0))   # the second ending is the fold's no-op
        self.assertEqual((c["holds_ended"], c["hold_duration_p95"]), (1, 30))                    # from the first declared (100) to 130

    def test_a_waiting_closure_and_a_handed_row_of_another_cause_end_nothing(self):
        cid = self.declare("s1", "s1:a", 100)
        self.add("s1", "closed_disposition", None, "s1:a", {"dispositions": [], "state": "waiting"}, 110)
        self.add("s1", "handed_to_main", None, "s1:a", {"cause": "s5", "claims": [cid]}, 120)
        c = CF.compute(self.root, now=200)["s3_counters"]
        self.assertEqual((c["closed_disposition"], c["handed_to_main"], c["holds_ended"], c["hold_duration_p95"]), (0, 0, 0, None))

    def test_the_hold_of_main_never_counts_as_a_hold_duration(self):
        self.declare("s1", "s1:main", 100)
        self.add("s1", "closed_disposition", None, "s1:main", {"dispositions": [], "state": "done"}, 150)
        c = CF.compute(self.root, now=200)["s3_counters"]
        self.assertEqual((c["closed_disposition"], c["holds_ended"]), (0, 0))               # the fold gives main no hold: the row is ignored

    def test_r1_b_3_every_counter_has_the_guard_the_fold_applies_to_the_row(self):
        """Three closing rows (two of one owner, one of an owner with no hold) are one ended hold and one counted closing, as the fold
        ends one hold; the same for hand-offs, openings and blocks of a hold that never began or is over."""
        a = self.declare("s1", "s1:a", 100)
        self.add("s1", "closed_disposition", None, "s1:a", {"dispositions": [], "state": "done"}, 110)
        self.add("s1", "closed_disposition", None, "s1:a", {"dispositions": [], "state": "done"}, 120)
        self.add("s1", "closed_disposition", None, "s1:nobody", {"dispositions": [], "state": "done"}, 130)
        c = CF.compute(self.root, now=200)["s3_counters"]
        self.assertEqual((c["closed_disposition"], c["holds_ended"]), (1, 1))
        self.add("s1", "handed_to_main", None, "s1:a", {"cause": "c1", "claims": [a]}, 140)             # the hold is over
        self.add("s1", "handed_to_main", None, "s1:nobody", {"cause": "t4", "claims": []}, 141)
        self.add("s1", "hold_block", None, "s1:a", {"n": 1, "kind": "author-grammar", "claims": [a]}, 142)   # after the end
        self.add("s1", "hold_block", None, "s1:a", {"n": 0, "kind": "author-round-open", "claims": [a]}, 143)
        self.add("s1", "hold_block", None, "s1:nobody", {"n": 1, "kind": "author-grammar", "claims": []}, 144)
        c = CF.compute(self.root, now=200)["s3_counters"]
        self.assertEqual((c["handed_to_main"], c["handed_by_cause"], c["author_blocks"], c["hold_waits"], c["blocks_by_kind"]), (0, {}, 0, 0, {}))
        self.assertEqual((c["closed_disposition"], c["holds_ended"], c["hold_duration_p95"]), (1, 1, 10))
        b = self.declare("s1", "s1:b", 150)
        for at in (151, 152):
            self.add("s1", "hold_opened_author", None, "s1:b", {"owner": "s1:b", "claims": [b]}, at)    # one opening per owner
        self.add("s1", "hold_opened_author", None, "s1:nobody", {"owner": "s1:nobody", "claims": []}, 153)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [a]}, 154)      # a hold that is over
        self.assertEqual(CF.compute(self.root, now=200)["s3_counters"]["holds_opened"], 1)
        # another session: its owner has a hold of its own, so the same owner key counts again
        self.declare("s2", "s1:b", 160)
        self.add("s2", "hold_opened_author", None, "s1:b", {"owner": "s1:b", "claims": []}, 161)
        self.assertEqual(CF.compute(self.root, now=200)["s3_counters"]["holds_opened"], 2)

    def test_r1_b_3_the_helper_applies_the_guards_directly(self):
        s3 = {"holds_opened": 0, "author_blocks": 0, "hold_waits": 0, "closed_disposition": 0, "handed_to_main": 0, "handed_by_cause": {},
              "blocks_by_kind": {}}
        durations, ended, starts = [], set(), {"s:a": 1.0}
        for _ in range(2):
            CF._s3_row(s3, "closed_disposition", {"state": "done"}, {"owner": "s:a", "at": 5.0}, starts, ended, durations)
        CF._s3_row(s3, "closed_disposition", {"state": "done"}, {"owner": "s:x", "at": 6.0}, starts, ended, durations)
        CF._s3_row(s3, "handed_to_main", {"cause": "c1"}, {"owner": "s:a", "at": 7.0}, starts, ended, durations)
        CF._s3_row(s3, "handed_to_main", {"cause": "c1"}, {"owner": "s:x", "at": 8.0}, {"s:x": 1.0}, set(), durations)
        self.assertEqual((s3["closed_disposition"], s3["handed_to_main"], durations), (1, 1, [4.0, 7.0]))

    def test_r1_b_4_a_live_hold_the_hook_never_saw_is_unseen_not_beyond_the_cap(self):
        """A claim of an agent outside the schema's author list leaves a hold no SubagentStop of the hook can end: it is counted as
        `holds_unseen`, and only a hold with an opening row (the hook decided at least once) can be a `holds_beyond_cap`."""
        cap = S.const("T4_author_wait_s") + S.const("T1_idle_s")
        self.declare("s1", "s1:researcher", 100)
        seen = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [seen]}, 101)
        c = CF.compute(self.root, now=101 + cap + 1)["s3_counters"]          # the age is that of the hook's latest row (the opening, at 101)
        self.assertEqual((c["holds_live"], c["holds_beyond_cap"], c["holds_unseen"]), (2, 1, 1))
        c = CF.compute(self.root, now=101 + cap)["s3_counters"]
        self.assertEqual((c["holds_live"], c["holds_beyond_cap"], c["holds_unseen"]), (2, 0, 1))

    def test_p95_is_nearest_rank_over_finite_non_negative_numbers(self):
        self.assertEqual(CF._p95([]), None)
        self.assertEqual(CF._p95([float("nan"), -1, "x", None, True and 5]), 5)
        self.assertEqual(CF._p95(list(range(1, 101))), 95)
        self.assertEqual(CF._p95([7]), 7)

    def test_a_live_hold_older_than_t4_plus_t1_is_beyond_the_cap(self):
        cap = S.const("T4_author_wait_s") + S.const("T1_idle_s")
        cid = self.declare("s1", "s1:a", 100)
        self.add("s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [cid]}, 101)
        young = CF.compute(self.root, now=101 + cap)["s3_counters"]
        old = CF.compute(self.root, now=101 + cap + 1)["s3_counters"]
        self.assertEqual((young["holds_live"], young["holds_beyond_cap"]), (1, 0))
        self.assertEqual((old["holds_live"], old["holds_beyond_cap"]), (1, 1))

    def test_forged_hold_rows_do_not_break_the_report(self):
        self.declare("s1", "s1:a", 100)
        for kind in ("hold_opened_author", "hold_block", "closed_disposition", "handed_to_main"):
            for bad in (None, 5, [], "x", {"kind": 10 ** 400, "cause": [1], "state": {}}):
                self.add("s1", kind, None, "s1:a" if bad != 5 else 5, bad, 150)
        m = CF.compute(self.root, now=200)
        self.assertEqual(sorted(m["s3_counters"]), sorted(KEYS))


class TestHoldCorpus(unittest.TestCase):
    ROWS = ("h01-no-claim", "claims-empty", "ceiling-five-stops", "wait-ended-after-expiry", "waiting-own-round", "waiting-child",
            "corrected-dispositions", "two-blockers", "wait-for-round", "kill-switch", "other-agent-type", "no-defect-closed", "blocked-status",
            "grammar", "outstanding-claims", "foreign-id", "unknown-finding", "no-ref", "corrected-not-allowed", "ack-not-allowed",
            "artifact-missing", "waiting-no-child", "duplicate-stop-closed", "waiting-background", "kill-switch-invalid",
            "resumed-author", "waiting-author-resumes", "round-open-free")

    def entries(self):
        out = {}
        for n in sorted(os.listdir(DIR)):
            if n.startswith("hold-"):
                with open(os.path.join(DIR, n), encoding="utf-8") as f:
                    out[n] = json.load(f)
        return out

    def test_r1_c_9_the_corpus_has_exactly_the_listed_entries_and_reaches_every_block_kind_and_closure(self):
        from _claim_author import RETURN_KINDS
        names = self.entries()
        self.assertEqual(sorted(names), sorted(f"hold-{r}.json" for r in self.ROWS))
        kinds = {e["expect"].get("kind") for e in names.values()}
        every = set(RETURN_KINDS) | {"author-waiting-own-round", "author-round-open", "author-round-idle"}
        self.assertTrue(every <= kinds, sorted(every - kinds))                      # every kind a stop can be blocked with
        rows = [r[0] for e in names.values() for r in e["expect"].get("rows", [])]
        self.assertTrue({"closed_disposition", "handed_to_main", "hold_block", "hold_opened_author", "flag_off"} <= set(rows))
        decisions = {e["expect"]["decision"] for e in names.values()}
        self.assertTrue({"allow", "block", "handed", "wait", "flag_off", "none"} <= decisions, decisions)
        closes = [e["expect"]["rows"][-1][3]["state"] for e in names.values() if e["expect"].get("rows") and e["expect"]["rows"][-1][0] == "closed_disposition"]
        self.assertEqual(sorted(set(closes)), ["blocked", "done", "waiting"])
        self.assertFalse(any(n.startswith("hold-t4") for n in names))                # no entry is named for a row it does not express

    def test_the_hold_entries_exist_and_replay_clean(self):
        names = os.listdir(DIR)
        for r in self.ROWS:
            self.assertIn(f"hold-{r}.json", names)
        rep = CF.replay(DIR)
        self.assertEqual(rep["mismatches"], [])
        self.assertEqual(rep["passed"], rep["cases"])

    def test_every_hold_entry_pins_the_time_of_its_rows_and_a_wrong_expectation_is_a_mismatch(self):
        for n in sorted(os.listdir(DIR)):
            if not n.startswith("hold-"):
                continue
            with open(os.path.join(DIR, n), encoding="utf-8") as f:
                e = json.load(f)
            self.assertEqual(e["kind"], "hold", n)
            self.assertEqual(CF._replay_one(copy.deepcopy(e)), [], n)
            bad = copy.deepcopy(e)
            bad["expect"]["decision"] = "bogus"
            self.assertTrue(CF._replay_one(bad), n)
            for i, row in enumerate(e["expect"].get("rows", [])):
                bad = copy.deepcopy(e)
                bad["expect"]["rows"][i][3] = {"x": 1}
                self.assertTrue(CF._replay_one(bad), (n, i))
                bad = copy.deepcopy(e)                                              # the time of the row is part of the decision (R1-C-9)
                bad["expect"]["rows"][i][4] = 12345.5 if row[4] is None else row[4] + 1
                self.assertTrue(CF._replay_one(bad), (n, i, "at"))

    def test_a_hold_entry_with_hostile_payload_fields_is_total(self):
        for bad in (None, 5, [], "x", {"files": 5}, {"files": {"a": "x"}}, {"report": 5}, {"agent_type": [1]}):
            out = CF._replay_one({"name": "x", "kind": "hold", "ledger": [], "payload": bad if isinstance(bad, dict) else {}, "expect": {}})
            self.assertIsInstance(out, list)
        self.assertIsInstance(CF._replay_one({"name": "x", "kind": "hold", "ledger": [5], "payload": {}, "expect": {}}), list)

    def test_the_cli_replays_the_corpus_with_the_hold_entries(self):
        import subprocess
        p = subprocess.run([sys.executable, os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py"), "replay", DIR],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
