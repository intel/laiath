# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""an amended claim must not be orphaned by hold stops counted before the amendment.

Raw sequence (session 741f6a73, c75/c76): 4 counted `hold_block` rows, then `amended` (claim back to REGISTERED, round 0, the round opens lazily at
the dispatcher's first reviewer launch), then the 5th stop hit `C8_author_hold_ceiling`, released the author and orphaned the claim
(never-dispatched), so the dispatcher's reviewer launches were denied kind `round`. The fold now restarts the live hold's counters at an
accepted amendment. Positive control: the same rows without the `amended` row keep the 4 counted stops."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402

OWNER = "s1:a1"
FINDING = {"scope": "premise", "impact": "part", "cost": "S"}


class AmendRound(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.t = time.time() - 1000

    def add(self, kind, data, cid="c1", dt=1):
        self.t += dt
        L.append(self.root, "s1", kind, cid, OWNER, data, at=self.t)

    def unresolved_with_four_stops(self):
        self.add("declared", {"text": "t", "evidence": ["cmd:true"], "claim_kind": "other", "label": "c1"})
        self.add("dispatched", {"round": 1})
        self.add("reviewer_launched", {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True})
        for i in range(3):
            self.add("verdict", {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "INSUFFICIENT", "prompt_ok": True, "finding": FINDING})
        self.add("round_complete", {"outcome": "no_quorum", "revision": 1, "round": 1, "seats": 3})
        for n in range(1, 5):
            self.add("hold_block", {"n": n, "kind": "author-outstanding-claims", "claims": ["c1"]}, cid=None)

    def fold(self):
        return F.fold(L.read_rows(self.root, "s1")[0], self.t + 1)

    def test_control_without_amend_four_stops_stay_counted(self):
        self.unresolved_with_four_stops()
        f = self.fold()
        self.assertEqual(f.hold_state(OWNER)["stops"], 4)

    def test_amend_of_unresolved_claim_restarts_the_hold_count(self):
        self.unresolved_with_four_stops()
        self.add("amended", {"reason": "narrowed to the static fact", "text": "t2"})
        f = self.fold()
        c = f.claims["c1"]
        self.assertEqual((c.state, c.round, c.revision), ("REGISTERED", 0, 2))
        h = f.hold_state(OWNER)
        self.assertEqual((h["stops"], h["blocks"], h["live"]), (0, 0, True))
        # the stop that followed the amendment in the live sequence is block 1, not the ceiling release
        self.add("hold_block", {"n": 1, "kind": "author-outstanding-claims", "claims": ["c1"]}, cid=None)
        self.assertEqual(self.fold().hold_state(OWNER)["stops"], 1)

    def test_repeat_of_the_same_amend_stays_registered_and_uncounted(self):
        self.unresolved_with_four_stops()
        self.add("amended", {"reason": "narrowed to the static fact", "text": "t2"})
        self.add("amended", {"reason": "narrowed to the static fact", "text": "t2"})
        f = self.fold()
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].round), ("REGISTERED", 0))
        self.assertEqual(f.hold_state(OWNER)["stops"], 0)


if __name__ == "__main__":
    unittest.main()
