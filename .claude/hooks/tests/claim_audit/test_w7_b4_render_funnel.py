#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch B4 (render and funnel), one test per row, each of which fails with its fix reverted (`revert-proof.py`):

  R1-w7wc-1 `_finding_of` stops the detail at a wrapper tag, a `#` heading or a code fence (F-5 b)
  R1-w7wc-2 the funnel names the author-hold counter `author_holds_opened` and keeps `holds_opened` (F-5 c)
  R1-w7wc-3 the funnel counts a hold end of cause `c3` or `t3` as expired; the hooks emit those two causes only (F-5 e)

Run with:
    python3 -I -B .claude/hooks/tests/claim_audit/test_w7_b4_render_funnel.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_w7_b4_render_funnel.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

HEAD = "### Claim ID: c1\n\n### Verdict\nREFUTE\n\n### Reasoning\nbecause a.py:3 says so\n\n### Finding\nscope: core\nimpact: part\ncost: M\n"


def finding_of(tail):
    got = R.parse_reviewer_report(HEAD + tail)
    return got[0][2]


class TestDetailStopsAtWrapper(unittest.TestCase):
    """R1-w7wc-1: a text-form hand-back (`<SubagentHandback>` ...) that follows the detail line is no part of the detail."""

    def test_a_handback_wrapper_after_the_detail_is_cut(self):
        f = finding_of("detail: the cache is not bounded at a.py:3\n<SubagentHandback>\n{ \"message\": \"# Claim Review Report\n")
        self.assertEqual(f["detail"], "the cache is not bounded at a.py:3")
        self.assertNotIn("SubagentHandback", f["detail"])

    def test_a_heading_and_a_fence_cut_the_detail_too(self):
        for stop in ("# Claim Review Report", "## Notes", "```json"):
            with self.subTest(stop=stop):
                f = finding_of(f"detail: the cache is not bounded\nsecond line of detail\n{stop}\nafter the stop\n")
                self.assertEqual(f["detail"], "the cache is not bounded second line of detail")

    def test_a_plain_continuation_line_is_still_part_of_the_detail(self):
        f = finding_of("detail: the cache is not bounded\n#12 is the open item\n<5 ms is the budget\n")
        self.assertEqual(f["detail"], "the cache is not bounded #12 is the open item <5 ms is the budget")


class TestFunnelAuthorHoldLabel(unittest.TestCase):
    """R1-w7wc-2: `holds_opened` of S3 counts author holds only; the output names that and keeps the old key."""

    def test_the_label_and_the_old_key_carry_the_same_figure(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            cid = L.append(root, "s1", "declared", owner="s1:a", data={"claim_kind": "other"}, at=100)["claim_id"]
            L.append(root, "s1", "hold_opened_author", None, "s1:a", {"owner": "s1:a", "claims": [cid]}, at=101)
            c = CF.compute(root, now=200)["s3_counters"]
        self.assertEqual(c["holds_opened"], 1)
        self.assertIn("author_holds_opened", c)
        self.assertEqual(c["author_holds_opened"], 1)


class _Claim:
    def __init__(self, step):
        self.step = step
        self.state = "open"


class _Fold:
    def __init__(self, cause):
        self.claims = {"c1": _Claim({"plan": {"state": "dropped", "cause": cause, "closed_at": None}})}


class TestFunnelHoldExpiredCause(unittest.TestCase):
    """R1-w7wc-3: the hooks emit the hold-end causes `t3` (time) and `c3` (block cap) only; both count as an expired hold and no other cause does."""

    def count(self, cause):
        s4 = CF._s4_counters()
        CF._s4_holds(s4, _Fold(cause))
        return s4

    def test_the_two_emitted_causes_count_and_another_cause_does_not(self):
        """The hooks emit `c3` and `t3` only: each counts as an expired hold, a closed hold does not."""
        for cause in ("c3", "t3"):
            with self.subTest(cause=cause):
                self.assertEqual(self.count(cause)["hold_expired"], 1)
        self.assertEqual(self.count("closed")["hold_expired"], 0)


if __name__ == "__main__":
    unittest.main()
