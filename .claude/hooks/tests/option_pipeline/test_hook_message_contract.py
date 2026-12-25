# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Mechanical part of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009) for the
option-pipeline scope-first deny texts: shape, size, one correction line, one owner. R3, R5 and R7 need the cold-read check, not a test."""
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _testkit_option_pipeline import LIB  # noqa: E402

LOOPABLE = {"recommended", "out-of-scope", "subject-mismatch", "no-evidence", "reused-id", "shared-id", "engineering-authorization",
            "kind-shape", "technical-choice-mixed", "no-pipeline-evidence"}


class MessageContract(unittest.TestCase):
    def _texts(self):
        for why in LIB._SCOPE_HEADS:
            yield why, LIB.auq_scope_reason(why), LIB.auq_scope_reason(why, [1, "out-of-scope"])

    def test_every_reason_has_a_row_and_a_system_sentence_within_budget(self):
        for why, row in LIB._SCOPE_HEADS.items():
            with self.subTest(why=why):
                self.assertLessEqual(len(row["system"].encode()), LIB.SCOPE_SYSTEM_MAX_BYTES + 100)   # one sentence naming the remedy
                self.assertTrue(row["head"] and row["next"])

    def test_shape_verdict_then_next_on_line_two(self):
        for why, first, again in self._texts():
            for t in (first, again):
                with self.subTest(why=why):
                    lines = t.split("\n")
                    self.assertRegex(lines[0], r"^Option pipeline: denied( again)? \(%s\) — " % re.escape(why))
                    self.assertTrue(lines[1].startswith("NEXT: "), t)
                    self.assertEqual(sum(1 for l in lines if l.startswith("NEXT: ")), 1)

    def test_size_budget_first_and_repeat(self):
        for why, first, again in self._texts():
            with self.subTest(why=why):
                self.assertLessEqual(len(first.encode()), LIB.SCOPE_FIRST_MAX_BYTES)
                self.assertLessEqual(len(again.encode()), LIB.SCOPE_REPEAT_MAX_BYTES)

    def test_loopable_reasons_carry_a_stop_line_and_ref_only_on_first(self):
        for why, first, again in self._texts():
            with self.subTest(why=why):
                if why in LOOPABLE:
                    self.assertIn("\nSTOP: ", first)
                    self.assertIn("\nSTOP: ", again)
                self.assertIn("\nREF: ", first)
                self.assertNotIn("\nREF: ", again)

    def test_no_text_is_shared_between_reason_ids(self):
        seen = {}
        for why, row in LIB._SCOPE_HEADS.items():
            key = (row["head"], row["next"])
            self.assertNotIn(key, seen, "%s and %s share head and next" % (why, seen.get(key)))
            seen[key] = why

    def test_deterministic(self):
        for why in LIB._SCOPE_HEADS:
            self.assertEqual(LIB.auq_scope_reason(why), LIB.auq_scope_reason(why))

    def test_c6_text_names_the_runnable_command_and_the_telemetry_blocked_actions(self):
        t = LIB.auq_scope_reason("engineering-authorization")
        for s in ("decide.py record --id <new d-id>", "--escalate", "--user-only-reason", "install", "license", "user-confirm platform-confirm"):
            self.assertIn(s, t)
        self.assertNotIn("decide it yourself", t)                   # R5: never contradicts the escalation path

    # Stop checks (the S5 prose question is the telemetry case). S3b is covered below.
    def _stop(self, code):
        return LIB.stop_reason({"code": code, "errors": ["e1"], "sentence": "Tell me when to continue", "key": "k1"})

    def test_stop_reasons_follow_the_contract_and_budget(self):
        for code in ("S5", "V3", "V4", "S3b"):
            t = self._stop(code)
            with self.subTest(code=code):
                lines = t.split("\n")
                # HOOK-CHANGE-TRIAGE 2026-11-30 stop block head names the hook: _option_pipeline.py head string;
                # failure was "Option pipeline: blocked (Stop check %s) — "; verdict: TEST-WRONG;
                # evidence: SID-009 M1 (the verdict line starts with the hook name); action: test edited.
                # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
                self.assertRegex(lines[0], r"^stop-gate: blocked \(Stop check %s\) — " % code)
                self.assertTrue(lines[1].startswith("NEXT: "))
                self.assertLessEqual(len(t.encode()), LIB.SCOPE_FIRST_MAX_BYTES)

    def test_s5_stop_reason_has_the_terminal_rule_and_no_example_block(self):
        t = self._stop("S5")
        self.assertIn("\nSTOP: a denied AskUserQuestion ends that ask", t)
        self.assertNotIn("Example:", t)

    def test_s3b_inline_fallback_fits_the_budget_and_keeps_the_facts_reachable(self):
        old = os.environ.get("LAIATH_HOOK_DETAIL_INLINE")
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        try:
            for v in ({"code": "S3b", "tools": 30, "subret": 4},
                      {"code": "S3b", "incomplete": True, "records": 9, "units": 19, "prose": 8, "choices": 15, "need": 10}):
                t = LIB.stop_reason(v)
                lines = t.split("\n")
                self.assertTrue(lines[1].startswith("NEXT: "), t)
                self.assertLessEqual(len(t.encode()), LIB.SCOPE_FIRST_MAX_BYTES)
                self.assertIn("REF: /laiath:option-pipeline", t)
                self.assertIn("Never lower the tier", t)
                self.assertIn(LIB.S3B_ONCE_TEXT, t)
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
            else:
                os.environ["LAIATH_HOOK_DETAIL_INLINE"] = old

    def test_headless_auq_deny_follows_the_contract(self):
        for kw in ({}, {"consent": True}, {"subagent": True}):
            t = LIB.auq_reason("lq-0123456789abcdef", "T2", ["term:install", "term:sudo"], 1, 1, **kw)
            lines = t.split("\n")
            self.assertRegex(lines[0], r"^Option pipeline: denied \(headless-no-answerer\) — ")
            self.assertTrue(lines[1].startswith("NEXT: "))
            self.assertLessEqual(len(t.encode()), LIB.SCOPE_FIRST_MAX_BYTES, kw)
            self.assertIn("\nSTOP: ", t)
            self.assertTrue(all(len(ln.encode()) <= 400 for ln in lines))


if __name__ == "__main__":
    unittest.main()

