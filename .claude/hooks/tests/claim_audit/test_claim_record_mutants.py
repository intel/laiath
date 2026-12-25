#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Mutation check of the S2 decision tests (plan section 6, "Mutants to kill"): each mutant is applied in-process to the library
(source text replaced and re-executed, or a function wrapped) and the outcome-table tests of `test_claim_record_decision.py`
must FAIL under it, while they pass on the unmutated code. A mutant the tests cannot see is a gap in the tests, so the list is
the contract. Mutants that live in the hook shell (print a decision or `additionalContext`, read `last_assistant_message`
directly) are killed by `test_claim_verdict_recorder_hook.py` (source and stdout checks) and `test_no_prose_verdict.py`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_record_mutants.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_record_mutants.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import inspect
import os
import sys
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import test_claim_record_decision as DEC  # noqa: E402


def run_decision_tests():
    suite = unittest.TestSuite()
    for cls in (DEC.TestVerdicts, DEC.TestLazyRows, DEC.TestReconcile, DEC.TestParserAndReaders, DEC.TestRound2Strength):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    res = unittest.TestResult()
    suite.run(res)
    return res


def patched_source(owner, name, old, new, module):
    """Re-execute `owner.name` with `old` replaced by `new` in its source; returns (function, original)."""
    orig = getattr(owner, name)
    src = textwrap.dedent(inspect.getsource(orig))
    assert old in src, f"the mutation anchor {old!r} is gone from {name}"
    ns = {}
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), module.__dict__, ns)
    return ns[name], orig


class Mutant:
    def __init__(self, name, apply):
        self.name, self.apply = name, apply

    def __enter__(self):
        self.undo = self.apply()

    def __exit__(self, *exc):
        self.undo()


def src_mutant(owner, name, old, new, module):
    def apply():
        fn, orig = patched_source(owner, name, old, new, module)
        setattr(owner, name, fn)
        return lambda: setattr(owner, name, orig)
    return apply


def attr_mutant(owner, name, make):
    def apply():
        orig = getattr(owner, name)
        setattr(owner, name, make(orig))
        return lambda: setattr(owner, name, orig)
    return apply


def quorum_one():
    sch = S.schema()
    old = sch["constants"]["quorum"]
    sch["constants"]["quorum"] = 1

    def undo():
        sch["constants"]["quorum"] = old
    return undo


def insufficient_is_a_vote(orig):
    def verdict_data(*a):
        d = orig(*a)
        return dict(d, verdict="CONFIRM") if d["verdict"] == "INSUFFICIENT" else d
    return verdict_data


def no_closed_quorum(orig):
    return lambda *a: [x for x in orig(*a) if x[0] != "closed_quorum"]


def orphaned_not_back_dated(orig):
    return lambda fold, now, rows: [(k, c, o, d, now) if k == "orphaned" else (k, c, o, d, at)
                                    for k, c, o, d, at in orig(fold, now, rows)]


def late_quorum_never(orig):
    return lambda *a: [x for x in orig(*a) if x[0] != "late_quorum"]


def no_round_complete(orig):
    return lambda *a: [x for x in orig(*a) if x[0] != "round_complete"]


MUTANTS = [
    ("swap quorum threshold 2 to 1", quorum_one),
    ("count INSUFFICIENT as a vote", attr_mutant(REC, "verdict_data", insufficient_is_a_vote)),
    ("skip the prompt_ok check", attr_mutant(R, "prompt_credit", lambda orig: (lambda prompt, fold: True))),
    ("drop the revision check", src_mutant(REC._Sections, "section", "if rev != c.revision:", "if False:", REC)),
    ("write round_complete without closed_quorum on quorum", attr_mutant(REC, "_completion", no_closed_quorum)),
    ("write closed_quorum without round_complete", attr_mutant(REC, "_completion", no_round_complete)),
    ("do not back-date orphaned", attr_mutant(L, "write_due_rows", orphaned_not_back_dated)),
    ("never write late_quorum", attr_mutant(REC, "_completion", late_quorum_never)),
    ("skip idempotence on a duplicate stop", attr_mutant(REC, "_seen_keys", lambda orig: (lambda rows: set()))),
    ("a header for a round no dispatch opened still writes a verdict",
     src_mutant(REC._Sections, "section", "if rnd not in c.opened:", "if False:", REC)),
    ("an unknown claim id writes nothing", src_mutant(REC._Sections, "section", "if c is None:", "if c is None and False:", REC)),
    # R1-C-3: the predicates the decision tests name (idempotence keys, lazy-row keys)
    ("the idempotence keys take rows of every kind",
     src_mutant(REC, "_seen_keys", 'r.get("kind") == "verdict" or (', "True or (", REC)),
    ("the idempotence key drops the seat", src_mutant(REC, "_key", 'd.get("round"), d.get("seat"))', 'd.get("round"), None)', REC)),
    ("the no_seat key drops the deadline",
     src_mutant(L, "write_due_rows", "if (cid, rnd, seat, deadline) not in have:",
                "if not any(h[:3] == (cid, rnd, seat) for h in have):", L)),
    ("round_complete is written again for an amended revision",
     src_mutant(REC, "round_complete_rows", "and d.get(\"revision\") == c.revision", "and True", REC)),
    ("round_complete ignores the round",
     src_mutant(REC, "round_complete_rows", "and d.get(\"round\") == rnd and", "and True and", REC)),
    # R1-C-1, R1-C-2: the parser and the transcript readers
    ("the first user message is the last one",
     src_mutant(REC, "transcript_facts", 'if kind == "user" and first is None:', 'if kind == "user":', REC)),
    ("the model is the last assistant model",
     src_mutant(REC, "transcript_facts", 'elif kind == "assistant" and model is None:', 'elif kind == "assistant":', REC)),
    ("a tool_result user record is the prompt",
     src_mutant(REC, "transcript_facts", 'b.get("type") == "tool_result" for b in content', 'False for b in content', REC)),
    ("a deeply nested line aborts the reader",
     src_mutant(REC, "_records", "except (ValueError, RecursionError):", "except ValueError:", REC)),
    ("a whole file loses its last line", src_mutant(REC, "_records", "if cut and lines and lines[-1]:", "if lines and lines[-1]:", REC)),
    # R1-A-3, A-5, A-7: reconcile
    ("a running reviewer is declared lost", src_mutant(L, "reconcile", "if fresh:", "if False:", L)),
    ("a capped scan writes none_found", src_mutant(L, "reconcile", "elif capped or k in running:", "elif k in running:", L)),
    ("a running reviewer's key gets none_found", src_mutant(L, "reconcile", "elif capped or k in running:", "elif capped:", L)),
    ("the scan keeps the first names, not the newest",
     attr_mutant(L.IO, "newest_names", lambda orig: (lambda d, pre, suf, cap, mt=None: (
         sorted(n for n in os.listdir(d) if n.startswith(pre) and n.endswith(suf))[:cap],
         len([n for n in os.listdir(d) if n.startswith(pre) and n.endswith(suf)]) > cap)))),
    ("the scan reads transcripts older than the launch",
     attr_mutant(L.IO, "newest_names", lambda orig: (lambda d, pre, suf, cap, mt=None: orig(d, pre, suf, cap, None)))),
    ("a reconcile dir that is not a string is scanned",
     src_mutant(L, "reconcile", "if not isinstance(subagents_dir, str) or not subagents_dir:", "if False:", L)),
    # R1-A-6: record_decision stays pure
    ("record_decision reconciles without an injected function",
     src_mutant(REC, "record_decision", "if reconcile is not None and isinstance(sub, str) and sub:",
                "if isinstance(sub, str) and sub:\n        reconcile = reconcile or __import__('_claim_ledger').reconcile\n    if True:", REC)),
]


def _fourth_seat():
    fn, orig = patched_source(F.Fold, "_verdict", "if key not in c.seats and slot is None:",
                              "if False:", F)
    fn2, _ = None, None
    src = textwrap.dedent(inspect.getsource(orig)).replace("if key not in c.seats and slot is None:", "if False:") \
        .replace("                if key not in c.seats:\n                    del c.seats[slot]",
                 "                if key not in c.seats and slot is not None:\n                    del c.seats[slot]")
    ns = {}
    exec(compile(src, "<mutant fourth-seat>", "exec"), F.__dict__, ns)
    F.Fold._verdict = ns["_verdict"]
    return lambda: setattr(F.Fold, "_verdict", orig)


FOLD_MUTANTS = [
    ("allow a fourth seat to vote", lambda: _fourth_seat()),
    # R0-B-3 was NOT equivalent (R1-C-5): a verdict after quorum recomputes a decided claim; the S1 differential kills it
    # with MUTANT_SEEDS (seed 1297 among them), the S2 differential with the same seeds through the recorder.
    ("recompute a decided claim on a verdict after quorum", src_mutant(F.Fold, "_verdict", "or c.quorate or", "or", F)),
]


def run_fold_tests():
    import test_claim_fold_differential as FD
    suite = unittest.defaultTestLoader.loadTestsFromModule(FD)
    res = unittest.TestResult()
    suite.run(res)
    return res


class TestMutants(unittest.TestCase):
    def test_fold_level_mutants_are_killed_by_the_fold_differential(self):
        """These live in the S1 fold, not in the recorder: the S1 differential owns them (DR-S2-8)."""
        self.assertTrue(run_fold_tests().wasSuccessful())
        for name, apply in FOLD_MUTANTS:
            with Mutant(name, apply):
                res = run_fold_tests()
            self.assertFalse(res.wasSuccessful(), f"survived the fold differential: {name}")
        self.assertTrue(run_fold_tests().wasSuccessful())

    def test_the_decision_tests_pass_unmutated(self):
        res = run_decision_tests()
        self.assertTrue(res.wasSuccessful(), res.failures + res.errors)
        self.assertGreater(res.testsRun, 30)

    def test_every_mutant_is_killed(self):
        survivors = []
        for name, apply in MUTANTS:
            m = Mutant(name, apply)
            with m:
                res = run_decision_tests()
            if res.wasSuccessful():
                survivors.append(name)
        self.assertEqual(survivors, [], "mutants the decision tests do not kill")
        self.assertTrue(run_decision_tests().wasSuccessful())             # all restored


if __name__ == "__main__":
    unittest.main()
