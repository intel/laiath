#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
In-process mutation contract of the S4 decision: each mutant re-executes the source of ONE function with ONE edit (the text of the
function is cut from the module file by `ast`, never read through `inspect`, so a source that cannot be fetched fails loudly in
`apply`), or wraps a function, or changes a schema constant, and the outcome-table tests of `test_claim_step_gate.py` must FAIL under
it with an assertion (a `failure`) while they pass on the unmutated code. A mutant that only makes a test ERROR (an exception that is
not an assertion) is not a kill: `test_every_mutant_is_killed_by_an_assertion` keeps the error-only list empty and counts only
assertion kills. This list is a subset of the real mutation run: the AST mutation over the S4 functions runs through
`revert-proof.py` in the fix-pass evidence (`fix-pass-1-report.json`, killed/total before and after) and the hook-shell and funnel
mutants are killed by `test_claim_step_gate_hook.py`, `test_claim_stdin_cap.py` and `test_claim_step_funnel.py`, not here.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_mutants.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_mutants.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import ast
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
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
import test_claim_step_gate as GT  # noqa: E402


def run_gate_tests():
    suite = unittest.defaultTestLoader.loadTestsFromModule(GT)
    res = unittest.TestResult()
    res.failfast = True
    suite.run(res)
    return res


def classify(res):
    """`survived` (the tests passed), `killed` (at least one assertion failed) or `errored` (only exceptions: not a kill)."""
    if res.wasSuccessful():
        return "survived"
    return "killed" if res.failures else "errored"


def _module_text(module):
    with open(module.__file__, encoding="utf-8") as f:
        return f.read()


def fn_source(module, owner, name):
    """The dedented source of function `name` (of class `owner`, or of the module when `owner` is the module) cut from the module file
    by `ast`; decorators are not part of it. Raises (never an empty text) when the function is not there."""
    text = _module_text(module)
    tree = ast.parse(text)
    scope = tree
    if isinstance(owner, type):
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == owner.__name__)
    node = next(n for n in scope.body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = text.splitlines()[node.lineno - 1:node.end_lineno]
    return textwrap.dedent("\n".join(lines))


def _exec_source(owner, name, old, new, module):
    raw = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    src = fn_source(module, owner, name)
    if src.count(old) < 1:
        raise AssertionError(f"the mutation anchor {old!r} is not in {name}")
    ns = {}
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), module.__dict__, ns)
    return raw, ns[name]


def src_mutant(owner, name, old, new, module):
    def apply():
        raw, fn = _exec_source(owner, name, old, new, module)
        if isinstance(raw, staticmethod):
            fn = staticmethod(fn)
        setattr(owner, name, fn)
        return lambda: setattr(owner, name, raw)
    return apply


def attr_mutant(owner, name, make):
    def apply():
        raw = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
        orig = raw.__func__ if isinstance(raw, staticmethod) else raw
        new = make(orig)
        setattr(owner, name, staticmethod(new) if isinstance(raw, staticmethod) else new)
        return lambda: setattr(owner, name, raw)
    return apply


def const_mutant(name, value):
    def apply():
        sch = S.schema()
        old = sch["constants"][name]
        sch["constants"][name] = value
        return lambda: sch["constants"].__setitem__(name, old)
    return apply


class Mutant:
    def __init__(self, name, apply):
        self.name, self.apply = name, apply

    def __enter__(self):
        self.undo = self.apply()

    def __exit__(self, *exc):
        self.undo()


def header_allows(orig):
    def step_decision(payload, rows, fold, now, ks=None, env=None):
        res, specs = orig(payload, rows, fold, now, ks, env)
        ti = payload.get("tool_input") if isinstance(payload, dict) else None
        pr = ti.get("prompt") if isinstance(ti, dict) else None
        if res["decision"] == "deny" and isinstance(pr, str) and "claim_ids:" in pr:
            return dict(G.ALLOW), []
        return res, specs
    return step_decision


def deny_counts_a_block(orig):
    def step_decision(payload, rows, fold, now, ks=None, env=None):
        res, specs = orig(payload, rows, fold, now, ks, env)
        if res["decision"] == "deny":
            specs = specs + [("main_block", specs[0][1], specs[0][2], {"target": "x", "n": 1, "cause": "step_hold", "headless": False}, now)]
        return res, specs
    return step_decision


def deny_restarts_t1(orig):
    def step_decision(payload, rows, fold, now, ks=None, env=None):
        res, specs = orig(payload, rows, fold, now, ks, env)
        if res["decision"] == "deny":
            specs = specs + [("handed_to_main", specs[0][1], specs[0][2], {"cause": "timer", "claims": [specs[0][1]]}, now)]
        return res, specs
    return step_decision


def blank_the_lazy_rows(orig):
    return lambda fold, now, rows: []


MUTANTS = [
    ("a header that lists the blocker allows", attr_mutant(SG, "step_decision", header_allows)),
    ("the declared criticality gates, not the derived class", src_mutant(SG, "step_blockers", "fold.blocking(c)", "c.declared_crit", SG)),
    ("a non-held type holds", src_mutant(SG, "step_blockers", "S.holds_dispatch(typ)", "True", SG)),
    ("a claim gates every type", src_mutant(SG, "step_blockers", "c.downstream == typ", "True", SG)),
    ("a claim outside the blocking class gates", src_mutant(SG, "step_blockers", "and fold.blocking(c)", "", SG)),
    ("the blocker list is in reverse order", src_mutant(SG, "step_blockers", "return [c for c in fold.claims.values()", "return [c for c in reversed(list(fold.claims.values()))", SG)),
    ("T3 is a tenth of its value", const_mutant("T3_hold_step_s", 180)),
    ("T3 never ends", const_mutant("T3_hold_step_s", 10 ** 9)),
    ("an irreversible claim is released at the end of its HOLD", src_mutant(F.Fold, "_step_end", '"dropped" if c.irrev else "released"', '"released"', F)),
    ("a reversible claim is dropped at the end of its HOLD", src_mutant(F.Fold, "_step_end", '"dropped" if c.irrev else "released"', '"dropped"', F)),
    ("a deny reopens an existing or released HOLD", src_mutant(F.Fold, "_hold_opened_step", 'd.get("source") == "deny" and typ not in c.step', 'd.get("source") == "deny"', F)),
    ("a HOLD of a closed claim stays in force", src_mutant(F.Fold, "step_effective", 'return "released" if c.state in CLOSED else h["state"]', 'return h["state"]', F)),
    ("a deny counts a main block (the counter)", attr_mutant(SG, "step_decision", deny_counts_a_block)),
    ("a deny restarts T1", attr_mutant(SG, "step_decision", deny_restarts_t1)),
    ("an unproved combination is enforced", src_mutant(SG, "step_decision", "if not S.combo_proved(", "if False and not S.combo_proved(", SG)),
    ("an unproved combination opens a HOLD", src_mutant(SG, "step_decision", "return res, lazy + gap", "return res, lazy + gap + [(\"hold_opened_step\", deny[0][0].claim_id, ctx.owner, {\"type\": typ, \"source\": \"deny\"}, now)]", SG)),
    ("a decidable-or-not check is skipped (step_wait never)", src_mutant(SG, "step_decision", "decidable = any(F.Fold.decision_open(c) for c, _st in deny)", "decidable = True", SG)),
    ("step_wait always (the ladder text for every deny)", src_mutant(SG, "step_decision", "decidable = any(F.Fold.decision_open(c) for c, _st in deny)", "decidable = False", SG)),
    ("a subagent gets the main text", src_mutant(SG, "step_decision", '("_sub" if ctx.caller == "subagent" else "")', '""', SG)),
    ("a main caller gets the subagent text", src_mutant(SG, "step_decision", '("_sub" if ctx.caller == "subagent" else "")', '"_sub"', SG)),
    ("a dropped HOLD gets the ordinary text", src_mutant(SG, "step_decision", '("step_dropped" if standing else "step_hold")', '"step_hold"', SG)),
    ("standing needs every blocker dropped", src_mutant(SG, "step_decision", 'standing = any(st == "dropped"', 'standing = all(st == "dropped"', SG)),
    ("a repeat deny opens a HOLD per blocker", src_mutant(SG, "step_decision", 'for c, st in deny if st == "none"]', "for c, st in deny]", SG)),
    ("the first blocker is not the row's claim", src_mutant(SG, "step_decision", '("step_denied", ids[0]', '("step_denied", ids[-1]', SG)),
    ("the row's blockers are not capped", src_mutant(SG, "step_decision", "ids[:BLOCKERS_ROW_MAX]", "ids", SG)),
    ("the rows carry the wrong owner", src_mutant(SG, "step_decision", "ctx.owner,", '"x:main",', SG)),
    ("the rows carry no time", src_mutant(SG, "step_decision", '"caller": ctx.caller, "kind": kind}, now)]', '"caller": ctx.caller, "kind": kind}, None)]', SG)),
    ("the kill switch is ignored", src_mutant(SG, "step_decision", "if off:", "if False:", SG)),
    ("a hash-chain break still denies", src_mutant(SG, "step_decision", 'if verdict == "allow":', "if False:", SG)),
    ("a bad session id is decided", src_mutant(SG, "step_decision", "not L.session_ok(payload.get(", "False and not L.session_ok(payload.get(", SG)),
    ("a padded or re-cased type is in scope", src_mutant(SG, "classify_step", 'st in S.schema()["downstream_known"]', 'st.strip().lower() in S.schema()["downstream_known"]', SG)),
    ("Task is not read as Agent", src_mutant(SG, "classify_step", '("Agent", "Task")', '("Agent",)', SG)),
    ("a missing tool_use_id is not recorded", src_mutant(SG, "step_decision", "if not ctx.call:", "if False:", SG)),
    ("the lazy rows are not written", attr_mutant(L, "lazy_step_specs", blank_the_lazy_rows)),
    ("a lazy row is not back-dated",
     src_mutant(L, "lazy_step_specs", "out.append((kind, cid, c.owner, data, at))", "out.append((kind, cid, c.owner, data, now))", L)),
    ("the blocker list is not cut", src_mutant(SG, "step_lines", "for c in blockers[:n_max]]", "for c in blockers]", SG)),
    ("the omission line is never written", src_mutant(SG, "step_lines", "if len(blockers) > n_max:", "if False:", SG)),
    ("the omission count is off by one", src_mutant(SG, "step_lines", "{len(blockers) - n_max} more", "{len(blockers) - n_max + 1} more", SG)),
    ("a decided claim in AWAITING_MAIN is still asked for a decision", src_mutant(F.Fold, "decision_open", ' and not (c.decided and c.state == "AWAITING_MAIN")', "", F)),
    ("a decided claim in FAIL is not asked for a decision", src_mutant(F.Fold, "decision_open", 'c.decided and c.state == "AWAITING_MAIN"', "c.decided", F)),
    ("a close does not date a STEP-DROPPED HOLD", src_mutant(F.Fold, "_set", 'elif h["state"] == "dropped" and h.get("closed_at") is None:', "elif False:", F)),
    ("a later close moves the date of a closed HOLD", src_mutant(F.Fold, "_set", 'elif h["state"] == "dropped" and h.get("closed_at") is None:', 'elif h["state"] == "dropped":', F)),
    ("a dated STEP-DROPPED HOLD writes no step_released", src_mutant(L, "lazy_step_specs", 'if h.get("closed_at") is not None:', "if False:", L)),
    ("the lazy row of a close is back-dated to the time of the HOLD", src_mutant(L, "lazy_step_specs", '"cause": "closed"}, h["closed_at"]))', '"cause": "closed"}, h["at"]))', L)),
    ("the gap dedup ignores the slice", src_mutant(G.Ctx, "gap_seen", ' and (r.get("data") or {}).get("slice") == self.slice_id', "", G)),
    ("a gap row of S4 carries no slice", src_mutant(G.Ctx, "_gap_row", "dict(data, slice=self.slice_id) if self.slice_id else data", "data", G)),
    ("blocking_why skips the root-cause kind", src_mutant(SG, "blocking_why", 'if c.claim_kind == "root_cause":', "if False:", SG)),
    ("blocking_why skips irreversibility", src_mutant(SG, "blocking_why", "if c.irrev:", "if False:", SG)),
    ("blocking_why skips the guarded downstream", src_mutant(SG, "blocking_why", 'if c.downstream in S.schema()["guarded_downstream_set"]:', "if False:", SG)),
    ("blocking_why reads the floor as 2", src_mutant(SG, "blocking_why", "if c.sev_floor == 3:", "if c.sev_floor == 2:", SG)),
    ("blocking_why reads the grade as 2", src_mutant(SG, "blocking_why", "if c.sev == 3 and", "if c.sev == 2 and", SG)),
    ("blocking_why drops the state of a grade-3 label", src_mutant(SG, "blocking_why", 'return f"grade_3_{c.state}"', 'return "grade_3"', SG)),
    ("blocking_why falls back to another label", src_mutant(SG, "blocking_why", 'return "critical"', 'return "blocking"', SG)),
    ("blocking_why puts the declared flag last", src_mutant(SG, "blocking_why", 'if c.declared_crit:\n        return "declared_critical"', 'if False:\n        return "declared_critical"', SG)),
    ("_one_line keeps the line breaks", src_mutant(SG, "_one_line", 's = " ".join(str(x).split())', "s = str(x)", SG)),
    ("_one_line clips a text of exactly n characters", src_mutant(SG, "_one_line", "len(s) <= n", "len(s) < n", SG)),
    ("_one_line clips one character short", src_mutant(SG, "_one_line", "n - 3", "n - 2", SG)),
    ("_one_line keeps the blank before the dots", src_mutant(SG, "_one_line", ".rstrip()", "", SG)),
    ("_one_line ends with two dots", src_mutant(SG, "_one_line", '+ "..."', '+ ".."', SG)),
    ("the header scan reads the whole prompt", src_mutant(S, "parse_claim_ids_header", "head = prompt[:HEADER_SCAN_CHARS]", "head = prompt", S)),
    ("a header line cut by the window is read half", src_mutant(S, "parse_claim_ids_header", "if i == len(lines) - 1 and len(prompt) > len(head)", "if False", S)),
    ("a header line whose newline sits at the window edge is refused", src_mutant(S, "parse_claim_ids_header", ' and prompt[len(head):len(head) + 1] != "\\n"', "", S)),
    ("a header line that ends exactly at the window is refused", src_mutant(S, "parse_claim_ids_header", "len(prompt) > len(head)", "len(prompt) >= len(head)", S)),
    ("only the last line of the window counts as cut", src_mutant(S, "parse_claim_ids_header", "if i == len(lines) - 1 and", "if i == 0 and", S)),
    ("C3 ends a HOLD before the third block", src_mutant(F.Fold, "_hold_expired", 'h["blocks"] < _c("C3_main_blocks")', "False", F)),
    ("a hold_expired of any cause ends a HOLD", src_mutant(F.Fold, "_hold_expired", 'd.get("cause") != "c3" or', "", F)),
]


# EQUIVALENT mutant, argued and pinned (not counted as killed): dropping `c.state not in F.CLOSED` from `step_blockers` changes
# nothing because `Fold.blocking` already returns False for every closed state (its first statement), so the guard is a second
# reading of the same fact. The test below pins the argument: it fails if `blocking` ever stops excluding the closed states.
EQUIVALENT = [
    ("a closed claim still gates", src_mutant(SG, "step_blockers", "c.state not in F.CLOSED and", "", SG)),
]


class TestMutants(unittest.TestCase):
    def test_the_equivalent_mutant_is_equivalent_by_behaviour(self):
        """`Fold.blocking` answers False for every closed state, so the `c.state not in F.CLOSED` guard of `step_blockers` is a second
        reading of one fact (no source read: a behavioural pin)."""
        import test_claim_step_gate as T
        led = T.blocked()
        fold = F.fold(led.rows, T.NOW)
        c = fold.claims["c1"]
        self.assertTrue(fold.blocking(c))
        for st in sorted(F.CLOSED):
            c.state = st
            self.assertFalse(fold.blocking(c), st)
        for name, apply in EQUIVALENT:
            with Mutant(name, apply):
                res = run_gate_tests()
            self.assertTrue(res.wasSuccessful(), name)             # it survives, by argument

    def test_the_gate_tests_pass_unmutated(self):
        res = run_gate_tests()
        self.assertTrue(res.wasSuccessful(), res.failures + res.errors)
        self.assertGreater(res.testsRun, 50)

    def test_every_anchor_is_in_its_function(self):
        """A mutant whose anchor moved (or whose function is gone) is a loud failure here, never a silent kill: `apply` raises, and so does this test."""
        for name, apply in MUTANTS + EQUIVALENT:
            undo = apply()
            undo()

    def test_a_run_that_only_raised_is_errored_not_killed(self):
        """The classification of a mutant run: an assertion failure is a kill, a pass is a survivor, and a run that only made a
        test raise (an exception that is not an assertion: a missing key, an OSError) is neither."""
        res = unittest.TestResult()
        self.assertEqual(classify(res), "survived")
        res.addFailure(unittest.TestCase(), (AssertionError, AssertionError("x"), None))
        self.assertEqual(classify(res), "killed")
        res = unittest.TestResult()
        res.errors.append((unittest.TestCase(), "Traceback\nKeyError: 'closed_at'"))
        self.assertEqual(classify(res), "errored")
        res.failures.append((unittest.TestCase(), "AssertionError"))
        self.assertEqual(classify(res), "killed")                     # one assertion among the errors is still a kill

    def test_every_mutant_is_killed_by_an_assertion(self):
        survivors, errored, killed = [], [], 0
        for name, apply in MUTANTS:
            with Mutant(name, apply):
                res = run_gate_tests()
            how = classify(res)
            if how == "survived":
                survivors.append(name)
            elif how == "killed":
                killed += 1                                           # an assertion of a test saw the difference
            else:
                errored.append((name, res.errors[0][1].strip().splitlines()[-1][:160]))
        self.assertEqual(survivors, [], "mutants the gate tests do not kill")
        self.assertEqual(errored, [], "mutants that only made a test raise (not a kill)")
        self.assertEqual(killed, len(MUTANTS))
        self.assertGreaterEqual(len(MUTANTS), 64)
        self.assertTrue(run_gate_tests().wasSuccessful())             # all restored


if __name__ == "__main__":
    unittest.main()
