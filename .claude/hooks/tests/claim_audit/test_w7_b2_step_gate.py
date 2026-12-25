#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch B2 of the step gate (rows to ), one test group per row, each of which fails with its fix reverted (`revert-proof.py`):

   ( F-3) the null check (a dispatch needs a claim of its own) applies only to the types of `null_check_types`
   ( F-4) a blocker holds a dispatch only when its text is a claim of the task's claim files (no claim file: every blocker holds)
   ( F-18) a PASS id that is no claim of the task's claim files is named by `SG.NOT_LISTED`
   the claim YAML reader takes block and wrapped scalars and escaped quotes, a claim matches by an earlier text too, an
                                   unreadable claim entry switches the filter off
   the reader drops a trailing comment of a continuation line, folds a blank line into a plain scalar, drops an escaped line
                                   break of a double-quoted scalar, and counts every shape it does not read (quoted key, flow item, comment then text) unreadable
   a claim also matches by the texts of its predecessor chain (the superseded PASS it corrects), at most `C5_lineage_cap` steps

Run with:
    python3 .claude/hooks/tests/claim_audit/test_w7_b2_step_gate.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_w7_b2_step_gate.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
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
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
OWNER = "s1:a1"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}
OWN_TEXT = "the task's own claim"


def make_root(claims):
    """A project root whose current task has `claims/plan-01.yaml` of `claims` (None: no claim file and no current task)."""
    root = tempfile.mkdtemp(prefix="w7-b2-root-")
    if claims is not None:
        task = os.path.join(root, ".laiath", "tasks", "t1")
        os.makedirs(os.path.join(task, "claims"))
        with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write("tasks/t1\n")
        with open(os.path.join(task, "claims", "plan-01.yaml"), "w", encoding="utf-8") as f:
            f.write("claims:\n" + "".join(f'  - claim: "{c}"\n' for c in claims))
    return root


def make_root_raw(body):
    """A project root whose current task has `claims/plan-01.yaml` with exactly the text `body`."""
    root = tempfile.mkdtemp(prefix="w7-b2-raw-")
    task = os.path.join(root, ".laiath", "tasks", "t1")
    os.makedirs(os.path.join(task, "claims"))
    with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
        f.write("tasks/t1\n")
    with open(os.path.join(task, "claims", "plan-01.yaml"), "w", encoding="utf-8") as f:
        f.write(body)
    return root


def call(led, root, typ="implement", prompt="do the work"):
    payload = {"session_id": "s1", "cwd": root, "tool_name": "Agent", "tool_use_id": "tu1",
               "tool_input": {"subagent_type": typ, "prompt": prompt}}
    return SG.step_decision(payload, led.rows, F.fold(led.rows, NOW), NOW, None, PROVE, root)


class Base(unittest.TestCase):
    def root(self, claims):
        root = make_root(claims)
        self.addCleanup(shutil.rmtree, root, True)
        return root


class TestNullCheckTypes(Base):
    """only the types of `null_check_types` are held for want of a claim."""

    def test_schema_lists_the_implement_class_types(self):
        expected = ["implement", "kernel-design-impl", "kernel-implement"]
        self.assertEqual(sorted(S.schema()["null_check_types"]), expected)
        self.assertEqual(sorted(S.schema()["hold_types"]), expected)
        self.assertEqual(S.schema()["hold_types"], S.schema()["null_check_types"])

    def test_implement_class_without_a_claim_is_denied(self):
        for typ in S.schema()["null_check_types"]:
            with self.subTest(typ=typ):
                res, _specs = call(Led(), self.root(None), typ=typ)
                self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)

    def test_other_downstream_types_without_a_claim_are_allowed(self):
        for typ in ("scope", "plan", "research", "check"):
            with self.subTest(typ=typ):
                res, _specs = call(Led(), self.root(None), typ=typ)
                self.assertEqual(res["decision"], "allow", res)

    def test_other_downstream_types_with_an_empty_claims_yaml_are_allowed(self):
        res, _specs = call(Led(), self.root([]), typ="plan")
        self.assertEqual(res["decision"], "allow", res)


class TestBlockersScopedToClaimFiles(Base):
    """the blockers of a dispatch are the claims of this task's claim files."""

    @staticmethod
    def led(blocker_text):
        led = Led()
        led.fail("c1", 2, T0, OWNER, critical=True, downstream="implement", text=blocker_text)
        return led

    def test_a_blocker_of_another_task_does_not_hold_the_dispatch(self):
        res, specs = call(self.led("a claim of another task"), self.root([OWN_TEXT]), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertNotIn("hold_opened_step", [s[0] for s in specs])

    def test_a_blocker_that_is_a_claim_of_the_task_holds_the_dispatch(self):
        res, specs = call(self.led(OWN_TEXT), self.root([OWN_TEXT]), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_hold"), res)
        self.assertIn("step_denied", [s[0] for s in specs])

    def test_a_blocker_matches_the_claim_file_text_after_whitespace_collapse(self):
        res, _specs = call(self.led("  the task's   own  claim "), self.root([OWN_TEXT]), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_hold"), res)

    def test_without_a_claim_file_every_blocker_holds(self):
        res, _specs = call(self.led("a claim of another task"), self.root(None), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_hold"), res)

    def test_step_blockers_filter_is_total_on_a_missing_set(self):
        fold = F.fold(self.led("x").rows, NOW)
        self.assertEqual([c.claim_id for c in SG.step_blockers(fold, "implement")], ["c1"])
        self.assertEqual(SG.step_blockers(fold, "implement", {S.norm_text("y")}), [])


class TestNotListedWording(Base):
    """a PASS id that is no claim of the task's claim files is said so, not 'unknown'."""

    def test_pass_id_outside_the_claim_files_is_named_not_listed(self):
        led = Led()
        led.passed("c9", T0, OWNER, downstream="implement", text="a claim of another task")
        led.passed("c8", T0, OWNER, downstream="implement", text=OWN_TEXT)
        res, _specs = call(led, self.root([OWN_TEXT]), prompt="claim_ids: c9")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)
        self.assertIn(f"c9 ({SG.NOT_LISTED})", res["text"])

    def test_the_wording_constant_is_the_text_of_the_deny(self):
        self.assertTrue(SG.NOT_LISTED.startswith("PASS, but not listed in this task's"))
        self.assertIn("claims/", SG.NOT_LISTED)
        self.assertNotIn("claims" + ".yaml", SG.NOT_LISTED)


class TestClaimsYamlReader(unittest.TestCase):
    """`_parse_claim_lines` reads a scalar whole."""

    def parse(self, body):
        return SG._parse_claim_lines(body.splitlines())

    def test_one_line_scalars_as_before(self):
        body = 'claims:\n  - claim: "quoted one"\n  - claim: plain one\n  - claim: \'single one\'\n'
        self.assertEqual(self.parse(body), (["quoted one", "plain one", "single one"], 0))

    def test_folded_block_scalar(self):
        for head in (">", ">-", ">+", ">2"):
            with self.subTest(head=head):
                body = "claims:\n  - claim: %s\n      the first half\n      and the second\n    evidence: x\n" % head
                self.assertEqual(self.parse(body), (["the first half and the second"], 0))

    def test_literal_block_scalar(self):
        for head in ("|", "|-"):
            with self.subTest(head=head):
                body = "claims:\n  - claim: %s\n      line one\n      line two\n  - claim: next\n" % head
                self.assertEqual(self.parse(body), (["line one line two", "next"], 0))

    def test_plain_scalar_that_continues_on_indented_lines(self):
        body = "claims:\n  - claim: the cache is\n      bounded by size\n    evidence: x\n"
        self.assertEqual(self.parse(body), (["the cache is bounded by size"], 0))

    def test_quoted_scalar_that_continues_and_holds_an_escaped_quote(self):
        bs = chr(92)
        body = 'claims:\n  - claim: "say ' + bs + '"hi' + bs + '" to\n      the user"\n'
        self.assertEqual(self.parse(body), (["say \"hi\" to the user"], 0))
        body2 = "claims:\n  - claim: 'it''s here'\n"
        self.assertEqual(self.parse(body2), (["it's here"], 0))

    def test_a_line_inside_a_block_scalar_is_no_entry(self):
        body = "claims:\n  - claim: |\n      claim: not an entry\n  - claim: real\n"
        self.assertEqual(self.parse(body), (["claim: not an entry", "real"], 0))

    def test_unreadable_entries_are_counted(self):
        for body in ('  - claim: *alias\n', '  - claim: !tag text\n', '  - claim: "never closes\n', '  - claim:\n', '  - claim: ""\n',
                     '  - claim: >-\n  - claim: x\n', '  - claim: "bad ' + chr(92) + 'q escape"\n'):
            with self.subTest(body=body):
                texts, unreadable = self.parse(body)
                self.assertGreaterEqual(unreadable, 1, body)

    def test_fa4_an_amended_pass_listed_by_its_first_text(self):
        """FA4: a PASS claim amended before its audit and listed in `claims/plan-*.yaml` by its first text is neither a text left "to dispatch" nor a refused PASS id."""
        led = Led()
        led.registered("c1", T0, OWNER, text="first text", downstream="implement")
        led.add("amended", "c1", T0 + 1, OWNER, text="amended text", reason="r")
        led.add("dispatched", "c1", T0 + 2, OWNER, round=1)
        led.add("reviewer_launched", "c1", T0 + 2, OWNER, round=1, revision=2, launcher="claim-audit-dispatcher", vote=True)
        for i in range(2):
            led.add("verdict", "c1", T0 + 3 + i, OWNER, round=1, revision=2, seat=f"s{i}", verdict="CONFIRM", prompt_ok=True)
        fold = F.fold(led.rows, NOW)
        self.assertEqual((fold.claims["c1"].state, fold.claims["c1"].text), ("PASS", "amended text"))
        self.assertEqual(SG._yaml_claim_gaps(fold, ["first text"]), ([], [], []))
        self.assertEqual(SG._yaml_claim_gaps(fold, ["amended text"]), ([], [], []))
        self.assertEqual(SG._yaml_claim_gaps(fold, ["another claim"]), (["another claim"], [], []))
        root = make_root(["first text"])
        self.addCleanup(shutil.rmtree, root, True)
        res, _specs = call(led, root, typ="implement", prompt="claim_ids: c1")
        self.assertEqual(res["decision"], "allow", res)


class TestClaimsYamlReaderShapes(unittest.TestCase):
    """the shapes that read as a different text, or as no entry, before the fix; each reads exactly or counts unreadable."""

    def parse(self, body):
        return SG._parse_claim_lines(body.splitlines())

    def test_a_continuation_line_loses_its_trailing_comment(self):
        body = "claims:\n  - claim: the cache is\n      bounded by size # why\n    evidence: x\n"
        self.assertEqual(self.parse(body), (["the cache is bounded by size"], 0))
        body = "claims:\n  - claim: the cache is # first\n  - claim: next\n"
        self.assertEqual(self.parse(body), (["the cache is", "next"], 0))
        self.assertEqual(self.parse("claims:\n  - claim: # note\n      the whole text\n"), (["the whole text"], 0))

    def test_text_after_a_comment_is_unreadable_not_a_shorter_text(self):
        body = "claims:\n  - claim: the cache is # why\n      bounded by size\n"
        self.assertEqual(self.parse(body), ([], 1))

    def test_a_blank_line_folds_into_a_plain_scalar_that_goes_on_below_it(self):
        body = "claims:\n  - claim: the cache is\n\n      bounded by size\n    evidence: x\n"
        self.assertEqual(self.parse(body), (["the cache is bounded by size"], 0))
        body = "claims:\n  - claim: alpha\n\n\n  - claim: beta\n"
        self.assertEqual(self.parse(body), (["alpha", "beta"], 0))
        body = "claims:\n  - claim: alpha\n\n    evidence: x\n"
        self.assertEqual(self.parse(body), (["alpha"], 0))

    def test_an_escaped_line_break_of_a_double_quoted_scalar_is_dropped(self):
        bs = chr(92)
        body = 'claims:\n  - claim: "alpha' + bs + '\n      beta"\n'
        self.assertEqual(self.parse(body), (["alphabeta"], 0))
        body = 'claims:\n  - claim: "alpha\n      beta"\n'
        self.assertEqual(self.parse(body), (["alpha beta"], 0))
        body = 'claims:\n  - claim: "alpha ' + bs + '\n      beta"\n'
        self.assertEqual(self.parse(body), (["alpha beta"], 0))

    def test_a_line_that_names_claim_as_a_key_in_a_shape_not_read_is_unreadable(self):
        for body in ('claims:\n  - "claim": quoted key\n', "claims:\n  - 'claim': quoted key\n", 'claims:\n  "claim": top\n',
                     "claims:\n  - {claim: flow item, label: x}\n", "claims: [{claim: one}, {claim: two}]\n", "claims:\n  - [claim: value]\n",
                     "claims:\n  - {\"claim\": quoted flow key}\n"):
            with self.subTest(body=body):
                texts, unreadable = self.parse(body)
                self.assertGreaterEqual(unreadable, 1, body)
                self.assertEqual(texts, [], body)

    def test_a_comment_or_a_word_claim_in_text_is_no_key(self):
        for body in ("# - {claim: x}\nclaims:\n  - claim: real\n", "claims:\n  - claim: the word claim: is in the text\n  - label: claim\n"):
            with self.subTest(body=body):
                texts, unreadable = self.parse(body)
                self.assertEqual(unreadable, 0, body)
        self.assertEqual(self.parse("claims:\n  - claim: real\n  - note: a claim: here\n"), (["real"], 0))

    def test_the_reader_stays_linear(self):
        import time
        body = "claims:\n  - claim: " + "a " * 20000 + "\n" + "\n" * 20000 + "      b\n"
        t0 = time.monotonic()
        self.assertEqual(self.parse(body)[1], 0)
        self.assertLess(time.monotonic() - t0, 5.0)


class TestFilterReadsWhatItMatches(Base):
    """a blocker of the task keeps holding whatever the scalar form of its claim file entry."""

    TEXT = "the task's own claim"

    def deny_for(self, body, blocker_text=None, led=None):
        led = led or TestBlockersScopedToClaimFiles.led(blocker_text or self.TEXT)
        root = make_root_raw(body)
        self.addCleanup(shutil.rmtree, root, True)
        res, _specs = call(led, root, typ="implement")
        return res.get("kind") if res["decision"] == "deny" else res["decision"]

    def test_block_and_wrapped_scalars_hold(self):
        for body in ("claims:\n  - claim: >-\n      the task's own\n      claim\n",
                     "claims:\n  - claim: |\n      the task's own claim\n",
                     "claims:\n  - claim: the task's own\n      claim\n",
                     'claims:\n  - claim: "the task\'s own\n      claim"\n'):
            with self.subTest(body=body):
                self.assertEqual(self.deny_for(body), "step_hold")

    def test_an_escaped_quote_holds(self):
        text = 'say "hi" now'
        body = 'claims:\n  - claim: "say ' + chr(92) + '"hi' + chr(92) + '" now"\n'
        self.assertEqual(self.deny_for(body, text), "step_hold")

    def test_another_tasks_claim_still_holds_nothing_when_every_entry_reads(self):
        self.assertEqual(self.deny_for("claims:\n  - claim: >-\n      a different claim\n"), "step_null_claims")

    def test_an_amended_claim_matches_by_its_first_text_and_by_its_current_text(self):
        led = Led()
        led.fail("c1", 2, T0, OWNER, critical=True, downstream="implement", text="first text")
        led.add("amended", "c1", T0 + 50, OWNER, text="amended text", reason="r")
        for yaml_text, want in (("first text", "step_wait"), ("amended text", "step_wait"), ("another claim", "step_null_claims")):
            with self.subTest(yaml_text=yaml_text):
                res, _specs = call(led, self.root([yaml_text]), typ="implement")
                self.assertEqual((res["decision"], res.get("kind")), ("deny", want), res)

    def test_a_blank_line_a_comment_and_an_escaped_line_break_hold_the_blocker(self):
        """the step gate keeps a blocker whose text the file writes in these forms (reverted, the entry reads as another text and the deny is lost)."""
        bs = chr(92)
        for text, body in ((OWN_TEXT, "claims:\n  - claim: the task's own\n\n      claim\n"),
                           (OWN_TEXT, "claims:\n  - claim: the task's own\n      claim # why\n"),
                           (OWN_TEXT, "claims:\n  - claim: the task's own claim # why\n"),
                           ("alphabeta", 'claims:\n  - claim: "alpha' + bs + '\n      beta"\n')):
            with self.subTest(body=body):
                self.assertEqual(self.deny_for(body, text), "step_hold")

    def test_a_shape_the_reader_cannot_read_switches_the_filter_off(self):
        """a quoted key, a flow item or text after a comment makes the file unreadable: every blocker holds (reverted, the entry is skipped and the filter drops it)."""
        for entry in ('  - "claim": the task\'s own claim\n', "  - 'claim': the task's own claim\n", "  - {claim: the task's own claim}\n",
                      "  - claim: a # c\n      d\n"):
            with self.subTest(entry=entry):
                body = "claims:\n  - claim: a different claim\n" + entry
                self.assertEqual(self.deny_for(body, "a claim of another task"), "step_hold")

    def test_an_unreadable_claim_entry_switches_the_filter_off(self):
        for entry in ("  - claim: *alias\n", "  - claim: !tag text\n", "  - claim:\n", '  - claim: "never closes\n'):
            with self.subTest(entry=entry):
                body = "claims:\n  - claim: a different claim\n" + entry
                self.assertEqual(self.deny_for(body, "a claim of another task"), "step_hold")

    def test_a_claim_file_nobody_can_read_switches_the_filter_off(self):
        root = make_root_raw("claims:\n  - claim: a different claim\n")
        self.addCleanup(shutil.rmtree, root, True)
        with open(os.path.join(root, ".laiath", "tasks", "t1", "claims", "plan-01.yaml"), "wb") as f:
            f.write(b"\xff\xfe\x00bad")
        res, _specs = call(TestBlockersScopedToClaimFiles.led("a claim of another task"), root, typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_hold"), res)

    @staticmethod
    def chain_led(blocker_text="new text", old_text="old text", twice=False):
        """A PASS `c0` (text `old_text`) corrected by the failed claim `c1` (text `blocker_text`), which blocks `implement`; with `twice` a second correction `c2` of `c1`'s successor line."""
        led = Led()
        led.passed("c0", T0, OWNER, text=old_text, critical=True, downstream="implement")
        led.fail("c1", 2, T0 + 20, OWNER, text=blocker_text, supersedes="c0", reason="the pass was wrong")
        return led

    def test_a_superseding_claim_matches_by_the_text_of_its_predecessor(self):
        """the file still lists the superseded PASS's text; the claim that corrects it stays a blocker (reverted, the deny is lost)."""
        led = self.chain_led()
        res, specs = call(led, self.root(["old text"]), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_hold"), res)
        res, _ = call(led, self.root(["new text"]), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_hold"), res)

    def test_a_claim_whose_chain_holds_none_of_the_file_texts_stays_dropped(self):
        res, _ = call(self.chain_led(), self.root(["another claim"]), typ="implement")
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "step_null_claims"), res)

    def test_the_chain_walk_is_capped_and_a_cycle_ends_it(self):
        class C:
            def __init__(self, text, predecessor=None):
                self.text, self.predecessor, self.history = text, predecessor, [{"text": text + " earlier"}]

        cap = S.const("C5_lineage_cap")
        chain = {f"c{i}": C(f"t{i}", f"c{i + 1}") for i in range(cap + 3)}
        got = SG._claim_texts_of(chain["c0"], chain)
        self.assertEqual(got, [S.norm_text(x) for i in range(cap + 1) for x in (f"t{i}", f"t{i} earlier")])
        self.assertNotIn(S.norm_text(f"t{cap + 1}"), got)
        a, b = C("ta", "cb"), C("tb", "ca")
        self.assertEqual(SG._claim_texts_of(a, {"ca": a, "cb": b}), [S.norm_text(x) for x in ("ta", "ta earlier", "tb", "tb earlier")])
        self.assertEqual(SG._claim_texts_of(a), [S.norm_text("ta"), S.norm_text("ta earlier")])        # without the claims: the claim's own texts only
        self.assertEqual(SG._claim_texts_of(C("tz", "missing"), {}), [S.norm_text("tz"), S.norm_text("tz earlier")])

    def test_own_claim_texts_is_none_without_a_readable_claim_list(self):
        self.assertIsNone(SG._own_claim_texts(self.root(None)))
        self.assertIsNone(SG._own_claim_texts(self.root([])))
        self.assertEqual(SG._own_claim_texts(self.root([self.TEXT])), {S.norm_text(self.TEXT)})

    def root(self, claims):
        root = make_root(claims)
        self.addCleanup(shutil.rmtree, root, True)
        return root


if __name__ == "__main__":
    unittest.main()
