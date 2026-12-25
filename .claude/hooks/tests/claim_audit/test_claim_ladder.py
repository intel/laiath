#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_ladder.py` (S5): the carrier parser (`parse_carrier`: the first closed `claim-decisions` fence of a text, with window parity,
inline spans, nested and longer fences, indentation, unclosed fences, size caps and every kind of damaged JSON), the selection
(`select` against the model's `select` on random option sets, every malformed class), the record validation (`validate_record`, the
order of the first failure, forged field types, bool where a number or text belongs), the record hash and the claim reference, and the
totality of all of them over hostile input.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_ladder.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_ladder.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ladder as LD  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402

OPT = {"option": "fix-full", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}
BODY = json.dumps({"claim_followups": [{"claim_id": "c1"}]})
VIEW = {"state": "FAIL", "decided": False, "blocking": False, "downstream": None, "irrev": False, "rev_exhausted": False}


def block(body=BODY, ticks="```", info="claim-decisions"):
    return f"{ticks}{info}\n{body}\n{ticks}\n"


def rec(chosen="fix-full", options=None, **kw):
    return {"claim_id": "c1", "options": options if options is not None else [{**OPT, "option": chosen}], "chosen": chosen, **kw}


class TestParse(unittest.TestCase):
    def test_a_block_gives_its_records(self):
        self.assertEqual(LD.parse_carrier("intro\n" + block() + "outro"), ([{"claim_id": "c1"}], None))
        self.assertEqual(LD.parse_carrier(block(ticks="````")), ([{"claim_id": "c1"}], None))
        self.assertEqual(LD.parse_carrier(block(info="claim-decisions json")), ([{"claim_id": "c1"}], None))
        self.assertEqual(LD.parse_carrier(block().replace("\n", "\r\n")), ([{"claim_id": "c1"}], None))
        self.assertEqual(LD.parse_carrier("   " + block().replace("\n", "\n   ", 0)), ([{"claim_id": "c1"}], None))
        self.assertEqual(LD.parse_carrier(block(body=json.dumps({"claim_followups": []}))), ([], None))

    def test_the_first_block_wins_and_other_fences_are_skipped_by_parity(self):
        other = "```python\nprint(1)\n```\n"
        second = block(json.dumps({"claim_followups": [{"claim_id": "c2"}]}))
        self.assertEqual(LD.parse_carrier(other + block() + second)[0], [{"claim_id": "c1"}])
        self.assertEqual(LD.parse_carrier(other + other + second)[0], [{"claim_id": "c2"}])
        self.assertEqual(LD.parse_carrier(other * 3 + block())[0], [{"claim_id": "c1"}])

    def test_a_claim_decisions_line_inside_another_fence_is_no_block(self):
        text = "```text\n```claim-decisions\n" + BODY + "\n```\n```\n"
        self.assertEqual(LD.parse_carrier(text), ([], LD.ABSENT))
        text = "````md\n" + block() + "````\n"
        self.assertEqual(LD.parse_carrier(text), ([], LD.ABSENT))
        text = "~~~\n" + block() + "~~~\n"
        self.assertEqual(LD.parse_carrier(text), ([], LD.ABSENT))              # a tilde fence is a fence (R1-A-5): the quoted block inside is no block

    def test_inline_spans_and_indented_lines_are_no_fences(self):
        self.assertEqual(LD.parse_carrier("see ```claim-decisions``` and ```x```\n" + block())[0], [{"claim_id": "c1"}])
        self.assertEqual(LD.parse_carrier("```claim-decisions``` inline\n" + BODY + "\n"), ([], LD.ABSENT))
        self.assertEqual(LD.parse_carrier("    ```claim-decisions\n" + BODY + "\n    ```\n"), ([], LD.ABSENT))
        self.assertEqual(LD.parse_carrier("```claim-decisions-x\n" + BODY + "\n```\n"), ([], LD.ABSENT))
        self.assertEqual(LD.parse_carrier("```Claim-Decisions\n" + BODY + "\n```\n"), ([], LD.ABSENT))
        self.assertEqual(LD.parse_carrier("``claim-decisions\n" + BODY + "\n``\n"), ([], LD.ABSENT))
        self.assertEqual(LD.parse_carrier("a ``` b\n```claim-decisions\n" + BODY + "\n```\n")[0], [{"claim_id": "c1"}])

    def test_an_unclosed_fence_is_a_shape_problem_and_never_flips_a_later_reading(self):
        self.assertEqual(LD.parse_carrier("```claim-decisions\n" + BODY), ([], LD.SHAPE))
        self.assertEqual(LD.parse_carrier("```python\ncode\n" + block()), ([], LD.ABSENT))      # the python fence swallows the rest
        self.assertEqual(LD.parse_carrier(block() + "```python\nunclosed"), ([{"claim_id": "c1"}], None))

    def test_damaged_blocks_are_shape_problems(self):
        for body in ("{not json", "", "[]", "5", "null", '"x"', '{"claim_followups": 3}', '{"claim_followups": {}}', '{"other": []}',
                     "[" * 100000, "1" * 100000, '{"claim_followups": [1e999999999999]}'[:-5], "\x00"):
            res = LD.parse_carrier(block(body))
            self.assertEqual(res, ([], LD.SHAPE), body[:30])
        self.assertEqual(LD.parse_carrier(block('{"claim_followups": [1, "x", null, [], {"a": 1}]}'))[0], [1, "x", None, [], {"a": 1}])
        big = json.dumps({"claim_followups": ["x" * LD.BLOCK_MAX_CHARS]})
        self.assertEqual(LD.parse_carrier(block(big)), ([], LD.SHAPE))

    def test_a_closing_fence_with_an_info_string_does_not_close(self):
        # R1-C-2 (a): a closer is a fence line with no info string; one that carries text is content of the block
        self.assertEqual(LD.parse_carrier("```claim-decisions\n" + BODY + "\n```json\n"), ([], LD.SHAPE))
        self.assertEqual(LD.parse_carrier("```claim-decisions\n" + BODY + "\n```json\n```\n"), ([], LD.SHAPE))     # the body then holds the stray line
        self.assertEqual(LD.parse_carrier("~~~claim-decisions\n" + BODY + "\n~~~x\n"), ([], LD.SHAPE))

    def test_an_inline_span_line_is_no_opening_fence(self):
        # R1-C-2 (b): a backtick line whose info string holds a backtick is an inline span; read as a fence it would swallow the block
        self.assertEqual(LD.parse_carrier("```x``` y\n" + block())[0], [{"claim_id": "c1"}])
        self.assertEqual(LD.parse_carrier("````a```` b\n" + block())[0], [{"claim_id": "c1"}])
        self.assertEqual(LD.parse_carrier("~~~ a ` b\n" + block())[1], LD.ABSENT)         # a tilde fence takes any info string, backticks included

    def test_tilde_fences_open_close_and_quote(self):
        # R1-A-5: the tilde is a fence character everywhere the backtick is
        self.assertEqual(LD.parse_carrier(block(ticks="~~~"))[0], [{"claim_id": "c1"}])
        self.assertEqual(LD.parse_carrier(block(ticks="~~~~"))[0], [{"claim_id": "c1"}])
        self.assertEqual(LD.parse_carrier("~~~md\n" + block() + "~~~\n" + block(json.dumps({"claim_followups": [{"claim_id": "c2"}]})))[0], [{"claim_id": "c2"}])
        # a closer has the opening's character and at least its count: three tildes do not close four, a backtick line does not close a tilde fence
        self.assertEqual(LD.parse_carrier("~~~~claim-decisions\n" + BODY + "\n~~~\n"), ([], LD.SHAPE))
        self.assertEqual(LD.parse_carrier("~~~claim-decisions\n" + BODY + "\n```\n"), ([], LD.SHAPE))
        self.assertEqual(LD.parse_carrier("```claim-decisions\n" + BODY + "\n~~~\n"), ([], LD.SHAPE))
        self.assertEqual(LD.parse_carrier("```claim-decisions\n" + BODY + "\n``\n"), ([], LD.SHAPE))
        self.assertEqual(LD.parse_carrier("```claim-decisions\n" + BODY + "\n`````\n")[0], [{"claim_id": "c1"}])             # longer closes

    def test_the_size_caps_stand_at_their_boundary(self):
        # R1-C-4: SCAN_MAX_CHARS is a bound on the whole text, BLOCK_MAX_CHARS on the body, OPTIONS_MAX on the option list; the boundary
        # tests below follow the constants, so the values are pinned here
        self.assertEqual((LD.SCAN_MAX_CHARS, LD.BLOCK_MAX_CHARS, LD.OPTIONS_MAX), (8_000_000, 262_144, 200))
        pad = "x" * (LD.SCAN_MAX_CHARS - len(block()))
        self.assertEqual(LD.parse_carrier(pad + "\n" + block()[:0])[1], LD.ABSENT)
        edge = block()
        text = edge + "p" * (LD.SCAN_MAX_CHARS - len(edge))
        self.assertEqual(len(text), LD.SCAN_MAX_CHARS)
        self.assertEqual(LD.parse_carrier(text)[0], [{"claim_id": "c1"}])                  # exactly the cap is still read
        self.assertEqual(LD.parse_carrier(text + "p"), ([], LD.ABSENT))                   # one over is not
        fill = LD.BLOCK_MAX_CHARS - len(json.dumps({"claim_followups": [""]}))
        body = json.dumps({"claim_followups": ["y" * fill]})
        self.assertEqual(len(body), LD.BLOCK_MAX_CHARS)
        self.assertIsNone(LD.parse_carrier(block(body))[1])                                 # exactly the cap is a block
        self.assertEqual(LD.parse_carrier(block(body[:-2] + 'y"]}'))[1], LD.SHAPE)          # one over is a shape problem
        opts = [{**OPT, "option": "fix-full"}] * LD.OPTIONS_MAX
        self.assertEqual(LD.validate_record(rec(options=opts + [opts[0]]), VIEW)["why"], "record_shape")      # one over the options cap
        self.assertEqual(LD.validate_record(rec(options=opts), VIEW)["why"], "duplicate_option")               # at the cap the duplicate check is reached

    def test_every_input_type_and_size_is_total(self):
        for text in (None, 5, [], {}, b"```claim-decisions", "", "\x00" * 10, "```" * 50000, "\n" * 100000, "```claim-decisions\n" * 5000):
            r = LD.parse_carrier(text)
            self.assertEqual(r[0] if r[1] else None, [] if r[1] else None)
        self.assertEqual(LD.parse_carrier("x" * (LD.SCAN_MAX_CHARS + 1) + block()), ([], LD.ABSENT))
        rng = random.Random(7)
        pieces = ["```", "`", "claim-decisions", "\n", " ", "{", "}", '"claim_followups"', ":", "[", "]", "````", "~~~", "\r", "x", " ", "﻿"]
        for _ in range(3000):
            text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 40)))
            recs, problem = LD.parse_carrier(text)
            self.assertIn(problem, (None, LD.ABSENT, LD.SHAPE))
            self.assertIsInstance(recs, list)


def random_options(rng):
    if rng.random() < 0.7:
        picked = rng.sample(list(M.OPTIONS), rng.randint(1, len(M.OPTIONS)))
        return [{"option": n, "risk": rng.choice(["LOW", "MED", "HIGH"]), "income": rng.choice(["FULL", "PARTIAL", "NONE"]),
                 "cost": rng.choice(["S", "M", "L"]), "reversible": rng.choice([True, False])} for n in picked]
    names = list(M.OPTIONS) + ["fix", "", None, 3]
    out = []
    for _ in range(rng.randint(0, 5)):
        o = {"option": rng.choice(names), "risk": rng.choice(["LOW", "MED", "HIGH", "low", None]), "income": rng.choice(["FULL", "PARTIAL", "NONE", "ALL"]),
             "cost": rng.choice(["S", "M", "L", "XL", 1]), "reversible": rng.choice([True, False, True, 1, "yes", None])}
        if rng.random() < 0.05:
            del o[rng.choice(list(o))]
        out.append(o)
    if rng.random() < 0.03:
        out.append(rng.choice([1, "x", None]))
    return out


class TestSelect(unittest.TestCase):
    def test_select_agrees_with_the_model_on_random_option_sets(self):
        rng = random.Random(11)
        kinds = {}
        for _ in range(6000):
            options = random_options(rng)
            irrev, blocks, down = rng.random() < 0.3, rng.random() < 0.4, rng.random() < 0.6
            try:
                want = M.select([{**o} if isinstance(o, dict) else o for o in options], irrev, blocks, down)
            except (AttributeError, KeyError, TypeError, ValueError):
                want = None
            got = LD.select(options, irrev, blocks, down)
            kinds[got[0]] = kinds.get(got[0], 0) + 1
            if want is not None and not any(not isinstance(o, dict) for o in options):
                self.assertEqual(got, tuple(want), (options, irrev, blocks, down))
            self.assertIn(got[0], ("malformed", "winner", "hold-step"))
        self.assertTrue(all(kinds.get(k, 0) > 50 for k in ("malformed", "winner", "hold-step")), kinds)

    def test_the_order_is_income_risk_cost_name_and_high_never_wins(self):
        o = lambda n, r="LOW", i="FULL", c="S", rev=True: {"option": n, "risk": r, "income": i, "cost": c, "reversible": rev}   # noqa: E731
        self.assertEqual(LD.select([o("fix-staged"), o("fix-full")], False, False), ("winner", "fix-full"))
        self.assertEqual(LD.select([o("fix-full", i="PARTIAL"), o("defer", i="FULL", r="MED")], False, False), ("winner", "defer"))
        self.assertEqual(LD.select([o("fix-full", r="MED"), o("defer", c="L")], False, False), ("winner", "defer"))
        self.assertEqual(LD.select([o("fix-full", c="M"), o("defer", c="S")], False, False), ("winner", "defer"))
        self.assertEqual(LD.select([o("fix-full", r="HIGH")], False, False, False), ("malformed", "no_eligible"))
        self.assertEqual(LD.select([o("fix-full", r="HIGH")], False, False, True), ("hold-step", None))
        self.assertEqual(LD.select([o("fix-full", rev=False), o("fix-staged", i="NONE")], True, False), ("winner", "fix-staged"))
        self.assertEqual(LD.select([o("fix-full", rev=False)], False, False), ("winner", "fix-full"))
        self.assertEqual(LD.select([o("contain"), o("fix-full", r="MED")], False, True), ("winner", "fix-full"))
        self.assertEqual(LD.select([o("contain"), o("defer")], False, True, True), ("hold-step", None))

    def test_every_malformed_class_and_bool_as_value(self):
        o = {**OPT}
        for options, why in (([], "empty"), (None, "empty"), ("x", "empty"), ({}, "empty"), ([{**o, "option": "x"}], "option"), ([{**o, "option": 1}], "option"),
                             ([{**o, "option": True}], "option"), ([o, {**o, "cost": "M"}], "duplicate"), ([{**o, "risk": "x"}], "enum"),
                             ([{**o, "income": True}], "enum"), ([{**o, "cost": 0}], "enum"), ([{**o, "reversible": 1}], "reversible"),
                             ([{**o, "reversible": "true"}], "reversible"), ([[1]], "option"), ([None], "option")):
            self.assertEqual(LD.select(options, False, False), ("malformed", why), options)


class TestValidate(unittest.TestCase):
    def v(self, record, **view):
        return LD.validate_record(record, {**VIEW, **view})

    def test_an_accepted_record_carries_what_the_decision_row_needs(self):
        out = self.v(rec())
        self.assertEqual((out["why"], out["chosen"], out["winner"], out["accepted_risk"], out["forced"], out["dtype"]),
                         (None, "fix-full", "fix-full", False, False, None))
        self.assertEqual(out["options"], [OPT])
        out = self.v(rec(options=[{**OPT, "risk": "MED"}], containment="  watched  "), blocking=True)
        self.assertEqual((out["why"], out["accepted_risk"], out["containment"]), (None, True, "watched"))
        out = self.v(rec("hold-step", options=[{**OPT, "risk": "HIGH"}], downstream_type="d"), downstream="d")
        self.assertEqual((out["why"], out["forced"], out["dtype"], out["chosen"]), (None, True, "d", "hold-step"))
        out = self.v(rec("contain", options=[{**OPT, "option": "contain"}], containment="c" * 5000, revisit="r"), blocking=True)
        self.assertEqual(len(out["containment"]), S.const("supplement_item_max_chars"))

    def test_the_first_failure_decides_the_why_in_the_order_of_the_model(self):
        cases = [
            (rec(), {"state": "REGISTERED"}, "not_decidable"),
            (rec(), {"state": "PASS"}, "not_decidable"),
            (rec(), {"decided": True}, "already_decided"),
            (rec(options="x"), {}, "record_shape"),
            (rec(options=[1]), {}, "record_shape"),
            (rec(options=[]), {}, "empty_options"),
            (rec(options=[{**OPT, "option": "q"}]), {}, "option_name"),
            (rec(options=[OPT, {**OPT, "cost": "L"}]), {}, "duplicate_option"),
            (rec(options=[{**OPT, "risk": "x"}]), {}, "enum_value"),
            (rec(options=[{**OPT, "reversible": 0}]), {}, "reversible_type"),
            (rec(options=[{**OPT, "risk": "HIGH"}]), {}, "no_eligible"),
            ({**rec(), "chosen": "defer"}, {}, "chosen_missing"),
            (rec("fix-staged", options=[OPT, {**OPT, "option": "fix-staged", "cost": "M"}]), {}, "winner_mismatch"),
            (rec("hold-step", options=[{**OPT, "option": "hold-step"}]), {}, "hold_step_type"),          # absent type and no downstream
            (rec("hold-step", options=[{**OPT, "option": "hold-step"}], downstream_type="e"), {"downstream": "d"}, "hold_step_type"),
            (rec(options=[{**OPT, "risk": "MED"}]), {}, "med_no_containment"),
            (rec("contain", options=[{**OPT, "option": "contain"}]), {"blocking": True}, "containment_required"),
            (rec("contain", options=[{**OPT, "option": "contain"}], containment="c", revisit=" "), {"blocking": True}, "containment_required"),
            ("x", {}, "record_shape"), (None, {}, "record_shape"), ([], {}, "record_shape"), (5, {}, "record_shape"),
        ]
        for record, view, why in cases:
            self.assertEqual(self.v(record, **view)["why"], why, (record, view))
        self.assertIsNone(self.v(rec("contain", options=[{**OPT, "option": "contain"}]))["why"])        # not blocking: no text needed
        self.assertEqual(self.v(rec("contain", options=[{**OPT, "option": "contain"}, {**OPT, "risk": "MED", "income": "PARTIAL"}], containment="c",
                                    revisit="r"), blocking=True, downstream="d")["why"], "winner_mismatch")   # excluded when it blocks the target
        self.assertIsNone(self.v(rec("contain", options=[{**OPT, "option": "contain"}], containment="c", revisit="r"),
                                 blocking=True, downstream="d", rev_exhausted=True)["why"])

    def test_forged_types_never_raise_and_never_accept(self):
        rng = random.Random(3)
        junk = [None, True, False, 0, 1, -1, 10 ** 40, 1.5, float("nan"), float("inf"), "", " ", "x", [], {}, [None], {"a": 1}, ["fix-full"]]
        for _ in range(4000):
            r = {"claim_id": rng.choice(junk), "options": rng.choice(junk + [[{"option": rng.choice(junk), "risk": rng.choice(junk), "income": rng.choice(junk),
                                                                                "cost": rng.choice(junk), "reversible": rng.choice(junk)}]]),
                 "chosen": rng.choice(junk + ["fix-full"]), "containment": rng.choice(junk), "revisit": rng.choice(junk),
                 "downstream_type": rng.choice(junk)}
            view = {"state": rng.choice(["FAIL", "PASS", "x", None]), "decided": rng.choice(junk), "blocking": rng.choice(junk),
                    "downstream": rng.choice([None, "d", "", 5]), "irrev": rng.choice(junk), "rev_exhausted": rng.choice(junk)}
            out = LD.validate_record(r, view)
            if out["why"] is None:
                self.assertIn(out["chosen"], ("fix-full", "fix-staged", "contain", "defer", "hold-step"))
                self.assertTrue(all(isinstance(o["reversible"], bool) for o in out["options"]))
            self.assertIsInstance(LD.rec_hash(r), str)
            LD.claim_ref(r)

    def test_rec_hash_and_claim_ref(self):
        a, b = {"x": 1, "y": [1, 2]}, {"y": [1, 2], "x": 1}
        self.assertEqual(LD.rec_hash(a), LD.rec_hash(b))
        self.assertNotEqual(LD.rec_hash(a), LD.rec_hash({"x": 1, "y": [2, 1]}))
        self.assertEqual(len(LD.rec_hash(a)), 16)
        for weird in (float("nan"), object(), {1, 2}, b"x", lambda: 1, [[[[]]]] * 10, {"a": {"b": None}}):
            self.assertEqual(len(LD.rec_hash(weird)), 16)
        deep = []
        for _ in range(100000):
            deep = [deep]
        self.assertEqual(len(LD.rec_hash(deep)), 16)
        self.assertEqual(LD.claim_ref({"claim_id": " c1 "}), "c1")
        for bad in (None, 5, "", "  ", "c\x00", "c" * 129, [], {}, {"claim_id": 5}, {"claim_id": ["c1"]}, {"claim_id": True}, "c1", [{"claim_id": "c1"}]):
            self.assertIsNone(LD.claim_ref(bad))


class TestRoundOneSurvivors(unittest.TestCase):
    """R1-C-2: the edges of the parser, the hash, the reference and the selection that the other tests did not pin."""

    def test_first_block_edges(self):
        self.assertEqual(LD._first_block(5), (None, False))
        self.assertEqual(LD._first_block("x" * (LD.SCAN_MAX_CHARS + 1)), (None, False))
        self.assertEqual(LD._first_block("no fence here"), (None, False))
        self.assertEqual(LD._first_block("```python\nx\n```\n"), (None, False))
        self.assertEqual(LD._first_block("```claim-decisions\n```\n"), ("", True))                    # a closer right after the opener
        self.assertEqual(LD._first_block("```claim-decisions\nx"), ("x", False))

    def test_the_claim_reference_holds_128_characters_and_no_more(self):
        self.assertEqual(LD.claim_ref({"claim_id": "c" * 128}), "c" * 128)
        self.assertIsNone(LD.claim_ref({"claim_id": "c" * 129}))

    def test_the_record_hash_keeps_non_ascii_text_apart(self):
        self.assertNotEqual(LD.rec_hash({"a": "\u00e9"}), LD.rec_hash({"a": "\u00e8"}))
        self.assertNotEqual(LD.rec_hash({"a": "\u00e9"}), LD.rec_hash({"a": "?"}))

    def test_select_with_nothing_eligible_holds_the_step_unless_told_there_is_none(self):
        high = [{**OPT, "risk": "HIGH"}]
        self.assertEqual(LD.select(high, False, False), ("hold-step", None))
        self.assertEqual(LD.select(high, False, False, has_downstream=False), ("malformed", "no_eligible"))

    def test_a_refused_record_reports_no_accepted_risk_and_no_forced_choice(self):
        out = LD.validate_record(rec(), {**VIEW, "decided": True})
        self.assertEqual(out["why"], "already_decided")
        self.assertIs(out["accepted_risk"], False)
        self.assertIs(out["forced"], False)
        self.assertEqual((out["containment"], out["revisit"], out["options"], out["dtype"]), ("", "", [], None))


if __name__ == "__main__":
    unittest.main()
