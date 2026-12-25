#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_register` stamper and discovery invariants: nested labels never anchor, duplicate labels and conflicting `claim_id`s fail safely, equal `claim_id` is a no-op, label-less round-trip exempts synthetic labels, and `task_claim_files` discovers `own` vs `null` claim files.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_register_stamp_nested.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_register_stamp_nested.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_register as CR  # noqa: E402
import _hook_errors as HE  # noqa: E402


AMEND_REFUSAL = ("entry 1: the amendment mapping cannot be read; write it in block form: "
                 "'amendment:' then an indented 'reason: <text>' line")
WITHDRAW_REFUSAL = ("entry 1: the withdraw mapping cannot be read; write it in block form: "
                    "'withdraw:' then an indented 'reason: <text>' line")


class TestStampNestedAndConflicts(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "claims"))

    def test_nested_label_never_anchors_and_nested_claim_id_untouched(self):
        text_am = (
            "claims:\n"
            "  - claim: Top premise holds\n"
            "    label: top-lbl\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    amendment:\n"
            "      reason: refined\n"
            "      label: nested-lbl\n"
            "      claim_id: c99\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )
        # Matching only the nested label does not stamp anything
        self.assertEqual(CR.stamp_yaml_claim_ids(text_am, {"nested-lbl": "c1"}), text_am)
        # Matching the top-level label inserts top-level claim_id at first-key indent, leaving nested keys untouched
        stamped = CR.stamp_yaml_claim_ids(text_am, {"top-lbl": "c5"})
        self.assertIsNotNone(stamped)
        self.assertIn("    label: top-lbl\n    claim_id: c5\n", stamped)
        self.assertIn("      label: nested-lbl\n      claim_id: c99\n", stamped)

        # Even without a top-level label line, a nested `label:` under an unknown block cannot anchor `yaml_entries` or `stamp_yaml_claim_ids`
        text_meta = (
            "claims:\n"
            "  - claim: Another premise holds\n"
            "    meta:\n"
            "      label: nested-only\n"
            "      claim_id: c88\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )
        entries, probs = CR.yaml_entries(text_meta)
        self.assertEqual(probs, [])
        syn_lbl = entries[0]["label"]
        self.assertRegex(syn_lbl, r"^claim-1-[0-9a-f]{8}$")
        self.assertEqual(CR.stamp_yaml_claim_ids(text_meta, {"nested-only": "c2"}), text_meta)
        stamped_meta = CR.stamp_yaml_claim_ids(text_meta, {syn_lbl: "c2"})
        self.assertIsNotNone(stamped_meta)
        self.assertIn("  - claim: Another premise holds\n    claim_id: c2\n", stamped_meta)
        self.assertIn("      claim_id: c88\n", stamped_meta)

    def test_duplicate_label_conflict_and_labelless_table(self):
        one_tpl = (
            "claims:\n"
            "  - claim: Cache cap is bounded\n"
            "    label: cap-lbl\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )
        dup_text = (
            "claims:\n"
            "  - claim: First claim\n"
            "    label: dup-lbl\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
            "  - claim: Second claim\n"
            "    label: dup-lbl\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )
        existing_c1 = one_tpl.replace("    label: cap-lbl\n", "    label: cap-lbl\n    claim_id: c1\n")
        labelless = (
            "claims:\n"
            "  - claim: Labelless premise holds\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )

        # Table rows: (name, yaml_text, pairs_dict, expect_none, expect_conflict, expect_changed, check_fn)
        def _check_labelless(out):
            orig_lines = labelless.splitlines()
            out_lines = out.splitlines()
            self.assertEqual(len(out_lines), len(orig_lines) + 1)
            self.assertEqual(out_lines[0], orig_lines[0])
            self.assertEqual(out_lines[1], orig_lines[1])
            self.assertEqual(out_lines[2], "    claim_id: c7")
            self.assertEqual(out_lines[3:], orig_lines[2:])

        labelless_lbl = CR.yaml_entries(labelless)[0][0]["label"]
        cases = [
            ("duplicate-label", dup_text, {"dup-lbl": "c1"}, True, False, False, None),
            ("conflict-id", existing_c1, {"cap-lbl": "c9"}, True, True, False, None),
            ("equal-id-noop", existing_c1, {"cap-lbl": "c1"}, False, False, False, lambda out: self.assertEqual(out, existing_c1)),
            ("labelless-stamp", labelless, {labelless_lbl: "c7"}, False, False, True, _check_labelless),
        ]
        for name, ytext, lmap, exp_none, exp_conflict, exp_changed, fn in cases:
            with self.subTest(name=name):
                err_log = os.path.join(self.root, f"err-{name}.jsonl")
                batch_path = os.path.join(self.root, ".laiath", "tasks", "t1", "claims", f"plan-{name}.yaml")
                with open(batch_path, "w", encoding="utf-8") as f:
                    f.write(ytext)
                with mock.patch.dict(os.environ, {"LAIATH_HOOK_ERROR_LOG": err_log}):
                    out = CR.stamp_yaml_claim_ids(ytext, lmap)
                    ok = CR.persist_batch(self.root, batch_path, list(lmap.items()))
                if exp_none:
                    self.assertIsNone(out)
                    self.assertFalse(ok)
                    with open(batch_path, encoding="utf-8") as f:
                        self.assertEqual(f.read(), ytext)
                else:
                    self.assertIsNotNone(out)
                    self.assertTrue(ok)
                    if exp_changed:
                        self.assertNotEqual(out, ytext)
                    else:
                        self.assertEqual(out, ytext)
                if exp_conflict:
                    with open(err_log, encoding="utf-8") as f:
                        recs = [json.loads(ln) for ln in f if ln.strip()]
                    self.assertTrue(any(
                        "stamp-id-conflict" in r.get("msg", "")
                        and "cap-lbl" in r.get("msg", "")
                        and "c1" in r.get("msg", "")
                        and "c9" in r.get("msg", "")
                        for r in recs
                    ), recs)
                elif not exp_none:
                    self.assertFalse(os.path.exists(err_log))
                if fn is not None:
                    fn(out)

    def test_labelless_round_trip_tolerates_absent_label_after_stamp(self):
        labelless = (
            "claims:\n"
            "  - claim: Labelless premise holds\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )
        orig_yaml_entries = CR.yaml_entries

        def fake_entries(txt):
            entries, probs = orig_yaml_entries(txt)
            if not probs:
                for e in entries:
                    if e.get("claim_id"):
                        e.pop("label", None)
            return entries, probs

        labelless_lbl = orig_yaml_entries(labelless)[0][0]["label"]
        with mock.patch.object(CR, "yaml_entries", side_effect=fake_entries):
            out = CR.stamp_yaml_claim_ids(labelless, {labelless_lbl: "c4"})
        self.assertIsNotNone(out)
        self.assertIn("    claim_id: c4\n", out)

        # Contrast: an entry with an explicit written `label:` still enforces label equality on round-trip
        written = (
            "claims:\n"
            "  - claim: Labeled premise holds\n"
            "    label: real-lbl\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )

        def bad_label_entries(txt):
            entries, probs = orig_yaml_entries(txt)
            if not probs and "claim_id:" in txt:
                entries[0]["label"] = "mutated-lbl"
            return entries, probs

        with mock.patch.object(CR, "yaml_entries", side_effect=bad_label_entries):
            self.assertIsNone(CR.stamp_yaml_claim_ids(written, {"real-lbl": "c4"}))

    def test_task_claim_files_own_vs_null(self):
        tdir = os.path.join(self.root, ".laiath", "tasks", "t2")
        cdir = os.path.join(tdir, "claims")
        os.makedirs(cdir)
        for name in ("plan-a.yaml", "plan-b.yaml", "check-1.yaml", "red-team-1.yaml", ".hidden.yaml", "notes.txt"):
            with open(os.path.join(cdir, name), "w", encoding="utf-8") as f:
                f.write("claims: []\n")
        # Legacy top-level file is ignored by task_claim_files
        retired_top_yaml = "cl" + "aims.yaml"
        with open(os.path.join(tdir, retired_top_yaml), "w", encoding="utf-8") as f:
            f.write("claims: []\n")
        own = [os.path.basename(p) for p in CR.task_claim_files(self.root, ".laiath/tasks/t2", "own")]
        null = [os.path.basename(p) for p in CR.task_claim_files(self.root, ".laiath/tasks/t2", "null")]
        self.assertEqual(own, ["check-1.yaml", "plan-a.yaml", "plan-b.yaml", "red-team-1.yaml"])
        self.assertEqual(null, ["plan-a.yaml", "plan-b.yaml"])
        # Traversal / invalid paths return empty
        self.assertEqual(CR.task_claim_files(self.root, "../t2", "own"), [])
        self.assertEqual(CR.task_claim_files(self.root, "/etc", "own"), [])

    def test_amendment_addresses_inline_and_invalid(self):
        base = (
            "claims:\n"
            "  - claim: Amended premise holds\n"
            "    label: am-lbl\n"
            "    claim_kind: design_premise\n"
            "    criticality: routine\n"
            "    irreversible_downstream: false\n"
            "    downstream_agent: implement\n"
            "    amendment:\n"
            "      reason: refined per findings\n"
            "      addresses: {addr_expr}\n"
            "    evidence:\n"
            "      - cmd: pytest -q\n"
        )
        valid_cases = [
            ("empty", "[]", []),
            ("empty-space-comment", "[  ] # none", []),
            ("mixed-inline", '[x, "y"]', ["x", "y"]),
            ("quoted-specials", "['f1,a', \"f2]b\", \"it's#1\", f3] # ok", ["f1,a", "f2]b", "it's#1", "f3"]),
        ]
        for name, expr, want in valid_cases:
            with self.subTest(valid=name):
                ytext = base.replace("{addr_expr}", expr)
                entries, probs = CR.yaml_entries(ytext)
                self.assertEqual(probs, [], ytext)
                self.assertEqual(entries[0]["amendment"], {"reason": "refined per findings", "addresses": want})
                stamped = CR.stamp_yaml_claim_ids(ytext, {"am-lbl": "c5"})
                self.assertIsNotNone(stamped)
                self.assertIn("    claim_id: c5\n", stamped)
                rt_entries, rt_probs = CR.yaml_entries(stamped)
                self.assertEqual(rt_probs, [])
                self.assertEqual(rt_entries[0]["amendment"]["addresses"], want)

        invalid_cases = [
            ("scalar", "not-a-list"),
            ("unclosed-bracket", "[x"),
            ("trailing-comma", "[x, ]"),
            ("leading-comma", "[, x]"),
            ("nested-list", "[x, [y]]"),
            ("nested-map", "[x, {k: v}]"),
            ("trailing-garbage", "[x] extra"),
            ("unclosed-quote", '["x]'),
            ("quote-trailing-token", '["x" bad]'),
            ("alias-item", "[*a]"),
            ("comment-swallows-close", "[x # y]"),
        ]
        for name, expr in invalid_cases:
            with self.subTest(invalid=name):
                ytext = base.replace("{addr_expr}", expr)
                entries, probs = CR.yaml_entries(ytext)
                self.assertEqual(entries, [])
                self.assertEqual(probs, [AMEND_REFUSAL])
                self.assertIsNone(CR.stamp_yaml_claim_ids(ytext, {"am-lbl": "c5"}))

        self.assertIsNone(CR._parse_inline_list(None))
        self.assertIsNone(CR._parse_inline_list(123))


if __name__ == "__main__":
    unittest.main(verbosity=2)
