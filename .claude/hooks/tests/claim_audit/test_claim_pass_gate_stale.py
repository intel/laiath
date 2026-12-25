#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S7 pass gate (`_claim_pass_gate.pass_gate_decision`) stale-evidence drift and pin:
pre-pin drift removes standing and names the drifted path in `pass_denied`, the first
allowed dispatch citing a standing PASS with `evidence_hash` appends one `pass_pinned`
row, and post-pin drift allows with a drift note naming the drifted path.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_stale.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_stale.py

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

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
OWNER = "s1:a1"
TYP = "kernel-design-impl"
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}
PROVE_UPD = {**PROVE, "CLAIM_GATE_PROVE_UPDATE": "main:Agent,subagent:Agent"}


def _payload(ids=("c1",), prompt=None, typ=TYP, tid="tu1"):
    if prompt is None:
        prompt = "claim_ids: " + ",".join(ids) + "\nimplement the kernel design"
    return {
        "session_id": "s1",
        "tool_name": "Agent",
        "tool_use_id": tid,
        "tool_input": {"subagent_type": typ, "prompt": prompt},
    }


def _pin_rows(specs):
    return [s for s in specs if s[0] == "pass_pinned"]


class TestPassGateStaleEvidence(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"), exist_ok=True)

    def _write(self, rel, body):
        full = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(body)

    def _seed_pass(self, led, cid="c1", rel="src/a.py", body="CAP = 4\n", at=T0):
        self._write(rel, body)
        eh = S.evidence_hashes([rel], self.root)
        led.passed(cid, at, OWNER, downstream=TYP, text=f"claim {cid}", evidence=[rel], evidence_hash=eh)
        return led

    def _call(self, led, ids=("c1",), prompt=None, now=NOW, env=PROVE_UPD, apply=True):
        p = _payload(ids=ids, prompt=prompt)
        res, specs = PG.pass_gate_decision(p, led.rows, F.fold(led.rows, now), now, root=self.root, env=env)
        if apply:
            led.rows = L.pseudo_rows(led.rows, specs, now)
        return res, specs

    def test_drift_before_pin_denied(self):
        led = self._seed_pass(Led(), "c1", "src/a.py", "CAP = 4\n")
        self._write("src/a.py", "CAP = 8\n")

        res, specs = self._call(led, ids=("c1",), apply=False)
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "pass_denied"), res)
        self.assertIn("src/a.py", res["text"])
        self.assertIn("pass ids for " + TYP + ": none", res["text"])
        self.assertEqual(_pin_rows(specs), [])

        # Removing the evidence file before pin also removes standing and names the path.
        led_del = self._seed_pass(Led(), "c2", "src/b.py", "B = 1\n")
        os.remove(os.path.join(self.root, "src/b.py"))
        res_del, specs_del = self._call(led_del, ids=("c2",), apply=False)
        self.assertEqual((res_del["decision"], res_del.get("kind")), ("deny", "pass_denied"), res_del)
        self.assertIn("src/b.py", res_del["text"])
        self.assertEqual(_pin_rows(specs_del), [])

        # Mixed citation: drifted c1 loses standing while un-drifted c3 keeps it and only c3 is pinned.
        led_mix = self._seed_pass(Led(), "c1", "src/a.py", "CAP = 4\n")
        self._seed_pass(led_mix, "c3", "src/c.py", "C = 1\n", at=T0 + 10)
        self._write("src/a.py", "CAP = 12\n")
        res_mix, specs_mix = self._call(led_mix, ids=("c1", "c3"), apply=False)
        self.assertEqual(res_mix["decision"], "allow", res_mix)
        self.assertEqual([(s[0], s[1]) for s in _pin_rows(specs_mix)], [("pass_pinned", "c3")])

    def test_pin_written_once(self):
        # Fallback path: first deny (supplement_fallback) writes no pin; retry allow writes one pass_pinned.
        led_fb = self._seed_pass(Led(), "c1", "src/a.py", "CAP = 4\n")
        res_deny, specs_deny = self._call(led_fb, ids=("c1",), env=PROVE, now=NOW)
        self.assertEqual((res_deny["decision"], res_deny.get("kind")), ("deny", "supplement_fallback"), res_deny)
        self.assertEqual(_pin_rows(specs_deny), [])

        res_allow, specs_allow = self._call(led_fb, ids=("c1",), env=PROVE, now=NOW + 5)
        self.assertEqual(res_allow["decision"], "allow", res_allow)
        self.assertEqual([(s[0], s[1]) for s in _pin_rows(specs_allow)], [("pass_pinned", "c1")])

        # Second allowed call citing c1 writes no second pass_pinned row.
        res_again, specs_again = self._call(led_fb, ids=("c1",), env=PROVE, now=NOW + 10)
        self.assertEqual(res_again["decision"], "allow", res_again)
        self.assertEqual(_pin_rows(specs_again), [])

        # updatedInput path via real L.transact appends exactly one pass_pinned row to the session ledger.
        led_disk = self._seed_pass(Led(), "c1", "src/a.py", "CAP = 4\n")
        self._seed_pass(led_disk, "c2", "src/b.py", "B = 2\n", at=T0 + 10)  # uncited: must not be pinned
        led_disk.passed("c3", T0 + 20, OWNER, downstream=TYP, text="cmd only", evidence=["cmd:pytest -q"], evidence_hash={})
        for row in led_disk.rows:
            L.append(self.root, "s1", row["kind"], row["claim_id"], row["owner"], row["data"], at=row["at"])

        p = _payload(ids=("c1", "c3"))
        res1, _w1 = L.transact(
            self.root, "s1",
            lambda rows, fold: PG.pass_gate_decision(p, rows, fold, NOW, root=self.root, env=PROVE_UPD),
            now=NOW,
        )
        self.assertEqual(res1["decision"], "allow", res1)
        self.assertIsInstance(res1.get("updated_input"), dict)
        rows_after_1, probs1 = L.read_rows(self.root, "s1")
        self.assertEqual(probs1, [])
        pins1 = [r for r in rows_after_1 if r["kind"] == "pass_pinned"]
        self.assertEqual([r["claim_id"] for r in pins1], ["c1"])

        res2, _w2 = L.transact(
            self.root, "s1",
            lambda rows, fold: PG.pass_gate_decision(p, rows, fold, NOW + 10, root=self.root, env=PROVE_UPD),
            now=NOW + 10,
        )
        self.assertEqual(res2["decision"], "allow", res2)
        rows_after_2, probs2 = L.read_rows(self.root, "s1")
        self.assertEqual(probs2, [])
        pins2 = [r for r in rows_after_2 if r["kind"] == "pass_pinned"]
        self.assertEqual([r["claim_id"] for r in pins2], ["c1"])

    def test_drift_after_pin_allowed_with_note(self):
        led = self._seed_pass(Led(), "c1", "src/a.py", "CAP = 4\n")
        res1, specs1 = self._call(led, ids=("c1",), env=PROVE_UPD, now=NOW)
        self.assertEqual(res1["decision"], "allow", res1)
        self.assertEqual([(s[0], s[1]) for s in _pin_rows(specs1)], [("pass_pinned", "c1")])
        self.assertIsNone(res1.get("notes"))

        # Modify evidence after pin: dispatch is allowed, writes no new pin, and carries a drift note.
        self._write("src/a.py", "CAP = 16\n")
        res2, specs2 = self._call(led, ids=("c1",), env=PROVE_UPD, now=NOW + 10)
        self.assertEqual(res2["decision"], "allow", res2)
        self.assertEqual(_pin_rows(specs2), [])
        self.assertIn("src/a.py", " ".join(res2.get("notes") or ()))

        # Pasted-supplement allow path after pin also carries the drift note.
        fold_now = F.fold(led.rows, NOW + 20)
        standing, not_verified = PG.standing_check(fold_now, TYP, ["c1"], root=self.root)
        blk, _cut = R.supplement_block([fold_now.dossier(cid) for cid in standing], not_verified)
        pasted_prompt = "claim_ids: c1\nimplement the kernel design\n\n" + blk
        res3, specs3 = self._call(led, ids=("c1",), prompt=pasted_prompt, env=PROVE, now=NOW + 20)
        self.assertEqual(res3["decision"], "allow", res3)
        self.assertEqual(_pin_rows(specs3), [])
        self.assertIn("src/a.py", " ".join(res3.get("notes") or ()))

        # Fallback allowed_without path after pin also carries the drift note.
        led_fb = self._seed_pass(Led(), "c1", "src/a.py", "CAP = 4\n")
        res_fb_deny, _ = self._call(led_fb, ids=("c1",), env=PROVE, now=NOW)
        self.assertEqual((res_fb_deny["decision"], res_fb_deny.get("kind")), ("deny", "supplement_fallback"))
        res_fb_allow1, specs_fb1 = self._call(led_fb, ids=("c1",), env=PROVE, now=NOW + 5)
        self.assertEqual(res_fb_allow1["decision"], "allow")
        self.assertEqual([(s[0], s[1]) for s in _pin_rows(specs_fb1)], [("pass_pinned", "c1")])

        os.remove(os.path.join(self.root, "src/a.py"))
        res_fb_allow2, specs_fb2 = self._call(led_fb, ids=("c1",), env=PROVE, now=NOW + 10)
        self.assertEqual(res_fb_allow2["decision"], "allow", res_fb_allow2)
        self.assertEqual(_pin_rows(specs_fb2), [])
        self.assertIn("src/a.py", " ".join(res_fb_allow2.get("notes") or ()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
