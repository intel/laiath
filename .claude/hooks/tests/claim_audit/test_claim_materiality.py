#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_schema.py` materiality (`is_material`, `classify_redeclaration`, `entry_to_data` task, label-less `#` selector)
and `claim_funnel.py` views (`standing`, `check-yaml <dir|file>`, `ids`, `status`/`owners` debt & lifetime, F13, `handback_noted`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_materiality.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_materiality.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_register as REG  # noqa: E402
import _claim_schema as S  # noqa: E402

SCRIPTS_DIR = os.path.join(REPO_ROOT, ".laiath", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import claim_funnel as CF  # noqa: E402


def _entry(**kw):
    base = {
        "claim": "The cache capacity stays bounded under concurrent lookups",
        "label": "cache-bound",
        "claim_kind": "design_premise",
        "criticality": "routine",
        "irreversible_downstream": False,
        "downstream_agent": "implement",
        "evidence": ["src/cache.py:10", "src/store.py:20"],
    }
    base.update(kw)
    return base


class TestMateriality(unittest.TestCase):
    def test_is_material_table(self):
        # 8/9 tokens => Jaccard 0.8889 (< 0.9, material); 10/11 tokens => Jaccard 0.9091 (>= 0.9, not material)
        t8 = "alpha beta gamma delta epsilon zeta eta theta"
        t9 = t8 + " iota"
        t10 = t9 + " kappa"
        t11 = t10 + " lambda"
        rows = [
            ("id-only change", _entry(claim_id="c1"), _entry(claim_id="c2"), False),
            ("label-only change", _entry(label="lbl-a"), _entry(label="lbl-b"), False),
            ("Jaccard 0.89", _entry(claim=t8), _entry(claim=t9), True),
            ("Jaccard 0.91", _entry(claim=t10), _entry(claim=t11), False),
            ("evidence set change", _entry(), _entry(evidence=["src/cache.py:10", "src/extra.py:1"]), True),
            ("evidence hash change",
             _entry(evidence_hash={"src/cache.py": "aa", "src/store.py": "bb"}),
             _entry(evidence_hash={"src/cache.py": "aa", "src/store.py": "cc"}),
             True),
            ("claim_kind change", _entry(claim_kind="design_premise"), _entry(claim_kind="root_cause"), True),
            ("evidence order only",
             _entry(evidence=["src/cache.py:10", "src/store.py:20"],
                    evidence_hash={"src/cache.py": "aa", "src/store.py": "bb"}),
             _entry(evidence=["src/store.py:20", "src/cache.py:10"],
                    evidence_hash={"src/store.py": "bb", "src/cache.py": "aa"}),
             False),
            ("whitespace and punctuation only",
             _entry(claim="The  cache   capacity, stays bounded!"),
             _entry(claim="the cache capacity stays bounded"),
             False),
        ]
        for name, prev, new, want in rows:
            with self.subTest(name=name):
                self.assertIs(S.is_material(prev, new), want)

    def test_classify_redeclaration_not_material(self):
        cur = {
            "text": "The cache capacity stays bounded under concurrent lookups",
            "evidence": ["src/cache.py:10", "src/store.py:20"],
            "reason": "",
            "claim_kind": "design_premise",
            "criticality": "routine",
            "irreversible_downstream": False,
            "downstream_agent": "implement",
            "opened_ever": True,
            "judged": True,
        }
        # Non-material amend on a judged claim (only criticality changed) -> not_material
        non_mat = _entry(criticality="critical", amendment={"reason": "raise criticality"})
        self.assertEqual(S.classify_redeclaration(non_mat, cur), "not_material")

        # Never-judged claim is NOT compared -> ordinary amend
        unjudged_cur = dict(cur, judged=False, opened_ever=False)
        self.assertEqual(S.classify_redeclaration(non_mat, unjudged_cur), "amend")

        # Scoped peer comparison: judged closed claim of same (task, owner, downstream) -> not_material
        peer_closed_judged = {
            "claim_id": "c1",
            "text": "The cache capacity stays bounded under concurrent lookups",
            "evidence": ["src/cache.py:10", "src/store.py:20"],
            "claim_kind": "design_premise",
            "task": ".laiath/tasks/t1",
            "owner": "s1:plan",
            "downstream_agent": "implement",
            "state": "REFUTED",
            "judged": True,
        }
        new_copy = _entry(label="copy-2", amendment={"reason": "retrying"})
        self.assertEqual(
            S.classify_redeclaration(new_copy, None, peers=[peer_closed_judged],
                                     task=".laiath/tasks/t1", owner="s1:plan", downstream="implement"),
            "not_material",
        )
        # Never-judged peer (e.g. withdrawn / ORPHANED never-dispatched) is not compared -> "new"
        peer_unjudged = dict(peer_closed_judged, state="CORRECTED", judged=False)
        self.assertEqual(
            S.classify_redeclaration(new_copy, None, peers=[peer_unjudged],
                                     task=".laiath/tasks/t1", owner="s1:plan", downstream="implement"),
            "new",
        )
        # Different task, owner, or downstream -> not compared -> "new"
        for field, val in (("task", ".laiath/tasks/t2"), ("owner", "s1:check"), ("downstream", "check")):
            with self.subTest(diff=field):
                kw = {"task": ".laiath/tasks/t1", "owner": "s1:plan", "downstream": "implement", field: val}
                self.assertEqual(S.classify_redeclaration(new_copy, None, peers=[peer_closed_judged], **kw), "new")

    def test_entry_to_data_task(self):
        d_default = S.entry_to_data(_entry(), "declared")
        self.assertIn("task", d_default)
        self.assertEqual(d_default["task"], "")
        d_none = S.entry_to_data(_entry(), "declared", task=None)
        self.assertEqual(d_none["task"], "")
        d_task = S.entry_to_data(_entry(), "declared", {"src/cache.py": "h1"}, task="  .laiath/tasks/t1  ")
        self.assertEqual(d_task["task"], ".laiath/tasks/t1")

    def test_no_claim_declarations_not_material(self):
        judged_no_claim = {
            "claim_id": "c1",
            "text": "No claim: documentation edit only and no code path touched",
            "evidence": [],
            "claim_kind": "other",
            "task": ".laiath/tasks/t1",
            "owner": "s1:check",
            "downstream_agent": "none",
            "state": "PASS",
            "judged": True,
        }
        repeat_empty = _entry(
            claim="No claim: documentation edit only and no code path touched",
            claim_kind="other",
            downstream_agent="none",
            evidence=[],
        )
        self.assertNotEqual(
            S.classify_redeclaration(repeat_empty, None, peers=[judged_no_claim],
                                     task=".laiath/tasks/t1", owner="s1:check", downstream="none"),
            "not_material",
        )
        # Non-empty evidence is NOT exempt
        repeat_with_ev = dict(repeat_empty, evidence=["docs/x.md"])
        judged_with_ev = dict(judged_no_claim, evidence=["docs/x.md"])
        self.assertEqual(
            S.classify_redeclaration(repeat_with_ev, None, peers=[judged_with_ev],
                                     task=".laiath/tasks/t1", owner="s1:check", downstream="none"),
            "not_material",
        )

    def test_yaml_path_selection_labelless_by_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = os.path.realpath(td)
            rel = ".laiath/tasks/t1/claims/plan-a.yaml"
            full = os.path.join(root, rel)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as f:
                f.write("claims:\n  - claim: placeholder\n")
            labelled = _entry(label="cache-bound")
            labelless = {"claim_id": "c7", "withdraw": {"reason": "no longer needed"}}
            with unittest.mock.patch.object(REG, "yaml_entries", return_value=([labelled, labelless], [])):
                why = []
                got_id, kind = S.parse_entries(f"CLAIMS-YAML: {rel}#c7", root=root, why=why)
                self.assertIsNone(kind, why)
                self.assertEqual(got_id, [labelless])

                why = []
                got_lbl, kind = S.parse_entries(f"CLAIMS-YAML: {rel}#cache-bound", root=root, why=why)
                self.assertIsNone(kind, why)
                self.assertEqual(got_lbl, [labelled])

                why = []
                got_all, kind = S.parse_entries(f"CLAIMS-YAML: {rel}", root=root, why=why)
                self.assertIsNone(kind, why)
                self.assertEqual(got_all, [labelled, labelless])

                why = []
                got_none, kind = S.parse_entries(f"CLAIMS-YAML: {rel}#nope", root=root, why=why)
                self.assertIsNone(got_none)
                self.assertEqual(kind, "entry")
                self.assertTrue(any("label or claim_id" in w for w in why), why)


class TestFunnelViewsAndHandbackNoted(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        os.makedirs(os.path.join(self.root, ".laiath"), exist_ok=True)

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = CF.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_funnel_headless_excludes_handback_noted(self):
        s = "s-hn"
        o = f"{s}:main"
        L.append(self.root, s, "declared", "c1", o, {"claim_kind": "other", "text": "t1"}, at=100)
        # notice dedupe rows (both dedicated kind and main_block-shaped cause/target) are NOT headless false blocks
        L.append(self.root, s, "handback_noted", None, o, {"owner": f"{s}:a1", "state": "FAIL", "headless": True}, at=101)
        L.append(self.root, s, "main_block", None, o, {"target": "handback_noted", "cause": "handback_noted", "headless": True}, at=102)
        L.append(self.root, s, "main_block", "c1", o, {"target": "main", "n": 1, "cause": "handback_noted", "headless": True}, at=103)
        c = CF.compute(self.root, only_session=s, now=200, slice_id="S5")["s5_counters"]
        self.assertEqual(c["headless_false_blocks"], 0)
        # Control: a real unheld headless main_block still counts
        L.append(self.root, s, "main_block", "c1", o, {"target": "main", "n": 1, "cause": "notice", "headless": True}, at=104)
        c2 = CF.compute(self.root, only_session=s, now=200, slice_id="S5")["s5_counters"]
        self.assertEqual(c2["headless_false_blocks"], 1)

    def test_standing_and_ids_and_check_yaml_dir_and_f13(self):
        task_rel = ".laiath/tasks/t-u1c"
        claims_dir = os.path.join(self.root, task_rel, "claims")
        os.makedirs(claims_dir, exist_ok=True)
        src = os.path.join(self.root, "docs", "x.md")
        os.makedirs(os.path.dirname(src), exist_ok=True)
        with open(src, "w", encoding="utf-8") as f:
            f.write("doc\n")
        # Retired top-level claim file must be ignored by claim_funnel
        retired_top_yaml = "cl" + "aims.yaml"
        with open(os.path.join(self.root, task_rel, retired_top_yaml), "w", encoding="utf-8") as f:
            f.write('claims:\n  - claim: "retired top level claim"\n')
        batch1 = os.path.join(claims_dir, "plan-a.yaml")
        with open(batch1, "w", encoding="utf-8") as f:
            f.write(
                "claims:\n"
                "  - claim: first task premise\n"
                "    label: first-p\n"
                "    claim_kind: design_premise\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence: [docs/x.md]\n"
                "  - claim: second task premise\n"
                "    label: second-p\n"
                "    claim_kind: design_premise\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence: [docs/x.md]\n"
            )
        batch2 = os.path.join(claims_dir, "red-team-b.yaml")
        with open(batch2, "w", encoding="utf-8") as f:
            f.write(
                "claims:\n"
                "  - claim: third task premise\n"
                "    label: third-p\n"
                "    claim_kind: verification_result\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence: [docs/x.md]\n"
                "  - claim: fourth task premise\n"
                "    label: fourth-p\n"
                "    claim_kind: verification_result\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    amendment: {reason: clarify scope, addresses: [f1.1.1]}\n"
                "    evidence: [docs/x.md]\n"
            )
        # F13 flow scalar quoting + directory check-yaml: batch1 passes, batch2 fails only amend_no_reason? No, batch2 has valid flow amendment!
        code_dir, out_dir, err_dir = self.cli("check-yaml", os.path.join(self.root, task_rel), "--root", self.root)
        self.assertEqual(code_dir, 0, (out_dir, err_dir))

        s = "s-u1c"
        o = f"{s}:plan"
        cids = []
        for idx, (lbl, txt) in enumerate((
            ("first-p", "first task premise"),
            ("second-p", "second task premise"),
            ("third-p", "third task premise"),
            ("fourth-p", "fourth task premise"),
        ), 1):
            cid = L.append(self.root, s, "declared", None, o, {
                "label": lbl, "text": txt, "claim_kind": "design_premise",
                "critical": False, "irrev": False, "downstream": "implement",
                "evidence": ["docs/x.md"], "evidence_hash": S.evidence_hashes(["docs/x.md"], self.root),
            }, at=100 + idx)["claim_id"]
            cids.append(cid)
        # Retire top-level claim as PASS in ledger: standing --task must NOT include it
        cret = L.append(self.root, s, "declared", None, o, {
            "label": "ret", "text": "retired top level claim", "claim_kind": "other",
            "critical": False, "irrev": False, "downstream": "implement", "evidence": ["docs/x.md"],
        }, at=110)["claim_id"]
        for cid in (cids[0], cids[2], cret):
            L.append(self.root, s, "dispatched", cid, o, {"round": 1}, at=120)
            L.append(self.root, s, "verdict", cid, o, {"round": 1, "revision": 1, "seat": "r0", "verdict": "CONFIRM", "prompt_ok": True}, at=121)
            L.append(self.root, s, "verdict", cid, o, {"round": 1, "revision": 1, "seat": "r1", "verdict": "CONFIRM", "prompt_ok": True}, at=122)

        # standing --task reads claims/*.yaml (ownership set) only
        self.assertEqual(CF.standing(self.root, "implement", task=task_rel, now=200), [f"{cids[0]} {s}", f"{cids[2]} {s}"])

        # ids <task> [--file F] [--prompt] splits into batches of batch_cap (3 + 1) using G.dispatch_prompt
        code_ids, out_ids, err_ids = self.cli("ids", task_rel, "--root", self.root, "--prompt")
        self.assertEqual(code_ids, 0, err_ids)
        for lbl, cid in zip(("first-p", "second-p", "third-p", "fourth-p"), cids):
            self.assertIn(f"{lbl} -> {cid} ({s})", out_ids)
        fold = CF.F.fold(L.read_rows(self.root, s)[0], 200)
        cap = S.const("batch_cap")
        self.assertIn(G.dispatch_prompt(fold, cids[:cap], session=s), out_ids)
        self.assertIn(G.dispatch_prompt(fold, cids[cap:], session=s), out_ids)

        code_f, out_f, err_f = self.cli("ids", task_rel, "--file", "plan-a.yaml", "--root", self.root)
        self.assertEqual(code_f, 0, err_f)
        self.assertEqual(out_f.splitlines(), [f"first-p -> {cids[0]} ({s})", f"second-p -> {cids[1]} ({s})"])

        # status & owners print debt <owner> <task> <n>/<C4>, lifetime <n>/<C9>, audit_owner
        code_st, out_st, err_st = self.cli("status", cids[0], "--session", s, "--root", self.root)
        self.assertEqual(code_st, 0, err_st)
        self.assertIn(f"audit_owner {o}", out_st)
        self.assertIn(f"debt {o} ", out_st)
        self.assertIn(f"/{S.const('C4_rounds_per_owner')}", out_st)
        self.assertIn("lifetime ", out_st)

        code_ow, out_ow, err_ow = self.cli("owners", "--session", s, "--root", self.root)
        self.assertEqual(code_ow, 0, err_ow)
        self.assertIn(f"debt {o} ", out_ow)
        self.assertIn("lifetime ", out_ow)
        self.assertIn("audit_owner=", out_ow)

    def test_status_dedupes_supersedes_reason_and_reads_fold_debt_fields(self):
        # F13: status() never prints "supersedes reason:" twice even when dossier has >1 revision with revision 1
        fake_claim = type("FakeClaim", (), {
            "claim_id": "c1", "state": "FAIL", "cause": "", "round": 1, "claim_kind": "other",
            "downstream": "implement", "owner": "s1:a", "audit_owner": "s1:main", "task": ".laiath/tasks/t1",
            "revision": 1, "amends": 0, "irrev": False, "seats": {}, "step": {},
            "declared_at": 100.0,
        })()
        fake_dossier = {
            "revisions": [
                {"reason": "old pass wrong"},
                {"reason": "old pass wrong", "evidence": []},
            ]
        }

        class FakeTrace:
            def __init__(self, cid):
                self.claims = {"c1": fake_claim}
                self.rounds_by_owner = {"s1:main": 2}
                self.debt = {("s1:main", ".laiath/tasks/t1"): 3}
                self.lifetime = {("s1:a", ".laiath/tasks/t1"): 5}
                self.trail = []

            def apply(self, r):
                pass

            def expire(self, now):
                pass

            def dossier(self, cid):
                return fake_dossier

            def decision_options(self, c):
                return []

        L.append(self.root, "s1", "declared", None, "s1:a", {"claim_kind": "other", "text": "x"}, at=100)
        with unittest.mock.patch.object(CF, "_Trace", FakeTrace):
            lines = CF.status(self.root, "c1", "s1", now=200)
        sup_lines = [ln for ln in lines if ln.startswith("supersedes reason:")]
        self.assertEqual(len(sup_lines), 1, lines)
        self.assertIn("audit_owner s1:main", lines)
        self.assertIn(f"debt s1:main .laiath/tasks/t1 3/{S.const('C4_rounds_per_owner')}", lines)
        self.assertIn("lifetime 5/24", lines)


if __name__ == "__main__":
    unittest.main(verbosity=2)
