#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Permanent replay of the recorded claim-registration failures, so a fix cannot regress to "fixed by design" unchecked.

Corpus: `tests/fixtures/claim_audit/registration_replay/`
  - `plan-author-unintercepted.json`: the ledger prefix of a plan author whose dispatcher call was allowed unenforced, the claim file it wrote
    and the recorded outcome (no declared row, five empty hold blocks, a release at the ceiling, a return block naming c1 to c3).
  - `registered-denials.json`: the shape of seven recorded registered denials (denial text plus label -> id lines).

Replays: (1) the unintercepted author is now registered by the stop hook; (2) every recorded registered denial names ids that the return grammar accepts;
(3) bare names such as `c1` are grammar-valid return entries and semantically valid only as ids of claims the main thread registered; (4) no
author card teaches a claim label that looks like an id, and every author card tells the author the `claims` array names ids.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_registration_replay.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402

CORPUS = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "registration_replay")
HOOK = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")
AGENTS_DIR = os.path.join(REPO_ROOT, ".claude", "agents")
AUTHOR_CARDS = ("plan.md", "red-team.md", "check.md", "debug.md", "kernel-design-impl.md", "kernel-perf-optimization.md", "profiling.md", "scope.md", "research.md")
NO_AGENT_CARDS = ()
MAP_LINE = re.compile(r"^(.+) -> (c\d+) \(REGISTERED\)$")


def load(name):
    with open(os.path.join(CORPUS, name), encoding="utf-8") as f:
        return json.load(f)


class UninterceptedAuthorReplay(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "claims"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, "src"))
        os.makedirs(os.path.join(self.root, "tasks", "t1"))
        with open(os.path.join(self.root, "src", "a.py"), "w", encoding="utf-8") as f:
            f.write("CAP = 4\n")
        self.case = load("plan-author-unintercepted.json")
        self.yaml_rel = ".laiath/tasks/t1/claims/plan-replay.yaml"

    def replay(self):
        c = self.case
        for r in c["ledger_prefix"]:
            L.append(self.root, c["session"], r["kind"], r["claim_id"], r["owner"], r["data"])
        with open(os.path.join(self.root, self.yaml_rel), "w", encoding="utf-8") as f:
            f.write(c["claims_yaml"])
        line = {"message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": self.yaml_rel}}]}}
        tpath = os.path.join(self.root, "agent-plan1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        body = {"session_id": c["session"], "agent_id": "plan1", "agent_type": "plan", "cwd": self.root, "agent_transcript_path": tpath}
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=30,
                           env={**os.environ, "CLAUDE_PROJECT_DIR": self.root})
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def test_the_recorded_author_is_registered_now(self):
        out = self.replay()
        rows = L.read_rows(self.root, self.case["session"])[0]
        declared = [r for r in rows if r.get("kind") == "declared"]
        self.assertEqual(self.case["recorded_outcome"]["declared_rows"], 0)          # the recorded failure
        self.assertEqual(len(declared), 3, out)
        self.assertEqual({r["owner"] for r in declared}, {self.case["owner"]})
        self.assertEqual(sorted(r["claim_id"] for r in declared), ["c1", "c2", "c3"])
        labels = [r["data"]["label"] for r in declared]
        self.assertFalse(any(re.fullmatch(r"c\d+", lb, re.I) for lb in labels), labels)   # the card labels c1 to c3 were replaced
        self.assertEqual(json.loads(out)["decision"], "block")
        with open(os.path.join(self.root, self.yaml_rel), encoding="utf-8") as f:
            stamped = f.read()
        for cid in ("c1", "c2", "c3"):
            self.assertIn(f"claim_id: {cid}", stamped)
        self.assertEqual([f for f in os.listdir(os.path.join(self.root, ".laiath", "tasks", "t1")) if f.endswith(".json") and f != "task.json"], [])

    def test_the_block_names_the_ids_and_is_no_empty_hold_block(self):
        reason = json.loads(self.replay())["reason"]
        self.assertTrue(all(f"-> c{i} (REGISTERED)" in reason for i in (1, 2, 3)), reason)
        rows = L.read_rows(self.root, self.case["session"])[0]
        empty = [r for r in rows if r.get("kind") == "hold_block" and (r.get("data") or {}).get("claims") == []]
        self.assertEqual(empty, [])                                                  # the recorded failure: five hold blocks that name no claim
        self.assertEqual(self.case["recorded_outcome"]["hold_block_claims"], [])


class RegisteredDenialReplay(unittest.TestCase):
    def test_seven_recorded_denials_are_in_the_corpus(self):
        self.assertEqual(len(load("registered-denials.json")["cases"]), 7)

    def test_every_id_map_names_ids_the_return_grammar_accepts(self):
        for case in load("registered-denials.json")["cases"]:
            pairs = [m.groups() for m in map(MAP_LINE.match, case["deny_text"].splitlines()) if m]
            self.assertEqual([list(p) for p in pairs], case["id_map"], case["case"])
            ids = [cid for _l, cid in pairs]
            report = "done\n```json\n" + json.dumps({"claims": ids, "claim-dispositions": [], "status": {"state": "done", "artifact": "a"}}) + "\n```\n"
            ret, err = A.parse_author_return(report)
            self.assertEqual(err, A.NO_ERR, case["case"])
            self.assertEqual(ret["claims"], ids, case["case"])


class BareNameDecision(unittest.TestCase):
    """Decision: a bare name such as `c1` in the return `claims` array is grammar-valid (any non-empty string); it is semantically valid only as the id of a
    claim the main thread registered after the hold opened. A claim the author owns is never released by naming it (its round releases the hold)."""

    def rows(self, owner):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = td.name
        os.makedirs(os.path.join(root, ".laiath"))
        L.append(root, "s1", "declared", "c1", owner, {"text": "The cache is bounded", "claim_kind": "other", "label": "cache-bounded"})
        return F.fold(L.read_rows(root, "s1")[0], time.time())

    def test_grammar_accepts_a_bare_id(self):
        ret, err = A.parse_author_return("```json\n" + json.dumps({"claims": ["c1"], "claim-dispositions": [], "status": {"state": "done"}}) + "\n```")
        self.assertEqual(err, A.NO_ERR)
        self.assertEqual(ret["claims"], ["c1"])

    def test_a_bare_id_names_a_claim_main_registered(self):
        fold = self.rows("s1:main")
        self.assertTrue(A._registered_by_main(fold, "s1:a1", "c1", 0))

    def test_a_bare_id_of_an_author_owned_claim_is_not_registered_by_main(self):
        fold = self.rows("s1:a1")
        self.assertFalse(A._registered_by_main(fold, "s1:a1", "c1", 0))


class CardAgreement(unittest.TestCase):
    def card(self, name):
        with open(os.path.join(AGENTS_DIR, name), encoding="utf-8") as f:
            return f.read()

    def test_no_author_card_teaches_an_id_looking_label(self):
        for name in AUTHOR_CARDS:
            hits = re.findall(r"^\s*label:\s*[\"']?c\d+[\"']?\s*$", self.card(name), re.M | re.I)
            self.assertEqual(hits, [], f"{name}: the entry check refuses a label that looks like a claim id")

    def test_every_author_card_says_what_the_claims_array_names(self):
        """Every author carries the Agent tool and names the hook-assigned ids it registered in the claims array."""
        for name in AUTHOR_CARDS:
            self.assertIn("`claims`: the ids of the claims you registered", self.card(name), name)


if __name__ == "__main__":
    unittest.main()
