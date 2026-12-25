#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The needs-main hand-off of `author_decision` and the `register` section of `stop_decision` versus
`Model.author_stop(names=...)` and `Model.main_stop` of the reference model (MODEL REV 27). Random traces of main's own claims (declare
with a text drawn from a small pool, dispatch, launch, verdicts, so main's claims reach PENDING, PASS and FAIL) with stops of two
authors whose dispatcher launch went out unintercepted (route R4) mixed in: each stop names claims by text, by a text in another case and
spacing, or by a claim id, or names none, or has no return block. Main Stops are mixed in too. At every author stop the model's answer
(`needs-main`, `registered-by-main`, `noclaim`, `ceiling`, `release`) and the hook's decision are compared, and so are the names the
hand-off row carries; at every main Stop the block decision and the `register` blocks (author, block number) are compared. After every
step the fold of the rows so far is compared with the model: every claim, every author hold, and every needs-main entry (names and
counted blocks).

The model's main is the bare `main`; the ledger's main is `s1:main` (the hook resolves the main of an author `s1:k1` from its session),
so the rows of the trace driver are written with that owner.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_needs_main_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_needs_main_differential.py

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
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402

SESSION = "s1"
MAIN_ROW = "s1:main"
AUTHORS = ("s1:k1", "s1:k2")
TEXTS = ("the cache is bounded", "the kernel is race free", "the queue drains")
SPELLINGS = {t: (t, "  ".join(t.upper().split())) for t in TEXTS}       # the same name, case and spacing changed


class Stats(dict):
    def hit(self, k):
        self[k] = self.get(k, 0) + 1


class Everything:
    def exists(self, path):
        return True

    def newer_than(self, path, ts):
        return True


class Driver(D.Driver):
    """The trace driver of the fold differential, with the rows of the model's `main` written as the ledger's `s1:main`,
    and unintercepted dispatcher launches (route R4) seeded for `AUTHORS`."""

    def __init__(self):
        super().__init__()
        for owner in AUTHORS:
            self._row(0, "child_launched", None, owner, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})

    def _row(self, at, kind, cid, owner, data):
        super()._row(at, kind, cid, MAIN_ROW if owner == "main" else owner, data)


def report(names):
    return "done\n```json\n" + json.dumps({"claims": list(names), "claim-dispositions": [],
                                          "status": {"state": "done", "artifact": "out.md"}}) + "\n```\n"


def compare(d, ts, tag):
    d.m.expire(ts)
    f = F.fold(d.rows, ts)
    assert D.snapshot_fold(f) == D.snapshot_model(d.m), f"{tag}: claims differ at {ts}"
    for owner in AUTHORS:
        mh, fh = d.m.owner_hold.get(owner), f.hold_state(owner)
        assert (mh is None) == (fh is None), (tag, owner, mh, fh)
        if mh is not None:
            assert (fh["opened"], fh["blocks"], fh["stops"], fh["live"]) == (mh["opened"], mh["blocks"], mh["stops"], mh["live"]), (tag, owner, mh, fh)
    assert f.needs_main == d.m.needs_main, f"{tag}: needs_main {f.needs_main} vs {d.m.needs_main}"
    assert f.problems == [], f"{tag}: {f.problems}"


def draw_names(d, rng):
    """The names of a return: none, or one to three names drawn from the text pool (in either spelling) and the ids of main's claims."""
    if isinstance(rng, Fixed):
        return list(rng.names)
    k = rng.choice([0, 1, 1, 2, 3])
    ids = [f"c{c.cid}" for c in d.m.claims.values()]
    pool = [s for t in TEXTS for s in SPELLINGS[t]] + ids + ["c99"]
    return [rng.choice(pool) for _ in range(k)]


def author_stop(d, ts, rng, stats, owner):
    d.m.expire(ts)
    grammar = rng.random() < 0.15
    names = [] if grammar else draw_names(d, rng)
    fold = F.fold(d.rows, ts)
    model = d.m.author_stop(ts, owner) if grammar else d.m.author_stop(ts, owner, names=names)
    view = {"agent_type": "kernel-design-impl", "agent_id": owner.rsplit(":", 1)[-1], "session_id": SESSION,
            "report": "no return block" if grammar else report(names), "fs": Everything(), "background": False, "waited": False,
            "reconcile_now": True, "root": "/x", "subagents_dir": None}
    res, specs = A.author_decision(view, d.rows, fold, ts)
    kinds = [s[0] for s in specs]
    if model == "needs-main":
        assert (res["decision"], res.get("cause")) == ("handed", "needs-main"), (res, names, ts)
        row = [s for s in specs if s[0] == "handed_to_main"][-1]
        assert row[3]["names"] == d.m.needs_main[owner]["names"], (row, d.m.needs_main)
        assert "hold_block" not in kinds, specs
    elif model == "registered-by-main":
        assert (res["decision"], res.get("why")) == ("allow", "registered-by-main"), (res, names, ts)
    elif model == "noclaim":
        assert (res["decision"], res.get("kind")) == ("block", "author-grammar" if grammar else "author-no-claim"), (res, names, ts)
    elif model == "ceiling":
        assert (res["decision"], res.get("cause")) == ("handed", "ceiling"), (res, names, ts)
    else:
        assert model == "release", model
        assert (res["decision"], res.get("why")) == ("allow", "ended"), res
    stats.hit("author-" + model)
    d.rows = L.pseudo_rows(d.rows, specs, ts)


def main_stop(d, ts, stats):
    d.m.expire(ts)
    blocked = d.m.main_stop(ts)
    want = [(owner, n) for owner, n, _left in d.m.stop_info["register"]]
    fold = F.fold(d.rows, ts)
    res, specs = ST.stop_decision({"session_id": SESSION}, d.rows, fold, ts, ks=(False, "", []), env={}, carrier="")
    if not blocked and res.get("decision") == "block" and res.get("kind") == "handback_noted":
        assert not want, (want, res, ts)
        assert not [s for s in specs if s[0] == "main_block" and s[3].get("target") != "handback_noted"], specs
    else:
        assert blocked == (res["decision"] == "block"), (blocked, res, ts)
    got = [(s[3]["of"], s[3]["n"]) for s in specs if s[0] == "main_block" and s[3].get("target") == "register"]
    assert got == want, (got, want, ts)
    for owner, _n, left in d.m.stop_info["register"]:
        assert all(" ".join(n.split()) in res["reason"] for n in left), (left, res["reason"])      # a text line is whitespace-collapsed
    stats.hit("main-register-block" if want else ("main-other-block" if blocked else "main-allow"))
    if any(n == M.HOLD_BLOCKS for _o, n in want):
        stats.hit("main-register-last-block")
    d.rows = L.pseudo_rows(d.rows, specs, ts)


def main_op(d, ts, rng):
    ids = list(d.m.claims)
    op = rng.choice(["declare", "declare", "dispatch", "launch", "verdict", "verdict"])
    if op == "declare" or not ids:
        d.declare(ts, "main", False, False, rng.choice([1, 2]), None, None, "main", rng.choice(SPELLINGS[rng.choice(TEXTS)]), "")
    elif op == "dispatch":
        reg = [i for i in ids if d.m.claims[i].state == "REGISTERED"]
        if reg:
            d.dispatch(ts, rng.choice(reg), "main")
    elif op == "launch":
        pend = [i for i in ids if d.m.claims[i].state == "PENDING"]
        if pend:
            d.launch(ts, rng.choice(pend))
    else:
        pend = [i for i in ids if d.m.claims[i].state == "PENDING"]
        if pend:
            cid = rng.choice(pend)
            c = d.m.claims[cid]
            d.verdict(ts, cid, c.round, rng.choice(D.SEATS), rng.choice(D.MIX), True, c.revision)


def run_trace(seed, steps, stats):
    rng = random.Random(seed)
    d = Driver()
    ts = 0
    for _ in range(steps):
        ts += rng.choice([0, 1, 1, 2, 5, 30, 200])
        r = rng.random()
        if r < 0.4:
            main_op(d, ts, rng)
        elif r < 0.75:
            author_stop(d, ts, rng, stats, rng.choice(AUTHORS))
        else:
            main_stop(d, ts, stats)
        compare(d, ts, f"seed {seed}")
    return d


class TestNeedsMainDifferential(unittest.TestCase):
    def test_every_author_stop_and_main_stop_agrees_with_the_reference_model(self):
        stats = Stats()
        for seed in range(300):
            run_trace(seed, 40, stats)
        for k in ("author-needs-main", "author-registered-by-main", "author-noclaim", "author-release",
                  "main-register-block", "main-register-last-block", "main-allow"):
            self.assertGreater(stats.get(k, 0), 3, (k, dict(stats)))

    def test_a_named_main_claim_that_is_older_or_decided_does_not_release_but_satisfies_the_main_stop(self):
        """D-a of the C2a2 build: the author's release counts only a claim main declared since the hold opened and has not decided,
        while the main Stop's `register` section counts any claim of main under the name (main registered it; G3 owner idempotence gives a
        re-sent entry the existing id with no new row, so a time bound would block for ever)."""
        d = Driver()
        d.declare(1, "main", False, False, 1, None, None, "main", TEXTS[0], "")     # older than the hold that opens at t=5
        stats = Stats()
        author_stop(d, 5, Fixed(names=[TEXTS[0]]), stats, AUTHORS[0])
        compare(d, 5, "older")
        self.assertEqual(stats, {"author-needs-main": 1})
        main_stop(d, 6, stats)                                                       # main has a claim under the name: no register block
        compare(d, 6, "older")
        self.assertEqual(stats.get("main-allow"), 1, dict(stats))

    def test_a_label_prefixed_name_is_satisfied_by_main_claim_of_that_label(self):
        """debug t69 (task 11-13, check a590203924f481599): the author names `<label>: <text>` and main registers the claim under that
        label with a reworded text. The main Stop's `register` section must count it (no hold), in the hook and in the model."""
        d = Driver()
        c = d.m.declare(1, "main", caller="main", label="k5-doc", text="the doc has 15 residue lines")
        d._row(1, "declared", f"c{c.cid}", "main", {"critical": False, "irrev": False, "downstream": None, "label": "k5-doc",
                                                    "text": "the doc has 15 residue lines", "reason": "", "claim_kind": "other"})
        stats = Stats()
        author_stop(d, 5, Fixed(names=["k5-doc: the doc has 15 RESIDUE lines (reworded)"]), stats, AUTHORS[0])
        compare(d, 5, "label-prefix")
        main_stop(d, 6, stats)
        compare(d, 6, "label-prefix")
        self.assertEqual(stats, {"author-needs-main": 1, "main-allow": 1})
        f = F.fold(d.rows, 6)
        self.assertTrue(f.registered_by_main(AUTHORS[0], "K5-DOC: anything"))
        self.assertFalse(f.registered_by_main(AUTHORS[0], "k5-docs: anything"))
        self.assertFalse(f.registered_by_main(AUTHORS[0], "k5"))


class Fixed:
    """A stand-in for the random stream of `author_stop`: never the grammar return, and the names given."""

    def __init__(self, names):
        self.names = names

    def random(self):
        return 1.0

    def choice(self, seq):
        return len(self.names) if 0 in seq else seq[0]


if __name__ == "__main__":
    unittest.main()
