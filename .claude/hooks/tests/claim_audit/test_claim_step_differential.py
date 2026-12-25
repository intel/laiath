#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`step_decision` (the dispatch-step gate of slice S4) versus `Model.gate` rows 1 to 3 of the reference model: random traces of the
S1/S2 operations (declare, amend, dispatch, launch, verdict, supersede, time) with dispatches to the downstream types mixed in at
random times, from a main or a subagent caller, with and without a `claim_ids` header (it must not matter), with main Stops of the S5
decision (`stop_decision`, so C3 ends and the T1 hand-offs reach the HOLDs) and with rows that no S4 rule reads (`child_launched`,
`agent_write_attempt`, `hook_gap`, each of the data shape the schema's `event_data` declares) injected between and dispatches that
carry `run_in_background` (a background child: S4 reads no such field). At every dispatch the model's answer and the hook's are compared: allow against
deny exactly, and, where every denying HOLD is of one class, the standing (STEP-DROPPED) deny against the ordinary one (where an open
HOLD and a dropped one deny together the model reports the LAST blocker's class and the hook the more urgent one: that mixed class is
counted, not compared; ); the rows of the decision (one `step_denied`, one `hold_opened_step` per HOLD the model opened, nothing
else of S4's) are checked and appended to the ledger, and after EVERY step the fold of the rows so far is compared with the model:
state, cause, round, quorum, the main hold, the decided mark, the rejection budgets, and every dispatch-step HOLD (state and blocks).
The traces come from `random_trace` (the S1 generator) over the types the hook's list `downstream_known` is widened to for the run:
seeds 0 to 259 (40 steps) and 1200 to 1229 (120 steps, seed 1208 included) here, 300 to 519 (80 steps) in
`test_claim_step_differential_long.py` (split out: this file ran 65-69 s against the 60 s `FILE_BUDGET_S`), with a hit floor for every
decision kind, lazy row and noise shape.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_differential.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import random
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402
import test_claim_stop_differential as SD  # noqa: E402

SESSION = "s1"
TYPES = SD.TYPES + ("dstream-c",)
PROVE = {"CLAIM_GATE_PROVE": "main:Agent,subagent:Agent"}
# Seeds on which the fold and the model disagree with NO S4 or S5 row involved (R0-F-1 of `test_claim_fold_differential.py`, the oracle
# is not edited to fit the code): the same list `test_claim_stop_differential.py` skips. Seed 1208 of the fold differential is NOT
# skipped here: measured, it agrees under this generator, so it runs in the second test (seeds 1200 to 1229, 120 steps).
KNOWN_MODEL_DISAGREEMENT = SD.KNOWN_MODEL_DISAGREEMENT
# An empty project root (a `.laiath/` with no `.current-task` and no task `claims/plan-<slug>.yaml`) passed to `step_decision`: with no root the hook walks
# the process cwd and reads the checkout's own current task, whose `claims/plan-<slug>.yaml` filters the blockers (F-4) and is outside the reference model.
_ROOT = tempfile.TemporaryDirectory(prefix="claim-step-diff-")
ROOT = _ROOT.name
os.makedirs(os.path.join(ROOT, ".laiath"), exist_ok=True)


class Stats(SD.Stats):
    pass


def gate_check(d, ts, rng, stats, fold=None):
    """One dispatch on the model and on the hook, compared; the hook's rows are appended to the ledger."""
    typ = rng.choice(TYPES)
    caller = "subagent" if rng.random() < 0.35 else "main"
    d.m.expire(ts)
    if fold is None:
        fold = F.fold(d.rows, ts)
    pre = {(c.cid, t): F.Fold.step_effective(fold.claims[SD.fid(c.cid)], t) for c in d.m.claims.values() for t in TYPES
           if SD.fid(c.cid) in fold.claims}
    before = {(c.cid, t) for c in d.m.claims.values() for t in c.step}
    blockers = [c for c in d.m.claims.values() if d.m.blocking(c) and c.downstream == typ]
    classes = {pre.get((c.cid, typ), "none") for c in blockers} - {"released"}
    out = d.m.gate(ts, typ, None, caller)
    opened = sorted(c.cid for c in d.m.claims.values() for t in c.step if (c.cid, t) not in before and t == typ)
    prompt = rng.choice(["", "no header", "claim_ids: " + ",".join(SD.fid(c.cid) for c in blockers) + "\nwork", "claim_ids: c999\nwork",
                         "claim_ids: []\nwork"])
    standing = PG.pass_ids_for(fold, typ, limit=10 ** 6)
    if standing and rng.random() < 0.6:                       # CA-2 (G3): the null check is default-on, an allow needs a cited PASS id of the type
        prompt = "claim_ids: " + ",".join(standing) + "\nwork"
    payload = {"session_id": SESSION, "tool_name": rng.choice(["Agent", "Task"]), "tool_use_id": f"tu{len(d.rows)}",
               "tool_input": {"subagent_type": typ, "prompt": prompt}}
    if rng.random() < 0.3:                                    # a background child: S4 reads no such field, the answer is the model's
        payload["tool_input"]["run_in_background"] = True
        stats.hit("gate-background")
    if caller == "subagent":
        payload["agent_id"] = "a1"
    res, specs = SG.step_decision(payload, d.rows, fold, ts, ks=(False, "", []), env=PROVE, root=ROOT)
    kinds = [s[0] for s in specs]
    model_deny = out in ("deny", "deny-step-dropped")
    real_allow = res["decision"] == "allow"
    null_deny = not model_deny and res["decision"] == "deny" and res.get("kind") == "step_null_claims"
    if null_deny:
        # CA-2 (G3, G8): the null check is outside the reference model (rows 1 to 3 only); it fires exactly when the prompt cites no PASS id of
        # the type. Its one `step_denied` row opens no HOLD; the lazy rows beside it are the model's own and stay in the comparison.
        assert not (set(re.findall(r"(?<![\w-])c\d+\b", prompt)) & set(standing)), (typ, ts, prompt, standing)
        assert [s for s in specs if s[0] == "step_denied"] == [s for s in specs if s[0] == "step_denied" and s[3]["kind"] == "step_null_claims"], specs
        assert "hold_opened_step" not in kinds, specs
        specs = [s for s in specs if s[0] != "step_denied"]
        kinds = [s[0] for s in specs]
        res = dict(res, decision="allow")
        stats.hit("gate-null-claims")
    assert model_deny == (res["decision"] == "deny"), (out, res["decision"], res.get("kind"), typ, ts, classes)
    stats.hit("gate-deny" if model_deny else "gate-allow")
    if not model_deny:
        assert "step_denied" not in kinds and "hold_opened_step" not in kinds, specs
        if real_allow and not blockers:               # the allow direction of the null check: an allow with no blocker cites a standing PASS id of the type
            assert set(re.findall(r"(?<![\w-])c\d+\b", prompt)) & set(standing), (typ, ts, prompt, standing)
            stats.hit("gate-allow-cites-standing")
        stats.hit("gate-allow-with-blockers" if blockers else "gate-allow-no-blocker")
    else:
        assert kinds.count("step_denied") == 1, specs
        got_open = sorted(int(s[1][1:]) for s in specs if s[0] == "hold_opened_step")
        assert got_open == opened, (got_open, opened, specs)
        assert res["kind"] in ("step_wait", "step_hold", "step_dropped", "step_hold_sub", "step_dropped_sub"), res["kind"]
        assert res["kind"] == "step_wait" or res["kind"].endswith("_sub") == (caller == "subagent"), res["kind"]       # step_wait has one text
        stats.hit("kind-" + res["kind"])
        standing = [s for s in specs if s[0] == "step_denied"][0][3]["standing"]
        if classes <= {"dropped"} or classes <= {"none", "open"}:
            assert (out == "deny-step-dropped") == standing, (out, standing, classes)
            stats.hit("gate-standing" if standing else "gate-ordinary")
        else:
            stats.hit("gate-mixed-class")
        if opened:
            stats.hit("gate-hold-opened")
        if caller == "subagent":
            stats.hit("gate-sub")
    for s in specs:
        if s[0] in ("hold_expired", "gate_released", "step_dropped", "step_released"):
            stats.hit("lazy-" + s[0])
    d.rows = L.pseudo_rows(d.rows, specs, ts)
    SD.compare(d, ts, f"after gate {typ}")


def noise(d, ts, rng, stats):
    """Rows that no S4 rule reads: they must change nothing (the model has no such rows). Each has the data shape the schema's
    `event_data` declares, and a launched child is of a background or foreground type at random."""
    kind = rng.choice(["child_launched", "agent_write_attempt", "hook_gap"])
    data = {"child_launched": {"tool": rng.choice(["Agent", "Task"]), "child_type": rng.choice(["implement", "explore", "audit-seat"])},
            "agent_write_attempt": {"tool": rng.choice(["Write", "Edit"]), "target": rng.choice(["x.py", "src/y.py"])},
            "hook_gap": {"kind": "field_unreadable", "what": "tool_use_id"}}[kind]
    declared = S.schema()["event_data"][kind]
    assert set(data) <= set(declared), (kind, data, declared)
    d.rows.append({"seq": len(d.rows) + 1, "at": ts, "kind": kind, "claim_id": None, "owner": "s1:main", "data": data})
    stats.hit("noise-" + kind)


def run_trace(seed, steps, stats):
    rng = random.Random(seed)
    srng = random.Random(seed + 4242)
    seen, headless = {}, srng.random() < 0.3

    def on_step(d, ts):
        f = SD.compare(d, ts, f"seed {seed}")
        r = srng.random()
        if r < 0.30:
            gate_check(d, ts, srng, stats, fold=f)
        elif r < 0.38:
            noise(d, ts, srng, stats)
        elif r < 0.60:
            SD.stop_step(d, ts, srng, stats, seen, headless, None, fold=f)

    sch = S.schema()
    old_c, old_known, old_null, old_hold = (
        dict(sch["constants"]),
        list(sch["downstream_known"]),
        list(sch["null_check_types"]),
        list(sch["hold_types"]),
    )
    sch["constants"]["ladder_notice_claims_max"], sch["constants"]["stop_reason_max_chars"] = 1000, 10_000_000
    sch["downstream_known"] = old_known + [t for t in TYPES if t not in old_known]
    sch["null_check_types"] = list(sch["downstream_known"])        # the reference run checks every type for a claim, as before the list existed
    sch["hold_types"] = list(sch["downstream_known"])              # the reference model holds every type
    try:
        return D.random_trace(random.Random(seed), steps, on_step, owners=SD.OWNERS, mix=D.SPLIT_MIX if seed % 3 == 0 else D.MIX)
    finally:
        sch["constants"].update(old_c)
        sch["downstream_known"] = old_known
        sch["null_check_types"] = old_null
        sch["hold_types"] = old_hold


class TestStepDifferential(unittest.TestCase):
    def test_every_dispatch_and_every_step_agrees_with_the_reference_model(self):
        stats = Stats()
        for seed in (x for x in range(0, 260) if x not in KNOWN_MODEL_DISAGREEMENT):
            run_trace(seed, 40, stats)
        for k in ("gate-deny", "gate-allow", "gate-allow-with-blockers", "gate-allow-no-blocker", "gate-hold-opened", "gate-ordinary",
                  "gate-sub", "gate-background", "noise-child_launched", "noise-agent_write_attempt", "noise-hook_gap",
                  "kind-step_hold", "kind-step_dropped", "kind-step_wait", "lazy-hold_expired"):
            self.assertGreater(stats.get(k, 0), 3, (k, dict(stats)))
        self.assertGreater(stats.get("gate-allow-cites-standing", 0), 0, dict(stats))             # the allow direction of the null check ran (2 hits over these seeds, measured: floor 1)

    def test_seed_1208_and_the_neighbouring_120_step_traces_agree(self):
        """Seed 1208 skipped nowhere: the S4 generator runs it, with the 29 seeds next to it."""
        stats = Stats()
        for seed in range(1200, 1230):
            run_trace(seed, 120, stats)
        self.assertGreater(stats.get("gate-deny", 0), 100, dict(stats))
        self.assertIn(1208, range(1200, 1230))
        self.assertNotIn(1208, KNOWN_MODEL_DISAGREEMENT)


if __name__ == "__main__":
    unittest.main()
