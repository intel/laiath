#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`stop_decision` and the main-thread rules of the fold versus `Model.main_stop` of the reference model: random traces of the
S1/S2 operations (declare, amend, dispatch, launch, verdict, supersede, time) with main Stops mixed in at random times and with
dispatch-step HOLDs opened the way S4 opens them (a gate deny of the model, a `hold_opened_step` row of source `deny`). At every
Stop the model gets the records of the carrier (valid records built from the model's own `select`, and every kind of damage: a
changed choice, a blank containment, a wrong hold-step type, duplicate or foreign option names, bad enums, a bool that is not a
bool, a record that names no claim, an unknown claim, a record read before, a carrier that is absent or not JSON) and the hook gets
the same carrier as text; the block decision and the outcome of every record (accepted, refused with its `why`, exec blocks, skipped)
are compared, the rows the hook wrote are appended to the ledger, and after EVERY step the fold of the rows so far is compared
with the model: state, cause, the main hold's counted blocks, the decided mark, the rejection budgets, the session budget and every
dispatch-step HOLD (state and blocks). A record sometimes names a `successor` (C round 2d, MODEL REV 30): mostly a claim in audit with
the decided claim's downstream agent, else any claim or a junk value; the refusal `successor_invalid` and every link are compared.
Headless and interactive Stops are both fed. The 70-step traces with step holds (seeds 300 to 559) are in
`test_claim_stop_differential_long.py` (split out: this file ran 60-65 s against the 60 s `FILE_BUDGET_S`). The cut rule of the notice (more than
`ladder_notice_claims_max` claims in one Stop) has no model: the constants are raised for these traces and the rule has its own tests.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_stop_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_stop_differential.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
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
import _claim_schema as S  # noqa: E402
import _claim_stop as ST  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402
import test_claim_stop_refuted as R  # noqa: E402  (its ledger builder and `run` for the fallback age test)

SESSION = "s1"
OWNERS = ("s1:a1", "main")
NAMES = ("fix-full", "fix-staged", "contain", "defer", "hold-step")
RISKS, INCOMES, COSTS = ("LOW", "MED", "HIGH"), ("FULL", "PARTIAL", "NONE"), ("S", "M", "L")
TYPES = ("dstream-a", "dstream-b")
# Seed 399 (70 steps) previously disagreed before MODEL_REV 33 chronological `expire` alignment (G6); now enabled.
KNOWN_MODEL_DISAGREEMENT = ()
_SUB = tempfile.TemporaryDirectory(prefix="claim-stop-diff-")       # an empty subagents directory: the real scan lists it, finds no transcript and
SUBDIR = _SUB.name                                                  # writes `reconciled none_found` for every launch it covers


class Stats(dict):
    def hit(self, k, n=1):
        self[k] = self.get(k, 0) + n


def fid(cid):
    return f"c{cid}"


def step_view(steps):
    return {t: (h["state"], h["blocks"]) for t, h in steps.items()}


def extras_model(m):
    return {fid(c.cid): (c.mhold["blocks"] if c.mhold is not None else None, c.mhold_done, c.decided, c.rej,
                         step_view(c.step), c.dtype if c.decided == "hold-step" else None) for c in m.claims.values()}, m.norec


def extras_fold(f):
    return {cid: (c.mhold["blocks"] if c.mhold is not None else None, c.mhold_done, c.decided, c.rej,
                  step_view(c.step), c.dtype if c.decided == "hold-step" else None) for cid, c in f.claims.items()}, f.norec


def compare(d, ts, tag, rows=None):
    d.m.expire(ts)
    f = F.fold(d.rows if rows is None else rows, ts)
    assert D.snapshot_fold(f) == D.snapshot_model(d.m), f"{tag}: state differs at {ts}"
    assert extras_fold(f) == extras_model(d.m), f"{tag}: holds differ at {ts}: {extras_fold(f)} vs {extras_model(d.m)}"
    assert f.problems == [], f"{tag}: {f.problems}"
    return f


# ---- records ----------------------------------------------------------------------------------------------------------------
def option(rng, name, damage):
    o = {"option": name, "risk": rng.choice(RISKS), "income": rng.choice(INCOMES), "cost": rng.choice(COSTS),
         "reversible": rng.random() < 0.7}
    if damage == "enum":
        o[rng.choice(["risk", "income", "cost"])] = rng.choice(["low", "", None, 3])
    elif damage == "bool":
        o["reversible"] = rng.choice([1, 0, "true", None])
    return o


def add_successor(xrng, rec, c, m):
    """C round 2d: about one record in two names a `successor`: mostly a claim of `m` in audit with the downstream agent of `c` (most
    often for a fix choice), else a claim in audit with any downstream agent, any claim, `c` itself or a junk value. Drawn from `xrng`, so
    the records of the other fields are the draws they were."""
    if c is None or not isinstance(rec, dict) or xrng.random() >= 0.5:
        return None
    audit = [x for x in m.claims.values() if x.state in ("REGISTERED", "PENDING") and x is not c]
    fit = [x for x in audit if x.downstream == c.downstream]
    r = xrng.random()
    if fit and (r < 0.55 or rec.get("chosen") in M.FIX_DECISIONS and r < 0.85):
        kind, rec["successor"] = "fit", fid(xrng.choice(fit).cid)
    elif audit and r < 0.8:
        kind, rec["successor"] = "audit", fid(xrng.choice(audit).cid)
    elif r < 0.9:
        kind, rec["successor"] = "any", fid(xrng.choice(list(m.claims)))
    else:
        kind, rec["successor"] = "junk", xrng.choice(["c99", 3, None, "", fid(c.cid)])
    return kind


def make_record(rng, cid, c, blocking, seen):
    """One record for claim `cid` (model claim `c` or None). Returns (record dict, damage label)."""
    if seen and rng.random() < 0.12:
        return rng.choice(seen), "again"
    damage = rng.choice(["none"] * 8 + ["enum", "bool", "dup", "name", "empty", "chosen", "choice", "nocont", "dtype", "options-type"])
    k = rng.choice([1, 1, 2, 3, 4, 5])
    names = rng.sample(NAMES, k)
    if damage == "dup":
        names = names + [names[0]]
    elif damage == "name":
        names[0] = rng.choice(["fix", "Fix-Full", "", None, 7])
    options = [option(rng, n, damage) for n in names]
    if damage == "empty":
        options = []
    kind, detail = "malformed", None
    if c is not None and damage not in ("dup", "name", "empty", "enum", "bool"):
        kind, detail = M.select(options, c.irrev, bool(blocking and c.downstream is not None and not c.rev_exhausted), c.downstream is not None)
    chosen = detail if kind == "winner" else ("hold-step" if kind == "hold-step" else rng.choice(names))
    if damage == "choice":
        chosen = rng.choice(NAMES)
    elif damage == "chosen":
        chosen = rng.choice(["nope", None, 3, ""])
    rec = {"claim_id": cid, "options": options, "chosen": chosen}
    if rng.random() < 0.7 or chosen in ("contain", "defer") or chosen == "hold-step":
        rec["containment"] = rng.choice(["isolated by flag", "isolated by flag", "  ", "", None, 5])
        rec["revisit"] = rng.choice(["after the next release", "after the next release", " ", "", None])
        if damage == "nocont":
            rec["containment"], rec["revisit"] = "", ""
    if chosen == "hold-step":
        rec["downstream_type"] = (c.downstream if c is not None and damage != "dtype" else rng.choice(TYPES + ("", "", 4)))      # None is no longer damage: an absent type defaults to the downstream (I-03); the draw count stays so every seed keeps its stream
    elif rng.random() < 0.1:
        rec["downstream_type"] = "dstream-a"
    if damage == "options-type":
        rec["options"] = rng.choice(["x", {"a": 1}, [1], [None], None])
    return rec, damage


def stop_step(d, ts, rng, stats, seen, headless, hold_rows, xrng=None, fold=None):
    """One main Stop on the model and on the hook, compared; the hook's rows are appended to the ledger."""
    d.m.expire(ts)
    ids = list(d.m.claims)
    n = rng.choice([0, 0, 1, 1, 2, 3])
    records = []
    for _ in range(n):
        if ids and rng.random() < 0.85:
            cid = rng.choice(ids)
            c = d.m.claims[cid]
            rec, damage = make_record(rng, fid(cid), c, d.m.blocking(c), seen.get(fid(cid), []))
            stats.hit("rec-" + damage)
            if xrng is not None and damage != "again":
                kind = add_successor(xrng, rec, c, d.m)
                if kind:
                    stats.hit("succ-" + kind)
        else:
            kind = rng.choice(["unknown", "noid", "nondict", "badid"])
            rec = {"unknown": {"claim_id": "c99", "options": [], "chosen": "fix-full"}, "noid": {"options": []},
                   "nondict": rng.choice([5, "x", [1], None]), "badid": {"claim_id": rng.choice([7, "", "  ", None]),
                                                                          "options": []}}[kind]
            stats.hit("rec-" + kind)
        records.append(rec)
        if isinstance(rec, dict) and isinstance(rec.get("claim_id"), str) and rec["claim_id"] in {fid(i) for i in ids}:
            seen.setdefault(rec["claim_id"], []).append(rec)
    pairs = [((int(r["claim_id"][1:]) if isinstance(r, dict) and isinstance(r.get("claim_id"), str) and r["claim_id"][:1] == "c"
               and r["claim_id"][1:].isdigit() else None), r) for r in records]
    mode = rng.choice(["block", "block", "block", "absent", "shape"])
    if mode == "absent" or not records and mode == "block":
        mode = "absent" if rng.random() < 0.7 else mode
    if mode == "shape":
        text, pairs = "x\n```claim-decisions\n{not json\n```\n", [(None, {})]
        records = []
    elif mode == "absent" or not records:
        text, pairs = ("I have no block.\n" if mode == "absent" else "ok\n```claim-decisions\n" + json.dumps({"claim_followups": []}) + "\n```\n"), []
        records = []
    else:
        text = "done\n```claim-decisions\n" + json.dumps({"claim_followups": records}) + "\n```\n"
    expect_before = {cid: (c.state, c.mhold is not None) for cid, c in d.m.claims.items()}
    norec_before = d.m.norec
    if not any(c.state not in M.CLOSED for c in d.m.claims.values()):
        pairs = []                          # row A09: a ledger with no claim left open reads no carrier; the model has no such guard
        stats.hit("stop-nothing-pending")
    model_blocked = d.m.main_stop(ts, records=pairs, headless=headless)
    info = d.m.stop_info
    if fold is None:
        fold = F.fold(d.rows, ts)
    payload = {"session_id": SESSION, "last_assistant_message": text, "stop_hook_active": rng.random() < 0.5}
    res, specs = ST.stop_decision(payload, d.rows, fold, ts, ks=(False, "", []), env={"LAIATH_HEADLESS_GOAL": "1"} if headless else {},
                                  reconcile=L.reconcile, subagents_dir=SUBDIR, root=HERE)      # the real reconcile scan, over a directory with no transcript
    hook_blocked = res["decision"] == "block"
    assert model_blocked == hook_blocked, (model_blocked, res, info, ts, mode)
    mine_acc = [(r[1], r[3]["chosen"]) for r in specs if r[0] == "decision"]
    assert [(fid(c), ch) for c, ch in info["accepted"]] == mine_acc, (info, mine_acc)
    mine_rej = [(r[1], r[3]["why"]) for r in specs if r[0] == "ladder_rejected"]
    want_rej = [(fid(c) if c in d.m.claims else None, why) for c, why in info["rejected"]]
    if norec_before >= M.HOLD_BLOCKS:
        want_rej = [w for w in want_rej if w[0] is not None]       # a spent session budget writes no more rows for claim-less records
        stats.hit("noclaim-budget-spent")
    assert want_rej == mine_rej, (want_rej, mine_rej)
    assert info["exec"] == sum(1 for r in specs if r[0] == "exec_block"), (info, specs)
    assert info["exec_skipped"] == sum(1 for r in specs if r[0] == "exec_skipped")
    assert info["skipped"] == res["skipped"], (info, res)
    if info["accepted"]:
        stats.hit("stop-accept" + ("-headless" if headless else ""))
    for _c, why in info["rejected"]:
        stats.hit("why-" + why)
    if info["skipped"]:
        stats.hit("stop-skipped")
    links = {fid(c.cid): (fid(c.succeeds) if c.succeeds else None, fid(c.successor) if c.successor else None) for c in d.m.claims.values()}
    d.rows = L.pseudo_rows(d.rows, specs, ts)
    after = compare(d, ts, "after stop")
    assert {cid: (c.succeeds, c.successor) for cid, c in after.claims.items()} == links, (links, ts)
    stats.hit("successor-linked", sum(1 for r in specs if r[0] == "decision" and "successor" in r[3]))
    for c in d.m.claims.values():
        if c.succeeds:
            d.sev_in[c.cid] = c.sev_in                  # a successor's raised floor is the severity a FAIL of it yields (test input)
    stats.hit("stop-block" if model_blocked else "stop-allow")
    own = [r for r in specs if r[0] == "main_block"]
    for r in own:
        stats.hit("mb-" + r[3]["target"] + "-" + r[3]["cause"])
    if any(r[0] == "discuss" for r in specs):
        stats.hit("c3-expiry")
    if any(r[0] == "reconciled" for r in specs):
        stats.hit("reconciled-by-the-real-scan")
    if any(r[0] in ("step_dropped", "gate_released") for r in specs):
        stats.hit("step-c3-end")
    return hold_rows


def gate_step(d, ts, rng, stats):
    """A dispatch of the model's gate (S4): a blocking claim of the type without a HOLD gets one, written as the S4 hook writes it."""
    typ = rng.choice(TYPES)
    d.m.expire(ts)
    before = {(c.cid, t) for c in d.m.claims.values() for t in c.step}
    d.m.gate(ts, typ)
    for c in d.m.claims.values():
        for t in c.step:
            if (c.cid, t) not in before:
                d.rows.append({"seq": len(d.rows) + 1, "at": ts, "kind": "hold_opened_step", "claim_id": fid(c.cid), "owner": c.owner,
                               "data": {"type": t, "source": "deny"}})
                stats.hit("step-hold-opened-by-deny")


def run_trace(seed, steps, stats):
    rng = random.Random(seed)
    srng = random.Random(seed + 9090)
    xrng = random.Random(seed + 7070)                   # the successor draws (C round 2d) only
    seen, headless = {}, srng.random() < 0.3

    def on_step(d, ts):
        compare(d, ts, f"seed {seed}")
        r = srng.random()
        if r < 0.12:
            gate_step(d, ts, srng, stats)
        elif r < 0.55:
            stop_step(d, ts, srng, stats, seen, headless if srng.random() < 0.9 else not headless, None, xrng)

    sch = S.schema()
    old, old_hold = dict(sch["constants"]), list(sch["hold_types"])
    sch["constants"]["ladder_notice_claims_max"], sch["constants"]["stop_reason_max_chars"] = 1000, 10_000_000
    sch["hold_types"] = list(sch["downstream_known"])
    try:
        return D.random_trace(random.Random(seed), steps, on_step, owners=OWNERS, mix=D.SPLIT_MIX if seed % 3 == 0 else D.MIX)
    finally:
        sch["constants"].update(old)
        sch["hold_types"] = old_hold


class TestStopDifferential(unittest.TestCase):
    def test_every_step_and_every_stop_agrees_with_the_reference_model(self):
        stats = Stats()
        for seed in range(300):
            run_trace(seed, 40, stats)
        for k in ("stop-block", "stop-allow", "stop-accept", "stop-skipped", "c3-expiry", "why-winner_mismatch", "why-record_shape",
                  "why-unknown_claim", "mb-main-notice", "mb-main-reminder", "why-successor_invalid", "successor-linked"):
            self.assertGreater(stats.get(k, 0), 3, (k, dict(stats)))


class TestHandbackFallbackAge(unittest.TestCase):
    """K22-census-research-1-02: the main-Stop hand-back fallback ignores an owner whose newest ledger row is older than `HANDBACK_FALLBACK_MAX_AGE_S`."""

    def led(self):
        led = R.Led().declared("c1", at=R.T0, owner=R.AUTHOR)
        led.add("hold_opened_author", None, R.T0 + 1, R.AUTHOR, owner=R.AUTHOR, claims=["c1"])
        return led.add("handed_to_main", None, R.T0 + 5, R.AUTHOR, cause="ceiling", claims=["c1"])

    def test_an_owner_idle_past_the_horizon_is_not_announced(self):
        limit = ST.HANDBACK_FALLBACK_MAX_AGE_S
        res, sp, f = R.run(self.led(), now=R.T0 + 10)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the fallback had no age filter, so an end state from an earlier part of a long session was re-announced (K22-census-research-1-02);
        # failure was "('block', 'handback_noted') != ('allow', None)" at the old end state; verdict: ADDED; evidence: _claim_stop.py handback_fallback (`newest`, `HANDBACK_FALLBACK_MAX_AGE_S`);
        # action: new test; positive controls: a fresh end state and one exactly at the horizon still block and write the `handback_noted` row.
        self.assertEqual((f.claims["c1"].state, res["decision"], res.get("kind")), ("ORPHANED", "block", "handback_noted"))
        res, sp, f = R.run(self.led(), now=R.T0 + 5 + limit)
        self.assertEqual((res["decision"], res.get("kind")), ("block", "handback_noted"))
        res, sp, f = R.run(self.led(), now=R.T0 + 5 + limit + 1)
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([s for s in sp if s[0] == "handback_noted"], [])


if __name__ == "__main__":
    unittest.main()
