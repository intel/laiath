#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Production fold (`_claim_fold.py`) versus the executable reference model: random traces over the
model-covered operations (declare incl. supersedes of a PASS, amend in place, dispatch, launch, verdict incl.
verdicts without `prompt_ok` and verdicts for an earlier revision, time advance) are replayed as ledger rows; every claim's state, cause, round, quorate flag and severity, and every
owner's round count must agree. Plus scenario tests for the fold-specific rules (lazy derivation, idempotent
stray round-2 row, tolerance of invalid rows, determinism under row replay).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_fold_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_fold_differential.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

for p in (HOOKS_DIR, os.path.join(TESTS_DIR, "fixtures", "claim_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)
import _claim_fold as F  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402

FINDING = {1: {"scope": "wording", "impact": "none", "cost": "S"},
           2: {"scope": "core", "impact": "part", "cost": "S"},
           3: {"scope": "core", "impact": "irreversible", "cost": "M"}}
VMAP = {"CONFIRM": "CONFIRM", "REFUTE": "REFUTE", "INSUFF": "INSUFFICIENT"}


class Driver:
    """Runs one operation on the model and mirrors the accepted ones as ledger rows (what the hooks would write)."""

    def __init__(self):
        self.m = M.Model()
        self.rows = []
        self.sev_in = {}

    def _row(self, at, kind, cid, owner, data):
        self.rows.append({"seq": len(self.rows) + 1, "at": at, "kind": kind, "claim_id": cid, "owner": owner, "data": data})

    def declare(self, ts, owner, critical, irrev, sev, downstream, supersedes, caller, text, reason,
                task="", evidence=(), evidence_hash=None, succeeds=None):
        try:
            c = self.m.declare(ts, owner, critical=critical, irrev=irrev, sev=sev, downstream=downstream,
                               supersedes=supersedes, caller=caller, text=text, reason=reason,
                               task=task, evidence=evidence, evidence_hash=evidence_hash, succeeds=succeeds)
        except ValueError:
            self.m.expire(ts)
            return None
        if c is None:                                   # lineage cap: refused, nothing changes, audit row only
            self._row(ts, "reg_denied", None, owner, {"kind": "lineage_cap"})
            return None
        self.sev_in[c.cid] = sev
        data = {"critical": critical, "irrev": irrev, "downstream": downstream, "text": text,
                **({"supersedes": f"c{supersedes}"} if supersedes else {}),
                **({"succeeds": f"c{succeeds}"} if succeeds else {}),
                **({"evidence": list(evidence)} if evidence else {}),
                **({"evidence_hash": dict(evidence_hash)} if evidence_hash else {}),
                **({"task": task} if task else {}),
                "reason": reason, "claim_kind": "other"}
        self._row(ts, "declared", f"c{c.cid}", owner, data)
        return c

    def amend(self, ts, cid, caller, text, reason, critical, irrev, downstream):
        out = self.m.amend(ts, cid, caller=caller, text=text, reason=reason, critical=critical, irrev=irrev,
                           downstream=downstream)
        owner = self.m.claims[cid].owner
        if out == "ok":
            data = {"text": text, "reason": reason}
            for k, v in (("critical", critical), ("irrev", irrev), ("downstream", downstream)):
                if v is not None:                               # a key present is a value, an absent key is unchanged
                    data[k] = v
            self._row(ts, "amended", f"c{cid}", owner, data)
        elif out == "cap":
            self._row(ts, "rev_exhausted", f"c{cid}", owner, {"revision": self.m.claims[cid].revision})
        return out

    def dispatch(self, ts, cid, caller):
        r = self.m.dispatch(ts, cid, caller)
        c = self.m.claims[cid]
        if r == "ok":
            self._row(ts, "dispatched", f"c{cid}", c.audit_owner or c.owner, {"round": 1})
        elif r in ("round_cap", "lifetime_cap"):
            self._row(ts, "reg_denied", None, c.owner, {"kind": r})
        return r

    def launch(self, ts, cid):
        before = self.m.claims[cid].state
        out = self.m.launch(ts, cid)
        c = self.m.claims[cid]
        if before == "REGISTERED" and c.state == "PENDING":
            # lazy round open ( (c)): the gate writes the round-1 `dispatched` row in the launch's append
            self._row(ts, "dispatched", f"c{cid}", c.audit_owner or c.owner, {"round": 1, "second": True})
        if out == "denied-round":
            self._row(ts, "launch_denied", f"c{cid}", c.owner, {"kind": "round"})
        else:
            self._row(ts, "reviewer_launched", f"c{cid}", c.owner,
                      {"round": c.round, "launcher": "claim-audit-dispatcher", "vote": out == "vote"})
        return out

    def withdraw(self, ts, cid, caller=None, reason="withdrawn"):
        c = self.m.claims[cid]
        out = self.m.withdraw(ts, cid, caller=caller, reason=reason)
        if out == "ok":
            self._row(ts, "withdrawn", f"c{cid}", c.owner, {"reason": reason})
        return out

    def release_owner_hold(self, ts, owner, cause="t4"):
        self.m.expire(ts)
        h = self.m.owner_hold.get(owner)
        if h and h["live"]:
            self.m.release_hold(owner)
            self._row(ts, "handed_to_main", None, owner, {"cause": cause})

    def main_handoff(self, ts, cid):
        self.m.expire(ts)
        c = self.m.claims[cid]
        if not self.m._live(c.owner) and c.state not in M.CLOSED:
            if (c.state == "FAIL" and (c.sev >= 2 or self.m.blocking(c))) or c.state == "UNRESOLVED":
                self.m._set(c, "AWAITING_MAIN", "handed-main")
                self.m._handoff_claim(c)
                self._row(ts, "handed_to_main", f"c{cid}", c.owner, {"cause": "main-stop"})

    def author_refute(self, ts, cid):
        c = self.m.claims[cid]
        if not self.m._live(c.owner):
            return "refused"
        seq = len(self.rows) + 1
        out = self.m.refuted(ts, cid, ref=seq)
        if out == "closed":
            self._row(ts, "closed_disposition", f"c{cid}", c.owner,
                      {"dispositions": [{"claim_id": f"c{cid}", "action": "refuted"}], "state": "waiting"})
        return out

    def main_decision(self, ts, cid, option, containment=None, revisit=None, successor=None, reason="decided by main"):
        out = self.m.decision(ts, cid, option, containment=containment, revisit=revisit,
                              successor=successor, reason=reason)
        if out == "ok":
            data = {"chosen": option}
            if option == "refute":
                data["options"] = [{"option": "refute", "reason": reason}]
            if containment:
                data["containment"] = containment
            if revisit:
                data["revisit"] = revisit
            if successor is not None:
                data["successor"] = f"c{successor}"
            self._row(ts, "decision", f"c{cid}", "main", data)
        return out

    def pin(self, ts, cid):
        c = self.m.claims[cid]
        if c.state == "PASS" and not c.pinned:
            self.m.pin(ts, cid)
            self._row(ts, "pass_pinned", f"c{cid}", c.owner, {})

    def verdict(self, ts, cid, rnd, seat, v, prompt_ok, rev=None):
        self.m.verdict(ts, cid, rnd, seat, v, prompt_ok=prompt_ok, rev=rev)
        owner = self.m.claims[cid].owner
        data = {"round": rnd, "seat": f"s{seat}", "verdict": VMAP[v], "prompt_ok": prompt_ok}
        if rev is not None:
            data["revision"] = rev
        if v != "CONFIRM":
            data["finding"] = FINDING[self.sev_in[cid]]
        self._row(ts, "verdict", f"c{cid}", owner, data)


SEATS = (0, 1, 2)
MIX = ("CONFIRM", "CONFIRM", "REFUTE", "REFUTE", "INSUFF")
SPLIT_MIX = ("CONFIRM", "REFUTE", "INSUFF", "INSUFF")             # rarely two alike: rounds end without quorum


def random_trace(rng, steps=40, on_step=None, seats=SEATS, mix=MIX, owners=("a", "b", "main"), downstream=None,
                 extended=False):
    """`on_step(driver, ts)` is called after every operation (the per-step state comparison of the plan, ). `seats` and
    `mix` are the seat ids and the verdict values a verdict operation draws from ( a fourth and fifth seat, and a mix
    that reaches the no-quorum path often); `owners` are the owner keys a declare draws from (S3: `session:agent` keys and the bare
    `main` the model knows); `downstream` (S7) is the pool of `downstream_agent` values a declare and an amend draw from (default: None,
    "dstream-a", "dstream-b", with the amend draw weighted to None as before; a pool that holds the guarded types makes the standing-PASS
    predicate reachable); the defaults keep every draw of the original generator."""
    d = Driver()
    ts = 0
    owners = list(owners)
    dpool = [None, "dstream-a", "dstream-b"] if downstream is None else list(downstream)
    apool = [None, None, "dstream-a", "dstream-b"] if downstream is None else [None, None] + list(downstream)
    ops = ["declare", "declare", "dispatch", "dispatch", "launch", "verdict", "verdict", "verdict", "tick",
           "amend", "amend", "supersede"]
    if extended:
        ops += ["withdraw", "handoff", "main_handoff", "author_refute", "main_refute", "decide_fix", "link_fix", "pin"]
    for _ in range(steps):
        ts += rng.choice([0, 1, 1, 2, 5, 30, 200, 650, 2000])
        ids = list(d.m.claims)
        op = rng.choice(ops)
        if op in ("dispatch", "launch") and ids and rng.random() < 0.8:      # bias to claims that can progress
            fresh = [i for i in ids if d.m.claims[i].state == ("REGISTERED" if op == "dispatch" else "PENDING")]
            ids = fresh or ids
        if op == "verdict" and ids and rng.random() < 0.85:
            pend = [i for i in ids if d.m.claims[i].state == "PENDING"]
            ids = pend or ids
        if op == "declare":
            owner = rng.choice(owners)
            ev = ("cmd:t",) if extended else ()
            eh = {"cmd:t": "h1"} if extended and rng.random() < 0.5 else None
            task = rng.choice(["", "t1", "t2"]) if extended else ""
            d.declare(ts, owner, rng.random() < 0.3, rng.random() < 0.2, rng.choice([1, 2, 3]),
                      rng.choice(dpool), None, owner, f"text{len(d.rows)}", "",
                      task=task, evidence=ev, evidence_hash=eh)
        elif op == "supersede":
            passed = [i for i in ids if d.m.claims[i].state == "PASS"] or ids
            if passed:
                sup = rng.choice(passed)
                owner = d.m.claims[sup].owner
                d.declare(ts, owner, False, False, rng.choice([1, 2, 3]), None, sup,
                          rng.choice([owner, owner, "main", "b"]), f"text{len(d.rows)}", rng.choice(["", "pass was wrong"]))
        elif op == "amend" and ids:
            tgt = [i for i in ids if d.m.claims[i].state not in M.CLOSED] or ids
            cid = rng.choice(tgt)
            c = d.m.claims[cid]
            d.amend(ts, cid, rng.choice([c.owner, c.owner, "main", "b"]), f"text{len(d.rows)}",
                    rng.choice(["", "fixed it", "fixed it"]), rng.choice([None, True, False]),
                    rng.choice([None, True, False]), rng.choice(apool))
        elif ids and op == "dispatch":
            cid = rng.choice(ids)
            d.dispatch(ts, cid, rng.choice([None, d.m.claims[cid].owner, "x"]))
        elif ids and op == "launch":
            d.launch(ts, rng.choice(ids))
        elif ids and op == "verdict":
            cid = rng.choice(ids)
            cur = d.m.claims[cid].revision
            rev = cur if rng.random() < 0.9 or cur == 1 else cur - 1       # sometimes a verdict for an earlier revision
            d.verdict(ts, cid, d.m.claims[cid].round if rng.random() < 0.85 else rng.choice([1, 2]), rng.choice(seats),
                      rng.choice(mix), rng.random() < 0.85, rev)
        elif ids and op == "withdraw":
            cid = rng.choice(ids)
            d.withdraw(ts, cid, caller=d.m.claims[cid].owner, reason=rng.choice(["", "no longer needed"]))
        elif op == "handoff":
            owner = rng.choice([o for o in owners if o != "main"] or owners)
            d.release_owner_hold(ts, owner, rng.choice(["t4", "idle-after-report", "ceiling"]))
        elif ids and op == "main_handoff":
            d.main_handoff(ts, rng.choice(ids))
        elif ids and op == "author_refute":
            fails = [i for i in ids if d.m.claims[i].state == "FAIL"] or ids
            d.author_refute(ts, rng.choice(fails))
        elif ids and op == "main_refute":
            decs = [i for i in ids if d.m.claims[i].state in M.DECIDABLE] or ids
            cid = rng.choice(decs)
            d.main_decision(ts, cid, "refute", containment="c", revisit="r", reason="main refuted")
        elif ids and op == "decide_fix":
            decs = [i for i in ids if d.m.claims[i].state in M.DECIDABLE] or ids
            cid = rng.choice(decs)
            d.main_decision(ts, cid, rng.choice(["fix-full", "fix-staged"]))
        elif ids and op == "link_fix":
            fixable = [i for i in ids if d.m.claims[i].state not in M.CLOSED and d.m.claims[i].decided in M.FIX_DECISIONS]
            if fixable:
                pred = d.m.claims[rng.choice(fixable)]
                d.declare(ts, pred.owner, False, False, 1, pred.downstream, None, pred.owner,
                          f"fix{len(d.rows)}", "", task=pred.task, evidence=pred.evidence, succeeds=pred.cid)
        elif ids and op == "pin":
            passed = [i for i in ids if d.m.claims[i].state == "PASS"] or ids
            d.pin(ts, rng.choice(passed))
        else:
            d.m.expire(ts)
        if on_step is not None:
            on_step(d, ts)
    return d, ts


def snapshot_model(m):
    return {f"c{c.cid}": (c.state, c.cause, c.round, c.quorate, c.sev, c.revision,
                          f"c{c.pass_superseded_by}" if c.pass_superseded_by else None, c.text)
            for c in m.claims.values()}


def snapshot_fold(f):
    return {cid: (c.state, c.cause, c.round, c.quorate, c.sev, c.revision, c.pass_superseded_by, c.text)
            for cid, c in f.claims.items()}


def dossier_digest_model(m):
    return {f"c{c.cid}": [(r["rev"], r["outcome"] == "PASS", r["text"]) for r in m.dossier(c.cid)["revisions"]]
            for c in m.claims.values()}


def dossier_digest_fold(f):
    return {cid: [(r["rev"], r["outcome"] == "PASS", r["text"]) for r in f.dossier(cid)["revisions"]] for cid in f.claims}


def compare_now(d, ts, tag=""):
    """The per-step comparison: the fold of the rows so far, read at `ts`, against the model after `expire(ts)`."""
    d.m.expire(ts)
    f = F.fold(d.rows, ts)
    assert snapshot_fold(f) == snapshot_model(d.m), f"{tag} at t={ts} step {len(d.rows)}"
    assert f.rounds_by_owner == d.m.rounds_by_owner, f"{tag} at t={ts} rounds"
    assert f.debt == d.m.debt, f"{tag} at t={ts} debt: fold={f.debt} model={d.m.debt}"
    assert f.lifetime == d.m.lifetime, f"{tag} at t={ts} lifetime: fold={f.lifetime} model={d.m.lifetime}"
    for c in d.m.claims.values():
        fc = f.claims[f"c{c.cid}"]
        assert (fc.audit_owner, fc.charged, fc.carried, fc.pinned, fc.lineage_len, fc.contain) == (
            c.audit_owner, c.charged, c.carried, c.pinned, c.lineage_len, c.contain
        ), f"{tag} c{c.cid} fields: fold={(fc.audit_owner, fc.charged, fc.carried, fc.pinned, fc.lineage_len, fc.contain)} model={(c.audit_owner, c.charged, c.carried, c.pinned, c.lineage_len, c.contain)}"
    assert f.problems == [], f"{tag} {f.problems}"


# Seeds that expose the mutant "recompute a decided claim on a verdict after quorum" (`or c.quorate or` -> `or` in
# Fold._verdict) with 120-step traces and the per-step comparison: the plan's mutant that no seed of the first 400 reached
# ( found by scanning seeds 1200..1400 with the mutant applied).
MUTANT_SEEDS = (1223, 1245, 1288, 1290, 1297, 1299, 1301, 1347, 1359, 1361, 1398)
# Seed 1208 (120 steps) previously disagreed before MODEL_REV 33 chronological `expire` alignment (G6); now enabled.
KNOWN_MODEL_DISAGREEMENT = ()


class TestDifferential(unittest.TestCase):
    def test_every_step_of_random_traces_agrees_with_the_reference_model(self):
        """the state is compared after EVERY operation, not once at the end, so a wrong intermediate state that a later
        step overwrites is seen too."""
        for seed in range(200):
            random_trace(random.Random(seed), 40, lambda d, ts, seed=seed: compare_now(d, ts, f"seed {seed}"))

    def test_long_traces_and_the_seeds_of_the_recompute_mutant_agree_at_every_step(self):
        for seed in MUTANT_SEEDS + tuple(s for s in range(1200, 1230) if s not in KNOWN_MODEL_DISAGREEMENT):
            random_trace(random.Random(seed), 120, lambda d, ts, seed=seed: compare_now(d, ts, f"seed {seed}"))

    def test_five_seats_and_a_split_mix_agree_at_every_step_and_reach_no_quorum(self):
        """more than three seats (the fourth and fifth are late or audit-only by rule) and a mix of verdicts that rarely
        gives two alike."""
        unresolved = 0
        for seed in range(150):
            d, ts = random_trace(random.Random(seed), 80, lambda d, ts, seed=seed: compare_now(d, ts, f"seed {seed}"),
                                 seats=(0, 1, 2, 3, 4), mix=SPLIT_MIX)
            unresolved += sum(1 for _t, kind, _c, detail in d.m.log if kind == "state" and detail.startswith("UNRESOLVED:"))
        self.assertGreater(unresolved, 20, unresolved)

    def test_random_traces_agree_with_the_reference_model(self):
        for seed in range(400):
            rng = random.Random(seed)
            d, ts = random_trace(rng)
            end = ts + rng.choice([0, 100, 5000, 100000])
            d.m.expire(end)
            f = F.fold(d.rows, end)
            self.assertEqual(snapshot_fold(f), snapshot_model(d.m), f"seed {seed}")
            self.assertEqual(f.rounds_by_owner, d.m.rounds_by_owner, f"seed {seed} rounds")
            self.assertEqual(dossier_digest_fold(f), dossier_digest_model(d.m), f"seed {seed} dossier")
            self.assertEqual(f.problems, [], f"seed {seed}")

    def test_traces_reach_the_interesting_states(self):
        seen = set()
        runs = [(s, ("a", "b", "main")) for s in range(400)] + [(s, ("a",)) for s in range(30)]
        for seed, owners in runs:
            d, ts = random_trace(random.Random(seed), 120, owners=owners)
            for extra in (0, 100000):
                d.m.expire(ts + extra)
                seen |= {(c.state, c.cause.split(":")[0]) for c in d.m.claims.values()}
                if any(c.pass_superseded_by for c in d.m.claims.values()):
                    seen.add(("PASS", "superseded"))
                if any(c.revision >= 3 for c in d.m.claims.values()):
                    seen.add(("REGISTERED", "revision3"))
        for want in [("PASS", "quorum"), ("FAIL", "quorum"), ("UNRESOLVED", ""), ("ORPHANED", "never-dispatched"),
                     ("ORPHANED", "no-decision"), ("REGISTERED", "amended"), ("AWAITING_MAIN", "revision-cap"),
                     ("PASS", "late-quorum"), ("PASS", "superseded"), ("REGISTERED", "revision3")]:
            self.assertIn(want, seen, f"never reached {want}: {sorted(seen)}")

    def test_fold_is_deterministic_and_prefix_stable(self):
        d, ts = random_trace(random.Random(7), 60)
        a = snapshot_fold(F.fold(d.rows, ts + 10))
        b = snapshot_fold(F.fold(list(d.rows), ts + 10))
        self.assertEqual(a, b)
        for k in (5, 20):                               # folding a prefix never needs later rows
            part = F.fold(d.rows[:k], d.rows[k - 1]["at"])
            self.assertIsInstance(snapshot_fold(part), dict)


def row(seq, kind, cid, at, **data):
    return {"seq": seq, "at": at, "kind": kind, "claim_id": cid, "owner": "s:a", "data": data}


class TestBatchRuleAgainstModel(unittest.TestCase):
    """The within-batch rule of the registration guard (`batch_problems`, schema side) and the model's `register_batch`
    refuse exactly the same batches on a fresh ledger."""

    def test_random_batches_are_refused_by_the_same_rule(self):
        rng = random.Random(20261020)
        refused = 0
        for _ in range(600):
            entries = [{"label": rng.choice("abc"), "claim": rng.choice(["X holds", " X  holds ", "Y holds"]),
                        "evidence": [rng.choice(["cmd:t", "cmd:u"])]} for _ in range(rng.randint(1, 3))]
            bad = bool(S.batch_problems(entries))
            m = M.Model()
            try:
                m.register_batch(1, "a", [{"label": e["label"], "text": e["claim"], "evidence": tuple(e["evidence"])}
                                          for e in entries])
                model_bad = False
            except ValueError:
                model_bad = True
            self.assertEqual(bad, model_bad, entries)
            self.assertEqual(bool(m.claims), not model_bad)                  # all or nothing
            refused += bad
        self.assertTrue(50 < refused < 550, refused)                         # both outcomes are exercised


class TestFoldRules(unittest.TestCase):
    def test_round_two_is_derived_and_a_stray_round_two_row_is_evidence_only(self):
        rows = [row(1, "declared", "c1", 0, claim_kind="other"), row(2, "dispatched", "c1", 1, round=1)]
        for i, v in enumerate(["CONFIRM", "REFUTE", "INSUFFICIENT"]):
            rows.append(row(3 + i, "verdict", "c1", 2 + i, round=1, revision=1, seat=f"s{i}", verdict=v, prompt_ok=True))
        f = F.fold(rows, 10)
        self.assertEqual((f.claims["c1"].state, f.claims["c1"].round), ("PENDING", 2))
        before = f.rounds_by_owner["s:a"]
        rows.append(row(6, "dispatched", "c1", 5, round=2))
        f2 = F.fold(rows, 10)
        self.assertEqual(f2.rounds_by_owner["s:a"], before)       # not counted twice
        self.assertEqual((f2.claims["c1"].state, f2.claims["c1"].round), ("PENDING", 2))

    def test_a_verdict_counts_only_with_prompt_ok_and_never_by_launch_rows(self):
        base = [row(1, "declared", "c1", 0, claim_kind="other"), row(2, "dispatched", "c1", 1, round=1)]

        def two(**extra):
            return [row(3 + i, "verdict", "c1", 2 + i, round=1, revision=1, seat=f"s{i}", verdict="CONFIRM", **extra)
                    for i in range(2)]
        self.assertEqual(F.fold(base + two(), 10).claims["c1"].state, "PENDING")               # no prompt_ok: audit-only
        self.assertEqual(F.fold(base + two(prompt_ok=False), 10).claims["c1"].state, "PENDING")
        f = F.fold(base + two(prompt_ok=True), 10)                                             # no launch row needed
        self.assertEqual(f.claims["c1"].state, "PASS")
        self.assertEqual([k for _, k, _ in F.fold(base + two(), 10).audit].count("unmatched_prompt"), 2)

    def test_c2_is_one_session_counter_reset_only_by_reset_rows(self):
        def rows(*kinds):
            return [{"kind": k, "data": d} for k, d in kinds]
        ref = [("reg_denied", {"kind": "entry"})]
        cap = F._c("C2_validation_denies")
        self.assertEqual(F.c2_state(rows(*ref * (cap - 1))), {"run": cap - 1, "spent": False, "bypass_written": False})
        spent = rows(*ref * cap)
        self.assertEqual(F.c2_state(spent), {"run": cap, "spent": True, "bypass_written": False})
        byp = spent + rows(("bypass", {"kind": "entry"}))
        self.assertEqual(F.c2_state(byp)["bypass_written"], True)
        flag = spent + rows(("bypass", {"kind": "flag-invalid"}))
        self.assertEqual(F.c2_state(flag)["bypass_written"], False)                            # not the episode's bypass
        for neutral in (("declared", {}), ("amended", {}), ("hook_gap", {"kind": "combo_unproved"}),
                        ("flag_off", {}), ("reviewer_launched", {"vote": False}), ("unmatched", {})):
            self.assertTrue(F.c2_state(byp + rows(neutral))["spent"], neutral)                 # no reset, no count
        decl = [{"kind": "declared", "claim_id": "c1", "owner": "s:a", "at": 0, "data": {"claim_kind": "other"}}]
        for reset in (("dispatched", {"round": 1}), ("reviewer_launched", {"vote": True})):
            r = dict(rows(reset)[0], claim_id="c1")                  # a dispatch counts when the fold accepts it (round 14)
            self.assertEqual(F.c2_state(decl + byp + [r]), {"run": 0, "spent": False, "bypass_written": False}, reset)
        self.assertEqual(F.c2_state(rows(("launch_denied", {}), ("lineage_cap", {}), ("reg_denied", {})))["run"], 3)

    def test_t2_back_dates_the_derived_transition(self):
        rows = [row(1, "declared", "c1", 0, claim_kind="other"), row(2, "dispatched", "c1", 100, round=1)]
        f = F.fold(rows, 100 + 600)                      # round timer passes: no_seat fill, round 2 opens at the deadline
        c = f.claims["c1"]
        self.assertEqual((c.state, c.round, c.opened[2]), ("PENDING", 2, 700))
        self.assertEqual(F.fold(rows, 100 + 1200).claims["c1"].state, "UNRESOLVED")

    def test_idle_timer_is_not_restarted_by_audit_rows(self):
        rows = [row(1, "declared", "c1", 0, claim_kind="other")]
        for i in range(50):                              # denies, launches and attempts retried by the author
            rows.append(row(2 + i, "reg_denied", None, 100 + i * 30, reason="registration"))
            rows.append(row(60 + i, "child_launched", "c1", 100 + i * 30))
        self.assertEqual(F.fold(rows, 1801).claims["c1"].cause, "never-dispatched")

    def test_invalid_rows_are_recorded_not_applied(self):
        rows = [row(1, "declared", "c1", 0, claim_kind="other"),
                row(2, "declared", "c1", 1, claim_kind="other"),             # duplicate id
                row(3, "declared", "c3", 2, claim_kind="other", supersedes="nope"),
                row(4, "verdict", "ghost", 3, round=1, seat="s0", verdict="CONFIRM")]
        f = F.fold(rows, 5)
        self.assertEqual(len(f.problems), 2)
        self.assertEqual(f.claims["c1"].state, "REGISTERED")
        self.assertIn(("verdict_unknown_claim", "ghost"), [(k, c) for _, k, c in f.audit])

    def test_a_decision_and_a_hold_block_on_a_registered_claim_change_nothing(self):
        rows = [row(1, "declared", "c1", 0, claim_kind="other"), row(2, "decision", "c1", 1, chosen="defer"),
                row(3, "hold_block", "c1", 2)]
        self.assertEqual(F.fold(rows, 3).claims["c1"].state, "REGISTERED")


def _decl(seq, cid, owner, at, **data):
    return {"v": 1, "seq": seq, "at": at, "kind": "declared", "claim_id": cid, "owner": owner,
            "data": dict({"claim_kind": "other", "text": cid}, **data)}


def _passed(owner="s:a"):
    """Rows of a PASS claim c1 owned by `owner`."""
    return [_decl(1, "c1", owner, 0),
            {"v": 1, "seq": 2, "at": 1, "kind": "dispatched", "claim_id": "c1", "owner": owner, "data": {"round": 1}}] + [
        {"v": 1, "seq": 3 + i, "at": 2 + i, "kind": "verdict", "claim_id": "c1", "owner": owner,
         "data": {"round": 1, "revision": 1, "seat": f"x{i}", "verdict": "CONFIRM", "prompt_ok": True}} for i in range(2)]


class TestRound13Fold(unittest.TestCase):
    """Round 13: K2 (supersede ownership and shape in the fold), K7 (evidence_hash replaced whole), K8 (one row filter)."""

    def test_k2_a_supersede_of_a_foreign_owners_pass_links_nothing_and_never_raises(self):
        rows = _passed("s:a") + [_decl(5, "c2", "s:b", 10, supersedes="c1", reason="wrong")]
        f = F.fold(rows, 11)
        self.assertEqual(f.claims["c1"].state, "PASS")
        self.assertIsNone(f.claims["c1"].pass_superseded_by)                    # the foreign PASS keeps its credit
        self.assertIsNone(f.claims["c2"].predecessor)
        self.assertEqual(f.claims["c2"].sev_floor, 1)                           # inherits no floor from the foreign claim
        self.assertEqual(f.problems, ["supersedes_invalid:seq5"])

    def test_k2_the_owner_and_main_may_supersede_a_pass_as_the_model_says(self):
        for who in ("s:a", "s:main"):
            f = F.fold(_passed("s:a") + [_decl(5, "c2", who, 10, supersedes="c1", reason="wrong")], 11)
            self.assertEqual((f.claims["c1"].pass_superseded_by, f.claims["c2"].predecessor, f.problems), ("c2", "c1", []), who)

    def test_k2_a_supersedes_value_of_another_type_is_recorded_and_the_claim_is_still_declared(self):
        for bad in (["c1"], 5, {"a": 1}):
            f = F.fold(_passed("s:a") + [_decl(5, "c2", "s:a", 10, supersedes=bad, reason="wrong")], 11)
            self.assertIn("c2", f.claims, bad)
            self.assertEqual(f.problems, ["supersedes_invalid:seq5"], bad)
            self.assertIsNone(f.claims["c1"].pass_superseded_by)

    def test_k2_a_malformed_ext_ref_or_ext_inherit_never_drops_the_declared_claim(self):
        for ext_ref, ext in ((["s:c"], {"critical": True}), ("o:c1", {"floor": "x"}), ("o:c1", {"lineage_len": "x"})):
            f = F.fold([_decl(1, "c1", "s:a", 0, ext_ref=ext_ref, ext_inherit=ext, reason="r")], 1)
            self.assertIn("c1", f.claims, (ext_ref, ext))
            self.assertEqual(f.problems, ["ext_ref_invalid:seq1"], (ext_ref, ext))

    def _amend_rows(self, **amended):
        data = {"label": "a", "text": "t", "evidence": ["a.py"], "claim_kind": "other", "critical": False, "irrev": False,
                "downstream": "none", "evidence_hash": {"a.py": "H"}}
        return [_decl(1, "c1", "s:a", 0, **data),
                {"v": 1, "seq": 2, "at": 2, "kind": "amended", "claim_id": "c1", "owner": "s:a",
                 "data": dict({"text": "t2", "reason": "r2"}, **amended)}]

    def test_k7_an_amendment_replaces_the_evidence_hash_whole(self):
        for amended in ({"evidence": ["cmd:y"], "evidence_hash": {}}, {"evidence": ["cmd:y"]}):    # the second: a legacy row
            rev = F.fold(self._amend_rows(**amended), 3).dossier("c1")["revisions"][-1]
            self.assertEqual((rev["evidence"], rev["evidence_hash"]), (["cmd:y"], {}), amended)
        keep = F.fold(self._amend_rows(), 3).dossier("c1")["revisions"][-1]            # evidence unchanged: hashes unchanged
        self.assertEqual(keep["evidence_hash"], {"a.py": "H"})

    def test_k8_one_row_filter_skips_malformed_and_newer_rows_and_upcasts(self):
        rows = [{"kind": "bypass", "data": [1]}, {"kind": 7}, {"v": 99, "kind": "reg_denied", "data": {}},
                {"v": True, "kind": "reg_denied", "data": {}}, "x", {"kind": "bypass", "at": "x"},
                {"v": 1, "kind": "reg_denied", "data": {"kind": "entry"}}]
        self.assertEqual([r["kind"] for r in F.usable_rows(rows)], ["reg_denied"])
        sch = S.schema()
        saved_version, saved_up = sch["schema_version"], S.UPCASTERS.get(1)
        try:
            sch["schema_version"] = 2
            S.UPCASTERS[1] = lambda r: dict(r, data={"kind": "upcast"})
            out = F.usable_rows([{"v": 1, "kind": "reg_denied", "data": {}}])
            self.assertEqual((out[0]["data"], out[0]["v"]), ({"kind": "upcast"}, 2))
        finally:
            sch["schema_version"] = saved_version
            if saved_up is None:
                S.UPCASTERS.pop(1, None)
            else:
                S.UPCASTERS[1] = saved_up

    def test_k8_c2_state_reads_the_rows_the_fold_reads(self):
        newer = S.schema()["schema_version"] + 1
        rows = [{"v": newer, "seq": i, "at": float(i), "kind": "reg_denied", "data": {"kind": "entry"}} for i in (1, 2, 3)]
        self.assertFalse(F.c2_state(rows)["spent"])                              # newer rows are skipped as in the fold
        self.assertEqual(F.fold(rows).problems[0], "unknown_version:seq1")
        bad = [{"kind": "bypass", "data": [1]}, {"kind": "reg_denied", "data": 5}, {"kind": "reg_denied", "data": {"kind": "entry"}}]
        self.assertEqual(F.c2_state(bad), {"run": 1, "spent": False, "bypass_written": False})

    def test_k5_c2_counts_a_refused_call_once_whatever_the_number_of_rows_it_wrote(self):
        """One refused call is one counted refusal: rows that carry the same `call` count once toward C2."""
        mk = lambda i, call: {"v": 1, "seq": i, "at": float(i), "kind": "reg_denied", "data": {"kind": "entry", "call": call}}
        self.assertEqual(F.c2_state([mk(1, "t1"), mk(2, "t1"), mk(3, "t1")])["run"], 1)
        self.assertEqual(F.c2_state([mk(1, "t1"), mk(2, "t2"), mk(3, "t3")])["spent"], True)
        reset = {"v": 1, "seq": 9, "at": 9.0, "kind": "dispatched", "data": {"round": 1}}
        self.assertEqual(F.c2_state([mk(1, "t1"), reset, mk(2, "t1")])["run"], 1)       # a reset ends the run and its call set
        self.assertEqual(F.c2_state([mk(1, None), mk(2, None)])["run"], 2)               # rows without a call id count each


class TestRound14Fold(unittest.TestCase):
    """Round 14: M2 (a present ext_ref is validated in the fold), M6 (C2 resets only from real dispatches)."""

    def test_m2_a_present_ext_ref_that_is_not_a_non_blank_string_is_ext_ref_invalid(self):
        for bad in (5, "", " ", None, ["a:b"], {"x": 1}, True):
            for extra in ({}, {"reason": "r"}, {"reason": "r", "ext_inherit": {"lineage_len": 0}}):
                f = F.fold([_decl(1, "c1", "s:a", 0, ext_ref=bad, **extra)], 1)
                self.assertEqual(f.problems, ["ext_ref_invalid:seq1"], (bad, extra))
                self.assertIn("c1", f.claims)                                   # the claim is still declared
                self.assertIsNone(f.claims["c1"].ext_ref, (bad, extra))         # no lineage is linked
                self.assertEqual(f.claims["c1"].lineage_len, 0)
        f = F.fold([_decl(1, "c1", "s:a", 0, ext_ref="s2:c9")], 1)             # a string with no inheritance block: unchanged
        self.assertEqual((f.problems, f.claims["c1"].ext_ref), ([], "s2:c9"))
        for bad in (None, "", " ", 0, False):                                  # the same presence rule for `supersedes`
            f = F.fold([_decl(1, "c1", "s:a", 0, supersedes=bad, reason="r")], 1)
            self.assertEqual((f.problems, "c1" in f.claims), (["supersedes_invalid:seq1"], True), bad)

    def test_r14_c2_counts_a_refused_call_once_however_many_refusal_rows_it_wrote(self):
        """R14 by call (the model has no call concept, so this child test carries the rule on the index line): refusal rows
        that share a `call` are one counted refusal, rows of different calls or without a call count each."""
        def mk(seq, kind, call=None):
            d = {"kind": "entry"}
            if call:
                d["call"] = call
            return {"seq": seq, "at": seq, "kind": kind, "claim_id": None, "owner": "s:a", "data": d}
        cap = F._c("C2_validation_denies")
        one_call = [mk(1, "reg_denied", "t1"), mk(2, "lineage_cap", "t1"), mk(3, "launch_denied", "t1")]
        self.assertEqual(F.c2_state(one_call)["run"], 1)
        self.assertEqual(F.c2_state(one_call + [mk(4, "reg_denied", "t2")])["run"], 2)
        self.assertEqual(F.c2_state(one_call + [mk(4, "reg_denied"), mk(5, "reg_denied")])["run"], 3)
        spent = [mk(i, "reg_denied", f"t{i}") for i in range(cap)]
        self.assertTrue(F.c2_state(spent)["spent"])
        self.assertFalse(F.c2_state(spent[:-1] + [mk(99, "lineage_cap", spent[0]["data"]["call"])])["spent"])   # same call as row 0

    def test_m6_c2_resets_only_from_a_dispatch_the_fold_accepts(self):
        def denies(n, first=10):
            return [{"seq": first + i, "at": first + i, "kind": "reg_denied", "claim_id": None, "owner": "s:a",
                     "data": {"kind": "entry", "call": f"t{i}"}} for i in range(n)]
        base = [_decl(1, "c1", "s:a", 0)]
        # a REGISTERED claim: a dispatched row is real and resets
        real = base + denies(3, 2) + [row(6, "dispatched", "c1", 6, round=1)]
        self.assertEqual(F.c2_state(real), {"run": 0, "spent": False, "bypass_written": False})
        # the claim went ORPHANED(never-dispatched) by T1 before the row: the fold ignores the row, so does C2
        late = base + denies(3, 2) + [row(6, "dispatched", "c1", S.const("T1_idle_s") + 10, round=1)]
        self.assertEqual(F.fold(late, S.const("T1_idle_s") + 11).claims["c1"].state, "ORPHANED")
        self.assertTrue(F.c2_state(late)["spent"])
        # an unknown claim and a round-2 row are not real either
        for rows_ in (denies(3) + [row(20, "dispatched", "nope", 20, round=1)],
                      base + denies(3, 2) + [row(6, "dispatched", "c1", 6, round=1), *denies(3, 7),
                                             row(11, "dispatched", "c1", 12, round=2)]):
            self.assertTrue(F.c2_state(rows_)["spent"], rows_)

    def test_old_ceiling_rows_replay(self):
        rows_ = [_decl(1, "c1", "s:a", 0), row(2, "ceiling", "c1", 5, round=1)]
        c = F.fold(rows_, 10).claims["c1"]
        self.assertEqual((c.state, c.cause), ("ORPHANED", "ceiling"))


class TestRound15Fold(unittest.TestCase):
    """Round 15, N2: registration and amendment compare the DECLARED irrev and downstream (the fold's `decl`, the plan),
    in the model and in the child alike."""

    def _succ(self):
        base = _passed("s:a")
        base[0] = _decl(1, "c1", "s:a", 0, irrev=True, downstream="kernel-implement", label="a", evidence=["e"])
        return base + [_decl(5, "c2", "s:a", 10, supersedes="c1", reason="wrong", label="b", evidence=["e"], irrev=False,
                             downstream="none", critical=False)]

    def test_n2_a_successor_that_inherited_irrev_and_downstream_keeps_its_declared_view(self):
        f = F.fold(self._succ(), 11)
        d = f.dossier("c2")
        self.assertEqual((d["irreversible_downstream"], d["downstream_agent"]), (True, "kernel-implement"))   # inherited
        self.assertEqual((d["declared"]["irrev"], d["declared"]["downstream"]), (False, None))                 # declared
        cur = S.current_from_dossier(d)
        entry = {"claim": cur["text"], "evidence": cur["evidence"], "claim_kind": "other", "criticality": "routine",
                 "irreversible_downstream": False, "downstream_agent": "none"}
        self.assertEqual(S.classify_redeclaration(entry, cur), "same")                  # child: idempotent
        m = M.Model()
        a = m.register(1, "o", label="a", text="t", evidence=["e"], critical=False, irrev=True, downstream="kernel-implement",
                       claim_kind="other")
        m.dispatch(2, a.cid); m.verdict(3, a.cid, 1, "s1", "CONFIRM"); m.verdict(4, a.cid, 1, "s2", "CONFIRM")
        b = m.register(5, "o", label="b", text="t2", evidence=["e"], critical=False, irrev=False, downstream="none",
                       claim_kind="other", supersedes=a.cid, reason="wrong")
        self.assertEqual((b.irrev, b.downstream), (True, "kernel-implement"))
        same = m.register(6, "o", label="b", text="t2", evidence=["e"], critical=False, irrev=False, downstream="none",
                          claim_kind="other")
        self.assertIs(same, b)                                                           # model: idempotent, as the child
        self.assertEqual(m.amend(7, b.cid, reason="r", irrev=False), "ok")                # repeating the declared value
        amend = S.validate_amendment(dict(entry, amendment={"reason": "new reason"}, claim="changed"), cur)
        self.assertEqual(amend, [])                                                      # child: no floor_lowered either

    def test_n3_the_model_label_scope_is_the_session(self):
        m = M.Model()
        m.register(0, "b", label="L", text="other", evidence=["e1"])
        p = m.register(1, "a", label="P", text="to pass", evidence=["e2"])
        m.dispatch(2, p.cid); m.verdict(3, p.cid, 1, "s1", "CONFIRM"); m.verdict(4, p.cid, 1, "s2", "CONFIRM")
        with self.assertRaises(ValueError):
            m.register(5, "a", label="L", text="succ", evidence=["e3"], supersedes=p.cid, reason="wrong")

    def test_n3_the_model_has_the_launch_kind_round_and_the_launcher_row_for_a_closed_round(self):
        m = M.Model()
        c = m.register(0, "a", label="L", text="t", evidence=["e"])
        self.assertEqual(m.launch(1, c.cid, conforming=False), "denied-round")            # proved: launch_denied(round)
        self.assertEqual(m.launch(2, c.cid, conforming=False, proved=False), "unmatched")  # unproved: unmatched(launch_round)
        self.assertEqual(m.log[-1][3], "round")
        self.assertEqual(m.launch(3, c.cid, launcher="main"), "unmatched")                 # any round state: the launcher row
        self.assertEqual(m.log[-1][3], "launcher:main")
        self.assertEqual((c.votes, c.state), ({}, "REGISTERED"))
        self.assertEqual(m.launch(4, c.cid), "vote")                                       # a conforming launch opens round 1
        self.assertEqual((c.state, c.round, c.votes), ("PENDING", 1, {1: 1}))


class TestRound16Fold(unittest.TestCase):
    """Round 16, P3 (R16-A-3): a round ends at 3 counted verdicts (W18). A late 4th seat is audit-only and changes no state;
    a late answer that takes the place of a never-answered seat still recomputes (R06, R35). Asserted values, in the fold
    and in the model, so the test does not depend on the differential agreement alone."""

    def _round2(self, answers):
        """Rows of a claim whose round 1 split and whose round 2 holds `answers` (verdicts of seats s0..)."""
        rows = [row(1, "declared", "c1", 0, claim_kind="other"), row(2, "dispatched", "c1", 1, round=1)]
        for i, v in enumerate(["CONFIRM", "REFUTE", "INSUFFICIENT"]):
            rows.append(row(3 + i, "verdict", "c1", 2 + i, round=1, revision=1, seat=f"s{i}", verdict=v, prompt_ok=True))
        for i, v in enumerate(answers):
            rows.append(row(10 + i, "verdict", "c1", 20 + i, round=2, revision=1, seat=f"s{i}", verdict=v, prompt_ok=True))
        return rows

    def _late(self, rows, seat, verdict="CONFIRM", at=None):
        at = at or rows[-1]["at"] + 1
        return rows + [row(rows[-1]["seq"] + 1, "verdict", "c1", at, round=2, revision=1, seat=seat, verdict=verdict,
                           prompt_ok=True)]

    def test_p3_a_4th_seat_is_audit_only_in_every_resting_state(self):
        rows = self._round2(["CONFIRM", "REFUTE", "INSUFFICIENT"])                  # three answers: UNRESOLVED
        rows[0] = {**rows[0], "owner": "s:main"}                                    # main-owned: no live author hold, so T1 fires
        t1 = S.const("T1_idle_s")
        for label, at in (("UNRESOLVED", 21), ("AWAITING_MAIN", 22 + t1), ("ORPHANED", 23 + 2 * t1)):
            f0 = F.fold(rows, at)
            self.assertEqual(f0.claims["c1"].state, label)
            f1 = F.fold(self._late(rows, "s3", at=at), at)
            self.assertEqual((f1.claims["c1"].state, f1.claims["c1"].cause, f1.claims["c1"].quorate),
                             (f0.claims["c1"].state, f0.claims["c1"].cause, False), label)
            self.assertNotIn((2, "s3"), f1.claims["c1"].seats, label)
            self.assertEqual([k for _, k, _ in f1.audit].count("late_verdict"), 1, label)
        f2 = F.fold(self._late(self._late(rows, "s3"), "s4"), 30)                # a 5th seat as well
        self.assertEqual((f2.claims["c1"].state, f2.claims["c1"].quorate), ("UNRESOLVED", False))

    def test_p3_a_late_answer_takes_the_place_of_a_never_answered_seat(self):
        rows = self._round2(["CONFIRM"])                                              # 1 answer, T2 then writes two NOSEAT
        t2 = S.const("T2_round_s")
        at = 20 + t2 + 5
        f0 = F.fold(rows, at)
        self.assertEqual(f0.claims["c1"].state, "UNRESOLVED")
        self.assertEqual(sum(1 for k, v in f0.claims["c1"].seats.items() if k[0] == 2 and v == "NOSEAT"), 2)
        f1 = F.fold(self._late(rows, "sx", at=at), at)                                # any new agent id: the 2nd counted seat
        c = f1.claims["c1"]
        self.assertEqual((c.state, c.cause), ("PASS", "late-quorum"))
        self.assertEqual(sum(1 for k in c.seats if k[0] == 2), 3)                     # still exactly 3 seats in the round
        m = M.Model(); k = m.declare(0, "a"); m.dispatch(1, k.cid); m.launch(2, k.cid)
        for i, v in enumerate(["CONFIRM", "REFUTE", "INSUFF"]):
            m.verdict(3 + i, k.cid, 1, i, v)
        m.launch(10, k.cid); m.verdict(20, k.cid, 2, 0, "CONFIRM"); m.expire(at)
        m.verdict(at, k.cid, 2, 3, "CONFIRM")
        self.assertEqual((k.state, k.cause, len([1 for x in k.seats if x[0] == 2])), ("PASS", "late-quorum", 3))

    def test_p3_the_model_and_the_fold_agree_on_the_4th_seat(self):
        m = M.Model(); k = m.declare(0, "a"); m.dispatch(1, k.cid); m.launch(2, k.cid)
        for i, v in enumerate(["CONFIRM", "REFUTE", "INSUFF"]):
            m.verdict(3 + i, k.cid, 1, i, v)
        m.launch(10, k.cid)
        for i, v in enumerate(["CONFIRM", "REFUTE", "INSUFF"]):
            m.verdict(11 + i, k.cid, 2, i, v)
        m.verdict(m.now + 1, k.cid, 2, 3, "CONFIRM")
        self.assertEqual((k.state, k.cause, k.quorate), ("UNRESOLVED", "", False))


S7_POOL = (None, "dstream-a", "kernel-design-impl", "kernel-implement", "kernel-implement")
S7_MIX = ("CONFIRM", "CONFIRM", "CONFIRM", "CONFIRM", "REFUTE")      # most rounds reach PASS, so the standing predicate is reached often


class TestS7Standing(unittest.TestCase):
    """S7: `Fold.has_standing` against `Model.has_standing` (the predicate the pass gate decides on), over traces whose declares and
    amends draw the guarded downstream types (`random_trace(downstream=...)`; the default pool keeps every other seed's draws)."""

    def test_s7_generator_reaches_guarded_claims(self):
        reached = {"PASS-guarded": 0, "PASS-superseded-guarded": 0, "PASS-other-type": 0, "open-guarded": 0}
        for seed in range(120):
            d, ts = random_trace(random.Random(seed), 60, downstream=S7_POOL, mix=S7_MIX)
            d.m.expire(ts)
            for c in d.m.claims.values():
                guarded = c.downstream in M.GUARDED
                reached["PASS-guarded"] += c.state == "PASS" and guarded and c.pass_superseded_by is None
                reached["PASS-superseded-guarded"] += c.state == "PASS" and guarded and c.pass_superseded_by is not None
                reached["PASS-other-type"] += c.state == "PASS" and not guarded
                reached["open-guarded"] += c.state != "PASS" and guarded
        for k, n in reached.items():
            self.assertGreater(n, 5, (k, reached))

    def test_s7_has_standing_equals_the_model_for_every_type_and_list(self):
        types = sorted(M.GUARDED) + ["dstream-a", "implement", "nope"]
        asked = {True: 0, False: 0}
        for seed in range(160):
            rng = random.Random(seed + 777)
            steps = rng.choice([30, 60, 90])
            d, ts = random_trace(random.Random(seed), steps, downstream=S7_POOL, mix=S7_MIX)
            d.m.expire(ts)
            f = F.fold(d.rows, ts)
            ids = list(d.m.claims)
            for typ in types:
                for _ in range(6):
                    pool = [i for i in ids if d.m.claims[i].state == "PASS"] if rng.random() < 0.6 else []
                    picks = [rng.choice(pool or ids) for _ in range(rng.choice([0, 1, 2, 3]))] if ids else []
                    mod = d.m.has_standing(typ, picks)
                    got = f.has_standing(typ, [f"c{i}" for i in picks] + rng.choice([[], ["c999"], ["nope"], [""]]))
                    self.assertEqual(got, mod, (seed, typ, picks))
                    asked[bool(mod)] += 1
            for typ in types:                              # duplicates and the empty list give no standing by themselves
                self.assertFalse(f.has_standing(typ, []))
        self.assertGreater(asked[True], 50, asked)
        self.assertGreater(asked[False], 50, asked)


class TestDifferentialV23(unittest.TestCase):
    """ extended alphabet differential tests: withdraw, handoff, refute, fix link with carried charge, pin, C9."""

    def test_extended_random_traces_agree_at_every_step(self):
        reached = {"withdrawn": 0, "REFUTED": 0, "pinned": 0, "carried_released": 0, "noseat_r2": 0}
        for seed in range(120):
            d, ts = random_trace(random.Random(seed), 60,
                                 lambda dr, t, seed=seed: compare_now(dr, t, f"v23 seed {seed}"),
                                 owners=("s:a", "s:b", "s:main"),
                                 downstream=S7_POOL, mix=("CONFIRM", "REFUTE", "INSUFF"), extended=True)
            d.m.expire(ts)
            for c in d.m.claims.values():
                reached["withdrawn"] += c.state == "CORRECTED" and c.cause == "withdrawn"
                reached["REFUTED"] += c.state == "REFUTED"
                reached["pinned"] += c.pinned
                reached["carried_released"] += c.succeeds is not None
                reached["noseat_r2"] += c.state == "UNRESOLVED" and all(v == "NOSEAT" for v in c.seats.values())
        self.assertGreater(reached["withdrawn"], 0, reached)
        self.assertGreater(reached["REFUTED"], 0, reached)
        self.assertGreater(reached["pinned"], 0, reached)
        self.assertGreater(reached["carried_released"], 0, reached)


class TestParityRowsTaToTk(unittest.TestCase):
    """Parity rows T-a..T-k and alphabet contracts for MODEL_REV 38."""

    def test_model_rev_and_f4_docstrings(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29: claim_reference_model.py MODEL_REV 37 to 38 (the `decided_seq` mirror);
        # failure was "37 != 38" (the rev pin); verdict: TEST-WRONG; evidence: .claude/hooks/tests/fixtures/claim_audit/claim_reference_model.py:129;
        # action: test edited (the pin follows the bumped rev, nothing loosened).
        self.assertEqual(M.MODEL_REV, 38)
        self.assertIn("claims/*.yaml", M.__doc__)
        self.assertIn("claims/plan-*.yaml", M.__doc__)
        self.assertNotIn("claims" + ".yaml", M.__doc__)

    def test_parity_ta_to_td_materiality_and_exempt(self):
        m = M.Model()
        p = m.register(0, "s:a", label="p1", text="the bounded queue rejects items past limit eight",
                       evidence=("cmd:q",), downstream="implement", claim_kind="other", task="tk")
        m.dispatch(1, p.cid)
        m.verdict(2, p.cid, 1, 0, "CONFIRM")
        m.verdict(3, p.cid, 1, 1, "CONFIRM")
        self.assertEqual(p.state, "PASS")
        # T-a: id-only/label-only copy over judged peer refused not_material
        with self.assertRaises(ValueError) as ctx:
            m.register(4, "s:a", label="p2", text="the bounded queue rejects items past limit eight",
                       evidence=("cmd:q",), downstream="implement", claim_kind="other", task="tk")
        self.assertEqual(str(ctx.exception), "not_material")
        # T-b: Jaccard >= 0.9 (~0.95 -> non-material) vs < 0.9 (material)
        words = ["word" + str(i) for i in range(20)]
        p_j = m.register(5, "s:a", label="j1", text=" ".join(words), evidence=("cmd:j",), downstream="implement", task="tk")
        m.dispatch(6, p_j.cid); m.verdict(7, p_j.cid, 1, 0, "CONFIRM"); m.verdict(8, p_j.cid, 1, 1, "CONFIRM")
        near = words[:-1] + ["changed"]   # 19/21 = 0.9047 >= 0.9
        with self.assertRaises(ValueError) as ctx_b:
            m.register(9, "s:a", label="j2", text=" ".join(near), evidence=("cmd:j",), downstream="implement", task="tk")
        self.assertEqual(str(ctx_b.exception), "not_material")
        far = words[:-3] + ["new1", "new2", "new3"]   # 17/23 = 0.739 < 0.9
        c_far = m.register(10, "s:a", label="j3", text=" ".join(far), evidence=("cmd:j",), downstream="implement", task="tk")
        self.assertEqual(c_far.state, "REGISTERED")
        # T-c: evidence set or evidence_hash change is material
        c_eh = m.register(11, "s:a", label="eh1", text="alpha beta gamma delta", evidence=("a.py",),
                          evidence_hash={"a.py": "h1"}, downstream="implement", task="tk")
        m.dispatch(12, c_eh.cid); m.verdict(13, c_eh.cid, 1, 0, "CONFIRM"); m.verdict(14, c_eh.cid, 1, 1, "CONFIRM")
        c_eh2 = m.register(15, "s:a", label="eh2", text="alpha beta gamma delta", evidence=("a.py",),
                           evidence_hash={"a.py": "h2"}, downstream="implement", task="tk")
        self.assertEqual(c_eh2.state, "REGISTERED")
        # T-d: claim_kind change is material; whitespace/order never material
        c_ck = m.register(16, "s:a", label="ck1", text="alpha beta gamma delta", evidence=("a.py",),
                          evidence_hash={"a.py": "h1"}, downstream="implement", claim_kind="root_cause", task="tk")
        self.assertEqual(c_ck.state, "REGISTERED")
        # Empty-evidence no-claim exemption
        nc1 = m.register(17, "s:a", label="nc1", text="No claim: documentation only change checked", evidence=(), task="tk")
        m.dispatch(18, nc1.cid); m.verdict(19, nc1.cid, 1, 0, "CONFIRM"); m.verdict(20, nc1.cid, 1, 1, "CONFIRM")
        nc2 = m.register(21, "s:a", label="nc2", text="No claim: documentation only change checked", evidence=(), task="tk")
        self.assertEqual(nc2.state, "REGISTERED")

    def test_parity_te_tf_tg_th_refute_withdraw_and_edit_window(self):
        # T-e: author refute + main refute release debt and close REFUTED
        d = Driver()
        c1 = d.declare(0, "s:a", False, False, 2, None, None, "s:a", "fail claim one", "", task="t")
        d.dispatch(1, c1.cid, "s:a")
        d.verdict(2, c1.cid, 1, 0, "REFUTE", True, 1)
        d.verdict(3, c1.cid, 1, 1, "REFUTE", True, 1)
        self.assertEqual(d.author_refute(4, c1.cid), "closed")
        compare_now(d, 4, "T-e author refute")
        self.assertEqual(d.m.debt.get(("s:a", "t"), 0), 0)

        # T-f: blocking refute excluded while blocks_target, allowed after C7 rev_exhausted with containment+revisit;
        # never_judged(current=True) blocks refute (round-2 NOSEAT)
        d2 = Driver()
        b = d2.declare(0, "s:a", True, False, 3, "implement", None, "s:a", "blocking claim", "", task="t")
        d2.dispatch(1, b.cid, "s:a")
        d2.verdict(2, b.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(3, b.cid, 1, 1, "REFUTE", True, 1)
        d2.release_owner_hold(4, "s:a", "t4")
        self.assertEqual(d2.main_decision(5, b.cid, "refute", containment="c", revisit="r", reason="wrong"), "refused")
        # Amend after FAIL (while not PENDING) -> T-g edit window; amend 3x -> rev_exhausted opens refute
        for k in range(3):
            self.assertEqual(d2.amend(6 + k, b.cid, "s:a", f"rev{k+2}", "fix", None, None, None), "ok")
        self.assertEqual(d2.amend(9, b.cid, "s:a", "rev5", "cap", None, None, None), "cap")
        # Current rev 4 was never judged -> refute still refused; dispatch + judge rev 4 -> refute allowed
        self.assertEqual(d2.main_decision(10, b.cid, "refute", containment="c", revisit="r", reason="wrong"), "refused")
        # Judge a fresh blocking claim at step dropped -> main refute with containment sets contain=True
        b2 = d2.declare(11, "s:a", True, True, 3, "implement", None, "s:a", "irrev claim", "", task="t")
        d2.dispatch(12, b2.cid, "s:a")
        d2.verdict(13, b2.cid, 1, 0, "REFUTE", True, 1)
        d2.verdict(14, b2.cid, 1, 1, "REFUTE", True, 1)
        d2.release_owner_hold(15, "s:a", "t4")
        b2.step["implement"] = {"opened": 16, "blocks": 3, "state": "dropped"}
        f_prep = F.fold(d2.rows, 16)
        f_prep.claims[f"c{b2.cid}"].step["implement"] = {"opened": 16, "blocks": 3, "state": "dropped", "cause": "c3", "at": 16}
        self.assertEqual(d2.m.decision(17, b2.cid, "refute", containment="hold note", revisit="r2", reason="false"), "ok")
        self.assertEqual((b2.state, b2.contain), ("REFUTED", True))

        # T-g + T-h: amend_pending and amend_decided at gate register(), plus withdraw never_judged vs judged
        m = M.Model()
        w1 = m.register(0, "s:a", label="w1", text="pending amend claim", evidence=("e1",))
        m.dispatch(1, w1.cid)
        with self.assertRaises(ValueError) as ctx_p:
            m.register(2, "s:a", claim_id=w1.cid, text="changed while pending", reason="r")
        self.assertEqual(str(ctx_p.exception), "amend_pending")
        self.assertEqual(m.register(3, "s:a", claim_id=w1.cid, withdraw={"reason": "wrong"}), w1)
        self.assertEqual((w1.state, w1.cause, m.debt.get(("s:a", ""), 0)), ("CORRECTED", "withdrawn", 0))
        self.assertEqual(m.lifetime[("s:a", "")], 1)

        # round-2 NOSEAT -> UNRESOLVED, still never_judged -> withdraw allowed, refute refused
        d3 = Driver()
        u = d3.declare(0, "s:a", False, False, 2, None, None, "s:a", "noseat claim", "", task="t")
        d3.dispatch(1, u.cid, "s:a")
        t_u = 1 + M.T_ROUND + M.T_ROUND
        d3.m.expire(t_u)
        self.assertEqual(u.state, "UNRESOLVED")
        self.assertTrue(d3.m.never_judged(u))
        self.assertEqual(d3.m.link_len(u), 0)
        self.assertEqual(d3.main_decision(t_u + 1, u.cid, "refute", reason="no"), "refused")
        compare_now(d3, t_u + 1, "T-f round2 NOSEAT")

        # T-h: amend_decided refused unless fix-full / fix-staged
        m2 = M.Model()
        c_d = m2.register(0, "s:a", label="ad", text="decided claim text", evidence=("e1",), downstream="implement", critical=True)
        m2.dispatch(1, c_d.cid); m2.verdict(2, c_d.cid, 1, 0, "REFUTE"); m2.verdict(3, c_d.cid, 1, 1, "REFUTE")
        m2.release_hold("s:a")
        m2.decision(4, c_d.cid, "hold-step", dtype="implement")
        with self.assertRaises(ValueError) as ctx_ad:
            m2.register(5, "s:a", claim_id=c_d.cid, text="reworded after hold-step", reason="r", downstream="implement", critical=True)
        self.assertEqual(str(ctx_ad.exception), "amend_decided")

    def test_parity_ti_tj_tk_pin_refuted_closed_and_carried_c9(self):
        # T-i, T-j, T-k: pin freezes drift; REFUTED gives no standing and releases step holds; CLOSED refused
        d = Driver()
        p = d.declare(0, "s:a", False, False, 1, "kernel-implement", None, "s:a", "pin claim", "",
                      evidence=("a.py",), evidence_hash={"a.py": "h1"})
        d.dispatch(1, p.cid, "s:a")
        d.verdict(2, p.cid, 1, 0, "CONFIRM", True, 1)
        d.verdict(3, p.cid, 1, 1, "CONFIRM", True, 1)
        self.assertFalse(d.m.has_standing("kernel-implement", [p.cid], current_hashes={"a.py": "drifted"}))
        d.pin(4, p.cid)
        compare_now(d, 4, "T-i pin")
        self.assertTrue(d.m.has_standing("kernel-implement", [p.cid], current_hashes={"a.py": "drifted"}))
        with self.assertRaises(ValueError) as ctx_cl:
            d.m.register(5, "s:a", claim_id=p.cid, text="new text", reason="r", downstream="kernel-implement")
        self.assertEqual(str(ctx_cl.exception), "closed")

        # T-j: REFUTED closes claim, releases step hold, gives no standing
        m = d.m
        r = m.register(6, "s:a", label="rj", text="refuted blocker", evidence=("b.py",), downstream="implement")
        m.dispatch(7, r.cid); m.verdict(8, r.cid, 1, 0, "REFUTE"); m.verdict(9, r.cid, 1, 1, "REFUTE")
        r.step["implement"] = {"opened": 9, "blocks": 0, "state": "open"}
        self.assertEqual(m.refuted(10, r.cid), "closed")
        self.assertEqual((r.state, m.step_effective(r, "implement")), ("REFUTED", "released"))
        self.assertFalse(m.has_standing("implement", [r.cid]))
        with self.assertRaises(ValueError) as ctx_rc:
            m.register(11, "s:a", claim_id=r.cid, text="retry refuted", reason="r", downstream="implement")
        self.assertEqual(str(ctx_rc.exception), "closed")

        # Fix link with carried charge: release at link for PASS/PENDING, at round 1 for REGISTERED,
        # ORPHANED moves carried to main, withdraw refused while carrying; also main_handoff (R7) after hold ended
        dc = Driver()
        p1 = dc.declare(0, "s:a", True, False, 3, "implement", None, "s:a", "pred1", "", task="tk", evidence=("e",))
        dc.dispatch(1, p1.cid, "s:a")
        dc.launch(2, p1.cid)
        dc.release_owner_hold(3, "s:a", "t4")
        self.assertEqual(p1.audit_owner, "s:main")
        # Reset an agent-owned claim whose hold ended before verdict -> main_handoff moves it + debt to s:main
        dc2 = Driver()
        p2 = dc2.declare(0, "s:a", True, False, 3, "implement", None, "s:a", "pred2", "", task="tk", evidence=("e",))
        dc2.dispatch(1, p2.cid, "s:a")
        dc2.launch(2, p2.cid)
        dc2.verdict(3, p2.cid, 1, 0, "REFUTE", True, 1)
        dc2.release_owner_hold(3, "s:a", "t4")
        dc2.verdict(4, p2.cid, 1, 1, "REFUTE", True, 1)
        dc2.main_handoff(5, p2.cid)
        self.assertEqual((p2.audit_owner, dc2.m.debt.get(("s:a", "tk"), 0), dc2.m.debt.get(("s:main", "tk"), 0)),
                         ("s:main", 0, 1))
        dc2.main_decision(6, p2.cid, "fix-full")
        fx = dc2.declare(7, "s:a", False, False, 1, "implement", None, "s:a", "fix1", "", task="tk", evidence=("e",), succeeds=p2.cid)
        self.assertEqual(fx.carried, {("s:main", "tk"): 1})
        self.assertEqual(dc2.withdraw(8, fx.cid, caller="s:a", reason="nope"), "refused")
        compare_now(dc2, 8, "carried before dispatch")
        dc2.dispatch(9, fx.cid, "s:a")
        self.assertEqual((fx.carried, dc2.m.debt.get(("s:main", "tk"), 0)), ({}, 1))
        compare_now(dc2, 9, "carried released at round 1")
        # PASS successor (declared after pred) releases carried immediately at the link
        dc3 = Driver()
        p3 = dc3.declare(0, "s:a", True, False, 3, "implement", None, "s:a", "pred3", "", task="tk", evidence=("e2",))
        dc3.dispatch(1, p3.cid, "s:a")
        dc3.verdict(2, p3.cid, 1, 0, "REFUTE", True, 1); dc3.verdict(3, p3.cid, 1, 1, "REFUTE", True, 1)
        dc3.release_owner_hold(4, "s:a", "t4")
        ps = dc3.declare(5, "s:a", False, False, 1, "implement", None, "s:a", "succ pass", "", task="tk", evidence=("e2",))
        dc3.dispatch(6, ps.cid, "s:a")
        dc3.verdict(7, ps.cid, 1, 0, "CONFIRM", True, 1); dc3.verdict(8, ps.cid, 1, 1, "CONFIRM", True, 1)
        dc3.main_decision(9, p3.cid, "fix-full", successor=ps.cid)
        self.assertEqual((p3.state, ps.carried, dc3.m.debt.get(("s:main", "tk"), 0)), ("CORRECTED", {}, 0))
        compare_now(dc3, 9, "PASS successor releases carried at link")

        # C9 exhaustion: agent key capped at 24, main key exempt
        mc = M.Model()
        for i in range(M.C9_LIFETIME):
            c = mc.declare(i * 10, "s:a", task="tk")
            self.assertEqual(mc.dispatch(i * 10 + 1, c.cid, "s:a"), "ok")
            mc.verdict(i * 10 + 2, c.cid, 1, 0, "CONFIRM")
            mc.verdict(i * 10 + 3, c.cid, 1, 1, "CONFIRM")
        c25 = mc.declare(1000, "s:a", task="tk")
        self.assertEqual(mc.dispatch(1001, c25.cid, "s:a"), "lifetime_cap")
        c_main = mc.declare(1002, "s:main", task="tk")
        mc.lifetime[("s:main", "tk")] = M.C9_LIFETIME
        self.assertEqual(mc.dispatch(1003, c_main.cid, "s:main"), "ok")

        # Hand-off R1/R5/R7 + owner end (REGISTERED -> ORPHANED, PENDING never-audited -> ORPHANED releases charged_rev)
        dh = Driver()
        hr = dh.declare(0, "s:a", False, False, 1, None, None, "s:a", "reg", "", task="tk")
        hp = dh.declare(1, "s:a", False, False, 1, None, None, "s:a", "pend", "", task="tk")
        dh.dispatch(2, hp.cid, "s:a")
        dh.release_owner_hold(3, "s:a", "t4")
        self.assertEqual((hr.state, hr.cause), ("ORPHANED", "never-dispatched"))
        self.assertEqual((hp.state, hp.cause, hp.charged, dh.m.debt.get(("s:main", "tk"), 0)),
                         ("ORPHANED", "never-audited", 0, 0))
        compare_now(dh, 3, "owner end")


if __name__ == "__main__":
    unittest.main(verbosity=2)
