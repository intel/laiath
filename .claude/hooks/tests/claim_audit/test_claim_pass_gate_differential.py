#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`pass_gate_decision` (the positive downstream gate of slice S7) versus `Model.has_standing` of the reference model: random traces of the
S1/S2 operations whose declares and amends draw the guarded downstream types (`S7_POOL`), with main Stops of the S5 decision
(`SD.stop_step`: C3, T1 hand-offs, lazy rows, the real subagent scan) and noise rows between, and at random steps a dispatch to a guarded or an
unguarded type from a main or a subagent caller, with and without `run_in_background`, whose header lists random, unknown, repeated and
over-cap ids in the comma or the JSON-array form (or has no header, a bad one, an empty list). At every dispatch: the decision is `pass_denied` exactly when
the type is guarded and the model has no standing for the ids listed (`Model.has_standing`, the oracle, never edited to fit the code), an
unguarded type allows with no row, a header fault denies, a delivered block equals the block of the dossiers of the standing ids, and the
rows the decision writes (`pass_denied`, `supplement_injected`, `supplement_fallback`, nothing else) are appended to the ledger; after EVERY
step the fold of the rows so far is compared with the model (S7 rows are audit-only: the state does not move). Seed floors for every
decision kind, both delivery modes, both callers and the background child. The 90-step traces with the reconcile path (seeds 300 to 399)
are in `test_claim_pass_gate_differential_reconcile.py` and the several-standing-ids traces (seeds 600 to 679) in
`test_claim_pass_gate_differential_several.py` (split out: this file ran 84-90 s against the 60 s `FILE_BUDGET_S`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_differential.py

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
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402
import test_claim_stop_differential as SD  # noqa: E402

SESSION = "s1"
PROVE = "main:Agent,subagent:Agent"
GUARDED = tuple(sorted(M.GUARDED))
UNGUARDED = ("implement", "check", "dstream-a", "claim-reviewer")
S7_KINDS = ("pass_denied", "supplement_injected", "supplement_fallback")
# Seed 174 (50 steps) disagrees between the fold and the model under the S7 pool with NO S7 row and NO stop row (a plain `random_trace` + `SD.compare`,
# measured): the R0-F-1 class of `test_claim_fold_differential.py` (a lazy deadline order the model walks in creation order); the oracle is not edited to fit
# the code. Named R0-B-1 in the S7 build report. Seeds 353 and 399 (inherited from the stop differential, whose pool and length differ) AGREE under this pool
# (measured in B3, ), so they run; `test_every_excluded_seed_really_disagrees` keeps the list honest: a seed that stops disagreeing must leave it.
KNOWN_MODEL_DISAGREEMENT = ()               # seed 174 left the list with the deferred round-2 charge (phase A, CAND-02): it now agrees
KNOWN_STEPS = {}                                # seed -> (steps, pool, mix) of the run that disagrees
# Seed 622 of the several-standing-claims test (pool of the two guarded types, all-CONFIRM mix, 120 steps) disagrees the same way with no S7 row and no stop row (a plain
# `random_trace` + `SD.compare`, measured in B3): the R0-F-1 class again; the other 79 seeds of 600-679 agree.
KNOWN_SEVERAL_STEPS = {}                          # seed 622 left the list with the deferred round-2 charge (phase A, CAND-02): it now agrees
KNOWN_SEVERAL = tuple(KNOWN_SEVERAL_STEPS)


def model_standing(d, typ, listed):
    """`(standing ids, [(id, reason class)])` of a dispatch to `typ` that lists `listed`, from the REFERENCE MODEL's claims only ( the oracle of the ids that reach the block, their
    order and the not-verified lines is not `PG.standing_check`, the code under test): a listed id is a standing one when its claim is a PASS, not superseded, with
    `downstream == typ`; repeats count once, in the order of first listing; any other id is one reason class: unknown, state, superseded or downstream."""
    ok, bad, seen = [], [], set()
    for x in listed:
        if x in seen:
            continue
        seen.add(x)
        c = d.m.claims.get(int(x[1:])) if x.startswith("c") and x[1:].isdigit() else None
        if c is None:
            bad.append((x, "unknown"))
        elif c.state != "PASS":
            bad.append((x, "state"))
        elif c.pass_superseded_by is not None:
            bad.append((x, "superseded"))
        elif c.downstream != typ:
            bad.append((x, "downstream"))
        else:
            ok.append(x)
    return ok, bad


REASON_TEXT = {"unknown": "unknown to this session", "state": "state ", "superseded": "PASS superseded by", "downstream": "PASS is for"}


def header(rng, ids):
    if not ids:
        return "claim_ids: []"                              # an empty comma form is a bad header (a parser fact): the empty list is `[]`
    form = rng.random()
    if form < 0.5:
        return "claim_ids: " + ",".join(ids)
    if form < 0.8:
        return "claim_ids: " + json.dumps(ids)
    return "  \n\nclaim_ids: " + ", ".join(ids)             # blank lines first, then the line, spaces after the commas


def pick_listed(d, rng, typ):
    """The ids a dispatch lists, as ledger ids: standing ones of `typ`, other claims, unknown, repeats; at most batch_cap unless over-cap."""
    claims = list(d.m.claims.values())
    good = [SD.fid(c.cid) for c in claims if c.state == "PASS" and c.pass_superseded_by is None and c.downstream == typ]
    other = [SD.fid(c.cid) for c in claims]
    if len(good) >= 2 and rng.random() < 0.3:                       # several standing ids ( their order and the not-verified ones after them are compared with the model)
        out = rng.sample(good, rng.choice([2, 3]) if len(good) >= 3 else 2)
        if len(out) < 3 and other and rng.random() < 0.5:
            out.append(rng.choice(other))
        return out
    out = []
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3])):
        r = rng.random()
        if r < 0.45 and good:
            out.append(rng.choice(good))
        elif r < 0.75 and other:
            out.append(rng.choice(other))
        elif r < 0.85 and out:
            out.append(out[0])                              # a repeat
        else:
            out.append(rng.choice(["c999", "nope", "c0"]))
    return out


PROOFS = ("main:Agent,subagent:Agent",) * 11 + ("main:Agent",) * 3 + ("subagent:Agent",) * 3 + ("",) * 3
UPDATES = ("", "") * 4 + ("main:Agent,subagent:Agent",) * 8 + ("main:Agent",) * 2 + ("subagent:Agent",) * 2


def named(spec):
    return {x.strip() for x in spec.split(",") if x.strip()}


def ks_for(ts, mode):
    """The kill-switch triple of one call, as the hook's `kill_switch_eval` returns it: none, honoured (flag_off), invalid, expired."""
    if mode == "none":
        return (False, "", [])
    value = {"off": f"S7:{int(ts) + 600}", "invalid": "S7:not-a-number", "expired": f"S7:{int(ts) - 5}"}[mode]
    return L.kill_switch_eval("/nonexistent-claim-root", "S7", ts, env={"CLAIM_GATE_BYPASS": value})


def gate_check(d, ts, rng, stats):
    d.m.expire(ts)
    fold = F.fold(d.rows, ts)
    guarded = rng.random() < 0.8
    typ = rng.choice(GUARDED if guarded else UNGUARDED)
    caller = "subagent" if rng.random() < 0.35 else "main"
    listed = pick_listed(d, rng, typ)
    r = rng.random()
    over = False
    if r < 0.08:
        prompt, fault = "no header here\nwork", "no_header"
    elif r < 0.14:
        prompt, fault = "claim_ids: c1,,c2\nwork", "bad_header"
    elif r < 0.20:
        prompt, fault = "claim_ids: []\nwork", "no_standing"
    elif r < 0.26:
        listed = ["c%d" % i for i in range(1, S.const("cite_cap") + 2)]      # over the citation cap ( `cite_cap`, not batch_cap)
        prompt, fault, over = header(rng, listed) + "\nwork", "bad_header", True
    else:
        prompt, fault = header(rng, listed) + "\nwork", None
    payload = {"session_id": SESSION, "tool_name": rng.choice(["Agent", "Task"]), "tool_use_id": f"tu{len(d.rows)}",
               "tool_input": {"subagent_type": typ, "prompt": prompt}}
    missing_tuid = rng.random() < 0.12
    if missing_tuid:
        del payload["tool_use_id"]
        stats.hit("gate-no-tool-use-id")
    if rng.random() < 0.3:
        payload["tool_input"]["run_in_background"] = True
        stats.hit("gate-background")
    if caller == "subagent":
        payload["agent_id"] = "a1"
    prove, update = rng.choice(PROOFS), rng.choice(UPDATES)
    env = {"CLAIM_GATE_PROVE": prove}
    unproved = {"main:Agent", "subagent:Agent"} - named(prove)
    if unproved:
        env["_CLAIM_TEST_UNPROVE"] = ",".join(sorted(unproved))
    if update:
        env["CLAIM_GATE_PROVE_UPDATE"] = update
    ks_mode = rng.choice(("none",) * 14 + ("off",) * 2 + ("invalid",) * 2 + ("expired",))
    ks = ks_for(ts, ks_mode)
    ints = [int(x[1:]) for x in listed if x[1:].isdigit() and int(x[1:]) in d.m.claims]
    standing = d.m.has_standing(typ, ints) if not fault and not over else False
    pasted = False
    if guarded and standing and rng.random() < 0.5:                # the author already pasted the block: the prompt holds it before the call
        ids_, nv_ = PG.standing_check(fold, typ, listed)
        blk, _c = R.supplement_block([fold.dossier(c) for c in ids_], nv_)
        payload["tool_input"]["prompt"] = prompt = prompt + "\n\n" + blk
        pasted = True
    m_ok, code_bad = [], []
    if guarded and not fault and not over:                         # the ids that reach the block, their order and the not-verified lines are compared with the model, not built from the code under test
        m_ok, m_bad = model_standing(d, typ, listed)
        code_ok, code_bad = PG.standing_check(fold, typ, listed)
        assert m_ok == code_ok and [i for i, _c in m_bad] == [i for i, _w in code_bad], (typ, listed, m_ok, code_ok, m_bad, code_bad)
        assert all(w.startswith(REASON_TEXT[cls]) for (_i, cls), (_j, w) in zip(m_bad, code_bad)), (m_bad, code_bad)
        assert bool(m_ok) == d.m.has_standing(typ, ints), (typ, listed)
        stats.hit("oracle-standing-ids")
        if len(m_ok) >= 2:
            stats.hit("oracle-two-standing")
        if m_ok and m_bad:
            stats.hit("oracle-not-verified-lines")
    res, specs = PG.pass_gate_decision(payload, d.rows, F.fold(d.rows, ts), ts, ks=ks, env=env)
    kinds = [s[0] for s in specs]
    stats.hit("caller-" + caller)
    if not guarded:
        assert res["decision"] == "allow" and specs == [] and res["kind"] is None and res.get("updated_input") is None, (typ, res, specs)
        stats.hit("unguarded-allow")
        return
    stats.hit("guarded")
    assert set(kinds) <= set(S7_KINDS) | {"hook_gap", "flag_off", "bypass"}, specs
    if ks_mode == "off":                                           # an honoured kill switch wins over everything below
        assert res["decision"] == "allow" and res.get("updated_input") is None and res["kind"] is None, res
        assert set(kinds) <= {"flag_off"}, specs
        stats.hit("ks-off")
    elif not S.combo_proved(caller, "Agent", env):
        assert res["decision"] == "allow" and res.get("updated_input") is None and res["kind"] is None, res
        assert not set(kinds) & set(S7_KINDS) and set(kinds) <= {"hook_gap", "bypass"}, specs
        gaps = [s[3] for s in specs if s[0] == "hook_gap"]
        assert all(g.get("kind") in ("combo_unproved", "field_unreadable") for g in gaps), specs
        stats.hit("combo-unproved")
    else:
        if ks_mode == "invalid":
            assert kinds.count("bypass") <= 1 and (kinds.count("bypass") == 1 or any(r_["kind"] == "bypass" for r_ in d.rows)), specs
            stats.hit("ks-invalid")
        proved_update = f"{caller}:Agent" in S.schema()["updated_input_proved"] or f"{caller}:Agent" in named(update)
        assert [k for k in kinds if k in S7_KINDS], specs
        if fault or over or not standing:
            assert res["decision"] == "deny" and res["kind"] == "pass_denied" and res.get("updated_input") is None, (typ, listed, prompt, res)
            assert kinds.count("pass_denied") == 1 and "supplement_injected" not in kinds and "supplement_fallback" not in kinds, specs
            row = [s for s in specs if s[0] == "pass_denied"][0]
            why = row[3]["why"]
            if over:
                assert why == "bad_header", why
                stats.hit("deny-over-cap")
            elif fault:
                assert why == fault, (why, fault, prompt)
                stats.hit("deny-" + fault)
            else:
                assert why == "no_standing", why
                stats.hit("deny-no-standing")
        else:
            block, _cut = R.supplement_block([fold.dossier(c) for c in m_ok], code_bad)         # the ids are the model's, compared with the code's above
            sha = PG.block_sha(block)
            row = [s for s in specs if s[0] in ("supplement_injected", "supplement_fallback")]
            if pasted:                                             # the prompt holds the block: never added twice, never denied
                assert res["decision"] == "allow" and res.get("updated_input") is None, res
                assert len(row) == 1 and row[0][0] == "supplement_injected" and row[0][3]["mode"] == "pasted" and row[0][3]["block_sha"] == sha, specs
                stats.hit("allow-pasted")
            elif proved_update:
                assert res["decision"] == "allow" and res["updated_input"]["prompt"] == prompt + "\n\n" + block, res
                assert len(row) == 1 and row[0][0] == "supplement_injected" and row[0][3]["mode"] == "updated_input", specs
                assert row[0][3]["block_sha"] == sha
                stats.hit("allow-supplement_injected:updated_input")
            elif any(r_["kind"] == "supplement_fallback" and r_["data"].get("downstream") == typ and r_.get("owner") == L.owner_key(SESSION, payload.get("agent_id"))
                     and (r_["data"].get("prompt_sha") == PG.prompt_sha(prompt)
                          or (sorted(r_["data"].get("ids") or []) == sorted(m_ok) and r_["data"].get("block_sha") == sha)) for r_ in d.rows):   # owner and type, plus the prompt sha or the ids and block
                assert res["decision"] == "allow" and res.get("updated_input") is None, res         # this very dispatch was denied once before
                assert [s[3]["outcome"] for s in specs if s[0] == "supplement_fallback"] == ["allowed_without"], specs
                stats.hit("allow-fallback-repeat")
            else:
                assert res["kind"] == "supplement_fallback" and res["decision"] == "deny" and kinds.count("supplement_fallback") == 1, (res, specs)
                fb = [s for s in specs if s[0] == "supplement_fallback"][0]
                assert fb[3]["outcome"] == "denied" and fb[3]["block_sha"] == sha and block.split("\n")[0] in res["text"], specs
                stats.hit("deny-fallback")
                d.rows = L.pseudo_rows(d.rows, specs, ts)
                other = json.loads(json.dumps(payload))            # a re-worded retry with the same claims and block is the same dispatch
                other["tool_input"]["prompt"] = prompt + "\nand one more thing"
                res3, specs3 = PG.pass_gate_decision(other, d.rows, F.fold(d.rows, ts), ts, ks=ks, env=env)
                assert res3["decision"] == "allow" and [s[3]["outcome"] for s in specs3 if s[0] == "supplement_fallback"] == ["allowed_without"], (res3, specs3)
                stats.hit("allow-fallback-reworded")
                res2, specs2 = PG.pass_gate_decision(payload, d.rows, F.fold(d.rows, ts), ts, ks=ks, env=env)   # the same call again: satisfied
                assert res2["decision"] == "allow" and [s[0] for s in specs2 if s[0] in S7_KINDS] == ["supplement_fallback"], (res2, specs2)
                assert [s[3]["outcome"] for s in specs2 if s[0] == "supplement_fallback"] == ["allowed_without"], specs2
                stats.hit("allow-after-fallback")
                specs = specs2
    if missing_tuid and ks_mode != "off" and S.combo_proved(caller, "Agent", env):
        assert any(s[0] == "hook_gap" and s[3].get("what") == "tool_use_id" for s in specs) or any(
            r_["kind"] == "hook_gap" and (r_.get("data") or {}).get("what") == "tool_use_id" for r_ in d.rows), specs
        stats.hit("gap-tool-use-id")
    d.rows = L.pseudo_rows(d.rows, specs, ts)
    SD.compare(d, ts, f"after pass gate {typ}")


def noise(d, ts, rng, stats):
    kind = rng.choice(["child_launched", "agent_write_attempt", "hook_gap"])
    data = {"child_launched": {"tool": "Agent", "child_type": rng.choice(["implement", "explore"])},
            "agent_write_attempt": {"tool": "Write", "target": "x.py"}, "hook_gap": {"kind": "field_unreadable", "what": "tool_use_id"}}[kind]
    d.rows.append({"seq": len(d.rows) + 1, "at": ts, "kind": kind, "claim_id": None, "owner": "s1:main", "data": data})
    stats.hit("noise-" + kind)


def run_trace(seed, steps, stats, pool=None, mix=None):
    srng = random.Random(seed + 5151)
    seen, headless = {}, srng.random() < 0.3

    def on_step(d, ts):
        SD.compare(d, ts, f"seed {seed}")
        r = srng.random()
        if r < 0.35:
            gate_check(d, ts, srng, stats)
        elif r < 0.43:
            noise(d, ts, srng, stats)
        elif r < 0.62:
            SD.stop_step(d, ts, srng, stats, seen, headless, None)

    sch = S.schema()
    old = dict(sch["constants"])
    sch["constants"]["ladder_notice_claims_max"], sch["constants"]["stop_reason_max_chars"] = 1000, 10_000_000
    try:
        return D.random_trace(random.Random(seed), steps, on_step, owners=SD.OWNERS, downstream=pool or D.S7_POOL,
                              mix=mix or (D.SPLIT_MIX if seed % 5 == 0 else D.S7_MIX))
    finally:
        sch["constants"].update(old)


FLOORS = ("guarded", "unguarded-allow", "deny-no_header", "deny-bad_header", "deny-over-cap", "deny-no-standing", "deny-no_standing", "deny-fallback",
          "allow-after-fallback", "allow-supplement_injected:updated_input",
          "ks-off", "ks-invalid", "combo-unproved", "allow-pasted", "allow-fallback-reworded", "gap-tool-use-id", "gate-no-tool-use-id",
          "caller-main", "caller-subagent", "gate-background", "oracle-standing-ids", "oracle-not-verified-lines", "noise-child_launched", "noise-agent_write_attempt", "noise-hook_gap")


class TestPassGateDifferential(unittest.TestCase):
    def test_every_dispatch_and_every_step_agrees_with_the_reference_model(self):
        stats = SD.Stats()
        for seed in (x for x in range(0, 200) if x not in KNOWN_MODEL_DISAGREEMENT):
            run_trace(seed, 50, stats)
        for k in FLOORS:
            self.assertGreater(stats.get(k, 0), 3, (k, dict(stats)))
        self.assertGreater(sum(v for k, v in stats.items() if k.startswith(("deny-", "allow-"))), 300, dict(stats))

    def test_every_excluded_seed_really_disagrees(self):
        """an excluded seed removes a passing trace when it agrees; each seed of the list must still disagree at its length, with the model as the oracle."""
        self.assertEqual(sorted(KNOWN_STEPS), sorted(KNOWN_MODEL_DISAGREEMENT))
        for seed, (steps, pool, mix) in list(KNOWN_STEPS.items()) + list(KNOWN_SEVERAL_STEPS.items()):
            with self.assertRaises(AssertionError, msg=f"seed {seed} agrees now: take it out of the exclusion list"):
                run_trace(seed, steps, SD.Stats(), pool=pool, mix=mix)
        for seed in (353, 399):                                       # inherited exclusions of other files: they agree under this pool
            run_trace(seed, 90, SD.Stats())

    def test_the_model_oracle_of_the_standing_ids_is_not_the_code(self):
        """`model_standing` reads only the model's claims; fed a claim set it has the expected ids, order and reason classes."""
        class C:
            def __init__(self, state, down, sup=None):
                self.state, self.downstream, self.pass_superseded_by = state, down, sup

        class DD:
            class m:
                claims = {1: C("PASS", "t"), 2: C("PASS", "u"), 3: C("DECLARED", "t"), 4: C("PASS", "t", 5)}
        self.assertEqual(model_standing(DD, "t", ["c3", "c1", "c1", "c2", "c4", "c9", "nope"]),
                         (["c1"], [("c3", "state"), ("c2", "downstream"), ("c4", "superseded"), ("c9", "unknown"), ("nope", "unknown")]))

    def test_the_decision_never_moves_the_model_state(self):
        """The same trace with and without the pass-gate steps ends in the same fold state (S7 rows are audit-only)."""
        for seed in range(40):
            a, ts = D.random_trace(random.Random(seed), 60, downstream=D.S7_POOL, mix=D.S7_MIX)
            b_rows = list(a.rows)
            stats = SD.Stats()
            rng = random.Random(seed)
            for _ in range(8):
                gate_check(a, ts, rng, stats)
            self.assertEqual(D.snapshot_fold(F.fold(a.rows, ts)), D.snapshot_fold(F.fold(b_rows, ts)), seed)


if __name__ == "__main__":
    unittest.main()
