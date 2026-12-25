#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`author_decision` and the hold rules of the fold versus `Model.author_stop` of the reference model: random traces of the
S1/S2 operations (declare, amend, dispatch, launch, verdict, supersede, time) with author stops mixed in at random times for
two authors. At every author stop the model's answer (`wait`, `idle`, `block`, `noclaim`, `ceiling`, `t4`, `release`) and the hook's decision are compared, the rows
the hook wrote are appended to the ledger, and after EVERY step the fold of the rows so far is compared with the model: every
claim's state and cause, every owner's counted blocks, live flag and T4 anchor. Every outcome-row shape that the model knows
is fed: open rounds (wait and the free block), defects (REGISTERED, UNRESOLVED, FAIL of grade 1, 2 and 3, blocking class), the
safety-ceiling release (CA-3: after `C8_author_hold_ceiling` blocks, free ones included; also with the constant lowered), the author that owns
no claim (G14: `author-no-claim`), the T4 release (with the constant lowered below the T2 expiry, the only way a ledger reaches it), the ORPHANED and
AWAITING_MAIN hand-offs, `corrected` and `acknowledged` closures, and a return that is admissible at every step. The EXTENDED
traces (`ext_step`, R1-C-7) feed the return side the model has no notion of as a rule over the model's own answer: a grammar
defect, an empty claims array, a foreign id, a `waiting` return (with and without a background child, and while an own round is open),
a missing artifact, a stale ref and a reconcile that repairs a verdict during the stop. A defect of a return counts exactly the block
the model counts for the defect state (so the oracle is `author_stop` itself; G18: the return is judged even when no claim is outstanding),
a `waiting` return with a child is the one allow that keeps the hold live (G19: it still writes its closed dispositions), and `main_stop` is called on a copy of the model after every step: a live author hold is never main's.

The traces of the long, T4 and free-wait runs live in `test_claim_author_differential_long.py` and `test_claim_author_differential_t4_wait.py`
(CA-4, DR-F19: the one file took 125 s, over the 60 s `FILE_BUDGET_S`); they import the trace machinery of this file.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_differential.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_differential.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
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
import claim_reference_model as M  # noqa: E402
import test_claim_fold_differential as D  # noqa: E402

SESSION = "s1"
AUTHORS = ("s1:a1", "s1:a2")
OWNERS = AUTHORS + ("main",)               # the bare `main` is the model's main (no hold)


class Everything:
    """File facts for a return that is admissible in every respect the model has no notion of."""

    def exists(self, path):
        return True

    def newer_than(self, path, ts):
        return True


class Facts:
    """File facts with two paths that fail: the artifact `gone.md` does not exist and the ref `stale.py` is older than the verdict."""

    def exists(self, path):
        return path != "gone.md"

    def newer_than(self, path, ts):
        return path != "stale.py"


LAZY = {"no_seat", "round_complete", "orphaned"}      # the rows of an expiry that fell due since the last row (H-23)


def repair_anchor(d, stats):
    """The oracle's T4 anchor, repaired where the model is known to be wrong (R0-F-1, the model walks the claims of one owner in
    creation order inside one `expire`, so a later claim's earlier deadline overwrites `opened` with an earlier time while the
    fold takes the deadlines in order and keeps the latest): the latest opening among the owner's claims is the anchor. Counted in
    `stats` so the test shows how often the model needed it."""
    for owner, h in d.m.owner_hold.items():
        latest = max([h["opened"]] + [t for c in d.m.claims.values() if c.owner == owner for r, t in c.opened.items()
                                   if not (c.charge_due and r == c.round)])     # an uncharged round 2 restarts nothing (CAND-02)
        if latest != h["opened"]:
            stats.hit("model-anchor-repaired")
            h["opened"] = latest


class Stats(dict):
    def hit(self, k):
        self[k] = self.get(k, 0) + 1


def report(claims, disp):
    return "done\n```json\n" + json.dumps({"claims": claims, "claim-dispositions": disp,
                                          "status": {"state": "done", "artifact": "out.md"}}) + "\n```\n"


def closable(f, c):
    return c.state == "FAIL" and not f.blocking(c) and c.sev in (1, 2)


VARIANTS = ("grammar", "empty", "foreign", "waiting", "waiting-own", "artifact", "stale-ref", "reconcile", "multi")
# The order in which a defect of a return wins, restated here (not read from the hook): DR-S3-20.
KIND_ORDER = ("author-grammar", "author-empty-claims", "author-foreign-id", "author-unknown-finding", "author-no-ref",
              "author-corrected-not-allowed", "author-ack-not-allowed", "author-outstanding-claims", "author-waiting-no-child",
              "author-artifact-missing")


def model_release(m, owner):
    """The hand-off of `Model.author_stop` (`Model.release_hold`)."""
    m.release_hold(owner)


def ext_step(d, ts, rng, stats, owner, variant):
    """One stop of `owner` with a return of the given variant (see VARIANTS): the expected outcome is derived from the model's state,
    the hook's decision is compared with it, the model takes the same step, and the fold and the model are compared after the rows."""
    d.m.expire(ts)
    repair_anchor(d, stats)
    f = F.fold(d.rows, ts)
    mine = [cid for cid, c in f.claims.items() if c.owner == owner]
    pre = []
    if variant == "reconcile":
        pend = [cid for cid in mine if f.claims[cid].state == "PENDING"]
        if pend:                                   # the stub finds two CONFIRM answers of the first open round
            cid, c = pend[0], f.claims[pend[0]]
            pre = [("verdict", cid, owner, {"round": c.round, "revision": c.revision, "seat": f"s{i}", "verdict": "CONFIRM",
                                           "prompt_ok": True}, ts) for i in (0, 1)]
            for i in (0, 1):
                d.m.verdict(ts, int(cid[1:]), c.round, i, "CONFIRM", True, c.revision)
            f = F.fold(L.pseudo_rows(d.rows, pre, ts), ts)
            stats.hit("reconcile-verdicts")
        else:
            variant = "grammar"
    h = d.m.owner_hold.get(owner)
    live = bool(h and h["live"])
    pending = [c for c in mine if f.claims[c].state == "PENDING"]
    defects = [c for c in mine if f.claims[c].state in ("REGISTERED", "UNRESOLVED", "FAIL")]
    expired = bool(pending) and live and ts - h["opened"] >= M.AUTHOR_WAIT_MAX
    closable_ids = [c for c in defects if closable(f, f.claims[c])]
    all_closable = bool(defects) and len(closable_ids) == len(defects)
    if variant in ("stale-ref", "multi"):
        sev2 = [c for c in closable_ids if f.claims[c].sev == 2]
        if not sev2:
            variant = "grammar"
    disps = []
    for cid in closable_ids:
        c = f.claims[cid]
        act = "corrected" if c.sev == 2 else "acknowledged"
        ref = ("stale.py" if variant in ("stale-ref", "multi") and cid == sev2[0] else "fix.py") if act == "corrected" else ""
        disps += [{"claim_id": cid, "finding_id": i, "action": act, "ref": ref} for i in f.finding_ids(cid)[1]]
    if variant == "multi":              # two defects of different kinds in either list order: the kind first in KIND_ORDER wins
        disps.insert(rng.randint(0, len(disps)), {"claim_id": sev2[0], "finding_id": "f9.9.9", "action": "corrected", "ref": "fix.py"})
    claims = list(mine) if mine else ["c0"]
    child = variant == "waiting" and rng.random() < 0.5
    if variant == "grammar":
        text = "I am done, nothing else."
    elif variant == "empty":
        text = report([], disps)
    elif variant == "foreign":
        text = report(claims + ["zz9"], disps)
    elif variant in ("waiting", "waiting-own"):
        text = "done\n```json\n" + json.dumps({"claims": claims, "claim-dispositions": disps, "status": {"state": "waiting", "artifact": ""}}) + "\n```\n"
    elif variant == "artifact":
        text = "done\n```json\n" + json.dumps({"claims": claims, "claim-dispositions": disps, "status": {"state": "done", "artifact": "gone.md"}}) + "\n```\n"
    elif variant == "reconcile":
        text = report(claims, [])
    else:
        text = report(claims, disps)
    rows = d.rows
    fold = F.fold(rows, ts)
    agent = owner.rsplit(":", 1)[-1]

    def rec(root, session, fold_, now, rows_, sub):
        return list(pre)

    def decide(waited_flag):
        view = {"agent_type": "debug", "agent_id": agent, "session_id": SESSION, "report": text, "fs": Facts(), "background": child,
                "waited": waited_flag, "reconcile_now": True, "root": "/x", "subagents_dir": "/x/sub" if variant == "reconcile" else None}
        return A.author_decision(view, rows, fold, ts, None, rec if variant == "reconcile" else None)

    def counted(kind):
        out = d.m.author_stop(ts, owner, defect=True)
        res, specs = decide(False)
        if out == "block":
            assert (res["decision"], res.get("kind"), res.get("free")) == ("block", kind, False), (res, kind, variant, owner, ts)
            stats.hit("ext-" + kind)
        else:
            assert (out, res["decision"], res.get("cause")) == ("ceiling", "handed", "ceiling"), (out, res, variant, owner, ts)
            stats.hit("ext-handed-ceiling")
        return specs

    def close_in_model():
        for cid in closable_ids:                      # G19: a `waiting` return writes its dispositions, so the closable claims close
            out = (d.m.corrected if f.claims[cid].sev == 2 else d.m.acknowledged)(ts, int(cid[1:]))
            assert out == "closed", (cid, out)

    if h is not None and not h["live"]:
        assert d.m.author_stop(ts, owner) == "release"
        res, specs = decide(False)
        assert res["decision"] == "allow", res
        stats.hit("ext-no-hold")
    elif h is None or not mine:                       # G14: an author with no claim is blocked, whatever it returns
        out = d.m.author_stop(ts, owner)
        res, specs = decide(False)
        if out == "noclaim":
            assert (res["decision"], res.get("kind"), res.get("free")) == ("block", "author-no-claim", False), res
            stats.hit("ext-author-no-claim")
        else:
            assert (out, res["decision"], res.get("cause")) == ("ceiling", "handed", "ceiling"), (out, res)
            stats.hit("ext-handed-ceiling")
    elif pending and expired:
        assert d.m.author_stop(ts, owner) == "t4"
        res, specs = decide(False)
        assert (res["decision"], res.get("cause")) == ("handed", "t4"), res
        stats.hit("ext-handed-t4")
    elif pending and variant in ("waiting", "waiting-own"):
        out = d.m.count_block(owner)
        res, specs = decide(False)
        if out == "block":
            assert (res["decision"], res.get("kind"), res.get("free")) == ("block", "author-waiting-own-round", False), res
            stats.hit("ext-author-waiting-own-round")
        else:
            assert (res["decision"], res.get("cause")) == ("handed", "ceiling"), res
            stats.hit("ext-handed-ceiling")
    elif pending:
        out = d.m.author_stop(ts, owner, background=child)                 # once: an idle stop spends a block in the model (BD-4: a running child waits)
        assert out in ("wait", "idle", "ceiling"), out
        res, specs = decide(False)
        if out == "wait":
            assert res["decision"] == "wait", res
            res, specs = decide(True)
            if d.m.wait_end(owner) == "freeblock":
                assert (res["decision"], res.get("kind"), res.get("free")) == ("block", "author-round-open", True), res
                stats.hit("ext-free-block")
            else:
                assert (res["decision"], res.get("cause")) == ("handed", "ceiling"), res
                stats.hit("ext-handed-ceiling")
        elif out == "idle":
            assert (res["decision"], res.get("kind"), res.get("free")) == ("block", "author-round-idle", False), res
            stats.hit("ext-idle-counted-block")
        else:
            assert (res["decision"], res.get("cause")) == ("handed", "ceiling"), res
            stats.hit("ext-idle-handed-ceiling")
    elif not defects:
        # G18: the return is judged although nothing is outstanding: a defect of its own is a block, a `waiting` return with a child is
        # allowed (the hold stays live), an admissible return closes the hold
        own = {"grammar": "author-grammar", "empty": "author-empty-claims", "foreign": "author-foreign-id",
               "waiting": "author-waiting-no-child", "waiting-own": "author-waiting-no-child", "artifact": "author-artifact-missing"}
        if variant in ("waiting", "waiting-own") and child:
            res, specs = decide(False)
            assert (res["decision"], res.get("why")) == ("allow", "waiting"), res
            assert "closed_disposition" in [x[0] for x in specs], specs
            stats.hit("ext-allow-waiting")
        elif variant in own:
            specs = counted(own[variant])
        else:
            assert d.m.author_stop(ts, owner) == "release"
            res, specs = decide(False)
            assert (res["decision"], res.get("why")) == ("allow", "closed"), res
            stats.hit("ext-allow-closed")
    elif variant == "grammar":
        # no return block while every defect is UNRESOLVED gets the unresolved text (kind author-outstanding-claims), never the "hook waits" grammar text
        specs = counted("author-outstanding-claims" if all(f.claims[c].state == "UNRESOLVED" for c in defects) else "author-grammar")
    elif variant == "empty":
        specs = counted("author-empty-claims")
    elif variant == "foreign":
        specs = counted("author-foreign-id")
    elif variant == "stale-ref":
        specs = counted("author-corrected-not-allowed")
    elif variant == "multi":
        specs = counted(min(("author-unknown-finding", "author-corrected-not-allowed"), key=KIND_ORDER.index))
    elif variant == "reconcile":
        specs = counted("author-outstanding-claims")
    elif variant in ("waiting", "waiting-own") and all_closable and child:
        res, specs = decide(False)                                         # H-11 (G19): allowed, the dispositions are written, the hold stays live
        assert (res["decision"], res.get("why")) == ("allow", "waiting"), res
        assert "closed_disposition" in [x[0] for x in specs], specs
        close_in_model()
        stats.hit("ext-allow-waiting")
    elif variant in ("waiting", "waiting-own"):
        specs = counted("author-waiting-no-child" if all_closable else "author-outstanding-claims")
    elif variant == "artifact":
        specs = counted("author-artifact-missing" if all_closable else "author-outstanding-claims")
    else:
        raise AssertionError(variant)
    d.rows = L.pseudo_rows(d.rows, specs, ts)
    f2 = F.fold(d.rows, ts)
    mh, fh = d.m.owner_hold.get(owner), f2.hold_state(owner)
    assert (mh is None) == (fh is None), (mh, fh)
    if mh is not None:
        assert (fh["opened"], fh["blocks"], fh["stops"], fh["live"]) == (mh["opened"], mh["blocks"], mh["stops"], mh["live"]), (variant, mh, fh, owner, ts)
    assert D.snapshot_fold(f2) == D.snapshot_model(d.m), f"claims differ after the {variant} stop of {owner} at {ts}"


def main_stop_leaves_live_holds_alone(d, ts, stats):
    """`main_stop` on a copy of the model: no claim of an owner whose hold is live changes (an author hold is live: not main's yet),
    and the fold's `owner_hold_live` is the model's `_live` for every owner."""
    import copy
    f = F.fold(d.rows, ts)
    for owner in {c.owner for c in d.m.claims.values()}:
        assert f.owner_hold_live(owner) == d.m._live(owner), (owner, f.holds.get(owner), d.m.owner_hold.get(owner))
    m2 = copy.deepcopy(d.m)
    live = {cid: (c.state, c.cause) for cid, c in m2.claims.items() if m2._live(c.owner)}
    m2.main_stop(ts)
    assert {cid: (c.state, c.cause) for cid, c in m2.claims.items() if cid in live} == live
    stats.hit("main-stop-live" if live else "main-stop-no-live")


def author_step(d, ts, rng, stats, owner, waited=None, handback=False):
    """One stop of `owner`: the model's answer against the hook's decision; the hook's rows are applied to the ledger. `handback`: the
    author already delivered its SubagentHandback (NF-03, R1-srev-1: an idle round or REGISTERED claims go to main at once)."""
    d.m.expire(ts)
    repair_anchor(d, stats)
    f = F.fold(d.rows, ts)
    mine = [cid for cid, c in f.claims.items() if c.owner == owner]
    h = d.m.owner_hold.get(owner)
    live = bool(h and h["live"])
    pending = any(f.claims[c].state == "PENDING" for c in mine)
    defects = [c for c in mine if f.claims[c].state in ("REGISTERED", "UNRESOLVED", "FAIL")]
    # a return that disposes of failed claims: applied by the model only when the hook will allow it (a hold that is live, no open
    # round, and nothing outstanding after the dispositions); otherwise the dispositions are sent and change nothing
    disps, want = [], []
    if live and not pending:
        for cid in defects:
            c = f.claims[cid]
            if closable(f, c) and rng.random() < 0.7:
                want.append(cid)
    all_closed = live and not pending and defects and set(want) == set(defects)
    for cid in want:
        c = f.claims[cid]
        act = "corrected" if c.sev == 2 else "acknowledged"
        disps += [{"claim_id": cid, "finding_id": i, "action": act, "ref": "fix.py" if act == "corrected" else ""}
                  for i in f.finding_ids(cid)[1]]
    if all_closed:
        for cid in want:
            c = f.claims[cid]
            out = (d.m.corrected if c.sev == 2 else d.m.acknowledged)(ts, int(cid[1:]))
            assert out == "closed", (cid, out)
    if not mine:
        handback = False  # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG, evidence: _claim_author.py _handback_decision: a zero-claim hand-back is the gate's deny / plain stop, pinned in test_author_stop_rule_table.py (no claim and deny cap spent); the model's noclaim row only covers the pre-hand-back block
    claims = list(mine) if mine else ["c0"]
    model = d.m.author_stop(ts, owner, handback=handback) if handback else d.m.author_stop(ts, owner)
    rows = d.rows
    fold = F.fold(rows, ts)
    agent = owner.rsplit(":", 1)[-1]

    def decide(waited_flag):
        view = {"agent_type": "debug", "agent_id": agent, "session_id": SESSION, "report": report(claims, disps), "fs": Everything(),
                "background": False, "waited": waited_flag, "reconcile_now": True, "root": "/x", "subagents_dir": None,
                "handback_delivered": handback}
        return A.author_decision(view, rows, fold, ts)

    if model == "wait":
        if waited is None:                                                  # the wait loop: first the wait, then its end
            res, specs = decide(False)
            assert res["decision"] == "wait", res
            assert set(s[0] for s in specs) <= LAZY | {"hold_opened_author"}, specs
            stats.hit("wait")
            specs0 = specs
            res, specs = decide(True)
            assert specs[:len(specs0)] == specs0 or [s[0] for s in specs][-1] in ("hold_block", "handed_to_main"), specs
        else:
            res, specs = decide(waited)
        if handback and d.m.wait_end(owner, handback=True) == "idle-after-report":    # RCA fix 2: a delivered handback hands off at the wait end
            assert (res["decision"], res.get("cause"), res.get("kind")) == ("handed", "idle-after-report", None), res
            assert "hold_block" not in [s[0] for s in specs], specs
            stats.hit("handed-idle-after-report-wait-end")
        elif d.m.wait_end(owner) == "freeblock":                            # the end of the wait: a free block, counted toward the ceiling
            assert (res["decision"], res["kind"], res["free"]) == ("block", "author-round-open", True), res
            stats.hit("free-block")
        else:
            assert (res["decision"], res.get("cause")) == ("handed", "ceiling"), res
            stats.hit("handed-ceiling")
    elif model == "idle":
        res, specs = decide(False)
        assert (res["decision"], res.get("kind"), res["free"]) == ("block", "author-round-idle", False), res
        stats.hit("idle-counted-block")
    elif model == "block":
        res, specs = decide(False)
        assert (res["decision"], res.get("kind")) == ("block", "author-outstanding-claims"), (res, model, owner, ts)
        stats.hit("block")
    elif model == "noclaim":                                                # G14, G43
        res, specs = decide(False)
        assert (res["decision"], res.get("kind"), res["free"]) == ("block", "author-no-claim", False), (res, owner, ts)
        stats.hit("no-claim-block")
    elif model in ("ceiling", "t4"):
        res, specs = decide(False)
        assert (res["decision"], res.get("cause")) == ("handed", model), (res, model, owner, ts)
        stats.hit("handed-" + model)
    elif model == "idle-after-report":                                     # NF-03, R1-srev-1: the delivered handback hands off at once
        res, specs = decide(False)
        assert (res["decision"], res.get("cause"), res.get("kind")) == ("handed", model, None), (res, model, owner, ts)
        assert "hold_block" not in [s[0] for s in specs], specs
        stats.hit("handed-idle-after-report-" + ("round" if pending else "registered"))
    else:
        assert model == "release", model
        res, specs = decide(False)
        assert res["decision"] == "allow", (res, model)
        stats.hit("allow-closed" if not want else "allow-with-closure")
    d.rows = L.pseudo_rows(d.rows, specs, ts)
    # the hold of the fold agrees with the model, and so does every claim
    f2 = F.fold(d.rows, ts)
    mh = d.m.owner_hold.get(owner)
    fh = f2.hold_state(owner)
    assert (mh is None) == (fh is None), (mh, fh)
    if mh is not None:
        assert (fh["opened"], fh["blocks"], fh["stops"], fh["live"]) == (mh["opened"], mh["blocks"], mh["stops"], mh["live"]), (mh, fh, owner, ts)
    assert D.snapshot_fold(f2) == D.snapshot_model(d.m), f"claims differ after the stop of {owner} at {ts}"
    return model


@contextlib.contextmanager
def lowered(t4=None, ceiling=None):
    """The T4 constant and the C8 safety ceiling lowered (in the schema and in the model together), so that a short trace reaches them."""
    sch = S.schema()
    old = (sch["constants"]["T4_author_wait_s"], M.AUTHOR_WAIT_MAX, sch["constants"]["C8_author_hold_ceiling"], M.AUTHOR_CEILING)
    if t4 is not None:
        sch["constants"]["T4_author_wait_s"], M.AUTHOR_WAIT_MAX = t4, t4
    if ceiling is not None:
        sch["constants"]["C8_author_hold_ceiling"], M.AUTHOR_CEILING = ceiling, ceiling
    try:
        yield
    finally:
        sch["constants"]["T4_author_wait_s"], M.AUTHOR_WAIT_MAX, sch["constants"]["C8_author_hold_ceiling"], M.AUTHOR_CEILING = old


def run_trace(seed, steps, stats, lower_t4=None, waited=None, ext=False, ceiling=None, handback=False):
    rng = random.Random(seed)
    vrng = random.Random(seed + 424242)           # the variant draws: a separate stream keeps the draws of the plain traces
    hrng = random.Random(seed + 515151)           # the delivered-handback draws (R1-srev-5): a separate stream too

    def on_step(d, ts):
        D.compare_now(d, ts, f"seed {seed}")
        repair_anchor(d, stats)
        f = F.fold(d.rows, ts)
        for owner, mh in d.m.owner_hold.items():
            fh = f.hold_state(owner)
            assert fh is not None and (fh["opened"], fh["blocks"], fh["stops"], fh["live"]) == (mh["opened"], mh["blocks"], mh["stops"], mh["live"]), (
                f"seed {seed} step {len(d.rows)} owner {owner}: model {mh} fold {fh}")
        assert {o for o in f.holds} == set(d.m.owner_hold), (f.holds.keys(), d.m.owner_hold.keys())
        if ext:
            main_stop_leaves_live_holds_alone(d, ts, stats)
        if rng.random() < 0.45:
            if ext and vrng.random() < 0.8:
                ext_step(d, ts, vrng, stats, vrng.choice(AUTHORS), vrng.choice(VARIANTS))
            else:
                owner = rng.choice(AUTHORS)
                author_step(d, ts, rng, stats, owner, waited, handback=handback and hrng.random() < 0.5)
    with lowered(lower_t4, ceiling):
        return D.random_trace(rng, steps, on_step, owners=OWNERS, mix=D.SPLIT_MIX if seed % 3 == 0 else D.MIX)


def closure_trace(seed, stats, ext=False, ceiling=None):
    """Traces made of non-blocking failures of grade 1 and 2 (the only ones `corrected` and `acknowledged` close), a few claims that
    are still open, and author stops at random times: the closure paths of `author_stop` after `corrected` and `acknowledged`."""
    rng = random.Random(seed)
    with lowered(None, ceiling):
        return _closure_trace(seed, stats, ext, rng)


def _closure_trace(seed, stats, ext, rng):
    d = D.Driver()
    ts, owner = 0, "s1:a1"
    for _ in range(rng.randint(8, 25)):
        ts += rng.choice([1, 2, 5, 40, 700])
        ids = list(d.m.claims)
        op = rng.choice(["declare", "declare", "dispatch", "fail", "fail", "pass", "stop", "stop", "tick"])
        if op == "declare" and len(ids) < 4:
            d.declare(ts, owner, False, False, rng.choice([1, 2, 2]), None, None, owner, f"t{len(d.rows)}", "")
        elif op == "dispatch":
            reg = [i for i in ids if d.m.claims[i].state == "REGISTERED"]
            if reg:
                d.dispatch(ts, rng.choice(reg), owner)
        elif op in ("fail", "pass"):
            pend = [i for i in ids if d.m.claims[i].state == "PENDING"]
            if pend:
                cid = rng.choice(pend)
                for seat in (0, 1):
                    d.verdict(ts, cid, d.m.claims[cid].round, seat, "REFUTE" if op == "fail" else "CONFIRM", True, d.m.claims[cid].revision)
        elif op == "stop":
            if ext and rng.random() < 0.8:
                ext_step(d, ts, rng, stats, owner, rng.choice(VARIANTS))
            else:
                author_step(d, ts, rng, stats, owner)
        else:
            d.m.expire(ts)
        D.compare_now(d, ts, f"closure seed {seed}")
        repair_anchor(d, stats)
    return d


class TestAuthorDifferential(unittest.TestCase):
    def test_closure_traces_agree_with_the_model_and_reach_every_closure_path(self):
        stats = Stats()
        for seed in range(400):
            closure_trace(seed, stats)
        for k in ("allow-with-closure", "block", "allow-closed"):
            self.assertGreater(stats.get(k, 0), 10, (k, dict(stats)))

    def test_every_step_and_every_author_stop_agrees_with_the_reference_model(self):
        stats = Stats()
        for seed in range(300):
            run_trace(seed, 40, stats)
        for k in ("wait", "block", "allow-closed", "no-claim-block"):
            self.assertGreater(stats.get(k, 0), 3, (k, dict(stats)))
        for seed in range(300, 360):                                        # the safety ceiling (C8), lowered so a short trace reaches it
            run_trace(seed, 40, stats, ceiling=2)
        self.assertGreater(stats.get("handed-ceiling", 0), 3, dict(stats))

    def test_r2_sfixclaim_5_a_delivered_handback_agrees_with_the_reference_model(self):
        """R1-srev-5: `Model.author_stop(handback=True)` hands an idle round (no vote seat) or REGISTERED claims with no round to main at
        once (`idle-after-report`, no counted block), as the hold does; both paths are reached."""
        stats = Stats()
        for seed in range(150):
            run_trace(seed, 40, stats, handback=True)
        for k in ("handed-idle-after-report-round", "handed-idle-after-report-registered", "handed-idle-after-report-wait-end"):
            self.assertGreater(stats.get(k, 0), 2, (k, dict(stats)))

    def test_the_fold_with_the_hold_rows_is_deterministic_and_prefix_stable(self):
        stats = Stats()
        d, ts = run_trace(7, 80, stats)
        a = D.snapshot_fold(F.fold(d.rows, ts + 5))
        self.assertEqual(a, D.snapshot_fold(F.fold(list(d.rows), ts + 5)))
        for k in (10, 30, 60):
            part = F.fold(d.rows[:k], d.rows[k - 1]["at"])
            self.assertIsInstance(part.holds, dict)

    def test_a_return_that_closes_everything_at_the_ceiling_is_not_a_hand_off(self):
        """The safety ceiling releases a stop that WOULD block again; an admissible return closes at any count (`Model.author_stop`
        after `corrected` agrees: no defect, release)."""
        d = D.Driver()
        owner = "s1:a1"
        d.declare(1, owner, False, False, 2, None, None, owner, "t1", "")
        d.dispatch(2, 1, owner)
        d.verdict(3, 1, 1, 0, "REFUTE", True, 1)
        d.verdict(4, 1, 1, 1, "REFUTE", True, 1)
        stats = Stats()
        rng = random.Random(1)
        rng.random = lambda: 0.0                                           # always dispose when the closure is allowed
        d.m.owner_hold[owner]["blocks"] = d.m.owner_hold[owner]["stops"] = M.AUTHOR_CEILING
        d.rows += [{"seq": 100 + i, "at": 5 + i, "kind": "hold_block", "claim_id": None, "owner": owner,
                    "data": {"n": i + 1, "kind": "author-grammar", "claims": []}} for i in range(M.AUTHOR_CEILING)]
        author_step(d, 10, rng, stats, owner)
        self.assertEqual(stats.get("allow-with-closure"), 1, dict(stats))
        self.assertEqual(F.fold(d.rows, 10).claims["c1"].state, "CORRECTED")


if __name__ == "__main__":
    unittest.main()
