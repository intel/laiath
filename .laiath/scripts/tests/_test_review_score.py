#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for review_score.py (schema v2, status PASS or FAIL): golden examples E1-E31 as dict fixtures, user-fixed
policy values, the former INCOMPLETE reasons as dispositions (plan.md 2.5), noise / judgement / double-evaluation rows,
the NOT-SCORED bound, record integrity and the head-vs-base log compare. No git, no GPU, no subprocess.
Prints one `REVIEW_SCORE E<n> ...` line per example and `SUITE review_score OK` last.
"""
from __future__ import annotations

import atexit
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))

import review_score as rs  # noqa: E402

POLICY, POLICY_SHA = rs.load_policy()
FAILS: list[str] = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)


# ---------------------------------------------------------------- fixture builders

def rec(outcome="PASS", fresh=True, integrity=True, log=""):
    return {"outcome": outcome, "fresh": fresh, "integrity": integrity, "log": log, "artifact": "x.log"}


def case(cid, tier, outcome="PASS", parts=(), role="claim", keys=(), log="", fresh=True, perf=False,
         head_runs=None, base_runs=None):
    return {"id": cid, "tier": tier, "role": role, "parts": list(parts), "keys": list(keys), "perf": perf,
            "head_runs": head_runs if head_runs is not None else [rec(outcome, fresh, log=log)],
            "base_runs": base_runs if base_runs is not None else []}


def claim_set(**over):
    """23 weight units: 3 tier0 (w3) + 3 tier1 (w2) + 4 tier2 (w1) + one perf case of 4 points."""
    cs = [case("t0a", "tier0", parts=["ar"]), case("t0b", "tier0", parts=["cb_ar"]),
          case("t0c", "tier0", parts=["cb_spec"]),
          case("t1a", "tier1", parts=["ar"]), case("t1b", "tier1", parts=["cb_ar"]),
          case("t1c", "tier1", parts=["cb_spec"])]
    cs += [case("t2%d" % i, "tier2") for i in range(4)]
    cs.append(case("perf", "tier1", perf=True, log="".join("PERF_POINT p%d ok=1\n" % i for i in range(4))))
    for c in cs:
        if c["id"] in over:
            c.update(over[c["id"]])
    return cs


def reg(key, log="", head_runs=None, base_log="", base_outcome="PASS"):
    return case("r:" + key, "tier1", role="regression", keys=[key],
                head_runs=head_runs if head_runs is not None else [rec("PASS", log="REACH_OK %s\n%s" % (key, log))],
                base_runs=[rec(base_outcome, log=base_log)])


def reach(*keys):
    return [{"key": k, "claimed": False, "kept": True, "cls": "shared"} for k in keys]


KEYS4 = ["Qwen35Moe:ar", "Qwen35Moe:cb_ar", "Gemma4:ar", "Gemma4:cb_ar"]


def base_inputs(**over):
    inp = {"head_sha": "h" * 40, "merge_base": "b" * 40, "harness_touched": False, "stage_failures": [],
           "findings": [], "reach_adds": [], "challenges": [], "required_paths": ["ar", "cb_ar"], "claims": [],
           "cases": claim_set() + [reg(k) for k in KEYS4], "reach": reach(*KEYS4),
           "ult": {"head": "green", "base": "green"}}
    inp.update(over)
    return inp


def fnd(sev, rv, n=1):
    return [{"sev": sev, "rv": rv, "loc": "a.rs:1", "text": "x"} for _ in range(n)]


def perf_log(r1, r2=None):
    return "PERF_RATIO decode_tps=%s base=100 ratio=%s\n" % (r1 * 100, r1)


def run_score(inp):
    return rs.score(inp, POLICY)


def run2(inp):
    """Second attempt: an unproven-only review ends with a verdict instead of NOT-SCORED."""
    return rs.score(dict(inp, attempt=2), POLICY)


def reasons(res):
    return sorted({u["reason"] for u in res["unproven"]})


def jd(effective, d_id="d-t", pr_id="pr-t", overridden=None):
    return {"effective": effective, "overridden": overridden, "d_id": d_id, "pr_id": pr_id, "scout": "s1",
            "reviewers": ["r1"]}


# ---------------------------------------------------------------- golden examples

def examples():
    ex = {}
    ex["E1"] = base_inputs()
    ex["E2"] = base_inputs(findings=fnd("HIGH", "RV-2", 2) + fnd("MED", "RV-4"))
    # E3: strong digest mismatch on Gemma4:cb_ar; RV-5 HIGH escalates to BLOCK; test-cannot-fail zeroes t1a
    keys6 = KEYS4 + ["Qwen35Moe:cb_spec", "Gemma4:cb_spec"]
    regs = [reg(k) for k in keys6 if k != "Gemma4:cb_ar"]
    regs.append(reg("Gemma4:cb_ar",
                    log="PARITY_HEAD 1K digest=bad kind=bytes\n",
                    base_log="PARITY_BASE 1K run=1 digest=ok kind=bytes\nPARITY_BASE 1K run=2 digest=ok kind=bytes\n"))
    ex["E3"] = base_inputs(
        cases=claim_set() + regs, reach=reach(*keys6),
        findings=fnd("HIGH", "RV-5") + fnd("HIGH", "RV-6"),
        reach_adds=[{"key": "Gemma4:cb_ar", "rv": "RV-5", "loc": "a.rs:1"}],
        challenges=[{"id": "RTR-1", "category": "test-cannot-fail", "sev": "HIGH", "confirmed": True, "case": "t1a"}])
    ex["E4"] = base_inputs(
        required_paths=["ar", "cb_ar", "cb_spec"], findings=fnd("MED", "RV-12"),
        cases=claim_set(t0c={"head_runs": [rec("FAIL")]}, t1c={"head_runs": [rec("FAIL")]}) + [reg(k) for k in KEYS4])
    regs = [reg(k) for k in KEYS4 if k != "Gemma4:ar"]
    regs.append(reg("Gemma4:ar", head_runs=[rec("PASS", log="REACH_OK Gemma4:ar\n" + perf_log(0.91)),
                                           rec("PASS", log="REACH_OK Gemma4:ar\n" + perf_log(0.92))]))
    ex["E5"] = base_inputs(required_paths=["ar"], findings=fnd("MED", "RV-4"), cases=claim_set() + regs)
    ex["E6"] = base_inputs(findings=fnd("BLOCK", "RV-1") + fnd("BLOCK", "RV-5"))
    ex["E7"] = base_inputs(ult=ult_in("fail", "green", hf=[("t1", "a", "x")]))
    ex["E8"] = base_inputs(cases=claim_set(t0a={"head_runs": [rec("PASS", fresh=False)]}) + [reg(k) for k in KEYS4])
    ex["E9"] = base_inputs(cases=claim_set(t1a={"head_runs": [rec("INCONCLUSIVE")]}) + [reg(k) for k in KEYS4])
    keys5 = KEYS4 + ["Gemma4:cb_spec"]
    ex["E10"] = base_inputs(
        reach=reach(*keys5),
        challenges=[{"id": "RTR-%d" % i, "category": c, "sev": "HIGH", "confirmed": True, "case": None}
                    for i, c in enumerate(["score-inflation", "score-inflation", "evidence-stale",
                                           "evidence-stale"])]
        + [{"id": "RTR-9", "category": "missed-reach", "sev": "HIGH", "confirmed": True, "case": None}])
    ex["E11"] = base_inputs(findings=fnd("MED", "RV-14", 3) + fnd("MED", "RV-15", 2) + fnd("LOW", "RV-4", 12))
    own = [case("a0", "tier0", parts=["ar"]), case("a1", "tier1", outcome="FAIL", parts=["ar"]),
           case("c0", "tier0", outcome="FAIL", parts=["cb_ar"]), case("c1", "tier1", outcome="FAIL", parts=["cb_ar"])]
    ex["E12"] = base_inputs(findings=fnd("HIGH", "RV-8", 3) + fnd("HIGH", "RV-9", 2),
                            cases=own + [reg(k) for k in KEYS4])
    par = reg("Qwen35Moe:cb_spec",
              log="PARITY_HEAD 1K digest=bbb kind=bytes\nPARITY_TEXT 1K leak=0 rep=0\n",
              base_log="PARITY_BASE 1K run=1 digest=aaa kind=bytes\nPARITY_BASE 1K run=2 digest=ccc kind=bytes\n"
                       "PARITY_BASE_DIVERGE 1K pos=40\n")
    prf = reg("Gemma4:ar", head_runs=[rec("PASS", log="REACH_OK Gemma4:ar\n" + perf_log(0.95)),
                                      rec("PASS", log="REACH_OK Gemma4:ar\n" + perf_log(0.99))])
    ex["E13"] = base_inputs(cases=claim_set() + [par, prf, reg("Qwen35Moe:ar"), reg("Gemma4:cb_ar")],
                            reach=reach("Qwen35Moe:cb_spec", "Gemma4:ar", "Qwen35Moe:ar", "Gemma4:cb_ar"))
    bad = reg("Qwen35Moe:ar", head_runs=[rec("FAIL", log="FAIL_ITEM 1K\nFAIL_ITEM 2K\n")],
              base_log="FAIL_ITEM 1K\n", base_outcome="FAIL")
    ex["E14"] = base_inputs(cases=claim_set() + [bad] + [reg(k) for k in KEYS4[1:]])
    ex["E15"] = base_inputs(harness_touched=True, findings=fnd("HIGH", "RV-13"))
    ex.update(examples_cw())
    return ex


PH = "PARITY_HEAD 1K digest=bbb kind=bytes\nPARITY_TEXT 1K leak=0 rep=0\n"
PB = "PARITY_BASE 1K run=1 digest=aaa kind=bytes\nPARITY_BASE 1K run=2 digest=aaa kind=bytes\n"


def new_reach():
    return reach(*KEYS4) + [{"key": "NewArch:ar", "claimed": True, "kept": True, "at_base": False, "cls": "direct"}]


def fix_inputs(proof_base_outcome="PASS", proof_base_log="FAIL_ITEM 1K\n", proof_base_integrity=True, **over):
    """E18 shape: claim `fix` on Qwen35Moe:ar; t1a is its proof case; the regression case head digest differs."""
    pb = rec(proof_base_outcome, integrity=proof_base_integrity, log=proof_base_log)
    cs = claim_set(t1a={"keys": ["Qwen35Moe:ar"], "proof": "fix", "base_runs": [pb]})
    regs = [reg(k) for k in KEYS4 if k != "Qwen35Moe:ar"] + [reg("Qwen35Moe:ar", log=PH, base_log=PB)]
    return base_inputs(cases=cs + regs, claims=[{"id": "c1", "kind": "fix", "keys": ["Qwen35Moe:ar"]}], **over)


def stg(result, failed=(), reason="", counts=(900, 0)):
    """counts = (selected, missing); default = a complete stage (FIX15)."""
    return {"result": result, "reason": reason, "failed": sorted((b, n) for b, n in failed),
            "counts": {"selected": counts[0], "missing": counts[1]}}


def _side_stages(outcome, failed):
    """Old ult_in meaning: head/base `fail` = t1 attributed failure over `failed` (kult pass); green = all pass;
    anything else = both stages not-run."""
    if outcome == "green":
        return {"t1": stg("pass"), "kult": stg("pass")}
    if outcome == "fail":
        fl = [(b, n) for s, b, n in failed]
        return {"t1": stg("fail", fl, "failed:%d" % len(fl) if fl else "exit:1"), "kult": stg("pass")}
    return {"t1": stg("not-run", reason="absent"), "kult": stg("not-run", reason="absent")}


def ult_in(head, base, hf=(), bf=(), hok=True, bok=True, hs=None, bs=None):
    return {"head": head, "base": base, "head_failed": list(hf), "base_failed": list(bf),
            "head_rec_ok": hok, "base_rec_ok": bok,
            "head_stages": hs if hs is not None else _side_stages(head, hf),
            "base_stages": bs if bs is not None else _side_stages(base, bf)}


def examples_cw():
    ex = {}
    ex["E16"] = base_inputs(cases=claim_set(t0a={"keys": ["NewArch:ar"]}) + [reg(k) for k in KEYS4],
                            reach=new_reach(), claims=[{"id": "c1", "kind": "new", "keys": ["NewArch:ar"]}])
    ex["E17"] = base_inputs(cases=claim_set(t0a={"keys": ["Gemma4:ar"]}) + [reg(k) for k in KEYS4 if k != "Gemma4:ar"],
                            claims=[{"id": "c1", "kind": "new", "keys": ["Gemma4:ar"]}])
    ex["E18"] = fix_inputs(proof_base_outcome="FAIL")
    ex["E19"] = fix_inputs(proof_base_outcome="PASS")
    ex["E20"] = base_inputs(ult=ult_in("fail", "missing", hf=[("t1", "a", "x")]))
    ex["E21"] = base_inputs(ult=ult_in("fail", "fail", hf=[("t1", "a", "x")], bf=[("t1", "a", "x"), ("t1", "b", "y")]))
    ex["E22"] = base_inputs(ult=ult_in("fail", "fail", hf=[("t1", "a", "x"), ("t1", "c", "z")], bf=[("t1", "a", "x")]))
    k = [("k", "x")]
    ex["E23"] = base_inputs(ult=ult_in(
        "fail", "fail", hs={"t1": stg("fail", reason="build-exit:101"), "kult": stg("fail", k, "failed:1")},
        bs={"t1": stg("pass"), "kult": stg("fail", k, "failed:1")}))
    c = [("c", "y")]
    ex["E24"] = base_inputs(ult=ult_in(
        "fail", "fail", hs={"t1": stg("fail", c, "failed:1"), "kult": stg("not-run", reason="no-gpu")},
        bs={"t1": stg("fail", c, "failed:1"), "kult": stg("pass")}))
    ex["E25"] = base_inputs(ult=ult_in(
        "fail", "fail", hs={"t1": stg("fail", reason="build-exit:101"), "kult": stg("pass")},
        bs={"t1": stg("fail", reason="build-exit:101"), "kult": stg("pass")}))
    ex["E26"] = base_inputs(ult=ult_in(
        "fail", "fail", hs={"t1": stg("fail", reason="exit:101"), "kult": stg("pass")},
        bs={"t1": stg("fail", [("a", "x")], "failed:1"), "kult": stg("pass")}))
    cy, cyz = [("c", "y")], [("c", "y"), ("d", "z")]
    ex["E27"] = base_inputs(ult=ult_in(
        "fail", "fail", hs={"t1": stg("fail", cy, "exit:101", (900, 780)), "kult": stg("pass")},
        bs={"t1": stg("fail", cy, "exit:101", (900, 780)), "kult": stg("pass")}))
    ex["E28"] = base_inputs(ult=ult_in(
        "fail", "fail", hs={"t1": stg("fail", cyz, "exit:101", (900, 780)), "kult": stg("pass")},
        bs={"t1": stg("fail", cy, "exit:101", (900, 780)), "kult": stg("pass")}))
    ex["E29"] = base_inputs(ult=dict(ult_in(
        "fail", "fail", hs={"t1": stg("fail", cy, "failed:1"), "kult": stg("pass")},
        bs={"t1": stg("fail", cy, "failed:1"), "kult": stg("pass")}), head_trusted=False))
    ex["E30"] = base_inputs(ult=dict(ult_in(
        "fail", "fail", hs={"t1": stg("fail", cy, "failed:1"), "kult": stg("pass")},
        bs={"t1": stg("fail", cy, "failed:1"), "kult": stg("pass")}), base_trusted=False))
    return ex


def _w(tag, c, t, r, d, f, verdict, status, basis, hard):
    return ("REVIEW_SCORE %s C=%.2f T=%.2f R=%.2f D=%.2f F=%.2f verdict=%s status=%s basis=%s hard=%s"
            % (tag, c, t, r, d, f, verdict, status, basis, hard))


RC, AN = "REQUEST-CHANGES", "APPROVE-WITH-NITS"
EXPECT = {
    "E1": _w("E1", 100, 100, 100, 0, 100, "APPROVE", "PASS", "none", "none"),
    "E2": _w("E2", 60, 100, 100, 0, 80, RC, "FAIL", "defect", "none"),
    "E3": _w("E3", 60, 91.30, 83.33, 0, 75.65, RC, "FAIL", "defect", "block-finding,regression"),
    "E4": _w("E4", 96, 52.17, 100, 0, 74.09, RC, "FAIL", "defect", "tier0-fail,required-path-no-pass"),
    "E5": _w("E5", 96, 100, 75, 0, 75, RC, "FAIL", "defect", "regression"),
    "E6": _w("E6", 50, 100, 100, 0, 75, "REJECT", "FAIL", "defect", "block-finding"),
    "E7": _w("E7", 100, 100, 100, 0, 100, RC, "FAIL", "defect", "ult-red"),
    "E8": _w("E8", 100, 86.96, 100, 0, 93.48, RC, "FAIL", "unproven", "none"),
    "E9": _w("E9", 100, 91.30, 100, 0, 95.65, RC, "FAIL", "unproven", "none"),
    "E10": _w("E10", 100, 100, 100, 30, 70, RC, "FAIL", "defect", "none"),
    "E11": _w("E11", 70, 100, 100, 0, 85, AN, "PASS", "none", "none"),
    "E12": _w("E12", 60, 15, 100, 0, 37.5, "REJECT", "FAIL", "defect", "tier0-fail,required-path-no-pass"),
    "E13": _w("E13", 100, 100, 100, 0, 100, AN, "PASS", "none", "none"),
    "E14": _w("E14", 100, 100, 75, 0, 75, RC, "FAIL", "defect", "regression"),
    "E15": _w("E15", 90, 100, 100, 0, 95, RC, "FAIL", "defect", "harness-touched"),
    "E16": _w("E16", 100, 100, 100, 0, 100, "APPROVE", "PASS", "none", "none"),
    "E17": _w("E17", 100, 100, 75, 0, 75, RC, "FAIL", "unproven", "none"),
    "E18": _w("E18", 100, 100, 100, 0, 100, AN, "PASS", "none", "none"),
    "E19": _w("E19", 100, 100, 75, 0, 75, RC, "FAIL", "defect", "regression"),
    "E20": _w("E20", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"),
    "E21": _w("E21", 100, 100, 100, 0, 100, AN, "PASS", "none", "none"),
    "E22": _w("E22", 100, 100, 100, 0, 100, RC, "FAIL", "defect", "ult-red"),
    "E23": _w("E23", 100, 100, 100, 0, 100, RC, "FAIL", "defect", "ult-red"),
    "E24": _w("E24", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"),
    "E25": _w("E25", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"),
    "E26": _w("E26", 100, 100, 100, 0, 100, RC, "FAIL", "defect", "ult-red"),
    "E27": _w("E27", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"),
    "E28": _w("E28", 100, 100, 100, 0, 100, RC, "FAIL", "defect", "ult-red"),
    "E29": _w("E29", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"),
    "E30": _w("E30", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"),
}


def test_golden():
    ex = examples()
    for tag in EXPECT:
        res = run2(copy.deepcopy(ex[tag]))  # attempt 2: a remediable reason must not turn a row into NOT-SCORED
        line = rs.golden_line(tag, res)
        print(line)
        check(line == EXPECT[tag], "golden %s: got %r" % (tag, line))
        check(res["status"] in ("PASS", "FAIL") and res["verdict"] is not None, "%s: PASS or FAIL with a verdict" % tag)
        check("INCOMPLETE" not in json.dumps(res) and "human_only" not in res and "incomplete" not in res,
              "%s: no INCOMPLETE vocabulary in the result" % tag)
    # side facts
    r3 = run_score(ex["E3"])
    check(any(f.get("escalated") for f in r3["findings"]), "E3 RV-5 shows escalated from HIGH")
    r15 = run_score(ex["E15"])  # R-E: the PR cannot grade itself, the touch is a hard fail (RV-13 HIGH stays)
    check(r15["hard_fails"] == ["harness-touched"] and r15["status"] == "FAIL" and r15["fail_basis"] == "defect"
          and r15["not_scored"] == [], "E15 harness-touched is a FAIL")
    r10 = run2(ex["E10"])
    check({r["key"]: r["disposition"] for r in r10["reach"]}["Gemma4:cb_spec"] == "unproven"
          and r10["fail_basis"] == "defect", "E10 unproven key present, FAIL rests on the defect (D deduction)")
    r13 = run_score(ex["E13"])
    flags = {r["key"]: r["flags"] for r in r13["reach"]}
    check("parity=weak" in flags["Qwen35Moe:cb_spec"] and "perf=noisy" in flags["Gemma4:ar"], "E13 flags")
    e1 = base_inputs(findings=fnd("LOW", "RV-4", 2))
    r = run_score(e1)
    check((r["C"], r["F"], r["verdict"]) == (98.0, 99.0, "APPROVE-WITH-NITS") and r["status"] == "PASS",
          "E1 variant with 2 LOW")
    check(r["schema"] == "laiath.pr-review-score/v3", "schema v3")


def test_policy_pins():  # U2
    p = POLICY
    check(p["penalty"] == {"BLOCK": 25, "HIGH": 10, "MED": 4, "LOW": 1}, "penalties 25/10/4/1")
    w = p["weights"]
    check((w["tier0"], w["tier1"], w["tier2"], w["perf_point"]) == (3, 2, 1, 1), "weights 3/2/1/1")
    check((p["f_weights"]["C"], p["f_weights"]["T"]) == (0.5, 0.5), "F weights 0.5/0.5")
    m = p["marks"]
    check((m["C"], m["T"], m["F"]) == (70, 80, 80), "marks 70/80/80")
    check(m["R"] == 100, "marks.R == 100 (prd Q1: zero tolerance)")
    check(p["invariant_cap"] == 60 and p["low_cap"] == 10 and p["redteam_cap"] == 30, "caps 60/10/30")
    for dotted in p["user_fixed"]:
        node = p
        for part in dotted.split("."):
            node = node[part]
    check(len(p["user_fixed"]) == 14, "user_fixed lists every U value")


def test_never_pass():  # U3: every former INCOMPLETE reason is an automatic disposition (plan.md 2.5)
    # UNRUN key (no regression case): attempt 1 asks for a judgement (NOT-SCORED), attempt 2 is a fail-safe FAIL
    inp = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:3]])
    r = run_score(inp)
    check(r["status"] == "NOT-SCORED" and r["verdict"] is None and r["not_scored"] == ["judge-missing:Gemma4:cb_ar"]
          and r["remedy"], "unrun key: NOT-SCORED judge-missing %r" % (r["not_scored"],))
    r = run2(inp)
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and r["verdict"] == "REQUEST-CHANGES"
          and "unrun" in reasons(r), "unrun key attempt 2: FAIL unproven")
    r = run_score(dict(inp, judgements={"Gemma4:cb_ar": jd("fail-unproven", overridden="invalid:ref-mismatch")}))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and r["not_scored"] == [],
          "a recorded judgement (even an overridden one) is not missing")
    # UNRUN + proven regression -> FAIL on the defect, no NOT-SCORED
    bad = reg("Gemma4:cb_ar", head_runs=[rec("FAIL", log="FAIL_ITEM a\n")], base_log="FAIL_ITEM b\n",
              base_outcome="FAIL")
    inp = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:2]] + [bad],
                      reach=reach(*KEYS4))  # Gemma4:ar has no case -> UNRUN
    r = run_score(inp)
    check(r["status"] == "FAIL" and r["verdict"] == "REQUEST-CHANGES" and "regression" in r["hard_fails"]
          and r["fail_basis"] == "defect" and r["not_scored"] == [],
          "unrun + regression -> FAIL defect: %r" % ((r["status"], r["verdict"]),))
    # untraceable: an unproven key, not a human stop
    unt = reg("Gemma4:ar", head_runs=[rec("PASS", log="REACH_UNTRACEABLE Gemma4:ar\n")])
    inp = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Gemma4:ar"] + [unt])
    r = run2(inp)
    check(reasons(r) == ["untraceable"] and r["status"] == "FAIL", "untraceable is unproven")
    # missing repo-ult at head -> unproven stages (no remediable reason, so no NOT-SCORED); stage check failure
    r = run_score(base_inputs(ult={"head": "missing", "base": "missing"}))
    check(r["status"] == "FAIL" and reasons(r) == ["ult-unrun"] and r["not_scored"] == [], "no repo-ult record")
    r = run_score(base_inputs(stage_failures=["R3"]))
    check(r["status"] == "NOT-SCORED" and r["not_scored"] == ["stage-check:R3"] and r["verdict"] is None,
          "stage check failure: NOT-SCORED once")
    r = run2(base_inputs(stage_failures=["R3"]))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and "stage-check:R3" in reasons(r),
          "stage check failure attempt 2: FAIL unproven")
    # no claim in the PR scope and no claim case: T is vacuous (at best nits); claims declared but no case: T = 0
    r = run_score(base_inputs(cases=[reg(k) for k in KEYS4], required_paths=[]))
    check(r["status"] == "PASS" and r["verdict"] == "APPROVE-WITH-NITS" and "T=vacuous" in r["flags"]
          and r["T"] == 100.0, "T vacuous")
    r = run_score(base_inputs(cases=[reg(k) for k in KEYS4], required_paths=[], claims_declared=1))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and "t-undefined" in reasons(r) and r["T"] == 0.0,
          "claims declared, no claim case: t-undefined")
    # a PASS reach key without its REACH_OK line is not a pass
    r = run2(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:3]] +
                         [case("r:x", "tier1", role="regression", keys=[KEYS4[3]],
                               head_runs=[rec("PASS", log="")], base_runs=[rec("PASS")])]))
    check(r["status"] == "FAIL" and r["R"] == 75.0, "missing REACH_OK is UNRUN")


def test_integrity_and_compare():  # U4
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        runs = td / "runs"
        runs.mkdir()
        good = {"case": "c", "commit": "h" * 40, "tree": "T1", "artifact": "runs/c-1.log", "outcome": "PASS"}
        cdef = {"id": "c", "evidence_required": [{"pattern": "SUITE x OK", "why": "w"}]}
        tree_of = lambda sha: "T1"  # noqa: E731
        # forged record without a log
        check(not rs.record_ok(good, cdef, "h" * 40, "b" * 40, td, tree_of), "forged record without log refused")
        (runs / "c-1.log").write_text("SUITE x OK\n", encoding="utf-8")
        check(rs.record_ok(good, cdef, "h" * 40, "b" * 40, td, tree_of), "genuine record counted")
        (runs / "c-1.log").write_text("nothing here\n", encoding="utf-8")
        check("evidence:SUITE x OK" in rs.record_problems(good, cdef, "h" * 40, "b" * 40, td, tree_of),
              "evidence pattern re-match")
        check(rs.record_problems(dict(good, outcome="FAIL"), cdef, "h" * 40, "b" * 40, td, tree_of) == [],
              "a FAIL record needs no evidence_required match (it is a real fail, not an integrity problem)")
        (runs / "c-1.log").write_text("SUITE x OK\n", encoding="utf-8")
        check(not rs.record_ok(dict(good, commit="z" * 40), cdef, "h" * 40, "b" * 40, td, tree_of), "commit mismatch")
        check(not rs.record_ok(dict(good, tree="T2"), cdef, "h" * 40, "b" * 40, td, tree_of), "tree mismatch")
        base_rec = dict(good, at_base=True, commit="b" * 40)
        check(rs.record_ok(base_rec, cdef, "h" * 40, "b" * 40, td, tree_of), "at_base record matches merge_base")
        # score: a counted record failing integrity makes its own item unproven, never a global stop
        bad = claim_set(t0a={"head_runs": [rec("FAIL", integrity=False)]})
        r = run_score(base_inputs(cases=bad + [reg(k) for k in KEYS4]))
        check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and reasons(r) == ["claim-record-integrity"]
              and r["hard_fails"] == [], "bad record: its own item unproven %r" % (reasons(r),))
        bad_reg = case("r:Gemma4:ar", "tier1", role="regression", keys=["Gemma4:ar"],
                       head_runs=[rec("PASS", log="REACH_OK Gemma4:ar\n")], base_runs=[rec("PASS", integrity=False)])
        r = run_score(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Gemma4:ar"] + [bad_reg],
                                  judgements={"Gemma4:ar": jd("fail-unproven")}))
        check({x["key"]: x["status"] for x in r["reach"]}["Gemma4:ar"] == "UNRUN"
              and {x["key"]: x["status"] for x in r["reach"]}["Qwen35Moe:ar"] == "PASS" and r["status"] == "FAIL",
              "bad base record: that key unproven, the others still scored")
    # policy read from this checkout even when cwd holds another policy
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / ".laiath").mkdir()
        fake = json.loads(json.dumps(POLICY))
        fake["marks"]["R"] = 1
        (Path(td) / ".laiath" / "pr-review-policy.json").write_text(json.dumps(fake), encoding="utf-8")
        old = os.getcwd()
        os.chdir(td)
        try:
            pol, sha = rs.load_policy()
        finally:
            os.chdir(old)
        want = hashlib.sha256((SCRIPTS.parent / "pr-review-policy.json").read_bytes()).hexdigest()
        check(pol["marks"]["R"] == 100 and sha == want, "policy from __file__ path, not cwd")
    # two logs: strong mismatch -> REGRESSED, equal -> PASS
    base_log = "PARITY_BASE 1K run=1 digest=aaa kind=bytes\nPARITY_BASE 1K run=2 digest=aaa kind=bytes\n"
    for head_dig, want_status in (("bbb", "REGRESSED"), ("aaa", "PASS")):
        c = reg("Gemma4:ar", log="PARITY_HEAD 1K digest=%s kind=bytes\n" % head_dig, base_log=base_log)
        r = run_score(base_inputs(cases=[case("t0a", "tier0", parts=["ar"]), c], reach=reach("Gemma4:ar"),
                                  required_paths=["ar"]))
        check(r["reach"][0]["status"] == want_status, "parity %s -> %s" % (head_dig, want_status))
    # C6/C7 lines count only under the current head's heading
    text = ("## pr-review " + "a" * 40 + "\nFINDING HIGH x.rs:1 RV-2 old | repro: r\n"
            "## pr-review " + "b" * 40 + "\nFINDING BLOCK y.rs:2 RV-1 new | repro: r\nREACH-ADD K:ar RV-5 y.rs:3\n"
            "RTR-CONFIRMED RTR-1 HIGH\n## other\nFINDING LOW z.rs:1 RV-4 nope\n")
    f, adds, conf = rs.parse_findings(rs.review_section(text, "b" * 40))
    check([x["rv"] for x in f] == ["RV-1"] and adds == [{"key": "K:ar", "rv": "RV-5", "loc": "y.rs:3"}] and conf == {"RTR-1": "HIGH"},
          "section parser reads only the current head")
    check(rs.review_section("## pr-review 0f4e\nFINDING LOW z.rs:1 RV-4 x\n", "0f4e" + "a" * 36) == [],
          "heading sha under 12 hex ignored")
    ch = rs.parse_challenges("CHALLENGE test-cannot-fail HIGH RTR-1 | case t1a asserts nothing | basis: a.py:1",
                             {"RTR-1": "HIGH"}, ["t1a", "t1b"])
    check(ch and ch[0]["case"] == "t1a" and ch[0]["confirmed"], "challenge case id extraction")


def test_at_base_integrity():  # U4 (FIX1)
    H, B = "h" * 40, "b" * 40
    trees = {H: "TH", B: "TB"}
    tree_of = lambda sha: trees[sha]  # noqa: E731
    cdef = {"id": "c", "evidence_required": [{"pattern": "SUITE x OK", "why": "w"}]}
    nolog = lambda r: "nothing here\n"  # noqa: E731
    base_rec = {"case": "c", "commit": B, "tree": "TH", "artifact": "runs/c-1.log", "outcome": "PASS",
                "at_base": True}
    check(rs.record_problems(base_rec, cdef, H, B, None, tree_of, nolog) == [],
          "at-base record with the head tree counted, log lacking evidence not judged")
    check(rs.record_problems(dict(base_rec, tree="TB"), cdef, H, B, None, tree_of, nolog) == [],
          "at-base record with the base tree counted")
    check("tree" in rs.record_problems(dict(base_rec, tree="T3"), cdef, H, B, None, tree_of, nolog),
          "at-base record with a third tree -> tree")
    head_rec = dict(base_rec, at_base=False, commit=H, tree="TH")
    check("tree" not in rs.record_problems(dict(head_rec, tree="pr2:TH:tk"), cdef, H, B, None, tree_of, nolog),
          "head record pr2:<head tree>:<task> -> no tree problem")
    check("tree" in rs.record_problems(dict(head_rec, tree="pr2:TX:tk"), cdef, H, B, None, tree_of, nolog),
          "head record pr2:<other>:<task> -> tree")
    check("tree" in rs.record_problems(dict(head_rec, tree="pr2::tk"), cdef, H, B, None, tree_of, nolog),
          "pr2 value with no measured half -> tree")
    check("tree" not in rs.record_problems(dict(base_rec, tree="pr2:TB:tk"), cdef, H, B, None, tree_of, nolog),
          "at-base pr2 record with the base tree counted")
    check("evidence:SUITE x OK" in rs.record_problems(head_rec, cdef, H, B, None, tree_of, nolog),
          "head record lacking evidence -> evidence:<pat>")
    # only base record is a PASS without any PARITY_BASE line -> UNRUN, never PASS
    c = reg("Gemma4:ar", log="PARITY_HEAD 1K digest=aaa kind=bytes\n", base_log="no parity lines\n")
    r = run_score(base_inputs(cases=[case("t0a", "tier0", parts=["ar"]), c], reach=reach("Gemma4:ar"),
                              required_paths=["ar"]))
    check(r["reach"][0]["status"] == "UNRUN", "base PASS without PARITY_BASE -> UNRUN, got %s" % r["reach"][0]["status"])
    print("at-base-integrity ok")


def test_fix2_integrity_and_rv5_link():  # U3 (FIX2): F4, F5
    # F4: a claim case whose latest base record fails integrity -> record-integrity
    bad_claim = claim_set(t0a={"base_runs": [rec("FAIL", integrity=False)]})
    r = run_score(base_inputs(cases=bad_claim + [reg(k) for k in KEYS4]))
    check(r["status"] == "PASS" and r["unproven"] == [], "claim-case base record is not used, no global stop")
    # F5: only the RV-5 HIGH at the REACH-ADD location escalates; one REGRESSED key
    keys6 = KEYS4 + ["Qwen35Moe:cb_spec", "Gemma4:cb_spec"]
    regs = [reg(k) for k in keys6 if k != "Gemma4:cb_ar"]
    regs.append(reg("Gemma4:cb_ar", log="PARITY_HEAD 1K digest=bad kind=bytes\n",
                    base_log="PARITY_BASE 1K run=1 digest=ok kind=bytes\nPARITY_BASE 1K run=2 digest=ok kind=bytes\n"))
    fs = [{"sev": "HIGH", "rv": "RV-5", "loc": "a.rs:1", "text": "x"},
          {"sev": "HIGH", "rv": "RV-5", "loc": "a.rs:2", "text": "y"}]
    for loc, want in (("a.rs:1", 1), (None, 0), ("zz.rs:9", 0)):
        r = run_score(base_inputs(cases=claim_set() + regs, reach=reach(*keys6), findings=fs,
                                  reach_adds=[{"key": "Gemma4:cb_ar", "rv": "RV-5", "loc": loc}]))
        nb = sum(1 for f in r["findings"] if f["sev"] == "BLOCK")
        check(nb == want, "RV-5 escalation at loc %s -> %d BLOCK, got %d" % (loc, want, nb))
    print("fix2 ok")


def test_fix5_cw1_cw2():  # U1 side facts, U2, U3 (FIX5)
    ex = examples()
    r = run_score(copy.deepcopy(ex["E16"]))
    st = {x["key"]: x for x in r["reach"]}
    check(st["NewArch:ar"]["status"] == "NEW" and st["NewArch:ar"]["at_base"] is False, "E16 NewArch:ar NEW")
    r = run_score(copy.deepcopy(ex["E17"]))
    check(r["status"] == "NOT-SCORED" and r["not_scored"] == ["judge-missing:Gemma4:ar"],
          "E17 NOT-SCORED judge-missing: %r" % (r["not_scored"],))
    r = run_score(copy.deepcopy(ex["E18"]))
    st = {x["key"]: x for x in r["reach"]}
    check("parity=fix" in st["Qwen35Moe:ar"]["flags"] and st["Qwen35Moe:ar"]["status"] == "PASS", "E18 parity=fix")
    r = run_score(copy.deepcopy(ex["E21"]))
    check(r["ult"]["status"] == "pre-existing" and r["ult"]["new_failures"] == [], "E21 ult pre-existing")
    r = run_score(copy.deepcopy(ex["E22"]))
    check(r["ult"]["status"] == "red" and r["ult"]["new_failures"] == ["t1 c::z"], "E22 new_failures")
    # U2: a NEW key (at_base false) with no claim case -> unproven direct (fail-safe, judged), never a pass
    nk = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4], reach=new_reach())
    r = run_score(nk)
    check(r["status"] == "NOT-SCORED" and r["not_scored"] == ["judge-missing:NewArch:ar"], "new key: judge-missing")
    r = run_score(dict(nk, judgements={"NewArch:ar": jd("fail-unproven")}))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and reasons(r) == ["new-key-untested"],
          "new key without claim case: fail-unproven")
    r = run_score(dict(nk, judgements={"NewArch:ar": jd("static-accept")}))
    check(r["status"] == "PASS" and r["verdict"] == "APPROVE-WITH-NITS" and "judged=static" in r["flags"]
          and r["judged"][0]["chosen"] == "static-accept", "static-accept caps at APPROVE-WITH-NITS")
    # a proof case whose base FAIL has no FAIL_ITEM -> no parity=fix, strong rule -> REGRESSED
    r = run_score(fix_inputs(proof_base_outcome="FAIL", proof_base_log="no items\n"))
    st = {x["key"]: x for x in r["reach"]}
    check(st["Qwen35Moe:ar"]["status"] == "REGRESSED" and "parity=fix" not in st["Qwen35Moe:ar"]["flags"],
          "proof base FAIL without FAIL_ITEM gives no relief")
    # proof base integrity false -> no relief, the strong rule applies
    r = run_score(fix_inputs(proof_base_outcome="FAIL", proof_base_integrity=False))
    st = {x["key"]: x for x in r["reach"]}
    check(r["hard_fails"] == ["regression"] and "parity=fix" not in st["Qwen35Moe:ar"]["flags"],
          "proof base integrity false")
    # a claim without a proof case buys nothing even when kind is fix (no proof field)
    inp = fix_inputs(proof_base_outcome="FAIL")
    for c in inp["cases"]:
        c["proof"] = None
    r = run_score(inp)
    check(r["hard_fails"] == ["regression"], "fix claim without a proof case -> strong rule")
    # kind perf relieves nothing: both runs under the bound -> REGRESSED
    regs = [reg(k) for k in KEYS4 if k != "Gemma4:ar"]
    regs.append(reg("Gemma4:ar", head_runs=[rec("PASS", log="REACH_OK Gemma4:ar\n" + perf_log(0.91)),
                                           rec("PASS", log="REACH_OK Gemma4:ar\n" + perf_log(0.92))]))
    r = run_score(base_inputs(cases=claim_set(t0a={"keys": ["Gemma4:ar"]}) + regs,
                              claims=[{"id": "c1", "kind": "perf", "keys": ["Gemma4:ar"]}]))
    st = {x["key"]: x for x in r["reach"]}
    check(st["Gemma4:ar"]["status"] == "REGRESSED", "perf claim does not relieve a perf regression")
    for tag, inp in ex.items():
        check("exempt=new" not in json.dumps(run_score(copy.deepcopy(inp))), "no exempt=new string in %s" % tag)
    # Goal 7: producer check findings -> unproven base-keys-untrusted + remediable stage-check:R1b
    import pr_impact
    old = pr_impact.check_findings
    try:
        for code in ("base-keys-mismatch", "registry-key-pruned"):
            pr_impact.check_findings = lambda td, code=code: [(code, "why"), ("item-missing", "other")]
            notes = rs.base_key_problems("x")
            check(notes == [code + ": why"], "base_key_problems keeps only %s" % code)
            r = run_score(base_inputs(integrity_notes=notes, not_scored=["stage-check:R1b"]))
            check(r["status"] == "NOT-SCORED" and r["not_scored"] == ["stage-check:R1b"] and r["verdict"] is None,
                  "%s -> NOT-SCORED stage-check:R1b" % code)
            r = run2(base_inputs(integrity_notes=notes, not_scored=["stage-check:R1b"]))
            check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and "base-keys-untrusted" in reasons(r)
                  and r["integrity_notes"] == notes, "%s -> FAIL unproven base-keys-untrusted" % code)
        pr_impact.check_findings = lambda td: []
        notes = rs.base_key_problems("x")
        r = run_score(base_inputs(integrity_notes=notes))
        check(notes == [] and r["verdict"] == "APPROVE" and r["status"] == "PASS", "no findings -> unchanged")
    finally:
        pr_impact.check_findings = old
    # a registry_changes base id: ordinary at-base key, counts in den and ok
    fk = "feature:old_feat"
    items = reach(*KEYS4, fk)
    items[-1]["registry"] = "removed"
    r = run_score(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 + [fk]], reach=items))
    check(r["R"] == 100.0 and r["reach"][-1]["registry"] == "removed" and r["reach"][-1]["status"] == "PASS",
          "registry key PASS counted")
    bad = reg(fk, log=PH, base_log="PARITY_BASE 1K run=1 digest=aaa kind=bytes\nPARITY_BASE 1K run=2 digest=aaa kind=bytes\n")
    r = run_score(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4] + [bad], reach=items))
    check(r["R"] == 80.0 and r["hard_fails"] == ["regression"], "registry key regression counts in den")
    # U3: ULT rows
    r = run_score(base_inputs(ult=ult_in("fail", "missing", hf=[("t1", "a", "x")])))
    check(r["status"] == "NOT-SCORED" and r["not_scored"] == ["ult-base-missing"] and r["hard_fails"] == []
          and r["verdict"] is None, "ult-base-missing is remediable")
    r = run2(base_inputs(ult=ult_in("fail", "missing", hf=[("t1", "a", "x")])))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and "ult-base-missing" in reasons(r),
          "ult-base-missing attempt 2")
    r = run_score(base_inputs(ult=ult_in("fail", "fail", hs={"t1": stg("fail", reason="exit:1"), "kult": stg("pass")},
                                         bs={"t1": stg("fail", reason="exit:1"), "kult": stg("pass")})))
    check(reasons(r) == ["ult-unattributable"] and r["status"] == "FAIL", "ult-unattributable is unproven")
    r = run_score(base_inputs(ult=ult_in("fail", "green", hf=[("t1", "a", "x")], bok=False)))
    check("ult-record-integrity" in reasons(r) and r["ult"]["status"] == "record-integrity"
          and r["status"] == "FAIL", "base record with a wrong tree -> record-integrity (stages unproven)")
    r = run_score(base_inputs(ult=ult_in("fail", "green", hf=[("t1", "a", "x")], hok=False)))
    check("ult-record-integrity" in reasons(r) and r["hard_fails"] == [], "head record wrong tree")
    r = run_score(base_inputs(ult=ult_in("fail", "green", hf=[("t1", "a", "x")])))
    check(r["hard_fails"] == ["ult-red"] and r["ult"]["status"] == "red", "E7 shape unchanged")
    print("fix5 ok")


def test_fix13_ult_stages_and_report():  # FIX13 U1, U5, U2
    # U1: record check first, whatever the head outcome (green and exempt-mapped-green included)
    r = run_score(base_inputs(ult=ult_in("green", "missing", hok=False)))
    check(r["ult"]["status"] == "record-integrity" and reasons(r) == ["ult-record-integrity"]
          and r["status"] == "FAIL" and r["fail_basis"] == "unproven",
          "green head with a bad record -> record-integrity")
    r = run_score(base_inputs(ult=ult_in("green", "green", bok=False)))
    check(r["ult"]["status"] == "record-integrity" and r["status"] == "FAIL", "bad base record -> record-integrity")
    # U5: stage rule
    ex = examples()
    r = run_score(copy.deepcopy(ex["E23"]))
    check(r["ult"]["stages"] == {"t1": "red", "kult": "pre-existing"} and r["hard_fails"] == ["ult-red"]
          and r["ult"]["new_failures"] == ["t1 build-exit:101"], "E23 stages %r" % (r["ult"],))
    r = run_score(copy.deepcopy(ex["E24"]))
    check(reasons(r) == ["ult-unrun"] and r["status"] == "FAIL" and r["ult"]["status"] == "unrun",
          "E24 ult-unrun %r" % (reasons(r),))
    r = run_score(copy.deepcopy(ex["E25"]))
    check(reasons(r) == ["ult-unattributable"] and r["status"] == "FAIL", "E25 unattributable")
    r = run_score(copy.deepcopy(ex["E26"]))
    check(r["hard_fails"] == ["ult-red"] and r["ult"]["new_failures"] == ["t1 exit:101"], "E26 red")
    for tag, extra in (("E27", {"t1": "partial", "kult": "green"}),):
        r = run_score(copy.deepcopy(ex[tag]))
        check(r["ult"]["stages"] == extra and reasons(r) == ["ult-partial"] and r["status"] == "FAIL",
              "%s partial %r" % (tag, r["ult"]))
    r = run_score(copy.deepcopy(ex["E28"]))
    check(r["hard_fails"] == ["ult-red"] and r["ult"]["new_failures"] == ["t1 d::z"], "E28 red %r" % (r["ult"],))
    for tag in ("E29", "E30"):
        r = run_score(copy.deepcopy(ex[tag]))
        check(r["ult"]["status"] == "untrusted" and r["ult"]["stages"] == {} and reasons(r) == ["ult-untrusted"]
              and r["status"] == "FAIL", "%s untrusted" % tag)
    r = run_score(copy.deepcopy(ex["E1"]))
    check(r["ult"]["stages"] == {"t1": "green", "kult": "green"}, "E1 stages green")
    # a stage absent from the head record is unrun; a bad record wins over a red stage
    r = run_score(base_inputs(ult=ult_in("fail", "green", hs={"t1": stg("pass")}, bs={"t1": stg("pass")})))
    check(r["ult"]["stages"].get("kult") == "unrun" and r["ult"]["status"] == "unrun", "absent stage unrun")
    r = run_score(base_inputs(ult=ult_in("fail", "fail", hok=False,
                                         hs={"t1": stg("fail", reason="build-exit:101"), "kult": stg("pass")},
                                         bs={"t1": stg("pass"), "kult": stg("pass")})))
    check(r["ult"]["status"] == "record-integrity" and r["hard_fails"] == [] and r["fail_basis"] == "unproven",
          "record check before red stage")
    # the two repro shapes through build_inputs (repo_ult.latest_at, git and loaders stubbed)
    import repo_ult
    import validation_status as vs
    H, B = "a" * 40, "b" * 40
    tree = {H: "th", B: "tb"}
    olds = (rs._run, rs.stage_failures, rs.base_key_problems, repo_ult.latest_at, vs._load_testset,
            vs._latest_runs_per_case, vs._read_runs)

    def fake_run(argv):
        if argv[:1] == ["git"] and argv[-2] == "rev-parse":
            return 0, tree.get(argv[-1].split("^")[0], "") + "\n"
        return 0, ""

    def st(result, failed=(), reason="", counts=(900, 0)):
        return {"result": result, "reason": reason, "failed_tests": [{"binary": b, "name": n} for b, n in failed],
                "counts": {"selected": counts[0], "missing": counts[1]}}

    def via_build(head_rec, base_rec, tag, kernel=True):
        recs = {H: head_rec, B: base_rec}
        repo_ult.latest_at = lambda td, sha: recs.get(sha)
        td = Path(tempfile.mkdtemp())
        atexit.register(shutil.rmtree, td, True)
        c1 = {"head_sha": H, "merge_base": B, "worktree": str(td), "kernel_touched": kernel,
              "files": ["laiath/crates/laiath-engine/src/a.rs"]}
        ult = rs.build_inputs(td, c1, final=True)["ult"]
        return run_score(base_inputs(ult=ult)), ult

    try:
        rs._run, rs.stage_failures, rs.base_key_problems = fake_run, (lambda td, final: []), (lambda td: [])
        vs._load_testset, vs._latest_runs_per_case, vs._read_runs = (lambda td: {}), (lambda runs: {}), (lambda td: [])
        r, _ = via_build({"kind": "full", "head": H, "tree": "th", "outcome": "fail",
                          "stages": {"t1": st("fail", reason="build-exit:101"), "kult": st("fail", [("k", "x")])}},
                         {"kind": "full", "head": B, "tree": "tb", "outcome": "fail",
                          "stages": {"t1": st("pass"), "kult": st("fail", [("k", "x")])}}, "build-break")
        check(r["verdict"] == "REQUEST-CHANGES" and r["hard_fails"] == ["ult-red"], "ULT-BUILD-BREAK via build_inputs")
        r, _ = via_build({"kind": "full", "head": H, "tree": "th", "outcome": "fail",
                          "stages": {"t1": st("fail", [("c", "y")]), "kult": st("not-run", reason="harness-error")}},
                         {"kind": "full", "head": B, "tree": "tb", "outcome": "fail",
                          "stages": {"t1": st("fail", [("c", "y")]), "kult": st("pass")}}, "notrun")
        check(r["status"] == "FAIL" and reasons(r) == ["ult-unrun"], "ULT-STAGE-NOTRUN via build_inputs")
        # N3: a PR with no kernel change cannot be blamed for an unrun kult stage (noise, not a blocker)
        r, ult = via_build({"kind": "full", "head": H, "tree": "th", "outcome": "fail",
                            "stages": {"t1": st("fail", [("c", "y")]), "kult": st("not-run", reason="no-gpu")}},
                           {"kind": "full", "head": B, "tree": "tb", "outcome": "fail",
                            "stages": {"t1": st("fail", [("c", "y")]), "kult": st("pass")}}, "n3", kernel=False)
        check(ult["relevant"] == {"t1": True, "kult": False} and r["status"] == "PASS"
              and {"item": "ult:kult", "rule": "N3"} in r["noise"], "N3 kult noise via build_inputs %r" % (r["noise"],))
        # U1 through build_inputs: an exempt head record with a wrong tree is checked like a full one
        _, ult = via_build({"kind": "exempt", "head": H, "tree": "bogus", "outcome": "exempt", "stages": {}}, None, "x")
        check(ult["head_rec_ok"] is False and ult["head"] == "green", "exempt record tree checked")
        r, _ = via_build({"kind": "exempt", "head": H, "tree": "th", "outcome": "exempt", "stages": {}}, None, "x")
        check(r["ult"]["status"] == "untrusted", "exempt record with the right tree is not green (FIX16)")
        # FIX16 E31: an exempt record is never ULT evidence
        r, ult = via_build({"kind": "exempt", "head": H, "tree": "th", "outcome": "exempt", "stages": {}}, None, "x")
        check(ult["head_trusted"] is False and r["ult"]["status"] == "untrusted" and r["ult"]["stages"] == {}
              and reasons(r) == ["ult-untrusted"] and r["status"] == "FAIL" and r["fail_basis"] == "unproven",
              "E31 exempt record untrusted %r" % (r["ult"],))
        line = rs.golden_line("E31", r)
        print(line)
        check(line == _w("E31", 100, 100, 100, 0, 100, RC, "FAIL", "unproven", "none"), "golden E31: got %r" % line)
        # FIX17: the dirty check is attribute-neutral (stub _run, assert argv)
        seen: list = []
        rs._run = lambda argv: (seen.append(list(argv)) or (0, ""))
        wtd = tempfile.mkdtemp()
        atexit.register(shutil.rmtree, wtd, True)
        rs.worktree_problem({"worktree": wtd, "head_sha": ""})
        st_argv = next((a for a in seen if "status" in a), [])
        check(any(x.startswith("attr.tree=") for x in st_argv) and "core.autocrlf=false" in st_argv
              and st_argv.index("-c") < st_argv.index("status"), "FIX17 worktree_problem argv %r" % (st_argv,))
        rs._run = fake_run
        # FIX15: partial stage, untrusted records (the four chk85 probe shapes), stage list
        cy = [("c", "y")]
        full = lambda t1, oc="fail", **kw: dict({"kind": "full", "outcome": oc, "stages": {"t1": t1, "kult": st("pass")}}, **kw)
        hrec = lambda **kw: dict(full(st("fail", cy, "exit:101", (900, 780))), head=H, tree="th", **kw)
        brec = lambda **kw: dict(full(st("fail", cy, "exit:101", (900, 780))), head=B, tree="tb", **kw)
        r, _ = via_build(hrec(), brec(), "failfast")
        check(r["ult"]["stages"] == {"t1": "partial", "kult": "green"} and reasons(r) == ["ult-partial"]
              and r["status"] == "FAIL", "ULT-FAILFAST-PARTIAL %r" % (r["ult"],))
        for tag, hk, bk in (
                ("dirty-head", dict(outcome="not_green", reason="tree-moved:dirty:laiath/x"), {}),
                ("dirty-extra-head", dict(outcome="not_green", reason="tree-dirty:2"), {}),
                ("dirty-base", {}, dict(outcome="not_green", reason="tree-dirty:2"))):
            h = dict(full(st("fail", cy, "failed:1")), head=H, tree="th", **hk)
            b = dict(full(st("fail", cy, "failed:1")), head=B, tree="tb", **bk)
            r, _ = via_build(h, b, tag)
            check(r["ult"]["status"] == "untrusted" and r["ult"]["stages"] == {} and r["status"] == "FAIL"
                  and reasons(r) == ["ult-untrusted"], "ULT-%s untrusted" % tag)
        h = dict(full(st("fail", cy, "failed:1"), "green"), head=H, tree="th")  # edited outcome, stage fail
        r, _ = via_build(h, brec(), "edited")
        check(r["ult"]["status"] == "untrusted" and r["fail_basis"] == "unproven", "edited outcome -> untrusted")
        r, _ = via_build({"kind": "exempt", "head": H, "tree": "th", "outcome": "exempt", "stages": {}}, None, "x")
        check(r["ult"]["status"] == "untrusted" and r["ult"]["stages"] == {},
              "exempt head record with no stages is untrusted (FIX16)")
        olds_names = repo_ult.STAGE_NAMES
        try:
            repo_ult.STAGE_NAMES = ("t1", "kult", "extra")
            r, _ = via_build({"kind": "full", "head": H, "tree": "th", "outcome": "fail",
                              "stages": {"t1": st("fail", cy, "failed:1"), "kult": st("fail", cy, "failed:1")}},
                             {"kind": "full", "head": B, "tree": "tb", "outcome": "fail",
                              "stages": {"t1": st("fail", cy, "failed:1"), "kult": st("pass")}}, "third")
            check(r["ult"]["stages"].get("extra") == "unrun", "third stage absent from the record is unrun")
        finally:
            repo_ult.STAGE_NAMES = olds_names
    finally:
        (rs._run, rs.stage_failures, rs.base_key_problems, repo_ult.latest_at, vs._load_testset,
         vs._latest_runs_per_case, vs._read_runs) = olds
    # U2: report text (plan.md section 4): no INCOMPLETE vocabulary, notes under Unproven, last line REVIEW-VERDICT
    td = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, td, True)
    unp = run_score(base_inputs(integrity_notes=["base-keys-mismatch: why"]))
    txt = rs.render_report({}, unp, td, "sha", False)
    i_note, i_unp, i_judged = (txt.index("- record-integrity: base-keys-mismatch: why"),
                               txt.index("## Unproven (fail-safe)"), txt.index("## Judged items"))
    check(i_unp < i_note < i_judged, "integrity note under Unproven")
    fin = rs.render_report({}, run_score(copy.deepcopy(ex["E1"])), td, "sha", False)
    for label, t, want in (("unproven", txt, "REVIEW-VERDICT FAIL REQUEST-CHANGES basis=unproven head=hhhhhhhhhhhh post-fix=0 original=hhhhhhhhhhhh"),
                           ("E1", fin, "REVIEW-VERDICT PASS APPROVE basis=none head=hhhhhhhhhhhh post-fix=0 original=hhhhhhhhhhhh")):
        check("INCOMPLETE" not in t, f"{label}: report has no INCOMPLETE text")
        check(t.rstrip().splitlines()[-1] == want, f"{label}: last line is the REVIEW-VERDICT line: {t.splitlines()[-2:]}")
        for sec in ("## Defects (why FAIL)", "## Unproven (fail-safe)", "## Judged items", "## Noise (informational)",
                    "## Harness gaps (informational)", "## Posting"):
            check(sec in t, f"{label}: section {sec}")
        i_res, i_hp = t.find("## Residual risks (environment)"), t.find("## Posting")
        check(0 <= i_res < i_hp, f"{label}: residual risks section before Posting")
        sect = t[i_res:i_hp]
        check("ancestor" in sect and "separate OS user" in sect, f"{label}: residual section wording")
        for needle in ("remote GPU", ".git/hooks", "GHCR_TOKEN", "the rule also matches GITHUB_PATH"):
            check(needle in sect, f"{label}: FIX24 residual text has {needle!r}")
        check("e.g. GITHUB_PATH" not in sect, f"{label}: no 'e.g. GITHUB_PATH'")
    print("fix13 ok")


def _pol(count_kinds="drop"):
    """Policy copy: count_kinds="drop" removes the `reach` key; otherwise sets reach.count_kinds to the value."""
    p = copy.deepcopy(POLICY)
    if count_kinds == "drop":
        p.pop("reach", None)
    else:
        p["reach"] = {"count_kinds": count_kinds}
    return p


def _reach_of(inp, pol):
    res = rs.score(inp, pol)
    return res, {r["key"]: r for r in res["reach"]}


def _one_key_inputs(key, head_log, base_log="", base_outcome="PASS", others=KEYS4):
    c = case("r:" + key, "tier1", role="regression", keys=[key], head_runs=[rec("PASS", log=head_log)],
             base_runs=[rec(base_outcome, log=base_log)])
    return base_inputs(cases=claim_set() + [reg(k) for k in others] + [c], reach=reach(*others, key))


def test_wp5a_reach_kinds():  # WP5a: V03 rows
    check(POLICY.get("reach") == {"count_kinds": ["counter"]}, "shipped policy reach.count_kinds is [counter]")
    for kind, tag, key, reason in (("static", "REACH_STATIC", "feature:quant-q4-k-m", "reach-static"),
                                   ("exercised", "REACH_EXERCISED", "feature:session-management-api",
                                    "reach-exercised")):
        n0 = len(FAILS)
        inp = _one_key_inputs(key, "%s %s via=x\n" % (tag, key))
        for label, pol in (("counter", _pol(["counter"])), ("no reach key", _pol()), ("not a list", _pol(kind)),
                           ("default", POLICY)):
            res, by = _reach_of(dict(inp, attempt=2), pol)
            check(by[key]["status"] == "UNRUN" and by[key]["unrun_reason"] == reason,
                  "%s under %s is UNRUN %s: %r" % (tag, label, reason, by[key]["status"]))
            check(res["status"] == "FAIL" and reasons(res) == [reason] and res["verdict"] == "REQUEST-CHANGES",
                  "%s under %s: unproven %r" % (tag, label, reasons(res)))
        res, by = _reach_of(inp, _pol(["counter", kind]))
        check(by[key]["status"] == "PASS" and ("reach=" + kind) in by[key]["flags"],
              "%s counted under [counter, %s]: %r" % (tag, kind, by[key]))
        check(res["status"] == "PASS", "%s counted: PASS" % tag)
        res, by = _reach_of(inp, _pol(["bogus", 3]))
        check(by[key]["unrun_reason"] == reason, "%s: unknown count_kinds values ignored" % tag)
        if len(FAILS) == n0:
            print("ROW reach-%s counted only by policy ok" % kind)
    # legacy evidence: a REACH_OK line for an alias key still clears
    res, by = _reach_of(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4] + [reg("feature:radix")],
                                    reach=reach(*KEYS4, "feature:radix")), POLICY)
    check(by["feature:radix"]["status"] == "PASS", "legacy REACH_OK feature:radix still clears")

    # unforced: UNRUN, an unproven key
    n0 = len(FAILS)
    inp = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Gemma4:ar"] + [
        case("r:g", "tier1", role="regression", keys=["Gemma4:ar"],
             head_runs=[rec("PASS", log="REACH_UNFORCED Gemma4:ar needs=--mtp-gguf\n")], base_runs=[rec("PASS")])])
    res = run2(inp)
    check(reasons(res) == ["unforced"] and res["status"] == "FAIL", "unforced: %r" % (reasons(res),))
    if len(FAILS) == n0:
        print("ROW unforced unrun unproven ok")

    # served prompt tokens: flag only
    n0 = len(FAILS)
    hd = "PARITY_HEAD 1K digest=d kind=bytes\nPARITY_TEXT 1K leak=0 rep=0\n"
    bs = "PARITY_BASE 1K run=1 digest=d kind=bytes\nPARITY_BASE 1K run=2 digest=d kind=bytes\n"

    def tok_inp(head_n, base_n):
        c = case("r:t", "tier1", role="regression", keys=["Gemma4:ar"],
                 head_runs=[rec("PASS", log="REACH_OK Gemma4:ar\n%sPARITY_PROMPT_TOKENS 1K served=%d\n" % (hd, head_n))],
                 base_runs=[rec("PASS", log="%sPARITY_PROMPT_TOKENS 1K served=%d\nPARITY_PROMPT_TOKENS 1K served=%d\n"
                                % (bs, base_n, base_n))])
        return base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Gemma4:ar"] + [c])
    same, diff = run_score(tok_inp(620, 620)), run_score(tok_inp(640, 620))
    sf = {r["key"]: r["flags"] for r in same["reach"]}["Gemma4:ar"]
    df = {r["key"]: r["flags"] for r in diff["reach"]}["Gemma4:ar"]
    check("prompt-tokens=changed:1K" in df and not any(f.startswith("prompt-tokens") for f in sf),
          "prompt-tokens flag %r / %r" % (df, sf))
    check({r["key"]: r["status"] for r in diff["reach"]}["Gemma4:ar"] == "PASS"
          and diff["verdict"] == same["verdict"] and diff["status"] == same["status"], "prompt-tokens verdict unchanged")
    if len(FAILS) == n0:
        print("ROW prompt-tokens flag only ok")

    # harness gaps: informational only (an open row blocks nothing; the items it blocked are already unproven)
    n0 = len(FAILS)
    import gap_record
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        check(rs.open_gap_ids(td) == [], "no harness-gaps.md -> no gap ids")
        row = dict(stage="R4", area="script:x", severity="blocker", instruction="i", observed="o", evidence="e",
                   cause="read", workaround="none", proposal="p")
        g1 = gap_record.add(td / "harness-gaps.md", row)
        g2 = gap_record.add(td / "harness-gaps.md", dict(row, status="superseded-by " + g1))
        g3 = gap_record.add(td / "harness-gaps.md", row)
        gap_record.close_row(td / "harness-gaps.md", g3, "fixed in abc123")
        g4 = gap_record.add(td / "harness-gaps.md", row)
        gap_record._append_row(td / "harness-gaps.md", gap_record._admin_cells("closure", "Closes: " + g4, "legacy closing row"))
        g5 = gap_record.add(td / "harness-gaps.md", row)
        gap_record.block_row(td / "harness-gaps.md", g5, "waits for an owner", "needs input")
        check(rs.open_gap_ids(td) == [g1], "only the open row is collected (closed, blocked and administrative rows are not): %r"
              % rs.open_gap_ids(td))
        res = run_score(base_inputs(harness_gaps=rs.open_gap_ids(td)))
        check(res["status"] == "PASS" and res["harness_gaps"] == [g1] and res["unproven"] == [],
              "open gap is informational: %r" % (res["status"],))
        txt = rs.render_report({}, res, td, "sha", False)
        check("- harness-gap: %s" % g1 in txt and g2 not in txt, "report lists the open gap id")
        res = run_score(base_inputs(harness_gaps=[]))
        check(res["harness_gaps"] == [], "closed gap adds nothing")
    if len(FAILS) == n0:
        print("ROW harness-gap informational ok")

    # RT-15: base stimulus failure scoped to its keys
    n0 = len(FAILS)
    sess = "feature:session-management-api"
    head = "REACH_EXERCISED %s via=session\nREACH_OK Qwen35Moe:ar\n%s" % (sess, hd)
    base = bs + "FAIL_ITEM stim-session\n"
    c = case("r:s", "tier1", role="regression", keys=[sess, "Qwen35Moe:ar"], head_runs=[rec("PASS", log=head)],
             base_runs=[rec("FAIL", log=base)])
    inp = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Qwen35Moe:ar"] + [c],
                      reach=reach(*KEYS4, sess))
    res, by = _reach_of(dict(inp, attempt=2), _pol(["counter", "exercised"]))
    check(by[sess]["status"] == "UNRUN" and by[sess]["unrun_reason"] == "base-stim-failed",
          "session key UNRUN base-stim-failed: %r" % (by[sess],))
    check(by["Qwen35Moe:ar"]["status"] == "PASS", "counter key of the same case still scored")
    check(reasons(res) == ["base-stim-failed"], "base-stim-failed is unproven")
    # a base failure on a prompt pid keeps today's behaviour (UNRUN unrun)
    c2 = case("r:s", "tier1", role="regression", keys=["Qwen35Moe:ar"], head_runs=[rec("PASS", log=head)],
              base_runs=[rec("FAIL", log=bs + "FAIL_ITEM 1K\n")])
    inp2 = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Qwen35Moe:ar"] + [c2])
    _, by2 = _reach_of(inp2, POLICY)
    check(by2["Qwen35Moe:ar"]["status"] == "UNRUN" and by2["Qwen35Moe:ar"]["unrun_reason"] == "unrun",
          "prompt-pid base failure still UNRUN unrun")
    if len(FAILS) == n0:
        print("ROW base stimulus failure scoped to its keys ok")


def test_wp19_model_unavailable():  # WP19 / V03: model-unavailable producer
    n0 = len(FAILS)
    q5, q4 = "feature:quant-q8-0", "feature:quant-q4-k-m"

    def marked(key, head_log, quants, others=KEYS4):
        inp = _one_key_inputs(key, head_log, others=others)
        rs.mark_model_unavailable(inp["reach"], quants)
        res = run2(inp)
        return inp, res, {r["key"]: r for r in res["reach"]}[key]

    # (a) marked key with no REACH line: UNRUN model-unavailable, an unproven key (judged, never a human stop)
    inp, res, row = marked(q5, "", {"q8-0"})
    check({i["key"]: i for i in inp["reach"]}[q5]["unrun_reason"] == "model-unavailable", "q5 key marked")
    check(row["status"] == "UNRUN" and row["unrun_reason"] == "model-unavailable", "q5 scores model-unavailable: %r" % row)
    check(res["status"] == "FAIL" and "model-unavailable" in reasons(res), "model-unavailable is unproven")
    with tempfile.TemporaryDirectory() as td:
        txt = rs.render_report({}, res, Path(td), "sha", False)
    check("INCOMPLETE" not in txt and "model-unavailable" in txt, "report lists model-unavailable, no INCOMPLETE")
    # (b) counter key and non-quant static key stay unmarked and score unrun
    for key, others in (("Gemma4:ar", [k for k in KEYS4 if k != "Gemma4:ar"]), ("feature:turboquant", KEYS4)):
        inp, res, row = marked(key, "", {"q5-k-m", "q4-k-m", "q8-0"}, others=others)
        check({i["key"]: i for i in inp["reach"]}[key].get("unrun_reason", "") == "", "%s not marked" % key)
        check(row["status"] == "UNRUN" and row["unrun_reason"] == "unrun", "%s stays unrun: %r" % (key, row))
    # (c) a quant not in the set stays unrun
    inp, res, row = marked(q4, "", {"q8-0"})
    check(row["status"] == "UNRUN" and row["unrun_reason"] == "unrun", "q4 not in set stays unrun: %r" % row)
    # (d) matching GGUF served: reach-static wins over the mark
    inp, res, row = marked(q5, "REACH_STATIC %s via=gguf:general.file_type=7\n" % q5, {"q8-0"})
    check(row["unrun_reason"] == "reach-static", "marked key with REACH_STATIC is reach-static: %r" % row)
    # (e) an existing reason is never overwritten
    items = [{"key": q5, "unrun_reason": "unforced"}]
    rs.mark_model_unavailable(items, {"q8-0"})
    check(items[0]["unrun_reason"] == "unforced", "existing unrun_reason kept")
    # (f) policy `unsupported`: q5-k-m is never marked model-unavailable (nothing is required for it)
    items = [{"key": "feature:quant-q5-k-m"}]
    rs.mark_model_unavailable(items, {"q5-k-m"})
    check("unrun_reason" not in items[0], "unsupported q5-k-m not marked: %r" % items[0])
    if len(FAILS) == n0:
        print("ROW model-unavailable unproven ok")


def _direct(items, *keys):
    for it in items:
        if it["key"] in keys:
            it["cls"] = "direct"
    return items


def test_v2_rules():  # WP1 U1: noise, judgement, double evaluation, N3 (plan.md 2.1-2.3)
    miss = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:3]])  # Gemma4:cb_ar has no case: unproven
    # N4: a shared key judged unrelated leaves R's denominator and every blocking rule
    r = run_score(dict(miss, judgements={"Gemma4:cb_ar": jd("unrelated", "d-x", "pr-x")}))
    check(r["status"] == "PASS" and r["R"] == 100.0 and r["noise"] == [{"item": "Gemma4:cb_ar", "rule": "d-x"}]
          and r["judged"][0]["d_id"] == "d-x" and r["judged"][0]["scout"] == "s1" and r["not_scored"] == [],
          "N4 shared unrelated -> noise, PASS: %r" % ((r["status"], r["R"], r["noise"]),))
    txt = rs.render_report({}, r, Path(tempfile.gettempdir()), "sha", False)
    check("decision=d-x pipeline=pr-x scout=s1 reviewers=r1" in txt and "- Gemma4:cb_ar: d-x" in txt,
          "report lists the judged item and the noise rule")
    # G1 at score level: `unrelated` never applies to a direct key
    d = copy.deepcopy(miss)
    _direct(d["reach"], "Gemma4:cb_ar")
    r = run_score(dict(d, judgements={"Gemma4:cb_ar": jd("unrelated", "d-x", "pr-x")}))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and r["noise"] == [], "direct + unrelated is unproven")
    # direct + static-accept: outside R, capped at nits
    r = run_score(dict(d, judgements={"Gemma4:cb_ar": jd("static-accept")}))
    check(r["status"] == "PASS" and r["verdict"] == "APPROVE-WITH-NITS" and r["R"] == 100.0, "static-accept row")
    # REGRESSED shared key is a FAIL whatever was judged (relevance never hides a run that shows a regression)
    bad = reg("Gemma4:cb_ar", head_runs=[rec("FAIL", log="FAIL_ITEM a\n")], base_log="FAIL_ITEM b\n", base_outcome="FAIL")
    r = run_score(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:3]] + [bad],
                              judgements={"Gemma4:cb_ar": jd("unrelated", "d-x", "pr-x")}))
    check(r["hard_fails"] == ["regression"] and r["status"] == "FAIL" and r["fail_basis"] == "defect"
          and r["noise"] == [], "REGRESSED shared key stays a FAIL")
    # double evaluation: a proven defect FAILs with unproven items present, no NOT-SCORED, never judged
    r = run_score(base_inputs(findings=fnd("HIGH", "RV-2", 2) + fnd("MED", "RV-4"),
                              cases=claim_set() + [reg(k) for k in KEYS4[:3]]))
    check(r["status"] == "FAIL" and r["fail_basis"] == "defect" and r["verdict"] == "REQUEST-CHANGES"
          and r["not_scored"] == [] and [u["item"] for u in r["unproven"]] == ["Gemma4:cb_ar"],
          "defect FAIL with an unproven key present: %r" % ((r["status"], r["fail_basis"]),))
    r = run_score(base_inputs(findings=fnd("BLOCK", "RV-1") + fnd("BLOCK", "RV-5"),
                              cases=claim_set() + [reg(k) for k in KEYS4[:3]]))
    check(r["verdict"] == "REJECT" and r["fail_basis"] == "defect", "REJECT only from a proven defect")
    # unproven-only: never REJECT (nothing is proven broken)
    r = run_score(base_inputs(cases=[case(c["id"], c["tier"], role="claim", parts=c["parts"], head_runs=[])
                                     for c in claim_set()] + [reg(k) for k in KEYS4]))
    check(r["status"] == "FAIL" and r["fail_basis"] == "unproven" and r["verdict"] == "REQUEST-CHANGES"
          and r["hard_fails"] == [], "all claim cases unrun: FAIL unproven, not REJECT")
    # optimistic PASS + actual FAIL (E17 shape) carries both evaluations
    r = run2(examples()["E17"])
    ev = r["evaluations"]
    check(ev["optimistic"]["verdict"] == "APPROVE" and ev["actual"]["verdict"] == "REQUEST-CHANGES"
          and ev["optimistic"]["R"] == 100.0 and ev["actual"]["R"] == 75.0, "both evaluations kept %r" % (ev,))
    # N3: a stage the PR cannot affect is noise; a relevant one is unproven; a red one always FAILs
    hs = {"t1": stg("pass"), "kult": stg("not-run", reason="no-gpu")}
    bs = {"t1": stg("pass"), "kult": stg("pass")}
    u = ult_in("fail", "fail", hs=hs, bs=bs)
    r = run_score(base_inputs(ult=dict(u, relevant={"t1": True, "kult": False})))
    check(r["status"] == "PASS" and r["noise"] == [{"item": "ult:kult", "rule": "N3"}], "N3 kult noise")
    r = run_score(base_inputs(ult=dict(u, relevant={"t1": True, "kult": True})))
    check(r["status"] == "FAIL" and reasons(r) == ["ult-unrun"], "relevant kult unrun is unproven")
    red = ult_in("fail", "fail", hs={"t1": stg("pass"), "kult": stg("fail", [("k", "x")], "failed:1")},
                 bs={"t1": stg("pass"), "kult": stg("pass")})
    r = run_score(base_inputs(ult=dict(red, relevant={"t1": True, "kult": False})))
    check(r["hard_fails"] == ["ult-red"] and r["status"] == "FAIL", "red stage FAILs even when not direct")
    # N1: a pruned key is noise
    r = run_score(base_inputs(reach=reach(*KEYS4) + [{"key": "Old:ar", "claimed": False, "kept": False}]))
    check({"item": "Old:ar", "rule": "N1"} in r["noise"] and r["status"] == "PASS", "N1 pruned key")
    print("v2 rules ok")


def _repo_tmp() -> str:
    """A temp dir under <repo>/.laiath/tmp/run (Temp & scratch rule), never the system temp."""
    base = SCRIPTS.parent.parent / ".laiath" / "tmp" / "run"
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(dir=str(base))


def test_fix1_draft_ceiling_default_new():  # FIX1 U2: draft is no attempt, hard ceiling, fail-safe class, NEW key
    td = Path(_repo_tmp())
    atexit.register(shutil.rmtree, td, True)
    head = "a" * 40
    (td / "pr-intake.json").write_text(json.dumps({"head_sha": head, "merge_base": "b" * 40, "number": 7,
                                                   "worktree": str(td / "no-worktree")}), encoding="utf-8")

    def run_main(*extra):
        with contextlib.redirect_stdout(io.StringIO()):
            rc = rs.main([str(td), *extra])
        name = "review-score.draft.json" if "--draft" in extra else "review-score.json"
        return rc, json.loads((td / name).read_text(encoding="utf-8"))

    # (a) a draft never consumes the retry and never writes review-score.json
    rc, cur = run_main("--draft")
    check(rc == 0 and cur["status"] == "NOT-SCORED" and cur["draft"] is True, "draft NOT-SCORED rc 0 %r" % (cur.get("status"),))
    check(not (td / "review-score.json").exists(), "draft wrote no review-score.json")
    rc, cur = run_main()
    check(rc == 3 and cur["status"] == "NOT-SCORED" and cur["attempt"] == 1 and cur["draft"] is False
          and cur["not_scored_runs"] == 1, "non-draft after a draft is attempt 1 %r" % (cur.get("attempt"),))
    rc, cur = run_main()
    check(rc == 0 and cur["status"] == "FAIL" and cur["fail_basis"] == "unproven" and cur["attempt"] == 2,
          "second non-draft run is FAIL unproven")
    # (b) alternating reason sets end at the ceiling (third non-draft NOT-SCORED at one head, any set)
    (td / "review-score.json").write_text(json.dumps(
        {"head_sha": head, "status": "NOT-SCORED", "not_scored": ["zzz-other"], "not_scored_runs": 1}), encoding="utf-8")
    rc, cur = run_main()
    check(rc == 3 and cur["attempt"] == 1 and cur["not_scored_runs"] == 2, "different set below the ceiling: attempt 1")
    (td / "review-score.json").write_text(json.dumps(
        {"head_sha": head, "status": "NOT-SCORED", "not_scored": ["zzz-other"], "not_scored_runs": 2}), encoding="utf-8")
    rc, cur = run_main()
    check(rc == 0 and cur["status"] == "FAIL" and cur["fail_basis"] == "unproven", "ceiling: third run is FAIL unproven")
    prev = {"head_sha": head, "status": "NOT-SCORED", "not_scored": ["x"], "not_scored_runs": 1}
    check(rs._attempt_for(prev, head, ["y"]) == 1 and rs._attempt_for(dict(prev, draft=True), head, ["x"]) == 1
          and rs._attempt_for(dict(prev, not_scored_runs=2), head, ["y"]) == 2, "_attempt_for rules")
    # (c) a reach item without a class is direct: `unrelated` makes no noise
    items = [{"key": k, "claimed": False, "kept": True} for k in KEYS4]
    r = run_score(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:3]], reach=items,
                              judgements={"Gemma4:cb_ar": jd("unrelated")}))
    check(r["noise"] == [] and r["status"] == "FAIL", "no cls -> direct, not noise %r" % (r["noise"],))
    # (d) an untested NEW key stays outside R's denominator
    nk = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4], reach=new_reach(),
                     judgements={"NewArch:ar": jd("fail-unproven")})
    r = run_score(nk)
    check(r["evaluations"]["actual"]["R"] == 100.0 and r["status"] == "FAIL" and r["fail_basis"] == "unproven",
          "NEW key outside R: %r" % (r["evaluations"]["actual"]["R"],))
    # (e) draft, final, draft, final: the draft between finals does not reset the attempt history
    (td / "review-score.json").unlink()
    run_main("--draft")
    rc, cur = run_main()
    check(rc == 3 and cur["attempt"] == 1, "seq e: first final attempt 1")
    run_main("--draft")
    rc, cur = run_main()
    check(rc == 0 and cur["status"] == "FAIL" and cur["fail_basis"] == "unproven" and cur["attempt"] == 2,
          "seq e: second final after a draft is FAIL unproven attempt 2 %r" % (cur.get("attempt"),))
    # (f) a draft leaves a PASS-at-head review-score.json byte-identical
    (td / "review-score.json").write_text(json.dumps({"head_sha": head, "status": "PASS"}), encoding="utf-8")
    before = (td / "review-score.json").read_bytes()
    run_main("--draft")
    check((td / "review-score.json").read_bytes() == before, "draft left review-score.json byte-identical")
    print("fix1 draft/ceiling ok")


def test_not_scored_bound():  # WP1 U1: attempt 1 exit 3, attempt 2 a verdict (temp task dir, no worktree)
    td = Path(_repo_tmp())
    atexit.register(shutil.rmtree, td, True)
    head = "a" * 40
    intake = td / "pr-intake.json"
    intake.write_text(json.dumps({"head_sha": head, "merge_base": "b" * 40, "number": 7,
                                  "worktree": str(td / "no-worktree")}), encoding="utf-8")

    def run_main(*extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rs.main([str(td), *extra])
        return rc, buf.getvalue()

    rc, out = run_main()
    cur = json.loads((td / "review-score.json").read_text(encoding="utf-8"))
    check(rc == 3 and cur["status"] == "NOT-SCORED" and cur["not_scored"] == ["worktree-missing"]
          and cur["attempt"] == 1 and cur["remedy"], "attempt 1: NOT-SCORED exit 3 %r" % (cur.get("status"),))
    check(out.strip().splitlines()[-1] == "REVIEW-VERDICT NOT-SCORED none basis=none head=" + head[:12] + " post-fix=0 original=" + head[:12],
          "attempt 1 verdict line: %r" % out.strip().splitlines()[-1])
    check(run_main("--check")[0] == 1, "--check refuses NOT-SCORED")
    rc, out = run_main()
    cur = json.loads((td / "review-score.json").read_text(encoding="utf-8"))
    want = "REVIEW-VERDICT FAIL REQUEST-CHANGES basis=unproven head=" + head[:12] + " post-fix=0 original=" + head[:12]
    check(rc == 0 and cur["status"] == "FAIL" and cur["fail_basis"] == "unproven" and cur["attempt"] == 2
          and cur["unproven"][0]["reason"] == "worktree-missing", "attempt 2: FAIL unproven exit 0 %r" % (cur,))
    check(out.strip().splitlines()[-1] == want, "attempt 2 verdict line: %r" % out.strip().splitlines()[-1])
    rep_txt = (td / "review-report.md").read_text(encoding="utf-8")
    check(rep_txt.rstrip().splitlines()[-1] == want and "INCOMPLETE" not in rep_txt, "report ends with the verdict line")
    check(run_main("--check")[0] == 0, "--check accepts FAIL at the head")
    cur["status"] = "PASS"
    (td / "review-score.json").write_text(json.dumps(cur), encoding="utf-8")
    check(run_main("--check")[0] == 0, "--check accepts PASS at the head")
    intake.write_text(json.dumps({"head_sha": "c" * 40, "merge_base": "b" * 40, "number": 7,
                                  "worktree": str(td / "no-worktree")}), encoding="utf-8")
    check(run_main("--check")[0] == 1, "--check refuses another head")
    # a new head starts again at attempt 1 (the previous file is another head)
    rc, _ = run_main()
    check(rc == 3, "a moved head restarts at NOT-SCORED")
    print("not-scored bound ok")


def test_judge_helpers():  # WP1 U1: --judge-list lines and the judgement attach step (pr_judge stubbed)
    import pr_judge
    inp = base_inputs(cases=claim_set() + [reg(k) for k in KEYS4[:3]])
    inp["reach"][3]["evidence_files"] = ["a.rs"]
    lines = rs.judge_lines({"number": 7}, inp, POLICY)
    head12 = "h" * 12
    check(len(lines) == 1 and lines[0].startswith(
        "JUDGE d-prj-hhhhhhhh-gemma4-cb-ar pr-prj-hhhhhhhh-gemma4-cb-ar Gemma4:cb_ar class=shared "
        "allowed=unrelated|static-accept|fail-unproven | PR #7 head " + head12), "judge line: %r" % (lines,))
    d = copy.deepcopy(inp)
    _direct(d["reach"], "Gemma4:cb_ar")
    check("allowed=static-accept|fail-unproven" in rs.judge_lines({"number": 7}, d, POLICY)[0], "direct allows two")
    check(rs.judge_lines({"number": 7}, dict(inp, judgements={"Gemma4:cb_ar": jd("fail-unproven")}), POLICY) == [],
          "a judged key is not listed again")
    old = pr_judge.verify

    def stub(chosen, valid=True, why="ok"):
        return lambda root, d_id, pr_id, cls, lib=None: {"valid": valid, "chosen": chosen, "why": why,
                                                          "scout": "s9", "reviewers": ["r9"]}
    try:
        pr_judge.verify = stub("unrelated")
        i2 = rs.attach_judgements(copy.deepcopy(inp), POLICY)
        j = i2["judgements"]["Gemma4:cb_ar"]
        check(j["effective"] == "unrelated" and j["scout"] == "s9" and j["reviewers"] == ["r9"]
              and j["d_id"] == "d-prj-hhhhhhhh-gemma4-cb-ar" and j["overridden"] is None, "attach: valid judgement %r" % (j,))
        r = run_score(i2)
        check(r["status"] == "PASS" and r["noise"][0]["rule"] == "d-prj-hhhhhhhh-gemma4-cb-ar", "attached -> noise")
        pr_judge.verify = stub("static-accept")  # G2: a MED finding at the item's evidence file overrides the judge
        i3 = copy.deepcopy(inp)
        _direct(i3["reach"], "Gemma4:cb_ar")
        i3["findings"] = [{"sev": "MED", "rv": "RV-4", "loc": "a.rs:9", "text": "x"}]
        i3 = rs.attach_judgements(i3, POLICY)
        check(i3["judgements"]["Gemma4:cb_ar"]["overridden"] == "G2"
              and i3["judgements"]["Gemma4:cb_ar"]["effective"] == "fail-unproven", "attach: G2 override")
        check(run_score(i3)["status"] == "FAIL" and run_score(i3)["fail_basis"] == "unproven", "G2 item stays unproven")
        pr_judge.verify = stub(None, False, "ledger-missing")  # nothing recorded: no entry, remediable judge-missing
        i4 = rs.attach_judgements(copy.deepcopy(inp), POLICY)
        check(i4["judgements"] == {} and run_score(i4)["not_scored"] == ["judge-missing:Gemma4:cb_ar"],
              "attach: ledger-missing -> judge-missing")
        pr_judge.verify = stub(None, False, "alt-not-allowed")  # recorded but invalid: fail-unproven, not missing
        i5 = rs.attach_judgements(copy.deepcopy(inp), POLICY)
        check(i5["judgements"]["Gemma4:cb_ar"]["overridden"] == "invalid:alt-not-allowed"
              and run_score(i5)["status"] == "FAIL", "attach: invalid judgement is final")

        def boom(*a, **k):
            raise RuntimeError("no root")
        pr_judge.verify = boom
        check(rs.attach_judgements(copy.deepcopy(inp), POLICY)["judgements"] == {}, "attach: unreadable root = missing")
    finally:
        pr_judge.verify = old
    print("judge helpers ok")


def test_loader_relevance():  # WP1 U1: build_inputs fills cls / evidence_files / rtr_added / ult.relevant
    import repo_ult
    import validation_status as vs
    H, B = "a" * 40, "b" * 40
    td = Path(_repo_tmp())
    atexit.register(shutil.rmtree, td, True)
    (td / "scope").mkdir()
    (td / "scope" / "pr-scope.json").write_text(json.dumps(
        {"claims": [{"id": "c1", "kind": "change", "models": [], "paths": [], "features": ["xfeat"]}],
         "required_paths": []}), encoding="utf-8")
    items = [{"key": "Gemma4:ar", "kept": True}, {"key": "feature:xfeat", "kept": True},
             {"key": "NewArch:ar", "kept": True}, {"key": "feature:chg", "kept": True},
             {"key": "Qwen35Moe:ar", "kept": True},
             {"key": "Qwen35Moe:ar", "kept": True, "source": "redteam:RTR-2", "evidence": "q.rs:3"}]
    (td / "scope" / "reach.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    (td / "impact.json").write_text(json.dumps(
        {"base_keys": {"arches": ["Gemma4", "Qwen35Moe"], "features": ["xfeat", "chg"]},
         "registry_changes": [{"feature_id": "chg", "change": "removed"}],
         "items": [{"key": "Gemma4:ar", "evidence": ["x.rs:1", "y.rs:2"]}]}), encoding="utf-8")
    (td / "check-findings.md").write_text("## pr-review " + H + "\nRTR-CONFIRMED RTR-2 HIGH\n", encoding="utf-8")
    (td / "report-redteam.md").write_text("CHALLENGE missed-reach HIGH RTR-2 | gap | basis: a.py:1\n", encoding="utf-8")
    olds = (rs._run, rs.stage_failures, rs.base_key_problems, repo_ult.latest_at, vs._load_testset,
            vs._latest_runs_per_case, vs._read_runs)
    try:
        rs._run, rs.stage_failures, rs.base_key_problems = (lambda argv: (0, "")), (lambda t, f: []), (lambda t: [])
        repo_ult.latest_at = lambda t, sha: None
        vs._load_testset, vs._latest_runs_per_case, vs._read_runs = (lambda t: {}), (lambda r: {}), (lambda t: [])
        c1 = {"head_sha": H, "merge_base": B, "worktree": str(td), "kernel_touched": False,
              "files": ["docs/a.md", "laiath/crates/laiath-engine/src/a.rs"]}
        inp = rs.build_inputs(td, c1, final=True)
    finally:
        (rs._run, rs.stage_failures, rs.base_key_problems, repo_ult.latest_at, vs._load_testset,
         vs._latest_runs_per_case, vs._read_runs) = olds
    by = {r["key"]: r for r in inp["reach"]}
    check(len(inp["reach"]) == 5, "one entry per key")
    check([by[k]["cls"] for k in ("Gemma4:ar", "feature:xfeat", "NewArch:ar", "feature:chg", "Qwen35Moe:ar")]
          == ["shared", "direct", "direct", "direct", "direct"], "cls D1-D4: %r" % ({k: v["cls"] for k, v in by.items()},))
    check(by["Gemma4:ar"]["evidence_files"] == ["x.rs", "y.rs"] and by["Qwen35Moe:ar"]["evidence_files"] == ["q.rs"],
          "evidence_files")
    check(by["Qwen35Moe:ar"]["rtr_added"] is True and by["Gemma4:ar"]["rtr_added"] is False, "rtr_added")
    check(inp["claims_declared"] == 1 and inp["ult"]["relevant"] == {"t1": True, "kult": False}
          and inp["not_scored"] == [] and inp["judgements"] == {} and inp["attempt"] == 1, "loader scalar inputs")
    print("loader relevance ok")


def _fix(rounds, **over):
    f = {"original_head_sha": "o" * 40, "rounds": rounds, "max_rounds": 2, "publish": None, "rv_fixed": {},
         "grader_ok": True, "grader_changed": []}
    f.update(over)
    return f


def _round1(items, commits=("c" * 12,)):
    return {"n": 1, "items": items, "commits": list(commits)}


def test_fix_rounds():
    # no fix file: round 1, post-fix=0, original = the head
    r0 = run_score(base_inputs())
    check(r0["round"] == 1 and r0["fixed"] == [] and r0["open_after_fix"] == [], "no fix: round 1, nothing fixed")
    check(rs.verdict_line(r0) == "REVIEW-VERDICT PASS APPROVE basis=none head=hhhhhhhhhhhh post-fix=0 "
          "original=hhhhhhhhhhhh", "no fix: line %r" % rs.verdict_line(r0))
    items = [{"id": "RV-3", "kind": "finding", "sev": "HIGH", "ref": "a.rs:1"},
             {"id": "t0a", "kind": "case", "sev": "-", "ref": "t0a"}]
    ok = {"RV-3": {"commit": "c" * 12, "evidence": "a.rs:1", "ok": True, "why": ""}}
    fx = _fix([_round1(items)], rv_fixed=ok)
    r1 = run_score(base_inputs(fix=fx))
    check(r1["status"] == "PASS" and r1["round"] == 2 and r1["open_after_fix"] == []
          and [f["item"] for f in r1["fixed"]] == ["RV-3", "t0a"] and r1["fixed"][0]["evidence"] == "a.rs:1"
          and r1["fixed"][0]["commits"] == ["c" * 12], "round 2 all fixed: PASS %r" % (r1["fixed"],))
    check(rs.verdict_line(r1) == "REVIEW-VERDICT PASS APPROVE basis=none head=hhhhhhhhhhhh post-fix=1 "
          "original=oooooooooooo", "round-2 line %r" % rs.verdict_line(r1))
    # finding absent but no verified RV-FIXED line: rv_pending, remediable NOT-SCORED (plan.md 10.4, DA-31)
    r2 = run_score(base_inputs(fix=_fix([_round1(items)])))
    check(r2["status"] == "NOT-SCORED" and r2["rv_pending"] == [{"rv": "RV-3", "why": "missing", "commits": ["c" * 12]}]
          and r2["open_after_fix"] == [] and r2["not_scored"] == ["rv-fixed-unverified-remedy:RV-3"],
          "no RV-FIXED: NOT-SCORED rv_pending %r %r" % (r2["status"], r2["not_scored"]))
    rtxt = r2["remedy"][0]["remedy"]
    check("RV-FIXED: RV-3 commit=" in rtxt and "c" * 12 in rtxt and "hhhhhhhhhhhh" in rtxt, "remedy text %r" % rtxt)
    ptd = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, ptd, True)
    check("RV-3 (RV-FIXED pending: missing)" in rs.render_report({}, r2, ptd, "sha", False),
          "report shows the pending line")
    r2a = run_score(base_inputs(fix=_fix([_round1(items)]), attempt=2))
    check(r2a["status"] == "FAIL" and r2a["fail_basis"] == "unproven", "pending, attempt 2: FAIL unproven")
    bad = {"RV-3": {"commit": "d" * 12, "evidence": "a.rs:1", "ok": False, "why": "commit-not-in-round"}}
    r2b = run_score(base_inputs(fix=_fix([_round1(items)], rv_fixed=bad)))
    check(r2b["status"] == "NOT-SCORED" and r2b["open_after_fix"] == []
          and r2b["rv_pending"][0]["why"] == "commit-not-in-round", "ok=false RV-FIXED stays pending")
    # pending next to another open item: FAIL open-after-fix, RV-3 not in open_after_fix, open=1 (the other item is an
    # unrun direct key, so the current evaluation carries no defect of its own: a still-FAIL tier0 case would add
    # hard tier0-fail and give basis=defect, which is the pre-WPF7 rule and not what this row tests)
    it_open = items[:1] + [{"id": "key:Xarch:ar", "kind": "key", "sev": "-", "ref": ""}]
    r2c = run_score(base_inputs(
        reach=reach(*KEYS4) + [{"key": "Xarch:ar", "claimed": False, "kept": True, "cls": "direct"}],
        fix=_fix([_round1(it_open)])))
    check(r2c["status"] == "FAIL" and r2c["fail_basis"] == "open-after-fix" and "RV-3" not in r2c["open_after_fix"]
          and r2c["open_after_fix"] == ["key:Xarch:ar"] and [p["rv"] for p in r2c["rv_pending"]] == ["RV-3"]
          and rs.verdict_line(r2c).endswith(" open=1"), "pending + open key: %r" % (r2c["open_after_fix"],))
    # key rule (plan.md 10.4): a key pruned from reach is fixed; a direct key still UNRUN is open
    kp = [{"id": "key:Gemma4:zz", "kind": "key", "sev": "-", "ref": ""}]
    rkp = run_score(base_inputs(fix=_fix([_round1(kp)])))
    check(rkp["status"] == "PASS" and [f["item"] for f in rkp["fixed"]] == ["key:Gemma4:zz"], "key pruned: fixed")
    ku = [{"id": "key:Xarch:ar", "kind": "key", "sev": "-", "ref": ""}]
    rku = run_score(base_inputs(
        reach=reach(*KEYS4) + [{"key": "Xarch:ar", "claimed": False, "kept": True, "cls": "direct"}],
        fix=_fix([_round1(ku)])))
    check("key:Xarch:ar" in rku["open_after_fix"], "key unrun direct: open %r" % (rku["open_after_fix"],))
    # a still-present finding is not fixed even with an ok RV-FIXED line
    r3 = run_score(base_inputs(fix=fx, findings=fnd("MED", "RV-3")))
    check(r3["status"] == "FAIL" and "RV-3" in r3["open_after_fix"], "finding still present: open")
    # a new defect from the fix is a normal defect (a HIGH finding: a lone MED is APPROVE-WITH-NITS under 2.3)
    r4 = run_score(base_inputs(fix=fx, findings=fnd("HIGH", "RV-9")))
    check(r4["status"] == "FAIL" and r4["fail_basis"] == "defect" and r4["open_after_fix"] == [],
          "new defect from the fix: FAIL defect %r" % (r4["fail_basis"],))
    # at the bound: open item (RV-3 still present at the head) -> FAIL, open= in the line; a gone RV-3 without an
    # RV-FIXED line would be rv_pending (NOT-SCORED), not open (plan.md 10.4, DA-31)
    rd2 = {"n": 2, "items": items[:1], "commits": ["e" * 12]}
    r5 = run_score(base_inputs(fix=_fix([_round1(items), rd2]), findings=fnd("MED", "RV-3")))
    line = rs.verdict_line(r5)
    check(r5["status"] == "FAIL" and line.endswith(" post-fix=2 original=oooooooooooo open=1"),
          "bound open: %r" % line)
    # items come only from fix.rounds[].items: a snapshot dict passed alongside is ignored (RTR-16)
    r6 = run_score(base_inputs(fix=fx, snapshots={"1": {"defects": ["regression"], "findings": [{"rv": "RV-77"}]}}))
    check(r6["status"] == "PASS" and r6["open_after_fix"] == [], "snapshots ignored")
    # publish failed
    r7 = run_score(base_inputs(fix=_fix([_round1(items)], rv_fixed=ok, publish={"state": "failed"})))
    check(rs.verdict_line(r7).endswith(" publish=failed"), "publish failed suffix %r" % rs.verdict_line(r7))
    # noise is never a fix item and never blocks: an unrelated key (kept false) stays noise
    inp = base_inputs(fix=fx)
    inp["reach"] = inp["reach"] + [{"key": "Gemma4:zz", "claimed": False, "kept": False, "cls": "shared"}]
    r8 = run_score(inp)
    check(r8["status"] == "PASS" and any(n["item"] == "Gemma4:zz" for n in r8["noise"]), "noise stays informational")
    # other item kinds
    kinds = [{"id": "regression", "kind": "hard", "sev": "-", "ref": ""},
             {"id": "Gemma4:ar", "kind": "key", "sev": "-", "ref": ""},
             {"id": "ult:t1", "kind": "ult", "sev": "-", "ref": ""},
             {"id": "claim-unrun", "kind": "unproven", "sev": "-", "ref": "claim-unrun"}]
    r9 = run_score(base_inputs(fix=_fix([_round1(kinds)])))
    check(r9["status"] == "PASS" and len(r9["fixed"]) == 4, "hard/key/ult/unproven items fixed %r" % (r9["fixed"],))
    # FIX3: items in the exact id format pr_fix.fix_items writes (case:/key:/hard:/ult:<n>/unproven:/RV-k#n)
    wk = [{"id": "hard:tier0-fail", "kind": "hard", "sev": "HIGH", "ref": ""},
          {"id": "RV-3", "kind": "finding", "sev": "HIGH", "ref": "a.rs"},
          {"id": "RV-3#2", "kind": "finding", "sev": "MED", "ref": "a.rs"},
          {"id": "case:t0a", "kind": "case", "sev": "HIGH", "ref": ""},
          {"id": "key:Gemma4:ar", "kind": "key", "sev": "HIGH", "ref": ""},
          {"id": "ult:1", "kind": "ult", "sev": "HIGH", "ref": "t1 b::n"},
          {"id": "unproven:claim-unrun", "kind": "unproven", "sev": "MED", "ref": "claim-unrun"}]
    ok3 = {"RV-3": {"commit": "c" * 12, "evidence": "a.rs:1", "ok": True, "why": ""}}
    rw = run_score(base_inputs(fix=_fix([_round1(wk)], rv_fixed=ok3)))
    check(rw["status"] == "PASS" and rw["open_after_fix"] == [] and len(rw["fixed"]) == len(wk),
          "fix_items id format all fixed: PASS %r %r" % (rw["open_after_fix"], rw["status"]))
    cs_bad = claim_set(t0a={"head_runs": [rec("FAIL")]})
    rb = run_score(base_inputs(cases=cs_bad + [reg(k) for k in KEYS4], fix=_fix([_round1(wk)], rv_fixed=ok3)))
    check("case:t0a" in rb["open_after_fix"], "case still failing: case:t0a open %r" % (rb["open_after_fix"],))
    badk = reg("Gemma4:ar", head_runs=[rec("FAIL", log="FAIL_ITEM a\n")], base_log="FAIL_ITEM b\n", base_outcome="FAIL")
    rk = run_score(base_inputs(cases=claim_set() + [reg(k) for k in KEYS4 if k != "Gemma4:ar"] + [badk],
                               fix=_fix([_round1(wk)], rv_fixed=ok3)))
    check("key:Gemma4:ar" in rk["open_after_fix"], "key still REGRESSED: open %r" % (rk["open_after_fix"],))
    ult_red = {"head": "red", "base": "green",
               "head_stages": {"t1": {"result": "fail", "failed": [["b", "n"]], "counts": {"selected": 1, "missing": 0}}},
               "base_stages": {"t1": {"result": "pass", "failed": []}}}
    ru = run_score(base_inputs(ult=ult_red, fix=_fix([_round1(wk)], rv_fixed=ok3)))
    check("ult:1" in ru["open_after_fix"], "ULT test still a new failure: ult:1 open %r" % (ru["open_after_fix"],))
    rf = run_score(base_inputs(findings=fnd("MED", "RV-3"), fix=_fix([_round1(wk)], rv_fixed=ok3)))
    check("RV-3" in rf["open_after_fix"] and "RV-3#2" in rf["open_after_fix"], "RV-3 present: both items open")
    rg = run_score(base_inputs(fix=_fix([_round1(wk)])))
    check(rg["status"] == "NOT-SCORED" and [p["rv"] for p in rg["rv_pending"]] == ["RV-3"]
          and "RV-3" not in rg["open_after_fix"], "RV-3 without RV-FIXED: pending (deduped by rv)")
    # report: found-and-fixed, Posting range and Follow-ups, last line
    td = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, td, True)
    orig = "a" * 40  # a hex sha: review_section only reads `## pr-review <hex sha>` headings (_HEADING)
    (td / "check-findings.md").write_text(
        "## pr-review " + orig + "\nFINDING HIGH a.rs:1 RV-3 first round text\n", encoding="utf-8")
    pub = {"state": "pr-opened", "ref": "laiath-review/pr-7-r1", "new_pr_url": "https://x/pull/9",
           "range": {"from": "b" * 40, "to": "f" * 40, "commits": ["c" * 12]}}
    (td / "pr-fix.json").write_text(json.dumps({"close_after_merge": {"original": 7, "new_pr": 9,
                                                                      "state": "waiting"}}), encoding="utf-8")
    rp = run_score(base_inputs(fix=_fix([_round1(items)], rv_fixed=ok, publish=pub, original_head_sha=orig)))
    txt = rs.render_report({}, rp, td, "sha", False)
    for needle in ("## Found and fixed (round 1)", "RV-3: HIGH a.rs:1 first round text",
                   "post-fix PASS after 1 round(s)", "publish range: from=" + "b" * 40, "## Follow-ups",
                   "pr_fix.py close-original", "pr-opened"):
        check(needle in txt, "report has %r" % needle)
    check(txt.rstrip().splitlines()[-1] == rs.verdict_line(rp), "report ends with the verdict line")
    ro = run_score(base_inputs(fix=_fix([_round1(items)])))
    check("## Open after fix" in rs.render_report({}, ro, td, "sha", False), "report has Open after fix")
    # grader pin changed: NOT-SCORED grader-changed, never a PASS
    rg = run_score(base_inputs(fix=_fix([_round1(items)], rv_fixed=ok, grader_ok=False,
                                        grader_changed=["x.py"], root="/r")))
    check(rg["status"] == "NOT-SCORED" and rg["not_scored"] == ["grader-changed"]
          and rg["remedy"][0]["remedy"] == "git -C /r checkout -- x.py; re-score", "grader-changed %r" % (rg["status"],))
    print("fix rounds ok")


def _git(repo, *args):
    import subprocess
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_load_fix():
    import subprocess
    import pr_review
    repo = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, repo, True)
    td = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, td, True)
    root = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, root, True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "a.rs").write_text("1\n", encoding="utf-8")
    (repo / "b.rs").write_text("1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "a.rs").write_text("2\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "fix")
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    pin = pr_review.grader_digest(root)
    pf = {"original_head_sha": "o" * 40, "grader_pin": pin,
          "rounds": [{"n": 1, "items": [{"id": "RV-3", "kind": "finding", "sev": "HIGH", "ref": "a.rs:1"}],
                      "commits": [sha]}]}
    (td / "pr-fix.json").write_text(json.dumps(pf), encoding="utf-8")

    def load(line):
        return rs.load_fix(td, [line], repo, root)

    fx, notes = load("RV-FIXED: RV-3 commit=%s evidence=a.rs:1" % sha[:12])
    check(fx["rv_fixed"]["RV-3"]["ok"] is True and notes == [] and fx["grader_ok"] is True,
          "valid RV-FIXED line is ok %r" % (fx["rv_fixed"],))
    fx, notes = load("RV-FIXED: RV-3 commit=%s evidence=a.rs:1" % ("d" * 12))
    check(fx["rv_fixed"]["RV-3"]["why"] == "commit-not-in-round"
          and notes == ["rv-fixed-unverified RV-3 commit-not-in-round"], "commit not in the round: %r" % (notes,))
    fx, notes = load("RV-FIXED: RV-3 commit=%s evidence=b.rs:1" % sha[:12])
    check(fx["rv_fixed"]["RV-3"]["why"] == "evidence-not-in-commit" and not fx["rv_fixed"]["RV-3"]["ok"],
          "evidence file not in the commit diff")
    fx, notes = load("RV-FIXED: RV-3 nonsense")
    check(fx["rv_fixed"]["RV-3"]["why"] == "malformed", "malformed line")
    fx, notes = load("RV-FIXED: RV-4 commit=%s evidence=a.rs:1" % sha[:12])
    check(fx["rv_fixed"]["RV-4"]["why"] == "commit-not-in-round", "RV id not in any round's items")
    r = run_score(base_inputs(fix=fx, integrity_notes=notes))
    check(any("rv-fixed-unverified" in n for n in r["integrity_notes"]), "integrity note carried")
    # grader pin: a grader file edited after the pin
    sd = root / ".laiath" / "scripts"
    sd.mkdir(parents=True)
    (sd / "review_score.py").write_text("# edited\n", encoding="utf-8")
    fx, _n = load("RV-FIXED: RV-3 commit=%s evidence=a.rs:1" % sha[:12])
    check(fx["grader_ok"] is False and ".laiath/scripts/review_score.py" in fx["grader_changed"], "grader edit seen")
    r = run_score(base_inputs(fix=fx))
    check(r["status"] == "NOT-SCORED" and r["not_scored"] == ["grader-changed"], "grader-changed -> NOT-SCORED")
    r = run2(base_inputs(fix=fx))
    check(r["status"] == "FAIL", "grader-changed repeat is FAIL, never PASS")
    (td / "pr-fix.json").unlink()
    check(rs.load_fix(td, [], repo, root) == (None, []), "no pr-fix.json: no fix, no check")
    print("load fix ok")


def main():
    test_fix_rounds()
    test_load_fix()
    test_wp19_model_unavailable()
    test_wp5a_reach_kinds()
    test_fix5_cw1_cw2()
    test_fix13_ult_stages_and_report()
    test_fix2_integrity_and_rv5_link()
    test_at_base_integrity()
    test_golden()
    test_policy_pins()
    test_never_pass()
    test_integrity_and_compare()
    test_v2_rules()
    test_not_scored_bound()
    test_fix1_draft_ceiling_default_new()
    test_judge_helpers()
    test_loader_relevance()
    if FAILS:
        print("FAILED: %d" % len(FAILS))
        return 1
    print("SUITE review_score OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
