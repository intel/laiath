# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Review replay (R-G): the records of the review that ended INCOMPLETE-HUMAN, scored by the v2 rules.

Reads only `fixtures/review_replay/` and the repo scripts; the original review task directory is never opened.
Run: python -m pytest -q .laiath/scripts/tests/test_review_score_replay.py
"""
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import pr_impact  # noqa: E402
import pr_judge  # noqa: E402
import review_score as rs  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "review_replay"
GEMMA = ["Gemma4:ar", "Gemma4:cb_ar", "Gemma4:cb_spec", "Gemma4:spec_solo"]


def _j(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def _text(name):
    return (FIX / name).read_text(encoding="utf-8")


def _cases(v1):
    """Synthetic cases from the v1 record: claim states from claim_cases, regression states from the per-key statuses."""
    keys_of = {}
    for r in v1["reach"]:
        for cid in r["cases"]:
            keys_of.setdefault(cid, []).append(r["key"])
    status = {r["key"]: r for r in v1["reach"]}
    out = []
    for c in v1["claim_cases"]:
        runs = []
        if c["state"] in ("pass", "integrity", "fail"):
            runs = [{"outcome": "FAIL" if c["state"] == "fail" else "PASS", "fresh": True,
                     "integrity": c["state"] != "integrity", "log": ""}]
        out.append({"id": c["id"], "role": "claim", "tier": c["tier"], "parts": [], "keys": keys_of.get(c["id"], []),
                    "head_runs": runs, "base_runs": []})
    claim_ids = {c["id"] for c in v1["claim_cases"]}
    for cid, ks in keys_of.items():
        if cid in claim_ids:
            continue
        log = "".join("REACH_OK %s\n" % k for k in ks if status[k]["status"] == "PASS")
        log += "".join("REACH_STATIC %s\n" % k for k in ks if status[k]["unrun_reason"] == "reach-static")
        head = [{"outcome": "PASS", "fresh": True, "integrity": True, "log": log}] if log else []
        out.append({"id": cid, "role": "regression", "tier": "tier1", "parts": [], "keys": ks, "head_runs": head,
                    "base_runs": [{"outcome": "PASS", "integrity": True, "log": ""}]})
    return out


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    task_dir = tmp_path_factory.mktemp("replay-task")
    (task_dir / "scope").mkdir()
    (task_dir / "scope" / "pr-scope.json").write_text(_text("pr-scope.json"), encoding="utf-8")
    v1, impact_doc, pscope = _j("review-score.v1.json"), _j("impact.json"), _j("pr-scope.json")
    head = v1["head_sha"]
    findings, adds, confirmed = rs.parse_findings(rs.review_section(_text("check-findings.md"), head))
    cases = _cases(v1)
    challenges = rs.parse_challenges(_text("report-redteam.md"), confirmed, [c["id"] for c in cases])
    claims = [{"id": c["id"], "kind": c.get("kind", "change"),
               "keys": [f"{m}:{p}" for m in c.get("models") or [] for p in c.get("paths") or []]
               + [f"feature:{f}" for f in c.get("features") or []]} for c in pscope["claims"]]
    inputs = {"head_sha": head, "merge_base": v1["merge_base"], "harness_touched": False, "harness_gaps": [],
              "stage_failures": [], "findings": findings, "reach_adds": adds, "challenges": challenges,
              "required_paths": pscope["required_paths"], "claims": claims, "claims_declared": len(claims),
              "cases": cases, "reach": rs.reach_items(task_dir, _j("reach.json"), impact_doc, challenges,
                                      pr_impact._claimed_keys(task_dir)),
              "ult": {"head": v1["ult"]["head"], "base": v1["ult"]["base"],
                      "relevant": rs.ult_relevance(_j("pr-intake.json"))},
              "integrity_notes": [], "not_scored": [], "judgements": {}, "attempt": 1}
    policy, psha = rs.load_policy()
    return {"inputs": inputs, "policy": policy, "psha": psha, "task_dir": task_dir, "v1": v1}


def _by_key(res):
    return {r["key"]: r for r in res["reach"]}


def test_fixture_is_the_incomplete_human_review(world):
    v1 = world["v1"]
    assert v1["status"] == "INCOMPLETE" and v1["verdict"] is None
    assert {"record-integrity", "model-unavailable", "unrun", "reach-static", "ult-unrun"} <= set(v1["incomplete"])


def test_replay_is_fail_defect_with_the_real_findings(world):
    res = rs.score(dict(world["inputs"]), world["policy"])
    assert res["status"] == "FAIL" and res["fail_basis"] == "defect" and res["verdict"] == "REQUEST-CHANGES"
    got = {(f["sev"], f["rv"], f["loc"]) for f in res["findings"]}
    assert ("HIGH", "RV-3", "laiath/crates/laiath-model/src/arches.rs:233") in got
    assert ("MED", "RV-11", "laiath/crates/laiath-model/src/arches.rs:151") in got
    assert ("MED", "RV-12", "laiath/crates/laiath-model/src/tokenizer.rs:3457") in got
    assert ("MED", "RV-12", "laiath/crates/laiath-api/tests/thinking_reasoning_test.rs:168") in got
    reach = _by_key(res)
    for k in GEMMA:  # no judgement recorded: the Gemma4 keys are unproven, not noise, and the verdict does not change
        assert reach[k]["disposition"] == "unproven"
    assert not {n["item"] for n in res["noise"]} & set(GEMMA)


def test_gemma4_unrelated_judgement_is_noise_outside_r(world):
    base = rs.score(dict(world["inputs"]), world["policy"])
    judgements = {k: {"effective": "unrelated", "d_id": "d-prj-test-%d" % i, "pr_id": "pr-prj-test-%d" % i,
                      "scout": "scout-1", "reviewers": ["rev-1"], "overridden": None} for i, k in enumerate(GEMMA)}
    res = rs.score(dict(world["inputs"], judgements=judgements), world["policy"])
    assert res["status"] == "FAIL" and res["fail_basis"] == "defect" and res["verdict"] == "REQUEST-CHANGES"
    noise = {n["item"] for n in res["noise"]}
    assert set(GEMMA) <= noise
    reach = _by_key(res)
    assert all(reach[k]["disposition"] == "noise" for k in GEMMA)
    assert not {u["item"] for u in res["unproven"]} & set(GEMMA)
    assert {j["item"] for j in res["judged"]} >= set(GEMMA)
    # four fewer keys in R's denominator: the same passing keys make a higher actual R
    assert res["evaluations"]["actual"]["R"] > base["evaluations"]["actual"]["R"]


def test_static_accept_for_rtr_added_key_is_overridden_g2(world):
    res = rs.score(dict(world["inputs"]), world["policy"])
    mini = _by_key(res)["MiniCpm5:ar"]
    assert mini["cls"] == "direct" and mini["rtr_added"] is True
    g = pr_judge.apply_guards({"valid": True, "chosen": "static-accept"}, mini["cls"], set(mini["evidence_files"]),
                              rs._med_up_files(res["findings"]), mini["rtr_added"])
    assert g["effective"] == "fail-unproven" and g["overridden"] == "G2"
    res2 = rs.score(dict(world["inputs"], judgements={"MiniCpm5:ar": dict(g, d_id="d-prj-test-m", pr_id="pr-prj-test-m")}),
                    world["policy"])
    assert _by_key(res2)["MiniCpm5:ar"]["disposition"] == "unproven"
    assert res2["status"] == "FAIL"


def test_v2_report_has_no_incomplete_and_ends_with_the_verdict_line(world):
    res = rs.score(dict(world["inputs"]), world["policy"])
    c1 = {"number": 181, "url": "https://example.invalid/pr/181", "title": "MiniCPM5 2B", "author": "fixture"}
    text = rs.render_report(c1, res, world["task_dir"], world["psha"], False)
    assert "INCOMPLETE" not in text
    assert text.rstrip("\n").splitlines()[-1].startswith("REVIEW-VERDICT FAIL REQUEST-CHANGES basis=defect")


def test_synthetic_fix_round_keeps_the_real_findings_as_found_and_fixed(world):
    """Round 1 = the PR181 replay (RV-3, RV-11, RV-12 real findings, Gemma4 keys noise). Round 2 = a synthetic fix
    head whose section has no FINDING lines for them and whose RV-FIXED lines were verified by the loader."""
    inputs = dict(world["inputs"])
    rvs = ["RV-3", "RV-11", "RV-12"]
    first = rs.score(dict(inputs), world["policy"])
    assert {f["rv"] for f in first["findings"]} >= set(rvs)
    items = [{"id": rv, "kind": "finding", "sev": "MED", "ref": rv} for rv in rvs]
    commit = "a1b2c3d4e5f6"
    rv_fixed = {rv: {"commit": commit, "evidence": "laiath/crates/laiath-model/src/arches.rs:%d" % (100 + i),
                     "ok": True, "why": ""} for i, rv in enumerate(rvs)}
    fix = {"original_head_sha": inputs["head_sha"], "rounds": [{"n": 1, "items": items, "commits": [commit]}],
           "max_rounds": 2, "publish": None, "rv_fixed": rv_fixed, "grader_ok": True, "grader_changed": []}
    judgements = {k: {"effective": "unrelated", "d_id": "d-prj-test-%d" % i, "pr_id": "pr-prj-test-%d" % i,
                      "scout": "scout-1", "reviewers": ["rev-1"], "overridden": None} for i, k in enumerate(GEMMA)}
    keep = [f for f in inputs["findings"] if f["rv"] not in rvs]
    res = rs.score(dict(inputs, findings=keep, fix=fix, judgements=judgements,
                        head_sha="f" * 40), world["policy"])
    assert [f["item"] for f in res["fixed"]] == rvs and res["open_after_fix"] == []
    assert res["round"] == 2 and res["original_head_sha"] == inputs["head_sha"]
    assert res["fail_basis"] != "open-after-fix" and not {f["rv"] for f in res["findings"]} & set(rvs)
    assert set(GEMMA) <= {n["item"] for n in res["noise"]}  # unrelated keys stay informational
    line = rs.verdict_line(res)
    assert " post-fix=1 original=%s" % inputs["head_sha"][:12] in line
    # the same fix head without the verified RV-FIXED lines: the findings are absent but not fixed -> never a PASS;
    # with nothing else open they are rv_pending, a remediable NOT-SCORED on attempt 1 (plan.md 10.4, DA-31) and
    # FAIL unproven on the repeat (2.4 bound)
    bad = rs.score(dict(inputs, findings=keep, fix=dict(fix, rv_fixed={}), judgements=judgements,
                        head_sha="f" * 40), world["policy"])
    assert bad["status"] == "NOT-SCORED" and bad["fixed"] == [] and bad["open_after_fix"] == []
    assert sorted(p["rv"] for p in bad["rv_pending"]) == sorted(rvs)
    assert set(bad["not_scored"]) >= {"rv-fixed-unverified-remedy:" + rv for rv in rvs}
    again = rs.score(dict(inputs, findings=keep, fix=dict(fix, rv_fixed={}), judgements=judgements,
                          head_sha="f" * 40, attempt=2), world["policy"])
    assert again["status"] == "FAIL" and again["fail_basis"] == "unproven" and again["fixed"] == []
