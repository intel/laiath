#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for pr_review_checks.py: testset-check, runs-check, rv-check, redteam-check.

Library-level (no git, no worktree): fixtures are temp task dirs. Prints `SUITE pr_review_checks OK` last.
The yaml testset is written as JSON (a YAML subset) so no yaml dumper is needed.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPTS = (Path(__file__).parent / "..").resolve()
sys.path.insert(0, str(SCRIPTS))

import pr_review_checks as prc  # noqa: E402
import repo_ult  # noqa: E402

HEAD = "a" * 40
BASE = "b" * 40
OLDHEAD = "c" * 40
ROOT = (SCRIPTS / ".." / "..").resolve().as_posix()
DRIVER = f"{ROOT}/.laiath/scripts/regress_parity.py"
KEY = "Gemma4:ar"
KEY2 = "Gemma4:cb_ar"

_TMP: list[Path] = []


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def codes(fs) -> list[str]:
    return sorted({c for c, _ in fs})


def jw(p: Path, d) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")


def claim_case(cid="C-ar", key="Qwen35Moe:ar", **kw) -> dict:
    c = {"id": cid, "role": "claim", "reach": [key], "machine": "gpu", "new": True, "tier": "tier0",
         "run": {"cmd": f"python {DRIVER} --claim"}, "pass": "output text has no marker leak",
         "evidence_required": []}
    c.update(kw)
    return c


def regr_case(cid="R-1", keys=(KEY, KEY2), **kw) -> dict:
    c = {"id": cid, "role": "regression", "reach": list(keys), "machine": "gpu", "new": False, "tier": "tier0",
         "run": {"cmd": f"python {DRIVER} --role head"}, "pass": "parity digest and text checks ok",
         "server": {"argv": ["--max-concurrent", "2"]},  # force.argv of the registry key Gemma4:cb_ar
         "evidence_required": [{"pattern": f"REACH_OK {k}", "why": "prints only when the trace field was seen"}
                               for k in keys]}
    c.update(kw)
    return c


def base_scope() -> dict:
    return {"schema": "laiath.pr-scope/v1", "pr": {"number": 7, "head_sha": HEAD, "merge_base": BASE},
            "claims": [{"id": "CL1", "quote": "q", "kind": "new", "paths": ["ar"], "models": ["Qwen35Moe"],
                        "features": []}],
            "paths": {}, "required_paths": ["ar"]}


def base_reach() -> dict:
    return {"items": [{"key": "Qwen35Moe:ar", "claimed": True, "source": "mechanical", "kept": True},
                      {"key": KEY, "claimed": False, "source": "mechanical", "kept": True},
                      {"key": KEY2, "claimed": False, "source": "mechanical", "kept": True},
                      {"key": "Gemma4:spec_solo", "claimed": False, "source": "mechanical",
                       "kept": {"pruned": "x.rs:1 never built"}}]}


def mk(cases=None, scope=None, reach=None) -> Path:
    d = Path(tempfile.mkdtemp(prefix="prchk_")).resolve()
    _TMP.append(d)
    jw(d / "pr-intake.json", {"schema": "laiath.pr-intake/v1", "head_sha": HEAD, "merge_base": BASE,
                              "trusted_root": ROOT, "number": 7})
    jw(d / "scope" / "pr-scope.json", scope or base_scope())
    jw(d / "scope" / "reach.json", reach or base_reach())
    # Qwen35Moe is the PR's new arch (absent at base): its claim key needs a claim case, no regression case
    jw(d / "impact.json", {"base_keys": {"arches": ["Gemma4"], "features": []}})
    jw(d / "validation-testset.yaml",
       {"cases": cases if cases is not None else [claim_case(), regr_case()]})
    return d


# --------------------------------------------------------------------------------------------
# U1 / U4: testset-check
# --------------------------------------------------------------------------------------------

def test_testset_table() -> None:
    expect(prc.testset_findings(mk()) == [], f"clean testset has findings: {prc.testset_findings(mk())}")

    # claimed-untested: required part ar has no claim case
    d = mk(cases=[regr_case()])
    expect("claimed-untested" in codes(prc.testset_findings(d)), "claimed-untested not raised")
    # positive control: the clean fixture does not raise it
    expect("claimed-untested" not in codes(prc.testset_findings(mk())), "claimed-untested raised on clean")

    # reach-uncovered: no regression case for kept key KEY2
    d = mk(cases=[claim_case(), regr_case(keys=(KEY,))])
    fs = prc.testset_findings(d)
    expect(codes(fs) == ["reach-uncovered"] and KEY2 in fs[0][1], f"reach-uncovered row: {fs}")
    # a regression case that is new: true cannot run at base
    d = mk(cases=[claim_case(), regr_case(new=True)])
    expect("reach-uncovered" in codes(prc.testset_findings(d)), "new:true regression must not cover")

    # reach-evidence-missing
    d = mk(cases=[claim_case(), regr_case(evidence_required=[])])
    expect(codes(prc.testset_findings(d)) == ["reach-evidence-missing"], "reach-evidence-missing row")
    d = mk(cases=[claim_case(), regr_case(evidence_required=[
        {"pattern": f"REACH_OK {KEY}", "why": "x"}, {"pattern": f"REACH_OK {KEY2}", "why": " "}])])
    expect(codes(prc.testset_findings(d)) == ["reach-evidence-missing"], "empty why row")

    # pass-reads-output: a GPU e2e pass naming only status
    d = mk(cases=[claim_case(**{"pass": "HTTP 200 and finish_reason stop"}), regr_case()])
    expect(codes(prc.testset_findings(d)) == ["pass-reads-output"], "pass-reads-output row")
    d = mk(cases=[claim_case(machine="local", **{"pass": "exit 0"}), regr_case()])
    expect(prc.testset_findings(d) == [], "local case may skip the output check")

    # over-budget through the policy file
    old = prc.POLICY_PATH
    tmp = Path(tempfile.mkdtemp(prefix="prchk_pol_"))
    _TMP.append(tmp)
    jw(tmp / "p.json", {"budget": {"max_cases": 1}})
    prc.POLICY_PATH = tmp / "p.json"
    try:
        expect(codes(prc.testset_findings(mk())) == ["over-budget"], "over-budget row")
    finally:
        prc.POLICY_PATH = old
    expect("over-budget" not in codes(prc.testset_findings(mk())), "real policy budget fits the clean fixture")

    # scope / reach missing
    d = mk()
    (d / "scope" / "reach.json").unlink()
    expect(codes(prc.testset_findings(d)) == ["reach-missing"], "reach-missing row")


def test_trust_and_claims() -> None:
    # untrusted-driver: relative path, a path outside trusted_root, and no driver at all
    for cmd in (f"python .laiath/scripts/regress_parity.py --role head",
                "python C:/elsewhere/regress_parity.py --role head",
                f"python {ROOT}/../evil/x.py",
                "echo hi"):
        d = mk(cases=[claim_case(), regr_case(run={"cmd": cmd})])
        expect(codes(prc.testset_findings(d)) == ["untrusted-driver"], f"untrusted-driver for {cmd!r}")
    d = mk(cases=[claim_case(), regr_case(run={"cmd": f'python "{ROOT}/.laiath/scripts/perf_vs_base.py" x'})])
    expect(prc.testset_findings(d) == [], "quoted absolute driver under trusted_root is trusted")
    # F6: the C1 trusted_root is never the trust anchor; a driver under a C1-named worktree is untrusted
    wt = Path(tempfile.mkdtemp(prefix="prchk_wt_")).resolve()
    _TMP.append(wt)
    d = mk(cases=[claim_case(), regr_case(run={"cmd": f"python {wt.as_posix()}/drv.py x"})])
    c1 = json.loads((d / "pr-intake.json").read_text(encoding="utf-8"))
    c1["trusted_root"] = wt.as_posix()
    jw(d / "pr-intake.json", c1)
    expect(codes(prc.testset_findings(d)) == ["untrusted-driver"], "untrusted-driver when C1 trusted_root is the worktree")

    # claims never exempt: a `change` claim covering the neighbour key without a regression case
    sc = base_scope()
    sc["claims"][0].update(kind="change", models=["Gemma4"], paths=["ar", "cb_ar"])
    rc = base_reach()
    rc["items"][0]["key"] = KEY  # claimed key is the same as the neighbour
    rc["items"] = [i for i in rc["items"] if i["key"] != "Qwen35Moe:ar"]
    rc["items"][0]["claimed"] = True
    d = mk(cases=[claim_case(key=KEY), claim_case(cid="C-cb", key=KEY2)], scope=sc, reach=rc)
    fs = prc.testset_findings(d)
    expect("reach-uncovered" in codes(fs), f"change claim must still need regression cases: {fs}")
    # FIX4: a proof: fix claim case never replaces the regression case for an at-base key
    pf = lambda cid, key, **kw: claim_case(cid=cid, key=key, proof="fix", new=False, **kw)  # noqa: E731
    d = mk(cases=[pf("C-ar", KEY), pf("C-cb", KEY2)], scope=sc, reach=rc)
    fs = prc.testset_findings(d)
    expect(codes(fs) == ["reach-uncovered"], f"change claim + proof: fix, no regression case: {fs}")
    # kind new on an at-base key with only a claim case is no longer exempt (negative control)
    sc2 = copy.deepcopy(sc)
    sc2["claims"][0]["kind"] = "new"
    d = mk(cases=[claim_case(key=KEY), claim_case(cid="C-cb", key=KEY2)], scope=sc2, reach=rc)
    expect("reach-uncovered" in codes(prc.testset_findings(d)), "kind new at-base key still needs regression")
    # valid proof cases with regression coverage -> clean
    d = mk(cases=[pf("C-ar", KEY), pf("C-cb", KEY2), regr_case()], scope=sc, reach=rc)
    expect(prc.testset_findings(d) == [], f"valid proof: fix cases: {prc.testset_findings(d)}")
    # fix-proof-invalid: each failed condition
    bad_cases = {
        "new: true": [claim_case(key=KEY, proof="fix"), pf("C-cb", KEY2), regr_case()],
        "untrusted driver": [pf("C-ar", KEY, run={"cmd": "python x/drv.py"}), pf("C-cb", KEY2), regr_case()],
        "proof other": [claim_case(key=KEY, proof="other", new=False), pf("C-cb", KEY2), regr_case()],
    }
    for name, cs in bad_cases.items():
        expect("fix-proof-invalid" in codes(prc.testset_findings(mk(cases=cs, scope=sc, reach=rc))),
               f"fix-proof-invalid for {name}")
    # FIX12 U2: --policy of a proof: fix case must be absolute under trusted_root
    for cmd in (f"python {DRIVER} --policy .laiath/pr-review-policy.json",
                f"python {DRIVER} --policy=.laiath/pr-review-policy.json"):
        d = mk(cases=[pf("C-ar", KEY, run={"cmd": cmd}), pf("C-cb", KEY2), regr_case()], scope=sc, reach=rc)
        expect(any(c == "fix-proof-invalid" and "--policy" in m for c, m in prc.testset_findings(d)),
               f"fix-proof-invalid for relative --policy: {cmd!r}")
    d = mk(cases=[pf("C-ar", KEY, run={"cmd": f"python {DRIVER} --policy={ROOT}/.laiath/pr-review-policy.json"}),
                  pf("C-cb", KEY2), regr_case()], scope=sc, reach=rc)
    expect(prc.testset_findings(d) == [], f"trusted --policy on a proof case: {prc.testset_findings(d)}")
    # reach key without a fix/change claim (claim kind new)
    d = mk(cases=[pf("C-ar", KEY), pf("C-cb", KEY2), regr_case()], scope=sc2, reach=rc)
    expect("fix-proof-invalid" in codes(prc.testset_findings(d)), "fix-proof-invalid without a fix/change claim")

    # key absent at base: claim case alone is enough; none -> new-key-untested
    sc4 = base_scope()
    sc4["claims"][0].update(models=["NewArch"])
    rc4 = {"items": [{"key": "NewArch:ar", "claimed": True, "source": "mechanical", "kept": True}]}
    d = mk(cases=[claim_case(key="NewArch:ar")], scope=sc4, reach=rc4)
    jw(d / "impact.json", {"base_keys": {"arches": ["Qwen35Moe", "Gemma4"], "features": []}})
    expect(prc.testset_findings(d) == [], f"new arch with a claim case: {prc.testset_findings(d)}")
    d = mk(cases=[claim_case(key="Qwen35Moe:ar")], scope=sc4, reach=rc4)
    jw(d / "impact.json", {"base_keys": {"arches": ["Qwen35Moe", "Gemma4"], "features": []}})
    expect("new-key-untested" in codes(prc.testset_findings(d)), "new-key-untested without a claim case")

    # L8: --policy must be an absolute path under trusted_root
    for cmd in (f"python {DRIVER} --policy .laiath/pr-review-policy.json",
                f"python {DRIVER} --policy=.laiath/pr-review-policy.json"):
        d = mk(cases=[claim_case(), regr_case(run={"cmd": cmd})])
        expect(codes(prc.testset_findings(d)) == ["untrusted-driver"], f"relative --policy: {cmd!r}")
    for cmd in (f"python {DRIVER} --policy {ROOT}/.laiath/pr-review-policy.json", f"python {DRIVER} --role head"):
        d = mk(cases=[claim_case(), regr_case(run={"cmd": cmd})])
        expect(prc.testset_findings(d) == [], f"trusted or absent --policy: {cmd!r}")
    # FIX13 Goal 6: argparse allow_abbrev forms of --policy are checked too
    for cmd in (f"python {DRIVER} --pol .laiath/pr-review-policy.json",
                f"python {DRIVER} --p=.laiath/pr-review-policy.json"):
        d = mk(cases=[claim_case(), regr_case(run={"cmd": cmd})])
        expect(codes(prc.testset_findings(d)) == ["untrusted-driver"], f"abbreviated relative --policy: {cmd!r}")
        d = mk(cases=[pf("C-ar", KEY, run={"cmd": cmd}), pf("C-cb", KEY2), regr_case()], scope=sc, reach=rc)
        expect(any(c == "fix-proof-invalid" and "--policy" in m for c, m in prc.testset_findings(d)),
               f"fix-proof-invalid for abbreviated --policy: {cmd!r}")
    d = mk(cases=[claim_case(), regr_case(run={"cmd": f"python {DRIVER} --pol={ROOT}/.laiath/pr-review-policy.json"})])
    expect(prc.testset_findings(d) == [], "trusted abbreviated --pol=")


def ev(*pairs) -> list[dict]:
    return [{"pattern": p, "why": "printed only when the key's observation held"} for p in pairs]


def rcase(keys, patterns, **kw) -> dict:
    """A regression case over the clean fixture's keys plus `keys`, evidence = the clean ones + `patterns`."""
    base = [f"REACH_OK {KEY}", f"REACH_OK {KEY2}"]
    return regr_case(keys=(KEY, KEY2) + tuple(keys), evidence_required=ev(*base, *patterns), **kw)


def test_reach_kinds() -> None:
    # REACH_STATIC / REACH_EXERCISED count as evidence for their kinds
    d = mk(cases=[claim_case(), rcase(["feature:quant-q4-k-m", "feature:session-management-api"],
                                      ["REACH_STATIC feature:quant-q4-k-m",
                                       "REACH_EXERCISED feature:session-management-api"])])
    expect(prc.testset_findings(d) == [], f"static/exercised evidence: {prc.testset_findings(d)}")
    # positive control: an unknown marker word does not count
    d = mk(cases=[claim_case(), rcase(["feature:quant-q4-k-m"], ["REACH_BOGUS feature:quant-q4-k-m"])])
    expect(codes(prc.testset_findings(d)) == ["reach-evidence-missing"], "unknown marker must not count")
    # legacy alias evidence: `REACH_OK feature:radix` for the canonical key, and the reverse
    d = mk(cases=[claim_case(), rcase(["feature:radix-attention"], ["REACH_OK feature:radix"])])
    expect(prc.testset_findings(d) == [], f"legacy alias evidence: {prc.testset_findings(d)}")
    d = mk(cases=[claim_case(), rcase(["feature:radix"], ["REACH_OK feature:radix-attention"])])
    expect(prc.testset_findings(d) == [], f"alias key, canonical evidence: {prc.testset_findings(d)}")
    d = mk(cases=[claim_case(), rcase(["feature:radix"], [])])
    expect(codes(prc.testset_findings(d)) == ["reach-evidence-missing"], "alias key without evidence")
    print("ROW reach evidence accepts static and exercised ok")


def test_force_offline_config() -> None:
    # reach-force-missing: argv flag, value >= N, env name
    cs = f"python {DRIVER} --role head"
    d = mk(cases=[claim_case(), regr_case(server={"argv": []})])
    fs = prc.testset_findings(d)
    expect(codes(fs) == ["reach-force-missing"] and "--max-concurrent>=2" in fs[0][1], f"missing argv flag: {fs}")
    d = mk(cases=[claim_case(), regr_case(server={"argv": ["--max-concurrent", "1"]})])
    expect(codes(prc.testset_findings(d)) == ["reach-force-missing"], "value below >=2")
    d = mk(cases=[claim_case(), regr_case(server={"argv": ["--max-concurrent=2"]})])
    expect(prc.testset_findings(d) == [], "--flag=value form satisfies force.argv")
    d = mk(cases=[claim_case(), rcase(["feature:cascade-attention"], ["REACH_OK feature:cascade-attention"])])
    fs = prc.testset_findings(d)
    expect(codes(fs) == ["reach-force-missing"] and "LAIATH_CASCADE_DIAG" in fs[0][1], f"missing env: {fs}")
    # FIX1: cascade-attention is forced through the batched MTP draft path (--mtp-gguf + --max-concurrent>=2)
    d = mk(cases=[claim_case(), rcase(["feature:cascade-attention"], ["REACH_OK feature:cascade-attention"],
                                      server={"argv": ["--max-concurrent", "2"], "env": {"LAIATH_CASCADE_DIAG": "1"}})])
    fs = prc.testset_findings(d)
    expect(codes(fs) == ["reach-force-missing"] and "--mtp-gguf" in fs[0][1], f"missing --mtp-gguf: {fs}")
    mtp = ["--mtp-gguf", "m.gguf", "--max-concurrent", "2"]
    for kw in ({"server": {"argv": mtp, "env": {"LAIATH_CASCADE_DIAG": "1"}}},
               {"server": {"argv": mtp}, "run": {"cmd": f"LAIATH_CASCADE_DIAG=1 {cs}"}}):
        d = mk(cases=[claim_case(), rcase(["feature:cascade-attention"], ["REACH_OK feature:cascade-attention"], **kw)])
        expect(prc.testset_findings(d) == [], f"env forced via {sorted(kw)}: {prc.testset_findings(d)}")
    print("ROW reach-force-missing ok")

    # reach-offline-key; a gap key is not flagged here
    d = mk(cases=[claim_case(), rcase(["feature:test-metadata-registry"], ["REACH_OK feature:test-metadata-registry"])])
    expect(codes(prc.testset_findings(d)) == ["reach-offline-key"], f"offline key: {prc.testset_findings(d)}")
    d = mk(cases=[claim_case(), rcase(["feature:multi-lora"], ["REACH_OK feature:multi-lora"])])
    expect(prc.testset_findings(d) == [], f"gap key must not be flagged: {prc.testset_findings(d)}")
    print("ROW reach-offline-key ok")

    # config-path-unrecorded
    rel = "model-source/m/decision_config.json"

    def cfg_case(cmd):
        return [claim_case(), regr_case(run={"cmd": cmd})]

    d = mk(cases=cfg_case(f"LAIATH_DECISION_CONFIG={d_abs(rel)} python {DRIVER} --role head"))
    expect(codes(prc.testset_findings(d)) == ["config-path-unrecorded"]
           and "no model-source.json" in prc.testset_findings(d)[0][1], "no model-source.json")
    for tmpl in ("LAIATH_DECISION_CONFIG={p} python " + DRIVER + " --role head",
                 "python " + DRIVER + " --decision-config {p}",
                 "python " + DRIVER + " --decision-config={p}",
                 "python " + DRIVER + " --decision-config \"{p}\""):
        d = mk(cases=cfg_case("x"))
        jw(d / "model-source.json", {"models": [{"name": "m", "configs": [{"name": "decision_config.json",
                                                                           "path": rel}]}]})
        good = d.as_posix() + "/" + rel
        for p in (rel, good):
            jw(d / "validation-testset.yaml", {"cases": cfg_case(tmpl.format(p=p))})
            expect(prc.testset_findings(d) == [], f"recorded config path {p!r} in {tmpl!r}: {prc.testset_findings(d)}")
        jw(d / "validation-testset.yaml", {"cases": cfg_case(tmpl.format(p=d.as_posix() + "/other.json"))})
        expect(codes(prc.testset_findings(d)) == ["config-path-unrecorded"], f"unrecorded path in {tmpl!r}")
    # a path recorded only in extra_configs[] is clean (absolute and repo-relative); an unrecorded one is flagged
    xrel = "model-source/decision_config.json/decision_config.json"
    tmpl = "LAIATH_DECISION_CONFIG={p} python " + DRIVER + " --role head"
    d = mk(cases=cfg_case("x"))
    jw(d / "model-source.json", {"models": [], "extra_configs": [{"name": "decision_config.json", "path": xrel}]})
    for p in (xrel, d.as_posix() + "/" + xrel):
        jw(d / "validation-testset.yaml", {"cases": cfg_case(tmpl.format(p=p))})
        expect(prc.testset_findings(d) == [], f"extra_configs path {p!r}: {prc.testset_findings(d)}")
    jw(d / "validation-testset.yaml", {"cases": cfg_case(tmpl.format(p=d.as_posix() + "/other.json"))})
    fs = prc.testset_findings(d)
    expect(codes(fs) == ["config-path-unrecorded"] and "extra_configs" in fs[0][1], f"unrecorded vs extra_configs: {fs}")
    print("ROW config-path-unrecorded ok")


def d_abs(rel: str) -> str:
    return "/tmp/x/" + rel


# --------------------------------------------------------------------------------------------
# U2: runs-check
# --------------------------------------------------------------------------------------------

def wr(d: Path, name: str, recs: list[dict]) -> None:
    (d / name).write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def runs_fixture() -> tuple[Path, list[dict]]:
    d = mk()
    recs = [{"case": "C-ar", "outcome": "PASS", "commit": HEAD},
            {"case": "R-1", "outcome": "PASS", "commit": HEAD},
            {"case": "R-1", "outcome": "PASS", "commit": BASE, "at_base": True}]
    wr(d, "validation-runs.jsonl", recs)
    wr(d, repo_ult.RECORD_FILE, [{"schema": repo_ult.SCHEMA, "kind": "full", "head": HEAD, "outcome": "green"}])
    return d, recs


def test_runs() -> None:
    d, recs = runs_fixture()
    expect(prc.runs_findings(d) == [], f"clean runs fixture: {prc.runs_findings(d)}")

    # missing head record (a PASS at an old head does not count)
    d, recs = runs_fixture()
    wr(d, "validation-runs.jsonl", [dict(recs[0], commit=OLDHEAD), *recs[1:]])
    expect(codes(prc.runs_findings(d)) == ["run-missing"], "run-missing row")

    # missing base record (an at_base record at the wrong sha does not count)
    d, recs = runs_fixture()
    wr(d, "validation-runs.jsonl", [recs[0], recs[1], dict(recs[2], commit=OLDHEAD)])
    expect(codes(prc.runs_findings(d)) == ["base-run-missing"], "base-run-missing row")
    d, recs = runs_fixture()
    wr(d, "validation-runs.jsonl", recs[:2])
    expect(codes(prc.runs_findings(d)) == ["base-run-missing"], "base record absent row")

    # missing repo-ult
    d, recs = runs_fixture()
    (d / repo_ult.RECORD_FILE).unlink()
    expect(codes(prc.runs_findings(d)) == ["repo-ult-missing"], "repo-ult-missing row")

    # repo-ult-base-missing: head fail needs a record at merge_base
    d, recs = runs_fixture()
    wr(d, repo_ult.RECORD_FILE, [{"schema": repo_ult.SCHEMA, "kind": "full", "head": HEAD, "outcome": "fail"}])
    expect(codes(prc.runs_findings(d)) == ["repo-ult-base-missing"], f"repo-ult-base-missing: {prc.runs_findings(d)}")
    wr(d, repo_ult.RECORD_FILE, [{"schema": repo_ult.SCHEMA, "kind": "full", "head": HEAD, "outcome": "fail"},
                                 {"schema": repo_ult.SCHEMA, "kind": "full", "head": BASE, "outcome": "green"}])
    expect("repo-ult-base-missing" not in codes(prc.runs_findings(d)), "base record clears repo-ult-base-missing")
    d, recs = runs_fixture()
    expect("repo-ult-base-missing" not in codes(prc.runs_findings(d)), "green head needs no base record")
    # proof: fix case without an at-base record
    d, recs = runs_fixture()
    jw(d / "validation-testset.yaml", {"cases": [claim_case(proof="fix", new=False, id="C-ar"), regr_case()]})
    expect(codes(prc.runs_findings(d)) == ["base-run-missing"], f"proof fix base-run-missing: {prc.runs_findings(d)}")

    # FAIL without a diagnosis, then malformed, then valid
    d, recs = runs_fixture()
    wr(d, "validation-runs.jsonl", [dict(recs[0], outcome="FAIL"), *recs[1:]])
    expect(codes(prc.runs_findings(d)) == ["diagnosis-missing"], "diagnosis-missing row")
    (d / "diagnosis").mkdir()
    (d / "diagnosis" / "C-ar.md").write_text("notes only\n", encoding="utf-8")
    expect(codes(prc.runs_findings(d)) == ["diagnosis-malformed"], "diagnosis-malformed row")
    (d / "diagnosis" / "C-ar.md").write_text("notes\nDIAGNOSIS C-ar class=pr-bug evidence=runs/x.log\n",
                                             encoding="utf-8")
    expect(prc.runs_findings(d) == [], "valid diagnosis clears the finding")
    # INCONCLUSIVE needs one too
    wr(d, "validation-runs.jsonl", [dict(recs[0], outcome="INCONCLUSIVE"), *recs[1:]])
    (d / "diagnosis" / "C-ar.md").unlink()
    expect(codes(prc.runs_findings(d)) == ["diagnosis-missing"], "INCONCLUSIVE needs a diagnosis")


# --------------------------------------------------------------------------------------------
# U3: rv-check / redteam-check
# --------------------------------------------------------------------------------------------

def findings_md(d: Path, head: str, body: str, extra_old: str = "") -> None:
    (d / "check-findings.md").write_text(
        f"## pr-review {OLDHEAD}\n{extra_old}\n## pr-review {head}\n{body}\n", encoding="utf-8")


def verdict(d: Path, sha: str = HEAD) -> None:
    (d / "check-verdicts.jsonl").write_text(json.dumps(
        {"verdict": "clear", "mode": "pr-review", "sha": sha, "ts": "2026-11-09T00:00:00+00:00"}) + "\n",
        encoding="utf-8")


def test_rv() -> None:
    d = mk()
    (d / "rv-candidates.txt").write_text(
        "RV-CANDIDATE K1 RV-5 a.rs:10 arch == X\nRV-CANDIDATE K2 RV-3 b.rs:4 \"Gemma\"\n", encoding="utf-8")
    findings_md(d, HEAD, "FINDING HIGH a.rs:10 RV-5 coupling | repro: x\nRV-DISMISSED K2 b.rs:4 test literal")
    verdict(d)
    expect(prc.rv_findings(d) == [], f"clean rv: {prc.rv_findings(d)}")

    # unanswered candidate
    findings_md(d, HEAD, "FINDING HIGH a.rs:10 RV-5 coupling | repro: x")
    expect(codes(prc.rv_findings(d)) == ["candidate-unanswered"], "candidate-unanswered row")
    # answers under an OLD head's section are ignored
    findings_md(d, HEAD, "", extra_old="RV-DISMISSED K2 b.rs:4 old\nFINDING HIGH a.rs:10 RV-5 old | repro: x")
    expect(codes(prc.rv_findings(d)) == ["candidate-unanswered", "section-missing"], "old section must not answer")
    # missing verdict record, and a verdict for another sha
    findings_md(d, HEAD, "FINDING HIGH a.rs:10 RV-5 c | repro: x\nRV-DISMISSED K2 b.rs:4 r")
    (d / "check-verdicts.jsonl").unlink()
    expect(codes(prc.rv_findings(d)) == ["verdict-missing"], "verdict-missing row")
    verdict(d, OLDHEAD)
    expect(codes(prc.rv_findings(d)) == ["verdict-missing"], "verdict at another head does not count")
    # candidates file missing
    (d / "rv-candidates.txt").unlink()
    expect(codes(prc.rv_findings(d)) == ["candidates-missing"], "candidates-missing row")


def test_redteam() -> None:
    d = mk()
    (d / "report-redteam.md").write_text(
        "CHALLENGE missed-reach HIGH RTR-1 | c1 | basis: a.rs:1\n"
        "CHALLENGE score-inflation MED RTR-2 | c2 | basis: runs/x\n", encoding="utf-8")
    findings_md(d, HEAD, 'RTR-CONFIRMED RTR-1 HIGH\nRTR-REJECTED RTR-2 a.rs:3 "quoted code"')
    # confirmed missed-reach not yet appended
    expect(codes(prc.redteam_findings(d)) == ["confirmed-not-appended"], f"{prc.redteam_findings(d)}")
    rc = base_reach()
    rc["items"].append({"key": "Gemma4:cb_spec", "claimed": False, "source": "redteam:RTR-1", "kept": True})
    jw(d / "scope" / "reach.json", rc)
    expect(prc.redteam_findings(d) == [], f"clean redteam: {prc.redteam_findings(d)}")
    # F7: a confirmed rv-missed needs a FINDING line carrying the RTR id
    d7 = mk()
    (d7 / "report-redteam.md").write_text("CHALLENGE rv-missed HIGH RTR-1 | c1 | basis: a.rs:1\n", encoding="utf-8")
    findings_md(d7, HEAD, "RTR-CONFIRMED RTR-1 HIGH")
    expect(codes(prc.redteam_findings(d7)) == ["confirmed-not-filed"], f"rv-missed unfiled: {prc.redteam_findings(d7)}")
    findings_md(d7, HEAD, "RTR-CONFIRMED RTR-1 HIGH\nFINDING HIGH a.rs:1 RV-3 hardcoded arch (RTR-1) | repro: x")
    expect(prc.redteam_findings(d7) == [], f"rv-missed filed: {prc.redteam_findings(d7)}")

    # L6: only a line matching the scorer's FINDING grammar files it; RTR-10 does not file RTR-1
    findings_md(d7, HEAD, "RTR-CONFIRMED RTR-1 HIGH\nFINDING (RTR-1) x")
    expect(codes(prc.redteam_findings(d7)) == ["confirmed-not-filed"], "bare FINDING (RTR-1) does not file")
    findings_md(d7, HEAD, "RTR-CONFIRMED RTR-1 HIGH\nFINDING HIGH a.rs:1 RV-3 x (RTR-10)")
    expect(codes(prc.redteam_findings(d7)) == ["confirmed-not-filed"], "RTR-10 does not file RTR-1")

    # undispositioned
    findings_md(d, HEAD, "RTR-CONFIRMED RTR-1 HIGH")
    expect(codes(prc.redteam_findings(d)) == ["undispositioned"], "undispositioned row")
    # dispositions under an old head's section are ignored
    findings_md(d, HEAD, "", extra_old='RTR-CONFIRMED RTR-1 HIGH\nRTR-REJECTED RTR-2 a.rs:3 "q"')
    expect(codes(prc.redteam_findings(d)) == ["undispositioned"], "old section must not disposition")
    # two dispositions, rejected without quote, unknown id
    findings_md(d, HEAD, 'RTR-CONFIRMED RTR-1 HIGH\nRTR-REJECTED RTR-1 a.rs:3 "q"\nRTR-REJECTED RTR-2 a.rs:3')
    expect(codes(prc.redteam_findings(d)) == ["multiple-dispositions", "rejected-malformed"], "dup + malformed")
    findings_md(d, HEAD, 'RTR-CONFIRMED RTR-1 HIGH\nRTR-REJECTED RTR-2 a.rs:3 "q"\nRTR-CONFIRMED RTR-9 MED')
    expect(codes(prc.redteam_findings(d)) == ["unknown-rtr"], "unknown-rtr row")
    (d / "report-redteam.md").unlink()
    expect(codes(prc.redteam_findings(d)) == ["redteam-missing"], "redteam-missing row")


def test_unrun_model_unavailable() -> None:
    cases = [claim_case(), regr_case(keys=(KEY,))]  # no regression case for KEY2

    def reach_with(**fields) -> dict:
        r = base_reach()
        for it in r["items"]:
            if it["key"] == KEY2:
                it.update(fields)
        return r

    fs = prc.testset_findings(mk(cases=cases))
    expect(codes(fs) == ["reach-uncovered"], f"no reason: {fs}")
    d = mk(cases=cases, reach=reach_with(unrun_reason="model-unavailable", unrun_evidence="ev.txt"))
    expect("reach-uncovered" in codes(prc.testset_findings(d)), "evidence file missing must keep the finding")
    (d / "ev.txt").write_text("weights absent\n", encoding="utf-8")
    expect(prc.testset_findings(d) == [], f"model-unavailable + evidence: {prc.testset_findings(d)}")
    d = mk(cases=cases, reach=reach_with(unrun_reason="other", unrun_evidence="ev.txt"))
    (d / "ev.txt").write_text("x", encoding="utf-8")
    expect("reach-uncovered" in codes(prc.testset_findings(d)), "another reason keeps the finding")
    d = mk(cases=cases, reach=reach_with(unrun_reason="model-unavailable", unrun_evidence="../ev_out.txt"))
    (d.parent / "ev_out.txt").write_text("x", encoding="utf-8")
    try:
        expect("reach-uncovered" in codes(prc.testset_findings(d)), "outside evidence keeps the finding")
    finally:
        (d.parent / "ev_out.txt").unlink(missing_ok=True)


def main() -> int:
    try:
        test_testset_table()
        test_unrun_model_unavailable()
        test_trust_and_claims()
        test_reach_kinds()
        test_force_offline_config()
        test_runs()
        test_rv()
        test_redteam()
    finally:
        for t in _TMP:
            shutil.rmtree(t, ignore_errors=True)
    print("SUITE pr_review_checks OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
