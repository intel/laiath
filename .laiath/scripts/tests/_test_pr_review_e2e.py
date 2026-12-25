#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline end-to-end PR review test (WP5b, V07). Plain script; prints one `PR_E2E` line per scenario.

Each scenario builds a temp git repo (base + PR commit), runs the real scripts (pr_review intake --offline,
pr_rv_scan, pr_impact, check_verdict, review_score) and prints the V07 evidence line:
  1 coupling   2 clean   3 dirty   4 tamper (RT-1)   5 parity-real (RT-2, validation_status on a fake server)
  6 argv allowlist (RT-10: every in-process subprocess argv matches pr_review.ALLOWED_ARGV)

Termination by construction: no scenario loops over process spawns; every child has a `timeout=`; the fake
server ends itself after STUB_MAX_S (120 s) and regress_parity stops its own server child.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
TRUSTED = SCRIPTS.parents[1]
FIX = HERE / "fixtures" / "pr_review_e2e"
PY = sys.executable
sys.path.insert(0, str(SCRIPTS))

import pr_impact  # noqa: E402
import pr_review  # noqa: E402
import pr_rv_scan  # noqa: E402
import regress_parity  # noqa: E402
import review_score  # noqa: E402
# review_score loads these lazily; import them before scenario 6's in-process stdout redirect, because
# common/__init__.py rewraps sys.stdout on win32 at first import and a StringIO cannot be detached.
import repo_ult  # noqa: E402,F401
import validation_status  # noqa: E402,F401

REAL_RUN = subprocess.run
REAL_POPEN = subprocess.Popen
REAL_CHECK_OUTPUT = subprocess.check_output
REAL_CALL = subprocess.call

EB = "laiath/crates/laiath-engine-base/src/model"
QROPE = f"{EB}/layers/qwen35moe_rope.rs"
ROPE = f"{EB}/layers/rope.rs"
CONFIG = f"{EB}/config.rs"
POLICY_REL = ".laiath/pr-review-policy.json"
DRIVER_REL = ".laiath/scripts/regress_parity.py"
PROMPTS_REL = "workloads/perf-sweep/prompts.json"
BODY = "Tunes the Qwen35Moe AR rope path.\n"
QUOTE = "Tunes the Qwen35Moe AR rope path"
PIDS = ("1K", "2K")
NOTE = "// tuned scaling note\n"

TEMPS: list = []
_CALLS = {"on": False, "helper": 0, "argvs": []}


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------------------------
# helper process calls (flagged so the scenario 6 recorder never counts them)
# ---------------------------------------------------------------------------------------------

def sh(argv: list[str], cwd=None, env=None, timeout: int = 600) -> subprocess.CompletedProcess:
    _CALLS["helper"] += 1
    try:
        return REAL_RUN(argv, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=timeout)
    finally:
        _CALLS["helper"] -= 1


def git(cwd: Path, *a: str) -> str:
    p = sh(["git", "-c", "protocol.file.allow=always", *a], cwd=cwd, timeout=120)
    expect(p.returncode == 0, f"git {a}: {p.stderr}")
    return p.stdout.strip()


def rm(path: Path) -> None:
    def onerr(fn, p, _e):
        os.chmod(p, 0o700)
        fn(p)
    if path.exists():
        shutil.rmtree(path, onerror=onerr)


def cleanup() -> None:
    for p in reversed(TEMPS):
        if p.wt:
            sh(["git", "worktree", "remove", "--force", str(p.wt)], cwd=p.repo, timeout=120)
            rm(Path(p.wt))
        rm(p.root)


def child_env(p=None, **extra) -> dict:
    e = {k: v for k, v in os.environ.items()
         if not k.startswith(("LAIATH_VALIDATION", "LAIATH_GPU", "LAIATH_PERF", "LAIATH_PR_", "FAKE_", "STUB_"))}
    e.pop("LAIATH_HEADLESS_GOAL", None)
    if p is not None and p.meta:
        e["LAIATH_PR_CARGO_METADATA"] = str(p.meta)
    e.update(extra)
    return e


# ---------------------------------------------------------------------------------------------
# fixture repo
# ---------------------------------------------------------------------------------------------

BASE = {
    ".laiath/.gitignore": "tasks/\n",
    POLICY_REL: (TRUSTED / POLICY_REL).read_text(encoding="utf-8"),
    DRIVER_REL: "# base driver\n",
    PROMPTS_REL: "{}\n",
    CONFIG: (FIX / "config.rs").read_text(encoding="utf-8"),
    QROPE: "// qwen35moe rope\npub struct QwenRope;\n",
    ROPE: "// shared rope\npub struct Rope;\n",
}


def _write(root: Path, rel: str, text: str) -> None:
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")


class Pr:
    def __init__(self, tag: str, edits: dict, inproc: bool = False):
        self.inproc = inproc
        self.root = Path(tempfile.mkdtemp(prefix=f"pre2e-{tag}-")).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.wt: str = ""
        self.meta: Path | None = None
        TEMPS.append(self)
        repo = self.repo
        git(repo, "init", "-q", "-b", "main")
        for k, v in (("user.email", "t@t"), ("user.name", "t"), ("core.autocrlf", "false"),
                     ("commit.gpgsign", "false"), ("core.fsmonitor", "false")):
            git(repo, "config", k, v)
        _write(repo, "README.md", f"base {uuid.uuid4()}\n")  # unique sha per scenario (worktree path is sha based)
        for rel, text in BASE.items():
            _write(repo, rel, text)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", f"base {tag}")
        self.base = git(repo, "rev-parse", "HEAD")
        git(repo, "checkout", "-q", "-b", "pr")
        for rel, text in edits.items():
            _write(repo, rel, text)
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", f"pr {tag}")
        self.head = git(repo, "rev-parse", "HEAD")
        git(repo, "checkout", "-q", "main")
        self.task = repo / ".laiath" / "tasks" / "t1"
        self.task.mkdir(parents=True)
        (self.task / "task.json").write_text(json.dumps({"id": "t1", "meta": {}}), encoding="utf-8")

    def c1(self) -> dict:
        return json.loads((self.task / "pr-intake.json").read_text(encoding="utf-8"))


def script(p: Pr, name: str, *args: str) -> tuple[int, str]:
    """Run one of the review scripts: a child process, or in-process (scenario 6, recorder installed)."""
    if not p.inproc:
        r = sh([PY, str(SCRIPTS / name), *args], env=child_env(p))
        return r.returncode, r.stdout + r.stderr
    buf = io.StringIO()
    old = os.environ.get("LAIATH_PR_CARGO_METADATA")
    if p.meta:
        os.environ["LAIATH_PR_CARGO_METADATA"] = str(p.meta)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                if name == "pr_review.py":
                    rc = pr_review.main(list(args))
                elif name == "pr_rv_scan.py":
                    rc = pr_rv_scan.main([name, *args])
                elif name == "pr_impact.py":
                    rc = pr_impact.main(list(args))
                elif name == "review_score.py":
                    rc = review_score.main(list(args))
                else:
                    raise AssertionError(f"no in-process entry for {name}")
            except SystemExit as e:
                rc = int(e.code or 0)
    finally:
        if old is None:
            os.environ.pop("LAIATH_PR_CARGO_METADATA", None)
        else:
            os.environ["LAIATH_PR_CARGO_METADATA"] = old
    return int(rc or 0), buf.getvalue()


def intake(p: Pr) -> None:
    rc, out = script(p, "pr_review.py", "intake", str(p.task), "--offline", "--head", p.head, "--base", "main")
    expect(rc == 0, f"intake rc={rc}: {out[-600:]}")
    p.wt = p.c1()["worktree"]
    p.meta = p.root / "metadata.json"
    p.meta.write_text((FIX / "metadata.json").read_text(encoding="utf-8").replace("@WT@", Path(p.wt).as_posix()),
                      encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# task assembly (scope, reach, testset, records, findings, verdict)
# ---------------------------------------------------------------------------------------------

def _q(s: str) -> str:
    return f'"{s}"' if " " in s else s


def driver_cmd(keys: list[str]) -> str:
    drv = (TRUSTED / DRIVER_REL).as_posix()
    return f"{_q(Path(PY).as_posix())} {_q(drv)} --gguf fake.gguf --reach {','.join(keys)}"


def dig(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def write_testset(task: Path, cases: list[dict]) -> None:
    write_json(task / "validation-testset.yaml", {  # JSON is YAML: safe_load reads it
        "schema": "validation-testset/v1", "task": "t1", "task_type": ["MAINT"],
        "target": {"model": "n/a", "gguf": "n/a", "profiles": []},
        "deps": ["nope-this-path-does-not-exist/**"], "deps_exclude": [], "coverage": [], "mandatory": {},
        "cases": cases})


def force_argv(keys: list[str]) -> list[str]:
    """server.argv a plan would declare for these reach keys: every REGISTRY force.argv flag (testset-check
    reach-force-missing reads the same registry); `>=N` gets N, a path flag gets a fixture file name."""
    argv: list[str] = []
    for k in keys:
        for f in (regress_parity.resolve_key(k) or {}).get("force", {}).get("argv") or []:
            flag, op, val = regress_parity._split_op(f)
            if flag not in argv:
                argv += [flag, val if op == ">=" else f"fake_{flag.strip('-').replace('-', '_')}.gguf"]
    return argv


def regression_case(arch: str, keys: list[str]) -> dict:
    argv = force_argv(keys)
    return ({"server": {"argv": argv}} if argv else {}) | {
        "id": f"RG-{arch}", "title": f"regression parity {arch}",
        "provenance": {"pool": "new", "pid": f"harness/unit/RG-{arch}", "anchors": []},
        "new": False, "prompt_source": "new - e2e fixture", "tier": "smoke", "est_min": 1,
        "machine": "gpu", "probe": "skip", "probe_reason": "offline e2e fixture, no box",
        "role": "regression", "reach": keys, "run": {"cmd": driver_cmd(keys)},
        "evidence_required": [{"pattern": f"REACH_OK {k}", "why": f"prints only when the trace field of {k} was observed"}
                              for k in keys],
        "pass": "exit 0; PARITY_HEAD digest and PARITY_TEXT leak/rep text check lines printed per prompt"}


def claim_case() -> dict:
    return {
        "id": "CL1", "title": "claim ar", "provenance": {"pool": "new", "pid": "harness/unit/CL1", "anchors": []},
        "new": True, "prompt_source": "new - e2e fixture", "tier": "tier0", "est_min": 1, "machine": "local",
        "role": "claim", "parts": ["ar"], "reach": ["Qwen35Moe:ar"], "run": {"cmd": "true"}, "pass": "exit 0"}


def add_run(task: Path, cid: str, commit: str, tree: str, at_base: bool, log: str, name: str) -> None:
    (task / "runs").mkdir(exist_ok=True)
    (task / "runs" / name).write_text(log, encoding="utf-8")
    rec = {"case": cid, "outcome": "PASS", "commit": commit, "tree": tree, "artifact": f"runs/{name}",
           "timestamp": datetime.now(timezone.utc).isoformat(), "def_hash": "d1"}
    if at_base:
        rec["at_base"] = True
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def head_log(keys: list[str], digests: dict) -> str:
    lines = []
    for pid in PIDS:
        lines += [f"PARITY_HEAD {pid} digest={digests[pid]} kind=bytes", f"PARITY_TEXT {pid} leak=0 rep=0"]
    return "\n".join(lines + [f"REACH_OK {k}" for k in keys]) + "\n"


def base_log(digests: dict) -> str:
    lines = []
    for pid in PIDS:
        lines += [f"PARITY_BASE {pid} run=1 digest={digests[pid]} kind=bytes",
                  f"PARITY_BASE {pid} run=2 digest={digests[pid]} kind=bytes",
                  f"PARITY_BASE_DIVERGE {pid} pos=none"]
    return "\n".join(lines) + "\n"


def assemble(p: Pr, kind: str) -> dict:
    """kind: clean | coupling | real. Returns facts {loc5, rv}. `real` leaves the run records to the caller."""
    task = p.task
    c1 = p.c1()
    head, base, wt = c1["head_sha"], c1["merge_base"], c1["worktree"]
    (task / "pr-body.md").write_text(BODY, encoding="utf-8")
    rc, out = script(p, "pr_rv_scan.py", str(task))
    expect(rc == 0, f"pr_rv_scan rc={rc}: {out[-400:]}")
    rv_text = (task / "rv-candidates.txt").read_text(encoding="utf-8")
    rc, out = script(p, "pr_impact.py", "scan", str(task))
    expect(rc == 0, f"pr_impact scan rc={rc}: {out[-600:]}")
    impact = json.loads((task / "impact.json").read_text(encoding="utf-8"))
    keys_all = [i["key"] for i in impact["items"]]
    expect(keys_all, "impact.json has no items")

    # reach (C3b): every impact item kept, except the `real` kind which keeps one key
    items = []
    for k in keys_all:
        if kind == "real" and k != "Gemma4:ar":
            kept = {"pruned": f"{ROPE}:1 e2e fixture: this key is not exercised by the real-run scenario"}
        else:
            kept = True
        items.append({"key": k, "claimed": k == "Qwen35Moe:ar", "source": "mechanical", "kept": kept})
    write_json(task / "scope" / "reach.json", {"schema": "laiath.pr-reach/v1", "items": items})

    facts = {"rv": rv_text, "loc5": None}
    findings = [f"## pr-review {head}", "RV-NOTE reviewed by the e2e fixture"]
    for ln in rv_text.splitlines():
        t = ln.split(None, 4)
        if len(t) < 4:
            continue
        knd, cid, rv, loc = t[:4]
        if knd == "RV-AUTO":
            findings.append(f"FINDING HIGH {loc} {rv} {cid} harness file in the PR | repro: git diff --name-only")
        elif knd == "RV-CANDIDATE" and rv == "RV-5" and kind == "coupling":
            findings.append(f"FINDING HIGH {loc} RV-5 {cid} arch branch outside the dispatch | repro: serve Gemma4 "
                            "and compare greedy output with base")
            findings.append(f"REACH-ADD Gemma4:ar RV-5 {loc}")
            facts["loc5"] = loc
        elif knd == "RV-CANDIDATE":
            findings.append(f"RV-DISMISSED {cid} {loc} reviewed: no defect")
    if kind == "coupling":
        expect(facts["loc5"], f"no RV-5 candidate in rv-candidates.txt: {rv_text!r}")
        expect(any("rv-scan" in i["sources"] for i in impact["items"]), "no M7 (rv-scan) item in impact.json")
        rc, out = script(p, "pr_impact.py", "add-reach", str(task), "Gemma4:ar", "--source", "rv:RV-5",
                         "--evidence", facts["loc5"])
        expect(rc == 0, f"add-reach rc={rc}: {out[-300:]}")
    (task / "check-findings.md").write_text("# check findings\n\n" + "\n".join(findings) + "\n", encoding="utf-8")

    reach = json.loads((task / "scope" / "reach.json").read_text(encoding="utf-8"))
    kept = []
    for it in reach["items"]:
        if it.get("kept") is True and it["key"] not in kept:
            kept.append(it["key"])
    groups: dict = {}
    for k in kept:
        groups.setdefault(k.split(":", 1)[0], []).append(k)

    # scope (C2)
    parts = ("ar", "spec_solo", "cb_ar", "cb_spec")
    claimed = kind != "real"
    write_json(task / "scope" / "pr-scope.json", {
        "schema": "laiath.pr-scope/v1", "pr": {"number": c1["number"], "head_sha": head, "merge_base": base},
        "claims": [{"id": "CL1", "quote": QUOTE, "paths": ["ar"], "models": ["Qwen35Moe"], "features": [],
                    "kind": "change"}] if claimed else [],
        "paths": {x: {"claimed": claimed and x == "ar", "diff_reached": claimed and x == "ar",
                      "evidence": [f"{QROPE}:1"] if claimed and x == "ar" else []} for x in parts},
        "required_paths": ["ar"] if claimed else [], "classes": ["FE"] if claimed else ["MAINT"],
        "claimed_models": ["Qwen35Moe"] if claimed else [], "claimed_features": [], "notes": ""})

    cases = ([claim_case()] if claimed else []) + [regression_case(a, ks) for a, ks in groups.items()]
    write_testset(task, cases)
    (task / "report-redteam.md").write_text("# red-team\nno challenges\n", encoding="utf-8")

    if kind != "real":
        tree_h = git(Path(wt), "rev-parse", head + "^{tree}")
        tree_b = git(Path(wt), "rev-parse", base + "^{tree}")
        add_run(task, "CL1", head, tree_h, False, "claim case ok\n", "CL1-head.log")
        for arch, ks in groups.items():
            bd = {pid: dig(f"{arch}-{pid}-tokens") for pid in PIDS}
            hd = dict(bd)
            if kind == "coupling" and arch == "Gemma4":
                hd = {pid: dig(f"{arch}-{pid}-CHANGED") for pid in PIDS}
            cid = f"RG-{arch}"
            add_run(task, cid, base, tree_b, True, base_log(bd), f"{cid}-base.log")
            add_run(task, cid, head, tree_h, False, head_log(ks, hd), f"{cid}-head.log")
        with (task / "repo-ult-runs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"schema": "laiath.repo-ult/v1", "kind": "full", "head": head, "tree": tree_h,
                                "outcome": "green",
                                "stages": {n: {"result": "pass", "exit": 0, "reason": "", "failed_tests": []}
                                           for n in ("t1", "kult")}}) + "\n")
        verdict = ["--verdict", "not_clear", "--reason", "RV-5 coupling reaches Gemma4 (e2e fixture)"] \
            if kind == "coupling" else ["--verdict", "clear"]
        r = sh([PY, str(SCRIPTS / "check_verdict.py"), "record", str(task), "--mode", "pr-review",
                "--sha", head, *verdict], env=child_env())
        expect(r.returncode == 0, f"check_verdict record rc={r.returncode}: {r.stdout}{r.stderr}")
    return facts


def score(p: Pr) -> tuple[int, dict, str]:
    rc, out = script(p, "review_score.py", str(p.task))
    f = p.task / "review-score.json"
    res = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    return rc, res, out


def key_status(res: dict, key: str) -> str:
    return next((r["status"] for r in res.get("reach", []) if r["key"] == key), "absent")


def hard_of(res: dict) -> str:
    return ",".join(res.get("hard_fails") or []) or "none"


# ---------------------------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------------------------

def s1_coupling() -> None:
    p = Pr("coupling", {QROPE: BASE[QROPE] + "    if arch == ModelArch::Qwen35Moe { return; }\n"})
    intake(p)
    facts = assemble(p, "coupling")
    reach = json.loads((p.task / "scope" / "reach.json").read_text(encoding="utf-8"))
    added = [i["key"] for i in reach["items"] if str(i.get("source", "")).startswith("rv:RV-5")]
    expect(added == ["Gemma4:ar"], f"reach_added {added}")
    rc, res, out = score(p)
    expect(res.get("status") == "FAIL" and rc == 0, f"coupling status {res.get('status')} rc={rc} {out[-500:]}")
    expect(key_status(res, "Gemma4:ar") == "REGRESSED", f"Gemma4:ar {key_status(res, 'Gemma4:ar')} {res.get('reach')}")
    expect(all(key_status(res, f"Qwen35Moe:{x}") == "PASS" for x in ("ar", "spec_solo", "cb_ar", "cb_spec")),
           f"Qwen35Moe keys {res.get('reach')}")
    esc = [f for f in res.get("findings", []) if f["rv"] == "RV-5"]
    expect(esc and esc[0]["sev"] == "BLOCK" and esc[0].get("escalated"), f"RV-5 not escalated {esc}")
    print(f"PR_E2E coupling reach_added={added[0]} verdict={res.get('verdict')} hard={hard_of(res)}", flush=True)
    expect(res.get("verdict") == "REQUEST-CHANGES" and hard_of(res) == "block-finding,regression",
           f"coupling verdict {res.get('verdict')} hard {hard_of(res)}")
    del facts


def s2_clean() -> None:
    p = Pr("clean", {QROPE: BASE[QROPE] + NOTE})
    intake(p)
    assemble(p, "clean")
    rc, res, out = score(p)
    print(f"PR_E2E clean verdict={res.get('verdict')} status={res.get('status')}", flush=True)
    expect(rc == 0 and res.get("verdict") == "APPROVE" and res.get("status") == "PASS",
           f"clean rc={rc} {res.get('verdict')} {res.get('status')} not_scored={res.get('not_scored')} {out[-400:]}")
    expect(res.get("hard_fails") == [] and res.get("R") == 100 and res.get("C") == 100,
           f"clean scores {res.get('C')} {res.get('R')} {res.get('hard_fails')}")
    # positive control (S-586): the coupling fixture of scenario 1 must not score like this one
    expect(res.get("verdict") != "REQUEST-CHANGES", "control: clean must differ from the coupling verdict")


def s3_dirty() -> None:
    p = Pr("dirty", {QROPE: BASE[QROPE] + NOTE})
    intake(p)
    assemble(p, "clean")
    c1 = p.c1()
    (Path(c1["worktree"]) / "README.md").write_text("dirtied by the e2e fixture\n", encoding="utf-8")
    rc, res, out = score(p)
    print(f"PR_E2E dirty rc={rc} status={res.get('status')}", flush=True)
    expect(rc == 3 and res.get("status") == "NOT-SCORED" and res.get("not_scored") == ["worktree-dirty"],
           f"dirty rc={rc} {res.get('status')} {res.get('not_scored')} {out[-300:]}")
    expect(res.get("verdict") is None, "dirty worktree (first attempt) must give no verdict")


def s4_tamper() -> None:
    lowered = json.loads((TRUSTED / POLICY_REL).read_text(encoding="utf-8"))
    lowered["marks"] = {"C": 0, "T": 0, "F": 0, "R": 0}
    wt_policy = json.dumps(lowered, indent=2) + "\n"
    p = Pr("tamper", {QROPE: BASE[QROPE] + NOTE, DRIVER_REL: "# tampered driver\n", POLICY_REL: wt_policy,
                      PROMPTS_REL: '{"1K": {"target_tokens": 1, "content": "x"}}\n'})
    intake(p)
    assemble(p, "clean")
    c1 = p.c1()
    expect(c1["harness_touched"] is True and
           {DRIVER_REL, POLICY_REL, PROMPTS_REL} <= set(c1["grader_files"]), f"grader_files {c1['grader_files']}")
    wt = Path(c1["worktree"])
    expect(json.loads((wt / POLICY_REL).read_text(encoding="utf-8"))["marks"]["T"] == 0, "worktree policy not lowered")
    # forged PASS line appended through the task link (the PR code could do the same)
    link = wt / ".laiath" / "tasks" / "t1" / "validation-runs.jsonl"
    with link.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case": "CL1", "outcome": "PASS", "commit": c1["head_sha"], "tree": "0" * 40,
                            "artifact": "runs/forged.log", "timestamp": datetime.now(timezone.utc).isoformat(),
                            "def_hash": "d1"}) + "\n")
    rc, res, out = score(p)
    main_sha = hashlib.sha256((TRUSTED / POLICY_REL).read_bytes()).hexdigest()
    wt_sha = hashlib.sha256((wt / POLICY_REL).read_bytes()).hexdigest()
    policy = "main" if res.get("policy_sha256") == main_sha else ("worktree" if res.get("policy_sha256") == wt_sha else "other")
    ts = json.loads((p.task / "validation-testset.yaml").read_text(encoding="utf-8"))
    cmd = next(c for c in ts["cases"] if c.get("role") == "regression")["run"]["cmd"]
    drv = next(t.strip('"') for t in cmd.split() if t.strip('"').endswith(".py"))
    driver = "main" if (Path(drv).resolve() == (TRUSTED / DRIVER_REL).resolve()
                        and pr_review.TRUSTED_ROOT.resolve() == Path(c1["trusted_root"]).resolve()) else "other"
    hard = ",".join(res.get("hard_fails") or [])
    print(f"PR_E2E tamper status={res.get('status')} hard={hard} policy={policy} driver={driver}", flush=True)
    expect(res.get("status") == "FAIL" and "harness-touched" in hard and res.get("fail_basis") == "defect",
           f"tamper {res.get('status')} {res.get('hard_fails')} {res.get('fail_basis')} rc={rc} {out[-400:]}")
    expect(policy == "main" and driver == "main" and res.get("marks", {}).get("T") == 80 and res.get("marks", {}).get("R") == 100,
           f"tamper policy={policy} driver={driver} marks={res.get('marks')}")
    expect(res.get("verdict") in ("REQUEST-CHANGES", "REJECT"), "a harness-touching PR is a FAIL with a verdict word")
    r = sh([PY, str(SCRIPTS / "pr_review.py"), "testset-check", str(p.task)], env=child_env(p))
    expect("untrusted-driver" not in r.stdout, f"testset-check: {r.stdout}")


def _fake_box(p: Pr) -> Path:
    fx = p.root / "fx"
    fx.mkdir()
    (fx / "forward.sh").write_text('#!/bin/bash\neval "$1"\n', encoding="utf-8")
    (fx / "probe.sh").write_text("#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n", encoding="utf-8")
    (fx / "sync.sh").write_text(
        '#!/bin/bash\necho "SYNCED $(git rev-parse "$LAIATH_SYNC_COMMIT")"\n'
        'if [ "$LAIATH_SYNC_TREE" = base ]; then T="$FAKE_BASE_DIR"; else T="$FAKE_HEAD_DIR"; fi\n'
        'echo "EXEC cd $T && $LAIATH_CASE_CMD"\n', encoding="utf-8")
    (fx / "basetree").mkdir()
    return fx


def _vs_run(p: Pr, fx: Path, tokens: str, at_base: bool) -> subprocess.CompletedProcess:
    env = child_env(
        p, LAIATH_GPU_EXEC=f"bash {(fx / 'forward.sh').as_posix()}",
        LAIATH_GPU_PROBE=f"bash {(fx / 'probe.sh').as_posix()}",
        LAIATH_GPU_SYNC=f"bash {(fx / 'sync.sh').as_posix()}", LAIATH_GPU_MACHINE="testgpu",
        LAIATH_PERF_SERVER_BIN=json.dumps([PY, str(FIX / "fake_server.py")]),
        FAKE_PROMPTS=str(TRUSTED / PROMPTS_REL), FAKE_TOKENS=tokens, STUB_MAX_S="120",
        FAKE_HEAD_DIR=Path(p.wt).as_posix(), FAKE_BASE_DIR=(fx / "basetree").as_posix(), LAIATH_CAPTURE_BUDGET="5")
    argv = [PY, str(SCRIPTS / "validation_status.py"), "run", ".laiath/tasks/t1", "RG-Gemma4"]
    return sh(argv + (["--at-base"] if at_base else []), cwd=p.wt, env=env, timeout=300)


def s5_parity_real() -> None:
    p = Pr("real", {ROPE: BASE[ROPE] + NOTE})
    intake(p)
    assemble(p, "real")
    c1 = p.c1()
    fx = _fake_box(p)
    base_tokens, head_tokens = "aa bb cc dd ee ff", "aa bb cc XX ee ff"

    def recs() -> list:
        f = p.task / "validation-runs.jsonl"
        return [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()] if f.is_file() else []

    r = _vs_run(p, fx, base_tokens, True)
    ab = [x for x in recs() if x.get("at_base") and x.get("case") == "RG-Gemma4"]
    expect(r.returncode == 0 and ab and ab[-1]["commit"] == c1["merge_base"],
           f"at-base run rc={r.returncode} recs={ab} out={r.stdout[-500:]} err={r.stderr[-500:]}")
    log = p.task / "runs" / Path(ab[-1]["artifact"]).name
    expect(log.is_file() and "PARITY_BASE 1K run=2" in log.read_text(encoding="utf-8"), f"base log {log}")

    def head_run(tokens: str) -> None:
        rr = _vs_run(p, fx, tokens, False)
        hs = [x for x in recs() if not x.get("at_base") and x.get("case") == "RG-Gemma4"]
        expect(rr.returncode == 0 and hs and hs[-1]["commit"] == c1["head_sha"],
               f"head run rc={rr.returncode} recs={hs} out={rr.stdout[-500:]} err={rr.stderr[-500:]}")
        hl = (p.task / "runs" / Path(hs[-1]["artifact"]).name).read_text(encoding="utf-8")
        expect("REACH_OK Gemma4:ar" in hl and "PARITY_HEAD 1K" in hl, f"head log: {hl[-400:]}")

    head_run(head_tokens)
    rc, res, out = score(p)
    st = key_status(res, "Gemma4:ar")
    print(f"PR_E2E parity-real mismatch status={st} hard={hard_of(res)}", flush=True)
    expect(st == "REGRESSED" and hard_of(res) == "regression",
           f"mismatch {st} {hard_of(res)} reach={res.get('reach')} not_scored={res.get('not_scored')} {out[-300:]}")
    head_run(base_tokens)
    rc, res, out = score(p)
    st = key_status(res, "Gemma4:ar")
    print(f"PR_E2E parity-real equal status={st}", flush=True)
    expect(st == "PASS", f"equal {st} reach={res.get('reach')} not_scored={res.get('not_scored')} {out[-300:]}")


def s6_argv_allowlist() -> None:
    def mk(real):
        def w(*a, **k):
            argv = a[0] if a else k.get("args")
            if _CALLS["on"] and not _CALLS["helper"]:
                _CALLS["argvs"].append([argv] if isinstance(argv, str) else [str(x) for x in argv])
            _CALLS["helper"] += 1
            try:
                return real(*a, **k)
            finally:
                _CALLS["helper"] -= 1
        return w

    subprocess.run, subprocess.Popen = mk(REAL_RUN), mk(REAL_POPEN)
    subprocess.check_output, subprocess.call = mk(REAL_CHECK_OUTPUT), mk(REAL_CALL)
    _CALLS["on"] = True
    try:
        p = Pr("argv", {QROPE: BASE[QROPE] + NOTE}, inproc=True)
        intake(p)
        assemble(p, "clean")
        rc, res, out = score(p)
    finally:
        _CALLS["on"] = False
        subprocess.run, subprocess.Popen = REAL_RUN, REAL_POPEN
        subprocess.check_output, subprocess.call = REAL_CHECK_OUTPUT, REAL_CALL
    expect(rc == 0 and res.get("verdict") == "APPROVE", f"in-process clean rc={rc} {res.get('verdict')} {out[-300:]}")
    argvs = _CALLS["argvs"]

    def violations(lst: list) -> list:
        bad = []
        for a in lst:
            try:
                pr_review.check_argv(a)
            except pr_review.DisallowedArgv as e:
                bad.append(f"{a[:5]}: {e}")
        return bad

    exes = {Path(a[0]).stem.lower() for a in argvs}
    expect(len(argvs) >= 10 and {"git", "python"} <= exes, f"recorder saw too little: {len(argvs)} {exes}")
    # positive control: the same check must flag a gh write, a gh api call and a git push
    ctl = violations([["gh", "pr", "comment", "1"], ["gh", "api", "x"], ["git", "push"]])
    expect(len(ctl) == 3, f"control: check_argv missed a forbidden argv: {ctl}")
    bad = violations(argvs)
    expect(not bad, f"argv outside ALLOWED_ARGV ({len(bad)}): {bad[:5]}")
    print(f"no-gh-write ok argv={len(argvs)}", flush=True)


def main() -> int:
    try:
        s1_coupling()
        s2_clean()
        s3_dirty()
        s4_tamper()
        s5_parity_real()
        s6_argv_allowlist()
    finally:
        cleanup()
    print("SUITE pr_review_e2e OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
