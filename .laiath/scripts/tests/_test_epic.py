#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V06: epic.py in a temp repo. Plain script: `python .laiath/scripts/tests/_test_epic.py`.
Every subprocess is a single bounded call (no loops, no re-invocation)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
import capabilities  # noqa: E402

STUB = """import os, sys
with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
# STUB_EXIT_RUN: exit code of the epic final-check runs
sys.exit(int(os.environ["STUB_EXIT_RUN"]) if sys.argv[1:2] == ["run"] and "STUB_EXIT_RUN" in os.environ
         else int(os.environ.get("STUB_EXIT", "0")))
"""


def make_repo(tmp: Path) -> Path:
    root = tmp / "repo"
    (root / ".laiath" / "tasks").mkdir(parents=True)
    shutil.copytree(SCRIPTS_DIR, root / ".laiath" / "scripts",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    shutil.copy(REPO / ".laiath" / "acceptance-catalog.json", root / ".laiath" / "acceptance-catalog.json")
    shutil.copy(REPO / ".laiath" / "stage-io.json", root / ".laiath" / "stage-io.json")
    (root / "workloads").mkdir()  # linux-e2e pool rows (acceptance_catalog.pool_rows)
    shutil.copy(REPO / "workloads" / "tests_catalog.csv", root / "workloads" / "tests_catalog.csv")
    (root / "docs" / "architecture").mkdir(parents=True)
    shutil.copy(REPO / "docs" / "architecture" / "capability-graph.json",
                root / "docs" / "architecture" / "capability-graph.json")
    (root / ".laiath" / "scripts" / "validation_status.py").write_text(STUB, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


class Env:
    def __init__(self, root: Path, log: Path):
        self.root, self.log = root, log

    def epic(self, *args, exit_code=0):
        env = dict(os.environ, STUB_LOG=str(self.log), STUB_EXIT=str(exit_code))
        cp = subprocess.run([sys.executable, str(self.root / ".laiath" / "scripts" / "epic.py"), *args],
                            cwd=self.root, capture_output=True, text=True, env=env, timeout=120)
        return cp

    def task(self, *args):
        return subprocess.run([sys.executable, str(self.root / ".laiath" / "scripts" / "task.py"), *args],
                              cwd=self.root, capture_output=True, text=True, timeout=120)


PERF_SKIP_QUOTE = "Perf is not needed for the toy stages."


def build_scope(root: Path, parent: Path, model: str = "toy-model", perf_skip: bool = True) -> dict:
    graph = capabilities.load_graph()
    inc = ("ar_decode", "thinking", "tool_calling")
    rows = []
    for n in graph["nodes"]:
        cid = n["id"]
        if cid in inc:
            rows.append({"id": cid, "state": "include", "evidence": "gguf probe"})
        elif cid == "batched_decode":
            rows.append({"id": cid, "state": "deferred", "evidence": "engine", "stage": "S2"})
        elif cid == "radix_cache":
            rows.append({"id": cid, "state": "deferred", "evidence": "engine", "stage": "S3"})
        else:
            rows.append({"id": cid, "state": "n/a", "evidence": "model lacks it"})
    roadmap = [
        {"id": "S1", "title": "AR", "depends_on": [], "exit_criteria": ["ar passes"],
         "capabilities": list(inc)},
        {"id": "S2", "title": "Batched", "depends_on": ["S1"], "exit_criteria": ["batched passes"],
         "capabilities": ["batched_decode"]},
        {"id": "S3", "title": "Radix", "depends_on": ["S2"], "exit_criteria": ["radix passes"],
         "capabilities": ["radix_cache"]},
    ]
    if perf_skip:
        for r in rows:
            if r["state"] in ("include", "deferred"):
                r["perf_session"] = "skipped"
                r["perf_session_quote"] = PERF_SKIP_QUOTE
    scope = {"capabilities_subject": {"kind": "model", "id": model}, "capabilities": rows, "roadmap": roadmap}
    (parent / "scope").mkdir(parents=True)
    (parent / "scope" / "scope.json").write_text(json.dumps(scope), encoding="utf-8")
    return scope


def expect(cond, msg):
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)


def setup(tmp: Path, perf_skip: bool = True):
    root = make_repo(tmp)
    env = Env(root, tmp / "stub.log")
    cp = env.task("create", "Toy epic", "--slug", "toy-epic", "--assignee", "tester")
    expect(cp.returncode == 0, f"parent create: {cp.stderr}")
    parent_rel = cp.stdout.strip().splitlines()[-1]
    parent = root / parent_rel
    scope = build_scope(root, parent, perf_skip=perf_skip)
    if perf_skip:
        with open(parent / "prd.md", "a", encoding="utf-8") as f:
            f.write("\n" + PERF_SKIP_QUOTE + "\n")
    return env, root, parent, parent_rel, scope


def stage_dirs(root: Path, parent: Path):
    h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
    return {e["stage"]: root / ".laiath" / "tasks" / e["task"] for e in h["stages"]
            if e["task"] is not None and e.get("session", "quality") == "quality"}


def session_dirs(root: Path, parent: Path):
    h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
    return {(e["stage"], e["session"]): root / ".laiath" / "tasks" / e["task"]
            for e in h["stages"] if e["task"] is not None}


def test_confirm_and_create(env, root, parent, parent_rel):
    cp = env.epic("create", parent_rel)
    expect(cp.returncode == 1, f"create before confirm must exit 1, got {cp.returncode}")
    cp = env.epic("confirm", parent_rel, "--by", "user")
    expect(cp.returncode == 0, f"confirm: {cp.stderr}")
    h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
    expect("roadmap_confirmed" in h and h["roadmap_confirmed"]["by"] == "user", "roadmap_confirmed missing")
    cp = env.epic("create", parent_rel)
    expect(cp.returncode == 0, f"create after confirm: {cp.stderr}")
    print("epic confirm-roadmap ok")
    ptd = json.loads((parent / "task.json").read_text(encoding="utf-8"))
    dirs = stage_dirs(root, parent)
    expect(sorted(dirs) == ["S1", "S2", "S3"], f"stages {sorted(dirs)}")
    for sid, d in dirs.items():
        td = json.loads((d / "task.json").read_text(encoding="utf-8"))
        expect(td["parent"] == parent.name, f"{sid} parent {td['parent']}")
        expect(td["meta"]["stage_id"] == sid, f"{sid} meta.stage_id")
        expect(d.name in ptd["children"], f"{sid} not in parent children")
        expect((d / "prd.md").is_file(), f"{sid} prd.md")
    print("epic create-children ok")


def test_handoff_schema(env, root, parent, parent_rel):
    cp = env.epic("validate", parent_rel)
    expect(cp.returncode == 0, f"validate fresh handoff: {cp.stderr}")
    good = (parent / "handoff.json").read_text(encoding="utf-8")
    h = json.loads(good)
    del h["stages"][0]["known_limits"]
    (parent / "handoff.json").write_text(json.dumps(h), encoding="utf-8")
    cp = env.epic("validate", parent_rel)
    expect(cp.returncode == 1 and "known_limits" in cp.stderr, f"missing field must fail: {cp.stderr}")
    (parent / "handoff.json").write_text(good, encoding="utf-8")
    print("epic handoff-schema ok")


def test_arch_file_and_exit(env, root, parent, parent_rel):
    cp = env.epic("seed-caps", parent_rel)
    expect(cp.returncode == 0, f"seed-caps: {cp.stderr}")
    af = root / "docs" / "models" / "toy-model" / "capabilities.json"
    expect(af.is_file(), "arch file not written")
    import scope_validate
    data = json.loads(af.read_text(encoding="utf-8"))
    expect(scope_validate.capability_findings(data["capabilities"], data["platforms"], data["roadmap"],
                                              None, capabilities.load_graph()) == [],
           "capability_findings rejects the arch file")
    dirs = stage_dirs(root, parent)
    log = env.log

    # stage S1 exit: no stub call, next is S2
    cp = env.epic("stage-exit", str(dirs["S1"].relative_to(root).as_posix()), "--commit", "aaa111")
    expect(cp.returncode == 0, f"S1 exit: {cp.stderr}")
    expect(not log.exists(), "stub called for S1 exit")
    out1 = cp.stdout.strip().splitlines()
    expect(out1 and out1[0].startswith("next: session 2/3 S2 quality ") and "session-prompts.md" in out1[0],
           f"next pointer after S1: {cp.stdout!r}")
    expect(f"task.py start .laiath/tasks/{dirs['S2'].name}" in cp.stdout and "&& claude" not in cp.stdout,
           f"next prompt after S1: {cp.stdout!r}")
    # RT-6: a missing session-prompts.md is rewritten by stage-exit
    (parent / "session-prompts.md").unlink()
    # S2 exit with a row state change; stub passes for S1
    cp = env.epic("stage-exit", str(dirs["S2"].relative_to(root).as_posix()), "--commit", "bbb222",
                  "--row", "batched_decode=include")
    expect(cp.returncode == 0, f"S2 exit: {cp.stderr}")
    expect(not log.exists(), "stage-exit made a validation_status.py run call for S2")
    h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
    e2 = h["stages"][2]
    expect(e2["smoke_rerun"] == {"result": "skipped", "cases": []}, f"S2 smoke_rerun {e2['smoke_rerun']}")
    expect(e2["capability_rows_changed"] == [{"id": "batched_decode", "from": "deferred", "to": "include"}],
           f"rows changed {e2['capability_rows_changed']}")
    data = json.loads(af.read_text(encoding="utf-8"))
    st = {r["id"]: r["state"] for r in data["capabilities"]}
    expect(st["batched_decode"] == "include", "arch file row not updated")
    expect(scope_validate.capability_findings(data["capabilities"], data["platforms"], data["roadmap"],
                                              None, capabilities.load_graph()) == [],
           "arch file invalid after row update")
    print("epic arch-file ok")
    expect((parent / "session-prompts.md").is_file(), "stage-exit did not rewrite session-prompts.md")
    expect(f"task.py start .laiath/tasks/{dirs['S3'].name}" in cp.stdout and "&& claude" not in cp.stdout
           and "next: session " in cp.stdout, f"next after S2: {cp.stdout!r}")

    # S3 exit: no earlier-stage smoke re-run, exits 0, no run call, smoke_rerun skipped
    cp = env.epic("stage-exit", str(dirs["S3"].relative_to(root).as_posix()), "--commit", "ccc333")
    expect(cp.returncode == 0, f"S3 exit: {cp.stderr}")
    expect(not log.exists(), "stage-exit made a validation_status.py run call for S3")
    h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
    expect(h["stages"][4]["smoke_rerun"] == {"result": "skipped", "cases": []}, "S3 smoke_rerun not skipped")
    print("epic stage-exit no smoke re-run ok")
    expect(cp.stdout.strip() == "", f"all stages done must print nothing, got {cp.stdout!r}")
    print("epic next-command ok")
    cp = env.epic("validate", parent_rel)
    expect(cp.returncode == 0, f"final validate: {cp.stderr}")
    cp = env.epic("show", parent_rel)
    expect(cp.returncode == 0 and "S3" in cp.stdout, "show")


def test_feature_kind(env, root, parent, parent_rel):
    sp = parent / "scope" / "scope.json"
    s = json.loads(sp.read_text(encoding="utf-8"))
    s["capabilities_subject"] = {"kind": "feature", "id": "x"}
    sp.write_text(json.dumps(s), encoding="utf-8")
    cp = env.epic("seed-caps", parent_rel)
    expect(cp.returncode == 0 and "not supported" in cp.stdout, f"feature seed-caps: {cp.stdout}{cp.stderr}")


def test_supersede_and_drift(env, root, parent, parent_rel):
    """I-16: `create` refuses on a drifted analysis-summary.md and has a `--supersede` path after a scope change."""
    cp = env.epic("confirm", parent_rel, "--by", "user")
    expect(cp.returncode == 0, f"confirm: {cp.stderr}")
    cp = env.epic("summary", parent_rel)
    expect(cp.returncode == 0, f"summary: {cp.stderr}")
    sp = parent / "scope" / "scope.json"
    sp.write_text(sp.read_text(encoding="utf-8").replace("Batched", "Batched v2", 1), encoding="utf-8")
    cp = env.epic("create", parent_rel)
    expect(cp.returncode == 1 and "drifted" in cp.stderr and "epic.py summary" in cp.stderr,
           f"create on drift must exit 1 naming the command: {cp.returncode} {cp.stderr}")
    cp = env.epic("summary", parent_rel)
    expect(cp.returncode == 0, f"summary regenerate: {cp.stderr}")
    cp = env.epic("create", parent_rel)
    expect(cp.returncode == 0, f"first create: {cp.stderr}")
    cp = env.epic("create", parent_rel)
    expect(cp.returncode == 1 and "--supersede" in cp.stderr, f"second create must name --supersede: {cp.stderr}")
    cp = env.epic("create", parent_rel, "--supersede")
    expect(cp.returncode == 1 and "re-confirmed" in cp.stderr, f"supersede without re-confirm: {cp.stderr}")
    cp = env.epic("confirm", parent_rel, "--by", "user")
    expect(cp.returncode == 0, f"re-confirm: {cp.stderr}")
    old = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))["stages"]
    cp = env.epic("create", parent_rel, "--supersede")
    expect(cp.returncode == 0, f"supersede: {cp.stderr}")
    h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
    expect(len(h.get("superseded_stages") or []) == len(old) and
           all(e["status"] == "superseded" for e in h["superseded_stages"]), f"superseded entries: {h.get('superseded_stages')}")
    expect(h["stages"] and all(e["status"] == "pending" for e in h["stages"]), "new stages pending")
    print("epic supersede-drift ok")


def test_validate_plan_scope_roadmap(env, root, parent, parent_rel, scope):
    """No handoff, scope roadmap: the plan sessions are the roadmap prefix (`--max-sessions`), the rest `not_done`."""
    import epic_tests
    scope_path = parent / "scope" / "scope.json"
    typed = dict(scope, task_type="model-enable")
    scope_path.write_text(json.dumps(typed), encoding="utf-8")

    def sess(k, stage, caps):
        return {"k": k, "stage": stage, "session": "quality", "title": f"t{k}", "goal": "g", "acceptance": ["a"],
                "out_of_scope": [], "caps": caps, "tests": {"tiers": ["tier0", "tier1"], "run": [], "defer": []}}

    def make_plan(sessions, not_done):
        p = {"schema": epic_tests.PLAN_SCHEMA, "epic": "toy", "title": "Toy", "task_type": "ME", "items": [],
             "sessions": sessions, "not_done": not_done}
        for m in epic_tests.mandatory_set(p, "ME", typed):
            first = next((s for s in sessions if epic_tests._label(s) == m["first"]), sessions[0])
            first["tests"]["run"].append(m["item"])
        (parent / "epic-plan.json").write_text(json.dumps(p), encoding="utf-8")

    s1 = sess(1, "S1", ["ar_decode", "thinking", "tool_calling"])
    s2 = sess(2, "S2", ["batched_decode"])
    make_plan([s1, s2], ["S3/quality"])
    cp = env.epic("validate-plan", parent_rel, "--enrich", "--max-sessions", "2")
    expect(cp.returncode == 0, f"roadmap plan: {cp.stdout}{cp.stderr}")
    # hand-made split (one merged session) is not the roadmap
    make_plan([sess(1, "S1", ["ar_decode", "thinking", "tool_calling", "batched_decode"])], [])
    cp = env.epic("validate-plan", parent_rel, "--enrich", "--max-sessions", "2")
    expect(cp.returncode == 1 and "roadmap-mismatch" in cp.stdout, f"hand-made split: {cp.stdout}{cp.stderr}")
    # a roadmap epic typed as a light task is a finding
    make_plan([s1, s2], ["S3/quality"])
    scope_path.write_text(json.dumps(dict(scope, task_type="general")), encoding="utf-8")
    cp = env.epic("validate-plan", parent_rel, "--enrich", "--max-sessions", "2")
    expect(cp.returncode == 1 and "plan-type" in cp.stdout, f"light type: {cp.stdout}{cp.stderr}")
    print("epic validate-plan scope-roadmap ok")


def main():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, parent_rel, _ = setup(Path(t))
        test_confirm_and_create(env, root, parent, parent_rel)
        test_handoff_schema(env, root, parent, parent_rel)
        test_arch_file_and_exit(env, root, parent, parent_rel)
        test_feature_kind(env, root, parent, parent_rel)
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, parent_rel, _ = setup(Path(t))
        test_supersede_and_drift(env, root, parent, parent_rel)
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, parent_rel, scope = setup(Path(t))
        test_validate_plan_scope_roadmap(env, root, parent, parent_rel, scope)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
