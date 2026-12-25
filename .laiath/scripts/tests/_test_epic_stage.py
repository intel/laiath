#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V14 (stage-exit side): epic.py serial stage exit, base commit, row drift, parent-no-testset.
Plain script: `python .laiath/scripts/tests/_test_epic_stage.py`.
Every subprocess is a single bounded call (no loops, no re-invocation, fixed call count per scenario)."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "tests"))
import epic  # noqa: E402
from _test_epic import Env, build_scope, expect, make_repo, session_dirs, setup, stage_dirs  # noqa: E402

HOOK = REPO / ".claude" / "hooks" / "session-start.py"
# WP-HARNESS-STAB-2: the round scenarios below record ONE run per side; one run counts as a trusted side for them.
# The trust gate itself is tested with the default 3 in test_perf_trust_gate / test_perf_trust_parse.
os.environ.setdefault("LAIATH_PERF_TRUST_MIN_RUNS", "1")


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def wj(p: Path, d):
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")


def git(root: Path, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root,
                          capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def commit(root: Path, msg="c"):
    git(root, "commit", "--allow-empty", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD")


def rel(root, d):
    return d.relative_to(root).as_posix()


def base_of(d: Path):
    return (rj(d / "task.json").get("meta") or {}).get("base_commit")


def exit_(env, root, d, commit_arg, *extra, exit_code=0):
    return env.epic("stage-exit", rel(root, d), "--commit", commit_arg, *extra, exit_code=exit_code)


def new_epic(tmp: Path, preset_base=None, mutate_scope=None, perf_skip=True):
    env, root, parent, parent_rel, scope = setup(tmp, perf_skip)
    if preset_base:
        td = rj(parent / "task.json")
        td.setdefault("meta", {})["base_commit"] = preset_base
        wj(parent / "task.json", td)
    if mutate_scope:
        sp = parent / "scope" / "scope.json"
        s = rj(sp)
        mutate_scope(s)
        wj(sp, s)
    expect(env.epic("confirm", parent_rel, "--by", "user").returncode == 0, "confirm")
    return env, root, parent, parent_rel


def create(env, parent_rel):
    cp = env.epic("create", parent_rel)
    expect(cp.returncode == 0, f"create: {cp.stderr}")
    return cp


def test_no_inherit():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        def pointed(out, name):
            lines = out.splitlines()
            return (len(lines) == 6 and lines[0].startswith("next: session ") and "session-prompts.md" in lines[0]
                    and "&& claude" not in out and f"epic.py context .laiath/tasks/{name}`." in lines[2]
                    and f"task.py start .laiath/tasks/{name}`." in lines[3])
        errs = []
        (d["S1"] / "validation-testset.yaml").write_text("schema: validation-testset/v2\n", encoding="utf-8")
        r1 = exit_(env, root, d["S1"], "c1")
        r2 = exit_(env, root, d["S2"], "c2")
        r3 = exit_(env, root, d["S3"], "c3")
        errs = [r1.stderr, r2.stderr, r3.stderr]
        expect(all(r.returncode == 0 for r in (r1, r2, r3)), f"exits {[r.returncode for r in (r1, r2, r3)]}")
        expect(pointed(r1.stdout, d["S2"].name), f"S1 stdout {r1.stdout!r}")
        expect(pointed(r2.stdout, d["S3"].name), f"S2 stdout {r2.stdout!r}")
        expect(r3.stdout == "", f"S3 stdout {r3.stdout!r}")
        expect(not any(l.startswith("epic-start") or "epic-start" in l for e in errs for l in e.splitlines()),
               f"epic-start line on stderr {errs}")
        expect("dropped legacy" not in "".join(errs), "legacy line on a clean run")
        cp = env.epic("stage-exit", rel(root, d["S1"]), "--commit", "c1", "--baseline", "p1")
        expect(cp.returncode == 2, f"--baseline must exit 2, got {cp.returncode}")
        h = rj(parent / "handoff.json")
        expect(all("baselines" not in e["inherits"] for e in h["stages"]), "entry holds inherits.baselines")
        expect(env.epic("validate", prel).returncode == 0, "validate on clean handoff")
        h["stages"][4]["inherits"]["baselines"] = ["p1"]
        wj(parent / "handoff.json", h)
        cp = env.epic("validate", prel)
        expect(cp.returncode == 0, f"validate with legacy baselines key: {cp.stderr}")
        cp = exit_(env, root, d["S3"], "c3")
        expect(cp.returncode == 0, f"legacy re-exit {cp.stderr}")
        expect("dropped legacy inherits.baselines" in cp.stderr, f"legacy line missing: {cp.stderr!r}")
        expect("baselines" not in rj(parent / "handoff.json")["stages"][4]["inherits"], "legacy key not dropped")
        # HG-123: a failing earlier smoke testset no longer blocks the last stage's exit (no re-run)
        cp = exit_(env, root, d["S3"], "c3", exit_code=1)
        expect(cp.returncode == 0, f"last-stage exit must not re-run earlier smoke, got {cp.returncode} {cp.stderr}")
        expect(rj(parent / "handoff.json")["stages"][4]["smoke_rerun"] == {"result": "skipped", "cases": []},
               "last-stage smoke_rerun not skipped")
        print("epic no-inherit ok")


def test_base_commit():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        expect(base_of(parent) is None, "real task.py create must leave parent meta.base_commit absent")
        h0 = commit(root)
        create(env, prel)
        d = stage_dirs(root, parent)
        expect(base_of(parent) == h0, f"parent base {base_of(parent)} != {h0}")
        expect(base_of(d["S1"]) == h0, f"S1 base {base_of(d['S1'])}")
        expect(base_of(d["S2"]) is None and base_of(d["S3"]) is None, "S2/S3 base present after create")
        commit(root, "extra")
        expect(base_of(d["S1"]) == h0, "S1 moved after extra commit")
        expect(f"base_commit: {h0}" in epic.render_stage_context(d["S1"]), "S1 render (1)")
        expect(f"base_commit: {h0}" in epic.render_stage_context(d["S1"]), "S1 render (2)")
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "S1 exit")
        expect(base_of(d["S1"]) == h0, "S1 changed by its own exit")
        expect(base_of(d["S2"]) == "c1", f"S2 base {base_of(d['S2'])}")
        expect(base_of(d["S3"]) is None, "S3 base before S2 exit")
        expect("base_commit: c1" in epic.render_stage_context(d["S2"]), "S2 render")
        expect(exit_(env, root, d["S2"], "c2").returncode == 0, "S2 exit")
        expect(base_of(d["S3"]) == "c2", f"S3 base {base_of(d['S3'])}")
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), preset_base="b0")
        commit(root)
        create(env, prel)
        d = stage_dirs(root, parent)
        expect(base_of(parent) == "b0" and base_of(d["S1"]) == "b0", "preset parent base overwritten")
    print("epic base-commit ok")


def test_exit_order():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        # (a)
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "S1 exit")
        expect(base_of(d["S2"]) == "c1", "S2 == c1")
        expect(exit_(env, root, d["S1"], "c1b").returncode == 0, "S1 re-exit")
        expect(base_of(d["S2"]) == "c1b", f"(a) S2 {base_of(d['S2'])}")
        # (b)
        td = rj(d["S2"] / "task.json")
        td["status"] = "in_progress"
        wj(d["S2"] / "task.json", td)
        expect(exit_(env, root, d["S1"], "c1c").returncode == 0, "S1 re-exit 2")
        expect(base_of(d["S2"]) == "c1b" and base_of(d["S3"]) is None, "(b) base written into a started child")
        # (d)
        snap = {p: p.read_bytes() for p in [parent / "handoff.json", *(x / "task.json" for x in d.values())]}
        for bad in ("", "   "):
            cp = exit_(env, root, d["S2"], bad)
            expect(cp.returncode == 1, f"(d) empty commit {bad!r} exit {cp.returncode}")
        expect(all(p.read_bytes() == b for p, b in snap.items()), "(d) empty commit changed a file")
        td["status"] = "planning"
        wj(d["S2"] / "task.json", td)
        cp = exit_(env, root, d["S2"], "zzz-unresolvable")
        expect(cp.returncode == 0, f"(d) unresolvable sha exit {cp.returncode}: {cp.stderr}")
        notes = [ln for ln in cp.stderr.strip().splitlines() if "finish page not rendered" not in ln and "stage-exit: PR:" not in ln]
        expect(len(notes) == 1 and "zzz-unresolvable" in notes[0], f"(d) stderr {cp.stderr!r}")
    # (c)
    def s3_on_s1(s):
        for st in s["roadmap"]:
            if st["id"] == "S3":
                st["depends_on"] = ["S1"]
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), mutate_scope=s3_on_s1)
        create(env, prel)
        d = stage_dirs(root, parent)
        cp = exit_(env, root, d["S3"], "c3", exit_code=0)
        expect(cp.returncode == 0 and "out of order" in cp.stderr, f"(c) S3 before S2 is a warning, not a refusal: {cp.stderr}")
    # (e)
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        (d["S1"] / "validation-testset.yaml").write_text("schema: validation-testset/v2\n", encoding="utf-8")
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "(e) S1 exit")
        # HG-123: S1 holds a failing smoke testset, yet S2 exit re-runs nothing, records skipped and sets the S3 base
        cp = exit_(env, root, d["S2"], "c2")
        expect(cp.returncode == 0, f"(e) exit {cp.stderr}")
        expect(rj(parent / "handoff.json")["stages"][2]["smoke_rerun"] == {"result": "skipped", "cases": []}, "(e) smoke_rerun")
        expect(base_of(d["S3"]) == "c2", f"(e) S3 base {base_of(d['S3'])}")
    print("epic exit-order ok")


def test_base_render():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), preset_base="b0")
        create(env, prel)
        d = stage_dirs(root, parent)
        expect("base_commit: b0" in epic.render_stage_context(d["S1"]), "S1 block lacks b0")
        out = epic.render_stage_context(d["S2"])
        expect("Stage S2 of epic" in out and "base_commit" not in out, "S2 without base shows a line")
        for bad in ("", 5):
            td = rj(d["S2"] / "task.json")
            td["meta"]["base_commit"] = bad
            wj(d["S2"] / "task.json", td)
            out = epic.render_stage_context(d["S2"])
            expect("Stage S2 of epic" in out and "base_commit" not in out and "Stage prd:" in out,
                   f"bad base {bad!r} blanked or leaked: {out[:200]!r}")
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "S1 exit")
        # one subprocess run of the real session-start hook for S2
        (root / ".laiath" / ".current-task").write_text(rel(root, d["S2"]) if False else d["S2"].name,
                                                         encoding="utf-8")
        henv = dict(os.environ, CLAUDE_PROJECT_DIR=str(root), PYTHONIOENCODING="utf-8")
        henv.pop("CLAUDE_NON_INTERACTIVE", None)
        henv.pop("OPENCODE_NON_INTERACTIVE", None)
        r = subprocess.run([sys.executable, str(HOOK)], input='{"source":"resume"}', capture_output=True,
                           text=True, encoding="utf-8", timeout=60, env=henv)
        expect(r.returncode == 0, f"hook exit {r.returncode}: {r.stderr[-300:]}")
        ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
        expect("base_commit: c1" in ctx, "hook output lacks base_commit: c1")
        # validate: inherits lacking smoke_cases / testset
        h = rj(parent / "handoff.json")
        good = json.dumps(h)
        for k in ("smoke_cases", "testset"):
            hh = json.loads(good)
            del hh["stages"][0]["inherits"][k]
            wj(parent / "handoff.json", hh)
            cp = env.epic("validate", prel)
            expect(cp.returncode == 1 and k in cp.stderr, f"validate without inherits.{k}: {cp.returncode} {cp.stderr}")
        wj(parent / "handoff.json", json.loads(good))
        cp = env.epic("stage-exit", "--help")
        expect(cp.returncode == 0 and "baseline" not in cp.stdout.lower(), "stage-exit --help names baseline")
    # create with git unusable
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        nowhere = Path(t) / "nowhere"
        nowhere.mkdir()
        cenv = dict(os.environ, GIT_DIR=str(nowhere), STUB_LOG=str(Path(t) / "x.log"))
        cp = subprocess.run([sys.executable, str(root / ".laiath" / "scripts" / "epic.py"), "create", prel],
                            cwd=root, capture_output=True, text=True, env=cenv, timeout=120)
        expect(cp.returncode == 0, f"create with broken git exit {cp.returncode}: {cp.stderr}")
        expect(cp.stderr.strip() != "" and "meta.base_commit" in cp.stderr, f"no stderr note: {cp.stderr!r}")
        d = stage_dirs(root, parent)
        expect(base_of(parent) is None and base_of(d["S1"]) is None, "base written despite git failure")
    print("epic base-render ok")


def test_child_rows():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        cs = d["S2"] / "scope" / "scope.json"
        cs.parent.mkdir(parents=True, exist_ok=True)

        def comp(n):
            return {"id": f"C{n}", "name": "batched", "decision": "include"}

        def run(child):
            wj(cs, child)
            return env.epic("validate", prel)

        cp = run({"schema": "laiath.scope/v2", "components": [comp(1)]})
        expect(cp.returncode == 0, f"projected child must validate: {cp.stderr}")
        rows = lambda st, cid="batched_decode": [{"id": cid, "state": st, "evidence": "x"}]  # noqa: E731
        cp = run({"components": [comp(1)], "capabilities": rows("deferred")})
        expect(cp.returncode == 0, f"matching row copy must validate: {cp.stderr}")
        for name, child in (
                ("state", {"components": [comp(1)], "capabilities": rows("include")}),
                ("id set", {"components": [comp(1)], "capabilities": rows("deferred", "radix_cache")}),
                ("count", {"components": [comp(1), comp(2)]}),
                ("decision", {"components": [{"id": "C1", "name": "b", "decision": "exclude"}]})):
            cp = run(child)
            expect(cp.returncode == 1 and "stage-row-drift" in cp.stderr, f"{name} must fail: {cp.returncode} {cp.stderr}")
        cs.unlink()
        expect(env.epic("validate", prel).returncode == 0, "absent child scope must validate")
        print("epic child-rows ok")


def test_parent_no_testset():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "repo"
        (root / ".laiath" / "tasks").mkdir(parents=True)
        shutil.copytree(SCRIPTS_DIR, root / ".laiath" / "scripts", ignore=shutil.ignore_patterns("tests", "__pycache__"))
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, timeout=60)
        parent = root / ".laiath" / "tasks" / "10-01-fix-epic"
        (parent / "scope").mkdir(parents=True)
        wj(parent / "task.json", {"title": "epic", "status": "planning", "meta": {}})
        wj(parent / "scope" / "scope.json", {"roadmap": [
            {"id": "S1", "title": "one", "depends_on": [], "exit_criteria": ["x"], "capabilities": ["ar_decode"]},
            {"id": "S2", "title": "two", "depends_on": ["S1"], "exit_criteria": ["y"], "capabilities": ["radix_cache"]}]})
        (parent / "plan.md").write_text("\n\n".join(f"## {h}\ntext" for h in (
            "Roadmap", "Shared decisions", "Baseline inheritance", "Platform data", "Stage exit rule")) + "\n",
            encoding="utf-8")
        wj(parent / "handoff.json", {"schema": epic.HANDOFF_SCHEMA, "epic": parent.name, "stages": []})
        vs = root / ".laiath" / "scripts" / "validation_status.py"
        rel_p = ".laiath/tasks/" + parent.name
        codes = []
        for args in (["lint", rel_p], ["redteam", rel_p, "--verify", "--only", "plan"]):
            cp = subprocess.run([sys.executable, str(vs), *args], cwd=root, capture_output=True, text=True, timeout=120)
            codes.append(cp.returncode)
            print(f"[parent-no-testset] {' '.join(args)} -> exit {cp.returncode}: {(cp.stdout + cp.stderr).strip()[-300:]}")
            expect(cp.returncode == 0, f"real validation_status.py {' '.join(args)} exit {cp.returncode}: "
                                       f"{(cp.stdout + cp.stderr)[-600:]}")
        print(f"epic parent-no-testset ok (lint exit {codes[0]}, redteam exit {codes[1]})")


def _skip_s2(s):
    for r in s["capabilities"]:
        if r["id"] == "batched_decode":
            r["perf_session"] = "skipped"
            r["perf_session_quote"] = "no perf needed for batched"


def test_sessions_create():
    """U-WP30a-1 and U-WP30a-2."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), mutate_scope=_skip_s2, perf_skip=False)
        commit(root)
        create(env, prel)
        h = rj(parent / "handoff.json")
        expect(h["schema"] == "laiath.epic-handoff/v2", f"schema {h['schema']}")
        keys = [(e["stage"], e["session"]) for e in h["stages"]]
        expect(keys == [("S1", "quality"), ("S1", "perf"), ("S2", "quality"), ("S2", "perf"),
                        ("S3", "quality"), ("S3", "perf")], f"entries {keys}")
        expect(sum(1 for e in h["stages"] if e["task"]) == 5, "5 children")
        sk = h["stages"][3]
        expect(sk["task"] is None and sk["status"] == "pending" and sk["commit"] is None
               and "batched_decode" in sk["skip"]["flags"] and sk["skip"]["reason"], f"skip entry {sk}")
        sd = {(e["stage"], e["session"]): root / ".laiath" / "tasks" / e["task"] for e in h["stages"] if e["task"]}
        for (sid, ses), d in sd.items():
            meta = rj(d / "task.json")["meta"]
            expect(meta["session"] == ses and meta["stage_id"] == sid, f"meta {meta}")
            expect((ses == "quality" and sid == "S1") == bool(meta.get("base_commit")), f"base on {sid}/{ses}")
        q = (sd[("S1", "quality")] / "prd.md").read_text(encoding="utf-8")
        p = (sd[("S1", "perf")] / "prd.md").read_text(encoding="utf-8")
        q2 = (sd[("S2", "quality")] / "prd.md").read_text(encoding="utf-8")
        for hd in ("## Capabilities", "## Enable", "## Acceptance (quality)", "## Exit criteria", "Session: quality"):
            expect(hd in q, f"quality prd lacks {hd}")
        expect("decode_min_tok_s" not in q and "of roofline" not in q, "quality prd carries perf")
        expect("perf skipped (batched_decode=skipped)" in q2, "quality prd of skipped stage lacks skip line")
        for hd in ("## Capabilities", "## Quality handoff", "## Acceptance (perf)", "Session: perf",
                   "may waive it (`epic.py waive`)", "PERF_RATIO roofline.<id>", "## Perf optimization offer",
                   "epic.py perf-followup", "perf.followup", "--run-result", "--accept-regression",
                   "the quality child", "runs no", "--at-base",
                   "first perf measurement before the first optimization round", "PROFILE-TARGET", "next round",
                   "(next)", "the quality child is not re-run"):
            expect(hd in p, f"perf prd lacks {hd}")
        expect("Perf optimization offer" not in q, "quality prd carries the perf offer")
        for nd in ("runs no", "--at-base", "first perf measurement", "PROFILE-TARGET", "next round",
                   "the quality child is not re-run", "--run-result", "perf.followup"):
            expect(nd not in q, f"quality prd carries {nd}")
        expect("## Enable" not in p, "perf prd has Enable")
        expect("stage-exit <this task> --commit <sha>`" in p, "perf exit command")
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        commit(root)
        create(env, prel)
        h = rj(parent / "handoff.json")
        expect(len(h["stages"]) == 6 and sum(1 for e in h["stages"] if e["task"]) == 3, "perf_skip=True: 3+3")
        expect(all(e["skip"] for e in h["stages"] if e["session"] == "perf"), "skip blocks")
        expect(rj(root / ".laiath" / "tasks" / h["stages"][0]["task"] / "task.json")["meta"]["base_commit"], "base")


def _v2(*entries):
    return {"schema": epic.HANDOFF_SCHEMA, "epic": "e", "stages": list(entries)}


def _ent(stage, session, status="pending", task="t", skip=None, **kw):
    e = {"stage": stage, "session": session, "task": task, "status": status, "commit": None, "finished": None,
         "capability_rows_changed": [], "known_limits": [], "inherits": {"testset": None, "smoke_cases": []},
         "smoke_rerun": {"result": "skipped", "cases": []}}
    if skip is not None:
        e["skip"] = skip
    e.update(kw)
    return e


def test_handoff_v2_findings():
    """U-WP30a-3."""
    scope = {"capabilities": [{"id": "ar_decode", "state": "include", "evidence": "x"},
                              {"id": "thinking", "state": "include", "evidence": "x", "perf_session": "skipped"}],
             "roadmap": [{"id": "S1", "capabilities": ["ar_decode"]}, {"id": "S2", "capabilities": ["thinking"]}]}
    skip = {"reason": "thinking=skipped", "flags": {"thinking": "skipped"}}
    ok = _v2(_ent("S1", "quality"), _ent("S1", "perf"), _ent("S2", "quality"), _ent("S2", "perf", task=None, skip=skip))
    expect(epic.handoff_findings(ok, scope) == [], f"fresh v2: {epic.handoff_findings(ok, scope)}")
    expect(epic.handoff_findings(ok) == [], "fresh v2 no scope")

    def done(**k):
        return dict(status="completed", commit="c", finished="t", **k)

    bad = _v2(_ent("S1", "quality"), _ent("S1", "perf"), _ent("S2", "quality", **done()),
              _ent("S2", "perf", task=None, skip=skip))
    expect(any("out-of-order" in f for f in epic.handoff_findings(bad)), "out-of-order")
    drift = _v2(_ent("S1", "quality"), _ent("S1", "perf", task=None, skip=skip),
                _ent("S2", "quality"), _ent("S2", "perf", task=None, skip=skip))
    expect(any("perf-skip-drift S1" in f for f in epic.handoff_findings(drift, scope)), "drift with scope")
    expect(not any("drift" in f for f in epic.handoff_findings(drift)), "no drift finding without scope")
    short = _v2(_ent("S1", "quality"), _ent("S2", "quality"))
    expect(any("pair incomplete" in f for f in epic.handoff_findings(short, scope)), "pair incomplete")
    miss = _v2(_ent("S1", "quality", **done()), _ent("S1", "perf", **done(perf={"met": False, "waiver": None})))
    expect(any("perf shortfall" in f for f in epic.handoff_findings(miss)), "missing shortfall line")
    miss["stages"][1]["known_limits"] = ["perf shortfall decode 1 vs min 2 (50.0% of bound)"]
    expect(epic.handoff_findings(miss) == [], f"with shortfall line {epic.handoff_findings(miss)}")
    miss["stages"][1]["perf"]["waiver"] = {"by": "user", "at": "", "user_quote": "ok"}
    expect(any("waiver" in f for f in epic.handoff_findings(miss)), "bad waiver")
    sk_bad = _v2(_ent("S1", "quality", status="skipped"), _ent("S1", "perf"))
    expect(any("skipped status" in f for f in epic.handoff_findings(sk_bad)), "skipped on entry with task")
    nulltask = _v2(_ent("S1", "quality", task=None), _ent("S1", "perf"))
    expect(any("null only" in f for f in epic.handoff_findings(nulltask)), "null task without skip")
    dup = _v2(_ent("S1", "quality"), _ent("S1", "quality"))
    expect(any("duplicate" in f for f in epic.handoff_findings(dup)), "duplicate pair")
    v1e = {k: v for k, v in _ent("S1", "quality").items() if k != "session"}
    v1 = {"schema": "laiath.epic-handoff/v1", "epic": "e", "stages": [v1e]}
    expect(epic.handoff_findings(v1) == [], "v1 valid")
    v1["stages"][0]["session"] = "quality"
    expect(any("session" in f for f in epic.handoff_findings(v1)), "v1 with session rejected")
    print("epic handoff v2 findings ok")


def _ns(h, roadmap=()):
    e = epic.next_stage(h, list(roadmap))
    return None if e is None else (e["stage"], e["session"])


def test_next_stage_v2():
    """U-WP30c-1."""
    sk = {"reason": "r", "flags": {}}
    q1, p1 = ("S1", "quality"), ("S1", "perf")

    def h(s1q, s1p, s2q, s2p="pending", skip2=False):
        e = [_ent("S1", "quality", s1q, "a"), _ent("S1", "perf", s1p, "b"),
             _ent("S2", "quality", s2q, "c"),
             _ent("S2", "perf", s2p, None, skip=sk) if skip2 else _ent("S2", "perf", s2p, "d"),
             _ent("S3", "quality", "pending", "e"), _ent("S3", "perf", "pending", None, skip=sk)]
        return _v2(*e)
    expect(_ns(h("pending", "pending", "pending")) == q1, "fresh")
    expect(_ns(h("completed", "pending", "pending")) == p1, "S1 perf next")
    expect(_ns(h("completed", "completed", "pending")) == ("S2", "quality"), "S2 quality next")
    expect(_ns(h("completed", "completed", "completed", "skipped", True)) == ("S3", "quality"), "S3 after skipped")
    expect(_ns(h("completed", "completed", "pending", "pending", True)) == ("S2", "quality"), "skip never next")
    expect(_ns(h("completed", "completed", "completed", "pending", True)) == ("S3", "quality"),
           "pending skip entry of a finished quality is passed over")
    expect(_ns(h("pending", "completed", "pending")) == q1, "never skips ahead")
    hv1 = {"schema": epic.HANDOFF_SCHEMA_V1, "epic": "e",
           "stages": [{"stage": "S1", "task": "a", "status": "pending"},
                      {"stage": "S2", "task": "b", "status": "pending"}]}
    rm = [{"id": "S1", "depends_on": []}, {"id": "S2", "depends_on": ["S1"]}]
    expect(epic.next_stage(hv1, rm)["stage"] == "S1", "v1 S1")
    hv1["stages"][0]["status"] = "completed"
    expect(epic.next_stage(hv1, rm)["stage"] == "S2", "v1 S2")
    nc = epic.next_command(_v2(_ent("S1", "quality", "pending", "b")), [], "par")
    expect(nc.startswith("next: session 1/1 S1 quality") and ".laiath/tasks/par/session-prompts.md" in nc
           and "continue in this conversation via epic.py context + task.py start" in nc
           and "\n" not in nc and "&& claude" not in nc, f"next_command pointer {nc!r}")
    print("epic next_stage v2 ok")


def test_render_v2_sessions():
    """U-WP30c-2."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), perf_skip=False)
        create(env, prel)
        sd = session_dirs(root, parent)
        h = rj(parent / "handoff.json")
        for e in h["stages"]:
            e["commit"] = "c-" + e["stage"] + e["session"]
        wj(parent / "handoff.json", h)

        def ents(ctx):
            seg = ctx.split("Earlier stage handoff:")[1].split("Stage prd:")[0]
            return seg
        seg = ents(epic.render_stage_context(sd[("S1", "perf")]))
        expect("c-S1quality" in seg and "S1perf" not in seg and "S2" not in seg, "perf child: own quality only")
        seg = ents(epic.render_stage_context(sd[("S2", "quality")]))
        expect("c-S1quality" in seg and "c-S1perf" in seg and "S2" not in seg, "S2 quality: S1 two entries")
        seg = ents(epic.render_stage_context(sd[("S1", "quality")]))
        expect("(none)" in seg, "S1 quality: no earlier entries")
    print("epic render v2 sessions ok")


TARGETS_30B = """profile_sha: sha30b
pct: 60
metrics:
  - id: decode
    cap: ar_decode
    unit: tok/s
    higher_is_better: true
    bound: 30
    min: 18
    ctx: 4096
    source: fixture
"""
LAT_30B = """  - id: latency
    cap: ar_decode
    unit: ms
    higher_is_better: false
    bound: 30
    min: 50
    source: fixture
"""


def _runs(child, commit, rows, outcome="PASS", sync=None, ts="2026-01-01T00:00:00+00:00", log=None):
    """validation-runs.jsonl with ONE perf-case record at `commit` (the file is replaced): the I12 round window source."""
    r = {"case": "P01", "outcome": outcome, "writer": "run", "machine": "gpu", "commit": commit, "remote_commit": commit,
         "timestamp": ts, "artifact": f"runs/{log or 'P01-' + str(commit)}.log",
         "perf": [{"metric": f"roofline.{k}", "value": v, "base": b, "ratio": v / b} for k, (v, b) in rows.items()]}
    if sync:
        r["sync_commit"] = sync
    (child / "validation-runs.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")


def _rec(child, rows, state="fresh", outcome="PASS", last_commit=None, head_commit=None, gate_clear=True):
    """validation-status.json with one perf case P01 carrying PERF_RATIO rows {metric_id: (value, base)}.
    last_commit / head_commit (optional) add the case record commit and the status `head_commit`."""
    perf = [{"metric": f"roofline.{k}", "value": v, "base": b, "ratio": v / b} for k, (v, b) in rows.items()]
    case = {"id": "P01", "state": state, "last_outcome": outcome, "last_run_at": "2026-01-01T00:00:00+00:00",
            "perf": perf}
    if last_commit is not None:
        case["last_commit"] = last_commit
    st = {"summary": {"gate_clear": gate_clear}, "taxonomy": {"unclassified": {"x": [case]}}}
    if head_commit is not None:
        st["head_commit"] = head_commit
    wj(child / "validation-status.json", st)
    if last_commit is not None:
        _runs(child, last_commit, rows, outcome=outcome)


def _perf_ready(p1):
    wj(p1 / "platform-derived.json", {"profile_sha": "sha30b", "pct": 60,
       "points": [{"ctx": 4096, "decode_bound_tok_s": 30.0, "prefill_bound_tok_s": 900.0}]})
    (p1 / "perf-targets.yaml").write_text(TARGETS_30B, encoding="utf-8")


def test_perf_session_exit():
    """U-WP30b-1, U-WP30b-2, U-WP30b-3."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), perf_skip=False)
        create(env, prel)
        sd = session_dirs(root, parent)
        q1, p1, q2 = sd[("S1", "quality")], sd[("S1", "perf")], sd[("S2", "quality")]

        def ent(sid, ses):
            return next(e for e in rj(parent / "handoff.json")["stages"] if (e["stage"], e["session"]) == (sid, ses))

        cp = exit_(env, root, p1, "c1p")
        expect(cp.returncode == 1 and "strict sequence" in cp.stderr, f"perf before quality: {cp.returncode} {cp.stderr}")
        wj(q1 / "validation-status.json", {"summary": {"gate_clear": True, "total_cases": 4}})
        expect(exit_(env, root, q1, "c1").returncode == 0, "S1 quality exit")
        q = ent("S1", "quality")["quality"]
        expect(q["summary"] == {"gate_clear": True, "total_cases": 4} and "testset" in q, f"quality {q}")
        expect(base_of(p1) == "c1", f"perf base {base_of(p1)}")
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1, f"perf exit without targets: {cp.returncode}")
        _perf_ready(p1)
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1 and "no recorded measurement for decode" in cp.stderr, f"no status file: {cp.stderr}")
        _rec(p1, {"decode": (20, 30)}, outcome="FAIL")
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1 and "invalid measurement" in cp.stderr, f"FAIL entry: {cp.stderr}")
        _rec(p1, {"decode": (20, 31)})
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1 and "bound differs" in cp.stderr, f"base 31: {cp.stderr}")
        expect(ent("S1", "perf")["status"] == "pending" and base_of(q2) is None, "refusals wrote state")
        for val, met in ((20, True), (18, True)):
            _rec(p1, {"decode": (val, 30)})
            cp = exit_(env, root, p1, "c2")
            expect(cp.returncode == 0 and ent("S1", "perf")["perf"]["met"] is met, f"measured {val}: {cp.stderr}")
        e = ent("S1", "perf")
        expect(e["perf"]["evidence"][0]["case"] == "P01" and e["perf"]["waiver"] is None
               and not any(x.startswith("perf shortfall") for x in e["known_limits"]), f"met entry {e}")
        cp = env.epic("waive", rel(root, p1), "--quote", "ok")
        expect(cp.returncode == 1, f"waive on met entry: {cp.returncode}")
        _rec(p1, {"decode": (12, 30)})
        cp = exit_(env, root, p1, "c2")
        e = ent("S1", "perf")
        expect(cp.returncode == 0 and e["perf"]["met"] is False and e["perf"]["metrics"][0]["pct"] == 40.0, f"miss {cp.stderr}")
        expect("perf shortfall decode 12 vs min 18 (40.0% of bound)" in cp.stdout and "waive" in cp.stdout,
               f"stdout {cp.stdout!r}")
        cp = exit_(env, root, p1, "c2")
        expect(sum(x.startswith("perf shortfall") for x in ent("S1", "perf")["known_limits"]) == 1,
               "shortfall line duplicated")
        expect(base_of(q2) == "c2", f"S2 quality base {base_of(q2)}")
        expect(env.epic("validate", prel).returncode == 0, "validate with a shortfall entry")
        cp = env.epic("waive", rel(root, p1))
        expect(cp.returncode == 1, f"waive without quote must exit 1, got {cp.returncode}")
        cp = env.epic("waive", rel(root, p1), "--quote", "ship it with the shortfall")
        w = ent("S1", "perf")["perf"]["waiver"]
        expect(cp.returncode == 0 and w["by"] == "user" and w["user_quote"] == "ship it with the shortfall" and w["at"],
               f"waiver {w}")
        expect(env.epic("waive", rel(root, q1), "--quote", "x").returncode == 1, "waive on a quality child")
        (p1 / "perf-targets.yaml").write_text(TARGETS_30B + LAT_30B, encoding="utf-8")
        for lat, met in ((50, True), (100, False)):
            _rec(p1, {"decode": (20, 30), "latency": (lat, 30)})
            cp = exit_(env, root, p1, "c2")
            expect(cp.returncode == 0 and ent("S1", "perf")["perf"]["met"] is met, f"latency {lat}: {cp.stderr}")
        print("epic perf session exit ok")


def _perf_epic(t, decode):
    """Epic with S1 quality exited, perf child p1 ready with one recorded decode measurement (bound 30, min 18)."""
    env, root, parent, prel = new_epic(Path(t), perf_skip=False)
    create(env, prel)
    sd = session_dirs(root, parent)
    q1, p1, q2 = sd[("S1", "quality")], sd[("S1", "perf")], sd[("S2", "quality")]
    wj(q1 / "validation-status.json", {"summary": {"gate_clear": True}})
    expect(exit_(env, root, q1, "c1").returncode == 0, "S1 quality exit")
    _perf_ready(p1)
    _rec(p1, {"decode": (decode, 30)})
    for m in ("decode", "prefill", "latency"):
        (root / f"perf-hotspots-{m}.md").write_text("## Ranked Hotspot Table\n| 1 | k |\n", encoding="utf-8")
    return env, root, parent, prel, p1, q2


LOOP_TARGETS_EXTRA = """  - id: prefill
    cap: ar_decode
    unit: tok/s
    higher_is_better: true
    bound: 900
    min: 540
    ctx: 4096
    source: fixture
"""
MISS = {"decode": (12, 30), "prefill": (630, 900)}   # decode 40%, prefill 70%
MET = {"decode": (21, 30), "prefill": (810, 900)}    # decode 70%, prefill 90%


def _rec_cases(child, cases, times=None, machines=None, gate_clear=True):
    """validation-status.json with one perf case per key of {case: {metric: (value, base)}}; later cases are newer
    unless `times` ({case: iso}) says otherwise; `machines` ({case: 'local'}) marks selftest entries."""
    times, machines, ents = times or {}, machines or {}, []
    for i, (cid, rows) in enumerate(cases.items()):
        c = {"id": cid, "state": "fresh", "last_outcome": "PASS",
             "last_run_at": times.get(cid, f"2026-01-01T00:00:{i:02d}+00:00"),
             "perf": [{"metric": f"roofline.{k}", "value": v, "base": b, "ratio": v / b} for k, (v, b) in rows.items()]}
        if cid in machines:
            c["machine"] = machines[cid]
        ents.append(c)
    wj(child / "validation-status.json",
       {"summary": {"gate_clear": gate_clear}, "taxonomy": {"unclassified": {"x": ents}}})


def _pent(parent):
    return next(e for e in rj(parent / "handoff.json")["stages"] if (e["stage"], e["session"]) == ("S1", "perf"))


def _rounds(parent):
    return ((_pent(parent).get("perf") or {}).get("followup") or {}).get("rounds") or []


def _ff(env, root, p1, *a, exit_code=None):
    cp = env.epic("perf-followup", rel(root, p1), *a)
    if exit_code is not None:
        expect(cp.returncode == exit_code, f"perf-followup {a}: {cp.returncode} {cp.stderr!r}")
    return cp


def test_perf_followup():
    """WP1a.U1: show, --optimize rules, headless, miss refusal, replace rules, waiver, re-exit, met trace."""
    ent = _pent
    ff = _ff
    T = "perf-hotspots-decode.md"

    # miss, pending entry
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        hb = (parent / "handoff.json").read_bytes()
        mt = _mtimes(root)
        cp = ff(env, root, p1, exit_code=0)
        lines = cp.stdout.splitlines()
        expect(len(lines) == 5 and lines[0] == "PERF-VERDICT met=false decode=40%", f"show {cp.stdout!r}")
        expect(lines[1] == "PERF-LOOP round=1 cap=10 metrics=1 offered=none state=open", lines[1])
        expect(lines[2].startswith("PROFILE-TARGET metric=decode ctx=4096 case=P01 pct=40 testset=")
               and lines[2].endswith("/validation-testset.yaml"), lines[2])
        expect(lines[3] == f"HOTSPOT-TABLE: {rel(root, p1)}/{T}", lines[3])
        expect(lines[4].startswith("OFFER: Stage S1 perf point decode (case P01, round 1, at most 5 decode rounds, 1 points; stage missed: "
                                   "decode 40% of roofline).")
               # HOOK-CHANGE-TRIAGE 2026-12-19 offer text contradicted AGENTS.md perf-session Workflow() exception verdict: HOOK-WRONG
               and "no separate confirmation" in lines[4] and "cannot exit until you answer" in lines[4], lines[4])
        expect(_mtimes(root) == mt, "show wrote a file")
        # refusals: nothing written
        q = ("--quote", "do it")
        for args in (("--optimize", "declined", "--table", T),                                  # no quote
                     ("--optimize", "next", "--table", T),                                      # no quote
                     ("--optimize", "run", *q),                                                 # run needs a table
                     ("--optimize", "declined", *q, "--table", "nope.md"),                      # wrong name
                     ("--optimize", "declined", *q, "--table", "hotspots.md"),                  # wrong name
                     ("--optimize", "run", *q, "--decision", "d-x", "--table", T),              # both
                     ("--optimize", "next", "--decision", "d-unknown", "--table", T),           # unknown d-id
                     ("--optimize", "declined", "--decision", "d-x", "--table", T),             # declined: quote only
                     ("--optimize", "none", "--reason", "x" * 20, "--table", T),                # none on a miss
                     ("--optimize", "run", "--quote", "  ", "--table", T)):
            ff(env, root, p1, *args, exit_code=1)
        (root / "bad").mkdir()
        (root / "bad" / T).write_text("no table here", encoding="utf-8")
        ff(env, root, p1, "--optimize", "declined", *q, "--table", f"bad/{T}", exit_code=1)
        expect((parent / "handoff.json").read_bytes() == hb, "a refusal wrote the handoff")
        # headless: user-only modes exit 6, nothing written; show stays allowed
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            for v in ("declined", "waived", "run", "next"):
                cp = ff(env, root, p1, "--optimize", v, *q, "--table", T, exit_code=6)
                expect("user-only" in cp.stderr, cp.stderr)
            ff(env, root, p1, exit_code=0)
        finally:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        expect((parent / "handoff.json").read_bytes() == hb, "headless refusal wrote the handoff")
        # stage-exit refuses a miss without an answer
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1 and "epic.py perf-followup" in cp.stderr
               and "optimization loop is not finished" in cp.stderr, cp.stderr)
        expect((parent / "handoff.json").read_bytes() == hb and base_of(q2) is None, "miss refusal wrote state")
        ff(env, root, p1, "--optimize", "declined", *q, "--table", T, exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 1 and r[0]["metric"] == "decode" and r[0]["case"] == "P01" and r[0]["optimize"] == "declined"
               and r[0]["user_quote"] == "do it" and r[0]["table"] == T and r[0]["profiled"] is True
               and r[0]["met"] is False and "run" not in r[0], f"rounds {r}")
        led = root / ".laiath" / ".option-pipeline"
        led.mkdir(parents=True, exist_ok=True)
        (led / "ledger.jsonl").write_text(json.dumps({"decision": {"id": "d-offer"}}) + "\n", encoding="utf-8")
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"  # a --decision answer is not user-only
        try:
            ff(env, root, p1, "--optimize", "run", "--decision", "d-offer", "--table", T, exit_code=0)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        r = _rounds(parent)
        expect(r[0]["decision"] == "d-offer" and r[0]["user_quote"] is None, f"decision round {r}")
        expect(env.epic("validate", prel).returncode == 0, "validate after decision run")
        # HOOK-CHANGE-TRIAGE 2026-12-20 STAB-2 (7bd2855ae) stores the trust fields on run.before (epic.py:3536-3537);
        # the expected side predates them. verdict: TEST-WRONG
        expect(len(r) == 1 and r[0]["optimize"] == "run" and r[0]["run"]["state"] == "pending"
               and r[0]["run"]["before"] == [{"id": "decode", "measured": 12.0, "pct": 40.0, "n": 1, "median": 12.0,
                                              "median_pct": 40.0, "vmin": 12.0, "vmax": 12.0, "flagged": None}]
               and r[0]["run"]["commit"] is None, f"run round {r}")
        ff(env, root, p1, "--optimize", "declined", *q, "--table", T, exit_code=0)
        cp = exit_(env, root, p1, "c2")
        e = ent(parent)
        expect(cp.returncode == 0 and len(_rounds(parent)) == 1 and _rounds(parent)[0]["optimize"] == "declined"
               and "waive" in cp.stdout and e["perf"]["waiver"] is None, f"declined exit {cp.stderr}")
        expect(env.epic("validate", prel).returncode == 0, "validate after declined exit")
        ff(env, root, p1, exit_code=1)  # entry completed: not pending
        expect(env.epic("waive", rel(root, p1), "--quote", "ship it").returncode == 0, "waive")
        expect(exit_(env, root, p1, "c2").returncode == 0, "re-exit after waive")
        expect(ent(parent)["perf"]["waiver"]["user_quote"] == "ship it", "waiver lost on re-exit")
        # legacy completed miss (no followup) re-exits; known_limits and waiver intact
        h = rj(parent / "handoff.json")
        h["stages"][[i for i, x in enumerate(h["stages"]) if (x["stage"], x["session"]) == ("S1", "perf")][0]][
            "perf"].pop("followup")
        wj(parent / "handoff.json", h)
        expect(epic.handoff_findings(rj(parent / "handoff.json")) == [], "completed miss without followup flagged")
        cp = exit_(env, root, p1, "c2")
        e = ent(parent)
        expect(cp.returncode == 0 and e["perf"]["waiver"]["user_quote"] == "ship it"
               and sum(x.startswith("perf shortfall") for x in e["known_limits"]) == 1, f"legacy re-exit {cp.stderr}")

    # waived answer becomes the waiver; waived refused on met
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        ff(env, root, p1, "--optimize", "waived", "--quote", "accept the gap", "--table", T, exit_code=0)
        cp = exit_(env, root, p1, "c2")
        w = ent(parent)["perf"]["waiver"]
        expect(cp.returncode == 0 and w["by"] == "user" and w["user_quote"] == "accept the gap" and w["at"],
               f"waived exit {cp.stderr} {w}")
        expect("perf waiver recorded from the offer answer" in cp.stdout and "epic.py waive" not in cp.stdout,
               f"stdout {cp.stdout!r}")
        expect(env.epic("validate", prel).returncode == 0, "validate after waived exit")
        at0 = w["at"]
        expect(exit_(env, root, p1, "c2").returncode == 0, "plain re-exit")
        expect(ent(parent)["perf"]["waiver"]["at"] == at0, "re-exit rewrote waiver.at")
        expect(env.epic("waive", rel(root, p1), "--quote", "later words").returncode == 0, "later waive")
        expect(exit_(env, root, p1, "c2").returncode == 0, "re-exit after later waive")
        expect(ent(parent)["perf"]["waiver"]["user_quote"] == "later words", "later waiver overwritten by offer quote")

    # two-metric target in one case: PROFILE-TARGET names the lowest-pct metric (latency has no ctx)
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 25)
        (p1 / "perf-targets.yaml").write_text(TARGETS_30B + LAT_30B, encoding="utf-8")
        _rec(p1, {"decode": (25, 30), "latency": (100, 30)})
        cp = ff(env, root, p1, exit_code=0)
        expect(cp.stdout.splitlines()[2].startswith("PROFILE-TARGET metric=latency ctx=- case=P01"),
               f"two-metric show {cp.stdout!r}")

    # met: waived refused, none needs a reason, exit without an answer is traced
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 25)
        cp = ff(env, root, p1, exit_code=0)
        expect(cp.stdout.splitlines()[0] == "PERF-VERDICT met=true decode=83.3%"
               and "or stop the optimization loop (skip)?" in cp.stdout and "cannot exit" not in cp.stdout, cp.stdout)
        ff(env, root, p1, "--optimize", "waived", "--quote", "x", "--table", T, exit_code=1)
        ff(env, root, p1, "--optimize", "none", "--reason", "short", "--table", T, exit_code=1)
        cp = exit_(env, root, p1, "c2")
        e = ent(parent)
        expect(cp.returncode == 0 and "no perf.followup recorded" in cp.stderr and "followup" in e["perf"]
               and e["perf"]["followup"] is None and e["known_limits"].count("perf optimization offer not made") == 1,
               f"met exit {cp.stderr} {e}")
        expect(exit_(env, root, p1, "c2").returncode == 0, "met re-exit")
        expect(ent(parent)["known_limits"].count("perf optimization offer not made") == 1, "offer line duplicated")
        expect(env.epic("validate", prel).returncode == 0, "validate after met exit")

    # met + none (agent-recorded, allowed headless), then exit keeps it
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 25)
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            ff(env, root, p1, "--optimize", "none", "--reason", "profiling names no candidate", "--table", T,
               exit_code=0)
        finally:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        cp = ff(env, root, p1, "--optimize", "none", "--reason", "profiling names no candidate", "--table", T,
                exit_code=1)
        expect("every perf point already had a round" in cp.stderr, cp.stderr)
        expect(exit_(env, root, p1, "c2").returncode == 0, "exit with none")
        expect(_rounds(parent)[0]["optimize"] == "none"
               and "perf optimization offer not made" not in ent(parent)["known_limits"], "none answer lost")
    print("epic perf followup ok")


def test_perf_loop():
    """WP1a.U1: per-point loop (metric unit), next/declined/waived rounds, exit rules, bytes unchanged on refusal."""
    ff = _ff
    q = ("--quote", "q")
    reason = ("--reason", "profiling names no candidate")
    TD, TP = "perf-hotspots-decode.md", "perf-hotspots-prefill.md"

    def setup(t, cases, **kw):
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        (p1 / "perf-targets.yaml").write_text(TARGETS_30B + LOOP_TARGETS_EXTRA, encoding="utf-8")
        _rec_cases(p1, cases, **kw)
        return env, root, parent, prel, p1, q2

    def hb_of(parent):
        return (parent / "handoff.json").read_bytes()

    # (a) one case printing both metrics: one round per point; show writes nothing
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = setup(t, {"P01": MISS})
        mt = _mtimes(root)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("PERF-VERDICT met=false decode=40% prefill=70%" in out, out)
        expect("PERF-LOOP round=1 cap=10 metrics=2 offered=none state=open" in out, out)
        expect("PROFILE-TARGET metric=decode ctx=4096 case=P01 pct=40" in out, out)
        expect(f"HOTSPOT-TABLE: {rel(root, p1)}/{TD}" in out, out)
        offer = next(ln for ln in out.splitlines() if ln.startswith("OFFER:"))
        expect("point decode" in offer and "round 1, at most 5 decode rounds, 2 points" in offer and "no separate confirmation" in offer, offer)  # HOOK-CHANGE-TRIAGE 2026-12-19 offer text vs AGENTS.md perf-session exception verdict: HOOK-WRONG
        expect(_mtimes(root) == mt, "show wrote a file")
        # (d) next (no table) -> round 1 unprofiled; show targets prefill; exit refused; declined w/o table -> stop
        ff(env, root, p1, "--optimize", "next", *q, exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 1 and r[0]["metric"] == "decode" and r[0]["profiled"] is False and r[0]["table"] is None
               and r[0]["optimize"] == "next" and r[0]["user_quote"] == "q", f"next round {r}")
        out = ff(env, root, p1, exit_code=0).stdout
        expect("PERF-LOOP round=2 cap=10 metrics=2 offered=decode state=open" in out
               and "PROFILE-TARGET metric=prefill" in out, out)
        hb = hb_of(parent)
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1 and "optimization loop is not finished" in cp.stderr and hb_of(parent) == hb,
               cp.stderr)
        # (e) a table named for another metric: exit 1 naming the expected file, nothing written
        cp = ff(env, root, p1, "--optimize", "declined", *q, "--table", TD, exit_code=1)
        expect(TP in cp.stderr and hb_of(parent) == hb, cp.stderr)
        # (i) headless: run/next/declined/waived exit 6, bytes unchanged
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            for v in ("run", "next", "declined", "waived"):
                ff(env, root, p1, "--optimize", v, *q, "--table", TP, exit_code=6)
        finally:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        expect(hb_of(parent) == hb, "headless refusal wrote the handoff")
        ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 2 and r[1]["metric"] == "prefill" and r[1]["profiled"] is False
               and r[1]["optimize"] == "declined", f"declined round {r}")
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=stopped" in out and "PROFILE-TARGET" not in out, out)
        expect("EXIT-REPORT decode: 40% of roofline (measured 12 tok/s, roofline 30 tok/s with penalty), target 60% "
               "- missed" in out and "EXIT-REPORT prefill: 70% of roofline" in out
               and "EXIT-REPORT loop ended: stopped" in out and "--extend" in out
               and "EXIT-REPORT warning: prefill already meets the target" in out, out)
        # (f) declined replaces the open stop round (same metric)
        ff(env, root, p1, "--optimize", "declined", "--quote", "again", "--table", TP, exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 2 and r[1]["user_quote"] == "again" and r[1]["table"] == TP and r[1]["profiled"] is True,
               f"replace {r}")
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 0 and "waive" in cp.stdout, cp.stderr)
        expect(env.epic("validate", prel).returncode == 0, "validate after loop exit")

    # (k) 2026-12-04: --extend re-opens a stopped loop (user words required, user-only), exit prints EXIT-REPORT
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = setup(t, {"P01": MISS})
        cp = ff(env, root, p1, "--extend", *q, exit_code=1)
        expect("this loop is open" in cp.stderr, cp.stderr)
        ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)
        hb = hb_of(parent)
        ff(env, root, p1, "--extend", exit_code=1)  # no quote
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            ff(env, root, p1, "--extend", *q, exit_code=6)
        finally:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        expect(hb_of(parent) == hb, "refused --extend wrote the handoff")
        cp = ff(env, root, p1, "--extend", "--quote", "keep going", exit_code=0)
        expect("extension 1: one more round per phase (prefill 6, decode 6)" in cp.stdout, cp.stdout)
        fu = _pent(parent)["perf"]["followup"]
        expect(fu["extensions"][0]["user_quote"] == "keep going" and fu["extensions"][0]["from_round"] == 1
               and len(fu["rounds"]) == 1, f"extension {fu}")
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=open" in out and "cap=12" in out and "PROFILE-TARGET metric=decode" in out
               and "at most 6 decode rounds" in out, out)
        ff(env, root, p1, "--optimize", "declined", "--quote", "enough", exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 2 and r[1]["user_quote"] == "enough", f"the stop after an extension appends: {r}")
        expect(_pent(parent)["perf"]["followup"]["extensions"][0]["user_quote"] == "keep going", "extension lost")
        expect(epic.handoff_findings(rj(parent / "handoff.json")) == [], "extension flagged by validate")
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 0 and "EXIT-REPORT decode: 40% of roofline" in cp.stdout
               and "EXIT-REPORT loop ended: stopped" in cp.stdout, f"{cp.stdout} {cp.stderr}")

    # (h) miss + waived: waiver = that quote
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = setup(t, {"P01": MISS})
        ff(env, root, p1, "--optimize", "waived", "--quote", "accept it", exit_code=0)
        expect(exit_(env, root, p1, "c2").returncode == 0, "waived exit")
        expect(_pent(parent)["perf"]["waiver"]["user_quote"] == "accept it", "waiver quote")

    # (g) met: none rounds append; an unfinished loop is traced in known_limits; no rounds -> offer not made
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = setup(t, {"P01": MET})
        ff(env, root, p1, "--optimize", "none", *reason, "--table", TD, exit_code=0)
        ff(env, root, p1, "--optimize", "waived", *q, "--table", TP, exit_code=1)  # waived is miss-only
        ff(env, root, p1, "--optimize", "none", *reason, "--table", TD, exit_code=1)  # round 2 is prefill
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 0 and "loop is not finished" in cp.stderr
               and "perf optimization loop not finished (1 of 2 points offered)" in _pent(parent)["known_limits"],
               f"{cp.stderr} {_pent(parent)['known_limits']}")
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = setup(t, {"P01": MET})
        expect(exit_(env, root, p1, "c2").returncode == 0, "met no rounds exit")
        expect("perf optimization offer not made" in _pent(parent)["known_limits"], "offer not made line")

    # (b) two cases print the same metric: the visited set is keyed by metric, the value is the newest measurement
    with tempfile.TemporaryDirectory() as t:
        v1 = {"decode": (12, 30), "prefill": (450, 900)}      # decode 40%, prefill 50%
        v2 = {"decode": (16.5, 30), "prefill": (450, 900)}    # decode 55%, prefill 50%
        new1, new2 = "2026-01-02T00:00:00+00:00", "2026-01-01T00:00:00+00:00"
        env, root, parent, prel, p1, q2 = setup(t, {"V1": v1, "V2": v2}, times={"V1": new1, "V2": new2})
        out = ff(env, root, p1, exit_code=0).stdout
        expect("PROFILE-TARGET metric=decode ctx=4096 case=V1" in out, out)
        _rec_cases(p1, {"V1": v1, "V2": v2}, times={"V1": new2, "V2": new1})
        out = ff(env, root, p1, exit_code=0).stdout
        expect("PROFILE-TARGET metric=prefill" in out and "PERF-VERDICT met=false decode=55% prefill=50%" in out, out)
        ff(env, root, p1, "--optimize", "next", *q, exit_code=0)
        expect(_rounds(parent)[0]["metric"] == "prefill", f"round {_rounds(parent)}")
        _rec_cases(p1, {"V1": v1, "V2": v2}, times={"V1": new1, "V2": new2})
        out = ff(env, root, p1, exit_code=0).stdout
        expect("PROFILE-TARGET metric=decode ctx=4096 case=V1" in out
               and "PERF-LOOP round=2 cap=10 metrics=2 offered=prefill state=open" in out, out)

    # (c) a `machine: local` entry is not a measurement
    with tempfile.TemporaryDirectory() as t:
        cases = {"V1": {"decode": (12, 30), "prefill": (630, 900)},
                 "L1": {"decode": (29.7, 30), "prefill": (630, 900)}}
        env, root, parent, prel, p1, q2 = setup(t, cases, machines={"L1": "local"})
        out = ff(env, root, p1, exit_code=0).stdout
        expect("PERF-VERDICT met=false decode=40%" in out and "case=V1" in out, out)

    # (j) RT-16: none rounds are not visited on a current miss
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = setup(t, {"P01": MET})
        ff(env, root, p1, "--optimize", "none", *reason, "--table", TD, exit_code=0)
        ff(env, root, p1, "--optimize", "none", *reason, "--table", TP, exit_code=0)
        _rec_cases(p1, {"P01": {"decode": (12, 30), "prefill": (810, 900)}})
        hb = hb_of(parent)
        cp = exit_(env, root, p1, "c2")
        expect(cp.returncode == 1 and "optimization loop is not finished" in cp.stderr and hb_of(parent) == hb,
               cp.stderr)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=open" in out and "PROFILE-TARGET metric=decode" in out, out)
        expect(hb_of(parent) == hb, "show wrote")
        ff(env, root, p1, "--optimize", "next", *q, exit_code=0)
        r = _rounds(parent)
        expect([x["metric"] for x in r] == ["decode", "prefill", "decode"], f"rounds {r}")
        ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)
        expect(exit_(env, root, p1, "c2").returncode == 0, "exit after declined")
    print("epic perf loop ok")


def test_perf_followup_findings():
    """WP1a.U2: `_v2_findings` rows for the rounds shape."""
    def fu_ent(fu):
        return _v2(_ent("S1", "quality", status="completed", commit="c", finished="t"),
                   _ent("S1", "perf", status="completed", commit="c", finished="t",
                        perf={"met": True, "waiver": None, "followup": fu}))

    def rnd(metric="decode", optimize="next", **kw):
        r = {"metric": metric, "case": "P01", "profiled": False, "table": None, "optimize": optimize,
             "user_quote": "q", "reason": None, "met": True, "at": "t"}
        r.update(kw)
        return r

    def run_round(metric="decode", state="integrated", **kw):
        return rnd(metric, "run", profiled=True, table="perf-hotspots-" + metric + ".md",
                   run={"state": state, "before": [], "commit": "c1", "after": []}, **kw)

    def n(fu):
        return sum("perf.followup" in f for f in epic.handoff_findings(fu_ent(fu)))

    expect(n({"rounds": [rnd("decode"), rnd("prefill", "declined")]}) == 0, "valid two-round followup")
    none_r = rnd("decode", "none", profiled=True, table="perf-hotspots-decode.md", user_quote=None,
                 reason="no candidate")
    expect(n({"rounds": [none_r, rnd("decode", "declined")]}) == 0, "none round followed by the same metric")
    expect(n({"rounds": [rnd("decode", "next"), dict(none_r, metric="prefill")]}) == 0, "next then none")
    expect(n(dict(rnd(), optimize="declined")) == 1, "old single block without rounds")
    expect(n({"rounds": []}) == 1, "empty rounds")
    expect(n({"rounds": [{k: v for k, v in rnd().items() if k != "metric"}]}) == 1, "round without metric")
    expect(n({"rounds": [rnd("decode"), rnd("decode", "declined")]}) == 1, "duplicate metric")
    expect(n({"rounds": [rnd("decode", "declined"), rnd("prefill", "next")]}) == 1, "declined not last")
    expect(n({"rounds": [run_round("decode", "pending"), rnd("prefill", "next")]}) == 1, "pending run not last")
    expect(n({"rounds": [rnd("decode", "run", profiled=True, table=None, run={"state": "pending", "before": []})]})
           == 1, "run round without table")
    expect(n({"rounds": [rnd("decode", "run", profiled=False, table=None, run={"state": "pending", "before": []})]})
           == 1, "run round with profiled false")
    expect(n({"rounds": [run_round("decode", "integrated"), rnd("prefill", "declined")]}) == 0, "closed run then stop")
    expect(n({"rounds": [rnd("decode", "next", user_quote="")]}) == 1, "next without quote")
    nr = run_round("decode", "integrated")
    nr["run"].pop("after")
    expect(n({"rounds": [nr, rnd("prefill", "declined")]}) == 1, "non-last run round without after")
    expect(n({"rounds": [dict(nr, run=dict(nr["run"], after="x")), rnd("prefill", "declined")]}) == 1,
           "non-last run round with a non-list after")
    expect(n({"rounds": [nr]}) == 0, "last run round needs no after")
    print("epic perf followup findings ok")


def test_perf_loop_run():
    """WP1b.U1: run rounds on real commits: round close on the next --optimize, per-round before/after, regression
    refusal, final gate on any integrated/reverted round (RT-2), not-integrated, reverted."""
    ff = _ff
    q = ("--quote", "q")
    TD, TP = "perf-hotspots-decode.md", "perf-hotspots-prefill.md"
    why = "optimizer integration restored tree"
    up = {"decode": (21, 30), "prefill": (630, 900)}      # decode 70%, prefill 70%

    def fixture(t, rows=MISS):
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        q1 = session_dirs(root, parent)[("S1", "quality")]
        (p1 / "perf-targets.yaml").write_text(TARGETS_30B + LOOP_TARGETS_EXTRA, encoding="utf-8")
        c0 = commit(root, "c0")
        c1 = commit(root, "c1")
        c2 = commit(root, "c2")
        c3 = commit(root, "c3")
        branch = git(root, "rev-parse", "--abbrev-ref", "HEAD")
        git(root, "checkout", "-q", "--detach", c0)
        sib = commit(root, "sibling")
        git(root, "checkout", "-q", branch)
        at(p1, q1, c0, rows)
        return env, root, parent, prel, p1, q1, (c0, c1, c2, c3), sib

    def at(p1, q1, c, rows, gate_ready=True, qhead=None):
        _rec_cases(p1, {"P01": rows})
        st = rj(p1 / "validation-status.json")
        st["head_commit"] = c
        st["taxonomy"]["unclassified"]["x"][0]["last_commit"] = c
        wj(p1 / "validation-status.json", st)
        _runs(p1, c, rows)
        wj(q1 / "validation-status.json", {"summary": {"gate_ready": gate_ready}, "head_commit": qhead or c})

    def hb_of(parent):
        return (parent / "handoff.json").read_bytes()

    # round 1 decode run -> C1; round 2 prefill; regression at exit
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, (c0, c1, c2, c3), sib = fixture(t)
        ff(env, root, p1, "--optimize", "run", *q, "--table", TD, exit_code=0)
        r1 = _rounds(parent)[0]
        expect(r1["metric"] == "decode" and [x["pct"] for x in r1["run"]["before"]] == [40.0, 70.0], f"r1 {r1}")
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
        hb = hb_of(parent)
        cp = ff(env, root, p1, "--optimize", "run", *q, "--table", TP, exit_code=1)
        expect("no PASS record of decode" in cp.stderr and hb_of(parent) == hb, cp.stderr)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=blocked why=" in out and "PROFILE-TARGET" not in out, out)
        at(p1, q1, c1, up)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=open" in out and "PROFILE-TARGET metric=prefill" in out, out)
        ff(env, root, p1, "--optimize", "run", *q, "--table", TP, exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 2 and r[1]["metric"] == "prefill", f"rounds {r}")
        expect([x["pct"] for x in r[0]["run"]["after"]] == [70.0, 70.0], f"r1 after {r[0]['run']['after']}")
        # HOOK-CHANGE-TRIAGE 2026-12-20 STAB-3c adds the round-window wall counts (wall_filtered / wall_unknown /
        # wall_inc, epic.py:2395) to the closed `after` only; `before` keeps the STAB-2 keys (epic.py:3536). verdict: TEST-WRONG
        _wk = ("run_log", "wall_filtered", "wall_unknown", "wall_inc")
        expect(r[1]["run"]["before"] == [{k: v for k, v in x.items() if k not in _wk} for x in r[0]["run"]["after"]], f"r2 before {r[1]['run']['before']}")
        ff(env, root, p1, "--run-result", "integrated", "--commit", c2, exit_code=0)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=blocked why=no PASS record of" in out and "PROFILE-TARGET" not in out, out)
        at(p1, q1, c2, {"decode": (21, 30), "prefill": (500, 900)})
        hb = hb_of(parent)
        cp = exit_(env, root, p1, c3)
        expect(cp.returncode == 1 and "optimization regressed prefill" in cp.stderr and hb_of(parent) == hb,
               cp.stderr)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=blocked why=optimization regressed prefill" in out and "PROFILE-TARGET" not in out, out)
        ff(env, root, p1, "--accept-regression", "--quote", "keep it", exit_code=0)
        expect(_rounds(parent)[1]["run"]["regression_accepted"]["user_quote"] == "keep it", "accept on the last round")
        expect(_rounds(parent)[0]["run"]["regression_accepted"] is None, "accept left round 1 alone")
        # still a miss after both points: the loop stays open (cap 10 / plateau 3), so exit is refused
        cp = exit_(env, root, p1, c3)
        expect(cp.returncode == 1 and "optimization loop is not finished" in cp.stderr, cp.stderr)
        out = ff(env, root, p1, exit_code=0).stdout
        expect("state=open" in out and "PROFILE-TARGET metric=prefill" in out, out)
        ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)
        cp = exit_(env, root, p1, c3)
        expect(cp.returncode == 0, cp.stderr)
        r = _rounds(parent)
        expect(isinstance(r[0]["run"]["after"], list) and r[1]["run"]["after"][1]["id"] == "prefill"
               and r[1]["run"]["after"][1]["pct"] < 60 and r[2]["optimize"] == "declined"
               and r[2]["metric"] == "prefill", f"after rows {r}")
        expect(env.epic("validate", prel).returncode == 0, "validate after the multi-round exit")

    # RT-2: final gate whatever the last round's answer
    for ans in ("declined", "none"):
        with tempfile.TemporaryDirectory() as t:
            env, root, parent, prel, p1, q1, (c0, c1, c2, c3), sib = fixture(t, up)
            # D-1: decode and prefill tie at 70% -> first in perf-targets order (decode), then prefill
            ff(env, root, p1, "--optimize", "run", *q, "--table", TD, exit_code=0)
            ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
            # HOOK-CHANGE-TRIAGE 2026-12-22 the round's own point (decode) is judged now (metric= from the round):
            # 70% -> 70% is no gain on it (doubt), so round 1 gets a keep gain (24/30, x1.143). verdict: TEST-WRONG
            at(p1, q1, c1, {"decode": (24, 30), "prefill": (630, 900)})
            if ans == "declined":
                ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)
            else:
                ff(env, root, p1, "--optimize", "none", "--reason", "profiling names no candidate",
                   "--table", TP, exit_code=0)
            expect(len(_rounds(parent)) == 2 and isinstance(_rounds(parent)[0]["run"]["after"], list),
                   f"{ans}: round 1 closed")
            hb = hb_of(parent)
            at(p1, q1, c1, up, gate_ready=False, qhead=c0)  # quality child stale and not ready: exit must not need it
            cp = exit_(env, root, p1, sib)
            expect(cp.returncode == 1 and "does not contain the optimization commit" in cp.stderr
                   and hb_of(parent) == hb, f"{ans} sibling: {cp.stderr}")
            cp = exit_(env, root, p1, c1)
            expect(cp.returncode == 0, f"{ans} exit: {cp.stderr}")

    # not-integrated: dirty laiath/ refused; clean closes with after == before, no final gate
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, (c0, c1, c2, c3), sib = fixture(t)
        ff(env, root, p1, "--optimize", "run", *q, "--table", TD, exit_code=0)
        (root / "laiath").mkdir()
        (root / "laiath" / "k.txt").write_text("x", encoding="utf-8")
        ff(env, root, p1, "--run-result", "not-integrated", "--reason", why, exit_code=1)
        (root / "laiath" / "k.txt").unlink()
        ff(env, root, p1, "--run-result", "not-integrated", "--reason", why, exit_code=0)
        ff(env, root, p1, "--optimize", "next", *q, exit_code=0)
        r = _rounds(parent)
        expect(len(r) == 2 and r[0]["run"]["after"] == r[0]["run"]["before"], f"not-integrated close {r}")
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=1)   # last round is not a run
        ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)  # miss: a point is offered again until a stop
        wj(q1 / "validation-status.json", {"summary": {"gate_ready": False}, "head_commit": c0})
        cp = exit_(env, root, p1, c1)
        expect(cp.returncode == 0, f"no final gate without an integrated round: {cp.stderr}")

    # reverted: oc = the revert commit; round 2 closes it without a regression check
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, (c0, c1, c2, c3), sib = fixture(t)
        ff(env, root, p1, "--optimize", "run", *q, "--table", TD, exit_code=0)
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
        ff(env, root, p1, "--run-result", "reverted", "--commit", c2, "--reason", why, exit_code=0)
        at(p1, q1, c2, {"decode": (9, 30), "prefill": (630, 900)})
        ff(env, root, p1, "--optimize", "next", *q, exit_code=0)
        r = _rounds(parent)
        expect(r[0]["run"]["state"] == "reverted" and r[0]["run"]["after"][0]["pct"] == 30.0, f"reverted {r}")
        ff(env, root, p1, "--optimize", "declined", *q, exit_code=0)
        cp = exit_(env, root, p1, c3)
        expect(cp.returncode == 0, cp.stderr)
    print("epic perf loop run ok")


def test_perf_followup_run():
    """WP1b.U1 / U2: --run-result, --accept-regression, stage-exit C2 item 6 on real commits."""
    def ent(parent):
        return next(e for e in rj(parent / "handoff.json")["stages"] if (e["stage"], e["session"]) == ("S1", "perf"))

    def ff(env, root, p1, *a, exit_code=None):
        cp = env.epic("perf-followup", rel(root, p1), *a)
        if exit_code is not None:
            expect(cp.returncode == exit_code, f"perf-followup {a}: {cp.returncode} {cp.stderr!r}")
        return cp

    def _proj(root, rn):
        """Decision ledger (d-keep, d-sup naming round rn, d-sup-other naming another round) and one evidence file."""
        led = root / ".laiath" / ".option-pipeline"
        led.mkdir(parents=True, exist_ok=True)
        (led / "ledger.jsonl").write_text("".join(json.dumps({"decision": d}) + "\n" for d in (
            {"id": "d-keep"}, {"id": "d-sup", "subject": f"re-amend reasons of round {rn}, 9"},
            {"id": "d-sup-other", "subject": f"re-amend reasons of round {rn + 3}"})), encoding="utf-8")
        (led / "exp.json").write_text('{"exp-1": 1, "exp-10": 2}\n', encoding="utf-8")

    def scenario(t, decode=12):
        """Perf epic with a run answer recorded and real commits c0 -> c1 -> c2 plus sibling s off c0."""
        env, root, parent, prel, p1, q2 = _perf_epic(t, decode)
        q1 = session_dirs(root, parent)[("S1", "quality")]
        c0 = commit(root, "c0")
        c1 = commit(root, "c1")
        c2 = commit(root, "c2")
        branch = git(root, "rev-parse", "--abbrev-ref", "HEAD")
        git(root, "checkout", "-q", "--detach", c0)
        s = commit(root, "sibling")
        git(root, "checkout", "-q", branch)
        ff(env, root, p1, "--optimize", "run", "--quote", "do it", "--table", "perf-hotspots-decode.md", exit_code=0)
        return env, root, parent, prel, p1, q1, c0, c1, c2, s

    def at(root, p1, q1, c, rows, gate_clear=True, qhead=None):
        _rec(p1, rows, last_commit=c, head_commit=c, gate_clear=gate_clear)
        wj(q1 / "validation-status.json", {"summary": {"gate_ready": True}, "head_commit": qhead or c})

    why = "optimizer integration restored tree"
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, c0, c1, c2, s = scenario(t)
        # pending: exit refused; invalid transitions
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "not finished" in cp.stderr, cp.stderr)
        ff(env, root, p1, "--run-result", "reverted", "--commit", c2, "--reason", why, exit_code=1)
        ff(env, root, p1, "--accept-regression", "--quote", "keep", exit_code=1)
        ff(env, root, p1, "--run-result", "integrated", exit_code=1)  # no commit
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
        run = _rounds(parent)[-1]["run"]
        expect(run["state"] == "integrated" and run["commit"] == c1 and run["result_at"], f"run {run}")
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=1)  # integrated -> integrated
        ff(env, root, p1, "--optimize", "declined", "--quote", "x", "--table", "perf-hotspots-decode.md", exit_code=1)  # locked
        # record still stamped c0
        _rec(p1, {"decode": (12, 30)}, last_commit=c0, head_commit=c0)
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "no PASS record of decode" in cp.stderr, cp.stderr)
        # record at c1 but perf gate not clear, then quality head at c0
        # HOOK-CHANGE-TRIAGE 2026-12-22 the round's own point is judged now (metric= from the round): 12/30 is
        # no gain on it (doubt), so the fixture gives it a keep gain (14/30) to reach the gate refusal. verdict: TEST-WRONG
        at(root, p1, q1, c1, {"decode": (14, 30)}, gate_clear=False)
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "perf child gate not re-established" in cp.stderr, cp.stderr)
        # perf all at c1, lower pct, quality child stale: regression refusal, no quality refusal
        at(root, p1, q1, c1, {"decode": (9, 30)}, qhead=c0)
        hb = (parent / "handoff.json").read_bytes()
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "optimization regressed decode 40% -> 30%" in cp.stderr
               and "quality child gate" not in cp.stderr, cp.stderr)
        expect((parent / "handoff.json").read_bytes() == hb and base_of(
            session_dirs(root, parent)[("S2", "quality")]) is None, "refusals wrote state")
        # accept: headless refused, then recorded
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            ff(env, root, p1, "--accept-regression", "--quote", "keep it", exit_code=6)
        finally:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        ff(env, root, p1, "--accept-regression", "--quote", " ", exit_code=1)
        # --decision: needs exactly one of quote/decision, and a recorded d-id
        ff(env, root, p1, "--accept-regression", exit_code=1)
        ff(env, root, p1, "--accept-regression", "--quote", "q", "--decision", "d-keep", exit_code=1)
        ff(env, root, p1, "--accept-regression", "--decision", "d-keep", exit_code=1)  # unknown id
        # amend_why refuses a round that is not an accepted regression
        ff(env, root, p1, "--amend-why", "--round", str(len(_rounds(parent))), "--why-class", "noise",
           "--why-evidence", "x [src: y]", exit_code=1)
        rn = len(_rounds(parent))
        _proj(root, rn)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        _ev = "Old and new builds alternate: no difference [src: .laiath/.option-pipeline/exp.json exp-1]"
        _ab = "decode -9.5..4.0% A=12.5 run=12.1"
        try:
            # accept_regression: why-class and a sourced evidence line are required with --decision
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", "no src given", exit_code=1)
            # src must resolve; text needs 20 characters
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "off-path",
               "--why-evidence", "The changed code never runs here [src: debug-graph-7 exp-1]", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "off-path",
               "--why-evidence", "too short [src: d-keep]", exit_code=1)
            # noise: d-id srcs only, no A/B row, row for an unknown point, row with hi < 0, off-path with a row
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", "Old and new builds alternate: no difference [src: d-keep]", "--why-ab", _ab, exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", _ev, exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", _ev, "--why-ab", _ab, "--why-ab", "ghost -1..1% A=1 run=1", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", _ev, "--why-ab", "decode -9.5..-1.0% A=12.5 run=12.1", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", _ev, "--why-ab", "decode -9.5..4.0 A=12.5 run=12.1", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "off-path",
               "--why-evidence", "The changed code never runs here [src: d-keep]", "--why-ab", _ab, exit_code=1)
            ff(env, root, p1, "--accept-regression", "--decision", "d-keep", "--why-class", "noise",
               "--why-evidence", _ev, "--why-ab", _ab, exit_code=0)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
        _ra = _rounds(parent)[-1]["run"]["regression_accepted"]
        expect(_ra.get("decision") == "d-keep", "decision not stored")
        expect(_ra["why"]["class"] == "noise" and _ra["why"]["provenance"] == "recorded"
               and _ra["why"]["evidence"] == [{"text": "Old and new builds alternate: no difference",
                                               "src": ".laiath/.option-pipeline/exp.json exp-1"}], f"why not stored: {_ra}")
        expect(_ra["why"]["ab"] == [{"id": "decode", "lo_pct": -9.5, "hi_pct": 4.0, "a_req_median": 12.5,
                                     "a_run_median": 12.1, "unit": "tok/s"}], f"ab not stored: {_ra}")
        _before = json.loads(json.dumps(_rounds(parent)[-1]["run"]))
        _hb = (parent / "handoff.json").read_bytes()
        _off = ["--why-class", "off-path", "--why-evidence", "The changed code never runs in this case [src: d-keep]"]
        _amend = ("--amend-why", "--round", str(rn))
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            # amend never silently overwrites; every refusal leaves the file byte-identical
            ff(env, root, p1, *_amend, *_off, exit_code=1)                                   # no --supersede-why
            ff(env, root, p1, *_amend, "--supersede-why", *_off, exit_code=1)                # no --decision
            ff(env, root, p1, *_amend, "--decision", "d-sup", *_off, exit_code=1)            # decision without supersede
            ff(env, root, p1, *_amend, "--supersede-why", "--decision", "d-nope", *_off, exit_code=1)  # unrecorded
            ff(env, root, p1, *_amend, "--supersede-why", "--decision", "d-keep", *_off, exit_code=1)  # subject lacks round
            ff(env, root, p1, *_amend, "--supersede-why", "--decision", "d-sup-other", *_off, exit_code=1)  # wrong round no.
            ff(env, root, p1, "--amend-why", "--round", "0", "--supersede-why", "--decision", "d-sup", *_off, exit_code=1)
            ff(env, root, p1, "--amend-why", "--round", str(rn + 1), "--supersede-why", "--decision", "d-sup", *_off,
               exit_code=1)
            ff(env, root, p1, *_amend, "--optimize", "declined", "--quote", "x", *_off, exit_code=1)  # another action
            expect((parent / "handoff.json").read_bytes() == _hb, "a refused amend wrote the handoff")
            ff(env, root, p1, *_amend, "--supersede-why", "--decision", "D-Sup", *_off, exit_code=0)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
        _after = _rounds(parent)[-1]["run"]
        _w = _after["regression_accepted"]
        expect(_w["why"]["class"] == "off-path" and _w["why"]["provenance"].startswith("backfilled "),
               "amend did not write why")
        expect(len(_w["why_history"]) == 1 and _w["why_history"][0]["class"] == "noise"
               and _w["why_history"][0]["superseded_by"] == "d-sup" and _w["why_history"][0]["superseded_at"]
               and _w["why_history"][0]["ab"] == _ra["why"]["ab"], f"why_history: {_w}")
        for k in ("state", "before", "after", "commit"):
            expect(_after.get(k) == _before.get(k), f"amend changed {k}")
        expect(_w["decision"] == "d-keep", "amend changed the decision")
        # exit commit on the sibling does not contain c1
        cp = exit_(env, root, p1, s)
        expect(cp.returncode == 1 and "does not contain the optimization commit" in cp.stderr, cp.stderr)
        # still a miss: the loop offers decode again until a stop answer (cap 10 / plateau 3)
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "optimization loop is not finished" in cp.stderr, cp.stderr)
        ff(env, root, p1, "--optimize", "declined", "--quote", "stop", exit_code=0)
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 0, cp.stderr)
        run = _rounds(parent)[0]["run"]
        # HOOK-CHANGE-TRIAGE 2026-12-20 STAB-2 trust fields on both sides and STAB-3c wall counts on `after`
        # (epic.py:2398, 3004, 3536); the expected sides predate them. verdict: TEST-WRONG
        _tr = lambda v, p: {"n": 1, "median": v, "median_pct": p, "vmin": v, "vmax": v, "flagged": None}  # noqa: E731
        expect(run["before"] == [{"id": "decode", "measured": 12.0, "pct": 40.0, **_tr(12.0, 40.0)}]
               and [{k: v for k, v in x.items() if k != "run_log"} for x in run["after"]]
               == [{"id": "decode", "measured": 9.0, "pct": 30.0, **_tr(9.0, 30.0),
                    "wall_filtered": 0, "wall_unknown": 1, "wall_inc": 0}]
               and run["regression_accepted"]["decision"] == "d-keep", f"run {run}")
        expect(ent(parent)["perf"]["metrics"][0]["measured"] == 9.0, "exit did not use the new measurement")
        expect(env.epic("validate", prel).returncode == 0, "validate after run exit")
        expect(exit_(env, root, p1, c2).returncode == 0, "completed re-exit")
        ff(env, root, p1, "--amend-why", "--round", "1", "--supersede-why", "--decision", "d-sup",
           "--why-class", "off-path", "--why-evidence", "The changed code never runs in this case [src: d-keep]",
           exit_code=1)  # finished entry

    # fake shas: equality fallback
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, c0, c1, c2, s = scenario(t)
        ff(env, root, p1, "--run-result", "integrated", "--commit", "fake1", exit_code=0)
        # HOOK-CHANGE-TRIAGE 2026-12-22 _round_close now judges the round's own point (metric= from the round,
        # epic.py _round_close): 12/30 is no gain on the round point (doubt, d-t155 keep rule), so the fixture
        # gives it a keep gain (14/30, x1.167) to reach the containment refusal it tests. verdict: TEST-WRONG
        at(root, p1, q1, "fake1", {"decode": (14, 30)})
        cp = exit_(env, root, p1, "fake2")
        expect(cp.returncode == 1 and "does not contain the optimization commit fake1" in cp.stderr, cp.stderr)
        at(root, p1, q1, "fake1", {"decode": (9, 30)})  # a 10-point loss, so class noise needs an A/B row
        _proj(root, 1)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            # quote accept stays valid without a why; a user-quote round is not amendable
            ff(env, root, p1, "--accept-regression", "--quote", "keep it", exit_code=0)
            expect("why" not in _rounds(parent)[-1]["run"]["regression_accepted"], "quote accept stored a why")
            ff(env, root, p1, "--amend-why", "--round", "1", "--why-class", "off-path", "--why-evidence",
               "The changed code never runs in this case [src: d-keep]", exit_code=1)
            # with --why-class the why is parsed, gated and stored
            ff(env, root, p1, "--accept-regression", "--quote", "keep it", "--why-class", "noise", "--why-evidence",
               "Old and new builds alternate: no difference [src: .laiath/.option-pipeline/exp.json exp-1]", exit_code=1)
            ff(env, root, p1, "--accept-regression", "--quote", "keep it", "--why-class", "off-path", "--why-evidence",
               "The changed code never runs in this case [src: d-keep]", exit_code=0)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
        _qa = _rounds(parent)[-1]["run"]["regression_accepted"]
        expect(_qa["user_quote"] == "keep it" and _qa["why"]["provenance"] == "recorded", f"quote why: {_qa}")
        ff(env, root, p1, "--optimize", "declined", "--quote", "stop", exit_code=0)  # miss: stop the loop
        expect(exit_(env, root, p1, "fake1").returncode == 0, "equal fake shas")

    # metrics added after the answer
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, c0, c1, c2, s = scenario(t)
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
        (p1 / "perf-targets.yaml").write_text(TARGETS_30B + LAT_30B, encoding="utf-8")
        # miss: the round close runs first and its by-id compare refuses the changed metric set
        at(root, p1, q1, c1, {"decode": (12, 30), "latency": (20, 30)})
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "perf metrics changed" in cp.stderr, cp.stderr)
        # met: item 5 closes the run round and its by-id compare refuses the changed metric set
        at(root, p1, q1, c1, {"decode": (21, 30), "latency": (20, 30)})
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "perf metrics changed" in cp.stderr
               and "before decode after decode,latency" in cp.stderr, cp.stderr)
        # --accept-rebase: headless, no quote, combined flags refused; then recorded and the round closes
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            ff(env, root, p1, "--accept-rebase", "--quote", "moved to 4K", exit_code=6)
        finally:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
        cp = ff(env, root, p1, "--accept-rebase", exit_code=1)
        expect("--quote" in cp.stderr, cp.stderr)
        ff(env, root, p1, "--accept-rebase", "--accept-regression", "--quote", "q", exit_code=2)
        ff(env, root, p1, "--accept-rebase", "--quote", "moved to 4K", exit_code=0)
        expect(_rounds(parent)[-1]["run"]["metrics_rebased"]["user_quote"] == "moved to 4K", "rebase not recorded")
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 0, cp.stderr)
        run = _rounds(parent)[-1]["run"]
        expect([x["id"] for x in run["after"]] == ["decode", "latency"], f"rebased after {run['after']}")

    # --accept-rebase with no run round, and with a pending run
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        cp = ff(env, root, p1, "--accept-rebase", "--quote", "q", exit_code=1)
        expect("no optimize=run answer" in cp.stderr, cp.stderr)
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, c0, c1, c2, s = scenario(t)
        cp = ff(env, root, p1, "--accept-rebase", "--quote", "q", exit_code=1)
        expect("integrated or reverted" in cp.stderr, cp.stderr)

    # integrated -> reverted, re-measured at c2, no regression check after a revert
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, c0, c1, c2, s = scenario(t)
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
        ff(env, root, p1, "--accept-regression", "--quote", "keep", exit_code=0)
        ff(env, root, p1, "--run-result", "reverted", "--commit", c2, "--reason", "short", exit_code=1)
        ff(env, root, p1, "--run-result", "reverted", "--commit", c2, "--reason", why, exit_code=0)
        run = _rounds(parent)[-1]["run"]
        expect(run["state"] == "reverted" and run["commit"] == c2 and run["regression_accepted"] is None, f"{run}")
        at(root, p1, q1, c1, {"decode": (12, 30)})
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 1 and "no PASS record of decode" in cp.stderr, cp.stderr)
        at(root, p1, q1, c2, {"decode": (9, 30)})
        ff(env, root, p1, "--optimize", "declined", "--quote", "stop", exit_code=0)  # miss: stop the loop
        cp = exit_(env, root, p1, c2)
        expect(cp.returncode == 0 and _rounds(parent)[0]["run"]["after"][0]["pct"] == 30.0, cp.stderr)

    # not-integrated: dirty laiath/ refused, clean exits with after == before
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q1, c0, c1, c2, s = scenario(t)
        (root / "laiath").mkdir()
        (root / "laiath" / "k.txt").write_text("x", encoding="utf-8")
        ff(env, root, p1, "--run-result", "not-integrated", "--reason", why, exit_code=1)
        (root / "laiath" / "k.txt").unlink()
        ff(env, root, p1, "--run-result", "not-integrated", "--reason", "short", exit_code=1)
        ff(env, root, p1, "--run-result", "not-integrated", "--reason", why, exit_code=0)
        ff(env, root, p1, "--optimize", "declined", "--quote", "stop", exit_code=0)  # miss: stop the loop
        cp = exit_(env, root, p1, c2)
        run = _rounds(parent)[0]["run"]
        expect(cp.returncode == 0 and run["state"] == "not-integrated" and run["after"] == run["before"]
               and run["commit"] is None, f"{cp.stderr} {run}")

    # --table outside the repo root: clear error, exit 1
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        out = Path(t) / "perf-hotspots-decode.md"
        out.write_text("## Ranked Hotspot Table\n", encoding="utf-8")
        cp = ff(env, root, p1, "--optimize", "declined", "--quote", "x", "--table", str(out), exit_code=1)
        expect("inside the repo root" in cp.stderr and "Traceback" not in cp.stderr, cp.stderr)

    # C3 run keys
    def fu_ent(rnd):
        return _v2(_ent("S1", "quality", status="completed", commit="c", finished="t"),
                   _ent("S1", "perf", status="completed", commit="c", finished="t",
                        perf={"met": True, "waiver": None, "followup": {"rounds": [rnd]}}))
    good = {"metric": "decode", "case": "P01", "profiled": True, "table": "x.md", "optimize": "declined",
            "user_quote": "q", "reason": None, "met": True, "at": "t"}
    expect(any("perf.followup" in f for f in epic.handoff_findings(fu_ent(dict(good, run={"state": "pending", "before": []})))),
           "run block on a declined answer")
    runfu = dict(good, optimize="run")
    expect(any("perf.followup" in f for f in epic.handoff_findings(fu_ent(dict(runfu, run={"state": "bogus", "before": []})))),
           "bad run state")
    expect(any("perf.followup" in f for f in epic.handoff_findings(fu_ent(dict(runfu, run={"state": "integrated", "before": []})))),
           "integrated without commit")
    expect(epic.handoff_findings(fu_ent(dict(runfu, run={"state": "integrated", "before": [], "commit": "c1"}))) == [],
           "good integrated run")
    print("epic perf followup run ok")


def _runs_many(child, recs):
    """validation-runs.jsonl from [(commit, rows, ts, kw)]: one PASS perf-case record each (kw: outcome, sync_commit)."""
    out = []
    for i, (c, rows, ts, kw) in enumerate(recs):
        r = {"case": "P01", "outcome": kw.get("outcome", "PASS"), "writer": "run", "machine": "gpu", "commit": c,
             "remote_commit": c, "timestamp": ts, "artifact": f"runs\\P01-{i}-{c[:7]}.log",
             "perf": [{"metric": f"roofline.{k}", "value": v, "base": b, "ratio": v / b} for k, (v, b) in rows.items()]}
        if kw.get("sync_commit"):
            r["sync_commit"] = kw["sync_commit"]
        out.append(json.dumps(r))
    (child / "validation-runs.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")


def test_perf_round_retro():
    """I12 U2: retroactive open at a past commit closes the previous round on [prev, sha), --close uses the open
    window (newest record by timestamp), a second --close and an unaccepted regression are refused."""
    ff = _ff
    q = ("--quote", "q")
    TD, TP = "perf-hotspots-decode.md", "perf-hotspots-prefill.md"
    r1 = {"decode": (21, 30), "prefill": (630, 900)}     # 70 / 70
    r2a = {"decode": (21, 30), "prefill": (720, 900)}    # 70 / 80 at c2
    r2b = {"decode": (24, 30), "prefill": (810, 900)}    # 80 / 90 at c3 (newer: wins)

    def fixture(t):
        env, root, parent, prel, p1, q2 = _perf_epic(t, 12)
        (p1 / "perf-targets.yaml").write_text(TARGETS_30B + LOOP_TARGETS_EXTRA, encoding="utf-8")
        _rec_cases(p1, {"P01": MISS})
        led = root / ".laiath" / ".option-pipeline"
        led.mkdir(parents=True, exist_ok=True)
        (led / "ledger.jsonl").write_text(json.dumps({"decision": {"id": "d-retro"}}) + "\n", encoding="utf-8")
        c0 = commit(root, "c0")
        c1 = commit(root, "c1")
        c2 = commit(root, "c2")
        c3 = commit(root, "c3")
        branch = git(root, "rev-parse", "--abbrev-ref", "HEAD")
        git(root, "checkout", "-q", "--detach", c0)
        sib = commit(root, "sibling")
        git(root, "checkout", "-q", branch)
        ff(env, root, p1, "--optimize", "run", *q, "--table", TD, exit_code=0)
        ff(env, root, p1, "--run-result", "integrated", "--commit", c1, exit_code=0)
        _runs_many(p1, [(c1, r1, "2026-01-01T00:00:01+00:00", {}), (c2, r2a, "2026-01-01T00:00:02+00:00", {}),
                        (c3, r2b, "2026-01-01T00:00:03+00:00", {})])
        return env, root, parent, p1, c0, c1, c2, c3, sib

    retro = ("--optimize", "run", "--decision", "d-retro", "--table", TP)
    env_backup = os.environ.get("CLAUDE_PROJECT_DIR")
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, p1, c0, c1, c2, c3, sib = fixture(t)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            hb = (parent / "handoff.json").read_bytes()
            ff(env, root, p1, *retro, "--commit", c2, exit_code=1)                         # no --metric
            ff(env, root, p1, *retro, "--commit", c2, "--metric", "ghost", exit_code=1)    # not a perf-targets id
            cp = ff(env, root, p1, *retro, "--commit", sib, "--metric", "prefill", exit_code=1)
            expect("not an ancestor of HEAD" in cp.stderr and "NEXT:" in cp.stderr, cp.stderr)
            cp = ff(env, root, p1, *retro, "--commit", c0, "--metric", "prefill", exit_code=1)
            expect("strictly descend" in cp.stderr, cp.stderr)
            ff(env, root, p1, *retro, "--commit", c1, "--metric", "prefill", exit_code=1)  # equal, not strict
            ff(env, root, p1, "--optimize", "run", "--quote", "q", "--table", TP, "--commit", c2, "--metric", "prefill",
               exit_code=1)                                                                 # a quote is no decision
            ff(env, root, p1, "--metric", "prefill", exit_code=1)                           # --metric without --commit
            expect((parent / "handoff.json").read_bytes() == hb, "a refused retro open wrote the handoff")
            ff(env, root, p1, *retro, "--commit", c2, "--metric", "prefill", exit_code=0)
            r = _rounds(parent)
            expect(len(r) == 2 and r[1]["metric"] == "prefill", f"rounds {r}")
            a1 = r[0]["run"]["after"]
            expect([x["pct"] for x in a1] == [70.0, 70.0] and a1[0]["run_log"].startswith("P01-0-"),
                   f"round 1 closed on [c1, c2): {a1}")
            run2 = r[1]["run"]
            expect(run2["state"] == "integrated" and run2["commit"] == c2 and run2["after"] is None
                   and run2["retro_opened_at"] and run2["before"] == a1, f"round 2 {run2}")
            ff(env, root, p1, "--close", "--run-log", "nope.log", exit_code=1)             # unknown name
            ff(env, root, p1, "--close", exit_code=0)
            after = _rounds(parent)[1]["run"]["after"]
            expect([x["pct"] for x in after] == [80.0, 90.0] and after[0]["run_log"].startswith("P01-2-"),
                   f"newest record by timestamp wins: {after}")
            cp = ff(env, root, p1, "--close", exit_code=1)
            expect("already closed" in cp.stderr, cp.stderr)
            before2 = json.dumps(_rounds(parent)[1]["run"]["after"])
            ff(env, root, p1, "--optimize", "run", *q, "--table", TD)
            expect(json.dumps(_rounds(parent)[1]["run"]["after"]) == before2, "a later open re-closed round 2")
            # a closed round is final: a newer eligible record changes neither status nor stage-exit nor the stored after
            snap = json.dumps(_rounds(parent)[1]["run"]["after"])
            _runs_many(p1, [(c1, r1, "2026-01-01T00:00:01+00:00", {}), (c2, r2a, "2026-01-01T00:00:02+00:00", {}),
                            (c3, r2b, "2026-01-01T00:00:03+00:00", {}),
                            (c3, {"decode": (15, 30), "prefill": (450, 900)}, "2026-01-01T00:00:09+00:00", {})])
            cp = ff(env, root, p1, exit_code=0)
            expect("state=blocked" not in cp.stdout, cp.stdout)
            _rec_cases(p1, {"P01": {"decode": (15, 30), "prefill": (450, 900)}})
            st = rj(p1 / "validation-status.json")
            st["head_commit"] = c3
            wj(p1 / "validation-status.json", st)
            wj(session_dirs(root, parent)[("S1", "quality")] / "validation-status.json",
               {"summary": {"gate_ready": True, "gate_clear": True}, "head_commit": c3})
            cp = exit_(env, root, p1, c3, exit_code=None)
            expect("no PASS record" not in cp.stderr, cp.stderr)
            expect(json.dumps(_rounds(parent)[1]["run"]["after"]) == snap, "stage-exit or status re-measured a closed round")
        finally:
            if env_backup is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = env_backup

    # a regression on --close still needs --accept-regression; an unmeasured point never counts as one
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, p1, c0, c1, c2, c3, sib = fixture(t)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            ff(env, root, p1, *retro, "--commit", c2, "--metric", "prefill", exit_code=0)
            _runs_many(p1, [(c1, r1, "2026-01-01T00:00:01+00:00", {}),
                            (c3, {"decode": (9, 30), "prefill": (810, 900)}, "2026-01-01T00:00:03+00:00", {})])
            cp = ff(env, root, p1, "--close", exit_code=1)
            expect("optimization regressed decode 70% -> 30%" in cp.stderr and "NEXT:" in cp.stderr, cp.stderr)
            ff(env, root, p1, "--accept-regression", "--quote", "keep", exit_code=0)
            ff(env, root, p1, "--close", exit_code=0)
            expect(_rounds(parent)[1]["run"]["after"][0]["pct"] == 30.0, "closed after the accepted regression")
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)

    # (a) a symbolic --commit is stored as the resolved 40-hex sha
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, p1, c0, c1, c2, c3, sib = fixture(t)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            ff(env, root, p1, *retro, "--commit", "HEAD~1", "--metric", "prefill", exit_code=0)
            got = _rounds(parent)[1]["run"]["commit"]
            expect(got == git(root, "rev-parse", "HEAD~1") == c2 and len(got) == 40, f"retro commit stored {got}")
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)

    # (c) a round closed with --allow-unmeasured stays closed for status and stage-exit
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, p1, c0, c1, c2, c3, sib = fixture(t)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            ff(env, root, p1, *retro, "--commit", c2, "--metric", "prefill", exit_code=0)
            _runs_many(p1, [(c1, r1, "2026-01-01T00:00:01+00:00", {}), (c3, {"decode": (24, 30)}, "2026-01-01T00:00:03+00:00", {})])
            ff(env, root, p1, "--close", "--allow-unmeasured", "prefill not run in this round", exit_code=0)
            expect(_rounds(parent)[1]["run"]["after"] is not None, "round 2 closed")
            cp = ff(env, root, p1, exit_code=0)
            expect("state=blocked" not in cp.stdout, cp.stdout)
            wj(session_dirs(root, parent)[("S1", "quality")] / "validation-status.json",
               {"summary": {"gate_ready": True, "gate_clear": True}, "head_commit": c3})
            cp = exit_(env, root, p1, c3, exit_code=None)
            expect("no PASS record" not in cp.stderr, cp.stderr)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)

    # (d) descent is tested against the newest run round even behind an answer round
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, p1, c0, c1, c2, c3, sib = fixture(t)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            ff(env, root, p1, *retro, "--commit", c2, "--metric", "prefill", exit_code=0)
            ff(env, root, p1, "--close", exit_code=0)
            ff(env, root, p1, "--optimize", "next", "--decision", "d-retro", exit_code=None)
            cp = ff(env, root, p1, *retro, "--commit", c1, "--metric", "prefill", exit_code=1)
            expect("strictly descend" in cp.stderr, cp.stderr)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)

    # (e) stage-exit on an unclosed run round whose close refuses names the --close command
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, p1, c0, c1, c2, c3, sib = fixture(t)
        os.environ["CLAUDE_PROJECT_DIR"] = str(root)
        try:
            _runs_many(p1, [])
            wj(session_dirs(root, parent)[("S1", "quality")] / "validation-status.json",
               {"summary": {"gate_ready": True, "gate_clear": True}, "head_commit": c3})
            cp = exit_(env, root, p1, c3, exit_code=1)
            expect("NEXT: epic.py perf-followup" in cp.stderr and "--close" in cp.stderr, cp.stderr)
        finally:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
    print("epic perf round retro ok")


def test_skip_exit_and_show():
    """U-WP30b-1 (skip entry), U-WP30b-4."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        cp = env.epic("show", prel)
        expect("pending (skip)" in cp.stdout and "None" not in cp.stdout, f"show before: {cp.stdout!r}")
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "S1 exit")
        sk = rj(parent / "handoff.json")["stages"][1]
        expect(sk["status"] == "skipped" and sk["commit"] == "c1" and sk["finished"] and sk["task"] is None, f"skip {sk}")
        expect(base_of(d["S2"]) == "c1", "S2 quality base")
        cp = env.epic("show", prel)
        expect("quality" in cp.stdout and "skipped" in cp.stdout and "None" not in cp.stdout, f"show after: {cp.stdout!r}")
    with tempfile.TemporaryDirectory() as t:  # v1 handoff: no session, no quality/perf blocks, show prints "-"
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        h = rj(parent / "handoff.json")
        h["schema"] = "laiath.epic-handoff/v1"
        h["stages"] = [{k: v for k, v in e.items() if k not in ("session", "skip")} for e in h["stages"] if e["task"]]
        wj(parent / "handoff.json", h)
        for s_ in d.values():
            td = rj(s_ / "task.json")
            td["meta"].pop("session", None)
            wj(s_ / "task.json", td)
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "v1 S1 exit")
        e = rj(parent / "handoff.json")["stages"][0]
        expect(e["status"] == "completed" and "quality" not in e and "perf" not in e, f"v1 entry {e}")
        cp = env.epic("show", prel)
        expect(" - " in cp.stdout and "None" not in cp.stdout, f"v1 show {cp.stdout!r}")
        print("epic skip exit and show ok")


def test_exit_no_smoke_rerun():
    """U-WP30b-5."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), perf_skip=False)
        create(env, prel)
        sd = session_dirs(root, parent)
        q1, p1, q2 = sd[("S1", "quality")], sd[("S1", "perf")], sd[("S2", "quality")]

        def ent():
            return next(e for e in rj(parent / "handoff.json")["stages"] if (e["stage"], e["session"]) == ("S1", "perf"))

        (q1 / "validation-testset.yaml").write_text("schema: validation-testset/v2\n", encoding="utf-8")
        expect(exit_(env, root, q1, "c1").returncode == 0, "S1 quality exit")
        _perf_ready(p1)
        _rec(p1, {"decode": (12, 30)})
        # a missed target needs the recorded user answer before stage-exit (plan C2 rule 2), so the exit proceeds
        (root / "perf-hotspots-decode.md").write_text("## Ranked Hotspot Table\n| 1 | k |\n", encoding="utf-8")
        cp = env.epic("perf-followup", rel(root, p1), "--optimize", "declined", "--quote", "q", "--table",
                      "perf-hotspots-decode.md")
        expect(cp.returncode == 0, f"perf-followup declined: {cp.returncode} {cp.stderr!r}")
        # HG-123: stage-exit re-runs no earlier smoke tier, so the failing S1 quality testset does not block it
        cp = exit_(env, root, p1, "c2", "--known-limit", "lim", exit_code=1)
        e = ent()
        expect(cp.returncode == 0 and e["status"] == "completed" and base_of(q2) == "c2"
               and e["smoke_rerun"] == {"result": "skipped", "cases": []}
               and e["known_limits"].count("lim") == 1
               and sum(x.startswith("perf shortfall") for x in e["known_limits"]) == 1, f"exit {cp.returncode} {e}")
        expect(not [x for x in _log(env) if x.startswith("run")], f"run call in {_log(env)}")
        print("epic exit no smoke re-run ok")


def path_scope():
    def score(e):
        return {"rows": [{"row": r, "engine": e, "kernel": 1} for r in
                         ("basic_ar", "spec_decode", "prefix_cache", "concurrency", "offload", "kv_cache",
                          "modality", "extra")]}
    road = [
        {"id": "S1", "title": "AR path", "depends_on": [], "exit_criteria": ["ar ok"], "capabilities": [],
         "path": "ar", "path_parts": ["ar"], "score": score(2)},
        {"id": "S2", "title": "Spec solo", "depends_on": ["S1"], "exit_criteria": ["spec ok"], "capabilities": [],
         "path": "spec_solo", "path_parts": ["spec_solo"], "score": score(3)},
        {"id": "S3", "title": "Batch", "depends_on": ["S2"], "exit_criteria": ["batch ok"], "capabilities": [],
         "path": "batch", "path_parts": ["cb_ar", "cb_spec"], "score": score(4)},
    ]
    return {"task_type": "feature-enable", "capabilities_subject": {"kind": "feature", "id": "toy-feat"},
            "feature_modules": ["offload", "kv_cache", "engine", "kernel"], "roadmap": road}


def test_path_prd():
    scope = path_scope()
    parent = Path("toy-epic")
    st = {s["id"]: s for s in scope["roadmap"]}
    q = epic._session_prd(st["S1"], [], parent, scope, None, "quality", "perf child")
    expect("## Path" in q and "- path: ar (AR path) parts: ar" in q, "S1 quality lacks Path line")
    expect("- modules (all land in this stage, never split by module): offload, kv_cache, engine, kernel" in q,
           "modules line")
    expect(q.count("\n| ") == 10, "score table rows (header + 8 + subtotal)")
    expect("| subtotal | 16 | 8 | 24 |" in q and "- score total: 24" in q, "score total")
    expect("fe-path-ar " in q and "fe-path-registry" in q and "fe-path-spec-solo" not in q, "S1 acceptance by part")
    expect("- Enable in this stage: feature toy-feat on path ar (parts: ar)" in q, "path Enable line")
    for h in ("## Enable", "## Acceptance (quality)"):
        expect(h in q, f"heading {h}")
    q3 = epic._session_prd(st["S3"], [], parent, scope, None, "quality", "perf child")
    expect("fe-path-cb-ar" in q3 and "fe-path-cb-spec" in q3 and "fe-path-registry" in q3, "S3 lists both cb entries")
    p2 = epic._session_prd(st["S2"], [], parent, scope, None, "perf", "S2 quality")
    expect("## Path" in p2 and "## Acceptance (perf)" in p2 and "## Quality handoff" in p2, "S2 perf headings")
    expect("- perf-sweep" in p2 and "of roofline" in p2, "perf-sweep roofline suffix")
    line = [ln for ln in p2.splitlines() if ln.startswith("- fe-path-spec-solo-speedup")]
    expect(line and line[0].endswith("ratio pass rule (> 1), not a roofline metric"), f"ratio suffix: {line}")
    expect("roofline; decode_min_tok_s" not in line[0], "ratio line carries roofline suffix")
    m = epic._session_prd({"id": "S9", "title": "m", "capabilities": []}, [], parent, None, None, "quality", "x")
    expect("## Path" not in m, "model stage gained a Path section")
    print("epic path prd ok (Path section, parts acceptance, ratio suffix)")


def test_path_projection():
    scope = path_scope()
    tmp = Path(tempfile.mkdtemp(prefix="epic-path-"))
    try:
        parent = tmp / "parent"
        (parent / "scope").mkdir(parents=True)
        (parent / "scope" / "scope.json").write_text(json.dumps(scope), encoding="utf-8")
        h = {"stages": [{"stage": "S1", "task": "child1", "session": "quality"}]}

        def child(n):
            d = epic.tasks_dir(tmp) / "child1" / "scope"
            d.mkdir(parents=True, exist_ok=True)
            comps = [{"id": f"m{i}", "decision": "include"} for i in range(n)]
            (d / "scope.json").write_text(json.dumps({"components": comps}), encoding="utf-8")
        child(3)
        f = epic.stage_row_findings(parent, h, tmp)
        expect(any("stage-row-drift S1" in x and "3 components for 4 feature modules" in x for x in f), f"drift: {f}")
        child(4)
        f = epic.stage_row_findings(parent, h, tmp)
        expect(not f, f"equal count must not drift: {f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("epic path projection ok (components == feature_modules)")


def test_session_prompts():
    """U2: create writes session-prompts.md; prompts rewrites it byte-identically."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        cp = create(env, prel)
        pf = parent / "session-prompts.md"
        expect(pf.is_file() and "wrote session-prompts.md" in cp.stdout, "create did not write session-prompts.md")
        text = pf.read_text(encoding="utf-8")
        expect("continue stage-by-stage in the current conversation" in text, "in-conversation mode missing in session-prompts.md")
        h = rj(parent / "handoff.json")
        kids = [e for e in h["stages"] if e["task"] is not None]
        expect(len(kids) < len(h["stages"]), "fixture lacks a perf skip entry")
        heads = re.findall(r"^## Session (\d+)/(\d+): ", text, re.M)
        expect(heads == [(str(i), str(len(kids))) for i in range(1, len(kids) + 1)], f"session headings {heads}")
        for e in kids:
            # C5 prompt names the child on the context, start and stage-exit lines
            expect(text.count(f".laiath/tasks/{e['task']}`") >= 2
                   and text.count(f".laiath/tasks/{e['task']} --commit <sha>`") >= 1, f"prompt of {e['task']} missing")
        for blk in text.split("```text")[1:]:
            expect(blk.index("epic.py context") < blk.index("task.py start"), "context line not before start line")
        pf.write_text("stale", encoding="utf-8")
        cp = env.epic("prompts", prel)
        expect(cp.returncode == 0, f"prompts: {cp.stderr}")
        expect(pf.read_bytes() == text.encode("utf-8"), "prompts rewrite not byte-identical")
        h["stages"] = []
        wj(parent / "handoff.json", h)
        expect(env.epic("prompts", prel).returncode == 1, "prompts without stages must exit 1")
        print("epic session-prompts ok")


def _mtimes(root: Path):
    # HOOK-CHANGE-TRIAGE 2026-12-20 epic._perf_verdict (STAB-2) imports gpu_target -> pr_run_env lazily and Python writes
    # its __pycache__ .pyc into the sandbox; interpreter bytecode is not a file `show` wrote. verdict: TEST-WRONG
    return {p.as_posix(): p.stat().st_mtime_ns for p in root.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(root).parts
            and "__pycache__" not in p.relative_to(root).parts}


def test_context():
    """WP3b2.U1: context exit codes, output order, writes nothing."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        expect(env.epic("context", prel).returncode == 1, "context on the parent must exit 1")
        cp = env.epic("context", rel(root, d["S2"]))
        expect(cp.returncode == 3 and "STAGE-IO S6" in cp.stdout, f"S2 before S1 exit: {cp.returncode} {cp.stdout!r}")
        (d["S1"] / "validation-testset.yaml").write_text("schema: validation-testset/v2\n", encoding="utf-8")
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "S1 exit")
        before = _mtimes(root)
        cp = env.epic("context", rel(root, d["S2"]))
        expect(cp.returncode == 0, f"context S2: {cp.returncode} {cp.stderr}")
        out = cp.stdout
        i_s6, i_flow, i_ctx = out.find("STAGE-IO S6"), out.find("Stage session flow:"), out.find("Stage S2 of epic")
        expect(0 <= i_s6 < i_flow < i_ctx, f"output order {i_s6} {i_flow} {i_ctx}")
        expect(out[i_flow:].splitlines()[1].startswith("scope (stage-projection"), "first flow line")
        i_exit = out.find("epic.py stage-exit", i_flow)
        expect(i_exit >= 0 and "duration_s" in out[i_exit:] and "cost_usd" in out[i_exit:], "PR cost flow line after stage-exit")
        expect(_mtimes(root) == before, "context changed a file")
        sp = parent / "scope" / "scope.json"
        sp.write_text("{not json", encoding="utf-8")
        cp = env.epic("context", rel(root, d["S2"]))
        expect(cp.returncode == 4 and "could not be rendered" in cp.stderr, f"corrupt scope: {cp.returncode} {cp.stderr!r}")
        print("epic context ok")


def test_context_perf_flow():
    """WP2.U1: perf child context carries the perf offer flow line; the quality child's does not."""
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t), perf_skip=False)
        commit(root)  # HEAD for the parent base commit S1 quality consumes (as test_sessions_create)
        create(env, prel)
        sd = session_dirs(root, parent)
        q1, p1 = sd[("S1", "quality")], sd[("S1", "perf")]
        wj(q1 / "validation-status.json", {"summary": {"gate_clear": True, "total_cases": 4}})
        expect(exit_(env, root, q1, "c1").returncode == 0, "S1 quality exit")
        cq = env.epic("context", rel(root, q1))
        expect(cq.returncode == 0 and "perf offer:" not in cq.stdout and "perf loop" not in cq.stdout,
               f"quality context {cq.returncode}")
        cp = env.epic("context", rel(root, p1))
        expect(cp.returncode == 0, f"perf context {cp.returncode} {cp.stderr}")
        out = cp.stdout
        line = next((ln for ln in out.splitlines() if ln.startswith("perf loop (per point):")), "")
        expect(line, "perf context lacks the perf loop line")
        expect("perf offer:" not in out, "old perf offer line still printed")
        expect(out.index("check gate") < out.index("perf loop (per point):") < out.index("epic.py stage-exit"),
               "perf loop line position")
        qrel = f".laiath/tasks/{q1.name}"
        needles = ["--run-result", "Build+ULT", f"run {rel(root, p1)} --stale", "next round", "check gate"]
        expect(qrel not in line, line)
        pos = [line.find(n) for n in needles]
        expect(all(x >= 0 for x in pos) and pos == sorted(pos), f"perf offer line order {pos} in {line!r}")
        print("epic context perf flow ok")


def _mt_me(s):
    s["task_type"] = "model-enable"


def _toy_plan(parent: Path) -> dict:
    """Unenriched epic plan over the toy roadmap: every mandatory item runs at S3, `heavy-x` is deferred S1 -> S3."""
    import epic_tests
    scope = rj(parent / "scope" / "scope.json")
    caps = {r["id"]: r["capabilities"] for r in scope["roadmap"]}
    sess = [{"k": i + 1, "stage": sid, "session": "quality", "caps": caps[sid], "title": f"{sid} t", "goal": "g",
             "tests": {"tiers": ["tier0"], "run": [], "defer": []}} for i, sid in enumerate(("S1", "S2", "S3"))]
    plan = {"schema": "laiath.epic-plan/v1", "epic": parent.name, "title": "toy", "task_type": "model-enable",
            "items": [{"id": "heavy-x", "title": "heavy"}], "sessions": sess}
    mand = [m["item"] for m in epic_tests.mandatory_set(plan, "model-enable", scope)]
    sess[2]["tests"] = {"tiers": ["tier0", "tier1"], "run": mand + ["heavy-x"], "defer": []}
    first = {m["item"]: m["first"] for m in epic_tests.mandatory_set(plan, "model-enable", scope)}
    for s_ in sess[:2]:  # a bound item runs at its owning session (the first one that names it)
        s_["tests"]["run"] = [it for it in mand if first[it] == f"{s_['stage']}/{s_['session']}"]
    sess[0]["tests"]["defer"] = [{"item": "heavy-x", "to": "S3/quality", "light": "run"}]
    return plan


def _epic_fixture(t, enrich=True):
    env, root, parent, prel = new_epic(Path(t), mutate_scope=_mt_me)
    pf = parent / "epic-plan.json"
    wj(pf, _toy_plan(parent))
    if enrich:
        cp = env.epic("validate-plan", prel, "--enrich")
        expect(cp.returncode == 0, f"enrich: {cp.stdout} {cp.stderr}")
    return env, root, parent, prel, pf


def test_create_test_scope():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        create(env, prel)
        d = stage_dirs(root, parent)
        sess = rj(parent / "epic-sessions.json")
        expect(sess == {"1": rel(root, d["S1"]), "2": rel(root, d["S2"]), "3": rel(root, d["S3"])}, f"sessions {sess}")
        for k, sid in ((1, "S1"), (2, "S2"), (3, "S3")):
            m = rj(d[sid] / "task.json")["meta"]["epic_tests"]
            expect(m["k"] == k and m["stage"] == sid and m["final"] == (k == 3), f"meta {sid} {m}")
            expect(m["tests_file"] == f"{prel}/epic-tests.json" and m["plan_file"] == f"{prel}/epic-plan.json",
                   f"files {sid} {m}")
        m1 = rj(d["S1"] / "task.json")["meta"]["epic_tests"]
        expect(m1["tiers"] == ["tier0"] and m1["run"] and m1["defer"][0]["item"] == "heavy-x", f"S1 meta {m1}")
        s1_line = f"Test scope: tiers=tier0; run={','.join(m1['run'])}; deferred=heavy-x->S3/quality"
        p1 = (d["S1"] / "prd.md").read_text(encoding="utf-8")
        p3 = (d["S3"] / "prd.md").read_text(encoding="utf-8")
        expect(p1.index("## Test scope") < p1.index("On exit run"), "prd Test scope before the exit line")
        expect("heavy-x -> S3/quality (light: run)" in p1, "prd lacks the deferred item")
        expect("epic.py tests" in p3 and "--final --write" in p3 and "--final" not in p1, "final-stage line")
        pr = (parent / "session-prompts.md").read_text(encoding="utf-8")
        expect(s1_line in pr, "prompt lacks Test scope line")
        ctx = epic.render_stage_context(d["S1"])
        expect(s1_line in ctx, "context lacks Test scope")
        print("epic create test scope ok")


def test_validate_plan_findings():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t, enrich=False)
        cp = env.epic("validate-plan", prel)
        expect(cp.returncode == 1 and "plan-unenriched" in cp.stdout, f"plain unenriched {cp.returncode} {cp.stdout}")
        expect("plan_sha" not in rj(pf), "plain run wrote the plan")
        plan = rj(pf)
        plan["sessions"][0]["tests"]["defer"][0]["to"] = "S9/quality"
        wj(pf, plan)
        cp = env.epic("validate-plan", prel, "--enrich")
        expect(cp.returncode == 1 and "defer-target" in cp.stdout, f"enrich defer-target {cp.stdout}")
        expect("plan_sha" not in rj(pf), "failed --enrich wrote the plan")
        print("epic validate-plan findings ok")


def test_validate_plan_enrich_in_place():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        plan = rj(pf)
        for k in ("parent", "plan_sha", "mandatory", "mandatory_sha"):
            expect(k in plan, f"enriched plan lacks {k}")
        expect(plan["parent"] == prel, f"parent {plan['parent']}")
        cp = env.epic("validate-plan", prel)
        expect(cp.returncode == 0, f"second plain run {cp.stdout} {cp.stderr}")
        cp = env.epic("validate-plan", str(pf))
        expect(cp.returncode == 0, f"plain run on the file {cp.stdout} {cp.stderr}")
        print("epic validate-plan enrich ok")


def test_validate_plan_hand_edit_drift():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        plan = rj(pf)
        plan["sessions"][0]["goal"] = "edited by hand"
        wj(pf, plan)
        cp = env.epic("validate-plan", prel)
        expect(cp.returncode == 1 and "mandatory-drift" in cp.stdout, f"hand edit {cp.returncode} {cp.stdout}")
        print("epic validate-plan hand edit ok")


def test_validate_stage_tests_drift():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        create(env, prel)
        cp = env.epic("validate", prel)
        expect(cp.returncode == 0, f"validate after create: {cp.stderr}")
        d = stage_dirs(root, parent)
        td = rj(d["S2"] / "task.json")
        td["meta"]["epic_tests"]["run"] = ["zzz-hand-edit"]
        wj(d["S2"] / "task.json", td)
        cp = env.epic("validate", prel)
        expect(cp.returncode == 1 and "stage-tests-drift S2/quality" in cp.stderr, f"drift {cp.returncode} {cp.stderr}")
        print("epic validate stage-tests-drift ok")


def _bound_child(d):
    """(stage id, task.json path, task.json) of the first child whose meta.epic_tests carries a non-empty `bound`."""
    for sid in sorted(d):
        tp = d[sid] / "task.json"
        if rj(tp)["meta"]["epic_tests"].get("bound"):
            return sid, tp, rj(tp)
    return None, None, None


def test_validate_legacy_meta_no_bound():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        create(env, prel)
        d = stage_dirs(root, parent)
        sid, tp, td = _bound_child(d)
        expect(sid is not None, "a child with meta.epic_tests.bound exists (RT-45)")
        del td["meta"]["epic_tests"]["bound"]
        wj(tp, td)
        cp = env.epic("validate", prel)
        expect(cp.returncode == 0 and "stage-tests-drift" not in cp.stderr + cp.stdout,
               f"legacy meta without bound: {cp.returncode} {cp.stderr}")
        td["meta"]["epic_tests"]["bound"] = ["zzz"]
        wj(tp, td)
        cp = env.epic("validate", prel)
        expect(cp.returncode == 1 and "stage-tests-drift" in cp.stderr, f"changed bound drifts: {cp.returncode} {cp.stderr}")
        print("epic validate legacy bound ok")


def test_child_lint_bound_light():
    import validation_lint
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        create(env, prel)
        d = stage_dirs(root, parent)
        sid, tp, td = _bound_child(d)
        expect(sid is not None, "a child with meta.epic_tests.bound exists")
        item = td["meta"]["epic_tests"]["bound"][0]
        import yaml

        def rules(epic_items, cases):
            ts = {"schema": "validation-testset/v2", "epic_items": epic_items, "cases": cases}
            (d[sid] / "validation-testset.yaml").write_text(yaml.safe_dump(ts), encoding="utf-8")
            errs, _w = validation_lint.lint_testset(yaml.safe_load((d[sid] / "validation-testset.yaml").read_text(encoding="utf-8")),
                                                    task_dir=d[sid])
            return [e[0] for e in errs]
        c1 = {"id": "C1", "rung": "canary"}
        expect("epic-bound-light" in rules({item: ["C1"]}, [c1]), "bound item mapped to only a light case is refused")
        c2 = {"id": "C2", "rung": "full"}
        expect("epic-bound-light" not in rules({item: ["C1", "C2"]}, [c1, c2]), "a full case beside the light one clears it")
        print("epic child lint bound light ok")


def test_validate_plan_exit_codes():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        expect(env.epic("validate-plan", prel).returncode == 0, "enriched plan exit 0")
        plan = rj(pf)
        plan["sessions"][1]["tests"]["tiers"] = ["tier1"]
        wj(pf, plan)
        cp = env.epic("validate-plan", prel, "--enrich")
        expect(cp.returncode == 1 and "tier0-missing" in cp.stdout, f"tier0-missing {cp.stdout}")
        cp = env.epic("validate-plan", f"{prel}/nope.json")
        expect(cp.returncode == 1, f"missing file exit {cp.returncode}")
        print("epic validate-plan exit codes ok")


def test_validate_v1_handoff_finding():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        create(env, prel)
        h = rj(parent / "handoff.json")
        h["schema"] = "laiath.epic-handoff/v1"
        wj(parent / "handoff.json", h)
        cp = env.epic("validate", prel)
        expect(cp.returncode == 1 and "plan-schema: epic-plan.json needs a v2 handoff" in cp.stderr,
               f"v1 handoff {cp.returncode} {cp.stderr}")
        print("epic validate v1 handoff ok")


def test_attach_parent_present():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        cp = env.task("create", "Att", "--slug", "att", "--assignee", "tester")
        expect(cp.returncode == 0, f"task create {cp.stderr}")
        task = cp.stdout.strip().splitlines()[-1]
        cp = env.epic("attach", task, "--plan", f"{prel}/epic-plan.json", "--k", "2")
        expect(cp.returncode == 0, f"attach {cp.stdout} {cp.stderr}")
        m = rj(root / task / "task.json")["meta"]["epic_tests"]
        expect(m["k"] == 2 and m["stage"] == "S2" and m["plan_file"] == f"{prel}/epic-plan.json", f"meta {m}")
        expect(m["tests_file"] == f"{prel}/epic-tests.json", f"tests_file {m['tests_file']}")
        expect(rj(parent / "epic-sessions.json") == {"2": task}, "epic-sessions.json")
        cp = env.epic("attach", task, "--plan", f"{prel}/epic-plan.json", "--k", "9")
        expect(cp.returncode == 1, f"bad k exit {cp.returncode}")
        print("epic attach parent present ok")


def test_attach_bound_deferred_refused():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        plan = rj(pf)
        it = next(m["item"] for m in plan["mandatory"] if m.get("bind") != "deferrable")
        s1, s2 = plan["sessions"][0]["tests"], plan["sessions"][1]["tests"]
        s1["run"] = [x for x in s1["run"] if x != it]
        s1["defer"].append({"item": it, "to": "S2/quality", "light": "run"})
        s2["run"] = s2["run"] + [it]
        copy = root / "scratch" / "plan.json"
        copy.parent.mkdir()
        wj(copy, plan)
        cp = env.task("create", "Att", "--slug", "att", "--assignee", "tester")
        expect(cp.returncode == 0, f"task create {cp.stderr}")
        task = cp.stdout.strip().splitlines()[-1]
        before = (root / task / "task.json").read_bytes()
        cp = env.epic("attach", task, "--plan", "scratch/plan.json", "--k", "1")
        expect(cp.returncode == 1 and "epic attach: bound-deferred" in cp.stderr, f"attach {cp.returncode} {cp.stderr}")
        expect((root / task / "task.json").read_bytes() == before, "refused attach changed task.json")
        print("epic attach bound refused ok")


def test_attach_parent_absent():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, pf = _epic_fixture(t)
        plan = rj(pf)
        plan["parent"] = ".laiath/tasks/no-such-parent"
        copy = root / "scratch" / "plan.json"
        copy.parent.mkdir()
        wj(copy, plan)
        cp = env.task("create", "Att", "--slug", "att", "--assignee", "tester")
        expect(cp.returncode == 0, f"task create {cp.stderr}")
        task = cp.stdout.strip().splitlines()[-1]
        cp = env.epic("attach", task, "--plan", "scratch/plan.json", "--k", "1")
        expect(cp.returncode == 0, f"attach {cp.stdout} {cp.stderr}")
        m = rj(root / task / "task.json")["meta"]["epic_tests"]
        expect(m["tests_file"] == f"{task}/epic-tests.json" and m["plan_file"] == "scratch/plan.json", f"meta {m}")
        expect(not (parent / "epic-sessions.json").exists(), "attach wrote the parent sessions file")
        expect(not (root / ".laiath" / "tasks" / "no-such-parent").exists(), "attach created the absent parent")
        print("epic attach parent absent ok")


def _tests_fixture(t):
    """Created toy epic; the S3 holder maps every mandatory item and heavy-x to one case (c0, c1, ...); one commit."""
    env, root, parent, prel, pf = _epic_fixture(t)
    create(env, prel)
    d = stage_dirs(root, parent)
    items = [m["item"] for m in rj(pf)["mandatory"]] + ["heavy-x"]
    cmap = {it: [f"c{i}"] for i, it in enumerate(items)}
    (d["S3"] / "validation-testset.yaml").write_text(
        "schema: validation-testset/v2\nepic_items: " + json.dumps(cmap) + "\n", encoding="utf-8")
    plan = rj(pf)
    for sid in ("S1", "S2"):  # the holders own their bound items (case ids distinct from S3's)
        own = [m["item"] for m in plan["mandatory"] if m.get("bind") != "deferrable" and m["first"].startswith(sid + "/")]
        omap = {it: [f"{sid.lower()}c{i}"] for i, it in enumerate(own)}
        (d[sid] / "validation-testset.yaml").write_text(
            "schema: validation-testset/v2\nepic_items: " + json.dumps(omap) + "\n", encoding="utf-8")
    head = commit(root)
    for sid in ("S1", "S2"):
        omap = _holder_items(d[sid])
        _s3_status(d[sid], omap, head, {it: "pass" for it in omap})
    return env, root, parent, prel, d, items, cmap, head


def _holder_items(dd):
    import yaml
    return yaml.safe_load((dd / "validation-testset.yaml").read_text(encoding="utf-8"))["epic_items"]


def _s3_status(d3, cmap, head, states):
    """states: item -> pass | stale | fail | None (no entry: unrun)."""
    ents = []
    for it, cs in cmap.items():
        s = states.get(it)
        if s is None:
            continue
        ents.append({"id": cs[0], "state": "stale" if s == "stale" else "fresh",
                     "last_outcome": "FAIL" if s == "fail" else "PASS", "fresh_pass_count": 1, "passes_needed": 1})
    wj(d3 / "validation-status.json", {"head_commit": head, "taxonomy": {"u": {"x": ents}}})


def _log(env):
    return env.log.read_text(encoding="utf-8").splitlines() if env.log.is_file() else []


def _with_run_exit(n):
    os.environ["STUB_EXIT_RUN"] = str(n)


def test_tests_json_states():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        cyc = ["pass", "stale", "fail"]
        states = {it: cyc[i % 3] for i, it in enumerate(items[:-1])}
        _s3_status(d["S3"], cmap, head, states)
        cp = env.epic("tests", prel, "--json")
        expect(cp.returncode == 0, f"tests --json {cp.returncode} {cp.stderr}")
        out = json.loads(cp.stdout)
        expect(out["schema"] == "laiath.epic-tests/v1" and out["head"] == head and out["accepted"] is False, f"head {out}")
        got = {m["item"]: m["state"] for m in out["mandatory"]}
        expect(got == states, f"mandatory states {got} != {states}")
        expect("heavy-x" in out["unrun"], f"unrun {out['unrun']}")
        expect(not (parent / "epic-tests.json").exists(), "read-only run wrote epic-tests.json")
        expect(not [x for x in _log(env) if x.startswith(("run", "build"))], "read-only run called validation_status")
        print("epic tests json states ok")


def test_tests_sessions_fallback():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        _s3_status(d["S3"], cmap, head, {it: "pass" for it in items})
        sc = root / "scratch"
        sc.mkdir()
        shutil.copy(parent / "epic-plan.json", sc / "plan.json")
        shutil.copy(parent / "epic-sessions.json", sc / "sessions.json")
        cp = env.epic("tests", "--plan", "scratch/plan.json", "--sessions", "scratch/sessions.json", "--write",
                      "--out", "scratch/out.json")
        expect(cp.returncode == 0, f"fallback {cp.returncode} {cp.stderr}")
        out = rj(sc / "out.json")
        expect(out["schema"] == "laiath.epic-tests/v1" and out["accepted"] is True, f"out {out}")
        expect(not (parent / "epic-tests.json").exists(), "fallback wrote the parent file")
        cp = env.epic("tests", "--plan", "scratch/plan.json", "--sessions", "scratch/sessions.json", "--write")
        expect(cp.returncode == 1, f"--write without --out exit {cp.returncode}")
        print("epic tests sessions fallback ok")


def test_stage_exit_tests_json():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        expect(exit_(env, root, d["S1"], "c1").returncode == 0, "S1 exit")
        out = rj(parent / "epic-tests.json")
        expect(out["schema"] == "laiath.epic-tests/v1" and out["accepted"] is False, f"S1 tests file {out}")
        print("epic stage-exit tests json ok")


def test_stage_exit_bound_refused():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        omap = _holder_items(d["S1"])
        item = sorted(omap)[0]
        _s3_status(d["S1"], omap, head, {it: ("fail" if it == item else "pass") for it in omap})
        snap = {p: p.read_bytes() for p in (parent / "handoff.json", parent / "epic-sessions.json", d["S1"] / "task.json")
                if p.is_file()}
        cp = exit_(env, root, d["S1"], "c1")
        expect(cp.returncode == 1 and "bound items not passing" in cp.stderr and f"{item}=fail" in cp.stderr,
               f"bound refused {cp.returncode} {cp.stderr}")
        expect(all(p.read_bytes() == b for p, b in snap.items()), "refused exit changed handoff, sessions or task.json")
        expect((parent / "epic-tests.json").is_file(), "epic-tests.json not written")
        _s3_status(d["S1"], omap, head, {it: "pass" for it in omap})
        cp = exit_(env, root, d["S1"], "c1")
        expect(cp.returncode == 0, f"re-run after PASS {cp.returncode} {cp.stderr}")
        print("epic stage-exit bound refused ok")


def test_stage_exit_final_refused():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        expect(exit_(env, root, d["S1"], "c1").returncode == 0 and exit_(env, root, d["S2"], "c2").returncode == 0,
               "S1, S2 exit")
        _s3_status(d["S3"], cmap, head, {it: ("fail" if i == 0 else "pass") for i, it in enumerate(items)})
        snap = {p: p.read_bytes() for p in (parent / "handoff.json", d["S3"] / "task.json")}
        _with_run_exit(1)
        try:
            cp = exit_(env, root, d["S3"], head)
        finally:
            os.environ.pop("STUB_EXIT_RUN", None)
        expect(cp.returncode == 1 and "refused" in cp.stderr and "not accepted" in cp.stderr, f"final {cp.returncode} {cp.stderr}")
        expect(all(p.read_bytes() == b for p, b in snap.items()), "refused final exit changed handoff or task.json")
        expect(rj(parent / "epic-tests.json")["accepted"] is False, "epic-tests.json accepted")
        print("epic stage-exit final refused ok")


def test_stage_exit_final_ok():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        expect(exit_(env, root, d["S1"], "c1").returncode == 0 and exit_(env, root, d["S2"], "c2").returncode == 0,
               "S1, S2 exit")
        _s3_status(d["S3"], cmap, head, {it: "pass" for it in items})
        cp = exit_(env, root, d["S3"], head)
        expect(cp.returncode == 0, f"final ok {cp.returncode} {cp.stderr}")
        out = rj(parent / "epic-tests.json")
        expect(out["accepted"] is True and out["head"] == head, f"tests file {out}")
        # stage-exit runs no validation_status run (no smoke re-run, and the final check runs none)
        expect(not [x for x in _log(env) if x.startswith("run")],
               f"run call in {_log(env)}")
        expect(rj(d["S3"] / "task.json")["status"] == "completed", "S3 not completed")
        print("epic stage-exit final ok")


_STUB_MONITOR = '''import sys
from pathlib import Path
argv = sys.argv[1:]
log = Path(argv[argv.index("--repo") + 1]) / "stub_argv.txt"
with log.open("a", encoding="utf-8") as f:
    f.write(" ".join(argv) + "\\n")
if STUB_FAIL:
    print("boom line", file=sys.stderr)
    sys.exit(1)
n = len(log.read_text(encoding="utf-8").splitlines())
Path(argv[argv.index("--out") + 1]).write_text("<html>finish %d</html>" % n, encoding="utf-8")
'''


def _write_stub_monitor(root, fail):
    sd = root / "skills" / "governance" / "harness-monitor" / "scripts"
    sd.mkdir(parents=True)
    (sd / "local_monitor.py").write_text(_STUB_MONITOR.replace("STUB_FAIL", "True" if fail else "False"),
                                         encoding="utf-8")


def test_stage_exit_finish_page():
    import zipfile
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        _write_stub_monitor(root, fail=False)
        cp = exit_(env, root, d["S1"], "c1")
        expect(cp.returncode == 0, f"S1 exit {cp.returncode} {cp.stderr}")
        html = d["S1"] / "monitor-final" / "index.html"
        expect(html.read_text(encoding="utf-8") == "<html>finish 1</html>", "index.html content")
        with zipfile.ZipFile(d["S1"] / "monitor-final" / "monitor-final.zip") as z:
            expect(z.namelist() == ["index.html"], f"zip members {z.namelist()}")
            expect(z.read("index.html") == html.read_bytes(), "zip member content")
        argv = (root / "stub_argv.txt").read_text(encoding="utf-8").splitlines()[0]
        expect("--once" in argv and "--single-file" in argv and f"--task {prel}" in argv, f"argv {argv}")
        expect("finish page" in cp.stderr, f"stderr note {cp.stderr}")
        expect("finish page" not in cp.stdout, f"stdout carries the note {cp.stdout}")
        cp = exit_(env, root, d["S2"], "c2")
        expect(cp.returncode == 0, f"S2 exit {cp.returncode} {cp.stderr}")
        expect((d["S2"] / "monitor-final" / "index.html").read_text(encoding="utf-8") == "<html>finish 2</html>", "S2 page not in its own folder")
        expect(html.read_text(encoding="utf-8") == "<html>finish 1</html>", "S1 page overwritten")
        print("epic stage-exit finish page ok")


def test_stage_exit_finish_page_fails_soft():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        _write_stub_monitor(root, fail=True)
        cp = exit_(env, root, d["S1"], "c1")
        expect(cp.returncode == 0, f"S1 exit {cp.returncode} {cp.stderr}")
        expect("warning: finish page not rendered: local_monitor exit 1" in cp.stderr, f"stderr {cp.stderr}")
        expect(not (d["S1"] / "monitor-final" / "monitor-final.zip").exists(), "zip written on failure")
        expect(rj(d["S1"] / "task.json")["status"] == "completed", "S1 task.json not completed")
        ents = [e for e in rj(parent / "handoff.json")["stages"]
                if e.get("stage") == "S1" and e.get("session") == "quality"]
        expect(len(ents) == 1 and ents[0]["status"] == "completed", f"handoff entries {ents}")
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        cp = exit_(env, root, d["S1"], "c1")
        expect(cp.returncode == 0, f"no-stub exit {cp.returncode} {cp.stderr}")
        expect("finish page not rendered: script missing" in cp.stderr, f"stderr {cp.stderr}")
        print("epic stage-exit finish page fails soft ok")


def test_final_selects_failed():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        _s3_status(d["S3"], cmap, head, {it: ("fail" if i == 0 else "pass") for i, it in enumerate(items)})
        _with_run_exit(1)
        try:
            cp = env.epic("tests", prel, "--final", "--json")
        finally:
            os.environ.pop("STUB_EXIT_RUN", None)
        expect(cp.returncode == 1, f"exit {cp.returncode} {cp.stderr}")
        expect(json.loads(cp.stdout)["accepted"] is False, "accepted")
        log = _log(env)
        expect(f"run {rel(root, d['S3'])} c0" in log and not [x for x in log if "--stale" in x], f"log {log}")
        print("epic tests final selects failed ok")


def test_final_rebuilds_self():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel, d, items, cmap, head = _tests_fixture(t)
        _s3_status(d["S3"], cmap, head, {it: "pass" for it in items})
        cp = env.epic("tests", prel, "--final", "--write")
        expect(cp.returncode == 0, f"final write {cp.returncode} {cp.stderr}")
        expect(rj(parent / "epic-tests.json")["accepted"] is True, "tests file not accepted")
        log = _log(env)
        expect(log and log[-1] == f"build {rel(root, d['S3'])}", f"last log line {log}")
        print("epic tests final rebuilds self ok")


def test_legacy_epic_unchanged():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, prel = new_epic(Path(t))
        create(env, prel)
        d = stage_dirs(root, parent)
        expect(not (parent / "epic-sessions.json").exists(), "legacy epic wrote epic-sessions.json")
        for sid, dd in d.items():
            expect("epic_tests" not in rj(dd / "task.json")["meta"], f"{sid} meta.epic_tests")
            expect("Test scope" not in (dd / "prd.md").read_text(encoding="utf-8"), f"{sid} prd Test scope")
        expect("Test scope" not in (parent / "session-prompts.md").read_text(encoding="utf-8"), "prompts Test scope")
        expect("Test scope" not in epic.render_stage_context(d["S1"]), "context Test scope")
        expect(env.epic("validate", prel).returncode == 0, "legacy validate")
        print("epic legacy unchanged ok")


def test_next_metric_priority():
    """WP-H R4: priority beats a lower pct; absent keeps the pct order; _perf_verdict rows carry priority."""
    def perf(*rows):
        return {"met": False, "metrics": [dict(id=i, pct=p, **({"priority": pr} if pr is not None else {}))
                                          for i, p, pr in rows]}
    nxt = epic._next_metric(perf(("decode", 70.0, 1), ("prefill", 20.0, 2)), [])
    expect(nxt == 0, f"priority 1 beats a lower pct: {nxt}")
    nxt = epic._next_metric(perf(("decode", 70.0, 1), ("prefill", 20.0, 2)), [{"metric": "decode"}])
    expect(nxt == 1, f"visited priority-1 metric is skipped: {nxt}")
    nxt = epic._next_metric(perf(("decode", 70.0, None), ("prefill", 20.0, None)), [])
    expect(nxt == 1, f"no priority keeps the lowest-pct order: {nxt}")
    nxt = epic._next_metric(perf(("decode", 70.0, None), ("prefill", 70.0, None)), [])
    expect(nxt == 0, f"no priority tie keeps file order: {nxt}")
    nxt = epic._next_metric(perf(("decode", 70.0, None), ("prefill", 20.0, 5)), [])
    expect(nxt == 1, f"a set priority sorts before an unset one: {nxt}")

    # loop early exit (2026-12-03): a miss revisits unmet points; cap 10 rounds; plateau = 3 rounds without a gain
    miss = {"met": False, "metrics": [{"id": "decode", "pct": 50.0, "met": False, "measured": 10.0},
                                      {"id": "prefill", "pct": 70.0, "met": True, "measured": 70.0}]}
    vis = [{"metric": "decode", "optimize": "next"}, {"metric": "prefill", "optimize": "next"}]
    expect(epic._next_metric(miss, vis) == 0, "miss: the unmet point is offered again")
    expect(epic._next_metric(dict(miss, met=True), vis) is None, "met: every point once, then exhausted")

    def runr(before, after, metric="decode", state="integrated"):
        return {"metric": metric, "optimize": "run",
                "run": {"state": state, "before": [{"id": metric, "measured": before}],
                        "after": None if after is None else [{"id": metric, "measured": after}]}}
    expect(epic._loop_state([runr(10, 10)] * 2, 0, miss) == "open", "two flat rounds: open")
    expect(epic._loop_state([runr(10, 10)] * 3, 0, miss) == "plateau", "three flat rounds: plateau")
    expect(epic._loop_state([runr(10, 10.04)] * 3, 0, miss) == "plateau", "gain under 0.5% is no gain")
    expect(epic._loop_state([runr(10, 10), runr(10, 11), runr(11, 11)], 0, miss) == "open", "a gain resets the run")
    expect(epic._loop_state([runr(10, 10), {"metric": "decode", "optimize": "next"}, runr(10, 10)], 0, miss)
           == "plateau", "a next round is a round without a gain")
    cur = {"met": False, "metrics": [{"id": "decode", "pct": 50.0, "met": False, "measured": 12.0}]}
    expect(epic._loop_state([runr(10, 10), runr(10, 10), runr(10, None)], 0, cur) == "open",
           "the closed last round is judged on the current measurement")
    expect(epic._loop_state([runr(10, 10), runr(10, 10), runr(10, None, state="pending")], 0, miss)
           == "awaiting-run-result", "pending is not judged")
    ten = [runr(10, 11 + i, "decode") for i in range(5)] + [runr(10, 11 + i, "prefill") for i in range(5)]
    expect(epic._loop_state(ten, 0, miss) == "capped", "5 decode + 5 prefill rounds: capped")
    expect(epic._loop_state(ten[:9], 0, miss) == "open", "9 rounds with gains: open")
    dec5 = [runr(10, 11 + i, "decode") for i in range(5)]
    expect(epic._loop_state(dec5, 1, miss) == "open", "5 decode rounds alone do not cap the loop")
    expect(epic._next_metric(miss, dec5) == 1, "a decode phase at its cap offers only prefill points")

    # user extension (2026-12-04): --extend re-opens a finished loop, +1 round per phase, judged from its round
    ext1 = {"n": 1, "start": len(ten)}
    expect(epic._loop_state(ten, 0, miss, ext1) == "open", "an extension re-opens a capped loop")
    expect(epic._phase_cap("decode", ext1) == 6 and epic._phase_cap("prefill") == 5, "cap + extensions")
    flat = [runr(10, 10)] * 3
    expect(epic._loop_state(flat, 0, miss, {"n": 1, "start": 3}) == "open", "plateau is judged after the extension")
    stop = [{"metric": "decode", "optimize": "declined"}]
    expect(epic._loop_state(stop, 0, miss) == "stopped"
           and epic._loop_state(stop, 0, miss, {"n": 1, "start": 1}) == "open", "an extension re-opens a stop")
    met2 = dict(miss, met=True)
    expect(epic._next_metric(met2, vis, {"n": 1, "start": 2}) == 0, "after an extension every point is offered again")
    expect(epic._ext_of({"rounds": [], "extensions": [{"from_round": 4}, {"from_round": 7}]}) == {"n": 2, "start": 7},
           "extensions counted, latest start")
    rep_perf = {"met": False, "metrics": [
        {"id": "decode-4k", "pct": 74.1, "met": False, "measured": 291.4, "bound": 393.2, "min": 314.56,
         "unit": "tok/s"},
        {"id": "prefill-4k", "pct": 63.0, "met": True, "measured": 13770.0, "bound": 21852.0, "min": 13111.2,
         "unit": "tok/s"}]}
    rep = epic._exit_report(rep_perf, "capped", ".laiath/tasks/x")
    expect(rep[0] == "EXIT-REPORT decode-4k: 74.1% of roofline (measured 291.4 tok/s, roofline 393.2 tok/s with "
                     "penalty), target 80% - missed; wall: unknown (no sensors or old log)", rep[0])
    expect(rep[1] == "EXIT-REPORT prefill-4k: 63% of roofline (measured 1.377e+04 tok/s, roofline 2.185e+04 tok/s "
                     "with penalty), target 60% - met; wall: unknown (no sensors or old log)", rep[1])
    # STAB-3c: the wall state of the latest PASS record rides on the point line
    wl = epic._exit_report(dict(rep_perf, metrics=[dict(rep_perf["metrics"][0], wall={
        "v": 1, "state": "filtered", "power": 2, "thermal": 1, "excluded": 3, "retried": 0, "clean": 6,
        "requests": 9})]), "capped", "t")[0]
    expect(wl.endswith("target 80% - missed; wall: filtered (3 requests excluded: 2p/1t)"), wl)
    expect(rep[2].startswith("EXIT-REPORT loop ended: capped (round cap reached; at most 5 prefill + 5 decode rounds).")
           and "perf-followup .laiath/tasks/x --extend" in rep[2], rep[2])
    expect(rep[3] == "EXIT-REPORT warning: prefill-4k already meets the target; further optimization rounds "
                     "usually bring only small gains.", rep[3])
    expect(len(epic._exit_report(dict(rep_perf, metrics=rep_perf["metrics"][:1]), "plateau", "t")) == 2,
           "no warning when no target is met")
    expect(not any("eta" in ln or "tier" in ln for ln in rep), "the report carries no formula")
    # H0: the prefill clock of the measured run rides next to the % (measured MHz / ref / factor, or the warning)
    clk_ok = {"warn": False, "factor": 0.8333, "median_mhz": 2000.0, "ref_mhz": 2400.0, "reason": None, "run": "r"}
    clk_w = {"warn": True, "factor": 0.75, "median_mhz": None, "ref_mhz": 2400.0, "reason": "wrong-card:x", "run": "r"}
    for clk, want in ((clk_ok, "; clock: measured 2000 MHz / reference 2400 MHz, factor 0.833"),
                      (clk_w, "; clock: assumed 0.75 (no clock: wrong-card:x) - PERF_CLOCK_WARN")):
        m2 = [dict(rep_perf["metrics"][1], clock=clk)]
        line = epic._exit_report(dict(rep_perf, metrics=m2), "capped", "t")[0]
        expect(line.endswith(want + "; wall: unknown (no sensors or old log)"), line)
    import validation_status as _vs
    rows = _vs._parse_perf_ratio("PERF_CLOCK_WARN prefill no-clock reason=no-busy-samples-in-prefill-windows "
                                 "assumed factor=0.75 ref_mhz=2400 windows=3 run=r9\n"
                                 "PERF_RATIO roofline.decode=50 base=60 ratio=0.83\n"
                                 "PERF_RATIO roofline.prefill=900 base=1000 ratio=0.9\n")
    expect("clock" not in rows[0] and rows[1]["clock"]["warn"] and rows[1]["clock"]["factor"] == 0.75
           and rows[1]["clock"]["reason"] == "no-busy-samples-in-prefill-windows" and rows[1]["clock"]["run"] == "r9",
           rows)
    hy = _vs._parse_perf_ratio("PERF_RATIO roofline.decode-4096-S1=19.64 base=39.47 ratio=0.4976\n")
    expect(len(hy) == 1 and hy[0]["metric"] == "roofline.decode-4096-S1" and hy[0]["ratio"] == 0.4976,
           "hyphenated PERF_RATIO id parses: %r" % (hy,))
    # RT-104: the prefill clock rides on a hyphenated prefill id; a decode id never gets one
    hc = _vs._parse_perf_ratio("PERF_CLOCK prefill measured factor=0.8333 median_mhz=2000 ref_mhz=2400 run=r10\n"
                               "PERF_RATIO roofline.decode-4096-S1=19.64 base=39.47 ratio=0.4976\n"
                               "PERF_RATIO roofline.prefill-4096-S1=900 base=1000 ratio=0.9\n")
    expect(len(hc) == 2 and "clock" not in hc[0] and hc[1].get("clock", {}).get("factor") == 0.8333
           and hc[1]["clock"]["run"] == "r10", "hyphenated prefill id gets the clock, decode none: %r" % (hc,))
    # rebase resets the visited set (rebased round included); no rebase keeps it
    two = perf(("decode", 70.0, 1), ("prefill", 20.0, 2))
    r1 = {"metric": "decode", "optimize": "run", "run": {"state": "integrated"}}
    expect(epic._next_metric(two, [r1]) == 1, "no rebase: decode stays visited")
    r1b = {"metric": "decode", "optimize": "run", "run": {"state": "integrated", "metrics_rebased": {"at": "t"}}}
    expect(epic._next_metric(two, [r1b]) == 0, "rebased round-1 decode: next is decode")
    expect(epic._next_metric(two, [r1b, {"metric": "decode", "optimize": "next"}]) == 1,
           "rounds after the rebase count as visited")

    import stage_io
    with tempfile.TemporaryDirectory() as t:
        child = Path(t)
        (child / "perf-targets.yaml").write_text(json.dumps({"metrics": [
            {"id": "decode", "cap": "ar_decode", "bound": 30, "min": 24, "priority": 1},
            {"id": "prefill", "cap": "prefill", "bound": 900, "min": 450}]}), encoding="utf-8")
        recs = [({"id": f"c-{i}", "state": "fresh", "last_outcome": "PASS", "last_run_at": "t"},
                 {"metric": f"roofline.{i}", "value": v, "base": b})
                for i, v, b in (("decode", 25.0, 30.0), ("prefill", 500.0, 900.0))]
        old = (stage_io._perf_targets_ok, epic._recorded_rows)
        stage_io._perf_targets_ok = lambda c, a: (True, "")
        epic._recorded_rows = lambda c: recs
        try:
            p, _ = epic._perf_verdict(child, child)
        finally:
            stage_io._perf_targets_ok, epic._recorded_rows = old
        expect(p is not None, "perf verdict built")
        got = [m.get("priority") for m in p["metrics"]]
        expect(got == [1, None], f"_perf_verdict rows carry priority: {got}")

    # WP-CAPLIST2b (RT-59/66/67): list cap + nominal_caps through the REAL _perf_targets_ok into the handoff.
    # The fixture has no parent scope, so the stage block (unknown-id and coverage) is not exercised here;
    # WP-CAPLIST2a's rows cover it.
    with tempfile.TemporaryDirectory() as t:
        child = Path(t)
        (child / "platform-derived.json").write_text(json.dumps({"profile_sha": "sha1", "pct": 60, "points": [
            {"ctx": 4096, "decode_bound_tok_s": 30.0, "prefill_bound_tok_s": 900.0}]}), encoding="utf-8")
        (child / "scope").mkdir()
        (child / "scope" / "scope.json").write_text(json.dumps({"components": [{"decision": "include", "deliverables": [
            {"id": "D8", "what": "cascaded_decode: no separate perf point (fixture)"}]}]}), encoding="utf-8")
        (child / "perf-targets.yaml").write_text(json.dumps({"profile_sha": "sha1", "pct": 60, "metrics": [
            {"id": "decode", "cap": ["ar_decode", "chunk_prefill"], "nominal_caps": ["cascaded_decode"],
             "nominal_basis": "scope:D8", "bound": 30, "min": 18, "ctx": 4096},
            {"id": "prefill", "cap": "chunk_prefill", "bound": 900, "min": 540, "ctx": 4096}]}), encoding="utf-8")
        recs = [({"id": f"c-{i}", "state": "fresh", "last_outcome": "PASS", "last_run_at": "t"},
                 {"metric": f"roofline.{i}", "value": v, "base": b})
                for i, v, b in (("decode", 25.0, 30.0), ("prefill", 600.0, 900.0))]
        old_rows = epic._recorded_rows
        epic._recorded_rows = lambda c: recs
        try:
            p, why = epic._perf_verdict(child, child)
        finally:
            epic._recorded_rows = old_rows
        expect(p is not None, f"real _perf_targets_ok accepts the list-cap fixture: {why}")
        m0, m1 = p["metrics"]
        expect(m0["cap"] == ["ar_decode", "chunk_prefill"] and m0.get("nominal_caps") == ["cascaded_decode"]
               and m0.get("nominal_basis") == "scope:D8",
               "handoff keeps list cap and nominal_caps/nominal_basis as own keys (no parent scope in this fixture, "
               f"stage block not exercised; WP-CAPLIST2a rows cover it): {m0}")
        expect("nominal_caps" not in m1 and "nominal_basis" not in m1, f"metric without the keys has neither: {m1}")


def test_perf_trust_parse():
    """WP-HARNESS-STAB-2 U1 / T1: the trust flags of a PERF_RATIO row come from the same run log."""
    import validation_status as vs
    ratio = "PERF_RATIO roofline.decode-4096-S1=19.64 base=39.47 ratio=0.4976\n"
    pts = "".join(f"PERF_POINT decode-4096-S1 req={i} tok_s=19.{i}\n" for i in range(6))
    log = ("PERF_HEATSOAK point=decode-4096-S1 temp_c=95\nPERF_POINT_INVALID point=decode-4096-S1 reason=x\n"
           "PERF_CLOCK_WARN prefill low-n reason=low-n assumed factor=0.75 run=r1\n" + pts + ratio)
    t = vs._parse_perf_ratio(log)[0]["trust"]
    expect(t == {"heatsoak": True, "invalid": True, "low_n": True, "requests": 6, "wall_state": "unknown"},
           f"flags set: {t}")
    expect(vs._perf_trust(log) == t, "_perf_trust is the one parse")
    old = vs._parse_perf_ratio(ratio)
    expect(old[0]["trust"] == {"heatsoak": False, "invalid": False, "low_n": False, "requests": None,
                               "wall_state": "unknown"},
           f"old-format log: all false {old}")
    # positive control: only the heat-soak line differs -> only that flag moves
    only = vs._perf_trust("PERF_HEATSOAK x\n" + pts + ratio)
    expect(only == {"heatsoak": True, "invalid": False, "low_n": False, "requests": 6, "wall_state": "unknown"},
           f"single flag {only}")
    # PERF_POINT_INVALID / PERF_POINT_UNGRADED are not PERF_POINT requests
    expect(vs._perf_trust("PERF_POINT_INVALID a\nPERF_POINT_UNGRADED b\n")["requests"] is None, "not counted")
    clk = vs._parse_perf_ratio("PERF_CLOCK prefill measured factor=0.8 median_mhz=2000 ref_mhz=2400 run=r10\n"
                               "PERF_RATIO roofline.prefill-4096-S1=900 base=1000 ratio=0.9\n")[0]
    expect(clk["clock"]["factor"] == 0.8 and "trust" in clk, f"clock parse unchanged {clk}")


def test_perf_trust_gate():
    """WP-HARNESS-STAB-2 U2 / T2: a round gain needs >= 3 untainted runs per side; None keeps plateau semantics."""
    import io
    from contextlib import redirect_stdout
    old_env = os.environ.get("LAIATH_PERF_TRUST_MIN_RUNS")
    os.environ["LAIATH_PERF_TRUST_MIN_RUNS"] = "3"
    try:
        expect(epic._TRUST_REASONS == ("single-run", "heatsoak", "invalid", "low-n", "overlap", "wall"),
               "reasons constant")

        def side(vals, flagged=None):
            g = [({"commit": "c"}, {"value": v, "trust": {"heatsoak": flagged == "heatsoak"}}) for v in vals]
            return {"id": "decode", **epic._trust_fields(g, 100.0, True, None), "measured": sorted(vals)[len(vals) // 2]}

        def rnd(b, a):
            return {"metric": "decode", "optimize": "run", "run": {"state": "integrated", "before": [b], "after": [a]}}

        gv = lambda b, a: epic._gain_verdict(b, a)[:2]
        expect(gv(side([50.0]), side([60.0])) == (None, "single-run"), "1 run each side: single-run")
        expect(gv(side([50.0, 50.1, 50.2]), side([51.0, 51.1, 51.2])) == (True, None), "3 vs 3 separated +2%")
        expect(gv(side([50.0, 50.1, 50.2]), side([50.1, 51.0, 51.2])) == (None, "overlap"), "3 vs 3 overlapping")
        expect(gv(side([50.0, 50.1, 50.2]), side([49.0, 49.1, 49.2])) == (False, None), "separated lower: no gain")
        expect(gv(side([50.0, 50.1, 50.2]), side([51.0, 51.1, 51.2], "heatsoak")) == (None, "heatsoak"), "heatsoak")
        for flag, why in (("invalid", "invalid"), ("low_n", "low-n")):
            s = dict(side([51.0, 51.1, 51.2]), flagged=why)
            expect(gv(side([50.0, 50.1, 50.2]), s) == (None, why), f"flag {flag}")
        expect(epic._round_gain(rnd(side([50.0] * 3), side([51.0] * 3)), None) is True, "_round_gain True")
        expect(epic._round_gain(rnd(side([50.0]), side([60.0])), None) is None, "_round_gain None on single-run")
        # plateau ignores None rounds; the round cap still ends the loop
        miss = {"met": False, "metrics": [{"id": "decode", "pct": 50.0, "met": False, "measured": 10.0}]}
        incon = rnd(side([50.0]), side([60.0]))
        expect(epic._loop_state([incon] * 4, 0, miss) == "open", "inconclusive rounds do not plateau")
        flat = rnd(side([50.0] * 3), side([50.0] * 3))
        expect(epic._loop_state([incon, flat, flat, flat], 0, miss) == "plateau", "None skipped, 3 flats plateau")
        expect(epic._loop_state([incon] * 5 + [dict(incon, metric="prefill")] * 5, 0, miss) == "capped", "cap holds")
    finally:
        if old_env is None:
            os.environ.pop("LAIATH_PERF_TRUST_MIN_RUNS", None)
        else:
            os.environ["LAIATH_PERF_TRUST_MIN_RUNS"] = old_env
    # _round_close: a trusted regression refuses, an untrusted side yields no regression verdict and names the reason
    os.environ["LAIATH_PERF_TRUST_MIN_RUNS"] = "3"
    try:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            child = root / "task"
            child.mkdir()
            (child / "perf-targets.yaml").write_text(
                "profile_sha: x\npct: 60\nmetrics:\n  - id: decode\n    higher_is_better: true\n    bound: 30\n    min: 18\n",
                encoding="utf-8")

            def runs(vals, heat=False):
                out = []
                for i, v in enumerate(vals):
                    row = {"metric": "roofline.decode", "value": v, "base": 30.0, "ratio": v / 30.0,
                           "trust": {"heatsoak": heat, "invalid": False, "low_n": False, "requests": 6}}
                    out.append(json.dumps({"case": "P01", "outcome": "PASS", "machine": "gpu", "commit": "cc1",
                                           "remote_commit": "cc1", "timestamp": f"2026-01-01T00:00:0{i}+00:00",
                                           "artifact": f"runs/L{i}.log", "perf": [row]}))
                (child / "validation-runs.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")

            perf = {"targets": "task/perf-targets.yaml"}
            before = [dict(epic._trust_fields([({}, {"value": 21.0})] * 3, 30.0, True, None), id="decode",
                           measured=21.0, pct=70.0)]
            rd = {"state": "integrated", "commit": "cc1", "regression_accepted": None, "before": before,
                  "metric": "decode", "optimize": "run"}
            runs([9.0, 9.0, 9.0])
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, perf, dict(rd), None, (), "")
            expect(after is None and "optimization regressed decode 70% -> 30%" in bad, f"trusted regression: {bad}")
            runs([9.0, 9.0, 9.0], heat=True)
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, perf, dict(rd), None, (), "")
            expect(bad is None and after is not None, f"untrusted after: no regression verdict ({bad})")
            expect("ROUND-INCONCLUSIVE decode reason=heatsoak before_n=3 after_n=3" in buf.getvalue()
                   and "NEXT:" in buf.getvalue(), f"reason printed: {buf.getvalue()!r}")
            runs([9.0])
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, perf, dict(rd), None, (), "")
            expect(after is None and "optimization regressed decode 70% -> 30% (keep rule)" in bad, f"{bad}")
            expect("ROUND-KEEP decode 70% -> 30% x_last=0.429 x_s0=0.429 n=1 fail (round point)" in buf.getvalue(),
                   buf.getvalue())
            runs([22.0, 22.0])   # 73.3%, x 1.048: doubt band of the keep rule
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, perf, dict(rd), None, (), "")
            expect(bad.startswith("ROUND-DOUBT") and after is None, f"doubt row: {bad}")
            # a recorded run dict carries no metric (the round holds it): callers pass metric= (S4 perf round 2)
            rd_rec = {k: v for k, v in rd.items() if k not in ("metric", "optimize")}
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, perf, dict(rd_rec), None, (), "", metric="decode")
            expect(bad.startswith("ROUND-DOUBT") and "(round point)" in buf.getvalue(),
                   f"round point from metric=: {bad} {buf.getvalue()!r}")
    finally:
        os.environ["LAIATH_PERF_TRUST_MIN_RUNS"] = old_env if old_env is not None else "1"


def test_perf_wall():
    """WP-HARNESS-STAB-3c U1/U2: wall dict on PERF_RATIO rows, round gate reason wall, round line counts."""
    import io
    from contextlib import redirect_stdout
    import validation_status as vs
    ratio ="PERF_RATIO roofline.decode-4096-S1=19.64 base=39.47 ratio=0.4976\n"
    # STAB-4: summary_line now writes v2; these are v1 lines of old logs, which parse_summary still reads
    v1 = "PERF_WALL_SUMMARY v=1 state={} power={} thermal={} excluded={} retried={} clean={} requests={}"
    clean = v1.format("clean", 0, 0, 0, 0, 6, 6)
    filt = v1.format("filtered", 1, 1, 2, 0, 4, 6)
    ung = v1.format("ungraded", 3, 3, 6, 0, 0, 6)
    rc = vs._parse_perf_ratio(clean + "\n" + ratio)[0]
    rf = vs._parse_perf_ratio(filt + "\n" + ratio)[0]
    ro = vs._parse_perf_ratio(ratio)[0]
    expect(rc["wall"]["state"] == "clean" and rc["trust"]["wall_state"] == "clean", f"clean {rc}")
    expect(rf["wall"]["state"] == "filtered" and rf["wall"]["excluded"] == 2 and rf["wall"]["power"] == 1
           and rf["trust"]["wall_state"] == "filtered", f"filtered {rf}")
    expect(ro["wall"]["state"] == "unknown" and ro["trust"]["wall_state"] == "unknown", f"old log {ro}")
    expect(vs._perf_wall(ung)["state"] == "ungraded", "ungraded summary (exit-75 log) parses")
    expect(rc["metric"] == "roofline.decode-4096-S1" and rc["ratio"] == 0.4976 and "clock" not in rc,
           "existing keys unchanged")
    os.environ["LAIATH_PERF_TRUST_MIN_RUNS"] = "3"
    try:
        def side(vals, state):
            g = [({"commit": "c"}, {"value": v, "wall": {"state": state}}) for v in vals]
            return {"id": "decode", **epic._trust_fields(g, 100.0, True, None), "measured": sorted(vals)[len(vals) // 2]}

        b, a = side([50.0, 50.1, 50.2], "filtered"), side([51.0, 51.1, 51.2], "filtered")
        expect(b["wall_filtered"] == 3 and b["wall_unknown"] == 0, f"counts {b}")
        expect(epic._gain_verdict(b, a)[:2] == (True, None), "filtered records are trusted: gain True")
        mix = side([50.0, 50.1, 50.2, 50.3], "retested")   # FIX2 F1: v2 `retested` counts as filtered
        mg = [({"commit": "c"}, {"value": v, "wall": {"state": s}}) for v, s in
              [(50.0, "retested"), (50.1, "filtered"), (50.2, "clean"), (50.3, "unknown")]]
        mt = epic._trust_fields(mg, 100.0, True, None)
        expect(mix["wall_filtered"] == 4 and mt["wall_filtered"] == 2 and mt["wall_unknown"] == 1, f"retested {mt}")
        o, p = side([50.0, 50.1, 50.2], "unknown"), side([51.0, 51.1, 51.2], "unknown")
        expect(o["wall_unknown"] == 3 and epic._gain_verdict(o, p)[:2] == (True, None), "old logs: same verdict")
        # round gate: 1 PASS + 2 perf-wall INCONCLUSIVE in the window -> reason wall
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            child = root / "task"
            child.mkdir()
            (child / "perf-targets.yaml").write_text(
                "profile_sha: x\npct: 60\nmetrics:\n  - id: decode\n    higher_is_better: true\n    bound: 30\n    min: 18\n",
                encoding="utf-8")

            def rec(i, outcome, reason=None):
                r = {"case": "P01", "outcome": outcome, "machine": "gpu", "commit": "cc1", "remote_commit": "cc1",
                     "timestamp": f"2026-01-01T00:00:0{i}+00:00", "artifact": f"runs/L{i}.log"}
                if outcome == "PASS":
                    r["perf"] = [{"metric": "roofline.decode", "value": 9.0, "base": 30.0, "ratio": 0.3,
                                  "trust": {"heatsoak": False}, "wall": {"state": "filtered"}}]
                else:
                    r["inconclusive_reason"] = reason
                return json.dumps(r)

            (child / "validation-runs.jsonl").write_text(
                "\n".join([rec(0, "PASS"), rec(1, "INCONCLUSIVE", "perf-wall"), rec(2, "INCONCLUSIVE", "perf-wall")])
                + "\n", encoding="utf-8")
            before = [dict(epic._trust_fields([({}, {"value": 21.0})] * 3, 30.0, True, None), id="decode",
                           measured=21.0, pct=70.0)]
            rd = {"state": "integrated", "commit": "cc1", "regression_accepted": None, "before": before,
                  "metric": "decode", "optimize": "run"}
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, {"targets": "task/perf-targets.yaml"}, dict(rd), None, (), "")
            expect(after is None and "optimization regressed decode 70% -> 30% (keep rule)" in bad, f"{bad}")
            expect("ROUND-KEEP decode 70% -> 30% x_last=0.429 x_s0=0.429 n=1 fail (round point)" in buf.getvalue(),
                   buf.getvalue())
            # positive control: no perf-wall record -> same keep-rule refusal
            (child / "validation-runs.jsonl").write_text(rec(0, "PASS") + "\n", encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                bad, after = epic._round_close(root, child, {"targets": "task/perf-targets.yaml"}, dict(rd), None, (), "")
            expect(after is None and "optimization regressed decode 70% -> 30% (keep rule)" in bad, f"{bad}")
            expect("ROUND-KEEP decode 70% -> 30% x_last=0.429 x_s0=0.429 n=1 fail (round point)" in buf.getvalue(),
                   buf.getvalue())
    finally:
        os.environ["LAIATH_PERF_TRUST_MIN_RUNS"] = "1"


def test_keep_check():
    """FIX5: pin the keep rule (epic._keep_check; KEEP_* constants) row by row."""
    perf = {"metrics": [{"id": "decode", "bound": 30, "min": 18}, {"id": "prefill", "bound": 100, "min": 60}]}

    def sd(mid, p, n=1):
        return {"id": mid, "median_pct": p, "n": n}

    def chk(dec_b, dec_a, pre_b, pre_a, n, s0=None):
        bi = {"decode": sd("decode", dec_b, n), "prefill": sd("prefill", pre_b, n)}
        ai = {"decode": sd("decode", dec_a, n), "prefill": sd("prefill", pre_a, n)}
        return epic._keep_check(perf, "decode", bi, ai, s0 if s0 is not None else list(bi.values()))

    v, lines, _ = chk(50, 57, 70, 70, 1)   # K1
    expect(v == "keep", f"K1 {v}")
    ln = next((x for x in lines if x.startswith("ROUND-KEEP decode")), "")
    expect("ROUND-KEEP decode 50% -> 57%" in ln and "x_last=1.140" in ln
           and ln.endswith("keep (round point)"), f"K1 line {ln!r}")
    expect(chk(50, 53, 70, 70, 2)[0] == "doubt", "K2 doubt band at n=2")
    expect(chk(50, 53, 70, 70, 3)[0] == "fail", "K3 doubt at the cap fails")
    v, _, fails = chk(50, 45, 70, 70, 1)   # K4
    expect(v == "fail" and fails and fails[0] == ("decode", 50, 45, "fail"), f"K4 {v} {fails}")
    expect(chk(50, 45, 70, 70, 2)[0] == "doubt", "K5 fail class reruns below the cap")
    s0 = [sd("decode", 50), sd("prefill", 76)]   # K6
    v, lines, _ = chk(50, 57, 70, 70, 2, s0)
    expect(v == "doubt" and any("ROUND-KEEP prefill" in x and "x_s0=0.921" in x for x in lines), f"K6a {v} {lines}")
    s0 = [sd("decode", 50), sd("prefill", 82)]
    v, lines, _ = chk(50, 57, 70, 70, 1, s0)
    expect(v == "fail" and any("ROUND-KEEP prefill" in x and "x_s0=0.854" in x for x in lines), f"K6b {v} {lines}")
    expect(chk(50, 57, 61, 59.5, 2)[0] == "doubt", "K7 crosses the target 60")
    bi = {"decode": sd("decode", 50), "prefill": sd("prefill", 70)}   # K8
    ai = {"decode": sd("decode", 57), "prefill": {"id": "prefill", "n": 1}}
    v, lines, _ = epic._keep_check(perf, "decode", bi, ai, list(bi.values()))
    expect(v == "keep" and not any("ROUND-KEEP prefill" in x for x in lines), f"K8 {v} {lines}")


def main():
    os.environ.pop("LAIATH_HEADLESS_GOAL", None)
    test_create_test_scope()
    test_validate_plan_findings()
    test_validate_plan_enrich_in_place()
    test_validate_plan_hand_edit_drift()
    test_validate_stage_tests_drift()
    test_validate_legacy_meta_no_bound()
    test_child_lint_bound_light()
    test_validate_plan_exit_codes()
    test_validate_v1_handoff_finding()
    test_attach_parent_present()
    test_attach_parent_absent()
    test_attach_bound_deferred_refused()
    test_tests_json_states()
    test_tests_sessions_fallback()
    test_stage_exit_tests_json()
    test_stage_exit_bound_refused()
    test_stage_exit_final_refused()
    test_stage_exit_final_ok()
    test_stage_exit_finish_page()
    test_stage_exit_finish_page_fails_soft()
    test_final_selects_failed()
    test_final_rebuilds_self()
    test_legacy_epic_unchanged()
    test_context_perf_flow()
    test_context()
    test_session_prompts()
    test_path_prd()
    test_path_projection()
    test_no_inherit()
    test_base_commit()
    test_exit_order()
    test_base_render()
    test_child_rows()
    test_parent_no_testset()
    test_sessions_create()
    test_handoff_v2_findings()
    test_next_stage_v2()
    test_render_v2_sessions()
    test_perf_session_exit()
    test_perf_followup()
    test_perf_loop()
    test_perf_followup_findings()
    test_perf_followup_run()
    test_perf_loop_run()
    test_perf_round_retro()
    test_next_metric_priority()
    test_perf_trust_parse()
    test_perf_trust_gate()
    test_perf_wall()
    test_keep_check()
    test_skip_exit_and_show()
    test_exit_no_smoke_rerun()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
