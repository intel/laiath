#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U-WP26a / V19: stage_io check exits 1 for a missing consume then 0 once it exists; --flag-only never
exits 1; a stage that does not apply prints n/a; `epic stage-exit` refuses on a missing produce.
Plain script: `python .laiath/scripts/tests/_test_stage_io.py`.
Every subprocess is a single bounded call (no loops, no re-invocation, fixed call count per scenario)."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "tests"))
from _test_epic import expect, setup, stage_dirs  # noqa: E402


def sio(root, *args):
    return subprocess.run([sys.executable, str(root / ".laiath" / "scripts" / "stage_io.py"), *args],
                          cwd=root, capture_output=True, text=True, timeout=120)


def put(p, d):
    Path(p).write_text(json.dumps(d, indent=2), encoding="utf-8")


def sessions_rows(tmp):
    """U-WP31-1..4: per-session items, S6 predicates, @perf-targets table, S5 applies/stage-children (in-process, no loops)."""
    import stage_io
    from _test_epic import session_dirs
    env, root, parent, prel, _scope = setup(tmp, perf_skip=False)
    expect(env.epic("confirm", prel, "--by", "user").returncode == 0, "wp31 confirm")
    cp = env.epic("create", prel)
    expect(cp.returncode == 0, f"wp31 create: {cp.stderr}")
    sd = session_dirs(root, parent)
    q1, p1, q2, p3 = sd[("S1", "quality")], sd[("S1", "perf")], sd[("S2", "quality")], sd[("S3", "perf")]

    def ids(dd, st, kinds):
        return [r[2] for r in stage_io.check_stage(st, dd, kinds)]

    both = ("consumes", "produces")

    # U-WP31-1 item filter
    expect("profile-trusted" not in ids(q1, "S7", both) and "platform-derived" not in ids(q1, "S7", both)
           and "perf-targets" not in ids(q1, "S7", both) and "plan-md" in ids(q1, "S7", both), f"quality S7 {ids(q1, 'S7', both)}")
    expect({"profile-trusted", "platform-derived", "perf-targets", "plan-md"} <= set(ids(p1, "S7", both)), "perf S7 items")
    lc = root / ".laiath" / "tasks" / "legacy-child"
    lc.mkdir()
    put(lc / "task.json", {"parent": parent.name, "meta": {"stage_id": "S1"}})
    li = ids(lc, "S7", both)
    expect("profile-trusted" in li and "platform-derived" in li and "perf-targets" not in li, f"legacy S7 {li}")
    for dd, want in ((q1, "stage-prd-quality"), (p1, "stage-prd-perf"), (lc, "stage-prd-sections")):
        got = [i for i in ids(dd, "S6", ("produces",)) if i.startswith("stage-prd-")]
        expect(got == [want], f"S6 prd items of {dd.name}: {got}")

    # U-WP31-2 S6 prior handoff and base per session
    hp = parent / "handoff.json"

    def setent(stage, sess, **kw):
        h = json.loads(hp.read_text(encoding="utf-8"))
        next(e for e in h["stages"] if (e["stage"], e["session"]) == (stage, sess)).update(kw)
        put(hp, h)

    def setbase(dd, sha):
        td = json.loads((dd / "task.json").read_text(encoding="utf-8"))
        td.setdefault("meta", {})["base_commit"] = sha
        put(dd / "task.json", td)

    def s6(dd):
        c = stage_io.Ctx(dd)
        return stage_io._prior_handoff(c, [])[0], stage_io._base_commit(c, [])[0]

    expect(s6(q1)[0], "first quality has no prior")
    expect(s6(p1) == (False, False), f"perf before quality exit: {s6(p1)}")
    setent("S1", "quality", status="completed", commit="c1")
    expect(s6(p1) == (True, False), f"perf after quality exit, base null: {s6(p1)}")
    setbase(p1, "c1")
    expect(s6(p1) == (True, True), f"perf after quality exit, base match: {s6(p1)}")
    setbase(p1, "zz")
    expect(s6(p1) == (True, False), "perf base mismatch")
    expect(s6(q2) == (False, False), f"S2 quality before S1 perf exit: {s6(q2)}")
    setent("S1", "perf", status="completed", commit="c2")
    setbase(q2, "c2")
    expect(s6(q2) == (True, True), f"S2 quality after S1 perf exit: {s6(q2)}")

    # U-WP31-3 @perf-targets table
    pd = {"profile_sha": "sha1", "pct": 60, "points": [{"ctx": 4096, "decode_bound_tok_s": 30.0, "prefill_bound_tok_s": 900.0}]}
    base = {"profile_sha": "sha1", "pct": 60, "metrics": [
        {"id": "decode", "cap": "ar_decode", "unit": "tok/s", "higher_is_better": True, "bound": 30, "min": 18, "ctx": 4096}]}

    def pt(dd, tgt, derived=pd):
        if derived is None:
            (dd / "platform-derived.json").unlink(missing_ok=True)
        else:
            put(dd / "platform-derived.json", derived)
        (dd / "perf-targets.yaml").write_text(json.dumps(tgt), encoding="utf-8")  # JSON is YAML
        return stage_io._perf_targets_ok(stage_io.Ctx(dd), [])

    def var(**kw):
        t = json.loads(json.dumps(base))
        t.update(kw)
        return t

    def metric(**kw):
        t = json.loads(json.dumps(base))
        t["metrics"][0].update(kw)
        return t

    ok, why = pt(p1, base)
    expect(ok, f"perf-targets ok row: {why}")
    for name, tgt, derived, needle in (
            ("min arithmetic", metric(min=20), pd, "min"),
            ("sha mismatch", var(profile_sha="other"), pd, "profile_sha"),
            ("platform-derived missing", base, None, "platform-derived.json"),
            ("empty metrics", var(metrics=[]), pd, "no metrics"),
            ("pct 30 no quote", var(pct=30, metrics=[dict(base["metrics"][0], min=9)]), pd, "pct_user_quote"),
            ("decode bound 3x", metric(bound=90, min=54), pd, "decode_bound_tok_s"),
            ("ar_decode without decode metric", metric(id="ttft"), pd, "decode metric")):
        ok, why = pt(p1, tgt, derived)
        expect(not ok and needle in why, f"perf-targets {name}: {ok} {why!r}")
    ok, why = pt(p1, var(pct=30, pct_user_quote="user wants 30", metrics=[dict(base["metrics"][0], min=9)]))
    expect(ok, f"pct 30 with a user quote: {why}")
    ok, why = pt(p3, var(metrics=[{"id": "vision_latency", "cap": "vision", "bound": 5, "min": 3, "higher_is_better": True}]))
    expect(not ok and "radix_cache" in why, f"required cap not covered: {ok} {why!r}")
    ok, why = pt(p3, var(metrics=[{"id": "radix_hit", "cap": "radix_cache", "bound": 5, "min": 3, "higher_is_better": True}]))
    expect(ok, f"required cap covered: {why}")

    def rm(mid, cap):
        return {"id": mid, "cap": cap, "bound": 5, "min": 3, "higher_is_better": True}

    def nm(mid, cap, nc, nb):
        d = rm(mid, cap)
        if nc is not None:
            d["nominal_caps"] = nc
        if nb is not None:
            d["nominal_basis"] = nb
        return d

    def table(rows):
        for name, mets, want_ok, needle in rows:
            ok, why = pt(p3, var(metrics=mets))
            expect(ok == want_ok and needle in why, f"perf-targets {name}: {ok} {why!r}")

    # str-cap and list-shape rows on the original S3 (["radix_cache"])
    table((
        ("empty list cap", [rm("radix_hit", [])], False, "cap is missing"),
        ("cap key missing (RT-61)", [{k: v for k, v in rm("radix_hit", "radix_cache").items() if k != "cap"}],
         False, "cap is missing"),
        ("cap empty string (RT-61)", [rm("radix_hit", "")], False, "cap is missing"),
        ("cap dict (RT-61)", [rm("radix_hit", {"x": 1})], False,
         "cap must be a string or a non-empty list of strings"),
        ("cap int (RT-61)", [rm("radix_hit", 3)], False,
         "cap must be a string or a non-empty list of strings"),
        ("cap list with empty item (RT-61)", [rm("radix_hit", ["radix_cache", ""])], False,
         "cap must be a string or a non-empty list of strings"),
        ("non-str item cap", [rm("radix_hit", ["radix_cache", 3])], False,
         "cap must be a string or a non-empty list of strings"),
        ("union across metrics", [rm("vision_latency", "vision"), rm("radix_hit", ["radix_cache"])], True, ""),
        ("unknown list id, required cap missing (RT-69)", [rm("x", ["vision", "thinking"])], False, "unknown capability"),
        ("both cap and nominal_caps (RT-70)",
         [nm("radix_hit", ["radix_cache"], ["radix_cache"], "scope:D8")], False, "in both cap and nominal_caps"),
        ("nominal_basis alone (RT-70)", [nm("radix_hit", "radix_cache", None, "scope:D8")], False,
         "nominal_basis without nominal_caps"),
        ("nominal_caps empty list", [nm("radix_hit", "vision", [], "scope:D8")], False,
         "nominal_caps must be a non-empty list of strings"),
        ("nominal_caps without basis", [nm("radix_hit", "vision", ["radix_cache"], None)], False,
         "nominal_caps needs nominal_basis"),
    ))

    # multi-cap stage block (RT-72): parent scope S3 capabilities [radix_cache, batched_decode, thinking]
    import capabilities
    sp = parent / "scope" / "scope.json"
    orig = sp.read_bytes()
    try:
        sj = json.loads(orig.decode("utf-8"))
        next(s for s in sj["roadmap"] if s["id"] == "S3")["capabilities"] = ["radix_cache", "batched_decode", "thinking"]
        put(sp, sj)
        st3 = next(s for s in stage_io.Ctx(p3).roadmap() if s["id"] == "S3")
        req = {k for k, v in capabilities.stage_perf_session(st3, stage_io.Ctx(p3).scope.get("capabilities") or [])[1].items()
               if v == "required"}
        expect(req == {"radix_cache", "batched_decode"}, f"rewritten S3 required caps {req}")
        table((
            ("list cap", [rm("radix_hit", ["radix_cache", "vision"]), rm("batch_tps", "batched_decode")], False,
             "unknown capability vision"),
            ("required cap not first", [rm("radix_hit", ["thinking", "radix_cache"]), rm("batch_tps", "batched_decode")],
             True, ""),
            ("list of known ids without the required cap", [rm("x", ["thinking", "batched_decode"])], False,
             "no metric names required capability radix_cache"),
            ("two required caps, str and list", [rm("batch_tps", "batched_decode"), rm("radix_hit", ["thinking", "radix_cache"])],
             True, ""),
            ("two required caps, list metric alone", [rm("radix_hit", ["thinking", "radix_cache"])], False,
             "no metric names required capability batched_decode"),
            ("unknown list id", [rm("radix_hit", ["radix_cache", "vision"]), rm("batch_tps", "batched_decode")], False,
             "unknown capability vision"),
        ))
    finally:
        sp.write_bytes(orig)

    # nominal_caps resolved against this task's own scope (RT-63, RT-65, RT-73, RT-77)
    (p3 / "scope").mkdir(exist_ok=True)
    put(p3 / "scope" / "scope.json", {"components": [
        {"id": "C1", "decision": "include", "deliverables": [
            {"id": "D8", "what": "radix_cache: no separate perf point (fixture)"},
            {"id": "D9", "what": "radix_cache: aggregate tok/s"},
            {"id": "D11", "what": "vision: no separate perf point (fixture)"}]},
        {"id": "C2", "decision": "exclude", "deliverables": [
            {"id": "D12", "what": "radix_cache: no separate perf point"}]}]})
    table((
        ("basis D99 absent", [nm("x", "vision", ["radix_cache"], "scope:D99")], False, "not found in"),
        ("basis in an exclude component", [nm("x", "vision", ["radix_cache"], "scope:D12")], False, "not found in"),
        ("basis lacks the marker", [nm("x", "vision", ["radix_cache"], "scope:D9")], False,
         "does not state no separate perf point"),
        ("partial id does not match", [nm("x", "vision", ["radix"], "scope:D8")], False, "does not name radix"),
        ("typo id", [nm("x", "vision", ["radix_cach"], "scope:D8")], False, "does not name radix_cach"),
        ("second id unnamed", [nm("x", "vision", ["radix_cache", "other"], "scope:D8")], False, "does not name other"),
        ("nominal ok", [nm("radix_hit", "vision", ["radix_cache"], "scope:D8")], True, ""),
        ("nominal covers the required cap", [nm("x", "vision", ["radix_cache"], "scope:D8")], True, ""),
        ("twin without nominal_caps", [rm("x", "vision")], False, "no metric names required capability"),
        ("nominal id unknown to the stage", [nm("x", "radix_cache", ["vision"], "scope:D11")], False,
         "unknown capability vision"),
    ))

    # no task.json and no scope: the form and basis checks still run (RT-68, RT-76)
    bare = Path(tmp) / "bare-perf-dir"
    bare.mkdir()
    for nb, needle in (("D8", "nominal_caps needs nominal_basis"), ("scope:D99", "not found in")):
        ok, why = pt(bare, var(metrics=[nm("radix_hit", "vision", ["radix_cache"], nb)]))
        expect(not ok and needle in why, f"bare dir nominal_basis {nb}: {ok} {why!r}")

    # U-WP31-4 S5 applies and stage-children
    sc = stage_io.Ctx(parent)
    expect(sc.applies("epic-parent") and stage_io._stage_children(sc, [])[0], "v2 parent with 2 entries per stage")
    h = json.loads(hp.read_text(encoding="utf-8"))
    good = json.loads(json.dumps(h))
    h["stages"] = [e for e in h["stages"] if (e["stage"], e["session"]) != ("S2", "perf")]
    put(hp, h)
    expect(not stage_io._stage_children(sc, [])[0], "v2 handoff with a missing pair")
    good["schema"] = "laiath.epic-handoff/v1"
    good["stages"] = [{"stage": x} for x in ("S1", "S2", "S3")]
    put(hp, good)
    expect(stage_io._stage_children(sc, [])[0], "v1 parent: one entry per roadmap stage")
    for caps, want in ((["ar_decode"], True), (["thinking"], False)):
        one = root / ".laiath" / "tasks" / f"one-{caps[0]}"
        (one / "scope").mkdir(parents=True)
        rows = [{"id": c, "state": "include", "evidence": "x"} for c in caps]
        put(one / "scope" / "scope.json", {"capabilities": rows, "roadmap": [
            {"id": "S1", "title": "one", "depends_on": [], "exit_criteria": ["x"], "capabilities": caps}]})
        expect(stage_io.Ctx(one).applies("epic-parent") is want, f"one-stage {caps} applies must be {want}")


APPLIES = ("epic-parent", "headless-merge", "scope-path", "path-mode")


def applies_of(d):
    import stage_io
    c = stage_io.Ctx(d)
    return {k: c.applies(k) for k in APPLIES}


def only(d, *want):
    got = {k for k, v in applies_of(d).items() if v}
    return got == set(want), f"applies of {Path(d).name}: {sorted(got)} want {sorted(want)}"


def path_mode_rows(tmp):
    """WP3a U1-U3: the applies matrix (FE path roadmap, ME, headless), path-mode S10p / S7 / S6p predicates (in-process)."""
    import stage_io
    from _test_epic import setup
    from _test_epic_path_mode import Box, base_scope, spec_only_scope, git_commit, jload, jdump
    from common.paths import clear_current_task
    for sub in ("fe", "me"):
        (Path(tmp) / sub).mkdir()
    box = Box(Path(tmp) / "fe")
    env, root = box.env, box.root

    # U1: FE path roadmap, unconfirmed -> S5p, not S5
    parent, rel_ = box.task(base_scope())
    ok, why = only(parent, "scope-path")
    expect(ok, why)
    expect(stage_io.check_stage("S5", parent)[0][1] == "n/a", "S5 must be n/a for an unconfirmed FE path roadmap")
    expect(stage_io.check_stage("S5p", parent)[0][1] != "n/a", "S5p must apply to an unconfirmed FE path roadmap")
    rows = {r[2]: r[3] for r in stage_io.check_stage("S5p", parent, ("consumes",))}
    expect(rows.get("roadmap-confirmed") is False, f"roadmap-confirmed before confirm: {rows}")
    expect(env.epic("confirm", rel_, "--by", "user").returncode == 0, "confirm")
    expect(stage_io._roadmap_confirmed(stage_io.Ctx(parent), [])[0], "roadmap-confirmed after confirm")
    ok, why = only(parent, "scope-path")
    expect(ok, why)
    # confirmed --mode epic -> S5 (S5p n/a); then create keeps S5 and S5p n/a
    p2, r2 = box.task(base_scope())
    expect(env.epic("confirm", r2, "--by", "user", "--mode", "epic").returncode == 0, "confirm --mode epic")
    ok, why = only(p2, "epic-parent")
    expect(ok, why)
    expect(stage_io.check_stage("S5p", p2)[0][1] == "n/a", "S5p must be n/a after --mode epic")
    p3, r3 = box.task(base_scope())
    env.epic("confirm", r3, "--by", "user")
    cp = env.epic("create", r3)
    expect(cp.returncode == 0, f"create: {cp.stderr}")
    ok, why = only(p3, "epic-parent")
    expect(ok, why)
    # after path-start: S6p / S10p apply; S5, S5m, S5p n/a
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 0, f"path-start: {cp.stdout}{cp.stderr}")
    ok, why = only(parent, "path-mode")
    expect(ok, why)
    for st in ("S5", "S5m", "S5p"):
        expect(stage_io.check_stage(st, parent)[0][1] == "n/a", f"{st} must be n/a after path-start")
    for st in ("S6p", "S10p"):
        expect(stage_io.check_stage(st, parent, ("consumes", "produces"))[0][1] != "n/a", f"{st} must apply in path mode")
    expect(stage_io.check_stage("S6", parent)[0][1] == "n/a" and stage_io.check_stage("S10", parent)[0][1] == "n/a",
           "S6 / S10 must stay n/a for a path-mode task")
    c = stage_io.Ctx(parent)
    expect(c.path_mode and (c.stage_id, c.session) == ("S1", "quality"), f"path ctx {c.stage_id} {c.session}")
    expect(c.handoff_file() == (parent / "path-handoff.json").resolve(), "handoff_file in path mode")

    # ME: 2-stage roadmap -> S5; n/a after --mode scope; headless ME -> S5m
    menv, mroot, mparent, mrel, _sc = setup(Path(tmp) / "me")
    ok, why = only(mparent, "epic-parent")
    expect(ok, why)
    menv.epic("confirm", mrel, "--by", "user", "--mode", "scope")
    ok, why = only(mparent)
    expect(ok, why)
    mp2 = mroot / ".laiath" / "tasks" / "me-headless"
    import shutil
    shutil.copytree(mparent, mp2)
    (mp2 / "handoff.json").unlink(missing_ok=True)
    os.environ["LAIATH_HEADLESS_GOAL"] = "1"
    try:
        ok, why = only(mp2, "headless-merge")
    finally:
        os.environ.pop("LAIATH_HEADLESS_GOAL", None)
    expect(ok, why)

    # U2: S10p handoff-valid, gate-clear, S7 perf dir, PATH-DONE
    clear_current_task(root)  # path-start set the current task; task.py create refuses a new top-level task (R1)
    p4, r4 = box.task(spec_only_scope())
    env.epic("confirm", r4, "--by", "user")
    expect(env.epic("path-start", r4).returncode == 0, "path-start spec-only")
    hp = p4 / "path-handoff.json"
    good = jload(hp)

    def s10p(kind="produces"):
        return {r[2]: r[3] for r in stage_io.check_stage("S10p", p4, (kind,))}

    expect(s10p()["handoff-valid"] is True, "S10p handoff-valid on a fresh file")
    expect(s10p("consumes")["gate-clear"] is False, "S10p gate-clear before validation-status.json")
    jdump(p4 / "validation-status.json", {"summary": {"gate_clear": True}})
    expect(s10p("consumes")["gate-clear"] is True, "S10p gate-clear with summary.gate_clear")
    bad = jload(hp)
    del bad["stages"][0]["known_limits"]
    jdump(hp, bad)
    expect(s10p()["handoff-valid"] is False, "S10p handoff-valid on a broken own entry")
    jdump(hp, good)
    bad = jload(hp)
    bad["schema"] = "laiath.path-handoff/v0"
    jdump(hp, bad)
    expect(s10p()["handoff-valid"] is False, "S10p handoff-valid on a broken schema")
    jdump(hp, good)
    expect(s10p()["handoff-valid"] is True, "S10p handoff-valid restored")
    # S7: quality cursor skips perf-only items; a perf cursor reads paths/<sid>/
    q_ids = [r[2] for r in stage_io.check_stage("S7", p4, ("consumes", "produces"))]
    expect("plan-md" in q_ids and "platform-derived" not in q_ids and "perf-targets" not in q_ids, f"S7 quality ids {q_ids}")
    h = jload(hp)
    h["stages"][0].update(status="completed", commit=box.c0)
    jdump(hp, h)
    cp_ = stage_io.Ctx(p4)
    expect((cp_.stage_id, cp_.session) == ("S1", "perf") and cp_.perf_dir() == (p4 / "paths" / "S1").resolve(), "perf cursor ctx")
    expect(stage_io.Ctx(p4, perf_dir=p4 / "x").perf_dir() == p4 / "x", "explicit perf_dir argument wins")
    pdv = {"profile_sha": "s", "pct": 60, "points": []}
    (p4 / "paths" / "S1").mkdir(parents=True)

    def s7pd():
        return {r[2]: r[3] for r in stage_io.check_stage("S7", p4, ("produces",))}.get("platform-derived")

    jdump(p4 / "platform-derived.json", pdv)
    expect(s7pd() is False, "S7 platform-derived must not read the task root in a path perf session")
    jdump(p4 / "paths" / "S1" / "platform-derived.json", pdv)
    expect(s7pd() is True, "S7 platform-derived reads paths/<sid>/ in a path perf session")
    for i in (1, 2):
        h["stages"][i].update(status="completed", commit=box.c0)
    jdump(hp, h)
    d_ctx = stage_io.Ctx(p4)
    expect(d_ctx.session == "done" and d_ctx.perf_dir() == p4.resolve(), f"after PATH-DONE: {d_ctx.session} {d_ctx.perf_dir()}")
    d_ids = [r[2] for r in stage_io.check_stage("S7", p4, ("consumes", "produces"))]
    expect("plan-md" in d_ids and not {"platform-derived", "perf-targets", "profile-trusted"} & set(d_ids),
           f"S7 after PATH-DONE keeps session items: {d_ids}")

    # U3: S6p session-start (positive control: the fresh file is ok; each mutation fails)
    clear_current_task(root)  # path-start set the current task; task.py create refuses a new top-level task (R1)
    p5, r5 = box.task(spec_only_scope())
    env.epic("confirm", r5, "--by", "user")
    expect(env.epic("path-start", r5).returncode == 0, "path-start for S6p")
    hp5 = p5 / "path-handoff.json"
    good5 = jload(hp5)

    def s6p():
        return {r[2]: (r[3], r[4]) for r in stage_io.check_stage("S6p", p5, ("consumes",))}

    expect(s6p()["session-start"][0] is True and s6p()["prior-handoff"][0] is True, f"S6p fresh: {s6p()}")
    bad = jload(hp5)
    del bad["stages"][0]["start"]
    jdump(hp5, bad)
    ok, text = s6p()["session-start"]
    expect(not ok and "start.head" in text, f"S6p without start.head: {ok} {text!r}")
    jdump(hp5, good5)
    bad = jload(hp5)
    tree = subprocess.run(["git", "write-tree"], cwd=root, capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    orphan = subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit-tree", tree, "-m", "orphan"],
                            cwd=root, capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    bad["stages"][0]["start"]["head"] = orphan
    jdump(hp5, bad)
    ok, text = s6p()["session-start"]
    expect(not ok and "not an ancestor" in text, f"S6p with a non-ancestor start.head: {ok} {text!r}")
    jdump(hp5, good5)
    git_commit(root, "c1")
    expect(s6p()["session-start"][0] is True, "S6p with start.head an ancestor of a later HEAD")
    # prior-handoff: a pending skip entry before the cursor is not finished (the cursor skips it, the predicate does not)
    bad = jload(hp5)
    bad["stages"][0]["skip"] = {"reason": "x", "flags": {}}
    jdump(hp5, bad)
    ok, text = s6p()["prior-handoff"]
    expect(not ok and "S1/quality" in text, f"S6p prior-handoff with an unfinished entry before the cursor: {ok} {text!r}")
    jdump(hp5, good5)
    expect(s6p()["prior-handoff"][0] is True, "S6p prior-handoff restored")


def test_perf_targets_per_metric_pct():
    """WP-H R1/R2: per-metric pct and priority in perf-targets.yaml."""
    import stage_io
    pd = {"profile_sha": "sha1", "pct": 60,
          "points": [{"ctx": 4096, "decode_bound_tok_s": 30.0, "prefill_bound_tok_s": 900.0}]}
    dec = {"id": "decode", "cap": "ar_decode", "unit": "tok/s", "higher_is_better": True,
           "bound": 30, "min": 18, "ctx": 4096}
    pre = {"id": "prefill", "cap": "prefill", "unit": "tok/s", "higher_is_better": True,
           "bound": 900, "min": 540, "ctx": 4096}

    def run(d, metrics, **top):
        tgt = {"profile_sha": "sha1", "pct": 60, "metrics": metrics}
        tgt.update(top)
        put(d / "platform-derived.json", pd)
        (d / "perf-targets.yaml").write_text(json.dumps(tgt), encoding="utf-8")  # JSON is YAML
        return stage_io._perf_targets_ok(stage_io.Ctx(d), [])

    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        ok, why = run(d, [dec, dict(pre, pct=50, min=450, priority=2)], pct_user_quote="user: prefill 50")
        expect(ok, f"per-metric pct with matching min and quote: {why}")
        ok, why = run(d, [dec, dict(pre, pct=50, min=540)], pct_user_quote="q")
        expect(not ok and "min" in why, f"per-metric pct with a mismatching min: {ok} {why!r}")
        ok, why = run(d, [dec, dict(pre, pct=50, min=450)])
        expect(not ok and "pct_user_quote" in why, f"differing per-metric pct without quote: {ok} {why!r}")
        ok, why = run(d, [dec, pre])
        expect(ok, f"absent per-metric pct falls back to top-level: {why}")
        ok, why = run(d, [dec, dict(pre, priority="x")])
        expect(not ok and "priority" in why, f"non-int priority: {ok} {why!r}")
        ok, why = run(d, [dec, dict(pre, pct=0)])
        expect(not ok and "pct" in why, f"pct 0: {ok} {why!r}")
        # v2 basis: pct_by_metric (decode 80 tier-penalized target, prefill 60) needs no quote when matched
        pd.update(pct=80, pct_by_metric={"decode": 80, "prefill": 60})
        ok, why = run(d, [dict(dec, pct=80, min=24), pre])
        expect(ok, f"v2 per-metric pct matching pct_by_metric: {why}")
        ok, why = run(d, [dec, pre])
        expect(not ok and "decode 60 vs 80" in why, f"v2 decode at 60 without quote: {ok} {why!r}")
        # WP-STAGEPCT: ids like decode_4k / prefill_4k resolve pct_by_metric by metric family
        pd.update(pct=75, pct_by_metric={"decode": 75, "prefill": 60})
        ok, why = run(d, [dict(dec, id="decode_4k", pct=75, min=22.5),
                          dict(pre, id="prefill_4k", pct=60)])
        expect(ok, f"family lookup decode_4k 75 / prefill_4k 60: {why}")
        ok, why = run(d, [dict(dec, id="decode_4k", pct=75, min=22.5),
                          dict(pre, id="prefill_4k", pct=75, min=675)])
        expect(not ok and "prefill_4k 75 vs 60" in why and "pct_user_quote" in why,
               f"prefill_4k at 75 without quote: {ok} {why!r}")


def test_perf_targets_basis_key():
    """WP-SR2 C-BASISKEY: a metric names the platform-derived key its bound is checked against (ctx 4096: perf points
    are the 4k / 8k sweep cases)."""
    import stage_io
    pd = {"profile_sha": "sha1", "pct": 60,
          "points": [{"ctx": 4096, "decode_bound_tok_s": 75.0, "spec_decode_bound_tok_s": 120.0}]}
    m = {"id": "decode", "cap": "ar_decode", "unit": "tok/s", "higher_is_better": True,
         "bound": 120, "min": 72, "ctx": 4096, "basis_key": "spec_decode_bound_tok_s"}

    def run(d, metric, point=None):
        put(d / "platform-derived.json", dict(pd, points=[point or pd["points"][0]]))
        (d / "perf-targets.yaml").write_text(json.dumps(
            {"profile_sha": "sha1", "pct": 60, "metrics": [metric]}), encoding="utf-8")
        return stage_io._perf_targets_ok(stage_io.Ctx(d), [])

    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        ok, why = run(d, m)
        expect(ok, f"basis_key matching the point: {why}")
        ok, why = run(d, dict(m, bound=121.2, min=72.72))
        expect(not ok and "differs" in why, f"basis_key bound off by 1%: {ok} {why!r}")
        ok, why = run(d, m, {"ctx": 4096, "decode_bound_tok_s": 75.0})
        expect(not ok and "missing" in why and "spec_decode_bound_tok_s" in why, f"basis_key absent: {ok} {why!r}")


def test_stage_io_guard_hints():
    rows = json.loads((SCRIPTS_DIR.parent / "stage-io.json").read_text(encoding="utf-8"))
    rows = rows.get("stages", rows) if isinstance(rows, dict) else rows
    hint = {r["stage"]: r.get("hint", "") for r in rows}
    expect("guard" not in hint["S3"], f"S3 hint must not mention guards: {hint['S3']!r}")
    expect("acceptance_catalog.py guards" in hint["S7"], f"S7 hint: {hint['S7']!r}")
    print("PASSED test_stage_io_guard_hints")


def pr_review_rows(root):
    """R9: pipelines key. A pr-review task sees S0, S0b, S1b, R0..R6 and n/a for S1..S10; an FE task sees no R row."""
    import stage_io
    tasks = root / ".laiath" / "tasks"
    pr, fe = tasks / "prr", tasks / "fee"
    for d, tt in ((pr, "pr-review"), (fe, "feature-enable")):
        d.mkdir(parents=True, exist_ok=True)
        put(d / "task.json", {"meta": {"task_type": tt}})

    def na(d, st):
        rows = stage_io.check_stage(st, d, ("consumes", "produces"))
        return len(rows) == 1 and rows[0][1] == "n/a"

    table = stage_io.load_table()
    ids = [r["stage"] for r in table["stages"]]
    for st in ("S0", "S0b", "S1b", "R0", "R1", "R1b", "R2", "R2b", "R3", "R4", "R5", "R6", "R7"):
        expect(st in ids, f"stage row {st} missing")
        expect(not na(pr, st), f"{st} must apply to a pr-review task")
        if st.startswith("R"):
            expect(na(fe, st), f"{st} must be n/a for a feature-enable task")
    for st in ("S1", "S2", "S3", "S4", "S5", "S5m", "S6", "S7", "S8", "S9", "S10"):
        expect(na(pr, st), f"{st} must be n/a for a pr-review task")
        expect(not na(fe, st) or st in ("S5", "S5m", "S6", "S10"), f"{st} must apply to a feature-enable task")
    cp = sio(root, "order", "--user-confirm")
    expect(cp.returncode == 0 and "pr-run-confirm R4" in cp.stdout and "platform-confirm S1" in cp.stdout,
           f"order --user-confirm must list pr-run-confirm: {cp.stdout!r}")
    cp = sio(root, "order")
    expect("S0 typed entry [always; pipelines enable,pr-review]" in cp.stdout and "R4 run tests [always; pipelines pr-review]" in cp.stdout,
           f"order prints pipelines: {cp.stdout[:300]!r}")
    expect(ids.index("R7") == ids.index("R6") + 1, "R7 row must follow R6")
    print("stage-io pr-review pipeline ok")


def pr_review_preflight_wiring():
    """R0 produces model-source; R0b preflight row; R1/R4 consume the preflight checks."""
    import stage_io
    rows = {r["stage"]: r for r in stage_io.load_table()["stages"]}

    def ids(st, kind):
        return [p["id"] for p in rows[st].get(kind, [])]

    expect("model-source" in ids("R0", "produces"), "R0 must produce model-source")
    expect("R0b" in rows, "R0b row missing")
    expect(rows["R0b"].get("pipelines") == ["pr-review"], f"R0b pipelines: {rows['R0b'].get('pipelines')!r}")
    expect("user_confirm" not in rows["R0b"], "R0b must carry no user_confirm")
    expect("pr-preflight-r1" in ids("R0b", "produces"), "R0b must produce pr-preflight-r1")
    expect("pr-preflight-r1" in ids("R1", "consumes"), "R1 must consume pr-preflight-r1")
    expect("pr-preflight-r4" in ids("R4", "consumes"), "R4 must consume pr-preflight-r4")
    expect(rows["R4"].get("user_confirm", {}).get("id") == "pr-run-confirm", "R4 must keep pr-run-confirm")
    print("stage-io pr-review preflight wiring ok")


def main() -> int:
    with tempfile.TemporaryDirectory() as t:
        import stage_io
        env, root, parent, prel, _scope = setup(Path(t))
        expect(env.epic("confirm", prel, "--by", "user").returncode == 0, "confirm")
        sp0 = sio(root, "check", "S5", str(parent), "--kind", "produces")
        expect(re.search(r"^STAGE-IO S5 produces session-prompts missing", sp0.stdout, re.M),
               f"S5 session-prompts before create: {sp0.stdout!r}")
        expect(env.epic("create", prel).returncode == 0, "create")
        sp1 = sio(root, "check", "S5", str(parent), "--kind", "produces")
        expect(re.search(r"^STAGE-IO S5 produces session-prompts ok", sp1.stdout, re.M),
               f"S5 session-prompts after create: {sp1.stdout!r}")
        h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
        d = stage_dirs(root, parent)  # v2 handoff: quality children (perf entries are skip rows with no task)

        # consume missing -> exit 1 with a missing line; --flag-only prints the line and exits 0
        cp = sio(root, "check", "S6", str(d["S2"]))
        expect(cp.returncode == 1, f"S6 on S2 without a handoff must exit 1, got {cp.returncode}: {cp.stdout}")
        expect(re.search(r"^STAGE-IO S6 consumes prior-handoff missing: ", cp.stdout, re.M), f"line: {cp.stdout!r}")
        fp = sio(root, "check", "S6", str(d["S2"]), "--flag-only")
        expect(fp.returncode == 0 and "missing" in fp.stdout, f"--flag-only {fp.returncode} {fp.stdout!r}")
        # not an epic stage child: S6 and S5 do not apply (no consume lines)
        sp = sio(root, "check", "S6", str(parent))
        expect(sp.returncode == 0 and "consumes" not in sp.stdout and "n/a" in sp.stdout, f"n/a: {sp.stdout!r}")

        # the consume appears (stage S1 exits) -> exit 0
        s2 = stage_io.Ctx(d["S2"])
        expect(not stage_io._prior_handoff(s2, [])[0] and not stage_io._base_commit(s2, [])[0],
               "S2 quality with a pending skip entry before it and a null base must be missing (no None == None)")
        cp = env.epic("stage-exit", f".laiath/tasks/{d['S1'].name}", "--commit", "c1")
        expect(cp.returncode == 0, f"stage-exit S1: {cp.stderr}")
        # the quality exit finishes the skip entry and writes the S2 base (epic.py, WP30b): no hand patch
        h0 = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
        sk = next(e for e in h0["stages"] if (e["stage"], e["session"]) == ("S1", "perf"))
        expect(sk["task"] is None and sk["status"] == "skipped" and sk["commit"] == "c1", f"S1 perf skip entry: {sk}")
        s2 = stage_io.Ctx(d["S2"])
        expect(stage_io._prior_handoff(s2, [])[0] and stage_io._base_commit(s2, [])[0], "S2 quality after a skipped skip entry")
        cp = sio(root, "check", "S6", str(d["S2"]))
        expect(cp.returncode == 0 and "missing" not in cp.stdout, f"S6 after handoff: {cp.returncode} {cp.stdout!r}")

        cp = env.epic("stage-exit", f".laiath/tasks/{d['S2'].name}", "--commit", "c2")
        expect(cp.returncode == 0, f"stage-exit S2: {cp.stderr}")

        # stage-exit refuses on a missing produce (invalid handoff entry): exits 1, writes nothing
        hp = parent / "handoff.json"
        bad = json.loads(hp.read_text(encoding="utf-8"))
        del next(e for e in bad["stages"] if (e["stage"], e["session"]) == ("S3", "quality"))["known_limits"]
        hp.write_text(json.dumps(bad, indent=2), encoding="utf-8")
        before = hp.read_text(encoding="utf-8")
        cp = env.epic("stage-exit", f".laiath/tasks/{d['S3'].name}", "--commit", "c3")
        expect(cp.returncode == 1, f"stage-exit with a bad handoff must exit 1, got {cp.returncode}")
        expect("STAGE-IO S10 produces handoff-valid missing" in cp.stderr, f"stderr: {cp.stderr!r}")
        expect(hp.read_text(encoding="utf-8") == before, "refused stage-exit modified the handoff")
        status = json.loads((d["S3"] / "task.json").read_text(encoding="utf-8")).get("status")
        expect(status != "completed", f"refused stage-exit marked the task {status}")

        # S8 produces check-briefs reports missing for a brief dir with a level-2 problem (est_calls > 50, no Re-estimate)
        td = root / ".laiath" / "tasks" / "s8-bad-brief"
        (td / "wp").mkdir(parents=True)
        (td / "wp" / "WP1.md").write_text("# WP1" + chr(10) + "est_calls: 99" + chr(10), encoding="utf-8")
        cp = sio(root, "check", "S8", str(td), "--kind", "produces")
        expect(cp.returncode == 1 and re.search(r"^STAGE-IO S8 produces check-briefs missing: ", cp.stdout, re.M),
               f"S8 bad brief: {cp.returncode} {cp.stdout!r}")

        # U-WP28e: S1 profile-file rule covers linux rows (windows the same; other os skips it)
        import types
        pdir = root / ".laiath" / "tasks" / "s1-os"
        pdir.mkdir(parents=True)
        (root / ".laiath" / "platforms").mkdir(exist_ok=True)
        ctx = types.SimpleNamespace(root=root, task_dir=pdir)

        def s1(os_name, source="tool", pid="px"):
            row = {"id": pid, "os": os_name, "exec_target": {"kind": "ssh", "ref": "h"}, "source": source}
            if source == "user":
                row["user_quote"] = "run it there"
            (pdir / "platforms-input.json").write_text(json.dumps([row]), encoding="utf-8")
            return stage_io._platforms_input_ok(ctx, [])

        for o in ("linux", "windows"):
            ok, why = s1(o)
            expect(not ok and "has no profile file in .laiath/platforms/" in why and "platform_profile.py measure" in why,
                   f"{o} row without profile file: {ok} {why!r}")
            (root / ".laiath" / "platforms" / "px.json").write_text("{}", encoding="utf-8")
            expect(s1(o)[0], f"{o} row with profile file must pass")
            (root / ".laiath" / "platforms" / "px.json").unlink()
        ok, why = s1("macos")
        expect(ok, f"macos row must not need a profile file: {why!r}")
        ok, why = s1("linux", source="user")  # RT-8
        expect(not ok and "platform_profile.py measure" in why, f"linux source user without profile file: {ok} {why!r}")
        # an in-flight or stale measure marker is named in the no-profile message (R1-rework-5)
        marker = root / ".laiath" / "platforms" / "px.measuring"
        marker.write_text(json.dumps({"pid": os.getpid(), "started_at": "2026-11-08T10:00:00+00:00"}), encoding="utf-8")
        ok, why = s1("linux")
        expect(not ok and "measure in flight since 2026-11-08T10:00:00+00:00 (pid %d): wait for it" % os.getpid() in why
               and "run platform_profile.py measure" not in why, f"live measure marker: {ok} {why!r}")
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        marker.write_text(json.dumps({"pid": gone.pid, "started_at": "2026-11-08T10:00:00+00:00"}), encoding="utf-8")
        ok, why = s1("linux")
        expect(not ok and "stale measure marker (pid %d gone): re-run measure" % gone.pid in why
               and "platform_profile.py measure" in why, f"stale measure marker: {ok} {why!r}")
        marker.write_text("not json", encoding="utf-8")
        ok, why = s1("linux")
        expect(not ok and "has no profile file in .laiath/platforms/" in why and "measure marker" not in why
               and "in flight" not in why, f"unreadable measure marker is ignored: {ok} {why!r}")
        marker.unlink()
        for conf, want in (("someone", True), (None, False)):
            (root / ".laiath" / "platforms" / "lx.json").write_text(
                json.dumps({"os": "linux", "trusted": True, "confirmed_by": conf}), encoding="utf-8")
            expect(stage_io._profile_trusted(ctx, ["lx"])[0] is want, f"_profile_trusted confirmed_by={conf}")
        # S0b host readiness: order/next, @host-ready-ok n/a, fail and pass cases (fixed call count, no loops over spawns)
        cp = sio(root, "order", "--brief")
        ids = [ln.split()[0] for ln in cp.stdout.splitlines() if ln.strip()]
        expect(cp.returncode == 0 and ids[:3] == ["S0", "S0b", "S1"], f"order must list S0b between S0 and S1: {ids[:4]}")

        def hr(task_type, workflow=None, data=None):
            hd = root / ".laiath" / "tasks" / "s0b"
            hd.mkdir(parents=True, exist_ok=True)
            meta = {"task_type": task_type}
            if workflow:
                meta["workflow"] = workflow
            put(hd / "task.json", {"meta": meta})
            hp = hd / "host-ready.json"
            if data is None:
                hp.unlink(missing_ok=True)
            else:
                put(hp, data)
            rows = stage_io.check_stage("S0b", hd, ("produces",))
            return rows[0][3], rows[0][4]

        good = {"schema": "laiath.host-ready/v1", "items": [{"id": "ram", "status": "fail"}]}
        expect(hr("doc")[0], "S0b must be n/a (pass) for a light task without host-ready.json")
        ok, why = hr("model-enable")
        expect(not ok and "host_ready.py check --task .laiath/tasks/s0b" in why, f"heavy without host-ready.json: {ok} {why!r}")
        expect(hr("model-enable", data=good)[0], "heavy with a valid file (an item with status fail) must pass")
        expect(hr("doc", data=good)[0], "light task with a valid file passes")
        unk = {"schema": "laiath.host-ready/v1", "items": [{"id": "ram", "status": "unknown"}, {"id": "git", "status": "unknown"}]}
        ok, why = hr("model-enable", data=unk)
        expect(not ok and "--exec <target>" in why and "every item is unknown" in why, f"all-unknown record must fail naming --exec: {ok} {why!r}")
        ok, why = hr("doc", data=unk)
        expect(not ok and "delete host-ready.json when this task uses no box" in why, f"light all-unknown record must also say how to skip: {ok} {why!r}")
        mixed = {"schema": "laiath.host-ready/v1", "items": [{"id": "ram", "status": "unknown"}, {"id": "git", "status": "ok"}]}
        expect(hr("model-enable", data=mixed)[0], "a record with one non-unknown item must pass")
        expect(not hr("doc", data={"schema": "laiath.host-ready/v1", "items": []})[0], "light task with an existing empty-items file fails")
        expect(not hr("model-enable", data={"schema": "wrong", "items": good["items"]})[0], "wrong schema must fail")
        expect(not hr("feature-enable", data={"schema": "laiath.host-ready/v1", "items": []})[0], "empty items must fail")
        expect(hr("feature-enable", workflow="research")[0], "research workflow is n/a")
        s0b_next = stage_io.next_stage(root / ".laiath" / "tasks" / "s0b")  # last state: feature-enable research, no host-ready.json
        expect(s0b_next[0] != "S0b", f"next must not stop at S0b for a research task: {s0b_next[0]}")
        pr_review_rows(root)
        pr_review_preflight_wiring()
    with tempfile.TemporaryDirectory() as t2:
        sessions_rows(Path(t2))
    with tempfile.TemporaryDirectory() as t3:
        path_mode_rows(t3)
    test_perf_targets_per_metric_pct()
    test_perf_targets_basis_key()
    test_stage_io_guard_hints()
    print("stage-io refuse ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
