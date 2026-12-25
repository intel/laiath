#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP2a: `epic.py path-start` (path mode: one task, gated sessions), the path-handoff validator, `confirm --mode`, the
create / merge refusals and the session resolver; WP2b: stage-exit, perf-followup, waive, context and show in path
mode; through the real CLI in a temp repo.
Plain script: `python .laiath/scripts/tests/_test_epic_path_mode.py`.
Every subprocess is one bounded call (timeout 120); no loops that spawn, no re-invocation. Timestamps that decide a
re-confirm check are written explicitly (RT-56), never two `now()` calls in the same second."""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
from _test_epic import expect, make_repo, Env, build_scope  # noqa: E402
import _test_scope_validate as tsv  # noqa: E402
import capabilities  # noqa: E402
import epic  # noqa: E402
import task_types  # noqa: E402

PAST = "2000-01-01T00:00:00Z"
CONFIRM_OLD = "2001-01-01T00:00:00Z"  # after PAST, before any real clock reading
CONFIRM_NEW = "2999-01-01T00:00:00Z"  # after every real clock reading
PRD = "Please enable the spec decode path only.\n"
QUOTE = "enable the spec decode path"
PERF_QUOTE = "Perf for the batch path is not needed."


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def jdump(p: Path, d) -> None:
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")


def git_commit(root: Path, msg: str) -> str:
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "--allow-empty", "-q", "-m", msg],
                   cwd=root, check=True, timeout=120)
    cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=120)
    return cp.stdout.strip()


def hl(env: Env, *args):
    """One headless epic.py call (the variable is set only for this call)."""
    os.environ["LAIATH_HEADLESS_GOAL"] = "1"
    try:
        return env.epic(*args)
    finally:
        os.environ.pop("LAIATH_HEADLESS_GOAL", None)


def base_scope() -> dict:
    """Three path stages: S1 ar, S2 spec_solo, S3 batch (cb_ar + cb_spec)."""
    sc = tsv._path_scope()
    sc["task_type"] = "feature-enable"
    sc["capabilities_subject"] = {"kind": "feature", "id": "toy-feature"}
    sc["feature_modules"] = ["engine", "kernel"]
    return sc


def spec_only_scope() -> dict:
    """`ar` dropped: S1 spec_solo, S2 batch (cb_spec only) whose perf session is skipped by the user's quote."""
    sc = base_scope()
    s1 = {"id": "S1", "title": "spec", "depends_on": [], "exit_criteria": ["x"], "capabilities": [],
          "path": "spec_solo", "path_parts": ["spec_solo"], "score": tsv._score()}
    s2 = {"id": "S2", "title": "batch", "depends_on": ["S1"], "exit_criteria": ["x"], "capabilities": [],
          "path": "batch", "path_parts": ["cb_spec"], "score": tsv._score(),
          "perf_session": "skipped", "perf_session_quote": PERF_QUOTE}
    sc["roadmap"] = [s1, s2]
    sc["paths_dropped"] = [{"path": "ar", "reason": "the feature hangs off the spec decode entry only"}]
    return sc


def request_map(scope: dict, asked: dict) -> list:
    out = []
    for s in capabilities.roadmap_sessions(scope):
        if s["skip_reason"]:
            continue
        key = f"{s['stage']}/{s['session']}"
        if key in asked:
            out.append({"stage": s["stage"], "session": s["session"], "requested": True, "quote": asked[key],
                        "reason": ""})
        else:
            out.append({"stage": s["stage"], "session": s["session"], "requested": False, "quote": "",
                        "reason": "not in the request, only the spec path is asked"})
    return out


class Box:
    """One temp repo with a first commit; `task()` adds a typed task directory carrying prd.md and scope.json."""

    def __init__(self, tmp: Path):
        self.root = make_repo(tmp)
        for rel_dir, name, text in (("docs/features", "platform-properties.json", json.dumps(tsv.PROPS)),
                                    ("docs/features", "feature-registry.yaml",
                                     "features:\n" + "".join(f"  - feature_id: {f}\n    x: 1\n"
                                                             for f in ("hierarchical-kv", "gdn-hybrid")))):
            (self.root / rel_dir).mkdir(parents=True, exist_ok=True)
            (self.root / rel_dir / name).write_text(text, encoding="utf-8")
        self.env = Env(self.root, tmp / "stub.log")
        self.c0 = git_commit(self.root, "c0")
        self.n = 0

    def task(self, scope: dict, prd: str = PRD):
        self.n += 1
        cp = self.env.task("create", f"Toy FE {self.n}", "--slug", f"toy-fe-{self.n}", "--assignee", "tester")
        expect(cp.returncode == 0, f"task create: {cp.stderr}")
        rel_ = cp.stdout.strip().splitlines()[-1]
        parent = self.root / rel_
        (parent / "prd.md").write_text(prd, encoding="utf-8")
        (parent / "scope").mkdir(parents=True, exist_ok=True)
        jdump(parent / "scope" / "scope.json", scope)
        return parent, rel_

    def children(self, parent: Path) -> list:
        return sorted(p.name for p in (self.root / ".laiath" / "tasks").iterdir() if p.name != parent.name
                      and (p / "task.json").is_file() and jload(p / "task.json").get("parent") == parent.name)


def sections(text: str) -> dict:
    parts = re.split(r"^## (S\d+ (?:quality|perf))$", text, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def keys(h: dict) -> list:
    return [(e["stage"], e["session"]) for e in h["stages"]]


def gate(parent: Path, cases: list, head: str, perf_rows=None, gate_clear: bool = True) -> None:
    """Fixture gate: a testset whose cases own sessions through `wp:` and a validation-status.json at `head`.
    `perf_rows` = {metric id: (value, base)} adds one fresh PASS perf case P1."""
    ts = "cases:\n" + "".join(f"  - id: {cid}\n    wp: {json.dumps(wp)}\n" for cid, wp in cases)
    (parent / "validation-testset.yaml").write_text(ts, encoding="utf-8")
    taxo = []
    if perf_rows:
        perf = [{"metric": f"roofline.{k}", "value": v, "base": b, "ratio": v / b} for k, (v, b) in perf_rows.items()]
        taxo.append({"id": "P1", "state": "fresh", "last_outcome": "PASS", "last_run_at": "2026-12-01T00:00:00+00:00",
                     "last_commit": head, "perf": perf})
    jdump(parent / "validation-status.json", {"head_commit": head, "taxonomy": {"unclassified": {"x": taxo}},
                                               "summary": {"gate_clear": gate_clear, "gate_ready": gate_clear}})


def perf_files(parent: Path, sid: str, mid: str) -> None:
    d = parent / "paths" / sid
    d.mkdir(parents=True, exist_ok=True)
    jdump(d / "platform-derived.json", {"profile_sha": "sha30b", "pct": 60,
                                        "points": [{"ctx": 4096, "decode_bound_tok_s": 30.0, "prefill_bound_tok_s": 900.0}]})
    (d / "perf-targets.yaml").write_text(
        f"profile_sha: sha30b\npct: 60\nmetrics:\n  - id: {mid}\n    cap: ar_decode\n    unit: tok/s\n"
        "    higher_is_better: true\n    bound: 30\n    min: 18\n    ctx: 4096\n    source: fixture\n", encoding="utf-8")


def test_refusals(box: Box) -> None:
    env, root = box.env, box.root
    # (a) FE roadmap: confirm without --mode then create keeps working; path-start after create refuses
    parent, rel_ = box.task(base_scope())
    expect(env.epic("confirm", rel_, "--by", "user").returncode == 0, "confirm")
    rc = jload(parent / "handoff.json")["roadmap_confirmed"]
    expect("mode" not in rc, f"confirm without --mode stored a mode: {rc}")
    cp = env.epic("create", rel_)
    expect(cp.returncode == 0, f"create after plain confirm: {cp.stderr}")
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 1 and "handoff.json has stages" in cp.stderr, f"path-start after create: {cp.stderr}")
    expect(not (parent / epic.PATH_HANDOFF).exists(), "path-start after create wrote a file")
    # (b) path-handoff.json then create
    parent, rel_ = box.task(base_scope())
    env.epic("confirm", rel_, "--by", "user")
    expect(env.epic("path-start", rel_).returncode == 0, "path-start")
    cp = env.epic("create", rel_)
    expect(cp.returncode == 1 and epic.PATH_HANDOFF in cp.stderr, f"create after path-start: {cp.returncode} {cp.stderr}")
    expect(box.children(parent) == [], "create after path-start made children")
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 1 and "exists" in cp.stderr, f"second path-start without --rebuild: {cp.stderr}")
    # (c) explicit --mode scope: create refuses (FE and a 2-stage ME), path-start accepts the FE one
    parent, rel_ = box.task(base_scope())
    env.epic("confirm", rel_, "--by", "user", "--mode", "scope")
    expect(jload(parent / "handoff.json")["roadmap_confirmed"].get("mode") == "scope", "confirm --mode scope not stored")
    cp = env.epic("create", rel_)
    expect(cp.returncode == 1 and "mode scope" in cp.stderr, f"FE create with mode scope: {cp.returncode} {cp.stderr}")
    expect(box.children(parent) == [], "FE create with mode scope made children")
    expect(env.epic("path-start", rel_).returncode == 0, "path-start with confirmed mode scope")
    cp = env.task("create", "Toy ME", "--slug", "toy-me", "--assignee", "tester")
    expect(cp.returncode == 0, cp.stderr)
    me_rel = cp.stdout.strip().splitlines()[-1]
    me_parent = root / me_rel
    build_scope(root, me_parent, perf_skip=True)
    with open(me_parent / "prd.md", "a", encoding="utf-8") as f:
        f.write("\nPerf is not needed for the toy stages.\n")
    env.epic("confirm", me_rel, "--by", "user", "--mode", "scope")
    cp = env.epic("create", me_rel)
    expect(cp.returncode == 1 and "mode scope" in cp.stderr, f"ME create with mode scope: {cp.returncode} {cp.stderr}")
    # (d) path-start on an ME roadmap (no path stage)
    cp = env.epic("path-start", me_rel)
    expect(cp.returncode == 1 and "no path stage" in cp.stderr, f"path-start on ME: {cp.returncode} {cp.stderr}")
    # (e) explicit mode epic
    parent, rel_ = box.task(base_scope())
    env.epic("confirm", rel_, "--by", "user", "--mode", "epic")
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 1 and "mode epic" in cp.stderr, f"path-start with mode epic: {cp.returncode} {cp.stderr}")
    # (f) session-merge.json
    parent, rel_ = box.task(base_scope())
    env.epic("confirm", rel_, "--by", "user")
    (parent / epic.MERGE_RECORD).write_text("{}", encoding="utf-8")
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 1 and epic.MERGE_RECORD in cp.stderr, f"path-start with session-merge.json: {cp.stderr}")
    # (g) interactive without confirm
    parent, rel_ = box.task(base_scope())
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 1 and "not confirmed" in cp.stderr, f"path-start without confirm: {cp.returncode} {cp.stderr}")
    # (h) headless merge after path-start; headless create is the old refusal
    parent, rel_ = box.task(base_scope())
    env.epic("confirm", rel_, "--by", "user")
    expect(env.epic("path-start", rel_).returncode == 0, "path-start before merge")
    cp = hl(env, "merge", rel_)
    expect(cp.returncode == 1 and epic.PATH_HANDOFF in cp.stderr, f"merge after path-start: {cp.returncode} {cp.stderr}")
    expect(not (parent / epic.MERGE_PRD).exists(), "merge wrote a prd after path-start")
    # (i) the lifted entry
    e = epic._handoff_entry("S1", "quality", "t")
    expect("shared_sha" not in e and e["status"] == "pending" and "skip" not in e, f"entry {e}")
    expect(epic._handoff_entry("S1", "quality", "t", None, "abc")["shared_sha"] == "abc", "shared_sha lost")
    print("path-mode refusals ok")


def test_interactive(box: Box) -> None:
    env, root = box.env, box.root
    sc = spec_only_scope()
    parent, rel_ = box.task(sc)
    env.epic("confirm", rel_, "--by", "user")
    cp = env.epic("path-start", rel_)
    expect(cp.returncode == 0, f"path-start: {cp.stdout}{cp.stderr}")
    expect("PATH-NEXT S1/quality" in cp.stdout, f"path-start output: {cp.stdout}")
    h = jload(parent / epic.PATH_HANDOFF)
    expect(keys(h) == [("S1", "quality"), ("S1", "perf"), ("S2", "quality"), ("S2", "perf")], f"entry order {keys(h)}")
    expect(h["selection"] == "roadmap" and h["roadmap_confirmed"]["by"] == "user", f"top keys {h}")
    expect(isinstance(h.get("created_at"), str), "created_at missing")
    s2p = h["stages"][3]
    expect(s2p["status"] == "pending" and s2p["task"] is None and s2p["skip"]["reason"] == "path:batch=skipped",
           f"S2 perf skip entry {s2p}")
    expect([e["perf_dir"] for e in h["stages"]] == [None, "paths/S1", None, "paths/S2"], "perf_dir values")
    expect(h["stages"][0]["start"]["head"] == box.c0 and all("start" not in e for e in h["stages"][1:]),
           f"start.head {[e.get('start') for e in h['stages']]}")
    expect(all(e["task"] == parent.name for e in h["stages"][:3]), "live entries name the task")
    expect(box.children(parent) == [] and not (parent / "session-prompts.md").exists()
           and not (parent / "paths").exists(), "path mode created children, prompts or perf dirs")
    scope = jload(parent / "scope" / "scope.json")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    expect(task_types.path_cursor(parent) == ("S1", "quality"), f"cursor {task_types.path_cursor(parent)}")
    expect(task_types.chosen_mode(parent) == "scope", "chosen_mode of a path task")
    # resolver: a path task resolves to its cursor entry; a plain task refuses
    ctx = epic._session_ctx(rel_, root)
    expect(ctx is not None and ctx.mode == "path" and (ctx.sid, ctx.session, ctx.idx) == ("S1", "quality", 0),
           f"resolver {ctx}")
    # validator: mangled schema, and a hand-written `not requested:` entry in an interactive file
    bad = copy.deepcopy(h)
    bad["schema"] = "laiath.path-handoff/v0"
    expect(any("schema" in f for f in epic.path_handoff_findings(bad, scope)), "mangled schema not reported")
    bad = copy.deepcopy(h)
    bad["stages"][1].update(task=None, skip={"reason": "not requested: written by hand here", "flags": {}})
    got = epic.path_handoff_findings(bad, scope)
    expect(any(f.startswith("path-skip-provenance") for f in got), f"hand-written skip not caught: {got}")
    # prd
    text = (parent / epic.PATH_PRD).read_text(encoding="utf-8")
    sec = sections(text)
    expect(sorted(sec) == ["S1 perf", "S1 quality", "S2 quality"], f"prd sections {sorted(sec)}")
    expect("## Exit criteria" in text, "prd lacks ## Exit criteria")
    expect("compared with the reference engine or HF output" in text, "prd lacks the C7 phrase")
    expect("- fe-path-ar (quality" in sec["S1 quality"], "fe-path-ar acceptance line missing in the spec_solo quality session")
    expect("fe-path-ar" not in sec["S2 quality"], "fe-path-ar leaked into the batch session")
    expect("fe-path-spec-solo-speedup" in sec["S1 perf"], "S1 perf lacks its ratio entry")
    expect("fe-path-spec-solo-speedup" not in sec["S1 quality"], "ratio entry moved without a skipped perf session")
    q2 = sec["S2 quality"]
    expect("fe-path-cb-spec-fused-verify" in q2 and "ratio pass rule" in q2,
           "batch quality lacks the ratio entries of its skipped perf session")
    expect(f"{epic.PATH_HANDOFF}" in text and "Epic: " not in text, "prd header names the epic handoff")
    print("path-mode interactive ok")


def test_headless(box: Box) -> None:
    env = box.env
    sc = base_scope()
    sc["request_map"] = request_map(sc, {"S2/quality": QUOTE})
    parent, rel_ = box.task(sc)
    cp = hl(env, "path-start", rel_)
    expect(cp.returncode == 0, f"headless path-start: {cp.stdout}{cp.stderr}")
    h = jload(parent / epic.PATH_HANDOFF)
    expect(h["selection"] == "request_map" and h["roadmap_confirmed"] is None, f"top keys {h['selection']}")
    expect(keys(h) == [("S1", "quality"), ("S1", "perf"), ("S2", "quality"), ("S2", "perf"), ("S3", "quality"),
                       ("S3", "perf")], f"order {keys(h)}")
    live = [k for k, e in zip(keys(h), h["stages"]) if e["task"] is not None]
    expect(live == [("S1", "quality"), ("S2", "quality")], f"live sessions {live}")
    for k, e in zip(keys(h), h["stages"]):
        if e["task"] is None:
            expect(e["status"] == "pending" and e["commit"] is None and e["skip"]["reason"].startswith("not requested:"),
                   f"skip entry {k}: {e}")
    expect(h["stages"][0]["start"]["head"] == box.c0, "headless start.head")
    scope = jload(parent / "scope" / "scope.json")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    expect(task_types.path_cursor(parent) == ("S1", "quality"), "headless cursor")
    # the requested session hand-marked `not requested:` is a provenance finding (recomputed selection)
    bad = copy.deepcopy(h)
    bad["stages"][2].update(task=None, skip={"reason": "not requested: marked by hand, no longer live", "flags": {}})
    got = epic.path_handoff_findings(bad, scope)
    expect(any(f.startswith("path-skip-provenance") and "S2/quality" in f for f in got), f"recompute not applied: {got}")
    # a skip written into a file that is not a headless request_map file
    bad = copy.deepcopy(h)
    bad["selection"] = "roadmap"
    expect(any(f.startswith("path-skip-provenance") for f in epic.path_handoff_findings(bad, scope)),
           "request_map skip accepted in a roadmap file")
    print("path-mode headless ok")


def test_rebuild(box: Box) -> None:
    env, root = box.env, box.root
    sc = base_scope()
    parent, rel_ = box.task(sc)
    env.epic("confirm", rel_, "--by", "user")
    expect(env.epic("path-start", rel_).returncode == 0, "path-start for the rebuild story")
    pp, hp = parent / epic.PATH_HANDOFF, parent / "handoff.json"
    h0 = jload(pp)
    start0 = copy.deepcopy(h0["stages"][0]["start"])

    def fixture_times(created: str, confirmed: str) -> None:
        h = jload(pp)
        h["created_at"] = created
        jdump(pp, h)
        c = jload(hp)
        c["roadmap_confirmed"]["at"] = confirmed
        jdump(hp, c)

    def revise(mut) -> None:
        s = jload(parent / "scope" / "scope.json")
        mut(s)
        jdump(parent / "scope" / "scope.json", s)

    def skip_perf(stage_id: str):
        def mut(s):
            for st in s["roadmap"]:
                if st["id"] == stage_id:
                    st["perf_session"] = "skipped"
                    st["perf_session_quote"] = PERF_QUOTE
        return mut

    # 1. a revision adding a perf skip to S3 changes the unfinished entries only
    fixture_times(PAST, CONFIRM_OLD)
    revise(skip_perf("S3"))
    cp = env.epic("path-start", rel_, "--rebuild")
    expect(cp.returncode == 0, f"rebuild: {cp.stdout}{cp.stderr}")
    h1 = jload(pp)
    s3p = h1["stages"][5]
    expect(s3p["task"] is None and s3p["skip"]["reason"] == "path:batch=skipped" and s3p["status"] == "pending",
           f"S3 perf after rebuild {s3p}")
    expect(h1["created_at"] != PAST, "created_at not updated by the rebuild")
    expect(h1["stages"][0]["start"] == start0, "the cursor entry lost its start")
    scope = jload(parent / "scope" / "scope.json")
    expect(epic.path_handoff_findings(h1, scope) == [], f"findings after rebuild {epic.path_handoff_findings(h1, scope)}")
    # 2. a second rebuild without a new confirm is refused (created_at is now newer than the confirm)
    cp = env.epic("path-start", rel_, "--rebuild")
    expect(cp.returncode == 1 and "re-confirmed" in cp.stderr, f"second rebuild: {cp.returncode} {cp.stderr}")
    # 3. S1/quality finished at c0; the cursor is S1/perf with its start (what a stage-exit leaves behind)
    h = jload(pp)
    h["stages"][0].update(status="completed", commit=box.c0, finished="2026-12-01T00:00:00Z")
    h["stages"][1]["start"] = {"head": box.c0, "at": "2026-12-01T00:00:00Z"}
    jdump(pp, h)
    expect(task_types.path_cursor(parent) == ("S1", "perf"), f"cursor {task_types.path_cursor(parent)}")
    c1 = git_commit(root, "c1")
    # 3a. a revision removing the finished entry is refused
    fixture_times(PAST, CONFIRM_NEW)
    keep = jload(parent / "scope" / "scope.json")
    revise(lambda s: s.update(roadmap=s["roadmap"][1:]))
    cp = env.epic("path-start", rel_, "--rebuild")
    expect(cp.returncode == 1 and "finished sessions changed" in cp.stderr, f"removed finished entry: {cp.stderr}")
    expect(jload(pp)["stages"] == h["stages"], "a refused rebuild changed the file")
    jdump(parent / "scope" / "scope.json", keep)
    # 3b. RT-49: the revision skips S1/perf, the cursor entry
    revise(skip_perf("S1"))
    cp = env.epic("path-start", rel_, "--rebuild")
    expect(cp.returncode == 0, f"rebuild skipping the cursor session: {cp.stdout}{cp.stderr}")
    expect("CURSOR-DROPPED S1/perf" in cp.stdout, f"no CURSOR-DROPPED: {cp.stdout}")
    h2 = jload(pp)
    s1p = h2["stages"][1]
    expect(s1p["status"] == "skipped" and s1p["commit"] == box.c0, f"S1 perf not skipped with S1/quality's commit: {s1p}")
    expect(task_types.path_cursor(parent) == ("S2", "quality"), f"cursor after the drop {task_types.path_cursor(parent)}")
    expect(h2["stages"][2]["start"]["head"] == c1, f"S2/quality start {h2['stages'][2].get('start')} != {c1}")
    scope = jload(parent / "scope" / "scope.json")
    expect(epic.path_handoff_findings(h2, scope) == [], f"findings {epic.path_handoff_findings(h2, scope)}")
    # 4. S2/quality exits through the real stage-exit (fixture gate at c1)
    gate(parent, [("Q2", ["WP-S2q1"])], c1)
    cp = env.epic("stage-exit", rel_, "--commit", c1)
    expect(cp.returncode == 0 and "PATH-NEXT S2/perf" in cp.stdout, f"S2 quality exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h2 = jload(pp)
    expect(h2["stages"][2]["status"] == "completed" and h2["stages"][2]["commit"] == c1
           and h2["stages"][3]["start"]["head"] == c1, f"S2 exit entries {h2['stages'][2:4]}")
    expect(epic.path_handoff_findings(h2, scope) == [], "findings after the S2 exit")
    expect(task_types.path_cursor(parent) == ("S2", "perf"), f"cursor after the S2 exit {task_types.path_cursor(parent)}")
    # 5. a second rebuild after a new confirm passes the finished-prefix check, and keeps the cursor start
    fixture_times(PAST, CONFIRM_NEW)
    cp = env.epic("path-start", rel_, "--rebuild")
    expect(cp.returncode == 0, f"rebuild after the exit: {cp.stdout}{cp.stderr}")
    h3 = jload(pp)
    expect(h3["stages"][:3] == h2["stages"][:3] and h3["stages"][3]["start"]["head"] == c1
           and "CURSOR-DROPPED" not in cp.stdout, "finished prefix or cursor start changed")
    # 6. a headless rebuild of this interactive file writes no `not requested:` entry and needs no confirm
    fixture_times(PAST, CONFIRM_OLD)
    cp = hl(env, "path-start", rel_, "--rebuild")
    expect(cp.returncode == 0, f"headless rebuild of an interactive file: {cp.stdout}{cp.stderr}")
    h4 = jload(pp)
    expect(h4["selection"] == "roadmap" and h4["roadmap_confirmed"] is not None, f"selection/rc {h4['selection']}")
    expect(not any(str((e.get("skip") or {}).get("reason", "")).startswith("not requested:") for e in h4["stages"]),
           "a headless rebuild of an interactive file wrote a not-requested entry")
    expect(epic.path_handoff_findings(h4, jload(parent / "scope" / "scope.json")) == [], "findings after headless rebuild")
    print("path-mode rebuild ok")


def refused(cp, what: str, msg: str) -> None:
    expect(cp.returncode == 1 and msg in cp.stderr, f"{what}: expected `{msg}`, got {cp.returncode} {cp.stderr}")


def test_exit(box: Box) -> None:
    env, root = box.env, box.root
    parent, rel_ = box.task(spec_only_scope())
    env.epic("confirm", rel_, "--by", "user")
    expect(env.epic("path-start", rel_).returncode == 0, "path-start")
    pp = parent / epic.PATH_HANDOFF
    c1 = git_commit(root, "x1")
    # context at the cursor: PATH-SESSION, the cursor section of path-prd.md, no BASE line (RT-50)
    cp = env.epic("context", rel_)
    expect(cp.returncode == 0 and "PATH-SESSION S1/quality" in cp.stdout, f"context: {cp.returncode} {cp.stdout}{cp.stderr}")
    expect("## S1 quality" in cp.stdout and "## S2 quality" not in cp.stdout, "context prints the cursor section only")
    expect(not re.search(r"^BASE\b", cp.stdout, flags=re.M), "context printed a BASE line")
    # zero own cases: the testset only has the next session's case
    gate(parent, [("Q2", ["WP-S2q1"])], c1)
    refused(env.epic("stage-exit", rel_, "--commit", c1), "zero own cases", "owns no testset case")
    # head_commit differs from --commit
    gate(parent, [("Q1", ["WP-S1q1"])], "0" * 40)
    refused(env.epic("stage-exit", rel_, "--commit", c1), "head mismatch", "is not the exit commit")
    # gate not clear
    gate(parent, [("Q1", ["WP-S1q1"])], c1, gate_clear=False)
    refused(env.epic("stage-exit", rel_, "--commit", c1), "gate not clear", "stage output standard not met")
    # an unfinished entry before the cursor (a hand-edited pending skip entry): strict sequence
    gate(parent, [("Q1", ["WP-S1q1"])], c1)
    good = jload(pp)
    bad = copy.deepcopy(good)
    bad["stages"][0].update(status="pending", task=None, skip={"reason": "path:ar=skipped", "flags": {}}, commit=None)
    bad["stages"][1]["start"] = {"head": c1, "at": PAST}
    jdump(pp, bad)
    refused(env.epic("stage-exit", rel_, "--commit", c1), "non-cursor exit", "strict sequence")
    jdump(pp, good)
    # S1/quality exits: PATH-NEXT S1/perf with the new cursor's start.head
    cp = env.epic("stage-exit", rel_, "--commit", c1)
    expect(cp.returncode == 0 and "PATH-NEXT S1/perf" in cp.stdout, f"S1 quality exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h = jload(pp)
    e0, e1 = h["stages"][0], h["stages"][1]
    expect(e0["status"] == "completed" and e0["commit"] == c1 and e0["quality"]["summary"]["gate_clear"] is True,
           f"S1 quality entry {e0}")
    expect(e1["start"]["head"] == c1, f"S1 perf start {e1.get('start')}")
    expect(box.children(parent) == [] and not (parent / "session-prompts.md").exists(), "path exit created children or prompts")
    scope = jload(parent / "scope" / "scope.json")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    expect(task_types.path_cursor(parent) == ("S1", "perf"), "cursor after the quality exit")
    # S1/perf: a baseline-only session owns its case through the stage brief; target missed (10 < min 18)
    c2 = git_commit(root, "x2")
    perf_files(parent, "S1", "decode-4k-s1")
    gate(parent, [("Q1", ["WP-S1q1"]), ("P1x", ["WP-BUILD-ULT-S1p"])], c2, {"decode-4k-s1": (10.0, 30.0)})
    refused(env.epic("stage-exit", rel_, "--commit", c2), "missed target",
            "perf target missed and the optimization loop is not finished")
    refused(env.epic("waive", rel_, "--stage", "S1", "--quote", "ok"), "waive before exit", "only a completed perf entry")
    refused(env.epic("waive", rel_, "--quote", "ok"), "waive without --stage", "needs --stage")
    # duplicate metric id across paths/*/perf-targets.yaml
    perf_files(parent, "S2", "decode-4k-s1")
    refused(env.epic("stage-exit", rel_, "--commit", c2), "duplicate metric", "metric decode-4k-s1 also in paths/S2")
    (parent / "paths" / "S2" / "perf-targets.yaml").unlink()
    # perf-followup in path mode: the cursor perf entry, HOTSPOT-TABLE in paths/S1, --table inside that dir
    cp = env.epic("perf-followup", rel_)
    expect(cp.returncode == 0 and f"HOTSPOT-TABLE: {rel_}/paths/S1/perf-hotspots-decode-4k-s1.md" in cp.stdout,
           f"perf-followup: {cp.returncode} {cp.stdout}{cp.stderr}")
    outside = parent / "perf-hotspots-decode-4k-s1.md"
    outside.write_text("Ranked Hotspot Table\n", encoding="utf-8")
    refused(env.epic("perf-followup", rel_, "--optimize", "run", "--quote", "go", "--table", str(outside)),
            "table outside the perf dir", "must be inside")
    cp = env.epic("perf-followup", rel_, "--optimize", "declined", "--quote", "stop here")
    expect(cp.returncode == 0, f"declined: {cp.stdout}{cp.stderr}")
    rounds = jload(pp)["stages"][1]["perf"]["followup"]["rounds"]
    expect(len(rounds) == 1 and rounds[0]["optimize"] == "declined", f"rounds in path-handoff.json: {rounds}")
    cp = env.epic("stage-exit", rel_, "--commit", c2)
    expect(cp.returncode == 0 and "PATH-NEXT S2/quality" in cp.stdout and f"waive {rel_} --stage S1" in cp.stdout,
           f"S1 perf exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h = jload(pp)
    pf = h["stages"][1]["perf"]
    expect(h["stages"][1]["status"] == "completed" and pf["met"] is False
           and pf["targets"].endswith("paths/S1/perf-targets.yaml") and h["stages"][1]["known_limits"],
           f"S1 perf entry {h['stages'][1]}")
    expect(h["stages"][2]["start"]["head"] == c2, "S2 quality start")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    cp = env.epic("waive", rel_, "--stage", "S1", "--quote", "accept the shortfall")
    expect(cp.returncode == 0, f"waive: {cp.stdout}{cp.stderr}")
    expect(jload(pp)["stages"][1]["perf"]["waiver"]["user_quote"] == "accept the shortfall", "waiver not recorded")
    cp = env.epic("show", rel_)
    expect(cp.returncode == 0 and "known limit:" in cp.stdout and "S1 perf" in cp.stdout, f"show: {cp.stdout}{cp.stderr}")
    # S2/quality on S1's green gate: no own case yet
    refused(env.epic("stage-exit", rel_, "--commit", c2), "S2 on S1's gate", "owns no testset case")
    # S2/quality owns a case; its perf entry is skipped by the user's quote: marked skipped with the commit, PATH-DONE
    c3 = git_commit(root, "x3")
    gate(parent, [("Q1", ["WP-S1q1"]), ("P1x", ["WP-BUILD-ULT-S1p"]), ("Q2", ["WP-S2q1"])], c3,
         {"decode-4k-s1": (10.0, 30.0)})
    cp = env.epic("stage-exit", rel_, "--commit", c3)
    expect(cp.returncode == 0 and "PATH-DONE" in cp.stdout, f"S2 quality exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h = jload(pp)
    s2p = h["stages"][3]
    expect(s2p["status"] == "skipped" and s2p["commit"] == c3 and s2p["task"] is None, f"S2 perf skip entry {s2p}")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    expect(task_types.path_cursor(parent) is None, "cursor after PATH-DONE")
    refused(env.epic("stage-exit", rel_, "--commit", c3), "exit after PATH-DONE", "PATH-DONE")
    cp = env.epic("context", rel_)
    expect(cp.returncode == 0 and "PATH-DONE" in cp.stdout and "BASE" not in cp.stdout,
           f"context after done: {cp.stdout}{cp.stderr}")
    print("path-mode stage-exit ok")


def test_exit_headless(box: Box) -> None:
    env, root = box.env, box.root
    # request_map scenario (plan.md R3-SKIP): only S2/quality is asked; S1/quality comes in as its dependency
    sc = base_scope()
    sc["request_map"] = request_map(sc, {"S2/quality": QUOTE})
    parent, rel_ = box.task(sc)
    expect(hl(env, "path-start", rel_).returncode == 0, "headless path-start")
    pp = parent / epic.PATH_HANDOFF
    scope = jload(parent / "scope" / "scope.json")
    c1 = git_commit(root, "h1")
    gate(parent, [("Q1", ["WP-S1q1"])], c1)
    cp = hl(env, "stage-exit", rel_, "--commit", c1)
    expect(cp.returncode == 0 and "PATH-NEXT S2/quality" in cp.stdout, f"S1 quality exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h = jload(pp)
    expect(h["stages"][1]["status"] == "skipped" and h["stages"][1]["commit"] == c1, f"S1 perf not marked: {h['stages'][1]}")
    expect(h["stages"][2]["start"]["head"] == c1 and h["stages"][2]["status"] == "pending", "S2 quality start")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    c2 = git_commit(root, "h2")
    gate(parent, [("Q1", ["WP-S1q1"]), ("Q2", ["WP-S2q1"])], c2)
    cp = hl(env, "stage-exit", rel_, "--commit", c2)
    expect(cp.returncode == 0 and "PATH-DONE" in cp.stdout, f"S2 quality exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h = jload(pp)
    expect([(e["stage"], e["session"], e["status"], e["commit"]) for e in h["stages"][3:]]
           == [("S2", "perf", "skipped", c2), ("S3", "quality", "skipped", c2), ("S3", "perf", "skipped", c2)],
           f"skip run after the S2 exit: {h['stages'][3:]}")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    # headless perf entry with a missed target and no loop answers: accepted with a known limit, perf.met stays false
    sc = spec_only_scope()
    sc["request_map"] = request_map(sc, {"S1/quality": QUOTE, "S1/perf": QUOTE})
    parent, rel_ = box.task(sc)
    cp = hl(env, "path-start", rel_)
    expect(cp.returncode == 0, f"headless path-start (perf): {cp.stdout}{cp.stderr}")
    pp = parent / epic.PATH_HANDOFF
    scope = jload(parent / "scope" / "scope.json")
    c3 = git_commit(root, "h3")
    gate(parent, [("Q1", ["WP-S1q1"])], c3)
    cp = hl(env, "stage-exit", rel_, "--commit", c3)
    expect(cp.returncode == 0 and "PATH-NEXT S1/perf" in cp.stdout, f"S1 quality exit (perf task): {cp.stdout}{cp.stderr}")
    c4 = git_commit(root, "h4")
    perf_files(parent, "S1", "decode-4k-s1")
    gate(parent, [("Q1", ["WP-S1q1"]), ("P1x", ["WP-S1p1"])], c4, {"decode-4k-s1": (10.0, 30.0)})
    cp = hl(env, "perf-followup", rel_, "--optimize", "declined", "--quote", "x")
    expect(cp.returncode == 6, f"headless offer answer must stay refused: {cp.returncode} {cp.stderr}")
    cp = hl(env, "stage-exit", rel_, "--commit", c4)
    expect(cp.returncode == 0 and "PATH-DONE" in cp.stdout, f"headless missed-target exit: {cp.returncode} {cp.stdout}{cp.stderr}")
    h = jload(pp)
    e = h["stages"][1]
    expect(e["perf"]["met"] is False and epic.HEADLESS_PERF_LIMIT in e["known_limits"], f"headless limit: {e}")
    expect(epic.path_handoff_findings(h, scope) == [], f"findings {epic.path_handoff_findings(h, scope)}")
    print("path-mode headless stage-exit ok")


def test_epic_child_unchanged(box: Box) -> None:
    """DA-1: the epic child branch of the session resolver keeps its pre-path-mode outcomes."""
    env, root = box.env, box.root
    parent, rel_ = box.task(base_scope())
    expect(env.epic("confirm", rel_, "--by", "user", "--mode", "epic").returncode == 0, "confirm --mode epic")
    cp = env.epic("create", rel_)
    expect(cp.returncode == 0, f"create: {cp.stderr}")
    child = next((c for c in box.children(parent)
                  if (jload(root / ".laiath" / "tasks" / c / "task.json").get("meta") or {}).get("stage_id") == "S1"
                  and (jload(root / ".laiath" / "tasks" / c / "task.json").get("meta") or {}).get("session") == "perf"),
                 None)
    expect(child is not None, f"no S1 perf child among {box.children(parent)}")
    crel = f".laiath/tasks/{child}"
    hp = parent / "handoff.json"
    sp = parent / "scope" / "scope.json"
    orig_h = hp.read_text(encoding="utf-8")
    orig_s = sp.read_text(encoding="utf-8")
    base_ctx = env.epic("context", crel)
    expect(base_ctx.returncode == 3, f"baseline child context: {base_ctx.returncode} {base_ctx.stdout}{base_ctx.stderr}")
    # (a) the child's stage renamed away in handoff.json
    h = jload(hp)
    for e in h["stages"]:
        if e["stage"] == "S1":
            e["stage"] = "S9"
    jdump(hp, h)
    cp = env.epic("context", crel)
    expect(cp.returncode == 3 and "not in handoff" not in cp.stderr, f"context, stage absent: {cp.returncode} {cp.stdout}{cp.stderr}")
    refused(env.epic("perf-followup", crel), "perf-followup, stage absent", "entry is not pending")
    refused(env.epic("waive", crel, "--quote", "x"), "waive, stage absent", "only a completed perf entry")
    # (b) handoff restored, parent scope.json moved away
    hp.write_text(orig_h, encoding="utf-8")
    sp.unlink()
    cp = env.epic("context", crel)
    expect(cp.returncode == 4 and "could not be rendered" in cp.stderr, f"context, no scope: {cp.returncode} {cp.stderr}")
    cp = env.epic("waive", crel, "--quote", "x")
    refused(cp, "waive, no scope", "only a completed perf entry")
    expect("not found" not in cp.stderr, f"waive read scope.json: {cp.stderr}")
    # (c) scope restored
    sp.write_text(orig_s, encoding="utf-8")
    cp = env.epic("context", crel)
    expect(cp.returncode == 3, f"context after restore: {cp.returncode} {cp.stdout}{cp.stderr}")
    print("epic child unchanged ok")


def main() -> None:
    os.environ.pop("LAIATH_HEADLESS_GOAL", None)
    with tempfile.TemporaryDirectory() as t:
        box = Box(Path(t))
        test_refusals(box)
        test_interactive(box)
        test_headless(box)
        test_rebuild(box)
        test_exit(box)
        test_exit_headless(box)
        test_epic_child_unchanged(box)
    print("ALL OK")


if __name__ == "__main__":
    main()
