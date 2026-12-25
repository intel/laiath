#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP14a (C-10): task_types routing, `task.py create --type`, and the plan-scope gate for light/heavy/untyped.
Plain script: `python .laiath/scripts/tests/_test_task_types.py`.
Every subprocess is a single bounded call (no loops, no re-invocation)."""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
import task_types  # noqa: E402
from common.paths import get_current_task_abs  # noqa: E402,F401  (import before stdout is patched)

HOOK = REPO / ".claude" / "hooks" / "implement-dispatch-gate.py"
DENY = "plan L1 blocked: .laiath/tasks/%s has no valid scope (every task needs scope before plan)."


def mk(tasks: Path, name, meta=None, children=None):
    d = tasks / name
    d.mkdir(parents=True)
    td = {"meta": meta or {}, "children": children or []}
    (d / "task.json").write_text(json.dumps(td), encoding="utf-8")
    return d


def check(cond, msg):
    if not cond:
        print("FAIL: " + msg)
        sys.exit(1)


def test_types_api(tmp):
    tasks = tmp / "api"
    check(task_types.TYPES == ("model-enable", "feature-enable", "feature-lite", "pr-review", "debug", "doc", "experiment", "general"), "types")
    check(len(task_types.TYPES) == 8 and not task_types.is_light("pr-review"), "pr-review heavy")
    check(task_types.pipeline("pr-review") == "pr-review", "pipeline pr-review")
    for v in ("model-enable", "feature-enable", "debug", "doc", "experiment", "general", None, "bogus"):
        check(task_types.pipeline(v) == "enable", "pipeline enable for %r" % (v,))
    check(task_types.orchestration(mk(tasks, "pr1", {"task_type": "pr-review"})) == "pr-review", "orchestration pr-review")
    ct = json.loads((REPO / ".laiath" / "context-types.json").read_text(encoding="utf-8"))["types"]
    check("pr-review" in ct and ct["pr-review"]["headings"] == ct["general"]["headings"], "context-types pr-review headings")
    check(ct["pr-review"]["files"] == [".claude/commands/laiath/pr-review.md", "docs/architecture/authoritative-architecture.md"],
          "context-types pr-review files")
    check([t for t in task_types.TYPES if task_types.is_light(t)] == ["feature-lite", "debug", "doc", "experiment", "general"], "light set")
    check(task_types.agents("feature-lite") == ["plan-lite", "implement", "kernel-design-impl", "check", "runner", "executor", "debug"], "agents feature-lite")
    check(task_types.LITE_TOKENS == {"FL": "feature-lite", "DL": "debug"}, "lite tokens")
    for arg, want in ((["FL"], "FL"), (["DL"], "DL"), (["FE", "FL"], None), ("FL", None), (("FL",), "FL"), (["FL", "DL"], None), ([], None), (None, None)):
        check(task_types.lite_kind(arg) == want, "lite_kind %r" % (arg,))
    check(not task_types.is_light(None), "untyped heavy")
    check(task_types.agents("debug") == ["debug", "plan-lite", "implement", "check", "runner", "executor", "kernel-design-impl"], "agents debug")
    check(task_types.agents("doc") == ["implement", "check"], "agents doc")
    check(task_types.agents("experiment") == ["runner", "executor", "debug"], "agents experiment")
    check(task_types.task_type(mk(tasks, "u")) is None, "untyped type")
    light = mk(tasks, "l", {"task_type": "debug"})
    check(task_types.task_type(light) == "debug", "typed type")
    check(task_types.orchestration(light) == "direct", "light direct")
    check(task_types.orchestration(mk(tasks, "h1", {"task_type": "model-enable"})) == "scope", "heavy no children")
    mk(tasks, "c1", {"stage_id": "stage-1"})
    check(task_types.orchestration(mk(tasks, "h2", {"task_type": "feature-enable"}, ["c1"])) == "epic", "epic")
    mk(tasks, "c2")
    check(task_types.orchestration(mk(tasks, "h3", {}, ["c2"])) == "scope", "children w/o stage_id")
    check(task_types.default_mode({"roadmap": [{"id": "s1"}, {"id": "s2"}]}) == "epic", "roadmap 2")
    check(task_types.default_mode({"roadmap": [{"id": "s1", "capabilities": ["thinking"]}]}) == "scope", "roadmap 1 thinking")
    check(task_types.default_mode({"roadmap": [{"id": "s1", "capabilities": ["ar_decode"]}]}) == "epic", "roadmap 1 ar_decode")
    check(task_types.default_mode({"roadmap": [{"id": "s1"}]}) == "epic", "roadmap 1 no capabilities")
    check(task_types.default_mode({"roadmap": [{"id": "s1", "capabilities": ["radix_cache"]}],
                                   "capabilities": [{"id": "radix_cache", "perf_session": "skipped"}]}) == "scope", "roadmap 1 skipped row")
    check(task_types.default_mode({}) == "scope", "roadmap none")
    fe2 = {"roadmap": [{"id": "S1", "path": "spec_solo"}, {"id": "S2", "path": "batch"}]}
    check(task_types.default_mode(fe2) == "scope", "FE 2 path stages -> scope")
    check(task_types.default_mode({"roadmap": [{"id": "S1", "path": "ar", "capabilities": ["ar_decode"]}]}) == "scope", "FE 1 path stage")
    check(task_types.default_mode({"roadmap": [{"id": "S1", "capabilities": ["ar_decode"]}]}) == "epic", "ME 1 required perf -> epic")
    check(task_types.default_mode({"roadmap": [{"id": "S1"}, {"id": "S2"}]}) == "epic", "ME 2 stages -> epic")


def test_path_mode(tmp):
    tasks = tmp / "pm"
    wj = lambda d, n, o: (d / n).write_text(json.dumps(o), encoding="utf-8")
    # chosen_mode
    a = mk(tasks, "a")
    wj(a, "handoff.json", {"stages": [{"stage": "S1"}]})
    check(task_types.chosen_mode(a) == "epic", "epic stages")
    b = mk(tasks, "b")
    wj(b, "path-handoff.json", {"stages": []})
    check(task_types.chosen_mode(b) == "scope", "path-handoff file")
    c = mk(tasks, "c")
    wj(c, "handoff.json", {"stages": [], "roadmap_confirmed": {"at": "x", "by": "user", "mode": "epic"}})
    check(task_types.chosen_mode(c) == "epic", "stored mode epic")
    wj(c, "handoff.json", {"stages": [], "roadmap_confirmed": {"at": "x", "by": "user", "mode": "scope"}})
    check(task_types.chosen_mode(c) == "scope", "stored mode scope")
    d = mk(tasks, "d")
    (d / "scope").mkdir()
    wj(d / "scope", "scope.json", {"roadmap": [{"id": "S1"}, {"id": "S2"}]})
    wj(d, "handoff.json", {"stages": [], "roadmap_confirmed": {"at": "x", "by": "user"}})
    check(task_types.chosen_mode(d) == "epic", "no stored mode falls back to default_mode")
    check(task_types.chosen_mode(mk(tasks, "e")) == "scope", "nothing -> default scope")
    # path_cursor / session_of
    p = mk(tasks, "p")
    wj(p, "path-handoff.json", {"stages": [
        {"stage": "S1", "session": "quality", "status": "completed"},
        {"stage": "S1", "session": "perf", "status": "pending", "skip": {"reason": "r", "flags": {}}},
        {"stage": "S2", "session": "quality", "status": "pending"},
        {"stage": "S2", "session": "perf", "status": "pending"}]})
    check(task_types.path_cursor(p) == ("S2", "quality"), "cursor skips skip entry")
    check(task_types.session_of(p) == "quality", "session_of cursor")
    q = mk(tasks, "q")
    wj(q, "path-handoff.json", {"stages": [
        {"stage": "S1", "session": "quality", "status": "done"},
        {"stage": "S1", "session": "perf", "status": "pending", "skip": {"reason": "r"}}]})
    check(task_types.path_cursor(q) is None, "only skip entries remain -> None")
    check(task_types.session_of(q) == "done", "session_of done")
    check(task_types.session_of(mk(tasks, "m", {"session": "perf"})) == "perf", "meta.session wins")
    check(task_types.session_of(mk(tasks, "n")) is None, "no path mode -> None")
    # brief_session / case_session
    bs = task_types.brief_session
    check(bs("WP-S1q1.md") == ("S1", "quality"), "brief q")
    check(bs("WP-S2p3b.md") == ("S2", "perf"), "brief p b")
    check(bs("WP-BUILD-ULT-S1p.md") == ("S1", "perf"), "stage brief")
    check(bs("WP-VS2q1.md") == ("S2", "quality"), "driver brief")
    check(bs("WP3.md") is None and bs("FIX1.md") is None, "non-session briefs")
    check(task_types.case_session({"wp": ["WP-S1q1", "WP-S1q2"]}) == [("S1", "quality")], "case_session")
    check(task_types.case_session({"wp": ["WP3"]}) == [], "case_session none")
    # import without epic
    code = ("import sys; sys.modules['epic'] = None; sys.path.insert(0, %r); import task_types; "
            "task_types.default_mode({'roadmap': [{'id': 'S1', 'path': 'ar'}]}); task_types.chosen_mode(%r)"
            % (str(SCRIPTS_DIR), str(tmp / "pm" / "e")))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    check(r.returncode == 0, "import with epic blocked: " + r.stderr)


def test_create(tmp):
    repo = tmp / "repo"
    (repo / ".laiath" / "tasks").mkdir(parents=True)
    scripts = repo / ".laiath" / "scripts"
    import shutil
    shutil.copytree(SCRIPTS_DIR, scripts, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (repo / ".laiath" / ".developer").write_text("name=tester\n", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    def run(*a):
        return subprocess.run([sys.executable, str(scripts / "task.py"), "create", *a, "-a", "tester"],
                              cwd=repo, capture_output=True, text=True, env=env)
    r = run("Typed one", "--slug", "typed-one", "--type", "debug")
    check(r.returncode == 0, "typed create rc=%d %s" % (r.returncode, r.stderr))
    tj = next((repo / ".laiath" / "tasks").glob("*-typed-one/task.json"))
    check(json.loads(tj.read_text(encoding="utf-8"))["meta"]["task_type"] == "debug", "meta.task_type written")
    r = run("Lite", "--slug", "lite-one", "--type", "feature-lite")
    check(r.returncode == 0, "feature-lite create rc=%d %s" % (r.returncode, r.stderr))
    r = run("Bad", "--slug", "bad-one", "--type", "nonsense")
    check(r.returncode == 2, "unknown type rc=%d" % r.returncode)
    check(not list((repo / ".laiath" / "tasks").glob("*-bad-one")), "no dir for unknown type")
    r = run("Review", "--slug", "review-one", "--type", "pr-review", "--pr", "123")
    check(r.returncode == 0, "pr-review create rc=%d %s" % (r.returncode, r.stderr))
    rj = next((repo / ".laiath" / "tasks").glob("*-review-one/task.json"))
    rmeta = json.loads(rj.read_text(encoding="utf-8"))["meta"]
    check(rmeta["task_type"] == "pr-review" and rmeta["pr"]["ref"] == "123", "meta.pr.ref written: %r" % rmeta)
    r = run("Plain", "--slug", "plain-one")
    check(r.returncode == 0, "untyped create")
    pj = next((repo / ".laiath" / "tasks").glob("*-plain-one/task.json"))
    check("task_type" not in json.loads(pj.read_text(encoding="utf-8"))["meta"], "untyped has no task_type")


def load_hook():
    spec = importlib.util.spec_from_file_location("idg_wp14a", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gate(mod, root, name):
    """Return the deny reason from _check_plan_scope for task `name`, or None when it returns silently."""
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            mod._check_plan_scope("design .laiath/tasks/%s/prd.md\n" % name, str(root), False)
    except SystemExit:
        return json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]
    return None


def test_gate(tmp):
    mod = load_hook()
    root = tmp / "gate"
    tasks = root / ".laiath" / "tasks"
    mk(tasks, "lt", {"task_type": "doc"})
    mk(tasks, "hv", {"task_type": "feature-enable"})
    mk(tasks, "un")
    sealed = mk(tasks, "sealed", {"task_type": "debug"})
    (sealed / "scope").mkdir()
    (sealed / "scope" / "scope.json").write_text("{}", encoding="utf-8")
    check(gate(mod, root, "lt") is None, "light passes silently")
    for n in ("hv", "un", "sealed"):
        d = gate(mod, root, n)
        check(d is not None and DENY % n in d, "%s denied with current message: %r" % (n, d))


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        test_types_api(tmp)
        test_path_mode(tmp)
        test_create(tmp)
        test_gate(tmp)
    print("pr-review types ok")
    print("task-types routing ok")


if __name__ == "__main__":
    main()
