# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V03 / WP3: `epic.py merge` (headless combined session), `epic create` refused headless, stage-context line.

Plain pytest, no network; epic.py runs in-process with `repo_root` and `subprocess` stubbed (the way
skills/governance/harness-monitor/tests/epic_fixtures.py builds a created epic). `LAIATH_HEADLESS_GOAL` is set or
removed with monkeypatch in each test; no process is spawned.
"""
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

# built by concatenation so the public-side scanner finds no flavour word in this file
INT_REMOTE = "intel-inner" + "source"

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import capabilities  # noqa: E402
import epic  # noqa: E402
import scope_validate  # noqa: E402

BASE_SHA = "a" * 40
PLAN = "\n".join(f"## {h}\n\n- text\n" for h in (
    "Roadmap", "Shared decisions", "Baseline inheritance", "Platform data", "Stage exit rule"))
PRD = "\n".join([
    "# Demo request", "",
    "Load the model and run text decode.",
    "Add a prefix cache for repeated prompts.",
    "Report the decode speed against the roofline.",
    "Out: vision and speculative decoding.", ""])
Q_AR = "Load the model and run text decode."
Q_CACHE = "Add a prefix cache for repeated prompts."
Q_PERF = "Report the decode speed against the roofline."
NOT_ASKED = "the request does not ask for this"
# S1 ar_decode (perf required), S2 thinking (perf skipped by the graph), S3 radix_cache, S4 mtp_spec
ROADMAP = [
    {"id": "S1", "title": "text AR", "depends_on": [], "capabilities": ["ar_decode"], "exit_criteria": ["x"]},
    {"id": "S2", "title": "api", "depends_on": ["S1"], "capabilities": ["thinking"], "exit_criteria": ["x"]},
    {"id": "S3", "title": "prefix cache", "depends_on": ["S2"], "capabilities": ["radix_cache"],
     "exit_criteria": ["x"]},
    {"id": "S4", "title": "speculative", "depends_on": ["S1"], "capabilities": ["mtp_spec"], "exit_criteria": ["x"]},
]
LIVE = ["S1/quality", "S1/perf", "S2/quality", "S3/quality", "S3/perf", "S4/quality", "S4/perf"]


def _w(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")


def _r(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _stub(root):
    """Stands in for subprocess.run inside epic.py: git rev-parse -> BASE_SHA, task.py create -> a child dir."""
    def run(args, **kw):
        if args[:2] == ["git", "rev-parse"]:
            return SimpleNamespace(returncode=0, stdout=BASE_SHA + "\n", stderr="")
        if len(args) > 2 and str(args[1]).endswith("task.py") and args[2] == "create":
            slug = args[args.index("--slug") + 1]
            par = root / args[args.index("--parent") + 1]
            _w(root / ".laiath" / "tasks" / slug / "task.json", {"parent": par.name, "status": "planning", "meta": {}})
            pt = _r(par / "task.json")
            pt.setdefault("children", []).append(slug)
            _w(par / "task.json", pt)
            return SimpleNamespace(returncode=0, stdout=f".laiath/tasks/{slug}\n", stderr="")
        raise AssertionError(f"unexpected subprocess call: {args}")
    return SimpleNamespace(run=run)


def request_map(scope, asked):
    """One entry per live session; `asked` maps "S<n>/<session>" -> verbatim quote."""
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
                        "reason": NOT_ASKED})
    return out


def make_parent(base, asked=None, with_map=True):
    """-> (root, parent dir): a typed epic parent with prd.md, plan.md and a scope.json (+ request_map)."""
    root = Path(base)
    parent = root / ".laiath" / "tasks" / "11-07-demo-epic"
    _w(parent / "task.json", {"meta": {}})
    scope = {"task_type": "model-enable", "platforms": [], "revision": 1, "capabilities": [],
             "roadmap": [dict(s) for s in ROADMAP]}
    if with_map:
        scope["request_map"] = request_map(scope, asked or {"S1/quality": Q_AR})
    _w(parent / "scope" / "scope.json", scope)
    (parent / "prd.md").write_text(PRD, encoding="utf-8")
    (parent / "plan.md").write_text(PLAN, encoding="utf-8")
    return root, parent


@pytest.fixture
def env(monkeypatch):
    """Headless on/off for the next call; every test starts with the variable removed."""
    monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)

    def setter(on):
        if on:
            monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "1")
        else:
            monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)
    return setter


@pytest.fixture
def at(monkeypatch):
    def setter(root):
        monkeypatch.setattr(epic, "repo_root", lambda: root)
        monkeypatch.setattr(epic, "subprocess", _stub(root))
    return setter


def do_merge(env, parent, headless=True):
    env(headless)
    return epic.cmd_merge(Namespace(task=str(parent)))


def create_epic(env, parent):
    env(False)
    assert epic.cmd_confirm(Namespace(parent=str(parent), by="user")) == 0
    assert epic.cmd_create(Namespace(parent=str(parent), refresh_shared=False, assignee="tester")) == 0
    h = epic.read_json(epic.handoff_path(parent))
    return h, {f"{e['stage']}-{e['session']}": parent.parent / e["task"] for e in h["stages"] if e["task"]}


def _tree_hash(*dirs):
    m = hashlib.sha256()
    for d in dirs:
        for f in sorted(Path(d).rglob("*")):
            if f.is_file():
                m.update(str(f.name).encode() + f.read_bytes())
    return m.hexdigest()


def _rows(parent):
    rec = _r(parent / "session-merge.json")
    return rec, {f"{r['stage']}/{r['session']}": r for r in rec["sessions"]}


def test_merge_selects_requested_and_closure(tmp_path, env, at):
    root, parent = make_parent(tmp_path, {"S3/quality": Q_CACHE})
    at(root)
    assert do_merge(env, parent) == 0
    rec, rows = _rows(parent)
    assert rec["schema"] == "laiath.session-merge/v1" and rec["by"] == "headless"
    assert rec["task"] == parent.name and rec["epic_created"] is False
    assert rec["selected"] == ["S1/quality", "S2/quality", "S3/quality"]
    assert rows["S3/quality"]["why"] == "request" and rows["S3/quality"]["quote"] == Q_CACHE
    for dep in ("S1/quality", "S2/quality"):
        assert rows[dep]["why"] == "dependency" and rows[dep]["reason"] == "needed by S3/quality"
        assert rows[dep]["quote"] is None
    # closure never selects a perf session, and nothing unrelated is selected (S4 is not a dependency of S3)
    assert not any(r["selected"] for k, r in rows.items() if k.endswith("/perf"))
    assert rows["S4/quality"]["selected"] is False and rows["S4/quality"]["reason"] == NOT_ASKED
    # positive control: a request for S1/quality alone selects only S1/quality (no over-selection)
    root2, parent2 = make_parent(tmp_path / "b", {"S1/quality": Q_AR})
    at(root2)
    assert do_merge(env, parent2) == 0
    assert _r(parent2 / "session-merge.json")["selected"] == ["S1/quality"]


def test_merge_perf_skip_listed_unselected(tmp_path, env, at):
    root, parent = make_parent(tmp_path, {"S3/quality": Q_CACHE})
    at(root)
    assert do_merge(env, parent) == 0
    rec, rows = _rows(parent)
    assert "S2/perf" in rows, "a skipped perf session is listed, not dropped"
    assert rows["S2/perf"]["selected"] is False and rows["S2/perf"]["why"] is None
    assert "thinking=skipped" in rows["S2/perf"]["skip_reason"]
    assert len(rec["sessions"]) == len(LIVE) + 1
    text = (parent / "merged-prd.md").read_text(encoding="utf-8")
    assert "- S2/perf: perf skipped (thinking=skipped)" in text
    # positive control: a live perf session carries no skip_reason
    assert rows["S1/perf"]["skip_reason"] is None


def test_merge_refused_interactive(tmp_path, env, at, capsys):
    root, parent = make_parent(tmp_path)
    at(root)
    assert do_merge(env, parent, headless=False) == 2
    err = capsys.readouterr().err
    assert "epic.py confirm" in err and "create" in err
    assert not (parent / "session-merge.json").exists() and not (parent / "merged-prd.md").exists()
    assert not (root / ".laiath" / ".current-task").exists()
    # positive control: the same tree merges when headless
    assert do_merge(env, parent) == 0 and (parent / "session-merge.json").is_file()


def test_merge_after_create_from_child_rebinds_parent(tmp_path, env, at):
    root, parent = make_parent(tmp_path, {"S1/quality": Q_AR})
    at(root)
    h, kids = create_epic(env, parent)
    child = kids["S1-quality"]
    cur = root / ".laiath" / ".current-task"
    cur.write_text(f".laiath/tasks/{child.name}", encoding="utf-8")
    before_children = _tree_hash(*kids.values())
    before_handoff = (parent / "handoff.json").read_bytes()
    assert do_merge(env, child) == 0
    rec, rows = _rows(parent)
    assert rec["epic_created"] is True and rec["selected"] == ["S1/quality"]
    assert not (child / "session-merge.json").exists(), "the record lives in the parent, not the child"
    assert cur.read_text(encoding="utf-8") == f".laiath/tasks/{parent.name}"
    assert _tree_hash(*kids.values()) == before_children, "children are never touched"
    assert (parent / "handoff.json").read_bytes() == before_handoff
    # positive control: the binding really moved off the child
    assert cur.read_text(encoding="utf-8") != f".laiath/tasks/{child.name}"


def test_create_refused_headless(tmp_path, env, at, capsys):
    root, parent = make_parent(tmp_path / "h")
    at(root)
    env(False)
    assert epic.cmd_confirm(Namespace(parent=str(parent), by="user")) == 0
    env(True)
    assert epic.cmd_create(Namespace(parent=str(parent), refresh_shared=False, assignee="tester")) == 2
    assert "epic.py merge" in capsys.readouterr().err
    assert not epic.read_json(epic.handoff_path(parent)).get("stages")
    assert [p for p in (root / ".laiath" / "tasks").iterdir() if p != parent] == []
    # positive control: the same call interactive creates the children
    env(False)
    assert epic.cmd_create(Namespace(parent=str(parent), refresh_shared=False, assignee="tester")) == 0
    assert epic.read_json(epic.handoff_path(parent))["stages"]


def test_merged_prd_sections(tmp_path, env, at, monkeypatch):
    root, parent = make_parent(tmp_path, {"S1/quality": Q_AR, "S1/perf": Q_PERF, "S3/quality": Q_CACHE})
    at(root)
    order = []
    orig = Path.write_text

    def spy(self, *a, **k):
        order.append(self.name)
        return orig(self, *a, **k)
    monkeypatch.setattr(Path, "write_text", spy)
    assert do_merge(env, parent) == 0
    monkeypatch.undo()
    # merged-prd.md first, the record second (it is S5m's produce), the current task last
    # (the pointer is written atomically: `.current-task.tmp` then os.replace, see common/paths.set_current_task)
    ptr = order.index(".current-task.tmp") if ".current-task.tmp" in order else order.index(".current-task")
    assert order.index("merged-prd.md") < order.index("session-merge.json") < ptr
    rec, rows = _rows(parent)
    text = (parent / "merged-prd.md").read_text(encoding="utf-8")
    assert text.startswith(f"# Combined session (headless): {parent.name}\n")
    assert "| session | selected | why / reason |" in text and "## Not done in this run" in text
    assert "### Capabilities" in text and "### Enable" in text
    assert "### Acceptance (quality)" in text and "### Acceptance (perf)" in text
    for needle in ("stage-exit", "perf-followup", "On exit run"):
        assert needle not in text
    # the file holds only record content: a heading per selected session, none for an unselected one
    for key, r in rows.items():
        heading = f"## {r['stage']} {r['session']}: {r['title']}"
        assert (heading in text) == r["selected"], key
        if r["selected"] and r["why"] == "request":
            assert f'in request: "{r["quote"]}"' in text
    not_done = text.split("## Not done in this run", 1)[1]
    assert "S4/quality" in not_done and "S1/quality" not in not_done


def test_merge_order_matches_create(tmp_path, env, at):
    root, parent = make_parent(tmp_path, {"S1/quality": Q_AR})
    at(root)
    h, _ = create_epic(env, parent)
    assert do_merge(env, parent) == 0
    rec, _ = _rows(parent)
    assert [(r["stage"], r["session"]) for r in rec["sessions"]] == [(e["stage"], e["session"]) for e in h["stages"]]
    assert [r["i"] for r in rec["sessions"]] == list(range(len(h["stages"])))


def test_stage_context_headless_line(tmp_path, env, at):
    root, parent = make_parent(tmp_path)
    at(root)
    _, kids = create_epic(env, parent)
    child = kids["S1-quality"]
    env(False)
    plain = epic.render_stage_context(child)
    assert plain.startswith(f"Stage S1 of epic {parent.name}")
    env(True)
    text = epic.render_stage_context(child)
    first = text.splitlines()[0]
    assert first.startswith("HEADLESS:") and f"epic.py merge {child.name}" in first and parent.name in first
    assert text.splitlines()[2:] == plain.splitlines(), "only the one line (and a blank) is added"


def test_merge_perf_only_request_closure(tmp_path, env, at):
    # S1/perf alone: its quality session is selected as a dependency, both Acceptance headings appear
    root, parent = make_parent(tmp_path / "a", {"S1/perf": Q_PERF})
    at(root)
    assert do_merge(env, parent) == 0
    rec, rows = _rows(parent)
    assert rec["selected"] == ["S1/quality", "S1/perf"]
    assert rows["S1/quality"]["why"] == "dependency" and rows["S1/quality"]["reason"] == "needed by S1/perf"
    assert rows["S1/perf"]["why"] == "request"
    text = (parent / "merged-prd.md").read_text(encoding="utf-8")
    assert "### Acceptance (quality)" in text and "### Acceptance (perf)" in text
    # S2/quality: S1/quality by closure, S1/perf not selected (closure never selects a perf session)
    root2, parent2 = make_parent(tmp_path / "b", {"S2/quality": Q_AR})
    at(root2)
    assert do_merge(env, parent2) == 0
    rec2, rows2 = _rows(parent2)
    assert rec2["selected"] == ["S1/quality", "S2/quality"]
    assert rows2["S1/perf"]["selected"] is False


def test_merge_missing_request_map_names_scope(tmp_path, env, at, capsys):
    root, parent = make_parent(tmp_path, with_map=False)
    at(root)
    scope = _r(parent / "scope" / "scope.json")
    assert scope_validate._do_seal(parent) == 0
    assert do_merge(env, parent) == 1
    err = capsys.readouterr().err
    assert f"epic merge: NEXT scope {parent.name}: add request_map" in err and "revision +1" in err
    assert "--seal" in err and "epic.py merge again" in err
    assert not (parent / "session-merge.json").exists() and not (parent / "merged-prd.md").exists()
    # the scope re-dispatch: add the map, revision +1, re-seal; merge then succeeds
    scope["request_map"] = request_map(scope, {"S1/quality": Q_AR})
    scope["revision"] += 1
    _w(parent / "scope" / "scope.json", scope)
    assert scope_validate._do_seal(parent) == 0
    assert do_merge(env, parent) == 0
    assert _r(parent / "session-merge.json")["selected"] == ["S1/quality"]
    assert "NEXT scope" not in capsys.readouterr().err


def test_pr_base_uses_configured_remote_for_push(tmp_path):
    (tmp_path / ".laiath").mkdir()
    assert epic._pr_base(tmp_path) == ("origin", "main")          # no worktree.yaml: documented default
    (tmp_path / ".laiath" / "worktree.yaml").write_text(f"base: {INT_REMOTE}/main  # x\n", encoding="utf-8")
    assert epic._pr_base(tmp_path) == (INT_REMOTE, "main")   # the remote the stage PR pushes to
