# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for subtasks.py (laiath.subtasks/v1 ledger CLI)."""
from __future__ import annotations

import io
import json
import sys
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import subtasks  # noqa: E402


@pytest.fixture()
def ledger_path(tmp_path, monkeypatch):
    path = tmp_path / "subtasks.json"
    monkeypatch.setenv("LAIATH_SUBTASKS_FILE", str(path))
    return path


def run_cli(argv):
    """Invoke subtasks.main(); capture stdout/stderr and return (rc, out, err)."""
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        rc = subtasks.main(argv)
    return rc, buf_out.getvalue().strip(), buf_err.getvalue().strip()


def add(ledger_path, title, **kwargs):
    argv = ["add", "--title", title]
    for key, value in kwargs.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, list):
            for v in value:
                argv.extend([flag, v])
        else:
            argv.extend([flag, str(value)])
    rc, out, err = run_cli(argv)
    assert rc == 0, err
    return out


# ---------------------------------------------------------------------------
# add / status-transition gates
# ---------------------------------------------------------------------------

def test_add_creates_pending_item_and_prints_id(ledger_path):
    item_id = add(ledger_path, "do the thing")
    assert item_id == "t1"
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["schema"] == "laiath.subtasks/v1"
    assert data["items"]["t1"]["status"] == "pending"
    assert data["items"]["t1"]["title"] == "do the thing"
    assert data["next_id"] == 2


def test_add_brief_defaults_owner_implement(ledger_path, repo):
    item_id = add(ledger_path, "wp", brief=BRIEF1)
    item = json.loads(ledger_path.read_text(encoding="utf-8"))["items"][item_id]
    assert item["owner"] == "implement"
    assert item["kind"] == "implement"


def test_add_box_shown_in_summary(ledger_path):
    with_box = add(ledger_path, "tier0 on lnl", owner="runner", box="lnl")
    without = add(ledger_path, "tier0 on primary", owner="runner")
    items = json.loads(ledger_path.read_text(encoding="utf-8"))["items"]
    assert items[with_box]["box"] == "lnl"
    assert "box" not in items[without]
    rc, out, err = run_cli(["summary"])
    assert rc == 0, err
    line = next(l for l in out.splitlines() if "tier0 on lnl" in l)
    assert "@lnl" in line
    assert "@" not in next(l for l in out.splitlines() if "tier0 on primary" in l)


def test_add_explicit_owner_wins(ledger_path, repo):
    item_id = add(ledger_path, "wp", brief=BRIEF1, owner="plan")
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][item_id]["owner"] == "plan"
    other = add(ledger_path, "plain")
    item = json.loads(ledger_path.read_text(encoding="utf-8"))["items"][other]
    assert item["owner"] == "main"
    assert item["kind"] == subtasks.default_kind("main")


def test_add_sequential_ids(ledger_path):
    assert add(ledger_path, "a") == "t1"
    assert add(ledger_path, "b") == "t2"
    assert add(ledger_path, "c") == "t3"


def test_add_unknown_parent_rejected(ledger_path):
    rc, out, err = run_cli(["add", "--title", "x", "--parent", "t99"])
    assert rc != 0
    assert "unknown parent" in err


def test_add_unknown_depends_on_rejected(ledger_path):
    rc, out, err = run_cli(["add", "--title", "x", "--depends-on", "t99"])
    assert rc != 0
    assert "unknown depends-on" in err


def test_set_completed_records_evidence(ledger_path):
    tid = add(ledger_path, "task")
    rc, out, err = run_cli(["set", tid, "--status", "completed", "--evidence", "ran tests"])
    assert rc == 0
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][tid]["status"] == "completed"
    assert data["items"][tid]["evidence"] == "ran tests"
    assert data["items"][tid]["ended_at"] is not None


def test_set_cancelled_requires_note(ledger_path):
    tid = add(ledger_path, "task")
    rc, out, err = run_cli(["set", tid, "--status", "cancelled"])
    assert rc != 0
    assert "--note" in err

    rc, out, err = run_cli(["set", tid, "--status", "cancelled", "--note", "obsolete"])
    assert rc == 0
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][tid]["status"] == "cancelled"
    assert data["items"][tid]["note"] == "obsolete"


def test_set_in_progress_blocked_by_unmet_dependency(ledger_path):
    dep = add(ledger_path, "dependency")
    tid = add(ledger_path, "dependent", depends_on=dep)

    rc, out, err = run_cli(["set", tid, "--status", "in_progress"])
    assert rc != 0
    assert "dependency" in err.lower()

    rc, out, err = run_cli(["set", dep, "--status", "completed", "--evidence", "e"])
    assert rc == 0

    rc, out, err = run_cli(["set", tid, "--status", "in_progress"])
    assert rc == 0, err
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][tid]["status"] == "in_progress"
    assert data["items"][tid]["started_at"] is not None


def test_parent_cannot_complete_with_open_children(ledger_path):
    parent = add(ledger_path, "parent")
    child = add(ledger_path, "child", parent=parent)

    rc, out, err = run_cli(["set", parent, "--status", "completed", "--evidence", "e"])
    assert rc != 0
    assert "open children" in err

    rc, out, err = run_cli(["set", child, "--status", "completed", "--evidence", "e"])
    assert rc == 0

    rc, out, err = run_cli(["set", parent, "--status", "completed", "--evidence", "e"])
    assert rc == 0, err


def test_parent_can_complete_with_only_cancelled_children(ledger_path):
    parent = add(ledger_path, "parent")
    child = add(ledger_path, "child", parent=parent)
    rc, out, err = run_cli(["set", child, "--status", "cancelled", "--note", "n"])
    assert rc == 0

    rc, out, err = run_cli(["set", parent, "--status", "completed", "--evidence", "e"])
    assert rc == 0, err


def test_set_unknown_id_rejected(ledger_path):
    rc, out, err = run_cli(["set", "t404", "--status", "in_progress"])
    assert rc != 0
    assert "unknown id" in err


# ---------------------------------------------------------------------------
# edit / cycle rejection
# ---------------------------------------------------------------------------

def test_edit_add_depends_on(ledger_path):
    a = add(ledger_path, "a")
    b = add(ledger_path, "b")
    rc, out, err = run_cli(["edit", b, "--add-depends-on", a])
    assert rc == 0, err
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][b]["depends_on"] == [a]


def test_edit_dependency_cycle_rejected(ledger_path):
    a = add(ledger_path, "a")
    b = add(ledger_path, "b")
    rc, out, err = run_cli(["edit", b, "--add-depends-on", a])
    assert rc == 0
    rc, out, err = run_cli(["edit", a, "--add-depends-on", b])
    assert rc != 0
    assert "cycle" in err.lower()


def test_edit_self_dependency_cycle_rejected(ledger_path):
    a = add(ledger_path, "a")
    rc, out, err = run_cli(["edit", a, "--add-depends-on", a])
    assert rc != 0
    assert "cycle" in err.lower()


def test_edit_parent_cycle_rejected(ledger_path):
    a = add(ledger_path, "a")
    b = add(ledger_path, "b", parent=a)
    rc, out, err = run_cli(["edit", a, "--parent", b])
    assert rc != 0
    assert "cycle" in err.lower()


def test_edit_unknown_id_rejected(ledger_path):
    rc, out, err = run_cli(["edit", "t404", "--title", "x"])
    assert rc != 0
    assert "unknown id" in err


def test_edit_unknown_reference_rejected(ledger_path):
    a = add(ledger_path, "a")
    rc, out, err = run_cli(["edit", a, "--add-depends-on", "t404"])
    assert rc != 0
    assert "unknown depends-on" in err

    rc, out, err = run_cli(["edit", a, "--parent", "t404"])
    assert rc != 0
    assert "unknown parent" in err


def test_edit_add_output_and_input(ledger_path):
    a = add(ledger_path, "a")
    rc, out, err = run_cli(["edit", a, "--add-output", "out1", "--add-input", "in1"])
    assert rc == 0, err
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][a]["outputs"] == ["out1"]
    assert data["items"][a]["inputs"] == ["in1"]


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------

def test_show_prints_full_record(ledger_path):
    tid = add(ledger_path, "task one")
    rc, out, err = run_cli(["show", tid])
    assert rc == 0, err
    record = json.loads(out)
    assert record["id"] == tid
    assert record["title"] == "task one"


def test_show_unknown_id_rejected(ledger_path):
    rc, out, err = run_cli(["show", "t404"])
    assert rc != 0
    assert "unknown id" in err


def test_show_plain_unchanged_by_tree_flag_addition(ledger_path):
    """Regression: plain `show <id>` output must stay byte-identical."""
    tid = add(ledger_path, "task one")
    rc, out, err = run_cli(["show", tid])
    assert rc == 0, err
    record = json.loads(out)
    assert record == {
        "id": tid,
        "title": "task one",
        "parent": None,
        "depends_on": [],
        "status": "pending",
        "owner": "main",
        "kind": "other",
        "inputs": [],
        "outputs": [],
        "pass_criteria": [],
        "evidence": None,
        "note": None,
        "brief": None,
        "est_calls": None,
        "actual_calls": None,
        "agent_calls": {},
        "split_from": None,
        "created_at": record["created_at"],
        "started_at": None,
        "ended_at": None,
        "updated_at": record["updated_at"],
    }


def test_show_tree_renders_nested_children_with_indentation(ledger_path):
    parent = add(ledger_path, "parent task")
    child_a = add(ledger_path, "child a", parent=parent)
    child_b = add(ledger_path, "child b", parent=parent)
    grandchild = add(ledger_path, "grandchild", parent=child_a)

    rc, out, err = run_cli(["show", parent, "--tree"])
    assert rc == 0, err
    lines = out.splitlines()

    parent_line = next(l for l in lines if l.split()[0] == parent)
    child_a_line = next(l for l in lines if l.split()[0] == child_a)
    child_b_line = next(l for l in lines if l.split()[0] == child_b)
    grandchild_line = next(l for l in lines if l.split()[0] == grandchild)

    assert parent_line == f"{parent} [pending] parent task"
    assert child_a_line == f"  {child_a} [pending] child a"
    assert child_b_line == f"  {child_b} [pending] child b"
    assert grandchild_line == f"    {grandchild} [pending] grandchild"

    # depth-first order: parent, child a, grandchild, child b
    ids_in_order = [line.split()[0] for line in lines]
    assert ids_in_order.index(child_a) < ids_in_order.index(grandchild)
    assert ids_in_order.index(grandchild) < ids_in_order.index(child_b)


def test_show_tree_prints_criteria_evidence_note_lines(ledger_path):
    tid = add(ledger_path, "task with details", criteria=["must pass X", "must pass Y"])
    run_cli(["set", tid, "--status", "in_progress"])
    run_cli(["set", tid, "--status", "completed", "--evidence", "ran the tests", "--note", "all good"])

    rc, out, err = run_cli(["show", tid, "--tree"])
    assert rc == 0, err
    lines = out.splitlines()
    assert "    criteria: must pass X" in lines
    assert "    criteria: must pass Y" in lines
    assert "    evidence: ran the tests" in lines
    assert "    note: all good" in lines


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def test_summary_lists_open_items_with_ready_and_counts(ledger_path):
    dep = add(ledger_path, "dependency")
    blocked = add(ledger_path, "blocked", depends_on=dep)
    ready_task = add(ledger_path, "ready one")
    run_cli(["set", dep, "--status", "completed", "--evidence", "e"])

    rc, out, err = run_cli(["summary"])
    assert rc == 0, err
    lines = out.splitlines()
    open_lines = lines[:-2]
    assert not any(line.split()[0] == dep for line in open_lines)  # dep is completed, not open
    assert blocked in out
    assert ready_task in out
    # both `blocked` (dep now completed) and `ready_task` are ready
    assert f"ready: {blocked}, {ready_task}" in out
    assert "completed: 1" in out
    assert dep in out.split("completed:")[1]


def test_summary_all_includes_completed_and_cancelled(ledger_path):
    tid = add(ledger_path, "done task")
    run_cli(["set", tid, "--status", "completed", "--evidence", "e"])

    rc, out, err = run_cli(["summary"])
    assert rc == 0
    assert "done task" not in out

    rc, out, err = run_cli(["summary", "--all"])
    assert rc == 0
    assert "done task" in out


def test_summary_shows_parent_and_dep_markers(ledger_path):
    parent = add(ledger_path, "parent")
    child = add(ledger_path, "child", parent=parent, depends_on=parent)
    rc, out, err = run_cli(["summary"])
    assert rc == 0, err
    child_line = [line for line in out.splitlines() if line.strip().startswith(child)][0]
    assert f"^{parent}" in child_line
    assert f"<-{parent}" in child_line


def test_summary_compact_for_many_items(ledger_path):
    for i in range(50):
        add(ledger_path, f"item {i}")
    rc, out, err = run_cli(["summary"])
    assert rc == 0, err
    lines = out.splitlines()
    # 50 open items + ready line + completed/cancelled line
    assert len(lines) == 52
    for line in lines[:-2]:
        assert len(line) < 120


# ---------------------------------------------------------------------------
# locking / atomicity
# ---------------------------------------------------------------------------

def test_lock_contention_two_writers(ledger_path):
    add(ledger_path, "seed")

    errors: list[Exception] = []

    def worker(title):
        try:
            add(ledger_path, title)
        except Exception as exc:  # pragma: no cover - failure diagnostics
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    # seed + 8 workers, all unique ids, no lost updates
    assert len(data["items"]) == 9
    ids = {item["id"] for item in data["items"].values()}
    assert len(ids) == 9


def test_lock_retries_on_windows_delete_pending(ledger_path, monkeypatch):
    # Windows raises PermissionError when O_EXCL-creating a lockfile that is
    # still delete-pending; that is contention and must be retried.
    real_open = subtasks.os.open
    calls = {"n": 0}

    def flaky_open(path, flags, *args):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(13, "Permission denied", path)
        return real_open(path, flags, *args)

    monkeypatch.setattr(subtasks, "LOCK_RETRY_DELAY_SECONDS", 0.01)
    monkeypatch.setattr(subtasks.os, "open", flaky_open)
    add(ledger_path, "after-pending-delete")
    assert calls["n"] >= 2
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(data["items"]) == 1


def test_lock_timeout_when_held(ledger_path, monkeypatch):
    add(ledger_path, "seed")
    lock_path = ledger_path.parent / (ledger_path.name + ".lock")
    lock_path.touch()
    monkeypatch.setattr(subtasks, "LOCK_MAX_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(subtasks, "LOCK_RETRY_DELAY_SECONDS", 0.05)
    try:
        rc, out, err = run_cli(["add", "--title", "blocked-attempt"])
        assert rc != 0
        assert "lock" in err.lower()
    finally:
        lock_path.unlink(missing_ok=True)


def test_atomic_replace_leaves_no_tmp_file(ledger_path):
    add(ledger_path, "a")
    tmp_path = ledger_path.parent / (ledger_path.name + ".tmp")
    assert not tmp_path.exists()
    lock_path = ledger_path.parent / (ledger_path.name + ".lock")
    assert not lock_path.exists()


# ---------------------------------------------------------------------------
# R8: brief / est_calls / actual_calls / agent_calls / split_from
# ---------------------------------------------------------------------------

BRIEF1 = ".laiath/tasks/t/wp/WP1.md"
BRIEF2 = ".laiath/tasks/t/wp/WP2.md"


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / ".laiath/tasks/t/wp").mkdir(parents=True)
    for n in (1, 2):
        (root / f".laiath/tasks/t/wp/WP{n}.md").write_text("brief", encoding="utf-8")
    monkeypatch.setattr(subtasks, "get_repo_root", lambda: root)
    return root


def _items(ledger_path):
    return json.loads(ledger_path.read_text(encoding="utf-8"))["items"]


def test_add_brief_est_calls_split_from_recorded(ledger_path, repo):
    legacy = add(ledger_path, "legacy")
    absolute = str(repo / BRIEF1)
    new = add(ledger_path, "wp1", brief=absolute, est_calls=40, split_from=legacy)
    items = _items(ledger_path)
    assert items[new]["brief"] == BRIEF1
    assert items[new]["est_calls"] == 40
    assert items[new]["actual_calls"] is None
    assert items[new]["agent_calls"] == {}
    assert items[new]["split_from"] == legacy
    old = items[legacy]
    assert old["brief"] is None and old["est_calls"] is None
    assert old["actual_calls"] is None and old["agent_calls"] == {} and old["split_from"] is None


def test_add_brief_missing_file_rejected(ledger_path, repo):
    rc, _, err = run_cli(["add", "--title", "x", "--brief", ".laiath/tasks/t/wp/nope.md"])
    assert rc != 0 and "brief not found" in err


def test_add_brief_duplicate_rejected_unless_cancelled(ledger_path, repo):
    first = add(ledger_path, "a", brief=BRIEF1)
    rc, _, err = run_cli(["add", "--title", "b", "--brief", BRIEF1])
    assert rc != 0 and "already registered" in err
    run_cli(["set", first, "--status", "cancelled", "--note", "n"])
    assert add(ledger_path, "b", brief=BRIEF1) == "t2"


def test_add_brief_unique_per_owner(ledger_path, repo):
    research = add(ledger_path, "facts card", brief=BRIEF1, owner="research", kind="design")
    impl = add(ledger_path, "wp1", brief=BRIEF1)  # owner implement: allowed beside the research item
    items = _items(ledger_path)
    assert (items[research]["owner"], items[impl]["owner"]) == ("research", "implement")
    assert items[research]["brief"] == items[impl]["brief"] == BRIEF1
    rc, _, err = run_cli(["add", "--title", "wp1 again", "--brief", BRIEF1])
    assert rc != 0 and f"already registered on {impl} (owner implement)" in err


def test_edit_brief_checks_the_items_owner(ledger_path, repo):
    add(ledger_path, "facts card", brief=BRIEF1, owner="research")
    impl = add(ledger_path, "wp1", owner="implement")
    rc, _, err = run_cli(["edit", impl, "--brief", BRIEF1])
    assert rc == 0, err
    other = add(ledger_path, "wp1 b", owner="implement")
    rc, _, err = run_cli(["edit", other, "--brief", BRIEF1])
    assert rc != 0 and "already registered" in err


def test_find_item_by_brief_owner_and_open_first(ledger_path, repo):
    research = add(ledger_path, "facts card", brief=BRIEF1, owner="research")
    run_cli(["set", research, "--status", "completed"])
    impl = add(ledger_path, "wp1", brief=BRIEF1)
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert subtasks.find_item_by_brief(data, BRIEF1)["id"] == impl  # the open item wins
    assert subtasks.find_item_by_brief(data, BRIEF1, owner="research")["id"] == research
    assert subtasks.find_item_by_brief(data, BRIEF1, owner="debug") is None
    run_cli(["set", impl, "--status", "completed"])
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert subtasks.find_item_by_brief(data, BRIEF1)["id"] == research  # none open: first match, as before


def test_add_split_from_unknown_rejected(ledger_path, repo):
    rc, _, err = run_cli(["add", "--title", "x", "--split-from", "t9"])
    assert rc != 0 and "unknown split-from" in err


def test_edit_brief_and_est_calls(ledger_path, repo):
    a = add(ledger_path, "a", brief=BRIEF1)
    b = add(ledger_path, "b", owner="implement")  # same owner as a: the brief stays unique
    rc, _, err = run_cli(["edit", b, "--brief", BRIEF1])
    assert rc != 0 and "already registered" in err
    rc, _, err = run_cli(["edit", b, "--brief", "./" + BRIEF2, "--est-calls", "12"])
    assert rc == 0, err
    assert _items(ledger_path)[b]["brief"] == BRIEF2
    assert _items(ledger_path)[b]["est_calls"] == 12
    rc, _, err = run_cli(["edit", a, "--brief", BRIEF1])  # own brief is fine
    assert rc == 0, err
    rc, _, err = run_cli(["edit", a, "--est-calls", "0"])
    assert rc != 0 and "est-calls" in err


def test_record_agent_calls_overwrite_and_sum(ledger_path, repo):
    assert subtasks.record_agent_calls(ledger_path, BRIEF1, "a1", 1) is None
    assert not ledger_path.exists()
    item = add(ledger_path, "a", brief=BRIEF1)
    assert subtasks.record_agent_calls(ledger_path, BRIEF1, "a1", 10) == item
    assert subtasks.record_agent_calls(ledger_path, BRIEF1, "a1", 12) == item
    assert subtasks.record_agent_calls(ledger_path, BRIEF1, "a2", 5) == item
    rec = _items(ledger_path)[item]
    assert rec["agent_calls"] == {"a1": 12, "a2": 5}
    assert rec["actual_calls"] == 17
    assert subtasks.record_agent_calls(ledger_path, BRIEF2, "a1", 3) is None
    run_cli(["set", item, "--status", "cancelled", "--note", "n"])
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert subtasks.find_item_by_brief(data, BRIEF1) is None
    assert subtasks.record_agent_calls(ledger_path, BRIEF1, "a3", 1) is None


def test_summary_shows_est_act_split(ledger_path, repo):
    t1 = add(ledger_path, "root")
    add(ledger_path, "wp", brief=BRIEF1, est_calls=40, split_from=t1)
    subtasks.record_agent_calls(ledger_path, BRIEF1, "a1", 17)
    rc, out, err = run_cli(["summary"])
    assert rc == 0, err
    assert "est=40 act=17 split<-t1" in out


# ---------------------------------------------------------------------------
# kind + progress (R11)
# ---------------------------------------------------------------------------

def _progress():
    rc, out, err = run_cli(["progress"])
    assert rc == 0, err
    assert out.count("\n") == 0 and out.startswith("SUBTASKS_PROGRESS ")
    return json.loads(out[len("SUBTASKS_PROGRESS "):])


def _done(item_id):
    rc, _, err = run_cli(["set", item_id, "--status", "completed", "--evidence", "e"])
    assert rc == 0, err


def test_kind_default_from_owner(ledger_path):
    table = {
        "plan": "design", "research": "design", "implement": "implement",
        "runner": "validate", "executor": "validate", "debug": "debug", "check": "check",
        "red-team": "check", "scope": "design", "task-done-audit": "audit", "main": "other",
    }
    for owner, kind in table.items():
        item_id = add(ledger_path, owner, owner=owner)
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        assert data["items"][item_id]["kind"] == kind, owner
    assert subtasks.default_kind(None) == "other"
    assert subtasks.default_kind("weird") == "other"


def test_kind_explicit_and_edit(ledger_path):
    t1 = add(ledger_path, "a", owner="plan", kind="audit")
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][t1]["kind"] == "audit"
    rc, _, err = run_cli(["edit", t1, "--kind", "check"])
    assert rc == 0, err
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert data["items"][t1]["kind"] == "check"
    with pytest.raises(SystemExit):
        run_cli(["edit", t1, "--kind", "bogus"])
    with pytest.raises(SystemExit):
        run_cli(["add", "--title", "x", "--kind", "bogus"])


def test_progress_counts_top_level_only(ledger_path):
    t1 = add(ledger_path, "p", owner="implement")
    add(ledger_path, "child", owner="implement", parent=t1)
    t3 = add(ledger_path, "split", owner="implement")
    rc, _, err = run_cli(["set", t3, "--status", "cancelled", "--note", "split"])
    assert rc == 0, err
    _done("t2")
    _done(t1)
    p = _progress()
    assert p["total"] == 1 and p["done"] == 1 and p["cancelled"] == 1
    assert p["kinds"] == {"implement": {"total": 1, "done": 1}}
    assert [i["id"] for i in p["items"]] == ["t1", "t3"]
    assert p["items"][1]["status"] == "cancelled" and p["items"][1]["note"] == "split"


def test_progress_design_ended_rule(ledger_path):
    assert _progress()["design_ended"] is False
    add(ledger_path, "impl", owner="implement")
    assert _progress()["design_ended"] is False  # no design item
    t2 = add(ledger_path, "design", owner="plan")
    assert _progress()["design_ended"] is False  # open design
    _done(t2)
    assert _progress()["design_ended"] is True  # closed design + implement item
    # design closed but no other item
    ledger_path.unlink()
    t1 = add(ledger_path, "design", owner="plan")
    _done(t1)
    assert _progress()["design_ended"] is False
    add(ledger_path, "impl", owner="implement")
    assert _progress()["design_ended"] is True
    # an all-cancelled design (plus another item) also counts as ended
    ledger_path.unlink()
    t1 = add(ledger_path, "design", owner="plan")
    rc, _, err = run_cli(["set", t1, "--status", "cancelled", "--note", "n"])
    assert rc == 0, err
    add(ledger_path, "impl", owner="implement")
    assert _progress()["design_ended"] is True


def test_progress_missing_ledger(ledger_path):
    p = _progress()
    assert p["total"] == 0 and p["done"] == 0 and p["cancelled"] == 0
    assert p["design_ended"] is False and p["kinds"] == {} and p["items"] == []


def test_progress_legacy_item_without_kind(ledger_path):
    t1 = add(ledger_path, "old", owner="executor")
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    del data["items"][t1]["kind"]
    ledger_path.write_text(json.dumps(data), encoding="utf-8")
    p = _progress()
    assert p["items"][0]["kind"] == "validate"
    assert p["kinds"] == {"validate": {"total": 1, "done": 0}}


# ---------------------------------------------------------------------------
# R7 CLI friction
# ---------------------------------------------------------------------------

def _ledger(ledger_path):
    return json.loads(ledger_path.read_text(encoding="utf-8"))


def test_add_positional_title(ledger_path):
    rc, out, err = run_cli(["add", "--owner", "plan", "--kind", "design", "DESIGN: x"])
    assert rc == 0, err
    assert out == "t1"
    assert _ledger(ledger_path)["items"]["t1"]["title"] == "DESIGN: x"


def test_add_title_and_positional_conflict_errors(ledger_path):
    rc, out, err = run_cli(["add", "pos", "--title", "flag"])
    assert rc == 1
    assert "not both" in err
    rc, out, err = run_cli(["add"])
    assert rc == 1


def test_add_duplicate_pending_reuses(ledger_path):
    assert run_cli(["add", "--owner", "plan", "dup"])[1] == "t1"
    rc, out, err = run_cli(["add", "--owner", "plan", "dup"])
    assert rc == 0
    assert out == "reusing t1"
    assert len(_ledger(ledger_path)["items"]) == 1
    # different owner -> new item
    assert run_cli(["add", "--owner", "check", "dup"])[1] == "t2"


def test_add_brief_reuses_pending_implement_item(ledger_path, repo):
    assert add(ledger_path, "wp", brief=BRIEF1) == "t1"
    rc, out, err = run_cli(["add", "--title", "wp", "--brief", BRIEF1])
    assert rc == 0, err
    assert out == "reusing t1"
    assert len(_ledger(ledger_path)["items"]) == 1


def test_set_completed_without_evidence(ledger_path):
    tid = add(ledger_path, "task")
    rc, out, err = run_cli(["set", tid, "--status", "completed", "--note", "n"])
    assert rc == 0, err
    item = _ledger(ledger_path)["items"][tid]
    assert item["status"] == "completed"
    assert item["evidence"] == "manual"


def test_set_positional_status(ledger_path):
    tid = add(ledger_path, "task")
    rc, out, err = run_cli(["set", tid, "in_progress"])
    assert rc == 0, err
    assert _ledger(ledger_path)["items"][tid]["status"] == "in_progress"
    assert run_cli(["set", tid, "completed", "--status", "completed"])[0] == 1
    assert run_cli(["set", tid])[0] == 1


def test_record_agent_calls_by_id_sums(ledger_path):
    tid = add(ledger_path, "task")
    assert subtasks.record_agent_calls_by_id(ledger_path, tid, "a1", 5) == tid
    assert subtasks.record_agent_calls_by_id(ledger_path, tid, "a2", 7) == tid
    assert subtasks.record_agent_calls_by_id(ledger_path, tid, "a1", 6) == tid
    item = _ledger(ledger_path)["items"][tid]
    assert item["actual_calls"] == 13
    before = ledger_path.read_text(encoding="utf-8")
    assert subtasks.record_agent_calls_by_id(ledger_path, "t99", "a1", 1) is None
    assert ledger_path.read_text(encoding="utf-8") == before


def test_replay_main_calls_5_19_77(ledger_path):
    rc, out, err = run_cli(["add", "--owner", "plan", "--kind", "design", "DESIGN: level-1"])
    assert rc == 0, err
    tid = out
    rc, out, err = run_cli(["set", tid, "--status", "completed", "--note", "done"])
    assert rc == 0, err
    rc, out, err = run_cli(["add", "--owner", "implement", "IMPL: WP1"])
    assert rc == 0, err
    rc, out, err = run_cli(["add", "--owner", "check", "CHECK: gate"])
    assert rc == 0, err


def test_lock_timeout_reports_permission_error(ledger_path, monkeypatch):
    def denied(path, flags, *args):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(subtasks.os, "open", denied)
    monkeypatch.setattr(subtasks, "LOCK_MAX_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(subtasks, "LOCK_RETRY_DELAY_SECONDS", 0.05)
    rc, out, err = run_cli(["add", "--title", "x"])
    assert rc != 0
    assert "PermissionError" in err


def test_plan_lite_default_kind():
    assert subtasks.default_kind("plan-lite") == "design"
