# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V04 / WP4: epic bound state `model-limit` (epic_tests.case_state / agg_states / tests_state / final_selection).

Plain pytest, in-process, no process spawned. Holder files are written by hand (the stage-exit refusal in epic.py
reads `tests_state(...)["stages"][k]["model_limit"]`; `bound` reports an accepted item as `pass`).
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import epic  # noqa: E402
import epic_tests  # noqa: E402
import stage_io  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _model_limit_fixture as fx  # noqa: E402

ML = {"evidence": "oracle-parity", "run_ts": "t", "parity_case": "V14"}


def ent(cid, outcome="PASS", state="fresh", ml=None):
    e = {"id": cid, "state": state, "last_outcome": outcome, "fresh_pass_count": 1 if outcome == "PASS" else 0,
         "passes_needed": 1}
    if ml:
        e["model_limit"] = ml
    return e


def status(*entries, head="H"):
    return {"head_commit": head, "taxonomy": {"ci": {"slug": list(entries)}}}


def holder(root, name, cases, st):
    d = Path(root) / name
    d.mkdir(parents=True)
    (d / "validation-testset.yaml").write_text(json.dumps({"epic_items": {"u-a": cases}}), encoding="utf-8")
    if st is not None:
        (d / "validation-status.json").write_text(json.dumps(st), encoding="utf-8")
    return d


def plan():
    sess = {"k": 1, "stage": "S1", "session": "quality", "title": "t", "goal": "g", "acceptance": ["a"],
            "out_of_scope": [], "tests": {"tiers": ["tier0"], "run": ["u-a"], "defer": []}}
    p = {"schema": epic_tests.PLAN_SCHEMA, "epic": "e", "title": "E", "task_type": "none-type",
         "items": [], "sessions": [sess]}
    scope = {"user_tests": {"mode": "extend", "entries": [{"id": "u-a", "kind": "quality"}]}}
    return epic_tests.enrich(p, "x", "none-type", scope)


def test_case_state_model_limit():
    e = ent("V15", "FAIL", ml=ML)
    assert epic_tests.case_state(e) == "model-limit"  # no entries map: no parity mapping
    assert epic_tests.case_state(e, {"V14": ent("V14")}) == "model-limit"
    assert epic_tests.case_state(ent("V15", "FAIL")) == "fail"
    assert epic_tests.case_state(ent("V15")) == "pass"
    assert epic_tests.ACCEPTED_STATES == ("pass", "model-limit")


def test_stale_model_limit_is_stale():
    assert epic_tests.case_state(ent("V15", "FAIL", state="stale", ml=ML)) == "stale"


@pytest.mark.parametrize("states,want", [
    (["pass", "model-limit"], "model-limit"), (["model-limit", "stale"], "stale"),
    (["model-limit", "unrun"], "unrun"), (["fail", "model-limit"], "fail"), (["model-limit"], "model-limit"),
    (["pass", "pass"], "pass"), ([], "unrun")])
def test_agg_precedence(states, want):
    assert epic_tests.agg_states(states) == want


def _two(tmp_path, parity_in_same=True, parity_fresh=True):
    cases = ["V15", "V14"] if parity_in_same else ["V15"]
    ents = [ent("V15", "FAIL", ml=ML)]
    if parity_in_same:
        ents.append(ent("V14", "PASS" if parity_fresh else "FAIL"))
    return {1: holder(tmp_path, "h1", cases, status(*ents))}


def test_tests_state_accepts_model_limit(tmp_path):
    p = plan()
    st = epic_tests.tests_state(p, _two(tmp_path), "H")
    assert st["mandatory"][0]["state"] == "model-limit"
    assert set(st["stages"][0]["bound"].values()) == {"pass"}
    assert st["stages"][0]["model_limit"] and set(st["stages"][0]["model_limit"]) <= set(st["stages"][0]["bound"])
    assert st["accepted"] is True


def test_final_selection_skips_model_limit(tmp_path):
    p = plan()
    hs = _two(tmp_path)
    sts = {1: epic_tests.read_status(hs[1])}
    assert epic_tests.final_selection(p, hs, sts, head="H") == {}


def _stage_exit_env(tmp_path, monkeypatch, parity_pass=True, ml=True):
    """A fixture epic (parent handoff + one quality child holding the bound item) that cmd_stage_exit reads in-process."""
    root = tmp_path / "repo"
    tasks = root / ".laiath" / "tasks"
    parent = tasks / "parent"
    (parent / "scope").mkdir(parents=True)
    (parent / "scope" / "scope.json").write_text(json.dumps({"capabilities_subject": {"kind": "feature"}}), encoding="utf-8")
    (parent / "handoff.json").write_text(json.dumps({"schema": "laiath.epic-handoff/v2", "stages": [
        {"stage": "S1", "session": "quality", "status": "in_progress", "task": "child"}]}), encoding="utf-8")
    (parent / epic.EPIC_PLAN_NAME).write_text("{}", encoding="utf-8")
    ents = [ent("V15", "FAIL", ml=ML if ml else None), ent("V14", "PASS" if parity_pass else "FAIL")]
    child = holder(tasks, "child", ["V15", "V14"], status(*ents))
    (child / "task.json").write_text(json.dumps({"parent": "parent", "status": "in_progress", "meta": {
        "stage_id": "S1", "session": "quality", "epic_tests": {"k": 1, "stage": "S1", "session": "quality"}}}), encoding="utf-8")
    monkeypatch.setattr(epic, "repo_root", lambda: root)
    monkeypatch.setattr(epic, "_git_head", lambda r: "H")
    monkeypatch.setattr(epic, "_write_prompts", lambda *a, **k: None)
    monkeypatch.setattr(stage_io, "check_stage", lambda *a, **k: [])
    monkeypatch.setattr(epic_tests, "load_plan", lambda p: plan())
    args = argparse.Namespace(child=".laiath/tasks/child", commit="abc", row=[], known_limit=[], smoke_case=[])
    return args


def test_stage_exit_accepts_model_limit(tmp_path, monkeypatch, capsys):
    """epic.cmd_stage_exit over a stage whose bound item is `model-limit`: rc 0, no refusal line."""
    args = _stage_exit_env(tmp_path, monkeypatch)
    assert epic.cmd_stage_exit(args) == 0
    assert "bound items not passing" not in capsys.readouterr().err


def test_stage_exit_refuses_failed_bound_item(tmp_path, monkeypatch, capsys):
    """Positive control: the same stage with a plain FAIL (no model_limit) is refused."""
    args = _stage_exit_env(tmp_path, monkeypatch, ml=False)
    assert epic.cmd_stage_exit(args) == 1
    assert "bound items not passing" in capsys.readouterr().err


def test_final_check_two_holders(tmp_path):
    p = plan()
    # parity case mapped in the same holder and fresh PASS: accepted, not reselected
    hs = _two(tmp_path / "a")
    st = epic_tests.tests_state(p, hs, "H")
    assert st["accepted"] is True
    assert epic_tests.final_selection(p, hs, {1: epic_tests.read_status(hs[1])}, head="H") == {}
    # parity case absent from this holder (only in another holder): fail, not accepted
    hs2 = _two(tmp_path / "b", parity_in_same=False)
    hs2[2] = holder(tmp_path / "b", "h2", ["V14"], status(ent("V14")))
    s2 = epic_tests.tests_state(p, hs2, "H")
    assert s2["accepted"] is False
    assert epic_tests.case_state(ent("V15", "FAIL", ml=ML), {}) == "fail"
    # parity case present but FAIL: fail
    hs3 = _two(tmp_path / "c", parity_fresh=False)
    assert epic_tests.tests_state(p, hs3, "H")["accepted"] is False


def test_final_check_runs_build_and_drops_hand_edit(tmp_path):
    """epic._final_check runs `validation_status.py build` per holder (real subprocess): a hand-set `model_limit` on a FAIL
    entry with no `model-limit:` integrity record does not survive the rebuild and the case state is `fail`."""
    repo, task = fx.prepare(tmp_path / "x", do_oracle=False, run_2b=False)
    st = fx.status(repo, task)
    e = fx.entry(st, fx.CASE_2C)
    e["model_limit"] = dict(ML)
    (task / "validation-status.json").write_text(json.dumps(st), encoding="utf-8")
    assert fx.entry(json.loads((task / "validation-status.json").read_text(encoding="utf-8")), fx.CASE_2C).get("model_limit")
    head = epic._git_head(repo)
    state, sel, failed = epic._final_check(repo, plan(), {1: task}, head)
    assert failed == set()
    after = fx.entry(json.loads((task / "validation-status.json").read_text(encoding="utf-8")), fx.CASE_2C)
    assert "model_limit" not in after
    assert epic_tests.case_state(after, {fx.CASE_2C: after}) == "fail"
