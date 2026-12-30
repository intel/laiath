# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for feature_graph_state.py: subtask sync (idempotence, adoption, cancel) and status states."""
from __future__ import annotations

import json
import shutil
import sys
import types
import uuid
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import feature_graph as fg  # noqa: E402
import feature_graph_state as fgs  # noqa: E402
import subtasks  # noqa: E402
import testset_modes  # noqa: E402

SUPPORTED = {"ar", "spec", "batch", "radix", "vision"}

GRAPH = {
    "schema": "laiath.feature-graph/v1",
    "features": [
        {"id": "ar", "phase": "P1", "default": "on", "wps": ["core-a"], "contracts": ["C-AR"],
         "default_instance": "T01"},
        {"id": "batch", "phase": "P2", "default": "on", "wps": ["core-b"], "default_instance": "T01"},
    ],
    "edges": [
        {"id": "E1", "from": "ar", "to": "batch", "kind": "hard", "contract": "C-AR",
         "obligations": [
             {"id": "OB1", "owner": "batch", "wp": "core-c", "verify": ["T02", "T03@batch"]},
             {"id": "OB2", "owner": "batch", "na": "not applicable here"},
             {"id": "OB3", "owner": "batch", "na": "covered by OB1"},
         ]},
    ],
}


@pytest.fixture(autouse=True)
def stub_expand(monkeypatch):
    def fake(tdir, catalog=None):
        p = Path(tdir) / "validation-testset.yaml"
        if not p.is_file():
            return [], []
        ts = yaml.safe_load(p.read_text(encoding="utf-8"))
        cat = catalog if catalog is not None else testset_modes.load_catalog()
        insts = []
        for c in ts["cases"]:
            new, _f = testset_modes.expand_case(c, cat, SUPPORTED)
            insts += new
        return insts, []
    monkeypatch.setattr(testset_modes, "expand_testset", fake)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Graph dir with a testset, plus a temp ledger via env."""
    ledger = tmp_path / "ledger" / "subtasks.json"
    ledger.parent.mkdir()
    monkeypatch.setenv("LAIATH_SUBTASKS_FILE", str(ledger))
    d = tmp_path / "task"
    d.mkdir()
    cases = [{"id": "T01", "run": {"cmd": "echo a"}}, {"id": "T02", "run": {"cmd": "echo b"}},
             {"id": "T03", "modes": ["batch"], "run": {"cmd": "echo c"}}]
    (d / "validation-testset.yaml").write_text(yaml.safe_dump({"cases": cases}), encoding="utf-8")
    return d, ledger


def write_graph(d, doc):
    (d / "feature-graph.json").write_text(json.dumps(doc), encoding="utf-8")


def items_by_marker(ledger):
    data = subtasks.load_ledger(ledger)
    return {it["title"].split("]")[0] + "]": it for it in data["items"].values()}, data


def stub_status(monkeypatch, entries=None, exc=None, none=False):
    def fake(task_dir, ref="HEAD"):
        if exc is not None:
            raise exc
        if none:
            return None
        return {"taxonomy": {"quality": {"slug": entries or []}}}
    mod = types.ModuleType("validation_status")
    mod.status_now = fake
    monkeypatch.setitem(sys.modules, "validation_status", mod)


def entry(cid, state="fresh", outcome="PASS", need=1, have=1):
    return {"id": cid, "state": state, "last_outcome": outcome, "passes_needed": need,
            "fresh_pass_count": have}


def complete(ledger, item_id):
    assert subtasks.main(["set", item_id, "completed", "--evidence", "t"]) == 0


# ---- sync -----------------------------------------------------------------------------

def test_first_sync_adds_items_following_edges(env):
    d, ledger = env
    write_graph(d, GRAPH)
    res = fgs.sync_subtasks(d)
    assert (res["added"], res["adopted"], res["cancelled"], res["errors"]) == (4, 0, 0, [])
    by, data = items_by_marker(ledger)
    ar, batch = by["[fg:core:ar:core-a]"], by["[fg:core:batch:core-b]"]
    freeze, ob = by["[fg:freeze:C-AR]"], by["[fg:ob:OB1]"]
    assert freeze["depends_on"] == [ar["id"]]
    assert sorted(ob["depends_on"]) == sorted([freeze["id"], batch["id"]])
    assert (freeze["owner"], freeze["kind"]) == ("main", "validate")
    assert ob["owner"] == "implement"
    assert not any("OB2" in it["title"] or "OB3" in it["title"] for it in data["items"].values())


def test_second_sync_adds_nothing(env):
    d, ledger = env
    write_graph(d, GRAPH)
    fgs.sync_subtasks(d)
    res = fgs.sync_subtasks(d)
    assert (res["added"], res["adopted"], res["cancelled"]) == (0, 0, 0)
    assert res["unchanged"] == 4
    assert len(subtasks.load_ledger(ledger)["items"]) == 4


def test_removed_node_is_cancelled_with_note(env):
    d, ledger = env
    write_graph(d, GRAPH)
    fgs.sync_subtasks(d)
    g = json.loads(json.dumps(GRAPH))
    g["edges"][0]["obligations"] = g["edges"][0]["obligations"][1:]
    write_graph(d, g)
    res = fgs.sync_subtasks(d)
    assert res["cancelled"] == 1
    by, _ = items_by_marker(ledger)
    assert by["[fg:ob:OB1]"]["status"] == "cancelled"
    assert "feature graph: fg:ob:OB1 removed" in by["[fg:ob:OB1]"]["note"]


def test_completed_item_is_untouched(env):
    d, ledger = env
    write_graph(d, GRAPH)
    fgs.sync_subtasks(d)
    by, _ = items_by_marker(ledger)
    complete(ledger, by["[fg:ob:OB1]"]["id"])
    g = json.loads(json.dumps(GRAPH))
    g["edges"][0]["obligations"] = g["edges"][0]["obligations"][1:]
    write_graph(d, g)
    before = subtasks.load_ledger(ledger)["items"][by["[fg:ob:OB1]"]["id"]]
    res = fgs.sync_subtasks(d)
    after = subtasks.load_ledger(ledger)["items"][by["[fg:ob:OB1]"]["id"]]
    assert res["cancelled"] == 0 and before == after


def test_new_edge_extends_depends_on_of_existing_item(env):
    d, ledger = env
    g = json.loads(json.dumps(GRAPH))
    g["edges"][0]["obligations"] = [g["edges"][0]["obligations"][0]]
    g["features"][1]["wps"] = []
    write_graph(d, g)
    fgs.sync_subtasks(d)
    g["features"][1]["wps"] = ["core-b"]
    write_graph(d, g)
    res = fgs.sync_subtasks(d)
    assert res["added"] == 1 and res["adopted"] == 1


def test_brief_adoption(env):
    d, ledger = env
    # a task dir inside the repo so `--brief` is a repo file
    work = REPO_ROOT / ".laiath" / "tmp" / "run" / f"fgs-{uuid.uuid4().hex[:8]}"
    (work / "wp").mkdir(parents=True)
    try:
        (work / "wp" / "core-b.md").write_text("est_calls: 7\n\n# wp\n", encoding="utf-8")
        rel = (work / "wp" / "core-b.md").relative_to(REPO_ROOT).as_posix()
        assert subtasks.main(["add", "manual item", "--brief", rel]) == 0
        g = json.loads(json.dumps(GRAPH))
        g["edges"][0]["obligations"] = [g["edges"][0]["obligations"][0]]
        g["edges"][0]["obligations"][0]["wp"] = "core-b"
        g["features"][1]["wps"] = []
        g["features"][0]["wps"] = []
        (work / "feature-graph.json").write_text(json.dumps(g), encoding="utf-8")
        shutil.copy(d / "validation-testset.yaml", work / "validation-testset.yaml")
        res = fgs.sync_subtasks(work)
        data = subtasks.load_ledger(ledger)
        manual = [i for i in data["items"].values() if i["title"] == "manual item"][0]
        freeze = [i for i in data["items"].values() if i["title"].startswith("[fg:freeze:")][0]
        assert res["adopted"] == 1 and manual["depends_on"] == [freeze["id"]]
        assert not any(i["title"].startswith("[fg:ob:") for i in data["items"].values())
        assert fgs.sync_subtasks(work)["adopted"] == 0
        # status resolves the obligation through the brief
        stub_status_mod = types.ModuleType("validation_status")
        stub_status_mod.status_now = lambda *a, **k: None
        sys.modules["validation_status"] = stub_status_mod
        doc = fgs.status_doc(work)
        assert doc["edges"][0]["obligations"][0]["item"] == manual["id"]
    finally:
        sys.modules.pop("validation_status", None)
        shutil.rmtree(work, ignore_errors=True)


# ---- status ---------------------------------------------------------------------------

def ob_states(doc):
    return {o["id"]: o["state"] for e in doc["edges"] for o in e["obligations"]}


def test_obligation_and_feature_states(env, monkeypatch):
    d, ledger = env
    write_graph(d, GRAPH)
    # T01 (ar default_instance) has no record, so ar stops at contract-frozen (done needs it fresh-pass)
    stub_status(monkeypatch, [entry("T02")])
    doc = fgs.status_doc(d)
    assert ob_states(doc) == {"OB1": "wp-assigned", "OB2": "na", "OB3": "na"}
    assert {f["id"]: f["state"] for f in doc["features"]} == {"ar": "pending", "batch": "pending"}
    fgs.sync_subtasks(d)
    by, _ = items_by_marker(ledger)
    ob1, core_ar, freeze, core_b = (by["[fg:ob:OB1]"]["id"], by["[fg:core:ar:core-a]"]["id"],
                                    by["[fg:freeze:C-AR]"]["id"], by["[fg:core:batch:core-b]"]["id"])
    assert subtasks.main(["set", core_ar, "in_progress"]) == 0
    doc = fgs.status_doc(d)
    assert {f["id"]: f["state"] for f in doc["features"]}["ar"] == "in-progress"
    complete(ledger, core_ar)
    complete(ledger, freeze)
    doc = fgs.status_doc(d)
    assert {f["id"]: f["state"] for f in doc["features"]}["ar"] == "contract-frozen"
    assert doc["contracts"] == [{"id": "C-AR", "owner": "ar", "item": freeze, "state": "frozen"}]
    complete(ledger, core_b)
    complete(ledger, ob1)
    doc = fgs.status_doc(d)
    # T03@batch is a combo ref: no record in step 1, so the obligation stops at implemented
    assert ob_states(doc)["OB1"] == "implemented"
    refs = {v["ref"]: v for v in doc["edges"][0]["obligations"][0]["verify"]}
    assert refs["T02"]["record"] == "fresh-pass"
    assert refs["T03@batch"] == {"ref": "T03@batch", "resolved": True, "record": "no-record"}
    assert doc["counts"]["obligations"] == {"open": 0, "wp-assigned": 0, "implemented": 1,
                                            "verified": 0, "na": 2}


def test_verified_and_done_when_every_ref_fresh(env, monkeypatch):
    d, ledger = env
    g = json.loads(json.dumps(GRAPH))
    g["edges"][0]["obligations"] = [{"id": "OB1", "owner": "batch", "wp": "core-c", "verify": ["T02"]}]
    g["features"][1]["wps"] = ["core-b"]
    write_graph(d, g)
    fgs.sync_subtasks(d)
    by, _ = items_by_marker(ledger)
    for m in ("[fg:ob:OB1]", "[fg:core:ar:core-a]", "[fg:freeze:C-AR]", "[fg:core:batch:core-b]"):
        complete(ledger, by[m]["id"])
    stub_status(monkeypatch, [entry("T01"), entry("T02")])
    doc = fgs.status_doc(d)
    assert ob_states(doc) == {"OB1": "verified"}
    assert {f["id"]: f["state"] for f in doc["features"]} == {"ar": "done", "batch": "done"}


@pytest.mark.parametrize("ent,record", [
    (entry("T02"), "fresh-pass"),
    (entry("T02", need=2, have=1), "not-run"),
    (entry("T02", outcome="FAIL"), "fail"),
    (entry("T02", state="stale"), "stale"),
    (entry("T02", state="not_run", outcome=None), "not-run"),
    (entry("T09"), "no-record"),
])
def test_record_states(env, monkeypatch, ent, record):
    d, _ledger = env
    write_graph(d, GRAPH)
    stub_status(monkeypatch, [ent])
    doc = fgs.status_doc(d)
    refs = {v["ref"]: v["record"] for v in doc["edges"][0]["obligations"][0]["verify"]}
    assert refs["T02"] == record


def test_status_none_means_no_record_without_warning(env, monkeypatch):
    d, _ = env
    write_graph(d, GRAPH)
    stub_status(monkeypatch, none=True)
    doc = fgs.status_doc(d)
    assert {v["record"] for v in doc["edges"][0]["obligations"][0]["verify"]} == {"no-record"}
    assert not [x for x in doc["lint"] if x["rule"] == "fg-status-unreadable"]


@pytest.mark.parametrize("exc", [SystemExit(2), RuntimeError("boom")])
def test_status_now_failure_is_a_warning_not_an_exit(env, monkeypatch, exc):
    d, _ = env
    write_graph(d, GRAPH)
    stub_status(monkeypatch, exc=exc)
    doc = fgs.status_doc(d)
    warn = [x for x in doc["lint"] if x["rule"] == "fg-status-unreadable"]
    assert len(warn) == 1 and warn[0]["level"] == "warning"
    assert {v["record"] for v in doc["edges"][0]["obligations"][0]["verify"]} == {"no-record"}
    assert fg.main(["status", str(d), "--json"]) == 0


def test_no_graph_is_present_false(tmp_path, capsys):
    doc = fgs.status_doc(tmp_path)
    assert doc["present"] is False and doc["features"] == [] and doc["schema"] == fgs.STATUS_SCHEMA
    assert fg.main(["status", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["present"] is False


def test_cli_json_equals_status_doc(env, monkeypatch, capsys):
    d, _ = env
    write_graph(d, GRAPH)
    stub_status(monkeypatch, [entry("T02")])
    assert fg.main(["status", str(d), "--json"]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == json.dumps(fgs.status_doc(d))
    assert fg.main(["status", str(d)]) == 0
    assert "OB1" in capsys.readouterr().out


def test_cli_subtasks(env, capsys):
    d, ledger = env
    write_graph(d, GRAPH)
    assert fg.main(["subtasks", str(d)]) == 0
    assert capsys.readouterr().out.strip() == "added=4 adopted=0 cancelled=0 unchanged=0"
    assert fg.main(["subtasks", str(d)]) == 0
    assert capsys.readouterr().out.strip() == "added=0 adopted=0 cancelled=0 unchanged=4"


def test_status_malformed_json_does_not_raise(env, capsys):
    d, _ = env
    (d / "feature-graph.json").write_text("{not json", encoding="utf-8")
    doc = fgs.status_doc(d)
    assert doc["present"] is True and doc["features"] == [] and doc["edges"] == []
    assert [x["rule"] for x in doc["lint"]] == ["fg-load"] and doc["lint"][0]["level"] == "error"
    assert fg.main(["status", str(d), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["lint"][0]["rule"] == "fg-load"


def test_status_schema_invalid_does_not_raise(env, capsys):
    d, _ = env
    g = json.loads(json.dumps(GRAPH))
    del g["edges"][0]["kind"]
    write_graph(d, g)
    doc = fgs.status_doc(d)
    assert doc["present"] is True and doc["features"] == [] and doc["contracts"] == []
    assert any(x["rule"] == "fg-schema" and x["level"] == "error" for x in doc["lint"])
    assert doc["counts"]["features"] == {}
    assert fg.main(["status", str(d), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["present"] is True


def test_feature_mode_defaults_to_feature_id(env, monkeypatch):
    d, _ = env
    write_graph(d, GRAPH)
    stub_status(monkeypatch, [])
    doc = fgs.status_doc(d)
    assert all(f["mode"] == f["id"] for f in doc["features"] if "mode" not in
               next(x for x in GRAPH["features"] if x["id"] == f["id"]))


def test_feature_untracked_warning_only_with_ledger(env, monkeypatch):
    d, ledger = env
    write_graph(d, GRAPH)
    stub_status(monkeypatch, [])
    doc = fgs.status_doc(d)  # no ledger file yet
    assert not ledger.is_file()
    assert not [x for x in doc["lint"] if x["rule"] == "fg-feature-untracked"]
    fgs.sync_subtasks(d)  # ledger holds items for every feature
    assert not [x for x in fgs.status_doc(d)["lint"] if x["rule"] == "fg-feature-untracked"]
    g = json.loads(json.dumps(GRAPH))
    g["features"].append({"id": "vision", "phase": "P3", "default": "off", "wps": ["core-z"]})
    write_graph(d, g)  # ledger exists but holds nothing for the new feature
    doc = fgs.status_doc(d)
    warn = [x for x in doc["lint"] if x["rule"] == "fg-feature-untracked"]
    assert [(w["level"], w["id"]) for w in warn] == [("warning", "vision")]
    assert {f["id"]: f["state"] for f in doc["features"]}["vision"] == "pending"
