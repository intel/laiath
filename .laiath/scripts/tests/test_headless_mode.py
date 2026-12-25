# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V01: headless flag, stage-io S5m vs S5, next_stage walk, roadmap_sessions (plain pytest, in-process, no subprocess).

Run with the env unset: `env -u LAIATH_HEADLESS_GOAL python -m pytest -q -p no:cacheprovider <this file>`.
Every test sets or clears LAIATH_HEADLESS_GOAL through monkeypatch itself.
"""
import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import capabilities  # noqa: E402
import stage_io  # noqa: E402
import task_types  # noqa: E402

ENV = "LAIATH_HEADLESS_GOAL"

# Build-87 shape: four roadmap stages, every capability keeps the default `required` perf session.
STAGES = [
    {"id": "S1", "title": "AR + client API + long context", "depends_on": [], "capabilities": ["ar_decode", "client_api"]},
    {"id": "S2", "title": "layer cache", "depends_on": ["S1"], "capabilities": ["radix_cache"]},
    {"id": "S3", "title": "layer concurrency", "depends_on": ["S2"], "capabilities": ["batched_decode"]},
    {"id": "S4", "title": "layer kv", "depends_on": ["S3"], "capabilities": ["turboquant_kv"]},
]


def put(p: Path, d) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")


def epic_parent(tmp: Path, roadmap=None, caps=None) -> Path:
    """A parent task dir (task.json + scope/scope.json) under tmp/.laiath/tasks, with analysis-summary.md."""
    (tmp / ".laiath").mkdir(parents=True, exist_ok=True)
    parent = tmp / ".laiath" / "tasks" / "epic-parent"
    put(parent / "task.json", {"title": "epic-parent", "status": "in_progress", "meta": {}})
    put(parent / "scope" / "scope.json", {"roadmap": roadmap or STAGES, "capabilities": caps or []})
    (parent / "analysis-summary.md").write_text("# summary\n", encoding="utf-8")
    return parent


def stage_child(parent: Path) -> Path:
    child = parent.parent / "epic-parent-s1-quality"
    put(child / "task.json", {"title": "child", "parent": parent.name, "meta": {"stage_id": "S1", "session": "quality"}})
    return child


def test_headless_flag_and_default_mode_unchanged(monkeypatch):
    scope2 = {"roadmap": STAGES[:2], "capabilities": []}
    one = {"roadmap": [{"id": "S1", "title": "t", "capabilities": ["c"]}], "capabilities": [{"id": "c", "perf_session": "skipped"}]}
    seen = []
    for val in (None, "0", "1"):
        if val is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, val)
        assert task_types.headless() is (val == "1"), val
        seen.append((task_types.default_mode(scope2), task_types.default_mode(one), task_types.default_mode({})))
    assert seen == [("epic", "scope", "scope")] * 3, seen


def test_stage_io_s5m_applies_headless_only(monkeypatch, tmp_path):
    parent = epic_parent(tmp_path)
    child = stage_child(parent)
    monkeypatch.delenv(ENV, raising=False)
    c = stage_io.Ctx(parent)
    assert c.applies("epic-parent") and not c.applies("headless-merge")
    monkeypatch.setenv(ENV, "0")
    c = stage_io.Ctx(parent)
    assert c.applies("epic-parent") and not c.applies("headless-merge")
    monkeypatch.setenv(ENV, "1")
    c = stage_io.Ctx(parent)
    assert c.applies("headless-merge") and not c.applies("epic-parent")
    # a stage child is neither, with or without the env
    for val in (None, "1"):
        if val is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, val)
        cc = stage_io.Ctx(child)
        assert cc.stage_child and not cc.applies("epic-parent") and not cc.applies("headless-merge")
    # a one-stage roadmap with no required perf session is no epic: neither applies
    one = epic_parent(tmp_path / "one", roadmap=[{"id": "S1", "title": "t", "capabilities": ["c"]}],
                      caps=[{"id": "c", "perf_session": "skipped"}])
    c = stage_io.Ctx(one)
    assert not c.applies("epic-parent") and not c.applies("headless-merge")


def test_next_stage_walk_headless_parent(monkeypatch, tmp_path):
    """RT-1: a trimmed table (S5, S5m, S7 copied from the real one) walked by the real next_stage."""
    real = stage_io.load_table()
    keep = {"S5", "S5m", "S7"}
    trimmed = {**real, "stages": [r for r in real["stages"] if r["stage"] in keep]}
    assert [r["stage"] for r in trimmed["stages"]] == ["S5", "S5m", "S7"], "S5m must sit right after S5"
    monkeypatch.setattr(stage_io, "load_table", lambda path=None: trimmed)
    parent = epic_parent(tmp_path)

    monkeypatch.setenv(ENV, "1")
    assert stage_io.next_stage(parent)[0] == "S5m"
    put(parent / "session-merge.json", {"schema": "laiath.session-merge/v1"})
    nxt = stage_io.next_stage(parent)[0]
    assert nxt not in ("S5m", "S5") and nxt == "S7", nxt

    (parent / "session-merge.json").unlink()
    monkeypatch.delenv(ENV, raising=False)
    assert stage_io.next_stage(parent)[0] == "S5"


def test_s5m_row_matches_contract():
    row = next(r for r in stage_io.load_table()["stages"] if r["stage"] == "S5m")
    assert row["applies"] == "headless-merge"
    assert [p["id"] for p in row["consumes"]] == ["summary-doc"]
    assert row["produces"] == [{"id": "session-merge", "check": ["@exists", "{task_dir}/session-merge.json"]}]
    assert "epic.py merge" in row["hint"] and "never epic create" in row["hint"]


def test_roadmap_sessions_build87_shape():
    sess = capabilities.roadmap_sessions({"roadmap": STAGES, "capabilities": []})
    assert [(s["stage"], s["session"]) for s in sess] == [
        (f"S{i}", k) for i in range(1, 5) for k in ("quality", "perf")]
    assert all(s["skip_reason"] is None for s in sess)
    assert sess[0]["capabilities"] == ["ar_decode", "client_api"] and sess[0]["title"] == STAGES[0]["title"]
    assert sess[1]["capabilities"] == ["ar_decode", "client_api"]  # perf: the required flags only
    assert sess[2]["capabilities"] == ["radix_cache"]


def test_roadmap_sessions_skipped_perf_text():
    caps = [{"id": "a", "perf_session": "skipped"}, {"id": "b", "perf_session": "skipped"}]
    sess = capabilities.roadmap_sessions(
        {"roadmap": [{"id": "S1", "title": "gate", "capabilities": ["a", "b"]}], "capabilities": caps})
    assert len(sess) == 2
    q, p = sess
    assert q["session"] == "quality" and q["capabilities"] == ["a", "b"] and q["skip_reason"] is None
    assert p["session"] == "perf" and p["capabilities"] == [] and p["skip_reason"] == "a=skipped, b=skipped"
    # partly skipped: perf stays required and lists only the required flags
    caps2 = [{"id": "a", "perf_session": "skipped"}, {"id": "b"}]
    p2 = capabilities.roadmap_sessions(
        {"roadmap": [{"id": "S1", "title": "t", "capabilities": ["a", "b"]}], "capabilities": caps2})[1]
    assert p2["capabilities"] == ["b"] and p2["skip_reason"] is None
    # malformed input is an empty list, never a crash
    assert capabilities.roadmap_sessions({}) == [] and capabilities.roadmap_sessions(None) == []


if __name__ == "__main__":
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", __file__]))
