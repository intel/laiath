# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_lint scope-deliverable-uncited: a deliverable owned only by a later path stage owes no case yet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import validation_lint as vl  # noqa: E402

RULE = "scope-deliverable-uncited"


def _scope():
    return {
        "roadmap": [{"id": "S2"}, {"id": "S3"}],
        "components": [
            {"id": "C1", "name": "Y (S2, spec_solo)", "decision": "include",
             "deliverables": [{"id": "D1", "what": "spec solo preempt"}]},
            {"id": "C2", "name": "X (S3, batch)", "decision": "include",
             "deliverables": [{"id": "D11", "what": "batch preempt"}]},
        ],
    }


def _plan(rows, wp="WP-A"):
    body = "## Scope decisions\n| C1 | include -> R1 |\n| C2 | include -> R2 |\n\n## Requirement ledger\n"
    body += "| id | req | wp | files | cases |\n|---|---|---|---|---|\n"
    for rid, did, what in rows:
        body += f"| {rid} | {did}: {what} | {wp} | f.py | |\n"
    return body


def _run(monkeypatch, tmp_path, rows, stages, wp="WP-A"):
    monkeypatch.setattr(vl.scope_validate, "validate", lambda *a, **k: [])
    td = tmp_path / "task"
    td.mkdir(exist_ok=True)
    if stages is not None:
        (td / "path-handoff.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    res = vl._scope_json_findings(td, _scope(), _plan(rows, wp), by_id={}, types={"FE"})
    return [m for r, _c, m in res if r == RULE]


S2Q = {"stage": "S2", "session": "quality", "status": "in_progress"}


def _stages(s3_status="pending"):
    return [S2Q, {"stage": "S3", "session": "quality", "status": s3_status}]


def test_deliverable_session_future_stage_is_exempt(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [("R2", "D11", "batch preempt")], _stages())
    assert not any("D11" in m for m in msgs)


def test_deliverable_session_current_stage_keeps_error(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [("R1", "D1", "spec solo preempt")], _stages())
    assert any("D1:" in m and "names no testset case" in m for m in msgs)


def test_deliverable_session_finished_stage_keeps_error(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [("R2", "D11", "batch preempt")], _stages("completed"))
    assert any("D11" in m and "names no testset case" in m for m in msgs)


def test_deliverable_session_no_handoff_keeps_error(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [("R2", "D11", "batch preempt")], None)
    assert any("D11" in m and "names no testset case" in m for m in msgs)


def test_deliverable_session_uncited_still_errors_in_future_stage(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [], _stages())
    assert any("D11" in m and "cited by no ledger R row" in m for m in msgs)


# Path mode (issue 375): a quality cursor whose stage keeps a perf session owes no case for a deliverable that
# names the stage and whose every citing ledger row is owned by that perf session.

S2P = {"stage": "S2", "session": "perf", "status": "pending"}
# The S2 deliverable of the `_scope` fixture (component C1).
SOLO = _scope()["components"][0]["deliverables"][0]["id"]
SOLO_ROWS = [("R1", SOLO, "spec solo preempt")]


def _perf_stages(perf_skip=False, cursor_done=False):
    q = dict(S2Q, status="completed") if cursor_done else S2Q
    p = dict(S2P, skip={"reason": "x"}) if perf_skip else S2P
    return [q, p, {"stage": "S3", "session": "quality", "status": "pending"}]


def _uncased(msgs, did=SOLO + ":"):
    return any(did in m and "names no testset case" in m for m in msgs)


def test_kept_perf_owner_pair_is_exempt(monkeypatch, tmp_path):
    assert not _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(), wp="S2/perf session"))


def test_kept_perf_owner_wp_id_is_exempt(monkeypatch, tmp_path):
    assert not _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(), wp="WP-S2p1"))


def test_kept_perf_quality_owner_keeps_error(monkeypatch, tmp_path):
    assert _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(), wp="WP-VS2q1"))


def test_kept_perf_mixed_owner_keeps_error(monkeypatch, tmp_path):
    assert _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(), wp="S2/perf, WP-A"))


def test_kept_perf_other_stage_owner_keeps_error(monkeypatch, tmp_path):
    assert _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(), wp="S3/perf"))


UNSTAGED = "D-20"  # a deliverable id of a component whose name names no stage


def test_kept_perf_deliverable_not_naming_stage_keeps_error(monkeypatch, tmp_path):
    rows = [("R9", UNSTAGED, "unstaged thing")]
    monkeypatch.setattr(vl.scope_validate, "validate", lambda *a, **k: [])
    td = tmp_path / "task"
    td.mkdir()
    (td / "path-handoff.json").write_text(json.dumps({"stages": _perf_stages()}), encoding="utf-8")
    scope = _scope()
    scope["components"].append({"id": "C9", "name": "no stage", "decision": "include",
                                "deliverables": [{"id": UNSTAGED, "what": "unstaged thing"}]})
    res = vl._scope_json_findings(td, scope, _plan(rows, "S2/perf"), by_id={}, types={"FE"})
    assert _uncased([m for r, _c, m in res if r == RULE], UNSTAGED + ":")


def test_skipped_perf_keeps_error(monkeypatch, tmp_path):
    assert _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(perf_skip=True), wp="S2/perf"))


def test_cursor_in_perf_session_keeps_error(monkeypatch, tmp_path):
    assert _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, _perf_stages(cursor_done=True), wp="S2/perf"))


def test_no_path_mode_perf_owner_keeps_error(monkeypatch, tmp_path):
    assert _uncased(_run(monkeypatch, tmp_path, SOLO_ROWS, None, wp="S2/perf"))


def test_kept_perf_owner_still_needs_full_what_text(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [("R1", SOLO, "spec solo")], _perf_stages(), wp="S2/perf")
    assert any(f"{SOLO}:" in m and "lacks the scope.json `what` text" in m for m in msgs)


def test_kept_perf_owner_still_needs_citation(monkeypatch, tmp_path):
    msgs = _run(monkeypatch, tmp_path, [], _perf_stages(), wp="S2/perf")
    assert any(f"{SOLO} " in m and "cited by no ledger R row" in m for m in msgs)
