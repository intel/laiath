# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_lint: created driver paths, excluded components, rule-pair precedence, brief command paths."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import validation_lint as vl  # noqa: E402


def _case(cid="V1", cmd="echo ok", **kw):
    case = {"id": cid, "title": "t", "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
            "new": True, "prompt_source": "n/a", "tier": "tier0", "est_min": 1,
            "run": {"cmd": cmd}, "pass": "exit 0"}
    case.update(kw)
    return case


def _all(res, rule):
    return [m for r, _c, m in (res[0] + res[1]) if r == rule]


def _task(tmp_path, brief_files=None, ult_rows=None):
    td = tmp_path / "task"
    (td / "wp").mkdir(parents=True)
    body = "# WP1\n\n## Goal\nx\n\n"
    if brief_files is not None:
        body += "## Files\n" + "".join(f"- `{f}`\n" for f in brief_files) + "\n"
    if ult_rows is not None:
        body += ("## ULT\n| id | design | est | cmd |\n|---|---|---|---|\n"
                 + "".join(f"| U{i + 1} | d | 1 | `{c}` |\n" for i, c in enumerate(ult_rows)))
    (td / "wp" / "WP1.md").write_text(body, encoding="utf-8")
    return td


def test_run_cmd_path_listed_in_a_brief_files_section_is_not_missing(tmp_path):
    td = _task(tmp_path, brief_files=["scenarios/new_driver.py"])
    res = vl.lint_testset({"cases": [_case(cmd="python3 scenarios/new_driver.py")]}, task_dir=td)
    assert not [m for m in _all(res, "drivers-missing-file") if "new_driver.py" in m], res


def test_run_cmd_path_named_by_no_brief_is_still_missing(tmp_path):
    td = _task(tmp_path, brief_files=["scenarios/other.py"])
    res = vl.lint_testset({"cases": [_case(cmd="python3 scenarios/new_driver.py")]}, task_dir=td)
    assert [m for m in _all(res, "drivers-missing-file") if "new_driver.py" in m], res


def test_brief_ult_command_path_that_exists_nowhere_is_reported(tmp_path):
    td = _task(tmp_path, ult_rows=["python3 tools/no_such_tool.py --check"])
    res = vl.lint_testset({"cases": [_case()]}, task_dir=td)
    msgs = [m for m in _all(res, "drivers-missing-file") if "no_such_tool.py" in m]
    assert msgs and "WP1:U1" in msgs[0], res


def test_brief_ult_command_path_created_by_the_brief_is_accepted(tmp_path):
    td = _task(tmp_path, brief_files=["tools/no_such_tool.py"], ult_rows=["python3 tools/no_such_tool.py --check"])
    res = vl.lint_testset({"cases": [_case()]}, task_dir=td)
    assert not [m for m in _all(res, "drivers-missing-file") if "no_such_tool.py" in m], res


def _scope(td, comp_decision, proposal_components):
    (td / "scope").mkdir(parents=True, exist_ok=True)
    scope = {"schema": "laiath.scope/v2",
             "components": [{"id": "C1", "decision": comp_decision}],
             "registry_proposals": [{"id": "P1", "kind": "feature", "label": "x", "why": "y",
                                     "components": proposal_components}],
             "conclusions": {"not_done": [{"component": "C1"}] if comp_decision == "exclude" else []}}
    (td / "scope" / "scope.json").write_text(json.dumps(scope), encoding="utf-8")
    return scope


def _proposal_findings(td, scope):
    out = vl._scope_json_findings(td, scope, "# plan\n\n## Ledger\n", {}, {"FE"})
    return [m for r, _c, m in out if r == "registry-proposal-unlanded" and "P1" in m]


def test_registry_proposal_of_an_excluded_component_need_not_land(tmp_path):
    td = tmp_path / "t"
    td.mkdir()
    assert not _proposal_findings(td, _scope(td, "exclude", ["C1"]))


def test_registry_proposal_of_an_included_component_must_still_land(tmp_path):
    td = tmp_path / "t"
    td.mkdir()
    assert _proposal_findings(td, _scope(td, "include", ["C1"]))


def test_non_e2e_tier0_message_states_the_ult_rule_wins_for_unit_cases():
    case = _case(cmd="cargo test -p x --lib")
    res = vl.lint_testset({"cases": [case], "task_type": ["FE"]}, task_dir=None)
    msgs = _all(res, "smoke-not-e2e") + _all(res, "ult-in-tier")
    assert msgs, res
    joined = " ".join(msgs)
    assert "ult-in-tier" in joined and "wins" in joined, joined


def test_prose_requests_and_git_range_raise_no_lint(tmp_path):
    assert not vl._HTTP_CLIENT_RE.search("the server requests. A pass text")
    assert vl._HTTP_CLIENT_RE.search("requests.get(url)")
    td = _task(tmp_path)
    res = vl.lint_testset({"cases": [_case(cmd="git diff --stat origin/main..HEAD")]}, task_dir=td)
    assert not _all(res, "drivers-missing-file"), res


def test_server_argv_placeholder_is_reported(tmp_path):
    td = _task(tmp_path)
    bad = _case(server={"argv": ["--model", "<model>"]})
    good = _case(cid="V2", server={"argv": ["--model", "qwen"]})
    res = vl.lint_testset({"cases": [bad, good]}, task_dir=td)
    msgs = _all(res, "argv-placeholder")
    assert len(msgs) == 1 and "<model>" in msgs[0], res
    assert "argv-placeholder" in vl.RULES
