# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_lint mode rules: mode-unknown, mode-conflict, mode-unsupported (testset `modes:` axis)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import validation_lint as vl  # noqa: E402

MODE_RULES = ("mode-unknown", "mode-conflict", "mode-unsupported")
DRIVER = 'MODES_SUPPORTED = ("ar", "spec", "batch")\nprint("hi")\n'


def _task(tmp_path, driver=DRIVER):
    td = tmp_path / "task"
    (td / "scenarios").mkdir(parents=True)
    if driver is not None:
        (td / "scenarios" / "drv.py").write_text(driver, encoding="utf-8")
    return td


def _case(modes, cmd="python3 scenarios/drv.py", **kw):
    case = {"id": "M1", "title": "t", "provenance": {"pool": "new", "pid": "harness/unit/M1", "anchors": []},
            "new": True, "prompt_source": "n/a", "tier": "tier0", "est_min": 1,
            "run": {"cmd": cmd}, "pass": "exit 0", "modes": modes}
    case.update(kw)
    return case


def _rules(res):
    return sorted({r for r, _c, _m in (res[0] + res[1]) if r in MODE_RULES})


def _lint(td, case):
    return vl.lint_testset({"cases": [case]}, task_dir=td)


def test_clean_modes_case_fires_no_mode_rule(tmp_path):
    td = _task(tmp_path)
    assert _rules(_lint(td, _case(["ar", "spec", "spec+batch"]))) == []


def test_unknown_mode_is_an_error(tmp_path):
    td = _task(tmp_path)
    res = _lint(td, _case(["ar", "warp"]))
    assert [r for r, _c, _m in res[0] if r == "mode-unknown"], res
    assert not [r for r, _c, _m in res[1] if r == "mode-unknown"]


def test_conflict_via_exported_argv_is_an_error(tmp_path):
    td = _task(tmp_path)
    cmd = 'export LAIATH_ME_EXTRA_ARGV="--foo --no-dspark"; python3 scenarios/drv.py'
    res = _lint(td, _case(["spec"], cmd=cmd))
    hits = [(c, m) for r, c, m in res[0] if r == "mode-conflict"]
    assert hits and hits[0][0] == "M1@spec" and "--no-dspark" in hits[0][1], res


def test_conflict_via_mode_args_in_server_argv(tmp_path):
    td = _task(tmp_path)
    res = _lint(td, _case(["spec"], mode_args={"spec": ["--no-mtp"]}))
    assert [r for r, _c, _m in res[0] if r == "mode-conflict"], res


def test_undeclared_combo_is_a_warning_not_an_error(tmp_path):
    td = _task(tmp_path)
    res = _lint(td, _case(["ar", "vision"]))
    assert [r for r, _c, _m in res[1] if r == "mode-unsupported"], res
    assert not [r for r, _c, _m in res[0] if r in MODE_RULES], res


def test_no_declaring_driver_is_a_warning(tmp_path):
    td = _task(tmp_path, driver="print('no declaration')\n")
    res = _lint(td, _case(["ar"]))
    assert _rules(res) == ["mode-unsupported"] and not [r for r, _c, _m in res[0] if r in MODE_RULES]


def test_case_without_modes_gets_no_mode_finding(tmp_path):
    td = _task(tmp_path)
    case = _case(["ar"])
    case.pop("modes")
    assert _rules(_lint(td, case)) == []


def test_rules_registered():
    for r in MODE_RULES:
        assert r in vl.RULES


@pytest.mark.parametrize("missing", ["catalog"])
def test_missing_catalog_never_breaks_lint(tmp_path, monkeypatch, missing):
    import testset_modes as tm

    def boom(*_a, **_k):
        raise FileNotFoundError("no catalog")

    monkeypatch.setattr(tm, "load_catalog", boom)
    td = _task(tmp_path)
    assert _rules(_lint(td, _case(["ar"]))) == []
