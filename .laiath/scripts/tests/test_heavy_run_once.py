# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HG-037: a heavy case runs once (passes_needed 1, first FAIL final, lint passes-heavy).

Every spawned process is one bounded `validation_status.py` call (no loops, no re-invocation).
"""
from __future__ import annotations

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS))

import _test_validation_status as T  # noqa: E402
import validation_status as VS  # noqa: E402
from validation_lint import lint_testset  # noqa: E402

_CNT = T._CNT  # counter file cnt.txt: runs whose index matches `fails` exit 1
_HEAVY = "    cost: heavy\n"


def _entry(repo: Path, task: Path, cid: str) -> dict:
    return T._flat_entries(T._det_status(repo, task))[cid]


def test_h1_predicate():
    f = VS._run_once_case
    assert f({"cost": "heavy"})
    assert f({"est_min": 20})
    assert f({"est_min": 55})
    assert not f({"est_min": 19})
    assert not f({"est_min": 15})
    assert not f({"est_min": 14})
    assert not f({"est_min": True})
    assert not f({"pid": "suite/perf", "est_min": 5})
    assert f({"pid": "suite/perf", "est_min": 25})


def test_h6_threshold_parity():
    import validation_lint
    assert VS.HEAVY_EST_MIN == 20
    assert validation_lint._HEAVY_EST_MIN_FALLBACK == VS.HEAVY_EST_MIN
    assert not VS._heavy_case({"est_min": 19})
    assert VS._heavy_case({"est_min": 20})
    assert VS._heavy_case({"pid": "suite/perf", "est_min": 5})  # perf pid still tier2


def test_h2_fail_flags():
    fail = [{"outcome": "FAIL", "case": "X"}]
    assert VS._fail_flags(fail) == (True, False)
    assert VS._fail_flags(fail, run_once=True) == (True, True)
    ok = [{"outcome": "PASS", "case": "X"}]
    assert VS._fail_flags(ok) == (False, False)
    assert VS._fail_flags(ok, run_once=True) == (False, False)


def test_h3_run_once_first_fail_refused():
    repo, task = T._det_setup([("H", "exit 1", _HEAVY)])
    rc, out, err = T._run(repo, "run", str(task), "H")
    assert "H FAIL" in out, (rc, out, err)
    rc, out, err = T._run(repo, "run", str(task), "H")
    assert rc == 6 and "heavy case runs once" in err, (rc, out, err)
    e = _entry(repo, task, "H")
    assert e["passes_needed"] == 1 and e["run_once"] is True and e["fail_confirmed"] is True, e


def test_h4_light_case_unchanged():
    repo, task = T._det_setup([("L", _CNT.format(fails="0"), "")])
    rc, out, err = T._run(repo, "run", str(task), "L")
    assert "L FAIL" in out, (rc, out, err)
    rc, out, err = T._run(repo, "run", str(task), "L")
    assert rc != 6 and "L PASS" in out, (rc, out, err)
    e = _entry(repo, task, "L")
    assert e["passes_needed"] == 2 and not e.get("run_once"), e


def test_h5_run_once_passes_needed_one_after_flip():
    repo, task = T._det_setup([("H", _CNT.format(fails="0"), _HEAVY)])
    rc, out, err = T._run(repo, "run", str(task), "H")
    assert "H FAIL" in out, (rc, out, err)
    rc, out, err = T._run(repo, "run", str(task), "H", "--force")
    assert rc == 0 and "H PASS" in out, (rc, out, err)
    e = _entry(repo, task, "H")
    assert e["passes_needed"] == 1 and not e.get("passes_flip") and e["fresh_pass_count"] == 1, e


def _case(cid: str, **kw) -> dict:
    case = {
        "id": cid, "title": "t",
        "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
        "new": True, "prompt_source": "n/a — synthetic in-memory testset",
        "tier": "smoke", "est_min": 1, "run": {"cmd": "echo ok; exit 0"}, "pass": "exit 0",
    }
    case.update(kw)
    return case


def _lint(*cases):
    return lint_testset({"schema": "validation-testset/v2", "task_type": ["MAINT"],
                         "pass_policy": "explicit", "cases": list(cases)})


def _rules(items, cid):
    return [r for r, c, _m in items if c == cid]


def test_h6_lint():
    reason = "sampling: greedy near-tie flips"
    perf = {"pool": "new", "pid": "suite/perf", "anchors": []}
    errs, _w = _lint(_case("H1", cost="heavy", passes=2, passes_reason=reason))
    assert "passes-heavy" in _rules(errs, "H1")
    errs, warns = _lint(_case("H2", cost="heavy", provenance=perf, passes=1))
    assert "passes-signal-single" not in _rules(warns, "H2")
    assert "passes-heavy" not in _rules(errs, "H2")
    _e, warns = _lint(_case("L1", provenance=perf, passes=1))
    assert "passes-signal-single" in _rules(warns, "L1")
