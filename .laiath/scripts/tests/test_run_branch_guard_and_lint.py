# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`run` refuses a HEAD branch that differs from the recorded base branch; lint warns on an unsupported
speculative-mode case and on a driver env var nobody sets or names (warning-level rules)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS))

import _test_validation_status as T  # noqa: E402
from validation_lint import lint_testset  # noqa: E402


def _record_base(repo: Path, task: Path, branch: str) -> str:
    sha = T._git(repo, "rev-parse", "HEAD").stdout.strip()
    tj = {"base_commit": {"sha": sha, "how": "manual", "branch": branch}}
    (task / "task.json").write_text(json.dumps(tj), encoding="utf-8")
    return sha


def test_run_refuses_branch_changed():
    repo, task = T._det_setup([("B", "exit 0", "")])
    sha = _record_base(repo, task, "some-other-branch")
    rc, out, err = T._run(repo, "run", str(task), "B")
    assert rc == 6 and "BASE-STOP branch-changed" in err and "some-other-branch" in err, (rc, out, err)
    assert "B PASS" not in out
    # an explicit override already used by the tool lifts the refusal
    rc, out, err = T._run(repo, "run", str(task), "B", env_extra={"LAIATH_VALIDATION_BASE": sha})
    assert rc != 6 and "B PASS" in out, (rc, out, err)


def test_run_same_branch_unaffected():
    repo, task = T._det_setup([("B", "exit 0", "")])
    cur = T._git(repo, "branch", "--show-current").stdout.strip()
    _record_base(repo, task, cur)
    rc, out, err = T._run(repo, "run", str(task), "B")
    assert rc == 0 and "B PASS" in out, (rc, out, err)


def _case(cid: str, cmd: str, **kw) -> dict:
    case = {
        "id": cid, "title": "t",
        "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
        "new": True, "prompt_source": "n/a — synthetic in-memory testset",
        "tier": "smoke", "est_min": 1, "run": {"cmd": cmd}, "pass": "exit 0",
    }
    case.update(kw)
    return case


def _lint(task_dir, *cases):
    return lint_testset({"schema": "validation-testset/v2", "task_type": ["MAINT"],
                         "pass_policy": "explicit", "cases": list(cases)}, task_dir=task_dir)


def _rules(items, cid):
    return [r for r, c, _m in items if c == cid]


def test_spec_mode_needs_support_line():
    errs, warns = _lint(None, _case("S1", "echo dflash2 run"))
    assert "spec-mode-no-support" in _rules(warns, "S1") and not _rules(errs, "S1")
    _e, warns = _lint(None, _case("S2", "echo dflash2 run", support="docs/features/matrix.md:42"))
    assert "spec-mode-no-support" not in _rules(warns, "S2")
    _e, warns = _lint(None, _case("S3", "echo plain run"))
    assert "spec-mode-no-support" not in _rules(warns, "S3")
    _e, warns = _lint(None, _case("S4", "echo specific thing"))
    assert "spec-mode-no-support" not in _rules(warns, "S4")


def test_driver_env_must_be_set_or_named(tmp_path):
    task = tmp_path / "t"
    (task / "scenarios").mkdir(parents=True)
    (task / "scenarios" / "drv.py").write_text(
        "import os\nx = os.environ.get('LAIATH_FOO_MODE')\ny = os.environ['LAIATH_SET_IN_CMD']\n", encoding="utf-8")
    cmd = "LAIATH_SET_IN_CMD=1 python3 scenarios/drv.py"
    _e, warns = _lint(task, _case("E1", cmd))
    msgs = [m for r, c, m in warns if c == "E1" and r == "driver-env-unset"]
    assert len(msgs) == 1 and "LAIATH_FOO_MODE" in msgs[0], warns
    (task / "plan.md").write_text("## Runtime assumptions\n\n- RA-1 LAIATH_FOO_MODE=on is set on the box\n\n## Next\n",
                                  encoding="utf-8")
    _e, warns = _lint(task, _case("E1", cmd))
    assert "driver-env-unset" not in _rules(warns, "E1"), warns
