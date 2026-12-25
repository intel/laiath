# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L14: validation_status.py writes <task>/.validation-running.json while a case runs."""
import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent))

import _test_validation_status as T  # noqa: E402

REPO_ROOT = TESTS.parents[2]
MARKER = ".validation-running.json"


def _setup(cases):
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "mk-task"
    T._testset_with_cases(task, cases)
    return repo, task


def _case(cid, cmd):
    return T._CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence="")


def test_marker_present_during_case():
    side = "marker_copy.json"
    cmd = ("python -c \\\"import shutil; shutil.copy('.laiath/tasks/mk-task/%s', '%s')\\\""
           % (MARKER, side))
    repo, task = _setup(_case("M01", cmd))
    rc, out, err = T._run(repo, "run", str(task), "M01")
    assert rc == 0, (out, err)
    data = json.loads((repo / side).read_text(encoding="utf-8"))
    assert data["case"] == "M01"
    assert data["started_at"].endswith("Z") and "T" in data["started_at"]
    assert isinstance(data["pid"], int)
    assert "shutil.copy" in data["cmd"] and len(data["cmd"]) <= 300
    assert data["tier"] == "tier0"
    assert data["at_base"] is False
    assert not (task / MARKER).exists()


def test_marker_tier_names():
    """The marker carries the new tier names: a smoke case -> tier0, a full est-3 case -> tier1."""
    for cid, legacy_tier, est, want in (("M02", "smoke", "1", "tier0"), ("M03", "full", "3", "tier1")):
        side = f"marker_copy_{cid}.json"
        cmd = ("python -c \\\"import shutil; shutil.copy('.laiath/tasks/mk-task/%s', '%s')\\\""
               % (MARKER, side))
        case = _case(cid, cmd).replace("tier: smoke", f"tier: {legacy_tier}").replace("est_min: 1", f"est_min: {est}")
        repo, task = _setup(case)
        rc, out, err = T._run(repo, "run", str(task), cid)
        assert rc == 0, (out, err)
        data = json.loads((repo / side).read_text(encoding="utf-8"))
        assert data["case"] == cid and data["tier"] == want, data


def test_marker_removed_after_pass_fail_timeout():
    cases = (_case("P01", "exit 0") + _case("F01", "exit 1")
             + _case("T01", "python -c \\\"import time; time.sleep(30)\\\""))
    repo, task = _setup(cases)
    T._run(repo, "run", str(task), "P01")
    assert not (task / MARKER).exists()
    T._run(repo, "run", str(task), "F01")
    assert not (task / MARKER).exists()
    T._run(repo, "run", str(task), "T01", "--timeout", "2")
    assert not (task / MARKER).exists()


def test_marker_not_a_dependency():
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    line = ".laiath/tasks/**/.validation-running.json"
    assert line in gi.splitlines() or line in gi.replace("\r\n", "\n").splitlines()
    repo, task = _setup(_case("D01", "exit 0"))
    (repo / ".gitignore").write_text(line + "\n", encoding="utf-8")
    vs = T._vs_module()
    before = vs._diff_fingerprint(repo, ["."], [])
    (task / MARKER).write_text("{}", encoding="utf-8")
    after = vs._diff_fingerprint(repo, ["."], [])
    assert before == after
