# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Plain `promote` unchanged, in-flight secondary refusal and concurrent finalize (WP-R3; V03).

Bounds: every spawned process is one `validation_status.py` / `git` call; the concurrency test starts exactly two
`Popen` children and waits for both (no loop re-spawns anything).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS))

import _test_validation_status as T  # noqa: E402
import sweep_state as SS  # noqa: E402


_CASE = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new - test fixture"
    tier: {tier}
    est_min: 1
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
    deps: ["{dep}"]
{extra}"""


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_BOX", "LAIATH_GPU_SELECTOR", "LAIATH_GPU_BDF_PROBE",
              "ONEAPI_DEVICE_SELECTOR", "LAIATH_GPU_MACHINE"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _case(cid: str, dep: str, cmd: str = "echo ok", tier: str = "smoke", heavy: bool = False) -> str:
    return _CASE.format(cid=cid, cmd=cmd, dep=dep, tier=tier, extra="    cost: heavy\n" if heavy else "")


def _repo(cases: str, files: tuple[str, ...]) -> tuple[Path, Path]:
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "sw"
    T._testset_with_cases(task, cases)
    for n in files:
        (repo / n).write_text("v1\n", encoding="utf-8")
    T._git(repo, "add", "-A")
    T._git(repo, "commit", "-q", "-m", "v1")
    return repo, task


def _ok(repo: Path, *args: str) -> str:
    rc, out, err = T._run(repo, *args)
    assert rc == 0, (args, rc, out, err)
    return out


def _fixed_pair() -> tuple[Path, Path]:
    """A and B share m.txt, both PASS at v1; m.txt is edited and A re-run on the dirty tree (pending record)."""
    repo, task = _repo(_case("A", "m.txt") + _case("B", "m.txt"), ("m.txt",))
    _ok(repo, "run", str(task), "A")
    _ok(repo, "run", str(task), "B")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    _ok(repo, "run", str(task), "A")
    return repo, task


def test_promote_plain_unchanged(clean_env):
    """Plain promote: a non-target affected case still refuses (exit 3, `to_run`), no drain/queue output."""
    repo, task = _fixed_pair()
    t = str(task)
    rc, out, err = T._run(repo, "promote", t, "--target", "A")
    assert rc == 3 and "to_run: B" in out, (rc, out, err)
    assert "promote refused; nothing written" in err, err
    assert "DEFERRED-REGRESSION" not in out, out
    _ok(repo, "run", t, "B")
    out = _ok(repo, "promote", t, "--target", "A")
    assert "PROMOTED " in out and "DEFERRED-REGRESSION" not in out, out


def test_promote_refuses_inflight_secondary(clean_env):
    """RT-R3: B is claimed by box lnl in an open round and not recorded; B is in to_run, so promote refuses naming B."""
    repo, task = _fixed_pair()
    t = str(task)

    def _open(state: dict) -> None:
        rnd = SS.new_round(state, "--tier smoke", "deadbeef", [("B", 1)])
        SS.set_claim(rnd, "B", "lnl", os.getpid(), None)

    SS.update(task, _open)
    rc, out, err = T._run(repo, "promote", t, "--target", "A")
    assert rc != 0 and "B" in out, (rc, out, err)


def test_promote_concurrent_finalize(clean_env):
    """RT-25: a promote and a concurrent run writer on one task lose no record."""
    repo, task = _repo(_case("A", "m.txt") + _case("C", "c.txt"), ("m.txt", "c.txt"))
    t = str(task)
    _ok(repo, "run", t, "A")  # committed record of A; C stays unrun for the concurrent writer below
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    _ok(repo, "run", t, "A")
    env = {**os.environ, "LAIATH_CAPTURE_BUDGET": "5"}
    for k in ("LAIATH_VALIDATION_BASE", "LAIATH_HEADLESS_GOAL", "LAIATH_GPU_EXEC", "LAIATH_GPU_BOX"):
        env.pop(k, None)
    procs = [subprocess.Popen([sys.executable, str(SCRIPTS / "validation_status.py"), *a], cwd=repo, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
             for a in (("promote", t, "--target", "A"), ("run", t, "C"))]
    outs = [p.communicate(timeout=120) for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outs
    ids = [json.loads(ln).get("case") for ln in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "A" in ids and "C" in ids, ids
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    assert '"A"' in json.dumps(status) and '"C"' in json.dumps(status), status.keys()
