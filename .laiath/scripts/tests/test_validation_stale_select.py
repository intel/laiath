# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`validation_status.py run --stale` names the committed-stale last-PASS cases it leaves out (plan C-STALE, R8).

Synthetic git repo under `tmp_path`; the fixture shape is copied from the k9 check of `_test_validation_status.py`
(`stale_skip committed_stale_edited`), not imported. Every spawned process is one bounded `validation_status.py` or
`git` call (no loops, no re-invocation).
"""
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parent.parent / "validation_status.py")

_CASE = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
    deps: ["{dep}"]
"""


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=True)


def _run(repo: Path, env_extra: dict, *args: str) -> tuple[int, str, str]:
    env = os.environ.copy()
    env.setdefault("LAIATH_CAPTURE_BUDGET", "5")
    for key in ("LAIATH_VALIDATION_BASE", "LAIATH_HEADLESS_GOAL", "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE",
                "LAIATH_GPU_PROBE", "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS",
                "LAIATH_GPU_RECOVER", "LAIATH_SUBTASKS_FILE"):
        env.pop(key, None)
    env.update(env_extra)
    proc = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True,
                          env=env, encoding="utf-8")
    return proc.returncode, proc.stdout, proc.stderr


def _commit(repo: Path, msg: str, *names: str) -> None:
    _git(repo, "add", *names)
    _git(repo, "commit", "-q", "-m", msg)


def test_stale_not_selected_named(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".laiath").mkdir(parents=True)
    for args in (("init", "-q"), ("config", "core.fsmonitor", "false"), ("config", "user.email", "t@e.com"),
                 ("config", "user.name", "t")):
        _git(repo, *args)
    task = repo / ".laiath" / "tasks" / "stale-task"
    task.mkdir(parents=True)
    (task / "validation-testset.yaml").write_text(
        "schema: validation-testset/v1\n"
        "task: t\n"
        "task_type: [MAINT]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        "deps: [\"nope-this-path-does-not-exist/**\"]\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        "cases:\n"
        + _CASE.format(cid="A", cmd="echo ok", dep="m.txt")
        + _CASE.format(cid="B", cmd="echo ok", dep="n.txt")
        + _CASE.format(cid="C", cmd="exit 1", dep="c.txt"),
        encoding="utf-8",
    )
    for n in ("m.txt", "n.txt", "c.txt"):
        (repo / n).write_text("v1\n", encoding="utf-8")
    _commit(repo, "v1", "-A")
    env: dict = {}
    t = str(task)
    for cid in ("A", "B"):
        rc, out, err = _run(repo, env, "run", t, cid)
        assert rc == 0, (cid, rc, out, err)
    rc, out, err = _run(repo, env, "run", t, "C")
    assert "C FAIL" in out, ("C must record a FAIL", rc, out, err)

    # B and C go stale in the committed view by a commit after their records; A gets a working-tree edit.
    (repo / "n.txt").write_text("v2\n", encoding="utf-8")
    (repo / "c.txt").write_text("v2\n", encoding="utf-8")
    _commit(repo, "n and c v2", "n.txt", "c.txt")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")

    rc, out, err = _run(repo, env, "run", t, "--stale")
    assert rc == 0 and "A tier0 local PASS" in out, ("selects A", rc, out, err)
    assert "STALE-NOT-SELECTED B reasons=" in out, ("names B", out)
    assert "STALE-NOT-SELECTED A" not in out and "STALE-NOT-SELECTED C" not in out, ("only B named", out)
    assert "B tier0" not in out, ("B is not selected (DA-9)", out)

    # With A fresh as well, nothing is selected and the closing line counts the stale case left out.
    _commit(repo, "m v2", "m.txt")
    rc, out, err = _run(repo, env, "run", t, "A")
    assert rc == 0 and "A PASS" in out, ("A re-run on the clean tree", rc, out, err)
    rc, out, err = _run(repo, env, "run", t, "--stale")
    assert rc == 0, (rc, out, err)
    assert "STALE-NOT-SELECTED B reasons=" in out, ("names B again", out)
    assert "no cases selected (nothing to run); 1 stale case(s) not selected" in out, ("closing line", out)
    assert "B tier0" not in out, ("B is not selected (DA-9)", out)
