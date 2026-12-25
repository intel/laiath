# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP3a (V04): per-box live job markers, RUN-ACTIVE per box, `wait` per box (RT-28, RT-30, RT-31, RT-34, RT-42).

Every spawned process is one bounded `validation_status.py` call (no loops, no re-invocation). The live job is the
test process itself (`os.getpid()` with its real `pid_start`), so no worker is started except the one detached run in
`test_per_box_marker_names`, which is a 1-case echo and ends by itself.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS))

import _test_validation_status as T  # noqa: E402
import gpu_target as GT  # noqa: E402
import sweep_state as SS  # noqa: E402
import validation_status as VS  # noqa: E402

_ENV_KEYS = ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_BOX", "LAIATH_GPU_SELECTOR", "LAIATH_GPU_BDF_PROBE",
             "ONEAPI_DEVICE_SELECTOR", "LAIATH_GPU_MACHINE")


@pytest.fixture
def clean_env(monkeypatch):
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _two_boxes(td: Path) -> None:
    assert GT.main(["set", str(td), "--exec", "python x/remote_test.py --box ops@b1 --workdir /w --",
                    "--sync", "S1"]) == 0
    assert GT.main(["set", str(td), "--name", "lnl", "--exec", "python x/remote_test.py --box ops@b2 --workdir /w --",
                    "--sync", "S2"]) == 0


def _fixture(cmd: str = "echo OK") -> tuple[Path, Path]:
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "bj-task"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="V1", cmd=cmd, evidence=""))
    _two_boxes(task)
    return repo, task


def _iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _live_job(task: Path, box: str | None, case: str = "V1") -> Path:
    """A live-looking job file for `box` (None = primary): the test process is the worker, with its real pid_start."""
    pid = os.getpid()
    (task / "runs").mkdir(exist_ok=True)
    (task / "runs" / "job-fake.log").write_text("fake job log\n", encoding="utf-8")
    path = task / SS.marker_names(box)["job"]
    path.write_text(json.dumps({
        "pid": pid, "pid_start": VS._proc_start(pid), "argv": ["run", str(task), case], "log": "runs/job-fake.log",
        "started_at": _iso(), "heartbeat_at": _iso(), "case": case, "child": None,
        "exit_code": None, "ended_at": None}), encoding="utf-8")
    return path


def _marker_files(task: Path) -> list[str]:
    return sorted(p.name for p in task.glob(".validation-*"))


def _box_env(box: str) -> dict:
    return {"LAIATH_GPU_BOX": box, "LAIATH_RUN_SAMPLER": "0"}


def test_per_box_marker_names(clean_env, tmp_path):
    """V04: a job started with LAIATH_GPU_BOX=lnl writes `.validation-job.lnl.json` and `.validation-running.lnl.json`;
    the primary names are untouched (a live primary job is present and does not block the lnl run)."""
    lsmark = tmp_path / "lsmark.py"
    out = tmp_path / "marks.txt"
    lsmark.write_text(
        "import sys, pathlib\n"
        "names = sorted(p.name for p in pathlib.Path(sys.argv[1]).glob('.validation-*'))\n"
        "pathlib.Path(sys.argv[2]).write_text('\\n'.join(names), encoding='utf-8')\n", encoding="utf-8")
    cmd = f"'{Path(sys.executable).as_posix()}' '{lsmark.as_posix()}' '__TASK__' '{out.as_posix()}'"
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "bj-task"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="V1", cmd=cmd.replace("__TASK__", task.as_posix()),
                                                             evidence=""))
    _two_boxes(task)
    primary = _live_job(task, None, case="CP")
    before = primary.read_text(encoding="utf-8")

    rc, o, e = T._run(repo, "run", str(task), "V1", "--detach", "--max", "90", env_extra=_box_env("lnl"))
    assert "RUN-ACTIVE" not in o, (o, e)
    assert "JOB-STARTED" in o, (rc, o, e)
    lnl_job = task / ".validation-job.lnl.json"
    assert lnl_job.is_file(), _marker_files(task)
    assert primary.read_text(encoding="utf-8") == before  # the primary job file is untouched
    assert not (task / ".validation-job.offset").exists()
    marks = out.read_text(encoding="utf-8").splitlines() if out.is_file() else []
    assert ".validation-running.lnl.json" in marks, (marks, o, e)
    assert ".validation-running.json" not in marks, marks


def test_run_active_per_box(clean_env):
    """V04 (RT-28, RT-31): RUN-ACTIVE per box; the primary text is byte-equal to today's format."""
    repo, task = _fixture()
    pid = os.getpid()
    _live_job(task, None)
    expected = (f"RUN-ACTIVE job pid={pid} case=V1 log={task / 'runs/job-fake.log'} - use: "
                f"validation_status.py wait {task}")
    rc, o, _ = T._run(repo, "run", str(task), "V1")
    assert rc == 6 and o.strip() == expected, (rc, o)
    rc, o, _ = T._run(repo, "run", str(task), "V1", "--detach", "--max", "0")
    assert rc == 6 and o.strip() == expected, (rc, o)
    # a live primary job does not block an lnl plain run
    rc, o, e = T._run(repo, "run", str(task), "V1", env_extra=_box_env("lnl"))
    assert "RUN-ACTIVE" not in o, (rc, o, e)

    (task / ".validation-job.json").unlink()
    _live_job(task, "lnl")
    expected_lnl = (f"RUN-ACTIVE box=lnl job pid={pid} case=V1 log={task / 'runs/job-fake.log'} - use: "
                    f"LAIATH_GPU_BOX=lnl validation_status.py wait {task}")
    rc, o, _ = T._run(repo, "run", str(task), "V1", env_extra=_box_env("lnl"))
    assert rc == 6 and o.strip() == expected_lnl, (rc, o)
    rc, o, _ = T._run(repo, "run", str(task), "V1", "--detach", "--max", "0", env_extra=_box_env("lnl"))
    assert rc == 6 and o.strip() == expected_lnl, (rc, o)
    # probe reads shared state: refused beside a live job of any box, here the lnl job seen from the primary
    rc, o, _ = T._run(repo, "probe", str(task))
    assert rc == 6 and "RUN-ACTIVE box=lnl job pid=" in o, (rc, o)


def test_wait_per_box(clean_env):
    """V04 (RT-30, RT-42): `wait` reads its own box's job; another box's live job is exit 11; none is exit 10."""
    repo, task = _fixture()
    _live_job(task, None, case="CP")
    rc, o, _ = T._run(repo, "wait", str(task), "--max", "1", env_extra={"LAIATH_GPU_BOX": "lnl"})
    assert rc == 11 and "OTHER-BOX-LIVE primary" in o and "WAIT-NONE" not in o, (rc, o)

    _live_job(task, "lnl", case="CL")
    rc, o, _ = T._run(repo, "wait", str(task), "--max", "1", env_extra={"LAIATH_GPU_BOX": "lnl"})
    assert rc == 9 and "case=CL" in o and "case=CP" not in o, (rc, o)  # WAIT-RUNNING of the lnl job only
    rc, o, _ = T._run(repo, "wait", str(task), "--max", "1")
    assert rc == 9 and "case=CP" in o and "case=CL" not in o, (rc, o)

    (task / ".validation-job.json").unlink()
    rc, o, _ = T._run(repo, "wait", str(task), "--max", "1")
    assert rc == 11 and "OTHER-BOX-LIVE lnl" in o, (rc, o)

    (task / ".validation-job.lnl.json").unlink()
    rc, o, _ = T._run(repo, "wait", str(task), "--max", "1")
    assert rc == 10 and "WAIT-NONE" in o, (rc, o)


def test_unknown_box_refused(clean_env):
    """V04 (RT-34): an unknown (and unstripped) box is refused with BOX-UNKNOWN, exit 2, and no marker is written."""
    repo, task = _fixture()
    before = _marker_files(task)
    for args in (("wait", str(task), "--max", "1"), ("run", str(task), "V1")):
        rc, o, e = T._run(repo, *args, env_extra={"LAIATH_GPU_BOX": " nosuch "})
        assert rc == 2 and "BOX-UNKNOWN" in (o + e), (args, rc, o, e)
    assert _marker_files(task) == before == []


# ---- WP6b1: RA per box (`ra --box`, box-bound RA env, RA write lock, box-aware RA readers) ----

import argparse  # noqa: E402

_RA_WRAP = "python x/remote_test.py --box ops@{b} --workdir /w --"
_RA_GPU = {"machine": "gpu", "cmd": "true", "expect": "OK", "timeout_s": 30}
_RA_LOCAL = {"machine": "local", "cmd": "true", "expect": "OK", "timeout_s": 30}


def _ra_task(repo: Path, with_primary: bool = True) -> Path:
    task = repo / ".laiath" / "tasks" / "ra-task"
    task.mkdir(parents=True)
    rows = [{"id": rid, "class": "environment", "claim": "claim file.py:1", "why": "why text",
             "consequence": "consequence text", "check": chk}
            for rid, chk in (("RA-1", _RA_GPU), ("RA-2", _RA_LOCAL))]
    (task / "plan.md").write_text("# Plan\n\n## 5. Runtime assumptions\n\nintro\n\n```yaml\n"
                                  + json.dumps({"ra": rows}) + "\n```\n\n## 6. Design\n\nlater\n", encoding="utf-8")
    if with_primary:
        _two_boxes(task)
    else:  # a registry with a secondary box only (no primary recorded)
        (task / "gpu-target.json").write_text(json.dumps({"schema": GT.SCHEMA, "boxes": {
            "lnl": {"LAIATH_GPU_EXEC": _RA_WRAP.format(b="b2")}}}), encoding="utf-8")
    return task


def _ra_setup(monkeypatch, with_primary: bool = True):
    repo = T._init_repo()
    task = _ra_task(repo, with_primary)
    monkeypatch.setattr(VS, "get_repo_root", lambda: repo)
    monkeypatch.setenv("LAIATH_GPU_NO_SHIP", "0")  # `_gpu_no_ship_env` may set it: restored at teardown
    calls: list = []

    def fake_prepare(chk, task_dir, repo_root, head, lines, sync=True, ctx=None):
        def run(c):
            calls.append((chk["machine"], os.environ.get("LAIATH_GPU_EXEC"), os.environ.get("LAIATH_GPU_SELECTOR")))
            return 0, "OK"
        return run, "", head

    monkeypatch.setattr(VS, "_ra_prepare", fake_prepare)
    return repo, task, calls


def _ra_args(task: Path, box: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(command="ra", task_dir=str(task), id=None, box=box, detach=False, max=None)


def _ra_doc(task: Path) -> dict:
    return json.loads((task / "ra-results.json").read_text(encoding="utf-8"))


def _gpu_env_snapshot() -> dict:
    return {k: os.environ.get(k) for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_SELECTOR", "LAIATH_GPU_BOX")}


def test_ra_box_binds_env_and_writes_only_by_box(clean_env, capsys):
    """U1 S1: env set to the primary; `ra --box lnl` runs on box lnl's wrapper, writes only by_box[lnl key]."""
    repo, task, calls = _ra_setup(clean_env)
    prim = GT.boxes(task)[GT.PRIMARY]
    lnl = GT.boxes(task)["lnl"]
    clean_env.setenv("LAIATH_GPU_EXEC", prim["LAIATH_GPU_EXEC"])
    clean_env.setenv("LAIATH_GPU_SYNC", "S1")
    before = _gpu_env_snapshot()
    assert VS.cmd_ra(_ra_args(task, "lnl")) == 0
    out = capsys.readouterr().out
    assert calls == [("gpu", lnl["LAIATH_GPU_EXEC"], None)], calls
    assert "RA RA-2 skipped box=lnl non-gpu" in out, out
    doc = _ra_doc(task)
    assert doc["results"] == {}, doc
    assert list(doc["by_box"]) == [GT.box_key(lnl["LAIATH_GPU_EXEC"], None)] == ["ops@b2"], doc
    assert doc["by_box"]["ops@b2"]["RA-1"]["box_key"] == "ops@b2"
    assert _gpu_env_snapshot() == before

    # run_ra_for_box: same binding; a second call runs only ids missing from by_box (none)
    calls.clear()
    assert VS.run_ra_for_box(task, "lnl") == {"ok": 1, "total": 1}
    assert calls == []
    assert VS.run_ra_for_box(task, "lnl", ids=["RA-1"]) == {"ok": 1, "total": 1}
    assert calls == [("gpu", lnl["LAIATH_GPU_EXEC"], None)]
    assert _gpu_env_snapshot() == before


def test_ra_scoped_env_restored_on_exception_and_unknown_box(clean_env):
    repo, task, calls = _ra_setup(clean_env)
    clean_env.setenv("LAIATH_GPU_EXEC", "whatever")
    before = _gpu_env_snapshot()
    with pytest.raises(RuntimeError):
        with VS._scoped_box_env(task, "lnl"):
            assert os.environ["LAIATH_GPU_BOX"] == "lnl" and os.environ["LAIATH_GPU_EXEC"] != "whatever"
            raise RuntimeError("boom")
    assert _gpu_env_snapshot() == before
    with pytest.raises(ValueError, match="BOX-UNKNOWN"):
        VS.run_ra_for_box(task, "nosuch")
    assert calls == [] and _gpu_env_snapshot() == before
    assert VS._ra_box_key_for(task, "nosuch") == ""
    assert VS._ra_box_key_for(task, "lnl") == "ops@b2"


def test_ra_commit_rereads_inside_lock(clean_env):
    """U1: two saves from stale in-memory copies keep both rows (re-read under `.ra-results.lock`)."""
    repo, task, _ = _ra_setup(clean_env)
    VS._ra_commit(task, "RA-1", {"outcome": "ok", "key": "k1"}, "ops@b1", True, {}, {})
    VS._ra_commit(task, "RA-3", {"outcome": "ok", "key": "k3"}, "ops@b2", True, {}, {})
    doc = _ra_doc(task)
    assert set(doc["results"]) == {"RA-1", "RA-3"}, doc
    assert doc["by_box"]["ops@b1"]["RA-1"] and doc["by_box"]["ops@b2"]["RA-3"], doc
    assert (task / ".ra-results.lock").is_file()


def _ra_write(task: Path, results: dict, by_box: dict | None = None) -> None:
    (task / "ra-results.json").write_text(json.dumps({"schema": VS.RA_SCHEMA, "results": results,
                                                       "by_box": by_box or {}}), encoding="utf-8")


def _rec(chk: dict, box_key: str | None, outcome: str = "ok") -> dict:
    rec = {"outcome": outcome, "key": VS._ra_key(chk), "machine": chk["machine"], "commit": "abc", "ts": "t", "log": "l"}
    if box_key is not None:
        rec["box_key"] = box_key
    return rec


def test_ra_unmet_box_halves_and_reader_rows(clean_env):
    """U1: `_ra_unmet` box/no-box halves and the RT-28 reader rows."""
    repo, task, _ = _ra_setup(clean_env)
    # box lnl: gpu ok only in `results` with lnl's box_key -> ok
    _ra_write(task, {"RA-1": _rec(_RA_GPU, "ops@b2")})
    assert VS._ra_unmet(task, ["RA-1"], box="lnl") == []
    # non-gpu ok in `results` -> ok for the box (box-independent)
    _ra_write(task, {"RA-2": _rec(_RA_LOCAL, None)})
    assert VS._ra_unmet(task, ["RA-2"], box="lnl") == []
    # gpu ok only in by_box[primary] -> unrun for lnl
    _ra_write(task, {}, {"ops@b1": {"RA-1": _rec(_RA_GPU, "ops@b1")}})
    assert VS._ra_unmet(task, ["RA-1"], box="lnl") == ["RA-1:unrun"]
    assert VS._ra_unmet(task, ["RA-1"]) == ["RA-1:unrun"]
    # no-box half unchanged: a primary-keyed record in `results` is ok with box=None, unrun for lnl
    _ra_write(task, {"RA-1": _rec(_RA_GPU, "ops@b1")})
    assert VS._ra_unmet(task, ["RA-1"]) == []
    assert VS._ra_unmet(task, ["RA-1"], box="lnl") == ["RA-1:unrun"]
    # box=primary reads like no box
    assert VS._ra_unmet(task, ["RA-1"], box="primary") == []
    # legacy record (no box_key), no primary registered -> ok for the box
    task2 = _ra_task(T._init_repo(), with_primary=False)
    _ra_write(task2, {"RA-1": _rec(_RA_GPU, None)})
    assert VS._ra_unmet(task2, ["RA-1"], box="lnl") == []


def test_ra_box_plain_run_refused_per_box(clean_env, capsys):
    """U1: `ra --box lnl` beside a live primary job runs; beside a live lnl job -> RUN-ACTIVE naming lnl;
    plain `ra` text unchanged; S2: run_ra_for_box ignores its own box's live job."""
    repo, task, calls = _ra_setup(clean_env)
    capsys.readouterr()  # drop the GPU-TARGET lines `gpu_target set` printed while building the fixture
    _live_job(task, None)
    assert VS._plain_run_refused(_ra_args(task, "lnl")) is None
    rc = VS._plain_run_refused(_ra_args(task))
    out = capsys.readouterr().out
    assert rc == 6 and out.startswith(f"RUN-ACTIVE job pid={os.getpid()} case=") and "box=" not in out, out
    (task / ".validation-job.json").unlink()
    _live_job(task, "lnl")
    rc = VS._plain_run_refused(_ra_args(task, "lnl"))
    out = capsys.readouterr().out
    assert rc == 6 and f"RUN-ACTIVE box=lnl job pid={os.getpid()}" in out, out
    assert VS.run_ra_for_box(task, "lnl") == {"ok": 1, "total": 1}  # S2
    assert len(calls) == 1


# ---- WP6b2a: sweep join entry (busy check, sync + ready locks, preflight before round entry, `joined`, leave) ----

import contextlib  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import box_join as BJ  # noqa: E402

_SHA = "a" * 40


@pytest.fixture
def env_guard():
    snap = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(snap)


def _jtask(root: Path, extra: dict | None = None) -> Path:
    """Registry: primary (host b1) + box lnl (host b2) + the extra name -> host entries."""
    task = root
    task.mkdir(parents=True, exist_ok=True)
    boxes = {"lnl": {"LAIATH_GPU_EXEC": _RA_WRAP.format(b="b2"), "LAIATH_GPU_SYNC": "S2"}}
    for name, host in (extra or {}).items():
        boxes[name] = {"LAIATH_GPU_EXEC": _RA_WRAP.format(b=host), "LAIATH_GPU_SYNC": "S"}
    doc = {"schema": GT.SCHEMA, "boxes": boxes,
           "env": {"LAIATH_GPU_EXEC": _RA_WRAP.format(b="b1"), "LAIATH_GPU_SYNC": "S1"}}
    (task / "gpu-target.json").write_text(json.dumps(doc), encoding="utf-8")
    return task


def _fake_pf(monkeypatch, calls: list, ok: bool = True):
    def pf(task_dir, box, commit, *, run_ra=None):
        calls.append(("preflight", box, commit))
        if not ok:
            return {"ok": False, "step": "sync", "reason": "sync-failed", "checks": {}}
        return {"ok": True, "step": "-", "reason": "", "checks": {"ra": {"ok": 1, "n": 1}}}

    monkeypatch.setattr(BJ, "preflight", pf)
    monkeypatch.setattr(VS, "_scoped_box_env", lambda td, b: contextlib.nullcontext())


def _sjob(task: Path, box: str | None, pid: int) -> None:
    (task / SS.marker_names(box)["job"]).write_text(json.dumps(
        {"pid": pid, "heartbeat_at": _iso(), "exit_code": None, "case": "X"}), encoding="utf-8")


def test_join_gate_busy_matrix(tmp_path, monkeypatch, env_guard):
    """RT-21: the runner's own job file is skipped, another pid's refuses; the slug differs from the raw name."""
    task = _jtask(tmp_path / "a", {"a.b": "b3"})
    calls: list = []
    _fake_pf(monkeypatch, calls)
    _sjob(task, "lnl", os.getpid())
    v, line, _ra = VS._box_join_gate(task, "lnl", _SHA, os.getpid())
    assert v == "ok" and line == "", (v, line)
    assert BJ.ready_at(task, "lnl", _SHA)
    # the CLI has no own job: the same job file refuses (new HEAD so the ready record does not short-cut)
    v, line, _ra = VS._box_join_gate(task, "lnl", "c" * 40, None)
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=lnl step=host reason=busy")
    other = _jtask(tmp_path / "o", {"a.b": "b3"})
    n_before = len(calls)
    _sjob(other, "lnl", os.getpid() + 1)  # a job file of another pid
    v, line, _ra = VS._box_join_gate(other, "lnl", _SHA, os.getpid())
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=lnl step=host reason=busy") and len(calls) == n_before
    _sjob(other, "a.b", os.getpid() + 1)  # file slug a_b, raw name a.b
    v, line, _ra = VS._box_join_gate(other, "a.b", _SHA, os.getpid())
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=a.b step=host reason=busy")
    (other / SS.marker_names("a.b")["job"]).unlink()
    monkeypatch.setattr(VS, "_kult_box_busy", lambda td, b: "RUN-ACTIVE", raising=False)
    v, line, _ra = VS._box_join_gate(other, "a.b", _SHA, os.getpid())
    assert v == "refuse" and "reason=busy" in line


def test_join_gate_same_card(tmp_path, monkeypatch, env_guard):
    """RT-33: a key equal to the primary key or to a live box key -> same-card; an idle registered box key joins."""
    calls: list = []
    _fake_pf(monkeypatch, calls)
    task = _jtask(tmp_path / "a", {"b3": "b1"})  # b3 shares the primary host b1 (no selector)
    v, line, _ra = VS._box_join_gate(task, "b3", _SHA, os.getpid())
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=b3 step=host reason=same-card") and not calls
    t2 = _jtask(tmp_path / "b", {"b3": "b9", "b5": "b9"})
    _sjob(t2, "b3", os.getpid() + 1)  # b3 is live and shares b5's key
    v, line, _ra = VS._box_join_gate(t2, "b5", _SHA, os.getpid())
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=b5 step=host reason=same-card") and not calls
    (t2 / SS.marker_names("b3")["job"]).unlink()  # b3 idle: its key no longer blocks b5
    v, line, _ra = VS._box_join_gate(t2, "b5", _SHA, os.getpid())
    assert v == "ok", line


def test_join_gate_wrapper_card_pin(tmp_path, monkeypatch, env_guard):
    """HG-007: a box on the primary host whose wrapper pins another card (`-- env ZE_AFFINITY_MASK=0`) joins; the
    same pin on a second live box is still same-card."""
    calls: list = []
    _fake_pf(monkeypatch, calls)
    task = _jtask(tmp_path / "a")
    doc = json.loads((task / "gpu-target.json").read_text(encoding="utf-8"))
    pin = _RA_WRAP.format(b="b1") + " env ZE_AFFINITY_MASK=0"
    doc["boxes"]["g0"] = {"LAIATH_GPU_EXEC": pin, "LAIATH_GPU_SYNC": "S"}
    doc["boxes"]["g0b"] = {"LAIATH_GPU_EXEC": pin, "LAIATH_GPU_SYNC": "S"}
    (task / "gpu-target.json").write_text(json.dumps(doc), encoding="utf-8")
    v, line, _ra = VS._box_join_gate(task, "g0", _SHA, os.getpid())
    assert v == "ok" and line == "", (v, line)
    _sjob(task, "g0", os.getpid() + 1)  # g0 live: g0b pins the same card
    v, line, _ra = VS._box_join_gate(task, "g0b", _SHA, os.getpid())
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=g0b step=host reason=same-card"), (v, line)


def test_join_gate_ready_lock_timeout(tmp_path, monkeypatch, env_guard):
    """RT-36: the task-wide ready lock held past the cap -> reason=busy, write_ready not called, no ready entry."""
    task = _jtask(tmp_path / "a")
    calls: list = []
    _fake_pf(monkeypatch, calls)
    wr: list = []
    monkeypatch.setattr(BJ, "write_ready", lambda *a, **k: wr.append(a))
    monkeypatch.setattr(VS, "_SWEEP_LOCK_CAP_S", 0.0)
    holder_ready = threading.Event()
    release = threading.Event()

    def hold():  # a fake holder (own fd) keeps the ready lock
        with VS._task_file_lock(task / ".box-ready.lock", 5):
            holder_ready.set()
            release.wait(10)

    th = threading.Thread(target=hold)
    th.start()
    assert holder_ready.wait(5)
    try:
        v, line, _ra = VS._box_join_gate(task, "lnl", _SHA, os.getpid())
    finally:
        release.set()
        th.join()
    assert (v, line) == ("refuse", "BOX-JOIN-FAIL box=lnl step=host reason=busy"), (v, line)
    assert not wr and calls == [("preflight", "lnl", _SHA)]
    assert not BJ.ready_at(task, "lnl", _SHA)


def test_join_gate_ready_reread_and_failure(tmp_path, monkeypatch, env_guard):
    """S3: ready_at miss -> preflight once; a second call at the same HEAD skips it; failure writes nothing."""
    task = _jtask(tmp_path / "a")
    calls: list = []
    _fake_pf(monkeypatch, calls, ok=False)
    v, line, _ra = VS._box_join_gate(task, "lnl", _SHA, os.getpid())
    assert (v, line) == ("fail", "BOX-JOIN-FAIL box=lnl step=sync reason=sync-failed")
    assert not BJ.ready_at(task, "lnl", _SHA)
    _fake_pf(monkeypatch, calls, ok=True)
    calls.clear()
    assert VS._box_join_gate(task, "lnl", _SHA, os.getpid())[0] == "ok"
    assert VS._box_join_gate(task, "lnl", _SHA, os.getpid())[0] == "ok"
    assert calls == [("preflight", "lnl", _SHA)]
    assert VS._box_join_gate(task, "lnl", "b" * 40, os.getpid())[0] == "ok"  # a new HEAD preflights again
    assert len(calls) == 2


def test_join_gate_b2_two_threads_both_ready(tmp_path, monkeypatch, env_guard):
    """RT-30 / C7: two boxes write_ready concurrently via the caller; both keys survive, os.environ untouched."""
    task = _jtask(tmp_path / "a", {"b3": "b3"})
    calls: list = []
    _fake_pf(monkeypatch, calls)
    real_read = BJ._read

    def slow_read(td):
        out = real_read(td)
        time.sleep(0.05)
        return out

    monkeypatch.setattr(BJ, "_read", slow_read)
    snap = dict(os.environ)
    res: dict = {}
    ths = [threading.Thread(target=lambda b=b: res.__setitem__(b, VS._box_join_gate(task, b, _SHA, None)))
           for b in ("lnl", "b3")]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert {b: r[0] for b, r in res.items()} == {"lnl": "ok", "b3": "ok"}, res
    monkeypatch.setattr(BJ, "_read", real_read)
    doc = BJ._read(task)
    assert BJ._key(task, "lnl") in doc and BJ._key(task, "b3") in doc, doc
    assert dict(os.environ) == snap


def _sweep_task(repo: Path) -> Path:
    task = repo / ".laiath" / "tasks" / "sw-task"
    # a `machine: gpu` case: a secondary never claims a `machine: local` case (sweep_state.next_claim `takeable`)
    gpu_ev = "    machine: gpu\n    probe: skip\n    probe_reason: fixture has no box probe"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="V1", cmd="echo OK", evidence=gpu_ev))
    _two_boxes(task)
    return task


def _sweep(monkeypatch, repo: Path, task: Path, box: str | None, head: str | None = None) -> int:
    monkeypatch.setattr(VS, "get_repo_root", lambda: repo)
    monkeypatch.setattr(VS, "cmd_run", lambda ns: 5)  # no case body: only the entry is under test
    if box is None:
        monkeypatch.delenv("LAIATH_GPU_BOX", raising=False)
    else:
        monkeypatch.setenv("LAIATH_GPU_BOX", box)
    if head is not None:
        monkeypatch.setattr(VS, "_live_head", lambda r: head)
    return VS.main(["run", str(task), "--tier", "smoke"])


def test_sweep_join_stamps_joined_once(monkeypatch, env_guard, capsys):
    """S3: a secondary preflights before the round, `joined` is written once, a second sweep at the same HEAD skips it."""
    repo = T._init_repo()
    task = _sweep_task(repo)
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()
    calls: list = []
    _fake_pf(monkeypatch, calls)
    _sweep(monkeypatch, repo, task, "lnl")
    out = capsys.readouterr().out
    assert f"BOX-JOIN r1 box=lnl commit={head[:12]} pending=" in out, out
    rnd = SS.load(task)["rounds"][0]
    joined = list(rnd["joined"].values())
    assert len(joined) == 1 and joined[0]["name"] == "lnl" and joined[0]["commit"] == head
    assert calls == [("preflight", "lnl", head)]
    SS.update(task, lambda s: SS.close_round(s["rounds"][0], "complete"))
    _sweep(monkeypatch, repo, task, "lnl")
    assert calls == [("preflight", "lnl", head)]  # the ready_at re-read skipped the second preflight


def test_sweep_join_preflight_failure_no_claim(monkeypatch, env_guard, capsys):
    repo = T._init_repo()
    task = _sweep_task(repo)
    _fake_pf(monkeypatch, [], ok=False)
    assert _sweep(monkeypatch, repo, task, "lnl") == 5
    assert "BOX-JOIN-FAIL box=lnl step=sync reason=sync-failed" in capsys.readouterr().out
    assert SS.load(task)["rounds"] == []


def test_sweep_join_head_moved_and_stopped(monkeypatch, env_guard, capsys):
    repo = T._init_repo()
    task = _sweep_task(repo)
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()
    _fake_pf(monkeypatch, [])
    SS.update(task, lambda s: SS.new_round(s, "--tier tier0", "f" * 40, [("V1", 1)]))
    assert _sweep(monkeypatch, repo, task, "lnl", head=head) == 5  # the open round is at another head
    assert "BOX-JOIN-FAIL box=lnl step=stamp reason=head-moved" in capsys.readouterr().out
    rnd = SS.load(task)["rounds"][0]
    assert rnd.get("joined", {}) == {} and rnd["cases"][0]["claim"] is None
    # a stopped round at this HEAD is never joined
    SS.update(task, lambda s: SS.close_round(s["rounds"][0], "stopped", stopped_by={"case": "V1", "box": "primary"}))
    SS.update(task, lambda s: s["rounds"][0].update(head=head))
    rc = _sweep(monkeypatch, repo, task, "lnl", head=head)
    assert rc == 6 and "ROUND-STOPPED" in capsys.readouterr().out
    assert SS.load(task)["rounds"][0].get("joined", {}) == {}


def test_sweep_leave_on_unregistered(monkeypatch, env_guard, capsys):
    repo = T._init_repo()
    task = _sweep_task(repo)
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()
    _fake_pf(monkeypatch, [])
    real_boxes = GT.boxes

    def boxes(td):
        out = dict(real_boxes(td))
        rounds = SS.load(td)["rounds"]
        if rounds and rounds[0].get("joined"):  # registered through the entry, gone at the first claim
            out.pop("lnl", None)
        return out

    monkeypatch.setattr(GT, "boxes", boxes)
    rc = _sweep(monkeypatch, repo, task, "lnl", head=head)
    assert "BOX-LEAVE r1 box=lnl reason=unregistered" in capsys.readouterr().out
    assert rc == 5


def test_primary_sweep_prints_no_join_lines(monkeypatch, env_guard, capsys):
    """S0: a primary sweep never runs the gate, never prints BOX-JOIN / BOX-LEAVE, never writes `joined` content."""
    repo = T._init_repo()
    task = _sweep_task(repo)
    monkeypatch.setattr(VS, "_box_join_gate", lambda *a: pytest.fail("gate ran for the primary"))
    _sweep(monkeypatch, repo, task, None)
    out = capsys.readouterr().out
    assert "BOX-JOIN" not in out and "BOX-LEAVE" not in out
    assert all(r.get("joined", {}) == {} for r in SS.load(task)["rounds"])
    assert not (task / BJ.READY_FILE).exists()


# ---- WP6b2b: claim filter by box RA results and box-fault claim release ----

def test_box_fault_predicate():
    for r in ("target-down", "infra-interrupted", "stamp-changed", "remote-stale", "no-gpu", "no-gpu-exec",
              "machine-error:network", "machine-error"):
        assert VS._box_fault("INCONCLUSIVE", r), r
    for r in ("timeout-no-stuck-evidence:x", "gpu-skipped", "no-positive-evidence", "", None):
        assert not VS._box_fault("INCONCLUSIVE", r), r
    assert not VS._box_fault("FAIL", "target-down") and not VS._box_fault("PASS", None)


def test_sweep_claimable_ra_filter_by_box(monkeypatch):
    """S4: a secondary is claimable only for a case whose RA rows are ok for its own box."""
    repo, task, _ = _ra_setup(monkeypatch)
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="V1", cmd="echo OK", evidence=""))
    ts = VS._load_testset(task)
    case = ts["cases"][0]
    case["ra"] = ["RA-1"]
    monkeypatch.setattr(VS, "_load_testset", lambda td: ts)
    monkeypatch.setattr(VS, "_case_ra_ids", lambda c: list(c.get("ra") or []))
    seen: list = []
    real = VS._ra_unmet

    def spy(td, ids, box=None):
        out = real(td, ids, box=box)
        seen.append((box, out))
        return out

    monkeypatch.setattr(VS, "_ra_unmet", spy)
    boxmap = {"primary": {}, "lnl": {"LAIATH_GPU_EXEC": "x"}}
    state = SS.load(task)
    SS.new_round(state, "--tier smoke", "h", [("V1", 0)])
    # `_id is None` short-circuits the filter; force an identity so the RA filter is reached
    monkeypatch.setattr(VS, "_box_identity", lambda *a, **k: {"x": 1})
    monkeypatch.setattr(VS, "_box_allowed", lambda *a, **k: True)
    _ra_write(task, {}, {})
    assert VS._sweep_claimable(task, state, boxmap)["lnl"] is False
    _ra_write(task, {"RA-1": _rec(_RA_GPU, "ops@b2")})
    assert VS._sweep_claimable(task, state, boxmap)["lnl"] is True
    assert any(b == "lnl" for b, _ in seen)


def _fault_sweep(monkeypatch, capsys, outcome, reason, rc, *, mid=None):
    repo = T._init_repo()
    task = _sweep_task(repo)
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()
    _fake_pf(monkeypatch, [])
    monkeypatch.setattr(VS, "get_repo_root", lambda: repo)
    monkeypatch.setattr(VS, "_live_head", lambda r: head)
    monkeypatch.setenv("LAIATH_GPU_BOX", "lnl")

    def fake(ns):
        if mid:
            mid(task)
        if outcome is None:
            ns._ra_blocked = True
            return rc
        ns.last_result = {"outcome": outcome, "exit_code": 1, "duration_s": 1.0, "artifact": "L.log",
                          "gate_ready": False, "pending": False, "inconclusive_reason": reason}
        return rc

    monkeypatch.setattr(VS, "cmd_run", fake)
    rc_ = VS.main(["run", str(task), "--tier", "smoke"])
    return task, rc_, capsys.readouterr().out


@pytest.mark.parametrize("outcome,reason,rc,exit_", [
    ("INCONCLUSIVE", "target-down", 8, 8),
    ("INCONCLUSIVE", "infra-interrupted", 0, 5),
    ("INCONCLUSIVE", "machine-error:network", 0, 5),
    ("INCONCLUSIVE", "stamp-changed", 0, 5),
    ("INCONCLUSIVE", "remote-stale", 0, 5),
    ("INCONCLUSIVE", "no-gpu", 0, 5),
    ("INCONCLUSIVE", "no-gpu-exec", 0, 5),
    (None, None, 5, 5),  # BLOCKED ra, res None
])
def test_secondary_box_fault_releases_claim(monkeypatch, env_guard, capsys, outcome, reason, rc, exit_):
    """S5/S5b: a box fault hands the case back, keeps the round open and prints the leave and NEXT lines."""
    task, got, out = _fault_sweep(monkeypatch, capsys, outcome, reason, rc)
    rnd = SS.load(task)["rounds"][0]
    assert rnd["cases"][0]["claim"] is None and rnd["state"] == "open", rnd
    assert "BOX-LEAVE r1 box=lnl reason=box-fault case=V1" in out, out
    assert "NEXT: python .laiath/scripts/validation_status.py run " in out and "--detach" in out
    assert "TIER-GATED" not in out and "ROUND-STOPPED" not in out
    assert got == exit_, (got, out)


def test_secondary_case_fault_finishes_red(monkeypatch, env_guard, capsys):
    task, got, out = _fault_sweep(monkeypatch, capsys, "INCONCLUSIVE", "timeout-no-stuck-evidence:x", 0)
    rnd = SS.load(task)["rounds"][0]
    assert rnd["cases"][0]["claim"]["state"] == "done" and "BOX-LEAVE" not in out, (rnd, out)
    assert rnd["state"] == "closed" and rnd.get("closed_reason") == "stopped"


def test_secondary_claim_retaken_is_not_touched(monkeypatch, env_guard, capsys):
    """S5c: a claim now owned by another box/pid is neither released nor finished by this box."""
    def retake(task):
        # a live pid that is not this process (`_alive` excludes os.getpid()): the parent of the test process
        SS.update(task, lambda s: SS.set_claim(s["rounds"][0], "V1", "box3", os.getppid(), None))

    task, got, out = _fault_sweep(monkeypatch, capsys, "INCONCLUSIVE", "target-down", 0, mid=retake)
    cl = SS.load(task)["rounds"][0]["cases"][0]["claim"]
    assert cl["box"] == "box3" and cl["state"] == "running", cl
    task2, _g, _o = _fault_sweep(monkeypatch, capsys, "PASS", None, 0, mid=retake)
    cl = SS.load(task2)["rounds"][0]["cases"][0]["claim"]
    assert cl["box"] == "box3" and cl["state"] == "running", cl


# ---- FIX4: S5 variants through the REAL `_finalize_run` in a two-case shared round ----

def _shared_round_sweep(monkeypatch, capsys, variant, *, secondary=True):
    """Sweep V1 (tier0) + V2 (tier1) as secondary `lnl` (or as the primary). The fake `cmd_run` calls the real
    `VS._finalize_run`, so the `_feed` claim finish/skip runs. Returns (task, exit, out, finish_log, probes)."""
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "sw-task"
    gpu_ev = "    machine: gpu\n    probe: skip\n    probe_reason: fixture has no box probe"
    v1 = T._CASE_WITH_CMD_TMPL.format(cid="V1", cmd="echo OK", evidence=gpu_ev)
    v2 = T._CASE_WITH_CMD_TMPL.format(cid="V2", cmd="echo OK", evidence=gpu_ev).replace("tier: smoke", "tier: tier1")
    T._testset_with_cases(task, v1 + v2)
    _two_boxes(task)
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()
    _fake_pf(monkeypatch, [])
    monkeypatch.setattr(VS, "get_repo_root", lambda: repo)
    monkeypatch.setattr(VS, "_live_head", lambda r: head)
    if secondary:
        monkeypatch.setenv("LAIATH_GPU_BOX", "lnl")
    else:
        monkeypatch.delenv("LAIATH_GPU_BOX", raising=False)

    finish_log: list = []
    real_finish = SS.finish_claim

    def spy(rnd, case_id, outcome, log, owner=None):
        before = (SS._case(rnd, case_id).get("claim") or {}).get("state")
        ok = real_finish(rnd, case_id, outcome, log, owner=owner)
        after = (SS._case(rnd, case_id).get("claim") or {}).get("state")
        finish_log.append({"case": case_id, "owner": owner, "before": before, "after": after})
        return ok

    monkeypatch.setattr(SS, "finish_claim", spy)
    probes: list = []
    alive = lambda pid, start: pid == os.getpid()  # noqa: E731 - box3 is another process that sees lnl's live pid

    def probe():
        def fn(state):
            rnd = state["rounds"][0]
            cid, verdict = SS.next_claim(rnd, "box3", SS.role("box3"), lambda c: True, set(), {}, alive)
            if cid and verdict in ("claim", "released", "tier-gated"):
                SS.set_claim(rnd, cid, "box3", os.getpid(), None)
            return cid, verdict
        probes.append(SS.update(task, fn))

    def fin(ns, case, outcome, reason):
        art = task / f"{ns.case_id}.log"
        art.write_text(f"{outcome}\n", encoding="utf-8")
        return VS._finalize_run(ns, task, case, {"commit": head, "pending_reason": []}, outcome,
                                0 if outcome == "PASS" else 1, 1.0, str(art), "gpu",
                                inconclusive_reason=reason, box={"t": 1})

    def fake(ns):
        case = {c["id"]: c for c in VS._load_testset(task)["cases"]}[ns.case_id]
        if ns.case_id == "V2" or variant in (None, "pass"):
            assert fin(ns, case, "PASS", None) == 0
            return 0
        if variant == "abort":
            fin(ns, case, "INCONCLUSIVE", "target-down")
            probe()
            print(VS._infra_abort_line(task))  # models the real cmd_run output
            return 8
        if variant == "recover-rerun":
            fin(ns, case, "INCONCLUSIVE", "target-down")
            probe()
            assert fin(ns, case, "PASS", None) == 0  # same ns: same _claim_round / _claim_box, as the real re-run
            return 0
        assert variant == "infra-interrupted", variant
        fin(ns, case, "INCONCLUSIVE", "infra-interrupted")
        return 0

    monkeypatch.setattr(VS, "cmd_run", fake)
    rc = VS.main(["run", str(task), "--tier", "all"])
    return task, rc, capsys.readouterr().out, finish_log, probes


def _claims(task):
    rnd = SS.load(task)["rounds"][0]
    return rnd, {c["id"]: c.get("claim") for c in rnd["cases"]}


@pytest.mark.parametrize("variant", ["abort", "recover-rerun", "infra-interrupted"])
def test_secondary_finalize_run_fault_variants(monkeypatch, env_guard, capsys, variant):
    """S5/S5d through the real `_finalize_run`: a box fault never finishes the claim; a same-process PASS re-run does."""
    task, rc, out, flog, probes = _shared_round_sweep(monkeypatch, capsys, variant)
    rnd, cl = _claims(task)
    v1_done = [e for e in flog if e["case"] == "V1" and e["before"] == "running" and e["after"] == "done"]
    assert "TIER-GATED" not in out and "ROUND-STOPPED" not in out, out
    if variant == "recover-rerun":
        assert probes and probes[0][1] == "barrier-wait", probes  # box3 got no claim on V1 inside the window
        assert cl["V1"]["state"] == "done" and cl["V1"]["outcome"] == "PASS" and cl["V1"]["box"] == "lnl", cl
        assert len(v1_done) == 1, flog
        assert "BOX-LEAVE" not in out, out
        assert cl["V2"]["state"] == "done" and cl["V2"]["outcome"] == "PASS", cl
        assert rnd["state"] == "closed" and rnd.get("closed_reason") == "complete", rnd
        assert rc == 0, (rc, out)
        return
    assert cl["V1"] is None and cl["V2"] is None and rnd["state"] == "open", rnd
    assert "BOX-LEAVE r1 box=lnl reason=box-fault case=V1" in out, out
    assert v1_done == [], flog
    if variant == "abort":
        assert probes and probes[0][1] == "barrier-wait", probes
        assert "NEXT: python .laiath/scripts/validation_status.py run " in out and "--detach" in out, out
        assert "INFRA-ABORT box=lnl" in out, out
        assert rc == 8, (rc, out)
    else:
        assert rc == 5, (rc, out)


def test_primary_finalize_run_feed_owner_none(monkeypatch, env_guard, capsys):
    """The primary `_feed` finishes unconditionally (`owner=None`), like the loop's `_claim_edit`."""
    task, rc, out, flog, _p = _shared_round_sweep(monkeypatch, capsys, "pass", secondary=False)
    _rnd, cl = _claims(task)
    v1 = [e for e in flog if e["case"] == "V1"]
    assert v1 and all(e["owner"] is None for e in v1), flog
    assert v1[0]["before"] == "running" and v1[0]["after"] == "done", flog  # the `_feed` call itself
    assert cl["V1"]["state"] == "done" and cl["V1"]["outcome"] == "PASS", cl


# --- WP4 (multi-box kult): job-file `kult_boxes`, RUN-ACTIVE guard -------------------------------------------------

def _kult_job(task: Path, box: str | None, held: list | None) -> None:
    path = _live_job(task, box, case="repo-ult")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if held is not None:
        doc["kult_boxes"] = held
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_kult_box_busy_guard_j1(clean_env):
    """J1: a live job with `kult_boxes` holds each listed box for every other box's run; no field -> no refusal."""
    repo, task = _fixture()
    pid = os.getpid()
    clean_env.setenv("LAIATH_GPU_BOX", "lnl")
    _kult_job(task, None, [SS.PRIMARY, "lnl"])
    want = f"RUN-ACTIVE box=lnl job pid={pid} case=repo-ult (multi-box kult holds this box)"
    assert VS._kult_box_busy(task) == want
    assert VS._kult_box_busy(task, "lnl") == want  # explicit-box call form
    assert VS._kult_box_busy(task, "other") is None
    # the holder's own box is not refused by its own job
    clean_env.delenv("LAIATH_GPU_BOX")
    assert VS._kult_box_busy(task) is None
    assert VS._kult_box_busy(task, SS.PRIMARY) is None
    for extra in ((), ("--detach", "--max", "0")):
        rc, o, _ = T._run(repo, "run", str(task), "V1", *extra, env_extra=_box_env("lnl"))
        assert rc == 6 and o.startswith("RUN-ACTIVE box=lnl job pid=") and "multi-box kult" in o, (rc, o)
    # a job without the field: no refusal from the helper
    _kult_job(task, None, None)
    clean_env.setenv("LAIATH_GPU_BOX", "lnl")
    assert VS._kult_box_busy(task) is None


def _run_job(monkeypatch, task: Path, fwd: list[str]) -> dict:
    class _Sig:  # no handlers are installed in the test process
        @staticmethod
        def signal(*_a, **_k):
            return None

    monkeypatch.setattr(VS, "main", lambda _fwd: 0)
    monkeypatch.setattr(VS, "signal", _Sig)
    monkeypatch.setattr(VS, "_IN_JOB", False)
    monkeypatch.setattr(VS, "_CHILD_NOTE", None)
    assert VS.cmd_job(task, "runs/job-fake.log", fwd) == 0
    return json.loads((task / SS.marker_names(None)["job"]).read_text(encoding="utf-8"))


def test_cmd_job_kult_boxes_list_j1(clean_env, env_guard):
    """J1: `cmd_job` adds `kult_boxes` only for a full repo-ult with 2+ resolved names, equal to `_full`'s list."""
    import kult_shards
    repo, task = _fixture()
    names, _n, err = kult_shards.resolve_boxes("", GT.boxes(task), os.environ)
    assert not err and len(names) >= 2, names
    job = _run_job(clean_env, task, ["repo-ult", str(task)])
    assert job["kult_boxes"] == names
    base_keys = {"pid", "pid_start", "argv", "log", "started_at", "heartbeat_at", "case", "child", "exit_code",
                 "ended_at"}
    for fwd in (["repo-ult", str(task), "--partial"], ["repo-ult", str(task), "--show-base"],
                ["repo-ult", str(task), "--at-base"], ["run", str(task), "V1"]):
        job = _run_job(clean_env, task, fwd)
        assert set(job) == base_keys, (fwd, set(job))
    clean_env.setenv("LAIATH_KULT_BOXES", "off")  # 0 boxes
    assert set(_run_job(clean_env, task, ["repo-ult", str(task)])) == base_keys
    clean_env.delenv("LAIATH_KULT_BOXES")
    one = repo / ".laiath" / "tasks" / "one"
    one.mkdir()
    assert set(_run_job(clean_env, one, ["repo-ult", str(one)])) == base_keys  # 1 box
