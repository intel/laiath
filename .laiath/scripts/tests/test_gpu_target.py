# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for gpu_target.py: per-task GPU target recorded mid-session (V1-V4)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import gpu_target as GT  # noqa: E402
import laiath_tmp  # noqa: E402
import validation_status as VS  # noqa: E402

REPO = SCRIPTS.parents[1]
HAS_BASH = shutil.which("bash") is not None


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("LAIATH_GPU_EXEC", raising=False)
    monkeypatch.delenv("LAIATH_GPU_SYNC", raising=False)
    return monkeypatch


def _task(name: str = "t") -> Path:
    d = Path(laiath_tmp.mkdtemp("gt-")) / name
    d.mkdir()
    return d


def _wrap(d: Path) -> str:
    p = d / "wrap.sh"
    p.write_text('#!/bin/bash\nexec bash -c "$1"\n', encoding="utf-8", newline="\n")
    return f"bash {p.as_posix()}"


# ---- V1: record / apply ----

def test_record_cli_round_trip(clean_env, capsys):
    td = _task()
    assert GT.main(["set", str(td), "--exec", "W exec --", "--sync", "W sync"]) == 0
    out = capsys.readouterr().out
    assert "GPU-TARGET " in out and "exec=W exec --" in out and "sync=W sync" in out
    d = json.loads((td / GT.FILE).read_text(encoding="utf-8"))
    assert d["schema"] == GT.SCHEMA and d["env"] == {"LAIATH_GPU_EXEC": "W exec --", "LAIATH_GPU_SYNC": "W sync"}
    assert d["recorded_at"]
    assert GT.main(["show", str(td)]) == 0
    assert "effective: record" in capsys.readouterr().out
    # a second set replaces the whole record (no SYNC from the older one)
    assert GT.main(["set", str(td), "--exec", "W2"]) == 0
    assert GT.load(td) == {"LAIATH_GPU_EXEC": "W2"}
    assert GT.main(["clear", str(td)]) == 0
    assert "cleared" in capsys.readouterr().out
    assert not (td / GT.FILE).exists()
    assert GT.load(td) == {}


def test_record_set_name_keeps_primary(clean_env, capsys):
    td = _task()
    assert GT.main(["set", str(td), "--name", "lnl", "--exec", "X"]) == 2  # no primary yet
    assert GT.main(["set", str(td), "--exec", "P", "--sync", "PS"]) == 0
    assert GT.main(["set", str(td), "--name", "primary", "--exec", "X"]) == 2
    assert GT.main(["set", str(td), "--name", "lnl", "--exec", "L", "--sync", "LS"]) == 0
    assert GT.load(td) == {"LAIATH_GPU_EXEC": "P", "LAIATH_GPU_SYNC": "PS"}
    assert GT.boxes(td) == {
        "primary": {"LAIATH_GPU_EXEC": "P", "LAIATH_GPU_SYNC": "PS"},
        "lnl": {"LAIATH_GPU_EXEC": "L", "LAIATH_GPU_SYNC": "LS"},
    }
    assert GT.main(["set", str(td), "--exec", "P2"]) == 0  # primary again keeps the named box
    assert GT.load(td) == {"LAIATH_GPU_EXEC": "P2"}
    assert "lnl" in GT.boxes(td)
    capsys.readouterr()
    assert GT.main(["show", str(td)]) == 0
    assert "box lnl:" in capsys.readouterr().out


def test_record_set_refusals(clean_env, capsys):
    td = _task()
    assert GT.main(["set", str(td / "nope"), "--exec", "W"]) == 2
    assert GT.main(["set", str(td), "--exec", "  "]) == 2
    assert not (td / GT.FILE).exists()
    capsys.readouterr()


def test_record_set_notes_env_winner(clean_env, capsys):
    td = _task()
    clean_env.setenv("LAIATH_GPU_EXEC", "ENVW")
    assert GT.main(["set", str(td), "--exec", "W"]) == 0
    assert "GPU-TARGET-NOTE" in capsys.readouterr().out
    GT.main(["show", str(td)])
    assert "effective: env" in capsys.readouterr().out


def test_record_load_rejects_bad_files(clean_env):
    td = _task()
    assert GT.load(td) == {}
    (td / GT.FILE).write_text("{not json", encoding="utf-8")
    assert GT.load(td) == {}
    (td / GT.FILE).write_text(json.dumps({"schema": "x", "env": {"LAIATH_GPU_EXEC": "W"}}), encoding="utf-8")
    assert GT.load(td) == {}
    (td / GT.FILE).write_text(json.dumps({"schema": GT.SCHEMA, "env": {"LAIATH_GPU_SYNC": "S"}}), encoding="utf-8")
    assert GT.load(td) == {}
    (td / GT.FILE).write_text(json.dumps({"schema": GT.SCHEMA, "env": {"LAIATH_GPU_EXEC": ""}}), encoding="utf-8")
    assert GT.load(td) == {}


def test_record_apply_precedence(clean_env):
    td = _task()
    GT.main(["set", str(td), "--exec", "W", "--sync", "S"])
    env: dict = {}
    assert sorted(GT.apply(td, env)) == ["LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC"]
    assert env == {"LAIATH_GPU_EXEC": "W", "LAIATH_GPU_SYNC": "S"}
    # env EXEC set at launch wins entirely: SYNC is not mixed in
    env2 = {"LAIATH_GPU_EXEC": "ENV"}
    assert GT.apply(td, env2) == [] and env2 == {"LAIATH_GPU_EXEC": "ENV"}
    # empty EXEC counts as unset; an env SYNC is kept
    env3 = {"LAIATH_GPU_EXEC": "", "LAIATH_GPU_SYNC": "ES"}
    assert GT.apply(td, env3) == ["LAIATH_GPU_EXEC"]
    assert env3 == {"LAIATH_GPU_EXEC": "W", "LAIATH_GPU_SYNC": "ES"}


def test_record_apply_skips_pr_review(clean_env):
    td = _task()
    GT.main(["set", str(td), "--exec", "W"])
    (td / "task.json").write_text(json.dumps({"meta": {"task_type": "pr-review"}}), encoding="utf-8")
    env: dict = {}
    assert GT.apply(td, env) == [] and env == {}


def _pr_review_task() -> Path:
    td = _task()
    GT.main(["set", str(td), "--exec", "W"])
    (td / "task.json").write_text(json.dumps({"meta": {"task_type": "pr-review"}}), encoding="utf-8")
    return td


def test_record_remote_env_skips_pr_review(clean_env):
    td = _pr_review_task()
    assert GT.load(td) == {"LAIATH_GPU_EXEC": "W"}
    assert GT.remote_env(td) == {}


def test_vs_machine_facts_skips_pr_review_record(clean_env, tmp_path):
    import machine_facts as MF

    td = _pr_review_task()
    seen = {}

    def fake_collect(exec_wrapper, timeout, env):
        seen["exec"] = exec_wrapper
        raise RuntimeError("stop")

    clean_env.setattr(MF, "collect", fake_collect)
    clean_env.setattr(MF, "_default_local_exec", lambda task_dir: "DEFAULT")
    with pytest.raises(RuntimeError):
        MF.main([str(td), "--out", str(tmp_path / "mf.json")])
    assert seen["exec"] == "DEFAULT"


def test_record_set_prints_repo_relative_path(clean_env, capsys):
    td = _task()
    assert GT.main(["set", str(td.resolve()), "--exec", "W"]) == 0
    assert capsys.readouterr().out.startswith("GPU-TARGET .laiath/tmp/")


def test_record_is_per_task(clean_env):
    a, b = _task("a"), _task("b")
    GT.main(["set", str(a), "--exec", "WA"])
    assert GT.load(b) == {}
    env: dict = {}
    assert GT.apply(b, env) == [] and env == {}


def test_record_remote_env_local_is_empty(clean_env):
    td = _task()
    GT.main(["set", str(td), "--exec", "local"])
    assert GT.remote_env(td) == {}
    GT.main(["set", str(td), "--exec", "W"])
    assert GT.remote_env(td) == {"LAIATH_GPU_EXEC": "W"}


# ---- V2: validation_status / machine_facts ----

def test_vs_resolve_task_dir_fills_env(clean_env):
    td = _task()
    GT.main(["set", str(td), "--exec", "W", "--sync", "S"])
    VS._resolve_task_dir(str(td), REPO)
    assert os.environ.get("LAIATH_GPU_EXEC") == "W" and os.environ.get("LAIATH_GPU_SYNC") == "S"
    clean_env.delenv("LAIATH_GPU_EXEC")
    clean_env.delenv("LAIATH_GPU_SYNC")


def test_vs_apply_task_gpu_target_fills_env(clean_env):
    td = _task()
    GT.main(["set", str(td), "--exec", "W2"])

    class A:
        task_dir = str(td)

    VS._apply_task_gpu_target(A())
    assert os.environ.get("LAIATH_GPU_EXEC") == "W2"
    clean_env.delenv("LAIATH_GPU_EXEC")
    VS._apply_task_gpu_target(type("B", (), {})())  # no task_dir: no-op


def test_vs_machine_facts_picks_recorded_exec(clean_env, tmp_path):
    import machine_facts as MF

    td = _task()
    GT.main(["set", str(td), "--exec", "RECORDED"])
    seen = {}

    def fake_collect(exec_wrapper, timeout, env):
        seen["exec"] = exec_wrapper
        raise RuntimeError("stop")

    clean_env.setattr(MF, "collect", fake_collect)
    with pytest.raises(RuntimeError):
        MF.main([str(td), "--out", str(tmp_path / "mf.json")])
    assert seen["exec"] == "RECORDED"
    # env wins over the record
    clean_env.setenv("LAIATH_GPU_EXEC", "ENVW")
    with pytest.raises(RuntimeError):
        MF.main([str(td), "--out", str(tmp_path / "mf.json")])
    assert seen["exec"] == "ENVW"


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_vs_exec_subprocess_uses_recorded_target(clean_env):
    td = _task()
    GT.main(["set", str(td), "--exec", _wrap(td)])
    env = {k: v for k, v in os.environ.items() if k not in GT.KEYS}
    env["LAIATH_RUN_SAMPLER"] = "0"
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "validation_status.py"), "exec", str(td), "--machine", "gpu",
         "--tag", "gt", "--cap-min", "1", "--", "echo GT-OK"],
        capture_output=True, text=True, env=env, cwd=str(REPO), timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "EXEC-REFUSED no-gpu-exec" not in out and "EXEC-DONE rc=0" in out
    m = re.search(r"log=(\S+)", out)
    assert m and "GT-OK" in Path(m.group(1)).read_text(encoding="utf-8", errors="replace")


# ---- V3: machine-watch pick-up ----

def test_watch_current_task_dir_backslash(clean_env, tmp_path):
    sub = tmp_path / ".laiath" / "tasks" / "x"
    sub.mkdir(parents=True)
    (tmp_path / ".laiath" / ".current-task").write_text(".laiath\\tasks\\x", encoding="utf-8")
    assert VS._current_task_dir(tmp_path) == sub
    (tmp_path / ".laiath" / ".current-task").write_text(".laiath/tasks/missing", encoding="utf-8")
    assert VS._current_task_dir(tmp_path) is None


def test_watch_target_env_sources(clean_env, tmp_path):
    td = _task()
    out = tmp_path / "m.json"
    clean_env.setattr(VS, "_current_task_dir", lambda root: None)
    assert VS._watch_target_env(REPO, out) == {}
    clean_env.setattr(VS, "_current_task_dir", lambda root: td)
    assert VS._watch_target_env(REPO, out) == {}  # no record yet
    GT.main(["set", str(td), "--exec", "W", "--sync", "S"])  # written after the first call: no restart
    assert VS._watch_target_env(REPO, out) == {"LAIATH_GPU_EXEC": "W", "LAIATH_GPU_SYNC": "S"}
    GT.main(["set", str(td), "--exec", "local"])
    assert VS._watch_target_env(REPO, out) == {}
    # a live published target wins
    clean_env.setattr(VS, "_machine_target_env", lambda o: {"LAIATH_GPU_EXEC": "PUB"})
    assert VS._watch_target_env(REPO, out) == {"LAIATH_GPU_EXEC": "PUB"}


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_watch_loop_picks_up_record(clean_env, tmp_path):
    td = _task()
    out = tmp_path / "machine-liveness.json"
    clean_env.setattr(VS, "_current_task_dir", lambda root: td)
    stop = threading.Event()
    th = threading.Thread(
        target=VS._machine_watch_loop, args=(REPO, out, 1, stop), kwargs={"follow_published": True}, daemon=True)
    th.start()
    try:
        time.sleep(1.5)
        GT.main(["set", str(td), "--exec", _wrap(td)])  # recorded after the watcher started
        deadline = time.monotonic() + 60
        ok = False
        while time.monotonic() < deadline:
            try:
                d = json.loads(out.read_text(encoding="utf-8"))
                if d.get("machines", {}).get("gpu", {}).get("reachable") is True:
                    ok = True
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        assert ok, "gpu row never became reachable"
    finally:
        stop.set()
        th.join(10)


# ---- multi-box machine watch (WP5b, RT-35..RT-43) ----

def _mb_task(boxes: dict | None = None) -> Path:
    td = _task()
    (td / GT.FILE).write_text(json.dumps({
        "schema": GT.SCHEMA, "env": {"LAIATH_GPU_EXEC": "PRIMW"},
        "boxes": {"lnl": {"LAIATH_GPU_EXEC": "LNLW"}} if boxes is None else boxes}), encoding="utf-8")
    return td


def test_box_slug_collision_refused(clean_env):
    ok = _mb_task({"lnl": {"LAIATH_GPU_EXEC": "A"}, "dg2": {"LAIATH_GPU_EXEC": "B"}})
    assert GT.box_error(ok, {"LAIATH_GPU_BOX": "lnl"}) is None
    for a, b in (("Lnl", "lnl"), ("a b", "a_b")):  # casefold twin, slug twin
        td = _mb_task({a: {"LAIATH_GPU_EXEC": "A"}, b: {"LAIATH_GPU_EXEC": "B"}})
        err = GT.box_error(td, {"LAIATH_GPU_BOX": a})
        assert err and err.startswith("BOX-SLUG-COLLISION"), err


def _mb_env(mp, tmp_path, td):
    """Machine file under tmp, fixture task as the current task, remote stub (RT-37): cpu_name shows the wrapper the
    capture was built with and the exec in os.environ; boot_id / target show LAIATH_GPU_STATUS."""
    out = tmp_path / "machine-liveness.json"
    mp.setenv("LAIATH_MACHINE_LIVENESS", str(out))
    mp.setenv("LAIATH_GPU_STATUS", "WATCH")
    mp.delenv("LAIATH_GPU_BOX", raising=False)
    VS._RunSampler._live = None
    mp.setattr(VS, "_current_task_dir", lambda root: td)

    def sample(self, timeout):
        if self.exec_wrapper == "LNLW" and getattr(VS, "_MB_BLOCK", 0):
            time.sleep(VS._MB_BLOCK)
        st = os.environ.get("LAIATH_GPU_STATUS", "-")
        host = {"cpu_name": self.exec_wrapper + "|" + os.environ.get("LAIATH_GPU_EXEC", ""), "boot_id": st}
        return "MACHINE-SAMPLE " + json.dumps({"host": host})

    mp.setattr(VS._RemoteCapture, "machine_sample", sample)
    mp.setattr(VS, "_target_check", lambda track=True: (os.environ.get("LAIATH_GPU_STATUS", "-"), 1,
                                                        os.environ.get("LAIATH_GPU_STATUS", "-"), ""))
    mp.setattr(VS, "_MB_BLOCK", 0, raising=False)
    return out


def _mb_read(out: Path) -> dict:
    try:
        return json.loads(out.read_text(encoding="utf-8")).get("machines", {})
    except (OSError, ValueError):
        return {}


def _mb_watch(out: Path, pred, timeout: float = 60.0):
    """Run `_machine_watch_loop` (follow mode, interval 1) until `pred(machines)`; -> (machines, snapshots)."""
    stop = threading.Event()
    th = threading.Thread(target=VS._machine_watch_loop, args=(REPO, out, 1, stop),
                          kwargs={"follow_published": True}, daemon=True)
    th.start()
    snaps: list = []
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            m = _mb_read(out)
            if m and (not snaps or snaps[-1] != m):
                snaps.append(m)
            if m and pred(m):
                return m, snaps
            time.sleep(0.2)
        raise AssertionError(f"watch condition never met; last={snaps[-1] if snaps else None}")
    finally:
        stop.set()
        th.join(15)


def _mb_ready(m: dict) -> bool:
    return all(isinstance(v, dict) and v.get("reachable") and "pending" not in (v.get("gpu_reason") or "")
               for k, v in m.items() if k != "local")


def test_watch_loop_samples_every_box(clean_env, tmp_path):
    td = _mb_task()
    out = _mb_env(clean_env, tmp_path, td)
    m, _ = _mb_watch(out, lambda m: {"gpu", "gpu:lnl"} <= set(m) and _mb_ready(m))
    assert set(m) == {"local", "gpu", "gpu:lnl"}
    assert (m["gpu"]["box"], m["gpu"]["role"]) == ("primary", "primary")
    assert (m["gpu:lnl"]["box"], m["gpu:lnl"]["role"]) == ("lnl", "secondary")
    assert m["gpu"]["cpu_name"] == "PRIMW|PRIMW"
    assert m["gpu:lnl"]["cpu_name"] == "LNLW|LNLW"
    assert m["gpu"]["target"] == "WATCH" and m["gpu"]["boot_id"] == "WATCH"  # the primary leg keeps the watcher's keys
    assert m["gpu:lnl"]["target"] == "-" and m["gpu:lnl"]["boot_id"] == "-"  # a secondary leg pops them (RT-41)


def test_watch_loop_run_target_per_box(clean_env, tmp_path):
    td = _mb_task()
    out = _mb_env(clean_env, tmp_path, td)
    base = {"pid": os.getpid(), "at": "2026-01-01T00:00:00Z"}
    Path(str(out) + ".target.lnl.json").write_text(json.dumps(
        {**base, "env": {"LAIATH_GPU_EXEC": "LNLW", "LAIATH_GPU_BOX": "lnl"}}), encoding="utf-8")
    Path(str(out) + ".target.json").write_text(json.dumps(
        {**base, "env": {"LAIATH_GPU_EXEC": "WRONGW", "LAIATH_GPU_BOX": "lnl"}}), encoding="utf-8")
    assert VS._machine_target_env(out) == {}  # an older writer's primary file naming lnl is not the primary's
    assert set(VS._machine_target_envs(out)) == {"lnl"}
    m, _ = _mb_watch(out, lambda m: {"gpu", "gpu:lnl"} <= set(m) and _mb_ready(m))
    assert m["gpu"]["cpu_name"] == "PRIMW|PRIMW"
    assert m["gpu:lnl"]["cpu_name"] == "LNLW|LNLW"


def test_watch_loop_dead_secondary_keeps_primary(clean_env, tmp_path):
    td = _mb_task()
    out = _mb_env(clean_env, tmp_path, td)
    clean_env.setattr(VS, "_MB_BLOCK", 5)  # the lnl leg blocks 5 s, past the old 2 * interval * n_remote = 4 s
    stop = threading.Event()
    th = threading.Thread(target=VS._machine_watch_loop, args=(REPO, out, 1, stop),
                          kwargs={"follow_published": True}, daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 60
        seen_up = False
        later: list = []
        while time.monotonic() < deadline and len(later) < 6:
            g = _mb_read(out).get("gpu")
            if g and g.get("reachable"):
                seen_up = True
            if seen_up and g:
                later.append(g.get("reachable"))
            time.sleep(0.7)
        assert seen_up and len(later) >= 6
        assert all(later), later
    finally:
        stop.set()
        th.join(15)


def test_watch_loop_local_box_maps_to_local(clean_env, tmp_path):
    td = _mb_task({"host": {"LAIATH_GPU_EXEC": "local"}})
    out = _mb_env(clean_env, tmp_path, td)
    m, _ = _mb_watch(out, lambda m: "gpu" in m and _mb_ready(m))
    assert "gpu:host" not in m
    assert (m["local"]["box"], m["local"]["role"]) == ("host", "secondary")


def test_watch_loop_single_box_keys_unchanged(clean_env, tmp_path):
    td = _mb_task({})
    out = _mb_env(clean_env, tmp_path, td)
    m, _ = _mb_watch(out, lambda m: "gpu" in m and _mb_ready(m))
    assert set(m) == {"local", "gpu"}


def test_run_sampler_multibox_publishes_per_box(clean_env, tmp_path):
    td = _mb_task()
    out = _mb_env(clean_env, tmp_path, td)
    clean_env.setenv("LAIATH_GPU_BOX", "lnl")
    clean_env.setenv("LAIATH_GPU_EXEC", "LNLW")
    clean_env.delenv("LAIATH_RUN_SAMPLER", raising=False)
    calls: list = []

    class _Child:
        def poll(self):
            return None

    clean_env.setattr(VS, "_machine_watch_popen", lambda argv, env: (calls.append((argv, env)), _Child())[1])
    samp = VS._RunSampler.maybe_start(REPO, td)
    try:
        assert samp is not None and samp.thread is None
        assert Path(str(out) + ".target.lnl.json").is_file() and not Path(str(out) + ".target.json").exists()
        assert json.loads(Path(str(out) + ".target.lnl.json").read_text(encoding="utf-8"))["env"]["LAIATH_GPU_BOX"] == "lnl"
        assert len(calls) == 1
        argv, env = calls[0]
        assert argv[-3:] == ["machine-watch", "--until-pid", str(os.getpid())]
        assert not [k for k in env if k.startswith("LAIATH_GPU_")]
    finally:
        VS._RunSampler._live = None
    # one box: today's in-process thread, no launcher call
    td1 = _mb_task({})
    clean_env.delenv("LAIATH_GPU_BOX", raising=False)
    calls.clear()
    samp = VS._RunSampler.maybe_start(REPO, td1)
    try:
        assert samp is not None and samp.thread is not None and not calls
    finally:
        if samp is not None:
            samp.stop()
            samp.thread.join(15)
        VS._RunSampler._live = None


# ---- V4: docs ----

def test_doc_mentions_gpu_target_set():
    for rel in ("CLAUDE.md", "skills/pipeline/remote-build-test.md"):
        assert "gpu_target.py set" in (REPO / rel).read_text(encoding="utf-8"), rel
