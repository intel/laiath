# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""box_join preflight: step order, stop at first failure, ra never stops, secret handling, atomic write, CLI refusals."""
import json
import os
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import box_join  # noqa: E402
import gpu_target  # noqa: E402

SHA = "a" * 40
MARK = "SECRETMARK9271"


def _task(tmp_path, exec_w="ssh -o X=1 --box u@h2", sync="sync.sh --key-file KF", extra=None):
    ent = {"LAIATH_GPU_EXEC": exec_w}
    if sync:
        ent["LAIATH_GPU_SYNC"] = sync
    boxes = {"b2": ent}
    boxes.update(extra or {})
    (tmp_path / "gpu-target.json").write_text(json.dumps({
        "schema": gpu_target.SCHEMA,
        "env": {"LAIATH_GPU_EXEC": "ssh --box u@h1"},
        "boxes": boxes}), encoding="utf-8")
    return tmp_path


@pytest.fixture
def fakes(monkeypatch):
    calls = []
    st = {"host": True, "sync": True, "stamp": True}

    monkeypatch.setattr(box_join, "_host_probe", lambda td, e: calls.append("host") or st["host"])
    monkeypatch.setattr(box_join, "_sync_commit", lambda r, h: h)
    monkeypatch.setattr(box_join, "_sync", lambda td, s, c: calls.append("sync") or (st["sync"], "out"))
    monkeypatch.setattr(box_join, "_stamp", lambda td, e, o, c: calls.append("stamp") or (st["stamp"], ""))
    return calls, st


def test_all_ok_order_and_ra(tmp_path, fakes):
    calls, _ = fakes
    td = _task(tmp_path)
    res = box_join.preflight(td, "b2", SHA, run_ra=lambda b: {"ok": 2, "n": 3})
    assert res["ok"] and res["step"] == "-" and res["reason"] == ""
    assert calls == ["host", "sync", "stamp"]
    assert res["checks"]["ra"] == {"ok": 2, "n": 3}


@pytest.mark.parametrize("bad,step,reason,ran", [
    ("host", "host", "exec-unreachable", ["host"]),
    ("sync", "sync", "sync-failed", ["host", "sync"]),
    ("stamp", "stamp", "stamp-mismatch", ["host", "sync", "stamp"]),
])
def test_stop_at_first_failure(tmp_path, fakes, bad, step, reason, ran):
    calls, st = fakes
    st[bad] = False
    ra_called = []
    res = box_join.preflight(_task(tmp_path), "b2", SHA, run_ra=lambda b: ra_called.append(b))
    assert (res["ok"], res["step"], res["reason"]) == (False, step, reason)
    assert calls == ran and not ra_called


def test_ra_never_stops(tmp_path, fakes):
    def boom(b):
        raise RuntimeError("x")

    res = box_join.preflight(_task(tmp_path), "b2", SHA, run_ra=boom)
    assert res["ok"] is True
    assert res["checks"]["ra"]["error"] is True


@pytest.mark.parametrize("tok", ["password=x", "token=x", "--password x", "sshpass -p x",
                                 "--token x", "--token=x", "SSHPASS=x"])
def test_secret_refused_before_any_step(tmp_path, fakes, tok):
    calls, _ = fakes
    res = box_join.preflight(_task(tmp_path, exec_w=f"ssh {tok} --box u@h2"), "b2", SHA)
    assert (res["ok"], res["step"], res["reason"]) == (False, "host", "secret")
    assert calls == []


@pytest.mark.parametrize("tok", ["--tokenizer x", "--token-file x"])
def test_token_lookalikes_accepted(tmp_path, fakes, tok):
    res = box_join.preflight(_task(tmp_path, exec_w=f"ssh {tok} --box u@h2"), "b2", SHA)
    assert res["ok"] is True


def test_write_ready_replace_retries(tmp_path, fakes, monkeypatch):
    td = _task(tmp_path)
    real = box_join.os.replace
    n = {"c": 0}

    def flaky(a, b):
        n["c"] += 1
        if n["c"] <= 2:
            raise PermissionError("held")
        return real(a, b)

    monkeypatch.setattr(box_join.time, "sleep", lambda s: None)
    monkeypatch.setattr(box_join.os, "replace", flaky)
    box_join.write_ready(td, "b2", SHA, {"checks": {}})
    assert n["c"] == 3 and box_join.ready_at(td, "b2", SHA)


def test_write_ready_replace_gives_up_after_40(tmp_path, fakes, monkeypatch):
    td = _task(tmp_path)
    n = {"c": 0}

    def always(a, b):
        n["c"] += 1
        raise PermissionError("held")

    monkeypatch.setattr(box_join.time, "sleep", lambda s: None)
    monkeypatch.setattr(box_join.os, "replace", always)
    with pytest.raises(PermissionError):
        box_join.write_ready(td, "b2", SHA, {"checks": {}})
    assert n["c"] == 40 and not (td / "box-ready.json").exists()


def test_write_ready_and_ready_at(tmp_path, fakes):
    td = _task(tmp_path)
    res = box_join.preflight(td, "b2", SHA)
    box_join.write_ready(td, "b2", SHA, res)
    assert box_join.ready_at(td, "b2", SHA)
    assert not box_join.ready_at(td, "b2", "b" * 40)
    assert not list(td.glob("box-ready.json.tmp*"))
    doc = json.loads((td / "box-ready.json").read_text(encoding="utf-8"))
    (ent,) = doc.values()
    assert ent["name"] == "b2" and ent["commit"] == SHA and "ts" in ent
    # a second box keeps the first
    td2 = _task(tmp_path, extra={"b3": {"LAIATH_GPU_EXEC": "ssh --box u@h3"}})
    box_join.write_ready(td2, "b3", SHA, res)
    assert len(json.loads((td / "box-ready.json").read_text(encoding="utf-8"))) == 2


def test_marker_never_leaks(tmp_path, fakes, capsys, monkeypatch):
    td = _task(tmp_path, exec_w=f"ssh -o Marker={MARK} --box u@h2", sync=f"sync.sh --opt {MARK}")
    monkeypatch.setattr(box_join.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": SHA + "\n"})())
    assert box_join.main_cli(td, "b2") == 0
    out = capsys.readouterr().out
    assert MARK not in out and out.startswith("BOX-JOIN-READY box=b2 sha=" + SHA[:12] + " ra=0/0")
    assert MARK not in (td / "box-ready.json").read_text(encoding="utf-8")
    fakes[1]["stamp"] = False
    assert box_join.main_cli(td, "b2") == 5
    out = capsys.readouterr().out
    assert out.strip() == "BOX-JOIN-FAIL box=b2 step=stamp reason=stamp-mismatch" and MARK not in out


def _real_probe(monkeypatch, items_fn):
    """Exercise the real _host_probe with a fake host_ready._probe_record and no real spawn."""
    import exec_adapter
    import host_ready

    monkeypatch.setattr(exec_adapter, "from_gpu_exec", lambda s: object())
    monkeypatch.setattr(host_ready, "_probe_record", items_fn)


def test_host_probe_ignores_local_items(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(box_join, "_sync_commit", lambda r, h: h)
    monkeypatch.setattr(box_join, "_sync", lambda td, s, c: calls.append("sync") or (True, "out"))
    monkeypatch.setattr(box_join, "_stamp", lambda td, e, o, c: calls.append("stamp") or (True, ""))
    td = _task(tmp_path)
    _real_probe(monkeypatch, lambda t, k, a: {"items": [
        {"id": "git", "status": "ok"}, {"id": "ssh", "status": "ok"}, {"id": "os", "status": "unknown"}]})
    res = box_join.preflight(td, "b2", SHA)
    assert (res["ok"], res["step"], res["reason"]) == (False, "host", "exec-unreachable")
    assert calls == []
    _real_probe(monkeypatch, lambda t, k, a: {"items": [
        {"id": "git", "status": "ok"}, {"id": "gpu-runtime", "status": "ok"}]})
    assert box_join.preflight(td, "b2", SHA)["ok"] is True
    assert calls == ["sync", "stamp"]


# HG-007 exp-6: every host probe call went through the wrapper without LAIATH_GPU_NO_SHIP, so each shipped the tree
# and queued on the box ship flock behind a stalled ship (~40 min, then exec-unreachable). The probe now runs no-ship
# and restores the caller's value afterwards.
def test_host_probe_runs_no_ship_and_restores_env(tmp_path, monkeypatch):
    seen = []

    def probe(t, k, a):
        seen.append(os.environ.get("LAIATH_GPU_NO_SHIP"))
        return {"items": [{"id": "gpu-runtime", "status": "ok"}]}

    _real_probe(monkeypatch, probe)
    monkeypatch.delenv("LAIATH_GPU_NO_SHIP", raising=False)
    assert box_join._host_probe(tmp_path, "ssh --box u@h2") is True
    assert seen == ["1"] and "LAIATH_GPU_NO_SHIP" not in os.environ
    monkeypatch.setenv("LAIATH_GPU_NO_SHIP", "0")
    assert box_join._host_probe(tmp_path, "ssh --box u@h2") is True
    assert seen == ["1", "1"] and os.environ["LAIATH_GPU_NO_SHIP"] == "0"


def test_host_probe_output_never_leaks(tmp_path, capsys, monkeypatch):
    def noisy(target, kind, args):
        print(f"probe rc=1: {MARK}", file=sys.stderr)
        print(f"run failed: {MARK}")
        return {"items": [{"id": "gpu-runtime", "status": "ok"}]}

    td = _task(tmp_path, exec_w=f"ssh -o Marker={MARK} --box u@h2")
    _real_probe(monkeypatch, noisy)
    monkeypatch.setattr(box_join, "_sync_commit", lambda r, h: h)
    monkeypatch.setattr(box_join, "_sync", lambda td, s, c: (True, "out"))
    monkeypatch.setattr(box_join, "_stamp", lambda td, e, o, c: (True, ""))
    monkeypatch.setattr(box_join.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": SHA + "\n"})())
    assert box_join.main_cli(td, "b2") == 0
    cap = capsys.readouterr()
    assert MARK not in cap.out and MARK not in cap.err


def test_cli_refusals(tmp_path, fakes, capsys):
    td = _task(tmp_path, extra={"loc": {"LAIATH_GPU_EXEC": "local"},
                                "sec": {"LAIATH_GPU_EXEC": "sshpass -p x ssh --box u@h4"}})
    assert box_join.main_cli(td, "nope") == 2
    assert capsys.readouterr().out.startswith("BOX-UNKNOWN nope")
    assert box_join.main_cli(td, "primary") == 2
    assert "box-join-primary" in capsys.readouterr().out
    assert box_join.main_cli(td, "loc") == 2
    assert "box-join-local" in capsys.readouterr().out
    assert box_join.main_cli(td, "sec") == 2
    assert "box-join-secret" in capsys.readouterr().out


# HG-007 follow-up: box-join synced HEAD; the --sync hook refuses HEAD (`tree-dirty`) on a dirty shared tree, so every
# join failed at step=sync while `probe` and `run` ship the working-tree snapshot commit.
SNAP = "b" * 40


@pytest.fixture
def vs_git(monkeypatch):
    import validation_status as vs

    st = {"porcelain": "", "snap": SNAP, "synced": []}
    monkeypatch.setattr(vs, "_measure_root", lambda r: r)
    monkeypatch.setattr(vs, "_pr_split", lambda r: None)
    monkeypatch.setattr(vs, "_run_git_command", lambda a, cwd=None: (0, st["porcelain"], ""))
    monkeypatch.setattr(vs, "_worktree_dirty_outside_tasks", lambda r: bool(st["porcelain"].strip()))
    monkeypatch.setattr(vs, "_live_head", lambda r: SHA)
    monkeypatch.setattr(vs, "_snapshot_one", lambda r, specs: "tree1")
    monkeypatch.setattr(vs, "_snapshot_commit", lambda r, t: st["snap"])
    monkeypatch.setattr(vs, "get_repo_root", lambda: Path("."))

    def fake_sync(td, root, cmd, commit, case_cmd, **k):
        st["synced"].append(commit)
        return "ok", f"SYNCED {commit}\nSTAMP /w/.synced_commit\n"

    monkeypatch.setattr(vs, "_gpu_sync", fake_sync)
    return vs, st


def test_sync_ships_head_on_clean_tree(tmp_path, vs_git):
    _vs, st = vs_git
    assert box_join._sync(tmp_path, "sync.sh", SHA) == (True, f"SYNCED {SHA}\nSTAMP /w/.synced_commit\n")
    assert st["synced"] == [SHA]


def test_sync_ships_snapshot_on_dirty_tree(tmp_path, vs_git):
    _vs, st = vs_git
    st["porcelain"] = " M .laiath/scripts/remote_test.py\n"
    ok, out = box_join._sync(tmp_path, "sync.sh", SHA)
    assert ok and st["synced"] == [SNAP] and f"SYNCED {SNAP}" in out


def test_sync_fails_closed_when_snapshot_fails(tmp_path, vs_git):
    _vs, st = vs_git
    st["porcelain"], st["snap"] = " M x\n", ""
    assert box_join._sync(tmp_path, "sync.sh", SHA) == (False, "snapshot-failed: snapshot commit of the working tree failed")
    assert st["synced"] == []


def test_stamp_wants_the_synced_commit(tmp_path, monkeypatch, vs_git):
    import remote_guard

    vs, _st = vs_git
    seen = []
    monkeypatch.setattr(vs, "_run_gpu_exec", lambda e, c, r, env=None: (0, ""))
    monkeypatch.setattr(remote_guard, "check_stamp", lambda run, path, want: seen.append(want) or ("ok", want))
    assert box_join._stamp(tmp_path, "w", f"SYNCED {SNAP}\nSTAMP /w/.synced_commit\n", SHA)[0]
    assert box_join._stamp(tmp_path, "w", "STAMP /w/.synced_commit\n", SHA)[0]
    assert seen == [SNAP, SHA]


# HG-007 exp-5: the stamp read went through the exec wrapper without LAIATH_GPU_NO_SHIP, so the wrapper shipped the
# working tree again and that ship removed `.synced_commit` (STAMP-MISSING, printed as stamp-mismatch with no detail).
# The read now runs no-ship, and a failed stamp step keeps verdict, want, got and the raw read in the detail file.
def test_stamp_read_runs_no_ship_and_keeps_detail(tmp_path, monkeypatch, vs_git):
    vs, _st = vs_git
    envs = []

    def fake_exec(e, c, r, env=None):
        envs.append(env)
        return 0, "STAMP-MISSING\n"

    monkeypatch.setattr(vs, "_run_gpu_exec", fake_exec)
    ok, detail = box_join._stamp(tmp_path, "w", f"SYNCED {SNAP}\nSTAMP /w/.synced_commit\n", SHA)
    assert not ok
    assert envs and envs[0] is not None and envs[0].get("LAIATH_GPU_NO_SHIP") == "1"
    assert f"STAMP-CHECK missing path=/w/.synced_commit want={SNAP} got=None" in detail
    assert "STAMP-MISSING" in detail


def test_stamp_failure_line_names_detail(tmp_path, monkeypatch, capsys):
    td = _task(tmp_path, exec_w=f"ssh -o Marker={MARK} --box u@h2")
    monkeypatch.setattr(box_join, "_host_probe", lambda td, e: True)
    monkeypatch.setattr(box_join, "_sync", lambda td, s, c: (True, f"SYNCED {SHA}\nSTAMP /w/.synced_commit\n"))
    monkeypatch.setattr(box_join, "_stamp", lambda td, e, o, c: (False, f"STAMP-CHECK mismatch want={SHA} got=abc"))
    monkeypatch.setattr(box_join.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": SHA + "\n"})())
    assert box_join.main_cli(td, "b2") == 5
    out = capsys.readouterr().out.strip()
    assert "step=stamp reason=stamp-mismatch detail=scratch/box-join-b2.log" in out
    assert "got=abc" in (td / "scratch" / "box-join-b2.log").read_text(encoding="utf-8")


# HG-007 follow-up 2: a sync failure printed only `reason=sync-failed`; the raw sync output (or the exception) is kept in
# <task>/scratch/box-join-<box>.log and the fail line names that path, never the output itself.
def test_sync_failure_keeps_detail(tmp_path, monkeypatch, capsys):
    td = _task(tmp_path, exec_w=f"ssh -o Marker={MARK} --box u@h2")
    monkeypatch.setattr(box_join, "_host_probe", lambda td, e: True)
    monkeypatch.setattr(box_join, "_sync", lambda td, s, c: (False, f"remote_test: tree-dirty: x\nsshpass {MARK}\nrc=5"))
    monkeypatch.setattr(box_join.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": SHA + "\n"})())
    assert box_join.main_cli(td, "b2") == 5
    out = capsys.readouterr().out.strip()
    assert out == "BOX-JOIN-FAIL box=b2 step=sync reason=sync-failed cause=tree-dirty detail=scratch/box-join-b2.log"
    text = (td / "scratch" / "box-join-b2.log").read_text(encoding="utf-8")
    assert "tree-dirty: x" in text and "rc=5" in text and MARK not in text and "<redacted>" in text


def test_sync_exception_kept_in_detail(tmp_path, monkeypatch):
    td = _task(tmp_path)
    monkeypatch.setattr(box_join, "_host_probe", lambda td, e: True)

    def boom(td, s, c):
        raise TypeError("snapshot arity")

    monkeypatch.setattr(box_join, "_sync", boom)
    res = box_join.preflight(td, "b2", SHA)
    assert (res["step"], res["reason"], res["detail"]) == ("sync", "sync-failed", "scratch/box-join-b2.log")
    assert "TypeError: snapshot arity" in (td / "scratch" / "box-join-b2.log").read_text(encoding="utf-8")
    assert box_join.fail_line("b2", {"step": "stamp", "reason": "stamp-mismatch"}) == \
        "BOX-JOIN-FAIL box=b2 step=stamp reason=stamp-mismatch"


def _git(repo, *a):
    import subprocess
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_dirty_tree_join_syncs_snapshot(tmp_path, monkeypatch):
    """HG-012: an open edit under a shipped root made the join sync HEAD, which remote_test._sync_check refuses
    (tree-dirty). The join now syncs the run path's snapshot commit, the stamp is checked against that commit, and
    the box-ready record stays keyed to HEAD."""
    import remote_test
    import validation_status as vs

    repo = tmp_path / "repo"
    (repo / "laiath").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "laiath" / "lib.rs").write_text("fn a() {}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c1")
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "laiath" / "lib.rs").write_text("fn a() { edited }\n", encoding="utf-8")  # the open edit
    assert remote_test._sync_check(repo, head).startswith("tree-dirty")  # what the old join hit
    monkeypatch.setattr(vs, "get_repo_root", lambda: repo)
    monkeypatch.setattr(box_join, "_host_probe", lambda td, e: True)
    synced = {}

    def fake_gpu_sync(td, root, cmd, c, case_cmd, **k):  # the sync hook's own check on the commit it is given
        synced["c"] = c
        why = remote_test._sync_check(repo, c)
        return ("ok", f"SYNCED {c}") if not why else ("sync-failed", f"remote_test: {why}")

    monkeypatch.setattr(vs, "_gpu_sync", fake_gpu_sync)
    monkeypatch.setattr(box_join, "_stamp", lambda td, e, o, c: (f"SYNCED {synced['c']}" in o, ""))
    (tmp_path / "t").mkdir()
    td = _task(tmp_path / "t")
    res = box_join.preflight(td, "b2", head)
    assert res["ok"] is True, res
    assert synced["c"] != head and _git(repo, "rev-parse", synced["c"] + "^") == head
    box_join.write_ready(td, "b2", head, res)
    assert box_join.ready_at(td, "b2", head)
    # a clean tree syncs HEAD itself
    _git(repo, "checkout", "-q", "--", "laiath/lib.rs")
    assert box_join.preflight(td, "b2", head)["ok"] is True and synced["c"] == head


@pytest.mark.parametrize("out,cause", [
    ("sync-failed\nremote_test: tree-dirty: laiath/x.rs differs from abc", "tree-dirty"),
    ("sync-failed\nremote_test: commit-unknown deadbeef", "commit-unknown"),
    ("target-down\nssh: connect refused", "target-down"),
    (f"sync-failed\nboom {MARK}", "unknown"),
    # HG-012 follow-up: remote_test's own step failure, with and without an errno (the real box2 join output shape)
    (f"sync-failed\nREMOTE-TEST box={MARK}\nREMOTE-TEST-ERROR ship\nREMOTE-TEST-ERROR ship [Errno 13] Permission "
     f"denied: '{MARK}/.box-sync.box2.lock'", "remote-ship:errno13"),
    (f"sync-failed\nREMOTE-TEST-ERROR resolve-home {MARK}", "remote-resolve-home"),
    (f"sync-failed\nREMOTE-TEST-ERROR shipx {MARK}", "unknown"),
])
def test_sync_failure_prints_cause_only(tmp_path, fakes, monkeypatch, capsys, out, cause):
    """HG-012: BOX-JOIN-FAIL names the sync refusal class; the sync output (exec / sync strings) never reaches it."""
    td = _task(tmp_path, sync=f"sync.sh --opt {MARK}")
    monkeypatch.setattr(box_join, "_sync", lambda td, s, c: (False, out))
    monkeypatch.setattr(box_join.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": SHA + "\n"})())
    assert box_join.main_cli(td, "b2") == 5
    got = capsys.readouterr().out.strip()
    assert got == f"BOX-JOIN-FAIL box=b2 step=sync reason=sync-failed cause={cause} detail=scratch/box-join-b2.log"
    assert MARK not in got


def test_sync_exception_names_class_only(tmp_path, fakes, monkeypatch, capsys):
    """HG-012 follow-up: a raising sync helper names the exception class, never its message."""
    def boom(td, s, c):
        raise PermissionError(f"denied {MARK}")
    td = _task(tmp_path)
    monkeypatch.setattr(box_join, "_sync", boom)
    monkeypatch.setattr(box_join.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": SHA + "\n"})())
    assert box_join.main_cli(td, "b2") == 5
    got = capsys.readouterr().out.strip()
    assert got == "BOX-JOIN-FAIL box=b2 step=sync reason=sync-failed cause=sync-exception:PermissionError detail=scratch/box-join-b2.log"
    assert MARK not in got


def test_stamp_read_never_reships(tmp_path, monkeypatch):
    """HG-012 follow-up: the stamp read runs the exec wrapper with LAIATH_GPU_NO_SHIP=1; a re-ship of the working
    tree drops `.synced_commit` (the real box2 join read STAMP-MISSING)."""
    import validation_status as vs
    seen = []

    def fake_exec(w, cmd, root, env=None, **k):
        seen.append(env)
        no_ship = (env or {}).get("LAIATH_GPU_NO_SHIP") == "1"
        return 0, ("SHIP-SKIPPED no-ship-env\n" + SHA) if no_ship else "SHIP-DIR x\nSTAMP-MISSING"
    monkeypatch.delenv("LAIATH_GPU_NO_SHIP", raising=False)
    monkeypatch.setattr(vs, "_run_gpu_exec", fake_exec)
    assert box_join._stamp(_task(tmp_path), "ssh --box u@h2", f"SYNCED {SHA}\nSTAMP /w/.synced_commit", SHA)[0]
    assert seen and all(e and e.get("LAIATH_GPU_NO_SHIP") == "1" for e in seen)
    assert "LAIATH_GPU_NO_SHIP" not in box_join.os.environ


def test_snapshot_failure_refuses_without_sync(tmp_path, monkeypatch, vs_git):
    """No snapshot commit: refuse with cause=snapshot-failed (never fall back to a HEAD sync of a dirty tree)."""
    _vs, st = vs_git
    st["porcelain"], st["snap"] = " M x\n", ""
    monkeypatch.setattr(box_join, "_host_probe", lambda td, e: True)
    res = box_join.preflight(_task(tmp_path), "b2", SHA)
    assert (res["ok"], res["step"], res.get("cause")) == (False, "sync", "snapshot-failed")
    assert st["synced"] == []
