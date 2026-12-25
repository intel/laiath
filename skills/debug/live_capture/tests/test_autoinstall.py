# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for autoinstall.ensure (plan.md K1-K4, task 10-30-dbg-tools-autoinstall).

Every test injects runner / clock / env / which / euid, so nothing installs and nothing outside tmp_path is touched.
test_run_capped_tree_kill runs one real child tree: the child sleeps 60 s and spawns exactly one grandchild that
sleeps 60 s; run_capped kills both at its 6 s timeout (bounded by construction, no loop, no re-invocation).
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import autoinstall as ai

SKILL_DIR = Path(__file__).resolve().parent.parent


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Runner:
    """Records (argv, env, timeout); `handler(argv)` returns (rc, out, timed_out); `secs` advances the clock."""

    def __init__(self, handler=None, clock=None, secs=0.0):
        self.calls = []
        self.handler = handler
        self.clock = clock
        self.secs = secs
        self.lock = threading.Lock()

    def __call__(self, argv, env, timeout):
        with self.lock:
            self.calls.append((list(argv), dict(env), timeout))
        if self.clock is not None:
            self.clock.t += self.secs
        return self.handler(list(argv)) if self.handler else (0, "", False)

    @property
    def argvs(self):
        return [c[0] for c in self.calls]


def make_which(found):
    return lambda n: ("/usr/bin/" + n) if n in found else None


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A clean Linux-shaped environment: no package lists, empty cap dir, marker dir under tmp_path."""
    cap = tmp_path / "cap"
    cap.mkdir()
    monkeypatch.setenv("LAIATH_CAP_DIR", str(cap))
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(proc))
    monkeypatch.setattr(ai, "APT_LISTS", str(tmp_path / "lists" / "*_Packages*"))
    monkeypatch.setattr(ai, "SBIN_DIRS", ())
    monkeypatch.setattr(ai, "DEFAULT_PROXY", "")  # no fallback proxy unless a test sets one
    env = {"HOME": str(tmp_path / "home"), "LAIATH_CACHE_DIR": str(tmp_path / "cache"), "PATH": "/usr/bin"}

    class Box:
        pass

    b = Box()
    b.tmp, b.cap, b.env = tmp_path, cap, env
    b.mdir = tmp_path / "cache" / "dbgtools" / "autoinstall"
    (tmp_path / "lists").mkdir()
    b.lists = lambda: (tmp_path / "lists" / "x_Packages.lz4").write_text("x")

    def set_status(eff=True, bnd=True, nnp=False):
        """CapEff / CapBnd with CAP_SYS_PTRACE (bit 19) set or not; NoNewPrivs."""
        bit = 1 << 19
        (proc / "self" / "status").write_text("CapEff:\t%016x\nCapBnd:\t%016x\nNoNewPrivs:\t%d\n"
                                              % (bit if eff else 0, bit if bnd else 0, int(nnp)))

    b.set_status = set_status
    set_status()  # default: this process already has CAP_SYS_PTRACE, so cap-copies is `skipped cap-eff`
    return b


def run(box, found, runner=None, *, cap=300, euid=0, env=None, clock=None, platform="linux"):
    runner = runner or Runner()
    kw = {"clock": clock} if clock else {}
    res = ai.ensure(cap, platform=platform, runner=runner, env=env if env is not None else box.env,
                    which=make_which(found), euid=euid, **kw)
    return res, runner


def installing(found, names):
    """Handler: an `install` argv makes `names` resolvable (the fake installer succeeded)."""
    def h(argv):
        if "install" in argv:
            found.update(names)
        return 0, "", False
    return h


def r(res, tool):
    return res["tools"][tool]["result"], res["tools"][tool]["reason"]


# ---------------------------------------------------------------- switch (K2, DA-1)

@pytest.mark.parametrize("val", ["0", "off", "no", "false", "OFF", "disable", "2"])
def test_switch_off_values(box, val):
    assert ai._enabled({"LAIATH_DBG_AUTOINSTALL": val}) is False


@pytest.mark.parametrize("val", [None, "", "1", "on", "yes", "true", "TRUE", "On"])
def test_switch_on_values(box, val):
    env = {} if val is None else {"LAIATH_DBG_AUTOINSTALL": val}
    assert ai._enabled(env) is True


def test_switch_off(box):
    found = {"apt-get"}
    for val in ("0", "off", "no", "false"):
        env = dict(box.env, LAIATH_DBG_AUTOINSTALL=val)
        res, rn = run(box, found, env=env)
        assert res["enabled"] is False
        assert all(r(res, t) == ("disabled", "disabled") for t in ("gdb", "eu-stack", "ps", "py-spy")), res
        assert rn.calls == []
        assert not box.mdir.exists() and not (box.tmp / "cache").exists()
    # a recorded failure is not read when the switch is off: disabled, file untouched
    box.mdir.mkdir(parents=True)
    f = box.mdir / "gdb.json"
    f.write_text('{"result":"failed","reason":"network"}')
    before = (f.read_bytes(), f.stat().st_mtime_ns)
    res, rn = run(box, found, env=dict(box.env, LAIATH_DBG_AUTOINSTALL="0"))
    assert r(res, "gdb") == ("disabled", "disabled") and rn.calls == []
    assert (f.read_bytes(), f.stat().st_mtime_ns) == before
    # switched back on with no marker file: exactly one runner call (gdb is the only missing tool; lists exist)
    f.unlink()
    box.lists()
    found2 = {"apt-get", "eu-stack", "ps", "py-spy"}
    res, rn = run(box, found2, Runner(installing(found2, {"gdb"})))
    assert len(rn.calls) == 1 and r(res, "gdb") == ("installed", "-")


def test_present_tools_are_not_disabled(box):
    found = {"gdb", "eu-stack", "ps", "py-spy"}
    res, rn = run(box, found, env=dict(box.env, LAIATH_DBG_AUTOINSTALL="0"))
    assert all(r(res, t) == ("present", "-") for t in found) and rn.calls == []


# ---------------------------------------------------------------- present rule (K1, RT-05)

def test_present_rule(box):
    # gdb-oneapi counts as gdb; eu-stack / py-spy / ps through which
    found = {"gdb-oneapi", "eu-stack", "ps", "py-spy"}
    res, rn = run(box, found)
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps", "py-spy")] == [("present", "-")] * 4
    assert rn.calls == [] and not box.mdir.exists()
    # only the cap copies (and ps through which)
    for n in ("gdb", "eu-stack", "py-spy"):
        (box.cap / n).write_text("#!/bin/sh\n")
    res, rn = run(box, {"ps"})
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps", "py-spy")] == [("present", "-")] * 4
    assert rn.calls == []


# ---------------------------------------------------------------- marker (K3, DA-2)

def _only_gdb_missing():
    return {"apt-get", "eu-stack", "ps", "py-spy"}


def test_marker_once(box):
    box.lists()
    found = _only_gdb_missing()
    res, rn = run(box, found, Runner(installing(found, {"gdb"})))
    assert len(rn.calls) == 1 and r(res, "gdb") == ("installed", "-")
    rec = json.loads((box.mdir / "gdb.json").read_text())
    assert rec["result"] == "installed"
    # second call: gdb is missing again; the finished marker is not a skip (the marker is a lock only)
    found.discard("gdb")
    res, rn = run(box, found, Runner(installing(found, {"gdb"})))
    assert len(rn.calls) == 1 and r(res, "gdb") == ("installed", "-")

    # a live started claim (another caller is installing right now) is skipped
    (box.mdir / "gdb.json").write_text('{"result":"started"}')
    found.discard("gdb")
    res, rn = run(box, found)
    assert rn.calls == [] and r(res, "gdb") == ("skipped", "marker")
    assert str(box.mdir / "gdb.json") in res["tools"]["gdb"]["detail"]


def test_marker_unwritable(box):
    box.lists()
    blocker = box.tmp / "blocker"
    blocker.write_text("a file, not a dir")
    env = dict(box.env, LAIATH_CACHE_DIR=str(blocker))
    res, rn = run(box, _only_gdb_missing(), env=env)
    assert rn.calls == [] and r(res, "gdb") == ("failed", "no-marker")


def test_marker_timeout_recorded_and_budget_not(box):
    box.lists()
    found = _only_gdb_missing()
    res, rn = run(box, found, Runner(lambda a: (-1, "", True)))
    assert r(res, "gdb") == ("failed", "timeout")
    rec = json.loads((box.mdir / "gdb.json").read_text())
    assert (rec["result"], rec["reason"]) == ("failed", "timeout")
    res, rn = run(box, found)  # the finished (failed) marker does not skip: the install is attempted again
    assert len(rn.calls) == 1 and r(res, "gdb") == ("failed", "not-found-after-install")
    # budget skip: fewer than 5 s left, no step, no file
    other = box.tmp / "cache2"
    env = dict(box.env, LAIATH_CACHE_DIR=str(other))
    res, rn = run(box, found, env=env, cap=4)
    assert rn.calls == [] and r(res, "gdb") == ("failed", "budget")
    assert glob.glob(str(other / "dbgtools" / "autoinstall" / "*.json")) == []


def test_marker_budget_release_after_update(box):
    """apt update succeeds but < 5 s remain for install: failed/budget and the claimed started files are removed."""
    clock = Clock()
    found = {"apt-get", "ps", "py-spy"}  # gdb and eu-stack missing: a two-tool batch
    rn = Runner(clock=clock, secs=126)
    res, _ = run(box, found, rn, cap=130, clock=clock)
    assert len(rn.calls) == 1 and "update" in rn.argvs[0]
    assert r(res, "gdb") == ("failed", "budget") and r(res, "eu-stack") == ("failed", "budget")
    assert glob.glob(str(box.mdir / "*.json")) == []
    # a finished marker left by an earlier call does not stop the next call either
    (box.mdir).mkdir(parents=True, exist_ok=True)
    (box.mdir / "gdb.json").write_text('{"result":"failed","reason":"budget"}')
    # the next call (enough cap) runs the batch again: update + install
    clock2 = Clock()
    rn2 = Runner(installing(found, {"gdb", "eu-stack"}), clock=clock2, secs=1)
    res, _ = run(box, found, rn2, cap=300, clock=clock2)
    assert len(rn2.calls) == 2 and r(res, "gdb") == ("installed", "-")


def test_marker_concurrent_callers_one_runner_call(box):
    box.lists()
    found = _only_gdb_missing()
    rn = Runner(lambda a: (time.sleep(0.4), (0, "", False))[1])  # slow; gdb never appears: not-found-after-install
    out = []
    barrier = threading.Barrier(2)

    def go():
        barrier.wait(timeout=10)
        out.append(run(box, found, rn)[0])

    ts = [threading.Thread(target=go) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    assert len(out) == 2
    assert len(rn.calls) == 1
    assert sorted(r(o, "gdb") for o in out) == [("failed", "not-found-after-install"), ("skipped", "marker")]


def test_never_raises(box):
    box.lists()

    def boom(argv):
        raise RuntimeError("runner exploded")

    res, rn = run(box, _only_gdb_missing(), Runner(boom))
    assert r(res, "gdb") == ("failed", "install-failed")
    assert "runner exploded" in res["tools"]["gdb"]["detail"]
    assert json.loads((box.mdir / "gdb.json").read_text())["result"] == "failed"


# ---------------------------------------------------------------- caps (K2, DA-3)

def test_budget_cap(box):
    assert ai._step_timeout(120, 300, 0) == 120
    assert ai._step_timeout(240, 300, 100) == 200
    assert ai._step_timeout(120, 60, 0) == 60
    assert ai._step_timeout(120, 5, 0) == 5
    assert ai._step_timeout(120, 4.9, 0) is None
    # through ensure: update gets min(120, cap), install gets min(240, cap - elapsed) from the fake clock
    clock = Clock()
    found = {"apt-get", "eu-stack", "ps", "py-spy"}
    rn = Runner(installing(found, {"gdb"}), clock=clock, secs=100)
    res, _ = run(box, found, rn, cap=300, clock=clock)
    assert [c[2] for c in rn.calls] == [120, 200]
    assert res["tools"]["gdb"]["secs"] == 200.0
    # a step with fewer than 5 s left is not started
    box2 = box.tmp / "c2"
    env = dict(box.env, LAIATH_CACHE_DIR=str(box2))
    clock = Clock()
    rn = Runner(clock=clock, secs=58)
    res, _ = run(box, {"apt-get", "eu-stack", "ps", "py-spy"}, rn, cap=60, clock=clock, env=env)
    assert [c[2] for c in rn.calls] == [60] and r(res, "gdb") == ("failed", "budget")
    # pip step is capped the same way
    clock = Clock()
    rn = Runner(clock=clock, secs=0)
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "c3"))
    run(box, {"gdb", "eu-stack", "ps"}, rn, cap=50, euid=1000, env=env, clock=clock)
    assert [c[2] for c in rn.calls if "install" in c[0]] == [50]
    # pip --version runs inside the cap too: its timeout is min(30, cap - elapsed)
    for cap_s, want in ((20, 20), (300, 30)):
        env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / ("pv%d" % cap_s)))
        clock = Clock()
        rn = Runner(lambda a: (1, "No module named pip", False), clock=clock)
        run(box, {"gdb", "eu-stack", "ps"}, rn, cap=cap_s, euid=1000, env=env, clock=clock)
        assert rn.calls[0][0][-1] == "--version" and rn.calls[0][2] == want
    # fewer than 5 s left when pip would be checked: not checked, failed/budget, no marker, no runner call
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "pvb"))
    clock = Clock()
    base = make_which({"gdb", "eu-stack", "ps"})

    def late_which(name):
        clock.t = 58.0  # State.t0 was read at 0.0, so 58 s of the 60 s cap are gone
        return base(name)

    rn = Runner()
    res = ai.ensure(60, platform="linux", runner=rn, env=env, which=late_which, euid=1000, clock=clock)
    assert rn.calls == [] and r(res, "py-spy") == ("failed", "budget")
    assert not (Path(env["LAIATH_CACHE_DIR"]) / "dbgtools" / "autoinstall" / "py-spy.json").exists()


# ---------------------------------------------------------------- Linux root (K4, DA-6, DA-7)

def _proxy_names(env):
    return {k: env[k] for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "no_proxy", "NO_PROXY")
            if k in env}


def test_linux_root_apt_argv(box):
    opts = ["-o", "Acquire::Retries=0", "-o", "Acquire::http::Timeout=30", "-o", "Acquire::https::Timeout=30"]
    found = {"apt-get", "py-spy"}
    # no package lists: update first, then ONE batched install
    rn = Runner(installing(found, {"gdb", "eu-stack", "ps"}))
    res, _ = run(box, found, rn)
    assert rn.argvs[0] == ["apt-get"] + opts + ["update"]
    assert rn.argvs[1] == ["apt-get"] + opts + ["install", "-y", "--no-install-recommends", "gdb", "elfutils", "procps"]
    assert len(rn.calls) == 2
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps")] == [("installed", "-")] * 3
    assert all("Acquire::http::Proxy" not in a and "Acquire::https::Proxy" not in a for av in rn.argvs for a in av)
    assert rn.calls[0][1]["DEBIAN_FRONTEND"] == "noninteractive"
    assert _proxy_names(rn.calls[0][1]) == {} and _proxy_names(rn.calls[1][1]) == {}
    for t in ("gdb", "eu-stack", "ps"):
        assert json.loads((box.mdir / (t + ".json")).read_text())["result"] == "installed"

    # package lists present: the update is skipped
    box.lists()
    found = {"apt-get", "py-spy"}
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "c2"))
    rn = Runner(installing(found, {"gdb", "eu-stack", "ps"}))
    run(box, found, rn, env=env)
    assert len(rn.calls) == 1 and "install" in rn.argvs[0] and "update" not in rn.argvs[0]

    # proxy env mirrored from the one that is set, no_proxy included
    found = {"apt-get", "py-spy"}
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "c3"), http_proxy="http://p:1", NO_PROXY="localhost")
    rn = Runner(installing(found, {"gdb", "eu-stack", "ps"}))
    run(box, found, rn, env=env)
    got = _proxy_names(rn.calls[0][1])
    assert got == {"http_proxy": "http://p:1", "HTTP_PROXY": "http://p:1", "https_proxy": "http://p:1",
                   "HTTPS_PROXY": "http://p:1", "no_proxy": "localhost", "NO_PROXY": "localhost"}


def test_linux_root_update_failures_finish_claimed_tools(box):
    for out, tf, rc, reason in (("Temporary failure resolving 'archive.ubuntu.com'", False, 100, "network"),
                                ("", True, -1, "timeout"),
                                ("E: weird", False, 100, "install-failed")):
        env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / ("c-" + reason)))
        res, rn = run(box, {"apt-get", "py-spy"}, Runner(lambda a, o=(rc, out, tf): o), env=env)
        assert len(rn.calls) == 1, "install must not run after a failed update"
        assert [r(res, t) for t in ("gdb", "eu-stack", "ps")] == [("failed", reason)] * 3
        mdir = Path(env["LAIATH_CACHE_DIR"]) / "dbgtools" / "autoinstall"
        assert json.loads((mdir / "ps.json").read_text())["reason"] == reason


def test_linux_root_offline_update_rc0_then_install_fails_is_network(box):
    """apt-get update exits 0 offline (W: Failed to fetch ... Temporary failure resolving); the install then
    fails with no installation candidate: the reason is network, not install-failed (V08 root-offline)."""
    upd = ("Err:1 http://archive.ubuntu.com/ubuntu noble InRelease\n"
           "  Temporary failure resolving 'archive.ubuntu.com'\n"
           "W: Some index files failed to download. They have been ignored, or old ones used instead.\n")
    ins = "E: Package 'gdb' has no installation candidate\nE: Unable to locate package elfutils\n"

    def h(argv):
        return (0, upd, False) if "update" in argv else (100, ins, False)

    res, rn = run(box, {"apt-get", "py-spy"}, Runner(h))
    assert [a[-1] for a in rn.argvs] == ["update", "procps"]
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps")] == [("failed", "network")] * 3
    assert "no installation candidate" not in res["tools"]["gdb"]["detail"]
    assert "Unable to locate package elfutils" in res["tools"]["gdb"]["detail"]
    assert json.loads((box.mdir / "gdb.json").read_text())["reason"] == "network"

    # lists present (no update ran): an install failure keeps its own classification
    box.lists()
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "c-lists"))
    res, rn = run(box, {"apt-get", "py-spy"}, Runner(h), env=env)
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps")] == [("failed", "install-failed")] * 3


def test_linux_root_no_package_manager(box):
    res, rn = run(box, {"py-spy"})
    assert rn.calls == []
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps")] == [("failed", "no-package-manager")] * 3
    assert not box.mdir.exists()


def test_linux_root_adds_pip_package_and_installs_pyspy(box):
    box.lists()
    found = {"apt-get"}
    state = {"pip": False}

    def h(argv):
        if argv[-1] == "--version":
            return (0 if state["pip"] else 1), "", False
        if "apt-get" in argv and "install" in argv:
            assert "python3-pip" in argv
            state["pip"] = True
            found.update({"gdb", "eu-stack", "ps"})
        if "py-spy" in argv:
            found.add("py-spy")
        return 0, "", False

    res, rn = run(box, found, Runner(h))
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps", "py-spy")] == [("installed", "-")] * 4
    assert any("--user" in a for a in rn.argvs)


def test_linux_root_pyspy_only_no_pip_installs_python3_pip(box):
    box.lists()
    found = {"apt-get", "gdb", "eu-stack", "ps"}
    state = {"pip": False}

    def h(argv):
        if argv[-1] == "--version":
            return (0 if state["pip"] else 1), "", False
        if argv[0] == "apt-get" and "install" in argv:
            state["pip"] = True
        elif "py-spy" in argv:
            found.add("py-spy")
        return 0, "", False

    rn = Runner(h)
    res, _ = run(box, found, rn)
    assert r(res, "py-spy") == ("installed", "-")
    apt = [av for av in rn.argvs if av[0] == "apt-get"]
    assert len(apt) == 1 and apt[0][-4:] == ["install", "-y", "--no-install-recommends", "python3-pip"]
    kinds = ["apt" if av[0] == "apt-get" else "ver" if av[-1] == "--version" else "pip" for av in rn.argvs]
    assert kinds == ["ver", "apt", "ver", "pip"]
    assert json.loads((box.mdir / "py-spy.json").read_text())["result"] == "installed"
    assert not (box.mdir / "gdb.json").exists()


def test_linux_root_pyspy_only_apt_failure_records_marker(box):
    box.lists()
    found = {"apt-get", "gdb", "eu-stack", "ps"}

    def h(argv):
        if argv[-1] == "--version":
            return 1, "No module named pip", False
        return 100, "E: weird", False

    rn = Runner(h)
    res, _ = run(box, found, rn)
    assert r(res, "py-spy") == ("failed", "install-failed")
    assert not any("--user" in av for av in rn.argvs)
    assert json.loads((box.mdir / "py-spy.json").read_text())["reason"] == "install-failed"
    n = len(rn.calls)
    res, rn2 = run(box, found, rn)  # the finished marker is not a skip: the attempt is made again
    assert r(res, "py-spy") == ("failed", "install-failed") and len(rn.calls) > n


# ---------------------------------------------------------------- Linux non-root, pip (K4)

def test_linux_nonroot(box):
    found = {"apt-get"}
    rn = Runner(lambda a: (0, "", False) if a[-1] == "--version" else (found.add("py-spy"), (0, "", False))[1])
    res, _ = run(box, found, rn, euid=1000)
    assert [r(res, t) for t in ("gdb", "eu-stack", "ps")] == [("failed", "no-root")] * 3
    assert r(res, "py-spy") == ("installed", "-")
    flat = [a for av in rn.argvs for a in av]
    assert "apt-get" not in flat and "sudo" not in flat
    pipi = [av for av in rn.argvs if "install" in av][0]
    assert pipi[:3] == [sys.executable, "-m", "pip"] and "--user" in pipi
    assert not (box.mdir / "gdb.json").exists()


def test_linux_nonroot_no_pip(box):
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "np"))
    rn = Runner(lambda a: (1, "No module named pip", False))
    res, _ = run(box, {"gdb", "eu-stack", "ps"}, rn, euid=1000, env=env)
    assert r(res, "py-spy") == ("failed", "no-pip")
    assert len(rn.calls) == 1 and rn.argvs[0][-1] == "--version"
    assert glob.glob(str(Path(env["LAIATH_CACHE_DIR"]) / "dbgtools" / "autoinstall" / "py-spy.json")) == []


def test_pip_argv(box):
    for proxy in (False, True):
        env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / ("p%d" % proxy)))
        if proxy:
            env.update(HTTPS_PROXY="http://px:3128", no_proxy="intel.com")
        found = {"gdb", "eu-stack", "ps"}
        rn = Runner(lambda a: (0, "", False) if a[-1] == "--version" else (found.add("py-spy"), (0, "", False))[1])
        run(box, found, rn, euid=1000, env=env)
        argv, penv, timeout = [c for c in rn.calls if "install" in c[0]][0]
        for flag in ("--user", "-vv", "--disable-pip-version-check", "py-spy"):
            assert flag in argv
        assert argv[argv.index("--retries") + 1] == "0" and argv[argv.index("--timeout") + 1] == "30"
        assert not any(a.startswith("--proxy") for a in argv)
        assert penv["PIP_BREAK_SYSTEM_PACKAGES"] == "1"
        names = _proxy_names(penv)
        if proxy:
            assert names == {"HTTPS_PROXY": "http://px:3128", "https_proxy": "http://px:3128",
                             "HTTP_PROXY": "http://px:3128", "http_proxy": "http://px:3128",
                             "no_proxy": "intel.com", "NO_PROXY": "intel.com"}
        else:
            assert names == {}


# ---------------------------------------------------------------- marker as a lock only (D24)

def _write_marker(box, tool, text, age_s=0.0):
    box.mdir.mkdir(parents=True, exist_ok=True)
    f = box.mdir / (tool + ".json")
    f.write_text(text)
    if age_s:
        t = time.time() - age_s
        os.utime(f, (t, t))
    return f


def test_marker_never_skips(box):
    """A finished marker (any result) never skips an attempt: the missing tool is installed again."""
    box.lists()
    for i, rec in enumerate(('{"result":"failed","reason":"network","detail":"x","secs":1}',
                             '{"result":"installed","reason":"-","detail":"","secs":2}',
                             '{"result":"skipped","reason":"marker","detail":"","secs":0}')):
        env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / ("nk%d" % i)))
        mdir = Path(env["LAIATH_CACHE_DIR"]) / "dbgtools" / "autoinstall"
        mdir.mkdir(parents=True)
        (mdir / "gdb.json").write_text(rec)
        found = _only_gdb_missing()
        res, rn = run(box, found, Runner(installing(found, {"gdb"})), env=env)
        assert len(rn.calls) == 1 and r(res, "gdb") == ("installed", "-"), (rec, res["tools"]["gdb"])
        assert json.loads((mdir / "gdb.json").read_text())["result"] == "installed"
        assert glob.glob(str(mdir / "*.reclaim.*")) == []


def test_marker_stale_reclaimed(box):
    """A `started` marker older than cap_s + 60 s is a dead claim and is reclaimed; a younger one still skips."""
    box.lists()
    cap = 300
    for age, want in ((cap + 60 + 30, ("installed", "-")), (cap + 30, ("skipped", "marker")),
                      (5, ("skipped", "marker"))):
        _write_marker(box, "gdb", '{"result":"started"}', age_s=age)
        found = _only_gdb_missing()
        res, rn = run(box, found, Runner(installing(found, {"gdb"})), cap=cap)
        assert r(res, "gdb") == want, (age, res["tools"]["gdb"])
        assert len(rn.calls) == (1 if want[0] == "installed" else 0)
        assert glob.glob(str(box.mdir / "*.reclaim.*")) == []
        (box.mdir / "gdb.json").unlink()


# ---------------------------------------------------------------- non-root with passwordless sudo (D21)

def test_nonroot_sudo_apt(box):
    """Non-root gdb missing: `sudo -n true` probe, then the root apt argv under `sudo -n env <proxy vars>`."""
    box.lists()
    found = {"apt-get", "sudo", "eu-stack", "ps", "py-spy"}
    env = dict(box.env, HTTPS_PROXY="http://px:3128", no_proxy="intel.com")
    rn = Runner(lambda a: (found.add("gdb"), (0, "", False))[1] if "install" in a else (0, "", False))
    res, _ = run(box, found, rn, euid=1000, env=env)
    assert r(res, "gdb") == ("installed", "-")
    assert rn.argvs[0] == ["sudo", "-n", "true"]
    argv = rn.argvs[1]
    assert argv[:3] == ["sudo", "-n", "env"] and argv.index("apt-get") > argv.index("env")
    assert "DEBIAN_FRONTEND=noninteractive" in argv and "HTTPS_PROXY=http://px:3128" in argv
    assert "no_proxy=intel.com" in argv and argv[-1] == "gdb" and "install" in argv
    assert len(rn.calls) == 2
    # the probe fails: the old `no-root` token stays and no apt runs
    env2 = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "nr2"))
    found2 = {"apt-get", "sudo", "eu-stack", "ps", "py-spy"}
    rn2 = Runner(lambda a: (1, "sudo: a password is required", False))
    res, _ = run(box, found2, rn2, euid=1000, env=env2)
    assert r(res, "gdb") == ("failed", "no-root") and rn2.argvs == [["sudo", "-n", "true"]]


# ---------------------------------------------------------------- cap-copies step (C-PROV, D20)

TOOLS4 = {"gdb", "eu-stack", "ps", "py-spy"}


def _cap_dst(box, t):
    return os.path.join(str(box.cap), t)


def _no_unsafe_sudo(rn):
    for av in rn.argvs:
        if "sudo" in av:
            assert av[0] == "sudo" and av[1] == "-n", av
        assert not any("ptrace_scope" in a for a in av), av


def test_cap_copies_sudo_installs(box):
    """Non-root, CAP_SYS_PTRACE in CapBnd only: copies of the three stack tools through `sudo -n`, then present."""
    box.set_status(eff=False, bnd=True)
    found = TOOLS4 | {"sudo", "setcap", "getcap"}
    rn = Runner()
    res, _ = run(box, found, rn, euid=1000)
    assert r(res, "cap-copies") == ("installed", "-"), res["tools"]["cap-copies"]
    want = [["sudo", "-n", "true"], ["sudo", "-n", "install", "-d", "-m0755", str(box.cap)]]
    for t in ("gdb", "eu-stack", "py-spy"):
        want.append(["sudo", "-n", "install", "-m0755", "/usr/bin/" + t, _cap_dst(box, t)])
        want.append(["sudo", "-n", "setcap", "cap_sys_ptrace+ep", _cap_dst(box, t)])
    assert rn.argvs == want
    _no_unsafe_sudo(rn)
    assert json.loads((box.mdir / "cap-copies.json").read_text())["result"] == "installed"
    # root: no sudo at all; the order is the same
    rn = Runner()
    res, _ = run(box, found, rn, euid=0, env=dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "root")))
    assert r(res, "cap-copies") == ("installed", "-")
    assert rn.argvs[0] == ["install", "-d", "-m0755", str(box.cap)] and not any("sudo" in av for av in rn.argvs)
    # every copy already has the capability (getcap shows it): present, nothing installed, finished marker no skip
    for t in ("gdb", "eu-stack", "py-spy"):
        Path(_cap_dst(box, t)).write_text("#!/bin/sh\n")
    rn = Runner(lambda a: (0, "%s cap_sys_ptrace=ep\n" % a[-1], False))
    res, _ = run(box, found, rn, euid=1000)
    assert r(res, "cap-copies") == ("present", "-") and [av[0] for av in rn.argvs] == ["getcap"] * 3
    # one copy without the capability is rebuilt, the others are left alone
    rn = Runner(lambda a: (0, "" if a[-1].endswith("eu-stack") else "%s cap_sys_ptrace=ep" % a[-1], False))
    res, _ = run(box, found, rn, euid=0)
    assert r(res, "cap-copies") == ("installed", "-")
    assert [av for av in rn.argvs if av[0] != "getcap"] == [
        ["install", "-d", "-m0755", str(box.cap)], ["install", "-m0755", "/usr/bin/eu-stack", _cap_dst(box, "eu-stack")],
        ["setcap", "cap_sys_ptrace+ep", _cap_dst(box, "eu-stack")]]


def test_cap_copies_reason_table(box):
    """Every token of the cap-copies step, in the plan's order of checks, with the argv of the failing step."""
    def apt_ok_setcap(found):
        return lambda a: (found.add("setcap"), (0, "", False))[1] if "libcap2-bin" in a else (0, "", False)

    ok = TOOLS4 | {"sudo", "setcap", "getcap"}
    rows = [
        # id, status (eff, bnd, nnp), found, runner handler, euid, want (result, reason)
        ("cap-eff", (True, True, False), ok, None, 1000, ("skipped", "cap-eff")),
        ("capbnd", (False, False, False), ok, None, 1000, ("failed", "copies-no-capbnd")),
        ("new-privs", (False, True, True), ok, None, 1000, ("failed", "copies-no-new-privs")),
        ("no-tool", (False, True, False), {"ps", "sudo", "setcap"}, None, 1000, ("failed", "copies-no-tool")),
        ("no-sudo-binary", (False, True, False), TOOLS4 | {"setcap"}, None, 1000, ("failed", "copies-no-sudo")),
        ("sudo-probe-fails", (False, True, False), set(ok), lambda a: (1, "a password is required", False), 1000,
         ("failed", "copies-no-sudo")),
        ("no-setcap-no-apt", (False, True, False), TOOLS4 | {"sudo"}, None, 1000, ("failed", "copies-no-setcap")),
        ("no-setcap-apt-fails", (False, True, False), TOOLS4 | {"sudo", "apt-get"},
         lambda a: (100, "E: weird", False) if "apt-get" in a else (0, "", False), 1000,
         ("failed", "copies-no-setcap")),
        ("no-setcap-apt-useless", (False, True, False), TOOLS4 | {"sudo", "apt-get"}, None, 1000,
         ("failed", "copies-no-setcap")),
        ("install-d-fails", (False, True, False), ok, lambda a: (1, "boom", False) if "-d" in a else (0, "", False),
         1000, ("failed", "copies-setcap-failed")),
        ("setcap-fails", (False, True, False), ok,
         lambda a: (1, "setcap: not supported", False) if "cap_sys_ptrace+ep" in a else (0, "", False), 0,
         ("failed", "copies-setcap-failed")),
        ("setcap-timeout", (False, True, False), ok,
         lambda a: (-1, "", True) if "cap_sys_ptrace+ep" in a else (0, "", False), 1000,
         ("failed", "copies-setcap-failed")),
    ]
    for i, (name, st, found0, handler, euid, want) in enumerate(rows):
        box.set_status(*st)
        box.lists()
        found = set(found0)
        env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / ("tab%d" % i)))
        h = handler
        if h is None:
            h = lambda a: (0, "", False)
        rn = Runner(h)
        res, _ = run(box, found, rn, euid=euid, env=env)
        assert r(res, "cap-copies") == want, (name, res["tools"]["cap-copies"])
        assert res["tools"]["cap-copies"]["detail"] or want[0] == "skipped", name
        _no_unsafe_sudo(rn)
    # setcap missing, apt-get installs libcap2-bin through sudo -n env: then the copies are made with `setcap`
    box.set_status(eff=False, bnd=True)
    found = TOOLS4 | {"sudo", "apt-get"}
    rn = Runner(apt_ok_setcap(found))
    res, _ = run(box, found, rn, euid=1000, env=dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "libcap"),
                                                      HTTPS_PROXY="http://px:3128"))
    assert r(res, "cap-copies") == ("installed", "-"), res["tools"]["cap-copies"]
    apt = [av for av in rn.argvs if "apt-get" in av]
    assert len(apt) == 1 and apt[0][:3] == ["sudo", "-n", "env"] and apt[0][-1] == "libcap2-bin"
    assert "HTTPS_PROXY=http://px:3128" in apt[0] and "DEBIAN_FRONTEND=noninteractive" in apt[0]
    assert ["sudo", "-n", "setcap", "cap_sys_ptrace+ep", _cap_dst(box, "gdb")] in rn.argvs
    _no_unsafe_sudo(rn)
    # no package lists: apt-get update first (same privilege), and its failure is copies-no-setcap with the cause
    for f in glob.glob(str(box.tmp / "lists" / "*")):
        os.remove(f)
    found = TOOLS4 | {"sudo", "apt-get"}
    rn = Runner(lambda a: (100, "Temporary failure resolving 'archive.ubuntu.com'", False) if "apt-get" in a
                else (0, "", False))
    res, _ = run(box, found, rn, euid=1000, env=dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "libcap2")))
    assert r(res, "cap-copies") == ("failed", "copies-no-setcap")
    assert "libcap2-bin" in res["tools"]["cap-copies"]["detail"]
    assert [av[-1] for av in rn.argvs if "apt-get" in av] == ["update"]
    # the switch off: nothing is attempted
    rn = Runner()
    res, _ = run(box, found, rn, euid=1000, env=dict(box.env, LAIATH_DBG_AUTOINSTALL="0"))
    assert r(res, "cap-copies") == ("disabled", "disabled") and rn.calls == []


def test_cap_copies_reserve_after_slow_pip(box):
    """V10 (141.43): py-spy the only missing tool, PyPI unreachable so pip runs to its timeout; the install phase
    stops COPY_RESERVE short of the cap, so the cap-copies step still runs and installs the gdb / eu-stack copies."""
    box.set_status(eff=False, bnd=True)
    found = {"gdb", "eu-stack", "ps", "sudo", "setcap", "getcap"}
    clock = Clock()
    pip_to = []

    def rn_fn(argv, env, timeout):
        if "install" in argv and "py-spy" in argv and "pip" in argv:
            pip_to.append(timeout)
            clock.t += timeout
            return -1, "", True
        return 0, "", False

    calls = []

    def runner(argv, env, timeout):
        calls.append(list(argv))
        return rn_fn(list(argv), env, timeout)

    res = ai.ensure(60, platform="linux", runner=runner, env=box.env, which=make_which(found), euid=1000, clock=clock)
    assert pip_to == [60 - ai.COPY_RESERVE], pip_to
    assert r(res, "py-spy") == ("failed", "timeout")
    assert r(res, "cap-copies") == ("installed", "-"), res["tools"]["cap-copies"]
    assert ["sudo", "-n", "setcap", "cap_sys_ptrace+ep", _cap_dst(box, "gdb")] in calls
    assert ["sudo", "-n", "setcap", "cap_sys_ptrace+ep", _cap_dst(box, "eu-stack")] in calls
    # CapEff already has the capability: no reserve, pip gets the whole cap
    box.set_status(eff=True, bnd=True)
    clock.t, pip_to[:] = 0.0, []
    res = ai.ensure(60, platform="linux", runner=runner, which=make_which(found), euid=1000, clock=clock,
                    env=dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "eff")))
    assert pip_to == [60] and r(res, "cap-copies") == ("skipped", "cap-eff")


def test_default_proxy_fallback(box, monkeypatch):
    """No *_proxy in the env: pip gets DEFAULT_PROXY for http and https; an env proxy wins."""
    assert ai.DEFAULT_PROXY == ""  # the fixture cleared it
    monkeypatch.setattr(ai, "DEFAULT_PROXY", "http://<proxy-host>:<port>")
    found = {"gdb", "eu-stack", "ps"}
    rn = Runner()
    run(box, found, rn, euid=1000)
    pip = [c for c in rn.calls if "pip" in c[0] and "install" in c[0]]
    assert len(pip) == 1, rn.argvs
    px = "http://<proxy-host>:<port>"
    assert _proxy_names(pip[0][1]) == {"HTTP_PROXY": px, "http_proxy": px, "HTTPS_PROXY": px, "https_proxy": px}
    rn = Runner()
    run(box, found, rn, euid=1000, env=dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "envpx"),
                                           https_proxy="http://px:3128"))
    pip = [c for c in rn.calls if "pip" in c[0] and "install" in c[0]]
    assert _proxy_names(pip[0][1])["HTTP_PROXY"] == "http://px:3128"


# ---------------------------------------------------------------- reasons (K4, RT-06)

@pytest.mark.parametrize("out,timed_out,reason", [
    ("Err:1 http://archive.ubuntu.com Temporary failure in name resolution", False, "network"),
    ("E: Could not resolve 'archive.ubuntu.com'", False, "network"),
    ("<urlopen error [Errno 11001] getaddrinfo failed>", False, "network"),
    ("https://download.sysinternals.com/files/Procdump.zip (<urlopen error [WinError 11001] getaddrinfo failed>)",
     False, "network"),
    ("ProxyError('Cannot connect to proxy.', NewConnectionError('x'))", False, "network"),
    ("WARNING: Could not fetch URL https://pypi.org/simple/py-spy/: connection error: HTTPSConnectionPool", False,
     "network"),
    ("[WinError 10061] No connection could be made because the target machine actively refused it", False, "network"),
    ("curl: (7) Connection refused", False, "network"),
    ("", True, "timeout"),
    ("https://x (The read operation timed out)", False, "timeout"),
    ("https://x (deadline 120s exceeded)", False, "timeout"),
    ("E: Sub-process /usr/bin/dpkg returned an error code (1)", False, "install-failed"),
    ("", False, "install-failed"),
])
def test_classify_table(out, timed_out, reason):
    assert ai._classify(out, timed_out) == reason


def test_reason_table(box):
    box.lists()
    cases = [((100, "Temporary failure in name resolution", False), "network"),
             ((100, "WinError 11001 getaddrinfo failed", False), "network"),
             ((1, "ProxyError: Cannot connect to proxy", False), "network"),
             ((1, "[WinError 10061] refused", False), "network"),
             ((1, "pip -vv: Could not fetch URL: connection error: x", False), "network"),
             ((1, "urlopen error foo", False), "network"),
             ((-1, "", True), "timeout"),
             ((1, "operation timed out", False), "timeout"),
             ((2, "boom", False), "install-failed")]
    for i, (ret, reason) in enumerate(cases):
        env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / ("rt%d" % i)))
        res, _ = run(box, {"apt-get", "eu-stack", "ps", "py-spy"}, Runner(lambda a, ret=ret: ret), env=env)
        assert r(res, "gdb") == ("failed", reason), (ret, res["tools"]["gdb"])
    # exit 0 but the tool is still unresolved
    env = dict(box.env, LAIATH_CACHE_DIR=str(box.tmp / "nf"))
    res, _ = run(box, {"apt-get", "eu-stack", "ps", "py-spy"}, Runner(), env=env)
    assert r(res, "gdb") == ("failed", "not-found-after-install")
    # Windows tails through the Windows branch (installers stubbed)
    class Boom(Exception):
        pass

    for i, (exc, reason) in enumerate([("urlopen error [WinError 11001] getaddrinfo failed", "network"),
                                       ("deadline 120s exceeded", "timeout"),
                                       ("something else", "install-failed")]):
        stub = type(sys)("install_tools_windows")
        stub.install_procdump = lambda timeout=None, tooldir=None, e=exc: (_ for _ in ()).throw(Boom(e))
        stub.install_pyspy = lambda timeout=None, runner=None: None
        stub.install_cdb = lambda timeout=None, runner=None, proxy=None: None
        sys.modules["install_tools_windows"] = stub
        try:
            env = {"LOCALAPPDATA": str(box.tmp / ("w%d" % i)), "LAIATH_CACHE_DIR": str(box.tmp / ("wc%d" % i))}
            res = ai.ensure(300, platform="win32", runner=Runner(), env=env,
                            which=make_which({"py-spy", "cdb"}))
        finally:
            del sys.modules["install_tools_windows"]
        assert r(res, "procdump") == ("failed", reason), res["tools"]["procdump"]


# ---------------------------------------------------------------- Windows branch (DA-8)

def test_windows_branch(box, monkeypatch):
    import capture_windows
    events = []
    found = set()
    clock = Clock()

    class Appx:
        def cache_clear(self):
            events.append("cache_clear")

    monkeypatch.setattr(capture_windows, "_appx_windbg_dirs", Appx())
    stub = type(sys)("install_tools_windows")

    def procdump(timeout=None, tooldir=None):
        events.append(("procdump", timeout, tooldir))
        found.add("procdump")

    def pyspy(timeout=None, runner=None):
        events.append(("py-spy", timeout))
        rc = runner([sys.executable, "-m", "pip", "install", "py-spy"], {}, timeout)
        found.add("py-spy")
        return rc

    proxies = []

    def cdb(timeout=None, runner=None, proxy=None):
        events.append(("cdb", timeout))
        proxies.append(proxy)
        rc = runner(["winget", "install", "--id", "Microsoft.WinDbg", "--scope", "user"], {}, timeout)
        found.add("cdb")
        return rc

    stub.install_procdump, stub.install_pyspy, stub.install_cdb = procdump, pyspy, cdb
    monkeypatch.setitem(sys.modules, "install_tools_windows", stub)
    rn = Runner(clock=clock, secs=10)
    env = {"LOCALAPPDATA": str(box.tmp / "local"), "LAIATH_CACHE_DIR": str(box.tmp / "local"), "HTTPS_PROXY": "http://px:3128"}
    res = ai.ensure(300, platform="win32", runner=rn, env=env, clock=clock, which=make_which(found))
    assert proxies == ["http://px:3128"]                          # the https proxy reaches install_cdb
    assert [r(res, t) for t in ("procdump", "py-spy", "cdb")] == [("installed", "-")] * 3
    assert events[0][:2] == ("procdump", 120)
    assert events[1] == ("py-spy", 120)
    assert events[2] == ("cdb", 240)
    assert events.index("cache_clear") > events.index(("cdb", 240))
    assert all("Python.Python" not in a for av in rn.argvs for a in av)
    assert len(rn.calls) == 2
    assert rn.calls[0][1]["https_proxy"] == "http://px:3128"      # mirrored env reaches the installer runner
    assert rn.calls[0][2] <= 120 and rn.calls[1][2] <= 240        # runner timeout capped by the step timeout
    mdir = box.tmp / "local" / "dbgtools" / "autoinstall"
    assert sorted(p.name for p in mdir.iterdir()) == ["cdb.json", "procdump.json", "py-spy.json"]
    # second call: the finished markers are not a skip, the installers run again
    events.clear()
    found.clear()
    res = ai.ensure(300, platform="win32", runner=rn, env=env, clock=clock, which=make_which(found))
    assert [r(res, t) for t in ("procdump", "py-spy", "cdb")] == [("installed", "-")] * 3 and events


def test_windows_branch_failures(box, monkeypatch):
    import capture_windows
    monkeypatch.setattr(capture_windows, "_appx_windbg_dirs", type("A", (), {"cache_clear": lambda s: None})())
    stub = type(sys)("install_tools_windows")
    stub.install_procdump = lambda timeout=None, tooldir=None: None            # no error, tool stays missing
    stub.install_pyspy = lambda timeout=None, runner=None: runner(
        ["pip"], {}, timeout)
    stub.install_cdb = lambda timeout=None, runner=None, proxy=None: runner(["winget"], {}, timeout)
    monkeypatch.setitem(sys.modules, "install_tools_windows", stub)
    outs = {"pip": (1, "ProxyError: Cannot connect to proxy", False), "winget": (-1, "", True)}
    rn = Runner(lambda a: outs[a[0]])
    env = {"LOCALAPPDATA": str(box.tmp / "wf"), "LAIATH_CACHE_DIR": str(box.tmp / "wf")}
    res = ai.ensure(300, platform="win32", runner=rn, env=env, which=make_which(set()))
    assert r(res, "procdump") == ("failed", "not-found-after-install")
    assert r(res, "py-spy") == ("failed", "network")
    assert r(res, "cdb") == ("failed", "timeout")


# ---------------------------------------------------------------- run_capped (K4, RT-10)

def _alive(pid):
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH", "/FO", "CSV"], capture_output=True,
                             text=True, timeout=30).stdout
        return '"%d"' % pid in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_run_capped_tree_kill():
    script = ("import os, subprocess, sys, time\n"
              "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              "print('child=%d grand=%d' % (os.getpid(), g.pid), flush=True)\n"
              "time.sleep(60)\n")
    t0 = time.monotonic()
    rc, out, timed_out = ai.run_capped([sys.executable, "-c", script], dict(os.environ), 6)
    took = time.monotonic() - t0
    assert timed_out is True
    assert took < 6 + 6, took
    words = dict(w.split("=") for w in out.split() if "=" in w)
    child, grand = int(words["child"]), int(words["grand"])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and (_alive(child) or _alive(grand)):
        time.sleep(0.2)
    assert not _alive(child) and not _alive(grand)


def test_run_capped_normal_exit_and_missing_binary():
    rc, out, to = ai.run_capped([sys.executable, "-c", "import sys; print('hi'); sys.exit(3)"], dict(os.environ), 30)
    assert (rc, to) == (3, False) and "hi" in out
    rc, out, to = ai.run_capped(["definitely-not-a-binary-xyz"], dict(os.environ), 5)
    assert rc == 127 and to is False


# ---------------------------------------------------------------- docs

def test_skill_doc():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    for needle in ("LAIATH_DBG_AUTOINSTALL", "LAIATH_DBG_INSTALL_CAP", "dbgtools/autoinstall", "LAIATH_CACHE_DIR",
                   "disabled", "marker", "no-marker", "budget", "timeout", "network", "install-failed",
                   "not-found-after-install", "no-root", "no-package-manager", "no-pip"):
        assert needle in text, needle
