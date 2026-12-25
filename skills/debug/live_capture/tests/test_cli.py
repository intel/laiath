# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CLI, target selection, safety and preflight tests of proc_snapshot / capture_linux.

Everything runs on a fake /proc tree (env LAIATH_PROC_ROOT) and fake runners / Popen, so no process
is spawned and no debugger is touched: the suite runs on Windows too.
"""
import itertools
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import autoinstall
import capture_linux as cl
import proc_snapshot as ps
import stacks

TAG = b"LAIATH_CASE_TAG="


@pytest.fixture(autouse=True)
def _no_real_install(monkeypatch):
    """No test here may reach the real installer: the switch is off (the new tests also replace `ensure`)."""
    monkeypatch.setenv("LAIATH_DBG_AUTOINSTALL", "0")


def mkproc(root, pid, ppid, start, comm, cmdline=None, environ=None, state="S", threads=None, stat_comm=None):
    """Write one fake /proc/<pid> (plain files only; no exe symlink)."""
    d = Path(root) / str(pid)
    d.mkdir(parents=True, exist_ok=True)

    def stat(p, st, name):
        fields = [str(p), "(%s)" % name, st, str(ppid)] + ["0"] * 17 + [str(start)] + ["0"] * 5
        return " ".join(fields)

    (d / "stat").write_text(stat(pid, state, stat_comm or comm))
    (d / "comm").write_text(comm + "\n")
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in (cmdline or [comm])) + b"\0")
    if environ is not None:
        (d / "environ").write_bytes(b"\0".join(environ) + (b"\0" if environ else b""))
    for tid, st in (threads or {}).items():
        t = d / "task" / str(tid)
        t.mkdir(parents=True, exist_ok=True)
        (t / "stat").write_text(stat(tid, st, comm))
        (t / "comm").write_text(comm + "\n")
        (t / "wchan").write_text("0\n")


def last_line(capsys):
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines and lines[-1].startswith("LIVE-CAPTURE "), lines[-3:]
    return dict(kv.split("=", 1) for kv in lines[-1].split()[1:])


def pids(targets):
    return [t.pid for t in targets]


def P(pid, ppid, start, image, cmdline=()):
    return {"pid": pid, "ppid": ppid, "start": start, "image": image, "cmdline": list(cmdline),
            "exe": "", "environ": None}


# -------------------------------------------------------- target selection

def test_target_selection(tmp_path, monkeypatch, capsys):
    root = tmp_path / "proc"
    tagged = [TAG + b"t1", b"PATH=/x"]
    # tree: driver 100 -> laiath 101 -> worker 102; foreign laiath 200
    mkproc(root, 100, 1, 10, "python", environ=[], stat_comm="py) (x")
    mkproc(root, 101, 100, 11, "laiath-api", environ=[])
    mkproc(root, 102, 101, 12, "worker", environ=[])
    mkproc(root, 200, 1, 5, "laiath-api", environ=[])
    # shells and wrappers are skipped but their children are walked
    mkproc(root, 300, 1, 20, "bash", environ=[])
    mkproc(root, 301, 300, 21, "laiath-api", environ=[])
    mkproc(root, 302, 300, 22, "sleep", environ=[])
    mkproc(root, 303, 300, 23, "timeout", environ=[])
    # case tag: tagged driver, env -i child (empty environ), foreign untagged / other tag
    mkproc(root, 400, 1, 30, "python", environ=tagged)
    mkproc(root, 401, 400, 31, "laiath-api", environ=[])
    mkproc(root, 500, 1, 32, "laiath-api", environ=[b"PATH=/x"])
    mkproc(root, 501, 1, 33, "laiath-api", environ=[TAG + b"other"])
    mkproc(root, 600, 1, 40, "driver", environ=[])  # pidfile root, no tag in its environment
    mkproc(root, 601, 600, 41, "laiath-api", environ=[])
    procs = ps.list_processes_linux(str(root))
    assert procs[100]["ppid"] == 1 and procs[100]["start"] == 10  # comm with ')' parsed

    t, missed = ps.select_targets(procs, tree=100, self_pid=-1)
    assert pids(t) == [101, 100, 102] and missed == []  # laiath image first, 200 never
    assert t[0].is_python is False and t[1].is_python is True
    assert pids(ps.select_targets(procs, tree=300, self_pid=-1)[0]) == [301]  # bash/sleep/timeout skipped

    assert sorted(pids(ps.select_targets(procs, tag="t1", self_pid=-1)[0])) == [400, 401]
    t, _ = ps.select_targets(procs, tag="t1", pidfile_pids=[600], self_pid=-1)
    assert sorted(pids(t)) == [400, 401, 600, 601]
    assert not {200, 500, 501} & set(pids(t))
    assert pids(ps.select_targets(procs, tag="t1", self_pid=400)[0]) == [401]  # never itself

    # pid reuse: a child that started before its parent is not adopted
    mkproc(root, 700, 1, 50, "python", environ=[TAG + b"t2"])
    mkproc(root, 701, 700, 40, "laiath-api", environ=[])
    mkproc(root, 702, 700, 51, "laiath-api", environ=[])
    procs = ps.list_processes_linux(str(root))
    assert sorted(pids(ps.select_targets(procs, tag="t2", self_pid=-1)[0])) == [700, 702]

    # the harness _leader python is skipped like a shell; a plain validation_status run is not
    mkproc(root, 800, 1, 60, "python", cmdline=["python", "/r/validation_status.py", "_leader", "x"],
           environ=[TAG + b"t3"])
    mkproc(root, 801, 800, 61, "laiath-api", environ=[])
    mkproc(root, 802, 800, 62, "python", cmdline=["python", "/r/validation_status.py", "run"], environ=[])
    procs = ps.list_processes_linux(str(root))
    assert sorted(pids(ps.select_targets(procs, tag="t3", self_pid=-1)[0])) == [801, 802]

    # cap: at most 6 targets, laiath first, the rest in targets_missed
    for i in range(7):
        mkproc(root, 900 + i, 1, 70, "worker%d" % i, environ=[TAG + b"t4"])
    mkproc(root, 907, 1, 70, "laiath-api", environ=[TAG + b"t4"])
    procs = ps.list_processes_linux(str(root))
    t, missed = ps.select_targets(procs, tag="t4", self_pid=-1)
    assert len(t) == 6 and t[0].pid == 907
    assert len(missed) == 2 and {m["reason"] for m in missed} == {"cap"}

    # Windows table (no environ): tree = root + descendants; start-time rule; orphan listed, not selected
    table = {p["pid"]: p for p in [
        P(900, 1, 100, "driver.exe"), P(901, 900, 101, "laiath-api.exe"),
        P(902, 900, 99, "laiath-api.exe"),            # started before its parent: reused pid
        P(950, 777, 102, "laiath-api.exe"),            # parent gone, started after the root: orphan
        P(960, 778, 50, "laiath-api.exe"),             # parent gone but older than the root
        P(970, 779, 103, "notepad.exe")]}
    for kw in ({"tree": 900}, {"tag": "x", "pidfile_pids": [900]}):
        t, missed = ps.select_targets(table, windows=True, self_pid=-1, **kw)
        assert sorted(pids(t)) == [900, 901]
        assert missed == [{"pid": 950, "image": "laiath-api.exe", "reason": "orphan-parent-gone"}]

    # no own target -> exit 4, reason no-own-target, still one LIVE-CAPTURE line
    assert ps.select_targets(procs, tree=424242, self_pid=-1) == ([], [])
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    for sel in (["--tree", "424242"], ["--case-tag", "nomatch"]):
        out = tmp_path / ("refused" + sel[1])
        assert ps.main(["hang"] + sel + ["--out", str(out)]) == 4
        kv = last_line(capsys)
        assert (kv["kind"], kv["status"], kv["reason"]) == ("hang", "refused", "no-own-target")
        assert json.loads((out / "summary.json").read_text())["status"] == "refused"


# ------------------------------------------------- debugger never killed

GDB_TEXT = (
    '[New LWP 1235]\n\nThread 2 (Thread 0x7f (LWP 1235) "w"):\n'
    "#0  0x00007f in futex_wait () from /lib/libc.so.6\n#1  0x00007f in start_thread () from /lib/libc.so.6\n\n"
    'Thread 1 (Thread 0x7e (LWP 1234) "hello"):\n'
    "#0  0x00007f in poll () from /lib/libc.so.6\n#1  0x000001 in main () at hello.rs:12\n"
    "[Inferior 1 (process 1234) detached]\n")


class FakeRunner:
    def __init__(self, script):
        self.script, self.calls = script, []

    def __call__(self, argv, env, timeout):
        self.calls.append((list(argv), dict(env or {}), timeout))
        return self.script(argv)


def test_debugger_interrupted_never_killed(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    mkproc(root, 1234, 1, 5, "hello", threads={1234: "T", 1235: "S"})
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    target = stacks.Target(1234, "hello", [], False)
    pf = {"mode": "plain", "reason": "-", "chain": [["gdb", "/usr/bin/gdb"], ["eu-stack", "/usr/bin/eu-stack"]],
          "pyspy": None}

    def stuck(argv):  # the fake gdb outlives --attach-timeout
        return (None, b"Attaching to process 1234\n") if "/usr/bin/gdb" in argv else (0, b"")

    runner = FakeRunner(stuck)
    res = cl.hang([target], str(tmp_path / "out"), 1, 0, 90, False, attach_timeout=0.2, runner=runner,
                  sleep=lambda s: None, pf=pf)[0]
    gdb_argv = [c[0] for c in runner.calls if "/usr/bin/gdb" in c[0]]
    assert len(gdb_argv) == 1
    assert gdb_argv[0][:5] == ["timeout", "-s", "INT", "0.2", "/usr/bin/gdb"]
    assert "-batch" in gdb_argv[0] and "-nx" in gdb_argv[0]
    assert runner.calls[0][1].get("INTELGT_AUTO_ATTACH_DISABLE") == "1"
    flat = [a for c in runner.calls for a in c[0]]
    assert not {"-9", "-KILL", "-TERM", "KILL", "TERM", "SIGKILL", "SIGTERM", "-s9"} & set(flat)
    assert ["kill", "-CONT", "1234"] in [c[0] for c in runner.calls]  # T-state thread resumed
    assert res["resumed"] is True
    assert (res["attach"], res["attach_reason"]) == ("failed", "debugger-stuck")
    assert not any("/usr/bin/eu-stack" in c[0] for c in runner.calls)  # a stuck debugger ends the target
    assert (tmp_path / "out" / "s0-1234.proc.txt").read_text().count("== tid") == 2  # /proc evidence kept
    # the capture modules never send a kill signal to a debugger
    for mod in (cl, ps):
        src = Path(mod.__file__).read_text()
        assert "SIGKILL" not in src and "SIGTERM" not in src and ".kill(" not in src

    # a failed attach is judged from the text, not the exit code (gdb rc 0 on ptrace failure)
    denied = FakeRunner(lambda argv: (0, b"ptrace: Operation not permitted.\nNo threads.\n"))
    res = cl.hang([target], str(tmp_path / "out2"), 1, 0, 90, False, runner=denied, sleep=lambda s: None,
                  pf=pf)[0]
    assert res["attach"] == "failed" and res["attach_reason"] == "attach-denied"
    assert [c[0][4] for c in denied.calls if c[0][0] == "timeout"] == ["/usr/bin/gdb", "/usr/bin/eu-stack"]

    # a good attach: threads grouped and classified, file:line kept in the per-thread top
    ok = FakeRunner(lambda argv: (0, GDB_TEXT.encode()))
    res = cl.hang([target], str(tmp_path / "out3"), 1, 0, 90, False, runner=ok, sleep=lambda s: None, pf=pf)[0]
    assert res["attach"] == "ok" and res["method"] == "gdb"
    by_tid = {t["tid"]: t for t in res["threads"]}
    assert by_tid["1235"]["class"] == "blocked"
    assert "main at hello.rs:12" in by_tid["1234"]["top"]
    assert sum(g["count"] for g in res["groups"]) == 2


# ------------------------------------------------- crash once + exit codes

def test_crash_once_and_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setattr(ps, "_clock", lambda: 0.0)  # elapsed_s of the (switched-off) installer probe is 0, not host time
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(tmp_path / "noproc"))
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/gdb" if n == "gdb" else None)
    segv = (b"Program received signal SIGSEGV, Segmentation fault.\n#0  0x1 in crash_fn () at c.rs:3\n"
            b'\nThread 1 (Thread 0x1 (LWP 5) "c"):\n#0  0x1 in crash_fn () at c.rs:3\n#1  0x2 in main () at c.rs:9\n'
            b"[Inferior 1 (process 5) killed]\n")
    calls, outputs = [], {}

    def fake(argv, env, timeout):
        calls.append((list(argv), dict(env)))
        return 0, outputs["next"]

    monkeypatch.setattr(cl, "_default_runner", fake)

    # exit 0: crash captured; argv and env carry the safety settings
    outputs["next"] = segv
    out1 = tmp_path / "c1"
    assert ps.main(["crash", "--out", str(out1), "--throw", "--", "/bin/prog", "av"]) == 0
    kv = last_line(capsys)
    assert (kv["kind"], kv["status"], kv["dir"]) == ("crash", "ok", str(out1))
    argv, env = calls[0]
    assert argv[:4] == ["timeout", "-s", "INT", "90"]
    assert "catch throw" in argv and "run" in argv and argv[-3:] == ["--args", "/bin/prog", "av"]
    assert "ulimit -c 0" in argv[argv.index("-c") + 1]
    assert env["RUST_BACKTRACE"] == "1"
    summary = json.loads((out1 / "summary.json").read_text())
    assert summary["targets"][0]["image"] == "prog" and (out1 / "crash.gdb.txt").is_file()

    # exit 4: a second crash run on the same --out is refused and runs nothing
    assert ps.main(["crash", "--out", str(out1), "--", "/bin/prog", "av"]) == 4
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("refused", "crash-once") and len(calls) == 1

    # exit 0 with status none: the process exited without a crash
    outputs["next"] = b"[Inferior 1 (process 5) exited normally]\n"
    assert ps.main(["crash", "--out", str(tmp_path / "c2"), "--", "/bin/prog"]) == 0
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("none", "no-crash")

    # exit 3: the capture tool itself failed
    outputs["next"] = b"gdb: internal error\n"
    assert ps.main(["crash", "--out", str(tmp_path / "c3"), "--", "/bin/prog"]) == 3
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("failed", "gdb-failed")

    # hang: ok 0, attach failed 3, budget 3 (platform bodies faked, selection real)
    root = tmp_path / "proc"
    mkproc(root, 10, 1, 5, "laiath-api", environ=[TAG + b"tx"])
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setattr(cl, "preflight", lambda **kw: {"status": "ok", "reason": "-", "mode": "plain"})
    base = {"pid": 10, "image": "laiath-api", "method": "gdb", "attach": "ok", "attach_reason": "-",
            "threads": [], "groups": []}
    for i, (res, rc, status, reason) in enumerate([
            (dict(base), 0, "ok", "-"),
            (dict(base, attach="failed", attach_reason="attach-denied"), 3, "partial",
             "attach-failed/attach-denied"),
            (dict(base, budget_hit=True), 3, "partial", "budget")]):
        monkeypatch.setattr(cl, "hang", lambda *a, _r=res, **kw: [_r])
        out = tmp_path / ("h%d" % i)
        assert ps.main(["hang", "--case-tag", "tx", "--out", str(out)]) == rc
        kv = last_line(capsys)
        assert (kv["kind"], kv["status"], kv["reason"]) == ("hang", status, reason)
        assert kv["summary"] == "%s/summary.json" % out and (out / "summary.md").is_file()

    # exit 2: usage errors print the usage line first-class
    for bad in ([], ["hang", "--out", "x"], ["crash", "--out", "x"], ["launch", "--case-tag", "t"]):
        with pytest.raises(SystemExit) as e:
            ps.main(bad)
        assert e.value.code == 2
        kv = last_line(capsys)
        assert (kv["kind"], kv["status"], kv["reason"], kv["dir"]) == ("usage", "failed", "usage", "-")

    # an uncaught exception still ends with one LIVE-CAPTURE line, exit 3
    monkeypatch.setattr(cl, "preflight", lambda **kw: 1 / 0)
    assert ps.main(["crash", "--out", str(tmp_path / "boom"), "--", "/bin/prog"]) == 3
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("failed", "internal-error")


# ------------------------------------------------------------- preflight

def mkself(root, cap_eff, cap_bnd, nnp=0, pid1="docker-init", scope="1"):
    root = Path(root)
    (root / "self").mkdir(parents=True, exist_ok=True)
    (root / "self" / "status").write_text(
        "Name:\tx\nNoNewPrivs:\t%d\nCapBnd:\t%016x\nCapEff:\t%016x\n" % (nnp, cap_bnd, cap_eff))
    (root / "1").mkdir(exist_ok=True)
    (root / "1" / "comm").write_text(pid1 + "\n")
    (root / "sys" / "kernel" / "yama").mkdir(parents=True, exist_ok=True)
    (root / "sys" / "kernel" / "yama" / "ptrace_scope").write_text(scope + "\n")


def test_preflight_linux_caps(tmp_path, monkeypatch, capsys):
    root, cap = tmp_path / "proc", tmp_path / "cap"
    cap.mkdir()
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setenv("LAIATH_CAP_DIR", str(cap))
    BIT = 1 << 19
    all_tools = lambda n: "/usr/bin/" + n

    mkself(root, BIT, BIT)  # CapEff: plain tools
    pf = cl.preflight(which=all_tools)
    assert (pf["mode"], pf["status"], pf["reason"]) == ("plain", "ok", "-")
    assert pf["chain"][0] == ["gdb", "/usr/bin/gdb"] and pf["ptrace_scope"] == "1"
    assert [c[0] for c in pf["chain"]] == ["gdb", "gdb-oneapi", "eu-stack"]

    mkself(root, 0, BIT)  # CapBnd only, no copies: proc-only
    pf = cl.preflight(which=all_tools)
    assert (pf["mode"], pf["status"], pf["reason"], pf["chain"]) == ("proc-only", "partial", "no-cap-sys-ptrace", [])

    for n in ("gdb", "eu-stack"):  # CapBnd only with cap copies: copies
        (cap / n).write_text("x")
    pf = cl.preflight(which=all_tools)
    assert pf["mode"] == "cap-copies" and pf["status"] == "ok"
    assert pf["chain"][0] == ["gdb", str(cap / "gdb")]
    assert pf["chain"][-1] == ["eu-stack", str(cap / "eu-stack")]

    mkself(root, 0, BIT, nnp=1)  # no_new_privs: file caps cannot be gained -> proc-only
    pf = cl.preflight(which=all_tools)
    assert (pf["mode"], pf["reason"], pf["chain"]) == ("proc-only", "no-new-privs", [])
    assert pf["no_new_privs"] is True

    mkself(root, 0, 0)  # no cap in the bounding set
    assert cl.preflight(which=all_tools)["reason"] == "no-cap-sys-ptrace"

    mkself(root, BIT, BIT, pid1="bash")  # PID 1 is not an init
    pf = cl.preflight(which=all_tools)
    assert pf["init"] == "missing" and "init=missing" in pf["warnings"]
    mkself(root, BIT, BIT, pid1="tini")
    assert cl.preflight(which=all_tools)["warnings"] == []

    # missing gdb -> gdb-oneapi -> eu-stack
    for n in ("gdb", "eu-stack"):
        (cap / n).unlink()
    pf = cl.preflight(which=lambda n: None if n == "gdb" else "/usr/bin/" + n)
    assert pf["chain"][0] == ["gdb-oneapi", "/usr/bin/gdb-oneapi"]
    pf = cl.preflight(which=lambda n: "/usr/bin/eu-stack" if n == "eu-stack" else None)
    assert pf["chain"] == [["eu-stack", "/usr/bin/eu-stack"]]
    pf = cl.preflight(which=lambda n: None)
    assert pf["status"] == "partial" and pf["reason"] == "no-tool"

    # CLI: --json carries the cap dir; partial -> exit 3 with the reason on the last line
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setattr(shutil, "which", lambda n: None)
    mkself(root, 0, 0)
    assert ps.main(["preflight", "--json"]) == 3
    captured = capsys.readouterr().out
    assert json.dumps(str(cap))[1:-1] in captured and "no-cap-sys-ptrace" in captured
    kv = dict(x.split("=", 1) for x in captured.strip().splitlines()[-1].split()[1:])
    assert (kv["kind"], kv["status"], kv["reason"]) == ("preflight", "partial", "no-cap-sys-ptrace")


# ---------------------------------------------------------------- launch

def test_launch_pidfile(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LAIATH_CASE_PID_DIR", str(tmp_path))
    counter = itertools.count(4321)
    calls = []

    class FakePopen:  # no wait / communicate: launch must not block
        def __init__(self, argv, **kw):
            calls.append((argv, kw))
            self.pid = next(counter)

    monkeypatch.setattr(ps.subprocess, "Popen", FakePopen)
    log = tmp_path / "srv.log"
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    assert ps.main(["launch", "--case-tag", "t1-ab", "--log", str(log), "--", "server", "--x", "1"]) == 0
    kv = last_line(capsys)
    assert kv == {"kind": "launch", "status": "ok", "dir": "-", "summary": "-", "reason": "-", "pid": "4321"}
    argv, kw = calls[0]
    assert argv == ["server", "--x", "1"]
    assert kw["env"]["LAIATH_CASE_TAG"] == "t1-ab" and kw["start_new_session"] is True
    assert kw["stdin"] is subprocess.DEVNULL and kw["stderr"] is subprocess.STDOUT
    pidfile = tmp_path / "laiath-case-t1-ab.pid"
    assert pidfile.read_text() == "4321 -\n"
    assert ps.main(["launch", "--case-tag", "t1-ab", "--log", str(log), "--", "server"]) == 0
    assert pidfile.read_text() == "4321 -\n4322 -\n"  # several launches under one tag
    assert ps.read_pidfile("t1-ab") == [4321, 4322]
    capsys.readouterr()

    monkeypatch.setattr(ps, "PLATFORM", "windows")
    assert ps.main(["launch", "--case-tag", "w1", "--log", str(log), "--", "srv.exe"]) == 0
    kv = last_line(capsys)
    assert kv["pid"] == "4323"
    assert (tmp_path / "laiath-case-w1.pid").read_text() == "4323 4323\n"
    assert calls[-1][1]["creationflags"] == 0x200 and "start_new_session" not in calls[-1][1]

    def boom(argv, **kw):
        raise OSError("no such file")

    monkeypatch.setattr(ps.subprocess, "Popen", boom)
    assert ps.main(["launch", "--case-tag", "t9", "--log", str(log), "--", "nothere"]) == 3
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("failed", "launch-error")
    assert not (tmp_path / "laiath-case-t9.pid").exists()

    with pytest.raises(SystemExit) as e:  # a tag that is not a safe file name
        ps.main(["launch", "--case-tag", "../x", "--log", str(log), "--", "server"])
    assert e.value.code == 2 and last_line(capsys)["kind"] == "usage"


def test_hang_server_log_tail(tmp_path):
    """plan C4: `hang --server-log FILE` parses and puts the file's last 64 KiB into the bundle dir."""
    log = tmp_path / "server.log"
    log.write_bytes(b"x" * 70000 + b"DEVICE_LOST tail\n")
    out = tmp_path / "out"
    out.mkdir()
    args = ps.build_parser().parse_args(["hang", "--case-tag", "T1", "--out", str(out), "--stdout-bundle",
                                         "--server-log", str(log)])
    ps._server_log_tail(args, str(out))
    tail = (out / "server-log-tail.txt").read_bytes()
    assert len(tail) == ps.SERVER_LOG_TAIL_BYTES and tail.endswith(b"DEVICE_LOST tail\n")
    args.server_log = str(tmp_path / "missing.log")
    (out / "server-log-tail.txt").unlink()
    ps._server_log_tail(args, str(out))
    assert not (out / "server-log-tail.txt").exists()


def test_server_log_tail_write_error_skipped(tmp_path):
    """an OSError writing server-log-tail.txt (here: the out path is a file) is skipped, not raised."""
    log = tmp_path / "server.log"
    log.write_bytes(b"tail\n")
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_bytes(b"")
    args = ps.build_parser().parse_args(["hang", "--case-tag", "T1", "--out", str(tmp_path), "--server-log", str(log)])
    ps._server_log_tail(args, str(not_a_dir))  # must not raise
    assert not_a_dir.read_bytes() == b""


def test_gpu_pids_from_summary(tmp_path, monkeypatch):
    """D19: `gpu --tree` of a dead server resolves no live pid; the join uses `targets[].pid` of the hang summary."""
    out = tmp_path / "cap"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps({"targets": [{"pid": 4242}, {"pid": 4243}]}))
    seen = {}

    class FakeGpuDump:
        @staticmethod
        def collect(since, pids, out_dir, host, interval=1):
            seen["pids"], seen["host"] = list(pids), host
            return {"status": "none"}

    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setattr(ps, "resolve_targets", lambda a: ([], []))
    monkeypatch.setattr(ps, "_mod", lambda name: FakeGpuDump)
    args = ps.build_parser().parse_args(["gpu", "--since", "1", "--tree", "9999", "--out", str(out)])
    assert ps.cmd_gpu(args, {"kind": "gpu", "emitted": False}) == 0
    assert seen["pids"] == [4242, 4243] and seen["host"]["targets"][0]["pid"] == 4242
    # no summary.json: no pids, never an error
    assert ps._summary_pids(str(tmp_path / "missing" / "summary.json")) == []


# ------------------------------------------------------------ auto-install

def _tool(result, reason="-", secs=0.0):
    return {"result": result, "reason": reason, "detail": "", "secs": secs}


class Rec:
    """Stands in for `autoinstall.ensure`: records the cap, optionally raises or runs a hook."""

    def __init__(self, tools=None, exc=None, hook=None):
        self.tools, self.exc, self.hook, self.calls = tools or {}, exc, hook, []

    def __call__(self, cap_s, **kw):
        self.calls.append(cap_s)
        if self.hook:
            self.hook()
        if self.exc:
            raise self.exc
        return {"enabled": True, "cap_s": cap_s, "elapsed_s": 0.0, "tools": dict(self.tools)}


def fake_elapsed(monkeypatch, secs):
    """`_autoinstall` reads its clock twice: t0 = 0, then `secs`."""
    it = itertools.chain([0.0], itertools.repeat(float(secs)))
    monkeypatch.setattr(ps, "_clock", lambda: next(it))


def hang_world(tmp_path, monkeypatch, seen):
    """Linux platform, one tagged process, fake `capture_linux.hang` that records the budget it gets."""
    root = tmp_path / "proc"
    mkproc(root, 10, 1, 5, "laiath-api", environ=[TAG + b"tx"])
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setattr(cl, "preflight", lambda **kw: {"status": "ok", "reason": "-", "mode": "plain"})
    res = {"pid": 10, "image": "laiath-api", "method": "gdb", "attach": "ok", "attach_reason": "-",
           "threads": [], "groups": []}

    def fake_hang(targets, out, samples, interval, budget, native, **kw):
        seen.append(budget)
        return [dict(res)]

    monkeypatch.setattr(cl, "hang", fake_hang)


def test_preflight_autoinstall_lines(tmp_path, monkeypatch, capsys):
    tools = {"gdb": _tool("installed", secs=2.5), "eu-stack": _tool("failed", "no-root"),
             "ps": _tool("present"), "py-spy": _tool("skipped", "marker")}
    rec = Rec(tools)
    monkeypatch.setattr(autoinstall, "ensure", rec)
    root, cap = tmp_path / "proc", tmp_path / "cap"
    cap.mkdir()
    mkself(root, 0, 0)
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setenv("LAIATH_CAP_DIR", str(cap))
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setattr(shutil, "which", lambda n: None)
    monkeypatch.delenv("LAIATH_DBG_INSTALL_CAP", raising=False)

    assert ps.main(["preflight", "--json"]) == 3
    assert rec.calls == [300.0]  # the preflight cap is LAIATH_DBG_INSTALL_CAP, default 300
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].startswith("LIVE-CAPTURE ")
    ai = [i for i, ln in enumerate(lines) if ln.startswith("AUTOINSTALL ")]
    assert [lines[i] for i in ai] == [
        "AUTOINSTALL tool=gdb result=installed reason=- secs=2.5",
        "AUTOINSTALL tool=eu-stack result=failed reason=no-root secs=0.0",
        "AUTOINSTALL tool=py-spy result=skipped reason=marker secs=0.0"]  # no line for the present ps
    assert max(ai) < len(lines) - 1
    first = lines.index("{")
    pf = json.loads("\n".join(lines[first:lines.index("}", first) + 1]))
    assert pf["autoinstall"]["tools"] == tools and pf["autoinstall"]["enabled"] is True

    # the hang summary carries the same dict at preflight.autoinstall
    seen = []
    hang_world(tmp_path, monkeypatch, seen)
    out = tmp_path / "h"
    assert ps.main(["hang", "--case-tag", "tx", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].startswith("LIVE-CAPTURE ") and sum(ln.startswith("AUTOINSTALL ") for ln in lines) == 3
    summary = json.loads((out / "summary.json").read_text())
    assert summary["preflight"]["autoinstall"]["tools"] == tools


def test_hang_cap_and_budget(tmp_path, monkeypatch, capsys):
    rec = Rec()
    monkeypatch.setattr(autoinstall, "ensure", rec)
    monkeypatch.delenv("LAIATH_DBG_INSTALL_CAP", raising=False)
    seen = []
    hang_world(tmp_path, monkeypatch, seen)

    # defaults: budget 90, attach 20 -> cap 60; 7.9 s spent -> the capture keeps 90 - 7
    fake_elapsed(monkeypatch, 7.9)
    assert ps.main(["hang", "--case-tag", "tx", "--out", str(tmp_path / "a")]) == 0
    assert rec.calls == [60] and seen == [83]
    summary = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert summary["preflight"]["autoinstall"]["elapsed_s"] == 7.9
    capsys.readouterr()

    # an ensure that raises: budget stays 90, capture status unchanged, error recorded
    monkeypatch.setattr(autoinstall, "ensure", Rec(exc=RuntimeError("boom")))
    monkeypatch.setattr(ps, "_clock", lambda: 0.0)
    assert ps.main(["hang", "--case-tag", "tx", "--out", str(tmp_path / "b")]) == 0
    assert seen == [83, 90]
    summary = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert "boom" in summary["preflight"]["autoinstall"]["error"]
    capsys.readouterr()

    # LAIATH_DBG_INSTALL_CAP lowers the cap; a tight budget leaves none; the reduced budget has a floor of 1
    monkeypatch.setattr(autoinstall, "ensure", rec)
    monkeypatch.setenv("LAIATH_DBG_INSTALL_CAP", "30")
    assert ps.main(["hang", "--case-tag", "tx", "--out", str(tmp_path / "c")]) == 0
    assert rec.calls[-1] == 30
    assert ps.main(["hang", "--case-tag", "tx", "--out", str(tmp_path / "d"), "--budget", "25"]) == 0
    assert rec.calls[-1] == 0 and seen[-1] == 25
    fake_elapsed(monkeypatch, 500)
    assert ps.main(["hang", "--case-tag", "tx", "--out", str(tmp_path / "e")]) == 0
    assert seen[-1] == 1


def test_hang_reason_token(tmp_path, monkeypatch, capsys):
    """C-REASON: attach-failed/<why>[:<prov>] on the LIVE-CAPTURE line and in summary.json; no spaces."""
    hang_world(tmp_path, monkeypatch, [])
    failed = {"pid": 10, "image": "laiath-api", "method": None, "attach": "failed",
              "attach_reason": "attach-denied", "threads": [], "groups": []}
    proc_only = {"status": "partial", "reason": "no-cap-sys-ptrace", "mode": "proc-only"}
    cases = [
        # (preflight, autoinstall tools, expected token)
        (proc_only, {"cap-copies": _tool("failed", "copies-no-sudo")},
         "attach-failed/no-cap-sys-ptrace:copies-no-sudo"),
        # the cap-copies step did not run: the failing tool's reason
        (proc_only, {"gdb": _tool("failed", "no-root"), "ps": _tool("present")},
         "attach-failed/no-cap-sys-ptrace:no-root"),
        # no autoinstall entry at all: the bare preflight reason
        (proc_only, {}, "attach-failed/no-cap-sys-ptrace"),
        (dict(proc_only, reason="no-new-privs"), {"cap-copies": _tool("failed", "copies-setcap-failed")},
         "attach-failed/no-new-privs:copies-setcap-failed"),
        # ptrace-denied attach under a plain preflight: the target's reason, no <prov>
        ({"status": "ok", "reason": "-", "mode": "plain"}, {"cap-copies": _tool("failed", "copies-no-sudo")},
         "attach-failed/attach-denied"),
    ]
    for i, (pf, tools, want) in enumerate(cases):
        monkeypatch.setattr(cl, "preflight", lambda _pf=pf, **kw: dict(_pf))
        monkeypatch.setattr(cl, "hang", lambda *a, **kw: [dict(failed)])
        monkeypatch.setattr(autoinstall, "ensure", Rec(tools))
        out = tmp_path / ("r%d" % i)
        assert ps.main(["hang", "--case-tag", "tx", "--out", str(out)]) == 3
        kv = last_line(capsys)
        assert (kv["status"], kv["reason"]) == ("partial", want) and " " not in want
        assert json.loads((out / "summary.json").read_text())["reason"] == want


CRASH_SEGV = (b"Program received signal SIGSEGV, Segmentation fault.\n#0  0x1 in crash_fn () at c.rs:3\n"
              b'\nThread 1 (Thread 0x1 (LWP 5) "c"):\n#0  0x1 in crash_fn () at c.rs:3\n'
              b"[Inferior 1 (process 5) killed]\n")


def crash_world(tmp_path, monkeypatch, have):
    """Linux crash path with a fake runner; `have` is the live map of tools `which` can see."""
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(tmp_path / "noproc"))
    monkeypatch.setenv("LAIATH_CAP_DIR", str(tmp_path / "nocap"))
    monkeypatch.setattr(cl.site, "getuserbase", lambda: str(tmp_path / "nouser"))
    monkeypatch.setattr(shutil, "which", lambda n: have.get(n))
    calls = []

    def fake(argv, env, timeout):
        calls.append((list(argv), timeout))
        return 0, CRASH_SEGV

    monkeypatch.setattr(cl, "_default_runner", fake)
    return calls


def test_crash_autoinstall(tmp_path, monkeypatch, capsys):
    have = {}
    calls = crash_world(tmp_path, monkeypatch, have)
    out = tmp_path / "c1"

    # nothing installed: the run still ends with its own `no-gdb` verdict, no debugger started
    rec = Rec()
    monkeypatch.setattr(autoinstall, "ensure", rec)
    assert ps.main(["crash", "--out", str(out), "--", "/bin/prog"]) == 3
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("failed", "no-gdb") and rec.calls == [60] and calls == []

    # the once-marker comes first: a refused second run never reaches ensure
    assert ps.main(["crash", "--out", str(out), "--", "/bin/prog"]) == 4
    assert rec.calls == [60]
    capsys.readouterr()

    # ensure makes gdb resolvable (after the marker exists) -> the crash uses it, with the reduced budget
    seen_marker = []

    def install_gdb():
        seen_marker.append((tmp_path / "c2" / "crash.started").is_file())
        have["gdb"] = "/usr/bin/gdb"

    rec = Rec({"gdb": _tool("installed", secs=3.0)}, hook=install_gdb)
    monkeypatch.setattr(autoinstall, "ensure", rec)
    fake_elapsed(monkeypatch, 7.9)
    assert ps.main(["crash", "--out", str(tmp_path / "c2"), "--", "/bin/prog"]) == 0
    kv = last_line(capsys)
    assert (kv["status"], kv["reason"]) == ("ok", "signal-SIGSEGV")
    assert seen_marker == [True] and rec.calls == [60]
    argv, timeout = calls[0]
    assert argv[:4] == ["timeout", "-s", "INT", "83"] and "/usr/bin/gdb" in argv
    assert timeout == 93
    summary = json.loads((tmp_path / "c2" / "summary.json").read_text())
    assert summary["preflight"]["autoinstall"]["tools"]["gdb"]["result"] == "installed"


def test_autoinstall_exception_never_fails(tmp_path, monkeypatch, capsys):
    crash_world(tmp_path, monkeypatch, {"gdb": "/usr/bin/gdb"})
    monkeypatch.setattr(autoinstall, "ensure", Rec({"gdb": _tool("present")}))
    assert ps.main(["crash", "--out", str(tmp_path / "ok"), "--", "/bin/prog"]) == 0
    good = last_line(capsys)
    monkeypatch.setattr(autoinstall, "ensure", Rec(exc=ValueError("installer exploded")))
    assert ps.main(["crash", "--out", str(tmp_path / "bad"), "--", "/bin/prog"]) == 0
    out = capsys.readouterr().out
    bad = dict(kv.split("=", 1) for kv in out.strip().splitlines()[-1].split()[1:])
    assert (bad["kind"], bad["status"], bad["reason"]) == (good["kind"], good["status"], good["reason"])
    assert "Traceback" not in out
    summary = json.loads((tmp_path / "bad" / "summary.json").read_text())
    assert "installer exploded" in summary["preflight"]["autoinstall"]["error"]
    assert summary["preflight"]["autoinstall"]["tools"] == {}


def test_no_autoinstall_other_cmds(tmp_path, monkeypatch, capsys):
    rec = Rec({"gdb": _tool("failed", "no-root")})
    monkeypatch.setattr(autoinstall, "ensure", rec)
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setenv("LAIATH_CASE_PID_DIR", str(tmp_path))

    class FakePopen:
        def __init__(self, argv, **kw):
            self.pid = 4321

    class FakeMod:  # liveness + gpu_dump bodies
        @staticmethod
        def sample(roots, pids, tag, logs):
            return {"procs": [{"pid": 1}], "logs": {}}

        @staticmethod
        def reap(tag, pids, wait):
            return {"status": "clean", "survivors": []}

        @staticmethod
        def machine():
            return {}

        @staticmethod
        def collect(since, pids, out_dir, host, interval=1):
            return {"status": "none"}

    monkeypatch.setattr(ps.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(ps, "_mod", lambda name: FakeMod)
    monkeypatch.setattr(ps, "resolve_targets", lambda a: ([], []))
    runs = [["gpu", "--since", "1", "--tree", "9999", "--out", str(tmp_path / "g")],
            ["sample", "--tree", "10"],
            ["reap", "--case-tag", "none-here", "--wait", "0"],
            ["machine"],
            ["launch", "--case-tag", "t1-ab", "--log", str(tmp_path / "srv.log"), "--", "server"],
            ["probe", "--case-tag", "none-here", "--at", "f", "--out", str(tmp_path / "p")]]
    for argv in runs:
        ps.main(argv)
    assert rec.calls == []
    assert "AUTOINSTALL" not in capsys.readouterr().out


def test_linux_which_userbase(tmp_path, monkeypatch):
    ub = tmp_path / "ub"
    (ub / "bin").mkdir(parents=True)
    monkeypatch.setattr(cl.site, "getuserbase", lambda: str(ub))
    monkeypatch.setattr(shutil, "which", lambda n: None)
    assert str(ub / "bin") not in os.environ.get("PATH", "").split(os.pathsep)
    assert cl._which("py-spy") is None  # no file there yet
    tool = ub / "bin" / "py-spy"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    assert cl._which("py-spy") == os.path.join(str(ub), "bin", "py-spy")
    if os.name != "nt":  # the exec bit matters on POSIX only
        tool.chmod(0o644)
        assert cl._which("py-spy") is None
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/" + n)  # a PATH hit wins
    assert cl._which("py-spy") == "/usr/bin/py-spy"
    # _find_gdb with no resolver uses the same lookup (gdb in the user base)
    monkeypatch.setattr(shutil, "which", lambda n: None)
    monkeypatch.setenv("LAIATH_CAP_DIR", str(tmp_path / "nocap"))
    gdb = ub / "bin" / "gdb"
    gdb.write_text("x")
    gdb.chmod(0o755)
    assert cl._find_gdb() == os.path.join(str(ub), "bin", "gdb")


def test_linux_preflight_reresolve(tmp_path, monkeypatch):
    root, cap, ub = tmp_path / "proc", tmp_path / "cap", tmp_path / "ub"
    cap.mkdir()
    (ub / "bin").mkdir(parents=True)
    spy = ub / "bin" / "py-spy"
    spy.write_text("x")
    spy.chmod(0o755)
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setenv("LAIATH_CAP_DIR", str(cap))
    monkeypatch.setattr(cl.site, "getuserbase", lambda: str(ub))
    monkeypatch.setattr(shutil, "which", lambda n: None)
    want = os.path.join(str(ub), "bin", "py-spy")
    BIT = 1 << 19

    mkself(root, 0, 0)  # non-root without ptrace: the mode is the CapEff one, the tool is still found
    pf = cl.preflight()
    assert pf["tools"]["py-spy"] == want and pf["tools"]["gdb"] is None
    assert (pf["mode"], pf["reason"]) == ("proc-only", "no-cap-sys-ptrace")

    mkself(root, BIT, BIT)  # plain mode: the user-base py-spy is the chain
    pf = cl.preflight()
    assert pf["mode"] == "plain" and pf["pyspy"] == want and pf["status"] == "ok"
