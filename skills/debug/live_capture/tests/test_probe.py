# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`proc_snapshot.py probe`: refusals, defaults, the shared session loop and the Linux gdb backend (plan K5).

The debugger is a fake process object whose stdout blocks on a queue until it is closed, so no process is
spawned and no debugger is touched: the suite runs on Windows too.  Every fake ends by construction (the
loop bounds the run by --max-hits / --duration; the fixture closes the fake at the end of each run).
"""
import inspect
import json
import queue
import signal
import subprocess
from pathlib import Path

import pytest

import autoinstall
import capture_linux as cl
import proc_snapshot as ps
import stacks
from test_cli import TAG, last_line, mkproc

PID = 4242
HIT = "PROBE-HIT loc=probe_tick tid=7 vals=[1,2]"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("LAIATH_DBG_AUTOINSTALL", "0")
    monkeypatch.setenv("LAIATH_CASE_PID_DIR", str(tmp_path))
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setattr(ps, "PROBE_DRAIN_S", 0.3)
    monkeypatch.setenv("LAIATH_CAP_DIR", str(tmp_path / "nocap"))  # a host cap copy never shadows the fake gdb


class FakeDebugger:
    """readline blocks until a line, an exception or close(); kill / terminate are logged, never expected."""

    def __init__(self, lines=()):
        self.q = queue.Queue()
        for line in lines:
            # "" is the end of the stream, an exception is raised by readline, anything else is one line
            self.q.put(line if (isinstance(line, Exception) or line == "") else line + "\n")
        self.stdout = self
        self.alive = True
        self.calls = []

    def readline(self):
        item = self.q.get()
        if isinstance(item, Exception):
            raise item
        return item

    def poll(self):
        return None if self.alive else 0

    def wait(self, timeout=None):
        if self.alive:
            raise subprocess.TimeoutExpired("fake-debugger", timeout)
        return 0

    def kill(self):
        self.calls.append("kill")

    def terminate(self):
        self.calls.append("terminate")

    def close(self):
        self.alive = False
        self.q.put("")


def run_probe(monkeypatch, tmp_path, capsys, proc, argv=(), *, tag="tagp", exits=False, outlives=False,
              log=None, name="out"):
    """One `probe --case-tag <tag>` against a fake session -> (rc, line, summary, log, out_dir)."""
    log = [] if log is None else log
    state = {"alive": True}

    class Mod:
        @staticmethod
        def probe_session(ctx, pid, locs, exprs, **kw):
            log.append(("session", pid, tuple(locs), tuple(exprs)) + (("kw", kw) if kw else ()))
            if exits:
                state["alive"] = False

            def interrupt(p):
                log.append("interrupt")

            def finish(p):
                log.append("finish")
                if not outlives:
                    p.close()
            return proc, interrupt, finish

        @staticmethod
        def probe_resume(ctx, pid):
            log.append(("resume", pid))
            return False

    target = stacks.Target(PID, "stuck", [], False)
    alive = {"pid": PID, "ppid": 1, "start": 5, "image": "stuck", "cmdline": [], "exe": "", "environ": None}
    monkeypatch.setattr(ps, "resolve_targets", lambda a: ([target], []))
    monkeypatch.setattr(ps, "list_processes", lambda: {PID: alive} if state["alive"] else {})
    monkeypatch.setattr(ps, "_platform_mod", lambda: Mod)
    out = tmp_path / name
    rc = ps.main(["probe", "--case-tag", tag, "--at", "probe_tick", "--out", str(out)] + list(argv))
    line = last_line(capsys)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    proc.close()  # unblocks the reader thread of a session that was left alive on purpose
    return rc, line, summary, log, out


def hits_of(out):
    return [json.loads(x) for x in (out / "hits.jsonl").read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------- refusals

def test_probe_refusals(tmp_path, monkeypatch, capsys):
    root = tmp_path / "proc"
    mkproc(root, 1, 0, 1, "init")
    mkproc(root, 500, 1, 10, "stuck")  # a live process nobody here started
    mkproc(root, 301, 1, 10, "stuck", environ=[TAG + b"amb"])
    mkproc(root, 302, 1, 11, "other", environ=[TAG + b"amb"])
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setattr(ps.os, "getppid", lambda: 999)  # not in the fake /proc: no parent tree
    log = []

    class Mod:  # starting a debugger at all is the failure
        @staticmethod
        def probe_session(ctx, pid, locs, exprs):
            log.append(("session", pid))
            raise AssertionError("a debugger was started")

        @staticmethod
        def probe_resume(ctx, pid):
            log.append(("resume", pid))

    monkeypatch.setattr(ps, "_platform_mod", lambda: Mod)
    (tmp_path / "probe-died-old.json").write_text("{}")

    def refused(argv, reason, rc=4):
        got = ps.main(["probe"] + argv + ["--out", str(tmp_path / ("o-%s" % reason))])
        line = last_line(capsys)
        assert (got, line["kind"], line["status"], line["reason"]) == (rc, "probe", "refused", reason), line
        return line

    refused(["--case-tag", "nothere", "--at", "f"], "no-own-target")
    refused(["--case-tag", "amb", "--at", "f", "--image", "nope"], "no-own-target")
    refused(["--case-tag", "nothere", "--at", "*0x401000"], "raw-address")
    refused(["--tree", "500", "--at", "f"], "not-own-process")
    refused(["--case-tag", "amb", "--at", "f"], "ambiguous-target")
    line = refused(["--case-tag", "old", "--at", "f"], "probe-died-before")
    assert Path(line["marker"]) == tmp_path / "probe-died-old.json"
    assert log == []  # every refusal came before any debugger started

    # an own process (reached from the caller's parent) passes the ownership check; no debugger -> partial 3
    monkeypatch.setattr(ps.os, "getppid", lambda: 1)

    class NoGdb:
        @staticmethod
        def probe_session(ctx, pid, locs, exprs):
            raise FileNotFoundError("no-debugger")

        @staticmethod
        def probe_resume(ctx, pid):
            log.append(("resume", pid))

    monkeypatch.setattr(ps, "_platform_mod", lambda: NoGdb)
    assert ps.main(["probe", "--tree", "500", "--at", "f", "--out", str(tmp_path / "o-nogdb")]) == 3
    line = last_line(capsys)
    assert (line["status"], line["reason"]) == ("partial", "no-debugger")
    assert log == []  # nothing was started, nothing to resume

    # a LOC the backend cannot print literally is a refusal, again before any debugger
    class BadLoc:
        @staticmethod
        def probe_session(ctx, pid, locs, exprs):
            raise ValueError("unsupported character")

        @staticmethod
        def probe_resume(ctx, pid):
            log.append(("resume", pid))

    monkeypatch.setattr(ps, "_platform_mod", lambda: BadLoc)
    refused(["--tree", "500", "--at", 'f"x'], "bad-location")
    assert log == []


def test_probe_defaults(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(autoinstall, "ensure", lambda *a, **k: calls.append(a))
    with pytest.raises(SystemExit) as exc:
        ps.main(["probe", "--help"])
    assert exc.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "default 20" in text and "bounding timing disturbance" in text
    assert "default 60" in text and "90 s LAIATH_CAPTURE_BUDGET" in text
    proc = FakeDebugger()
    proc.q.put("")  # the debugger ends at once; the target is gone
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, proc, exits=True)
    assert rc == 0 and line["end"] == "target-exit"
    assert (summary["max_hits"], summary["duration"]) == (20, 60)
    assert calls == []  # cmd_probe never installs a tool


# ------------------------------------------------------------ linux backend

class FakePipe:
    def __init__(self):
        self.written, self.closed = [], False

    def write(self, text):
        self.written.append(text)

    def close(self):
        self.closed = True


class FakePopen:
    last = None

    def __init__(self, argv, **kw):
        self.argv, self.kw = list(argv), kw
        self.stdin, self.stdout, self.signals = FakePipe(), None, []
        FakePopen.last = self

    def poll(self):
        return None

    def send_signal(self, sig):
        self.signals.append(sig)


def test_probe_linux_script(tmp_path, monkeypatch):
    ctx = {"out": str(tmp_path / "o")}
    proc, interrupt, finish = cl.probe_session(ctx, 1234, ["probe_tick", "f.rs:12"], ["i", "n+1"],
                                               which=lambda n: "/usr/bin/gdb" if n == "gdb" else None,
                                               popen=FakePopen)
    argv = FakePopen.last.argv
    assert argv[:6] == ["/usr/bin/gdb", "-nx", "-batch", "-p", "1234", "-x"]
    assert FakePopen.last.kw["env"].get("INTELGT_AUTO_ATTACH_DISABLE") == "1"
    script = Path(argv[6]).read_text(encoding="utf-8")
    lines = script.splitlines()
    assert "set dprintf-style gdb" in lines and "handle SIGINT nopass" in lines
    assert [x for x in lines if x.startswith("dprintf ")] == [
        'dprintf probe_tick,"PROBE-HIT loc=probe_tick tid=%d vals=[%ld,%ld]\\n",$_thread,i,n+1',
        'dprintf f.rs:12,"PROBE-HIT loc=f.rs:12 tid=%d vals=[%ld,%ld]\\n",$_thread,i,n+1']
    assert lines[-3:] == ["continue", "detach", "quit"]
    assert "kill" not in script.lower()
    assert "vals=[]" in cl.probe_script(["f"], [])
    interrupt(proc)
    assert proc.signals == [signal.SIGINT]
    finish(proc)
    assert proc.stdin.written == ["detach\nquit\n"] and proc.stdin.closed
    # no gdb found -> FileNotFoundError (the CLI maps it to partial no-debugger); a newline in LOC -> ValueError
    monkeypatch.setenv("LAIATH_CAP_DIR", str(tmp_path / "nocap"))
    with pytest.raises(FileNotFoundError):
        cl.probe_session(ctx, 1, ["f"], [], which=lambda n: None, popen=FakePopen)
    with pytest.raises(ValueError):
        cl.probe_session(ctx, 1, ["f\ng"], [], which=lambda n: "/usr/bin/gdb", popen=FakePopen)
    # the resume of a thread a debugger left stopped
    root = tmp_path / "proc"
    mkproc(root, 1234, 1, 5, "hello", threads={1234: "T"})
    ran = []
    assert cl.probe_resume({"root": str(root), "runner": lambda a, e, t: ran.append(a) or (0, b"")}, 1234)
    assert ran == [["kill", "-CONT", "1234"]]


def test_probe_linux_script_bt_all(tmp_path):
    which = lambda n: "/usr/bin/gdb" if n == "gdb" else None  # noqa: E731
    ctx = {"out": str(tmp_path / "o")}
    cl.probe_session(ctx, 1234, ["probe_tick"], ["i"], which=which, popen=FakePopen, bt_all=True)
    lines = Path(FakePopen.last.argv[6]).read_text(encoding="utf-8").splitlines()
    assert not [x for x in lines if x.startswith("dprintf ")]
    i = lines.index("break probe_tick")
    assert lines[i + 1:i + 8] == [
        "commands", "silent",
        'printf "PROBE-HIT loc=probe_tick tid=%d vals=[%ld]\\n",$_thread,i',
        "thread apply all bt", 'printf "PROBE-BT-END\\n"', "continue", "end"]
    assert lines[-3:] == ["continue", "detach", "quit"] and "kill" not in "\n".join(lines).lower()
    # bt_all False (the default) is today's dprintf script, byte for byte
    plain = cl.probe_script(["probe_tick"], ["i"])
    assert plain == cl.probe_script(["probe_tick"], ["i"], False)
    assert plain == ("set pagination off\nset confirm off\nset dprintf-style gdb\nhandle SIGINT nopass\n"
                     'dprintf probe_tick,"PROBE-HIT loc=probe_tick tid=%d vals=[%ld]\\n",$_thread,i\n'
                     "continue\ndetach\nquit\n")
    cl.probe_session(ctx, 1234, ["probe_tick"], ["i"], which=which, popen=FakePopen)
    assert Path(FakePopen.last.argv[6]).read_text(encoding="utf-8") == plain


def test_probe_bt_all_moment_files(monkeypatch, tmp_path, capsys):
    block = [HIT, 'Thread 2 (Thread 0x7f01 (LWP 4243) "worker"):', "#0  0x00007f in usleep () from libc.so.6",
             "#1  0x000055 in work ()", 'Thread 1 (Thread 0x7f02 (LWP 4242) "main"):',
             "#0  0x00007f in getpgid () from libc.so.6", "#1  0x000055 in probe_tick ()", "PROBE-BT-END"]
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, FakeDebugger(block),
                                            ["--bt-all", "--max-hits", "1"])
    assert rc == 0 and line["status"] == "ok" and line["end"] == "hit-limit" and line["hits"] == "1"
    assert ("session", PID, ("probe_tick",), (), "kw", {"bt_all": True}) in log
    assert log.index("interrupt") > 0 and len(hits_of(out)) == 1
    text = (out / "moment-1.txt").read_text(encoding="utf-8")
    assert text.splitlines()[0] == HIT and text.splitlines()[-1] == "PROBE-BT-END" and "usleep" in text
    assert summary["moments"] == [{"n": 1, "loc": "probe_tick", "threads": 2, "file": "moment-1.txt"}]
    assert "moment-1.txt" in summary["artifacts"]
    # a block cut before its END line is kept as read; without --bt-all no moment key or file appears
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, FakeDebugger(block[:3] + [""]),
                                            ["--bt-all"], name="cut")
    assert summary["moments"][0]["threads"] == 1
    assert "PROBE-BT-END" not in (out / "moment-1.txt").read_text(encoding="utf-8")
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, FakeDebugger([HIT]),
                                            ["--max-hits", "1"], name="plain")
    assert "moments" not in summary and not list(out.glob("moment-*")) and not any(
        isinstance(x, tuple) and "kw" in x for x in log)


def test_probe_bt_all_on_hit_state(tmp_path):
    seen = []
    proc = FakeDebugger([HIT, "PROBE-BT-END"])
    moments = []
    hits, end, outlived, error = ps._probe_run(proc, lambda p: None, lambda p: p.close(), 1, 5,
                                               str(tmp_path / "h.jsonl"), moments=moments, on_hit=seen.append)
    assert (hits, end, error) == (1, "hit-limit", None) and seen == [1] and moments[0]["loc"] == "probe_tick"


# --------------------------------------------------------------- shared loop

def test_probe_loop_hit_limit(tmp_path, monkeypatch, capsys):
    proc = FakeDebugger(["gdb banner"] + [HIT] * 30)
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, proc,
                                            ["--max-hits", "20", "--duration", "30"])
    assert rc == 0 and (line["status"], line["end"], line["hits"]) == ("ok", "hit-limit", "20")
    assert [x for x in log if x in ("interrupt", "finish")] == ["interrupt", "finish"]
    hits = hits_of(out)
    assert len(hits) == 20
    assert all(h["loc"] == "probe_tick" and h["tid"] == 7 and h["vals"] == [1, 2] and "t" in h for h in hits)
    assert (summary["hits"], summary["end"], summary["detached"], summary["resumed"]) == (20, "hit-limit", True, True)


def test_probe_loop_duration(tmp_path, monkeypatch, capsys):
    proc = FakeDebugger()
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, proc, ["--duration", "1"])
    assert rc == 0 and (line["status"], line["end"], line["hits"]) == ("ok", "duration", "0")
    assert [x for x in log if x in ("interrupt", "finish")] == ["interrupt", "finish"]
    assert summary["status"] == "ok" and summary["end"] == "duration"
    assert not any("stuck" in k or "hang" in k for k in summary)
    assert hits_of(out) == []


def test_probe_resume_every_path(tmp_path, monkeypatch, capsys):
    paths = [("hit", FakeDebugger([HIT] * 30), ["--max-hits", "3", "--duration", "30"], False, "hit-limit", 0),
             ("dur", FakeDebugger(), ["--duration", "1"], False, "duration", 0),
             ("exit", FakeDebugger([""]), ["--duration", "30"], True, "target-exit", 0),
             ("exc", FakeDebugger([RuntimeError("boom")]), ["--duration", "30"], False, "error", 3)]
    for tag, proc, argv, exits, end, rc_want in paths:
        rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, proc, argv, tag=tag, exits=exits,
                                                name=tag)
        assert (rc, line["end"]) == (rc_want, end), (tag, line)
        assert log.count(("resume", PID)) == 1, (tag, log)
        assert summary["resumed"] is True, tag
        assert "kill" not in proc.calls and "terminate" not in proc.calls


def test_probe_debugger_not_killed(tmp_path, monkeypatch, capsys):
    proc = FakeDebugger()  # ignores finish(): stays alive through the drain
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, proc, ["--duration", "1"],
                                            outlives=True)
    assert rc == 3 and (line["status"], line["reason"]) == ("partial", "debugger-outlived")
    assert summary["debugger_outlived"] is True and summary["detached"] is False
    assert proc.calls == []  # no kill / terminate reached the debugger handle
    assert ("resume", PID) in log  # the target is resumed even then
    for fn in (ps._probe_run, ps.cmd_probe):
        src = inspect.getsource(fn)
        assert ".kill(" not in src and "terminate(" not in src and "SIGKILL" not in src


def test_probe_died_marker(tmp_path, monkeypatch, capsys):
    proc = FakeDebugger([HIT, ""])
    rc, line, summary, log, out = run_probe(monkeypatch, tmp_path, capsys, proc, tag="tagm", exits=True)
    marker = tmp_path / "probe-died-tagm.json"
    assert rc == 0 and line["end"] == "target-exit" and line["hits"] == "1"
    assert json.loads(marker.read_text(encoding="utf-8"))["pid"] == PID
    log2 = []
    rc, line, summary, log2, out2 = run_probe(monkeypatch, tmp_path, capsys, FakeDebugger(), tag="tagm",
                                              log=log2, name="again")
    assert rc == 4 and (line["status"], line["reason"]) == ("refused", "probe-died-before")
    assert Path(line["marker"]) == marker
    assert log2 == []  # refused before any debugger started


def test_find_gdb_prefers_cap_copy(tmp_path, monkeypatch):
    """V10 moment: as non-root under mode cap-copies the probe starts the setcap copy, not a PATH gdb that
    cannot attach; with CAP_SYS_PTRACE in effect (or NoNewPrivs, or no copy) the PATH gdb stays first."""
    cap = tmp_path / "cap"
    cap.mkdir()
    (cap / "gdb").write_text("x")
    monkeypatch.setenv("LAIATH_CAP_DIR", str(cap))
    status = tmp_path / "proc" / "self" / "status"
    status.parent.mkdir(parents=True)
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(tmp_path / "proc"))
    which = lambda n: "/usr/bin/gdb" if n == "gdb" else None  # noqa: E731
    ptrace = "%x" % (1 << cl.PTRACE_CAP_BIT)
    copy = str(cap / "gdb")
    status.write_text("CapEff:\t0000000000000000\nCapBnd:\t%s\nNoNewPrivs:\t0\n" % ptrace)
    assert cl._find_gdb(which) == copy
    ctx = {"out": str(tmp_path / "o")}
    cl.probe_session(ctx, 1234, ["getpgid"], [], which=which, popen=FakePopen, bt_all=True)
    assert FakePopen.last.argv[0] == copy
    status.write_text("CapEff:\t%s\nCapBnd:\t%s\nNoNewPrivs:\t0\n" % (ptrace, ptrace))
    assert cl._find_gdb(which) == "/usr/bin/gdb"
    status.write_text("CapEff:\t0000000000000000\nCapBnd:\t%s\nNoNewPrivs:\t1\n" % ptrace)
    assert cl._find_gdb(which) == "/usr/bin/gdb"
    (cap / "gdb").unlink()
    status.write_text("CapEff:\t0000000000000000\nCapBnd:\t%s\nNoNewPrivs:\t0\n" % ptrace)
    assert cl._find_gdb(which) == "/usr/bin/gdb"
    assert cl._find_gdb(lambda n: None) is None
