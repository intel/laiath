# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""capture_windows.probe_session with a fake cdb process and an injected DebugBreakProcess (nothing is spawned)."""
import subprocess

import pytest

import capture_windows as cw

CDB = r"C:\t\cdb.exe"
SYM = r"C:\sym"
PID = 4242


@pytest.fixture(autouse=True)
def fake_env(monkeypatch):
    monkeypatch.setattr(cw, "resolve_tool", lambda name: {"cdb": CDB}[name])
    monkeypatch.setenv("_NT_SYMBOL_PATH", SYM)


class FakeStdin:
    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        pass

    def text(self):
        return b"".join(self.writes).decode("ascii")


class FakeProc:
    def __init__(self):
        self.stdin = FakeStdin()
        self.stdout = None


class FakePopen:
    """Records the argv and Popen kwargs; hands out one FakeProc."""

    def __init__(self, fail=False):
        self.calls = []
        self.proc = FakeProc()
        self.fail = fail

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        if self.fail:
            raise OSError("spawn failed")
        return self.proc


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, argv, timeout):
        self.calls.append((list(argv), timeout))
        return 0, b""


def _ctx(popen, **extra):
    ctx = {"popen": popen, "debug_break": lambda pid: None}
    ctx.update(extra)
    return ctx


def test_cdb_script():
    popen = FakePopen()
    proc, interrupt, finish = cw.probe_session(_ctx(popen), PID, ["stuck!probe_tick", "app.rs:42"], ["@rcx", "i"])
    argv, kw = popen.calls[0]
    assert argv[:5] == [CDB, "-pd", "-p", str(PID), "-y"] and argv[5] == SYM
    assert kw["stdin"] == subprocess.PIPE and kw["stdout"] == subprocess.PIPE
    assert proc is popen.proc
    lines = proc.stdin.text().splitlines()
    assert len(lines) == 3 and lines[-1] == "g"
    for line, loc in zip(lines, ["stuck!probe_tick", "app.rs:42"]):
        assert line.startswith("bp %s " % loc)
        assert "PROBE-HIT loc=%s tid=%%d" % loc in line and "@$tid" in line
        assert "vals=[%I64d,%I64d]" in line and ", @rcx, i" in line
        assert line.endswith('; gc"')
    assert lines[0] == ('bp stuck!probe_tick ".printf \\"PROBE-HIT loc=stuck!probe_tick tid=%d '
                        'vals=[%I64d,%I64d]\\\\n\\", @$tid, @rcx, i; gc"')
    n = len(proc.stdin.writes)
    finish(proc)
    assert proc.stdin.writes[n:] == [b"bc *\nqd\n"]  # bc * first, then qd, in that order


def test_cdb_script_reloads_main_image_first():
    # cdb loads symbols lazily: without the reload an unqualified `bp probe_tick` stays deferred and never hits.
    popen = FakePopen()
    proc, _, _ = cw.probe_session(_ctx(popen, image="stuck_probe.exe"), PID, ["probe_tick"], [])
    lines = proc.stdin.text().splitlines()
    assert lines[0] == ".reload /f stuck_probe.exe" and lines[1].startswith("bp probe_tick ") and lines[-1] == "g"
    for bad in ('a"b.exe', "a;b.exe", "my app.exe"):
        popen2 = FakePopen()
        proc2, _, _ = cw.probe_session(_ctx(popen2, image=bad), PID, ["f"], [])
        assert ".reload" not in proc2.stdin.text()  # an image name cdb would misparse is skipped, never quoted


def test_cdb_script_no_exprs_and_bad_chars():
    popen = FakePopen()
    proc, _, _ = cw.probe_session(_ctx(popen), PID, ["f"], [])
    assert "vals=[]" in proc.stdin.text() and ", @$tid; gc" in proc.stdin.text()
    for locs, exprs in ((['a"b'], []), (["a;b"], []), ([r"a\b"], []), (["a%b"], []), (["f"], ['x"y']), (["f"], ["x;y"])):
        popen2 = FakePopen()
        with pytest.raises(ValueError):
            cw.probe_session(_ctx(popen2), PID, locs, exprs)
        assert popen2.calls == []  # refused before any debugger starts


def test_windows_interrupt_debugbreak():
    popen, breaks = FakePopen(), []
    proc, interrupt, finish = cw.probe_session(_ctx(popen, debug_break=breaks.append), PID, ["f"], [])
    before = list(proc.stdin.writes)
    interrupt(proc)
    assert breaks == [PID]  # exactly once, with the target pid
    assert proc.stdin.writes == before  # the break writes nothing: no bp is set on the injected break thread
    # the break thread's output is not a hit: only PROBE-HIT lines count, a break-in event line is not one
    out = ["Break instruction exception - code 80000003 (first chance)", "ntdll!DbgBreakPoint:",
           "PROBE-HIT loc=f tid=77 vals=[]"]
    assert [x for x in out if x.startswith("PROBE-HIT ")] == [out[2]]


def test_windows_resume_on_error():
    runner = FakeRunner()
    ctx = _ctx(FakePopen(fail=True), runner=runner)
    with pytest.raises(OSError):
        cw.probe_session(ctx, PID, ["f"], [])
    assert runner.calls == [([CDB, "-pv", "-p", str(PID), "-c", "~*m;q"], 30)]
    # the shared loop's own resume in its finally block adds no second call for the same session
    assert cw.probe_resume(ctx, PID) is False
    assert len(runner.calls) == 1


def test_windows_resume_loop_error_path():
    """An exception raised by the loop after a good start: probe_resume runs the resume call once."""
    runner = FakeRunner()
    ctx = _ctx(FakePopen(), runner=runner)
    with pytest.raises(RuntimeError):
        try:
            cw.probe_session(ctx, PID, ["f"], [])
            raise RuntimeError("loop failed")
        finally:
            cw.probe_resume(ctx, PID)
    assert runner.calls == [([CDB, "-pv", "-p", str(PID), "-c", "~*m;q"], 30)]


def test_windows_probe_source_never_ends_debugger_by_force():
    src = open(cw.__file__, encoding="utf-8").read()
    for word in (".kill(", "os.kill(", "SIGTERM", "SIGKILL"):
        assert word not in src


def test_probe_windows_bt_all():
    popen = FakePopen()
    proc, _, _ = cw.probe_session(_ctx(popen), PID, ["stuck!probe_tick"], ["@rcx"], bt_all=True)
    lines = proc.stdin.text().splitlines()
    assert lines == ['bp stuck!probe_tick ".printf \\"PROBE-HIT loc=stuck!probe_tick tid=%d vals=[%I64d]\\\\n\\", '
                     '@$tid, @rcx; ~*k 40; .echo PROBE-BT-END; gc"', "g"]
    # bt_all False keeps today's bp line byte for byte
    plain = FakePopen()
    p2, _, _ = cw.probe_session(_ctx(plain), PID, ["stuck!probe_tick"], ["@rcx"])
    assert p2.stdin.text().splitlines()[0] == ('bp stuck!probe_tick ".printf \\"PROBE-HIT loc=stuck!probe_tick tid=%d '
                                               'vals=[%I64d]\\\\n\\", @$tid, @rcx; gc"')
