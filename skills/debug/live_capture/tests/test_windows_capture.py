# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""capture_windows command plans, checked with a fake runner (no cdb/procdump needed, nothing is spawned)."""
import os

import pytest

import capture_windows as cw

CDB, PD, PYSPY = r"C:\t\cdb.exe", r"C:\t\procdump64.exe", r"C:\t\py-spy.exe"
SYM = r"C:\sym"


@pytest.fixture(autouse=True)
def fake_tools(monkeypatch):
    monkeypatch.setattr(cw, "resolve_tool", lambda name: {"cdb": CDB, "procdump": PD, "py-spy": PYSPY}[name])
    monkeypatch.setenv("_NT_SYMBOL_PATH", SYM)


class FakeRunner:
    """Records (argv, timeout); `script(argv)` returns (rc, bytes)."""

    def __init__(self, script):
        self.script = script
        self.calls = []

    def __call__(self, argv, timeout):
        self.calls.append((list(argv), timeout))
        return self.script(argv)

    def argvs(self):
        return [c[0] for c in self.calls]


def utf16(s):
    return s.encode("utf-16-le")


def cdb_text(cpu_ms):
    """cdb output with two threads and `!runaway 3` times (ms for tid 3d40)."""
    return ("0:000> cdb: Reading initial command\n User Mode Time\n  Thread       Time\n"
            "   1:3d40     0 days 0:00:%02d.%03d\n   0:1111     0 days 0:00:00.000\n"
            ".  0  Id: 1dc8.1111 Suspend: 1 Teb: 00000000`00000000 Unfrozen\n"
            "00000000`00000001 00000000`00000002 ntdll!NtWaitForSingleObject+0x14\n"
            "   1  Id: 1dc8.3d40 Suspend: 1 Teb: 00000000`00000000 Unfrozen\n"
            "00000000`00000003 00000000`00000004 hangtest!hang_worker+0x10\n"
            % (cpu_ms // 1000, cpu_ms % 1000)).encode()


class Target:
    pid, image, cmdline, is_python, exe = 1234, "hangtest.exe", [], False, r"C:\app\hangtest.exe"


def test_windows_hang_plan(tmp_path):
    cpu = iter([1000, 2000, 3000])
    sleeps = []

    def script(argv):
        if argv[0] == PD:
            return 1, utf16("Dump 1 complete: 1 MB written in 0.1 seconds")
        return 0, cdb_text(next(cpu))

    r = FakeRunner(script)
    res = cw.hang([Target], tmp_path, 3, 2, 90, False, runner=r, sleep=sleeps.append)[0]
    argvs = r.argvs()
    pds = [a for a in argvs if a[0] == PD]
    assert [a[:4] for a in pds] == [[PD, "-accepteula", "-mm", "1234"]] * 3
    assert [os.path.basename(a[4]) for a in pds] == ["s1-1234.dmp", "s2-1234.dmp", "s3-1234.dmp"]
    assert sleeps == [2, 2]
    cdbs = [a for a in argvs if a[0] == CDB]
    assert len(cdbs) == 3
    for k, a in enumerate(cdbs, 1):
        assert a[:5] == [CDB, "-lines", "-y", SYM, "-z"]
        assert os.path.basename(a[5]) == "s%d-1234.dmp" % k
        assert a[6] == "-c" and "!runaway 3" in a[7] and "~*k 40" in a[7]
    # CPU grew between dumps -> the worker thread is spinning; the other one never ran
    assert res["method"] == "dump" and res["attach"] == "ok"
    by_tid = {t["tid"]: t for t in res["threads"]}
    assert by_tid["1dc8.3d40"]["class"] == "spinning" and by_tid["1dc8.1111"]["class"] != "spinning"
    assert "hang_worker" in by_tid["1dc8.3d40"]["top"][0]
    assert (tmp_path / "s3-1234.cdb.txt").exists() and (tmp_path / "s1-1234.procdump.txt").exists()

    # procdump rc -2 (privilege) is a failed attach even though cdb never ran
    r2 = FakeRunner(lambda argv: (-2, utf16("Error opening hangtest.exe (1234): ( 0x00000005, 5)")))
    res2 = cw.hang([Target], tmp_path / "b", 3, 2, 90, False, win_method="dump", runner=r2, sleep=lambda s: None)[0]
    assert res2["attach"] == "failed" and res2["attach_reason"] == "privilege"
    assert [a[0] for a in r2.argvs()] == [PD]


def test_windows_live_fallback_resumes(tmp_path):
    def script(argv):
        if "~*m;q" in argv:
            return 0, b"resumed"
        return None, b"partial output while symbols load"  # cdb outlived --attach-timeout

    r = FakeRunner(script)
    res = cw.hang([Target], tmp_path, 3, 2, 90, False, attach_timeout=1.0, win_method="live",
                  runner=r, sleep=lambda s: None)[0]
    live, resume = r.calls[0], r.calls[1]
    assert live[0][:5] == [CDB, "-pv", "-p", "1234", "-y"] and live[0][5] == SYM
    assert live[0][6] == "-c" and "qd" in live[0][7] and live[1] == 1.0
    assert resume[0] == [CDB, "-pv", "-p", "1234", "-c", "~*m;q"]
    assert len(r.calls) == 2  # the timed-out sample stops the target; no further attach
    assert res["resumed"] is True and res["attach"] == "failed" and res["attach_reason"] == "attach-timeout"
    assert not any(a[0] == PD for a in r.argvs())

    # a live attach that finishes in time is not followed by a resume call
    r2 = FakeRunner(lambda argv: (0, cdb_text(1000)))
    res2 = cw.hang([Target], tmp_path / "b", 1, 2, 90, False, win_method="live", runner=r2)[0]
    assert res2["resumed"] is False and res2["attach"] == "ok"
    assert not any("~*m;q" in a for a in r2.argvs())

    # auto: every dump failed (procdump missing output) falls back to the live attach
    def script3(argv):
        return (-2, b"0x00000005") if argv[0] == PD else (0, cdb_text(1000))

    r3 = FakeRunner(script3)
    res3 = cw.hang([Target], tmp_path / "c", 1, 2, 90, False, runner=r3)[0]
    assert res3["method"] == "live" and res3["attach"] == "ok"
    assert [a[0] for a in r3.argvs()] == [PD, CDB]


def test_windows_crash_plan(tmp_path):
    exe = r"C:\app\crashme.exe"

    def make_script(dump_name):
        def script(argv):
            if argv[0] == PD:
                (tmp_path / dump_name).write_bytes(b"MDMP")
                return 1, utf16("Dump 1 complete")
            return 0, b"FAULTING_IP: crashme!do_crash+0x5\n   0  Id: 1.2 Suspend: 0 Teb: 0 Unfrozen\n"
        return script

    r = FakeRunner(make_script("crashme.exe_261030_010101.dmp"))
    res = cw.crash([exe, "av"], tmp_path, runner=r, budget=30)
    pd, an = r.argvs()
    assert pd == [PD, "-accepteula", "-e", "-ma", "-x", str(tmp_path), exe, "av"]
    assert an[:4] == [CDB, "-y", SYM, "-z"] and an[4].endswith(".dmp")
    assert an[5:] == ["-c", "!analyze -v;.ecxr;kn 30;~*k;q"]
    assert r.calls[0][1] == 30
    assert res["status"] == "ok" and len(res["dumps"]) == 1 and res["analyses"][0]["threads"] == 1

    t = tmp_path / "throw"
    r2 = FakeRunner(lambda argv: (1, utf16("Dump 1 complete")))
    cw.crash([exe, "cxx"], t, throw=True, runner=r2)
    assert r2.argvs()[0] == [PD, "-accepteula", "-e", "1", "-f", "E06D7363", "-ma", "-x", str(t), exe, "cxx"]

    # no dump and the target exited: not a crash; no dump otherwise: failed
    r3 = FakeRunner(lambda argv: (0, utf16("Process exit: PID 5, Exit code 0")))
    assert cw.crash([exe], tmp_path / "n", runner=r3)["status"] == "none"
    r4 = FakeRunner(lambda argv: (0, b"nothing useful"))
    res4 = cw.crash([exe], tmp_path / "m", runner=r4)
    assert res4["status"] == "failed" and res4["reason"] == "no-dump"
    assert [a[0] for a in r4.argvs()] == [PD]


def test_windows_crash_timeout_kills_launched_tree(tmp_path, monkeypatch):
    """crash(): procdump launched the target, so a budget expiry ends procdump's whole tree (taskkill /T /F);
    hang(): a timed-out procdump never triggers a tree kill (the target is not ours)."""
    exe = r"C:\app\crashme.exe"
    killed = []

    class FakeProc:
        pid, returncode = 4321, None

        def __init__(self, argv, **kw):
            self.argv, self.n = argv, 0

        def communicate(self, timeout=None):
            self.n += 1
            if self.n == 1:
                raise cw.subprocess.TimeoutExpired(self.argv, timeout)
            return b"partial", None

        def terminate(self):
            killed.append(("terminate", self.pid))

    def fake_run(argv, **kw):
        killed.append(tuple(argv))

    monkeypatch.setattr(cw.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cw.subprocess, "run", fake_run)
    res = cw.crash([exe, "av"], tmp_path, budget=1)
    assert killed == [("taskkill", "/T", "/F", "/PID", "4321")]
    assert res["status"] == "failed" and res["reason"] == "crash-timeout" and res["killed_tree"] is True

    # the hang path (target not launched by the tool): procdump timed out -> resume, no tree kill
    killed.clear()
    r = FakeRunner(lambda argv: (0, b"resumed") if "~*m;q" in argv else (None, b"partial"))
    hres = cw.hang([Target], tmp_path / "h", 3, 2, 90, False, win_method="dump", runner=r, sleep=lambda s: None)[0]
    assert killed == [] and not any(a[0] == "taskkill" for a in r.argvs())
    assert hres["attach_reason"] == "attach-timeout"


def test_windows_hang_dump_timeout_resumes(tmp_path):
    def script(argv):
        if "~*m;q" in argv:
            return 0, b"resumed"
        return None, b"procdump partial"  # procdump outlived its timeout

    r = FakeRunner(script)
    res = cw.hang([Target], tmp_path, 3, 2, 90, False, win_method="dump", runner=r, sleep=lambda s: None)[0]
    assert r.argvs() == [[PD, "-accepteula", "-mm", "1234", str(tmp_path / "s1-1234.dmp")],
                         [CDB, "-pv", "-p", "1234", "-c", "~*m;q"]]
    assert r.calls[1][1] == 30  # no further dump sample after the timeout
    assert res["resumed"] is True and res["attach"] == "failed" and res["attach_reason"] == "attach-timeout"
    assert (tmp_path / "s1-1234.cdb-resume.txt").exists()


def test_windows_preflight_shape(monkeypatch):
    monkeypatch.setattr(cw, "resolve_tool", lambda name: None)
    monkeypatch.setattr(cw, "_import_check_registry", lambda: (_ for _ in ()).throw(ImportError("x")))
    res = cw.preflight()
    assert res["status"] == "partial" and set(res["tools"]) == {"cdb", "procdump", "py-spy"}
    assert all("missing" in v for v in res["tools"].values()) and isinstance(res["elevation"], bool)


def test_windows_pyspy_plan(tmp_path):
    class Py(Target):
        is_python, image = True, "python.exe"

    text = ('Process 1234: python pyhang.py\nPython v3.12\n\n'
            'Thread 0x1A2B (active): "MainThread"\n    busy_loop (pyhang.py:7)\n    <module> (pyhang.py:12)\n')
    r = FakeRunner(lambda argv: (0, text.encode()))
    res = cw.hang([Py], tmp_path, 2, 2, 90, True, runner=r, sleep=lambda s: None)[0]
    assert r.argvs()[0] == [PYSPY, "dump", "--pid", "1234", "--native"]
    assert res["method"] == "py-spy" and res["attach"] == "ok"
    assert res["threads"][0]["class"] == "spinning" and "busy_loop" in res["threads"][0]["top"][0]
    bad = FakeRunner(lambda argv: (1, b"Error: Permission denied"))
    res2 = cw.hang([Py], tmp_path / "b", 2, 2, 90, False, runner=bad, sleep=lambda s: None)[0]
    assert res2["attach"] == "failed" and res2["attach_reason"] == "permission"
