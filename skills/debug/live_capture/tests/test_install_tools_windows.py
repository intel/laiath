# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit test for the keyword parameters of install_tools_windows.install_* (plan.md K4 Windows, WP1b).

Nothing here downloads, runs winget or pip, or writes outside pytest's tmp dir: urlopen, the runner and
subprocess.run are injected, LOCALAPPDATA points at the tmp root, and the real tool dir is mtime-snapshotted.
"""
import io
import json
import os
import subprocess
import sys
import urllib.request
import zipfile

import pytest

import install_tools_windows as itw

BASE_WINGET = ["winget", "install", "--id", "Microsoft.WinDbg", "--scope", "user", "--exact",
               "--accept-package-agreements", "--accept-source-agreements", "--disable-interactivity"]


def _zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("procdump64.exe", b"P64" * 100)
        z.writestr("Procdump.exe", b"P32" * 100)
        z.writestr("Eula.txt", b"eula")
        z.writestr("other.txt", b"skip me")
    return buf.getvalue()


class _Resp:
    """Fake urlopen response: read(n) from bytes, `on_read` hook, context manager."""

    def __init__(self, data, on_read=None):
        self._b = io.BytesIO(data)
        self._on_read = on_read

    def read(self, n=-1):
        if self._on_read:
            self._on_read()
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _snapshot(d):
    if not os.path.isdir(d):
        return None
    return {n: os.stat(os.path.join(d, n)).st_mtime_ns for n in sorted(os.listdir(d))}


class _Runner:
    def __init__(self, result=(0, "", False)):
        self.calls = []
        self.result = result

    def __call__(self, argv, env, timeout):
        self.calls.append((list(argv), dict(env), timeout))
        return self.result


def _fake_export(monkeypatch, stdout, rc=0, calls=None):
    def fake_run(argv, **kw):
        if calls is not None:
            calls.append((list(argv), kw))
        assert argv == ["winget", "settings", "export"], argv
        return subprocess.CompletedProcess(argv, rc, stdout=stdout, stderr="")

    monkeypatch.setattr(itw.subprocess, "run", fake_run)


def test_windows_installers(monkeypatch, tmp_path):
    real_dir = itw.TOOLDIR
    real_before = _snapshot(real_dir)
    root = tmp_path / "localappdata"
    root.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(root))
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:912")
    monkeypatch.setenv("no_proxy", "localhost")
    zdata = _zip_bytes()

    # --- install_procdump -------------------------------------------------------------------------------
    opened = []

    def fake_urlopen(url, *a, **kw):
        opened.append((url, a, kw))
        return _Resp(zdata)

    def no_forced_opener(*a, **kw):
        raise AssertionError("build_opener / ProxyHandler must not be used (env proxy only, RT-12)")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(urllib.request, "build_opener", no_forced_opener)
    monkeypatch.setattr(urllib.request, "ProxyHandler", no_forced_opener)

    # row: no kwargs -> default opener, timeout=120, tooldir read from LOCALAPPDATA at call time (RT-13)
    itw.install_procdump()
    tdir = root / "laiath-dbgtools"
    assert opened == [(itw.PROCDUMP_URL, (), {"timeout": 120})]
    assert sorted(os.listdir(tdir)) == ["Eula.txt", "Procdump.exe", "procdump64.exe"]
    assert (tdir / "procdump64.exe").read_bytes() == b"P64" * 100
    assert not [n for n in os.listdir(tdir) if n.endswith(".part")]

    # row: timeout given -> urlopen timeout = min(120, timeout)
    opened.clear()
    itw.install_procdump(timeout=30)
    assert opened[0][2] == {"timeout": 30}
    opened.clear()
    itw.install_procdump(timeout=500)
    assert opened[0][2] == {"timeout": 120}

    # row: explicit tooldir wins over LOCALAPPDATA
    other = tmp_path / "explicit"
    itw.install_procdump(timeout=60, tooldir=str(other))
    assert (other / "procdump64.exe").is_file()

    # row: a different LOCALAPPDATA at call time is honoured, the import-time TOOLDIR is not used
    root2 = tmp_path / "localappdata2"
    root2.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(root2))
    itw.install_procdump()
    assert (root2 / "laiath-dbgtools" / "procdump64.exe").is_file()
    monkeypatch.setenv("LOCALAPPDATA", str(root))

    # row: wall deadline stops the download; nothing lands at a final path
    clock = {"t": 1000.0}
    monkeypatch.setattr(itw, "_clock", lambda: clock["t"])
    reads = []

    def slow_read():
        reads.append(1)
        clock["t"] += 10.0

    def slow_urlopen(url, *a, **kw):
        return _Resp(b"x" * (65536 * 50), on_read=slow_read)

    monkeypatch.setattr(urllib.request, "urlopen", slow_urlopen)
    dl_dir = tmp_path / "deadline"
    with pytest.raises(itw.DownloadFailed) as ei:
        itw.install_procdump(timeout=25, tooldir=str(dl_dir))
    assert "deadline" in str(ei.value)
    assert len(reads) <= 4, reads
    assert not [n for n in os.listdir(dl_dir)]
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # row: each member is written to <name>.part, then os.replace'd (RT-07)
    replaced = []
    real_replace = os.replace

    def rec_replace(src, dst):
        replaced.append((os.path.basename(src), os.path.basename(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", rec_replace)
    itw.install_procdump(tooldir=str(tmp_path / "atomic"))
    monkeypatch.setattr(os, "replace", real_replace)
    assert sorted(replaced) == [("Eula.txt.part", "Eula.txt"), ("Procdump.exe.part", "Procdump.exe"),
                                ("procdump64.exe.part", "procdump64.exe")]

    # row: a failure mid-extract leaves no file at the final path, an old file is untouched, no .part (RT-07)
    real_copy = itw.shutil.copyfileobj

    def dying_copy(src, dst, *a, **kw):
        dst.write(b"partial")
        dst.flush()
        raise OSError("simulated kill mid-extract")

    for pre in (None, b"old-good-exe"):
        d = tmp_path / ("fail_pre" if pre else "fail_fresh")
        d.mkdir()
        if pre:
            (d / "procdump64.exe").write_bytes(pre)
        monkeypatch.setattr(itw.shutil, "copyfileobj", dying_copy)
        with pytest.raises(OSError):
            itw.install_procdump(tooldir=str(d))
        monkeypatch.setattr(itw.shutil, "copyfileobj", real_copy)
        if pre:
            assert (d / "procdump64.exe").read_bytes() == pre
        else:
            assert not (d / "procdump64.exe").exists()
        assert not [n for n in os.listdir(d) if n.endswith(".part")]

    # --- install_pyspy ----------------------------------------------------------------------------------
    sink = []
    monkeypatch.setattr(itw, "_run", lambda cmd, **kw: sink.append(list(cmd)))
    assert itw.install_pyspy() is None
    assert sink == [[sys.executable, "-m", "pip", "install", "--user", "py-spy"]]  # today's argv

    runner = _Runner(result=(1, "boom", False))
    assert itw.install_pyspy(timeout=42, runner=runner) == (1, "boom", False)
    argv, env, tmo = runner.calls[0]
    assert len(runner.calls) == 1 and tmo == 42
    assert argv == [sys.executable, "-m", "pip", "install", "-vv", "--user", "--retries", "0", "--timeout", "30",
                    "--disable-pip-version-check", "py-spy"]
    assert not [a for a in argv if "proxy" in a.lower()]  # env-only proxy (RT-12)
    envu = {k.upper(): v for k, v in env.items()}  # os.environ upper-cases names on Windows
    assert envu["HTTPS_PROXY"] == "http://proxy.invalid:912" and envu["NO_PROXY"] == "localhost"
    assert len(sink) == 1  # the runner path did not go through _run

    # --- install_cdb ------------------------------------------------------------------------------------
    sink.clear()
    export_calls = []
    _fake_export(monkeypatch, "unused", calls=export_calls)
    assert itw.install_cdb() is None
    assert sink == [BASE_WINGET]  # today's argv
    assert export_calls == []  # no kwargs -> winget settings never queried

    runner = _Runner()
    assert itw.install_cdb(timeout=90, runner=runner) == (0, "", False)
    assert runner.calls[0][0] == BASE_WINGET and runner.calls[0][2] == 90
    assert "--scope" in BASE_WINGET and BASE_WINGET[BASE_WINGET.index("--scope") + 1] == "user"
    assert export_calls == []  # proxy=None -> no export query

    def export_json(flag):
        d = {"$schema": "x", "adminSettings": {"LocalManifestFiles": False}, "visual": {"progressBar": "rainbow"}}
        if flag is not None:
            d["adminSettings"]["ProxyCommandLineOptions"] = flag
        return "winget banner line\n" + json.dumps(d) + "\n"

    purl = "http://proxy.invalid:912"
    cases = [
        (export_json(True), 0, True),
        (export_json(False), 0, False),
        (export_json(None), 0, False),
        (export_json(True), 1, False),     # rc != 0 -> not allowed
        ("not json at all\n", 0, False),
        ("{broken json\n", 0, False),
        (export_json("true"), 0, False),   # only the JSON boolean true counts
    ]
    for out, rc, expect_proxy in cases:
        _fake_export(monkeypatch, out, rc=rc)
        runner = _Runner()
        itw.install_cdb(timeout=90, runner=runner, proxy=purl)
        argv = runner.calls[0][0]
        want = BASE_WINGET + ["--proxy", purl] if expect_proxy else BASE_WINGET
        assert argv == want, (out, rc)
        assert len(runner.calls) == 1

    # row: the time `winget settings export` spent is subtracted from the runner timeout (floor 1 s)
    spent = {}
    for secs, want in ((7.0, 83.0), (200.0, 1)):
        def slow_export(argv, secs=secs, **kw):
            clock["t"] += secs
            return subprocess.CompletedProcess(argv, 0, stdout=export_json(True), stderr="")

        monkeypatch.setattr(itw.subprocess, "run", slow_export)
        runner = _Runner()
        itw.install_cdb(timeout=90, runner=runner, proxy=purl)
        spent[secs] = runner.calls[0][2]
        assert runner.calls[0][0] == BASE_WINGET + ["--proxy", purl]
        assert spent[secs] == want, spent
    # no proxy -> no export query and the timeout is passed through unchanged
    runner = _Runner()
    itw.install_cdb(timeout=90, runner=runner)
    assert runner.calls[0][2] == 90

    def raising(*a, **kw):
        raise FileNotFoundError("winget")

    monkeypatch.setattr(itw.subprocess, "run", raising)
    runner = _Runner()
    itw.install_cdb(runner=runner, proxy=purl)
    assert runner.calls[0][0] == BASE_WINGET  # export unavailable -> no --proxy, still one call

    # --- the real tool dir was never touched ------------------------------------------------------------
    assert _snapshot(real_dir) == real_before
