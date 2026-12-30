#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for platform_profile.py on recorded probe fixtures (no GPU, no admin, no lock).
Prints `platform_profile <row> ok`."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "platform_profile.py").resolve()
FIX = HERE / "fixtures" / "platform_profile"
sys.path.insert(0, str((HERE / "..").resolve()))
import platform_profile as pp  # noqa: E402

PY = os.environ.get("PYTHON", sys.executable)


def cli(*args):
    return subprocess.run([PY, str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def row(name):
    print("platform_profile %s ok" % name)


def test_trust():
    bw = pp.parse_bw((FIX / "bw_probe.txt").read_text())["sustained"]
    xmx = pp.parse_xmx((FIX / "xmx_probe_runs.txt").read_text())
    assert bw == [105.224] * 5 and xmx == [50.4, 36.1, 35.6, 36.8, 35.3], (bw, xmx)
    trusted, reasons = pp.evaluate_trust(bw, xmx)
    assert trusted and not reasons, reasons
    with tempfile.TemporaryDirectory() as td:
        r = cli("measure", "--id", "t", "--input-dir", str(FIX), "--platforms-dir", td)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        prof = json.loads((Path(td) / "t.json").read_text())
        assert prof["xmx"]["first_run_tflops"] == 50.4 and prof["xmx"]["sustained_tflops"] == 35.6, prof["xmx"]
        assert "burst_tflops" not in prof["xmx"] and "does not affect trusted" in prof["clock_note"], prof
        assert prof["trusted"] is True and prof["lock"] == {"applied": False}
        assert "PLATFORM_PROFILE id=t trusted=True" in r.stdout
    assert pp.parse_range((FIX / "sysman_range.txt").read_text()) == (100, 2400)
    t1, r1 = pp.evaluate_trust([105, 95, 105, 105, 105], xmx)
    assert not t1 and r1 and abs(pp.spread([105, 95, 105, 105, 105]) - 0.0952) < 1e-3
    t2, r2 = pp.evaluate_trust(bw, [50, 50, 50, 50, 50][:2] + [50, 36, 30])
    assert not t2 and r2
    row("trust")


def test_window_and_eu():
    log = chr(10).join(["SAMPLE %d %d" % (i, 1000 + i) for i in range(10)] + ["CHECKER_PASS min_seen=1000"])
    w = pp.xmx_window_stats(log, 4, 8)
    assert (w["samples"], w["min_mhz"], w["max_mhz"]) == (4, 1004, 1007) and w["checker_result"].startswith("CHECKER_PASS"), w
    txt = chr(10).join(["Platform: P", "  Device: Intel(R) Arc(TM) B390 GPU", "    Compute units   : 96"])
    assert pp.parse_clpeak_cu(txt, "Intel(R) Arc(TM) B390 GPU") == 96 and pp.parse_clpeak_cu(txt, "other") is None


def test_fingerprint():
    entry = {"name": "GPU", "eu_count": 192}
    sm = json.loads((FIX / "smbios.json").read_text())
    base = pp.fingerprint(entry, sm, "1.0")
    sha0 = pp.fingerprint_sha(base)
    sm2 = copy.deepcopy(sm)
    sm2["memory"][0]["Speed"] = 6400
    variants = [pp.fingerprint({"name": "GPU2", "eu_count": 192}, sm, "1.0"),
                pp.fingerprint({"name": "GPU", "eu_count": 160}, sm, "1.0"),
                pp.fingerprint(entry, sm2, "1.0"),
                pp.fingerprint(entry, sm, "2.0")]
    assert all(pp.fingerprint_sha(v) != sha0 for v in variants)
    with tempfile.TemporaryDirectory() as td:
        assert cli("measure", "--id", "t", "--input-dir", str(FIX), "--platforms-dir", td).returncode == 0
        assert cli("check-fingerprint", "t", "--input-dir", str(FIX), "--platforms-dir", td).stdout.strip() == "FINGERPRINT_OK"
        # mismatching smbios replay dir (memory speed changed)
        alt = Path(td) / "alt"
        alt.mkdir()
        (alt / "smbios.json").write_text(json.dumps(sm2))
        r = cli("check-fingerprint", "t", "--input-dir", str(alt), "--platforms-dir", td)
        assert r.returncode == 1 and "FINGERPRINT_MISMATCH" in r.stdout, (r.returncode, r.stdout)
        r = cli("confirm", "t", "--input-dir", str(alt), "--platforms-dir", td)
        assert r.returncode == 1
        assert json.loads((Path(td) / "t.json").read_text())["confirmed_at"] is None
        # untrusted profile: confirm refuses
        p = Path(td) / "t.json"
        prof = json.loads(p.read_text())
        prof["trusted"] = False
        p.write_text(json.dumps(prof))
        r = cli("confirm", "t", "--input-dir", str(FIX), "--platforms-dir", td)
        assert r.returncode == 1 and json.loads(p.read_text())["confirmed_at"] is None
        prof["trusted"] = True
        p.write_text(json.dumps(prof))
        assert cli("confirm", "t", "--input-dir", str(FIX), "--platforms-dir", td).returncode == 0
        assert json.loads(p.read_text())["confirmed_at"]
    row("fingerprint")


def test_restore():
    state = {"range": (100, 2400), "sets": []}

    def read():
        return state["range"]

    def setr(lo, hi):
        state["sets"].append((lo, hi))
        state["range"] = (lo, hi)

    cl = pp.ClockLock(2100, 2100, read, setr)
    try:
        with cl:
            assert state["range"] == (2100, 2100)
            raise RuntimeError("probe failed mid-run")
    except RuntimeError:
        pass
    assert cl.original_range == (100, 2400) and cl.restored_range == (100, 2400) and cl.restore_ok
    assert state["range"] == (100, 2400)
    # KeyboardInterrupt also restores
    cl2 = pp.ClockLock(2100, 2100, read, setr)
    try:
        with cl2:
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    assert cl2.restore_ok and state["range"] == (100, 2400)
    with tempfile.TemporaryDirectory() as td:
        assert cli("measure", "--id", "t", "--input-dir", str(FIX), "--platforms-dir", td).returncode == 0
        assert json.loads((Path(td) / "t.json").read_text())["lock"]["applied"] is False
    row("restore")


def test_sampler():
    s = pp.parse_samples("")
    assert s["samples"] == 0 and s["checker_result"] is None
    s = pp.parse_samples((FIX / "checker_log.txt").read_text())
    assert s["samples"] == 121 and s["min_mhz"] == 1450 and s["checker_result"] == "CHECKER_FAIL", s
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "in"
        d.mkdir()
        for f in FIX.iterdir():
            (d / f.name).write_bytes(f.read_bytes())
        (d / "checker_log.txt").write_text("")
        r = cli("measure", "--id", "t", "--input-dir", str(d), "--platforms-dir", td)
        assert r.returncode == 1, (r.returncode, r.stdout)
        prof = json.loads((Path(td) / "t.json").read_text())
        assert prof["clock"]["samples"] == 0 and prof["trusted"] is False
        assert any("sampler never started" in x for x in prof["reasons"]), prof["reasons"]
        # probe output lacking its key -> exit 3, no profile
        (d / "bw_probe.txt").write_text("nothing here\n")
        (Path(td) / "t.json").unlink()
        r = cli("measure", "--id", "t", "--input-dir", str(d), "--platforms-dir", td)
        assert r.returncode == 3 and "bw_probe" in r.stderr and not (Path(td) / "t.json").exists()
    row("sampler")


SYCL_LS = """\
Platform [#1]:
    Name     : Intel(R) oneAPI Unified Runtime over Level-Zero
        Device [#0]:
        Type       : gpu
        Version    : 20.1.0
        Name       : Intel(R) Arc(TM) B580 Graphics
        Global memory size: 12 GB
        Max compute units : 160
"""


def fake_answer(line):
    """Canned target answers keyed on the command text."""
    if "Test-Path" in line:
        return 0, "", ""
    if "Get-FileHash" in line:
        return 0, "ab" * 32 + "\n", ""
    if "GetTempPath" in line:
        return 0, "C:/Temp/exec_target_x\n", ""
    if "sycl-ls" in line:
        return 0, SYCL_LS, ""
    if "Win32_PhysicalMemory" in line:
        return 0, '[{"DataWidth":64,"Speed":8533,"SMBIOSMemoryType":34,"Capacity":1}]', ""
    if "Win32_VideoController" in line:
        return 0, "1.2.3\n", ""
    if "bw_probe.exe" in line:
        return 0, "BW_PROBE_SUSTAINED_GBPS=100.0\n", ""
    if "xmx_probe.exe" in line:
        return 0, "XMX_PROBE_TFLOPS=40.0\n", ""
    return 0, "", ""


def _raise(*a, **k):
    raise AssertionError("direct subprocess call from platform_profile")


def _measure_live(extra, runner=None):
    """pp.main live measure with subprocess.run/Popen patched to raise and time.sleep a no-op."""
    import types
    saved = (pp.subprocess.run, pp.subprocess.Popen, pp.time)
    pp.subprocess.run, pp.subprocess.Popen = _raise, _raise
    pp.time = types.SimpleNamespace(sleep=lambda s: None)
    try:
        with tempfile.TemporaryDirectory() as td:
            rc = pp.main(["measure", "--id", "t", "--runs", "5", "--platforms-dir", td, *extra], runner=runner)
            prof_p = Path(td) / "t.json"
            return rc, (json.loads(prof_p.read_text()) if prof_p.exists() else None)
    finally:
        pp.subprocess.run, pp.subprocess.Popen, pp.time = saved


def test_routed_remote():
    calls = []

    def runner(argv, timeout=None):
        calls.append(list(argv))
        return fake_answer(argv[-1])
    rc, prof = _measure_live(["--exec-target", "remote:box1", "--os", "windows"], runner)
    assert rc in (0, 1) and prof is not None, rc
    assert prof["target"] == {"os": "windows", "exec_target": {"kind": "remote", "ref": "box1"}}, prof["target"]
    assert prof["bandwidth"]["runs_gbps"] == [100.0] * 5 and prof["xmx"]["runs_tflops"] == [40.0] * 5
    assert prof["probes"]["bw_probe"]["sha256"] == "ab" * 32
    assert all(c[0] == "ssh" and "box1" in c for c in calls), calls[:3]
    text = "\n".join(c[-1] for c in calls)
    for needle in ("sycl-ls --verbose", "bw_probe.exe", "xmx_probe.exe", "lock_freq_checker.ps1", "Win32_PhysicalMemory"):
        assert needle in text, needle
    row("routed remote")


def test_routed_local_default():
    import exec_target as et
    calls = []

    class Fake(et.LocalExec):
        def run(self, cmd, timeout=None, cwd=None):
            calls.append(list(cmd))
            return fake_answer(" ".join(cmd))

        def exists(self, path):
            return True

        def sha256(self, path):
            return "cd" * 32
    saved = et._KINDS["local"]
    et._KINDS["local"] = lambda ref, runner: Fake()
    try:
        rc, prof = _measure_live(["--os", "windows"])
    finally:
        et._KINDS["local"] = saved
    assert rc in (0, 1) and prof["target"] == {"os": "windows", "exec_target": {"kind": "local", "ref": None}}
    assert any("bw_probe.exe" in " ".join(c) for c in calls)
    row("routed local")


def test_non_windows_refused():
    import contextlib
    import io
    calls = []

    def runner(argv, timeout=None):
        calls.append(argv)
        return 0, "", ""
    macos = json.dumps({"kind": "remote", "ref": "box1", "os": "macos"})
    err = io.StringIO()
    with contextlib.redirect_stderr(err), tempfile.TemporaryDirectory() as td:
        rc = pp.main(["measure", "--id", "t", "--platforms-dir", td, "--exec-target", macos], runner=runner)
        assert not (Path(td) / "t.json").exists()
    assert rc == 2 and "unsupported-os-op macos measure" in err.getvalue() and "platforms[] source: user" in err.getvalue()
    assert calls == [], calls
    # --os linux is not refused by the guard (it reaches the device query, which asks the runner)
    err = io.StringIO()
    with contextlib.redirect_stderr(err), tempfile.TemporaryDirectory() as td:
        pp.main(["measure", "--id", "t", "--platforms-dir", td, "--exec-target", "remote:box1", "--os", "linux"], runner=runner)
    assert "unsupported-os-op" not in err.getvalue() and calls, (err.getvalue(), calls)
    # a remote target without a known os is refused too (no silent Windows assumption)
    calls.clear()
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert pp.main(["measure", "--id", "t", "--exec-target", "remote:box1"], runner=runner) == 2
    assert calls == []
    row("non-windows refused")


def test_no_direct_subprocess():
    import re
    src = Path(pp.__file__).read_text(encoding="utf-8")
    assert not re.search(r"subprocess\.(run|Popen|call|check_output)\(", src), "direct subprocess call in platform_profile.py"
    row("no direct subprocess")


# ---------- linux plumbing (WP28c1) ----------

import shlex  # noqa: E402
from exec_target import SshPosixExec as _SshPosixExec  # noqa: E402
_SSH_ENV_PREFIX = _SshPosixExec.PROFILE_PREFIX + _SshPosixExec.ENV_PREFIX
import _test_platform_linux as tl  # noqa: E402

try:
    import pytest
except ImportError:  # script form on a box without pytest: `__main__` installs the fake itself
    pytest = None

if pytest is not None:

    @pytest.fixture(autouse=True)
    def _fake_find_tool():
        """Under pytest the `__main__` installer never runs: install the fake `find_tool` for each test of this module only
        and restore the original after it, so nothing leaks into sibling modules."""
        saved = tl.oneapi_env.find_tool
        tl.install_fake_find_tool()
        try:
            yield
        finally:
            tl.oneapi_env.find_tool = saved


WIN_FP_SHA = "a81f746181b4b80593df3bec318da1b1d669c621c6f3d61f528c89de99f24ede"  # taken from the code before the edit


class LinuxRunner:
    """ssh runner: unwraps `bash -c <quoted>` and answers through tl.FakeLinux plus the staging/build argv."""

    def __init__(self, dmi=tl.DMI):
        self.fake = tl.FakeLinux(cards=(1,), dmi=dmi)
        self.calls = []

    def __call__(self, argv, timeout=None):
        self.calls.append(list(argv))
        if argv[0] == "scp":
            return 0, "", ""
        line = argv[-1]
        assert argv[0] == "ssh" and line.startswith("bash -c "), argv
        inner_line = shlex.split(line[len("bash -c "):])[0]
        assert inner_line.startswith(_SSH_ENV_PREFIX), inner_line
        inner_line = inner_line.replace(_SSH_ENV_PREFIX, "", 1)
        cmd = shlex.split(inner_line)
        if cmd[:2] == ["sh", "-c"] and "mktemp" in cmd[2]:
            return 0, "/tmp/laiath-verify/exec_target_ab12cd34\n", ""
        if cmd[0] in ("mkdir", "sed", "rm"):
            return 0, "", ""
        return self.fake.run(cmd)


def _with_made_target(fn):
    import exec_target as et
    made = []
    orig = et.make_target

    def spy(spec, runner=None):
        t = orig(spec, runner)
        made.append(t)
        return t
    et.make_target = spy
    try:
        return fn(), made
    finally:
        et.make_target = orig


def test_linux_cli_target():
    import contextlib
    import io
    import exec_target as et
    spec = ["--exec-target", "remote:ops@labbox-a", "--os", "linux"]
    r = LinuxRunner()
    with tempfile.TemporaryDirectory() as td:
        # measure over replay: target class and stored spec, no command
        rc, made = _with_made_target(lambda: pp.main(
            ["measure", "--id", "t", "--input-dir", str(FIX), "--platforms-dir", td, *spec], runner=r))
        assert rc == 0 and isinstance(made[0], et.SshPosixExec), (rc, made)
        prof = json.loads((Path(td) / "t.json").read_text())
        assert prof["target"]["exec_target"] == {"kind": "remote", "ref": "ops@labbox-a", "os": "linux"}, prof["target"]
        # live check-fingerprint / confirm over the fake: the stored profile comes from the same device query
        a = type("A", (), {"input_dir": None, "device": 0, "id": "t", "card": None})()
        tgt = et.make_target({"kind": "remote", "ref": "ops@labbox-a", "os": "linux"}, r)
        fp = pp.fingerprint(*pp.query_device(a, tgt, "linux"))
        (Path(td) / "t.json").write_text(json.dumps({"fingerprint": fp, "fingerprint_sha": pp.fingerprint_sha(fp),
                                                     "trusted": True, "confirmed_by": None, "confirmed_at": None}))
        assert fp["mem_speed"] == "8533 MT/s" and fp["pci_id"] == "8086:b082" and fp["kernel_driver"] == "xe", fp
        r.calls.clear()
        for cmd in ("check-fingerprint", "confirm"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc, made = _with_made_target(lambda: pp.main([cmd, "t", "--platforms-dir", td, *spec], runner=r))
            assert rc == 0 and isinstance(made[0], et.SshPosixExec), (cmd, rc, out.getvalue())
            assert ("FINGERPRINT_OK" if cmd == "check-fingerprint" else "CONFIRMED") in out.getvalue(), out.getvalue()
        assert r.calls and all(c[0] in ("ssh", "scp") for c in r.calls)
        assert all(c[-1].startswith("bash -c ") and "powershell" not in " ".join(c).lower() for c in r.calls if c[0] == "ssh")
        # changed mem_speed -> mismatch
        r2 = LinuxRunner(dmi=tl.DMI.replace("8533", "6400"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = pp.main(["check-fingerprint", "t", "--platforms-dir", td, *spec], runner=r2)
        assert rc == 1 and "FINGERPRINT_MISMATCH mem_speed" in out.getvalue(), out.getvalue()
        # the windows spec path still builds SshExec
        rc, made = _with_made_target(lambda: pp.main(
            ["measure", "--id", "w", "--input-dir", str(FIX), "--platforms-dir", td,
             "--exec-target", "remote:box1", "--os", "windows"], runner=r))
        assert isinstance(made[0], et.SshExec) and not isinstance(made[0], et.SshPosixExec)
    row("linux cli target")


def test_linux_defaults():
    # without --lock-clock a linux live measure writes no sysfs and starts no watchdog
    f = LiveFake()
    rc, prof, _ = _live(f, [])
    text = " ".join(" ".join(c) for c in f.argvs)
    assert rc == 0 and "tee" not in text and "laiath-freq-watchdog" not in text and prof["lock"] == {"applied": False}, (rc, text)
    # windows with --lock-mhz omitted still locks LOCK_MHZ
    calls = []

    def runner(argv, timeout=None):
        calls.append(argv)
        return fake_answer(argv[-1])
    saved = pp.make_sysman_reader, pp.make_lock_setter, pp._sysman_exe
    sets = []
    pp.make_sysman_reader = lambda sysman, tgt: (lambda: (100, 2400))
    pp.make_lock_setter = lambda tools, tgt: (lambda lo, hi: sets.append((lo, hi)))
    pp._sysman_exe = lambda opt, tgt: "x"
    try:
        rc, prof = _measure_live(["--exec-target", "remote:box1", "--os", "windows", "--lock-clock"], runner)
    finally:
        pp.make_sysman_reader, pp.make_lock_setter, pp._sysman_exe = saved
    assert sets[0] == (pp.LOCK_MHZ, pp.LOCK_MHZ), sets
    assert prof["lock"]["applied"] is True and prof["lock"]["min_mhz"] == pp.LOCK_MHZ, prof["lock"]
    row("linux defaults")


def test_fingerprint_linux_keys():
    entry = {"name": "GPU", "eu_count": 192}
    sm = json.loads((FIX / "smbios.json").read_text())
    assert pp.fingerprint_sha(pp.fingerprint(entry, sm, "1.0")) == WIN_FP_SHA
    lin = dict(sm, mem_total_gib=64, pci_id="8086:b082", kernel_driver="xe", mem_type="LPDDR5", mem_speed="8533 MT/s")
    fp = pp.fingerprint(entry, lin, "1.0")
    sha = pp.fingerprint_sha(fp)
    assert sha != WIN_FP_SHA
    assert all(fp[k] == lin[k] for k in ("mem_total_gib", "pci_id", "kernel_driver", "mem_type", "mem_speed"))
    assert pp.fingerprint_sha(pp.fingerprint(entry, dict(lin, mem_speed="6400 MT/s"), "1.0")) != sha
    row("fingerprint linux keys")


class StageTarget:
    """Recording target for stage_tools / build_probe."""
    is_local = False

    def __init__(self, rcs=None, sycl=tl.SYCL_LS):
        self.argvs, self.puts, self.rcs, self.sycl = [], [], rcs or {}, sycl

    def tmp(self, name):
        return "/tmp/fake/" + name

    def put(self, src, dst):
        self.puts.append((str(src), str(dst)))

    def run(self, cmd, timeout=None, cwd=None):
        cmd = [str(c) for c in cmd]
        self.argvs.append(cmd)
        if "sycl-ls" in cmd:
            return 0, self.sycl, ""
        if cmd[0] == "icpx" and cmd[1] == "--version":
            return 0, "Intel icpx 2025.3\nline2\n", ""
        if cmd[0] == "bash" and cmd[1].endswith("build.sh"):
            return self.rcs.get("aot", 0), "", ""
        return 0, "", ""


def test_stage_and_build():
    import exec_target as et
    t = StageTarget()
    assert pp.stage_tools(t, "/tmp/fake/tools") == "/tmp/fake/tools"
    rels = [d[len("/tmp/fake/tools/"):] for _, d in t.puts]
    assert sorted(rels) == sorted(["lock_freq.sh", "bw_probe/bw_probe.cpp", "bw_probe/build.sh",
                                   "xmx_probe/xmx_probe.cpp", "xmx_probe/build.sh"]), rels
    assert all(Path(s).is_file() and s.startswith(pp.REPO.as_posix()) for s, _ in t.puts)
    assert t.argvs[0] == ["mkdir", "-p", "/tmp/fake/tools", "/tmp/fake/tools/bw_probe", "/tmp/fake/tools/xmx_probe"], t.argvs[0]
    sed = t.argvs[-1]
    assert sed[:3] == ["sed", "-i", "s/\\r$//"] and sorted(sed[3:]) == sorted(
        "/tmp/fake/tools/" + x for x in ("lock_freq.sh", "bw_probe/build.sh", "xmx_probe/build.sh")), sed

    # local linux target: patched _KINDS["local"], real temp dir, mkdir/sed emulated; files exist and .sh has no CR
    class Loc(et.LocalExec):
        def run(self, cmd, timeout=None, cwd=None):
            cmd = [str(c) for c in cmd]
            if cmd[0] == "mkdir":
                for d in cmd[2:]:
                    os.makedirs(d, exist_ok=True)
            elif cmd[0] == "sed":
                for f in cmd[3:]:
                    Path(f).write_bytes(Path(f).read_bytes().replace(b"\r", b""))
            return 0, "", ""
    saved = et._KINDS["local"]
    et._KINDS["local"] = lambda ref, runner: Loc()
    try:
        lt = et.make_target("local")
        scratch = lt.tmp("tools")
        pp.stage_tools(lt, scratch)
        for rel in pp.STAGE_FILES:
            assert (Path(scratch) / rel).is_file(), rel
        assert b"\r" not in (Path(scratch) / "lock_freq.sh").read_bytes()
        lt.cleanup()
    finally:
        et._KINDS["local"] = saved
    # a missing local source -> EnvError naming the submodule
    saved_files = pp.STAGE_FILES
    pp.STAGE_FILES = saved_files + ("nope/missing.sh",)
    try:
        pp.stage_tools(StageTarget(), "/tmp/fake/tools")
        raise AssertionError("no EnvError")
    except pp.EnvError as e:
        assert "kernel_optimizer" in str(e)
    finally:
        pp.STAGE_FILES = saved_files
    # AOT with a device from Architecture
    t = StageTarget()
    b = pp.build_probe(t, "bw_probe", None)
    assert b == {"mode": "aot", "device": "ptl-h", "icpx": "Intel icpx 2025.3"}, b
    assert ["bash", "/tmp/fake/tools/bw_probe/build.sh", "ptl-h"] in t.argvs
    assert ["env", "ONEAPI_DEVICE_SELECTOR=level_zero:gpu", "sycl-ls", "--verbose"] in t.argvs
    # explicit device wins, no sycl-ls
    t = StageTarget()
    assert pp.build_probe(t, "xmx_probe", "bmg")["device"] == "bmg" and not any("sycl-ls" in c for c in t.argvs)
    # AOT rc != 0 -> JIT
    t = StageTarget(rcs={"aot": 1})
    b = pp.build_probe(t, "bw_probe", "ptl-h")
    assert b["mode"] == "jit" and b["device"] is None, b
    assert ["icpx", "/tmp/fake/tools/bw_probe/bw_probe.cpp", "-o", "/tmp/fake/tools/bw_probe/bw_probe.exe", "-fsycl",
            "-fsycl-targets=spir64", "-O2"] in t.argvs
    # no Architecture -> JIT, build.sh never run
    t = StageTarget(sycl=tl.SYCL_LS.replace("        Architecture: intel_gpu_ptl_h\n", ""))
    b = pp.build_probe(t, "bw_probe", None)
    assert b["mode"] == "jit" and not any(c[0] == "bash" for c in t.argvs), (b, t.argvs)
    row("stage and build")


# ---------- linux live loop (WP28c2) ----------

DEV = "Intel(R) Graphics [0xb082]"


class LiveFake(tl.FakeLinux):
    """Recording linux target: in-memory sysfs + files, staging/build/probe/sampler/watchdog answers.
    kill_lock_after: reset sysfs to the default range after that many probe runs (RT-3)."""

    def __init__(self, probe_rc_at=None, kill_lock_after=None, probe_device=DEV, **kw):
        super().__init__(**kw)
        self.files, self.puts, self.probe_calls, self.cleaned = {}, [], {}, 0
        self.watchdog_starts = self.watchdog_cancels = 0
        self.probe_rc_at, self.kill_lock_after, self.probe_device = probe_rc_at, kill_lock_after, probe_device
        self.nprobes = 0
        self.log = "/tmp/fake/checker.log"

    def tmp(self, name):
        return "/tmp/fake/" + name

    def put(self, src, dst):
        self.puts.append(dst)

    def exists(self, path):
        return path in self.files

    def sha256(self, path):
        return "ab" * 32

    def read_text(self, path):
        return self.files.get(path, "")

    def write_text(self, path, text):
        self.files[path] = text
        if path.endswith("checker.stop"):
            self.files[self.log] = self.files.get(self.log, "") + "CHECKER_PASS min_seen=2100 target=2100\n"

    def cleanup(self):
        self.cleaned += 1

    def run(self, cmd, timeout=None, cwd=None):
        cmd = [str(c) for c in cmd]
        if cmd[0] in ("mkdir", "sed", "icpx") or (cmd[0] == "bash" and cmd[1].endswith("build.sh")):
            self.argvs.append(cmd)
            return 0, "icpx 2025.3\n" if cmd[0] == "icpx" else "", ""
        if cmd[0] == "ocloc":
            self.argvs.append(cmd)
            return 1, "", "not found"
        if cmd[:2] == ["sh", "-c"] and "setsid" in cmd[2]:
            self.argvs.append(cmd)
            self.watchdog_starts += 1
            return 0, "", ""
        if cmd[:2] == ["sh", "-c"] and "kill -TERM" in cmd[2]:
            self.argvs.append(cmd)
            self.watchdog_cancels += 1
            return 0, "", ""
        if cmd[0] == "sh" and cmd[1].endswith("sampler.sh"):
            self.argvs.append(cmd)
            self.files[self.log] = ""
            return 0, "", ""
        if cmd[:2] == ["env", "ONEAPI_DEVICE_SELECTOR=level_zero:gpu"] and cmd[2].endswith(".exe"):
            self.argvs.append(cmd)
            name = "bw_probe" if "bw_probe" in cmd[2] else "xmx_probe"
            n = self.probe_calls[name] = self.probe_calls.get(name, 0) + 1
            self.nprobes += 1
            if self.probe_rc_at == self.nprobes:
                return 3, "", "probe crashed"
            if self.kill_lock_after == self.nprobes:
                self.sysfs.update(min_freq=900, max_freq=2500)
            self.files[self.log] = self.files.get(self.log, "") + "".join("SAMPLE %d 2100\n" % i for i in range(4))
            val = 50.0 if n == 1 else 100.0  # run 1 is the warm-up (must be discarded)
            if name == "bw_probe":
                return 0, "Device: %s\nNominal peak: 120.0\nBW_PROBE_MIN_GBPS=90.000\nBW_PROBE_SUSTAINED_GBPS=%.3f\n" % (
                    self.probe_device, val), ""
            return 0, "Device: %s\nXMX_PROBE_TFLOPS=%.3f\n" % (self.probe_device, val / 2), ""
        return super().run(cmd, timeout, cwd)


def _live(fake, extra, raw_dir=None, out=None, td=None):
    """pp.main live linux measure over `fake` (patched local kind, no direct subprocess, no sleep)."""
    import contextlib
    import io
    import types
    import exec_target as et
    saved = (et._KINDS["local"], pp.subprocess.run, pp.subprocess.Popen, pp.time)
    et._KINDS["local"] = lambda ref, runner: fake
    pp.subprocess.run, pp.subprocess.Popen = _raise, _raise
    pp.time = types.SimpleNamespace(sleep=lambda s: None)
    err = io.StringIO()
    out = io.StringIO() if out is None else out
    try:
        with (contextlib.nullcontext(td) if td else tempfile.TemporaryDirectory()) as td, \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            args = ["measure", "--id", "t", "--runs", "5", "--platforms-dir", td, "--os", "linux", *extra]
            if raw_dir:
                args += ["--raw-dir", raw_dir]
            rc = pp.main(args)
            p = Path(td) / "t.json"
            return rc, (json.loads(p.read_text()) if p.exists() else None), err.getvalue()
    finally:
        et._KINDS["local"], pp.subprocess.run, pp.subprocess.Popen, pp.time = saved


def test_linux_live_ok():
    f = LiveFake()
    rc, prof, err = _live(f, ["--lock-clock"])
    assert rc == 0 and prof["trusted"] is True and prof["reasons"] == [], (rc, prof and prof["reasons"], err)
    assert prof["bandwidth"]["runs_gbps"] == [100.0] * 5 and prof["xmx"]["runs_tflops"] == [50.0] * 5, prof["bandwidth"]
    assert f.probe_calls == {"bw_probe": 6, "xmx_probe": 6}, f.probe_calls  # warm-up + 5 counted
    assert sorted(f.puts) == sorted("/tmp/fake/tools/" + x for x in pp.STAGE_FILES), f.puts
    for n in ("bw_probe", "xmx_probe"):
        pr = prof["probes"][n]
        assert pr["build"]["mode"] == "aot" and pr["sha256"] == "ab" * 32 and pr["path"].startswith(pp.TOOLS_REL), pr
    lk = prof["lock"]
    assert lk["restore_ok"] is True and lk["held_at_end"] is True and lk["restored_range"] == [900, 2500], lk
    assert lk["original_range"] == [900, 2500] and lk["sysfs"].endswith("/card1/device/tile0/gt0/freq0") and lk["min_mhz"] == 2100, lk
    assert prof["confirmed_by"] is None and prof["target"] == {"os": "linux", "exec_target": {"kind": "local", "ref": None}}
    assert f.sysfs["min_freq"] == 900 and f.sysfs["max_freq"] == 2500
    assert f.watchdog_starts == 1 and f.watchdog_cancels == 1 and f.cleaned == 1, (f.watchdog_starts, f.watchdog_cancels)
    assert prof["clock"]["samples"] == 24 and prof["clock"]["median_mhz"] == 2100 and prof["clock"]["max_mhz"] == 2100, prof["clock"]
    assert any(c[:3] == ["bash", "/tmp/fake/tools/lock_freq.sh", "2100"] for c in f.argvs)
    assert any(c[:2] == ["sh", "/tmp/fake/sampler.sh"] and c[-1] == "3600" for c in f.argvs)
    row("linux live ok")


def test_linux_live_failures():
    # probe nonzero mid-run: exit 2, range restored, watchdog cancelled, cleanup called
    f = LiveFake(probe_rc_at=4)
    rc, prof, err = _live(f, ["--lock-clock"])
    assert rc == 2 and prof is None and "probe crashed" in err, (rc, err)
    assert (f.sysfs["min_freq"], f.sysfs["max_freq"]) == (900, 2500) and f.watchdog_cancels == 1 and f.cleaned == 1
    # readback mismatch after restore: fallback runs once, trusted False
    f = LiveFake(ignore_restore=True)
    rc, prof, err = _live(f, ["--lock-clock"])
    assert rc == 1 and prof["trusted"] is False and "clock range restore failed" in prof["reasons"], prof and prof["reasons"]
    assert prof["lock"]["restore_ok"] is False and f.watchdog_cancels == 0
    assert sum(1 for c in f.argvs if c[:1] == ["bash"] and c[2:3] == ["restore"]) == 1
    # sysfs reset to the default range midway: lock lost
    f = LiveFake(kill_lock_after=3)
    rc, prof, err = _live(f, ["--lock-clock"])
    assert rc == 1 and prof["trusted"] is False and "lock lost" in prof["reasons"] and prof["lock"]["held_at_end"] is False, prof["reasons"]
    # out-of-range lock: exit 2, no tee
    f = LiveFake()
    rc, prof, err = _live(f, ["--lock-clock", "--lock-mhz", "3000"])
    assert rc == 2 and "outside the supported range" in err and not any("tee" in " ".join(c) for c in f.argvs), err
    # box already locked: exit 2, nothing written
    f = LiveFake(rng=(2100, 2100))
    rc, prof, err = _live(f, ["--lock-clock"])
    assert rc == 2 and "clock not at default range" in err and not any("tee" in " ".join(c) or "lock_freq" in " ".join(c) for c in f.argvs), err
    assert (f.sysfs["min_freq"], f.sysfs["max_freq"]) == (2100, 2100) and f.watchdog_starts == 0
    # probe ran on another card/device than the fingerprint device
    f = LiveFake(cards=(1, 2), probe_device="Intel(R) Arc(TM) B580")
    rc, prof, err = _live(f, ["--lock-clock", "--card", "1"])
    assert rc == 2 and DEV in err and "B580" in err and (f.sysfs["min_freq"], f.sysfs["max_freq"]) == (900, 2500), err
    assert f.watchdog_cancels == 1
    row("linux live failures")


def test_linux_live_raw_replay():
    with tempfile.TemporaryDirectory() as raw:
        f = LiveFake()
        rc, prof, _ = _live(f, ["--lock-clock"], raw_dir=raw)
        assert rc == 0
        for n in ("bw_probe.txt", "xmx_probe_runs.txt", "checker_log.txt", "smbios.json", "sycl-ls.txt", "ocloc.txt",
                  "sys.txt", "freq.txt", "dmidecode.txt"):
            assert (Path(raw) / n).is_file(), n
        bw = (Path(raw) / "bw_probe.txt").read_text()
        assert pp.parse_bw(bw)["sustained"] == [100.0] * 5 and "Nominal peak" in bw  # warm-up excluded
        with tempfile.TemporaryDirectory() as td:
            g = LiveFake()
            import exec_target as et
            saved = et._KINDS["local"]
            et._KINDS["local"] = lambda ref, runner: g
            try:
                rc2 = pp.main(["measure", "--id", "t", "--input-dir", raw, "--os", "linux", "--platforms-dir", td])
            finally:
                et._KINDS["local"] = saved
            p2 = json.loads((Path(td) / "t.json").read_text())
        assert rc2 == 0 and g.argvs == [], g.argvs
        assert p2["bandwidth"]["median_gbps"] == prof["bandwidth"]["median_gbps"] == 100.0
        assert p2["fingerprint"] == prof["fingerprint"]
    row("linux live raw replay")


class OverrideFake(LiveFake):
    """A device listed in a probe-override file: the override probes print RESULT lines (several per run)."""

    def run(self, cmd, timeout=None, cwd=None):
        c = [str(x) for x in cmd]
        if c[:2] == ["env", "ONEAPI_DEVICE_SELECTOR=level_zero:gpu"] and c[2].endswith(".exe"):
            self.argvs.append(c)
            self.files[self.log] = self.files.get(self.log, "") + "".join("SAMPLE %d 2400\n" % i for i in range(4))
            dev = "Device: %s\n" % self.probe_device
            if "bw_probe" in c[2]:
                return 0, dev + "RESULT sg16 x32 %8.1f GB/s\nRESULT sg32 x16 %8.1f GB/s\n" % (90.0, 101.5), ""
            case = c[3]
            if case == "pair_bf16":
                return 0, dev + "RESULT pair_bf16   chains=4  1.0 ms 60.00 TFLOPS\nRESULT pair_bf16   chains=8  1.0 ms 61.25 TFLOPS\n" \
                    "RESULT dpas_bf16   chains=8  1.0 ms 30.00 TFLOPS\n", ""
            vals = {"dpas_s8": 61.0, "pair_hf8": 122.0, "xve_fp16": 3.9}
            if case in vals:
                return 0, dev + "RESULT %-11s chains=8  1.0 ms %.2f TFLOPS\n" % (case, vals[case]), ""
            return 2, "", "unknown case"
        return super().run(cmd, timeout, cwd)


def test_linux_live_probe_override():
    """A pci id listed in the override file: its probes are staged / built / run with their args, the run value is the
    best RESULT of the named case, extra formats are measured once, the lock is lock_mhz clamped to RP0, int8_peak_x is
    recorded, and a raw replay reproduces the profile. Fake ids only (the real overlay is internal)."""
    ov = {"overrides": [{"id": "fake-part", "pci_device_ids": ["0xB082"], "lock_mhz": 2400,
                         "build_flags": ["-fsycl", "-O2", "-fsycl-targets=fake_target"],
                         "bw": {"src": "bw_probe/bw_oneshot_probe.cpp", "args": [2]},
                         "xmx": {"src": "xmx_probe/xmx_dtype_probe.cpp", "args": ["pair_bf16"], "case": "pair_bf16"},
                         "formats": {"int8": ["dpas_s8"], "fp8": ["pair_hf8"], "xve_fp16": ["xve_fp16"]},
                         "int8_peak_x": 1.0}]}
    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as raw:
        ovf = Path(td) / "ov.json"
        ovf.write_text(json.dumps(ov), encoding="utf-8")
        f = OverrideFake()
        rc, prof, err = _live(f, ["--lock-clock", "--probe-overrides", str(ovf)], raw_dir=raw)
        assert rc == 0 and prof["trusted"] is True, (rc, prof and prof["reasons"], err)
        assert prof["bandwidth"]["runs_gbps"] == [101.5] * 5 and prof["xmx"]["runs_tflops"] == [61.25] * 5, prof
        assert prof["xmx"]["formats_tflops"] == {"int8": 61.0, "fp8": 122.0, "xve_fp16": 3.9}, prof["xmx"]
        assert prof["xmx"]["int8_sustained_tflops"] == 61.0 and prof["xmx"]["int8_peak_x"] == 1.0, prof["xmx"]
        assert prof["probe_override"]["id"] == "fake-part", prof["probe_override"]
        assert sorted(f.puts) == sorted("/tmp/fake/tools/" + x for x in
                                        ("lock_freq.sh", "bw_probe/bw_oneshot_probe.cpp",
                                         "xmx_probe/xmx_dtype_probe.cpp")), f.puts
        builds = [c for c in f.argvs if c[0] == "icpx" and "--version" not in c]
        assert len(builds) == 2 and all("-fsycl-targets=fake_target" in c for c in builds), builds
        assert prof["probes"]["xmx_probe"]["args"] == ["pair_bf16"] and prof["probes"]["bw_probe"]["args"] == ["2"]
        assert prof["lock"]["min_mhz"] == 2400, prof["lock"]
        runs = [c for c in f.argvs if c[:1] == ["env"] and c[2].endswith("xmx_dtype_probe.exe")]
        assert [c[3] for c in runs] == ["pair_bf16"] * 6 + ["dpas_s8", "pair_hf8", "xve_fp16"], runs
        assert (Path(raw) / "xmx_formats.txt").is_file() and (Path(raw) / "probe_override.json").is_file()
        with tempfile.TemporaryDirectory() as td2:
            g = LiveFake()
            import exec_target as et
            saved = et._KINDS["local"]
            et._KINDS["local"] = lambda ref, runner: g
            try:
                rc2 = pp.main(["measure", "--id", "t", "--input-dir", raw, "--os", "linux", "--platforms-dir", td2])
            finally:
                et._KINDS["local"] = saved
            p2 = json.loads((Path(td2) / "t.json").read_text())
        assert rc2 == 0 and p2["xmx"]["sustained_tflops"] == 61.25 and p2["bandwidth"]["median_gbps"] == 101.5, p2
        assert p2["xmx"]["formats_tflops"] == prof["xmx"]["formats_tflops"] and p2["xmx"]["int8_peak_x"] == 1.0, p2
    # no override for this pci id -> the default probes (LiveFake's default sysfs id b082 is not listed)
    ov["overrides"][0]["pci_device_ids"] = ["dead"]
    with tempfile.TemporaryDirectory() as td:
        ovf = Path(td) / "ov.json"
        ovf.write_text(json.dumps(ov), encoding="utf-8")
        f = LiveFake()
        rc, prof, err = _live(f, ["--lock-clock", "--probe-overrides", str(ovf)])
        assert rc == 0 and prof["probe_override"] is None and "formats_tflops" not in prof["xmx"], prof
        assert sorted(f.puts) == sorted("/tmp/fake/tools/" + x for x in pp.STAGE_FILES), f.puts
    assert pp.probe_override_for("8086:b082", [{"pci_device_ids": ["b082"]}]) is not None
    assert pp.probe_override_for(None, [{"pci_device_ids": ["b082"]}]) is None
    assert pp.parse_result_max("RESULT a x 1.0 ms 5.00 TFLOPS\nRESULT b x 1.0 ms 9.00 TFLOPS\n", "a") == 5.0
    assert pp.parse_result_max("nothing") is None
    row("linux live probe override")


def _with_stub_tools(fn):
    """Run fn() with a REPO whose kernel_optimizer tools hold the staged files (the submodule may be absent)."""
    with tempfile.TemporaryDirectory() as repo:
        for rel in pp.STAGE_FILES:
            p = Path(repo) / pp.TOOLS_REL / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("stub\n", encoding="utf-8")
        saved = pp.REPO
        pp.REPO = Path(repo)
        try:
            return fn()
        finally:
            pp.REPO = saved


class _BuildFails(LiveFake):
    """The probe build fails: build.sh and the JIT icpx compile both exit 1."""

    def run(self, cmd, timeout=None, cwd=None):
        cmd = [str(c) for c in cmd]
        if (cmd[0] == "bash" and cmd[1].endswith("build.sh")) or (cmd[0] == "icpx" and "--version" not in cmd):
            self.argvs.append(cmd)
            return 1, "", "compile error"
        return super().run(cmd, timeout, cwd)


class _SeesMarker(LiveFake):
    """Reads the in-flight marker file the first time the measure stages its tools."""

    def __init__(self, marker, **kw):
        super().__init__(**kw)
        self.marker, self.seen = marker, None

    def run(self, cmd, timeout=None, cwd=None):
        if self.seen is None and str(cmd[0]) == "mkdir":
            self.seen = self.marker.read_text(encoding="utf-8") if self.marker.exists() else ""
        return super().run(cmd, timeout, cwd)


def _phases(text):
    return [ln.split()[1] for ln in text.splitlines() if ln.startswith("MEASURE-PHASE ")]


def test_measure_prints_phase_lines_before_a_build_failure():
    import io
    import re
    out = io.StringIO()
    rc, prof, err = _with_stub_tools(lambda: _live(_BuildFails(), ["--lock-clock"], out=out))
    assert rc == 2 and prof is None and "build failed" in err, (rc, err)
    assert _phases(out.getvalue()) == ["query", "stage", "build-start"], out.getvalue()
    first = out.getvalue().splitlines()[0]
    assert re.fullmatch(r"MEASURE-PHASE query \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", first), first
    row("measure phase lines before a build failure")


def test_measure_phase_order_on_a_full_run():
    import io
    out = io.StringIO()
    rc, prof, err = _with_stub_tools(lambda: _live(LiveFake(), ["--lock-clock"], out=out))
    assert rc == 0, (rc, err)
    assert _phases(out.getvalue()) == ["query", "stage", "build-start", "build-done", "sampler", "bw", "xmx",
                                       "write"], out.getvalue()
    row("measure phase order on a full run")


def test_measure_marker_exists_during_a_run_and_is_removed_after():
    with tempfile.TemporaryDirectory() as td:
        marker = Path(td) / "t.measuring"
        f = _SeesMarker(marker)
        rc, prof, err = _with_stub_tools(lambda: _live(f, ["--lock-clock"], td=td))
        assert rc == 0, (rc, err)
        seen = json.loads(f.seen)
        assert seen["pid"] == os.getpid() and seen["started_at"], f.seen
        assert not marker.exists()
        rc, prof, err = _with_stub_tools(lambda: _live(_BuildFails(), ["--lock-clock"], td=td))
        assert rc == 2 and not marker.exists(), (rc, err)
    row("measure marker lifecycle")


if __name__ == "__main__":
    tl.install_fake_find_tool()
    test_routed_remote()
    test_routed_local_default()
    test_non_windows_refused()
    test_no_direct_subprocess()
    test_trust()
    test_window_and_eu()
    test_fingerprint()
    test_restore()
    test_sampler()
    test_linux_cli_target()
    test_linux_defaults()
    test_fingerprint_linux_keys()
    test_stage_and_build()
    test_linux_live_ok()
    test_linux_live_failures()
    test_linux_live_raw_replay()
    test_linux_live_probe_override()
    test_measure_prints_phase_lines_before_a_build_failure()
    test_measure_phase_order_on_a_full_run()
    test_measure_marker_exists_during_a_run_and_is_removed_after()
