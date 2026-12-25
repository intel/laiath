#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for platform_linux.py: fake Linux targets, local sh with a stub for the privileged helper.
Prints `platform_profile restore ok` (clock rows) and `platform_linux <row> ok`. No ssh, no real sysfs."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
SCRIPTS = (HERE / "..").resolve()
sys.path.insert(0, str(SCRIPTS))
import exec_target  # noqa: E402
import platform_linux as pl  # noqa: E402
import platform_profile as pp  # noqa: E402
import oneapi_env  # noqa: E402


def install_fake_find_tool():
    """FakeLinux is a local target: the real lookup would need oneAPI on this box, so the selftests (run as scripts) make
    find_tool answer the bare name. Called from each script's `__main__` block, never at import: an import-time
    assignment leaked into every pytest module that merely imports this helper (the PATH test of
    test_platform_linux_sycl_ls then saw the bare name)."""
    oneapi_env.find_tool = lambda name, env=None: name


FREQ0 = "/sys/class/drm/card1/device/tile0/gt0/freq0"
HAVE_SH = shutil.which("sh") is not None


def row(name):
    print("platform_linux %s ok" % name)


SYCL_LS = """Platform [#1]:
    Name: Intel(R) oneAPI Unified Runtime over Level-Zero
    Device [#0]:
        Type: gpu
        Name: Intel(R) Graphics [0xb082]
        Driver version: 1.6.31294
        Architecture: intel_gpu_ptl_h
        Device ID: 0xb082
        Global memory size: 68719476736
"""

DMI = """Handle 0x0010, DMI type 17, 40 bytes
Memory Device
\tSize: No Module Installed
\tType: Unknown

Handle 0x0011, DMI type 17, 40 bytes
Memory Device
\tSize: 32 GB
\tType: LPDDR5
\tSpeed: 8533 MT/s
\tConfigured Memory Speed: 8533 MT/s
"""


class FakeLinux(exec_target.LocalExec):
    """In-memory sysfs; records every argv. ignore_restore: writes of the original range are dropped."""

    def __init__(self, cards=(1,), rng=(900, 2500), ignore_restore=False, dmi=None):
        super().__init__()
        self.cards = cards
        self.sysfs = {"min_freq": rng[0], "max_freq": rng[1], "rp0_freq": 2500, "rpe_freq": 900, "cur_freq": 2100}
        self.orig = rng
        self.ignore_restore = ignore_restore
        self.dmi = dmi
        self.argvs = []

    def run(self, cmd, timeout=None, cwd=None):
        cmd = [str(c) for c in cmd]
        self.argvs.append(cmd)
        if cmd[:2] == ["sh", "-c"]:
            m = re.fullmatch(r"echo (\d+) \| sudo -n tee (\S+)/(min_freq|max_freq) >/dev/null", cmd[2])
            if m:
                if self.ignore_restore and int(m.group(1)) in self.orig:
                    return 0, "", ""
                self.sysfs[m.group(3)] = int(m.group(1))
                return 0, "", ""
            if "ls -d" in cmd[2]:
                return 0, "".join("/sys/class/drm/card%d/device/tile0/gt0/freq0\n" % c for c in self.cards), ""
            if "MEMKB" in cmd[2]:
                return 0, "MEMKB=67108864\nVENDOR=0x8086\nDEVICE=0xb082\nDRIVER=xe\n", ""
        if cmd[0] == "cat":
            return 0, "%d\n" % self.sysfs[cmd[1].rsplit("/", 1)[1]], ""
        if cmd[0] == "bash" and cmd[1].endswith("lock_freq.sh"):
            if cmd[2] == "restore":
                self.sysfs.update(min_freq=900, max_freq=2500)
                return 0, "LOCK_OK 900 2500\n", ""
            self.sysfs.update(min_freq=int(cmd[2]), max_freq=int(cmd[2]))
            return 0, "LOCK_OK %s %s\n" % (cmd[2], cmd[2]), ""
        if "sycl-ls" in cmd:
            return 0, SYCL_LS, ""
        if cmd[:4] == ["sudo", "-n", "dmidecode", "-t"]:
            return (0, self.dmi, "") if self.dmi is not None else (1, "", "sudo: a password is required")
        raise AssertionError("unexpected argv %r" % cmd)

    def tmp(self, name):
        return "/tmp/fake/" + name


class SpyWatchdog:
    def __init__(self, tgt, log):
        self.tgt, self.log = tgt, log

    def start(self, rng):
        self.log.append(("start", len(self.tgt.argvs)))

    def cancel(self):
        self.log.append(("cancel", len(self.tgt.argvs)))


def test_parsers():
    assert pl.parse_arch(SYCL_LS) == "intel_gpu_ptl_h" and pl.parse_arch(None) is None
    assert pl.aot_device_from_arch("intel_gpu_ptl_h") == "ptl-h" and pl.aot_device_from_arch(None) is None
    assert pl.parse_dmidecode(DMI) == {"mem_type": "LPDDR5", "mem_speed": "8533 MT/s"}
    assert pl.parse_dmidecode("garbage") == {}
    f = pl.parse_sys_facts("MEMKB=67108864\nVENDOR=0x8086\nDEVICE=0xb082\nDRIVER=xe\n")
    assert f == {"mem_total_gib": 64, "pci_id": "8086:b082", "kernel_driver": "xe"}, f
    t = FakeLinux()
    assert pl.read_freq(t, FREQ0) == {"min": 900, "max": 2500, "rp0": 2500, "rpe": 900, "cur": 2100}
    row("parsers")


def test_pick():
    assert pl.pick_lock_mhz(None, 2500, 900) == 2100 and pl.pick_lock_mhz(None, 1800, 900) == 1800
    assert pl.pick_lock_mhz(2000, 2500, 900) == 2000
    for req in (3000, 500):
        try:
            pl.pick_lock_mhz(req, 2500, 900)
        except pl.EnvError:
            continue
        raise AssertionError("no EnvError for %s" % req)
    assert pp.EnvError is pl.EnvError
    row("pick")


def _lock(t, mhz=2100, probe_raises=True, log=None):
    log = log if log is not None else []
    rd, sr, _ = pl.make_linux_clock(t, "/tools", FREQ0, 1, 30)
    wd = SpyWatchdog(t, log)
    cl = pp.ClockLock(mhz, mhz, rd, sr)
    try:
        wd.start(rd())
        with cl:
            assert t.sysfs["min_freq"] == mhz == t.sysfs["max_freq"]
            if probe_raises:
                raise RuntimeError("probe failed")
    except RuntimeError:
        pass
    if cl.restore_ok:
        wd.cancel()
    return cl, log


def test_clock():
    t = FakeLinux()
    cl, log = _lock(t)
    assert cl.restore_ok and (t.sysfs["min_freq"], t.sysfs["max_freq"]) == (900, 2500)
    first_write = next(i for i, a in enumerate(t.argvs) if a[:2] == ["bash", "/tools/lock_freq.sh"])
    assert log[0] == ("start", 0) or log[0][1] <= first_write, log
    assert [k for k, _ in log] == ["start", "cancel"] and log[1][1] == len(t.argvs)
    # restore writes: max first then min
    tees = [a[2] for a in t.argvs if a[:2] == ["sh", "-c"] and "tee" in a[2]]
    assert "max_freq" in tees[0] and "min_freq" in tees[1], tees
    for a in t.argvs:  # every privileged argv is sudo -n tee on one of the two files
        if "sudo" in " ".join(a):
            assert re.fullmatch(r"echo \d+ \| sudo -n tee \S+/(min|max)_freq >/dev/null", a[2]) or a[:4] == [
                "sudo", "-n", "dmidecode", "-t"], a
    # ignored restore -> restore_ok False, watchdog stays armed, fallback argv
    t2 = FakeLinux(ignore_restore=True)
    cl2, log2 = _lock(t2)
    assert not cl2.restore_ok and [k for k, _ in log2] == ["start"]
    pl.restore_fallback(t2, "/tools", 1)
    assert t2.argvs[-1] == ["bash", "/tools/lock_freq.sh", "restore", "1"], t2.argvs[-1]
    # out-of-range target: refused before any write
    t3 = FakeLinux()
    try:
        pl.pick_lock_mhz(3000, t3.sysfs["rp0_freq"], t3.sysfs["rpe_freq"])
    except pl.EnvError:
        pass
    assert not [a for a in t3.argvs if a[0] == "bash" or "tee" in " ".join(a)]
    # a failing write raises EnvError
    class Bad(FakeLinux):
        def run(self, cmd, timeout=None, cwd=None):
            if cmd[0] == "bash":
                return 1, "", "LOCK_FAIL x"
            return super().run(cmd, timeout, cwd)
    rd, sr, _ = pl.make_linux_clock(Bad(), "/tools", FREQ0, 1, 30)
    try:
        sr(2100, 2100)
        raise AssertionError("no error")
    except pl.EnvError:
        pass
    print("platform_profile restore ok")
    row("lock-restore")


def test_find_freq_dir():
    assert pl.find_freq_dir(FakeLinux(cards=(1,))) == FREQ0
    for kw in ({}, ):
        try:
            pl.find_freq_dir(FakeLinux(cards=(0, 1)), **kw)
            raise AssertionError("no error")
        except pl.EnvError as e:
            assert "pass --card N" in str(e)
    assert pl.find_freq_dir(FakeLinux(cards=(0, 1)), card=0).endswith("card0/device/tile0/gt0/freq0")
    try:
        pl.find_freq_dir(FakeLinux(cards=(1,)), card=0)
        raise AssertionError("no error")
    except pl.EnvError:
        pass
    try:
        pl.find_freq_dir(FakeLinux(cards=()))
        raise AssertionError("no error")
    except pl.EnvError:
        pass
    assert pl.pci_match({"device id": "0xB082"}, "8086:b082") is True
    assert pl.pci_match({"device id": "0xe20b"}, "8086:b082") is False
    assert pl.pci_match({"name": "x"}, "8086:b082") is None
    assert pl.pci_match({"deviceid": "45186"}, "8086:b082") is True  # real sycl-ls: decimal DeviceID
    assert pl.pci_match({"deviceid": "45187"}, "8086:b082") is False
    row("find-freq-dir")


def test_query():
    a = SimpleNamespace(device=0, id="ptl", kind="iGFX")
    t = FakeLinux()
    entry, sm, drv = pl.query_device_linux(a, t, 1)
    assert [x for x in t.argvs if "sycl-ls" in x][0][:2] == pl.LINUX_ENV
    assert entry["name"].startswith("Intel") and drv == "1.6.31294"
    assert sorted(sm) == ["kernel_driver", "mem_total_gib", "memory", "pci_id"], sm
    assert sm["pci_id"] == "8086:b082"
    entry, sm, drv = pl.query_device_linux(a, FakeLinux(dmi=DMI), 1)
    assert sorted(sm) == ["kernel_driver", "mem_speed", "mem_total_gib", "mem_type", "memory", "pci_id"], sm
    assert sm["mem_type"] == "LPDDR5"
    row("fingerprint-keys")


def test_sampler():
    if not HAVE_SH:
        print("platform_linux sampler skipped: no sh")
        return
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "sampler.sh").write_text(pl.SAMPLER_SH, newline="\n")
        for mhz, want in ((2100, "CHECKER_PASS"), (1500, "CHECKER_FAIL")):
            (d / "cur_freq").write_text("%d\n" % mhz)
            stop, log = d / "stop", d / "log"
            stop.unlink(missing_ok=True)
            argv = pl.sampler_argv(d / "sampler.sh", log, stop, 2100, d, 40)
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # bounded: max_iter 40 + stop file
            time.sleep(2)
            stop.write_text("")
            p.communicate(timeout=30)
            r = pp.parse_samples(log.read_text())
            assert r["samples"] >= 2 and r["checker_result"] == want, (r, log.read_text())
    row("sampler")


def _stub_env(d):
    """A stub privileged helper (and a setsid shim when the box has none) on PATH."""
    bindir = Path(d) / "bin"
    bindir.mkdir()
    NL = chr(10)
    body = NL.join(['#!/bin/sh', 'printf ' + chr(39) + '%s' + chr(92) + 'n' + chr(39) + ' "$*" >> "' + Path(d).as_posix() + '/sudo.log"', 'shift', 'exec "$@"', ''])
    (bindir / "stubsudo").write_text(body, newline=NL)
    real_setsid = shutil.which("setsid") is not None
    if not real_setsid:
        (bindir / "setsid").write_text('#!/bin/sh\nexec "$@"\n', newline="\n")
    return bindir, real_setsid


def test_watchdog():
    if not HAVE_SH:
        print("platform_linux watchdog skipped: no sh")
        return
    with tempfile.TemporaryDirectory() as d:
        bindir, real = _stub_env(d)
        old = os.environ["PATH"]
        os.environ["PATH"] = str(bindir) + os.pathsep + old
        try:
            for f in bindir.iterdir():
                f.chmod(0o755)
            f0 = Path(d) / "freq0"
            f0.mkdir()
            (f0 / "min_freq").write_text("2100\n")
            (f0 / "max_freq").write_text("2100\n")
            t = exec_target.LocalExec()
            wd = pl.Watchdog(t, f0.as_posix(), 2, escalate="stubsudo -n")
            wd.start((900, 2500))  # never cancelled: it must fire on its own
            time.sleep(5)
            assert (f0 / "min_freq").read_text().strip() == "900" and (f0 / "max_freq").read_text().strip() == "2500"
            log = (Path(d) / "sudo.log").read_text().splitlines()
            assert len(log) == 2 and "max_freq" in log[0] and "min_freq" in log[1], log
            assert all(l.startswith("-n tee") for l in log), log
            if real:
                (f0 / "min_freq").write_text("2100\n")
                wd2 = pl.Watchdog(t, f0.as_posix(), 30, escalate="stubsudo -n")
                wd2.start((900, 2500))
                wd2.cancel()
                wd2.cancel()  # idempotent
                time.sleep(1)
                ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
                assert "laiath-freq-watchdog" not in ps and "sleep 30" not in ps, ps
                assert (f0 / "min_freq").read_text().strip() == "2100"
            else:
                print("platform_linux watchdog cancel part skipped: no setsid on this box (fire part ran with a shim)")
        finally:
            os.environ["PATH"] = old
    row("watchdog")


def test_privileged_argv_pinned():
    src = (SCRIPTS / "platform_linux.py").read_text(encoding="utf-8").splitlines()
    hits = [l for l in src if "sudo" in l]
    assert hits and all("tee" in l or "dmidecode -t memory" in l for l in hits), hits
    for other in SCRIPTS.glob("platform_*.py"):
        if other.name != "platform_linux.py":
            assert "sudo" not in other.read_text(encoding="utf-8"), other
    row("privileged-argv")


# Real `ONEAPI_DEVICE_SELECTOR=level_zero:gpu sycl-ls --verbose` stdout from the PTL box (oneAPI 2026.1): no `Device [#n]:` line.
SELECTOR_FILTERED = """[level_zero:gpu] Intel(R) oneAPI Unified Runtime over Level-Zero V2, Intel(R) Graphics [0xb082] 30.0.4 [1.14.37020]

Platforms: 1
Platform [#1]:
    Version  : 1.14
    Name     : Intel(R) oneAPI Unified Runtime over Level-Zero V2
    Vendor   : Intel(R) Corporation
    Devices  : 1
        Type              : gpu
        Version           : 30.0.4
        Name              : Intel(R) Graphics [0xb082]
        Vendor            : Intel(R) Corporation
        Driver            : 1.14.37020
        DeviceID          : 45186
        Num SubDevices    : 0
        Aspects           : gpu fp16 fp64
        info::device::sub_group_sizes: 16 32
        Architecture: intel_gpu_ptl_h
default_selector()      : gpu, Intel(R) oneAPI Unified Runtime over Level-Zero V2, Intel(R) Graphics [0xb082] 30.0.4 [1.14.37020]
"""


def test_selector_filtered_no_device_header():
    import platform_measure as pm
    gpus = [d for d in pm.split_devices(SELECTOR_FILTERED) if d.get("type", "").lower() == "gpu"]
    assert len(gpus) == 1 and gpus[0]["deviceid"] == "45186", gpus
    assert pl.parse_arch(SELECTOR_FILTERED) == "intel_gpu_ptl_h"
    row("selector-filtered split_devices")


def test_watchdog_argv_dash():
    calls = []

    class T:
        def tmp(self, name):
            return "/tmp/laiath-verify/exec_target_AbC12345/" + name

        def run(self, cmd, timeout=None):
            calls.append([str(c) for c in cmd])
            return 0, "", ""

    w = pl.Watchdog(T(), "/sys/class/drm/card0/device/tile0/gt0/freq0", 15)
    w.start((900, 2500))
    assert "rm -rf" not in calls[0][-2], calls[0][-2]
    w.cancel()
    # dash `kill` rejects `--` (rc 2 `Illegal number: -`): the leaked watchdog on the PTL box came from that
    assert "kill -TERM -\"$p\"" in calls[1][2] and "--" not in calls[1][2], calls[1][2]
    row("watchdog dash kill")


if __name__ == "__main__":
    install_fake_find_tool()
    test_parsers()
    test_watchdog_argv_dash()
    test_selector_filtered_no_device_header()
    test_pick()
    test_clock()
    test_find_freq_dir()
    test_query()
    test_sampler()
    test_watchdog()
    test_privileged_argv_pinned()
