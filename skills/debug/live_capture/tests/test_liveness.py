# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""liveness.py probes and reap (plan K1 / K2 / K10) on fake /proc, drm and fdinfo roots.

No process is spawned and nothing is signalled: every reap goes through a fake `kill` callable (a call
log) and the fake proc roots hold pids that do not exist, so the suite is safe on any host.  Only
test_windows_sample reads the real test process (Windows only).
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import liveness
import proc_snapshot as ps

TAG = b"LAIATH_CASE_TAG="
BANNED = ("gdb", "eu-stack", "cdb", "procdump", "py-spy")


def _stat(pid, comm, state, ppid, start, ut=0, st=0):
    # fields after "(comm)": state ppid, 9 zeros, utime stime (tail[11], tail[12]), 6 zeros, start (tail[19]), 5 zeros
    tail = [state, str(ppid)] + ["0"] * 9 + [str(ut), str(st)] + ["0"] * 6 + [str(start)] + ["0"] * 5
    return "%d (%s) %s" % (pid, comm, " ".join(tail))


def mkproc(root, pid, ppid, start, comm, state="S", ut=0, st=0, threads=None, environ=None, io=None,
           fdinfo=None):
    """Write one fake /proc/<pid>.  threads: {tid: (state, utime, stime)}; io: (rchar, wchar);
    fdinfo: {fd name: text} under <root>/<pid>/fdinfo."""
    d = Path(root) / str(pid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "stat").write_text(_stat(pid, comm, state, ppid, start, ut, st))
    (d / "comm").write_text(comm + "\n")
    (d / "cmdline").write_bytes(comm.encode() + b"\0")
    if environ is not None:
        (d / "environ").write_bytes(b"\0".join(environ) + b"\0")
    if io is not None:
        (d / "io").write_text("rchar: %d\nwchar: %d\nsyscr: 1\nsyscw: 1\n" % io)
    for tid, (tst, tut, tstime) in (threads or {}).items():
        t = d / "task" / str(tid)
        t.mkdir(parents=True, exist_ok=True)
        (t / "stat").write_text(_stat(tid, comm, tst, ppid, start, tut, tstime))
    for name, text in (fdinfo or {}).items():
        f = d / "fdinfo"
        f.mkdir(exist_ok=True)
        (f / name).write_text(text)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    root.mkdir()
    drm = tmp_path / "drm"
    drm.mkdir()
    monkeypatch.setattr(ps, "PLATFORM", "linux")
    monkeypatch.setenv("LAIATH_PROC_ROOT", str(root))
    monkeypatch.setenv("LAIATH_LIVENESS_DRM_ROOT", str(drm))
    monkeypatch.delenv("LAIATH_LIVENESS_FDINFO_ROOT", raising=False)
    monkeypatch.setattr(liveness, "_clk_tck", lambda: 100.0)
    return root, drm


def by_pid(res):
    return {p["pid"]: p for p in res["procs"]}


def last(capsys):
    return capsys.readouterr().out.strip().splitlines()[-1]


# ------------------------------------------------------------------ sample

def test_sample_fake_proc(fake):
    root, _ = fake
    (root / "uptime").write_text("1234.5 99.0\n")
    (root / "sys" / "kernel" / "random").mkdir(parents=True)
    (root / "sys" / "kernel" / "random" / "boot_id").write_text("abc-boot\n")
    mkproc(root, 10, 1, 400, "app", ut=150, st=50, io=(100, 50),
           threads={10: ("S", 100, 0), 11: ("R", 50, 50)})
    mkproc(root, 20, 10, 500, "child", ut=10, st=0, threads={20: ("S", 10, 0)})
    # zombie leader reparented to init: only its listed (pid, start) keeps it in view
    mkproc(root, 30, 1, 777, "zlead", state="Z", ut=300, st=0,
           threads={30: ("Z", 0, 0), 31: ("R", 200, 0), 32: ("S", 100, 0)})
    mkproc(root, 40, 1, 600, "other", threads={40: ("S", 0, 0)})
    mkproc(root, 50, 1, 888, "reused", threads={50: ("S", 0, 0)})

    res = liveness.sample([10], [(30, "777"), (50, "1")], None)
    got = by_pid(res)
    assert sorted(got) == [10, 20, 30]  # 40 unrelated, 50 start mismatch (reused pid)
    assert res["host"] == {"uptime_s": 1234.5, "boot_id": "abc-boot"}
    assert got[10]["cpu_s"] == pytest.approx(2.0)
    assert got[10]["io_b"] == 150
    assert got[20]["io_b"] is None  # unreadable -> null, never 0
    assert [(t["tid"], t["state"], t["cpu_s"]) for t in got[10]["threads"]] == [(10, "S", 1.0), (11, "R", 1.0)]
    assert got[10]["start"] == "400" and got[10]["comm"] == "app"
    assert got[30]["state"] == "Z" and got[30]["zombie_leader_live_threads"] == 2
    assert got[10]["zombie_leader_live_threads"] == 0
    assert got[30]["cpu_s"] == pytest.approx(3.0)

    # a tag selects only an exact LAIATH_CASE_TAG=<tag> entry
    mkproc(root, 60, 1, 700, "tagged", environ=[b"A=1", TAG + b"T1"], threads={60: ("S", 0, 0)})
    mkproc(root, 61, 1, 701, "prefix", environ=[TAG + b"T10"], threads={61: ("S", 0, 0)})
    assert sorted(by_pid(liveness.sample([], [], "T1"))) == [60]
    assert liveness.sample([999], [], None)["procs"] == []


def test_sample_gpu_seams(fake, tmp_path, monkeypatch):
    root, drm = fake
    froot = tmp_path / "fdinfo"
    monkeypatch.setenv("LAIATH_LIVENESS_FDINFO_ROOT", str(froot))

    def client(fd_files, pid=10):
        mkproc(root, pid, 1, 100 + pid, "app", threads={pid: ("S", 0, 0)})
        shutil.rmtree(froot, ignore_errors=True)
        if fd_files is not None:
            d = froot / str(pid) / "fdinfo"
            d.mkdir(parents=True)
            for n, text in fd_files.items():
                (d / n).write_text(text)
        return liveness.sample([pid], [], None)["gpu_client"]

    xe = "drm-driver: xe\ndrm-total-cycles-rcs: 9999\ndrm-cycles-rcs: %d\n"
    assert client({"3": xe % 100, "4": "drm-cycles-ccs: 50\n", "5": "pos: 0\nflags: 02\n"}) == \
        {"cycles": 150, "reason": "ok"}
    assert client({"3": xe % 0}) == {"cycles": 0, "reason": "ok"}  # known 0: cycles lines read 0
    assert client({"3": "drm-driver: i915\ndrm-engine-render: 5 ns\n"}) == \
        {"cycles": None, "reason": "drm-cycles-absent"}  # RT-03
    assert client(None) == {"cycles": None, "reason": "fdinfo-unreadable"}
    assert client({"3": "pos: 0\nflags: 02\n"}) == {"cycles": 0, "reason": "no-gpu-client"}

    assert liveness.sample([10], [], None)["gpu_device"] == {"idle_ms": None, "reason": "no-gtidle"}
    for gt, val in (("tile0/gt0", "1234\n"), ("tile0/gt1", "99\n")):
        d = drm / "card0" / "device" / gt / "gtidle"
        d.mkdir(parents=True)
        (d / "idle_residency_ms").write_text(val)
    assert liveness.sample([10], [], None)["gpu_device"] == {
        "idle_ms": {"card0/device/tile0/gt0": 1234, "card0/device/tile0/gt1": 99}, "reason": "ok"}


def test_sample_logs(fake, tmp_path):
    root, _ = fake
    mkproc(root, 10, 1, 400, "app", threads={10: ("S", 0, 0)})
    log = tmp_path / "case.log"
    log.write_bytes(b"abcdefg")
    res = liveness.sample([10], [], None, [str(log), str(tmp_path / "missing.log")])
    assert res["logs"][str(log)]["size"] == 7
    assert isinstance(res["logs"][str(log)]["mtime"], float)
    assert res["logs"][str(tmp_path / "missing.log")] is None
    log.write_bytes(b"abcdefgh")
    assert liveness.sample([10], [], None, [str(log)])["logs"][str(log)]["size"] == 8


def test_no_attach_while_progressing(fake, monkeypatch, tmp_path, capsys):
    root, _ = fake
    mkproc(root, 10, 1, 400, "app", threads={10: ("R", 100, 0)})
    calls = []

    def rec(*a, **k):
        calls.append(a[0] if a else k.get("args"))
        raise AssertionError("sample / machine must not spawn a process")

    monkeypatch.setattr(subprocess, "Popen", rec)
    monkeypatch.setattr(subprocess, "run", rec)
    monkeypatch.setattr(subprocess, "check_output", rec)
    monkeypatch.setattr(subprocess, "call", rec)
    monkeypatch.setattr(os, "system", rec)
    liveness.sample([10], [], None, [str(tmp_path / "x.log")])
    liveness.machine()
    assert ps.main(["sample", "--tree", "10"]) == 0
    assert ps.main(["machine"]) == 0
    named = [c for c in calls if any(b in " ".join(map(str, c if isinstance(c, (list, tuple)) else [c]))
                                     for b in BANNED)]
    assert named == [] and calls == []


# -------------------------------------------------------------------- reap

def _env(tag):
    return [b"PATH=/bin", TAG + tag.encode()]


def _remover(root, log):
    def kill(pid):
        log.append(pid)
        shutil.rmtree(Path(root) / str(pid), ignore_errors=True)
        return True
    return kill


def test_reap_never_untagged(fake):
    root, _ = fake
    mkproc(root, 3, 1, 300, "sibling", environ=[b"PATH=/bin"], threads={3: ("S", 0, 0)})  # untagged
    mkproc(root, 4, 1, 400, "tagged", environ=_env("T1"), threads={4: ("S", 0, 0)})
    mkproc(root, 5, 1, 100, "listed", environ=[b"PATH=/bin"], threads={5: ("S", 0, 0)})
    mkproc(root, 6, 1, 200, "reused", environ=[b"PATH=/bin"], threads={6: ("S", 0, 0)})  # listed with 100
    mkproc(root, 7, 4, 450, "tagged-other", environ=_env("T10"), threads={7: ("S", 0, 0)})
    pids = [(5, "100"), (6, "100"), (999, "1")]

    procs = ps.list_processes()
    assert liveness.reap_targets(procs, "T1", pids) == [4, 5]
    assert liveness.reap_targets(procs, None, pids) == [5]
    assert liveness.reap_targets(procs, "nobody", []) == []

    log = []
    res = liveness.reap("T1", pids, 0, kill=_remover(root, log))
    assert log == [4, 5] and res["status"] == "clean" and res["survivors"] == []
    for never in (3, 6, 7, 999):
        assert never not in log
    assert (root / "3").exists() and (root / "6").exists() and (root / "7").exists()

    # a kill that does nothing leaves survivors, still only the selected pids were signalled
    mkproc(root, 4, 1, 400, "tagged", environ=_env("T1"), threads={4: ("S", 0, 0)})
    log2 = []
    res = liveness.reap("T1", [], 0, kill=lambda p: log2.append(p) or True)
    assert log2 == [4] and res == {"status": "survivors", "targets": [4], "survivors": [4]}


def test_reap_zombie_leader_fake(fake):
    root, _ = fake
    # zombie leader (environ unreadable once exited) with live threads: listed by pid:start
    mkproc(root, 8, 1, 777, "zlead", state="Z",
           threads={8: ("Z", 0, 0), 9: ("R", 100, 0), 10: ("S", 0, 0)})
    res = liveness.reap(None, [(8, "777")], 0, kill=lambda p: True)
    assert res["survivors"] == [8] and res["status"] == "survivors"  # live threads count

    def kill_threads(pid):
        for t in (root / str(pid) / "task").iterdir():
            (t / "stat").write_text(_stat(int(t.name), "zlead", "Z", 1, 777))
        return True

    res = liveness.reap(None, [(8, "777")], 0, kill=kill_threads)
    assert res == {"status": "clean", "targets": [8], "survivors": []}
    # a pure zombie (every thread Z) is gone for the reap, even though the pid still lists
    assert (root / "8").exists()


# ----------------------------------------------------------------- machine

def test_machine_sample(fake):
    root, drm = fake
    (root / "stat").write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 50 0 25 400 25 0 0 0 0 0\n"
                               "cpu1 50 0 25 400 25 0 0 0 0 0\nbtime 1\n")
    (root / "loadavg").write_text("0.52 0.40 0.30 1/200 1234\n")
    m = liveness.machine()
    assert m["cpu"] == {"busy_ticks": 150, "total_ticks": 1000, "ncpu": 2, "load1": 0.52}
    assert m["gpus"] is None and m["gpu_reason"] == "no-gtidle"
    d = drm / "card0" / "device" / "tile0" / "gt0" / "gtidle"
    d.mkdir(parents=True)
    (d / "idle_residency_ms").write_text("5000\n")
    m = liveness.machine()
    assert m["gpus"] == [{"id": "card0/device/tile0/gt0", "idle_ms": 5000, "card": "card0", "pci": None,
                          "dut": False, "gt_role": None}] and m["gpu_reason"] == "ok"
    assert isinstance(m["t"], float) and set(m) == {"t", "os", "host", "cpu", "gpus", "gpu_reason", "dut",
                                                    "dut_reason", "gpu_mem", "gpu_mem_reason"}
    assert m["os"] == "linux" and m["dut"] is None and m["dut_reason"] == "no Intel GPU card"
    (root / "stat").unlink()
    assert liveness.machine()["cpu"]["busy_ticks"] is None  # unknown, never 0


def test_cpu_name_linux_cpuinfo(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    assert liveness._cpu_name_linux(str(root)) is None  # missing file
    (root / "cpuinfo").write_text("")
    assert liveness._cpu_name_linux(str(root)) is None  # empty
    (root / "cpuinfo").write_text("processor\t: 0\nmodel name\t:   Intel(R) Xeon(R) 6  \nmodel name\t: other\n")
    assert liveness._cpu_name_linux(str(root)) == "Intel(R) Xeon(R) 6"
    (root / "cpuinfo").write_text("processor\t: 0\nHardware\t: BCM2835 \n")
    assert liveness._cpu_name_linux(str(root)) == "BCM2835"
    (root / "cpuinfo").write_text("model name\t:   \nflags\t: avx2\n")
    assert liveness._cpu_name_linux(str(root)) is None  # blank value


def test_cpu_name_windows_registry(monkeypatch):
    import sys
    import types

    def fake_winreg(value=None, boom=None):
        class Key:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def open_key(hive, path):
            if boom:
                raise boom
            assert path.endswith(r"CentralProcessor\0")
            return Key()

        return types.SimpleNamespace(HKEY_LOCAL_MACHINE=1, OpenKey=open_key,
                                     QueryValueEx=lambda k, name: (value, 1))

    monkeypatch.setitem(sys.modules, "winreg", fake_winreg("  AMD Ryzen 9  "))
    assert liveness._cpu_name_windows() == "AMD Ryzen 9"
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg("   "))
    assert liveness._cpu_name_windows() is None
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg(boom=OSError("denied")))
    assert liveness._cpu_name_windows() is None


def test_machine_sample_cpu_name(fake):
    root, drm = fake
    (root / "stat").write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 100 0 50 800 50 0 0 0 0 0\nbtime 1\n")
    assert liveness.machine()["host"]["cpu_name"] is None  # no cpuinfo: unknown, never invented
    (root / "cpuinfo").write_text("processor\t: 0\nmodel name\t: Test CPU @ 1GHz\n")
    assert liveness.machine()["host"]["cpu_name"] == "Test CPU @ 1GHz"


def test_windows_machine_delta(monkeypatch):
    """_gpus_windows rows (producer) fed to machine_delta (consumer): D44 shape, platform independent."""
    import liveness_judge as lj

    a = "luid_0x00000000_0x0000a1b2_phys_0"
    inst = "pid_%d_luid_0x00000000_0x0000a1b2_phys_0_eng_%d_engtype_%s"
    ten = 10_000_000
    counters = {}
    monkeypatch.setattr(liveness, "_pdh_engines", lambda: dict(counters))

    def row(t):
        gpus, reason = liveness._gpus_windows()
        assert reason == "ok"
        return {"t": float(t), "host": {"uptime_s": 1.0}, "cpu": {"busy_ticks": 0, "total_ticks": 0},
                "gpus": gpus, "gpu_reason": reason}

    counters.update({inst % (10, 0, "3D"): 500 * ten, inst % (11, 0, "3D"): 100 * ten,
                     inst % (10, 1, "Copy"): 0})
    r0 = row(0)
    assert r0["gpus"] == [{"id": a, "engines": {"eng_0_engtype_3D": 600 * ten, "eng_1_engtype_Copy": 0}}]
    # 3D flat, Copy busy 90 %
    counters[inst % (10, 1, "Copy")] = 27 * ten
    g = lj.machine_delta(r0, row(30), 5)["gpus"]
    assert len(g) == 1 and g[0]["id"] == a and g[0]["busy_pct"] == pytest.approx(90.0)
    # pid 11 exits (its 3D instance vanishes: 3D delta < 0) while Copy stays busy: from Copy, not None
    r1 = row(30)
    del counters[inst % (11, 0, "3D")]
    counters[inst % (10, 1, "Copy")] = 54 * ten
    g = lj.machine_delta(r1, row(60), 5)["gpus"]
    assert g[0]["busy_pct"] == pytest.approx(90.0) and g[0]["state"] == "busy"
    # everything vanished -> unknown
    r2 = row(60)
    counters.clear()
    counters[inst % (10, 0, "3D")] = 0
    counters[inst % (10, 1, "Copy")] = 0
    g = lj.machine_delta(r2, row(90), 5)["gpus"]
    assert g[0]["busy_pct"] is None and g[0]["state"] == "unknown"


FIX = Path(__file__).parent / "fixtures" / "machine"


def _ptl_rows():
    """PDH adapter rows of the Windows PTL host (fixtures/machine/ptl_win_machine.txt, sample 0)."""
    line = next(ln for ln in (FIX / "ptl_win_machine.txt").read_text(encoding="utf-8").splitlines()
                if ln.startswith("MACHINE-SAMPLE "))
    return json.loads(line[len("MACHINE-SAMPLE "):])["gpus"]


def _ptl_adapters():
    """D3DKMTEnumAdapters3 of the same host (fixtures/machine/ptl_win_d3dkmt3.txt): luid -> name, kind."""
    out = {}
    for ln in (FIX / "ptl_win_d3dkmt3.txt").read_text(encoding="utf-8").splitlines():
        if not ln.startswith("luid_"):
            continue
        luid, rest = ln.split(" ", 1)
        bits = rest.rsplit(" ", 1)[1]
        name = rest.split("'")[1]
        hi, lo = luid.split("_")[1:3]
        out[(int(hi, 16), int(lo, 16))] = {"name": name or None, "kind": liveness.adapter_kind(int(bits, 2))}
    return out


def test_adapter_kind_ptl_bits():
    """ADAPTERTYPE bits as read on the Windows PTL host: B390 GPU, the NPU (ComputeOnly, no display), the
    Basic Render software adapter."""
    assert liveness.adapter_kind(0b10001100101011) == "gpu"
    assert liveness.adapter_kind(0b10100100000001) == "npu"
    assert liveness.adapter_kind(0b100000101) == "software"
    assert liveness.adapter_kind(0) == "gpu"


def test_windows_split_npu_and_dut():
    """Gap 2: the NPU leaves the GPU list; the only real GPU adapter is the DUT, the software one is not."""
    rows = _ptl_rows()
    gpus, npus, dut, why = liveness.windows_split(rows, _ptl_adapters())
    kinds = {g["id"][-11:-7]: (g["kind"], g["dut"]) for g in gpus}
    assert kinds == {"AF0A": ("gpu", True), "B407": ("software", False)}
    assert [n["id"] for n in npus] == ["luid_0x00000000_0x0000B468_phys_0"] and npus[0]["kind"] == "npu"
    assert dut == {"id": "luid_0x00000000_0x0000AF0A_phys_0", "name": "Intel(R) Arc(TM) B390 GPU",
                   "basis": "only GPU adapter"} and why == ""
    assert all("engines" in g for g in gpus + npus)  # busy % input kept
    # no adapter info (D3DKMT unavailable): the Neural-only adapter is still an NPU; two GPUs -> no DUT + reason
    gpus, npus, dut, why = liveness.windows_split(rows, {})
    assert [n["id"][-11:-7] for n in npus] == ["B468"] and len(gpus) == 2
    assert dut is None and why == "2 GPU adapters; the device selector is mapped on Linux only"
    assert liveness.windows_split([], {})[2:] == (None, "no GPU adapter")


def test_windows_split_compute_only_gpu_stays_gpu():
    """A headless compute-only discrete GPU is classified `npu` by its adapter bits (ComputeOnly, no display); its
    Compute / Copy engines keep it in the GPU list, while a Neural-only `npu` row still goes to the NPUs."""
    luid = "luid_0x00000000_0x0000C001_phys_0"
    rows = [{"id": luid, "engines": {"eng_0_engtype_Compute": 0.0, "eng_1_engtype_Copy": 0.0}}]
    gpus, npus, dut, why = liveness.windows_split(rows, {(0, 0xC001): {"name": "Compute GPU", "kind": "npu"}})
    assert [g["id"] for g in gpus] == [luid] and gpus[0]["kind"] == "gpu" and npus == []
    assert dut == {"id": luid, "name": "Compute GPU", "basis": "only GPU adapter"} and why == ""
    neural = [{"id": luid, "engines": {"eng_0_engtype_Neural": 0.0}}]
    gpus, npus, dut, why = liveness.windows_split(neural, {(0, 0xC001): {"name": "NPU", "kind": "npu"}})
    assert gpus == [] and [n["kind"] for n in npus] == ["npu"] and dut is None


def test_machine_windows_npu_only(monkeypatch):
    """A box whose only PDH adapter is an NPU: no GPU rows, reason stated, the NPU still reported."""
    monkeypatch.setattr(liveness, "_gpus_windows",
                        lambda: ([{"id": "luid_0x0_0x1_phys_0", "engines": {"eng_0_engtype_Neural": 0}}], "ok"))
    monkeypatch.setattr(liveness, "_win_adapters", lambda: {})
    monkeypatch.setattr(liveness, "_host_windows", lambda: {"uptime_s": 1.0, "boot_id": None})
    monkeypatch.setattr(liveness, "_cpu_windows", lambda: {"busy_ticks": 0, "total_ticks": 0})
    m = liveness._machine_windows(1.0)
    assert m["os"] == "windows" and m["gpus"] is None and m["gpu_reason"] == "no-gpu-engine"
    assert [n["kind"] for n in m["npus"]] == ["npu"] and m["dut"] is None and m["dut_reason"] == "no GPU adapter"


def _card(drm, name, pci, pci_id="8086:E223", cls="30000", dev=None, render=None, driver="xe"):
    d = drm / name / "device"
    d.mkdir(parents=True)
    (d / "uevent").write_text("DRIVER=%s\nPCI_CLASS=%s\nPCI_ID=%s\nPCI_SLOT_NAME=%s\n" % (driver, cls, pci_id, pci))
    if dev:
        (drm / name / "dev").write_text(dev + "\n")
    if render:
        r = drm / render / "device"
        r.mkdir(parents=True)
        (r / "uevent").write_text("PCI_SLOT_NAME=%s\n" % pci)


@pytest.fixture
def b70(fake, tmp_path, monkeypatch):
    """The B70 host drm tree (fixtures/machine/b70_discover.txt): card0 04:00.0 and card2 87:00.0 are the
    two B70s (xe), card1 the 00:02.0 iGPU; a non-Intel card is ignored."""
    _, drm = fake
    _card(drm, "card0", "0000:04:00.0", dev="226:0", render="renderD129")
    _card(drm, "card1", "0000:00:02.0", pci_id="8086:7D67", dev="226:1", render="renderD128")
    _card(drm, "card2", "0000:87:00.0", dev="226:2", render="renderD130")
    _card(drm, "card3", "0000:99:00.0", pci_id="1002:73BF")
    dev = tmp_path / "dev_dri"
    dev.mkdir()
    for n in ("card0", "card1", "card2", "renderD128", "renderD129", "renderD130", "by-path"):
        (dev / n).write_text("")
    monkeypatch.setenv("LAIATH_LIVENESS_DEV_ROOT", str(dev))
    for k in ("ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK"):
        monkeypatch.delenv(k, raising=False)
    # B70 host Level Zero order (fixtures/machine/b70_l0_order.txt)
    monkeypatch.setattr(liveness, "_l0_gpu_pcis",
                        lambda timeout=5.0: ["0000:04:00.0", "0000:87:00.0", "0000:00:02.0"])

    def no_loader():  # the memory reader never touches a real Level Zero library in these fixtures
        raise OSError("no Level Zero loader in the b70 fixture")

    monkeypatch.setattr(liveness, "_sysman_lib", no_loader)
    return drm, dev


def test_intel_cards_b70(b70):
    drm, _ = b70
    cards = liveness.intel_cards(str(drm))
    assert sorted(cards) == ["card0", "card1", "card2"]
    assert cards["card2"]["pci"] == "0000:87:00.0" and cards["card2"]["nodes"] == {"card2", "renderD130"}
    assert cards["card0"]["devs"] == {"226:0"}


def test_linux_dut_b70(b70, monkeypatch):
    """Gap 3: the DUT card on B70 by each basis, or None with the reason on the bare host."""
    drm, dev = b70
    cards = liveness.intel_cards(str(drm))
    # host, no selector: three Intel cards, unknown + reason
    assert liveness.linux_dut(cards) == (
        None, "3 Intel GPUs visible, ONEAPI_DEVICE_SELECTOR / ZE_AFFINITY_MASK unset")
    # ONEAPI_DEVICE_SELECTOR=level_zero:1 -> L0 device 1 -> 0000:87:00.0 -> card2
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1")
    d, why = liveness.linux_dut(cards)
    assert (d["card"], d["pci"], d["basis"], why) == (
        "card2", "0000:87:00.0", "ONEAPI_DEVICE_SELECTOR=level_zero:1", "")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:7")
    assert liveness.linux_dut(cards) == (None, "ONEAPI_DEVICE_SELECTOR=level_zero:7 names L0 device 7 of 3")
    monkeypatch.setattr(liveness, "_l0_gpu_pcis", lambda timeout=5.0: None)
    assert liveness.linux_dut(cards)[1] == \
        "ONEAPI_DEVICE_SELECTOR=level_zero:7 set, Level Zero enumeration unavailable"
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR")
    # the laiath-val-container container: /dev/dri holds card0 + renderD129 only (fixtures/machine/b70_container.txt)
    for n in ("card1", "card2", "renderD128", "renderD130"):
        (dev / n).unlink()
    d, why = liveness.linux_dut(cards)
    assert (d["card"], d["pci"], d["basis"]) == (
        "card0", "0000:04:00.0", "only GPU device node in this environment")
    # one Intel card (Linux PTL): it is the DUT
    assert liveness.linux_dut({"card1": cards["card1"]})[0]["basis"] == "only Intel GPU"
    assert liveness.linux_dut({}) == (None, "no Intel GPU card")


def test_machine_linux_dut_rows(b70, monkeypatch):
    """gt rows carry card / pci / dut; a failing DUT lookup degrades to a reason, never an error."""
    drm, _ = b70
    for c in ("card0", "card2"):
        g = drm / c / "device" / "tile0" / "gt0" / "gtidle"
        g.mkdir(parents=True)
        (g / "idle_residency_ms").write_text("10\n")
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1")
    m = liveness.machine()
    rows = {g["card"]: (g["pci"], g["dut"]) for g in m["gpus"]}
    assert rows == {"card0": ("0000:04:00.0", False), "card2": ("0000:87:00.0", True)}
    assert m["dut"]["card"] == "card2" and m["os"] == "linux"

    def boom(_):
        raise RuntimeError("sysfs gone")

    monkeypatch.setattr(liveness, "intel_cards", boom)
    m = liveness.machine()
    assert m["dut"] is None and m["dut_reason"] == "dut lookup failed: sysfs gone" and len(m["gpus"]) == 2


def test_machine_linux_gt_role(b70):
    """gt_role from the gt's xe engines/ dir: rcs / ccs / bcs -> main, only vcs / vecs / gsccs -> media, else None."""
    drm, _ = b70
    gts = {"gt0": ("bcs", "ccs", "rcs"), "gt1": ("vcs", "vecs"), "gt2": ("gsccs",), "gt3": None, "gt4": ()}
    for gt, engines in gts.items():
        g = drm / "card2" / "device" / "tile0" / gt
        (g / "gtidle").mkdir(parents=True)
        (g / "gtidle" / "idle_residency_ms").write_text("10\n")
        if engines is not None:
            (g / "engines").mkdir()
            for e in engines:
                (g / "engines" / e).mkdir()
    roles = {g["id"].rsplit("/", 1)[1]: g["gt_role"] for g in liveness.machine()["gpus"]}
    assert roles == {"gt0": "main", "gt1": "media", "gt2": "media", "gt3": None, "gt4": None}


def test_sample_cpu_excludes_untagged_harness(fake):
    """R12: a busy untagged process (the harness itself, e.g. claude) is never a sample root, so neither the
    sample's procs nor the signals() cpu delta count it (no product change, RA-5)."""
    import liveness_judge

    root, _ = fake

    def put(case_ut, claude_ut):
        mkproc(root, 60, 1, 700, "case", environ=[b"A=1", TAG + b"T1"], ut=case_ut,
               threads={60: ("S", case_ut, 0)})
        mkproc(root, 70, 1, 710, "claude", ut=claude_ut, threads={70: ("R", claude_ut, 0)})

    put(0, 0)
    s1 = liveness.sample([], [], "T1")
    put(300, 9000)
    time.sleep(0.05)  # a coarse clock must still give dt > 0
    s2 = liveness.sample([], [], "T1")
    assert sorted(by_pid(s2)) == [60]
    sig = liveness_judge.signals(s1, s2)
    assert sig["cpu_s"] == pytest.approx(3.0) and sig["cpu"] is True
    assert list(sig["tid_cpu"]) == ["60"]


def test_sample_dut_b70(b70, monkeypatch):
    """The case sample carries the DUT of the sampler's environment (the machine panel's detector)."""
    root = Path(os.environ["LAIATH_PROC_ROOT"])
    mkproc(root, 10, 1, 100, "app", threads={10: ("S", 0, 0)})
    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1")
    res = liveness.sample([10], [], None)
    assert res["dut"]["card"] == "card2" and res["dut"]["pci"] == "0000:87:00.0"
    assert res["dut"]["basis"] == "ONEAPI_DEVICE_SELECTOR=level_zero:1" and res["dut_reason"] == ""
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR")
    res = liveness.sample([10], [], None)
    assert res["dut"] is None
    assert res["dut_reason"] == "3 Intel GPUs visible, ONEAPI_DEVICE_SELECTOR / ZE_AFFINITY_MASK unset"
    # a failing lookup degrades to a reason, never an error
    monkeypatch.setattr(liveness, "intel_cards", lambda _: (_ for _ in ()).throw(RuntimeError("sysfs gone")))
    res = liveness.sample([10], [], None)
    assert res["dut"] is None and res["dut_reason"] == "dut lookup failed: sysfs gone"


def test_sample_dut_case_env_differs(b70, monkeypatch):
    """C-DUT-ENV: a DUT taken from the sampler's selector env is dropped when a sampled process with a readable
    environ carries a different selector pair; unreadable environ keeps it; RT-14: the case env is never adopted."""
    root = Path(os.environ["LAIATH_PROC_ROOT"])
    sel = b"ONEAPI_DEVICE_SELECTOR=level_zero:1"

    def dut_of(pid, environ):
        mkproc(root, pid, 1, 100 + pid, "app", environ=environ, threads={pid: ("S", 0, 0)})
        res = liveness.sample([pid], [], None)
        return res["dut"], res["dut_reason"]

    monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:1")
    d, why = dut_of(10, [b"A=1", sel])                       # same pair: kept
    assert d["card"] == "card2" and why == ""
    d, why = dut_of(11, [b"A=1"])                            # curated env child, no selector vars
    assert d is None and "ONEAPI_DEVICE_SELECTOR" in why and why.startswith("case env ")
    d, why = dut_of(12, None)                                # unreadable environ: kept
    assert d["card"] == "card2" and why == ""
    d, why = dut_of(13, [sel, b"ZE_AFFINITY_MASK=0"])        # one key differs
    assert d is None and "ZE_AFFINITY_MASK=0" in why and "differs from the sampler's" in why
    # RT-14: sampler unset, tree process sets a selector -> unknown with linux_dut's reason
    monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR")
    d, why = dut_of(14, [sel])
    assert d is None and why == "3 Intel GPUs visible, ONEAPI_DEVICE_SELECTOR / ZE_AFFINITY_MASK unset"


def test_sample_gpud_dut_b70_e2e(b70, monkeypatch):
    """RT-10 / RT-2: two real sample() calls on the B70 tree; card0 busy, card2 idle.  With the DUT = card2 the
    case is not GPU busy; DUT unknown -> every card -> busy; a slow Level Zero lookup changes neither
    (C-DUT-ORDER: the lookup runs before `t`)."""
    import liveness_judge

    drm, _ = b70
    root = Path(os.environ["LAIATH_PROC_ROOT"])
    mkproc(root, 10, 1, 100, "app", threads={10: ("S", 0, 0)})
    orig = liveness._gtidle

    def put(card, ms):
        g = drm / card / "device" / "tile0" / "gt0" / "gtidle"
        g.mkdir(parents=True, exist_ok=True)
        (g / "idle_residency_ms").write_text("%d\n" % ms)

    def pair(selector, slow=False):
        pcis = ["0000:04:00.0", "0000:87:00.0", "0000:00:02.0"]

        def l0(timeout=5.0):
            if slow:
                time.sleep(0.3)
            return pcis

        monkeypatch.setattr(liveness, "_l0_gpu_pcis", l0)
        if selector:
            monkeypatch.setenv("ONEAPI_DEVICE_SELECTOR", selector)
        else:
            monkeypatch.delenv("ONEAPI_DEVICE_SELECTOR", raising=False)
        put("card0", 1000)
        put("card2", 1000)
        monkeypatch.setattr(liveness, "_gtidle", orig)
        s1 = liveness.sample([10], [], None)

        def jit(drm_root):  # card2 idles the whole wall time since s1; card0 stays flat (busy)
            put("card2", 1000 + int((time.time() - s1["t"]) * 1000) + 1)
            return orig(drm_root)

        monkeypatch.setattr(liveness, "_gtidle", jit)
        time.sleep(0.05)
        s2 = liveness.sample([10], [], None)
        monkeypatch.setattr(liveness, "_gtidle", orig)
        return s1, s2

    s1, s2 = pair("level_zero:1")
    assert s1["dut"]["card"] == "card2" and s2["dut"]["card"] == "card2"
    assert liveness_judge.signals(s1, s2)["gpud"] is False
    s1, s2 = pair(None)
    assert s2["dut"] is None
    assert liveness_judge.signals(s1, s2)["gpud"] is True
    s1, s2 = pair("level_zero:1", slow=True)
    assert s2["dut"]["card"] == "card2"
    assert liveness_judge.signals(s1, s2)["gpud"] is False


def test_wsl_hop(fake, monkeypatch):
    """Gap 1: inside a WSL VM the sample is the Windows host's (here: this test's python as `python.exe`, so
    `os` is the real platform's), tagged via; without a host python it degrades with host_reason, no raise."""
    import sys

    root, _ = fake
    (root / "sys" / "fs" / "binfmt_misc").mkdir(parents=True)
    (root / "sys" / "fs" / "binfmt_misc" / "WSLInterop").write_text("enabled\n")
    monkeypatch.delenv("LAIATH_LIVENESS_WSL_HOP", raising=False)
    monkeypatch.setattr(liveness.shutil, "which", lambda exe: sys.executable if exe == "python.exe" else None)
    m = liveness.machine()
    assert m["via"] == "wsl-interop" and m["os"] == ("windows" if os.name == "nt" else "linux")
    assert isinstance(m["cpu"]["total_ticks"], int) and "host_reason" not in m
    # the hop child must not hop again: with the guard set the VM samples itself
    monkeypatch.setenv("LAIATH_LIVENESS_WSL_HOP", "1")
    assert "via" not in liveness.machine()
    monkeypatch.delenv("LAIATH_LIVENESS_WSL_HOP")
    monkeypatch.setattr(liveness.shutil, "which", lambda exe: None)
    m = liveness.machine()
    assert m["os"] == "windows" and m["gpus"] is None and m["cpu"]["busy_ticks"] is None
    assert m["host_reason"] == m["gpu_reason"] == \
        "wsl-vm: windows host not reached (no python.exe / cmd.exe on the WSL PATH)"
    assert liveness._wsl(str(root)) and not liveness._wsl(str(root / "sys"))


def test_hop_body_shell_neutral():
    """HOP_PY goes inside "..." of a cmd.exe / sh command line: no character either shell expands."""
    assert not set(liveness.HOP_PY) & set('"$%`\\!^&|<>')


@pytest.mark.skipif(os.name != "nt", reason="Windows probes")
def test_windows_sample(monkeypatch):
    monkeypatch.delenv("LAIATH_PROC_ROOT", raising=False)
    me = os.getpid()
    res = liveness.sample([me], [], None)
    got = by_pid(res)
    assert me in got
    p = got[me]
    assert isinstance(p["cpu_s"], float) and p["cpu_s"] >= 0 and p["zombie_leader_live_threads"] == 0
    assert p["threads"] and all(isinstance(t["tid"], str) for t in p["threads"])
    assert res["host"]["uptime_s"] is None or res["host"]["uptime_s"] > 0
    assert res["gpu_device"] == {"idle_ms": None, "reason": "windows-no-gtidle"}
    assert res["dut"] is None and res["dut_reason"] == "windows-no-gtidle"
    assert res["gpu_client"]["reason"] in ("ok", "pdh-unavailable")

    def broken():
        raise OSError("no pdh")

    monkeypatch.setattr(liveness, "_pdh_engines", broken)
    assert liveness.sample([me], [], None)["gpu_client"] == {"cycles": None, "reason": "pdh-unavailable"}
    m = liveness.machine()
    assert m["gpus"] is None and m["gpu_reason"] == "pdh-unavailable"
    assert isinstance(m["cpu"]["busy_ticks"], int) and m["cpu"]["total_ticks"] >= m["cpu"]["busy_ticks"]


# --------------------------------------------------------------------- CLI

def test_cli_lines(fake, capsys, monkeypatch):
    root, _ = fake
    mkproc(root, 10, 1, 400, "app", ut=100, threads={10: ("S", 100, 0)})
    mkproc(root, 8, 1, 777, "zlead", state="Z", threads={8: ("Z", 0, 0), 9: ("R", 5, 0)})

    assert ps.main(["sample", "--tree", "10", "--pids", "8:777", "--log", "nolog"]) == 0
    line = last(capsys)
    assert line.startswith("LIVENESS-SAMPLE {")
    body = json.loads(line[len("LIVENESS-SAMPLE "):])
    assert sorted(p["pid"] for p in body["procs"]) == [8, 10] and body["logs"] == {"nolog": None}

    assert ps.main(["sample", "--tree", "4242"]) == 3  # no target process: json still printed
    assert json.loads(last(capsys)[len("LIVENESS-SAMPLE "):])["procs"] == []

    assert ps.main(["machine"]) == 0
    assert last(capsys).startswith("MACHINE-SAMPLE {")

    # reap: the kill seam is the call log (the default argument), never a real signal
    log = []
    monkeypatch.setattr(liveness.reap, "__defaults__", (10.0, lambda p: log.append(p) or True))
    assert ps.main(["reap", "--pids", "8:777", "--wait", "0"]) == 3
    assert last(capsys) == "LIVENESS-REAP status=survivors pids=8" and log == [8]
    monkeypatch.setattr(liveness.reap, "__defaults__", (10.0, _remover(root, log)))
    assert ps.main(["reap", "--pids", "10:400", "--wait", "0"]) == 0
    assert last(capsys) == "LIVENESS-REAP status=clean pids=-" and log == [8, 10]
    assert ps.main(["reap", "--case-tag", "none-here", "--wait", "0"]) == 0
    assert last(capsys) == "LIVENESS-REAP status=clean pids=-"

    for argv in (["reap"], ["sample", "--tree", "1", "--pids", "bad"], ["sample"]):
        with pytest.raises(SystemExit) as exc:  # usage errors exit 2 (reap needs --case-tag or --pids)
            ps.main(argv)
        assert exc.value.code == 2
        assert last(capsys).startswith("LIVE-CAPTURE kind=usage")


# ----------------------------------------------------------- GPU memory (R95-R104)

_MEM_PFX = ("counter not readable: ", "total unknown: ", "no permission: ")
_GIB = 1 << 30


def _luid(lo, upper=True):
    return ("luid_0x00000000_0x%08X_phys_0" if upper else "luid_0x00000000_0x%08x_phys_0") % lo


def _fake_pdh(monkeypatch, dedicated=None, shared=None, boom=None):
    """_pdh_raw by counter path; `boom` (an exception) makes every call raise."""
    def raw(path):
        if boom is not None:
            raise boom
        return dict(dedicated if path == liveness._GPU_MEM_DEDICATED_PATH else shared)

    monkeypatch.setattr(liveness, "_pdh_raw", raw)


def _fake_gdi(adapters):
    """A gdi32 whose D3DKMTEnumAdapters3 lists `adapters` ({"h", "luid": (hi, lo), "name", "bits", "seg"}; seg: a
    tuple, None = query fails, "raise" = the call raises) and whose D3DKMTQueryAdapterInfo answers types 8 / 15 /
    3 through the pointer the caller passed. `gdi.types` records every QAI type asked (type 6 is never asked)."""
    import ctypes
    import struct

    class Gdi:
        types = []

        def D3DKMTEnumAdapters3(self, ref):
            e = ref._obj
            for i, a in enumerate(adapters):
                row = e.pAdapters[i]
                row.hAdapter = a["h"]
                row.AdapterLuid.HighPart, row.AdapterLuid.LowPart = a["luid"]
            e.NumAdapters = len(adapters)
            return 0

        def D3DKMTQueryAdapterInfo(self, ref):
            q = ref._obj
            self.types.append(q.Type)
            a = next(x for x in adapters if x["h"] == q.hAdapter)
            if q.Type == 8:
                raw = a["name"].encode("utf-16-le" if ctypes.sizeof(ctypes.c_wchar) == 2 else "utf-32-le") + b"\0" * ctypes.sizeof(ctypes.c_wchar)
            elif q.Type == 15:
                raw = struct.pack("<I", a["bits"])
            elif q.Type == 3:
                if a["seg"] == "raise":
                    raise OSError("QAI type 3")
                if a["seg"] is None:
                    return 0xC0000001
                raw = struct.pack("<QQQ", *a["seg"])
            else:
                return 1
            ctypes.memmove(q.pPrivateDriverData, raw, len(raw))
            return 0

        def D3DKMTCloseAdapter(self, ref):
            return 0

    gdi = Gdi()
    gdi.types = []
    return gdi


def _fake_dxcore(monkeypatch, gdi, integrated, load_error=None, factory_rc=0, luid_rc=0, prop_rc=0):
    """Patch ctypes.WinDLL to a name-dispatching lambda (`gdi` for gdi32, a fake DXCore for dxcore) and the COM
    vtable call `liveness._com_call` to a fake factory / adapter. `integrated` = {(hi, lo): 0|1} is the answer of
    IDXCoreAdapter::GetProperty(IsIntegrated); `load_error` makes dxcore not loadable; `factory_rc` /
    `luid_rc` / `prop_rc` are the HRESULTs of DXCoreCreateAdapterFactory / GetAdapterByLuid / GetProperty. Returns
    a recorder: factory_calls, luids (GetAdapterByLuid arguments), props (adapter LUIDs asked), releases."""
    import ctypes
    import types
    import uuid

    rec = types.SimpleNamespace(factory_calls=0, luids=[], props=[], releases=0)
    handles = {}

    class Dx:
        def DXCoreCreateAdapterFactory(self, guid_ref, out_ref):
            assert bytes(guid_ref._obj.b) == uuid.UUID("78ee5945-c36e-4b13-a669-005dd11c0f06").bytes_le
            rec.factory_calls += 1
            out_ref._obj.value = 0xFAC
            return factory_rc

    def win_dll(name, *a, **k):
        if name == "gdi32":
            return gdi
        assert name == "dxcore"
        if load_error is not None:
            raise load_error
        return Dx()

    def com(obj, index, argtypes, *args):
        if index == 2:  # IUnknown::Release
            rec.releases += 1
            return 1
        if index == 4:  # IDXCoreAdapterFactory::GetAdapterByLuid(luid, adapter iid, out adapter)
            assert obj.value == 0xFAC
            luid = args[0]._obj
            key = (luid.HighPart & 0xFFFFFFFF, luid.LowPart)
            assert bytes(args[1]._obj.b) == uuid.UUID("f0db4c7f-fe5a-42a2-bd62-f2a6cf6fc83e").bytes_le
            rec.luids.append(key)
            if luid_rc:
                return luid_rc
            h = 0xAD0 + len(rec.luids)
            handles[h] = key
            args[2]._obj.value = h
            return 0
        assert index == 6 and args[:2] == (12, 1)  # IDXCoreAdapter::GetProperty(IsIntegrated = 12, size 1, out)
        rec.props.append(handles[obj.value])
        if prop_rc:
            return prop_rc
        args[2]._obj.value = integrated[handles[obj.value]]
        return 0

    monkeypatch.setattr(ctypes, "WinDLL", win_dll, raising=False)
    monkeypatch.setattr(liveness, "_com_call", com)
    return rec


def test_gpu_mem_windows_pools(monkeypatch):
    """Pool by class (A39, DXCore IsIntegrated of each LUID, never a name or a bus): a discrete adapter -> dedicated
    (Dedicated Usage / seg[0]), an integrated one -> shared (Dedicated + Shared Usage over seg[0]+seg[1]+seg[2]); a
    software adapter and a kind-gpu adapter with no PDH instance and no busy row give no entry; the QAI type 6
    (ADAPTERADDRESS) is never asked; instance text case differs between the memory counters and the busy rows."""
    gpu_bits = 0b10  # DisplaySupported
    gdi = _fake_gdi([
        {"h": 1, "luid": (0, 0xA1), "name": "Arc dGPU", "bits": gpu_bits, "seg": (6333399040, 0, 31700000000)},
        {"h": 2, "luid": (0, 0xA2), "name": "Arc iGPU", "bits": gpu_bits, "seg": (134217728, 0, 63401561088)},
        {"h": 3, "luid": (0, 0xB0), "name": "Basic Render", "bits": 1 << 2, "seg": (0, 0, 1)},
        {"h": 4, "luid": (0, 0xC0), "name": "Idle GPU", "bits": gpu_bits, "seg": (1, 0, 1)},
    ])
    dx = _fake_dxcore(monkeypatch, gdi, {(0, 0xA1): 0, (0, 0xA2): 1, (0, 0xC0): 0})
    adapters = liveness._win_adapters()
    assert 6 not in gdi.types and {3, 8, 15} == set(gdi.types)
    assert dx.factory_calls == 1 and sorted(dx.luids) == [(0, 0xA1), (0, 0xA2), (0, 0xC0)]  # software: not asked
    assert adapters[(0, 0xA1)]["integrated"] is False and adapters[(0, 0xA2)]["integrated"] is True
    assert adapters[(0, 0xB0)]["integrated"] is None and "bus" not in adapters[(0, 0xA1)]
    _fake_pdh(monkeypatch,
              dedicated={_luid(0xA1): 2266628096, _luid(0xA2): 90000000, _luid(0xB0): 7},
              shared={_luid(0xA1): 777, _luid(0xA2): 20000000000, _luid(0xB0): 5})
    entries, reason = liveness._gpu_mem_windows(adapters, [_luid(0xA1, upper=False), _luid(0xA2, upper=False)])
    assert reason == "ok" and [e["name"] for e in entries] == ["Arc dGPU", "Arc iGPU"]
    d, i = entries
    assert (d["id"], d["class"], d["pool"], d["pci"], d["used"], d["total"], d["reason"]) == (
        _luid(0xA1), "discrete", "dedicated", None, 2266628096, 6333399040, "ok")
    assert (i["id"], i["class"], i["pool"], i["pci"], i["used"], i["total"], i["reason"]) == (
        _luid(0xA2), "integrated", "shared", None, 90000000 + 20000000000, 63535778816, "ok")
    assert 63535778816 == 134217728 + 0 + 63401561088  # seg[0] + seg[1] + seg[2]
    assert not any("B0" in e["id"] or "C0" in e["id"] for e in entries)
    # a busy row alone (no PDH memory instance) still makes the adapter a sampled GPU
    _fake_pdh(monkeypatch, dedicated={}, shared={})
    entries, reason = liveness._gpu_mem_windows(adapters, [_luid(0xC0)])
    assert reason == "ok" and [e["id"] for e in entries] == [_luid(0xC0)]


def test_gpu_mem_windows_reasons(monkeypatch):
    ad = {"name": "Arc", "kind": "gpu", "integrated": False, "class_reason": None, "seg": (6 * _GIB, 0, 0)}
    one = {(0, 0xA1): ad}
    busy = [_luid(0xA1)]
    # an empty adapter list
    assert liveness._gpu_mem_windows({}, busy) == (None, "adapter list not readable (D3DKMTEnumAdapters)")
    # PDH access denied (PDH_ACCESS_DENIED, then Win32 5) -> no permission
    for rc in ("0xc0000bdb", "0x00000005"):
        _fake_pdh(monkeypatch, boom=OSError("PdhCollectQueryData %s" % rc))
        e = liveness._gpu_mem_windows(one, busy)[0][0]
        assert e["reason"] == "no permission: PDH \\GPU Adapter Memory counters not readable for this user"
        assert e["used"] is None and e["total"] is None and e["pool"] == "dedicated"
    # another PDH error keeps the rc text
    _fake_pdh(monkeypatch, boom=OSError("PdhAddEnglishCounterW 0x800007d0"))
    e = liveness._gpu_mem_windows(one, busy)[0][0]
    assert e["reason"] == "counter not readable: PDH \\GPU Adapter Memory: PdhAddEnglishCounterW 0x800007d0"
    # PDH failing and no busy row: nothing is a sampled GPU -> no entries, the reason
    assert liveness._gpu_mem_windows(one, [])[0] is None
    # no PDH instance for the adapter (busy row only)
    _fake_pdh(monkeypatch, dedicated={}, shared={})
    e = liveness._gpu_mem_windows(one, busy)[0][0]
    assert e["reason"] == "counter not readable: no PDH GPU Adapter Memory instance for this adapter"
    # segment query failed: used kept, total None
    _fake_pdh(monkeypatch, dedicated={_luid(0xA1): 5}, shared={_luid(0xA1): 6})
    e = liveness._gpu_mem_windows({(0, 0xA1): dict(ad, seg=None)}, busy)[0][0]
    assert (e["used"], e["total"], e["reason"]) == (5, None, "total unknown: D3DKMT GETSEGMENTSIZE failed")
    # pool size 0: used kept
    e = liveness._gpu_mem_windows({(0, 0xA1): dict(ad, seg=(0, 0, 9))}, busy)[0][0]
    assert (e["used"], e["total"], e["reason"]) == (5, None, "total unknown: dedicated pool size 0")
    # a usage above the pool size is never reported as a reading
    e = liveness._gpu_mem_windows({(0, 0xA1): dict(ad, seg=(3, 0, 9))}, busy)[0][0]
    assert e["used"] is None and e["reason"].startswith("counter not readable: ")
    # QAI type 3 isolation (the real _win_adapters over a fake gdi32): a raising or failing query gives seg None
    # and keeps every adapter's name, kind and class
    gpu_bits = 0b10  # DisplaySupported: a plain GPU
    adapters = [
        {"h": 1, "luid": (0, 0xA1), "name": "Arc A", "bits": gpu_bits, "seg": (6 * _GIB, 0, 0)},
        {"h": 2, "luid": (0, 0xA2), "name": "Arc B", "bits": gpu_bits, "seg": "raise"},
        {"h": 3, "luid": (0, 0xA3), "name": "Arc C", "bits": gpu_bits, "seg": None},
    ]
    _fake_dxcore(monkeypatch, _fake_gdi(adapters), {(0, n): 0 for n in (0xA1, 0xA2, 0xA3)})
    got = liveness._win_adapters()
    ok = {"kind": "gpu", "integrated": False, "class_reason": None}
    assert got == {(0, 0xA1): dict(ok, name="Arc A", seg=(6 * _GIB, 0, 0)),
                   (0, 0xA2): dict(ok, name="Arc B", seg=None),
                   (0, 0xA3): dict(ok, name="Arc C", seg=None)}
    _fake_pdh(monkeypatch, dedicated={_luid(n): 1 for n in (0xA1, 0xA2, 0xA3)}, shared={})
    entries, _ = liveness._gpu_mem_windows(got, [_luid(n) for n in (0xA1, 0xA2, 0xA3)])
    assert [e["name"] for e in entries] == ["Arc A", "Arc B", "Arc C"]
    assert entries[0]["reason"] == "ok" and entries[0]["pool"] == "dedicated"
    for e in entries[1:]:
        assert (e["class"], e["pool"], e["used"], e["total"]) == ("discrete", "dedicated", 1, None)
        assert e["reason"] == "total unknown: D3DKMT GETSEGMENTSIZE failed"
    # no entry ever breaks the reason classes
    assert all(e["reason"] == "ok" or e["reason"].startswith(_MEM_PFX) for e in entries)


def test_gpu_mem_windows_class(monkeypatch):
    """The class is DXCore's IsIntegrated and nothing else: a DXCore that cannot be loaded, a factory rc, a
    GetAdapterByLuid rc or a GetProperty rc gives class unknown, pool unknown, no reading and the reason naming the
    failed call and its HRESULT (never a guessed pool); the adapter name does not decide the class; the factory is
    created once per sample; an integrated adapter needs both of its PDH counters."""
    gpu_bits = 0b10
    ads = [{"h": 1, "luid": (0, 0xA1), "name": "Arc Pro A380", "bits": gpu_bits, "seg": (6 * _GIB, 0, 0)}]
    pdh = dict(dedicated={_luid(0xA1): 5}, shared={_luid(0xA1): 6})

    def entry(**dxkw):
        dx = _fake_dxcore(monkeypatch, _fake_gdi(ads), {(0, 0xA1): 0}, **dxkw)
        _fake_pdh(monkeypatch, **pdh)
        entries, reason = liveness._gpu_mem_windows(liveness._win_adapters(), [_luid(0xA1)])
        assert reason == "ok" and len(entries) == 1
        return entries[0], dx

    for kw, call in ((dict(load_error=OSError("dxcore.dll not found")), "DXCore not loadable (dxcore.dll not found)"),
                     (dict(factory_rc=0x80004005), "DXCoreCreateAdapterFactory rc 0x80004005"),
                     (dict(luid_rc=0x887A0002), "GetAdapterByLuid rc 0x887A0002"),
                     (dict(prop_rc=0x80070057), "GetProperty(IsIntegrated) rc 0x80070057")):
        e, _ = entry(**kw)
        assert (e["class"], e["pool"], e["used"], e["total"]) == ("unknown", "unknown", None, None)
        assert e["reason"] == "counter not readable: GPU class not reported (%s), memory pool unknown" % call
    # a signed HRESULT (what ctypes returns for 0x80004005) prints in the unsigned hex form
    e, _ = entry(factory_rc=-2147467259)
    assert "rc 0x80004005)" in e["reason"]
    # the answer decides, not the name: an integrated adapter named like a discrete card stays integrated, a
    # discrete one named like an integrated part stays discrete; one factory serves the whole sample
    ads2 = [{"h": 1, "luid": (0, 0xA1), "name": "Arc Pro B70", "bits": gpu_bits, "seg": (134217728, 0, 63401561088)},
            {"h": 2, "luid": (0, 0xA2), "name": "Intel(R) Graphics", "bits": gpu_bits, "seg": (6 * _GIB, 0, 0)}]
    dx = _fake_dxcore(monkeypatch, _fake_gdi(ads2), {(0, 0xA1): 1, (0, 0xA2): 0})
    _fake_pdh(monkeypatch, dedicated={_luid(0xA1): 5, _luid(0xA2): 7}, shared={_luid(0xA1): 6, _luid(0xA2): 8})
    entries, _ = liveness._gpu_mem_windows(liveness._win_adapters(), [_luid(0xA1), _luid(0xA2)])
    assert [(e["name"], e["class"], e["pool"], e["used"], e["total"]) for e in entries] == [
        ("Arc Pro B70", "integrated", "shared", 11, 63535778816), ("Intel(R) Graphics", "discrete", "dedicated", 7, 6 * _GIB)]
    assert dx.factory_calls == 1 and dx.releases == 3  # the factory and the two adapters are released
    # an integrated adapter reads both pools: a missing or failing one gives that reason, never a partial sum
    ig = {(0, 0xA1): {"name": "iGPU", "kind": "gpu", "integrated": True, "class_reason": None, "seg": (1, 0, 9)}}
    _fake_pdh(monkeypatch, dedicated={_luid(0xA1): 5}, shared={})
    e = liveness._gpu_mem_windows(ig, [_luid(0xA1)])[0][0]
    assert e["used"] is None and e["reason"] == "counter not readable: no PDH GPU Adapter Memory instance for this adapter"
    _fake_pdh(monkeypatch, dedicated={_luid(0xA1): 5}, shared={_luid(0xA1): -1})
    e = liveness._gpu_mem_windows(ig, [_luid(0xA1)])[0][0]
    assert e["used"] is None and e["reason"] == "counter not readable: PDH \\GPU Adapter Memory reports a negative shared usage"
    _fake_pdh(monkeypatch, dedicated={_luid(0xA1): 5}, shared={_luid(0xA1): 6})
    e = liveness._gpu_mem_windows({(0, 0xA1): dict(ig[(0, 0xA1)], seg=(1, 0, 0))}, [_luid(0xA1)])[0][0]
    assert (e["used"], e["total"], e["reason"]) == (
        None, 1, "counter not readable: PDH \\GPU Adapter Memory usage exceeds the shared pool size")


def _fake_sysman(devices, zesinit_rc=0, block=None, with_zesinit=True):
    """A Level Zero Sysman library: `devices` = [{"pci": (domain, bus, device, function), "mods": [(loc, free,
    size)], "flags": core device flags (default 0: INTEGRATED clear), "props_rc": zesDeviceGetProperties rc
    (default 0)}]; zesDriverGet waits on the Event `block` when given. `lib.calls` records a zeInit call,
    `lib.props` the (stype at byte 0, pNext at byte 8, stype at byte 16) of every zesDeviceGetProperties buffer.
    Plain functions: ctypes arguments are read through ._obj / indexing."""
    import struct
    import types

    ns = types.SimpleNamespace(calls=[], props=[])

    def zeinit(flags):
        ns.calls.append("zeInit")
        return 0

    def dev_props(dev, buf):
        ns.props.append((struct.unpack_from("<I", buf, 0)[0], struct.unpack_from("<Q", buf, 8)[0],
                         struct.unpack_from("<I", buf, 16)[0]))
        d = devices[dev.value - 100]
        if d.get("props_rc"):
            return d["props_rc"]
        struct.pack_into("<I", buf, 44, d.get("flags", 0))  # ze core flags (embedded core at byte 16, +28)
        return 0

    def zesinit(flags):
        return zesinit_rc

    def driver_get(pn, parr):
        if block is not None:
            block.wait(30)
        if parr is None:
            pn._obj.value = 1
        else:
            parr[0] = 1000
        return 0

    def device_get(drv, pn, parr):
        if parr is None:
            pn._obj.value = len(devices)
        else:
            for i in range(len(devices)):
                parr[i] = 100 + i
        return 0

    def pci_props(dev, pref):
        a = pref._obj.address
        a.domain, a.bus, a.device, a.function = devices[dev.value - 100]["pci"]
        return 0

    def enum_mods(dev, pn, parr):
        mods = devices[dev.value - 100]["mods"]
        if parr is None:
            pn._obj.value = len(mods)
        else:
            for k in range(len(mods)):
                parr[k] = 1000 + 10 * (dev.value - 100) + k
        return 0

    def mod_props(mem, pref):
        pref._obj.location = devices[(mem.value - 1000) // 10]["mods"][(mem.value - 1000) % 10][0]
        return 0

    def mod_state(mem, pref):
        _, free, size = devices[(mem.value - 1000) // 10]["mods"][(mem.value - 1000) % 10]
        pref._obj.free, pref._obj.size = free, size
        return 0

    ns.zeInit = zeinit
    if with_zesinit:
        ns.zesInit = zesinit
    ns.zesDriverGet, ns.zesDeviceGet, ns.zesDevicePciGetProperties = driver_get, device_get, pci_props
    ns.zesDeviceEnumMemoryModules, ns.zesMemoryGetProperties, ns.zesMemoryGetState = enum_mods, mod_props, mod_state
    ns.zesDeviceGetProperties = dev_props
    return ns


_CARD0 = {"card0": {"pci": "0000:87:00.0", "pci_id": "8086:E223", "driver": "xe", "nodes": {"card0"},
                    "devs": set()}}
_PCI87 = (0, 0x87, 0, 0)
_PERFMON = 1 << 38


def _linux_mem(monkeypatch, lib, cap, cards=None, **kw):
    monkeypatch.setattr(liveness, "_sysman_lib", lambda: lib)
    monkeypatch.setattr(liveness, "_cap_eff", lambda: cap)
    return liveness._gpu_mem_linux(_CARD0 if cards is None else cards, **kw)


def test_gpu_mem_linux_sysman(monkeypatch):
    """Discrete device (Sysman core flags without INTEGRATED): class discrete, pool dedicated, used = size - free
    with or without CAP_PERFMON; free == size with neither CAP_PERFMON (38) nor CAP_SYS_ADMIN (21) is
    `no permission:`; a device with only system (loc 0) modules has no reading (A39); the class comes from the
    zes_device_properties_t buffer (stype 0x1 at byte 0, pNext 0 at 8, embedded core stype 0x3 at 16, flags at
    44), no zeInit is called, and a failing zesDeviceGetProperties leaves the class unknown."""
    dev = [{"pci": _PCI87, "mods": [(1, 4 * _GIB, 16 * _GIB)], "flags": 0x8}]  # ONDEMANDPAGING, not INTEGRATED
    for cap in (_PERFMON, 0xa80c25fb & ~(_PERFMON | (1 << 21))):  # with CAP_PERFMON; the no-cap shape of a container
        lib = _fake_sysman(dev)
        entries, reason = _linux_mem(monkeypatch, lib, cap)
        assert reason == "ok" and entries == [{"id": "card0", "name": "card0 8086:E223", "class": "discrete",
                                               "pool": "dedicated", "pci": "0000:87:00.0", "used": 12 * _GIB,
                                               "total": 16 * _GIB, "reason": "ok"}]
        assert lib.calls == []  # zesInit alone enumerates: no zeInit
        assert lib.props == [(0x1, 0, 0x3)]  # outer stype ZES, pNext 0, embedded core stype ZE
    full = [{"pci": _PCI87, "mods": [(1, 16 * _GIB, 16 * _GIB)]}]
    for cap in (_PERFMON, 1 << 21):  # free == size with either bit is a real idle reading
        e = _linux_mem(monkeypatch, _fake_sysman(full), cap)[0][0]
        assert (e["used"], e["total"], e["reason"]) == (0, 16 * _GIB, "ok")
    for cap in (0, None):
        e = _linux_mem(monkeypatch, _fake_sysman(full), cap)[0][0]
        assert e["used"] is None and e["total"] == 16 * _GIB and e["pool"] == "dedicated"
        assert e["reason"].startswith("no permission: Sysman reports no device memory use")
    # two device modules add up
    two = [{"pci": _PCI87, "mods": [(1, 1 * _GIB, 8 * _GIB), (1, 2 * _GIB, 8 * _GIB)]}]
    e = _linux_mem(monkeypatch, _fake_sysman(two), _PERFMON)[0][0]
    assert (e["used"], e["total"]) == (13 * _GIB, 16 * _GIB)
    # a discrete device with only a system (loc 0) module: the free figure is host-wide, so no reading, never ok
    host = [{"pci": _PCI87, "mods": [(0, 18900000000, 62500000000)]}]
    e = _linux_mem(monkeypatch, _fake_sysman(host), _PERFMON)[0][0]
    assert (e["class"], e["pool"], e["used"], e["total"]) == ("discrete", "dedicated", None, None)
    assert e["reason"].startswith("counter not readable: Sysman reports only the system memory pool (loc=system)")
    assert e["reason"] != "ok"
    assert "note" not in e  # only an integrated entry carries the stolen carve-out note
    # zesDeviceGetProperties fails: class unknown, pool unknown, no reading, the reason names the call and rc
    bad = [{"pci": _PCI87, "mods": [(1, 4 * _GIB, 16 * _GIB)], "props_rc": 0x78000001}]
    e = _linux_mem(monkeypatch, _fake_sysman(bad), _PERFMON)[0][0]
    assert (e["class"], e["pool"], e["used"], e["total"]) == ("unknown", "unknown", None, None)
    assert e["reason"] == ("counter not readable: GPU class not reported (Sysman zesDeviceGetProperties rc "
                           "0x78000001), memory pool unknown")


def test_gpu_mem_linux_igfx_xe(monkeypatch, tmp_path, fake):
    """An integrated xe card (Sysman INTEGRATED flag): class integrated, pool shared, used = the xe system-memory
    region used of its render node, total = TTM pages_limit x page size (a soft limit: used above it stays a
    reading), every such entry carries the stolen carve-out `note`; each unreadable part has its reason; the REAL
    `_xe_sysmem_used` is run over a patched os.open / _ioctl; nothing reads the host memory total file."""
    import builtins
    import ctypes
    import errno
    import struct

    _, drm = fake
    ttm = tmp_path / "pages_limit"
    ttm.write_text("8080090\n")
    limit = 8080090 * 4096
    monkeypatch.setattr(liveness, "_TTM_PAGES_LIMIT", str(ttm))
    monkeypatch.setattr(liveness, "_page_size", lambda: 4096)
    monkeypatch.setenv("LAIATH_LIVENESS_DEV_ROOT", str(tmp_path / "dri"))
    pci = "0000:00:02.0"
    cards = {"card0": {"pci": pci, "pci_id": "8086:B080", "driver": "xe", "nodes": {"card0", "renderD128"},
                       "devs": set()}}
    dev = [{"pci": (0, 0, 2, 0), "mods": [(0, 1, 2)], "flags": 0x9}]  # INTEGRATED + ONDEMANDPAGING
    seen_open, asked = [], []
    real_open = builtins.open

    def spy_open(path, *a, **k):
        seen_open.append(str(path))
        return real_open(path, *a, **k)

    def entry(used_reply, cards=cards):
        with monkeypatch.context() as stub:  # scoped: the REAL _xe_sysmem_used is exercised after this function
            stub.setattr(liveness, "_xe_sysmem_used", lambda p: asked.append(p) or used_reply)
            e = _linux_mem(monkeypatch, _fake_sysman(dev), _PERFMON, cards=cards)[0][0]
        assert e["class"] == "integrated" and e["pool"] == "shared" and e["pci"] == pci
        assert e["note"].startswith("excludes the BIOS stolen")  # every integrated entry, readable or not
        return e

    with monkeypatch.context() as mp:
        mp.setattr(builtins, "open", spy_open)
        e = entry((382599168, "ok"))
        assert asked == [os.path.join(str(tmp_path / "dri"), "renderD128")]
        assert (e["used"], e["total"], e["reason"]) == (382599168, limit, "ok") and limit == 33096048640
        # pages_limit unreadable or 0: the total is unknown, used is kept
        (tmp_path / "zero").write_text("0\n")
        for bad in (str(tmp_path / "missing"), str(tmp_path / "zero")):
            mp.setattr(liveness, "_TTM_PAGES_LIMIT", bad)
            e = entry((382599168, "ok"))
            assert (e["used"], e["total"]) == (382599168, None)
            assert e["reason"].startswith("total unknown: TTM pages_limit not readable")
        mp.setattr(liveness, "_TTM_PAGES_LIMIT", str(ttm))
        # a render node the user cannot open, an ioctl error: no reading, the reason class of the reader
        e = entry((None, "no permission: render node /dev/dri/renderD128 not openable by this user"))
        assert e["used"] is None and e["total"] == limit and e["reason"].startswith("no permission: render node")
        e = entry((None, "counter not readable: xe memory region query failed (ENOTTY)"))
        assert e["used"] is None and e["reason"].startswith("counter not readable: ")
        # TTM pages_limit is a soft limit: used above it is a reading (reason ok), not an error
        over = int(limit * 1.05)
        e = entry((over, "ok"))
        assert (e["used"], e["total"], e["reason"]) == (over, limit, "ok")
        # a driver without the xe region query, a card with no render node
        e = entry((1, "ok"), cards={"card0": dict(cards["card0"], driver="i915")})
        assert e["used"] is None and e["reason"] == (
            "counter not readable: driver i915 has no memory region query this sampler reads (xe only)")
        e = entry((1, "ok"), cards={"card0": dict(cards["card0"], nodes={"card0"})})
        assert e["used"] is None and e["reason"] == ("counter not readable: no render node for %s in this "
                                                      "environment" % pci)
    assert not any("meminfo" in p for p in seen_open)  # the limit is the TTM one, never the host memory total

    # the REAL _xe_sysmem_used over a patched os.open / os.close / _ioctl
    def region(mem_class, used):
        return struct.pack("<HHIQQQQ", mem_class, 0, 4096, 1 << 34, used, 0, 0).ljust(88, b"\0")

    both = struct.pack("<II", 2, 0) + region(1, 999) + region(0, 382599168)  # 8 + 2 * 88 bytes
    vram_only = struct.pack("<II", 1, 0) + region(1, 999)
    node = "/dev/dri/renderD128"
    state = {"payload": both, "open": None, "ioctl": None, "calls": [], "closed": []}

    def fake_open(path, flags, *a):
        state["calls"].append(("open", path, flags))
        if state["open"] is not None:
            raise state["open"]
        return 77

    def fake_ioctl(fd, req, buf):
        state["calls"].append(("ioctl", fd, req))
        if state["ioctl"] is not None:
            raise state["ioctl"]
        ext, query, size, data = struct.unpack_from("<QIIQQQ", buf)[:4]
        assert req == 0xC0286440 and query == 1 and ext == 0
        if [c[0] for c in state["calls"]].count("ioctl") == 1:
            assert (size, data) == (0, 0)  # call 1 asks for the size
            struct.pack_into("<I", buf, 12, len(state["payload"]))
        else:
            assert size == len(state["payload"]) and data  # call 2 hands over a buffer of that size
            ctypes.memmove(data, state["payload"], len(state["payload"]))
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(os, "open", fake_open)
        mp.setattr(os, "close", lambda fd: state["closed"].append(fd))
        mp.setattr(liveness, "_ioctl", fake_ioctl)
        assert liveness._xe_sysmem_used(node) == (382599168, "ok")
        assert state["calls"][0] == ("open", node, os.O_RDWR) and state["closed"] == [77]
        assert [c[0] for c in state["calls"]].count("ioctl") == 2
        state["payload"], state["calls"], state["closed"] = vram_only, [], []
        assert liveness._xe_sysmem_used(node) == (None, "counter not readable: xe reports no system memory region")
        assert state["closed"] == [77]
        state["ioctl"], state["closed"] = OSError(errno.ENOTTY, "Inappropriate ioctl"), []
        assert liveness._xe_sysmem_used(node) == (None, "counter not readable: xe memory region query failed (ENOTTY)")
        assert state["closed"] == [77]  # the fd is released on the error path
        state["ioctl"], state["open"] = None, OSError(errno.EACCES, "Permission denied")
        out = liveness._xe_sysmem_used(node)
        assert out == (None, "no permission: render node %s not openable by this user" % node)
        state["open"] = OSError(errno.ENOENT, "No such file")
        assert liveness._xe_sysmem_used(node)[1].startswith("counter not readable: render node ")

    # intel_cards carries the bound driver of each card
    _card(drm, "card0", pci, pci_id="8086:B080", driver="i915", render="renderD128")
    assert liveness.intel_cards(str(drm))["card0"]["driver"] == "i915"


def test_gpu_mem_linux_failures(monkeypatch):
    import threading
    import time

    dev = [{"pci": _PCI87, "mods": [(1, 4 * _GIB, 16 * _GIB)]}]

    def run(lib=None, cap=_PERFMON, cards=None, **kw):
        env = dict(os.environ)
        out = _linux_mem(monkeypatch, lib, cap, cards, **kw)
        assert dict(os.environ) == env  # the reader never writes the environment (no ZES_ENABLE_SYSMAN)
        return out

    def reason(out):
        entries, top = out
        assert top == "ok" and len(entries) == 1
        e = entries[0]
        assert e["used"] is None and e["reason"].startswith(_MEM_PFX), e
        return e["reason"]

    assert liveness._gpu_mem_linux({}) == (None, "no Intel GPU card")

    def no_loader():
        raise OSError("libze_loader.so.1: cannot open shared object file")

    monkeypatch.setattr(liveness, "_sysman_lib", no_loader)
    monkeypatch.setattr(liveness, "_cap_eff", lambda: _PERFMON)
    assert reason(liveness._gpu_mem_linux(_CARD0)).startswith(
        "counter not readable: Level Zero loader libze_loader.so.1 not loadable (libze_loader.so.1: cannot open")
    assert reason(run(_fake_sysman(dev, zesinit_rc=0x78000001))) == "counter not readable: Sysman zesInit rc 0x78000001"
    assert reason(run(_fake_sysman(dev, with_zesinit=False))) == "counter not readable: Sysman zesInit missing"
    # a card the Sysman devices do not include
    other = {"card0": dict(_CARD0["card0"], pci="0000:99:00.0")}
    assert reason(run(_fake_sysman(dev), cards=other)) == (
        "counter not readable: no Level Zero Sysman device for 0000:99:00.0 in this environment")
    # no memory module / size 0
    assert reason(run(_fake_sysman([{"pci": _PCI87, "mods": []}]))) == \
        "counter not readable: Sysman lists no memory module"
    assert reason(run(_fake_sysman([{"pci": _PCI87, "mods": [(1, 0, 0)]}]))) == \
        "total unknown: Sysman reports size 0"
    # the reader thread does not finish: back within timeout + 1 s
    block = threading.Event()
    t0 = time.time()
    try:
        out = run(_fake_sysman(dev, block=block), timeout=0.3)
        assert time.time() - t0 < 1.3
        assert reason(out) == "counter not readable: Sysman read timed out after 0.3 s"
    finally:
        block.set()
    # an integrated xe card whose region query blocks (a wedged device): the query runs inside the joined reader
    # thread, so the sample is back within timeout + 1 s with the reader-timeout reason (bounded: the gate wait
    # is 30 s at most and is released in the finally)
    import errno

    igfx_cards = {"card0": dict(_CARD0["card0"], nodes={"card0", "renderD128"})}
    igfx_dev = [{"pci": _PCI87, "mods": [], "flags": 0x9}]
    gate, closed = threading.Event(), threading.Event()
    real_fd = os.open(os.devnull, os.O_RDONLY)

    def blocked_ioctl(fd, req, buf):
        gate.wait(30)
        raise OSError(errno.EIO, "wedged device")

    try:
        with monkeypatch.context() as mp:
            mp.setattr(os, "open", lambda path, flags, *a: real_fd)
            mp.setattr(os, "close", lambda fd: closed.set())
            mp.setattr(liveness, "_ioctl", blocked_ioctl)
            t0 = time.time()
            try:
                out = run(_fake_sysman(igfx_dev), cards=igfx_cards, timeout=0.3)
                assert time.time() - t0 < 1.3
                assert reason(out) == "counter not readable: Sysman read timed out after 0.3 s"
            finally:
                gate.set()
                assert closed.wait(5)  # the reader thread ended (its fd was released through the patched close)
    finally:
        os.close(real_fd)
    # any exception inside the reader leaves the sample intact (machine() path)
    def boom(_):
        raise RuntimeError("sysman gone")

    monkeypatch.setattr(liveness, "_gpu_mem_linux", boom)
    assert liveness._gpu_mem_safe(lambda: liveness._gpu_mem_linux(_CARD0)) == \
        (None, "gpu mem read failed: sysman gone")


def test_machine_sample_gpu_mem(fake, monkeypatch):
    """machine() carries gpu_mem / gpu_mem_reason on every branch: Linux without a card, Linux with a Sysman
    reading, a failing reader, Windows, and the WSL no-reading branch."""
    root, drm = fake
    (root / "stat").write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 100 0 50 800 50 0 0 0 0 0\nbtime 1\n")
    for k in ("ONEAPI_DEVICE_SELECTOR", "ZE_AFFINITY_MASK"):
        monkeypatch.delenv(k, raising=False)
    m = liveness.machine()
    assert m["gpu_mem"] is None and m["gpu_mem_reason"] == "no Intel GPU card"
    _card(drm, "card0", "0000:87:00.0")
    dev = [{"pci": _PCI87, "mods": [(1, 4 * _GIB, 16 * _GIB)]}]
    monkeypatch.setattr(liveness, "_sysman_lib", lambda: _fake_sysman(dev))
    monkeypatch.setattr(liveness, "_cap_eff", lambda: _PERFMON)
    m = liveness.machine()
    assert m["gpu_mem_reason"] == "ok" and [
        (e["id"], e["class"], e["pci"], e["used"], e["total"]) for e in m["gpu_mem"]] == [
        ("card0", "discrete", "0000:87:00.0", 12 * _GIB, 16 * _GIB)]
    monkeypatch.setattr(liveness, "_gpu_mem_linux", lambda cards: 1 / 0)
    m = liveness.machine()
    assert m["gpu_mem"] is None and m["gpu_mem_reason"] == "gpu mem read failed: division by zero"
    # Windows: the one _win_adapters result feeds windows_split and the memory reader; busy ids = the PDH rows
    adapters = {(0, 0xA1): {"name": "Arc", "kind": "gpu", "integrated": False, "class_reason": None,
                            "seg": (6 * _GIB, 0, 0)}}
    monkeypatch.setattr(liveness, "_gpus_windows",
                        lambda: ([{"id": _luid(0xA1, upper=False), "engines": {"eng_0_engtype_3D": 0}}], "ok"))
    monkeypatch.setattr(liveness, "_win_adapters", lambda: adapters)
    monkeypatch.setattr(liveness, "_host_windows", lambda: {"uptime_s": 1.0, "boot_id": None})
    monkeypatch.setattr(liveness, "_cpu_name_windows", lambda: None)
    monkeypatch.setattr(liveness, "_cpu_windows", lambda: {"busy_ticks": 0, "total_ticks": 0})
    _fake_pdh(monkeypatch, dedicated={_luid(0xA1): 3 * _GIB}, shared={})
    m = liveness._machine_windows(1.0)
    assert m["gpu_mem_reason"] == "ok" and [
        (e["class"], e["pool"], e["used"], e["total"], e["reason"]) for e in m["gpu_mem"]] == [
        ("discrete", "dedicated", 3 * _GIB, 6 * _GIB, "ok")]
    monkeypatch.setattr(liveness, "_gpu_mem_windows", lambda a, b: 1 / 0)
    m = liveness._machine_windows(1.0)
    assert m["gpu_mem"] is None and m["gpu_mem_reason"] == "gpu mem read failed: division by zero"
    # WSL VM whose Windows host is not reached: no reading, the same reason as the GPU counters
    (root / "sys" / "fs" / "binfmt_misc").mkdir(parents=True)
    (root / "sys" / "fs" / "binfmt_misc" / "WSLInterop").write_text("enabled\n")
    monkeypatch.delenv("LAIATH_LIVENESS_WSL_HOP", raising=False)
    monkeypatch.setattr(liveness.shutil, "which", lambda exe: None)
    m = liveness.machine()
    assert m["gpu_mem"] is None and m["gpu_mem_reason"] == m["gpu_reason"]
