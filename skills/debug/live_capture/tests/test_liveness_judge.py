# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""liveness_judge: pure tables for signals(), judge() and machine_delta() (plan K3 / K10)."""
import pytest

import liveness_judge as lj

EPS = 0.02


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("LAIATH_LIVENESS_CPU_EPS", raising=False)
    monkeypatch.delenv("LAIATH_MACHINE_IDLE_PCT", raising=False)


def smp(t, tids=None, *, state="S", pid=100, start="1", io=0, cycles=None, idle=None, logs=None,
        zombie=0, extra=None):
    """K1 sample with one process; tids = {tid: cpu_s}."""
    tids = {11: 0.0} if tids is None else tids
    proc = {"pid": pid, "start": start, "comm": "t", "state": state,
            "cpu_s": float(sum(tids.values())), "io_b": io,
            "threads": [{"tid": k, "state": "R", "cpu_s": float(v)} for k, v in tids.items()],
            "zombie_leader_live_threads": zombie}
    return {"t": float(t), "host": {"uptime_s": 1000.0 + t, "boot_id": "b"},
            "procs": [proc] + list(extra or []),
            "gpu_client": {"cycles": cycles, "reason": "" if cycles is not None else "x"},
            "gpu_device": {"idle_ms": idle, "reason": "" if idle else "no-gtidle"},
            "logs": logs if logs is not None else {"case.log": {"size": 100, "mtime": 5.0}}}


def win(cpu=(0, 10, 20), cycles=(None, None, None), idle=(None, None, None), io=(0, 0, 0),
        tid=11, **kw):
    return [smp(30 * i, {tid: cpu[i]}, cycles=cycles[i],
                idle=None if idle[i] is None else {"gt0": idle[i]}, io=io[i], **kw)
            for i in range(3)]


def cap(*threads, status="ok"):
    """hang summary.json: threads = (tid, class, [frames])."""
    return {"status": status, "targets": [{"pid": 100, "image": "t", "attach": "ok", "threads": [
        {"tid": str(t), "state": "R", "class": c, "top": f} for t, c, f in threads]}]}


SPIN = ["spin_fn+0x10 at a.c:5", "main"]
SPIN2 = ["spin_fn+0x44 at a.c:9", "main"]
BUSY = (0, 100, 200)          # idle_ms growing 100 ms per 30 s: gt busy
IDLEGT = (0, 29000, 58000)    # idle_ms growing 29 s per 30 s: gt idle
FLAT = (5000, 5000, 5000)     # cycles flat


def test_signals_table():
    base = smp(0, {11: 0.0}, cycles=100, idle={"gt0": 0})
    # out: log grew / mtime moved / new log / server log; steady -> false
    steady = {"case.log": {"size": 100, "mtime": 5.0}}
    rows = [
        ("log-grew", {"case.log": {"size": 150, "mtime": 5.0}}, True, 50),
        ("mtime-moved", {"case.log": {"size": 100, "mtime": 9.0}}, True, 0),
        ("steady", steady, False, 0),
        ("new-server-log", dict(steady, **{"srv.log": {"size": 7, "mtime": 1.0}}), True, 7),
        ("unreadable-log", {"case.log": None}, False, 0),
    ]
    for name, logs, out, b in rows:
        s = lj.signals(base, smp(30, {11: 0.0}, logs=logs, cycles=100, idle={"gt0": 0}))
        assert (s["out"], s["out_b"]) == (out, b), name
    # io growth
    assert lj.signals(base, smp(30, io=5))["io"] is True
    assert lj.signals(base, smp(30, io=0))["io"] is False
    assert lj.signals(base, smp(30, io=None))["io"] is None
    # cpu: above and below CPU_EPS * dt (0.02 * 30 = 0.6 s)
    assert lj.signals(base, smp(30, {11: 0.7}))["cpu"] is True
    assert lj.signals(base, smp(30, {11: 0.5}))["cpu"] is False
    assert lj.signals(base, smp(30, {11: 0.7}))["tid_cpu"] == {"11": pytest.approx(0.7)}
    # a process missing from prev counts its whole cpu_s
    new = smp(30, {11: 0.0}, extra=[{"pid": 200, "start": "9", "comm": "n", "state": "R",
                                     "cpu_s": 5.0, "io_b": 0, "zombie_leader_live_threads": 0,
                                     "threads": [{"tid": 21, "state": "R", "cpu_s": 5.0}]}])
    s = lj.signals(base, new)
    assert s["cpu"] is True and s["cpu_s"] == pytest.approx(5.0)
    # gpuc: growing / flat / null on either side
    assert lj.signals(base, smp(30, cycles=101))["gpuc"] is True
    assert lj.signals(base, smp(30, cycles=100))["gpuc"] is False
    assert lj.signals(base, smp(30, cycles=None))["gpuc"] is None
    assert lj.signals(smp(0, cycles=None), smp(30, cycles=100))["gpuc"] is None
    # gpud: idle_ms grew by < 0.9 * dt * 1000 (27000) busy; more is idle; unknown when null
    assert lj.signals(base, smp(30, idle={"gt0": 100}))["gpud"] is True
    assert lj.signals(base, smp(30, idle={"gt0": 29000}))["gpud"] is False
    assert lj.signals(base, smp(30, idle=None))["gpud"] is None
    # zombie-leader-cpu: Z leader with live threads whose cpu grows
    z0 = smp(0, {11: 0.0, 12: 0.0}, state="Z", zombie=1)
    assert lj.signals(z0, smp(30, {11: 0.0, 12: 9.0}, state="Z", zombie=1))["zombie_cpu"] is True
    assert lj.signals(z0, smp(30, {11: 0.0, 12: 0.0}, state="Z", zombie=1))["zombie_cpu"] is False
    assert lj.signals(base, smp(30, {11: 9.0}))["zombie_cpu"] is None
    # null / failed sample -> all-null, never CPU-flat
    for bad in (None, {}, {"t": 1.0}):
        s = lj.signals(base, bad)
        assert s["cpu"] is None and s["out"] is None and s["gpuc"] is None and s["gpud"] is None
        assert lj.signals(bad, base)["cpu"] is None
    # CPU_EPS env override
    assert lj.signals(base, smp(30, {11: 0.5}))["cpu"] is False


def test_signals_gpud_dut_only():
    """gpud judges the DUT card's gts only; DUT unknown / absent from the sample -> the base behaviour."""
    c0, c2 = "card0/device/tile0/gt0", "card2/device/tile0/gt0"

    def run(dut, idle0, idle2, drop_dut_key=False):
        a = smp(0, idle={c0: 0, c2: 0})
        b = smp(30, idle={c0: idle0, c2: idle2})
        if not drop_dut_key:
            b["dut"] = dut
        return lj.signals(a, b)["gpud"]

    # card0 busy (idle +100 ms / 30 s), card2 idle (+29000 ms / 30 s)
    assert run({"card": "card2"}, 100, 29000) is False
    assert run({"card": "card0"}, 100, 29000) is True
    assert run(None, 100, 29000) is True                        # DUT unknown: all cards, as base
    assert run({"card": ""}, 100, 29000) is True                # empty card name: unknown
    assert run({"card": "card5"}, 100, 29000) is None           # DUT card has no idle key
    # no gtidle at all on the DUT's sample -> None
    a, b = smp(0, idle=None), smp(30, idle=None)
    b["dut"] = {"card": "card2"}
    assert lj.signals(a, b)["gpud"] is None
    # RT-6c: an older sampler series without a `dut` key -> every card
    assert run(None, 100, 29000, drop_dut_key=True) is True
    assert run(None, 29000, 29000, drop_dut_key=True) is False


def test_signals_cpu_eps_env(monkeypatch):
    base = smp(0, {11: 0.0})
    monkeypatch.setenv("LAIATH_LIVENESS_CPU_EPS", "0.001")
    assert lj.signals(base, smp(30, {11: 0.5}))["cpu"] is True
    monkeypatch.setenv("LAIATH_LIVENESS_CPU_EPS", "bogus")
    assert lj.cpu_eps() == lj.DEFAULT_CPU_EPS


def _judge_rows():
    spin1, spin2 = cap((11, "spinning", SPIN)), cap((11, "spinning", SPIN2))
    gw1 = cap((11, "gpu-wait", ["zeEventHostSynchronize", "sycl::event::wait"]))
    gw2 = cap((11, "gpu-wait", ["zeEventHostSynchronize+0x3", "sycl::event::wait"]))
    blocked = cap((11, "blocked", ["futex_wait", "pthread_cond_wait", "main"]))
    flat = (5.0, 5.0, 5.0)
    z = [smp(30 * i, {11: 0.0, 12: 10.0 * i}, state="Z", zombie=1, cycles=5000) for i in range(3)]
    unknown = win()
    unknown[1] = None
    return [
        # name, samples, cap1, cap2, kind, reason
        ("same-tid-same-top", win(cycles=FLAT), spin1, spin2, "host-spin", "same-tid-same-top"),
        ("same-tid-same-top-gpud-idle", win(idle=IDLEGT), spin1, spin2, "host-spin",
         "same-tid-same-top"),
        ("churning-tids", win(cycles=FLAT), spin1, cap((11, "spinning", ["other_fn", "main"])),
         None, "frames-moved"),
        ("tid-not-growing-cpu-mixed", win(cpu=(0, 10, 10), cycles=FLAT), spin1, spin2, None,
         "cpu-mixed"),
        ("tid-not-growing-other-tid", [smp(0, {11: 0, 12: 0}, cycles=5000),
                                      smp(30, {11: 0, 12: 10}, cycles=5000),
                                      smp(60, {11: 0, 12: 20}, cycles=5000)],
         spin1, spin2, None, "frames-moved"),
        ("gpu-wait+gpud", win(cycles=FLAT, idle=BUSY), gw1, gw2, "gpu-hang", "gpu-wait-gpud-busy"),
        ("gpu-unknown", win(idle=BUSY), spin1, spin2, None, "gpu-unknown"),
        ("gpu-unknown-gpuc-null-gpud-null", win(), spin1, spin2, None, "gpu-unknown"),
        ("all-blocked", win(cpu=flat, cycles=FLAT), blocked, None, "deadlock", "all-blocked"),
        ("all-blocked-gpud-idle", win(cpu=flat, idle=IDLEGT), blocked, None, "deadlock",
         "all-blocked"),
        ("deadlock-gpu-busy", win(cpu=flat, cycles=FLAT, idle=BUSY), blocked, None, None,
         "gpu-busy"),
        ("deadlock-gpu-unknown", win(cpu=flat), blocked, None, None, "gpu-unknown"),
        ("gpu-wait-cpu-flat-gpud-busy", win(cpu=flat, cycles=FLAT, idle=BUSY), gw1, None,
         "gpu-hang", "gpu-wait-gpud-busy"),
        ("gpu-wait-cpu-flat-gpud-idle", win(cpu=flat, cycles=FLAT, idle=IDLEGT), gw1, None, None,
         "gpu-unknown"),
        ("io-wait", win(cpu=flat, cycles=FLAT),
         cap((11, "blocked", ["__recvfrom", "sock_read", "main"])), None, None, "io-wait"),
        ("io-wait-windows", win(cpu=flat, cycles=FLAT),
         cap((11, "blocked", ["ntdll!NtDeviceIoControlFile", "mswsock!WSPRecv"])), None, None,
         "io-wait"),
        ("progress", win(cycles=FLAT, io=(0, 10, 20)), spin1, spin2, None, "progress"),
        ("progress-gpuc-growing", win(cycles=(5000, 5100, 5200)), spin1, spin2, None, "progress"),
        ("progress-out", [smp(0), smp(30, logs={"case.log": {"size": 200, "mtime": 9.0}}),
                          smp(60, logs={"case.log": {"size": 200, "mtime": 9.0}})],
         blocked, None, None, "progress"),
        ("sample-unknown", unknown, spin1, spin2, None, "sample-unknown"),
        ("no-samples", [], spin1, spin2, None, "sample-unknown"),
        ("no-targets", win(cpu=flat, cycles=FLAT), {"status": "ok", "targets": []}, None, None,
         "no-stacks"),
        ("capture-failed", win(cpu=flat, cycles=FLAT), {"status": "failed", "targets": []}, None,
         None, "no-stacks"),
        ("spinning-thread-while-cpu-flat", win(cpu=flat, cycles=FLAT), spin1, None, None,
         "no-stacks"),
        ("moving-no-cap2", win(cycles=FLAT), spin1, None, None, "no-stacks"),
        ("zombie-leader-cpu", z, {"status": "ok", "targets": []}, None, "host-spin",
         "zombie-leader-cpu"),
        ("zombie-leader-cpu-gpu-unknown", [dict(s, gpu_client={"cycles": None, "reason": "x"})
                                           for s in z],
         {"status": "ok", "targets": []}, None, None, "no-stacks"),
        ("cpu-mixed", win(cpu=(0, 10, 10), cycles=FLAT), blocked, None, None, "cpu-mixed"),
    ]


@pytest.mark.parametrize("row", _judge_rows(), ids=lambda r: r[0])
def test_judge_row(row):
    name, samples, c1, c2, kind, reason = row
    v = lj.judge(samples, c1, c2)
    assert (v["kind"], v["reason"]) == (kind, reason), (name, v)


def test_judge_table():
    """Every row at once (the V01 evidence name) plus the window summaries."""
    for row in _judge_rows():
        name, samples, c1, c2, kind, reason = row
        v = lj.judge(samples, c1, c2)
        assert (v["kind"], v["reason"]) == (kind, reason), (name, v)
    v = lj.judge(win(cycles=FLAT, idle=BUSY), cap((11, "gpu-wait", ["zeEventHostSynchronize"])),
                 cap((11, "gpu-wait", ["zeEventHostSynchronize"])))
    assert (v["cpu"], v["gpuc"], v["gpud"]) == ("moving", "flat", "busy")
    assert lj.judge([], None)["cpu"] == "unknown"


def test_judge_groups_fallback():
    """A summary with only groups[] (no threads[]) still matches by tid and stripped top."""
    def g(top):
        return {"status": "partial", "targets": [{"pid": 1, "groups": [
            {"count": 1, "class": "spinning", "top": top, "tids": ["11"]}]}]}
    v = lj.judge(win(cycles=FLAT), g(SPIN), g(SPIN2))
    assert (v["kind"], v["reason"]) == ("host-spin", "same-tid-same-top")


def test_judge_windows_tid_form():
    """Windows capture tids look like '1dc8.3d40'; the sample tid is the hex tail."""
    samples = win(cycles=FLAT, tid="3d40")
    c = cap(("1dc8.3d40", "spinning", SPIN))
    v = lj.judge(samples, c, cap(("1dc8.3d40", "spinning", SPIN2)))
    assert v["kind"] == "host-spin"


def _cpu(busy, total):
    return {"busy_ticks": busy, "total_ticks": total, "ncpu": 8, "load1": 0.5}


def _msample(t, cpu, gpus, reason=""):
    return {"t": float(t), "host": {"uptime_s": 100.0 + t, "boot_id": "b"}, "cpu": cpu,
            "gpus": gpus, "gpu_reason": reason}


def test_machine_delta():
    # cpu: 1% vs 80% busy ticks at idle_pct 5
    p = _msample(0, _cpu(0, 0), None, "no-gtidle")
    idle = lj.machine_delta(p, _msample(30, _cpu(10, 1000), None, "no-gtidle"), 5)
    busy = lj.machine_delta(p, _msample(30, _cpu(800, 1000), None, "no-gtidle"), 5)
    assert (idle["cpu_state"], idle["cpu_busy_pct"]) == ("idle", pytest.approx(1.0))
    assert (busy["cpu_state"], busy["cpu_busy_pct"]) == ("busy", pytest.approx(80.0))
    assert busy["load1"] == 0.5 and busy["uptime_s"] == 130.0
    # no ticks delta -> unknown
    same = lj.machine_delta(p, _msample(30, _cpu(0, 0), None, "no-gtidle"), 5)
    assert same["cpu_state"] == "unknown" and same["cpu_busy_pct"] is None
    # gtidle: busy % per gt = 100 * (1 - d_idle_ms / d_t_ms)
    g0 = _msample(0, _cpu(0, 0), [{"id": "gt0", "idle_ms": 0}, {"id": "gt1", "idle_ms": 0}])
    g1 = _msample(30, _cpu(0, 100), [{"id": "gt0", "idle_ms": 15000}, {"id": "gt1", "idle_ms": 29900}])
    gpus = {g["id"]: g for g in lj.machine_delta(g0, g1, 5)["gpus"]}
    assert gpus["gt0"]["busy_pct"] == pytest.approx(50.0) and gpus["gt0"]["state"] == "busy"
    assert gpus["gt1"]["state"] == "idle" and gpus["gt1"]["busy_pct"] < 5
    # Windows PDH Running Time (producer shape): adapter busy % = max over its engines
    a = "luid_0x00000000_0x0000a1b2_phys_0"
    w0 = _msample(0, _cpu(0, 0), [{"id": a, "engines": {"3D": 0, "Copy": 0}}])
    w1 = _msample(30, _cpu(0, 100), [{"id": a, "engines": {"3D": 150_000_000, "Copy": 30_000_000}}])
    wg = lj.machine_delta(w0, w1, 5)["gpus"]
    assert len(wg) == 1 and wg[0]["busy_pct"] == pytest.approx(50.0) and wg[0]["state"] == "busy"
    assert wg[0]["id"] == a
    # missing GPU counters -> null + reason
    miss = lj.machine_delta(p, _msample(30, _cpu(10, 1000), None, "no-gtidle"), 5)
    assert miss["gpus"] is None and miss["gpu_reason"] == "no-gtidle"
    pdh = lj.machine_delta(p, _msample(30, _cpu(10, 1000), None, "pdh-unavailable"), 5)
    assert pdh["gpus"] is None and pdh["gpu_reason"] == "pdh-unavailable"
    # a gt that was not in the previous sample is unknown, not 0
    new = lj.machine_delta(_msample(0, _cpu(0, 0), [{"id": "gt0", "idle_ms": 0}]),
                           _msample(30, _cpu(0, 100), [{"id": "gt9", "idle_ms": 5}]), 5)
    assert new["gpus"][0]["busy_pct"] is None and new["gpus"][0]["state"] == "unknown"
    # failed sample -> unknown
    bad = lj.machine_delta(None, p, 5)
    assert bad["cpu_state"] == "unknown" and bad["gpus"] is None


def test_machine_delta_windows_shape():
    """Rows exactly as liveness._gpus_windows returns them: {"id", "engines": {engtype: cumulative 100ns}}."""
    a = "luid_0x00000000_0x0000a1b2_phys_0"
    ten = 10_000_000  # 1 s of Running Time in 100 ns units

    def adapter(prev_engines, cur_engines, dt=30):
        p = _msample(0, _cpu(0, 0), [{"id": a, "engines": prev_engines}])
        c = _msample(dt, _cpu(0, 100), [{"id": a, "engines": cur_engines}])
        return lj.machine_delta(p, c, 5)["gpus"][0]

    # 3D flat, Copy busy 90 %: the adapter is as busy as its busiest engine (not the max-of-cumulative)
    g = adapter({"3D": 500 * ten, "Copy": 0}, {"3D": 500 * ten, "Copy": 27 * ten})
    assert g["id"] == a and g["busy_pct"] == pytest.approx(90.0) and g["state"] == "busy"
    # a 3D instance vanished (process exit, 3D delta < 0) while Copy is busy: adapter from Copy, not None
    g = adapter({"3D": 500 * ten, "Copy": 0}, {"3D": 100 * ten, "Copy": 27 * ten})
    assert g["busy_pct"] == pytest.approx(90.0) and g["state"] == "busy"
    # an engine absent from the previous sample is skipped; the rest still counts
    g = adapter({"Copy": 0}, {"3D": 5 * ten, "Copy": 15 * ten})
    assert g["busy_pct"] == pytest.approx(50.0)
    # every engine negative (all instances vanished) -> unknown, never 0
    g = adapter({"3D": 500 * ten, "Copy": 100 * ten}, {"3D": 10 * ten, "Copy": 0})
    assert g["busy_pct"] is None and g["state"] == "unknown"
    # no engine in common -> unknown
    g = adapter({"3D": 5 * ten}, {"Copy": 5 * ten})
    assert g["busy_pct"] is None and g["state"] == "unknown"
    # all usable engines flat -> idle
    g = adapter({"3D": 5 * ten, "Copy": 5 * ten}, {"3D": 5 * ten, "Copy": 5 * ten})
    assert g["busy_pct"] == pytest.approx(0.0) and g["state"] == "idle"
    # busy % is clamped to 100
    g = adapter({"3D": 0}, {"3D": 90 * ten})
    assert g["busy_pct"] == pytest.approx(100.0)


def test_machine_delta_identity():
    """npus get busy rows like gpus; row identity and the sample's os / via / dut pass through; a failed
    sample still has every key (npus [])."""
    a, n = "luid_0x0_0xAF0A_phys_0", "luid_0x0_0xB468_phys_0"
    ten = 10_000_000
    dut = {"id": a, "name": "B390", "basis": "only GPU adapter"}

    def s(t, g3d, neu):
        d = _msample(t, _cpu(0, 100 * t), [{"id": a, "engines": {"3D": g3d}, "name": "B390", "kind": "gpu",
                                            "dut": True}])
        d.update(os="windows", via="wsl-interop", dut=dut, dut_reason="",
                 npus=[{"id": n, "engines": {"Neural": neu}, "kind": "npu", "name": None, "dut": False}])
        return d

    m = lj.machine_delta(s(0, 0, 0), s(10, 5 * ten, 0), 5)
    assert m["gpus"] == [{"id": a, "busy_pct": pytest.approx(50.0), "state": "busy", "name": "B390",
                          "kind": "gpu", "dut": True}]
    assert m["npus"] == [{"id": n, "busy_pct": pytest.approx(0.0), "state": "idle", "name": None, "kind": "npu",
                          "dut": False}]
    assert (m["os"], m["via"], m["dut"], m["dut_reason"], m["host_reason"]) == (
        "windows", "wsl-interop", dut, "", None)
    # Linux rows: card / pci pass through; a sample without npus -> []
    g0 = _msample(0, _cpu(0, 0), [{"id": "card2/gt0", "idle_ms": 0, "card": "card2", "pci": "0000:87:00.0",
                                   "dut": True}])
    g1 = _msample(30, _cpu(0, 100), [{"id": "card2/gt0", "idle_ms": 30000, "card": "card2",
                                      "pci": "0000:87:00.0", "dut": True, "gt_role": "main"}])
    m = lj.machine_delta(g0, g1, 5)
    assert m["npus"] == [] and m["gpus"][0]["card"] == "card2" and m["gpus"][0]["dut"] is True
    assert m["gpus"][0]["gt_role"] == "main"
    bad = lj.machine_delta(None, None, 5)
    assert bad["npus"] == [] and bad["dut"] is None and bad["os"] is None


def test_idle_pct_env(monkeypatch):
    assert lj.idle_pct() == 5.0
    monkeypatch.setenv("LAIATH_MACHINE_IDLE_PCT", "20")
    assert lj.idle_pct() == 20.0
    monkeypatch.setenv("LAIATH_MACHINE_IDLE_PCT", "500")
    assert lj.idle_pct() == lj.DEFAULT_IDLE_PCT
    for bad in ("abc", "-1", "200", "nan", ""):
        monkeypatch.setenv("LAIATH_MACHINE_IDLE_PCT", bad)
        assert lj.idle_pct() == 5.0, bad


def test_machine_delta_gpu_mem():
    """gpu_mem / gpu_mem_reason pass through from the current sample unchanged on every return (C-MEMPASS): the
    rows keep their nulls and reasons, a sample without the keys gives None, a failed sample is sample-unavailable."""
    mem = [{"id": "card0", "name": "card0 8086:E223", "pool": "device", "pci": "0000:87:00.0", "used": 12,
            "total": 16, "reason": "ok"},
           {"id": "card1", "name": "card1 8086:E223", "pool": "system", "pci": "0000:00:02.0", "used": None,
            "total": None, "reason": "counter not readable: Sysman reports only the system memory pool"}]
    p = _msample(0, _cpu(0, 0), None, "no-gtidle")
    cur = dict(_msample(30, _cpu(10, 1000), None, "no-gtidle"), gpu_mem=mem, gpu_mem_reason="ok")
    d = lj.machine_delta(p, cur, 5)  # no GPU busy rows: the early return still carries the memory keys
    assert d["gpus"] is None and d["gpu_mem"] == mem and d["gpu_mem_reason"] == "ok"
    g0 = _msample(0, _cpu(0, 0), [{"id": "gt0", "idle_ms": 0}])
    g1 = dict(_msample(30, _cpu(0, 100), [{"id": "gt0", "idle_ms": 15000}]), gpu_mem=None,
              gpu_mem_reason="no Intel GPU card")
    d = lj.machine_delta(g0, g1, 5)
    assert d["gpus"][0]["busy_pct"] == pytest.approx(50.0)  # the busy rows are unchanged
    assert d["gpu_mem"] is None and d["gpu_mem_reason"] == "no Intel GPU card"
    old = lj.machine_delta(p, _msample(30, _cpu(10, 1000), None, "no-gtidle"), 5)  # a sampler without the keys
    assert old["gpu_mem"] is None and old["gpu_mem_reason"] is None
    bad = lj.machine_delta(None, cur, 5)
    assert bad["gpu_mem"] is None and bad["gpu_mem_reason"] == "sample-unavailable"
