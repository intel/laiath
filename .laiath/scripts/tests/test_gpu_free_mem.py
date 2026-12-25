# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for gpu_free_mem.py (plan section M2 reader half, section H2 --hw). No GPU needed."""
from __future__ import annotations

import ctypes
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import gpu_free_mem  # noqa: E402

DEV = gpu_free_mem.ZES_MEM_LOC_DEVICE
SYS = gpu_free_mem.ZES_MEM_LOC_SYSTEM


@pytest.mark.parametrize(
    "i, modules, expected",
    [
        (0, [], "MEM-ERR 0 no memory module"),
        # DEVICE + SYSTEM -> the DEVICE sum only
        (1, [(DEV, 10, 100), (SYS, 1000, 5000), (DEV, 20, 200)], "MEM 1 loc=device free=30 size=300"),
        # SYSTEM only -> loc=system
        (2, [(SYS, 7, 70), (SYS, 3, 30)], "MEM 2 loc=system free=10 size=100"),
        # zero-size sum
        (3, [(DEV, 0, 0)], "MEM-ERR 3 size 0"),
        (0, [(SYS, 0, 0), (SYS, 0, 0)], "MEM-ERR 0 size 0"),
    ],
)
def test_device_line_location_sum(i, modules, expected):
    assert gpu_free_mem.device_line(i, modules) == expected


def test_struct_layouts():
    state, props = gpu_free_mem.zes_mem_state_t, gpu_free_mem.zes_mem_properties_t
    assert ctypes.sizeof(state) == 40
    assert ctypes.sizeof(props) == 48
    assert state.free.offset == 24
    assert state.size.offset == 32
    assert props.location.offset == 28


def test_no_loader_mem_err(monkeypatch, capsys):
    def boom():
        raise OSError("libze_loader.so.1: cannot open shared object file")

    monkeypatch.setattr(gpu_free_mem, "_load_loader", boom)
    rc = gpu_free_mem.main()
    out = capsys.readouterr().out
    assert rc == 1
    lines = out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("MEM-ERR - OSError: ")
    assert "Traceback" not in out


def test_zesinit_missing(monkeypatch, capsys):
    class FakeLib:
        pass

    lib = FakeLib()
    lib.zeInit = lambda flags: 0  # a plain function accepts argtypes/restype attributes
    monkeypatch.setattr(gpu_free_mem, "_load_loader", lambda: lib)
    rc = gpu_free_mem.main()
    out = capsys.readouterr().out
    assert rc == 1
    assert out.splitlines() == ["MEM-ERR - zesInit not exported"]


# --- --hw (plan section H2) ---------------------------------------------------------------

HW_ONLY = (
    "zeDriverGet", "zeDeviceGet", "zeDeviceGetProperties", "zeDriverGetApiVersion",
    "zeDriverGetProperties", "zesDeviceGetProperties", "zesMemoryGetBandwidth",
)
ALLOWLIST = {
    "zeInit", "zeDriverGet", "zeDriverGetApiVersion", "zeDriverGetProperties", "zeDeviceGet",
    "zeDeviceGetProperties", "zesInit", "zesDriverGet", "zesDeviceGet", "zesDeviceGetProperties",
    "zesDeviceEnumMemoryModules", "zesMemoryGetProperties", "zesMemoryGetState",
    "zesMemoryGetBandwidth",
}
# handle -> (location, zes_mem_type_t, busWidth, numChannels, free, size, max_bw)
MEMS = {
    0x301: (DEV, 17, 192, 6, 10, 100, 456000000000),
    0x302: (SYS, 0, -1, -1, 1000, 5000, 7),
    0x303: (DEV, 17, 256, 8, 20, 200, 123),
}
MEM_LINE = "MEM 0 loc=device free=30 size=300"
UUID = bytes(range(1, 17))  # the Sysman device and core device 0x500 of driver 0x400
UUID2 = bytes(range(17, 33))  # core device 0x510 of driver 0x401
UUID_HEX = UUID.hex()
UUID2_HEX = UUID2.hex()
BASE_HW = [
    "HW 0 name Intel(R) Arc(TM) B580 Graphics",
    "HW 0 model Intel(R) Arc(TM) B580",
    "HW 0 driver 1.6.31294",
    "HW 0 integrated 1",
    "HW 0 uuid " + UUID_HEX,
    "HW 0 mem0.type 17",
    "HW 0 mem0.bus_width 192",
    "HW 0 mem0.channels 6",
    "HW 0 mem0.max_bw 456000000000",
    "HW 0 mem1.type 17",
    "HW 0 mem1.bus_width 256",
    "HW 0 mem1.channels 8",
    "HW 0 mem1.max_bw 123",
    # driver 1 owns only a type-2 device: api / core_driver, no gpu line
    "HW - drv0.api 1.15",
    "HW - drv0.core_driver 1234567",
    "HW - drv0.gpu0 " + UUID_HEX,
    "HW - drv1.api 1.16",
    "HW - drv1.core_driver 7654321",
]


def _enum(table):
    """count-then-array fake; table(parent handle or None) -> [handle, ...]."""

    def fn(*args):
        head, n, arr = args[:-2], args[-2], args[-1]
        # the Sysman walk passes the raw int handle, the HW code a c_void_p
        items = table(getattr(head[0], "value", head[0]) if head else None)
        if arr is None:
            n._obj.value = len(items)
        else:
            for k, h in enumerate(items):
                arr[k] = h
        return 0

    return fn


def _raise(exc):
    def fn(*args):
        raise exc

    return fn


def _set_uuid(arr, raw):
    for n, b in enumerate(raw):
        arr[n] = b


def make_lib(flags=5, modules=None, dev_types=None, dev_fail=None, devget_rc=None, **override):
    """Fake loader: one Sysman device 0x200 with three modules (DEVICE, SYSTEM, DEVICE); core drivers
    0x400 (device 0x500) and 0x401 (device 0x510); dev_fail {device: rc}, devget_rc {driver: rc}."""
    modules = [0x301, 0x302, 0x303] if modules is None else modules
    dev_types = {0x500: 1, 0x510: 2} if dev_types is None else dev_types
    dev_fail = {} if dev_fail is None else dev_fail
    devget_rc = {} if devget_rc is None else devget_rc

    class FakeLib:
        pass

    lib = FakeLib()
    lib.zeInit = lambda f: 0
    lib.zesInit = lambda f: 0
    lib.zesDriverGet = _enum(lambda parent: [0x100])
    lib.zesDeviceGet = _enum(lambda parent: [0x200])
    lib.zesDeviceEnumMemoryModules = _enum(lambda parent: modules)

    def mem_props(h, p):
        loc, typ, bus, ch = MEMS[h.value][:4]
        o = p._obj
        o.location, o.type, o.busWidth, o.numChannels = loc, typ, bus, ch
        return 0

    def mem_state(h, st):
        st._obj.free, st._obj.size = MEMS[h.value][4:6]
        return 0

    def mem_bw(h, bw):
        bw._obj.maxBandwidth = MEMS[h.value][6]
        return 0

    def zes_props(h, p):
        o = p._obj
        o.core.name = b"Intel(R) Arc(TM) B580 Graphics"
        o.modelName = b"Intel(R) Arc(TM) B580"
        o.driverVersion = b"1.6.31294"
        o.core.flags = flags
        _set_uuid(o.core.uuid, UUID)
        return 0

    lib.zesMemoryGetProperties = mem_props
    lib.zesMemoryGetState = mem_state
    lib.zesMemoryGetBandwidth = mem_bw
    lib.zesDeviceGetProperties = zes_props
    lib.zeDriverGet = _enum(lambda parent: [0x400, 0x401])
    ze_dev_get = _enum(lambda parent: {0x400: [0x500], 0x401: [0x510]}[parent])
    lib.zeDeviceGet = lambda *a: devget_rc.get(a[0].value, 0) or ze_dev_get(*a)

    def ze_props(h, p):
        if h.value in dev_fail:
            return dev_fail[h.value]
        p._obj.type = dev_types[h.value]
        _set_uuid(p._obj.uuid, {0x500: UUID, 0x510: UUID2}[h.value])
        return 0

    def api(h, v):
        v._obj.value = (1 << 16) | {0x400: 15, 0x401: 16}[h.value]
        return 0

    def drv_props(h, p):
        p._obj.driverVersion = {0x400: 1234567, 0x401: 7654321}[h.value]
        return 0

    lib.zeDeviceGetProperties = ze_props
    lib.zeDriverGetApiVersion = api
    lib.zeDriverGetProperties = drv_props
    for name, fn in override.items():
        setattr(lib, name, fn)
    return lib


def run_reader(monkeypatch, capsys, lib, hw):
    monkeypatch.setattr(gpu_free_mem, "_load_loader", lambda: lib)
    monkeypatch.setattr(sys, "argv", ["gpu_free_mem.py"] + (["--hw"] if hw else []))
    rc = gpu_free_mem.main()
    return rc, capsys.readouterr().out.splitlines()


def test_default_output_unchanged(monkeypatch, capsys):
    rc, lines = run_reader(monkeypatch, capsys, make_lib(), hw=False)
    assert (rc, lines) == (0, [MEM_LINE])
    # without --hw no HW-only symbol is needed: a loader that lacks them still works
    lib = make_lib()
    for name in HW_ONLY:
        delattr(lib, name)
    rc, lines = run_reader(monkeypatch, capsys, lib, hw=False)
    assert (rc, lines) == (0, [MEM_LINE])
    # a MEM-ERR device: exit 1, still no HW line
    rc, lines = run_reader(monkeypatch, capsys, make_lib(modules=[]), hw=False)
    assert (rc, lines) == (1, ["MEM-ERR 0 no memory module"])
    # with --hw the default lines come first, unchanged
    rc, lines = run_reader(monkeypatch, capsys, make_lib(), hw=True)
    assert rc == 0 and lines[0] == MEM_LINE


def test_legacy_loader_without_zesinit(monkeypatch, capsys):
    # a pre-1.5 loader: no zesInit / zesDriverGet / zesDeviceGet; core handles serve Sysman (ZES_ENABLE_SYSMAN=1)
    lib = make_lib()
    for name in ("zesInit", "zesDriverGet", "zesDeviceGet"):
        delattr(lib, name)
    seen = []
    enum = lib.zesDeviceEnumMemoryModules
    lib.zesDeviceEnumMemoryModules = lambda *a: seen.append(getattr(a[0], "value", a[0])) or enum(*a)
    rc, lines = run_reader(monkeypatch, capsys, lib, hw=False)
    assert (rc, lines) == (0, [MEM_LINE])
    assert set(seen) == {0x500}  # driver[0] core device, not the Sysman handle
    # zeInit failing keeps the old refusal
    lib.zeInit = lambda f: 0x78000001
    rc, lines = run_reader(monkeypatch, capsys, lib, hw=False)
    assert (rc, lines) == (1, ["MEM-ERR - zesInit not exported"])


def test_hw_lines_from_fake_loader(monkeypatch, capsys):
    rc, lines = run_reader(monkeypatch, capsys, make_lib(), hw=True)
    assert rc == 0
    assert lines[0] == MEM_LINE
    # the SYSTEM module (0x302) is not a used module: no mem2 line, no HW line for its values
    assert sorted(lines[1:]) == sorted(BASE_HW)
    # integrated reads core.flags bit 0 only
    _, lines = run_reader(monkeypatch, capsys, make_lib(flags=6), hw=True)
    assert "HW 0 integrated 0" in lines
    # SYSTEM-only device: j indexes the SYSTEM modules
    _, lines = run_reader(monkeypatch, capsys, make_lib(modules=[0x302]), hw=True)
    assert lines[0] == "MEM 0 loc=system free=1000 size=5000"
    assert "HW 0 mem0.bus_width -1" in lines and "HW 0 mem0.max_bw 7" in lines
    assert not any(ln.startswith("HW 0 mem1") for ln in lines)


_DEV_KEYS = ("name", "model", "driver", "integrated", "uuid")


@pytest.mark.parametrize(
    "kwargs, expect",
    [
        # zeInit result: ignored by MEM, reported by --hw as the one core line, no drv lines
        (
            {"zeInit": lambda f: 0x78000001},
            ["HW-ERR - core zeInit rc=0x78000001", "HW 0 uuid " + UUID_HEX],
        ),
        # zeDriverGet failure: the same one core line
        (
            {"zeDriverGet": lambda n, arr: 0x78000006},
            ["HW-ERR - core zeDriverGet rc=0x78000006"],
        ),
        # no core driver owns a GPU device: api / core_driver per driver, no gpu line
        (
            {"dev_types": {0x500: 2, 0x510: 2}},
            ["HW - drv0.api 1.15", "HW - drv1.api 1.16", "HW - drv0.core_driver 1234567"],
        ),
        # two core drivers own a GPU device: both gpu lines are printed, no driver is chosen
        (
            {"dev_types": {0x500: 1, 0x510: 1}},
            ["HW - drv0.gpu0 " + UUID_HEX, "HW - drv1.gpu0 " + UUID2_HEX,
             "HW - drv0.api 1.15", "HW - drv1.api 1.16"],
        ),
        # one device's properties fail: its own HW-ERR only, the other devices / drivers stay
        (
            {"dev_types": {0x500: 1, 0x510: 1}, "dev_fail": {0x510: 0x78000003}},
            ["HW-ERR - drv1.gpu0 zeDeviceGetProperties rc=0x78000003", "HW - drv0.gpu0 " + UUID_HEX,
             "HW - drv1.api 1.16", "HW - drv1.core_driver 7654321"],
        ),
        # zeDeviceGet fails on one driver: HW-ERR drv<d>.devices, the other driver keeps its lines
        (
            {"devget_rc": {0x401: 0x78000005}},
            ["HW-ERR - drv1.devices zeDeviceGet rc=0x78000005", "HW - drv1.api 1.16",
             "HW - drv0.gpu0 " + UUID_HEX],
        ),
        # bandwidth rc: one HW-ERR per used module, the other HW lines stay
        (
            {"zesMemoryGetBandwidth": lambda h, bw: 0x78000001},
            ["HW-ERR 0 mem0.max_bw zesMemoryGetBandwidth rc=0x78000001",
             "HW-ERR 0 mem1.max_bw zesMemoryGetBandwidth rc=0x78000001",
             "HW 0 mem0.bus_width 192", "HW - drv0.api 1.15"],
        ),
        # Sysman properties rc / exception: HW-ERR for the five device keys, mem keys stay
        (
            {"zesDeviceGetProperties": lambda h, p: 0x78000004},
            ["HW-ERR 0 %s zesDeviceGetProperties rc=0x78000004" % k for k in _DEV_KEYS]
            + ["HW 0 mem0.type 17"],
        ),
        (
            {"zesDeviceGetProperties": _raise(RuntimeError("boom\nx"))},
            ["HW-ERR 0 %s RuntimeError: boom x" % k for k in _DEV_KEYS],
        ),
        # a core-driver call fails: only its own key is lost
        (
            {"zeDriverGetProperties": lambda h, p: 0x78000002},
            ["HW - drv0.api 1.15", "HW-ERR - drv0.core_driver zeDriverGetProperties rc=0x78000002",
             "HW-ERR - drv1.core_driver zeDriverGetProperties rc=0x78000002"],
        ),
    ],
)
def test_hw_err_branches(monkeypatch, capsys, kwargs, expect):
    rc, lines = run_reader(monkeypatch, capsys, make_lib(**kwargs), hw=True)
    assert rc == 0  # HW-ERR never changes the exit code
    assert lines[0] == MEM_LINE  # and never suppresses MEM
    for want in expect:
        assert want in lines
    assert not any("Traceback" in ln for ln in lines)
    assert all(ln.split(" ", 1)[0] in ("MEM", "MEM-ERR", "HW", "HW-ERR") for ln in lines)


def test_hw_err_missing_symbols_and_mem_err_exit(monkeypatch, capsys):
    lib = make_lib()
    for name in HW_ONLY:
        delattr(lib, name)
    rc, lines = run_reader(monkeypatch, capsys, lib, hw=True)
    assert rc == 0 and lines[0] == MEM_LINE
    assert any(ln.startswith("HW-ERR 0 mem0.max_bw AttributeError: ") for ln in lines)
    assert any(ln.startswith("HW-ERR 0 name AttributeError: ") for ln in lines)
    assert any(ln.startswith("HW-ERR - core AttributeError: ") for ln in lines)
    # MEM-ERR still drives the exit code to 1 with --hw, and HW-ERR lines are still printed
    lib = make_lib(modules=[], zesDeviceGetProperties=lambda h, p: 0x78000001)
    rc, lines = run_reader(monkeypatch, capsys, lib, hw=True)
    assert rc == 1 and lines[0] == "MEM-ERR 0 no memory module"
    assert "HW-ERR 0 name zesDeviceGetProperties rc=0x78000001" in lines
    assert "HW - drv0.api 1.15" in lines


def test_hw_struct_layouts():
    g = gpu_free_mem
    # sizes and offsets pinned to the L0 headers (runs/probe-l0-header.txt:716-746, :3032-3065,
    # :2582-2602; ZES_STRING_PROPERTY_SIZE 64 :596, ZE_MAX_DEVICE_NAME 256 :3014)
    assert ctypes.sizeof(g.zes_device_properties_t) == 776
    assert ctypes.sizeof(g.ze_device_properties_t) == 368
    assert ctypes.sizeof(g.ze_driver_properties_t) == 40
    assert ctypes.sizeof(g.zes_mem_bandwidth_t) == 32
    assert g.zes_device_properties_t.core.offset == 16
    assert g.zes_device_properties_t.numSubdevices.offset == 384
    assert g.zes_device_properties_t.modelName.offset == 580
    assert g.zes_device_properties_t.driverVersion.offset == 708
    assert g.ze_device_properties_t.type.offset == 16
    assert g.ze_device_properties_t.flags.offset == 28
    assert g.ze_device_properties_t.name.offset == 112
    assert g.ze_driver_properties_t.driverVersion.offset == 32
    assert g.zes_mem_bandwidth_t.maxBandwidth.offset == 16


def test_reader_query_only_symbols():
    text = Path(gpu_free_mem.__file__).read_text(encoding="utf-8")
    found = set(re.findall(r"\bze[s]?[A-Z]\w+", text))
    assert found, "no Level Zero symbol found"
    assert found <= ALLOWLIST, sorted(found - ALLOWLIST)
    assert "zesMemoryGetBandwidth" in found
    assert not re.search(r"zeContext|zeMem|zeCommand|zeModule|zeEvent|sycl", text, re.IGNORECASE)
    assert len(text.encode("utf-8")) <= 12000
