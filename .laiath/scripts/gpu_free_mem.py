# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GPU-side free-memory reader (plan.md M2, reader half). Stdlib only, Python 3.8, no __file__
use and no sibling import (`python3 gpu_free_mem.py` or `python3 -`, as machine_facts.py embeds it).

Stdout: one line per Sysman device of driver[0] in zesDeviceGet order (sysman/mod.rs order):
    MEM <i> loc=<device|system> free=<bytes> size=<bytes>  |  MEM-ERR <i|-> <reason>
With `--hw` query-only HW / HW-ERR lines follow; keys are listed in plan.md H2 (HW <i> name,
model, driver, integrated, uuid, mem<j>.*; HW - drv<d>.api|core_driver|gpu<k>; HW-ERR). No
traceback is ever printed. Exit 0 when no MEM-ERR line was printed, else 1. Read-only.
"""
import ctypes
import os
import sys

ZES_MEM_LOC_SYSTEM = 0
ZES_MEM_LOC_DEVICE = 1


class zes_mem_state_t(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("health", ctypes.c_uint32),
        ("free", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


class zes_mem_properties_t(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("onSubdevice", ctypes.c_uint8),
        ("subdeviceId", ctypes.c_uint32),
        ("location", ctypes.c_uint32),
        ("physicalSize", ctypes.c_uint64),
        ("busWidth", ctypes.c_int32),
        ("numChannels", ctypes.c_int32),
    ]


class zes_mem_bandwidth_t(ctypes.Structure):  # no stype header
    _fields_ = [
        ("readCounter", ctypes.c_uint64),
        ("writeCounter", ctypes.c_uint64),
        ("maxBandwidth", ctypes.c_uint64),
        ("timestamp", ctypes.c_uint64),
    ]


class ze_device_properties_t(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("vendorId", ctypes.c_uint32),
        ("deviceId", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("subdeviceId", ctypes.c_uint32),
        ("coreClockRate", ctypes.c_uint32),
        ("maxMemAllocSize", ctypes.c_uint64),
        ("maxHardwareContexts", ctypes.c_uint32),
        ("maxCommandQueuePriority", ctypes.c_uint32),
        ("numThreadsPerEU", ctypes.c_uint32),
        ("physicalEUSimdWidth", ctypes.c_uint32),
        ("numEUsPerSubslice", ctypes.c_uint32),
        ("numSubslicesPerSlice", ctypes.c_uint32),
        ("numSlices", ctypes.c_uint32),
        ("timerResolution", ctypes.c_uint64),
        ("timestampValidBits", ctypes.c_uint32),
        ("kernelTimestampValidBits", ctypes.c_uint32),
        ("uuid", ctypes.c_uint8 * 16),
        ("name", ctypes.c_char * 256),
    ]


class zes_device_properties_t(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("core", ze_device_properties_t),
        ("numSubdevices", ctypes.c_uint32),
        ("serialNumber", ctypes.c_char * 64),
        ("boardNumber", ctypes.c_char * 64),
        ("brandName", ctypes.c_char * 64),
        ("modelName", ctypes.c_char * 64),
        ("vendorName", ctypes.c_char * 64),
        ("driverVersion", ctypes.c_char * 64),
    ]


class ze_driver_properties_t(ctypes.Structure):
    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("uuid", ctypes.c_uint8 * 16),
        ("driverVersion", ctypes.c_uint32),
    ]


class _Rc(Exception):
    """A Level Zero call returned a non-zero result code."""

    def __init__(self, fn, rc):
        Exception.__init__(self, "%s rc=0x%x" % (fn, rc))
        self.fn = fn
        self.rc = rc


class _Note(Exception):
    """A HW read failed with a ready-made reason."""


def _used(modules):
    """(loc, modules) the reader reports: the DEVICE modules, else the SYSTEM ones."""
    dev = [m for m in modules if m[0] == ZES_MEM_LOC_DEVICE]
    if dev:
        return "device", dev
    return "system", [m for m in modules if m[0] == ZES_MEM_LOC_SYSTEM]


def device_line(i, modules):
    """One output line for Sysman device i; modules = [(location, free, size, ...), ...]."""
    loc, used = _used(modules)
    if not used:
        return "MEM-ERR %d no memory module" % i
    free = sum(m[1] for m in used)
    size = sum(m[2] for m in used)
    if size == 0:
        return "MEM-ERR %d size 0" % i
    return "MEM %d loc=%s free=%d size=%d" % (i, loc, free, size)


def _load_loader():
    os.environ["ZES_ENABLE_SYSMAN"] = "1"
    if os.name == "nt":
        return ctypes.CDLL("ze_loader.dll")
    return ctypes.CDLL("libze_loader.so.1")


def _call(lib, name, *args):
    rc = getattr(lib, name)(*args)
    if rc != 0:
        raise _Rc(name, rc)


def _handles(lib, name, parent):
    """count-then-array for zesDriverGet (parent None) / zesDeviceGet / zesDeviceEnumMemoryModules."""
    n = ctypes.c_uint32(0)
    head = () if parent is None else (parent,)
    _call(lib, name, *(head + (ctypes.byref(n), None)))
    if n.value == 0:
        return []
    arr = (ctypes.c_void_p * n.value)()
    _call(lib, name, *(head + (ctypes.byref(n), arr)))
    return list(arr)[: n.value]


def _read_modules(lib, dev):
    mods = []
    for mem in _handles(lib, "zesDeviceEnumMemoryModules", dev):
        props = zes_mem_properties_t()
        _call(lib, "zesMemoryGetProperties", ctypes.c_void_p(mem), ctypes.byref(props))
        state = zes_mem_state_t()
        _call(lib, "zesMemoryGetState", ctypes.c_void_p(mem), ctypes.byref(state))
        mods.append((int(props.location), int(state.free), int(state.size), mem,
                     int(props.type), int(props.busWidth), int(props.numChannels)))
    return mods


def _prepare(lib, p="zes"):
    """Declare handle-typed prototypes so 64-bit pointers are not truncated."""
    vp, pu32 = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
    protos = {
        p + "DriverGet": [pu32, vp],
        p + "DeviceGet": [vp, pu32, vp],
        "zesDeviceEnumMemoryModules": [vp, pu32, vp],
        "zesMemoryGetProperties": [vp, vp],
        "zesMemoryGetState": [vp, vp],
    }
    for name, argtypes in protos.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_uint32


def _prepare_hw(lib):
    """--hw prototypes; a missing symbol fails (HW-ERR) at its call."""
    vp, pu32 = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)
    protos = {
        "zeDriverGet": [pu32, vp],
        "zeDeviceGet": [vp, pu32, vp],
        "zeDriverGetApiVersion": [vp, pu32],
        "zeDriverGetProperties": [vp, vp],
        "zeDeviceGetProperties": [vp, vp],
        "zesDeviceGetProperties": [vp, vp],
        "zesMemoryGetBandwidth": [vp, vp],
    }
    for name, argtypes in protos.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = ctypes.c_uint32


def _emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _why(e):
    if isinstance(e, (_Rc, _Note)):
        return str(e)
    return "%s: %s" % (type(e).__name__, " ".join(str(e).split()))


def _text(raw):
    return " ".join(raw.decode("utf-8", "replace").split())


def _try(i, key, fn):
    try:
        _emit("HW %s %s %s" % (i, key, fn()))
    except Exception as e:
        _emit("HW-ERR %s %s %s" % (i, key, _why(e)))


def _bandwidth(lib, mem):
    bw = zes_mem_bandwidth_t()
    _call(lib, "zesMemoryGetBandwidth", ctypes.c_void_p(mem), ctypes.byref(bw))
    return bw.maxBandwidth


def _hw_device(lib, i, dev, mods):
    keys = ("name", "model", "driver", "integrated", "uuid")
    try:
        p = zes_device_properties_t()
        p.stype = 1  # outer stype only, as unitrace
        _call(lib, "zesDeviceGetProperties", ctypes.c_void_p(dev), ctypes.byref(p))
        vals = (_text(p.core.name), _text(p.modelName), _text(p.driverVersion), p.core.flags & 1,
                bytes(p.core.uuid).hex())
        for k, v in zip(keys, vals):
            _emit("HW %d %s %s" % (i, k, v))
    except Exception as e:
        for k in keys:
            _emit("HW-ERR %d %s %s" % (i, k, _why(e)))
    for j, m in enumerate(_used(mods)[1]):
        for k, v in (("type", m[4]), ("bus_width", m[5]), ("channels", m[6])):
            _emit("HW %d mem%d.%s %d" % (i, j, k, v))
        _try(i, "mem%d.max_bw" % j, lambda m=m: _bandwidth(lib, m[3]))


def _api(lib, drv):
    v = ctypes.c_uint32(0)
    _call(lib, "zeDriverGetApiVersion", drv, ctypes.byref(v))
    return "%d.%d" % (v.value >> 16, v.value & 0xFFFF)


def _driver_version(lib, drv):
    dp = ze_driver_properties_t()
    dp.stype = 1
    _call(lib, "zeDriverGetProperties", drv, ctypes.byref(dp))
    return dp.driverVersion


def _core_walk(lib, zerc):
    """Raw core driver data (no driver is chosen): api, core_driver and GPU uuids per driver."""
    try:
        if zerc is None:
            raise _Note("zeInit not exported")
        if zerc != 0:
            raise _Rc("zeInit", zerc)
        drivers = _handles(lib, "zeDriverGet", None)
    except Exception as e:
        _emit("HW-ERR - core %s" % _why(e))
        return
    for d, drv in enumerate(drivers):
        h = ctypes.c_void_p(drv)
        _try("-", "drv%d.api" % d, lambda h=h: _api(lib, h))
        _try("-", "drv%d.core_driver" % d, lambda h=h: _driver_version(lib, h))
        try:
            devs = _handles(lib, "zeDeviceGet", h)
        except Exception as e:
            _emit("HW-ERR - drv%d.devices %s" % (d, _why(e)))
            continue
        for k, dev in enumerate(devs):
            try:
                p = ze_device_properties_t()
                p.stype = 3
                _call(lib, "zeDeviceGetProperties", ctypes.c_void_p(dev), ctypes.byref(p))
                if p.type == 1:
                    _emit("HW - drv%d.gpu%d %s" % (d, k, bytes(p.uuid).hex()))
            except Exception as e:
                _emit("HW-ERR - drv%d.gpu%d %s" % (d, k, _why(e)))


def _hw_phase(lib, walk, zerc):
    try:
        _prepare_hw(lib)
        for i, dev, mods in walk:
            _hw_device(lib, i, dev, mods)
        _core_walk(lib, zerc)
    except Exception as e:  # HW never becomes a MEM-ERR or a traceback
        _emit("HW-ERR - hw %s" % _why(e))


def main():
    hw = "--hw" in sys.argv[1:]
    errs = 0
    walk = []
    zerc = None
    try:
        lib = _load_loader()
        zeinit = getattr(lib, "zeInit", None)
        if zeinit is not None:
            zeinit.argtypes = [ctypes.c_uint32]
            zeinit.restype = ctypes.c_uint32
            zerc = zeinit(0)  # MEM ignores it (mirror of sysman/mod.rs)
        zesinit = getattr(lib, "zesInit", None)
        p = "ze" if zesinit is None else "zes"  # ze: pre-1.5 loader, ZES_ENABLE_SYSMAN=1 core handles
        if zesinit is None and (zerc != 0 or not hasattr(lib, "zeDeviceGet")):
            _emit("MEM-ERR - zesInit not exported")
            return 1
        rc = 0 if zesinit is None else zesinit(0) & 0xFFFFFFFF  # restype c_int
        if rc != 0:
            _emit("MEM-ERR - zesInit rc=0x%x" % rc)
            return 1
        _prepare(lib, p)
        drivers = _handles(lib, p + "DriverGet", None)
        devices = _handles(lib, p + "DeviceGet", ctypes.c_void_p(drivers[0])) if drivers else []
        if not devices:
            _emit("MEM-ERR - no Sysman device")
            return 1
        for i, dev in enumerate(devices):
            mods = []
            try:
                mods = _read_modules(lib, dev)
                line = device_line(i, mods)
            except _Rc as e:
                line = "MEM-ERR %d %s rc=0x%x" % (i, e.fn, e.rc)
            if line.startswith("MEM-ERR"):
                errs += 1
            _emit(line)
            walk.append((i, dev, mods))
        if hw:
            _hw_phase(lib, walk, zerc)
    except Exception as e:  # never a traceback (RT-12)
        msg = " ".join(str(e).split())
        _emit("MEM-ERR - %s: %s" % (type(e).__name__, msg))
        return 1
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
