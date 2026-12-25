# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Harness monitor liveness readers: liveness.json (K8), machine-liveness.json (K8/K10), header lines (K9)."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
import collect  # noqa: E402
import make_fixture as mf  # noqa: E402

NOW = 1_800_000_000.0
STATES = ("progressing", "quiet-progressing", "suspect", "stuck", "target-down")
INDEX = Path(__file__).resolve().parents[1] / "scripts" / "static" / "index.html"


def _ctx(td, art=None):
    layout = {"artifacts": str(art)} if art is not None else {}
    return SimpleNamespace(task_dir=td, now=NOW, mode="dump", layout=layout, warnings=[])


def _hdr(ctx):
    h = collect.default_header()
    collect._liveness_header(ctx, h)
    return h


def _target(state="progressing", case="V01", age=20, **kw):
    d = dict(last_sample=mf._iso(NOW - age), state=state, case=case, cpu_delta_s=1.5, gpu_delta=7,
             gpu_device_busy=True, out_delta_b=120, series=None)
    d.update(kw)
    return d


def _live(td, targets):
    mf._wjson(td / "liveness.json", {"schema": "laiath.liveness/v1", "updated": mf._iso(NOW - 5),
                                     "targets": targets, "cleanup_pending": []})


def _mach(path, machines, interval_s=30.0):
    d = {"schema": "laiath.machine-liveness/v1", "updated": mf._iso(NOW - 5), "writer_pid": 1, "machines": machines}
    if interval_s is not None:
        d["interval_s"] = interval_s
    mf._wjson(path, d)


def _m(age=10, **kw):
    d = dict(last_sample=mf._iso(NOW - age), reachable=True, target="local", uptime_s=1000.0, cpu_busy_pct=3.0,
             cpu_state="idle", load1=0.1, gpus=[{"id": "gt0", "busy_pct": 97.0, "state": "busy"}], gpu_reason="")
    d.update(kw)
    return d


def test_liveness_five_states(tmp_path):
    assert collect.liveness_state(tmp_path) is None  # missing
    assert _hdr(_ctx(tmp_path))["liveness"] is None
    _live(tmp_path, {f"t{i}": _target(state=s, case=f"V0{i}") for i, s in enumerate(STATES)})
    rows = _hdr(_ctx(tmp_path))["liveness"]
    assert [r["state"] for r in rows] == list(STATES)
    r = rows[0]
    assert r["target"] == "t0" and r["case"] == "V00" and r["age_s"] == 20
    assert (r["cpu_delta_s"], r["gpu_delta"], r["out_delta_b"]) == (1.5, 7, 120)
    # an unknown state is dropped, the other target stays
    _live(tmp_path, {"local": _target(state="bogus"), "gpu": _target(state="stuck")})
    assert list(collect.liveness_state(tmp_path)["targets"]) == ["gpu"]
    assert [r["target"] for r in _hdr(_ctx(tmp_path))["liveness"]] == ["gpu"]
    # corrupt / wrong schema -> None
    (tmp_path / "liveness.json").write_text('{"schema": "laiath.liveness/v1", "targ', encoding="utf-8")
    assert collect.liveness_state(tmp_path) is None
    mf._wjson(tmp_path / "liveness.json", {"schema": "other/v9", "targets": {"local": _target()}})
    assert collect.liveness_state(tmp_path) is None
    assert collect.liveness_state(None) is None


def test_liveness_between_cases(tmp_path):
    _live(tmp_path, {"gpu": _target(state="quiet-progressing", case=None, age=45)})
    r = _hdr(_ctx(tmp_path))["liveness"][0]
    assert r["case"] is None and r["state"] == "quiet-progressing" and r["age_s"] == 45
    assert (r["cpu_delta_s"], r["gpu_delta"], r["out_delta_b"]) == (1.5, 7, 120)  # last values kept


def test_machine_idle_busy_no_case(tmp_path):
    art = tmp_path / "art"
    _mach(art / "machine-liveness.json", {
        "local": _m(age=12, cpu_state="busy", cpu_busy_pct=88.0, gpus=[], gpu_reason="no-gpu"),
        "gpu": _m(age=15)})
    h = _hdr(_ctx(tmp_path, art))  # no liveness.json: no case running
    assert h["liveness"] is None
    ms = {m["machine"]: m for m in h["machines"]}
    assert ms["gpu"]["cpu_state"] == "idle" and ms["gpu"]["cpu_busy_pct"] == 3.0
    assert ms["gpu"]["gpus"] == [{"id": "gt0", "state": "busy", "busy_pct": 97.0, "name": None, "kind": None,
                                  "card": None, "pci": None, "dut": False}]
    assert ms["gpu"]["npus"] == [] and ms["gpu"]["dut"] is None and ms["gpu"]["os"] is None
    assert ms["gpu"]["age_s"] == 15 and ms["gpu"]["stale"] is False
    assert ms["local"]["cpu_state"] == "busy" and ms["local"]["gpus"] == [] and ms["local"]["gpu_reason"] == "no-gpu"
    assert ms["local"]["age_s"] == 12
    # fallback path <laiath>/.laiath/.machine-liveness.json, ctx without layout
    repo = tmp_path / "repo"
    _mach(repo / ".laiath" / ".machine-liveness.json", {"gpu": _m(age=5)})
    ctx = SimpleNamespace(task_dir=None, now=NOW, args=SimpleNamespace(laiath=str(repo)), warnings=[])
    assert [m["machine"] for m in _hdr(ctx)["machines"]] == ["gpu"]
    assert collect.machine_state(SimpleNamespace(task_dir=None, now=NOW)) is None


def test_machine_dut_npu_os(tmp_path):
    """t82: the device under test, the NPU rows and the sampled OS reach the header (Windows host via WSL, B70 card)."""
    art = tmp_path / "art"
    ptl = _m(gpus=[{"id": "luid_0x00000000_0x0000AF0A_phys_0", "busy_pct": 2.0, "state": "idle",
                    "name": "Intel(R) Arc(TM) B390 GPU", "kind": "gpu", "dut": True}],
             npus=[{"id": "luid_0x00000000_0x0000B468_phys_0", "busy_pct": 0.0, "state": "idle", "kind": "npu"}],
             os="windows", via="wsl-interop", dut={"id": "luid_0x00000000_0x0000AF0A_phys_0",
                                                     "name": "Intel(R) Arc(TM) B390 GPU", "basis": "only GPU adapter"})
    b70 = _m(gpus=[{"id": "card0/device/tile0/gt0", "busy_pct": 1.0, "state": "idle", "card": "card0",
                    "pci": "0000:04:00.0", "dut": False},
                   {"id": "card2/device/tile0/gt0", "busy_pct": 99.0, "state": "busy", "card": "card2",
                    "pci": "0000:87:00.0", "dut": True}],
             os="linux", dut={"card": "card2", "pci": "0000:87:00.0", "basis": "ONEAPI_DEVICE_SELECTOR=level_zero:1"})
    _mach(art / "machine-liveness.json", {"ptl": ptl, "b70": b70,
                                           "b70h": _m(os="linux", dut=None, dut_reason="3 Intel GPUs visible")})
    ms = {m["machine"]: m for m in _hdr(_ctx(tmp_path, art))["machines"]}
    assert ms["ptl"]["os"] == "windows" and ms["ptl"]["via"] == "wsl-interop"
    assert [g["kind"] for g in ms["ptl"]["gpus"]] == ["gpu"] and ms["ptl"]["gpus"][0]["dut"] is True
    assert [n["id"] for n in ms["ptl"]["npus"]] == ["luid_0x00000000_0x0000B468_phys_0"]
    assert ms["ptl"]["dut"]["name"] == "Intel(R) Arc(TM) B390 GPU"
    assert [g["dut"] for g in ms["b70"]["gpus"]] == [False, True] and ms["b70"]["dut"]["card"] == "card2"
    assert ms["b70h"]["dut"] is None and ms["b70h"]["dut_reason"] == "3 Intel GPUs visible"
    src = INDEX.read_text(encoding="utf-8")
    for needle in ("[DUT]", "NPU ", "host via WSL", "DUT unknown ("):
        assert needle in src, needle


def test_machine_harness_host(tmp_path):
    """C-HHOST: harness_host is True / False / None per row from the machines' boot_id; unknown is never False."""
    def rows(machines, sub):
        art = tmp_path / sub
        _mach(art / "machine-liveness.json", machines)
        return {m["machine"]: m for m in _hdr(_ctx(tmp_path, art))["machines"]}

    # local only
    ms = rows({"local": _m(boot_id="b1")}, "a")
    assert ms["local"]["harness_host"] is True and ms["local"]["harness_host_reason"] == "machine-watch runs here"
    # gpu boot_id equal -> True
    ms = rows({"local": _m(boot_id="b1"), "gpu": _m(boot_id="b1")}, "b")
    assert ms["gpu"]["harness_host"] is True and ms["local"]["harness_host"] is True
    # differ -> False
    ms = rows({"local": _m(boot_id="b1"), "gpu": _m(boot_id="b2")}, "c")
    assert ms["gpu"]["harness_host"] is False and ms["local"]["harness_host"] is True
    # gpu boot_id None -> None, reason names gpu
    ms = rows({"local": _m(boot_id="b1"), "gpu": _m(boot_id=None)}, "d")
    assert ms["gpu"]["harness_host"] is None and ms["gpu"]["harness_host_reason"] == "boot_id unreadable on gpu"
    # local boot_id None -> None, reason names local
    ms = rows({"local": _m(boot_id=None), "gpu": _m(boot_id="b1")}, "e")
    assert ms["gpu"]["harness_host"] is None and ms["gpu"]["harness_host_reason"] == "boot_id unreadable on local"
    # RT-6a: an entry without a boot_id key (older writer) -> None, never False, no error
    ms = rows({"local": _m(boot_id="b1"), "gpu": _m()}, "f")
    assert "boot_id" not in _m() and ms["gpu"]["harness_host"] is None
    assert ms["gpu"]["harness_host_reason"] == "boot_id unreadable on gpu"
    # no local row -> None
    ms = rows({"gpu": _m(boot_id="b1")}, "g")
    assert ms["gpu"]["harness_host"] is None


def test_machine_stale(tmp_path):
    p = tmp_path / "m.json"
    _mach(p, {"a": _m(age=60), "b": _m(age=100)}, interval_s=30.0)  # limit 90 s
    r = collect.read_machine_liveness(p, NOW)
    assert r["machines"]["a"]["stale"] is False and r["machines"]["b"]["stale"] is True
    assert r["stale"] is False  # file stale only when every machine is
    _mach(p, {"a": _m(age=91)}, interval_s=30.0)
    assert collect.read_machine_liveness(p, NOW)["stale"] is True
    _mach(p, {"a": _m(age=89)}, interval_s=30.0)
    assert collect.read_machine_liveness(p, NOW)["machines"]["a"]["stale"] is False
    _mach(p, {"a": _m(age=61)}, interval_s=10.0)  # 3 x 10 = 30 s
    assert collect.read_machine_liveness(p, NOW)["machines"]["a"]["stale"] is True
    _mach(p, {"a": _m(age=80), "b": _m(age=95)}, interval_s=None)  # no interval_s -> 90 s
    r = collect.read_machine_liveness(p, NOW)
    assert r["machines"]["a"]["stale"] is False and r["machines"]["b"]["stale"] is True
    assert r["interval_s"] is None
    # corrupt / missing / wrong schema -> None
    assert collect.read_machine_liveness(tmp_path / "nope.json", NOW) is None
    p.write_text('{"schema": "laiath.machine-li', encoding="utf-8")
    assert collect.read_machine_liveness(p, NOW) is None
    mf._wjson(p, {"schema": "x", "machines": {}})
    assert collect.read_machine_liveness(p, NOW) is None


def test_header_fields_in_html():
    src = INDEX.read_text(encoding="utf-8")
    m = re.search(r"var HEADER_FIELDS=\[([^\]]*)\]", src)
    assert m, "HEADER_FIELDS not found"
    fields = re.findall(r"'([^']+)'", m.group(1))
    assert "liveness" in fields and "machines" in fields
    h = collect.default_header()
    assert h["liveness"] is None and h["machines"] is None
