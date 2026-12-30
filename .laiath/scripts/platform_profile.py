#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Measure the local GPU platform once and store a reusable, fingerprinted profile at
.laiath/platforms/<platform_id>.json (local, gitignored). Windows and linux; every probe command runs through an
ExecTarget (exec_target.py: local by default, or --exec-target remote:<ssh alias>; --os linux picks the posix
target). Any other os exits 2 `unsupported-os-op`.

  measure --id ID [--kind iGFX|dGFX] [--lock-clock] [--lock-mhz N] [--runs N] [--device N]
          [--input-dir DIR] [--sysman PATH] [--platforms-dir DIR] [--exec-target SPEC] [--os windows|linux]
          [--card N] [--aot-device NAME] [--watchdog-s N] [--raw-dir DIR]   (linux options)
  show ID | check-fingerprint ID [--input-dir DIR] [--card N] | confirm ID [--input-dir DIR] [--card N]
  (confirm writes confirmed_by = the user name; in a headless run (LAIATH_HEADLESS_GOAL=1) headless-auto; it
   refuses an untrusted / fingerprint-changed profile)

Exit: 0 ok; 1 untrusted / fingerprint mismatch / confirm refused; 2 environment error;
3 probe output parse failure. --input-dir replays recorded probe output (no exes, no lock,
no sampler): bw_probe.txt, xmx_probe_runs.txt, checker_log.txt, smbios.json (memory, driver, device), and when
present xmx_formats.txt / probe_override.json (a probe-override measure).

Probe overrides (linux): a device whose default probes do not reach its peaks (e.g. a part that needs paired DPAS,
or whose copy probe is not its read ceiling) is listed in the internal overlay
.laiath/scripts/platform_probe_overrides.json (or --probe-overrides FILE): {"overrides": [{"id",
"pci_device_ids", "lock_mhz", "build_flags", "bw": {"src", "args"}, "xmx": {"src", "args", "case"},
"formats": {name: [args...]}, "int8_peak_x"}]}. When the fingerprint pci id matches, those probes are staged, built
and run instead (their best `RESULT` line is the run value), each extra format (int8, fp8, fp4, xve_fp16, ...) is
measured once after the XMX runs (xmx.formats_tflops; int8 also as xmx.int8_sustained_tflops), the default lock is
lock_mhz clamped to RP0, and int8_peak_x (int8 / bf16 when no int8 is measured) is recorded for roofline_basis.py.
Absent overlay (open-source tree): the default probes, unchanged.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import posixpath
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exec_target  # noqa: E402
import laiath_tmp  # noqa: E402
import oneapi_env  # noqa: E402
import platform_measure  # noqa: E402
import platform_linux  # noqa: E402
import task_types  # noqa: E402
from platform_linux import EnvError  # noqa: E402,F401  (defined there; same name, same exit-2 mapping)

N_RUNS = 5
SPREAD_MAX = 0.05
SUSTAINED_LAST = 3
SAMPLER_WARMUP_S = 3
LOCK_MHZ = 2100
TOOLS_REL = "skills/optimization/kernel_optimizer/tools"
CARD_HELP = "linux: drm card N (needed when several cards have freq0)"
HEADLESS_CONFIRMER = "headless-auto"

SCHEMA_ID = "laiath.platform-profile/v1"
OVERRIDES_REL = ".laiath/scripts/platform_probe_overrides.json"  # optional local overlay file
REPO = Path(__file__).resolve().parents[2]
DEFAULT_PLATFORMS_DIR = REPO / ".laiath" / "platforms"


class ProbeParseError(Exception):
    pass


# ---------- pure parsers ----------

def _floats(key: str, text: str) -> list[float]:
    return [float(x) for x in re.findall(r"^\s*%s=([0-9.]+)\s*$" % re.escape(key), text, re.M)]


def parse_bw(text: str) -> dict:
    """One value per run found in text: {'sustained': [...], 'min': [...]}."""
    return {"sustained": _floats("BW_PROBE_SUSTAINED_GBPS", text), "min": _floats("BW_PROBE_MIN_GBPS", text)}


def parse_xmx(text: str) -> list[float]:
    return _floats("XMX_PROBE_TFLOPS", text)


_RESULT = re.compile(r"^RESULT\s+(\S+).*?([0-9]+(?:\.[0-9]+)?)\s+(?:TFLOPS|TOPS|GB/s)\s*$", re.M)


def parse_result_max(text: str, case=None):
    """Best value of the `RESULT <name> ... <v> TFLOPS|GB/s` lines (override probes), only `case` when given; None if none."""
    vals = [float(v) for n, v in _RESULT.findall(text or "") if case is None or n == case]
    return max(vals) if vals else None


def load_probe_overrides(path=None) -> tuple:
    """-> (overrides list, source path or None). Default: the internal overlay; absent -> ([], None)."""
    p = Path(path) if path else REPO / "embargo" / OVERRIDES_REL
    if not p.is_file():
        if path:
            raise EnvError("probe overrides file not found: %s" % p)
        return [], None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        ovs = list(data["overrides"])
        for o in ovs:
            o["pci_device_ids"] = [str(x).lower().replace("0x", "") for x in o["pci_device_ids"]]
            for k in ("bw", "xmx"):
                if not o[k].get("src", "").endswith(".cpp"):
                    raise ValueError("%s.src must be a .cpp under the kernel_optimizer tools" % k)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise EnvError("probe overrides unreadable: %s: %s" % (p, e))
    return ovs, p


def probe_override_for(pci_id, overrides):
    """The override whose pci_device_ids holds the device part of `pci_id` ("8086:xxxx"), else None."""
    if not pci_id:
        return None
    dev = str(pci_id).lower().split(":")[-1].replace("0x", "").strip()
    return next((o for o in overrides if dev in o["pci_device_ids"]), None)


def parse_samples(text: str) -> dict:
    mhz = [int(m.group(2)) for m in re.finditer(r"^SAMPLE\s+(\d+)\s+(\d+)\s*$", text, re.M)]
    res = re.findall(r"^(CHECKER_PASS|CHECKER_FAIL)\b.*$", text, re.M)
    out = {"samples": len(mhz), "checker_result": res[-1] if res else None}
    if mhz:
        out.update(min_mhz=min(mhz), median_mhz=statistics.median(mhz), max_mhz=max(mhz))
    return out


def parse_range(text: str):
    m = re.search(r"FrequencyRange\[(\d+)\]\s*,\s*\[(\d+)\]", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def spread(vals) -> float:
    med = statistics.median(vals)
    return (max(vals) - min(vals)) / med if med else float("inf")


def evaluate_trust(bw_runs, xmx_runs):
    """-> (trusted, reasons). First run and live clock never gate."""
    reasons = []
    if len(bw_runs) < N_RUNS or len(xmx_runs) < N_RUNS:
        reasons.append("needs N=%d runs per probe, got bw=%d xmx=%d" % (N_RUNS, len(bw_runs), len(xmx_runs)))
    if not bw_runs:
        reasons.append("no bandwidth runs")
    elif spread(bw_runs) > SPREAD_MAX:
        reasons.append("bandwidth spread %.3f > %.2f over %d runs" % (spread(bw_runs), SPREAD_MAX, len(bw_runs)))
    if len(xmx_runs) < SUSTAINED_LAST:
        reasons.append("xmx needs >= %d runs, got %d" % (SUSTAINED_LAST, len(xmx_runs)))
    else:
        last = xmx_runs[-SUSTAINED_LAST:]
        if spread(last) > SPREAD_MAX:
            reasons.append("xmx last-%d spread %.3f > %.2f" % (SUSTAINED_LAST, spread(last), SPREAD_MAX))
    return (not reasons), reasons


def fingerprint(entry: dict, smbios: dict, driver) -> dict:
    mem = smbios.get("memory") or []

    def uniq(k):
        return sorted({m.get(k) for m in mem if m.get(k) is not None})

    fp = {
        "device_name": entry.get("name"),
        "eu_count": entry.get("eu_count"),
        "memory": {"count": len(mem), "data_width": uniq("DataWidth"), "speed": uniq("Speed"),
                   "type": uniq("SMBIOSMemoryType")},
        "driver": driver,
    }
    for k in ("mem_total_gib", "pci_id", "kernel_driver", "mem_type", "mem_speed"):  # linux keys, only when present
        if smbios.get(k) is not None:
            fp[k] = smbios[k]
    return fp


def fingerprint_sha(fp: dict) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()


# ---------- clock lock ----------

class ClockLock:
    """Reads the range, locks, and ALWAYS restores it on exit, recording the readback."""

    def __init__(self, min_mhz, max_mhz, read_range, set_range):
        self.min_mhz, self.max_mhz = min_mhz, max_mhz
        self._read, self._set = read_range, set_range
        self.original_range = self.restored_range = None
        self.restore_ok = False

    def __enter__(self):
        self.original_range = self._read()
        if self.original_range is None:
            raise EnvError("could not read the current frequency range")
        try:
            self._set(self.min_mhz, self.max_mhz)
        except BaseException:
            self.__exit__(None, None, None)  # a partly applied lock must not be left behind
            raise
        return self

    def __exit__(self, *exc):
        if self.original_range is not None:
            try:
                self._set(*self.original_range)
            except Exception as e:  # restore must not mask the original error
                print("platform_profile: restore error: %s" % e, file=sys.stderr)
            try:
                self.restored_range = self._read()
            except Exception:
                self.restored_range = None
            self.restore_ok = self.restored_range == tuple(self.original_range)
            if not self.restore_ok:
                print("RESTORE_FAILED %s" % (self.original_range,), file=sys.stderr)
        return False


def _is_admin() -> bool:
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class _Res:
    def __init__(self, t):
        self.returncode, self.stdout, self.stderr = t


def _ps(tgt, *args, timeout=120):
    return _Res(tgt.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", *args], timeout=timeout))


def _sysman_exe(opt, tgt):
    p = opt or os.environ.get("SYSMAN_TOOL") or str(REPO / TOOLS_REL / "DGTuner-Release-1056" / "SysmanToolCmd.exe")
    if not tgt.exists(p):
        raise EnvError("SysmanToolCmd.exe not found: %s (use --sysman or SYSMAN_TOOL)" % p)
    return p


def make_sysman_reader(sysman: str, tgt):
    """Read the frequency range via a temp ps1 (select 0, get_frequency_range); elevated when needed."""
    def read_range():
        with tempfile.TemporaryDirectory(dir=str(laiath_tmp.run_root())) as td:
            out = tgt.tmp("range.txt")
            ps1_local = Path(td) / "read_range.ps1"
            ps1 = tgt.tmp("read_range.ps1")
            ps1_local.write_text(
                "$psi = New-Object System.Diagnostics.ProcessStartInfo\n"
                "$psi.FileName = '%s'\n$psi.RedirectStandardInput = $true\n$psi.RedirectStandardOutput = $true\n"
                "$psi.UseShellExecute = $false\n$p = [System.Diagnostics.Process]::Start($psi)\n"
                "Start-Sleep -Milliseconds 800\n"
                "foreach ($c in @('select 0','get_frequency_range','exit')) { $p.StandardInput.WriteLine($c); Start-Sleep -Milliseconds 700 }\n"
                "$p.StandardInput.Close()\n$o = $p.StandardOutput.ReadToEnd()\n$p.WaitForExit(5000) | Out-Null\n"
                "Set-Content -Path '%s' -Value $o\n" % (sysman, out))
            tgt.put(str(ps1_local), ps1)
            if not tgt.is_local or _is_admin():
                _ps(tgt, "-File", str(ps1), timeout=60)
            else:
                _ps(tgt, "-Command", "Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden "
                    "-ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','%s'" % ps1, timeout=90)
            return parse_range(tgt.read_text(out))
    return read_range


def make_lock_setter(tools: Path, tgt):
    def set_range(lo, hi):
        r = _ps(tgt, "-File", str(tools / "lock_freq.ps1"), "-MinMHz", str(lo), "-MaxMHz", str(hi), timeout=90)
        m = re.search(r"LOCK_OK\s+(\d+)\s+(\d+)", r.stdout)
        if r.returncode != 0 or not m:
            raise EnvError("lock_freq.ps1 failed (rc=%s): %s" % (r.returncode, (r.stdout + r.stderr).strip()[-300:]))
        print("lock: LOCK_OK %s %s" % m.groups())
    return set_range


# ---------- device / smbios ----------

def find_sycl_ls() -> str:
    """sycl-ls on PATH, else $SYCL_LS, else the standard oneAPI install dirs (no setvars.bat needed)."""
    import shutil
    env = os.environ.get("SYCL_LS")
    if env:
        return env
    found = shutil.which("sycl-ls")
    if found:
        return found
    roots = [os.environ.get("ONEAPI_ROOT"), r"C:\Program Files (x86)\Intel\oneAPI"]
    for root in filter(None, roots):
        for sub in ("compiler/latest/bin", "2026.1/bin", "compiler/2026.1/bin"):
            p = Path(root) / sub / "sycl-ls.exe"
            if p.is_file():
                return str(p)
    return "sycl-ls"


def parse_clpeak_cu(text: str, name):
    """Compute units of the clpeak `Device:` block whose name matches `name` (None if absent)."""
    cur = None
    for line in text.splitlines():
        m = re.match(r"^\s*Device:\s*(.*?)\s*$", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"^\s*Compute units\s*:\s*(\d+)\s*$", line)
        if m and cur is not None and name is not None and cur == name and int(m.group(1)) > 0:
            return int(m.group(1))
    return None


def _clpeak_eu_count(name, tgt):
    """sycl-ls --verbose prints eu_count only as an aspect (no value) on oneAPI 2025.3/2026.1; clpeak reports it."""
    exe = REPO / TOOLS_REL / "clpeak.exe"
    if not tgt.exists(str(exe)):
        return None
    try:
        out = tgt.run([str(exe), "--kernel-latency"], cwd=str(exe.parent), timeout=120)[1]
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_clpeak_cu(out, name)


def query_device(a, tgt, os_name=None):
    """-> (entry incl name, smbios dict, driver). Replay reads smbios.json."""
    if a.input_dir:
        sm = json.loads((Path(a.input_dir) / "smbios.json").read_text(encoding="utf-8"))
        dev = sm.get("device", {})
        entry = {"name": dev.get("name"), "eu_count": dev.get("eu_count")}
        return entry, sm, sm.get("driver")
    if os_name == "linux":
        freq0 = platform_linux.find_freq_dir(tgt, getattr(a, "card", None))
        m = re.search(r"/card(\d+)/", freq0)
        return platform_linux.query_device_linux(a, tgt, int(m.group(1)))
    try:
        rc, out, err = tgt.run([find_sycl_ls() if tgt.is_local else "sycl-ls", "--verbose"], timeout=60)
        text = oneapi_env.check_sycl_ls(rc, out, err)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EnvError("sycl-ls unavailable: %s (put it on PATH, or set SYCL_LS=<full path to sycl-ls.exe>)" % e)
    except oneapi_env.SyclLsError as e:
        raise EnvError(str(e))
    devs = platform_measure.split_devices(text)
    gpus = [d for d in devs if d.get("type", "").lower() == "gpu"]
    if a.device >= len(gpus):
        raise EnvError(platform_measure.no_gpu_message(a.device, devs, platform_measure.local_env(tgt)))
    dev = gpus[a.device]
    entry = platform_measure.build_entry(dev, a.id or "x", getattr(a, "kind", "iGFX"))
    entry["name"] = dev.get("name")
    if entry.get("eu_count") is None:
        eu = _clpeak_eu_count(entry["name"], tgt)
        if eu is not None:
            entry["eu_count"] = eu
    driver = dev.get("driver version")
    mem = []
    try:
        r = _ps(tgt, "-Command", "Get-CimInstance Win32_PhysicalMemory | Select-Object DataWidth,Speed,SMBIOSMemoryType,Capacity "
                "| ConvertTo-Json -Compress")
        j = json.loads(r.stdout) if r.stdout.strip() else []
        mem = j if isinstance(j, list) else [j]
        if not driver:
            r = _ps(tgt, "-Command", "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like 'Intel*' } "
                    "| Select-Object -First 1 -ExpandProperty DriverVersion")
            driver = r.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        raise EnvError("SMBIOS/driver query failed: %s" % e)
    return entry, {"memory": mem}, driver


# ---------- linux probe staging and build ----------

STAGE_FILES = ("lock_freq.sh", "bw_probe/bw_probe.cpp", "bw_probe/build.sh", "xmx_probe/xmx_probe.cpp", "xmx_probe/build.sh")


def stage_tools(tgt, scratch, files=None) -> str:
    """Push exactly `files` (default STAGE_FILES) from REPO/TOOLS_REL into <scratch> on the target (posix paths)."""
    files = STAGE_FILES if files is None else files
    scratch = str(scratch).replace("\\", "/").rstrip("/")
    src_root = "%s/%s" % (REPO.as_posix(), TOOLS_REL)
    for rel in files:
        if not Path("%s/%s" % (src_root, rel)).is_file():
            raise EnvError("kernel_optimizer tools missing: %s "
                           "(restore skills/optimization/kernel_optimizer from git)" % rel)
    dirs = sorted({scratch} | {"%s/%s" % (scratch, rel.rsplit("/", 1)[0]) for rel in files if "/" in rel})
    rc, _, err = tgt.run(["mkdir", "-p", *dirs], timeout=60)
    if rc != 0:
        raise EnvError("could not create %s on the target (rc=%s): %s" % (scratch, rc, (err or "").strip()[-200:]))
    for rel in files:
        tgt.put("%s/%s" % (src_root, rel), "%s/%s" % (scratch, rel))
    shs = ["%s/%s" % (scratch, rel) for rel in files if rel.endswith(".sh")]
    rc, _, err = tgt.run(["sed", "-i", "s/\\r$//", *shs], timeout=60)
    if rc != 0:
        raise EnvError("CR strip of the staged .sh failed (rc=%s): %s" % (rc, (err or "").strip()[-200:]))
    return scratch


def build_probe(tgt, name, aot_device=None) -> dict:
    """Build <tools>/<name>/<name>.exe on the target: AOT through build.sh when a device name is known, else
    (or when the AOT build fails) JIT. -> {"mode": "aot"|"jit", "device": name|None, "icpx": first version line}."""
    tools = tgt.tmp("tools")
    d, exe, src = "%s/%s" % (tools, name), "%s/%s/%s.exe" % (tools, name, name), "%s/%s/%s.cpp" % (tools, name, name)
    if not aot_device:
        text = platform_linux.sycl_ls_text(tgt)
        aot_device = platform_linux.aot_device_from_arch(platform_linux.parse_arch(text))
    rc, out, err = tgt.run(["icpx", "--version"], timeout=60)
    icpx = (out or "").strip().splitlines()[0] if rc == 0 and (out or "").strip() else None
    if aot_device:
        rc, out, err = tgt.run(["bash", d + "/build.sh", aot_device], timeout=1800)
        if rc == 0:
            return {"mode": "aot", "device": aot_device, "icpx": icpx}
    rc, out, err = tgt.run(["icpx", src, "-o", exe, "-fsycl", "-fsycl-targets=spir64", "-O2"], timeout=1800)
    if rc != 0:
        raise EnvError("%s build failed (rc=%s): %s" % (name, rc, ((err or "") + (out or "")).strip()[-300:]))
    return {"mode": "jit", "device": None, "icpx": icpx}


def build_override_probe(tgt, src_rel, flags) -> tuple:
    """Build <tools>/<src_rel> -> <same dir>/<stem>.exe with icpx + the override's build flags. -> (exe, build info)."""
    tools = tgt.tmp("tools")
    src = "%s/%s" % (tools, src_rel)
    exe = src[:-len(".cpp")] + ".exe"
    rc, out, err = tgt.run(["icpx", "--version"], timeout=60)
    icpx = (out or "").strip().splitlines()[0] if rc == 0 and (out or "").strip() else None
    rc, out, err = tgt.run(["icpx", src, "-o", exe, *flags], timeout=1800)
    if rc != 0:
        raise EnvError("%s build failed (rc=%s): %s" % (src_rel, rc, ((err or "") + (out or "")).strip()[-300:]))
    return exe, {"mode": "override", "flags": list(flags), "icpx": icpx}


# ---------- measure ----------

def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sample_count(log: str, tgt) -> int:
    """SAMPLE lines written so far (phase boundary marker; the sampler appends one line per sample)."""
    try:
        return len(re.findall(r"^SAMPLE\s", tgt.read_text(log), re.M))
    except OSError:
        return 0


def xmx_window_stats(text: str, start: int, end: int) -> dict:
    """parse_samples over only SAMPLE lines [start:end); keeps checker_result from the whole log."""
    lines = [l for l in text.splitlines() if l.startswith("SAMPLE")]
    out = parse_samples(chr(10).join(lines[start:end]))
    out["checker_result"] = parse_samples(text)["checker_result"]
    return out


def _run_probe(tgt, exe: Path, key_parse, name):
    rc, out, err = tgt.run([str(exe)], cwd=str(exe.parent), timeout=600)
    if rc != 0:
        raise EnvError("%s exited %d: %s" % (name, rc, err.strip()[-200:]))
    return out


def _live_linux(a, tgt, runs, entry, smbios, driver, fp) -> dict:
    """Linux live loop: stage + build the probes on the target, sample, lock the clock (default range required),
    warm-up + `runs` counted runs per probe, restore. -> bw_runs, xmx_runs, probes, lock, clock, flags."""
    pl = platform_linux
    sycl = pl.sycl_ls_text(tgt)
    devs = platform_measure.split_devices(sycl)
    gpus = [d for d in devs if d.get("type", "").lower() == "gpu"]
    if a.device >= len(gpus):
        raise EnvError(platform_measure.no_gpu_message(a.device, devs, platform_measure.local_env(tgt)))
    if pl.pci_match(gpus[a.device], fp.get("pci_id")) is False:
        raise EnvError("sycl-ls device id does not match the sysfs pci id %s" % fp.get("pci_id"))
    freq0 = pl.find_freq_dir(tgt, getattr(a, "card", None))
    card = int(re.search(r"/card(\d+)/", freq0).group(1))
    fr = pl.read_freq(tgt, freq0)
    ovs, ov_src = load_probe_overrides(getattr(a, "probe_overrides", None))
    ov = probe_override_for(fp.get("pci_id"), ovs)
    if ov is not None and a.lock_mhz is None and ov.get("lock_mhz"):
        lock_mhz = pl.pick_lock_mhz(None, fr["rp0"], fr["rpe"], default=min(int(ov["lock_mhz"]), fr["rp0"]))
    else:
        lock_mhz = pl.pick_lock_mhz(a.lock_mhz, fr["rp0"], fr["rpe"])
    if a.lock_clock and (fr["min"], fr["max"]) != (fr["rpe"], fr["rp0"]):
        raise EnvError("clock not at default range (%d, %d); expected (%d, %d)"
                       % (fr["min"], fr["max"], fr["rpe"], fr["rp0"]))
    tools = tgt.tmp("tools")
    _phase("stage")
    exes, probes, args_of = {}, {}, {"bw_probe": [], "xmx_probe": []}
    if ov is None:
        stage_tools(tgt, tools)
        aot = getattr(a, "aot_device", None) or pl.aot_device_from_arch(pl.parse_arch(sycl))
        _phase("build-start")
        for n in ("bw_probe", "xmx_probe"):
            build = build_probe(tgt, n, aot)
            exes[n] = "%s/%s/%s.exe" % (tools, n, n)
            probes[n] = {"path": "%s/%s/%s.exe" % (TOOLS_REL, n, n), "sha256": tgt.sha256(exes[n]), "build": build}
    else:
        stage_tools(tgt, tools, ("lock_freq.sh", ov["bw"]["src"], ov["xmx"]["src"]))
        _phase("build-start")
        for n, k in (("bw_probe", "bw"), ("xmx_probe", "xmx")):
            exes[n], build = build_override_probe(tgt, ov[k]["src"], ov.get("build_flags") or ["-fsycl", "-O2"])
            args_of[n] = [str(x) for x in ov[k].get("args", [])]
            probes[n] = {"path": "%s/%s" % (TOOLS_REL, ov[k]["src"][:-len(".cpp")] + ".exe"), "args": args_of[n],
                         "sha256": tgt.sha256(exes[n]), "build": build}
    _phase("build-done")
    script, log, stop = tgt.tmp("sampler.sh"), tgt.tmp("checker.log"), tgt.tmp("checker.stop")
    tgt.write_text(script, pl.SAMPLER_SH)
    argv = pl.sampler_argv(script, log, stop, lock_mhz, freq0, 3600)
    raw = {"bw_probe": [], "xmx_probe": []}
    vals = {"bw_probe": [], "xmx_probe": []}

    formats = {}
    if ov is not None:  # override probes print RESULT lines; the run value is the best one, kept in the replay format
        canon = {"bw_probe": "BW_PROBE_SUSTAINED_GBPS", "xmx_probe": "XMX_PROBE_TFLOPS"}
        case = {"bw_probe": None, "xmx_probe": ov["xmx"].get("case")}

        def _canon(name, out):
            v = parse_result_max(out, case[name])
            return out if v is None else out + "\n%s=%.3f\n" % (canon[name], v)
    else:
        def _canon(name, out):
            return out

    def run_probe(name, parse, miss):
        for i in range(runs + 1):  # run 0 is the discarded warm-up
            rc, out, err = tgt.run(pl.LINUX_ENV + [exes[name]] + args_of[name], cwd=posixpath.dirname(exes[name]),
                                   timeout=600)
            out = _canon(name, out) if rc == 0 else out
            if rc != 0:
                raise EnvError("%s exited %d: %s" % (name, rc, (err or "").strip()[-200:]))
            for dn in re.findall(r"^\s*Device:\s*(.*?)\s*$", out, re.M):
                if dn != fp.get("device_name"):
                    raise EnvError("%s ran on device %r but the fingerprint device is %r"
                                   % (name, dn, fp.get("device_name")))
            if i == 0:
                continue
            v = parse(out)
            if not v:
                raise ProbeParseError(miss)
            vals[name].append(v[-1])
            raw[name].append(out)

    sampler, cl, wd, entered, held = None, None, None, False, None
    read_range = None
    stack = contextlib.ExitStack()
    xmx_start = xmx_end = None
    try:
        if a.lock_clock:
            read_range, set_range, wd = pl.make_linux_clock(tgt, tools, freq0, card, a.watchdog_s)
            first = []

            def set_wrapped(lo, hi):
                if not first:  # the lock call only; the restore call must not start another watchdog
                    first.append(1)
                    wd.start(cl.original_range)
                set_range(lo, hi)
            cl = ClockLock(lock_mhz, lock_mhz, read_range, set_wrapped)
            stack.enter_context(cl)
            entered = True
        _phase("sampler")
        sampler = threading.Thread(target=lambda: tgt.run(argv, timeout=1800), daemon=True)
        sampler.start()
        time.sleep(SAMPLER_WARMUP_S)
        _phase("bw")
        run_probe("bw_probe", lambda t: parse_bw(t)["sustained"], "bw_probe: BW_PROBE_SUSTAINED_GBPS missing")
        _phase("xmx")
        xmx_start = _sample_count(log, tgt)  # clock stats cover the XMX phase (its warm-up run included)
        run_probe("xmx_probe", parse_xmx, "xmx_probe: XMX_PROBE_TFLOPS missing")
        xmx_end = _sample_count(log, tgt)
        if ov is not None and ov.get("formats"):
            _phase("formats")
            for fmt, fargs in ov["formats"].items():  # one run each, GPU already warm from the XMX runs
                rc, out, err = tgt.run(pl.LINUX_ENV + [exes["xmx_probe"]] + [str(x) for x in fargs],
                                       cwd=posixpath.dirname(exes["xmx_probe"]), timeout=600)
                v = parse_result_max(out) if rc == 0 else None
                if v is None:
                    raise ProbeParseError("xmx_probe format %s: no RESULT line (rc=%s)" % (fmt, rc))
                formats[fmt] = v
    finally:
        try:
            try:
                tgt.write_text(stop, "stop")
                if sampler is not None:
                    sampler.join(timeout=30)
                    for _ in range(40):
                        if "CHECKER_" in tgt.read_text(log):
                            break
                        time.sleep(0.5)
            finally:
                if entered:  # lock-held check: before the restore
                    try:
                        held = read_range() == (lock_mhz, lock_mhz)
                    except (EnvError, OSError):
                        held = False
        finally:
            stack.close()  # restores the clock range
            if wd is not None and cl is not None and cl.original_range is not None:
                if cl.restore_ok:
                    wd.cancel()
                else:
                    pl.restore_fallback(tgt, tools, card)
    log_text = tgt.read_text(log)
    clock = {}
    if log_text:
        clock = xmx_window_stats(log_text, xmx_start or 0,
                                 xmx_end if xmx_end is not None else _sample_count(log, tgt))
    lock = {"applied": False}
    if cl is not None:
        lock = {"applied": True, "min_mhz": lock_mhz, "max_mhz": lock_mhz, "original_range": list(cl.original_range),
                "restored_range": list(cl.restored_range) if cl.restored_range else None,
                "restore_ok": cl.restore_ok, "sysfs": freq0, "held_at_end": bool(held)}
    ov_rec = None
    if ov is not None:
        ov_rec = {"id": ov.get("id"), "source": str(ov_src.relative_to(REPO)).replace("\\", "/") if ov_src and
                  str(ov_src).startswith(str(REPO)) else str(ov_src), "int8_peak_x": ov.get("int8_peak_x")}
    if a.raw_dir:
        _write_raw(a.raw_dir, tgt, raw, log_text, entry, smbios, driver, sycl, fr, card)
        if ov_rec is not None:
            (Path(a.raw_dir) / "xmx_formats.txt").write_text(
                "".join("XMX_FORMAT_%s=%.3f\n" % kv for kv in formats.items()), encoding="utf-8")
            (Path(a.raw_dir) / "probe_override.json").write_text(json.dumps(ov_rec, indent=2), encoding="utf-8")
    return {"bw_runs": vals["bw_probe"], "xmx_runs": vals["xmx_probe"], "probes": probes, "lock": lock, "clock": clock,
            "restore_failed": cl is not None and not cl.restore_ok, "lock_lost": cl is not None and held is False,
            "formats": formats, "override": ov_rec}


def _write_raw(raw_dir, tgt, raw, log_text, entry, smbios, driver, sycl, fr, card):
    """Replay files (--input-dir format, counted runs only) plus the box facts."""
    d = Path(raw_dir)
    d.mkdir(parents=True, exist_ok=True)

    def best(argv):
        try:
            rc, out, _ = tgt.run(argv, timeout=60)
            return out if rc == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""
    sm = dict(smbios, device={"name": entry.get("name"), "eu_count": entry.get("eu_count")}, driver=driver)
    files = {"bw_probe.txt": "".join(raw["bw_probe"]), "xmx_probe_runs.txt": "".join(raw["xmx_probe"]),
             "checker_log.txt": log_text, "smbios.json": json.dumps(sm, indent=2), "sycl-ls.txt": sycl,
             "ocloc.txt": best(["ocloc", "ids"]),
             "sys.txt": best(["sh", "-c", platform_linux._SYS_FACTS_SH % {"c": card}]),
             "freq.txt": "".join("%s=%s\n" % kv for kv in sorted(fr.items())),
             "dmidecode.txt": best(platform_linux.DMIDECODE_ARGV)}
    for n, t in files.items():
        (d / n).write_text(t, encoding="utf-8")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _phase(name) -> None:
    """`MEASURE-PHASE <name> <utc>` on stdout, flushed: a measure runs minutes, this is how a reader sees where it is."""
    print("MEASURE-PHASE %s %s" % (name, _utc_now()), flush=True)


def measure(a, tgt, os_name) -> int:
    """Run the measure with an in-flight marker (`<platforms-dir>/<id>.measuring`: pid, started_at) that is removed
    when the run ends, however it ends; stage_io reads it to tell a running measure from a missing profile."""
    marker = platform_measure.measuring_marker(a.platforms_dir, a.id)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"pid": os.getpid(), "started_at": _utc_now()}), encoding="utf-8")
    except OSError:
        marker = None  # no marker is a lost hint, never a failed measure
    try:
        return _measure(a, tgt, os_name)
    finally:
        if marker is not None:
            marker.unlink(missing_ok=True)


def _measure(a, tgt, os_name) -> int:
    runs = a.runs
    _phase("query")
    entry, smbios, driver = query_device(a, tgt, os_name)
    fp = fingerprint(entry, smbios, driver)
    lock_mhz = a.lock_mhz if a.lock_mhz is not None else LOCK_MHZ  # linux resolves pick_lock_mhz in _live_linux
    lock = {"applied": False}
    probes = {}
    bw_runs, xmx_runs, clock = [], [], {"samples": 0, "checker_result": None}
    replay = bool(a.input_dir)
    restore_failed = lock_lost = False
    xmx_start = xmx_end = None  # sample-index window of the XMX phase (live only)
    formats, ov_rec = {}, None

    if replay:
        d = Path(a.input_dir)
        bw_txt = (d / "bw_probe.txt").read_text(encoding="utf-8")
        xmx_txt = (d / "xmx_probe_runs.txt").read_text(encoding="utf-8")
        bw_runs = parse_bw(bw_txt)["sustained"]
        xmx_runs = parse_xmx(xmx_txt)
        if not bw_runs:
            raise ProbeParseError("bw_probe: BW_PROBE_SUSTAINED_GBPS missing")
        if not xmx_runs:
            raise ProbeParseError("xmx_probe: XMX_PROBE_TFLOPS missing")
        clock.update(parse_samples((d / "checker_log.txt").read_text(encoding="utf-8")))
        if (d / "xmx_formats.txt").is_file():
            formats = {m.group(1): float(m.group(2)) for m in re.finditer(
                r"^XMX_FORMAT_(\S+?)=([0-9.]+)\s*$", (d / "xmx_formats.txt").read_text(encoding="utf-8"), re.M)}
        if (d / "probe_override.json").is_file():
            ov_rec = json.loads((d / "probe_override.json").read_text(encoding="utf-8"))
    elif os_name == "linux":
        r = _live_linux(a, tgt, runs, entry, smbios, driver, fp)
        bw_runs, xmx_runs, probes, lock = r["bw_runs"], r["xmx_runs"], r["probes"], r["lock"]
        clock.update(r["clock"])
        restore_failed, lock_lost = r["restore_failed"], r["lock_lost"]
        formats, ov_rec = r.get("formats") or {}, r.get("override")
    else:
        tools = REPO / TOOLS_REL
        bw_exe, xmx_exe = tools / "bw_probe" / "bw_probe.exe", tools / "xmx_probe" / "xmx_probe.exe"
        if not all(tgt.exists(str(x)) for x in (tools / "lock_freq_checker.ps1", bw_exe, xmx_exe)):
            raise EnvError("kernel_optimizer tools missing: lock_freq_checker.ps1 or the prebuilt "
                           "bw_probe.exe / xmx_probe.exe (build them with tools/<probe>/build.bat)")
        probes = {n: {"path": str(p.relative_to(REPO)).replace("\\", "/"), "sha256": tgt.sha256(str(p))}
                  for n, p in (("bw_probe", bw_exe), ("xmx_probe", xmx_exe))}
        log, stop = tgt.tmp("checker.log"), tgt.tmp("checker.stop")
        sampler = None
        stack = contextlib.ExitStack()
        cl = None
        try:
            if a.lock_clock:
                cl = ClockLock(lock_mhz, lock_mhz, make_sysman_reader(_sysman_exe(a.sysman, tgt), tgt),
                              make_lock_setter(tools, tgt))
                stack.enter_context(cl)  # failure here: nothing changed, no probe ran
            sampler_argv = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                            str(tools / "lock_freq_checker.ps1"), "-TargetMHz", str(lock_mhz),
                            "-LogPath", str(log), "-StopFile", str(stop)]
            sampler = threading.Thread(target=lambda: tgt.run(sampler_argv, timeout=1800), daemon=True)
            sampler.start()
            time.sleep(SAMPLER_WARMUP_S)
            for _ in range(runs):
                out = _run_probe(tgt, bw_exe, None, "bw_probe")
                v = parse_bw(out)["sustained"]
                if not v:
                    raise ProbeParseError("bw_probe: BW_PROBE_SUSTAINED_GBPS missing")
                bw_runs.append(v[-1])
            xmx_start = _sample_count(log, tgt)  # clock stats cover only the XMX phase
            for _ in range(runs):
                out = _run_probe(tgt, xmx_exe, None, "xmx_probe")
                v = parse_xmx(out)
                if not v:
                    raise ProbeParseError("xmx_probe: XMX_PROBE_TFLOPS missing")
                xmx_runs.append(v[-1])
            xmx_end = _sample_count(log, tgt)
        finally:
            try:
                tgt.write_text(stop, "stop")
                if sampler is not None:
                    sampler.join(timeout=30)
                    for _ in range(40):  # elevated child may outlive the launcher
                        if "CHECKER_" in tgt.read_text(log):
                            break
                        time.sleep(0.5)
            finally:
                stack.close()  # restores the clock range
        log_text = tgt.read_text(log)
        if log_text:
            clock.update(xmx_window_stats(log_text, xmx_start or 0,
                                          xmx_end if xmx_end is not None else _sample_count(log, tgt)))
        if cl is not None:
            lock = {"applied": True, "min_mhz": lock_mhz, "max_mhz": lock_mhz,
                    "original_range": list(cl.original_range),
                    "restored_range": list(cl.restored_range) if cl.restored_range else None,
                    "restore_ok": cl.restore_ok}
            restore_failed = not cl.restore_ok

    trusted, reasons = evaluate_trust(bw_runs, xmx_runs)
    if clock["samples"] == 0:
        trusted = False
        reasons.append("sampler never started")
    if restore_failed:
        trusted = False
        reasons.append("clock range restore failed")
    if lock_lost:
        trusted = False
        reasons.append("lock lost")
    last = xmx_runs[-SUSTAINED_LAST:] if len(xmx_runs) >= SUSTAINED_LAST else xmx_runs
    profile = {
        "schema": SCHEMA_ID, "id": a.id, "fingerprint": fp, "fingerprint_sha": fingerprint_sha(fp),
        "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "bandwidth": {"runs_gbps": bw_runs, "median_gbps": statistics.median(bw_runs), "spread": spread(bw_runs)},
        "xmx": {"runs_tflops": xmx_runs, "first_run_tflops": xmx_runs[0],
                "first_run_note": "run 1 after the bandwidth phase (GPU already warm); not a cold-start peak",
                "sustained_tflops": statistics.median(last), "sustained_spread": spread(last)},
        "clock": {k: clock.get(k) for k in ("samples", "min_mhz", "median_mhz", "max_mhz", "checker_result")},
        "probe_override": ov_rec,
        "clock_note": "clock stats cover the XMX phase only; checker_result is informational and does not affect trusted",
        "target": {"os": os_name, "exec_target": tgt.spec()},
        "lock": lock, "probes": probes, "trusted": trusted, "reasons": reasons,
        "confirmed_by": None, "confirmed_at": None,
    }
    if formats:
        profile["xmx"]["formats_tflops"] = formats
        if formats.get("int8"):
            profile["xmx"]["int8_sustained_tflops"] = formats["int8"]
    if ov_rec and ov_rec.get("int8_peak_x"):
        profile["xmx"]["int8_peak_x"] = float(ov_rec["int8_peak_x"])
    _phase("write")
    pdir = Path(a.platforms_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    path = pdir / ("%s.json" % a.id)
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print("PLATFORM_PROFILE id=%s trusted=%s path=%s sha=%s" % (a.id, trusted, path, _sha_file(path)))
    for r in reasons:
        print("reason: %s" % r)
    if lock.get("applied"):
        rr = lock["restored_range"] or ["?", "?"]
        print("lock restore_ok=%s range=%s-%s" % (lock["restore_ok"], rr[0], rr[1]))
    return 0 if trusted else 1


# ---------- other subcommands ----------

def _load(a):
    p = Path(a.platforms_dir) / ("%s.json" % a.id)
    if not p.exists():
        print("platform_profile: no profile %s" % p, file=sys.stderr)
        return None, p
    return json.loads(p.read_text(encoding="utf-8")), p


def _diff(old: dict, new: dict):
    for k in new:
        if old.get(k) != new.get(k):
            return k, old.get(k), new.get(k)
    return None


def check_fp(a, tgt, quiet=False, os_name=None):
    prof, _ = _load(a)
    if prof is None:
        return 2
    entry, smbios, driver = query_device(a, tgt, os_name)
    fp = fingerprint(entry, smbios, driver)
    if fingerprint_sha(fp) == prof.get("fingerprint_sha") and fp == prof.get("fingerprint"):
        if not quiet:
            print("FINGERPRINT_OK")
        return 0
    d = _diff(prof.get("fingerprint", {}), fp)
    print("FINGERPRINT_MISMATCH %s: %s -> %s" % d if d else "FINGERPRINT_MISMATCH sha: stored -> current")
    return 1


def confirm(a, tgt, os_name=None) -> int:
    prof, path = _load(a)
    if prof is None:
        return 2
    if not prof.get("trusted"):
        print("platform_profile: confirm refused, profile is not trusted", file=sys.stderr)
        return 1
    rc = check_fp(a, tgt, quiet=True, os_name=os_name)
    if rc != 0:
        print("platform_profile: confirm refused, fingerprint check exit %d" % rc, file=sys.stderr)
        return 1 if rc == 1 else rc
    prof["confirmed_by"] = (HEADLESS_CONFIRMER if task_types.headless()
                            else os.environ.get("USERNAME") or os.environ.get("USER") or "unknown")
    prof["confirmed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    print("CONFIRMED id=%s by=%s at=%s sha=%s" % (a.id, prof["confirmed_by"], prof["confirmed_at"], _sha_file(path)))
    return 0


def main(argv=None, runner=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--platforms-dir", default=str(DEFAULT_PLATFORMS_DIR))
        p.add_argument("--input-dir")
        p.add_argument("--device", type=int, default=0)
        p.add_argument("--exec-target", help="local (default), remote:<ssh alias> or JSON {kind, ref[, os]}")
        p.add_argument("--os", choices=["windows", "linux"],
                       help="os of the target (default: host os for a local target)")

    m = sub.add_parser("measure")
    m.add_argument("--id", required=True)
    m.add_argument("--kind", choices=["iGFX", "dGFX"], default="iGFX")
    m.add_argument("--lock-clock", action="store_true")
    m.add_argument("--lock-mhz", type=int, default=None,
                   help="default: %d (windows), min(%d, rp0) (linux)" % (LOCK_MHZ, platform_linux.LOCK_DEFAULT_MHZ))
    m.add_argument("--aot-device", help="linux: AOT device name for build.sh (default: sycl-ls Architecture, else JIT)")
    m.add_argument("--watchdog-s", type=int, default=1200,
                   help="linux: seconds before the remote watchdog restores the clock range")
    m.add_argument("--raw-dir", help="linux: write the raw probe outputs here in the --input-dir replay format")
    m.add_argument("--probe-overrides", help="linux: probe-override JSON (default: the internal overlay "
                                             "%s when present)" % OVERRIDES_REL)
    m.add_argument("--runs", type=int, default=N_RUNS)
    m.add_argument("--sysman")
    common(m)
    m.add_argument("--card", type=int, help=CARD_HELP)
    for name in ("show", "check-fingerprint", "confirm"):
        p = sub.add_parser(name)
        p.add_argument("id")
        common(p)
        if name != "show":
            p.add_argument("--card", type=int, help=CARD_HELP)
    a = ap.parse_args(argv)
    if a.cmd == "show":
        prof, _ = _load(a)
        if prof is None:
            return 2
        print(json.dumps(prof, indent=2))
        return 0
    try:
        spec = exec_target.normalize_spec(a.exec_target)
        if a.os:
            spec = dict(spec, os=a.os)  # before make_target: --os linux picks SshPosixExec and is stored in the profile
        tgt = exec_target.make_target(spec, runner)
    except ValueError as e:
        print("platform_profile: %s" % e, file=sys.stderr)
        return 2
    os_name = a.os or spec.get("os") or (("windows" if os.name == "nt" else "linux") if tgt.is_local else None)
    if os_name is None:
        print("platform_profile: a remote exec target needs its os (--os windows|linux or spec os)", file=sys.stderr)
        return 2
    if os_name not in ("windows", "linux"):
        print("platform_profile: unsupported-os-op %s %s: supply platform data (scope platforms[] source: user) "
              "or add probes later" % (os_name, a.cmd), file=sys.stderr)
        return 2
    try:
        if a.cmd == "measure":
            return measure(a, tgt, os_name)
        if a.cmd == "check-fingerprint":
            return check_fp(a, tgt, os_name=os_name)
        return confirm(a, tgt, os_name)
    except ProbeParseError as e:
        print("platform_profile: probe parse failure: %s" % e, file=sys.stderr)
        return 3
    except (EnvError, OSError, subprocess.TimeoutExpired) as e:
        print("platform_profile: %s" % e, file=sys.stderr)
        return 2
    finally:
        tgt.cleanup()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
