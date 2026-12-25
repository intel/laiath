#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Linux-specific argv and parsers for platform_profile: sysfs clock lock, watchdog, sampler, device query.

Every command goes through an ExecTarget (`tgt.run`); nothing here spawns a process itself.
The only privileged argv are `sudo -n tee` on freq0/min_freq and freq0/max_freq (and lock_freq.sh, which does
the same) and a best-effort `sudo -n dmidecode -t memory` (read-only).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oneapi_env  # noqa: E402
import platform_measure  # noqa: E402

LINUX_ENV = ["env", "ONEAPI_DEVICE_SELECTOR=level_zero:gpu"]
WATCHDOG_MARKER = "laiath-freq-watchdog"
LOCK_DEFAULT_MHZ = 2100
SAMPLE_FLOOR_DROP = 100
DMIDECODE_ARGV = "sudo -n dmidecode -t memory".split()
_FREQ0_FMT = "/sys/class/drm/card%s/device/tile0/gt0/freq0"


class EnvError(Exception):
    pass


# ---------- sysfs: freq0 dir, range, lock mhz ----------

def find_freq_dir(tgt, card=None) -> str:
    rc, out, err = tgt.run(["sh", "-c", "ls -d /sys/class/drm/card[0-9]*/device/tile0/gt0/freq0 2>/dev/null"], timeout=60)
    found = {}
    for line in (out or "").splitlines():
        m = re.fullmatch(r"/sys/class/drm/card(\d+)/device/tile0/gt0/freq0", line.strip())
        if m:
            found[int(m.group(1))] = line.strip()
    if card is not None:
        if int(card) not in found:
            raise EnvError("card%s has no freq0 (cards with freq0: %s)" % (card, sorted(found) or "none"))
        return found[int(card)]
    if not found:
        raise EnvError("no /sys/class/drm/card*/device/tile0/gt0/freq0 found (is the xe/i915 driver loaded?)")
    if len(found) > 1:
        raise EnvError("several cards have freq0 (%s), pass --card N" % sorted(found))
    return next(iter(found.values()))


def _cat_int(tgt, path) -> int:
    rc, out, err = tgt.run(["cat", path], timeout=60)
    try:
        if rc != 0:
            raise ValueError(err)
        return int(out.strip())
    except ValueError:
        raise EnvError("could not read %s (rc=%s): %s" % (path, rc, (err or out or "").strip()[-200:]))


def read_freq(tgt, freq0) -> dict:
    return {k: _cat_int(tgt, "%s/%s" % (freq0, f)) for k, f in
            (("min", "min_freq"), ("max", "max_freq"), ("rp0", "rp0_freq"), ("rpe", "rpe_freq"), ("cur", "cur_freq"))}


def pick_lock_mhz(requested, rp0, rpe, default=LOCK_DEFAULT_MHZ) -> int:
    v = int(requested) if requested is not None else min(default, rp0)
    if not (rpe <= v <= rp0):
        raise EnvError("lock target %d MHz outside the supported range %d..%d" % (v, rpe, rp0))
    return v


# ---------- clock lock + watchdog ----------

def _tee_line(value, path, escalate=None) -> str:
    prefix = "%s tee" % escalate if escalate else "sudo -n tee"
    return "echo %d | %s %s >/dev/null" % (int(value), prefix, shlex.quote(path))


def watchdog_script(original, freq0, watchdog_s, escalate=None) -> str:
    lo, hi = original
    return "sleep %s; %s; %s" % (watchdog_s, _tee_line(hi, freq0 + "/max_freq", escalate),
                                 _tee_line(lo, freq0 + "/min_freq", escalate))


class Watchdog:
    """Detached on-target process that writes the original range back after watchdog_s unless cancelled."""

    def __init__(self, tgt, freq0, watchdog_s, escalate=None):
        self.tgt, self.freq0, self.watchdog_s, self.escalate = tgt, freq0, watchdog_s, escalate
        self._pidfile = None

    def start(self, original_range):
        script = watchdog_script(original_range, self.freq0, self.watchdog_s, self.escalate)
        self._pidfile = self.tgt.tmp("laiath-freq-watchdog.pid")
        launcher = ('setsid sh -c "$1" %s >/dev/null 2>&1 </dev/null & echo $! > "$2"' % WATCHDOG_MARKER)
        rc, out, err = self.tgt.run(["sh", "-c", launcher, "launcher", script, self._pidfile], timeout=60)
        if rc != 0:
            raise EnvError("could not start the frequency watchdog (rc=%s): %s" % (rc, (err or "").strip()[-200:]))

    def cancel(self):
        if self._pidfile is None:
            return
        pf, self._pidfile = self._pidfile, None
        self.tgt.run(["sh", "-c", 'p=$(cat "$1" 2>/dev/null); [ -n "$p" ] && kill -TERM -"$p" 2>/dev/null; '
                      'rm -f "$1"; true', "cancel", pf], timeout=60)


def make_linux_clock(tgt, tools_dir, freq0, card, watchdog_s, escalate=None):
    """-> (read_range, set_range, watchdog) for platform_profile.ClockLock."""
    lock_sh = "%s/lock_freq.sh" % str(tools_dir).rstrip("/")

    def read_range():
        return (_cat_int(tgt, freq0 + "/min_freq"), _cat_int(tgt, freq0 + "/max_freq"))

    def set_range(lo, hi):
        if lo == hi:
            argv = ["bash", lock_sh, str(int(lo))] + ([str(card)] if card is not None else [])
            rc, out, err = tgt.run(argv, timeout=120)
            if rc != 0 or "LOCK_OK" not in (out or ""):
                raise EnvError("lock_freq.sh %s failed (rc=%s): %s" % (lo, rc, ((err or "") + (out or "")).strip()[-300:]))
            return
        for value, name in ((hi, "max_freq"), (lo, "min_freq")):  # max first, then min
            rc, out, err = tgt.run(["sh", "-c", _tee_line(value, "%s/%s" % (freq0, name), escalate)], timeout=60)
            if rc != 0:
                raise EnvError("write %s=%s failed (rc=%s): %s" % (name, value, rc, (err or "").strip()[-200:]))

    return read_range, set_range, Watchdog(tgt, freq0, watchdog_s, escalate)


def restore_fallback(tgt, tools_dir, card):
    argv = ["bash", "%s/lock_freq.sh" % str(tools_dir).rstrip("/"), "restore"] + ([str(card)] if card is not None else [])
    return tgt.run(argv, timeout=120)


# ---------- sampler ----------

SAMPLER_SH = r"""#!/bin/sh
# usage: sampler.sh <log> <stop-file> <target-mhz> <freq0> <max-iter>
log=$1; stop=$2; target=$3; freq0=$4; max=$5
i=0; min=999999
: > "$log"
while [ ! -e "$stop" ] && [ "$i" -lt "$max" ]; do
  cur=$(cat "$freq0/cur_freq" 2>/dev/null | tr -d '\r')
  case "$cur" in ''|*[!0-9]*) cur=0;; esac
  echo "SAMPLE $((i * 500)) $cur" >> "$log"
  [ "$cur" -lt "$min" ] && min=$cur
  i=$((i + 1))
  sleep 0.5
done
floor=$((target - %(drop)d))
if [ "$i" -gt 0 ] && [ "$min" -ge "$floor" ]; then
  echo "CHECKER_PASS min_seen=$min target=$target" >> "$log"
else
  echo "CHECKER_FAIL min_seen=$min target=$target" >> "$log"
fi
""" % {"drop": SAMPLE_FLOOR_DROP}


def sampler_argv(script_path, log, stop, target_mhz, freq0, max_iter) -> list:
    return ["sh", str(script_path), str(log), str(stop), str(int(target_mhz)), str(freq0), str(int(max_iter))]


# ---------- device query + parsers ----------

def parse_arch(sycl_ls_text):
    for d in platform_measure.split_devices(sycl_ls_text or ""):
        if d.get("type", "").lower() == "gpu":
            return d.get("architecture") or None
    return None


def aot_device_from_arch(arch):
    if not arch:
        return None
    a = arch[len("intel_gpu_"):] if arch.startswith("intel_gpu_") else arch
    return a.replace("_", "-") or None


def parse_dmidecode(text) -> dict:
    """First populated Memory Device -> {'mem_type','mem_speed'} (keys only when present)."""
    for block in re.split(r"\n\s*\n", text or ""):
        if not re.search(r"^\s*Memory Device\s*$", block, re.M):
            continue
        kv = {m.group(1): m.group(2) for m in re.finditer(r"^\s*([A-Za-z][A-Za-z ]*?):\s*(.*?)\s*$", block, re.M)}
        if re.match(r"(?i)no module", kv.get("Size", "")) or not kv.get("Size"):
            continue
        out = {}
        if kv.get("Type") and kv["Type"].lower() not in ("unknown", "other"):
            out["mem_type"] = kv["Type"]
        speed = kv.get("Configured Memory Speed") or kv.get("Speed")
        if speed and not speed.lower().startswith("unknown"):
            out["mem_speed"] = speed
        return out
    return {}


_SYS_FACTS_SH = ("sed -n 's/^MemTotal:[[:space:]]*\\([0-9]*\\).*/MEMKB=\\1/p' /proc/meminfo; "
                 "echo VENDOR=$(cat /sys/class/drm/card%(c)s/device/vendor 2>/dev/null); "
                 "echo DEVICE=$(cat /sys/class/drm/card%(c)s/device/device 2>/dev/null); "
                 "echo DRIVER=$(basename \"$(readlink /sys/class/drm/card%(c)s/device/driver 2>/dev/null)\" 2>/dev/null)")


def parse_sys_facts(text) -> dict:
    kv = dict(re.findall(r"^([A-Z]+)=(.*?)\s*$", text or "", re.M))
    out = {}
    if kv.get("MEMKB", "").isdigit():
        out["mem_total_gib"] = int(round(int(kv["MEMKB"]) / 1048576))
    hexid = lambda s: s.lower().replace("0x", "")  # noqa: E731
    if kv.get("VENDOR") and kv.get("DEVICE"):
        out["pci_id"] = "%s:%s" % (hexid(kv["VENDOR"]), hexid(kv["DEVICE"]))
    if kv.get("DRIVER"):
        out["kernel_driver"] = kv["DRIVER"]
    return out


def pci_match(sycl_entry, pci_id):
    raw = None
    for k in ("device id", "deviceid", "device_id", "pci id"):
        if sycl_entry.get(k):
            raw = str(sycl_entry[k])
            break
    if raw is None or not pci_id:
        return None
    a = raw.lower().strip()
    if a.isdigit():  # sycl-ls --verbose prints `DeviceID : 45186` in decimal (0xb082)
        a = "%x" % int(a)
    a = a.replace("0x", "")
    b = pci_id.lower().split(":")[-1].replace("0x", "").strip()
    return a == b


def sycl_ls_text(tgt) -> str:
    """`sycl-ls --verbose` stdout of the target, judged by its exit code and stderr (platform_measure.no_gpu_message
    words a listing without a GPU). A local target runs the path oneapi_env.find_tool resolves and prepends any
    sibling oneAPI `lib` dirs missing from `LD_LIBRARY_PATH`; a remote one keeps the bare name, its own shell resolves
    it. Raises EnvError: not found (with the fix command), or exited N."""
    exe = "sycl-ls"
    env_extra: list[str] = []
    if getattr(tgt, "is_local", False):
        exe = oneapi_env.find_tool("sycl-ls")
        if exe is None:
            raise EnvError(str(oneapi_env.not_found_error()))
        lib_dirs = oneapi_env.oneapi_lib_dirs(exe)
        if lib_dirs:
            cur_ld = [p for p in (os.environ.get("LD_LIBRARY_PATH") or "").split(":") if p]
            missing = [d for d in lib_dirs if d not in cur_ld]
            if missing:
                env_extra = ["LD_LIBRARY_PATH=" + ":".join(missing + cur_ld)]
    try:
        rc, out, err = tgt.run(LINUX_ENV + env_extra + [exe, "--verbose"], timeout=60)
        text = oneapi_env.check_sycl_ls(rc, out, err)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EnvError("sycl-ls unavailable: %s" % e)
    except oneapi_env.SyclLsError as e:
        raise EnvError(str(e))
    note = oneapi_env.rc_note(rc, err)
    if note:
        print(note, file=sys.stderr)
    return text


def query_device_linux(a, tgt, freq0_card):
    """-> (entry incl name, smbios dict, driver)."""
    text = sycl_ls_text(tgt)
    devs = platform_measure.split_devices(text)
    gpus = [d for d in devs if d.get("type", "").lower() == "gpu"]
    if a.device >= len(gpus):
        raise EnvError(platform_measure.no_gpu_message(a.device, devs, platform_measure.local_env(tgt)))
    dev = gpus[a.device]
    entry = platform_measure.build_entry(dev, a.id or "x", getattr(a, "kind", "iGFX"))
    entry["name"] = dev.get("name")
    try:
        rc, out, err = tgt.run(["sh", "-c", _SYS_FACTS_SH % {"c": int(freq0_card or 0)}], timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EnvError("sysfs fact query failed: %s" % e)
    facts = parse_sys_facts(out)
    smbios = {"memory": [], "mem_total_gib": facts.get("mem_total_gib"), "pci_id": facts.get("pci_id"),
              "kernel_driver": facts.get("kernel_driver")}
    try:
        rc, out, err = tgt.run(DMIDECODE_ARGV, timeout=60)
        if rc == 0:
            smbios.update(parse_dmidecode(out))
    except (OSError, subprocess.TimeoutExpired):
        pass  # best effort: keys stay absent
    return entry, smbios, dev.get("driver version")
