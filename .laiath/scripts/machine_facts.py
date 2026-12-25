#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""machine_facts.py - deterministic generator of <task>/scope/machine-facts.json (laiath.machine-facts/v1).

  machine_facts.py [<task-dir>] [--out PATH] [--exec WRAPPER|local] [--gpu-timeout S]
  machine_facts.py --path-export    (print `export PATH=...` for the toolchain dirs a non-login shell lacks)

Records nine facts with the source of each: the five launch facts (device, memory_check, memory_reading, helpers,
engine) and the four machine facts (gpu, gpu_memory, host, pages_limit).
A fact that cannot be read is `status: unknown` with `value: null` and a `reason`, never a guess. A machine fact that
is unknown because every one of its fields is unknown for its own reason also carries a top-level
`unknown_fields` {field: reason} (the `reason` stays the `; `-joined text).
GPU-target facts come from ONE command run through the GPU EXEC channel (--exec, default
$LAIATH_GPU_EXEC): no sync, no build, no server, no retry, no infra gate. The command is read-only except for the
helpers probe: it runs each installed host helper's own `check` ($HOME/.harness-host-helpers/current/<name> check,
as CI Prepare does); `pages-limit check` writes the current pages_limit value back once via `sudo -n tee` (no value
change). That is the only non-read on the target; no helper `restore`/`run` and no install.

Stdout: one `MACHINE-FACT <id> <known|unknown> <summary>` line per fact, one
`MACHINE-FIELD <fact>.<field> <known|unknown> <value or reason>` line per field of the four machine facts, then
`MACHINE-FACTS-WRITTEN <path>`.
The file also carries a top-level `coreutils_flavor` (`uutils`, `GNU` or `unknown`): the first line of the generator
box's own `tail --version`, not a GPU-target fact (the agent's shell runs `tail`, not the target).
Exit 0 when the file is written, 2 usage error, 1 write error.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from oneapi_env import TOOLCHAIN_DIRS  # noqa: E402  (one owner of the list; the probe PATH line and --path-export read it)

REPO_ROOT = SCRIPT_DIR.parent.parent  # .laiath/scripts -> repo root (tests may point this at a tmp tree)

SCHEMA = "laiath.machine-facts/v1"
GENERATOR = ".laiath/scripts/machine_facts.py"
FACT_IDS = ("device", "memory_check", "memory_reading", "helpers", "engine", "gpu", "gpu_memory", "host",
            "pages_limit", "local_host")
DEFAULT_GPU_TIMEOUT = 120.0  # harness-side bound, CLI tunable (plan.md §M2: >= the 60 s ssh liveness window)
SUMMARY_MAX = 160
MISSING_EXIT = 75
CALL_FORM = "host-helper <name> <args> -- <cmd>"
DEVICE_NOTE = "host device numbers in REMOTE_CLIENT_INFO are not this index"
READER = ".laiath/scripts/gpu_free_mem.py"
# zes_mem_type_t enum member names (without ZES_MEM_TYPE_), pinned from the real header: the value -> name lines of
# /usr/include/level_zero/zes_api.h:5174-5193 (runs/probe-l0-header.txt of the task). ZES_MEM_TYPE_FORCE_UINT32
# (zes_api.h:5194) is a sentinel, not a type: not listed. An int missing here is never given a name.
ZES_MEM_TYPE_NAMES = {
    0: "HBM",  # zes_api.h:5174
    1: "DDR",  # zes_api.h:5175
    2: "DDR3",  # zes_api.h:5176
    3: "DDR4",  # zes_api.h:5177
    4: "DDR5",  # zes_api.h:5178
    5: "LPDDR",  # zes_api.h:5179
    6: "LPDDR3",  # zes_api.h:5180
    7: "LPDDR4",  # zes_api.h:5181
    8: "LPDDR5",  # zes_api.h:5182
    9: "SRAM",  # zes_api.h:5183
    10: "L1",  # zes_api.h:5184
    11: "L3",  # zes_api.h:5185
    12: "GRF",  # zes_api.h:5186
    13: "SLM",  # zes_api.h:5187
    14: "GDDR4",  # zes_api.h:5188
    15: "GDDR5",  # zes_api.h:5189
    16: "GDDR5X",  # zes_api.h:5190
    17: "GDDR6",  # zes_api.h:5191
    18: "GDDR6X",  # zes_api.h:5192
    19: "GDDR7",  # zes_api.h:5193
}
HELPERS_ORIGIN = "CI declaration ($LAIATH_HOST_HELPERS)"
HELPERS_PROBE_ORIGIN = "target probe"
HELPERS_DIR = "$HOME/.harness-host-helpers/current"
ENGINE_BUILD = [
    "cd laiath && cargo build --release -p laiath-engine --features sycl,diagnostics",
    "cd laiath && cargo build --release -p laiath-api --features sycl,http,diagnostics",
]

# The one GPU command: runs in `sh` on the target; every output line carries an MF-* prefix.
# MF-WIN <value name> <data>: Windows version values of the registry (Windows targets only; read-only `reg query`).
# MF-HHVER / MF-HH: the installed host helpers and each one's own `check` (same loop as CI Prepare's
# remote_client_container.sh helpers mode, minus install/restore); the only non-read in the command
# (pages-limit check writes the current value back once via `sudo -n tee`).
# Toolchain directories a non-login shell lacks: oneapi_env.TOOLCHAIN_DIRS feeds the probe's PATH line and
# `--path-export`, so the probe and the agent's shell see the same tools.
_MF_PATH_LINE = 'PATH="$PATH:' + ":".join(TOOLCHAIN_DIRS) + '"; export PATH\n'
_MF_SCRIPT_HEAD = """\
echo "MF-SEL ${ONEAPI_DEVICE_SELECTOR:-__unset__}"
echo "MF-OS $(uname -s 2>/dev/null)"
""" + _MF_PATH_LINE + """\
if command -v sycl-ls >/dev/null 2>&1; then
  echo "MF-SYCLLS present"
  mf_e=$(mktemp 2>/dev/null); [ -n "$mf_e" ] || mf_e=/dev/null
  mf_o=$(sycl-ls 2>"$mf_e"); mf_rc=$?
  echo "MF-SYCLLS-RC $mf_rc"
  echo "MF-SYCLLS-ERR $(tail -n 1 "$mf_e" 2>/dev/null | cut -c1-80)"
  [ "$mf_e" = /dev/null ] || rm -f "$mf_e"
  printf '%s\\n' "$mf_o" | grep '^\\[level_zero:gpu\\]' | while IFS= read -r l; do echo "MF-SYCL $l"; done
else
  echo "MF-SYCLLS absent"
fi
echo "MF-OSREL $(sed -n 's/^PRETTY_NAME=//p' /etc/os-release 2>/dev/null | head -n 1 | tr -d '"')"
echo "MF-KREL $(uname -r 2>/dev/null)"
cpu=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo 2>/dev/null | head -n 1)
[ -n "$cpu" ] || cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -n 1)
echo "MF-CPU $cpu"
echo "MF-CPUFLAGS $(sed -n 's/^flags[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo 2>/dev/null | head -n 1)"
echo "MF-NCPU $(getconf _NPROCESSORS_ONLN 2>/dev/null)"
echo "MF-RAM $(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null)"
if [ -e /.dockerenv ] || [ -e /run/.containerenv ]; then echo "MF-CTR 1"; else echo "MF-CTR 0"; fi
echo "MF-PGSZ $(getconf PAGESIZE 2>/dev/null)"
echo "MF-PGLIM $(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null)"
echo "MF-PCI $(for d in /sys/class/drm/card[0-9]*/device; do v=$(cat "$d/vendor" 2>/dev/null); [ "$v" = 0x8086 ] || continue; echo "$v:$(cat "$d/device" 2>/dev/null)"; done | sort -u | tr '\\n' ' ')"
case $(uname -s) in MINGW*|MSYS*|CYGWIN*) reg query 'HKLM\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion' 2>/dev/null |
  tr -d '\\r' | awk '$2~/^REG_/&&$1~/^(ProductName|DisplayVersion|CurrentBuild|UBR|CurrentM(aj|in)orVersionNumber)$/{
  k=$1;$1=$2="";sub(/^ +/,"");print "MF-WIN",k,$0}';; esac
D="$HOME/.harness-host-helpers/current"
if [ -d "$D" ]; then
  echo "MF-HHVER $(tr -d '[:space:]' < "$D/VERSION" 2>/dev/null)"
  for h in "$D"/*; do n=${h##*/}; [ "$n" = VERSION ] && continue; [ -f "$h" ] && [ -x "$h" ] || continue
    echo "MF-HH $n $("$h" check </dev/null 2>/dev/null | head -n1)"; done
else echo "MF-HHVER none"; fi
"""
_MF_SCRIPT_MEM = """\
PY=
for p in python3 python; do
  if "$p" -c pass </dev/null >/dev/null 2>&1; then PY=$p; break; fi
done
if [ -n "$PY" ]; then
  echo '{b64}' | base64 -d | "$PY" - --hw 2>&1 | while IFS= read -r l; do echo "MF-MEM $l"; done
else
  echo "MF-MEM MEM-ERR - neither python3 nor python runs on the GPU target"
  echo "MF-MEM HW-ERR - hw neither python3 nor python runs on the GPU target"
fi
"""
_MF_SCRIPT_NOMEM = 'echo "MF-MEM MEM-ERR - gpu_free_mem.py missing in the generator"\n'
_MF_SCRIPT_TAIL = "true\n"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def one_line(text: str, limit: int | None = None) -> str:
    """Single line, `|` -> `/` (a plan table cell can copy it), optionally capped at `limit` chars."""
    s = " ".join(str(text).replace("|", "/").split())
    if limit is not None and len(s) > limit:
        s = s[: limit - 3] + "..."
    return s


def known(summary: str, source: str, value: dict) -> dict:
    return {"status": "known", "summary": one_line(summary, SUMMARY_MAX), "source": source,
            "reason": None, "value": value}


def unknown(source: str, reason: str) -> dict:
    reason = one_line(reason) or "unknown"
    return {"status": "unknown", "summary": one_line("unknown: " + reason, SUMMARY_MAX), "source": source,
            "reason": reason, "value": None}


# ---------------------------------------------------------------------------
# the one GPU command
# ---------------------------------------------------------------------------

def path_export(env: dict | None = None) -> str:
    """`export PATH="<dirs>:$PATH"` for the existing TOOLCHAIN_DIRS not yet on PATH; "" when nothing is missing.
    Run as `eval "$(python3 .laiath/scripts/machine_facts.py --path-export)"` in a shell that is not a login shell."""
    env = os.environ if env is None else env
    home = env.get("HOME", "")
    on_path = set((env.get("PATH") or "").split(os.pathsep))
    dirs = []
    for d in TOOLCHAIN_DIRS:
        d = d.replace("$HOME", home)
        if d not in on_path and os.path.isdir(d):
            dirs.append(d)
    return f'export PATH="{":".join(dirs)}:$PATH"' if dirs else ""


def build_gpu_command() -> str:
    """Single-line `sh -c 'eval "$(echo <b64> | base64 -d)"' machine_facts.sh` (same form as _probe_command).
    The reader is embedded with LF line ends, so the command is the same on a CRLF checkout."""
    reader = SCRIPT_DIR / "gpu_free_mem.py"
    if reader.is_file():
        src = reader.read_bytes().replace(b"\r\n", b"\n")
        mem = _MF_SCRIPT_MEM.format(b64=base64.b64encode(src).decode("ascii"))
    else:
        mem = _MF_SCRIPT_NOMEM
    script = _MF_SCRIPT_HEAD + mem + _MF_SCRIPT_TAIL
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f"sh -c 'eval \"$(echo {b64} | base64 -d)\"' machine_facts.sh"


def compose_shell_cmd(exec_wrapper: str, cmd: str) -> str:
    """Exactly as validation_status._run_gpu_exec: `local` -> raw, else `<wrapper> <shlex-quoted cmd>`."""
    return cmd if exec_wrapper == "local" else f"{exec_wrapper} {shlex.quote(cmd)}"


def run_gpu(shell_cmd: str, timeout: float) -> tuple[int, str]:
    """Run the composed command through validation_status._run_shell (rc 124 on timeout).

    The command travels in the environment, not as the `bash -c` argument: an MSYS bash started from Windows
    truncates a quoted command-line argument at ~8K chars (the composed command is ~10K)."""
    from validation_status import _run_shell  # lazy: heavy import, only needed with an exec
    return _run_shell('_mf_c=$MF_SHELL_CMD; unset MF_SHELL_CMD; eval "$_mf_c"', REPO_ROOT,
                      extra_env={"MF_SHELL_CMD": shell_cmd}, timeout=timeout)


_HOST_LINES = {"MF-OSREL": "osrel", "MF-KREL": "krel", "MF-CPU": "cpu", "MF-CPUFLAGS": "cpu_flags",
               "MF-NCPU": "cores", "MF-RAM": "ram", "MF-CTR": "ctr", "MF-PGSZ": "pgsz", "MF-PGLIM": "pglim",
               "MF-PCI": "pci"}


def parse_gpu_output(out: str) -> dict:
    """`mem`: MEM / MEM-ERR payloads of the MF-MEM lines; `hw`: HW / HW-ERR payloads; `lines`: host line values
    (None = the line is absent; "" = present but empty: the shell echoes an empty value as a bare `MF-X`);
    `hhver`: the MF-HHVER value (None = absent); `hh`: [(helper name, first line of its `check`)] of the MF-HH lines;
    `win`: {registry value name: data} of the MF-WIN lines; `syclls`: the MF-SYCLLS value ("present" / "absent";
    None = the line is absent, an old command)."""
    res: dict = {"sel": None, "sel_seen": False, "os": None, "sycl": [], "syclls": None, "syclls_rc": None,
                 "syclls_err": "", "mem": [], "hw": [],
                 "lines": {k: None for k in _HOST_LINES.values()}, "hhver": None, "hh": [], "win": {}}
    for raw in out.splitlines():
        line = raw.strip()
        tag, _, rest = line.partition(" ")
        if tag in _HOST_LINES:
            res["lines"][_HOST_LINES[tag]] = rest.strip()
        elif tag == "MF-WIN":
            name, _, data = rest.strip().partition(" ")
            if name:
                res["win"].setdefault(name, data.strip())
        elif tag == "MF-HHVER":
            res["hhver"] = rest.strip()
        elif tag == "MF-HH":
            name, _, result = rest.strip().partition(" ")
            if name:
                res["hh"].append((name, result.strip()))
        elif line.startswith("MF-SEL "):
            val = line[7:].strip()
            res["sel_seen"] = True
            res["sel"] = None if val in ("", "__unset__") else val
        elif line.startswith("MF-OS "):
            res["os"] = line[6:].strip() or None
        elif line.startswith("MF-SYCLLS-RC "):
            val = line[13:].strip()
            res["syclls_rc"] = int(val) if val.isdigit() else None
        elif line.startswith("MF-SYCLLS-ERR"):
            res["syclls_err"] = line[13:].strip()
        elif line.startswith("MF-SYCLLS "):
            val = line[10:].strip()
            res["syclls"] = val if val in ("present", "absent") else None
        elif line.startswith("MF-SYCL "):
            res["sycl"].append(line[8:].strip())
        elif line.startswith("MF-MEM "):
            payload = line[7:].strip()
            res["hw" if payload.startswith(("HW ", "HW-ERR ")) else "mem"].append(payload)
    return res


def normalize_os(uname: str | None) -> str | None:
    if not uname:
        return None
    u = uname.strip().lower()
    if u.startswith(("mingw", "msys", "cygwin", "windows")):
        return "windows"
    if u == "darwin":
        return "macos"
    return u


def host_target_os() -> str | None:
    return normalize_os(platform.system())


def probe_coreutils_flavor() -> str:
    """`uutils` or `GNU` from the first line of this box's `tail --version`; `unknown` when `tail` does not run or
    prints neither name. uutils rejects the obsolete `tail -5` form that GNU accepts (CLAUDE.md shell conventions)."""
    try:
        r = subprocess.run(["tail", "--version"], capture_output=True, text=True, timeout=5,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    first = (r.stdout.splitlines() or [""])[0].lower()
    if "uutils" in first:
        return "uutils"
    if "gnu coreutils" in first:
        return "GNU"
    return "unknown"


# ---------------------------------------------------------------------------
# facts
# ---------------------------------------------------------------------------

_SEL_NUM = re.compile(r"^level_zero:(\d+)$")
_SYCL_LINE = re.compile(r"^\[level_zero:gpu\]\[level_zero:(\d+)\]")
_MEM_OK = re.compile(r"^MEM (\d+) loc=(device|system) free=(\d+) size=(\d+)$")
_MEM_ERR = re.compile(r"^MEM-ERR (\S+)(?: (.*))?$")
_HH = re.compile(r"^HOST_HELPERS v=(\S+) ok=(\S+) missing=(\S+)$")
_HW_ERR = re.compile(r"^HW-ERR (\S+) (\S+)(?: (.*))?$")
_HW_VAL = re.compile(r"^HW (\S+) (\S+)(?: (.*))?$")
_MEM_FIELD = re.compile(r"^mem(\d+)\.(?:type|bus_width|channels|max_bw)$")
_DRV_GPU = re.compile(r"^drv(\d+)\.gpu\d+$")
_DRV_DEV_ERR = re.compile(r"^drv(\d+)\.(?:gpu\d+|devices)$")


def fact_device(gpu: dict | None, no_gpu_reason: str | None, exec_wrapper: str | None) -> dict:
    src_unknown = "ONEAPI_DEVICE_SELECTOR and sycl-ls on the GPU target via $LAIATH_GPU_EXEC / --exec"
    if gpu is None:
        return unknown(src_unknown, no_gpu_reason or "no GPU target in this run")
    if not gpu["sel_seen"]:
        return unknown(src_unknown, "exec output has no MF-SEL line")
    sel = gpu["sel"]
    visible = [ln for ln in gpu["sycl"]]
    m = _SEL_NUM.match(sel or "")
    if m:
        l0, via = int(m.group(1)), "selector"
        source = f"ONEAPI_DEVICE_SELECTOR={sel} read inside the GPU target (exec {exec_wrapper})"
    else:
        lines = [_SYCL_LINE.match(ln) for ln in visible]
        lines = [x for x in lines if x]
        if not lines and gpu.get("syclls") == "present":
            rc = gpu.get("syclls_rc")
            err = f" (stderr: {gpu['syclls_err'][:80]})" if gpu.get("syclls_err") else ""
            return unknown(src_unknown, f"sycl-ls present, rc {'unknown' if rc is None else rc}, 0 level_zero:gpu "
                                        f"lines and selector {sel or 'unset'}{err}; source /opt/intel/oneapi/setvars.sh "
                                        "in the shell that runs the GPU command")
        if len(lines) != 1:
            return unknown(src_unknown, f"{len(lines)} level_zero:gpu lines and selector {sel or 'unset'}: "
                                        "cannot pick one device")
        l0, via = int(lines[0].group(1)), "sycl-ls"
        source = f"sycl-ls [level_zero:gpu] line on the GPU target (exec {exec_wrapper}); selector {sel or 'unset'}"
    value = {"selector": sel, "index": 0, "l0_index": l0, "visible": visible, "note": DEVICE_NOTE}
    summary = (f"set ONEAPI_DEVICE_SELECTOR=level_zero:{l0}; laiath-api --device/LAIATH_GPU 0 "
               f"(source {via}, raw selector {sel or 'unset'})")
    return known(summary, source, value)


def fact_memory_check() -> dict:
    value = {
        "command": f"python3 {READER}",
        "interpreter": "python3, or python when python3 does not run (`<p> -c pass` fails), as the GPU command",
        "run_via": "$LAIATH_GPU_EXEC from the synced repo root on the GPU target, before laiath-api starts",
        "prints": "MEM <i> loc=<device|system> free=<bytes> size=<bytes> or MEM-ERR <i|-> <reason>",
    }
    summary = (f"free GPU memory check before laiath-api starts: python3 {READER} on the GPU target via "
               "$LAIATH_GPU_EXEC (python if python3 fails)")
    return known(summary, f"{READER} (Level Zero Sysman free-memory reader)", value)


def fact_memory_reading(gpu: dict | None, no_gpu_reason: str | None, device: dict) -> dict:
    source = f"MEM line of {READER} for the device l0_index, run on the GPU target via $LAIATH_GPU_EXEC / --exec"
    if gpu is None:
        return unknown(source, no_gpu_reason or "no GPU target in this run")
    if device["status"] != "known":
        return unknown(source, "device unknown: cannot pick the Level Zero device whose memory to read")
    l0 = device["value"]["l0_index"]
    oks, errs = {}, {}
    for line in gpu["mem"]:
        m = _MEM_OK.match(line)
        if m:
            oks.setdefault(int(m.group(1)), (line, m))
            continue
        e = _MEM_ERR.match(line)
        if e:
            errs.setdefault(e.group(1), line)
    if l0 in oks:
        line, m = oks[l0]
        loc, free, size = m.group(2), int(m.group(3)), int(m.group(4))
        if size == 0:
            return unknown(source, f"size_bytes 0 in {line}")
        summary = (f"scope-time reading; varies at runtime; L0 device {l0} loc={loc} free={free} size={size}"
                   + (" (shared host RAM)" if loc == "system" else ""))
        value = {"l0_index": l0, "location": loc, "free_bytes": free, "size_bytes": size, "read_at": _now()}
        return known(summary, source, value)
    if str(l0) in errs:
        return unknown(source, errs[str(l0)])
    if "-" in errs:
        return unknown(source, errs["-"])
    return unknown(source, f"no MEM line for L0 device {l0} in the exec output")


# --- machine facts (plan.md §H1 composite facts, §H4 rules) -----------------------------------------------------
# A composite builder returns (fact, lines): `lines` = [(field, "known"|"unknown", text)] in the §H5 field order,
# which `main` echoes as MACHINE-FIELD lines.

_GPU_SPEC = (("model", "model", "model"), ("driver", "driver", "driver"), ("l0_api", "l0_api", "Level Zero"),
             ("memory_kind", "memory_kind", "memory kind"), ("total_memory", "total_memory_bytes", "total memory"),
             ("pci_id", "pci_id", "PCI id"))
_GPU_SUMMARY_FIELDS = 5  # the summary names model..total_memory; the PCI id (the key of a per-device row) is a field only
_GPU_MEMORY_SPEC = (("type", "type", "type"), ("bus_width", "bus_width_bits", "bus width"),
                    ("channels", "channels", "channels"), ("max_bandwidth", "max_bandwidth_bytes_per_s", "peak bandwidth"))
_HOST_SPEC = (("os", "os", "OS"), ("kernel", "kernel", "kernel"), ("cpu", "cpu", "CPU"), ("ram", "ram_bytes", "RAM"),
              ("cpu_flags", "cpu_flags", "CPU flags"), ("cores", "cores", "cores"))
_HOST_SUMMARY_FIELDS = 4  # the summary names os/kernel/cpu/ram only; flags and cores are read through the fields
_LOCAL_HOST_SPEC = _HOST_SPEC + (("devices", "devices", "devices"),)
_PAGES_SPEC = (("pages", "pages", "pages"), ("page_size", "page_size_bytes", "page size"))
FIELD_SPECS = {"gpu": _GPU_SPEC, "gpu_memory": _GPU_MEMORY_SPEC, "host": _HOST_SPEC, "pages_limit": _PAGES_SPEC,
               "local_host": _LOCAL_HOST_SPEC}
_PGLIM_PATH = "/sys/module/ttm/parameters/pages_limit"


def _gib(n: int) -> str:
    return "%.1f GiB" % (n / (1 << 30))


def _gbps(n: int) -> str:
    return "%.1f GB/s" % (n / 1e9)


def _ok(value, render: str, summary: str | None = None) -> dict:
    return {"value": value, "render": render, "summary": summary or render, "reason": None}


def _no(reason: str) -> dict:
    return {"value": None, "render": None, "summary": None, "reason": one_line(reason) or "unknown"}


def _composite(source: str, spec: tuple, fields: dict, extra: dict | None = None, fact_reason: str | None = None,
               summary: str | None = None) -> tuple[dict, list]:
    """Known iff >= 1 field is known; value = extra + one key per field + unknown_fields {field: reason}.
    Every field unknown for its own reason -> unknown fact (value null) with a top-level unknown_fields."""
    unk = {n: fields[n]["reason"] for n, _, _ in spec if n in fields and fields[n]["reason"]}
    if fact_reason is None and len(unk) == len(spec):
        fact_reason = "; ".join(f"{n}: {r}" for n, r in unk.items())
        fact = unknown(source, fact_reason)
        fact["unknown_fields"] = unk
        return fact, [(n, "unknown", unk[n]) for n, _, _ in spec]
    if fact_reason is not None:
        fact = unknown(source, fact_reason)
        return fact, [(n, "unknown", fact["reason"]) for n, _, _ in spec]
    value = dict(extra or {})
    for n, key, _ in spec:
        value[key] = fields[n]["value"]
    value["unknown_fields"] = unk
    text = summary or "; ".join(fields[n]["summary"] or f"{label} unknown" for n, _, label in spec)
    lines = [(n, "known", fields[n]["render"]) if not fields[n]["reason"] else (n, "unknown", fields[n]["reason"])
             for n, _, _ in spec]
    return known(text, source, value), lines


def _hw_maps(hw: list) -> tuple[dict, dict]:
    """(values, errors) keyed (<i|->, <key>) from the HW / HW-ERR payloads (plan.md §H2 grammar)."""
    vals: dict = {}
    errs: dict = {}
    for line in hw:
        m = _HW_ERR.match(line)
        if m:
            errs.setdefault((m.group(1), m.group(2)), (m.group(3) or "").strip() or f"HW-ERR {m.group(2)}")
            continue
        m = _HW_VAL.match(line)
        if m:
            vals.setdefault((m.group(1), m.group(2)), (m.group(3) or "").strip())
    return vals, errs


def _hw_read(vals: dict, errs: dict, idx: str, key: str) -> tuple[str | None, str | None]:
    """(value, None) or (None, reason) for one HW line."""
    k = (idx, key)
    if k in vals:
        v = vals[k]
        return (v, None) if v else (None, f"HW {idx} {key} empty or unreadable on the target")
    if k in errs:
        return None, errs[k]
    if ("-", "hw") in errs:
        return None, f"reader --hw phase failed: {errs[('-', 'hw')]}"
    return None, f"exec output has no HW {idx} {key}"


def _core_pick(vals: dict, errs: dict, idx: str, key: str) -> tuple[str | None, str | None, str | None]:
    """(value, holder driver, None) or (None, None, reason): `key` (api|core_driver) of the core driver that
    holds the device `idx` (plan.md §H4.1 owner rule: UUID match, else 3a --hw phase failed, 3b the only GPU driver
    with no failed device read elsewhere, 3c no-match reason)."""
    if ("-", "core") in errs:
        return None, None, errs[("-", "core")]
    u, u_r = _hw_read(vals, errs, idx, "uuid")
    if u is None:
        return None, None, u_r
    u = u.lower()
    if set(u) <= {"0"}:
        return None, None, "Sysman core.uuid all zero (not reported by the driver)"
    gpus: dict = {}
    for (i, key_), v in vals.items():
        m = _DRV_GPU.match(key_) if i == "-" else None
        if m:
            gpus.setdefault(int(m.group(1)), []).append(v.lower())
    holders = sorted(d for d, us in gpus.items() if u in us)
    if not holders:
        bad = [(int(m.group(1)), r) for (i, key_), r in errs.items()
               if i == "-" and (m := _DRV_DEV_ERR.match(key_))]
        if ("-", "hw") in errs:
            return None, None, f"reader --hw phase failed: {errs[('-', 'hw')]}"
        if len(gpus) == 1 and not any(e not in gpus for e, _ in bad):
            holders = list(gpus)
        else:
            return None, None, (f"no core GPU device has UUID {u} ({len(gpus)} core drivers with a GPU device)"
                                + (f"; {len(bad)} device reads failed: {bad[0][1]}" if bad else ""))
    got = []
    for d in holders:
        v, r = _hw_read(vals, errs, "-", f"drv{d}.{key}")
        if v is None:
            return None, None, r
        got.append(v)
    if len(set(got)) > 1:
        return None, None, (f"core drivers {','.join(f'drv{d}' for d in holders)} hold the device and report "
                            f"different {key}: {', '.join(dict.fromkeys(got))}")
    return got[0], holders[0], None


def _usable(v: str | None, reason: str | None, what: str) -> tuple[str | None, str | None]:
    """A driver-reported string counts unless it is empty or the literal "unknown" (any case)."""
    if v is not None and v.lower() != "unknown":
        return v, None
    return None, reason or f'{what} is "unknown"'


def _mem_by_index(gpu: dict) -> tuple[dict, dict]:
    oks, errs = {}, {}
    for line in gpu["mem"]:
        m = _MEM_OK.match(line)
        if m:
            oks.setdefault(int(m.group(1)), (line, m))
            continue
        e = _MEM_ERR.match(line)
        if e:
            errs.setdefault(e.group(1), line)
    return oks, errs


def _gpu_gate(gpu: dict | None, no_gpu_reason: str | None, device: dict) -> str | None:
    if gpu is None:
        return no_gpu_reason or "no GPU target in this run"
    if device["status"] != "known":
        return "device unknown: cannot pick the Level Zero device"
    return None


def _host_gate(gpu: dict | None, no_gpu_reason: str | None, windows: bool = False) -> str | None:
    """None when the target's host sources are readable: Linux, and Windows too with `windows`."""
    if gpu is None:
        return no_gpu_reason or "no GPU target in this run"
    target_os = normalize_os(gpu["os"])
    if target_os == "linux" or (windows and target_os == "windows"):
        return None
    if windows:
        return (f"target OS {target_os or 'unknown'}: host fields are read only from Linux sources "
                "(/etc/os-release, /proc) or the Windows registry")
    return (f"target OS {target_os or 'unknown'}: host fields are read only from Linux sources "
            "(/etc/os-release, /proc, /sys)")


_PCI_ID = re.compile(r"^0x([0-9a-f]{4}):0x([0-9a-f]{4})$")


def _gpu_pci_id(gpu: dict) -> dict:
    """The Intel display device's `vendor:device` from sysfs. With several such devices the Level Zero index does not
    say which one is meant, so the id stays unknown (never a guess)."""
    line, why = _host_line(gpu, "pci", "MF-PCI", "/sys/class/drm/card*/device")
    if why:
        return _no(why)
    ids = sorted(set(line.lower().split()))
    bad = [i for i in ids if not _PCI_ID.match(i)]
    if bad:
        return _no(f"unparseable MF-PCI: {line}")
    if len(ids) != 1:
        return _no(f"{len(ids)} Intel display devices in sysfs ({', '.join(i.replace('0x', '') for i in ids)}): "
                   "the Level Zero index does not name one PCI id")
    vendor, device = _PCI_ID.match(ids[0]).groups()
    return _ok(f"{vendor}:{device}", f"{vendor}:{device}")


def fact_gpu(gpu: dict | None, no_gpu_reason: str | None, device: dict) -> tuple[dict, list]:
    source = (f"HW lines of {READER} --hw (Level Zero core + Sysman properties, query-only) and its MEM line, "
              "for the device l0_index, run on the GPU target via $LAIATH_GPU_EXEC / --exec")
    reason = _gpu_gate(gpu, no_gpu_reason, device)
    if reason:
        return _composite(source, _GPU_SPEC, {}, fact_reason=reason)
    l0 = device["value"]["l0_index"]
    idx = str(l0)
    vals, errs = _hw_maps(gpu["hw"])
    f: dict = {}
    # model: core name, else modelName unless "unknown"
    name, name_r = _hw_read(vals, errs, idx, "name")
    model, model_r = _usable(*_hw_read(vals, errs, idx, "model"), f"HW {idx} model")
    if name:
        f["model"] = _ok(name, name)
    elif model:
        f["model"] = _ok(model, model)
    else:
        f["model"] = _no("; ".join(r for r in (name_r, model_r) if r))
    # driver: driver string, else the core driverVersion u32
    drv, drv_r = _usable(*_hw_read(vals, errs, idx, "driver"), f"HW {idx} driver")
    core, core_d, core_r = _core_pick(vals, errs, idx, "core_driver")
    if drv:
        f["driver"] = _ok(drv, drv, f"driver {drv}")
    elif core and core.isdigit():
        text = f"core driverVersion {int(core)} (0x{int(core):x})"
        f["driver"] = _ok(text, text, f"driver {text}")
    else:
        f["driver"] = _no("; ".join(r for r in (drv_r, core_r or f"unparseable HW - drv{core_d}.core_driver: {core}") if r))
    # l0_api
    api, api_d, api_r = _core_pick(vals, errs, idx, "api")
    if api and re.match(r"^\d+\.\d+$", api):
        f["l0_api"] = _ok(api, api, f"Level Zero {api}")
    else:
        f["l0_api"] = _no(api_r or f"unparseable HW - drv{api_d}.api: {api}")
    # memory_kind: the integrated flag decides (A2)
    flag, flag_r = _hw_read(vals, errs, idx, "integrated")
    integrated = {"1": True, "0": False}.get(flag or "")
    if integrated is None:
        f["memory_kind"] = _no(flag_r or f"unparseable HW {idx} integrated: {flag}")
    else:
        kind = "integrated (UMA)" if integrated else "discrete"
        f["memory_kind"] = _ok(kind, kind)
    # total_memory: MEM size of l0_index, labelled by the flag
    mismatch = False
    oks, mem_errs = _mem_by_index(gpu)
    if integrated is None:
        f["total_memory"] = _no("UMA flag unknown: total not labelled")
    elif l0 in oks:
        line, m = oks[l0]
        loc, size = m.group(2), int(m.group(4))
        if size == 0:
            f["total_memory"] = _no(f"size_bytes 0 in {line}")
        else:
            mismatch = loc != ("system" if integrated else "device")
            text = f"{_gib(size)} {'shared system memory' if integrated else 'device memory'}"
            if mismatch:
                text += f" (Sysman module loc={loc})"
            note = " (Level Zero Sysman nominal; not the usable ceiling, see weights_fit --ceiling-gb)"
            f["total_memory"] = _ok(size, text + note, summary=text)  # the note rides in render only: the one-line summary is capped
    elif idx in mem_errs:
        f["total_memory"] = _no(mem_errs[idx])
    elif "-" in mem_errs:
        f["total_memory"] = _no(mem_errs["-"])
    else:
        f["total_memory"] = _no(f"no MEM line for L0 device {l0} in the exec output")
    f["pci_id"] = _gpu_pci_id(gpu)
    summary = "; ".join(f[n]["summary"] or f"{label} unknown" for n, _, label in _GPU_SPEC[:_GPU_SUMMARY_FIELDS])
    return _composite(source, _GPU_SPEC, f, {"l0_index": l0, "loc_mismatch": mismatch}, summary=summary)


def _per_module(vals: dict, errs: dict, idx: str, mods: list, key: str) -> tuple[list | None, str | None]:
    out = []
    for j in mods:
        v, r = _hw_read(vals, errs, idx, f"mem{j}.{key}")
        if r:
            return None, r
        try:
            out.append(int(v))
        except ValueError:
            return None, f"unparseable HW {idx} mem{j}.{key}: {v}"
    return out, None


def _uniform_count(ns: list | None, reason: str | None, what: str) -> tuple[int | None, str | None]:
    """The one value all modules report; -1 (or any negative) = not reported by the driver."""
    if ns is None:
        return None, reason
    bad = next((n for n in ns if n < 0), None)
    if bad is not None:
        return None, f"{what} {bad} (not reported by the driver)"
    uniq = list(dict.fromkeys(ns))
    if len(uniq) > 1:
        return None, "modules differ: " + ",".join(str(n) for n in uniq)
    return uniq[0], None


def fact_gpu_memory(gpu: dict | None, no_gpu_reason: str | None, device: dict) -> tuple[dict, list]:
    source = (f"HW <i> mem<j>.* lines of {READER} --hw (Sysman zes_mem_properties_t + zesMemoryGetBandwidth, "
              "query-only), run on the GPU target via $LAIATH_GPU_EXEC / --exec")
    reason = _gpu_gate(gpu, no_gpu_reason, device)
    if reason:
        return _composite(source, _GPU_MEMORY_SPEC, {}, fact_reason=reason)
    l0 = device["value"]["l0_index"]
    idx = str(l0)
    vals, errs = _hw_maps(gpu["hw"])
    mods = sorted({int(m.group(1)) for (i, key) in list(vals) + list(errs) if i == idx for m in [_MEM_FIELD.match(key)] if m})
    if not mods:
        _oks, mem_errs = _mem_by_index(gpu)
        return _composite(source, _GPU_MEMORY_SPEC, {}, fact_reason=mem_errs.get(idx) or mem_errs.get("-")
                          or "no memory module reported")
    k = len(mods)
    per = f" per module ({k} modules)" if k > 1 else ""
    f: dict = {}
    # type: enum member name of the raw zes_mem_type_t int (a header-pinned table, not a hardware lookup)
    ns, r = _per_module(vals, errs, idx, mods, "type")
    if ns is None:
        f["type"] = _no(r)
    else:
        unpinned = next((n for n in ns if n not in ZES_MEM_TYPE_NAMES), None)
        names = list(dict.fromkeys(ZES_MEM_TYPE_NAMES.get(n, "?") for n in ns))
        if unpinned == 2147483647:
            f["type"] = _no("zes_mem_type_t 2147483647 (ZES_MEM_TYPE_FORCE_UINT32 sentinel, zes_api.h:5194): "
                            "not reported by the driver")
        elif unpinned is not None:
            f["type"] = _no(f"zes_mem_type_t {unpinned}: no enum name pinned from zes_api.h")
        elif len(names) > 1:
            f["type"] = _no("modules differ: " + ",".join(names))
        else:
            f["type"] = _ok(names[0], names[0])
    n, r = _uniform_count(*_per_module(vals, errs, idx, mods, "bus_width"), "busWidth")
    f["bus_width"] = _no(r) if n is None else _ok(n, f"{n}-bit{per}", f"{n}-bit bus{per}")
    n, r = _uniform_count(*_per_module(vals, errs, idx, mods, "channels"), "numChannels")
    f["channels"] = _no(r) if n is None else _ok(n, f"{n}{per}", f"{n} channels{per}")
    # max_bandwidth: only the driver's zes_mem_bandwidth_t.maxBandwidth (DA-2: never computed from other fields)
    ns, r = _per_module(vals, errs, idx, mods, "max_bw")
    if ns is None:
        f["max_bandwidth"] = _no(r)
    elif any(n <= 0 for n in ns):
        f["max_bandwidth"] = _no(f"maxBandwidth {min(ns)} (not reported)")
    else:
        text = _gbps(sum(ns)) + (f" (sum of {k} modules)" if k > 1 else "")
        f["max_bandwidth"] = _ok(sum(ns), text, f"peak {text} (Sysman maxBandwidth)")
    return _composite(source, _GPU_MEMORY_SPEC, f, {"l0_index": l0})


def _host_line(gpu: dict, key: str, label: str, what: str) -> tuple[str | None, str | None]:
    v = gpu["lines"].get(key)
    if v is None:
        return None, f"exec output has no {label}"
    if not v:
        return None, f"{what} empty or unreadable on the target"
    return v, None


_WIN_REG = r"reg query HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion"


def _reg_int(v: str | None) -> int | None:
    """A `reg query` REG_DWORD (`0x1a`) or decimal REG_SZ value -> int; None when absent or unparseable."""
    try:
        return int(v, 0) if v else None
    except ValueError:
        return None


def _windows_os_kernel(win: dict) -> tuple[dict, dict]:
    """(os, kernel) fields from the MF-WIN registry values."""
    name, ver, build = win.get("ProductName"), win.get("DisplayVersion"), _reg_int(win.get("CurrentBuild"))
    if not name:
        os_f = _no(f"exec output has no MF-WIN ProductName ({_WIN_REG})")
    else:
        if build is not None and build >= 22000 and name.startswith("Windows 10"):
            name = "Windows 11" + name[len("Windows 10"):]  # ProductName keeps "Windows 10" on Windows 11 builds
        text = " ".join(x for x in (name, ver, f"build {build}" if build is not None else None) if x)
        os_f = _ok(text, text)
    major, minor = _reg_int(win.get("CurrentMajorVersionNumber")), _reg_int(win.get("CurrentMinorVersionNumber"))
    if None in (major, minor, build):
        missing = [k for k, v in (("CurrentMajorVersionNumber", major), ("CurrentMinorVersionNumber", minor),
                                  ("CurrentBuild", build)) if v is None]
        return os_f, _no(f"exec output has no parseable MF-WIN {', '.join(missing)} ({_WIN_REG})")
    ubr = _reg_int(win.get("UBR"))
    kernel = f"{major}.{minor}.{build}" + (f".{ubr}" if ubr is not None else "")
    return os_f, _ok(kernel, kernel, f"kernel {kernel}")


def fact_host(gpu: dict | None, no_gpu_reason: str | None, local: bool = False) -> tuple[dict, list]:
    """`host`: the GPU target's host fields. `local` (fact `local_host`): the same fields read from the generator
    box's own shell run of the one command, plus `devices` (the MF-SYCL lines)."""
    spec = _LOCAL_HOST_SPEC if local else _HOST_SPEC
    where = ("run on the generator box's own POSIX shell (exec `local`)" if local
             else "run on the GPU target via $LAIATH_GPU_EXEC / --exec")
    source = ("MF-OSREL / MF-KREL / MF-CPU / MF-CPUFLAGS / MF-NCPU / MF-RAM / MF-CTR lines of the one GPU command "
              f"(/etc/os-release, uname -r, /proc/cpuinfo, getconf, /proc/meminfo) {where}")
    reason = _host_gate(gpu, no_gpu_reason, windows=True)
    if reason:
        return _composite(source, spec, {}, fact_reason=reason)
    windows = normalize_os(gpu["os"]) == "windows"
    if windows:
        source = (f"MF-WIN lines ({_WIN_REG}: ProductName, DisplayVersion, CurrentBuild, UBR, "
                  "CurrentMajor/MinorVersionNumber) and MF-CPU / MF-CPUFLAGS / MF-NCPU / MF-RAM lines "
                  f"(/proc/cpuinfo, getconf, /proc/meminfo of the target's POSIX shell) of the one GPU command {where}")
    ctr = gpu["lines"].get("ctr")
    container = {"1": True, "0": False}.get(ctr or "")
    f: dict = {}
    if windows:
        f["os"], f["kernel"] = _windows_os_kernel(gpu["win"])
    else:
        os_name, r = _host_line(gpu, "osrel", "MF-OSREL", "PRETTY_NAME in /etc/os-release")
        if os_name is None:
            f["os"] = _no(r)
        else:
            text = os_name + (" (container image)" if container else "")
            f["os"] = _ok(os_name, text)
        v, r = _host_line(gpu, "krel", "MF-KREL", "uname -r")
        f["kernel"] = _no(r) if v is None else _ok(v, v, f"kernel {v}")
    v, r = _host_line(gpu, "cpu", "MF-CPU", "model name in /proc/cpuinfo (and lscpu)")
    f["cpu"] = _no(r) if v is None else _ok(v, v, f"CPU {v}")
    v, r = _host_line(gpu, "ram", "MF-RAM", "MemTotal in /proc/meminfo")
    if v is None:
        f["ram"] = _no(r)
    elif v.isdigit() and int(v) > 0:
        ram = int(v) << 10  # kB -> bytes
        f["ram"] = _ok(ram, _gib(ram), f"RAM {_gib(ram)}")
    else:
        f["ram"] = _no(f"unparseable MF-RAM: {v}")
    v, r = _host_line(gpu, "cpu_flags", "MF-CPUFLAGS", "the `flags` line in /proc/cpuinfo")
    f["cpu_flags"] = _no(r) if v is None else _ok(v.split(), v)
    v, r = _host_line(gpu, "cores", "MF-NCPU", "getconf _NPROCESSORS_ONLN")
    if v is None:
        f["cores"] = _no(r)
    elif v.isdigit() and int(v) > 0:
        f["cores"] = _ok(int(v), v, f"{v} cores")
    else:
        f["cores"] = _no(f"unparseable MF-NCPU: {v}")
    if local:
        devs = list(gpu["sycl"])
        if devs:
            f["devices"] = _ok(devs, "; ".join(devs))
        elif gpu.get("syclls") == "absent":
            f["devices"] = _no("sycl-ls absent on this box")
        elif gpu.get("syclls") == "present":
            f["devices"] = _no("sycl-ls lists no [level_zero:gpu] line on this box")
        else:
            f["devices"] = _no("no [level_zero:gpu] line from sycl-ls on this box (sycl-ls absent or lists none)")
    summary = "; ".join(f[n]["summary"] or f"{label} unknown" for n, _, label in spec[:_HOST_SUMMARY_FIELDS])
    return _composite(source, spec, f, {"container": container}, summary=summary)


def fact_pages_limit(gpu: dict | None, no_gpu_reason: str | None) -> tuple[dict, list]:
    source = (f"MF-PGLIM / MF-PGSZ lines of the one GPU command ({_PGLIM_PATH}, getconf PAGESIZE) "
              "run on the GPU target via $LAIATH_GPU_EXEC / --exec")
    if gpu is not None and normalize_os(gpu["os"]) == "windows":
        na = "not applicable on a windows target"
        return (known(f"{na} (Linux TTM parameter {_PGLIM_PATH})", source,
                      {"applicable": False, "target_os": "windows"}),
                [(n, "known", na) for n, _, _ in _PAGES_SPEC])
    reason = _host_gate(gpu, no_gpu_reason)
    if reason:
        return _composite(source, _PAGES_SPEC, {}, fact_reason=reason)
    pg, r = _host_line(gpu, "pglim", "MF-PGLIM", _PGLIM_PATH)
    if pg is None and gpu["lines"].get("pglim") == "":
        r = f"{_PGLIM_PATH} not readable on the target (absent: no ttm module, or no read permission)"
    elif pg is not None and not pg.isdigit():
        pg, r = None, f"unparseable pages_limit: {pg}"
    if pg is None:
        return _composite(source, _PAGES_SPEC, {}, fact_reason=r)
    pages = int(pg)
    ps, ps_r = _host_line(gpu, "pgsz", "MF-PGSZ", "getconf PAGESIZE")
    if ps is not None and not (ps.isdigit() and int(ps) > 0):
        ps, ps_r = None, f"unparseable MF-PGSZ: {ps}"
    tail = f"current, plain read of {_PGLIM_PATH}"
    f = {}
    if ps is None:
        f["pages"] = _ok(pages, f"{pages} pages (page size unknown)")
        f["page_size"] = _no(ps_r)
        text = f"ttm pages_limit {pages} pages (page size unknown; {tail})"
    else:
        size = int(ps)
        body = f"{pages} pages x {size} B = {_gib(pages * size)}"
        f["pages"] = _ok(pages, body)
        f["page_size"] = _ok(size, f"{size} B")
        text = f"ttm pages_limit {body} ({tail})"
    return _composite(source, _PAGES_SPEC, f, summary=text)


def _parse_helpers_env(raw: str) -> dict | None:
    """The CI declaration line -> {line, version, ok, missing}; None when no line matches."""
    m = None
    for line in raw.splitlines():
        m = _HH.match(line.strip())
        if m:
            break
    if not m:
        return None
    version, ok_s, miss_s = m.group(1), m.group(2), m.group(3)
    ok = [] if ok_s == "none" else [x for x in ok_s.split(",") if x]
    missing: dict[str, str] = {}
    if miss_s != "none":
        for item in miss_s.split(","):
            if not item:
                continue
            name, _, reason = item.partition(":")
            missing[name] = reason or "no reason given"
    return {"line": m.group(0), "version": version, "ok": ok, "missing": missing}


def _helpers_line(version: str, ok: list, missing: dict) -> str:
    """The `HOST_HELPERS v=... ok=... missing=...` line in CI's format (remote_client_container.sh helpers mode)."""
    miss = ",".join(f"{k}:{v}" for k, v in missing.items())
    return f"HOST_HELPERS v={version} ok={','.join(ok) or 'none'} missing={miss or 'none'}"


def _helpers_lists(ok: list, missing: dict) -> str:
    return (f"ok: {','.join(ok) or 'none'}; missing: "
            f"{','.join(f'{k} ({v})' for k, v in missing.items()) or 'none'}; "
            f"call as {CALL_FORM}; missing exits {MISSING_EXIT}")


def fact_helpers(env: dict, gpu: dict | None = None, target_os: str | None = None,
                 no_gpu_reason: str | None = None) -> dict:
    """Target probe (MF-HHVER / MF-HH lines: each installed helper's own `check`) is the value when present;
    $LAIATH_HOST_HELPERS (the CI declaration) is the value only without a probe, else kept as `ci_declaration`."""
    source = (f"MF-HHVER / MF-HH lines of the one GPU command (each helper's own `check` under {HELPERS_DIR}) "
              "and $LAIATH_HOST_HELPERS (HOST_HELPERS v=<V> ok=<names/none> missing=<name>:<reason>,.../none)")
    raw = (env.get("LAIATH_HOST_HELPERS") or "").strip()
    ci = _parse_helpers_env(raw) if raw else None
    hhver = gpu.get("hhver") if gpu else None
    if hhver is None:
        if not raw:
            return unknown(source, "LAIATH_HOST_HELPERS unset and no target probe: "
                                   + (no_gpu_reason or "exec output has no MF-HHVER line"))
        if ci is None:
            return unknown(source, f"unparseable LAIATH_HOST_HELPERS: {one_line(raw, 80)}")
        value = dict(ci, call_form=CALL_FORM, missing_exit=MISSING_EXIT, origin=HELPERS_ORIGIN, probe="ci",
                     ci_declaration=ci["line"])
        if not ci["ok"] and "all" in ci["missing"]:
            summary = f"no host helpers available (all: {ci['missing']['all']})"
        else:
            summary = "host helpers " + _helpers_lists(ci["ok"], ci["missing"])
        return known("CI declaration: " + summary, source, value)
    ok: list = []
    missing: dict[str, str] = {}
    if hhver == "none":
        version = "?"
        missing["all"] = "not-installed"
        head = "no host helpers installed on the GPU target"
        win = "; host helpers are Linux-only (pages-limit needs /sys/module/ttm)" if target_os == "windows" else ""
        full, short = f"{head} ({HELPERS_DIR} absent){win}", head + win
    else:
        version = hhver or "?"
        for name, result in gpu.get("hh", []):
            if result == "ok":
                ok.append(name)
            elif result.startswith("missing:"):
                missing[name] = "-".join(result[len("missing:"):].split()) or "no reason given"
            else:
                missing[name] = "no-result"
        full = f"host helpers on the GPU target (v{version}) " + _helpers_lists(ok, missing)
        short = full[: full.index("; call as ")]
    # the mismatch note is short (the full env line is value.ci_declaration) and always survives the summary cap:
    # the probe summary drops its optional part (path / call form), then is cut, before the note would be
    note = ""
    if ci is not None and set(ci["ok"]) != set(ok):
        note = f"; CI declaration differs: ok={','.join(ci['ok']) or 'none'}"
    summary = full + note
    if note and len(one_line(summary)) > SUMMARY_MAX:
        summary = short + note
        if len(one_line(summary)) > SUMMARY_MAX:
            summary = short[: SUMMARY_MAX - len(note) - 3] + "..." + note
    value = {"line": _helpers_line(version, ok, missing), "version": version, "ok": ok, "missing": missing,
             "call_form": CALL_FORM, "missing_exit": MISSING_EXIT, "origin": HELPERS_PROBE_ORIGIN, "probe": "target",
             "ci_declaration": ci["line"] if ci else None}
    return known(summary, source, value)


def rewrite_library(path: str, target_os: str) -> str:
    """Same rule as laiath-api build_support/engines_manifest.rs: non-Windows `<dir/><stem>.dll` -> `<dir/>lib<stem>.<so|dylib>`."""
    if target_os == "windows" or not path.endswith(".dll"):
        return path
    suffix = "dylib" if target_os in ("macos", "ios") else "so"
    stem_path = path[: -len(".dll")]
    cut = max(stem_path.rfind("/"), stem_path.rfind("\\"))
    d, stem = stem_path[: cut + 1], stem_path[cut + 1:]
    return f"{d}lib{stem}.{suffix}"


def fact_engine(target_os: str | None, os_origin: str, os_reason: str | None = None) -> dict:
    source = ("laiath/engines.toml default engine path, rewritten per target_os as "
              f"laiath/crates/laiath-api/build_support/engines_manifest.rs (target_os from {os_origin})")
    if target_os is None:
        return unknown(source, os_reason or "target OS unknown")
    try:
        import tomllib
    except ImportError:
        return unknown(source, "tomllib unavailable (python < 3.11): cannot parse laiath/engines.toml")
    manifest = REPO_ROOT / "laiath" / "engines.toml"
    if not manifest.is_file():
        return unknown(source, "laiath/engines.toml not found")
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        default = data["default"]
        path = data["engines"][default]["path"]
        if not isinstance(default, str) or not isinstance(path, str) or not path:
            raise TypeError("default/path not strings")
    except (OSError, ValueError, KeyError, TypeError) as e:
        return unknown(source, f"laiath/engines.toml unparseable or no default engine path: {type(e).__name__}: {e}")
    library = rewrite_library(path, target_os)
    value = {"manifest": "laiath/engines.toml", "default": default, "library": library, "target_os": target_os,
             "beside_exe": "laiath/target/release/", "build": list(ENGINE_BUILD)}
    summary = (f"laiath-api loads {library} from laiath/target/release/ (target {target_os}); "
               f"build: {ENGINE_BUILD[0]}")
    return known(summary, source, value)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def _probe(exec_wrapper: str, timeout: float, what: str = "exec") -> tuple[dict | None, str | None]:
    """Run the one command through `exec_wrapper`: (parsed output, None) or (None, why it failed)."""
    rc, out = run_gpu(compose_shell_cmd(exec_wrapper, build_gpu_command()), timeout)
    if rc == 0:
        return parse_gpu_output(out), None
    last = next((ln.strip() for ln in reversed(out.splitlines()) if ln.strip()), "")
    why = f" (timeout after {timeout:g}s)" if rc == 124 else ""
    return None, f"{what} rc={rc}{why}: {last}"[:300]


def collect(exec_wrapper: str | None, timeout: float, env: dict) -> tuple[dict, dict, dict]:
    """Return (facts, target, fields): `fields[fact_id]` = [(field, "known"|"unknown", text)] of the machine facts."""
    gpu = None
    no_gpu_reason = None
    if not exec_wrapper:
        no_gpu_reason = "LAIATH_GPU_EXEC unset; no GPU target in this run"
    else:
        gpu, no_gpu_reason = _probe(exec_wrapper, timeout)
    # `local_host`: the generator box read by the same command; exec `local` already is that run (no second probe)
    if exec_wrapper == "local":
        local_gpu, local_reason = gpu, no_gpu_reason
    else:
        local_gpu, local_reason = _probe("local", timeout, "local exec")
    device = fact_device(gpu, no_gpu_reason, exec_wrapper)
    if not exec_wrapper:
        target_os, os_origin = host_target_os(), "the generator host (no GPU exec configured)"
        os_reason = "target OS unknown: generator host OS unreadable (platform.system() empty)"
    else:
        os_origin = "uname -s on the GPU target"
        target_os = normalize_os(gpu["os"]) if gpu else None
        os_reason = (f"target OS unknown: {no_gpu_reason}" if gpu is None
                     else "target OS unknown: exec output has no MF-OS line")
    facts = {
        "device": device,
        "memory_check": fact_memory_check(),
        "memory_reading": fact_memory_reading(gpu, no_gpu_reason, device),
        "helpers": fact_helpers(env, gpu, target_os if exec_wrapper else None, no_gpu_reason),
        "engine": fact_engine(target_os, os_origin, os_reason),
    }
    fields: dict = {}
    facts["gpu"], fields["gpu"] = fact_gpu(gpu, no_gpu_reason, device)
    facts["gpu_memory"], fields["gpu_memory"] = fact_gpu_memory(gpu, no_gpu_reason, device)
    facts["host"], fields["host"] = fact_host(gpu, no_gpu_reason)
    facts["pages_limit"], fields["pages_limit"] = fact_pages_limit(gpu, no_gpu_reason)
    facts["local_host"], fields["local_host"] = fact_host(local_gpu, local_reason, local=True)
    target = {"machine": env.get("LAIATH_GPU_MACHINE") or None, "exec": exec_wrapper or None}
    return facts, target, fields


def resolve_task_dir(arg: str) -> Path:
    p = Path(arg)
    return p if p.is_absolute() else REPO_ROOT / p


def _default_local_exec(task_dir: Path) -> str | None:
    """Return 'local' when declared platform inputs on task_dir (or its epic parent) are non-empty and all local."""
    dirs = [task_dir]
    try:
        td = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        parent_id = td.get("parent") if isinstance(td, dict) else None
        if isinstance(parent_id, str) and parent_id.strip():
            pdir = task_dir.parent / parent_id.strip()
            if pdir.is_dir() and pdir != task_dir:
                dirs.append(pdir)
    except (OSError, ValueError):
        pass
    for d in dirs:
        for rel in ("platforms-input.json", "scope/scope.json"):
            fp = d / rel
            if not fp.is_file():
                continue
            try:
                doc = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rows = doc.get("platforms") if isinstance(doc, dict) else (doc if isinstance(doc, list) else None)
            if not isinstance(rows, list) or not rows:
                continue
            kinds: list[str] = []
            for row in rows:
                if not isinstance(row, dict):
                    kinds = []
                    break
                et = row.get("exec_target")
                if et == "local":
                    kinds.append("local")
                elif isinstance(et, dict) and isinstance(et.get("kind"), str) and et["kind"]:
                    kinds.append(et["kind"])
                else:
                    kinds = []
                    break
            if kinds and all(k == "local" for k in kinds):
                return "local"
            if kinds:
                return None
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="machine_facts.py", description="Write <task>/scope/machine-facts.json.")
    ap.add_argument("task_dir", nargs="?", help="task dir (default --out = <task-dir>/scope/machine-facts.json)")
    ap.add_argument("--out", help="output path (required without <task-dir>)")
    ap.add_argument("--path-export", action="store_true",
                    help="print the `export PATH=...` line for the toolchain dirs a non-login shell lacks, then exit")
    ap.add_argument("--exec", dest="exec_wrapper", help="GPU EXEC wrapper or 'local' (default $LAIATH_GPU_EXEC, else <task>/gpu-target.json)")
    ap.add_argument("--gpu-timeout", type=float, default=DEFAULT_GPU_TIMEOUT,
                    help=f"seconds bound for the one GPU command (default {DEFAULT_GPU_TIMEOUT:g})")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2
    if args.path_export:
        line = path_export()
        if line:
            print(line)
        return 0
    if not args.task_dir and not args.out:
        print("machine_facts.py: pass <task-dir> and/or --out", file=sys.stderr)
        return 2
    task_dir = resolve_task_dir(args.task_dir) if args.task_dir else None
    out_path = Path(args.out) if args.out else task_dir / "scope" / "machine-facts.json"
    env = dict(os.environ)
    exec_wrapper = args.exec_wrapper if args.exec_wrapper is not None else (env.get("LAIATH_GPU_EXEC") or None)
    exec_wrapper = exec_wrapper or None
    if exec_wrapper is None and args.exec_wrapper is None and task_dir is not None:
        import gpu_target
        exec_wrapper = gpu_target.recorded(task_dir).get("LAIATH_GPU_EXEC") or None
    if exec_wrapper is None and task_dir is not None:
        exec_wrapper = _default_local_exec(task_dir)

    facts, target, fields = collect(exec_wrapper, args.gpu_timeout, env)
    doc = {"schema": SCHEMA, "task": task_dir.name if task_dir else None, "generated_at": _now(),
           "generator": GENERATOR, "target": target, "coreutils_flavor": probe_coreutils_flavor(),
           "facts": {k: facts[k] for k in FACT_IDS}}
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
    except OSError as e:
        print(f"machine_facts.py: cannot write {out_path}: {e}", file=sys.stderr)
        try:
            tmp.unlink()
        except OSError:
            pass
        return 1
    for fid in FACT_IDS:
        f = facts[fid]
        print(f"MACHINE-FACT {fid} {f['status']} {f['summary']}")
    for fid, rows in fields.items():
        for field, status, text in rows:
            print(f"MACHINE-FIELD {fid}.{field} {status} {one_line(text)}")
    print(f"MACHINE-FACTS-WRITTEN {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
