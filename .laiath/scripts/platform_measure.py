#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Device-query part of platform_measure: parse `sycl-ls --verbose` text into a scope.json
`platforms[]` entry (source: tool). Fields whose key is missing stay absent (never zero).
The bandwidth/compute microbenchmark is a separate kernel-design-impl item, not here.

Usage: platform_measure.py --id ID --kind iGFX|dGFX [--input FILE] [--device N]
Prints one JSON object. Exit 2 when no GPU device block is found or sycl-ls is unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oneapi_env  # noqa: E402

TIERS = {"iGFX": 2, "dGFX": 3}  # offload tiers derived from kind (single source)
PLATFORMS_DIR = Path(__file__).resolve().parents[1] / "platforms"  # == platform_profile.DEFAULT_PLATFORMS_DIR

_KV = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _()/-]*?)\s*:\s*(.*?)\s*$")
_UNITS = {"b": 1, "kb": 1 << 10, "mb": 1 << 20, "gb": 1 << 30, "tb": 1 << 40}


def split_devices(text: str) -> list[dict]:
    """Return one {key_lower: value} dict per `Device [#n]:` block."""
    devs, cur = [], None
    for line in text.splitlines():
        if re.match(r"^\s*Device \[#\d+\]:", line):
            cur = {}
            devs.append(cur)
            continue
        if re.match(r"^\s*Platform \[#\d+\]:", line):
            cur = None
            continue
        m = _KV.match(line)
        # ONEAPI_DEVICE_SELECTOR-filtered output (oneAPI 2026.1) omits the `Device [#n]:` line: a `Type` key starts a block
        if m and m.group(1).lower() == "type" and (cur is None or "type" in cur):
            cur = {}
            devs.append(cur)
        if cur is not None and m and m.group(1).lower() not in cur:
            cur[m.group(1).lower()] = m.group(2)
    return devs


def local_env(tgt):
    """os.environ when the target runs sycl-ls in this process's environment, else None (a remote shell has its own)."""
    return os.environ if getattr(tgt, "is_local", False) else None


def no_gpu_message(index: int, devs: list, env=os.environ) -> str:
    """The error text for a listing that has no gpu device #index; names the device types the listing did hold.
    A listing with no GPU at all, read from a shell whose `env` lacks SETVARS_COMPLETED, also names the cause the
    fix targets: the oneAPI environment is not loaded. env=None (remote target): no claim about its environment."""
    seen = sorted({d.get("type", "").lower() or "?" for d in devs})
    msg = "no gpu device #%d in sycl-ls output (device types seen: %s)" % (index, ", ".join(seen) or "none")
    if env is not None and "gpu" not in seen and not env.get("SETVARS_COMPLETED"):
        msg += "; oneAPI environment not loaded (SETVARS_COMPLETED unset): " + oneapi_env.ONEAPI_HINT
    return msg


def measuring_marker(platforms_dir, profile_id) -> Path:
    """The file `platform_profile.py measure` keeps while it runs: {pid, started_at}."""
    return Path(platforms_dir) / ("%s.measuring" % profile_id)


def pid_alive(pid: int) -> bool:
    """True when a process with this pid exists. Never signals it (os.kill(pid, 0) would terminate it on Windows)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def measure_marker_note(platforms_dir, profile_id) -> str:
    """An empty string when no readable marker; else "measure in flight since <t> (pid N): wait for it" while the pid lives, or
    "stale measure marker (pid N gone): re-run measure"."""
    try:
        d = json.loads(measuring_marker(platforms_dir, profile_id).read_text(encoding="utf-8"))
        pid, started = int(d["pid"]), str(d["started_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if pid_alive(pid):
        return "measure in flight since %s (pid %d): wait for it" % (started, pid)
    return "stale measure marker (pid %d gone): re-run measure" % pid


def _memory_gb(raw: str):
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)$", raw.strip())
    if not m:
        return None
    unit = m.group(2).lower() or "b"
    if unit not in _UNITS:
        return None
    gb = float(m.group(1)) * _UNITS[unit] / (1 << 30)
    return round(gb, 1) if gb > 0 else None


def build_entry(dev: dict, pid: str, kind: str) -> dict:
    entry = {"id": pid, "kind": kind, "offload_tiers": TIERS[kind], "source": "tool"}
    mem = dev.get("global memory size")
    if mem is not None and _memory_gb(mem) is not None:
        entry["memory_gb"] = _memory_gb(mem)
    eu = dev.get("max compute units")
    if eu is not None and eu.isdigit() and int(eu) > 0:
        entry["eu_count"] = int(eu)
    link = dev.get("pci express link") or dev.get("pcie link")
    if link:
        entry["pcie_link"] = link
    return entry


_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]*$")  # scope_validate platforms[].id pattern


def run_sycl_ls():
    """-> (text, None) or (None, error message): `sycl-ls --verbose` on this box, judged by exit code and stderr."""
    exe = oneapi_env.find_tool("sycl-ls")
    if exe is None:
        return None, str(oneapi_env.not_found_error())
    try:
        p = subprocess.run([exe, "--verbose"], capture_output=True, text=True, timeout=60)
        text = oneapi_env.check_sycl_ls(p.returncode, p.stdout, p.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, "sycl-ls unavailable: %s" % e
    except oneapi_env.SyclLsError as e:
        return None, str(e)
    note = oneapi_env.rc_note(p.returncode, p.stderr)
    if note:
        print(note, file=sys.stderr)
    return text, None


def _read_sycl_ls(input_path):
    """-> (text, None) or (None, error message)."""
    if input_path:
        return open(input_path, encoding="utf-8").read(), None
    return run_sycl_ls()


def _check_fingerprint(profile_id):
    """-> (rc, text): `platform_profile.py check-fingerprint <id>` on this box (rc 0 unchanged, 1 changed/untrusted, 2 env error)."""
    p = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "platform_profile.py"),
                        "check-fingerprint", profile_id],
                       capture_output=True, text=True, encoding="utf-8", timeout=120)
    return p.returncode, (p.stdout + p.stderr).strip()


def _fingerprint_line(pid, exec_kind) -> str:
    """Advisory line for an existing profile; never raises."""
    if exec_kind != "local":
        return "fingerprint: not checked (remote target)"
    try:
        rc, text = _check_fingerprint(pid)
    except Exception as e:  # advisory only: declare must still succeed
        return "fingerprint: check failed (rc ?): %s" % (str(e).splitlines() or [type(e).__name__])[0]
    lines = text.splitlines()
    if rc == 0:
        return "fingerprint: unchanged -> reuse the profile, skip platform_profile.py measure"
    if rc == 1:
        return ("fingerprint: changed or untrusted -> re-run platform_profile.py measure --id %s" % pid
                + "".join("\n" + l for l in lines[:3]))
    return "fingerprint: check failed (rc %s): %s" % (rc, lines[0] if lines else "")


def _decision_user_answer(d_id):
    """-> (answer text, None) or (None, error): the user's recorded answer of an escalated decision (`decide.py show`)."""
    p = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "decide.py"), "show", d_id],
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    if p.returncode != 0:
        return None, ((p.stdout + p.stderr).strip().splitlines() or ["decide.py show failed"])[0]
    m = re.search(r"```decision-json\n(.*?)\n```", p.stdout, re.S)
    try:
        d = json.loads(m.group(1)) if m else {}
    except ValueError:
        d = {}
    ans = str(d.get("user_answer") or "").strip() if isinstance(d, dict) else ""
    if not ans:
        return None, "decision %s has no recorded user answer (answer it with decide.py answer first)" % d_id
    return ans, None


def declare(argv) -> int:
    """`declare`: append/replace a platform row in <task>/platforms-input.json (never confirms)."""
    ap = argparse.ArgumentParser(prog="platform_measure.py declare")
    ap.add_argument("--task", required=True, help="task directory")
    ap.add_argument("--id", required=True)
    ap.add_argument("--os", required=True, choices=["linux", "windows"])
    ap.add_argument("--exec", dest="exec_target", required=True,
                    help="local | remote:<ref> (local ref is 'local')")
    ap.add_argument("--quote", help="verbatim user text naming the platform")
    ap.add_argument("--quote-from-decision", metavar="D-ID",
                    help="with --measure: the user's recorded answer to the resource-access question (decide.py answer) is the "
                         "quote, for a platform resolved from that answer or from the measured box instead of named by the user")
    ap.add_argument("--measure", action="store_true", help="merge the sycl-ls device query; row source becomes tool")
    ap.add_argument("--kind", choices=["iGFX", "dGFX"])
    ap.add_argument("--new-profile", action="store_true", help="id is a first-time platform (no profile in .laiath/platforms/ yet)")
    ap.add_argument("--input", help="file holding `sycl-ls --verbose` text (with --measure)")
    ap.add_argument("--device", type=int, default=0, help="index among gpu devices (with --measure)")
    a = ap.parse_args(argv)

    def fail(msg):
        print("platform_measure declare: " + msg, file=sys.stderr)
        return 2

    if not _SLUG.match(a.id):
        return fail("id %r is not a slug (^[a-z0-9][a-z0-9_-]*$)" % a.id)
    kind, _, ref = a.exec_target.partition(":")
    if kind == "local":
        ref = ref or "local"
    elif kind != "remote" or not ref:
        return fail("--exec must be 'local' or 'remote:<ref>'")
    quote, decision = a.quote, None
    if a.quote_from_decision:
        if a.quote is not None:
            return fail("give --quote or --quote-from-decision, not both")
        if not a.measure:
            return fail("--quote-from-decision needs --measure (a user-sourced row needs the user's own words in --quote)")
        quote, err = _decision_user_answer(a.quote_from_decision.strip().lower())
        if err:
            return fail(err)
        decision = a.quote_from_decision.strip().lower()
    elif quote is None:
        return fail("give --quote (verbatim user text naming the platform) or, with --measure, --quote-from-decision <d-id>")
    if not quote.strip():
        return fail("--quote must be non-empty")
    row = {"id": a.id, "os": a.os, "exec_target": {"kind": kind, "ref": ref},
           "source": "user", "user_quote": quote}
    if decision:
        row["quote_decision"] = decision
    if a.measure:
        if a.kind is None:
            return fail("--measure needs --kind")
        text, err = _read_sycl_ls(a.input)
        if err:
            return fail(err)
        gpus = [d for d in split_devices(text) if d.get("type", "").lower() == "gpu"]
        if a.device >= len(gpus):
            return fail(no_gpu_message(a.device, split_devices(text)))
        row = {**build_entry(gpus[a.device], a.id, a.kind), **row, "source": "tool"}
    path = os.path.join(a.task, "platforms-input.json")
    ids = sorted(f.stem for f in PLATFORMS_DIR.glob("*.json")) if PLATFORMS_DIR.is_dir() else []
    if a.id in ids:
        print("profile: existing", file=sys.stderr)
        print(_fingerprint_line(a.id, kind), file=sys.stderr)
    elif ids and not a.new_profile:
        print("existing profiles: " + ", ".join(ids), file=sys.stderr)
        return fail("id %r matches no profile in .laiath/platforms/; reuse one or pass --new-profile" % a.id)
    else:
        print("profile: new", file=sys.stderr)
    rows = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            return fail("%s is not a JSON array" % path)
    rows = [r for r in rows if not (isinstance(r, dict) and r.get("id") == a.id)] + [row]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(json.dumps(row))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "declare":
        return declare(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--id", required=True)
    ap.add_argument("--kind", required=True, choices=["iGFX", "dGFX"])
    ap.add_argument("--input", help="file holding `sycl-ls --verbose` text (default: run sycl-ls)")
    ap.add_argument("--device", type=int, default=0, help="index among gpu devices")
    a = ap.parse_args(argv)
    text, err = _read_sycl_ls(a.input)
    if err:
        print("platform_measure: %s" % err, file=sys.stderr)
        return 2
    devs = split_devices(text)
    gpus = [d for d in devs if d.get("type", "").lower() == "gpu"]
    if a.device >= len(gpus):
        print("platform_measure: %s" % no_gpu_message(a.device, devs), file=sys.stderr)
        return 2
    print(json.dumps(build_entry(gpus[a.device], a.id, a.kind)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
