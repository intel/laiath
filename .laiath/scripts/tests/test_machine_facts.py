# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for machine_facts.py (laiath.machine-facts/v1 generator). No test touches a GPU.

The GPU command output is injected: either `run_gpu` is monkeypatched to return recorded MF-* lines, or a fake
wrapper script (`sh <script> '<cmd>'`) prints them. The sleeping wrapper is bounded by `sleep 30` and killed by
--gpu-timeout 1.
"""
from __future__ import annotations

import base64
import inspect
import io
import json
import os
import re
import shlex
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import machine_facts  # noqa: E402
import validation_status  # noqa: E402,F401  (pre-import: its first import under redirect_stdout breaks common/__init__ stream rewrap on win32)

FACT_IDS = ["device", "memory_check", "memory_reading", "helpers", "engine", "gpu", "gpu_memory", "host",
            "pages_limit", "local_host"]
FIELD_IDS = [f"{fid}.{field}" for fid, fields in (
    ("gpu", ("model", "driver", "l0_api", "memory_kind", "total_memory", "pci_id")),
    ("gpu_memory", ("type", "bus_width", "channels", "max_bandwidth")),
    ("host", ("os", "kernel", "cpu", "ram", "cpu_flags", "cores")),
    ("pages_limit", ("pages", "page_size")),
    ("local_host", ("os", "kernel", "cpu", "ram", "cpu_flags", "cores", "devices"))) for field in fields]
NF, NFIELD = len(FACT_IDS), len(FIELD_IDS)  # fact lines, then field lines, then MACHINE-FACTS-WRITTEN
REMOTE_FIELD_IDS = [f for f in FIELD_IDS if not f.startswith("local_host.")]
SYCL0 = "MF-SYCL [level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Arc(TM) B70"
MEM0 = "MF-MEM MEM 0 loc=device free=1000 size=2000"
MEM24 = "MF-MEM MEM 0 loc=device free=1 size=25769803776"  # 24 GiB
GIB = 1 << 30


def hw(*rows):
    """Recorded `HW ...` / `HW-ERR ...` reader lines, as the shell loop prefixes them."""
    return [f"MF-MEM {r}" for r in rows]


UA = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"  # the Sysman device 0's core.uuid
UB = "f9e8d7c6b5a4938271605f4e3d2c1b0a"
UC = "00112233445566778899aabbccddeeff"
HW_GOOD = hw("HW 0 name Intel(R) Arc(TM) B70 Graphics", "HW 0 model Intel(R) Graphics [0xe223]",
             "HW 0 driver 1.6.32224", "HW 0 integrated 0", "HW 0 uuid " + UA, "HW 0 mem0.type 17",
             "HW 0 mem0.bus_width 192", "HW 0 mem0.channels 8", "HW 0 mem0.max_bw 456000000000",
             "HW - drv0.api 1.13", "HW - drv0.core_driver 100663296", "HW - drv0.gpu0 " + UA)
FLAGS_GOOD = "flagA flagB flagC"  # neutral names: the generator never interprets a flag
HOST_GOOD = ["MF-OSREL Ubuntu 26.04 LTS", "MF-KREL 6.14.0-generic", "MF-CPU Intel(R) Core(TM) Ultra 9 285K",
             f"MF-CPUFLAGS {FLAGS_GOOD}", "MF-NCPU 16", "MF-RAM 33554432", "MF-CTR 0", "MF-PGSZ 4096",
             "MF-PGLIM 25165824", "MF-PCI 0x8086:0xe223"]
BASE = ["MF-SEL level_zero:0", "MF-OS Linux", MEM24] + HW_GOOD + HOST_GOOD


def swap(lines, prefix, *new):
    """BASE-like lines without those starting with `prefix`, plus `new`."""
    return [ln for ln in lines if not ln.startswith(prefix)] + list(new)


REAL_RUN_GPU = machine_facts.run_gpu


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE", "LAIATH_HOST_HELPERS", "REMOTE_CLIENT_INFO"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def no_local_probe(monkeypatch):
    """`local_host` runs the one command on the generator box: no test runs it for real (fake_gpu / wrapper_only
    replace this stub when a test injects output)."""
    monkeypatch.setattr(machine_facts, "run_gpu", lambda shell_cmd, timeout: (127, "local probe disabled in test"))


def wrapper_only(monkeypatch, exec_arg):
    """The real run_gpu for the configured wrapper command; the local probe of `local_host` stays disabled."""
    monkeypatch.setattr(machine_facts, "run_gpu", lambda c, t: REAL_RUN_GPU(c, t) if c.startswith(exec_arg)
                        else (127, "local probe disabled in test"))


def run_cli(argv):
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        rc = machine_facts.main(argv)
    return rc, buf_out.getvalue(), buf_err.getvalue()


def fake_gpu(monkeypatch, out, rc=0):
    """Replace the GPU run with recorded output; returns the list of (shell_cmd, timeout) calls."""
    calls = []

    def _run(shell_cmd, timeout):
        calls.append((shell_cmd, timeout))
        return rc, out

    monkeypatch.setattr(machine_facts, "run_gpu", _run)
    return calls


def facts_for(tmp_path, monkeypatch, lines=None, rc=0, extra=None, exec_arg="fake-wrapper"):
    """Run main with injected GPU output (lines=None -> no exec). Returns the parsed facts dict."""
    argv = ["--out", str(tmp_path / "mf.json")]
    if lines is not None:
        fake_gpu(monkeypatch, "\n".join(lines) + "\n", rc=rc)
        argv += ["--exec", exec_arg]
    rc_main, out, err = run_cli(argv + (extra or []))
    assert rc_main == 0, err
    return json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))["facts"]


def cli_stdout(tmp_path, monkeypatch, lines=None):
    """main's stdout lines for injected GPU output (lines=None -> no exec)."""
    argv = ["--out", str(tmp_path / "mf.json")]
    if lines is not None:
        fake_gpu(monkeypatch, "\n".join(lines) + "\n")
        argv += ["--exec", "fake-wrapper"]
    rc, out, err = run_cli(argv)
    assert rc == 0, err
    return out.splitlines()


def assert_invariants(fact):
    assert fact["source"]
    assert "\n" not in fact["summary"] and "|" not in fact["summary"] and len(fact["summary"]) <= 160
    if fact["status"] == "unknown":
        assert fact["value"] is None
        assert isinstance(fact["reason"], str) and fact["reason"]
        assert fact["summary"].startswith("unknown: ")
    else:
        assert fact["status"] == "known"
        assert isinstance(fact["value"], dict) and fact["reason"] is None


def make_wrapper(tmp_path, body, name="wrapper.sh"):
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
    return f"sh {shlex.quote(p.as_posix())}"


def test_device_selector_index_not_host_device(tmp_path, monkeypatch):
    monkeypatch.setenv("REMOTE_CLIENT_INFO", "container=lnx host_gpu=device 1")
    facts = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux", MEM0])
    dev = facts["device"]
    assert dev["status"] == "known"
    assert dev["value"]["index"] == 0 and dev["value"]["l0_index"] == 0
    assert dev["value"]["selector"] == "level_zero:0"
    assert "REMOTE_CLIENT_INFO" in dev["value"]["note"]
    assert "(source selector, raw selector level_zero:0)" in dev["summary"]
    assert dev["summary"].startswith("set ONEAPI_DEVICE_SELECTOR=level_zero:0; laiath-api --device/LAIATH_GPU 0")


def test_device_selector_post_filter_index(tmp_path, monkeypatch):
    # numeric selector wins: level_zero:1 + one post-filter line numbered 0 -> index 0, l0_index 1
    dev = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:1", SYCL0])["device"]
    assert dev["status"] == "known"
    assert dev["value"]["index"] == 0 and dev["value"]["l0_index"] == 1
    assert "level_zero:1" in dev["summary"] and "LAIATH_GPU 0" in dev["summary"]
    assert dev["value"]["visible"] and dev["value"]["visible"][0].startswith("[level_zero:gpu][level_zero:0]")

    # non-numeric / unset selector: exactly one level_zero:gpu line -> sycl-ls branch
    for sel in ("level_zero:gpu", "__unset__"):
        dev = facts_for(tmp_path, monkeypatch, [f"MF-SEL {sel}", "MF-SYCL [level_zero:gpu][level_zero:2] x"])["device"]
        assert dev["status"] == "known" and dev["value"]["index"] == 0 and dev["value"]["l0_index"] == 2
        assert "source sycl-ls" in dev["summary"]
        assert dev["value"]["selector"] == (None if sel == "__unset__" else sel)
        assert f"raw selector {'unset' if sel == '__unset__' else sel}" in dev["summary"]

    # two lines (or none) and no numeric selector -> unknown
    two = [SYCL0, "MF-SYCL [level_zero:gpu][level_zero:1] y"]
    for sel, lines in (("level_zero:gpu", two), ("__unset__", two), ("level_zero:gpu", [])):
        dev = facts_for(tmp_path, monkeypatch, [f"MF-SEL {sel}"] + lines)["device"]
        assert dev["status"] == "unknown" and dev["value"] is None
        assert f"{len(lines)} level_zero:gpu lines" in dev["reason"]


def test_unknown_never_guessed(tmp_path, monkeypatch):
    bad_two = ["MF-SEL __unset__", SYCL0, "MF-SYCL [level_zero:gpu][level_zero:1] y"]
    cases = [
        ("no-exec", None, 0, ("device", "memory_reading")),
        ("rc-nonzero", ["ssh: connection refused"], 255, ("device", "memory_reading", "engine")),
        ("two-lines", bad_two, 0, ("device", "memory_reading", "engine")),
        ("mem-err", ["MF-SEL level_zero:0", "MF-MEM MEM-ERR - zesInit not exported"], 0, ("memory_reading", "engine")),
    ]
    for label, lines, rc, expect_unknown in cases:
        facts = facts_for(tmp_path, monkeypatch, lines, rc=rc)
        for fid in FACT_IDS:
            assert_invariants(facts[fid])
        for fid in expect_unknown:
            assert facts[fid]["status"] == "unknown", (label, fid)
    # exec rc != 0 names the rc and the last output line
    facts = facts_for(tmp_path, monkeypatch, ["ssh: connection refused"], rc=255)
    assert facts["device"]["reason"] == "exec rc=255: ssh: connection refused"
    # no exec names the env var
    assert "LAIATH_GPU_EXEC unset" in facts_for(tmp_path, monkeypatch)["device"]["reason"]
    # engine target_os is never taken from the generator host when an exec is configured
    with monkeypatch.context() as mp:
        mp.setattr(machine_facts.platform, "system", lambda: "Windows")
        e = facts_for(tmp_path, mp, ["ssh: connection refused"], rc=255)["engine"]
    assert e["status"] == "unknown" and e["value"] is None
    assert e["reason"].startswith("target OS unknown: exec rc=")
    assert "laiath_engine.dll" not in e["summary"]
    assert_invariants(e)
    # no exec and an unreadable generator host OS -> unknown
    with monkeypatch.context() as mp:
        mp.setattr(machine_facts.platform, "system", lambda: "")
        e = facts_for(tmp_path, mp)["engine"]
    assert e["status"] == "unknown" and e["value"] is None
    assert "generator host OS unreadable" in e["reason"]
    assert_invariants(e)
    # helpers unset / unparseable
    assert facts_for(tmp_path, monkeypatch)["helpers"]["status"] == "unknown"
    monkeypatch.setenv("LAIATH_HOST_HELPERS", "garbage line")
    h = facts_for(tmp_path, monkeypatch)["helpers"]
    assert h["status"] == "unknown" and "unparseable" in h["reason"]
    # missing engines.toml
    monkeypatch.setattr(machine_facts, "REPO_ROOT", tmp_path / "no-repo")
    e = facts_for(tmp_path, monkeypatch)["engine"]
    assert e["status"] == "unknown" and "engines.toml" in e["reason"] and e["value"] is None
    assert_invariants(e)


def test_exec_timeout_unknown(tmp_path, monkeypatch):
    exec_arg = make_wrapper(tmp_path, "sleep 30\n", "sleeper.sh")  # hard bound: sleep 30, killed after 1 s
    wrapper_only(monkeypatch, exec_arg)
    rc, out, err = run_cli(["--out", str(tmp_path / "mf.json"), "--exec", exec_arg, "--gpu-timeout", "1"])
    assert rc == 0, err
    facts = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))["facts"]
    for fid in ("device", "memory_reading", "engine"):
        f = facts[fid]
        assert f["status"] == "unknown" and f["value"] is None
        assert "timeout" in f["reason"] and "rc=124" in f["reason"]
    assert "MACHINE-FACT device unknown unknown: exec rc=124" in out


def test_default_out_under_scope(tmp_path):
    task = tmp_path / "10-26-demo-task"
    task.mkdir()
    rc, out, err = run_cli([str(task)])
    assert rc == 0, err
    target = task / "scope" / "machine-facts.json"
    assert target.is_file()
    assert not list((task / "scope").glob("*.tmp"))
    doc = json.loads(target.read_text(encoding="utf-8"))
    assert doc["task"] == "10-26-demo-task"
    lines = out.splitlines()
    assert [ln.split()[1] for ln in lines[:NF]] == FACT_IDS
    assert all(ln.startswith("MACHINE-FACT ") for ln in lines[:NF])
    assert [ln.split()[1] for ln in lines[NF:NF + NFIELD]] == FIELD_IDS
    assert lines[NF + NFIELD] == f"MACHINE-FACTS-WRITTEN {target}" and len(lines) == NF + NFIELD + 1
    # neither task dir nor --out is a usage error
    assert run_cli([])[0] == 2
    # --out without a task dir: task is null
    rc, _, _ = run_cli(["--out", str(tmp_path / "x" / "o.json")])
    assert rc == 0 and json.loads((tmp_path / "x" / "o.json").read_text(encoding="utf-8"))["task"] is None


def test_memory_modules_location(tmp_path, monkeypatch):
    sel = "MF-SEL level_zero:0"
    # MEM-ERR for the device -> unknown, that line verbatim as reason
    m = facts_for(tmp_path, monkeypatch, [sel, "MF-MEM MEM-ERR 0 no memory module"])["memory_reading"]
    assert m["status"] == "unknown" and m["value"] is None
    assert m["reason"] == "MEM-ERR 0 no memory module"
    assert m["summary"] == "unknown: MEM-ERR 0 no memory module"
    # whole-run MEM-ERR (`-`) also applies
    m = facts_for(tmp_path, monkeypatch, [sel, "MF-MEM MEM-ERR - zesInit not exported"])["memory_reading"]
    assert m["status"] == "unknown" and m["reason"] == "MEM-ERR - zesInit not exported"
    # loc=system -> location in value and the shared-RAM marker in the summary
    m = facts_for(tmp_path, monkeypatch, [sel, "MF-MEM MEM 0 loc=system free=5 size=9"])["memory_reading"]
    assert m["status"] == "known" and m["value"]["location"] == "system"
    assert "(shared host RAM)" in m["summary"] and "loc=system free=5 size=9" in m["summary"]
    # two MEM lines -> the one whose i == l0_index
    m = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:1", "MF-MEM MEM 0 loc=device free=1 size=2",
                                          "MF-MEM MEM 1 loc=device free=30 size=40"])["memory_reading"]
    assert m["status"] == "known" and m["value"]["l0_index"] == 1
    assert m["value"]["free_bytes"] == 30 and m["value"]["size_bytes"] == 40
    # one MEM line -> known, loc=device has no shared-RAM marker
    m = facts_for(tmp_path, monkeypatch, [sel, MEM0])["memory_reading"]
    assert m["status"] == "known" and m["value"]["location"] == "device"
    assert "shared host RAM" not in m["summary"]
    assert m["summary"].startswith("scope-time reading; varies at runtime; L0 device 0 loc=device free=1000 size=2000")
    assert m["value"]["read_at"]
    # size 0, or no line for the device, or device unknown -> unknown (never a known 0/0)
    m = facts_for(tmp_path, monkeypatch, [sel, "MF-MEM MEM 0 loc=device free=0 size=0"])["memory_reading"]
    assert m["status"] == "unknown" and "size_bytes 0" in m["reason"]
    m = facts_for(tmp_path, monkeypatch, [sel, "MF-MEM MEM 1 loc=device free=1 size=2"])["memory_reading"]
    assert m["status"] == "unknown" and "L0 device 0" in m["reason"]
    m = facts_for(tmp_path, monkeypatch, ["MF-SEL __unset__", MEM0])["memory_reading"]
    assert m["status"] == "unknown" and "device unknown" in m["reason"]
    # the memory_check fact is static and always known
    mc = facts_for(tmp_path, monkeypatch)["memory_check"]
    assert mc["status"] == "known" and mc["value"]["command"] == "python3 .laiath/scripts/gpu_free_mem.py"
    # the interpreter rule matches the GPU command's: python3, else python (PTL: python3 is a broken shim)
    assert mc["summary"] == ("free GPU memory check before laiath-api starts: python3 .laiath/scripts/gpu_free_mem.py "
                             "on the GPU target via $LAIATH_GPU_EXEC (python if python3 fails)")
    assert "<" not in mc["summary"]  # no format placeholders: the output format is value.prints
    assert mc["value"]["prints"].startswith("MEM <i> loc=<device|system> free=<bytes> size=<bytes>")
    assert mc["value"]["interpreter"].startswith("python3, or python when python3 does not run")
    assert "for p in python3 python" in machine_facts._MF_SCRIPT_MEM


@pytest.mark.parametrize("line,ok,missing", [
    ("HOST_HELPERS v=3 ok=pages-limit,gpu-reset missing=none", ["pages-limit", "gpu-reset"], {}),
    ("HOST_HELPERS v=3 ok=pages-limit missing=gpu-reset:no-sudo,x:y", ["pages-limit"], {"gpu-reset": "no-sudo", "x": "y"}),
    ("HOST_HELPERS v=3 ok=none missing=none", [], {}),
    ("HOST_HELPERS v=? ok=none missing=all:not-published", [], {"all": "not-published"}),
    ("HOST_HELPERS v=? ok=none missing=all:prep-error", [], {"all": "prep-error"}),
    ("HOST_HELPERS v=? ok=none missing=all:no-remote-client", [], {"all": "no-remote-client"}),
])
def test_helpers_line(tmp_path, monkeypatch, line, ok, missing):
    monkeypatch.setenv("LAIATH_HOST_HELPERS", line)
    h = facts_for(tmp_path, monkeypatch)["helpers"]
    assert_invariants(h)
    assert h["status"] == "known"
    v = h["value"]
    assert v["ok"] == ok and v["missing"] == missing and v["line"] == line
    assert v["probe"] == "ci" and v["ci_declaration"] == line
    assert v["call_form"] == "host-helper <name> <args> -- <cmd>" and v["missing_exit"] == 75
    assert v["origin"] == "CI declaration ($LAIATH_HOST_HELPERS)" and h["summary"].startswith("CI declaration: ")
    if "all" in missing:
        assert v["ok"] == [] and h["summary"] == f"CI declaration: no host helpers available (all: {missing['all']})"
    assert "LAIATH_HOST_HELPERS" in h["source"]


def test_helpers_unset_and_unparseable(tmp_path, monkeypatch):
    h = facts_for(tmp_path, monkeypatch)["helpers"]
    assert h["status"] == "unknown" and "unset" in h["reason"]
    for bad in ("HOST_HELPERS v=3 ok=a", "helpers: none", "HOST_HELPERS v=3 ok=a missing=b extra"):
        monkeypatch.setenv("LAIATH_HOST_HELPERS", bad)
        h = facts_for(tmp_path, monkeypatch)["helpers"]
        assert h["status"] == "unknown" and "unparseable" in h["reason"] and h["value"] is None


def test_engine_library_by_target_os(tmp_path, monkeypatch):
    for uname, library in (("Linux", "liblaiath_engine.so"), ("Darwin", "liblaiath_engine.dylib"),
                           ("MINGW64_NT-10.0-26200", "laiath_engine.dll")):
        e = facts_for(tmp_path, monkeypatch, ["MF-SEL __unset__", f"MF-OS {uname}"])["engine"]
        assert_invariants(e)
        assert e["status"] == "known", e
        assert e["value"]["library"] == library and e["value"]["default"] == "laiath"
        assert library in e["summary"] and e["value"]["manifest"] == "laiath/engines.toml"
        assert e["value"]["build"] and all(b.startswith("cd laiath && ") for b in e["value"]["build"])
        assert any("-p laiath-engine --features sycl,diagnostics" in b for b in e["value"]["build"])
    # rewrite rule: only `.dll` paths, dir kept
    assert machine_facts.rewrite_library("dir/x.dll", "linux") == "dir/libx.so"
    assert machine_facts.rewrite_library("x.so", "linux") == "x.so"
    assert machine_facts.rewrite_library("x.dll", "windows") == "x.dll"
    # no exec: target_os comes from the generator host
    e = facts_for(tmp_path, monkeypatch)["engine"]
    assert e["status"] == "known" and e["value"]["target_os"] == machine_facts.host_target_os()
    # manifest present but without a default engine path -> unknown
    root = tmp_path / "repo"
    (root / "laiath").mkdir(parents=True)
    (root / "laiath" / "engines.toml").write_text('default = "x"\n', encoding="utf-8")
    monkeypatch.setattr(machine_facts, "REPO_ROOT", root)
    e = facts_for(tmp_path, monkeypatch)["engine"]
    assert e["status"] == "unknown" and e["value"] is None and e["reason"]
    # missing engines.toml -> unknown
    monkeypatch.setattr(machine_facts, "REPO_ROOT", tmp_path / "empty")
    e = facts_for(tmp_path, monkeypatch)["engine"]
    assert e["status"] == "unknown" and "not found" in e["reason"]


def test_wrapper_composition(tmp_path, monkeypatch):
    cmd = machine_facts.build_gpu_command()
    assert cmd.startswith("sh -c 'eval \"$(echo ") and "\n" not in cmd and len(cmd) < 25000
    assert machine_facts.compose_shell_cmd("W", "a b") == "W 'a b'"
    assert machine_facts.compose_shell_cmd("local", "a b") == "a b"
    # `local` runs the raw command, a wrapper gets it shlex-quoted
    calls = fake_gpu(monkeypatch, "MF-SEL __unset__\n")
    assert run_cli(["--out", str(tmp_path / "l.json"), "--exec", "local"])[0] == 0
    assert calls[0][0] == cmd and len(calls[0][0]) < 25000
    assert len(calls) == 1  # exec `local` is the one local run: host and local_host share it
    assert json.loads((tmp_path / "l.json").read_text(encoding="utf-8"))["target"]["exec"] == "local"
    calls = fake_gpu(monkeypatch, "MF-SEL __unset__\n")
    assert run_cli(["--out", str(tmp_path / "w.json"), "--exec", "W"])[0] == 0
    assert calls[0][0] == f"W {shlex.quote(cmd)}" and len(calls[0][0]) < 25000
    assert calls[0][1] == machine_facts.DEFAULT_GPU_TIMEOUT == 120
    assert len(calls) == 2 and calls[1][0] == cmd  # the second run is the raw local probe of `local_host`
    # a real fake wrapper receives the command as one argument and its output is parsed
    log = tmp_path / "arg.log"
    fixture = tmp_path / "out.txt"
    fixture.write_text("MF-SEL level_zero:0\nMF-OS Linux\n" + MEM0 + "\n", encoding="utf-8")
    exec_arg = make_wrapper(tmp_path, f'printf %s "$1" > {shlex.quote(log.as_posix())}\n'
                                      f'cat {shlex.quote(fixture.as_posix())}\n', "echo.sh")
    wrapper_only(monkeypatch, exec_arg)
    rc, out, err = run_cli(["--out", str(tmp_path / "r.json"), "--exec", exec_arg])
    assert rc == 0, err
    assert log.read_text(encoding="utf-8") == cmd
    assert "MACHINE-FACT device known set ONEAPI_DEVICE_SELECTOR=level_zero:0" in out
    assert "MACHINE-FACT memory_reading known" in out


def test_exec_from_env_default(tmp_path, monkeypatch):
    fixture = tmp_path / "out.txt"
    fixture.write_text("MF-SEL level_zero:0\nMF-OS Linux\n" + MEM0 + "\n", encoding="utf-8")
    wrapper = make_wrapper(tmp_path, f'cat {shlex.quote(fixture.as_posix())}\n', "envw.sh")
    wrapper_only(monkeypatch, wrapper)
    monkeypatch.setenv("LAIATH_GPU_EXEC", wrapper)
    monkeypatch.setenv("LAIATH_GPU_MACHINE", "b70")
    rc, out, err = run_cli(["--out", str(tmp_path / "mf.json")])
    assert rc == 0, err
    doc = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))
    assert doc["target"] == {"machine": "b70", "exec": wrapper}
    assert doc["facts"]["device"]["status"] == "known"
    assert doc["facts"]["memory_reading"]["status"] == "known"
    # an explicit --exec overrides the env value
    calls = fake_gpu(monkeypatch, "MF-SEL __unset__\n")
    assert run_cli(["--out", str(tmp_path / "o.json"), "--exec", "other"])[0] == 0
    assert calls[0][0].startswith("other ")
    assert json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["target"]["exec"] == "other"


def test_schema_and_fact_order(tmp_path, monkeypatch):
    monkeypatch.setenv("LAIATH_HOST_HELPERS", "HOST_HELPERS v=1 ok=a missing=none")
    facts_for(tmp_path, monkeypatch, BASE)
    doc = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))
    assert doc["schema"] == "laiath.machine-facts/v1"
    assert doc["generator"] == ".laiath/scripts/machine_facts.py"
    assert doc["task"] is None and doc["generated_at"].endswith("Z")
    assert set(doc["target"]) == {"machine", "exec"}
    assert list(doc["facts"]) == FACT_IDS
    for fid in FACT_IDS:
        f = doc["facts"][fid]
        assert set(f) == {"status", "summary", "source", "reason", "value"}
        assert_invariants(f)
    assert all(doc["facts"][fid]["status"] == "known" for fid in FACT_IDS)
    assert not list(tmp_path.glob("*.tmp"))


def test_summary_pipe_replaced(tmp_path, monkeypatch):
    # selector and sycl-ls line contain `|`; the MEM-ERR reason does too
    lines = ["MF-SEL opencl:gpu|level_zero:gpu", "MF-SYCL [level_zero:gpu][level_zero:0] Intel | Arc | B70",
             "MF-MEM MEM-ERR 0 a|b"]
    facts = facts_for(tmp_path, monkeypatch, lines)
    for fid in FACT_IDS:
        assert "|" not in facts[fid]["summary"], fid
        assert_invariants(facts[fid])
    assert "opencl:gpu/level_zero:gpu" in facts["device"]["summary"]
    assert facts["memory_reading"]["summary"] == "unknown: MEM-ERR 0 a/b"
    assert machine_facts.one_line("a|b\nc") == "a/b c"
    assert len(machine_facts.one_line("x" * 500, 160)) == 160


# ---------------------------------------------------------------------------
# machine facts: gpu, gpu_memory, host, pages_limit
# ---------------------------------------------------------------------------

def gpu_lines(rows, mem=MEM24):
    return ["MF-SEL level_zero:0", "MF-OS Linux", mem, "MF-PCI 0x8086:0xe223"] + list(rows)


def gpu_for(tmp_path, monkeypatch, rows, mem=MEM24, fact="gpu"):
    return facts_for(tmp_path, monkeypatch, gpu_lines(rows, mem))[fact]


def host_for(tmp_path, monkeypatch, host_rows, os_line="MF-OS Linux", fact="host"):
    return facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", os_line] + list(host_rows))[fact]


def test_gpu_fact_fields(tmp_path, monkeypatch):
    parsed = machine_facts.parse_gpu_output("\n".join(BASE) + "\n")
    assert len(parsed["hw"]) == 12 and parsed["hw"][0].startswith("HW 0 name ")
    assert parsed["mem"] == ["MEM 0 loc=device free=1 size=25769803776"]  # MEM lines only; HW lines are separate
    g = gpu_for(tmp_path, monkeypatch, HW_GOOD)
    assert_invariants(g)
    assert g["value"] == {
        "l0_index": 0, "loc_mismatch": False, "model": "Intel(R) Arc(TM) B70 Graphics", "driver": "1.6.32224",
        "l0_api": "1.13", "memory_kind": "discrete", "total_memory_bytes": 24 * GIB, "pci_id": "8086:e223",
        "unknown_fields": {}}
    assert g["summary"] == ("Intel(R) Arc(TM) B70 Graphics; driver 1.6.32224; Level Zero 1.13; discrete; "
                            "24.0 GiB device memory")
    # model: empty core name -> modelName; both unusable -> unknown with both reasons
    no_name = swap(HW_GOOD, "MF-MEM HW 0 name", "MF-MEM HW 0 name")
    g = gpu_for(tmp_path, monkeypatch, no_name)
    assert g["value"]["model"] == "Intel(R) Graphics [0xe223]" and g["value"]["unknown_fields"] == {}
    g = gpu_for(tmp_path, monkeypatch, swap(no_name, "MF-MEM HW 0 model", "MF-MEM HW 0 model Unknown"))
    assert g["status"] == "known" and g["value"]["model"] is None
    assert "HW 0 name empty or unreadable" in g["value"]["unknown_fields"]["model"]
    assert 'HW 0 model is "unknown"' in g["value"]["unknown_fields"]["model"]
    assert "model unknown" in g["summary"]
    # driver: the literal "unknown" -> core driverVersion u32 (decimal and hex); both missing -> both reasons
    g = gpu_for(tmp_path, monkeypatch, swap(HW_GOOD, "MF-MEM HW 0 driver", "MF-MEM HW 0 driver unknown"))
    assert g["value"]["driver"] == "core driverVersion 100663296 (0x6000000)"
    assert "driver core driverVersion 100663296 (0x6000000)" in g["summary"]
    rows = [ln for ln in HW_GOOD if " driver " not in ln and "core_driver" not in ln]
    g = gpu_for(tmp_path, monkeypatch, rows)
    assert g["status"] == "known" and g["value"]["driver"] is None
    assert "HW 0 driver" in g["value"]["unknown_fields"]["driver"]
    assert "HW - drv0.core_driver" in g["value"]["unknown_fields"]["driver"]
    g = gpu_for(tmp_path, monkeypatch,
                swap(swap(HW_GOOD, "MF-MEM HW 0 driver", "MF-MEM HW 0 driver unknown"),
                     "MF-MEM HW - drv0.core_driver", "MF-MEM HW - drv0.core_driver abc"))
    assert g["value"]["unknown_fields"]["driver"].endswith("unparseable HW - drv0.core_driver: abc")
    # l0_api: a core HW-ERR line gives its reason, the other fields stay known
    core_err = [ln for ln in HW_GOOD if "HW - drv0" not in ln] + hw("HW-ERR - core zeInit rc=0x78000001")
    g = gpu_for(tmp_path, monkeypatch, core_err)
    assert g["status"] == "known" and g["value"]["l0_api"] is None
    assert g["value"]["unknown_fields"] == {"l0_api": "zeInit rc=0x78000001"}
    assert "Level Zero unknown" in g["summary"]
    # integrated 1 + Sysman loc=system -> UMA label, no mismatch
    uma = swap(HW_GOOD, "MF-MEM HW 0 integrated", "MF-MEM HW 0 integrated 1")
    g = gpu_for(tmp_path, monkeypatch, uma, mem="MF-MEM MEM 0 loc=system free=1 size=25769803776")
    assert g["value"]["memory_kind"] == "integrated (UMA)" and g["value"]["loc_mismatch"] is False
    assert g["summary"].endswith("integrated (UMA); 24.0 GiB shared system memory")
    # the flag decides; a disagreeing Sysman loc is noted and flagged
    g = gpu_for(tmp_path, monkeypatch, uma)
    assert g["value"]["loc_mismatch"] is True and g["value"]["total_memory_bytes"] == 24 * GIB
    assert g["summary"].endswith("24.0 GiB shared system memory (Sysman module loc=device)")
    g = gpu_for(tmp_path, monkeypatch, HW_GOOD, mem="MF-MEM MEM 0 loc=system free=1 size=25769803776")
    assert g["value"]["loc_mismatch"] is True
    assert g["summary"].endswith("24.0 GiB device memory (Sysman module loc=system)")
    # a MEM-ERR line is the total_memory reason
    g = gpu_for(tmp_path, monkeypatch, HW_GOOD, mem="MF-MEM MEM-ERR 0 no memory module")
    assert g["value"]["total_memory_bytes"] is None
    assert g["value"]["unknown_fields"] == {"total_memory": "MEM-ERR 0 no memory module"}
    # no HW lines and no sysfs PCI line at all -> unknown, value null, the reasons joined
    g = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux", MEM24])["gpu"]
    assert_invariants(g)
    assert g["status"] == "unknown" and g["reason"].startswith("model: exec output has no HW 0 name")
    assert "total_memory: UMA flag unknown" in g["reason"]
    # device unknown / no exec -> the fact-level cause
    two = ["MF-SEL __unset__", SYCL0, "MF-SYCL [level_zero:gpu][level_zero:1] y"] + HW_GOOD
    g = facts_for(tmp_path, monkeypatch, two)["gpu"]
    assert g["status"] == "unknown" and g["reason"] == "device unknown: cannot pick the Level Zero device"
    assert "LAIATH_GPU_EXEC unset" in facts_for(tmp_path, monkeypatch)["gpu"]["reason"]


def _owner_rows(uuid_row, *drivers, extra=()):
    """HW_GOOD without its uuid / drv lines (driver string "unknown": the core_driver fallback is read) plus
    `uuid_row` and, per driver (api, core_driver, [gpu uuids]), its drv<d> lines; an api starting with
    "HW-ERR " becomes that HW-ERR line."""
    rows = [ln for ln in HW_GOOD if "HW 0 uuid" not in ln and "HW - drv" not in ln and "HW 0 driver" not in ln]
    rows += hw("HW 0 driver unknown", *([uuid_row] if uuid_row else []))
    for d, (api, cd, gpus) in enumerate(drivers):
        rows += hw(f"HW-ERR - drv{d}.api {api[7:]}" if api.startswith("HW-ERR ") else f"HW - drv{d}.api {api}",
                   f"HW - drv{d}.core_driver {cd}",
                   *[f"HW - drv{d}.gpu{k} {u}" for k, u in enumerate(gpus)])
    return rows + hw(*extra)


def _no(reason_part):
    return ("unknown", reason_part)


_ZERO = _no("Sysman core.uuid all zero (not reported by the driver)")
_NOUUID = _no("exec output has no HW 0 uuid")
_CORE = _no("zeInit rc=0x78000001")
_PHASE = _no("reader --hw phase failed: RuntimeError: boom")
_NOMATCH = _no(f"no core GPU device has UUID {UA} (2 ")
_FAILED = _no("; 1 device reads failed: zeDeviceGetProperties rc=0x78000003")
_T27A = _no(f"no core GPU device has UUID {UA} (1 core drivers with a GPU device); "
            "1 device reads failed: zeDeviceGetProperties rc=0x78000003")
_T27C = _no(f"no core GPU device has UUID {UA} (0 core drivers with a GPU device)")


@pytest.mark.parametrize(
    "rows, api, driver",
    [
        # the device's UUID is in drv1 while drv0 has another GPU with a different api: drv1's values
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, [UA])),
         "1.14", "core driverVersion 222 (0xde)"),
        # the same UUID in two drivers, equal values: known
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UA]), ("1.13", 111, [UA])),
         "1.13", "core driverVersion 111 (0x6f)"),
        # the same UUID in two drivers, different values: unknown naming both drivers and both values
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UA]), ("1.14", 222, [UA])),
         _no("core drivers drv0,drv1 hold the device and report different api: 1.13, 1.14"),
         _no("core drivers drv0,drv1 hold the device and report different core_driver: 111, 222")),
        # no UUID match with one GPU driver: that driver (the only one with a GPU device)
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, [])),
         "1.13", "core driverVersion 111 (0x6f)"),
        # no UUID match with two GPU drivers: unknown naming the UUID; failed device reads are counted
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, [UC])), _NOMATCH, _NOMATCH),
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, [UC]),
                     extra=("HW-ERR - drv1.gpu1 zeDeviceGetProperties rc=0x78000003",)), _FAILED, _FAILED),
        # 3b blocked by a failed device read on another driver: unknown, the failed reads are counted
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, []),
                     extra=("HW-ERR - drv1.gpu0 zeDeviceGetProperties rc=0x78000003",)), _T27A, _T27A),
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, []),
                     extra=("HW-ERR - drv1.devices zeDeviceGet rc=0x78000005",)),
         _no(f"no core GPU device has UUID {UA} (1 core drivers with a GPU device); "
             "1 device reads failed: zeDeviceGet rc=0x78000005"),
         _no(f"no core GPU device has UUID {UA} (1 core drivers with a GPU device); "
             "1 device reads failed: zeDeviceGet rc=0x78000005")),
        # a failed read on the only GPU driver itself does not block 3b
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), ("1.14", 222, []),
                     extra=("HW-ERR - drv0.gpu1 zeDeviceGetProperties rc=0x78000003",)),
         "1.13", "core driverVersion 111 (0x6f)"),
        # 3a beats 3b: the --hw phase failed
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [UB]), extra=("HW-ERR - hw RuntimeError: boom",)),
         _PHASE, _PHASE),
        # no drv line at all (3c with 0 drivers) and a driver without a GPU line
        (_owner_rows("HW 0 uuid " + UA), _T27C, _T27C),
        (_owner_rows("HW 0 uuid " + UA, ("1.13", 111, [])), _T27C, _T27C),
        # all-zero UUID: not reported by the driver
        (_owner_rows("HW 0 uuid " + "0" * 32, ("1.13", 111, [UA])), _ZERO, _ZERO),
        # missing uuid line
        (_owner_rows(None, ("1.13", 111, [UA])), _NOUUID, _NOUUID),
        # HW-ERR - core: its reason (no drv lines exist)
        (_owner_rows("HW 0 uuid " + UA, extra=("HW-ERR - core zeInit rc=0x78000001",)), _CORE, _CORE),
        # a holder's own HW-ERR line is that field's reason
        (_owner_rows("HW 0 uuid " + UA, ("HW-ERR zeDriverGetApiVersion rc=0x78000002", 111, [UA])),
         _no("zeDriverGetApiVersion rc=0x78000002"), "core driverVersion 111 (0x6f)"),
        # the --hw phase failed after the device lines: no drv lines, the phase reason
        (_owner_rows("HW 0 uuid " + UA, extra=("HW-ERR - hw RuntimeError: boom",)), _PHASE, _PHASE),
    ],
)
def test_l0_api_owner_rule(tmp_path, monkeypatch, rows, api, driver):
    g = gpu_for(tmp_path, monkeypatch, rows)
    assert_invariants(g)
    assert g["status"] == "known"
    for field, want in (("l0_api", api), ("driver", driver)):
        got, why = g["value"][field], g["value"]["unknown_fields"].get(field)
        if isinstance(want, tuple):
            assert got is None and want[1] in why, (field, got, why)
        else:
            assert got is not None and why is None and want in got, (field, got, why)
        assert why is None or "exec output has no HW - drv" not in why, (field, why)
    if not isinstance(api, tuple):
        assert g["value"]["l0_api"] == api and f"Level Zero {api}" in g["summary"]


def test_gpu_total_needs_uma_flag(tmp_path, monkeypatch):
    # a MEM line exists but no `HW 0 integrated` line: the total cannot be labelled (D6 requires D7)
    g = gpu_for(tmp_path, monkeypatch, swap(HW_GOOD, "MF-MEM HW 0 integrated"))
    assert_invariants(g)
    assert g["status"] == "known" and g["value"]["model"]
    assert g["value"]["total_memory_bytes"] is None and g["value"]["memory_kind"] is None
    assert g["value"]["unknown_fields"]["total_memory"] == "UMA flag unknown: total not labelled"
    assert "HW 0 integrated" in g["value"]["unknown_fields"]["memory_kind"]
    assert "GiB" not in g["summary"]
    # an HW-ERR / unparseable flag is also "unknown"
    for row, why in (("MF-MEM HW-ERR 0 integrated zeDeviceGetProperties rc=0x1", "zeDeviceGetProperties rc=0x1"),
                     ("MF-MEM HW 0 integrated 2", "unparseable HW 0 integrated: 2")):
        g = gpu_for(tmp_path, monkeypatch, swap(HW_GOOD, "MF-MEM HW 0 integrated", row))
        assert g["value"]["unknown_fields"]["memory_kind"] == why
        assert g["value"]["total_memory_bytes"] is None


# The zes_mem_type_t names pinned from the real header: `/usr/include/level_zero/zes_api.h:5174-5193` on linux-bench,
# printed by the plan's header probe (`runs/probe-l0-header.txt`, grep -n lines). ZES_MEM_TYPE_FORCE_UINT32 (:5194)
# is a sentinel, not a type.
PINNED_ZES_MEM_TYPES = {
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


def modrows(j, t, bus, ch, bw, dev=0):
    return hw(f"HW {dev} mem{j}.type {t}", f"HW {dev} mem{j}.bus_width {bus}", f"HW {dev} mem{j}.channels {ch}",
              f"HW {dev} mem{j}.max_bw {bw}")


def test_gpu_memory_fields(tmp_path, monkeypatch):
    # the module enum-name table is exactly the header-pinned dict (zes_api.h:5174-5193, runs/probe-l0-header.txt)
    assert machine_facts.ZES_MEM_TYPE_NAMES == PINNED_ZES_MEM_TYPES
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 17, 192, 8, 456000000000), fact="gpu_memory")
    assert_invariants(m)
    assert m["value"] == {"l0_index": 0, "type": "GDDR6", "bus_width_bits": 192, "channels": 8,
                          "max_bandwidth_bytes_per_s": 456000000000, "unknown_fields": {}}
    assert m["summary"] == "GDDR6; 192-bit bus; 8 channels; peak 456.0 GB/s (Sysman maxBandwidth)"
    # every pinned int maps to its name
    for n, name in PINNED_ZES_MEM_TYPES.items():
        t = gpu_for(tmp_path, monkeypatch, modrows(0, n, 64, 2, 1000000000), fact="gpu_memory")
        assert t["value"]["type"] == name, n
    # an int the header does not list (a newer value, the sentinel, garbage) is never given a name
    t = gpu_for(tmp_path, monkeypatch, modrows(0, 20, 64, 2, 1000000000), fact="gpu_memory")
    assert t["status"] == "known" and t["value"]["type"] is None
    assert t["value"]["unknown_fields"] == {"type": "zes_mem_type_t 20: no enum name pinned from zes_api.h"}
    t = gpu_for(tmp_path, monkeypatch, modrows(0, 2147483647, 64, 2, 1000000000), fact="gpu_memory")
    assert t["status"] == "known" and t["value"]["type"] is None
    assert t["value"]["unknown_fields"] == {"type": (
        "zes_mem_type_t 2147483647 (ZES_MEM_TYPE_FORCE_UINT32 sentinel, zes_api.h:5194): "
        "not reported by the driver")}
    # -1 bus / channels -> unknown with the driver's own words; maxBandwidth 0 -> unknown
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 17, -1, -1, 0), fact="gpu_memory")
    assert m["value"]["bus_width_bits"] is None and m["value"]["channels"] is None
    assert m["value"]["max_bandwidth_bytes_per_s"] is None
    assert m["value"]["unknown_fields"] == {"bus_width": "busWidth -1 (not reported by the driver)",
                                            "channels": "numChannels -1 (not reported by the driver)",
                                            "max_bandwidth": "maxBandwidth 0 (not reported)"}
    assert "bus width unknown" in m["summary"] and "peak bandwidth unknown" in m["summary"]
    # an HW-ERR line is that field's reason
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 17, 192, 8, 1)[:3]
                + hw("HW-ERR 0 mem0.max_bw zesMemoryGetBandwidth rc=0x78000001"), fact="gpu_memory")
    assert m["value"]["unknown_fields"] == {"max_bandwidth": "zesMemoryGetBandwidth rc=0x78000001"}
    # two modules: counts per module, bandwidth summed and labelled
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 17, 128, 4, 100000000000) + modrows(1, 17, 128, 4, 100000000000),
                fact="gpu_memory")
    assert m["value"]["bus_width_bits"] == 128 and m["value"]["max_bandwidth_bytes_per_s"] == 200000000000
    assert m["summary"] == ("GDDR6; 128-bit bus per module (2 modules); 4 channels per module (2 modules); "
                            "peak 200.0 GB/s (sum of 2 modules) (Sysman maxBandwidth)")
    # modules that differ -> unknown naming both
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 17, 128, 4, 1) + modrows(1, 16, 64, 2, 1), fact="gpu_memory")
    assert m["value"]["unknown_fields"]["type"] == "modules differ: GDDR6,GDDR5X"
    assert m["value"]["unknown_fields"]["bus_width"] == "modules differ: 128,64"
    assert m["value"]["unknown_fields"]["channels"] == "modules differ: 4,2"
    # no module line at all -> the whole fact is unknown (MEM-ERR reason, else a plain one)
    m = gpu_for(tmp_path, monkeypatch, [], mem="MF-MEM MEM-ERR 0 no memory module", fact="gpu_memory")
    assert_invariants(m)
    assert m["status"] == "unknown" and m["reason"] == "MEM-ERR 0 no memory module"
    m = gpu_for(tmp_path, monkeypatch, [], fact="gpu_memory")
    assert m["status"] == "unknown" and m["reason"] == "no memory module reported"
    assert "unknown_fields" not in m  # one fact-level cause: no per-field reasons
    # every field unknown for its own reason (PTL): unknown, value null, reason joined, top-level unknown_fields
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 2147483647, -1, -1, 1)[:3]
                + hw("HW-ERR 0 mem0.max_bw zesMemoryGetBandwidth rc=0x78000003"), fact="gpu_memory")
    assert_invariants(m)
    ptl = {"type": ("zes_mem_type_t 2147483647 (ZES_MEM_TYPE_FORCE_UINT32 sentinel, zes_api.h:5194): "
                    "not reported by the driver"),
           "bus_width": "busWidth -1 (not reported by the driver)",
           "channels": "numChannels -1 (not reported by the driver)",
           "max_bandwidth": "zesMemoryGetBandwidth rc=0x78000003"}
    assert m["status"] == "unknown" and m["value"] is None and m["unknown_fields"] == ptl
    assert m["reason"] == "; ".join(f"{k}: {v}" for k, v in ptl.items())
    # only the lines of the device's own l0_index count
    m = gpu_for(tmp_path, monkeypatch, modrows(0, 17, 192, 8, 5, dev=1), fact="gpu_memory")
    assert m["status"] == "unknown"
    # no exec -> the fact-level cause
    assert facts_for(tmp_path, monkeypatch)["gpu_memory"]["reason"] == "LAIATH_GPU_EXEC unset; no GPU target in this run"


def test_bandwidth_never_derived(tmp_path, monkeypatch):
    # bus width and channels are known, the driver gave no maxBandwidth: the peak stays unknown ( C9/A7)
    rows = hw("HW 0 mem0.type 17", "HW 0 mem0.bus_width 192", "HW 0 mem0.channels 8",
              "HW-ERR 0 mem0.max_bw zesMemoryGetBandwidth rc=0x78000001")
    m = gpu_for(tmp_path, monkeypatch, rows, fact="gpu_memory")
    assert_invariants(m)
    v = m["value"]
    assert v["bus_width_bits"] == 192 and v["channels"] == 8 and v["max_bandwidth_bytes_per_s"] is None
    assert v["unknown_fields"] == {"max_bandwidth": "zesMemoryGetBandwidth rc=0x78000001"}
    assert set(v) == {"l0_index", "type", "bus_width_bits", "channels", "max_bandwidth_bytes_per_s", "unknown_fields"}
    assert "GB/s" not in m["summary"] and "peak bandwidth unknown" in m["summary"]
    # the builder source never multiplies bus / channel / clock names (grep-level guard)
    src = inspect.getsource(machine_facts.fact_gpu_memory)
    assert not re.search(r"[A-Za-z_\])]\s*\*\s*[A-Za-z_(]", src)
    assert "clock" not in src.lower()


def test_host_fields(tmp_path, monkeypatch):
    h = host_for(tmp_path, monkeypatch, HOST_GOOD)
    assert_invariants(h)
    assert h["value"] == {"container": False, "os": "Ubuntu 26.04 LTS", "kernel": "6.14.0-generic",
                          "cpu": "Intel(R) Core(TM) Ultra 9 285K", "ram_bytes": 32 * GIB,
                          "cpu_flags": FLAGS_GOOD.split(), "cores": 16, "unknown_fields": {}}
    assert h["summary"] == ("Ubuntu 26.04 LTS; kernel 6.14.0-generic; CPU Intel(R) Core(TM) Ultra 9 285K; "
                            "RAM 32.0 GiB")
    # MF-CTR 1 -> container label + value.container
    h = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-CTR", "MF-CTR 1"))
    assert h["value"]["container"] is True and h["summary"].startswith("Ubuntu 26.04 LTS (container image); kernel ")
    # a bare `MF-X` (empty value, the shell strips the trailing space) is "empty", an absent line is "no <LINE>"
    parsed = machine_facts.parse_gpu_output("MF-OSREL\nMF-KREL 6.1\n")
    assert parsed["lines"]["osrel"] == "" and parsed["lines"]["krel"] == "6.1" and parsed["lines"]["cpu"] is None
    h = host_for(tmp_path, monkeypatch, swap(swap(HOST_GOOD, "MF-KREL", "MF-KREL"), "MF-CPU "))
    assert h["status"] == "known"
    assert h["value"]["unknown_fields"] == {"kernel": "uname -r empty or unreadable on the target",
                                            "cpu": "exec output has no MF-CPU"}
    assert h["value"]["kernel"] is None and h["value"]["cpu"] is None
    assert "kernel unknown" in h["summary"] and "CPU unknown" in h["summary"]
    # non-numeric RAM -> unknown field
    h = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-RAM", "MF-RAM lots"))
    assert h["value"]["unknown_fields"] == {"ram": "unparseable MF-RAM: lots"} and h["value"]["ram_bytes"] is None
    # nothing readable -> unknown, value null, reasons joined
    h = host_for(tmp_path, monkeypatch, [])
    assert_invariants(h)
    assert h["status"] == "unknown" and h["reason"].startswith("os: exec output has no MF-OSREL")
    # `|` in a CPU name is replaced in the summary only
    h = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-CPU ", "MF-CPU Intel | Core"))
    assert_invariants(h)
    assert "Intel / Core" in h["summary"] and h["value"]["cpu"] == "Intel | Core"


# A Windows target (Git bash): the registry gives os/kernel; MSYS /proc/cpuinfo and /proc/meminfo give the real CPU
# brand string and total physical memory (MemTotal == Win32_ComputerSystem.TotalPhysicalMemory / 1024).
WIN_OS = "MF-OS MINGW64_NT-10.0-26100"
WIN_REG = ["MF-WIN ProductName Windows 10 Pro", "MF-WIN DisplayVersion 24H2", "MF-WIN CurrentBuild 26100",
           "MF-WIN UBR 0x25ef", "MF-WIN CurrentMajorVersionNumber 0xa", "MF-WIN CurrentMinorVersionNumber 0x0"]
WIN_HOST = ["MF-OSREL", "MF-KREL 3.6.7-fb42d713.x86_64", "MF-CPU Intel(R) Core(TM) Ultra X7 358H",
            f"MF-CPUFLAGS {FLAGS_GOOD}", "MF-NCPU 8", "MF-RAM 66575900", "MF-CTR 0", "MF-PGSZ 65536",
            "MF-PGLIM"] + WIN_REG


def test_host_windows_fields(tmp_path, monkeypatch):
    facts = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", WIN_OS] + WIN_HOST)
    h = facts["host"]
    assert_invariants(h)
    # ProductName says "Windows 10" on a build >= 22000 (Windows 11); kernel is the Windows build, not MSYS uname -r
    assert h["value"] == {"container": False, "os": "Windows 11 Pro 24H2 build 26100", "kernel": "10.0.26100.9711",
                          "cpu": "Intel(R) Core(TM) Ultra X7 358H", "ram_bytes": 66575900 * 1024,
                          "cpu_flags": FLAGS_GOOD.split(), "cores": 8, "unknown_fields": {}}
    assert h["summary"] == ("Windows 11 Pro 24H2 build 26100; kernel 10.0.26100.9711; "
                            "CPU Intel(R) Core(TM) Ultra X7 358H; RAM 63.5 GiB")
    assert "reg query" in h["source"]
    # a build < 22000 keeps its ProductName; no UBR -> kernel without the revision
    rows = swap(swap(WIN_HOST, "MF-WIN CurrentBuild", "MF-WIN CurrentBuild 19045"), "MF-WIN UBR")
    h = host_for(tmp_path, monkeypatch, rows, os_line=WIN_OS)
    assert h["value"]["os"] == "Windows 10 Pro 24H2 build 19045" and h["value"]["kernel"] == "10.0.19045"
    # no registry lines -> os and kernel unknown fields, cpu/ram still known
    h = host_for(tmp_path, monkeypatch, [ln for ln in WIN_HOST if not ln.startswith("MF-WIN")], os_line=WIN_OS)
    assert h["status"] == "known" and sorted(h["value"]["unknown_fields"]) == ["kernel", "os"]
    assert h["value"]["unknown_fields"]["os"].startswith("exec output has no MF-WIN ProductName")
    assert "CurrentMajorVersionNumber" in h["value"]["unknown_fields"]["kernel"]
    assert h["value"]["cpu"] and h["value"]["ram_bytes"]
    # pages_limit: a Linux TTM parameter, not applicable on Windows (known, not unknown)
    p = facts["pages_limit"]
    assert_invariants(p)
    assert p["value"] == {"applicable": False, "target_os": "windows"}
    assert p["summary"] == ("not applicable on a windows target "
                            "(Linux TTM parameter /sys/module/ttm/parameters/pages_limit)")


def test_host_other_os_unknown(tmp_path, monkeypatch):
    facts = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Darwin"] + HOST_GOOD)
    for fid in ("host", "pages_limit"):
        f = facts[fid]
        assert_invariants(f)
        assert f["status"] == "unknown" and f["reason"].startswith("target OS macos"), f
        assert "Linux sources" in f["reason"]
    # no MF-OS line -> target OS unknown; exec failure -> the exec reason
    for fid in ("host", "pages_limit"):
        f = host_for(tmp_path, monkeypatch, HOST_GOOD, os_line="MF-NOTE none", fact=fid)
        assert f["status"] == "unknown" and f["reason"].startswith("target OS unknown")
    facts = facts_for(tmp_path, monkeypatch, ["ssh: connection refused"], rc=255)
    assert facts["host"]["reason"] == facts["pages_limit"]["reason"] == "exec rc=255: ssh: connection refused"


def _fake_bin(tmp_path, scripts):
    d = tmp_path / "fakebin"
    d.mkdir(exist_ok=True)
    for name, body in scripts.items():
        p = d / name
        p.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
        p.chmod(0o755)
    return d


REG_KEY = "HKLM\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion"
# `reg query` output shape (CRLF, one line per value, subkey lines); the awk keeps only the six version values
REG_OUT = ("\r\nHKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\r\n"
           "    BuildLab    REG_SZ    26100.ge_release.240331-1435\r\n"
           "    CurrentBuild    REG_SZ    26100\r\n"
           "    CurrentBuildNumber    REG_SZ    26100\r\n"
           "    CurrentMajorVersionNumber    REG_DWORD    0xa\r\n"
           "    CurrentMinorVersionNumber    REG_DWORD    0x0\r\n"
           "    DisplayVersion    REG_SZ    24H2\r\n"
           "    EditionSubVersion    REG_SZ    \r\n"
           "    ProductName    REG_SZ    Windows 10 Pro China Only\r\n"
           "    UBR    REG_DWORD    0x25ef\r\n"
           "HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\ProductName\r\n")


@pytest.mark.parametrize("uname, win", [("MINGW64_NT-10.0-26100", True), ("Linux", False)])
def test_gpu_command_windows_registry_lines(tmp_path, uname, win):
    """The MF-WIN lines come only from a Windows shell; a Linux target's output is unchanged (no reg call)."""
    reg_in = tmp_path / "reg.txt"
    reg_in.write_bytes(REG_OUT.encode("ascii"))
    called = tmp_path / "reg-called"
    fb = _fake_bin(tmp_path, {
        "uname": f'[ "$1" = -s ] && echo {uname} || echo 1.0\n',
        "reg": f'touch {shlex.quote(called.as_posix())}\n'
               f'[ "$1" = query ] && [ "$2" = {shlex.quote(REG_KEY)} ] || exit 1\n'
               f'cat {shlex.quote(reg_in.as_posix())}\n'})
    res = subprocess.run(["sh", "-c", 'PATH="$PWD:$PATH"; export PATH; eval "$1"', "sh", machine_facts._MF_SCRIPT_HEAD],
                         cwd=fb, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60,
                         env=dict(os.environ, HOME=str(tmp_path)))
    assert res.returncode == 0, res.stderr
    win_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("MF-WIN")]
    if not win:
        assert win_lines == [] and not called.exists()
        return
    assert win_lines == ["MF-WIN CurrentBuild 26100", "MF-WIN CurrentMajorVersionNumber 0xa",
                         "MF-WIN CurrentMinorVersionNumber 0x0", "MF-WIN DisplayVersion 24H2",
                         "MF-WIN ProductName Windows 10 Pro China Only", "MF-WIN UBR 0x25ef"]
    assert machine_facts.parse_gpu_output(res.stdout)["win"] == {
        "CurrentBuild": "26100", "CurrentMajorVersionNumber": "0xa", "CurrentMinorVersionNumber": "0x0",
        "DisplayVersion": "24H2", "ProductName": "Windows 10 Pro China Only", "UBR": "0x25ef"}


def test_pages_limit_branches(tmp_path, monkeypatch):
    tail = "current, plain read of /sys/module/ttm/parameters/pages_limit"
    p = host_for(tmp_path, monkeypatch, HOST_GOOD, fact="pages_limit")
    assert_invariants(p)
    assert p["value"] == {"pages": 25165824, "page_size_bytes": 4096, "unknown_fields": {}}
    assert p["summary"] == f"ttm pages_limit 25165824 pages x 4096 B = 96.0 GiB ({tail})"
    # page size unreadable -> known pages, page_size unknown
    for row in ("MF-PGSZ", "MF-PGSZ x"):
        p = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-PGSZ", row), fact="pages_limit")
        assert p["status"] == "known" and p["value"]["pages"] == 25165824 and p["value"]["page_size_bytes"] is None
        assert "page_size" in p["value"]["unknown_fields"]
        assert p["summary"].startswith("ttm pages_limit 25165824 pages (page size unknown")
    p = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-PGSZ"), fact="pages_limit")
    assert p["value"]["unknown_fields"] == {"page_size": "exec output has no MF-PGSZ"}
    # empty MF-PGLIM (no ttm module / no permission) -> unknown with the explanatory reason
    p = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-PGLIM", "MF-PGLIM"), fact="pages_limit")
    assert_invariants(p)
    assert p["status"] == "unknown"
    assert p["reason"] == ("/sys/module/ttm/parameters/pages_limit not readable on the target "
                           "(absent: no ttm module, or no read permission)")
    p = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-PGLIM"), fact="pages_limit")
    assert p["status"] == "unknown" and p["reason"] == "exec output has no MF-PGLIM"
    # non-integer -> unparseable
    p = host_for(tmp_path, monkeypatch, swap(HOST_GOOD, "MF-PGLIM", "MF-PGLIM max"), fact="pages_limit")
    assert p["status"] == "unknown" and p["reason"] == "unparseable pages_limit: max"


def test_helpers_origin(tmp_path, monkeypatch):
    origin = "CI declaration ($LAIATH_HOST_HELPERS)"
    # The producers' own lines, copied verbatim:
    #   'HOST_HELPERS v=? ok=none missing=all:prep-error\n'
    #   'HOST_HELPERS v=? ok=none missing=all:no-remote-client\n'
    #   echo "HOST_HELPERS v=$HH_VER ok=${okl:-none} missing=${missl:-none}"
    synthetic = [("HOST_HELPERS v=? ok=none missing=all:prep-error", "prep-error"),
                 ("HOST_HELPERS v=? ok=none missing=all:no-remote-client", "no-remote-client")]
    for line, why in synthetic:
        monkeypatch.setenv("LAIATH_HOST_HELPERS", line)
        h = facts_for(tmp_path, monkeypatch)["helpers"]
        assert_invariants(h)
        assert h["status"] == "known" and h["value"]["origin"] == origin
        assert h["summary"] == f"CI declaration: no host helpers available (all: {why})"
    # success form (remote_client_container.sh:169): ok names and missing names with reasons in the summary
    monkeypatch.setenv("LAIATH_HOST_HELPERS", "HOST_HELPERS v=3 ok=pages-limit,gpu-reset missing=vram-probe:no-sudo")
    h = facts_for(tmp_path, monkeypatch)["helpers"]
    assert_invariants(h)
    assert h["value"]["origin"] == origin and h["summary"].startswith("CI declaration: ")
    assert "pages-limit,gpu-reset" in h["summary"] and "vram-probe (no-sudo)" in h["summary"]
    # unset and no target probe -> unknown, the no-GPU reason named
    monkeypatch.delenv("LAIATH_HOST_HELPERS")
    h = facts_for(tmp_path, monkeypatch)["helpers"]
    assert h["status"] == "unknown" and h["value"] is None
    assert h["reason"] == ("LAIATH_HOST_HELPERS unset and no target probe: "
                           "LAIATH_GPU_EXEC unset; no GPU target in this run")
    # the generator process never runs a helper: only the GPU command's MF-HH loop runs each helper's `check`
    src = inspect.getsource(machine_facts.fact_helpers)
    assert "subprocess" not in src and "_run_shell" not in src and "run_gpu" not in src


def test_machine_field_lines(tmp_path, monkeypatch):
    lines = cli_stdout(tmp_path, monkeypatch, BASE)
    assert [ln.split()[1] for ln in lines[:NF]] == FACT_IDS
    assert all(ln.startswith("MACHINE-FACT ") for ln in lines[:NF])
    fields = lines[NF:NF + NFIELD]
    assert [ln.split()[1] for ln in fields] == FIELD_IDS
    assert all(ln.startswith("MACHINE-FIELD ") and not ln.startswith("MACHINE-FACT ") for ln in fields)
    assert len(lines) == NF + NFIELD + 1 and lines[NF + NFIELD].startswith("MACHINE-FACTS-WRITTEN ")
    by = {ln.split()[1]: ln for ln in fields}
    assert by["gpu_memory.max_bandwidth"] == "MACHINE-FIELD gpu_memory.max_bandwidth known 456.0 GB/s"
    assert by["gpu_memory.bus_width"] == "MACHINE-FIELD gpu_memory.bus_width known 192-bit"
    assert by["gpu.total_memory"] == "MACHINE-FIELD gpu.total_memory known 24.0 GiB device memory (Level Zero Sysman nominal; not the usable ceiling, see weights_fit --ceiling-gb)"
    assert by["host.ram"] == "MACHINE-FIELD host.ram known 32.0 GiB"
    assert by["pages_limit.pages"] == "MACHINE-FIELD pages_limit.pages known 25165824 pages x 4096 B = 96.0 GiB"
    # an unknown field prints its reason
    rows = swap(BASE, "MF-MEM HW 0 mem0.max_bw", "MF-MEM HW-ERR 0 mem0.max_bw zesMemoryGetBandwidth rc=0x78000001")
    by = {ln.split()[1]: ln for ln in cli_stdout(tmp_path, monkeypatch, rows)[NF:NF + NFIELD]}
    assert by["gpu_memory.max_bandwidth"] == ("MACHINE-FIELD gpu_memory.max_bandwidth unknown "
                                              "zesMemoryGetBandwidth rc=0x78000001")
    assert by["gpu_memory.bus_width"].startswith("MACHINE-FIELD gpu_memory.bus_width known ")
    # a fact-level unknown prints the fact reason on every field; the four gpu_memory lines are always there
    out = cli_stdout(tmp_path, monkeypatch)
    assert [ln.split()[1] for ln in out[NF:NF + NFIELD]] == FIELD_IDS
    assert all(ln.endswith(" unknown LAIATH_GPU_EXEC unset; no GPU target in this run")
               for ln in out[NF:NF + len(REMOTE_FIELD_IDS)])
    out = cli_stdout(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Darwin"] + HOST_GOOD)
    host_fields = [ln for ln in out[NF:NF + NFIELD] if ln.split()[1].startswith(("host.", "pages_limit."))]
    assert len(host_fields) == 8 and all(" unknown target OS macos" in ln for ln in host_fields)
    # a windows target: host fields known from the registry and MSYS /proc; pages_limit fields not applicable
    out = cli_stdout(tmp_path, monkeypatch, ["MF-SEL level_zero:0", WIN_OS] + WIN_HOST)
    by = {ln.split()[1]: ln for ln in out[NF:NF + NFIELD]}
    assert by["host.os"] == "MACHINE-FIELD host.os known Windows 11 Pro 24H2 build 26100"
    assert by["host.kernel"] == "MACHINE-FIELD host.kernel known 10.0.26100.9711"
    assert by["host.ram"] == "MACHINE-FIELD host.ram known 63.5 GiB"
    na = "known not applicable on a windows target"
    assert by["pages_limit.pages"] == f"MACHINE-FIELD pages_limit.pages {na}"
    assert by["pages_limit.page_size"] == f"MACHINE-FIELD pages_limit.page_size {na}"


def test_gpu_command_runs_reader_with_hw(tmp_path):
    cmd = machine_facts.build_gpu_command()
    assert len(cmd) < 25000 and "\n" not in cmd
    assert len(machine_facts.compose_shell_cmd("W", cmd)) < 25000
    script = base64.b64decode(re.search(r"echo (\S+) \| base64 -d", cmd).group(1)).decode("utf-8")
    assert '"$PY" - --hw' in script
    reader = base64.b64decode(re.search(r"echo '(\S+)' \| base64 -d", script).group(1))
    assert b"\r" not in reader and reader.startswith(b'"""GPU-side')  # LF on a CRLF checkout too: one command
    for tag in ("MF-OSREL", "MF-KREL", "MF-CPU", "MF-CPUFLAGS", "MF-NCPU", "MF-RAM", "MF-CTR", "MF-PGSZ",
                "MF-PGLIM"):
        assert f'echo "{tag} ' in script or f'echo "{tag}"' in script, tag
    # the host lines run in `sh` and each prints one line (an empty value when unreadable); a single bounded spawn
    # (an empty $HOME: the helpers loop never runs a real helper of the test box)
    res = subprocess.run(["sh", "-c", machine_facts._MF_SCRIPT_HEAD], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ, HOME=str(tmp_path)))
    assert res.returncode == 0, res.stderr
    parsed = machine_facts.parse_gpu_output(res.stdout)
    assert all(v is not None for v in parsed["lines"].values()), parsed["lines"]
    assert parsed["hhver"] == "none" and parsed["hh"] == []


@pytest.mark.parametrize("fakes, via", [
    ({"python3": "broken", "python": "ok"}, "python"),   # PTL Windows: python3 is a broken scoop shim
    ({"python3": "ok"}, "python3"),                       # Linux targets often have only python3
    ({"python3": "ok", "python": "ok"}, "python3"),       # python3 stays first when it runs
    ({"python3": "broken", "python": "broken"}, None),    # neither runs: exit 0, MEM-ERR / HW-ERR name it
])
def test_gpu_command_interpreter_fallback(tmp_path, monkeypatch, fakes, via):
    """The reader runs under the first of python3, python that actually runs; fakes shadow both on PATH."""
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    exe = shlex.quote(Path(sys.executable).as_posix())
    for name, kind in fakes.items():
        body = (f'MF_FAKE_PY={name} exec {exe} "$@"\n' if kind == "ok" else
                "echo \"Shim: Could not create process with command '$0 $*'\" >&2\nexit 1\n")
        p = fakebin / name
        p.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
        p.chmod(0o755)
    payload = ('import os, sys\nprint("HW 0 name via-" + os.environ.get("MF_FAKE_PY", "?"))\n'
               'print("ARGV " + " ".join(sys.argv[1:]))\n')
    script = machine_facts._MF_SCRIPT_MEM.format(b64=base64.b64encode(payload.encode()).decode("ascii"))
    res = subprocess.run(["sh", "-c", 'PATH="$PWD:$PATH"; export PATH; eval "$1"', "sh", script], cwd=fakebin,
                         capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "Shim:" not in res.stdout
    parsed = machine_facts.parse_gpu_output(res.stdout)
    if via:
        assert parsed["hw"] == [f"HW 0 name via-{via}"], res.stdout
        assert parsed["mem"] == ["ARGV --hw"], res.stdout
        return
    why = "neither python3 nor python runs on the GPU target"
    assert parsed["mem"] == [f"MEM-ERR - {why}"] and parsed["hw"] == [f"HW-ERR - hw {why}"], res.stdout
    facts = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux"] + res.stdout.splitlines())
    for fid in ("memory_reading", "gpu", "gpu_memory"):
        assert facts[fid]["status"] == "unknown" and why in facts[fid]["reason"], (fid, facts[fid])
        assert "no HW 0" not in facts[fid]["reason"], (fid, facts[fid])


# ---------------------------------------------------------------------------
# helpers: target probe (MF-HHVER / MF-HH) and the CI declaration ($LAIATH_HOST_HELPERS)
# ---------------------------------------------------------------------------

CALL = "call as host-helper <name> <args> -- <cmd>; missing exits 75"
NOT_INSTALLED = "no host helpers installed on the GPU target ($HOME/.harness-host-helpers/current absent)"


@pytest.mark.parametrize("label, os_line, hh_rows, env, ok, missing, line, summary", [
    ("none-linux", "MF-OS Linux", ["MF-HHVER none"], None, [], {"all": "not-installed"},
     "HOST_HELPERS v=? ok=none missing=all:not-installed", NOT_INSTALLED),
    ("none-windows", "MF-OS MINGW64_NT-10.0-26200", ["MF-HHVER none"], None, [], {"all": "not-installed"},
     "HOST_HELPERS v=? ok=none missing=all:not-installed",
     NOT_INSTALLED + "; host helpers are Linux-only (pages-limit needs /sys/module/ttm)"),
    ("b70-ok", "MF-OS Linux", ["MF-HHVER 1", "MF-HH pages-limit ok"], None, ["pages-limit"], {},
     "HOST_HELPERS v=1 ok=pages-limit missing=none",
     f"host helpers on the GPU target (v1) ok: pages-limit; missing: none; {CALL}"),
    ("ok-missing-silent", "MF-OS Linux",
     ["MF-HHVER 2", "MF-HH pages-limit missing:sudo-denied", "MF-HH a ok", "MF-HH quiet", "MF-HH odd banner text"],
     None, ["a"], {"pages-limit": "sudo-denied", "quiet": "no-result", "odd": "no-result"},
     "HOST_HELPERS v=2 ok=a missing=pages-limit:sudo-denied,quiet:no-result,odd:no-result",
     f"host helpers on the GPU target (v2) ok: a; missing: pages-limit (sudo-denied),quiet (no-result),"
     f"odd (no-result); {CALL}"),
    ("empty-version", "MF-OS Linux", ["MF-HHVER", "MF-HH pages-limit ok"], None, ["pages-limit"], {},
     "HOST_HELPERS v=? ok=pages-limit missing=none",
     f"host helpers on the GPU target (v?) ok: pages-limit; missing: none; {CALL}"),
    ("both-agree", "MF-OS Linux", ["MF-HHVER 1", "MF-HH pages-limit ok"],
     "HOST_HELPERS v=1 ok=pages-limit missing=none", ["pages-limit"], {},
     "HOST_HELPERS v=1 ok=pages-limit missing=none",
     f"host helpers on the GPU target (v1) ok: pages-limit; missing: none; {CALL}"),
    ("both-differ", "MF-OS Linux", ["MF-HHVER 1", "MF-HH pages-limit ok"],
     "HOST_HELPERS v=? ok=none missing=all:no-remote-client", ["pages-limit"], {},
     "HOST_HELPERS v=1 ok=pages-limit missing=none",
     "host helpers on the GPU target (v1) ok: pages-limit; missing: none; CI declaration differs: ok=none"),
    # PTL + a CI line naming pages-limit: the path parenthetical goes, the short note stays
    ("ptl-differ", "MF-OS MINGW64_NT-10.0-26200", ["MF-HHVER none"],
     "HOST_HELPERS v=1 ok=pages-limit missing=none", [], {"all": "not-installed"},
     "HOST_HELPERS v=? ok=none missing=all:not-installed",
     "no host helpers installed on the GPU target; host helpers are Linux-only (pages-limit needs /sys/module/ttm); "
     "CI declaration differs: ok=pages-limit"),
    # the call form goes before the note would be cut
    ("missing-differ", "MF-OS Linux", ["MF-HHVER 1", "MF-HH pages-limit missing:sudo-denied"],
     "HOST_HELPERS v=1 ok=pages-limit missing=none", [], {"pages-limit": "sudo-denied"},
     "HOST_HELPERS v=1 ok=none missing=pages-limit:sudo-denied",
     "host helpers on the GPU target (v1) ok: none; missing: pages-limit (sudo-denied); "
     "CI declaration differs: ok=pages-limit"),
])
def test_helpers_target_probe(tmp_path, monkeypatch, label, os_line, hh_rows, env, ok, missing, line, summary):
    if env:
        monkeypatch.setenv("LAIATH_HOST_HELPERS", env)
    h = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", os_line] + hh_rows)["helpers"]
    assert_invariants(h)
    assert h["status"] == "known", label
    v = h["value"]
    assert v["ok"] == ok and v["missing"] == missing and v["line"] == line, (label, v)
    assert v["origin"] == "target probe" and v["probe"] == "target"
    assert v["ci_declaration"] == (env or None)
    assert v["call_form"] == "host-helper <name> <args> -- <cmd>" and v["missing_exit"] == 75
    assert machine_facts._HH.match(v["line"]), v["line"]  # one format with the CI line
    assert h["summary"] == machine_facts.one_line(summary, 160), (label, h["summary"])
    assert "MF-HHVER" in h["source"] and "LAIATH_HOST_HELPERS" in h["source"]


def test_helpers_differ_note_survives_cap(tmp_path, monkeypatch):
    # a probe summary too long even without its call form is cut, never the note
    monkeypatch.setenv("LAIATH_HOST_HELPERS", "HOST_HELPERS v=1 ok=pages-limit missing=none")
    rows = ["MF-HHVER 1"] + [f"MF-HH helper-number-{i} missing:some-long-reason-{i}" for i in range(6)]
    h = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux"] + rows)["helpers"]
    assert_invariants(h)
    assert len(h["summary"]) == 160 and h["summary"].endswith("...; CI declaration differs: ok=pages-limit")
    assert h["summary"].startswith("host helpers on the GPU target (v1) ok: none; missing: helper-number-0")
    assert h["value"]["ci_declaration"] == "HOST_HELPERS v=1 ok=pages-limit missing=none"
    assert len(h["value"]["missing"]) == 6


def test_helpers_env_only_and_neither(tmp_path, monkeypatch):
    # exec ran but printed no MF-HHVER (an older target script) -> the CI declaration, as before
    monkeypatch.setenv("LAIATH_HOST_HELPERS", "HOST_HELPERS v=1 ok=pages-limit missing=none")
    h = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux"])["helpers"]
    assert h["status"] == "known" and h["value"]["probe"] == "ci" and h["summary"].startswith("CI declaration: ")
    # neither: the exec reason, or the missing MF-HHVER line
    monkeypatch.delenv("LAIATH_HOST_HELPERS")
    h = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux"])["helpers"]
    assert_invariants(h)
    assert h["reason"] == "LAIATH_HOST_HELPERS unset and no target probe: exec output has no MF-HHVER line"
    h = facts_for(tmp_path, monkeypatch, ["ssh: connection refused"], rc=255)["helpers"]
    assert h["reason"] == "LAIATH_HOST_HELPERS unset and no target probe: exec rc=255: ssh: connection refused"
    # an unparseable env with a probe: the probe is the value, no CI declaration kept
    monkeypatch.setenv("LAIATH_HOST_HELPERS", "garbage")
    h = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux", "MF-HHVER none"])["helpers"]
    assert h["status"] == "known" and h["value"]["ci_declaration"] is None


def _write_helper(d, name, body):
    p = d / name
    p.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
    p.chmod(0o755)
    return p


def test_gpu_command_helpers_loop(tmp_path, monkeypatch):
    """The MF-HHVER / MF-HH loop of the GPU command against a fake $HOME: only `check` is passed to a helper."""
    script = machine_facts._MF_SCRIPT_HEAD
    home = tmp_path / "home"
    ver = home / ".harness-host-helpers" / "7"
    ver.mkdir(parents=True)
    (ver / "VERSION").write_text(" 7\n", encoding="utf-8", newline="\n")
    log = tmp_path / "argv.log"
    lq = shlex.quote(log.as_posix())
    _write_helper(ver, "good", f'echo "good $*" >> {lq}\necho ok\necho second-line-ignored\n')
    _write_helper(ver, "bad", f'echo "bad $*" >> {lq}\necho "missing:no-param"\n')
    _write_helper(ver, "silent", f'echo "silent $*" >> {lq}\necho to-stderr >&2\n')
    (ver / "notes.txt").write_text("not a helper\n", encoding="utf-8")  # not executable -> skipped
    if os.name != "nt":
        (ver / "notes.txt").chmod(0o644)
    cur = home / ".harness-host-helpers" / "current"
    try:
        cur.symlink_to(ver, target_is_directory=True)
    except OSError:  # no symlink privilege (Windows): a plain directory has the same layout
        import shutil
        shutil.copytree(ver, cur)
    env = dict(os.environ, HOME=home.as_posix())
    res = subprocess.run(["sh", "-c", script], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                         timeout=60, env=env)
    assert res.returncode == 0, res.stderr
    parsed = machine_facts.parse_gpu_output(res.stdout)
    assert parsed["hhver"] == "7"
    hh = dict(parsed["hh"])
    assert hh == {"good": "ok", "bad": "missing:no-param", "silent": ""}, res.stdout
    assert sorted(log.read_text(encoding="utf-8").split("\n")[:-1]) == ["bad check", "good check", "silent check"]
    facts = facts_for(tmp_path, monkeypatch, ["MF-SEL level_zero:0", "MF-OS Linux"] + res.stdout.splitlines())
    v = facts["helpers"]["value"]
    assert v["ok"] == ["good"] and v["missing"] == {"bad": "no-param", "silent": "no-result"} and v["version"] == "7"
    # no helpers dir -> MF-HHVER none
    res = subprocess.run(["sh", "-c", script], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                         timeout=60, env=dict(os.environ, HOME=(tmp_path / "empty").as_posix()))
    assert res.returncode == 0, res.stderr
    parsed = machine_facts.parse_gpu_output(res.stdout)
    assert parsed["hhver"] == "none" and parsed["hh"] == []


# ---------------------------------------------------------------------------
# capability facts: CPU flags and core count, host and local_host
# ---------------------------------------------------------------------------

def split_gpu(monkeypatch, remote_out, local_out, local_rc=0):
    """run_gpu stand-in: a `W `-wrapped command gets `remote_out`, the raw local command gets `local_out`."""
    calls = []

    def _run(shell_cmd, timeout):
        calls.append(shell_cmd)
        if shell_cmd.startswith("W "):
            return 0, "\n".join(remote_out) + "\n"
        return local_rc, "\n".join(local_out) + "\n"

    monkeypatch.setattr(machine_facts, "run_gpu", _run)
    return calls


def test_capability_flags_cores_parsed(tmp_path, monkeypatch):
    parsed = machine_facts.parse_gpu_output("\n".join(HOST_GOOD) + "\n")
    assert parsed["lines"]["cpu_flags"] == FLAGS_GOOD and parsed["lines"]["cores"] == "16"
    facts = facts_for(tmp_path, monkeypatch, BASE)
    v = facts["host"]["value"]
    assert v["cpu_flags"] == ["flagA", "flagB", "flagC"] and v["cores"] == 16
    assert v["unknown_fields"] == {}
    assert "flagA" not in facts["host"]["summary"]  # the summary names os/kernel/cpu/ram only
    out = cli_stdout(tmp_path, monkeypatch, BASE)
    assert f"MACHINE-FIELD host.cpu_flags known {FLAGS_GOOD}" in out
    assert "MACHINE-FIELD host.cores known 16" in out
    # the one command prints both lines from a real shell (an empty $HOME: no helper of the test box runs)
    res = subprocess.run(["sh", "-c", machine_facts._MF_SCRIPT_HEAD], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=60, env=dict(os.environ, HOME=str(tmp_path)))
    assert res.returncode == 0, res.stderr
    real = machine_facts.parse_gpu_output(res.stdout)["lines"]
    assert real["cpu_flags"] is not None and real["cores"] is not None  # present, possibly empty (then unknown)
    if real["cores"]:
        assert real["cores"].isdigit()


def test_capability_local_host_fact(tmp_path, monkeypatch):
    assert machine_facts.FACT_IDS[-1] == "local_host" and tuple(FACT_IDS) == machine_facts.FACT_IDS
    remote = ["MF-SEL level_zero:0", "MF-OS Linux", MEM24] + swap(
        swap(HOST_GOOD, "MF-CPUFLAGS", "MF-CPUFLAGS remoteFlag"), "MF-NCPU", "MF-NCPU 64")
    local = ["MF-OS Linux", SYCL0] + swap(swap(HOST_GOOD, "MF-CPUFLAGS", "MF-CPUFLAGS localFlag"),
                                           "MF-NCPU", "MF-NCPU 4")
    calls = split_gpu(monkeypatch, remote, local)
    assert run_cli(["--out", str(tmp_path / "mf.json"), "--exec", "W"])[0] == 0
    facts = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))["facts"]
    cmd = machine_facts.build_gpu_command()
    assert calls == [f"W {shlex.quote(cmd)}", cmd]  # the same one command, run once more on the local shell
    assert facts["host"]["value"]["cpu_flags"] == ["remoteFlag"] and facts["host"]["value"]["cores"] == 64
    lh = facts["local_host"]
    assert_invariants(lh)
    assert lh["status"] == "known" and "local" in lh["source"]
    assert lh["value"]["cpu_flags"] == ["localFlag"] and lh["value"]["cores"] == 4
    assert lh["value"]["devices"] == [SYCL0[len("MF-SYCL "):]] and lh["value"]["unknown_fields"] == {}
    assert lh["summary"] == facts["host"]["summary"]  # same os/kernel/cpu/ram text
    # the printed field lines carry the fact id
    split_gpu(monkeypatch, remote, local)
    rc, out, err = run_cli(["--out", str(tmp_path / "mf2.json"), "--exec", "W"])
    assert rc == 0, err
    assert "MACHINE-FIELD local_host.cpu_flags known localFlag" in out.splitlines()
    assert "MACHINE-FIELD local_host.cores known 4" in out.splitlines()
    assert "MACHINE-FIELD host.cpu_flags known remoteFlag" in out.splitlines()
    # exec `local`: host and local_host come from the one run
    calls = fake_gpu(monkeypatch, "\n".join(remote) + "\n")
    assert run_cli(["--out", str(tmp_path / "mf3.json"), "--exec", "local"])[0] == 0
    both = json.loads((tmp_path / "mf3.json").read_text(encoding="utf-8"))["facts"]
    assert len(calls) == 1
    for field in ("cpu_flags", "cores", "os", "cpu"):
        assert both["local_host"]["value"][field] == both["host"]["value"][field]


def test_capability_unknown_never_guessed(tmp_path, monkeypatch):
    base = ["MF-SEL level_zero:0", "MF-OS Linux", MEM24]
    # an absent line, an empty value and an unparseable value are unknown with their own reason, never a default
    h = facts_for(tmp_path, monkeypatch, base + swap(swap(HOST_GOOD, "MF-CPUFLAGS"), "MF-NCPU"))["host"]
    assert_invariants(h)
    assert h["value"]["cpu_flags"] is None and h["value"]["cores"] is None
    assert h["value"]["unknown_fields"] == {"cpu_flags": "exec output has no MF-CPUFLAGS",
                                            "cores": "exec output has no MF-NCPU"}
    h = facts_for(tmp_path, monkeypatch, base + swap(swap(HOST_GOOD, "MF-CPUFLAGS", "MF-CPUFLAGS"),
                                                      "MF-NCPU", "MF-NCPU"))["host"]
    assert h["value"]["cpu_flags"] is None and h["value"]["cores"] is None
    assert "empty or unreadable on the target" in h["value"]["unknown_fields"]["cpu_flags"]
    assert "empty or unreadable on the target" in h["value"]["unknown_fields"]["cores"]
    for bad in ("lots", "0"):
        h = facts_for(tmp_path, monkeypatch, base + swap(HOST_GOOD, "MF-NCPU", f"MF-NCPU {bad}"))["host"]
        assert h["value"]["cores"] is None
        assert h["value"]["unknown_fields"]["cores"] == f"unparseable MF-NCPU: {bad}"
    out = cli_stdout(tmp_path, monkeypatch, base + swap(HOST_GOOD, "MF-CPUFLAGS"))
    assert "MACHINE-FIELD host.cpu_flags unknown exec output has no MF-CPUFLAGS" in out
    # the local probe fails: local_host is unknown with that reason while host stays known
    split_gpu(monkeypatch, base + HOST_GOOD, ["no shell here"], local_rc=127)
    assert run_cli(["--out", str(tmp_path / "mf.json"), "--exec", "W"])[0] == 0
    facts = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))["facts"]
    assert facts["host"]["status"] == "known"
    lh = facts["local_host"]
    assert_invariants(lh)
    assert lh["status"] == "unknown" and lh["reason"] == "local exec rc=127: no shell here"
    # no exec and no local shell run: both unknown, the local one names why
    facts = facts_for(tmp_path, monkeypatch)
    assert facts["host"]["status"] == "unknown"
    assert_invariants(facts["local_host"])
    assert facts["local_host"]["status"] == "unknown" and facts["local_host"]["reason"].startswith("local exec rc=127")
    # no sycl-ls line on the local box: devices unknown (not an empty list), the other fields stay known
    split_gpu(monkeypatch, base + HOST_GOOD, ["MF-OS Linux"] + HOST_GOOD)
    assert run_cli(["--out", str(tmp_path / "mf.json"), "--exec", "W"])[0] == 0
    lh = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))["facts"]["local_host"]
    assert lh["status"] == "known" and lh["value"]["devices"] is None
    assert lh["value"]["unknown_fields"]["devices"].startswith("no [level_zero:gpu] line")


def test_probe_path_extended_before_command_v():
    cmd = machine_facts.build_gpu_command()
    script = base64.b64decode(re.search(r"echo (\S+) \| base64 -d", cmd).group(1)).decode("utf-8")
    assert "/opt/intel/oneapi/compiler/latest/bin" in script and "$HOME/.cargo/bin" in script
    path_line = script.index('PATH="$PATH:')
    assert path_line < script.index("command -v sycl-ls")


def _local_devices_reason(tmp_path, monkeypatch, local_extra):
    base = ["MF-SEL level_zero:0", "MF-OS Linux", MEM24] + HOST_GOOD
    split_gpu(monkeypatch, base, ["MF-OS Linux"] + local_extra + HOST_GOOD)
    assert run_cli(["--out", str(tmp_path / "mf.json"), "--exec", "W"])[0] == 0
    lh = json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))["facts"]["local_host"]
    assert lh["status"] == "known" and lh["value"]["devices"] is None
    return lh["value"]["unknown_fields"]["devices"]


def test_local_devices_syclls_absent(tmp_path, monkeypatch):
    assert machine_facts.parse_gpu_output("MF-SYCLLS absent\n")["syclls"] == "absent"
    assert _local_devices_reason(tmp_path, monkeypatch, ["MF-SYCLLS absent"]).startswith("sycl-ls absent")


def test_local_devices_syclls_present_none(tmp_path, monkeypatch):
    assert machine_facts.parse_gpu_output("MF-SYCLLS present\n")["syclls"] == "present"
    assert _local_devices_reason(tmp_path, monkeypatch, ["MF-SYCLLS present"]).startswith("sycl-ls lists no")


# --- toolchain PATH export for non-login shells ------------------------------------------------------------

def _path_env(tmp_path, path):
    return {"HOME": str(tmp_path), "PATH": path}


def test_path_export_lists_existing_toolchain_dirs_only(tmp_path):
    (tmp_path / ".cargo" / "bin").mkdir(parents=True)
    line = machine_facts.path_export(_path_env(tmp_path, "/usr/bin"))
    assert line == f'export PATH="{tmp_path}/.cargo/bin:$PATH"'


def test_path_export_skips_dirs_already_on_path(tmp_path):
    (tmp_path / ".cargo" / "bin").mkdir(parents=True)
    # PATH as the host builds it: os.pathsep between entries (path_export splits on it; ';' on Windows).
    assert machine_facts.path_export(_path_env(tmp_path, os.pathsep.join(["/usr/bin", f"{tmp_path}/.cargo/bin"]))) == ""


def test_path_export_is_empty_without_any_toolchain_dir(tmp_path):
    assert machine_facts.path_export(_path_env(tmp_path, "/usr/bin")) == ""


def test_cli_path_export_prints_the_line_without_a_task_dir(tmp_path, monkeypatch):
    (tmp_path / ".cargo" / "bin").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin")
    rc, out, err = run_cli(["--path-export"])
    assert rc == 0, err
    assert out.strip() == f'export PATH="{tmp_path}/.cargo/bin:$PATH"'


def test_probe_path_line_uses_the_same_toolchain_dirs():
    cmd = machine_facts.build_gpu_command()
    script = base64.b64decode(re.search(r"echo (\S+) \| base64 -d", cmd).group(1)).decode("utf-8")
    path_line = next(l for l in script.splitlines() if l.startswith('PATH="$PATH:'))
    for d in machine_facts.TOOLCHAIN_DIRS:
        assert d in path_line


# --- device key: PCI id read from sysfs (the key of a per-device memory row, with host RAM and OS) ---------------

def test_pci_line_is_parsed():
    parsed = machine_facts.parse_gpu_output("MF-PCI 0x8086:0xe223\n")
    assert parsed["lines"]["pci"] == "0x8086:0xe223"


def test_gpu_fact_pci_id_single_intel_device(tmp_path, monkeypatch):
    lines = cli_stdout(tmp_path, monkeypatch, BASE)
    by = {ln.split()[1]: ln for ln in lines[NF:NF + NFIELD]}
    assert by["gpu.pci_id"] == "MACHINE-FIELD gpu.pci_id known 8086:e223"


def test_gpu_fact_pci_id_two_devices_is_unknown_not_a_guess(tmp_path, monkeypatch):
    rows = swap(BASE, "MF-PCI", "MF-PCI 0x8086:0xe223 0x8086:0xe20b")
    g = facts_for(tmp_path, monkeypatch, rows)["gpu"]
    assert g["value"]["pci_id"] is None
    assert "2 Intel display devices" in g["value"]["unknown_fields"]["pci_id"]


def test_gpu_fact_pci_id_absent_line_is_unknown(tmp_path, monkeypatch):
    rows = [ln for ln in BASE if not ln.startswith("MF-PCI")]
    g = facts_for(tmp_path, monkeypatch, rows)["gpu"]
    assert g["value"]["pci_id"] is None
    assert g["value"]["unknown_fields"]["pci_id"] == "exec output has no MF-PCI"


def test_gpu_summary_does_not_carry_the_pci_id(tmp_path, monkeypatch):
    g = facts_for(tmp_path, monkeypatch, BASE)["gpu"]
    assert "e223" not in g["summary"]


def test_probe_script_reads_the_pci_id_from_sysfs():
    cmd = machine_facts.build_gpu_command()
    script = base64.b64decode(re.search(r"echo (\S+) \| base64 -d", cmd).group(1)).decode("utf-8")
    assert "MF-PCI" in script and "/sys/class/drm/card" in script


# --- sycl-ls exit code and stderr reach the facts -------------------------------------------------

def _fake_sycl_ls(tmp_path, body):
    d = tmp_path / "fakebin"
    d.mkdir()
    exe = d / "sycl-ls"
    exe.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
    exe.chmod(0o755)
    return d


def _run_probe_head(tmp_path, fakebin):
    env = dict(os.environ, HOME=(tmp_path / "home").as_posix(), PATH=f"{fakebin.as_posix()}:/usr/bin:/bin")
    res = subprocess.run(["sh", "-c", machine_facts._MF_SCRIPT_HEAD], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=60, env=env)
    assert res.returncode == 0, res.stderr
    return res.stdout


def test_sycl_probe_records_rc_and_last_stderr_line(tmp_path):
    fake = _fake_sycl_ls(tmp_path, "echo first >&2\necho 'libze_loader: cannot open the driver' >&2\nexit 3\n")
    out = _run_probe_head(tmp_path, fake)
    parsed = machine_facts.parse_gpu_output(out)
    assert parsed["syclls"] == "present" and parsed["sycl"] == []
    assert parsed["syclls_rc"] == 3
    assert parsed["syclls_err"] == "libze_loader: cannot open the driver"


def test_sycl_probe_keeps_the_gpu_lines_of_a_successful_run(tmp_path):
    fake = _fake_sycl_ls(tmp_path, "echo '[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime, Arc'\n"
                                   "echo '[opencl:cpu][opencl:1] CPU'\n")
    parsed = machine_facts.parse_gpu_output(_run_probe_head(tmp_path, fake))
    assert parsed["syclls_rc"] == 0 and parsed["syclls_err"] == ""
    assert parsed["sycl"] == ["[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime, Arc"]


def test_sycl_probe_script_does_not_discard_the_sycl_ls_stderr():
    assert "sycl-ls 2>/dev/null" not in machine_facts._MF_SCRIPT_HEAD
    assert "MF-SYCLLS-RC" in machine_facts._MF_SCRIPT_HEAD and "MF-SYCLLS-ERR" in machine_facts._MF_SCRIPT_HEAD


def test_sycl_parse_rc_and_err_lines():
    p = machine_facts.parse_gpu_output("MF-SYCLLS present\nMF-SYCLLS-RC 0\nMF-SYCLLS-ERR boom\n")
    assert (p["syclls"], p["syclls_rc"], p["syclls_err"]) == ("present", 0, "boom")
    q = machine_facts.parse_gpu_output("MF-SYCLLS present\n")  # an old command: no rc line
    assert q["syclls_rc"] is None and q["syclls_err"] == ""


def test_sycl_device_reason_names_rc_stderr_and_setvars(tmp_path, monkeypatch):
    lines = ["MF-SEL __unset__", "MF-SYCLLS present", "MF-SYCLLS-RC 0", "MF-SYCLLS-ERR " + "e" * 120]
    dev = facts_for(tmp_path, monkeypatch, lines)["device"]
    assert dev["status"] == "unknown"
    assert "rc 0" in dev["reason"] and "setvars" in dev["reason"] and "0 level_zero:gpu lines" in dev["reason"]
    assert "e" * 80 in dev["reason"] and "e" * 81 not in dev["reason"]


def test_sycl_device_reason_without_rc_line_still_names_setvars(tmp_path, monkeypatch):
    dev = facts_for(tmp_path, monkeypatch, ["MF-SEL __unset__", "MF-SYCLLS present"])["device"]
    assert "rc unknown" in dev["reason"] and "setvars" in dev["reason"]


def test_sycl_device_reason_with_two_lines_is_unchanged(tmp_path, monkeypatch):
    two = [SYCL0, "MF-SYCL [level_zero:gpu][level_zero:1] y"]
    dev = facts_for(tmp_path, monkeypatch, ["MF-SEL __unset__", "MF-SYCLLS present", "MF-SYCLLS-RC 0"] + two)["device"]
    assert "2 level_zero:gpu lines" in dev["reason"] and "setvars" not in dev["reason"]


def _doc_with_tail(tmp_path, monkeypatch, body):
    """The written machine-facts.json with PATH holding only a fake `tail` (body None: no `tail` at all)."""
    if body is None:
        d = tmp_path / "emptybin"
        d.mkdir()
    else:
        d = _fake_bin(tmp_path, {"tail": body})
    monkeypatch.setenv("PATH", str(d))
    rc, out, err = run_cli(["--out", str(tmp_path / "mf.json")])
    assert rc == 0, err
    return json.loads((tmp_path / "mf.json").read_text(encoding="utf-8"))


def test_coreutils_flavor_reports_uutils(tmp_path, monkeypatch):
    doc = _doc_with_tail(tmp_path, monkeypatch, 'echo "tail (uutils coreutils) 0.8.0"\n')
    assert doc["coreutils_flavor"] == "uutils"


def test_coreutils_flavor_reports_gnu(tmp_path, monkeypatch):
    doc = _doc_with_tail(tmp_path, monkeypatch, 'echo "tail (GNU coreutils) 9.7"\n')
    assert doc["coreutils_flavor"] == "GNU"


def test_coreutils_flavor_is_unknown_without_tail(tmp_path, monkeypatch):
    doc = _doc_with_tail(tmp_path, monkeypatch, None)
    assert doc["coreutils_flavor"] == "unknown"


def test_default_local_exec_from_platforms_input_and_parent_epic(tmp_path, monkeypatch):
    monkeypatch.delenv("LAIATH_GPU_EXEC", raising=False)
    parent = tmp_path / "11-16-parent"
    child = tmp_path / "11-16-child-s1"
    parent.mkdir()
    child.mkdir()
    (parent / "platforms-input.json").write_text(json.dumps({
        "platforms": [{"id": "dgfx-host", "os": "linux", "exec_target": {"kind": "local"}, "user_quote": "this host"}],
    }), encoding="utf-8")
    (child / "task.json").write_text(json.dumps({"parent": "11-16-parent", "meta": {"stage_id": "S1"}}), encoding="utf-8")
    assert machine_facts._default_local_exec(parent) == "local"
    assert machine_facts._default_local_exec(child) == "local"

    # Mixed or remote exec_target must NOT default to local
    (parent / "platforms-input.json").write_text(json.dumps({
        "platforms": [{"id": "rem-1", "os": "linux", "exec_target": {"kind": "remote", "ref": "ssh box"}, "user_quote": "box"}],
    }), encoding="utf-8")
    assert machine_facts._default_local_exec(parent) is None
    assert machine_facts._default_local_exec(child) is None


