# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""sycl-ls runs on the platform paths: a missing binary, a failing run and a listing without a GPU are three
different errors, never the one text "no gpu device #N". Stub targets only; no test runs a real sycl-ls.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import platform_linux as pl  # noqa: E402
import platform_measure  # noqa: E402
import platform_profile as pp  # noqa: E402

GPU_LISTING = """Platform [#1]:
Device [#0]:
  Type : gpu
  Name : Intel(R) Arc(TM) B70 Graphics
  Driver version : 1.6.32224
  Architecture : intel_gpu_bmg_g31
"""
CPU_LISTING = """Platform [#1]:
Device [#0]:
  Type : cpu
  Name : Intel(R) Core(TM) Ultra 9 285K
"""
A = SimpleNamespace(device=0, id="x", kind="iGFX")


class SyclTarget:
    """Answers only the sycl-ls argv (and the sysfs fact query when a listing is usable)."""

    def __init__(self, rc, out, err, is_local=False):
        self.rc, self.out, self.err, self.is_local = rc, out, err, is_local
        self.argvs = []

    def tmp(self, name):
        return "/tmp/fake/" + name

    def run(self, cmd, timeout=None, cwd=None):
        cmd = [str(c) for c in cmd]
        self.argvs.append(cmd)
        if cmd[0] == "env" and cmd[-1] == "--verbose":
            return self.rc, self.out, self.err
        if cmd[0] == "sh":
            return 0, "MEMKB=1048576\nVENDOR=0x8086\nDEVICE=0xe223\nDRIVER=xe\n", ""
        return 1, "", "not stubbed"


def test_sycl_ls_missing_binary_is_not_reported_as_no_gpu():
    t = SyclTarget(127, "", "env: 'sycl-ls': No such file or directory")
    with pytest.raises(pl.EnvError) as e:
        pl.query_device_linux(A, t, 0)
    assert "sycl-ls not found" in str(e.value)
    assert "no gpu device" not in str(e.value)


def test_sycl_ls_missing_binary_text_names_the_fix_command():
    t = SyclTarget(127, "", "env: 'sycl-ls': No such file or directory")
    with pytest.raises(pl.EnvError) as e:
        pl.sycl_ls_text(t)
    assert "machine_facts.py --path-export" in str(e.value) and "setvars.sh" in str(e.value)


def test_sycl_ls_rc1_without_listing_names_rc_and_stderr_tail():
    t = SyclTarget(1, "", "first line\nlibze_loader: cannot open shared object")
    with pytest.raises(pl.EnvError) as e:
        pl.query_device_linux(A, t, 0)
    msg = str(e.value)
    assert "sycl-ls exited 1" in msg and "cannot open shared object" in msg and "first line" not in msg


def test_sycl_ls_rc1_with_a_usable_gpu_block_is_accepted_and_logged(capsys):
    t = SyclTarget(1, GPU_LISTING, "warning: something")
    entry, smbios, driver = pl.query_device_linux(A, t, 0)
    assert entry["name"].startswith("Intel") and driver == "1.6.32224"
    assert "rc 1" in capsys.readouterr().err


def test_sycl_ls_cpu_only_listing_keeps_no_gpu_text_and_names_the_types_seen():
    t = SyclTarget(0, CPU_LISTING, "")
    with pytest.raises(pl.EnvError) as e:
        pl.query_device_linux(A, t, 0)
    assert "no gpu device #0" in str(e.value) and "cpu" in str(e.value)


def _local_target(monkeypatch, listing):
    import oneapi_env
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: "/opt/intel/oneapi/compiler/latest/bin/sycl-ls")
    return SyclTarget(0, listing, "", is_local=True)


def test_sycl_ls_cpu_only_listing_without_setvars_names_setvars(monkeypatch):
    monkeypatch.delenv("SETVARS_COMPLETED", raising=False)
    with pytest.raises(pl.EnvError) as e:
        pl.query_device_linux(A, _local_target(monkeypatch, CPU_LISTING), 0)
    msg = str(e.value)
    assert "no gpu device #0" in msg and "SETVARS_COMPLETED" in msg and "setvars.sh" in msg


def test_sycl_ls_cpu_only_listing_with_setvars_loaded_does_not_blame_it(monkeypatch):
    monkeypatch.setenv("SETVARS_COMPLETED", "1")
    with pytest.raises(pl.EnvError) as e:
        pl.query_device_linux(A, _local_target(monkeypatch, CPU_LISTING), 0)
    assert "no gpu device #0" in str(e.value) and "SETVARS_COMPLETED" not in str(e.value)


def test_sycl_ls_remote_target_does_not_blame_the_local_environment(monkeypatch):
    monkeypatch.delenv("SETVARS_COMPLETED", raising=False)
    with pytest.raises(pl.EnvError) as e:
        pl.query_device_linux(A, SyclTarget(0, CPU_LISTING, ""), 0)
    assert "no gpu device #0" in str(e.value) and "SETVARS_COMPLETED" not in str(e.value)


def test_sycl_ls_rc0_gpu_listing_parses():
    t = SyclTarget(0, GPU_LISTING, "")
    entry, smbios, driver = pl.query_device_linux(A, t, 0)
    assert entry["name"].startswith("Intel") and smbios["pci_id"] == "8086:e223"


def test_sycl_ls_remote_target_keeps_the_bare_name():
    t = SyclTarget(0, GPU_LISTING, "")
    pl.sycl_ls_text(t)
    assert t.argvs[0] == pl.LINUX_ENV + ["sycl-ls", "--verbose"]


def test_sycl_ls_local_target_runs_the_resolved_path(monkeypatch):
    import oneapi_env
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: "/opt/intel/oneapi/compiler/latest/bin/sycl-ls")
    monkeypatch.setattr(oneapi_env, "oneapi_lib_dirs", lambda exe: [])
    t = SyclTarget(0, GPU_LISTING, "", is_local=True)
    pl.sycl_ls_text(t)
    assert t.argvs[0] == pl.LINUX_ENV + ["/opt/intel/oneapi/compiler/latest/bin/sycl-ls", "--verbose"]


def test_sycl_ls_local_target_prepends_oneapi_lib_dirs_when_missing(monkeypatch, tmp_path):
    import oneapi_env
    oneapi = tmp_path / "intel" / "oneapi"
    exe = _exe(oneapi / "compiler" / "2026.2" / "bin" / "sycl-ls")
    comp_lib = oneapi / "compiler" / "2026.2" / "lib"
    umf_lib = oneapi / "umf" / "latest" / "lib"
    comp_lib.mkdir(parents=True)
    umf_lib.mkdir(parents=True)
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: str(exe))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib")
    t = SyclTarget(0, GPU_LISTING, "", is_local=True)
    pl.sycl_ls_text(t)
    argv = t.argvs[0]
    assert argv[:2] == pl.LINUX_ENV
    assert argv[2].startswith("LD_LIBRARY_PATH=")
    assert str(comp_lib) in argv[2] and str(umf_lib) in argv[2]
    assert argv[3:] == [str(exe), "--verbose"]


def test_sycl_ls_local_target_without_the_tool_never_runs_env(monkeypatch):
    import oneapi_env
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: None)
    t = SyclTarget(0, GPU_LISTING, "", is_local=True)
    with pytest.raises(pl.EnvError) as e:
        pl.sycl_ls_text(t)
    assert "sycl-ls not found" in str(e.value) and t.argvs == []


# ---- the three call sites of platform_profile go through the helper ----

def _boom(tgt):
    raise pl.EnvError("sentinel from sycl_ls_text")


def test_sycl_ls_build_probe_uses_the_helper(monkeypatch):
    monkeypatch.setattr(pl, "sycl_ls_text", _boom)
    with pytest.raises(pl.EnvError, match="sentinel from sycl_ls_text"):
        pp.build_probe(SyclTarget(0, GPU_LISTING, ""), "bw_probe")


def test_sycl_ls_live_linux_uses_the_helper(monkeypatch):
    monkeypatch.setattr(pl, "sycl_ls_text", _boom)
    with pytest.raises(pl.EnvError, match="sentinel from sycl_ls_text"):
        pp._live_linux(SimpleNamespace(device=0), SyclTarget(0, GPU_LISTING, ""), 1, {}, {}, None, {})


def test_sycl_ls_build_probe_missing_binary_text():
    t = SyclTarget(127, "", "env: 'sycl-ls': No such file or directory")
    with pytest.raises(pl.EnvError, match="sycl-ls not found"):
        pp.build_probe(t, "bw_probe")


# ---- platform_measure: same helper, exit code checked ----

def _stub_run(monkeypatch, rc, out, err):
    def fake(argv, **kw):
        return subprocess.CompletedProcess(argv, rc, out, err)
    monkeypatch.setattr(platform_measure.subprocess, "run", fake)


def test_sycl_ls_platform_measure_rc1_is_reported_as_failure(monkeypatch, capsys):
    import oneapi_env
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: "/x/sycl-ls")
    _stub_run(monkeypatch, 1, "", "libze_loader: cannot open shared object")
    rc = platform_measure.main(["--id", "ptl", "--kind", "iGFX"])
    err = capsys.readouterr().err
    assert rc == 2 and "sycl-ls exited 1" in err and "no gpu device" not in err


def test_sycl_ls_platform_measure_rc0_gpu_listing_prints_the_entry(monkeypatch, capsys):
    import oneapi_env
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: "/x/sycl-ls")
    _stub_run(monkeypatch, 0, GPU_LISTING, "")
    assert platform_measure.main(["--id", "ptl", "--kind", "iGFX"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "ptl"


def test_sycl_ls_platform_measure_missing_tool_says_not_found(monkeypatch, capsys):
    import oneapi_env
    monkeypatch.setattr(oneapi_env, "find_tool", lambda name, env=None: None)
    assert platform_measure.main(["--id", "ptl", "--kind", "iGFX"]) == 2
    assert "sycl-ls not found" in capsys.readouterr().err


# ---- oneapi_env ----

def _exe(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _is(found, expected: Path) -> bool:
    """find_tool returned exactly `expected` (Path compares the path, not its separator spelling)."""
    return found is not None and Path(found) == expected


def test_sycl_ls_find_tool_prefers_path_then_toolchain_dirs(tmp_path):
    import oneapi_env
    # The executable as the platform names it: shutil.which on Windows only matches a PATHEXT suffix (sycl-ls.exe).
    exe = "sycl-ls.exe" if os.name == "nt" else "sycl-ls"
    home = tmp_path / "home"
    on_path = _exe(tmp_path / "bin" / exe)
    in_home = _exe(home / "intel" / "oneapi" / "compiler" / "latest" / "bin" / exe)
    env = {"HOME": str(home), "PATH": str(on_path.parent)}
    assert _is(oneapi_env.find_tool("sycl-ls", env), on_path)  # PATH wins over the toolchain dir
    env = {"HOME": str(home), "PATH": str(tmp_path / "empty")}
    assert _is(oneapi_env.find_tool("sycl-ls", env), in_home)
    assert oneapi_env.find_tool("sycl-ls", {"HOME": str(tmp_path / "none"), "PATH": ""}) is None or \
        Path("/opt/intel/oneapi/compiler/latest/bin/sycl-ls").is_file()


def test_sycl_ls_hint_names_both_fix_commands():
    import oneapi_env
    assert "machine_facts.py --path-export" in oneapi_env.ONEAPI_HINT
    assert "/opt/intel/oneapi/setvars.sh" in oneapi_env.ONEAPI_HINT


def test_sycl_ls_machine_facts_shares_the_toolchain_dirs():
    import machine_facts
    import oneapi_env
    assert machine_facts.TOOLCHAIN_DIRS is oneapi_env.TOOLCHAIN_DIRS
