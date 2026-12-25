# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""gpu_env_probe.sh: PATH extension from one toolchain list, fix text that follows the disk, no cwd leak.

Each test runs the real script with a fake HOME and a PATH that holds only symlinks to the base tools the
script needs (no cargo, rustc, rustup or icpx), inside a temp directory that plays the repo checkout.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
PROBE = SCRIPTS / "gpu_env_probe.sh"
sys.path.insert(0, str(SCRIPTS))

import machine_facts  # noqa: E402

BASE_TOOLS = ("sed", "grep", "head", "tail", "df", "awk", "ls", "id", "tr", "printenv", "dirname", "timeout",
              "cat", "uname", "mkdir")
PIN = "1.88.0"

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")


def _exe(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def sh_path(tmp_path):
    """Path under tmp_path -> the form the probe's shell prints and reads (`/c/...` under MSYS, unchanged on Linux).
    A drive form (`C:\\...`) holds a colon, which a POSIX PATH entry cannot carry."""
    root = subprocess.run([shutil.which("sh"), "-c", "pwd"], cwd=tmp_path, capture_output=True, text=True,
                          check=True).stdout.strip()
    return lambda p: root + "/" + Path(p).relative_to(tmp_path).as_posix()


@pytest.fixture
def box(tmp_path, sh_path):
    """(cwd, home, env): cwd is the fake checkout, PATH holds only base tools and python3."""
    home = tmp_path / "home"
    home.mkdir()
    base = tmp_path / "basebin"
    base.mkdir()
    # One exec wrapper per tool, not a symlink: an MSYS tool started through a link looks for its runtime DLL next
    # to the link and exits 127.
    for t in BASE_TOOLS:
        p = shutil.which(t)
        if p:
            _exe(base / t, "exec '%s' \"$@\"" % p)
    _exe(base / "python3", "exec '%s' \"$@\"" % sys.executable)
    cwd = tmp_path / "checkout"
    (cwd / "laiath").mkdir(parents=True)
    (cwd / "laiath" / "rust-toolchain.toml").write_text(f'[toolchain]\nchannel = "{PIN}"\n', encoding="utf-8")
    # LAIATH_PROBE_SYSROOT points the probe's absolute directories (/opt/intel/oneapi) into the temp dir: a system oneAPI cannot change a result.
    env = {"HOME": sh_path(home), "PATH": str(base), "LAIATH_PROBE_SYSROOT": sh_path(tmp_path / "sysroot")}
    return cwd, home, env


def run_probe(cwd, env, *args):
    r = subprocess.run([shutil.which("sh"), str(PROBE), *args], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=120)
    lines = {}
    for ln in r.stdout.splitlines():
        parts = ln.split(" ", 3)
        if len(parts) >= 3 and parts[0] == "PROBE":
            lines[parts[1]] = (parts[2], parts[3] if len(parts) > 3 else "")
    return lines


def test_tool_found_only_through_extended_path(box, sh_path):
    cwd, home, env = box
    assert run_probe(cwd, env)["cargo"][0] == "fail"  # nothing installed: the baseline the next asserts differ from
    _exe(home / ".cargo" / "bin" / "cargo", "exit 0")
    _exe(home / ".cargo" / "bin" / "rustup", 'echo "%s-x86_64-unknown-linux-gnu (default)"' % PIN)
    _exe(home / "intel" / "oneapi" / "compiler" / "latest" / "bin" / "icpx", "exit 0")
    assert str(home / ".cargo" / "bin") not in env["PATH"]
    got = run_probe(cwd, env)
    assert got["cargo"] == ("ok", sh_path(home / ".cargo" / "bin" / "cargo"))
    assert got["cargo-fetch"][0] == "ok"
    assert got["host:rust-pin"][0] == "ok"
    assert got["host:oneapi"] == ("ok", sh_path(home / "intel" / "oneapi" / "compiler" / "latest" / "bin" / "icpx"))


def test_fix_text_missing_toolchains(box):
    cwd, _home, env = box
    got = run_probe(cwd, env)
    assert got["host:rust-pin"][0] == "fail"
    assert "fix: the user installs it by hand (docs/setup/PREFLIGHT_GUIDE.md, Linux step 5)" in got["host:rust-pin"][1]
    assert "off PATH" not in got["host:rust-pin"][1]
    assert got["host:oneapi"][0] == "fail"
    assert "the user installs oneAPI by hand (docs/setup/PREFLIGHT_GUIDE.md, Linux step 6" in got["host:oneapi"][1]
    assert "exists at" not in got["host:oneapi"][1]


def test_fix_text_installed_but_off_path(box, sh_path):
    cwd, home, env = box
    tc = home / ".rustup" / "toolchains" / f"{PIN}-x86_64-unknown-linux-gnu"
    (tc / "bin").mkdir(parents=True)
    icpx = _exe(home / "intel" / "oneapi" / "compiler" / "2025.0" / "bin" / "icpx", "exit 0")
    got = run_probe(cwd, env)
    rust = got["host:rust-pin"][1]
    assert got["host:rust-pin"][0] == "fail" and sh_path(tc) in rust and "off PATH" in rust
    assert "rustup toolchain install" not in rust
    oneapi = got["host:oneapi"][1]
    assert got["host:oneapi"][0] == "fail"
    assert f"exists at {sh_path(icpx)}" in oneapi and "off PATH" in oneapi and "setvars.sh" in oneapi
    assert "install the oneAPI base toolkit" not in oneapi


def test_system_oneapi_directory_is_read_through_the_sysroot_prefix(box, tmp_path, sh_path):
    cwd, _home, env = box
    icpx = _exe(tmp_path / "sysroot" / "opt" / "intel" / "oneapi" / "compiler" / "latest" / "bin" / "icpx", "exit 0")
    got = run_probe(cwd, env)
    assert got["host:oneapi"] == ("ok", sh_path(icpx))  # found only because the absolute list entry got the prefix


def test_relative_model_path_resolves_against_the_callers_directory(box):
    cwd, home, env = box
    _exe(home / ".cargo" / "bin" / "cargo", "exit 0")  # the cargo check runs, and used to cd into laiath/
    (cwd / "weights.gguf").write_text("x", encoding="utf-8")
    got = run_probe(cwd, env, "--model", "weights.gguf", "--model", "laiath/rust-toolchain.toml")
    assert got["cargo-fetch"][0] == "ok"
    assert got["model:weights.gguf"][0] == "ok", got["model:weights.gguf"]
    assert got["model:laiath/rust-toolchain.toml"][0] == "ok"


def test_cargo_fetch_still_runs_inside_laiath(box):
    cwd, home, env = box
    _exe(home / ".cargo" / "bin" / "cargo", 'test -f rust-toolchain.toml || { echo "wrong dir $PWD"; exit 1; }')
    assert run_probe(cwd, env)["cargo-fetch"][0] == "ok"


def test_toolchain_list_equals_machine_facts():
    text = PROBE.read_text(encoding="utf-8")
    m = re.search(r"^HOST_TOOLCHAIN_DIRS='([^']*)'", text, re.M)
    assert m, "HOST_TOOLCHAIN_DIRS header line not found"
    assert tuple(m.group(1).split()) == tuple(machine_facts.TOOLCHAIN_DIRS)


def _stub_curl(env, tmp_path, up):
    """Put a curl stub on the probe's PATH: it succeeds only for a URL in `up`, so no network is used."""
    stubs = tmp_path / "curlbin"
    _exe(stubs / "curl", 'for a; do u="$a"; done\ncase " %s " in *" $u "*) exit 0 ;; esac\nexit 7' % " ".join(up))
    env["PATH"] = str(stubs) + os.pathsep + env["PATH"]


def test_hub_primary_reachable(box, tmp_path):
    cwd, _home, env = box
    _stub_curl(env, tmp_path, ["https://huggingface.co"])
    got = run_probe(cwd, env)["host:proxy"]
    assert got[0] == "ok" and "https://huggingface.co reachable" in got[1]


def test_hub_hf_endpoint_is_the_fallback(box, tmp_path):
    cwd, _home, env = box
    env["HF_ENDPOINT"] = "https://mirror-a.example"
    _stub_curl(env, tmp_path, ["https://mirror-a.example"])
    got = run_probe(cwd, env)["host:proxy"]
    assert got[0] == "ok" and "HF_ENDPOINT=https://mirror-a.example" in got[1]


def test_hub_mirror_list_names_the_first_reachable(box, tmp_path):
    cwd, _home, env = box
    env["LAIATH_HF_MIRRORS"] = "https://down.example https://up.example"
    _stub_curl(env, tmp_path, ["https://up.example"])
    got = run_probe(cwd, env)["host:proxy"]
    assert got[0] == "ok" and "HF_ENDPOINT=https://up.example" in got[1]


def test_hub_builtin_default_when_nothing_is_set(box, tmp_path):
    cwd, _home, env = box
    _stub_curl(env, tmp_path, ["https://hf-mirror.com"])
    got = run_probe(cwd, env)["host:proxy"]
    assert got[0] == "ok" and "HF_ENDPOINT=https://hf-mirror.com" in got[1]


def test_hub_all_down_lists_the_tried_hosts(box, tmp_path):
    cwd, _home, env = box
    env["LAIATH_HF_MIRRORS"] = "https://down1.example https://down2.example"
    _stub_curl(env, tmp_path, [])
    got = run_probe(cwd, env)["host:proxy"]
    assert got[0] == "fail"
    assert "https://huggingface.co" in got[1] and "https://down1.example" in got[1] and "https://down2.example" in got[1]
