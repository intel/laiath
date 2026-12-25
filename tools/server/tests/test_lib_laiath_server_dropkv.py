# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for LAIATH_DROPKV_BUDGET -> --dropkv-budget in lib_laiath_server.sh.

Run: python -m pytest tools/server/tests/test_lib_laiath_server_dropkv.py -q
Each test spawns one bash bounded by subprocess.run(timeout=30); no loops.
"""
import os
import shutil
import subprocess
import time
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "lib_laiath_server.sh"
PORT = "18090"
BASE_ENV = {
    "LAIATH_GGUF": "models/x.gguf",
    "LAIATH_BENCH_MTP": "on",
    "LAIATH_MTP_GGUF": "models/h.gguf",
}

# Golden bat for the unset-variable baseline. @WS@ = backslash form of LAIATH_WS.
# The line "  " (two spaces) is the empty ${mmproj_flag} line; keep it.
GOLDEN = (
    "@echo off\n"
    'set "PATH=%SystemRoot%\\System32;%SystemRoot%;%SystemRoot%\\System32\\Wbem;'
    '%SystemRoot%\\System32\\WindowsPowerShell\\v1.0;%PATH%"\n'
    'set "ONEAPI=C:\\Program Files (x86)\\Intel\\oneAPI"\n'
    'set "PATH=%ONEAPI%\\compiler\\latest\\bin;%ONEAPI%\\dnnl\\latest\\bin;'
    "%ONEAPI%\\mkl\\latest\\bin;%ONEAPI%\\tbb\\latest\\bin;%ONEAPI%\\ocloc\\latest\\bin;"
    "%ONEAPI%\\umf\\latest\\bin;%ONEAPI%\\tcm\\latest\\bin;%ONEAPI%\\ippcp\\latest\\bin;"
    '%PATH%"\n'
    "cd /d @WS@\n"
    "set RUST_LOG=info\n"
    "set LAIATH_LOG_FORMAT=text\n"
    "target\\release\\laiath-api.exe ^\n"
    "  --gguf models\\x.gguf ^\n"
    "  --max-ctx 8192 ^\n"
    "  --max-concurrent 4 ^\n"
    "  --max-tokens 512 ^\n"
    "  --kv-cache-dtype bf16 ^\n"
    "  --host 127.0.0.1 ^\n"
    f"  --port {PORT} ^\n"
    "  --mtp-gguf models\\h.gguf ^\n"
    "  --no-dflash2 ^\n"
    "  \n"
    "echo [laiath] exit code: %ERRORLEVEL%\n"
)


def _bash():
    b = os.environ.get("LAIATH_BASH") or shutil.which("bash")
    assert b, "bash not found; set LAIATH_BASH"
    assert "system32" not in b.lower().replace("\\", "/"), (
        f"bash resolved to the WSL launcher ({b}); set LAIATH_BASH to git-bash"
    )
    return b


def _run(tmp_path, script, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_")}
    env.update({"LAIATH_WS": tmp_path.as_posix(), "LAIATH_PORT": PORT})
    env.update(extra or {})
    full = f'source "{LIB.as_posix()}"\n{script}'
    return subprocess.run(
        [_bash(), "-c", full], env=env, capture_output=True, text=True, timeout=30
    )


def _write_bat(tmp_path, extra):
    r = _run(tmp_path, "_laiath_write_bat", {**BASE_ENV, **extra})
    assert r.returncode == 0, r.stderr
    return (tmp_path / "run_laiath_api_bench.bat").read_bytes().decode()


def test_bat_unset_golden(tmp_path):
    got = _write_bat(tmp_path, {})
    ws = tmp_path.as_posix().replace("/", "\\")
    assert got == GOLDEN.replace("@WS@", ws)


def test_bat_dropkv_flag(tmp_path):
    base = _write_bat(tmp_path, {}).split("\n")
    got = _write_bat(tmp_path, {"LAIATH_DROPKV_BUDGET": "0.25"}).split("\n")
    assert len(got) == len(base)
    i = got.index("  --no-dflash2 ^")
    assert got[i + 1] == "   --dropkv-budget 0.25"
    joined = " ".join(x.strip().rstrip("^").strip() for x in got[got.index("target\\release\\laiath-api.exe ^"):i + 2])
    assert joined.endswith("--dropkv-budget 0.25")


def _linux_argv(tmp_path, extra, help_text=""):
    rel = tmp_path / "target" / "release"
    rel.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "argv.txt"
    out.unlink(missing_ok=True)
    fake = rel / "laiath-api"
    fake.write_text(f'#!/usr/bin/env bash\nif [ "$1" = "--help" ]; then printf \'%s\\n\' "{help_text}"; exit 0; fi\nprintf \'%s\\n\' "$@" > "{out.as_posix()}.tmp"\nmv "{out.as_posix()}.tmp" "{out.as_posix()}"\n')
    fake.chmod(0o755)
    script = "_laiath_is_windows() { return 1; }\n_LAIATH_BIN=laiath-api\n_laiath_launch_linux\n"
    r = _run(tmp_path, script, {**BASE_ENV, **extra})
    assert r.returncode == 0, r.stderr
    deadline = time.time() + 10
    while time.time() < deadline and not out.exists():
        time.sleep(0.1)
    assert out.exists(), "fake laiath-api did not record argv within 10 s"
    return out.read_text().splitlines()


def test_linux_argv_dropkv(tmp_path):
    on = _linux_argv(tmp_path, {"LAIATH_DROPKV_BUDGET": "0.25"})
    assert on[-2:] == ["--dropkv-budget", "0.25"]
    off = _linux_argv(tmp_path, {})
    assert off == on[:-2]


def test_resolver_set_e(tmp_path):
    script = 'set -euo pipefail\nf="$(_laiath_resolve_dropkv_flag)"\nprintf \'[%s]\' "$f"\n'
    r = _run(tmp_path, script)
    assert r.returncode == 0 and r.stdout == "[]", (r.stdout, r.stderr)
    r = _run(tmp_path, script, {"LAIATH_DROPKV_BUDGET": "0.25"})
    assert r.returncode == 0 and r.stdout == "[--dropkv-budget 0.25]", (r.stdout, r.stderr)


def test_linux_argv_enable_admin_probe(tmp_path):
    for help_text, want in (("  --enable-admin  mount admin routes", True), ("  --port <PORT>", False)):
        argv = _linux_argv(tmp_path, {}, help_text)
        assert ("--enable-admin" in argv) == want, (help_text, argv)
