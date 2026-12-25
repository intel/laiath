# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""install_tools_windows.py CLI: install-only proxy flags and the fatal RC_FAIL line.

Nothing here downloads or runs pip/winget: resolve_* / install_* are replaced, and every proxy env name is
restored by monkeypatch after each test (apply_proxy_args writes this process's os.environ only).
"""
import subprocess
import sys

import pytest

import install_tools_windows as itw

PX = "http://<proxy-host>:<port>"
NAMES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy")


@pytest.fixture
def clean_env(monkeypatch):
    for n in NAMES:  # setenv first so monkeypatch restores the original value (or absence) afterwards
        monkeypatch.setenv(n, "x")
        monkeypatch.delenv(n)
    monkeypatch.setattr(sys, "platform", "win32")
    return monkeypatch


def _tools(monkeypatch, have, calls, results=None):
    """have: set of tool names that resolve; an install call adds its tool unless results says it fails."""
    results = results or {}
    path = {"procdump": "C:/t/procdump64.exe", "pyspy": "C:/t/py-spy.exe", "cdb": "C:/t/cdb.exe"}
    for tool in path:
        monkeypatch.setattr(itw, "resolve_" + tool, lambda tool=tool: path[tool] if tool in have else None)

    def installer(tool):
        def run(*a, **kw):
            calls.append((tool, kw))
            res = results.get(tool)
            if isinstance(res, Exception):
                raise res
            if res is not None and res.returncode != 0:
                return res
            have.add(tool)
            return res
        return run

    monkeypatch.setattr(itw, "install_procdump", installer("procdump"))
    monkeypatch.setattr(itw, "install_pyspy", installer("pyspy"))
    monkeypatch.setattr(itw, "install_cdb", installer("cdb"))
    monkeypatch.setattr(itw, "resolve_pyspy_test_py", lambda p, install: "default")


def test_apply_proxy_args_sets_process_env_only(clean_env):
    import os
    assert itw.apply_proxy_args(PX, PX) == PX
    assert os.environ["HTTPS_PROXY"] == PX and os.environ["HTTP_PROXY"] == PX
    assert itw.apply_proxy_args(direct=True) is None
    assert not [n for n in NAMES[:6] if os.environ.get(n)]
    assert os.environ["NO_PROXY"] == "*"  # urllib/pip also bypass the Internet Settings proxy


def test_success_with_proxy_flags_passes_proxy_to_winget(clean_env, capsys):
    calls = []
    _tools(clean_env, set(), calls)
    assert itw.main(["--https-proxy", PX, "--http-proxy", PX]) == 0
    err = capsys.readouterr().err
    assert "RC_FAIL" not in err
    assert [c[0] for c in calls] == ["procdump", "pyspy", "cdb"]
    assert calls[2][1] == {"proxy": PX}


def test_download_failure_is_fatal_and_names_the_proxy(clean_env, capsys):
    calls = []
    _tools(clean_env, set(), calls, {"procdump": itw.DownloadFailed("https://x (refused)")})
    assert itw.main(["--https-proxy", "http://127.0.0.1:9"]) == 1
    err = capsys.readouterr().err
    assert "DOWNLOAD-FAILED https://x (refused)" in err
    assert "RC_FAIL capture-tools: procdump download failed (install https_proxy=http://127.0.0.1:9)" in err
    assert [c[0] for c in calls] == ["procdump"]  # stops at the first failed step


def test_pip_nonzero_is_fatal(clean_env, capsys):
    calls = []
    bad = subprocess.CompletedProcess(["pip"], 1)
    _tools(clean_env, {"procdump"}, calls, {"pyspy": bad})
    assert itw.main(["--direct"]) == 1
    err = capsys.readouterr().err
    assert "RC_FAIL capture-tools: pip install py-spy failed (install https_proxy=unset)" in err
    assert [c[0] for c in calls] == ["pyspy"]


def test_winget_exception_is_fatal(clean_env, capsys):
    calls = []
    _tools(clean_env, {"procdump", "pyspy"}, calls, {"cdb": FileNotFoundError("winget")})
    assert itw.main([]) == 1
    err = capsys.readouterr().err
    assert "INSTALL-ERROR winget install Microsoft.WinDbg: winget" in err
    assert "RC_FAIL capture-tools: winget install Microsoft.WinDbg failed" in err


def test_tool_still_missing_after_install_is_fatal(clean_env, capsys, monkeypatch):
    calls = []
    _tools(clean_env, {"procdump", "pyspy"}, calls)
    monkeypatch.setattr(itw, "install_cdb", lambda **kw: None)  # "succeeds" but cdb never resolves
    assert itw.main([]) == 1
    captured = capsys.readouterr()
    assert "cdb=missing" in captured.out
    assert "RC_FAIL capture-tools: post-install check (cdb/procdump/py-spy resolve) failed" in captured.err


def test_check_reports_without_rc_fail_or_install(clean_env, capsys):
    calls = []
    _tools(clean_env, set(), calls)
    assert itw.main(["--check"]) == 1
    assert calls == []
    assert "RC_FAIL" not in capsys.readouterr().err


def test_inherited_proxy_reaches_winget(clean_env):
    clean_env.setenv("HTTPS_PROXY", PX)
    calls = []
    _tools(clean_env, {"procdump", "pyspy"}, calls)
    assert itw.main([]) == 0
    assert calls == [("cdb", {"proxy": PX})]


def test_direct_excludes_proxy_flags(clean_env):
    with pytest.raises(SystemExit) as e:
        itw.main(["--direct", "--https-proxy", PX])
    assert e.value.code == 2
