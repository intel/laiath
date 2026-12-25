@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

setlocal EnableDelayedExpansion

:: .claude/hooks/preflight.bat - pre-flight environment checker for Windows.
:: Run by hand for a diagnostic. The registered start-up check is the
:: <preflight-check> block that session-start.py writes into the session context.
:: Parentheses stay out of echo text: inside an if block a ")" ends the block early.
:: Not run on Windows by its author; static review only.

set "PROJECT_DIR=%CLAUDE_PROJECT_DIR%"
if "%PROJECT_DIR%"=="" set "PROJECT_DIR=%~dp0..\.."

set "FAILED=0"
set "PY_BIN="

:: 1. Discover Python
if exist "%PROJECT_DIR%\.venv\Scripts\python.exe" set "PY_BIN=%PROJECT_DIR%\.venv\Scripts\python.exe"
if not defined PY_BIN call :find_py
if not defined PY_BIN goto :no_python

:: Version 3.10 or newer
%PY_BIN% -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" >nul 2>&1
if !errorlevel! neq 0 (
    echo [X] Python is older than 3.10. Install Python 3.10 or newer. >&2
    set "FAILED=1"
)
%PY_BIN% -c "import yaml" >nul 2>&1
if !errorlevel! neq 0 (
    echo [X] Python package pyyaml is missing. Install it by hand, see docs\setup\PREFLIGHT_GUIDE.md (Windows step 3) >&2
    set "FAILED=1"
)
%PY_BIN% -c "import jsonschema" >nul 2>&1
if !errorlevel! neq 0 (
    echo [X] Python package jsonschema is missing. Install it by hand, see docs\setup\PREFLIGHT_GUIDE.md (Windows step 3) >&2
    set "FAILED=1"
)
%PY_BIN% -c "import pytest" >nul 2>&1
if !errorlevel! neq 0 echo [!] Python package pytest is missing; it is needed to run tests. >&2
goto :submodule

:find_py
where py.exe >nul 2>&1
if !errorlevel! equ 0 (
    set "PY_BIN=py -3"
    exit /b 0
)
where python.exe >nul 2>&1
if !errorlevel! equ 0 set "PY_BIN=python"
exit /b 0

:no_python
echo [X] Python 3 not found in .venv or on PATH. Install Python 3.10 or newer from python.org. >&2
set "FAILED=1"

:submodule
:: 2. (no submodule check: llguidance comes from crates.io)

:: 3. Rust toolchain
where cargo.exe >nul 2>&1
if !errorlevel! neq 0 echo [!] cargo not found on PATH. It is needed to build laiath, Rust 1.88.0. >&2

:: 4. Proxy sanity: a configured proxy that does not answer breaks every download
set "P_URL=%HTTPS_PROXY%"
if "%P_URL%"=="" set "P_URL=%HTTP_PROXY%"
if "%P_URL%"=="" goto :report
where curl.exe >nul 2>&1
if !errorlevel! neq 0 goto :report
curl.exe -s -o nul --connect-timeout 3 -x "%P_URL%" https://pypi.org >nul 2>&1
if !errorlevel! neq 0 echo [!] Configured proxy %P_URL% did not answer. Outside its network, unset HTTP_PROXY and HTTPS_PROXY. >&2

:report
if "%FAILED%"=="1" (
    echo ====================================================================== >&2
    echo [LAIATH PRE-FLIGHT ERROR] Windows environment prerequisites missing >&2
    echo ACTION REQUIRED: install the missing items by hand, nothing is installed for you: >&2
    echo   docs\setup\PREFLIGHT_GUIDE.md (Windows install steps)   what is checked: docs\setup\PREFLIGHT_GUIDE.md >&2
    echo ====================================================================== >&2
    exit /b 1
)

echo [LAIATH PRE-FLIGHT] Windows environment checks passed.
exit /b 0
