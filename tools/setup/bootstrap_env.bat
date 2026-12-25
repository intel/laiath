@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

setlocal EnableDelayedExpansion

:: tools/setup/bootstrap_env.bat — Automated cross-platform environment setup for LAIATH on Windows
:: Creates local workspace virtual environment (.venv), installs harness requirements,
:: initializes required git submodules, and verifies build toolchains.
:: Prerequisites: git and Python 3.10 or newer. Parentheses stay out of echo text,
:: because inside an if block a closing parenthesis ends the block early.
:: Not run on Windows by its author; static review only.
::
:: Install permission gate: this script installs software, so it changes nothing until the user has approved.
::   bootstrap_env.bat --plan       print what it would install, change nothing
::   bootstrap_env.bat --approved   run after the user said yes (or LAIATH_INSTALL_APPROVED=1)
::   no argument                    print the plan and exit 10 (an agent asks the user first with AskUserQuestion)

set "SCRIPT_DIR=%~dp0"
set "REPO_ROOT=%SCRIPT_DIR%..\.."
cd /d "%REPO_ROOT%"

echo === [LAIATH] Starting Windows Environment Bootstrap ===

set "APPROVED=%LAIATH_INSTALL_APPROVED%"
set "PLAN_ONLY="
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--approved" set "APPROVED=1"
if /i "%~1"=="--plan" set "PLAN_ONLY=1"
shift
goto parse_args
:args_done
echo Install plan, nothing is changed until it is approved:
echo   - create the virtual environment .venv when it is missing
echo   - pip install --upgrade pip, then every package of requirements-harness.txt into .venv
echo   - not installed here (Windows, manual, see docs/setup/PREFLIGHT_GUIDE.md): Python, rustup 1.88.0, oneAPI; the Linux script covers these steps
if defined PLAN_ONLY exit /b 0
if not defined APPROVED (
    echo APPROVAL NEEDED: nothing was installed. Get the user permission for the list above, then run with --approved. >&2
    exit /b 10
)

:: Install report: every step adds one line (installed / present / failed); the file is printed at the end so a
:: headless run (LAIATH_HEADLESS_GOAL=1) can copy it into its final report.
if not defined LAIATH_SCRATCH_DIR set "LAIATH_SCRATCH_DIR=%LOCALAPPDATA%\laiath-setup"
if not exist "%LAIATH_SCRATCH_DIR%" mkdir "%LAIATH_SCRATCH_DIR%"
set "REPORT_FILE=%LAIATH_SCRATCH_DIR%\bootstrap-report.txt"
> "%REPORT_FILE%" echo === [LAIATH] Install report (%DATE% %TIME%) ===

:: 0. Prerequisite the script itself needs
where git.exe >nul 2>&1
if !errorlevel! neq 0 (
    echo ERROR: git not found on PATH. Install Git for Windows first. >&2
    exit /b 1
)

:: 1. Discover host Python 3
set "HOST_PYTHON="
where py.exe >nul 2>&1
if !errorlevel! equ 0 (
    set "HOST_PYTHON=py -3"
) else (
    where python.exe >nul 2>&1
    if !errorlevel! equ 0 (
        set "HOST_PYTHON=python"
    )
)

if "%HOST_PYTHON%"=="" (
    echo ERROR: No Python 3 interpreter found on PATH. >&2
    echo Install Python 3.10 or newer from python.org and tick the Add Python to PATH box. >&2
    exit /b 1
)

echo Found host Python: %HOST_PYTHON%

:: 2. Initialize Git Submodules
rem no submodule step: llguidance/toktrie come from crates.io, see laiath/Cargo.toml


:: 3. Create / Verify Workspace Virtual Environment (.venv)
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment at .venv ...
    %HOST_PYTHON% -m venv --system-site-packages .venv
    if !errorlevel! neq 0 (
        echo ERROR: Failed to create virtual environment. >&2
        >> "%REPORT_FILE%" echo   - failed: virtual environment .venv
        goto report_fail
    )
    >> "%REPORT_FILE%" echo   - installed: virtual environment %CD%\.venv ^(--system-site-packages, %HOST_PYTHON%^)
) else (
    >> "%REPORT_FILE%" echo   - present: virtual environment %CD%\.venv
)

set "VENV_PYTHON=%REPO_ROOT%\.venv\Scripts\python.exe"
echo Upgrading pip and installing requirements-harness.txt...
"%VENV_PYTHON%" -m pip freeze --local > "%LAIATH_SCRATCH_DIR%\pip-before.txt" 2>nul
"%VENV_PYTHON%" -m pip install --upgrade pip --quiet
"%VENV_PYTHON%" -m pip install -r requirements-harness.txt --quiet
if !errorlevel! neq 0 (
    echo ERROR: pip install failed. Check the proxy settings and network. >&2
    >> "%REPORT_FILE%" echo   - failed: pip install -r requirements-harness.txt into .venv
    goto report_fail
)
"%VENV_PYTHON%" -m pip freeze --local > "%LAIATH_SCRATCH_DIR%\pip-after.txt" 2>nul
"%VENV_PYTHON%" -c "import sys; b=set(open(sys.argv[1]).read().split()); n=sorted(set(open(sys.argv[2]).read().split())-b); print('  - installed into .venv (pip, requirements-harness.txt): '+' '.join(n) if n else '  - present: requirements-harness.txt packages in .venv')" "%LAIATH_SCRATCH_DIR%\pip-before.txt" "%LAIATH_SCRATCH_DIR%\pip-after.txt" >> "%REPORT_FILE%"

:: 4. Toolchain Verification
echo Verifying compilers and toolchains...
where cargo.exe >nul 2>&1
if !errorlevel! equ 0 (
    echo   [OK] Rust toolchain detected.
    >> "%REPORT_FILE%" echo   - present: Rust toolchain ^(cargo on PATH^)
) else (
    echo   [WARN] Rust cargo not found on PATH. Target Rust 1.88.0.
    >> "%REPORT_FILE%" echo   - not installed ^(manual^): Rust 1.88.0 toolchain, cargo not on PATH
)

where icpx.exe >nul 2>&1
if !errorlevel! equ 0 (
    echo   [OK] Intel oneAPI compiler icpx detected.
    >> "%REPORT_FILE%" echo   - present: Intel oneAPI compiler ^(icpx on PATH^)
) else (
    echo   [WARN] Intel oneAPI DPC++ compiler icpx not found on PATH.
    echo          Ensure Intel oneAPI environment variables are configured.
    >> "%REPORT_FILE%" echo   - not installed ^(manual^): Intel oneAPI compiler, icpx not on PATH
)

echo === [LAIATH] Windows Bootstrap complete! ===
echo Virtual environment ready at: .venv
echo To activate manually: .venv\Scripts\activate.bat
>> "%REPORT_FILE%" echo   - exit 0
type "%REPORT_FILE%"
echo Install report written to %REPORT_FILE%
exit /b 0

:report_fail
>> "%REPORT_FILE%" echo   - exit 1: the steps after the failed one did not run
type "%REPORT_FILE%"
echo Install report written to %REPORT_FILE%
exit /b 1
