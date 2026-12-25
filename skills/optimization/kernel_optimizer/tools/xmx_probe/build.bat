@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM Builds a self-contained xmx_probe.exe (icpx/SYCL/ESIMD) and copies every
REM runtime DLL it depends on into this same directory.
REM Same pattern as tools/bw_probe/build.bat -- see its header comment for
REM the setvars.bat / DLL-bundling background.
REM
REM Usage: build.bat [bmg|ptl]   (default bmg = the current B70 box; pass
REM "ptl" to build for the old PTL-H B390 box). The AOT target should match
REM the box you run on for the ISA-optimized path, but a mismatch is not a
REM hard failure -- the SYCL runtime falls back to JIT-compiling the kernel
REM when the embedded AOT image doesn't match the device (confirmed: the old
REM ptl-built probe ran on the B70). Binaries are NOT tracked in git: build
REM this probe once per box (director_agent builds it on demand if the .exe is
REM absent or older than the .cpp) before running it.

set SCRIPT_DIR=%~dp0
set LOGFILE=%SCRIPT_DIR%build_log.txt
if "%1"=="" (set DEVICE=bmg) else (set DEVICE=%1)

echo === xmx_probe build started === > "%LOGFILE%"

if not defined SETVARS_COMPLETED (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >> "%LOGFILE%" 2>&1
)
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin\compiler;C:\Program Files (x86)\Intel\oneAPI\ocloc\2026.1\bin;%PATH%"
set "LIB=C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\lib;%LIB%"

echo === Compiling xmx_probe.exe (-device %DEVICE%) === >> "%LOGFILE%"
call icpx "%SCRIPT_DIR%xmx_probe.cpp" -o "%SCRIPT_DIR%xmx_probe.exe" -fsycl -fsycl-targets=spir64_gen -Xs "-device %DEVICE%" -O2 >> "%LOGFILE%" 2>&1
if errorlevel 1 (
    echo === BUILD FAILED === >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

echo === Collecting runtime DLLs === >> "%LOGFILE%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%..\collect_runtime_dlls.ps1" -ExePath "%SCRIPT_DIR%xmx_probe.exe" >> "%LOGFILE%" 2>&1
if errorlevel 1 (
    echo === DLL COLLECTION FAILED === >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

echo === xmx_probe build OK === >> "%LOGFILE%"
echo ===FINISHED=== >> "%LOGFILE%"
