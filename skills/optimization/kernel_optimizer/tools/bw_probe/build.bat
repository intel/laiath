@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM Builds a self-contained bw_probe.exe (icpx/SYCL/ESIMD) and copies every
REM runtime DLL it depends on into this same directory.
REM Usage: build.bat [bmg|ptl]   (default bmg = the current B70 box; pass
REM "ptl" to build for the old PTL-H B390 box). The AOT target should match
REM the box you run on for the ISA-optimized path, but a mismatch is not a
REM hard failure -- the SYCL runtime falls back to JIT-compiling the kernel
REM when the embedded AOT image doesn't match the device (confirmed: the old
REM ptl-built probe ran on the B70). Binaries are NOT tracked in git: build
REM this probe once per box (director_agent builds it on demand if the .exe is
REM absent or older than the .cpp) before running it.
REM Run via: powershell -File ..\run_batch_polled.ps1 -BatPath build.bat -LogPath build_log.txt
REM (direct `cmd /c build.bat` also works but may hang on setvars.bat's
REM background children if invoked through a wrapper that waits on the full
REM process tree -- see run_batch_polled.ps1's header comment.)

set SCRIPT_DIR=%~dp0
set LOGFILE=%SCRIPT_DIR%build_log.txt
if "%1"=="" (set DEVICE=bmg) else (set DEVICE=%1)

echo === bw_probe build started === > "%LOGFILE%"

REM setvars.bat's own oneAPI-component vars.bat chain is broken on this box
REM (every component logs "'vars.bat' is not recognized") but its VS/vcvarsall
REM portion still works (sets LIB/INCLUDE/PATH for the MSVC host-side linker)
REM -- still source it, then add icpx/ocloc/libmmd directly since setvars
REM itself never gets to them.
if not defined SETVARS_COMPLETED (
    call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" >> "%LOGFILE%" 2>&1
)
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin\compiler;C:\Program Files (x86)\Intel\oneAPI\ocloc\2026.1\bin;%PATH%"
set "LIB=C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\lib;%LIB%"

echo === Compiling bw_probe.exe (-device %DEVICE%) === >> "%LOGFILE%"
call icpx "%SCRIPT_DIR%bw_probe.cpp" -o "%SCRIPT_DIR%bw_probe.exe" -fsycl -fsycl-targets=spir64_gen -Xs "-device %DEVICE%" -O2 >> "%LOGFILE%" 2>&1
if errorlevel 1 (
    echo === BUILD FAILED === >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

echo === Collecting runtime DLLs === >> "%LOGFILE%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%..\collect_runtime_dlls.ps1" -ExePath "%SCRIPT_DIR%bw_probe.exe" >> "%LOGFILE%" 2>&1
if errorlevel 1 (
    echo === DLL COLLECTION FAILED === >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

echo === bw_probe build OK === >> "%LOGFILE%"
echo ===FINISHED=== >> "%LOGFILE%"
