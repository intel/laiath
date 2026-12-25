@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM Behind a corporate proxy? Set HTTPS_PROXY / HTTP_PROXY in your environment first.

set PROJ=%USERPROFILE%\work\ai_kernel\lightx2v_kernel_xpu
set LOGFILE=%PROJ%\build_test_log.txt
set ERRFILE=%PROJ%\build_test_err.txt

call %USERPROFILE%\miniforge3\condabin\conda.bat activate lightx2v_kernel

REM Only call setvars.bat if not already set
if not defined SETVARS_COMPLETED (
    call "C:\Program Files (x86)\intel\oneAPI\setvars.bat"
)

cd /d %PROJ%

echo === Build started === > "%LOGFILE%" 2> "%ERRFILE%"

REM --- DLL: skip rebuild if dll already exists (touch sdp_kernels.cpp or delete dll to force) ---
if exist "%PROJ%\lgrf_uni\esimd.unify.lgrf.dll" (
    echo === DLL exists, skipping AOT build === >> "%LOGFILE%"
) else (
    echo === Building ESIMD SDP DLL [doubleGRF] === >> "%LOGFILE%"
    cd /d "%PROJ%\lgrf_uni"
    call "%PROJ%\lgrf_uni\build.bat" >> "%LOGFILE%" 2>> "%ERRFILE%"
    if errorlevel 1 (
        echo DLL_BUILD_FAILED >> "%LOGFILE%"
        echo ===FINISHED=== >> "%LOGFILE%"
        exit /b 1
    )
    cd /d %PROJ%
)

REM --- PYD: incremental build (don't wipe build dir) ---
echo === Building PYD [incremental] === >> "%LOGFILE%"
call "%PROJ%\build.bat" >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (
    echo PYD_BUILD_FAILED >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

REM Copy DLL next to PYD so it can be found at runtime
copy /y "%PROJ%\lgrf_uni\esimd.unify.lgrf.dll" "%PROJ%\" >> "%LOGFILE%" 2>> "%ERRFILE%"

echo === Running test_fp8.py === >> "%LOGFILE%"
python "%PROJ%\test_fp8.py" >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (
    echo TEST_FP8_FAILED >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

echo === Running test_sdp.py === >> "%LOGFILE%"
python "%PROJ%\test_sdp.py" >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (
    echo TEST_SDP_FAILED >> "%LOGFILE%"
    echo ===FINISHED=== >> "%LOGFILE%"
    exit /b 1
)

echo === ALL_DONE === >> "%LOGFILE%"
echo ===FINISHED=== >> "%LOGFILE%"
exit /b 0
