@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM ============================================================
REM PyTorch XPU Launcher for Intel Arc B390 (XE3 PTL)
REM Sources oneAPI environment before running Python scripts.
REM Usage: launch_pytorch_xpu.bat [python_script.py]
REM ============================================================
setlocal EnableDelayedExpansion

set ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI
set COMPILER_DIR=%ONEAPI_ROOT%\compiler\2026.1
set OCLOC_DIR=%ONEAPI_ROOT%\ocloc\2026.1
set DNNL_DIR=%ONEAPI_ROOT%\dnnl\2026.0

REM Source oneAPI environment
call "%COMPILER_DIR%\env\vars.bat" >nul 2>&1
call "%OCLOC_DIR%\env\vars.bat" >nul 2>&1
call "%DNNL_DIR%\env\vars.bat" >nul 2>&1

REM Ensure critical DLL directories are on PATH
REM 2026.1\bin has: mkl_sycl_blas.6.dll, mkl_sycl_dft.6.dll, mkl_sycl_lapack.6.dll
REM compiler\2026.1\bin has: sycl9.dll, libmmd.dll
REM compiler\2026.1\redist has: additional Intel runtime DLLs
set "PATH=%ONEAPI_ROOT%\2026.1\bin;%COMPILER_DIR%\bin;%COMPILER_DIR%\bin\compiler;%COMPILER_DIR%\redist;%OCLOC_DIR%\bin;%DNNL_DIR%\redist;%ONEAPI_ROOT%\tbb\latest\redist\intel64\vc14;%ONEAPI_ROOT%\mkl\2026.1\bin;%PATH%"

REM Set XPU runtime environment
if "%USE_XPU%"=="" set USE_XPU=1
REM Work around duplicate OpenMP runtime (torch ships libiomp5md.dll)
set KMP_DUPLICATE_LIB_OK=TRUE

REM Diagnostic: check sycl9.dll
echo PATH includes:
echo %PATH% | findstr /C:"compiler\\2026.1" >nul && echo   [OK] oneAPI compiler in PATH || echo   [FAIL] oneAPI compiler NOT in PATH!
where sycl9.dll >nul 2>&1 && echo   [OK] sycl9.dll found || echo   [FAIL] sycl9.dll NOT found!

REM Run the provided command
if "%~1"=="" (
    %USERPROFILE%\miniforge3\envs\pytorch-xpu\python.exe
) else (
    %USERPROFILE%\miniforge3\envs\pytorch-xpu\python.exe %*
)

endlocal
