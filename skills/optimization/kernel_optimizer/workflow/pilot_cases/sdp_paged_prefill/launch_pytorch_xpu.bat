@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM ============================================================
REM PyTorch XPU Launcher for Intel Arc B70 (XE2 BMG)
REM Sources oneAPI environment before running Python scripts.
REM Usage: launch_pytorch_xpu.bat <conda_env> [python_script.py [args...]]
REM ============================================================
setlocal EnableDelayedExpansion

set ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI
set COMPILER_DIR=%ONEAPI_ROOT%\compiler\2026.1
set OCLOC_DIR=%ONEAPI_ROOT%\ocloc\2026.1
set DNNL_DIR=%ONEAPI_ROOT%\dnnl\2026.0

REM Source oneAPI environment
call "%ONEAPI_ROOT%\setvars.bat" >nul 2>&1

REM Ensure critical DLL directories are on PATH
set "PATH=%ONEAPI_ROOT%\2026.1\bin;%COMPILER_DIR%\bin;%COMPILER_DIR%\bin\compiler;%COMPILER_DIR%\redist;%OCLOC_DIR%\bin;%DNNL_DIR%\redist;%ONEAPI_ROOT%\tbb\latest\redist\intel64\vc14;%ONEAPI_ROOT%\mkl\2026.1\bin;%PATH%"

REM Work around duplicate OpenMP runtime (torch ships libiomp5md.dll)
set KMP_DUPLICATE_LIB_OK=TRUE

set CONDA_BAT=%USERPROFILE%\miniforge3\condabin\conda.bat
set ENV_NAME=%1

call "%CONDA_BAT%" activate %ENV_NAME%
where sycl9.dll >nul 2>&1 && echo [OK] sycl9.dll on PATH || echo [WARN] sycl9.dll NOT on PATH!

if "%~2"=="" (
    python.exe
) else (
    python.exe %2 %3 %4 %5 %6 %7 %8 %9
)

endlocal
