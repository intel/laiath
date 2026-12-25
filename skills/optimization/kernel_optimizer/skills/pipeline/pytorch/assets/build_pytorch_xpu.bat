@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

setlocal EnableDelayedExpansion

echo ============================================
echo PyTorch XPU Build Script for Intel Arc B390
echo Target: XE3 PTL (Panther Lake)
echo oneAPI 2026.1
echo ============================================

REM Set build environment
set CONDA_ENV=pytorch-xpu
set CONDA_BASE=%USERPROFILE%\miniforge3
set PYTORCH_ROOT=%USERPROFILE%\work\pytorch
set ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI

echo [Step 1/6] Activating conda environment...
call "%CONDA_BASE%\Scripts\activate.bat" %CONDA_ENV%
if errorlevel 1 (
    echo ERROR: Failed to activate conda environment
    exit /b 1
)
echo Conda environment activated: %CONDA_PREFIX%

echo [Step 2/6] Setting up Visual Studio 2022 environment...
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
echo VS 2022 environment set.

echo [Step 3/6] Initializing oneAPI 2026.1 environment...
REM Use compiler's vars.bat directly (skip setvars.bat which has subpackage issues)
call "%ONEAPI_ROOT%\compiler\2026.1\env\vars.bat" >nul 2>&1
REM Also initialize ocloc for GPU AOT compilation
call "%ONEAPI_ROOT%\ocloc\2026.1\env\vars.bat" >nul 2>&1
REM Also initialize oneDNN for Intel kernels
call "%ONEAPI_ROOT%\dnnl\2026.0\env\vars.bat" >nul 2>&1

REM Verify compiler
icx.exe --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Intel compiler icx.exe not available
    exit /b 1
)
echo oneAPI compiler verified.

REM Verify ocloc
ocloc.exe --version >nul 2>&1
if errorlevel 1 (
    echo WARNING: ocloc not available, AOT compilation may fail
) else (
    echo ocloc GPU offline compiler verified.
)

echo [Step 5/6] Setting XPU build environment variables...
set USE_XPU=1
set USE_CUDA=0
set USE_ROCM=0
set USE_DISTRIBUTED=0
set USE_NCCL=0
set XPU_ENABLE_KINETO=0
REM Set to "none" to skip AOT GPU compilation entirely.
REM JIT compilation will happen at runtime (first call slower).
REM This avoids ocloc deadlocks and speeds up build dramatically.
set TORCH_XPU_ARCH_LIST=none
REM Limit ninja parallelism to avoid ocloc resource contention
set CMAKE_BUILD_PARALLEL_LEVEL=8
set CMAKE_PREFIX_PATH=%CONDA_PREFIX%\Library

echo Environment:
echo   CONDA_PREFIX=%CONDA_PREFIX%
echo   CMAKE_PREFIX_PATH=%CMAKE_PREFIX_PATH%
echo   USE_XPU=%USE_XPU%
echo   TORCH_XPU_ARCH_LIST=%TORCH_XPU_ARCH_LIST%

echo [Step 6/6] Building PyTorch with XPU support...
echo This will take 30-60 minutes...
echo Build started at %date% %time%
cd /d "%PYTORCH_ROOT%"

REM Clean previous build if any (retry on locked files)
if exist "build" (
    echo Removing previous build directory...
    rmdir /s /q build 2>nul
    if exist "build" (
        echo WARNING: Some build files locked. Waiting 5s and retrying...
        timeout /t 5 /nobreak >nul
        rmdir /s /q build 2>nul
        if exist "build" (
            echo WARNING: Still locked. Continuing anyway - cmake can usually recover.
        )
    )
)

python -m pip install --no-build-isolation -v -e . > build_log.txt 2>&1

if errorlevel 1 (
    echo.
    echo ============================================
    echo ERROR: PyTorch build failed!
    echo Check build_log.txt for details.
    echo Showing last 50 lines:
    echo ============================================
    type build_log.txt | more +0
    exit /b 1
)

echo.
echo Build finished at %date% %time%
echo ============================================
echo SUCCESS: PyTorch XPU build completed!
echo ============================================

endlocal
