@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

setlocal EnableDelayedExpansion
REM ===========================================================================
REM Build sycl-kernels (PyTorch XPU ESIMD extension) - JIT-only approach
REM Only builds the standard-GRF PYD (doubleGRF DLL requires AOT).
REM ===========================================================================

set ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI
set COMPILER_DIR=%ONEAPI_ROOT%\compiler\2026.1
set CONDA_ENV_DIR=%USERPROFILE%\miniforge3\envs\pytorch-xpu
set PROJECT_DIR=%~dp0

echo ============================================
echo SYCL ESIMD Kernel PYD Build (JIT-only)
echo ============================================

echo [1/4] Setting up environment...
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul 2>&1
call "%COMPILER_DIR%\env\vars.bat" >nul 2>&1
set "PATH=%ONEAPI_ROOT%\2026.1\bin;%COMPILER_DIR%\bin;%COMPILER_DIR%\bin\compiler;%PATH%"
set KMP_DUPLICATE_LIB_OK=TRUE
echo Done.

echo [2/4] Creating placeholder for doubleGRF DLL (not building - needs AOT)...
if not exist "%PROJECT_DIR%lgrf_uni\esimd.unify.lgrf.dll" (
    echo // Placeholder - doubleGRF DLL requires AOT compilation > nul
    REM We still need to create the DLL and import lib for linking
    REM The fma_reduce kernel is in the DLL but won't be used in JIT mode
    echo Skipping DLL build. Kernel will be JIT-compiled at runtime.
)

echo [3/4] Configuring CMake...
cd /d "%PROJECT_DIR%"
set "CMAKE_PREFIX_PATH=%CONDA_ENV_DIR%\Library;%CONDA_ENV_DIR%\lib\site-packages\torch\share\cmake"

cmake -G Ninja -B build ^
    -DCMAKE_C_COMPILER=icx.exe ^
    -DCMAKE_CXX_COMPILER=icx.exe ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_CXX_STANDARD=20 ^
    -DPython_EXECUTABLE=%CONDA_ENV_DIR%\python.exe

if errorlevel 1 (
    echo ERROR: CMake configure failed
    type build\CMakeFiles\CMakeError.log 2>nul
    exit /b 1
)
echo CMake configured.

echo [4/4] Building PYD...
cmake --build build --config Release
if errorlevel 1 (
    echo ERROR: PYD build failed
    exit /b 1
)

echo.
echo ============================================
echo BUILD SUCCESSFUL
echo ============================================
dir /s build\*.pyd 2>nul
endlocal
