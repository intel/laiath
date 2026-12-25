@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM ======================================================================
REM  build.bat -- LightX2V ESIMD Kernel Build Pipeline (Windows)
REM
REM  Steps:
REM    1. Build lgrf_uni\esimd.unify.lgrf.dll  (icpx, doubleGRF AOT)
REM    2. CMake direct build -> _cmake_build\ -> _ext.*.pyd
REM    3. Copy pyd + dll into python\sycl_kernels\
REM    4. Smoke test  (test\test_sdp.py)
REM    5. pip wheel . --no-build-isolation -> dist\*.whl
REM ======================================================================
setlocal

set "PROJ=%~dp0"
set "LOGFILE=%PROJ%build.log"
set "ERRFILE=%PROJ%build.err"

echo === Build start === > "%LOGFILE%"
echo %DATE% %TIME% >> "%LOGFILE%"
echo. > "%ERRFILE%"

REM -- Detect Python --
if defined CONDA_PREFIX (
    set "PYEXE=%CONDA_PREFIX%\python.exe"
) else (
    for /f "tokens=*" %%p in ('where python 2^>nul') do if not defined PYEXE set "PYEXE=%%p"
)
if not exist "%PYEXE%" (
    echo ERROR: Python not found. Activate your conda/venv first.
    goto :dump_and_fail
)
echo PYEXE=%PYEXE% >> "%LOGFILE%"

REM -- Detect cmake --
"%PYEXE%" -c "import cmake,os; open('_tmp.txt','w').write(os.path.join(os.path.dirname(cmake.__file__),'data','bin','cmake.exe'))" 2>nul
if exist _tmp.txt (set /p CMAKE_EXE=<_tmp.txt & del _tmp.txt 2>nul)
if not defined CMAKE_EXE (
    for /f "tokens=*" %%c in ('where cmake 2^>nul') do if not defined CMAKE_EXE set "CMAKE_EXE=%%c"
)
if not defined CMAKE_EXE (echo ERROR: cmake not found & goto :dump_and_fail)

REM -- Detect ninja --
for /f "tokens=*" %%n in ('where ninja 2^>nul') do if not defined NINJA_EXE set "NINJA_EXE=%%n"
if not defined NINJA_EXE (echo ERROR: ninja not found & goto :dump_and_fail)

REM -- Detect MSVC --
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%v in (`"%VSWHERE%" -latest -property installationPath`) do set "VS_INSTALL=%%v"
call "%VS_INSTALL%\VC\Auxiliary\Build\vcvarsall.bat" x64 >> "%LOGFILE%" 2>> "%ERRFILE%"

REM -- Activate Intel oneAPI --
if defined ONEAPI_ROOT (
    set "SETVARS=%ONEAPI_ROOT%\setvars.bat"
) else if exist "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" (
    set "SETVARS=C:\Program Files (x86)\Intel\oneAPI\setvars.bat"
) else (
    echo ERROR: Intel oneAPI setvars.bat not found.
    goto :dump_and_fail
)
call "%SETVARS%" --force
where icpx >nul 2>&1
if errorlevel 1 (echo setvars FAILED >> "%LOGFILE%" & goto :dump_and_fail)

REM -- Detect torch root --
"%PYEXE%" -c "import os,torch; open('_tmp.txt','w').write(os.path.dirname(torch.__file__))" 2>> "%ERRFILE%"
set /p torch_root=<_tmp.txt
del _tmp.txt 2>nul
set "torch_root=%torch_root:\=/%"

REM ======================================================================
REM  Step 1: Build ESIMD DLL (doubleGRF)
REM ======================================================================
echo.
echo === Step 1: Build ESIMD DLL ===
cd /d "%PROJ%lgrf_uni"

if exist esimd.unify.lgrf.dll del /f esimd.unify.lgrf.dll 2>nul

REM Change device target as needed: bmg, lnl-m, ptl-h
icpx sdp_kernels.cpp -shared -o esimd.unify.lgrf.dll ^
    -DBUILD_ESIMD_KERNEL_LIB ^
    -fsycl -fsycl-targets=spir64_gen ^
    -Xs "-device ptl-h -options -doubleGRF" ^
    -O3 >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (echo DLL BUILD FAILED >> "%LOGFILE%" & goto :dump_and_fail)
echo DLL build OK

REM ======================================================================
REM  Step 2: CMake build -> _cmake_build\ -> _ext.*.pyd
REM ======================================================================
echo.
echo === Step 2: CMake build (.pyd) ===
cd /d "%PROJ%"

if exist _cmake_build rmdir /s /q _cmake_build

"%CMAKE_EXE%" -GNinja ^
    "-DCMAKE_MAKE_PROGRAM=%NINJA_EXE%" ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_CXX_COMPILER=icx ^
    -DCMAKE_CXX_STANDARD=20 ^
    "-DCMAKE_PREFIX_PATH=%torch_root%" ^
    "-DPython_EXECUTABLE=%PYEXE%" ^
    -B _cmake_build -S . >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (echo CMAKE CONFIGURE FAILED >> "%LOGFILE%" & goto :dump_and_fail)

"%CMAKE_EXE%" --build _cmake_build --config Release -j >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (echo CMAKE BUILD FAILED >> "%LOGFILE%" & goto :dump_and_fail)
echo CMake build OK

REM ======================================================================
REM  Step 3: Copy artifacts -> python\sycl_kernels\
REM ======================================================================
echo.
echo === Step 3: Copy artifacts ===
cd /d "%PROJ%"

for /f "tokens=*" %%f in ('dir /b "_cmake_build\_ext*.pyd" 2^>nul') do (
    copy /y "_cmake_build\%%f" "python\sycl_kernels\" >> "%LOGFILE%" 2>> "%ERRFILE%"
)
copy /y "lgrf_uni\esimd.unify.lgrf.dll" "python\sycl_kernels\" >> "%LOGFILE%" 2>> "%ERRFILE%"
echo Artifacts copied to python\sycl_kernels\

REM ======================================================================
REM  Step 4: Smoke test
REM ======================================================================
echo.
echo === Step 4: Smoke test ===
cd /d "%PROJ%"
set "PYTHONPATH=%PROJ%python;%PYTHONPATH%"

if exist test\test_sdp.py (
    "%PYEXE%" test\test_sdp.py >> "%LOGFILE%" 2>> "%ERRFILE%"
    if errorlevel 1 (echo TEST FAILED) else (echo TEST PASSED)
)

REM ======================================================================
REM  Step 5: Build wheel
REM ======================================================================
echo.
echo === Step 5: Build wheel ===
cd /d "%PROJ%"

if exist dist rmdir /s /q dist
set "CMAKE_PREFIX_PATH=%torch_root%"

"%PYEXE%" -m pip wheel . --no-build-isolation -w dist >> "%LOGFILE%" 2>> "%ERRFILE%"
if errorlevel 1 (echo WHEEL BUILD FAILED >> "%LOGFILE%" & goto :dump_and_fail)

for /f "tokens=*" %%w in ('dir /b "dist\*.whl" 2^>nul') do echo Wheel: dist\%%w

echo.
echo === FINISHED ===
echo   pyd   : python\sycl_kernels\
echo   wheel : dist\
echo   log   : %LOGFILE%
goto :dump_log

:dump_and_fail
echo ===FAILED=== >> "%LOGFILE%"
:dump_log
type "%LOGFILE%"
endlocal
exit /b 0
