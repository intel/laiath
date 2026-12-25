@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

call "C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\env\vars.bat" >nul 2>&1
call "C:\Program Files (x86)\Intel\oneAPI\ocloc\2026.1\env\vars.bat" >nul 2>&1
set "PATH=%USERPROFILE%\miniforge3;%PATH%"
cd /d "%~dp0"
REM kernel TU (slow; only when the kernel changes)
if not exist tq_kernel.obj (
  icpx -c tq_kernel.cpp -o tq_kernel.obj -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF" 2> build_kernel_err.txt 1> build_kernel_out.txt
  if errorlevel 1 ( echo KERNEL_BUILD_FAIL; exit /b 1 )
)
REM harness TU (fast; every iteration)
icpx -c tq_ult_harness.cpp -o tq_ult_harness.obj -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF" 2> build_harness_err.txt 1> build_harness_out.txt
if errorlevel 1 ( echo HARNESS_BUILD_FAIL; exit /b 1 )
icpx tq_ult_harness.obj tq_kernel.obj -o tq_ult.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF" 2> build_link_err.txt 1> build_link_out.txt
if errorlevel 1 ( echo LINK_FAIL; exit /b 1 )
echo TQ_ULT_BUILD_OK
