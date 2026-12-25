@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin\compiler\lib\windows;%USERPROFILE%\miniforge3;%PATH%"
cd /d "%~dp0"
"%KO_ROOT%\experiments\tq_fused_vs_dpas\tq_ult.exe" %1 > run_out.txt 2> run_err.txt
echo EXITCODE=%ERRORLEVEL%
