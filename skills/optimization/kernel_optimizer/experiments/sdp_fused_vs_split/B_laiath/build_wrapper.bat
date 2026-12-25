@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

call "C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\env\vars.bat" >nul 2>&1
set "PATH=%USERPROFILE%\miniforge3;%PATH%"
cd /d "%~dp0"
call .\build.bat ptl double
