@echo off
REM Copyright (C) 2026 Intel Corporation
REM SPDX-License-Identifier: Apache-2.0

REM ============================================================================
REM build.bat — GOLDEN ULT BUILD SCRIPT (IMMUTABLE)
REM ============================================================================
REM The ONLY three knobs in the whole build, all optional:
REM   build.bat [device] [grf] [flavor] [phase]
REM     device : jit (default) | ptl | bmg      -- AOT -device target string
REM     grf    : std (default) | double         -- doubleGRF ESIMD mode
REM     flavor : kernel (default) | empty | profile
REM       kernel  = real-kernel build (baseline SYCL kernel / candidate)
REM       empty   = empty-stub build, -DULT_EMPTY_STUB=1 (benchmark_agent only:
REM                 framework-overhead measurement, no func/perf validation)
REM       profile = reduced-count build for VTune/ocloc profiling,
REM                 -DULT_PROFILE_WARMUP=2 -DULT_PROFILE_ITERS=32; never used
REM                 for verdict numbers. With a 4th arg, also
REM                 -DULT_PROFILE_PHASE=<i> so kernel_slot_run times only phase
REM                 i (prep phases j<i run once, untimed).
REM     phase  : only meaningful with flavor=profile (per-phase exe).
REM EVERYTHING ELSE IS FROZEN: compiler flags, standards, link line, output
REM names, manifest. No agent may add, remove, or reorder flags here.
REM
REM Mechanics (this is why downstream agents never recompile the framework):
REM   1. ult_framework.cpp + ult_config.h + the flavor flags are hashed; if
REM      unchanged since the last build, ult_framework.obj is REUSED (no
REM      recompile). The flavor is part of the hash because the framework TU
REM      must see the same ULT_EMPTY_STUB / ULT_PROFILE_* defines as the slot
REM      TU -- an empty-stub or profile framework obj must never be reused for
REM      a kernel build.
REM   2. kernel_slot.cpp is ALWAYS recompiled (it is the only mutable part).
REM   3. Link, then write/refresh manifest.json with all source hashes + flags.
REM
REM Usage by role:
REM   benchmark_agent : first build (config generated + frozen); empty-stub
REM                     build via "build.bat <dev> <grf> empty".
REM   impl/verify     : copy this script into their scratch; compile their
REM                     kernel_slot.cpp against the SAME frozen framework +
REM                     config; "build.bat <dev> <grf>".
REM   verify_agent    : profiling exes via "build.bat <dev> <grf> profile"
REM                     (whole-kernel) or "... profile <i>" (phase i only).
REM ============================================================================

setlocal EnableDelayedExpansion
cd /d "%~dp0"

set DEVICE=%~1
set GRF=%~2
set FLAVOR=%~3
set PHASE=%~4
if "%DEVICE%"=="" set DEVICE=jit
if "%GRF%"=="" set GRF=std
if "%FLAVOR%"=="" set FLAVOR=kernel

REM ---- frozen flag sets (do not edit) -------------------------------------
set BASE_FLAGS=-fsycl -O2 -std=c++17 -Wall -D_CRT_SECURE_NO_WARNINGS
set DEV_FLAGS=
if /i "%DEVICE%"=="ptl"  set DEV_FLAGS=-Xs "-device ptl"
if /i "%DEVICE%"=="bmg"  set DEV_FLAGS=-Xs "-device bmg"
set GRF_FLAGS=
if /i "%GRF%"=="double"  set GRF_FLAGS=-Xs "-options -doubleGRF"
set FLAVOR_FLAGS=
if /i "%FLAVOR%"=="empty" (
  set FLAVOR_FLAGS=-DULT_EMPTY_STUB=1
) else if /i "%FLAVOR%"=="profile" (
  set FLAVOR_FLAGS=-DULT_PROFILE_WARMUP=2 -DULT_PROFILE_ITERS=32
  if not "%PHASE%"=="" set FLAVOR_FLAGS=!FLAVOR_FLAGS! -DULT_PROFILE_PHASE=%PHASE%
)

REM ---- 1. framework object: rebuild only when framework/config/flavor changed
if exist ult_framework.obj (
  certutil -hashfile ult_framework.cpp SHA256 > .fw_hash.new 2>nul
  certutil -hashfile ult_config.h SHA256   >> .fw_hash.new 2>nul
  certutil -hashfile ult_compare.h SHA256  >> .fw_hash.new 2>nul
  echo %FLAVOR_FLAGS%                        >> .fw_hash.new 2>nul
  if exist .fw_hash.old (
    fc /b .fw_hash.old .fw_hash.new >nul 2>&1
    if errorlevel 1 (
      icpx -c %BASE_FLAGS% %DEV_FLAGS% %GRF_FLAGS% %FLAVOR_FLAGS% ult_framework.cpp -o ult_framework.obj
      if errorlevel 1 exit /b 1
    )
  ) else (
    icpx -c %BASE_FLAGS% %DEV_FLAGS% %GRF_FLAGS% %FLAVOR_FLAGS% ult_framework.cpp -o ult_framework.obj
    if errorlevel 1 exit /b 1
  )
  move /y .fw_hash.new .fw_hash.old >nul 2>&1
) else (
  icpx -c %BASE_FLAGS% %DEV_FLAGS% %GRF_FLAGS% %FLAVOR_FLAGS% ult_framework.cpp -o ult_framework.obj
  if errorlevel 1 exit /b 1
  certutil -hashfile ult_framework.cpp SHA256 > .fw_hash.old 2>nul
  certutil -hashfile ult_config.h SHA256   >> .fw_hash.old 2>nul
  certutil -hashfile ult_compare.h SHA256  >> .fw_hash.old 2>nul
  echo %FLAVOR_FLAGS%                        >> .fw_hash.old 2>nul
)

REM ---- 2. kernel slot: always recompiled (the only mutable part) ------------
icpx -c %BASE_FLAGS% %DEV_FLAGS% %GRF_FLAGS% %FLAVOR_FLAGS% kernel_slot.cpp -o kernel_slot.obj
if errorlevel 1 exit /b 1

REM ---- 3. link --------------------------------------------------------------
icpx -fsycl ult_framework.obj kernel_slot.obj -o ult.exe
if errorlevel 1 exit /b 1

REM ---- 4. manifest.json (resume-reuse evidence) -----------------------------
REM Requires a python on PATH (the agent's build env must provide one -- e.g.
REM the oneAPI compiler env plus a miniforge/python dir; the callers'
REM launch_pytorch_xpu.bat-style PATH setup already does this). `python` first,
REM fall back to `py -3` (Windows launcher); fail loudly with a clear message
REM if neither exists so nobody mistakes a missing manifest for a build pass.
set PYCMD=python
where python >nul 2>&1 || set PYCMD=py -3
REM Manifest values travel via ENV VARS, not %VAR% inline expansion: the flag
REM strings contain embedded quotes (e.g. -Xs "-device ptl") and cmd's
REM quote-toggling tokenizer splits the -c code at the first space inside them
REM (observed: python SyntaxError, manifest never written). os.environ reads
REM the values back byte-exact from the inherited environment -- no shell
REM tokenization ever touches the quotes. Tested from both git-bash cmd //c
REM and PowerShell cmd /c contexts.
set "ULT_JSON_DEVICE=%DEVICE%"
set "ULT_JSON_GRF=%GRF%"
set "ULT_JSON_FLAVOR=%FLAVOR%"
set "ULT_JSON_PHASE=%PHASE%"
set "ULT_JSON_BASE=%BASE_FLAGS%"
set "ULT_JSON_DEV=%DEV_FLAGS%"
set "ULT_JSON_GRFF=%GRF_FLAGS%"
set "ULT_JSON_FLAVORF=%FLAVOR_FLAGS%"
%PYCMD% -c "import os,json,hashlib;e=os.environ;g=lambda k:e.get(k,'');d={'device':g('ULT_JSON_DEVICE'),'grf':g('ULT_JSON_GRF'),'flavor':g('ULT_JSON_FLAVOR'),'phase':g('ULT_JSON_PHASE'),'framework_sha256':hashlib.sha256(open('ult_framework.cpp','rb').read()).hexdigest(),'config_sha256':hashlib.sha256(open('ult_config.h','rb').read()).hexdigest(),'slot_sha256':hashlib.sha256(open('kernel_slot.cpp','rb').read()).hexdigest(),'flags':{'base':g('ULT_JSON_BASE'),'device':g('ULT_JSON_DEV'),'grf':g('ULT_JSON_GRFF'),'flavor':g('ULT_JSON_FLAVORF')}};json.dump(d,open('manifest.json','w'),indent=1)"
if errorlevel 1 (
  echo ULT_MANIFEST_PYTHON_MISSING: need a python interpreter on PATH to write manifest.json
  exit /b 1
)

echo ULT_BUILD_OK device=%DEVICE% grf=%GRF% flavor=%FLAVOR%
exit /b 0
