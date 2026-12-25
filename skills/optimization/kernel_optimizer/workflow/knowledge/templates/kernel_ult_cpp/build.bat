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
REM AOT + GRF MODE MECHANICS (read before touching these lines):
REM   * The AOT tag `-fsycl-targets=spir64_gen,spir64` goes on the -c steps AND
REM     the link step. WITHOUT the tag at -c the objects hold generic spir64 IR
REM     and the link-step AOT silently produces a kernel-less binary (verified
REM     by laiath-kernels/build.rs; also manifests as a -Wsycl-target "found
REM     targets: spir64-unknown-unknown" warning).
REM   * `-Xs "-device <dev> [ -options -doubleGRF]"` is a LINK-STEP option
REM     ONLY. On a -c step (no device-link phase there) icpx warns "argument
REM     unused during compilation" and the flags are silently DROPPED -- an
REM     earlier build.bat put them at -c and produced spir64-JIT binaries
REM     where neither the AOT device nor doubleGRF ever applied (verified: 0
REM     zebin blobs in the exe). The JIT path does NOT honor -doubleGRF
REM     (oneAPI docs), so grf=double with device=jit is a configuration error
REM     and FAILS loudly below instead of silently measuring 128-GRF.
REM   * Device + GRF ride ONE combined -Xs string (`-device ptl -options
REM     -doubleGRF`) -- the exact form laiath-kernels/build.rs uses and the
REM     only form verified to reproduce production ISA byte-for-byte.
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

REM ---- grf=double requires an AOT device (doubleGRF is AOT-only) -----------
if /i "%GRF%"=="double" if /i "%DEVICE%"=="jit" (
  echo ULT_GRF_DOUBLE_REQUIRES_DEVICE: grf=double needs device=ptl or bmg. doubleGRF is AOT-only; the JIT path never honors -doubleGRF.
  exit /b 2
)

REM ---- frozen flag sets (do not edit) -------------------------------------
set BASE_FLAGS=-fsycl -O2 -std=c++17 -Wall -D_CRT_SECURE_NO_WARNINGS
REM AOT tag: marks device IR for AOT at -c and enables the ocloc pass at the
REM link step. device=jit -> empty (pure spir64 JIT, historical behavior).
set AOT_TAG=
set AOT_TAG_STR=
if not "%DEVICE%"=="jit" (
  set AOT_TAG=-fsycl-targets=spir64_gen,spir64
  set AOT_TAG_STR=-fsycl-targets=spir64_gen,spir64
)
REM LINK_XS: the ONLY place -Xs lives (link step). One combined string so
REM device and -options -doubleGRF ride the same ocloc invocation.
set LINK_XS=
set LINK_XS_STR=
if not "%DEVICE%"=="jit" (
  if /i "%GRF%"=="double" (
    set "LINK_XS=-Xs "-device %DEVICE% -options -doubleGRF""
    set "LINK_XS_STR=-Xs "-device %DEVICE% -options -doubleGRF""
  ) else (
    set "LINK_XS=-Xs "-device %DEVICE%""
    set "LINK_XS_STR=-Xs "-device %DEVICE%""
  )
)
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
  echo %AOT_TAG_STR%                         >> .fw_hash.new 2>nul
  if exist .fw_hash.old (
    fc /b .fw_hash.old .fw_hash.new >nul 2>&1
    if errorlevel 1 (
      icpx -c %BASE_FLAGS% %AOT_TAG% %FLAVOR_FLAGS% ult_framework.cpp -o ult_framework.obj
      if errorlevel 1 exit /b 1
    )
  ) else (
    icpx -c %BASE_FLAGS% %AOT_TAG% %FLAVOR_FLAGS% ult_framework.cpp -o ult_framework.obj
    if errorlevel 1 exit /b 1
  )
  move /y .fw_hash.new .fw_hash.old >nul 2>&1
) else (
  icpx -c %BASE_FLAGS% %AOT_TAG% %FLAVOR_FLAGS% ult_framework.cpp -o ult_framework.obj
  if errorlevel 1 exit /b 1
  certutil -hashfile ult_framework.cpp SHA256 > .fw_hash.old 2>nul
  certutil -hashfile ult_config.h SHA256   >> .fw_hash.old 2>nul
  certutil -hashfile ult_compare.h SHA256  >> .fw_hash.old 2>nul
  echo %FLAVOR_FLAGS%                        >> .fw_hash.old 2>nul
  echo %AOT_TAG_STR%                         >> .fw_hash.old 2>nul
)

REM ---- 2. kernel slot: always recompiled (the only mutable part) ------------
icpx -c %BASE_FLAGS% %AOT_TAG% %FLAVOR_FLAGS% kernel_slot.cpp -o kernel_slot.obj
if errorlevel 1 exit /b 1

REM ---- 3. link (device AOT + doubleGRF happen HERE via LINK_XS) --------------
icpx -fsycl %AOT_TAG% %LINK_XS% ult_framework.obj kernel_slot.obj -o ult.exe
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
set "ULT_JSON_TAG=%AOT_TAG_STR%"
set "ULT_JSON_LINK=%LINK_XS_STR%"
set "ULT_JSON_FLAVORF=%FLAVOR_FLAGS%"
%PYCMD% -c "import os,json,hashlib;e=os.environ;g=lambda k:e.get(k,'');d={'device':g('ULT_JSON_DEVICE'),'grf':g('ULT_JSON_GRF'),'flavor':g('ULT_JSON_FLAVOR'),'phase':g('ULT_JSON_PHASE'),'framework_sha256':hashlib.sha256(open('ult_framework.cpp','rb').read()).hexdigest(),'config_sha256':hashlib.sha256(open('ult_config.h','rb').read()).hexdigest(),'slot_sha256':hashlib.sha256(open('kernel_slot.cpp','rb').read()).hexdigest(),'build_script_sha256':hashlib.sha256(open(r'build.bat','rb').read()).hexdigest(),'flags':{'base':g('ULT_JSON_BASE'),'tag':g('ULT_JSON_TAG'),'link':g('ULT_JSON_LINK'),'flavor':g('ULT_JSON_FLAVORF')}};json.dump(d,open('manifest.json','w'),indent=1)"
if errorlevel 1 (
  echo ULT_MANIFEST_PYTHON_MISSING: need a python interpreter on PATH to write manifest.json
  exit /b 1
)

echo ULT_BUILD_OK device=%DEVICE% grf=%GRF% flavor=%FLAVOR%
exit /b 0
