# Multi-Source Compilation, CMake, and Build Patterns

## Multiple Source Files

SYCL kernels can be split across files. All files containing SYCL kernel lambdas must be compiled with `-fsycl`.

```bash
# Compile each translation unit to object
icpx -fsycl -c kernel.cpp -o kernel.o
icpx -fsycl -c host.cpp   -o host.o

# Link — must also pass -fsycl and the target flags at link time
icpx -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF" \
    kernel.o host.o -o program.exe
```

**Rule**: `-fsycl-targets` and `-Xs` must appear at the **link step**, not just compile step, for AOT to work correctly.

## Header-Only Kernel Pattern

For single-file kernels shared via headers:

```cpp
// gemm_kernel.hpp — contains SYCL kernel definition
// main.cpp — #includes gemm_kernel.hpp and calls q.submit(...)
```

Compile:
```bash
icpx main.cpp -o main.exe \
    -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF"
```

No special treatment needed for header-only kernels — the kernel is instantiated in the including TU.

## CMake Integration

```cmake
cmake_minimum_required(VERSION 3.20)
project(sycl_esimd_gemm)

find_package(IntelSYCL REQUIRED)   # from oneAPI CMake modules

add_executable(gemm main.cpp kernel.cpp)

# Apply SYCL compilation to all sources
add_sycl_to_target(TARGET gemm SOURCES main.cpp kernel.cpp)

# AOT target flags
set_target_properties(gemm PROPERTIES
    COMPILE_FLAGS "-fsycl-targets=spir64_gen"
    LINK_FLAGS "-fsycl-targets=spir64_gen -Xs \"-device bmg -options -doubleGRF\""
)
```

Or with target-specific compile options:
```cmake
target_compile_options(gemm PRIVATE
    -fsycl
    -fsycl-targets=spir64_gen
)
target_link_options(gemm PRIVATE
    -fsycl
    -fsycl-targets=spir64_gen
    -Xs "-device bmg -options -doubleGRF"
)
```

## Windows nmake / Manual Build Script

```bat
@echo off
set SRC=fp16_gemm_nopf.cpp
set OUT=fp16_gemm_nopf.exe
set FLAGS=-fsycl -fsycl-targets=spir64_gen
set XS=-Xs "-device bmg -options -doubleGRF"

icpx %SRC% -o %OUT% %FLAGS% %XS%
if %ERRORLEVEL% NEQ 0 (
    echo COMPILE FAILED
    exit /b 1
)
echo Build OK: %OUT%
```

## Bash Build Script (Linux / Git Bash on Windows)

```bash
#!/usr/bin/env bash
set -e

SRC="${1:-fp16_gemm_nopf.cpp}"
OUT="${SRC%.cpp}.exe"

echo "Compiling $SRC -> $OUT"
icpx "$SRC" -o "$OUT" \
    -fsycl \
    -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF" \
    2>&1 | tee compile.log

# Check for spill
if grep -qi "spill" compile.log; then
    echo ""
    echo "WARNING: GRF spill detected!"
    grep -i "spill" compile.log
    echo "Performance may be degraded or kernel may fail to load."
fi

echo ""
echo "Done: $OUT"
```

## Compile + Spill Check One-Liner

```bash
icpx source.cpp -o out.exe -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF" 2>&1 \
    | tee /dev/stderr | grep -c "spill" && echo "SPILL FOUND" || echo "No spill"
```

## Separate Verification and Benchmark Builds

A common pattern: compile a small correctness-check binary (fast, M=N=K=256) and a separate benchmark binary (M=N=K=4096, 1000 iters):

```bash
# Correctness build
icpx fp16_gemm_verify.cpp -o fp16_gemm_verify.exe \
    -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF"

# Benchmark build
icpx fp16_gemm_nopf.cpp -o fp16_gemm_nopf.exe \
    -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF"

# Run correctness first
powershell.exe -Command "& './fp16_gemm_verify.exe'"

# Only run benchmark if verify passes
powershell.exe -Command "& './fp16_gemm_nopf.exe'"
```

## Sweep / Multi-Variant Build

For parameter sweep kernels that compile multiple variants in one binary, the compile command is identical — just one `.cpp` containing all variants. Each `parallel_for` lambda becomes a separate kernel in the binary.

```bash
# Single compile produces all variants
icpx fp16_gemm_sweep.cpp -o fp16_gemm_sweep.exe \
    -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF"
```

Check spill separately for each kernel name in the warning output:
```
warning: gemm_variant_k32: kernel uses 0 bytes of scratch space
warning: gemm_variant_k64: kernel uses 512 bytes of scratch space
```
