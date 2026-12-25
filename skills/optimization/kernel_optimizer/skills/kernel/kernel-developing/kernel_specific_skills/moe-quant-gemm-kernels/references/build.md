# Build — local oneDNN with experimental grouped memory + ULT binaries

The experimental grouped-memory API (needed for variant C) is gated behind a
CMake flag. The oneDNN shipped with oneAPI 2025.3 does NOT have it. Build
oneDNN locally.

## Step 1 — clone oneDNN

```bash
git clone https://github.com/uxlfoundation/oneDNN <path>/oneDNN
cd <path>/oneDNN
git checkout v3.12   # or main after v3.12 tag
```

## Step 2 — configure with experimental flag

```bash
mkdir build_group && cd build_group
cmake .. \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DDNNL_CPU_RUNTIME=SYCL \
  -DDNNL_GPU_RUNTIME=SYCL \
  -DDNNL_EXPERIMENTAL_GROUPED_MEMORY=ON \
  -DDNNL_BUILD_EXAMPLES=OFF \
  -DDNNL_BUILD_TESTS=OFF \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icx \
  -DCMAKE_INSTALL_PREFIX=<path>/oneDNN/install_group
```

Note: `DNNL_` (not `ONEDNN_`) is the CMake option name; the release notes
use `ONEDNN_EXPERIMENTAL_GROUPED_MEMORY` which is the runtime env-var alias.

## Step 3 — build and install

```bash
cmake --build . --target install -j
```

Takes ~30-60 min first time. Verify:

```bash
grep DNNL_EXPERIMENTAL_GROUPED_MEMORY \
     <install>/include/oneapi/dnnl/dnnl_config.h
# should print: #define DNNL_EXPERIMENTAL_GROUPED_MEMORY 1
```

## Step 4 — build variant C against the local install

```bash
icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options \"-doubleGRF -cl-intel-256-GRF-per-thread\"" \
  -O3 -w \
  -I<install>/include \
  -L<install>/lib \
  -o moe_onednn_group_ult_dgrf.exe moe_onednn_group_ult.cpp -ldnnl

# Copy the DLL next to the exe so it loads at runtime (Windows)
cp <install>/bin/dnnl.dll .
```

## Step 5 — variants A, B and dense GEMM (don't need grouped-memory)

These can use the system oneAPI oneDNN:

```bash
icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options \"-doubleGRF -cl-intel-256-GRF-per-thread\"" \
  -O3 -w -o moe_onednn_gguf_ult_dgrf.exe \
  moe_onednn_gguf_ult.cpp -ldnnl

icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options \"-doubleGRF -cl-intel-256-GRF-per-thread\"" \
  -O3 -w -o moe_xetla_gguf_ult_dgrf.exe moe_xetla_gguf_ult.cpp

icpx -std=c++20 -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options \"-doubleGRF -cl-intel-256-GRF-per-thread\"" \
  -O3 -w -o dense_quant_gemm.exe assets/dense/dense_quant_gemm.cpp -ldnnl
```

## Running on Windows

SYCL GPU dispatch needs the Windows GPU scheduler context, which Git Bash
shells can't give it. Wrap in PowerShell:

```bash
powershell.exe -Command "& './moe_onednn_group_ult_dgrf.exe' 100 --fmt Q4_K --hint"
```

Or from an interactive PowerShell / `cmd` prompt:

```
.\moe_onednn_group_ult_dgrf.exe 100 --fmt Q4_K --hint
```

## CLI args supported by the ULT sources

```
moe_onednn_gguf_ult_dgrf.exe     <iters> [--no-check]
moe_xetla_gguf_ult_dgrf.exe      <iters> [--no-check]
moe_onednn_group_ult_dgrf.exe    <iters> [--fmt NAME] [--only-m M] [--hint]
dense_quant_gemm.exe             <M> <K> <N> <fmt> [iters]
```

Format names (case-sensitive): `int4_gs128 q40_gs32 Q4_K Q5_K Q6_K Q8_0`.

## Device memory caveat

Running all six formats back-to-back with M_max=65536 pushes BMG's 12 GB
limit (Q8_0 weights alone are ~800 MB; with scratch + activation buffers the
total is close to 4 GB per Runner, and destructors don't always release
immediately). Use `--fmt NAME` to run one format per process when OOM hits.
