# Linux Build Pipeline

## Overview

The `vllm-kernel-custom` project builds two separate `.so` extensions via `setup_sycl.py`:

```
setup_sycl.py
  ├─ SyclExtension("common_ops")       → common_ops.cpython-312-x86_64-linux-gnu.so
  └─ SyclExtension("common_ops_lgrf")  → common_ops_lgrf.cpython-312-x86_64-linux-gnu.so
```

Both use `esimd_build_extention.py` (custom `BuildExtension`) which generates ninja
build files and compiles via icpx.

## Build Phases

Each SyclExtension goes through 3 phases:

### Phase 1: C++ Compile (.cc → .o)
```
g++ -c torch_extension_sycl.cc -o torch_extension_sycl.o
```
Standard C++ compilation for PyTorch op registration code.

### Phase 2: SYCL Compile (.sycl → .o)
```
icpx $sycl_cflags -c -x c++ uni_esimd_kernel.sycl -o uni_esimd_kernel.o $sycl_post_cflags
```
- `sycl_cflags`: Common flags + `-fsycl -fsycl-targets=spir64_gen,spir64`
- `sycl_post_cflags`: Extension-specific flags (doubleGRF for LGRF)
- `-x c++`: Tells icpx to treat `.sycl` as C++ source

### Phase 3: Device Link (.o → sycl_dlink.o)
```
icpx torch_extension.o uni_esimd_kernel.o -o sycl_dlink.o $sycl_dlink_post_cflags
```
- Links device code from all object files
- `sycl_dlink_post_cflags`: `-fsycl-link --offload-compress -Xs "-device bmg-g21"`
- **CRITICAL**: Must include `-options -doubleGRF` for LGRF extensions

### Phase 4: Host Link (.o + sycl_dlink.o → .so)
```
g++ torch_extension.o uni_esimd_kernel.o sycl_dlink.o -o common_ops.so -ltorch -lsycl ...
```

## Flag Configuration

### common_ops (standard GRF, 30+ kernels)
```python
extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "sycl": ["-ffast-math", "-fsycl-device-code-split=per_kernel",
             f"-I{torch_include}"],
}
extra_link_args = ["-Wl,-rpath,$ORIGIN/../../torch/lib",
                   "-L/usr/lib/x86_64-linux-gnu", "-ldnnl"]
```

### common_ops_lgrf (doubleGRF, SDP + MLA kernels)
```python
extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "sycl": ["-fsycl", "-ffast-math", "-fsycl-device-code-split=per_kernel",
             "-fsycl-targets=spir64_gen", "-Xs", "-device bmg -options -doubleGRF"],
}
```

### Flags injected by build system (_COMMON_SYCL_FLAGS)
```python
_COMMON_SYCL_FLAGS = ['-fsycl', '-fsycl-targets=spir64_gen,spir64']
```
These are prepended to ALL SYCL compilations and added to dlink.

## Op Registration (TORCH_LIBRARY_FRAGMENT)

```cpp
// torch_extension_sycl.cc
TORCH_LIBRARY_FRAGMENT(vllm_kernel_custom, m) {
    m.def("onednn_w8a16_fp8(Tensor x, ...) -> Tensor");
    m.impl("onednn_w8a16_fp8", torch::kXPU, &onednn_w8a16_fp8);
}
```

Both `common_ops` and `common_ops_lgrf` register into the SAME namespace
(`vllm_kernel_custom`). PyTorch merges them at import time.

## Incremental vs Clean Build

```bash
# Incremental (only recompiles changed files)
python setup_sycl.py install

# Clean build (removes all build artifacts)
python setup_sycl.py clean && python setup_sycl.py install
```

**Always clean build when changing compile flags** (e.g. adding/removing doubleGRF).

## Verifying Build Correctness

### Check for spill
```bash
python setup_sycl.py install 2>&1 | grep -i spill
```

### Check ninja flags
```bash
cat build/temp.linux-x86_64-cpython-312/build.ninja | grep -E 'sycl_cflags|sycl_post|sycl_dlink'
```

### Verify doubleGRF in dlink for LGRF
```bash
grep 'doubleGRF' build/temp.linux-x86_64-cpython-312/build.ninja
```
Should appear in `sycl_dlink_post_cflags` for LGRF extension.
