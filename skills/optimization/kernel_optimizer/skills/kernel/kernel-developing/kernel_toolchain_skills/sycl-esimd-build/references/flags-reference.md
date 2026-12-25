# icpx / SYCL ESIMD Flag Reference

## Top-Level `icpx` Flags

| Flag | Effect |
|------|--------|
| `-fsycl` | Enable SYCL compilation (required for all SYCL code) |
| `-fsycl-targets=<targets>` | Specify AOT/JIT target(s); comma-separated list |
| `-Xs "<ocloc-args>"` | Pass arguments to the offline compiler (ocloc / IGC backend) |
| `-Xsycl-target-backend "<args>"` | Alias for `-Xs` in some toolchain versions |
| `-fsycl-unnamed-lambda` | Allow unnamed lambdas in SYCL kernels (sometimes needed) |
| `-O2` / `-O3` | Host-code optimization only; no direct effect on GPU kernel IR |
| `-g` | Generate debug info (host + device) |
| `-std=c++17` | C++ standard (17 required for SYCL 2020 features) |
| `-I<path>` | Include paths (for custom ESIMD headers) |
| `-fsycl-dump-device-code=<dir>` | Dump intermediate SPIR-V and ISA files |

## `-fsycl-targets` Values

| Value | Meaning |
|-------|---------|
| `spir64_gen` | AOT compile using ocloc/IGC; requires `-Xs "-device <dev>"` |
| `spir64` | JIT compilation at runtime (no `-Xs` needed; slow first run) |
| `spir64_x86_64` | CPU SYCL target (OpenCL CPU) |
| `nvptx64-nvidia-cuda` | NVIDIA GPU (CUDA backend) |

For production GPU work always use `spir64_gen` to get AOT and avoid JIT startup cost.

## `-Xs` / IGC Backend Options

These are passed to `ocloc` (Intel Offline Compiler) inside the `-Xs` string:

```
-Xs "-device <name> -options '<igc-options>'"
```

### `-device` values

| Value | GPU Architecture |
|-------|-----------------|
| `bmg` | Battlemage (Xe2, Arc B-series) |
| `dg2` | Alchemist (DG2, Arc A-series, Xe-HPG) |
| `pvc` | Ponte Vecchio (Xe-HPC, data center) |
| `mtl` | Meteor Lake (integrated Xe-LPG) |
| `lnl` | Lunar Lake (Xe2-LPG integrated) |
| `xe2` | Alias for Xe2 family |

### `-options` values (passed inside the IGC stage)

| Option | Effect |
|--------|--------|
| `-doubleGRF` | Enable 256-register GRF mode (16 KB/thread); required for large ESIMD tiles |
| `-vc-codegen` | Force Vector Compiler (VC) backend (usually automatic for ESIMD) |
| `-cl-intel-enable-auto-large-GRF-mode` | Alternative to `-doubleGRF` for some devices |
| `-cl-mad-enable` | Allow fused multiply-add (FMA) |
| `-cl-fast-relaxed-math` | Relax IEEE compliance for speed |
| `-vc-codegen-dump=after-finalize` | Dump final ISA assembly (debug) |

Full example:
```bash
-Xs "-device bmg -options '-doubleGRF -cl-mad-enable'"
```

## ESIMD-Specific Macros

Define before including ESIMD headers if needed:

```cpp
#define SYCL_EXT_INTEL_ESIMD_ENABLE_HALF_FLOAT 1   // enable sycl::half in ESIMD
```

## Debug / Verbose Compilation

```bash
# Show full compilation pipeline (host + device stages)
icpx source.cpp -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF" -v 2>&1

# Save intermediate SPIR-V and ISA to ./dump/
icpx source.cpp -fsycl -fsycl-targets=spir64_gen \
    -Xs "-device bmg -options -doubleGRF" \
    -fsycl-dump-device-code=./dump/
```

The dump directory will contain:
- `*.spv` — SPIR-V IR (before IGC)
- `*.bin` — Final GPU ISA binary

## Environment Variables (runtime)

| Variable | Effect |
|----------|--------|
| `SYCL_DEVICE_FILTER=gpu` | Restrict SYCL device discovery to GPU only |
| `SYCL_PI_TRACE=1` | Enable SYCL runtime plugin tracing |
| `ZES_ENABLE_SYSMAN=1` | Enable Level Zero system management (for freq/power queries) |
| `IGC_ShaderDumpEnable=1` | Dump IGC shaders at runtime (kernel debug) |
| `IGC_DumpToCurrentDir=1` | Dump to current directory instead of temp |
| `SYCL_CACHE_PERSISTENT=1` | Enable persistent kernel cache (speeds up repeated JIT runs) |
| `SYCL_CACHE_DIR=<path>` | Path for persistent kernel cache |

## Checking oneAPI Version

```bash
icpx --version
# Intel(R) oneAPI DPC++/C++ Compiler 2024.x.x (...)

# Check ocloc version (IGC backend)
ocloc --version
```

For BMG/Xe2 support, oneAPI ≥ 2024.1 is recommended. Xe2 ESIMD features (including `config_2d_mem_access` payload API) require ≥ 2024.0.
