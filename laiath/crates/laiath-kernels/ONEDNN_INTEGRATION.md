# oneDNN Integration for LAIATH

> **Status (2026-12):** this page records the original integration. The
> elementwise and attention benchmark wrappers it describes
> (`laiath_onednn_softmax`, `_rms_norm`, `_sigmoid`, `_add`, `_mul`,
> `_batched_matmul`, `_sdpa_single_head`, `_matmul_bf16`) and the
> `LAIATH_USE_ONEDNN` switch are no longer in the tree: no production path
> called them. The oneDNN entries still in use are the matmul family
> (`laiath_onednn_matmul*`), the prefill dense GEMMs
> (`laiath_onednn_prefill_dense_*`) and the MoE expert GEMMs
> (`laiath_onednn_moe_expert_*`); `tests/gpu_onednn_test.rs` now covers the
> matmul entries only.

## Motivation

LAIATH inference engine uses 40+ hand-written SYCL kernels for all GPU operations.
Intel oneDNN 2025.3 ships highly optimized primitives (matmul, softmax, layer norm)
that leverage XMX/DPAS hardware on Intel Arc GPUs. This integration evaluates which
custom kernels can be replaced or augmented by oneDNN for better performance.

## Design Decisions

### Zero-Copy SYCL Interop

The key architectural choice is **sharing the existing SYCL queue** between LAIATH
and oneDNN rather than creating a separate execution context.

```
LAIATH gpu_runtime.cpp              oneDNN
--------------------               ------
sycl::queue (g_queue)  ──share──>  dnnl::stream (wraps same queue)
USM pointer (any buf)  ──wrap───>  dnnl::memory (zero-copy)
```

Why: LAIATH uses in-order queues and USM (`malloc_shared`). oneDNN's
`sycl_interop::make_engine/make_stream/make_memory` APIs wrap these directly.
No data copies, no extra synchronization, no second queue. oneDNN kernels
interleave with custom SYCL kernels on the same queue with implicit ordering.

### Lazy Initialization

`onednn_ops.cpp` lazily creates the oneDNN engine/stream on the first FFI call
via `ensure_onednn_init()`. This avoids initialization if oneDNN ops are never
called, and guarantees `laiath_gpu_init()` has already created the SYCL queue.

### Non-Invasive: Two Sets of Kernels Coexist

The integration does **not** modify any existing call path. Two independent sets
of functions are exported from the same DLL:

```
Custom kernel:  laiath_softmax(x, dst, nrows, ncols)
oneDNN kernel:  laiath_onednn_softmax(x, dst, nrows, ncols)
```

All oneDNN wrappers use the `laiath_onednn_<op>` prefix with **identical parameter
signatures** as the corresponding custom kernel. The production code in `forward.rs`
continues to call the custom kernels — oneDNN versions are only exercised by
`gpu_onednn_test.rs`.

To adopt an oneDNN kernel in production, change one call in `forward.rs`:

```rust
// Before (custom SYCL kernel)
elementwise::laiath_rms_norm(x, w, dst, nrows, ncols, eps);

// After (oneDNN primitive)
onednn::laiath_onednn_rms_norm(x, w, dst, nrows, ncols, eps);
```

To revert, change it back. No feature flags, no runtime dispatch — just swap the
function name. Both implementations remain compiled and available at all times.

### RMSNorm via `rms_norm` Flag

oneDNN 2025.3 added `normalization_flags::rms_norm` (0x20U) to
`layer_normalization_forward`. Combined with `use_scale`, this computes exactly:

```
dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
```

This matches LAIATH's RMSNorm semantics precisely (no mean subtraction, no shift).
Earlier oneDNN versions only had LayerNorm which subtracts mean — that would NOT
be a valid replacement.

### SDPA as 3-Primitive Chain

The single-head SDPA implementation uses three separate primitives
(matmul -> softmax -> matmul) rather than the Graph API. Reasons:

1. Simpler to debug and validate
2. Graph API's SDPA pattern detection may not fire for all dimension combinations
3. Each primitive can be benchmarked independently
4. K^T is expressed via strided memory descriptor (no explicit transpose)

Scaling is applied via a lightweight SYCL kernel between matmul and softmax
on the shared queue, avoiding the complexity of oneDNN's `set_scales` API.

## What Changed

### Modified Files

**`build.rs`** — Three additions:
- `find_dnnl()` function locates the oneDNN installation (checks `DNNL_ROOT`,
  `ONEAPI_ROOT`, then default Windows path)
- icpx command gets `-I<dnnl_include>`, `-L<dnnl_lib>`, `-ldnnl`
- `dnnl.dll` is copied to `target/{debug,release}/` and `deps/` alongside
  `laiath_kernels.dll` so test executables find it at runtime

**`sycl/ffi.h`** — Added 9 FFI declarations in a new "oneDNN Benchmark Kernels"
section: softmax, rms_norm, matmul, batched_matmul, sigmoid, add, mul,
sdpa_single_head, shutdown.

**`src/lib.rs`** — Added `pub mod onednn;`

### New Files

**`sycl/onednn_ops.cpp`** (386 lines) — C++ implementation of 8 oneDNN-backed
operations plus init/shutdown. Each function:
1. Calls `ensure_onednn_init()` to lazily create engine/stream
2. Creates memory descriptors for the given dimensions
3. Wraps input USM pointers via `sycl_interop::make_memory`
4. Creates and executes the oneDNN primitive
5. Waits for completion, returns 0 on success

Operations implemented:
- `laiath_onednn_softmax` — `softmax_forward`, axis=1
- `laiath_onednn_rms_norm` — `layer_normalization_forward` with `rms_norm | use_scale`
- `laiath_onednn_matmul` — `matmul` (C = A x B)
- `laiath_onednn_batched_matmul` — `matmul` with batch dimension
- `laiath_onednn_sigmoid` — `eltwise_forward(logistic)`
- `laiath_onednn_add` — `binary(add)`
- `laiath_onednn_mul` — `binary(mul)`
- `laiath_onednn_sdpa_single_head` — matmul + scale + softmax + matmul

**`src/onednn.rs`** (55 lines) — Rust `unsafe extern "C"` declarations for
all 9 FFI functions, gated behind `#[cfg(feature = "sycl")]`.

**`tests/gpu_onednn_test.rs`** (862 lines) — 14 test functions:
- 6 correctness tests comparing custom kernel output vs oneDNN output
  (softmax, rms_norm, sigmoid, add, mul, matmul, batched_matmul, sdpa)
- 5 performance benchmarks with warmup + timed iterations
- 1 smoke test verifying all ops return success
- Helper functions: `bench()` with GPU sync, `max_err()`, `report_compare()`

## Runtime Switching

**Default: oneDNN RMSNorm is enabled.** To fall back to the custom SYCL kernel:

```bash
# Default: oneDNN RMSNorm (no env var needed)
./laiath-bench.exe model.gguf --full-load

# Fall back to custom SYCL kernel
LAIATH_USE_ONEDNN=0 ./laiath-bench.exe model.gguf --full-load
```

The environment variable is read **once** at process startup via `LazyLock`.
No recompilation needed. All other kernels remain unchanged.

Implementation: `elementwise::rms_norm()` in `elementwise.rs` dispatches to
either `laiath_onednn_rms_norm` (oneDNN, default) or `laiath_rms_norm` (custom)
based on the flag. `forward.rs` calls `elementwise::rms_norm()` at all 20 call sites.

## Benchmark Results

### Per-Kernel Microbenchmark (isolated, gpu_onednn_test.rs)

Tested on Intel Arc 140V (16GB), Lunar Lake iGPU:

| Operation | Speedup (oneDNN / custom) | Recommendation |
|-----------|:------------------------:|----------------|
| RMSNorm [1-16 x 2048] | **1.2-1.4x faster** | Replace |
| Softmax [32x2048] | **1.3x faster** | Replace (large ncols) |
| Softmax [1x4096] | **5.7x faster** | Replace (decode) |
| Softmax [32x512] | 0.7x (custom faster) | Keep custom |
| Sigmoid | 0.16-0.25x (custom faster) | Keep custom |
| MatMul [128x2048x2048] | 3559 GFLOP/s | New capability |

### E2E Token Rate (laiath-bench, Qwen3.5-35B-A3B Q4_K_M)

| Turn | Prompt | Custom tok/s | oneDNN (default) tok/s |
|------|--------|:------------:|:----------------------:|
| 1 | 40 tokens | 13.51 | 15.62 |
| 2 | 59 tokens | 16.00 | **16.13** |
| 3 | 81 tokens | 16.13 | **16.85** |
| 4 | 102 tokens | 16.09 | **16.00** |
| **Avg (turn 2-4)** | | **16.07** | **16.33 (+1.6%)** |

oneDNN RMSNorm is the default since it consistently matches or beats the
custom kernel in E2E inference. The improvement comes from three optimizations:
1. **No `stream.wait()`** — in-order queue guarantees ordering, no CPU stall
2. **Primitive caching** — JIT compile once per dimension, reuse via hash map
3. **Memory object reuse** — `set_data_handle()` swaps USM pointers, no re-allocation

Set `LAIATH_USE_ONEDNN=0` to fall back to the custom SYCL kernel.

**E2E test suite**: 30/30 passed (10 single-turn + 10 multi-turn + 10 thinking).

## Test Commands

```bash
# Build
export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
cargo build -p laiath-kernels --features sycl --release

# Run oneDNN tests
export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:/c/Program Files (x86)/Intel/oneAPI/dnnl/latest/bin:/c/Program Files (x86)/Intel/oneAPI/tbb/latest/bin:$PATH"
cargo test -p laiath-kernels --features sycl --release --test gpu_onednn_test -- --nocapture --test-threads=1
```
