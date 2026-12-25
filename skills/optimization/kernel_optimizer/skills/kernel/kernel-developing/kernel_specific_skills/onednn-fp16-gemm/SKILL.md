---
name: onednn-fp16-gemm
description: >
  oneDNN FP16 GEMM on Intel Xe2/Xe3 GPU (iGPU and dGPU). Use this skill when
  setting up oneDNN matmul primitives for FP16xFP16->FP16, benchmarking
  GEMM performance on Intel GPUs, comparing oneDNN vs ESIMD approaches,
  or understanding platform hardware constraints (memory bandwidth,
  shared system memory). Covers API patterns and performance expectations;
  per-platform hardware numbers come from the resolved
  skills/HW/<platform>/SKILL.md.
---

# oneDNN FP16 GEMM

Guide to setting up and optimizing oneDNN FP16 matrix multiplication on Intel Xe2/Xe3 GPUs. Covers the oneDNN API workflow, platform hardware characteristics (per-platform numbers from the resolved `skills/HW/<platform>/SKILL.md`), performance expectations, and comparison with ESIMD-based approaches.

**Version**: 1.0.0
**Last Updated**: 2026-03-12

---

## Table of Contents

1. [Hardware Context](#hardware-context)
2. [oneDNN Matmul API Pattern](#onednn-matmul-api-pattern)
3. [Memory Descriptors](#memory-descriptors)
4. [Primitive Creation and Execution](#primitive-creation-and-execution)
5. [Performance Expectations](#performance-expectations)
6. [Platform-Specific Considerations (iGPU)](#platform-specific-considerations-igpu)
7. [Comparison: oneDNN vs ESIMD](#comparison-onednn-vs-esimd)
8. [Build and Run](#build-and-run)
9. [Troubleshooting](#troubleshooting)

---

## Hardware Context

The oneDNN API itself is architecture-agnostic; what varies between platforms is the hardware envelope. Resolve the platform first, then take its numbers from the canonical `skills/HW/<platform>/SKILL.md` (e.g. `xe3-ptl-12xe-b390` for the 12-XE Xe3-PTLH configuration, `bmg-b70` for the 32-XE Xe2-BMG discrete GPU).

For reference, the resolved 12-XE Xe3-PTLH platform (measured, not spec-sheet):

| Parameter | Value |
|-----------|-------|
| XE Cores | 12 |
| Memory Bandwidth | ~104-105 GB/s sustained (shared system memory; probe-measured) |
| Memory Type | LPDDR5x (shared with CPU) |
| SLM per XE Core | 192 KB (carved out of the L1 budget, not additional) |
| Architecture | Xe3 (Panther Lake-H) |
| GPU Type | Integrated (iGPU) |
| FP16 XMX Peak | ~50.4 TFLOPS @ locked 2100 MHz |

**Key iGPU constraints**:
- Shared system memory bandwidth (not dedicated GDDR/HBM)
- Lower core count than discrete GPUs
- Thermal and power constraints of integrated design
- Memory bandwidth is the primary bottleneck for most workloads

---

## oneDNN Matmul API Pattern

The standard oneDNN workflow for FP16 GEMM: create engine/stream, define memory descriptors, create primitive, allocate memory, execute.

### Complete Example: FP16xFP16 -> FP16

```cpp
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

using namespace dnnl;

void fp16_gemm(sycl::queue& q, int M, int N, int K,
               const sycl::half* A,   // [M, K]
               const sycl::half* B,   // [K, N]
               sycl::half* C)         // [M, N]
{
    // 1. Create engine and stream from SYCL queue
    auto eng = sycl::interop::make_engine(q.get_device(), q.get_context());
    auto strm = sycl::interop::make_stream(eng, q);

    // 2. Define memory descriptors
    auto a_md = memory::desc({M, K}, memory::data_type::f16, memory::format_tag::ab);
    auto b_md = memory::desc({K, N}, memory::data_type::f16, memory::format_tag::ab);
    auto c_md = memory::desc({M, N}, memory::data_type::f16, memory::format_tag::ab);

    // 3. Create matmul primitive descriptor
    auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md);

    // 4. Create primitive
    auto matmul_prim = matmul(matmul_pd);

    // 5. Wrap existing USM pointers as oneDNN memory objects
    auto a_mem = memory(a_md, eng, (void*)A);
    auto b_mem = memory(b_md, eng, (void*)B);
    auto c_mem = memory(c_md, eng, (void*)C);

    // 6. Execute
    matmul_prim.execute(strm, {
        {DNNL_ARG_SRC, a_mem},
        {DNNL_ARG_WEIGHTS, b_mem},
        {DNNL_ARG_DST, c_mem}
    });
    strm.wait();
}
```

---

## Memory Descriptors

### Format Tags

| Tag | Layout | Use Case |
|-----|--------|----------|
| `ab` | Row-major (C-style) | Default for most GEMM |
| `ba` | Column-major (Fortran-style) | Transposed input |
| `any` | Let oneDNN choose optimal | Best performance (may reorder) |

### Using `format_tag::any` for Optimal Layout

```cpp
// Let oneDNN choose the optimal internal layout
auto a_md = memory::desc({M, K}, memory::data_type::f16, memory::format_tag::any);
auto b_md = memory::desc({K, N}, memory::data_type::f16, memory::format_tag::any);
auto c_md = memory::desc({M, N}, memory::data_type::f16, memory::format_tag::ab);

auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, c_md);

// Check if reorder is needed
if (matmul_pd.src_desc() != a_md) {
    // Need to reorder A to oneDNN's preferred layout
    auto a_reordered = memory(matmul_pd.src_desc(), eng);
    reorder(memory(a_md, eng, (void*)A), a_reordered).execute(strm, ...);
}
```

### Batched GEMM

```cpp
// Batched: A[batch, M, K] x B[batch, K, N] = C[batch, M, N]
auto a_md = memory::desc({batch, M, K}, memory::data_type::f16, memory::format_tag::abc);
auto b_md = memory::desc({batch, K, N}, memory::data_type::f16, memory::format_tag::abc);
auto c_md = memory::desc({batch, M, N}, memory::data_type::f16, memory::format_tag::abc);
```

---

## Primitive Creation and Execution

### Primitive Attributes (Optional)

```cpp
// Add post-ops (e.g., bias, ReLU)
primitive_attr attr;

// Bias addition
auto bias_md = memory::desc({1, N}, memory::data_type::f16, memory::format_tag::ab);
auto matmul_pd = matmul::primitive_desc(eng, a_md, b_md, bias_md, c_md, attr);

// Scaling (for quantized variants)
attr.set_scales_mask(DNNL_ARG_SRC, 0);  // per-tensor scale
```

### Primitive Caching

oneDNN primitives are expensive to create but cheap to execute. Cache and reuse:

```cpp
// Create once (expensive)
auto matmul_prim = matmul(matmul_pd);

// Execute many times (cheap)
for (int i = 0; i < iterations; i++) {
    matmul_prim.execute(strm, args);
    strm.wait();
}
```

---

## Performance Expectations

### Platform FP16 GEMM Performance

Performance on iGPU platforms is primarily **memory-bandwidth bound** for typical GEMM sizes used in LLM inference (Xe2-BMG dGPU is compute-bound at the top of the size range — use the resolved platform's BW/XMX numbers, not these labels, for the specific SKU).

| Scenario | Bottleneck | Expected Efficiency |
|----------|-----------|-------------------|
| Large GEMM (M,N,K > 1024) | Compute | 60-80% of XMX peak |
| Medium GEMM (M=128-1024) | Mixed | 40-60% of peak |
| Small GEMM (M=1-32, decode) | Memory BW | Limited by platform memory BW |
| Batched small GEMM | Memory BW | Batch helps amortize overhead |

### Bandwidth-Limited Regime

For decode-phase LLM inference (M=1 or small batch):
```
Theoretical max TFLOPS = 2 * M * N * K / time
Bandwidth-limited time = (M*K + K*N + M*N) * sizeof(half) / <platform memory BW>
```
Use the resolved platform's sustained memory bandwidth (e.g. ~104-105 GB/s for the 12-XE Xe3-PTLH iGPU, ~581 GB/s for Xe2-BMG dGPU) from `skills/HW/<platform>/SKILL.md`.

Most decode GEMM operations on an iGPU will be memory-bandwidth bound due to shared system memory bandwidth.

---

## Platform-Specific Considerations (iGPU)

### 1. Shared Memory Bandwidth

iGPUs use system memory (LPDDR5x on Xe3-PTLH) shared with the CPU. Memory-intensive GPU workloads compete with CPU for bandwidth. Ensure minimal CPU memory traffic during GPU GEMM execution.

### 2. Thermal Throttling

iGPU sustained workloads may hit thermal limits. Benchmark with sustained iterations (100+) to measure steady-state performance, not burst.

### 3. Power Management

iGPU frequency scales dynamically. Use `ze_command_queue_desc_t` with `ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH` or set GPU frequency via system tools for consistent benchmarking.

### 4. USM vs Buffer API

Prefer USM (Unified Shared Memory) on iGPU platforms since GPU and CPU share the same physical memory:

```cpp
auto* A = sycl::malloc_shared<sycl::half>(M * K, q);
auto* B = sycl::malloc_shared<sycl::half>(K * N, q);
auto* C = sycl::malloc_shared<sycl::half>(M * N, q);
```

---

## Comparison: oneDNN vs ESIMD

| Aspect | oneDNN | ESIMD Custom Kernel |
|--------|--------|-------------------|
| Development effort | Low (API call) | High (kernel programming) |
| Performance portability | Automatic across GPUs | Manual tuning per GPU |
| FP16 GEMM quality | Highly optimized, auto-tuned | Can match/exceed with effort |
| Fusion opportunities | Post-ops API (bias, relu) | Unlimited (custom fused kernels) |
| Debug/profile | Black box | Full ISA visibility |
| Best for | Standard GEMM, quick prototyping | Fused attention, custom patterns |

**Recommendation**:
- Start with oneDNN for standard GEMM operations
- Use ESIMD only when you need custom fusion (e.g., fused attention kernels) or the oneDNN performance is insufficient
- oneDNN's auto-tuning is particularly valuable on new architectures where manual tuning data is limited

---

## Build and Run

### Build with oneDNN + SYCL

```powershell
# Windows (icpx)
icpx test_onednn_gemm.cpp -o test_gemm.exe `
    -fsycl -fsycl-targets=spir64_gen `
    -Xs "-device <ptl|bmg>" `
    -I"%DNNL_DIR%\include" -L"%DNNL_DIR%\lib" -ldnnl -lsycl -O2

# Linux (icpx)
icpx test_onednn_gemm.cpp -o test_gemm \
    -fsycl -fsycl-targets=spir64_gen \
    -Xsycl-target-backend=spir64_gen "-device <ptl|bmg>" \
    -I${DNNL_DIR}/include -L${DNNL_DIR}/lib -ldnnl -O2
```
(device target follows the resolved platform — `ptl` for Xe3-PTL contracts, `bmg` for Xe2-BMG)

### Benchmarking Pattern

```cpp
// Warmup
for (int i = 0; i < 5; i++) {
    matmul_prim.execute(strm, args);
    strm.wait();
}

// Timed iterations
auto start = std::chrono::high_resolution_clock::now();
for (int i = 0; i < 100; i++) {
    matmul_prim.execute(strm, args);
    strm.wait();
}
auto end = std::chrono::high_resolution_clock::now();
double ms = std::chrono::duration<double, std::milli>(end - start).count() / 100.0;
double tflops = 2.0 * M * N * K / (ms * 1e9);
printf("M=%d N=%d K=%d: %.2f ms, %.2f TFLOPS\n", M, N, K, ms, tflops);
```

---

## Troubleshooting

### 1. Primitive Creation Fails

```
dnnl_status_t: unimplemented
```

Check that the data type combination is supported on the GPU. FP16xFP16->FP16 should be universally supported on Intel Xe2/Xe3 GPUs.

### 2. Low Performance

- Verify GPU is not thermally throttling (check `intel_gpu_top` or equivalent)
- Ensure USM allocations are device-accessible
- Check for CPU-GPU memory contention
- Try `format_tag::any` for optimal internal layout

### 3. Numerical Differences vs CPU Reference

FP16 GEMM has limited precision. For K > 1024, accumulation errors grow. oneDNN uses FP32 internal accumulation by default for FP16 GEMM, but verify with:
```cpp
// Force FP32 accumulation
attr.set_accumulation_mode(accumulation_mode::strict);
```

---

## Related Skills

| Skill | Relevance |
|-------|-----------|
| `xe3-esimd-kernels` | ESIMD kernel development on PTL/Xe3 |
| `onednn-fp8-gemm` | Quantized FP8 GEMM variants via oneDNN |
| `intel-gpu-kernel-opt` | General GPU optimization methodology |
| `intel-esimd-base` | Foundational ESIMD for custom kernel alternative |
| `intel-esimd-attn-gemm` | Attention GEMM patterns (ESIMD approach) |
