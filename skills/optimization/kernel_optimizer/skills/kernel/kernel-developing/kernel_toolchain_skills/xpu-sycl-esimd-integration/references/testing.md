# Testing ESIMD Kernels

Methodology for correctness verification and performance benchmarking of SYCL ESIMD
kernels in the LightX2V kernel package. Tests can be written in pure C++ (standalone,
no PyTorch dependency) or as Python pytest-style scripts using the built PYD extension.

---

## Table of Contents

1. [Correctness Testing](#correctness-testing)
2. [Performance Benchmarking](#performance-benchmarking)
3. [PyTorch Test Template](#pytorch-test-template)
4. [C++ Standalone Test Template](#c-standalone-test-template)
5. [Common Measurement Mistakes](#common-measurement-mistakes)

---

## Correctness Testing

### Rule 1: Check NaN FIRST

NaN in denominator silently passes threshold checks (`NaN < threshold` is false,
but `NaN / NaN = NaN` which also fails comparison in unexpected ways). Always check
before computing error metrics.

**C++:**
```cpp
int nan_count = 0;
for (int i = 0; i < total; i++) {
    if (std::isnan((float)gpu_output[i])) nan_count++;
}
if (nan_count > 0) {
    printf("FAIL: %d NaN values detected\n", nan_count);
    return false;
}
```

**PyTorch:**
```python
assert not torch.isnan(output).any(), f"NaN detected: {torch.isnan(output).sum()} values"
```

### Rule 2: FP32 CPU Reference

Always compute the reference in FP32 on CPU. Compare GPU FP16/BF16 output against it.

**PyTorch:**
```python
# Reference: promote to FP32, compute, then compare
ref = torch.matmul(a.float(), b.float())
output = my_kernel(a.half(), b.half())
rel_rms = torch.sqrt(((output.float() - ref) ** 2).mean() / (ref ** 2).mean() + 1e-30)
```

**C++:**
```cpp
void cpu_reference(const float* a, const float* b, float* c, int M, int N, int K) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += a[m*K+k] * b[k*N+n];
            c[m*N+n] = sum;
        }
}
```

### Rule 3: Thresholds by Kernel Type

| Kernel type | Metric | Pass threshold | Notes |
|-------------|--------|----------------|-------|
| GEMM FP16 | rel_rms | < 0.5% | FP16 accumulation error |
| SDP attention | max_diff | < max(0.1, scale * 1.5) | scale = 1/sqrt(HD) |
| GEMV W4A16 | rel_error | < 2% (where abs_diff > 1.0) | Quantization noise |
| GEMV W8A16 | rel_error | < 2% (where abs_diff > 1.0) | Lower quant noise |
| RMSNorm | rel_rms | < 0.1% | Simple element-wise |
| Element-wise | max_abs_diff | < 1e-3 | Should be near-exact |

**Relative RMS formula:**
```python
rel_rms = sqrt(mean((gpu - ref)^2) / (mean(ref^2) + 1e-30))
```

### Rule 4: Test at Small Sizes First, Then Production

| Kernel | Small (fast feedback) | Production |
|--------|----------------------|------------|
| GEMM | M=N=K=256 | M=N=K=4096 |
| SDP | q=16, kv=64 | q=4K, kv=4K |
| GEMV | N=256, K=256 | N=8192, K=4096 |

### Rule 5: Wide Data Range Testing

```python
# Standard: small uniform random
data = torch.randn(shape, dtype=torch.float16, device='xpu') * 0.01

# Also test:
# 1. Larger magnitudes (stress FP16 range)
data_wide = torch.randn(shape, dtype=torch.float16, device='xpu') * 1.0

# 2. Near-zero (denormal/flush-to-zero behavior)
data_tiny = torch.randn(shape, dtype=torch.float16, device='xpu') * 1e-4

# 3. Mixed (realistic model weights)
data_mixed = torch.randn(shape, dtype=torch.float16, device='xpu') * 0.5
```

**Avoid exact zeros** -- they hide bugs (zero * anything = zero, masking denormal issues).

### Rule 6: Corner Cases to Test

- Boundary sizes: N=1, batch=1 (minimum valid)
- Non-aligned sizes: N not a multiple of tile size
- Edge blocks: last tile partially filled
- Special values: all same value, alternating sign, monotonic sequence

---

## Performance Benchmarking

### Rule 1: Cache Busting (Buffer Rotation)

Without buffer rotation, L2/L3 caches the working set across iterations, giving
inflated bandwidth numbers (often 2-3x).

```python
NBUF = 8
inputs = [torch.randn(shape, dtype=torch.float16, device='xpu') for _ in range(NBUF)]
outputs = [torch.empty(out_shape, dtype=torch.float16, device='xpu') for _ in range(NBUF)]

for i in range(ITERS):
    idx = i % NBUF
    my_kernel(inputs[idx], outputs[idx])
    torch.xpu.synchronize()
```

| Kernel type | Cache bust? | NBUF | Reason |
|-------------|-------------|------|--------|
| GEMM (compute-bound) | No | 1 | Compute dominates; L2 hit is fine |
| SDP decode (BW-bound) | Yes | 4-8 | K+V fit in L2 across iterations |
| GEMV (weight-dominated) | Yes | 32-128 | 32 MB weight >> L3 capacity |

### Rule 2: Iteration Counts

| Kernel time | Minimum iters | Reason |
|-------------|---------------|--------|
| >= 1 ms | 100 | Each iter is stable |
| < 1 ms | 1000 | Launch jitter (~5-10 us) needs averaging |

### Rule 3: Warmup

```python
# Minimum 5, prefer 20 for compute-bound kernels
for _ in range(20):
    my_kernel(input, output)
    torch.xpu.synchronize()
```

### Rule 4: Roofline Reporting

Always report measured metric + theoretical peak + percentage:

```python
# Compute-bound (GEMM, SDP)
flops = 2 * M * N * K  # for GEMM
tflops = flops / (ms * 1e9)
peak_tf = 135.0  # BMG XMX FP16 peak
print(f"Compute: {tflops:.2f} TFLOPS ({tflops/peak_tf*100:.1f}% of {peak_tf})")

# Memory-bound (GEMV, element-wise)
data_bytes = input_bytes + output_bytes
bw_gbs = (data_bytes / 1e9) / (ms / 1e3)
peak_bw = 520.0  # BMG practical peak
print(f"BW: {bw_gbs:.1f} GB/s ({bw_gbs/peak_bw*100:.1f}% of {peak_bw})")
```

**Hardware constants for roofline:**

| GPU | XMX FP16 Peak | BW Peak | L3 Cache |
|-----|--------------|---------|----------|
| BMG (Xe2 dGPU) | 135 TFLOPS | 520 GB/s | ~16 MB |
| LNL (Xe2 iGPU) | ~45 TFLOPS | 90 GB/s | ~8 MB |
| PTL (Xe3 iGPU) | ~67 TFLOPS | 112 GB/s | 16 MB |

### Rule 5: Synchronization

SYCL is async. Always synchronize before timing:

```python
torch.xpu.synchronize()
t0 = time.perf_counter()
for i in range(ITERS):
    my_kernel(inputs[i % NBUF], outputs[i % NBUF])
    torch.xpu.synchronize()
t1 = time.perf_counter()
ms_per_iter = (t1 - t0) / ITERS * 1000
```

In C++: `q.wait()` after each kernel launch.

---

## PyTorch Test Template

```python
"""
Test template for a new ESIMD kernel exposed via sycl_kernels package.
Run: python test/test_my_kernel.py
"""
import torch
import time
import sycl_kernels

def test_correctness():
    """Correctness: compare GPU output against FP32 CPU reference."""
    torch.manual_seed(42)
    device = 'xpu'

    shapes = [
        (256, 256),    # small (fast feedback)
        (4096, 4096),  # production
    ]

    for M, N in shapes:
        x = torch.randn(M, N, dtype=torch.float16, device=device) * 0.01

        # GPU kernel
        output = sycl_kernels.my_kernel(x)

        # NaN guard
        nan_count = torch.isnan(output).sum().item()
        assert nan_count == 0, f"NaN detected: {nan_count} values"

        # FP32 CPU reference
        ref = my_reference_impl(x.float().cpu()).to(device)

        # Relative RMS error
        diff = (output.float() - ref.float())
        rel_rms = torch.sqrt((diff ** 2).mean() / ((ref.float() ** 2).mean() + 1e-30)).item()

        status = "PASS" if rel_rms < 0.005 else "FAIL"
        print(f"  [{status}] shape={M}x{N}  rel_rms={rel_rms:.6f}")
        assert rel_rms < 0.005, f"rel_rms {rel_rms:.6f} exceeds threshold"


def test_performance():
    """Performance: measure throughput and report roofline percentage."""
    device = 'xpu'
    WARMUP, ITERS, NBUF = 20, 100, 8

    shapes = [(4096, 4096)]

    for M, N in shapes:
        inputs = [torch.randn(M, N, dtype=torch.float16, device=device) * 0.01
                  for _ in range(NBUF)]

        # Warmup
        for i in range(WARMUP):
            sycl_kernels.my_kernel(inputs[i % NBUF])
            torch.xpu.synchronize()

        # Timed run
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        for i in range(ITERS):
            sycl_kernels.my_kernel(inputs[i % NBUF])
            torch.xpu.synchronize()
        t1 = time.perf_counter()
        ms = (t1 - t0) / ITERS * 1000

        # Roofline
        flops = 2 * M * N  # adjust for your kernel
        tflops = flops / (ms * 1e9)
        peak = 135.0  # BMG
        print(f"  shape={M}x{N}  {ms:.3f} ms  {tflops:.2f} TFLOPS ({tflops/peak*100:.1f}%)")


if __name__ == "__main__":
    print("=== Correctness ===")
    test_correctness()
    print("\n=== Performance ===")
    test_performance()
    print("\nAll tests passed.")
```

---

## C++ Standalone Test Template

For testing ESIMD kernels without PyTorch dependency (compile directly with icpx):

```cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <chrono>
#include <random>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace sycl::ext::intel::esimd;

// --- CPU reference (FP32) ---
void cpu_reference(const float* input, float* output, int N) {
    for (int i = 0; i < N; i++) {
        output[i] = /* your reference computation */;
    }
}

// --- ESIMD kernel under test ---
void run_kernel(sycl::queue& q, sycl::half* d_in, sycl::half* d_out, int N) {
    q.parallel_for(sycl::nd_range<1>({(size_t)N}, {16}),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            // kernel body
        }).wait();
}

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    const int N = 4096;

    // --- Allocate and initialize ---
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

    std::vector<float> h_input(N), h_ref(N);
    for (int i = 0; i < N; i++) {
        float v = dist(gen);
        if (std::abs(v) < 1e-4f) v = (v >= 0.f) ? 1e-4f : -1e-4f;
        h_input[i] = v;
    }

    auto* d_in  = sycl::malloc_device<sycl::half>(N, q);
    auto* d_out = sycl::malloc_device<sycl::half>(N, q);

    // Copy to device (convert float -> half)
    std::vector<sycl::half> h_input_fp16(N);
    for (int i = 0; i < N; i++) h_input_fp16[i] = (sycl::half)h_input[i];
    q.memcpy(d_in, h_input_fp16.data(), N * sizeof(sycl::half)).wait();

    // --- Correctness ---
    run_kernel(q, d_in, d_out, N);

    std::vector<sycl::half> h_out(N);
    q.memcpy(h_out.data(), d_out, N * sizeof(sycl::half)).wait();

    // NaN check
    int nan_count = 0;
    for (int i = 0; i < N; i++)
        if (std::isnan((float)h_out[i])) nan_count++;
    if (nan_count > 0) { printf("FAIL: %d NaN\n", nan_count); return 1; }

    // FP32 reference
    cpu_reference(h_input.data(), h_ref.data(), N);

    // Relative RMS
    double rms = 0, ref_rms = 0;
    for (int i = 0; i < N; i++) {
        float diff = (float)h_out[i] - h_ref[i];
        rms += diff * diff;
        ref_rms += h_ref[i] * h_ref[i];
    }
    double rel_rms = std::sqrt(rms / (ref_rms + 1e-30));
    printf("Correctness: rel_rms = %.6f  %s\n", rel_rms, rel_rms < 0.005 ? "PASS" : "FAIL");

    // --- Performance ---
    constexpr int NBUF = 8, WARMUP = 20, ITERS = 100;

    std::vector<sycl::half*> d_ins(NBUF), d_outs(NBUF);
    for (int b = 0; b < NBUF; b++) {
        d_ins[b]  = sycl::malloc_device<sycl::half>(N, q);
        d_outs[b] = sycl::malloc_device<sycl::half>(N, q);
        std::mt19937 g(42 + b);
        std::vector<sycl::half> tmp(N);
        for (int i = 0; i < N; i++) {
            float v = dist(g);
            if (std::abs(v) < 1e-4f) v = (v >= 0.f) ? 1e-4f : -1e-4f;
            tmp[i] = (sycl::half)v;
        }
        q.memcpy(d_ins[b], tmp.data(), N * sizeof(sycl::half)).wait();
    }

    for (int i = 0; i < WARMUP; i++) { run_kernel(q, d_ins[i%NBUF], d_outs[i%NBUF], N); }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++) { run_kernel(q, d_ins[i%NBUF], d_outs[i%NBUF], N); }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    size_t data_bytes = 2 * N * sizeof(sycl::half);  // read + write
    double bw = (data_bytes / 1e9) / (ms / 1e3);
    printf("Performance: %.3f ms  %.1f GB/s (%.1f%% of 520)\n", ms, bw, bw/520*100);

    // Cleanup
    for (int b = 0; b < NBUF; b++) { sycl::free(d_ins[b], q); sycl::free(d_outs[b], q); }
    sycl::free(d_in, q); sycl::free(d_out, q);
    return 0;
}
```

**Compile and run:**
```bash
icpx test_my_kernel.cpp -o test_my_kernel.exe \
    -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"
powershell.exe -Command "& './test_my_kernel.exe'"
```

---

## Common Measurement Mistakes

1. **No cache busting on BW-bound kernel** -- inflates GB/s by 2-3x
2. **All-zero inputs** -- hides NaN/denormal bugs, triggers HW fast-paths
3. **Too few iterations for us-level kernels** -- launch jitter dominates
4. **No warmup** -- first 2-5 launches are cold (frequency ramp, instruction cache)
5. **Missing `q.wait()` / `torch.xpu.synchronize()`** -- SYCL is async
6. **Same seed for all buffers** -- effectively 1 buffer (all identical data)
7. **Reporting only time, not roofline%** -- can't judge if kernel is good
8. **Forgetting output bytes in BW calculation** -- underestimates data traffic
9. **Not checking NaN before error threshold** -- NaN silently passes comparisons
10. **Testing only aligned/happy-path sizes** -- misses boundary/edge-tile bugs
