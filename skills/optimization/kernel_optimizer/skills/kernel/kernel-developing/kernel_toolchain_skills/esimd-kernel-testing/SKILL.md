---
name: esimd-kernel-testing
description: Use this skill when writing correctness tests or performance benchmarks for any SYCL ESIMD GPU kernel targeting Intel Xe2/Xe3 GPUs (Lunar Lake/LNL, Battlemage/BMG, Panther Lake/PTL). Xe2 and Xe3 are the GPU architectures; LNL, BMG, and PTL are product names. Covers correctness verification (NaN guard, CPU reference, thresholds, data ranges, corner cases), performance benchmarking (cache busting, buffer rotation, warmup, iteration counts, roofline reporting), and common measurement mistakes. Per-platform hardware numbers come from the resolved skills/HW/<platform>/SKILL.md. Use whenever the user mentions testing, benchmarking, correctness checking, performance measurement, or roofline analysis for Intel GPU kernels.
---

# Intel GPU (Xe2/Xe3) Kernel Testing Methodology

Internal platform notes: see `an internal-only file`.

Rules and patterns for correctness verification and performance benchmarking of SYCL ESIMD kernels on Intel Xe2/Xe3 GPUs (Lunar Lake/LNL, Battlemage/BMG, Panther Lake/PTL). The methodology is cross-platform; per-platform hardware numbers come from the resolved `skills/HW/<platform>/SKILL.md`. Summarized from all Xe2/Xe3 kernel optimization skills (GEMM, SDP, GEMV, GLA/GDN linear attention).

---

## Part 1: Correctness Testing

### Rule 1: Check NaN FIRST (before any threshold comparison)

NaN in denominator silently passes threshold checks. Always guard:
```cpp
int nan_count = 0;
for (int i = 0; i < total; i++) {
    if (std::isnan((float)gpu_output[i])) nan_count++;
}
if (nan_count > 0) {
    printf("FAIL: %d NaN values\n", nan_count);
    return false;
}
// Only THEN compute relative error...
```

**Common NaN sources:**
- Softmax denominator → 0 (all attention scores = -inf)
- Division by zero in normalization
- All-zero input hiding denormal bugs (zero × anything = zero, masked by HW)

### Rule 2: Use FP32 CPU reference

Always compute reference in FP32 on CPU. Compare GPU FP16 output against it.
```cpp
// CPU reference: naive but correct, FP32 throughout
void cpu_reference(const float* a, const float* b, float* c, int M, int N, int K) {
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += a[m*K+k] * b[k*N+n];
            c[m*N+n] = sum;
        }
}
```

### Rule 3: Thresholds by kernel type

| Kernel type | Metric | Pass threshold | Notes |
|-------------|--------|----------------|-------|
| GEMM FP16 | rel_rms | < 0.5% | FP16 accumulation error |
| SDP attention | max_diff | < max(0.1, scale×1.5) | scale = 1/√HD ≈ 0.088 |
| GEMV W4A16 | rel_error | < 2% (when abs_diff > 1.0) | Quantization adds 1-5% error |
| GEMV W8A16 | rel_error | < 2% (when abs_diff > 1.0) | Quantization adds 0.1-0.5% |
| Linear attention recurrent | max_diff | < 0.1 | Error accumulates across T timesteps |
| Linear attention decode | max_diff | < 0.1 | Single step, less accumulation |

**Relative RMS computation:**
```cpp
double rms = 0.0, ref_rms = 0.0;
for (int i = 0; i < n; i++) {
    float diff = (float)gpu[i] - ref[i];
    rms += diff * diff;
    ref_rms += ref[i] * ref[i];
}
double rel_rms = std::sqrt(rms / (ref_rms + 1e-30));
```

### Rule 4: Test at small sizes first, then production

- **GEMM**: M=N=K=256 (fast feedback), then M=N=K=4096 (production)
- **SDP**: q_len=16, kv_len=64, then q_len=4K, kv_len=4K
- **Linear attention**: T=512 (fast), then T=8192 (production)
- **GEMV**: N=256, K=256 (fast), then N=8192, K=4096

### Rule 5: Wide data range testing

Test with varied input distributions to catch numerical edge cases:

```cpp
// Standard: small uniform random (avoids FP16 overflow in accumulation)
std::uniform_real_distribution<float> dist(-0.01f, 0.01f);

// Must also test:
// 1. Larger magnitudes (stress FP16 range)
std::uniform_real_distribution<float> dist_wide(-1.0f, 1.0f);

// 2. Near-zero values (denormal/flush-to-zero behavior)
std::uniform_real_distribution<float> dist_tiny(-1e-4f, 1e-4f);

// 3. Mixed magnitude (realistic model weights)
std::uniform_real_distribution<float> dist_mixed(-0.5f, 0.5f);

// 4. Negative-heavy (e.g., gates g ∈ [-5, 0] for linear attention)
std::uniform_real_distribution<float> dist_neg(-5.0f, 0.0f);
```

**Avoid exact zeros** — they hide bugs:
```cpp
if (std::abs(v) < 1e-4f) v = (v >= 0.f) ? 1e-4f : -1e-4f;
```

**Corner cases to always test:**
- Boundary sizes: N=1, T=1, B=1 (minimum valid)
- Non-aligned sizes: N not multiple of tile size
- Edge blocks: last tile partially filled
- Special values: all same value, alternating sign, monotonic sequence

### Rule 6: Seed determinism

Use fixed seeds for reproducibility:
```cpp
std::mt19937 gen(42);  // Fixed seed — same data every run
```

---

## Part 2: Performance Testing

### Rule 1: Use different buffers for memory-bound kernels (cache busting)

**Critical**: without buffer rotation, L2 caches the entire working set across iterations, giving fake bandwidth numbers (often 2-3× inflated).

```cpp
constexpr int NBUF = 8;  // 8 minimum; 32-128 for GEMV weight-dominated kernels

// Allocate independent buffer sets
std::vector<sycl::half*> d_input(NBUF), d_output(NBUF);
for (int i = 0; i < NBUF; i++) {
    d_input[i]  = sycl::malloc_device<sycl::half>(input_size, q);
    d_output[i] = sycl::malloc_device<sycl::half>(output_size, q);
    // Init each with DIFFERENT random data (different seed per buffer)
    std::mt19937 gen(42 + i);
    // ... fill and memcpy ...
}

// Rotate in benchmark loop
for (int i = 0; i < iters; i++) {
    int idx = i % NBUF;
    run_kernel(d_input[idx], d_output[idx], q);
    q.wait();
}
```

**When to cache-bust:**
| Kernel type | Cache bust? | NBUF | Rationale |
|-------------|-------------|------|-----------|
| GEMM (compute-bound) | No | 1 | L2 holds working set; compute dominates |
| SDP decode (BW-bound) | Yes | 4-8 | 4MB K+V per call; L2 caches across iters |
| GEMV (weight-dominated) | Yes | 32-128 | Weight set (32MB+) exceeds L3 (per-platform size from `skills/HW/<platform>/SKILL.md`); need cold cache lines |
| Linear attention recurrent | Yes | 8 | Q+K+V 258MB total; mostly HBM traffic |
| Linear attention decode | Yes | 8 | 2MB state per call; L2 can cache |

**Without cache busting**: BW-bound kernels can report 2-3× inflated GB/s (see Platform-Observed Evidence at the bottom for the measured inflation on BMG).

### Rule 2: Iteration counts (assuming GPU frequency is pinned)

| Kernel time scale | Minimum iters | Rationale |
|-------------------|---------------|-----------|
| ms-level (≥ 1 ms) | **100 iters** | Each iter is long enough for stable measurement |
| μs-level (< 1 ms) | **1000 iters** | Short kernels need more samples to average out launch jitter |

**Why**: GPU kernel launch overhead is ~5-10μs. For a 10μs kernel, launch jitter is 50-100% of runtime — need 1000+ samples. For a 3ms kernel, jitter is <1% — 100 samples suffice.

```cpp
const int ITERS = (expected_time_ms >= 1.0) ? 100 : 1000;

auto t0 = std::chrono::high_resolution_clock::now();
for (int i = 0; i < ITERS; i++) {
    run_kernel(d_input[i % NBUF], d_output[i % NBUF], q);
    q.wait();
}
auto t1 = std::chrono::high_resolution_clock::now();
double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
```

### Rule 3: Warmup

```cpp
// Minimum 5 iters; 20 preferred for compute-bound kernels
const int WARMUP = 20;
for (int i = 0; i < WARMUP; i++) {
    run_kernel(d_input[i % NBUF], d_output[i % NBUF], q);
    q.wait();
}
```

**Purpose**: GPU needs 2-5 kernel launches to reach steady-state frequency and fill instruction caches.

### Rule 4: Random non-zero initialization

```cpp
void rand_init(sycl::half* h_ptr, size_t n, float scale = 0.01f) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; i++) {
        float v = dist(rng);
        if (std::abs(v) < 1e-4f) v = (v >= 0.f) ? 1e-4f : -1e-4f;
        h_ptr[i] = (sycl::half)v;
    }
}
```

**All-zero inputs are dangerous**: they hide NaN/denormal bugs and trigger fast-path hardware shortcuts that don't reflect real workloads.

### Rule 5: Roofline reporting

Always report **measured metric** + **roofline limit** + **% of peak**:

```cpp
// Per-platform peaks: take from the resolved skills/HW/<platform>/SKILL.md
// (BW_PROBE_SUSTAINED_GBPS for memory-bound; XMX FP16 peak at the locked clock
// for compute-bound) -- never hardcode another platform's numbers as rules.

// Memory-bound kernels: report GB/s
size_t data_bytes = /* total bytes read + written */;
double bw_GBs = (data_bytes / 1e9) / (ms / 1e3);
double peak_bw = /* <platform> BW_PROBE_SUSTAINED_GBPS */;
double bw_limit_ms = (data_bytes / peak_bw / 1e9) * 1e3;
printf("BW: %.1f GB/s (%.1f%% of %.0f)  BW-limit: %.3f ms  Actual: %.3f ms (%.1fx)\n",
       bw_GBs, bw_GBs/peak_bw*100, peak_bw, bw_limit_ms, ms, ms/bw_limit_ms);

// Compute-bound kernels: report TFLOPS
double flops = /* 2*M*N*K for GEMM, etc */;
double tflops = flops / (ms * 1e9);
double peak_tf = /* <platform> XMX FP16 @ locked clock */;
printf("Compute: %.2f TFLOPS (%.1f%% of %.0f)\n", tflops, tflops/peak_tf*100, peak_tf);
```

**Classify the result:**
```
if (actual_ms > bw_limit_ms * 3.0)   → SERIAL-DEP OR HOST-DISPATCH BOUND (confirm host-boundedness via dispatch-gap/profiler check -- don't infer it from this ratio alone)
if (actual_ms > bw_limit_ms * 1.5)   → PARTIALLY BW BOUND (stalls or contention)
if (actual_ms <= bw_limit_ms * 1.1)  → AT BW ROOFLINE
```

### Rule 6: Per-platform hardware constants for roofline

Peak BW, XMX/XVE peaks, and cache sizes are **not rules in this skill** -- they
are per-platform measured numbers. Always take them from the resolved
`skills/HW/<platform>/SKILL.md` for the platform in use (`skills/HW/bmg-b70` for
Xe2-BMG, `skills/HW/xe3-ptl-12xe-b390` for Xe3-PTLH), using the sustained
figures (`BW_PROBE_SUSTAINED_GBPS` for memory-bound rooflines; XMX/XVE peaks at
the **locked** clock, not the turbo spec). The "Platform-Observed Evidence"
section at the bottom lists numbers previously measured on specific platforms,
for sanity reference only.

---

### Rule 7: A harness number counts only if the in-engine number agrees (R)

A kernel integrated into a framework can run very differently from its standalone harness. Seen
on B70 at prefill (Qwen4-35B-A3B, 2026-12):
- 256-GRF kernels spilled in the engine build only (`grf_size<256>` dropped by a JIT image):
  harness 4.2 ms vs engine ~23 ms per layer; 1.1 vs 7.2 ms (`sycl-esimd-build`).
- The same oneDNN GEMM config: 97 µs standalone with random data, 88 µs in layer 0, 130 µs in
  layers 1–39 (data / power state).

So:
1. Time the kernel **in the engine** with per-kernel busy time (vtune-lite) and compare with the
   harness before reporting it as done; check numGRF / spill of the engine binary.
2. Harness inputs: **real weights** and **real m** (the production rows, e.g. 2548 and 4096 for a
   4K prefill chunk) **plus edge m** (1, 5, 77, non-multiples of the tile), and a non-zero state
   where the kernel carries one.
3. For FFI-called kernels, a **ctypes (or similar) harness against the engine's shared library**
   isolates argument-order and out-of-bounds bugs in minutes. Symptom of an argument-order slip
   inside the engine: a ~260 s hang, then DEVICE_LOST at the first sync.
4. Bits: compare bitwise (DUMP / CMP) against the old path when the kernel is meant to be
   bit-identical (`kernel_basic_skills/deterministic-reduction-and-bit-identity`).

## Common Measurement Mistakes

1. **No cache busting on BW-bound kernel**: inflates GB/s by 2-3×. Always rotate buffers.
2. **All-zero inputs**: hides numerical bugs, triggers HW fast-paths, gives fake perf.
3. **Too few iterations for μs kernels**: launch jitter dominates. Use 1000 iters.
4. **No warmup**: first 2-5 launches are slower (cold caches, frequency ramp).
5. **Measuring wall-clock without `q.wait()`**: SYCL is async — must wait before timing.
6. **Single seed for all buffers**: all buffers have same data = same as 1 buffer. Use `seed + i`.
7. **Reporting only time, not roofline%**: impossible to judge if kernel is good without context.
8. **Forgetting output buffer in traffic**: state write-back, output store, etc. count toward BW.
9. **Not checking NaN before error threshold**: NaN / NaN = NaN, which passes `< threshold`.
10. **Testing only "happy path" sizes**: miss alignment bugs, edge-tile issues, boundary conditions.

---

## Complete Benchmark Template

```cpp
#include <sycl/sycl.hpp>
#include <chrono>
#include <vector>
#include <random>
#include <cmath>
#include <cstdio>

template<typename KernelFunc>
void benchmark(sycl::queue& q, const char* name,
               size_t data_bytes, KernelFunc kernel_fn,
               bool is_us_level = false)
{
    constexpr int NBUF = 8;
    const int WARMUP = 20;
    const int ITERS = is_us_level ? 1000 : 100;

    // ... allocate NBUF buffer sets, init with different seeds ...

    // Warmup
    for (int i = 0; i < WARMUP; i++) {
        kernel_fn(i % NBUF, q);
        q.wait();
    }

    // Timed run
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; i++) {
        kernel_fn(i % NBUF, q);
        q.wait();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

    // Report
    // Per-platform peak: from the resolved skills/HW/<platform>/SKILL.md
    // (BW_PROBE_SUSTAINED_GBPS) -- e.g. skills/HW/bmg-b70 for Xe2-BMG,
    // skills/HW/xe3-ptl-12xe-b390 for Xe3-PTLH.
    const double peak_bw = /* <platform> BW_PROBE_SUSTAINED_GBPS */;
    double bw = (data_bytes / 1e9) / (ms / 1e3);
    double bw_limit = (data_bytes / peak_bw) * 1e3;
    printf("=== %s ===\n", name);
    printf("  Time:     %.3f %s\n", is_us_level ? ms*1000 : ms, is_us_level ? "us" : "ms");
    printf("  BW:       %.1f GB/s (%.1f%% of %.0f)\n", bw, bw/peak_bw*100, peak_bw);
    printf("  BW limit: %.3f %s\n", is_us_level ? bw_limit*1000 : bw_limit, is_us_level ? "us" : "ms");
    printf("  Ratio:    %.2fx BW limit\n", ms / bw_limit);
}
```

---

## Platform-Observed Evidence

Numbers below were measured on specific platforms during this methodology's
development. They are **evidence, not rules** -- always resolve the current
per-platform numbers from the authoritative `skills/HW/<platform>/SKILL.md`
(`skills/HW/bmg-b70` for Xe2-BMG, `skills/HW/xe3-ptl-12xe-b390` for Xe3-PTLH).

- **Xe2-BMG (Battlemage)**: practical peak BW ~520 GB/s; true measured BW ~571
  GB/s for GEMV and ~349 GB/s for SDP decode (without cache busting these
  showed fake ~1200 / ~1400 GB/s); XMX FP16 ~135 TF; XVE FP32 ~4 TF
  (estimated); kernel launch overhead ~5-10 μs; L2 ~16 MB shared across cores.
- **Xe3-PTLH (12 XE-core "B390")**: sustained BW ~104-105 GB/s
  (`BW_PROBE_SUSTAINED`); XMX FP16 ~50.4 TF and XVE ~12.6 TF at the locked 2100
  MHz operating point.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
