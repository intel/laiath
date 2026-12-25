---
name: xe3-esimd-kernels
description: This skill should be used when writing, optimizing, benchmarking, or debugging SYCL ESIMD kernels targeting Intel Xe3 (Panther Lake/PTL, Panther Lake-H/PTLH) integrated GPU. Xe3 is the GPU architecture; PTL and PTLH are product names. Covers PTL hardware constraints (12 XE cores, ~104-105 GB/s sustained BW, iGPU memory limits), wave count optimization, thread/WG tuning, FP32 I/O tricks, decode kernel patterns, and all performance insights discovered through implementation. Use whenever the user mentions PTL, PTLH, Panther Lake, Panther Lake-H, or iGPU kernel optimization.
---

# Xe3 (Panther Lake/PTL, Panther Lake-H/PTLH) ESIMD Kernel Skill

> Internal platform notes: see `an internal-only file`.


Specialized knowledge for authoring and optimizing SYCL ESIMD kernels on Intel Xe3 (Panther Lake/PTL, Panther Lake-H/PTLH) integrated GPU.

---

## Xe3 (Panther Lake/PTL) Hardware Summary

| Spec | Value |
|------|-------|
| Architecture | Xe3, Panther Lake-H (PTLH) variant; Xe2/BMG-compatible ISA (DPAS SD=8/RC=8 convention unchanged) |
| XE Cores | **12** (vs BMG 32) |
| DRAM BW | **~104-105 GB/s** sustained (`BW_PROBE_SUSTAINED`; vs BMG ~581 GB/s) |
| FP16 XMX (DPAS) | **~50.4 TFLOPS @ 2100 MHz locked** (60 TFLOPS @ 2500 MHz turbo spec) |
| FP16 non-XMX (XVE) | **~12.6 TFLOPS @ 2100 MHz locked** (15 TFLOPS @ 2500 MHz turbo spec) |
| GRF | **8 KB/thread** (16 KB/thread = 256 regs x 64 B with doubleGRF) |
| Max HW threads | 64 per XE core (32 with doubleGRF); **768 device-wide (384 with doubleGRF)** |
| EUs per XE core | 8 |
| L3 (device-wide) | 16 MB |
| SLM per XE core | 192 KB (carved out of the L1 budget, not additional) |
| Concurrent WGs | 1 WG/core if 32t, 2 if 16t, **4 if 8t** (see below) |
| Memory type | **Shared system RAM** (iGPU) |

Authoritative per-platform numbers: skills/HW/xe3-ptl-12xe-b390/SKILL.md (this skill's table is a summary).

### Critical Difference from BMG
PTL has only **12 XE cores** vs BMG's 32. This means:
- Far fewer concurrent work-groups
- Wave count becomes the dominant performance factor
- Thread/WG configuration matters much more than on BMG

---

## Quick-Reference Rules

### Compilation
```bash
icpx <file>.cpp -o <out>.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF"
```
- **Always use doubleGRF** — 19% faster than no-doubleGRF for kernels bound by serial per-step dependency latency
- Check for "spill" in compiler output — spill kills performance
- Run: `powershell.exe -Command "& './<out>.exe'"`

### Wave Count Optimization (MOST IMPORTANT FOR PTL)
The #1 optimization lever on PTL is **reducing wave count**.

| Threads/WG | EUs/WG | WGs/Core | Concurrent WGs (12 cores) | Waves for H=36 |
|------------|--------|----------|--------------------------|-----------------|
| 32 | 8 | 1 | 12 | **3** |
| 16 | 4 | 2 | 24 | **2** |
| **8** | **2** | **4** | **48** | **1** |

**8t/V16 is optimal for recurrent kernels** (H=32-48):
- 1 wave vs 3 waves = 3x fewer synchronization points
- Per-step penalty is only ~2.4x (not 4x) due to better ILP
- Net result: **1.27x faster** than 32t/V4

However, for **decode kernels (T=1)**, 32t/V4 is better at B>=4:
- No serial dependency → pure parallelism wins
- 32 threads = better reduce parallelism
- 8t/V16 has too much per-thread work for single-step

### Memory Limits (iGPU)
- PTL shares system RAM — device allocations compete with CPU
- **Budget ~1 GB for device buffers** to be safe
- B=16 T=8192 H=36 D=128 FP32 = ~9.7 GB per buffer set — **will OOM**
- Use dynamic NBUF: `NBUF = max(2, min(8, (int)(1e9 / per_buf_bytes)))`
- Check `malloc_device` return for nullptr before use

### LSC Block Load/Store Limits (FP32)
- `block_load<float, 128>` = 512 bytes — **exceeds 256-byte LSC limit for D32**
- **Split into 2 x block_load<float, 64>** (256 bytes each):
```cpp
simd<float, 128> vec;
vec.template select<64, 1>(0)  = block_load<float, 64>(ptr);
vec.template select<64, 1>(64) = block_load<float, 64>(ptr + 64);
```
- This applies to all FP32 vectors of HEAD_DIM=128

### Cache Hints for Stores
- For `lsc_block_store`: L2 must be `uncached` or `write_back` — **NOT `cached`**
- Valid store hints: `(streaming, uncached)`, `(write_through, uncached)`, `(write_back, write_back)`
- For loads: `(streaming, cached)` and `(cached, cached)` are both valid

### SYCL_EXTERNAL Functions
- **DO NOT use** `SYCL_ESIMD_FUNCTION SYCL_EXTERNAL inline` helper functions outside the kernel lambda
- They cause **silent crashes** (exit code 1, no output)
- **Always inline** all ESIMD operations directly inside the kernel lambda

---

## Performance Results

### Recurrent GLA (FP16 I/O, H=36, T=8192, B=1)
| Config | Time | GB/s | BW% | Waves |
|--------|------|------|-----|-------|
| 32t/V4 | 8.06 ms | 37.8 | 36.0% | 3 |
| 16t/V8 | 8.92 ms | 34.2 | 32.6% | 2 |
| **8t/V16** | **6.37 ms** | **47.9** | **45.6%** | **1** |

### Recurrent GLA (FP32 I/O, H=36, T=8192)
| Config | B | Time | GB/s | BW% |
|--------|---|------|------|-----|
| **8t/V16** | **1** | **7.33 ms** | **83.3** | **79.3%** |
| 32t/V4 | 1 | 12.3 ms | 49.5 | 47.1% |
| **8t/V16** | **4** | **30.9 ms** | **79.0** | **75.2%** |
| **8t/V16** | **16 (T=1K)** | **14.2 ms** | **90.4** | **86.1%** |

### Decode GLA (T=1, FP32 I/O, H=32)
| Config | B | Time | GB/s | BW% |
|--------|---|------|------|-----|
| 8t/V16 | 1 | 55 us | 77 | 73% |
| **32t/V4** | **1** | **67 us** | **64** | **61%** |
| **32t/V4** | **4** | **192 us** | **89** | **85%** |
| **32t/V4** | **8** | **373 us** | **91** | **87%** |
| **32t/V4** | **16** | **735 us** | **93** | **89%** |

### Key Insight: FP32 I/O for Higher BW%
- FP32 I/O doubles traffic without adding compute → BW% nearly doubles
- FP16 best: 45.6% BW → FP32 best: **79.3% BW** (1.74x higher)
- For B=16 T=1K: reaches **86.1% BW** — approaching practical peak

---

## Kernel Patterns

### Recurrent Kernel Template
```cpp
template<int THREADS_PER_HEAD, int V_PER_THREAD, int PREFETCH_DIST = 16>
void kernel(float* q, float* k, float* v, float* g,
            float* state, float* output,
            int64_t B, int64_t T, int64_t H, int64_t D, float scale,
            sycl::queue& q_sycl)
{
    static_assert(THREADS_PER_HEAD * V_PER_THREAD == HEAD_DIM);
    // nd_range: (B, H, THREADS_PER_HEAD) / (1, 1, THREADS_PER_HEAD)
    // State: simd<float, V_PER_THREAD * HEAD_DIM> per thread (FP32 always)
    // Hot loop: prefetch + load q,k,v,g → state update → dot product → store output
    // Tail loop: same without prefetch
}
```

### State Layout
- GPU: `state[vi][ki]` (row = value index, col = key index)
- CPU: `state[ki][vi]` (row = key index, col = value index)
- **They are transposed!** Zero initial state hides this; non-zero requires transpose

### Decode Split-Phase Pattern
```
Phase 1: Load all state rows (streaming L1 for large state)
Phase 2: Load token data (cached, shared across threads)
Phase 3: Compute state update + dot product
Phase 4: Store state (streaming L1, uncached L2) + output
```

### Algorithm
```
h_t = exp(g_t) * h_{t-1} + k_t (outer) v_t
out_t = h_t @ q_t * scale
```
Use `exp2(g * LOG2E)` instead of `exp(g)` — saves ~3 instructions.

---

## Benchmarking Rules (same as BMG)
- **Cache busting**: NBUF >= 2 buffer sets, different seeds (42 + i*137)
- **Warmup**: 20 iterations before timing
- **Iteration counts**: 100 for ms-level, 1000 for us-level (decode B=1)
- **NaN check first** before error comparison
- **Exception handling**: Always wrap main in try/catch for sycl::exception
- Use `std::endl` not `\n` for important output (forces flush before potential crash)

---

## Roofline Analysis

Traffic formula (recurrent, FP32):
```
bytes = (4 * B*T*H*D + B*T*H + 2 * B*H*D*D) * sizeof(float)
      = (Q + K + V + Output + gate + State_in + State_out) * 4
```

Traffic formula (decode, FP32):
```
bytes = (2 * B*H*D*D + 4 * B*H*D + B*H) * sizeof(float)
      = (State_in + State_out + Q + K + V + Output + gate) * 4
```

BW limit: `bytes / (105 GB/s) * 1000 = ms` (reference = `BW_PROBE_SUSTAINED` ~104-105 GB/s; 105 GB/s used as the roofline constant)

Classification:
- Recurrent: **Serial-dependency-bound** (h_t depends on h_{t-1}), actual >> BW limit
- Decode: **BW-bound** at B>=4, launch-overhead-bound at B=1

---

## Files

| File | Purpose |
|------|---------|
| `esimd_gla_recurrent_ptl.cpp` | Baseline recurrent (32t/V4 only) |
| `esimd_gla_recurrent_ptl_tuned.cpp` | Tuned recurrent — 3 configs (8/16/32t), FP16 I/O |
| `esimd_gla_recurrent_fp32_ptl.cpp` | FP32 I/O recurrent — best BW% |
| `esimd_gla_decode_fp32_ptl.cpp` | Decode (T=1) — FP32, B=1/4/16 |

## Common Pitfalls
1. **16t/V8 is SLOWER than 32t/V4** — per-step overhead (1.66x) nearly cancels wave reduction (1.5x)
2. **no-doubleGRF is 19% slower** — per-step efficiency matters more than occupancy for kernels bound by serial per-step dependency latency
3. **SYCL_EXTERNAL helpers crash silently** — always inline ESIMD ops in kernel lambda
4. **block_load<float, 128> exceeds LSC limit** — must split to 2x64
5. **lsc_block_store with L2=cached is invalid** — use uncached or write_back for L2
6. **State layout transposed between GPU/CPU** — beware with non-zero initial state
7. **B=16 T=8K FP32 H=36 OOM on iGPU** — use dynamic NBUF and check malloc_device returns

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
