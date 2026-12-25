---
name: intel-esimd-qkv-gemm
description: >
  Expert guidance for implementing high-performance QKV GEMM (Q @ KV) kernels on Intel
  GPUs using ESIMD. Use this skill whenever the user needs to compute Q @ KV (query
  applied to a precomputed key-value matrix), implement M-row tiled matmul with L3 cache
  exploitation, or project queries through a fixed KV matrix on Intel GPUs. Also trigger
  for output projection in attention, Q @ KV linear layer, M=8 row tiling without SLM,
  or any kernel computing O[seq, HD] = Q[seq, HD] @ KV[HD, HD] per head. Covers the
  M=8 row-tiling variant: each work-item handles 8 consecutive q rows against a fixed
  KV[HEAD_DIM, HEAD_DIM] matrix that stays hot in GPU L3 cache — achieving 6.37 TFLOPS,
  99.8 GB/s (no SLM needed).
---

# Intel ESIMD QKV GEMM — Q @ KV with M=8 Row Tiling

> Internal platform notes: see `an internal-only file`.


Computes `O[seq_len, HEAD_DIM] = Q[seq_len, HEAD_DIM] @ KV[HEAD_DIM, HEAD_DIM]` per head. Each work-item handles `M=8` consecutive q rows against the full (fixed) KV matrix. KV[32 KB for HEAD_DIM=128] is read directly from global memory — the GPU L3/LLC cache keeps it hot across all `seq_len/M` work-items for the same `(b, h)` after the first access.

**Achievements**:

| Stage | Time | TFLOPS | BW | Notes |
|---|---|---|---|---|
| M=1, single q row per work-item | 6.025 ms | 5.703 | 89.3 GB/s | Baseline |
| **M=8, global KV reads (final)** | **5.391 ms** | **6.373** | **99.8 GB/s** | **+12%** |

Config: bsz=1, NUM_HEADS=32, HEAD_DIM=128, seq_len=32K

> For KV computation (K^T @ V), see **intel-esimd-kv-gemm**.
> For QK scoring (Q × K^T), see **intel-esimd-qk-gemm-softmax** or **intel-esimd-qk-gemm-gqa**.

---

## Key Design Decisions

### 1. M=8 Q Rows per Work-Item (`constexpr`, Not Template Parameter)

Each work-item holds `q_vecs[M][HEAD_DIM]` + `acc[M][HEAD_DIM]` simultaneously:
- GRF: 8×256 B + 8×256 B + 256 B (kv_row transient) = **4.3 KB < 8 KB Xe2+**
- Reuse each `kv_row` (loaded once) across all M accumulator rows → M× better compute-to-load ratio
- `M=8` is a `constexpr int` inside the function body — **not a template parameter**

```cpp
template <int NUM_HEADS, int HEAD_DIM>
struct QKVGemmKernel {};

// nd_range: global=(bsz, NUM_HEADS, seq_len/M), local=(1, 1, 1)
sycl::nd_range<3> nd_rng(
    sycl::range<3>((size_t)bsz, (size_t)NUM_HEADS, (size_t)(seq_len / M)),
    sycl::range<3>(1, 1, 1));
```

No workgroup cooperation → no SLM, no barriers, `local=(1,1,1)`.

### 2. KV Read from Global Memory — No SLM Needed

KV[HEAD_DIM, HEAD_DIM] = 32 KB for HEAD_DIM=128. The GPU L3/LLC cache (typically 8–16 MB) keeps it hot across all `seq_len/M` work-items for the same `(b, h)`. Global reads achieve the same ~100 GB/s as explicit SLM management — with no SLM allocation or barriers.

```cpp
const half* KV_bh = kv_states + (size_t)(b * NUM_HEADS + h) * HEAD_DIM * HEAD_DIM;
// All seq_len/M work-items for this (b, h) share this 32KB KV block via L3 cache
```

### 3. Fully Unrolled HEAD_DIM Loop — Single `#pragma unroll`

Two-level KS-strided unrolling vs. single `#pragma unroll` produce identical codegen. Prefer the simpler single loop:

```cpp
// BEFORE (two-level unroll with KS stride):
#pragma unroll
for (int i = 0; i < HEAD_DIM; i += KS) {
    #pragma unroll
    for (int ki = 0; ki < KS; ki++) {
        simd<half, HEAD_DIM> kv_row = block_load<half, HEAD_DIM>(KV_bh + (i+ki)*HEAD_DIM);
        #pragma unroll
        for (int m = 0; m < M; m++) { acc[m] += q_vecs[m][i+ki] * kv_row; }
    }
}

// AFTER (single fully-unrolled loop — same codegen, simpler):
#pragma unroll
for (int i = 0; i < HEAD_DIM; i++) {
    simd<half, HEAD_DIM> kv_row = block_load<half, HEAD_DIM>(KV_bh + (size_t)i * HEAD_DIM);
    #pragma unroll
    for (int m = 0; m < M; m++) { acc[m] += q_vecs[m][i] * kv_row; }
}
```

With `#pragma unroll`, `i` is compile-time constant → `q_vecs[m][i]` is a constant-index scalar extract. The compiler emits the same packed FMA sequence either way.

> Issue all `block_load`s before compute to enable hardware memory-latency hiding — see **intel-esimd-base** (Kernel Design Rule 4).

---

## Full Kernel

See [`templates/qkv_gemm.cpp`](templates/qkv_gemm.cpp) for the complete kernel.

---

## Pitfalls

### 1. FP16 Accumulation Over HEAD_DIM=128 Terms Is Safe

Unlike KV GEMM which accumulates over `kv_len` (potentially thousands of terms), QKV GEMM accumulates over exactly `HEAD_DIM=128` terms per output element. FP16 accumulation stays accurate: `max_abs_err ≈ 0.09` (well within tolerance). No two-level accumulation needed here.

### 2. `seq_len` Must Be a Multiple of M=8

No bounds checking in the kernel — `seq_len/M` must be exact. Typical seq_len values (1024, 4096, 32768) are all multiples of 8. If seq_len can be arbitrary, add a scalar tail loop outside the ESIMD kernel.

### 3. Do Not Add SLM for KV — L3 Cache Is Sufficient

For HEAD_DIM=128, KV occupies 32 KB per head. The GPU L3/LLC (~8–16 MB) holds thousands of KV blocks simultaneously. Explicit SLM management adds barrier overhead with no measured benefit — global reads achieve the same ~100 GB/s throughput.

---

## Quick Reference

```cpp
// Template: template <int NUM_HEADS, int HEAD_DIM>
// Launch: nd_range global=(bsz, NUM_HEADS, seq_len/M), local=(1, 1, 1)
// M=8 constexpr (not template param), no SLM, no barriers

// Pattern: load Q rows, then iterate KV rows (L3-cached), accumulate
simd<half, HEAD_DIM> q_vecs[M];  // M q rows loaded upfront
simd<half, HEAD_DIM> acc[M];     // M output rows accumulate
for (int i = 0; i < HEAD_DIM; i++) {
    simd<half, HEAD_DIM> kv_row = block_load<half, HEAD_DIM>(KV_bh + i * HEAD_DIM);
    for (int m = 0; m < M; m++) acc[m] += q_vecs[m][i] * kv_row;
}
```

**Performance** (bsz=1, NUM_HEADS=32, HEAD_DIM=128, seq_len=32K):

| M rows per WI | Time | TFLOPS | BW |
|---|---|---|---|
| M=1 (baseline) | 6.025 ms | 5.703 | 89.3 GB/s |
| **M=8 (final)** | **5.391 ms** | **6.373** | **99.8 GB/s** |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
