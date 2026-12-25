---
name: intel-esimd-kv-gemm
description: >
  Expert guidance for implementing high-performance KV GEMM (K^T @ V) kernels on Intel
  GPUs using ESIMD. Use this skill whenever the user needs to compute K^T @ V (the value
  aggregation step in attention), implement cooperative SLM K+V caching, optimize
  bandwidth-bound matmul with workgroup cooperation on Intel GPUs, or handle two-level
  FP16 accumulation for long kv sequences. Also trigger for attention value projection,
  KV cache matmul, workgroup SLM strategies for matrix multiply, block_load cooperative
  patterns, or any kernel computing O = K^T @ V where kv_len is large. Covers the
  cooperative SLM K+V cache variant: M=8 K-columns per thread, GS=16 threads per head,
  VS=16 rows per SLM tile — achieving 6.7 TFLOPS, 105 GB/s (3x over naive baseline).
---

# Intel ESIMD KV GEMM — K^T @ V with Cooperative SLM K+V Cache

> Internal platform notes: see `an internal-only file`.


Computes `O[HEAD_DIM, HEAD_DIM] = K^T[HEAD_DIM, kv_len] @ V[kv_len, HEAD_DIM]` per head. Each workgroup of `GS=HEAD_DIM/M` threads cooperates: each thread owns `M=8` columns of K (rows of K^T) and accumulates `M` full `HEAD_DIM`-wide output rows. Both K and V rows are cooperatively loaded into separate SLM regions per VS-tile, eliminating redundant global loads across all GS threads.

**Achievements**:

| Optimization stage | Time | TFLOPS | BW |
|---|---|---|---|
| Naive baseline (independent threads, fp32 acc) | 7.86 ms | 2.18 | 34 GB/s |
| SLM K-cache (block_load → SLM) | 6.692 ms | 2.567 | 40.3 GB/s |
| 2D load K→SLM | 4.660 ms | 3.686 | 57.8 GB/s |
| K→registers (2D), V→SLM (column-sliced 2D) | 3.146 ms | 5.461 | 85.7 GB/s |
| K→registers (2D), V→SLM (row-sliced block_load) | 2.644 ms | 6.498 | 101.9 GB/s |
| K+V both in SLM (block_load, separate regions) | 2.575 ms | 6.671 | 104.6 GB/s |
| **K+V SLM, VS=16 (final)** | **2.553 ms** | **6.729** | **105.5 GB/s** |

Config: bsz=1, NUM_HEADS=32, kv_len=16384, HEAD_DIM=128

> For QK scoring (Q × K^T) with or without GQA, see **intel-esimd-qk-gemm-softmax** or **intel-esimd-qk-gemm-gqa**.
> For QKV projection (Q @ KV), see **intel-esimd-qkv-gemm**.

---

## Key Design Decisions

### 1. Thread Decomposition: M=8 K-Columns per Thread, GS=HEAD_DIM/M

```cpp
template <int NUM_HEADS, int HEAD_DIM, int VS>
// M  = 8             — K-columns owned per thread (constexpr in function body)
// GS = HEAD_DIM / M  — threads per workgroup (=16 for HEAD_DIM=128)
// VS                 — kv rows per SLM tile per iteration (optimal: 16)
// V_ROWS = VS / GS   — rows each thread loads into SLM (derived)

constexpr int M         = 8;
constexpr int GS        = HEAD_DIM / M;
constexpr int V_ROWS    = VS / GS;
constexpr int K_SLM_OFF = 0;
constexpr int V_SLM_OFF = VS * HEAD_DIM * (int)sizeof(half);
constexpr int SLM_SIZE  = 2 * VS * HEAD_DIM * sizeof(half);  // K and V in separate halves
```

**nd_range**: global = `(bsz, NUM_HEADS, GS)`, local = `(1, 1, GS)`.

**M=8 (GS=16) is optimal** for HEAD_DIM=128:
- M=16 (GS=8): `acc[16]` of `simd<half,128>` = 4KB → register spill → 4.641 ms
- M=8 (GS=16): `acc[8]`, V_ROWS=1 (VS=16) → acc fits in GRF → **2.553 ms**
- M=4 (GS=32): too little work per barrier → 3.537 ms

**VS=16 is optimal**:
- VS=16: V_ROWS=1, SLM=8KB, 2 barriers per 16 rows → **2.553 ms**
- VS=32: V_ROWS=2, SLM=16KB, 2 barriers per 32 rows → 2.601 ms
- VS=64: V_ROWS=4, SLM=32KB → reduced occupancy → 2.656 ms

### 2. Cooperative K+V Load into SLM

K and V are loaded cooperatively into separate SLM halves per VS-tile. Each thread loads `V_ROWS` full rows via `block_load<half, HEAD_DIM>`. Two separate unrolled loops (K first, then V) allow the compiler to issue all loads before any stores.

```cpp
const int row_base = lid * V_ROWS;

for (int t = 0; t < kv_len; t += VS) {
    // K → SLM lower half
    #pragma unroll
    for (int rr = 0; rr < V_ROWS; rr++) {
        simd<half, HEAD_DIM> k_row = block_load<half, HEAD_DIM>(
            K_bh + (size_t)(t + row_base + rr) * HEAD_DIM);
        slm_block_store<half, HEAD_DIM>(
            K_SLM_OFF + (row_base + rr) * HEAD_DIM * (int)sizeof(half), k_row);
    }
    // V → SLM upper half
    #pragma unroll
    for (int rr = 0; rr < V_ROWS; rr++) {
        simd<half, HEAD_DIM> v_row = block_load<half, HEAD_DIM>(
            V_bh + (size_t)(t + row_base + rr) * HEAD_DIM);
        slm_block_store<half, HEAD_DIM>(
            V_SLM_OFF + (row_base + rr) * HEAD_DIM * (int)sizeof(half), v_row);
    }
    barrier();  // 1 of 2: wait for K+V SLM fill
    // ... compute ...
    barrier();  // 2 of 2: guard SLM before next iteration
}
```

**Why `block_load` instead of `lsc_load_2d` for K?** All GS threads issuing full-row `block_load`s simultaneously gives a larger, uniform memory request pattern for the hardware to pipeline. Measured: `block_load` K+V SLM is ~4% faster than `lsc_load_2d` K + V SLM.

**Why row-sliced (not column-sliced) SLM stores?** Column-sliced 2D loading requires strided SLM stores (stride = `HEAD_DIM`). Row-sliced `block_load` → contiguous `slm_block_store` — simpler addressing, no scatter. ~19% faster than column-sliced.

**Why SLM beats global for both K and V?** Without SLM, all GS=16 threads load the same rows redundantly (16× global traffic). With SLM, each row is fetched once from global and shared.

### 3. Compute: K Slice from SLM, V Row from SLM, Two-Level FP16 Accumulation

After the barrier, each thread reads its K column slice and V rows from SLM in a merged loop:

```cpp
simd<half, HEAD_DIM> sub_acc[M];
#pragma unroll
for (int ii = 0; ii < M; ii++) sub_acc[ii] = half(0);

for (int tt = 0; tt < VS; tt++) {
    simd<half, M>        k_slice = slm_block_load<half, M>(
        K_SLM_OFF + (tt * HEAD_DIM + i_base) * (int)sizeof(half));
    simd<half, HEAD_DIM> v_row   = slm_block_load<half, HEAD_DIM>(
        V_SLM_OFF + tt * HEAD_DIM * (int)sizeof(half));
    #pragma unroll
    for (int ii = 0; ii < M; ii++) {
        half k_val = k_slice[ii];   // scalar; GPU FMA broadcasts natively
        sub_acc[ii] += k_val * v_row;
    }
}
// Flush VS-tile sub_acc into global acc (limits fp16 term count per accumulator to VS)
#pragma unroll
for (int ii = 0; ii < M; ii++) acc[ii] += sub_acc[ii];
barrier();  // guard SLM before next iteration
```

`k_slice[ii]` is a scalar `half`; Intel GPU FMA natively broadcasts it — no `replicate_w` needed.

**Two-level FP16 accumulation** is essential:
- `sub_acc` resets each VS-tile (≤16 terms per accumulator)
- `acc` accumulates flushed `sub_acc` values (kv_len/VS terms)
- Reduces max_abs_err 6.8× (5.97 → 0.88) vs single-level, with no performance regression

---

## Full Kernel

See [`templates/kv_gemm.cpp`](templates/kv_gemm.cpp) for the complete kernel.

---

## Pitfalls

### 1. Single-Level FP16 Accumulation Fails for kv_len > 256

A single `simd<half, HEAD_DIM> acc[M]` accumulating all kv_len rows in fp16 gives max_abs_err ≈ 6.0 (FAIL) for kv_len=1024. FP16 cannot represent sums of 1000+ terms accurately.

**Use two-level accumulation** — `sub_acc` resets each VS-tile (≤16 terms), flush to global `acc`. Error 6.8× better (5.97 → 0.88), no performance regression:

```cpp
// GOOD: two-level fp16
simd<half, HEAD_DIM> acc[M];
for (int ii = 0; ii < M; ii++) acc[ii] = half(0);

for (int t = 0; t < kv_len; t += VS) {
    simd<half, HEAD_DIM> sub_acc[M];
    for (int ii = 0; ii < M; ii++) sub_acc[ii] = half(0);
    for (int tt = 0; tt < VS; tt++) {
        // ...
        for (int ii = 0; ii < M; ii++) sub_acc[ii] += k_val * v_row;
    }
    for (int ii = 0; ii < M; ii++) acc[ii] += sub_acc[ii];  // flush
}

// BAD: single-level fp16 accumulates kv_len terms → precision loss
simd<half, HEAD_DIM> acc[M];
for (int tt = 0; tt < kv_len; tt++) {
    for (int ii = 0; ii < M; ii++) acc[ii] += k_val * v_row;  // up to kv_len terms
}
```

If even two-level fp16 is insufficient (very large kv_len, tight error budget), switch to fp32 global acc with fp16 sub_acc — ~10% perf regression from doubled GRF and convert overhead.

### 2. `Transposed=true` Not Supported for `half` in `lsc_load_2d`

```cpp
// BAD: compile error "Transposed load is supported only for data size u32 or u64"
lsc_load_2d<half, SUB_HD, VS, 1, /*Transposed=*/true, ...>(payload);

// GOOD: use block_load for full rows, or Transposed=false with manual indexing
```

### 3. `lsc_load_2d` x Offset is in Element Units (Not Bytes)

```cpp
// BAD: byte offset — loads wrong columns (max_err=370)
config_2d_mem_access<half, SUB_HD, VS, 1> payload(ptr, wd, ht, pt,
    (int)(i_base * sizeof(half)), 0);  // WRONG

// GOOD: element offset
config_2d_mem_access<half, SUB_HD, VS, 1> payload(ptr, wd, ht, pt,
    (int)i_base, 0);  // CORRECT — element units
```

### 4. `lsc_load_2d` Returns Rvalue — Cannot Chain `.bit_cast_view()`

```cpp
// BAD: rvalue, compiler error or UB
auto tile = lsc_load_2d<uint32_t, ...>(payload).template bit_cast_view<half>().read();

// GOOD: store to named lvalue first
auto raw  = lsc_load_2d<uint32_t, ...>(payload);
auto tile = raw.template bit_cast_view<half>().read();
```

---

## Quick Reference

```cpp
// Template: template <int NUM_HEADS, int HEAD_DIM, int VS = 16>
// Launch: nd_range global=(bsz, NUM_HEADS, GS), local=(1, 1, GS)
// GS = HEAD_DIM / M = 16 (for M=8, HD=128)
// SLM = 2 * VS * HEAD_DIM * sizeof(half) = 8KB (VS=16, HD=128)
// Two barriers per VS-tile iteration

// Two-level accumulation pattern:
simd<half, HEAD_DIM> acc[M];    // global, accumulates kv_len/VS flush values
simd<half, HEAD_DIM> sub_acc[M]; // local, accumulates VS terms per tile
// ... compute sub_acc in inner loop ...
for (int ii = 0; ii < M; ii++) acc[ii] += sub_acc[ii];  // flush after each VS-tile
```

**Performance vs GS/VS tuning** (HEAD_DIM=128):

| M | GS | VS | Time | Notes |
|---|----|----|------|-------|
| 16 | 8 | 16 | 4.641 ms | Register spill (acc too large) |
| **8** | **16** | **16** | **2.553 ms** | **Optimal** |
| 4 | 32 | 16 | 3.537 ms | Too little work per barrier |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
