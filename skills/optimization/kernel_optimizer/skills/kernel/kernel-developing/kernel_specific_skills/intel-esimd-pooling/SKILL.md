---
name: intel-esimd-pooling
description: >
  Expert guidance for implementing high-performance sliding-window pooling
  kernels on Intel GPUs using ESIMD. Use this skill whenever the user needs max
  pooling, mean pooling, attention block score pooling, or any sliding-window
  reduction over non-contiguous or strided data on Intel GPUs. Also trigger for
  ESIMD gather-based batch processing patterns, branchless boundary clamping,
  3D kernel range design, or any operation that aggregates values from overlapping
  windows across a tensor. Covers gather vs block_load trade-offs, batch size
  tuning (BS=32), vectorized stores, and the 82.9x optimization journey from
  naive to 72.8% bandwidth utilization.
---

# Intel ESIMD Pooling Skill

> Internal platform notes: see `an internal-only file`.


Expert guidance for implementing high-performance sliding-window pooling kernels on Intel GPUs using ESIMD. Covers QK max pooling with non-contiguous gather, 3D kernel design, branchless boundary handling, and the full 82.9x optimization journey.

---

## Table of Contents

1. [Scenario](#scenario)
2. [Optimization Journey](#optimization-journey)
3. [Key Design Decisions](#key-design-decisions)
4. [ESIMD Gather Pattern](#esimd-gather-pattern)
5. [Complete Kernel Template](#complete-kernel-template)
6. [Memory Access Analysis](#memory-access-analysis)
7. [Pitfalls and Fixes](#pitfalls-and-fixes)
8. [Quick Reference](#quick-reference)

---

## Scenario

**Task**: Sliding-window max pooling over attention block scores.

- **Input**: `[bsz, NUM_KV_HEADS, seq_len, num_blocks]` FP16
- **Output**: `[bsz, NUM_KV_HEADS, seq_len, num_pooled]` FP16
- **Window**: `[i * POOLING_STRIDE - 1, i * POOLING_STRIDE + POOLING_STRIDE + 1)` — WINDOW_SIZE = POOLING_STRIDE + 2 elements, overlapping, with boundary clamping
- **Typical parameters**: num_blocks = 512, num_pooled = 128, BLOCK_SIZE = 64, STRIDE = 16, POOLING_STRIDE = 4, WINDOW_SIZE = 6

**Challenge**: Each output element requires a small window of elements from a non-contiguous stride pattern. Adjacent windows overlap — cannot use simple sequential `block_load`.

---

## Optimization Journey

(bsz=1, NUM_KV_HEADS=2, seq_len=8192, num_blocks=512, num_pooled=128)

| Version | Time | BW | Technique |
|---------|------|----|-----------|
| v1: 1D range, scalar | 28.43 ms | 1.07% | Naive: 1D range, 1 element per thread, manual 4D index decode |
| v2: 3D range | 1.31 ms | 2.92% | 3D kernel range, 128 elem/thread, direct indexing — **21.7x** |
| v3: vectorized hot path | 0.808 ms | 4.73% | `block_load` for middle windows, scalar for boundaries — **1.62x** |
| **v4: ESIMD gather** | **0.343 ms** | **72.8%** | Gather-based batch processing, branchless offset clamping — **2.36x** |

**Total: 82.9x speedup**, 72.8% bandwidth utilization (target was 50%+)

### Why Each Step Mattered

**v1 → v2 (21.7x)**: The original 1D range with manual 4D index decoding created ~1M threads each processing 1 element. Switching to `range<3>(bsz, NUM_KV_HEADS, seq_len)` let each thread process all `num_pooled` outputs for its (batch, head, seq) combination — 128 outputs × WINDOW_SIZE elements each. Direct 3D indexing eliminated index decode overhead.

**v2 → v3 (1.62x)**: Used `block_load<sycl::half, WINDOW_SIZE>` for the hot-path (middle windows) but kept scalar loop for boundary windows (first, last, or any window that crosses the array boundary). This hybrid strategy avoids complex vectorized boundary logic.

**v3 → v4 (2.36x)**: Replaced per-window `block_load` with batched `gather`. Instead of computing one window at a time, processes 32 outputs in parallel: one `gather<sycl::half, 32>` call loads one element per window for all 32 outputs simultaneously. Reduced 128 block_load calls → 24 gather calls, and 128 stores → 4 vectorized stores.

---

## Key Design Decisions

### 1. Use 3D Kernel Range, Not 1D

Use `range<3>(bsz, NUM_KV_HEADS, seq_len)` — each thread processes all `num_pooled` outputs for its `(b,h,s)`. See **intel-esimd-base** (Kernel Design Rule 1) for the general pattern. **Impact here**: 28.43 ms → 1.31 ms (21.7×).

### 2. ESIMD Gather for Non-Contiguous Windows

When each output requires elements at stride ≠ 1, `gather` outperforms multiple `block_load` calls:

```cpp
// BAD: one block_load per output (non-contiguous → alignment issues, many calls)
for (int p = 0; p < num_pooled; p++) {
    simd<sycl::half, WINDOW_SIZE> win = block_load<sycl::half, WINDOW_SIZE>(
        input + input_base + window_start[p], properties{alignment<2>});
    output[p] = hmax(win);
}

// GOOD: gather 32 outputs simultaneously
simd<sycl::half, 32> max_vals(-65504.f);
for (int w = 0; w < WINDOW_SIZE; w++) {
    simd<int, 32> offsets = clamp(base_win_offsets + w, 0, num_blocks - 1);
    max_vals = max(max_vals, gather<sycl::half, 32>(
        input + input_base, simd<uint32_t, 32>(offsets) * sizeof(sycl::half)));
}
```

### 3. Branchless Boundary Handling via Offset Clamping

Instead of branching on boundary windows, clamp offsets to valid range. For max pooling, reading a valid element multiple times does not change the result:

```cpp
// BAD: branch per window
if (window_start < 0 || window_end > num_blocks) {
    // scalar fallback
} else {
    // vectorized path
}

// GOOD: clamp and always use vectorized path
simd<int, BS> base_win_offsets = max(pool_idx * POOLING_STRIDE + base_offsets - 1, 0);
// per window position w:
simd<int, BS> offsets = min(base_win_offsets + w, num_blocks - 1);
// Clamped reads are "harmless duplicates" — max is still correct
```

**Why this works for max pooling**: Clamping the lower bound to 0 means the first pool window reads `input[0]` twice — but `max(input[0], input[0]) = input[0]`, so the result is correct. Same logic for upper bound.

### 4. Batch Processing (BS = 32)

Process 32 outputs per iteration instead of 1:

```cpp
constexpr int BS = 32;  // optimal: tested 8, 16, 32, 64

// Hoisted once: [0, POOLING_STRIDE, 2*POOLING_STRIDE, ..., 31*POOLING_STRIDE]
simd<int, BS> base_offsets = simd<int, BS>(0, 1) * POOLING_STRIDE;

for (int pool_idx = 0; pool_idx < num_pooled; pool_idx += BS) {
    simd<sycl::half, BS> max_elems(-65504.f);
    simd<int, BS> base_win_offsets =
        max(pool_idx * POOLING_STRIDE + base_offsets - 1, 0);

    #pragma unroll
    for (int w = 0; w < WINDOW_SIZE; w++) {
        simd<int, BS> offsets = min(base_win_offsets + w, num_blocks - 1);
        max_elems = max(max_elems,
            gather<sycl::half, BS>(input + input_base,
                simd<uint32_t, BS>(offsets) * sizeof(sycl::half)));
    }
    // store max_elems for pool_idx..pool_idx+BS-1
}
```

**Why BS=32**: Matches the natural gather width (hardware processes 32 fp16 gathers efficiently). Larger batches (64) spill registers; smaller batches (8, 16) leave instruction throughput on the table.

### 5. Vectorized Store with FP16 Alignment

The output offset `output_base + pool_idx` is always a multiple of BS=32. `32 × sizeof(fp16) = 64 bytes` — meets default alignment requirements. No `alignment<2>` needed for the output store in this pattern.

```cpp
block_store<sycl::half, BS>(pooled_scores,
    (output_base + pool_idx) * sizeof(sycl::half),
    max_elems);  // 64-byte aligned — no properties needed
```

For the partial last batch (when `num_pooled % BS != 0`), fall back to scalar:

```cpp
int actual = std::min(BS, num_pooled - pool_idx);
if (actual == BS) {
    block_store<sycl::half, BS>(pooled_scores,
        (output_base + pool_idx) * sizeof(sycl::half), max_elems);
} else {
    for (int i = 0; i < actual; i++)
        pooled_scores[output_base + pool_idx + i] = max_elems[i];
}
```

---

## ESIMD Gather Pattern

> For `gather`/`scatter` API and byte-offset rules, see **intel-esimd-base** (Memory Access Patterns → Gather / Scatter).

### General Batch-Gather Pattern

```cpp
// Template for any sliding-window operation
constexpr int BS = 32;

// One-time: generate relative offsets within a batch
simd<int, BS> batch_rel = simd<int, BS>(0, 1) * STRIDE;  // [0, S, 2S, ..., 31S]

for (int out_idx = 0; out_idx < num_outputs; out_idx += BS) {
    simd<T, BS> result = identity_value;  // e.g., -inf for max, 0 for sum

    simd<int, BS> win_base = max(out_idx * STRIDE + batch_rel + WINDOW_OFFSET, 0);

    #pragma unroll
    for (int w = 0; w < WINDOW_SIZE; w++) {
        simd<int, BS> elem_offsets = min(win_base + w, max_elem_idx);
        simd<T, BS> loaded = gather<T, BS>(
            input + base,
            simd<uint32_t, BS>(elem_offsets) * sizeof(T));
        result = reduce_op(result, loaded);  // max / add / etc.
    }

    int n = std::min(BS, num_outputs - out_idx);
    if (n == BS)
        block_store<T, BS>(output + out_base + out_idx, result);
    else
        for (int i = 0; i < n; i++) output[out_base + out_idx + i] = result[i];
}
```

---

## Complete Kernel Template

See [`templates/qk_max_pooling_esimd.cpp`](templates/qk_max_pooling_esimd.cpp) for the complete compilable kernel.

---

## Memory Access Analysis

### v3 (per-window block_load) vs v4 (batch gather)

**v3 — 128 separate block_load calls**:
```
Thread (b=0, h=0, s=0) processes 128 pool outputs:
  pool_idx=0:  block_load window [0:6]   → 6 fp16 elements (12 bytes)
  pool_idx=1:  block_load window [3:9]   → 6 fp16 elements (12 bytes)
  ...
  pool_idx=127: block_load window [507:513]
  Total: 128 × 6 = 768 element loads + 128 scalar stores
```

**v4 — 24 gather + 4 block_store calls**:
```
Thread (b=0, h=0, s=0) processes 128 pool outputs in 4 batches of 32:
  batch 0 (pool 0..31):
    gather(w=0): 32 offsets → 32 fp16 elements (64 bytes, 1 instruction)
    gather(w=1): 32 offsets → 32 fp16 elements
    ... × 6 window positions = 6 gather calls
    block_store 32 results (64 bytes, 1 instruction)
  batch 1 (pool 32..63): same → 6 gather + 1 store
  batch 2, 3: same
  Total: 4×6 = 24 gather calls + 4 block_store calls
```

| Metric | v3 | v4 | Reduction |
|--------|----|----|-----------|
| Load instructions | 128 | 24 | 5.3× |
| Store instructions | 128 | 4 | 32× |
| Branching | per-window boundary check | none | fully branchless |

---

## Pitfalls and Fixes

> For 1D range pitfall, gather byte-offset rules, negative offset wrapping, and FP16 `block_load` alignment — see **intel-esimd-base** (Kernel Design Rule 1, Memory Access Patterns).

---

## Quick Reference

```cpp
// 3D kernel range (not 1D!)
q.parallel_for(sycl::range<3>(bsz, NUM_KV_HEADS, seq_len),
    [=](sycl::id<3> idx) SYCL_ESIMD_KERNEL { ... });
int b = idx[0], h = idx[1], s = idx[2];

// Arithmetic sequence: [0, STRIDE, 2*STRIDE, ..., 31*STRIDE]
simd<int, 32> batch_rel = simd<int, 32>(0, 1) * STRIDE;

// Window base (lower-clamped)
simd<int, 32> base_win = max(pool_idx * STRIDE + batch_rel - 1, 0);

// Gather one element per output (upper-clamped)
simd<int, 32> elem_idx = min(base_win + w, num_blocks - 1);
simd<sycl::half, 32> loaded = gather<sycl::half, 32>(
    input + input_base,
    simd<uint32_t, 32>(elem_idx) * (uint32_t)sizeof(sycl::half));

// Running max
simd<sycl::half, 32> result(-65504.f);  // FP16 -inf
result = max(result, loaded);

// Vectorized store (aligned when pool_idx is multiple of BS=32)
block_store<sycl::half, 32>(output + output_base + pool_idx, result);

// Partial last batch
int n = std::min(32, num_pooled - pool_idx);
if (n == 32) block_store<sycl::half, 32>(out + base + pool_idx, result);
else         for (int i = 0; i < n; i++) out[base + pool_idx + i] = result[i];

// Bandwidth calculation
// bytes = input_bytes + output_bytes
double bytes = (double)bsz*NKV*seq_len * (num_blocks + num_pooled) * sizeof(sycl::half);
double bw_gbs = bytes / (time_ns * 1e-9) / 1e9;
```

### When to Use Gather vs block_load

| Pattern | Recommendation |
|---------|---------------|
| Contiguous access (stride=1) | `block_load` |
| Strided / overlapping windows | `gather` with batch BS=32 |
| Single element per thread | scalar load |
| Non-power-of-2 window at arbitrary alignment | `gather` (avoids alignment issues) |

---

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. The pooling step is where scorer pre-computation lands (L2 norms for cosine scorers, mean-pooled keys for the DSA/QSA compressed indexer). Read before moving normalization work between pooling and scoring.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
