---
name: intel-esimd-topk-runtime
description: >
  Expert guidance for implementing high-performance TopK selection kernels with fully
  runtime top_k and input-size parameters on Intel GPUs using ESIMD. Use this skill
  whenever top_k or kv_blocks cannot be bounded at compile time (passed as function
  parameters), K > 32 (exceeding the pack_mask single-call limit), or simd<half, top_k>
  would be illegal due to a runtime K value. Also trigger for global-memory heap-based
  topk, V3 streaming heap with CS=32 chunked pack_mask/fbl replacement, single-pass
  heap_replace with simd min accumulator, or any kernel where K is dynamic. Covers
  the V3 global-memory heap variant achieving 9.6 GB/s at 2.8 ms.
---

# Intel ESIMD TopK — Global Memory Heap (Runtime K)

> Internal platform notes: see `an internal-only file`.


Use when `top_k` and/or `kv_blocks` cannot be bounded at compile time. The heap lives
directly in the output buffers `out_vals` / `out_idx` in global memory, operated on in
CS=32 chunks — because `simd<half, top_k>` is illegal when `top_k` is a runtime variable.

**Achievement**: V3 global-memory heap at 9.6 GB/s / 2.8 ms
(bsz=1, N_HEADS=32, q_blocks=512, kv_blocks=512, top_k=100, random input)

> For compile-time K with register heap (faster), see **intel-esimd-topk** (V2).
> For fused softmax+topk+normalize, see **intel-esimd-topk-softmax**.

---

## When to Use V3 vs V2

| Condition | Use |
|-----------|-----|
| K known at compile time, K ≤ 32 | V2 (intel-esimd-topk) — ~1.78x faster |
| K runtime / varies per call | V3 (this skill) |
| K > 32 (exceeds single pack_mask call) | V3 (this skill) |

---

## Key Differences from V2

| | V2 (register heap) | V3 (global memory heap) |
|--|-------------------|------------------------|
| Heap storage | `simd<half, K>` register | `out_vals` / `out_idx` global memory |
| Requires compile-time K | yes | no |
| Heap access cost | ~1 cycle | global memory latency |
| Chunk size | K (≤ 32) | CS=32 (fixed) |

---

## V3 Structure

Two phases:
1. **Phase 1**: Seed the heap with the first `top_k` elements; compute initial `heap_min`
   via a simd min accumulator (`simd<half, CS> min_v`) + single `hmin<half>` at the end.
2. **Phase 2**: Stream remaining elements in CS=32 chunks; call `heap_replace(v, i)` for
   each `v > heap_min`.

`heap_replace` does a **single-pass scan** of the heap in CS=32 chunks: finds the min
position via `pack_mask` + `fbl`, replaces it, and recomputes `heap_min` in the same scan
using a simd accumulator — avoiding a second heap traversal.

---

## Full V3 Template

See [`templates/topk_v3.cpp`](templates/topk_v3.cpp) for the complete kernel.

---

## Performance (bsz=1, N_HEADS=32, q_blocks=512, kv_blocks=512, top_k=100)

| Version | Time | Bandwidth | Notes |
|---------|------|-----------|-------|
| V1 (iterative max, modifies input) | 2.972 ms | 7.9 GB/s | input clobbered |
| V3 initial (macro, ICHUNK=128) | 1.092 ms | 24.4 GB/s | 2.72× vs V1 |
| + lambda `[[intel::sycl_explicit_simd]]` | 0.615 ms | 44.4 GB/s | better inlining |
| + unified CS=32 (remove ICHUNK) | 0.624 ms | 42.6 GB/s | simpler code |
| + simd min accumulator (Phase 1) | 0.682 ms | 39.0 GB/s | cleaner pattern |
| + `#pragma unroll` inner j loop | 0.624 ms | 42.6 GB/s | |
| **Random uniform input** | **2.776 ms** | **9.6 GB/s** | more heap_replace calls |

> Performance degrades with random input because nearly every element triggers
> `heap_replace`, which involves global memory reads per replacement. The 0.6 ms result
> was with deterministic decreasing input where Phase 2 caused almost zero replacements.

---

## Pitfalls

### 1. Scalar tail when `top_k % CS != 0`

The CS=32 chunked loop handles only `h_full * CS` elements. Always add a scalar loop
for the remaining `top_k % CS` elements in both Phase 1 and inside `heap_replace`.

### 2. Vectorized min accumulator in heap_replace

When scanning heap chunks to recompute `heap_min`, use a simd accumulator to avoid
a scalar if-chain:

```cpp
// BAD: scalar per-chunk
half new_min = half(65504.f);
for (...) { half cmn = hmin<half>(chunk); if (cmn < new_min) new_min = cmn; }

// GOOD: simd accumulator, single hmin at end
simd<half, CS> new_min_v(65504.f);
for (...) { new_min_v = min(new_min_v, chunk); }
half new_min = hmin<half>(new_min_v);
```

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. Whether top-K may fuse into the score epilogue depends on the scorer's semantics; dynamic-K selection is the general form of fixed-width indexer top-K (e.g. DSA/QSA top-512-blocks). Read the catalog before designing the fusion structure.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
