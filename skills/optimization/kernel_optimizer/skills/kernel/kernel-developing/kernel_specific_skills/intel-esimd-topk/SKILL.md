---
name: intel-esimd-topk
description: >
  Expert guidance for implementing high-performance TopK selection kernels on Intel
  GPUs using ESIMD with compile-time K. Use this skill whenever the user needs to
  find the K largest (or smallest) values per row on Intel GPUs where K is a
  compile-time constant, implement KV cache eviction/pruning, attention block
  selection, or any row-wise top-K ranking kernel. Also trigger for streaming
  min-replacement heap algorithms in register file, V1 iterative max or V2 register
  heap approaches, pack_mask/fbl branchless replacement, or the 9.5x optimization
  journey from SLM to register-file streaming heap (28 ms → 2.9 ms, 3.0 → 30.1 GB/s).
---

# Intel ESIMD TopK — Register Heap (Compile-Time K)

> Internal platform notes: see `an internal-only file`.


Selects the K largest values and their column indices per row from a tensor of shape
`[..., N]` in FP16. Each work-item handles one row — no SLM, no barriers, plain `range<>`.

**Achievement**: 9.5x speedup (28.0 ms → 2.9 ms, 3.0 → 30.1 GB/s) via V2 streaming
min-replacement heap in register file (bsz=1, heads=2, seq=32K, N=512, K=64)

> For runtime top_k (K not known at compile time), see **intel-esimd-topk-runtime**.
> For fused softmax+topk+normalize pipeline, see **intel-esimd-topk-softmax**.

---

## Algorithm Choice

| Algorithm | Complexity | Best for |
|-----------|------------|----------|
| **V1: Iterative max** | O(K×N) | K very small (≤8), simple code |
| **V2: Streaming heap (register)** | O(N) | K known at compile time, K ≤ 32 |
| **V3: Global memory heap** | O(N) | K fully runtime — see intel-esimd-topk-runtime |

**V2 is ~1.78x faster than V1 for K=64, N=512.** V2 requires K as a compile-time constant.

### V1: Iterative Max
K passes over the array; each pass finds the global max, records it, then sets that position to -inf.

### V2: Streaming Min-Replacement Heap
Single pass; maintain a `simd<half, K>` heap in registers. For each new element:
- If it exceeds the heap minimum → replace the minimum lane.
- Use `hmin<half>(heap)` + `pack_mask` + `fbl` + `merge` for branchless replacement.

---

## Key Design Decisions

> Prefer register file over SLM for per-thread working data — see **intel-esimd-base** (Register File vs SLM). **Real impact here**: SLM → registers gave 8.0 ms → 5.6 ms.

### 1. Seed Heap with Real Data, Not -inf

```cpp
// BAD: K wasted replacements at startup
simd<sycl::half, K> heap(-65504.f);

// GOOD: real-data seed, no wasted work
simd<sycl::half, K> heap;
simd<int, K> hidx;
#pragma unroll
for (int i = 0; i < K; i++) { heap[i] = data[i]; hidx[i] = i; }
```

### 2. pack_mask + fbl for Branchless Min Position (CS = 8/16/32)

`pack_mask` only supports N = 8, 16, or 32. When K ≤ 32, single call:

```cpp
sycl::half mn = hmin<sycl::half>(heap);
int pos = (int)fbl(pack_mask(heap == mn));
simd_mask<K> rmask = (heap_iota == pos);
heap.merge(simd<sycl::half, K>(v), rmask);
hidx.merge(simd<int, K>(i),        rmask);
```

For K > 32, use CS=32 chunked replacement — see **intel-esimd-topk-runtime** (V3).

> Use `hmax`/`hmin` directly on the full register vector — see **intel-esimd-base** (Vectorization Techniques → Reductions). **Real impact here**: 5.6 ms → 3.3 ms.

### 3. Write Output Once After the Loop

```cpp
// BAD: store inside loop (multiple global writes)
for (...) { out_idx[ob + pos] = i; }

// GOOD: collect in register, one store at end
simd<int, K> hidx;
// ... fill hidx during loop ...
block_store<int, K>(out_idx + ob, hidx);
```

> `alignment<2>` for `half*` `block_load`/`block_store` — see **intel-esimd-base** (Memory Access Patterns). Note: `alignment<2>{}` (with braces) causes a parse error — use `alignment<2>` (no braces).

> `#pragma unroll` on compile-time loops — see **intel-esimd-base** (Loop Optimization).

---

## Optimization Journey (bsz=1, heads=2, seq=32K, N=512, K=64)

| Step | Time | Bandwidth | Technique |
|------|------|-----------|-----------|
| V1 initial (SLM, single loop with if) | 28.0 ms | 3.0 GB/s | SLM, nd_range, GROUP_SIZE=1 |
| + pack_mask + fbl | 18.8 ms | 4.5 GB/s | Replace scalar backward scan |
| + two-pass (branch-free pass A) | 16.1 ms | 5.2 GB/s | Remove if from inner loop |
| + FP16 arithmetic in pass A | 15.0 ms | 5.6 GB/s | Avoid float conversion |
| + collect output, one block_store | 14.7 ms | 5.7 GB/s | Reduce global write ops |
| + register file (no SLM) | 8.0 ms | 10.5 GB/s | **1.83x: registers vs SLM** |
| + hmax directly on full register vector | 5.6 ms | 15.1 GB/s | Eliminate running_max loop |
| V2: streaming min-replacement | 3.3 ms | 25.3 GB/s | O(N) vs O(K×N) algorithm |
| + real-data init + #pragma unroll | **2.9 ms** | **30.1 GB/s** | **Total: 9.5x vs V1 initial** |

---

## V2 Kernel Template (TopK only, K ≤ 32)

See [`templates/topk_v2.cpp`](templates/topk_v2.cpp) for the complete kernel.

> For the full fused softmax+topk+normalize version, see **intel-esimd-topk-softmax**.

---

## Pitfalls

### 0. Wave quantization of a multi-row top-k

A per-row top-k whose phase 1 spills into a second wave doubles its time at constant work per row
(B70, 128 co-resident WGs: draft top-16 77 -> 132 µs from m = 4 to m = 5). Size the chunk count so
phase 1 stays in one wave; bit-identical when the order is unique (value desc, index asc). Case:
`gemv-gguf-quant/references/spec-decode-multirow-b70.md` §4.

### 1. pack_mask only supports N = 8, 16, 32

For K > 32, split into CS=32 chunks — see **intel-esimd-topk-runtime** for the pattern.

### 2. Vexing parse: `simd<T, N> var(T(val));`

```cpp
// BAD — parsed as function declaration
simd<half, K> norm(half(ts));

// GOOD
simd<half, K> norm = simd<half, K>(half(ts));
```

---

## Quick Reference

```cpp
// Load/store with alignment for half*
simd<half, N> x = block_load<half, N>(ptr, properties{alignment<2>});
block_store<half, N>(ptr, data, properties{alignment<2>});

// Horizontal max/min (single hardware instruction on full vector)
float mx = hmax<float>(x_f);
half  mn = hmin<half>(heap);

// Find min position in heap (K ≤ 32)
uint32_t m = pack_mask(heap == mn);
int pos = (int)fbl(m);
simd_mask<K> mask = (iota == pos);
heap.merge(simd<half, K>(v), mask);
hidx.merge(simd<int,  K>(i), mask);

// Unroll inner element loop (compile-time bound)
#pragma unroll
for (int j = 0; j < K; j++) { ... }
```

**Performance** (bsz=1, heads=2, seq=32K, N=512, K=64):

| Version | Time | Bandwidth |
|---------|------|-----------|
| V1 initial | 28.0 ms | 3.0 GB/s |
| **V2 final** | **2.9 ms** | **30.1 GB/s** |

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. Whether top-K may fuse into the score epilogue depends on the scorer's semantics (softmax forbids pre-normalization selection; stateless ReLU-sum allows it). Read the catalog before designing the fusion structure.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
