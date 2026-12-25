---
name: intel-esimd-topk-softmax
description: >
  Expert guidance for implementing fused softmax + TopK + normalize kernels on Intel
  GPUs using ESIMD. Use this skill whenever the user needs to fuse softmax with top-K
  selection and normalization in a single kernel pass, implement attention block
  selection with probability normalization, or compute softmax probabilities and
  immediately select the top-K entries. Also trigger for ESIMD softmax implementation,
  vectorized exp on simd<float,N> for a full row, detail::sum vs reduce pitfall
  (reduce silently returns 0), or any pipeline that chains softmax → top-K → normalize
  on the same data in one kernel. Covers the fused V2 variant achieving 43.2 GB/s
  (43% bandwidth utilization) for seq_len=32K, N=128, K=8.
---

# Intel ESIMD TopK — Fused Softmax + TopK + Normalize

> Internal platform notes: see `an internal-only file`.


Fuses three operations in a single kernel pass per row:
1. Load N fp16 → convert to float
2. Softmax: `hmax` → subtract → `exp` → sum → divide
3. Top-K streaming heap (V2 register file, compile-time K)
4. Normalize: `v_i / sum(v_i)` over the top-K values
5. Store normalized fp16 values + int32 indices

**Achievement**: 43.2 GB/s (43% of 100 GB/s peak) for seq_len=32K, N=128, K=8

> For TopK only (no softmax), see **intel-esimd-topk** (V2 register heap).
> For runtime K (K not known at compile time), see **intel-esimd-topk-runtime** (V3).

---

## Softmax in ESIMD

```cpp
simd<float, N> x_f = convert<float>(x_h);

// Max subtraction — hmax on the full N-element vector directly
float max_v = hmax<float>(x_f);
x_f -= max_v;

// exp on full vector (ADL inside using namespace esimd picks esimd::exp)
simd<float, N> exp_x = exp(x_f);

// Sum — use detail::sum (NOT reduce<float> — see Pitfalls)
float sum_e = sycl::ext::intel::esimd::detail::sum<float, float, N>(exp_x);

simd<sycl::half, N> sm = convert<sycl::half>(exp_x / sum_e);
```

Two rules that matter:
- Use `hmax<float>(x_f)` and `exp(x_f)` **directly on the full vector** — do not chunk.
- Use `detail::sum`, never `reduce<float>` — `reduce` resolves to `std::reduce` and silently returns 0.

## Normalize Top-K

```cpp
simd<float, TOP_K> fheap = convert<float>(heap);
float top_sum = sycl::ext::intel::esimd::detail::sum<float, float, TOP_K>(fheap);
simd<sycl::half, TOP_K> norm_vals = convert<sycl::half>(fheap / top_sum);
```

---

## Optimization Journey (seq_len=32K, N=128, K=8)

| Version | Time | Bandwidth | Notes |
|---------|------|-----------|-------|
| Initial (chunked exp, reduce<float>) | NaN | — | reduce<float> returns 0 → div-by-zero |
| Fixed (exp on full vector, detail::sum) | **230 µs** | **43.2 GB/s** | 43% of 100 GB/s peak |

---

## Complete Fused Kernel Template

See [`templates/softmax_topk_normalize.cpp`](templates/softmax_topk_normalize.cpp) for the complete kernel.

---

## Pitfalls

> For `reduce<float>` silently returning 0, see **intel-esimd-base** (Vectorization Techniques → Reductions).

### 1. `exp()` producing NaN

**Cause**: Chunking the exp computation, or skipping max subtraction before exp.

**Fix**: Apply `exp(x_f)` directly on the full vector *after* max subtraction:

```cpp
float max_v = hmax<float>(x_f);  // must subtract max first
x_f -= max_v;
simd<float, INPUT_DIM> exp_x = exp(x_f);  // direct on full vector, no chunking
```

---

## Quick Reference

```cpp
// Softmax on full N-element vector
float max_v = hmax<float>(x_f);                            // horizontal max
x_f -= max_v;                                              // max subtraction
simd<float, N> ex = exp(x_f);                              // vectorized exp
float s = sycl::ext::intel::esimd::detail::sum<float, float, N>(ex);  // sum (NOT reduce)
simd<half, N> sm = convert<half>(ex / s);                  // normalize

// Normalize top-K
simd<float, K> fheap = convert<float>(heap);
float ts = sycl::ext::intel::esimd::detail::sum<float, float, K>(fheap);
simd<half, K> norm = convert<half>(fheap / ts);
```

**Performance** (seq_len=32K, N=128, K=8):

| Version | Time | Bandwidth |
|---------|------|-----------|
| Initial (chunked exp, reduce<float>) | NaN | — |
| **Fixed (full-vector exp, detail::sum)** | **230 µs** | **43.2 GB/s** |

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. This kernel is the softmax row's fused epilogue (softmax + top-K + normalize). Stateless scorers (ReLU-sum) fuse selection directly into the score epilogue without normalization. Read the catalog before assuming softmax ordering.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
