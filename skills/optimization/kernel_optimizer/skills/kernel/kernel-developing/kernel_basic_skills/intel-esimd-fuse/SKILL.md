---
name: intel-esimd-fuse
description: "Expert guidance for implementing fused multi-operation ESIMD kernels on Intel GPUs to eliminate memory round-trips (e.g., softmax + top-K + normalize, detail::sum vs reduce pitfall, RMSNorm SLM-reduce fusion, and fusing quantized KV-cache decompression into decode attention via orthogonal-rotation folding)."
---

# Intel ESIMD Kernel Fusion Patterns

This skill covers techniques for fusing multiple operations into a single ESIMD kernel
pass, eliminating intermediate global memory round-trips. The primary example is the
fused softmax + topK + normalize pipeline, but the patterns generalize to any
chain of per-row operations that can share data through registers.

**Version**: 2.0.0

## General Fusion Principles

1. **One load, multiple operations**: Load data once into registers, then chain all
   operations (reduction, selection, normalization) without writing intermediates to
   global memory.
2. **Register data sharing**: Pass data between fused stages via `simd<T, N>` registers
   rather than SLM or global memory.
3. **Single store at the end**: Write only the final result to global memory.
4. **Compile-time dimensions**: Template on data dimensions so the compiler can unroll
   and optimize the entire fused pipeline.

> For TopK only (no fusion), see **intel-esimd-topk** (V2 register heap, V3 runtime K).

---

## Example: Fused Softmax + TopK + Normalize

Fuses three operations in a single kernel pass per row:
1. Load N fp16 values, convert to float
2. Softmax: `hmax` then subtract then `exp` then sum then divide
3. Top-K streaming heap (V2 register file, compile-time K)
4. Normalize: `v_i / sum(v_i)` over the top-K values
5. Store normalized fp16 values + int32 indices

**Achievement**: 43.2 GB/s (43% of 100 GB/s peak) for seq_len=32K, N=128, K=8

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
| Initial (chunked exp, reduce<float>) | NaN | --- | reduce<float> returns 0, div-by-zero |
| Fixed (exp on full vector, detail::sum) | **230 us** | **43.2 GB/s** | 43% of 100 GB/s peak |

---

## Complete Fused Kernel Template (Softmax + TopK + Normalize)

```cpp
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

constexpr int INPUT_DIM = 128;  // must be a compile-time constant
constexpr int TOP_K     = 8;    // must be <= 32 for single pack_mask call

sycl::event softmax_topk_normalize(
    sycl::queue&      q,
    const sycl::half* input,    // [seq_len, INPUT_DIM] fp16
    sycl::half*       out_vals, // [seq_len, TOP_K] fp16
    int*              out_idx,  // [seq_len, TOP_K] int32
    int               seq_len)
{
    return q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<class SoftmaxTopKNorm>(
            sycl::range<1>(seq_len),
            [=](sycl::id<1> item_id) SYCL_ESIMD_KERNEL {
                using namespace sycl::ext::intel::esimd;

                const int row = (int)item_id[0];

                // 1. Load
                simd<sycl::half, INPUT_DIM> x_h =
                    block_load<sycl::half, INPUT_DIM>(input + row * INPUT_DIM);

                // 2. Softmax
                simd<float, INPUT_DIM> x_f = convert<float>(x_h);
                float max_v = hmax<float>(x_f);
                x_f -= max_v;
                simd<float, INPUT_DIM> exp_x = exp(x_f);
                float sum_e = sycl::ext::intel::esimd::detail::sum<float, float, INPUT_DIM>(exp_x);
                simd<sycl::half, INPUT_DIM> sm = convert<sycl::half>(exp_x / sum_e);

                // 3. Top-K streaming heap (V2, K <= 32)
                const simd<int, TOP_K> iota(0, 1);
                simd<sycl::half, TOP_K> heap;
                simd<int,        TOP_K> hidx;
                #pragma unroll
                for (int i = 0; i < TOP_K; i++) { heap[i] = sm[i]; hidx[i] = i; }
                #pragma unroll
                for (int i = TOP_K; i < INPUT_DIM; i++) {
                    sycl::half v  = sm[i];
                    sycl::half mn = hmin<sycl::half>(heap);
                    if (v > mn) {
                        int pos = (int)fbl(pack_mask(heap == mn));
                        simd_mask<TOP_K> m = (iota == pos);
                        heap.merge(simd<sycl::half, TOP_K>(v), m);
                        hidx.merge(simd<int,        TOP_K>(i), m);
                    }
                }

                // 4. Normalize top-K
                simd<float, TOP_K> fheap = convert<float>(heap);
                float top_sum = sycl::ext::intel::esimd::detail::sum<float, float, TOP_K>(fheap);
                simd<sycl::half, TOP_K> norm_vals = convert<sycl::half>(fheap / top_sum);

                // 5. Store
                const int ob = row * TOP_K;
                block_store<sycl::half, TOP_K>(out_vals + ob, norm_vals);
                block_store<int,        TOP_K>(out_idx  + ob, hidx);
            });
    });
}
```

---

## Pitfalls

### 1. `reduce<float>(vec, std::plus<float>())` silently returns 0

**Cause**: With `using namespace sycl::ext::intel::esimd` in scope, `reduce<float>(vec,
std::plus<float>())` resolves to C++17 `std::reduce` (iterator-based), not `esimd::reduce`.
It compiles silently and returns 0, causing NaN in softmax (division by zero) and garbage
in normalization.

```cpp
// BAD — silently returns 0
float s = reduce<float>(vec, std::plus<float>());

// GOOD — explicit, correct
float s = sycl::ext::intel::esimd::detail::sum<float, float, N>(vec);
```

### 2. `exp()` producing NaN

**Cause**: Chunking the exp computation, or skipping max subtraction before exp.

**Fix**: Apply `exp(x_f)` directly on the full vector *after* max subtraction:

```cpp
float max_v = hmax<float>(x_f);  // must subtract max first
x_f -= max_v;
simd<float, INPUT_DIM> exp_x = exp(x_f);  // direct on full vector, no chunking
```

### 3. Vexing parse: `simd<T, N> var(T(val));` declared as function

When `T(val)` is a type cast, the compiler may parse `simd<T, N> var(T(val))` as a
function declaration.

```cpp
// BAD — parsed as function declaration
simd<sycl::half, K> norm(sycl::half(ts));

// GOOD
simd<sycl::half, K> norm = simd<sycl::half, K>(sycl::half(ts));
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
| Initial (chunked exp, reduce<float>) | NaN | --- |
| **Fixed (full-vector exp, detail::sum)** | **230 us** | **43.2 GB/s** |

---

## Fusing Quantized KV-Cache (De)compression into Decode Attention

This section covers a different, larger-scale fusion: folding rotation-based
KV-cache decompression (TurboQuant, OSCAR) directly into a decode-stage
attention kernel's reduction, instead of decompressing to a bf16 scratch
buffer and running a separate, unmodified SDP kernel against it.

### The enabling trick: fold the rotation onto the query, not every key

Both TurboQuant (fixed Fast-Walsh-Hadamard rotation, keys only) and OSCAR
(learned, per-layer dense orthogonal rotation matrix, both keys and values)
quantize KV vectors in a **rotated** space. Naively, every stored key would
need its rotation undone before a QK dot product. Because the rotation R is
**orthogonal**, the identity `⟨q, R·k⟩ = ⟨R^T·q, k⟩` lets the kernel instead
rotate the **query once per launch** and dot directly against the
still-rotated, still-quantized stored key — no per-token inverse rotation, no
intermediate bf16 write-back. For the value side, weighted contributions are
accumulated in rotated space across the whole reduction and the (inverse)
rotation is applied **once**, to the final accumulated output, instead of once
per value read. See `cross-arch-hw-optimization-patterns` section 3c for this
trick stated in its fully general form (it applies to any orthogonal
transform, not just these two schemes).

This is the single biggest lever making fusion cheap: it turns an O(seq_k ×
head_dim [× head_dim, for a dense rotation]) per-token unrotate cost into an
O(head_dim [× head_dim]) one-time cost per kernel launch.

### Measure before fusing — check what fraction of the pipeline the transform
actually costs

Don't fuse reflexively. Production measurements found the (de)compression step
is only 3-7% of total unfused-pipeline time at **prefill** (large seq_q, an
existing DPAS-accelerated SDP kernel dominates) but 96-98% at **decode/
speculative-decode-verify** (seq_q=1..a few, no matmul available to amortize
against) — i.e. fusion is worth the implementation cost specifically where the
transform is already most of the time, and is a wasted (or even harmful, see
`sdp-paged-decode-prefill-cascade` section 4) effort where it isn't.

### DRAM-traffic accounting is the concrete "why fuse" number

Quantify per-token bytes moved for the unfused vs fused pipeline before
committing: unfused = read-packed-KV (in a standalone decompress kernel) +
write-bf16-scratch + read-bf16-scratch (in the SDP kernel); fused = read-
packed-KV only, inside the SDP kernel itself. One production case: 2272
bytes/token unfused vs 224 bytes/token fused — a ~10x cut, entirely from
never materializing the bf16 intermediate.

### FWHT-specific vs dense-rotation-specific cost profile

- **TurboQuant (fixed FWHT, O(head_dim·log(head_dim)) per rotation)**: fusion
  is dominated by unpack/dequant cost (3-bit key / 4-bit value nibble
  unpacking), since the rotation itself is cheap.
- **OSCAR (learned dense rotation matrix, O(head_dim²) per rotation)**: fusion
  is dominated by the rotation matmul cost itself, since it's a full
  head_dim×head_dim reduction per vector rather than a butterfly network.

Pick which cost dominates before deciding where further optimization effort
(better unpack vs better matmul tiling) will actually pay off for a given
scheme.

### Correctness constraints specific to fused dequant-in-reduction kernels

- **Outlier-aware quantization needs the rotation even when a reference
  implementation elsewhere skips it.** An FP8-key TurboQuant variant initially
  skipped the FWHT rotation for keys (following an external reference's
  choice to bypass rotation for FP8), reasoning FP8's wider dynamic range
  makes rotation unnecessary — but attention key channels have strong
  per-channel outliers (an observed ~20x other channels), and a single
  per-vector FP8 scale gets dominated by the outlier, crushing the small
  discriminative channels that matter for softmax discrimination. Rotating
  before quantizing spreads that outlier energy across all channels first.
  Measured softmax total-variation error dropped ~4-5x once the rotation was
  added back. **Don't assume a wider-range numeric format makes a
  decorrelating rotation optional — check per-channel outlier structure of
  the specific activation being quantized.**
- **Register-pressure/GRF-spill risk caps which shapes can be fused at all.**
  Combining unpack + rotation + a wide multi-query accumulator in one kernel
  body competes for the same limited register budget; some (query-count,
  head-dim) combinations may need to be excluded from a fused kernel's
  dispatch table for this reason alone (see
  `cross-arch-hw-optimization-patterns` section 1a on dispatch-ladder gaps).
- **SLM budget is shared across independent concerns simultaneously in a
  fused kernel** — a centroid lookup table (for the LUT-based quantizer, see
  `cross-arch-hw-optimization-patterns` section 4.1), any cooperative-dequant
  slice buffers, and reduction-scratchpad buffers (section 4.3) all compete
  for the same fixed per-workgroup SLM cap simultaneously, whereas an unfused
  pipeline's separate kernels could each claim the full budget for their own
  single concern. Budget SLM usage explicitly across all three roles when
  designing a fused kernel, don't assume headroom from an unfused kernel's
  usage transfers directly.
- **Cross-referenced fp32-ordering constraint applies here too** — if the
  fused kernel's output feeds an argmax-sensitive downstream consumer (e.g.
  speculative-decode verify), the query-rotation-then-dot-then-scale
  operation order must exactly replay whatever unfused/reference kernel it
  must stay numerically consistent with; see
  `cross-arch-hw-optimization-patterns` section 3d.
- **Keep only one dequant/rotation math implementation, or keep them
  provably in sync.** A real production incident: a numerically-important fix
  (adaptive per-vector rescaling for a sigma mismatch) was made in the
  standalone decompress kernel but never propagated to a separate, fused
  ESIMD decode kernel that had its own independent copy of the same dequant
  math — the fused hot path kept the bug after the standalone path was
  already fixed. If dequant/rotation math must exist in two kernel bodies
  (standalone and fused), treat them as one logical implementation that
  happens to be duplicated, and update both whenever either changes.

---

## RMSNorm SLM-Reduce Fusion, and Other Elementwise Fusion Patterns

the production `esimd_elementwise.cpp`/`element_wise*.cpp` files contain several
further fusion examples beyond the KV-cache case above.

### Two-pass SLM-reduce RMSNorm, with a deliberate re-read for bit-identity

A production RMSNorm kernel splits each row across `T=8` cooperating threads,
with SLM sized `(T+1)` floats:

- **Pass 1**: each of the `T` threads computes a partial sum-of-squares over
  its slice of the row (optionally fusing a residual-add write-back to DRAM
  in the same pass), stores its partial to its own SLM slot, `barrier()`.
- **Reduction**: thread 0 tree-reduces the `T` partials, computes `rms_inv`,
  and broadcasts it by writing to the extra `(T+1)`-th SLM slot, `barrier()`
  again.
- **Pass 2**: every thread **re-reads its slice from DRAM** (not from
  registers kept live from pass 1) and applies `rms_inv`.

The DRAM re-read in pass 2 looks like a wasted register-reuse opportunity, but
it is a **deliberate correctness choice**: it guarantees the kernel produces
bit-identical output whether it's invoked standalone (unfused) or as part of a
larger fused pipeline where pass 1's register state might otherwise have been
clobbered by other fused work in between. When fusing a two-pass
reduce-then-apply kernel (RMSNorm, LayerNorm, any normalize-by-a-global-
statistic op) into a larger pipeline, prefer re-reading the input in the
second pass over trusting registers to survive across whatever else gets
fused in between, unless you've confirmed the fused body never touches those
registers.

### Fused mega-kernels as a spectrum, not a step function

Beyond the softmax+topK+normalize and KV-decompression+attention examples
above, the production elementwise files fuse: a full MoE expert forward pass (gate
+ up + activation + down projections in one kernel body), RMSNorm + RoPE
together, GDN's alpha/beta gate computations together, and a causal-scale +
softmax-to-bf16 conversion step. There is no single "how much to fuse" answer
across these — each is a case of the same general principle (avoid a DRAM
round-trip between operations that share the same row/token of data),
applied as far as register pressure for that specific operation chain
allows. When evaluating a fusion candidate, use the "measure what fraction of
unfused pipeline time the candidate op costs" check from the KV-cache section
above before committing engineering effort — it applies equally here.
