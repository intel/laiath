---
name: intel-esimd-qk-gemm-gqa
description: >
  Expert guidance for implementing high-performance Grouped Query Attention (GQA) kernels
  on Intel GPUs using ESIMD. Use this skill whenever the user is implementing GQA prefill
  block scoring, GQA decode, causal masking in attention, attention with KV-head sharing,
  XMX/DPAS-based block scoring for prefill, or scalar decode with K-reuse on Intel GPUs.
  Also trigger for attention with KV cache, block-sparse attention scoring, VNNI K layout,
  online softmax with causal mask, or any kernel where multiple query heads share one key
  head (GQA pattern). Covers two variants: (A) XMX/DPAS prefill QK GEMM for GQA block
  scoring (5.6x over scalar, 44 GB/s with causal) and (B) scalar decode QK GEMM with
  K-reuse in registers (1.9x over SLM baseline).
---

# Intel ESIMD Attention — GQA QK GEMM (Prefill + Decode)

> Internal platform notes: see `an internal-only file`.


Two complementary GQA kernels sharing the concept of **multiple Q heads per K head**:

- **Variant A (XMX prefill)**: Each work-item scores all `num_blocks` K blocks for one `(bsz, kv_head, seq_idx)`. XMX tiles M=8 query rows × N=16 K blocks. Used for prefill block scoring or block-sparse attention.
- **Variant B (scalar decode)**: Each thread computes dot products for **one K block × all GQA query heads**. K loaded once into registers, reused for all GQA_SIZE Q vectors. Beats SLM-based K-sharing on Intel iGPU.

**Achievements**:
- Variant A XMX non-causal: 2.74 ms, 30.7 GB/s (5.6x over scalar baseline of 15.3 ms)
- Variant A XMX causal: 1.91 ms, 44.0 GB/s (30% faster than non-causal XMX)
- Variant B scalar decode: 0.041 ms, 28.5 GB/s (1.9x over SLM baseline of 0.053 ms)
- Config: bsz=1, heads=32, kv_heads=2, seq=8192, num_blocks=512, HEAD_DIM=128, GQA_SIZE=16

> For standard (non-GQA) full-sequence attention with online softmax, see **intel-esimd-qk-gemm-softmax**.
> For KV projection (K^T @ V), see **intel-esimd-kv-gemm**.

---

## Variant A — XMX/DPAS Prefill QK GEMM (GQA Block Scoring)

### Overview

Each work-item handles one `(bsz, kv_head, seq_idx)`. It computes scores for all `num_blocks` K blocks, fuses a two-pass online softmax with causal masking, and writes one row of `block_scores`.

**Key parameters** (FP16 DPAS on Intel Arc / Panther Lake):
- DPAS tile: M=8 rows (Q), K=16 cols, N=16 cols (K blocks) per systolic step
- `GQA_SIZE=16, HEAD_DIM=128` → `MS=GQA_SIZE/M=2`, `KS=HEAD_DIM/K=8`, `NS` tiling over `num_blocks`

### Key Design Decisions

#### 1. DPAS Tile Layout

`xmx::dpas<SD=8, RC=8, T=half>` computes `C[M,N] += A[M,K] × B[K,N]` where:
- `M = RC = 8` (query rows per tile = one m-group of GQA heads)
- `K = SD × 2 = 16` (HEAD_DIM slice per systolic step, FP16)
- `N = 16` (num_blocks processed per tile)

For `GQA_SIZE=16`: `MS = GQA_SIZE/M = 2` m-tiles → two `o_tiles` accumulators.
For `HEAD_DIM=128`: `KS = HEAD_DIM/K = 8` k-tiles per block.

#### 2. VNNI K Layout via Transposed 2D Load

View `key_pooled` as `uint32_t [num_blocks, HEAD_DIM/2]` (two FP16 values packed per uint32). `Transposed=true` in `lsc_load_2d` transposes `[N rows × K/2 cols]` → `[K/2 rows × N cols]` in registers — exactly the DPAS B (VNNI) operand. Then `bit_cast_view<half>()` reinterprets for free.

```cpp
// K stored as fp16 [num_blocks, HEAD_DIM]; view as uint32 [num_blocks, HEAD_DIM/2]
config_2d_mem_access<uint32_t, K/2, N, 1> k_payload(
    reinterpret_cast<const uint32_t*>(k_ptr),
    (uint32_t)(HEAD_DIM * sizeof(half)) - 1u,
    (uint32_t)(num_blocks) - 1u,
    (uint32_t)(HEAD_DIM * sizeof(half)) - 1u,
    0, 0);

k_payload.set_y(bs);
k_payload.set_x(kt * (K/2));

auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1,
                           /*Transposed=*/true, /*Transformed=*/false,
                           cache_hint::cached, cache_hint::cached>(k_payload);
// MUST store to named variable — lsc_load_2d returns rvalue, cannot chain .bit_cast_view()
auto k_tile = k_u32.template bit_cast_view<half>().read();
```

#### 3. Loop Order: `nt → kt → mt` (K Reuse Across M-Groups)

Load each K tile once per (N-block, K-slice), then reuse across all `MS` m-groups:

```cpp
auto compute_acc = [&](int bs) [[intel::sycl_explicit_simd]] {
    for (int mt = 0; mt < MS; mt++) o_tiles[mt] = simd<half, M*N>(0.0f);

    k_payload.set_y(bs);
    for (int kt = 0; kt < KS; kt++) {
        k_payload.set_x(kt * (K/2));
        auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1, true, false,
                                   cache_hint::cached, cache_hint::cached>(k_payload);
        auto k_tile = k_u32.template bit_cast_view<half>().read();

        for (int mt = 0; mt < MS; mt++)  // reuse k_tile for all m-groups
            o_tiles[mt] = xmx::dpas<8, 8, half, half, half, half>(
                o_tiles[mt], k_tile, q_tiles[mt][kt]);
    }
};
```

Swapping to `kt → nt → mt` would reload K for every m-group — `MS` times more K traffic.

#### 4. Hoist Q Loads Before the N-Block Loop

Q data is fixed across all N-block iterations:

```cpp
config_2d_mem_access<half, K, M, 1> q_payload(
    q_ptr,
    (uint32_t)(HEAD_DIM * sizeof(half)) - 1u,
    (uint32_t)(GQA_SIZE) - 1u,
    (uint32_t)(HEAD_DIM * sizeof(half)) - 1u,
    0, 0);

simd<half, M*K> q_tiles[MS][KS];
for (int mt = 0; mt < MS; mt++) {
    q_payload.set_y(kv_head_idx * GQA_SIZE + mt * M);
    for (int kt = 0; kt < KS; kt++) {
        q_payload.set_x(seq_idx * HEAD_DIM + kt * K);
        q_tiles[mt][kt] =
            lsc_load_2d<half, K, M, 1, false, false,
                        cache_hint::streaming, cache_hint::uncached>(q_payload)
            * scale;  // pre-multiply 1/sqrt(d) into Q
    }
}
```

`cache_hint::streaming` for Q (accessed once per seq position); `cache_hint::cached` for K (reused across seq positions).

#### 5. Online Softmax with Causal Masking

**Pass 1** (running max + sum_exp, with causal shortcut):

```cpp
simd<half, GQA_SIZE> max_f(-65504.f);
simd<half, GQA_SIZE> sum_f(0.f);

for (int bs = 0; bs < num_blocks; bs += N) {
    if (bs > boundary) continue;  // causal shortcut: skip blocks past boundary

    compute_acc(bs);

    // Apply causal mask within tile
    simd_mask<N> causal_mask = (bs + simd<int, N>(0, 1)) <= boundary;
    for (int mt = 0; mt < MS; mt++)
        for (int m = 0; m < M; m++) {
            auto row = o_tiles[mt].template select<N, 1>(m * N);
            row = merge(row.read(), simd<half, N>(-65504.f), causal_mask);
            // ... standard online softmax update for GQA head (mt*M + m)
        }
}
```

**Pass 2** (recompute, normalize, write — scalar fallback for partial last tile):

```cpp
for (int bs = 0; bs < num_blocks; bs += N) {
    simd<half, N> out(0.f);
    if (bs <= boundary) {
        compute_acc(bs);
        // exp(score - max) / sum, apply causal_mask
    }
    // always store (zeros for masked blocks)
    int actual_n = std::min(N, num_blocks - bs);
    if (actual_n == N)
        block_store<half, N>(scores + off, out, properties{alignment<2>});
    else
        for (int c = 0; c < actual_n; c++) scores[off + c] = out[c];
}
```

#### 6. Unified Causal Masking

Compute `boundary` once before both passes — works for both causal and non-causal:

```cpp
int boundary = causal ? std::min((seq_idx + cache_len) / KERNEL_STRIDE, num_blocks - 1)
                      : num_blocks - 1;
```

When `causal=false`: `boundary = num_blocks-1` → all masks are all-ones → `merge` is no-op.

`merge(a, b, mask)` semantics: returns `a[i]` where `mask[i]=1`, `b[i]` where `mask[i]=0`.
To fill out-of-range lanes with sentinel `-65504`: those lanes need `mask=0` → use `<= boundary`, **not** `> boundary`.

### Variant A Quick Reference

```cpp
// Kernel launch: one work-item per (bsz, kv_head, seq_idx)
q.parallel_for(range<3>(bsz, NUM_KV_HEADS, seq_len), ...)

// Q payload (FP16, untransposed, streaming hint)
config_2d_mem_access<half, K, M, 1> q_payload(q_ptr, wd-1, ht-1, pt-1, 0, 0);

// K payload (uint32, transposed → VNNI, cached hint)
config_2d_mem_access<uint32_t, K/2, N, 1> k_payload(
    reinterpret_cast<const uint32_t*>(k_ptr), wd-1, ht-1, pt-1, 0, 0);

// Causal boundary (unified for causal/non-causal)
int boundary = causal ? (seq_idx + cache_len) / KERNEL_STRIDE : num_blocks - 1;

// Pass 1: skip masked blocks, update running max/sum per GQA head
// Pass 2: recompute, normalize, write (scalar fallback for partial last tile)
```

---

## Variant B — Scalar Decode QK GEMM (GQA, K-Reuse)

### Overview

Decode phase: one new token attends to all cached K blocks. Each thread computes dot products for **one K block × all GQA query heads**, writing `GQA_SIZE` scores per thread via scatter.

### Design: K-Reuse in Registers (vs SLM K-Sharing)

Two decompositions were evaluated:

**Design A — SLM K-sharing**:
- `nd_range` global `(bsz, NUM_HEADS, seq_len × num_blocks/GQA_SIZE)`, local `(1, GQA_SIZE, 1)`
- Workgroup of GQA_SIZE threads cooperatively loads GQA_SIZE K blocks into SLM
- Minimizes K traffic via SLM; requires barrier

**Design B — K-reuse in registers (winner)**:
- `range<3>` global `(bsz, NUM_KV_HEADS, seq_len × num_blocks)`, no SLM, no barriers
- Each thread: load 1 K block into registers → load GQA_SIZE Q vectors → compute GQA_SIZE dot products → scatter scores
- K reused across GQA_SIZE dot products entirely in registers

**Design B won on Intel iGPU**: eliminating SLM + barriers reduced latency more than the extra K traffic. Register-to-register reuse is ~30× faster than SLM round-trips.

### Optimization Journey

(bsz=1, NUM_KV_HEADS=2, GQA_SIZE=16, seq_len=8192, num_blocks=512, HEAD_DIM=128)

| Optimization | Time | BW | Delta |
|---|---|---|---|
| Design B baseline (fp32 compute) | 0.099 ms | 12.0 GB/s | — |
| Switch to fp16 compute + accumulate | 0.075 ms | 15.8 GB/s | **+32%** |
| Pre-multiply scale into K; scatter output | 0.068 ms | 17.2 GB/s | +10% |
| Hoist scatter offset computation | 0.067 ms | 17.6 GB/s | +3% |
| **Separate load loop and compute loop** | **0.052 ms** | **22.7 GB/s** | **+29%** |
| Query `ts` from device (see base Hardware Characteristics) | 0.046 ms | 25.8 GB/s | +12% |
| Remove redundant `std::min` in boundary check | 0.041 ms | 28.5 GB/s | +13% |

**vs. SLM baseline (Design A)**: 0.053 ms → 0.041 ms, **1.9x speedup**

### Key Micro-Optimizations

#### 1. FP16 Compute and Accumulate (+32%)

```cpp
// BAD: fp32 intermediate
simd<float, HEAD_DIM> k_f = convert<float>(k_fp16);
simd<float, HEAD_DIM> q_f = convert<float>(q_fp16);
scores[i] = sycl::ext::intel::esimd::detail::sum<float, float, HEAD_DIM>(q_f * k_f);

// GOOD: fp16 multiply + accumulate (2× throughput on this hardware)
simd<sycl::half, HEAD_DIM> k_scaled =
    block_load<sycl::half, HEAD_DIM>(key + k_base * HEAD_DIM) * sycl::half(scale_val);
scores[i] = sycl::ext::intel::esimd::detail::sum<sycl::half, sycl::half, HEAD_DIM>(
    q_fp16 * k_scaled);
```

#### 2. Separate Load Loop and Compute Loop (+29%, largest single gain)

Issue all `block_load`s before any `detail::sum` to let the compiler hide memory latency:

```cpp
// BAD: interleaved load and compute
for (int i = 0; i < GQA_SIZE; i++) {
    simd<sycl::half, HEAD_DIM> q =
        block_load<sycl::half, HEAD_DIM>(query + q_off + i * HEAD_DIM);
    scores[i] = sycl::ext::intel::esimd::detail::sum<sycl::half, sycl::half, HEAD_DIM>(
        q * k_scaled);
}

// GOOD: load all Q first, then compute all scores
simd<sycl::half, HEAD_DIM> q_vecs[GQA_SIZE];
for (int i = 0; i < GQA_SIZE; i++)
    q_vecs[i] = block_load<sycl::half, HEAD_DIM>(query + q_off + i * HEAD_DIM);
for (int i = 0; i < GQA_SIZE; i++)
    scores[i] = sycl::ext::intel::esimd::detail::sum<sycl::half, sycl::half, HEAD_DIM>(
        q_vecs[i] * k_scaled);
```

All HEAD_DIM-element loads issued back-to-back → hardware pipelines them.

#### 3. Vectorized Scatter Output (+10%)

```cpp
// BAD: GQA_SIZE scalar stores
for (int i = 0; i < GQA_SIZE; i++)
    block_scores[base_hs_i * num_blocks + blk_idx] = scores[i];

// GOOD: one scatter (GQA_SIZE heads are stride seq_len*num_blocks apart)
simd<sycl::half, GQA_SIZE> scores_out;
for (int i = 0; i < GQA_SIZE; i++) scores_out[i] = scores[i];

const simd<uint32_t, GQA_SIZE> out_offsets(
    0, (uint32_t)(seq_len * num_blocks * sizeof(sycl::half)));
scatter<sycl::half, GQA_SIZE>(
    block_scores + base_hs * num_blocks + blk_idx,
    out_offsets, scores_out);
```

#### 4. Simplified Causal Boundary Check (+13%)

When `blk_idx` is already loop-bounded to `[0, num_blocks)`, the `std::min` clamp is redundant:

```cpp
// AFTER: one fewer comparison per thread (blk_idx < num_blocks guaranteed by loop)
const int boundary = causal
    ? (cache_len + seq_idx) / KERNEL_STRIDE
    : num_blocks - 1;
```

### Full Kernel (Variant B)

See [`templates/qk_gemm_decode.cpp`](templates/qk_gemm_decode.cpp) for the complete kernel.

### Variant B Quick Reference

```cpp
// Thread count from device
const int ts = (int)q.get_device()
    .get_info<sycl::info::device::max_compute_units>() * 8;

// Load K + pre-scale
simd<half, HEAD_DIM> k_scaled =
    block_load<half, HEAD_DIM>(key + k_base * HEAD_DIM) * half(scale);

// Separate load/compute loops
simd<half, HEAD_DIM> q_vecs[GQA_SIZE];
for (int i = 0; i < GQA_SIZE; i++)
    q_vecs[i] = block_load<half, HEAD_DIM>(query + q_base + i * HEAD_DIM);
simd<half, GQA_SIZE> scores_out;
for (int i = 0; i < GQA_SIZE; i++)
    scores_out[i] = detail::sum<half, half, HEAD_DIM>(q_vecs[i] * k_scaled);

// Scatter GQA_SIZE scores
const simd<uint32_t, GQA_SIZE> out_offsets(
    0u, (uint32_t)(seq_len * num_blocks * sizeof(half)));
scatter<half, GQA_SIZE>(
    block_scores + base_hs * num_blocks + blk_idx, out_offsets, scores_out);

// Simplified causal boundary (no std::min needed)
int boundary = causal ? (cache_len + seq_idx) / KERNEL_STRIDE : num_blocks - 1;
```

---

## Pitfalls

### 1. `merge` Mask Direction (Most Common Causal Bug)

```cpp
// BAD: mask=1 for lanes to fill with sentinel → merge keeps them, fills valid ones
simd_mask<N> masked = (bs + simd<int,N>(0,1)) > boundary;
tile = merge(tile, simd<half,N>(-65504.f), masked);  // WRONG!

// GOOD: mask=0 for lanes to fill with sentinel
simd_mask<N> keep = (bs + simd<int,N>(0,1)) <= boundary;
tile = merge(tile, simd<half,N>(-65504.f), keep);    // CORRECT
```

**Symptom**: Non-causal scores leak into causal outputs (softmax sees finite values past boundary).

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. The scoring function's semantics (softmax vs stateless ReLU-sum, cosine, ...) decide what the scoring kernel can fuse into its epilogue. Read before extending the scoring path of any sparse-attention-style pipeline.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
