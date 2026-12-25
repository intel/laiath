---
name: intel-esimd-qk-gemm-softmax
description: >
  Expert guidance for implementing high-performance standard attention QK GEMM with
  vectorized online softmax on Intel GPUs using ESIMD and XMX/DPAS hardware. Use this
  skill whenever the user is implementing full-sequence attention (seq > 1 tokens),
  standard multi-head attention prefill, QK GEMM with online softmax fusion, seq-tiled
  XMX matmul, or vectorized exp on simd<half,N> for softmax on Intel GPUs. Also trigger
  for flash attention, two-pass online softmax, ESIMD exp performance, or any QK scoring
  kernel that processes multiple query rows simultaneously. Covers the seq-tiled XMX
  variant: M=8 rows per work-item, DPAS tile, vectorized three-level softmax achieving
  12.08 TFLOPS (3.35x over scalar softmax); output stored via lsc_store_2d M×N tile
  write (+3.4% over M×block_store).
---

# Intel ESIMD Attention — QK GEMM + Vectorized Online Softmax

> Internal platform notes: see `an internal-only file`.


Standard multi-head attention prefill: `softmax(Q × Kᵀ / sqrt(d))` for all sequence positions. Each work-item handles one `(bsz, head, seq_q_group)` and tiles **M=8 consecutive seq_q rows** as the DPAS RC dimension. Online softmax runs in two passes with fully vectorized `exp(simd<half,N>)` accumulators.

**Achievements**:
- Seq-tiled XMX + scalar softmax: 4.76 ms, 3.61 TFLOPS
- **Seq-tiled XMX + vectorized softmax: 1.42 ms, 12.08 TFLOPS** (3.35× speedup)
  Config: bsz=1, NUM_HEADS=32, NUM_KV_HEADS=8, seq_q=1024, kv_blocks=1024, HEAD_DIM=128
- **+ `lsc_store_2d` output: 4.504 ms, 15.258 TFLOPS, 64.3 GB/s** (+3.4% over `block_store` 4.661 ms / 14.742 TFLOPS / 62.1 GB/s)
  Config: bsz=1, NUM_HEADS=32, NUM_KV_HEADS=8, Q_BLOCKS=2048, KV_BLOCKS=2048, HEAD_DIM=128

> For GQA block scoring (prefill) or decode, see **intel-esimd-qk-gemm-gqa**.
> For KV projection (K^T @ V), see **intel-esimd-kv-gemm**.
> For QKV projection (Q @ KV), see **intel-esimd-qkv-gemm**.

---

## Key Design Decisions

### 1. Kernel Range: `(bsz, NUM_HEADS, seq_q/M)`

Each work-item owns exactly one full attention head (no GQA grouping in the kernel). The seq_q dimension is tiled by M=8 (DPAS RC). The KV head is resolved via integer division:

```cpp
constexpr int M  = 8;   // DPAS RC — seq_q rows per work-item
constexpr int K  = 16;  // DPAS K  — HEAD_DIM slice (SD*2 for FP16)
constexpr int N  = 16;  // DPAS N  — kv_blocks cols per tile
constexpr int KS = HEAD_DIM / K;  // = 8 for HEAD_DIM=128

// range<3>(bsz, NUM_HEADS, seq_q/M)
const int b      = (int)idx[0];
const int head   = (int)idx[1];
const int sq_grp = (int)idx[2];

const int kv_head = head * NUM_KV_HEADS / NUM_HEADS;
```

### 2. Q Surface: Natural `[seq_q, HEAD_DIM]` Slab, Hoisted Outside Loop

Q rows are consecutive seq_q positions. Pitch = `HEAD_DIM * sizeof(half)`. Hoist all Q loads **before** the kv_blocks loop — Q is fixed across all iterations.

```cpp
const half* q_head =
    pooled_query_state + ((size_t)b * NUM_HEADS + head) * seq_q * HEAD_DIM;
const uint32_t q_pitch = (uint32_t)(HEAD_DIM * sizeof(half));

config_2d_mem_access<half, K, M, 1> q_payload(
    q_head, q_pitch-1u, (uint32_t)(seq_q-1), q_pitch-1u, 0, 0);

// Hoist Q loads — fixed across all kv_blocks iterations
q_payload.set_y((uint32_t)(sq_grp * M));
simd<half, M * K> q_tiles[KS];
#pragma unroll
for (int kt = 0; kt < KS; kt++) {
    q_payload.set_x((uint32_t)(kt * K));
    q_tiles[kt] = lsc_load_2d<half, K, M, 1, false, false,
                              cache_hint::streaming, cache_hint::uncached>(q_payload);
}
```

`cache_hint::streaming` for Q — each is accessed exactly once per seq_q group.

### 3. K Surface: VNNI Transposed Load

K stored as `[kv_blocks, HEAD_DIM]` fp16, viewed as `uint32_t [kv_blocks, HEAD_DIM/2]`. `Transposed=true` delivers the DPAS B (VNNI) operand directly from hardware.

```cpp
const uint32_t* k_head = reinterpret_cast<const uint32_t*>(
    pooled_key_state + ((size_t)b * NUM_KV_HEADS + kv_head) * kv_blocks * HEAD_DIM);
const uint32_t k_pitch = (uint32_t)(HEAD_DIM * sizeof(half));

config_2d_mem_access<uint32_t, K/2, N, 1> k_payload(
    k_head, k_pitch-1u, (uint32_t)(kv_blocks-1), k_pitch-1u, 0, 0);

// Per N-tile:
k_payload.set_y(bs);
k_payload.set_x((uint32_t)(kt * (K / 2)));
auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1, true, false,
                           cache_hint::cached, cache_hint::cached>(k_payload);
auto k_tile = k_u32.template bit_cast_view<half>().read();  // named var required!
o = xmx::dpas<8, M, half, half, half, half>(o, k_tile, q_tiles[kt]);
```

`cache_hint::cached` for K — reused across all seq_q groups in different work-items.

### 4. Vectorized Online Softmax (Three Levels)

The critical insight: `exp` is the bottleneck. Replace scalar `sycl::exp` calls with `exp(simd<half,N>)` which executes as a **single hardware SIMD instruction**. Three levels work together:

**Accumulators** (for M=8 rows):
```cpp
simd<half,  M> max_f(half(-65504.f));  // FP16: one max per row
simd<float, M> sum_f(0.f);             // FP32: one sum per row (FP16 loses precision at seq>256)
```

**Why `simd<float,M>` sum_f but `simd<half,M>` max_f**:
- `max_f` in FP16: `hmax<half>` returns `half` directly; `exp(max_f - new_max)` operates natively in FP16.
- `sum_f` in FP32: accumulating 1024 terms in FP16 causes precision loss (tested: FP16 sum_f → max_val_err 0.00052→0.00614 and **perf regression 1.42ms→5.26ms** — FP16 exp on M-element vectors is slower than FP32 on this hardware).

**Pass 1** (running max + sum_exp over all kv_blocks):
```cpp
for (int bs = 0; bs < kv_blocks; bs += N) {
    simd<half, M * N> o(0.f);
    k_payload.set_y(bs);
    #pragma unroll
    for (int kt = 0; kt < KS; kt++) {
        k_payload.set_x((uint32_t)(kt * (K / 2)));
        auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1, true, false,
                                   cache_hint::cached, cache_hint::cached>(k_payload);
        auto k_tile = k_u32.template bit_cast_view<half>().read();
        o = xmx::dpas<8, M, half, half, half, half>(o, k_tile, q_tiles[kt]);
    }

    // Level 1: hmax<half> per row → simd<half,M>
    simd<half, M> blk_max;
    #pragma unroll
    for (int m = 0; m < M; m++)
        blk_max[m] = hmax<half>(o.template select<N, 1>(m * N).read());

    simd<half, M> new_max = max(max_f, blk_max);  // one SIMD instruction, all M rows

    // Level 3: exp(simd<half,N>) — ONE hardware instruction for N values per row
    simd<half, M> blk_sum;
    #pragma unroll
    for (int m = 0; m < M; m++)
        blk_sum[m] = sycl::ext::intel::esimd::detail::sum<half, half, N>(
            exp(o.template select<N, 1>(m * N).read() - static_cast<half>(new_max[m])));

    // Level 2: exp(simd<half,M>) rescales all M running sums simultaneously
    sum_f = sum_f * convert<float>(exp(max_f - new_max))
          + convert<float>(blk_sum);
    max_f = new_max;
}
```

**Pass 2** (normalize and store):
```cpp
// Set up output surface once before the loop
const uint32_t sc_pitch = (uint32_t)(kv_blocks * sizeof(half));
config_2d_mem_access<half, N, M, 1> out_payload(
    qk_scores + ((size_t)b * NUM_HEADS + head) * (size_t)seq_q * kv_blocks,
    sc_pitch - 1u, (uint32_t)(seq_q - 1), sc_pitch - 1u,
    0, (uint32_t)(sq_grp * M));

for (int bs = 0; bs < kv_blocks; bs += N) {
    simd<half, M * N> o(0.f);
    k_payload.set_y(bs);
    #pragma unroll
    for (int kt = 0; kt < KS; kt++) {
        k_payload.set_x((uint32_t)(kt * (K / 2)));
        auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1, true, false,
                                   cache_hint::cached, cache_hint::cached>(k_payload);
        auto k_tile = k_u32.template bit_cast_view<half>().read();
        o = xmx::dpas<8, M, half, half, half, half>(o, k_tile, q_tiles[kt]);
    }

    // Build M×N tile row-major, store as one lsc_store_block2d.ugm (+3.4% vs M×block_store)
    simd<half, M * N> out_tile;
    #pragma unroll
    for (int m = 0; m < M; m++)
        out_tile.template select<N, 1>(m * N) =
            exp(o.template select<N, 1>(m * N).read()
                - static_cast<half>(max_f[m]))
            * half(1.f / sum_f[m]);
    out_payload.set_x((uint32_t)bs);
    lsc_store_2d(out_payload, out_tile);
}
```

### 5. Output Store: `lsc_store_2d` Outperforms M × `block_store`

Replacing M=8 individual `block_store<half, N>` calls (one per row) with a single `lsc_store_2d` M×N tile write issues one `lsc_store_block2d.ugm` transaction instead of 8, reducing LSC write queue pressure. Effect is most visible when the kernel is output-bandwidth-bound (large kv_blocks).

**Setup** — once before the pass 2 loop:
```cpp
const uint32_t sc_pitch = (uint32_t)(kv_blocks * sizeof(half));
config_2d_mem_access<half, N, M, 1> out_payload(
    qk_scores + ((size_t)b * NUM_HEADS + head) * (size_t)seq_q * kv_blocks,
    sc_pitch - 1u,
    (uint32_t)(seq_q - 1),
    sc_pitch - 1u,
    0, (uint32_t)(sq_grp * M));
```

**Per N-tile** — inside the pass 2 loop, after DPAS:
```cpp
simd<half, M * N> out_tile;
#pragma unroll
for (int m = 0; m < M; m++)
    out_tile.template select<N, 1>(m * N) =
        exp(o.template select<N, 1>(m * N).read()
            - static_cast<half>(max_f[m]))
        * half(1.f / sum_f[m]);
out_payload.set_x((uint32_t)bs);
lsc_store_2d(out_payload, out_tile);
```

**Measured** (bsz=1, NUM_HEADS=32, NUM_KV_HEADS=8, Q_BLOCKS=2048, KV_BLOCKS=2048, HEAD_DIM=128):

| Store method | Time | TFLOPS | BW |
|---|---|---|---|
| M × `block_store<half,N>` | 4.661 ms | 14.742 | 62.1 GB/s |
| **`lsc_store_2d` M×N tile** | **4.504 ms** | **15.258** | **64.3 GB/s** |

> **Note on explicit `block_store` hints**: `(streaming, write_back)` is 33% slower; `(streaming, uncached)` is 7× slower. `lsc_store_2d` with default `(none, none)` hints is the fastest write path for large outputs.

---

## Full Kernel Skeleton

See [`templates/qk_gemm_softmax.cpp`](templates/qk_gemm_softmax.cpp) for the complete kernel.

---

## Pitfalls

### 1. `lsc_load_2d` Returns Rvalue — Cannot Chain `.bit_cast_view()`

```cpp
// BAD: rvalue, compiler error or UB
auto tile = lsc_load_2d<uint32_t, K/2, N, 1, true, ...>(k_payload)
                .template bit_cast_view<half>().read();

// GOOD: store to named lvalue first
auto k_u32  = lsc_load_2d<uint32_t, K/2, N, 1, true, ...>(k_payload);
auto k_tile = k_u32.template bit_cast_view<half>().read();
```

### 2. Scalar `sycl::exp` on `simd_view` Elements — Ambiguity and Slowness

```cpp
// BAD: ambiguous (simd_view, not scalar)
float e = sycl::exp(max_f[m] - new_max);

// BAD: N separate exp instructions for an N-element vector
for (int i = 0; i < N; i++) out[i] = sycl::half(sycl::exp((float)row[i] - max_v));

// GOOD: extract to named scalar
half mx = (half)max_f[m];
float e = sycl::exp((float)(mx - new_max_scalar));

// BEST: ESIMD exp on the whole simd<half,N> — one hardware instruction (3.35x)
simd<half, N> e_vec = exp(row - static_cast<half>(new_max_scalar));
```

### 3. FP16 `sum_f` Loses Precision for Long Sequences

```cpp
// BAD: FP16 accumulates 1024 exp() values — precision loss + slower on iGPU
simd<half, M> sum_f(0.f);
sum_f = sum_f * exp(max_f - new_max) + blk_sum;  // ~0.006 max_val_err, 5.26 ms

// GOOD: FP32 accumulator — better precision + faster (1.42 ms)
simd<float, M> sum_f(0.f);
sum_f = sum_f * convert<float>(exp(max_f - new_max)) + convert<float>(blk_sum);
```

### 4. Wrong Loop Order — K Loaded Multiple Times per M-Group

```cpp
// BAD: kt → mt → nt reloads K for each m-group
for (int kt = 0; kt < KS; kt++) {
    for (int mt = 0; mt < MS; mt++) {      // K reloaded MS times!
        auto k = lsc_load_2d<...>(k_payload);
        o_tiles[mt] = xmx::dpas<...>(o_tiles[mt], k, q_tiles[mt][kt]);
    }
}

// GOOD: nt → kt → mt — K loaded once, reused for all m-groups
for (int kt = 0; kt < KS; kt++) {
    auto k = lsc_load_2d<...>(k_payload);  // load once
    for (int mt = 0; mt < MS; mt++)
        o_tiles[mt] = xmx::dpas<...>(o_tiles[mt], k, q_tiles[mt][kt]);
}
```

### 5. Not Hoisting Q Loads Outside the N-Block Loop

```cpp
// BAD: reload Q for every N-block tile (kv_blocks/N redundant loads)
for (int bs = 0; bs < kv_blocks; bs += N) {
    for (int kt = 0; kt < KS; kt++)
        q_tiles[kt] = lsc_load_2d<...>(q_payload);  // re-loaded each iteration!
    compute_acc(bs);
}

// GOOD: load Q once before the loop
for (int kt = 0; kt < KS; kt++)
    q_tiles[kt] = lsc_load_2d<...>(q_payload);
for (int bs = 0; bs < kv_blocks; bs += N)
    compute_acc(bs);
```

---

## Quick Reference

```cpp
// Tile sizes
constexpr int M=8, K=16, N=16, KS=HEAD_DIM/K;

// Launch: one WI per (bsz, head, seq_q/M)
range<3>(bsz, NUM_HEADS, seq_q/M)

// kv_head from head index
const int kv_head = head * NUM_KV_HEADS / NUM_HEADS;

// Q: natural [seq_q, HEAD_DIM] surface, pitch=HEAD_DIM*2, streaming hint, hoisted
// K: [kv_blocks, HEAD_DIM/2] uint32 surface, Transposed=true, cached hint

// Pass 1 accumulators
simd<half, M> max_f(half(-65504.f));
simd<float, M> sum_f(0.f);  // FP32 sum — NOT FP16

// Per N-tile (Level 3: exp on simd<half,N>, single hardware instruction)
simd<half,M> blk_max;
for (int m = 0; m < M; m++) blk_max[m] = hmax<half>(o.select<N,1>(m*N).read());
simd<half,M> new_max = max(max_f, blk_max);
simd<half,M> blk_sum;
for (int m = 0; m < M; m++)
    blk_sum[m] = detail::sum<half,half,N>(
        exp(o.select<N,1>(m*N).read() - static_cast<half>(new_max[m])));
sum_f = sum_f * convert<float>(exp(max_f - new_max))  // Level 2: exp(simd<half,M>)
      + convert<float>(blk_sum);
max_f = new_max;

// Pass 2: build M×N tile, lsc_store_2d once per N-tile (+3.4% over M×block_store)
// out_payload: config_2d_mem_access<half,N,M,1> set up once before pass 2 loop
simd<half,M*N> out_tile;
#pragma unroll
for (int m = 0; m < M; m++)
    out_tile.template select<N,1>(m*N) =
        exp(o.template select<N,1>(m*N).read() - static_cast<half>(max_f[m]))
        * half(1.f / sum_f[m]);
out_payload.set_x((uint32_t)bs);
lsc_store_2d(out_payload, out_tile);
```

**Performance** (bsz=1, NUM_HEADS=32, NUM_KV_HEADS=8, seq_q=1024, kv_blocks=1024, HEAD_DIM=128):

| Stage | Time | TFLOPS |
|---|---|---|
| Scalar softmax (`sycl::exp` per element) | 4.76 ms | 3.61 |
| **Vectorized softmax (`exp(simd<half,N>)`)** | **1.42 ms** | **12.08** |

**Output store comparison** (bsz=1, NUM_HEADS=32, NUM_KV_HEADS=8, Q_BLOCKS=2048, KV_BLOCKS=2048, HEAD_DIM=128):

| Store method | Time | TFLOPS | BW |
|---|---|---|---|
| M × `block_store<half,N>` | 4.661 ms | 14.742 | 62.1 GB/s |
| **`lsc_store_2d` M×N tile** | **4.504 ms** | **15.258** | **64.3 GB/s** |

## Cross-References

- **Scoring semantics catalog** - [kernel_specific_skills/SKILL.md](../SKILL.md), Fusion Components group. This kernel implements the softmax row of the catalog. Stateless scorers (ReLU-sum lightning indexer, DSA/QSA family) remove the online-softmax state and unlock top-K-in-epilogue fusion. Read before changing the fusion structure.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
