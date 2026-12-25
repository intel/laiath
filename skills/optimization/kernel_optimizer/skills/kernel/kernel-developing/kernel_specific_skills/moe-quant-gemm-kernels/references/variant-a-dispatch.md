# Variant A — ESIMD GGEMV + per-expert oneDNN

The "classical" MoE dispatch: iterate experts, route each expert's token slice
to the best single-expert kernel for that per-expert M. Two code paths per
expert; a 64-token cutoff decides which.

## Decision rule

```cpp
for (int e = 0; e < NUM_EXPERTS; e++) {
    int nt = expert_ends[e] - (e == 0 ? 0 : expert_ends[e-1]);
    if (nt == 0) continue;               // expert unused this iter
    if (nt <= 64) ggemv_dispatch(e, nt); // ESIMD path
    else          onednn_dispatch(e, nt); // oneDNN per-M cached primitive
}
```

Typical random routing with E=256 topk=8: at M=200 total=1600 tokens the max
per-expert nt ≈ 14, at M=8192 total=65536 nt ≈ 325. So:

| M | GGEMV experts | oneDNN experts |
|---|---|---|
| 200 | all 256 | 0 |
| 2048 | ~256 | 0 |
| 4096 | some | some |
| ≥ 8192 | 0 | all active |

## ESIMD GGEMV inner tile (BMG doubleGRF)

`MS=4, NS=4, N=32, BS=128` (int4_gs128), `BS=32` (GGML). DPAS `<8,8,float,float,fp16,fp16>`.
Register budget ~184/256 GRF.

```cpp
simd<float, ACC_SZ> acc(0.f);                            // MS*NS*128 = 2048
for (int blk = 0; blk < nblocks; blk++) {
    simd<fp16, N> scl = gather<fp16, N>(s_base + blk, scl_byte_off);
    for (int half = 0; half < 2; half++) {               // 2 DPAS steps per group
        // A tile: MS × 256 halfs via lsc_gather (16-lane u32 scatter)
        // W tile: lsc_load_2d<u8, 16, 32, 1>  → 32 rows × 16 bytes
        //   half=0 : LOW nibbles → K-elems [0..15]
        //   half=1 : HIGH nibbles → K-elems [16..31]
        #pragma unroll
        for (int ns = 0; ns < NS; ns++) {
            // build 128-elem fp16 W tile from nibbles, apply per-row scale
            // DPAS into acc.select<128>(ms*NS*128 + ns*128)
        }
    }
}
```

See `moe_common_gguf.h` converter kernels for the equivalent logic when
weights arrive in K-quant formats — those formats dequant to fp16 scratch
before oneDNN ingests them, so GGEMV may or may not be present depending on
implementation choice. Our reference implements GGEMV only for int4 and Q4_0;
K-quants take the oneDNN-only path.

## oneDNN per-M primitive cache

Each distinct per-expert `nt` value JITs a new primitive (unless cached). For
random routing at fixed M, many experts land on the same bucket (Poisson-like
distribution); caching keyed on nt gives ~99% hit rate after warmup.

```cpp
struct OneDNNEntry {
    std::unique_ptr<matmul::primitive_desc> pd;
    std::unique_ptr<matmul> prim;
    memory mem_src, mem_wt, mem_sc, mem_zp, mem_dst;
    std::unordered_map<int, memory> args;
};
std::unordered_map<int, std::unique_ptr<OneDNNEntry>> cache;  // keyed by nt
```

Weight layout per expert: `[2N, K/2]` for int4/Q4_0 (ba), `[N, K]` for fp16
dequant scratch (ba), `[N, K]` for u8/s8 Q6_K/Q8_0. Scale config:

```cpp
attr.set_scales(DNNL_ARG_WEIGHTS, (1<<1)|(1<<0), {GS,1}, memory::data_type::f16);
// For symmetric int4 also:
attr.set_zero_points(DNNL_ARG_WEIGHTS, 0, {}, memory::data_type::u8);  // shared zp=8
```

Critical: zero-point buffer must be `sycl::malloc_shared`, not device-only
(oneDNN dereferences on host during primitive setup for the scalar case).

## Why A is fast at extremes of M

- **Small M**: the per-expert token count is tiny (nt ≤ 20 at M=200), so
  GGEMV is ideal — it's decode-style memory-bound and doesn't need large
  N-tile occupancy. Single-kernel dispatch per (expert, tile) is cheap.
- **Large M** (≥ 16K): per-expert nt ≥ 500, oneDNN's non-grouped matmul hits
  its compute roofline (~50–65 TFLOPS on BMG) and the cached primitive per
  unique nt amortizes JIT cost over the 100-iter loop.

## Why A is slow at mid M (2K-8K)

- Too many tokens for GGEMV (nt > 64) but too few for oneDNN to fill its
  tile efficiently. The GGEMV fallback that covers the crossover is why
  A's Q4_0 curve dips at M=2K-8K.

## CPU-side constraints

- `convert_active_weights()` must be a single launch per tensor (not per
  expert) or launch overhead dominates. See `weight-convert-kernels.md`.
- Host routing buildup (D2H copy of `topk_ids` + per-expert counting sort)
  is 10-15 µs at low M, scales linearly. Not the bottleneck but worth
  watching at very small M.
