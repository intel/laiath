# Performance Testing — Sparse SDP Kernels

## Cache-Bust Requirement

Sparse SDP kernels are memory-bound (random-access KV reads). Cache-busting is mandatory.

```cpp
constexpr int N_BUF = 4;
std::vector<sycl::half*> d_K_bufs(N_BUF), d_V_bufs(N_BUF);
for (int i = 0; i < N_BUF; i++) {
    d_K_bufs[i] = sycl::malloc_device<sycl::half>(kv_len * headKv * HD, q);
    d_V_bufs[i] = sycl::malloc_device<sycl::half>(kv_len * headKv * HD, q);
    // rand_init_fp16 ...
}
// Rotate buffers: iter % N_BUF
```

---

## Sparse Decode Perf Calculation

Sparse decode attends to `num_sparse_blocks × sp_blk_size` tokens (not all `kv_len`):

```
Bytes accessed = 2 × num_sparse_blocks × sp_blk_size × headKv × HD × 2 (K+V)
              = 2 × 64 × 32 × 2 × 128 × 2 bytes = 1.05 MB  (typical, per decode call)

At 11.3 µs (measured on Xe2-BMG): 1.05 MB / 11.3e-6 s = ~93 GB/s (but random access → not pure streaming)
```

Note: sparse decode BW appears lower than dense because random kv_block access causes cache misses vs. sequential streaming.

---

## Measured Example (Xe2-BMG, headQ=32, headKv=2, HD=128, num_sparse_blocks=64)

> These are measurements from the development platform (Xe2-BMG, discrete GPU).
> Per-platform hardware numbers (BW, XMX peak, SLM) and expected efficiencies come
> from the resolved `skills/HW/<platform>/SKILL.md` — re-measure before quoting
> speedups on another platform. The *qualitative* claims below (sparse decode time
> is nearly kv_len-independent; dense scales linearly) are architecture-general.

### Decode Sparse vs Dense

| kv_len | Dense (µs) | Sparse (µs) | Speedup |
|--------|-----------|-------------|---------|
| 1K     | ~4.5      | ~11.3       | 0.4×  (sparse overhead > benefit) |
| 4K     | ~11.5     | ~11.3       | ~1×   (breakeven) |
| 8K     | ~20       | ~11.3       | ~1.8× |
| 16K    | ~38       | ~11.3       | ~3.4× |
| 64K    | ~150      | ~11.3       | **~13×** |
| 128K   | ~300      | ~12.6       | **~24×** |

Key insight: sparse decode time is nearly constant (independent of kv_len) because `num_sparse_blocks=64` is fixed. Dense decode time scales linearly with kv_len.

---

### Prefill Sparse vs Dense (8K×8K NC, headQ=32, headKv=2)

| Config | Time (ms) | BW/Roofline |
|--------|-----------|-------------|
| Dense 8K×8K | 10.0 ms | 83–86% |
| Sparse 8K×8K (64 active kv_blocks/q_block) | 4.96 ms | 82.5% |

Speedup proportional to fraction of KV blocks attended.

---

## Mask Convert Perf

MaskConvertFunctor is a preprocessing step; its cost is negligible vs. the SDP kernels:

```
Single-thread WGs, memory-bound by mask_orig reads.
At q_len=8192, kv_len=131072: ~0.3 ms (vs ~10 ms for prefill)
```

---

## Warmup and Iteration Counts

Same as full-dense:
- **Warmup**: 5 minimum, 20 preferred.
- **Iterations**: 100 minimum.
- **N_BUF**: 4 for all SDP kernels (dense and sparse).

```cpp
for (int i = 0; i < 20; i++) run_sparse_decode(/* buf 0 */);
dpcpp_queue.wait();

auto t0 = std::chrono::high_resolution_clock::now();
for (int iter = 0; iter < 100; iter++) {
    run_sparse_decode(/* buf iter%4 */);
    dpcpp_queue.wait();
}
auto t1 = std::chrono::high_resolution_clock::now();
```

---

## sdp_perf_all.cpp Sections for Sparse

| Section | Kernel | Notes |
|---------|--------|-------|
| 1 | mask_convert | Various kv_len, q_len combos |
| 2 | Prefill sparse | headQ=32, headKv=2, HD=128, N_BUF=4 |
| 5 | Decode sparse | headQ=32, headKv=2, N_BUF=4 |
