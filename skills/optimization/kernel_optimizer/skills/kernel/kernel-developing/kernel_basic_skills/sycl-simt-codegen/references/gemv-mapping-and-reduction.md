# Decode GEMV mapping, reduction and elementwise patterns in SYCL SIMT

## 1. One sub-group per output row, lanes along K (rule)

B60, W4A16, N=K=4096 (roofline 444 GB/s): one work-item per row = 99.7 GB/s (16 lanes reading 16
far-apart rows = a 16-way gather); one sub-group per row, each lane a contiguous K/16 slice +
`reduce_over_group` = 348.1 GB/s. ESIMD's "one thread = one row" does **not** translate to SIMT.

## 2. Reduce once per row, after the K loop (rule)

Reducing every k-block (128 `reduce_over_group` per call) → lane-private accumulation and one reduce at
the end: 348.1 → 364.9 GB/s, no new spill.

## 3. Transaction width has a sweet spot, then a cliff (rule)

Fusing 4 dequant groups of 128 elements per outer iteration (≈512 elements per transaction):
376–378 GB/s (85% of roofline, 103% of the ESIMD kernel). Rows-per-thread or groups-per-iteration
8/16: 150–300 GB/s with confirmed spill. `sycl::vec` supports 1/2/3/4/8/16 elements — split wide
loads into fixed chunks and verify message width in the ISA (`inflight-and-load-shape.md` §3).

## 4. Do not reuse the prefill GEMM for M=1 decode (rule; DPAS part from ESIMD, principle general)

A MoE decode path reusing the prefill DPAS kernel ran at 316 GB/s (225 µs/layer) while dense GEMV ran
574–1016 GB/s: 16 B 2D loads used 1/4 of each 64 B line, `dpas<8,1>` used 1/8 of the PEs at M=1, plus a
VNNI shuffle. A K-contiguous wide-load GEMV: 226.7 → 135.1 µs (1.68×), bit-identical.
**Superseded (2026-11-16)**: the old "DPAS/2D reads only help from M≈2–8" is an observation on that
HC/layout baseline (M5 25.4→14.0, M8 31.7→14.2 µs, no gain at M1). It does not override the FP8 mono
M1 DPAS. Distinguish reusing a large prefill tile from a legitimate small-repeat specialization, and
choose by the actual full layer; see
[`../../../kernel_specific_skills/sycl-small-m-gemv/SKILL.md`](../../../kernel_specific_skills/sycl-small-m-gemv/SKILL.md).

## 5. Tile/rows per SG: sweep, never extrapolate (observation)

MoE DOWN Tile8/16/32 with a 512-expert rotating cold set: 25.62/23.49/28.09 µs (Tile16 best). Tile32 under
SG16 wrote only the first 16 columns — a write-back mapping bug; verify outputs before timing. An attention
merge split at 128 columns beat 64/256 by ~0.5 µs/layer.

## 6. Small elementwise kernels at M=1 (observation)

Split the row across WGs along columns (GELU-tanh×up, D=2816, 128-thread WGs): 1.61 µs vs 2.70 µs (old
SYCL) vs 7.66 µs (ESIMD). Fusing Norm→Add→Norm into one kernel was slower (6.31 µs) than three kernels
(4.07 µs) — fusion removes launches, not necessarily time.

## 7. Sub-group shuffle is not automatically cheaper than SLM (observation)

Replacing SLM bitonic exchanges with shuffles in a register sort: 41.7→46.1 µs (32K), 71.9→78.8 µs (128K).
