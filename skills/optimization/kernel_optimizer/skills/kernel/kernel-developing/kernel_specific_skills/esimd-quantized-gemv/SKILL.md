---
name: esimd-quantized-gemv
description: "Use this skill when writing, optimizing, benchmarking, or debugging GEMV and small-M decode kernels (M=1..32) on Intel Xe2/Xe3 GPUs using SYCL ESIMD (W4A16, W8A16, FP16). Covers SIMD strided-select dequantization, quantized weight layouts and zero-point/scale formulas, K-split SLM reduction, multiple accumulators, shared-weight small-M decode batching, DPAS dispatch gates, and nibble pack-order pitfalls."
---

# ESIMD Quantized GEMV Kernels — W4A16, W8A16 & FP16

> Internal platform notes: see `an internal-only file`.


Cross-platform knowledge for memory-bandwidth-bound quantized and FP16 GEMV (M=1 matrix-vector multiply) on Intel Xe2/Xe3 GPUs (Lunar Lake/LNL, Battlemage/BMG on Xe2; Panther Lake/PTL on Xe3).
Reference files hold detail; this file holds critical rules and workflow.

---

## Quick-Reference Rules (must follow every time)

### Hardware limits
- **Design WG sizes so `num_groups × local_size` saturates the platform's hardware thread count** (measured on BMG: 32 XE × 8 EU × 8 threads = 2048 — see platform-observed evidence).
- **No `doubleGRF` required** for GEMV — kernels are memory-bound, GRF pressure is low.
- **SLM**: budget per XE core is platform-specific (160 KB per core on Xe2/BMG, shared by resident WGs — see `skills/HW/<platform>/SKILL.md`). For GEMV with K-split: `SLM_SIZE = ROWS × K_SPLIT × sizeof(float)`. This is tiny; no pressure.
- **Barriers**: every thread in a WG must execute the same number of `barrier()` calls. Unequal counts cause GPU hang.
- **Block-load alignment**: `block_load<T, N>` requires the pointer to be N×sizeof(T) aligned; `malloc_device` buffers are 4 KB aligned — safe.

### SIMD dequant — the #1 rule (1.98× speedup on BMG)
- **NEVER use scalar loops** to interleave lo/hi nibbles into a SIMD register. This is the single most impactful mistake.
- **ALWAYS use `simd::template select<COUNT, STRIDE>(OFFSET)`** for strided writes:
  ```cpp
  // BAD  — scalar loop, 289 GB/s on BMG
  for (int i = 0; i < 64; i++) {
      weight_f[base + i * 2]     = lo[i];
      weight_f[base + i * 2 + 1] = hi[i];
  }

  // GOOD — SIMD strided select, 571 GB/s on BMG
  weight_f.template select<64, 2>(base + 0) = lo;   // even positions
  weight_f.template select<64, 2>(base + 1) = hi;   // odd positions
  ```
- All nibble extraction must also stay SIMD: use `p & 0x0F` and `(p >> 4) & 0x0F` directly on `simd<uint8_t,64>`.
- Dequant arithmetic (subtract zero-point, multiply scale) must operate on full `simd<float,64>`.

### W4A16 dequantization pattern
- **Weight layout**: `[N, K/2]` uint8 — two uint4 nibbles packed per byte, lo nibble = even k, hi nibble = odd k.
- **Scale layout**: `[N, K/BLOCK_SIZE]` fp16 — one scale per 128-element block (BLOCK_SIZE=128).
- **Formula**: `weight_fp = (uint4_val - 8) × scale`  (symmetric, zero_point=8)
- **Block loop** (unrolled, `NUM_BLOCKS = VL/128`):
  ```cpp
  auto p = weight_packed.template select<64, 1>(blk * 64);  // 64 bytes = 128 nibbles
  simd<float, 64> lo = p & 0x0F;
  simd<float, 64> hi = (p >> 4) & 0x0F;
  lo = (lo - 8.0f) * sc;
  hi = (hi - 8.0f) * sc;
  weight_f.template select<64, 2>(blk * 128 + 0) = lo;
  weight_f.template select<64, 2>(blk * 128 + 1) = hi;
  ```

### FP16 GEMV pattern (non-quantized)

For fp16 weights (no dequant), the same WG decomposition applies with a
plain load-FMA inner loop (merged from `intel-esimd-gemv-fp16`):

- **Launch**: `nd_range<1>(N × GROUP_SIZE, GROUP_SIZE)` — one WG per output
  row, GROUP_SIZE threads share K; `local_id` selects the K-slice.
- **SIMD_W = 128** fp16 (256 B block_loads = max hardware width); inner loop
  `ITERS = (K/GROUP_SIZE)/SIMD_W` fully unrolled — all constants compile-time.
- **Accumulate FP32, store FP16**: per-thread partial via
  `detail::sum<float,float,SIMD_W>` (NOT `reduce<float>`), then SLM
  `[GROUP_SIZE]`-float reduction by thread 0.
- **Pitfall — int32 overflow**: `W + row*IN_DIM + k` overflows int32 beyond
  N≈32K at K=65536; always `W + (size_t)row * IN_DIM + k`.
- Template: `assets/fp16_gemv.cpp` (complete kernel).

### Small-M decode batching (M=2..32)

GEMV (M=1) and GEMM (M≥256) have dedicated homes; the small-M decode batch
(M=2..32 — batched decode, speculative-decode verify) is the middle regime:

- One WG computes ROWS output rows **sharing the same weight loads** — the
  dequant of a weight block is computed ONCE and reused across all M rows
  (vs once per M row at M=1). This is what makes small-M DPAS win over
  scalar SIMD once dequant ALU starts dominating.
- **DPAS is a first-class option in this regime, not a GEMM-only tool**:
  once M crosses the gate below, the small-M batch runs on the matrix
  engine (each WG's DPAS reuses one dequantized tile across its M rows) —
  the M≥4 decode batch is exactly the "m-batched decode DPAS GEMV" case.
- Dispatch gate (production Q8_0, re-sweep per shape): DPAS wins when
  `M >= 4 AND nrows >= 1024 AND ncols <= 2048`; it loses on deep-K
  (K>=4096, DPAS setup not amortized) and narrow-N (N<1024). Full analysis:
  `quantized-gemm-gemv-patterns` §1.
- Below the gate, batch the M rows into SIMD lanes (VL = M×width) instead of
  launching M kernels — amortizes launch/dispatch and keeps dequant SIMD.
- fp16 small-M decode note: production decode-path DPAS GEMV uses **fp16
  operands (not bf16)** for the accuracy/throughput tradeoff; gate on
  argmax-preservation, not per-kernel diff (see `quantized-gemm-gemv-patterns` §1).

### W8A16 dequantization pattern
- **Weight layout**: `[N, K]` int8.
- **Scale layout**: `[N]` fp16 — one scale per row (no blocking needed).
- **Formula**: `weight_fp = int8_val × scale`
- Simple: load `simd<int8_t, VL>`, convert to float, multiply scalar scale. No interleaving needed.
- No K-split required — simple row-parallel dispatch saturates bandwidth (552 GB/s on BMG).

### W4A16 host/GPU pack-order pitfall (correctness trap)

The GPU unpacks `packed[i]` as `unpacked[2i] = packed[i] & 0x0F` (lo nibble
→ even index) and `unpacked[2i+1] = packed[i] >> 4` (hi → odd). The host
MUST pack `packed[i] = weight[2i] | (weight[2i+1] << 4)`. If the host packs
the opposite way, adjacent pairs are swapped on the GPU — the output looks
like quantization noise but is wrong. Template: `assets/w4a16_gemv_esimd.cpp`.

### K-split strategy
- **K-split** threads in a WG share one output row: each computes a slice `[k_start, k_start+K/K_SPLIT)`, stores to SLM, then thread-0-of-slice reduces.
- **Thread layout**: `local_id = row_thread_id × K_SPLIT + k_thread_id`
- **Recommended K_SPLIT**: 2 for W4A16 (best balance on BMG); 1 (none) for W8A16.
- K_SPLIT > 4 adds SLM overhead with diminishing returns. Never exceed 8.
- `local_size = ROWS × K_SPLIT`. `num_groups = ceil(N / ROWS)`.

### SLM reduction
- **`slm_init(SLM_SIZE)` must be the very first statement** in the kernel — before any other code.
- SLM layout: `[ROWS][K_SPLIT]` floats. Offset = `(row_thread_id × K_SPLIT + k_thread_id) × sizeof(float)`.
- Use vectorized SLM load for reduction — never scalar loop:
  ```cpp
  // K_SPLIT == 2
  simd<float, 2> r = slm_block_load<float, 2>(slm_base);
  final_sum = r[0] + r[1];
  // K_SPLIT == 4 or 8
  simd<float, K_SPLIT> r = slm_block_load<float, K_SPLIT>(slm_base);
  final_sum = reduce<float>(r, std::plus<>());
  ```
- Only `k_thread_id == 0` threads write the final output after reduction.

### VL (vector length) tuning
- **VL must be a multiple of 128** (the dequant block size) for W4A16.
- Safe values: 128, 256, 512, 1024. Sweep VL on the target platform; the BMG optimum (VL=1024) and the VL=2048 compiler stack overflow are platform evidence (see below).

### ROWS tuning
- ROWS controls how many output rows one WG computes. Larger ROWS (> 16) with large K reduces EU utilization; smaller ROWS wastes dispatch overhead.
- Target: `ceil(N/ROWS) × local_size` ≈ platform hardware-thread count (BMG: 2048 — see evidence).
- The BMG-measured optimum (ROWS=4 with K_SPLIT=2, local_size=8) is platform evidence, not a universal default.

### Multiple accumulators (latency hiding)
- Use `simd<float, 8> partial_sums = 0.0f` with rotating index (`acc_idx = (acc_idx+1) & 0x7`) across K iterations.
- Final reduce: `float s = reduce<float>(partial_sums, std::plus<>())`.
- This hides FMA latency on memory-bound kernels and is low cost.

### API namespace
- Use `sycl::ext::intel::esimd` for `block_load`, `block_store`, `slm_init`, `slm_block_load`, `slm_block_store`, `barrier`, `reduce`.
- Include: `<sycl/sycl.hpp>` and `<sycl/ext/intel/esimd.hpp>`.
- `using namespace sycl::ext::intel::esimd;` simplifies calls.

### Performance testing
- **Cache-busting is mandatory** — GEMV weight matrix fits easily in L2/L3; without cache-busting you will measure L2 bandwidth (~1400 GB/s on BMG), not DRAM.
- Allocate **32 weight copies** with different seeds; rotate `weight_idx = i % num_copies` each iteration.
- **Warmup**: 5 iterations minimum before timing.
- **Iteration count**: 50–100 timed iterations; take median.
- Use **GPU event profiling** (`command_start`/`command_end`) not wall-clock for per-kernel timing.
- **Bandwidth formula**:
  - W4A16: `bytes = K×2 + N×(K/2) + N×(K/128)×2 + N×2`  (input fp16 + weight uint8 + scale fp16 + output fp16)
  - W8A16: `bytes = K×2 + N×K×1 + N×2 + N×2`  (input fp16 + weight int8 + scale fp16 + output fp16)
- See `references/perf-testing.md` for boilerplate.

### Correctness testing
- Check **NaN count** before computing max_diff.
- Use FP32 CPU reference. Compare with threshold: `abs_diff > 1.0 && rel_error > 2%` = fail.
- FP16 accumulation introduces ~1% relative error — this is expected and acceptable.
- Test at small sizes (N=256, K=512) before benchmarking at N=8192/16384.
- See `references/correctness-testing.md`.

### Compile command
```bash
icpx <src>.cpp -o <out>.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF"
```
(device target follows the resolved platform — ptl for Xe3-PTL contracts, bmg for Xe2-BMG)
- `-O3` is optional but does not significantly change GEMV performance (memory-bound).
- Do **not** use `-fsycl-targets=intel_gpu_bmg_g21`.
- Spill warning (`kernel uses N bytes of scratch space`) indicates GRF pressure — reduce VL if seen.
- Run on Windows: `powershell.exe -Command "& './<out>.exe'"`

---

## Workflow

1. **Choose kernel type**: W4A16 (nibble-packed, needs dequant) or W8A16 (byte-packed, simpler).
2. **Write dequant** following the SIMD select pattern above — never scalar loops.
3. **Set parameters**: start from the platform-evidence optima (on BMG: VL=1024, ROWS=4, K_SPLIT=2 for W4A16; VL=1024, K_SPLIT=1 for W8A16) and sweep on the target.
4. **Compile** — check for spill warnings. Any spill > 0 means potential regression.
5. **Correctness test** at small size (N=256, K=512). Check NaN, check max_diff.
6. **Benchmark** with 32 weight copies (cache-bust), 5 warmup + 50 timed, median timing.
7. **Sweep** VL ∈ {256, 512, 1024} and ROWS ∈ {4, 8, 12, 16} if not at target.
8. **Verify** bandwidth formula accounts for all memory traffic (input + weight + scale + output).

---

## Assets (ready to compile)

```bash
icpx <file>.cpp -o <file>.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device <ptl|bmg> -options -doubleGRF"
powershell.exe -Command "& './<file>.exe'"
```
(device target follows the resolved platform — ptl for Xe3-PTL contracts, bmg for Xe2-BMG)

| Asset | Purpose |
|-------|---------|
| `assets/w4a16_simd_optimized.cpp` | **Production W4A16** — SIMD select dequant, K-split=2, ROWS=4, VL=1024; sweeps multiple configs (571 GB/s on BMG — see evidence) |
| `assets/w8a16_nocache.cpp` | **Production W8A16** — simple row-parallel, VL=1024, 32 weight copies; sweeps VL (552 GB/s on BMG — see evidence) |
| `assets/fp16_gemv.cpp` | **FP16 GEMV template** (merged from `intel-esimd-gemv-fp16`) — GROUP_SIZE-threads-per-row SLM reduction, FP32 accum, SIMD_W=128 |
| `assets/w4a16_gemv_esimd.cpp` | **W4A16 template** (merged from `intel-esimd-gemv-w4a16`) — nibble unpack + dequant + FMA inner loop, SLM reduction |

Expected per-config bandwidth on BMG (N=8192–16384, K=4096–8192) is in the platform-observed evidence section.

---

## Reference files

> Codebook i-quants (IQ2_XXS) with DPAS at M=1/8/16: `gemv-gguf-quant/iq2-xxs/`
> MXFP4 (FP4 E2M1 + E8M0) × BF16 with DPAS at M=1/8/16: `gemv-mx-quant/mxfp4/`
> (its `SKILL.md` lists the ESIMD-specific knobs: 64-wide integer dequant, LATE1, FMALAG).


| File | Contents |
|------|----------|
| `references/hardware-constraints.md` | Thread count, SLM limits, VL limits, memory bandwidth (BMG numbers — see header) |
| `references/kernel-patterns.md` | SIMD dequant patterns, K-split layout, SLM reduction code, multiple-accumulator pattern, bandwidth formula |
| `references/perf-testing.md` | Cache-bust boilerplate, timing harness, random init, bandwidth formula (BMG roofline + expected results — see header) |
| `references/correctness-testing.md` | CPU reference pattern, thresholds, NaN check, corner cases |
| `references/optimization-history.md` | Full journey: scalar loop (289 GB/s) → SIMD select (571 GB/s), every experiment with results (measured on BMG — see header) |
| `references/code-index.md` | Per-file annotations, parameter summary, performance ladder |

---

## Platform-observed evidence (worked example on BMG/Xe2)

The numbers below were measured on one specific platform (BMG/Xe2) as evidence that the patterns above deliver real performance; they are example data, not targets. Per-platform peaks/SLM/L3 come from the resolved skills/HW/<platform>/SKILL.md — re-measure on any other platform.

> **B60-specific caveat**: this section's 520 GB/s roofline and 571 GB/s
> result are NOT this box's numbers — the B60 Linux reference box's measured
> roofline is 444 GB/s (`skills/HW/bmg-b60/SKILL.md`), and at low N (e.g.
> N=4096, not this section's N=8192–16384) naive K-split alone falls well
> short even of that (288 GB/s) until a **rows-per-thread (RPT)** technique
> is added — see `docs/sycl-tla-int4-gemv-b60.md` for the full re-derivation
> (368 GB/s / 83% of 444 GB/s at N=K=4096) and the RPT pattern itself.

### Platform identity (BMG, Xe2)

- 520 GB/s DRAM bandwidth; L2 ~1400 GB/s (much higher — cache-busting is mandatory to measure DRAM).
- 32 XE cores × 8 EUs × 8 threads = **2048 hardware threads**. Design global thread count ≈ 2048 to saturate all EUs.
- BMG L3 ≈ 16 MB per tile (weight matrices up to ~32 MB for N=8192/K=4096 W8A16 exceed it — hence cache-busting).
- GEMV is fully memory-bound (arithmetic intensity ≈ 0.5 FLOP/byte for W8A16, lower for W4).

### Achieved results (N=8192–16384, K=4096–8192)

| Kernel | Config | BW | % roofline |
|--------|--------|-----|------------|
| W4A16 | R=4, VL=1024, K_SPLIT=2 | **571 GB/s** | 110% of 520 GB/s |
| W8A16 | VL=1024, no K-split | **552 GB/s** | 106% of 520 GB/s |

Expected on BMG:
- `w4a16_simd_optimized.exe` → **571 GB/s** (110% of 520 GB/s roofline)
- `w8a16_nocache.exe` → **552 GB/s** (106% of 520 GB/s roofline)

> Why >100% roofline? The input vector (K×2 bytes) is reused across all N rows and stays in L2/L3; each W4 weight byte covers 2 outputs; the bandwidth formula counts "useful bytes" (logical traffic). The numbers are accurate and repeatable with 32+ cache-busting copies.

### The 1.98× SIMD-select speedup ladder (W4A16)

| Phase | Config | BW |
|-------|--------|-----|
| Reference pattern baseline (scalar loop) | R=4 VL=512 K=1 | ~234 GB/s |
| K-split SLM exploration | R=4 VL=1024 K=2 | 273 GB/s |
| Pure row-parallel, VL=1024 | K_SPLIT=1 | 289 GB/s (stuck at ~74% of target) |
| **SIMD select fix** | **R=4 VL=1024 K=2** | **571 GB/s (1.98×)** |

Final sweep after the fix: R=4/VL=1024/K=1 → 558, R=8/VL=1024/K=1 → 552, R=4/VL=1024/K=2 → **571** (best), R=8/VL=1024/K=2 → 565, R=12/VL=1024/K=2 → 560, R=16/VL=1024/K=2 → 549, R=8/VL=1024/K=4 → 547, R=8/VL=512/K=4 → 521, R=8/VL=512/K=8 → 510, 2D R=8/VL=1024/K=2 → 563.

### W8A16 ladder

| VL | BW after cache-bust |
|-----|---------------------|
| 128 | 420 GB/s |
| 256 | 508 GB/s |
| 512 | 530 GB/s |
| **1024** | **552 GB/s** ← best |

Without cache-busting, single weight copy measured ~1200 GB/s (fake — L2 bandwidth).

### Per-platform tuning optima (BMG)

- **VL = 1024** optimal for both W4A16 and W8A16; VL=256 or 512 work but give ~5–10% lower bandwidth. **VL = 2048 causes compiler stack overflow** (JIT register allocation failure) — do not use.
- **ROWS = 4 with K_SPLIT = 2** (local_size = 8) optimal for W4A16, filling all 2048 HW threads.
- doubleGRF flag: no difference (memory-bound, not register-bound). Prefetch with block_prefetch: no improvement (HW prefetcher adequate for sequential access). `-O3`: < 1% difference.

### Reference-implementation comparison (BMG)

| Kernel | Type | BW |
|--------|------|-----|
| `esimd_large_shapes.cpp` | W4A16 ref (scalar loop) | ~301 GB/s |
| `esimd_k_split_slm_v4.cpp` | FP16 GEMV reference | ~287 GB/s |
| **`w4a16_simd_optimized.cpp`** | Our W4A16 | **571 GB/s (1.90×)** |
| **`w8a16_nocache.cpp`** | Our W8A16 | **552 GB/s (1.92×)** |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
