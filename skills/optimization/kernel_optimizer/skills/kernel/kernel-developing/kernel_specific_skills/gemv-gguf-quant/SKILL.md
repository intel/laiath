---
name: gemv-gguf-quant
description: "Implement high-performance GGUF quantized GEMV kernels (Q4_K, Q5_K, Q6_K, Q8_0) on Intel Xe2 GPUs using SYCL ESIMD. Covers host qh bit-transpose pre-shuffle to eliminate stride-N scatter, nibble unpacking, per-sub-block scale/min dequantization, monolithic VL-wide FP32 dot product, and the DPAS/XMX multi-row regime (m >= 6) with dequant-to-fp16 staging and Usage-2 tiling. Codebook i-quants (IQ2_XXS) live in sub-skill iq2-xxs/."
---

# GGUF Quantized GEMV on Intel Xe2

> Choosing by weight x activation pair (W4A4 / W8A8 / W8A16 / W4A16 / W4A8) and the compute-precision rule: see [quantized-matmul-wxa-selection](../quantized-matmul-wxa-selection/SKILL.md).

Computes `y[N] = dequant(W_quant[N, K]) @ x[K]` for GGUF quantization formats
Q4_K, Q5_K, Q6_K, and Q8_0. Activations are FP16; accumulation is FP32; output is FP16.

All kernels achieve **>95% of DRAM bandwidth roofline** (550 GB/s on BMG) by using:
1. Pre-computed fp16 scales/mins (no 6-bit scale unpacking on GPU)
2. Pre-shuffled bit buffers (qh) to eliminate strided register scatter
3. Monolithic VL-wide dot product (not per-sub-block)
4. Standard GRF mode (no doubleGRF — occupancy matters more)

> For codebook i-quants (**IQ2_XXS**: grid lookup + sign index + parity), see the sub-skill
> **[`iq2-xxs/`](iq2-xxs/SKILL.md)** — a different regime (lookup-bound, DPAS used even at
> M=1, ESIMD and sycl-tla both at 75–76% M=1 / 68% M=8 / 61% M=16 on B70).
> **MXFP4** (GGUF `block_mxfp4`, gpt-oss) is an OCP MX format and lives in its own category:
> **`gemv-mx-quant/mxfp4/`**.
> For generic W4A16/W8A16/FP16 GEMV and small-M decode, see **esimd-quantized-gemv**.
> For GEMM-scale M, see **esimd-fp16-gemm** and **quantized-gemm-gemv-patterns**.

---

## Buffer Layouts

All formats use **split buffers** pre-processed from GGML super-blocks on the host.
Scales and mins are pre-computed as fp16 (e.g., `d * sc_6bit`, `dmin * mn_6bit`).

| Format | ql [N, K/2] | qh | scales [N, K/GS] | mins [N, K/GS] | GS | Bits | Bytes (4K²) |
|--------|-------------|----|-------------------|----------------|----|------|-------------|
| Q4_K | nibble-packed uint8 | — | fp16 | fp16 | 32 | 4 | 10.5 MB |
| Q5_K | nibble-packed uint8 | [N, K/8] 1-bit packed | fp16 | fp16 | 32 | 5 | 12.6 MB |
| Q6_K | nibble-packed uint8 | [N, K/4] 2-bit packed | fp16 | fp16 | 32 | 6 | 14.7 MB |
| Q8_0 | — (use qs [N, K] uint8) | — | fp16 | fp16 | 32 | 8 | 18.9 MB |

Dequant formula: `weight = scale[k/GS] * uint_val - min[k/GS]`

Where `uint_val` is the reconstructed unsigned integer:
- Q4_K: `ql_nibble` (range 0–15)
- Q5_K: `ql_nibble | (qh_1bit << 4)` (range 0–31)
- Q6_K: `ql_nibble | (qh_2bit << 4)` (range 0–63)
- Q8_0: `qs_byte` (range 0–255)

---

## Performance Results (N=K=4096, BMG 550 GB/s)

| Format | Data | Median | GB/s | % Roofline |
|--------|------|--------|------|------------|
| Q4_K | 10.5 MB | 19.6 us | 537 | 97.7% |
| Q5_K | 12.6 MB | 23.8 us | 529 | 96.2% |
| Q6_K | 14.7 MB | 28.0 us | 525 | 95.5% |
| Q8_0 | 18.9 MB | 33.5 us | 564 | 102.6% |

Compile: `icpx kernel.cpp -o kernel.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"`

**Do NOT use `-doubleGRF`** — standard 128 GRF gives 30%+ better perf via higher occupancy.

---

## DPAS multi-row regime (m >= 6) — when the scalar playbook above stops being the answer

The techniques above are the right answer for single-row or low-M GEMV —
measured 95-103% of DRAM roofline at m <= 5. At m >= 6 (the same activation
tile dotted against many weight rows — the multi-row dispatch that shares one
activation tile across many weight rows), the XVE scalar ALU share grows
linearly with m while the memory bound stays flat, and production switches to
an XMX DPAS formulation that wins another **-25~-30% at m=8** (Q8_0
N2048K2048 measured; Q6_K -30% at m=9, 97% roofline). This is the same
generalized-M rule as SDP: the m rows share one weight tile, so they batch
into one larger-M matmul.

**Formulation (Usage-2 orientation — mirrors the production kernel examples
bundled in `assets/dpas_multirow/`
(`esimd_dpas_ggemv_{q8_0_m,q6_k_m,q4k,q5k}_lgrf.cpp` — the ground-truth
implementations of every tile constant and gate in this section), all
`xmx_ns::dpas<8,8,float,float,bf16,bf16>`):**

```
acc[n*M_TILE + mj] = sum_k act[mj,k] * weight[n,k]
  a_tile = WEIGHT [N_TILE=8  x K_SUB=16] fp16   -- dequantized ONCE per K-block
  b_tile = ACT    [M_TILE=16 x K_SUB=16] fp16   -- gathered VNNI, upcast from bf16
  dpas<8,8,float,float,half,half>(acc, b_tile, a_tile)
M_TILE=16, N_TILE=8, K_SUB=16 (fp16: SD=8 x 2 per call), fp32 accumulation.
```

- **Partition**: one thread owns N_TILE=8 output weight-rows for all
  m <= M_TILE*M_SUBS query rows; `threads = nrows / N_TILE`. `nrows % 8 == 0`
  is a hard dispatch gate.
- **Dequant staging is the whole trick**: per K-block, load the packed bytes
  once (`block_load<int8_t, K_BLK>`, or the Q4_K/Q5_K nibble path with the
  fp16 per-sub-block scales/mins), convert to **fp16** — one fp16 weight tile
  [N_TILE x K_BLK] in registers — then run the DPAS inner loop over K_SUB
  chunks against the shared activation tile. The dequant ALU runs once per
  weight element and fans across all m rows: this is the multi-M amortization
  the scalar `q4k_block_accum_m` achieves with FMA, achieved here with dpas.
  Dequant to fp16, not fp32 — DPAS wants the 16-bit operand; the conversion
  cost is part of the staging the m>=6 gate amortizes.
- **b_tile is a gather, not a 2D block load**: the activation arrives
  transposed relative to the systolic A-operand layout; per (M_TILE=16 rows x
  K_SUB) it is gathered as VNNI-packed uint32 pairs and upcast bf16 -> fp16
  (see `dpas-operand-patterns` Usage 2 + gather-VNNI section).
- **Measured dispatch gates** (production): m >= 6 (at m<=5 the SOA scalar
  kernel is already at DRAM roofline), nrows >= 1024, nrows % 8 == 0, and
  **ncols <= ~4096 (Q8_0) / ~2048 (Q6_K)** — the K-loop bounds the DPAS
  kernel was measured at. ncols beyond the bound needs a K-loop restructure,
  not a threshold bump. Wide M (15 < m <= 32) has a separate M_SUBS=2
  single-launch variant (~-64% vs splitting into two SOA calls).
- **Numerics — NOT bit-identical, by construction**: DPAS reorders
  summation; fp32 accumulation keeps relative deviation ~1e-5..1e-4 vs the
  scalar kernel on bf16 inputs. Production handles the consistency question
  with deployment policy, not by forbidding DPAS: runtime kill switches
  gate the DPAS dispatch (default on for the dense multi-row path; the
  chunked variants are env-gated off by default), and a fused kernel
  refuses to fuse when the reference path uses DPAS, keeping the 2-launch
  path's numerics intact. If a caller requires bit-identical output, that
  is a contract-level decision made up front (the workflow's director
  refuses effectively-bit-identical tolerances on this op class and asks
  upstream to relax or to state the hard requirement explicitly) — not
  something a kernel author discovers mid-search.
- **Reference sources**: the four production kernels bundled in
  `assets/dpas_multirow/` — `esimd_dpas_ggemv_q8_0_m_lgrf.cpp` /
  `esimd_dpas_ggemv_q6_k_m_lgrf.cpp` (dense multi-row, the m>=6 dispatch
  targets) and `esimd_dpas_ggemv_q4k_lgrf.cpp` / `esimd_dpas_ggemv_q5k_lgrf.cpp`
  (chunked variants for the MoE-style per-token-GEMV path, env-gated). The
  m>=6 / nrows>=1024 / nrows%8==0 / ncols-bound dispatch gates and the
  dtype→kernel map (Q8_0, Q4_K, Q5_K, Q6_K) live in the production dispatch
  layer alongside them. Note: the asset sources' exported-symbol names are
  integration-layer specifics — when wiring one into a target pipeline,
  match that pipeline's dispatch-table naming, don't copy the symbols
  verbatim.

### Launch-shape menu for the DPAS multi-row kernel (untried combinations)

The production assets are **doubleGRF/LGRF** formulations
(`*_lgrf.cpp` naming) — the search that produced this skill's measured
numbers ran its DPAS candidates **entirely in std GRF** and never verified
the LGRF recipe; everything below is an explicitly UNTRIED family, to be
weighed by the search, not assumed:

- **LGRF alignment with the production assets** — the Q4_K priority: the
  `*_lgrf.cpp` assets (threads = nrows / N_TILE = 768, M_TILE=16, N_TILE=8,
  K_SUB=16) gather b_tile DIRECTLY from DRAM per k-sub — no SLM staging,
  L1/L2 hits carry it. A std-GRF twin of this exact shape has already
  measured ~66% roofline (~5% off the best accepted), so porting it to
  LGRF — the (N_TILE=8, LGRF) cell of the 2x2 — is the ONE never-measured
  combination; N_TILE=16 lost at both GRF modes (do not re-enter it; a
  failed std-GRF variant does NOT extrapolate to (8, LGRF) either way).

  **(N_TILE=8, LGRF) now measured** at a different shape (M=48/N=14336/K=4096,
  a GEMV-like decode-batch shape): single-launch M_SUBS=3 reuses one
  per-thread dequant across 3 M-sub-accumulators, reaching **32.6% of
  roofline** — the best of a 10-attempt sweep (incl. a verbatim LAIATH
  production-kernel port, which lost badly at every M_SUB tried on this
  box). Still well below the sycl-tla/CUTLASS port's **59.9% roofline** on
  the same shape (`sycl-tla-quantized-gemv`'s queue-fidelity section) — for
  this shape, sycl-tla is the stronger backend, and no further ESIMD
  attempts were made. Full sweep table + LAIATH comparison:
  [`references/dpas-multirow-lgrf-sweep.md`](references/dpas-multirow-lgrf-sweep.md).
- **Input windowing in registers** (per-thread k-segment residency): load a
  WINDOW of K (e.g. 2-4 K_SUB segments) of the shared bf16/fp16 input into
  per-thread registers ONCE, then run those segments' dequant+DPAS for all
  owned weight rows before advancing the window. This trades register
  budget (LGRF makes it feasible) for SLM/L2 re-gather traffic on the
  b_tile path — the direct counterpart of the SLM-staged-input variant,
  but per-thread instead of per-WG.
- **k-split (multi-thread cooperation over K)**: each thread owns a K-slice
  of every weight row it touches, producing partial sums that a second
  pass reduces. Assess it by **per-thread critical-path length**, NOT by
  thread count: the win (if any) comes from halving the serial
  dequant->select->DPAS staging chain per thread, not from "more threads"
  (resident-slot arithmetic alone is not a rejection — see
  `esimd-codegen-hygiene` §0b's occupancy model). The second-pass partial
  reduction is itself a cost (SLM or second kernel) that must be priced.
- **N_TILE x GRF-mode combinations**: N_TILE 8/16 x {std, LGRF} is a 2x2
  now sampled at (8, std), (16, std) and (16, LGRF) — N_TILE=16 lost at
  BOTH GRF modes (2.3x regressions; do not re-enter it). The (8, LGRF)
  cell — the assets' own shape, see the LGRF-alignment item — is the only
  unsampled one.
- **WG size / launch organization**: with no cross-thread communication
  (SLM off) large WGs reduce scheduling events; with SLM staging the WG
  size sets the barrier's blast radius and the shared-publish amortization.
  Neither extreme has been swept.

The Q6_K precedent's "grid-split plus constant-trip-loop" fix (scalar
family) and the Q8_0/Q6_K LGRF launch (DPAS family) are the two production
shapes this menu is trying to converge on; the search should treat every
row above as an open family until measured.

---

## Optimization Stages & Format Kernels (Q4_K / Q5_K / Q6_K / Q8_0)

Full host scale/min pre-compute, `preshuffle_qh5`/`preshuffle_qh6` bit-transpose code, the shared VL=512 monolithic inner-loop template, tuning parameter table, and per-format Q4_K, Q5_K, Q6_K, and Q8_0 kernel snippets live in [`references/optimization-stages-and-variants.md`](references/optimization-stages-and-variants.md).

---

## Pitfalls

### 1. doubleGRF kills performance

Standard 128 GRF mode gives **30%+ better** throughput than doubleGRF (256 GRF)
because occupancy doubles. These kernels use ~60–80 GRF — no spills without doubleGRF.

### 2. Per-sub-block dot is slower than monolithic

A single `sum<float,float,512>(weight_f * act_f)` is faster than 16 separate
`sum<float,float,32>(w32 * a32)` calls. The compiler generates more efficient
reduction trees for the wider operation.

### 3. uint8 weight intermediates generate bad ISA

Keeping weights as `simd<uint8_t, 512>` (to save GRF) and converting per sub-block
is **2x slower** than working in float. The u8 ALU path on Xe2 is less efficient.

### 4. Stride-N scatter cost is super-linear in N

stride-2 (ql nibble interleave): ~0 overhead over pure load
stride-4 (Q6_K without shuffle): moderate overhead
stride-8 (Q5_K without shuffle): **15 us overhead** (39% of kernel time)

The pre-shuffle eliminates all strided scatter. Always pre-shuffle.

### 5. Activation caching inflates apparent bandwidth

The activation vector `x[K]` (8 KB) fits in L3 after the first row. With 32 cache-bust
copies of weights (each ~10–19 MB >> 16 MB L3), the weights are always from DRAM but
activation is from L3. This is why Q8_0 shows >100% of theoretical DRAM bandwidth.

---

## Quick Reference

```cpp
// Compile (BMG, no doubleGRF):
// icpx kernel.cpp -o kernel.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"

// Bandwidth calculation:
double bytes_q4k = (double)N*K/2 + (double)N*(K/GS)*4 + K*2.0 + N*2.0;
double bytes_q5k = bytes_q4k + (double)N*K/8;    // + qh
double bytes_q6k = bytes_q4k + (double)N*K/4;    // + qh (2-bit)
double bytes_q8  = (double)N*K + (double)N*(K/GS)*4 + K*2.0 + N*2.0;
double bw = bytes / (median_us * 1e-6) / 1e9;    // GB/s

// Key parameters:
constexpr int VL = 512, ROWS = 4, GS = 32;

// Pre-shuffle qh on host before GPU upload (same memory, zero cost):
preshuffle_qh5(orig, shuf, K/8);   // Q5_K: per-row, K/8 bytes
preshuffle_qh6(orig, shuf, K/4);   // Q6_K: per-row, K/4 bytes
```

---

## References

- [Optimization Journey](references/optimization-journey.md) — Full 18-version
  history of Q5_K optimization with diagnostic methodology
- [DPAS multi-row (N_TILE=8, LGRF) sweep](references/dpas-multirow-lgrf-sweep.md)
  — 10-attempt ESIMD sweep at M=48/N=14336/K=4096, incl. a verbatim LAIATH
  production-kernel comparison, and why sycl-tla wins this shape
- [Speculative-decode GEMV at m = 1..8 (B70)](references/spec-decode-multirow-b70.md)
  — drafter body on XMX with exact operands (31-44% -> 62-89% of roofline), 256-GRF
  thread cap (40 threads hung the B70), verify projections / LM head with m-flat cost,
  subset draft head (fewer rows, same bytes), one-wave draft top-k
- **intel-esimd-gemv-w4a16** — Per-row scale/zero W4A16 (simpler dequant)
- **intel-esimd-gemv-fp16** — Workgroup decomposition and SLM reduction patterns
- **dpas-operand-patterns** — DPAS register contract, VNNI layouts, and both
  Usage orientations the multi-row DPAS section builds on
- **sycl-esimd-build** — Compilation flags and device targeting
