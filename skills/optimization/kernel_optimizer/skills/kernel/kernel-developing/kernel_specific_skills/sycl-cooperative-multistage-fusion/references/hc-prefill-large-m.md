# mHC (hyper-connection) mix at prefill, large M (Qwen4-35B-A3B, B70, 2026-12)

**These kernels are ESIMD, not SYCL SIMT** (the rest of this skill is SYCL decode fusion); the
fusion decisions carry over, the code style does not. Evidence grade: **O** (one model, one card).
Source: LAIATH draft PR #298, `laiath/crates/laiath-kernels/sycl/esimd_hc_mix.cpp`,
`esimd_qwen4moe_hc_bcde.cpp`, test `tests/gpu_qwen4moe_hc_up_collapse_test.rs` (timing fn).

Shape: 4 residual streams × hidden 2048, HC down to a low-rank 256 projection and back up, per
sub-block (attention / GDN mixer and MoE): 80 HC down + 80 HC up per prefill. Decode forms
(M 1–8): `sycl-small-m-gemv` (HC UP / DOWN) and SKILL.md here (Flash-HC DOWN → UP).

## Kept

| kernel @ m = 2548 (m = 4096) | µs | % roofline (587 GB/s, 155 TF) | was |
|---|---|---|---|
| combine_norm, rms only (COMBINE + inject, writes `rms_inv[m,4]` instead of xn f32; xn bf16 kept) | 436 (700) | 89.7 (89.8) | combine_norm 596 (958) |
| up_collapse, f32 out only | 247 (380) | 75.8 (78.1) | up GEMM + hc_pre 587 (929) |
| up_collapse + RNE bf16 copy of the mixed output (default) | 293 (446) | 70.0 (72.9) | |
| HC down: oneDNN, deterministic split-K 2 + reduce / act | 83 per call | | 178 single-K |

- **up_collapse**: `gate = lo_bf16 · W_upᵀ` on DPAS (W_up rows = A, loᵀ = transposed-u32 2D B),
  the 4-stream collapse in the epilogue, `xn = (R · rms_inv) · gamma` recomputed bit-identically
  instead of re-read. 16 columns × 4 streams × 16 tokens per thread, WG = 8 token tiles × 2 column
  tiles, 128 GRF, 0 spills. Ablation: DPAS only 104 µs vs epilogue only 226 µs → the epilogue bounds it.
- The **bf16 copy** written by up_collapse feeds the next GEMMs' staging (GDN stage 1, shared
  expert gate / up); it removed 110 f32 → bf16 staging calls; output identical on vs off.
- e2e 4K: fused 427 → 389 ms; bf16 copy 364–366 → 360–362 ms. Greedy: 1K / 2K / 4K identical,
  short prompt one near-tie flip (gate accumulation order).
- Split-K down: `kernel_basic_skills/deterministic-reduction-and-bit-identity/` §3.

## Not kept: fused HC down + activation (attempt log, base oneDNN 177 µs + act 3 µs)

- v1: global split-K partials + a reduce / act pass: 192–330 µs (partials traffic + 2nd pass).
- v2: in-WG split K (KG 2 / 4), SLM fixed-order tree, act + packed-bf16 scatter in the epilogue:
  212–384 µs; correct and deterministic; KG = 4 spills. Diagnosis (v2, 320 µs): xn B loads pinned
  to one L1-resident token tile → 122 µs; W_down A loads pinned to 256 columns → 160 µs ⇒ the
  transposed xn loads (16 rows × 32 B at 16 KB pitch) are the main cost.
- v3 (xn = A via natural 2D load, W_downᵀ = transposed-u32 B, 2D stores of lo bf16): best
  `<TOK 16, OCT 64, TTW 4, KG 1>` 163.7 µs (49%) → ≈ 1.3 ms per 4K, below the 3 ms bar → not
  wired (ceiling first: `optimization-strategy` "Estimate the ceiling before building").
- Open levers (estimate first): VNNI-tiled xn written by combine_norm (its write becomes 4 B
  scatters, measure that cost at 90%); pre-packed W_down at load; weight-stationary W slice in SLM
  (`quantized-gemm-gemv-patterns` §2).

## Measurement note

The same oneDNN HC down config is 97 µs standalone with random data, 88 µs in layer 0 and 130 µs
in layers 1–39: data / power dependent, not a config problem. Accept on in-engine per-kernel
time (`kernel_toolchain_skills/esimd-kernel-testing`).
