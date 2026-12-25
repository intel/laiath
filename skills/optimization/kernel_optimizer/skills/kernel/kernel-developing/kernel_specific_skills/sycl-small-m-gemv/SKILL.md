---
name: sycl-small-m-gemv
description: >
  Small-M (M=1..8) decode projections written in SYCL on Intel B70 (Xe2) with DPAS reached from
  SYCL (sycl-tla/CuTe `XeSubgroup2DBlockLoad*` + `XE_*x16x16_F32F16F16F32_TT` atoms), FP8 E4M3
  and INT4 weights: transposed 2D block load that lands directly in the DPAS-B (VNNI) layout,
  bit-only E4M3→FP16 decode with the 2^8 folded into the scale, even/odd-K DPAS pairs instead of
  shuffles, NaN-preserving decode, BF16 subnormal renormalization, M padded to 1/2/4/8 as DPAS
  repeat count, K-split selection (including non-power-of-2 KS=31/62/20 reaching 92–95% of
  608 GB/s), interleaved K chunks, norm-prologue overlapped with weight prefetch, and the M1 FMA
  vs M≥2/3 DPAS decision with numbers. Use when writing or tuning an FP8/INT4/FP16 GEMV or
  small-M projection in SYCL, or deciding FMA vs DPAS for decode.
---

# Small-M GEMV / projection in SYCL (FP8, INT4, FP16) on B70

> Choosing by weight x activation pair (W4A4 / W8A8 / W8A16 / W4A16 / W4A8) and the compute-precision rule: see [quantized-matmul-wxa-selection](../quantized-matmul-wxa-selection/SKILL.md).

> Part of the decode-megakernel family; start at [`megakernel-decode`](../megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: small-M projections (also used outside the megakernel).

Source: `csrc/xpu/gemv/xe_2/fp8_gemv.hpp`, `fp8_gemv_xe2.cpp`, `norm_fp8_gemv_xe2.cpp`,
`csrc/qwen38/{fp8,fp8_dense,int4_small_m,hc_down_fused_dpas,hc_up_fused_dpas,hc_dense_sycl}.*`
(copied in [`../sycl-persistent-decode-layer/assets/source/`](../sycl-persistent-decode-layer/assets/source/README.md), 2026-10). Plain-SIMT M=1 rules (bytes in flight, SG-per-row,
one reduction) are in `kernel_basic_skills/sycl-simt-codegen`.

GGUF Q4_K / Q6_K at M = 1 in SIMT (lane mapping with 256 contiguous bytes per message, exact
fp16-denormal / integer nibble conversion, paired rows, memory-only vs ALU-only builds) is in the
[single-card megakernel case](../megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md#gemv-details-q4_k--q6_k-at-m--1-simt).

## Decision: FMA or DPAS?

| case | FMA (SIMT) | DPAS | keep |
|---|---:|---:|---|
| HC DOWN M1 | 14.55 µs | 15.8–16.7 µs (any prefetch depth) | FMA |
| HC UP M5 / M8 | 25.4 / 31.7 µs | 14.0 / 14.2 µs | DPAS |
| HC DOWN M5 / M8 (KS20) | 26.35 / 34.77 µs | 17.28 / 17.76 µs | DPAS |
| HC DOWN M1–2 | faster | — | FMA |
| Qwen4 TP2 HC UP M1 | 24.98 µs | 25.39 µs | FMA |
| Qwen4 dense HC DOWN | M1–2 vector | M3–8 `DenseDownDpasKernel<4\|8,31>` | split |

**Superseded (2026-11-16)**: the old "M=1 stays on FMA" was only the tendency of baselines in
the table such as HC/INT4, not a uniform dispatch rule. FP8 GEMV/mono already has a real
counter-example where M1 DPAS helps. Layout, repeat, K split, dtype, registers, and full-layer
cost together decide the choice. Compare FMA against DPAS that truly matches M; a result
zero-padded to a large repeat does not represent all M1 DPAS.

## Read in this order

1. This file.
2. [`references/dpas-and-2d-block-io.md`](references/dpas-and-2d-block-io.md) — exact atoms,
   coordinates, alignment, M padding, K-split epilogue, KS selection.
3. [`references/fp8-e4m3.md`](references/fp8-e4m3.md) — decode, even/odd DPAS, NaN, BF16, norm fusion.
4. [`references/int4-small-m.md`](references/int4-small-m.md) — VNNI fragment assembly for INT4, numeric caveats.
5. [FP8 mono layout and task balancing](../sycl-persistent-decode-layer/references/fp8-dataflow-and-layout.md) —
   canonical partial, one-time packed weights, and full-layer Graph verification.

## Top rules

1. **B = weights [N,K] row-major** via `XeSubgroup2DBlockLoadTranspose<4,8,16,1>` at `{kb/2, n}`, pitch
   `K*2` bytes; each message = 16 rows × 8 dwords, lane j gets row j's 32 B = DPAS-B register layout.
   2D base must be 64 B aligned (else fall back before submit); width/pitch < 24-bit limits.
2. **Pad M to 1/2/4/8** and pass the real M as the A-load height (hardware zero-fills).
3. **Pick K-split per (M, N, shape)**; non-power-of-2 KS is fine (31/62/20): TP2 FP8 gate_up
   134.0→127.2, down 73.2→65.7, qkv 71.0→65.6 µs cold-graph, 92–95% of 608 GB/s.
4. **Interleave K chunks across split SGs** (SG `ks` takes chunk `ks + i*KS`): ~1 µs faster on 4608×2048
   than contiguous K ranges per SG.
5. **Launch the smaller of two fused projections first** so it does not form the tail.
6. **Overlap the norm prologue with weight prefetch** (issue NPRE=2 weight chunks before RMS stats; 3+
   spills at 128 GRF). At M=1/K=2048 issue activations before the weight prefetch.
7. **Use `syclex::nd_launch`** (no `sycl::event`) on launch-bound decode paths: ~4 µs less host time.
8. **`try_*` returns `nullopt`** (M>1 unsupported, bias, misalignment, non-BMG) → oneDNN/sycl-tla path.
