---
name: sycl-tla-kv-gemm
description: KV GEMM O[h] = K[h]^T V[h] (head_dim 128, long kv_len) on sub-group DPAS with sycl-tla Xe atoms in plain SYCL, split-K over tokens with an fp32 partial reduce. The SYCL / sycl-tla counterpart of intel-esimd-kv-gemm. Use for linear-attention / KV-state aggregation K^T V when kv_len is large.
---

# sycl-tla KV GEMM (K^T V) on DPAS

ESIMD counterpart: [`intel-esimd-kv-gemm`](../intel-esimd-kv-gemm/SKILL.md) (cooperative SLM K+V cache template, no DPAS).
Shared technique: [`kernel_toolchain_skills/sycl-tla-build`](../../kernel_toolchain_skills/sycl-tla-build/SKILL.md),
"Xe atoms in plain SYCL kernels".

Internal platform notes: `an internal-only file` ("kv-gemm (K^T V) on DPAS").

## Kernel (`assets/kv_gemm_tla_bench.cpp`)

- **A = K^T tile [8 d][16 tokens]** from a transposed d32 2D load of 16 tokens x 8 dwords (`XE_2D_U32x16x8_LD_T`):
  lane = token and 16 d per lane = two A tiles (d 0..7 / 8..15), no shuffle.
- **B = V tile [16 tokens][16 d]** VNNI (`XE_2D_U16x16x32_LD_V`, two tiles per message).
- WG = 8 sub-groups per (head, token range T); sub-group (rq, cq) owns O rows rq*32..+32 and cols cq*64..+64
  (4 x 4 DPAS tiles, 128 GRF of fp32 accumulators).
- Loads run 2 steps (16 tokens each) ahead in a **4-slot ring**: the inner loop is 8 steps per outer iteration and
  the ring size must divide it (a 3-slot ring drifts out of phase after the first iteration: wrong output).
- Split-K: fp32 partials [split][head][HD*HD] + a reduce kernel (fp16 out); T = clamp(kv_len / 2, 2048, 8192) was the
  measured best (one split writes O directly).
- fp32 accumulation (the ESIMD template's two-level fp16 accumulation is not needed on DPAS).

## Build / run

Same flags as `sycl-tla-qk-gemm-gqa`; `-DKO_T=<tokens>` fixes the split size (0 = heuristic).

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
