---
name: sycl-moe-decode-fused
description: >
  Small-M (M=1..8) fused MoE decode in SYCL on Intel B70 (Xe2): routed + shared experts in one grid,
  device-built tile-maps without atomics (rank formula fast path), direct-routes vs compact-map
  dispatch by M, deterministic slot-ordered combine (no atomic scatter-add), reuse of the sycl-tla
  `xe_gemm` mainloop with a tile-map scheduler, extra WGs absorbing small reductions, router GEMV +
  top-k in one launch (last-WG ticket, order-preserving keys, sort8 + xor bitonic merge), and the
  numeric traps (fp32-internal top-k, unfused rounding points). Measured: Qwen3.6-35B-A3B TP2 MoE
  block M1 176.1→57.2 µs, B1 TPOT 9.605→7.665 ms; Gemma4 26B direct routes 10.47→10.35 ms.
  Use when writing or tuning a MoE decode path, router/top-k kernel, or deterministic expert combine.
---

# Fused small-M MoE decode in SYCL (B70)

> Part of the decode-megakernel family; start at [`megakernel-decode`](../megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: fused small-M MoE decode (also used outside the megakernel).

Source: public vllm-xpu-kernels [`moe_shared_fused_decode_xe2.cpp`](https://github.com/vllm-project/vllm-xpu-kernels/blob/fa29c975f7abda9b7c1affe27b7856559c687341/csrc/xpu/grouped_gemm/xe_2/moe_shared_fused_decode_xe2.cpp) and
[`moe_shared_fused_interface.cpp`](https://github.com/vllm-project/vllm-xpu-kernels/blob/fa29c975f7abda9b7c1affe27b7856559c687341/csrc/xpu/grouped_gemm/moe_shared_fused_interface.cpp); `gemma_moe_fused_decode_xe2.cpp`,
`gemma_moe_fused_interface.cpp`, `csrc/moe/moe_router_decode.cpp` and
`csrc/qwen38/{moe_sycl,moe_sycl_block,moe_sycl_prefill,fp8}.*` are copied in [`../sycl-persistent-decode-layer/assets/source/`](../sycl-persistent-decode-layer/assets/source/README.md) (2026-10).
Related: `moe-kernels` (ESIMD), `moe-hybrid-decode-patterns`, `sycl-small-m-gemv`.

## Results

| change | measured |
|---|---|
| shared+routed fused op (6 submits: map, gather, gemm1, act+gate, gemm2, finalize), Qwen3.6-35B-A3B TP2 FP16 | MoE block M1 176.1→57.2 µs, M8 225.9→194.3 µs (incl. host submit, 300-iter mean); B1 TPOT 9.605→7.665 ms (+20.2%), B8 +4.3% |
| Gemma M≤4 direct routes instead of a map | graph on 10.47→10.35 ms, graph off 18.55→17.80 ms |
| MoE top-k over 512 experts, packed key + one reduction/round | 3.93 µs vs 5.43 µs cached-chunk |
| compact INT4 prefill 32×64 tile | TP4 3381→1847 µs, TP8 1732→1103 µs |

## Read in this order

1. This file.
2. [`references/tilemap-and-combine.md`](references/tilemap-and-combine.md) — map construction, shared-in-grid,
   dispatch by M, deterministic combine, tile_m choice, tile-map capacity.
3. [`references/router-topk.md`](references/router-topk.md) — one-launch router GEMV + top-k, key encoding,
   Triton parity, norm+router in-place safety.

## Top rules

1. **Reuse a tuned GEMM mainloop; change only the scheduler** — tile-map direct indexing
   `(expert, row_base, rows)` instead of persistent + atomic scheduling.
2. **Put the shared expert in the same grid** as a dense panel after the routed upper bound; WGs between
   the device-side real tile count and the host upper bound must `return` (treating them as shared tiles
   read out of bounds — a real bug).
3. **Size tile-maps by routed rows R = M·topK, not E** (skewed routing gives one expert several M-tiles).
4. **Build the map with a rank formula when R ≤ 64 and M ≤ tile_m**: `perm_pos = less + before`,
   `tile(e) = #distinct ids < e`, each lane scanning ids in SLM — no serial prefix, no division
   (~100 cycles each; 256 divisions ≈ 12 µs), no repeated global reads (≈40 µs at R=16).
5. **Combine deterministically**: per output column, sum `w * partial[perm_pos]` over top-k slots in fixed
   order in FP32 (skip −1 routes), then add `sigmoid(gate) * shared`; no atomics → bit-stable across ranks
   and replays.
6. **Dispatch by M**: M ≤ 4 direct routes (one WG row per route, no map, read `x[route / K]`), M 5..8
   compact map (pack same-expert tokens so each expert's weights are read once).
7. **Absorb tiny reductions into spare WGs of an existing launch** (act kernel grid = `silu_wgs + tokens`,
   tail WGs compute the shared-gate dot + sigmoid) — removed 2–8 µs from the map kernel, kernel count unchanged.
8. **Top-k must be FP32-internal and reproduce the unfused rounding** (FP16-internal changed near-tie
   expert choice, GSM8K 5/5 → 4/5).
9. **Single-stage tuning can vanish in the full MoE graph** (TP4 M1 UP stage gain not kept).
10. **Cross-token expert union needs measured overlap**: 512 experts/top-10 at M8 gave ~1.5 rows per
    expert and union+DPAS lost on real routing — see
    `../sycl-persistent-decode-multirow-mtp/references/expert-union-screen.md`.
