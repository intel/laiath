---
name: moe-prefill-gguf-grouped
description: >
  Grouped MoE prefill for GGUF mixed-format experts with many experts (256, top-8) on Intel B70
  (ESIMD, XMX): device routing (router, top-k + rank, place), gate_up per format (Q4_K, Q5_K with
  exact scale folding; IQ4_XS with an SLM pair table), down per format (Q5_K, Q6_K) fused with a
  deterministic ticket-ordered combine, 256-GRF occupancy rules, ablations and the attempt log.
  Worked case Qwen4-35B-A3B 4K prefill (m = 2548). Parent: moe-kernels. Trigger for: "GGUF MoE
  prefill", "grouped MoE", "Q4_K MoE XMX", "IQ4_XS MoE", "Q5_K Q6_K down", "MoE combine
  deterministic", "Qwen4 MoE prefill".
---

# GGUF mixed-format grouped MoE prefill (B70, ESIMD)

Evidence grade: **O** (one model, one card, 2026-12) unless marked. Source: LAIATH draft PR #298
(`laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_moe_pf_v1.hpp`, `_pf_v1_lgrf.cpp`,
`esimd_qwen4moe_moe_dn_v2.hpp`, the three routed TUs `esimd_qwen4moe_moe_{kq,iq4,q5k}_prefill.cpp`).

## When to use (and when not)

- Many experts (here 256, top-8, H 2048, expert FF 512), weights in GGUF formats that change per
  layer, prefill m in the thousands, routing must stay on the device.
- **Not** `moe-prefill/` (host routing + per-expert oneDNN): on the Q5_K/Q6_K layers that path was
  ~11k launches and 149 ms per 4K prefill; the grouped kernels replaced it (−143 ms).
- Per-layer formats of this model: gate_up IQ4_XS (layers 0–7), Q4_K (8–31), Q5_K (32–39);
  down Q5_K (layers with Q4_K / IQ4 gate_up), Q6_K (Q5_K layers). The format → kernel mapping is
  here; the pipeline only lists the model's formats.

## Pipeline per layer (one chunk of m tokens)

1. **Router** (f32 logits, XMX) → **top-k** (+ within-chunk rank of each pair) → **place**
   (one pass per pair: `pos = base[e] + prefix[c][e] + rank`; no serial per-expert scan) →
   tiles of ≤ 32 pairs per expert.
2. **x prep**: x as f16 scaled by 2^e per token, plus the per-sub-block sums for the min term;
   also zeroes the down kernel's combine counters (no memset launch).
3. **gate_up** per format → SiLU·up → act rows in sorted order.
4. **down** per format, fused with the combine (deterministic, ascending expert order).

## Results (harness m = 2548, random weights, 10 reps; µs per layer)

| kernel | old | v1 | tuned | own roofline | % |
|---|---|---|---|---|---|
| Q4_K gate_up | 1551 | 1105 | **1022** | 0.55 ms (XMX ≈ memory) | 54 |
| Q5_K gate_up | 1841 | 1272 | **1168** | 0.60 ms (memory) | 51 |
| IQ4_XS gate_up | 2510 | 1696 | **1614** | 0.55 ms | 34 |
| Q5_K down (+ combine 360 → fused) | 1215 | 781 | 1082 fused with combine (was 785 + 360) | 0.63 ms (memory) | 81 (down alone) |
| Q6_K down (+ combine) | 1420 | 868 | 1187 fused (was 870 + 358) | 0.69 ms (memory) | 80 (down alone) |
| router KQ / IQ4 | 87 / 245 | | 60 / 198 | | |
| place | 31.4 | | 7.2 | | |

- rel_l2 vs f64: Q4_K 2.2e-3 → 5e-4, Q5_K layer 3.0e-3 → 1.8e-3, IQ4 3.8e-3 → 1.9e-3. Edge
  m = 1, 5, 77, 4096 OK. Tuned gate_up variants are bitwise equal to v1; routing v2 is
  bit-identical (logits / idx / wgt / list / pos / tiles at m = 1, 77, 2548, 4096).
- e2e (4K, 5 reps): v1 343 → 304 ms; fused down + routing v2 layer sum 273.8 → 269.2 ms.
- In-engine vtune-lite agrees with the harness only in the 256-GRF (LGRF DLL) build; see below.

## Rules

1. **256 GRF must survive the build.** A DLL linked with `-fsycl-link` JIT-compiles at 128 GRF
   on B70 whatever `grf_size<256>` says → spills (gate_up 7.2 ms instead of 1.1 ms, 4K prefill
   696 ms). Put these kernels in a TU / DLL that is AOT-compiled or linked directly and check
   numGRF / spill in the dump (`kernel_toolchain_skills/sycl-esimd-build`). Confirm with in-engine
   per-kernel busy time, not the harness.
2. **Occupancy is the lever at 256 GRF**: 4 threads / EU. SLM > ~64 KB per 16-thread WG → 1 WG
   per core → 1.5× slower. 128 KB SLM per WG max.
3. **Exact scale folding** for Q4_K / Q5_K (f16 denormal nibble × `sc·2^10` = `sc·q·2^-14`,
   d via accumulator rescale, min term as a 3-part bf16 split):
   `../../quantized-gemm-gemv-patterns/references/exact-scale-folding.md`. No exact fold exists
   for IQ4_XS.
4. **Deterministic combine with tickets** (WGs are not dispatched in id order on B70):
   `../../../kernel_basic_skills/deterministic-reduction-and-bit-identity/` §2.
   **Superseded as a default (LAIATH #360):** the fused down + combine whose work-groups spin on
   their predecessors' arrival counters hung the B70 (GuC job timeout, device wedged) in ~80% of
   32K runs with MTP after a long prefill; with it off, 200/200 runs passed. No out-of-bounds write
   was found; the spin assumes every earlier-ticket WG keeps running, which an outside stall (for
   example a page fault served by the driver) breaks. It ships off (`LAIATH_MOE_DN_V2=0`); keep the
   separate combine, or a last-arriver ticket without waits (and see
   [`references/long-prompt-round-2.md`](references/long-prompt-round-2.md) §3: at prefill m that
   was slower too).
5. **Bound check before tuning**: Q4_K gate+up weights are 302 MB per layer = 514 µs at
   587 GB/s; XMX 85.5 GFLOP / 156 TF measured peak = 548 µs. The two bounds coincide, so the
   kernel must overlap the weight stream with compute; 1022 µs ≈ 50–54% either way.
6. Headers included by several TUs: anonymous namespace (internal linkage) or ODR link errors.
7. Clock: PL2 gives 2400–2800 MHz (mostly 2500) under this bench; 200 reps 1135 vs 10 reps
   1052 µs. Record the clock with every A/B (`HW/bmg-b70`).
8. **Guard tail writes or pad the buffer.** A pass that rounds work up to a tile must not write
   the slots of rows >= m into an exact-size scratch: routing v2's rank pass did, and crashed the
   GPU only at the 48 m values (<= 4096) where the scratch is a whole number of 64 KiB pages
   ([`references/long-prompt-round-2.md`](references/long-prompt-round-2.md) §4). Test with
   exact-size buffers plus a tail sentinel.

## Read next

- [`references/q4k-gateup-86pct.md`](references/q4k-gateup-86pct.md) — Q4_K gate_up 52% → **86%** of roofline at m = 16384 (persistent + BT + C7, layout unchanged, bitwise); code of 3 versions in `assets/q4k_gateup_versions/`.

- [`references/long-prompt-round-2.md`](references/long-prompt-round-2.md) — 31K prompt in 4K chunks: g_b7 gate_up in the engine (-5.4% per layer call, accuracy equal), down latency hiding (DN_P, -11% per down, bitwise), last-arriver down + combine at prefill (slower), and the rank-pass tail-write crash.

- [`references/design.md`](references/design.md) — thread mapping and dataflow of each kernel.
- [`references/attempt-log.md`](references/attempt-log.md) — ablations, scaling, every variant
  that did not win, with its base. Read before proposing a new variant.
