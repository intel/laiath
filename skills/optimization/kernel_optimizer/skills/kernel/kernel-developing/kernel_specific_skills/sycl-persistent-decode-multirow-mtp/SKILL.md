---
name: sycl-persistent-decode-multirow-mtp
description: >
  Extending a persistent per-layer SYCL decode kernel (built for M=1) to ordinary batch M=2..8 and to
  MTP / speculative decode (verify B×(K+1) ≤ 8 rows, first/serial draft) on Intel B70 TP4 INT4.
  Why the M=1 owner regresses at M>1 (per-row serial top-k, narrow INT4 gathers, one-SG BA, AR
  funnelled through WG0), the fixes (SG-per-row top-k, wide 2D INT4 reads + DPAS, row-parallel BA,
  exact packed-half INT4 decode, M8 multirow DOWN), deliberately splitting each layer into front/tail
  kernels around the existing collective (B8 47.7→32.2 ms), reusing the batch owner as MTP target,
  greedy candidate exchange instead of all-gathering logits, first-draft valid-row MoE pruning, and
  why cross-token expert union does not pay with 512 experts/top-10. Measured: ordinary M1–8 TPOT
  −2.9…−12.0% vs the stock path; MTP K3 B1/B2 5.93→5.26 / 8.51→7.26 ms, K5 B1 5.44→4.90 ms.
  Use when a single-token persistent kernel must serve batch>1 or speculative verify/draft.
---

# Persistent decode kernel beyond M=1: batch M2–8 and MTP (SYCL, B70 TP4)

> Part of the decode-megakernel family; start at [`megakernel-decode`](../megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: batch 2–8 and MTP in the second family.

The TP2 FP8 counterpart (batched 2/4/8 rows, verify, MTP prologue, candidates):
[`../megakernel-decode/references/batched-and-spec-decode.md`](../megakernel-decode/references/batched-and-spec-decode.md).

Starting point: the M=1 design in [`../sycl-persistent-decode-layer/`](../sycl-persistent-decode-layer/SKILL.md)
(one kernel per layer, 32 resident WGs, in-kernel P2P AR; 9.015 ms at B1). Model: hybrid GDN +
sparse-attention (QSA) MoE, 48 layers, H2560, 512 experts top-10, I160, TP4 signed INT4 group128;
HC / shared expert / lm_head stay FP16. Service numbers: fixed real text 8192 in / 512 out, FULL
graph, temperature 0, same install and same sampler options on both sides, source→mono→source legs.

## Results

| scenario | stock path TPOT | mono TPOT | Δ |
|---|---:|---:|---:|
| ordinary B1 / B2 / B4 / B8 (first M>1 version, M1 owner reused) | 9.78 / 14.90 / 20.69 / 32.85 | 9.19 / 15.49 / 25.01 / **47.48** | B1 −6%, B8 **+45%** |
| ordinary B1 / B2 / B4 / B8 (multirow fixes + front/tail split) | 9.686 / 15.112 / 20.779 / 33.046 | 9.203 / 13.427 / 19.295 / 32.190 | −5.0 / −11.2 / −7.1 / −2.6% |
| ordinary M1…M8 final (A/B/A, 384 four-rank bitwise checks) | | 9.105 … 31.668 | −2.92 … −11.96% |
| MTP K3 B1 / K3 B2 / K5 B1 (final) | 5.928 / 8.512 / 5.445 | 5.256 / 7.256 / 4.901 | −11.3 / −14.8 / −10.0% |
| MTP K3 before target reuse (old verify owner) | 5.992 / 8.550 | 6.300 / 10.141 | **slower** +5 / +19% |

Accuracy at each step: GSM8K-100 and a fixed BFCL-10 set equal to the stock path within sample noise.

## Read in this order

1. This file.
2. [`references/multirow-m2-m8.md`](references/multirow-m2-m8.md) — why M1 code regresses at M>1, each
   fix with cold-layer A/B, front/tail split, AR experiments, rejected candidates.
3. [`references/mtp-verify-and-draft.md`](references/mtp-verify-and-draft.md) — verify geometry and state,
   target reuse, first-draft row pruning, roofline denominators for MTP.
4. [`references/candidate-sampling.md`](references/candidate-sampling.md) — per-rank packed top-1 packets,
   greedy verify on device, stop/min_tokens masking.
5. [`references/expert-union-screen.md`](references/expert-union-screen.md) — ten cross-token expert-union
   variants and why real routing makes them lose.

## Top rules

1. **An M=1 owner is not a multirow kernel.** Every `MP==1` specialization (output projection, HC
   prefetch, QSA small stages, AR) silently falls back to row-serial code at M>1. Audit them before
   measuring; the first M>1 version was 45% slower than stock at B8 although it saved all launches.
2. **Parallelize over rows inside the WG, keep each dot's order**: SG-per-row top-k (M8 −72/−77 µs cold
   per GDN/QSA layer), row-parallel BA (−27 µs extra at M8), wide 2D INT4 reads + DPAS (−33/−36 µs).
3. **More kernels can be faster.** For M>1 split each non-PLE layer into front → existing collective →
   tail → existing collective; QSA front 512 thr / 256 GRF, tail 1024 thr / 128 GRF. B8 40.96 → 32.21 ms.
   Do not judge by kernel count; M=1 keeps the whole-layer kernel.
4. **Don't port the M1 AR protocol to M rows.** Tagged two-hop at M2/M4/M8 = 31/68/134 µs (slower);
   wider per-lane payloads gave nothing stable. Reuse the library collective for M>1.
5. **Exact packed-half INT4 decode**: `bit_cast<half2>(0x64006400 | q_lo | q_hi<<16) − 1032`, then a
   half×half multiply by the FP16 scale; bit-identical to `rte(float(q−8)·s)` (32.5 M weights, 0 diff),
   cheaper. B2/B8 −0.12 ms.
6. **MTP verify is not an ordinary B×T batch**: tokens of one request update GDN/PLE/QSA state in order
   with per-request accepted lengths and rollback. Reuse the batch owner only with that contract kept.
   Reusing it as the MTP target turned MTP from 19% slower to 15% faster at B2.
7. **Exchange candidates, not logits**: each rank emits one packed 32-bit key per (row, block); verify,
   accept and draft top-1 run on device. ~1.4% TPOT at K3, plus correct stop/min_tokens handling.
8. **Skip MoE rows nobody reads**: the first draft pass needs every row for QSA/GDN caches but only the
   `last_token_indices` rows downstream. Prune only MoE rows: B2 K3 −0.146 ms.
9. **Cross-token expert union needs real overlap**: with 512 experts top-10, M8 sees ~49–53 unique of 80
   picks (~1.5 rows/expert); union + DPAS wins only on synthetic high-overlap routing.
10. **A per-stage win often does not survive the service**: QSA front v3 (bitwise-correct, faster cold)
    gave B4 +0.12 / B8 −0.04 ms with overlapping ranges → rejected. Owned-buffer AR: B2 +0.10 ms →
    rejected. Shared-expert FP16 DPAS: +8…+33 µs cold → rejected.

## Measurement and delivery rules specific to this work

- Compare source vs mono in the **same service and install** (A/B/A), same sampler switches on both;
  numbers from different services or phases must not be combined.
- TPOT includes waits from interleaved prefill; median ITL is only a steady-state proxy. Throughput
  includes prefill, so it is not 1000/TPOT.
- MTP TPOT depends on acceptance length; always report acceptance with TPOT and don't normalize.
- Every new path is opt-in (default off), with frozen source closure + SO SHA, selected-zebin ISA
  gates, four-rank output SHA and health checks after the performance runs.
