---
name: tq-k3v4-decode-b70
description: >
  TurboQuant K3V4 paged MTP decode attention (seq_q=3, GQA 16:2, head_dim 256, 64K context,
  FWHT-rotated 3-bit centroid K + 4-bit affine V) on Intel B70 (Xe2), ESIMD: 69.0 µs = 74.7%
  of the 51.5 µs DRAM roofline (407x the PyTorch reference, ~8.5x the PTL-tuned predecessor
  measured on B70). Use for any packed-KV decode SDP that must consume 3/4-bit KV straight
  into DPAS, for the "dequant into DPAS register layouts, no SLM staging" structure, for split-K
  merge tails, and for the host-overhead measurement trap. Sub-skill of quantized-kv-fused-sdp.
---

# TQ K3V4 paged MTP decode on B70 (ESIMD)

Internal platform notes: see `an internal-only file`.

Shape: B=1, seq_q=3, 16 q heads / 2 KV heads (24 query rows per KV head), D=256, 65536 cached
tokens in 256-token pages via `block_table`; per token per KV head K = 96 B (256 × 3-bit
MSB-first codes, FWHT domain) + `k_scale`, V = 128 B (256 × 4-bit) + `v_scale`, `v_zero`;
3 new bf16 MTP tokens with a causal rule. Traffic 30.2 MB → **51.5 µs** at 587 GB/s.
Reference / data: `workflow/pilot_cases/tq_sdp_decode/` (`baseline_tq_sdp.py`, `gen_pilot_data.py`).

## Result (B70 card 0, 2600 MHz locked, golden ULT: 3 rotating buffer copies, warmup 20 / 800 iters)

| | latency | roofline |
|---|---|---|
| PyTorch reference | 28.08 ms | 0.2% |
| PTL run-6 best (node 26), device time on B70, persistent queue | ~600 µs | ~9% |
| **this kernel (run `tq_sdp_decode_b70_1` node 12)** | **69.0 µs** (phase 0/1/2 = 2.5 / 65.0 / 2.1 µs) | **74.7%** |

max_rel_err 0.0043 (tol 0.01), deterministic (byte-identical across runs).
Reproduce: `assets/reproduce.sh` (generates the buffers if missing, builds with the golden ULT
framework, runs; measured 68.99 µs when added).

## Read in this order

1. This file — the structure in 10 lines and the rules that cost the most.
2. [`references/design.md`](references/design.md) — kernel structure, phase by phase.
3. [`references/attempt-log.md`](references/attempt-log.md) — every node of the run (12 nodes)
   and every knob measured inside them, good and bad, with numbers.
4. [`references/measurement.md`](references/measurement.md) — why the 7 PTL runs never saw
   their real kernel time (host overhead), and how this run's numbers were made DRAM-honest.

## The structure in 10 lines

1. 3 kernels on the caller's in-order queue, no host waits, no host read of `seq_lens`:
   phase 0 FWHT(q) → fp16 `qh`; phase 1 KV walk → fp16 partials; phase 2 merge + MTP tokens.
2. Phase 1: WG per (KV head, chunk of 4 pages); 4 threads = 4 head-dim slices of 64; each
   thread keeps its Q slice for **all 24 rows** resident as DPAS A tiles (never reloaded).
3. **K = DPAS B with lane = token** (transposed 2D load of the packed bytes); 6-bit code pairs →
   64-entry half2 **SLM LUT gather** (VS=1) whose SoA result is the VNNI B row. `k_scale` and
   `attn_scale/D·log2e` go on the score row after DPAS.
4. **V = DPAS B with lane = dim**, nibble → fp16 as `0x6400|n` (= 1024+n); `v_scale` folded into
   A = P·vs, `v_zero` and the −1024 offset folded into one per-row correction.
5. Score partials of the 4 slices summed through SLM with split (arrive/wait) named barriers.
6. Online softmax in exp2; O accumulates **inside the DPAS accumulator**; lazy rescale.
7. Memory: one WG-deduplicated "far" L2 prefetch stream of full head rows 1 tile ahead,
   persistent 2D payloads, page id re-read only at page crossings, pages walked in sorted
   physical order (staggered across chunks).
8. Two interleaved token sub-streams per chunk (own softmax state), folded in SLM at chunk end.
9. Split-K partials stored **fp16, l-normalized, z folded in**; phase 2 = one WG per (head,row)
   that issues all partial loads before any math (6 µs → 2 µs).
10. 128 WGs × 8 threads, 16 KB SLM each → 4 WGs (32 doubleGRF threads) per Xe core.

## Rules that cost the most to learn

- **Measure device time per phase before believing a total.** The PTL predecessor built 4
  `sycl::queue`s and read `seq_lens` back per call: 14.7 ms wall vs 0.66 ms of GPU work on B70.
- **Rank directions by removable time, not phase size**: the 6 µs merge tail (phase 2) gave
  the run's largest late step (+6.5 roofline points) while 4 nodes polished the 68 µs phase 1.
- **The far prefetch stream only pays while the 4 slice threads stay lock-stepped** (WAR
  barrier): every QK-ahead / loosened schedule lost its ~14 µs.
- **Fewer SLM messages beat a bigger LUT**: the 12-bit 4096-entry K LUT only tied the 6-bit
  one after a SIMD32 VS=2 message trick; message count, not bank conflicts, was the cost.
- **Folding phases into one launch lost here** (single merger WG ≈ 32 GB/s vs a 768-item merge
  kernel); fold the merge *data* (fp16, normalized) instead of the merge *launch*.
- **Dynamic page tickets** fail determinism (split-K order varies) and cannot fix a ~7 µs
  stream-end spread at page granularity.

## Assets

| file | what |
|---|---|
| `assets/kernel_slot.cpp` | node-12 kernel (header = per-node design + measured knob tables for nodes 1–12; all knobs `#ifndef`-guarded) |
| `assets/ult_framework.cpp`, `ult_compare.h`, `ult_config.h.in` | the run's golden ULT (buffer dir templated as `@BUF@`) |
| `assets/build.sh`, `run_ult.sh` | frozen golden-ULT build (`build.sh bmg double`) and runner |
| `assets/reproduce.sh` | generate buffers if missing, build, run (`ZE_AFFINITY_MASK`, `KO_ROOT`, `BUF`, `PY`) |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
