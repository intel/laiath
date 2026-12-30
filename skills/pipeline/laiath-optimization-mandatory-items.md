# Mandatory optimization items (prefill, decode, speculative decode) and how they enter a perf round

Read by `kernel-perf-optimization` (Step 0b) and by main at the start of every perf-followup round, decode
**and** prefill. It lists optimizations that every LAIATH model path is checked for, distilled from the Qwen4-35B-A3B
work on Arc Pro B70 (#298 / #315 prefill 1155 -> 265 ms, #360, #382, #363 and the 2026-12-22/23 DFlash2 rounds).
The items are written for **any model**: Qwen4 (and MiniCPM5) numbers are worked examples, marked as such.
Kernel design stays in kernel_optimizer (KO); an item names the KO skill, never the kernel internals.

## 1. What "mandatory" means

A mandatory item is **a pattern to recognize plus a ladder of responses**, not "reuse only". The response can be a
route to an existing kernel or fusion (G0-G1), an adaptation or a kernel written from a KO skill (G2-G3), a KO run or a
new structure (G4-G7), or host / pipeline work (the non-kernel class). The gap decides the level:

| field | meaning |
|---|---|
| Symptom | how to spot it in the code or the profile (launch counts, kernel names, host gaps, stall class) |
| Gap check | how to size it quickly: measured time vs own roofline, vs the best known path in LAIATH or KO, or an e2e A/B of forced settings |
| Remedy ladder | reuse existing kernel / fusion (G0-G1) -> tune / adapt (G2-G3) -> new kernel or structural fusion (G4+); or non-kernel |
| Pick by gap | small gap or an existing path: low G; large gap with no reusable path: G4+ |
| Evidence | measured gain from history, with box and condition, and the source PR / KO reference |
| Where | public code paths (LAIATH repo) and switches |
| Traps | what broke or misled before |

Example (prefill): a prefill implemented as a decode-style loop (per-token or per-row GEMV, per-expert launches) is
an obvious mandatory item (PF-1): route it to the existing dequant + oneDNN GEMM or grouped kernel first (G0), and
only write a new batched kernel (G4+) when the format has none.

## 2. Order and G-level choice (binding)

1. **Mandatory items may start first, without waiting for a profile.** The symptom check (code reading, launch count,
   a forced-setting A/B) is enough to open the item; its G comes from the gap check.
2. **Otherwise mandatory items and the profile decide together**: rank all candidates (open mandatory items +
   profiled hotspots) by remaining e2e ms (`laiath-new-arch-prefill-playbook.md` §4); take the G level from the gap
   (`laiath-kernel-reuse-levels.md` §2, KO entry rule).
3. **First round = full mandatory scan.** Round 1 checks **every** item in the index below and records one decision per
   item in the item ledger: a G level, `non-kernel` (host / pipeline, cost 0.5), or `n/a` with a reason. The budget
   (cost model, `laiath-kernel-reuse-levels.md` §6) limits only what round 1 implements; the scan covers all items.
4. **Every item carries a G** in the ledger, including items found later that are not on this list.
5. **G is monotonic per item.** An item already done at some G that still has headroom in a later round is escalated
   to a higher G; repeating it at the same or a lower G is not allowed (this is the reuse-levels rule "one G3 per op",
   applied to every level and every item; the one exception is an item a bisect-revert cleared,
   `laiath-kernel-reuse-levels.md` §3).
6. **Combined items** (one change spanning several items or ops, e.g. a fusion of glue + GEMM epilogue + combine) take
   the highest G among their parts, for the cost and for the ledger.

The ledger, the per-round plan table (optimization batch) and the cost model are defined in `laiath-kernel-reuse-levels.md` §3 and §6.

## 3. Index (detail per item in `references/mandatory-items-<phase>.md`)

Items are **general patterns**, organised by phase and op class; the scope tag says where each holds: [G] any model,
[F] model families that have that op (MoE, linear attention / recurrent mixers, token-sparse attention,
hyper-connections, per-layer embeddings), [HW] numbers or rules specific to B70 / Xe2. Format notes are per item
(K-quants Q4_K / Q5_K / Q6_K, Q8_0, codebook IQ4_XS ...). Typical G = the level the item took when a reusable path
existed; the gap check can move it up. Worked examples: Qwen4-35B-A3B (GGUF Q4_K_M mix, MoE + GDN + QSA + mHC + PLE)
on B70 unless named; MiniCPM5-2B (dense) where marked.

| id | phase | op class | scope | recognize | typical G | worked-example gain |
|---|---|---|---|---|---|---|
| PF-1 | prefill | any | G | decode-style loops: launches scale with m, host bucketing | G0-G1 (G4+ if no batched kernel) | host-bucketed MoE -> grouped -143 ms (4K) |
| PF-2 | prefill | dense GEMM | G | dense GEMM not via dequant + library bf16 GEMM | G0-G1 | Q8_0 721 -> 640 ms (4K) |
| PF-3 | prefill | attention | G / F (sparse) | decode-shaped attention; masked dense attention under a sparse selection | G0-G1; sparse G3; core G5 | FA core 890 -> 721 ms (4K); sparse -13.5% (31K); MiniCPM5 SDP +9.9% e2e |
| PF-4 | prefill | sparse-attention selector | F | XVE issue-bound selector score | G3 | 336 -> ~46 ms per prefill (31K) |
| PF-5 | prefill | linear attention / recurrent | F | per-token recurrence, host state init, per-request arena | G0-G1 | chunked GDN 605 -> 474 ms (4K) |
| PF-6 | prefill | MoE | F, HW | host-routed MoE, 128-GRF kernels, gate_up / down below own roofline | G0-G2; down G3 / G5 | grouped 1033 -> 890 ms (4K); g_b7 -25..-30 ms (31K, 59), DN_P -16 ms (31K, local) |
| PF-7 | prefill | norm / residual / mHC glue | G / F | standalone glue and staging casts, glue < 80% BW | G1-G3 | fused HC 409 -> 372 ms (4K); -64 ms (31K, local) |
| PF-8 | prefill | structure / host | G | per-request allocs, chunks below m limit, host before layer 0, per-chunk syncs | non-kernel | scratch reuse -122 ms (4K); MiniCPM5 ~100 ms per request |
| DC-1 | decode | step structure | G | GPU idle per step, blocking copies, no graph | non-kernel; mega G5+ | idle 1.2-1.5 ms per 15.9 ms round; MiniCPM5 megakernel 175.5 -> 195.1 tok/s |
| DC-2 | decode | dense GEMV | G | GEMV < ~80% of read roofline | G0-G2 | tuned GGUF GEMV > 95% BW (KO) |
| DC-3 | decode | MoE | F | fixed per-launch cost vs near-roofline marginal | G0; G3 fixed-cost levers; G5 | Q4_K block 105.2 -> 99.15 µs bitwise |
| DC-4 | decode | attention / selector / linear attention | G / F | latency-bound small kernels | G0-G1; fold into fusion | - |
| DC-5 | decode | norm / rope / cast glue | G | standalone glue launches | G0-G3 | 9 -> 2 launches per drafter layer |
| DC-6 | decode | LM head / sampler / readback | G, HW | logits or small D2H through the copy engine | non-kernel; G3 head | ~0.7 ms per copy-engine memcpy removed (#382) |
| DC-7 | decode | embedding / PLE | G / F | host embedding / PLE on the critical path | non-kernel; G1-G3 | +0.9% (populate + fast embedding + async anchor, 59) |
| SD-1 | spec verify | every op class | G | verify rows m-linear (weights read m times) | G0-G1; G3; G5 | #382 1.17-1.28x; head 1608 -> 942 µs at m = 8 |
| SD-2 | spec policy | - | G | adaptive width below the best forced width | non-kernel | 315 -> 371.6 tok/s (31K, 59) |
| SD-3 | spec draft | dense GEMV / glue | G | drafter GEMV issue-bound; glue launches | G3; G1-G3 | +6.3% local, output identical |
| SD-4 | spec draft | LM head / top-k | G | full-vocab draft head; top-k wave step | G0 / non-kernel; G1 | head 971 -> 653 µs; top-k 132 -> 95 µs |
| SD-5 | spec host | host pipeline | G | serial host prep between draft and verify | non-kernel | +0.9% + 0.6% (59) |
| SD-6 | spec prefill | drafter prefill / setup | G | drafter setup in TTFT; LM head + D2H per chunk | non-kernel | open: ~170 ms after prefill (31K) |
| SD-7 | all | safety | G | inter-WG spin; tile-rounded writes into exact scratch | G1 (safety) | #360 hang; m = 3919 DEVICE_LOST |

## 4. Rules that hold for every item

- **Numerics** (`kernel-perf-optimization` Step 1): no precision downcast (no activation quant, no fp8 / int8 for a
  bf16 op, no format swap) and no weight-layout change are ever an optimization; acceptance = no greedy flip vs the
  base outside near-ties; row invariance and run-to-run results bitwise.
- **Measure what the item changes**: kernel items on standalone benches at real shapes (cold weights, real routing);
  e2e >= 3 cold runs interleaved with the base on the same card; spec decode: tok/s with acceptance and ms per round
  per width; several prompts for any non-bitwise change.
- **Build**: 256-GRF ESIMD kernels in the LGRF DLL, check numGRF / spill in the ISA; at 256 GRF max 32 threads per
  WG on B70 (40 hung the GPU).
- Lessons, negatives and measurement traps behind these items: `references/optimization-lessons-qwen4.md`.
