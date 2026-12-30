# Mandatory items: speculative decode (MTP, DFlash2) and its prefill part

Index, field meanings and the G-level / cost rules: `../laiath-optimization-mandatory-items.md`. Items are general
patterns; the scope tags in the `Applies to` row say where each holds ([G] any model, [F] model families with that op,
[HW] B70 / Xe2 specific); `Evidence` rows are worked examples, mostly Qwen4-35B-A3B on B70. The target model's
own prefill items are in `mandatory-items-prefill.md`; this file covers what speculative decode adds: verify rows,
the width policy, the drafter (body, head, top-k), the host pipeline between draft and verify, and the drafter /
setup part of TTFT.

Conditions of the numbers: Qwen4-35B-A3B UD-Q4_K_M + DFlash2 drafter on Arc Pro B70, 1024 new tokens, greedy,
2nd request of a cold server. "31K" = 30,876-token code prompt (sweep-derived); "sweep 4K / 32K" =
`workloads/perf-sweep/prompts.json` points; "59" = box 59 (driver 25.48, 290 W cap), "local" = the 3-card box
(driver 25.44, 230 W cap). Base P = #382. Final round-2 result on 59, 31K: P 293.7 -> 383.3 tok/s (+30.5%) with the
decode switches, prefill 4,587 -> 3,655 ms (-20.3%) with all switches; BFCL multi_turn_base 200 x 3 passes: 134.67
vs 137.33 (p = 0.20, no demonstrated drop).

## SD-1 Verify kernels for m = 2..8 rows (every op class)

| field | content |
|---|---|
| Applies to | [G] MTP / DFlash / any draft-verify scheme: dense, MoE, attention, linear attention, LM head at verify width m |
| Symptom | the verify step calls m = 1 kernels m times, or row kernels whose time grows linearly with m |
| Gap check | per-width round time (ms per round at m = 3..8, `DF2-ADAPT` lines) vs the weight bytes read once; a kernel whose m = 8 time is ~m x its m = 1 time reads weights m times |
| Remedy ladder | G0: route to existing rows kernels -> G1: add the missing m case -> G3: one weight pass for all rows on XMX (Q8_0 rows, hc mix rows, MoE rows) -> G5/G6: KO run with a row-invariance contract |
| Pick by gap | m-linear kernel with a rows sibling: G0/G1; no rows form: G3 if the format has a KO multirow skill, else G5 |
| Evidence (worked example) | #382: 1.17-1.28x DFlash2 tok/s (hc mix rows on XMX -1.33 ms, MoE rows -1.03 ms per round at width 5). Round 1: verify projections + LM head on XMX m-flat (head 1608 -> 942 µs at m = 8), adaptive +9-10% local (KO `gemv-gguf-quant/references/spec-decode-multirow-b70.md` §2) |
| Where | `dgpu_esimd_qwen4moe_hc_mix_mrow_dpas.cpp`, `dgpu_esimd_qwen4moe_moe_{kq,q5k,iq4}_rows.cpp`, `esimd_qwen4moe_idx_attn_vrow.cpp`, `dgpu_esimd_qwen4moe_gdn_core1_rows.cpp`; switches `LAIATH_Q4M_VERIFY_PROJ_DPAS`, `LAIATH_Q4M_VERIFY_HEAD_DPAS`, `LAIATH_Q4M_VERIFY_IDXV` (integration PR) |
| Traps | contract = no greedy flip outside near-ties + bitwise row invariance + run-to-run bitwise, not "bit-identical to m = 1" (`kernel-perf-optimization` Step 1); test each row at every position for m = 2..8 (FMA contraction differed between unrolled row copies once); keep the m = 1 AR kernel and batched AR decode untouched |

## SD-2 Verify width / draft length policy

| field | content |
|---|---|
| Applies to | [G] any adaptive speculative scheme |
| Symptom | the adaptive policy holds one width while forced wider widths give more tok/s |
| Gap check | run forced widths (`LAIATH_DFLASH2_VERIFY_WIDTH=3..8`) once each on the target prompt and compare with adaptive |
| Remedy ladder | non-kernel (0.5): policy change (observe tail positions, request-local cost per width, periodic exploration, confidence cut) |
| Pick by gap | best forced width > adaptive by > 3%: do it before any kernel work |
| Evidence (worked example) | 31K on 59: adaptive held width 5 at 315 tok/s, forced 7 / 8 gave 366 / 367; the rate policy reached 371.6 (+18%) with no kernel change; confidence cut 0.3 -> 0.2 +1.8% on 31K |
| Where | `spec_decode/dflash2_adapt.rs`, `spec_decode/dflash2.rs`; switches `LAIATH_DFLASH2_ADAPT_POLICY=rate|legacy`, `LAIATH_DFLASH2_ADAPT_TUNE` |
| Traps | the legacy policy never observed positions past the held width (prior 0.6 vs true 0.85-0.89); a cold first run makes wide widths look expensive (base bimodal: width 4 262.7 vs width 5 293 tok/s, same text); the target is tok/s, a faster round that loses acceptance does not count |

## SD-3 Drafter body

| field | content |
|---|---|
| Applies to | [G] block drafters and MTP heads (small m GEMVs + glue) |
| Symptom | drafter GEMVs issue / send bound (XVE active 40-76%, scattered dequant); many small norm / rope / transpose launches per drafter layer |
| Gap check | drafter ms per round vs its weight bytes at roofline; per-GEMV GB/s |
| Remedy ladder | G0: reuse the multirow GEMV for the format -> G3: XMX GEMV with exact operands (quant code as exact bf16), 2D loads -> G1-G3: fuse the noise-path glue -> G5+: persistent drafter only if launches dominate |
| Pick by gap | GEMVs < 50% of roofline: G3; launch overhead small (~2 µs per launch here): no megakernel |
| Evidence (worked example) | m = 8 GEMVs 31-44% -> 62-89% of roofline (gate/up 70.8 -> 29.7 µs); 9 -> 2 glue launches per layer; local e2e +6.3% with identical output and acceptance (drafter-only change) |
| Where | `dgpu_esimd_df2_draft_gemv_dp.cpp`, `dgpu_df2_draft_fuse.cpp`; switches `LAIATH_DF2_GEMV_DP`, `LAIATH_DF2_FUSE` (integration PR) |
| Traps | 256-GRF kernels must live in the LGRF DLL (main DLL: 128 GRF, 8.8 KB spill); max 32 threads per WG at 256 GRF (40 hung the B70); re-tune threads per column after a GRF change |

## SD-4 Draft head and draft top-k

| field | content |
|---|---|
| Applies to | [G] any drafter with its own LM head; the vocabulary list is model / tokenizer specific |
| Symptom | the draft head reads the full vocabulary per draft call; top-k time jumps at one width |
| Gap check | head bytes per round (part of the speculative roofline since #363); top-k ms per m |
| Remedy ladder | G0: route to the existing subset head (`*_draft_head_subset.cpp`) -> non-kernel: choose the token-id list -> G1: one-wave top-k chunking -> G2/G3: head on XMX rows when compute-bound (selection >= 5) |
| Pick by gap | head > ~5% of the round: subset head; top-k doubling at a width: G1 |
| Evidence (worked example) | subset head 971 -> 653 µs per call with each kept logit bit-identical; top-16 at m = 5 132 -> 95 µs (one wave) |
| Where | `esimd_qwen4moe_draft_head_subset.cpp`, `dgpu_esimd_qwen4moe_draft_head_subset.cpp`, `forward/qwen4moe_draft_head.rs`; switches `LAIATH_DF2_DRAFT_VOCAB`, `LAIATH_H_DRAFT_HEAD_DPAS` (integration PR) |
| Traps | the list is a product choice: ids < 151,643 + CJK kept acceptance exactly, a 106K list cut it 5-16%; output is never affected (verify decides). Price the head the draft route really reads (MTP default: 4-bit shadow head 286 MB per call, #363) |

## SD-5 Host pipeline between draft and verify

| field | content |
|---|---|
| Applies to | [G] any speculative loop with host steps between phases |
| Symptom | blocking copies or `wait()` at the start of the draft or verify; embedding / PLE prep on the host between them; one sync per round only for the policy's cost sample |
| Gap check | GPU idle per round (DC-1) and the serial host segments between draft end and verify start (stamps or an env-guarded host profiler) |
| Remedy ladder | non-kernel (0.5): async anchor copy, device embedding, PLE raw rows for verify, batched ingest, ids kept device-side, poll pinned words instead of draining the queue -> G1-G3: small fusions on that path -> non-kernel: per-width graph capture (needs device-side step arguments) |
| Pick by gap | idle > ~5% of the round: here first; < ~1.5%: stop, verify device time is the lever |
| Evidence (worked example) | 59: host set (populate, fast embedding, async anchor) +0.9%; light fusion set +0.6% (bitwise text); locally the light fusion set + spec ingest + poll + no-sync cost sample together +3.6% (355.6 -> 369.5 tok/s; the last three ~+1% of it; not validated on 59). After these, what was left (handover ~106 µs, selection 22-34, embedding 24-29 µs) was < 1.5% of the round |
| Where | `spec_decode/dflash2.rs`, `forward/qwen4moe_verify.rs`, `gpu_runtime.cpp`; switches `LAIATH_G_*`, `LAIATH_G3_*`, `LAIATH_G4_*`, `LAIATH_G5_*` (integration PR) |
| Traps | a spec ingest moved before the readback made the round slower unless the readback polls and the cost sample stops syncing; a no-sync cost sample shifts the policy's samples by one round |

## SD-6 Speculative-decode prefill part: drafter prefill, setup, TTFT

| field | content |
|---|---|
| Applies to | [G] any drafter that needs its own prefill or setup after the target prefill |
| Symptom | TTFT - prefill_ms is large with the drafter and small without it; the speculative driver calls the full LM head + logits D2H on every prefill chunk |
| Gap check | TTFT - prefill_ms with and without the drafter; per-chunk LM head + D2H time |
| Remedy ladder | non-kernel (0.5): skip the LM head and logits sync on non-final chunks, overlap drafter setup with the last chunk -> G1-G3: drafter prefill kernels from SD-3 |
| Pick by gap | the TTFT gap > the 0.97x TTFT rule's margin on any sweep point |
| Evidence (worked example) | 31K: drafter adds ~170 ms to TTFT after prefill (TTFT - prefill_ms ~230-330 ms with the draft vs ~55 without); sweep 4K TTFT 0.91x of the base by median although prefill_ms was equal (DF2 setup ~180 vs ~138 ms) - open |
| Where | `spec_decode/dflash2.rs` (`dflash2_generate`), `forward/qwen4moe_prefill.rs` |
| Traps | the speculative driver returns the whole generation at once, so a streaming client's "TTFT" = prefill + all decode: use prefill_ms and a server-side first-token stamp |

## SD-7 Hang and memory safety (inter-WG waits, tail writes)

| field | content |
|---|---|
| Applies to | [G] every kernel; found under speculative decode, where allocation and timing patterns differ |
| Symptom | GuC job timeouts / device wedged at the first MTP verify after a long prefill; DEVICE_LOST on one prompt length |
| Gap check | not a perf item: any kernel with inter-WG waits, any tile-rounded write into exact-size scratch |
| Remedy ladder | G1: guard tail writes / pad scratch; G1: turn off spin-based fusions (`LAIATH_MOE_DN_V2=0` since #360); last-arriver tickets only |
| Pick by gap | always, before perf work on the same path |
| Evidence (worked example) | #360: fused down + combine with predecessor spin hung ~80% of 32K MTP runs; 200/200 clean with it off. Round 2: the MoE prefill rank pass crashed one BFCL case at m = 3919 (page-exact scratch), base build too |
| Where | `esimd_qwen4moe_moe_dn_v2.hpp`, `esimd_qwen4moe_moe_{kq,q5k,iq4}_prefill.cpp` (fix in the MoE prefill OOB fix PR) |
| Traps | bisecting on a multi-turn case with numerics-changing switches is invalid (the crashing request is never sent); capture and replay the exact request |
