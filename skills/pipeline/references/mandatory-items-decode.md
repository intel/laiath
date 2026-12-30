# Mandatory items: decode (autoregressive m = 1 and the per-token parts of every decode step)

Index, field meanings and the G-level / cost rules: `../laiath-optimization-mandatory-items.md`. Items are general
patterns; the scope tags in the `Applies to` row say where each holds ([G] any model, [F] model families with that op,
[HW] B70 / Xe2 specific); `Evidence` rows are worked examples, mostly Qwen4-35B-A3B on B70. Multi-row verify
and drafter items are in `mandatory-items-spec-decode.md`.

Conditions of the numbers: Qwen4-35B-A3B UD-Q4_K_M on Arc Pro B70; "59" = box 59 (driver 25.48, 290 W cap),
"local" = the 3-card box (driver 25.44, 230 W cap). Kernel numbers come from standalone benches at real shapes
unless marked; event-profiled engine numbers are only used to rank kernels (item DC-1 traps).

## DC-1 Host-submit bound and GPU idle per step

| field | content |
|---|---|
| Applies to | [G] every model; strongest on small models and on speculative rounds with hundreds of launches |
| Symptom | hundreds of launches per step, no graph replay, host work between dependent phases, D2H syncs per step |
| Gap check | GPU idle per step = step wall time - sum of true kernel device times; host sensitivity = step growth after adding a known host delay. Launches x launch cost > 30% of the ideal TPOT means host-submit bound (`kernel-perf-optimization` Step 0c) |
| Remedy ladder | non-kernel (0.5): remove blocking copies / syncs, move host prep off the critical path, graph replay -> G1-G3: small-op fusion of glue -> G5+: mega / mono kernel (KO megakernel skills) |
| Pick by gap | idle >= ~10% of the step: host / graph first; idle small: the kernels are the lever, not launches |
| Evidence (worked example) | DFlash2 width 5: GPU idle 1.2-1.5 ms per 15.94 ms round; +2.1 ms host work grew the round only +0.39 ms (18% critical). A blocking anchor-id copy (`q.memcpy().wait()`) drained the queue every draft step; fusing 9 drafter launches into 2 saved only 0.07 ms per round (~2 µs per launch). Dense small model (MiniCPM5-2B, B65): 717 launches per token = 12.3 of 13.8 ms (host-submit bound, 18.5% of bound); on B70 a whole-step megakernel went from ~470 kernels to 1: 175.5 -> 195.1 tok/s at 4K (KO `megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md`) |
| Where | `laiath-kernels/sycl/gpu_runtime.cpp`, `spec_decode/dflash2.rs`, `forward/qwen4moe_verify.rs`; KO `hw-profile-and-asm-analysis/references/serving-step-measurement-traps.md` §2 |
| Traps | engine thread at 100% CPU and DRM fdinfo busy cycles prove nothing (a spin is 100% too); SYCL submit floor ~4 µs per launch |

## DC-2 Dense projections and GEMV at m = 1

| field | content |
|---|---|
| Applies to | [G] every dense projection in any GGUF / WOQ format |
| Symptom | a projection's GEMV below ~80% of DRAM roofline; a generic kernel for a GGUF format that has a tuned one |
| Gap check | bytes / measured time vs the card's read roofline (587 GB/s on B70) |
| Remedy ladder | G0: route to the format's tuned GEMV (`esimd_*_matvec*`, `esimd_q8_0_matvec_decode_m1_soa.cpp`) -> G1: shape case -> G2: KO `gemv-gguf-quant` asset -> G5: KO run |
| Pick by gap | < 10 points below target: G0/G1; no tuned kernel for the format: G2/G5 |
| Evidence (worked example) | KO `gemv-gguf-quant` kernels reach > 95% of BW at N = K = 4096 (single stream) |
| Where | `laiath-kernels/sycl/esimd_*matvec*.cpp`, `esimd_qwen4moe_bf16w_rows.cpp` |
| Traps | a format change to speed up a GEMV is not an optimization (no layout change, no precision downcast) |

## DC-3 MoE decode: fused routed kernels, fixed vs marginal cost

| field | content |
|---|---|
| Applies to | [F] MoE models; [G] the fixed + marginal fit for any kernel launched per step with a variable work list |
| Symptom | per-expert launches; a MoE block far below roofline in the event profile |
| Gap check | standalone bench with real routing: fit `time = fixed + U x marginal` over the distinct experts U; compare the marginal BW with roofline |
| Remedy ladder | G0: route to the fused decode / rows kernels -> G1-G3: fixed-cost levers (skip empty WGs via a published expert list, batch router loads, block-load scales) -> G5: KO run / structural fusion; last-arriver ticket, never a spin |
| Pick by gap | marginal near roofline: target the fixed cost (G3); both far off: G5 |
| Evidence (worked example) | Q4_K block m = 5: 105.2 -> 99.15 µs bit-identical (list-driven, load batching); fixed cost 15-22 µs per launch, marginal 476-700 GB/s; the event profile showed 55% of roofline vs 72% standalone |
| Where | `esimd_qwen4moe_moe_{kq,q5k,iq4}_decode.cpp`, `dgpu_esimd_qwen4moe_moe_*_rows.cpp`; switch `LAIATH_Q4M_MOE_ROWS_A=3593` (integration PR); KO `moe-hybrid-decode-patterns` §5 |
| Traps | fusing combine into down cost +11..14 µs; IQ4_XS on XMX was slower (lookup-bound); bench flag aliasing produced a fake -11% |

## DC-4 Attention, selector and linear-attention decode

| field | content |
|---|---|
| Applies to | [G] paged attention decode; [F] token selectors and linear-attention / recurrent state |
| Symptom | attention / indexer / GDN kernel latency-bound (XVE active < ~10%) or re-reading state |
| Gap check | kernel time vs its bytes at roofline; flat time across context lengths means latency bound |
| Remedy ladder | G0: route to the paged decode / QSA sparse decode / GDN decode kernels -> G1: split / occupancy case -> G3: rows variant -> G5: KO run, or fold into a megakernel |
| Pick by gap | latency-bound small kernels: usually fold into a fusion or a megakernel rather than tune alone |
| Evidence (worked example) | drafter attention: 20 µs flat for 600..2047 context rows (4% XVE active), left alone (below one-run noise) |
| Where | `esimd_qwen4moe_attn_decode.cpp`, `esimd_qwen4moe_idx_attn_decode.cpp`, `esimd_qwen4moe_gdn_core_decode.cpp`; KO `qsa-sparse-paged-decode`, `gla-gdn-linear-attention` |
| Traps | reading GDN in-proj weights in one pass for both halves was bitwise but 2.4x slower (second pass already in L3) |

## DC-5 Glue fusion in decode

| field | content |
|---|---|
| Applies to | [G] norm / rope / cast / transpose / residual of every model |
| Symptom | standalone norm / rope / cast / transpose / residual launches in the step |
| Gap check | count glue launches per step and their summed device time; in decode a standalone glue kernel is a fusion candidate, not a tuning target |
| Remedy ladder | G0: reuse existing fused glue (norm + rope, residual + RMSNorm) -> G1-G3: fuse glue with glue, write bf16 from producers -> G5: mega / mono |
| Pick by gap | per-launch saving x launches per step > round threshold |
| Evidence (worked example) | drafter 9 -> 2 launches per layer (bitwise) -0.07 ms per round; attention merge writing bf16 [T, H*D] directly removed 5 transpose launches (+0.3%, bitwise); multi-thread norms ~19 -> ~6 µs each |
| Where | `esimd_hc_mix_decode.cpp` family, `dgpu_esimd_qwen4moe_fa_verify_glue.cpp`; switches `LAIATH_DF2_FUSE`, `LAIATH_G3_ATTN_THD`, `LAIATH_G3_NORM_MT` (integration PR) |
| Traps | a fused kernel with too few WGs is slower (conv dyn + prepare in one kernel = 16 WGs, dropped); a non-bitwise fusion (`LAIATH_DF2_FUSE_CONV`) stays off |

## DC-6 LM head, sampler and readback

| field | content |
|---|---|
| Applies to | [G] every model; [HW] copy-engine latency numbers are B70 (dGPU) |
| Symptom | full logits copied to the host; argmax / top-k on the host; small D2H copies through the copy engine |
| Gap check | head time vs its bytes (Q8_0 vocab x hidden per call); D2H count and latency per step |
| Remedy ladder | G0: device argmax / top-k already fused with the head -> non-kernel: small D2H as a copy kernel into host USM on the compute queue -> G3: head on XMX rows |
| Pick by gap | any per-step D2H through the copy engine on a dGPU: fix (non-kernel 0.5) |
| Evidence (worked example) | #382: each copy-engine memcpy cost ~0.7 ms on B70; the copy kernel into host USM removed it (local measurement on the pre-#382 branch: DFlash2 width 5 17.2 -> 15.75 ms per round, MTP2 -12%, AR flat) |
| Where | `gpu_runtime.cpp`, `esimd_qwen4moe_lm_head_rows.cpp` |
| Traps | the iGPU keeps the old route; check per platform |

## DC-7 Embedding and per-layer embedding on the device

| field | content |
|---|---|
| Applies to | [G] token embedding of every model; [F] per-layer embedding tables (PLE) |
| Symptom | host dequant of embedding rows, host gathers from an mmapped table with page faults on the critical path |
| Gap check | host timer of the embedding / PLE segment between dependent GPU phases |
| Remedy ladder | non-kernel (0.5): populate the mmapped table at load, pinned gathers + async copy -> G1/G3: device gather + dequant kernel |
| Pick by gap | host segment on the critical path > ~50 µs per step |
| Evidence (worked example) | Qwen4 DFlash2: embedding host dequant 105 µs + PLE ids / prefetch 71 µs + history sync 84 µs per round; populating the 11.5 GB PLE table at load (250 ms) removed first-request page faults (first request 265.9 -> 334.2 tok/s, local w7) and with a fast host dequant + async anchor gave +0.9% on 59 |
| Where | `ple_mix.cpp`, `dgpu_ple_mix.cpp`, `forward/qwen4moe.rs`; switches `LAIATH_G_PLE_POPULATE`, `LAIATH_G_EMB_FAST`, `LAIATH_G_EMB_DEV`, `LAIATH_G_ANCHOR_ASYNC` (integration PR); KO `per-layer-embedding` |
| Traps | reused pinned buffers need a WAR rule (wait before the next host write); pin the server to the card's NUMA node (+0.7% local) |
