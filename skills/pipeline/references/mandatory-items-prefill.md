# Mandatory items: prefill (target model prefill, also the prefill inside speculative decode)

Index, field meanings and the G-level / cost rules: `../laiath-optimization-mandatory-items.md`. Items are general
patterns; the scope tags in the `Applies to` row say where each holds ([G] any model, [F] model families with that op,
[HW] B70 / Xe2 specific); `Evidence` rows are worked examples, mostly Qwen4-35B-A3B on B70. Every item is a
pattern to recognize plus a remedy ladder; the G level comes from the gap, not from the item.

Conditions of the numbers: Qwen4-35B-A3B UD-Q4_K_M on one Arc Pro B70. "4K" = 2548-token prompt, the #298 / #315
timeline (`../laiath-new-arch-prefill-playbook.md` §6, prefill_ms median, box 59). "31K" = 30,876-token code prompt
in 4096-row chunks, 2nd request of a cold server, prefill_ms; "59" = box 59 (driver 25.48, 290 W cap), "local" =
the 3-card box (driver 25.44, 230 W cap). Round-2 switches (`LAIATH_Q4M_FA_SPARSE`, `LAIATH_MOE_GU_B7`,
`LAIATH_Q4M_IDX_DPAS`, `LAIATH_MOE_DN_P`, `LAIATH_H_*`) come with the Qwen4 DFlash2 round-2 integration PR and are
default off there; kernel detail lives in the KO references named per item.

## PF-1 Decode-style loops in prefill (any op class)

| field | content |
|---|---|
| Applies to | [G] every op class (dense GEMM, MoE, attention, linear attention, embedding) on a path that was built for decode first; all formats |
| Symptom | launch count grows with m (per-token matvec, 64-row slices, per-expert launches); host loops with D2H between launches; `LAIATH_TRACE_KERNELS=1` or vtune-lite shows tens of thousands of kernels per prefill |
| Gap check | launches per chunk x launch cost, plus each looped op's time vs its batched form (an existing batched kernel's ms at the same m, or GEMM roofline) |
| Remedy ladder | G0: route the op to an existing batched path (dequant + oneDNN GEMM, grouped MoE, chunked GDN, FA prefill) -> G1: add the missing shape case / m limit -> G2/G3: port a KO asset or write from the KO skill (`prefill-routing-by-op.md`) -> G4+: new grouped kernel when nothing batched exists for the format |
| Pick by gap | a batched kernel exists for the op and format: G0/G1 even when the gap is large; no batched form for the format: G3 if a KO skill covers it, else G5 |
| Evidence (worked example) | 4K: ~40,170 launches at the start; host-bucketed MoE (~11k launches, 149 ms) -> grouped device kernel -143 ms; whole-chunk shared expert (colleague phase 2965 -> 2057 ms) |
| Where | `laiath-kernels/sycl/prefill_gemm_quant.cpp`, `src/onednn.rs`, `esimd_qwen4moe_moe_{kq,q5k,iq4}_prefill.cpp`, `forward/qwen4moe_prefill.rs` |
| Traps | a prefill that "works" through the decode path passes every quality test; count launches before any kernel work (`../laiath-new-arch-prefill-playbook.md` §1) |

## PF-2 Dense GEMM at prefill: dequant + library bf16 GEMM

| field | content |
|---|---|
| Applies to | [G] dense projections at m >= 65 in any quantized format (Q4_K / Q5_K / Q6_K / Q8_0 / IQ4 ...); [HW] the oneDNN WOQ vs bf16 numbers are B70 |
| Symptom | a custom quantized GEMM, an s8 WOQ oneDNN call or a per-row GEMV for a dense projection at m >= 65 |
| Gap check | GEMM time vs bf16 XMX peak at the measured clock (`.laiath/acceptance/perf.md` RF5) |
| Remedy ladder | G0: dequant the format to bf16 once per chunk + oneDNN bf16 GEMM; pair GEMMs that share the input -> G1: shape / fusion of the dequant -> G3+: only if the dequant itself dominates |
| Pick by gap | almost always G0/G1; 31K re-profile: this GEMM at ~88% of clock-scaled XMX peak = done |
| Evidence (worked example) | 4K: Q8_0 dequant -> bf16 + bf16 GEMM 721 -> 640 ms; oneDNN bf16 x s8 g32 WOQ = 50 TF vs bf16 169 TF and less precise (rel_l2 3.3e-3 vs 1.6e-3 vs f64); pair GEMMs 266 -> 265. MiniCPM5-2B: slow K-quant dequant was a `size_t` divide / modulo compiled to a ~64-iteration software loop per thread (`docs/models/minicpm5-2b/s1-perf-optimization-knowledge.md`) |
| Where | `prefill_gemm_quant.cpp`, `src/onednn.rs`; KO `quantized-gemm-gemv-patterns/references/q8_0-prefill-gemm-b70.md` |
| Traps | accuracy A/B of prefill changes needs `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1` on both arms; oneDNN split-K results per row change with m (sub-chunking is not bitwise) |

## PF-3 Attention prefill: FA core, GQA KV sharing, sparse form at long context

| field | content |
|---|---|
| Applies to | [G] causal attention of every model (FA core, GQA); [F] the sparse form for models with token-sparse attention (DSA / QSA / NSA-like selectors) |
| Symptom | a decode-shaped attention kernel at prefill; KV read once per q head; at long context a masked dense kernel that visits every causal cell although the QSA selection is sparse |
| Gap check | FA time vs its bound (`roofline_basis.py` attention terms); at long context measure the selection union per 16-row tile (KO reference §1): a union well below 1 means a sparse form pays |
| Remedy ladder | G0: route to the FA prefill kernel (`sdp_q4m_fa_prefill_lgrf.cpp`) -> G1: group-size template (GQA on M) -> G2/G3: sparse FA over the selected union -> G5: KO run for the core |
| Pick by gap | wrong kernel family: G0/G1; long-context selection union < ~0.7: G3 (the sparse form exists in the integration PR); FA core at ~48% of peak: G5/G6, not another G3 (`../laiath-kernel-reuse-levels.md` §4) |
| Evidence (worked example) | 4K: FA prefill core 890 -> 721 ms; FA glue + v2 293 -> 287. 31K: sparse FA 4575-4588 -> 3964-3969 ms on 59 (-13.5%); the first sparse form was gather-bound and fixed by NBlocks = 1 loads (KO `dsa-qsa-sparse-attention/references/prefill-long-context-sparse-b70.md`). Dense model (MiniCPM5-2B, B65): SDP 40% of prefill kernel time; a new HD128 prefill kernel with f32 accumulation +9.9% e2e, while the faster fp16-accumulator version was rejected for 3x worse accuracy (`docs/models/minicpm5-2b/s1-perf-optimization-knowledge.md`) |
| Where | `sdp_q4m_fa_prefill_lgrf.cpp`, `esimd_qwen4moe_fa_glue.cpp`, `forward/qwen4moe_attn.rs`; switch `LAIATH_Q4M_FA_SPARSE` |
| Traps | sparse is not bitwise vs masked: greedy text can flip at near-ties and spec-decode acceptance moves by prompt luck (5 prompts: -2.7 .. +7.8%); judge on several prompts. Skipping empty masked tiles was useless (99.7% of tiles active at 31K) |

## PF-4 Sparse-attention selector (indexer) score on XMX, no downcast

| field | content |
|---|---|
| Applies to | [F] models with a learned token selector (lightning indexer, QSA, DSA); [G] the exact-split rule for any f32-operand dot product moved to XMX |
| Symptom | the indexer score kernel is XVE issue-bound (XVE ~85% active, top stall Active) and grows with the prefix |
| Gap check | score ms per prefill vs the DPAS form; at 31K score 330-336 ms + select 79-81 ms per prefill (10 layers) |
| Remedy ladder | G1: route the existing score to the multi-row form -> G3: DPAS with the f32 q split into 3 exact bf16 terms (KO reference §3) -> G5: fused score + top-512 |
| Pick by gap | > ~100 ms at the target context: G3; select2 next (~88 ms) |
| Evidence (worked example) | 31K: score 336 -> ~46 ms per prefill (3-term), local prefill -298..-313 ms; real-data top-512 differs on 0.014% of rows, all exact ties; greedy text equal to the base |
| Where | `esimd_attention_qwen4exp_indexer.cpp`; switch `LAIATH_Q4M_IDX_DPAS=32` |
| Traps | a 2-term split differs on 0.10% of rows and changed text at char 4296: keep 3 terms; a bitwise XVE rewrite was 28% slower |

## PF-5 Linear-attention / recurrent mixer prefill: chunked kernel, device state init, arena reuse

| field | content |
|---|---|
| Applies to | [F] models with linear attention or recurrent mixers (GDN, GLA, Mamba-like); [G] device-side state init and arena reuse for any recurrent state |
| Symptom | GDN run as a per-token recurrence in prefill; zero state uploaded from the host; per-request arena allocation |
| Gap check | GDN ms vs the chunked kernel's bound; host timer around state init |
| Remedy ladder | G0: route to the chunked GDN prefill kernel -> G1: device memset for cold state, arena reuse -> G3/G5: core v2 / KO run |
| Pick by gap | per-token recurrence: G0; core below target after chunking: G5 |
| Evidence (worked example) | 4K: chunked GDN 605 -> 474 ms; cold state on device + arena 416 -> 409; GDN core v2 357 -> 344 |
| Where | `esimd_qwen4moe_gdn_prefill.cpp`, `model/layers/gdn.rs`; KO `gla-gdn-linear-attention/references/chunked-prefill-fused.md` |
| Traps | SLM address `(const - var)` becomes a negative base after IGC folding on newer drivers and drops the store (#320: output only '!'); test kernels on the newer driver too |

## PF-6 MoE prefill: grouped device routing, per-format kernels

| field | content |
|---|---|
| Applies to | [F] MoE models; per format: K-quants (Q4_K / Q5_K / Q6_K) take exact scale folding on XMX, codebook formats (IQ4_XS) are lookup-bound; [HW] 256 GRF / LGRF DLL rules are B70 / Xe2 |
| Symptom | host routing / per-expert launches; MoE kernels at 128 GRF with spill; gate_up or down far below its own roofline |
| Gap check | per-format gate_up and down ms vs own roofline (weights / BW vs FLOPs / XMX peak; both bounds coincide for Q4_K at 4K) |
| Remedy ladder | G0: route to the grouped kernels (`esimd_qwen4moe_moe_pf_v1_lgrf.cpp`) -> G1: the LGRF DLL / shape case -> G2: port the KO g_b7 gate_up asset -> G3: schedule changes (latency hiding) on the same arithmetic -> G5/G6: KO run per format |
| Pick by gap | host routing: G0; one format < 60% of roofline with a KO asset: G2; down < 60% without one: G5 |
| Evidence (worked example) | 4K: grouped Q5_K/Q6_K 1033 -> 890 ms; routed MoE v1 in the LGRF DLL 344 -> 302. 31K: g_b7 gate_up -5.4% per layer call, -25..-30 ms on 59; DN_P down -11% per down kernel, -16 ms local, bitwise (KO `moe-prefill-gguf-grouped/references/long-prompt-round-2.md`) |
| Where | `esimd_qwen4moe_moe_pf_v1.hpp`, `_pf_v1_lgrf.cpp`, `_moe_{kq,q5k,iq4}_prefill.cpp`; switches `LAIATH_MOE_GU_B7`, `LAIATH_MOE_DN_P` |
| Traps | never an inter-WG spin (the fused down + combine `LAIATH_MOE_DN_V2` hung MTP serving, off since #360); the rank pass wrote past an exact-size scratch and crashed only at page-exact m (fix in the MoE prefill OOB fix PR); main DLL JIT drops `grf_size<256>` |

## PF-7 Norm / residual / hyper-connection glue fusion at prefill

| field | content |
|---|---|
| Applies to | [G] residual + RMSNorm, casts, SwiGLU, combine kernels of every model; [F] hyper-connection (mHC) mixes |
| Symptom | standalone residual / norm / combine / cast kernels; f32 -> bf16 staging launches between GEMMs |
| Gap check | glue bytes at the fused floor vs DRAM BW (target >= 80%, `kernel-perf-optimization` Step 0c) |
| Remedy ladder | G0/G1: write bf16 from the producer epilogue, reuse the fused HC kernels -> G3: whole-line stores, deferring a combine into the next fused glue kernel -> G5 only for a new fusion structure |
| Pick by gap | glue kernel < 80% BW: G1-G3; >= 89% BW: done (tokens-per-WG and sub-chunk variants were slower) |
| Evidence (worked example) | 4K: fused HC up_collapse + combine_norm 409 -> 372 ms; HC down deterministic split-K 283 -> 278. 31K: up_collapse whole-line stores 453 -> 392 µs (-45 ms local), MoE combine deferred into combine_norm -37 ms alone, -64 ms with it, both bitwise (KO `sycl-cooperative-multistage-fusion/references/hc-prefill-large-m.md`) |
| Where | `esimd_hc_mix.cpp`, `esimd_qwen4moe_hc_bcde.cpp`, `esimd_qwen4moe_shexp_glue.cpp`; switches `LAIATH_H_UPC_ST`, `LAIATH_H_MOE_DEFER` |
| Traps | glue never fuses into a GEMM / SDP (roofline model and policy); HC sub-chunking to keep data in L3 was slower and not bitwise |

## PF-8 Prefill structure and host work

| field | content |
|---|---|
| Applies to | [G] every model and engine path |
| Symptom | per-request device allocations, many chunks below the kernels' m limit, pageable H2D, host time before layer 0, D2H syncs per chunk, per-layer timing syncs left on |
| Gap check | host timers around allocations and uploads; chunk count x weight read time; GPU idle between chunks in a device trace |
| Remedy ladder | non-kernel (cost 0.5 each, see the cost model): process-wide scratch reuse, one chunk at the m limit (`LAIATH_Q4M_PF_M`), device embedding / PLE dequant, pinned uploads, device memset of state, skip LM head + logits D2H on non-final chunks |
| Pick by gap | do the ones whose host timer is > the round threshold (2-3 ms per 4K) |
| Evidence (worked example) | 4K: scratch reuse -122 ms; single 4096-row chunk -33 ms; PLE packed rows + device dequant 441 -> 432; device Q5_K embedding 372 -> 357; no per-layer sync diagnostic 268 -> 266. Open at 31K: chunk-boundary idle ~13 ms x 8, per-chunk LM head + D2H (est. <= 20-30 ms). Second model (MiniCPM5-2B dense, B65, 8K prompt): chunk scratch re-allocated per request ~100 ms of a 1.17 s window, CPU-side embedding ~13 + 8 ms (`docs/models/minicpm5-2b/s1-perf-optimization-knowledge.md`) |
| Where | `model/scratch.rs`, `model/session_cache.rs`, `forward/qwen4moe_prefill.rs`, `ple_mix.cpp`; host patterns `skills/optimization/trace_skill/references/host_trace_BKM_patterns.md` |
| Traps | `LAIATH_PF_LAYER_TIMING=1` syncs per layer (+1-2 ms): headline numbers without it; arena views need stride alignment (broke decode once); 6K / 8K chunks were refused by the speculative-decode memory check on a 32 GB card |
