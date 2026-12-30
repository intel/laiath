# New-architecture prefill playbook (decode-born engine → prefill)

For a model whose engine path was built for decode first and that has mixed weight formats and
new ops (mHC, PLE, GDN, QSA, MTP, ...). This file is model / engine level only: **kernel design
lives in kernel_optimizer (KO)**; here a kernel is named by its KO skill, never designed.

Worked case: Qwen4-35B-A3B GGUF (Q4_K_M mix, `qwen4moe`), 4K prefill (2548 tokens) on one Arc Pro
B70, 2026-12: colleague phase 2965 → 1105 ms; second phase 1155 → 265 ms = 60.5% of the unified
prefill roofline @2800 (draft PR #298). Model facts: `laiath-qwen4moe-model-internals.md`.

## 1. Structural audit before any kernel work

A decode-born path does at prefill what decode does, once per token or per small slice. Count and
fix these **before** tuning kernels (vtune-lite / LAIATH event profiling per-chunk launch count + host timers):

| check | how | Qwen4 finding |
|---|---|---|
| launches per chunk / per layer | kernel count in one prefill window (vtune-lite or `LAIATH_TRACE_KERNELS=1`) | ~40,170 launches per 4K prefill at the start |
| per-token / per-row loops | launches that scale with m (matvec per token, 64-row slices) | per-token matvecs, 64-row MoE slices |
| host loops with D2H syncs | host timer gaps + D2H in the trace | per-expert host bucketing (MoE hybrid path ~11k launches, 149 ms) |
| per-request device allocations | allocator trace / host timers around alloc | per-request scratch ~103 ms, GDN arena 7 ms, block tables |
| pageable H2D | copies from non-pinned memory in the trace | PLE / embedding rows (1.4–3.7 ms stalls in layer 0) |
| host time before layer 0 | timer from request to the first kernel | ~3 ms; GDN zero state was a 63 MB host upload (26 ms) |

Fixes by size (4K e2e): process-wide scratch reuse −122 ms; replacing the host-bucketed MoE path
with a grouped device kernel −143 ms; whole-chunk shared expert (colleague phase 2965 → 2057 ms);
single chunk −33 ms; GDN zero state as a device memset −16 ms. Host items: see
`skills/optimization/trace_skill/references/host_trace_BKM_patterns.md` §prefill.

The colleague phase changed kernels one by one on the decode-born structure and stopped at 14.5%
of the roofline; most of the second phase's early gains were structural.

## 2. Chunk size

Check every prefill kernel's m limit. Once all support the target (here m ≤ 4096), run a 4K prompt
as **one chunk**: two chunks read every layer's weights twice (here −33 ms, 474 → 441 ms). The
switch is the engine's chunk-rows setting (`LAIATH_Q4M_PF_M` for this model).

## 3. Op and per-layer format inventory

From the GGUF header and the forward code, list per layer: op family (FA / QSA attention, GDN
mixer, MoE, shared expert, mHC, PLE, embedding, lm_head) and the weight format of every tensor.
Mixed models change format by layer (here MoE gate_up IQ4_XS / Q4_K / Q5_K, down Q5_K / Q6_K, dense
Q8_0, PLE IQ4_NL, embedding Q5_K). The MTP layer does not run in prefill: leave it out of the
prefill inventory and its roofline. This list is the input to the reuse step (§5) and to KO.

## 4. Ranking and the start threshold

Rank ops by absolute e2e ms of (measured − own roofline), not by % roofline. Set a threshold per
round for starting an op (here 2–3 ms per 4K); below it, write the estimate down and skip. KO's
"estimate the ceiling before building" gives the kernel-level number.

## 5. Reuse first, then KO

Check the prefill mandatory items first (`laiath-optimization-mandatory-items.md`, PF-1..PF-8, and SD-6 when the
model runs speculative decode): each one is a symptom + remedy ladder with its typical G and measured gain.

Run the reuse levels G0–G7 of `laiath-kernel-reuse-levels.md` per op (`kernel-perf-optimization`
Step 0b), with the re-visit each perf round. Ops that go to KO carry a contract with the real m,
real weights, formats and op family; KO's index routes them
(`skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/kernel_specific_skills/references/prefill-routing-by-op.md`).
No kernel design advice here.

## 6. The 1155 → 265 ms timeline (4K ms; S = structure / host, K = kernel via KO skill)

| step | ms | kind | KO skill |
|---|---|---|---|
| baseline | 1155 | | |
| process-wide scratch reuse | 1033 | S | |
| grouped Q5_K/Q6_K MoE (replaces host bucketing) | 890 | S+K | `moe-kernels/moe-prefill-gguf-grouped` |
| FA prefill core (replaces decode-shaped kernel) | 721 | K | `dsa-qsa-sparse-attention` (short-context reference) |
| Q8_0 dequant → bf16 + bf16 GEMM (replaces s8 WOQ) | 640 | K (reuse) | `quantized-gemm-gemv-patterns` (Q8_0 reference) |
| hc bf16 operands, full-m oneDNN | 605 | S | |
| chunked GDN | 474 | K | `gla-gdn-linear-attention` (chunked prefill reference) |
| single 4096-row chunk | 441 | S | |
| PLE packed rows + device dequant | 432 | S+K | `per-layer-embedding` |
| cold GDN state zeroed on device; GDN arena reuse | 416; 409 | S | |
| fused HC up_collapse + combine_norm | 372 | K | `sycl-cooperative-multistage-fusion` (hc prefill reference) |
| device Q5_K embedding | 357 | S+K | `per-layer-embedding` |
| GDN core v2 | 344 | K | `gla-gdn-linear-attention` |
| routed MoE v1 (256 GRF in the LGRF DLL) | 302 | K | `moe-prefill-gguf-grouped` |
| FA glue; FA v2 + indexer v2 | 293; 287 | K | `dsa-qsa-sparse-attention` |
| shared-expert fusion, pinned uploads, PLE conv; MoE gate_up tuning | 283 | S+K | |
| HC down deterministic split-K | 278 | K | `deterministic-reduction-and-bit-identity` |
| fused down + combine, routing v2 | 272 | K | `moe-prefill-gguf-grouped` |
| host pre-prefill items; no per-layer sync diagnostic; pair GEMMs | 268; 266; 265 | S | |

Roughly half of the 890 ms gained was structural / host work.
