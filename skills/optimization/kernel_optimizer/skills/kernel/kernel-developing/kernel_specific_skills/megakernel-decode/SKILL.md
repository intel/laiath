---
name: megakernel-decode
description: >
  Whole-decoder-layer "mono" megakernel for LLM decode on Xe2 (B70): one resident (persistent)
  kernel per layer — attention or GatedDeltaNet mixer + MoE with shared expert — with cross-WG
  hand-offs, register preloads across hand-offs, row ownership (PRT: residual/RMSNorm/router
  partials on the all-reduce's own rows), KV-split DPAS attention, in-card expert parallelism,
  and (TP2) both all-reduces inside the kernel. Use for: megakernel, monokernel, persistent
  kernel, fused decoder layer, layer fusion, grid barrier, cross-workgroup sync, epoch counter,
  hand-off latency, batch 1-8, weight layout, Layout-B, prepare_moe_weights, in-place relayout, batched rows, spec-decode verify, MTP drafter,
  vocabulary-parallel top-k candidates, Qwen3.5/Qwen3.6 MoE, TP2 in-kernel all-reduce, TP4,
  INT4 / AWQ experts, hyper-connection (HC), QSA sparse attention, indexer, Qwen4, Qwen3.8. Single-card
  whole-step case: one launch per token for a small dense llama model, GGUF Q4_K / Q6_K GEMV in SIMT.
---

# Decode megakernel (one resident kernel per decoder layer)

Worked case: Qwen3.6-35B-A3B (fp8 e4m3 per-tensor weights, fp16/bf16 activations), decode,
2×Arc Pro B70, TP2. Public code: vllm-project/vllm-xpu-kernels#685
(`csrc/xpu/mono_decode/xe_2/mono_layers.hpp` = one-row kernels, `mono_layers_b.hpp` = 2/4/8 rows,
`mono_layers_s.hpp` = spec-decode verify). The communication half is its own skill:
[`../in-kernel-p2p-allreduce/`](../in-kernel-p2p-allreduce/SKILL.md).

Single-card case: MiniCPM5-2B Q4_K_M (dense llama, 42 layers), **the whole decode step as one launch**
on 1×B70 (plain SYCL SIMT, code in `assets/case_minicpm5_2b_whole_step/`):
[references/case-minicpm5-2b-whole-step-b70.md](references/case-minicpm5-2b-whole-step-b70.md).

## Results (details and conditions: [references/case-qwen36-tp2-b70.md](references/case-qwen36-tp2-b70.md))

| configuration | mono | separate kernels (vLLM) | source |
|---|---|---|---|
| attn+MoE layer, TP1, 1 card, 32K ctx | 265.4 µs (79.5% of 211 µs roofline) | 361–367 µs | POC 2026-10-23 |
| attn+MoE layer, TP2, 2 cards, 32K ctx | 154.9 µs | 196.5 µs (XCCL, graph on) | POC 2026-10-27 |
| GDN+MoE layer, TP2 | 99.5 µs | 134 µs | POC 2026-10-29 |
| PR kernels, attn layer, rank-0 device time, 1 row, 1K / 32K | 98.2 / 152.2 µs | 165.3 / 209.5 µs | #685 |
| E2E TPOT, TP2, 1K prompt, c=1 / 8 | 5.31 / 12.24 ms | 7.34 / 13.76 ms | #685 |
| MTP k=3, 1 request, step period 1K / 32K | 11.82 / 12.63 ms | 14.28 / 15.63 ms | POC 2026-11-03 |
| case 2 (second family, untuned): Qwen3.8 TP4 INT4, 8K, TPOT M1–8 | −2.9 … −12% vs separate kernels; M1 9.11 ms, MTP4 5.05 ms | — | [case 2](references/case-qwen38-tp4-int4-awq.md) |
| case 4: Qwen4 QSA layer (indexer), TP2, batch 1, 32K / 128K / 256K | 147.4 / 176.3 / 196.5 µs (59.9 / 56.1 / 57.6% roofline) | 184 µs (PR kernels, 32K) | [case 4](references/case-qwen4-indexer-tp2-b70.md), 2026-12-11 |
| single card, whole step (MiniCPM5-2B Q4_K_M, 1×B70), decode tok/s 4k / 8k | 221.3 / 200.2 (raw roofline 59.7% / 60.0%) | 175.5 / 171.4 (~470 kernels / token) | [single-card case](references/case-minicpm5-2b-whole-step-b70.md), 2026-12-07 |

The gain shrinks with rows (8 rows ≈ parity): the megakernel removes launch/glue/collective cost
and overlaps stage tails, which matters most at batch 1–2. The fusion boundary is a per-M choice:
case 2 splits GDN/QSA layers again into front/tail kernels for 2–8 rows.

## Megakernel family: where to look

This skill is the entry point. For each question, read the left column first; the right column is
the second family (Qwen3.8 TP4 INT4, built on this pattern, not fully tuned) and adds its own
first-hand measurements and counter-examples.

| question | start here | then, second family |
|---|---|---|
| should this be one kernel, and where to cut | "When to use it" below | [`sycl-cooperative-multistage-fusion/references/fusion-decisions.md`](../sycl-cooperative-multistage-fusion/references/fusion-decisions.md) |
| resident grid, hand-offs, fences, polling | [references/resident-grid-and-handoffs.md](references/resident-grid-and-handoffs.md) | [`sycl-persistent-decode-layer/references/grid-barrier-and-phases.md`](../sycl-persistent-decode-layer/references/grid-barrier-and-phases.md), [`sycl-simt-codegen/references/sync-fences-polling.md`](../../kernel_basic_skills/sycl-simt-codegen/references/sync-fences-polling.md) |
| stage plan, preloads, attention, MoE in the card | [references/dataflow-and-overlap.md](references/dataflow-and-overlap.md) | [`sycl-persistent-decode-layer/`](../sycl-persistent-decode-layer/SKILL.md) (M=1 campaign, attempt log), [`sycl-moe-decode-fused/`](../sycl-moe-decode-fused/SKILL.md) |
| in-kernel all-reduce | [`../in-kernel-p2p-allreduce/`](../in-kernel-p2p-allreduce/SKILL.md) | [`sycl-persistent-decode-layer/references/in-kernel-allreduce.md`](../sycl-persistent-decode-layer/references/in-kernel-allreduce.md) (TP4 fan-out), [`sycl-cooperative-multistage-fusion/references/peer-transport.md`](../sycl-cooperative-multistage-fusion/references/peer-transport.md) |
| batch 2–8, verify, MTP, candidates | [references/batched-and-spec-decode.md](references/batched-and-spec-decode.md) | [`sycl-persistent-decode-multirow-mtp/`](../sycl-persistent-decode-multirow-mtp/SKILL.md) |
| GEMV at M = 1–8 inside the kernel | [references/dataflow-and-overlap.md](references/dataflow-and-overlap.md) "GEMV" | [`sycl-small-m-gemv/`](../sycl-small-m-gemv/SKILL.md) |
| measurement, roofline | [references/measurement-and-roofline.md](references/measurement-and-roofline.md), `hw-profile-and-asm-analysis/references/resident-kernel-timing-methods.md` | `hw-profile-and-asm-analysis/references/sycl-cold-measurement-traps.md`, [`sycl-persistent-decode-layer/references/roofline-and-accounting.md`](../sycl-persistent-decode-layer/references/roofline-and-accounting.md) |
| codegen and ISA checks | `hw-profile-and-asm-analysis/references/isa-gates-for-sync-kernels.md` | [`sycl-simt-codegen/`](../../kernel_basic_skills/sycl-simt-codegen/SKILL.md) |
| build, integration, serving traps | [references/toolchain-and-integration-traps.md](references/toolchain-and-integration-traps.md) | [`sycl-simt-build-and-integration/`](../../kernel_toolchain_skills/sycl-simt-build-and-integration/SKILL.md) |
| the cases | [references/case-qwen36-tp2-b70.md](references/case-qwen36-tp2-b70.md) (TP2 FP8) | [references/case-qwen38-tp4-int4-awq.md](references/case-qwen38-tp4-int4-awq.md) (TP4 INT4/AWQ) |
| a layer with an **indexer** (QSA / DSA-style top-k over compressed keys): split the latency-bound indexer chain into a WG-specialized role of one launch, top-k without grid barriers, long context, compiler module effects | [references/case-qwen4-indexer-tp2-b70.md](references/case-qwen4-indexer-tp2-b70.md) | — |
| single card, small dense model, whole step in one launch (Q4_K / Q6_K GEMV in SIMT, split-K attention, lm_head + argmax inside) | [references/case-minicpm5-2b-whole-step-b70.md](references/case-minicpm5-2b-whole-step-b70.md) | — |

Case 3 (internal only: a 35B-A3B MoE with GDN/QSA/HC layers, TP2 FP8 per-tensor, one resident
kernel per layer, Level Zero IPC mailbox, vLLM integration with MTP; observation grade): analysis
`an internal-only file`,
code `an internal-only file`.
Read it for ordered MoE release, partial-cohort counters, HC register reuse, per-row-slot tags,
sticky failure codes and the integration's dispatch rules.

Case 4 (internal only: the same layer family on one 28-Xe card, whole decode step in one launch, M-row
form m = batch x verify tokens <= 8, correctness per row against the CPU reference): code, build and run
commands `an internal-only file`;
lessons in [references/toolchain-and-integration-traps.md](references/toolchain-and-integration-traps.md) ("M-row form" rounds).

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.

## When to use it (decide before writing code)

The architecture below (resident grid, TP + EP inside the card, KV-split attention, activations in
registers/SLM) was specified up front by the user for the POC; the rules in this skill are what the
implementation learned inside that spec (see the case file).

- **Small-M decode** where the separate-kernel layer is far from its byte roofline because of
  launches, glue kernels, collectives and stage tails (TP1 baseline: ~36 µs of glue per layer).
- **Grid = number of Xe cores, all resident** (B70: 32 WG × 512 work-items, 256 GRF). If the
  device has fewer cores (BMG-G21: 20) the waits deadlock → check the core count at dispatch,
  not just the architecture.
- Decide fusions on end-to-end numbers: a fusion that adds cross-WG or cross-GPU sync and loses
  per-stage launch shapes can cost more than the launches it saves (HC + MoE in one kernel: flat;
  AR + norm: lost) — `../sycl-cooperative-multistage-fusion/references/fusion-decisions.md`.
- **Single card, small dense model** (no all-reduce, no MoE): put the whole step in one launch rather
  than one kernel per layer. Per-layer launches cost ~10–13 µs per boundary and lose the cross-layer
  prefetch (+0.55 ms / token on MiniCPM5-2B). Expect ~60% of the raw byte roofline at 2.7–3.0 ms raw TPOT:
  the floor is 5 grid dependencies per dense layer × (sync ~1.5 + DRAM ramp ~2 µs) plus the attention
  reduce. [obs: one model, one card; per-layer efficiency matches the TP2 case]
- Check where the gain comes from before promising it: at TP1 almost all of the mono gain was the
  attention kernel (non-attention ~137 vs ~142 µs); at TP2 the comm term moves from ~18 µs (2
  XCCL calls) to ~7.5 µs per layer.

## Read order

1. [references/resident-grid-and-handoffs.md](references/resident-grid-and-handoffs.md) — grid,
   signal/wait, epoch, fence semantics, what each sync costs, the traps that cost days.
2. [references/dataflow-and-overlap.md](references/dataflow-and-overlap.md) — stage plan, row
   ownership/PRT, preload-after-signal, attention split, MoE inside the card, GRF/SLM layout.
3. [references/measurement-and-roofline.md](references/measurement-and-roofline.md) — layout
   sampling, unprofiled timing, in-kernel stamps, layer roofline with a comm term.
4. [references/toolchain-and-integration-traps.md](references/toolchain-and-integration-traps.md)
   — IGC miscompiles, code-layout sensitivity, Level Zero copy-through-lock, framework hooks.
5. [references/batched-and-spec-decode.md](references/batched-and-spec-decode.md) — 2/4/8 rows,
   spec-decode verify (requests × tokens), MTP prologue and draft extend, vocabulary-parallel
   candidates, why the gain shrinks with rows and with k.
6. [references/case-qwen36-tp2-b70.md](references/case-qwen36-tp2-b70.md) — adopted steps with
   numbers, falsified ideas with their base.
7. [references/case-qwen38-tp4-int4-awq.md](references/case-qwen38-tp4-int4-awq.md) — a second
   family built on this pattern (GDN/QSA/PLE/HC + MoE, TP4, INT4 SYM / AWQ): what reproduced, what
   differed (two-stage TP4 all-reduce, prefetch in the all-reduce wait, re-splitting at M > 1),
   integration and ISA gates. Untuned: read as observations.
8. [references/framework-weight-layouts.md](references/framework-weight-layouts.md) — weights shared
   with the framework: an in-place relayout (Layout-B MoE experts) under cached pointers gave fluent
   garbage; prepare-hook + stride checks; reading Layout-B with u8 VNNI 2D block loads into the same
   registers; whole-64-B-line tiling (+10.5% → within ±2.6% of the old layout).
9. [references/case-minicpm5-2b-whole-step-b70.md](references/case-minicpm5-2b-whole-step-b70.md) — the
   single-card whole-step case: stage plan, where the time goes, ceiling check, adopted steps,
   negative results with their base, and traps (stage-combined spill, gathered UC loads, pageable
   readback, compressed BW probes).

## Top rules (evidence level in brackets: trap = root-caused, rule = reproduced, obs = seen once)

1. **Preload the next stage's weights into registers after `signal()` and before `wait_for()`.**
   A release fence waits for the thread's outstanding loads, so a preload issued before the signal
   delays the hand-off instead of hiding it. Same reason: use an SLM-only barrier (`wg_bar`) where
   no global ordering is needed — `group_barrier` waits for loads in flight. [trap; the win
   reproduced at TP1 (o_proj, 305 → 290 µs) and TP2 (PRT / MOE2 preloads); the same rule is
   written into the second family's TP4 all-reduce ("release fences must not wait on future
   weight loads"); third case: an L2 prefetch of the next stage's first rows issued inside the hand-off
   (after arrive, before the poll) gave −0.23 ms / token on the single-card whole-step kernel, while the
   same prefetch at stage start or in the GEMV loop was equal or slower]
2. **Make the all-reduce's row ownership the next stage's split** (PRT): after AR #1 each WG owns
   its 64 residual rows and immediately computes residual add, the sum of squares and the
   router/shared-expert partial dots on those rows with the RMSNorm scale deferred (it is a scalar
   applied after the fixed-order reduction). One hand-off replaces gather → norm → GEMV.
   [obs: one design, −5.1 µs at TP2; kept in every later kernel. Counter-example on another base:
   deferring the RMSNorm scale *inside the DOWN pass* of the TP4 INT4 kernel, under a strict FP16
   rounding contract, grew the feedback work 64.8× and spilled: +36.3 µs GDN / +26.0 µs QSA per
   layer (`../sycl-persistent-decode-layer/references/grid-barrier-and-phases.md` §3). Defer the
   scale only where it is one scalar applied after an existing reduction.]
3. **Every value read by every work-item (epoch, tags) is an L1-uncached plain load, never an
   atomic load** (atomic load = RMW, serializes ~1024 threads: 6–10 µs fake "dispatch ramp").
   No global ticket counter shared by all sub-groups (+20–38 µs). [trap; the epoch fix
   reproduced in the attn and GDN layers; the second family polls with L1-uncached loads too and
   gates it in the final ISA]
4. **Rank-bitwise-identical math**: fixed-order reductions everywhere (router, top-k, all-reduce
   as rank0 + rank1 on both ranks), so both ranks pick the same experts. [rule: tested bitwise
   in every TP2 kernel of #685]
5. **Device-side epoch instead of a per-step host argument** → the launch can be captured in a
   graph; counters monotonic, compared as signed differences (wrap-safe). [rule: vLLM and SGLang
   graph capture; second family at TP4]
6. **A/B within ±3 µs is noise unless sampled over code layouts**; profiled (stamped) builds move
   fences and caches — decide on unprofiled builds. [rule: seen in TP1, TP2 and batched kernels]
7. Attention at decode is compute-bound on XVE at long context (fp16 KV, GQA 8:1) → DPAS for QK^T
   and PV [obs: TP1, 208 → 135 µs]; a GEMV at M=1 is memory-bound → keep it on XVE (DPAS GEMV
   37.7 vs 35.5 µs, obs at TP1). Counter-example by M: the 2/4/8-row kernels run every GEMV as DPAS
   ([batched-and-spec-decode.md](references/batched-and-spec-decode.md)).
8. **Own the layout of every tensor you share with the framework.** Another kernel library may
   relayout it in place and keep the `data_ptr()` (sgl-kernel-xpu #643: Xe2 MoE experts to
   Layout-B at the first `fused_experts` call) — the megakernel then reads wrong bytes with no
   error (issue #669: GSM8K 196/200 → 1/200). Call the library's prepare hook before taking
   pointers and check all strides, not `is_contiguous()`
   ([framework-weight-layouts.md](references/framework-weight-layouts.md)). [trap; root-caused,
   fixed and re-measured at TP2]

## Assets

| file | what |
|---|---|
| [assets/handoff.hpp](assets/handoff.hpp) | `signal` / `wait_for` / `wg_bar` / `uc_load32` with the reasons inline (from #685, Apache-2.0) |
| [assets/sync_cost_probe.cpp](assets/sync_cost_probe.cpp) | cost of N hand-offs in one 32-WG resident launch |
| `build.sh`, `run.sh`, `reproduce.sh` | build from this directory; `reproduce.sh` prints the probe numbers |
| [assets/layout_b/](assets/layout_b/README.md) | Layout-B fp8 weight loads (`ld_kcols` / `2` / `4`), their byte-truth check, the [N][K] vs Layout-B bandwidth probe; own `build.sh` / `run.sh` |
| [assets/case_minicpm5_2b_whole_step/](assets/case_minicpm5_2b_whole_step/README.md) | the single-card whole-step kernel (M7), its standalone prototype with CPU check, the engine entry, `tools/spill.sh` (real spill from the ISA); own `build.sh` / `run.sh` / `reproduce.sh` |

Measured on (2026-11-22, local 2×B70 box, oneAPI 2026.1, card 0, clock not locked):
`nsync=0` 4.30 / 4.51 µs, `nsync=100` 62.75 / 80.79 µs per launch (two runs) → **~0.6–0.8 µs
per hand-off when all WGs arrive together** (an earlier measurement on the same box, 2026-10-23,
gave ~0.33 µs). In a real kernel each hand-off additionally absorbs the slowest WG of the
previous stage: profiled last-arrive → first-leave was 1.4–2.3 µs per sync.

The full kernels are not copied here (≈6K lines, need real weights); read them in #685.

## Related skills

- [`../in-kernel-p2p-allreduce/`](../in-kernel-p2p-allreduce/SKILL.md) — the TP2 mailbox protocol.
- The second family's skills: see "Megakernel family: where to look" above.
- [`../moe-kernels/`](../moe-kernels/SKILL.md), [`../gla-gdn-linear-attention/`](../gla-gdn-linear-attention/SKILL.md),
  [`../sdp-xmx-dpas-patterns/`](../sdp-xmx-dpas-patterns/SKILL.md) — the per-op building blocks.
- `skills/HW/bmg-b70/SKILL.md` — BW reference (use incompressible data), P2P numbers.
- `workflow/tools/roofline_calc.py` op_kind `decoder_layer_decode` — whole-layer byte roofline.
