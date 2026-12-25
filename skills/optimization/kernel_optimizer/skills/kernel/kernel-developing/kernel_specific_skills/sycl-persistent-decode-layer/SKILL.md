---
name: sycl-persistent-decode-layer
description: >
  Optimize LLM decode performance of a persistent SYCL mono kernel with one kernel per
  layer. Compare each phase against the actual reference dispatch and the roofline, and
  locate the QKV long tail, FP8 layout, prefetch, attention, in-kernel all-reduce and
  framework input copies. Covers FP16/BF16 math boundaries, full ISA, L0/L1/milestone E2E
  selection, and conditional failure lessons. Keeps the TP4 INT4 historical measurements
  and the TP1/TP2 FP8 lessons from session 4/6. Use for M1 mono optimization and
  performance attribution. For multirow/MTP, see the companion skill.
---

# Persistent per-layer decode kernel (mono)

> Part of the decode-megakernel family; start at [`megakernel-decode`](../megakernel-decode/SKILL.md) (design, rules, TP2 and TP4 cases, family map). This skill: M=1 campaign of the second family.

Read the [mono optimization workflow](references/mono-optimization-workflow.md) first. Proceed
from the actual dispatch, the working set and the user's current goal. Do not make every change
from a historical config or the reference code the default directly.

## Historical result: B70 TP4 INT4, not an upper bound for other models

| | TPOT (B1, 1024 in / 512 out, FULL graph) | of roofline (c) = 5.803 ms |
|---|---:|---:|
| start of the M=1 campaign | 9.466 ms | 61.3% |
| final installed | **9.015 ms** | **64.4%** |
| Qwen3.6-35B reference mono kernel (TP2, FP8, 40 layers), same roofline method | 5.29 ms | ~70.8% (67.7–73.9% depending on its AR proxy) |

Step budget of the final version (same service): decoder span 8.107 ms, outside-decoder 0.908 ms
(logits 0.570). Residual "weights + compute" ≈ 6.33 ms for 2.149 GB of decoder bytes ≈ 340 GB/s.

## Read in this order

1. [Mono optimization workflow](references/mono-optimization-workflow.md) — phase gaps and tiered
   selection. Read [FP8 dataflow/layout](references/fp8-dataflow-and-layout.md) and
   [math/sync contract](references/mono-correctness-contract.md) according to the bottleneck.
   Use [evidence and corrections to old lessons](references/mono-evidence-and-corrections.md) to check the scope of applicability.
2. This file — the structure and numbers below come from the historical TP4 INT4 campaign.
3. [`references/grid-barrier-and-phases.md`](references/grid-barrier-and-phases.md) — barrier cost,
   counting, why removing barriers usually loses.
4. [`references/in-kernel-allreduce.md`](references/in-kernel-allreduce.md) — P2P AR protocols,
   fan-out law (4/28/66 µs), layout, packing, DEVICE_LOST.
5. [`references/int4-gemv-phases.md`](references/int4-gemv-phases.md) — INT4 unpack, scale cost,
   accumulation order.
6. [`references/roofline-and-accounting.md`](references/roofline-and-accounting.md) — (a)/(b)/(c)
   roofline, residual budget, gate sequence.
7. [`references/attempt-log.md`](references/attempt-log.md) — every adopted and rejected idea.

Generic SIMT rules used throughout: `../../kernel_basic_skills/sycl-simt-codegen/`.
The TP2 FP8 design this family was modelled on (rules, case, assets):
[`../megakernel-decode/`](../megakernel-decode/SKILL.md) and
[`../in-kernel-p2p-allreduce/`](../in-kernel-p2p-allreduce/SKILL.md); the later TP4 INT4/AWQ releases are
summarised from that side in `../megakernel-decode/references/case-qwen38-tp4-int4-awq.md`.
Measurement method: `../../kernel_basic_skills/hw-profile-and-asm-analysis/references/sycl-cold-measurement-traps.md`.

## Historical TP4 INT4 structure (the specific grid/GRF/protocol are not general defaults)

1. One kernel launch per layer (48/step); 32 WGs, all resident; GDN layers 1024 thr / 128 GRF,
   sparse-attention layers 512 thr / 256 GRF.
2. Phases separated by a 32-WG grid barrier (epoch counter, L1-UC polling, bounded + health);
   717 barriers/step (GDN 13, PLE-GDN 22, QSA 20 per layer).
3. Each WG owns fixed output rows of each GEMV; activations needed by all WGs go through global.
4. INT4 group128 weights, magic-number unpack, FP32 accumulation, FP16 outputs.
5. Two all-reduces per layer inside the kernel (attention out, MoE out) over P2P mailboxes:
   GDN two-hop 15.2 µs, QSA canonical one-shot 8.6 µs.
6. Next-layer weights are prefetched while waiting on the all-reduce.
7. MoE: router + topk, routed UP (10 experts), DOWN; shared expert overlapped with topk.
8. Graph-captured; metadata via device buffers, no host sync inside a step.

## Rules that cost the most to learn

1. **Gains come from bytes in flight, not from fewer instructions** (`sycl-simt-codegen` rule 1):
   +25% BW on routed UP by issuing a 512 B/SG bank before consuming (−0.126 ms E2E).
2. **A locally faster change must be validated in the normal full layer** — the four historical
   exploration lines went 0/4, 0/18, 0/11, 0/4. This does not mean every new layout is useless.
   Use a full-layer Graph comparison with a matching working set, and re-check E2E at milestones.
3. **The historical pure barrier cost was about 0.6 µs, and removal experiments failed on that
   baseline** (+0.7 … +105 µs). Correction (2026-11-16): this does not imply that no tail barrier
   can be removed; see the math/sync contract.
4. **A multi-peer one-shot P2P all-reduce scales superlinearly with fan-out**: 1/2/3 peers =
   4/28/66 µs on 4×B70; a TP2 design does not transfer to TP4.
5. **Pick the AR protocol per layer type** (two-hop for GDN, one-shot for QSA) and validate in the
   integrated kernel: a standalone-faster AR (11.2 vs 18.7 µs) was +0.85 ms E2E integrated.
6. **Partial-lane communication sub-groups risk DEVICE_LOST** — pad to full SGs.
7. **Pack live work into the first wave**: moving empty attention partitions out of wave 1 gave
   −10.5 µs/layer cold and, with a front-end fix, −61.9 µs/step.

## Beyond M=1

Batch M2–8 and MTP verify/draft on the same kernel family (row-serial M1 code, front/tail split around
the library collective, candidate sampling, first-draft row pruning):
[`../sycl-persistent-decode-multirow-mtp/`](../sycl-persistent-decode-multirow-mtp/SKILL.md).

## Costs that need re-evaluation

- Calibrate multi-peer AR against the actual TP, protocol, payload, residency and Graph. Historical
  numbers are not hardware lower bounds.
- **Superseded (2026-11-16)**: "SIMT cannot double-buffer, ESIMD is required". Judge by the actual
  full ISA and the normal-layer gain; see FP8 dataflow/layout. The old pipelining failures stay in
  the attempt log.
