# Roofline: model-level context and known v1 simplifications

Moved from `skills/optimization/kernel_optimizer/skills/roofline/SKILL.md`, unchanged; original headings below.

## Model-level context: glue segments, M tiers, avoidable casts

A per-kernel roofline says how close one kernel is to its own peak; whether that kernel should exist at all
depends on M, the tokens per forward of the model step (LAIATH plan nonflop_roofline_1205, H2a):

| Tier | M | What a glue kernel (residual + RMSNorm, rope, SwiGLU, MoE gather, KV write) is |
|---|---|---|
| D | <= 8 (AR decode, small verify) | a **fusion candidate, not a tuning target**: fuse glue with glue (or the whole layer in one mono / mega kernel) to cut launches; a host-submit-bound step (launches x launch cost > 30% of the ideal TPOT) needs graph replay -> small-op fusion -> mega / mono, not a faster small kernel |
| V | 9-64 | glue segments fused among themselves |
| T / P | >= 65 / >= 512 (prefill) | a real kernel: graded on **bandwidth at the fused-floor bytes** (target >= 80%) |

Glue fuses only among itself, never into a GEMM / SDP (output tiles leave the chip, a norm needs full-row
statistics). A glue segment between two GEMMs (residual add -> RMSNorm -> activation quant, silu x mul -> quant)
fused into one kernel counts its boundary tensors once (GEMM output read, next GEMM input write), no intermediates;
the glue bytes stay in the bound at every M.

- A separate f32 -> bf16 cast kernel is avoidable at every M: the producing GEMM / SDP writes bf16 from its
  epilogue. Do not tune a cast kernel; remove it.
- The model-level prefill bound (per chunk: weights re-read per chunk, causal attention with the prefix, glue at the
  fused floor at every M, lm_head once; chunk penalty; clock of the same run, no clock -> factor 0.75 with a warning) is
  the S-311 / xpu skills Roofline single-card rule (`references/achievable-roofline-penalty.md` section 5a,
  `scripts/tier_penalty.py --prefill-model-info`). `roofline_calc.py` already prices chunked-prefill SDP with the
  prefix (`causal_frac = (2 L_eff - Sq + 1) / (2 L_eff)`, i.e. `m (kC + (m + 1) / 2)` query-key pairs).

## Known v1 simplifications (see the script's own docstring for detail)

- A per-layer fused mono contains multi-stage dependencies, preload, partials, sync, and
  communication; single-op shape inference and the `M>=4` heuristic do not fully cover it.
  Model-level and per-stage references must state their separate workload and calibration;
  see [mono roofline accounting](../../kernel/kernel-developing/kernel_specific_skills/sycl-persistent-decode-layer/references/roofline-and-accounting.md).

- FLOPs for matmul-shaped kernels are inferred from `io_buffers` shapes via a
  best-effort M/N/K heuristic -- the Input Contract has no explicit
  axes/M-N-K field yet.
- The `OP_KIND_FORMULAS` registry is hand-modeled per op_kind, not measured or
  derived from a real op decomposition -- treat it as an estimate, same as
  the M/N/K heuristic.
- XMX-side precision scaling for non-fp16/bf16 dtypes hasn't been measured;
  those cases fall back to the (scaled) XVE peak instead.
- The ROI table's two ratio axes (compute:mem, XMX:XVE) don't combine via a
  clean closed form -- a couple of ratio combinations the user's table didn't
  explicitly cover are mapped to the nearest documented neighbor bucket
  (see `_classify_compute_bound`'s docstring in the script).
- No communication term: for a multi-card kernel (e.g. op_kind `decoder_layer_decode` at TP2 with
  in-kernel all-reduces) add it by hand and name the model used — see
  `kernel_specific_skills/in-kernel-p2p-allreduce/references/comm-cost-model.md`.
