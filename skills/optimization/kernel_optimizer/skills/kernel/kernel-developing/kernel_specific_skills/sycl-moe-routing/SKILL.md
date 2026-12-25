---
name: sycl-moe-routing
description: Fused MoE router sigmoid + correction bias + top-K + renormalize (E = 160, top-16, fp16 logits) in plain SYCL, one sub-group per token with the expert row spread over the lanes and sub-group butterfly argmax per round. The SYCL counterpart of the ESIMD moe-routing kernel. Use when writing or porting a sigmoid-scored MoE router.
---

# SYCL fused sigmoid + top-K MoE routing

ESIMD counterpart: [`moe-kernels/moe-routing`](../moe-kernels/moe-routing/SKILL.md) (one thread per token, 16 rounds
of `hmax32` over 5 x 32 experts). Internal platform notes: `an internal-only file`. For softmax scoring
over power-of-two expert counts see [`sycl-topk-softmax`](../sycl-topk-softmax/SKILL.md).

## Kernel (`assets/moe_routing_bench.cpp`, `sg_route`)

- One sub-group (16 lanes) per token, 8 tokens per work-group. Lane L owns experts L, L+16, ..., L+144 (10 values in
  registers): `sigmoid(x) + bias[e]` in fp32.
- 16 rounds: lane-local argmax over its 10 values, then a 4-step `permute_group_by_xor` butterfly on (value, index)
  with the lower index winning ties; the owning lane sets the winner to -inf. Lane k keeps round k's (value, id), so
  the final store is one coalesced 16-wide write of weights and ids per token.
- Renormalize by the sum of the 16 selected values (as the ESIMD kernel: the selected values include the bias).
- No SLM, no barriers; the row is read once (320 B per token).

Why it beats the ESIMD kernel: the ESIMD version runs one token per thread and spends each round on five 32-wide
tree reductions plus a serial find-and-mask; here each round is 9 compares per lane and 4 shuffles, and 16 tokens'
worth of lanes share the work.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
