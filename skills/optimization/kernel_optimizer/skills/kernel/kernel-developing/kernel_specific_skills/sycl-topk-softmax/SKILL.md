---
name: sycl-topk-softmax
description: Fused MoE router softmax (or sigmoid) + top-K + renormalize in plain SYCL, one row (token) per group of lanes with the whole expert row in registers -- the vLLM XPU `topk_softmax` kernel. The SYCL counterpart of intel-esimd-topk-softmax. Use for router top-K over 1..576 experts, fp32/bf16/fp16 logits.
---

# SYCL fused softmax + top-K (MoE router)

ESIMD counterpart: [`intel-esimd-topk-softmax`](../intel-esimd-topk-softmax/SKILL.md). Internal platform notes:
`an internal-only file`.

## Kernel (`assets/vllm_xpu_topk.cpp`, class `TopKGating`)

- Compile-time `NUM_EXPERTS`; `THREADS_PER_ROW = NUM_EXPERTS / VPT` lanes share one row, so a 32-lane sub-group holds
  `ROWS_PER_WARP` rows and a 4-sub-group work-group `4 * ROWS_PER_WARP` rows. No SLM, no barrier.
- Each lane loads its `VPT` values with `BYTES_PER_LDG` (16 B for power-of-two expert counts, `2 * sizeof(T)` for
  multiples of 64) vector loads, all before any math.
- Softmax: lane max -> butterfly (`permute_group_by_xor`) max over the `THREADS_PER_ROW` lanes -> exp / sum the same way.
- Top-K: K rounds of (lane-local argmax -> butterfly argmax with index tie-break -> the owner lane clears the winner);
  optional bias only for selection (the stored weight is the unbiased probability), renormalize and
  `routed_scaling_factor` in the epilogue.
- Expert counts that are neither a power of two nor a multiple of 64 fall back to a two-kernel path (`MoeSoftmax` /
  `MoeSigmoid` into a workspace, then `MoeTopK`).

Why it beats the ESIMD template at many tokens: the row lives in a few lanes' registers and the reductions are
sub-group shuffles, so many rows are in flight per sub-group; the ESIMD template uses one thread per row with a
serial heap.

Use from PyTorch: `torch.ops._moe_C.topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize)`
(vLLM XPU build). Standalone use: copy `TopKGating` + `topk_gating_launcher_helper`; the file also includes the
repo's `utils.h` / `dispatch_utils.h` (torch dispatch only).

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
