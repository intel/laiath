# Greedy candidate exchange for TP-sharded lm_head (SYCL)

Code: `csrc/qwen38/candidate_sycl.cpp` (copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md); opt-in, ABI 2). Replaces all-gathering vocab-sharded
logits for greedy target verify and draft top-1. Rows M ≤ 8, vocab shard ≤ 65535, TP ∈ {1,2,4,8}.

## 1. Local packet: one 32-bit key per (row, block)

- Grid `m × 32 blocks × 256 threads`, SG32; each block scans a contiguous vocab slice.
- Key = `order16(logit) << 16 | (65535 − local_index)` → `max` picks the largest logit, ties to the lower
  token id. `order16`: NaN → 0xffff; ±0 → 0; negative → `~bits`; positive → `bits ^ 0x8000`.
- Masking before the key: padding columns, and stop tokens while `position + 1 < min_tokens` (stop ids
  staged in SLM, ≤128 per request) → masked value `0xfc00` (−inf).
- SG `reduce_over_group(max)` → SLM partial per SG → SG0 reduces; packet `[row][64]` with slots 32..63
  zeroed. Only this packet goes through the collective.

## 2. Device verify / accept

- One 256-thread WG per request, one SG per verify row; each lane reads its block from every rank's
  packet; global key `order << 32 | (0xffffffff − (rank·shard + 65535 − local))`; SG max → winner.
- Thread 0 walks rows in order: write winner, stop at the first draft token that differs from the winner,
  or at a placeholder position (`expanded_pos > 0 && pos − expanded_pos < prefill_len`). Output tokens
  `[B, K+1]` filled with −1 then winners; accepted count per request.
- Draft top-1 is the same reduction without the accept walk (int32 or int64 output).

## 3. Rules

- Only greedy requests take this path (general top-k candidate sampling was not ported); everything else falls back — do
  not let an unsupported request use the greedy shortcut.
- Keep stop / `min_tokens` semantics explicitly (a reference implementation that simply fell back on
  min_tokens did not fit fixed-length benchmarks).
- Capability gate: in-order queue + `architecture == intel_gpu_bmg_g31`; `recordStream` every input.
- Draft sampling graphs must be re-captured when the switch changes; a switch that does not replace an
  already-captured FULL sampling graph measures nothing.
- Validation: 287 independent math cases vs the original rejection sampler, four ranks bitwise on the same
  input, final ISA of the sampling kernels.
- Gain (same service, K3): B1 5.358 → 5.281 ms, B2 7.289 → 7.185 ms (≈1.4%).
