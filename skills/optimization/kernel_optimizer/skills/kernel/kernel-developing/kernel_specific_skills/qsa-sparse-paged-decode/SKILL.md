---
name: qsa-sparse-paged-decode
description: >
  QSA (Qwen3.8-Flash-Next) sparse paged attention for decode and MTP rows (query length 1-4 per request):
  each query row attends to its own 2051 selected tokens (512 indexer blocks x 4 tokens + 3 tail tokens),
  head_dim 256, FP16, packed paged K/V (page 256 or 512, i.e. compressed page 64 or 128), 3 / 6 / 12 query
  heads per rank. Plain-SYCL token-split kernel (phase 0 per-partial online softmax, phase 1 merge), its vLLM
  op contract, and the prefill QK-DPAS variant of the same entry. Use when implementing, porting, debugging or
  tuning the stage-4 attention of a token-sparse (DSA/QSA) model on Xe2/Xe3, or when vLLM calls
  `sparse_paged_attention_v2` / `sparse_attention_token_split_candidate_v3`.
---

# QSA sparse paged attention: decode / MTP form (token-split SYCL)

Strategy and the prefill / chunk form: [`dsa-qsa-sparse-attention`](../dsa-qsa-sparse-attention/SKILL.md).
The selection this kernel consumes is produced by [`qsa-indexer-selection`](../qsa-indexer-selection/SKILL.md).
Code: `assets/csrc/qwen38/qsa_sycl.cpp` (line numbers below), provider `assets/vllm_xpu_kernels/qwen38_qsa.py`,
origin in `assets/README.md`. Source commits, the vLLM-side PRs and the alternative (internal library) path:
`an internal-only file`.

## 1. What it computes

For each query row r (one row per query token; decode = 1 row per request, MTP target/draft = up to 4-5 rows per
request) and query head h:

```
idx   = logical_indices[r, 0:2051]          # request-relative token ids, -1 = empty slot
req   = token_to_req[r]
page  = block_table[req, idx // P]; off = idx % P        # P = main page size (256 or 512)
K, V  = packed_kv[page, kv(h), off, 0:256], packed_kv[page, kv(h), off, 256:512]
out[r, h] = softmax(q[r, h] . K^T / 16) @ V             # 1/16 = 1/sqrt(256), fp32 math, fp16 out
```

- Torch reference: per row, drop `idx < 0`, gather K/V, `repeat_interleave` over the GQA ratio, softmax, AV
  (the vLLM fallback; same math as the kernel's golden test).
- No causal mask in the kernel. Causality and MTP visibility are already in the indices: the indexer only selects
  tokens below `query_position + 1` of that row (see `qsa-indexer-selection`), so each of the 1-4 rows of a
  request carries its own index row and simply uses the shared `block_table[req]`.
- 2051 slots = 512 blocks x 4 tokens + 3 tail tokens; unused slots are -1. Slot order is the indexer's score
  order, not position order; the kernel does not care.
- Row with all slots empty, invalid request, or invalid page: the token is skipped; a row with no live token
  writes zeros.

Tensor contract (checked in `token_split_attention_v3`, lines 1095-1160; vLLM checks the same before calling):

| Tensor | dtype | Shape / layout |
|---|---|---|
| `q` | fp16 | `[M, H, 256]` contiguous, M = 1..4096, H in {3, 6, 12} |
| `packed_kv` | fp16 | `[pages, KV, P, 512]`, K in columns 0-255, V in 256-511 of the same row; KV = 1 for H = 3 / 6, KV = 2 for H = 12 (6 q heads per KV head) |
| `logical_indices` | int32 | `[M, 2051]` contiguous |
| `block_table` | int32 | `[requests, pages_per_req]` contiguous; may be over-allocated (physical page < `pages` checked on device) |
| `token_to_req` | int32 | `[M]` |
| `output` | fp16 | `[M, H, 256]`, caller-owned, must not alias any input |
| `partials` | fp32 | `[min(M,128), H, 43, 258]` caller-owned scratch (258 = max, sum, 256 accumulators) |

The vLLM K/V cache is one allocation with K and V adjacent per token: `k_cache` / `v_cache` are views
`[pages, P, KV, 256]` with V starting 256 elements after K; the provider re-views it as `packed_kv`
(`_packed_kv`, provider lines 166-190). H = 3 / 6 / 12 are the per-rank head counts of TP8 / TP4 (24 q / 2 kv
model heads, one KV head per rank) and a TP2 Q12/KV2 layout.

## 2. Kernel design

Two launches on the current in-order queue, no host wait between them (`token_split_attention_v3`, lines 1095-1347).

### Phase 0: one work-group per (row, head, partial) (`launch_phase0`, lines 436-770)

- The 2051 slots are cut into `partial_count = ceil(2051 / T)` partials of T slots. T = 64 for M = 1
  (33 partials), 48 for M = 2..127 (43 partials, the scratch size), 256 for M >= 128 (9 partials) unless the
  prefill DPAS path below is taken (env `QWEN38_QSA_PREFILL_TOKENS_PER_PARTIAL` overrides 48/64/128/256 at M >= 128).
- Work-group = 4 sub-groups ("workers"); worker w walks T/4 consecutive slots serially. Sub-group size 32 for
  M = 1, 16 otherwise; each lane owns 256/SG head dims (8 or 16).
- Per token: one sub-group block load (`group_load`, striped) of the 512 B K row and one of the 512 B V row,
  FP32 dot by lane FMAs + `reduce_over_group`, score x 0.0625, online softmax with `native::exp2`
  (running max, denominator, rescale of the 256 accumulators), then `acc = acc * rescale + p * v`. SIMT only, no DPAS.
- Empty / invalid slots cost one index read and a `continue`.
- M = 1 variant (`Prefetch == 2`, SG 32, 16 slots per worker): lane t caches the logical index and physical page of
  the worker's t-th slot once (`select_from_group` broadcasts them later), finds the last live slot with a
  sub-group max, and issues the K/V loads of two tokens before computing either. Read scheduling only; the FP32
  order is the same as the 1-token loop.
- The 4 worker states merge in SLM (4 x 258 floats) by worker 0 (max over live workers, exp2 rescale), which
  writes the partial `(max, sum, acc[256])` to `partials[r][h][p]`.
- Misaligned `q` / `packed_kv` (not 4-byte aligned) uses scalar loads instead of block loads (`BlockRead = false`).
- Each query head is its own work-group: the 3 or 6 heads that share a KV head each load the same K/V rows (the
  repeats hit cache). The decode path does not share one KV load across the GQA group in registers.

### Phase 1: merge (`launch_phase1_columns` / `launch_phase1`, lines 772-883)

- One 64-lane work-group per (row, head, column tile). Lane p < partial_count reads partial p's max and sum;
  work-group max and sum reductions give the global max and denominator; per-partial weights `exp(m_p - m)` go to
  SLM; partials with sum 0 are excluded.
- Each lane accumulates Columns/64 output columns over all partials, multiplies by 1/denominator (0 if no live
  token), writes fp16.
- Column tile: whole-call M = 1 uses 64 columns (4 work-groups per head) with 4 partials loaded before
  accumulation; M > 1 uses 256 columns. Env `VLLM_XPU_QWEN38_QSA_M1_MERGE_TILE=64|128` selects other M = 1
  tiles; the tests check the variants are bit-identical. A one-row tail chunk of a larger call is not M = 1.

### Row chunking and scratch

Rows run in chunks of 128 (one phase 0 + phase 1 pair per chunk), reusing the `[min(M,128), H, 43, 258]`
scratch; in-order queue ordering is the only fence. The provider keeps the scratch per (device, stream, rows, H)
and vLLM keeps it per stream as well, so CUDA-graph / XPU-graph replay sees fixed buffers.

### Prefill variant in the same entry (`launch_prefill_qk_dpas_phase0`, lines 249-434)

Taken only when M >= 128, H = 6, aligned pointers, device architecture `intel_gpu_bmg_g31`, and
`QWEN38_QSA_PREFILL_QK_DPAS` unset or `1`: one sub-group per (row, partial, 3-head group), T = 48, 16-token tiles.
QK^T uses `XE_DPAS_TT<4, float, half>` with the 3 heads (+1 zero row) on M and 16 tokens on N; per-head online
softmax over the tile with sub-group reductions (an all-empty tile is skipped and adds no mass); PV stays SIMT with
each V row loaded once and shared by the 3 heads. Phase 1 is unchanged. For the general prefill / chunk strategy
use `dsa-qsa-sparse-attention`.

## 3. How vLLM calls it

The model's QSA attention layer runs, per forward: indexer -> `[num_tokens, 2051]` selection into a persistent
top-k buffer, K/V cache update, then `qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
block_table, token_to_req, out)` on the first `num_mapped_tokens` rows. Dispatch in that wrapper:

1. Native only if `q` is fp16 on XPU with shape `[M, 3|6|12, 256]` and main page 256 or 512, the packed K/V
   strides match and V starts 256 elements after K; otherwise (bf16, other shapes, `VLLM_XPU_DISABLE_NATIVE_QSA`)
   it falls back to the torch reference.
2. Token-split candidate (M <= 128, page 256, or page 512 when the provider advertises
   `qsa_token_split_candidate_page512`): `sparse_attention_token_split_candidate_v3` (H = 3) or `_q6_v1` (H = 6)
   with args `(q, packed_kv, logical_indices, block_table, token_to_req, page_size, out, partials)`.
3. Otherwise `sparse_paged_attention_v2` / `_q6_v1` / `_q12_v1` with
   `(q, k_cache, v_cache, logical_indices, block_table, token_to_req, page_size, out)`; the provider allocates the
   scratch and calls the same `token_split_attention_v3`. Above `qsa_sycl_attention_max_rows` (4096) the wrapper
   slices rows and keeps the global request / page metadata.

The main page size must equal compressed page x 4 (the vLLM layer checks it): page 256 pairs with the indexer's
compressed page 64, page 512 with 128. Env knobs on the vLLM side: `VLLM_XPU_DISABLE_QWEN38_QSA_TOKEN_SPLIT_NATIVE`;
`VLLM_XPU_ENABLE_QWEN38_QSA_TOKEN_SPLIT_FUSED` (H = 3, page 256) selects a single-launch
`sparse_attention_token_split_candidate_v4` (in-kernel atomic / spin merge with ready counters) that only the
ESIMD provider exports, not this SYCL one; the vLLM source comments say it is slower at M = 1 and M > 1 for the
production geometry, so the two-launch v3 is the default.

## 4. Correctness and performance notes from the sources

- Tests compare the output with an independent golden at `atol = rtol = 4e-3` (rows, heads 3/6/12, page 256/512,
  unaligned cache, mixed block tables, non-default stream, graph replay with an over-allocated page table) and the
  M = 1 merge-tile variants bit for bit. The source commit reports 170 QSA tests, 1296 full outputs bit-identical
  including live partials, 12 independent math references and 128 two-graph replays (not rerun here).
- All scratch is caller-owned and stream-keyed; the C++ entry never allocates, never synchronizes the host, and
  records every tensor on the stream before the first submit, so an exception after a submit cannot recycle live
  memory.
- No kernel-level timing for this SYCL kernel is stated in the sources. Internal platform numbers of the alternative library path:
  `an internal-only file` (row "QSA stage 4"). A separate DPAS
  decode kernel for the same contract, with the GQA heads on M (built and measured on the internal platform, same file, "QSA decode
  (stage 4) on DPAS"): `an internal-only file`.

### Own DPAS decode kernel: what mattered (generic lessons)

- Issue K/V row loads as wide vector loads into distinct registers; a load pattern that lands in one reused temp and is
  copied out serialises every load on its completion (the profile shows load-scoreboard stalls dominating, XVE idle).
- One coalesced 512 B message per gathered row (lane L holds d 16L..16L+15), scores as S^T = K . Q^T with Q^T in SLM,
  softmax per lane (one lane per head) - no cross-lane reductions; P goes through SLM into the PV operand layout.
- Size the reader count to roughly one sub-group per vector engine; more readers lower DRAM efficiency on random
  512 B gathers, fewer are latency-bound. Split many heads per KV head into slices in separate work-groups.
- Small batches are bound by the start-up chain (index -> block table -> K row) and the split merge: stage the
  block-table row in SLM and merge in the last work-group (atomic ticket) to keep one launch.

With the internal tree present: internal platform numbers and the kernel source are in
`an internal-only file` (QSA sparse paged decode entry).

## 5. Known limits

- FP16 only (bf16 runs the torch fallback); head_dim 256 and 2051 slots are compile-time; scale 1/16 is
  hard-coded.
- H in {3, 6, 12}, KV in {1, 2} with 6 q heads per KV head; main page 256 or 512; at most 4096 rows per native call.
- The QK-DPAS path is prefill-only and gated on one device architecture; decode / MTP is SIMT.
- GQA heads re-read the same K/V (per-head work-groups); the structural head reuse recommended in
  `dsa-qsa-sparse-attention` section 2 is not used in this decode kernel.
- Requires an in-order current stream (checked).

## Related skills

| Skill | Relation |
|---|---|
| [`qsa-indexer-selection`](../qsa-indexer-selection/SKILL.md) | produces `logical_indices` (score, top-512 blocks, expand to 2051 tokens) |
| [`dsa-qsa-sparse-attention`](../dsa-qsa-sparse-attention/SKILL.md) | strategy, prefill / chunk kernel, DPAS layout for the GQA group |
| [`sdp-paged-decode-prefill-cascade`](../sdp-paged-decode-prefill-cascade/SKILL.md) | dense paged decode, split-K merge patterns |
| [`sdp-hd256`](../sdp-hd256/SKILL.md) | dense hd 256 attention on Xe |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
