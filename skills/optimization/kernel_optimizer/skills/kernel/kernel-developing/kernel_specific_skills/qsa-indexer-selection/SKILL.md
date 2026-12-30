---
name: qsa-indexer-selection
description: >
  QSA (Qwen3.8-Flash-Next) indexer selection on Xe2/Xe3: score every visible compressed key block with the
  4-head, d=128 ReLU-sum MQA score (sum_h ReLU(q_h . k) / sqrt(128), fp32), keep the top 512 blocks, expand them
  to the 2051-slot token list the sparse attention consumes. Plain-SYCL `select_paged_tokens_v2` (paged
  compressed-key cache, compressed page 64 or 128, M = 1..4096 query rows): partitioned scoring with an SLM bitonic
  top-512, multi-launch merge, the M = 1 split / fold path, the 4-token mean-pool compression that feeds it, and
  the vLLM op contract (`qsa_select_paged_tokens_v2`; the unfused scoring form is `qsa_mqa_paged`). Use when
  implementing, porting or tuning the indexer / top-k stage of a DSA/QSA model for decode, MTP or prefill.
---

# QSA indexer: paged ReLU-sum scoring + top-512 + token expansion (SYCL)

Consumer of the output: [`qsa-sparse-paged-decode`](../qsa-sparse-paged-decode/SKILL.md). Inside a decode
megakernel (one row, the selection runs on 32 resident WGs): redundant per-WG radix select with the first
histogram built during scoring at 32K, and a **distributed select without grid barriers** (tagged per-WG
suffix counts, 7.7 / 8.7 µs for 32K / 64K keys on one B70) for long context — see
[`megakernel-decode/references/case-qwen4-indexer-tp2-b70.md`](../megakernel-decode/references/case-qwen4-indexer-tp2-b70.md) §4. Strategy, indexer
semantics and the producer-side design notes: [`dsa-qsa-sparse-attention`](../dsa-qsa-sparse-attention/SKILL.md)
(`references/correctness-traps-and-indexer.md` section 10). Code: the shared asset
[`../qsa-sparse-paged-decode/assets/csrc/qwen38/qsa_sycl.cpp`](../qsa-sparse-paged-decode/assets/csrc/qwen38/qsa_sycl.cpp)
(line numbers below) and the provider `../qsa-sparse-paged-decode/assets/vllm_xpu_kernels/qwen38_qsa.py`. Source
commits and the alternative (internal library) path:
`an internal-only file`.

## 1. What it computes

Per query row r (one row per query token; decode, MTP target / draft rows and prefill rows are all just rows):

```
req      = token_to_req[r];  seq = sequence_lengths[req];  vis = query_positions[r] + 1
nblocks  = min(vis, seq) // 4                              # only complete 4-token blocks
score[b] = sum_{h<4} max(q[r,h,:] . Kc[b,:], 0) / sqrt(128)  for b < nblocks   (fp32)
Kc[b]    = compressed_key_cache[page_table[req, b // Pc], b % Pc, 0, :]        # Pc = 64 or 128
top      = 512 blocks with the highest score, ties -> lower block id, in descending order
out[r, 4*i + j] = 4*top[i] + j          (j < 4; -1 if the token >= seq)
tail     = the (vis % 4) newest tokens of the incomplete block, always selected:
           at slots 4*nsel .. if nsel = min(nblocks, 512) < 512, else at slots 2048..2050
all other slots = -1                                       # out: int32 [M, 2051]
```

- No per-head weights; the score is final (no softmax), which is what lets top-k fuse into the score pass.
- With nblocks <= 512 every block is selected: the row becomes dense attention over its visible tokens.
- Causality per row comes from `query_positions`: each of the 1-4 MTP rows of a request selects only below its own
  position, so the attention kernel needs no mask.
- The scores are not written out. The unfused scoring form (`qsa_mqa_paged`, the vLLM torch reference and the
  alternative library op) returns fp32 logits `[M, pages*Pc]` (-inf past the visible range) plus the visible
  block counts, and a separate top-k + expand step builds the same 2051-slot list (`expand_qsa_block_indices_cuda`:
  blocks x 4, tail appended, valid entries stably moved to the front).

Compressed keys (`group_compress_v2` / `launch_compress`, lines 148-247): each compressed row is the fp32 mean
of 4 consecutive raw indexer keys (d = 128, fp16 or bf16), positions `p-3 .. p`; keys from earlier chunks come from a
per-request ring buffer. The indexer query is the projected indexer q after RMS norm (Gemma weight + 1) and
RoPE on 64 of the 128 dims; on the SYCL provider `q_norm_rope_select_v1` runs that preprocessing and then this
selection as two submits of one call.

Tensor contract (`select_paged_tokens_v2`, lines 2052-2149):

| Tensor | dtype | Shape |
|---|---|---|
| `q` | fp16 | `[M, 4, 128]` contiguous, M = 1..4096 (already normalized + RoPE) |
| `compressed_key_cache` | fp16 | `[pages, Pc, 1, 128]`, Pc in {64, 128}, stride(3) = 1, row stride >= 128 (a padded packed key + position row is allowed; vLLM passes a contiguous cache) |
| `page_table` | int32 | `[requests, pages_per_req]` contiguous |
| `token_to_req` / `query_positions` / `sequence_lengths` | int32 / int64 / int32 | `[M]` / `[M]` / `[requests]` |
| `max_seq_len` | host int | trusted host bound, 0 < L <= 256000 and <= `pages_per_req * Pc * 4`; drives dispatch, no device read |
| `out` | int32 | `[M, 2051]`, caller-owned |
| `scores_a, indices_a, scores_b, indices_b` | fp32 / int32 | each `[S, 32, 512]`, S = min(M, 32), or 128 when M >= 128 and L >= 4096; ping-pong scratch, S is also the row chunk |

## 2. Kernel design

Constants (lines 1352-1360): 4 heads x 128 dims, 512 top blocks, 1024 SLM sort slots, 1024-lane work-groups of 32-lane
sub-groups, 32 partitions. A 32-lane sub-group covers 128 dims as 4 fragments of 32 lanes; the 4 head dots are
lane FMAs plus one `reduce_over_group` each. No DPAS (one compressed key row is only 256 B and the whole score is
4 x 128 MACs per block).

Dispatch by M and the host bound L (lines 2170-2189, launches 2309-2380):

| Case | Partitions | Launches | Path |
|---|---|---|---|
| M = 1, L <= 2048 ("short") | 4, power-of-two blocks per partition | phase 0 + 2 merges | sort size shrinks to the next power of two of the live count |
| M = 1, 2048 < L < 4096 | 1 | 1 | phase 0 writes the expanded output directly |
| M = 1, L >= 4096 (blocks per partition <= 2048) | 32 | split score + phase 0 (split) + fold x4 + fold x8 | below |
| M > 1, L < 4096 | 1 | 1 per row chunk | phase 0 |
| M > 1, L >= 4096 | 32 | phase 0 + 5 merges per row chunk | phase 0 / merge |

### Phase 0 (`launch_selection_phase0`, lines 1640-1932)

- One 1024-lane work-group per (row, partition). The indexer q (4 x 128 fp16) is staged in SLM; partitions that lie
  completely past the visible range write -inf / -1 sentinels and exit.
- Blocks of the partition are processed 512 at a time: each of the 32 sub-groups scores one block per step (page
  table lookup, 128-dim load, 4 dots, ReLU, head sum, x 1/sqrt(128)) into SLM slots 512..1023; invalid or
  invisible blocks get -inf / -1.
- A bitonic sort in SLM over the 1024 slots (running top 512 in slots 0..511 + the new 512; the first chunk sorts
  only its 512) orders by score, ties by lower id; the best 512 are copied back to slots 0..511.
- One partition: the 512 lanes write the expanded 2051-slot row (blocks x 4 + tail) directly. Several: the sorted
  top 512 go to the scratch row `[row, partition, 0:512]`.
- M = 1 is "bounded": the work-group recomputes blocks per partition on the device from the live visible length,
  so a graph captured with a large L scans only live blocks and keeps the same topology. M > 1 uses the host
  partitioning and scans up to L (invisible blocks masked).

### Merge (`launch_selection_merge`, lines 1934-2049)

Per (row, pair) a 512-lane work-group loads list A and list B reversed (a bitonic sequence), runs the 10-stage
bitonic merge in SLM and keeps the top 512; 32 -> 16 -> 8 -> 4 -> 2 -> 1 lists, ping-ponging between the a / b
scratch. The last merge writes the expanded output. The bounded (M = 1) variant skips the merge when the right
list lies past the visible range.

### M = 1 long-context split path (lines 1362-1638 and the split branch of phase 0)

1. `launch_selection_split_score`: 256 work-groups x 8 sub-groups (32 lanes) = 2048 scoring sub-groups, the indexer q
   held in registers; sub-group t scores blocks t, t + 2048, ...; raw scores go into the four `[32, 512]` scratch
   arrays used as one 65536-entry score array (chunk c of each partition in buffer c, the int32 buffers via
   `bit_cast`).
2. Phase 0 with `Split = true`: per partition, read up to 4 x 512 raw scores and keep the top 512 with
   `hybrid_float_top` (bitonic network with compile-time strides; strides < 32 use `permute_group_by_xor` register
   shuffles, larger strides go through two SLM banks).
3. `launch_selection_fold<4>` (8 work-groups) then `launch_selection_fold<8, Final>` (1 work-group): merge-path
   merge of sorted lists. Each score/index pair is packed into one 64-bit key
   `(float_bits(score) << 32) | (UINT32_MAX - index)` (valid because scores are >= 0 after ReLU; key 0 = empty), so
   a single unsigned compare gives "higher score, then lower index"; each output rank finds its split point by
   binary search (co-rank) in SLM. The final fold writes the expanded output.

## 3. How vLLM calls it

The model's indexer calls `qsa_select_paged_tokens(q, k_cache, page_table, token_to_req, query_positions,
sequence_lengths, token_topk=2048, compress_ratio=4, out, max_seq_len=L)`:

1. Native only if `q` is fp16 `[M, 4, 128]` on XPU, top-k 2048, ratio 4, compressed page 64 or 128, contiguous
   cache, and `out` int32 `[M, 2051]` aliases no input; else the torch fallback (streaming top-k over bounded
   chunks of scores + `expand_qsa_block_indices_cuda`). `VLLM_XPU_DISABLE_NATIVE_QSA` /
   `VLLM_XPU_DISABLE_QWEN38_QSA_SELECTION_NATIVE` force the fallback.
2. Provider op `qsa_select_paged_tokens_v2(q, k_cache, page_table, token_to_req, query_positions, sequence_lengths,
   token_topk, compress_ratio, compressed_page_size, out, *, max_seq_len)` (provider lines 133-163) adds the
   per-stream scratch and calls `select_paged_tokens_v2`. Above `qsa_sycl_selection_max_rows` (4096) the vLLM
   wrapper slices rows.
3. The ESIMD provider exposes extra long-context ops (`qsa_select_paged_tokens_parallel_v1`,
   `qsa_q_norm_rope_select_parallel_v1`, `qsa_select_paged_tokens_local_v1`) behind
   `VLLM_XPU_QWEN38_QSA_PARALLEL_SELECT` / `..._LOCAL_SELECT`; the SYCL provider does not export them, its
   partitioning is inside `select_paged_tokens_v2`.

Page sizes: compressed page Pc x 4 must equal the main attention page (64 <-> 256, 128 <-> 512).

## 4. Correctness and performance notes from the sources

- Tests require the selection to match the golden exactly (`atol = rtol = 0`) for M = 1..prefill sizes, page 64
  and 128, wide scratch, exact ties (lower id first) and the tail; for random inputs with near-ties only the set
  membership and the tail are checked, because a different FP32 reduction tree may reorder near-equal blocks.
- All scratch is caller-owned and reused per stream; the entry checks alias freedom of every output / scratch pair,
  requires an in-order stream, never allocates or synchronizes.
- No kernel-level timing for this SYCL kernel is stated in the sources. Internal platform numbers of the alternative library
  scoring op: `an internal-only file` (row "QSA stage 3 indexer").

## 5. Known limits

- FP16 q / compressed keys only; 4 heads x 128, top-k 2048 and ratio 4 are compile-time; scale 1/sqrt(128)
  hard-coded.
- L <= 256000; M <= 4096 per call (rows chunked by the scratch size inside).
- M > 1 work scales with the host bound L, not with the live length; only M = 1 is bounded on the device.
- The split path needs blocks per partition <= 2048 (32 x 2048 blocks = 262144 tokens), which the L <= 256000
  check already guarantees; the 32-partition phase 0 + merge code remains as the M = 1 path if it did not hold.

## Related skills

| Skill | Relation |
|---|---|
| [`qsa-sparse-paged-decode`](../qsa-sparse-paged-decode/SKILL.md) | consumes `out` as `logical_indices` |
| [`dsa-qsa-sparse-attention`](../dsa-qsa-sparse-attention/SKILL.md) | strategy; indexer semantics and producer notes in its references |
| [`intel-esimd-topk`](../intel-esimd-topk/SKILL.md) | ESIMD top-k building blocks, epilogue fusion |
| [`dsa-qsa-sparse-attention/references/prefill-long-context-sparse-b70.md`](../dsa-qsa-sparse-attention/references/prefill-long-context-sparse-b70.md) §3 | an ESIMD prefill score on DPAS (exact bf16 split of the f32 q), B70 timings and tie behaviour |
| [`intel-esimd-topk-runtime`](../intel-esimd-topk-runtime/SKILL.md) | dynamic-K selection |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
