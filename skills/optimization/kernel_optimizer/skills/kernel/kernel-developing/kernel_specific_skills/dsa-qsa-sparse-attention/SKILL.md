---
name: dsa-qsa-sparse-attention
description: >
  Strategy for consuming per-query TOKEN-level sparse selections (the DSA/QSA
  family: DeepSeek Sparse Attention; Qwen3.8-Flash-Next QSA shipped 2026-08 -
  2048-token budget per query delivered as 512 pooled 4-token runs) as an
  executed sparse SDP on Intel Xe2/Xe3 (SYCL ESIMD / DPAS). Covers prefill,
  chunk prefill, decode, AND speculative decode; the GQA-ratio>4
  precondition; why the kernel is decisively memory-bound at every sparsity
  level; structural (GQA-group) vs statistical (W-gated block-union) reuse;
  the sort-and-coalesce execution form that avoids Xe's varying-gather
  penalty; and the DPAS layout for the GQA group (heads-on-M, 12-head
  filling, head_dim half-split). Trigger for: "DSA", "QSA", "token-level
  sparse attention", "top-k token selection SDP", "Qwen3.8", "lightning
  indexer consumption", "sparse SDP strategy", "QSA prefill", "Qwen4".
---

# Consuming token-level sparse selections on Xe2/Xe3 (DSA/QSA family)

Block-sparse selectors like InfLLMv2 produce masks natively - start from
`infllmv2-sparse-attention` for that regime. THIS skill is for when the
selector emits a **per-query token set** (DeepSeek DSA, Qwen3.8-Flash-Next
QSA of 2026-08: budget 2048 tokens per query, delivered as 512 pooled
4-token runs) and the selection unit is finer than a DPAS tile. The two
regimes meet in the union form (Form B below) with block snapping.

Worked case study (in-repo):
`references/qsa-vs-infllmv2-case-study.md` - the dissected shipped
implementation (indexer semantics, SDP execution strategy, spec-decode
indexer sharing) this skill was built from.

Production decode / MTP and indexer kernels (plain SYCL, with code):
[`qsa-sparse-paged-decode`](../qsa-sparse-paged-decode/SKILL.md) (stage-4
sparse paged attention, qlen 1-4 per request) and
[`qsa-indexer-selection`](../qsa-indexer-selection/SKILL.md) (stage-3
ReLU-sum scoring + top-512 + token expansion).

## Scope and precondition

Scope: prefill, chunk prefill, decode, AND speculative decode.

**Short context / paged KV / gated output** (selection ≈ the whole prefix, e.g. a 4K prefill
with a 2048-cell budget): the form is masked dense tiles, and the GQA group reuse below still
applies. Worked case (Qwen4-35B-A3B on B70: regime rule, paging details, FA v1→v2, gated epilogue,
indexer v2, ablations, next lever, how it differs from the pilot below):
[`references/prefill-short-context-paged-b70.md`](references/prefill-short-context-paged-b70.md).

**Precondition: GQA ratio > 4.** The whole strategy rides on the GQA group
filling the DPAS M-tile (structural reuse below). At ratio <= 4 the
amortization thins; at MHA (ratio 1) there is no head dimension to borrow and
per-query selections cannot share an M-tile at all - the strategy collapses.
Modern sparse-attention models are generally > 4 (Qwen3.8: 24q/2kv = 12;
MiniCPM4: 16).

## 1. Compute the arithmetic intensity first: it is decisively memory-bound

Qwen3.8 full-attn layer, per query per GQA group: ~25 MFLOP (QK+AV:
12 heads x 2048 tokens x 256 d x 2 x 2) vs 2 MB KV (2048 tokens x 1 KB)
-> **~12 FLOP/B**, an order of magnitude below the PTL ridge (XMX/BW; resolve
the exact ridge from `skills/HW/<platform>`). This holds at EVERY sparsity
level, not just very sparse ones - the budget is fixed, so bytes per query
are **flat in context length**.

Consequences:
- Optimize effective bytes and load regularity ONLY.
- DPAS pad-FLOP waste is irrelevant (see the 12-head layout below).
- **GRF is the scarce resource, not throughput.**

## 2. Reuse has two layers with different natures

- **STRUCTURAL - always take, it is free.** Selection is per query TOKEN, so
  all q heads of a GQA group share one selection. M-tile = GQA group ->
  every KV byte is consumed `group_heads` times, unconditionally, on any
  workload. This alone reaches the per-query byte minimum (2 MB/query here).
- **STATISTICAL - gate it, never assume it.** Cross-query block-union reuse
  (the InfLLMv2 union idea). Governing ratio: `Q x k vs N` (q-block size x
  budget vs context length). Q=64, k=2048: at 128K ctx `Q x k = N` and even
  fully random selections dedup ~1.6x; at 256K+ the union collapses toward
  dense (W grows ~linearly with ctx). Measure
  `W = |union| x P / sum_i |sel_i|` offline from captured indices - no
  kernel needed (`collect-workloads` captures real indexer outputs). Union
  pays only when W < 1.

## 3. Execution forms

| Form | Bytes / 64-query block | Loads | When |
|---|---|---|---|
| **A (baseline)**: per-query sort + run coalescing + SLM-staged DPAS | sum of own selections (minimum, flat in ctx) | regular (uniform-base loop) | always safe, any ctx |
| B: q-block union + snap-to-64 + block-sparse SDP | W-gated: ~1.0x @128K random, ~2x @256K, ~4x @512K | regular | only when measured W < 1 (moderate ctx, correlated selections) |
| C: union + snap-to-16 | ~2.5x @128K random | regular | essentially never (snap expansion beats dedup) |

## 4. Form A mechanics: sort, coalesce, control-flow loop

Per-lane varying gathers are the second choice on Xe, not an invalid one:
LSC executes them as multiple lower-throughput transactions, so the
NV-Triton shape (one load, varying token index per column) usually leaves
achieved bandwidth on the table versus a regular block load. LEAD with
Form A below; treat a gather-inner-loop variant as a legitimate MEASURED
fallback — worth building when run-coalescing yield is poor (merged-run
count ~= raw block count) or when a Form A candidate lands far under the
roofline with XMX/XVE mostly idle. Both shapes stream identical DRAM bytes
in this family, so the verdict is empirical: compare realized roofline_pct,
never argue it in prose. Variation should still default to living in
**control flow, not data lanes** until measurements say otherwise:

1. Sort each query's selected runs by position (512 elements, negligible);
   merge runs landing in the same 16/64-token block. Coalescing turns
   scattered 4-token runs into fewer longer bursts and IS the within-query
   block-alignment reuse (tail/init/locally-forced selections coalesce for
   free). L2 spatial locality improves as a side effect.
2. Walk the coalesced run list as a control-flow loop: uniform scalar base
   per iteration -> one regular block load per iteration into SLM.
3. DPAS consumes staged K/V from SLM; online-softmax state (running max /
   normalizer / alpha rescale) merges across token steps; BLOCK_N starts at
   16 (= the DPAS k floor - QSA's 4-token unit cannot be a DPAS k-slice, it
   would waste 75% of the slice on padding) and is swept 16 -> 64 (64 needs
   an SLM budget check at hd=256).
4. **Q lives in SLM** (per-query constant, 12 x 256 bf16 = 6 KB); only
   k-slices enter GRF as A fragments.
5. **Stage K transposed in SLM** ([d][token]) so the QK B-fragment
   ([16d x 8 tokens]) reads contiguous; V stays [token][d] for the AV
   B-fragment ([16 tokens x 8 d]).
6. **Decode is the same kernel with q=1 per request** - the M-tile is still
   the GQA group; a per-query page table is just a coarser run list
   (per-page uniform-base loads, in-page bitmask in SLM).

## 5. DPAS layout for the GQA group (12 heads, hd=256)

### 5.1 Orient heads on M - never on N

AV's A operand needs P as **[heads x tokens]**. QK^T with heads on M
produces scores in exactly that shape, flowing straight into AV. Heads-on-N
would fill M with tokens (no M-pad) but forces a scores transpose before AV
(the "swap back" penalty) - a 16x12 fp32 tile transpose via register
shuffles or an SLM bounce, pure overhead, and the padded N lanes save
nothing. Rejected.

### 5.2 Filling M=12 - decide by GRF, not FLOPs

The kernel is mem-bound (section 1): pad FLOPs are free. The only cost of
imperfect M-filling is C-fragment registers.

| Option | C-fragment GRF | Cost | Verdict |
|---|---|---|---|
| M=16 + 4 pad rows | 16 rows (+25%) | none (one stream, one online-softmax state) | **default** |
| 8+4 split | 12 rows (-25%) | second stream + second online-softmax state | conditional, see caveat |
| heads on N | +25% in N | scores transpose (5.1) | rejected |

**8+4 caveat**: verify an M=4 DPAS variant actually exists on the target -
if the instruction variants are only M=8/16, the second stream is really
8-with-4-pad and saves nothing. Check with ocloc/driver on the target before
paying for the split.

### 5.3 Apply the head_dim half-split FIRST - it dominates the 8+4 debate

The GRF hog is the AV accumulator: `[16, 256] fp32 = 16 KB`. Compute scores
once (QK contracts over the full d=256), then run AV in two sequential
passes over d-halves reusing the SAME SLM-resident V:
`accum_1 = P x V[:, 0:128]`, then `accum_2 = P x V[:, 128:256]`.

- Live AV accumulator: 16 KB -> **8 KB per pass (2x saving**, vs 8+4's
  1.33x).
- The V SLM re-read is nearly free; only scores are recomputed per half...
  no - scores are computed once; only the V pass is repeated.
- With Q in SLM + operand fragments transient, M=16+pad then fits
  comfortably; the 8+4 split is rarely needed. Stack both only under
  measured spill.

### 5.4 Sizing (16-token step, hd=256, bf16)

K 8 KB + V 8 KB + Q 6 KB + scores bounce ~1 KB ~= **23 KB SLM per
query-program**; live GRF ~= operand fragments + half accumulator. The
scores C->A handoff between the two GEMMs is ~1 KB - an SLM bounce, not a
register shuffle. Resolve exact SLM/GRF budgets from
`skills/HW/<platform>`; treat every number here as a starting point to
re-sweep.

## 6. Speculative decode instantiation

The target token plus its draft tokens (e.g. NEXTN 3/1/4 -> q=4) pack their
heads into the M dimension: q x group_heads rows.

- **Shared indexer** (QSA MTP shares the target's selected indices and
  compressed K): one selection serves q x group_heads consumers - bytes per
  group stay at the per-query minimum while useful work multiplies by q.
- **Independent selections**: take a small-Q union over the spec group. This
  is the union-friendly regime by construction: `Q x k` (4 x 2048 = 8K) <<
  N at any practical ctx, so W < 1 is achievable exactly where long-ctx
  prefill unions fail - and adjacent draft queries are the most correlated
  queries in the model.

Still gate on measured W; the structural group reuse applies regardless.

## 7. Pre-kernel measurement checklist

1. **AI** of the target shape -> confirm mem-bound regime (section 1 math).
2. **W** from captured per-query selections (offline, no kernel): decides
   Form A vs B per workload and ctx.
3. **Sweep dims**: BLOCK_N (16 -> 64), snap size, M-tiling of q x heads.
4. **DPAS M=4 variant** exists? (only if considering 8+4.)
5. **SLM/GRF budgets** from the resolved HW skill - re-derive, do not copy
   the numbers above.

## 8–10. Correctness traps, escalation ladder & lightning indexer

Detailed correctness traps (`[t][g][d]` interleave, byte-granular SLM offsets, O(1)-per-block selection tables, streaming-softmax window lifecycle, reference evolution pair), the 5-step occupancy/operand-supply escalation ladder, and producer-side lightning indexer design live in [`references/correctness-traps-and-indexer.md`](references/correctness-traps-and-indexer.md).

## 11. Prefill references (measured, B70)

- Short context (selection ≈ whole prefix, 4K): [`references/prefill-short-context-paged-b70.md`](references/prefill-short-context-paged-b70.md).
- Long context (31K): measure the selection union first; sparse FA over the 16-row union with NBlocks = 1
  group loads (-13.5% e2e prefill); indexer score on DPAS with an exact bf16 split (330 -> 46 ms):
  [`references/prefill-long-context-sparse-b70.md`](references/prefill-long-context-sparse-b70.md).

## Related Skills

| Skill | When to use |
|-------|-------------|
| `qsa-sparse-paged-decode` | Decode / MTP form of the QSA sparse attention: token-split SYCL kernel, packed paged K/V, vLLM contract |
| `qsa-indexer-selection` | The QSA indexer that emits the per-query token set: paged ReLU-sum scoring, top-512, expansion to 2051 slots |
| `sdp-hd256` | Dense HD 256 S^T kernel: one q head per WG, so KV is read G× for a GQA group — use §5 here for the group |
| `infllmv2-sparse-attention` | Block-sparse selector regime (native 64-token blocks, per-q-block union mask); the structural reuse + force-last-block analog |
| `sdp-sparse-mask` | Mask-shaped sparse SDP execution (this skill's Form B consumes its masks) |
| `sdp-xmx-dpas-patterns` | DPAS tile-shape fundamentals, regime decisions (ALU vs BW vs launch bound) |
| `sdp-paged-decode-prefill-cascade` | q=2..4 batched decode / spec-verify shapes |
| Scoring semantics catalog (`kernel_specific_skills/SKILL.md`, Fusion Components) | The indexer's scoring semantics (softmax vs stateless ReLU-sum) and their fusion freedom |
| `intel-esimd-topk-runtime` | Dynamic-K selection feeding this strategy's run lists |
| `esimd-codegen-hygiene` | Gather/scatter idiom rules this strategy's control-flow restructuring instantiates |
