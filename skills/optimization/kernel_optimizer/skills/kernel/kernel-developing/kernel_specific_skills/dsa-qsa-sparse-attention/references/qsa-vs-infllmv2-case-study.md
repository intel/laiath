# Qwen3.8-Flash-Next QSA analysis — vs kernel_optimizer infllmv2-sparse-attention skill

> Research date: 2026-08-27 (day 3 after the model release)
> All content is based on measured/inspected public source code: HF config.json, transformers PR #48337 (full text of modeling_qwen4_exp.py),
> sglang PR #36497 (qsa/ package + qsa_indexer.cuh), and the sglang day-0 issue/PR chain.
> Reference for comparison: `kernel_optimizer/skills/kernel/kernel-developing/kernel_specific_skills/infllmv2-sparse-attention/`
> and Fusion Components (qk-gemm-gqa / pooling / topk / topk-runtime / topk-softmax).

---

## 0. Factual basis (all verified and checkable, not speculation)

| Item | Fact |
|---|---|
| Model | `Qwen/Qwen3.8-Flash-Next`, released **2026-08-24** (FP8 the same day); architecture `qwen4_exp` / `Qwen4ExpForConditionalGeneration`, multimodal |
| Size | 176B total / **6B active** MoE (512 experts, top-10), GDN + QSA hybrid |
| transformers support | PR [#48337 "Add Qwen4Exp model"](https://github.com/huggingface/transformers/pull/48337), **merged 08-26**, modeling file 2707 lines |
| sglang support | PR [#36497](https://github.com/sgl-project/sglang/pull/36497) (`qwen4-main-squashed` branch, 95 files), day-0 cookbook; **7 QSA kernel issues/PRs within one day on 08-26** |
| Deployment matrix | H200/B200/B300/GB300 (BF16/FP8/NVFP4) + MI350X/MI355X (BF16+FP8); **no Intel GPU path at all** |

## 1. Architecture overview (measured config.json values)

```
48 layers, layer_types = 3×linear_attention + 1×full_attention repeating
  → 36 GDN (gated delta net) layers + 12 full attention layers (QSA only in these 12 layers)
full_attention layer (per layer):
  hidden 2560, 24 Q heads × head_dim 256, 2 KV heads (GQA 12:1)
  q_proj output 2×(24×256): query + gate, attn_output *= sigmoid(gate)   ← gated attention
  partial RoPE 25% (only 64 of 256 dims rotated), mrope interleaved [11,11,10]
  MTP: 1 NEXTN layer (rope_theta 1e7), preset 3/1/4
QSA indexer (one per full-attn layer):
  indexer_qk_proj: 2560 → (4+1)×128; 4 index Q heads + 1 shared index KV head (MQA)
  indexer_budget = 2048 tokens/query, indexer_compress_ratio = 4
  block_topk = 2048/4 = 512 pooled 4-token blocks/query
hyper-connections: hc_count=4 (4 residual streams), hc_lowrank=320
PLE (add-on subsystem, not attention): ngram_size=3, ngram_vocab 20M, 47.68 GiB FP8
  n-gram embedding attached at layer 2 (ple_layer_ids=[2]), streamed from NVMe
```

**Key positioning**: Qwen3.8-Flash-Next is an evolution of Qwen3-Next (GDN+gated attention). It replaces the full-attn layers
with **QSA (= a Qwen variant of the DeepSeek DSA "lightning indexer" idea + token-level sparse GQA)**.
The sglang code names two profiles explicitly: `compressed` (Qwen4-Exp, block compression) and `tokenwise`
(qsa_0511 / Qwen3.5-DSA). The DeepSeek NSA `index_topk` config is explicitly excluded.
**QSA is a direct member of the DSA family.**

## 2. Indexer comparison: QSA vs InfLLMv2 pattern discovery

### Exact semantics of the QSA indexer (confirmed line by line in the transformers modeling code)

```
1. index_qk_proj(hidden) → q [B, s, 4, 128] (RMSNorm + MRoPE@current position)
                        → k [B, s, 1, 128] (raw, goes into the cache)
2. Visible tokens grouped by 4 → mean of K within the group (fp32) → RMSNorm → RoPE@block-start position
   (pooled K is stored in a dedicated compressed pool; the main KV is untouched)
3. Scoring (lightning indexer, no softmax!):
   scores[block] = Σ_{h=0..3} ReLU(q_h · k_pooled) / √128     (fp32 accumulation)
4. top-512 blocks → expanded back to 2048 token indices; the <4 tail tokens are always selected (tail always-keep)
5. Output: per-query-token selected set of 2048 tokens → additive mask / gather indices
```

### Dimension-by-dimension comparison table

| Dimension | **QSA (Qwen4-Exp)** | **InfLLMv2 (our skill)** |
|---|---|---|
| Selection granularity | **per-query-token** top-512 pooled blocks (=2048 tokens) | decode: per-token top-64 blocks (4096 tokens); **prefill: per-Q-block(64) union mask** |
| Pooling | contiguous 4-token mean (4x compression); pooled K stored separately in a compressed pool | window 32 / stride 16 mean (2x); pooled_k cache + incremental update (last 2 blocks recomputed) |
| Scorer | **MQA 4q/1kv × d128, ReLU(q·k) summed over heads ÷√128, no softmax, fp32** | full-width GQA QK GEMM + online softmax + qk_max_pooling + GQA mean — a softmax-style scorer, much heavier |
| top-k implementation | fused `fast_topk_v2` (**fixed width 512/2048 only**, varlen row_starts; non-fixed widths fall back to "take 2048 then rerank") | separate `topk_indices` kernel (our intel-esimd-topk-runtime uses dynamic K) |
| Memory engineering | **compressed_slot = full_slot // ratio** arithmetic addressing, riding on the radix-tree paged allocator (DSV4-style); page must be a multiple of ratio (64÷4); per-request pending ring (ratio slots) + boundary-triggered compression; **fused mean→norm→RoPE→store single kernel**; decode compression uses a fixed-shape CUDA graph | pooled_k incremental cache, separate k_pooling + update kernels; no allocator-level addressing tricks |
| Always-selected blocks | tail (block-aligned remainder) always selected | INIT_BLOCKS=2 + LOCAL_BLOCKS=4 + force_last_block (GPU-side patch) |
| Short sequences | backend has a dense fallback | below DENSE_LEN=8192 uses dense — **same idea** |
| Compressed K overhead | 128×2B/4 = **64 B/token/layer** (768 B/token total over 12 layers, vs 24 KB/token for full KV) | pooled_k 128 dims ×2B /2 = on the order of 128 B/token/layer (lower when MiniCPM4 has fewer nkvh) |

**Indexer conclusion**: the QSA scorer is an order of magnitude cheaper than the one in our skill (MQA, d=128, 4 heads, no softmax,
only n/4 pooled keys), and its selection granularity is 4x finer (token budget 2048 vs our 4096).
But **its execution granularity is a compromise** — see the next section.

## 3. SDP comparison: how sparse attention "really skips"

### QSA skip mechanism (measured in sglang)

- **Decode**: sparse variant of FlashInfer `trtllm_batch_decode_with_kv_cache`. Each query token
  has one page_table row (built from the 2048 selected token indices). The kernel gathers by page(64) + masks within the page.
  Measured shape (issue #36558): `q=[1,24,256], kv cache=[2051, 2, 256], page 64, bf16`.
  At 128K context each query reads 2048/131072 = **1/64 of KV bytes** (page gather granularity 64; scattered selection within a page reduces the gain).
- **Prefill**: **not executed block-sparse**. `_compact_kv` / `qwen_sparse_kv_extraction_compact_triton`
  **gathers the selected KV of each query and compacts it into a packed buffer**, then runs varlen FA2/FA4/TileLang
  chunk-prefill (grid `(max_q, batch×kv_heads)`) — "dense after selection", trading gather cost for regular execution.
  The fp32 `[rows, n/4]` workspace of the scoring GEMM is **chunked by rows to prevent OOM**
  (`_qsa_prefill_row_chunk_size`).
- **Sparse GQA**: the 24 Q heads **share the same selected set** (the indexer is per-query, not per-head).
  K/V have only 2 heads — a GQA-grouped kernel loads KV once to serve 12 Q heads.
- **Hard dtype constraint**: q/k/v must have the same dtype (BF16 q vs FP8 KV hits an assert crash, issue #36545)
  — the FP8 KV sparse path is missing on day 0.

### Our (InfLLMv2) skip mechanism

- **Prefill**: per-Q-block union mask (mask_convert of the SLM bitmap) → block-sparse SDP
  **reads only the selected 64-token blocks**, GQA-grouped (16x BW reduction), SLM V scatter for VNNI,
  2D surface load, paged addressing — **DPAS-friendly block-aligned execution**.
- **Decode**: phase1 reads only the topk blocks + phase2 reduces across chunks.

### Core divergence (the most valuable point)

> **QSA chose "token-level selection + gather compaction + dense-on-selected" (Blackwell FA4/TRTLLM style);
> InfLLMv2 chose "block-level selection + block-sparse kernel" (the data stream is not scattered).**
>
> The root cause is hardware: Blackwell's sparse-decode kernel natively supports per-query page gather.
> Our DPAS needs **contiguous K segments** to be efficient. **To do QSA-style token-topk on Intel GPUs,
> you must first map "token set → execution granularity"**. The mask_convert (SLM bitmap union) in our skill
> is a ready-made tool for exactly this mapping: token-topk → sort/union into 64-token blocks + in-page bitmask →
> block-sparse DPAS SDP. This is a **new pattern that should be written into the skill**
> ("token-topk → block-aligned execution").

## 4. Speculative decode comparison

| | QSA | Ours |
|---|---|---|
| Mechanism | 1 NEXTN MTP layer built into the checkpoint (preset 3/1/4) | q=2..4 multi-query batched decode in sdp-paged-decode-prefill-cascade (spec verify) |
| **Indexer sharing** | **the draft layer reuses the target's selected indices + compressed K, no rescoring** (`test_qsa_mtp_shared_indexer.py`; draft-extend uses a CUDA graph) | ❌ no such concept |
| Extra | separate ngram/PLE subsystem (heads_per_ngram=8, n-gram embedding with a 20M vocab streamed from NVMe) | none |

Indexer sharing is new in QSA day 0: the draft queries of spec decode directly inherit the target's token
selection. The draft SDP becomes "batched decode with multiple queries sharing one mask", which is exactly the
q>1 shape of our cascade skill + one shared-mask parameter. **Reusable, but "shared indices" itself is a gap for us.**

## 5. Shape summary (ready-to-use operator list)

| Operator | Shape | Type | Our matching skill |
|---|---|---|---|
| index_qk_proj | [tokens, 2560] × [2560, 640] | GEMM, large-M prefill / M=1..5 decode | §0 decision layer: prefill large M → oneDNN bf16 first-try; decode → GEMV skill |
| K compression (mean→norm→RoPE→store) | [4,128] group-level reduction + scatter into compressed pool | fused elementwise+reduction | esimd-codegen-hygiene (reduction/fusion) + incremental pooling idea |
| Scoring GEMM | [rows, 4, 128] × [n/4 blocks, 128]ᵀ → ReLU → head-sum, fp32 | **MQA scoring GEMM/GEMV without softmax** | qk-gemm-gqa (similar structure) + **new scoring-semantics gap** |
| fast_topk | [rows, n/4] → top-512 fixed width | fixed-width top-k + varlen row_starts | intel-esimd-topk-runtime (dynamic K), topk-softmax (fused) |
| Sparse decode SDP | q [1,24,256], KV paged [·,64,2,256], per-query page_table | gather-style paged GQA decode | sdp-paged-decode-prefill-cascade + infllmv2 decode-sparse-sdp |
| Sparse prefill SDP | packed varlen (2048 selected per query) | gather→compact→dense | infllmv2 prefill-sparse-sdp (block-sparse route, **still preferred on Intel**) |
| GDN layers ×36 | k-head 16×128, v-head 48×128, conv 4, fp32 state | linear attention | **directly covered by gla-gdn-linear-attention** ✅ |
| Gated attention epilogue | attn_out × sigmoid(gate) | elementwise gating | sdp skills have no record of this epilogue (small gap) |

Memory reference (bf16): full KV = 2 heads×256 dim×2(K,V)×2B = **2048 B/token/layer** (12 layers: 24 KB/token);
index compressed K = 128×2B/4 = **64 B/token/layer** (12 layers: 768 B/token).
128K-context decode skip: each query reads 2048/131072 = 1/64 of KV bytes (upper bound, page gather granularity 64).

## 6. Gaps in our skills (sorted by importance)

1. **[Large] The "token-topk → block-aligned execution" mapping pattern is missing**. All our SDPs select at block/page granularity.
   QSA shows that token-level per-query selection is the current mainstream (DSA family). The Intel route =
   token-topk → SLM bitmap sort/union → block-sparse DPAS (generalized mask_convert), or
   gather→packed varlen. **Recommend adding a section under infllmv2-sparse-attention or sdp-sparse-mask**.
2. **[Large → re-characterized] Lightning indexer scoring semantics (ReLU-sum, no softmax, small MQA heads, fp32, ÷√d)**.
   See the §8 discussion: this is an algorithm-level innovation, not missing engineering knowledge. The skill's response is a "scoring-semantics catalog + invariant engineering layer".
3. **[Medium] Compressed-KV pool engineering**: `compressed_slot = full_slot // ratio` riding on the radix allocator,
   the page = multiple-of-ratio constraint, per-request pending ring + boundary-triggered compression, fused single compression kernel,
   fixed-shape decode CUDA graph. Our incremental pooling cache has the intent but not the mechanism.
4. **[Medium] MTP/draft shares indexer indices with the target** (new spec-decode mechanism).
5. **[Small] Fixed-width fused top-k (512/2048 specialization + rerank fallback)**, row chunking of the prefill scoring workspace,
   gated-attention epilogue, partial-RoPE/mrope-interleaved details.

## 7. Directly reusable ideas (ours → QSA on Intel)

- **GQA-grouped sparse prefill** (KV loaded only once per 12:1 group) — QSA 12:1 GQA is isomorphic to MiniCPM4 16:1;
  the 16x BW idea applies as is
- **mask_convert SLM bitmap** → the core tool for implementing the gap#1 mapping
- **force_last_block ↔ tail always-selected**: two ways of writing the same "structure-preserving" pattern
- **Incremental pooling cache** ↔ QSA ring + boundary compression: same intent, complementary
- **Block-sparse paged SDP prefill/decode skeleton**: if QSA comes to Intel GPUs, the block-sparse route is still better than gather compaction
  (DPAS contiguous K); just map the selected set into it
- **DENSE_LEN threshold ↔ QSA dense fallback**: consistent
- **Fusion Components decomposition** (pooling→scoring→topk→mask) maps 1:1 onto the QSA pipeline;
  topk-runtime dynamic K generalizes its fixed width
- **§0 decision layer** applies exactly: indexer projector GEMM goes oneDNN first-try; decode scoring is M=1 GEMV;
  **with spec-decode q=4 the scoring is exactly M=4 — right on the boundary of our DPAS gate
  (M≥4 AND nrows≥1024 AND ncols≤2048)**. Pooled keys 128K/4=32K exceed the upper limit,
  so the gate does not trigger and it uses SIMD lane batching

## 8. Characterizing Gap#2: how skills should handle algorithm-level evolution

**Question**: ReLU-sum scorer vs softmax scorer is a new feature/algorithm — the skill system will necessarily lag behind.
How should skills handle this kind of scaling (algorithms keep changing)?

**Conclusion (to be confirmed with the operator)**:
- Do not build a new skill for every new algorithm. Split skills into two layers:
  - **Semantic layer (volatile)**: a new algorithm only changes "what to compute" — it goes into the Definition + reference test
    (existing mechanism of the kernel_optimizer workflow: extract-kernel-definitions → Definition JSON).
  - **Engineering layer (invariant)**: how to compute it fast — DPAS tiling, SLM, GEMV, fused reduction, paged addressing —
    all reused from existing skills.
- Add a **"scoring-semantics catalog"** subsection to the sparse-attention/Fusion family: one line per known scoring function
  (softmax attention / ReLU-sum lightning / cosine topk / linear-attention state update / static+dynamic block pruning),
  each with its consequences for kernel shape (for example "no softmax → no online-softmax state → top-k can be fused into the
  scoring epilogue; head-sum reduction can be done in registers; fp32 accumulation is still required").
  New algorithm = add one line to the catalog; engineering skills reference it instead of copying it.
- This is consistent with the existing philosophy of the infllmv2 skill: "InfLLMv2 is a worked example, the knowledge is method-level".

## 9. Strategic judgment (onboarding opportunity)

All of sglang's QSA kernel paths (TRTLLM sparse decode, FA4, TileLang MQA, CUTLASS indexer)
have **zero Intel GPU support**, and there were already 4 SM120/SM121 gating incidents on day 0
(#36531/#36556/#36558/#36566). This is a textbook target for the `onboard-model`/`track-models` pipeline:
QSA indexer (scoring GEMM + compression + topk) + sparse GQA SDP are two kernel families.
`extract-kernel-definitions` (extract Definitions from the sglang `qsa/` package) +
`collect-workloads` (SGLang logging API) can start running right away; for the 36 GDN layers,
gla-gdn-linear-attention already provides the foundation. **Qwen3.8 should go onto the model coverage tracking list.**

## 10. Sources

- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (config.json obtained via hf-mirror)
- [transformers PR #48337 — Add Qwen4Exp model](https://github.com/huggingface/transformers/pull/48337)
- [sglang PR #36497 — Introduce Qwen 3.8 Flash Next](https://github.com/sgl-project/sglang/pull/36497)
- [sglang day-0 QSA issues #36531/#36545/#36556/#36558, PR #36556/#36566/#36567/#36496](https://github.com/sgl-project/sglang/issues?q=QSA)
- Local source cache: `<WORK_DIR>\qsa_search\src\`
