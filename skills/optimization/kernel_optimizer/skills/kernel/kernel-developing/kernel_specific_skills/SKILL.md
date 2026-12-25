---
name: kernel-specific-skills
description: "Operator-specific SYCL-ESIMD and sycl-tla kernel recipes on Intel Xe2/Xe3 GPUs: SDP/Flash Attention, dense/quantized GEMM and GEMV, fusion scorers, GLA/GDN linear attention, MoE, and sparse attention. Prefill routing: QSA / GDN / mHC / PLE / GGUF MoE prefill."
---

# Kernel Specific Skills

Internal platform notes: see `an internal-only file`.

Operator implementation skills for Intel Xe2/Xe3, covering ESIMD, SYCL SIMT, and paths that call DPAS from SYCL.

## Notes for design_agent / impl_agent (essentials; full text in [references/design-impl-notes.md](references/design-impl-notes.md))

- **Common capabilities live elsewhere too.** Each skill below is an operator-family recipe, but its `assets/`/`templates/` code and pattern sections instantiate common, operator-agnostic capabilities. They are consolidated in `kernel_basic_skills/esimd-codegen-hygiene/SKILL.md` ("Common capabilities extracted from kernel-specific skills" + "template/asset code corpus"): read that consolidation before deep-diving a specific skill.
- **Skills are cross-platform; measured numbers are per-platform.** The patterns apply to Xe2 and Xe3 (identical ISA-level constants); core count and memory bandwidth differ and must be re-derived per target. `xe3-esimd-kernels` is the one genuinely PTL-specific skill. Per-platform numbers come from the resolved `skills/HW/<platform>/SKILL.md`, never from a skill's worked example.

**Practical rule**: copy the *pattern*; re-sweep every numeric constant on the target.

## Prefill (large M): route by op before designing

Prefill / chunk prefill: read [references/prefill-routing-by-op.md](references/prefill-routing-by-op.md)
first (op → skill → main lever).

## Sub-Skills

### SDP / Flash Attention

| Skill | Description |
|-------|-------------|
| [sdp-xmx-dpas-patterns](./sdp-xmx-dpas-patterns/SKILL.md) | **SDP-common DPAS/XMX techniques** generalized across every SDP family: the regime decision (ALU vs BW vs launch-bound; m_eff=M>=4 gate; q=1 vs large-seq_q), dpas<8,8,...> tile shapes + page-boundary-safe tiling, VNNI/2D-VNNI operand discipline, launch batching. Read before writing any DPAS SDP candidate |
| [sdp-kernels](./sdp-kernels/SKILL.md) | Flash Attention SDP kernels (prefill and decode) on Xe2/Xe3: GQA, paged KV-cache, DPAS tiling (cross-platform; per-platform numbers from the resolved HW skill). **`assets/` ships production mha128 prefill kernels incl. GQA/paged `flash.attn.b.mha128.gqa.precomputed.h` + `decode_sdp_gqa.h` + correctness/perf harnesses — read before re-deriving** |
| [sdp-bf16](./sdp-bf16/SKILL.md) | BF16 SDP kernel variants (Xe2/Xe3): bf16 ALU analysis, barrier interleave optimization, V-conversion strategies. **`assets/` ships production mha128 flash-attention kernels (`flash.attn.b.mha128.bf16.h`, `bf16io.h`, `fp16.opt.h`, `test_sdp_best.cpp`) — read before re-deriving** |
| [sdp-hd256](./sdp-hd256/SKILL.md) | Head-dim 256 SDP kernel optimizations (Xe2/Xe3): pipelined QK, MAD fusion, S-scatter techniques. **`assets/` ships production mha256 kernels incl. 82-84 TFLOPS onednn variants — read before re-deriving** |
| [sdp-sparse-mask](./sdp-sparse-mask/SKILL.md) | SDP with sparse attention masks (Xe2/Xe3): mask pipeline, sparse kernel patterns. **`assets/` ships production sparse mha128 GQA kernels + harnesses — read before re-deriving** |
| [sdp-paged-decode-prefill-cascade](./sdp-paged-decode-prefill-cascade/SKILL.md) | Paged-KV decode (q=1), multi-query batched decode (q=2..4, speculative-decode verify), and multi-session shared-prefix cascade decode, from production |
| [vit-noncausal-attention-and-kv-scoring](./vit-noncausal-attention-and-kv-scoring/SKILL.md) | ViT bidirectional flash attention (Q-tile/full-KV memory decoupling, dual-DPAS-dtype) and the TriAttention KV-eviction scorer naming trap, from production |
| [sycl-tla-sdp-prefill](./sycl-tla-sdp-prefill/SKILL.md) | **sycl-tla (CUTLASS-for-SYCL) prefill SDP**, non-causal + causal, head_dim 128/256, BF16/FP16, from llm-scaler omni's production CUTE FMHA: tile config + GRF budget rule (rows/SG × head_dim), mandatory BMG remainder-mask patch, H3 max-skip-rescale mainloop, D256 subgroup-split path (`X_SPLIT`: Q/P in SLM, block SLM messages, cross-block pipeline; faster than oneDNN micro_sdpa), queue/device fidelity, B70 results (D128 84/81%, D256 61/62% clock-normalized, fp32). Paged/cached/varlen/GQA = KV-addressing changes only. **`assets/` ships the compiling kernel wrapper + overlay patches + build/bench scripts — read before re-deriving**. The sycl-tla path for SDP (see `optimization-strategy`) — Linux-only |
| [quantized-kv-fused-sdp](./quantized-kv-fused-sdp/SKILL.md) | Fused-dequant paged SDP for quantized-KV-cache attention (transform-on-Q, slm_gather centroid lookup, cooperative slice dequant), from production — builds on `sdp-hd256`, `sdp-bf16`, `sdp-kernels`, and `gemv-gguf-quant`; sub-skill `tq-k3v4-decode-b70/` = B70 MTP decode at 74.7% roofline (DPAS-direct dequant, assets + attempt log) |

### Whole-layer fusion and in-kernel communication (decode megakernel)

Moved to references/whole-layer-fusion-and-sparse-attention.md: the megakernel and in-kernel all-reduce skill rows and the second-family reading order.

### GEMM (Matrix Multiply)

> **Quantized layers by W x A**: start at [quantized-matmul-wxa-selection](./quantized-matmul-wxa-selection/SKILL.md)
> (W4A4 / W8A8 / W8A16 / W4A16 / W4A8: precision rule, instruction per pair, first path for
> decode GEMV and prefill GEMM, and which skill holds the kernel).
>
> **Decision layer**: for quantized GEMM, first read `quantized-gemm-gemv-patterns`
> §0 (oneDNN bf16 vs fused ESIMD) and `esimd-fp16-gemm` → "First-try rule"
> before picking an implementation path.

| Skill | Description |
|-------|-------------|
| [esimd-fp16-gemm](./esimd-fp16-gemm/SKILL.md) | FP16 ESIMD GEMM kernels (Xe2/Xe3): DPAS tiling, gather-based layouts, prefetch strategies; first-try rule + six oneDNN-derived sub-skills (persistent/walk, prefetch sweep, bank avoidance, split barrier, stall, K-parallel) **`assets/`/`templates/`: production code — read before re-deriving** |
| [quantized-matmul-wxa-selection](./quantized-matmul-wxa-selection/SKILL.md) | Entry point for quantized linear layers by weight x activation pair: compute in the higher of W and A (fp32 accumulation, no down-convert), pair -> DPAS / block-scaled DPAS, first path per scenario (decode GEMV, prefill split pipeline, MoE), skill map |
| [onednn-fp8-gemm](./onednn-fp8-gemm/SKILL.md) | OneDNN FP8/INT4 quantized GEMM (Xe2/Xe3): scale-mask API, dequant pipelines, per-N scaling **`assets/`/`templates/`: production code — read before re-deriving** |
| [onednn-fp16-gemm](./onednn-fp16-gemm/SKILL.md) | OneDNN FP16 GEMM (Xe2/Xe3): setup and optimization |
| [sycl-tla-dense-gemm](./sycl-tla-dense-gemm/SKILL.md) | Dense fp16/bf16 GEMM via sycl-tla (CUTLASS-for-SYCL): TileShape/SGLayout/PipelineStages sweep, SubgroupSize=16 gotcha. **Recommended sycl-tla path** for this op family (see `optimization-strategy`) — Linux-only |

### GEMV (Matrix-Vector Multiply, incl. small-M decode M=2..32)

| Skill | Description |
|-------|-------------|
| [esimd-quantized-gemv](./esimd-quantized-gemv/SKILL.md) | **Single home for hand-written ESIMD GEMV** — W4A16, W8A16, FP16 (merged from intel-esimd-gemv-fp16 / intel-esimd-gemv-w4a16) + small-M (M=2..32) decode batching: SIMD dequant, K-split SLM reduction, VL/ROWS tuning, pack-order pitfall **`assets/`/`templates/`: production code — read before re-deriving** |
| [gemv-gguf-quant](./gemv-gguf-quant/SKILL.md) | GGUF quantized GEMV (Q4_K/Q5_K/Q6_K/Q8_0) on Xe2: nibble unpacking, pre-shuffled bit buffers, >95% DRAM roofline; sub-skill `iq2-xxs/` = IQ2_XXS codebook quant, ESIMD + sycl-tla, M=1/8/16 **`assets/`/`templates/`: production code — read before re-deriving** |
| [gemv-mx-quant](./gemv-mx-quant/SKILL.md) | OCP microscaling (MX) weight formats (E8M0 per-32 scale): sub-skill `mxfp4/` = MXFP4 × BF16 GEMV/small-M, ESIMD + sycl-tla, 86/77/73% (ESIMD), 81/76/70% (sycl-tla) at M=1/8/16 on B70 **`assets/`: kernels + reproduce** |
| [quantized-gemm-gemv-patterns](./quantized-gemm-gemv-patterns/SKILL.md) | Decision layer + DPAS-accelerated quantized GEMV/GEMM beyond DRAM-roofline GEMV, from production: weight-stationary SLM dequant for GEMM-scale M, M-range DPAS dispatch gates, bit-identity pitfalls |
| [sycl-tla-quantized-gemv](./sycl-tla-quantized-gemv/SKILL.md) | Small-M GEMM/GEMV via sycl-tla across weight formats (bf16/fp16/int4/Q4_0/Q4_1/Q8_0/Q4_K, Q5_K/Q6_K derivation notes), SOA layout, fp32 accumulator. **Recommended sycl-tla path** for this op family (see `optimization-strategy`) — Linux-only |

### Fusion Components (sparse attention & advanced features)

These single-purpose ESIMD kernels are the building blocks fused into
advanced features — most prominently **sparse attention's pattern
detection**: `infllmv2-sparse-attention` composes QK GEMM (dense scoring)
→ pooling (QK max-pool) → top-K (block selection) → mask as its discovery
pipeline, and `intel-esimd-fuse` (basic skills) covers the fusion patterns
themselves. Reach for these when a feature needs one of the pieces (scoring,
selection, pooling) rather than reimplementing it.

#### Scoring semantics catalog (method-level — read before designing any scoring/selection kernel)

A scoring function's *semantics* decide what a kernel can and cannot fuse. When a new scorer appears, add a row here and reuse the engineering skills; the "what" belongs to the Definition + reference test (see `extract-kernel-definitions`). Background, the DSA/QSA example and the worked-example pointers: [references/scoring-semantics-background.md](references/scoring-semantics-background.md).

| Scoring semantics | Kernel-shape consequences | Engineering skills that apply |
|---|---|---|
| softmax attention (QK → softmax → AV) | Needs online-softmax state (running max + denominator); top-K CANNOT fuse into the score epilogue (pre-normalization top-K is meaningless); fp32 accumulation + exp cost locked in | `intel-esimd-qk-gemm-softmax`, `intel-esimd-topk-softmax` / `sycl-topk-softmax`, `sdp-xmx-dpas-patterns` |
| stateless ReLU-sum indexer (DSA/QSA "lightning": Σ_h ReLU(q_h·k)/√d, fp32 accum, no softmax) | No max/denominator state → top-K CAN fuse into the score epilogue (the score is final); head-sum is an in-register reduction; ReLU zeroes negatives → prune before top-K; inputs can drop below bf16 (DSA uses fp8) | `intel-esimd-qk-gemm-gqa` (MQA structure), `intel-esimd-topk` (epilogue fusion), `esimd-quantized-gemv` (decode M=1..4 scoring) |
| cosine similarity (Quest-style selection) | L2 norms pre-computed in the pooling/K-publish step, so scoring degenerates to a plain dot product | `intel-esimd-pooling`, `intel-esimd-qk-gemm-gqa` |
| linear-attention state update (GDN/GLA) | No top-K at all — recurrent state recursion, a different kernel family entirely | `gla-gdn-linear-attention` |
| static + dynamic chunk pruning (MiniCPM4-style dual selection) | Static prior marks always-keep chunks; per-query dynamic top-K on top; final mask is the union — two-tier selection | `intel-esimd-topk-runtime`, `infllmv2-sparse-attention` (force_last_block is the same always-keep idea) |

| Skill | Description |
|-------|-------------|
| [intel-esimd-qk-gemm-gqa](./intel-esimd-qk-gemm-gqa/SKILL.md) | QK GEMM decode kernel with Grouped-Query Attention (GQA) — dense block-scoring step of sparse pattern detection **`assets/`/`templates/`: production code — read before re-deriving** |
| [sycl-tla-qk-gemm-gqa](./sycl-tla-qk-gemm-gqa/SKILL.md) | **SYCL / sycl-tla counterpart of `intel-esimd-qk-gemm-gqa`** (instruction-level mirror of its DPAS v3: K as the A operand via plain 2D loads, Q^T constant B tile). **`assets/`: kernel + harness** |
| [intel-esimd-qk-gemm-softmax](./intel-esimd-qk-gemm-softmax/SKILL.md) | Fused QK GEMM + softmax kernel **`assets/`/`templates/`: production code — read before re-deriving** |
| [sycl-row-softmax](./sycl-row-softmax/SKILL.md) | **SYCL counterpart of the row softmax in `intel-esimd-qk-gemm-softmax`** (sub-group per row, row in registers, one read + one write). **`assets/`: kernel + harness** |
| [intel-esimd-qkv-gemm](./intel-esimd-qkv-gemm/SKILL.md) | QKV GEMM kernel for attention computation **`assets/`/`templates/`: production code — read before re-deriving** |
| [intel-esimd-kv-gemm](./intel-esimd-kv-gemm/SKILL.md) | KV GEMM kernel for score-value multiplication **`assets/`/`templates/`: production code — read before re-deriving** |
| [sycl-tla-kv-gemm](./sycl-tla-kv-gemm/SKILL.md) | **sycl-tla DPAS counterpart of `intel-esimd-kv-gemm`** (K^T as the A operand via transposed d32 2D loads, V via VNNI loads, split-K + reduce). **`assets/`: kernel + harness** |
| [intel-esimd-pooling](./intel-esimd-pooling/SKILL.md) | QK max pooling kernel for sparse attention (pattern discovery: pooled block scores) **`assets/`/`templates/`: production code — read before re-deriving** |
| [sycl-pooling](./sycl-pooling/SKILL.md) | **Plain-SYCL counterpart of `intel-esimd-pooling`** (loads before stores, OPW outputs per work-item). **`assets/`: kernel + harness** |
| [intel-esimd-topk](./intel-esimd-topk/SKILL.md) | Top-K selection kernel using ESIMD (pattern discovery: block selection) **`assets/`/`templates/`: production code — read before re-deriving** |
| [intel-esimd-topk-runtime](./intel-esimd-topk-runtime/SKILL.md) | Runtime-configurable Top-K with dynamic K **`assets/`/`templates/`: production code — read before re-deriving** |
| [intel-esimd-topk-softmax](./intel-esimd-topk-softmax/SKILL.md) | Fused softmax + Top-K + normalize kernel **`assets/`/`templates/`: production code — read before re-deriving** |
| [sycl-topk-softmax](./sycl-topk-softmax/SKILL.md) | **SYCL counterpart of `intel-esimd-topk-softmax`** (vLLM XPU `topk_softmax`: row spread over a few lanes, sub-group butterfly max / sum / argmax). **`assets/`: kernel source** |
| [sycl-moe-routing](./sycl-moe-routing/SKILL.md) | **SYCL counterpart of `moe-kernels/moe-routing`** (sigmoid + bias + top-16 of 160, one sub-group per token, butterfly argmax). **`assets/`: kernel + harness** |

### Per-layer embedding (PLE)

| Skill | Description |
|-------|-------------|
| [per-layer-embedding](./per-layer-embedding/SKILL.md) | PLE at prefill: PLE mix with 8 tokens per work-item, packed IQ4_NL rows + device dequant; links the decode-side PLE |

### Linear Attention

| Skill | Description |
|-------|-------------|
| [gla-gdn-linear-attention](./gla-gdn-linear-attention/SKILL.md) | GLA (Gated Linear Attention) and GDN (Gated Delta Network) recurrent/decode kernels (Xe2/Xe3) **`assets/`/`templates/`: production code — read before re-deriving** |

### MoE (Mixture of Experts)

| Skill | Description |
|-------|-------------|
| [moe-kernels](./moe-kernels/SKILL.md) | MoE kernel suite: routing (sigmoid top-K), decode GEMV, prefill GEMM, and vLLM integration **`assets/`/`templates/`: production code — read before re-deriving** |
| [moe-quant-gemm-kernels](./moe-quant-gemm-kernels/SKILL.md) | MoE quantized GEMM/GEMV kernels: weight conversion, grouped matmul hints, variant dispatch, full perf tables (moved from skills/kernel/ root — the canonical MoE quant-GEMM reference) **`assets/`/`templates/`: production code — read before re-deriving** |
| [moe-hybrid-decode-patterns](./moe-hybrid-decode-patterns/SKILL.md) | MoE hybrid-dispatch (2D token×expert-row batching) and 1-16-token decode-mode tuning, atomic vs atomicless scatter-add, from production |

### SYCL small-M building blocks (SIMT and DPAS-from-SYCL; also used inside the megakernel)

| Skill | Description |
|-------|-------------|
| [sycl-small-m-gemv](./sycl-small-m-gemv/SKILL.md) | M=1..8 FP8/INT4/FP16 projections in SYCL with DPAS via sycl-tla 2D block atoms: transposed 2D load = DPAS-B layout, bit-only E4M3 decode + even/odd DPAS, NaN/BF16 handling, M padding, K-split (KS 31/62/20 → 92–95% of 608 GB/s), norm prologue overlap, FMA-vs-DPAS by M |
| [sycl-moe-decode-fused](./sycl-moe-decode-fused/SKILL.md) | Small-M fused MoE decode in SYCL: shared+routed in one grid, atomic-free tile-maps (rank formula), direct-routes vs compact map by M, deterministic slot-ordered combine, router GEMV+top-k in one launch (last-WG ticket); Qwen3.6-35B TP2 MoE M1 176→57 µs, B1 TPOT 9.61→7.67 ms |

### Sparse Attention (InfLLMv2, DSA/QSA)

Moved to references/whole-layer-fusion-and-sparse-attention.md: the InfLLMv2 and DSA/QSA sparse attention skill rows.

### Xe3 Kernels

| Skill | Description |
|-------|-------------|
| [xe3-esimd-kernels](./xe3-esimd-kernels/SKILL.md) | SYCL ESIMD kernels on Xe3 (Panther Lake): GLA decode/recurrent kernels  **`assets/`/`templates/`: production code — read before re-deriving** |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
