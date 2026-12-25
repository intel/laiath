# LLM Roofline Analysis Report - Mandatory Template

**CRITICAL**: Every roofline report MUST follow this exact structure with 100% consistency.

This template is based on the validated reference report: `iteration-1/qwen36-35b-a3b-moe-mixed-quant/with_skill/outputs/Qwen3.6-35B-A3B_Roofline_Analysis.md`

---

## Document Structure (Mandatory)

```
# {Model Name} Roofline Analysis

**Model**: {Model Name} ({Architecture type: e.g., MoE, Dense, Multimodal})  
**Model Download**: {HuggingFace URL to model repository}  
**GGUF File**: `{filename.gguf}` ({X.XX} GB)  
**Base Model**: {HuggingFace URL to base model with config.json}

**Hardware**: {Hardware description}  
**Workload**: {Input tokens} input → {Output tokens} output tokens (single/multi session)  
**Quantization**: {Quantization format} GGUF (Mixed/Uniform Precision: formats list)  
**Date**: {YYYY-MM-DD}  
**Analysis ID**: {model_name}_{date}_{workload_hash}

---

## Executive Summary

### Configuration

| Aspect | Value | Notes |
|--------|-------|-------|
| **Model** | {Model name} | {Architecture description} |
| **Quantization** | {Format} Mixed/Uniform | {Component breakdown} |
| **Total Size** | {X.XX} GB | {# tensors} tensors extracted from GGUF |
| **Hardware** | {Hardware name/SKU} | {TFLOPs}, {GB/s}, {GB memory} |
| **Workload** | {Input}K → {Output}K tokens | {Batch size} session(s), batch={N} |
| **Peak Memory** | {X.XX} GB | Weights + KV cache @ max context |
| **Memory Status** | ✅/⚠️/❌ {Fits/Tight/Doesn't fit} on {SKU} | {X.X} GB {free/over} on {total} GB |

### Performance Summary

| Metric | 100% Roofline (Theoretical Max) | Penalized Roofline (tier) | Target | Bottleneck Type |
|--------|--------------------------------|---------------------------|--------|-----------------|
| **TTFT** | {X.XXX}s | {X.XXX}s (prefill: clock-scaled, no tier) | {X.XXX}s (/ 0.60) | Compute / Memory BW / Mixed |
| **TPS** (avg) | {XX.X} tok/s | {XX.X} tok/s (TPOT {X.XX} ms, eta {0.XXX}) | {XX.X} tok/s ({pct}%) | Memory BW / Compute |
| **Total E2E** | {XX.X}s | {XX.X}s | {XX.X}s | {Primary bottleneck} |
| **Prefill** | {X.XXX}s | {X.XXX}s (@ {MHz} MHz) | {X.XXX}s (/ 0.60) | Compute / Memory BW |
| **Decode (avg)** | {XX.X} ms/tok | {XX.X} ms/tok | {XX.X} ms/tok (/ {pct}%) | Memory BW / Compute |

**CRITICAL UNDERSTANDING**:
- **100% Roofline**: Theoretical maximum from hardware constraints (assumes zero overhead, perfect scheduling)
- **Penalized Roofline**: decode roofline x the TPOT-tier efficiency (`references/achievable-roofline-penalty.md`, `scripts/tier_penalty.py`); prefill roofline at the measured prefill clock, no tier
- **Target**: decode {75 AR | 65 speculative} - min(batch - 1, 10) percent of the penalized roofline; prefill 60 percent
- **For Implementation Teams**: reaching the target is excellent; below 50% of the penalized roofline indicates optimization opportunity

**Roofline Assumptions**: Zero overhead, perfect scheduling, ideal memory access patterns (100% column only)  
**Target Calculation**: throughput target = pct x penalized roofline; latency target = penalized latency / pct  
**Primary Bottleneck**: {Detailed explanation of limiting factor}

### Key Bottlenecks (Ranked by E2E %)

| Rank | Component | Time | % E2E | Bottleneck Type | Priority |
|------|-----------|------|-------|-----------------|----------|
| 1 | **{Component name}** | {XX.X}s | {XX.X}% | Memory Bandwidth / Compute / Memory Capacity | CRITICAL |
| 2 | **{Component name}** | {X.XXX}s | {X.X}% | {Type} | LOW/MEDIUM/HIGH |
| 3 | **{Component name}** | {X.XXX}s | {X.X}% | {Type} | LOW/MEDIUM/HIGH |

**Primary Bottleneck**: {Component} {detailed explanation}  
- {Key fact 1}  
- {Key fact 2}  
- {Key fact 3}

**Compute Utilization**: {XX}% during {phase} ({compute-bound/memory-bound})  
**Bandwidth Utilization**: {XX}% during {phase} ({saturated/underutilized})

### Quality/Performance Tradeoff

[Only include if mixed quantization, otherwise omit this section]

Compared to hypothetical uniform {base format} quantization:

| Component | Quality Gain | BW Impact | Trade Decision |
|-----------|-------------|-----------|----------------|
| **{Component} ({format})** | +{XX}% | +{XX}% BW | Worth it - {reason} |
| **{Component} ({format})** | +{XX}% | +{XX}% BW | Worth it - {reason} |

**Net Result**:  
- **Throughput**: -{XX}% vs uniform {format} ({TPS actual} vs ~{TPS baseline} tok/s)  
- **Quality**: +{XX}% {component}, +{XX}% {component}  
- **Conclusion**: {Explanation of tradeoff decision}

---

## Table of Contents

1. [Model Architecture](#1-model-architecture)
2. [Quantization Format](#2-quantization-format)
3. [Memory Capacity Analysis](#3-memory-capacity-analysis)
4. [Memory Bandwidth Analysis](#4-memory-bandwidth-analysis)
5. [Compute Roofline Analysis](#5-compute-roofline-analysis)
6. [TTFT and TPS Calculations](#6-ttft-and-tps-calculations)
7. [Performance Summary](#7-performance-summary)
8. [Deployment Recommendations](#8-deployment-recommendations)
9. [Appendix A: Detailed Quantization](#appendix-a-detailed-quantization)
10. [Appendix B: Calculation Methodology](#appendix-b-calculation-methodology)

---

## 1. Model Architecture

### 1.1 Architecture Overview

**Model Type**: {Dense Transformer / Hybrid Attention / MoE / Hybrid Attention + MoE}  
**Source**: {HuggingFace URL}  
**GGUF**: {GGUF repository URL}

```
[ASCII Diagram showing data flow]

[Input Tokens] 
    ↓
[Token Embedding: {vocab_size} vocab × {hidden_size} hidden, {quantization}]
    ↓
[{num_layers} Transformer Layers]
    ├─ Layers {indices} ({count} layers)
    │  └─ {Attention type} + {FFN type}
    │     - {Key characteristics}
    │
    └─ Layers {indices} ({count} layers)
       └─ {Attention type} + {FFN type}
          - {Key characteristics}
    ↓
[Output Norm: {quantization}]
    ↓
[LM Head: {hidden_size} hidden × {vocab_size} vocab, {quantization}]
    ↓
[Output Logits]
```

### 1.2 Key Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| **num_hidden_layers** | {N} | {Breakdown by type} |
| **hidden_size** | {N} | Model dimension |
| **num_attention_heads** | {N} | Query heads |
| **num_key_value_heads** | {N} | KV heads (for GQA) |
| **head_dim** | {N} | Per-head dimension |
| **vocab_size** | {N} | Vocabulary size |
| [MoE-specific params] | ... | ... |
| [Linear attention params] | ... | ... |

### 1.3 Layer Structure

**Each {Layer Type} Layer** ({count} layers):
```
[ASCII diagram of single layer showing all operations]

┌────────────────────────────────────────────────────────────┐
│ Input (batch × seq_len × hidden_size)                      │
│   ↓                                                         │
│ Pre-norm ({format}) → {Attention Type}                     │
│   - {Operation details}                                     │
│   - {Memory/state requirements}                             │
│   ↓                                                         │
│ Post-attention-norm ({format}) → {FFN Type}                │
│   - {FFN details}                                           │
│   ↓                                                         │
│ Output (batch × seq_len × hidden_size)                     │
└────────────────────────────────────────────────────────────┘

{State/cache info}: {size calculation}
```

### 1.4 Memory Footprint Components

| Component | Scaling | Batch={N} @ {context}K | Notes |
|-----------|---------|------------------------|-------|
| **Weights** | Fixed | {XX.XX} GB | Loaded once, never scales |
| **KV Cache** | batch × context | {XXX} MB | {# FA layers} only |
| **GDN State** [if applicable] | batch only | {XX} MB | {# GDN layers}, context-independent |
| **Activations** | batch × seq_len | ~{X} MB (decode) | One layer peak, reused |
| **OS Overhead** | Fixed | ~{X} GB | Reserved for OS/driver |

**Total @ {context}K context**: {XX.XX} + {X.XXX} + {X.XXX} + {X.XXX} + {X.XXX} = **{XX.XX} GB**

---

## 2. Quantization Format

### 2.1 Mixed/Uniform Quantization Strategy

**CRITICAL**: The {quantization format} GGUF file uses **{mixed-precision/uniform} quantization**{, NOT uniform X bits/weight}!

**Extraction Method**:
1. Downloaded first 100MB of GGUF file
2. Parsed with bundled `parse_gguf.py` script
3. Extracted all {N} tensors with actual quantization types

**Distribution**:

| Type | Tensors | Size (MB) | % of Model | Bytes/Weight | Usage |
|------|---------|-----------|------------|--------------|-------|
| **{Format}** | {N} | {XXX,XXX} | {XX.X}% | {X.XXXX} | {Usage description} |
| **{Format}** | {N} | {XXX,XXX} | {XX.X}% | {X.XXXX} | {Usage description} |
| **TOTAL** | **{N}** | **{XX,XXX}** | **100%** | **—** | — |

**Key Insight**: {Summary of quantization strategy}

### 2.2 Per-Component Breakdown

**Embeddings & Output** ({XXX} MB, {X.X}%):
```
{tensor_name}      {format}    {shape}    {size} MB
{tensor_name}      {format}    {shape}    {size} MB
```

**Attention** ({XXX} MB, {X.X}%):
- {Layer type} ({count}): {XX.X} MB/layer × {count} = {XXX} MB ({format})
- {Layer type} ({count}): {XX.X} MB/layer × {count} = {XXX} MB ({format})

[Continue for all component types]

See [Appendix A](#appendix-a-detailed-quantization) for complete tensor list.

### 2.3 Quantization Philosophy

**High Precision** (quality-critical):
- ✅ {Component}: {format} ({bits} bits) - {reason}
- ✅ {Component}: {format} ({bits} bits) - {reason}

**Aggressive Compression** (bulk parameters):
- ⚡ {Component}: {format} ({bits} bits) - {XX.X}% of model
- ⚡ {Component}: {format} ({bits} bits) - {XX.X}% of model

**Design Trade**: {Explanation of quantization strategy}

---

## 3. Memory Capacity Analysis

> **Single-table policy.** §3 contains EXACTLY ONE memory-budget table — the
> Memory Footprint table in §3.1 below. All enabled features for this WL
> (MTP, radix prefix cache, sparse attention, etc.) are folded into that one
> table. Do NOT emit a separate "Feature Comparison memory column",
> "TC-level memory ceiling", "B.6 Memory Capacity" sub-budget, or any other
> mem-table elsewhere in the doc — they create drift. Subsequent sections
> may *cite* numbers from the Memory Footprint table by name, but must not
> re-derive or re-tabulate them.

### 3.1 Memory Footprint (single source of truth)

**Workload knobs** (declare explicitly):
- Concurrency: `C = {N}` (live sessions; default 1, only multi-batched WLs override)
- KV pool cushion: `cushion = {N}` (default 3 = 1 live + 2 radix-cached)
- GDN pool slots: `num_slots = {N}` (default 8)
- MTP enabled: {yes/no} (adds draft GGUF to weights, +1 effective FA layer to KV pool)
- Radix prefix cache: {yes/no} (radix-on still uses paged KV pool with cushion=3 by default)
- Sparse attention: {yes/no} (caps KV pool ctx at sliding-window size)

**Architecture-derived constants** (cite from the GGUF parser / config):
- `num_FA_layers = {N}`
- `num_linear_layers = {N}` (GDN / Mamba / etc.)
- `num_kv_heads = {N}`, `head_dim = {N}` → `kv_stride = num_kv_heads × head_dim = {N}`
- `num_value_heads = {N}`, `key_head_dim = {N}`, `value_head_dim = {N}`
- `qkv_dim = {N}`, `conv_kernel = {N}`
- `vocab_size = {N}`, `hidden = {N}`

**Paged KV pool** (Step 4.2):
```
page_size       = 64
total_blocks    = C × ceil(max_ctx / 64) × cushion + 8
total_slots     = total_blocks × 64
FA_layers_eff   = num_FA_layers + (1 if MTP else 0)
shared_FA_backing
                = 2 × FA_layers_eff × total_slots × kv_stride × 2 (bf16)
```

**GDN slot pool** (Step 4.2):
```
state_elems_per_layer = num_value_heads × key_head_dim × value_head_dim
conv_elems_per_layer  = qkv_dim × (conv_kernel - 1)
GDN_pool_bytes        = num_linear_layers × num_slots
                      × (state_elems_per_layer + conv_elems_per_layer) × 4
```

**Activation per token** (Step 4.4): one `residual_stream` + one pool per
DISTINCT block-type (FA + GDN + MoE/Dense FFN, no cross-type reuse).
`activation_per_token = {NNNN} bytes`.

**Memory Footprint table** — chunked-prefill (`T_chunk` = the run's chunk; no chunk source: 4096) and full-prefill
(`T_full = input_tokens`); enabled features baked in:

```
Component                    | Size       | Notes
-----------------------------|------------|----------------------------------
Weights (incl. MTP if on)    | {XX.XX} GB | Base + draft GGUF
Paged KV pool                | {X.XX} GB  | C={N}, cushion={N}, FA_eff={N}
GDN slot pool                | {XXX} MB   | num_slots={N}
Activation chunked (T=512)   | {XXX} MB   | act_per_tok × C × 512 + logits
Activation full   (T={N})    | {X.XX} GB  | act_per_tok × C × {input} + logits
OS overhead                  | {X.XX} GB  | Reserved
-----------------------------|------------|----------------------------------
TOTAL chunked (act × 1)      | {XX.XX} GB | floor (lower assertion bound)
TOTAL full    (act × 1)      | {XX.XX} GB | floor
TARGET chunked (act × 2)     | {XX.XX} GB | framework gate
TARGET full    (act × 2)     | {XX.XX} GB | framework gate
```

Target multipliers (uniform policy across WLs): weights / KV pool / GDN
pool / OS × 1.0; activation × 2.0.

**Verdict on {SKU} ({capacity} GB)**:
- Chunked target fits? {yes/no} — headroom {X.XX} GB
- Full target fits?    {yes/no} — headroom {X.XX} GB / over by {X.XX} GB

If full-prefill target overflows the SKU, declare full-prefill mode
`NOT_VIABLE` and require chunked-prefill scheduling.

### 3.3 Memory Capacity Conclusion

✅/⚠️/❌ **{SKU1} ({capacity}GB)**: {Fits comfortably/Tight/Doesn't fit} with {X.X} GB {headroom/deficit}  
✅/⚠️/❌ **{SKU2} ({capacity}GB)** [if applicable]: {Assessment}  
✅/❌ **Memory is {NOT the/the} bottleneck** - {bandwidth/capacity} is the limiting factor

---

## 4. Memory Bandwidth Analysis

### 4.1 Decode Phase Bandwidth Components

During autoregressive decode (generating token #{N} onwards), each step loads:

#### 4.1.1 Shared Weights (Loaded Once Per Token)

**Attention Weights** ({N} layers, {format}):
```python
# {Layer type} ({count})
per_{type} = ({ops}) × {bpw} bytes / (1024²)
        = {XX.XX} MB per layer
{type}_total = {count} × {XX.XX} = {XXX} MB

Total: {XXX} MB
```

**LM Head** ({format}):
```python
LM_head = {vocab} × {hidden} × {bpw} bytes / (1024²) = {XXX} MB
```

[Continue for all components with explicit calculations]

**Total Shared**: {XXX} + {XXX} + {XXX} + ... = **{X,XXX} MB**

#### 4.1.2 Expert Weights (Birthday Problem) [if MoE]

**Expected Unique Experts** for batch={N}:
```python
E_union({N}) = {num_experts} × (1 - (1 - {top_k}/{num_experts})^{N}) = {XX.X} experts
```

[Continue with detailed expert bandwidth calculations]

#### 4.1.3 KV Cache Bandwidth [if applicable]

[Detailed KV cache bandwidth calculations]

#### 4.1.4 State Bandwidth [if applicable]

[Detailed state bandwidth calculations]

### 4.2 Total Bandwidth Per Token

**At Context = {context} (average during decode)**:

| Component | Bandwidth | % of Total |
|-----------|-----------|------------|
| Attention | {XXX} MB | {XX}% |
| {Component} | {XXX} MB | {XX}% |
| [All components] | ... | ... |
| **TOTAL** | **{X,XXX} MB** | **100%** |

**Time per token**: {X,XXX} MB / {XXX,XXX} MB/s = {XX.XX} ms

**Throughput**: 1000 ms / {XX.XX} ms = **{XX.X} tok/s**

---

## 5. Compute Roofline Analysis

### 5.1 Ridge Point

**Hardware Specs**:
- Peak Compute: {XX} TFLOPs FP16 = {XX} × 10^12 FLOP/s
- Peak Bandwidth: {XXX} GB/s = {XXX} × 10^9 bytes/s

**Ridge Point**:
```python
ridge = ({XX} × 10^12 FLOP/s) / ({XXX} × 10^9 bytes/s)
      = {XXX} FLOP/byte
```

### 5.2 Arithmetic Intensity Analysis

[Detailed AI calculations for prefill and decode]

### 5.3 Compute Roofline Classification

[Table showing whether each phase is compute-bound or memory-bound]

---

## 6. TTFT and TPS Calculations

### 6.1 Definitions

**CRITICAL**: TTFT and TPS are DIFFERENT metrics!

**TTFT (Time To First Token)**:
- Includes: Prefill time + First decode token time
- Measures: User-perceived latency to first response

**TPS (Tokens Per Second)**:
- Includes: ONLY remaining decode tokens (token #{N} onwards)
- Measures: Sustained generation throughput

### 6.2 Prefill Phase

[Detailed prefill calculations]

### 6.3 TPS Calculation

**Workload**: Generate tokens #{N} through #{M} ({count} tokens)

**Context Growth**: C grows from {start} to {end}

**Bandwidth per token** (varies with C):
```python
[Show explicit component breakdown for decode bandwidth]

Component breakdown at C={avg}:
  * Attention: {XXX} MB
  * Routers: {XX} MB
  * Shared experts: {XXX.X} MB
  * Active experts ({N}×{layers}×{size}): {XXX.X} MB
  * LM head: {XXX.X} MB
  * KV cache (avg C={ctx}): {XXX.X} MB
  * State: {XX} MB
  * Total: {X,XXX} MB per token

Time per token: {X,XXX} MB / {XXX,XXX} MB/s = {XX.XX} ms
Total time: {count} tokens × {XX.XX} ms = {XX.XX}s
→ TPS = {count} / {XX.XX} = {XX.X} tok/s
```

**Rounded**: **{XX.X} tok/s**

**Status**: ✅/⚠️/❌ **{Quality}** (target: > 10 tok/s)

### 6.4 Total End-to-End Time

[E2E calculation]

---

## 7. Performance Summary

### 7.1 Target Workload Results

**Workload**: {Input}K input → {Output}K output, {single/multi} session, batch={N}

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| **TTFT** | {X.XX}s | < 0.5s | ✅/⚠️/❌ {Quality} |
| **Avg TPS** | {XX.X} tok/s | > 10 tok/s | ✅/⚠️/❌ {Quality} |
| **Total E2E** | {XX.X}s | N/A | ✅/⚠️/❌ {Acceptable/Too slow} |
| **Peak Memory** | {XX.X} GB | < {capacity} GB | ✅/⚠️/❌ {Fits/Too large} |
| **Prefill Time** | {X.XXX}s | < 1s | ✅/⚠️/❌ {Quality} |

**Verdict**: Model is **{production-ready/marginal/not viable}** on {Hardware} {SKU}.

### 7.2 Bottleneck Analysis

[Detailed bottleneck table and analysis]

### 7.3 Scaling Analysis

**Batch Size Scaling** (if targeting concurrent users):

[Batch scaling table]

**Context Length Scaling**:

[Context scaling table]

---

## 8. Deployment Recommendations

### 8.1 Hardware Selection

**{SKU1} ({capacity}GB)**: ✅/⚠️/❌ **{Recommendation}**
- {Assessment}
- {Capabilities}
- {Use cases}

### 8.2 Optimization Recommendations

**1. {Optimization Name}** ({IMPACT LEVEL}):
```
[Detailed optimization description with before/after metrics]
```

[Continue for all optimizations]

---

## Appendix A: Detailed Quantization

[Complete tensor list or link to external file]

---

## Appendix B: Calculation Methodology

[Detailed step-by-step calculations with all formulas]

---

## Conclusion

**Model**: {Model name} ({quantization format})  
**Hardware**: {Hardware name} ({specs})  
**Workload**: {Input}K input → {Output}K output, {single/multi} session

**Performance**:
- ✅/⚠️/❌ TTFT: {X.XX}s ({quality}, < 0.5s target)
- ✅/⚠️/❌ TPS: {XX.X} tok/s ({quality}, > 10 tok/s target)
- ✅/⚠️/❌ Memory: {XX.X} GB ({fits/doesn't fit} on {capacity}GB {SKU})

**Bottleneck**: {Primary bottleneck description}

**Status**: **{Production-ready/Marginal/Not viable}** on {Hardware}

**Key Finding**: {1-2 sentence summary of most important finding}

---

**Analysis Date**: {YYYY-MM-DD}  
**Methodology**: Direct GGUF extraction ({N} tensors), roofline analysis, no assumptions  
**Supporting Files**: `quantization_analysis.txt`, `tensor_list_parsed.txt` [if generated]
```

---

## Consistency Requirements

### MUST Have (Every Report)

1. ✅ Title with hardware/workload/quantization/date
2. ✅ Executive Summary (first section after title)
3. ✅ Configuration table
4. ✅ Performance Summary table
5. ✅ Key Bottlenecks table (ranked by E2E %)
6. ✅ Table of Contents
7. ✅ Section 1: Model Architecture (with ASCII diagram)
8. ✅ Section 2: Quantization Format (with extraction evidence)
9. ✅ Section 3: Memory Capacity Analysis
10. ✅ Section 4: Memory Bandwidth Analysis (with explicit component breakdown)
11. ✅ Section 5: Compute Roofline Analysis
12. ✅ Section 6: TTFT and TPS Calculations (with explicit formulas)
13. ✅ Section 7: Performance Summary
14. ✅ Section 8: Deployment Recommendations
15. ✅ Appendix A: Detailed Quantization
16. ✅ Appendix B: Calculation Methodology
17. ✅ Conclusion
18. ✅ Analysis metadata (date, methodology, supporting files)

### Numbering and Naming

- Sections 1-8: Numbered main sections
- Appendices: "Appendix A", "Appendix B"
- Subsections: {Section}.{Subsection} (e.g., 1.1, 1.2, 4.1.1)
- Exact names as shown in template (e.g., "TTFT and TPS Calculations", not "Latency and Throughput")

### Formatting Consistency

- Use `**{Metric}**: {value}` for key metrics
- Use ✅/⚠️/❌ status indicators
- Use tables for structured data
- Use code blocks for formulas with explicit values
- Use ASCII diagrams for architecture
- Use horizontal rules (`---`) between major sections

### Calculation Consistency

- Show all formulas with actual values substituted
- Provide explicit component breakdowns (no simplified formulas)
- Cross-validate Executive Summary against detailed calculations
- Use consistent units (GB for memory, MB for bandwidth, ms for time)
- Round to appropriate precision (0.XX for TTFT, XX.X for TPS)

---

## Conditional Sections

### Include Only If Applicable

**Quality/Performance Tradeoff**: Only if mixed quantization (multiple formats)

**GDN State**: Only if model has linear attention layers

**Expert Weights**: Only if MoE architecture

**KV Cache**: Only if model has full-attention layers

**State Frequency Analysis**: Only if user requested state frequency comparison

---

## Reference Report

Location: `.laiath/tmp/llm-roofline-analyzer-workspace\iteration-1\qwen36-35b-a3b-moe-mixed-quant\with_skill\outputs\Qwen3.6-35B-A3B_Roofline_Analysis.md`

This template is based on iteration-1 Qwen3.6-35B-A3B report structure, which serves as the gold standard for report layout consistency.
