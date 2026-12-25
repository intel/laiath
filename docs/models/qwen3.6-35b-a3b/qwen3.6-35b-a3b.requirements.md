---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen3.6-35B-A3B — Model Requirements Specification

> **Purpose**: Requirements specification for Qwen3.6-35B-A3B. The served quantizations are `UD-Q4_K_M` and `Q4_0` (see `docs/models/supported-models.yaml`). The other formats named below (Q2_K through Q8_0) are design-time analysis for a from-scratch implementation and are not served by LAIATH today.
>
> **Architecture details**: See https://huggingface.co/Qwen/Qwen3.6-35B-A3B for upstream model card.

---

## Frontmatter

```yaml
model_id: qwen3.6-35b-a3b
model_name: Qwen3.6-35B-A3B (UD-Q4_K_M and Q4_0 served; other formats analysis only)
hf_url: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF
base_model: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
last_reviewed: 2026-12-25
```

---

## EXECUTIVE SUMMARY

### Model Overview

**Qwen3.6-35B-A3B** is a 35B-parameter hybrid MoE (Mixture of Experts) model with:
- **40 layers**: 30 GatedDeltaNet (GDN) + 10 Full Attention (FA)
- **256 experts**: Top-8 routing, 512-dim intermediate size
- **Hybrid architecture**: Combines recurrent (GDN) and attention (FA) mechanisms
- **Extended context**: RoPE theta=1M (the 32K figure used for sizing below is a planning value, not the model's maximum)

### Hardware Requirements

**Minimum**: SKU1 (a planning label for a 32 GB configuration, not a vendor SKU name; 32 GB unified memory, GPU can use ~28 GB, 135 GB/s bandwidth, 60 TFLOPS FP16)
**Recommended**: SKU2 (a planning label for a 64 GB configuration; 64 GB unified memory, GPU can use ~50 GB, same bandwidth/compute)

**Note**: Panther Lake uses UMA (Unified Memory Architecture) — CPU and GPU share the same physical RAM.

### Critical Optimization Targets (Roofline-Guided)

Based on roofline analysis (135 GB/s bandwidth, 444 FLOP/byte ridge point), the following optimization targets are identified:

| Target | Description | Expected Impact |
|--------|-------------|-----------------|
| **Decode BW reduction** | Kernel fusion (attention+RoPE+norm) | +5-15% TPS |
| **Attention optimization** | Attention weights are dominant component (~34% of decode BW) | +10-20% TPS |
| **MTP speculative decode** | k=2 chained draft (expert union limits deeper speculation) | about 1.5x TPS (measured) |
| **Memory-aware format selection** | Runtime validation of format fit before loading | Quality-of-life |

---

## 1. Identity

### Required Artifact Support

Design target for a from-scratch implementation (only `UD-Q4_K_M` and `Q4_0` are served today; see the note at the top):

| Format | File Pattern | Approx Size | Priority |
|--------|-------------|-------------|----------|
| **Q4_K_M** | `Qwen3.6-35B-A3B-*-Q4_K_M.gguf` | ~21 GB | HIGH (speed-first) |
| **Q5_K_M** | `Qwen3.6-35B-A3B-*-Q5_K_M.gguf` | ~23 GB | HIGH (balance) |
| **Q6_K** | `Qwen3.6-35B-A3B-*-Q6_K.gguf` | ~27 GB | HIGH (quality) |
| **Q8_0** | `Qwen3.6-35B-A3B-*-Q8_0.gguf` | ~35 GB | MEDIUM (max quality) |
| Q3_K_M | `Qwen3.6-35B-A3B-*-Q3_K_M.gguf` | ~15 GB | LOW (quality marginal) |
| Q2_K | `Qwen3.6-35B-A3B-*-Q2_K.gguf` | ~11 GB | LOW (quality insufficient) |

**Requirement**: SHA-256 hashes for all formats MUST be computed and documented on first load to enable supply-chain verification.

---

## 2. Loader Requirements

### 2.1 GGUF Metadata Parser

**Requirements**:
- MUST parse `general.architecture` = "qwen35moe" or "qwen2moe"
- MUST extract: `hidden_size`, `n_layers`, `vocab_size`, `n_heads`, `n_kv_heads`, `head_dim`, `rms_eps`
- MUST extract MoE config: `expert_count` (256), `expert_used_count` (8), `expert_feed_forward_length` (512), `expert_shared_feed_forward_length` (512)
- MUST extract GDN config: `ssm.inner_size` (4096), `ssm.state_size` (128), `ssm.time_step_rank` (32), `ssm.conv_kernel` (4), `ssm.group_count` (16)
- MUST extract RoPE config: `rope.freq_base` (1M for extended context), `rope.dimension_count` (64)
- MUST extract layer schedule: `full_attention_interval` (4) to determine FA layer positions

**Architecture detection**: Parser MUST handle both Qwen3.5 and Qwen3.6 architecture strings.

### 2.2 Generic GGUF Weight Loader

**Requirements**:
- MUST support generic GGUF loading (format-agnostic entry point)
- MUST select model by metadata inspection (no hardcoded model names)
- MUST dispatch per-layer loading
- MUST handle per-tensor dtype dispatch based on GGUF metadata fields

### 2.3 Per-Tensor Quantization Dispatcher

**Requirements**:
- MUST support dtype codes: Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), F32 (0)
- MUST implement SOA (Structure-of-Arrays) layout conversion for MoE expert weights
- MUST preserve FP32 precision for: router, RMS norms, GDN recurrent state

**Per-tensor dispatch table**:
| Component | Q2_K-Q4_K_M | Q5_K_M | Q6_K | Q8_0 |
|-----------|-------------|--------|------|------|
| Token embeddings | Q4_K | Q5_K | Q6_K | Q8_0 |
| Attention Q/K/V | Q6_K | Q6_K | Q6_K | Q8_0 |
| Attention output | Q5_K (FA), Q4_K (GDN) | Q5_K | Q6_K | Q8_0 |
| MoE gate experts | Q4_K | Q5_K | Q6_K | Q8_0 |
| MoE up experts | Q4_K | Q5_K | Q6_K | Q8_0 |
| MoE down experts | Q4_K/Q6_K mix | Q5_K | Q6_K | Q8_0 |
| MoE shared expert | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| LM head | Q6_K | Q5_K | Q6_K | Q8_0 |
| Router | F32 | F32 | F32 | F32 |
| RMS norms | F32 | F32 | F32 | F32 |

> **Note**: LM head uses per-format quantization (Q6_K for Q4_K_M, Q5_K for Q5_K_M) — NOT F32. Router and RMS norms remain F32. Mixed quantization is normal within a single GGUF file.

### 2.4 Forward Pass Orchestrator

**Requirements**:
- MUST implement hybrid GDN + FA forward pass (30 GDN layers + 10 FA layers)
- MUST determine layer type by `(layer_index + 1) % 4 == 0` rule (FA every 4th layer)
- MUST route to appropriate layer type (GDN or FA)
- MUST implement MoE expert routing

---

## 3. Supported Quantization Formats

### Required Format Support

GGUF quantization formats with per-format characteristics:

```yaml
formats:
  - format: Q4_K_M
    bits_per_weight: 4.5 (mixed)
    priority: HIGH (recommended for SKU1 speed-first)

  - format: Q5_K_M
    bits_per_weight: 5.5 (mixed)
    priority: HIGH (recommended for SKU1 balance)

  - format: Q6_K
    bits_per_weight: 6.5
    priority: HIGH (recommended for both SKUs quality-first)

  - format: Q8_0
    bits_per_weight: 8.5
    priority: MEDIUM (recommended for SKU2 only)

  - format: Q3_K_M
    bits_per_weight: 3.5 (mixed)
    priority: LOW (lower quality)

  - format: Q2_K
    bits_per_weight: 2.5
    priority: LOW (lower quality)
```

### SOA Layout Requirement (Q2_K through Q5_K_M)

MoE expert weights MUST be stored in Structure-of-Arrays (SOA) layout:

**Standard GGUF layout** (per-expert):
```
expert_0: {gate_weight, up_weight, down_weight}
expert_1: {gate_weight, up_weight, down_weight}
...
expert_255: {gate_weight, up_weight, down_weight}
```

**Required SOA layout** (per-weight-type):
```
gate_experts:  [e0_gate, e1_gate, ..., e255_gate]   (all same dtype)
up_experts:    [e0_up, e1_up, ..., e255_up]         (all same dtype)
down_experts:  [e0_down, e1_down, ..., e255_down]   (may be mixed)
```

Loader MUST convert from GGUF's per-expert layout to SOA during weight loading.

---

## 4. Validated Workloads

### Priority Workloads

- **WL-04** (Agentic coding — 8K -> 500 tokens, 3+ turns)
  - Required validation: Q4_K_M (SKU1), Q5_K_M (SKU2)
  - Performance targets: TTFT < 1.0s, TPS > 30 tok/s

- **WL-01** (Single-turn Q&A — 512 -> 256 tokens, 1 turn)
  - Required validation: Q6_K (SKU1), Q8_0 (SKU2)
  - Performance targets: TTFT < 0.1s, TPS > 35 tok/s

- **WL-06** (Long-context summarization — 32K -> 512 tokens, 1 turn)
  - Required validation: Q4_K_M (SKU1), Q6_K (SKU2)
  - Performance targets: TTFT < 20s, TPS > 30 tok/s

### Validation Criteria

Each quantization format MUST be validated on at least one workload with:
- TTFT and TPS measurements within +/-20% of roofline predictions
- Memory footprint verification (actual vs predicted within +/-5%)
- Quality assessment (perplexity or task-specific metrics vs baseline)

---

## 5. Features Exercised

### Feature 1: MoE Expert Routing (256 experts, top-8)

**Requirements**:
- MUST implement top-8 expert selection per token via FP32 softmax over 256 experts
- MUST implement expert union loading during prefill:
  - Formula: `E_union(T) = 256 * (1 - (1 - 8/256)^T)`
  - At T >= 128 tokens: E_union ~ 256 (all experts loaded)
- MUST implement active expert loading during decode (only 8 experts per token)

**Performance implications**:
- Prefill bandwidth dominated by expert union (all 256 experts loaded via birthday problem at T>=128)
- Decode bandwidth: 8 active experts + 1 shared expert (~540-653 MB for Q4_K_M depending on variant)

### Feature 2: Hybrid GDN + FA Layer Scheduling

**Requirements**:
- MUST implement 40-layer hybrid architecture: 30 GatedDeltaNet (GDN) + 10 Full Attention (FA)
- MUST determine layer type by rule: `is_fa = (layer_index + 1) % 4 == 0`
  - FA layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 (10 total)
  - GDN layers: all others (30 total)

**Memory implications**:
- GDN state: 30 layers x 32 n_v_heads x 128 s_k x 128 s_v x 4 bytes (FP32) = 30 MB fixed
- KV cache: 10 FA layers x 2 KV heads x 256 head_dim x 2 bytes (FP16) x context_length

### Feature 3: GDN Recurrent State Management

**Requirements**:
- MUST allocate 30 MB FP32 buffer for GDN recurrent state (context-independent)
- MUST persist state across decode steps (not recomputed each token)
- MUST maintain FP32 precision (no quantization, numerical stability requirement)

### Feature 4: Selective KV Cache Allocation

**Requirements**:
- MUST allocate KV cache ONLY for 10 FA layers (not all 40 layers)
- MUST skip KV cache allocation for 30 GDN layers
- Formula: `KV_size = 10 layers x 2 KV_heads x 256 head_dim x 2 (K+V) x 2 bytes (FP16) x context_length = 20,480 x context_length bytes`

**Correctness verification**:
- At 8K context: 20,480 x 8,192 = 160 MB (not 640 MB if all layers)
- At 32K context: 20,480 x 32,768 = 640 MB (not 2.5 GB if all layers)

### Feature 5: Mixed Precision Quantization

**Requirements**:
- MUST support per-tensor dtype dispatch within single GGUF file
- MUST preserve FP32 precision for numerically sensitive components:
  - Router: 256-expert softmax weights (FP32)
  - RMS norms: all layer norms (FP32)
  - GDN alpha/beta: gating parameters (FP32)
- LM head uses per-format quantization (Q6_K for Q4_K_M, Q5_K for Q5_K_M) — NOT F32

### Feature 6: MTP Speculative Decoding

**Requirements**:
- MTP (Multi-Token Prediction) uses the draft head embedded in the GGUF.
- Draft depth is limited because verifying more draft tokens loads the union of the experts each token selects. With 256 experts the union grows quickly: the MTP roofline analysis (`roofline/Qwen36_35B_A3B_MTP_Roofline_Analysis.md`) finds k=2 chained drafts the best depth on this hardware and quantization (measured 1.50x TPS, acceptance 0.928 per draft), k=1 gives about 1.40x, and k=3 hits the expert-union cliff with no further gain.

**Note**: MTP is optional; core model support (Features 1-5) comes first.

---

## 6. Constraints & Limitations

### Architecture Constraints

#### Constraint 1: MTP Draft Depth Limitation
**Requirement**: MTP draft depth is capped for this MoE model because of expert-union bandwidth growth.

**Rationale**: at 256 experts, verifying k drafted tokens reads the union of the experts selected across k+1 positions, which approaches 2x the single-token expert traffic at k=1 and keeps growing. The roofline analysis shows the extra bandwidth cancels the extra accepted tokens beyond k=2 (see `roofline/Qwen36_35B_A3B_MTP_Roofline_Analysis.md`, section 5.3).

#### Constraint 2: GDN State Precision Requirement
**Requirement**: GDN recurrent state MUST remain FP32 regardless of weight quantization.

**Rationale**: Numerical stability
- FP32: Stable for 100K+ tokens
- FP16: Divergence after ~200 tokens due to accumulated rounding errors

#### Constraint 3: KV Cache Selective Allocation
**Requirement**: KV cache MUST be allocated only for FA layers (10 layers), NOT all layers (40 layers).

**Rationale**: Memory efficiency
- Correct (10 FA layers): 160 MB @ 8K context
- Incorrect (40 all layers): 640 MB @ 8K context (4x waste)

### Hardware Constraints

#### Constraint 4: Memory Capacity Boundaries
**Requirement**: Model selection MUST validate against available memory before loading.

**SKU1 (32GB total, ~28GB GPU usable) safe limits**:
| Format | Peak @ 32K | Status | Max Recommended Context |
|--------|------------|--------|-------------------------|
| Q4_K_M | 23.9 GB | SAFE | 32K tokens |
| Q5_K_M | 25.9 GB | SAFE | 32K tokens |
| Q6_K | 29.9 GB | EXCEEDS | N/A (use SKU2) |
| Q8_0 | 37.9 GB | EXCEEDS | N/A (use SKU2) |

**SKU2 (64GB total, ~50GB GPU usable) safe limits**:
| Format | Peak @ 32K | Status | Max Recommended Context |
|--------|------------|--------|-------------------------|
| Q4_K_M | 23.9 GB | SAFE | 100K+ tokens |
| Q5_K_M | 25.9 GB | SAFE | 100K+ tokens |
| Q6_K | 29.9 GB | SAFE | 100K+ tokens |
| Q8_0 | 37.9 GB | SAFE | 64K tokens |

#### Constraint 5: Memory Bandwidth Bottleneck
**Requirement**: All quantization formats are memory-bound on 135 GB/s Panther Lake.

**Implication**: TPS scales linearly with bandwidth reduction (lower-bit quant = higher TPS).

---

## 7. Roofline Analysis: Optimization Targets

> **Purpose**: Roofline analysis guides optimization target definition. Findings derived from hardware specifications (135 GB/s bandwidth, 60 TFLOPS FP16, 444 FLOP/byte ridge point) and model architecture analysis.

#### Finding 1: Decode is Memory-Bound (All Formats)

- Ridge point: 444 FLOP/byte (60 TFLOPS / 135 GB/s)
- Decode arithmetic intensity: 4.0-8.0 FLOP/byte (all formats)
- **Conclusion**: Decode is memory-bound (AI << ridge) -> TPS scales with bandwidth reduction

**Performance predictions** (100% theoretical roofline -> 80% realistic target):
| Format | BW/token | Time/token | 100% Roofline TPS | **80% Optimization Target** |
|--------|----------|------------|-------------------|----------------------------|
| Q4_K_M (standard) | 2.58 GB | 19.1 ms | 52 tok/s | **42 tok/s** |
| Q4_K_M (UD variant) | 2.85 GB | 21.1 ms | 47 tok/s | **38 tok/s** |
| Q5_K_M | 3.18 GB | 23.6 ms | 42 tok/s | **34 tok/s** |
| Q6_K | 3.78 GB | 28.0 ms | 36 tok/s | **29 tok/s** |
| Q8_0 | 4.98 GB | 36.9 ms | 27 tok/s | **22 tok/s** |

> **Note**: Q4_K_M and Q5_K_M predictions derived from actual per-tensor extraction via GGUF header parsing. UD-Q4_K_M has higher BW due to Q8_0 attention weights.

**Note**: 80% is realistic target accounting for kernel overhead, memory access patterns, and scheduling inefficiencies.

#### Finding 2: Attention Weights Dominate Decode Time (~34%)

**Bottleneck breakdown** (UD-Q4_K_M @ 8K context):
| Component | BW/token | % Total | Priority |
|-----------|----------|---------|----------|
| **Attention weights (Q8_0)** | **680 MB** | **33.8%** | **CRITICAL** |
| **Active experts (8 of 256, Q4_K)** | **540 MB** | **26.8%** | **CRITICAL** |
| **LM head (Q6_K)** | **394 MB** | **19.6%** | HIGH |
| KV cache (10 FA layers @ 8K) | 160 MB | 8.0% | MEDIUM |
| Shared expert (Q8_0) | 128 MB | 6.3% | MEDIUM |
| Router (F32) | 80 MB | 4.0% | LOW |
| State (GDN, FP32) | 30 MB | 1.5% | LOW |
| **Total** | **~2,012 MB** | **100%** | -- |

#### Finding 3: Expert Union Drives Prefill Bandwidth

- Birthday problem: E_union(T) = 256 x (1 - (1 - 8/256)^T)
- At T=128 tokens: E_union ~ 256 (all experts loaded)
- Expert union size @ Q4_K_M: 256 experts x 92 MB/expert = 23.5 GB

**Prefill bandwidth** (WL-04: 8K tokens):
| Component | BW | Time @ 135 GB/s | % TTFT |
|-----------|-----|-----------------|--------|
| Expert union (256) | 23.5 GB | 0.17 s | **85%** |
| Attention weights | 1.7 GB | 0.013 s | 6% |
| Other | 2.0 GB | 0.015 s | 9% |
| **Total** | **27.2 GB** | **~0.20 s** | **100%** |

#### Finding 4: Memory Capacity Limits Format Choice

**Memory headroom** (@ 32K context):
| Format | Peak Memory | SKU1 (28GB usable) | SKU2 (50GB usable) |
|--------|-------------|---------------------|---------------------|
| Q4_K_M | 23.9 GB | 4.1 GB headroom | 26.1 GB headroom |
| Q5_K_M | 25.9 GB | 2.1 GB headroom | 24.1 GB headroom |
| Q6_K | 29.9 GB | Exceeds by 1.9 GB | 20.1 GB headroom |
| Q8_0 | 37.9 GB | Exceeds by 9.9 GB | 12.1 GB headroom |

#### Finding 5: Context Length Scaling

**Memory growth** (Q4_K_M):
| Context | KV Cache | Total Memory | SKU1 (28GB)? | SKU2 (50GB)? |
|---------|----------|--------------|--------------|--------------|
| 8K | 160 MB | 23.4 GB | Yes | Yes |
| 16K | 320 MB | 23.5 GB | Yes | Yes |
| 32K | 640 MB | 23.9 GB | Yes | Yes |
| 64K | 1,280 MB | 24.6 GB | Yes | Yes |
| 128K | 2,560 MB | 26.0 GB | Tight | Yes |

### Future Optimization Opportunities

| Opportunity | Priority | Expected Gain | Description |
|-------------|----------|---------------|-------------|
| Attention optimization | HIGH | +10-20% TPS | Quantize attention from Q8_0 to Q6_K or kernel fusion |
| LM Head further quantization | MEDIUM | +5-10% TPS | Q6_K -> Q4_K (saves ~100 MB/token) |
| Kernel fusion | MEDIUM | +5-10% TPS | Fuse attention+RoPE+norm into single kernel |
| INT8 KV cache | LOW | +2-5% TPS | Dynamic quantization for long contexts |

---

## 8. Correctness Contract

The following correctness invariants MUST be satisfied:

```yaml
correctness_claims:
  - id: moe-expert-union-prefill
    type: forward_invariant
    claim: "Prefill MUST load expert union E_union(T) based on birthday problem, not just top-K active experts"
    failure_mode: "If only top-K (8) experts loaded during prefill: memory BW underestimated by 32x, prefill incorrectly classified as compute-bound, TTFT prediction off by 10x"
    validation_method: "Instrument expert loading during prefill, verify E_union(128) ~ 256"
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/config.rs            # ModelConfig: n_experts, n_experts_used parsed from GGUF
      - laiath/crates/laiath-engine-base/src/model/layers/moe_qwen.rs   # top-8 routing dispatch
      - laiath/crates/laiath-engine-base/src/model/forward/mod.rs       # per-layer forward dispatch

  - id: gdn-state-fp32-precision
    type: loader_invariant
    claim: "GDN recurrent state MUST remain FP32 regardless of weight quantization"
    failure_mode: "If GDN state quantized to FP16: numerical divergence after ~200 tokens, recurrent stability breaks, output quality degrades on long sequences"
    validation_method: "Unit test: assert state buffer dtype == FP32; Integration test: 1000-token generation, verify no divergence"
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/gdn_state_pool.rs          # GdnStatePool with f32 device buffers
      - laiath/crates/laiath-cache/src/cache.rs                               # gdn_states: f32 state
      - laiath/crates/laiath-engine-base/src/model/layers/gdn.rs              # GDN layer forward (f32 state)

  - id: kv-cache-fa-only
    type: forward_invariant
    claim: "KV cache MUST be allocated ONLY for 10 FA layers, NOT all 40 layers"
    failure_mode: "If KV cache allocated for all 40 layers: memory usage inflated by 4x (640 MB vs 160 MB @ 8K), may exceed hardware limit at 32K context"
    validation_method: "Unit test: assert KV size == 20,480 x context; Integration test: measure actual memory footprint"
    code_refs:
      - laiath/crates/laiath-cache/src/cache.rs    # KV alloc only for LayerType::FullAttention; GDN gets None

  - id: layer-schedule-fa-every-4th
    type: forward_invariant
    claim: "Layer type MUST be determined by rule: is_fa = (layer_index + 1) % 4 == 0"
    failure_mode: "If layer schedule incorrect: mismatch with pretrained weights, output garbage, NaN loss"
    validation_method: "Unit test: verify layer_types[3]==FA, layer_types[7]==FA, ..., layer_types[39]==FA; all others GDN"
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/config.rs   # full_attention_interval parsing + layer_types build

  - id: mixed-quant-fp32-preservation
    type: quant_invariant
    claim: "Router, norms, GDN alpha/beta MUST remain FP32 in all quantization formats"
    failure_mode: "If router quantized: expert selection instability; If norms quantized: training instability, NaN gradients"
    validation_method: "Unit test: assert dtype == F32 for each component across all quantization formats"
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/layers/precision.rs  # precision dispatch per component
      - laiath/crates/laiath-engine-base/src/model/weights.rs           # layer_tensor_names_qwen dtype dispatch

  - id: soa-layout-expert-weights
    type: loader_invariant
    claim: "MoE expert weights MUST be converted to SOA layout during loading for formats Q2_K through Q5_K_M"
    failure_mode: "If SOA conversion incorrect: expert weight indexing broken, wrong experts activated, output garbage"
    validation_method: "Unit test: verify expert_i weights are contiguous in memory per weight-type (gate, up, down)"
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/weights.rs   # convert_moe_q4k_to_soa, convert_moe_q5k_to_soa, convert_moe_q8_0_to_soa
```

### Test Coverage Requirements

#### Unit Tests (per-component correctness)
- Expert union calculation (formula validation)
- GDN state buffer dtype (must be FP32)
- KV cache size calculation (10 layers only, not 40)
- Layer type scheduling (FA every 4th layer)
- Mixed quantization preservation (FP32 for critical components)
- SOA layout conversion (expert weights contiguous)

#### Integration Tests (E2E behavior)
- Prefill expert union loading (measure actual experts loaded)
- GDN state numerical stability (1000+ token generation)
- Memory footprint validation (measure vs predicted @ 8K, 16K, 32K)
- Performance validation (TTFT and TPS within +/-20% of roofline predictions)

#### Workload Tests (per Section 4)
- WL-04 validation: Q4_K_M on SKU1, Q5_K_M on SKU2
- WL-01 validation: Q6_K on SKU1, Q8_0 on SKU2
- WL-06 validation: Q4_K_M on SKU1, Q6_K on SKU2

---

## 9. Code Path Citations

> **Purpose**: Anchor the "Production" claim with resolvable `laiath/crates/**/*.rs`
> code paths for the loader, forward pass and runtime support of Qwen3.6-35B-A3B.
> Paths and symbol names are given instead of line numbers, which drift.

### 9.1 GGUF Loader & Architecture Detection

| Requirement | Code Path | Symbol |
|-------------|-----------|--------|
| Architecture string parsing (`general.architecture`) | `laiath/crates/laiath-model/src/gguf.rs` | `open`, `get_str("general.architecture")` |
| `"qwen35moe"` architecture dispatch | `laiath/crates/laiath-engine-base/src/model/arches.rs` | arch table |
| `ModelConfig` construction from GGUF metadata | `laiath/crates/laiath-engine-base/src/model/config.rs` | `ModelConfig` (MoE parse, `full_attention_interval`, `layer_types`) |
| Weight loading entry point | `laiath/crates/laiath-engine-base/src/model/weights.rs` | `load_global`, `ModelWeights::load` |
| Per-tensor dtype dispatch | `laiath/crates/laiath-engine-base/src/model/weights.rs` | `layer_tensor_names_qwen` |
| SOA layout conversion (MoE experts) | `laiath/crates/laiath-engine-base/src/model/weights.rs` | `convert_moe_q4k_to_soa`, `convert_moe_q5k_to_soa`, `convert_moe_q8_0_to_soa` |

### 9.2 Forward Pass & Layer Scheduling

| Requirement | Code Path | Symbol |
|-------------|-----------|--------|
| Hybrid GDN+FA forward dispatch | `laiath/crates/laiath-engine-base/src/model/forward/mod.rs` | `layer_types` iteration |
| GDN layer implementation | `laiath/crates/laiath-engine-base/src/model/layers/gdn.rs` | (module) |
| FA layer (attention) implementation | `laiath/crates/laiath-engine-base/src/model/layers/attention_qwen.rs` | (module) |
| MoE expert routing (top-8) | `laiath/crates/laiath-engine-base/src/model/layers/moe_qwen.rs` | (module) |
| MTP speculative decoding | `laiath/crates/laiath-engine-base/src/model/mtp_qwen.rs` | Qwen3.6 MoE topology match |

### 9.3 Cache & State Management

| Requirement | Code Path | Symbol |
|-------------|-----------|--------|
| KV cache: FA-only allocation | `laiath/crates/laiath-cache/src/cache.rs` | `LayerType` match: FA gets KV, GDN gets none |
| GDN state pool (FP32 buffers) | `laiath/crates/laiath-engine-base/src/model/gdn_state_pool.rs` | `GdnStatePool` |
| GDN state persistence across decode | `laiath/crates/laiath-engine-base/src/model/gdn_state_pool.rs` | `fork_from` (device-to-device copy) |

### 9.4 GPU Kernels (SYCL/ESIMD)

| Requirement | Code Path |
|-------------|-----------|
| MoE batched GEMV (Q4_K) | `laiath/crates/laiath-kernels/sycl/esimd_moe_batched.cpp` |
| MoE batched GEMV (Q4_0) | `laiath/crates/laiath-kernels/sycl/esimd_moe_batched_q4_0.cpp` |
| GDN kernel (ESIMD) | `laiath/crates/laiath-kernels/sycl/esimd_gated_delta_net.cpp` |
| GDN kernel (fallback) | `laiath/crates/laiath-kernels/sycl/gated_delta_net.cpp` |
| Attention int4 kernel | `laiath/crates/laiath-kernels/sycl/esimd_attention_int4.cpp` |
| Dequant matvec (decode) | `laiath/crates/laiath-kernels/sycl/esimd_dequant_matvec.cpp` |

### 9.5 Integration Tests (evidence of E2E execution)

| Test | Code Path |
|------|-----------|
| E2E forward (Qwen3.6) | `laiath/crates/laiath-core/tests/e2e_forward_test.rs` |
| E2E generate | `laiath/crates/laiath-core/tests/e2e_generate_cached_test.rs` |
| GDN state pool lifecycle | `laiath/crates/laiath-engine-base/tests/gdn_state_pool_test.rs` |
| GDN lifecycle audit | `laiath/crates/laiath-engine-base/tests/gdn_lifecycle_audit_test.rs` |
| MoE router tensor | `laiath/crates/laiath-core/tests/moe_router_tensor_test.rs` |
| Streaming MoE | `laiath/crates/laiath-core/tests/streaming_moe_test.rs` |
| Continuous-batching batch-N | `laiath/crates/laiath-core/tests/cb_batch_n_ud_equiv_test.rs` |

---

## APPENDIX A: Roofline Analysis Summary

### Hardware Specifications

| SKU | Total Unified Memory | GPU Usable | OS + Overhead | Bandwidth | Compute | Ridge Point |
|-----|----------------------|------------|---------------|-----------|---------|-------------|
| SKU1 | 32 GB | ~28 GB | ~4 GB | 135 GB/s | 60 TFLOPS FP16 | 444 FLOP/byte |
| SKU2 | 64 GB | ~50 GB | ~14 GB | 135 GB/s | 60 TFLOPS FP16 | 444 FLOP/byte |

**Architecture**: Panther Lake UMA (Unified Memory Architecture) — CPU and GPU share the same physical RAM.

**Critical insight**: SKU2 has same bandwidth and compute as SKU1, only memory capacity differs. The two SKU rows are planning assumptions of this document (labels, not vendor specifications); bandwidth and compute are the platform figures used throughout.

### Memory Footprint Predictions

| Format | Weights | KV@8K | KV@32K | GDN | Act | Overhead | Peak@8K | Peak@32K | SKU1 (28GB)? | SKU2 (50GB)? |
|--------|---------|-------|--------|-----|-----|----------|---------|---------:|--------------|--------------|
| Q4_K_M | 21 GB | 0.16 | 0.62 | 0.03 | 0.20 | 2.0 | **23.4 GB** | **23.9 GB** | Fits | Fits |
| Q5_K_M | 23 GB | 0.16 | 0.62 | 0.03 | 0.20 | 2.0 | **25.4 GB** | **25.9 GB** | Fits | Fits |
| Q6_K | 27 GB | 0.16 | 0.62 | 0.03 | 0.20 | 2.0 | **29.4 GB** | **29.9 GB** | Exceeds | Fits |
| Q8_0 | 35 GB | 0.16 | 0.62 | 0.03 | 0.20 | 2.0 | **37.4 GB** | **37.9 GB** | Exceeds | Fits |

### Performance Predictions

#### Decode @ 8K Context (Memory-Bound)

| Format | BW/token | Time/token | 100% Roofline TPS | **80% Target TPS** | SKU1? | SKU2? |
|--------|----------|------------|-------------------|-----------------------|-------|-------|
| Q2_K | 1.39 GB | 10.3 ms | 97 tok/s | **78 tok/s** | Yes | Yes |
| Q3_K_M | 1.95 GB | 14.4 ms | 69 tok/s | **55 tok/s** | Yes | Yes |
| Q4_K_M | 2.58 GB | 19.1 ms | 52 tok/s | **42 tok/s** | Yes | Yes |
| Q5_K_M | 3.18 GB | 23.6 ms | 42 tok/s | **34 tok/s** | Yes | Yes |
| Q6_K | 3.78 GB | 28.0 ms | 36 tok/s | **29 tok/s** | No | Yes |
| Q8_0 | 4.98 GB | 36.9 ms | 27 tok/s | **22 tok/s** | No | Yes |

#### TTFT Predictions (WL-04: 8K -> 500 tokens)

| Format | Prefill (8K) | First Decode | 100% Roofline TTFT | **80% Target TTFT** |
|--------|--------------|--------------|--------------------|-----------------------|
| Q4_K_M | 0.17 s | 0.019 s | 0.19 s | **0.24 s** |
| Q5_K_M | 0.22 s | 0.024 s | 0.24 s | **0.30 s** |
| Q6_K | 0.26 s | 0.028 s | 0.29 s | **0.36 s** |
| Q8_0 | 0.35 s | 0.037 s | 0.39 s | **0.49 s** |

---

## APPENDIX B: Quantization Format Selection Guide

### Quick Selector Flowchart

```
START: Choose quantization format
|
+-- Do you have SKU2 (64GB)?
|  +-- YES -> Priority?
|  |  +-- Quality-first -> Q8_0 (27 tok/s)
|  |  +-- Balanced -> Q6_K (36 tok/s) RECOMMENDED
|  |
|  +-- NO (SKU1, 32GB) -> Priority?
|     +-- Speed-first -> Q4_K_M (52 tok/s) RECOMMENDED
|     +-- Balanced -> Q5_K_M (42 tok/s)
|     +-- Quality-first -> Q6_K (36 tok/s)
```

### Workload-Specific Recommendations

| Workload | SKU1 | SKU2 | Rationale |
|----------|------|------|-----------|
| **WL-04** (Agentic, 8K->500) | Q4_K_M | Q5_K_M | Speed critical for 500-token generation |
| **WL-01** (Q&A, 512->256) | Q6_K | Q8_0 | Quality matters for single-turn |
| **WL-06** (Long, 32K->512) | Q4_K_M | Q6_K | Memory pressure at 32K |

### Performance vs Quality Tradeoff

| Format | TPS | Quality vs FP16 | SKU1 Recommendation | SKU2 Recommendation |
|--------|-----|-----------------|---------------------|---------------------|
| Q2_K | 97 tok/s | not measured | Not recommended | Not recommended |
| Q3_K_M | 69 tok/s | not measured | Speed-critical only | Speed-critical only |
| Q4_K_M | 52 tok/s | not measured | **PRIMARY** | Alternative |
| Q5_K_M | 42 tok/s | not measured | Alternative | Alternative |
| Q6_K | 36 tok/s | not measured | Alternative | **PRIMARY** |
| Q8_0 | 27 tok/s | not measured | Tight memory | Alternative |

---

**Last Updated**: 2026-12-25
