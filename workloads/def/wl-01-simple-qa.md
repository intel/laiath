---
wl_id: WL-01
wl_name: Simple Q&A
last_reviewed: 2026-05-18
---

# WL-01: Simple Q&A

## Summary

**Model**: Qwen3.6-35B-A3B (Hybrid MoE: 30 GDN + 10 FA layers, 256 experts top-8, ~3B active/token)
**Hardware**: Intel Panther Lake iGPU (60 TFLOPs FP16, 135 GB/s peak / 105 GB/s measured, 28 GB UMA)
**Workload**: 512 input → 256 output tokens (single session, batch=1, cold cache)
**BW Anchors**: 135 GB/s spec peak / 105 GB/s measured decode; targets use 80% of 105 measured

### Configuration

| Aspect | Value | Notes |
|--------|-------|-------|
| **Model** | Qwen3.6-35B-A3B | MoE (256 experts, top-8) + Hybrid (30 GDN + 10 FA) |
| **Quantization** | Q4_K_M (UD) | Mixed precision GGUF |
| **Input / Output** | 512 / 256 tokens | ctx_avg = 512 + 128 = 640 |
| **BW Anchors** | 135 GB/s peak / 105 GB/s measured | Targets = 80% of 105 measured |
| **Turns** | 1 | Single turn, cold start |
| **Concurrency** | single | batch=1 |
| **Cache State** | cold | No prefix reuse |

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-01 enabled features (MTP draft head) are folded in. Subsequent sections
> may cite numbers but must NOT re-tabulate them.
>
> **Unit policy** (Golden Rule, skill §0): capacity is **binary** — bytes
> divided by `1024³` and labelled "GB" (= GiB). The 28 GB UMA SKU is
> `28 × 1024³ = 30,064,771,072 B` physically; that is the OOM threshold.
> BW is decimal (Step 5), not used here.
>
> **Methodology**: pure roofline (no implementation overhead). Pool model:
> paged KV pool (`shared_FA_backing`) + GDN slot pool. Activation uses
> per-block-type pools (FA + GDN + MoE, no cross-type reuse, conservative
> upper bound, topk_concurrent=8). `activation_per_token = 194,048 B`. Source:
> `skills/llm-roofline-analyzer/skill.md` Step 4.
>
> **Knobs**: C=1, MTP_enabled=yes (FA_layers_eff=11), radix_enabled=**no**
> (cold single-turn, no prefix reuse) → cushion=1, num_slots=C=1.
> T_chunk=512=input_tokens, so chunked == full.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (max_ctx = 768, kv_stride = 512):
- Paged KV: `total_blocks = 1 × ceil(768/64) × 1 + 8 = 20`; `total_slots = 1,280`;
  `shared_FA_backing = 2 × 11 × 1,280 × 512 × 2 = 28,835,840 B = 0.027 GB`
- GDN slot: `30 × 1 × (524,288 + 24,576) × 4 = 65,863,680 B = 0.061 GB`
- Activation: `194,048 × 1 × 512 + 993,280 = 100,345,856 B = 0.093 GB`

| Component | "GB" (= GiB) |
|-----------|-------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 |
| Paged KV pool (cushion=1, MTP=on) | 0.027 |
| GDN slot pool (num_slots=1) | 0.061 |
| Activation (chunked == full, T=512) | 0.093 |
| OS overhead | 1.000 |
| **TOTAL (act × 1)** | **22.241** |
| **TARGET (act × 2)** | **22.334** |
| **Headroom (target vs 28 GB)** | **5.67** |

### Roofline Targets — Prefill Phase (TTFT) — per-kernel max(BW, compute)

| Quant | Prefill Data | Compute (TF) | 100% peak (135 / 60 TF) | 100% measured (105 / 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|-------|-------------|---:|---:|---:|---:|---|
| Q4_K_M | 22,135 MB | 1.24 TF | **164 ms** | **211 ms** | **264 ms** | BW-bound at all 3 anchors |

**Prefill analysis**: At T=256, expert union activates all 256
experts (birthday problem). Total causal-aware FLOPs = 1.24 TF (linear
1.24 + SDP_causal 0.005), AI = 1.24e12 / 22.135e9 = 56 FLOP/byte. Below
all three ridges (444 @135/60, 286 @105/30, 250 @84/21) → **BW-bound
at all anchors**. TTFT = model_weights / bandwidth. At @30 TF measured
the compute path is only 41 ms (1.24/30) ≪ BW path 211 ms.

### Roofline Targets — Decode Phase (TPS / TPOT)

| Quant | Mode | Step BW (MB) | 100% @ 135 | 100% @ 105 | Target (80% @ 105) | TPOT @ 105 |
|-------|------|-------------|------------|------------|---------------------|------------|
| Q4_K_M | AR baseline | 2,761.46 | **48.9 tok/s** | **38.0 tok/s** | **30.4 tok/s** | 26.3 ms |
| Q4_K_M | MTP k=2 | 5,029.0 (round, corrected f32 GDN 1R+3W) | **74.9 tok/s** | **58.2 tok/s** | **46.6 tok/s** | 17.2 ms |

**MTP speedup**: 1.53× (Q4_K_M) over AR at ctx_avg=640. step_BW from v2 formula `2748.35 + 0.02049 × ctx_avg` (f32 GDN state AR: 126 MB, 30 layers × ~4.2 MB 1R+1W). MTP verify GDN: 252 MB (1R+3W f32, record at anchor+draft#1+draft#2 for fallback). Draft GDN: 8.4 MB (1 GDN layer, k=2, 1R+1W f32). MTP-KV per skill §6.3.1.

> **BW anchors**: 135 GB/s is the Panther Lake spec-sheet peak. 105 GB/s is the
> measured DRAM bandwidth under decode load (per reference roofline analysis).
> The 80% target accounts for kernel launch overhead and scheduling gaps on top
> of the measured BW.

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| M5 MTP k=2 | PRIMARY: 1.56× speedup, TPS: 38.9→60.6 @105 (50.0→77.9 @135) | **Required** |

### MTP Draft Model Configuration

```yaml
mtp_config:
  type: built_in  # Native draft head (mtp_num_hidden_layers: 1)
  architecture: 1 GatedDeltaNet layer + own Q4_0 LM head (separate GGUF)
  draft_quantization: Q4_0  # 0.5 bytes/weight
  draft_head_size_mb: 455
  kv_sharing: true  # FROZEN_KV — uses base model's KV cache
  state_sharing: true  # Shares GDN state with base model
  dedicated_embeddings: false  # Shares base embeddings
  draft_tokens_k: 2  # k=2 chained (production setting)
  alpha_measured: 0.928  # 334 accepted / 360 drafted
  e_accepted_per_round: 2.789  # 1 + α + α² = 1 + 0.928 + 0.861
  expert_union_verify: 23.3  # E_union(3) = 256×(1-(248/256)³) for verify step
  verify_step_composition:
    non_expert_fixed_mb: 1980.3  # GDN attn + FA attn + LM head + shared exp + routers + state + norms
    expert_union_mb: 1698.1  # 23.3 experts × 72.88 MB (40 layers × 1.822)
    kv_cache_mb: 13.1  # 0.02048 × ctx_avg(640)
    total_verify_mb: 3691.5
  draft_chain_composition:
    per_token_mb: 468.1  # 455 (draft GGUF: 1 GDN layer + own Q4_0 LM head) + 13.1 (KV@640)
    chain_total_mb: 936.2  # k=2 tokens
  round_total_mb: 4628  # verify(3691.5) + draft(936.2) = 4627.7
```

### Validated Configuration

```yaml
validated_config:
  speculative_decoding: ENABLED  # M5 MTP mandatory
  draft_tokens_N: 2  # k=2 optimal
  kv_cache:
    quantization: FP16  # Context too small to benefit from quant
    compression_ratio: 1x
  expert_cache:
    mode: "full"  # All experts GPU-resident
    coverage: 100%
  tiered_cache:
    enabled: false  # Single turn, no reuse
  prefix_sharing:
    enabled: false  # No prefix reuse
  memory_allocation:
    model_gb: 22.135  # Q4_K_M base (skill-verified GGUF file size)
    draft_head_gb: 0.477  # Q4_0 MTP head (skill-verified)
    kv_cache_mb: 15.7  # 0.02048 × 768 (max context)
    gdn_state_mb: 126  # Per session (30 layers × ~4.2 MB, f32 R+W)
    activations_mb: 3
    os_overhead_gb: 1.0
    total_gb: 23.69
    headroom_gb: 4.31  # 28 - 23.69
```

## 1. Purpose and Classification

**Category**: Baseline throughput (AR + MTP decode)

This workload measures single-turn Q&A performance with cold cache, establishing both autoregressive and MTP decode throughput baselines for simple interactions. It represents the most common production scenario: independent requests with short context. MTP k=2 is the mandatory optimization delivering 1.55× speedup.

## 2. Expected Metrics and Thresholds

```yaml
thresholds:
  # Prefill (TTFT)
  ttft_ms_roofline_135: 184  # Q4_K_M TTFT @ 135 (prefill 164 + decode 19.97)
  ttft_ms_roofline_105: 236  # Q4_K_M TTFT @ 105 (prefill 211 + decode 25.68)
  ttft_ms_target: 296  # 80% of 105 measured (236 / 0.80)
  # Decode AR (based on 105 GB/s measured BW)
  decode_tok_s_roofline_135: 48.9  # Q4_K_M AR @ 100% peak (v2 formula f32 GDN state, ctx_avg=640)
  decode_tok_s_roofline_105: 38.0  # Q4_K_M AR @ 100% measured
  decode_tok_s_target: 30.4  # 80% of 105 measured
  # Decode MTP (based on 105 GB/s measured BW)
  mtp_tok_s_roofline_135: 74.9  # Q4_K_M MTP k=2 @ 100% peak (f32 GDN 1R+3W)
  mtp_tok_s_roofline_105: 58.2  # Q4_K_M MTP k=2 @ 100% measured
  mtp_tok_s_target: 46.6  # 80% of 105 measured
  mtp_speedup_min: 1.53  # Over AR baseline
  mtp_alpha_min: 0.92  # Draft acceptance rate
  # Memory (roofline targets, activation × 2 policy; chunked == full at T=512)
  memory_gb_max: 22.33            # Q4_K_M target (binary GiB, act×2; v2 paged-pool, MTP on, radix off)
  memory_gb_floor_chunked: 22.24  # roofline floor (binary GiB, act×1), Q4_K_M
  ctx_avg_tokens: 640  # 512 input + 128 avg output
```

## 3. How to Run

```bash
# AR baseline
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-tokens 256 \
  --input-file tests/inputs/wl-01-simple-qa.jsonl

# MTP k=2
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-tokens 256 \
  --mtp-k 2 \
  --input-file tests/inputs/wl-01-simple-qa.jsonl
```

## 4. Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-01"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-01.jsonl
  - name: ttft_measured
    regex: "ttft_ms=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-01.jsonl
  - name: mtp_round
    regex: "mtp_round.*alpha=(\\d+\\.\\d+).*e_accepted=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-01.jsonl
  - name: memory_peak
    regex: "peak_memory_gb=[\\d\\.]+"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-01.jsonl
```

## 5. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-18T00:00:00Z
    run_artifact: null
```

## 6. Ownership and Canonicity

- This is the canonical workload doc for WL-01.
- Supersedes: `none`

## 7. Related Workloads

- Extends: baseline decode benchmark
- Depends on: M5 MTP feature
- Extended by: WL-07 (MTP at 8K context), WL-02 (multi-turn warm cache)

## 8. Correctness Contract

```yaml
correctness_claims:
  - id: simple-qa-mtp-throughput
    type: throughput_invariant
    claim: "MTP decode throughput MUST exceed 48.5 tok/s (80% of 60.6 @ 105 measured) for Q4_K_M"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-01.rs
    expected_markers:
      - decode_complete
      - mtp_round
    failure_mode: "MTP round efficiency regression or acceptance rate degradation"
    owner_lens: performance
  - id: simple-qa-ar-throughput
    type: throughput_invariant
    claim: "AR decode throughput MUST exceed 31.1 tok/s (80% of 38.9 @ 105 measured) for Q4_K_M"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-01.rs
    expected_markers:
      - decode_complete
    failure_mode: "Base decode BW utilization regression"
    owner_lens: performance
  - id: simple-qa-ttft
    type: latency_invariant
    claim: "TTFT MUST stay below 281ms for cold 512-token prefill (80% of 225ms TTFT @ 105 measured) Q4_K_M"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-01.rs
    expected_markers:
      - ttft_measured
    failure_mode: "Prefill BW utilization regression"
    owner_lens: performance
```

## 9. Test Cases

### TC-Release: MTP Decode TPS (Release Headline)

**Purpose**: Single-config release-headline test for MTP decode throughput at WL-01's nominal shape. Subset of TC-02; reported alongside release notes.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- Input / Output: 512 / 256 tokens (ctx_avg = 640)
- Mode: MTP k=2, α = 0.928, draft Q4_0
- Cache: cold; Concurrency: single
- Quant: Q4_K_M (UD)

**Pass criteria** (1 row; 80% target = release headline):

| Mode | ctx_avg | round_BW (MB) | round_ms@105 (80% target) | TPS_MTP target | Memory chunked target (GiB) |
|---|---:|---:|---:|---:|---:|
| MTP k=2 | 640 | 5,029.0 | 59.87 | **46.6 tok/s** | 22.333 |

**Reported metric**: MTP decode TPS at 80% × @105 measured = **46.6 tok/s** (single-session, cold cache, ctx_avg=640). 100% roofline reference = 58.2 tok/s @105.

---

### TC-01: AR Baseline TPS
**Purpose**: Verify autoregressive decode throughput meets roofline target

**Parameter spectrum**:
| Parameter | Range | Unit |
|-----------|-------|------|
| Input tokens | 256, 512, 768 | tokens |
| Output tokens | 128, 256 | tokens |
| Temperature | 0.0, 0.7 | - (sampler-only; not in target rows) |

**Pass criteria** (Cartesian Input × Output; targets = 80% × TPS_roofline @ 105 measured):

| Input | Output | ctx_avg | TPS@105 | Target 80% (tok/s) | TPOT (ms) | Memory target (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 128 | 320 | 39.0 | 31.2 | 25.6 | 22.233 |
| 256 | 256 | 384 | 39.0 | 31.2 | 25.7 | 22.236 |
| 512 | 128 | 576 | 38.9 | 31.1 | 25.7 | 22.331 |
| 512 | 256 | 640 | 38.9 | 31.1 | 25.7 | 22.333 |
| 768 | 128 | 832 | 38.8 | 31.1 | 25.7 | 22.336 |
| 768 | 256 | 896 | 38.8 | 31.1 | 25.7 | 22.339 |

### TC-02: MTP k=2 Speedup Validation
**Purpose**: Verify MTP achieves target speedup over AR

**Parameter spectrum**:
| Parameter | Range | Unit |
|-----------|-------|------|
| Draft tokens (k) | 1, 2, 3 | tokens |
| Input tokens | 512 | tokens (fixed) |
| Output tokens | 256 | tokens (fixed) |

**Pass criteria** (per k row, ctx_avg=640, α=0.928):

| k | E_union(k+1) | round_BW (MB) | round_ms@105 | E[accepted] | TPS_MTP@105 | Target 80% (tok/s) | Speedup vs AR (38.9) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.7 | 3771.83 | 35.92 | 1.928 | 53.7 | 42.9 | 1.380× |
| 2 | 23.3 | 4838.79 | 46.08 | 2.789 | 60.5 | 48.4 | 1.555× |
| 3 (theoretical) | 30.7 | 5890.46 | 56.10 | 3.588 | 64.0 | 51.2 | 1.644× |
| 3 (measured-style ~54% accept) | 30.7 | 5890.46 | 56.10 | 1.989 | 35.5 | — | 0.911× (regress) |

Production setting is k=2. k=3 in practice regresses below AR baseline due to alpha decay; per per-WL roofline §5.5. Acceptance rate gate (k=2): α ≥ 0.92 (mean target 0.928).

### TC-03: TTFT Cold Prefill
**Purpose**: Validate prefill latency for BW-bound short-input regime

**Parameter spectrum**:
| Parameter | Range | Unit |
|-----------|-------|------|
| Input tokens | 256, 512 | tokens |
| Cache state | cold | - (fixed) |
| Model | Q4_K_M (UD) | - (fixed) |

**Pass criteria** (per Input row; BW-bound floor 210.81 ms + first_decode):

| Input | prefill_BW (ms) | first_decode (ms) | TTFT@105 (ms) | Target 80% (ms) | Memory target (GiB) |
|---:|---:|---:|---:|---:|---:|
| 256 | 210.81 | 25.63 | 236.44 | 295.6 | 22.236 |
| 512 | 210.81 | 25.68 | 236.49 | 295.6 | 22.333 |

### TC-04: Memory Peak Validation
**Purpose**: Confirm memory usage within budget across MTP on/off

**Parameter spectrum**:
| Parameter | Range | Unit |
|-----------|-------|------|
| Model | Q4_K_M (UD) | - (fixed) |
| MTP | enabled, disabled | - |
| Output length | 256 | tokens (fixed) |

**Pass criteria** (per MTP row; binary GiB; act × 2 target; chunked == full at T=512):

| MTP | FA_eff | Weights (GiB) | KV pool (GiB) | GDN pool (GiB) | act × 2 (GiB) | OS (GiB) | TARGET (GiB) | Floor act × 1 (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| disabled | 10 | 20.614 | 0.024 | 0.061 | 0.187 | 1.000 | **21.886** | 21.793 |
| enabled  | 11 | 21.059 | 0.027 | 0.061 | 0.187 | 1.000 | **22.334** | 22.241 |

No OOM errors at any spectrum point.

---

## Appendix A: Decode Bandwidth Breakdown (Q4_K_M UD)

### AR Baseline (per-token, ctx_avg=640)

| Component | MB/step | % of Total | Notes |
|-----------|---------|-----------|-------|
| GDN attention weights (30 layers, Q8_0) | 765.0 | 29.7% | 30 × (qkv + gate + ssm_out) Q8_0 |
| Active routed experts (8/256, 40 layers) | 583.0 | 22.6% | 40 × top-8/256 × (gate Q4_K + up Q4_K + down Q5_K) |
| LM head (Q6_K) | 394.1 | 15.3% | 248320 × 2048 × 0.8125 bpw |
| FA attention weights (10 layers, Q8_0) | 276.2 | 10.7% | 10 × (Q+K+V+O) projections |
| SSM/conv1d misc (40 layers, mixed) | 273.6 | 10.6% | 40 × (ssm_a, ssm_alpha, ssm_beta, ssm_dt, conv1d) |
| Shared expert (40 layers, Q8_0) | 127.6 | 5.0% | Always active, 3×512×2048×1.0625 |
| Routers (40 layers, F32) | 80.0 | 3.1% | 40 × 256×2048×4 |
| GDN state (read+write, 30 layers) | 126.0 | 4.5% | 30 × ~4.2 MB recurrent (f32 R+W) |
| KV cache (10 FA layers) | 13.1 | 0.5% | 0.02048 × 640 |
| Norms (F32) | 0.8 | 0.0% | 101 tensors, numerically sensitive |
| **TOTAL (v2 formula, f32 GDN state)** | **2,761.46** | **100%** | step_BW = 2748.35 + 0.02049 × 640 |

### MTP Round (ctx_avg=640)

| Phase | Component | MB | Notes |
|-------|-----------|-----|-------|
| **Verify** | Non-expert fixed weights | 2,077.19 | v2 calibration (LM head + embedding + attn + routers + shared exp + norms) |
| **Verify** | Expert union (23.3 experts × 40L) | 1,698.1 | Birthday problem: 256×(1-(248/256)³) |
| **Verify** | KV cache | 13.1 | 0.02048 × 640 |
| **Verify** | GDN state (1R+3W f32) | 252.0 | 30 GDN layers × ~8.4 MB (f32, record at anchor+draft#1+draft#2 for fallback) |
| **Verify subtotal** | — | **4,040.4** | — |
| **Draft** | Token 1 (draft GGUF + KV + GDN state f32) | 494.3 | 477 MB draft + 13.1 (KV@640) + 4.2 (1-layer GDN f32 1R+1W) |
| **Draft** | Token 2 (same) | 494.3 | Chained: uses token 1's output |
| **Draft subtotal** | — | **988.6** | — |
| **ROUND TOTAL** | — | **5,029.0** | Serves E[2.789] tokens |

### Speedup Derivation

```
Speedup = E[accepted] × AR_step_BW / MTP_round_BW
        = 2.789 × 2761.46 / 5029.0
        = 7705.1 / 5029.0
        = 1.532×

Effective TPS:
  @ 135 GB/s peak:
    AR:  135000 / 2761.46 = 48.9 tok/s
    MTP: 2.789 × 135000 / 5029.0 = 74.9 tok/s

  @ 105 GB/s measured:
    AR:  105000 / 2761.46 = 38.0 tok/s
    MTP: 2.789 × 105000 / 5029.0 = 58.2 tok/s
    Target (80% of measured): 58.2 × 0.80 = 46.6 tok/s
```

## Appendix B: Prefill (TTFT) Derivation

```
Input: 512 tokens, cold cache

Expert union at T=512:
  E_union(512) = 256 × (1 - (248/256)^512)
               = 256 × (1 - 0.96875^512)
               = 256 × 1.0 (effectively all experts)
               → Full model loaded during prefill

Arithmetic Intensity check:
  Prefill FLOPs ≈ 2 × active_params × T ≈ 2 × 3B × 512 = 3.07 TFLOPs
  Prefill bytes = full model = 22,135 MB (Q4_K_M; skill-verified GGUF file size)
  AI = 3.07e12 / 22.135e9 = 139 FLOP/byte
  Ridge = 60 TFLOPs / 135 GB/s = 444 FLOP/byte

  Since AI (139) < Ridge (444) → Prefill is MEMORY-BANDWIDTH BOUND at T=512

TTFT calculation (Q4_K_M):
  @ 135 GB/s peak:
    Prefill time = model_size / bandwidth = 22,135 MB / 135,000 MB/s = 163.96 ms
    First decode = 2576 / 135,000 = 19.1 ms
    TTFT = 163.96 + 19.1 = 183.1 ms

  @ 105 GB/s measured:
    Prefill time = 22,135 MB / 105,000 MB/s = 210.81 ms
    First decode = 2576 / 105,000 = 24.5 ms
    TTFT = 210.81 + 24.5 = 235.3 ms ≈ 236 ms

  Note: T² full-attention term at T=512 is only 0.043 TFLOPs (negligible).
  At T>8K, prefill becomes compute-bound as T² term dominates.
```

## Appendix C: Hardware and Model Reference

### Hardware
- Platform: Intel Panther Lake iGPU SKU1
- Memory: 28 GB UMA LPDDR5x, 135 GB/s peak
- Compute: 60 TFLOPs FP16
- Ridge point: 444 FLOP/byte
- Storage: NVMe Gen4 x4, 7 GB/s read

### Model
- Qwen3.6-35B-A3B (35B MoE, 256 experts top-8, ~3B active/token)
- 30 GDN (linear attention) + 10 FA (full GQA) layers
- hidden=2048, 16 Q-heads, 2 KV-heads, head_dim=256
- KV cache: 10 FA layers only, 0.02048 MB/token (FP16, decimal)
- GDN state: 63 MB/session stored (63 MB decode BW per step, recurrent, no context growth)
- MTP: Built-in 1-layer GDN draft head (477 MB Q4_0), k=2, alpha=0.928 measured
- Quantization: Q4_K_M UD (22.135 GB decimal / 20.614 GiB binary; skill-verified GGUF file size)
- Base: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF

### Key Observations
- At ctx_avg=640 (short context), KV cache is only 0.5% of decode BW — negligible
- Prefill is BW-bound at T=512 (AI=139 < ridge=444), becomes compute-bound at T>8K
- MTP speedup is higher at short context (1.55×) vs long context (1.49× @8K) because KV cache (only 13.1 MB @640 vs 173 MB @8448) adds less to draft step cost
- Cross-check: MTP roofline doc confirms 57.36 @105 at ctx=8448, measured 46.1 best (80.4% util)
