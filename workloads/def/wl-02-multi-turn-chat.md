---
wl_id: WL-02
wl_name: Conversational Assistant
last_reviewed: 2026-05-18
---

# WL-02: Conversational Assistant

## 1. Purpose and Classification

**Category**: Cache-driven (success depends on prefix-cache correctness).

WL-02 represents the customer-support / tutoring pattern: a 5-turn back-and-forth
where each turn extends the prior context by roughly one assistant response. No
tool calls. The workload's reason for existing is to force prefix-tree KV reuse
(radix attention) and MTP speculative decoding to engage — from turn 2 onward the
prompt prefix is already in the cache, so TTFT must drop.

## 2. Executive Summary (Performance Targets)

### Configuration

| Aspect | Value | Notes |
|--------|-------|-------|
| **Model** | Qwen3.6-35B-A3B | Hybrid MoE: 30 Linear Attention + 10 Full Attention, 256 experts top-8 |
| **Quantization** | Q4_K_M (UD mixed) | Attn/shared Q8_0, experts gate/up Q4_K, down Q5_K, LM head Q6_K, routers F32 |
| **Model Size** | **22.135 GB** | Mixed precision across components (skill-verified GGUF file size) |
| **Hardware** | Target iGPU | 60 TFLOPs FP16, 135 GB/s, 28 GB |
| **Workload** | 5-turn multi-turn | ~256 tok input/turn (growing), 256 tok output/turn, batch=1 |
| **Peak Memory (target, act × 2)** | **22.82 GB** | Roofline target: weights+draft+KV+GDN+OS×1 + activation×2 @ max ctx 2560 |
| **Peak Memory (floor, act × 1)** | **22.77 GB** | Roofline floor — lower assertion bound |
| **Memory Status** | Comfortable | 5.18 GB free headroom on 28 GB SKU (target) |

```yaml
model:
  name: Qwen3.6-35B-A3B
  architecture: Hybrid_MoE_LinearAttn
  total_parameters: 35B
  active_parameters: 3B
  quantization_format: Q4_K_M_UD_mixed
  model_size_gb: 22.135

hardware:
  platform: Target_iGPU
  compute_tflops_fp16: 60
  memory_bandwidth_gbps: 135
  memory_capacity_gb: 28

workload:
  type: multi_turn_conversational
  turns: 5
  tokens_per_turn_input: 256
  tokens_per_turn_output: 256
  max_context_length: 2560
  batch_size: 1
```

### Performance Summary — Prefill Phase (TTFT)

| Scenario | Context | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|----------|---------|---:|---:|---:|---|
| **Turn 1** (no cache) | 256 tok | 164 ms | 211 ms | 264 ms | BW @ all anchors (compute 41 ms ≪ BW) |
| **Turn 5 — no cache** (full re-prefill) | 2304 tok | 213 ms | 405 ms | 578 ms | BW @60 TF; **COMPUTE @30/21 TF** (12.78 TF) |
| **Turn 5 — with radix cache** (256 new) | 256 new tok | 164 ms | 211 ms | 264 ms | BW @ all anchors |

**Radix cache TTFT benefit at turn 5**: 213 → 164 ms @ peak (BW-bound,
23% reduction); 405 → 211 ms @ measured (cache trick avoids the
compute-bound full-T² attention at 30 TF, **48% reduction**); 578 →
264 ms @ target (54% reduction). The 30 TF measured anchor amplifies
radix cache's value because cached path stays BW-bound while
re-prefill becomes compute-bound.

> Note: TTFT computed as **per-kernel max(BW, compute)** per skill §7.1.
> At T=256: AI=56 ≪ ridge → BW-bound at all anchors.
> At T=2304: total causal FLOPs = 12.78 TF (linear 11.12 + SDP_causal
> 0.435 + small T² growth). At @30 TF: compute = 12.78/30 = 426 ms;
> BW = 22.135/105 = 211 ms → compute-bound. At @60 TF: compute = 213 ms
> ≈ BW 164 ms → both ~equal, slightly compute-bound.

### Performance Summary — Decode Phase (TPS / TPOT)

| Configuration | 100% @ 135 peak | 100% @ 105 measured | Target (80% @ 105) | Bottleneck |
|---------------|-----------------|--------------------|--------------------|------------|
| **Baseline** (no MTP) | 48.4 tok/s / 20.7 ms | 37.6 tok/s / 26.6 ms | 30.1 tok/s / 33.2 ms | Memory Bandwidth |
| **MTP N=2** (draft Q4_0, f32 GDN 1R+3W) | 73.5 tok/s / 13.6 ms | 57.2 tok/s / 17.5 ms | 45.8 tok/s / 21.8 ms | Memory Bandwidth (verify) |

**MTP decode speedup**: 1.52× over baseline (at ctx_avg≈2112, BW-independent). step_BW from v2 formula `2748.35 + 0.02049 × ctx_avg` (f32 GDN AR: 126 MB 1R+1W). MTP verify GDN: **252 MB** (1R+3W f32, record anchor+draft#1+draft#2 for fallback). Draft GDN: 8.4 MB (1L k=2 1R+1W f32).

> **BW anchors**: 135 GB/s is the Panther Lake spec-sheet peak. 105 GB/s is the
> measured DRAM bandwidth under decode load (per reference roofline analysis
> `Qwen36_35B_A3B_MTP_Roofline_Analysis.md`). The 80% target accounts for
> kernel launch overhead and scheduling gaps on top of the measured BW.

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-02 enabled features (MTP, radix multi-turn prefix sharing) are folded in.
> Subsequent sections may cite numbers but must NOT re-tabulate them.
>
> **Unit policy** (Golden Rule, skill §0): capacity is **binary** — bytes
> divided by `1024³` and labelled "GB" (= GiB). The 28 GB UMA SKU is
> `28 × 1024³ = 30,064,771,072 B` physically; that is the OOM threshold.
>
> **Methodology**: pure roofline (no implementation overhead). Pool model:
> paged KV pool (`shared_FA_backing`) + GDN slot pool. Activation uses
> per-block-type pools (FA + GDN + MoE, no cross-type reuse, conservative
> upper bound, topk_concurrent=8). `activation_per_token = 194,048 B`. Source:
> `skills/llm-roofline-analyzer/skill.md` Step 4.
>
> **Knobs**: C=1, MTP_enabled=yes (FA_layers_eff=11), radix_enabled=**yes**
> (multi-turn prefix sharing) → cushion=3, num_slots=8.
> input_tokens (256) < T_chunk (512), so chunked == full.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (max_ctx = 2,560, kv_stride = 512):
- Paged KV: `total_blocks = 1 × ceil(2560/64) × 3 + 8 = 128`; `total_slots = 8,192`;
  `shared_FA_backing = 2 × 11 × 8,192 × 512 × 2 = 184,549,376 B = 0.172 GB`
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation (chunked == full, T=256): `194,048 × 1 × 256 + 993,280 = 50,669,568 B = 0.047 GB`

| Component | "GB" (= GiB) |
|-----------|-------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 |
| Paged KV pool (cushion=3, MTP=on, radix=on) | 0.172 |
| GDN slot pool (num_slots=8) | 0.491 |
| Activation (chunked == full, T=256) | 0.047 |
| OS overhead | 1.000 |
| **TOTAL (act × 1)** | **22.769** |
| **TARGET (act × 2)** | **22.816** |
| **Headroom (target vs 28 GB)** | **5.18** |

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| MTP (k=2, alpha=0.928) | 1.55× decode speedup (38.5 → 59.5 tok/s @105); TPOT 26.0 → 16.8 ms; orthogonal to prefix | Required |
| Prefix Attention (Radix) | ~18% TTFT reduction at turn 5 @135 (200 → 164 ms); ~0% @105 (both BW-bound near 211 ms floor); correctness invariant `turn2_ttft_lt_turn1` preserved | Required |

### Thresholds

```yaml
thresholds:
  # Correctness invariants
  turn2_ttft_lt_turn1: true        # CACHE scenario — mandatory ordering invariant
  all_turns_complete: true         # S3 scenario — all 5 turns produce non-empty output
  content_non_empty: true

  # Performance gates (roofline-derived)
  decode_tps_min: 30.1             # tok/s — 80% of 105 GB/s measured roofline (v2, f32 GDN state)
  decode_tps_stretch: 37.6         # tok/s — 100% of 105 GB/s (stretch goal)
  ttft_cached_max: 251             # ms — 80% of measured-BW prefill floor
  ttft_cached_stretch: 201         # ms — 100% of measured-BW prefill floor
  mtp_speedup_min: 1.50            # MTP N=2 over AR baseline (reference-measured)

  # Memory gates (roofline targets, activation × 2 policy; chunked == full at T=256)
  peak_memory_max_gb: 22.82         # binary GiB; target (act × 2; MTP+radix on)
  peak_memory_floor_gb: 22.77       # binary GiB; roofline floor (act × 1)
  memory_delta_turn1_to_turn5_max_mb: 60  # KV growth bounded (10→52 MB + margin)
```

---

## 3. MTP Configuration

### M5: MTP Speculative Decoding

**Purpose**: Improve decode throughput by drafting N=2 tokens speculatively,
then verifying in a single forward pass.

#### MTP Model Configuration

```yaml
mtp_config:
  mechanism: built_in_native_head
  mtp_num_hidden_layers: 1
  mtp_use_dedicated_embeddings: false
  base_model_quantization: Q4_K_M (UD mixed)
  draft_quantization: Q4_0
  optimal_N: 2

  draft_layer_structure:
    type: linear_attention_layer  # Same architecture type as base GatedDeltaNet
    quantization: Q4_0            # Uniform Q4_0 for entire draft GGUF
    moe: disabled                 # Dense FFN only (no routing in draft head)
    gguf_file: Qwen3.6-35B-A3B-MTP-pure-q4_0.gguf
    draft_gguf_total: 477 MB      # Parsed from draft GGUF (skill-verified file size)
    components:
      - attn_qkv: Q4_0
      - attn_gate: Q4_0
      - ssm_out: Q4_0
      - ssm_params: F32
      - dense_ffn: 3x[512,2048]  # Q4_0, gate+up+down (no MoE routing)
      - state_rw: 2.1 MB         # 1 layer read+write
      - lm_head_own: [248320, 2048] # Q4_0 (draft's own copy, NOT shared with base)
      - kv_cache: 43.3 MB        # 10 FA layers × 0.02048 × ctx_avg(2112), shared from base
    total_per_draft_token: 520.3 MB  # 477 (draft weights) + 43.3 (KV)
    draft_time_per_token: 3.85 ms  # at 135 GB/s (520.3/135000)

  verification:
    quantization: Q4_K_M (base model weights used)
    tokens_verified: 3             # N+1 = 2+1 = 3 tokens in parallel
    expert_union_birthday:
      formula: "E_union(3) = 256 * (1 - (248/256)^3) = 23.3 experts"
      baseline_experts: 8
      verify_experts: 23           # ~3x more experts loaded during verify
    verify_bandwidth: 3881.55 MB   # v2: Non-expert(2077.19) + KV@2112(43.25) + 23.3×72.88 experts + 63 GDN
    verify_time: 28.75 ms          # @135

  acceptance_model:
    alpha: 0.928                   # measured constant (334/360 accepted)
    expected_accepted_N2: 2.789    # = 1 + 0.928 + 0.928^2

  performance:
    mtp_cycle_time: 36.46 ms       # @135: draft(2×3.85=7.71) + verify(28.75)
    effective_tps_100pct: 76.5     # 2.789 tokens / 36.46 ms
    effective_tps_80pct: 61.2
    speedup_over_baseline: 1.53x
    memory_overhead: 477 MB        # Full draft GGUF (own Q4_0 LM head + 1 layer)
```

**Why N=2 is optimal**: The 256-expert MoE causes rapid expert-union growth via
the birthday problem. At N=3, E_union(4)=30.5 experts (3.8× baseline), making the
verify pass expensive enough to offset the marginal acceptance gain. Additionally,
empirical tests show α-decay at k≥3 (acceptance rate drops to ~54%, regressing TPS).
N=2 is the production configuration matching the reference specification.

**Why draft uses Q4_0 but verify uses Q4_K_M**: The draft head generates candidate
tokens that will be verified anyway — quality of the draft matters less than speed.
The entire draft GGUF (including its own LM head) uses Q4_0 to minimize bandwidth.
The draft has no MoE routing (dense FFN only) for minimum latency. Verification runs
through the full Q4_K_M base model to maintain output quality.

#### MTP Performance Table (All N Values)

| N | E_union(N+1) | Draft (ms) | Verify BW (MB) | Verify (ms) | Total (ms) | E[accepted] | TPS | Speedup |
|---|-------------|-----------|---------------|-----------|----------|------------|-----|---------|
| 1 | 16 | 3.69 | 3,188 | 23.62 | 27.31 | 1.93 | 70.6 | 1.36× |
| **2** | **23.3** | **7.71** | **3,882** | **28.75** | **36.46** | **2.79** | **76.5** | **1.55×** |
| 3 | 30.5 | 11.07 | 4,243 | 31.43 | 42.50 | 3.59 | 84.5 | 1.63× |
| 4 | 37.6 | 14.76 | 4,762 | 35.27 | 50.03 | 4.33 | 86.5 | 1.67× |
| 6 | 50.9 | 22.14 | 5,729 | 42.44 | 64.58 | 5.66 | 87.6 | 1.69× |

### Prefix Attention (Radix Attention)

**Purpose**: Eliminate redundant KV recomputation for shared prompt prefixes
across multi-turn conversation. From turn 2 onward, the entire prior conversation
is already in the KV cache — only the new user message (256 tokens) needs prefill.

#### Radix Attention Configuration

```yaml
radix_cache_config:
  structure: prefix_tree
  granularity: token_level
  eviction_policy: LRU_with_prefix_aware_scoring

  kv_cache_spec:
    layers_with_kv: 10             # Only full-attention layers (every 4th)
    num_kv_heads: 2                # GQA
    head_dim: 256
    kv_dtype: FP16
    bytes_per_token_per_layer: 2048  # 2(K+V) * 2 heads * 256 dim * 2 bytes
    bytes_per_token_total: 20480     # 10 layers * 2048

  linear_attention_state:
    layers: 30
    state_size_per_layer: 2.1 MB   # 16 key_heads × 128 key_dim × 256 eff_val_dim × 4B (double-buffered)
    state_total: 63 MB             # Constant, independent of context length
    note: "State is updated incrementally; NOT stored in prefix tree"

  wl02_context_profile:
    turn_1_context: 256            # Fresh prefill, no cache benefit
    turn_2_context: 768            # 512 cached + 256 new
    turn_3_context: 1280           # 1024 cached + 256 new
    turn_4_context: 1792           # 1536 cached + 256 new
    turn_5_context: 2304           # 2048 cached + 256 new
    max_context_end: 2560          # After turn 5 decode completes

  performance_impact:
    prefill_with_cache: 160 ms     # BW-bound (256 new tokens, full model read)
    prefill_without_cache_turn5: 200 ms  # Compute-bound (2304 tokens, T^2 attention)
    ttft_reduction_turn5: 20%
    decode_impact: none            # Cache does not affect per-token decode BW

  server_requirement: "radix prefix cache (always enabled — paged KV is the sole backend)"
```

**Why radix cache matters for WL-02**: The growing-per-turn prompt is identical to
prior turns up to the new user message. A prefix-reuse policy (not exact-match LRU)
ensures that KV entries from turns 1-4 are found and reused in turns 2-5. Without
it, the server re-prefills the entire growing context on every turn, wasting compute
on turns 4-5 where full re-prefill becomes compute-bound.

#### Per-Turn TTFT Breakdown

| Turn | Full Context | Cached Prefix | New Tokens | Bottleneck (no cache) | TTFT @ 135 (no/with cache) | TTFT @ 105 (no/with cache) |
|------|-------------|---------------|------------|----------------------|---------------------------|---------------------------|
| 1 | 256 | 0 | 256 | BW | 160 / 160 ms | 201 / 201 ms |
| 2 | 768 | 512 | 256 | BW | 160 / 160 ms | 201 / 201 ms |
| 3 | 1280 | 1024 | 256 | BW | 160 / 160 ms | 201 / 201 ms |
| 4 | 1792 | 1536 | 256 | BW (AI=435<444) | 160 / 160 ms | 201 / 201 ms |
| 5 | 2304 | 2048 | 256 | Compute / BW | 200 / 160 ms | 200 / 201 ms |

**Observation**: At WL-02's short contexts (<=1792 tokens), the full model weight
read dominates prefill time regardless of cache (21.1 GB / 135 GB/s = 160 ms,
or 21.1 GB / 105 GB/s = 201 ms). The cache benefit only becomes measurable at
turn 5 where full re-prefill crosses the compute-bound threshold (~1830 tokens).

> **Critical at 105 GB/s**: The BW-bound floor rises to 201 ms, which means
> the compute-bound turn 5 (200 ms) is actually FASTER than the BW floor.
> This means at measured BW, radix cache provides negligible TTFT benefit for
> WL-02. The `turn2_ttft_lt_turn1` invariant remains valid due to practical
> dispatch/scheduling overhead that makes full re-prefill slightly slower
> than cached single-chunk prefill.

---

## 4. How to Run

Run the WL-02 multi-turn chat scenario (`scenario_type: multi_turn`, 3 iterations) with the quality test run against a live `laiath-api` at `http://127.0.0.1:8080`.

Server requirement: radix cache is required and is always enabled (paged
KV is the sole backend; no CLI flag needed). See
the related tunables `--pool-cushion` and `--gdn-snapshot-interval`.

Model artifact: `Qwen3.6-35B-A3B-Q4_K_M.gguf` — canonical quant
(`canonical_quant: Q4_K_M`). Pinned GGUF hash: see
`docs/models/qwen3.6-35b-a3b/qwen3.6-35b-a3b.requirements.md`.

Prompt corpus: `wl-02-conversational.json` (the WL-02 prompt corpus) — growing-per-turn
input (~256 tokens/turn), 256 output tokens, 5 turns total.

## 5. Required Observation Markers

```yaml
markers:
  - name: wl-02-s3-assert
    regex: "\\[S3\\] multi_turn_coherence"
    emitted_by: the multi-turn driver
    log_artifact: wl-status-run/runs/wl-02-*.log
  - name: wl-02-perf-summary
    regex: "\\[PERF\\] [0-9]+-turn summary"
    emitted_by: the multi-turn driver
    log_artifact: wl-status-run/runs/wl-02-*.log
  - name: wl-02-ttft-trend
    regex: "TTFT trend: T[0-9]+=[0-9]+ms"
    emitted_by: the multi-turn driver
    log_artifact: wl-status-run/runs/wl-02-*.log
  - name: wl-02-cache-check
    regex: "Cache check: T2/T1 = [0-9.]+/[0-9.]+ = [0-9.]+ (cache effective|no cache speedup)"
    emitted_by: the multi-turn driver
    log_artifact: wl-status-run/runs/wl-02-*.log
  - name: wl-02-analysis
    regex: "\\[ANALYSIS\\]"
    emitted_by: the shared analysis step
    log_artifact: wl-status-run/runs/wl-02-*.log
```

Note: the `turn2_ttft_lt_turn1` CACHE scenario is enforced by the `Cache
check: T2/T1 = ... effective/no cache speedup` line (multi_turn.py:192), not by
a `[CACHE]` scenario header — the runner does not iterate the CACHE scenario
entry the way `[S3]` is iterated.

## 6. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-q4km:
    status: PENDING
    timestamp: null
    run_artifact: null
```

## 7. Ownership and Canonicity

- This is the canonical workload doc for WL-02.
- Supersedes: `wl-02-conversational.json` as the status/contract
  authority.

## 8. Related Workloads

- Shares cache-correctness claim with: `WL-03` (short shared prefix vs long
  shared prefix), `WL-08` (exact-repeat vs growing-prefix).
- Degraded variant of: `WL-09` — WL-02 is a single conversation, WL-09 is N
  independent conversations concurrently. If WL-02 CACHE passes but WL-09
  fails, the cache-isolation story is the regression, not the cache itself.

## 9. Correctness Contract

```yaml
correctness_claims:
  - id: cache-hit-on-turn2
    type: cache_invariant
    claim: "Turn 2 TTFT is strictly less than Turn 1 TTFT, proving the turn-1 prefix was served from cache and not recomputed."
    correctness_axis: state_transition
    runner_refs:
      - the multi-turn driver
    expected_markers:
      - wl-02-cache-check
      - wl-02-ttft-trend
      - wl-02-perf-summary
    failure_mode: "Turn 2 TTFT equals or exceeds Turn 1 — server is recomputing prefix KV every turn; radix cache claim is silently broken."
    owner_lens: performance
  - id: all-turns-complete
    type: shape_invariant
    claim: "All 5 turns produce non-empty responses with finish_reason=stop; the conversation does not truncate mid-stream."
    correctness_axis: state_transition
    runner_refs:
      - the multi-turn driver
    expected_markers:
      - wl-02-s3-assert
    failure_mode: "One or more turns return empty or timeout — conversational UX regression masks as cache pass."
    owner_lens: performance
```

---

## 10. Test Cases

### TC-Release: MTP Decode TPS (Release Headline)

**Purpose**: Single-config release-headline test for MTP decode throughput at WL-02's nominal multi-turn shape. Subset of TC-03; reported alongside release notes.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- Turn: 5 (peak context); ctx_avg = 2112
- Mode: MTP k=2, α = 0.928, draft Q4_0
- Cache: warm prefix (radix); Concurrency: single
- Quant: Q4_K_M (UD)

**Pass criteria** (1 row; 80% target = release headline):

| Mode | ctx_avg | round_BW (MB) | round_ms@105 (80% target) | TPS_MTP target | Memory chunked target (GiB) |
|---|---:|---:|---:|---:|---:|
| MTP k=2 | 2112 | 5,119.46 | 60.95 | **45.8 tok/s** | 22.815 |

**Reported metric**: MTP decode TPS at 80% × @105 measured = **45.8 tok/s** (turn 5, warm prefix, ctx_avg=2112). 100% roofline reference = 57.2 tok/s @105.

---

### TC-01: Radix Cache Effectiveness (TTFT Progression)

**Purpose**: Verify that prefix-cache reuse reduces TTFT from turn 2 onward,
proving the radix-attention contract holds across the full conversation.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Turns | 2, 3, 5 | turns |
| Cache state | cold (turn 1), warm (turns 2+) | - |
| Input per turn | 256 | tokens |
| Radix cache | enabled, disabled | flag |

**Pass criteria** (Cartesian Turns × Radix; cold = BW-bound 201 ms; warm = first_decode at end-of-turn ctx):

| Turn | Radix | max_ctx | TTFT@105 (ms) | Target 80% (ms) | Memory target (GiB) |
|---:|:---:|---:|---:|---:|---:|
| 2 | on  | 1024 |  25.78 |  32.23 | 22.815 |
| 2 | off | 1024 | 201.00 | 251.25 | 22.815 |
| 3 | on  | 1536 |  25.87 |  32.34 | 22.815 |
| 3 | off | 1536 | 201.00 | 251.25 | 22.815 |
| 5 | on  | 2560 |  26.07 |  32.59 | 22.815 |
| 5 | off | 2560 | 201.00 | 251.25 | 22.815 |

Additional invariants:
- Turn 2 TTFT (radix on) < Turn 1 TTFT (cold): strict ordering required.
- "no cache speedup" marker absent on radix-off run; radix-on hits ≥ 90%.

**Coverage axis**: State transition correctness — validates that KV entries
persist in the prefix tree and are reused, not recomputed.

---

### TC-02: Decode Throughput (AR Baseline)

**Purpose**: Validate autoregressive decode throughput is stable across all
5 turns despite growing context length.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Turn | 1, 2, 3, 4, 5 | turn number |
| Context at decode start | 512, 1024, 1536, 2048, 2560 | tokens |
| Output tokens | 256 | tokens |
| MTP | disabled | - |

**Pass criteria** (per ctx_start row; AR; ctx_avg = ctx + 128):

| ctx_start | ctx_avg | step_BW (MB) | step_ms@105 | TPS@105 | Target 80% (tok/s) | TPOT (ms) | Memory target (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
|  512 |  640 | 2698.46 | 25.700 | 38.91 | 31.13 | 25.70 | 22.815 |
| 1024 | 1152 | 2708.95 | 25.800 | 38.76 | 31.01 | 25.80 | 22.815 |
| 1536 | 1664 | 2719.45 | 25.899 | 38.61 | 30.89 | 25.90 | 22.815 |
| 2048 | 2176 | 2729.94 | 25.999 | 38.46 | 30.77 | 26.00 | 22.815 |
| 2560 | 2688 | 2740.43 | 26.099 | 38.32 | 30.65 | 26.10 | 22.815 |

Additional gates:
- TPS variance across turns: σ/μ < 10%.
- Hard floor (no turn below): ≥ 30.0 tok/s.

> Thresholds derived from 80% of 105 GB/s measured roofline.

**Coverage axis**: Bandwidth utilization stability — confirms that the
small KV growth (52 MB at 2560 tokens vs 10 MB at 512) does not
materially degrade per-token decode bandwidth.

---

### TC-03: MTP Speculative Decode (N=2)

**Purpose**: Verify MTP achieves target speedup over AR across the
multi-turn conversation with growing context.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Draft tokens (N) | 1, 2 | tokens |
| Turn | 1, 3, 5 | turn number |
| Context at decode | 512, 1536, 2560 | tokens |
| Draft quant | Q4_0 | - |

**Pass criteria** (Cartesian N × Context; α=0.928 for N=1 → E[acc]=1.928, N=2 → E[acc]=2.789):

| N | ctx | ctx_avg | round_BW (MB) | round_ms@105 | TPS_MTP@105 | Target 80% (tok/s) | Speedup vs AR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 |  512 |  640 | 3771.81 | 35.92 | 53.68 | 42.94 | 1.380× |
| 1 | 1536 | 1664 | 3813.79 | 36.32 | 53.09 | 42.47 | 1.375× |
| 1 | 2560 | 2688 | 3855.75 | 36.72 | 52.51 | 42.01 | 1.370× |
| 2 |  512 |  640 | 4838.63 | 46.08 | 60.52 | 48.42 | 1.555× |
| 2 | 1536 | 1664 | 4901.58 | 46.68 | 59.74 | 47.79 | 1.547× |
| 2 | 2560 | 2688 | 4964.52 | 47.28 | 58.99 | 47.19 | 1.540× |

Additional invariants:
- N=2 production speedup ≥ 1.50× across all ctx rows.
- Acceptance rate α ≥ 0.90 (target 0.928).
- Expert union at verify (M=3): ~23.3 experts (production); never exceed 25.
- Memory target across all rows: 22.815 GiB (MTP+radix at max_ctx=2560, binary; weights 21.059 + KV 0.172 + GDN 0.491 + act×2 0.094 + OS 1.000).

**Coverage axis**: Speculative decoding correctness — confirms that
acceptance rate remains stable as context grows (MoE routing doesn't
diverge between draft and base at longer contexts).

---

### TC-04: Multi-Turn Coherence (S3 Scenario)

**Purpose**: End-to-end validation that all 5 turns produce meaningful,
non-empty responses with correct finish conditions.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Turns | 5 | turns |
| Output tokens per turn | 256 | tokens |
| finish_reason | stop | expected |
| Temperature | 0.0, 0.7 | - |
| System prompt | present, absent | - |

**Pass criteria**:

| Criterion | Threshold | Pass | Fail |
|-----------|-----------|------|------|
| All turns finish_reason | == stop | all stop | any != stop |
| All turns content length | > 10 chars | all > 10 | any ≤ 10 |
| No errors or timeouts | 0 errors | 0 | any error |
| Prompt token count monotonic | strictly increasing | monotonic | non-monotonic |
| S3 marker emitted | present | found | not found |
| Peak memory across session (target act×2 with MTP) | <= 22.82 GB | <= 23.76 | > 23.76 |

**Coverage axis**: Shape invariant — validates the conversation does not
truncate, loop, or degrade across the full 5-turn interaction window.

---

### TC-05: Memory Stability Under Growing Context

**Purpose**: Confirm memory footprint remains within budget across all
turns as KV cache and linear-attention state accumulate.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Turn | 1, 3, 5 | turn number |
| Max context reached | 512, 1536, 2560 | tokens |
| MTP | enabled, disabled | - |
| Model | Q4_K_M (UD) | - |

**Pass criteria** (Cartesian Context × MTP; binary GiB; act × 2 target):

| ctx | MTP | FA_eff | KV pool (GiB) | TARGET (GiB) |
|---:|:---:|---:|---:|---:|
|  512 | off | 10 | 0.039 | 22.258 |
| 1536 | off | 10 | 0.098 | 22.317 |
| 2560 | off | 10 | 0.156 | 22.375 |
|  512 | on  | 11 | 0.043 | 22.686 |
| 1536 | on  | 11 | 0.107 | 22.750 |
| 2560 | on  | 11 | 0.172 | 22.815 |

Additional invariants:
- No OOM errors at any spectrum point.
- Memory delta T1→T5 (MTP-on, ctx 512→2560): 22.815 − 22.686 = 0.129 GiB (≤ 0.15 GiB margin).
- Linear state constant: 0.491 GiB (num_slots=8, binary).
- KV growth bounded by paged pool scaling (cushion=3).

> KV growth: from 10.2 MB (ctx=512) to 52.4 MB (ctx=2560) = 42.2 MB delta.
> Memory delta budget: KV 42 + margin 18 = 60 MB (linear state is constant).

**Coverage axis**: Resource budget — validates that the hybrid
architecture's constant-size linear-attention state (63 MB regardless of
context) keeps memory predictable, and KV growth is bounded to 10 FA
layers only.

---

### TC-06: Cache Isolation (Negative Test)

**Purpose**: Verify that disabling radix cache produces the expected
performance degradation, confirming the cache is not a no-op.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Radix cache | disabled | flag |
| Turns | 5 | turns |
| Input per turn | 256 | tokens |

**Pass criteria**:

| Criterion | Threshold | Pass | Fail |
|-----------|-----------|------|------|
| T5 TTFT (no cache) > T5 TTFT (cached) @ 135 peak | ≥ 15% delta | ≥ 15% | < 15% |
| T2 TTFT NOT < T1 TTFT (no cache run) | T2 ≥ T1 | T2 ≥ T1 | T2 < T1 |
| "no cache speedup" marker emitted | present | found | not found |
| All turns complete (degraded, not failed) | 5 completions | all 5 | any missing |
| Peak memory (no cache, target act×2 with MTP) | <= 22.82 GB | <= 23.76 | > 23.76 |

> **BW-regime note**: The ≥15% TTFT delta criterion applies at peak BW (~135 GB/s)
> where turn 5 crosses the compute-bound threshold (200 ms no-cache vs 160 ms cached = 20%).
> At 105 GB/s measured BW, the BW-bound floor (201 ms) exceeds the compute-bound time
> (200 ms), collapsing the delta to ~0%. If hardware operates near 105 GB/s, this
> criterion should be relaxed or replaced with a dispatch-overhead invariant (e.g.,
> T5_nocache − T5_cached > 5 ms due to kernel launch overhead in re-prefill path).

**Coverage axis**: Differential testing — proves the positive cache test
(TC-01) is meaningful by demonstrating measurable degradation when the
feature is absent. Guards against false-pass scenarios where cache is
silently broken but TTFT happens to meet threshold due to other factors.

---

### TC-07: TTFT Floor Validation (BW-Bound Turns)

**Purpose**: Confirm that for turns 1-4 (context <= 1792 tokens), TTFT
is pinned at the model-weight-read floor regardless of cache state.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Turn | 1, 2, 3, 4 | turn number |
| Context (no cache) | 256, 768, 1280, 1792 | tokens |
| Cache | enabled, disabled | flag |

**Pass criteria** (Cartesian Turn × Cache; cold = BW-bound 201 ms, warm = first_decode at end-of-turn ctx):

| Turn | Cache | max_ctx | TTFT@105 (ms) | Target 80% (ms) | Memory target (GiB) |
|---:|:---:|---:|---:|---:|---:|
| 1 | on  |  512 |  25.67 |  32.09 | 22.815 |
| 1 | off |  512 | 201.00 | 251.25 | 22.815 |
| 2 | on  | 1024 |  25.78 |  32.23 | 22.815 |
| 2 | off | 1024 | 201.00 | 251.25 | 22.815 |
| 3 | on  | 1536 |  25.87 |  32.34 | 22.815 |
| 3 | off | 1536 | 201.00 | 251.25 | 22.815 |
| 4 | on  | 2048 |  25.97 |  32.46 | 22.815 |
| 4 | off | 2048 | 201.00 | 251.25 | 22.815 |

Additional invariants:
- Cold TTFT pinned at BW-floor 201 ms across T1–T4 (within ± 5% measurement noise).
- Cache-on TTFT scales monotonically with ctx (25.67 → 25.97 ms across T1–T4).
- T5_nocache > T4_nocache divergence remains valid in absolute timing.

**Coverage axis**: Roofline model validation — confirms the theoretical
crossover point (~1830 tokens) matches empirical behavior, and that
short-context cache benefits are latency-invisible even when functionally
correct.

---

### Test Coverage Matrix

| Test Case | Feature Tested | Correctness Axis | Phase | Threshold Source |
|-----------|---------------|-----------------|-------|-----------------|
| TC-01 | Radix cache TTFT | State transition | Prefill | §2 thresholds, §9 cache-hit-on-turn2 |
| TC-02 | AR decode TPS | BW utilization | Decode | §2 decode_tps_80pct_target |
| TC-03 | MTP N=2 speedup | Speculative correctness | Decode | §3 M5, Appendix A.6 |
| TC-04 | Multi-turn coherence | Shape invariant | E2E | §9 all-turns-complete, §5 S3 marker |
| TC-05 | Memory budget | Resource budget | System | §2 memory footprint |
| TC-06 | Cache disabled (negative) | Differential | Prefill | §2 comparison table |
| TC-07 | BW-bound floor | Roofline model | Prefill | Appendix A.7 crossover |

---

## Appendix A: Roofline Derivation

### A.1 Model Architecture Summary

```
[Input] -> [Embedding Q8_0] -> [40 Layers] -> [RMSNorm] -> [LM Head Q6_K] -> [Output]

Layer Types (40 layers total):
+-- Linear Attention (GatedDeltaNet SSM): Layers 0,1,2, 4,5,6, 8,9,10, ... (30 total)
+-- Full Attention (GQA):                 Layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 (10 total)

Pattern: Every 4th layer is full attention (full_attention_interval=4)
```

Key parameters (from config.json):

| Parameter | Value |
|-----------|-------|
| hidden_size | 2048 |
| num_hidden_layers | 40 |
| num_attention_heads | 16 |
| num_key_value_heads | 2 |
| head_dim | 256 |
| vocab_size | 248,320 |
| num_experts | 256 |
| num_experts_per_tok | 8 |
| moe_intermediate_size | 512 |
| shared_expert_intermediate_size | 512 |
| linear_num_key_heads | 16 (key_head_dim=128) |
| linear_num_value_heads | 32 (value_head_dim=128) |
| mtp_num_hidden_layers | 1 |

### A.2 Quantization Format — Q4_K_M (UD Mixed Precision)

**Q4_K_M (UD)** uses component-specific quantization to preserve quality in
high-traffic pathways while aggressively compressing low-activation-frequency
experts:

| Component | Shape | Quant | Bytes/Weight | Per-Layer (MB) | Layers | Total (MB) |
|-----------|-------|-------|-------------|---------------|--------|------------|
| Embedding | 248,320 x 2,048 | Q8_0 | 1.0625 | 515.0 | 1 | 515.0 |
| LM Head | 248,320 x 2,048 | Q6_K | 0.8125 | 394.1 | 1 | 394.1 |
| Linear attn QKV | 8,192 x 2,048 | Q8_0 | 1.0625 | 17.00 | 30 | 510.0 |
| Linear attn gate | 4,096 x 2,048 | Q8_0 | 1.0625 | 8.50 | 30 | 255.0 |
| Linear SSM out | 2,048 x 4,096 | Q8_0 | 1.0625 | 8.50 | 30 | 255.0 |
| Full attn Q | 8,192 x 2,048 | Q8_0 | 1.0625 | 17.00 | 10 | 170.0 |
| Full attn K | 512 x 2,048 | Q8_0 | 1.0625 | 1.0625 | 10 | 10.6 |
| Full attn V | 512 x 2,048 | Q8_0 | 1.0625 | 1.0625 | 10 | 10.6 |
| Full attn O | 2,048 x 4,096 | Q8_0 | 1.0625 | 8.50 | 10 | 85.0 |
| MoE gate_exps | 256 x 512 x 2,048 | Q4_K | 0.5625 | 144.00 | 40 | 5,760.0 |
| MoE up_exps | 256 x 512 x 2,048 | Q4_K | 0.5625 | 144.00 | 40 | 5,760.0 |
| MoE down_exps | 256 x 2,048 x 512 | Q5_K | 0.6875 | 176.00 | 40 | 7,040.0 |
| Router | 256 x 2,048 | F32 | 4.0 | 2.00 | 40 | 80.0 |
| Shared exp (gate+up+down) | 3 x 512 x 2,048 | Q8_0 | 1.0625 | 3.19 | 40 | 127.5 |
| SSM params | various | F32 | 4.0 | 0.63 | 30 | 18.75 |
| Norms | 2,048 | F32 | 4.0 | ~0.008 | ~80 | 0.64 |
| **TOTAL** | | | | | | **20,992 MB** |

**Quantization strategy rationale**:
- **Q8_0 (8.5 bits)** for attention and shared experts: High-traffic components need quality
- **Q4_K (4.5 bits)** for MoE gate/up: Low per-expert activation frequency (3.1% for top-8/256)
- **Q5_K (5.5 bits)** for MoE down: Output pathway needs slightly higher precision
- **Q6_K (6.5 bits)** for LM head: Output quality sensitive
- **F32 (32 bits)** for routers and norms: Critical numerics, small size cost

### A.3 Memory Footprint Derivation

See §Memory Footprint (single-table policy). Numbers there are derived from
skill `llm-roofline-analyzer` Step 4 paged KV pool + GDN slot pool formulas
with knobs C=1, cushion=3, num_slots=8, MTP=on (FA_layers_eff=11), radix=on.

### A.4 Decode Bandwidth Derivation (Representative ctx_avg≈2112)

**Ridge point**:
```
Ridge = 60 TFLOPs / 135 GB/s = 444 FLOP/byte
```

**Representative context**: For threshold calculations we use ctx_avg=2112,
chosen as the decode midpoint of turn 4 (1792+128+192=2112) which represents
the steady-state regime where cache benefits begin. The arithmetic mean across
all 5 turns is ~1408; the difference affects KV by only 14.5 MB (<0.6% of
total BW) so both yield essentially the same TPS.

**Per-token decode bandwidth components** (Q4_K_M, ctx=2112):

| Component | MB/step | % of Total | Notes |
|-----------|---------|-----------|-------|
| GDN attention weights (30L, Q8_0) | 765.0 | 29.4% | 30 × (qkv + gate) Q8_0 |
| Active routed experts (8/256, 40L) | 583.0 | 22.4% | 8 × 1.8125 MB/expert × 40 layers |
| LM head (Q6_K) | 394.1 | 15.1% | GGUF-parsed actual size |
| FA attention weights (10L, Q8_0) | 276.2 | 10.6% | 10 × (Q+K+V+O) projections |
| SSM/conv1d misc (40L, mixed) | 273.6 | 10.5% | ssm_a, ssm_alpha, ssm_beta, ssm_dt, conv1d |
| Shared expert (40L, Q8_0) | 127.6 | 4.9% | Always active, 3×512×2048×1.0625 |
| Routers (40L, F32) | 80.0 | 3.1% | 40 × 256×2048×4 |
| GDN state (read+write, 30L) | 126.0 | 4.5% | 30 × ~4.2 MB recurrent read+write (f32) |
| KV cache (10 FA layers, C=2112) | 43.3 | 1.6% | 0.02048 × 2112 |
| Norms (F32) | 0.8 | <0.1% | 101 tensors, numerically sensitive |
| **TOTAL (v2 formula, f32 GDN state)** | **2,791.62** | **100%** | step_BW = 2748.35 + 0.02049 × 2112 |

Note: Embedding NOT included in per-token decode BW (only row lookup during decode).

**Expert per-layer breakdown**:
```
Per expert: gate(512×2048 Q4_K) + up(512×2048 Q4_K) + down(2048×512 Q5_K)
  gate: 512 × 2048 × 0.5625 = 0.5625 MB
  up:   512 × 2048 × 0.5625 = 0.5625 MB
  down: 2048 × 512 × 0.6875 = 0.6875 MB
  Per expert total: 1.8125 MB

8 active experts per layer: 8 × 1.8125 = 14.5 MB/layer
40 layers: 14.5 × 40 = 580.0 MB

Cross-check with GGUF parse: 18,656 MB total experts / (256×40) = 1.82 MB/expert ✓
Active experts from GGUF: 8 × 1.82 × 40 = 583.0 MB (using GGUF actual)
```

```
Decode AI = 2 × active_params / decode_BW ≈ 2.0 FLOP/byte
AI (2.0) << Ridge (444) → Decode is MEMORY-BANDWIDTH BOUND

Time per token @ 135 GB/s peak = 2,791.62 / 135,000 = 20.68 ms → TPS = 48.4 tok/s
Time per token @ 105 GB/s measured = 2,791.62 / 105,000 = 26.59 ms → TPS = 37.6 tok/s
Target (80% of measured) = 37.6 × 0.80 = 30.1 tok/s
```

### A.5 Prefill FLOPs Derivation

**General formula for prefill FLOPs at context length T**:

```
FLOPs(T) = linear_ops(T) + T2_attention(T)

Linear operations (scale with T):
  Linear attn proj (30L): 30 x 2 x (8192+4096+4096) x 2048 x T
  Full attn proj (10L):   10 x 2 x (8192+512+512+4096) x 2048 x T
  MoE experts (40L):      40 x 8 x 2 x 3 x 512 x 2048 x T
  Shared experts (40L):   40 x 2 x 3 x 512 x 2048 x T

T-squared operations (full-attention score computation):
  QK^T + Score x V: 10 x 16 x 2 x 2 x T x T x 256

At T=2304:
  Linear attn proj:   4.64 TFLOPs
  Full attn proj:     1.26 TFLOPs
  MoE experts:        4.64 TFLOPs
  Shared experts:     0.58 TFLOPs
  T^2 attention:      0.87 TFLOPs
  ---
  TOTAL:             11.99 TFLOPs
```

**Arithmetic intensity at T=2304 (Q4_K_M)**:
```
Model weight read for prefill = 21,096 MB (full model excl. embedding row lookup)
AI = 11.99 x 10^12 / (21,096 x 10^6) = 568 FLOP/byte
AI (568) > Ridge (444) -> COMPUTE-BOUND

Prefill time = 11.99 TFLOPs / 60 TFLOPs/s = 200 ms
```

**At T=256 (cached prefill, only new tokens)**:
```
Linear ops: (256/2304) x (4.64 + 1.26 + 4.64 + 0.58) = 0.111 x 11.12 = 1.24 TFLOPs
T^2 attn (256 queries x 2304 keys): 10 x 16 x 2 x 2 x 256 x 2304 x 256 = 0.097 TFLOPs
TOTAL: 1.33 TFLOPs

AI = 1.33 x 10^12 / (21,096 x 10^6) = 63.1 FLOP/byte
AI (63.1) < Ridge (444) -> MEMORY-BANDWIDTH BOUND

Prefill time = 21,096 MB / 135,000 MB/s = 156 ms ~ 160 ms (with overhead)
```

**Crossover point (BW-bound to compute-bound transition)**:
```
Set AI(T) = Ridge:
  FLOPs(T) / model_bytes = 444
  Solving: T ~ 1,830 tokens

Below ~1,830 tokens -> BW-bound (floor at ~160 ms for Q4_K_M)
Above ~1,830 tokens -> compute-bound (grows with T)
```

### A.6 MTP Speculative Decoding Analysis (ctx_avg=2112)

**Draft model bandwidth (Qwen3.6-35B-A3B-MTP-pure-q4_0.gguf)**:
```
Draft GGUF (1 GatedDeltaNet layer + own Q4_0 LM head, MoE DISABLED):
  Total stored: 477 MB (skill-verified GGUF file size)

  Architecture: Dense FFN (no MoE routing in draft head)
  Contains: attn projections (qkv + gate + ssm_out), dense FFN
            (gate+up+down 512×2048 Q4_0), SSM params (F32),
            own Q4_0 LM head (248320×2048), 1-layer state r/w, norms

KV cache (10 FA layers, C=2112, shared from base):
  kv_cache:         43.3 MB   (0.02048 × 2112)

TOTAL per draft token: 520.3 MB (477 + 43.3)
Draft time/token @ 135 = 520.3 / 135,000 = 3.85 ms
Draft time/token @ 105 = 520.3 / 105,000 = 4.96 ms
```

Note: The draft head uses its own Q4_0 LM head (NOT shared with base Q6_K).
The draft has NO MoE routing — uses dense FFN for minimum draft latency.
KV cache is read from the base model's FA layers (FROZEN_KV sharing).
GDN state from verify is reused (listed as "read free" after verify step).

**Expert union (birthday problem)**:
```
E_union(M) = 256 × (1 - (248/256)^M)

M=2:  E_union = 256 × (1 - 0.9385) = 15.7 → 16
M=3:  E_union = 256 × (1 - 0.9092) = 23.3
M=4:  E_union = 256 × (1 - 0.8808) = 30.5 → 31
M=5:  E_union = 256 × (1 - 0.8533) = 37.6 → 38
M=7:  E_union = 256 × (1 - 0.8009) = 50.9 → 51
```

**Verify bandwidth formula (Q4_K_M base model, ctx=2112)**:
```
Non-expert fixed (from A.4, minus active experts):
  GDN attention (Q8_0):    765.0 MB
  FA attention (Q8_0):     276.2 MB
  SSM/conv1d misc:         273.6 MB
  Routers (F32):            80.0 MB
  Shared experts (Q8_0):   127.6 MB
  LM head (Q6_K):          394.1 MB
  GDN state r+w:            126.0 MB  (f32)
  Norms (F32):               0.8 MB
  ---
  Non-expert fixed:      2,043.3 MB

KV cache (C=2112):          43.3 MB

Per expert across 40 layers (Q4_K gate+up, Q5_K down):
  Per expert: 1.82 MB/expert × 40 layers = 72.8 MB

Verify_BW(N) = 2,140.19 + 43.25 + E_union(N+1) × 72.88   (v2 calibration, f32 GDN state included in non-expert fixed)

At N=2 (E_union(3)=23.3):
  Verify_BW = 2,140.19 + 43.25 + 23.3 × 72.88 = 2,183.44 + 1,698.10 = 3,881.54 MB
  Verify_time = 3,881.54 / 135,000 = 28.75 ms
```

**Constant acceptance model (measured)**:
```
alpha = 0.928 (measured constant acceptance rate)

E[accepted|N] = 1 + α + α² + ... + α^N:
  N=1: 1 + 0.928 = 1.928
  N=2: 1 + 0.928 + 0.861 = 2.789
  N=3: 1 + 0.928 + 0.861 + 0.799 = 3.588
  N=4: 1 + 0.928 + 0.861 + 0.799 + 0.741 = 4.329
```

**Speedup calculation (N=2, production setting, ctx_avg=2112)**:
```
Draft per step = 520.25 MB (477 draft GGUF + 43.25 KV @ctx_avg=2112)
Draft time = 2 × (520.25/135,000) = 2 × 3.85 = 7.71 ms  (at 135 GB/s)
Verify BW (v2 calibration) = 3,881.55 MB (2,077.19 non-expert + 23.3×72.88 experts + 43.25 KV + 63 GDN state)
Verify time @ 135 = 28.75 ms
MTP round total @ 135 = 7.71 + 28.75 = 36.46 ms

E[accepted] = 2.789
Baseline time for 2.789 tokens = 2.789 × 20.21 = 56.36 ms

Speedup = 56.36 / 36.46 = 1.55× (same at both BW anchors — ratio is BW-independent)

@ 135 GB/s peak:
  Effective TPS = 2.789 / 0.03646 = 76.5 tok/s

@ 105 GB/s measured:
  Draft time = 2 × (520.25/105,000) = 9.91 ms
  Verify time = 3,881.55 / 105,000 = 36.97 ms
  Round total = 46.88 ms
  Effective TPS = 2.789 / 0.04688 = 59.5 tok/s

Target (80% of measured): 59.5 × 0.80 = 47.6 tok/s
```

### A.7 Radix Cache TTFT Analysis

**WL-02 turn progression (cumulative context)**:
```
Turn 1: User(256)                         -> context=256,  decode to 512
Turn 2: User(256)+cached(512)             -> context=768,  decode to 1024
Turn 3: User(256)+cached(1024)            -> context=1280, decode to 1536
Turn 4: User(256)+cached(1536)            -> context=1792, decode to 2048
Turn 5: User(256)+cached(2048)            -> context=2304, decode to 2560
```

**Without radix cache** (full re-prefill each turn):
```
                  @ 135 GB/s peak:              @ 105 GB/s measured:
Turn 1 (T=256):  AI=63,  BW-bound -> 160 ms    BW-bound -> 201 ms
Turn 2 (T=768):  AI=192, BW-bound -> 160 ms    BW-bound -> 201 ms
Turn 3 (T=1280): AI=326, BW-bound -> 160 ms    BW-bound -> 201 ms
Turn 4 (T=1792): AI=435, BW-bound -> 160 ms    BW-bound -> 201 ms
Turn 5 (T=2304): AI=568, compute  -> 200 ms    compute  -> 200 ms
```

**With radix cache** (only 256 new tokens prefilled):
```
All turns (T_new=256, attending to cached KV):
  AI=63.1, BW-bound -> 160 ms @ 135 / 201 ms @ 105 (constant)
```

**Net TTFT savings from radix cache**:
```
              @ 135 peak:          @ 105 measured:
Turn 1: 0%   (no cache)           0%  (no cache)
Turn 2: 0%   (both BW-bound)      0%  (both BW-bound)
Turn 3: 0%   (both BW-bound)      0%  (both BW-bound)
Turn 4: 0%   (both BW-bound)      0%  (both BW-bound)
Turn 5: 20%  (200 -> 160 ms)      ~0% (200 -> 201 ms, TTFT converge!)
```

**Critical observation**: For WL-02's short-context workload, the BW-bound floor
(full model weight read: 21.1 GB / 135 GB/s = 160 ms, or / 105 GB/s = 201 ms)
sets the minimum TTFT regardless of cache. The cache benefit emerges only when
the non-cached prefill exceeds this floor (T > ~1830 tokens at 135, or never at 105
since compute-bound turn 5 at 200 ms ≈ BW floor 201 ms).

**At 105 GB/s measured bandwidth**, radix cache provides essentially no TTFT benefit
for WL-02 because the compute-bound turn 5 (200 ms) is already below the BW floor
(201 ms). For longer-context workloads (WL-01 at 32K), cache benefit remains dramatic.

**However**, the correctness value of radix cache is independent of TTFT savings:
the cache contract guarantees that prior-turn KV is reused (not recomputed),
which is testable via the `turn2_ttft_lt_turn1` invariant even when both paths
are BW-bound — real implementations have dispatch overhead that makes the
non-cached path measurably slower in practice (full T=768+ re-prefill involves
more kernel launches, longer attention mask setup, etc.).
