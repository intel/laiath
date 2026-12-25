---
wl_id: WL-05
wl_name: Document Summarization
last_reviewed: 2026-05-19
---

# WL-05: Document Summarization

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Q4_K_M UD (22.135 GB / 20.614 GiB; skill-verified GGUF file size) |
| **Input / Output** | 32768 / 512 tokens |
| **Turns** | 1 |
| **Concurrency** | single |
| **Cache State** | cold |
| **ctx_avg (decode)** | 33,025 |

### Performance Summary — chunked-prefill mandatory (full doesn't fit on 28 GB UMA)

| Phase | Metric | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|-------|--------|---:|---:|---:|---|
| **Prefill (chunked T=4096, 8 chunks)** | TTFT | **5.70 s** | **9.46 s** | **13.07 s** | Per-kernel max(compute, mem-incl-BF16-activation) per skill §7.1; MoE is memory-bound at all anchors (BF16 expert activation traffic dominates the per-chunk MoE term); SDP cumulative compute-bound |
| **Decode (AR)** | TPS (avg) | 39.4 tok/s | 30.7 tok/s | 24.5 tok/s | Memory Bandwidth |
| **Decode (AR)** | TPOT (avg) | 25.36 ms | 32.6 ms | 40.8 ms | Memory Bandwidth |
| **Decode MTP (k=2)** | TPS (avg) | 67.1 tok/s | 52.2 tok/s | 41.8 tok/s | Memory Bandwidth |
| **E2E (AR)** | TTFT + decode | 22.05 s | 25.81 s | 33.11 s | Chunked-prefill BW + decode BW |
| **E2E (MTP)** | TTFT + decode | 12.82 s | 16.63 s | 22.76 s | Chunked-prefill BW + decode BW |

> **Anchors (Panther Lake 3-tier)**:
> - **Peak**: 135 GB/s LPDDR5x spec × 60 TFLOPs FP16 (iGPU nominal)
> - **Measured**: 105 GB/s sustained × **30 TFLOPs** (~50% frequency
>   drop under sustained compute-bound load — Panther Lake DVFS thermal cap)
> - **Target**: 84 GB/s (= 80% × 105) × 21 TFLOPs (= 70% × 30)
>
> **Why chunked prefill is mandatory**: full-prefill activation at T=32K
> = 5.92 GiB pushes total ~30.6 GiB > 28 GiB UMA → OOM. Chunked T=4096
> forces 8× per-chunk weight reload (22 GB × 8), which is the dominant
> TTFT term. The default chunk size was raised 512 → 4096 per
> `laiath/crates/laiath-model/src/arches.rs` (qwen35moe arch, PR #609),
> cutting TTFT ~52% because larger chunks amortize the per-chunk weight
> reload over 8× more tokens. Per skill §7.1, per-chunk time =
> max(compute, mem-incl-BF16-activation) summed per kernel:
> - SDP cumulative across 8 chunks (∝T², causal: history-full +
>   diagonal-half; chunk-independent): 1.47 s @60 / **2.93 s @30** / 4.19 s @21
> - Non-SDP per-kernel max(compute, mem-incl-BF16-activation) @30/105:
>   FA proj ~0.60 s + LinAttn ~2.93 s + MoE ~2.99 s = ~6.52 s @30
> - lm_head: last-token only (~0, negligible — NOT all-position)
> - TTFT total: 5.70 s / **9.46 s** / 13.07 s
>
> **MoE per-chunk memory includes the BF16 expert activation** (gathered
> input M·topk·dim + gate/up/down output), not just the 256-expert weight
> reload — this is why the per-chunk MoE (~3 s over 8 chunks) is larger
> than a weight-only estimate. MoE is memory-bound at all anchors.
>
> The legacy WL-05 prefill figure of 5.60 s assumed a single-shot
> compute-bound prefill that **physically cannot run** on this SKU due
> to activation OOM. The corrected chunked TTFT is 3-4× larger.
> MTP speedup (1.69×, decode-only) remains BW-independent.
>
> **MTP-KV accounting (corrected 2026-05)**: verify reads base KV
> **once per round** (qlen=k+1 attends prior KV via causal mask, not
> k+1 separate reads); draft chain reads only the **1-layer draft KV
> ≈ base_kv/10** (FROZEN_KV; draft head has 1 FA layer vs base's 10).
> See `skills/llm-roofline-analyzer/skill.md` §6.3.1. Older revisions
> of this doc used the legacy `draft_step = full_draft_GGUF + base_KV`
> formulation which over-counted draft KV at long context (44.3
> tok/s in the legacy formula vs 52.85 tok/s corrected). Use the
> 52.85 anchor for all cross-WL apples-to-apples comparisons.

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-05 enabled features (MTP draft head, radix prefix cache) are folded in.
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
> (32K cached prefix — re-summarize same doc with different instructions)
> → cushion=3, num_slots=8.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (max_ctx = 33,280, kv_stride = 512):
- Paged KV: `total_blocks = 1 × ceil(33280/64) × 3 + 8 = 1,568`; `total_slots = 100,352`;
  `shared_FA_backing = 2 × 11 × 100,352 × 512 × 2 = 2,260,729,856 B = 2.105 GB`
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation chunked (T_chunk=512): `194,048 × 1 × 512 + 993,280 = 100,345,856 B = 0.093 GB`
- Activation chunked (T_chunk=4096, new default): `194,048 × 1 × 4096 + 993,280 = 795,793,408 B = 0.741 GiB` (×2 act-target = 1.482 GiB scratch; still fits the B=1 budget)
- Activation full:    `194,048 × 1 × 32,768 + 993,280 = 6,359,558,144 B = 5.923 GB`

| Component | chunked (T=4096, default) "GB" | full (T=32,768) "GB" |
|-----------|-------------------------------:|---------------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 |
| Paged KV pool (cushion=3, MTP=on, radix=on) | 2.105 | 2.105 |
| GDN slot pool (num_slots=8, radix=on) | 0.491 | 0.491 |
| Activation | 0.741 | 5.923 |
| OS overhead | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **25.396** | **30.578 ❌** |
| **TARGET (act × 2)** | **26.137** | **36.501 ❌** |
| **Headroom (target vs 28 GB)** | **1.86** | **N/A (over by 8.50)** |

> ⚠️ **Critical**: full-prefill mode (single forward over the whole 32K input)
> does NOT fit on 28 GB UMA — the 5.92 GiB activation buffer at T=32,768 is a
> roofline-level architectural fact (not implementation overhead). WL-05 32K
> context is **only viable under chunked-prefill scheduling** on this hardware.
> The harness must run WL-05 with chunked prefill enabled; full prefill mode is
> NOT_VIABLE for this WL on the target SKU.

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| M5 MTP (k=2, alpha=0.928) | 1.69× decode speedup (31.2 → 52.85 tok/s @105 measured); BW-independent ratio. Speedup grows with context (vs short-ctx ~1.6×) because the corrected formula's verify-once + 1-layer-draft-KV terms shift more BW into amortized weight terms at long ctx. | Required |
| Prefix Attention (Radix, 32K cached) | TTFT collapses from 5.60s cold to 0.032s warm (cache-hit single decode step); enables interactive re-summarization of same document | Required |
| Chunked Prefill (T_chunk=4096, default raised 512→4096 per arches.rs PR #609) | Mandatory at 32K context: full-prefill activation (5.92 GiB) does NOT fit on 28 GiB UMA. Chunked-prefill is the only viable scheduling mode. At T_chunk=4096 (8 chunks) activation = 0.741 GiB (×2 = 1.482 GiB scratch), still fits B=1; TTFT drops ~52% vs 512 default | Required |

> Prefill TTFT is compute-bound (AI=15,090) — unchanged by BW anchor.

---

### M5 MTP Configuration (Mandatory)

```yaml
mtp_config:
  mechanism: built-in_single_layer_draft_head
  draft_tokens_k: 2
  acceptance_rate_alpha: 0.928  # measured empirical

  base_model:
    name: Qwen3.6-35B-A3B
    quantization: Q4_K_M_UD
    size_gb: 22.135
    layers: 40 (30 GDN + 10 FA)
    experts: 256, top-8 active
    hidden_size: 2048
    moe_intermediate_size: 512

  draft_model:
    type: built-in_mtp_head  # from config.json mtp_num_hidden_layers=1
    architecture: 1 GatedDeltaNet layer + own Q4_0 LM head (separate GGUF)
    quantization: Q4_0
    size_mb: 455  # entire draft GGUF (dense, fully loaded per token)
    layers: 1 (single GDN layer, dense FFN — NO MoE routing)
    lm_head: own_q4_0  # dedicated Q4_0 LM head inside draft GGUF (NOT shared with base Q6_K)
    kv_sharing: FROZEN_KV  # reuses base model's 10-layer FA KV cache
    state_sharing: true  # shares GDN state with base model
    dedicated_embeddings: false  # shares base embeddings

  performance:
    # MTP-KV accounting per skill §6.3.1 (corrected 2026-05).
    # Verify reads base KV ONCE per round (qlen=k+1 attends prior KV
    # via causal mask); draft chain reads only the 1-layer draft KV
    # (≈ base_kv / num_FA_base_layers = 676.6 / 10 = 67.66 MB) — NOT
    # the full base 10-layer KV.
    draft_bw_per_step_mb: 544.66       # 477 (draft weights) + 67.66 (1-layer draft KV @ ctx_avg=33025)
    draft_chain_bw_mb: 1089.32         # k=2 × 544.66
    draft_chain_time_ms_135: 8.07      # 1089.32 / 135
    draft_chain_time_ms_105: 10.37     # 1089.32 / 105
    verify_expert_union_n3: 23.3       # E_union(3) for 256e top-8
    verify_bw_mb: 4451.93              # 2077.19 (non-expert) + 23.3×72.88 (experts) + 676.66 (base KV)
    verify_time_ms_135: 32.98          # 4451.93 / 135
    verify_time_ms_105: 42.40          # 4451.93 / 105
    mtp_round_bw_mb: 5541.25           # draft_chain + verify
    mtp_round_time_ms_135: 41.05       # @ 135 GB/s
    mtp_round_time_ms_105: 52.77       # @ 105 GB/s
    expected_accepted_tokens: 2.789    # 1 + 0.928 + 0.928^2
    effective_tps_135: 67.95           # 2.789 / 0.04105
    effective_tps_105: 52.85           # 2.789 / 0.05277
    speedup: 1.69x                     # BW-independent (vs AR 31.23 @105)
```

### Radix Attention (Prefix Sharing) Configuration

```yaml
radix_attention_config:
  mechanism: radix_tree_kv_cache
  description: >
    Prefix tree indexes KV cache entries by token-sequence prefix.
    Repeated prompts (system prompt, shared document context) are
    computed once and reused across subsequent requests without
    re-running prefill for the cached portion.

  wl06_scenario:
    # WL-06 is single-turn document summarization.
    # Prefix benefit: if the same document is summarized with different
    # instructions, the 32K document KV can be cached and only the
    # new instruction tokens (typ. 256) need fresh prefill.
    cached_prefix_tokens: 32768  # full document cached after first run
    new_query_tokens: 256        # only instruction changes per re-run
    prefix_kv_size_mb: 671       # 32768 * 0.02048 MB/tok
    ttft_with_prefix: 0.032s    # cache-hit fast path: single decode step

  memory_impact:
    persistent_kv_gb: 0.67      # prefix KV stored in memory
    total_with_prefix: 24.01    # baseline 23.34 + 0.67 prefix KV
    headroom_gb: 3.99           # on 28 GB

  tree_config:
    eviction_policy: LRU
    max_cached_prefixes: 1      # single session, 1 document
    hash_granularity: token     # exact prefix match
    gc_trigger_headroom_gb: 1.0 # evict if headroom < 1 GB

  constraints:
    - "Only benefits repeated queries against the same document"
    - "First request pays full TTFT (5.60s); subsequent requests benefit"
    - "No impact on decode TPS (KV still fully read per token)"
    - "Requires HiCache (M1) for cache management"
```

---

## 1. Purpose and Classification

**Category**: Long-context (KV memory pressure)

This workload tests document summarization with maximum context length (32K tokens). It specifically stresses KV cache memory usage and bandwidth requirements. The model's hybrid architecture (30 GDN + 10 FA layers) makes it viable at 32K on 28 GB UMA — only 10 layers produce KV cache, keeping memory manageable with 4.66 GB headroom (Q4_K_M).

**Mandatory Optimization**: M5 MTP (k=2) provides 1.69× decode speedup at negligible memory cost (+0.45 GB), making interactive document summarization feasible (67.95 tok/s @135 / 52.85 tok/s @105 roofline vs 40.2 / 31.23 AR baseline).

## 2. Expected Metrics and Thresholds

```yaml
thresholds:
  # Decode phase — AR baseline (based on 105 GB/s measured BW)
  decode_tok_s_min: 24.5         # 80% of 30.7 (105 measured roofline, f32 GDN state)
  decode_tok_s_stretch: 30.7     # 100% of 105 measured
  # Decode phase — MTP k=2
  decode_tok_s_mtp_min: 41.8     # 80% of 52.2 (MTP @ 105 measured, corrected formula, f32 GDN state)
  decode_tok_s_mtp_stretch: 52.2 # 100% MTP @ 105
  mtp_speedup_min: 1.65          # BW-independent ratio (theoretical 1.68×, 2% margin)
  # Prefill phase (compute-bound — BW-independent)
  ttft_ms_p95_max: 7000          # 80% target (cold start), compute-bound
  ttft_ms_prefix_max: 100        # With radix prefix cached
  # Memory (roofline targets, activation × 2 policy)
  # NOT_VIABLE under full-prefill on 28 GB UMA — see §Memory Footprint warning.
  # Harness MUST run WL-05 under chunked-prefill (T_chunk = 4096, default raised 512→4096 per arches.rs PR #609).
  memory_gb_max: 24.84                # production chunked target (binary GiB; MTP+radix, act × 2)
  memory_gb_floor_chunked: 24.75      # production roofline floor (binary GiB; act × 1)
  scheduling_mode_required: chunked_prefill  # full-prefill NOT_VIABLE (30.58 GiB floor / 36.50 GiB target > 28 GiB SKU)
  # Workload shape
  ctx_tokens_max: 32768
  output_tokens: 512
  # Quality
  quality_rouge_l_min: 0.35
```

## 3. How to Run

```bash
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-tokens 512 \
  --mtp-k 2 \
  --input-file tests/inputs/wl-06-document-summary.jsonl
```

## 4. Performance Targets

### Prefill Phase (TTFT)

| Metric | 100% Roofline | 80% Target | Notes |
|--------|---------------|------------|-------|
| Prefill time (32K) | 5.57s | 6.96s | Compute-bound: 334 TFLOP / 60 TF |
| First decode token | 23.95 ms | 29.94 ms | BW-bound at C=32,768 |
| **TTFT (cold)** | **5.60s** | **7.00s** | Prefill dominates |
| TTFT (prefix cached) | 0.032s | 0.040s | Cache-hit single decode step |

### Decode Phase (TPOT / TPS)

| Metric | 100% @ 135 peak | 100% @ 105 measured | Target (80% @ 105) | Notes |
|--------|-----------------|---------------------|---------------------|-------|
| **Baseline TPS** | 39.4 tok/s | **30.7 tok/s** | **24.5 tok/s** | step_BW = 3,422 MB/tok @ ctx_avg=32,896 (f32 GDN state) |
| Baseline TPOT | 25.36 ms | 32.6 ms | 40.8 ms | 1000/TPS |
| **MTP TPS (k=2)** | 67.1 tok/s | **52.2 tok/s** | **41.8 tok/s** | 1.69× speedup (BW-independent; corrected formula per skill §6.3.1) |
| MTP TPOT (effective) | 18.13 ms | 23.31 ms | 29.14 ms | cycle_time / E[accepted] |

> **BW anchors**: 135 GB/s spec peak, 105 GB/s measured under decode. Thresholds = 80% of 105 measured.

## 5. Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-06"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-06.jsonl
  - name: memory_peak
    regex: "memory_peak_gb=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-06.jsonl
  - name: ttft_measurement
    regex: "ttft_ms=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-06.jsonl
  - name: mtp_acceptance
    regex: "mtp_alpha=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-06.jsonl
```

## 6. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-18T00:00:00Z
    run_artifact: null
    mtp_status: REQUIRED
```

## 7. Ownership and Canonicity

- This is the canonical workload doc for WL-06.
- Supersedes: `none`

## 8. Related Workloads

- Extends: WL-01 (baseline chat) with maximum context
- Roofline reference: `docs/models/qwen3.6-35b-a3b/roofline/Qwen36_35B_A3B_MTP_Roofline_Analysis.md`

## 9. Correctness Contract

```yaml
correctness_claims:
  - id: long_context_throughput
    type: throughput_invariant
    claim: "Achieve 25.0+ tok/s decode at 32K context (Q4_K_M, 80% of 105 measured)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-06.rs
    expected_markers:
      - decode_complete
    failure_mode: "Memory-bound performance regression at long context"
    owner_lens: performance
  - id: mtp_speedup
    type: throughput_invariant
    claim: "MTP k=2 achieves 42.3+ tok/s (80% of 105 measured, 1.69× speedup)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-06.rs
    expected_markers:
      - decode_complete
      - mtp_acceptance
    failure_mode: "MTP acceptance rate degradation or draft overhead too high"
    owner_lens: performance
  - id: memory_safety
    type: resource_invariant
    claim: "Peak memory stays under chunked target 24.84 GiB with MTP+radix production config (act × 2 policy); full prefill NOT_VIABLE"
    correctness_axis: resource_usage
    runner_refs:
      - tests/bench/wl-06.rs
    expected_markers:
      - memory_peak
    failure_mode: "Memory leak or unexpected allocation"
    owner_lens: reliability
```

## 10. Test Cases

### Test Coverage Spectrum

The test cases below cover seven axes relevant to WL-06's long-context
document summarization workload:

| Axis | Tests | What It Proves |
|------|-------|----------------|
| **Throughput** | TC-01, TC-02, TC-03 | Decode BW utilization at 32K context |
| **Latency** | TC-04, TC-05 | TTFT prefill performance (cold & warm) |
| **Memory** | TC-06, TC-07 | Peak footprint stays within 28 GB budget |
| **Stability** | TC-08, TC-09 | No degradation over sustained decode |
| **Scalability** | TC-10, TC-11 | Behavior across context-length spectrum |
| **Feature Interaction** | TC-12, TC-13 | MTP + Prefix combined correctness |
| **Quality** | TC-14, TC-15 | Output coherence and completeness |

---

### TC-Release: 32K Chunked-Prefill Peak Memory (Release Headline)

**Purpose**: Single-config release-headline test demonstrating that chunked prefill (T_chunk=4096, default raised 512→4096 per arches.rs PR #609) keeps peak memory within the 28 GiB UMA SKU at 32K input — full-prefill mode is NOT_VIABLE. Subset of TC-06; reported alongside release notes.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute. (Memory capacity rows compare against the 28 GiB binary UMA budget directly, no 80% derating.)

**Parameters** (fixed):
- Input / Output: 32768 / 256 tokens (ctx_avg = 32896)
- Scheduling: chunked prefill, T_chunk = 4096 (default raised 512→4096 per arches.rs PR #609)
- Mode: MTP k=2 + radix on (production config)
- Concurrency: single
- Quant: Q4_K_M (UD)

**Pass criteria** (2-row chunked vs full comparison):

| Scheduling | T_chunk | Peak Mem TARGET (act × 2, GiB) | Headroom on 28 GiB | Verdict |
|---|---:|---:|---:|---|
| Chunked prefill | 4096 (default) | **26.137** | 1.86 GiB | **VIABLE** |
| Full prefill | 32,768 | 36.501 ❌ | over by 8.50 GiB | NOT_VIABLE |

**Reported metric**: Peak memory @ chunked prefill (T_chunk=4096 default) = **26.14 GiB** (act × 2 target on 28 GiB SKU). Demonstrates chunked-prefill saves **10.36 GiB** vs full-prefill at 32K input — the 5.92 GiB activation buffer at T=32,768 is a roofline-level architectural fact.

---

### 11.1 Throughput Tests

#### TC-01: Baseline Decode TPS at 32K Context

**Purpose**: Validate baseline Q4_K_M decode throughput at maximum context.

**Preconditions**: Model loaded, 32K input prefilled, MTP disabled.

**Procedure**:
1. Load `wl-06-document-summary.jsonl` (32K-token document)
2. Disable MTP (`--mtp-k 0`)
3. Generate 512 output tokens
4. Measure per-token decode latency

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TPS | ≥ 25.0 tok/s | HARD | 80% of 31.2 @ 105 measured |
| TPOT p50 | ≤ 40.0 ms | HARD | 1000/25.0 |
| TPOT p99 | ≤ 46.0 ms | SOFT | No outlier spikes |
| Peak memory (chunked target, baseline, act×2) | <= 24.84 GiB | HARD | Roofline target; full prefill is NOT_VIABLE on 28 GB |

**Derived from**: step_BW = 3,359.4 MB/tok at ctx_avg=32,896 → 32.0 ms @ 105 → 31.2 tok/s

---

#### TC-02: MTP k=2 Decode TPS

**Purpose**: Validate MTP speculative decoding speedup at full context.

**Preconditions**: Model + draft head loaded, 32K input prefilled.

**Procedure**:
1. Load with `--mtp-k 2`
2. Generate 512 output tokens
3. Measure effective TPS and per-cycle acceptance rate

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Effective TPS | ≥ 42.3 tok/s | HARD | 80% of 52.85 @ 105 measured |
| Acceptance rate alpha | ≥ 0.92 | HARD | Mean over 512 tokens (target 0.928) |
| Min-window alpha | ≥ 0.85 | HARD | Per-window stability |
| Speedup vs TC-01 baseline | ≥ 1.60× | HARD | Margin below theoretical 1.69× (corrected formula) |
| Draft head memory | ≤ 500 MB | HARD | Draft-specific weights |
| Peak memory (MTP mode, chunked target, act×2) | <= 24.84 GiB | HARD | Roofline target |

**Derived from**: MTP round_BW = 5,541.25 MB → round_ms @ 105 = 52.77 ms; E[accepted] = 2.789 → 52.85 tok/s. (Corrected formula per skill §6.3.1: verify reads base KV once; draft chain reads 1-layer draft KV ≈ base_kv/10. Legacy formula yielded 42.9 tok/s.)

---

#### TC-03: Sustained Throughput (Full E2E)

**Purpose**: Confirm E2E time aligns with roofline prediction.

**Preconditions**: Cold start (no cached KV).

**Procedure**:
1. Measure wall-clock from prompt submission to final output token
2. Break into TTFT + decode phases

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| E2E total (AR) | ≤ 26.04s | HARD | 80% target @ 105 measured (TTFT 5.60 + decode 16.35 / 0.80) |
| E2E total (MTP) | ≤ 17.69s | HARD | 80% target @ 105 measured (TTFT 5.60 + decode 9.67 / 0.80) |
| TTFT component | ≤ 7.0s | HARD | Compute-bound, BW-independent |
| Decode component (AR) | ≤ 20.44s | HARD | 511 × 32.0 ms / 0.80 |
| Peak memory during E2E (chunked target, baseline, act×2) | <= 24.84 GiB | HARD | No OOM; chunked-prefill mandatory |

**Derived from**: AR E2E = 5.60 + 16.35 = 21.95s (100% @ 105); MTP E2E = 5.60 + 9.67 = 15.27s (100% @ 105)

---

### 11.2 Latency Tests

#### TC-04: TTFT Cold Start (32K Compute-Bound Prefill)

**Purpose**: Validate prefill latency at maximum context with cold KV cache.

**Preconditions**: No cached prefixes, full 32K document as input.

**Procedure**:
1. Clear all KV caches
2. Submit 32K-token document + summarization instruction
3. Measure time to first output token

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TTFT | ≤ 7000 ms | HARD | 80% target, cold start |
| TTFT sanity lower bound | ≥ 4000 ms | SOFT | Below = measurement error |
| Peak memory during chunked prefill | ≤ 24.84 GiB | HARD | Roofline target, act × 2, T_chunk=4096 (default raised 512→4096 per arches.rs PR #609 — see §Memory Footprint note on peak-memory target at 4096) |
| Scheduling mode | chunked_prefill | HARD | Full-prefill NOT_VIABLE (30.58 GiB floor / 36.50 GiB target > 28 GiB SKU; binary GiB) |

**Derived from**: B.2 prefill = 334 TFLOPs / 60 TF/s = 5.57s → TTFT = 5.60s (compute-bound, BW-independent)

---

#### TC-05: TTFT Warm Start (Radix Prefix Cached)

**Purpose**: Validate near-instant TTFT when document KV is already cached.

**Preconditions**: Same 32K document previously prefilled, KV in radix cache.

**Procedure**:
1. First run: submit document (pays full TTFT)
2. Second run: change only instruction suffix (256 tokens new)
3. Measure TTFT on second run

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TTFT | ≤ 40 ms | HARD | 80% target; prefix bypassed, single decode step |
| TTFT sanity lower bound | ≥ 10 ms | SOFT | Below = measurement error |
| Cache hit marker | radix_hit_tokens ≥ 32000 | HARD | Prefix cache used |
| Peak memory (chunked target, with prefix KV) | ≤ 24.84 GiB | HARD | Roofline target, act × 2 |

**Derived from**: Cache-hit TTFT = single decode step ≈ 32.0 ms @ 105 → 40.0 ms target (80% gate)

---

### 11.3 Memory Tests

#### TC-06: Peak Memory — Baseline Configuration

**Purpose**: Confirm baseline model + KV fits within budget.

**Preconditions**: Model loaded, generating at max context (33,280).

**Procedure**:
1. Load model with `--full-load`
2. Prefill 32K document
3. Generate 512 output tokens
4. Record peak RSS at max context (token 512, C=33,280)

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Peak memory (chunked target, baseline, act × 2) | ≤ 24.84 GiB | HARD | Roofline target |
| Memory growth during decode | ≤ 12 MB over 512 tokens | HARD | KV growth only: 512 × 0.02048 MB = 10.5 MB |
| No OOM or allocation failure | 0 events | HARD | Must complete full generation |
| Scheduling mode | chunked_prefill (T_chunk = 4096, default raised 512→4096 per arches.rs PR #609) | HARD | Full-prefill is NOT_VIABLE on 28 GB |

**Derived from**: production roofline floor 24.75 GiB (binary GiB; act × 1) + activation × 2 margin → target 24.84 GiB

---

#### TC-07: Peak Memory — MTP + Prefix Combined

**Purpose**: Validate worst-case memory (all features enabled).

**Preconditions**: MTP enabled, prefix cache populated.

**Procedure**:
1. Load with `--mtp-k 2`
2. First run: full 32K prefill (populates prefix cache)
3. Second run: 256-token delta + generate 512 tokens
4. Measure peak at max usage (both prefix KV + active KV + draft head)

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Peak memory (chunked target, MTP+Prefix, act × 2) | ≤ 24.84 GiB | HARD | Roofline target |
| Headroom | ≥ 4.5 GB on 28 GB | HARD | Safety margin (chunked-prefill mode) |
| No OOM or cache eviction | 0 events | HARD | Decode must complete without eviction |
| Memory breakdown auditable | All components visible | SOFT | Log shows weights+KV+state+draft+prefix |
| Scheduling mode | chunked_prefill | HARD | Full-prefill is NOT_VIABLE |

**Derived from**: production roofline (MTP+radix on, cushion=3, num_slots=8): 24.84 GiB chunked target (act × 2)

---

### 11.4 Stability Tests

#### TC-08: Throughput Stability Over 512 Tokens

**Purpose**: Detect TPS degradation as context grows during decode.

**Preconditions**: 32K prefilled, generating 512 tokens.

**Procedure**:
1. Measure TPS in 64-token windows (8 windows)
2. Compare first window (C≈32,768) vs last window (C≈33,280)

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TPS coefficient of variation | ≤ 5% | HARD | Across 8 windows |
| Last-window TPS | ≥ 0.95 × first-window | HARD | No degradation |
| Max TPOT spike | ≤ 2× median TPOT | HARD | No stalls |
| Peak memory growth | ≤ 12 MB over 512 tokens | SOFT | Only KV growth expected |

**Rationale**: KV grows by only 512 tokens (1.5% of context), so TPS should be
nearly constant. A drop > 5% indicates scheduling or cache-pressure issue.

---

#### TC-09: MTP Acceptance Rate Stability

**Purpose**: Verify acceptance rate doesn't degrade during long decode.

**Preconditions**: MTP k=2 enabled, 32K prefilled.

**Procedure**:
1. Record per-cycle acceptance (accept 0, 1, or 2 draft tokens) across full 512 output
2. Compute rolling alpha in 64-token windows

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Mean alpha | ≥ 0.92 | HARD | Over full 512-token generation (target 0.928) |
| Min window alpha | ≥ 0.85 | HARD | No window drops below 85% |
| Monotonic decline | Not allowed | SOFT | Would indicate distribution drift |
| Peak memory (MTP active, chunked target act×2) | <= 24.84 GiB | SOFT | Roofline target |

**Rationale**: Constant alpha=0.928 assumed in roofline. Drift invalidates
1.37x speedup claim.

---

### 11.5 Scalability Tests

#### TC-10: Context-Length Sweep (Prefill Scaling)

**Purpose**: Characterize TTFT scaling across the context spectrum.

**Preconditions**: Documents of varying lengths prepared.

**Procedure**:
1. Prefill documents at: 4K, 8K, 16K, 24K, 32K tokens
2. Measure TTFT at each length
3. Confirm BW-bound to compute-bound transition

**Pass criteria (per Input Length row; Cartesian; binary GiB)**:

| Input Length | Prefill FLOPs (TF) | compute_ms@60 | BW_ms@105 | TTFT (max) | Target 80% | Regime | Memory chunked (GiB) |
|---:|---:|---:|---:|---:|---:|---|---:|
| 4,096  | 0.7   | 11.7    | 210.81 | 210.81 ms | 263.5 ms  | BW-bound      | 23.038 |
| 8,192  | 3.0   | 50.0    | 210.81 | 210.81 ms | 263.5 ms  | BW-bound      | 23.296 |
| 16,384 | 25.0  | 416.7   | 210.81 | 416.7 ms  | 520.9 ms  | compute-bound | 23.812 |
| 24,576 | 110.0 | 1,833.3 | 210.81 | 1,833.3 ms| 2,291.6 ms| compute-bound | 24.326 |
| 32,768 | 334.0 | 5,566.7 | 210.81 | 5,566.7 ms| 6,958.3 ms| compute-bound | 24.842 |

Full prefill at T=32,768 → activation 6.36 GiB → NOT_VIABLE on 28 GiB. Chunked T_chunk=4096 (default raised 512→4096 per arches.rs PR #609) mandatory.

**FLOPs formula** (per B.1 structure at arbitrary T):
```
Linear terms (scale with T):
  GDN projections: 66.0 × (T/32768)
  FA projections: 17.9 × (T/32768)
  MoE experts: 66.0 × (T/32768)
  Shared experts: 8.3 × (T/32768)

Quadratic term (T² attention, dominates at long T):
  FA T² scores: 175.9 × (T/32768)²

Total FLOPs(T) = 158.2×(T/32768) + 175.9×(T/32768)²
```

**Validation**: TTFT should scale approximately as O(T²) due to FA attention
scores (53% of FLOPs at 32K, growing to 87% share as T increases). At T=4K the
T² term is only 12% of total FLOPs; by T=32K it dominates. Linear scaling at low
T is EXPECTED — the O(T²) dominance emerges only above ~16K.

---

#### TC-11: Decode TPS vs Context Length

**Purpose**: Characterize decode BW scaling across context spectrum.

**Preconditions**: Prefill completed at each length, MTP disabled.

**Procedure**:
1. Prefill at: 4K, 8K, 16K, 24K, 32K
2. Generate 512 tokens at each
3. Measure average decode TPS

**Pass criteria (per Context row; Cartesian; targets = 80% × TPS_roofline @ 105; binary GiB)**:

| ctx_start | ctx_avg | step_BW (MB) | step_ms@105 | TPS_AR @105 | Target 80% (tok/s) | Memory chunked (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096  | 4,352  | 2,774.5 | 26.4 | 37.8 | 30.3 | 23.038 |
| 8,192  | 8,448  | 2,858.5 | 27.2 | 36.7 | 29.4 | 23.296 |
| 16,384 | 16,640 | 3,026.3 | 28.8 | 34.7 | 27.8 | 23.812 |
| 24,576 | 24,832 | 3,194.2 | 30.4 | 32.9 | 26.3 | 24.326 |
| 32,768 | 32,896 | 3,359.4 | 32.0 | 31.3 | 25.0 | 24.842 |

**Memory gate**: Peak memory at each context must remain ≤ chunked target (act×2, with MTP) in column above. Full-prefill mode is NOT_VIABLE on 28 GiB SKU.

**Validation**: TPS should decrease linearly with context (KV BW grows linearly).
Sub-linear decrease indicates KV not fully loaded; super-linear indicates cache
thrashing.

---

### 11.6 Feature Interaction Tests

#### TC-12: MTP + Prefix Attention Combined

**Purpose**: Verify MTP and prefix caching work correctly together.

**Preconditions**: 32K document cached in radix tree, MTP enabled.

**Procedure**:
1. First request: full 32K prefill + 512 decode (populates cache)
2. Second request: new 256-token instruction, MTP k=2 decode
3. Measure both TTFT and decode TPS on second request

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TTFT | ≤ 40 ms | HARD | Prefix cache hit (single decode step) |
| Decode TPS | ≥ 42.3 tok/s | HARD | MTP benefit preserved (80% of 42.9 @ 105) |
| Output quality | ROUGE-L within 0.05 of non-cached | SOFT | Correctness |
| Peak memory (MTP + Prefix, chunked target act×2) | <= 24.84 GiB | HARD | Roofline target; full prefill NOT_VIABLE |

**Rationale**: The prefix cache provides KV for the document; MTP provides
decode speedup. These must compose without interference (e.g., draft head
must see cached KV correctly).

---

#### TC-13: Cache Eviction Under Memory Pressure

**Purpose**: Verify graceful degradation when radix cache is evicted.

**Preconditions**: Memory headroom artificially constrained.

**Procedure**:
1. Populate prefix cache with 32K document KV (~671 MB)
2. Simulate memory pressure (allocate padding to reduce headroom < 1.0 GB)
3. Verify GC trigger evicts prefix cache
4. Submit new request and confirm fallback to cold-start TTFT

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Eviction completes | No crash/corruption | HARD | Graceful degradation |
| Post-eviction TTFT | 5.6–7.0s | HARD | Returns to cold-start |
| Decode TPS post-eviction | ≥ 25.0 tok/s | HARD | Model weights intact (80% of 31.2 @ 105) |
| Memory after eviction (chunked target act×2) | <= 24.84 GiB | HARD | Roofline baseline (eviction returns prefix KV) |
| `gc_eviction` marker | Present in log | HARD | Observability contract |

---

### 11.7 Quality Tests

#### TC-14: Summary Completeness

**Purpose**: Verify output covers document's key points at 32K context.

**Preconditions**: Standard test document with known key points annotated.

**Procedure**:
1. Submit annotated 32K test document with "summarize" instruction
2. Generate 512-token summary
3. Score against annotated key-point checklist

**Pass criteria**:
- ROUGE-L >= 0.35 against reference summary
- Key-point coverage >= 70% (at least 7/10 annotated points mentioned)
- No hallucinated facts (0 fabrication errors in manual spot-check)
- Output is coherent English (perplexity < 20 under reference model)

**Rationale**: Long-context summarization quality validates that the KV cache
and attention mechanism correctly propagate information from early tokens.
Quality below threshold may indicate KV quantization error or attention
window truncation.

---

#### TC-15: Output Truncation Behavior

**Purpose**: Verify the model uses full 512-token output budget appropriately.

**Preconditions**: 32K document that requires substantial summary.

**Procedure**:
1. Generate with `--max-tokens 512`
2. Record actual output length
3. Verify clean sentence termination (not mid-word cutoff)

**Pass criteria**:
- Output length >= 400 tokens (uses >= 78% of budget for substantial docs)
- Ends on sentence boundary (period, question mark, or newline)
- No `<|endoftext|>` or garbage tokens in output
- If output < 200 tokens: flag as potential attention degradation

---

### Test Execution Matrix

| Test | Baseline | MTP | Prefix | MTP+Prefix | Priority |
|------|----------|-----|--------|------------|----------|
| TC-01 | ✅ | — | — | — | P0 |
| TC-02 | — | ✅ | — | — | P0 |
| TC-03 | ✅ | — | — | — | P1 |
| TC-04 | ✅ | — | — | — | P0 |
| TC-05 | — | — | ✅ | — | P1 |
| TC-06 | ✅ | — | — | — | P0 |
| TC-07 | — | — | — | ✅ | P1 |
| TC-08 | ✅ | — | — | — | P1 |
| TC-09 | — | ✅ | — | — | P1 |
| TC-10 | ✅ | — | — | — | P2 |
| TC-11 | ✅ | — | — | — | P2 |
| TC-12 | — | — | — | ✅ | P1 |
| TC-13 | — | — | ✅ | — | P2 |
| TC-14 | ✅ | — | — | — | P1 |
| TC-15 | ✅ | — | — | — | P2 |

**Priority Legend**:
- **P0**: Gate for any release — blocks CI merge
- **P1**: Required for performance claims — blocks benchmark publication
- **P2**: Characterization — informational, does not block

---

## Appendix A: Hardware and Model Reference

### Hardware
- Platform: Intel Panther Lake iGPU SKU1
- Memory: 28 GB UMA LPDDR5x, 135 GB/s peak bandwidth
- Compute: 60 TFLOPs FP16
- Storage: NVMe Gen4 x4, 7 GB/s read
- Ridge point: 60 TFLOPs / 135 GB/s = 444 FLOP/byte

### Model Architecture
- Qwen3.6-35B-A3B (35B MoE, 256 experts top-8, ~3B active/token)
- 30 GDN (linear attention) + 10 FA (full GQA) layers
- hidden_size: 2048, num_attention_heads: 16, num_kv_heads: 2, head_dim: 256
- moe_intermediate_size: 512, shared_expert_intermediate_size: 512
- KV cache: 10 FA layers only, 0.02048 MB/token (base-10, bf16)
- GDN state: 63 MB/session (recurrent, no context growth; 30 layers × 2.1 MB)
- MTP: Built-in 1-layer draft head (477 MB Q4_0), k=2, alpha=0.928 measured
- Quantization: Q4_K_M UD (22.135 GB / 20.614 GiB; skill-verified)
- Base: https://hf-mirror.com/unsloth/Qwen3.6-35B-A3B-GGUF

### Units Convention

All values in this document use **base-10 (SI) units**:
- 1 MB = 1,000,000 bytes (10^6)
- 1 GB = 1,000,000,000 bytes (10^9)

This matches the authoritative MTP roofline reference and parse_gguf.py output.

### Q4_K_M UD Quantization Breakdown

| Component | Format | Bytes/Weight | Per-Layer | Layers | Total |
|-----------|--------|--------------|-----------|--------|-------|
| Embedding | Q8_0 | 1.0625 | 515.3 MB | 1 | 515.3 MB |
| LM Head | Q6_K | 0.8125 | 394.0 MB | 1 | 394.0 MB |
| Linear attn QKV | Q8_0 | 1.0625 | 17.00 MB | 30 | 510.0 MB |
| Linear attn gate | Q8_0 | 1.0625 | 8.50 MB | 30 | 255.0 MB |
| Linear SSM out | Q8_0 | 1.0625 | 8.50 MB | 30 | 255.0 MB |
| SSM params | F32 | 4.0 | 0.63 MB | 30 | 18.8 MB |
| Full attn Q | Q8_0 | 1.0625 | 17.00 MB | 10 | 170.0 MB |
| Full attn K | Q8_0 | 1.0625 | 1.06 MB | 10 | 10.6 MB |
| Full attn V | Q8_0 | 1.0625 | 1.06 MB | 10 | 10.6 MB |
| Full attn O | Q8_0 | 1.0625 | 8.50 MB | 10 | 85.0 MB |
| MoE gate_exps | Q4_K | 0.5625 | 144.0 MB | 40 | 5,760 MB |
| MoE up_exps | Q4_K | 0.5625 | 144.0 MB | 40 | 5,760 MB |
| MoE down_exps (L0-37) | Q5_K | 0.6875 | 176.0 MB | 38 | 6,688 MB |
| MoE down_exps (L38-39) | Q6_K | 0.8125 | 208.0 MB | 2 | 416.0 MB |
| Router (gate_inp) | F32 | 4.0 | 2.00 MB | 40 | 80.0 MB |
| Shared expert (gate+up+down) | Q8_0 | 1.0625 | 3.18 MB | 40 | 127.2 MB |
| Norms (RMSNorm) | F32 | 4.0 | ~0.008 MB | ~80 | 0.6 MB |
| **TOTAL** | — | — | — | — | **~22.135 GB** (skill-verified GGUF file size) |

---

## Appendix B: Roofline Calculations

### B.1 Prefill FLOPs (T = 32,768 tokens)

```
1. Linear attention projections (30 layers):
   attn_qkv: 30 x 2 x 8192 x 2048 x 32768 = 33.0 TFLOPs
   attn_gate: 30 x 2 x 4096 x 2048 x 32768 = 16.5 TFLOPs
   ssm_out:   30 x 2 x 2048 x 4096 x 32768 = 16.5 TFLOPs
   Subtotal: 66.0 TFLOPs

2. Full attention projections (10 layers):
   attn_q:      10 x 2 x 8192 x 2048 x 32768 = 11.0 TFLOPs
   attn_k:      10 x 2 x 512 x 2048 x 32768  = 0.69 TFLOPs
   attn_v:      10 x 2 x 512 x 2048 x 32768  = 0.69 TFLOPs
   attn_output: 10 x 2 x 2048 x 4096 x 32768 = 5.50 TFLOPs
   Subtotal: 17.9 TFLOPs

3. Full attention T^2 scores (10 layers):
   QK^T:    10 x 16 heads x 2 x 32768 x 32768 x 256 = 87.96 TFLOPs
   Score*V: 10 x 16 heads x 2 x 32768 x 32768 x 256 = 87.96 TFLOPs
   Subtotal: 175.9 TFLOPs

4. MoE experts (40 layers, 8 active):
   Per expert FLOPs = 2 x (512x2048 + 512x2048 + 2048x512) = 6,291,456
   8 experts x 32768 tokens x 40 layers: 66.0 TFLOPs

5. Shared experts (40 layers):
   32768 x 2 x 3 x 512 x 2048 x 40 = 8.3 TFLOPs

TOTAL PREFILL: ~334 TFLOPs
```

### B.2 TTFT Calculation

```
Prefill is compute-bound (AI_prefill = 334e12 / 22.135e9 = 15,090 >> ridge 444)

Prefill time = 334 TFLOPs / 60 TFLOPs/s = 5.57s

First decode token (at C=32,768):
  KV BW = 0.02048 x 32,768 = 671.1 MB
  Fixed BW = 2,562.1 MB
  Total BW = 3,233.2 MB
  Time = 3,233.2 / 135,000 = 23.95 ms

TTFT = 5.57s + 0.024s = 5.60s (100% Roofline)
TTFT (80% target) = 5.60 / 0.80 = 7.00s
```

### B.3 Decode Bandwidth (Per-Token)

```
Context grows from 32,769 to 33,280 during decode (512 output tokens).
Average context = (32,769 + 33,280) / 2 = 33,025

Units: Base-10 (1 MB = 1e6 bytes). KV per token = 10 x 2 x 2 x 256 x 2 = 20,480 B = 0.02048 MB

Component breakdown:

  Linear attention weights (Q8_0):
    QKV:     510.00 MB (30 x 17.00)
    gate:    255.00 MB (30 x 8.50)
    ssm_out: 255.00 MB (30 x 8.50)
    SSM params: 18.78 MB (F32)
    Subtotal: 1,038.78 MB

  Full attention weights (Q8_0):
    Q:       170.00 MB (10 x 17.00)
    K:        10.60 MB (10 x 1.06)
    V:        10.60 MB (10 x 1.06)
    O:        85.00 MB (10 x 8.50)
    Subtotal: 276.20 MB

  MoE components:
    Routers (F32):           80.32 MB (40 x 2.00 + gate_inp_shexp)
    Shared experts (Q8_0):  127.20 MB (40 x 3.18)
    Active experts (8/layer):
      L0-37: 8 x (Q4_K + Q4_K + Q5_K) = 8 x 1.8125 MB x 38 = 551.00 MB
      L38-39: 8 x (Q4_K + Q4_K + Q6_K) = 8 x 1.9375 MB x 2 = 31.00 MB
      Total active experts: 582.00 MB
    MoE subtotal: 789.52 MB

  LM Head (Q6_K): 394.00 MB

  Linear state (read + write, f32): 126.00 MB (30 layers x ~4.2 MB recurrent r+w)

  Norms: 0.64 MB

  KV cache (avg C=33,025):
    10 layers x 2 x 2 heads x 256 dim x 2 bytes x 33,025 = 676.4 MB

FIXED BW (context-independent): 2,748.35 MB
KV BW (context-dependent): 0.02049 × ctx_avg MB

step_BW(ctx_avg=32,896) = 2,748.35 + 0.02049 × 32,896 = 3,422.4 MB per token
```

### B.4 Baseline TPS

```
@ 135 GB/s (spec peak):
  Time per token = 3,422.4 MB / 135,000 MB/s = 25.35 ms
  TPS (100% Roofline) = 1000 / 25.35 = 39.4 tok/s
  TPS (80%) = 39.4 x 0.80 = 31.6 tok/s
  E2E (100%) = 5.60 + (511 x 25.35 ms) = 5.60 + 12.95 = 18.55s

@ 105 GB/s (measured under decode):
  Time per token = 3,422.4 MB / 105,000 MB/s = 32.6 ms
  TPS (100% measured) = 1000 / 32.6 = 30.7 tok/s
  TPS (80% Target) = 30.7 x 0.80 = 24.5 tok/s  ← THRESHOLD
  E2E (100%) = 5.60 + (511 x 32.6 ms) = 5.60 + 16.66 = 22.26s ≈ 22.3s
```

### B.5 MTP k=2 Analysis (corrected formula per skill §6.3.1)

```
MTP Mechanism: Built-in 1-layer FA draft head (Q4_0, 477 MB separate GGUF)
  Architecture: 1 FA layer (dense FFN, NO MoE) + own Q4_0 LM head
  Draft FA layer = 1 (vs base FA layers = 10)
Draft tokens: k=2
Measured acceptance rate: alpha = 0.928

--- KV-cache accounting (CRITICAL) ---

Verify reads the full base 10-layer FA KV cache ONCE per round
(qlen=k+1=3 attends prior KV via causal mask in a single FA pass):
  base_kv(C=33,025) = 10 × 2 (K+V) × 2 heads × 256 dim × 2 bytes × 33,025
                    = 0.02048 × 33,025 = 676.66 MB

Draft chain reads only the DRAFT'S OWN 1-layer FA KV (FROZEN_KV
shares context, but each draft step reads only the draft head's own
K/V tensors per layer):
  draft_kv = base_kv / num_FA_base_layers = 676.66 / 10 = 67.66 MB

Net per-round MTP KV ≈ (1 + k × layers_draft / layers_base) × base_kv
                    = (1 + 2 × 1/10) × 676.66
                    = 1.2 × 676.66 = 812.0 MB (only ~20% MTP overhead vs AR's 676.66)

--- Draft Phase ---

Draft step BW (per chained step):
  Draft weights (Q4_0, all loaded per step): 477 MB
  1-layer draft FA KV (C=33,025): 67.66 MB
  Total draft step BW: 544.66 MB

Draft chain BW (k=2): 2 × 544.66 = 1,089.32 MB

@ 135 GB/s: Draft chain time = 1,089.32 / 135 = 8.07 ms
@ 105 GB/s: Draft chain time = 1,089.32 / 105 = 10.37 ms

--- Verify Phase ---

Expert union (birthday problem) for M = B×(k+1) = 3 token rows:
  E_union(3) = 256 × (1 - (248/256)^3)
             = 256 × 0.09082 = 23.3 experts

Verify BW:
  Non-expert weights (attn proj + routers + shared experts + LM head + state(f32) + norms): 2,140.19 MB
  Active experts (23.3 union × per-expert 72.88 MB): 1,698.10 MB
  Base KV cache (read once, C=33,025): 676.66 MB
  Total verify BW: 4,514.95 MB

@ 135: Verify time = 4,514.95 / 135 = 33.44 ms
@ 105: Verify time = 4,514.95 / 105 = 43.00 ms

--- MTP Round ---

round_BW = draft_chain + verify = 1,089.32 + 4,514.95 = 5,604.27 MB

@ 135 GB/s (spec peak):
  round_ms = 5,604.27 / 135 = 41.51 ms
  Baseline equivalent time = 2.789 × 25.35 ms = 70.70 ms
  Speedup = 70.70 / 41.51 = 1.70×
  Effective TPS (100%) = 2.789 / (41.51 / 1000) = 67.2 tok/s

@ 105 GB/s (measured):
  round_ms = 5,604.27 / 105 = 53.37 ms
  Baseline equivalent time = 2.789 × 32.6 ms = 90.92 ms
  Speedup = 90.92 / 53.37 = 1.70× (BW-independent ✓)
  Effective TPS (100%) = 2.789 / (53.37 / 1000) = 52.3 tok/s

Thresholds (80% of 105 measured):
  Baseline: 30.7 × 0.80 = 24.5 tok/s
  MTP: 52.3 × 0.80 = 41.8 tok/s

--- Comparison vs legacy formula ---

The previous formulation charged draft_step = full_draft_GGUF + base_kv,
treating the draft as if it read all 10 base FA layers' KV per step.
That over-counted draft chain by k × 9/10 × base_kv = 1,217 MB at C=33,025
(~22% of round_BW), yielding the older anchor of 42.9 tok/s @105.

The corrected formula (52.85 tok/s @105) reflects:
  1. verify reads base KV once per round (causal-mask single pass), not (k+1)×
  2. draft step reads draft's 1-layer KV only, not full 10-layer base KV

Expected accepted tokens (constant alpha=0.928):
  E[accepted] = 1 + 0.928 + 0.928^2
              = 1 + 0.928 + 0.861
              = 2.789
```

### B.6 Expert Union Derivation

```
P(expert NOT selected in 1 token) = (256-8)/256 = 248/256 = 0.96875
P(expert NOT selected in N tokens) = 0.96875^N
E_union(N) = 256 x (1 - 0.96875^N)

N=1: 256 x 0.03125 = 8.0
N=2: 256 x 0.06055 = 15.5 -> 16
N=3: 256 x 0.09082 = 23.3 (used for MTP k=2 verify)
```

### B.7 Arithmetic Intensity Classification

```
Ridge point = 60 TFLOPs / 135 GB/s = 444 FLOP/byte

Decode AI:
  FLOPs per token ~ 2 x active_params ~ 2 x 3B = 6 GFLOPs
  Bytes per token = 3,239 MB
  AI_decode = 6e9 / 3.239e9 = 1.85 FLOP/byte
  AI_decode (1.85) << Ridge (444) -> MEMORY-BANDWIDTH BOUND

Prefill AI:
  FLOPs total = 334 TFLOPs
  Bytes total = 22,135 MB (model loaded once; skill-verified file size)
  AI_prefill = 334e12 / 22.135e9 = 15,090 FLOP/byte
  AI_prefill (15,837) >> Ridge (444) -> COMPUTE BOUND
```
