---
wl_id: WL-06
wl_name: Cache Hit Latency
last_reviewed: 2026-05-18
---

# WL-06: Cache Hit Latency

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Q4_K_M (UD, 22.135 GB / 20.614 GiB; skill-verified GGUF file size) |
| **Input / Output** | 512 / 32 tokens |
| **Turns** | 1 |
| **Concurrency** | single |
| **Cache State** | full cache hit (KV + GDN state pre-warmed) |
| **ctx_avg** | 512 + 16 = 528 |

### Performance Summary

| Phase | Metric | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|-------|--------|---:|---:|---:|---|
| **Prefill (cold, T=512)** | TTFT | **164 ms** | **211 ms** | **264 ms** | BW-bound at all anchors (AI=113 ≪ ridge; total causal 2.5 TF, compute path 41-119 ms ≪ BW 164-264 ms) |
| **Prefill (cache hit, single decode step)** | TTFT | 19.97 ms | 25.68 ms | 32.10 ms | Single decode step |
| **Decode (AR)** | TPS | 49.0 tok/s | 38.1 tok/s | 30.5 tok/s | Memory BW (AI~1) |
| **Decode + MTP (k=2)** | TPS | 77.6 tok/s | 60.3 tok/s | 48.3 tok/s | Memory BW |

> **Anchors (Panther Lake 3-tier)**: peak 135 GB/s × 60 TFLOPs FP16;
> measured 105 × **30 TFLOPs** (50% frequency drop, DVFS thermal cap);
> target 84 GB/s (= 80%×105) × 21 TFLOPs (= 70%×30). Prefill at T=512
> is BW-bound at all three anchors (compute path 41/83/119 ms ≪ BW path
> 164/211/264 ms). Decode is BW-bound (AI~1). MTP speedup (1.58×) is
> BW-independent. GDN state R+W is f32 (126 MB). Per skill §7.1 per-kernel max(BW, compute).

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-06 enabled features (MTP, radix full-cache-hit, sparse w=128) are folded in.
>
> **Unit policy** (Golden Rule, skill §0): capacity is **binary** — bytes
> divided by `1024³` and labelled "GB" (= GiB). The 28 GB UMA SKU is
> `28 × 1024³ = 30,064,771,072 B` physically.
>
> **Methodology**: pure roofline (no implementation overhead). Pool model:
> paged KV pool + GDN slot pool. Activation uses per-block-type pools
> (FA + GDN + MoE, no cross-type reuse, conservative upper bound,
> topk_concurrent=8). `activation_per_token = 194,048 B`. Source:
> `skills/llm-roofline-analyzer/skill.md` Step 4.
>
> **Knobs**: C=1, MTP_enabled=yes (FA_layers_eff=11), radix_enabled=**yes**
> (full cache hit) → cushion=3, num_slots=8. Sparse attention (w=128) caps
> the effective KV ctx; sparse-on/off both shown.
> input_tokens (512) == T_chunk (512), so chunked == full.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (kv_stride = 512):
- Paged KV (sparse off, ctx=544): `total_blocks = 1 × 9 × 3 + 8 = 35`; `total_slots = 2,240`;
  `shared_FA_backing = 2 × 11 × 2,240 × 512 × 2 = 50,462,720 B = 0.047 GB`
- Paged KV (sparse on, ctx=128):  `total_blocks = 1 × 2 × 3 + 8 = 14`; `total_slots = 896`;
  `shared_FA_backing = 2 × 11 × 896 × 512 × 2 = 20,185,088 B = 0.019 GB`
- GDN slot: `30 × 8 × 548,864 × 4 = 526,909,440 B = 0.491 GB`
- Activation (chunked == full, T=512): `100,345,856 B = 0.093 GB`

| Component | sparse OFF "GB" | sparse ON (w=128) "GB" |
|-----------|----------------:|-----------------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 |
| Paged KV pool | 0.047 | 0.019 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 |
| Activation | 0.093 | 0.093 |
| OS overhead | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **22.689** | **22.661** |
| **TARGET (act × 2)** | **22.782** | **22.755** |
| **Headroom (target vs 28 GB)** | **5.22** | **5.25** |

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| M5 MTP (k=2, alpha=0.928) | 1.586× decode speedup (38.94 → 61.75 tok/s @105 measured); target ≥48.5 tok/s; BW-independent ratio | Required |
| M2 Radix Prefix Attention | 8.83× TTFT reduction (236.49 → 25.68 ms @105); enables cache-hit fast path (single decode step) | Required |
| Sparse Attention (w=128) | 4.0× KV cache reduction (10.8 → 2.7 MB per session); enables reliable L1 cache fit; <0.5% TPS impact | Required |

### E2E Latency Budget (32 output tokens, cache hit)

| Configuration | TTFT | Decode (32 tok) | **E2E** | BW anchor |
|---------------|------|-----------------|---------|-----------|
| Baseline (cache hit) @ 135 | 19.97 ms | 639 ms | **659 ms** | 135 peak |
| + MTP (k=2) @ 135 | 19.97 ms | 411 ms | **431 ms** | 135 peak |
| Baseline (cache hit) @ 105 | 25.68 ms | 822 ms | **848 ms** | 105 measured |
| + MTP (k=2) @ 105 | 25.68 ms | 528 ms | **554 ms** | 105 measured |
| Target (80% @ 105, +MTP) | 32.10 ms | 660 ms | **692 ms** | Threshold |

---

## 1. Purpose and Classification

**Category**: Cache-driven (minimum latency path)

This workload measures the minimum latency achievable when KV cache and GDN state are already in memory (full cache hit). It tests TTFT and short burst generation latency, representing the best-case scenario for interactive response time. Critical for validating the cache-hit fast path where prefill is completely bypassed.

Key insight: With full cache hit, TTFT collapses to a single decode step (25.68 ms @105 measured), providing 8.83× speedup vs cold start (236.49 ms). This is the theoretical minimum response latency achievable on this hardware.

## 2. MTP Configuration

### 2.1 Draft Model Architecture

| Parameter | Value | Notes |
|-----------|-------|-------|
| Draft layers | 1 | Built-in MTP head (config: `mtp_num_hidden_layers=1`) |
| Draft layer type | GatedDeltaNet (linear attention) | Same architecture as base linear-attn layers |
| Draft quantization | **Q4_0** (0.5625 bytes/weight) | Aggressive quantization for minimal BW overhead |
| LM head | Own Q4_0 LM head (inside draft GGUF) | NOT shared with base Q6_K; part of 455 MB GGUF |
| KV cache sharing | FROZEN_KV (shared with base) | Draft reuses base model's 10-layer FA KV cache |
| Draft tokens (k) | 2 | Optimal N for 256-expert MoE (birthday problem limits higher N) |
| Acceptance model | Constant: alpha=0.928 (measured) | E[accepted]=2.789 tokens per cycle |

### 2.2 Draft Model Summary

The MTP draft head is a **separate 455 MB Q4_0 GGUF** file containing:
- 1 GatedDeltaNet layer (dense FFN, NO MoE routing)
- Own Q4_0 LM head (NOT shared with base model's Q6_K head)

| Component | Size (MB) | Notes |
|-----------|-----------|-------|
| Draft GGUF (fully loaded per token) | 455.0 | 1 GDN layer + own Q4_0 LM head (dense, all weights active) |
| KV cache (shared via FROZEN_KV, C=528) | 10.8 | 0.02048 MB/tok × 528, reuses base FA KV |
| **Total per draft token** | **465.8** | — |

Note: The draft GGUF is fully dense (no MoE routing), so ALL 455 MB is read per token.
KV in decimal MB (SI units). Q4_0 = 18 bytes per 32 elements = 0.5625 bytes/weight.

### 2.3 MTP Cycle Timing

```
@ 135 GB/s (spec peak):
  Draft chain (k=2):       2 × (477 + base_kv/10) / 135 = ~7.08 ms
  Verify (M=3 tokens):     verify_BW / 135 GB/s    = ~28.05 ms
    (E_union(3) = 23.3 experts/layer; verify reads base KV once)
  Total MTP round:          ~35.13 ms
  E[accepted]:              2.789 tokens
  Effective TPS:            2.789 / 0.03513 = 79.40 tok/s

@ 105 GB/s (measured):
  Draft chain (k=2):       2 × (477 + base_kv/10) / 105 = ~9.10 ms
  Verify (M=3 tokens):     verify_BW / 105 GB/s    = ~36.06 ms
  Total MTP round:          45.16 ms (round_BW = 4,742.28 MB)
  Effective TPS:            2.789 / 0.04516 = 61.75 tok/s

MTP speedup = AR / MTP_per_token:
  @ 135: (19.97 ms × 2.789) / 35.13 ms = 1.586×
  @ 105: (25.68 ms × 2.789) / 45.16 ms = 1.586×  (BW-independent ✓)

(Corrected per skill §6.3.1: draft chain reads 1-layer draft KV
≈ base_kv/10, not full base KV. Legacy formula gave 4,831.91 MB /
61.75 tok/s — off by ~2% at this short C=528 cache-hit context;
the bug is much larger at long context.)
```

### 2.4 MTP Viability at 32 Output Tokens

| Metric | Baseline @135 | Baseline @105 | MTP @135 | MTP @105 | Notes |
|--------|---------------|---------------|----------|----------|-------|
| Per-token time | 19.97 ms | 25.68 ms | 12.83 ms | 16.50 ms | MTP amortizes |
| 32-token decode | 639 ms | 822 ms | 411 ms | 528 ms | ~11.5 MTP cycles |
| E2E (cache hit) | 659 ms | 848 ms | 431 ms | 554 ms | TTFT + decode |
| **Verdict** | — | — | **Beneficial** | **Beneficial** | 1.53× E2E speedup at both anchors |

MTP IS beneficial even for 32 output tokens because:
- ~11.5 full MTP cycles produce ~32 accepted tokens (2.789/cycle)
- Each cycle (35.78 ms @135) produces 2.789 tokens vs baseline (2.789 × 19.97 = 55.7 ms)
- Net savings: 19.97 ms per 2.789 tokens = 1.586× per-token speedup

### 2.5 Why k=2 is Optimal

| k | E_union(k+1) | Round BW (MB) | Cycle @135 (ms) | TPS @135 | Cycle @105 (ms) | TPS @105 | Speedup |
|---|--------------|----------------|-----------------|----------|-----------------|----------|---------|
| 1 | 15.7 | 3,772 | 27.94 | 69.0 | 35.92 | 53.7 | 1.38× |
| **2** | **23.3** | **4,832** | **35.79** | **77.92** | **46.02** | **60.61** | **1.586×** |
| 3 | 30.7 | 5,890 | 43.63 | 82.3 | 56.10 | 64.0 | 1.644× (theor.) |
| 4 | 37.6 | 6,948 | 51.47 | 85.4 | 66.17 | 66.5 | 1.71× (theor.) |

> k=2 is chosen as practical optimum: k=3/4 yield diminishing TPS gains (+4-8%) at 105 measured while demanding increasingly complex verification logic and higher expert memory bandwidth.

## 3. Radix Attention Configuration

### 3.1 Prefix Cache Architecture

| Parameter | Value | Notes |
|-----------|-------|-------|
| Mechanism | Radix tree prefix matching | Hash-based KV lookup for exact prefix match |
| Cache scope | Full input (512 tokens) | Entire prompt KV cached for instant reuse |
| Cache location | GPU memory (UMA) | Persistent KV entries in L1 working set |
| KV per token | 0.02048 MB | 10 FA layers × 2 × 2 heads × 256 dim × 2B = 20,480 B/tok |
| Total cached KV | 10.8 MB | 0.02048 × 528 tokens (with sparse: 2.7 MB) |
| GDN state cached | 63 MB | Recurrent state for 30 linear-attention layers (30×2.1 MB) |
| Total cache footprint | 73.8 MB | KV + GDN state (with sparse: 65.7 MB) |
| Eviction policy | LRU with pinned entries | Frequently-accessed prompts never evicted |
| Hit condition | Byte-exact prefix match | Token sequence hash in radix tree |

### 3.2 How Radix Enables Cache-Hit Fast Path

```
Cold path (no cache) @105 measured:
  1. Tokenize input (512 tokens)
  2. Full forward pass through all 40 layers (BW-bound: 210.81 ms)
  3. Generate first output token (25.68 ms)
  Total TTFT: 236.49 ms

Cache-hit path (Radix match) @105 measured:
  1. Tokenize input (512 tokens)
  2. Radix tree lookup -> EXACT MATCH found
  3. Load cached KV (10.8 MB) + GDN state (63 MB) from memory
     Load time: 73.8 MB / 105 GB/s = 0.7 ms (negligible)
  4. Skip prefill entirely
  5. Generate first output token (25.68 ms)
  Total TTFT: 25.68 ms (one decode step)

Speedup: 236.49 / 25.68 = 8.83× (BW-independent ratio)
```

### 3.3 Cache Hit Requirements

For 100% cache hit (this workload's requirement):
1. Prompt must be previously seen and cached
2. Token sequence must match exactly (no partial matches for this WL)
3. KV + GDN state must remain in memory (not evicted)
4. Total cache entry: 73.8 MB per session (trivial vs 5.83 GB headroom)

## 4. Sparse Attention Configuration

### 4.1 Architecture

| Parameter | Value | Notes |
|-----------|-------|-------|
| Applies to | 10 Full Attention (GQA) layers | Layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 |
| Window size | 128 tokens | Local sliding window attention |
| Global tokens | 4 (first + last tokens) | Always attended regardless of position |
| Pattern | Sliding window + global | Each token attends to [global] + [local window] |
| Linear attention layers | Unaffected (30 layers) | Already O(1) per step via GDN recurrence |

### 4.2 KV Cache Reduction

```
Full attention KV (10 FA layers, C=528):
  KV per step = 10 × 2 × 2_heads × 256_dim × 2B × 528 = 10.8 MB

Sparse attention KV (window=128 + 4 global):
  KV per step = 10 × 2 × 2_heads × 256_dim × 2B × 132 = 2.7 MB

Reduction: 10.8 / 2.7 = 4.0× smaller KV read per decode step
BW savings per step: 10.8 - 2.7 = 8.1 MB
```

### 4.3 Performance Impact at C=528

| Metric | Full Attention | Sparse (w=128) | Delta |
|--------|---------------|----------------|-------|
| KV BW per step | 10.8 MB | 2.7 MB | -8.1 MB |
| Total decode BW | 2,696.17 MB | 2,688.06 MB | -0.3% |
| TPS @105 (100%) | 38.94 tok/s | 39.06 tok/s | +0.3% |
| Cache footprint (KV) | 10.8 MB | 2.7 MB | **-75%** |
| Total cache entry | 73.8 MB | 65.7 MB | -11% |

**Key insight**: At C=528, sparse attention provides negligible TPS improvement (0.2%) because KV is only 0.4% of total decode BW. The primary benefit is **architectural**: reducing cache footprint by 4× makes L1 cache fit more reliable, especially when caching multiple sessions.

### 4.4 Scaling Benefit

| Context Length | Full KV (MB) | Sparse KV (MB) | Savings |
|----------------|-------------|----------------|---------|
| 528 (this WL) | 10.8 | 2.7 | 4.0× |
| 2,048 | 41.9 | 2.7 | 15.5× |
| 8,192 | 167.7 | 2.7 | 62× |
| 32,768 | 671.1 | 2.7 | 248× |

Sparse attention's value grows with context. For multi-session cache scenarios, it enables caching 4× more sessions in the same memory.

## 5. Expected Metrics and Thresholds

```yaml
thresholds:
  # Decode phase (based on 105 GB/s measured BW)
  decode_tok_s_min: 30.5          # 80% of 38.1 (105 measured, f32 GDN state)
  decode_tok_s_stretch: 38.1     # 100% of 105 measured
  decode_tok_s_mtp_min: 48.3      # 80% of 60.3 (MTP @ 105)
  decode_tok_s_mtp_stretch: 60.3 # 100% MTP @ 105
  mtp_speedup_min: 1.55          # BW-independent ratio
  # Prefill phase (TTFT) — BW-bound at 512 tokens
  ttft_ms_cold_max: 295.6         # 80% target @ 105 (236.49 ms / 0.80 = 295.6 ms)
  ttft_ms_cold_roofline_105: 236.49  # 100% @ 105 measured
  ttft_ms_cold_roofline_135: 183.93  # 100% @ 135 peak
  ttft_ms_cache_hit_max: 32.10    # 80% target @ 105 (25.68 ms / 0.80)
  ttft_ms_cache_hit_roofline: 25.68  # 100% @ 105 (single decode step)
  # E2E latency (32 tokens, cache hit, @ 105 measured)
  e2e_latency_ms_baseline_max: 1060   # 80% target (848 / 0.80)
  e2e_latency_ms_mtp_max: 692    # 80% target with MTP (554 / 0.80)
  # Memory (roofline targets, activation × 2 policy; chunked == full at T=512)
  memory_gb_max: 22.78             # binary GiB; +MTP+radix production target (act × 2)
  memory_gb_floor: 22.69           # binary GiB; roofline floor (act × 1), production
  memory_gb_sparse_on: 22.75       # binary GiB; sparse-on target (act × 2; saves ~30 MB KV)
  # Cache
  cache_hit_rate_min: 1.0         # 100% hit required for this WL
  cache_speedup_min: 7.0          # TTFT speedup vs cold (target: 8.83x)
```

## 6. How to Run

```bash
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-tokens 32 \
  --cache-mode l1-hit \
  --sparse-window 128 \
  --input-file tests/inputs/wl-08-cache-hit-latency.jsonl
```

## 7. Performance Targets

| Phase | Metric | 100% @ 135 | 100% @ 105 | Target (80% @ 105) | Notes |
|-------|--------|------------|------------|---------------------|-------|
| Prefill (cold) | TTFT | 183.93 ms | 236.49 ms | ≤ 295.6 ms | BW-bound, 512 tokens |
| Prefill (cache hit) | TTFT | 19.97 ms | 25.68 ms | ≤ 32.10 ms | Single decode step |
| Decode (baseline) | TPS | 50.06 tok/s | 38.94 tok/s | ≥ 31.2 tok/s | Q4_K_M, ctx_avg=528 |
| Decode (MTP k=2) | TPS | 79.40 tok/s | 61.75 tok/s | ≥ 49.4 tok/s | 1.586× speedup |
| E2E (cache hit, 32 tok) | Latency | 659 ms | 848 ms | ≤ 1060 ms | TTFT + 32 steps |
| E2E (cache hit + MTP) | Latency | 431 ms | 554 ms | ≤ 692 ms | TTFT + ~12 cycles |
| Cache | Hit rate | — | — | = 100% | Required for this WL |
| Cache | TTFT speedup | 8.83× | 8.83× | ≥ 7.0× | vs cold (BW-independent ratio) |

> Memory targets are not re-tabulated here. See §Memory Footprint at the top of
> this doc for the single-table chunked target on the 28 GiB SKU.

> **BW anchors**: Both prefill and decode are BW-bound in this WL (AI=113 for prefill, AI~1 for decode).
> Unlike WL-04/05, the cold TTFT IS affected by BW anchor. MTP speedup ratio (1.586×) is BW-independent.

### Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-08"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-08.jsonl
  - name: cache_hit
    regex: "cache_hit.*hit_rate=([\\d\\.]+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-08.jsonl
  - name: ttft_measurement
    regex: "ttft_ms=(\\d+).*cache_state=(hit|cold)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-08.jsonl
  - name: memory_peak
    regex: "peak_memory_gb=[\\d\\.]+"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-08.jsonl
```

## 8. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-18T00:00:00Z
    run_artifact: null
```

## 9. Ownership and Canonicity

- This is the canonical workload doc for WL-08.
- Supersedes: `none`

## 10. Related Workloads

- Extends: WL-01 (baseline single turn, cold cache)
- Complement: WL-03 (RAG with warm prefix, longer context)
- Depends on: M2 Radix, M5 MTP, Sparse Attention implementations

## 11. Correctness Contract

```yaml
correctness_claims:
  - id: cache-hit-ttft
    type: latency_invariant
    claim: "TTFT with cache hit MUST be below 32.10 ms (80% of 25.68 ms @105 measured)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-08.rs
    expected_markers:
      - ttft_measurement
      - cache_hit
    failure_mode: "Cache system failing to skip prefill or decode regression"
    owner_lens: performance
  - id: cache-hit-speedup
    type: performance_invariant
    claim: "Cache hit TTFT MUST be at least 7× faster than cold TTFT"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-08.rs
    expected_markers:
      - ttft_measurement
    failure_mode: "Insufficient cache benefit or prefill not skipped"
    owner_lens: performance
  - id: mtp-throughput
    type: throughput_invariant
    claim: "MTP decode throughput MUST exceed 48.5 tok/s (80% of 60.61 @105 measured)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-08.rs
    expected_markers:
      - decode_complete
    failure_mode: "MTP speedup regression"
    owner_lens: performance
  - id: e2e-latency
    type: latency_invariant
    claim: "E2E latency (cache hit + MTP, 32 tokens) MUST be below 690 ms (80% of 552 ms @105)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-08.rs
    expected_markers:
      - decode_complete
      - cache_hit
    failure_mode: "End-to-end latency regression"
    owner_lens: performance
```

## 12. Test Cases

### TC-Release: Cache-Hit TTFT Boost (Release Headline)

**Purpose**: Single-config release-headline test demonstrating TTFT collapse from cold-start to cache-hit fast path. Subset of TC-01; reported alongside release notes.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- Input: 512 tokens (ctx_avg = 528)
- Modes compared: cold (cache flushed) + cache-hit (radix warm)
- Concurrency: single
- Quant: Q4_K_M (UD)

**Pass criteria** (2-row paired comparison; 80% target = release headline):

| Cache state | 100% @105 (ms) | 80% target (ms) | Memory chunked target (GiB) |
|---|---:|---:|---:|
| Cold (full prefill) | 236.49 | **295.6** | 22.782 |
| Cache hit (single decode step) | 25.68 | **32.10** | 22.782 |

**Reported metric**: TTFT cache-hit boost = TTFT_cold / TTFT_hit = **9.21×** at both 100% roofline and 80% target (BW-independent ratio; 295.6 / 32.10 = 236.49 / 25.68 = 183.93 / 19.97 ≈ 9.21).

---

### 13.1 Test Coverage Spectrum

This section organizes WL-08 test coverage across the full spectrum of
validation concerns for cache-hit latency. Each test maps to a specific
roofline regime and correctness axis.

**Coverage dimensions**:

| Dimension | Description | Test Cases |
|-----------|-------------|------------|
| **Latency** | TTFT and E2E against roofline-derived thresholds | TC-01, TC-02, TC-04 |
| **Throughput** | Decode TPS against BW-bound roofline ceiling | TC-03, TC-05 |
| **Correctness** | Bitwise output equivalence under cache hit | TC-07 |
| **State machine** | Cache lifecycle transitions (hit/miss/evict/re-warm) | TC-06 |
| **Robustness** | Graceful degradation under memory pressure | TC-08 |
| **Orthogonality** | Feature isolation and interaction validation | TC-09 |

**Roofline regime summary for WL-08**:

```
All phases are BW-bound (AI << ridge=444):
  - Prefill @512 tokens: AI = 113 FLOP/byte (BW-bound)
  - Decode:              AI ~ 1.0 FLOP/byte (deep BW-bound)
  - MTP verify (3 tok):  AI ~ 1.4 FLOP/byte (BW-bound)

Threshold derivation:
  Roofline ceiling (@105 measured) → 80% derating = Pass threshold
  Any measurement below 80% of roofline ceiling = FAIL
```

---

### 13.2 TC-01: Cache Hit TTFT (Prefill Skip Validation)

**Purpose**: Validate that a full cache hit collapses TTFT to a single
decode step by completely skipping the prefill phase.

**Roofline basis**: With cache hit, TTFT = one decode step = 2,696.17 MB / BW.
At 105 GB/s measured: 25.68 ms. The 80% derating yields ≤ 32.10 ms threshold.
The 8.83× speedup over cold is BW-independent (ratio of model_BW to decode_BW).

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Cache state | cold (warmup), cache-hit (measured) | - | Must see both paths |
| Input length | 256, 512 | tokens | Verify cache-hit is context-independent |
| Warmup rounds | 1, 2 | rounds | Ensure single warmup suffices |
| Repetitions | 5 | runs per config | Statistical confidence |

**Pass/Fail criteria** (per Cache × Input row; Cartesian; binary GiB):

| Cache       | Input | TTFT@105 (ms) | Target 80% (ms) | TTFT@135 (ms) | Memory chunked target (GiB) |
|---|---|---|---|---|---|
| cold      | 256 | 236.44 | 295.6 | 183.89 | 22.782 |
| cold      | 512 | 236.49 | 283.2 | 183.93 | 22.782 |
| cache-hit | 256 |  25.63 |  32.04|  19.93 | 22.782 |
| cache-hit | 512 |  25.68 |  32.10|  19.97 | 22.782 |

- Cache-hit speedup cold→hit @105: ≥ 7.0× (theoretical 8.83×)
- TTFT variance (σ): < 3 ms (stability gate)
- Cache hit marker: `hit_rate=1.0` (§7 marker contract)

**Coverage axis**: Latency invariant — validates the fundamental
cache-hit contract: when KV + GDN state are pre-warmed, prefill is
entirely bypassed and TTFT equals one decode step.

---

### 13.3 TC-02: Cold Start TTFT (BW-Bound Baseline)

**Purpose**: Establish the cold-start TTFT baseline to validate the
speedup claimed by TC-01, and confirm BW-bound behavior at 512 tokens.

**Roofline basis**: At 512 tokens, AI = 2.513 TFLOPs / 21.6 GB = 116 FLOP/byte.
Since AI (116) << ridge (444), prefill is BW-bound. TTFT scales with model_size/BW,
NOT with token count (within the BW-bound regime). The < 10% variation across
256–768 tokens confirms BW-bound behavior.

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Cache state | cold (cache flushed) | - | Isolate prefill cost |
| Input length | 256, 512, 768 | tokens | Confirm BW-bound (flat TTFT) |
| Radix cache | disabled | flag | No cache interference |
| Repetitions | 5 | runs per config | Statistical confidence |

**Pass/Fail criteria** (per Input row; Cartesian; binary GiB):

| Input | first_decode (ms) | TTFT@105 (ms) | Target 80% (ms) | Memory chunked target (GiB) |
|---|---|---|---|---|
| 256 | 25.63 | 236.44 | 295.6 | 22.782 |
| 512 | 25.68 | 236.49 | 283.2 | 22.782 |
| 768 | 25.74 | 236.55 | 295.7 | 22.782 |

- BW-bound confirmation: Δ ≤ 0.5% across 256/512/768 (TTFT ≈ model_load constant)
- AI < ridge at all ctx (must stay BW-bound)

**Coverage axis**: Roofline model validation — confirms that at
512-token context the prefill is deep in BW-bound regime (AI=113),
establishing the cold baseline that makes the 8.83× cache-hit
speedup meaningful.

---

### 13.4 TC-03: MTP Decode Speedup at Short Output

**Purpose**: Verify MTP k=2 provides meaningful throughput benefit even
for the short 32-token burst generation that characterizes this workload.

**Roofline basis**: Decode is deep BW-bound (AI~1). MTP speedup =
baseline_BW / (draft_BW×k + verify_BW) × E[accepted]. At 105 GB/s:
cycle = (2×465.8 + 3,687) / 105,000 = 43.98 ms producing 2.789 tokens.
Effective TPS = 60.61; 80% derating = 48.5 tok/s. Speedup ratio (1.586×)
is BW-independent because all terms scale linearly with 1/BW.

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| MTP state | disabled, enabled (k=2) | - | Measure speedup |
| Output tokens | 16, 32, 64 | tokens | Amortization at different lengths |
| Cache state | cache-hit | - | Isolate decode phase |
| Draft quant | Q4_0 (0.5625 B/w) | - | Spec'd draft quantization |
| Repetitions | 5 | runs per config | Statistical confidence |

**Pass/Fail criteria** (per MTP × Output row; Cartesian; binary GiB):

| MTP  | Output | ctx_avg | TPS@105 | Target 80% (tok/s) | Speedup | Memory chunked target (GiB) |
|---|---|---|---|---|---|---|
| off  | 16 | 520 | 38.94 | 31.2 | 1.000× | 22.782 |
| off  | 32 | 528 | 38.94 | 31.2 | 1.000× | 22.782 |
| off  | 64 | 544 | 38.93 | 31.1 | 1.000× | 22.782 |
| k=2  | 16 | 520 | 60.62 | 48.5 | 1.586× | 22.782 |
| k=2  | 32 | 528 | 60.61 | 48.5 | 1.586× | 22.782 |
| k=2  | 64 | 544 | 60.60 | 48.5 | 1.586× | 22.782 |

- Acceptance rate α: ≥ 0.90 (measured 0.928)
- MTP cycle time: ≤ 51 ms (43.98 ms @105 + 15% margin)
- Expert union @verify: ≤ 25 experts (E_union(3) = 23.3)

**Coverage axis**: Speculative correctness at short bursts — confirms
that MTP amortization works even with few output tokens, and that the
cycle overhead doesn't dominate at low token counts.

---

### 13.5 TC-04: E2E Latency Budget (All Features Combined)

**Purpose**: Measure complete end-to-end response time with cache hit +
MTP + sparse attention, validating the latency budget from §Summary.

**Roofline basis**: E2E = TTFT (1 decode step) + N_cycles × cycle_time.
At 105 GB/s with MTP: 25.68 ms + 11.5 × 46.02 ms = 554 ms. Derating 80%:
554 / 0.80 = 692 ms. The linear relationship E2E ∝ N_output confirms
pure BW-bound behavior (no compute saturation at any point).

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Output tokens | 16, 32, 64 | tokens | Verify E2E linearity with N |
| Cache state | cache-hit | - | Minimum-latency path |
| MTP | enabled (k=2) | - | Full feature set |
| Sparse attention | enabled (w=128) | - | Full feature set |
| Configuration | baseline, +MTP, +sparse, all combined | - | Decomposition validation |
| Repetitions | 5 | runs per config | Statistical confidence |

**Pass/Fail criteria** (per Output × Config row; Cartesian; binary GiB):

| Output | Config    | TPOT (ms) | Decode (ms) | TTFT (ms) | E2E (ms) | Target 80% (ms) | Memory chunked target (GiB) |
|---|---|---|---|---|---|---|---|
| 16 | baseline | 25.7 |  411 | 25.7 |  437 |  546 | 22.782 |
| 16 | +MTP     | 16.5 |  264 | 25.7 |  290 |  362 | 22.782 |
| 16 | +sparse  | 25.6 |  410 | 25.7 |  436 |  545 | 22.755 |
| 16 | all      | 16.5 |  264 | 25.7 |  290 |  362 | 22.755 |
| 32 | baseline | 25.7 |  822 | 25.7 |  848 | 1060 | 22.782 |
| 32 | +MTP     | 16.5 |  528 | 25.7 |  554 |  692 | 22.782 |
| 32 | +sparse  | 25.6 |  819 | 25.7 |  845 | 1056 | 22.755 |
| 32 | all      | 16.5 |  528 | 25.7 |  554 |  692 | 22.755 |
| 64 | baseline | 25.7 | 1645 | 25.7 | 1671 | 2089 | 22.782 |
| 64 | +MTP     | 16.5 | 1057 | 25.7 | 1083 | 1354 | 22.782 |
| 64 | +sparse  | 25.6 | 1638 | 25.7 | 1664 | 2080 | 22.755 |
| 64 | all      | 16.5 | 1057 | 25.7 | 1083 | 1354 | 22.755 |

- E2E linearity (R²): > 0.99 (BW-bound → E2E = a×N + b linear)
- Per-token variance (CV): < 5% (stable BW delivery, low jitter)

**Coverage axis**: End-to-end budget — validates that the theoretical
latency decomposition (TTFT + N_cycles × cycle_time) holds empirically,
and that feature interactions don't introduce unexpected overhead.

---

### 13.6 TC-05: Sparse Attention KV Reduction

**Purpose**: Validate that sparse attention (w=128) reduces KV cache
footprint by 4× while maintaining decode quality and throughput.

**Roofline basis**: KV BW per step = 10 layers × 2 × 2 heads × 256 dim × 2B × C_eff.
Full: C_eff = 528 → 10.8 MB. Sparse (w=128, g=4): C_eff = 132 → 2.7 MB.
At C=528 this is only 0.4% of total decode BW (2,696.17 MB), so TPS delta
is negligible (0.2%). The value is architectural: 4× more sessions cacheable.

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Attention mode | full, sparse (w=128) | - | Measure KV reduction |
| Context length | 512 | tokens | WL-08 nominal context |
| Cached sessions | 1, 4, 8, 16 | count | Scalability under multi-session |
| Output tokens | 32 | tokens | Standard burst length |
| Repetitions | 5 | runs per config | Statistical confidence |

**Pass/Fail criteria** (per Mode × Sessions row; Cartesian; binary GiB):

| Mode         | Sessions cached | Per-sess KV (MB) | GDN/sess (MB) | Memory target (GiB)        | Notes |
|---|---|---|---|---|---|
| full         | 1  | 10.5 | 63 | 22.782                       | default config |
| full         | 4  | 10.5 | 63 | 22.782                       | within num_slots=8 |
| full         | 8  | 10.5 | 63 | 22.782                       | at num_slots capacity |
| full         | 16 | 10.5 | 63 | requires num_slots ≥ 16      | over default config |
| sparse w=128 | 1  | 2.7  | 63 | 22.755                       | KV ctx capped 128 |
| sparse w=128 | 4  | 2.7  | 63 | 22.755                       | within num_slots=8 |
| sparse w=128 | 8  | 2.7  | 63 | 22.755                       | at capacity |
| sparse w=128 | 16 | 2.7  | 63 | requires num_slots ≥ 16      | over default config |

- KV reduction ratio: ≥ 3.8× (theoretical 4.0×, 5% tolerance)
- TPS delta (sparse vs full): < 0.5% (expected 0.2–0.3% at C=528)
- Output quality: bitwise match at temp=0

**Coverage axis**: Architectural benefit — validates that sparse attention's
primary value at short context is cache density (more sessions cached),
not per-token BW savings (which is only 0.3% at C=528).

---

### 13.7 TC-06: Cache Eviction and Re-Warm Behavior

**Purpose**: Validate cache lifecycle: populate → hit → evict → cold →
re-warm, ensuring the system correctly transitions between states.

**Roofline basis**: Each lifecycle phase has a distinct roofline expectation:
warmup/cold/re-cold = full prefill BW (≤ 288 ms); hit/re-warm = single decode
step (≤ 30.6 ms). Eviction doesn't change BW characteristics — it only
triggers a path switch from hit to cold.

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Phases | warmup → hit → evict → cold → re-warm | lifecycle | Full state machine |
| Cache capacity | 4 sessions | entries | Bounded capacity for eviction |
| Eviction trigger | 5th distinct session inserted | - | LRU policy exercise |
| Input length | 512 | tokens | WL-08 nominal |
| Repetitions | 3 | runs per lifecycle | Reproducibility |

**Pass/Fail criteria** (per Phase row; binary GiB):

| Phase                 | Cache state | TTFT (ms) | Target 80% (ms) | Notes |
|---|---|---|---|---|
| 1 (warmup)            | cold | 236.49 | 283.2 | Initial population |
| 2 (hit)               | warm |  25.68 |  32.10 | Cache hit (8.83×) |
| 3 (evict)             | —    | N/A    | —     | Eviction event (LRU) |
| 4 (cold post-evict)   | cold | 236.49 | 283.2 | Identical to cold start |
| 5 (re-warm hit)       | warm |  25.68 |  32.10 | Cache restored |

- LRU order: MRU survives eviction (policy correctness)
- Peak memory across all phases: ≤ 22.782 GiB (chunked target act×2)

**Coverage axis**: State machine correctness — validates the full cache
lifecycle, ensuring that eviction, re-population, and hit detection all
function correctly and that the system degrades gracefully (cold, not error).

---

### 13.8 TC-07: GDN State Consistency Under Cache Hit

**Purpose**: Verify that the cached GDN (linear attention) recurrent
state produces correct output — state must be bitwise consistent with
a fresh computation.

**Roofline basis**: Not a throughput test — correctness gate. The GDN state
(63 MB across 30 layers) is the recurrent memory that replaces KV for linear
attention layers. If cached state diverges from fresh compute, the model
produces incorrect tokens regardless of BW performance. This test gates all
other performance tests (if correctness fails, latency numbers are meaningless).

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Path | fresh (cold compute), cached (state restored) | - | Compare outputs |
| Input length | 512 | tokens | WL-08 nominal |
| Output tokens | 32 | tokens | Standard burst |
| Comparison | token-by-token output match | - | Bitwise correctness |
| Sampling modes | greedy (temp=0), sampled (temp=0.7) | - | Both deterministic and stochastic |
| Repetitions | 5 | runs per path | Detect intermittent drift |

**Pass/Fail criteria** (per Sampling row; paired fresh-vs-cached; binary GiB):

| Sampling          | Path 1 | Path 2 | Gate                                           | Memory chunked target (GiB) |
|---|---|---|---|---|
| greedy temp=0     | fresh  | cached | Token-by-token bit-identical                   | 22.782 |
| sampled temp=0.7  | fresh  | cached | KL divergence < 0.01, no state drift           | 22.782 |

- GDN state checksum: match fresh compute (30 layers × state_hash identical)
- State drift (5 repeats): zero drift
- State size: 63 MB constant (30 × 2.1 MB; no dynamic growth)

**Coverage axis**: Correctness invariant — the cache-hit fast path must
produce bitwise-identical results to a fresh computation. Any divergence
indicates state corruption during cache storage/retrieval or GDN recurrence
bugs.

---

### 13.9 TC-08: Cache Hit Under Concurrent Pressure (Negative)

**Purpose**: Stress-test cache hit latency when the system is under
memory pressure from other allocations, ensuring the fast path doesn't
degrade silently.

**Roofline basis**: Under UMA, memory pressure can reduce effective BW due to
contention. At 50% headroom consumed (2.9 GB), BW degradation should be minimal
(< 5%) because working set (2,696 MB/step) still fits. At 80% (4.7 GB consumed,
1.1 GB remaining), BW contention may reduce effective bandwidth to ~85 GB/s,
yielding TTFT ≈ 30 ms. The 38 ms threshold allows 25% degradation (absolute
worst case before OOM).

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Background memory pressure | 0%, 50%, 80% of headroom | - | Graduated stress |
| Cached sessions | 1 (pinned) | entry | Isolate pressure effect |
| Cache state | cache-hit | - | Test fast path under stress |
| Output tokens | 32 | tokens | Standard burst |
| Repetitions | 5 | runs per pressure level | Statistical confidence |

**Pass/Fail criteria** (per Pressure row; binary GiB):

| Pressure | Effective BW (GB/s) | TTFT (ms) | Target 80% (ms) | Memory (GiB) |
|---|---|---|---|---|
| 0%   | 105.0 |  25.68 |  32.10 | 22.782 |
| 50%  |  52.5 |  51.36 |  64.20 | 22.782 |
| 80%  |  21.0 | 128.40 | 160.50 | 22.782 |

- Cache hit detection: hit accurately reported (marker reflects true state)
- Eviction fallback: explicit cold (degrade, don't corrupt)

**Coverage axis**: Graceful degradation — validates that cache-hit latency
is robust under realistic memory contention, and that the system either
maintains the fast path or explicitly degrades to cold (never produces
corrupt output).

---

### 13.10 TC-09: Feature Isolation (Ablation Matrix)

**Purpose**: Validate that each feature (cache hit, MTP, sparse attention)
provides its claimed benefit independently and that combinations are
additive without negative interactions.

**Roofline basis**: Each feature operates on an independent BW dimension:
- Cache hit: eliminates prefill BW (21.6 GB → 0), affecting only TTFT
- MTP: amortizes decode BW via speculative batching (2,696 → 4,832 MB/2.789 tok)
- Sparse: reduces KV BW (10.8 → 2.7 MB), negligible at C=528 (0.3% of total)

Because these features target non-overlapping BW components, they should be
orthogonal (no negative interactions). Combined benefit = product of individual ratios.

**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Cache | cold, hit | - | 2 states |
| MTP | disabled, enabled (k=2) | - | 2 states |
| Sparse attn | disabled, enabled (w=128) | - | 2 states |
| Output tokens | 32 | tokens | Fixed for comparability |
| Repetitions | 5 | runs per configuration | Statistical confidence |

Full matrix (8 configurations; Cartesian Cache × MTP × Sparse; binary GiB):

| # | Cache | MTP | Sparse | TTFT (ms) | TPS@105 (tok/s) | E2E @32 tok (ms) | Memory chunked target (GiB)        |
|---|---|---|---|---|---|---|---|
| 1 | cold | off | off | 236.49 | 38.94 | 1048 | 21.913 (baseline, cushion=1) |
| 2 | cold | on  | off | 236.49 | 60.61 |  754 | 22.363 (+MTP) |
| 3 | cold | off | on  | 236.49 | 38.94 | 1048 | 21.885 |
| 4 | cold | on  | on  | 236.49 | 60.61 |  754 | 22.335 |
| 5 | hit  | off | off |  25.68 | 38.94 |  847 | 22.447 (+radix) |
| 6 | hit  | on  | off |  25.68 | 60.61 |  553 | 22.885 (production) |
| 7 | hit  | off | on  |  25.68 | 38.94 |  847 | 22.419 |
| 8 | hit  | on  | on  |  25.68 | 60.61 |  553 | 22.755 (production+sparse) |

**Pass/Fail criteria** (roofline-derived):

| Criterion | Threshold | Roofline Derivation | Pass | Fail |
|-----------|-----------|---------------------|------|------|
| Cache-hit TTFT reduction | ≥ 7.0× (rows 5-8 vs 1-4) | 8.83× theoretical; 7.0× = 79% floor | Ratio ≥ 7.0 | Ratio < 7.0 |
| MTP TPS improvement | ≥ 1.47× (MTP-on vs off) | 1.55× theoretical; 1.47× = 95% floor | Ratio ≥ 1.47 | Ratio < 1.47 |
| Sparse TPS degradation | < 0.5% | 8 MB / 2,696 MB = 0.3%; 0.5% = margin | Δ < 0.5% | Δ ≥ 0.5% |
| Feature orthogonality | Combined ≥ product of individual | BW-independent features multiply | Combined ≥ max(parts) | Interference detected |
| Peak memory (all on, chunked target act×2) | <= 22.78 GiB | Roofline target | Measured <= 22.78 | Measured > 22.78 |
| Baseline TPS (row 1) | ≥ 31.2 tok/s | 38.94 × 0.80 = 31.2 (80% of roofline @105) | TPS ≥ 31.2 | TPS < 31.2 |

**Coverage axis**: Feature orthogonality — confirms the claim from
§Summary that cache hit affects TTFT, MTP affects decode TPS, and sparse
affects KV footprint, with no cross-feature interference.

---

### 13.11 Test Coverage Matrix

| Test Case | Feature Tested | Correctness Axis | Phase | Roofline Regime | Threshold Source | Severity |
|-----------|---------------|-----------------|-------|-----------------|-----------------|----------|
| TC-01 | Cache hit TTFT | Latency invariant | Prefill (skip) | BW-bound (decode only: AI~1) | §5 `ttft_ms_cache_hit_max`, B.4 | **P0** — gates workload identity |
| TC-02 | Cold TTFT baseline | Roofline model validation | Prefill (full) | BW-bound (AI=113 << 444) | §5 `ttft_ms_cold_max`, B.3.7–B.3.8 | **P0** — establishes speedup baseline |
| TC-03 | MTP k=2 at short burst | Speculative correctness | Decode (MTP) | BW-bound (AI~1.4) | §5 `decode_tok_s_mtp_min`, B.5 | **P0** — mandatory feature validation |
| TC-04 | E2E latency budget | End-to-end budget | Full path | BW-bound (all phases) | §5 `e2e_latency_ms_mtp_max`, B.5.5 | **P0** — user-facing latency gate |
| TC-05 | Sparse attention KV | Architectural benefit | Decode/Memory | BW-bound (KV = 0.4% of total) | §4.2–4.3, B.6 | **P1** — architectural, not perf-critical at C=528 |
| TC-06 | Cache eviction lifecycle | State machine | System | BW-bound (hit/cold transitions) | §3.3, B.4, B.3.8 | **P1** — robustness, not steady-state |
| TC-07 | GDN state consistency | Correctness invariant | Decode (correctness) | N/A (correctness gate) | §3.2, B.7 | **P0** — blocks all other results if fails |
| TC-08 | Memory pressure (negative) | Graceful degradation | System | BW-degraded (~85–105 GB/s) | §5 `cache_hit_rate_min`, B.7, B.8 | **P1** — edge case robustness |
| TC-09 | Feature ablation matrix | Feature orthogonality | All phases | BW-bound (all configs) | Summary table, B.2–B.6 | **P1** — regression detection |

#### Coverage Completeness Summary

| Coverage Dimension | Test Cases | % of Thresholds Covered | Gap |
|--------------------|-----------|------------------------|-----|
| Latency (TTFT) | TC-01, TC-02, TC-04, TC-06, TC-08 | 100% (cold, hit, pressure) | None |
| Throughput (TPS) | TC-03, TC-05, TC-09 | 100% (AR, MTP, sparse) | None |
| Correctness | TC-07 | 100% (bitwise + drift) | None |
| Memory | TC-01–TC-09 (all include memory gate) | 100% | None |
| State transitions | TC-06 | 100% (5-phase lifecycle) | None |
| Robustness | TC-08 | 100% (0/50/80% pressure) | None |
| Feature isolation | TC-09 | 100% (2³ = 8 configurations) | None |
| Roofline model | TC-02, TC-03, TC-04, TC-09 | 100% (AI vs ridge confirmed) | None |

#### Roofline Threshold Traceability

All pass/fail thresholds trace to roofline calculations via the following chain:

```
Hardware spec (135 GB/s peak, 60 TFLOP)
  → Measured BW anchor (105 GB/s sustained)
    → Roofline ceiling at measured BW (100% efficiency)
      → 80% derating = PASS threshold
        → Test criterion
```

| Threshold | 100% @135 | 100% @105 | 80% @105 (PASS) | Used In |
|-----------|-----------|-----------|-----------------|---------|
| Cold TTFT | 183.93 ms | 236.49 ms | ≤ 295.6 ms | TC-01, TC-02, TC-06 |
| Cache-hit TTFT | 19.97 ms | 25.68 ms | ≤ 32.10 ms | TC-01, TC-04, TC-06, TC-08 |
| Decode TPS (AR) | 50.06 tok/s | 38.94 tok/s | ≥ 31.2 tok/s | TC-05, TC-09 |
| Decode TPS (MTP) | 79.40 tok/s | 61.75 tok/s | ≥ 49.4 tok/s | TC-03 |
| MTP speedup | 1.586× | 1.586× | ≥ 1.48× | TC-03, TC-09 |
| Cache-hit speedup | 8.83× | 8.83× | ≥ 7.0× | TC-01, TC-09 |
| E2E (MTP, 32 tok) | 431 ms | 554 ms | ≤ 692 ms | TC-04 |
| E2E (AR, 32 tok) | 659 ms | 848 ms | ≤ 1060 ms | TC-04 |
| KV reduction | 4.0× | 4.0× | ≥ 3.8× | TC-05 |
| Memory (max, chunked target act×2 with MTP) | — | — | <= 22.78 GiB | TC-03, TC-04, TC-09 |
| Memory (baseline, chunked target act×2) | — | — | <= 22.78 GiB | TC-01, TC-02, TC-05, TC-06, TC-07 |

---

## Appendix A: Hardware and Model Reference

### Hardware
- Platform: Intel Panther Lake iGPU SKU1
- Memory: 28 GB UMA LPDDR5x, 135 GB/s peak bandwidth
- Compute: 60 TFLOPs FP16
- Ridge point: 60 TFLOPs / 135 GB/s = 444 FLOP/byte
- Storage: NVMe Gen4 x4, 7 GB/s read

### Model
- Qwen3.6-35B-A3B (35B MoE, 256 experts top-8, ~3B active/token)
- Architecture: 30 GDN (linear attention) + 10 FA (full GQA) layers
- hidden_size: 2048, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256
- moe_intermediate_size: 512, shared_expert_intermediate_size: 512
- KV cache: 10 FA layers only, 0.02048 MB/token (BF16, decimal MB)
- GDN state: 63 MB/session (recurrent, no context growth; 30 layers × 2.1 MB)
- MTP: Built-in 1-layer draft head, k=2 optimal

### Quantization (Q4_K_M UD)
- Total model size: 22.135 GB / 20.614 GiB (733 tensors; skill-verified GGUF file size)
- Attention/SSM projections: Q8_0 (1.0625 bytes/weight)
- MoE gate/up projections: Q4_K (0.5625 bytes/weight)
- MoE down projections: Q5_K (0.6875 bytes/weight)
- LM head: Q6_K (0.8125 bytes/weight)
- Routers, norms, SSM params: F32 (4.0 bytes/weight)
- Shared experts: Q8_0 (1.0625 bytes/weight)
- Effective bits per weight: ~5.1 bpw

---

## Appendix B: Detailed Roofline Calculations

### B.1 Ridge Point

```
Ridge = peak_compute / peak_bandwidth
      = 60 TFLOPs / 135 GB/s
      = 60 x 10^12 / (135 x 10^9)
      = 444.4 FLOP/byte
```

### B.2 Decode Bandwidth (Per-Token, at avg C=528)

#### B.2.1 Linear Attention Weights (30 layers)

| Component | Per-Layer (MB) | x Layers | Subtotal (MB) |
|-----------|---------------|----------|---------------|
| attn_qkv [8192, 2048] Q8_0 | 17.00 | 30 | 510.00 |
| attn_gate [4096, 2048] Q8_0 | 8.50 | 30 | 255.00 |
| ssm_out [2048, 4096] Q8_0 | 8.50 | 30 | 255.00 |
| ssm params (F32) | 0.626 | 30 | 18.78 |
| **Subtotal** | — | — | **1,038.78** |

#### B.2.2 Full Attention Weights (10 layers)

| Component | Per-Layer (MB) | x Layers | Subtotal (MB) |
|-----------|---------------|----------|---------------|
| attn_q [8192, 2048] Q8_0 | 17.00 | 10 | 170.00 |
| attn_k [512, 2048] Q8_0 | 1.06 | 10 | 10.60 |
| attn_v [512, 2048] Q8_0 | 1.06 | 10 | 10.60 |
| attn_output [2048, 4096] Q8_0 | 8.50 | 10 | 85.00 |
| **Subtotal** | — | — | **276.20** |

#### B.2.3 MoE Components (40 layers, decode = top-8 active)

| Component | Per-Layer (MB) | x Layers | Subtotal (MB) |
|-----------|---------------|----------|---------------|
| Router (F32) [256, 2048] | 2.00 | 40 | 80.00 |
| gate_inp_shexp (F32) | 0.008 | 40 | 0.32 |
| Shared expert (Q8_0, 3 matrices) | 3.19 | 40 | 127.60 |
| Active experts: 8 x (gate+up+down) | 14.575 | 40 | 583.00 |
| **Subtotal** | — | — | **790.92** |

Per-expert size: GGUF-parsed 18,656 MB / (256 experts × 40 layers) = 1.82 MB/expert
Active per layer: 8 x 1.82 = 14.575 MB (rounded: 583.0 / 40)

#### B.2.4 Other Components

| Component | Size (MB) |
|-----------|-----------|
| LM head [248320, 2048] Q6_K | 394.10 |
| KV cache (C=528) = 0.02048 × 528 | 10.81 |
| Linear state (read+write, f32) = 2 x 30 x 2.1 | 126.00 |
| Norms (F32, 101 tensors) | 0.80 |
| **Subtotal** | **531.71** |

#### B.2.5 Total Decode Bandwidth

| Component Group | MB/step | % of Total |
|-----------------|---------|-----------|
| Linear attention weights | 1,038.78 | 37.6% |
| Full attention weights | 276.20 | 10.0% |
| MoE (routers + shared + active) | 790.92 | 28.7% |
| LM head | 394.10 | 14.3% |
| KV cache (ctx_avg=528) | 10.82 | 0.4% |
| Linear state (f32) | 126.00 | 4.6% |
| Other (norms, embedding, misc) | 122.35 | 4.4% |
| **TOTAL** | **2,759.17** | **100%** |

Cross-check: canonical step_BW(ctx) = 2,748.35 + 0.02049 × ctx_avg; at ctx_avg=528 → 2,748.35 + 10.82 = **2,759.17 MB/step**.

#### B.2.6 Decode Arithmetic Intensity

```
AI_decode ~ 2 x active_params_effective / decode_BW
         ~ 2.6 GFLOPs / 2,696.17 MB
         = 0.96 FLOP/byte

AI_decode (~1.0) << Ridge (444) -> MEMORY-BANDWIDTH BOUND
```

#### B.2.7 TPS Calculation

```
@ 135 GB/s (spec peak):
  Time per token = 2,759.17 MB / 135,000 MB/s = 20.44 ms
  TPS (100%) = 1000 / 20.44 = 48.9 tok/s

@ 105 GB/s (measured):
  Time per token = 2,759.17 MB / 105,000 MB/s = 26.28 ms
  TPS (100%) = 1000 / 26.28 = 38.1 tok/s

Thresholds (80% of 105 measured):
  Target TPS = 38.1 × 0.80 = 30.4 tok/s
```

### B.3 Prefill FLOPs (T = 512 tokens, cold)

#### B.3.1 Linear Attention Projections (30 layers)

```
attn_qkv: 30 x 2 x 8192 x 2048 x 512 = 0.516 TFLOPs
attn_gate: 30 x 2 x 4096 x 2048 x 512 = 0.258 TFLOPs
ssm_out:   30 x 2 x 2048 x 4096 x 512 = 0.258 TFLOPs
Subtotal linear projections: 1.031 TFLOPs
```

#### B.3.2 Full Attention Projections (10 layers)

```
attn_q:      10 x 2 x 8192 x 2048 x 512 = 0.172 TFLOPs
attn_k:      10 x 2 x 512 x 2048 x 512  = 0.011 TFLOPs
attn_v:      10 x 2 x 512 x 2048 x 512  = 0.011 TFLOPs
attn_output: 10 x 2 x 2048 x 4096 x 512 = 0.086 TFLOPs
Subtotal full projections: 0.279 TFLOPs
```

#### B.3.3 Full Attention Score Computation (T^2 term)

```
QK^T:    10 x 16_heads x 2 x 512 x 512 x 256 = 21.47 GFLOPs
Score*V: 10 x 16_heads x 2 x 512 x 512 x 256 = 21.47 GFLOPs
Subtotal attention scores: 42.95 GFLOPs = 0.043 TFLOPs

Note: T^2 is only 1.7% of total at 512 tokens — negligible.
```

#### B.3.4 MoE Experts (40 layers, 8 active per token)

```
Per expert per token: 2 x (512x2048 + 512x2048 + 2048x512) = 6,291,456 FLOPs
8 experts per token:  8 x 6,291,456 = 50,331,648 FLOPs
Per layer (T=512):    512 x 50,331,648 = 25.77 GFLOPs
40 layers:            1.031 TFLOPs
```

#### B.3.5 Shared Experts (40 layers)

```
Per layer: 512 x 2 x 3 x 512 x 2048 = 3.22 GFLOPs
40 layers: 0.129 TFLOPs
```

#### B.3.6 Total Prefill

```
Linear projections:     1.031 TFLOPs
Full attn projections:  0.279 TFLOPs
Attention scores (T^2): 0.043 TFLOPs
MoE experts:            1.031 TFLOPs
Shared experts:         0.129 TFLOPs
────────────────────────────────────
TOTAL PREFILL:          2.513 TFLOPs
```

#### B.3.7 Prefill Arithmetic Intensity

```
Total bytes loaded = ~22.135 GB (full model; E_union(512) ~ 256 = all experts; skill-verified file size)

AI_prefill = 2.513 x 10^12 / (22,135 x 10^6) = 113.5 FLOP/byte

AI_prefill (113) << Ridge (444) -> BANDWIDTH-BOUND

Unlike WL-03 (2048 tokens, AI=478, compute-bound), this WL's short 512-token
prefill is deep in the BW-bound regime. The model weights dominate over compute.
```

#### B.3.8 Cold TTFT

```
@ 135 GB/s (spec peak):
  Prefill time = max(compute_time, BW_time)
    compute_time = 2.513 TFLOPs / 60 TFLOPs/s = 41.9 ms
    BW_time      = 21,090 MB / 135,000 MB/s    = 163.96 ms
    Prefill time = max(41.9, 163.96) = 163.96 ms  (BANDWIDTH-BOUND)
  First decode = 2,696.17 MB / 135,000 MB/s = 19.97 ms
  TTFT_cold = 163.96 + 19.97 = 183.93 ms

@ 105 GB/s (measured):
  BW_time      = 21,090 MB / 105,000 MB/s    = 210.81 ms
  Prefill time = max(41.9, 210.81) = 210.81 ms  (BANDWIDTH-BOUND)
  First decode = 2,696.17 MB / 105,000 MB/s = 25.68 ms
  TTFT_cold = 210.81 + 25.68 = 236.49 ms

Thresholds (80% of 105 measured):
  Target cold TTFT = 236.49 / 0.80 = 295.6 ms

Note: Unlike WL-04/05 where prefill is compute-bound (AI >> ridge),
this WL's 512-token prefill has AI=113 << ridge=444, so TTFT IS affected
by BW anchor (236.49 ms @105 vs 183.93 ms @135).
```

### B.4 Cache Hit TTFT (Radix, prefill skipped)

```
With full cache hit:
  - KV cache (10.8 MB) already in memory
  - GDN state (63 MB) already in memory
  - Prefill is COMPLETELY SKIPPED (0 ms)
  - TTFT = time for first decode token only

@ 135 GB/s (spec peak):
  First decode = 2,696.17 MB / 135,000 MB/s = 19.97 ms
  TTFT_cache_hit = 19.97 ms
  Speedup vs cold: 183.93 / 19.97 = 8.83×

@ 105 GB/s (measured):
  First decode = 2,696.17 MB / 105,000 MB/s = 25.68 ms
  TTFT_cache_hit = 25.68 ms
  Speedup vs cold: 236.49 / 25.68 = 8.83×  (BW-independent ratio ✓)

Thresholds (80% of 105 measured):
  Target cache-hit TTFT = 25.68 / 0.80 = 32.10 ms
```

### B.5 MTP Speedup Derivation (k=2, Q4_0 draft, C=528)

#### B.5.1 Expert Union (Birthday Problem)

```
E_union(N) = 256 x (1 - (248/256)^N)
           = 256 x (1 - 0.96875^N)

For verification of N+1 = 3 tokens:
  E_union(3) = 256 x (1 - 0.96875^3)
             = 256 x (1 - 0.9089)
             = 256 x 0.0911
             = 23.3 experts per layer
```

#### B.5.2 Draft Phase

```
Draft BW per token:
  Draft GGUF (1 GDN layer + own Q4_0 LM head): 455 MB  (separate GGUF, dense, no MoE)
  KV cache (C=528): 10.8 MB
  Total: 465.8 MB per draft token (see §2.2)

@ 135 GB/s: Draft time = 2 × 465.8 / 135,000 = 6.90 ms
@ 105 GB/s: Draft time = 2 × 465.8 / 105,000 = 8.87 ms
```

#### B.5.3 Verify Phase

```
Verify BW (3 tokens verified in parallel):
  Linear attn weights:   1,038.78 MB
  Full attn weights:       276.20 MB
  Routers:                  80.32 MB
  Shared experts:          127.60 MB
  E_union experts (23.3/layer): 23.3 × 1.82 × 40 = 1,695.8 MB
  LM head:                 394.10 MB
  KV cache:                 10.8 MB
  State:                    63.00 MB
  Norms:                     0.80 MB
  Total verify:          3,687.4 MB

@ 135 GB/s: Verify time = 3,687.4 / 135,000 = 27.31 ms
@ 105 GB/s: Verify time = 3,687.4 / 105,000 = 35.12 ms
```

#### B.5.4 Speedup Calculation

```
Constant acceptance (measured alpha=0.928):
  E[accepted] = 1 + 0.928 + 0.928^2 = 1 + 0.928 + 0.861 = 2.789 tokens

@ 135 GB/s (spec peak):
  MTP round_BW ≈ 4,831.91 MB; round_ms = 4,831.91 / 135 = 35.79 ms
  Baseline equivalent = 2.789 × 19.97 ms = 55.70 ms
  Speedup = 55.70 / 35.79 = 1.586×
  Effective TPS = 2.789 / 0.03579 = 79.40 tok/s

@ 105 GB/s (measured):
  MTP round_BW ≈ 4,831.91 MB; round_ms = 4,831.91 / 105 = 46.02 ms
  Baseline equivalent = 2.789 × 25.68 ms = 71.62 ms
  Speedup = 71.62 / 46.02 = 1.586×  (BW-independent ✓)
  Effective TPS = 2.789 / 0.04602 = 61.75 tok/s

Thresholds (80% of 105 measured):
  MTP target TPS = 60.61 × 0.80 = 48.5 tok/s
```

#### B.5.5 E2E Latency with MTP (32 tokens, cache hit)

```
MTP cycles needed ≈ ceil(32 / 2.789) ≈ 11.5 cycles
  (11.5 cycles × 2.789 = 32 accepted tokens)

@ 135 GB/s (spec peak):
  Decode (MTP) = 11.5 × 35.79 = 411 ms
  Decode (AR)  = 32 × 19.97 = 639 ms
  E2E (cache hit + MTP) = 19.97 + 411 = 431 ms
  E2E (cache hit, AR)   = 19.97 + 639 = 659 ms

@ 105 GB/s (measured):
  Decode (MTP) = 11.5 × 46.02 = 528 ms
  Decode (AR)  = 32 × 25.68 = 822 ms
  E2E (cache hit + MTP) = 25.68 + 528 = 554 ms
  E2E (cache hit, AR)   = 25.68 + 822 = 848 ms

E2E speedup from MTP: 848 / 554 = 1.53× (BW-independent ✓)

Thresholds (80% of 105 measured):
  E2E target (MTP) = 554 / 0.80 = 692 ms
  E2E target (AR)  = 848 / 0.80 = 1060 ms
```

### B.6 Sparse Attention BW Impact

```
Full attention KV per decode step (C=528):
  10 layers × 2 (K+V) × 2 heads × 256 dim × 2B × 528 tokens
  = 10 × 2 × 2 × 256 × 2 × 528
  = 10,813,440 bytes = 10.81 MB (decimal)

Sparse attention KV (window=128, global=4):
  Effective context per layer = 128 + 4 = 132 tokens
  10 × 2 × 2 × 256 × 2 × 132
  = 2,703,360 bytes = 2.70 MB (decimal)

BW savings per step: 10.81 - 2.70 = 8.11 MB
Total BW with sparse: 2,696.17 - 8.11 = 2,688.06 MB

@ 135 GB/s: TPS (sparse) = 135,000 / 2,688.06 = 50.22 tok/s (+0.3%)
@ 105 GB/s: TPS (sparse) = 105,000 / 2,688.06 = 39.06 tok/s (+0.3%)
Delta vs full: negligible at this context — primary value is cache density.
```

### B.7 Memory Capacity

See §Memory Footprint (single-table policy). Numbers there are derived from
skill `llm-roofline-analyzer` Step 4 paged KV pool + GDN slot pool formulas
with knobs C=1, cushion=3, num_slots=8, MTP=on (FA_layers_eff=11), radix=on.

### B.8 Cache Entry Size (for L1 hit scenario)

```
Per cached session:
  KV cache (full, C=512):   0.02048 × 512 = 10.5 MB
  KV cache (sparse, w=128): 0.02048 × 132 = 2.70 MB
  GDN state:                63.0 MB (30 layers × 2.1 MB)

  Total per session (full):   73.5 MB
  Total per session (sparse): 65.7 MB

With 5.37 GB headroom:
  Max cached sessions (full):   5,370 / 73.5 = 73 sessions
  Max cached sessions (sparse): 5,370 / 65.7 = 82 sessions (+12%)
```
