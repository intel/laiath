---
wl_id: WL-03
wl_name: RAG Short Context
last_reviewed: 2026-05-18
---

# WL-03: RAG Short Context

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Q4_K_M (UD, 22.135 GB / 20.614 GiB; skill-verified GGUF file size) |
| **Input / Output** | 2048 / 128 tokens |
| **Turns** | 1 |
| **Concurrency** | single |
| **Cache State** | warm prefix (~1K cached) |
| **BW Anchors** | 135 GB/s spec peak / 105 GB/s measured decode |
| **ctx_avg** | 2048 + 64 = 2112 |

### Performance Summary

| Phase | Metric | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|-------|--------|---:|---:|---:|---|
| **Prefill (cold)** | TTFT | **171 ms** | **341 ms** | **487 ms** | BW@peak; **COMPUTE @ measured/target** |
| **Prefill (warm, Radix)** | TTFT | 164 ms | 211 ms | 264 ms | BW @ all anchors (cached prefix bypasses compute) |
| **Decode** | TPS | 48.4 tok/s | 37.6 tok/s | 30.1 tok/s | Memory Bandwidth |
| **Decode + MTP (k=2, corrected)** | TPS | 76.4 tok/s | 59.4 tok/s | 47.5 tok/s | Memory Bandwidth |

**Roofline Assumptions**: Zero overhead, perfect scheduling, ideal memory access patterns. **MTP-KV per skill §6.3.1**: verify reads base KV once per round; draft chain reads draft's 1-layer KV ≈ base_kv/10. GDN state R+W is f32 (126 MB, not bf16 63 MB).
**Target Calculation**: Target = 100% @ 105 measured × 0.80 for throughput; 100% @ 105 / 0.80 for latency.
**Primary Bottleneck**: Decode is memory-bandwidth-bound (2,791.62 MB loaded per token; v2 formula f32 GDN state at ctx_avg=2112); MTP speedup 1.58× (BW-independent). **Cold prefill at T=2048 (10.23 TF causal): BW-bound @ peak (171 ms = 22.135/135), but flips to compute-bound @ measured 30 TF (341 ms = 10.23/30) and target 21 TF (487 ms). Per skill §7.1 per-kernel max(BW, compute).**

> **BW anchors**: 135 GB/s is the Panther Lake spec-sheet peak. 105 GB/s is the
> measured DRAM bandwidth under decode load (per reference roofline analysis
> `Qwen36_35B_A3B_MTP_Roofline_Analysis.md`). The 80% target accounts for
> kernel launch overhead and scheduling gaps on top of the measured BW.
>
> **Critical at 105 GB/s**: Cold prefill at T=2048 flips from compute-bound to
> BW-bound (effective ridge at 105 = 60/105 = 571 FLOP/byte; AI=478 < 571).
> This means radix cache provides ~0% TTFT benefit at measured BW (same
> observation as WL-02).

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-03 enabled features (MTP, radix prefix cache) are folded in.
>
> **Unit policy** (Golden Rule, skill §0): capacity is **binary** — bytes
> divided by `1024³` and labelled "GB" (= GiB). The 28 GB UMA SKU is
> `28 × 1024³ = 30,064,771,072 B` physically.
>
> **Methodology**: pure roofline (no implementation overhead). Pool model:
> paged KV pool (`shared_FA_backing`) + GDN slot pool. Activation uses
> per-block-type pools (FA + GDN + MoE, no cross-type reuse, conservative
> upper bound, topk_concurrent=8). `activation_per_token = 194,048 B`. Source:
> `skills/llm-roofline-analyzer/skill.md` Step 4.
>
> **Knobs**: C=1, MTP_enabled=yes (FA_layers_eff=11), radix_enabled=**yes**
> (1K shared system prompt) → cushion=3, num_slots=8.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (max_ctx = 2,176, kv_stride = 512):
- Paged KV: `total_blocks = 1 × ceil(2176/64) × 3 + 8 = 110`; `total_slots = 7,040`;
  `shared_FA_backing = 2 × 11 × 7,040 × 512 × 2 = 158,597,120 B = 0.148 GB`
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation chunked (T=512): `194,048 × 1 × 512 + 993,280 = 100,345,856 B = 0.093 GB`
- Activation full (T=2048):    `194,048 × 1 × 2048 + 993,280 = 398,403,584 B = 0.371 GB`

| Component | chunked (T=512) "GB" | full (T=2048) "GB" |
|-----------|---------------------:|--------------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 |
| Paged KV pool (cushion=3, MTP=on, radix=on) | 0.148 | 0.148 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 |
| Activation | 0.093 | 0.371 |
| OS overhead | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **22.791** | **23.069** |
| **TARGET (act × 2)** | **22.885** | **23.440** |
| **Headroom (target vs 28 GB)** | **5.12** | **4.56** |

All operating points fit on the 28 GB UMA SKU; binding case is full-prefill target
23.44 GiB, 4.56 GiB headroom.

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| M5 MTP (k=2, alpha=0.928) | 1.55× decode speedup (38.5 → 59.5 tok/s @105 measured); BW-independent ratio | Required |
| M2 Radix Prefix Attention (1K warm) | 6% TTFT reduction @135 (195 → 183 ms); ~0% @105 (both BW-bound near 236 ms); critical for multi-query RAG serving at scale | Required |

---

## 1. Purpose and Classification

**Category**: Cache-driven (prefix reuse critical for RAG latency)

Short-context RAG workload where retrieved documents (~1K tokens) are appended to a cached system prompt (~1K tokens). Tests prefix caching efficiency critical for production RAG systems where the same system instructions are reused across queries.

## 2. MTP Configuration

### 2.1 Draft Model Architecture

| Parameter | Value | Notes |
|-----------|-------|-------|
| Draft layers | 1 | Built-in MTP head (config: `mtp_num_hidden_layers=1`) |
| Draft layer type | GatedDeltaNet (linear attention) | Same architecture as base linear-attn layers |
| Draft quantization | **Q4_0** (uniform) | Entire draft GGUF at Q4_0 for minimal BW |
| LM head | Own Q4_0 copy (in draft GGUF) | NOT shared with base; separate 477 MB GGUF |
| KV cache sharing | Shared with base (FROZEN_KV) | Draft reads base model's existing KV cache |
| Draft tokens (k) | 2 | Optimal N for 256-expert MoE (birthday problem limits higher N) |
| Acceptance model | Constant: alpha=0.928 | E[accepted]=2.789 tokens per cycle |

### 2.2 Draft Model Bandwidth Breakdown

> **Note**: The MTP draft uses a separate GGUF (`Qwen3.6-35B-A3B-MTP-pure-q4_0.gguf`,
> 477 MB; skill-verified) containing 1 GDN layer with dense FFN (no MoE routing) and its own Q4_0 LM
> head. KV cache is shared from base model via FROZEN_KV. Consistent with WL-02.

| Component | Size (MB) | Notes |
|-----------|-----------|-------|
| Draft GGUF (all weights) | 477.0 | 1 GDN layer (dense FFN, Q4_0) + own Q4_0 LM head |
| KV cache (10 FA layers, C=2112) | 43.3 | Shared from base (FROZEN_KV): 0.02048 × 2112 |
| **Total per draft token** | **520.3** | — |

### 2.3 MTP Cycle Timing

```
@ 135 GB/s peak:
  Draft time (2 tokens):   2 × 520.25 MB / 135,000 = 7.71 ms
  Verify time (3 tokens):  3,881.55 MB / 135,000   = 28.75 ms
    (v2 calibration: 2,077.19 non-expert + 23.3×72.88 experts + 43.25 KV + 63 GDN)
  Total MTP cycle:          36.46 ms
  E[accepted]:              2.789 tokens
  Effective TPS:            2.789 / 0.03646 = 76.5 tok/s

@ 105 GB/s measured:
  Draft time (2 tokens):   2 × 520.25 / 105,000 = 9.91 ms
  Verify time (3 tokens):  3,881.55 / 105,000   = 36.97 ms
  Total MTP cycle:          46.88 ms
  Effective TPS:            2.789 / 0.04688 = 59.5 tok/s
  Target (80% of measured): 59.5 × 0.80 = 47.6 tok/s
```

### 2.4 Why k=2 is Optimal

| k | E_union(k+1) | Verify BW (MB) | Draft BW (MB) | Cycle @ 135 (ms) | E[accepted] | TPS @ 135 | Speedup |
|---|--------------|----------------|---------------|-------------------|-------------|-----------|---------|
| 1 | 16 | 3,350 | 520 | 28.67 | 1.93 | 67.3 | 1.36× |
| **2** | **23.3** | **3,882** | **1,041** | **36.46** | **2.79** | **76.5** | **1.55×** |
| 3 | 30.5 | 4,406 | 1,561 | 44.20 | 3.59 | 81.2 | 1.64× |
| 4 | 37.6 | 4,925 | 2,081 | 51.90 | 4.33 | 83.4 | 1.69× |

k=2 is the production setting (validated at reference ctx=8448). At shorter contexts,
higher k yields better theoretical speedup, but k=2 is the deployed configuration
matching the reference specification. Speedup ratio is BW-independent (1.55× at both anchors).

> **Context-sensitivity note**: The 1.55× MTP speedup at WL-03's ctx_avg=2112 is higher
> than the reference roofline's 1.50× (measured 1.50×) at ctx_avg=8448. This is expected:
> at shorter context, KV cache is only 1.7% of decode BW (vs 6.3% at 8K), so the MTP
> round's draft+verify overhead is proportionally smaller relative to the baseline AR step.
> The `mtp_speedup_min` threshold of 1.50× (§4) is set conservatively to match the
> reference-validated floor.

## 3. Radix Attention Configuration

### 3.1 Prefix Cache Architecture

| Parameter | Value | Notes |
|-----------|-------|-------|
| Mechanism | Radix tree prefix matching | Shared KV cache for common prefixes |
| Prefix size | 1024 tokens | RAG system prompt (fixed across queries) |
| Cache location | GPU memory (UMA) | Persistent KV entries, no reload needed |
| KV per prefix token | 0.02048 MB | 10 FA layers × 2(K+V) × 2 heads × 256 dim × 2B = 20,480 B |
| Total prefix KV | 21 MB | 0.02048 × 1024 tokens |
| Eviction policy | LRU with pinned system prompts | System prompt never evicted |
| Cache hit condition | Byte-exact prefix match | Hash-based lookup in radix tree |

### 3.2 How Radix Reduces TTFT

```
@ 135 GB/s peak:
  Cold (no prefix cache):
    Process ALL 2048 tokens through model.
    Compute: 10.57 TFLOPs / 60 TFLOPs/s = 176 ms (compute-bound, AI=478>444)
    BW:      22.135 GB / 135 GB/s = 164 ms
    TTFT:    max(176, 164) + 19.3 = 195 ms

  Warm (1024-token prefix cached):
    KV for first 1024 tokens already stored.
    Process only 1024 NEW tokens through model.
    Compute: 5.28 TFLOPs / 60 TFLOPs/s = 88 ms
    BW:      22.135 GB / 135 GB/s = 164 ms (model still loaded once)
    TTFT:    max(88, 164) + 19.3 = 183 ms (BW-bound)

  Savings @ 135: 195 - 183 = 12 ms per request (6% reduction)

@ 105 GB/s measured:
  Cold:  max(176, 211) + 25.7 = 236 ms  (BW-BOUND! AI=478<571)
  Warm:  max(88, 211) + 25.7 = 236 ms   (BW-bound)

  Savings @ 105: 236 - 236 = 0 ms (0% — both paths BW-bound!)
```

### 3.3 Production Impact

While the per-request TTFT savings is modest (6%) at this short context, Radix Attention is **critical** for production RAG because:

1. **Multi-query amortization**: System prompt KV computed once, reused thousands of times
2. **Eliminates redundant compute**: Without Radix, every request recomputes 1024 prefix tokens
3. **Scales with prefix length**: At longer system prompts (4K+), savings grow proportionally
4. **Enables batching**: Shared prefix KV allows efficient batch scheduling across concurrent queries

## 4. Expected Metrics and Thresholds

```yaml
thresholds:
  # Decode phase (based on 105 GB/s measured BW)
  decode_tok_s_min: 30.1        # 80% of 37.6 (105 measured roofline; v2 f32 GDN state)
  decode_tok_s_stretch: 37.6    # 100% of 105 measured
  decode_tok_s_mtp_min: 47.5    # 80% of 59.4 (MTP @ 105 measured)
  decode_tok_s_mtp_stretch: 59.4 # 100% MTP @ 105 measured
  # Prefill phase
  ttft_ms_cold_max: 296         # 80% target (236 ms / 0.80)
  ttft_ms_cold_100pct: 236      # 100% @ 105 measured (BW-bound)
  ttft_ms_warm_max: 296         # Same as cold @ 105 (both BW-bound!)
  ttft_ms_warm_100pct_135: 183  # 100% @ 135 peak only
  # Memory (roofline targets, activation × 2 policy)
  # See §Memory Footprint table for chunked vs full prefill variants
  peak_memory_max_gb: 23.44                    # binary GiB; full-prefill target (act×2; production MTP+radix)
  peak_memory_chunked_max_gb: 22.89            # binary GiB; chunked-prefill target (act×2)
  peak_memory_floor_chunked_gb: 22.79          # binary GiB; roofline floor (act×1), chunked
  peak_memory_floor_full_gb: 23.07             # binary GiB; roofline floor (act×1), full
  # Cache
  prefix_cache_hit_rate_min: 0.90
  # MTP
  mtp_speedup_min: 1.50         # N=2 over AR baseline (roofline: 1.53×, BW-independent)
  # Context
  ctx_avg_tokens: 2112
```

## 5. How to Run

```bash
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-tokens 128 \
  --prefix-cache-size 1024 \
  --input-file tests/inputs/wl-03-rag-short.jsonl
```

**GGUF**: `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22.135 GB on-disk = 20.614 GiB; 22.124 GB tensor data, ~11 MB metadata)
**SHA-256**: TBD — to be computed on first reproducible bench run.
**Model doc**: `docs/models/qwen3.6-35b-a3b/qwen3.6-35b-a3b.requirements.md`

## 6. Performance Targets

| Phase | Metric | 100% @ 135 peak | 100% @ 105 measured | Target (80% @ 105) | Notes |
|-------|--------|-----------------|--------------------|--------------------|-------|
| Prefill (cold) | TTFT | 195 ms | 236 ms | ≤ 296 ms | BW-bound@105, compute@135 |
| Prefill (warm) | TTFT | 183 ms | 236 ms | ≤ 296 ms | Both BW-bound@105 |
| Decode (baseline) | TPS | 48.4 tok/s | 37.6 tok/s | ≥ 30.1 tok/s | 2,791.62 MB/step (v2 f32 GDN) |
| Decode (MTP k=2) | TPS | 76.4 tok/s | 59.4 tok/s | ≥ 47.5 tok/s | 1.58× speedup |
| Cache | Hit rate | — | — | ≥ 90% | System prompt reuse |

> Memory targets are not re-tabulated here. See §Memory Footprint at the top of
> this doc for the single-table chunked / full envelope and headroom on 28 GiB.

### Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-03"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-03.jsonl
  - name: ttft_measured
    regex: "ttft_ms=\\d+.*cache_state=(warm|cold)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-03.jsonl
  - name: prefix_cache_hit
    regex: "prefix_cache_hit_rate=([\\d\\.]+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-03.jsonl
  - name: memory_peak
    regex: "peak_memory_gb=[\\d\\.]+"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-03.jsonl
```

## 7. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-18T00:00:00Z
    run_artifact: null
```

## 8. Ownership and Canonicity

- This is the canonical workload doc for WL-03.
- Supersedes: `none`

## 9. Related Workloads

- Extends: WL-01 (baseline single turn)
- Depends on: M2 Radix implementation, M5 MTP implementation

## 10. Correctness Contract

```yaml
correctness_claims:
  - id: rag-throughput-baseline
    type: throughput_invariant
    claim: "baseline decode throughput MUST exceed 30.8 tok/s (80% of 38.5 @ 105 measured)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-03.rs
    expected_markers:
      - decode_complete
    failure_mode: "catches decode performance regressions"
    owner_lens: performance
  - id: rag-throughput-mtp
    type: throughput_invariant
    claim: "MTP decode throughput MUST exceed 47.6 tok/s (80% of 59.5 @ 105 measured)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-03.rs
    expected_markers:
      - decode_complete
    failure_mode: "catches MTP speedup regression"
    owner_lens: performance
  - id: prefix-cache-effectiveness
    type: latency_invariant
    claim: "TTFT with warm prefix MUST stay below 283ms (80% of 226ms @ 105 measured)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-03.rs
    expected_markers:
      - ttft_measured
      - prefix_cache_hit
    failure_mode: "catches prefix cache failures or eviction bugs"
    owner_lens: performance
```

## 11. Test Cases

### TC-Release: MTP Decode TPS (Release Headline)

**Purpose**: Single-config release-headline test for MTP decode throughput at WL-03's RAG operating shape. Subset of TC-03; reported alongside release notes.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- Input / Output: 2048 / 128 tokens (ctx_avg = 2112)
- Mode: MTP k=2, α = 0.928, draft Q4_0
- Cache: warm prefix (radix, 1K cached); Concurrency: single
- Quant: Q4_K_M (UD)

**Pass criteria** (1 row; 80% target = release headline):

| Mode | ctx_avg | round_BW (MB) | round_ms@105 (80% target) | TPS_MTP target | Memory chunked target (GiB) |
|---|---:|---:|---:|---:|---:|
| MTP k=2 | 2112 | 4,922.06 | 58.60 | **47.6 tok/s** | 22.885 |

**Reported metric**: MTP decode TPS at 80% × @105 measured = **47.6 tok/s** (warm prefix, ctx_avg=2112). 100% roofline reference = 59.5 tok/s @105.

---

### TC-01: Cold vs Warm-Prefix TTFT Comparison

**Purpose**: Verify prefix cache provides expected TTFT reduction,
confirming the radix tree correctly stores and retrieves system-prompt KV.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Cache state | cold, warm-prefix | - |
| Prefix size | 512, 1024, 1536 | tokens |
| Document size (new tokens) | 512, 1024 | tokens |
| Total context | 1024, 1536, 2048, 2560 | tokens |

**Pass criteria** (Cartesian Cache × Prefix × Doc; per-row TTFT target = TTFT@105 / 0.80):

| Cache | Prefix | Doc | total_ctx | TTFT@105 (ms) | Target 80% (ms) | TTFT@135 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| cold | 512 | 512 | 1024 | 236.5 | 295.6 | 184.0 |
| cold | 512 | 1024 | 1536 | 236.6 | 295.8 | 184.1 |
| cold | 1024 | 512 | 1536 | 236.6 | 295.8 | 184.1 |
| cold | 1024 | 1024 | 2048 | 236.7 | 295.9 | 196.3 |
| cold | 1536 | 512 | 2048 | 236.7 | 295.9 | 196.3 |
| cold | 1536 | 1024 | 2560 | 256.7 | 320.9 | 244.0 |
| warm-prefix | 512 | 512 | 1024 | 236.5 | 295.6 | 184.0 |
| warm-prefix | 512 | 1024 | 1536 | 236.6 | 295.8 | 184.1 |
| warm-prefix | 1024 | 512 | 1536 | 236.6 | 295.8 | 184.1 |
| warm-prefix | 1024 | 1024 | 2048 | 236.7 | 295.9 | 184.1 |
| warm-prefix | 1536 | 512 | 2048 | 236.7 | 295.9 | 184.1 |
| warm-prefix | 1536 | 1024 | 2560 | 236.8 | 296.0 | 184.2 |

Additional invariants:
- Memory target (production MTP+radix, all rows): chunked ≤ 22.885 GiB; full ≤ 23.440 GiB.
- @135 peak: warm < cold TTFT delta ≥ 10% at total_ctx ≥ 2048 (compute-bound regime).
- @105 measured: warm ≈ cold (both BW-bound at 236 ms floor); delta ~0% expected.

**Coverage axis**: Latency invariant — validates that cached KV entries
are reused for the system-prompt prefix, shifting the prefill from
compute-bound to BW-bound (observable at 135 peak BW).

---

### TC-02: AR Decode Throughput Baseline

**Purpose**: Validate autoregressive decode throughput without MTP at
the RAG workload's operating context (ctx_avg=2112).

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| MTP | disabled | - |
| Output tokens | 64, 128, 256 | tokens |
| Context at decode start | 2048 | tokens |
| Temperature | 0.0, 0.7 | - |

**Pass criteria** (per Output row; AR; ctx_avg = 2048 + output/2):

| Output | ctx_avg | total_BW (MB) | step_ms@105 | TPS@105 | Target 80% (tok/s) | TPOT (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2080 | 2728.0 | 25.98 | 38.5 | 30.8 | 25.98 |
| 128 | 2112 | 2728.6 | 25.99 | 38.5 | 30.8 | 25.99 |
| 256 | 2176 | 2729.9 | 26.00 | 38.5 | 30.8 | 26.00 |

Additional gates:
- TPS variance across output lengths: σ/μ < 5%.
- Hard floor (no run below): ≥ 30 tok/s.
- `decode_complete` marker present.
- Memory target (chunked, baseline, act×2): ≤ 22.885 GiB.

> Thresholds derived from 80% of 105 GB/s measured roofline.

**Coverage axis**: Bandwidth utilization — confirms that at ctx=2112
the KV cache component (43 MB, 1.7% of step BW) is negligible and
decode throughput matches the single-turn WL-01 baseline.

---

### TC-03: MTP Decode Speedup (k=2)

**Purpose**: Verify MTP speculative decoding achieves target speedup
over AR baseline at RAG operating context.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Draft tokens (k) | 1, 2 | tokens |
| MTP state | disabled, enabled | - |
| Output tokens | 64, 128, 256 | tokens |
| Context at decode | 2048 | tokens |

**Pass criteria** (Cartesian k × Output; α=0.928; ctx_avg = 2048 + output/2):

| k | Output | ctx_avg | round_BW (MB) | round_ms@105 | TPS_MTP@105 | Target 80% (tok/s) | Speedup vs AR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 2080 | 3836.8 | 36.54 | 52.8 | 42.2 | 1.37× |
| 1 | 128 | 2112 | 3838.1 | 36.55 | 52.7 | 42.2 | 1.37× |
| 1 | 256 | 2176 | 3840.8 | 36.58 | 52.7 | 42.1 | 1.37× |
| 2 | 64 | 2080 | 4927.3 | 46.93 | 59.4 | 47.5 | 1.54× |
| 2 | 128 | 2112 | 4929.3 | 46.95 | 59.4 | 47.5 | 1.54× |
| 2 | 256 | 2176 | 4933.2 | 46.98 | 59.4 | 47.5 | 1.54× |

Additional invariants:
- k=2 production: TPS ≥ 47.5 tok/s, speedup ≥ 1.50× (target).
- Acceptance rate α ≥ 0.90 (target 0.928).
- Expert union at verify (M=3): ~23.3 experts (k=2); never exceed 25.
- Memory target (chunked, +MTP+radix): ≤ 22.885 GiB; full target ≤ 23.440 GiB.

**Coverage axis**: Speculative correctness — validates that draft-model
token predictions remain high-quality at the 2K-context operating point,
and that the birthday-problem expert union doesn't exceed the roofline
budget.

---

### TC-04: Prefix Cache Hit Rate Under Varying Queries

**Purpose**: Validate prefix reuse across diverse RAG queries sharing
the same system prompt, simulating production multi-query serving.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Query variations | 10, 50, 100 | distinct queries |
| Prefix (system prompt) size | 1024 | tokens |
| Document chunks | varying (512-1024 tokens) | tokens |
| Cache capacity | 1, 4, 8 | entries |
| Query interleaving | sequential, random | pattern |

**Pass criteria** (Cartesian Cache_cap × Interleaving):

| Cache_cap | Interleaving | Target hit rate | False hits |
|---:|---|---:|---:|
| 1 | sequential | 100% | 0 |
| 1 | random | ≥ 90% | 0 |
| 4 | sequential | 100% | 0 |
| 4 | random | ≥ 95% | 0 |
| 8 | sequential | 100% | 0 |
| 8 | random | ≥ 95% | 0 |

Additional invariants:
- `prefix_cache_hit_rate` marker matches per-row target.
- Pinned entry survives LRU eviction (never evicted).
- Memory target (chunked, all rows; num_slots=8 fixed): ≤ 22.885 GiB.

**Coverage axis**: Cache correctness at scale — confirms that the radix
tree correctly distinguishes shared prefixes from per-query document
tails, and that LRU eviction respects pinning policy.

---

### TC-05: Memory Peak Validation

**Purpose**: Confirm memory usage stays within budget under all
feature combinations at the max operating context.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Configuration | baseline, +MTP, +radix, +MTP+radix | - |
| Context | 2048 (prefill peak), 2176 (decode peak) | tokens |
| Model | Q4_K_M (UD) | - |

**Pass criteria** (Cartesian Configuration × Context; binary GiB; act × 2 target):

| Configuration | Context | Weights (GiB) | KV pool (GiB) | GDN pool (GiB) | TARGET (GiB) |
|---|---|---:|---:|---:|---:|
| baseline | chunked T=512 | 20.614 | 0.051 | 0.061 | 21.913 |
| baseline | full T=2048 | 20.614 | 0.051 | 0.061 | 22.468 |
| +MTP | chunked T=512 | 21.059 | 0.056 | 0.061 | 22.363 |
| +MTP | full T=2048 | 21.059 | 0.056 | 0.061 | 22.918 |
| +radix | chunked T=512 | 20.614 | 0.134 | 0.491 | 22.426 |
| +radix | full T=2048 | 20.614 | 0.134 | 0.491 | 22.981 |
| +MTP+radix | chunked T=512 | 21.059 | 0.148 | 0.491 | 22.885 |
| +MTP+radix | full T=2048 | 21.059 | 0.148 | 0.491 | 23.440 |

Additional invariants:
- MTP weight delta ≤ 0.46 GiB (draft GGUF weights × 1).
- Radix prefix: KV pool grows (cushion 1→3) and GDN pool grows (num_slots 1→8); weights term 0 delta.
- No OOM errors at any spectrum point.
- `memory_peak` marker within full-prefill +MTP+radix target (binding case): ≤ 23.440 GiB.

**Coverage axis**: Resource budget — validates that the hybrid
architecture's constant GDN state (63 MB) plus bounded KV cache (44.6 MB
at max context) keeps total footprint predictable, with MTP adding only
the draft head overhead (477 MB Q4_0 GGUF with own LM head, dense FFN).

---

### TC-06: Compute-Bound Crossover Validation

**Purpose**: Confirm the theoretical BW-to-compute crossover point
(~2048 tokens for cold prefill) by measuring TTFT at contexts
bracketing the transition.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Total context (cold) | 1024, 1536, 2048, 2560 | tokens |
| Cache state | cold (no prefix) | - |
| Prefix cache | disabled | flag |

**Pass criteria** (per Context row; pure prefill, no first_decode add):

| Context | Compute (TFLOPs) | AI (FLOP/byte) | TTFT@105 (ms) | TTFT@135 (ms) | @105 / @135 regime |
|---:|---:|---:|---:|---:|---|
| 1024 | 5.112 | 242 | 200.9 | 156.2 | BW / BW |
| 1536 | 7.796 | 370 | 200.9 | 156.2 | BW / BW |
| 2048 | 10.566 | 501 | 200.9 | 176.1 | BW / Compute |
| 2560 | 13.422 | 636 | 223.7 | 223.7 | Compute / Compute |

Additional invariants:
- Ridge@135 = 444; Ridge@105 = 571.
- @135 crossover between T=1536 and T=2048 (BW→Compute).
- @105 crossover between T=2048 and T=2560.
- T2560 > T2048 in compute-bound regime.
- Memory target at max ctx (chunked, baseline): ≤ 21.913 GiB.

> TTFT range [140, 220] covers both BW anchors: 160 ms @ 135, 201 ms @ 105, ±10% noise.
> At 105 measured BW, the crossover shifts above 2048 tokens (AI=501 < ridge_eff=571).

**Coverage axis**: Roofline model validation — confirms that the
AI(T) = FLOPs(T) / model_bytes formula correctly predicts the
BW→compute transition, and that the ridge point (444 FLOP/byte at 135 peak)
matches empirical behavior.

---

### TC-07: Cache Disabled (Negative Test)

**Purpose**: Verify that disabling the radix prefix cache produces
measurable degradation, proving the cache is not a no-op and TC-01 is
meaningful.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| Radix cache | disabled | flag |
| Total context | 2048 | tokens |
| Queries | 10 (same system prompt) | count |

**Pass criteria**:

| Criterion | Threshold | Pass | Fail |
|-----------|-----------|------|------|
| All queries pay full cold cost | TTFT near 195-226 ms | within range | outside |
| No implicit caching benefit | no query faster than first | all stable | any faster |
| TTFT variance across queries | < 10% | σ/μ < 10% | σ/μ ≥ 10% |
| Cache-off > cache-on @ 135 | ≥ 10% TTFT delta | ≥ 10% | < 10% |
| `prefix_cache_hit_rate` | = 0.0 | 0.0 | > 0.0 |
| Peak memory (cache disabled, baseline chunked target act×2) | <= 22.89 GiB | <= 23.39 | > 23.39 |

**Coverage axis**: Differential testing — establishes the cache-off
baseline that makes TC-01 and TC-04 pass criteria meaningful. Guards
against scenarios where cache is broken but TTFT happens to meet
threshold due to context being near the BW/compute boundary.

---

### TC-08: RAG Document Variation Robustness

**Purpose**: Validate that varying document content (different retrieved
chunks) does not affect decode throughput or cause cache corruption.

**Parameter spectrum**:

| Parameter | Range | Unit |
|-----------|-------|------|
| System prompt | fixed (1024 tokens) | tokens |
| Document content | 5 distinct chunks | - |
| Document size | 512, 768, 1024 | tokens |
| Output tokens | 128 | tokens |

**Pass criteria** (per Document size row; system prompt cached, AR; ctx_avg = total/2 + output/2):

| Doc size | total_ctx | ctx_avg | step_ms@105 | TPS@105 | TTFT warm@105 (ms) |
|---:|---:|---:|---:|---:|---:|
| 512 | 1536 | 1600 | 25.89 | 38.6 | 226.7 |
| 768 | 1792 | 1856 | 25.94 | 38.5 | 226.8 |
| 1024 | 2048 | 2112 | 25.99 | 38.5 | 226.8 |

Additional invariants:
- Decode TPS variance across same-size docs: σ/μ < 5%.
- TTFT variance: < 1%.
- System-prompt cache hit (after 1st): 100%.
- Content leakage between queries: 0 (n-gram overlap check).
- All `finish_reason` == stop.
- Memory target across all rows (chunked, MTP+radix): ≤ 22.885 GiB; full ≤ 23.440 GiB.

**Coverage axis**: Functional correctness — confirms that the cache
boundary between shared prefix and per-query document is correct, and
that MoE routing produces stable throughput regardless of document content
diversity.

---

### Test Coverage Matrix

| Test Case | Feature Tested | Correctness Axis | Phase | Threshold Source |
|-----------|---------------|-----------------|-------|-----------------|
| TC-01 | Radix prefix TTFT | Latency invariant | Prefill | §4 ttft_ms_warm_max, §6 |
| TC-02 | AR decode baseline | BW utilization | Decode | §4 decode_tok_s_min |
| TC-03 | MTP k=2 speedup | Speculative correctness | Decode | §2 MTP, §4 decode_tok_s_mtp_min |
| TC-04 | Prefix hit rate | Cache correctness | Prefill | §4 prefix_cache_hit_rate_min |
| TC-05 | Memory budget | Resource budget | System | §4 memory_gb_max, Summary table |
| TC-06 | BW/compute crossover | Roofline model | Prefill | Appendix B.3.7 (AI=501) |
| TC-07 | Cache disabled (negative) | Differential | Prefill | §3.2, Feature Comparison |
| TC-08 | Document variation | Functional correctness | E2E | §11 rag-throughput-baseline |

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
- KV cache: 10 FA layers only, 0.02048 MB/token (FP16)
- GDN state: 63 MB/session (recurrent, no context growth)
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

### B.2 Decode Bandwidth (Per-Token, at avg C=2112)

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
| Shared expert (Q8_0, 3 matrices) | 3.18 | 40 | 127.20 |
| Active experts: 8 x (gate+up+down) | 14.50 | 40 | 580.00 |
| **Subtotal** | — | — | **787.52** |

Per-expert size: gate(Q4_K) 0.5625 + up(Q4_K) 0.5625 + down(Q5_K) 0.6875 = 1.8125 MB
Active per layer: 8 x 1.8125 = 14.50 MB

#### B.2.4 Other Components

| Component | Size (MB) |
|-----------|-----------|
| LM head [248320, 2048] Q6_K | 394.10 |
| KV cache (C=2112) = 0.02048 x 2112 | 43.25 |
| GDN state (30L, read+update) | 63.00 |
| Norms (F32, ~80 tensors) | 0.64 |
| **Subtotal** | **500.99** |

#### B.2.5 Total Decode Bandwidth

| Component Group | MB/step | % of Total |
|-----------------|---------|-----------|
| Linear attention weights | 1,038.78 | 39.8% |
| Full attention weights | 276.20 | 10.6% |
| MoE (routers + shared + active) | 787.52 | 30.1% |
| LM head | 394.10 | 15.1% |
| KV cache | 43.25 | 1.6% |
| GDN state (30L, read+update, f32) | 126.00 | 4.5% |
| Norms | 0.64 | <0.1% |
| **TOTAL (v2 formula, f32 GDN state)** | **2,791.62** | **100%** | step_BW = 2748.35 + 0.02049 × 2112 |

#### B.2.6 Decode Arithmetic Intensity

```
AI_decode = FLOPs_per_token / bytes_per_token
          ~ 2 x active_params / decode_BW
          ~ 2 x 1.3B_effective / 2,728.62 MB
          ~ 2.6 GFLOPs / 2,728.62 MB
          = 0.95 FLOP/byte

AI_decode (1.0) << Ridge (444) -> MEMORY-BANDWIDTH BOUND
```

#### B.2.7 TPS Calculation

```
@ 135 GB/s peak:
  Time per token = 2,791.62 MB / 135,000 MB/s = 20.68 ms
  TPS = 1000 / 20.68 = 48.4 tok/s

@ 105 GB/s measured:
  Time per token = 2,791.62 MB / 105,000 MB/s = 26.59 ms
  TPS = 1000 / 26.59 = 37.6 tok/s

Target (80% of measured) = 37.6 × 0.80 = 30.1 tok/s
```

### B.3 Prefill FLOPs (T = 2048 tokens, cold)

#### B.3.1 Linear Attention Projections (30 layers)

```
attn_qkv: 30 x 2 x 8192 x 2048 x 2048 = 2.062 TFLOPs
attn_gate: 30 x 2 x 4096 x 2048 x 2048 = 1.031 TFLOPs
ssm_out:   30 x 2 x 2048 x 4096 x 2048 = 1.031 TFLOPs
Subtotal linear projections: 4.124 TFLOPs
```

#### B.3.2 Full Attention Projections (10 layers)

```
attn_q:      10 x 2 x 8192 x 2048 x 2048 = 0.687 TFLOPs
attn_k:      10 x 2 x 512 x 2048 x 2048  = 0.043 TFLOPs
attn_v:      10 x 2 x 512 x 2048 x 2048  = 0.043 TFLOPs
attn_output: 10 x 2 x 2048 x 4096 x 2048 = 0.344 TFLOPs
Subtotal full projections: 1.117 TFLOPs
```

#### B.3.3 Full Attention Score Computation (T^2 term)

```
QK^T:    10 x 16_heads x 2 x 2048 x 2048 x 256 = 0.344 TFLOPs
Score*V: 10 x 16_heads x 2 x 2048 x 2048 x 256 = 0.344 TFLOPs
Subtotal attention scores: 0.687 TFLOPs

Note: T^2 is only 6.5% of total at 2K context (vs 52.7% at 32K).
```

#### B.3.4 MoE Experts (40 layers, 8 active per token)

```
Per expert per token: 2 x (512x2048 + 512x2048 + 2048x512) = 6,291,456 FLOPs
8 experts per token:  8 x 6,291,456 = 50,331,648 FLOPs
Per layer (T=2048):   2048 x 50,331,648 = 103.08 GFLOPs
40 layers:            4.123 TFLOPs
```

#### B.3.5 Shared Experts (40 layers)

```
Per layer: 2048 x 2 x 3 x 512 x 2048 = 12.88 GFLOPs
40 layers: 0.515 TFLOPs
```

#### B.3.6 Total Prefill

```
Linear projections:     4.124 TFLOPs
Full attn projections:  1.117 TFLOPs
Attention scores (T^2): 0.687 TFLOPs
MoE experts:            4.123 TFLOPs
Shared experts:         0.515 TFLOPs
─────────────────────────────────────
TOTAL PREFILL:         10.57 TFLOPs
```

#### B.3.7 Prefill Arithmetic Intensity

```
Total bytes loaded = ~22.135 GB (full model; E_union(2048) ~ 256 = all experts; skill-verified GGUF file size)

AI_prefill = 10.57 x 10^12 / (22,135 x 10^6) = 478 FLOP/byte

AI_prefill (478) > Ridge (444) -> COMPUTE-BOUND (barely)
```

#### B.3.8 Cold TTFT

```
@ 135 GB/s peak:
  Prefill time = max(compute_time, BW_time)
    compute_time = 10.57 TFLOPs / 60 TFLOPs/s = 176 ms
    BW_time      = 22,135 MB / 135,000 MB/s    = 164 ms
    Prefill time = max(176, 164) = 176 ms  (COMPUTE-BOUND, AI=478 > ridge=444)
  First decode  = 2,728.62 MB / 135,000 MB/s = 20.21 ms
  TTFT_cold     = 176 + 19.3 = 195 ms

@ 105 GB/s measured:
  Prefill time = max(compute_time, BW_time)
    compute_time = 176 ms (unchanged)
    BW_time      = 22,135 MB / 105,000 MB/s = 211 ms
    Prefill time = max(176, 211) = 211 ms  (BW-BOUND! AI=478 < ridge_eff=571)
  First decode  = 2,728.62 MB / 105,000 MB/s = 25.99 ms
  TTFT_cold     = 211 + 24.8 = 236 ms

Target (80% of measured) = 236 / 0.80 = 295 ms
```

### B.4 Warm Prefix TTFT (Radix, 1024 tokens cached)

```
Only 1024 NEW tokens processed. Prefix KV already in memory.

Compute (1024 new tokens):
  Linear projections: 4.124 x (1024/2048) = 2.062 TFLOPs
  Full attn projections: 1.117 x (1024/2048) = 0.559 TFLOPs
  Attention T^2: Q(1024) x K(2048):
    10 x 16 x 2 x 1024 x 2048 x 256 x 2 = 0.344 TFLOPs
  MoE: 4.123 x (1024/2048) = 2.062 TFLOPs
  Shared: 0.515 x (1024/2048) = 0.258 TFLOPs
  Total warm compute: 5.28 TFLOPs

BW: Full model still loaded once = 22,135 MB

@ 135 GB/s peak:
  compute_time = 5.28 / 60 = 88 ms
  BW_time      = 22,135 / 135,000 = 164 ms
  Warm prefill = max(88, 164) = 164 ms  (BANDWIDTH-BOUND)
  First decode = 19.3 ms
  TTFT_warm    = 164 + 19.3 = 183 ms

@ 105 GB/s measured:
  compute_time = 88 ms (unchanged)
  BW_time      = 22,135 / 105,000 = 211 ms
  Warm prefill = max(88, 211) = 211 ms  (BANDWIDTH-BOUND)
  First decode = 24.8 ms
  TTFT_warm    = 211 + 24.8 = 236 ms

**Radix cache TTFT benefit**:
  @ 135 peak:   cold 195 ms → warm 183 ms = 6.2% reduction
  @ 105 measured: cold 236 ms → warm 236 ms = 0% reduction (BOTH BW-BOUND!)

Target (80% of measured) = 236 / 0.80 = 295 ms
```

### B.5 MTP Speedup Derivation (k=2, Q4_0 draft)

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
  Draft GGUF (1 GDN layer + own Q4_0 LM head, dense FFN): 477.0 MB
  KV cache (10 FA layers, C=2112, shared from base): 43.3 MB
  Total: 520.3 MB

@ 135: Draft time = 2 × 520.3 / 135,000 = 7.71 ms
@ 105: Draft time = 2 × 520.3 / 105,000 = 9.91 ms
```

#### B.5.3 Verify Phase

```
Verify BW (v2 calibration):
  Non-expert weights (LM head + embedding + attn + routers + shared exp + norms): 2,077.19 MB
  E_union experts (23.3/layer): 23.3 × 72.88 = 1,698.10 MB
  KV cache (C=2112):        43.25 MB
  GDN state (30L):          63.00 MB
  Total verify:          3,881.55 MB

@ 135: Verify time = 3,881.55 / 135,000 = 28.75 ms
@ 105: Verify time = 3,881.55 / 105,000 = 36.97 ms
```

#### B.5.4 Speedup Calculation

```
Constant acceptance (measured, alpha=0.928):
  E[accepted] = 1 + 0.928 + 0.928^2 = 1 + 0.928 + 0.861 = 2.789 tokens

@ 135 GB/s peak:
  MTP cycle = 7.71 + 28.75 = 36.46 ms
  Baseline equivalent = 2.789 × 20.21 ms = 56.36 ms
  Speedup = 56.36 / 36.46 = 1.55×
  Effective TPS = 2.789 / 0.03646 = 76.5 tok/s

@ 105 GB/s measured:
  MTP cycle = 9.91 + 36.97 = 46.88 ms
  Baseline equivalent = 2.789 × 25.99 ms = 72.49 ms
  Speedup = 72.49 / 46.88 = 1.55× (BW-independent!)
  Effective TPS = 2.789 / 0.04688 = 59.5 tok/s
  Target (80%) = 59.5 × 0.80 = 47.6 tok/s
```

### B.6 Memory Capacity

See §Memory Footprint (single-table policy). Numbers there are derived from
skill `llm-roofline-analyzer` Step 4 paged KV pool + GDN slot pool formulas
with knobs C=1, cushion=3, num_slots=8, MTP=on (FA_layers_eff=11), radix=on.
