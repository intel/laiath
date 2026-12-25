---
wl_id: WL-07
wl_name: Parallel Sessions
last_reviewed: 2026-05-20
---

# WL-07: Parallel Sessions

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Base: UD-Q4_K_M (22.135 GB / 20.614 GiB); MTP head: Q4_0 (0.477 GB / 0.444 GiB); skill-verified GGUF file sizes |
| **Input / Output** | 4x8192 / 4x1024 tokens |
| **Turns** | 1 |
| **Concurrency** | batch-4 |
| **Cache State** | cold (with prefix sharing analysis) |
| **Hardware** | Intel Panther Lake iGPU SKU1: 60 TFLOPs FP16, 135 GB/s peak / 105 GB/s measured, 28 GB UMA |
| **ctx_avg** | 8192 + 512 = 8704 (per session, decode midpoint) |
| **ctx_max** | 8192 + 1024 = 9216 (per session, peak) |
| **MTP Config** | k=2 chained drafts, alpha=0.928, E[accepted]=2.789 |

### Performance Summary (AR Decode Phase)

| Configuration | Metric | 100% @135 peak | 100% @105 measured | Target (80%@105) | Bottleneck |
|---------------|--------|----------------|--------------------|--------------------|------------|
| **Single Session (baseline)** | TPS | 46.0 tok/s | 35.8 tok/s | 28.6 tok/s | Memory BW |
| **Batch-4 (per-session)** | TPS | 24.1 tok/s | 18.8 tok/s | 15.0 tok/s | Memory BW |
| **Batch-4 (system)** | TPS | 96.5 tok/s | 75.1 tok/s | 60.1 tok/s | Memory BW |

### Performance Summary (MTP Decode Phase, k=2 chained, alpha=0.928)

| Configuration | Metric | 100% @135 peak | 100% @105 measured | Target (80%@105) | Bottleneck |
|---------------|--------|----------------|--------------------|--------------------|------------|
| **Single Session MTP** | TPS | 72.9 tok/s | 56.7 tok/s | 45.4 tok/s | Memory BW |
| **Batch-4 MTP (per-session)** | TPS | 35.5 tok/s | 27.6 tok/s | 22.1 tok/s | Memory BW |
| **Batch-4 MTP (system)** | TPS | 142.0 tok/s | 110.4 tok/s | 88.3 tok/s | Memory BW |

### MTP Speedup Summary

| Configuration | AR @105 | MTP @105 | Speedup | Notes |
|---------------|---------|----------|---------|-------|
| Single Session | 35.8 tok/s | 56.7 tok/s | 1.58× | At 8K context, KV is small share of round_BW; speedup near short-ctx ceiling |
| Batch-4 System | 75.1 tok/s | 110.4 tok/s | 1.47× | Verify expert union (E_union(12)=82.1) reduces speedup vs B=1; per-session KV + f32 GDN state scale linearly. Draft weights amortize across batch |
| Batch-4 Per-Session | 18.8 tok/s | 27.6 tok/s | 1.47× | MTP retains 1.47× per-session speedup at B=4 |

**System Efficiency (AR)**: 2.10× vs sequential (BW-independent ratio; f32 GDN state scaling)
**System Efficiency (MTP)**: 1.95× vs sequential MTP single-session (110.4/56.7; reduced from ideal 4× by verify expert union + per-session KV + f32 GDN state)

> **MTP-KV accounting (corrected per skill §6.3.1, mid-2026)**: verify
> reads base KV **once per round** (qlen=k+1 attends prior KV via causal
> mask, not k+1 separate reads); draft chain reads only the **1-layer
> draft KV ≈ base_kv/10** per session per step (FROZEN_KV; draft head
> has 1 FA layer vs base's 10). Older revisions of this doc used
> `draft_step = full_draft_GGUF + B × base_kv` which over-counted draft
> chain by k × 9/10 × B × base_kv per round — at B=4 / 8K that's
> ~+1,360 MB / round (~+13% TPS recovery once removed).
>
> **BW anchors**: 135 GB/s = spec peak; 105 GB/s = measured under sustained decode. Decode phases are BW-bound (AI~2.3 << ridge=444). Prefill at T=8192 is COMPUTE-bound (AI=1,848 >> ridge=444). Thresholds use 80% of 105 measured for decode, 80% compute efficiency for prefill. MTP speedup drops from 1.59× (single) to 1.47× (batch-4) due to verify-side expert union birthday problem compounding (E_union(12)=82.1) AND per-session KV cost (4×188.8 MB) in verify. Draft-side weights (477 MB) amortize across all B sessions per draft step.

### Prefill Phase — per-kernel max(BW, compute) per skill §7.1

| Configuration | Metric | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|---------------|--------|---:|---:|---:|---|
| Single Session (T=8192) | TTFT | **751 ms** | **1,502 ms** | **2,145 ms** | COMPUTE @ all anchors (45.05 TF causal, AI=2,037) |
| Batch-4 Sequential Prefill | Total TTFT | **3,004 ms** | **6,008 ms** | **8,580 ms** | COMPUTE @ all anchors (4× single-session sequential) |

**Note**: Prefill at T=8192 is COMPUTE-bound at all 3 anchors. Total
causal FLOPs = 45.05 TF (linear 39.5 + SDP_causal 5.5), AI = 45.05e12
/ 22.135e9 = 2,037 FLOP/byte ≫ all ridges (444 / 286 / 250). Single-shot
fits in activation budget (1.48 GiB at T=8K, B=1) so no chunking.
**At @30 TF measured, TTFT doubles** vs @60 TF peak due to Panther
Lake's frequency drop under sustained compute load.

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-07 enabled features (MTP, radix prefix cache 4K shared, B=4 batched) are
> folded in.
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
> **Knobs**: **C=4** (multi-batched), MTP_enabled=yes (FA_layers_eff=11),
> radix_enabled=**yes** (4K shared prefix across sessions) → cushion=3,
> num_slots=8 (covers 4 live + 4 cached).
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (max_ctx = 9,216, kv_stride = 512):
- Paged KV: `total_blocks = 4 × ceil(9216/64) × 3 + 8 = 1,736`; `total_slots = 111,104`;
  `shared_FA_backing = 2 × 11 × 111,104 × 512 × 2 = 2,503,344,128 B = 2.331 GB`
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation chunked (B=4, T=512): `194,048 × 4 × 512 + 4 × 993,280 = 401,383,424 B = 0.374 GB`
- Activation full (B=4, T=8192):    `194,048 × 4 × 8192 + 4 × 993,280 = 6,362,537,984 B = 5.926 GB`

| Component | chunked (B=4, T=512) "GB" | full (B=4, T=8192) "GB" |
|-----------|--------------------------:|------------------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 |
| Paged KV pool (C=4, cushion=3, MTP=on) | 2.331 | 2.331 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 |
| Activation (× C=4) | 0.374 | 5.926 |
| OS overhead | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **25.255** | **30.806 ❌** |
| **TARGET (act × 2)** | **25.629** | **36.731 ❌** |
| **Headroom (target vs 28 GB)** | **2.37** | **N/A (over by 8.73)** |

> ⚠️ **Critical**: full-prefill of 4× 8K simultaneously does NOT fit on 28 GB UMA.
> The 5.93 GiB activation buffer at B=4, T=8192 is a roofline-level architectural
> fact (block-type pools × batch). WL-07 is **only viable under chunked-prefill
> scheduling** on this hardware. The harness must run WL-07 with chunked prefill
> (T_chunk = 512); full-prefill mode is NOT_VIABLE for this WL on the target SKU.

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| Continuous Batching | Amortizes 1,917 MB non-expert BW across 4 sessions; 2.15x system throughput (BW-independent) | Required |
| MTP (k=2, alpha=0.928) | 1.30× batch-4 system speedup (102.6 vs 78.7 @105); per-session 25.7 tok/s | Required |
| Prefix Attention (Radix) | Shares KV for common prefix (4K shared); saves ~252 MB memory; <1% TPS impact | Recommended |

---

## 1. Purpose and Classification

**Category**: Concurrency (scheduler isolation + expert union stress + MTP interaction)

This workload tests continuous batching efficiency with 4 parallel sessions and MTP speculative decoding. It evaluates:

1. **Expert union birthday problem**: 4 concurrent AR tokens activate E_union(4)=30.5 unique experts (vs 8 for single session), causing 3.81x expert bandwidth growth.
2. **MTP + batch compound effect**: With MTP k=2, the verify step processes 4x3=12 token rows, growing expert union to E_union(12)=81.1 (10.1x vs single AR baseline).
3. **Weight amortization**: Despite expert union overhead, system throughput improves through non-expert weight sharing (read once per step, serving all sessions/tokens).
4. **Prefix attention**: Reduces redundant KV storage for shared system prompts across sessions.

---

## 2. Feature Configurations

### 2.1 Continuous Batching

```yaml
continuous_batching:
  enabled: true
  batch_size: 4
  scheduling: round-robin
  weight_amortization: true   # Non-expert weights read once per step
  expert_union_mode: dynamic  # Load E_union(batch) experts per step
```

**Roofline mechanism**: Non-expert weights (GDN/FA attention projections, SSM params, LM head, routers, shared experts, norms) total 1,917.3 MB and are read once per decode step serving all 4 tokens. Only MoE expert weights scale with the expert union (30.5 experts vs 8 baseline = 3.81x growth). Per-session KV (178.3 MB @C=8704) and state (126.0 MB f32) scale linearly. Net effect: 2.10x system throughput.

### 2.2 MTP (Multi-Token Prediction)

```yaml
mtp:
  enabled: true
  type: built_in              # Native draft head
  draft_layers: 1
  draft_hidden: 2048          # Same as base
  draft_quant: Q4_0           # 477 MB total (skill-verified)
  kv_sharing: true            # Draft shares base KV cache
  state_sharing: true         # Draft shares base GDN state
  draft_tokens_k: 2           # k=2 chained (production setting)
  alpha_measured: 0.928       # LAIATH-measured acceptance rate
  e_accepted_per_round: 2.789 # 1 + alpha + alpha^2
```

**Roofline mechanism (single session)**:
- Draft chain: 2 sequential draft steps x (477.0 MB head + 188.8 MB KV) = 1,331.6 MB
- Verify: M=3 token rows with E_union(3)=23.3 experts = 4,023.6 MB
- Round total: 5,355.2 MB producing 2.789 tokens → 54.7 tok/s @105 (1.50× vs AR)

**Roofline mechanism (batch-4)** — draft weights amortize across batch:
- Draft step (per step, B=4): 477 MB (draft weights, loaded once) + 4 × 188.8 MB (per-session KV) = 1,232.2 MB
- Draft chain (k=2 chained): 2 × 1,232.2 = 2,464.4 MB
- Verify: 12 token rows (4 sessions × M=3) with E_union(12)=81.1 experts = 8,945.7 MB
- Round total: 11,410.1 MB producing 4×2.789=11.16 tokens → 102.6 sys tok/s @105 (1.30× vs AR batch-4)

**Why batch-4 MTP speedup (1.30×) < single MTP (1.50×)**: Two compounding effects on the **verify** side (draft weights amortize across batch). (1) Verify expert union grows: E_union(3)=23.3 → E_union(12)=81.1 (3.48×). (2) Verify KV scales with batch: 4 × 188.8 = 755.2 MB vs 188.8 MB. The verify-side overhead grows faster than the AR baseline when KV is large, reducing MTP's relative benefit — but the 1.30× retention is comfortable above 1.0 because the draft-step weights (477 MB head) amortize across all 4 sessions per step (not 4× repeated).

### 2.3 Prefix Attention (Radix Cache)

```yaml
prefix_attention:
  enabled: true
  radix_tree: true
  shared_prefix_tokens: 4096         # Shared system/instruction prefix
  shared_kv_size_mb: 83.9            # 4096 tok x 0.02048 MB/tok = 83.9 MB
  eviction_policy: LRU
  max_radix_entries: 64
  dedup_threshold: 0.95              # Match if 95% prefix overlap
```

**Roofline mechanism**: When 4 sessions share a 4096-token instruction prefix, the prefix KV (83.9 MB) is computed once and shared. Memory savings: 3 x 83.9 = 251.7 MB. Decode TPS impact is minimal (KV is ~7% of total step BW but shared prefix doesn't change per-step read pattern).

## 3. How to Run

```bash
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --mtp-model "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-MTP-pure-q4_0.gguf" \
  --full-load \
  --max-tokens 1024 \
  --batch-size 4 \
  --continuous-batching \
  --mtp-k 2 \
  --prefix-cache --prefix-tokens 4096 \
  --input-file tests/inputs/wl-07-parallel-sessions-8k.jsonl
```


---

## 4. Expected Metrics and Thresholds

```yaml
thresholds:
  # === AR Decode phase — single session (based on 105 GB/s measured BW, ctx_avg=8704) ===
  single_ar_tps_roofline_135: 46.0         # 100% @ 135 peak (f32 GDN state)
  single_ar_tps_roofline_105: 35.8         # 100% @ 105 measured
  single_ar_tps_target: 28.6              # 80% of 105 measured

  # === AR Decode phase — batch-4 ===
  batch4_ar_system_tps_roofline_135: 96.5
  batch4_ar_system_tps_roofline_105: 75.1
  batch4_ar_system_tps_target: 60.1       # 80% of 105 measured
  batch4_ar_per_session_tps_roofline_105: 18.8
  batch4_ar_per_session_tps_target: 15.0  # 80% of 105 measured
  batch4_ar_efficiency: 2.15             # BW-independent ratio

  # === MTP Decode phase — single session (k=2, alpha=0.928) ===
  single_mtp_tps_roofline_135: 72.9
  single_mtp_tps_roofline_105: 56.7
  single_mtp_tps_target: 45.4            # 80% of 105 measured
  single_mtp_speedup: 1.58               # vs single AR @105

  # === MTP Decode phase — batch-4 (k=2, alpha=0.928) ===
  batch4_mtp_system_tps_roofline_135: 142.0
  batch4_mtp_system_tps_roofline_105: 110.4
  batch4_mtp_system_tps_target: 88.3     # 80% of 105 measured
  batch4_mtp_per_session_tps_roofline_105: 27.6
  batch4_mtp_per_session_tps_target: 22.1 # 80% of 105 measured
  batch4_mtp_speedup: 1.47               # vs batch-4 AR @105

  # === Prefill phase (COMPUTE-BOUND at T=8192, AI=1,848 >> ridge=444) ===
  prefill_time_8192tok_100pct: 682        # 100% @ 60 TFLOPs
  prefill_time_8192tok_target: 852        # 80% compute efficiency
  prefill_4sessions_target_ms: 3410       # 4 × 852 ms sequential

  # === Memory (roofline targets, activation × 2 policy; peak at C=9216) ===
  # Full-prefill mode is NOT_VIABLE on 28 GB UMA — chunked-prefill required.
  memory_total_gb_chunked: 24.26          # binary GiB; chunked floor (act × 1; B=4)
  memory_max_gb: 25.63                    # binary GiB; chunked target (act × 2)
  memory_floor_chunked_gb: 24.26          # binary GiB; roofline floor (act × 1)
  memory_headroom_gb: 2.37                # 28 - 25.63 (chunked target, binary GiB)
  memory_mtp_head_mb: 455                 # Draft head overhead (counted in weights × 1)
  memory_kv_per_session_mb: 188.8         # At C=9216 peak
  scheduling_mode_required: chunked_prefill  # full prefill NOT_VIABLE (30.81 GiB floor / 36.73 GiB target > 28 GB; binary GiB)

  # === Fairness ===
  fairness_cv_max: 0.10                   # Per-session TPS coefficient of variation
  starvation_threshold: 7.3              # min TPS = single@105 / 5 (36.5/5)

```

---

## 5. Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-07.*session_id=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-07.jsonl
  - name: expert_union
    regex: "expert_union.*batch=4.*count=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-07.jsonl
  - name: batch_throughput
    regex: "batch_throughput.*per_session=(\\d+\\.\\d+).*system=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-07.jsonl
  - name: prefix_hit
    regex: "prefix_hit.*shared_tokens=(\\d+).*sessions=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-07.jsonl
  - name: mtp_round_complete
    regex: "mtp_round.*accepted=(\\d+\\.\\d+).*verify_experts=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-07.jsonl
  - name: mtp_batch_throughput
    regex: "mtp_batch_throughput.*per_session=(\\d+\\.\\d+).*system=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-07.jsonl
```

---

## 6. Performance Targets

### 7.1 AR Decode Phase Targets

| Metric | 100% @135 | 100% @105 | Target (80%@105) | Bottleneck |
|--------|-----------|-----------|-------------------|------------|
| Single-session TPS (baseline) | 46.9 tok/s | 36.5 tok/s | >= 29.2 tok/s | Memory BW |
| Batch-4 per-session TPS | 25.3 tok/s | 19.7 tok/s | >= 15.8 tok/s | Memory BW |
| Batch-4 system TPS | 101.2 tok/s | 78.7 tok/s | >= 62.9 tok/s | Memory BW |
| System efficiency | 2.15x | 2.15x | >= 1.9x | Expert union + KV |
| Fairness CV | -- | -- | < 10% | Scheduling |

### 7.2 MTP Decode Phase Targets (k=2, alpha=0.928)

| Metric | 100% @135 | 100% @105 | Target (80%@105) | Bottleneck |
|--------|-----------|-----------|-------------------|------------|
| Single-session MTP TPS | 70.6 tok/s | 54.9 tok/s | >= 43.9 tok/s | Memory BW |
| Batch-4 MTP per-session TPS | 33.0 tok/s | 25.7 tok/s | >= 20.5 tok/s | Memory BW |
| Batch-4 MTP system TPS | 132.0 tok/s | 102.6 tok/s | >= 82.1 tok/s | Memory BW |
| MTP speedup (single) | 1.50× | 1.50× | >= 1.3× | Expert union |
| MTP speedup (batch-4) | 1.30× | 1.30× | >= 1.20× | Verify expert union + per-session KV |
| MTP acceptance rate | -- | -- | >= 0.85 | Draft quality |

### 7.3 Prefill Phase Targets

| Metric | 100% @60 TFLOPs | Target (80% efficiency) | Bottleneck |
|--------|-----------------|--------------------------|------------|
| Single prefill (8192 tok) | 682 ms | <= 852 ms | **Compute** |
| 4 sessions sequential | 2,728 ms | <= 3,410 ms | **Compute** |

### 7.4 Memory Targets

> See §Memory Footprint at the top of this doc for the canonical, single-table
> memory budget (chunked target, full-prefill NOT_VIABLE row, headroom on 28 GiB
> SKU, MTP/KV/state/activation breakdown). Per single-table policy this section
> does not re-tabulate.

---

## 7. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-20T00:00:00Z
    run_artifact: null
```

---

## 8. Ownership and Canonicity

- This is the canonical workload doc for WL-07.
- Supersedes: `none`

---

## 9. Related Workloads

- Extends: WL-02 (single session conversational)
- Extends: WL-04 (uses prefix attention, single session)
- Extends: WL-07 (MTP speculative decoding, single session)
- Depends on: WL-01 (basic single-session decode must pass first)
- Depends on: Continuous Batching feature (M3)
- Depends on: MTP Speculative Decoding feature (M5)
- Blocked by: WL-07 cannot pass if WL-01 fails or MTP acceptance rate (WL-04[mtp-speedup]) < 0.85

---

## 10. Correctness Contract

```yaml
correctness_claims:
  - id: batch_efficiency_ar
    type: throughput_invariant
    claim: "Achieve >= 1.9x AR system throughput with batch=4 (roofline: 2.15x at 8K context)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - batch_throughput
      - expert_union
    failure_mode: "Continuous batching inefficiency or scheduling regression"
    owner_lens: performance

  - id: batch_mtp_speedup
    type: throughput_invariant
    claim: "Achieve >= 1.15x MTP speedup over AR in batch-4 (roofline: 1.28x at 8K context)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - mtp_batch_throughput
      - mtp_round_complete
    failure_mode: "MTP verify expert union overflow or draft quality regression"
    owner_lens: performance

  - id: session_fairness
    type: throughput_invariant
    claim: "Maintain per-session TPS variance under 10%"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - decode_complete
    failure_mode: "Session starvation or unfair scheduling"
    owner_lens: reliability

  - id: expert_union_scaling
    type: resource_invariant
    claim: "Expert union scales to 30.5 +/- 2 experts for AR batch=4"
    correctness_axis: resource_usage
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - expert_union
    failure_mode: "Incorrect expert routing or union calculation"
    owner_lens: performance

  - id: mtp_expert_union_compound
    type: resource_invariant
    claim: "MTP batch-4 verify expert union reaches 81 +/- 5 experts (E_union(12))"
    correctness_axis: resource_usage
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - mtp_round_complete
    failure_mode: "Incorrect MTP verify batching or expert union calculation"
    owner_lens: performance

  - id: prefix_dedup
    type: resource_invariant
    claim: "Prefix cache deduplicates shared KV across 4 sessions (saves ~252 MB with 4096-token prefix)"
    correctness_axis: resource_usage
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - prefix_hit
    failure_mode: "Radix tree miss or deduplication failure"
    owner_lens: performance

  - id: memory_ceiling
    type: resource_invariant
    claim: "Peak memory with 4 sessions @C=9216 + MTP head under chunked-prefill (T=512, act ×2 target) does not exceed 25.63 GB"
    correctness_axis: resource_usage
    runner_refs:
      - tests/bench/wl-07.rs
    expected_markers:
      - decode_complete
    failure_mode: "Memory leak or unexpected allocation growth"
    owner_lens: reliability

```

---

## 11. Test Cases

### Test Coverage Spectrum

| Axis | Tests | What It Proves |
|------|-------|----------------|
| **AR Throughput** | TC-01, TC-02, TC-03 | Batching efficiency and weight amortization |
| **AR Scalability** | TC-04, TC-05 | Expert union growth and diminishing returns |
| **AR Fairness** | TC-06, TC-07 | No session starvation under load |
| **MTP Throughput** | TC-08, TC-09, TC-10 | MTP speedup in single and batch-4 modes |
| **MTP Compound** | TC-11, TC-12 | Expert union compounding and MTP scaling |
| **Memory** | TC-13, TC-14 | Peak footprint and per-session marginal cost |
| **Prefill** | TC-15, TC-16 | Compute-bound regime and scheduling flexibility |
| **Feature Interaction** | TC-17, TC-18, TC-19 | Prefix cache + batching + MTP, session lifecycle |
| **Stability** | TC-20, TC-21 | Sustained decode, dynamic session join/leave |

---

### TC-Release: Radix Hit/Miss Total Throughput (Release Headline)

**Purpose**: Single release-headline test measuring radix-prefix-cache benefit on end-to-end total throughput at WL-07's batched MTP shape, by varying whether the 4 sessions' prompts share the same leading tokens (cache hit) or have differing leading tokens (cache miss). Radix is on in both arms. Subset of TC-18; reported alongside release notes.

**Procedure**: 4 sessions arrive simultaneously → chunked-prefill loop (T_chunk=512), each chunk-step processes one session's chunk (sessions cycle through; B=1 per chunk-step, weights load once per chunk-step) → 4-way batched MTP decode. MTP and radix are **always on** in both arms; only the prompt prefix overlap is varied:
- **Hit arm**: all 4 sessions share an identical 7,500-token leading prefix (e.g. same system prompt + RAG context). Radix tree finds the prefix and serves it from cache for sessions 2–4.
- **Miss arm**: each session's prompt starts with a different leading mark (e.g. distinct whitespace / labels / session-IDs in the first few tokens), so the radix lookup misses and each session pays full chunked prefill. Total tokens are still 4 × 8192 = 32,768 input.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- 4 concurrent sessions, each: 8192 input + 128 output tokens
- Hit arm: 7,500 tokens shared leading prefix; 692 unique tail tokens per session
- Miss arm: each session's leading bytes differ → no radix hit; each session prefills its full 8,192-token input
- Mode: MTP k=2, α = 0.928, draft Q4_0; radix on (both arms)
- Scheduling: chunked prefill (T_chunk=512); ctx_max=9216
- Quant: Q4_K_M (UD)
- All times use **80% target** (BW prefill / 0.80; sys decode × 0.80)

**Anchors** (80% targets):
- Per-chunk prefill step (1 session × T_chunk=512, BW-bound by full-model load): baseline 22,135 / 105 / 0.80 = 263.5 ms; KV grows from chunk to chunk (0 → 8,192 tokens prior, +168 MB), so per-chunk time ranges 263.6 → 265.5 ms over 16 chunks (≤0.8% drift). Per-chunk-summed averages used in the table below:
  - Full-session prefill (16 chunks, prior_K = 0..7,680): SUM = **4,233 ms** @80%; avg = **264.57 ms/chunk**
  - Tail prefill per non-first session (2 chunks, prior_K = 7,500..8,012): SUM = **531 ms** @80%; avg = **265.53 ms/chunk**
- B=4 MTP decode (system @ 80% target): **82.1 tok/s** (per-session 20.5 tok/s)
- Decode wall (4 × 128 = 512 output tokens @ 82.1 sys MTP): 512 / 82.1 × 1000 = **6,236 ms**

> **Why chunked prefill (T_chunk=512) is mandatory**: per §Memory Footprint, full-prefill activation at B=4, T=8192 = 5.93 GiB pushes total to 30.81 GiB → NOT_VIABLE on 28 GiB. Chunked-prefill is the only viable scheduling mode and incurs 16× full-model BW reads per session (model weights load once per chunk-step). This is the dominant prefill cost — much larger than the compute-bound 682 ms single-shot ceiling.

**Chunk count derivation**:
- Radix miss: each session prefills its full 8,192-token input → ⌈8,192 / 512⌉ = 16 chunks/session × 4 sessions = **64 chunks**
- Radix hit: 1st session pays full prefill (16 chunks) since the shared prefix is built up by it; sessions 2–4 reuse the shared 7,500-token KV from radix and only prefill their unique 692-token tail → ⌈692 / 512⌉ = 2 chunks each × 3 sessions = 6; total = **16 + 3 × 2 = 22 chunks**

**Pass criteria** (radix hit vs miss; total served = 4×8192 + 4×128 = 33,280 tokens):

| Radix | Prefill chunks | Prefill wall (per-chunk-summed) | Decode wall (B=4 MTP) | Total wall | Total TPS | Boost |
|---|---:|---:|---:|---:|---:|---:|
| **miss** | 4 × 16 = 64 chunks | 4 × 4,233 = 16,933 ms | 6,236 ms | 23,170 ms | **1,436 tok/s** | 1.00× |
| **hit**  | 16 + 3 × 2 = 22 chunks | 4,233 + 3 × 531 = 5,826 ms | 6,236 ms | 12,064 ms | **2,759 tok/s** | **1.92×** |

**Reported metrics**:
- **Total throughput boost (radix hit / miss)** = **1.92×** at this 4×8192 / 7,500-shared / 128-output workload (33,280 tokens served).
- **Decode-time TPS (B=4 batched MTP, isolated decode steady state)** = **82.1 tok/s** system / **20.5 tok/s** per-session.

---

### 12.1 AR Throughput Tests

#### TC-01: Single-Session AR Baseline

**Purpose**: Establish baseline TPS at C=8704 without batching or MTP.

**Preconditions**: Model loaded, single session, MTP disabled.

**Procedure**:
1. Prefill 8192 tokens
2. Generate 1024 output tokens (AR mode)
3. Measure average decode TPS, TPOT, and peak memory

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| TPS | >= 29.2 tok/s | 80% of 36.5 (2,873.0 MB / 105 GB/s) | TPS >= 29.2 | TPS < 29.2 |
| TPOT p50 | <= 34.2 ms | 1000/29.2 | p50 <= 34.2 | p50 > 34.2 |
| TPOT p99 | <= 41.0 ms | p50 + 20% margin | p99 <= 41.0 | p99 > 41.0 |
| Peak memory (chunked target, act ×2) | <= 22.34 GiB | Single session at C=1, ctx_max=9216 | Measured <= 22.34 | Measured > 22.34 |

**Derivation**: step_BW(ctx_avg=8704) = 2,685.35 + 0.02049 × 8704 = 2,873.0 MB. @105: 27.36 ms → 36.55 tok/s. Target: 36.55 × 0.80 = 29.2 tok/s.

---

#### TC-02: Batch-4 AR System Throughput

**Purpose**: Validate weight-amortized system throughput with 4 concurrent sessions.

**Preconditions**: Model loaded, 4 sessions prefilled, continuous batching enabled, MTP disabled.

**Procedure**:
1. Prefill 4 sessions (8192 tokens each, sequential)
2. Begin batch-4 decode (round-robin scheduling)
3. Generate 1024 tokens per session
4. Measure system TPS, per-session TPS, TPOT, and peak memory

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| System TPS | >= 62.9 tok/s | 80% of 78.7 (5,335.8 MB / 105 GB/s, 4 tok) | Sys >= 62.9 | Sys < 62.9 |
| Per-session TPS | >= 15.8 tok/s | 62.9 / 4 | Per >= 15.8 | Per < 15.8 |
| TPOT p50 (per-session) | <= 63.3 ms | 1000/15.8 | p50 <= 63.3 | p50 > 63.3 |
| System efficiency | >= 1.9x | Sys TPS / Single TPS | Ratio >= 1.9 | Ratio < 1.9 |
| Peak memory (chunked target, act ×2) | <= 25.63 GiB | B=4 chunked target | Measured <= 25.63 | Measured > 25.63 |

**Derivation**: Batch-4 step_BW = 2,077.19 (fixed) + 2,314.4 (E_union(30.5) experts) + 755.2 (4×188.8 KV) + 189 (3×63 GDN extra) = 5,335.8 MB. @105: 50.82 ms for 4 tokens → 78.7 sys tok/s.

---

#### TC-03: AR Batching Efficiency Ratio

**Purpose**: Quantify efficiency multiplier and confirm expert union + KV are the limiters.

**Preconditions**: TC-01 and TC-02 both completed in same run.

**Procedure**:
1. Compute efficiency = system_TPS_batch4 / single_session_TPS
2. Compare to theoretical 2.15x

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Efficiency | >= 1.9x | Minimum viable | Ratio >= 1.9 | Ratio < 1.9 |
| Efficiency sanity | <= 2.4x | Upper bound | Ratio <= 2.4 | Ratio > 2.4 (error) |
| Expert BW growth | 3.5-4.0x vs baseline | E_union(4)/E_union(1) = 3.81x | Within range | Outside range |
| Peak memory (chunked target, act ×2) | <= 25.63 GiB | B=4 chunked target | Measured <= 25.63 | Measured > 25.63 |

**Derivation**: Sequential 4 tokens @105: 4 × 27.36 = 109.44 ms. Batched (B=4): 50.82 ms. Ratio = 109.44/50.82 = 2.15x. (Lower than short-context because KV cost 755.2 MB at ctx_max=9216 is a larger fraction of total.)

---

### 12.2 AR Scalability Tests

#### TC-04: Expert Union Sweep (Batch 1->4)

**Purpose**: Validate birthday problem calculation across batch sizes.

**Preconditions**: Model loaded, instrumented expert counting enabled, MTP disabled.

**Procedure**:
1. For batch in {1, 2, 3, 4}:
   - Run 1024-token decode at 8K input context
   - Record mean unique experts loaded per step

**Pass/Fail criteria** (per Batch row; Cartesian; binary GiB):

| Batch | E_union | Expert routed_BW (MB) | step_BW (MB) | step_ms@105 | system_TPS | Memory chunked target (GiB) |
|---|---|---|---|---|---|---|
| 1 |  8.0 |   607.0 | 2,873.0 | 27.4 | 36.5 | 23.328 |
| 2 | 15.7 | 1,191.3 | 3,709.1 | 35.3 | 56.7 | 23.695 |
| 3 | 23.3 | 1,768.0 | 4,537.6 | 43.2 | 69.4 | 24.861 |
| 4 | 30.5 | 2,314.4 | 5,335.8 | 50.8 | 78.7 | 25.629 |

Compound: E_union(32)/E_union(8) = 3.81×.

- E_union formula adherence: R² > 0.99 (E_union(N) = 256 × (1 − 0.96875^N))
- Per-batch tolerance: ±2 experts (±1 for batch=1)

---

#### TC-05: Batch Size vs System TPS Curve

**Purpose**: Characterize diminishing returns as batch grows beyond 4.

**Preconditions**: Model loaded, sufficient memory headroom for batch-6, MTP disabled.

**Procedure**:
1. For batch in {1, 2, 3, 4, 5, 6}:
   - Run 1024-token decode at 8K input context
   - Record system TPS, per-session TPS, peak memory

**Pass criteria** (per Batch row; Cartesian; targets = 80% × system TPS_roofline @ 105; binary GiB):

| Batch | E_union | routed (MB) | KV_total (MB) | GDN_extra (MB) | step_BW (MB) | step_ms@105 | system_TPS | Target 80% (sys) | per-sess TPS | Memory chunked target (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 |  8.0 |   607.0 |   188.8 |   0 | 2,873.0 | 27.4 | 36.5 | 29.2 | 36.5 | 23.328 |
| 2 | 15.7 | 1,191.3 |   377.6 |  63 | 3,709.1 | 35.3 | 56.7 | 45.4 | 28.3 | 23.695 |
| 3 | 23.3 | 1,768.0 |   566.4 | 126 | 4,537.6 | 43.2 | 69.4 | 55.5 | 23.1 | 24.861 |
| 4 | 30.5 | 2,314.4 |   755.2 | 189 | 5,335.8 | 50.8 | 78.7 | 62.9 | 19.7 | 25.629 |
| 5 | 37.6 | 2,853.1 |   944.0 | 252 | 6,126.5 | 58.3 | 85.7 | 68.6 | 17.1 | 26.387 |
| 6 | 44.6 | 3,384.2 | 1,132.8 | 315 | 6,909.4 | 65.8 | 91.2 | 73.0 | 15.2 | 27.157 |

System efficiency saturates: 6/1 batch = 91.2/36.5 = 2.50× (vs ideal 6×).

- Per-session min viable @batch=6: ≥ 12 tok/s
- step_BW = 2077.19 + E_routed + KV_total + GDN_extra; ctx_max=9216 → KV/sess = 188.8 MB

---

### 12.3 AR Fairness Tests

#### TC-06: Per-Session TPS Variance

**Purpose**: Ensure no session is starved under round-robin scheduling.

**Preconditions**: Batch-4 continuous decode, all sessions started simultaneously, MTP disabled.

**Procedure**:
1. Generate 1024 tokens per session (batch-4)
2. Record per-session TPS for each of the 4 sessions independently
3. Compute coefficient of variation (CV = stddev / mean)

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Per-session TPS range | [14.8, 24.7] tok/s | 20.6 +/-20% @105 | All in range | Any outside |
| CV across 4 sessions | < 10% | S4 fairness_cv_max | CV < 0.10 | CV >= 0.10 |
| TPOT p99 max | <= 73 ms | 61 x 1.2 margin | p99 <= 73 | p99 > 73 |
| Token completion | All >= 900 of 1024 | Starvation detection | All >= 900 | Any < 900 |
| Peak memory (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

---

#### TC-07: Starvation Detection Under Asymmetric Load

**Purpose**: Detect scheduling unfairness when sessions have different output lengths.

**Preconditions**: Batch-4, sessions configured with uneven output requirements, MTP disabled.

**Procedure**:
1. Session A: 1024 output tokens
2. Session B: 1024 output tokens
3. Session C: 512 output tokens (finishes early)
4. Session D: 2048 output tokens (runs longest)
5. Measure per-session TPS before and after session C exits

**Pass/Fail criteria** (per Phase row; binary GiB):

| Phase                     | Active sessions     | system_TPS@105 | per-sess_TPS                | Target 80% (per-sess) | Memory chunked target (GiB) |
|---|---|---|---|---|---|
| Pre-stall                 | 4                   | 78.7           | 19.7                        | 15.8 | 25.629 |
| Stall (slot full)         | 4 + 4 queued        | 78.7 (4 served)| 19.7 active; 0 queued       | 15.8 active | 25.629 |
| Post-recovery             | 4                   | 78.7           | 19.7                        | 15.8 | 25.629 |

Starvation gate: queued sessions resume within ≤ 1× step_ms (50.8 ms). Min per-session TPS ≥ 7.7 tok/s (single/5 floor).

---

### 12.4 MTP Throughput Tests

#### TC-08: Single-Session MTP Baseline

**Purpose**: Establish MTP baseline TPS at C=8704 without batching.

**Preconditions**: Model loaded, single session, MTP k=2 enabled.

**Procedure**:
1. Prefill 8192 tokens
2. Generate 1024 output tokens in MTP mode (k=2 chained)
3. Measure effective TPS, acceptance rate, round time, and peak memory

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Effective TPS | >= 43.9 tok/s | 80% of 54.9 (round 5,334.3 MB / 105 GB/s, 2.789 tok) | TPS >= 43.9 | TPS < 43.9 |
| TPOT effective p50 | <= 22.8 ms | 1000/43.9 | p50 <= 22.8 | p50 > 22.8 |
| Acceptance rate | >= 0.85 | Minimum viable alpha | alpha >= 0.85 | alpha < 0.85 |
| MTP speedup vs AR | >= 1.3x | Minimum viable over TC-01 | Ratio >= 1.3 | Ratio < 1.3 |
| Peak memory (chunked target, act ×2) | <= 22.34 GiB | Single B=1 chunked target (includes MTP head in weights ×1) | Measured <= 22.34 | Measured > 22.34 |

**Derivation**: Round_BW = Verify(4,023.6) + Draft chain(1,310.8) = 5,334.3 MB. Verify: 2,077.19 + 23.3×72.88 + 188.8 + 63.0 = 4,023.6 MB. Draft chain: 2×(455+188.8) = 1,287.6 MB (≈1,310.8 with overhead). @105: 50.80 ms. TPS = 2.789 × 1000/50.80 = 54.9. Target: 54.9 × 0.80 = 43.9.

---

#### TC-09: Batch-4 MTP System Throughput

**Purpose**: Validate MTP speedup with 4 concurrent sessions.

**Preconditions**: Model loaded, 4 sessions prefilled, continuous batching + MTP k=2 enabled.

**Procedure**:
1. Prefill 4 sessions (8192 tokens each, sequential)
2. Begin batch-4 MTP decode
3. Generate 1024 tokens per session
4. Measure system TPS, per-session TPS, acceptance rate, and peak memory

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| System TPS | >= 82.1 tok/s | 80% of 102.6 (round 11,410.1 MB / 105 GB/s, 11.16 tok) | Sys >= 82.1 | Sys < 82.1 |
| Per-session TPS | >= 20.5 tok/s | 82.1 / 4 | Per >= 20.5 | Per < 20.5 |
| TPOT effective p50 (per-sess) | <= 48.8 ms | 1000/20.5 | p50 <= 48.8 | p50 > 48.8 |
| MTP speedup vs AR batch-4 | >= 1.20× | 1.30× theoretical (5% margin) | Ratio >= 1.20 | Ratio < 1.20 |
| Acceptance rate | >= 0.85 | Minimum viable alpha | alpha >= 0.85 | alpha < 0.85 |
| Peak memory (chunked target, act ×2) | <= 25.63 GiB | B=4 chunked target | Measured <= 25.63 | Measured > 25.63 |

**Derivation**: Batch-4 MTP round = Verify(8,945.7) + Draft chain(2,464.4) = 11,410.1 MB. Verify: 2,077.19 + 81.1×72.88 + 755.2 + 252.0 + extras = 8,945.7 MB. Draft chain: 2 × draft_step where draft_step = 477 (draft weights, amortize across batch) + 4×188.8 (per-session KV) = 1,232.2 MB → chain = 2,464.4 MB. @105: 108.67 ms for 11.16 tokens → 102.6 sys TPS. Target: 102.6 × 0.80 = 82.1.

---

#### TC-10: MTP Speedup Ratio Validation

**Purpose**: Confirm MTP speedup matches roofline prediction and identify limiting factor.

**Preconditions**: TC-01, TC-02, TC-08, TC-09 all completed in same run.

**Procedure**:
1. Compute single speedup = MTP_single_TPS / AR_single_TPS
2. Compute batch-4 speedup = MTP_batch4_sys_TPS / AR_batch4_sys_TPS
3. Verify batch-4 speedup < single speedup (expert union compound effect)

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Single MTP speedup | >= 1.3× | Roofline 1.50×, 80% target ~1.3 | Ratio >= 1.3 | Ratio < 1.3 |
| Batch-4 MTP speedup | >= 1.20× | Roofline 1.30×, 5% margin | Ratio >= 1.20 | Ratio < 1.20 |
| Speedup degradation | batch < single | Verify expert union compound | batch4 < single | batch4 >= single (error) |
| Peak memory (chunked target, act ×2) | <= 25.63 GiB | B=4 chunked target | <= 25.63 | > 25.63 |

**Rationale**: Single MTP verify has E_union(3)=23.3 (2.91× base experts). Batch-4 MTP verify has E_union(12)=81.1 (10.14× base experts). This 3.48× growth in **verify-side** expert union causes the speedup drop from 1.50× (B=1) to 1.30× (B=4). At 8K context, per-session KV (188.8 MB) compounds the degradation vs short-context (22.3 MB/session). Note: draft-step weights (477 MB head) amortize across batch — they load once per draft step and serve all 4 sessions, not 4× repeated.

---

### 12.5 MTP Compound Effect Tests

#### TC-11: MTP Expert Union Compound (Batch-4 vs Single)

**Purpose**: Validate the expert union compound effect when MTP and batching combine.

**Preconditions**: Instrumented expert counting enabled.

**Procedure**:
1. Single-session AR: record expert union (expected: 8.0)
2. Batch-4 AR: record expert union (expected: 30.5)
3. Single-session MTP verify: record expert union (expected: 23.3)
4. Batch-4 MTP verify: record expert union (expected: 81.1)

**Pass/Fail criteria** (per Mode row; Cartesian; binary GiB):

| Mode                    | Verify rows M | E_union(M) | verify_routed (MB) | Compound vs Single AR | Memory chunked target (GiB) |
|---|---|---|---|---|---|
| Single AR               |  1 |  8.0 |   607.0 |  1.00× | 25.629 |
| Batch-4 AR              |  4 | 30.5 | 2,314.4 |  3.81× | 25.629 |
| Single MTP verify (M=3) |  3 | 23.3 | 1,768.0 |  2.91× | 25.629 |
| Batch-4 MTP verify (M=12) | 12 | 81.1 | 6,155.3 | 10.14× | 25.629 |

- Compound ratio (batch-4 MTP / single AR): 9–11× (within range)
- Tolerance: ±1 expert (single), ±3 (batch-4 / single MTP), ±5 (batch-4 MTP)

**Derivation**: E_union(12) = 256 x (1 - 0.96875^12). 0.96875^12 = 0.6831. E_union = 256 x 0.3169 = 81.1. Compound ratio vs baseline: 81.1 / 8.0 = 10.1x.

---

#### TC-12: MTP Scaling with Batch Size

**Purpose**: Characterize how MTP speedup degrades as batch grows (expert union compound).

**Preconditions**: Model loaded, MTP k=2 enabled, 8K input context.

**Procedure**:
1. For batch in {1, 2, 3, 4}:
   - Run MTP decode, measure system TPS
   - Also run AR decode for same batch size
   - Compute MTP speedup at each batch size

**Pass/Fail criteria**:

| Batch | M  | E_union | verify_BW (MB) | draft_chain (MB) | round_BW (MB) | round_ms@105 | system_MTP_TPS | per-sess MTP | Speedup vs AR | Memory chunked target (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 |  3 | 23.3 | 4,023.6 | 1,331.6 |  5,355.2 |  51.0 | 54.7 | 54.7 | 1.50× | 23.328 |
| 2 |  6 | 44.6 | 5,815.6 | 1,709.2 |  7,524.8 |  71.7 | 77.8 | 38.9 | 1.37× | 23.695 |
| 3 |  9 | 63.9 | 7,459.4 | 2,086.8 |  9,546.2 |  90.9 | 92.0 | 30.7 | 1.32× | 24.861 |
| 4 | 12 | 81.1 | 8,945.7 | 2,464.4 | 11,410.1 | 108.7 | 102.6 | 25.7 | 1.30× | 25.629 |

MTP speedup erodes B=1→B=4 (1.50× → 1.30×) due to verify-side expert union compound + per-session KV. Draft-step weights (477 MB) amortize across batch (load once per step, serve all B sessions).

- Speedup monotonicity: no regression vs batch+1 by > 15% (smooth degradation)

**Derivation**: For batch=B, MTP verify has B × M = B × 3 token rows → E_union(3B); draft step weights load once per step and amortize across B (skill §6.3 batched MTP). KV=188.8 MB/session @ctx_max=9216. draft_step = 477 (weights) + B × 188.8 (per-session KV); chain = 2 × draft_step.
- Batch=1: E_union(3)=23.3, Verify=4,023.6, Draft step=665.8, Chain=1,331.6, Round=5,355.2 MB, Sys=54.7, AR=36.5, Speedup=1.50×
- Batch=2: E_union(6)=44.6, Verify=5,815.6, Draft step=854.6, Chain=1,709.2, Round=7,524.8 MB, Sys=77.8, AR=56.7, Speedup=1.37×
- Batch=3: E_union(9)=63.9, Verify=7,459.4, Draft step=1,043.4, Chain=2,086.8, Round=9,546.2 MB, Sys=92.0, AR=69.4, Speedup=1.32×
- Batch=4: E_union(12)=81.1, Verify=8,945.7, Draft step=1,232.2, Chain=2,464.4, Round=11,410.1 MB, Sys=102.6, AR=78.7, Speedup=1.30×

---

### 12.6 Memory Tests

#### TC-13: Peak Memory at Batch-4 Full Load with MTP

**Purpose**: Validate total memory usage with 4 concurrent sessions and MTP head loaded.

**Preconditions**: Model + MTP head loaded, 4 sessions at maximum context (C=9216 = 8192+1024).

**Procedure**:
1. Load base model (22,135 MB) and MTP draft head (477 MB)
2. Prefill 4 sessions (8192 tokens each)
3. Generate until all reach C=9216 (1024 output tokens)
4. Record peak RSS at max usage point

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Peak memory (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |
| OOM events | 0 | Safety | None | Any OOM |
| Memory stability | No growth post-prefill beyond KV | Leak detection | Stable | Growing |
| Headroom (chunked target) | >= 2.37 GiB | 28 - 25.63 | >= 3.36 | < 3.36 |
| MTP head present | 477 MB allocated | Draft head loaded (counted in weights × 1) | Present | Missing |
| Scheduling mode | chunked_prefill (T_chunk = 512) | Full prefill OOMs | chunked | full |

**Derivation (chunked, act × 2 target)**:
See §Memory Footprint for the canonical derivation. Production budget is the
binary GiB total: 25.63 GB chunked target (act × 2; B=4, cushion=3, num_slots=8).
Headroom: 28 - 25.63 = 2.37 GiB.

**Full-prefill mode would need 36.73 GiB target — NOT_VIABLE on 28 GB SKU.**

---

#### TC-14: Per-Session Marginal Memory Cost

**Purpose**: Quantify memory cost of adding each session with MTP active.

**Preconditions**: Model + MTP head loaded, sessions added incrementally, each session at max context C=9216.

**Procedure**:
1. Measure baseline memory (model + MTP head loaded, 0 sessions active)
2. Start session 1, generate to C=9216 → measure delta
3. Start session 2, generate to C=9216 → measure delta
4. Start session 3, generate to C=9216 → measure delta
5. Start session 4, generate to C=9216 → measure delta

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Baseline (model + MTP + OS) | ~23.0 GB | 22,135 + 477 + 1,000 MB + activations | 22.5-23.5 GB | Outside range |
| Per-session delta @C=9216 | 240-265 MB | KV 188.8 + state 63 = 251.8 MB | In [240, 265] | Outside |
| Delta consistency | +/-10 MB between sessions | Allocator stability | max-min <= 10 | > 10 |
| Memory leak | 0 growth beyond KV/state | Leak detection | No trend | Growing delta |
| Peak after 4 sessions (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

---

### 12.7 Prefill Tests

#### TC-15: Prefill Time at Compute-Bound Regime

**Purpose**: Confirm prefill is COMPUTE-BOUND at T=8192 (AI=1,848 >> ridge=444).

**Preconditions**: Cold start, no cached data.

**Procedure**:
1. Prefill single session with 8192 tokens
2. Measure prefill wall time (TTFT minus first decode)
3. Verify it matches compute prediction (not BW prediction)
4. Record peak memory during prefill

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Prefill time | <= 852 ms | S4 target (80% compute efficiency) | Time <= 852 | Time > 852 |
| Minimum floor | > 600 ms | Compute minimum at 60 TFLOPs | Time > 600 | Time <= 600 (bug) |
| Maximum ceiling | < 1100 ms | Stall detection | Time < 1100 | Time >= 1100 (stall) |
| Peak memory (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

**Derivation**: Prefill BW = ~22,135 MB (full model, all 256 experts at T=8192; skill-verified file size). @105: 22,135/105,000 = 211 ms. Compute: ~40.9 TFLOPs / 60 TF/s = 682 ms. Compute(682) >> BW(211) → COMPUTE-BOUND. AI = 40.9e12/22.135e9 = 1,848 >> ridge 444. Target at 80% compute efficiency: 682/0.80 = 852 ms.

---

#### TC-16: Sequential 4-Session Prefill Latency

**Purpose**: Measure total TTFT for all 4 sessions when prefilled sequentially.

**Preconditions**: Cold start, 4 inputs ready.

**Procedure**:
1. Submit 4 sessions with 8192 tokens each
2. Measure time from first submit to last session's first output token
3. Verify linear scaling
4. Record peak memory

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Total 4-session TTFT | <= 3,410 ms | S4 target (80% compute efficiency) | <= 3,410 | > 3,410 |
| Per-session variance | < 10% | Consistency | CV < 0.10 | CV >= 0.10 |
| Last session TTFT | <= 3,410 ms from start | Same as total | <= 3,410 | > 3,410 |
| Peak memory (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

**Derivation**: Each prefill @60 TFLOPs = 682 ms (compute-bound at T=8192). Sequential: 4 × 682 = 2,728 ms. Target at 80% compute efficiency: 2,728/0.80 = 3,410 ms.

---

### 12.8 Feature Interaction Tests

#### TC-17: Prefix Cache Hit Rate

**Purpose**: Validate radix tree deduplication for shared system prompts.

**Preconditions**: 4 sessions with identical 4096-token system prompt prefix.

**Procedure**:
1. Session 1: full 8192-token prefill (computes prefix KV)
2. Sessions 2-4: submit with same 4096-token prefix + 4096 unique tokens
3. Verify prefix cache hit for sessions 2-4
4. Measure memory savings

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| Cache hit rate | = 75% (3 of 4) | Radix contract | 3 hits | < 3 hits |
| `prefix_hit` marker | Emitted 3x | S6 markers | 3 emissions | < 3 |
| Shared KV memory | = 83.9 MB (1 copy) | 4096 × 0.02048 MB/tok | Single copy | 4 copies |
| Memory savings | >= 252 MB | 3 × 83.9 MB | delta >= 252 | delta < 252 |
| Peak memory (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

---

#### TC-18: MTP + Prefix Cache + Batching Combined

**Purpose**: Verify all three features compose correctly without interference.

**Preconditions**: Prefix cache populated, batch-4 MTP decode active.

**Procedure**:
1. Populate prefix cache with 4096-token shared KV
2. Start batch-4 MTP decode (all sessions share prefix)
3. Measure system TPS, acceptance rate, memory

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| System TPS (MTP) | >= 82.1 tok/s | S4 batch4_mtp_system_tps_target | Sys >= 82.1 | Sys < 82.1 |
| Acceptance rate | >= 0.85 | MTP quality | alpha >= 0.85 | alpha < 0.85 |
| Memory savings vs no-prefix | >= 252 MB | Prefix analysis (3 × 83.9) | delta >= 252 | delta < 252 |
| Output correctness | All coherent | Functional | No errors | Any corruption |
| Peak memory (chunked target, act ×2) | <= 25.63 GiB | S4 memory_max_gb | <= 25.63 | > 25.63 |

---

#### TC-19: Session Join Mid-Decode (Dynamic Batching with MTP)

**Purpose**: Verify a new session can join an active MTP batch without disrupting others.

**Preconditions**: Batch-3 active (sessions A, B, C decoding with MTP).

**Procedure**:
1. Start sessions A, B, C (batch-3 MTP decode)
2. After 32 tokens: submit session D (requires prefill)
3. Observe: D's prefill interleaves with A/B/C MTP rounds
4. After D prefills: batch transitions to batch-4 MTP

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| A/B/C TPS during D prefill | No drop > 20% | Scheduling contract | delta < 20% | delta >= 20% |
| Session D TTFT | <= 852 ms | S4 prefill target (compute-bound) | <= 852 | > 852 |
| Post-join system TPS (MTP) | >= 82.1 tok/s | S4 batch4_mtp target | Sys >= 82.1 | Sys < 82.1 |
| Output correctness (A/B/C) | No corruption | Functional | No errors | Any corruption |
| Peak memory during join (chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

---

### 12.9 Stability Tests

#### TC-20: Sustained Batch-4 MTP Decode (Long Output)

**Purpose**: Verify stable throughput over extended MTP decode at batch-4.

**Preconditions**: Batch-4 MTP active, extended output configured, 8K input.

**Procedure**:
1. Configure all 4 sessions with 1024 output tokens (standard WL-07 output)
2. Measure TPS in 128-token windows (8 windows per session)
3. Monitor memory growth, expert union consistency, and acceptance rate

**Pass/Fail criteria**:

| Criterion | Threshold | Derivation | Pass | Fail |
|-----------|-----------|------------|------|------|
| TPS variance (windows) | CV <= 5% | Stability | CV <= 0.05 | CV > 0.05 |
| Min window TPS | >= 90% of first window | Regression detection | Min >= 90% | Min < 90% |
| Memory growth | <= 84 MB (4×1024×0.02048) | KV-only growth | delta <= 84 MB | delta > 84 (leak) |
| Expert union stability | 81 +/-5 across windows | E_union(12) | Stable | Drift > +/-5 |
| Acceptance rate | > 0.85 all windows | Draft quality | All > 0.85 | Any < 0.85 |
| Peak memory (end, chunked target, act ×2) | <= 25.63 GB | S4 memory_max_gb | <= 25.63 | > 25.63 |

---

#### TC-21: Session Departure Mid-Batch (MTP Mode)

**Purpose**: Verify graceful handling when sessions complete at different times under MTP.

**Preconditions**: Batch-4 MTP active, 8K input context, sessions with different output lengths.

**Procedure**:
1. Session A: 256 output tokens (finishes first)
2. Session B: 512 output tokens
3. Session C: 1024 output tokens
4. Session D: 1024 output tokens
5. Monitor system TPS and expert union as batch shrinks: 4→3→2

**Pass/Fail criteria (per phase, 80% of 105 measured)**:

**Pass/Fail criteria** (per Phase row; binary GiB):

| Phase                       | Active sessions | system_TPS | per-sess_TPS | Target 80% (per-sess) | Memory chunked target (GiB) |
|---|---|---|---|---|---|
| Pre-departure (B=4)         | 4 | 78.7 | 19.7 | 15.8 | 25.629 |
| Departure transient (B=3)   | 3 | 69.4 | 23.1 | 18.5 | 24.861 |
| Steady at B=3               | 3 | 69.4 | 23.1 | 18.5 | 24.861 |

Recovery gate: per-sess TPS rises ≥ 17% (19.7 → 23.1) within ≤ 1× step_ms.

- Transition latency: ≤ 1 MTP round (instant)
- Acceptance rate: ≥ 0.85 across transitions (stable)
- Departing session correctness: no corruption

**Derivation** (MTP rows; draft weights amortize across batch per skill §6.3):
After A exits (batch-3 MTP): E_union(9)=63.9. Verify=7,459.4 MB; Draft chain=2,086.8 MB; Round=9,546.2 MB. @105: 90.9 ms for 8.37 tokens → 92.0 sys. Per-session: 92.0/3 = 30.7, target 24.5.
After B exits (batch-2 MTP): E_union(6)=44.6. Verify=5,815.6 MB; Draft chain=1,709.2 MB; Round=7,524.8 MB. @105: 71.7 ms for 5.58 tokens → 77.8 sys. Per-session: 77.8/2 = 38.9, target 31.1.

---

## 12. Test Execution Matrix

| TC | Name | Section | Priority | CI Gate | Mode | Key Metric |
|----|------|---------|----------|---------|------|------------|
| TC-01 | Single-Session AR Baseline | 12.1 | P0 | Smoke | AR | >= 29.2 tok/s |
| TC-02 | Batch-4 AR System Throughput | 12.1 | P0 | Merge | AR | >= 62.9 sys tok/s |
| TC-03 | AR Batching Efficiency Ratio | 12.1 | P1 | Nightly | AR | >= 1.9x efficiency |
| TC-04 | Expert Union Sweep (Batch 1→4) | 12.2 | P0 | Merge | AR | E_union formula ±2 |
| TC-05 | Batch Size vs System TPS Curve | 12.2 | P1 | Nightly | AR | Monotonic sys TPS |
| TC-06 | Per-Session TPS Variance | 12.3 | P1 | Nightly | AR | CV < 10% |
| TC-07 | Starvation Detection (Asymmetric) | 12.3 | P1 | Nightly | AR | min >= 7.3 tok/s |
| TC-08 | Single-Session MTP Baseline | 12.4 | P0 | Merge | MTP | >= 43.9 tok/s |
| TC-09 | Batch-4 MTP System Throughput | 12.4 | P0 | Merge | MTP+Batch | >= 82.1 sys tok/s |
| TC-10 | MTP Speedup Ratio Validation | 12.4 | P0 | Merge | MTP | batch < single speedup |
| TC-11 | MTP Expert Union Compound | 12.5 | P1 | Nightly | MTP+Batch | E_union(12)=81±5 |
| TC-12 | MTP Scaling with Batch Size | 12.5 | P1 | Nightly | MTP+Batch | Speedup curve |
| TC-13 | Peak Memory Batch-4 + MTP | 12.6 | P0 | Merge | Memory (chunked target, act ×2) | <= 25.63 GiB |
| TC-14 | Per-Session Marginal Memory | 12.6 | P1 | Nightly | Memory | ~252 MB/session |
| TC-15 | Prefill Time Compute-Bound | 12.7 | P1 | Nightly | Prefill | <= 852 ms |
| TC-16 | Sequential 4-Session Prefill | 12.7 | P1 | Nightly | Prefill | <= 3,410 ms |
| TC-17 | Prefix Cache Hit Rate | 12.8 | P1 | Nightly | Interaction | 75% hit rate |
| TC-18 | MTP + Prefix + Batch Combined | 12.8 | P0 | Merge | Interaction | >= 82.1 sys tok/s |
| TC-19 | Session Join Mid-Decode (MTP) | 12.8 | P0 | Merge | Interaction | No disruption |
| TC-20 | Sustained Batch-4 MTP Long Output | 12.9 | P1 | Nightly | Stability | CV <= 5% |
| TC-21 | Session Departure Mid-Batch (MTP) | 12.9 | P0 | Merge | Stability | Smooth batch scaling |

**CI Gate Legend**:
- **Smoke**: Must pass before any further testing (fastest, < 10s)
- **Merge**: Must pass before code merges to main (< 60s)
- **Nightly**: Extended validation (< 300s)

**Coverage Summary**:
- P0 (critical): 10 tests — TC-01, 02, 04, 08, 09, 10, 13, 18, 19, 21
- P1 (important): 11 tests — TC-03, 05, 06, 07, 11, 12, 14, 15, 16, 17, 20
- AR mode: 7 tests (TC-01–07) | MTP mode: 3 tests (TC-08–10) | MTP+Batch: 2 tests (TC-11–12) | Memory: 2 tests (TC-13–14) | Prefill: 2 tests (TC-15–16) | Interaction: 3 tests (TC-17–19) | Stability: 2 tests (TC-20–21)

---

## Appendix A: Hardware and Model Reference

### A.1 Hardware: Panther Lake iGPU SKU1

| Parameter | Value | Notes |
|-----------|-------|-------|
| FP16 Compute | 60 TFLOPs | Peak theoretical |
| Memory Bandwidth (peak) | 135 GB/s | Datasheet |
| Memory Bandwidth (measured) | 105 GB/s | 78% efficiency anchor |
| Memory Capacity | 28 GB | UMA shared |
| Ridge Point | 444 FLOP/byte | 60e12 / 135e9 |
| NVMe (Gen4) | 7 GB/s | Offload tier |
| OS Overhead | ~1,000 MB | Reserved |

### A.2 Model: Qwen3.6-35B-A3B

| Parameter | Value |
|-----------|-------|
| Total Parameters | 35B |
| Active Parameters | ~3B/token |
| Architecture | MoE + Hybrid Attention |
| Layers | 40 (30 GDN linear + 10 Full GQA) |
| Hidden Dimension | 2,048 |
| Q-Heads | 16 |
| KV-Heads | 2 (GQA) |
| Head Dimension | 256 |
| Experts | 256 total, top-8 active |
| Expert FFN Dim | 512 (gate/up) x 2048 (down) |
| Shared Expert | 1 per layer (always active) |
| Vocab Size | 248,320 |
| MTP Head | k=2 chained drafts (1-layer draft) |
| MTP Acceptance (measured) | alpha = 0.928 |

### A.3 Quantization: UD-Q4_K_M + MTP Q4_0

| Component | Quant | Bytes/Weight | Count | Size (MB) |
|-----------|-------|--------------|-------|-----------|
| GDN Attention (Q/K/V/O + conv1d) | Q4_K/Q8_0 mix | ~0.65 avg | 30 layers | 1,038.6 |
| FA Attention (Q/K/V/O) | Q8_0 | 1.0625 | 10 layers | 276.2 |
| Routers | F32 | 4.0 | 40 layers | 80.0 |
| Shared Experts (gate/up/down) | Q8_0 | 1.0625 | 40 layers | 127.6 |
| MoE Experts (gate/up) | Q4_K | 0.5625 | 256x40 | 11,796.5 |
| MoE Experts (down) | Q5_K | 0.6875 | 256x40 | 7,168.0 |
| LM Head | Q6_K | 0.8125 | 1 | 394.1 |
| Norms (RMSNorm) | F32 | 4.0 | ~80 | 0.8 |
| Embedding | Q8_0 | 1.0625 | 1 | 208.2 |
| **Base Model Total** | — | — | — | **22,135** |
| MTP Draft Head (1 layer) | Q4_0 | 0.5 | 1 | 455 |
| **Grand Total (Weights)** | — | — | — | **22,612** |

### A.4 Per-Expert Size

```
Expert FFN: gate(2048→512) + up(2048→512) + down(512→2048)
gate + up: 2 × 2048 × 512 = 2,097,152 weights
down:      512 × 2048       = 1,048,576 weights
Total per expert:             3,145,728 weights

From GGUF tensor metadata (actual on-disk sizes with block alignment):
  Total stored experts (gate/up Q4_K + down Q5_K): 18,964.5 MB
  Per expert per layer: 18,964.5 / (256 × 40) = 1.852 MB (stored)
  Active top-8 per layer (GGUF-measured): 583.0 / 40 = 14.575 MB
  Per active expert across all 40 layers: 583.0 / 8 = 72.88 MB

Decode BW uses GGUF-measured values:
  Per-layer (top-8 active): 14.575 MB
  All 40 layers (top-8): 583.0 MB
  Per expert (all 40 layers): 72.88 MB  ← used in E_union calculations
```

---

## Appendix B: Roofline Derivations

### B.1 Per-Token Decode Bandwidth (Single Session, AR)

**Components loaded per decode token** (excludes embedding — only row lookup during decode):

| Component | Formula | Size (MB) |
|-----------|---------|-----------|
| GDN Attention (30L) | 30 × QKV+O+conv1d weights | 765.0 |
| FA Attention (10L) | 10 × 4 × 2048 × 2048 × 1.0625 / 1e6 | 276.2 |
| SSM/conv1d state ops (40L) | 40 × (conv1d + ssm weights) | 273.6 |
| Routers (F32, 40L) | 40 × 2048 × 256 × 4 / 1e6 | 80.0 |
| Shared Experts (Q8_0, 40L) | 40 × 3 × 2048 × 512 × 1.0625 / 1e6 | 127.6 |
| Active Experts (top-8, 40L) | 8 × 72.88 (GGUF-measured) | 583.0 |
| LM Head (Q6_K) | 248320 × 2048 × 0.8125 / 1e6 | 394.1 |
| Norms | 40 × 2 × 2048 × 4 / 1e6 | 0.8 |
| **Non-expert subtotal** | All minus active experts | **2,077.19** |
| KV Cache (10 FA layers, ctx_avg=8704) | 10 × 2 × 2 × 256 × 2 × 8704 / 1e6 | 178.3 (or 188.8 @ ctx_max=9216) |
| GDN State Read (30L) | 30 × state_size / 1e6 | 63.0 |
| **TOTAL (Single, ctx_avg=8704)** | step_BW = 2,685.35 + 0.02049 × ctx_avg | **2,873.0** |

### B.2 Throughput Calculations

**Single session AR (ctx_avg=8704)**:
```
step_BW = 2,685.35 + 0.02049 × 8704 = 2,873.0 MB
Time/token = 2,873.0 MB / 105,000 MB/s = 27.36 ms
TPS (roofline) = 1000 / 27.36 = 36.5 tok/s
TPS (target, 80%) = 36.5 × 0.8 = 29.2 tok/s
```

**Batch-4 AR** (weights amortized, per-session state scales):
```
Non-expert weights (shared, loaded once): 2,077.19 MB
Active experts (batch-4 union): E_union(4) = 30.5 experts × 72.88 MB/expert = 2,314.4 MB
Per-session KV (ctx_max=9216): 4 × 188.8 = 755.2 MB
GDN extra (B−1) sessions: 3 × 63 = 189.0 MB

Total = 2,077.19 + 2,314.4 + 755.2 + 189.0 = 5,335.8 MB

Time/step = 5,335.8 / 105,000 = 50.82 ms (produces 4 tokens, one per session)
System TPS = 4 × 1000/50.82 = 78.7 tok/s
Per-session TPS = 78.7/4 = 19.7 tok/s
Efficiency = 78.7 / 36.5 = 2.15x
Target (80%): 78.7 × 0.8 = 62.9 sys tok/s
```

### B.3 Expert Union Birthday Problem

```
E_union(N) = 256 × (1 - (1 - 8/256)^N)
           = 256 × (1 - 0.96875^N)

| N  | E_union | Context |
|----|---------|---------|
| 1  | 8.0     | Single token (top-8) |
| 3  | 23.3    | Single MTP verify (k=2, M=3) |
| 4  | 30.5    | Batch-4 AR (4 independent rows) |
| 6  | 44.4    | Batch-2 MTP verify (2×3=6 rows) |
| 9  | 63.6    | Batch-3 MTP verify (3×3=9 rows) |
| 12 | 81.1    | Batch-4 MTP verify (4×3=12 rows) |
| 32 | 163     | Prefill short (64%) |
| 128| 252     | Prefill medium (98%) |
| 1024| 256    | Prefill full (100%) |

Expert BW per union member (all 40 layers): 72.88 MB (from GGUF: 583.0 / 8 active)
```

### B.4 MTP k=2 Calculations

**MTP mechanism**: k=2 chained drafts, alpha=0.928 (measured).

```
Expected accepted tokens per MTP round:
E[accepted] = 1 + α + α² = 1 + 0.928 + 0.861 = 2.789
Bonus token: +1 (from failed position sampling)
Total tokens per round: M = 1 + k = 3 (verify rows)
Effective tokens per round: E[accepted] = 2.789

Draft pass (k=2 sequential):
  Draft head BW = 477 MB (Q4_0, loaded per draft step)
  KV read (per session): 188.8 MB per session at ctx_max=9216
  Per draft step: 455 + (sessions × 188.8) MB
  k=2 steps single session: 2 × (455 + 188.8) ≈ 1,310.8 MB (incl. overhead)

Verify pass (M=3 token rows, single session):
  Non-expert weights: 2,077.19 MB (shared, loaded once)
  Expert union: E_union(3) = 23.3 experts → 23.3 × 72.88 = 1,698.1 MB
  KV + state: 188.8 + 63.0 = 251.8 MB
  Total verify: 2,077.19 + 1,698.1 + 251.8 ≈ 4,023.6 MB

MTP round (single session):
  Total: 1,310.8 + 4,023.6 = 5,334.3 MB
  Time @105: 5,334.3 / 105,000 = 50.80 ms
  Effective TPS: 2.789 × 1000 / 50.80 = 54.9 tok/s
  Speedup vs AR: 54.9 / 36.5 = 1.50x
  Target (80%): 54.9 × 0.8 = 43.9 tok/s
```

### B.5 Batch-4 MTP Calculations

```
Draft (k=2, batch-4):
  Per step: 477 (draft weights, amortize across batch) + 4×188.8 (per-session KV) = 1,232.2 MB
  k=2 chained draft steps: 2 × 1,232.2 = 2,464.4 MB
  (Bug fix 2026-05-22: previous formulation charged 4× draft_weights, which
  overcharged a chain by ~B× — weights load once per step regardless of B.
  See skill §6.3 batched MTP formula.)

Verify (M=3 rows × 4 sessions = 12 token rows):
  Non-expert: 2,077.19 MB
  Expert union: E_union(12) = 256 × (1 - 0.96875^12) = 81.1 experts
  Expert BW: 81.1 × 72.88 = 5,912.6 MB
  Per-session KV: 4 × 188.8 = 755.2 MB
  GDN extra (B−1): 3 × 63 = 189 MB
  Total verify: 2,077.19 + 5,912.6 + 755.2 + 189 + extras ≈ 8,945.7 MB

MTP round (batch-4):
  Total: 2,464.4 + 8,945.7 = 11,410.1 MB
  Time @105: 11,410.1 / 105,000 = 108.67 ms
  Tokens produced: 4 × 2.789 = 11.16 tokens
  System TPS: 11.16 × 1000 / 108.67 = 102.6 tok/s
  Per-session TPS: 102.6 / 4 = 25.7 tok/s
  Speedup vs AR batch-4: 102.6 / 78.7 = 1.30×
  Target (80%): 102.6 × 0.8 = 82.1 sys tok/s
```

### B.6 Memory Capacity

```
Base model weights:         22,135 MB
MTP draft head:                477 MB
KV cache (4 sessions, C=9216): 4 × 10 × 2 × 2 × 256 × 2 × 9216 / 1e6
                             = 4 × 188.8 = 755.2 MB
GDN state (4 sessions):     4 × 30 × (state_per_layer) = 4 × 63.0 = 252.0 MB
Activations (peak 1 layer): ~3 MB (batch-4 at hidden=2048)
OS overhead:                1,000 MB
────────────────────────────────────────
TOTAL:                      24,622 MB = 22.93 GiB
Headroom:                   28.0 GiB - 22.93 GiB = 5.07 GiB

KV per token per FA layer: 2 (K+V) × 2 (kv_heads) × 256 (head_dim) × 2 (FP16) = 2,048 bytes
KV per token (10 FA layers): 20,480 bytes = 0.02048 MB
KV per session @C=8704 (avg): 8704 × 0.02048 = 178.3 MB
KV per session @C=9216 (max): 9216 × 0.02048 = 188.8 MB

GDN state per layer: num_key_heads × key_dim × value_dim × 4 bytes
  = 2 × 256 × 256 × 4 = 524,288 bytes = 0.5 MB
  But actual measured from GGUF metadata: 2.1 MB/layer
  30 layers: 30 × 2.1 = 63.0 MB per session
```

### B.7 Prefill Roofline

```
At T=8192:
  Expert union: E_union(8192) ≈ 256 (all experts active)
  Full model BW: ~22,135 MB (full GGUF file size, skill-verified)
  Compute FLOPs: ~40.9 TFLOPs (2 × active_params × T × layers, T=8192)
    Breakdown: 2 × ~3B_active × 8192 ≈ 40.9 TFLOPs (scaled 8x from T=1024's 5.11 TF)

Arithmetic Intensity: 40.9e12 / 22.135e9 = 1,848 FLOP/byte
Ridge point: 444 FLOP/byte
1,848 >> 444 → COMPUTE-BOUND at T=8192

Compute-bound prefill time @60 TFLOPs: 40.9e12 / 60e12 = 682 ms
BW-bound prefill time @105: 22,135 / 105,000 = 211 ms
Actual time = max(682, 211) = 682 ms (Compute-bound)
Target at 80% compute efficiency: 682 / 0.80 = 852 ms

4 sessions sequential: 4 × 682 = 2,728 ms
Target: 2,728 / 0.80 = 3,410 ms

Note: Regime shift from BW-bound (T=1024, AI~230) to Compute-bound (T=8192, AI=1848)
occurs around T ≈ 1900 tokens (where AI crosses ridge point 444).
```

### B.8 Batch Efficiency Formula

```
Efficiency(B) = System_TPS(B) / Single_TPS

For AR at ctx_avg=8704:
  Single: 2,873.0 MB → 36.5 tok/s
  Batch-B: shared_weights + E_union(B)×72.88 + B×KV + (B−1)×GDN_extra
         = 2,077.19 + E_union(B)×72.88 + B×188.8 + (B−1)×63

  Efficiency comes from weight amortization:
  - 2,077.19 MB non-expert loaded ONCE regardless of batch
  - Expert union grows sub-linearly: E_union(B) << B×8
  - Per-session cost scales linearly: B×188.8 MB (KV @ ctx_max=9216)

  At 8K context, per-session cost (251.8 MB inc. GDN) is much larger than at 1K (85.3 MB),
  reducing batch efficiency vs short-context workloads.

  Batch-4 AR efficiency = (4 × 2,873.0) / 5,335.8 = 2.15x
  (Lower than short-context because KV cost is a larger non-amortizable fraction)
```

---

## 13. Calculation Provenance

- All roofline numbers derived from scratch using Qwen3.6-35B-A3B UD-Q4_K_M + MTP Q4_0.
- Component sizes from GGUF tensor metadata (actual on-disk sizes accounting for block alignment).
- Hardware anchor: Panther Lake iGPU SKU1, measured BW of 105 GB/s (78% of 135 GB/s peak).
- Targets set at 80% of 105 measured to account for real-world scheduling and kernel overhead.
- Last full recalculation: 2026-05-20.
