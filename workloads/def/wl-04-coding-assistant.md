---
wl_id: WL-04
wl_name: Coding Assistant
last_reviewed: 2026-05-19
---

# WL-04: Coding Assistant

> Multi-turn coding assistant — primary perf benchmark. Optional
> sub-scenarios documented inline below (production trace replay, MTP
> speedup isolation) refer to legacy WL-05/WL-07 IDs from before the
> PR #386 renumber; under the current contiguous numbering they live
> as auxiliary scenarios under WL-04 only.

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Q4_K_M (UD, 22.135 GB / 20.614 GiB; skill-verified GGUF file size) |
| **Input / Output** | 8192 / 500 tokens |
| **Turns** | 3+ |
| **Concurrency** | single |
| **Cache State** | warm from turn 2 |
| **Hardware** | Intel Panther Lake iGPU SKU1: 60 TFLOPs FP16, 135 GB/s peak / 105 GB/s measured, 28 GB UMA |

### Prefill Phase (TTFT) — per-kernel max(BW, compute) per skill §7.1

| Scenario | Causal FLOPs | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|----------|---:|---:|---:|---:|---|
| Turn 1 cold (T=8192) | 45.05 TF | **0.751 s** | **1.502 s** | **2.145 s** | COMPUTE @ all anchors (AI=2,037 ≫ ridge) |
| Turn 1 + 2K prefix cache (T=6144 effective) | ~25 TF | 0.417 s | 0.833 s | 1.190 s | COMPUTE @ all anchors |
| Turn 2+ warm cache (500 new tokens) | ~2.5 TF | 0.164 s | 0.211 s | 0.264 s | BW @ all anchors (compute small) |

### Decode Phase (TPOT / TPS)

| Mode | Step BW (MB) | TPS @ 135 peak | TPS @ 105 measured | Target (80% @ 105) | Bottleneck |
|------|-------------|----------------|--------------------|--------------------|------------|
| AR Baseline | 2,921.33 (v2, f32 GDN state) | 46.2 tok/s | 35.9 tok/s | 28.8 tok/s | Memory BW |
| MTP (k=2, draft Q4_0, corrected) | 5,004 (round, per skill §6.3.1) | 74.9 tok/s | 58.2 tok/s | 46.6 tok/s | Memory BW |

> **BW anchors**: 135 GB/s spec peak, 105 GB/s measured under decode. Speedup ratio (1.62×) is BW-independent. **MTP-KV per skill §6.3.1**: verify reads base KV once per round; draft chain reads draft's 1-layer KV ≈ base_kv/10. GDN state R+W is f32 (126 MB, not bf16 63 MB).
> Prefill is solidly compute-bound (AI=2,283 >> ridge=444) — TTFT unchanged by BW anchor.

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc. All
> WL-04 enabled features (MTP, radix prefix cache 2K shared) are folded in.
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
> (2K shared prefix; warm Turn 2+) → cushion=3, num_slots=8.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.
>
> Two KV envelopes shown: (A) Turn-1 peak max_ctx=8,692; (B) Turn-5 envelope max_ctx=11,216.

Pool derivations (kv_stride = 512):
- Paged KV (A): `total_blocks = 1 × 136 × 3 + 8 = 416`; `total_slots = 26,624`;
  `shared_FA_backing = 2 × 11 × 26,624 × 512 × 2 = 599,785,472 B = 0.559 GB`
- Paged KV (B): `total_blocks = 1 × 176 × 3 + 8 = 536`; `total_slots = 34,304`;
  `shared_FA_backing = 2 × 11 × 34,304 × 512 × 2 = 772,800,512 B = 0.720 GB`
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation chunked (T=512): `100,345,856 B = 0.093 GB`
- Activation full (T=8192):    `194,048 × 1 × 8192 + 993,280 = 1,590,634,496 B = 1.481 GB`

| Component | (A) chunked | (A) full | (B) chunked | (B) full |
|-----------|------------:|---------:|------------:|---------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 | 21.059 | 21.059 |
| Paged KV pool | 0.559 | 0.559 | 0.720 | 0.720 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 | 0.491 | 0.491 |
| Activation | 0.093 | 1.481 | 0.093 | 1.481 |
| OS overhead | 1.000 | 1.000 | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **23.200** | **24.588** | **23.361** | **24.749** |
| **TARGET (act × 2)** | **23.294** | **26.070** | **23.454** | **26.231** |

Headroom on 28 GB SKU:
- Turn-1 chunked target: 4.71 GiB; Turn-1 full target: 1.93 GiB
- Turn-5 chunked target: 4.55 GiB; Turn-5 full target: **1.77 GiB** (binding case)

All four targets fit on 28 GiB; the binding case is full-prefill at turn-5 envelope
(26.23 GiB target, 1.77 GiB headroom).

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| M5 MTP (k=2, alpha=0.928) | 1.50× decode speedup (36.7 → 55.1 tok/s @105 measured); 1-layer draft head (477 MB Q4_0 GGUF) | Required |
| Prefix Attention (Radix, 2K shared) | 25% TTFT reduction at Turn 1 (0.86s → 0.65s); 2048-token shared prefix, radix tree lookup | Required |
| M6 Grammar (EBNF) | No BW impact; constrains sampling to valid JSON/tool-call output via token-level mask | Required |

---

## 1. Purpose and Classification

**Category**: Basic baseline throughput (THESIS WORKLOAD — primary perf benchmark)

Large-context coding assistant workload with substantial code files in context (8K tokens) and multi-turn refinement. Tests system performance with compute-bound prefill and sustained generation over growing context. This is the primary performance benchmark workload.

---

## 2. MTP Configuration

### 2.1 Draft Model Architecture

| Parameter | Value | Source |
|-----------|-------|--------|
| mtp_num_hidden_layers | 1 | config.json |
| mtp_use_dedicated_embeddings | false | config.json |
| Draft mechanism | 1 GDN layer + own Q4_0 LM head (separate GGUF) | Reference roofline |
| Draft quantization | Q4_0 (uniform for entire draft GGUF) | Design choice |
| LM head | Own Q4_0 copy in draft GGUF (NOT shared with base) | Architecture constraint |
| Draft tokens (k) | 2 | Optimal from roofline analysis |

### 2.2 Draft Model Weight Breakdown (Q4_0 GGUF)

> **Note**: Draft uses a separate GGUF (`Qwen3.6-35B-A3B-MTP-pure-q4_0.gguf`, 477 MB; skill-verified)
> with 1 GDN layer (dense FFN, no MoE routing) and its own Q4_0 LM head.

| Component | Size (MB) | Notes |
|-----------|-----------|-------|
| Draft GGUF total | **455.0** | 1 GDN layer (dense FFN, Q4_0) + own Q4_0 LM head |
| — of which: GDN layer weights | ~212.5 | attn + gate + ssm + dense FFN (all Q4_0) |
| — of which: LM head (Q4_0) | ~242.5 | 248320 × 2048 × 0.5 B/w (own copy, NOT base Q6_K) |

### 2.3 Draft Step Bandwidth (per draft token)

| Component | BW (MB) | Notes |
|-----------|---------|-------|
| Draft GGUF weights | 455.0 | 1 GDN layer + own Q4_0 LM head (dense FFN, no MoE) |
| KV cache (shared, 10 FA layers) | 172.9 | Shared with base, ctx_avg=8442 |
| **Total per draft step** | **628.0** | |

### 2.4 Verification Configuration

| Parameter | Value |
|-----------|-------|
| Verify batch | k+1 = 3 tokens (2 draft + 1 anchor) |
| Expert union E(3) | 23.3 experts (birthday problem, M=3 token rows) |
| Constant acceptance | alpha=0.928 (measured) |
| E[accepted tokens] | 2.789 per cycle |
| Verify BW | 3,848 MB (static 1,917 + experts 1,695 + KV 173 + state 63) |

### 2.5 MTP Performance Summary

| Metric | AR Baseline | MTP (k=2) | Improvement |
|--------|-------------|-----------|-------------|
| Step/round BW | 2,858.33 MB (v2) | 5,310.97 MB | — |
| Step/round time @ 135 | 21.17 ms/tok | 39.34 ms/cycle | — |
| Step/round time @ 105 | 27.22 ms/tok | 50.58 ms/cycle | — |
| Tokens per cycle | 1 | 2.789 (expected) | — |
| TPS @ 135 peak | 47.2 tok/s | 70.9 tok/s | **1.50x** |
| TPS @ 105 measured | 36.7 tok/s | 55.1 tok/s | **1.50x** |
| Target (80% @ 105) | 29.4 tok/s | 44.1 tok/s | **1.50x** |
| Memory overhead | — | +477 MB (draft GGUF) | Draft GGUF resident in GPU memory |

---

## 3. Prefix Attention (Radix) Configuration

### 3.1 Radix Tree Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Shared prefix length | 2048 tokens | Common imports, headers, class defs |
| Prefix KV cache size | 42.0 MB | 10 layers x 20480 B/tok x 2048 tokens |
| Sharing scope | Cross-session or cross-turn | Same code context across interactions |
| Eviction policy | LRU with pin support | Pinned prefixes never evicted |
| Lookup mechanism | Radix tree on token sequence | O(L) lookup where L = prefix length |

### 3.2 TTFT Impact

With 2048-token shared prefix already in KV cache:
- Only 6144 new tokens require prefill computation
- Compute savings: 25% (proportional to prefix/total ratio)
- KV cache for prefix is pre-computed and shared

| Scenario | Without Prefix | With 2K Prefix | Savings |
|----------|---------------|----------------|---------|
| Turn 1 TTFT (100%) | 0.86s | 0.65s | 25% |
| Turn 1 TTFT (80%) | 1.08s | 0.82s | 25% |
| Decode TPS | 47.2 tok/s | 47.2 tok/s | None (BW-dominated) |

### 3.3 Memory Impact

| Scenario | KV Memory | Notes |
|----------|-----------|-------|
| Without prefix sharing | 178.0 MB per session | Full 8692-token KV |
| With prefix sharing (2 sessions) | 136.0 MB + 42 MB shared | Save 42 MB per extra session |
| With prefix sharing (4 sessions) | 3 x 136.0 + 42 shared | Save 126 MB total |

---

## 4. Expected Metrics and Thresholds

```yaml
thresholds:
  # Decode phase — AR baseline (based on 105 GB/s measured BW)
  decode_tps_min: 28.8             # 80% of 35.9 (105 measured; v2 f32 GDN state)
  decode_tps_stretch: 35.9         # 100% of 105 measured
  decode_tpot_max_ms: 34.7         # 1000/28.8
  decode_tpot_stretch_ms: 27.9     # 1000/35.9
  # Decode phase — MTP k=2
  mtp_tps_min: 46.6                # 80% of 58.2 (MTP @ 105 measured)
  mtp_tps_stretch: 58.2            # 100% MTP @ 105
  mtp_speedup_min: 1.50            # BW-independent ratio
  # Prefill phase (compute-bound — BW-independent)
  ttft_roofline_turn1: 0.86        # seconds, 100% compute utilization
  ttft_target_turn1: 1.08          # seconds, 80% utilization
  ttft_roofline_prefix: 0.65       # with 2K prefix cache
  ttft_target_prefix: 0.82         # with 2K prefix at 80%
  ttft_roofline_warm: 0.09         # Turn 2+ warm cache (500 new tokens)
  ttft_target_warm: 0.12           # Turn 2+ at 80%
  # Memory (roofline targets, activation × 2 policy)
  # See §Memory Footprint for chunked vs full prefill / Turn-1 vs Turn-5 envelope
  peak_memory_max_gb: 25.24              # binary GiB; full-prefill Turn-5 target (act×2; binding case)
  peak_memory_chunked_max_gb: 22.46      # binary GiB; chunked-prefill Turn-5 target (act×2)
  peak_memory_floor_chunked_gb: 22.21    # binary GiB; roofline floor (act×1), Turn-1 chunked
  memory_headroom_min_gb: 2.76           # 28 - 25.24 (binding case)
```

---

## 5. How to Run

```bash
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-tokens 500 \
  --turns 3 \
  --grammar-file tests/grammars/tool-call.ebnf \
  --mtp-n 2 \
  --prefix-file tests/inputs/wl-04-shared-prefix.jsonl \
  --input-file tests/inputs/wl-04-coding-assistant.jsonl
```

---

## 6. Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-04.*turn=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-04.jsonl
  - name: ttft_per_turn
    regex: "ttft_ms=\\d+.*turn=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-04.jsonl
  - name: mtp_speedup
    regex: "mtp_speedup=([\\d\\.]+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-04.jsonl
  - name: grammar_constrained
    regex: "grammar_mode=(active|inactive)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-04.jsonl
  - name: prefix_hit
    regex: "prefix_hit_tokens=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-04.jsonl
```

---

## 7. Performance Targets

### 8.1 Decode Phase

| Metric | 100% @ 135 peak | 100% @ 105 measured | Target (80% @ 105) | Notes |
|--------|-----------------|---------------------|---------------------|-------|
| AR Decode TPS | 47.2 tok/s | 36.7 tok/s | 29.4 tok/s | Q4_K_M, ctx_avg=8442 (v2) |
| MTP Decode TPS (k=2) | 70.9 tok/s | 55.1 tok/s | 44.1 tok/s | Draft Q4_0, constant alpha |
| TPOT (AR) | 21.17 ms | 27.22 ms | 34.0 ms | Per-token latency |
| MTP Speedup | 1.50x | 1.50x | ≥ 1.50x | BW-independent ratio |

> **BW anchors**: 135 GB/s = spec peak; 105 GB/s = measured under sustained decode. Thresholds use 80% of 105 measured.

### 8.2 Prefill Phase

| Metric | 100% Roofline | Target (80%) | Bottleneck | Notes |
|--------|---------------|--------------|------------|-------|
| TTFT Turn 1 (cold) | 0.86s | 1.08s | Compute | 8192 tokens, AI=2,283 >> ridge |
| TTFT Turn 1 (2K prefix) | 0.65s | 0.82s | Compute | 6144 new tokens only |
| TTFT Turn 2+ (warm, 500 new) | 0.09s | 0.12s | Compute (cached) | Expert caching from Turn 1 |

> Prefill is solidly compute-bound (AI=2,283 >> ridge=444) — BW anchor does not affect TTFT.

### 8.3 Memory

> See §Memory Footprint at the top of this doc for the canonical, single-table
> memory budget (chunked / full × Turn-1 / Turn-5 envelopes, with TARGET act × 2
> and headroom on the 28 GiB SKU). Per single-table policy this section does not
> re-tabulate.

---

## 8. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-18T00:00:00Z
    run_artifact: null
```

---

## 9. Ownership and Canonicity

- This is the canonical workload doc for WL-04.
- Supersedes: `none`

---

## 10. Related Workloads

- Extends: WL-01 (baseline throughput)
- Depends on: M5 MTP, M6 Grammar, Prefix Attention (Radix)
- WL-05 cross-validates WL-04 under real production traces
- WL-07 isolates and cross-validates WL-04's MTP speedup claims
- WL-07 cross-WL gate compares against WL-01 AR baseline

---

## 11. Correctness Contract

```yaml
correctness_claims:
  - id: coding-throughput
    type: throughput_invariant
    claim: "decode throughput MUST exceed 29.4 tok/s (80% of 105 measured) for Q4_K_M at Turn 1"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-04.rs
    expected_markers:
      - decode_complete
    failure_mode: "catches regressions in 8K context decode performance"
    owner_lens: performance
  - id: compute-bound-ttft
    type: latency_invariant
    claim: "TTFT Turn 1 MUST stay below 1.08s (80% target) for 8K compute-bound prefill"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-04.rs
    expected_markers:
      - ttft_per_turn
    failure_mode: "catches prefill compute efficiency degradation"
    owner_lens: performance
  - id: mtp-speedup-validation
    type: performance_invariant
    claim: "MTP speedup MUST achieve 1.40-1.60x over AR baseline (BW-independent)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-04.rs
    expected_markers:
      - mtp_speedup
    failure_mode: "catches MTP alpha or acceptance rate regressions"
    owner_lens: performance
  - id: grammar-structured-output
    type: correctness_invariant
    claim: "grammar-constrained mode MUST produce valid JSON tool calls"
    correctness_axis: output_validity
    runner_refs:
      - tests/bench/wl-04.rs
    expected_markers:
      - grammar_constrained
    failure_mode: "catches grammar enforcement failures"
    owner_lens: correctness
  - id: prefix-cache-hit
    type: correctness_invariant
    claim: "prefix cache MUST hit for shared 2048-token context"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-04.rs
    expected_markers:
      - prefix_hit
    failure_mode: "catches radix tree lookup or eviction failures"
    owner_lens: correctness
```

---

## 12. Test Cases — WL-04 (Multi-Turn Coding Assistant)

### Coverage Spectrum

```
Axis 1: Context depth      [4K · 8K · 12K tokens]
Axis 2: Output length      [256 · 500 tokens]
Axis 3: Decode mode        [AR · MTP k=2]
Axis 4: Cache state        [cold · prefix-2K · warm-turn-2+]
Axis 5: Grammar mode       [unconstrained · JSON · tool-call EBNF]
Axis 6: Concurrent prefix  [1 · 2 · 4 sessions sharing prefix]
```

### TC-Release: MTP Boost over AR (Release Headline)

**Purpose**: Single-config release-headline test for MTP decode speedup vs AR at WL-04's nominal coding-assistant shape. Subset of TC-04-02; reported alongside release notes.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- Input / Output: 8192 / 500 tokens (ctx_avg = 8442)
- Modes compared: AR baseline + MTP k=2 (paired)
- α = 0.928, draft Q4_0
- Cache: warm (turn 2+); Concurrency: single
- Quant: Q4_K_M (UD)

**Pass criteria** (2-row paired comparison; 80% target = release headline):

| Mode | ctx_avg | step/round_BW (MB) | ms (80% target) | TPS target (80% × @105) | Memory chunked target (GiB) |
|---|---:|---:|---:|---:|---:|
| AR baseline | 8442 | 2,921.33 | 34.78 | **28.8 tok/s** | 23.295 |
| MTP k=2 | 8442 | 5,377.97 (round) | 64.02 | **46.6 tok/s** | 23.295 |

**Reported metric**: MTP boost ratio = MTP target / AR target = 46.6 / 28.8 = **1.62×** at ctx_avg=8442 (BW-independent ratio; same at @135 / @105 / 80% target). 100% roofline reference: AR 35.9 / MTP 58.2 tok/s @105.

---

### TC-04-01: AR Baseline Decode TPS

**Purpose**: Validate AR decode meets 80% roofline target across context depths
**Runner**: `tests/bench/wl-04.rs` → `MultiTurnRunner`
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Context size | 4K, 8K, 12K | tokens | KV cache growth impact on BW |
| Output length | 256, 500 | tokens | Sustained generation stability |
| Turn | 1, 2, 3 | - | Warm-cache vs cold decode |

**Pass criteria** (Cartesian Context × Output; AR; ctx_avg = ctx + output/2):

| Context | Output | ctx_avg | step_BW (MB) | step_ms@105 | TPS@105 | Target 80% (tok/s) | TPOT (ms) | Mem chunked (GiB) |
|---|---|---|---|---|---|---|---|---|
| 4K | 256 | 4224 | 2771.90 | 26.40 | 37.9 | 30.3 | 26.4 | 23.021 |
| 4K | 500 | 4346 | 2774.40 | 26.42 | 37.9 | 30.3 | 26.4 | 23.037 |
| 8K | 256 | 8320 | 2855.83 | 27.20 | 36.8 | 29.4 | 27.2 | 23.279 |
| 8K | 500 | 8442 | 2858.32 | 27.22 | 36.7 | 29.4 | 27.2 | 23.295 |
| 12K | 256 | 12416 | 2939.76 | 28.00 | 35.7 | 28.6 | 28.0 | 23.537 |
| 12K | 500 | 12538 | 2942.26 | 28.02 | 35.7 | 28.5 | 28.0 | 23.553 |

Additional invariants:
- Turn 2+ TPS vs Turn 1: ≥ 1.0× (expert caching benefit; SOFT).
- All memory rows fit on 28 GiB SKU.

**Failure modes**: Catches BW regression from KV growth, expert eviction, or GDN state overhead.

### TC-04-02: MTP Speedup vs AR Baseline

**Purpose**: Validate MTP (k=2) provides expected 1.50x speedup
**Runner**: `tests/bench/wl-04.rs` → `MultiTurnRunner` (paired AR/MTP runs)
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Mode | AR, MTP (k=2) | - | Head-to-head comparison |
| Context size | 4K, 8K, 12K | tokens | Acceptance rate vs context |
| Output length | 256, 500 | tokens | Cycle count stability |

**Pass criteria** (Cartesian Mode × Context × Output; α=0.928, E[acc]=2.789):

| Mode | Context | Output | ctx_avg | round_BW (MB) | round_ms@105 | TPS_MTP | AR TPS | Speedup | Target 80% (tok/s) | Mem (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| AR | 4K | 256 | 4224 | 2771.90 | 26.40 | 37.9 | — | — | 30.3 | 23.021 |
| AR | 4K | 500 | 4346 | 2774.40 | 26.42 | 37.9 | — | — | 30.3 | 23.037 |
| AR | 8K | 256 | 8320 | 2855.83 | 27.20 | 36.8 | — | — | 29.4 | 23.279 |
| AR | 8K | 500 | 8442 | 2858.32 | 27.22 | 36.7 | — | — | 29.4 | 23.295 |
| AR | 12K | 256 | 12416 | 2939.76 | 28.00 | 35.7 | — | — | 28.6 | 23.537 |
| AR | 12K | 500 | 12538 | 2942.26 | 28.02 | 35.7 | — | — | 28.5 | 23.553 |
| MTP | 4K | 256 | 4224 | 5059.10 | 48.18 | 57.9 | 37.9 | 1.528× | 46.3 | 23.021 |
| MTP | 4K | 500 | 4346 | 5066.60 | 48.25 | 57.8 | 37.9 | 1.527× | 46.2 | 23.037 |
| MTP | 8K | 256 | 8320 | 5310.89 | 50.58 | 55.1 | 36.8 | 1.499× | 44.1 | 23.279 |
| MTP | 8K | 500 | 8442 | 5318.36 | 50.65 | 55.1 | 36.7 | 1.499× | 44.0 | 23.295 |
| MTP | 12K | 256 | 12416 | 5562.68 | 52.98 | 52.6 | 35.7 | 1.474× | 42.1 | 23.537 |
| MTP | 12K | 500 | 12538 | 5570.18 | 53.05 | 52.6 | 35.7 | 1.473× | 42.1 | 23.553 |

Additional invariants:
- All MTP rows: speedup ≥ 1.40× (HARD); ceiling ≤ 1.60× (SOFT).
- Acceptance rate α ≥ 0.90 per cycle (HARD).
- Draft overhead < 12 ms (SOFT).
- MTP weight overhead ≤ 0.46 GiB (Q4_0 draft GGUF).

**Failure modes**: Catches alpha degradation, draft model weight corruption, expert union miscalculation.

### TC-04-03: TTFT Across Cache States

**Purpose**: Validate prefill performance across cold / prefix / warm scenarios
**Runner**: `tests/bench/wl-04.rs` → `MultiTurnRunner`
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Cache state | cold, prefix-2K, warm-turn-2+ | - | Three distinct prefill regimes |
| Prefill size | 4K, 8K | tokens | Compute-bound threshold |
| Prefix length | 0, 2048 | tokens | Radix hit path |

**Pass criteria** (Cartesian Cache state × Prefill; binary GiB; compute-bound regime at large T):

| Cache State | T | T_eff | compute (ms) | BW@105 (ms) | first_decode (ms) | TTFT@105 (ms) | TTFT@135 (ms) | 80% gate@105 (ms) | Mem (GiB) |
|---|---|---|---|---|---|---|---|---|---|
| cold | 4K | 4096 | 409.6 | 210.81 | 26.37 | 436.0 | 430.1 | 545.0 | 23.021 |
| cold | 8K | 8192 | 819.2 | 210.81 | 27.17 | 846.4 | 840.4 | 1058.0 | 23.295 |
| prefix-2K | 4K | 2048 | 204.8 | 100.43 | 26.37 | 231.2 | 225.3 | 289.0 | 23.021 |
| prefix-2K | 8K | 6144 | 614.4 | 150.64 | 27.17 | 641.6 | 635.6 | 802.0 | 23.295 |
| warm | 4K | ~0 | ~0 | ~0 | 26.37 | 26.4 | 20.5 | 33.0 | 23.021 |
| warm | 8K | ~0 | ~0 | ~0 | 27.17 | 27.2 | 21.1 | 34.0 | 23.295 |

**Failure modes**: Catches compute scheduling regression, prefix miss, expert pre-eviction.

### TC-04-04: Grammar-Constrained Tool Calls

**Purpose**: Verify structured output generation correctness under grammar constraints
**Runner**: `tests/bench/wl-04.rs` → `MultiTurnRunner` (grammar mode)
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Grammar | JSON, tool-call EBNF | type | Two production schemas |
| Output length | 100, 300, 500 | tokens | Early-termination vs long-form |
| Temperature | 0.0, 0.3 | - | Greedy vs sampling constrained |
| Mode | AR, MTP | - | Grammar + MTP interaction |

**Pass criteria** (Cartesian Grammar × Mode; Output and Temperature footnoted as small-effect):

| Grammar | Mode | Reference TPS (no-grammar) | TPS gate (95%, no-regression) | Valid output | Mem chunked (GiB) |
|---|---|---|---|---|---|
| JSON | AR | 36.7 | ≥ 34.9 | 100% | 23.342 |
| JSON | MTP k=2 | 55.1 | ≥ 52.3 | 100% | 23.342 |
| tool-call EBNF | AR | 36.7 | ≥ 34.9 | 100% | 23.342 |
| tool-call EBNF | MTP k=2 | 55.1 | ≥ 52.3 | 100% | 23.342 |

Additional invariants:
- Valid structured output: 100% JSON parse success (HARD).
- Grammar violations: 0 (every token in mask) (HARD).
- finish_reason == "stop" (grammar EOS, not length truncation).
- Output length (100/300/500) and Temperature (0.0/0.3) footnoted: small effect on TPS (< 1%).
- Memory adjustment: +50 MB grammar tables on top of base 23.295 GiB chunked → 23.342 GiB.

**Failure modes**: Catches token mask corruption, EOS misfire, MTP draft rejection under grammar.

### TC-04-05: Prefix Cache Hit Rate and Memory Savings

**Purpose**: Verify radix attention prefix sharing correctness and memory benefit
**Runner**: `tests/bench/wl-04.rs` → prefix-hit validation mode
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Prefix length | 1024, 2048, 4096 | tokens | Partial to large prefix |
| Sessions | 1, 2, 4 | count | Sharing factor |
| Eviction | none, LRU pressure | - | Pin vs evict behavior |

**Pass criteria** (Cartesian Prefix × Sessions × Eviction; pinned prefix; binary GiB):

| Prefix | Sessions | Eviction | KV pool (GiB) | Mem chunked (GiB) | Hit rate | Eviction-pin gate |
|---:|---:|---|---:|---:|---:|---|
| 1024 | 1 | none | 0.559 | 23.295 | 100% | n/a |
| 1024 | 1 | LRU pressure | 0.559 | 23.295 | 100% | pinned not evicted |
| 1024 | 2 | none | 1.106 | 22.850 | 100% | n/a |
| 1024 | 2 | LRU pressure | 1.106 | 22.850 | 100% | pinned not evicted |
| 1024 | 4 | none | 2.202 | 23.946 | 100% | n/a |
| 1024 | 4 | LRU pressure | 2.202 | 23.946 | 100% | pinned not evicted |
| 2048 | 1 | none | 0.559 | 23.295 | 100% | n/a |
| 2048 | 1 | LRU pressure | 0.559 | 23.295 | 100% | pinned not evicted |
| 2048 | 2 | none | 1.106 | 22.850 | 100% | n/a |
| 2048 | 2 | LRU pressure | 1.106 | 22.850 | 100% | pinned not evicted |
| 2048 | 4 | none | 2.202 | 23.946 | 100% | n/a |
| 2048 | 4 | LRU pressure | 2.202 | 23.946 | 100% | pinned not evicted |
| 4096 | 1 | none | 0.559 | 23.295 | 100% | n/a |
| 4096 | 1 | LRU pressure | 0.559 | 23.295 | 100% | pinned not evicted |
| 4096 | 2 | none | 1.106 | 22.850 | 100% | n/a |
| 4096 | 2 | LRU pressure | 1.106 | 22.850 | 100% | pinned not evicted |
| 4096 | 4 | none | 2.202 | 23.946 | 100% | n/a |
| 4096 | 4 | LRU pressure | 2.202 | 23.946 | 100% | pinned not evicted |

Additional invariants:
- TTFT reduction vs no-prefix: proportional to prefix/total (±5%) — 25% for 2K prefix / 8K total.
- Output correctness: identical at temp=0 vs non-prefix (HARD; no KV corruption).
- Pinned prefix never evicted under LRU pressure.

**Failure modes**: Catches radix tree lookup failure, hash collision, incorrect KV reuse.

### TC-04-06: Memory Peak Under Multi-Turn Growth

**Purpose**: Confirm memory stays within 28 GB UMA budget as context grows across turns
**Runner**: `tests/bench/wl-04.rs` → memory tracking mode
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Turns | 1, 3, 5 | count | Context accumulation |
| Output length | 500 | tokens | Maximum per-turn growth |
| Mode | AR, MTP | - | MTP adds draft head overhead |

**Pass criteria** (per Turns × Mode row; Cartesian; chunked target = act × 2; binary GiB):

| Turns | max_ctx | Mode | FA_eff | KV pool (GiB) | Chunked target (GiB) | Full target (GiB) | Hard Ceiling |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 8692  | AR  | 10 | 0.508 | 22.821 | 25.597 | 28 |
| 1 | 8692  | MTP | 11 | 0.559 | 23.295 | 26.070 | 28 |
| 3 | 9954  | AR  | 10 | 0.581 | 22.894 | 25.670 | 28 |
| 3 | 9954  | MTP | 11 | 0.639 | 23.375 | 26.151 | 28 |
| 5 | 11216 | AR  | 10 | 0.654 | 22.967 | 25.743 | 28 |
| 5 | 11216 | MTP | 11 | 0.717 | 23.454 | 26.231 | 28 |

- MTP overhead ≈ +477 MB over AR (draft GGUF; counts in weights term × 1)
- No OOM across any turn configuration
- Headroom (chunked, binding row Turns=5/MTP): ≥ 4.55 GiB; Headroom (full prefill, binding): ≥ 1.77 GiB

**Failure modes**: Catches KV leak, activation buffer over-allocation, expert cache bloat.

---

## 13. Test Cases — WL-05 (Production Trace Replay)

### Purpose

WL-05 replays real captured sessions from production coding tools (Cursor, Claude Code,
Copilot) to validate that the engine handles real-world interaction patterns—variable
turn lengths, tool calls interleaved with text, abrupt context switches, and long idle gaps.

### Coverage Spectrum

```
Axis 1: Trace source       [cursor · claude-code · copilot · manual]
Axis 2: Session length     [short 3-5 turns · medium 10-15 turns · long 30+ turns]
Axis 3: Turn type mix      [text-only · tool-heavy · mixed]
Axis 4: Context window     [2K · 8K · 16K tokens at peak]
Axis 5: Idle gap           [0s · 5s · 30s · 120s between turns]
Axis 6: Grammar presence   [none · JSON tool calls · mixed]
```

### TC-05-01: Throughput Fidelity Gate

**Purpose**: Verify production traces achieve same TPS floor as WL-04 (50+ tok/s)
**Runner**: `tests/bench/wl-05.rs` → `TraceReplayRunner`
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Trace source | cursor, claude-code | - | Primary production clients |
| Session length | short, medium, long | turns | Growing context stress |
| Output budget | as-recorded | tokens | Faithful replay |

**Pass criteria** (per Source × Length row; Cartesian; targets = 80% × TPS_roofline @ 105; binary GiB):

| Source | Length | ctx | output | ctx_avg | step_BW (MB) | TPS@105 | Median target 80% | P5 floor | Mem chunked (GiB) |
|---|---|---|---|---|---|---|---|---|---|
| cursor      | short  | 2K  | 500 | 2298  | 2732.44 | 38.4 | ≥ 30.7 | ≥ 28.0 | 23.037 |
| cursor      | medium | 8K  | 500 | 8442  | 2858.32 | 36.7 | ≥ 29.4 | ≥ 28.0 | 23.295 |
| cursor      | long   | 16K | 500 | 16634 | 3026.18 | 34.7 | ≥ 27.8 | ≥ 28.0 | 23.827 |
| claude-code | short  | 2K  | 500 | 2298  | 2732.44 | 38.4 | ≥ 30.7 | ≥ 28.0 | 23.037 |
| claude-code | medium | 8K  | 500 | 8442  | 2858.32 | 36.7 | ≥ 29.4 | ≥ 28.0 | 23.295 |
| claude-code | long   | 16K | 500 | 16634 | 3026.18 | 34.7 | ≥ 27.8 | ≥ 28.0 | 23.827 |

⚠️ At 16K, median 80% target (27.8) is below absolute P5 floor (28.0) — flag for spec reconciliation.
- Single turn floor: ≥ 20 tok/s (absolute minimum)
- Trace completion: 100% (no errors/timeouts)

**Failure modes**: Catches context-dependent TPS regression, tool-call processing stalls.

### TC-05-02: TTFT Under Production Patterns

**Purpose**: Validate first-token latency matches real-user perception requirements
**Runner**: `tests/bench/wl-05.rs` → `TraceReplayRunner`
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Turn position | first, mid-session, after-idle | - | Cold vs warm vs re-warm |
| Context at turn | 2K, 8K, 16K | tokens | Prefill scaling |
| Idle gap before turn | 0s, 5s, 30s, 120s | seconds | Cache eviction pressure |

**Pass criteria** (per Position × Context row; Cartesian; 80% gate = 1.25 × TTFT@105; binary GiB):

| Position | Context | T | compute (ms) | BW@105 (ms) | first_decode (ms) | TTFT@105 (ms) | 80% gate (ms) | Mem chunked (GiB) |
|---|---|---|---|---|---|---|---|---|
| first / cold       | 2K  | 2048  | 204.8  | 210.81 | 26.02 | 230.8  | 288.5  | 23.037 |
| first / cold       | 8K  | 8192  | 819.2  | 210.81 | 27.22 | 846.4  | 1058.0 | 23.295 |
| first / cold       | 16K | 16384 | 1638.4 | 210.81 | 28.80 | 1667.2 | 2084.0 | 23.827 |
| mid-session / warm | 2K  | ~0    | ~0     | ~0     | 26.02 | 26.0   | 32.5   | 23.037 |
| mid-session / warm | 8K  | ~0    | ~0     | ~0     | 27.22 | 27.2   | 34.0   | 23.295 |
| mid-session / warm | 16K | ~0    | ~0     | ~0     | 28.80 | 28.8   | 36.0   | 23.827 |
| after-idle         | 2K  | 2048  | 204.8  | 210.81 | 26.02 | 230.8  | 288.5  | 23.037 |
| after-idle         | 8K  | 8192  | 819.2  | 210.81 | 27.22 | 846.4  | 1058.0 | 23.295 |
| after-idle         | 16K | 16384 | 1638.4 | 210.81 | 28.80 | 1667.2 | 2084.0 | 23.827 |

**Failure modes**: Catches state invalidation after idle, KV eviction timing issues.

### TC-05-03: Tool Call Fidelity

**Purpose**: Verify tool-call heavy traces produce valid structured output
**Runner**: `tests/bench/wl-05.rs` → `TraceReplayRunner` (tool validation mode)
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Tool call density | low (<20%), medium (20-50%), high (>50%) | % of turns | Grammar pressure variation |
| Tool schema | file_edit, terminal_run, search | type | Real production schemas |
| Interleaving | consecutive tools, text-tool-text | pattern | State machine transitions |

**Pass criteria** (per Density × Schema row; Cartesian; functional gates; chunked target act×2 + 50 MB grammar = 23.342 GiB):

| Density | Schema       | JSON validity | Schema match | Partial tool calls | Grammar mode | TPS no-regression vs 8K AR | Mem (GiB) |
|---|---|---|---|---|---|---|---|
| low    | file_edit    | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| low    | terminal_run | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| low    | search       | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| medium | file_edit    | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| medium | terminal_run | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| medium | search       | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| high   | file_edit    | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| high   | terminal_run | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |
| high   | search       | 100% | 100% | 0 | correct | ≥ 34.9 | 23.342 |

**Failure modes**: Catches grammar state leak between turns, tool schema mismatch.

### TC-05-04: Long Session Stability

**Purpose**: Validate engine stability over 30+ turn sessions without degradation
**Runner**: `tests/bench/wl-05.rs` → `TraceReplayRunner`
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Session length | 30, 50 | turns | Endurance |
| Context growth | linear, bursty | pattern | Different accumulation shapes |
| Memory | tracked per turn | GB | Leak detection |

**Pass criteria** (per Length × Pattern row; Cartesian; T5 reference TPS = 55.06 → 90% retention gate ≥ 49.6):

| Length (turns) | Pattern | TPS retention vs T5 | Memory growth/turn | GDN state coherence | OOM events | Peak chunked target (GiB) |
|---|---|---|---|---|---|---|
| 30 | linear | ≥ 90% (≥ 49.6 tok/s) | ≤ 5 MB/turn | no corruption | 0 | ≤ 24.19 |
| 30 | bursty | ≥ 90% (≥ 49.6 tok/s) | ≤ 5 MB/turn | no corruption | 0 | ≤ 24.19 |
| 50 | linear | ≥ 90% (≥ 49.6 tok/s) | ≤ 5 MB/turn | no corruption | 0 | ≤ 24.49 (SOFT) |
| 50 | bursty | ≥ 90% (≥ 49.6 tok/s) | ≤ 5 MB/turn | no corruption | 0 | ≤ 24.49 (SOFT) |

**Failure modes**: Catches memory leak, GDN state drift, KV cache fragmentation.

### TC-05-05: Trace Corpus Coverage Audit

**Purpose**: Ensure trace corpus represents real production diversity
**Runner**: Offline validation script (no engine required)
**Parameter spectrum**:

| Dimension | Minimum Coverage | Unit |
|-----------|-----------------|------|
| Trace sources | >= 2 distinct clients | sources |
| Total turns across corpus | >= 100 | turns |
| Tool-call turns | >= 20% of total | % |
| Max context in any trace | >= 8K tokens | tokens |
| Sessions with idle > 30s | >= 3 | sessions |

**Pass criteria**:
- Corpus meets all minimum coverage thresholds
- No single source represents > 70% of traces
- At least one trace exercises peak context (>= 12K)

**Failure modes**: Insufficient corpus diversity → false confidence in WL-05 pass.

---

## 14. Test Cases — WL-07 (MTP Speculative Decode)

### Purpose

WL-07 isolates MTP speculative decoding performance on coding prompts. Unlike WL-04
(multi-turn with grammar + prefix), WL-07 is single-turn, long-output, and
specifically measures the decode speedup ratio. It cross-validates WL-04's MTP
claims in a controlled single-turn environment.

### Coverage Spectrum

```
Axis 1: Prompt length      [1K · 4K · 8K tokens]
Axis 2: Output length      [256 · 512 · 1024 tokens]
Axis 3: Draft tokens (k)   [1 · 2 · 3]
Axis 4: Radix cache        [off · on (cold) · on (warm hit)]
Axis 5: Temperature        [0.0 · 0.3 · 0.7]
Axis 6: Prompt type        [rust-impl · python-sort · mixed-lang]
```

### TC-07-01: MTP Speedup vs AR Baseline (Primary Gate)

**Purpose**: Validate MTP achieves target speedup over AR in controlled single-turn decode
**Runner**: `tests/bench/wl-07.rs` → `MultiTurnRunner` (single_turn fixture)
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Prompt length | 1K, 8K | tokens | Short vs long prefill |
| Output length | 512 | tokens | Canonical output budget |
| Mode | AR, MTP (k=2) | - | Paired comparison |
| Iterations | 3-10 | count | Statistical stability |

**Pass criteria** (per Prompt × Mode row; Cartesian; targets = 80% × TPS_roofline @ 105; binary GiB):

| Prompt | Mode | ctx_avg | round_BW (MB) | ms@105 | TPS@105 | AR ref | Speedup | Target 80% (tok/s) | Mem (GiB) |
|---|---|---|---|---|---|---|---|---|---|
| 1K | AR       | 1280 | 2711.58 | 25.83 | 38.7 | —    | —      | 31.0 | 22.844 |
| 1K | MTP k=2  | 1280 | 4878.14 | 46.46 | 60.0 | 38.7 | 1.550× | 48.0 | 22.844 |
| 8K | AR       | 8448 | 2858.45 | 27.22 | 36.7 | —    | —      | 29.4 | 23.299 |
| 8K | MTP k=2  | 8448 | 5318.75 | 50.66 | 55.1 | 36.7 | 1.499× | 44.0 | 23.299 |

- Speedup ceiling: ≤ 1.65× (SOFT — anomaly → measurement error)
- CV across iterations: < 10% (SOFT — statistical stability)

**Failure modes**: Catches draft model regression, acceptance rate collapse, measurement noise.

### TC-07-02: Acceptance Rate Stability

**Purpose**: Validate constant acceptance rate alpha across prompt types and lengths
**Runner**: `tests/bench/wl-07.rs` → MTP instrumentation mode
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Prompt type | rust-impl, python-sort, mixed | - | Language-dependent token distributions |
| Prompt length | 1K, 4K, 8K | tokens | Context influence on predictions |
| Temperature | 0.0, 0.3 | - | Sampling impact on acceptance |
| Output length | 512, 1024 | tokens | Sustained acceptance over long generation |

**Pass criteria** (per Length × Temp row; Cartesian; binary GiB):

| Length | Temp | ctx_avg | α target            | E[acc] | TPS_MTP@105 | Mem (GiB) |
|---|---|---|---|---|---|---|
| 1K | 0.0 | 1280 | ≥ 0.92 (mean 0.928) | 2.789 | 60.0 | 22.844 |
| 1K | 0.3 | 1280 | ≥ 0.87              | 2.627 | 56.5 | 22.844 |
| 4K | 0.0 | 4352 | ≥ 0.92              | 2.789 | 57.8 | 23.027 |
| 4K | 0.3 | 4352 | ≥ 0.87              | 2.627 | 54.4 | 23.027 |
| 8K | 0.0 | 8448 | ≥ 0.92              | 2.789 | 55.1 | 23.299 |
| 8K | 0.3 | 8448 | ≥ 0.87              | 2.627 | 51.9 | 23.299 |

- Alpha std dev (across tokens) < 0.03 (SOFT — stability within run)
- Min single-cycle alpha ≥ 0.85 (HARD — no catastrophic burst)

**Failure modes**: Catches draft-base distribution divergence, temperature sensitivity, context poisoning.

### TC-07-03: Radix Interaction with MTP

**Purpose**: Validate MTP correctness when radix prefix cache is active
**Runner**: `tests/bench/wl-07.rs` → radix + MTP combined mode
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Radix | off, on-cold, on-warm-hit | - | Cache state interaction |
| Prompt length | 8K | tokens | Canonical WL-07 shape |
| Output length | 512 | tokens | Standard decode |
| Iterations | 2 (warm = iter 2+) | - | First vs subsequent |

**Pass criteria** (per Radix State row; binary GiB):

| Radix State  | TPS@105 (tok/s) | TTFT@105 (ms) | TPS no-regression gate | Output equivalence (temp=0) | Mem (GiB) |
|---|---|---|---|---|---|
| off          | 55.1 | 846.4 | (baseline)        | bit-identical (ref) | 23.299 |
| on-cold      | 55.1 | 846.4 | ≥ 55.1            | bit-identical       | 23.299 |
| on-warm-hit  | 55.1 |  27.2 | ≥ 55.1            | bit-identical       | 23.299 |

- No suffix-replay path bugs (known WL-07-specific issue area)

**Failure modes**: Catches radix-MTP interaction bugs, suffix replay corruption, KV aliasing.

### TC-07-04: Draft Token Count Sensitivity (k=1,2,3)

**Purpose**: Validate optimal k=2 selection and characterize k sensitivity
**Runner**: `tests/bench/wl-07.rs` → draft-k sweep mode
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Draft tokens k | 1, 2, 3 | - | Optimality validation |
| Prompt length | 8K | tokens | Fixed context |
| Output length | 512 | tokens | Fixed output |

**Pass criteria** (per k row; ctx_avg=8448; AR ref=36.73 tok/s; binary GiB):

| k | M=k+1 | E_union | round_BW (MB) | round_ms@105 | E[acc] | TPS_MTP@105 | Speedup | Mem (GiB) |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 15.95 | 4113.11 | 39.17 | 1.928 | 49.2 | 1.340×          | 23.299 |
| 2 | 3 | 23.26 | 5318.75 | 50.66 | 2.789 | 55.1 | 1.499×          | 23.299 |
| 3 | 4 | 30.53 | 6521.93 | 62.11 | 3.588 | 57.8 | 1.572× (theor.) | 23.299 |

- k=2 must be highest speedup measured (confirms roofline optimality analysis)
- k=3 measured-style ~54% accept regresses TPS to ~24 tok/s (per per-WL §5.5); production k=2

**Failure modes**: Catches draft head scaling inefficiency, verify BW explosion at higher k.

### TC-07-05: Temperature Impact on MTP Efficiency

**Purpose**: Characterize MTP degradation under non-zero temperature
**Runner**: `tests/bench/wl-07.rs` → temperature sweep
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Temperature | 0.0, 0.3, 0.7, 1.0 | - | Full sampling spectrum |
| Prompt type | rust-impl | - | Fixed prompt |
| Output length | 512 | tokens | Fixed output |
| k | 2 | - | Optimal setting |

**Pass criteria** (per Temp row; 8K, k=2, AR ref=36.7; binary GiB):

| Temp | α     | E[acc] | TPS_MTP@105 | Speedup | Min speedup gate | Min α gate | Mem (GiB) |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.928 | 2.789 | 55.1 | 1.499× | 1.40× | 0.92 | 23.299 |
| 0.3 | 0.870 | 2.627 | 51.9 | 1.412× | 1.30× | 0.87 | 23.299 |
| 0.7 | 0.780 | 2.388 | 47.1 | 1.283× | 1.15× | 0.78 | 23.299 |
| 1.0 | 0.650 | 2.073 | 40.9 | 1.114× | 1.05× | 0.65 | 23.299 |

- MTP must never be slower than AR at any temperature (speedup ≥ 1.0×)
- Graceful degradation (no cliff between adjacent temperatures)

**Failure modes**: Catches draft-base temperature mismatch, sampling rejection spikes.

### TC-07-06: Cross-WL Speedup Gate (WL-07 vs WL-01 AR)

**Purpose**: Validate MTP speedup holds when compared against WL-01 short-context AR baseline
**Runner**: `tests/bench/wl-07.rs` + `tests/bench/wl-01.rs` (cross-WL comparison)
**Parameter spectrum**:

| Parameter | Value | Unit | Rationale |
|-----------|-------|------|-----------|
| WL-01 AR TPS | measured | tok/s | Short-context reference |
| WL-07 MTP TPS | measured | tok/s | Long-context MTP |
| Speedup floor | 1.0x | ratio | From baselines JSON |

**Pass criteria** (1 row, cross-WL gate):

| Comparison              | WL-07 MTP TPS@105 | WL-01 AR TPS@105 | Speedup floor | Gate                     |
|-------------------------|-------------------|------------------|---------------|--------------------------|
| WL-07 MTP vs WL-01 AR   | 55.1              | 39.1             | 1.0×          | WL-07 MTP ≥ 39.1 tok/s   |

- If WL-07 MTP TPS < WL-01 AR TPS: INVESTIGATE (MTP overhead exceeding benefit)

**Failure modes**: Catches systemic MTP regression where overhead outweighs speculative benefit.

### TC-07-07: GDN State Correctness Under MTP

**Purpose**: Verify GDN linear attention state updates correctly during MTP cycles
**Runner**: `tests/bench/wl-07.rs` → state validation mode
**Parameter spectrum**:

| Parameter | Range | Unit | Rationale |
|-----------|-------|------|-----------|
| Output length | 256, 512, 1024 | tokens | State accumulation depth |
| Rejection scenario | forced (temp=high) | - | State rollback on reject |
| k | 2 | - | Standard draft depth |

**Pass criteria** (per Output row; ctx_avg per output; binary GiB):

| Output | ctx_avg | round_BW (MB) | round_ms@105 | TPS_MTP | Determinism (temp=0)        | State rollback         | Mem (GiB) |
|---|---|---|---|---|---|---|---|
| 256  | 8320 | 5310.89 | 50.58 | 55.1 | bit-identical MTP on/off | rolls back pre-draft | 23.279 |
| 512  | 8448 | 5318.75 | 50.66 | 55.1 | bit-identical            | rolls back           | 23.295 |
| 1024 | 8704 | 5334.47 | 50.80 | 54.9 | bit-identical            | rolls back           | 23.327 |

- State drift after 1024 tokens: 0 (no detectable drift)

**Failure modes**: Catches GDN state save/restore bug on draft rejection, accumulation drift.

---

## Appendix A: Hardware and Model Reference

### Hardware

- Platform: Intel Panther Lake iGPU SKU1
- Memory: 28 GB UMA LPDDR5x, 135 GB/s peak bandwidth
- Compute: 60 TFLOPs FP16
- Storage: NVMe Gen4 x4, 7 GB/s read
- Ridge point: 60 TFLOPs / 135 GB/s = 444 FLOP/byte

### Model

- Qwen3.6-35B-A3B (35B MoE, 256 experts top-8, ~3B active/token)
- Architecture: 30 GDN (linear attention) + 10 FA (full GQA) layers
- hidden_size: 2048, num_layers: 40, head_dim: 256
- Full attention: 16 Q-heads, 2 KV-heads (GQA ratio 8:1)
- Linear attention: 16 key heads, key_dim=128; 32 value heads, value_dim=128
- MTP: Built-in 1-layer draft, k=2 optimal, alpha=0.928 (constant, measured)
- KV cache: 10 FA layers only, 20480 bytes/token (bf16)
- GDN state: 63 MB/session (recurrent, no context growth)

### Q4_K_M (UD) Quantization

| Component | Quant | B/w | Per-Layer Size | Layers | Total |
|-----------|-------|-----|----------------|--------|-------|
| Embedding | Q8_0 | 1.0625 | 515.3 MB | 1 | 515.3 MB |
| LM Head | Q6_K | 0.8125 | 394.1 MB | 1 | 394.1 MB |
| GDN attn (QKV+gate+ssm_out) | Q8_0 | 1.0625 | 25.5 MB | 30 | 765.0 MB |
| FA attn (Q+K+V+O) | Q8_0 | 1.0625 | 27.6 MB | 10 | 276.2 MB |
| MoE gate_exps | Q4_K | 0.5625 | 144.0 MB | 40 | 5,760.0 MB |
| MoE up_exps | Q4_K | 0.5625 | 144.0 MB | 40 | 5,760.0 MB |
| MoE down_exps | Q5_K | 0.6875 | 176.0 MB | 40 | 7,040.0 MB |
| Router (gate_inp) | F32 | 4.0 | 2.0 MB | 40 | 80.0 MB |
| Shared expert (gate+up+down) | Q8_0 | 1.0625 | 3.2 MB | 40 | 127.6 MB |
| SSM params + conv1d | mixed | — | 6.8 MB | 40 | 273.6 MB |
| Norms | F32 | 4.0 | ~0.01 MB | ~101 | 0.8 MB |
| **TOTAL** | — | — | — | — | **~22.135 GB** (skill-verified GGUF file size) |

---

## Appendix B: Roofline Derivations

> **Units**: All sizes in decimal MB (1 MB = 10^6 bytes). Bandwidth in GB/s = 10^9 bytes/s.
> Hardware BW: 135 GB/s = 135,000 MB/s. ctx_avg = 8192 + 500/2 = 8442.

### B.1 Decode Bandwidth (Per-Token, C_avg=8442)

```
Component breakdown (per AR decode step):

  GDN attention weights (30L, Q8_0):
    qkv + gate + ssm_out:                            765.0 MB

  FA attention weights (10L, Q8_0):
    q + k + v + output:                              276.2 MB

  Routers (F32, 40L):
    40 x 256 x 2048 x 4 / 10^6:                      80.0 MB

  Shared experts (Q8_0, 40L):
    40 x 3 x 512 x 2048 x 1.0625 / 10^6:           127.6 MB

  Active routed experts (8 of 256, 40L):
    Per-layer total (256 experts): 466.4 MB
    Active 8/256: 40 x (8/256) x 466.4 =            583.0 MB

  LM head (Q6_K):
    248320 x 2048 x 0.8125 / 10^6:                  394.1 MB

  SSM/conv1d misc (40L):
                                                     273.6 MB

  GDN state (30L, read + write, f32):
    126.0 MB (30 × ~4.2 MB recurrent R+W)             126.0 MB

  Norms (F32):
                                                       0.8 MB

  KV cache (10 FA layers, bf16, C=8442):
    10 x 2(K+V) x 2 heads x 256 dim x 2 bytes x 8442 / 10^6:
    10 x 20480 x 8442 / 10^6 =                      172.9 MB

  ────────────────────────────────────────────────────────────
  TOTAL DECODE BW (v2 formula, f32 GDN):           2,921.33 MB
```

### B.2 TPS Derivation

```
@ 135 GB/s (spec peak):
  Time per token = 2,921.33 MB / 135,000 MB/s = 21.64 ms
  TPS (100% roofline) = 1000 / 21.64 = 46.2 tok/s
  TPS (80% target)    = 46.2 x 0.80  = 37.0 tok/s

@ 105 GB/s (measured under decode):
  Time per token = 2,921.33 MB / 105,000 MB/s = 27.82 ms
  TPS (100% measured) = 1000 / 27.82 = 35.9 tok/s
  TPS (80% target)    = 35.9 x 0.80  = 28.8 tok/s  ← THRESHOLD

Arithmetic Intensity check:
  AI_decode = FLOPs_per_token / bytes_per_token
            ~ 2 x active_params / decode_BW
            ~ 2 x 3 x 10^9 / (2921.33 x 10^6) ~ 2.1 FLOP/byte
  AI_decode (2.1) << ridge (444) => MEMORY-BANDWIDTH BOUND (confirmed)
```

### B.3 Prefill FLOPs (T=8192)

```
1. Linear attention projections (30 layers):
   attn_qkv:  30 x 2 x 8192 x 2048 x 8192 = 8.25 TFLOPs
   attn_gate: 30 x 2 x 8192 x 2048 x 4096 = 4.12 TFLOPs
   ssm_out:   30 x 2 x 8192 x 4096 x 2048 = 4.12 TFLOPs
   Subtotal linear projections:              16.49 TFLOPs

2. Full attention projections (10 layers):
   attn_q:      10 x 2 x 8192 x 2048 x 8192 = 2.75 TFLOPs
   attn_k:      10 x 2 x 8192 x 2048 x  512 = 0.17 TFLOPs
   attn_v:      10 x 2 x 8192 x 2048 x  512 = 0.17 TFLOPs
   attn_output: 10 x 2 x 8192 x 4096 x 2048 = 1.37 TFLOPs
   Subtotal full projections:                  4.47 TFLOPs

3. Full attention score computation (T^2 term, 10 layers):
   QK^T:    10 x 16_heads x 2 x 8192 x 8192 x 256 = 5.50 TFLOPs
   Score*V: 10 x 16_heads x 2 x 8192 x 8192 x 256 = 5.50 TFLOPs
   Subtotal attention scores:                        10.99 TFLOPs

4. MoE experts (40 layers, 8 active per token):
   Per expert/token FLOPs = 2 x (512x2048 + 512x2048 + 2048x512) = 6,291,456
   8 experts: 50,331,648 FLOPs/token/layer
   40 layers x 8192 tokens: 40 x 8192 x 50,331,648 = 16.50 TFLOPs

5. Shared experts (40 layers):
   Per layer: 8192 x 2 x 3 x 512 x 2048 = 51.5 GFLOPs
   40 layers:                               2.06 TFLOPs

TOTAL PREFILL: 16.49 + 4.47 + 10.99 + 16.50 + 2.06 = 50.52 TFLOPs

AI_prefill = 50.52 x 10^12 / (22,135 x 10^6) = 2,283 FLOP/byte
AI_prefill (2,395) >> ridge (444) => COMPUTE BOUND (confirmed)
```

### B.4 TTFT Derivation

```
Prefill time (compute-bound) = 50.52 TFLOPs / 60 TFLOPs/s = 0.842s

First decode token (at C=8192, v2 formula):
  BW = step_BW(8192) = 2685.35 + 0.02049 × 8192 = 2,853.18 MB
  Time = 2,853.18 / 135,000 = 21.13 ms

TTFT (100% roofline) = 0.842 + 0.021 = 0.863s ~ 0.86s
TTFT (80% target)    = 0.863 / 0.80  = 1.079s ~ 1.08s
```

### B.5 Prefix Cache TTFT Derivation (2048-token prefix)

```
With 2048 tokens pre-cached in KV:
  New tokens to prefill: 8192 - 2048 = 6144

  Linear projections: 16.49 x (6144/8192) = 12.37 TFLOPs
  Full attn projections: 4.47 x (6144/8192) = 3.35 TFLOPs
  Full attn T^2: 6144 new tokens attend to all 8192 context
    QK^T:    10 x 16 x 2 x 6144 x 8192 x 256 = 4.12 TFLOPs
    Score*V: 10 x 16 x 2 x 6144 x 8192 x 256 = 4.12 TFLOPs
    Subtotal: 8.24 TFLOPs
  MoE: 16.50 x (6144/8192) = 12.38 TFLOPs
  Shared: 2.06 x (6144/8192) = 1.55 TFLOPs

  Total with prefix: 12.37 + 3.35 + 8.24 + 12.38 + 1.55 = 37.89 TFLOPs
  Prefill time = 37.89 / 60 = 0.632s

  TTFT (100%) = 0.632 + 0.020 = 0.652s ~ 0.65s
  TTFT (80%)  = 0.652 / 0.80  = 0.815s ~ 0.82s
  Savings vs cold: (0.862 - 0.652) / 0.862 = 24.4% ~ 25%
```

### B.6 MTP Speedup Derivation (k=2)

```
Draft time per token:
  Draft GGUF (1 GDN layer + own Q4_0 LM head, dense FFN): 455.0 MB
  KV cache (shared with base, 10 FA layers, C=8442):    172.9 MB
  Total per draft step:                                  628.0 MB
  Time = 628.0 / 135,000 = 4.65 ms

  k=2 draft total: 2 x 4.65 = 9.30 ms

Expert union (birthday problem):
  P(expert NOT selected in 1 token) = (256-8)/256 = 0.96875
  P(expert NOT selected in M=3 tokens) = 0.96875^3 = 0.90918
  E_union(3) = 256 x (1 - 0.90918) = 256 x 0.09082 = 23.25 ~ 23.3

Verify BW:
  Static weights (non-expert, non-dynamic):
    GDN attn: 765.0 + FA attn: 276.2 + SSM/misc: 273.6 +
    Shared exp: 127.6 + LM head: 394.1 + Routers: 80.0 + Norms: 0.8
    Subtotal static: 1,917.3 MB

  Expert union verify:
    Per expert per layer: 466.4 / 256 = 1.822 MB
    23.3 experts x 1.822 MB x 40 layers = 1,698.1 MB

  KV cache (C=8442): 172.9 MB
  GDN state (read+write): 126.0 MB

  Total verify BW: 1,917.3 + 1,698.1 + 172.9 + 126.0 = 3,914.3 MB
  (reference parsed value: 3,914.3 MB — within rounding)

  Verify time: 3,914.3 / 135,000 = 28.99 ms

MTP cycle:
  Total = 9.30 + 28.99 = 38.29 ms
  Round BW = 1,256.0 + 3,914.3 = 5,170.3 MB

Constant acceptance (measured alpha=0.928):
  E[accepted] = 1 + 0.928 + 0.928^2 = 1 + 0.928 + 0.861 = 2.789

Speedup derivation:
  Baseline equivalent time: 2.789 tokens x 21.64 ms/tok = 60.35 ms
  MTP cycle time: 38.29 ms
  Speedup = 60.35 / 38.29 = 1.576 ~ 1.58x

Effective TPS (100%) = 2.789 / 0.03829 = 72.8 tok/s
Effective TPS (80%)  = 72.8 x 0.80     = 58.2 tok/s
```

### B.7 Memory Capacity

See §Memory Footprint (single-table policy). Numbers there are derived from
skill `llm-roofline-analyzer` Step 4 paged KV pool + GDN slot pool formulas
with knobs C=1, cushion=3, num_slots=8, MTP=on (FA_layers_eff=11), radix=on.

KV-per-token (decode-side BW reference, not capacity):
```
kv_per_token = 10 × 2 (K+V) × 2 heads × 256 dim × 2 bytes = 20,480 B/tok
```

### B.8 Turn 2+ Warm Cache TTFT (500 new tokens)

```
With warm KV cache from Turn 1 (8692 tokens cached):
  New input: 500 tokens (follow-up code question)
  Total context for attention: 8692 + 500 = 9192 tokens

  Linear projections for 500 tokens:
    (16.49 TFLOPs) x (500/8192) = 1.006 TFLOPs

  Full attn projections for 500 tokens:
    (4.47 TFLOPs) x (500/8192) = 0.273 TFLOPs

  Full attn T^2 (500 new tokens attend to 9192 context):
    10 x 16 x 2 x 500 x 9192 x 256 x 2 = 0.754 TFLOPs

  MoE for 500 tokens:
    (16.50 + 2.06) x (500/8192) = 1.133 TFLOPs

  Total: 1.006 + 0.273 + 0.754 + 1.133 = 3.166 TFLOPs

  AI check (BW-bound vs compute-bound):
    AI_prefill(500) = 3.166 x 10^12 / (22,135 x 10^6) = 143 FLOP/byte
    150 < 444 (ridge) => MEMORY-BOUND at 500 tokens

  BW-bound time (cold experts): 22,135 / 135,000 = 0.164s
  Compute time: 3.166 / 60 = 0.053s

  With expert caching (Turn 1 experts remain in cache):
    Only unique new experts need loading; with high locality:
    Effective BW ~ compute-equivalent time

  Best case (expert-cached): TTFT = 0.053 + 0.020 = 0.073s ~ 0.07s
  Worst case (cold experts):  TTFT = 0.156 + 0.020 = 0.176s ~ 0.18s

  Production target (with GDN state carry + expert caching):
  TTFT Turn 2+ ~ 0.09s (100%), 0.12s (80% target)
```

**Note**: Turn 2+ TTFT assumes effective expert caching from Turn 1
(experts loaded during Turn 1 decode remain partially cached). Without
expert caching, Turn 2+ TTFT degrades to ~0.18s (BW-bound full model load).
