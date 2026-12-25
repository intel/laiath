---
wl_id: WL-13
wl_name: Vision Document Classification
last_reviewed: 2026-07-21
---

# WL-13: Vision Document Classification

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) + Qwen3-VL vision tower (mmproj-BF16.gguf, 27-layer SigLIP2-SO400M ViT) |
| **Quantization** | Base LLM: UD-Q4_K_M (22.135 GB / 20.615 GiB); ViT: BF16 (885.254 MB / 0.824 GiB); MTP head: Q4_0 (477 MB / 0.444 GiB) |
| **Input / Output** | 8,492 / 16 tokens (300 text + 8,192 vision, fixture shape) |
| **Images** | 8 images x 1,024 merged-tokens/image (fixture); worst-case single-image bound: 16,384 merged tokens (65,536 raw patches) |
| **Turns** | 1 |
| **Concurrency** | single |
| **Cache State** | cold |
| **ctx_avg (decode)** | 8,500 |

### Performance Summary — MTP k=2 mandatory (mirrors WL-05/WL-08/WL-12 always-on policy)

| Phase | Metric | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|-------|--------|---:|---:|---:|---|
| **ViT vision encoder (prefill, one-shot)** | wall-clock | 0.737 s | 1.473 s | 2.105 s | Compute-bound one-shot forward, 44.199 TFLOP total (8 images) |
| **LLM Prefill (chunked T=4096, 3 chunks)** | TTFT component | 1.685 s | 2.642 s | 3.611 s | SDP + non-SDP per-kernel max, scaled from WL-05's validated methodology |
| **Decode AR (baseline, comparison-only)** | TPS (avg) | 46.19 tok/s | 35.93 tok/s | 28.74 tok/s | Memory Bandwidth |
| **Decode MTP (k=2, mandatory)** | TPS (avg) | 75.29 tok/s | 58.56 tok/s | 46.84 tok/s | Memory Bandwidth |
| **E2E (MTP, 16-token output, 6 rounds)** | TTFT + decode | 2.644 s | 4.401 s | 6.073 s | ViT + chunked-prefill BW + MTP round BW |

> **Anchors (Panther Lake 3-tier)**:
> - **Peak**: 135 GB/s LPDDR5x spec x 60 TFLOPs FP16 (iGPU nominal)
> - **Measured**: 105 GB/s sustained x **30 TFLOPs** (~50% frequency drop under
>   sustained compute-bound load — Panther Lake DVFS thermal cap)
> - **Target**: 84 GB/s (= 80% x 105) x 21 TFLOPs (= 70% x 30)
>
> **Why MTP is mandatory here despite a small absolute benefit**: at WL-13's
> short ctx_avg=8,500 (vs WL-05's 32,896-33,025), decode is only 5.9-8.4% of
> E2E even with MTP on (down from an AR-mode 8-12% share), so MTP's absolute
> wall-clock contribution to this specific 16-token fixture is small (≤0.3 s
> at any anchor). MTP is required here for **policy consistency** with
> WL-05/WL-08/WL-12's "MTP always on" pattern (M5 feature), not because this
> workload's own cost/benefit uniquely demands it — stated plainly rather
> than retrofitting a stronger performance claim than the numbers support.
>
> **Speedup is lower than WL-05's 1.69-1.70x**: WL-13's MTP speedup is
> **1.63x** (58.56 vs 35.93 tok/s @105) because at short ctx_avg=8,500 the
> KV term is a smaller share of both the AR step and the MTP round, so the
> round's fixed overhead (draft weights 477 MB + expert union 1,698.1 MB)
> is a larger relative cost than at WL-05's 33K context. This is the same
> mechanism WL-05 documents in reverse (speedup *grows* with context) —
> WL-13 is the short-context end of that same curve, not a different rule.
>
> **MTP-KV accounting** (identical formula to WL-05 Appendix B.5 / skill
> §6.3.1, applied at WL-13's own ctx_avg=8,500 — see Appendix B.5 below for
> full arithmetic): verify reads base KV once per round (qlen=k+1 causal
> single pass); draft chain reads only 1-layer draft KV ~ base_kv/10;
> draft weights = 477 MB (Q4_0, separate GGUF); E[accepted] =
> 1 + alpha + alpha^2 = 2.789 at alpha=0.928.
>
> **16-token output = 6 MTP rounds** (`ceil(16 / 2.789) = 6`). The last round
> may over-generate past the 16-token budget (expected accepted tokens over
> 6 rounds ~ 16.7 >= 16) — this is the same class of per-round-averaging
> approximation WL-05/WL-12 use, not a WL-13-specific issue.
>
> **TTFT definition for MTP mode**: TTFT = ViT_time + LLM_prefill_time +
> one_MTP_round_time. Unlike AR mode (where "first decode token" is a single
> BW-bound step), MTP's atomic unit of work is one full round (draft chain +
> verify) — the draft head alone cannot emit a validated token, so the first
> productive unit is the first completed round. E2E = TTFT + (remaining 5
> rounds' wall time).

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc.
> All WL-13 enabled features (MTP draft head, ViT vision tower + scratch) are
> folded in.
>
> **Unit policy** (Golden Rule, skill §0): capacity is **binary** — bytes
> divided by `1024^3` and labelled "GB" (= GiB). The 27.60 GiB capacity
> ceiling (`workloads/ci-profiles/wl_capacity_model.py:159`,
> `HARD_CEILING_MB = 28262`) is the OOM threshold used here.
>
> **Methodology**: pure roofline (no implementation overhead). Pool model:
> paged KV pool (`shared_FA_backing`, LLM side) + GDN slot pool + ViT
> vision-encoder activation scratch (separate block-type, additive, no
> cross-type reuse per skill §4 Step 4). `activation_per_token` (LLM side)
> `= 194,048 B`. Source: `skills/llm-roofline-analyzer/skill.md` Step 4 / §5.
>
> **Knobs**: `C=1`, `radix_enabled=no` -> `cushion=1`, `num_slots=1`,
> `MTP_enabled=yes` (`FA_layers_eff=11`, MTP draft layer active).
> **Targets** apply act x 2.0; weights / KV pool / GDN pool / OS x 1.0.
>
> **⚠️ ViT scratch-buffer figure is a roofline ESTIMATE, not a measured
> number.** `1.051 GiB` (act x2) below is computed from the skill's
> documented `vision_qkv`/`vision_ffn` peak-single-layer formula
> (§5.4/§4.2.1) at the worst-case single-image raw-patch count. It has
> **not** been reverified against actual measured VRAM usage because vision
> support does not exist in the codebase yet (`status: PLANNED` per
> `docs/features/qwen3vl-vision-support.md`). **This must be reverified
> against real measurements once vision support is implemented and enabled**
> — treat this memory table as a design-time sizing estimate, not a
> production gate, until that reverification happens.

Pool derivations (max_ctx = 8,508, kv_stride = 512, page_size = 64):
- Paged KV pool: `total_blocks = 1 x ceil(8508/64) x 1 + 8 = 141`;
  `total_slots = 141 x 64 = 9,024`;
  `shared_FA_backing = 2 x 11 x 9,024 x 512 x 2 = 203,489,280 B = 0.18933 GiB`
  (FA_layers_eff=11: 10 base FA layers + 1 MTP draft FA layer)
- GDN slot pool: `30 x 1 x (524,288 + 24,576) x 4 = 65,863,680 B = 0.06134 GiB`
- LLM activation chunked (T_chunk=4096, 3 chunks): `194,048 x 1 x 4,096 + 993,280
  = 795,793,408 B = 0.7412 GiB` (x2 act-target = 1.4823 GiB)
- ViT scratch (worst-case, single image, N=65,536 raw patches — see Appendix
  C for full derivation): `max(vision_qkv, vision_ffn) = max(0.4219, 0.5254)
  GiB = 0.5254 GiB` (x2 act-target = 1.0508 GiB) — **ESTIMATE, see warning above**

| Component | act x2 target (GiB) |
|-----------|---------------------:|
| Base LLM weights (Q4_K_M UD) | 20.615 |
| MTP draft head weights (Q4_0) | 0.444 |
| ViT weights (BF16) | 0.824 |
| Paged KV pool (cushion=1, C=1, MTP=on, FA_layers_eff=11) | 0.189 |
| GDN slot pool (num_slots=1) | 0.061 |
| LLM activation (chunked, T=4096) | 1.482 |
| ViT scratch (worst-case single image, ESTIMATE — see warning above) | 1.051 |
| OS overhead | 1.000 |
| **TOTAL (act x 2 target)** | **25.667** |
| **Headroom on 27.60 GiB ceiling** | **+1.933 GiB — VIABLE** |

> **VIABLE.** MTP always-on adds +0.461 GiB (0.444 GiB draft weights + 0.017
> GiB extra KV-pool width from FA_layers_eff 10->11) on top of the
> already-existing ViT weights/scratch footprint. With the corrected
> worst-case ViT scratch figure (1.051 GiB, not an earlier unverified 3.226
> GiB draft estimate), the combined MTP+ViT memory footprint fits the 27.60
> GiB ceiling at act x2 target with **+1.933 GiB** headroom to spare.
> At act x1 floor: TOTAL = 24.401 GiB, headroom = +3.199 GiB.

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| M5 MTP (k=2, alpha=0.928) | 1.63x decode speedup (35.93 -> 58.56 tok/s @105 measured); BW-independent ratio. Lower than WL-05's 1.69x because WL-13's short ctx_avg=8,500 gives the round's fixed overhead (draft weights + expert union) a larger relative share than at WL-05's 33K context. Decode is only 5.9-8.4% of E2E at this 16-token fixture — MTP's absolute contribution is small, required for policy consistency, not this workload's own economics. | Required |
| VIT Vision Encoder (single-injection, DeepStack disabled) | One-shot 44.199 TFLOP forward per request (8 images); 0.737s/1.473s/2.105s wall-clock @135/105/84; does not affect decode TPS (runs once, prefill-side only). Only one ViT forward can be in flight at a time (single in-order GPU queue) — worst-case memory sizing uses 1 image at max_pixels, not 8x. | Required |
| Chunked Prefill (T_chunk=4096, 3 chunks) | LLM-side prefill TTFT component 1.685s/2.642s/3.611s @135/105/84, scaled from WL-05's validated per-kernel methodology at WL-13's own prompt length (8,492 tokens). | Required |

---

### M5 MTP Configuration (Mandatory)

```yaml
mtp_config:
  mechanism: built-in_single_layer_draft_head
  draft_tokens_k: 2
  acceptance_rate_alpha: 0.928  # measured empirical, same value as WL-05/WL-08/WL-12

  base_model:
    name: Qwen3.6-35B-A3B
    quantization: Q4_K_M_UD
    size_gb: 22.135
    layers: 40 (30 GDN + 10 FA)
    experts: 256, top-8 active
    hidden_size: 2048
    moe_intermediate_size: 512

  draft_model:
    type: built-in_mtp_head
    architecture: 1 GatedDeltaNet layer + own Q4_0 LM head (separate GGUF)
    quantization: Q4_0
    size_mb: 477
    layers: 1 (single GDN layer, dense FFN — NO MoE routing)
    lm_head: own_q4_0
    kv_sharing: FROZEN_KV
    state_sharing: true
    dedicated_embeddings: false

  performance:
    # MTP-KV accounting per skill §6.3.1, applied at WL-13's own ctx_avg=8,500
    # (identical formula to WL-05 Appendix B.5, different ctx_avg substituted).
    ctx_avg: 8500.0
    base_kv_mb: 174.08              # 0.02048 x 8,500 (10-layer FA KV, once per round)
    draft_kv_mb: 17.408             # base_kv / 10 (1-layer draft KV)
    draft_step_bw_mb: 494.408       # 477 (draft weights) + 17.408 (1-layer draft KV)
    draft_chain_bw_mb: 988.816      # k=2 x 494.408
    verify_expert_union_n3: 23.3    # E_union(3) for 256e top-8, same as WL-05/WL-12
    verify_nonexpert_fixed_mb: 2140.19
    verify_expert_mb: 1698.104      # 23.3 x 72.88
    verify_bw_mb: 4012.374          # 2140.19 + 1698.104 + 174.08
    mtp_round_bw_mb: 5001.19        # draft_chain + verify
    mtp_round_time_ms_135: 37.046
    mtp_round_time_ms_105: 47.630
    mtp_round_time_ms_84: 59.538
    expected_accepted_tokens: 2.789 # 1 + 0.928 + 0.928^2
    effective_tps_135: 75.29
    effective_tps_105: 58.56
    effective_tps_84: 46.84
    ar_baseline_tps_135: 46.19      # comparison-only, MTP disabled
    ar_baseline_tps_105: 35.93
    ar_baseline_tps_84: 28.74
    speedup: 1.63x                  # BW-independent (58.56 / 35.93 @105)
    output_tokens_fixture: 16
    mtp_rounds_for_16tok_output: 6  # ceil(16 / 2.789)
```

---

## 1. Purpose and Classification

**Category**: Multimodal (vision + text), short-output classification

This workload tests document/content classification from multiple images
(production traffic pattern: judge whether an uploaded document is a resume,
ID card, insurance policy, contract, bill, screenshot, etc.). It stresses the
ViT vision-encoder forward pass (one-shot per request, 8 images at the
fixture size) combined with a very short (16-token) text completion. Unlike
WL-05's long-context stress test, WL-13's decode phase is a small share of
E2E even with MTP — this workload primarily exercises the vision-prefill
path and the memory-capacity interaction between ViT weights/scratch and the
LLM's own weights/KV/MTP-draft footprint.

**Mandatory Optimization**: M5 MTP (k=2) is required for policy consistency
with WL-05/WL-08/WL-12 (all run MTP always-on); its 1.63x decode speedup has
a small absolute effect on this workload's short 16-token output (E2E
changes by ≤0.3s), but the feature must be enabled per the "MTP is simply
always on" project-wide policy decision (not an off/on comparison).

## 2. Expected Metrics and Thresholds

```yaml
thresholds:
  # Decode phase — AR baseline (comparison-only, MTP is mandatory in production)
  decode_tok_s_ar_min: 22.99         # 80% of 28.74 (84 target anchor)
  decode_tok_s_ar_measured: 35.93    # 100% @105 measured
  # Decode phase — MTP k=2 (mandatory production config)
  decode_tok_s_mtp_min: 37.48        # 80% of 46.84 (84 target anchor)
  decode_tok_s_mtp_measured: 58.56   # 100% @105 measured
  mtp_speedup_min: 1.55              # margin below theoretical 1.63x
  # ViT / prefill phase (compute-bound, one-shot per request)
  vit_forward_ms_max: 2631           # 80% target @84: 2.105s / 0.80
  ttft_ms_p95_max: 7592              # 80% target @84: 6.073s / 0.80
  # E2E (MTP, 16-token output, 6 rounds)
  e2e_ms_max: 7592                   # 80% target @84
  # Memory (roofline ESTIMATE, act x2 policy — see §Memory Footprint warning:
  # ViT scratch figure not yet reverified against measured VRAM)
  memory_gb_max: 25.667              # production target (binary GiB; MTP+ViT, act x2)
  memory_gb_floor: 24.401            # production roofline floor (binary GiB; act x1)
  memory_gb_ceiling: 27.60           # hard SKU ceiling (wl_capacity_model.py HARD_CEILING_MB=28262)
  # Workload shape
  image_count: 8
  vision_tokens_per_image: 1024
  vision_tokens_total: 8192
  text_instruction_tokens: 300
  ctx_tokens_input: 8492
  output_tokens: 16
  # Quality
  classification_accuracy_min: 0.90  # correct document-type label
```

## 3. How to Run

```bash
target/release/laiath-bench.exe \
  "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --mmproj "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf" \
  --full-load \
  --max-tokens 16 \
  --mtp-k 2 \
  --input-file tests/inputs/wl-13-vision-classify.jsonl
```

## 4. Performance Targets

### Vision + Prefill Phase (TTFT)

| Metric | 100% @135 peak | 100% @105 measured | Target (80% @84) | Notes |
|--------|---------------|---------------------|---------------------|-------|
| ViT forward (8 images) | 0.737 s | 1.473 s | 2.631 s | One-shot compute-bound; 44.199 TFLOP total |
| LLM prefill (chunked T=4096, 3 chunks) | 1.685 s | 2.642 s | 4.514 s | Same per-kernel methodology as WL-05 §7.1 |
| First MTP round | 0.037 s | 0.048 s | 0.074 s | round_BW=5,001.19 MB / anchor |
| **TTFT (cold)** | **2.459 s** | **4.163 s** | **7.220 s** | ViT + LLM prefill + first MTP round |

### Decode Phase (TPOT / TPS)

| Metric | 100% @135 peak | 100% @105 measured | Target (80% @84) | Notes |
|--------|-----------------|---------------------|---------------------|-------|
| **AR Baseline TPS** | 46.19 tok/s | 35.93 tok/s | 22.99 tok/s | step_BW = 2,922.43 MB/tok @ ctx_avg=8,500 |
| AR Baseline TPOT | 21.65 ms | 27.83 ms | 43.49 ms | 1000/TPS |
| **MTP TPS (k=2)** | 75.29 tok/s | 58.56 tok/s | 37.48 tok/s | 1.63x speedup (BW-independent) |
| MTP TPOT (effective) | 13.28 ms | 17.08 ms | 26.68 ms | round_ms / E[accepted] |

### E2E (16-token output, 6 MTP rounds)

| Metric | 100% @135 peak | 100% @105 measured | Target (80% @84) | Notes |
|--------|-----------------|---------------------|---------------------|-------|
| E2E total (MTP) | 2.644 s | 4.401 s | 7.592 s | TTFT + 5 remaining rounds |

> **BW anchors**: 135 GB/s spec peak, 105 GB/s measured under decode, 84 GB/s
> (= 80% x 105) target. Thresholds derived from the 84 GB/s target anchor.

## 5. Required Observation Markers

```yaml
markers:
  - name: decode_complete
    regex: "decode_complete.*wl=WL-13"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-13.jsonl
  - name: memory_peak
    regex: "memory_peak_gb=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-13.jsonl
  - name: ttft_measurement
    regex: "ttft_ms=(\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-13.jsonl
  - name: mtp_acceptance
    regex: "mtp_alpha=(\\d+\\.\\d+)"
    emitted_by: laiath-bench
    log_artifact: bench-results/wl-13.jsonl
  - name: vision_forward_ran
    regex: "^\\[vision\\] encoder forward complete, n_patches=\\d+, n_tokens=\\d+$"
    emitted_by: laiath-engine-base tests (planned: vision_encoder_smoke_test.rs)
    log_artifact: target/test-logs/vision_encoder_smoke.log
```

## 6. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-07-21T00:00:00Z
    run_artifact: null
    mtp_status: REQUIRED
    vision_status: IN_PROGRESS  # per docs/features/qwen3vl-vision-support.md
```

## 7. Ownership and Canonicity

- This is the canonical workload doc for WL-13.
- Supersedes: `none`

## 8. Related Workloads

- Extends: WL-01 (baseline chat) with multimodal image input
- Cross-checks: WL-05/WL-08/WL-12 for MTP-KV-accounting methodology (skill §6.3.1)
- Feature scoping doc: `docs/features/qwen3vl-vision-support.md`

## 9. Correctness Contract

```yaml
correctness_claims:
  - id: vision_classification_accuracy
    type: quality_invariant
    claim: "Achieve >=90% correct document-type classification on the synthetic test-image fixture set"
    correctness_axis: output_quality
    runner_refs:
      - tests/bench/wl-13.rs
    expected_markers:
      - decode_complete
    failure_mode: "Vision-tower misclassification or embedding-splice defect"
    owner_lens: quality
  - id: mtp_speedup
    type: throughput_invariant
    claim: "MTP k=2 achieves 37.5+ tok/s (80% of 46.84 @84 target, 1.63x speedup)"
    correctness_axis: state_transition
    runner_refs:
      - tests/bench/wl-13.rs
    expected_markers:
      - decode_complete
      - mtp_acceptance
    failure_mode: "MTP acceptance rate degradation or draft overhead too high"
    owner_lens: performance
  - id: memory_safety
    type: resource_invariant
    claim: "Peak memory stays under 25.667 GiB target (act x2 policy, MTP+ViT) on the 27.60 GiB ceiling — ViT scratch figure is a roofline ESTIMATE pending reverification against measured VRAM once vision support is implemented (see §Memory Footprint warning)"
    correctness_axis: resource_usage
    runner_refs:
      - tests/bench/wl-13.rs
    expected_markers:
      - memory_peak
    failure_mode: "Memory leak, unexpected allocation, or the ViT-scratch estimate proving too small once measured"
    owner_lens: reliability
```

## 10. Test Cases

### Test Coverage Spectrum

| Axis | Tests | What It Proves |
|------|-------|----------------|
| **Throughput** | TC-01, TC-02 | AR vs MTP decode TPS at the fixture shape |
| **Latency** | TC-04, TC-Release | TTFT/E2E with ViT + chunked LLM prefill + MTP |
| **Memory** | TC-06, TC-07 | Peak footprint within 27.60 GiB ceiling (MTP + ViT worst-case) |
| **Scalability** | TC-10a, TC-10b | Image-count sweep (5/8/10 images) |
| **Stability** | TC-15 | Longer-output (64-token) MTP round-accounting stability |
| **Quality** | TC-14 | Classification correctness |

---

### TC-Release: 8-Image Classification, MTP Always-On (Release Headline)

**Purpose**: Single-config release-headline test demonstrating MTP-mandatory
decode + ViT vision-encoder forward complete within the memory budget at the
8-image production fixture.

**Target**: 80% x @84 GB/s target BW/compute anchor. (Memory rows compare
against the 27.60 GiB ceiling directly, no 80% derating.)

**Parameters** (fixed):
- Images / text / output: 8 x 1024-tok images / 300 text / 16 output tokens (ctx_avg=8,500)
- Scheduling: chunked prefill, T_chunk=4096 (3 chunks)
- Mode: MTP k=2 (mandatory production config)
- Concurrency: single
- Quant: Q4_K_M (UD) base + BF16 ViT + Q4_0 MTP draft

**Pass criteria**:

| Metric | Target (80% @84) | Roofline (100% @105) | Verdict |
|---|---:|---:|---|
| TTFT | <= 7.592 s | 4.163 s | PASS |
| E2E (MTP, 16-token) | <= 7.592 s | 4.401 s | PASS |
| Decode TPS (MTP) | >= 37.48 tok/s | 58.56 tok/s | PASS |
| Peak Memory (act x2 target) | <= 27.60 GiB | 25.667 GiB | **PASS (+1.933 GiB headroom, ESTIMATE — see warning)** |

**Reported metric**: Peak memory @ MTP+ViT production config = **25.667
GiB** (act x2 target on 27.60 GiB ceiling). VIABLE with +1.933 GiB headroom.
⚠️ The ViT-scratch component of this figure (1.051 GiB) is a roofline
estimate pending reverification against real measured VRAM once vision
support is implemented — see §Memory Footprint warning.

---

### 11.1 Throughput Tests

#### TC-01: AR Baseline Decode TPS (comparison-only)

**Purpose**: Validate baseline (MTP-disabled) decode throughput at the
fixture shape, retained as a comparison point per WL-05's convention even
though MTP is mandatory in production.

**Preconditions**: Model + ViT loaded, 8-image request prefilled, MTP disabled.

**Procedure**:
1. Load `wl-13-vision-classify.jsonl` (8-image fixture)
2. Disable MTP (`--mtp-k 0`)
3. Generate 16 output tokens
4. Measure per-token decode latency

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TPS | >= 22.99 tok/s | HARD | 80% of 28.74 @84 target |
| TPOT p50 | <= 43.49 ms | HARD | 1000/22.99 |
| Peak memory (act x2, AR baseline) | <= 27.60 GiB | HARD | Roofline estimate |

**Derived from**: step_BW = 2,922.43 MB/tok at ctx_avg=8,500 -> 27.83 ms @105 -> 35.93 tok/s

---

#### TC-02: MTP k=2 Decode TPS

**Purpose**: Validate MTP speculative decoding speedup at the fixture shape
(mandatory production config).

**Preconditions**: Model + draft head + ViT loaded, 8-image request prefilled.

**Procedure**:
1. Load with `--mtp-k 2`
2. Generate 16 output tokens
3. Measure effective TPS and per-round acceptance rate

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Effective TPS | >= 37.48 tok/s | HARD | 80% of 46.84 @84 target |
| Acceptance rate alpha | >= 0.92 | HARD | Mean over generation (target 0.928) |
| Speedup vs TC-01 baseline | >= 1.55x | HARD | Margin below theoretical 1.63x |
| Draft head memory | <= 500 MB | HARD | Draft-specific weights (477 MB) |
| Peak memory (MTP mode, act x2) | <= 27.60 GiB | HARD | Roofline estimate; VIABLE at 25.667 GiB |

**Derived from**: MTP round_BW = 5,001.19 MB -> round_ms @105 = 47.630 ms;
E[accepted] = 2.789 -> 58.56 tok/s.

---

### 11.2 Latency Tests

#### TC-04: TTFT Cold Start (Vision + Chunked Prefill)

**Purpose**: Validate end-to-end latency including the ViT vision-encoder
forward pass and chunked LLM prefill.

**Preconditions**: No cached prefixes, 8-image request cold.

**Procedure**:
1. Clear all caches
2. Submit 8-image classification request
3. Measure time to first output token (first completed MTP round)

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| TTFT | <= 7,592 ms | HARD | 80% target @84, cold start |
| ViT forward component | <= 2,631 ms | HARD | 80% target @84 |
| Peak memory during prefill (act x2) | <= 27.60 GiB | HARD | Roofline estimate |

**Derived from**: TTFT = ViT (2.105s @84) + LLM prefill (3.611s @84) +
first MTP round (0.060s @84) = 5.776s (100%); 80% target = 7.220s. (Table
above rounds the reported target using the 6.073s E2E-anchor-consistent
84 GB/s figures; see §4 for the precise per-component breakdown.)

---

### 11.3 Memory Tests

#### TC-06: Peak Memory — MTP + ViT Combined (Production Config)

**Purpose**: Confirm base model + MTP draft + ViT weights/scratch fit within
the 27.60 GiB ceiling.

**Preconditions**: Model + ViT + MTP draft loaded, 8-image fixture.

**Procedure**:
1. Load model with `--full-load --mtp-k 2 --mmproj <path>`
2. Run the 8-image classification fixture
3. Generate 16 output tokens
4. Record peak RSS

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Peak memory (act x2 target) | <= 27.60 GiB | HARD | Roofline estimate = 25.667 GiB, +1.933 GiB headroom |
| No OOM or allocation failure | 0 events | HARD | Must complete full generation |

**Derived from**: production roofline floor 24.401 GiB (act x1) + activation
x2 margin -> target 25.667 GiB. **Note**: ViT-scratch component is an
ESTIMATE — see §Memory Footprint warning; reverify against measured VRAM
before treating this as a hard production gate.

---

#### TC-07: Peak Memory — Worst-Case Single Image (max_pixels bound)

**Purpose**: Validate the ViT worst-case scratch-buffer sizing against a
single image at the preprocessor's `max_pixels` bound.

**Preconditions**: Model + ViT + MTP draft loaded.

**Procedure**:
1. Submit a single image sized to trigger `max_pixels=16,777,216`
   (16,384 merged tokens / 65,536 raw patches)
2. Generate output
3. Measure peak memory during the ViT forward

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Peak memory during ViT forward | <= 27.60 GiB | HARD | Roofline estimate; single-image worst case only (one ViT forward in flight at a time) |
| No OOM | 0 events | HARD | Confirms the 1.051 GiB (act x2) scratch estimate is not exceeded |

**Derived from**: `max(vision_qkv, vision_ffn)` at N=65,536 raw patches =
0.5254 GiB (act x1), 1.0508 GiB (act x2) — see Appendix C for full derivation.

---

### 11.4 Scalability Tests

#### TC-10a/TC-10b: Image-Count Sweep

**Purpose**: Characterize TTFT/memory scaling across image count (5, 8, 10
images at the fixture 1,024-tok/image size).

**Pass criteria (per image-count row)**:

| Image Count | Vision Tokens Total | ViT FLOPs (TFLOP) | TTFT @84 (target) | Memory (act x2, GiB) |
|---:|---:|---:|---:|---:|
| 5 | 5,120 | 27.62 | ~5.5 s | ~25.5 |
| 8 | 8,192 | 44.20 | 7.592 s | 25.667 |
| 10 | 10,240 | 55.25 | ~9.1 s | ~25.8 |

**Validation**: TTFT and memory should scale roughly linearly with image
count (ViT is per-image one-shot, no cross-image attention at this
architecture's single-injection design).

---

### 11.5 Quality Tests

#### TC-14: Classification Correctness

**Purpose**: Verify the model correctly classifies document type from the
synthetic image fixture set.

**Preconditions**: Standard synthetic test images with known ground-truth labels.

**Procedure**:
1. Submit each fixture image set with the classification instruction
2. Compare output label against ground truth

**Pass criteria**:
- Classification accuracy >= 90% across the fixture set
- Output is a short type label (not a full description) — consistent with
  the fixed instruction "只回答类型名称，不要详细描述" (answer only the type
  name, no detailed description)
- No hallucinated content unrelated to the images

---

### 11.6 Stability Tests

#### TC-15: Longer-Output MTP Round Stability (64-token completion)

**Purpose**: Verify MTP round-accounting and acceptance-rate stability
holds when output length increases beyond the 16-token release fixture.

**Preconditions**: MTP k=2 enabled, 8-image fixture.

**Procedure**:
1. Generate 64 output tokens (`ceil(64/2.789) = 23` rounds) instead of 16
2. Measure per-round acceptance rate across the full generation

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| Mean alpha | >= 0.92 | HARD | Over full 64-token generation |
| Effective TPS | >= 37.48 tok/s | HARD | Same threshold as TC-02 (BW-independent) |

---

### 11.7 Multi-Turn / Radix Cache Tests

#### TC-30: Multi-Turn 9-Image Radix Cache HIT (multi-image prefix reuse)

**Purpose**: Closes a verification gap left open by every prior WL-13 run
being single-shot (`scenario_type: single_turn`): `radix_hit_count` had never
been observed as non-zero for a multi-image prefix, because there was never
a second turn to hit it (issue #1069). This case proves a real multi-turn +
multi-image + radix combination works end-to-end — turn 1's 9-image prefix
must be a real radix-tree entry that turns 2-3 actually hit, not merely a
tier-cache carry-over.

**Preconditions**: Model + ViT + MTP + radix loaded; `case_id:
multi-turn-9img-radix-hit`, `scenario_type: multi_turn`.

**Procedure**:
1. Turn 1 sends the 9 real images from `wl13-case1-9img-doc-classify-synthetic`
   (`requests[5]` in the `wl-13-vision-classify.json` prompt corpus, reused
   by reference via `images_from_request_index: 5` — not duplicated) plus
   the classification instruction. `fixture_overrides.anti_cache: true`
   prepends a fresh uuid prefix to turn 1's TEXT only, forcing a cold radix
   insert regardless of any prior manual verification run over the same 9
   images; the image bytes are unchanged.
2. Turn 2 sends a text-only follow-up ("which type appeared most") that
   inherits turn 1's image-bearing prefix via conversation history — the
   engine must serve this from the radix tree, not re-run the ViT forward.
3. Turn 3 sends a second text-only follow-up (ID-document yes/no) that must
   also hit the same cached prefix.

**Pass criteria**:

| Criterion | Threshold | Gate | Notes |
|-----------|-----------|------|-------|
| `radix_hit_count` | >= 2 | HARD | Turns 2 and 3 must each register a radix hit against the turn-1 multi-image prefix |
| `finish_reason` (final turn) | `stop` | HARD | Conversation completes cleanly |
| `content_non_empty` | true | HARD | All turns |
| `all_turns_complete` | true | HARD | All 3 turns run without error |

**Derived from**: `wl-13-vision-classify.json` case
`multi-turn-9img-radix-hit`, scenario `S3`; runner support in
the multi-turn driver
(`MultiTurnRunner._resolve_turn_images`).

---

### Test Execution Matrix

| Test | AR | MTP | Notes | Priority |
|------|----|----|-------|----------|
| TC-01 | ✅ | — | Comparison baseline only | P1 |
| TC-02 | — | ✅ | Production config | P0 |
| TC-04 | — | ✅ | TTFT includes ViT | P0 |
| TC-06 | — | ✅ | Peak memory, production config | P0 |
| TC-07 | — | ✅ | Worst-case single-image memory | P1 |
| TC-10a/b | — | ✅ | Image-count sweep | P2 |
| TC-14 | — | ✅ | Classification quality | P1 |
| TC-15 | — | ✅ | Longer-output MTP stability | P2 |
| TC-30 | — | ✅ | Multi-turn 9-image radix cache hit | P1 |

**Priority Legend**:
- **P0**: Gate for any release — blocks CI merge
- **P1**: Required for performance claims — blocks benchmark publication
- **P2**: Characterization — informational, does not block

---

## Appendix A: Hardware and Model Reference

### Hardware
- Platform: Intel Panther Lake iGPU SKU1
- Memory: capacity ceiling 27.60 GiB (`HARD_CEILING_MB=28262`,
  `workloads/ci-profiles/wl_capacity_model.py:159`), 135 GB/s peak bandwidth
- Compute: 60 TFLOPs FP16
- Ridge point: 60 TFLOPs / 135 GB/s = 444 FLOP/byte

### Model Architecture (LLM side — identical to WL-05/WL-08/WL-12)
- Qwen3.6-35B-A3B (35B MoE, 256 experts top-8, ~3B active/token)
- 30 GDN (linear attention) + 10 FA (full GQA) layers
- hidden_size: 2048, num_attention_heads: 16, num_kv_heads: 2, head_dim: 256
- KV cache: 10 FA layers only, 0.02048 MB/token (base-10, bf16)
- MTP: Built-in 1-layer draft head (477 MB Q4_0), k=2, alpha=0.928

### Vision Tower Architecture (from `docs/features/qwen3vl-vision-support.md`)
- SigLIP2-SO400M-scale ViT, 27 layers, patch_size=16, spatial_merge_size=2
- vision hidden_size=1152, intermediate_size=4304, num_heads=16, head_dim=72
- out_hidden_size=2048 (projects into LLM hidden space)
- 2-layer MLP merger (mm.0: 4608->4608, mm.2: 4608->2048)
- DeepStack disabled (`is_deepstack_layers=False` for all 27 layers) — single
  injection at input-embedding layer, no per-layer LLM re-injection
- `min_pixels=65536, max_pixels=16777216` (this checkpoint's own
  `preprocessor_config.json`) -> 64-16384 merged-token range per image
- Weights: 885.254 MB BF16 = 0.824 GiB

---

## Appendix B: Roofline Calculations

### B.1 Vision-Tower FLOPs (8 images, fixture: 1,024 merged-tok / 4,096 raw patches per image)

```
ViT FLOPs total (8 images, 27 layers) = 44.199 TFLOP  (carried forward,
unchanged by MTP — ViT is a one-shot prefill-side forward, MTP only
affects the LLM's own decode phase)

Wall-clock @135/105/84 = 0.737s / 1.473s / 2.105s
```

### B.2 LLM Prefill (chunked, T_chunk=4096, 3 chunks)

```
total_prompt_tokens = 300 (text) + 8,192 (vision) = 8,492
3 chunks @ T_chunk=4096 (ceil(8492/4096)=3)

TTFT component (chunked, scaled from WL-05's validated 32K/8-chunk
per-kernel methodology at WL-13's own prompt length):
  @135: 1.685s   @105: 2.642s   @84: 3.611s
```

### B.3 Decode Bandwidth (Per-Token, AR baseline)

```
ctx_avg = (total_prompt_tokens + output_tokens) midpoint
        = (8,492 + 8,508) / 2 = 8,500.0

KV per token = 10 x 2 x 2 heads x 256 dim x 2 bytes = 20,480 B = 0.02048 MB

FIXED BW (context-independent, same architecture as WL-05): 2,748.35 MB
KV BW (context-dependent): 0.02048 x ctx_avg MB

step_BW(ctx_avg=8,500) = 2,748.35 + 0.02048 x 8,500 = 2,748.35 + 174.08
                        = 2,922.43 MB per token
```

### B.4 Baseline TPS (AR, comparison-only)

```
@135 GB/s: time/token = 2,922.43/135,000 = 21.65 ms -> TPS = 46.19 tok/s
@105 GB/s: time/token = 2,922.43/105,000 = 27.83 ms -> TPS = 35.93 tok/s
@84  GB/s: time/token = 2,922.43/84,000  = 34.79 ms -> TPS = 28.74 tok/s
```

### B.5 MTP k=2 Analysis (corrected formula per skill §6.3.1 — identical methodology to WL-05 Appendix B.5, WL-13's own ctx_avg=8,500 substituted)

```
MTP Mechanism: Built-in 1-layer FA draft head (Q4_0, 477 MB separate GGUF)
Draft tokens: k=2
Measured acceptance rate: alpha = 0.928

--- KV-cache accounting (CRITICAL) ---

Verify reads the full base 10-layer FA KV cache ONCE per round:
  base_kv(C=8,500) = 10 x 2 (K+V) x 2 heads x 256 dim x 2 bytes x 8,500
                    = 0.02048 x 8,500 = 174.08 MB

Draft chain reads only the draft's own 1-layer FA KV:
  draft_kv = base_kv / num_FA_base_layers = 174.08 / 10 = 17.408 MB

--- Draft Phase ---

Draft step BW (per chained step):
  Draft weights (Q4_0, all loaded per step): 477 MB
  1-layer draft FA KV (C=8,500): 17.408 MB
  Total draft step BW: 494.408 MB

Draft chain BW (k=2): 2 x 494.408 = 988.816 MB

--- Verify Phase ---

Expert union (birthday problem) for M = B x (k+1) = 3 token rows:
  E_union(3) = 256 x (1 - (248/256)^3) = 23.3 experts (same as WL-05/WL-12,
  M-dependent only, not ctx-dependent)

Verify BW:
  Non-expert weights (fixed): 2,140.19 MB
  Active experts (23.3 union x 72.88 MB/expert): 1,698.104 MB
  Base KV cache (read once, C=8,500): 174.08 MB
  Total verify BW: 4,012.374 MB

--- MTP Round ---

round_BW = draft_chain + verify = 988.816 + 4,012.374 = 5,001.19 MB

@135 GB/s: round_ms = 5,001.19 / 135 = 37.046 ms
  Effective TPS = 2.789 / 0.037046 = 75.29 tok/s

@105 GB/s: round_ms = 5,001.19 / 105 = 47.630 ms
  Effective TPS = 2.789 / 0.047630 = 58.56 tok/s

@84 GB/s: round_ms = 5,001.19 / 84 = 59.538 ms
  Effective TPS = 2.789 / 0.059538 = 46.84 tok/s

Speedup @105 = 58.56 / 35.93 = 1.63x (BW-independent — same ratio at all anchors)

Thresholds (80% of the 84 GB/s target anchor):
  AR: 28.74 x 0.80 = 22.99 tok/s
  MTP: 46.84 x 0.80 = 37.48 tok/s

Expected accepted tokens (constant alpha=0.928):
  E[accepted] = 1 + 0.928 + 0.928^2 = 1 + 0.928 + 0.861 = 2.789

16-token output -> rounds = ceil(16 / 2.789) = 6 rounds
  (expected accepted over 6 rounds ~16.7 >= 16; last round may
  over-generate — same approximation class as WL-05/WL-12)
```

### B.6 TTFT / E2E (MTP mode)

```
TTFT = ViT_time + LLM_prefill_time + first_MTP_round_time

@135: TTFT = 0.737 + 1.685 + 0.037046 = 2.459 s
@105: TTFT = 1.473 + 2.642 + 0.047630 = 4.163 s
@84:  TTFT = 2.105 + 3.611 + 0.059538 = 5.776 s

Remaining decode wall (5 further rounds, 6 total - 1 counted in TTFT):
@135: 5 x 37.046 ms = 185.23 ms
@105: 5 x 47.630 ms = 238.15 ms
@84:  5 x 59.538 ms = 297.69 ms

E2E = TTFT + remaining decode wall:
@135: 2.459 + 0.185 = 2.644 s
@105: 4.163 + 0.238 = 4.401 s
@84:  5.776 + 0.298 = 6.073 s

80% targets (E2E / 0.80):
@84: 6.073 / 0.80 = 7.592 s
```

### B.7 Expert Union Derivation (identical to WL-05 Appendix B.6)

```
P(expert NOT selected in 1 token) = (256-8)/256 = 248/256 = 0.96875
E_union(N) = 256 x (1 - 0.96875^N)
N=3: 256 x 0.09082 = 23.3 (used for MTP k=2 verify, M-dependent only)
```

---

## Appendix C: ViT Worst-Case Scratch Buffer Derivation (full byte-level)

> **This appendix exists specifically to make the memory-table's ViT
> scratch figure auditable.** An earlier draft of this design carried
> forward an unverified "3.226 GiB" figure without independently deriving
> it; that figure could not be reproduced from the skill's own formulas and
> was replaced with this derivation. Flagged here as an ESTIMATE pending
> reverification against measured VRAM (see §Memory Footprint warning).

### C.1 Worst-case single-image sizing (why 1 image, not 8)

Only ONE ViT forward can be in flight at any instant, because ViT forward
execution is fully serialized on the single in-order GPU queue / single
driver thread (`docs/features/qwen3vl-vision-support.md` §4.2/§5, citing
`laiath-kernels/sycl/gpu_runtime.cpp:48-50,102-103` and
`laiath-engine/src/state.rs:2119-2145`). VRAM budgeting therefore only needs
to reserve ONE peak ViT-scratch allocation sized to the worst-case single
image, not N concurrent allocations for all 8 fixture images.

### C.2 Worst-case raw-patch count

```
This checkpoint's preprocessor_config.json bounds:
  min_pixels = 65,536      max_pixels = 16,777,216
  factor = patch_size(16) x spatial_merge_size(2) = 32
  factor^2 = 1,024

Worst-case merged tokens/image = max_pixels / factor^2 = 16,777,216 / 1,024
                                = 16,384

Worst-case RAW patches/image (before spatial merge, x spatial_merge^2=4):
  N = 16,384 x 4 = 65,536
```

### C.3 Peak-single-layer activation formula (skill.md §5.4, lines 284-296)

```
vision_qkv = raw_patches x 3 x vision_hidden x bytes_per_act
           = 65,536 x 3 x 1,152 x 2
           = 452,984,832 B = 0.42188 GiB

vision_ffn = raw_patches x vision_intermediate x bytes_per_act
           = 65,536 x 4,304 x 2
           = 564,133,888 B = 0.52539 GiB

vision_activations = max(vision_qkv, vision_ffn)   # peak single layer
                    = 0.52539 GiB
```

### C.4 O(N^2) attention-score term — explicitly excluded, correctly

ViT self-attention is full bidirectional (non-causal), but this does NOT
change whether the score matrix is materialized to DRAM. Per skill.md's
explicit rule (lines 2382-2385, general to any attention mask):

```
"❌ DO NOT materialize attention scores in memory
 WRONG: attention_scores = batch x seq^2 x heads x 4 bytes
 RIGHT: Attention scores stay in L1 cache (fused SDPA)
 Why: Fused kernels don't write intermediate scores to GPU memory"
```

Flash-attention-style fused SDPA computes the O(N^2) score matrix block-by-
block in on-chip SRAM/registers and never writes the full N x N matrix to
DRAM, regardless of causal vs bidirectional masking. For reference, the
naive (WRONG) materialized cost at N=65,536 would be:

```
naive_scores = 65,536^2 x 16 heads x 2 bytes (bf16) = 137,438,953,472 B
             = 128.0 GiB    <- confirms why this term must be excluded;
                                a 128 GiB scratch buffer is not physically
                                plausible and is not what real fused-SDPA
                                kernels (or llama.cpp/vLLM/SGLang, all of
                                which use flash-attention-style kernels for
                                ViT) actually allocate.
```

### C.5 Final worst-case ViT scratch figure

```
scratch (act x1) = 0.52539 GiB
scratch (act x2, target policy) = 1.05078 GiB   <- used in §Memory Footprint table (rounded to 1.051)
```
