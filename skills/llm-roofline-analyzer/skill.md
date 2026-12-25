---
name: llm-roofline-analyzer
description: "Comprehensive LLM roofline analysis across compute capacity, memory bandwidth, and memory capacity for dense, MoE, hybrid linear-attention, multimodal vision+text, and MTP/DFlash/DDTree speculative decoding models. Extracts actual per-tensor quantization from GGUF headers or safetensors headers + quantization_config (never assumes from filename), prices each GEMM at the peak of its MMA format (wider of weight and activation, per activation policy such as W4A4 / W8A8 / weight-only) with online activation quantization, takes hardware numbers per data type from the kernel_optimizer-aligned hardware reference (B70, Panther Lake; internal-only devices under `embargo/`), enforces binary GiB capacity vs decimal GB/s bandwidth units, models MoE expert-union birthday problem and cascading acceptance rates, and produces standardized AI-parsable roofline reports. Use whenever users ask for roofline analysis, TPS/TTFT estimates, memory footprint, hardware sizing, visual token impact, or speculative decoding analysis."
allowed-tools: Read, Write, Glob, Grep, WebFetch, Bash, Agent, AskUserQuestion
---

# LLM Roofline Analyzer

Perform comprehensive roofline analysis for LLM models across three dimensions: compute capacity, memory bandwidth, and memory capacity. This skill produces detailed performance estimates with proper baseline methodology and error-free calculations.

## Critical Principles

### 0. Golden Unit Rule — Memory uses BINARY, BW uses DECIMAL

**This rule is non-negotiable. It is grounded in physics, not convention.**

> 1. **Capacity / "Will it OOM?"** — sum every byte you can name, divide by
>    `1024³`, display as **"GB"** (actually GiB). Compare against the SKU's
>    physical RAM/VRAM capacity, which is also binary. Do **not** care how big
>    the GGUF file is on disk.
>
> 2. **Bandwidth / "Will it be memory-bound?"** — sum every byte loaded per
>    step, divide by `10⁹`, display as **"GB/s"**. Compare against the
>    hardware spec sheet's BW number, which is also decimal.

**Why the split is physical, not stylistic**:

- DRAM capacity is decided by address-line bit count → physically must be a
  power of 2 → "32 GB DIMM" is exactly `32 × 1024³ B = 34,359,738,368 B`
  (= 32 GiB). The "GB" label on the box is a marketing convention that maps
  to GiB. There is no DRAM die that contains exactly `32 × 10⁹` bytes.
  Task Manager / `nvidia-smi` / `cudaMemGetInfo` / `tracker_*_bytes / 1024³`
  all report binary by physical necessity.
- Bandwidth is `clock_GHz × bus_width × DDR_factor`. Clock frequency is
  SI-decimal (`3.0 GHz = 3 × 10⁹ Hz`) by physics. So BW must be decimal.
  Hardware spec sheets (LPDDR5x, PCIe, NVMe, NIC) all decimal.
- Roofline ridge point `peak_TFLOPS × 10¹² / (BW × 10⁹)` requires both
  numerator and denominator to be SI-decimal — the analysis is a
  rate-vs-rate comparison and lives entirely in the decimal world.
- Memory capacity comparison `total_bytes vs SKU_capacity_bytes` requires
  both sides binary — the comparison is against a physical chip.

**Bytes-of-truth rule**: keep all intermediate sums in raw bytes (no GB
unit). Only convert at the final display, using the divisor that matches
the *question being asked*:

| Question | Display | Divisor |
|---|---|---|
| "Will the workload OOM?" | "GB" (= GiB) | `/ 1024³` |
| "Will the workload be BW-bound?" | "GB/s" | `/ 10⁹` |

**SKU capacity numbers** (use these everywhere):

| SKU label | Physical bytes | What to compare against |
|---|---:|---|
| 28 GB UMA (Panther Lake) | `28 × 1024³ = 30,064,771,072 B` | binary; OOM if `total_bytes > this` |
| 32 GB DIMM | `34,359,738,368 B` | binary |
| 16 GB DIMM | `17,179,869,184 B` | binary |
| 135 GB/s peak BW | `135 × 10⁹ B/s` | decimal; ridge math uses this |
| 105 GB/s measured BW | `105 × 10⁹ B/s` | decimal |

**Capacity math always uses raw bytes; pre-converted MB / GB numbers from
the GGUF parser (decimal MB) must be re-multiplied to bytes before adding
to the budget**. For OOM math, multiply decimal MB back by `10⁶` to recover
bytes, then divide by `1024³` to display as GiB.

### 1. No Assumptions on Quantization

**NEVER assume quantization format from model name!** GGUF models like "Q4_K_M" use **mixed-precision quantization**:
- Attention: Often Q8_0 (8.5 bits)
- MoE experts: Often Q4_K/Q5_K (4.5-5.5 bits)
- LM head: Often Q6_K/Q8_0 (6.5-8.5 bits)
- Routers: Often F32 (32 bits)

You MUST extract actual per-tensor quantization from GGUF metadata using `scripts/parse_gguf.py`.

The same rule holds for safetensors checkpoints (MXFP4, FP8, NVFP4, INT4 …): read `quantization_config` (including its ignore / exclude / per-layer lists) and the safetensors headers, per tensor group. The activation format, the MMA format of each GEMM (the wider of weight and activation), the online activation-quantization operators and the block-scale bytes follow [`references/quantization-precision.md`](references/quantization-precision.md). Hardware peaks are **per data type**, from [`references/hardware.md`](references/hardware.md).

### 2. Mandatory Pre-Flight Checks

Before starting calculations, ALWAYS verify:

1. **Quantization format**: Extract from GGUF or confirm with user
2. **Model link**: HuggingFace URL or hf-mirror URL
3. **Input/output lengths**: e.g., "8K input, 1K output"
4. **Concurrency**: Batch size (default: 1 for single session)
5. **Hardware specs**: Compute (TFLOPs), bandwidth (GB/s), capacity (GB)
6. **State frequency** (if linear attention): How often to save state (default: every token, or analyze [1, 32, 128, 512, 1024])
7. **Model identity verification**: After fetching config, confirm:
   - Model name in config matches user's request
   - Architecture parameters are reasonable for model size (e.g., 9B model should have ~40-50 layers)
   - Layer counts, hidden size, vocab size match expected ranges
   - If config fetch fails, try alternative sources (hf-mirror), then **STOP and ask user**
   - **NEVER proceed with a different model's architecture as "reference"**
8. **Pipeline source code verification** (MANDATORY for ALL models, not just MTP/DFlash):
   - **CRITICAL RULE**: NO ASSUMPTIONS, NO GUESSING! Visit HuggingFace model page FIRST for EVERY model:
     - **Step 8.1**: Visit `https://huggingface.co/{org}/{model}` — extract architecture summary, paper links, related draft models, `modeling_*.py`, pipeline examples, and GGUF filenames/URLs.
     - **Step 8.2**: Fetch `config.json` (`raw/main/config.json` or `hf-mirror.com` fallback) and verify all model/draft fields (`backbone_hidden_size`, `num_centroids`, `centroid_intermediate_top_k`, `text_config` draft fields).
     - **Step 8.3**: For MTP/speculative models, repeat Steps 8.1–8.2 for the draft model.
     - **Step 8.4**: Document Base model card, Base config, Draft model card/config, Paper link, and `modeling_*.py` URL in the report header.
     - **Step 8.5**: If ANY source is missing, **STOP immediately** and ask the user — never guess or substitute a similar model.

### 3. MoE Expert Union (Birthday Problem)

For MoE models, NEVER use `top_k × expert_size` for all scenarios:

**Decode (T=1)**:
```
Active BW = top_k × expert_size × num_layers
```

**Prefill (T tokens)**:
```
E_union(T) = num_experts × (1 - (1 - top_k/num_experts)^T)
Expert BW = E_union(T) × expert_size × num_layers
```

### 4. State Management for Recurrent Architectures

For models with linear attention (GatedDeltaNet, Mamba, RWKV):
```
state_size = num_linear_layers × num_key_heads × key_head_dim × value_head_dim × 4 (FP32)
state_BW_per_token = state_size / save_frequency
```
Options: save every token (default), user override `N`, or comparative sweep `[1, 32, 128, 512, 1024]`.

### 5. Multimodal Models (Vision + Text)

- **5.1 Visual Token Calculation** (NOT raw pixels!):
  ```
  patches_h = height / patch_size          # typically 16
  patches_w = width / patch_size
  visual_tokens = (patches_h / spatial_merge) × (patches_w / spatial_merge)   # typically (H/32)×(W/32)
  video_tokens = visual_tokens_per_frame × num_frames
  ```
- **5.2 Vision Config Parameters**: `vision_config.{depth, hidden_size, intermediate_size, out_hidden_size, patch_size, spatial_merge_size}`.
- **5.3–5.5 Pipeline, Memory & TTFT**:
  - `total_memory = text_model + vision_model + KV_cache + state + activations + OS` (`vision_qkv = raw_patches × 3 × vision_hidden × 2`, `vision_ffn = raw_patches × vision_intermediate × 2`).
  - `TTFT = vision_prefill + text_prefill + first_decode` (`vision_prefill = max(FLOPs/compute, vision_BW/bandwidth)`).
- **5.6 Multi-Configuration Comparison**: ALWAYS compare at least 3 configurations (single image, multi-image, video) showing TTFT, TPS, and Memory.

### 6. Achievable Roofline and Targets (TPOT-tier penalty)

Every decode target is taken against the **tier-penalized** roofline, not the **raw roofline (no-penalty roofline)**:
bytes per step / bandwidth, + comm (called ideal roofline / pure ceiling in older text). Roofline % = measured / penalized
roofline; no-penalty roofline % = measured / raw roofline. A % of roofline without
its basis is not a result. Full method and worked examples:
[`references/achievable-roofline-penalty.md`](references/achievable-roofline-penalty.md). Calculator:
`scripts/tier_penalty.py`. Both are the same text and code as the xpu skills Roofline single-card skill.

- **Byte split.** `ma` = routed experts (union over T = batch x verify width) + batch x (KV + recurrent state);
  `dense` = every other weight read per step.
- **Tier.** Per-card raw TPOT, interpolated in log(TPOT); values are eta_ma / eta_dense:

  | raw TPOT (ms) | eta_ma / eta_dense |
  |---|---|
  | >= 20 | 1.00 / 1.00 |
  | 10 | 0.90 / 1.00 |
  | 5 | 0.80 / 0.87 |
  | 4 | 0.78 / 0.84 |
  | 3 | 0.74 / 0.80 |
  | 2.5 | 0.72 / 0.77 |
  | 2 | 0.70 / 0.73 |
  | 1.5 | 0.66 / 0.67 |
  | 1 | 0.57 / 0.57 |
  | 0.75 | 0.50 / 0.50 |
  | <= 0.5 | 0.40 / 0.40 |
  
  Below 5 ms `eta_dense = t / (t + 0.75 ms)` (small per-stage traffic against BW x latency, not a fixed cost);
  below 0.5 ms the 0.5 ms row holds and `below_min_tier=1` asks for an explanation of a missed target.

- **Decay.** `eta' = 1 - (1 - eta) x d(T)`, with d = 1 / 0.833 / 0.667 / 0.167 / 0 at T = 1 / 2 / 4 / 8 / >= 12.
- **Multi-card.** Use the larger of the tier penalty and the multi-card skill's `(ma/hw_eff + dense)/0.9`, then add
  comm; never stack them.
- **Report.** User reports (EXIT-REPORT, perf round summaries, the target verdict) give the penalized roofline and the
  roofline % only; scoring and targets use only these. The raw roofline (no-penalty roofline) and the no-penalty
  roofline % stay in the trace / JSON (`roofline_basis.py` points `decode_bound_raw_tok_s` / `tpot_raw_ms`,
  `ROOFLINE-TIER`, `PERF_RAW_ROOFLINE`, the harness-monitor penalty table) for internal analysis and cross-case
  comparison; give them to the user only when asked.
- **Targets.**
  - Decode: 75% (autoregressive) or 65% (MTP / DSpark / any speculative width) of the penalized roofline, minus 1
    point per extra concurrent sequence, at most minus 10. A speculative bound is per round and includes the draft
    (draft weights + draft LM head per draft call, draft experts + KV; one penalty for the round;
    `references/achievable-roofline-penalty.md` section 1a).
  - Prefill: no tier penalty; 60% of the per-chunk prefill roofline (weights re-read per chunk, int8 x int8 dense
    GEMM FLOPs at the int8 peak and the rest at bf16, causal attention with the prefix (top-k sparse: min(position,
    S) per query plus the indexer), glue at its fused floor by M (hyper-connection sites included), lm_head once)
    **at the measured prefill clock** (compute terms
    x `f_prefill / f_ref`; no clock: x 0.75 with a warning), times the chunk penalty (MoE 0.70 / 0.85 / 1.00 at
    512 / 2048 / 4096; dense 0.94 / 0.97 / 1.00). See `references/achievable-roofline-penalty.md` section 5a.
  - **Prefill raw roofline (no-penalty roofline)** = the per-chunk model of `references/achievable-roofline-penalty.md` section 5a (weights re-read every chunk, glue included, causal attention with the prefix, lm_head once, TP all-reduces) at the reference clock `f_ref`: no `chunk_eta`, no clock scaling. It changes with the chunk, so always report it together with the chunk. The penalized prefill roofline (the gate) = raw x `chunk_eta(C)` with the compute terms at `f_prefill / f_ref`. The chunk is the run's (`roofline_basis.py`: argument, else the arch default, else 512); internal only (trace / JSON), like the decode raw roofline.
- **One implementation.** The LAIATH acceptance gate (`.laiath/scripts/roofline_basis.py` v3,
  `me_perf_roofline.py` `PERF_CLOCK`) implements the same constants. `_test_roofline_basis.py` fails when this
  skill's `scripts/tier_penalty.py` and the gate disagree (the prefill model v3 block is byte-equal, and
  `prefill-plan-equals-gate` checks equal `t_s` and parts over dense, sparse, int8-split, hyper-connection and TP
  cases).

## AI-Friendly Output Requirements

Structure every report for programmatic extraction by downstream AI agents:

1. **Structured YAML/JSON blocks** (`model`, `hardware`, `workload`, `performance`, `constraints`, `bottlenecks`, `optimization_roadmap`).
2. **Consistent key-value pairs**: `**TTFT**: 0.32s`, `**TPS**: 25.1 tok/s`, `**Memory**: 24.56 GB`.
3. **Decision tags**: `[CRITICAL]`, `[BOTTLENECK]`, `[RECOMMENDED]`, `[REQUIRED]`, `[TRADEOFF]`, `[WARNING]`.
4. **Threshold & conditional if-then tables** (`Metric | Value | Threshold | Status | Action If Failed`, `Condition | Action | Expected Result`).

## Report Generation Order (CRITICAL)

**DO NOT write Executive Summary first!** Follow this order:

1. Gather inputs and pre-flight checks
2. Fetch model architecture and extract quantization
3. Perform ALL detailed calculations (memory, bandwidth, TTFT, TPS)
4. Generate detailed sections with calculations
5. **THEN** write Executive Summary using values from step 4
6. Cross-validate: run the mandatory Post-Generation Self-Validation Checklist so summary numbers match detailed sections identically

## Reference Modules (Mandatory Reading by Phase)

Read these companion modules in full when executing the workflow and authoring the report:

- [`references/workflow-and-checklist.md`](references/workflow-and-checklist.md) — Mandatory Post-Generation Self-Validation Checklist (Steps 1–5) and complete 11-step calculation workflow (paged KV pool, GDN slot pool, block-type activation pools, per-kernel chunked/single-shot prefill rooflining at `@60/@30/@21 TF`, MoE BF16 activation memory, offloading, state frequency, multimodal, and MTP).
- [`references/report-structure-and-do-nots.md`](references/report-structure-and-do-nots.md) — Mandatory `REPORT_TEMPLATE.md` layout, AI-parsable Executive Summary schema, Client Device Selling Points structure, batched MTP `FROZEN_KV` verify-vs-draft KV rules, and core "DO NOT" guardrails.
- [`references/multimodal-mtp-and-examples.md`](references/multimodal-mtp-and-examples.md) — Multimodal & MTP/DFlash speculative decoding DO NOTs, DFlash block-diffusion vs DDTree diffusion-draft-tree methodology, key formulas quick reference, worked examples, and report hygiene rules.
- [`references/REPORT_TEMPLATE.md`](references/REPORT_TEMPLATE.md) — Canonical section-by-section markdown template.
- [`references/achievable-roofline-penalty.md`](references/achievable-roofline-penalty.md) — TPOT-tier penalty, batch / speculative decay, multi-card take-the-larger rule, decode and prefill targets, self-checks, worked examples (`scripts/tier_penalty.py`).
- [`references/hardware.md`](references/hardware.md) — Per-device numbers (B70, Panther Lake B390) copied from the kernel_optimizer HW skills: measured read BW as the denominator, per-dtype XMX peaks at the locked clock, clock under sustained load, instruction support → GEMM rate, SKU-variant rule. Internal-only devices: `an internal-only file`.
- [`references/quantization-precision.md`](references/quantization-precision.md) — Weight dtype per tensor group (GGUF / safetensors headers + `quantization_config`), block-scale bytes, activation precision policy, MMA format = wider of weight and activation, online activation quantization as an operator, attention XVE floor, precision table.
