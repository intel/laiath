---
description: "Markdown template for LAIATH workload validation environment and test result reports."
---

# LAIATH Workload Validation Report

## 1. Test Environment

| Item | Value |
|------|-------|
| GPU | {{GPU_NAME}} |
| Memory | {{GPU_MEM_MB}} MB |
| Model | {{MODEL_ARCH}} ({{MODEL_ID}}) |
| Quantization | {{QUANT}} |
| MTP | {{MTP_STATUS}} |
| Max Context | {{MAX_CTX}} tokens |
| Date | {{DATE}} |
| Git | {{GIT_SHA}} ({{GIT_BRANCH}}) |
| Build | `{{BUILD_CMD}}` |

> Machine info source: GPU init log from laiath-api server startup.
> Device name, global memory, and platform type reported by SYCL runtime via `GpuDevice::init()`.

---

## 2. Capability Matrix

### Feature Reference

| ID | Short Name | Description |
|----|------------|-------------|
| M1 | KV Cache | 2-tier cache: T1 USM (shared memory) -> T2 SSD (persistent). USM architecture — no GPU/CPU copy. |
| M2 | Prefix Cache | Radix tree partial-prefix match for KV cache reuse across similar prompts |
| M3 | Batching | Continuous batching — batched GPU kernel dispatch for N concurrent requests |
| M4 | Sparse Attention | Reserved — no feature currently assigned |
| M5 | MTP | Speculative decode via multi-token prediction head (draft-verify) |
| M6 | Grammar | llguidance-based JSON schema enforcement for tool call output |

### Results

| WL | Scenario | Quality | Performance | Key Metrics | Active Features | Outlook |
|----|----------|---------|-------------|-------------|-----------------|---------|
{{CAPABILITY_MATRIX_ROWS}}

### Summary: {{PASS_COUNT}} PASS / {{XFAIL_COUNT}} XFAIL / {{PENDING_COUNT}} PENDING / {{BLOCKED_COUNT}} BLOCKED

---

## 3. Experiment Details

### Workload Shape

| WL | Usage Pattern | Input | Output | Turns | Concurrency | Cache Profile |
|----|---------------|-------|--------|-------|-------------|---------------|
| WL-01 | Simple Q&A (AR baseline) | 512 | 256 | 1 | Single | Cold start |
| WL-02 | Multi-turn chat | 256/turn (growing) | 256/turn | 5 | Single | Warm from turn 2 (Radix) |
| WL-03 | RAG short context | 2K | 128 | 1 | Single | Warm prefix (cached system prompt) |
| WL-04 | Coding assistant (thesis) | 8K (system+tools+ctx) | 500+ | 3+ | Single | Warm (system+tool schemas) |
| WL-05 | Document summarization | 32K | 512 | 1 | Single | Cold (one-off) |
| WL-06 | Cache hit latency | 512 | 32 | 1 | Single | Full cache hit (KV+state pre-warmed) |
| WL-07 | Parallel sessions | 4x1K | 4x128 | 1 each | 4 parallel | Cold per session, shared system prefix only (per-session prompts are independent — true prefix sharing is BLOCKED-ON-RUNNER per WL-04 prefix-sharing case) |
| WL-08 | SSD-tier cache validation (CI test only) | 512 | 128 | 1 | Single | SSD tier cache restore |

### Performance Target Derivation

Note: targets derived against effective memory bandwidth ~105 GB/s
(78% of 135 GB/s peak — typical LPDDR5x controller efficiency), with the
target rule of S-311 `references/achievable-roofline-penalty.md` (same as
`.laiath/scripts/roofline_basis.py` v2):
- decode 75% (AR) / 65% (MTP or any speculative verify) of the tier-penalized
  roofline, minus 1 point per extra concurrent sequence (max -10);
- prefill 60% at the measured prefill clock.

At 105 GB/s these workloads have an ideal TPOT >= 10 ms, so the tier
penalty is <= ~1% and the penalized roofline is shown equal to the ideal one.
On a high-bandwidth dGPU, recompute it with `scripts/tier_penalty.py`.

| WL | Performance Requirement | How Derived | Roofline Check |
|----|------------------------|-------------|----------------|
| WL-01 | Decode ≥ 31 tok/s (AR, no MTP) | 75% of 40.8 tok/s AR roofline @ 105 GB/s | Achievable on AR baseline alone |
| WL-02 | Decode ≥ 41 tok/s with M2+M5 | 65% (MTP) of 63 tok/s MTP roofline | Requires M2 Radix + M5 MTP |
| WL-03 | Decode ≥ 41 tok/s with M2+M5 | 65% (MTP) of 63 tok/s MTP roofline at 2K context | Requires M2 Radix + M5 MTP |
| WL-04 | Decode ≥ 37 tok/s + WL-04[grammar-tool-calls] passes | 65% (MTP) of 57 tok/s MTP at 8K + tool-call correctness | M1+M2+M5+M6 all required |
| WL-05 | Decode ≥ 29 tok/s + no OOM at 32K | 65% (MTP) of 44.6 tok/s MTP roofline at 32K | M1 cache + M5 MTP |
| WL-06 | TTFT < 25 ms (cache hit) + decode ≥ 42 tok/s | 9.4× TTFT reduction via Radix; 65% (MTP) of 64 tok/s MTP | M2 Radix + M5 MTP |
| WL-07 | Per-session ≥ 17 tok/s at N=4 | 72% (AR, batch 4: 75 - 3) of 23.4 tok/s per-session in batch-4 mode | M3 batching + M2 Radix recommended |
| WL-08 | m1_hit_tier != null + actual_prefill_tokens=0 | NVMe-tier restore correctness (`m1_hit_tier`=6; `m1_hit_tier` / `m1_state_tier` tier codes 0/4/5/6 (0 = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe; 1-3 reserved)); not a TPS test | M1 cache infra |

### Failure Analysis

{{FAILURE_ANALYSIS_SECTIONS}}

---

## 4. Runtime Feature Trace

### How Each Feature Is Detected

Each feature's runtime state is reported via the `FeatureTrace` struct in `laiath_metrics` (engine.rs:74-93):

| Feature | Indicator Fields | Active When | Code Reference |
|---------|-----------------|-------------|----------------|
| M1 KV Cache | `m1_hit_tier` (read) + `m1_stored_tiers` (write). `m1_hit_tier` / `m1_state_tier` tier codes 0/4/5/6 (0 = no reuse, 4 = GPU, 5 = host RAM, 6 = NVMe; 1-3 reserved); null/0 = cache miss (full prefill); `m1_hit_tier` = source tier of the reused KV, `m1_state_tier` = source tier of the reused aux state (GDN snapshot / Gemma4 SWA window), both nonzero only on real reuse; no-such-state vs not-reused: `mem_gdn_state_mb > 0` or arch gemma4. `stored_tiers`: tiers written after completion, [1,2]=USM+SSD, []=skipped (completion=0, prevents poisoned cache) | `hit_tier != null` | engine.rs:579-585 (hit), engine.rs:1488-1492 (store) |
| M2 Prefix Cache | `actual_prefill_tokens` vs `prompt_tokens` | `actual_prefill < prompt` means prefix reused | engine.rs:1500. Currently always equal (not implemented) |
| M3 Batching | `m3_batched_gpu` (bool) | `true` when >1 request enters the same GPU dispatch tick | Wired: derived from `m3_batched_decode_steps > 0` at engine.rs:874-878; counter incremented when `state.rs:474` finds `eligible_batch.len() >= 2` greedy slots and dispatches `forward.rs:4486 batched_decode_n_sessions`. Stays `false` when only one request is in flight or eligible. |
| M5 MTP | `m5_mtp_drafted` + `m5_mtp_accepted` (u32 or null) | `drafted != null` = MTP active; `accepted/drafted` = accept rate | engine.rs:954-955. null when --no-mtp |
| M6 Grammar | `m6_grammar_active` (bool) + `m6_grammar_constrained` (u32) | `active=true` when grammar session created (tool_choice=required/function) | engine.rs:1033 (active), engine.rs:1494 (count) |

### Per-WL Runtime Evidence

Per WL, aggregated across all ACTIVE cases (M1/M2/M3/M5 features fold via OR; M5 telemetry counters via SUM; M6 active = any case asserts m6_grammar_active=true). BLOCKED cases are excluded.

| WL | M1 KV Cache | M2 Prefix | M3 Batch | M4 Sparse | M5 MTP | M6 Grammar |
|----|-------------|-----------|----------|-----------|--------|------------|
{{FEATURE_TRACE_ROWS}}
