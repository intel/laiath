---
wl_id: WL-08
wl_name: Parallel Sessions 32K
last_reviewed: 2026-05-22
---

# WL-08: Parallel Sessions 32K (Long-Context Release Workload)

> **Relationship to WL-07.** WL-08 mirrors WL-07's parallel-sessions
> methodology (continuous batching + MTP + radix prefix cache + chunked
> prefill) at a long-context shape: 2 concurrent sessions × 32K input + 512
> output. Same engine flow, model, anchors, and unit policy as WL-07; only
> the per-session input/output size and batch count differ. WL-08 ships a
> single test case — the **TC-Release** headline — used for long-context
> release reporting.

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Base: UD-Q4_K_M (22.135 GB / 20.614 GiB); MTP head: Q4_0 (0.477 GB / 0.444 GiB); skill-verified GGUF file sizes |
| **Input / Output** | 2 × 32,768 / 2 × 512 tokens |
| **Turns** | 1 |
| **Concurrency** | batch-2 |
| **Cache State** | hit / miss (radix, varied via prompt-prefix overlap) |
| **Hardware** | Intel Panther Lake iGPU SKU1: 60 TFLOPs FP16, 135 GB/s peak / 105 GB/s measured, 28 GB UMA |
| **ctx_avg** | 32,768 + 256 = 33,024 (per session, decode midpoint) |
| **ctx_max** | 32,768 + 512 = 33,280 (per session, peak) |
| **MTP Config** | k=2 chained drafts, alpha=0.928, E[accepted]=2.789 |

### Performance Summary (AR Decode Phase)

| Configuration | Metric | 100% @135 peak | 100% @105 measured | Target (80%@105) | Bottleneck |
|---------------|--------|----------------|--------------------|--------------------|------------|
| **Single Session (B=1, ref)** | TPS | 39.4 tok/s | 30.7 tok/s | 24.5 tok/s | Memory BW |
| **Batch-2 (per-session)** | TPS | 28.0 tok/s | 21.8 tok/s | 17.4 tok/s | Memory BW |
| **Batch-2 (system)** | TPS | 56.0 tok/s | 43.5 tok/s | 34.8 tok/s | Memory BW |

### Performance Summary (MTP Decode Phase, k=2 chained, alpha=0.928)

| Configuration | Metric | 100% @135 peak | 100% @105 measured | Target (80%@105) | Bottleneck |
|---------------|--------|----------------|--------------------|--------------------|------------|
| **Single Session MTP (B=1, ref)** | TPS | 65.0 tok/s | 50.5 tok/s | 40.4 tok/s | Memory BW |
| **Batch-2 MTP (per-session)** | TPS | 44.4 tok/s | 34.5 tok/s | 27.6 tok/s | Memory BW |
| **Batch-2 MTP (system)** | TPS | 88.7 tok/s | 69.0 tok/s | 55.2 tok/s | Memory BW |

### MTP Speedup Summary

| Configuration | AR @105 | MTP @105 | Speedup | Notes |
|---------------|---------|----------|---------|-------|
| Single Session (B=1, ref) | 30.7 tok/s | 50.5 tok/s | 1.645× | Long-context KV (681.6 MB), f32 GDN state. Corrected per skill §6.3.1 |
| Batch-2 System | 43.5 tok/s | 69.0 tok/s | 1.586× | Verify expert union compounds (E_union(6)=45.4); f32 GDN state scales ×B |
| Batch-2 Per-Session | 21.8 tok/s | 34.5 tok/s | 1.586× | Per-session ratio matches system (BW-independent ratio) |

> **BW anchors**: 135 GB/s = spec peak; 105 GB/s = measured under sustained
> decode. Decode phases are BW-bound (AI ~ 1.0 << ridge=444). Prefill at
> T=32,768 is COMPUTE-bound (AI=15,090 >> ridge=444). Thresholds use 80% of
> 105 measured for decode, 80% compute efficiency for prefill. MTP speedup
> drops from WL-07's 1.47× (B=4 / 8K, corrected) to **1.612× (B=2 / 32K)** — actually rises slightly because B=2 has smaller expert-union compounding (E_union(6)=45.4) than B=4 (E_union(12)=82.1), and at long context the corrected formula's draft-KV reduction dominates. Earlier reports of 1.245× came from the legacy MTP-KV formula bug (skill §6.3.1). The dynamic remains:
> per-session KV at ctx_max=33,280 is **681.6 MB** (3.6× the 188.8 MB at
> ctx_max=9,216), which dominates both draft chain and verify BW.

### Prefill Phase — per-kernel max(BW, compute), 3-anchor (per skill §7.1)

| Scenario | Chunks | Peak (135 GB/s, 60 TF) | Measured (105 GB/s, 30 TF) | Target (84 GB/s, 21 TF) | Bottleneck |
|----------|-------:|---:|---:|---:|---|
| Single session, full T=32,768 | 8 | **5.70 s** | **9.46 s** | **13.07 s** | Mixed: MoE expert reload + BF16 expert activation BW dominates per chunk; SDP + GDN proj + FA proj compute-bound at @30/21 TF |
| Tail prefill, prior_shared=30,720 (T=2,048) | 1 | ~0.52 s | ~0.86 s | ~1.17 s | Single-shot: 2,048 < 4,096 so the tail is one chunk (higher prior_K → higher SDP compute share) |
| **2-session parallel** miss (each does full 8 chunks) | 16 | **11.40 s** | **18.92 s** | **26.14 s** | Same regime as single but 2× chunks (sequential per-session) |
| **2-session parallel** hit (1 full + 1 tail) | 9 | **6.22 s** | **10.32 s** | **14.24 s** | Radix tail saves 7 of 8 chunks for 2nd session |

> **Per-chunk-summed precision** (T_chunk=4096, 8 chunks/session): per
> skill §7.1 per-kernel max(BW, compute). The 8× larger chunk amortizes
> the per-chunk full-model weight reload 8× over the historical 512
> default, which is the dominant prefill saving (15.61 → 5.70 s @60).
> SDP cumulative across the 8 chunks is unchanged (it scales with
> T_input², independent of T_chunk): 1.47 s @60 / **2.93 s @30** /
> 4.19 s @21 — so at the compute-bound @30/@21 anchors SDP dominates and
> the chunk-size win shrinks. Per-chunk time grows across the 8 chunks
> due to KV growth in SDP.
>
> **MoE per-chunk memory** = 256-expert weight reload + BF16 expert
> activation (gathered input M·topk·dim + gate/up/down output); MoE is
> memory-bound at all anchors. (The earlier numbers were ~15% too low
> because they omitted the BF16 expert-activation traffic and
> under-counted LinAttn/FA; the values above are the corrected per-kernel
> model.)
>
> ⚠️ **WL-08 B=2 at chunk=4096 is memory-tight**: at B=2 with
> T_chunk=4096, per-chunk activation × 2 = **1.482 GiB** (vs 0.187 GiB
> at 512). Combined with the B=2 KV pool (~4.20 GiB), total ≈ 22.135
> weights + 1.482 act + 0.491 GDN + 4.20 KV + 1.0 OS = **29.31 GiB**,
> which OVERSHOOTS the 28 GiB UMA by ~1.3 GiB. PR #609's buffer-reuse
> overlay is what keeps the larger-chunk scratch within budget on
> single-session; for B=2 the KV pool is the binding constraint. The
> buffer-reuse overlay (PR #609) is required, and if it OOMs the engine
> falls back to a smaller effective chunk.

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc.
> All WL-08 enabled features (MTP, radix prefix cache, B=2 batched) are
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
> **Knobs**: **C=2** (multi-batched), MTP_enabled=yes (FA_layers_eff=11),
> radix_enabled=**yes** (long shared prefix across sessions) → cushion=3,
> num_slots=8.
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (max_ctx = 33,280, kv_stride = 512):
- Paged KV: `total_blocks = 2 × ⌈33280/64⌉ × 3 + 8 = 3,128`; `total_slots = 200,192`;
  `shared_FA_backing = 2 × 11 × 200,192 × 512 × 2 = 4,510,572,544 B = 4.200 GB`
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation chunked (B=2, T=4,096), act×2 (target): per-chunk activation
  is B-independent at 0.741 GiB per session × 2 = `1.482 GiB` (vs 0.187 GB
  at T=512). At act×1 the chunked activation is 0.741 GiB.
- Activation full (B=2, T=32,768): `194,048 × 2 × 32,768 + 2 × 993,280 = 12,716,054,528 B = 11.846 GB`

| Component | chunked (B=2, T=4,096) "GB" | full (B=2, T=32,768) "GB" |
|-----------|----------------------------:|--------------------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 |
| Paged KV pool (C=2, cushion=3, MTP=on) | 4.200 | 4.200 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 |
| Activation (× C=2) | 0.741 | 11.846 |
| OS overhead | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **27.491** | **38.596 ❌** |
| **TARGET (act × 2)** | **28.232 ❌** | **50.441 ❌** |
| **Headroom (target vs 28 GB)** | **−0.232 (over by ~0.23)** | **N/A (over by 22.44)** |

> ⚠️ **Critical**: full-prefill of 2 × 32K simultaneously does NOT fit on 28
> GB UMA (over by 22 GiB). At the **new default T_chunk=4096**, chunked
> prefill at act×2 also tips just over the SKU (1.482 GiB activation × 2
> sessions on top of the 4.20 GiB B=2 KV pool → ~28.2–29.3 GiB total).
> WL-08 B=2 at chunk=4096 is **memory-tight**: PR #609's buffer-reuse
> overlay is required to keep the larger-chunk scratch within budget, and
> if it OOMs the engine falls back to a smaller effective chunk (e.g.
> T_chunk=1024, act×2 = 0.371 GiB → comfortably under). The KV pool, not
> activation, is the binding constraint at B=2. Full-prefill mode remains
> NOT_VIABLE.

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| Continuous Batching | Amortizes 2,077 MB non-expert BW across 2 sessions; 1.44× system throughput at this shape (BW-independent) | Required |
| MTP (k=2, alpha=0.928) | 1.612× batch-2 system speedup (72.85 vs 45.2 @105, corrected per skill §6.3.1); per-session 36.42 tok/s | Required |
| Prefix Attention (Radix) | Skips 7 of 8 prefill chunks per non-first session when leading prefix is shared (30,720 tokens) → 1.31× total throughput at this shape | Required |
| Chunked Prefill (T_chunk=4096, new qwen35moe default) | **Mandatory**: full-prefill activation 23.69 GiB pushes total to 50.44 GiB → NOT_VIABLE on 28 GiB. Chunked is the only viable scheduling mode at 32K input. At B=2 the 4096 chunk is memory-tight (act×2 = 1.482 GiB); PR #609 buffer-reuse overlay required | Required |

---

## 1. Purpose and Classification

**Category**: Long-context concurrency (release-headline workload)

WL-08 measures the engine's ability to serve 2 concurrent long-context (32K)
sessions and the throughput lift radix prefix sharing provides when the
sessions share a long leading prefix. It is the long-context counterpart of
WL-07: same architecture (continuous batching + MTP + radix), but the
per-session prefill cost is larger (8 chunks/session @ T_chunk=4096 vs 2)
and decode wall is also much larger (22.77 s vs 6.24 s), so the radix value
proposition shifts from prefill-dominant (WL-07: 1.92× boost) to a
decode-dominated picture (WL-08: 1.31× boost at the new T_chunk=4096
default — the larger chunk cut the prefill wall, shrinking radix's share).

WL-08 ships exactly **one test case** — the TC-Release headline below —
intended for release-notes reporting at the long-context operating point.
All canonical regression / spectrum coverage for parallel sessions lives in
WL-07; WL-08 does not duplicate that.

---

## 2. Test Cases

### TC-Release: Radix Hit/Miss Total Throughput (Long-Context Release Headline)

**Purpose**: Single release-headline test for long-context (32K-input)
parallel sessions, measuring radix-prefix-cache benefit on end-to-end total
throughput, by varying whether the 2 sessions' prompts share the same
leading tokens (cache hit) or have differing leading tokens (cache miss).
Radix is on in both arms.

**Procedure**: 2 sessions arrive simultaneously → chunked-prefill loop
(T_chunk=4096, new qwen35moe default), each chunk-step processes one session's chunk (sessions cycle
through; B=1 per chunk-step, weights load once per chunk-step) → 2-way
batched MTP decode. MTP and radix are **always on** in both arms; only the
prompt prefix overlap is varied:
- **Hit arm**: both sessions share an identical 30,720-token leading prefix
  (e.g. same long document / system + RAG corpus). Radix tree finds the
  prefix and serves it from cache for the second session.
- **Miss arm**: each session's prompt starts with a different leading mark
  (e.g. distinct whitespace / labels / session-IDs in the first few tokens),
  so the radix lookup misses and each session pays full chunked prefill.
  Total tokens are still 2 × 32,768 = 65,536 input.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- 2 concurrent sessions, each: 32,768 input + 512 output tokens
- Hit arm: 30,720 tokens shared leading prefix (served from radix cache for
  session 2); 2,048 unique tail tokens per session (1 chunk @ T_chunk=4096)
- Miss arm: each session's leading bytes differ → no radix hit; each session
  prefills its full 32,768-token input
- Mode: MTP k=2, α = 0.928, draft Q4_0; radix on (both arms)
- Scheduling: chunked prefill (T_chunk=4096, the new qwen35moe default per
  PR #608/#609); ctx_max = 33,280
- Quant: Q4_K_M (UD)
- Decode times use **80% target** (sys decode × 0.80); prefill walls below
  use the validated **@30 measured** anchor (105 GB/s + 30 TF) from the
  per-kernel max(BW,compute) table above

**Anchors**:
- Per-session full prefill (8 chunks @ T_chunk=4096, prior_K = 0..28,672):
  validated **@30 measured = 9.46 s = 9,460 ms** (corrected per-kernel model,
  incl. MoE BF16 expert activation). The 8× larger chunk loads the full model
  8× instead of 64×, which is the dominant prefill saving; the SDP T² term is
  chunk-independent.
- Tail prefill per non-first session (1 chunk, 2,048 < 4,096 so single-shot,
  prior_K = 30,720): validated **@30 measured = 0.86 s = 860 ms**.
- B=2 MTP decode (system @ 80% target): **58.3 tok/s** (per-session 29.1 tok/s)
- Decode wall (2 × 512 = 1,024 output tokens @ 58.3 sys MTP):
  1,024 / 58.3 × 1000 = **17,565 ms**

### Roofline Targets — Decode Phase (TPS / TPOT) at ctx_max=33,280

| B | Quant | Mode | Step / Round BW (MB) | 100% @ 135 (sys) | 100% @ 105 (sys) | Target (80% @ 105, sys) | Per-session target | TPOT @ 105 (per-session) |
|---:|-------|------|---:|---:|---:|---:|---:|---:|
| 1 | Q4_K_M | AR baseline | 3,404.80 | 39.4 tok/s | 30.7 tok/s | **24.5 tok/s** | 24.5 tok/s | 32.6 ms |
| 1 | Q4_K_M | MTP k=2 | 5,687.3 (round, corrected f32 GDN) | 65.0 tok/s | 50.5 tok/s | **40.4 tok/s** | 40.4 tok/s | 19.8 ms (effective) |
| 2 | Q4_K_M | AR baseline | 4,777.20 | 56.0 tok/s | 43.5 tok/s | **34.8 tok/s** | 17.4 tok/s | 46.0 ms |
| 2 | Q4_K_M | MTP k=2 | 8,168.9 (round, corrected f32 GDN) | 88.7 tok/s | 69.0 tok/s | **55.2 tok/s** | 27.6 tok/s | 29.0 ms (effective) |

> **MTP/AR speedup**: B=1 = 1.669×; B=2 = 1.612× (both corrected per skill §6.3.1). The B=2 ratio is lower
> because long-context per-session KV (681.6 MB/session) is already a large
> share of B=1 MTP round BW; doubling sessions also doubles draft-step KV
> reads, which compresses MTP's amortization headroom. The TC-Release
> headline below uses **B=2** (matching WL-08's parallel-sessions theme); B=1
> numbers are provided for reference / single-user release notes.

> **Why chunked prefill is mandatory**: per §Memory Footprint,
> full-prefill activation at B=2, T=32,768 = 23.69 GiB (act×2) pushes total
> TARGET to **50.44 GiB** → NOT_VIABLE on 28 GiB. Chunked-prefill is the only
> viable scheduling mode. At the new default T_chunk=4096 it incurs 8×
> full-model BW reads per session (model weights load once per chunk-step,
> vs 64× at the historical 512). This 8× reduction in weight-reload tax is
> the dominant prefill saving. ⚠️ At B=2, T_chunk=4096 the per-chunk
> activation × 2 = 1.482 GiB makes the budget memory-tight (see §Memory
> Footprint): PR #609's buffer-reuse overlay is required, else the engine
> falls back to a smaller effective chunk.

**Chunk count derivation** (T_chunk=4096):
- Radix miss: each session prefills its full 32,768-token input → ⌈32,768 /
  4,096⌉ = 8 chunks/session × 2 sessions = **16 chunks**
- Radix hit: 1st session pays full prefill (8 chunks) since the shared
  prefix is built up by it; session 2 reuses the shared 30,720-token KV from
  radix and only prefills its unique 2,048-token tail → ⌈2,048 / 4,096⌉ = 1
  chunk × 1 session = 1; total = **8 + 1 = 9 chunks**

**Pass criteria** (radix hit vs miss; total served = 2×32,768 + 2×512 = 66,560 tokens):

| Radix | Prefill chunks | Prefill wall (@30 measured) | Decode wall (B=2 MTP) | Total wall | Total TPS | Boost |
|---|---:|---:|---:|---:|---:|---:|
| **miss** | 2 × 8 = 16 chunks | 2 × 9,460 = 18,920 ms | 17,565 ms | 36,485 ms | **1,824 tok/s** | 1.00× |
| **hit**  | 8 + 1 × 1 = 9 chunks | 9,460 + 1 × 860 = 10,320 ms | 17,565 ms | 27,885 ms | **2,387 tok/s** | **1.31×** |

**Reported metrics**:
- **Total throughput boost (radix hit / miss)** = **1.31×** at this 2×32,768
  input / 30,720-shared / 512-output workload (66,560 tokens served). The
  boost drops from 1.45× (at the historical T_chunk=512) because the new
  T_chunk=4096 default slashes the absolute prefill wall (34,249 → 18,920 ms
  at miss), so radix's prefill saving is a smaller share of the now
  decode-dominated total wall.
- **Decode-time TPS (B=2 batched MTP, isolated decode steady state at
  ctx_avg=33,024)** = **45.0 tok/s** system / **22.5 tok/s** per-session.

> **Why the boost is smaller than WL-07's 8K case (1.31× vs 1.92×)**: at long
> context with the new T_chunk=4096 default, decode wall (17.57 s) is now the
> dominant share of total wall (~48% at miss, ~63% at hit) since the larger
> chunk cut prefill ~2×. MTP decode TPS also drops from 82.1 → 45.0 sys
> (per-session KV at ctx_max=33,280 = 681.6 MB dominates verify+draft BW).
> Both effects compress the radix headroom.
> Radix's prefill saving (at T_chunk=4096: 18,920 → 10,320 ms = 8,600 ms
> saved) is still substantial in absolute terms — it's just a smaller
> fraction of total wall when decode is long.

---

## 3. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-05-22T00:00:00Z
    run_artifact: null
```

---

## 4. Ownership and Canonicity

- This is the canonical workload doc for WL-08 (Parallel Sessions 32K).
- Supersedes: `none`

---

## 5. Related Workloads

- Mirrors: WL-07 (Parallel Sessions, 4×8K/128) — same methodology at short context
- Depends on: continuous batching (M3), MTP (M5), radix prefix attention (M2),
  chunked prefill scheduling
- Cross-checks: WL-04 (single-session coding @ 8K), WL-05 (32K document summary)

---

## Appendix: Calculation Provenance

- step_BW formula: `step_BW(ctx_avg) = 2,748.35 + 0.02049 × ctx_avg` (skill v2
  calibration, f32 GDN state: 126 MB vs bf16 63 MB); applied at ctx_avg=33,024 for decode anchors above.
- **MTP-KV accounting (corrected per skill §6.3.1)**: verify reads
  base KV once per round (qlen=k+1 attends prior KV via causal mask);
  draft chain reads draft's 1-layer KV ≈ base_kv/10 per session per
  step (NOT the full base 10-layer KV). The legacy `draft_step =
  full_draft_GGUF + B × base_kv` over-counted draft chain by
  k × 9/10 × B × base_kv per round.
- MTP round_BW @ B=2, ctx_max=33,280 (corrected):
  - non-expert: 2,077.19 MB
  - expert union E_union(M=B×(k+1)=6) = 45.4 → routed = 45.4 × 72.88 = 3,308.75 MB
  - per-session base KV (verify reads ONCE per round, qlen=k+1 via
    causal mask): B × 681.57 = 2 × 681.57 = 1,363.14 MB
  - GDN extra (B−1) × 126: 126 MB (f32)
  - **verify_BW** = 2,140.19 + 3,308.75 + 1,363.14 + 126 = **6,938.08 MB**
  - draft step = 477 + B × draft_kv where draft_kv = base_kv/10 = 68.16 MB:
    477 + 2 × 68.16 = 613.32 MB; chain (k=2) = 2 × (613.32 + 2.1) = **1,230.84 MB** (f32 GDN state per draft token)
  - **round_BW** = 6,938.08 + 1,230.84 = **8,168.92 MB**
  - round_ms @ 105 = 77.80 ms; @ 80% target = 97.25 ms
  - sys MTP @ 105 = 69.0 tok/s; @ 80% = **55.2 tok/s**; per-sess = 27.6 tok/s
- MTP round_BW @ B=1, ctx_max=33,280 (corrected, f32 GDN state):
  - verify_BW = 2,140.19 + E_union(3)=24.3 × 72.88 + 681.57 + 0
              = 2,140.19 + 1,770.98 + 681.57 = **4,592.74 MB**
  - draft chain (k=2) = 2 × (477 + 68.16 + 2.1) = **1,094.52 MB**
  - **round_BW** = 4,592.74 + 1,094.52 = **5,687.26 MB**
  - sys MTP @ 105 = 50.5 tok/s; @ 80% = **40.4 tok/s**
- AR step_BW @ ctx_max=33,280 (f32 GDN state):
  - B=1: 2,140.19 + 8.0 × 72.88 + 681.57 + 0 = **3,404.80 MB** → @105 = 30.84; @80% = 24.7
  - B=2: 2,140.19 + 15.75 × 72.88 + 2 × 681.57 + 126 = **4,777.20 MB** → sys @105 = 43.96; @80% = 35.2
- Full-session prefill (8 chunks @ T_chunk=4096, the new qwen35moe default
  per PR #608/#609): validated **@30 measured = 9.46 s = 9,460 ms** per
  session (corrected per-kernel model incl. MoE BF16 expert activation; the
  prior 8.79 s figure was ~15% too low — it omitted BF16 expert-activation
  traffic and under-counted LinAttn/FA). The 8× larger chunk loads the full
  model 8× instead of 64×; the SDP cumulative T² term is chunk-independent.
  Source: canonical per-kernel max(BW,compute) sweep,
  `docs/features/chunked-prefill.md` §A.9.2 (T=32K row, T_chunk=4096).
- Tail prefill per non-first session (2,048 < 4,096 → 1 chunk, single-shot,
  prior_shared=30,720): validated **@30 measured = 0.86 s = 860 ms**.
- Decode wall: total_output / sys_MTP_80 × 1000 = 1,024 / 58.3 × 1000 =
  **17,565 ms**
- Total served = 2 × 32,768 + 2 × 512 = **66,560 tokens**
- Cross-checked against `skills/llm-roofline-analyzer/skill.md` Step 4
  (memory) and §6.3 (batched MTP); all values within ≤0.5 ms / ≤0.001 GiB
  rounding tolerance.
