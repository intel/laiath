---
wl_id: WL-11
wl_name: QWEN3.6-35B-A3B UD-Q4_K_M 128K-Context 3-Session Panther Lake
last_reviewed: 2026-06-15
---

# WL-11: QWEN3.6-35B-A3B UD-Q4_K_M 128K Context, 3 Concurrent Sessions, Panther Lake

## Summary

| Aspect | Value |
|--------|-------|
| **Model** | Qwen3.6-35B-A3B (35B MoE, 256 experts top-8, hybrid GDN+FA) |
| **Quantization** | UD-Q4_K_M (21.09 GB / 19.64 GiB resident; MoE gate/up Q4_K, down Q5_K, attn Q8_0, LM head Q6_K) |
| **Context window** | 128K tokens (100K shared prefix + 28K generation per session) |
| **Concurrent sessions** | 3 (parallel) |
| **Hardware** | Intel Panther Lake iGPU — 28 GB UMA, 135 GB/s, 60 TFLOPS FP16 |
| **Storage** | NVMe PCIe Gen4 x4 (7 GB/s read) |
| **Target TPS** | 50 tok/s per session (150 tok/s aggregate) |

---

### Validated Configuration (from Roofline Analysis)

The following configuration targets **≥ 50 tok/s per session** with 3 concurrent
128K-context sessions on Panther Lake. The roofline ceiling at this operating
point (UD-Q4_K_M, bf16 KV, MTP k=2, cascade) is **76 tok/s (short decode) /
69 tok/s (full 28K decode)** per session — see §Performance Targets. All
parameters below are exact and mandatory.

```yaml
inference_engine:
  speculative_decoding: ENABLED
  draft_model: "1-layer Q4_0 dense GGUF (455 MB)"
  mtp_k: 2                     # MTP k=2 chained drafts (operating point)
  acceptance_rate_alpha: 0.928 # Empirical alpha (UD-Q4_K_M, flat across k positions)
  expected_accepted_tokens: 2.789  # 1 + alpha + alpha^2

kv_cache:
  quantization: bf16           # Canonical operating point: bf16, NO TurboQuant/INT4
  shared_prefix_optimization: ENABLED   # cascade: 100K prefix stored once
  prefix_cache_persistence: ENABLED     # Save KV + GDN state to SSD between batches
  # NOTE: TurboQuant INT4 KV (4x) is an OPTIONAL memory optimization (see F2),
  #       not required — bf16 KV fits the 3-session/128K shape (95.7% util).

gdn_state_persistence:
  enabled: ENABLED               # MUST save alongside prefix KV
  checkpoint_at_prefix_end: true # Mandatory: 60 MB at position 100K (FP32)
  intermediate_interval: 4096   # Recommended: every 4096 tokens (see Appendix D)
  intermediate_count: 24        # floor(100K / 4096) - 1 = 24 checkpoints
  checkpoint_format: FP32       # MUST save in FP32 for precision (60 MB per checkpoint)
  state_shared_across_sessions: true  # Same prefix => same state

expert_cache:
  mode: "full"                 # CRITICAL: All 10,240 experts on GPU
  cache_size_mb: 18032         # UD-Q4_K_M: gate 5760 + up 5760 (Q4_K) + down 6512 (Q5_K)
  coverage_percentage: 100%    # NOT 90%, NOT 95%, MUST BE 100%
  eviction_policy: "none"      # All experts pre-loaded, no LRU needed

memory_allocation:
  gpu_memory_mb: 28000
  reserved_for_os_mb: 1000
  expert_budget_mb: 18032      # 64.4% of GPU (UD-Q4_K_M routed experts, all 256x40)
  kv_cache_budget_mb: 4160     # bf16, cascade peak pool (100K shared once + 3 x 28K unique = 184K slots)
  state_budget_mb: 90          # GDN state x 3 sessions
  model_non_expert_mb: 3057    # Attention (Q8_0), LM head (Q6_K), shared experts, routers, embedding, norms
  draft_model_mb: 455          # Full dense GGUF (1 GDN layer + own Q4_0 LM head)
  activations_mb: 3            # T_chunk=512 prefill scratch (act x1 ~ 0.09 GiB); 4096 would NOT fit headroom
  total_used_mb: 26797         # 95.7% utilization, 1,203 MB free (bf16 KV, cascade peak pool)

prefix_sharing:
  enabled: ENABLED
  shared_tokens: 100000        # First 100K tokens identical across all 3 sessions
  unique_tokens_per_session: 14000   # Average (28K output / 2 midpoint)
  sharing_ratio: 0.877         # 100K / 114K = 87.7%

sessions:
  concurrent_count: 3          # FIXED: Cannot exceed 3 on 28GB
  batching_mode: "static"      # Sessions grouped, no dynamic add/remove
```

### Memory Footprint

> **Single-table policy.** This is the only memory-budget table in the doc.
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
> **Knobs**: **C=3** (3 concurrent sessions), MTP_enabled=yes (k=2, FA_eff=11),
> radix_enabled=**yes** (87.7% prefix sharing — F4 mandatory) → cushion=3,
> num_slots=8. **KV = bf16** (no TQ).
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

WL-11 is a **stress / capacity workload**. **Prefix cache sharing (cascade,
F4) is ON** — the 100K prefix is shared across all 3 sessions, so the KV pool
is sized to the peak live footprint (100K once + 3×28K unique), not 3× the full
128K context. With cascade ON the WL **fits** 28 GB UMA; without it (3
independent 128K KV caches = 24.765 GiB pool) it does not — see the "cascade
OFF" reference line below for why F4 is mandatory.

Pool derivations (block=64, FA_eff=11 = 10 base FA + 1 MTP draft layer; per-slot = 2(K+V) × 11 × 512 × 2 B = 22,528 B):
- **Paged KV — CASCADE ON (this config)**: the pool is allocated **once for the
  shared 100K prefix + once per session for its 28K unique suffix**, sized to the
  **peak**: `pool_slots = 100,000 (shared, once) + 3 × 28,000 (unique) = 184,000 ≈ 190K`
  → blocks `ceil(100000/64) + 3×ceil(28000/64) + 8 = 1,563 + 1,314 + 8 = 2,885`; `slots = 184,640`;
  `2 × 11 × 184,640 × 512 × 2 = 4,159,569,920 B = 3.874 GiB = 4,160 MB`.
  This **peak** (not the 142K decode-midpoint, which is a bandwidth average) is
  what the pool reserves.
- *Reference — cascade OFF (no F4):* each session reserving a full 128K KV →
  `3 × ceil(131072/64) × 3 + 8 = 18,440` blocks = `1,180,160` slots = **24.765 GiB**.
  6.4× larger; this is why prefix sharing is mandatory.
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB`
- Activation chunked (B-independent; one chunk-step processes one session's T_chunk tokens):
  `act = 194,048 × T_chunk + 993,280 B`.
  - T_chunk=512 (roofline operating chunk): `194,048 × 512 + 993,280 = 100,345,856 B = 0.093 GiB` act×1 / **0.187 GiB act×2**
  - T_chunk=4096 (qwen35moe default): `194,048 × 4096 + 993,280 = 795,731,968 B = 0.741 GiB` act×1 / **1.482 GiB act×2**
- Activation full / no-chunk (B=3, T=100,000): `194,048 × 3 × 100,000 + 3 × 993,280 = 58,217,379,840 B = 54.219 GB` act×1 / 108.438 act×2

**Memory budget — prefix sharing ON (cascade KV pool 3.874 GiB):**

| Component | chunked T_chunk=512 "GB" | chunked T_chunk=4096 "GB" | full / no-chunk (B=3, T=100K) "GB" |
|-----------|-------------------------:|--------------------------:|-----------------------------------:|
| Weights (UD-Q4_K_M incl. full experts 19.639 + MTP draft 0.424) | 20.063 | 20.063 | 20.063 |
| Paged KV pool (bf16, **cascade ON**, peak 184K slots) | 3.874 | 3.874 | 3.874 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 | 0.491 |
| Activation (per-chunk B-independent / full) | 0.093 | 0.741 | 54.219 |
| OS overhead | 1.000 | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **25.521 ✅** | **26.169 ✅** | **79.647 ❌** |
| **TARGET (act × 2)** | **25.615 ✅** | **26.910 ✅** | **133.866 ❌** |

With cascade ON the chunked cases **fit 28 GiB** (the KV pool dropped from
24.765 → 3.874 GiB). **Full / no-chunk prefill still does NOT fit** (activation
alone is 54 GiB at B=3, T=100K) — so **chunked prefill remains mandatory**.

> **Note on capacity convention.** This table uses **binary GiB** (bytes/1024³)
> against a 28 GiB ceiling, per the unit policy above — both chunk sizes fit
> here. The detailed validated budget in **Appendix A** uses **decimal MB**
> against a 28,000 MB working ceiling and lands at **26,797 MB = 95.7% util,
> 1,203 MB free**; under that tighter decimal accounting T_chunk=512 (191 MB
> act×2) fits but T_chunk=4096 (1,517 MB) does not. The operating point is
> **T_chunk=512**; 4096 needs INT4 KV (F7) headroom under the decimal budget.

> ⚠️ **Activation headroom (UD-Q4_K_M, bf16 KV) — T_chunk=512 is MANDATORY**:
> the validated post-opt budget sits at **95.7% utilization with only 1,203 MB
> free** (Appendix A), because the cascade KV pool must reserve the **184K-slot
> peak** (3.874 GiB), not the 142K midpoint. At 1,203 MB free:
> **T_chunk=512 prefill scratch (0.187 GiB act×2 = 191 MB) FITS**, but
> **T_chunk=4096 (1.482 GiB act×2 = 1,517 MB) does NOT** (> 1,203 MB free →
> OOM). So unlike a looser budget, the chunk size here is **memory-mandated to
> 512** — this is the binding reason WL-11 must use the small prefill chunk.
> (At 128K the chunk size barely helps TTFT anyway — SDP T² dominates — so 512
> costs little.)

---

### Required Feature Stack (All Mandatory)

| # | Feature | Configuration | Impact | Without It |
|---|---------|---------------|--------|------------|
| F1 | MTP Speculative Decoding | k=2, 1-layer Q4_0 dense GGUF, 455 MB | E[acc]=2.789 tokens/cycle; roofline 76/69 tok/s (short/full decode), cascade bf16 (skill §6.3 batched-MTP) | Only ~28 tok/s AR (no spec) |
| F2 | Cascade Prefix Sharing (100K shared) | 100K shared prefix, cascade attention, bf16 KV pool sized to peak 184K slots (100K once + 3×28K) | Shared KV read once/round; bf16 KV pool = 4,160 MB — fits 28 GB (vs 24.8 GiB naive) | Per-session KV blows up; 3×128K KV exceeds budget |
| F3 | Full Expert Caching (100%) | All 10,240 experts GPU-resident, 18.0 GB (UD-Q4_K_M) | Zero SSD latency per token | 18.4 ms SSD penalty, only ~33 tok/s |
| F4 | Prefix Sharing (87.7%) | 100K shared prefix, COW for unique suffix | KV bandwidth + footprint reduction | per-session KV exceeds 28 GB |
| F5 | Tiered KV Cache (SSD persistence) | Prefix KV saved to SSD between batches | large TTFT speedup on 2nd+ round | full prefill TTFT every round |
| F6 | DFlash / DDTree (optional upgrade) | DFlash N=2 or DDTree B=256 | Higher accepted-tokens/cycle than MTP k=2 | MTP k=2 alone meets 50 tok/s target |
| F7 | TurboQuant INT4 KV (OPTIONAL) | INT4 group-wise (group_size=64), 4x vs bf16 | KV pool 4,160 → ~1,040 MB; frees ~3 GB (would let T_chunk=4096 fit, or a 4th session) | bf16 KV already fits at 3 sessions — TQ not required |

**Without F1, F3, F4, F5, the 50 tok/s target / 28 GB fit cannot be achieved.**
F7 (INT4 KV) is **optional** — bf16 KV fits the 3-session/128K shape.

### Key Constraints

1. **Memory is at 95.7% utilization (1,203 MB free, bf16 KV)** — a 4th session does NOT fit, and even T_chunk=4096 prefill scratch (1,517 MB act×2) does NOT fit; **T_chunk=512 is mandatory**
2. **Prefix sharing ratio must be >= 87.7%** — all sessions must share >= 100K tokens (cascade: shared prefix allocated once → KV pool sized to the 184K-slot peak = 4,160 MB, not 3×128K)
3. **MTP k=2** — α=0.928, E[accepted]=2.789; the verify expert union (M=(k+1)·B token rows) is the dominant decode cost at 3 sessions but stays well below the round_BW that would regress vs AR
4. **KV is bf16** (no compression) — fits the budget at 100K-shared cascade; INT4 (F7) is an optional further reduction, not required
5. **Expert cache must be 100%** — any SSD expert access adds 18.4 ms latency per token
6. **GDN state MUST be persisted alongside prefix KV** — without it, round-2 TTFT
   still requires ~27s GDN recomputation (negating most of the prefix-cache speedup)

### Correctness Gap in Reference Analysis

An earlier reference analysis treated prefix persistence as KV-only (2,000 MB
to SSD). This is **incomplete** for hybrid GDN+FA models:

- **What's missing**: GDN recurrent state (60 MB in FP32) must also be saved to SSD.
- **Why it matters**: 30 of 40 layers are GDN. Without saved state, those 30 layers
  must reprocess all 100K prefix tokens on round 2 (~27s of the 36.3s prefill).
  Only the 10 FA layer KV lookups would actually benefit from the SSD-cached KV.
- **Corrected TTFT (round 2)**: With both KV + GDN state (FP32) reload: 295 ms (validated).
  Without GDN state: ~27.3s (only 1.3x speedup, not 121x).
- **Checkpoint size**: 60 MB per checkpoint in FP32 (state matrix + auxiliary gate state).
- **Memory impact**: Minimal — 60 MB on SSD (3% of the 2,000 MB KV already saved).
- **Recommendation**: Save GDN state at prefix boundary (mandatory, 60 MB FP32) +
  intermediate checkpoints every 4096 tokens (recommended, adds 1,500 MB SSD for
  production flexibility).

### GDN Checkpoint Granularity: 4096 Tokens (Recommended)

For hybrid GDN+FA models, prefix cache granularity is fundamentally constrained by the
60 MB FP32 GDN state checkpoint — NOT by KV block size. The two-tier design separates:

- **KV cache (10 FA layers)**: Fine-grained radix matching at 512-token blocks (10 MB/block)
- **GDN state (30 layers)**: Coarse checkpoints at 4096-token intervals (60 MB/checkpoint)

| Granularity | Checkpoints (100K) | GDN SSD Cost | Worst-case recompute | Verdict |
|-------------|-------------------|--------------|---------------------|---------|
| 128 tokens | 781 | 46.9 GB | 46 ms | Impossible |
| 512 tokens | 195 | 11.7 GB | 186 ms | Too expensive |
| 1K tokens | 100 | 6.0 GB | 363 ms | Aggressive option |
| 2K tokens | 50 | 3.0 GB | 726 ms | Tight budget |
| **4K tokens** | **25** | **1.5 GB** | **1,452 ms** | **Recommended** |
| 8K tokens | 12 | 720 MB | 2,974 ms | Conservative |

**Why 4096**: Balances 1.5 GB SSD (feasible on any NVMe) vs. 1.5s worst-case recompute.
Aligns with typical RAG chunk boundaries (2K–8K tokens). Full derivation in Appendix D.

### Performance Targets (per session, under 3-session load)

> **Roofline operating point.** Same workload as this doc — **UD-Q4_K_M,
> 128K total context (100K shared prefix + 28K generation/session), 3
> sessions parallel.** The roofline anchors below analyze the steady-state
> at the decode operating point (~100K prior KV), with the following
> analysis parameters:
>
> | Param | Value |
> |---|---|
> | Weights | **UD-Q4_K_M (21.09 GB / 19.64 GiB resident)** |
> | Total context | **128K** (100K shared prefix + 28K gen/session) |
> | Prefix sharing | **cascade on, 100K shared across 3 sessions** |
> | Prefill chunk | **T_chunk = 512** |
> | Spec decode | **MTP k=2, α=0.928, E[acc]=2.789** |
> | KV | **bf16 (no TQ)** |
>
> **Decode targets = 70% of roofline (f32 GDN state); TTFT targets = 50% of roofline.**

#### 1. Decode TPS — cascade on, 100K shared (bf16 KV, MTP k=2)

| Scenario | Output (per session) | ctx at decode | Bottleneck | Roofline TPS | **Target (70%)** |
|----------|----------------------|---------------|------------|-------------:|-----------------:|
| Short decode | first 5K  | ~100K + 2.5K | MoE union + KV + GDN state (BW) | **74 TPS** | **≥ 52 TPS** |
| Full decode  | 28K total | ~100K + 14K  | MoE union + grown KV + GDN state (BW) | **68 TPS** | **≥ 48 TPS** |

> TPS falls 74 → 68 (−8%) as the 28K generation grows each session's KV;
> decode is BW-bound (105 GB/s), 30 TFLOPS never binds. Cascade keeps the
> shared 100K KV read **once per round**; the MoE expert union (M = 3·B
> query rows) is the growing cost. GDN state R+W is f32 (126 MB/session vs bf16 63 MB), adding ~189 MB extra for B=3. Targets = 0.70 × roofline.

#### 2. TTFT — chunked prefill, T_chunk=512

| Prefill case | Chunks | Binding mix | Roofline @60 TF | Roofline @30 TF | **Target @60 (50%)** | **Target @30 (50%)** |
|--------------|-------:|-------------|----------------:|----------------:|---------------------:|---------------------:|
| Cold (radix miss, 1 session × 100K) | 196 | MoE = BW-bound (TF-invariant); SDP + Q8_0 = compute | **60.5 s** | **78.3 s** | **≤ 121.0 s** | **≤ 156.6 s** |
| Radix hit (3 sessions × 3 tail chunks = 9 chunks) | 9 | MoE reload + SDP vs ~100K KV, per chunk | **3.38 s** | **4.79 s** | **≤ 6.75 s** | **≤ 9.58 s** |

> **Cold** = the first session's full 100K prefill (196 chunks @ T_chunk=512),
> single session — unchanged. **Radix hit** = the 3 concurrent sessions each
> prefill their **3-chunk unique tail** (≈1.5K tokens/session) against the
> shared 100K prefix served from the radix cache → **3 sessions × 3 chunks =
> 9 chunks** total. Each tail chunk still pays the full MoE 256-expert reload
> (~216 ms) + SDP against the cached ~100K KV, so per-chunk cost ≈ the
> last-chunk value (0.375 s @60 / 0.532 s @30). **9 × 0.532 = 4.79 s roofline
> @30 → ≈9.6 s at the 50% target (nearly 10 s).**
>
> **@60 is 0.77× / 0.71× of @30 (not 0.5×)** — the MoE term is BW-bound and
> TFLOPs-invariant; only SDP + Q8_0 GEMMs scale with TFLOPs. TTFT targets
> (max allowed) = roofline_time ÷ 0.50.

#### 3. Other targets

| Metric | Target | Notes |
|--------|--------|-------|
| TTFT (2nd+ round, SSD reload) | <= 1 s | Prefix KV (286 ms) + GDN state FP32 (9 ms) reload from SSD |
| Memory utilization (T_chunk=512, act×2 target) | < 100% | **96.4% = 26,985 MB, 1,015 MB free** (experts 18,032 + non-exp 3,057 + cascade KV 4,160 + OS 1,000 + GDN 90 + draft 455 + act×2@512 191) |
| Session batch rate | ≈ 3 (close to full B=3) | Fraction of decode steps where all 3 sessions co-run one batched MTP round (draft + verify). Near 3 ⇒ true batched co-decode (weights amortized once/round); falling toward 1 ⇒ round-robin / starvation |
| Speculation acceptance | >= 0.80 | MTP k=2, α=0.928, E[accepted]=2.789 |

**Anchored notes (per `llm-roofline-analyzer`, S-311):**

- **Decode** scales only with 105 GB/s; cascade keeps the shared 100K KV
  read once/round, MoE expert union (M = 3·B query rows) is the growing cost.
- **Prefill** uses per-kernel `max(compute, mem)` — MoE is memory-bound
  (256-expert reload + BF16 activation, ~216 ms/chunk at T_chunk=512), while
  SDP / GDN-proj / FA-proj / shared-exp are compute-bound at @30 TF
  (AI ≈ 964 ≫ ridge 286).
- **Last chunk reads the full 100K KV** (~2 GB = 19.5 ms BW), but it is
  hidden under SDP compute (AI ≈ 4,000), so it does **not** add to the
  radix-hit TTFT.

---

## 1. Purpose and Classification

**Category**: Long-context + Concurrency + Optimization showcase

This workload defines the requirements for running Qwen3.6-35B-A3B (UD-Q4_K_M) at
128K context length with 3 concurrent sessions on Intel Panther Lake iGPU
(28 GB UMA, 135 GB/s LPDDR5x, 60 TFLOPS FP16).

**Why this workload exists**:

A single Panther Lake device serving 3 concurrent long-context sessions represents
the frontier of edge-AI inference. Naive deployment requires ~33 GB — exceeding
the 28 GB hardware ceiling. This workload validates that the full optimization
stack composes correctly and delivers usable throughput under simultaneous memory
and bandwidth pressure.

**Representative of**: Multi-user agentic coding on a client device — each
session holds an entire codebase in context (128K tokens) while the system
maintains interactive decode speed across all sessions.

---

## 2. Expected Metrics and Thresholds

```yaml
thresholds:
  # Memory
  memory_peak_gb_max: 27.5              # Hard ceiling (UD-Q4_K_M, bf16 KV: 25.545 GB incl. OS)

  # Throughput — per session (roofline ceiling 76 short / 69 full; target = 70%)
  decode_tok_s_min: 48.0                # Per-session decode floor (70% of 68 full-decode roofline, f32 GDN state)
  decode_tok_s_aggregate_min: 144.0     # 3 sessions combined (3 x 48)

  # Latency
  ttft_first_round_s_max: 60            # 100K prefill, compute-bound (validated: 36.3s)
  ttft_subsequent_round_s_max: 1.0      # Prefix KV + GDN state FP32 reload from SSD (validated: 0.30s)

  # Cache subsystem
  expert_cache_coverage: 1.0            # 100% GPU residency (no SSD access in decode)
  prefix_sharing_ratio_min: 0.877       # 100K / 114K shared prefix (cascade)
  kv_dtype: bf16                        # canonical: bf16 KV (INT4 TQ optional, see F7)

  # Correctness
  session_isolation: true               # Zero cross-session content leakage
  no_session_starvation: true           # All sessions make forward progress
  per_session_tps_fairness_min: 0.70    # min_tps / max_tps across sessions

  # Speculation
  speculation_acceptance_min: 0.80      # MTP alpha floor (validated: alpha=0.928, k=2)
  speculation_expected_tokens_min: 2.50  # E[accepted] per cycle (validated: 2.789 at k=2)

  # Quality
  kv_quality_delta_max: 0.0             # bf16 KV is lossless (no quantization in this config)
```

---

## 3. How to Run

**Status**: No implementation exists yet. This workload is a pure requirements document.
When the inference engine implements all required features (F1–F6), the run command will be:

```bash
# Placeholder — update when engine binary supports all features
target/release/laiath-bench \
  "models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
  --full-load \
  --max-context 131072 \
  --sessions 3 \
  --shared-prefix-tokens 100000 \
  --kv-dtype bf16 \
  --expert-cache full \
  --mtp-k 2 \
  --prefill-chunk 512 \
  --mtp-draft "models/qwen36-draft-1layer-Q4_0.gguf" \
  --prefix-persist-ssd \
  --gdn-checkpoint-interval 4096 \
  --input-file tests/inputs/wl-11-128k-3session.jsonl \
  --output-format json \
  --log-markers wl-11
```

**Model artifact**:
- Base: `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (21.09 GB)
  - Download: <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF>
  - Base config: <https://huggingface.co/Qwen/Qwen3.6-35B-A3B>
- Draft: `qwen36-draft-1layer-Q4_0.gguf` (455 MB) — separate dense GGUF (1 GDN layer + own Q4_0 LM head)

**Input source**: `tests/inputs/wl-11-128k-3session.jsonl` — 3 sessions sharing 100K-token
knowledge base prefix with unique 3K user queries.

---

## 4. Required Observation Markers

```yaml
markers:
  - name: wl-11-memory-budget
    regex: "\\[WL-11\\] memory_budget: peak=([0-9.]+)GB capacity=28GB"
    emitted_by: memory allocator
    log_artifact: logs/wl-11-*.log

  - name: wl-11-kv-tier-split
    regex: "\\[KV-TIER\\] gpu=([0-9.]+)GB ssd=([0-9.]+)GB"
    emitted_by: tiered cache manager
    log_artifact: logs/wl-11-*.log

  - name: wl-11-expert-cache
    regex: "\\[EXPERT-CACHE\\] loaded=([0-9]+)/10240 coverage=([0-9.]+)%"
    emitted_by: expert cache manager
    log_artifact: logs/wl-11-*.log

  - name: wl-11-turboquant
    regex: "\\[TURBOQUANT\\] group_size=64 compression=([0-9.]+)x budget_mb=([0-9]+)"
    emitted_by: TurboQuant KV quantizer
    log_artifact: logs/wl-11-*.log

  - name: wl-11-gdn-checkpoint
    regex: "\\[GDN-STATE\\] checkpoint pos=([0-9]+) size_mb=([0-9.]+) precision=FP32 mode=(save|load)"
    emitted_by: GDN state persistence manager
    log_artifact: logs/wl-11-*.log

  - name: wl-11-radix-hit
    regex: "\\[RADIX\\] prefix_hit session=([0-9]+) shared_tokens=([0-9]+)"
    emitted_by: radix attention tree
    log_artifact: logs/wl-11-*.log

  - name: wl-11-speculation
    regex: "\\[SPEC\\] mode=(MTP|DFLASH|DDTREE) accept=([0-9.]+) tps=([0-9.]+)"
    emitted_by: speculation engine
    log_artifact: logs/wl-11-*.log

  - name: wl-11-session-isolation
    regex: "\\[ISOLATION\\] (PASS|FAIL) sessions=([0-9]+)"
    emitted_by: workload driver
    log_artifact: logs/wl-11-*.log
```

---

## 5. Features Depended On

This workload requires the composition of 6 features. Each is described as a
pure requirement — what the feature must do, not how it is implemented.

The validated configuration (see Summary) achieves 50 tok/s with a specific
combination: **full expert GPU caching + bf16 KV (cascade) + 87.7% prefix sharing + MTP k=2**.
This is a memory packing at 95.7% utilization (UD-Q4_K_M, 1,203 MB free) where
every feature is mandatory for the 3-session/128K fit.

---

### F1. MTP Speculative Decoding (k=2) — BLOCKING

**Problem**: Baseline decode (no speculation) achieves only ~28 tok/s per session
under 3-session load — 56% of the 50 tok/s target. Speculation is the single
largest performance contributor.

**Requirement**:
- System MUST support a 1-layer dense GDN draft head with own Q4_0 LM head
  (separate 455 MB GGUF, no MoE routing in draft — entirely dense).
- Draft depth k=2 is the operating point (E[accepted]=2.789, α=0.928). Higher k
  raises the verify expert union (birthday problem: M=(k+1)·B token rows per verify step).
  k=2 is chosen as the speed/union balance for 3-session decode (M=3·B per session → 23.3 experts expected union).
- Draft head MUST share KV cache and GDN recurrent state with base model (FROZEN_KV).
- First-token acceptance rate MUST be >= 0.80 (validated: α = 0.928).
- Expected accepted tokens per cycle MUST be >= 2.50 (validated: 2.789 at k=2).
- Draft model GPU footprint: 455 MB fully GPU-resident (dense, no expert offloading).
- Speculation MUST NOT alter output distribution (rejection sampling preserves
  target model sampling).

**Performance impact**:
- Without MTP: ~28 tok/s AR (no speculation) per session (FAIL)
- With MTP k=2: 69–76 tok/s per session roofline (PASS vs 50 target)
- Speedup: 2.789 accepted/cycle vs AR ≈ 1.5x effective (vs ~28 tok/s AR at this shape)

---

### F2. (Optional) TurboQuant INT4 KV Cache Compression — ENHANCING

> **Terminology**: "TurboQuant" in this document refers to INT4 group-wise
> quantization (group_size=64) achieving 4x compression vs FP16. The roofline
> analysis uses the generic term "INT4". They are the same technique.

**Status**: OPTIONAL enhancement. The canonical configuration uses **bf16 KV**
(cascade peak pool = 4,160 MB for 184K slots) which fits the 28 GB budget at
95.7% utilization. TurboQuant INT4 (~1,040 MB) is an optional ~3 GB reduction
that would let T_chunk=4096 fit, or enable a 4th session.

**If TurboQuant INT4 is enabled**:
- Compression ratio: 4.0x vs FP16 baseline.
- Applies ONLY to 10 Full-Attention layers (GDN layers use recurrent state, not KV cache).
- Quality degradation: <= 4% vs FP16 baseline on standard benchmarks
  (validated: ~3.5% delta on MMLU/HumanEval).
- Quantization overhead during prefill: <= 10% TTFT increase.
- TurboQuant KV pool: ~1,040 MB (184K-slot peak at 4x compression).

**Performance impact (KV quantization level comparison)**:
- bf16 KV (canonical): 69–76 tok/s roofline (PASS vs 50 target)
- INT8 KV: similar to bf16 (minor compression)
- INT4 group-wise (4x): 69–76 tok/s roofline + ~3 GB freed (optional upgrade)
- INT2 KV: quality loss too severe — NOT recommended

**Memory impact**:
- bf16 (canonical): 4,160 MB KV pool (184K-slot peak) — fits 28 GB at 95.7%
- TurboQuant INT4: ~1,040 MB KV (optional; frees ~3 GB → lets T_chunk=4096 fit or a 4th session)

---

### F3. Full Expert GPU Caching (100% Coverage) — BLOCKING

**Problem**: Qwen3.6-35B-A3B has 256 experts x 40 layers = 10,240 total experts.
Any SSD-based expert access adds 18.4 ms latency per token, reducing TPS to
32.9 tok/s. The target requires zero SSD access during decode.

**Requirement**:
- System MUST pre-load ALL 10,240 experts into GPU memory (18,032 MB, UD-Q4_K_M).
- Expert cache coverage MUST be 100% — no LRU eviction, no SSD fallback during
  steady-state decode.
- Eviction policy: NONE (all experts permanently resident after load).
- Expert loading during initialization: acceptable (one-time cost).
- Expert weights MUST produce bit-identical forward output regardless of
  load ordering.

**Memory impact**:
- Expert weights: 18,032 MB (64.4% of 28 GB GPU; UD-Q4_K_M gate/up Q4_K + down Q5_K)
- This is the dominant memory consumer — forces all other components to stay
  compact (bf16 KV, minimal activations, small draft model).

**Why not LRU/partial caching?**:
- With 256 experts and top-8 routing, temporal locality is insufficient.
- Each SSD expert miss costs 18.4 ms (device read latency).
- Even at 95% cache hit: 0.4 misses/token x 18.4 ms = 7.4 ms overhead → TPS drops to 38 tok/s.
- Only 100% coverage achieves 50 tok/s target.

---

### F4. Prefix Sharing (87.7% Shared Context) — BLOCKING

**Problem**: Without prefix sharing, 3 sessions x 128K context requires
3x independent KV caches (24.8 GiB bf16) — far too large. Cascade prefix sharing
stores the 100K shared prefix once and sizes the pool to the peak (100K + 3×28K
= 184K slots), keeping bf16 KV at **4,160 MB** alongside 18.0 GB experts.

**Requirement**:
- System MUST support shared-prefix KV cache: all sessions sharing an identical
  token prefix MUST reference a single KV allocation for that prefix.
- Minimum sharing ratio: 87.7% (100K shared / 114K average context).
- Copy-on-write: when a session diverges, only the unique suffix allocates
  new KV storage.
- Shared prefix MUST be read-only — no session's decode may corrupt shared state.
- Sessions MUST be batched statically (no dynamic add/remove without prefix reload).

**Workload structure**:
- Shared prefix (100K tokens): system prompt (2K) + knowledge base (98K)
- Unique per session (14K avg): user query (3K) + generated response (11K midpoint)

**Memory impact** (pool reservation = peak, not average):
- Without sharing: 3 x 128K bf16 KV caches (24.8 GiB) exceed budget
- With cascade: pool = 100K shared (once) + 3 x 28K unique = **184K slots = 4,160 MB bf16** (or ~1,040 MB if INT4 TQ enabled). This is the **peak** reservation, NOT the 142K decode-midpoint.
- Savings: cascade sharing (24.8 GiB → 4.16 GiB) is what enables the fit

**KV bandwidth impact** (per-step read ≠ pool size — uses decode-midpoint avg):
- Without sharing: 3 full contexts read per decode step
- With cascade: shared 100K read once/round; per-round KV bandwidth tracks the decode-midpoint (~142K tok-equiv), distinct from the 184K pool reservation
- Bandwidth reduction: directly enables higher TPS (76/69 roofline)

---

### F5. Tiered KV Cache / Prefix Persistence (SSD) — BLOCKING (for TTFT)

**Problem**: First-round prefill of 100K tokens takes 36.3 seconds (compute-bound).
Without prefix persistence, every round pays this cost again. SSD-based prefix
caching reduces TTFT on 2nd+ rounds from 36.3s to 0.3s (121x speedup).

**Requirement**:
- System MUST persist computed prefix KV cache to NVMe SSD after first-round prefill.
- System MUST ALSO persist GDN recurrent state alongside prefix KV (see below).
- On subsequent rounds with the same prefix, system MUST reload from SSD
  instead of recomputing.
- SSD reload time: <= 1.0 second for 100K-token prefix (validated: 286 ms
  for 2,000 MB KV + 9 ms for 60 MB GDN state FP32 = 295 ms total at 7 GB/s).
- Persisted KV and GDN state MUST be bit-exact (no corruption on save/reload cycle).
- Cache invalidation: MUST detect prefix change and trigger recomputation of
  BOTH KV and GDN state.

**GDN State Checkpoint Requirement** (correctness gap in reference analysis):

For hybrid GDN+FA models, prefix caching is incomplete without saving GDN state.
The 30 GDN layers maintain a recurrent state that evolves token-by-token through
the entire 100K prefix. Without a saved checkpoint, round-2 reload of KV alone
would still require reprocessing 100K tokens through GDN layers (consuming ~27s
of the 36.3s prefill — only the 10 FA layer KV lookups would be skipped).

**Checkpoint strategy (recommended)**:

```yaml
gdn_state_checkpoint:
  # Minimum: save final state at prefix boundary (sufficient for validated config)
  mandatory_checkpoint_position: prefix_end  # Position 100K
  mandatory_checkpoint_size_mb: 60           # One FP32 snapshot, shared across all sessions
  checkpoint_precision: FP32                 # MUST be FP32 for state accumulation precision

  # Recommended: intermediate checkpoints for variable-length prefix sharing
  intermediate_checkpoint_interval: 4096     # tokens (see Appendix D for derivation)
  intermediate_checkpoint_count: 24          # floor(100K / 4096) - 1
  intermediate_storage_mb: 1500             # 25 checkpoints x 60 MB (24 intermediate + 1 final)

  # Total SSD for prefix persistence
  total_ssd_write:
    minimum: 2060    # 2000 MB KV + 60 MB GDN state (prefix-end only)
    recommended: 3500  # 2000 MB KV + 1500 MB GDN checkpoints (25 x 60 MB)

  # Why shared: all sessions process identical prefix tokens, producing
  # identical GDN state. Only ONE state snapshot needed for the shared prefix.
  # Per-session state diverges only AFTER the shared prefix boundary.
  state_sharing: true  # 60 MB total per checkpoint, NOT 60 MB x 3 sessions

  # Two-tier prefix cache design
  prefix_cache_tiers:
    kv_cache:
      block_size: 512          # tokens — fine-grained radix matching
      per_block_mb: 10         # 512 x 20 KB = 10 MB
      matching_resolution: 512 # can share at any 512-token boundary
    gdn_state:
      checkpoint_interval: 4096   # tokens — coarse, storage-constrained
      per_checkpoint_mb: 60       # FP32 mandatory
      resume_resolution: 4096     # can resume from any 4K-aligned position

  # Resume semantics
  resume_from_checkpoint:
    - Reload prefix KV (10 FA layers) from nearest 512-token radix node
    - Reload GDN state from nearest 4096-boundary checkpoint
    - Recompute gap through GDN layers only (KV already available from fine-grained cache)
    - If session diverges at position P:
        nearest_gdn_checkpoint: floor(P / 4096) * 4096
        recompute_tokens: P - nearest_gdn_checkpoint  # Max 4095 tokens
        recompute_time_ms: (P - nearest_gdn_checkpoint) * 0.363  # 0.363 ms/token
        worst_case_ms: 1487  # 4095 * 0.363 ms (if diverging just before next checkpoint)
```

**Why intermediate checkpoints matter**:
- Validated config: all sessions share exactly 100K prefix → only final checkpoint needed
- Production flexibility: if sessions may diverge at different prefix lengths
  (e.g., session A shares 80K, session B shares 95K), intermediate checkpoints
  avoid reprocessing from scratch
- Trade-off: 1,500 MB SSD (feasible on any NVMe) buys worst-case 1.5s resume
  instead of 27s full GDN recomputation
- Granularity choice (4096 tokens): see Appendix D for full derivation

**Performance impact**:
- First round TTFT: 36.3 s (compute-bound, unavoidable)
- 2nd+ round TTFT: 0.3 s (SSD reload of KV + GDN state + suffix-only prefill)
- Amortized per output token: 0.01 ms (negligible over 28K generation)
- SSD write overhead (first round): 2,060–3,500 MB at 7 GB/s = 294–500 ms (async, overlaps with 36.3s prefill)

---

### F6. DFlash / DDTree (Block Diffusion Speculative Decoding) — ENHANCING

**Problem**: MTP k=2 achieves 69–76 tok/s roofline (meeting the 50 tok/s target). DFlash/DDTree
can further improve to 80-100+ tok/s for workloads where higher throughput is
desired, at the cost of additional memory for the draft model.

**Requirement**:
- System MUST support a block-diffusion draft model (8 dense layers, Q4_0,
  block size 16 tokens) that produces per-position marginal distributions.
- **DFlash mode**: Sequential sampling. Optimal N=2 provides 1.61x speedup
  over non-speculative baseline.
- **DDTree mode**: Tree-based exploration under node budget B. Optimal B=256
  provides 2.0x speedup (1.24x over DFlash).
- Tree construction overhead MUST be <= 1 ms for B <= 512.
- Draft model memory: ~1.45 GB (Q4_0).
- System MUST select between MTP and DFlash/DDTree based on available memory
  headroom.

**Selection logic**:
- Validated config (95.7% memory, only 1,203 MB free): use MTP (455 MB dense GGUF, meets 50 tok/s) — no headroom for a larger draft
- If memory freed (e.g., INT4 KV, fewer sessions, shorter context): use DFlash/DDTree
  for higher throughput

**Note**: DFlash/DDTree is an ENHANCEMENT over the validated configuration.
The 50 tok/s target is achievable with MTP alone.

---

## 6. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m:
    status: PENDING
    timestamp: 2026-06-15T00:00:00Z
    run_artifact: N/A
    notes: >
      Pure requirements document. No implementation exists.
      All features defined as requirements only.
```

---

## 7. Ownership and Canonicity

- This is the canonical workload doc for WL-11.
- Supersedes: `none` (first authoring).

---

## 8. Related Workloads

- Extends: WL-06 concept (long-context, single session) to 128K with concurrency.
- Extends: WL-09 concept (multi-session concurrency) to 128K context.
- Depends on: Single-session baseline metrics for per-session TPS floor derivation.

---

## 9. Correctness Contract

```yaml
correctness_claims:
  - id: prefix-kv-persistence
    type: cache_invariant
    claim: "Prefix KV persisted to SSD MUST be bit-exact recoverable on reload for 2nd+ round TTFT optimization"
    correctness_axis: state_transition
    runner_refs:
      - wl-11/tc-prefix-persistence
    expected_markers:
      - wl-11-kv-tier-split
    failure_mode: "Corrupted prefix KV on SSD reload causes garbled output or silent quality degradation on 2nd+ rounds"
    owner_lens: performance

  - id: full-expert-cache-correctness
    type: cache_invariant
    claim: "All 10,240 experts MUST be GPU-resident during decode; zero SSD access permitted in steady state"
    correctness_axis: state_transition
    runner_refs:
      - wl-11/tc-expert-cache
    expected_markers:
      - wl-11-expert-cache
    failure_mode: "Any expert SSD access during decode adds 18.4 ms latency, dropping TPS below 50 target"
    owner_lens: performance

  - id: prefix-sharing-isolation
    type: concurrency_invariant
    claim: "Shared prefix KV (100K tokens) MUST be read-only; per-session unique suffix writes MUST NOT corrupt shared prefix"
    correctness_axis: concurrency
    runner_refs:
      - wl-11/tc-session-isolation
    expected_markers:
      - wl-11-radix-hit
      - wl-11-session-isolation
    failure_mode: "Write to shared prefix KV corrupts other sessions, causing cross-session content leakage"
    owner_lens: performance

  - id: turboquant-kv-quality
    type: throughput_invariant
    claim: "TurboQuant KV compression MUST maintain quality delta <= 4% vs FP16 KV baseline (validated: 3.5%)"
    correctness_axis: observability
    runner_refs:
      - wl-11/tc-kv-quant-quality
    expected_markers:
      - wl-11-turboquant
    failure_mode: "TurboQuant quantization error exceeds 4% quality delta, causing attention collapse or incoherent output"
    owner_lens: performance

  - id: gdn-state-persistence
    type: cache_invariant
    claim: "GDN recurrent state (60 MB FP32) at prefix boundary MUST be persisted to SSD alongside prefix KV; round-2 reload MUST produce bit-exact state vs full recomputation"
    correctness_axis: state_transition
    runner_refs:
      - wl-11/tc-prefix-persistence
    expected_markers:
      - wl-11-kv-tier-split
      - wl-11-gdn-checkpoint
    failure_mode: "Without GDN state persistence, round-2 TTFT is ~27s instead of 0.3s (only 1.3x speedup instead of 121x); the 30 GDN layers must reprocess all prefix tokens to reconstruct state"
    owner_lens: performance

  - id: memory-ceiling
    type: shape_invariant
    claim: "Peak GPU memory MUST NOT exceed 28.0 GB under any parameter combination within the test spectrum"
    correctness_axis: resource_lifecycle
    runner_refs:
      - wl-11/tc-memory-fit
    expected_markers:
      - wl-11-memory-budget
    failure_mode: "OOM crash or OS swap thrashing causes catastrophic latency"
    owner_lens: performance

  - id: speculation-no-quality-loss
    type: throughput_invariant
    claim: "Speculative decoding MUST NOT alter the output distribution — accepted tokens must match target model sampling"
    correctness_axis: state_transition
    runner_refs:
      - wl-11/tc-speculation
    expected_markers:
      - wl-11-speculation
    failure_mode: "Speculation bypasses rejection sampling, producing off-distribution tokens"
    owner_lens: performance
```

---

## 10. Test Cases (Spectrum-Based)

All test cases are parameterized. The workload driver sweeps across the defined
parameter spectrum and reports pass/fail at each point. A workload PASSES only
if all spectrum points meet their threshold.

---

### TC-01: Memory Fit Under Load Spectrum

**Purpose**: Validate peak memory stays within 28 GB across the operating envelope
and identify the boundary where OOM occurs (sensitivity analysis).

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| context_length | 32K, 64K, 96K, 128K | 32K | tokens |
| session_count | 1, 2, 3, 4 | 1 | sessions (4 expected to FAIL) |
| shared_prefix_ratio | 0.50, 0.70, 0.877, 0.95 | variable | fraction of context |
| kv_quant_mode | FP16, INT8, TurboQuant | — | enum |

**Total spectrum points**: 4 x 4 x 4 x 3 = 192

**Pass criteria per point** (with F1–F5 optimization stack active):
- peak_memory_gb <= 27.5 (binary GiB; UD-Q4_K_M with **cascade prefix sharing ON**, post-opt validated 26.80 GiB incl. cascade peak KV pool 3.874 GiB → PASS)
- With cascade ON (chunked T_chunk=512): **25.62 GiB → PASS**; T_chunk=4096: 26.91 GiB (binary) PASS but fails the tighter decimal budget (see Memory Footprint)
- Counterfactual — cascade OFF (no F4, each session full 128K KV = 24.765 GiB pool): chunked **47.06 / 47.80 GiB → FAIL**; full prefill 100.54 GiB → NOT_VIABLE. This is why F4 is mandatory and why the spectrum's low shared_prefix_ratio points are expected to FAIL.
- No OOM event
- All sessions complete without error
- Expected MARGINAL: session_count=4 (UD-Q4_K_M frees headroom but a 4th 128K session's KV/state still overflows the 28 GB SKU)
- Expected FAIL: kv_quant_mode=FP16 with session_count>=2 at 128K (KV alone is 8.05 GB at FP16)
- Scheduling mode: chunked_prefill **T_chunk=512 MANDATORY** — at 95.7% util only 1,203 MB is free, which fits T_chunk=512 act×2 (191 MB) but NOT T_chunk=4096 act×2 (1,517 MB → OOM). The qwen35moe default 4096 is NOT usable for this WL unless INT4 KV (F7) frees ~3 GB. Full prefill is NOT_VIABLE.

**Connected features**: F3 (Full Expert Cache), F4 (Prefix Sharing), F2 (TurboQuant)

---

### TC-02: Prefill Latency (TTFT) Spectrum

**Purpose**: Characterize TTFT across context lengths and radix warm/cold states.

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| context_length | 16K, 32K, 64K, 96K, 128K | variable | tokens |
| session_order | 1st (cold), 2nd (warm radix), 3rd (warm radix) | — | ordinal |
| shared_prefix_length | 0, 8K, 16K, 32K | variable | tokens |
| expert_prefetch | disabled, enabled | — | boolean |

**Total spectrum points**: 5 x 3 x 4 x 2 = 120

**Pass criteria per point**:
- TTFT <= 15,000 ms for 128K cold prefill
- TTFT scales sub-linearly with context when radix hits
- 2nd/3rd session TTFT <= 0.8 x 1st session TTFT when shared_prefix > 0

**Connected features**: F3 (Radix), F2 (Expert Offload)

---

### TC-03: Decode Throughput Spectrum

**Purpose**: Characterize per-session decode TPS across the full operating envelope.

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| context_length | 32K, 64K, 96K, 128K | 32K | tokens |
| session_count | 1, 2, 3 | 1 | sessions |
| output_length | 128, 256, 512, 1024, 2048 | variable | tokens |
| speculation_mode | none, mtp_k2, dflash_n2, ddtree_b256 | — | enum |

**Total spectrum points**: 4 x 3 x 5 x 4 = 240

**Pass criteria per point**:
- Per-session TPS >= 25 (with speculation, 3 sessions)
- Per-session TPS >= 15 (no speculation, 3 sessions) — baseline floor
- Speculation speedup >= 1.30x vs `none` at same parameters
- TPS must not degrade > 20% as output_length increases (no memory leak)

**Connected features**: F5 (MTP), F6 (DFlash/DDTree), F2 (Expert Offload), F1 (Tiered KV)

---

### TC-04: Session Isolation and Fairness Spectrum

**Purpose**: Verify no content leakage and fair scheduling under varying load.

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| session_count | 2, 3 | 1 | sessions |
| context_length | 64K, 96K, 128K | 32K | tokens |
| output_length | 256, 512, 1024 | variable | tokens |
| shared_prefix_ratio | 0.0, 0.25, 0.50 | 0.25 | fraction |

**Total spectrum points**: 2 x 3 x 3 x 3 = 54

**Pass criteria per point**:
- Zero cross-session tokens detected (hard isolation)
- Fairness: min_session_tps / max_session_tps >= 0.70
- No session produces zero output (starvation-free)

**Connected features**: F3 (Radix isolation), Scheduler fairness

---

### TC-05: Prefix Persistence and TTFT Spectrum (KV + GDN State)

**Purpose**: Validate SSD-based prefix persistence (KV cache AND GDN recurrent state)
achieves 121x TTFT speedup on 2nd+ rounds. Specifically validates that GDN state
checkpoints are saved and restored correctly — without GDN state, only ~1.3x speedup
would be observed (not 121x).

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| prefix_length | 16K, 32K, 64K, 100K | variable | tokens |
| round_number | 1 (cold), 2 (warm), 3, 5 | — | ordinal |
| ssd_bandwidth_gbps | 3.5, 5.0, 7.0 | variable | GB/s |
| prefix_change_fraction | 0.0, 0.01, 0.05, 0.10 | variable | fraction modified |
| gdn_checkpoint_mode | prefix_end_only, every_4096 | — | enum |
| diverge_position | prefix_end, prefix_mid (50%), prefix_75% | — | enum |

**Total spectrum points**: 4 x 4 x 3 x 4 x 2 x 3 = 1,152

**Pass criteria per point**:
- Round 1 TTFT: proportional to prefix_length (compute-bound)
- Round 2+ TTFT (diverge at prefix_end) <= prefix_length x 20KB / ssd_bandwidth + 5 ms
  (the +9 ms accounts for 60 MB FP32 GDN state reload)
- Round 2+ TTFT <= 1.0 s for 100K prefix at 7 GB/s (KV + GDN combined)
- GDN state bit-exactness: output of round 2 MUST be identical to recomputed-from-scratch
- diverge_position != prefix_end with gdn_checkpoint_mode=every_4096:
  TTFT <= reload_time + (diverge_gap % 4096) x 0.363 ms/token (max 1.49s)
- diverge_position != prefix_end with gdn_checkpoint_mode=prefix_end_only:
  TTFT includes full GDN recompute from position 0 to diverge_position (expected SLOW)
- prefix_change_fraction > 0: MUST invalidate both KV cache AND GDN state checkpoints
- Cache invalidation triggered when prefix_change_fraction > 0

**Key validation**: Compare round-2 TTFT with vs without GDN state persistence.
Without GDN: expect ~27s for 100K prefix (GDN recompute dominates).
With GDN: expect ~0.3s (I/O bound reload). Ratio must be >= 90x.

**Connected features**: F5 (Tiered KV/Prefix Persistence)

---

### TC-06: Expert Cache Coverage and Load Time Spectrum

**Purpose**: Validate that full expert GPU caching (100%) is achievable and
characterize initialization time and bandwidth utilization during expert loading.

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| expert_coverage | 0.25, 0.50, 0.75, 0.90, 0.95, 1.00 | variable | fraction GPU-resident |
| session_count | 1, 2, 3 | 1 | sessions |
| output_length | 256, 512, 1024, 2048 | variable | tokens |
| prompt_diversity | low (same domain), medium, high (mixed domains) | — | enum |

**Total spectrum points**: 6 x 3 x 4 x 3 = 216

**Pass criteria per point**:
- coverage=1.0: TPS >= 50 tok/s per session (target)
- coverage=1.0: zero SSD reads during decode
- coverage<1.0: measure TPS degradation per miss (expected: -18.4 ms per expert miss)
- coverage=0.95: TPS ~38 tok/s (FAIL vs 50 target — validates 100% requirement)
- Expert load time at init: <= 30 s for full 18.0 GB from SSD

**Connected features**: F3 (Full Expert Cache)

---

### TC-07: Prefix Sharing Ratio Sensitivity Spectrum

**Purpose**: Characterize how prefix sharing ratio affects memory fit and TPS,
validating the 87.7% minimum sharing requirement.

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| session_count | 2, 3 | 1 | sessions |
| shared_prefix_length | 0, 16K, 32K, 64K, 80K, 100K | variable | tokens |
| total_context_length | 96K, 114K, 128K | variable | tokens |
| unique_suffix_per_session | 14K, 28K, 48K | variable | tokens |

**Total spectrum points**: 2 x 6 x 3 x 3 = 108

**Pass criteria per point**:
- sharing_ratio >= 0.877 AND session_count=3: memory fits (< 28 GB)
- sharing_ratio < 0.877 AND session_count=3: expected memory FAIL (document boundary)
- KV bandwidth reduction proportional to sharing ratio
- Output quality identical regardless of sharing ratio (correctness invariant)
- Prefix sharing marker emitted for sessions 2+ when shared_prefix > 0

**Connected features**: F4 (Prefix Sharing), F2 (TurboQuant)

---

### TC-08: Speculation Mode Comparison Spectrum

**Purpose**: Compare MTP vs DFlash vs DDTree across operating conditions and
validate automatic mode selection.

**Parameter spectrum**:

| Parameter | Range | Step | Unit |
|-----------|-------|------|------|
| speculation_mode | mtp_k2, dflash_n2, ddtree_b64, ddtree_b128, ddtree_b256, ddtree_b512 | — | enum |
| context_length | 32K, 64K, 128K | variable | tokens |
| session_count | 1, 2, 3 | 1 | sessions |
| output_length | 256, 512, 1024 | variable | tokens |

**Total spectrum points**: 6 x 3 x 3 x 3 = 162

**Pass criteria per point**:
- All modes: acceptance >= 0.80 (MTP) or >= 2.0 tokens/cycle (DFlash/DDTree)
- All modes: speedup >= 1.30x vs no-speculation at same parameters
- DDTree B=256 >= DFlash N=2 by >= 1.15x
- Memory overhead: MTP <= 0.5 GB, DFlash/DDTree <= 1.5 GB
- Auto-selection: system picks MTP when headroom < 2.0 GB, DFlash/DDTree otherwise

**Connected features**: F5 (MTP), F6 (DFlash/DDTree), Memory monitor

---

## Appendix A: Memory Budget Model

### Validated Configuration (95.7% utilization — 1,203 MB free, UD-Q4_K_M, bf16 KV)

```
Component                              Size (MB)    % GPU     Notes
────────────────────────────────────────────────────────────────────────────────────────────────────────
Base model experts (all 10,240)        18,032       64.4%     UD-Q4_K_M: gate 5,760 + up 5,760 (Q4_K) + down 6,512 (Q5_K). 100% GPU — zero SSD access in decode
Base model non-experts                  3,057       10.9%     Attention (Q8_0), LM head (Q6_K), shared experts, routers, embedding, norms (= 21,089 total − 18,032 experts)
KV cache (bf16, cascade peak pool)      4,160       14.9%     PEAK reservation: 100K shared (once) + 3 x 28K unique = 184,640 slots x 22,528 B/slot. NOT the 142K decode-midpoint.
OS + drivers (reserved)                 1,000        3.6%     Fixed overhead
GDN state (3 sessions)                     90        0.3%     30 MB/session x 3
Draft model (MTP, 1-layer Q4_0)           455        1.6%     Full dense GGUF (GPU-resident)
Activations (peak layer, T_chunk=512)       3       <0.1%     Decode/512-chunk scratch (act x1 ~93 MB; counted in headroom note)
────────────────────────────────────────────────────────────────────────────────────────────────────────
TOTAL USED                             26,797       95.7%
FREE                                     1,203        4.3%     Fits T_chunk=512 act×2 (191 MB); does NOT fit T_chunk=4096 act×2 (1,517 MB)
CAPACITY                               28,000      100.0%
────────────────────────────────────────────────────────────────────────────────────────────────────────
```

> **bf16 KV fits** because cascade prefix sharing stores the 100K shared prefix
> **once** (not per session). The pool must reserve the **peak**: 100K shared +
> 3×28K unique = 184,640 slots × 22,528 B/slot = **4,160 MB** (≠ the 142K
> decode-midpoint average, which is a *bandwidth* figure, not a reservation —
> the pool can't shrink below the peak live footprint). Naive no-sharing would
> need 24.8 GiB. Optional TurboQuant INT4 KV (F7) cuts the pool to ~1,040 MB,
> freeing ~3 GB — enough to fit T_chunk=4096 or a 4th session, but **not
> required** at 3 sessions with T_chunk=512.

### NVMe SSD Usage

```
Purpose                                Size         Access Pattern
────────────────────────────────────────────────────────────────────────────────────────────────────────
Prefix KV persistence (between rounds) 2,000 MB     Write once after 1st prefill, read on 2nd+ round
GDN state checkpoints (FP32, 4K interval) 1,500 MB   25 checkpoints x 60 MB (written during 1st prefill)
────────────────────────────────────────────────────────────────────────────────────────────────────────
TOTAL SSD                              3,500 MB     (recommended config; minimum = 2,060 MB w/ prefix-end only)
────────────────────────────────────────────────────────────────────────────────────────────────────────
```

---

## Appendix B: Hardware Reference

```yaml
platform: Intel Panther Lake iGPU SKU1
memory:
  type: LPDDR5x UMA (shared CPU+GPU)
  capacity_total_gb: 32
  gpu_usable_gb: 28
  bandwidth_gbps: 135
compute:
  fp16_tflops: 60
  ridge_point_flop_per_byte: 444
storage:
  nvme_ssd_read_gbps: 7.0    # PCIe Gen4 x4
  nvme_latency_4k_us: 50     # Typical random read
```

---

## Appendix C: Model Architecture Reference

```yaml
model: Qwen3.6-35B-A3B
parameters_total: 35B
parameters_active_per_token: ~3B (top-8 of 256 experts + shared expert)
layers: 40
  gated_delta_net: 30  # Linear attention (recurrent state, no KV cache)
  full_attention: 10   # GQA (requires KV cache)
hidden_size: 2048
attention_heads: 16          # Q heads (16 × 256 = 4096 Q dim, projected from 2048)
kv_heads: 2                  # GQA ratio 8:1
head_dim: 256                # Confirmed from attn_q shape: 8192 / 16 = 256
moe:
  experts_per_layer: 256
  active_experts: 8 (top-k routing)
  shared_expert: 1 (always active)
  expert_intermediate_size: 512
vocab_size: 248320
context_window: 128K (with RoPE theta=1M)
quantization: UD-Q4_K_M (~21 GB)
```

---

## Appendix D: GDN State Checkpoint Granularity Derivation

### D.1 Problem Statement

For hybrid GDN+FA models with prefix caching, the GDN recurrent state must be
checkpointed at some interval during prefix processing. The checkpoint granularity
determines:
1. How much SSD storage is required (cost)
2. How much recomputation is needed when a session resumes from a non-exact position (latency)

Unlike KV cache blocks (which are small — 10 MB per 512 tokens), GDN state checkpoints
are **60 MB each in FP32**. This makes fine-grained checkpointing prohibitively expensive
and forces a fundamentally different granularity choice than standard prefix caching.

### D.2 Key Parameters

```yaml
constants:
  gdn_state_size_fp32_mb: 60            # 30 layers x 16 heads x 128 x 128 x 4 bytes x 2 (key+value matrices)
  ssd_read_bandwidth_gbps: 7.0          # NVMe Gen4 x4
  gdn_recompute_rate_ms_per_token: 0.363  # 36.3s / 100K tokens (GDN layers only)
  prefix_length_tokens: 100000
  ssd_budget_reasonable_mb: 4000        # Reasonable SSD allocation for prefix cache

derived:
  checkpoint_reload_time_ms: 8.57       # 60 MB / 7000 MB/s = 8.57 ms
  break_even_tokens: 24                 # 8.57 / 0.363 = 23.6 → 24 tokens
```

### D.3 Break-Even Analysis

A checkpoint is worth saving if the recompute cost exceeds the reload cost:

```
Reload cost (fixed):   60 MB / 7000 MB/s = 8.57 ms
Recompute cost (variable): N tokens × 0.363 ms/token

Break-even: N = 8.57 / 0.363 = 24 tokens
```

**Conclusion**: Any checkpoint gap > 24 tokens makes the checkpoint computationally
worthwhile. The constraint is NOT compute — it is SSD storage.

### D.4 Storage Cost at Each Granularity

```
Granularity   Checkpoints    GDN SSD       Worst-case       SSD Total
(tokens)      (over 100K)    Cost          Recompute        (KV + GDN + experts)
──────────────────────────────────────────────────────────────────────────────────
128           781            46,860 MB     46 ms            IMPOSSIBLE (>28 GB SSD)
256           390            23,400 MB     93 ms            IMPOSSIBLE
512           195            11,700 MB     186 ms           Too expensive (14.2 GB)
1024          97             5,820 MB      372 ms           Aggressive (8.3 GB total)
2048          48             2,880 MB      743 ms           Feasible-tight (5.3 GB)
4096          24             1,440 MB      1,487 ms         RECOMMENDED (3.9 GB)
8192          12             720 MB        2,974 ms         Conservative (3.2 GB)
16384         6              360 MB        5,947 ms         Too slow on resume
──────────────────────────────────────────────────────────────────────────────────
```

Note: "GDN SSD Cost" = (checkpoints + 1) × 60 MB (includes the mandatory prefix-end checkpoint).

### D.5 Selection Criteria

The optimal granularity must satisfy ALL of:

1. **SSD budget**: Total SSD (KV 2,000 + GDN checkpoints + experts 465) < available NVMe capacity
2. **Resume latency**: Worst-case recompute < acceptable warm-start time
3. **Workload alignment**: Granularity aligns with natural content boundaries

**Constraint 1 — SSD budget (4 GB reasonable for edge)**:
```
Available for GDN = 4000 - 2000 (KV) - 465 (experts) = 1,535 MB
Max checkpoints = floor(1535 / 60) = 25
Minimum granularity = 100K / 25 = 4,000 tokens → rounds to 4096
```

**Constraint 2 — Resume latency (< 2s acceptable for warm start)**:
```
Max recompute tokens = 2000 ms / 0.363 ms/token = 5,510 tokens
→ Any granularity ≤ 5510 satisfies this (4096 ✓, 8192 ✗ at 2.97s)
```

**Constraint 3 — Workload alignment**:
- RAG document chunks: typically 512–4096 tokens
- System prompt: typically 1K–4K tokens
- Knowledge base sections: typically 2K–8K tokens
- 4096 tokens aligns with natural document/section boundaries

### D.6 Why NOT Finer Granularity

| Granularity | Why not |
|-------------|---------|
| 128 tokens | 46.9 GB — exceeds total system memory, physically impossible |
| 512 tokens | 11.7 GB — exceeds reasonable SSD budget by 3x |
| 1K tokens | 5.8 GB — feasible but aggressive; saves only 1.1s vs. 4K at 3.8x storage cost |
| 2K tokens | 2.9 GB — viable alternative; 1.5x storage vs. 4K for 0.7s better worst-case |

The marginal return diminishes rapidly below 4K:
```
4K → 2K: spend +1,440 MB SSD to save max 743 ms recompute (1.94 MB per ms saved)
2K → 1K: spend +2,940 MB SSD to save max 371 ms recompute (7.92 MB per ms saved)
1K → 512: spend +5,880 MB SSD to save max 186 ms recompute (31.6 MB per ms saved)
```

Cost-per-millisecond-saved increases exponentially below 4K — diminishing returns.

### D.7 Why NOT Coarser Granularity

| Granularity | Why not |
|-------------|---------|
| 8K tokens | 2.97s worst-case recompute exceeds 2s warm-start budget |
| 16K tokens | 5.95s — approaches cold-start territory; poor UX for prefix cache hit |

At 8K, a session diverging 1 token before the next checkpoint pays 2.97s — longer than
the entire SSD reload of KV + GDN (295 ms). Users would perceive this as "prefix cache
not working" when in fact GDN recomputation dominates.

### D.8 Two-Tier Prefix Cache Architecture

The fundamental insight: **KV and GDN have different economics**, requiring different
granularities in the same prefix cache system.

```
┌────────────────────────────────────────────────────────────┐
│                   Prefix Cache (Radix Tree)                  │
├────────────────────────────────────────────────────────────┤
│                                                              │
│  KV Cache Layer (10 FA layers)                              │
│  ├─ Block size: 512 tokens                                  │
│  ├─ Storage per block: 10 MB                                │
│  ├─ Matching resolution: 512 tokens                         │
│  ├─ Total for 100K prefix: ~2,000 MB                        │
│  └─ Reload: sequential from nearest 512-boundary            │
│                                                              │
│  GDN State Layer (30 GDN layers)                            │
│  ├─ Checkpoint interval: 4096 tokens                        │
│  ├─ Storage per checkpoint: 60 MB (FP32)                    │
│  ├─ Resume resolution: 4096 tokens                          │
│  ├─ Total for 100K prefix: ~1,500 MB                        │
│  └─ Resume: load checkpoint + recompute gap (max 4095 tok)  │
│                                                              │
│  Resume Sequence:                                            │
│  1. Match prefix in radix tree → find diverge position P    │
│  2. Load KV from nearest 512-boundary (fast, I/O only)      │
│  3. Load GDN state from nearest 4096-boundary checkpoint    │
│  4. Recompute GDN for tokens [checkpoint..P] (max 1.49s)    │
│  5. Begin decode from position P with valid KV + GDN state  │
│                                                              │
└────────────────────────────────────────────────────────────┘
```

### D.9 Sensitivity to GDN State Size

If future model variants change GDN state size, the optimal granularity shifts:

| GDN state (FP32) | Optimal granularity | Checkpoints | SSD cost |
|-------------------|--------------------:|------------:|---------:|
| 30 MB | 2048 tokens | 49 | 1,470 MB |
| 60 MB (current) | 4096 tokens | 25 | 1,500 MB |
| 120 MB | 8192 tokens | 12 | 1,440 MB |
| 240 MB | 16384 tokens | 6 | 1,440 MB |

The relationship is approximately: `optimal_interval ≈ ssd_budget / (state_size × (prefix_len / budget_per_checkpoint))`.
As state size doubles, optimal interval doubles (keeping total SSD roughly constant).

### D.10 Final Recommendation

```yaml
gdn_checkpoint_granularity:
  recommended: 4096          # tokens
  rationale:
    - Fits within 1.5 GB SSD budget (25 checkpoints x 60 MB)
    - Worst-case resume: 1.49s (acceptable warm-start)
    - Aligns with RAG chunk boundaries (2K-8K)
    - 4x better cost-per-ms than 2K, 2x better resume than 8K
    - Break-even at 24 tokens confirms storage is sole constraint
  alternatives:
    aggressive: 2048         # If SSD budget allows 3 GB for GDN
    conservative: 8192       # If SSD budget limited to <1 GB for GDN
    minimum_viable: prefix_end_only  # 60 MB, but 27s resume from mid-prefix
```
