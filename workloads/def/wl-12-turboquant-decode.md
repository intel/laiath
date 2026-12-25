---
wl_id: WL-12
wl_name: TurboQuant Long-Context Decode
last_reviewed: 2026-05-29
---

# WL-12: TurboQuant Long-Context Decode

> **Relationship to WL-05.** WL-12 mirrors WL-05's single-session
> long-context methodology (chunked prefill + MTP + radix prefix cache)
> but with **TurboQuant KV cache compression on** (Keys 3-bit, Values
> 4-bit; combined 0.875 bytes/elem ≈ 2.286× smaller than BF16; the
> +1 bit on V vs the earlier K3V2 path lifts cos_sim 0.94 → 0.997 at
> the cost of trading some compression for quality). Same engine flow,
> model, anchors, and unit policy as WL-05; only the KV stride and
> per-token KV bandwidth differ. WL-12 ships **two test cases** —
> TC-Release-1 (32K input) and TC-Release-2 (64K input) — both
> 512-token output, both used for long-context release reporting
> with TQ.
>
> **TQ source of truth** (K-161 ID retired): `docs/models/qwen3.6-35b-a3b/roofline/Qwen36_35B_A3B_TurboQuant_Analysis.md`.
>
> **Mapping to shape file** (`wl-12-turboquant-decode.json`):
> the JSON describes the same workload as a 2-turn `multi_turn` scenario
> with `cache_profile: cold_then_warm`. The "miss arm" in the
> TC-Release tables below ↔ JSON's **turn 1** (cold prefill of full
> input). The "hit arm" ↔ **turn 2** (radix-cached prefix + small new
> instruction tail). Two cases: `tq-32k-decode` (32K) and
> `tq-64k-decode` (64K), both 512 output tokens.

## Summary

| Property | Value |
|----------|-------|
| **Model** | Qwen3.6-35B-A3B (Hybrid MoE, 256e top-8, ~3B active/token) |
| **Quantization** | Base: UD-Q4_K_M (22.135 GB / 20.614 GiB); MTP head: Q4_0 (0.477 GB / 0.444 GiB); **KV cache: TurboQuant K=3-bit / V=4-bit (combined 0.875 bytes/elem, 2.286× theoretical compression)** |
| **Input / Output** | TC-Release-1: 32,768 / 512 tokens; TC-Release-2: 65,536 / 512 tokens |
| **Turns** | 1 |
| **Concurrency** | single (B=1) |
| **Cache State** | hit / miss (radix, varied via prompt-prefix overlap) |
| **Hardware** | Intel Panther Lake iGPU SKU1: 60 TFLOPs FP16, 135 GB/s peak / 105 GB/s measured, 28 GB UMA |
| **ctx_avg (TC-1)** | 32,768 + 256 = 33,024 (decode midpoint) |
| **ctx_avg (TC-2)** | 65,536 + 256 = 65,792 (decode midpoint) |
| **MTP Config** | k=2 chained drafts, alpha=0.928, E[accepted]=2.789 |
| **TQ KV/tok** | **0.01153 MB/tok effective** (vs 0.02049 baseline; ~1.78× effective reduction including TQ decompress-kernel overhead. Theoretical K3V4 compression is 2.286× at 0.875 bytes/elem, but realized speedup discounts ~57% of the savings for K Lloyd-Max centroid lookup + per-vector RMS rescale + inverse FWHT, V uniform-affine dequant (idx * scale + zero), and uncoalesced 3/4-bit reads not fully overlapping the DRAM stream. Effective stride 1.125 B/elem = theoretical 0.4375 + ~0.6875 absorbed kernel overhead — same absolute overhead as the previous K3V2 model.) |

### Performance Summary (AR Decode Phase, TQ K3V4 on)

| Test | Configuration | Metric | 100% @135 peak | 100% @105 measured | Target (80%@105) | Bottleneck | Δ vs Q4_K_M |
|------|---------------|--------|----------------|--------------------|--------------------|------------|-------------|
| TC-Release-1 (32K) | TQ AR | TPS | 44.03 tok/s | 34.25 tok/s | **27.4 tok/s** | Memory BW | **+9.5%** TPS |
| TC-Release-2 (64K) | TQ AR | TPS | 39.20 tok/s | 30.49 tok/s | **24.4 tok/s** | Memory BW | **+17.1%** TPS (KV share larger at 64K) |

### Performance Summary (MTP Decode Phase, k=2 chained, alpha=0.928, TQ K3V4 on)

| Test | Configuration | Metric | 100% @135 peak | 100% @105 measured | Target (80%@105) | Bottleneck | Δ vs Q4_K_M MTP |
|------|---------------|--------|----------------|--------------------|--------------------|------------|------------------|
| TC-Release-1 (32K) | TQ MTP | TPS | 72.60 tok/s | 56.47 tok/s | **45.2 tok/s** | Memory BW | **+6.8%** (KV share smaller in MTP round_BW) |
| TC-Release-2 (64K) | TQ MTP | TPS | 66.76 tok/s | 51.93 tok/s | **41.5 tok/s** | Memory BW | **+12.5%** (KV share grows with context) |

### TQ Delta Summary (K3V4 vs Q4_K_M baseline, BW-independent)

| Test | Mode | Q4_K_M @105 | TQ @105 | TQ TPS Gain | KV BW (Q4_K_M) | KV BW (TQ effective) | KV BW Reduction |
|------|------|-------------|---------|-------------|----------------|----------------------|------------------|
| TC-Release-1 (32K) | AR | 31.26 tok/s | 34.25 tok/s | **+9.5%** | 676.6 MB | 380.8 MB | −43.7% (effective) |
| TC-Release-1 (32K) | MTP k=2 | 52.85 tok/s | 56.47 tok/s | **+6.8%** | (verify+draft chain) | (verify+draft chain) | −43.7% on KV terms |
| TC-Release-2 (64K) | AR | 26.03 tok/s | 30.49 tok/s | **+17.1%** | 1,348.1 MB | 758.6 MB | −43.7% (effective) |
| TC-Release-2 (64K) | MTP k=2 | 46.14 tok/s | 51.93 tok/s | **+12.5%** | (verify+draft chain) | (verify+draft chain) | −43.7% on KV terms |

> **TQ benefit grows with context.** At 32K the KV term is ~20% of step_BW;
> at 64K it grows to ~33%; cutting it ~44% (effective ~1.78× compression
> after kernel overhead) therefore yields ~9.5% TPS at 32K vs ~17% TPS
> at 64K. This is the central reason WL-12 ships both shapes — the
> TC-Release-2 64K headline showcases TQ where it matters most.
>
> **K3V2 → K3V4 trade-off.** Adding a bit on V (2 → 4 bits) drops the
> theoretical compression from 3.2× to 2.286× (KV reduction 68.75% →
> 56.25%) in exchange for cos_sim 0.94 → 0.997 (near-lossless). At the
> effective slope (with kernel-overhead absorption), TPS gains shift
> from K3V2's +11.1% / +20.1% to K3V4's +9.5% / +17.1% — a ~1.5–3 point
> trade for quality. K3V4 is the right pick when the workload includes
> math / reasoning / long-form generation.
>
> **Why effective reduction is 43.7%, not 56.25% theoretical**:
> TurboQuant's raw K3V4 compression is 2.286× (0.875 bytes/elem K+V vs
> 2 bytes BF16), but realized BW savings discount for: (a) Lloyd-Max
> codebook lookup + QJL projection compute on every read, (b)
> uncoalesced 3-bit / 4-bit reads not fully overlapping the DRAM
> stream, (c) decompress-kernel launch overhead per FA layer.
> Empirically these reduce the realized KV-BW reduction from 56.25%
> theoretical to ~43.7% effective; the absolute kernel-overhead
> absorption (~0.6875 B/elem) is the same as in the K3V2 model since
> it's a per-FA-layer-per-step cost independent of bit-width. WL-12
> uses the empirical effective slope; theoretical-ceiling numbers are
> ~1.3× these targets.

> **BW anchors**: 135 GB/s = spec peak; 105 GB/s = measured under sustained
> decode. Decode phases are BW-bound (AI ~ 1.0 << ridge=444). Prefill at
> T=32K and T=64K is COMPUTE-bound (AI=15,090 / ~46,100 >> ridge=444; FA
> quadratic FLOPs scale as T² so AI grows ~3× from 32K to 64K).
> Thresholds use 80% of 105 measured for decode, 80% compute efficiency
> for prefill.

### Prefill Phase — per-kernel max(BW, compute) at 3 anchors (per skill §7.1)

| Test | Scenario | Chunks | Peak (135/60 TF) | Measured (105/30 TF) | Target (84/21 TF) |
|------|----------|-------:|---:|---:|---:|
| TC-Release-1 (32K) | Full input T=32,768 | 8 | **5.70 s** | **9.46 s** | **13.07 s** |
| TC-Release-1 (32K) | Tail prefill (prior=30,720, T=2,048) | 1 | **0.52 s** | **0.86 s** | **1.17 s** |
| TC-Release-2 (64K) | Full input T=65,536 | 16 | **14.32 s** | **24.78 s** | **34.52 s** |
| TC-Release-2 (64K) | Tail prefill (prior=63,488, T=2,048) | 1 | 0.70 s | 1.23 s | 1.70 s |

> **Per-skill §7.1**: per-chunk time = Σ_kernel max(BW, compute). At
> @30 TF measured, GDN proj + FA proj + shared experts flip to
> compute-bound; MoE expert + scatter/gather stay BW-bound; SDP is
> always compute-bound. The default chunk size was raised 512 → 4096
> per `laiath/crates/laiath-model/src/arches.rs` (qwen35moe arch, PR
> #609): at T_chunk=4096 the per-chunk weight reload is amortized over
> 8× more tokens, so TC-1 (32K) is 8 chunks and TTFT is 5.70 s @60 /
> **9.46 s @30** / 13.07 s @21. SDP cumulative (∝T², chunk-independent)
> is 1.47 s @60 / **2.94 s @30** / 4.19 s @21 at 32K. **At 64K the SDP
> T² term dominates** (2.94 × (65536/32768)² = **11.76 s @30**, most of
> the 24.78 s TC-2 TTFT), so larger chunks barely help the SDP term
> there — the chunk-size win is mostly on the non-SDP weight-reload term.
> Non-SDP per-kernel max(compute, mem-incl-BF16-activation) and lm_head
> last-token-only complete the TTFT total (TC-2 = 14.32 s @60 / **24.78
> s @30** / 34.52 s @21).
>
> **MoE per-chunk memory includes the BF16 expert activation** (gathered
> input M·topk·dim + gate/up/down output), not just the 256-expert
> weight reload — this is why the per-chunk MoE (~3 s over 8 chunks at
> 32K) is larger than a weight-only estimate. MoE is memory-bound at all
> anchors.
>
> **TQ K3V4 affects only the SDP KV-read BW term** (which is small
> vs SDP compute): the per-chunk kv_per_tok drops from 0.02049 to
> ~0.01153 effective MB/tok. This shaves ~0.05 s off chunked TTFT —
> negligible compared to the gap that the per-kernel correction
> closed. **TQ's main value remains decode-side, not prefill-side**.

### Memory Footprint

> **Single-table policy** mirrors WL-05/WL-08. All WL-12 enabled features
> (TurboQuant KV, MTP, radix prefix cache) are folded in.
>
> **Unit policy** (Golden Rule, skill §0): capacity is **binary** — bytes
> divided by `1024³` and labelled "GB" (= GiB). The 28 GB UMA SKU is
> `28 × 1024³ = 30,064,771,072 B` physically.
>
> **Methodology**: pure roofline. Pool model: paged KV pool (TQ K3V4
> effective stride = 1.125 bytes/elem, vs 2.0 for BF16; theoretical
> 0.4375 derated to 1.125 to absorb decompress-kernel scratch +
> alignment padding) + GDN slot pool. Activation uses per-block-type
> pools; `activation_per_token = 194,048 B`. Source:
> `skills/llm-roofline-analyzer/skill.md` Step 4.
>
> **Knobs**: **C=1**, MTP_enabled=yes (FA_layers_eff=11), radix_enabled=
> **yes** (long shared prefix) → cushion=3, num_slots=8. **TurboQuant
> K3V4 effective stride** = 1.125 bytes/elem (vs Q4_K_M baseline 2.0).
> **Targets** apply act × 2.0; weights / KV pool / GDN pool / OS × 1.0.

Pool derivations (kv_stride = 512):

**TC-Release-1 (max_ctx = 33,280):**
- Paged KV: `total_blocks = 1 × ⌈33280/64⌉ × 3 + 8 = 1,568`; `total_slots = 100,352`;
  `shared_FA_backing_TQ = 2 × 11 × 100,352 × 512 × 1.125 = 1,272,622,464 B = 1.184 GB`
  *(vs Q4_K_M baseline 2.105 GB → −0.921 GB freed by TQ K3V4; TQ
  effective stride 1.125 absorbs scratch + alignment overhead vs
  theoretical 0.4375)*
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB` *(unchanged — TQ does not compress GDN state)*
- Activation chunked (B=1, T=512): `194,048 × 1 × 512 + 993,280 = 100,345,856 B = 0.093 GB`
- Activation full (B=1, T=32,768): `194,048 × 1 × 32,768 + 993,280 = 6,359,558,144 B = 5.923 GB`

**TC-Release-2 (max_ctx = 66,048):**
- Paged KV: `total_blocks = 1 × ⌈66048/64⌉ × 3 + 8 = 3,104`; `total_slots = 198,656`;
  `shared_FA_backing_TQ = 2 × 11 × 198,656 × 512 × 1.125 = 2,518,198,272 B = 2.344 GB`
  *(vs Q4_K_M baseline 4.169 GB → −1.825 GB freed by TQ K3V4 — this
  is what makes 64K comfortably viable)*
- GDN slot: `30 × 8 × (524,288 + 24,576) × 4 = 526,909,440 B = 0.491 GB` *(unchanged)*
- Activation chunked (B=1, T=512): `194,048 × 1 × 512 + 993,280 = 0.093 GB`
- Activation full (B=1, T=65,536): `194,048 × 1 × 65,536 + 993,280 = 12,716,054,528 B = 11.846 GB`

| Component | TC-1 chunked (T=512) "GB" | TC-1 full (T=32,768) "GB" | TC-2 chunked (T=512) "GB" | TC-2 full (T=65,536) "GB" |
|-----------|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| Model weights (incl. MTP draft 0.477 GB) | 21.059 | 21.059 | 21.059 | 21.059 |
| Paged KV pool (TQ K3V4 effective stride=1.125, cushion=3, MTP=on) | 1.184 | 1.184 | 2.344 | 2.344 |
| GDN slot pool (num_slots=8) | 0.491 | 0.491 | 0.491 | 0.491 |
| Activation (× C=1) | 0.093 | 5.923 | 0.093 | 11.846 |
| OS overhead | 1.000 | 1.000 | 1.000 | 1.000 |
| **TOTAL (act × 1)** | **23.827** | **29.657 ❌** | **24.987** | **36.740 ❌** |
| **TARGET (act × 2)** | **23.920** | **35.580 ❌** | **25.080** | **48.586 ❌** |
| **Headroom (target vs 28 GB)** | **4.08** | **N/A (over by 7.58)** | **2.92** | **N/A (over by 20.59)** |

> ⚠️ **Critical**: full-prefill at both 32K and 64K does NOT fit on 28
> GB UMA — chunked prefill (T_chunk=4096, default raised 512→4096 per arches.rs PR #609) is mandatory at both shapes.
> What TQ K3V4 buys here is **headroom under chunked-prefill**: at
> 32K, TQ headroom is **4.08 GiB** (vs Q4_K_M's 3.16 GiB on WL-05),
> and at 64K TQ keeps the chunked target at **25.08 GiB** (2.92 GiB
> headroom), whereas Q4_K_M baseline at 64K would push the chunked
> TARGET to ~26.91 GiB (only ~1.09 GiB headroom — borderline-tight,
> technically viable but no safety margin for KV-pool growth or
> activation-buffer spike). **TQ K3V4 provides ~2.7× more headroom at
> 64K**, turning a borderline-viable shape into a comfortable one.
> (Note: K3V4 leaves slightly less headroom than the earlier K3V2
> path — 2.92 vs 3.18 GiB at 64K — because the +1 V bit grows the
> per-elem stride from 1.0 to 1.125 effective.)

### Advanced Features & Roofline Impact

| Feature | Roofline Impact | Status |
|---------|----------------|--------|
| **TurboQuant KV (K=3-bit, V=4-bit)** | KV per-token BW −43.7% effective (676.6→380.8 MB at 32K, 1,348.1→758.6 MB at 64K; theoretical −56.25% derated for decompress-kernel overhead); paged KV pool ~1.78× effective (TC-1: 2.105→1.184 GiB; TC-2: 4.169→2.344 GiB); +9.5% AR TPS at 32K, +17.1% AR TPS at 64K. Quality: cos_sim=0.997 (near-lossless; suitable for math/reasoning, code, long-form generation — V=4-bit lifts cos_sim from K3V2's 0.94) | **Required** |
| Continuous Batching | Not used at C=1; per-session evaluation only | N/A |
| MTP (k=2, alpha=0.928) | TC-1: 1.65× B=1 speedup (56.47 vs 34.25 @105); TC-2: 1.70× B=1 speedup (51.93 vs 30.49 @105). MTP+TQ stack: KV term in both verify and draft chain is TQ-compressed, so MTP picks up the KV-reduction benefit on top of its weight-amortization benefit. | Required |
| Prefix Attention (Radix) | TC-1: skips 7 of 8 prefill chunks per warm session (30,720 shared, T_chunk=4096) → **2.28× total throughput** (hit vs miss at this shape). TC-2: skips 15 of 16 chunks per warm session (63,488 shared) → **3.48× total throughput** (radix benefit grows at long context because absolute prefill saved is much larger). | Required |
| Chunked Prefill (T_chunk=4096, default raised 512→4096 per arches.rs PR #609) | **Mandatory at both shapes**: full-prefill activation at T=32K is 5.92 GiB (act×2 → 34.73 GiB total → NOT_VIABLE) and at T=64K is 11.85 GiB (→ 46.89 GiB → NOT_VIABLE). Chunked is the only viable scheduling mode. | Required |

---

## 1. Purpose and Classification

**Category**: Long-context single-session (TurboQuant release headline)

WL-12 demonstrates the engine's TurboQuant KV-cache compression
(**K=3-bit / V=4-bit**, the near-lossless path) at long-context
single-session shapes. It is the TurboQuant counterpart of WL-05, with
TC-Release-1 mirroring the WL-05 32K shape (direct apples-to-apples Δ
vs Q4_K_M baseline) and TC-Release-2 extending to 64K to showcase
TurboQuant's headline value proposition: **64K single-session is
comfortably viable on 28 GB UMA with TQ K3V4-compressed KV (2.92 GiB
headroom), versus borderline-tight under Q4_K_M baseline (~1.09 GiB
headroom — technically fits but no margin for KV-pool growth or
activation spike).** Quality target: cos_sim ≥ 0.99 (TQ paper measures
0.997 for 3b/4b combined — near-lossless, suitable for math /
reasoning / code / long-form generation; the earlier 3b/2b path
trades 0.997 → 0.94 cos_sim for 1.4× more compression).

WL-12 ships exactly **two test cases** — TC-Release-1 and
TC-Release-2 — intended for release-notes reporting at the long-context
TurboQuant operating points. All canonical regression / spectrum
coverage for single-session long-context (without TQ) lives in WL-05;
WL-12 does not duplicate that.

---

## 2. Test Cases

### TC-Release-1: 32K Single-Session with TurboQuant (Release Headline)

**Purpose**: Single release-headline test for long-context (32K-input)
single-session decode with TurboQuant KV compression on. Reports
end-to-end total throughput and the TPS Δ vs WL-05's Q4_K_M baseline at
the same shape, by varying whether the session's prompt warm-starts
against a previously-cached document (radix hit) or starts cold (radix
miss).

**Procedure**: 1 session arrives → chunked-prefill loop (T_chunk=4096,
default raised 512→4096 per arches.rs PR #609;
KV writes go through the TurboQuant compress kernel) → MTP decode (k=2;
KV reads go through the TQ decompress kernel; both verify and draft
chain see the compressed KV). MTP and radix are **always on** in both
arms; only the prompt prefix overlap is varied:
- **Hit arm**: the session's prompt shares an identical 30,720-token
  leading prefix with a prior request (e.g., same long document /
  system + RAG corpus). Radix tree finds the prefix and serves its
  TQ-compressed KV from cache.
- **Miss arm**: cold start — full 32,768-token prefill required.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- 1 session: 32,768 input + 512 output tokens
- Hit arm: 30,720 tokens shared leading prefix (≈7 chunks @ T_chunk=4096);
  2,048 unique tail tokens (1 chunk)
- Miss arm: full 32,768-token cold prefill (8 chunks)
- Mode: MTP k=2, α = 0.928, draft Q4_0; **TurboQuant K=3b/V=4b on**;
  radix on (both arms)
- Scheduling: chunked prefill (T_chunk=4096, default raised 512→4096 per arches.rs PR #609); ctx_max = 33,280
- Quant: Q4_K_M (UD) weights + TurboQuant K3V4 KV
- All times use **80% target** (BW prefill / 0.80; sys decode × 0.80)

**Anchors** (80% targets):
> ⚠️ **Prefill-wall model below is the BW-bound @105 GB/s model on the
> OLD T_chunk=512 schedule (8 chunks now, but the per-chunk-summed wall
> ms / boost figures here were NOT recomputed for 4096 — see flag in
> change report). The validated 4096 per-kernel max(BW,compute) TTFT is
> in the §Prefill Phase table: TC-1 = 5.70 s @60 / 9.46 s @30 / 13.07 s
> @21. Use that for prefill latency; the @105 BW-bound wall below is a
> separate, now-stale model retained pending revalidation.**
- Per-chunk prefill step (1 session × T_chunk=512 [stale], BW-bound by
  full-model load): baseline 22,135 / 105 / 0.80 = 263.5 ms; KV grows
  0 → 32,256 tokens prior over 64 chunks (+372 MB under TQ K3V4
  effective vs +660 MB baseline), so per-chunk time ranges 263.58 →
  268.01 ms (≤1.7% drift). Per-chunk-summed averages used in the
  table below:
  - Full-session prefill (64 chunks, prior_K = 0..32,256): SUM =
    **17,011 ms** @80%; avg = **265.80 ms/chunk** *(stale: 512-model)*
  - Tail prefill (4 chunks, prior_K = 30,720..32,256): SUM = **1,072
    ms** @80%; avg = **267.91 ms/chunk** *(stale: 512-model)*
- AR decode TQ (system @ 80% target): **27.4 tok/s** (per-session same)
- MTP decode TQ (system @ 80% target): **45.2 tok/s** (per-session same)
- Decode wall (512 output tokens @ 45.2 sys MTP-TQ): 512 / 45.2 × 1000 =
  **11,334 ms**

**Roofline Targets — Decode Phase (TPS / TPOT) at ctx_max=33,280**:

| B | Quant | Mode | Step / Round BW (MB) | 100% @ 135 (sys) | 100% @ 105 (sys) | Target (80% @ 105, sys) | TPOT @ 105 |
|---:|-------|------|---:|---:|---:|---:|---:|
| 1 | Q4_K_M (ref) | AR baseline | 3,361.96 | 40.16 tok/s | 31.26 tok/s | **25.0 tok/s** | 32.0 ms |
| 1 | Q4_K_M (ref) | MTP k=2 | 5,541.33 | 67.92 tok/s | 52.85 tok/s | **42.3 tok/s** | 18.9 ms (effective) |
| 1 | **TQ 3b/4b (eff)** | AR | **3,066.12** | **44.03 tok/s** | **34.25 tok/s** | **27.4 tok/s** | 29.2 ms |
| 1 | **TQ 3b/4b (eff)** | MTP k=2 | **5,186.21** | **72.60 tok/s** | **56.47 tok/s** | **45.2 tok/s** | 17.7 ms (effective) |

> **TQ delta (single-session, B=1)**: AR +9.5% TPS; MTP +6.8% TPS.
> The MTP delta is smaller than AR because non-KV terms (MoE expert
> union, draft weights) are larger fractions of MTP round_BW than of
> AR step_BW, so the same KV-only −43.7% effective reduction shifts a
> smaller fraction of total bytes.

**Chunk count derivation** (T_chunk=4096, default raised 512→4096 per arches.rs PR #609):
- Radix miss: full 32,768-token prefill → ⌈32,768 / 4096⌉ = **8 chunks**
- Radix hit: 30,720-token prefix served from radix; 2,048-token unique
  tail prefilled → ⌈2,048 / 4096⌉ = **1 chunk**

**Pass criteria** (radix hit vs miss; total served = 32,768 + 512 = 33,280 tokens):

| Radix | Prefill chunks | Prefill wall | Decode wall (B=1 MTP+TQ) | Total wall | Total TPS | Boost |
|---|---:|---:|---:|---:|---:|---:|
| **miss** | 8 chunks | 17,011 ms *(stale: 512-model)* | 11,334 ms | 28,345 ms | **1,174 tok/s** | 1.00× |
| **hit**  | 1 chunk | 1,072 ms *(stale: 512-model)* | 11,334 ms | 12,406 ms | **2,683 tok/s** | **2.28×** |

**Reported metrics**:
- **Total throughput boost (radix hit / miss)** = **2.28×** at this
  32K-input / 30,720-shared / 512-output workload (33,280 tokens
  served).
- **Decode-time TPS (B=1 MTP+TQ, isolated decode steady state at
  ctx_avg=33,024)** = **45.2 tok/s** (system = per-session at C=1).
- **TQ TPS gain vs Q4_K_M MTP at same shape**: 45.2 / 42.3 = **+6.8%**.
- **TQ TPS gain vs Q4_K_M AR at same shape (E2E AR-mode reference)**:
  27.4 / 25.0 = **+9.5%** (matches the AR Performance Summary).

---

### TC-Release-2: 64K Single-Session with TurboQuant (Long-Context TQ Headline)

**Purpose**: Long-context release-headline test demonstrating that
TurboQuant makes 64K single-session viable on 28 GB UMA. Mirrors
TC-Release-1's methodology at 2× input length. Reports the TPS Δ vs
the (theoretical) Q4_K_M baseline at the same shape — Q4_K_M at 64K
single-session is borderline-viable (chunked target ~26.91 GiB, only
1.09 GiB headroom), so the TQ Δ here is both a throughput gain
*and* a viability gain.

**Procedure**: same as TC-Release-1, scaled to 65,536 input + 512
output. Hit-arm shared prefix = 63,488 tokens; miss-arm = full cold
prefill.

**Target**: 80% × @105 GB/s measured BW; 80% × @60 TFLOPs compute.

**Parameters** (fixed):
- 1 session: 65,536 input + 512 output tokens
- Hit arm: 63,488 tokens shared leading prefix (≈15 chunks @ T_chunk=4096);
  2,048 unique tail tokens (1 chunk)
- Miss arm: full 65,536-token cold prefill (16 chunks)
- Mode: MTP k=2, α = 0.928, draft Q4_0; **TurboQuant K=3b/V=4b on**;
  radix on (both arms)
- Scheduling: chunked prefill (T_chunk=4096, default raised 512→4096 per arches.rs PR #609); ctx_max = 66,048
- Quant: Q4_K_M (UD) weights + TurboQuant K3V4 KV
- All times use **80% target**

**Anchors** (80% targets):
> ⚠️ **Prefill-wall model below is the BW-bound @105 GB/s model on the
> OLD T_chunk=512 schedule (16 chunks now, but the per-chunk-summed wall
> ms / boost figures here were NOT recomputed for 4096 — see flag in
> change report). The validated 4096 per-kernel max(BW,compute) TTFT is
> in the §Prefill Phase table: TC-2 = 14.32 s @60 / 24.78 s @30 /
> 34.52 s @21. At 64K the SDP T² term dominates (2.94 × (65536/32768)²
> = 11.76 s @30, most of the 24.78 s), so chunk size barely helps the
> SDP term. Use the §Prefill Phase table for prefill latency; the @105
> BW-bound wall below is a separate, now-stale model retained pending
> revalidation.**
- Per-chunk prefill step: KV grows 0 → 65,024 tokens prior over 128
  chunks (+750 MB under TQ K3V4 effective vs +1,332 MB baseline),
  per-chunk time 263.58 → 272.51 ms (≤3.4% drift). Per-chunk-summed:
  - Full-session prefill (128 chunks, prior_K = 0..65,024): SUM =
    **34,310 ms** @80%; avg = **268.05 ms/chunk** *(stale: 512-model)*
  - Tail prefill (4 chunks, prior_K = 63,488..65,024): SUM = **1,090
    ms** @80%; avg = **272.40 ms/chunk** *(stale: 512-model)*
- AR decode TQ (system @ 80% target): **24.4 tok/s**
- MTP decode TQ (system @ 80% target): **41.5 tok/s**
- Decode wall (512 output tokens @ 41.5 sys MTP-TQ): 512 / 41.5 × 1000 =
  **12,325 ms**

**Roofline Targets — Decode Phase (TPS / TPOT) at ctx_max=66,048**:

| B | Quant | Mode | Step / Round BW (MB) | 100% @ 135 (sys) | 100% @ 105 (sys) | Target (80% @ 105, sys) | TPOT @ 105 |
|---:|-------|------|---:|---:|---:|---:|---:|
| 1 | Q4_K_M (ref) | AR baseline | 4,033.32 | 33.47 tok/s | 26.03 tok/s | **20.83 tok/s** | 38.4 ms |
| 1 | Q4_K_M (ref) | MTP k=2 | 6,347.01 | 59.32 tok/s | 46.14 tok/s | **36.9 tok/s** | 21.7 ms (effective) |
| 1 | **TQ 3b/4b (eff)** | AR | **3,443.93** | **39.20 tok/s** | **30.49 tok/s** | **24.4 tok/s** | 32.8 ms |
| 1 | **TQ 3b/4b (eff)** | MTP k=2 | **5,639.59** | **66.76 tok/s** | **51.93 tok/s** | **41.5 tok/s** | 19.2 ms (effective) |

> **TQ delta (single-session, B=1) at 64K**: AR +17.1% TPS; MTP +12.5%
> TPS. Both deltas are larger than at 32K because the KV term grows
> linearly with ctx_avg while non-KV terms are fixed — KV's share of
> step_BW rises 20% → 33%, so the same −43.7% effective KV-only
> reduction compresses a larger fraction of total BW.

**Chunk count derivation** (T_chunk=4096, default raised 512→4096 per arches.rs PR #609):
- Radix miss: full 65,536-token prefill → ⌈65,536 / 4096⌉ = **16 chunks**
- Radix hit: 63,488-token prefix served from radix; 2,048-token unique
  tail prefilled → ⌈2,048 / 4096⌉ = **1 chunk**

**Pass criteria** (radix hit vs miss; total served = 65,536 + 512 = 66,048 tokens):

| Radix | Prefill chunks | Prefill wall | Decode wall (B=1 MTP+TQ) | Total wall | Total TPS | Boost |
|---|---:|---:|---:|---:|---:|---:|
| **miss** | 16 chunks | 34,310 ms *(stale: 512-model)* | 12,325 ms | 46,634 ms | **1,416 tok/s** | 1.00× |
| **hit**  | 1 chunk | 1,090 ms *(stale: 512-model)* | 12,325 ms | 13,414 ms | **4,924 tok/s** | **3.48×** |

**Reported metrics**:
- **Total throughput boost (radix hit / miss)** = **3.48×** at this
  64K-input / 63,488-shared / 512-output workload (66,048 tokens
  served). Boost is much larger than TC-Release-1 because prefill
  dominates total wall at long context (74% at miss vs 60% at TC-1
  miss), so cutting prefill 16× via radix (16 chunks → 1 tail chunk at T_chunk=4096) has more leverage.
- **Decode-time TPS (B=1 MTP+TQ, isolated decode steady state at
  ctx_avg=65,792)** = **41.5 tok/s**.
- **TQ TPS gain vs Q4_K_M MTP at same shape**: 41.5 / 36.9 = **+12.5%**.
- **TQ TPS gain vs Q4_K_M AR at same shape (E2E AR-mode reference)**:
  24.4 / 20.83 = **+17.1%** (matches the AR Performance Summary).
- **TQ memory headroom gain vs Q4_K_M chunked TARGET**: 2.92 GiB
  (TQ K3V4 on 28 GiB) vs 1.09 GiB (Q4_K_M on 28 GiB) — **TQ K3V4
  gives ~2.7× more headroom at 64K**, the difference between a
  comfortable and a borderline-tight operating point.

---

## 3. Status with Freshness

```yaml
status_per_model:
  qwen3.6-35b-a3b-ud-q4_k_m+turboquant-3b4b:
    status: PENDING
    timestamp: 2026-05-29T00:00:00Z
    run_artifact: null
```

---

## 4. Ownership and Canonicity

- This is the canonical workload doc for WL-12 (TurboQuant Long-Context
  Single-Session).
- Supersedes: `none`
- TurboQuant source of truth (K-161 ID retired): `docs/models/qwen3.6-35b-a3b/roofline/Qwen36_35B_A3B_TurboQuant_Analysis.md`
  + `docs/models/qwen3.6-35b-a3b/roofline/Qwen36_35B_A3B_TurboQuant_Analysis.md`
  (analysis date 2026-05-11; per-WL ceilings table omits WL-12 explicitly
  — WL-12 ceilings derived independently here using skill v2).

---

## 5. Related Workloads

- Mirrors: WL-05 (Document Summarization, 32K Q4_K_M baseline) — same
  methodology without TurboQuant; TC-Release-1 is the direct apples-to-
  apples Δ vs WL-05.
- Depends on: TurboQuant compress/decompress kernels (M2-TQ), MTP (M5),
  radix prefix attention (M2), chunked prefill scheduling.
- Cross-checks: WL-08 (parallel sessions 32K, MTP, no TQ) for MTP
  control-plane overhead model; WL-11 (128K 3-session Q5_K_M) for
  alternate long-context shape.

---

## Appendix: Calculation Provenance

- step_BW formula (Q4_K_M baseline): `step_BW(ctx_avg) = 2,685.35 +
  0.02049 × ctx_avg` (skill v2 calibration). The KV-per-token slope
  0.02049 comes from `10 FA layers × 2 (K+V) × 2 heads × 256 head_dim
  × 2 bytes / 1e6 = 0.02048` MB/tok (rounded to 0.02049 for skill v2).
- **TurboQuant K3V4 step_BW**: `step_BW_TQ(ctx_avg) = 2,685.35 +
  0.01153 × ctx_avg`. The TQ K3V4 effective KV-per-token slope is
  **0.01153 MB/tok = 0.02049 × (1.125 / 2.0)**. The theoretical
  K3V4 compression is 2.286× (K=3-bit 0.375 B + V=4-bit 0.5 B =
  0.875 B/elem vs BF16's 2 B/elem; theoretical slope 0.00897 MB/tok),
  but the realized KV-bandwidth saving is derated to ~43.7% to absorb:
  - K Lloyd-Max centroid lookup + per-vector RMS rescale + inverse FWHT,
    V uniform-affine dequant (idx * scale + zero) on every read
  - Uncoalesced 3-bit / 4-bit reads not fully overlapping the DRAM
    stream (sub-byte packing breaks 64-byte burst alignment)
  - Decompress-kernel launch overhead per FA layer per step
  The absolute kernel-overhead absorption (0.6875 B/elem stride
  inflation: 1.125 effective − 0.4375 theoretical) matches the K3V2
  model's absorption (1.0 effective − 0.3125 theoretical), since it's
  a per-FA-layer-per-step cost independent of bit-width.
  Non-KV terms are unchanged (TQ does not compress weights or GDN state).
- TQ K3V4 KV per-token (BW analysis):
  - At ctx_avg=33,024 (TC-1): TQ KV = 0.01153 × 33,024 = **380.8 MB**
    (vs Q4_K_M baseline 676.6 MB; **−43.7% effective**)
  - At ctx_avg=65,792 (TC-2): TQ KV = 0.01153 × 65,792 = **758.6 MB**
    (vs Q4_K_M baseline 1,348.1 MB; **−43.7% effective**)
- AR step_BW @ ctx_max sweep:
  - TC-1 Q4_K_M: 2,685.35 + 0.02049 × 33,024 = **3,361.96 MB** → @105 = 31.26; @80% = 25.0
  - TC-1 TQ K3V4 (eff): 2,685.35 + 0.01153 × 33,024 = **3,066.12 MB** → @105 = 34.25; @80% = 27.4
  - TC-2 Q4_K_M: 2,685.35 + 0.02049 × 65,792 = **4,033.32 MB** → @105 = 26.03; @80% = 20.83
  - TC-2 TQ K3V4 (eff): 2,685.35 + 0.01153 × 65,792 = **3,443.93 MB** → @105 = 30.49; @80% = 24.4
- **MTP-KV accounting** (skill §6.3):
  - Verify reads base KV **once per round** (qlen=k+1=3 attends prior
    KV via causal mask, single FA pass).
  - Draft chain reads draft-layer KV (1 FA layer ≈ base_kv/10).
  - Both are TQ-compressed (effective 0.5625×) since the engine TQ
    kernels operate at the layer level.
  - draft_kv_TQ at TC-1 ctx_max=33,280: 380.77 / 10 = **38.08 MB**
  - draft_kv_TQ at TC-2 ctx_max=66,048: 758.58 / 10 = **75.86 MB**
- **MTP round_BW** at B=1, with TQ K3V4 effective:
  - **TC-1 (ctx_max=33,280):**
    - verify_BW = 2,077.19 + E_union(3)·72.88 + 1·380.77 + 0
                = 2,077.19 + 1,698.10 + 380.77 = **4,156.06 MB**
    - draft chain (k=2) = 2 × (477 + 1·38.08) = 2·515.08 = **1,030.15 MB**
    - **round_BW** = 4,156.06 + 1,030.15 = **5,186.21 MB**
    - sys MTP @105 = `1 × 2.789 × 1000 × 105 / 5,186.21` = 56.47 tok/s;
      @80% = **45.2 tok/s**
  - **TC-2 (ctx_max=66,048):**
    - verify_BW = 2,077.19 + 23.3·72.88 + 758.58 + 0 = **4,533.88 MB**
    - draft chain (k=2) = 2 × (477 + 1·75.86) = 2·552.86 = **1,105.72 MB**
    - **round_BW** = 4,533.88 + 1,105.72 = **5,639.59 MB**
    - sys MTP @105 = `1 × 2.789 × 1000 × 105 / 5,639.59` = 51.93 tok/s;
      @80% = **41.5 tok/s**
- **MTP round_BW Q4_K_M reference** (for Δ calculation; same skill §6.3
  recipe with KV slope 0.02049 instead of TQ K3V4 effective 0.01153):
  - TC-1 (ctx_max=33,280):
    - verify_BW = 2,077.19 + 23.3·72.88 + 676.7 + 0 = **4,451.99 MB**
    - draft chain (k=2) = 2 × (477 + 1·67.67) = **1,089.34 MB**
    - round_BW = **5,541.33 MB**
    - sys MTP @105 = 1·2.789·1000·105/5,541.33 = 52.85 tok/s; @80% = **42.3 tok/s**
  - TC-2 (ctx_max=66,048):
    - verify_BW = 2,077.19 + 23.3·72.88 + 1,348.1 + 0 = **5,123.39 MB**
    - draft chain (k=2) = 2 × (477 + 1·134.81) = **1,223.62 MB**
    - round_BW = **6,347.01 MB**
    - sys MTP @105 = 1·2.789·1000·105/6,347.01 = 46.14 tok/s; @80% = **36.9 tok/s**
- Per-chunk full prefill (chunk i, TQ K3V4 effective; chunk size now
  T_chunk=4096, default raised 512→4096 per arches.rs PR #609): `BW =
  22,135 + (i−1) × 4096 × 0.01153 + 4096 × 0.01153` MB; time @100% =
  BW/105 ms; @80% = ÷0.80. ⚠️ The summed wall ms below were NOT
  recomputed for the 4096 BW-bound model (no validated 4096 wall
  numbers supplied — see change-report flag); chunk *counts* are
  updated to the 4096 schedule. For validated prefill latency use the
  §Prefill Phase per-kernel max(BW,compute) TTFT (TC-1 9.46 s @30,
  TC-2 24.78 s @30).
  - **TC-1**: 8 chunks (was 64). Sum **17,011 ms @80%** *(stale: 512-model)*.
  - **TC-2**: 16 chunks (was 128). Sum **34,310 ms @80%** *(stale: 512-model)*.
- Per-chunk tail prefill (TQ K3V4 effective):
  - TC-1 (prior_shared=30,720, 1 chunk at T_chunk=4096): SUM = **1,072 ms @80%** *(stale: 512-model)*.
  - TC-2 (prior_shared=63,488, 1 chunk at T_chunk=4096): SUM = **1,090 ms @80%** *(stale: 512-model)*.
- Decode walls:
  - TC-1: 512 / 45.2 × 1000 = **11,334 ms**
  - TC-2: 512 / 41.5 × 1000 = **12,325 ms**
- Total served:
  - TC-1: 32,768 + 512 = **33,280 tokens**
  - TC-2: 65,536 + 512 = **66,048 tokens**
- Cross-checked against `skills/llm-roofline-analyzer/skill.md` Step 4
  (memory) and §6.3 (batched MTP), and `docs/models/qwen3.6-35b-a3b/roofline/Qwen36_35B_A3B_TurboQuant_Analysis.md` (K-161 ID retired) /
  TurboQuant_Analysis.md §3.4 (TQ compression ratios — 3.2× for 3b/2b,
  2.286× for 3b/4b near-lossless); all values within ≤0.5 ms /
  ≤0.001 GiB rounding tolerance.
  Note on MTP-KV accounting: WL-12 applies skill §6.3 with two
  refinements established during WL-08 work — verify reads base KV
  **once per round** (qlen=k+1 attends prior KV via causal mask, not
  k+1 separate reads) and draft chain reads only the **1-layer draft
  KV ≈ base_kv/10** (FROZEN_KV; draft head has its own single FA
  layer). This makes WL-12's Q4_K_M MTP reference (52.85 tok/s @105
  for TC-1) numerically distinct from WL-05's published 42.9 tok/s
  anchor (which uses the older `draft_step = full_draft_GGUF +
  base_KV` formulation). Use the WL-12 Q4_K_M reference column for
  apples-to-apples Δ within this doc; cross-WL comparisons against
  WL-05 anchors should be flagged for the MTP-KV-accounting
  difference.

### Why TQ Δ at 64K (+17.1% AR) is larger than at 32K (+9.5% AR)

The KV term scales linearly with ctx_avg while every non-KV term in
step_BW is fixed at 2,685.35 MB. KV's share of step_BW therefore rises
with context:

| Shape | KV term (Q4_K_M) | Non-KV | Total step_BW | KV share |
|---|---:|---:|---:|---:|
| 32K (ctx_avg=33,024) | 676.6 | 2,685.35 | 3,361.96 | 20.1% |
| 64K (ctx_avg=65,792) | 1,348.1 | 2,685.35 | 4,033.32 | 33.4% |

Cutting the KV term ~44% (TQ K3V4 effective reduction) removes more
absolute MB at 64K (−589.5 MB) than at 32K (−295.8 MB). Resulting
step_BW reduction is 8.8% (32K) vs 14.6% (64K); the corresponding TPS
gain (1/(1−reduction)−1) is **+9.5% / +17.1%**. This is also why WL-12
ships **two** TC cases — TC-1 quantifies the modest gain; TC-2 the
headline-grade gain that meaningfully closes the 64K viability gap.

> **Note on conservatism**: the doc's TPS targets use TQ K3V4's
> *effective* KV-BW reduction (~43.7%), not its theoretical ceiling
> (~56.25%, from 0.875 vs 2.0 bytes/elem). Theoretical-ceiling TPS
> gains would be +12.6% / +23.2% at 32K/64K respectively (using slope
> 0.00897 instead of 0.01153). WL-12 anchors at the conservative
> ~43.7% effective figure to leave headroom for the engine TQ kernel
> to reach its theoretical ceiling over time.
