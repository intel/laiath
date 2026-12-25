# Fused GDN chunked prefill on XMX (one launch per mixer; Qwen4-35B-A3B, B70, 2026-12)

Evidence grade: **O** (one model, one card). Source: LAIATH draft PR #298,
`laiath/crates/laiath-kernels/sycl/esimd_qwen4moe_gdn_prefill.cpp` (its header comment has the full
math, layouts and thread roles; read it with this file).

Shape: n_qk 16 heads, n_v 32 heads, s_k = s_v = 128, conv kernel 4, L2-normalised q / k, gated
delta rule; 30 of 40 layers are GDN. Prefill m = 2548 (one 4K chunk).

## What it replaces and what it gains

The decode-born chain after the input projections — transpose → depthwise conv with state →
SiLU → q/k/v split + expand → gate → sigmoid(beta) → **sequential** delta-rule kernel → RMSNorm →
sigmoid(z) → mul → f32 → bf16 staging — becomes **one kernel** plus a tiny conv-history writeback.

| per 2048-row GDN layer (vtune-lite) | before | after v1 |
|---|---|---|
| sequential GDN core | 2.655 ms | — |
| glue kernels (transposes, conv, SiLU, norm, sigmoid, mul, gate) | 1.61 ms | — |
| fused kernel | — | 0.707 ms |
| input staging passes | 4 passes, 0.19 ms | 1 pass, 0.035 ms |
| ssm_out staging | 0.13 ms | 0 |
| **mixer total (incl. projection GEMMs)** | **~7.27 ms** | **~3.36 ms** |

e2e 4K: 890 → 756 ms in that phase (two chunks then). Core per call at m = 2548 (standalone):
v1 863 µs → v2 494 → v2 round 2 **419 µs ≈ 60% of its ~0.25 ms memory roofline**.

## Design

- **Chunk C = 16 tokens**, WY form (`gc` = in-chunk cumsum of g; all exponentials are of
  non-positive differences): A, P from Gram rows of k / q; `(I + A)` solved by forward
  substitution in f32; D = U − W Sᵀ; O = (e^gc Q) Sᵀ + P D; S ← e^gc15 S + Dᵀ (e^(gc15−gc) K).
- **Numerics**: everything outside the state products is f32 on XVE (conv, SiLU, norms, gates,
  A, P, the triangular solve, decay, update). The **state products run on XMX as 3 bf16 DPAS
  each** (x = hi + lo, hi = RNE_bf16(x), lo = RNE_bf16(x − hi); hi·hi + hi·lo + lo·hi, f32
  accumulate) ≈ 2^-16 relative per product. A single bf16 product would be ~2e-3 relative; the
  split keeps the result at f32 level.
- **State stays f32** (v1 in SLM; v2 rows in GRF) for the whole call; no bf16 state anywhere
  (see SKILL.md "per-token bf16 state truncation").
- **Raw projections read in place** (qkv `[T][8192]` pre-conv, alpha / beta `[T][32]`,
  z `[T][4096]`): no transposes, one layout end to end.
- Output: f32 and / or the RNE bf16 copy the next GEMM needs (bit-identical to its staging).
- Fixed reduction orders, no atomics → deterministic run to run.

### v1 (32 threads per WG, one WG per v-head, 128 GRF, 128 KB SLM → 1 WG per Xe core)

Thread pairs: one "main" (8 state rows, the XMX consumer) + one "helper" (conv of the next chunk,
epilogue of the previous, B-operand pieces); 3 barriers per chunk.

### v2 (default): chunk-level software pipeline, 64 threads per WG

- 16 consumers hold state rows 8p..8p+7 in GRF for the whole call and do the 5 bf16×3 products of
  chunk c.
- 48 helpers (3 × 16, by channel type v / k / q), in one iteration: stage 2 of chunk c+1
  (T = (I + A)⁻¹ by forward substitution on the identity, Pᵀ), conv + SiLU of chunk c+2, stage 1
  of chunk c+2 (Gram rows, operand pieces), and the epilogue (RMSNorm · sigmoid(z)) of chunk c−1.
- One WG barrier + one helper named barrier per chunk; pieces / O double-buffered in SLM (~120 KB).
- Versus v1, the W / U substitution becomes T (same quantity) and the per-row hi / lo
  accumulators become one per product; accuracy unchanged.

## Accuracy test that worked

Compare against the old GPU chain on **real weights** of two GDN layers with inputs from the real
projections; keep state across six calls m = 37, 500, 2048, 16, 5, 100 (first from pos 0, the
rest continue from a non-zero state, most m not multiples of 16). Results: state rel error
≤ 7.5e-6, output ≤ 7.6e-6 (thresholds 5e-5 rel; a single-bf16 scheme would fail them); conv
history bit-exact; bf16 output = rounded f32 exactly; repeat call bit-identical; invalid args
rejected. f64 reference: ~4e-6 (fused) vs 2.5e-7 (sequential f32 chain).

## Left

- The mixer's remaining time is the three projection GEMMs (qkv, z, ssm_out), at peak for their
  shapes (`quantized-gemm-gemv-patterns/references/q8_0-prefill-gemm-b70.md`).
- The core at ~60%: not analysed further (below the run's threshold).
