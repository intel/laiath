# Kernel ULT Coverage — Complete Inventory

Branch: `sdp-kernel-ult-coverage` | Generated: 2026-07-10

---

## SDP / Attention — Prefill

| Test File | Kernel Symbol | Paged? | Block Table | Shapes | Gate |
|---|---|---|---|---|---|
| `esimd_attention_dpas_prefill_ult.rs` (NEW) | `laiath_gqa_attention_prefill_dpas` | No | N/A | q=512/1024/3001/4096 fresh + continuation × 4K/32K/8K + unaligned 1050 | cossim≥0.9999 |
| | `laiath_gqa_attention_prefill_dpas_bf16_paged` | Yes | **Scrambled** | same | cossim≥0.9999 |
| `sdp_hd256_bf16io_smallq_ult.rs` (EXTENDED) | `laiath_esimd_sdp_hd256_bf16io_causal_lgrf` | No | N/A | q=1..4,512,64,72 × kv=1600; seq_q=1..4 | cos |
| | `laiath_esimd_sdp_hd256_bf16io_causal_paged` | Yes | **Scrambled** | kv_len sweep 1K..100K @ q=32; seq_q 1..4 | cos |
| `gpu_attention_test.rs` (EXISTING) | `laiath_gqa_attention` | No | N/A | seq=8/16, hd=64/256 | max_err<1e-3 |
| `gpu_attention_noncausal_test.rs` (EXISTING) | `laiath_gqa_attention_noncausal` | No | N/A | PyTorch fixtures, Qwen3-8B shapes | rel<1.5e-2 |
| `gpu_swa_clip_parity.rs` (EXISTING) | `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` (decode SWA clip; the prefill band-SWA half was removed with its kernel) | Yes | Scribble (honest/trash) | decode, window=1024 | Bit-identical |

## SDP / Attention — Decode Cascade

| Test File | Kernel Symbol | Paged? | Block Table | Shapes | Gate |
|---|---|---|---|---|---|
| `cascade_shared_tail_phase1_ult.rs` (NEW) | `laiath_esimd_cascade_shared_prefix_sdp_lgrf` | Yes | **Scrambled** | n=1..8, seq_q=1..4, shared=64..99840, tail=26..4096, cs=128..2048 | cossim≥0.9999 |
| | `laiath_esimd_cascade_tail_phase1_nsess_lgrf` | Yes | **Scrambled** | n-batched + N=1 unify, same ranges | cossim≥0.9999 |
| | `laiath_esimd_cascade_phase2_merge_lgrf` | N/A | N/A | KV-free merge | cossim≥0.9999 |
| | Oracle: `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` | Yes | **Scrambled** | full-range per session | cossim≥0.9999 |

| `gqa6_cascade_batch_parity_test.rs` (EXTENDED, DFlash2 MxN) | `laiath_esimd_cascade_tail_phase1_nsess_lgrf` | Yes | **Scrambled** | **seq_q=5..8** × n=1,4, attend_len≈2K divergent, tail_cs=128 | **bit-exact** vs N×(n=1) |
| | `laiath_esimd_cascade_tail_phase1_nsess_lgrf` + `..._phase2_merge_lgrf` | Yes | **Scrambled** | **seq_q=8**, per-ROW vs QLEN=1 decode at pos_start=history+qi (32 rows) | cossim≥0.9999, abs≤1.2e-5 |
| | `laiath_esimd_cascade_shared_prefix_sdp_lgrf` | Yes | **Scrambled** | **seq_q=8**, n=4, shared=3072/cs=1536 + divergent tails, vs full-range-as-tail | cossim≥0.9999, abs≤1.2e-5 |

## SDP / Attention — DFlash2 N-session non-causal draft

| Test File | Kernel Symbol | Paged? | Block Table | Shapes | Gate |
|---|---|---|---|---|---|
| `dflash2_gqa_noncausal_nsess_parity_test.rs` (NEW) | `laiath_esimd_gqa_noncausal_nsess_lgrf` | No (contiguous GQA-expanded `k_exp`/`v_exp`) | N/A | seq_q ∈ {1,4,8} × N ∈ {1,2,4}, kv_len ∈ {5,16,137,1024} divergent per session | **bit-exact** vs N×(n=1) |
| | | | | seq_q=8, kv_len ∈ {5,16,137,1024,1025} | vs f64 CPU ref: rel≤5e-3, cossim≥0.9999 |
| | | | | seq_q=8, kv_len ∈ {2055,2048,771} (prod window ceiling) | vs oneDNN `laiath_gqa_attention_noncausal`: rel≤5e-3, cossim≥0.9999 |

**Cascade coverage details:**
- n_sessions: 1..8 full sweep
- seq_q: 1..4 full sweep for the (16,2) G8 shape; **1..8** for the (24,4) G6
  shape (DFlash2 MxN widening — G8 deliberately left at ≤4, so G8 with
  seq_q 5..8 returns rc=1 "not dispatched")
- shared_cs: {128,256,512,1024,1536,2048} exhaustive
- tail_cs: {128,256,512,1024} single / {128..2048} nsess exhaustive
- kv_len: 7 buckets {1K,4K,8K,16K,32K,64K,100K}, nsess + single-tail
- Tail-dominant: shared=64+tail=4096, shared=0+tail=8192 (pure tail)
- Unaligned: shared=1024+tail=26=1050 (last page partial)

## SDP / Attention — Decode Chunked (int4)

| Test File | Kernel Symbol | Paged? | Block Table | Shapes | Gate |
|---|---|---|---|---|---|
| `esimd_attention_int4_chunked_ult.rs` (NEW) | `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged` | Yes | **Scrambled** | seq_q=1, kv_len 1K..100K, cs explicit + auto-default | cossim≥0.9999 |
| | `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2` | N/A | N/A | KV-free reduce | cossim≥0.9999 |
| | `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged` | Yes | **Scrambled** | seq_q=1 wrapper, same sweeps | cossim≥0.9999 |
| | `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged` | Yes | **Scrambled** | seq_q=2..4, kv_len 1K..100K, auto-default straddle (512 boundary) | cossim≥0.9999 |
| | Oracle: `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` | Yes | **Scrambled** | full-range per session | cossim≥0.9999 |

**Chunked coverage details:**
- phase1+phase2 split: 10 tests, seq_q=1, 7 kv_len buckets
- Wrapper (single-call): auto-default cs (≤512→64, >512→128)
- Multiq: seq_q=2..4 × 7 kv_len + threshold straddle
- Boundary: seq_k=seq_q (minimum, no history), seq_k=1

## SDP / Attention — Decode TQ (TurboQuant)

| Test File | Kernel Symbol | Paged? | Block Table | Shapes | Gate |
|---|---|---|---|---|---|
| `gpu_turboquant_paged_sdp_ult.rs` (EXISTING) | `laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf` | Yes | Identity | seq_k=1K/8K/32K, seq_q=1..4, full CS sweep | cossim≥0.9999 |
| | `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` | Yes | Identity | TQ vs bf16 baseline | cossim≥0.9999 |
| `gpu_turboquant_radix_mtp_integration.rs` (EXISTING) | TQ compress/decompress + same SDP kernels | Yes | Reversed/Shared | Radix cache hit simulation | cossim≥0.9999 |

## GGEMV / GEMV — Quantized (Category 3)

| Test File | Kernel Symbol | Quant | Output | Sweep | Gate |
|---|---|---|---|---|---|
| `lm_head_q6k_harness.rs` (EXTENDED) | `laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf` | Q6_K | f32 DPAS | m=1..32, ncols=2048, K_BLK=256 | argmax-preservation |
| `q8_0_dpas_ggemv_m_ult.rs` (NEW) | `laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf` | Q8_0 | f32 DPAS | m=1..32, K_BLK∈{256,128,32} | Bit-identical vs m=1 |
| | `laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf` | Q8_0 | bf16 DPAS | same | Bit-identical vs m=1 |
| `q4k_q5k_dpas_m_ult.rs` (NEW) | `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf` | Q4_K | f32 DPAS | m=1..32 (nrows 64/1024, ncols 512/2048); prod 17408×5120 @ m=8/16/24/32 | Bit-identical vs m=1; rel_l2<5e-3 vs SOA-split |
| | `laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf` | Q5_K | f32 DPAS | same + prod 5120×6144 @ m=8/16/24/32 | Bit-identical vs m=1; rel_l2<5e-3 vs SOA-split |
| | `laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf` (relaxed ncols) | Q6_K | f32 DPAS | ncols=5120 (>old 4096 bound); lm_head 248320×5120 @ m=8/16/32 | Bit-identical vs m=1; rel_l2<5e-3, 0 argmax flips |
| `q5k_ggemv_dpas_and_scalar_ult.rs` (NEW) | `laiath_esimd_dequant_matvec_q5_k_soa_bf16in` | Q5_K | f32 scalar | ncols∈{4096,1024,512,256} | rel_rms<1e-3, max_rel<5e-3 |
| | `laiath_esimd_dequant_matvec_q5_k_soa_bf16io` | Q5_K | bf16 scalar | same | bit-diff<0.5%, max_abs<1e-2 |
| | `laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf` | Q5_K | bf16 DPAS | MoE chunked, 6 chunks, 4 experts | cossim>0.999 + argmax |
| `q4_0_ggemv_m_ult.rs` (NEW) | `laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m` | Q4_0 | f32 | m=1..15, ncols=2048/768 (K_SPLIT=2/1) | max_abs<5e-7 |
| | `laiath_esimd_dequant_matvec_q4_0_soa_bf16_m` | Q4_0 | bf16 | same | abs<5e-7 OR bf16 ULP≤1 |

## Shared Expert — MoE (Category 5)

| Test File | Kernel Symbol | Quant | Sweep | Gate |
|---|---|---|---|---|
| `shexp_fused_harness.rs` (EXTENDED) | `laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in` | Q8_0 gate+up | per-row CPU ref | rel_rms<1e-2, max_rel<1e-2 |
| | `laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in` | Q6_K gate+up | per-row CPU ref | rel_rms<1e-2, max_rel<5e-2 |
| | `laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16` | Q8_0 down | per-row CPU ref | bit-identical |
| | `laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16` | Q6_K down | per-row CPU ref | bit-identical |
| | `_m` variants of all 4 | same | m=1..4 | same gates |

## MoE Expert GEMM (Category 4)

| Test File | Kernel Symbol | Shapes | Tokens | Gate |
|---|---|---|---|---|
| `onednn_moe_expert_hybrid_fixture_ult.rs` (NEW) | `laiath_onednn_moe_expert_q4_0_bf16io` | N=704,K=2816 | 32,73,128,512 | rel_rms<0.01, max_abs<2.0 |
| | `laiath_onednn_moe_expert_q4_k_bf16io` | N=704,K=2816 | same | same |
| | `laiath_onednn_moe_expert_q5_k_bf16io` | N=704,K=2816 | same | same |
| | `laiath_onednn_moe_expert_q6_k_bf16io` | N=704,K=2816 | same | same |
| | `laiath_onednn_moe_expert_q8_0_bf16io` | N=704,K=2816 | same | same |
| | `laiath_onednn_moe_expert_q5_1_bf16io` | N=2816,K=704 (down) | same | same |
| | `laiath_onednn_moe_expert_bf16_predequanted` | gate+up + down shapes | same | same |

**MoE coverage details:**
- 5 quant formats + predequanted bf16 path
- Token counts straddle dispatch threshold: {32,73} vs {128,512} (boundary at 65)
- Gate/Up shape (704×2816) + Down shape (2816×704), Gemma4
- Q4_0: shuffle_q40-aware reference (lo-lo-hi-hi → lo-hi nibble conversion)

## RoPE / Norm / Elementwise (Categories 6, 7)

| Test File | Kernel Symbol | Details | Gate |
|---|---|---|---|
| `rope_neox_variants_ult.rs` (NEW) | `laiath_rope_neox_proportional` | Gemma4 per-head-proportional, 4 shapes | max_err<1e-5 |
| | `laiath_rms_norm_rope_neox_per_head_mrope` | fused f32, HD=256/n_rot=64, 3 shapes, same position on all 3 axes | max_err<1e-4 |
| | `laiath_rms_norm_rope_neox_per_head_mrope_bf16` | fused bf16, same shape | bit-diff<0.5%, max_abs<1e-2 |
| `gpu_elementwise_test.rs` (EXTENDED) | `laiath_esimd_rms_norm_bf16_out` | f32→bf16 RMSNorm, nrows=4,ncols=2048 | bit-diff<0.5% |
| | `laiath_rms_norm`, `_silu`, `_add`, `_swiglu`, `_softmax`, `_rope_neox` | 6 existing elementwise kernels | max_err<1e-4..1e-6 |
| `esimd_elementwise_misc_ult.rs` (NEW) | `laiath_esimd_geglu` | gate×gelu_tanh(up), n=407 (EPT tail) | max_err<1e-4 |
| | `laiath_esimd_logit_softcap` | in-place, saturation clamp, n=287 | max_err<1e-3 |
| | `laiath_softmax_then_topk_renorm_batched` | Gemma4 fast path N=128,K=8, M=3 | weight<1e-5, index set+order |
| `pytorch_reference_test.rs` (`test_mrope_vs_pytorch_q_and_k`) | `laiath_rope_neox_mrope` | Qwen3.5/3.6-VL M-RoPE, real transformers 5.5.4 `apply_rotary_pos_emb` oracle (`image_grid_thw=(1,8,12)`, seq=31, T/H/W genuinely diverge), Q+K | max_abs<0.1 (bf16-quant convention, line 394) — **verified 2026-07-22 on Arc B390: max_abs 5.5e-7 (Q) / 4.8e-7 (K), 2x identical PASS** |

## ViT (Qwen3.5/3.6-VL vision tower) — Category 8

7 elementwise ViT kernels (`crates/laiath-kernels/src/elementwise.rs`) covered
by real-transformers-5.5.4 PyTorch-oracle fixture tests as of 2026-07-22.
Fixtures generated by `scripts/export_vit_reference.py` (fixed seed=1234,
`reference_data_vit/`). Design + review: `kernel-design-impl`,
`vit-bf16-gate-oracle-design.md` (removed). **Verified on Arc B390, 2x
byte-identical (R2R≥2x satisfied); reviewed race/OOB-clean by
`kernel-design-impl`.**

| Test File | Kernel Symbol | Details | Gate |
|---|---|---|---|
| `pytorch_reference_test.rs::test_vit_layer_norm_vs_pytorch` (NEW) | `laiath_vit_layer_norm` | true LayerNorm, ViT hidden=1152, real `nn.LayerNorm(eps=1e-6)` oracle, nrows=32 | max_abs<1e-4 (measured 1.43e-6) |
| `pytorch_reference_test.rs::test_vit_gelu_erf_vs_pytorch` (NEW) | `laiath_gelu_erf` | f32 erf-GELU, merger fc1 width 4608, `F.gelu(approximate='none')` oracle, rows=17 (tail) | max_abs<1e-4 (measured 4.77e-7) |
| `pytorch_reference_test.rs::test_vit_pos_embed_gather_add_vs_pytorch` (NEW) | `laiath_vit_pos_embed_gather_add` | 48x48 bilinear pos-embed gather+add, real `fast_pos_embed_interpolate` tap extraction, P=96, width=1152, num_pos=2304 | max_abs<1e-4 (measured 7.15e-7) |
| `pytorch_reference_test.rs::test_vit_add_row_bias_vs_pytorch` (NEW) | `laiath_add_row_bias` | f32 broadcast row-bias add, numpy oracle, M=17 (tail)/N=1152 | max_abs<1e-6 (measured 0.0) |
| `pytorch_reference_test.rs::test_vit_add_row_bias_bf16in_vs_pytorch` (NEW) | `laiath_add_row_bias_bf16in` | bf16-input broadcast row-bias add, bf16-widen(`bits<<16`)+numpy oracle, M=17 (tail)/N=1152 | max_abs<1e-6 (measured 0.0) |
| `gpu_elementwise_test.rs::test_gpu_gelu_tanh_bias_bf16` (EXISTING) | `laiath_gelu_tanh_bias_bf16` | CPU-f64-reference of the transformers `gelu_pytorch_tanh` formula (not a PyTorch run), m=7/n=129 | bf16 rel-tol, ULP-aware |
| `pytorch_reference_test.rs::test_vit_rope_2d_cast_htd_vs_pytorch_q_and_k` | `laiath_vit_rope_2d_cast_htd` | 2D vision RoPE + bf16 cast to head-major layout (the production Q/K entry of `vit_forward.rs`), real `apply_rotary_pos_emb_vision`+`rot_pos_emb` oracle, grid (1,8,12)→P=96, head_dim=72, Q+K; bf16 readback widened to f32 | abs err ≤ 1e-4 + \|ref\|/256 (one bf16 rounding) |
| `pytorch_reference_test.rs::test_vit_rope_2d_cast_htd_vs_cpu_rotate_half` | `laiath_vit_rope_2d_cast_htd` | data-free: CPU transcription of `apply_rotary_pos_emb_vision` (rotate_half), P=96, 16 heads, head_dim=72, padded head stride (padding must stay untouched) | abs err ≤ \|ref\|/256 + 1e-6 |

**Remaining ViT gap:** none for the elementwise kernels. The f32
`laiath_vit_rope_2d` and `laiath_gelu_tanh` entries were removed (no
caller); the production 2D RoPE entry `laiath_vit_rope_2d_cast_htd` is covered
by the two rows above (the PyTorch-oracle row needs `reference_data_vit/`,
the CPU-oracle row runs without it). `laiath_vit_flash_attn_noncausal` is
covered by the `run_vit_flash_attn_noncausal_case` tests in
`pytorch_reference_test.rs`.



| File | Change | Purpose |
|---|---|---|
| `laiath-model/src/reference/attention.rs` | Added `q_start_pos` parameter | CPU GQA reference for seq_q<seq_k causal offset |
| `laiath-kernels/sycl/esimd_attention.cpp` | Added `laiath_esimd_ref_causal_softmax` | GPU reference kernel for DPAS prefill ULT |
| `laiath-kernels/src/attention.rs` | Added FFI binding | Safe wrapper for new softmax kernel |
| `fixtures/prefill_dpas_hd256_fixture.rs` | NEW seed-only fixture | SEED + shape constants for DPAS prefill |
| `fixtures/onednn_moe_expert_fixture.rs` | NEW seed-only fixture | SEED + shapes + builders + CPU refs for MoE |

---

## Block Table Summary

| Test File | Paged Kernels | Scrambled? |
|---|---|---|
| `esimd_attention_dpas_prefill_ult.rs` | 1 | ✅ Fisher-Yates |
| `cascade_shared_tail_phase1_ult.rs` | 4 | ✅ Fisher-Yates |
| `esimd_attention_int4_chunked_ult.rs` | 4 | ✅ Fisher-Yates |
| `sdp_hd256_bf16io_smallq_ult.rs` | 1 | ✅ Fisher-Yates |
| `gpu_turboquant_paged_sdp_ult.rs` | 2 | ❌ Identity |
| `gpu_turboquant_radix_mtp_integration.rs` | 2 | ⚠️ Reversed/Shared (radix reuse) |
| `gpu_swa_clip_parity.rs` | 1 | ⚠️ Scribble (SWA-specific) |

**New/Extended tests: all scrambled.** Existing tests: identity or special-purpose.

---

## Distinct FFI Symbols Covered

**Total distinct SDP/attention FFI symbols: 15**

Prefill: `laiath_gqa_attention`, `_noncausal`, `_prefill_dpas`, `_prefill_dpas_bf16_paged`, `_sdp_hd256_bf16io_causal_lgrf`, `_sdp_hd256_bf16io_causal_paged`

Decode: `_cascade_shared_prefix_sdp_lgrf`, `_cascade_tail_phase1_nsess_lgrf`, `_cascade_phase2_merge_lgrf`, `_chunked_phase1_paged`, `_chunked_phase2`, `_chunked_paged`, `_multiq_chunked_paged`, `_multiq_v2_lgrf_paged`, `_turboquant_paged_v2_lgrf`

**Total GGEMV/GEMV + MoE + Elementwise symbols: ~45+**
