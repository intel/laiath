// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for dequant-matvec SYCL kernels.
//
// These wrap the C functions exported from sycl/dequant_matvec.cpp.
// The SYCL DLL uses the global queue from gpu_runtime.cpp (no queue parameter).
//
// Usage:
//   1. GpuDevice::init() to initialize the SYCL queue
//   2. Allocate DeviceBuffers for weight/input/output
//   3. Call dispatch_dequant_matvec()
//   4. GpuDevice dropped → shutdown

// ---------------------------------------------------------------------------
// FFI declarations (no queue parameter — uses global queue)
// ---------------------------------------------------------------------------
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q4_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q4_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// SOA f32-in variants mirroring the AOS scalar kernels bit-for-bit.
        pub fn laiath_dequant_matvec_q4_k_soa_aosparity(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer Q4_K lm_head: m = 1 SoA matvec, 202048 x 6656 only (q4kk K split 2, fixed order).
        pub fn laiath_muse_glimmer_q4k_lm_head_m1_soa(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS decode attn q + attn output gate: two 4096 x 6656 weights, one input, one launch.
        pub fn laiath_muse_glimmer_iq3xxs_decode_m1_pair(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS decode attn output: m = 1, 6656 x 4096 only (fixed-order partials).
        pub fn laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS decode FFN gate + FFN up: two 19968 x 6656 weights, one input, one launch.
        pub fn laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify attn q + attn output gate: m = 1..16 rows, two 4096 x 6656 weights, one launch.
        pub fn laiath_muse_glimmer_verify_iq3xxs_qgate_pair(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify attn output: m = 1..16 rows, 6656 x 4096 only.
        pub fn laiath_muse_glimmer_verify_iq3xxs_attn_out(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify FFN gate + FFN up: m = 1..16 rows, two 19968 x 6656 weights, one launch.
        pub fn laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// `laiath_muse_glimmer_verify_iq3xxs_qgate_pair` on the LGRF lib (x-stationary tiles, grf_size<256>); same results.
        pub fn laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// `laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up` on the LGRF lib (x-stationary tiles, grf_size<256>); same results.
        pub fn laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// `laiath_muse_glimmer_verify_iq3xxs_attn_out` on the LGRF lib (x-stationary tiles, grf_size<256>); same results.
        pub fn laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// `laiath_muse_glimmer_verify_iq3xxs_ffn_down` on the LGRF lib (x-stationary tiles, grf_size<256>); same results.
        pub fn laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify attn q + attn output gate on DPAS (LGRF lib): own numerics class, rows invariant in m.
        pub fn laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify FFN gate + FFN up on DPAS (LGRF lib): own numerics class, rows invariant in m.
        pub fn laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify attn output on DPAS (LGRF lib): own numerics class, rows invariant in m.
        pub fn laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify FFN down on DPAS (LGRF lib): three K slices into the caller's scratch, then one combine.
        pub fn laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(weight: *const u8, input: *const f32, output: *mut f32, scratch: *mut f32, scratch_floats: i32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer IQ3_XXS verify FFN down: m = 1..16 rows, 6656 x 19968 only.
        pub fn laiath_muse_glimmer_verify_iq3xxs_ffn_down(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer Q4_K lm_head verify: m = 1..16 rows, 202048 x 6656 SoA planes only.
        pub fn laiath_muse_glimmer_verify_q4k_lm_head(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Segmented m=1 Q4_K SoA GEMV: up to 4 tensors sharing one f32 input, one launch.
        pub fn laiath_dequant_matvec_q4_k_soa_m1_seg(segs: *const super::LaiathQ4kSeg, n_segs: i32, input: *const f32, ncols: i32) -> i32;
        /// WP-R6-QKV: Q (q4kk K-split body) + K(+V) (row body) in one launch, bit-equal to the separate m=1 calls.
        pub fn laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(segs: *const super::LaiathQ4kSeg, n_segs: i32, input: *const f32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q5_k_soa_aosparity(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD SOA clone of `laiath_esimd_dequant_matvec_q6_k` — same ISA
        /// + same reduction tree, bit-identical output. Used by prefill to
        /// drop the Q6_K non-MoE AOS arena.
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_aosparity(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// The entry above plus a caller-role `flags` word (`super::Q6kM1Role::flags`).
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, flags: i32) -> i32;
        /// WP-PF4K m-grid Q4_K / Q6_K SoA f32-in GEMVs (input [m, ncols], output [m, nrows]).
        pub fn laiath_dequant_matvec_q4_k_soa_aosparity_m(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// TEST ONLY: device ns of the last command on the main queue (-1 if none).
        pub fn laiath_test_last_kernel_device_ns() -> i64;
        /// ESIMD f32-in/f32-out Q4_K SOA matvec (issue #1015). Clone of the
        /// bf16-in ESIMD Q4_K kernel (`laiath_esimd_dequant_matvec_q4_k_soa_bf16in`)
        /// with the input load retyped bf16->f32; output is always f32. Used by
        /// the `laiath_moe_fused_int4` Q4_K shexp (`shexp_dtype==12`) f32
        /// fallback gate/up/down GEMVs, replacing the scalar
        /// `laiath_dequant_matvec_q4_k_soa_aosparity`. NOT bit-identical to the
        /// scalar golden (fp re-association); see the differential test
        /// `gpu_q4k_shexp_esimd_vs_scalar_diff.rs` for the tolerance contract.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_aosparity(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD SOA clone of `laiath_esimd_dequant_matvec_q8_0` (the AOS
        /// ESIMD kernel with scalar `sum` accumulator). Bit-identical to
        /// the AOS ESIMD path. Distinct from `laiath_esimd_dequant_matvec_q8_0_soa`
        /// which has a different reduction tree (8 rotating partials).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Decode m=1 Q8_0 SOA matvec, K-split + rows-per-thread (same layout as
        /// the aosparity entry; reordered fixed-order reduction, deterministic).
        pub fn laiath_q8_0_matvec_decode_m1_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// m-row case of `laiath_q8_0_matvec_decode_m1_soa`: f32 input [m, ncols], f32 output [m, nrows],
        /// m in 1..=16; output row j bit-identical to the m1 call on input row j.
        pub fn laiath_q8_0_matvec_decode_m_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Muse-Glimmer decode K/V projection: m = 1 Q8_0 SOA matvec, ncols 6656 only (K split 8, fixed order).
        pub fn laiath_muse_glimmer_q8_0_kv_decode_m1_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Muse-Glimmer verify K/V projection: m-row Q8_0 SOA matvec, ncols 6656, m in 1..=16; output row j is
        /// bit-identical to `laiath_muse_glimmer_q8_0_kv_decode_m1_soa` on input row j.
        pub fn laiath_muse_glimmer_verify_q8_0_kv_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Batched (multi-M) AOS-parity Q8_0 ESIMD matvec. f32 input [m, ncols],
        /// f32 output [m, nrows]. Bit-identical to calling
        /// `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` m times. Reads
        /// each weight block once and fans it out across all m tokens (collapses
        /// weight traffic from m× to 1×). Supports m in 1..=64.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ULT-only TM sweep of the batched AOS-parity Q8_0 kernel (tm ∈ {1,2,4,8,16}).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32, tm: i32) -> i32;
        /// VECTOR-ACCUMULATE variant of the M=1 AOS-parity Q8_0 kernel (round-2
        /// LAIATH_AOSPARITY_VECACC). Per-block per-lane FMA into a running
        /// simd<float,32>, ONE final reduce. Different (but device-fixed) bit
        /// pattern; shorter per-block critical path.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Batched (multi-M) vector-accumulate AOS-parity Q8_0 ESIMD matvec.
        /// Bit-identical to calling the vecacc M=1 kernel m times.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ULT-only TM sweep of the batched vecacc AOS-parity Q8_0 kernel (tm ∈ {1,2,4,8,16}).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32, tm: i32) -> i32;
        /// ULT-only PRE-HOIST snapshot of the batched vecacc kernel (round-3 gate):
        /// verbatim pre-software-pipelining body, used to prove the hoisted
        /// production kernel is bit-identical and to time the speedup. Not on the
        /// engine path.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32, tm: i32) -> i32;
        /// ESIMD Q5_K dense matvec (fast path, avoids async-lifetime page fault).
        pub fn laiath_esimd_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Q6_K batched matvec for MoE down-proj (Qwen3.6).
        pub fn laiath_dequant_matvec_q6_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input_base: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// ESIMD Q6_K dequant-matvec (higher bandwidth, block_load + SIMD dequant).
        pub fn laiath_esimd_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q8_0 dequant-matvec (block_load + SIMD dequant).
        pub fn laiath_esimd_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q8_0 SOA dequant-matvec (aligned block_load, SOA layout).
        /// scales: fp16[], contiguous [nrows * blocks_per_row] scales.
        /// values: int8[], contiguous [nrows * blocks_per_row * 32] quantized values.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 1,
        /// task 04-28-q4km-fast-decode-mtp). Used on Q4_K_M FA attn_k/v decode path.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in(scales: *const u8, values: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// T6-α: fused Q8_0 K+V matvec. One launch handles both K and V
        /// projections with shared bf16 input. Weights stay separated
        /// (distinct scale/value pointers); outputs are distinct buffers.
        /// Math-identical to calling `_bf16in` twice.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
            k_scales: *const u8, k_values: *const u8,
            v_scales: *const u8, v_values: *const u8,
            input: *const u16,
            k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32,
        ) -> i32;
        /// Fused K/V (K=Q4_K, V=Q4_K), seq=1, bf16 in → f32 out each. One launch.
        pub fn laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
            k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
            v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
            input: *const u16, k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32,
        ) -> i32;
        /// Fused K/V (K=Q4_K, V=Q6_K), seq=1, bf16 in → f32 out each. One launch.
        pub fn laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
            k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
            v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
            input: *const u16, k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32,
        ) -> i32;
        /// FIX11 decode-order m-row fused K/V forms: one launch, row r bit-equal
        /// to the 1-row `_kv` kernel of the pair on row r. Any m >= 1 (FIX16-K).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
            k_scales: *const u8, k_values: *const u8,
            v_scales: *const u8, v_values: *const u8,
            input: *const u16,
            k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
            k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
            v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
            input: *const u16, k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
            k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
            v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
            input: *const u16, k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// R2R decode-order m-row Q8_0 GEMV: one launch, row r bit-equal to the
        /// 1-row `_soa_bf16in` (f32 out) / `_soa_bf16io` (bf16 out) kernel on
        /// row r. m in [1,128].
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
            scales: *const u8, values: *const u8,
            input: *const u16, output: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
            scales: *const u8, values: *const u8,
            input: *const u16, output: *mut u16,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// K-M20: `..._bf16io_decode_order_m` plus `out_f32` = its bf16 output widened, one launch.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
            scales: *const u8, values: *const u8,
            input: *const u16, output: *mut u16, out_f32: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// Fused K/V (K=Q8_0, V=Q8_0) multi-M matvec. Shared bf16 input
        /// [m, ncols] -> f32 output [m, nrows] each. m in [2,15].
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
            k_scales: *const u8, k_values: *const u8,
            v_scales: *const u8, v_values: *const u8,
            input: *const u16,
            k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// Fused K/V (K=Q4_K, V=Q4_K) multi-M matvec. Shared bf16 input
        /// [m, ncols] -> f32 output [m, nrows] each. m in [2,15].
        pub fn laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
            k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
            v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
            input: *const u16, k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// Fused K/V (K=Q4_K, V=Q6_K) multi-M matvec. Shared bf16 input
        /// [m, ncols] -> f32 output [m, nrows] each. m in [2,15].
        pub fn laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
            k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
            v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
            input: *const u16, k_out: *mut f32, v_out: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
        /// `input` [m, ncols] bf16, `output` [m, nrows] f32. m >= 1, one launch (m > 32: ceil(m / 32) tiles of 32
        /// rows as extra work-groups); rows equal the <= 15-row leaves bit for bit.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(scales: *const u8, values: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Global work-items the entry above submits for the same arguments (-1: refused).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(scales: *const u8, values: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i64;
        /// WP-K3 m-grid Q8_0 SOA AOS-parity matvec (f32 [m, ncols] -> f32 [m, nrows]), one launch at every m >= 1.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Global work-items the entry above submits for the same arguments (-1: refused).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i64;
        /// Register tile (rows per work-item) of the m-grid entry at this nrows.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(nrows: i32) -> i64;
        /// m-row Q8_0 SOA GEMV, f32 [m, ncols] -> f32 [m, nrows], one launch at every m >= 1
        /// (`sycl/q8_0_soa_f32in_m_verify_gemv.cpp`, kernel_optimizer run g4p_r1_q8m_verify_ptl_v1).
        /// Row r's result is bit-equal for every m (fixed K partition from ncols only, no atomics);
        /// a different reduction order than the aosparity entries (tolerance-checked against them).
        /// nrows even, ncols a multiple of 32; -4 = refused shape.
        pub fn laiath_q8_0_soa_f32in_m_verify_gemv(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 2).
        /// SOA inputs from `split_q6k_to_soa`: ql:u8[128 B/blk], qh:u8[64 B/blk],
        /// scales:i8[16 B/blk] (SIGNED), d:fp16[2 B/blk].
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_bf16in(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
        /// `input` [m, ncols] bf16 row-major → `output` [m, nrows] f32 row-major.
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Sparse (row-gathered) Q6_K SOA GEMV, bf16 input → f32 full-vocab
        /// logits (grammar-constrained decode LM head; ADR-019 /
        /// 019-grammar-guided-sparse-lm-head-kernel). Computes
        /// logits ONLY for the `n_rows` vocab rows named by `row_idx`
        /// (device u32[n_rows], unsorted/non-contiguous allowed, unique,
        /// values < vocab_size), scatters them to their vocab positions in
        /// `output`, and leaves every other position at -INFINITY. `output`
        /// must be a `vocab_size`-length device buffer; fully rewritten every
        /// call. Return codes: 0 ok; -1 sycl exception; -2 std exception;
        /// -3 unknown foreign exception; -4 `n_rows < 1 || n_rows > vocab_size`;
        /// -5 unsupported `ncols`.
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, row_idx: *const u32, input: *const u16, output: *mut f32, vocab_size: i32, n_rows: i32, ncols: i32) -> i32;
        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 4).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qs:u8[128 B/blk].
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// kernel_optimizer run qwen38-verify-q4k-gateup-l1-002 candidate
        /// (verify_node3, speedup_over_baseline=1.344x @ nrows=17408 ncols=5120
        /// m=3): same op/shape as `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`
        /// with the M-invariant dequant hoisted out of the mi loop + a
        /// vectorized (batched block_load) Q4_K scale/d/dmin metadata path.
        /// Bit-identical numerics to the baseline per verify_agent. This is
        /// the variant `quant_matvec_bf16in_kq_m` dispatches by default.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// kernel_optimizer run laiath_q4k_gemv_m1_n17408_k5120_b70_v2
        /// (1.454x @ nrows=17408 ncols=5120 m=1 on Arc Pro B70): seq=1 Q4_K
        /// SOA bf16in with the batched/vectorized (block_load) scale/d/dmin
        /// metadata path already used by the multi-M `_m` template.
        /// Bit-identical to `laiath_esimd_dequant_matvec_q4_k_soa_bf16in`.
        /// Dispatched only on `GpuFamily::BmgB70` (see
        /// `quant_matvec_bf16in_kq_m`).
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 3).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qh:u8[32 B/blk], qs:u8[128 B/blk].
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_bf16in(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// Used by the bf16 GDN decode path for K-quant/Q8_0 projections that need
        /// bf16 output (e.g. QKV, gate, ssm_out on the bf16 fast path).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io(scales: *const u8, values: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// SOA inputs from `split_q6k_to_soa`: ql:u8[128 B/blk], qh:u8[64 B/blk],
        /// scales:i8[16 B/blk] (SIGNED), d:fp16[2 B/blk].
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_bf16io(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qs:u8[128 B/blk].
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_bf16io(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qh:u8[32 B/blk], qs:u8[128 B/blk].
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_bf16io(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(scales: *const u8, values: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Fused Q4_K SOA alpha+beta (GDN), bf16 in → f32 out, single launch.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(a_d: *const u8, a_dmin: *const u8, a_scales: *const u8, a_qs: *const u8, b_d: *const u8, b_dmin: *const u8, b_scales: *const u8, b_qs: *const u8, input: *const u16, alpha_out: *mut f32, beta_out: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Fused Q4_K SOA alpha+beta (GDN), bf16 in → bf16 out, single launch.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(a_d: *const u8, a_dmin: *const u8, a_scales: *const u8, a_qs: *const u8, b_d: *const u8, b_dmin: *const u8, b_scales: *const u8, b_qs: *const u8, input: *const u16, alpha_out: *mut u16, beta_out: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Chunked Q4_K GGEMV for MoE prefill — one submit covers all active
        /// experts. chunks[num_chunks*3] = {eid, t0, nt} triples; nt ≤ 15 each.
        pub fn laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(chunks_i32: *const i32, num_chunks: i32, d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m_max_hint: i32) -> i32;
        /// Stride-aware Q4_K chunked GGEMV (Gemma 4 fused gate+up SOA support).
        /// Same chunks contract as `laiath_esimd_ggemv_q4_k_soa_bf16io_chunked` but
        /// caller passes explicit per-expert strides + row-offset so the kernel
        /// can address either half of a fused [2*nrows, ncols] per-expert layout.
        pub fn laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
            chunks_i32: *const i32, num_chunks: i32,
            d: *const u8, dmin: *const u8,
            scales: *const u8, qs: *const u8,
            input: *const u16, output: *mut u16,
            nrows: i32, ncols: i32, m_max_hint: i32,
            exp_stride_d_elems: i64,
            exp_stride_sc_bytes: i64,
            exp_stride_qs_bytes: i64,
            row_off_blocks: i64,
        ) -> i32;
        /// Chunked Q5_K GGEMV for MoE prefill — same as Q4_K plus qh bit-plane.
        pub fn laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(chunks_i32: *const i32, num_chunks: i32, d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m_max_hint: i32) -> i32;
        /// R97o: DPAS-based Q4_K GGEMV (doubleGRF, M_TILE=16, N_TILE=8).
        /// Same chunks contract but uses xmx::dpas<8,8,float,float,bf16,bf16>
        /// for ~4-8× speedup over scalar SOA path. Caller must split nt > 16.
        pub fn laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            d_base: *const u8, dmin_base: *const u8,
            sc_base: *const u8, qs_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
        ) -> i32;
        /// R98 Round 5: WEIGHT-STATIONARY (M-blocking) in-register-dequant DPAS
        /// GEMM for Q4_K MoE prefill. Same chunks contract + per-expert SOA
        /// layout as the removed Round-4 kernel, but dispatches over (chunk,
        /// n_tile) ONLY: each work item dequants its N_TILE weight panel ONCE
        /// per K super-block and streams ALL M tokens through it. Weight dequant
        /// count = O(N·K), INDEPENDENT of M (the Round-4 kernel was O(M·N·K) and
        /// lost at high M). bf16 I/O, no DRAM scratch. Caller must split nt > 256.
        pub fn laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            d_base: *const u8, dmin_base: *const u8,
            sc_base: *const u8, qs_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
        ) -> i32;
        /// R98 Round 7: STRIDE-AWARE weight-stationary Q4_K DPAS GEMM for the
        /// Gemma4 FUSED gate+up SOA tensor. Same WS/SLM/DPAS frame as
        /// `laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf` but the per-expert
        /// weight base is computed from explicit strides + a row offset so it can
        /// address either half of a fused [E, nrows_full, K/256] per-expert
        /// layout (nrows_full = 2*intermediate). Mirrors the strided GGEMV
        /// (`laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided`):
        ///   exp_stride_d_elems  = nrows_full * blocks_per_row     (fp16 elems)
        ///   exp_stride_sc_bytes = nrows_full * blocks_per_row * 12
        ///   exp_stride_qs_bytes = nrows_full * blocks_per_row * 128
        ///   row_off_blocks      = 0 (gate) or n_total*blocks_per_row (up)
        pub fn laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            d_base: *const u8, dmin_base: *const u8,
            sc_base: *const u8, qs_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
            exp_stride_d_elems: i64,
            exp_stride_sc_bytes: i64,
            exp_stride_qs_bytes: i64,
            row_off_blocks: i64,
        ) -> i32;
        /// WP-PF1K: Q3_K AOS in-register-dequant DPAS grouped GEMM, gate+up with
        /// fused SwiGLU (MiniCPM5 MoE prefill, LGRF). Rows [off[e], off[e+1]) of
        /// the expert-sorted bf16 input [n_rows, k] use expert e; output
        /// [n_rows, n] = silu(x*G^T)*(x*U^T), f32 (out_bf16=0) or bf16 (1).
        /// Needs k%512==0, n%16==0, 4-byte aligned bases/strides. Deterministic.
        pub fn laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            gate_base: *const u8, up_base: *const u8,
            gate_stride: i64, up_stride: i64,
            expert_offset: *const i32, n_experts: i32,
            input_bf16: *const u16, output: *mut u8, out_bf16: i32,
            n_rows: i32, n: i32, k: i32,
        ) -> i32;
        /// WP-PF1K: Q3_K AOS DPAS grouped GEMM, down projection. Same row map;
        /// f32 output [n_rows, n]. Needs k%512==0, n%32==0. Deterministic.
        pub fn laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            w_base: *const u8, stride: i64,
            expert_offset: *const i32, n_experts: i32,
            input_bf16: *const u16, output: *mut f32,
            n_rows: i32, n: i32, k: i32,
        ) -> i32;
        /// R98 Round 6: Q5_1 sibling of the Round-5 weight-stationary DPAS GEMM,
        /// for the Gemma4 MoE DOWN projection (N=hidden, K=intermediate; bpr=K/32).
        /// Same SLM-cooperative WS frame: one WG per (chunk, n_panel) dequants its
        /// N_PANEL Q5_1 32-elem block per K-step into SLM ONCE, then the WG's
        /// sub-groups DPAS their own 16 M-rows. Weight dequant = O(N·K),
        /// INDEPENDENT of M. bf16 I/O, no DRAM scratch. Caller splits nt > 256.
        /// Q5_1 SOA: d/m fp16 [E,N,bpr]; qh u8 [E,N,bpr,4]; qs u8 [E,N,bpr,16].
        pub fn laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            d_base: *const u8, m_base: *const u8,
            qh_base: *const u8, qs_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
        ) -> i32;
        /// R98 Lever A: M-REUSE variant of the Q5_1 weight-stationary DPAS GEMM.
        /// Identical I/O + SOA layout to `..._ws_lgrf`, but each WG covers up to
        /// M_BLOCKS_WS_Q5_1*256 (=1024) rows/chunk via an in-thread m-block loop
        /// that reuses ONE cooperatively-dequanted SLM weight tile — cutting the
        /// per-chunk global weight re-read for experts with nt>256. Caller splits
        /// nt > 1024. Bit-identical numerics to the WS kernel per output row.
        pub fn laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            d_base: *const u8, m_base: *const u8,
            qh_base: *const u8, qs_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
        ) -> i32;
        /// R98: Q8_0 sibling of the weight-stationary DPAS GEMM, for the Gemma4
        /// MoE DOWN projection layer whose down-proj is Q8_0 (N=hidden,
        /// K=intermediate; bpr=K/32). Same SLM-cooperative WS frame as the Q5_1
        /// variant: one WG per (chunk, n_panel) dequants its N_PANEL Q8_0
        /// 32-elem block per K-step into SLM ONCE (w = (float)s8 * fp16-scale),
        /// then the WG's sub-groups DPAS their own 16 M-rows. Weight dequant =
        /// O(N·K), INDEPENDENT of M. bf16 I/O, no DRAM scratch. Caller splits
        /// nt > 256. Q8_0 SOA: scales fp16 [E,N,bpr]; values i8 [E,N,K].
        pub fn laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            scales_base: *const u8, values_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
        ) -> i32;
        /// R97p: DPAS-based Q5_K GGEMV (LGRF). Adds qh bit-plane for 5-bit weights.
        pub fn laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
            chunks_i32: *const i32, num_chunks: i32,
            d_base: *const u8, dmin_base: *const u8,
            sc_base: *const u8, qh_base: *const u8, qs_base: *const u8,
            input_bf16: *const u16, output_bf16: *mut u16,
            n_total: i32, k: i32,
        ) -> i32;
        /// DPAS-fp16 Q8_0 m-batched GEMV (LGRF, doubleGRF). Same I/O as
        /// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` but XMX systolic so
        /// wall time is flat in m; wins the m>=6 verify-path wide-N shapes.
        /// Preconditions: nrows % 8 == 0, m in [1,32], ncols % 32 == 0.
        pub fn laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
            scales_base: *const u8, values_base: *const u8,
            input: *const u16, output: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// DPAS-fp16 Q8_0 m-batched GEMV, bf16 output (LGRF, doubleGRF). Same
        /// compute path as `laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf`; only the
        /// final store differs (bf16 cast + bit_cast, matching
        /// `laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m`'s rounding convention).
        /// Preconditions: nrows % 8 == 0, m in [1,32], ncols % 32 == 0.
        pub fn laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
            scales_base: *const u8, values_base: *const u8,
            input: *const u16, output: *mut u16,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// DPAS-fp16 Q6_K m-batched GEMV (LGRF, doubleGRF). Same I/O as
        /// `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m` but XMX systolic so
        /// wall time is ~flat in m; wins the m>=6 lm_head/vocab projection where
        /// the SOA dequant-ALU falls below roofline under throttle.
        /// Preconditions: nrows % 8 == 0, m in [1,32], ncols % 256 == 0.
        pub fn laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
            ql_base: *const u8, qh_base: *const u8,
            scales_base: *const u8, d_base: *const u8,
            input: *const u16, output: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// DPAS-fp16 Q4_K FLAT m-batched GEMV (LGRF, doubleGRF). Same I/O as
        /// `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`. Distinct from
        /// `laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf` (MoE expert-routed,
        /// bf16 out): this one is the flat dense drop-in that lets
        /// `quant_matvec_bf16in_kq_m` serve m>15 in ONE dispatch instead of a
        /// recursive <=15-row SOA split that re-reads the weight per sub-call.
        /// Preconditions: nrows % 8 == 0, m in [1,32], ncols % 256 == 0.
        pub fn laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
            d_base: *const u8, dmin_base: *const u8,
            scales_base: *const u8, qs_base: *const u8,
            input: *const u16, output: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV (LGRF). Same I/O as
        /// `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf` plus an optional packed input; the five drafter shapes only.
        pub fn laiath_muse_glimmer_draft_q4k_m16_lgrf(
            d_base: *const u8, dmin_base: *const u8,
            scales_base: *const u8, qs_base: *const u8,
            input: *const u16, packed: *const u16, output: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// Packs the bf16 input of `laiath_muse_glimmer_draft_q4k_m16_lgrf` into its fp16 DPAS operand order.
        pub fn laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(
            input: *const u16, packed: *mut u16, ncols: i32, m: i32,
        ) -> i32;
        /// DPAS-fp16 Q5_K FLAT m-batched GEMV (LGRF, doubleGRF). Sibling of
        /// `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf`; same I/O as
        /// `laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m`.
        /// Preconditions: nrows % 8 == 0, m in [1,32], ncols % 256 == 0.
        pub fn laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
            d_base: *const u8, dmin_base: *const u8,
            scales_base: *const u8, qh_base: *const u8, qs_base: *const u8,
            input: *const u16, output: *mut f32,
            nrows: i32, ncols: i32, m: i32,
        ) -> i32;
        /// ESIMD Q4_K SOA fused gate+up+SwiGLU -- two independent SOA sets.
        ///
        /// gate_* arrays are the SOA for the gate projection weight matrix.
        /// up_*   arrays are the SOA for the up projection weight matrix.
        /// Computes: output[i] = silu(gate_dot(i)) * up_dot(i)
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// Scattered variant: per-expert pointer arrays instead of contiguous+indices.
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(gate_d_ptrs: *const *const u8, gate_dmin_ptrs: *const *const u8, gate_scales_ptrs: *const *const u8, gate_qs_ptrs: *const *const u8, up_d_ptrs: *const *const u8, up_dmin_ptrs: *const *const u8, up_scales_ptrs: *const *const u8, up_qs_ptrs: *const *const u8, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// Multi-M (batched-token) scattered variant for MTP verify.
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(gate_d_ptrs: *const *const u8, gate_dmin_ptrs: *const *const u8, gate_scales_ptrs: *const *const u8, gate_qs_ptrs: *const *const u8, up_d_ptrs: *const *const u8, up_dmin_ptrs: *const *const u8, up_scales_ptrs: *const *const u8, up_qs_ptrs: *const *const u8, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        /// Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
        /// Extra thread at index `rows` computes scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
        pub fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(gate_scales: *const u8, gate_values: *const u8, up_scales: *const u8, up_values: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32) -> i32;
        /// Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
        /// Extra thread at index `rows` computes scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
        pub fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(gate_ql: *const u8, gate_qh: *const u8, gate_scales: *const u8, gate_d: *const u8, up_ql: *const u8, up_qh: *const u8, up_scales: *const u8, up_d: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32) -> i32;
        /// Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
        /// Extra thread at index `rows` computes scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
        pub fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32) -> i32;
        /// Q8_0 SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
        pub fn laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(down_scales: *const u8, down_values: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32) -> i32;
        /// Q6_K SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
        pub fn laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(down_ql: *const u8, down_qh: *const u8, down_scales: *const u8, down_d: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32) -> i32;
        /// Q4_K SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
        pub fn laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(down_d: *const u8, down_dmin: *const u8, down_scales: *const u8, down_qs: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32) -> i32;
        /// Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
        /// input [m, ncols] bf16, output [m, rows] f32, scalar [m] f32.
        pub fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(gate_scales: *const u8, gate_values: *const u8, up_scales: *const u8, up_values: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32, m: i32) -> i32;
        /// Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
        /// input [m, ncols] bf16, output [m, rows] f32, scalar [m] f32.
        pub fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(gate_ql: *const u8, gate_qh: *const u8, gate_scales: *const u8, gate_d: *const u8, up_ql: *const u8, up_qh: *const u8, up_scales: *const u8, up_d: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32, m: i32) -> i32;
        /// Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
        /// input [m, ncols] bf16, output [m, rows] f32, scalar [m] f32.
        pub fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32, m: i32) -> i32;
        /// Q8_0 SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
        /// input [m, ncols] f32, accum_bf16 [m, nrows] bf16, scalar [m] f32.
        pub fn laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(down_scales: *const u8, down_values: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Q6_K SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
        /// input [m, ncols] f32, accum_bf16 [m, nrows] bf16, scalar [m] f32.
        pub fn laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(down_ql: *const u8, down_qh: *const u8, down_scales: *const u8, down_d: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Q4_K SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
        pub fn laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(down_d: *const u8, down_dmin: *const u8, down_scales: *const u8, down_qs: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Q4_K SOA batched down-projection for MoE routed experts (per-batch input).
        /// SOA inputs from Q4kSoaExperts: d(fp16), dmin(fp16), scales(u8[12]), qs(u8[128]).
        /// input_base [n_batch, ncols] f32, output_base [n_batch * nrows] f32.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(d_base: *const u8, dmin_base: *const u8, scales_base: *const u8, qs_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(d_ptrs: *const *const u8, dmin_ptrs: *const *const u8, scales_ptrs: *const *const u8, qs_ptrs: *const *const u8, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered_m(d_ptrs: *const *const u8, dmin_ptrs: *const *const u8, scales_ptrs: *const *const u8, qs_ptrs: *const *const u8, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        /// Q5_K SOA batched down-projection (per-batch input): d(fp16), dmin(fp16), scales(u8[12]), qh(u8[32]), qs(u8[128]); input_base [n_batch, ncols] f32, output_base [n_batch * nrows] f32.
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(d_base: *const u8, dmin_base: *const u8, scales_base: *const u8, qh_base: *const u8, qs_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32;
        /// Q6_K SOA batched down-projection for MoE routed experts (per-batch input).
        /// SOA inputs from Q6kSoaExperts: ql(u8[128]), qh(u8[64]), scales(i8[16]), d(fp16).
        /// input_base [n_batch, ncols] f32, output_base [n_batch * nrows] f32.
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(ql_base: *const u8, qh_base: *const u8, scales_base: *const u8, d_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(ql_ptrs: *const *const u8, qh_ptrs: *const *const u8, scales_ptrs: *const *const u8, d_ptrs: *const *const u8, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(ql_ptrs: *const *const u8, qh_ptrs: *const *const u8, scales_ptrs: *const *const u8, d_ptrs: *const *const u8, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        /// Q5_1 SOA batched down-projection for Gemma 4 MoE routed experts.
        /// SOA inputs from Q5_1SoaExperts: d(fp16), m(fp16), qh(u8[4]/blk), qs(u8[16]/blk).
        /// input_base [n_batch, ncols] f32, output_base [n_batch * nrows] f32.
        ///
        /// Per-element dequant:
        ///   q5 = (qs_lo_nibble | (qh_bit << 4))
        ///   weight = q5 * d + m
        ///
        /// Used by Gemma 4 26B-A4B's `ffn_down_exps.weight` on layers 0..28
        /// (layer 29 ships Q8_0 — uses the existing Q8_0 path).
        pub fn laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
            d_base: *const u8, m_base: *const u8,
            qh_base: *const u8, qs_base: *const u8,
            expert_indices: *const i32,
            input_base: *const f32, output_base: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32,
        ) -> i32;

        /// Q8_0 SOA per-batch routed-expert matvec.
        ///
        /// Matches the FFI from `sycl/ffi.h` line 293: each of `n_batch`
        /// rows uses a distinct expert (`expert_indices[i]`) — the
        /// kernel offsets `scales`/`values` per row by
        /// `expert_indices[i] * nrows * blocks_per_row * {2, 32}` bytes.
        ///
        /// Used by:
        ///   * Qwen3.5 Q5_K_M's 3 anomalous Q8_0-down routed-expert
        ///     layers (existing call site).
        ///   * Gemma 4 26B-A4B layer 29 `ffn_down_exps.weight` (Q8_0
        ///     fallback for the only non-Q5_1 layer).
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
            scales: *const u8, values: *const u8,
            expert_indices: *const i32,
            input: *const f32, output: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(
            scales_ptrs: *const *const u8, values_ptrs: *const *const u8,
            input: *const f32, output: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m(
            scales_ptrs: *const *const u8, values_ptrs: *const *const u8,
            input: *const f32, output: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32, m: i32,
        ) -> i32;
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(
            d_ptrs: *const *const u8, dmin_ptrs: *const *const u8,
            scales_ptrs: *const *const u8, qh_ptrs: *const *const u8,
            qs_ptrs: *const *const u8,
            input: *const f32, output: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
            d_ptrs: *const *const u8, dmin_ptrs: *const *const u8,
            scales_ptrs: *const *const u8, qh_ptrs: *const *const u8,
            qs_ptrs: *const *const u8,
            input: *const f32, output: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        /// Scattered per-expert weighted bf16-accumulate (SSD-offload gap #1
        /// fix). Baseline's per-expert-round-then-bf16-
        /// accumulate schedule (element_wise_int4.cpp:3685-3709). Reads
        /// n_batch contiguous f32 [hidden_size] expert_down slices, writes
        /// (zeroes then accumulates into) accum_bf16 [hidden_size].
        pub fn laiath_moe_scattered_weighted_accum_bf16(
            expert_down_base: *const f32, expert_weights: *const f32,
            accum_bf16: *mut u16, hidden_size: i32, n_batch: i32) -> i32;
        /// Multi-M variant: batched across verify tokens.
        pub fn laiath_moe_scattered_weighted_accum_bf16_m(
            expert_down_base: *const f32, expert_weights: *const f32,
            accum_bf16: *mut u16, hidden_size: i32, n_batch: i32, m: i32) -> i32;
        /// Q5_1 chunked GGEMV — one launch over `chunks[c] = (eid, t0, m)`.
        /// Mirrors the Q4_K chunked dispatch but for the simpler Q5_1 block
        /// layout (per-block fp16 d/m + u8[4] qh + u8[16] qs, no super-block).
        /// Used by Gemma 4 down projection (layers 0..28) — replaces N
        /// per-expert oneDNN matmul submits with one launch.
        ///
        /// I/O is bf16 to match the upstream geglu_bf16 output and the
        /// downstream scatter_add_rows_weighted_bf16_to_f32 input.
        pub fn laiath_esimd_q5_1_soa_chunked_bf16io(
            chunks_i32: *const i32, num_chunks: i32,
            d: *const u8, m: *const u8,
            qh: *const u8, qs: *const u8,
            input: *const u16, output: *mut u16,
            nrows: i32, ncols: i32,
        ) -> i32;
        /// Q8_0 chunked GGEMV — one launch over `chunks[c] = (eid, t0, m)`.
        /// Used by Gemma 4 down projection layer 29 (Q8_0 fallback).
        pub fn laiath_esimd_q8_0_soa_chunked_bf16io(
            chunks_i32: *const i32, num_chunks: i32,
            scales: *const u8, values: *const u8,
            input: *const u16, output: *mut u16,
            nrows: i32, ncols: i32,
        ) -> i32;
        /// K-quant AoS MoE (dtype 11 Q3_K / 12 Q4_K), GGUF block layout, esimd_moe_batched.cpp.
        pub fn laiath_esimd_moe_gate_up_swiglu_kq_aos_m(gate_base: *const u8, up_base: *const u8, expert_ids: *const i32, gate_stride: i64, up_stride: i64, n_experts: i32, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_used: i32, m: i32, dtype: i32) -> i32;
        pub fn laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(weight_base: *const u8, expert_ids: *const i32, weight_stride: i64, n_experts: i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32, dtype: i32) -> i32;
        pub fn laiath_dequant_matvec_q3_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// KD1 NVFP4 (dtype 40) MoE by expert id, esimd_moe_batched.cpp; nullable per-expert `scale`.
        pub fn laiath_esimd_moe_fp4_matvec_byid(weight_base: *const u8, expert_ids: *const i32, expert_stride: i64, n_experts: i32, scale: *const f32, input: *const f32, in_div: i32, output: *mut f32, nrows: i32, ncols: i32, n_pairs: i32, dtype: i32) -> i32;
        pub fn laiath_esimd_moe_fp4_chunked_bf16io(chunks_i32: *const i32, num_chunks: i32, weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32) -> i32;
        /// Inkling-2-mini prefill NVFP4 chunked grouped GEMM, same contract as the entry above
        /// (esimd_moe_fp4_chunked_prefill_bf16io.cpp; same per-output K order, deterministic).
        pub fn laiath_moe_fp4_chunked_prefill_bf16io(chunks_i32: *const i32, num_chunks: i32, weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32) -> i32;
        /// Same contract plus `in_rows` (grouped token rows; launch shape only, never the result),
        /// esimd_moe_fp4_chunked_decode_lgrf.cpp (exported from `laiath_kernels_lgrf`, doubleGRF).
        pub fn laiath_moe_fp4_chunked_decode_bf16io_lgrf(chunks_i32: *const i32, num_chunks: i32, weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32, in_rows: i32) -> i32;
        /// KD5 Q5_K (13) / Q8_0 (8) MoE by expert id, same contract as the fp4 pair.
        pub fn laiath_esimd_moe_q5k_q80_matvec_byid(weight_base: *const u8, expert_ids: *const i32, expert_stride: i64, n_experts: i32, scale: *const f32, input: *const f32, in_div: i32, output: *mut f32, nrows: i32, ncols: i32, n_pairs: i32, dtype: i32) -> i32;
        pub fn laiath_esimd_moe_q5k_q80_chunked_bf16io(chunks_i32: *const i32, num_chunks: i32, weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32) -> i32;
        /// PTQ1_0 (dtype 143) dense matvec (K1), on-disk 28-B/128-elem blocks, esimd_dequant_matvec_ptq1_0_lgrf.cpp
        /// (exported from `laiath_kernels_lgrf.dll`, doubleGRF).
        pub fn laiath_esimd_dequant_matvec_ptq1_0(packed: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Same contract, always the XVE (non-DPAS) path (ignores LAIATH_PTQ1_0_GEMV_DPAS).
        pub fn laiath_esimd_dequant_matvec_ptq1_0_xve(packed: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// PTQ1_0 multi-row matvec K1m (C-K143M): input m x ncols, output m x nrows, m in 1..=64;
        /// row i bit-identical to K1 on input row i (esimd_dequant_matvec_ptq1_0_lgrf.cpp).
        pub fn laiath_esimd_dequant_matvec_ptq1_0_m(packed: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// PTQ1_0 (dtype 143) embedding row gather (C-K143G), esimd_embed_gather_ptq1_0.cpp (main DLL).
        pub fn laiath_esimd_embed_gather_ptq1_0(packed: *const u8, ids: *const u32, n_ids: i32, ncols: i32, out: *mut f32) -> i32;
    }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q8_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q5_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// SOA f32-in variants mirroring the AOS scalar kernels bit-for-bit.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k_soa_aosparity(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k_soa_aosparity(d, dmin, scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k_soa_aosparity(d, dmin, scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_k_soa_aosparity", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer Q4_K lm_head (sycl/esimd_dequant_matvec.cpp): m = 1 Q4_K SoA matvec with the planes and argument list
/// of `laiath_dequant_matvec_q4_k_soa_aosparity`, `output[r] = dot(dequant(row r), input)`, for the muse-glimmer
/// `output.weight` shape only: nrows 202048 (vocab), ncols 6656 (hidden).
/// REORDER numerics: each row is split into two K halves whose f32 partial sums are added in a fixed order, so the
/// result is run-to-run deterministic but not bit-identical to the scalar aosparity kernel (no greedy flip outside
/// a near-tie; behavioral-guidelines section 9).
/// Returns -1 before any launch (output untouched) for any other shape, a null pointer, `scales` / `output` not
/// 4-byte, `qs` / `input` not 16-byte or `d` / `dmin` not 2-byte aligned: the caller then runs its existing path.
/// -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_q4k_lm_head_m1_soa(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_q4k_lm_head_m1_soa(d, dmin, scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_q4k_lm_head_m1_soa(d, dmin, scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_q4k_lm_head_m1_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS decode attn q + attn output gate (sycl/esimd_dequant_matvec.cpp): m = 1, two weights of the
/// in-place GGUF layout of `laiath_dequant_matvec_iq3_xxs` (`weight0`, `weight1` each [nrows, ncols / 256, 98] u8)
/// that read the same f32 `input` [ncols], one launch: `output0[r] = dot(row r of weight0, input)` and
/// `output1[r] = dot(row r of weight1, input)`, for nrows 4096 and ncols 6656 only (each weight's shape).
/// REORDER numerics: the per-thread partials of each row are summed in a fixed thread order, so the result is
/// run-to-run deterministic but not bit-identical to `laiath_dequant_matvec_iq3_xxs` (no greedy flip outside a
/// near-tie; behavioral-guidelines section 9).
/// Returns -1 before any launch (outputs untouched) for any other shape, a null pointer or a pointer that is not
/// 4-byte aligned: the caller then runs its existing path. -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_iq3xxs_decode_m1_pair(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_iq3xxs_decode_m1_pair(weight0, weight1, input, output0, output1, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_iq3xxs_decode_m1_pair(weight0, weight1, input, output0, output1, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows=2x{nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_iq3xxs_decode_m1_pair", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS decode attn output (sycl/esimd_dequant_matvec.cpp): m = 1, the argument list and in-place GGUF
/// weight layout of `laiath_dequant_matvec_iq3_xxs` (`weight` [nrows, ncols / 256, 98] u8, f32 `input` [ncols],
/// f32 `output` [nrows]), for nrows 6656 and ncols 4096 only.
/// REORDER numerics: the per-thread partials of each row are summed in a fixed thread order, so the result is
/// run-to-run deterministic but not bit-identical to `laiath_dequant_matvec_iq3_xxs`.
/// Returns -1 before any launch (output untouched) for any other shape, a null pointer or a pointer that is not
/// 4-byte aligned: the caller then runs its existing path. -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_iq3xxs_decode_m1_attn_out", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS decode FFN gate + FFN up (sycl/esimd_dequant_matvec.cpp): m = 1, two weights of the in-place
/// GGUF layout of `laiath_dequant_matvec_iq3_xxs` (`weight0`, `weight1` each [nrows, ncols / 256, 98] u8) that read
/// the same f32 `input` [ncols], one launch: `output0[r] = dot(row r of weight0, input)` and
/// `output1[r] = dot(row r of weight1, input)`, for nrows 19968 and ncols 6656 only (each weight's shape).
/// REORDER numerics: the per-thread partials of each row are summed in a fixed thread order, so the result is
/// run-to-run deterministic but not bit-identical to `laiath_dequant_matvec_iq3_xxs` (no greedy flip outside a
/// near-tie; behavioral-guidelines section 9).
/// Returns -1 before any launch (outputs untouched) for any other shape, a null pointer or a pointer that is not
/// 4-byte aligned: the caller then runs its existing path. -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(weight0, weight1, input, output0, output1, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(weight0, weight1, input, output0, output1, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows=2x{nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify attn q + attn output gate (sycl/esimd_muse_glimmer_verify_iq3xxs.cpp): two 4096 x 6656
/// weights that read the same input rows, one launch: `output0[r][n] = dot(row n of weight0, input row r)`, likewise
/// `output1` with weight1. Row r is bit-identical to `laiath_muse_glimmer_iq3xxs_decode_m1_pair` on input row r.
/// m-row layout: f32 `input` [m, ncols] and f32 output [m, nrows], both row-major; m in 1..=16; weights in the in-place
/// GGUF layout of `laiath_dequant_matvec_iq3_xxs` ([nrows, ncols / 256, 98] u8).
/// Row invariance: output row r depends only on input row r (never on m, on the other rows or on the weight slot),
/// no atomics, so reruns are byte-identical and row r of any m is bit-identical to row r of any other m.
/// Returns -1 before any launch (outputs untouched) for any other shape, m outside 1..=16, a null pointer or a pointer
/// that is not 4-byte aligned (the verify forward reports the decline; it never falls back to another kernel there).
/// -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_qgate_pair(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_qgate_pair(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_qgate_pair(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows=2x{nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_qgate_pair", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify attn output (sycl/esimd_muse_glimmer_verify_iq3xxs.cpp): one 6656 x 4096 weight,
/// `output[r][n] = dot(row n of weight, input row r)`. Row r is bit-identical to
/// `laiath_muse_glimmer_iq3xxs_decode_m1_attn_out` on input row r.
/// m-row layout: f32 `input` [m, ncols] and f32 output [m, nrows], both row-major; m in 1..=16; weights in the in-place
/// GGUF layout of `laiath_dequant_matvec_iq3_xxs` ([nrows, ncols / 256, 98] u8).
/// Row invariance: output row r depends only on input row r (never on m, on the other rows or on the weight slot),
/// no atomics, so reruns are byte-identical and row r of any m is bit-identical to row r of any other m.
/// Returns -1 before any launch (outputs untouched) for any other shape, m outside 1..=16, a null pointer or a pointer
/// that is not 4-byte aligned (the verify forward reports the decline; it never falls back to another kernel there).
/// -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_attn_out(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_attn_out(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_attn_out(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_attn_out", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify FFN gate + FFN up (sycl/esimd_muse_glimmer_verify_iq3xxs.cpp): two 19968 x 6656 weights
/// that read the same input rows, one launch: `output0[r][n] = dot(row n of weight0, input row r)`, likewise `output1`
/// with weight1. Row r is bit-identical to `laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up` on input row r.
/// m-row layout: f32 `input` [m, ncols] and f32 output [m, nrows], both row-major; m in 1..=16; weights in the in-place
/// GGUF layout of `laiath_dequant_matvec_iq3_xxs` ([nrows, ncols / 256, 98] u8).
/// Row invariance: output row r depends only on input row r (never on m, on the other rows or on the weight slot),
/// no atomics, so reruns are byte-identical and row r of any m is bit-identical to row r of any other m.
/// Returns -1 before any launch (outputs untouched) for any other shape, m outside 1..=16, a null pointer or a pointer
/// that is not 4-byte aligned (the verify forward reports the decline; it never falls back to another kernel there).
/// -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows=2x{nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify attn q + attn output gate on the LGRF lib
/// (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp): the argument list, layout, guards (-1 before any launch, outputs
/// untouched) and results of `laiath_muse_glimmer_verify_iq3xxs_qgate_pair`; row r is bit-identical to
/// `laiath_muse_glimmer_iq3xxs_decode_m1_pair` on input row r, independent of m and of the other rows, byte-identical
/// reruns. Both outputs 16-byte aligned: x-stationary kernel (grf_size<256>); otherwise the main-DLL entry runs.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows=2x{nrows} ncols={ncols}");
    // An output that is not 16-byte aligned runs the main-DLL entry inside the LGRF entry: named apart in the trace.
    let name = if ((output0 as usize) | (output1 as usize)) & 15 != 0 {
        "laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf_fallback"
    } else {
        "laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf"
    };
    crate::trace::record(name, "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify FFN gate + FFN up on the LGRF lib (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp):
/// the argument list, layout, guards (-1 before any launch, outputs untouched) and results of
/// `laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up`; row r is bit-identical to
/// `laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up` on input row r, independent of m and of the other rows,
/// byte-identical reruns. Both outputs 16-byte aligned: x-stationary kernel (grf_size<256>); otherwise the main-DLL
/// entry runs.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows=2x{nrows} ncols={ncols}");
    // An output that is not 16-byte aligned runs the main-DLL entry inside the LGRF entry: named apart in the trace.
    let name = if ((output0 as usize) | (output1 as usize)) & 15 != 0 {
        "laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf_fallback"
    } else {
        "laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf"
    };
    crate::trace::record(name, "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify FFN down (sycl/esimd_muse_glimmer_verify_iq3xxs.cpp): one 6656 x 19968 weight,
/// `output[r][n] = dot(row n of weight, input row r)`. Row r is bit-identical to `laiath_dequant_matvec_iq3_xxs` on
/// input row r (the entry the AR decode runs for the down projection; same combine order as its ESIMD row-range body).
/// m-row layout: f32 `input` [m, ncols] and f32 output [m, nrows], both row-major; m in 1..=16; weights in the in-place
/// GGUF layout of `laiath_dequant_matvec_iq3_xxs` ([nrows, ncols / 256, 98] u8).
/// Row invariance: output row r depends only on input row r (never on m, on the other rows or on the weight slot),
/// no atomics, so reruns are byte-identical and row r of any m is bit-identical to row r of any other m.
/// Returns -1 before any launch (outputs untouched) for any other shape, m outside 1..=16, a null pointer or a pointer
/// that is not 4-byte aligned (the verify forward reports the decline; it never falls back to another kernel there).
/// -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_ffn_down(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_down(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_down(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_ffn_down", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify attn output on the LGRF lib (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp): the
/// argument list, layout, guards (-1 before any launch, output untouched) and results of
/// `laiath_muse_glimmer_verify_iq3xxs_attn_out`; row r is bit-identical to `laiath_muse_glimmer_iq3xxs_decode_m1_attn_out` on input row r,
/// independent of m and of the other rows, byte-identical reruns. Output 16-byte aligned: x-stationary kernel
/// (grf_size<256>); otherwise the main-DLL entry runs (trace name `..._lgrf_fallback`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    let name = if (output as usize) & 15 != 0 {
        "laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf_fallback"
    } else {
        "laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf"
    };
    crate::trace::record(name, "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify FFN down on the LGRF lib (sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp): the
/// argument list, layout, guards (-1 before any launch, output untouched) and results of
/// `laiath_muse_glimmer_verify_iq3xxs_ffn_down`; row r is bit-identical to `laiath_dequant_matvec_iq3_xxs` on input row r,
/// independent of m and of the other rows, byte-identical reruns. Output 16-byte aligned: x-stationary kernel
/// (grf_size<256>); otherwise the main-DLL entry runs (trace name `..._lgrf_fallback`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    let name = if (output as usize) & 15 != 0 {
        "laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf_fallback"
    } else {
        "laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf"
    };
    crate::trace::record(name, "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify attn q + attn output gate on DPAS (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp,
/// LGRF lib): the argument list and layout of `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf` (two 4096 x 6656
/// weights, f32 input [m, 6656], f32 outputs [m, 4096], m 1..=16), computed with DPAS: x scaled per row and block by an
/// exact power of two and split into fp16 high and low parts, block partials combined in a fixed order. Row r depends
/// only on input row r and the weights: bit-identical for every m and run to run; rows >= m untouched. Each element is
/// within 2^-19 x sum |w x| of the exact dot. Its own numerics class: not bit-equal to the shipped verify entries or the
/// AR decode entries. Returns -1 before any launch (outputs untouched) for another shape, m outside 1..=16, a null
/// pointer, a weight or input pointer not 4-byte aligned or an output not 16-byte aligned (it never calls another
/// entry); -2..-4 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows=2x{nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify FFN gate + FFN up on DPAS (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, LGRF
/// lib): the argument list and layout of `laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf` (two 19968 x 6656
/// weights, m 1..=16); numerics, row invariance, error bound and declines as
/// `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(weight0: *const u8, weight1: *const u8, input: *const f32, output0: *mut f32, output1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(weight0, weight1, input, output0, output1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows=2x{nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify attn output on DPAS (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, LGRF lib):
/// the argument list and layout of `laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf` (one 6656 x 4096 weight, m
/// 1..=16); numerics, row invariance, error bound and declines as `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(weight: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer IQ3_XXS verify FFN down on DPAS (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, LGRF lib): one
/// 6656 x 19968 weight, m 1..=16. The K axis is split into three 6656-column slices; slice u writes its partial rows
/// into plane u of `scratch` (f32 [3][16][6656], rows < m), then one combine launch writes
/// `output = (slice0 + slice1) + slice2`. `scratch_floats` is the length of `scratch` in floats and must be at least
/// 3 x 16 x 6656 = 319488; `scratch` must not overlap `input` or `output` and holds no result after the call.
/// Numerics, row invariance and error bound as `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf`; returns -1
/// before any launch (output and scratch untouched) for another shape, m outside 1..=16, a null pointer, a weight,
/// input or scratch pointer not 4-byte aligned, an output not 16-byte aligned or a scratch shorter than 319488 floats.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(weight: *const u8, input: *const f32, output: *mut f32, scratch: *mut f32, scratch_floats: i32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(weight, input, output, scratch, scratch_floats, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(weight, input, output, scratch, scratch_floats, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer Q4_K lm_head verify (sycl/esimd_muse_glimmer_verify_kv_head.cpp): output.weight 202048 x 6656 in the
/// SoA planes of `laiath_muse_glimmer_q4k_lm_head_m1_soa`, `output[r][n] = dot(row n, input row r)`. Row r is within
/// |y - y_m1| <= 1e-5 * max |y_m1| of `laiath_muse_glimmer_q4k_lm_head_m1_soa` on input row r (same source sequence;
/// not bit-identical because the backend forms mad differently in that entry; measured 1.1e-7 on B70).
/// m-row layout: f32 `input` [m, ncols] and f32 output [m, nrows], both row-major; m in 1..=16.
/// Row invariance: output row r depends only on input row r (never on m or on the other rows), no atomics, so reruns
/// are byte-identical and row r of any m is bit-identical to row r of any other m.
/// Returns -1 before any launch (output untouched) unless nrows == 202048, ncols == 6656, m in 1..=16, every pointer
/// is non-null, scales and output are 4-byte, qs and input 16-byte and d / dmin 2-byte aligned; -2..-4 on an exception.
/// The K/V projections run `laiath_muse_glimmer_verify_q8_0_kv_soa` (row r bit-identical to
/// `laiath_muse_glimmer_q8_0_kv_decode_m1_soa` on input row r).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_q4k_lm_head(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_q4k_lm_head(d, dmin, scales, qs, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_q4k_lm_head(d, dmin, scales, qs, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_verify_q4k_lm_head", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// One Q4_K SoA weight tensor of `laiath_dequant_matvec_q4_k_soa_m1_seg`
/// (mirrors `LaiathQ4kSeg` in sycl/ffi.h). `d`/`dmin` are fp16 planes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LaiathQ4kSeg {
    pub d: *const u8,
    pub dmin: *const u8,
    pub sc: *const u8,
    pub qs: *const u8,
    pub out: *mut f32,
    pub rows: i32,
}

/// Shape capability of `laiath_dequant_matvec_q4_k_soa_m1_qkv_seg`: true only for the shape whose output bytes equal the
/// separate m=1 calls (Q `Q_ROWS` x `NCOLS` on the q4kk K-split body, K/V `KV_ROWS` x `NCOLS` on the row body), as
/// documented at sycl/ffi.h (`laiath_dequant_matvec_q4_k_soa_m1_qkv_seg`). The native entry checks the same Q rows and
/// ncols and returns non-zero otherwise; callers ask this predicate instead of carrying the kernel's shape literals.
pub fn q4k_m1_qkv_seg_supported(q_rows: usize, kv_rows: usize, ncols: usize) -> bool {
    const Q_ROWS: usize = 2048;
    const KV_ROWS: usize = 256;
    const NCOLS: usize = 2048;
    q_rows == Q_ROWS && kv_rows == KV_ROWS && ncols == NCOLS
}

/// WP-R6-QKV segmented m=1 Q4_K SoA GEMV for one attention layer: `segs[0]` = Q (rows == 2048), `segs[1..n]` = K (and V),
/// rows % 16 == 0, shared f32 input, ncols == 2048. Output bytes equal the separate m=1 calls (Q on the q4kk K-split body,
/// K/V on the row body). Non-zero return launches nothing; the caller falls back to the separate calls.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(segs: *const LaiathQ4kSeg, n_segs: i32, input: *const f32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(segs, n_segs, input, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k_soa_m1_qkv_seg(segs, n_segs, input, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_segs={n_segs} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_k_soa_m1_qkv_seg", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Segmented m=1 Q4_K SoA GEMV: up to 4 tensors sharing one f32 input, one
/// launch; equals one `laiath_dequant_matvec_q4_k_soa_aosparity` per segment
/// bit for bit when each lands on the m=1 fast path. Non-zero return (ncols
/// != 2048, rows % 16 != 0, n_segs outside 1..=4, misalignment) launches
/// nothing; the caller falls back to per-segment calls.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k_soa_m1_seg(segs: *const LaiathQ4kSeg, n_segs: i32, input: *const f32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k_soa_m1_seg(segs, n_segs, input, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k_soa_m1_seg(segs, n_segs, input, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_segs={n_segs} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_k_soa_m1_seg", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q5_k_soa_aosparity(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q5_k_soa_aosparity(d, dmin, scales, qh, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q5_k_soa_aosparity(d, dmin, scales, qh, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q5_k_soa_aosparity", "u8,f32", "f32", &shape, t0, dur);
    rc
}



        /// ESIMD SOA clone of `laiath_esimd_dequant_matvec_q6_k` — same ISA
        /// + same reduction tree, bit-identical output. Used by prefill to
        /// drop the Q6_K non-MoE AOS arena.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_aosparity(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(ql, qh, scales, d, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(ql, qh, scales, d, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_aosparity", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// `Q6K_M1_FLAG_LM_HEAD` of `sycl/ffi.h`: the caller is the llama-arch lm_head.
pub const Q6K_M1_FLAG_LM_HEAD: i32 = 1;

/// Caller role of the Q6_K SoA m=1 GEMV (`flags` of [`laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex`]).
/// `Default` (flags 0) is what every caller gets, and the role-free entry
/// [`laiath_esimd_dequant_matvec_q6_k_soa_aosparity`] is exactly that. Only the llama-arch lm_head
/// (`laiath-engine-base` `forward/llama` decode and prefill) passes `LlamaLmHead`: it lets the kernel take its
/// <8,1> K-split lm_head config at ncols 2048 (REORDER numerics, validated on MiniCPM5-2B real hiddens, WP-R6-LM).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q6kM1Role {
    #[default]
    Default,
    LlamaLmHead,
}

impl Q6kM1Role {
    pub const fn flags(self) -> i32 {
        match self {
            Q6kM1Role::Default => 0,
            Q6kM1Role::LlamaLmHead => Q6K_M1_FLAG_LM_HEAD,
        }
    }
}

/// [`laiath_esimd_dequant_matvec_q6_k_soa_aosparity`] with a caller-role `flags` word ([`Q6kM1Role::flags`]);
/// flags 0 is bit-identical to the role-free entry. Unknown bits: -1, no launch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, flags: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(ql, qh, scales, d, input, output, nrows, ncols, flags) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex(ql, qh, scales, d, input, output, nrows, ncols, flags) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} flags={flags}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(test)]
mod q6k_m1_role_tests {
    use super::{Q6kM1Role, Q6K_M1_FLAG_LM_HEAD};

    /// The role defaults off (flags 0, the role-free entry), only `LlamaLmHead` sets the lm_head bit, and the bit equals the
    /// `#define` the kernel reads in `sycl/ffi.h`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q6k_m1_role_defaults_off_and_matches_ffi_define() {
        assert_eq!(Q6kM1Role::default(), Q6kM1Role::Default);
        assert_eq!(Q6kM1Role::default().flags(), 0, "default role must not set the lm_head flag");
        assert_eq!(Q6kM1Role::LlamaLmHead.flags(), Q6K_M1_FLAG_LM_HEAD);
        assert_ne!(Q6K_M1_FLAG_LM_HEAD, 0);
        let ffi = include_str!("../sycl/ffi.h");
        let want = format!("#define Q6K_M1_FLAG_LM_HEAD {Q6K_M1_FLAG_LM_HEAD}");
        assert_eq!(ffi.lines().filter(|l| l.trim() == want).count(), 1, "ffi.h must carry exactly `{want}`");
        assert!(ffi.contains("int laiath_esimd_dequant_matvec_q6_k_soa_aosparity_ex("), "ffi.h lacks the _ex declaration");
    }
}

/// WP-PF4K m-grid Q4_K SoA f32-in GEMV: input [m, ncols], output [m, nrows].
/// Per token bit-identical to `laiath_dequant_matvec_q4_k_soa_aosparity`;
/// returns non-zero (no launch) when that entry would not take its fast path.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k_soa_aosparity_m(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k_soa_aosparity_m(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k_soa_aosparity_m(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_dequant_matvec_q4_k_soa_aosparity_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// WP-PF4K m-grid Q6_K SoA f32-in GEMV: input [m, ncols], output [m, nrows].
/// Per token bit-identical to `laiath_esimd_dequant_matvec_q6_k_soa_aosparity`
/// (ksplit 2048x512 / 256x2048 when aligned, GEMV_SOA<4,1> for 2048x8192);
/// returns non-zero (no launch) for any other shape or alignment.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(ql, qh, scales, d, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(ql, qh, scales, d, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// TEST ONLY (WP-PF4K U2): device ns of the last command on the main queue
/// (waits for it); -1 when unavailable.
#[cfg(feature = "sycl")]
pub fn laiath_test_last_kernel_device_ns() -> i64 {
    unsafe { raw::laiath_test_last_kernel_device_ns() }
}

/// ESIMD f32-in/f32-out Q4_K SOA matvec (issue #1015). See `raw` decl above.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_aosparity(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_aosparity(d, dmin, scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_aosparity(d, dmin, scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_aosparity", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD SOA clone of `laiath_esimd_dequant_matvec_q8_0` (the AOS
        /// ESIMD kernel with scalar `sum` accumulator). Bit-identical to
        /// the AOS ESIMD path. Distinct from `laiath_esimd_dequant_matvec_q8_0_soa`
        /// which has a different reduction tree (8 rotating partials).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Decode m=1 Q8_0 SOA matvec, K-split + rows-per-thread (same layout as the
/// aosparity entry; reordered fixed-order reduction, deterministic).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_q8_0_matvec_decode_m1_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_q8_0_matvec_decode_m1_soa(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_q8_0_matvec_decode_m1_soa(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_q8_0_matvec_decode_m1_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer decode K/V projection (sycl/esimd_q8_0_matvec_decode_m1_soa.cpp): m = 1 Q8_0 SOA matvec with the
/// layout and argument list of `laiath_q8_0_matvec_decode_m1_soa`, `output[r] = dot(dequant(row r), input)`.
/// Serves ncols 6656 and any nrows >= 1 (K split 8 per row, fixed reduction order, run-to-run deterministic).
/// Returns -4 before any launch (output untouched) when ncols != 6656, nrows < 1, a pointer is null, values or
/// input are not 16-byte aligned or scales / output not 4-byte aligned; -1..-3 on an exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_q8_0_kv_decode_m1_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_q8_0_kv_decode_m1_soa(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_q8_0_kv_decode_m1_soa(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_muse_glimmer_q8_0_kv_decode_m1_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer verify K/V projection: f32 input [m, 6656], f32 output [m, nrows], m in 1..=16. Output row j is
/// bit-identical to `laiath_muse_glimmer_q8_0_kv_decode_m1_soa` on input row j; -4 = declined, nothing launched.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_q8_0_kv_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_q8_0_kv_soa(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_q8_0_kv_soa(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_muse_glimmer_verify_q8_0_kv_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// m-row decode Q8_0 SOA matvec: f32 input [m, ncols], f32 output [m, nrows], m in 1..=16. Output row j is
/// bit-identical to `laiath_q8_0_matvec_decode_m1_soa` on input row j; the weights are read once per launch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_q8_0_matvec_decode_m_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_q8_0_matvec_decode_m_soa(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_q8_0_matvec_decode_m_soa(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_q8_0_matvec_decode_m_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Batched (multi-M) AOS-parity Q8_0 ESIMD matvec. f32 input [m, ncols],
/// f32 output [m, nrows]. Bit-identical to calling the M=1
/// `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` m times, but
/// reads each weight block once (collapses weight traffic m× → 1×).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// ULT-only TM sweep of the batched AOS-parity Q8_0 kernel.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32, tm: i32) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(scales, values, input, output, nrows, ncols, m, tm) }
}

/// VECTOR-ACCUMULATE variant of the M=1 AOS-parity Q8_0 kernel (round-2
/// LAIATH_AOSPARITY_VECACC). Per-block per-lane FMA into a running
/// simd<float,32>, ONE final reduce — shorter per-block critical path than the
/// scalar-accumulate M=1 kernel. Different (but device-fixed) bit pattern.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Batched (multi-M) vector-accumulate AOS-parity Q8_0 ESIMD matvec. f32 input
/// [m, ncols], f32 output [m, nrows]. Bit-identical to calling the vecacc M=1
/// kernel m times, but reads each weight block once.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// ULT-only TM sweep of the batched vecacc AOS-parity Q8_0 kernel.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32, tm: i32) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_esimd_m_sweep(scales, values, input, output, nrows, ncols, m, tm) }
}

/// ULT-only PRE-HOIST reference of the batched vecacc kernel (round-3): the
/// verbatim pre-software-pipelining body, retained as the bit-identity and
/// wall-clock anchor for the load-hoisting change. Not on the engine path.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32, tm: i32) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_vecacc_prehoist_esimd_m_sweep(scales, values, input, output, nrows, ncols, m, tm) }
}

        /// ESIMD Q5_K dense matvec (fast path, avoids async-lifetime page fault).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q6_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q6_K batched matvec for MoE down-proj (Qwen3.6).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q6_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input_base: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q6_k_batched(weight_base, expert_indices, expert_stride, input_base, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q6_k_batched(weight_base, expert_indices, expert_stride, input_base, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("expert_stride={expert_stride} rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_dequant_matvec_q6_k_batched", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q6_K dequant-matvec (higher bandwidth, block_load + SIMD dequant).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}


        /// ESIMD Q8_0 dequant-matvec (block_load + SIMD dequant).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q8_0 SOA dequant-matvec (aligned block_load, SOA layout).
        /// scales: fp16[], contiguous [nrows * blocks_per_row] scales.
        /// values: int8[], contiguous [nrows * blocks_per_row * 32] quantized values.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 1,
        /// task 04-28-q4km-fast-decode-mtp). Used on Q4_K_M FA attn_k/v decode path.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in(scales: *const u8, values: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16in", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
        /// `input` [m, ncols] bf16, `output` [m, nrows] f32. m >= 1, one launch (m > 32: ceil(m / 32) tiles of 32
        /// rows as extra work-groups); rows equal the <= 15-row leaves bit for bit.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(scales: *const u8, values: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    // C-ITEMS (WP-K3): gi = the submitted global work-items; tile = rows per m tile (32).
    let gi = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(scales, values, input, output, nrows, ncols, m) };
    let shape = format!("n=1 m={m} gi={gi} tile=32 nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

/// Host query: global work-items `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` submits for these arguments
/// (-1 when it refuses). No launch.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(scales: *const u8, values: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i64 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m_items(scales, values, input, output, nrows, ncols, m) }
}

/// WP-K3 m-grid Q8_0 SOA AOS-parity matvec: f32 input [m, ncols], f32 output [m, nrows], ONE launch at every
/// m >= 1. Row j is bit-identical to `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` on input row j, for
/// both Q8_0 SOA owners (`KQuantSoa::Q8_0` and the `(scales, values)` tuple). Returns -4 (no launch) only when
/// m < 1, nrows < 1 or ncols is not a positive multiple of 32. Trace shape (C-ITEMS):
/// `n=1 m=<m> gi=<items> tile=<tile>`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let gi = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(scales, values, input, output, nrows, ncols, m) };
    let tile = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(nrows) };
    let shape = format!("n=1 m={m} gi={gi} tile={tile}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Host query: global work-items `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m` submits for these arguments
/// (-1 when it refuses). No launch.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i64 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_items(scales, values, input, output, nrows, ncols, m) }
}

/// Register tile (rows per work-item) of `laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m` at this nrows.
#[cfg(feature = "sycl")]
pub fn laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(nrows: i32) -> i64 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m_tile(nrows) }
}

/// Wrapper for `laiath_q8_0_soa_f32in_m_verify_gemv` (see the FFI declaration above).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_q8_0_soa_f32in_m_verify_gemv(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_q8_0_soa_f32in_m_verify_gemv(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_q8_0_soa_f32in_m_verify_gemv(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_q8_0_soa_f32in_m_verify_gemv", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 2).
        /// SOA inputs from `split_q6k_to_soa`: ql:u8[128 B/blk], qh:u8[64 B/blk],
        /// scales:i8[16 B/blk] (SIGNED), d:fp16[2 B/blk].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_bf16in(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(ql, qh, scales, d, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(ql, qh, scales, d, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_bf16in", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
        /// `input` [m, ncols] bf16 row-major → `output` [m, nrows] f32 row-major.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(ql, qh, scales, d, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(ql, qh, scales, d, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// Sparse (row-gathered) Q6_K SOA GEMV, bf16 input → f32 full-vocab
        /// logits -- see the FFI declaration above for the full contract.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, row_idx: *const u32, input: *const u16, output: *mut f32, vocab_size: i32, n_rows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(ql, qh, scales, d, row_idx, input, output, vocab_size, n_rows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(ql, qh, scales, d, row_idx, input, output, vocab_size, n_rows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("vocab_size={vocab_size} n_rows={n_rows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows", "u8,u32,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 4).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qs:u8[128 B/blk].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(d, dmin, scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(d, dmin, scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_bf16in", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// Wrapper for `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist`
        /// -- see the FFI declaration above for provenance/verification notes.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist", "u8,u16", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(d, dmin, scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(d, dmin, scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → f32 output (Phase-2 step 3).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qh:u8[32 B/blk], qs:u8[128 B/blk].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_bf16in(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16in(d, dmin, scales, qh, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16in(d, dmin, scales, qh, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k_soa_bf16in", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → f32 output, multi-M variant.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(d, dmin, scales, qh, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(d, dmin, scales, qh, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// Used by the bf16 GDN decode path for K-quant/Q8_0 projections that need
        /// bf16 output (e.g. QKV, gate, ssm_out on the bf16 fast path).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io(scales: *const u8, values: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16io", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// SOA inputs from `split_q6k_to_soa`: ql:u8[128 B/blk], qh:u8[64 B/blk],
        /// scales:i8[16 B/blk] (SIGNED), d:fp16[2 B/blk].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_bf16io(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16io(ql, qh, scales, d, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16io(ql, qh, scales, d, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_bf16io", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qs:u8[128 B/blk].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_bf16io(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16io(d, dmin, scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16io(d, dmin, scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_bf16io", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → bf16 output (bf16io variant).
        /// SOA inputs: d:fp16, dmin:fp16, scales:u8[12 B/blk], qh:u8[32 B/blk], qs:u8[128 B/blk].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_bf16io(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16io(d, dmin, scales, qh, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16io(d, dmin, scales, qh, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k_soa_bf16io", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q8_0 SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(scales: *const u8, values: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q6_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(ql, qh, scales, d, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(ql, qh, scales, d, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q4_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(d, dmin, scales, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// Fused Q4_K SOA alpha+beta (GDN), bf16 in → f32 out, single launch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(a_d: *const u8, a_dmin: *const u8, a_scales: *const u8, a_qs: *const u8, b_d: *const u8, b_dmin: *const u8, b_scales: *const u8, b_qs: *const u8, input: *const u16, alpha_out: *mut f32, beta_out: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(a_d, a_dmin, a_scales, a_qs, b_d, b_dmin, b_scales, b_qs, input, alpha_out, beta_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(a_d, a_dmin, a_scales, a_qs, b_d, b_dmin, b_scales, b_qs, input, alpha_out, beta_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Fused Q4_K SOA alpha+beta (GDN), bf16 in → bf16 out, single launch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(a_d: *const u8, a_dmin: *const u8, a_scales: *const u8, a_qs: *const u8, b_d: *const u8, b_dmin: *const u8, b_scales: *const u8, b_qs: *const u8, input: *const u16, alpha_out: *mut u16, beta_out: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(a_d, a_dmin, a_scales, a_qs, b_d, b_dmin, b_scales, b_qs, input, alpha_out, beta_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(a_d, a_dmin, a_scales, a_qs, b_d, b_dmin, b_scales, b_qs, input, alpha_out, beta_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// ESIMD Q5_K SOA dequant-matvec, bf16 input → bf16 output, multi-M variant.
        /// Same math as _bf16in_m but stores result as bf16 (RTE). m in [1,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(d, dmin, scales, qh, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(d, dmin, scales, qh, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m", "u8,u16", "u16", &shape, t0, dur);
    rc
}

        /// Chunked Q4_K GGEMV for MoE prefill — one submit covers all active
        /// experts. chunks[num_chunks*3] = {eid, t0, nt} triples; nt ≤ 15 each.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(chunks_i32: *const i32, num_chunks: i32, d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m_max_hint: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(chunks_i32, num_chunks, d, dmin, scales, qs, input, output, nrows, ncols, m_max_hint) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(chunks_i32, num_chunks, d, dmin, scales, qs, input, output, nrows, ncols, m_max_hint) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols} m_max_hint={m_max_hint}");
    crate::trace::record("laiath_esimd_ggemv_q4_k_soa_bf16io_chunked", "i32,u8,u16", "u16", &shape, t0, dur);
    rc
}

/// Stride-aware Q4_K chunked GGEMV (Gemma 4 fused gate+up SOA support).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
    chunks_i32: *const i32, num_chunks: i32,
    d: *const u8, dmin: *const u8,
    scales: *const u8, qs: *const u8,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32, m_max_hint: i32,
    exp_stride_d_elems: i64,
    exp_stride_sc_bytes: i64,
    exp_stride_qs_bytes: i64,
    row_off_blocks: i64,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
                chunks_i32, num_chunks, d, dmin, scales, qs, input, output,
                nrows, ncols, m_max_hint,
                exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blocks)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
            chunks_i32, num_chunks, d, dmin, scales, qs, input, output,
            nrows, ncols, m_max_hint,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blocks)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols} row_off={row_off_blocks}");
    crate::trace::record("laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided", "i32,u8,u16", "u16", &shape, t0, dur);
    rc
}

/// R97o: DPAS-based Q4_K chunked GGEMV (LGRF / doubleGRF).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    d_base: *const u8, dmin_base: *const u8,
    sc_base: *const u8, qs_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemv_q4_k_chunked_lgrf(
            chunks_i32, num_chunks,
            d_base, dmin_base, sc_base, qs_base,
            input_bf16, output_bf16, n_total, k,
        )
    }
}

/// R98 Round 5: weight-stationary in-register-dequant DPAS GEMM for Q4_K MoE
/// prefill (LGRF / doubleGRF). See the raw declaration for the design contract.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    d_base: *const u8, dmin_base: *const u8,
    sc_base: *const u8, qs_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf(
            chunks_i32, num_chunks,
            d_base, dmin_base, sc_base, qs_base,
            input_bf16, output_bf16, n_total, k,
        )
    }
}

/// R98 Round 7: stride-aware weight-stationary Q4_K DPAS GEMM for the Gemma4
/// FUSED gate+up SOA tensor (LGRF / doubleGRF). Same frame as
/// `laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf` plus explicit per-expert
/// strides + row offset. See the raw declaration for the contract.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    d_base: *const u8, dmin_base: *const u8,
    sc_base: *const u8, qs_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
    exp_stride_d_elems: i64,
    exp_stride_sc_bytes: i64,
    exp_stride_qs_bytes: i64,
    row_off_blocks: i64,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
            chunks_i32, num_chunks,
            d_base, dmin_base, sc_base, qs_base,
            input_bf16, output_bf16, n_total, k,
            exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes, row_off_blocks,
        )
    }
}

/// WP-PF1K: Q3_K AOS DPAS grouped GEMM, gate+up+SwiGLU (LGRF). See the raw
/// declaration for the contract.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
    gate_base: *const u8, up_base: *const u8,
    gate_stride: i64, up_stride: i64,
    expert_offset: *const i32, n_experts: i32,
    input_bf16: *const u16, output: *mut u8, out_bf16: i32,
    n_rows: i32, n: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q3k_aos_gate_up_swiglu_lgrf(
            gate_base, up_base, gate_stride, up_stride, expert_offset, n_experts,
            input_bf16, output, out_bf16, n_rows, n, k,
        )
    }
}

/// WP-PF1K: Q3_K AOS DPAS grouped GEMM, down projection (LGRF), f32 output.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
    w_base: *const u8, stride: i64,
    expert_offset: *const i32, n_experts: i32,
    input_bf16: *const u16, output: *mut f32,
    n_rows: i32, n: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q3k_aos_down_lgrf(
            w_base, stride, expert_offset, n_experts, input_bf16, output, n_rows, n, k,
        )
    }
}

/// R98 Round 6: weight-stationary in-register-dequant DPAS GEMM for the Gemma4
/// Q5_1 MoE DOWN projection (LGRF / doubleGRF). See the raw declaration for the
/// design contract. Q5_1 SOA: d/m fp16, qh 4 B/blk, qs 16 B/blk, bpr = K/32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    d_base: *const u8, m_base: *const u8,
    qh_base: *const u8, qs_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
            chunks_i32, num_chunks,
            d_base, m_base, qh_base, qs_base,
            input_bf16, output_bf16, n_total, k,
        )
    }
}

/// R98 Lever A: M-reuse variant of the Q5_1 weight-stationary DPAS GEMM (LGRF /
/// doubleGRF). See the raw declaration for the design contract. Same Q5_1 SOA
/// layout as `..._ws_lgrf`; per-chunk M cap is 1024 (caller splits nt > 1024).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    d_base: *const u8, m_base: *const u8,
    qh_base: *const u8, qs_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
            chunks_i32, num_chunks,
            d_base, m_base, qh_base, qs_base,
            input_bf16, output_bf16, n_total, k,
        )
    }
}

/// R98: weight-stationary in-register-dequant DPAS GEMM for the Gemma4 Q8_0 MoE
/// DOWN projection (LGRF / doubleGRF). See the raw declaration for the design
/// contract. Q8_0 SOA: scales fp16 [E,N,bpr], values i8 [E,N,K], bpr = K/32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    scales_base: *const u8, values_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
            chunks_i32, num_chunks,
            scales_base, values_base,
            input_bf16, output_bf16, n_total, k,
        )
    }
}

/// R97p: DPAS-based Q5_K chunked GGEMV (LGRF / doubleGRF).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    d_base: *const u8, dmin_base: *const u8,
    sc_base: *const u8, qh_base: *const u8, qs_base: *const u8,
    input_bf16: *const u16, output_bf16: *mut u16,
    n_total: i32, k: i32,
) -> i32 {
    unsafe {
        raw::laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
            chunks_i32, num_chunks,
            d_base, dmin_base, sc_base, qh_base, qs_base,
            input_bf16, output_bf16, n_total, k,
        )
    }
}

/// DPAS-fp16 Q8_0 m-batched GEMV (LGRF / doubleGRF). Drop-in for
/// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` on the shapes where it wins
/// (caller gates: m>=6, nrows>=1024, ncols<=2048). nrows must be a multiple of 8.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
    scales_base: *const u8, values_base: *const u8,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
                scales_base, values_base, input, output, nrows, ncols, m,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf(
            scales_base, values_base, input, output, nrows, ncols, m,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dpas_ggemv_q8_0_m_fp16_lgrf", "u16,f32", "f32", &shape, t0, dur);
    rc
}

/// DPAS-fp16 Q8_0 m-batched GEMV, bf16 output (LGRF / doubleGRF). Drop-in for
/// `laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m` on the shapes where DPAS wins
/// (caller gates: m>=6, nrows>=1024, ncols<=2048). nrows must be a multiple of 8.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
    scales_base: *const u8, values_base: *const u8,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
                scales_base, values_base, input, output, nrows, ncols, m,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf(
            scales_base, values_base, input, output, nrows, ncols, m,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dpas_ggemv_q8_0_m_bf16io_fp16_lgrf", "u16,u16", "u16", &shape, t0, dur);
    rc
}

/// DPAS-fp16 Q6_K m-batched GEMV (LGRF / doubleGRF). Drop-in for
/// `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m` on the shapes where it wins
/// (caller gates: m>=6, nrows>=1024, ncols<=2048). nrows must be a multiple of 8.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
    ql_base: *const u8, qh_base: *const u8,
    scales_base: *const u8, d_base: *const u8,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                ql_base, qh_base, scales_base, d_base, input, output, nrows, ncols, m,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
            ql_base, qh_base, scales_base, d_base, input, output, nrows, ncols, m,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf", "u16,f32", "f32", &shape, t0, dur);
    rc
}

/// DPAS-fp16 Q4_K FLAT m-batched GEMV (LGRF / doubleGRF). Drop-in for
/// `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`. Its reason to exist is the
/// m>15 band: the SOA `_m` kernel hard-caps at m<=15, so a co-batched
/// (N>=2 sessions) verify GEMV would otherwise split into <=15-row sub-calls
/// that each re-stream the whole weight matrix. nrows must be a multiple of 8,
/// ncols a multiple of 256, m in [1,32].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
    d_base: *const u8, dmin_base: *const u8,
    scales_base: *const u8, qs_base: *const u8,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
                d_base, dmin_base, scales_base, qs_base, input, output, nrows, ncols, m,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
            d_base, dmin_base, scales_base, qs_base, input, output, nrows, ncols, m,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf", "u16,f32", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer DFlash2 drafter Q4_K m-row GEMV (LGRF DLL, grf_size<256>;
/// esimd_muse_glimmer_draft_q4k_m16_lgrf.cpp). Same SOA weight, bf16 input `[m, ncols]` and f32 output `[m, nrows]`
/// as `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf`; `packed` is null or the output of
/// `laiath_muse_glimmer_draft_q4k_m16_pack_lgrf` for the same input, ncols and m (same bits either way). Shapes
/// 19968x6656, 6656x19968, 1024x6656, 4096x6656, 6656x4096, m 1..16; any other call returns -1 before a launch (the
/// caller runs the shared entry). Results are within f32 rounding of the shared entry (K split over S slices added in
/// slice order), byte-identical reruns, row r depends only on input row r. An output that is not 16-byte aligned runs
/// the shared entry inside the LGRF entry (trace name `..._lgrf_fallback`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_draft_q4k_m16_lgrf(
    d_base: *const u8, dmin_base: *const u8,
    scales_base: *const u8, qs_base: *const u8,
    input: *const u16, packed: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_muse_glimmer_draft_q4k_m16_lgrf(
                d_base, dmin_base, scales_base, qs_base, input, packed, output, nrows, ncols, m,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_muse_glimmer_draft_q4k_m16_lgrf(
            d_base, dmin_base, scales_base, qs_base, input, packed, output, nrows, ncols, m,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    let name = if (output as usize) & 15 != 0 {
        "laiath_muse_glimmer_draft_q4k_m16_lgrf_fallback"
    } else {
        "laiath_muse_glimmer_draft_q4k_m16_lgrf"
    };
    crate::trace::record(name, "u16,f32", "f32", &shape, t0, dur);
    rc
}

/// Packs the bf16 input `[m, ncols]` (m 1..16, ncols 4096 / 6656 / 19968) into the fp16 DPAS operand order read by
/// `laiath_muse_glimmer_draft_q4k_m16_lgrf` (`16 * ncols` u16, 16-byte aligned). -1 before any launch otherwise.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case)]
pub unsafe fn laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(input: *const u16, packed: *mut u16, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(input, packed, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(input, packed, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("ncols={ncols} m={m}");
    crate::trace::record("laiath_muse_glimmer_draft_q4k_m16_pack_lgrf", "u16", "u16", &shape, t0, dur);
    rc
}

/// DPAS-fp16 Q5_K FLAT m-batched GEMV (LGRF / doubleGRF). Sibling of
/// `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf`; drop-in for
/// `laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
    d_base: *const u8, dmin_base: *const u8,
    scales_base: *const u8, qh_base: *const u8, qs_base: *const u8,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
                d_base, dmin_base, scales_base, qh_base, qs_base,
                input, output, nrows, ncols, m,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
            d_base, dmin_base, scales_base, qh_base, qs_base,
            input, output, nrows, ncols, m,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf", "u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Chunked Q5_K GGEMV for MoE prefill — same as Q4_K plus qh bit-plane.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(chunks_i32: *const i32, num_chunks: i32, d: *const u8, dmin: *const u8, scales: *const u8, qh: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m_max_hint: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(chunks_i32, num_chunks, d, dmin, scales, qh, qs, input, output, nrows, ncols, m_max_hint) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(chunks_i32, num_chunks, d, dmin, scales, qh, qs, input, output, nrows, ncols, m_max_hint) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols} m_max_hint={m_max_hint}");
    crate::trace::record("laiath_esimd_ggemv_q5_k_soa_bf16io_chunked", "i32,u8,u16", "u16", &shape, t0, dur);
    rc
}



        /// ESIMD Q4_K SOA fused gate+up+SwiGLU -- two independent SOA sets.
        ///
        /// gate_* arrays are the SOA for the gate projection weight matrix.
        /// up_*   arrays are the SOA for the up projection weight matrix.
        /// Computes: output[i] = silu(gate_dot(i)) * up_dot(i)
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, expert_indices, input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, expert_indices, input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Scattered variant: per-expert pointer arrays (no D2D gather).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
    gate_d_ptrs: *const *const u8, gate_dmin_ptrs: *const *const u8,
    gate_scales_ptrs: *const *const u8, gate_qs_ptrs: *const *const u8,
    up_d_ptrs: *const *const u8, up_dmin_ptrs: *const *const u8,
    up_scales_ptrs: *const *const u8, up_qs_ptrs: *const *const u8,
    input: *const f32, output: *mut f32,
    rows_per_batch: i32, ncols: i32, n_batch: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
            gate_d_ptrs, gate_dmin_ptrs, gate_scales_ptrs, gate_qs_ptrs,
            up_d_ptrs, up_dmin_ptrs, up_scales_ptrs, up_qs_ptrs,
            input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
        gate_d_ptrs, gate_dmin_ptrs, gate_scales_ptrs, gate_qs_ptrs,
        up_d_ptrs, up_dmin_ptrs, up_scales_ptrs, up_qs_ptrs,
        input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
    gate_d_ptrs: *const *const u8, gate_dmin_ptrs: *const *const u8,
    gate_scales_ptrs: *const *const u8, gate_qs_ptrs: *const *const u8,
    up_d_ptrs: *const *const u8, up_dmin_ptrs: *const *const u8,
    up_scales_ptrs: *const *const u8, up_qs_ptrs: *const *const u8,
    input: *const f32, output: *mut f32,
    rows_per_batch: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
        gate_d_ptrs, gate_dmin_ptrs, gate_scales_ptrs, gate_qs_ptrs,
        up_d_ptrs, up_dmin_ptrs, up_scales_ptrs, up_qs_ptrs,
        input, output, rows_per_batch, ncols, n_batch, m) }
}





        /// Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
        /// Extra thread at index `rows` computes scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(gate_scales: *const u8, gate_values: *const u8, up_scales: *const u8, up_values: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(gate_scales, gate_values, up_scales, up_values, input, output, gate_inp_shexp, scalar, rows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(gate_scales, gate_values, up_scales, up_values, input, output, gate_inp_shexp, scalar, rows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
        /// Extra thread at index `rows` computes scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(gate_ql: *const u8, gate_qh: *const u8, gate_scales: *const u8, gate_d: *const u8, up_ql: *const u8, up_qh: *const u8, up_scales: *const u8, up_d: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(gate_ql, gate_qh, gate_scales, gate_d, up_ql, up_qh, up_scales, up_d, input, output, gate_inp_shexp, scalar, rows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(gate_ql, gate_qh, gate_scales, gate_d, up_ql, up_qh, up_scales, up_d, input, output, gate_inp_shexp, scalar, rows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid for shared expert (bf16 input).
        /// Extra thread at index `rows` computes scalar[0] = sigmoid(dot(gate_inp_shexp, input)).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, input, output, gate_inp_shexp, scalar, rows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, input, output, gate_inp_shexp, scalar, rows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q8_0 SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(down_scales: *const u8, down_values: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(down_scales, down_values, input, accum_bf16, scalar, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(down_scales, down_values, input, accum_bf16, scalar, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16", "u8,f32", "u16", &shape, t0, dur);
    rc
}

        /// Q6_K SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(down_ql: *const u8, down_qh: *const u8, down_scales: *const u8, down_d: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(down_ql, down_qh, down_scales, down_d, input, accum_bf16, scalar, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(down_ql, down_qh, down_scales, down_d, input, accum_bf16, scalar, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16", "u8,f32", "u16", &shape, t0, dur);
    rc
}

        /// Q4_K SOA down + scaled_accum_bf16 for shared expert (f32 input, bf16 accum).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(down_d: *const u8, down_dmin: *const u8, down_scales: *const u8, down_qs: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(down_d, down_dmin, down_scales, down_qs, input, accum_bf16, scalar, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(down_d, down_dmin, down_scales, down_qs, input, accum_bf16, scalar, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16", "u8,f32", "u16", &shape, t0, dur);
    rc
}

        /// Q8_0 SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
        /// input [m, ncols] bf16, output [m, rows] f32, scalar [m] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(gate_scales: *const u8, gate_values: *const u8, up_scales: *const u8, up_values: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(gate_scales, gate_values, up_scales, up_values, input, output, gate_inp_shexp, scalar, rows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(gate_scales, gate_values, up_scales, up_values, input, output, gate_inp_shexp, scalar, rows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q6_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
        /// input [m, ncols] bf16, output [m, rows] f32, scalar [m] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(gate_ql: *const u8, gate_qh: *const u8, gate_scales: *const u8, gate_d: *const u8, up_ql: *const u8, up_qh: *const u8, up_scales: *const u8, up_d: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(gate_ql, gate_qh, gate_scales, gate_d, up_ql, up_qh, up_scales, up_d, input, output, gate_inp_shexp, scalar, rows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(gate_ql, gate_qh, gate_scales, gate_d, up_ql, up_qh, up_scales, up_d, input, output, gate_inp_shexp, scalar, rows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q4_K SOA fused gate+up+SwiGLU + dot_sigmoid, multi-M (bf16 input).
        /// input [m, ncols] bf16, output [m, rows] f32, scalar [m] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, input: *const u16, output: *mut f32, gate_inp_shexp: *const f32, scalar: *mut f32, rows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, input, output, gate_inp_shexp, scalar, rows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, input, output, gate_inp_shexp, scalar, rows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m", "u8,u16,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q8_0 SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
        /// input [m, ncols] f32, accum_bf16 [m, nrows] bf16, scalar [m] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(down_scales: *const u8, down_values: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(down_scales, down_values, input, accum_bf16, scalar, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(down_scales, down_values, input, accum_bf16, scalar, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m", "u8,f32", "u16", &shape, t0, dur);
    rc
}

        /// Q6_K SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
        /// input [m, ncols] f32, accum_bf16 [m, nrows] bf16, scalar [m] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(down_ql: *const u8, down_qh: *const u8, down_scales: *const u8, down_d: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(down_ql, down_qh, down_scales, down_d, input, accum_bf16, scalar, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(down_ql, down_qh, down_scales, down_d, input, accum_bf16, scalar, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m", "u8,f32", "u16", &shape, t0, dur);
    rc
}

        /// Q4_K SOA down + scaled_accum_bf16, multi-M (f32 input, bf16 accum).
        /// input [m, ncols] f32, accum_bf16 [m, nrows] bf16, scalar [m] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(down_d: *const u8, down_dmin: *const u8, down_scales: *const u8, down_qs: *const u8, input: *const f32, accum_bf16: *mut u16, scalar: *const f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(down_d, down_dmin, down_scales, down_qs, input, accum_bf16, scalar, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(down_d, down_dmin, down_scales, down_qs, input, accum_bf16, scalar, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m", "u8,f32", "u16", &shape, t0, dur);
    rc
}

        /// Q4_K SOA batched down-projection for MoE routed experts (per-batch input).
        /// SOA inputs from Q4kSoaExperts: d(fp16), dmin(fp16), scales(u8[12]), qs(u8[128]).
        /// input_base [n_batch, ncols] f32, output_base [n_batch * nrows] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(d_base: *const u8, dmin_base: *const u8, scales_base: *const u8, qs_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(d_base, dmin_base, scales_base, qs_base, expert_indices, input_base, output_base, nrows, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(d_base, dmin_base, scales_base, qs_base, expert_indices, input_base, output_base, nrows, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Scattered Q4_K down: per-expert pointer arrays, same compute as _batched_perbatch.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(
    d_ptrs: *const *const u8, dmin_ptrs: *const *const u8,
    scales_ptrs: *const *const u8, qs_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(
        d_ptrs, dmin_ptrs, scales_ptrs, qs_ptrs, input_base, output_base, nrows, ncols, n_batch) }
}

/// Scattered Q6_K down.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(
    ql_ptrs: *const *const u8, qh_ptrs: *const *const u8,
    scales_ptrs: *const *const u8, d_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(
        ql_ptrs, qh_ptrs, scales_ptrs, d_ptrs, input_base, output_base, nrows, ncols, n_batch) }
}

/// Scattered Q8_0 down.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(
    scales_ptrs: *const *const u8, values_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(
        scales_ptrs, values_ptrs, input_base, output_base, nrows, ncols, n_batch) }
}

/// Scattered Q5_K down.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(
    d_ptrs: *const *const u8, dmin_ptrs: *const *const u8,
    scales_ptrs: *const *const u8, qh_ptrs: *const *const u8,
    qs_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(
        d_ptrs, dmin_ptrs, scales_ptrs, qh_ptrs, qs_ptrs, input_base, output_base, nrows, ncols, n_batch) }
}

// --- Multi-M scattered wrapper functions (no tracing — MTP verify batching) ---

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered_m(
    d_ptrs: *const *const u8, dmin_ptrs: *const *const u8,
    scales_ptrs: *const *const u8, qs_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered_m(
        d_ptrs, dmin_ptrs, scales_ptrs, qs_ptrs, input_base, output_base, nrows, ncols, n_batch, m) }
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
    ql_ptrs: *const *const u8, qh_ptrs: *const *const u8,
    scales_ptrs: *const *const u8, d_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
        ql_ptrs, qh_ptrs, scales_ptrs, d_ptrs, input_base, output_base, nrows, ncols, n_batch, m) }
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m(
    scales_ptrs: *const *const u8, values_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m(
        scales_ptrs, values_ptrs, input_base, output_base, nrows, ncols, n_batch, m) }
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
    d_ptrs: *const *const u8, dmin_ptrs: *const *const u8,
    scales_ptrs: *const *const u8, qh_ptrs: *const *const u8,
    qs_ptrs: *const *const u8,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
        d_ptrs, dmin_ptrs, scales_ptrs, qh_ptrs, qs_ptrs, input_base, output_base, nrows, ncols, n_batch, m) }
}






/// Scattered per-expert weighted bf16-accumulate (SSD-offload gap #1 fix).
/// Baseline's per-expert-round-then-bf16-accumulate
/// schedule. Zeroes `accum_bf16` then accumulates all n_batch experts.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_moe_scattered_weighted_accum_bf16(
    expert_down_base: *const f32, expert_weights: *const f32,
    accum_bf16: *mut u16, hidden_size: i32, n_batch: i32,
) -> i32 {
    unsafe { raw::laiath_moe_scattered_weighted_accum_bf16(
        expert_down_base, expert_weights, accum_bf16, hidden_size, n_batch) }
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_moe_scattered_weighted_accum_bf16_m(
    expert_down_base: *const f32, expert_weights: *const f32,
    accum_bf16: *mut u16, hidden_size: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_moe_scattered_weighted_accum_bf16_m(
        expert_down_base, expert_weights, accum_bf16, hidden_size, n_batch, m) }
}

/// Q5_K SOA batched down-projection for MoE routed experts (per-batch input, device expert ids).
/// SOA inputs from `Q5kSoaExperts` (d, dmin, scales, qh, qs); `expert_indices[n_batch]`,
/// `input_base [n_batch, ncols]` f32, `output_base [n_batch * nrows]` f32.
/// Existing entry considered: the `_scattered` Q5_K variant needs host-built per-expert pointer arrays,
/// i.e. a host read of the device top-k per layer; rejected for the E1 route whose top-k stays on the device.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(d_base: *const u8, dmin_base: *const u8, scales_base: *const u8, qh_base: *const u8, qs_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(d_base, dmin_base, scales_base, qh_base, qs_base, expert_indices, input_base, output_base, nrows, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(d_base, dmin_base, scales_base, qh_base, qs_base, expert_indices, input_base, output_base, nrows, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

        /// Q6_K SOA batched down-projection for MoE routed experts (per-batch input).
        /// SOA inputs from Q6kSoaExperts: ql(u8[128]), qh(u8[64]), scales(i8[16]), d(fp16).
        /// input_base [n_batch, ncols] f32, output_base [n_batch * nrows] f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(ql_base: *const u8, qh_base: *const u8, scales_base: *const u8, d_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(ql_base, qh_base, scales_base, d_base, expert_indices, input_base, output_base, nrows, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch(ql_base, qh_base, scales_base, d_base, expert_indices, input_base, output_base, nrows, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Q5_1 SOA batched down-projection for Gemma 4 MoE routed experts.
/// See raw decl above. Per-element dequant: `q5 = qs_lo | (qh_bit << 4)`,
/// `weight = q5 * d + m`. Used by Gemma 4 26B-A4B layers 0..28.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
    d_base: *const u8, m_base: *const u8,
    qh_base: *const u8, qs_base: *const u8,
    expert_indices: *const i32,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
                d_base, m_base, qh_base, qs_base,
                expert_indices, input_base, output_base, nrows, ncols, n_batch,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
            d_base, m_base, qh_base, qs_base,
            expert_indices, input_base, output_base, nrows, ncols, n_batch,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Q8_0 SOA batched-perbatch matvec — Rust-side wrapper around the FFI
/// `laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch`. Mirrors the
/// Q5_1 wrapper above. Each of `n_batch` rows reads `expert_indices[i]`
/// to choose its expert.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
    scales: *const u8, values: *const u8,
    expert_indices: *const i32,
    input: *const f32, output: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
                scales, values, expert_indices, input, output, nrows, ncols, n_batch,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
            scales, values, expert_indices, input, output, nrows, ncols, n_batch,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Q5_1 chunked GGEMV — single launch over `chunks[c] = (eid, t0, m)`.
/// Mirrors `laiath_esimd_ggemv_q4_k_soa_bf16io_chunked` but for Q5_1
/// (no super-block). Used by Gemma 4 down projection layers 0..28.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_q5_1_soa_chunked_bf16io(
    chunks_i32: *const i32, num_chunks: i32,
    d: *const u8, m: *const u8,
    qh: *const u8, qs: *const u8,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_q5_1_soa_chunked_bf16io(
                chunks_i32, num_chunks, d, m, qh, qs, input, output, nrows, ncols)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_q5_1_soa_chunked_bf16io(
            chunks_i32, num_chunks, d, m, qh, qs, input, output, nrows, ncols)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_q5_1_soa_chunked_bf16io", "i32,u8,u16", "u16", &shape, t0, dur);
    rc
}

/// Q8_0 chunked GGEMV — single launch over `chunks[c] = (eid, t0, m)`.
/// Used by Gemma 4 down projection layer 29 (Q8_0 fallback).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_q8_0_soa_chunked_bf16io(
    chunks_i32: *const i32, num_chunks: i32,
    scales: *const u8, values: *const u8,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_q8_0_soa_chunked_bf16io(
                chunks_i32, num_chunks, scales, values, input, output, nrows, ncols)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_q8_0_soa_chunked_bf16io(
            chunks_i32, num_chunks, scales, values, input, output, nrows, ncols)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_q8_0_soa_chunked_bf16io", "i32,u8,u16", "u16", &shape, t0, dur);
    rc
}

/// Routed-expert decode gate+up+SwiGLU over `m` tokens x `n_used` experts,
/// AoS K-quant (`dtype` 11 = Q3_K, 12 = Q4_K), GGUF block layout (no repack).
/// `expert_ids`: device i32 `[m * n_used]` (slot = t * n_used + j);
/// expert `e` row `r` starts at `base + e * stride + r * (ncols / 256) * block_bytes`;
/// `input` f32 `[m, ncols]`; `output` f32 `[m * n_used, rows_per_batch]`.
/// An id outside `[0, n_experts)` writes 0. Returns -4 on unsupported dtype / ncols % 256 != 0.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
    gate_base: *const u8, up_base: *const u8, expert_ids: *const i32,
    gate_stride: i64, up_stride: i64, n_experts: i32,
    input: *const f32, output: *mut f32,
    rows_per_batch: i32, ncols: i32, n_used: i32, m: i32, dtype: i32,
) -> i32 {
    let call = || unsafe { raw::laiath_esimd_moe_gate_up_swiglu_kq_aos_m(
        gate_base, up_base, expert_ids, gate_stride, up_stride, n_experts,
        input, output, rows_per_batch, ncols, n_used, m, dtype) };
    if !crate::trace::enabled() { return call(); }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} rows={rows_per_batch} ncols={ncols} n_used={n_used} m={m}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_kq_aos_m", "kq,f32", "f32", &shape, t0, dur);
    rc
}

/// Routed-expert decode down projection, AoS K-quant (`dtype` 11 / 12).
/// `expert_ids` device i32 `[n_batch]` (n_batch = m * n_used slots);
/// `input_base` f32 `[n_batch, ncols]`; `output_base` f32 `[n_batch, nrows]`
/// (the `expert_down_base` layout of `laiath_moe_scattered_weighted_accum_bf16_m`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
    weight_base: *const u8, expert_ids: *const i32, weight_stride: i64, n_experts: i32,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, dtype: i32,
) -> i32 {
    let call = || unsafe { raw::laiath_esimd_dequant_matvec_kq_aos_batched_perbatch(
        weight_base, expert_ids, weight_stride, n_experts, input_base, output_base,
        nrows, ncols, n_batch, dtype) };
    if !crate::trace::enabled() { return call(); }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} nrows={nrows} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_dequant_matvec_kq_aos_batched_perbatch", "kq,f32", "f32", &shape, t0, dur);
    rc
}

macro_rules! moe_byid_wrappers {
    ($mv:ident, $ch:ident, $tag:literal) => {
        /// MoE matvec by expert id: output f32 `[n_pairs, nrows]`, pair p uses
        /// `expert_ids[p]` and input row `p / in_div`; `scale` nullable f32 `[n_experts]`.
        /// Returns the kernel code unchanged (-4 unsupported, -3 SYCL exception).
        #[cfg(feature = "sycl")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $mv(
            weight_base: *const u8, expert_ids: *const i32, expert_stride: i64, n_experts: i32,
            scale: *const f32, input: *const f32, in_div: i32, output: *mut f32,
            nrows: i32, ncols: i32, n_pairs: i32, dtype: i32,
        ) -> i32 {
            let call = || unsafe { raw::$mv(
                weight_base, expert_ids, expert_stride, n_experts, scale, input, in_div,
                output, nrows, ncols, n_pairs, dtype) };
            if !crate::trace::enabled() { return call(); }
            let t0 = crate::trace::now_ns();
            let rc = call();
            crate::trace::sync_if_enabled();
            let dur = crate::trace::now_ns() - t0;
            let shape = format!("dtype={dtype} nrows={nrows} ncols={ncols} n_pairs={n_pairs} in_div={in_div}");
            crate::trace::record(stringify!($mv), $tag, "f32", &shape, t0, dur);
            rc
        }

        /// MoE prefill grouped GEMM by chunks `(eid, t0, nt)` i32 `[num_chunks, 3]`, bf16 I/O;
        /// `scale` nullable f32 `[n_experts]`. Returns the kernel code unchanged.
        #[cfg(feature = "sycl")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $ch(
            chunks_i32: *const i32, num_chunks: i32,
            weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32,
            input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32,
        ) -> i32 {
            let call = || unsafe { raw::$ch(
                chunks_i32, num_chunks, weight_base, expert_stride, n_experts, scale,
                input, output, nrows, ncols, dtype) };
            if !crate::trace::enabled() { return call(); }
            let t0 = crate::trace::now_ns();
            let rc = call();
            crate::trace::sync_if_enabled();
            let dur = crate::trace::now_ns() - t0;
            let shape = format!("dtype={dtype} num_chunks={num_chunks} nrows={nrows} ncols={ncols}");
            crate::trace::record(stringify!($ch), $tag, "u16", &shape, t0, dur);
            rc
        }
    };
}

moe_byid_wrappers!(laiath_esimd_moe_fp4_matvec_byid, laiath_esimd_moe_fp4_chunked_bf16io, "i32,fp4,f32");
moe_byid_wrappers!(laiath_esimd_moe_q5k_q80_matvec_byid, laiath_esimd_moe_q5k_q80_chunked_bf16io, "i32,q5k_q80,f32");

/// Inkling-2-mini prefill NVFP4 chunked grouped GEMM by chunks `(eid, t0, nt)` i32
/// `[num_chunks, 3]`, bf16 I/O; same contract as `laiath_esimd_moe_fp4_chunked_bf16io`.
/// Returns the kernel code unchanged.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fp4_chunked_prefill_bf16io(
    chunks_i32: *const i32, num_chunks: i32,
    weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32,
    input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32,
) -> i32 {
    let call = || unsafe { raw::laiath_moe_fp4_chunked_prefill_bf16io(
        chunks_i32, num_chunks, weight_base, expert_stride, n_experts, scale,
        input, output, nrows, ncols, dtype) };
    if !crate::trace::enabled() { return call(); }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} num_chunks={num_chunks} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_moe_fp4_chunked_prefill_bf16io", "i32,fp4,f32", "u16", &shape, t0, dur);
    rc
}

/// Decode / verify NVFP4 chunked grouped GEMM (LGRF DLL), same contract as
/// `laiath_moe_fp4_chunked_prefill_bf16io`; `in_rows` (grouped token rows of the call) only picks
/// the launch shape, the output is identical for any value. Returns the kernel code unchanged.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fp4_chunked_decode_bf16io_lgrf(
    chunks_i32: *const i32, num_chunks: i32,
    weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32,
    input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32, in_rows: i32,
) -> i32 {
    let call = || unsafe { raw::laiath_moe_fp4_chunked_decode_bf16io_lgrf(
        chunks_i32, num_chunks, weight_base, expert_stride, n_experts, scale,
        input, output, nrows, ncols, dtype, in_rows) };
    if !crate::trace::enabled() { return call(); }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("dtype={dtype} num_chunks={num_chunks} nrows={nrows} ncols={ncols} in_rows={in_rows}");
    crate::trace::record("laiath_moe_fp4_chunked_decode_bf16io_lgrf", "i32,fp4,f32", "u16", &shape, t0, dur);
    rc
}

/// NVFP4 chunked grouped GEMM route: `in_rows <= 8 * num_chunks` (decode / verify) runs the
/// LGRF decode entry, anything else (prefill) the main-DLL prefill entry. Both compute the same
/// bytes (R2R test `r2r_inkling2_fp4_chunked_decode_lgrf`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fp4_chunked_bf16io_route(
    chunks_i32: *const i32, num_chunks: i32,
    weight_base: *const u8, expert_stride: i64, n_experts: i32, scale: *const f32,
    input: *const u16, output: *mut u16, nrows: i32, ncols: i32, dtype: i32, in_rows: i32,
) -> i32 {
    if (in_rows as i64) <= 8 * (num_chunks as i64) {
        unsafe { laiath_moe_fp4_chunked_decode_bf16io_lgrf(chunks_i32, num_chunks, weight_base,
            expert_stride, n_experts, scale, input, output, nrows, ncols, dtype, in_rows) }
    } else {
        unsafe { laiath_moe_fp4_chunked_prefill_bf16io(chunks_i32, num_chunks, weight_base,
            expert_stride, n_experts, scale, input, output, nrows, ncols, dtype) }
    }
}

/// Dense Q3_K AoS matvec (QUANT_KERNELS `matvec` slot): weight `[nrows, ncols/256]`
/// blocks of 110 B, input f32 `[ncols]`, output f32 `[nrows]`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_dequant_matvec_q3_k(
    weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    unsafe { raw::laiath_dequant_matvec_q3_k(weight, input, output, nrows, ncols) }
}

/// Dense PTQ1_0 (dtype 143) matvec (QUANT_KERNELS `matvec` slot): weight
/// `[nrows, ncols/128]` blocks of 28 B (on-disk, no repack), input f32 `[ncols]`,
/// output f32 `[nrows]`. Returns -2 when `packed` is not 4-B aligned
/// or `input` is not 16-B aligned.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_ptq1_0(
    packed: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_ptq1_0(packed, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_ptq1_0(packed, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_ptq1_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// PTQ1_0 matvec forced onto the XVE (non-DPAS) path, regardless of
/// `LAIATH_PTQ1_0_GEMV_DPAS`. Reference entry for DPAS-vs-XVE agreement tests.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_ptq1_0_xve(
    packed: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_ptq1_0_xve(packed, input, output, nrows, ncols) }
}

/// PTQ1_0 (dtype 143) embedding row gather (C-K143G): dequantises table rows
/// `ids[0..n_ids)` (device u32 ids) into `out` `[n_ids, ncols]` f32, bit-identical to the
/// host `ptq1_0::dequant_row`, BEFORE any Hadamard rotation. Async on the in-order queue.
/// Requires `ncols % 128 == 0`, `packed`/`ids` 4-B aligned, `out` 16-B aligned and every
/// id < vocab (not checked). Returns 0 ok, -1 bad shape, -2 null/misaligned, -3..-5 exception.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_embed_gather_ptq1_0(
    packed: *const u8, ids: *const u32, n_ids: i32, ncols: i32, out: *mut f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_embed_gather_ptq1_0(packed, ids, n_ids, ncols, out) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_embed_gather_ptq1_0(packed, ids, n_ids, ncols, out) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_ids={n_ids} ncols={ncols}");
    crate::trace::record("laiath_esimd_embed_gather_ptq1_0", "u8,u32", "f32", &shape, t0, dur);
    rc
}

/// PTQ1_0 multi-row matvec K1m (C-K143M): `input` is `[m, ncols]` f32, `output`
/// `[m, nrows]` f32, `m` in 1..=64 (-1 otherwise). Row `i` of `output` is
/// bit-identical to `laiath_esimd_dequant_matvec_ptq1_0` on input row `i`
/// (same arm per shape and `LAIATH_PTQ1_0_GEMV_DPAS`), with one launch.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_dequant_matvec_ptq1_0_m(
    packed: *const u8, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_ptq1_0_m(packed, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_ptq1_0_m(packed, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_ptq1_0_m", "u8,f32", "f32", &shape, t0, dur);
    rc
}

// @laiath-trace-END

// ---------------------------------------------------------------------------
// Quantization format enum
// ---------------------------------------------------------------------------

/// Supported quantization formats for kernel dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum QuantFormat {
    F16,
    Q8_0,
    Q4_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl QuantFormat {
    /// Block size (weights per block).
    pub fn block_size(&self) -> usize {
        match self {
            Self::F16 => 1,
            Self::Q8_0 => 32,
            Self::Q4_0 => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(&self) -> usize {
        match self {
            Self::F16 => 2,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    #[error("kernel launch failed with error code {0}")]
    LaunchFailed(i32),

    #[error("unsupported quantization format: {0:?}")]
    UnsupportedFormat(QuantFormat),

    #[error("dimension mismatch: ncols ({ncols}) not divisible by block_size ({block_size})")]
    DimensionMismatch { ncols: usize, block_size: usize },
}

// ---------------------------------------------------------------------------
// Safe dispatch wrapper
// ---------------------------------------------------------------------------

/// Dispatch dequant-matvec to the appropriate SYCL kernel.
///
/// # Safety
///
/// - GPU must be initialized via `GpuDevice::init()`
/// - `weight`, `input`, `output` must be valid device memory pointers
/// - Dimensions must match allocated memory sizes
#[cfg(feature = "sycl")]
pub unsafe fn dispatch_dequant_matvec(
    format: QuantFormat,
    weight: *const u8,
    input: *const f32,
    output: *mut f32,
    nrows: usize,
    ncols: usize,
) -> Result<(), KernelError> {
    if ncols % format.block_size() != 0 {
        return Err(KernelError::DimensionMismatch {
            ncols,
            block_size: format.block_size(),
        });
    }

    let ret = match format {
        QuantFormat::Q8_0 => unsafe {
            laiath_dequant_matvec_q8_0(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q4_0 => unsafe {
            laiath_dequant_matvec_q4_0(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q4_K => unsafe {
            laiath_dequant_matvec_q4_k(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q5_K => unsafe {
            laiath_dequant_matvec_q5_k(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q6_K => unsafe {
            laiath_dequant_matvec_q6_k(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::F16 => return Err(KernelError::UnsupportedFormat(format)),
    };

    if ret != 0 {
        return Err(KernelError::LaunchFailed(ret));
    }
    Ok(())
}

/// T6-α: fused Q8_0 K+V bf16-in → f32-out matvec. One kernel launch covers
/// both K and V projections at FA attn_k/v decode time; per-call weight BW
/// is the same as two independent calls but launch overhead halves and the
/// shared input is only read from DRAM once across the fused WG grid.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
    k_scales: *const u8, k_values: *const u8,
    v_scales: *const u8, v_values: *const u8,
    input: *const u16,
    k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
        k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
        k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// Fused K/V (K=Q4_K, V=Q4_K) bf16-in → f32-out, seq=1. One launch; bit-exact
/// with two separate `_bf16in` calls (same seq=1 tiling + block-dot helpers).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
        k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
        input, k_out, v_out, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
        k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
        input, k_out, v_out, nrows, ncols) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// Fused K/V (K=Q4_K, V=Q6_K) bf16-in → f32-out, seq=1. One launch; bit-exact
/// with a Q4_K `_bf16in` K call + a Q6_K `_bf16in` V call (same tiling/helpers).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
        k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
        input, k_out, v_out, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
        k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
        input, k_out, v_out, nrows, ncols) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// FIX11: decode-order m-row fused K/V (K=Q8_0, V=Q8_0). One launch for m rows;
/// row r bit-equal to `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv` on row r
/// alone (same 1-row rung ladder and body). input [m, ncols], k_out/v_out
/// [m, nrows]. Any m >= 1 (FIX16-K lifted the 128-row bound); m <= 0 -> -1.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
    k_scales: *const u8, k_values: *const u8,
    v_scales: *const u8, v_values: *const u8,
    input: *const u16,
    k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
            k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
        k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

/// R2R: decode-order m-row Q8_0 GEMV, bf16 in [m, ncols] -> f32 out [m, nrows].
/// Row r bit-equal to `laiath_esimd_dequant_matvec_q8_0_soa_bf16in` on row r
/// (same 1-row rung ladder and body). m in [1,128]; returns -1 otherwise.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
    scales: *const u8, values: *const u8,
    input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
        scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
        scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// R2R: decode-order m-row Q8_0 GEMV, bf16 in [m, ncols] -> bf16 out [m, nrows].
/// Row r bit-equal to `laiath_esimd_dequant_matvec_q8_0_soa_bf16io` on row r.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
    scales: *const u8, values: *const u8,
    input: *const u16, output: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
        scales, values, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
        scales, values, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// K-M20: [`laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m`] and the f32 copy of its output in one
/// launch: `output` bf16 `[m, nrows]` (same bytes), `out_f32` `[m, nrows]` = that bf16 widened (the bytes of a
/// following `laiath_esimd_bf16_to_f32_copy(output, out_f32, m * nrows)`). `out_f32` must not overlap.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
    scales: *const u8, values: *const u8,
    input: *const u16, output: *mut u16, out_f32: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
            scales, values, input, output, out_f32, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
        scales, values, input, output, out_f32, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m", "u8,u16", "u16,f32",
        &format!("nrows={nrows} ncols={ncols} m={m}"), t0, dur);
    rc
}

/// FIX11: decode-order m-row fused K/V (K=Q4_K, V=Q4_K). Row r bit-equal to
/// `laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv` on row r. Any m >= 1 (FIX16-K).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
            k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
            input, k_out, v_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
        k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
        input, k_out, v_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

/// FIX11: decode-order m-row fused K/V (K=Q4_K, V=Q6_K). Row r bit-equal to
/// `laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv` on row r. Any m >= 1 (FIX16-K).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
            k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
            input, k_out, v_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
        k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
        input, k_out, v_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

/// Fused K/V (K=Q8_0, V=Q8_0) multi-M matvec, one launch. Bit-identical to
/// calling the SOA `quant_matvec_bf16in_kq_m` arm for K then V. m in [2,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
    k_scales: *const u8, k_values: *const u8,
    v_scales: *const u8, v_values: *const u8,
    input: *const u16,
    k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
        k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
        k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// Fused K/V (K=Q4_K, V=Q4_K) multi-M matvec, one launch. Bit-identical to
/// calling the SOA `quant_matvec_bf16in_kq_m` arm for K then V. m in [2,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
        k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
        input, k_out, v_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
        k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
        input, k_out, v_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

/// Fused K/V (K=Q4_K, V=Q6_K) multi-M matvec, one launch. Bit-identical to
/// calling the SOA `quant_matvec_bf16in_kq_m` arm for K then V. m in [2,15].
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
        k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
        input, k_out, v_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
        k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
        input, k_out, v_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    crate::trace::record("laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m", "", "", "m", t0, crate::trace::now_ns() - t0);
    rc
}

// ---------------------------------------------------------------------------
// ULT-sweep FFI wrappers — MoE Q5_K down, multi-M (additive only)
// ---------------------------------------------------------------------------
//
// Wrap the C++ sweep symbols `laiath_q5k_down_m_sweep_query` / `_m_sweep`
// (esimd_moe_batched.cpp). The Q4_K gate+up and single-M Q5_K down sweeps
// were removed: they had no production caller and their only test was removed.

#[cfg(feature = "sycl")]
mod sweep_raw {
    unsafe extern "C" {
        /// Query (variant, RPT) for an m-aware Q5_K down sweep config_id.
        /// 12 configs: variant 0=baseline _rpt, 1=v2-narrow, 2=v2-wide;
        /// rpt index 0..3 -> {4,8,16,32}. config_id = variant*4 + rpt_idx.
        pub fn laiath_q5k_down_m_sweep_query(
            config_id: i32, variant: *mut i32, rpt: *mut i32,
        ) -> i32;

        /// Run the m-aware Q5_K SOA perbatch-M (MoE down) kernel under the
        /// (variant, RPT) chosen by `config_id`. Multi-M (takes m).
        pub fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
            config_id: i32,
            d_base: *const u8, dmin_base: *const u8,
            scales_base: *const u8, qh_base: *const u8,
            qs_base: *const u8,
            expert_indices: *const i32,
            input_base: *const f32, output_base: *mut f32,
            nrows: i32, ncols: i32, n_batch: i32, m: i32,
        ) -> i32;
    }
}

/// Query (variant, RPT) for an m-aware Q5_K down sweep config_id.
#[cfg(feature = "sycl")]
pub fn q5k_down_m_sweep_query(config_id: i32) -> Option<(i32, i32)> {
    let mut variant: i32 = 0;
    let mut rpt: i32 = 0;
    let rc = unsafe { sweep_raw::laiath_q5k_down_m_sweep_query(config_id, &mut variant, &mut rpt) };
    if rc == 0 { Some((variant, rpt)) } else { None }
}

/// Launch the m-aware Q5_K SOA perbatch-M (MoE down) kernel for `config_id`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
    config_id: i32,
    d_base: *const u8, dmin_base: *const u8,
    scales_base: *const u8, qh_base: *const u8,
    qs_base: *const u8,
    expert_indices: *const i32,
    input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe {
        sweep_raw::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
            config_id,
            d_base, dmin_base, scales_base, qh_base, qs_base,
            expert_indices, input_base, output_base,
            nrows, ncols, n_batch, m,
        )
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this binary run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// FAIL (never skip) without a device.
    fn gpu_required(test: &str) -> GpuDevice {
        match GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                g
            }
            Err(e) => panic!("{test}: GPU init failed (cov tests never skip): {e:?}"),
        }
    }

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Random quant blocks; the f16 scale field(s) at `scale_offs` (byte offsets inside a block) are set
    /// to small finite values so the matvec stays finite.
    fn gen_weight(nblocks: usize, block_size: usize, scale_offs: &[usize], seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut w = vec![0u8; nblocks * block_size];
        for b in w.iter_mut() {
            *b = (xorshift(&mut s) >> 24) as u8;
        }
        for blk in 0..nblocks {
            for (i, &off) in scale_offs.iter().enumerate() {
                // f16 0.0625 (0x2C00) / 0.03125 (0x2800): little-endian
                let h: u16 = if i == 0 { 0x2C00 } else { 0x2800 };
                let p = blk * block_size + off;
                w[p] = (h & 0xFF) as u8;
                w[p + 1] = (h >> 8) as u8;
            }
        }
        w
    }

    fn gen_input(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| ((xorshift(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn assert_close(name: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{name}: len");
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let mut worst = 0.0f32;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{name}: row {i} not finite: {g}");
            worst = worst.max((g - w).abs());
        }
        assert!(worst <= 2e-3 * scale, "{name}: max abs err {worst} > {} (scale {scale})", 2e-3 * scale);
    }

    type Wrapper = unsafe fn(*const u8, *const f32, *mut f32, i32, i32) -> i32;

    fn run_case(
        gpu: &GpuDevice,
        name: &str,
        wrapper: Wrapper,
        reference: fn(&[u8], &[f32], &mut [f32], usize, usize),
        block_size: usize,
        block_elems: usize,
        scale_offs: &[usize],
        nrows: usize,
        ncols: usize,
    ) {
        let nblocks = nrows * (ncols / block_elems);
        let w = gen_weight(nblocks, block_size, scale_offs, 0x9E37_79B9_7F4A_7C15 ^ ncols as u64);
        let x = gen_input(ncols, 0x1234_5678_9ABC_DEF1);
        let mut want = vec![0f32; nrows];
        reference(&w, &x, &mut want, nrows, ncols);

        let dw = upload(gpu, &w);
        let dx = upload(gpu, &x);
        let dy = gpu.alloc::<f32>(nrows).expect("alloc out");
        let rc = unsafe { wrapper(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
        assert_eq!(rc, 0, "{name}: wrapper rc");
        gpu.sync();
        let mut got = vec![0f32; nrows];
        dy.copy_to_host(&mut got).expect("d2h");
        assert_close(name, &got, &want);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4k_m1_qkv_seg_supported_table() {
        assert!(super::q4k_m1_qkv_seg_supported(2048, 256, 2048));
        for (q, kv, n) in [(4096, 1024, 4096), (2048, 512, 2048), (4096, 256, 2048), (2048, 256, 4096), (0, 0, 0)] {
            assert!(!super::q4k_m1_qkv_seg_supported(q, kv, n), "{q}/{kv}x{n}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dequant_types_match_cpu() {
        use laiath_model::reference::dequant as r;
        let _serial = gpu_serial();
        let gpu = gpu_required("dequant_types_match_cpu");
        let nrows = 8;
        run_case(&gpu, "q8_0", laiath_dequant_matvec_q8_0, r::dequant_matvec_q8_0, 34, 32, &[0], nrows, 256);
        run_case(&gpu, "q4_k", laiath_dequant_matvec_q4_k, r::dequant_matvec_q4_k, 144, 256, &[0, 2], nrows, 512);
        run_case(&gpu, "q5_k", laiath_dequant_matvec_q5_k, r::dequant_matvec_q5_k, 176, 256, &[0, 2], nrows, 512);
        run_case(&gpu, "q6_k", laiath_dequant_matvec_q6_k, r::dequant_matvec_q6_k, 210, 256, &[208], nrows, 512);
        drop(gpu);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // wave-2 (WP18a, t148/t180): synthetic-input GPU tests for the dequant wrappers the V15 lcov showed cold.
    // Oracles: in-crate host references written here (layouts copied from a since-removed MoE sweep test and
    // tests/q5k_ggemv_dpas_and_scalar_ult.rs) or a value fixed by construction (rc, output overwritten).
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn gpu_required(test: &str) -> GpuDevice {
        GpuDevice::init().unwrap_or_else(|e| panic!("{test}: GPU init failed (cov tests never skip): {e:?}"))
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        *s
    }
    fn rnd_u8(s: &mut u64) -> u8 { (lcg(s) >> 33) as u8 }
    fn rnd_f(s: &mut u64) -> f32 { ((lcg(s) >> 40) as f32) / 16_777_216.0 }
    fn f16b(x: f32) -> [u8; 2] { half::f16::from_f32(x).to_bits().to_le_bytes() }
    fn f16v(b: &[u8], i: usize) -> f32 { half::f16::from_bits(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])).to_f32() }
    fn bf(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
    fn unbf(b: u16) -> f32 { half::bf16::from_bits(b).to_f32() }

    fn rnd_input(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| rnd_f(&mut s) * 2.0 - 1.0).collect()
    }
    /// bf16-round an input; returns (bf16 bits, the f32 values the kernel sees).
    fn to_bf16(x: &[f32]) -> (Vec<u16>, Vec<f32>) {
        let b: Vec<u16> = x.iter().map(|&v| bf(v)).collect();
        let r = b.iter().map(|&v| unbf(v)).collect();
        (b, r)
    }

    fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }
    /// f32 output buffer pre-filled with NaN: a finite read-back proves the kernel wrote it.
    fn out_f32(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> { up(gpu, &vec![f32::NAN; n]) }
    fn out_bf16(gpu: &GpuDevice, n: usize) -> DeviceBuffer<u16> { up(gpu, &vec![0x7FC0u16; n]) }
    fn rd_f32(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).expect("d2h");
        v
    }
    fn rd_bf16(b: &DeviceBuffer<u16>, n: usize) -> Vec<f32> {
        let mut v = vec![0u16; n];
        b.copy_to_host(&mut v).expect("d2h");
        v.into_iter().map(unbf).collect()
    }
    /// Device array of device pointers `base + off` (for the `*_ptrs` scattered kernels).
    fn ptr_array(gpu: &GpuDevice, base: &DeviceBuffer<u8>, offs: &[usize]) -> DeviceBuffer<u64> {
        let v: Vec<u64> = offs.iter().map(|&o| (base.as_ptr() as usize + o) as u64).collect();
        up(gpu, &v)
    }

    fn rel_rms(name: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len(), "{name}: len");
        let (mut se, mut sw) = (0f64, 0f64);
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{name}: element {i} not finite (kernel did not write it): {g}");
            se += ((g - w) as f64).powi(2);
            sw += (*w as f64).powi(2);
        }
        assert!(sw > 0.0, "{name}: reference is all zero");
        let r = (se / sw).sqrt() as f32;
        assert!(r <= tol, "{name}: rel_rms {r} > {tol}");
    }
    /// Value fixed by construction: every element overwritten (finite) and not all zero.
    fn written(name: &str, got: &[f32]) {
        assert!(!got.is_empty(), "{name}: empty");
        for (i, g) in got.iter().enumerate() {
            assert!(g.is_finite(), "{name}: element {i} not finite (kernel did not write it): {g}");
        }
        assert!(got.iter().any(|g| *g != 0.0), "{name}: output all zero");
    }

    // ---- Q4_K / Q5_K SOA fixtures and host references ----
    struct Q4k { d: Vec<u8>, dmin: Vec<u8>, sc: Vec<u8>, qs: Vec<u8> }
    fn q4k_gen(nblk: usize, seed: u64) -> Q4k {
        let mut s = seed;
        let mut w = Q4k { d: vec![], dmin: vec![], sc: vec![], qs: vec![] };
        for _ in 0..nblk {
            w.d.extend_from_slice(&f16b(0.002 + rnd_f(&mut s) * 0.002));
            w.dmin.extend_from_slice(&f16b(0.001 + rnd_f(&mut s) * 0.001));
            for _ in 0..12 { w.sc.push(rnd_u8(&mut s)); }
            for _ in 0..128 { w.qs.push(rnd_u8(&mut s)); }
        }
        w
    }
    struct Q5k { q4: Q4k, qh: Vec<u8> }
    fn q5k_gen(nblk: usize, seed: u64) -> Q5k {
        let q4 = q4k_gen(nblk, seed);
        let mut s = seed ^ 0x55AA_55AA;
        let qh = (0..nblk * 32).map(|_| rnd_u8(&mut s)).collect();
        Q5k { q4, qh }
    }
    struct Q4kDev { d: DeviceBuffer<u8>, dmin: DeviceBuffer<u8>, sc: DeviceBuffer<u8>, qs: DeviceBuffer<u8> }
    fn q4k_up(gpu: &GpuDevice, w: &Q4k) -> Q4kDev {
        Q4kDev { d: up(gpu, &w.d), dmin: up(gpu, &w.dmin), sc: up(gpu, &w.sc), qs: up(gpu, &w.qs) }
    }
    struct Q5kDev { d: DeviceBuffer<u8>, dmin: DeviceBuffer<u8>, sc: DeviceBuffer<u8>, qh: DeviceBuffer<u8>, qs: DeviceBuffer<u8> }
    fn q5k_up(gpu: &GpuDevice, w: &Q5k) -> Q5kDev {
        Q5kDev { d: up(gpu, &w.q4.d), dmin: up(gpu, &w.q4.dmin), sc: up(gpu, &w.q4.sc), qh: up(gpu, &w.qh), qs: up(gpu, &w.q4.qs) }
    }
    fn decode_scales(s: &[u8]) -> ([f32; 8], [f32; 8]) {
        let (mut sc, mut mn) = ([0f32; 8], [0f32; 8]);
        for j in 0..4 {
            sc[j] = (s[j] & 63) as f32;
            mn[j] = (s[j + 4] & 63) as f32;
        }
        for j in 4..8 {
            sc[j] = (((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4)) & 0xFF) as f32;
            mn[j] = (((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) & 0xFF) as f32;
        }
        (sc, mn)
    }
    /// One output row (`row_blk` = first block of the row) of the Q4_K SOA matvec, or Q5_K when `qh` is given.
    fn kq_row(w: &Q4k, qh: Option<&[u8]>, row_blk: usize, bpr: usize, x: &[f32]) -> f32 {
        let mut sum = 0f32;
        for b in 0..bpr {
            let blk = row_blk + b;
            let (d, dm) = (f16v(&w.d, blk), f16v(&w.dmin, blk));
            let (sc, mn) = decode_scales(&w.sc[blk * 12..blk * 12 + 12]);
            let qs = &w.qs[blk * 128..blk * 128 + 128];
            for c in 0..4usize {
                for l in 0..32usize {
                    let byte = qs[c * 32 + l];
                    let (mut lo, mut hi) = ((byte & 0x0F) as f32, (byte >> 4) as f32);
                    if let Some(qh) = qh {
                        let h = qh[blk * 32 + l];
                        lo += (((h >> (2 * c)) & 1) * 16) as f32;
                        hi += (((h >> (2 * c + 1)) & 1) * 16) as f32;
                    }
                    sum += (lo * d * sc[2 * c] - dm * mn[2 * c]) * x[b * 256 + 2 * c * 32 + l];
                    sum += (hi * d * sc[2 * c + 1] - dm * mn[2 * c + 1]) * x[b * 256 + (2 * c + 1) * 32 + l];
                }
            }
        }
        sum
    }
    fn q4_row(w: &Q4k, row_blk: usize, bpr: usize, x: &[f32]) -> f32 { kq_row(w, None, row_blk, bpr, x) }
    fn q5_row(w: &Q5k, row_blk: usize, bpr: usize, x: &[f32]) -> f32 { kq_row(&w.q4, Some(&w.qh), row_blk, bpr, x) }
    fn silu(g: f32) -> f32 { g / (1.0 + (-g).exp()) }

    // ---- Q6_K SOA (ql 128 B, qh 64 B, scales i8 x16, d f16 per block) ----
    struct Q6 { ql: Vec<u8>, qh: Vec<u8>, sc: Vec<u8>, d: Vec<u8> }
    fn q6_gen(nblk: usize, seed: u64) -> Q6 {
        let mut s = seed;
        let ql = (0..nblk * 128).map(|_| rnd_u8(&mut s)).collect();
        let qh = (0..nblk * 64).map(|_| rnd_u8(&mut s)).collect();
        let sc = (0..nblk * 16).map(|_| (rnd_u8(&mut s) % 32).wrapping_sub(16)).collect();
        let mut d = vec![];
        for _ in 0..nblk { d.extend_from_slice(&f16b(0.002)); }
        Q6 { ql, qh, sc, d }
    }

    // ---- Q8_0 SOA ----
    struct Q8 { sc: Vec<u8>, vl: Vec<u8> }
    fn q8_gen(nblk: usize, seed: u64) -> Q8 {
        let mut s = seed;
        let mut w = Q8 { sc: vec![], vl: vec![] };
        for _ in 0..nblk {
            w.sc.extend_from_slice(&f16b(0.004 + rnd_f(&mut s) * 0.004));
            for _ in 0..32 { w.vl.push(rnd_u8(&mut s)); }
        }
        w
    }
    fn q8_row(w: &Q8, row_blk: usize, bpr: usize, x: &[f32]) -> f32 {
        let mut sum = 0f32;
        for b in 0..bpr {
            let blk = row_blk + b;
            let d = f16v(&w.sc, blk);
            for l in 0..32 { sum += d * (w.vl[blk * 32 + l] as i8) as f32 * x[b * 32 + l]; }
        }
        sum
    }

    /// AOS blocks as the existing `cov_tests::run_case` builds them (reference = laiath_model::reference::dequant).
    fn gen_aos(nblocks: usize, bs: usize, scale_offs: &[usize], seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut w: Vec<u8> = (0..nblocks * bs).map(|_| rnd_u8(&mut s)).collect();
        for blk in 0..nblocks {
            for (i, &off) in scale_offs.iter().enumerate() {
                let h = f16b(if i == 0 { 0.0625 } else { 0.03125 });
                w[blk * bs + off] = h[0];
                w[blk * bs + off + 1] = h[1];
            }
        }
        w
    }

    #[test]
    fn wp18a_block_bytes_every_format() {
        let want = [
            (QuantFormat::F16, 2usize),
            (QuantFormat::Q8_0, 34),
            (QuantFormat::Q4_0, 18),
            (QuantFormat::Q4_K, 144),
            (QuantFormat::Q5_K, 176),
            (QuantFormat::Q6_K, 210),
        ];
        for (f, b) in want {
            assert_eq!(f.block_bytes(), b, "{f:?}");
        }
    }

    #[test]
    fn wp18a_sweep_queries_and_invalid_ids() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_sweep_queries_and_invalid_ids");
        let (variant, rpt) = q5k_down_m_sweep_query(0).expect("config 0 valid");
        assert!(variant >= 0 && rpt >= 1, "variant {variant} rpt {rpt}");
        assert_eq!(q5k_down_m_sweep_query(-1), None);
        // an invalid config id is rejected by construction (-1) before any weight is read
        let z = gpu.alloc::<u8>(64).expect("alloc");
        let zf = gpu.alloc::<f32>(64).expect("alloc");
        let zi = gpu.alloc::<i32>(4).expect("alloc");
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
                12, z.as_ptr(), z.as_ptr(), z.as_ptr(), z.as_ptr(), z.as_ptr(), zi.as_ptr(), zf.as_ptr(), zf.as_mut_ptr(), 4, 512, 1, 2)
        };
        assert_eq!(rc, -1);
        drop(gpu);
    }

    #[test]
    fn wp18a_dense_q5k_q8_0_and_q6k_batched_match_cpu() {
        use laiath_model::reference::dequant as r;
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_dense_q5k_q8_0_and_q6k_batched_match_cpu");
        type W = unsafe fn(*const u8, *const f32, *mut f32, i32, i32) -> i32;
        type Rf = fn(&[u8], &[f32], &mut [f32], usize, usize);
        let cases: [(&str, W, Rf, usize, usize, &[usize], usize); 2] = [
            ("q5_k", laiath_esimd_dequant_matvec_q5_k, r::dequant_matvec_q5_k, 176, 256, &[0, 2], 512),
            ("q8_0", laiath_esimd_dequant_matvec_q8_0, r::dequant_matvec_q8_0, 34, 32, &[0], 256),
        ];
        let nrows = 8usize;
        for (name, wrapper, reference, bs, be, offs, ncols) in cases {
            let w = gen_aos(nrows * (ncols / be), bs, offs, 0x1357 ^ ncols as u64);
            let x = rnd_input(ncols, 0x2468);
            let mut want = vec![0f32; nrows];
            reference(&w, &x, &mut want, nrows, ncols);
            let (dw, dx, dy) = (up(&gpu, &w), up(&gpu, &x), out_f32(&gpu, nrows));
            let rc = unsafe { wrapper(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "{name}: rc");
            gpu.sync();
            rel_rms(name, &rd_f32(&dy, nrows), &want, 2e-3);
        }
        // Q6_K batched (MoE down): expert-strided AOS weights, per-batch input rows
        let (e, rows, ncols, n_batch) = (3usize, 8usize, 512usize, 4usize);
        let bpr = ncols / 256;
        let stride = rows * bpr * 210;
        let w = gen_aos(e * rows * bpr, 210, &[208], 0x6B6B);
        let idx: Vec<i32> = vec![2, 0, 1, 2];
        let x = rnd_input(n_batch * ncols, 0x7C7C);
        let mut want = vec![0f32; n_batch * rows];
        for b in 0..n_batch {
            let ei = idx[b] as usize;
            r::dequant_matvec_q6_k(&w[ei * stride..(ei + 1) * stride], &x[b * ncols..(b + 1) * ncols], &mut want[b * rows..(b + 1) * rows], rows, ncols);
        }
        let (dw, di, dx, dy) = (up(&gpu, &w), up(&gpu, &idx), up(&gpu, &x), out_f32(&gpu, n_batch * rows));
        let rc = unsafe {
            laiath_dequant_matvec_q6_k_batched(dw.as_ptr(), di.as_ptr(), stride as i64, dx.as_ptr(), dy.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "q6_k_batched rc");
        gpu.sync();
        rel_rms("q6_k_batched", &rd_f32(&dy, n_batch * rows), &want, 2e-3);
        drop(gpu);
    }

    #[test]
    fn wp18a_q4k_soa_matvec_variants_match_cpu() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_q4k_soa_matvec_variants_match_cpu");
        let (nrows, ncols) = (16usize, 1024usize);
        let bpr = ncols / 256;
        let w = q4k_gen(nrows * bpr, 0xA11CE);
        let dw = q4k_up(&gpu, &w);
        let x = rnd_input(ncols, 0xB0B);
        // f32-in / f32-out AOS-parity clone
        let want: Vec<f32> = (0..nrows).map(|r| q4_row(&w, r * bpr, bpr, &x)).collect();
        let (dx, dy) = (up(&gpu, &x), out_f32(&gpu, nrows));
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_aosparity(dw.d.as_ptr(), dw.dmin.as_ptr(), dw.sc.as_ptr(), dw.qs.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "aosparity rc");
        gpu.sync();
        rel_rms("q4k_aosparity", &rd_f32(&dy, nrows), &want, 2e-3);
        // bf16-in / bf16-out
        let (xb, xr) = to_bf16(&x);
        let want: Vec<f32> = (0..nrows).map(|r| q4_row(&w, r * bpr, bpr, &xr)).collect();
        let (dxb, dyb) = (up(&gpu, &xb), out_bf16(&gpu, nrows));
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_bf16io(dw.d.as_ptr(), dw.dmin.as_ptr(), dw.sc.as_ptr(), dw.qs.as_ptr(), dxb.as_ptr(), dyb.as_mut_ptr(), nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "bf16io rc");
        gpu.sync();
        rel_rms("q4k_bf16io", &rd_bf16(&dyb, nrows), &want, 2e-2);
        // multi-M hoist (bf16 in, f32 out) and the fused alpha/beta pair (bf16 io)
        let m = 3usize;
        let xm = rnd_input(m * ncols, 0xC0DE);
        let (xmb, xmr) = to_bf16(&xm);
        let dxm = up(&gpu, &xmb);
        let want: Vec<f32> = (0..m * nrows).map(|i| q4_row(&w, (i % nrows) * bpr, bpr, &xmr[(i / nrows) * ncols..(i / nrows + 1) * ncols])).collect();
        let dyh = out_f32(&gpu, m * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist(dw.d.as_ptr(), dw.dmin.as_ptr(), dw.sc.as_ptr(), dw.qs.as_ptr(), dxm.as_ptr(), dyh.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
        };
        assert_eq!(rc, 0, "hoist rc");
        gpu.sync();
        rel_rms("q4k_m_hoist", &rd_f32(&dyh, m * nrows), &want, 5e-3);
        let wb = q4k_gen(nrows * bpr, 0xBEEF);
        let db = q4k_up(&gpu, &wb);
        let m2 = 2usize;
        let (x2b, x2r) = to_bf16(&xm[..m2 * ncols]);
        let dx2 = up(&gpu, &x2b);
        let (da, dbo) = (out_bf16(&gpu, m2 * nrows), out_bf16(&gpu, m2 * nrows));
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(
                dw.d.as_ptr(), dw.dmin.as_ptr(), dw.sc.as_ptr(), dw.qs.as_ptr(),
                db.d.as_ptr(), db.dmin.as_ptr(), db.sc.as_ptr(), db.qs.as_ptr(),
                dx2.as_ptr(), da.as_mut_ptr(), dbo.as_mut_ptr(), nrows as i32, ncols as i32, m2 as i32)
        };
        assert_eq!(rc, 0, "ab_m rc");
        gpu.sync();
        let xs = |i: usize| &x2r[(i / nrows) * ncols..(i / nrows + 1) * ncols];
        let wa: Vec<f32> = (0..m2 * nrows).map(|i| q4_row(&w, (i % nrows) * bpr, bpr, xs(i))).collect();
        let wbv: Vec<f32> = (0..m2 * nrows).map(|i| q4_row(&wb, (i % nrows) * bpr, bpr, xs(i))).collect();
        rel_rms("q4k_ab_alpha", &rd_bf16(&da, m2 * nrows), &wa, 2e-2);
        rel_rms("q4k_ab_beta", &rd_bf16(&dbo, m2 * nrows), &wbv, 2e-2);
        drop(gpu);
    }

    #[test]
    fn wp18a_q5k_and_q6k_soa_bf16io_and_chunked_ggemv() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_q5k_and_q6k_soa_bf16io_and_chunked_ggemv");
        let (nrows, ncols) = (16usize, 1024usize);
        let bpr = ncols / 256;
        // Q5_K multi-M bf16 io
        let w5 = q5k_gen(nrows * bpr, 0x5151);
        let d5 = q5k_up(&gpu, &w5);
        let m = 3usize;
        let (xb, xr) = to_bf16(&rnd_input(m * ncols, 0x77));
        let dx = up(&gpu, &xb);
        let dy = out_bf16(&gpu, m * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(d5.d.as_ptr(), d5.dmin.as_ptr(), d5.sc.as_ptr(), d5.qh.as_ptr(), d5.qs.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
        };
        assert_eq!(rc, 0, "q5k_bf16io_m rc");
        gpu.sync();
        let want: Vec<f32> = (0..m * nrows).map(|i| q5_row(&w5, (i % nrows) * bpr, bpr, &xr[(i / nrows) * ncols..(i / nrows + 1) * ncols])).collect();
        rel_rms("q5k_bf16io_m", &rd_bf16(&dy, m * nrows), &want, 2e-2);
        // Q6_K SOA single-M bf16 io: value fixed by construction (every output overwritten, non-zero)
        let w6 = q6_gen(nrows * bpr, 0x6666);
        let (dql, dqh, dsc, dd) = (up(&gpu, &w6.ql), up(&gpu, &w6.qh), up(&gpu, &w6.sc), up(&gpu, &w6.d));
        let dy6 = out_bf16(&gpu, nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q6_k_soa_bf16io(dql.as_ptr(), dqh.as_ptr(), dsc.as_ptr(), dd.as_ptr(), dx.as_ptr(), dy6.as_mut_ptr(), nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "q6k_soa_bf16io rc");
        gpu.sync();
        written("q6k_soa_bf16io", &rd_bf16(&dy6, nrows));
        // chunked GGEMV (expert-major weights [E][nrows][bpr]; chunk = (eid, t0, nt))
        let e = 2usize;
        let chunks: Vec<i32> = vec![1, 0, 2, 0, 2, 3];
        let total = 5usize;
        let dch = up(&gpu, &chunks);
        let (cb, cr) = to_bf16(&rnd_input(total * ncols, 0x99));
        let dcx = up(&gpu, &cb);
        let expert_of = |t: usize| if t < 2 { 1usize } else { 0 };
        let w4 = q4k_gen(e * nrows * bpr, 0x4444);
        let d4 = q4k_up(&gpu, &w4);
        let dy4 = out_bf16(&gpu, total * nrows);
        let rc = unsafe {
            laiath_esimd_ggemv_q4_k_soa_bf16io_chunked(dch.as_ptr(), 2, d4.d.as_ptr(), d4.dmin.as_ptr(), d4.sc.as_ptr(), d4.qs.as_ptr(), dcx.as_ptr(), dy4.as_mut_ptr(), nrows as i32, ncols as i32, 3)
        };
        assert_eq!(rc, 0, "q4k chunked rc");
        gpu.sync();
        let want: Vec<f32> = (0..total * nrows).map(|i| {
            let (t, r) = (i / nrows, i % nrows);
            q4_row(&w4, (expert_of(t) * nrows + r) * bpr, bpr, &cr[t * ncols..(t + 1) * ncols])
        }).collect();
        rel_rms("q4k_chunked", &rd_bf16(&dy4, total * nrows), &want, 2e-2);
        let w5c = q5k_gen(e * nrows * bpr, 0x5252);
        let d5c = q5k_up(&gpu, &w5c);
        let dy5 = out_bf16(&gpu, total * nrows);
        let rc = unsafe {
            laiath_esimd_ggemv_q5_k_soa_bf16io_chunked(dch.as_ptr(), 2, d5c.d.as_ptr(), d5c.dmin.as_ptr(), d5c.sc.as_ptr(), d5c.qh.as_ptr(), d5c.qs.as_ptr(), dcx.as_ptr(), dy5.as_mut_ptr(), nrows as i32, ncols as i32, 3)
        };
        assert_eq!(rc, 0, "q5k chunked rc");
        gpu.sync();
        let want: Vec<f32> = (0..total * nrows).map(|i| {
            let (t, r) = (i / nrows, i % nrows);
            q5_row(&w5c, (expert_of(t) * nrows + r) * bpr, bpr, &cr[t * ncols..(t + 1) * ncols])
        }).collect();
        rel_rms("q5k_chunked", &rd_bf16(&dy5, total * nrows), &want, 2e-2);
        drop(gpu);
    }

    #[test]
    fn wp18a_dpas_ggemm_chunked_q4k_and_q5_1() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_dpas_ggemm_chunked_q4k_and_q5_1");
        let (e, n, k, mtok) = (2usize, 32usize, 512usize, 5usize);
        let bpr = k / 256;
        let w = q4k_gen(e * n * bpr, 0xD9A5);
        let dw = q4k_up(&gpu, &w);
        let (xb, xr) = to_bf16(&rnd_input(mtok * k, 0xE5));
        let dx = up(&gpu, &xb);
        let chunk = up(&gpu, &[1i32, 0, mtok as i32]);
        let want: Vec<f32> = (0..mtok * n).map(|i| {
            let (t, r) = (i / n, i % n);
            q4_row(&w, (n + r) * bpr, bpr, &xr[t * k..(t + 1) * k])
        }).collect();
        let dy = out_bf16(&gpu, mtok * n);
        let rc = unsafe {
            laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf(chunk.as_ptr(), 1, dw.d.as_ptr(), dw.dmin.as_ptr(), dw.sc.as_ptr(), dw.qs.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), n as i32, k as i32)
        };
        assert_eq!(rc, 0, "dpas ws rc");
        gpu.sync();
        rel_rms("dpas_ws_lgrf", &rd_bf16(&dy, mtok * n), &want, 5e-2);
        // Q5_1 weight-stationary M-reuse: [E][N][K/32] blocks (d f16, m f16, qh 4 B, qs 16 B)
        let nb = e * n * (k / 32);
        let mut s = 0x51u64;
        let mut d51 = vec![];
        let mut m51 = vec![];
        for _ in 0..nb {
            d51.extend_from_slice(&f16b(0.002 + rnd_f(&mut s) * 0.002));
            m51.extend_from_slice(&f16b(0.001 + rnd_f(&mut s) * 0.001));
        }
        let qh51: Vec<u8> = (0..nb * 4).map(|_| rnd_u8(&mut s)).collect();
        let qs51: Vec<u8> = (0..nb * 16).map(|_| rnd_u8(&mut s)).collect();
        let (dd, dm, dqh, dqs) = (up(&gpu, &d51), up(&gpu, &m51), up(&gpu, &qh51), up(&gpu, &qs51));
        let dy = out_bf16(&gpu, mtok * n);
        let rc = unsafe {
            laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(chunk.as_ptr(), 1, dd.as_ptr(), dm.as_ptr(), dqh.as_ptr(), dqs.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), n as i32, k as i32)
        };
        assert_eq!(rc, 0, "q5_1 mreuse rc");
        gpu.sync();
        written("q5_1_mreuse", &rd_bf16(&dy, mtok * n));
        drop(gpu);
    }

    #[test]
    fn wp18a_moe_gate_up_fused_and_scattered() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_moe_gate_up_fused_and_scattered");
        let (e, rows, ncols, n_batch) = (4usize, 32usize, 2048usize, 4usize);
        let bpr = ncols / 256;
        let gate = q4k_gen(e * rows * bpr, 0x6A7E);
        let upw = q4k_gen(e * rows * bpr, 0x0B0B);
        let (dg, du) = (q4k_up(&gpu, &gate), q4k_up(&gpu, &upw));
        let idx: Vec<i32> = vec![2, 0, 3, 1];
        let di = up(&gpu, &idx);
        let (_, xr) = to_bf16(&rnd_input(ncols, 0x1E));
        let want: Vec<f32> = (0..n_batch * rows).map(|i| {
            let (b, r) = (i / rows, i % rows);
            let blk = (idx[b] as usize * rows + r) * bpr;
            silu(q4_row(&gate, blk, bpr, &xr)) * q4_row(&upw, blk, bpr, &xr)
        }).collect();
        // f32-in fused kernel: same activation vector, f32 values = the bf16-rounded ones
        let dxf = up(&gpu, &xr);
        let dy = out_f32(&gpu, n_batch * rows);
        let rc = unsafe {
            laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
                dg.d.as_ptr(), dg.dmin.as_ptr(), dg.sc.as_ptr(), dg.qs.as_ptr(),
                du.d.as_ptr(), du.dmin.as_ptr(), du.sc.as_ptr(), du.qs.as_ptr(),
                di.as_ptr(), dxf.as_ptr(), dy.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "fused rc");
        gpu.sync();
        rel_rms("moe_fused", &rd_f32(&dy, n_batch * rows), &want, 5e-3);
        // scattered: per-batch pointers into the same expert slices
        let off = |unit: usize| -> Vec<usize> { idx.iter().map(|&i| i as usize * rows * bpr * unit).collect() };
        let (gd, gdm, gsc, gqs) = (ptr_array(&gpu, &dg.d, &off(2)), ptr_array(&gpu, &dg.dmin, &off(2)), ptr_array(&gpu, &dg.sc, &off(12)), ptr_array(&gpu, &dg.qs, &off(128)));
        let (ud, udm, usc, uqs) = (ptr_array(&gpu, &du.d, &off(2)), ptr_array(&gpu, &du.dmin, &off(2)), ptr_array(&gpu, &du.sc, &off(12)), ptr_array(&gpu, &du.qs, &off(128)));
        let p = |b: &DeviceBuffer<u64>| b.as_ptr() as *const *const u8;
        let dy = out_f32(&gpu, n_batch * rows);
        let rc = unsafe {
            laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
                p(&gd), p(&gdm), p(&gsc), p(&gqs), p(&ud), p(&udm), p(&usc), p(&uqs),
                dxf.as_ptr(), dy.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "fused scattered rc");
        gpu.sync();
        rel_rms("moe_fused_scattered", &rd_f32(&dy, n_batch * rows), &want, 5e-3);
        drop(gpu);
    }

    #[test]
    fn wp18a_moe_down_sweeps_and_scattered_down() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_moe_down_sweeps_and_scattered_down");
        let (e, nrows, ncols, n_batch) = (4usize, 64usize, 512usize, 3usize);
        let bpr = ncols / 256;
        let idx: Vec<i32> = vec![2, 0, 3];
        let x = rnd_input(n_batch * ncols, 0xD0);
        let dx = up(&gpu, &x);
        // Q5_K per-batch multi-M sweep (config ids fixed by construction)
        let w5 = q5k_gen(e * nrows * bpr, 0x5E5E);
        let d5 = q5k_up(&gpu, &w5);
        let m = 2usize;
        let xm = rnd_input(m * n_batch * ncols, 0xD1);
        let dxm = up(&gpu, &xm);
        // The multi-M kernels read one expert index / pointer per (token, batch) slot
        // (`expert_indices[tok * n_batch + batch]`, `ptrs[slot]`): m * n_batch entries.
        let idxm: Vec<i32> = (0..m).flat_map(|_| idx.iter().copied()).collect();
        let dim = up(&gpu, &idxm);
        let rep_m = |o: Vec<usize>| -> Vec<usize> { (0..m).flat_map(|_| o.iter().copied()).collect() };
        for cfg in [0i32, 3, 4, 7, 8, 11] {
            let dy = out_f32(&gpu, m * n_batch * nrows);
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_m_sweep(
                    cfg, d5.d.as_ptr(), d5.dmin.as_ptr(), d5.sc.as_ptr(), d5.qh.as_ptr(), d5.qs.as_ptr(), dim.as_ptr(), dxm.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32, m as i32)
            };
            assert_eq!(rc, 0, "q5k perbatch m sweep cfg {cfg}");
            gpu.sync();
            written(&format!("q5k_perbatch_m_sweep_cfg{cfg}"), &rd_f32(&dy, m * n_batch * nrows));
        }
        // scattered per-batch down kernels (per-batch pointers into expert slices, per-batch input rows)
        let p = |b: &DeviceBuffer<u64>| b.as_ptr() as *const *const u8;
        let off = |unit: usize| -> Vec<usize> { idx.iter().map(|&i| i as usize * nrows * bpr * unit).collect() };
        let w4 = q4k_gen(e * nrows * bpr, 0x4D4D);
        let d4 = q4k_up(&gpu, &w4);
        let (pd, pdm, psc, pqs) = (ptr_array(&gpu, &d4.d, &off(2)), ptr_array(&gpu, &d4.dmin, &off(2)), ptr_array(&gpu, &d4.sc, &off(12)), ptr_array(&gpu, &d4.qs, &off(128)));
        let want4: Vec<f32> = (0..n_batch * nrows).map(|i| {
            let (b, r) = (i / nrows, i % nrows);
            q4_row(&w4, (idx[b] as usize * nrows + r) * bpr, bpr, &x[b * ncols..(b + 1) * ncols])
        }).collect();
        let dy = out_f32(&gpu, n_batch * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered(p(&pd), p(&pdm), p(&psc), p(&pqs), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "q4k scattered rc");
        gpu.sync();
        rel_rms("q4k_scattered", &rd_f32(&dy, n_batch * nrows), &want4, 2e-3);
        let (pdm_d, pdm_dm, pdm_sc, pdm_qs) = (ptr_array(&gpu, &d4.d, &rep_m(off(2))), ptr_array(&gpu, &d4.dmin, &rep_m(off(2))), ptr_array(&gpu, &d4.sc, &rep_m(off(12))), ptr_array(&gpu, &d4.qs, &rep_m(off(128))));
        let dy = out_f32(&gpu, m * n_batch * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_scattered_m(p(&pdm_d), p(&pdm_dm), p(&pdm_sc), p(&pdm_qs), dxm.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32, m as i32)
        };
        assert_eq!(rc, 0, "q4k scattered_m rc");
        gpu.sync();
        written("q4k_scattered_m", &rd_f32(&dy, m * n_batch * nrows));
        // Q5_K scattered (reference: same layout as the dense Q5_K SOA fixture)
        let (qd, qdm, qsc, qqh, qqs) = (
            ptr_array(&gpu, &d5.d, &off(2)), ptr_array(&gpu, &d5.dmin, &off(2)), ptr_array(&gpu, &d5.sc, &off(12)),
            ptr_array(&gpu, &d5.qh, &off(32)), ptr_array(&gpu, &d5.qs, &off(128)));
        let want5: Vec<f32> = (0..n_batch * nrows).map(|i| {
            let (b, r) = (i / nrows, i % nrows);
            q5_row(&w5, (idx[b] as usize * nrows + r) * bpr, bpr, &x[b * ncols..(b + 1) * ncols])
        }).collect();
        let dy = out_f32(&gpu, n_batch * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered(p(&qd), p(&qdm), p(&qsc), p(&qqh), p(&qqs), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "q5k scattered rc");
        gpu.sync();
        rel_rms("q5k_scattered", &rd_f32(&dy, n_batch * nrows), &want5, 2e-3);
        // Q6_K SOA scattered: value fixed by construction
        let w6 = q6_gen(e * nrows * bpr, 0x66);
        let (bql, bqh, bsc, bd) = (up(&gpu, &w6.ql), up(&gpu, &w6.qh), up(&gpu, &w6.sc), up(&gpu, &w6.d));
        let (pql, pqh, psc6, pd6) = (ptr_array(&gpu, &bql, &off(128)), ptr_array(&gpu, &bqh, &off(64)), ptr_array(&gpu, &bsc, &off(16)), ptr_array(&gpu, &bd, &off(2)));
        let dy = out_f32(&gpu, n_batch * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered(p(&pql), p(&pqh), p(&psc6), p(&pd6), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "q6k scattered rc");
        gpu.sync();
        written("q6k_scattered", &rd_f32(&dy, n_batch * nrows));
        // Q8_0 SOA scattered (reference: host SOA dot) and its multi-M form
        let bpr8 = ncols / 32;
        let w8 = q8_gen(e * nrows * bpr8, 0x88);
        let (b8s, b8v) = (up(&gpu, &w8.sc), up(&gpu, &w8.vl));
        let off8 = |unit: usize| -> Vec<usize> { idx.iter().map(|&i| i as usize * nrows * bpr8 * unit).collect() };
        let (p8s, p8v) = (ptr_array(&gpu, &b8s, &off8(2)), ptr_array(&gpu, &b8v, &off8(32)));
        let want8: Vec<f32> = (0..n_batch * nrows).map(|i| {
            let (b, r) = (i / nrows, i % nrows);
            q8_row(&w8, (idx[b] as usize * nrows + r) * bpr8, bpr8, &x[b * ncols..(b + 1) * ncols])
        }).collect();
        let dy = out_f32(&gpu, n_batch * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered(p(&p8s), p(&p8v), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "q8_0 scattered rc");
        gpu.sync();
        rel_rms("q8_0_scattered", &rd_f32(&dy, n_batch * nrows), &want8, 2e-3);
        let (p8s_m, p8v_m) = (ptr_array(&gpu, &b8s, &rep_m(off8(2))), ptr_array(&gpu, &b8v, &rep_m(off8(32))));
        let dy = out_f32(&gpu, m * n_batch * nrows);
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch_scattered_m(p(&p8s_m), p(&p8v_m), dxm.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32, n_batch as i32, m as i32)
        };
        assert_eq!(rc, 0, "q8_0 scattered_m rc");
        gpu.sync();
        written("q8_0_scattered_m", &rd_f32(&dy, m * n_batch * nrows));
        drop(gpu);
    }

    #[test]
    fn wp18a_moe_weighted_accum_and_shared_expert_kernels() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp18a_moe_weighted_accum_and_shared_expert_kernels");
        // weighted accumulate: each expert's f32 row is rounded to bf16, then weighted-summed; accum is zeroed first
        let (hidden, n_batch) = (512usize, 4usize);
        let down = rnd_input(n_batch * hidden, 0xAC);
        let wts: Vec<f32> = vec![0.4, 0.3, 0.2, 0.1];
        let want: Vec<f32> = (0..hidden).map(|j| {
            unbf(bf((0..n_batch).map(|i| wts[i] * unbf(bf(down[i * hidden + j]))).sum::<f32>()))
        }).collect();
        let (dd, dw) = (up(&gpu, &down), up(&gpu, &wts));
        let acc = up(&gpu, &vec![bf(7.0); hidden]);
        let rc = unsafe { laiath_moe_scattered_weighted_accum_bf16(dd.as_ptr(), dw.as_ptr(), acc.as_mut_ptr(), hidden as i32, n_batch as i32) };
        assert_eq!(rc, 0, "weighted accum rc");
        gpu.sync();
        let got = rd_bf16(&acc, hidden);
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-2 * w.abs() + 1e-3, "weighted accum j={j}: got {g} want {w} (the 7.0 prefill must be zeroed)");
        }
        // shared-expert gate+up+SwiGLU with dot-sigmoid scalar (Q8_0 SOA, bf16 in)
        let (rows, ncols) = (16usize, 512usize);
        let bpr8 = ncols / 32;
        let (xb, xr) = to_bf16(&rnd_input(ncols, 0x5E));
        let gw = q8_gen(rows * bpr8, 0x11);
        let uw = q8_gen(rows * bpr8, 0x22);
        let gate_inp: Vec<f32> = rnd_input(ncols, 0x33).iter().map(|v| v * 0.1).collect();
        let (gs, gv, us, uv) = (up(&gpu, &gw.sc), up(&gpu, &gw.vl), up(&gpu, &uw.sc), up(&gpu, &uw.vl));
        let (dx, dgi) = (up(&gpu, &xb), up(&gpu, &gate_inp));
        let (dy, dsc) = (out_f32(&gpu, rows), out_f32(&gpu, 1));
        let rc = unsafe {
            laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(gs.as_ptr(), gv.as_ptr(), us.as_ptr(), uv.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), dgi.as_ptr(), dsc.as_mut_ptr(), rows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "shexp gate_up rc");
        gpu.sync();
        let dot: f32 = gate_inp.iter().zip(&xr).map(|(a, b)| a * b).sum();
        let want_scalar = 1.0 / (1.0 + (-dot).exp());
        let got_scalar = rd_f32(&dsc, 1)[0];
        assert!((got_scalar - want_scalar).abs() <= 2e-3, "shexp scalar got {got_scalar} want {want_scalar}");
        let want: Vec<f32> = (0..rows).map(|r| silu(q8_row(&gw, r * bpr8, bpr8, &xr)) * q8_row(&uw, r * bpr8, bpr8, &xr)).collect();
        rel_rms("shexp_gate_up", &rd_f32(&dy, rows), &want, 5e-3);
        // shared-expert down + scaled accumulate (bf16 accum starts at zero, scalar 0.5)
        let nrows = 32usize;
        let xin = rnd_input(ncols, 0x44);
        let dxin = up(&gpu, &xin);
        let dscalar = up(&gpu, &[0.5f32]);
        let w8 = q8_gen(nrows * bpr8, 0x55);
        let (ds, dv) = (up(&gpu, &w8.sc), up(&gpu, &w8.vl));
        let acc = up(&gpu, &vec![0u16; nrows]);
        let rc = unsafe {
            laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(ds.as_ptr(), dv.as_ptr(), dxin.as_ptr(), acc.as_mut_ptr(), dscalar.as_ptr(), nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "shexp down q8_0 rc");
        gpu.sync();
        let want: Vec<f32> = (0..nrows).map(|r| 0.5 * q8_row(&w8, r * bpr8, bpr8, &xin)).collect();
        rel_rms("shexp_down_q8_0", &rd_bf16(&acc, nrows), &want, 3e-2);
        let bpr = ncols / 256;
        let w4 = q4k_gen(nrows * bpr, 0x66);
        let d4 = q4k_up(&gpu, &w4);
        let acc = up(&gpu, &vec![0u16; nrows]);
        let rc = unsafe {
            laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(d4.d.as_ptr(), d4.dmin.as_ptr(), d4.sc.as_ptr(), d4.qs.as_ptr(), dxin.as_ptr(), acc.as_mut_ptr(), dscalar.as_ptr(), nrows as i32, ncols as i32)
        };
        assert_eq!(rc, 0, "shexp down q4_k rc");
        gpu.sync();
        let want: Vec<f32> = (0..nrows).map(|r| 0.5 * q4_row(&w4, r * bpr, bpr, &xin)).collect();
        rel_rms("shexp_down_q4_k", &rd_bf16(&acc, nrows), &want, 3e-2);
        drop(gpu);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// df2-drafter: DFlash2 drafter m <= 8 Q4_K / Q6_K GEMV on XMX with exact operands
// (sycl/dgpu_esimd_df2_draft_gemv_dp.cpp). B = raw quant code as exact bf16 (16 + q / 64 + q), A = the bf16 rows,
// f32 accumulate; fixed-order K reduce; row r independent of the other rows and of m. Return 0 on success, < 0 when
// the shape is unsupported (caller falls back to the FMA kernels).
// ---------------------------------------------------------------------------------------------------------------
#[cfg(feature = "sycl")]
pub mod df2_dp {
    mod ffi {
        unsafe extern "C" {
            pub fn laiath_df2_gemv_q4k_dp_m(d: *const u8, dmin: *const u8, sc: *const u8, qs: *const u8, x: *const u16, out: *mut f32, n: i32, k: i32, m: i32) -> i32;
            pub fn laiath_df2_gemv_q6k_dp_m(ql: *const u8, qh: *const u8, sc: *const u8, d: *const u8, x: *const u16, out: *mut f32, n: i32, k: i32, m: i32) -> i32;
            pub fn laiath_df2_gemv_q4k_pair_dp_m(ad: *const u8, admin: *const u8, asc: *const u8, aqs: *const u8, bd: *const u8, bdmin: *const u8, bsc: *const u8, bqs: *const u8, x: *const u16, oa: *mut f32, ob: *mut f32, n: i32, k: i32, m: i32) -> i32;
            pub fn laiath_df2_gemv_q4k_q6k_pair_dp_m(ad: *const u8, admin: *const u8, asc: *const u8, aqs: *const u8, bql: *const u8, bqh: *const u8, bsc: *const u8, bd: *const u8, x: *const u16, oa: *mut f32, ob: *mut f32, n: i32, k: i32, m: i32) -> i32;
            pub fn laiath_df2_gemv_jt_dp_m(jobs: *const super::JtJob, njobs: i32, x: *const u16, k: i32, m: i32) -> i32;
            pub fn laiath_df2_gemv_q4k_swiglu_dp_m(gd: *const u8, gdmin: *const u8, gsc: *const u8, gqs: *const u8, ud: *const u8, udmin: *const u8, usc: *const u8, uqs: *const u8, x: *const u16, out_bf16: *mut u16, n: i32, k: i32, m: i32) -> i32;
        }
    }
    /// q4m_dec G4 job-table entry (C layout of `LaiathDf2JtJob`): kind 0 = pair (a Q4_K, b Q4_K / Q6_K by `b_is6`),
    /// kind 1 = one matrix `a` (Q4_K / Q6_K by `a_is6`). Q4_K ptrs [d, dmin, scales, qs], Q6_K [ql, qh, scales, d].
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct JtJob {
        pub kind: i32, pub a_is6: i32, pub b_is6: i32, pub n: i32,
        pub a: [*const u8; 4], pub b: [*const u8; 4],
        pub oa: *mut f32, pub ob: *mut f32,
    }
    pub const JT_MAX: usize = 8;
    /// q4m_dec G4: several m-row DP GEMVs sharing x bf16 [m x k] in ONE launch (bit-identical to the per-job launches).
    /// Returns < 0 when unsupported (caller runs the per-job launches).
    /// # Safety
    /// Every job's device pointers sized as in `q4k` / `q6k` / `q4k_pair` / `q4k_q6k_pair`.
    pub unsafe fn jt(jobs: &[JtJob], x: *const u16, k: i32, m: i32) -> i32 {
        traced("laiath_df2_gemv_jt_dp_m", jobs.len() as i32, k, m, || unsafe { ffi::laiath_df2_gemv_jt_dp_m(jobs.as_ptr(), jobs.len() as i32, x, k, m) })
    }
    #[inline]
    fn traced(name: &'static str, n: i32, k: i32, m: i32, f: impl FnOnce() -> i32) -> i32 {
        if !crate::trace::enabled() {
            return f();
        }
        let t0 = crate::trace::now_ns();
        let rc = f();
        crate::trace::sync_if_enabled();
        let dur = crate::trace::now_ns() - t0;
        crate::trace::record(name, "u8,u16", "f32", &format!("nrows={n} ncols={k} m={m}"), t0, dur);
        rc
    }
    /// # Safety
    /// Device pointers of the SOA Q4_K matrix [n x k], x bf16 [m x k], out f32 [m x n].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn q4k(d: *const u8, dmin: *const u8, sc: *const u8, qs: *const u8, x: *const u16, out: *mut f32, n: i32, k: i32, m: i32) -> i32 {
        traced("laiath_df2_gemv_q4k_dp_m", n, k, m, || unsafe { ffi::laiath_df2_gemv_q4k_dp_m(d, dmin, sc, qs, x, out, n, k, m) })
    }
    /// # Safety
    /// Device pointers of the SOA Q6_K matrix [n x k], x bf16 [m x k], out f32 [m x n].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn q6k(ql: *const u8, qh: *const u8, sc: *const u8, d: *const u8, x: *const u16, out: *mut f32, n: i32, k: i32, m: i32) -> i32 {
        traced("laiath_df2_gemv_q6k_dp_m", n, k, m, || unsafe { ffi::laiath_df2_gemv_q6k_dp_m(ql, qh, sc, d, x, out, n, k, m) })
    }
    /// # Safety
    /// Two SOA Q4_K matrices [n x k] sharing x bf16 [m x k]; outputs f32 [m x n].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn q4k_pair(ad: *const u8, admin: *const u8, asc: *const u8, aqs: *const u8, bd: *const u8, bdmin: *const u8, bsc: *const u8, bqs: *const u8, x: *const u16, oa: *mut f32, ob: *mut f32, n: i32, k: i32, m: i32) -> i32 {
        traced("laiath_df2_gemv_q4k_pair_dp_m", n, k, m, || unsafe { ffi::laiath_df2_gemv_q4k_pair_dp_m(ad, admin, asc, aqs, bd, bdmin, bsc, bqs, x, oa, ob, n, k, m) })
    }
    /// # Safety
    /// SOA Q4_K (a) + Q6_K (b) matrices [n x k] sharing x bf16 [m x k]; outputs f32 [m x n].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn q4k_q6k_pair(ad: *const u8, admin: *const u8, asc: *const u8, aqs: *const u8, bql: *const u8, bqh: *const u8, bsc: *const u8, bd: *const u8, x: *const u16, oa: *mut f32, ob: *mut f32, n: i32, k: i32, m: i32) -> i32 {
        traced("laiath_df2_gemv_q4k_q6k_pair_dp_m", n, k, m, || unsafe { ffi::laiath_df2_gemv_q4k_q6k_pair_dp_m(ad, admin, asc, aqs, bql, bqh, bsc, bd, x, oa, ob, n, k, m) })
    }
    /// # Safety
    /// gate / up SOA Q4_K [n x k] sharing x bf16 [m x k]; out bf16 [m x n] = bf16_rne(silu(g) * u).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn q4k_swiglu(gd: *const u8, gdmin: *const u8, gsc: *const u8, gqs: *const u8, ud: *const u8, udmin: *const u8, usc: *const u8, uqs: *const u8, x: *const u16, out: *mut u16, n: i32, k: i32, m: i32) -> i32 {
        traced("laiath_df2_gemv_q4k_swiglu_dp_m", n, k, m, || unsafe { ffi::laiath_df2_gemv_q4k_swiglu_dp_m(gd, gdmin, gsc, gqs, ud, udmin, usc, uqs, x, out, n, k, m) })
    }
}
