// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 12-11 S2 KR-K1b: the dense R-row kernels of the B70 ragged DFlash2 verify forward
//! (sycl/dgpu_esimd_qwen4moe_df2b_dense_rrow.cpp). R = 1..=[`DF2B_RROW_R_MAX`] independent rows (up to 4 sessions x 8)
//! per call, each weight read once for all rows; row r of every output equals, bit for bit, the solo entry the S1 solo
//! verify runs on row r alone (named per function). Return codes: 0, -4 bad args (nothing launched), -1/-2/-3
//! SYCL / std / foreign exception.

/// Row cap of every KR-K1b R-row entry (R_SERVE_MAX).
pub const DF2B_RROW_R_MAX: usize = 32;

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_df2b_fa_qkv_rrow(
            x: *const f32,
            q_sc: *const u16, q_va: *const i8, q_out: *mut f32, nq: i32,
            k_sc: *const u16, k_va: *const i8, k_out: *mut f32,
            v_sc: *const u16, v_va: *const i8, v_out: *mut f32, nkv: i32,
            r: i32, sched: i32) -> i32;
        pub fn laiath_qwen4moe_df2b_fa_o_rrow(
            x: *const u16, o_sc: *const u16, o_va: *const i8, out16: *mut u16, out_f32: *mut f32, nrows: i32,
            r: i32, sched: i32) -> i32;
        pub fn laiath_qwen4moe_df2b_gdn_inproj_rrow(
            x: *const f32,
            qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
            beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
            qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32, r: i32, sched: i32) -> i32;
        pub fn laiath_qwen4moe_df2b_lm_head_rrow_q8_0(
            sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32,
            nrows: i32, ncols: i32, r: i32, sched: i32) -> i32;
    }
}

macro_rules! traced {
    ($name:literal, $in:literal, $out:literal, $shape:expr, $call:expr) => {{
        if !crate::trace::enabled() {
            return unsafe { $call };
        }
        let t0 = crate::trace::now_ns();
        let rc = unsafe { $call };
        crate::trace::sync_if_enabled();
        let dur = crate::trace::now_ns() - t0;
        crate::trace::record($name, $in, $out, &$shape, t0, dur);
        rc
    }};
}

/// FA Q+gate, K and V Q8_0 SOA projections of one input in ONE launch over `r` rows (1..=32).
/// Row t of `q_out` [r, nq] equals `dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m` (Q+gate) and
/// rows of `k_out` / `v_out` [r, nkv] equal `..._bf16in_kv_decode_order_m` on bf16 input row t, when `x` [r, 2048] f32
/// holds that bf16 row widened (the dual-rounded verify `scratch`: same bytes as `scratch_bf16`). nkv = 0 computes
/// Q+gate only, nq = 0 K / V only (not both 0). nq, nkv multiples of 8; sc / va / x 16 B aligned. `sched` 0 = shipped schedule (ULT: rw * 16 + tt).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_df2b_fa_qkv_rrow(
    x: *const f32,
    q_sc: *const u16, q_va: *const i8, q_out: *mut f32, nq: i32,
    k_sc: *const u16, k_va: *const i8, k_out: *mut f32,
    v_sc: *const u16, v_va: *const i8, v_out: *mut f32, nkv: i32,
    r: i32, sched: i32) -> i32 {
    traced!("laiath_qwen4moe_df2b_fa_qkv_rrow", "f32,q8_0", "f32", format!("nq={nq} nkv={nkv} r={r}"),
        raw::laiath_qwen4moe_df2b_fa_qkv_rrow(x, q_sc, q_va, q_out, nq, k_sc, k_va, k_out, v_sc, v_va, v_out, nkv,
            r, sched))
}

/// FA o Q8_0 SOA projection over `r` rows (1..=32): bf16 `x` [r, 4096] -> bf16 `out16` [r, nrows] and `out_f32`
/// [r, nrows] (the bf16 value widened). Row t equals
/// `dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m` on row t. nrows multiple of 8;
/// sc / va / x 16 B aligned. `sched` as [`laiath_qwen4moe_df2b_fa_qkv_rrow`].
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_df2b_fa_o_rrow(
    x: *const u16, o_sc: *const u16, o_va: *const i8, out16: *mut u16, out_f32: *mut f32, nrows: i32,
    r: i32, sched: i32) -> i32 {
    traced!("laiath_qwen4moe_df2b_fa_o_rrow", "bf16,q8_0", "bf16,f32", format!("nrows={nrows} r={r}"),
        raw::laiath_qwen4moe_df2b_fa_o_rrow(x, o_sc, o_va, out16, out_f32, nrows, r, sched))
}

/// GDN input projections (alpha | beta | gate | qkv; Q8_0 SOA, k 2048; qkv 8192, alpha / beta 32, gate 4096 rows) over
/// `r` rows (1..=32) in ONE launch. Row t of every output [r, n] equals `qwen4moe::laiath_qwen4moe_gdn_inproj_decode` on
/// row t, hence row t of `qwen4moe::laiath_qwen4moe_gdn_inproj_rows` (dGPU m-row) on any session's rows. Weights 64 B
/// aligned, x 16 B, outputs 4 B. `sched` 0 = shipped (ULT: group * 16 + big_grf).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_df2b_gdn_inproj_rrow(
    x: *const f32,
    qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
    beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
    qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32, r: i32, sched: i32) -> i32 {
    traced!("laiath_qwen4moe_df2b_gdn_inproj_rrow", "f32,q8_0", "f32", format!("r={r}"),
        raw::laiath_qwen4moe_df2b_gdn_inproj_rrow(x, qkv_sc, qkv_va, alpha_sc, alpha_va, beta_sc, beta_va, gate_sc,
            gate_va, qkv, alpha, beta, gate, r, sched))
}

/// Q8_0 SOA LM head over `r` rows (1..=32) plus the per-row argmax: logits row t (may be null) and argmax[t] equal
/// `qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0` (dGPU) on row t (= the M = 1 aosparity matvec +
/// `laiath_argmax_f32`). ncols % 256 == 0, sc / va / x 16 B aligned. Three submissions per call (rows pass + two argmax
/// finalize levels) for every r. `sched` 0 = the one schedule; any other value returns -4 (nothing submitted).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_df2b_lm_head_rrow_q8_0(
    sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32,
    nrows: i32, ncols: i32, r: i32, sched: i32) -> i32 {
    traced!("laiath_qwen4moe_df2b_lm_head_rrow_q8_0", "f32,q8_0", "f32,i32",
        format!("nrows={nrows} ncols={ncols} r={r}"),
        raw::laiath_qwen4moe_df2b_lm_head_rrow_q8_0(sc, va, x, logits, argmax, nrows, ncols, r, sched))
}
