// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4moe MTP block row kernels (sycl/qwen4moe_mtp_rows.cpp; task
// 12-05-qwen4-35b-a3b-s2-perf, round 3, mtp track). Returns 0, -4 bad args (nothing launched),
// -1/-2/-3 SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_q5k_mrow(
            d0: *const u8, dmin0: *const u8, sc0: *const u8, qh0: *const u8, qs0: *const u8, out0: *mut f32, nrows0: i32,
            d1: *const u8, dmin1: *const u8, sc1: *const u8, qh1: *const u8, qs1: *const u8, out1: *mut f32, nrows1: i32,
            d2: *const u8, dmin2: *const u8, sc2: *const u8, qh2: *const u8, qs2: *const u8, out2: *mut f32, nrows2: i32,
            x: *const f32, ncols: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_mtp_cat_rows(
            e: *const f32, enorm_w: *const f32, xn: *const f32, cat: *mut f32, m: i32, hc: i32, hidden: i32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_rows_bcast_f32(dst: *mut f32, src: *const f32, rows: i32, rep: i32, width: i32) -> i32;
        pub fn laiath_qwen4moe_router_gate_rows(
            w0: *const f32, out0: *mut f32, n0: i32, w1: *const f32, out1: *mut f32, n1: i32, x: *const f32, m: i32,
            ncols: i32) -> i32;
    }
}

// origin/main's exact q5k m-row kernel (sycl/dgpu_qwen4moe_mtp_rows.cpp, rows 1..=20 per
// launch), called when `crate::gpu::q4m_igpu_batch_kernels()` is false (every device but the PTL iGPU). The
// cat / bcast / router-gate entries are unchanged against main and stay shared.
#[cfg(feature = "sycl")]
mod raw_dgpu {
    unsafe extern "C" {
        #[link_name = "laiath_qwen4moe_q5k_mrow_dgpu"]
        pub fn laiath_qwen4moe_q5k_mrow(
            d0: *const u8, dmin0: *const u8, sc0: *const u8, qh0: *const u8, qs0: *const u8, out0: *mut f32, nrows0: i32,
            d1: *const u8, dmin1: *const u8, sc1: *const u8, qh1: *const u8, qs1: *const u8, out1: *mut f32, nrows1: i32,
            d2: *const u8, dmin2: *const u8, sc2: *const u8, qh2: *const u8, qs2: *const u8, out2: *mut f32, nrows2: i32,
            x: *const f32, ncols: i32, m: i32) -> i32;
    }
}

/// Rows per [`laiath_qwen4moe_q5k_mrow`] launch on this device: [`Q5K_MROW_ROWS_MAX`] on the PTL iGPU, main's 20
/// (`qwen4moe::dgpu_caps::Q5K_MROW_M_MAX`) elsewhere.
#[cfg(feature = "sycl")]
#[inline]
pub fn q5k_mrow_launch_rows() -> usize {
    crate::qwen4moe::q4m_cap(Q5K_MROW_ROWS_MAX, crate::qwen4moe::dgpu_caps::Q5K_MROW_M_MAX)
}

/// One Q5_K SOA weight matrix (`d` / `dmin` fp16 bytes, 12 B scales, 32 B qh, 128 B qs per 256-block) of a
/// [`laiath_qwen4moe_q5k_mrow`] launch, f32 output `[m, nrows]`.
#[derive(Clone, Copy)]
pub struct Q5kMrowMat {
    pub d: *const u8,
    pub dmin: *const u8,
    pub sc: *const u8,
    pub qh: *const u8,
    pub qs: *const u8,
    pub out: *mut f32,
    pub nrows: i32,
}

impl Q5kMrowMat {
    /// Unused slot (`nrows == 0`).
    pub const NONE: Q5kMrowMat = Q5kMrowMat {
        d: std::ptr::null(), dmin: std::ptr::null(), sc: std::ptr::null(), qh: std::ptr::null(), qs: std::ptr::null(),
        out: std::ptr::null_mut(), nrows: 0,
    };
}

/// Input rows of one sub-group's register tile in [`laiath_qwen4moe_q5k_mrow`]: 1..=80 (KB1: m <= 12 per-m
/// instantiations, 13..=80 padded register-resident accumulators, R = 1 only for the sweep entry). One launch
/// takes more rows, up to [`Q5K_MROW_ROWS_MAX`].
pub const Q5K_MROW_M_MAX: usize = crate::qwen4moe::BATCH_ROWS_MAX;
/// Input rows per ONE [`laiath_qwen4moe_q5k_mrow`] launch (KB8): 1..=320 = 4 hc streams x `BATCH_ROWS_MAX` rows
/// (the batched draft eh_proj). m = 81..=320 runs one work-group per weight row whose 2..4 sub-groups each own a
/// <= 80-row slice of the inputs (weights fetched once per launch, one submission); every output row is
/// bit-identical to the m = 1 call. m <= 80 is unchanged.
pub const Q5K_MROW_ROWS_MAX: usize = 4 * crate::qwen4moe::BATCH_ROWS_MAX;
/// Rows of [`laiath_qwen4moe_mtp_cat_rows`] (m), [`laiath_qwen4moe_rows_bcast_f32`] (rows) and
/// [`laiath_qwen4moe_router_gate_rows`] (m) checked by the batch engine: the kernels take any count (rows are
/// in the grid), each call is one device submission.
pub const MTP_ROWS_M_MAX: usize = crate::qwen4moe::BATCH_ROWS_MAX;
/// Every used matrix needs `nrows % Q5K_MROW_ROW_GRAIN == 0` (shipped: one weight row per sub-group).
pub const Q5K_MROW_ROW_GRAIN: usize = 1;

/// m-row (1..=[`Q5K_MROW_ROWS_MAX`] = 320) Q5_K SOA matvec over up to three matrices sharing the input `x` `[m, ncols]`, ONE launch:
/// `mats[i].out[t * nrows_i + n] = W_i[n] . x[t]`, bit-identical to
/// `dequant::laiath_dequant_matvec_q5_k_soa_aosparity(.., x + t*ncols, out_i + t*nrows_i, nrows_i, ncols)`
/// for every t. Requires `mats[0]` used, `ncols % 256 == 0`; else -4.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_q5k_mrow(mats: [Q5kMrowMat; 3], x: *const f32, ncols: i32, m: i32) -> i32 {
    let [a, b, c] = mats;
    let igpu = crate::gpu::q4m_igpu_batch_kernels();
    let call = || unsafe {
        if igpu {
            raw::laiath_qwen4moe_q5k_mrow(
                a.d, a.dmin, a.sc, a.qh, a.qs, a.out, a.nrows, b.d, b.dmin, b.sc, b.qh, b.qs, b.out, b.nrows,
                c.d, c.dmin, c.sc, c.qh, c.qs, c.out, c.nrows, x, ncols, m)
        } else {
            raw_dgpu::laiath_qwen4moe_q5k_mrow(
                a.d, a.dmin, a.sc, a.qh, a.qs, a.out, a.nrows, b.d, b.dmin, b.sc, b.qh, b.qs, b.out, b.nrows,
                c.d, c.dmin, c.sc, c.qh, c.qs, c.out, c.nrows, x, ncols, m)
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_q5k_mrow", "f32,q5_k", "f32",
        &format!("m={m} ncols={ncols} nrows={},{},{}", a.nrows, b.nrows, c.nrows), t0, dur);
    rc
}

/// `cat[r, 0:H] = rms_norm(e[r / hc]) * enorm_w` (bit-identical to `laiath_rms_norm`), `cat[r, H:2H] = xn[r]`,
/// r in `0..m*hc`. `hidden % 256 == 0`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_mtp_cat_rows(
    e: *const f32, enorm_w: *const f32, xn: *const f32, cat: *mut f32, m: i32, hc: i32, hidden: i32, eps: f32,
) -> i32 {
    let call = || unsafe { raw::laiath_qwen4moe_mtp_cat_rows(e, enorm_w, xn, cat, m, hc, hidden, eps) };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_mtp_cat_rows", "f32", "f32", &format!("m={m} hc={hc} hidden={hidden}"), t0, dur);
    rc
}

/// `dst[r, :] = src[r / rep, :]`, r in `0..rows`, rows of `width` f32 (`width % 4 == 0`). In-queue (no drain).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_rows_bcast_f32(dst: *mut f32, src: *const f32, rows: i32, rep: i32, width: i32) -> i32 {
    let call = || unsafe { raw::laiath_qwen4moe_rows_bcast_f32(dst, src, rows, rep, width) };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_rows_bcast_f32", "f32", "f32", &format!("rows={rows} rep={rep} width={width}"), t0, dur);
    rc
}

/// `out0[m, n0] = x . w0^T` and `out1[m, n1] = x . w1^T` (f32 weights) in one launch, each output bit-identical to
/// `laiath_matvec_f32_batched` on the same operands.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_router_gate_rows(
    w0: *const f32, out0: *mut f32, n0: i32, w1: *const f32, out1: *mut f32, n1: i32, x: *const f32, m: i32, ncols: i32,
) -> i32 {
    let call = || unsafe { raw::laiath_qwen4moe_router_gate_rows(w0, out0, n0, w1, out1, n1, x, m, ncols) };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_router_gate_rows", "f32", "f32", &format!("m={m} n0={n0} n1={n1} ncols={ncols}"), t0, dur);
    rc
}
