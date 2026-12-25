// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4moe MTP verify m-row Q8_0 matvec (sycl/esimd_qwen4moe_q8_mrow.cpp;
// task 12-05-qwen4-35b-a3b-s2-perf, round 3, q8 track). Returns 0, -4 bad args (nothing launched),
// -1/-2/-3 SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_q8_0_mrow(
            sc0: *const u16, va0: *const i8, out0: *mut f32, nrows0: i32,
            sc1: *const u16, va1: *const i8, out1: *mut f32, nrows1: i32,
            sc2: *const u16, va2: *const i8, out2: *mut f32, nrows2: i32,
            x: *const f32, ncols: i32, m: i32) -> i32;
    }
}

/// One Q8_0 SOA weight matrix of a [`laiath_qwen4moe_q8_0_mrow`] launch: fp16 scales
/// `[nrows * ncols/32]`, int8 values `[nrows * ncols]`, f32 output `[m, nrows]`.
#[derive(Clone, Copy)]
pub struct Q8MrowMat {
    pub sc: *const u16,
    pub va: *const i8,
    pub out: *mut f32,
    pub nrows: i32,
}

impl Q8MrowMat {
    /// Unused slot (`nrows == 0`).
    pub const NONE: Q8MrowMat =
        Q8MrowMat { sc: std::ptr::null(), va: std::ptr::null(), out: std::ptr::null_mut(), nrows: 0 };
}

/// Row counts `laiath_qwen4moe_q8_0_mrow` accepts: 1..=80 (KB1; m = 2..=5 per-m instantiations, m = 1 and
/// 6..=80 row tiles inside the work-item with the weight slices held in registers). The solo verify path
/// keeps calling it for 2..=5 only.
pub const Q8_MROW_M_MIN: usize = 1;
pub const Q8_MROW_M_MAX: usize = crate::qwen4moe::BATCH_ROWS_MAX;
/// The only `ncols` it accepts.
pub const Q8_MROW_NCOLS: usize = 2048;
/// Every used matrix needs `nrows % Q8_MROW_ROW_GRAIN == 0` (shipped schedule R = 8).
pub const Q8_MROW_ROW_GRAIN: usize = 8;

/// m-row (1..=80) Q8_0 SOA matvec over up to three matrices that share the input `x` `[m, ncols]`,
/// in ONE launch (one device submission, `crate::submit_count`): `mats[i].out[t * nrows_i + n] = W_i[n] . x[t]`, bit-identical to
/// `dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(sc_i, va_i, x + t*ncols,
/// out_i + t*nrows_i, nrows_i, ncols)` for every t. Requires ncols == 2048, `mats[0]` used,
/// every used `nrows % 8 == 0`, sc / va / x 16 B aligned; otherwise -4 without launching.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_q8_0_mrow(mats: [Q8MrowMat; 3], x: *const f32, ncols: i32, m: i32) -> i32 {
    let [a, b, c] = mats;
    let call = || unsafe {
        raw::laiath_qwen4moe_q8_0_mrow(
            a.sc, a.va, a.out, a.nrows, b.sc, b.va, b.out, b.nrows, c.sc, c.va, c.out, c.nrows, x, ncols, m)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_q8_0_mrow", "f32,q8_0", "f32",
        &format!("m={m} ncols={ncols} nrows={},{},{}", a.nrows, b.nrows, c.nrows), t0, dur);
    rc
}
