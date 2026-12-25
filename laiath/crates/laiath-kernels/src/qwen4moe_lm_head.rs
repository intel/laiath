// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4moe MTP verify LM head (sycl/esimd_qwen4moe_lm_head_rows.cpp;
// task 12-05-qwen4-35b-a3b-s2-perf, round 3, lm_head track). Returns 0, -4 bad args,
// -1/-2/-3 SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_lm_head_rows_q8_0(
            sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32,
            nrows: i32, ncols: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_draft_head_subset_q8_0(
            sc: *const u16, va: *const i8, x: *const f32, argmax: *mut i32,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32) -> i32;
        pub fn laiath_qwen4moe_draft_subset_q4_build(
            sc: *const u16, va: *const i8, q4: *mut u8, d4: *mut u16,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32) -> i32;
        pub fn laiath_qwen4moe_draft_head_subset_q4r_q8_0(
            sc: *const u16, va: *const i8, q4: *const u8, d4: *const u16, x: *const f32, argmax: *mut i32,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32, tau: f32) -> i32;
        pub fn laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows(
            sc: *const u16, va: *const i8, q4: *const u8, d4: *const u16, x: *const f32, argmax: *mut i32,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32, tau: f32, m: i32) -> i32;
    }
}

// origin/main's exact LM head rows / draft head subset kernels (sycl/dgpu_*.cpp), called by
// the wrappers below when `crate::gpu::q4m_igpu_batch_kernels()` is false (every device but the PTL iGPU).
#[cfg(feature = "sycl")]
mod raw_dgpu {
    unsafe extern "C" {
        #[link_name = "laiath_qwen4moe_lm_head_rows_q8_0_dgpu"]
        pub fn laiath_qwen4moe_lm_head_rows_q8_0(
            sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32,
            nrows: i32, ncols: i32, m: i32) -> i32;
        #[link_name = "laiath_qwen4moe_draft_head_subset_q8_0_dgpu"]
        pub fn laiath_qwen4moe_draft_head_subset_q8_0(
            sc: *const u16, va: *const i8, x: *const f32, argmax: *mut i32,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32) -> i32;
        #[link_name = "laiath_qwen4moe_draft_subset_q4_build_dgpu"]
        pub fn laiath_qwen4moe_draft_subset_q4_build(
            sc: *const u16, va: *const i8, q4: *mut u8, d4: *mut u16,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32) -> i32;
        #[link_name = "laiath_qwen4moe_draft_head_subset_q4r_q8_0_dgpu"]
        pub fn laiath_qwen4moe_draft_head_subset_q4r_q8_0(
            sc: *const u16, va: *const i8, q4: *const u8, d4: *const u16, x: *const f32, argmax: *mut i32,
            nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32, tau: f32) -> i32;
    }
}

/// Q8_0 SOA LM head over `m` rows (1..=80) in ONE pass over the weight, plus the per-row argmax:
///   logits[r * nrows + i] = W[i] . x[r]   (bit-identical to
///     `dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(sc, va, x + r*ncols, .., nrows, ncols)`)
///   argmax[r] = `elementwise::laiath_argmax_f32(logits row r, nrows, 0, 0, ..)` (same index, same tie rule)
/// sc fp16 [nrows * ncols/32], va int8 [nrows * ncols], x f32 [m, ncols], logits f32 [m, nrows]
/// or null (not written), argmax i32 [m]. Requires ncols % 256 == 0 and sc / va / x 16 B aligned;
/// otherwise -4 without launching. Two launches (rows pass, argmax finalize) on the LAIATH queue.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_lm_head_rows_q8_0(
    sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32,
    nrows: i32, ncols: i32, m: i32) -> i32 {
    let igpu = crate::gpu::q4m_igpu_batch_kernels();
    let call = || unsafe {
        if igpu {
            raw::laiath_qwen4moe_lm_head_rows_q8_0(sc, va, x, logits, argmax, nrows, ncols, m)
        } else {
            raw_dgpu::laiath_qwen4moe_lm_head_rows_q8_0(sc, va, x, logits, argmax, nrows, ncols, m)
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_lm_head_rows_q8_0", "f32,q8_0", "f32,i32",
        &format!("nrows={nrows} ncols={ncols} m={m}"), t0, dur);
    rc
}

/// Largest row count `laiath_qwen4moe_lm_head_rows_q8_0` accepts (KB1: m <= 5 per-m schedules, 6..=80 row
/// tiles with all accumulators in registers). Two device submissions per call for every m.
pub const LM_HEAD_ROWS_M_MAX: usize = crate::qwen4moe::BATCH_ROWS_MAX;

/// Largest row count of [`laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows`].
pub const DRAFT_HEAD_ROWS_M_MAX: usize = 16;

/// qwen4moe MTP DRAFT LM head over the row subset [0, n_lo) U [hi_lo, nrows) of the same Q8_0 SOA weight
/// (sycl/esimd_qwen4moe_draft_head_subset.cpp): argmax[0] = the lowest global row index of the maximum logit over
/// the subset rows, each subset logit bit-identical to `laiath_qwen4moe_lm_head_rows_q8_0` at m = 1 (so the result
/// equals `laiath_argmax_f32` over the full-head logits with the rows outside the subset removed). No logits output.
/// Requires 1 <= n_lo <= hi_lo <= nrows, ncols % 256 == 0, sc / va / x 16 B aligned; otherwise -4 without launching.
/// Two launches (rows pass, argmax finalize) on the LAIATH queue.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_draft_head_subset_q8_0(
    sc: *const u16, va: *const i8, x: *const f32, argmax: *mut i32,
    nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32) -> i32 {
    let igpu = crate::gpu::q4m_igpu_batch_kernels();
    let call = || unsafe {
        if igpu {
            raw::laiath_qwen4moe_draft_head_subset_q8_0(sc, va, x, argmax, nrows, ncols, n_lo, hi_lo)
        } else {
            raw_dgpu::laiath_qwen4moe_draft_head_subset_q8_0(sc, va, x, argmax, nrows, ncols, n_lo, hi_lo)
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_draft_head_subset_q8_0", "f32,q8_0", "i32",
        &format!("nrows={nrows} ncols={ncols} n_lo={n_lo} hi_lo={hi_lo}"), t0, dur);
    rc
}

/// K-M18: bytes of the 4-bit subset shadow `(q4, d4)` for `rows = n_lo + nrows - hi_lo` subset rows of width
/// `ncols`: q4 u8 `rows * ncols / 2`, d4 fp16 `rows * ncols / 32`.
pub const fn draft_subset_q4_len(rows: usize, ncols: usize) -> (usize, usize) {
    (rows * ncols / 2, rows * ncols / 32)
}

/// K-M18: fill the caller-owned 4-bit shadow (lengths from `draft_subset_q4_len`) of the subset rows
/// [0, n_lo) U [hi_lo, nrows) of the Q8_0 SOA weight (shadow row s = row s below n_lo, hi_lo + s - n_lo after).
/// Queued on the LAIATH queue, deterministic. Same argument rules as the subset head, q4 / d4 16 B aligned, else -4.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_draft_subset_q4_build(
    sc: *const u16, va: *const i8, q4: *mut u8, d4: *mut u16,
    nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32) -> i32 {
    unsafe {
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw::laiath_qwen4moe_draft_subset_q4_build(sc, va, q4, d4, nrows, ncols, n_lo, hi_lo)
        } else {
            raw_dgpu::laiath_qwen4moe_draft_subset_q4_build(sc, va, q4, d4, nrows, ncols, n_lo, hi_lo)
        }
    }
}

/// K-M18: draft argmax over the subset with a 4-bit pre-pass: the shadow ranks every subset row, the rows within
/// `tau` of the coarse maximum get the logit of `laiath_qwen4moe_draft_head_subset_q8_0` (same kernel body, bit
/// for bit), and argmax[0] = the lowest global index of their maximum. Equal to the Q8_0 subset head whenever its
/// argmax row is rescored. Four launches on the LAIATH queue; -4 on bad args, -2 scratch allocation failure.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_draft_head_subset_q4r_q8_0(
    sc: *const u16, va: *const i8, q4: *const u8, d4: *const u16, x: *const f32, argmax: *mut i32,
    nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32, tau: f32) -> i32 {
    let igpu = crate::gpu::q4m_igpu_batch_kernels();
    let call = || unsafe {
        if igpu {
            raw::laiath_qwen4moe_draft_head_subset_q4r_q8_0(sc, va, q4, d4, x, argmax, nrows, ncols, n_lo, hi_lo, tau)
        } else {
            raw_dgpu::laiath_qwen4moe_draft_head_subset_q4r_q8_0(sc, va, q4, d4, x, argmax, nrows, ncols, n_lo, hi_lo, tau)
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_draft_head_subset_q4r_q8_0", "f32,q8_0,q4", "i32",
        &format!("nrows={nrows} ncols={ncols} n_lo={n_lo} hi_lo={hi_lo} tau={tau}"), t0, dur);
    rc
}

/// qwen4moe MTP batch (KB1): [`laiath_qwen4moe_draft_head_subset_q4r_q8_0`] over `m` rows (1..=16) of x
/// `[m, ncols]` -> argmax `[m]`, one shared shadow, four launches for any m (four device submissions,
/// `crate::submit_count`). argmax[j] is bit-identical to the one-row call on x row j. -4 on bad args or m outside
/// 1..=[`DRAFT_HEAD_ROWS_M_MAX`], -2 scratch allocation failure.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows(
    sc: *const u16, va: *const i8, q4: *const u8, d4: *const u16, x: *const f32, argmax: *mut i32,
    nrows: i32, ncols: i32, n_lo: i32, hi_lo: i32, tau: f32, m: i32) -> i32 {
    let call = || unsafe {
        raw::laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows(sc, va, q4, d4, x, argmax, nrows, ncols, n_lo, hi_lo, tau, m)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows", "f32,q8_0,q4", "i32",
        &format!("nrows={nrows} ncols={ncols} n_lo={n_lo} hi_lo={hi_lo} tau={tau} m={m}"), t0, dur);
    rc
}
