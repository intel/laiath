// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the BF16-weight (ggml type 30) kernels in sycl/esimd_bf16w_matvec.cpp.
//
// Design: LAIATH PR #1795 (task 11-10-qwen38-flash-next-iq2xs-s1-quality, K4-bf16.md)
// (plan.md section 7 item K4). Weight = raw GGUF bf16 bytes, row-major
// `[nrows, ncols]`; input f32 `[m, ncols]`; output f32 `[m, nrows]`.
// Activations are rounded to bf16 (RNE) inside both entry points. Requires
// `ncols % 64 == 0`, `nrows >= 1`; returns -4 otherwise; 0 on success, -1..-3
// on a SYCL / std / foreign exception. Uses the global queue.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_bf16w_matvec_f32io_m(
            weight: *const u16, input: *const f32, output: *mut f32,
            m: i32, nrows: i32, ncols: i32,
        ) -> i32;
        pub fn laiath_bf16w_gemm_f32io(
            weight: *const u16, input: *const f32, output: *mut f32,
            m: i32, nrows: i32, ncols: i32, grain: i32,
        ) -> i32;
        pub fn laiath_bf16w_gemm_dpas_f32io(
            weight: *const u16, input: *const f32, output: *mut f32,
            m: i32, nrows: i32, ncols: i32,
        ) -> i32;
    }
}

/// Largest `m` of [`laiath_bf16w_matvec_f32io_m`] (qwen4moe MTP batch KB7: raised from 8 to
/// `qwen4moe::BATCH_ROWS_MAX` = 80; smallest m is 1). `m` above it returns -4.
pub const BF16W_MATVEC_ROWS_MAX: usize = 80;

/// Decode / small-batch matvec, `1 <= m <= BF16W_MATVEC_ROWS_MAX` (80) rows in ONE launch (ESIMD,
/// deterministic, one device submission per call). Output row r is bit-identical to the m = 1 call on input
/// row r for every m (the K split depends on `nrows`/`ncols` only); the weights are read once per launch.
/// m <= 8 runs the pre-KB7 code unchanged.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_bf16w_matvec_f32io_m(
    weight: *const u16, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_bf16w_matvec_f32io_m(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_bf16w_matvec_f32io_m(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_bf16w_matvec_f32io_m", "u16,f32", "f32", &shape, t0, dur);
    rc
}

/// Prefill / verify GEMM, any `m >= 0`.
///
/// `grain == 0`: m <= 8 -> ESIMD matvec, else RNE staging + deterministic
/// oneDNN bf16 GEMM in 512-row chunks (primitive keyed by the chunk rows).
/// `grain = G > 0` (KD-18 part B, C-GRAIN-ALL): every m >= 1 runs ONE
/// (G, K, N) primitive over G-row tiles (last tile overlapped at m - G, or
/// zero-padded for m < G), so output row r does not depend on m. `grain < 0`
/// returns -4.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_bf16w_gemm_f32io(
    weight: *const u16, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32,
    grain: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_bf16w_gemm_f32io(weight, input, output, m, nrows, ncols, grain) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_bf16w_gemm_f32io(weight, input, output, m, nrows, ncols, grain) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = if grain == 0 {
        format!("m={m} nrows={nrows} ncols={ncols}")
    } else {
        format!("m={m} nrows={nrows} ncols={ncols} grain={grain}")
    };
    crate::trace::record("laiath_bf16w_gemm_f32io", "u16,f32", "f32", &shape, t0, dur);
    rc
}

/// qwen4exp-only serial-K DPAS GEMM (t549 core; task 12-11-qwen38-flash-iq2-mtp), any `m >= 0`.
///
/// Same math as PR1's `grain > 0` path: one fixed 16-wide k chain per output (no split-K), so output row r does
/// not depend on m, the start row or the tile. -4 on m < 0, a null pointer, `ncols % 64 != 0`, or unless
/// weight / input are 64 B aligned (output 64 B when nrows % 16 == 0, else 4 B); m == 0 returns 0.
/// qwen4moe never calls it: it keeps [`laiath_bf16w_gemm_f32io`].
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_bf16w_gemm_dpas_f32io(
    weight: *const u16, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_bf16w_gemm_dpas_f32io(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_bf16w_gemm_dpas_f32io(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_bf16w_gemm_dpas_f32io", "u16,f32", "f32", &shape, t0, dur);
    rc
}
