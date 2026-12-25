// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4moe MTP draft LM head, coarse 4-bit pass + exact Q8_0 rescore
// (sycl/esimd_qwen4moe_draft_head_q4r.cpp; task 12-05-qwen4-35b-a3b-s2-perf, round 6, dhq4 track).
// Returns 0, -4 bad args, -2 allocation failure, -1/-2/-3 SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_draft_head_q4r_q8_0(
            sc: *const u16, va: *const i8, x: *const f32, argmax: *mut i32, nrows: i32, ncols: i32, tau: f32) -> i32;
    }
}

/// Draft-step argmax of `W x` over the Q8_0 SOA output weight (sc fp16 [nrows * ncols/32], va int8
/// [nrows * ncols], x f32 [ncols]) into `argmax[0]`: a 4-bit shadow of W (built once per `va`, ~0.53x the
/// bytes) ranks every row, the rows within `tau` of the coarse maximum get the exact Q8_0 logit (bit-identical to
/// `laiath_qwen4moe_lm_head_rows_q8_0` at m = 1) and the lowest index of their maximum is written. Equal to the
/// m = 1 Q8_0 head whenever its argmax row is rescored. Four launches on the LAIATH queue; no logits output.
/// Requires ncols % 256 == 0 and sc / va / x 16 B aligned, else -4.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_draft_head_q4r_q8_0(
    sc: *const u16, va: *const i8, x: *const f32, argmax: *mut i32, nrows: i32, ncols: i32, tau: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_qwen4moe_draft_head_q4r_q8_0(sc, va, x, argmax, nrows, ncols, tau) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_qwen4moe_draft_head_q4r_q8_0(sc, va, x, argmax, nrows, ncols, tau) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_draft_head_q4r_q8_0", "f32,q8_0", "i32",
        &format!("nrows={nrows} ncols={ncols} tau={tau}"), t0, dur);
    rc
}
