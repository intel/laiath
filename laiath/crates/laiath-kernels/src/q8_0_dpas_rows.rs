// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the dGPU XMX m-row Q8_0 verify kernels (sycl/dgpu_esimd_q8_0_dpas_rows.cpp, q4m-dec-E): the
// verify FA projections (bf16 input) and the verify LM head (f32 input + fused argmax), m = 1..=8 rows in one launch.
// Contract (verify rows, docs/features/model-forward-contract.md 5.6): row r is bitwise independent of m, of its
// position and of the other rows, run-to-run deterministic; tolerance (not bit-equality) vs the m = 1 kernels.
// Returns 0; -4 bad args; -5 shape / alignment outside the kernel (nothing launched: the caller falls back);
// -1/-2/-3 SYCL / std / foreign exception.

/// Largest row count of every entry here (DPAS repeat count).
pub const Q8_DPAS_ROWS_M_MAX: usize = 8;

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_q8_0_dpas_rows_bf16in_dgpu(
            sc: *const u8, va: *const u8, x: *const u16, out: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        pub fn laiath_q8_0_dpas_rows_bf16io_f32_dgpu(
            sc: *const u8, va: *const u8, x: *const u16, out: *mut u16, out_f32: *mut f32, nrows: i32, ncols: i32,
            m: i32) -> i32;
        pub fn laiath_q8_0_dpas_rows_bf16in_kv_dgpu(
            ksc: *const u8, kva: *const u8, vsc: *const u8, vva: *const u8, x: *const u16, k_out: *mut f32,
            v_out: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu(
            sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32, nrows: i32, ncols: i32,
            m: i32) -> i32;
    }
}

#[cfg(feature = "sycl")]
#[inline]
fn traced(name: &'static str, i: &'static str, o: &'static str, nrows: i32, ncols: i32, m: i32, call: impl FnOnce() -> i32) -> i32 {
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record(name, i, o, &format!("nrows={nrows} ncols={ncols} m={m}"), t0, dur);
    rc
}

/// bf16 x [m, ncols] x Q8_0 SOA (sc fp16 [nrows][ncols/32], va int8 [nrows][ncols]) -> f32 out [m, nrows].
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q8_0_dpas_rows_bf16in(
    sc: *const u8, va: *const u8, x: *const u16, out: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    traced("laiath_q8_0_dpas_rows_bf16in", "u16,q8_0", "f32", nrows, ncols, m, || unsafe {
        raw::laiath_q8_0_dpas_rows_bf16in_dgpu(sc, va, x, out, nrows, ncols, m)
    })
}

/// As [`laiath_q8_0_dpas_rows_bf16in`] with a bf16 output plus the same values widened to f32 (`out_f32`).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q8_0_dpas_rows_bf16io_f32(
    sc: *const u8, va: *const u8, x: *const u16, out: *mut u16, out_f32: *mut f32, nrows: i32, ncols: i32,
    m: i32) -> i32 {
    traced("laiath_q8_0_dpas_rows_bf16io_f32", "u16,q8_0", "u16,f32", nrows, ncols, m, || unsafe {
        raw::laiath_q8_0_dpas_rows_bf16io_f32_dgpu(sc, va, x, out, out_f32, nrows, ncols, m)
    })
}

/// Fused K / V: two Q8_0 SOA weights of `nrows` rows, same bf16 x, f32 outputs.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q8_0_dpas_rows_bf16in_kv(
    ksc: *const u8, kva: *const u8, vsc: *const u8, vva: *const u8, x: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32) -> i32 {
    traced("laiath_q8_0_dpas_rows_bf16in_kv", "u16,q8_0", "f32", nrows, ncols, m, || unsafe {
        raw::laiath_q8_0_dpas_rows_bf16in_kv_dgpu(ksc, kva, vsc, vva, x, k_out, v_out, nrows, ncols, m)
    })
}

/// Verify LM head: f32 x [m, ncols] (m = 1..=8) -> argmax [m] (lowest index of the max logit of this kernel), logits
/// [m, nrows] when non-null. Three launches (rows pass, two argmax finalize stages).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_lm_head_rows_q8_0_dpas(
    sc: *const u16, va: *const i8, x: *const f32, logits: *mut f32, argmax: *mut i32, nrows: i32, ncols: i32,
    m: i32) -> i32 {
    traced("laiath_qwen4moe_lm_head_rows_q8_0_dpas", "f32,q8_0", "f32,i32", nrows, ncols, m, || unsafe {
        raw::laiath_qwen4moe_lm_head_rows_q8_0_dpas_dgpu(sc, va, x, logits, argmax, nrows, ncols, m)
    })
}
