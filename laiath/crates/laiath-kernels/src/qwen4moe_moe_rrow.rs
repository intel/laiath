// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 12-11 S2 KR-K1a: the MoE R-row kernels of the B70 ragged DFlash2 verify forward. R = 1..=[`MOE_RROW_R_MAX`]
//! token rows (up to 4 sessions x 8) per call, one entry call (a fixed number of device submissions at every R, no
//! host loop over rows or sessions); row r of every output equals, bit for bit, the AR m = 1 entry on row r alone (and
//! so the solo verify's rows entry on that session's rows). Each entry routes small R to the existing m = 1 / solo
//! rows entries (named per function) and runs its own kernels above that. Arguments, layouts and alignment are those
//! of the solo rows entry named per function, with `m` in `1..=32`. Return codes: 0, -4 bad args (nothing launched),
//! -1/-2/-3 SYCL / std / foreign exception. B70 (dGPU) kernels: the PTL iGPU keeps its own batch kernels.

#[cfg(feature = "sycl")]
use crate::qwen4moe_mtp_moe::{MtpMoeScratch, Q5View};

/// Row cap of every KR-K1a R-row entry (R_SERVE_MAX).
pub const MOE_RROW_R_MAX: usize = 32;

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_moe_q4k_rrow_dgpu(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_iq4xs_rrow_dgpu(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q5k_rrow_dgpu(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu(
            routed: *const *const u8, shared: *const *const u8, router_w: *const f32, gate_inp_shexp: *const f32,
            x: *const f32, out: *mut f32, m: i32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sh_gate: *mut f32,
            sh_up: *mut f32, sh_act: *mut f32, sh_scalar: *mut f32, act: *mut f32, ctr: *mut u32, hidden: i32,
            ffn: i32, n_experts: i32, k: i32) -> i32;
    }
}

#[cfg(feature = "sycl")]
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

/// Q4_K gate/up, Q5_K down, Q8_0 shared-expert MoE layer (layers 8-31) over `m` rows
/// (sycl/dgpu_esimd_qwen4moe_moe_kq_rrow.cpp). m = 1 runs `laiath_qwen4moe_moe_q4k_decode`, m 2..=5
/// `laiath_qwen4moe_moe_q4k_decode_rows` (dGPU), m 6..=32 three submissions (L1, L2 expert union over all rows, L3).
/// Arguments as [`crate::qwen4moe::laiath_qwen4moe_moe_q4k_decode_rows`].
///
/// # Safety
/// Device pointers of the documented sizes for `m` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q4k_rrow_dgpu(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q4k_rrow_dgpu", "f32,bf16,q4_k,q5_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_q4k_rrow_dgpu(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
            down_d, down_dmin, down_scales, down_qh, down_qs,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, hidden, ffn, n_experts, k, m))
}

/// IQ4_XS gate/up, Q5_K down, Q8_0 shared-expert MoE layer (layers 0-7) over `m` rows
/// (sycl/dgpu_esimd_qwen4moe_moe_iq4_rrow.cpp). m = 1 runs `laiath_qwen4moe_moe_iq4xs_decode`, m 2..=3
/// `laiath_qwen4moe_moe_iq4xs_decode_rows` (dGPU), m 4..=32 four submissions (L1, top-8 + owner masks, L2 expert union
/// over all rows, L3). Arguments as [`crate::qwen4moe::laiath_qwen4moe_moe_iq4xs_decode_rows`].
///
/// # Safety
/// Device pointers of the documented sizes for `m` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_iq4xs_rrow_dgpu(
    x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_iq4xs_rrow_dgpu", "f32,iq4_xs,q5_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_iq4xs_rrow_dgpu(
            x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k, m))
}

/// Q5_K gate/up, Q6_K down, Q8_0 shared-expert MoE layer (layers 32-39) over `m` rows
/// (sycl/dgpu_esimd_qwen4moe_moe_q5k_rrow.cpp). m = 1 runs `laiath_qwen4moe_moe_q5k_decode`, m 2..=10
/// `laiath_qwen4moe_moe_q5k_decode_rows` (dGPU), m 11..=32 three submissions (L1, L2 expert union over all rows, L3).
/// `ctr` holds at least `m` zeroed words. Arguments as [`crate::qwen4moe::laiath_qwen4moe_moe_q5k_decode_rows`].
///
/// # Safety
/// Device pointers of the documented sizes for `m` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q5k_rrow_dgpu(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
    down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q5k_rrow_dgpu", "f32,bf16,q5_k,q6_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_q5k_rrow_dgpu(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs, up_d, up_dmin, up_scales, up_qh, up_qs,
            down_ql, down_qh, down_scales, down_d,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, m))
}

/// MTP block all-Q5_K MoE over `m` rows (sycl/dgpu_qwen4moe_mtp_moe_rrow.cpp): m = 1 runs the solo dGPU entry,
/// m 2..=32 the solo kernel's three submissions with the row cap 32 and a token-adjacent thread order. Arguments as
/// [`crate::qwen4moe_mtp_moe::laiath_qwen4moe_mtp_moe_q5k`] (`s.ctr` at least `m` zeroed words).
///
/// # Safety
/// Device pointers of the documented sizes for `m` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu(
    routed: [Q5View; 3], shared: [Q5View; 3], router_w: *const f32, gate_inp_shexp: *const f32, x: *const f32,
    out: *mut f32, m: i32, s: MtpMoeScratch, hidden: i32, ffn: i32, n_experts: i32, k: i32,
) -> i32 {
    let flat = |v: [Q5View; 3]| -> [*const u8; 15] {
        let mut a = [std::ptr::null(); 15];
        for (i, w) in v.iter().enumerate() {
            a[5 * i..5 * i + 5].copy_from_slice(&[w.d, w.dmin, w.sc, w.qh, w.qs]);
        }
        a
    };
    let (r, sh) = (flat(routed), flat(shared));
    traced!("laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu", "f32,q5_k", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_mtp_moe_q5k_rrow_dgpu(
            r.as_ptr(), sh.as_ptr(), router_w, gate_inp_shexp, x, out, m, s.logits, s.idx, s.wgt, s.sh_gate,
            s.sh_up, s.sh_act, s.sh_scalar, s.act, s.ctr, hidden, ffn, n_experts, k))
}
