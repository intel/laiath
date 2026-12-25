// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4moe MTP block all-Q5_K MoE (sycl/qwen4moe_mtp_moe.cpp; S2 perf r3 round 5, mtp
// track). Returns 0, -4 bad args / unsupported shape (nothing launched), -1/-2/-3 SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_mtp_moe_q5k(
            routed: *const *const u8, shared: *const *const u8, router_w: *const f32, gate_inp_shexp: *const f32,
            x: *const f32, out: *mut f32, m: i32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sh_gate: *mut f32,
            sh_up: *mut f32, sh_act: *mut f32, sh_scalar: *mut f32, act: *mut f32, ctr: *mut u32, hidden: i32,
            ffn: i32, n_experts: i32, k: i32) -> i32;
    }
}

// origin/main's exact kernel (sycl/dgpu_qwen4moe_mtp_moe.cpp, rows 1..=20), called when
// `crate::gpu::q4m_igpu_batch_kernels()` is false (every device but the PTL iGPU).
#[cfg(feature = "sycl")]
mod raw_dgpu {
    unsafe extern "C" {
        #[link_name = "laiath_qwen4moe_mtp_moe_q5k_dgpu"]
        pub fn laiath_qwen4moe_mtp_moe_q5k(
            routed: *const *const u8, shared: *const *const u8, router_w: *const f32, gate_inp_shexp: *const f32,
            x: *const f32, out: *mut f32, m: i32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sh_gate: *mut f32,
            sh_up: *mut f32, sh_act: *mut f32, sh_scalar: *mut f32, act: *mut f32, ctr: *mut u32, hidden: i32,
            ffn: i32, n_experts: i32, k: i32) -> i32;
    }
}

/// Rows per [`laiath_qwen4moe_mtp_moe_q5k`] call on this device: [`MTP_MOE_M_MAX`] on the PTL iGPU, main's 20
/// (`qwen4moe::dgpu_caps::MTP_MOE_M_MAX`) elsewhere.
#[cfg(feature = "sycl")]
#[inline]
pub fn mtp_moe_rows_cap() -> usize {
    crate::qwen4moe::q4m_cap(MTP_MOE_M_MAX, crate::qwen4moe::dgpu_caps::MTP_MOE_M_MAX)
}

/// Rows per call: 1..=80 (9..=80: the R-row path with the expert union, MTP batch).
pub const MTP_MOE_M_MAX: usize = 80;
/// Supported shape: (hidden, ffn, n_experts, k).
pub const MTP_MOE_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// One Q5_K SOA view (fp16 `d`, fp16 `dmin`, 12 B scales, 32 B qh, 128 B qs per 256-block).
#[derive(Clone, Copy)]
pub struct Q5View {
    pub d: *const u8,
    pub dmin: *const u8,
    pub sc: *const u8,
    pub qh: *const u8,
    pub qs: *const u8,
}

/// Scratch of one call (see the kernel file comment for sizes); `ctr`: CTR_MIN = m u32 (one ticket per row); allocate
/// [`crate::qwen4moe::Q4M_MOE_CTR_WORDS`] words, zero at allocation (every call leaves them 0).
#[derive(Clone, Copy)]
pub struct MtpMoeScratch {
    pub logits: *mut f32,
    pub idx: *mut i32,
    pub wgt: *mut f32,
    pub sh_gate: *mut f32,
    pub sh_up: *mut f32,
    pub sh_act: *mut f32,
    pub sh_scalar: *mut f32,
    pub act: *mut f32,
    pub ctr: *mut u32,
}

/// The MTP block MoE (routed top-8 of 256 Q5_K experts + sigmoid-gated Q5_K shared expert, no residual) of `m`
/// rows of `x` into `out`, three launches (three device submissions at every m), bit-identical to the 13-launch route of `qwen4moe_mtp.rs`
/// `mtp_moe_q5k` (batched + q5k-mrow arms). `routed` = expert-major gate, up, down views; `shared` = shared-expert
/// gate, up, down views; row r equals the m = 1 call on row r. -4 on any other shape, m outside 1..=80 or the pre-shuffled qh layout (`LAIATH_Q5K_SHUFFLE`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_mtp_moe_q5k(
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
    let igpu = crate::gpu::q4m_igpu_batch_kernels();
    let call = || unsafe {
        if igpu {
            raw::laiath_qwen4moe_mtp_moe_q5k(
                r.as_ptr(), sh.as_ptr(), router_w, gate_inp_shexp, x, out, m, s.logits, s.idx, s.wgt, s.sh_gate,
                s.sh_up, s.sh_act, s.sh_scalar, s.act, s.ctr, hidden, ffn, n_experts, k)
        } else {
            raw_dgpu::laiath_qwen4moe_mtp_moe_q5k(
                r.as_ptr(), sh.as_ptr(), router_w, gate_inp_shexp, x, out, m, s.logits, s.idx, s.wgt, s.sh_gate,
                s.sh_up, s.sh_act, s.sh_scalar, s.act, s.ctr, hidden, ffn, n_experts, k)
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_mtp_moe_q5k", "f32,q5_k", "f32", &format!("m={m}"), t0, dur);
    rc
}
