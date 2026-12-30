// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4exp hyper-connection (hc) mix kernels in sycl/esimd_hc_mix.cpp.
//
// Design: LAIATH PR #1795 (task 11-10-qwen38-flash-next-iq2xs-s1-quality, K5-hc_mix.md)
// (plan.md section 7 item K5, contract C-HC). The residual is f32 `[ntok, hc, n_embd]`
// (stream-major per token). `hc` must be 4. Return codes: 0 ok, -4 bad shape / argument,
// -1..-3 SYCL / std / foreign exception. Uses the global queue (no queue parameter).
// The W_down / W_up projections between these calls are K4 (`crate::bf16w`).

/// Combine mode: residual is read only (norm of the current residual).
pub const HC_MODE_NORM_ONLY: i32 = 0;
/// Combine mode: `res[t,s,:] += block_out[t,:] * 2*sigmoid(inj_prev[t,s] / hc)`.
pub const HC_MODE_COMBINE: i32 = 1;
/// Combine mode: `res[t,s,:] = block_out[t,:]` (embedding broadcast to every stream).
pub const HC_MODE_INIT: i32 = 2;

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_esimd_hc_combine_norm(
            mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32,
            gamma: *const f32, w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16,
            inj_out: *mut f32, ntok: i32, hc: i32, n_embd: i32, eps: f32,
        ) -> i32;
        pub fn laiath_esimd_hc_combine_norm_rms(
            mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32,
            gamma: *const f32, w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16,
            inj_out: *mut f32, rms_out: *mut f32, ntok: i32, hc: i32, n_embd: i32, eps: f32,
        ) -> i32;
        pub fn laiath_esimd_hc_up_collapse(
            res: *const f32, rms_inv: *const f32, gamma: *const f32, lo_bf16: *const u16, w_up: *const u16,
            mixed: *mut f32, mixed_bf16: *mut u16, ntok: i32, hc: i32, n_embd: i32, low_rank: i32,
        ) -> i32;
        pub fn laiath_esimd_hc_lowrank_act(lo: *mut f32, lo_bf16: *mut u16, n: i32, hc: i32) -> i32;
        pub fn laiath_esimd_hc_combine_norm_rms_moe(
            res: *mut f32, s_blk: *const f32, down: *const f32, pos: *const i32, wgt: *const f32, inj_prev: *const f32,
            gamma: *const f32, w_inject: *const u16, xn_bf16: *mut u16, inj_out: *mut f32, rms_out: *mut f32,
            ntok: i32, hc: i32, n_embd: i32, eps: f32,
        ) -> i32;
        pub fn laiath_h_moe_defer_arm(on: i32);
        pub fn laiath_h_moe_defer_pending(down: *mut *const f32, pos: *mut *const i32, wgt: *mut *const f32, m: *mut i32) -> i32;
        pub fn laiath_h_moe_defer_flush(down: *const f32, pos: *const i32, wgt: *const f32, out: *mut f32, m: i32) -> i32;
        pub fn laiath_esimd_hc_pre(
            xn: *const f32, gate: *const f32, mixed_f32: *mut f32, mixed_bf16: *mut u16,
            ntok: i32, hc: i32, n_embd: i32,
        ) -> i32;
        pub fn laiath_esimd_hc_bcde_fused(
            xn: *const f32, w_down: *const u16, w_up: *const u16, lo: *mut f32, mixed: *mut f32,
            ntok: i32, hc: i32, n_embd: i32, low_rank: i32,
        ) -> i32;
    }
}

/// Shape `laiath_esimd_hc_bcde_fused` supports: (hc, n_embd, low_rank) of qwen4exp.
pub const HC_BCDE_FUSED_SHAPE: (usize, usize, usize) = (4, 2560, 320);

/// `LAIATH_HC_BCDE_FUSED` (tuning, default on): `0` is the rollback to the four-launch hc steps B-E
/// chain (bf16w down, `hc_lowrank_act`, bf16w up, `hc_pre`); anything else / unset uses
/// [`laiath_esimd_hc_bcde_fused`]. Read once.
pub fn hc_bcde_fused_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_HC_BCDE_FUSED").map(|v| v.trim() != "0").unwrap_or(true))
}

/// Residual update + grouped RMSNorm + inject logits, one work-group per token.
///
/// `mode` is one of `HC_MODE_*`. `gamma` (`[hc*n_embd]` f32, the folded `1 + w`) null skips the
/// norm; `w_inject` (`[hc, hc*n_embd]` bf16 bits) null skips the inject dot (non-null needs
/// `gamma` and `inj_out`). `xn_f32` / `xn_bf16` (`[ntok, hc, n_embd]`) may each be null.
/// `inj_prev` / `inj_out` are `[ntok, hc]` raw logits and must be different buffers.
/// `n_embd % 512 == 0 && n_embd <= 4096`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_hc_combine_norm(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32,
    gamma: *const f32, w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16,
    inj_out: *mut f32, ntok: i32, hc: i32, n_embd: i32, eps: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_hc_combine_norm(
                mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out,
                ntok, hc, n_embd, eps)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_hc_combine_norm(
            mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out,
            ntok, hc, n_embd, eps)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("mode={mode} ntok={ntok} hc={hc} n_embd={n_embd}");
    crate::trace::record("laiath_esimd_hc_combine_norm", "f32,bf16", "f32", &shape, t0, dur);
    rc
}

/// [`laiath_esimd_hc_combine_norm`] plus `rms_out` (`[ntok, hc]` f32, nullable, needs `gamma`): the per-(token,
/// stream) `1/rms` such that `xn[t,s,j] == (res[t,s,j] * rms_out[t,s]) * gamma[s*n_embd + j]` bit for bit.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_hc_combine_norm_rms(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32,
    gamma: *const f32, w_inject: *const u16, xn_f32: *mut f32, xn_bf16: *mut u16,
    inj_out: *mut f32, rms_out: *mut f32, ntok: i32, hc: i32, n_embd: i32, eps: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_hc_combine_norm_rms(
                mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out,
                ntok, hc, n_embd, eps)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_hc_combine_norm_rms(
            mode, res, block_out, inj_prev, gamma, w_inject, xn_f32, xn_bf16, inj_out, rms_out,
            ntok, hc, n_embd, eps)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("mode={mode} ntok={ntok} hc={hc} n_embd={n_embd} rms");
    crate::trace::record("laiath_esimd_hc_combine_norm_rms", "f32,bf16", "f32", &shape, t0, dur);
    rc
}

/// Prefill fused up projection + collapse (XMX DPAS):
/// `mixed[t,j] = (1/hc) * sum_s xn[t,s,j] * sigmoid(lo_bf16[t,:] . w_up[s*n_embd + j,:])` with
/// `xn = (res * rms_inv[t,s]) * gamma` recomputed in f32 (bit-identical to combine_norm's xn); the gate never
/// touches memory. `res` `[ntok, hc, n_embd]`, `rms_inv` `[ntok, hc]`, `gamma` `[hc*n_embd]`, `lo_bf16`
/// `[ntok, low_rank]`, `w_up` `[hc*n_embd, low_rank]` (bf16 bits), `mixed` `[ntok, n_embd]`, `mixed_bf16`
/// (nullable) its RNE bf16 copy.
/// `hc == 4`, `low_rank == 256`, `n_embd % 8 == 0`, `res` / `lo_bf16` / `w_up` 64 B aligned, else -4.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_hc_up_collapse(
    res: *const f32, rms_inv: *const f32, gamma: *const f32, lo_bf16: *const u16, w_up: *const u16,
    mixed: *mut f32, mixed_bf16: *mut u16, ntok: i32, hc: i32, n_embd: i32, low_rank: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_hc_up_collapse(res, rms_inv, gamma, lo_bf16, w_up, mixed, mixed_bf16, ntok, hc, n_embd, low_rank)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_hc_up_collapse(res, rms_inv, gamma, lo_bf16, w_up, mixed, mixed_bf16, ntok, hc, n_embd, low_rank)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("ntok={ntok} hc={hc} n_embd={n_embd} low_rank={low_rank}");
    crate::trace::record("laiath_esimd_hc_up_collapse", "f32,bf16", "f32", &shape, t0, dur);
    rc
}

/// `lo[i] = silu(lo[i] / hc)` in place over `n` elements (`n = ntok * low_rank`);
/// `lo_bf16` (nullable) receives the RNE bf16 copy.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_hc_lowrank_act(lo: *mut f32, lo_bf16: *mut u16, n: i32, hc: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_hc_lowrank_act(lo, lo_bf16, n, hc) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_hc_lowrank_act(lo, lo_bf16, n, hc) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} hc={hc}");
    crate::trace::record("laiath_esimd_hc_lowrank_act", "f32", "f32", &shape, t0, dur);
    rc
}

/// Stream collapse: `mixed[t,j] = (1/hc) * sum_s xn[t,s,j] * sigmoid(gate[t,s,j])`.
/// `xn`, `gate` `[ntok, hc, n_embd]`; `mixed_f32` / `mixed_bf16` `[ntok, n_embd]`, at least one
/// non-null. `n_embd % 64 == 0`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_hc_pre(
    xn: *const f32, gate: *const f32, mixed_f32: *mut f32, mixed_bf16: *mut u16,
    ntok: i32, hc: i32, n_embd: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_hc_pre(xn, gate, mixed_f32, mixed_bf16, ntok, hc, n_embd) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_hc_pre(xn, gate, mixed_f32, mixed_bf16, ntok, hc, n_embd) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("ntok={ntok} hc={hc} n_embd={n_embd}");
    crate::trace::record("laiath_esimd_hc_pre", "f32", "f32", &shape, t0, dur);
    rc
}

/// Mix steps B-E in two launches (task 12-11 F4): `lo = silu((w_down . rne(xn)) / 4)` (written to `lo`,
/// `[ntok, low_rank]`), `mixed[t,j] = (1/4) * sum_s xn[t,s,j] * sigmoid(w_up[s*n_embd + j] . rne(lo[t]))`,
/// bit-identical per row to `laiath_bf16w_matvec_f32io_m` (down) + [`laiath_esimd_hc_lowrank_act`] +
/// `laiath_bf16w_matvec_f32io_m` (up) + [`laiath_esimd_hc_pre`]. `xn` `[ntok, hc, n_embd]`, `w_down` bf16
/// `[low_rank, hc*n_embd]`, `w_up` bf16 `[hc*n_embd, low_rank]`, `mixed` `[ntok, n_embd]`.
/// Only [`HC_BCDE_FUSED_SHAPE`], `1 <= ntok <= 8`, `xn` / `lo` / `w_*` 16 B and `mixed` 8 B aligned; else -4
/// without launching.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_hc_bcde_fused(
    xn: *const f32, w_down: *const u16, w_up: *const u16, lo: *mut f32, mixed: *mut f32,
    ntok: i32, hc: i32, n_embd: i32, low_rank: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_hc_bcde_fused(xn, w_down, w_up, lo, mixed, ntok, hc, n_embd, low_rank) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_hc_bcde_fused(xn, w_down, w_up, lo, mixed, ntok, hc, n_embd, low_rank) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("ntok={ntok} hc={hc} n_embd={n_embd} low_rank={low_rank}");
    crate::trace::record("laiath_esimd_hc_bcde_fused", "f32,bf16", "f32", &shape, t0, dur);
    rc
}

/// q4m-dec-H4 LAIATH_H_MOE_DEFER: a routed MoE prefill combine that was skipped (down rows f32, pos / wgt `[m, 8]`).
#[derive(Clone, Copy, Debug)]
pub struct MoeDeferred {
    pub down: *const f32,
    pub pos: *const i32,
    pub wgt: *const f32,
    pub m: usize,
}

/// Arm (`true`) the next routed MoE prefill call to skip its combine and record it (see esimd_hc_mix.cpp).
#[cfg(feature = "sycl")]
pub fn h_moe_defer_arm(on: bool) {
    unsafe { raw::laiath_h_moe_defer_arm(on as i32) }
}

/// The record of the armed routed call (once), or `None` if it did not defer (then its `out` holds the combine).
#[cfg(feature = "sycl")]
pub fn h_moe_defer_pending() -> Option<MoeDeferred> {
    let (mut d, mut p, mut w, mut m) = (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0i32);
    let h = unsafe { raw::laiath_h_moe_defer_pending(&mut d, &mut p, &mut w, &mut m) };
    (h != 0).then_some(MoeDeferred { down: d, pos: p, wgt: w, m: m as usize })
}

/// Run a deferred combine into `out` (`[m, 2048]`, overwritten), the normal path's kernel. rc as the other entries.
///
/// # Safety
/// `d` must come from [`h_moe_defer_pending`] with its scratch still intact; `out` must hold `m * 2048` f32.
#[cfg(feature = "sycl")]
pub unsafe fn h_moe_defer_flush(d: &MoeDeferred, out: *mut f32) -> i32 {
    unsafe { raw::laiath_h_moe_defer_flush(d.down, d.pos, d.wgt, out, d.m as i32) }
}

/// [`laiath_esimd_hc_combine_norm_rms`] in COMBINE mode whose block_out is `fl(C + s_blk)`, C the deferred combine `d`.
///
/// # Safety
/// As [`laiath_esimd_hc_combine_norm_rms`]; `d` as in [`h_moe_defer_flush`], `d.m == ntok`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_hc_combine_norm_rms_moe(
    res: *mut f32, s_blk: *const f32, d: &MoeDeferred, inj_prev: *const f32, gamma: *const f32, w_inject: *const u16,
    xn_bf16: *mut u16, inj_out: *mut f32, rms_out: *mut f32, ntok: i32, hc: i32, n_embd: i32, eps: f32,
) -> i32 {
    if d.m != ntok as usize {
        return -4;
    }
    let t0 = crate::trace::enabled().then(crate::trace::now_ns);
    let rc = unsafe {
        raw::laiath_esimd_hc_combine_norm_rms_moe(
            res, s_blk, d.down, d.pos, d.wgt, inj_prev, gamma, w_inject, xn_bf16, inj_out, rms_out, ntok, hc, n_embd, eps)
    };
    if let Some(t0) = t0 {
        crate::trace::sync_if_enabled();
        let dur = crate::trace::now_ns() - t0;
        crate::trace::record("laiath_esimd_hc_combine_norm_rms_moe", "f32,bf16", "f32", &format!("ntok={ntok} hc={hc} n_embd={n_embd}"), t0, dur);
    }
    rc
}
