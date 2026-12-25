// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp GDN decode core in one launch (task 12-11-qwen38-flash-iq2-mtp, perf fusion F1 + the alpha/beta half of
//! F2): `laiath_qwen4exp_gdn_core_rows` replaces, for `m` decode rows of one layer, the F32 chain between the
//! attn_qkv / attn_gate projections and ssm_out (ssm_alpha / ssm_beta BF16 matvecs, `gdn_conv_decode::<F32>`,
//! `gdn_post_conv::<F32>`), bit for bit per row (gpu_qwen4exp_gdn_core_rows_test.rs; engine tests in
//! qwen4exp_verify.rs). Used by the AR decode (`gdn_forward`, m = 1) and the MTP verify (`gdn_rows`, m rows).
//! `LAIATH_Q4E_GDN_FUSED=0` (tuning rollback) keeps the per-launch chain.

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use crate::model::scratch::ScratchBuffers;
use crate::model::weights::{GdnWeights, ModelWeights};

const DTYPE_BF16: u32 = 30;

// The verify rows reach the fused core with m up to VERIFY_M_MAX (review 67c00b086, LOW-3).
const _: () = assert!(
    crate::model::forward::qwen4exp_verify::VERIFY_M_MAX <= laiath_kernels::qwen4exp_gdn::GDN_CORE_ROWS_MAX_M
);

#[cfg(test)]
thread_local! {
    /// Test override of the knob (None = the environment).
    pub(crate) static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LAIATH_Q4E_GDN_FUSED` (default on; `0` = the per-launch chain).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE.with(|f| f.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4E_GDN_FUSED").ok().as_deref() != Some("0"))
}

/// True when the fused core can replace the chain of this layer for `m` rows: qwen4exp, the kernel's shape,
/// `m` in 1..=GDN_CORE_ROWS_MAX_M, BF16 ssm_alpha / ssm_beta on the plain AOS route, the f32 decode branch
/// (`gdn_decode_split_ok`), resident state buffers of the kernel's size, the kernel's pointer alignment (16 B:
/// ssm_alpha, ssm_beta, ssm_conv1d, ssm_norm and the state buffers; 4 B: ssm_a, ssm_dt_bias), and the knob on.
/// A layer it refuses runs the per-launch chain instead of failing in the kernel's -4 (review 67c00b086, LOW-3).
pub(crate) fn core_ok(gdn: &GdnWeights, weights: &ModelWeights, buf: &ScratchBuffers, m: usize) -> bool {
    let (nqk, nv, sk, hid) = laiath_kernels::qwen4exp_gdn::GDN_CORE_ROWS_SHAPE;
    let cfg = weights.config.gdn();
    let a16 = (gdn.ssm_alpha.as_ptr() as usize)
        | (gdn.ssm_beta.as_ptr() as usize)
        | (gdn.ssm_conv1d.as_ptr() as usize)
        | (gdn.ssm_norm.as_ptr() as usize)
        | (buf.gdn_state.as_ptr() as usize)
        | (buf.conv_state_gpu.as_ptr() as usize)
        | (buf.conv_state_new.as_ptr() as usize);
    let a4 = (gdn.ssm_a.as_ptr() as usize) | (gdn.ssm_dt_bias.as_ptr() as usize);
    weights.config.arch_tag() == crate::model::config::ModelArch::Qwen4Exp
        && enabled()
        && (1..=laiath_kernels::qwen4exp_gdn::GDN_CORE_ROWS_MAX_M).contains(&m)
        && a16 & 15 == 0
        && a4 & 3 == 0
        && (cfg.n_qk_heads, cfg.n_v_heads, cfg.s_k, cfg.s_v, cfg.conv_kernel, weights.hidden_size) == (nqk, nv, sk, sk, 4, hid)
        && gdn.ssm_alpha_dtype == DTYPE_BF16
        && gdn.ssm_beta_dtype == DTYPE_BF16
        && gdn.ssm_alpha_kq_soa.is_none()
        && gdn.ssm_beta_kq_soa.is_none()
        && super::gdn::gdn_decode_split_ok(gdn, weights, buf)
        && buf.gdn_state.len() >= nv * sk * sk
        && buf.conv_state_gpu.len() >= cfg.qkv_dim() * 3
        && buf.conv_state_new.len() >= cfg.qkv_dim() * 3
}

/// The fused core over `m` rows on the resident state in `buf` (`buf.gdn_state` in place, conv state read from
/// `buf.conv_state_gpu`, the tail after the last row written to `buf.conv_state_new`, then the handles swap as
/// `gdn_conv_decode` does). `x` [m, hidden] (attn-norm rows), `qkv` [m, qkv_dim], `gate` [m, v_dim] (raw
/// projections), `out` [m, v_dim] (the ssm_out input). `slots[t]` = (state, conv) device buffers that receive the
/// state after row t (t < m - 1), or empty. Same per-call flag resets as `gdn_decode_mid_f32`.
/// Only valid when [`core_ok`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn core_rows(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    _gpu: &GpuDevice,
    m: usize,
    x: *const f32,
    qkv: *const f32,
    gate: *const f32,
    out: *mut f32,
    slots: &[(*mut f32, *mut f32)],
) -> Result<()> {
    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);
    crate::model::forward::qwen::phase_state::set_gdn_prep_fused_saved_conv(false);
    buf.scratch_bf16_fresh = false;
    let cfg = weights.config.gdn();
    anyhow::ensure!(slots.is_empty() || slots.len() + 1 >= m, "qwen4exp gdn core: {} slots for {m} rows", slots.len());
    let ss: Vec<*mut f32> = slots.iter().map(|s| s.0).collect();
    let sc: Vec<*mut f32> = slots.iter().map(|s| s.1).collect();
    let (ssp, scp) = if slots.is_empty() || m < 2 {
        (std::ptr::null(), std::ptr::null())
    } else {
        (ss.as_ptr(), sc.as_ptr())
    };
    // scale exactly as gdn_post_conv computes it
    let scale = 1.0 / (cfg.s_k as f32).sqrt();
    let rc = unsafe {
        laiath_kernels::qwen4exp_gdn::laiath_qwen4exp_gdn_core_rows(
            x, gdn.ssm_alpha.as_ptr() as *const u16, gdn.ssm_beta.as_ptr() as *const u16, qkv, gate,
            gdn.ssm_conv1d.as_ptr(), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
            buf.conv_state_gpu.as_ptr(), buf.conv_state_new.as_mut_ptr(), buf.gdn_state.as_mut_ptr(), out, ssp, scp,
            cfg.n_qk_heads as i32, cfg.n_v_heads as i32, cfg.s_k as i32, weights.hidden_size as i32, m as i32,
            scale, 1e-6,
        )
    };
    if rc != 0 {
        anyhow::bail!("qwen4exp gdn core rows (laiath_qwen4exp_gdn_core_rows) m={m} rc={rc}");
    }
    static T: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !T.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=q4e_gdn_core_rows tier=fast kernel=esimd_qwen4exp_gdn_core_rows");
    }
    std::mem::swap(&mut buf.conv_state_gpu, &mut buf.conv_state_new);
    Ok(())
}
