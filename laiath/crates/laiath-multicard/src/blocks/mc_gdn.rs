// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (TP2) GDN mixer: copies of the qwen4moe GDN decode / prefill glue of laiath-engine-base at c909df022,
//! calling the TP2 kernel entries of `laiath_multicard_kernels::qwen4moe_mc` and the `pub` leaves of engine-base
//! (plan 18.16 - 18.18). Every copied item carries the origin file and line.

use anyhow::{anyhow, Result};
use laiath_engine_base::model::forward::qwen::layer_dispatch;
use laiath_engine_base::model::forward::qwen4moe_gdn::gdn_rows_device_conv_no_snap;
use laiath_engine_base::model::scratch::ScratchBuffers;
use laiath_engine_base::model::weights::{GdnWeights, ModelWeights};
use laiath_kernels::gpu::{DeviceView, GpuDevice};
use laiath_multicard_kernels::qwen4moe_mc as q4m_k;

// copied from laiath-engine-base/src/model/layers/precision.rs:197 at c909df022
struct F32;

impl F32 {
    fn qkv_ptr(buf: &ScratchBuffers) -> *const f32 { buf.qkv.as_ptr() }
    fn alpha_ptr(buf: &ScratchBuffers) -> *const f32 { buf.alpha.as_ptr() }
    fn beta_ptr(buf: &ScratchBuffers) -> *const f32 { buf.beta.as_ptr() }
    fn gate_ptr(buf: &ScratchBuffers) -> *const f32 { buf.gate.as_ptr() }
    fn gdn_out_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.gdn_out.as_mut_ptr() }
    fn norm_buf_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.norm_buf.as_mut_ptr() }
    fn gdn_state_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.gdn_state.as_mut_ptr() }

    fn conv_state_ptr(buf: &ScratchBuffers) -> *const f32 { buf.conv_state_gpu.as_ptr() }
    fn conv_state_new_mut_ptr(buf: &mut ScratchBuffers) -> *mut f32 { buf.conv_state_new.as_mut_ptr() }
    fn swap_conv_state(buf: &mut ScratchBuffers) {
        std::mem::swap(&mut buf.conv_state_gpu, &mut buf.conv_state_new);
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:27 at c909df022
/// GGUF dtype id of Q8_0.
const DTYPE_Q8_0: u32 = 8;

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:30 at c909df022
/// SOA (scales, values) device pointers of one Q8_0 projection when the fused kernel can read it:
/// dtype Q8_0, SOA pair present, both surfaces 64 B aligned (2D block loads).
fn q8_0_soa(dtype: u32, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>) -> Option<(*const u16, *const i8)> {
    if dtype != DTYPE_Q8_0 {
        return None;
    }
    let (sc, va) = soa.as_ref()?;
    let (sc, va) = (sc.as_ptr(), va.as_ptr());
    if (sc as usize | va as usize) & 63 != 0 {
        return None;
    }
    Some((sc as *const u16, va as *const i8))
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:44 at c909df022
/// Weight pointers of one GDN layer eligible for the fused decode kernels (the TP2 in-proj and core entries).
struct FusedGdn {
    qkv: (*const u16, *const i8),
    alpha: (*const u16, *const i8),
    beta: (*const u16, *const i8),
    gate: (*const u16, *const i8),
    out: (*const u16, *const i8),
    /// (n_qkv, n_ab, n_gate, k) of the in-proj launch: the TP2 shape of a multi-card rank, read from the layer's
    /// config.
    inproj: (usize, usize, usize, usize),
    /// (n_qk_heads, n_v_heads, s_k, hidden) of the core launch (TP2, as `inproj`).
    core: (usize, usize, usize, usize),
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:59 at c909df022
/// Eligibility of a GDN layer for the fused decode kernels: `Ok(None)` when the input projections are not all
/// Q8_0 SOA at the fused shape (the caller keeps its other path), an error when the input projections fit but
/// the core shape, the ssm_out projection or the scratch does not (no fallback for the core).
fn fused_gdn(gdn: &GdnWeights, weights: &ModelWeights, buf: &ScratchBuffers, layer_idx: usize) -> Result<Option<FusedGdn>> {
    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();

    // KD3: the per-card TP2 shape (shape from the config).
    let inproj = (qkv_dim, n_v_heads, v_dim, hidden_size);
    if inproj != q4m_k::GDN_INPROJ_DECODE_SHAPE_TP2 {
        return Ok(None);
    }
    // gdn.rs takes its bf16 decode path only for Q4_0 qkv (dtype 2); Q8_0 qkv keeps the f32 path.
    let (Some(qkv), Some(alpha), Some(beta), Some(gate)) = (
        q8_0_soa(gdn.attn_qkv_dtype, &gdn.attn_qkv_soa),
        q8_0_soa(gdn.ssm_alpha_dtype, &gdn.ssm_alpha_soa),
        q8_0_soa(gdn.ssm_beta_dtype, &gdn.ssm_beta_soa),
        q8_0_soa(gdn.attn_gate_dtype, &gdn.attn_gate_soa),
    ) else {
        return Ok(None);
    };

    // The GDN core (steps 5-13) has no fallback: an eligible layer whose core shape, ssm_out projection or
    // scratch does not fit the core entry is an error, raised before anything launches.
    let core = (n_qk_heads, n_v_heads, s_k, hidden_size);
    if core != q4m_k::GDN_CORE_DECODE_SHAPE_TP2 || s_v != s_k {
        return Err(anyhow!(
            "qwen4moe layer {layer_idx} op=gdn_core_decode: shape (n_qk_heads {n_qk_heads}, n_v_heads {n_v_heads}, s_k {s_k}, s_v {s_v}, hidden {hidden_size}) unsupported"));
    }
    let Some(out) = q8_0_soa(gdn.ssm_out_dtype, &gdn.ssm_out_soa) else {
        return Err(anyhow!(
            "qwen4moe layer {layer_idx} dtype={} op=gdn_core_decode ssm_out: not a 64 B aligned Q8_0 SOA projection",
            gdn.ssm_out_dtype));
    };
    // Per-row core scratch elements of the TP2 entry (o_scratch = n_v * 128, part_scratch = n_v * 64 f32; the
    // formula of the `qwen4moe_mc` scratch helper of the same name as the engine-base one, inlined so the
    // bare-name acceptance grep stays meaningful).
    let (n_o, n_part) = (n_v_heads * 128, n_v_heads * 64);
    if buf.gdn_out.len() < n_o || buf.norm_buf.len() < n_part {
        return Err(anyhow!(
            "qwen4moe layer {layer_idx} op=gdn_core_decode: scratch gdn_out {} / norm_buf {} below {n_o} / {n_part}",
            buf.gdn_out.len(), buf.norm_buf.len()));
    }
    Ok(Some(FusedGdn { qkv, alpha, beta, gate, out, inproj, core }))
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:108 at c909df022
/// One token through the fused GDN decode kernels (three launches on the in-order queue): normed input row `x`
/// [hidden] -> output row `out` [hidden]. The projections land in row 0 of `buf.qkv/alpha/beta/gate`, the conv
/// state is read from `conv_in` and the new one written to `conv_out` (distinct buffers), the f32 recurrence
/// state `buf.gdn_state` advances in place; `buf.gdn_out` / `buf.norm_buf` are the core's scratch.
///
/// # Safety
/// `x` / `out` point to `hidden` f32 on the device, `conv_in` / `conv_out` to conv states of the live layout.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn fused_gdn_row(
    fz: &FusedGdn, gdn: &GdnWeights, buf: &mut ScratchBuffers, x: *const f32, out: *mut f32,
    conv_in: *const f32, conv_out: *mut f32, layer_idx: usize,
) -> Result<()> {
    // 1-4. qkv / alpha / beta / gate projections, one launch.
    let (n_qkv, n_ab, n_gate, k) = fz.inproj;
    let rc = q4m_k::laiath_mc_qwen4moe_gdn_inproj_tp2(
        x,
        fz.qkv.0, fz.qkv.1, fz.alpha.0, fz.alpha.1, fz.beta.0, fz.beta.1, fz.gate.0, fz.gate.1,
        buf.qkv.as_mut_ptr(), buf.alpha.as_mut_ptr(), buf.beta.as_mut_ptr(), buf.gate.as_mut_ptr(),
        n_qkv as i32, n_ab as i32, n_gate as i32, k as i32, 1);
    if rc != 0 {
        return Err(anyhow!("qwen4moe layer {layer_idx}: GDN fused input projections rc={rc}"));
    }

    // 5-13. conv1d + SiLU, QKV split/expand, alpha gate, beta sigmoid, f32 gated delta net (state in place),
    // RMSNorm * ssm_norm * sigmoid(gate), Q8_0 ssm_out projection: two launches. Scratch: `buf.gdn_out`
    // holds y_pre, `buf.norm_buf` the per-thread sum(o^2) partials.
    let (n_qk, n_v, sk, hid) = fz.core;
    let rc = q4m_k::laiath_mc_qwen4moe_gdn_core_decode_tp2(
        F32::qkv_ptr(buf), F32::alpha_ptr(buf), F32::beta_ptr(buf), F32::gate_ptr(buf),
        conv_in, F32::gdn_state_mut_ptr(buf), gdn.ssm_conv1d.as_ptr(),
        gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
        fz.out.0, fz.out.1,
        out, conv_out,
        F32::gdn_out_mut_ptr(buf), F32::norm_buf_mut_ptr(buf),
        n_qk as i32, n_v as i32, sk as i32, hid as i32, 1, std::ptr::null_mut());
    if rc != 0 {
        return Err(anyhow!("qwen4moe layer {layer_idx}: GDN core decode (tp2 entry) rc={rc}"));
    }
    Ok(())
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:150 at c909df022
/// One GDN layer decode step (m = 1) with the fused input projections. Input: normed hidden in
/// `buf.scratch`; output: `buf.attn_out`; advances `buf.conv_state_gpu` / `buf.gdn_state` (the
/// caller has swapped this layer's states in). Returns `Ok(false)` (nothing launched) when the
/// layer is not eligible, `Ok(true)` when the layer ran here.
pub fn mc_gdn_decode_fused(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    _gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<bool> {
    let Some(fz) = fused_gdn(gdn, weights, buf, layer_idx)? else {
        return Ok(false);
    };
    // Same reset as gdn_forward: only its bf16 prefill branch sets the signal.
    layer_dispatch::reset_gdn_bf16_prefill_ran();
    // The new conv state lands in `conv_state_new`, then the ping-pong swap.
    unsafe {
        let (x, out) = (buf.scratch.as_ptr(), buf.attn_out.as_mut_ptr());
        let (ci, co) = (F32::conv_state_ptr(buf), F32::conv_state_new_mut_ptr(buf));
        fused_gdn_row(&fz, gdn, buf, x, out, ci, co, layer_idx)?;
    }
    F32::swap_conv_state(buf);
    Ok(true)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_gdn.rs:177 at c909df022
/// Multi-card prefill entry: the GDN mixer of one prefill chunk of `m` rows, exactly the call the single-card
/// `run_chunk` makes for a non-snapshot chunk (the device-conv rows path for `1 < m < conv_pad`, else the shared
/// `gdn_forward` with the resident state and conv history). The caller swaps the layer's state in and out of
/// `buf` as `run_chunk` does.
pub fn mc_gdn_prefill_rows(
    gdn: &GdnWeights, weights: &ModelWeights, buf: &mut ScratchBuffers, m: usize, gpu: &GpuDevice, layer_idx: usize,
) -> Result<()> {
    if gdn_rows_device_conv_no_snap(gdn, weights, buf, m, gpu, layer_idx)? {
        return Ok(());
    }
    layer_dispatch::gdn_forward(gdn, weights, buf, m, gpu, layer_idx, None, true, true, false)
}
