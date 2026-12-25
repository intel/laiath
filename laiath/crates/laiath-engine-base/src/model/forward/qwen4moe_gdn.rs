// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe GDN decode (m = 1, f32 path): the four input projections in ONE launch, the rest of the
//! layer (the GDN core) in TWO launches.
//!
//! Qwen4Moe-only copy of the single-token f32 decode path of the shared `gdn_forward`
//! (layers/gdn.rs, gpu-resident state, `scratch_bf16_live`), entered from `decode_step_qwen4moe`
//! (forward/qwen4moe.rs). Steps 1-4: the four Q8_0 SOA matvecs (qkv 8192, alpha 32, beta 32, gate 4096
//! rows over the same normed x[2048]) run as one `laiath_qwen4moe_gdn_inproj_decode` launch reading the
//! four SOA weight buffers in place. Steps 5-13 (conv1d+SiLU, QKV split/expand, gate + beta sigmoid, f32
//! GDN recurrence, RMSNorm + sigmoid output gate, Q8_0 ssm_out projection) run as
//! `laiath_qwen4moe_gdn_core_decode` (two launches, same state / conv state layouts and ping-pong).
//! Layers whose input projections are not all Q8_0 SOA at that shape return `Ok(false)` without
//! launching anything, and the caller runs the shared `gdn_forward`; an eligible layer whose ssm_out is
//! not a 64 B aligned Q8_0 SOA projection is an error (no fallback).

#![cfg(feature = "sycl")]

use anyhow::{anyhow, Result};
use laiath_kernels::gpu::{DeviceView, GpuDevice};
use laiath_kernels::qwen4moe as q4m_k;

use crate::model::layers::precision::{GdnPrecision, F32};
use crate::model::scratch::ScratchBuffers;
use crate::model::weights::{GdnWeights, ModelWeights};

use super::qwen4moe_verify::{igpu_verify_rowloop_refuse, RowSnapLayer};

/// GGUF dtype id of Q8_0.
const DTYPE_Q8_0: u32 = 8;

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

/// Weight pointers of one GDN layer eligible for the fused decode kernels (`laiath_qwen4moe_gdn_inproj_decode`
/// + `laiath_qwen4moe_gdn_core_decode`).
pub(crate) struct FusedGdn {
    pub(crate) qkv: (*const u16, *const i8),
    pub(crate) alpha: (*const u16, *const i8),
    pub(crate) beta: (*const u16, *const i8),
    pub(crate) gate: (*const u16, *const i8),
    pub(crate) out: (*const u16, *const i8),
}

/// Eligibility of a GDN layer for the fused decode kernels: `Ok(None)` when the input projections are not all
/// Q8_0 SOA at the fused shape (the caller keeps its other path), an error when the input projections fit but
/// the core shape, the ssm_out projection or the scratch does not (no fallback for the core).
pub(crate) fn fused_gdn(gdn: &GdnWeights, weights: &ModelWeights, buf: &ScratchBuffers, layer_idx: usize) -> Result<Option<FusedGdn>> {
    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();

    if (qkv_dim, n_v_heads, v_dim, hidden_size) != q4m_k::GDN_INPROJ_DECODE_SHAPE {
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
    // scratch does not fit `laiath_qwen4moe_gdn_core_decode` is an error, raised before anything launches.
    let (n_qk, n_v, sk, hid) = q4m_k::GDN_CORE_DECODE_SHAPE;
    if (n_qk_heads, n_v_heads, s_k, s_v, hidden_size) != (n_qk, n_v, sk, sk, hid) {
        return Err(anyhow!(
            "qwen4moe layer {layer_idx} op=gdn_core_decode: shape (n_qk_heads {n_qk_heads}, n_v_heads {n_v_heads}, s_k {s_k}, s_v {s_v}, hidden {hidden_size}) unsupported"));
    }
    let Some(out) = q8_0_soa(gdn.ssm_out_dtype, &gdn.ssm_out_soa) else {
        return Err(anyhow!(
            "qwen4moe layer {layer_idx} dtype={} op=gdn_core_decode ssm_out: not a 64 B aligned Q8_0 SOA projection",
            gdn.ssm_out_dtype));
    };
    let (n_o, n_part) = q4m_k::GDN_CORE_DECODE_SCRATCH;
    if buf.gdn_out.len() < n_o || buf.norm_buf.len() < n_part {
        return Err(anyhow!(
            "qwen4moe layer {layer_idx} op=gdn_core_decode: scratch gdn_out {} / norm_buf {} below {n_o} / {n_part}",
            buf.gdn_out.len(), buf.norm_buf.len()));
    }
    Ok(Some(FusedGdn { qkv, alpha, beta, gate, out }))
}

/// One token through the fused GDN decode kernels (three launches on the in-order queue): normed input row `x`
/// [hidden] -> output row `out` [hidden]. The projections land in row 0 of `buf.qkv/alpha/beta/gate`, the conv
/// state is read from `conv_in` and the new one written to `conv_out` (distinct buffers), the f32 recurrence
/// state `buf.gdn_state` advances in place; `buf.gdn_out` / `buf.norm_buf` are the core's scratch.
///
/// # Safety
/// `x` / `out` point to `hidden` f32 on the device, `conv_in` / `conv_out` to conv states of the live layout.
#[allow(clippy::too_many_arguments)]
unsafe fn fused_gdn_row(
    fz: &FusedGdn, gdn: &GdnWeights, buf: &mut ScratchBuffers, x: *const f32, out: *mut f32,
    conv_in: *const f32, conv_out: *mut f32, layer_idx: usize,
) -> Result<()> {
    // 1-4. qkv / alpha / beta / gate projections, one launch.
    let (n_qkv, n_ab, n_gate, k) = q4m_k::GDN_INPROJ_DECODE_SHAPE;
    let rc = q4m_k::laiath_qwen4moe_gdn_inproj_decode(
        x,
        fz.qkv.0, fz.qkv.1, fz.alpha.0, fz.alpha.1, fz.beta.0, fz.beta.1, fz.gate.0, fz.gate.1,
        buf.qkv.as_mut_ptr(), buf.alpha.as_mut_ptr(), buf.beta.as_mut_ptr(), buf.gate.as_mut_ptr(),
        n_qkv as i32, n_ab as i32, n_gate as i32, k as i32);
    if rc != 0 {
        return Err(anyhow!("qwen4moe layer {layer_idx}: GDN fused input projections rc={rc}"));
    }

    // 5-13. conv1d + SiLU, QKV split/expand, alpha gate, beta sigmoid, f32 gated delta net (state in place),
    // RMSNorm * ssm_norm * sigmoid(gate), Q8_0 ssm_out projection: two launches
    // (`laiath_qwen4moe_gdn_core_decode`, kernel_optimizer q4m_s1p_gdn_core_decode_r1). Scratch: `buf.gdn_out`
    // holds y_pre [4096], `buf.norm_buf` the per-thread sum(o^2) partials [2048].
    let (n_qk, n_v, sk, hid) = q4m_k::GDN_CORE_DECODE_SHAPE;
    let rc = q4m_k::laiath_qwen4moe_gdn_core_decode(
        F32::qkv_ptr(buf), F32::alpha_ptr(buf), F32::beta_ptr(buf), F32::gate_ptr(buf),
        conv_in, F32::gdn_state_mut_ptr(buf), gdn.ssm_conv1d.as_ptr(),
        gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
        fz.out.0, fz.out.1,
        out, conv_out,
        F32::gdn_out_mut_ptr(buf), F32::norm_buf_mut_ptr(buf),
        n_qk as i32, n_v as i32, sk as i32, hid as i32);
    if rc != 0 {
        return Err(anyhow!("qwen4moe layer {layer_idx}: GDN core decode (laiath_qwen4moe_gdn_core_decode) rc={rc}"));
    }
    Ok(())
}

/// One GDN layer decode step (m = 1) with the fused input projections. Input: normed hidden in
/// `buf.scratch`; output: `buf.attn_out`; advances `buf.conv_state_gpu` / `buf.gdn_state` (the
/// caller has swapped this layer's states in). Returns `Ok(false)` (nothing launched) when the
/// layer is not eligible, `Ok(true)` when the layer ran here.
pub(crate) fn gdn_decode_fused_inproj(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<bool> {
    let Some(fz) = fused_gdn(gdn, weights, buf, layer_idx)? else {
        return Ok(false);
    };
    // Same reset as gdn_forward: only its bf16 prefill branch sets the signal.
    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);
    // The new conv state lands in `conv_state_new`, then the ping-pong swap.
    unsafe {
        let (x, out) = (buf.scratch.as_ptr(), buf.attn_out.as_mut_ptr());
        let (ci, co) = (F32::conv_state_ptr(buf), F32::conv_state_new_mut_ptr(buf));
        fused_gdn_row(&fz, gdn, buf, x, out, ci, co, layer_idx)?;
    }
    F32::swap_conv_state(buf);
    crate::model::forward::qwen::debug::trace_state_f32(gpu, &buf.gdn_state, buf.gdn_state.len().min(32), layer_idx, "gdn_post_recurrence_state");
    Ok(true)
}

/// Multi-card entry: hands the conv ping-pong buffer back to a scratch that outlives the cache (a rank's scratch
/// serves every slot, a slot's cache is dropped by `SlotFree`). The GDN layer writes the new conv state into
/// `buf.conv_state_new` and swaps it with `buf.conv_state_gpu`; the caller then swaps that buffer into
/// `conv_states[layer]`. After a step the scratch's own allocation sits in one entry of `conv_states` and
/// `buf.conv_state_new` is a non-owning view of the cache's conv arena: dropping the cache would free the scratch's
/// allocation and leave the view dangling, and the next cache (same arena size, same address) would then hand two
/// layers the same conv buffer (conv_in == conv_out: `laiath_qwen4moe_gdn_core_decode` rc=-4). This copies the owning
/// entry's data into the view and swaps the two, so the scratch owns its buffer again and the cache holds only views
/// of its own arena. No-op when the scratch already owns `conv_state_new`.
pub fn reclaim_conv_scratch(buf: &mut ScratchBuffers, conv_states: &mut [laiath_kernels::gpu::DeviceBuffer<f32>]) -> Result<()> {
    if buf.conv_state_new.owns() {
        return Ok(());
    }
    let j = conv_states.iter().position(|b| b.owns()).ok_or_else(|| {
        anyhow!("reclaim_conv_scratch: conv_state_new is a view and no cache conv state owns its buffer")
    })?;
    let n = conv_states[j].len().min(buf.conv_state_new.len());
    // SAFETY: both buffers are live device allocations of the bound card holding >= n f32.
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
            buf.conv_state_new.as_mut_ptr() as *mut u8, conv_states[j].as_ptr() as *const u8, (n * 4) as i64)
    };
    if rc != 0 {
        return Err(anyhow!("reclaim_conv_scratch: conv state copy (layer entry {j}) rc={rc}"));
    }
    std::mem::swap(&mut buf.conv_state_new, &mut conv_states[j]);
    Ok(())
}

/// `LAIATH_Q4M_VERIFY_PERROW_GDN` (default on; `0` disables): the per-row snapshot verify runs every row through
/// the AR fused decode kernels ([`gdn_verify_rows_fused`]) instead of [`gdn_rows_device_conv`].
pub(crate) fn verify_perrow_gdn() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_PERROW_GDN").map_or(true, |v| v != "0"))
}

/// One GDN layer of the per-row snapshot MTP verify (`2 <= m <= snap.n + 1`) as `m` consecutive AR decode steps:
/// row t runs the fused decode kernels (the AR step's three launches) on `buf.scratch` row t into `buf.attn_out`
/// row t, so every row is the AR step on the same input. Snapshot contract as in [`gdn_rows_device_conv`]: row 0
/// reads the live conv state, row t > 0 conv slot t - 1; rows t < m - 1 write conv slot t and copy the recurrence
/// state into gdn slot t after the row; the last row writes the live conv state's twin (one swap). Returns
/// `Ok(false)` (nothing launched) for a layer the fused kernels do not take, with a Hadamard rotation, or outside
/// the snapshot range.
pub(crate) fn gdn_verify_rows_fused(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    layer_idx: usize,
    sn: RowSnapLayer,
) -> Result<bool> {
    let hidden = weights.hidden_size;
    if m < 2 || m > sn.n + 1 || weights.hadamard.is_some()
        || buf.scratch.len() < m * hidden || buf.attn_out.len() < m * hidden
    {
        return Ok(false);
    }
    let Some(fz) = fused_gdn(gdn, weights, buf, layer_idx)? else {
        return Ok(false);
    };
    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);
    if verify_gdn_mrow() && gdn_verify_rows_mrow(&fz, gdn, buf, m, layer_idx, sn)? {
        crate::model::kernels::kernel_tier_once("q4m_verify_gdn", "f32", "fast");
        return Ok(true);
    }
    crate::model::kernels::kernel_tier_once("q4m_verify_gdn", "f32", "perrow");
    // K-M14: the per-row path reads the live state; apply the lazy rows first (this layer then uses the slots).
    if let Some(lz) = sn.lazy {
        lz.materialize(buf.gdn_state.as_mut_ptr())?;
    }
    let state_bytes = (buf.gdn_state.len() * std::mem::size_of::<f32>()) as i64;
    igpu_verify_rowloop_refuse("gdn_rows_fused", m, true, !verify_gdn_mrow())?;
    for t in 0..m {
        unsafe {
            let x = buf.scratch.as_ptr().add(t * hidden);
            let out = buf.attn_out.as_mut_ptr().add(t * hidden);
            let ci = if t == 0 { F32::conv_state_ptr(buf) } else { sn.conv[t - 1] as *const f32 };
            let co = if t + 1 < m { sn.conv[t] } else { F32::conv_state_new_mut_ptr(buf) };
            fused_gdn_row(&fz, gdn, buf, x, out, ci, co, layer_idx)?;
        }
        if t + 1 < m {
            // Ordered on the in-order queue: after this row's recurrence, before the next row's.
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    sn.gdn[t] as *mut u8, buf.gdn_state.as_ptr() as *const u8, state_bytes)
            };
            if rc != 0 {
                return Err(anyhow!("qwen4moe layer {layer_idx}: GDN state snapshot row {t} rc={rc}"));
            }
        }
    }
    F32::swap_conv_state(buf);
    Ok(true)
}

/// `LAIATH_Q4M_VERIFY_GDN_MROW` (default on; `0` disables): inside [`gdn_verify_rows_fused`], the m rows run through
/// the m-row kernels ([`gdn_verify_rows_mrow`]: one in-proj launch and one ssm_out matvec for all rows, one weight
/// read each) instead of m AR decode steps; per-row results are bit-identical to the AR steps.
pub(crate) fn verify_gdn_mrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_GDN_MROW").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_GDN_CORE1` (default on; `0` disables): inside [`gdn_verify_rows_mrow`], the core runs as
/// `laiath_qwen4moe_gdn_core1_rows` (one recurrence launch walking the m rows + the m-row ssm_out, 2 launches)
/// instead of `laiath_qwen4moe_gdn_core_rows` (m + 1 launches); outputs and snapshots are bit-identical.
pub(crate) fn verify_gdn_core1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_GDN_CORE1").map_or(true, |v| v != "0"))
}

/// The per-row snapshot verify of one fused-eligible GDN layer with the m-row kernels
/// (`laiath_qwen4moe_gdn_inproj_rows` + `laiath_qwen4moe_gdn_core_rows`, m + 2 launches, no state copy): the
/// projections of all rows land row-major in `buf.qkv/alpha/beta/gate`, then per row t the recurrence reads the
/// state from the live state (t = 0) or gdn slot t - 1 and writes it to gdn slot t (t < m - 1) or the live state
/// (last row), so the slots hold the state after every row exactly as [`gdn_verify_rows_fused`]'s per-row copies;
/// conv chain and swap as there. `buf.gdn_out` / `buf.norm_buf` hold the m rows' y_pre / sum(o^2) partials.
/// Returns `Ok(false)` (nothing launched) when m is outside the kernels' range or the scratch does not cover m
/// rows, so the caller keeps the per-row path.
fn gdn_verify_rows_mrow(
    fz: &FusedGdn, gdn: &GdnWeights, buf: &mut ScratchBuffers, m: usize, layer_idx: usize, sn: RowSnapLayer,
) -> Result<bool> {
    let (n_qkv, n_ab, n_gate, k) = q4m_k::GDN_INPROJ_DECODE_SHAPE;
    let (n_o, n_part) = q4m_k::GDN_CORE_DECODE_SCRATCH;
    // core1 (and its lazy form) takes up to GDN_CORE1_ROWS_M_MAX rows (K-M16); core_rows up to GDN_ROWS_M_MAX.
    let m_max = if verify_gdn_core1() { q4m_k::GDN_CORE1_ROWS_M_MAX } else { q4m_k::GDN_ROWS_M_MAX };
    if !(q4m_k::GDN_ROWS_M_MIN..=m_max).contains(&m)
        || buf.qkv.len() < m * n_qkv || buf.alpha.len() < m * n_ab || buf.beta.len() < m * n_ab
        || buf.gate.len() < m * n_gate || buf.gdn_out.len() < m * n_o || buf.norm_buf.len() < m * n_part
    {
        return Ok(false);
    }
    // The core's shared written ranges (m rows of y_pre / partials) must not alias its m-row inputs: scratch
    // donors can share an arena, so refuse (per-row path) rather than let the kernel's overlap check fail.
    let span = |p: *const f32, n: usize| (p as usize, p as usize + n * std::mem::size_of::<f32>());
    // `out` (buf.attn_out, m rows of hidden) is a shared written range of the core too (its -4 check covers it).
    let (_, _, _, hid_out) = q4m_k::GDN_CORE_DECODE_SHAPE;
    let wr = [
        span(buf.gdn_out.as_ptr(), m * n_o), span(buf.norm_buf.as_ptr(), m * n_part),
        span(buf.attn_out.as_ptr(), m * hid_out),
    ];
    let rd = [
        span(buf.qkv.as_ptr(), m * n_qkv), span(buf.alpha.as_ptr(), m * n_ab), span(buf.beta.as_ptr(), m * n_ab),
        span(buf.gate.as_ptr(), m * n_gate),
    ];
    let hit = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1;
    let wr_pair = hit(wr[0], wr[1]) || hit(wr[0], wr[2]) || hit(wr[1], wr[2]);
    if wr_pair || wr.iter().any(|w| rd.iter().any(|r| hit(*w, *r))) {
        return Ok(false);
    }

    let rc = unsafe {
        q4m_k::laiath_qwen4moe_gdn_inproj_rows(
            buf.scratch.as_ptr(),
            fz.qkv.0, fz.qkv.1, fz.alpha.0, fz.alpha.1, fz.beta.0, fz.beta.1, fz.gate.0, fz.gate.1,
            buf.qkv.as_mut_ptr(), buf.alpha.as_mut_ptr(), buf.beta.as_mut_ptr(), buf.gate.as_mut_ptr(),
            m as i32, n_qkv as i32, n_ab as i32, n_gate as i32, k as i32)
    };
    if rc != 0 {
        return Err(anyhow!("qwen4moe layer {layer_idx}: GDN m-row input projections (m={m}) rc={rc}"));
    }

    let live_state = buf.gdn_state.as_mut_ptr();
    let mut conv_in = [std::ptr::null::<f32>(); q4m_k::GDN_CORE1_ROWS_M_MAX];
    let mut conv_out = [std::ptr::null_mut::<f32>(); q4m_k::GDN_CORE1_ROWS_M_MAX];
    let mut state_in = [std::ptr::null::<f32>(); q4m_k::GDN_CORE1_ROWS_M_MAX];
    let mut state_out = [std::ptr::null_mut::<f32>(); q4m_k::GDN_CORE1_ROWS_M_MAX];
    for t in 0..m {
        conv_in[t] = if t == 0 { F32::conv_state_ptr(buf) } else { sn.conv[t - 1] as *const f32 };
        conv_out[t] = if t + 1 < m { sn.conv[t] } else { F32::conv_state_new_mut_ptr(buf) };
        state_in[t] = if t == 0 { live_state as *const f32 } else { sn.gdn[t - 1] as *const f32 };
        state_out[t] = if t + 1 < m { sn.gdn[t] } else { live_state };
    }
    let (n_qk, n_v, sk, hid) = q4m_k::GDN_CORE_DECODE_SHAPE;
    if let (Some(lz), true) = (sn.lazy, verify_gdn_core1()) {
        // K-M14 lazy commit: replay the pending rows in-kernel, store only the state after the last row (slot 0).
        let rc = lz.run(m, |log_rd, log_wr, n_rep, log_off, write_base| unsafe {
            q4m_k::laiath_qwen4moe_gdn_core1_rows_lazy(
                F32::qkv_ptr(buf), F32::alpha_ptr(buf), F32::beta_ptr(buf), F32::gate_ptr(buf),
                conv_in.as_ptr(), conv_out.as_ptr(), live_state, sn.gdn[0], log_rd, log_wr, n_rep, log_off, write_base,
                gdn.ssm_conv1d.as_ptr(), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
                fz.out.0, fz.out.1,
                buf.attn_out.as_mut_ptr(), F32::gdn_out_mut_ptr(buf), F32::norm_buf_mut_ptr(buf),
                m as i32, n_qk as i32, n_v as i32, sk as i32, hid as i32)
        });
        if rc != 0 {
            return Err(anyhow!("qwen4moe layer {layer_idx}: GDN m-row lazy core (m={m}) rc={rc}"));
        }
        F32::swap_conv_state(buf);
        return Ok(true);
    }
    if let Some(lz) = sn.lazy {
        lz.materialize(live_state)?;
    }
    let core = if verify_gdn_core1() {
        q4m_k::laiath_qwen4moe_gdn_core1_rows
    } else {
        q4m_k::laiath_qwen4moe_gdn_core_rows
    };
    let rc = unsafe {
        core(
            F32::qkv_ptr(buf), F32::alpha_ptr(buf), F32::beta_ptr(buf), F32::gate_ptr(buf),
            conv_in.as_ptr(), conv_out.as_ptr(), state_in.as_ptr(), state_out.as_ptr(),
            gdn.ssm_conv1d.as_ptr(), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
            fz.out.0, fz.out.1,
            buf.attn_out.as_mut_ptr(), F32::gdn_out_mut_ptr(buf), F32::norm_buf_mut_ptr(buf),
            m as i32, n_qk as i32, n_v as i32, sk as i32, hid as i32)
    };
    if rc != 0 {
        return Err(anyhow!("qwen4moe layer {layer_idx}: GDN m-row core (m={m}) rc={rc}"));
    }
    F32::swap_conv_state(buf);
    Ok(true)
}

/// One GDN layer over `1 < m < conv_pad` rows with the conv history resident on the device (the MTP verify at
/// K = 1, m = 2). Qwen4Moe-only copy of the f32 `seq_len > 1` path of the shared `gdn_forward` (layers/gdn.rs,
/// `conv_state = None`, `gpu_resident_state`, `use_conv_history`, `scratch_bf16_live = false`), which at
/// `seq_len < conv_pad` runs the causal conv on the HOST (d2h of the input, the state and the conv weights, CPU
/// conv, h2d of the output and the state: five blocking copies per layer). Here the conv runs on the device as
/// `m` consecutive single-token steps of the decode kernel (`conv1d_decode_silu`, the kernel the AR decode step
/// runs, state ping-pong per row): row t reads the state after row t - 1, so the output and the new tail equal
/// the host loop's taps and state shift. Then the same transpose + split/expand kernels as gdn.rs (their SiLU
/// is folded into the decode kernel). Projections, gate/sigmoid, recurrence, norm, output gate and output
/// projection are the same calls as gdn.rs with `seq_len = m`. Returns `Ok(false)` (nothing launched) outside
/// `1 < m < conv_pad`, with a Hadamard rotation, or with `LAIATH_QWEN4MOE_GDN_SHORT_CONV=0`.
///
/// With `snap` (the MTP verify without replay, any `2 <= m <= VERIFY_M_MAX`): the state after every row
/// `t < m - 1` is kept for the rollback. The conv rows chain through the conv slots (row t writes slot t, row
/// t + 1 reads it; the last row writes the live state's twin), and the recurrence runs one decode-shaped launch
/// per row (the AR decode call; the f32 state round-trips through memory exactly, so the rows equal one m-token
/// launch) with the state copied into gdn slot t after row t.
pub(crate) fn gdn_rows_device_conv(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
    snap: Option<RowSnapLayer>,
) -> Result<bool> {
    use laiath_kernels::elementwise;

    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();
    let conv_pad = gdn_cfg.conv_kernel - 1;

    if m < 2 || weights.hadamard.is_some() {
        return Ok(false);
    }
    match snap {
        Some(sn) => {
            if m > sn.n + 1 {
                return Ok(false);
            }
        }
        None => {
            if m >= conv_pad || std::env::var("LAIATH_QWEN4MOE_GDN_SHORT_CONV").ok().as_deref() == Some("0") {
                return Ok(false);
            }
        }
    }
    // The device-conv rows land in `qkv_conv` ([qkv_dim, seq] sized) and the per-row states in the two
    // [qkv_dim, conv_pad] buffers; refuse a scratch that does not cover them.
    if buf.qkv.len() < m * qkv_dim || buf.qkv_conv.len() < m * qkv_dim
        || buf.conv_state_gpu.len() < qkv_dim * conv_pad || buf.conv_state_new.len() < qkv_dim * conv_pad
    {
        return Ok(false);
    }

    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);
    // K-M14: this path reads the live state and keeps per-row slots; apply any lazy rows first.
    if let Some(lz) = snap.and_then(|sn| sn.lazy) {
        lz.materialize(buf.gdn_state.as_mut_ptr())?;
    }

    let normed_ptr = buf.scratch.as_ptr();
    let grain = crate::model::utils::iq_grain_for(weights.config.arch_tag());
    let iq_route = |dtype: u32| crate::model::layers::gdn::iq_gemm_route(weights, dtype, m);
    let (mi, hi) = (m as i32, hidden_size as i32);

    // 1. QKV projection (gdn.rs step 1, f32 input: no live bf16 shadow, no rotation).
    let rc = unsafe {
        if iq_route(gdn.attn_qkv_dtype) {
            crate::model::utils::quant_matvec_batched_g(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa,
                normed_ptr, buf.qkv.as_mut_ptr(), mi, qkv_dim as i32, hi, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_qkv_dtype, gdn.attn_qkv.as_ptr(), &gdn.attn_qkv_soa, &gdn.attn_qkv_kq_soa,
                None, normed_ptr, buf.qkv.as_mut_ptr(), mi, qkv_dim as i32, hi, gpu, grain)
        }
    };
    if rc != 0 {
        return Err(anyhow!("GDN QKV projection failed"));
    }

    // 7+8. Alpha / beta projections (gdn.rs legacy separate arm: its fused arm needs a live bf16 shadow).
    let bf16_gdn_ab_runtime = std::env::var("LAIATH_BF16_GDN_AB").ok().as_deref() != Some("0");
    let ab = [
        (gdn.ssm_alpha_dtype, gdn.ssm_alpha.as_ptr(), &gdn.ssm_alpha_soa, &gdn.ssm_alpha_kq_soa,
         gdn.ssm_alpha_bf16.as_ref().map(|b| b.as_ptr() as *const u16), buf.alpha.as_mut_ptr(), "alpha"),
        (gdn.ssm_beta_dtype, gdn.ssm_beta.as_ptr(), &gdn.ssm_beta_soa, &gdn.ssm_beta_kq_soa,
         gdn.ssm_beta_bf16.as_ref().map(|b| b.as_ptr() as *const u16), buf.beta.as_mut_ptr(), "beta"),
    ];
    for (dtype, packed, soa, kq_soa, w_bf16, out, what) in ab {
        let w_bf16 = if bf16_gdn_ab_runtime { w_bf16 } else { None };
        let rc = unsafe {
            if kq_soa.is_some() {
                crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                    dtype, packed, soa, kq_soa, None, normed_ptr, out, mi, n_v_heads as i32, hi, gpu, grain)
            } else {
                crate::model::utils::quant_matvec_batched_with_bf16_weight_io_g(
                    dtype, packed, soa, w_bf16, None, normed_ptr, out, mi, n_v_heads as i32, hi, grain)
            }
        };
        if rc != 0 {
            return Err(anyhow!("GDN {what} projection failed"));
        }
    }

    // 9. Gate (z) projection (gdn.rs step 9).
    let rc = unsafe {
        if iq_route(gdn.attn_gate_dtype) {
            crate::model::utils::quant_matvec_batched_g(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa,
                normed_ptr, buf.gate.as_mut_ptr(), mi, v_dim as i32, hi, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_bf16in_g(
                gdn.attn_gate_dtype, gdn.attn_gate.as_ptr(), &gdn.attn_gate_soa, &gdn.attn_gate_kq_soa,
                None, normed_ptr, buf.gate.as_mut_ptr(), mi, v_dim as i32, hi, gpu, grain)
        }
    };
    if rc != 0 {
        return Err(anyhow!("GDN gate projection failed"));
    }

    // 5. Causal conv + SiLU on the device, one decode step per row: qkv row t ([m, qkv_dim] seq-major) ->
    // qkv_conv row t; the state advances conv_state_gpu -> conv_state_new, then the two swap.
    igpu_verify_rowloop_refuse("gdn_rows_device_conv", m, snap.is_some(), !verify_perrow_gdn())?;
    for t in 0..m {
        // Snapshot verify: row 0 reads the live state, row t > 0 slot t - 1; rows t < m - 1 write slot t, the
        // last row the live state's twin (one swap below). Plain: ping-pong per row.
        let (st_in, st_out) = match snap {
            Some(sn) => (
                if t == 0 { F32::conv_state_ptr(buf) } else { sn.conv[t - 1] as *const f32 },
                if t + 1 < m { sn.conv[t] } else { F32::conv_state_new_mut_ptr(buf) },
            ),
            None => (F32::conv_state_ptr(buf), F32::conv_state_new_mut_ptr(buf)),
        };
        let rc = unsafe {
            F32::conv1d_decode_silu(
                st_in,
                buf.qkv.as_ptr().add(t * qkv_dim),
                gdn.ssm_conv1d.as_ptr(),
                buf.qkv_conv.as_mut_ptr().add(t * qkv_dim),
                st_out,
                qkv_dim as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow!("qwen4moe layer {layer_idx}: GDN device conv row {t} rc={rc}"));
        }
        if snap.is_none() || t + 1 == m {
            F32::swap_conv_state(buf);
        }
    }

    // 6. [m, qkv_dim] -> channels-first [qkv_dim, m] into `qkv` (its rows were consumed above), then the batched
    // split + GQA expand into seq-major q/k_expanded and gdn_out (V); same kernels and env knobs as gdn.rs.
    let use_esimd_reshape = std::env::var("LAIATH_GDN_ESIMD_RESHAPE")
        .ok().and_then(|v| v.parse::<u32>().ok()).map(|n| n > 0).unwrap_or(true);
    let rc = unsafe {
        if use_esimd_reshape {
            elementwise::laiath_esimd_transpose_seq_chfirst_f32(
                buf.qkv_conv.as_ptr(), buf.qkv.as_mut_ptr(), mi, qkv_dim as i32)
        } else {
            elementwise::laiath_transpose_seq_chfirst_f32(
                buf.qkv_conv.as_ptr(), buf.qkv.as_mut_ptr(), mi, qkv_dim as i32)
        }
    };
    if rc != 0 {
        return Err(anyhow!("GDN post-conv transpose failed"));
    }
    let reshape_mode: u32 = std::env::var("LAIATH_GDN_ESIMD_RESHAPE")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let (q_exp, k_exp, v_out) = (buf.q_expanded.as_mut_ptr(), buf.k_expanded.as_mut_ptr(), buf.gdn_out.as_mut_ptr());
    let (nqk, nv, sk) = (n_qk_heads as i32, n_v_heads as i32, s_k as i32);
    let rc = unsafe {
        match reshape_mode {
            2 => elementwise::laiath_esimd_qkv_split_expand_seq_v2(buf.qkv.as_ptr(), q_exp, k_exp, v_out, mi, nqk, nv, sk),
            1 => elementwise::laiath_esimd_qkv_split_expand_seq(buf.qkv.as_ptr(), q_exp, k_exp, v_out, mi, nqk, nv, sk),
            _ => elementwise::laiath_qkv_split_expand_seq(buf.qkv.as_ptr(), q_exp, k_exp, v_out, mi, nqk, nv, sk),
        }
    };
    if rc != 0 {
        return Err(anyhow!("GDN qkv_split_expand_seq failed"));
    }

    // 7-11. gdn.rs gdn_post_conv::<F32> (no snapshot, prefer_f32_state = false, sigmoid output gate).
    let total = (m * n_v_heads) as i32;
    let rc = unsafe {
        F32::gdn_gate_sigmoid(
            F32::alpha_ptr(buf), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(),
            F32::alpha_mut_ptr(buf), total,
            F32::beta_ptr(buf), F32::beta_mut_ptr(buf), total,
            n_v_heads as i32,
        )
    };
    if rc != 0 {
        return Err(anyhow!("GDN gate+sigmoid fused failed"));
    }
    let scale = 1.0 / (s_k as f32).sqrt();
    if let Some(sn) = snap {
        let (qk_row, v_row) = (n_v_heads * s_k, n_v_heads * s_v);
        let state_bytes = (buf.gdn_state.len() * std::mem::size_of::<f32>()) as i64;
        igpu_verify_rowloop_refuse("gdn_rows_device_conv", m, true, !verify_perrow_gdn())?;
        for t in 0..m {
            let rc = unsafe {
                F32::gated_delta_net(
                    F32::q_expanded_ptr(buf).add(t * qk_row), F32::k_expanded_ptr(buf).add(t * qk_row),
                    F32::gdn_out_ptr(buf).add(t * v_row),
                    F32::alpha_ptr(buf).add(t * n_v_heads), F32::beta_ptr(buf).add(t * n_v_heads),
                    F32::gdn_state_mut_ptr(buf), F32::norm_buf_mut_ptr(buf).add(t * v_row),
                    1, n_v_heads as i32, n_qk_heads as i32,
                    s_k as i32, s_v as i32, scale,
                )
            };
            if rc != 0 {
                return Err(anyhow!("GDN recurrence row {t} failed"));
            }
            if t + 1 < m {
                // Ordered on the in-order queue: after this row's recurrence, before the next row's.
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        sn.gdn[t] as *mut u8, buf.gdn_state.as_ptr() as *const u8, state_bytes)
                };
                if rc != 0 {
                    return Err(anyhow!("qwen4moe layer {layer_idx}: GDN state snapshot row {t} rc={rc}"));
                }
            }
        }
    } else {
        let rc = unsafe {
            F32::gated_delta_net(
                F32::q_expanded_ptr(buf), F32::k_expanded_ptr(buf), F32::gdn_out_ptr(buf),
                F32::alpha_ptr(buf), F32::beta_ptr(buf),
                F32::gdn_state_mut_ptr(buf), F32::norm_buf_mut_ptr(buf),
                mi, n_v_heads as i32, n_qk_heads as i32,
                s_k as i32, s_v as i32, scale,
            )
        };
        if rc != 0 {
            return Err(anyhow!("GDN recurrence failed"));
        }
    }
    let nrows = m * n_v_heads;
    let rc = unsafe {
        F32::rms_norm(
            F32::norm_buf_ptr(buf), gdn.ssm_norm.as_ptr(), F32::gdn_out_mut_ptr(buf),
            nrows as i32, s_v as i32, 1e-6,
        )
    };
    let rc = if rc != 0 {
        rc
    } else {
        unsafe { F32::sigmoid_gate_mul(F32::gate_ptr(buf) as *mut f32, F32::gdn_out_mut_ptr(buf), nrows * s_v) }
    };
    if rc != 0 {
        return Err(anyhow!("GDN norm+swiglu failed"));
    }

    // 13. Output projection [m, v_dim] -> [m, hidden] (gdn.rs step 13, no rotation).
    let rc = unsafe {
        if iq_route(gdn.ssm_out_dtype) {
            crate::model::utils::quant_matvec_batched_g(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa,
                buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(), mi, hi, v_dim as i32, grain)
        } else {
            crate::model::utils::quant_matvec_batched_soa_kq_g(
                gdn.ssm_out_dtype, gdn.ssm_out.as_ptr(), &gdn.ssm_out_soa, &gdn.ssm_out_kq_soa,
                buf.gdn_out.as_ptr(), buf.attn_out.as_mut_ptr(), mi, hi, v_dim as i32, gpu, grain)
        }
    };
    if rc != 0 {
        return Err(anyhow!("GDN output projection failed"));
    }
    Ok(true)
}

/// Multi-card entry (F4b): gdn_rows_device_conv without per-row snapshots; the MC prefill never keeps verify snapshots.
pub fn gdn_rows_device_conv_no_snap(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<bool> {
    gdn_rows_device_conv(gdn, weights, buf, m, gpu, layer_idx, None)
}
