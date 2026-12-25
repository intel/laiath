// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp single-token decode (WP5b2; plan C-HC, C-PLE, C-ATTN, C-LOG; DA-4, DA-16, DA-18).
//!
//! Entered from `decode_step_impl_qwen` through the arch divert (decode.rs, next to the gemma4
//! one). One token: embedding -> hyper-connection (K5) residual of 4 streams x hidden -> per layer
//! [layer 1: PLE (K4 + K7) between the combine and the norm of the mixer mix] mixer mix -> GDN
//! (shared code) or FA with indexer (`fa_indexer_decode`) -> FFN mix -> MoE (`moe_decode`) -> head
//! mix with `output_hc_*` -> LM head. Every rc != 0 is an `anyhow::bail!` naming op + rc.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::bf16w;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, HostBuffer};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::ple as k7;

use crate::model::arch::qwen4exp::QWEN4EXP_PLE_LAYER;
use crate::model::arch::qwen4exp_ple::{gather_rows, ple_row_ids, PLE_CONV_CHANNELS, PLE_EMB_LEN};
use crate::model::bf16_act;
use crate::model::forward_result::{DecodeOpts, ForwardResult, TokenLogprobs, MAX_TOP_LOGPROBS_K};
use crate::model::gdn_state_pool::{QWEN4EXP_PLE_HISTORY, QWEN4EXP_PLE_STATE_ELEMS};
use crate::model::kernels::kernel_tier_once;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{LayerType, ModelWeights};

use super::qwen::layer_dispatch::gdn_forward;
use super::qwen4exp_attn::fa_indexer_decode;
use super::qwen4exp_moe::{moe_decode, Qwen4ExpMoeScratch};

/// Hyper-connection streams and the low-rank width of the hc down/up projections (K5).
const HC: usize = 4;
const HC_LOW_RANK: usize = 320;
/// BF16 GGUF dtype id (K4 `quant_matvec(30, ..)`).
const DTYPE_BF16: u32 = 30;
/// IQ4_XS: `output.weight`.
const DTYPE_IQ4_XS: u32 = 23;

/// Device scratch of one qwen4exp decode step (ntok = 1), stored in `ScratchBuffers::qwen4exp_dec`.
pub struct Qwen4ExpDecodeScratch {
    /// `[hc * hidden]` residual streams (readable by the verify test: the post-head-COMBINE rows).
    pub(super) res: DeviceBuffer<f32>,
    /// Ping-pong inject logits, 4 f32 each.
    inj: [DeviceBuffer<f32>; 2],
    /// `[hc * hidden]` normed streams.
    xn: DeviceBuffer<f32>,
    /// `[320]` low-rank activation.
    lo: DeviceBuffer<f32>,
    /// `[hc * hidden]` up-projection gate.
    gate: DeviceBuffer<f32>,
    /// `[hidden]` collapsed stream (K5 `hc_pre`).
    mixed: DeviceBuffer<f32>,
    /// `[hidden]` block output of the MoE (and the embedding at layer 0).
    pub(crate) block_out: DeviceBuffer<f32>,
    /// WP-S1q26e: `[1]` device copy of the token id of the embedding gather.
    pub(crate) ids_dev: DeviceBuffer<i32>,
    /// PLE: gathered embedding `[2560]`, K4 key `[10240]`, K4 value `[2560]`, K7 gate `[4]`.
    emb: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    val: DeviceBuffer<f32>,
    ple_gate: DeviceBuffer<f32>,
    emb_host: Vec<f32>,
    /// Pinned staging of `emb` for the async layer-1 row upload (WP18a); `None` = `copy_from_host` fallback.
    emb_pin: Option<HostBuffer>,
    hidden: usize,
}

impl Qwen4ExpDecodeScratch {
    fn alloc(gpu: &GpuDevice, hidden: usize) -> Result<Self> {
        Ok(Self {
            res: gpu.alloc::<f32>(HC * hidden)?,
            inj: [gpu.alloc::<f32>(HC)?, gpu.alloc::<f32>(HC)?],
            xn: gpu.alloc::<f32>(HC * hidden)?,
            lo: gpu.alloc::<f32>(HC_LOW_RANK)?,
            gate: gpu.alloc::<f32>(HC * hidden)?,
            mixed: gpu.alloc::<f32>(hidden)?,
            block_out: gpu.alloc::<f32>(hidden)?,
            ids_dev: gpu.alloc::<i32>(1)?,
            emb: gpu.alloc::<f32>(PLE_EMB_LEN)?,
            key: gpu.alloc::<f32>(PLE_CONV_CHANNELS)?,
            val: gpu.alloc::<f32>(hidden)?,
            ple_gate: gpu.alloc::<f32>(HC)?,
            emb_host: vec![0.0; PLE_EMB_LEN],
            emb_pin: HostBuffer::new(PLE_EMB_LEN * std::mem::size_of::<f32>()).ok(),
            hidden,
        })
    }

    pub(super) fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, hidden: usize) -> Result<()> {
        if slot.as_ref().is_some_and(|s| s.hidden == hidden) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, hidden)?);
        Ok(())
    }
}

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp decode {op} failed rc={rc}");
    }
    Ok(())
}

/// DA-16: keep the host `Session.ple_history` equal to the device-side carrier
/// `GpuSessionCache.ple_history` (a `from_radix_hit` restore returns the restored history through
/// the latter). Copies gc -> session when they differ; returns whether it copied.
pub(crate) fn ple_history_sync(gc_hist: &[u32], sess_hist: &mut Vec<u32>) -> bool {
    if gc_hist == sess_hist.as_slice() {
        return false;
    }
    sess_hist.clear();
    sess_hist.extend_from_slice(gc_hist);
    true
}

/// Row ids of the step that decodes `tok` after `hist` (the same formation as `ple_block`).
fn ple_ids_for(hist: &[u32], tok: u32, params: &crate::model::arch::qwen4exp_ple::PleParams) -> [i32; crate::model::arch::qwen4exp_ple::PLE_N_HEADS] {
    let mut h: Vec<u32> = hist.to_vec();
    h.push(tok);
    ple_row_ids(&h, params)
}

/// Push `tok` and keep the last `keep` tokens (same rule as `Session::ple_history_push`).
fn push_keep(hist: &mut Vec<u32>, tok: u32, keep: usize) {
    hist.push(tok);
    if hist.len() > keep {
        let drop = hist.len() - keep;
        hist.drain(..drop);
    }
}

/// K5 step A: residual update + grouped norm + inject logits.
#[allow(clippy::too_many_arguments)]
unsafe fn hc_a(
    s: &Qwen4ExpDecodeScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, with_xn: bool, inj_out: bool, eps: f32,
) -> Result<()> {
    let rc = unsafe {
        k5::laiath_esimd_hc_combine_norm(
            mode,
            s.res.as_mut_ptr(),
            block_out,
            s.inj[p].as_ptr(),
            gamma,
            w_inject,
            if with_xn { s.xn.as_mut_ptr() } else { std::ptr::null_mut() },
            std::ptr::null_mut(),
            if inj_out { s.inj[1 - p].as_mut_ptr() } else { std::ptr::null_mut() },
            1,
            HC as i32,
            s.hidden as i32,
            eps,
        )
    };
    check_rc("hc_combine_norm", rc)?;
    kernel_tier_once("hc_mix", "f32", "fast");
    Ok(())
}

/// K5 steps B-E: down (BF16 matvec), low-rank act, up, stream collapse into `out`.
/// `LAIATH_HC_BCDE_FUSED` (default on) runs the same four steps as two launches, bit-identical per row
/// (`laiath_esimd_hc_bcde_fused`, task 12-11 F4); an unsupported shape or alignment (rc -4) keeps the chain.
unsafe fn hc_bcde(s: &Qwen4ExpDecodeScratch, w_down: *const u16, w_up: *const u16, out: *mut f32) -> Result<()> {
    if k5::hc_bcde_fused_enabled() && (HC, s.hidden, HC_LOW_RANK) == k5::HC_BCDE_FUSED_SHAPE {
        let rc = unsafe {
            k5::laiath_esimd_hc_bcde_fused(
                s.xn.as_ptr(), w_down, w_up, s.lo.as_mut_ptr(), out, 1, HC as i32, s.hidden as i32, HC_LOW_RANK as i32)
        };
        if rc != -4 {
            check_rc("hc_bcde_fused", rc)?;
            kernel_tier_once("hc_bcde_fused", "f32,bf16", "fast");
            return Ok(());
        }
    }
    let wide = (HC * s.hidden) as i32;
    check_rc("hc down", unsafe {
        bf16w::laiath_bf16w_matvec_f32io_m(w_down, s.xn.as_ptr(), s.lo.as_mut_ptr(), 1, HC_LOW_RANK as i32, wide)
    })?;
    check_rc("hc lowrank_act", unsafe {
        k5::laiath_esimd_hc_lowrank_act(s.lo.as_mut_ptr(), std::ptr::null_mut(), HC_LOW_RANK as i32, HC as i32)
    })?;
    check_rc("hc up", unsafe {
        bf16w::laiath_bf16w_matvec_f32io_m(w_up, s.lo.as_ptr(), s.gate.as_mut_ptr(), 1, wide, HC_LOW_RANK as i32)
    })?;
    check_rc("hc_pre", unsafe {
        k5::laiath_esimd_hc_pre(s.xn.as_ptr(), s.gate.as_ptr(), out, std::ptr::null_mut(), 1, HC as i32, s.hidden as i32)
    })
}

pub fn decode_step_qwen4exp(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    opts: DecodeOpts,
) -> Result<ForwardResult, anyhow::Error> {
    let pos = session.pos;
    anyhow::ensure!(pos > 0, "decode_step_qwen4exp requires a prefilled session (pos > 0)");
    anyhow::ensure!(pos + 1 <= session.max_context, "context overflow: {} > {}", pos + 1, session.max_context);
    let Some(gc) = gpu_cache else {
        bail!("qwen4exp decode requires the GPU-resident session cache");
    };
    let Some(g4) = weights.qwen4exp.as_ref() else {
        bail!("qwen4exp decode: model has no qwen4exp globals");
    };
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;

    // DA-16: restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);

    // C-PF: issue the PLE row gather now (same ids ple_block forms), so it overlaps layer 0.
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
        // Normally a no-op: the previous step's drained point already issued these ids (WP17).
        pf.ensure_issued(vec![ple_ids_for(session.ple_history(), token_id, &g4.ple_params)]);
    }

    // Persistent scratch.
    let mut buf = match gc.scratch.take() {
        Some(b) => b,
        None => ScratchBuffers::alloc_soa(gpu, 1, 1, weights)?,
    };
    Qwen4ExpDecodeScratch::ensure(&mut buf.qwen4exp_dec, gpu, hidden)?;
    Qwen4ExpMoeScratch::ensure(
        &mut buf.qwen4exp_moe, gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden,
    )?;
    let mut s = buf.qwen4exp_dec.take().expect("qwen4exp_dec ensured");
    let mut ms = buf.qwen4exp_moe.take().expect("qwen4exp_moe ensured");

    buf.positions.copy_from_host(&[pos as i32; 3])?;

    // Embedding (device gather, WP-S1q26e) -> block_out; layer 0 INIT broadcasts it to every stream. The 4 B id
    // upload is a blocking copy into `s.ids_dev` (ordered after the previous step's gather on the in-order queue).
    {
        let mut staged = false;
        super::qwen4exp_verify::embed_gather_rows(
            weights, &[token_id], &s.ids_dev, None, &mut staged, s.block_out.as_mut_ptr())?;
    }

    let mut p = 0usize; // inj[p] holds the inject logits of the previous mix
    let mut block_prev: *const f32 = s.block_out.as_ptr();

    for il in 0..weights.n_layers {
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4exp.as_ref() else {
            bail!("qwen4exp layer {il}: no qwen4exp layer weights");
        };
        let w_up_attn = q4.hc_attn_up.as_ptr() as *const u16;
        let w_down_attn = q4.hc_attn_down.as_ptr() as *const u16;
        let w_inj_attn = q4.hc_attn_inject.as_ptr() as *const u16;

        // ---- mixer mix (A-E) ----
        let np = std::ptr::null();
        unsafe {
            if il == 0 {
                hc_a(&s, k5::HC_MODE_INIT, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps)?;
                p = 1 - p;
            } else if il == QWEN4EXP_PLE_LAYER {
                // COMBINE (gamma null), PLE on the residual, then NORM_ONLY + inject.
                hc_a(&s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps)?;
                ple_block(weights, g4, q4, token_id, session, gc, &mut s, eps)?;
                hc_a(&s, k5::HC_MODE_NORM_ONLY, np, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps)?;
                p = 1 - p;
            } else {
                hc_a(&s, k5::HC_MODE_COMBINE, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps)?;
                p = 1 - p;
            }
            hc_bcde(&s, w_down_attn, w_up_attn, buf.scratch.as_mut_ptr())?;
        }

        // ---- mixer ----
        if layer.layer_type == LayerType::Gdn {
            let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4exp layer {il}: GDN layer without GdnWeights"))?;
            let gdn_idx = gc.sub_idx(il);
            gc.flush_gdn_f32_shadow();
            std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
            std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
            if !gc.gdn_states_bf16.is_empty() {
                if let Some(ref mut b) = buf.gdn_state_bf16 {
                    std::mem::swap(b, &mut gc.gdn_states_bf16[gdn_idx]);
                }
                if let Some(ref mut b) = buf.conv_state_gpu_bf16 {
                    std::mem::swap(b, &mut gc.gdn_conv_states_bf16[gdn_idx]);
                }
            }
            let r = gdn_forward(gdn, weights, &mut buf, 1, gpu, il, None, true, false, true);
            std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
            std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
            if !gc.gdn_states_bf16.is_empty() {
                if let Some(ref mut b) = buf.gdn_state_bf16 {
                    std::mem::swap(b, &mut gc.gdn_states_bf16[gdn_idx]);
                }
                if let Some(ref mut b) = buf.conv_state_gpu_bf16 {
                    std::mem::swap(b, &mut gc.gdn_conv_states_bf16[gdn_idx]);
                }
            }
            r?;
        } else {
            // `fa_indexer_decode` syncs bf16 -> f32 scratch at entry (bf16 canonical when present),
            // so the f32 `mixed` is mirrored into the shadow first.
            bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
            let tier_a = fa_indexer_decode(weights, il, pos, session.max_context, &mut buf, gpu, gc)?;
            if !tier_a {
                bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden);
            }
        }
        let mixer_out: *const f32 = buf.attn_out.as_ptr();

        // ---- FFN mix (A-E) + MoE ----
        unsafe {
            hc_a(
                &s, k5::HC_MODE_COMBINE, mixer_out, p, layer.post_attention_norm.as_ptr(),
                q4.hc_ffn_inject.as_ptr() as *const u16, true, true, eps,
            )?;
            p = 1 - p;
            hc_bcde(&s, q4.hc_ffn_down.as_ptr() as *const u16, q4.hc_ffn_up.as_ptr() as *const u16, s.mixed.as_mut_ptr())?;
        }
        moe_decode(weights, il, s.mixed.as_ptr(), s.block_out.as_mut_ptr(), &mut ms, gpu)?;
        block_prev = s.block_out.as_ptr();
    }

    // ---- head: COMBINE with output_hc_norm, output_hc down/up, collapse ----
    unsafe {
        hc_a(&s, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(), std::ptr::null(), true, false, eps)?;
        hc_bcde(&s, g4.output_hc_down.as_ptr() as *const u16, g4.output_hc_up.as_ptr() as *const u16, s.mixed.as_mut_ptr())?;
    }

    // ---- tail (copy of the qwen35 decode tail) ----
    let want_hidden = opts.want_hidden;
    let hidden_out = if want_hidden {
        let mut h = vec![0.0f32; hidden];
        s.mixed.copy_to_host(&mut h)?;
        Some(h)
    } else {
        None
    };

    if opts.skip_lm_head {
        if let Some(dst) = opts.store_hidden_to {
            // Device-to-device, in queue order (memcpy_h2d may host-memcpy `src` through the pinned bounce arena).
            check_rc("store hidden", unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    dst as *mut u8,
                    s.mixed.as_ptr() as *const u8,
                    (hidden * std::mem::size_of::<f32>()) as i64,
                )
            })?;
        }
        // No argmax read here: the step's own leading `device_sync` drains the round (WAR rule).
        decode_table_maintain(weights)?;
        session.pos += 1;
        buf.qwen4exp_dec = Some(s);
        buf.qwen4exp_moe = Some(ms);
        gc.scratch = Some(buf);
        return Ok(ForwardResult {
            logits: Vec::new(),
            all_logits: None,
            hidden_state: hidden_out,
            all_hidden_states: None,
            next_token: None,
            logprobs: None,
        });
    }

    let rc = unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_IQ4_XS, weights.output.as_ptr(), &None, s.mixed.as_ptr(), buf.logits.as_mut_ptr(),
            vocab as i32, hidden as i32,
        )
    };
    check_rc("LM head", rc)?;

    let (next_token, token_logprobs) = if opts.want_logprobs {
        let k = (opts.top_logprobs_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);
        let rc = unsafe {
            elementwise::laiath_logprobs_topk_rows(
                buf.logits.as_ptr(), vocab as i32, opts.eos_id as i32, if opts.mask_eos { 1 } else { 0 }, k as i32,
                buf.logprobs_lse.as_mut_ptr(), buf.logprobs_ids.as_mut_ptr(), buf.logprobs_logits.as_mut_ptr(), 1,
            )
        };
        check_rc("logprobs_topk_rows", rc)?;
        let mut lse = [0.0f32; 1];
        let mut ids = vec![0i32; k];
        let mut logits_top = vec![0.0f32; k];
        buf.logprobs_lse.copy_to_host(&mut lse)?;
        buf.logprobs_ids.copy_to_host(&mut ids)?;
        buf.logprobs_logits.copy_to_host(&mut logits_top)?;
        let top: Vec<(u32, f32)> = ids
            .iter()
            .zip(logits_top.iter())
            .filter(|&(&id, _)| id >= 0)
            .map(|(&id, &lg)| (id as u32, lg - lse[0]))
            .collect();
        (ids[0] as u32, Some(TokenLogprobs { chosen_logprob: logits_top[0] - lse[0], top }))
    } else {
        let rc = unsafe {
            elementwise::laiath_argmax_f32(
                buf.logits.as_ptr(), vocab as i32, opts.eos_id as i32, if opts.mask_eos { 1 } else { 0 },
                buf.argmax_out.as_mut_ptr(),
            )
        };
        check_rc("argmax", rc)?;
        let mut a = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut a)?;
        (a[0] as u32, None)
    };

    // C-PF (WP17): issue the next step's ids now, so the worker overlaps the drained-point table maintenance.
    // `ple_block` already pushed `token_id`, so the session history here is the next entry's history.
    if !opts.want_logits {
        if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
            pf.issue_drain(vec![ple_ids_for(session.ple_history(), next_token, &g4.ple_params)]);
        }
    }

    let logits_host = if opts.want_logits {
        let mut h = vec![0.0f32; vocab];
        buf.logits.copy_to_host(&mut h)?;
        h
    } else {
        Vec::new()
    };

    // Drained point (WP12 WAR rule): the argmax / logprobs / logits `copy_to_host` above observed the round's
    // last kernel on the in-order compute queue, and no kernel of the next round is enqueued yet. The next
    // round's per-layer `tier_copies_barrier` (qwen4exp_moe.rs) orders its K2 after the copies issued here.
    decode_table_maintain(weights)?;

    session.pos += 1;
    buf.qwen4exp_dec = Some(s);
    buf.qwen4exp_moe = Some(ms);
    gc.scratch = Some(buf);
    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: hidden_out,
        all_hidden_states: None,
        next_token: Some(next_token),
        logprobs: token_logprobs,
    })
}

/// Table-mode maintenance (promote/demote, drain) once per decode forward, under the pool lock, at the
/// drained point at the end of the forward (the first MoE layer is layer 0, so `layer_idx` 0 marks a new forward).
pub(super) fn decode_table_maintain(weights: &ModelWeights) -> Result<()> {
    if crate::model::expert_ssd_store::table_active() {
        weights.with_decode_ssd_pool(|pool| pool.table_maintain(0))?;
    }
    Ok(())
}

/// WP-S1q78: the MTP verify's drained-point maintenance with the overlap knob on (default; `LAIATH_Q4E_MAINT_OVERLAP=0` = off): the `pre` half only (hits and
/// smoe-counter readbacks); the `post` half runs after the next draft chain is submitted (`Q4eSpec::do_drafts`).
pub(super) fn decode_table_maintain_pre(weights: &ModelWeights) -> Result<()> {
    if crate::model::expert_ssd_store::table_active() {
        weights.with_decode_ssd_pool(|pool| pool.table_maintain_pre(0))?;
    }
    Ok(())
}

/// Upload the 16 gathered PLE rows into `s.emb` (WP18a). Pinned path: `HostBuffer::write` then
/// `async_copy_to_device` (no blocking wait). `emb_pin == None` keeps the blocking `copy_from_host` and
/// counts `pin_fallback`. Returns true when the pinned path was used.
///
/// WAR rule (RT-V7-5): `emb_pin` is next written at layer 1 of step N+1. Before that the in-order queue has
/// drained at step N's drained-point readback (argmax / logprobs), or, on the skip_lm_head path (no readback),
/// at step N+1's blocking `buf.positions.copy_from_host` and `s.block_out.copy_from_host`, which run before
/// `ple_block`. A later change that makes those two async must add a wait on the previous `emb_pin` copy.
fn ple_upload_rows(s: &Qwen4ExpDecodeScratch, rows: &[f32]) -> Result<bool> {
    if rows.len() != PLE_EMB_LEN {
        bail!("qwen4exp PLE rows len {} != {PLE_EMB_LEN}", rows.len());
    }
    let Some(pin) = s.emb_pin.as_ref() else {
        s.emb.copy_from_host(rows)?;
        crate::model::arch::qwen4exp_ple::note_pin_fallback();
        return Ok(false);
    };
    let bytes = std::mem::size_of_val(rows);
    // SAFETY: `rows` is `bytes` initialised bytes; `pin` has PLE_EMB_LEN * 4 bytes.
    unsafe { pin.write(0, std::slice::from_raw_parts(rows.as_ptr() as *const u8, bytes)) };
    pin.async_copy_to_device(s.emb.as_mut_ptr() as *mut u8, 0, bytes)?;
    Ok(true)
}

/// PLE at layer 1 (C-PLE): host row gather, K4 key/value, K7 on the residual. The token is pushed
/// into both history carriers right after the row ids are formed (DA-16).
#[allow(clippy::too_many_arguments)]
pub(super) fn ple_block(
    weights: &ModelWeights,
    g4: &crate::model::arch::qwen4exp::Qwen4ExpGlobals,
    q4: &crate::model::arch::qwen4exp::Qwen4ExpLayerWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gc: &mut GpuSessionCache,
    s: &mut Qwen4ExpDecodeScratch,
    eps: f32,
) -> Result<()> {
    let (Some(ple_key), Some(ple_value), Some(conv1d), Some(nk), Some(nq), Some(nc)) = (
        q4.ple_key.as_ref(), q4.ple_value.as_ref(), q4.ple_conv1d.as_ref(),
        q4.ple_norm_key.as_ref(), q4.ple_norm_query.as_ref(), q4.ple_norm_conv.as_ref(),
    ) else {
        bail!("qwen4exp PLE layer {QWEN4EXP_PLE_LAYER}: missing ple tensors");
    };
    let conv_elems = g4.ple_params.conv_hist_cols() * PLE_CONV_CHANNELS;
    if conv_elems != QWEN4EXP_PLE_STATE_ELEMS {
        bail!("qwen4exp PLE conv state elems {conv_elems} != pool {QWEN4EXP_PLE_STATE_ELEMS}");
    }
    let Some(conv_state) = gc.ple_conv_state.as_ref() else {
        bail!("qwen4exp PLE: GpuSessionCache has no ple_conv_state");
    };
    if conv_state.len() < conv_elems {
        bail!("qwen4exp PLE: ple_conv_state len {} < {conv_elems}", conv_state.len());
    }

    // Row ids from history ++ [token]; then push into both carriers.
    let mut hist: Vec<u32> = session.ple_history().to_vec();
    hist.push(token_id);
    let ids = ple_row_ids(&hist, &g4.ple_params);
    session.ple_history_push(token_id, QWEN4EXP_PLE_HISTORY);
    push_keep(&mut gc.ple_history, token_id, QWEN4EXP_PLE_HISTORY);

    if let Some(pf) = g4.ple_prefetch.as_ref() {
        // C-PF: rows from the prefetch worker (or the sync gather inside collect on a miss / sync mode).
        let rows = pf.collect(&[ids]).map_err(|e| anyhow::anyhow!("qwen4exp PLE prefetch: {e}"))?;
        ple_upload_rows(s, &rows)?;
    } else {
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4exp PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        gather_rows(table, g4.ple.row_bytes, &ids, &mut s.emb_host).map_err(|e| anyhow::anyhow!("qwen4exp PLE gather: {e}"))?;
        ple_upload_rows(s, &s.emb_host)?;
    }

    let hidden = s.hidden;
    check_rc("ple key matvec", unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_BF16, ple_key.as_ptr(), &None, s.emb.as_ptr(), s.key.as_mut_ptr(), (HC * hidden) as i32, PLE_EMB_LEN as i32,
        )
    })?;
    check_rc("ple value matvec", unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_BF16, ple_value.as_ptr(), &None, s.emb.as_ptr(), s.val.as_mut_ptr(), hidden as i32, PLE_EMB_LEN as i32,
        )
    })?;
    let rc = unsafe {
        k7::laiath_ple_mix_f32(
            s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
            conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr(),
            1, HC as i32, hidden as i32, 4, 3, eps,
        )
    };
    check_rc("ple_mix", rc)?;
    kernel_tier_once("ple_mix", "f32", "fast");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syn_rows(seed: u32) -> Vec<f32> {
        (0..PLE_EMB_LEN as u32).map(|i| f32::from_bits(0x3f80_0000 | (i.wrapping_mul(2654435761).wrapping_add(seed * 7919) & 0x007f_ffff))).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// Run the three-step upload sequence of DA-41 (a) / RT-V7-5 through `ple_upload_rows`; returns the
    /// readbacks of the three steps. Step 1 drains with a readback; step 2 only with a blocking
    /// `copy_from_host` of an unrelated buffer (the skip_lm_head drain); step 3 follows.
    fn three_steps(s: &Qwen4ExpDecodeScratch) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        for step in 0..3u32 {
            let rows = syn_rows(step + 1);
            ple_upload_rows(s, &rows).unwrap();
            if step == 1 {
                s.block_out.copy_from_host(&vec![0.5f32; s.hidden]).unwrap();
            }
            let mut back = vec![0f32; PLE_EMB_LEN];
            s.emb.copy_to_host(&mut back).unwrap();
            assert_eq!(bits(&back), bits(&rows), "step {step}");
            out.push(back);
        }
        out
    }

    /// DA-41 (a): rows uploaded through `emb_pin` + `async_copy_to_device` equal a `copy_from_host` upload,
    /// across three steps with different rows (WAR drain points). Control: the step rows differ.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_emb_async_upload_rows_equal() {
        let gpu = GpuDevice::init().expect("ple_emb_async_upload_rows_equal: GPU init failed");
        let s = Qwen4ExpDecodeScratch::alloc(&gpu, 64).unwrap();
        assert!(s.emb_pin.is_some(), "pinned host buffer must allocate on the target box");
        let got = three_steps(&s);
        let reference = gpu.alloc::<f32>(PLE_EMB_LEN).unwrap();
        for (step, g) in got.iter().enumerate() {
            let rows = syn_rows(step as u32 + 1);
            reference.copy_from_host(&rows).unwrap();
            let mut back = vec![0f32; PLE_EMB_LEN];
            reference.copy_to_host(&mut back).unwrap();
            assert_eq!(bits(g), bits(&back), "step {step} vs copy_from_host");
        }
        assert_ne!(bits(&got[0]), bits(&got[1]), "control: step rows differ");
        assert_ne!(bits(&got[1]), bits(&got[2]), "control: step rows differ");
    }

    /// RT-V7-11: `emb_pin == None` (forced) keeps `copy_from_host`, counts one `pin_fallback` per step and
    /// uploads the same rows.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_emb_pin_fallback_forced() {
        use crate::model::arch::qwen4exp_ple::pin_fallback_count;
        let gpu = GpuDevice::init().expect("ple_emb_pin_fallback_forced: GPU init failed");
        let mut s = Qwen4ExpDecodeScratch::alloc(&gpu, 64).unwrap();
        s.emb_pin = None; // test hook: force the fallback branch
        let before = pin_fallback_count();
        let got = three_steps(&s);
        assert_eq!(pin_fallback_count() - before, 3, "one pin_fallback per step");
        assert_ne!(bits(&got[0]), bits(&got[1]));
    }

    /// DA-16: a restore leaves gc ahead of the session; the sync copies it, and is a no-op when equal.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_history_sync_copies_restored() {
        let mut sess: Vec<u32> = Vec::new();
        assert!(ple_history_sync(&[7, 9], &mut sess));
        assert_eq!(sess, vec![7, 9]);
        assert!(!ple_history_sync(&[7, 9], &mut sess));
        assert_eq!(sess, vec![7, 9]);
    }

    /// DA-39: the drain ids (history after the push ++ next token) equal the next entry's ids after the sync.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_drain_ids_match_next_entry() {
        use crate::model::arch::qwen4exp_ple::PleParams;
        let mut offs = [0u64; crate::model::arch::qwen4exp_ple::PLE_N_HEADS];
        let mut vocab = [0u64; crate::model::arch::qwen4exp_ple::PLE_N_HEADS];
        for h in 0..offs.len() {
            vocab[h] = 20_000_003 + 10 * h as u64;
            offs[h] = if h == 0 { 0 } else { offs[h - 1] + vocab[h - 1] };
        }
        let p = PleParams {
            ngram_size: 3, heads_per_ngram: 8, conv_kernel: 4, eos_token_id: 248044, image_token_id: 248056,
            layer_multipliers: [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9],
            head_offsets: offs, head_vocab_sizes: vocab,
        };
        let keep = QWEN4EXP_PLE_HISTORY;
        let mut sess: Vec<u32> = Vec::new();
        let mut gc: Vec<u32> = Vec::new();
        let toks: Vec<u32> = (0..keep as u32 + 6).map(|i| 1000 + i * 37).collect();
        let mut cap_reached = false;
        for w in toks.windows(2) {
            let (tok, next) = (w[0], w[1]);
            ple_history_sync(&gc, &mut sess);
            // step N: ple_block pushes `tok` into both carriers, then the drained point forms the drain ids.
            push_keep(&mut sess, tok, keep);
            push_keep(&mut gc, tok, keep);
            cap_reached |= sess.len() == keep;
            let drain = ple_ids_for(&sess, next, &p);
            // step N+1 entry: sync (no restore), then the entry ids.
            ple_history_sync(&gc, &mut sess);
            assert_eq!(drain, ple_ids_for(&sess, next, &p));
            // control: a restored gc history changes the entry ids, so the drain ids would be stale.
            let restored: Vec<u32> = vec![7, 9, 11];
            let mut sess2 = sess.clone();
            ple_history_sync(&restored, &mut sess2);
            assert_ne!(drain, ple_ids_for(&sess2, next, &p));
        }
        assert!(cap_reached, "history cap must be reached");
    }
}
