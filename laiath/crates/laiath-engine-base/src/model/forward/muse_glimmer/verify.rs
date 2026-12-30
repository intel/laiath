// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! muse-glimmer m-row verify forward (speculative decode, m = 1..16 rows at consecutive positions).
//!
//! One body, two returns: [`verify_muse_glimmer`] gives the per-row argmax (device mask), and
//! [`verify_muse_glimmer_logits`] the `m x vocab` post-softcap rows (the caller masks on the host when the
//! device mask cannot express its stop ids). Both commit the same effects on success: K/V rows at
//! `[pos, pos + m)` for every layer, the tap rows when a capture target is installed, and `session.pos += m`.
//!
//! On any error (a typed [`MgVerifyDeclined`] from a layer entry or the lm_head included) `session.pos` is not
//! advanced and the error is returned unchanged: no retry and no other kernel. K/V rows already written past
//! `session.pos` are rewritten before they are read, so the caller may continue on the single-token decode.
//!
//! Per row the pipeline is the AR decode's: embedding lookup -> weightless RMSNorm (host) -> 52 layers in
//! [`LayerMode::Verify`] -> `output_norm` -> `output` -> logits head (scale, then softcap).

use anyhow::Result;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

use super::decode::{apply_logits_head_device, embedding_norm_host};
use super::layer::{
    mg_verify_uses_dpas, muse_glimmer_layer_forward, verify_entry, LayerKind, LayerMode, MgVerifyDeclined,
    MgVerifyOpts, MuseGlimmerDims, VerifyOp,
};
use crate::model::forward::llama::layer::PagedKv;
use crate::model::forward::qwen::phase_state::{capture_tap_gpu, EXTRACT_LAYERS};
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::embed_lookup;
use crate::model::weights::{tensor_dtype, KQuantSoa, LayerWeights, ModelWeights};

/// Widest verify block (rows) the verify scratch and the per-row mask word serve.
pub const MG_VERIFY_MAX_M: usize = 16;

/// SDP partial slots the verify scratch must hold for q_len 16 (`m * 4096` slots always serve the m-row attention).
const MG_VERIFY_PART_SLOTS: usize = MG_VERIFY_MAX_M * 4096;

/// Greedy ids of the `ids.len()` rows. `mask_eos[r]` masks `eos_id` in row r's argmax (bit r of the device mask).
pub fn verify_muse_glimmer(
    weights: &ModelWeights,
    ids: &[u32],
    mask_eos: &[bool],
    eos_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    opts: MgVerifyOpts,
) -> Result<Vec<u32>> {
    let (tokens, _) = verify_common(weights, ids, mask_eos, eos_id, session, gpu, gc, false, opts)?;
    Ok(tokens)
}

/// The `ids.len() x vocab` post-softcap logits rows (row-major), no mask applied.
pub fn verify_muse_glimmer_logits(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    opts: MgVerifyOpts,
) -> Result<Vec<f32>> {
    let (_, logits) = verify_common(weights, ids, &vec![false; ids.len()], 0, session, gpu, gc, true, opts)?;
    Ok(logits)
}

#[allow(clippy::too_many_arguments)]
fn verify_common(
    weights: &ModelWeights,
    ids: &[u32],
    mask_eos: &[bool],
    eos_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    want_logits: bool,
    opts: MgVerifyOpts,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let m = ids.len();
    anyhow::ensure!((1..=MG_VERIFY_MAX_M).contains(&m), "muse-glimmer verify: m={m} outside 1..={MG_VERIFY_MAX_M}");
    anyhow::ensure!(mask_eos.len() == m, "muse-glimmer verify: mask_eos len {} != m {m}", mask_eos.len());
    let pos = session.pos;
    anyhow::ensure!(pos > 0, "muse-glimmer verify requires a prefilled session (pos > 0)");
    anyhow::ensure!(
        pos + m <= session.max_context,
        "muse-glimmer verify: context overflow {pos} + {m} > {}", session.max_context
    );

    // Dedicated 16-row scratch (reuses the batched-verify slot, never touched by this arch otherwise) and the
    // m x vocab logits buffer; both go back to the cache on every exit, error included.
    if gc.scratch_batched.is_none() || gc.batched_seq_len != MG_VERIFY_MAX_M {
        gc.scratch_batched = None;
        gc.scratch_batched = Some(ScratchBuffers::alloc_soa_min_part_slots(
            gpu, MG_VERIFY_MAX_M, 1, weights, MG_VERIFY_PART_SLOTS,
        )?);
        gc.batched_seq_len = MG_VERIFY_MAX_M;
    }
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;
    let mut buf = gc.scratch_batched.take().expect("verify scratch just ensured");
    let mut logits = match gc.verify_logits_batch.take() {
        Some(b) if b.len() >= MG_VERIFY_MAX_M * weights.vocab_size => b,
        _ => match gpu.alloc::<f32>(MG_VERIFY_MAX_M * weights.vocab_size) {
            Ok(b) => b,
            Err(e) => {
                gc.scratch_batched = Some(buf);
                return Err(anyhow::anyhow!("muse-glimmer verify logits alloc: {e:?}"));
            }
        },
    };

    let result = verify_body(weights, ids, mask_eos, eos_id, pos, blocks_per_session, gpu, gc, &mut buf, &mut logits, want_logits, opts);
    gc.scratch_batched = Some(buf);
    gc.verify_logits_batch = Some(logits);
    let out = result?;
    session.pos = pos + m;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn verify_body(
    weights: &ModelWeights,
    ids: &[u32],
    mask_eos: &[bool],
    eos_id: u32,
    pos: usize,
    blocks_per_session: i32,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    buf: &mut ScratchBuffers,
    logits: &mut DeviceBuffer<f32>,
    want_logits: bool,
    opts: MgVerifyOpts,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let m = ids.len();
    let hidden_size = weights.hidden_size;
    let vocab = weights.vocab_size;
    let cfg = weights.config.muse_glimmer.as_ref()
        .ok_or_else(|| anyhow::anyhow!("muse-glimmer verify on a model without a muse-glimmer config"))?;

    let pos_ids: Vec<i32> = (pos as i32..(pos + m) as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    let hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let mut h = embed_lookup(&weights.token_embd_cpu, embd_dtype, ids, hidden_size)?;
        debug_assert_eq!(h.len(), m * hidden_size);
        embedding_norm_host(&mut h, hidden_size, cfg.rms_eps);
        h
    };
    buf.hidden.copy_from_host(&hidden_host)?;

    let page_size_i32 = gc.page_size as i32;
    // Block table must cover [pos, pos + m) before the paged writes.
    gc.ensure_paged_block_capacity_self(pos + m - 1)?;

    let inter = weights.gguf.get_u32("muse-glimmer.feed_forward_length")? as usize;
    let dims_for = |il: usize| {
        let global = cfg.layer_global[il];
        MuseGlimmerDims {
            mode: LayerMode::Verify,
            hidden: hidden_size,
            n_heads: weights.n_heads,
            n_kv: weights.n_kv_heads,
            head_dim: weights.head_dim,
            inter,
            seq_q: m,
            pos_start: pos,
            window_len: if global { 0 } else { cfg.sliding_window },
            kind: if global { LayerKind::Global } else { LayerKind::Sliding },
            rms_eps: cfg.rms_eps,
            post_norm_eps: cfg.post_norm_eps,
            verify_dpas: mg_verify_uses_dpas(opts, m),
        }
    };

    for il in 0..weights.n_layers {
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len() {
            &weights.layers[il]
        } else {
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let (_, fa_rank) = gc.layer_map[il];
        let block_table = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer verify requires fa_block_tables_dev populated"))?
            [fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer verify requires the bf16 paged KV backing"))?;
        let kv = PagedKv {
            k_pool: backing.k_mut_ptr(fa_rank),
            v_pool: backing.v_mut_ptr(fa_rank),
            block_table,
            page_size: page_size_i32,
            fa_layer_rank: fa_rank as i32,
            blocks_per_session,
            total_pool_blocks: backing.blocks_for(fa_rank) as i32,
        };
        muse_glimmer_layer_forward(layer, weights, buf, gpu, &dims_for(il), kv)?;
        // Hidden tap of the m rows for the drafter; nothing happens when no capture target is installed.
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    capture_tap_gpu(li, layers.len(), hidden_size, m, &buf.hidden);
                }
            }
        });
    }

    // Final norm over the m rows (row r bit-identical to the AR decode's one-row final norm), then the m-row
    // lm_head and the logits head.
    let rc = unsafe {
        elementwise::laiath_muse_glimmer_verify_rms_norm_f32_6656(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            m as i32, hidden_size as i32, cfg.rms_eps,
        )
    };
    if rc != 0 {
        return Err(anyhow::Error::new(MgVerifyDeclined { op: VerifyOp::RmsNorm.name(), m, rc }));
    }
    lm_head_rows(weights, buf.scratch.as_ptr(), logits.as_mut_ptr(), m)?;
    apply_logits_head_device(logits.as_mut_ptr(), m * vocab, cfg.logit_scale, cfg.final_softcap)?;

    if want_logits {
        let mut host = vec![0.0f32; m * vocab];
        logits.copy_to_host(&mut host)?;
        return Ok((Vec::new(), host));
    }

    // One bit per row (m <= 16 < 64): bit r = mask_eos[r], one row per mask slot.
    let mask_bits: u64 = mask_eos.iter().enumerate()
        .fold(0u64, |acc, (r, &f)| if f { acc | (1u64 << r) } else { acc });
    let rc = unsafe {
        elementwise::laiath_argmax_f32_m_sessmask(
            logits.as_ptr(), vocab as i32, eos_id as i32,
            // eos-mask-via-caller: spec_decode/dflash2.rs:dflash2_verify_step_muse_glimmer
            mask_bits, 1, buf.argmax_out.as_mut_ptr(), m as i32,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("muse-glimmer verify GPU argmax failed (rc={rc})"));
    }
    let mut ids_host = vec![0i32; m];
    buf.argmax_out.copy_to_host(&mut ids_host)?;
    Ok((ids_host.into_iter().map(|v| v as u32).collect(), Vec::new()))
}

/// m-row lm_head: the muse-glimmer Q4_K verify entry only. Any non-zero rc, or an output that is not Q4_K with
/// SoA planes, is a typed decline (no other kernel: another entry would break row invariance).
fn lm_head_rows(weights: &ModelWeights, input: *const f32, logits: *mut f32, m: usize) -> Result<()> {
    let entry = verify_entry(VerifyOp::LmHead, LayerMode::Verify).expect("Verify mode has an lm_head entry");
    let declined = |rc: i32| anyhow::Error::new(MgVerifyDeclined { op: VerifyOp::LmHead.name(), m, rc });
    let Some(KQuantSoa::Q4K { d, dmin, scales, qs }) = &weights.output_kq_soa else {
        return Err(declined(-1));
    };
    if weights.output_dtype != 12 {
        return Err(declined(-1));
    }
    let rc = unsafe {
        laiath_kernels::dequant::laiath_muse_glimmer_verify_q4k_lm_head(
            d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(), input, logits,
            m as i32, weights.vocab_size as i32, weights.hidden_size as i32,
        )
    };
    if rc != 0 {
        return Err(declined(rc));
    }
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[laiath] KERNEL-TIER op=verify_{} dtype={} tier={}", VerifyOp::LmHead.name(), entry.dtype(), entry.tier());
    }
    Ok(())
}
