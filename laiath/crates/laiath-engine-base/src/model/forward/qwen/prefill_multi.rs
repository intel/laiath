// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Batched cold prefill of N bidirectional (Instant) sequences in ONE forward.
//! `prefill_multi_from_pos_qwen` is the causal variant (per-member start_pos).
//!
//! Plan CT-3 (`10-26-batched-prefill-decisions`). The row-wise ops (embedding,
//! norms, FA-layer projections, FFN GEMMs, residuals, final norm) run once over
//! `m_total = sum(len_i)` rows; the per-sequence ops run per member on its own
//! row window: KV write + paged non-causal SDP through the member's block
//! table, and `gdn_forward` with the member's own (cold, zero) recurrent state.
//!
//! The layer body mirrors the Instant arm of `prefill_with_cache_qwen`
//! (`prefill.rs`), which is NOT edited (single-path numerics unchanged). The FA
//! arm composes `fa_forward_kv_only_qwen` + a local paged SDP wrapper +
//! `fa_apply_gate_and_out_qwen` (the `prefill_from_pos_qwen` composition).

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use crate::model::weights::{ModelWeights, LayerType, LayerWeights};
use crate::model::scratch::ScratchBuffers;
use super::super::gemma4::prefill_dense_m_bucket;
use crate::model::forward_result::ForwardResult;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::embed_lookup_rot;
use crate::model::bf16_act;

#[allow(unused_imports)]
use super::layer_dispatch::*;

/// One member of a batched prefill: its prompt, its (empty) session and its
/// own paged-KV cache (block table already allocated for `input_ids.len()`).
pub struct MultiSeq<'a> {
    pub input_ids: &'a [u32],
    pub session: &'a mut crate::cache::Session,
    pub gpu_cache: &'a mut GpuSessionCache,
}

/// One member of a causal batched prefill (`prefill_multi_from_pos_qwen`): the
/// window `input_ids` continues the member's session at `start_pos`
/// (`session.pos == start_pos`; its `gpu_cache` already holds the KV and the
/// GDN/conv state of the first `start_pos` tokens, blocks allocated for
/// `start_pos + input_ids.len()`).
pub struct MultiSeqAt<'a> {
    pub input_ids: &'a [u32],
    pub start_pos: usize,
    pub session: &'a mut crate::cache::Session,
    pub gpu_cache: &'a mut GpuSessionCache,
}

/// RAII-style row window over the row-major I/O buffers `gdn_forward` takes
/// from the base pointer of `ScratchBuffers` (`scratch`, `scratch_bf16`,
/// `attn_out`, `attn_out_bf16`). `enter` swaps them for non-owning
/// `borrow_bytes` aliases at a row offset; `leave` swaps the owners back.
/// Intermediates stay at base (written fresh per call). Must always be left
/// (the saved owners live in this struct; dropping it without `leave` would
/// free the donors under the aliases), hence `must_use`.
#[must_use]
struct RowWindow {
    scratch: DeviceBuffer<f32>,
    scratch_bf16: Option<DeviceBuffer<u16>>,
    attn_out: DeviceBuffer<f32>,
    attn_out_bf16: Option<DeviceBuffer<u16>>,
}

impl RowWindow {
    fn enter(buf: &mut ScratchBuffers, row_off: usize, rows: usize, hidden: usize) -> Self {
        let off = row_off * hidden;
        let n = rows * hidden;
        let a = DeviceBuffer::<f32>::borrow_bytes(&buf.scratch, off * 4, n);
        let b = buf.scratch_bf16.as_ref()
            .map(|d| DeviceBuffer::<u16>::borrow_bytes(d, off * 2, n));
        let c = DeviceBuffer::<f32>::borrow_bytes(&buf.attn_out, off * 4, n);
        let d = buf.attn_out_bf16.as_ref()
            .map(|d| DeviceBuffer::<u16>::borrow_bytes(d, off * 2, n));
        RowWindow {
            scratch: std::mem::replace(&mut buf.scratch, a),
            scratch_bf16: std::mem::replace(&mut buf.scratch_bf16, b),
            attn_out: std::mem::replace(&mut buf.attn_out, c),
            attn_out_bf16: std::mem::replace(&mut buf.attn_out_bf16, d),
        }
    }

    fn leave(self, buf: &mut ScratchBuffers) {
        buf.scratch = self.scratch;
        buf.scratch_bf16 = self.scratch_bf16;
        buf.attn_out = self.attn_out;
        buf.attn_out_bf16 = self.attn_out_bf16;
    }
}

/// Paged SDP for one member (non-causal for bidirectional prompts, causal with
/// `kv_len = start_pos + len` for the from-pos path) on its Q/O row window. Differs from
/// `fa_prefill_sdp_hd256_paged` in that the Q/O format is keyed on `m_total`
/// (the row count the Q projection ran over), not on the member's length.
#[allow(clippy::too_many_arguments)]
unsafe fn member_sdp(
    buf: &mut ScratchBuffers,
    weights: &ModelWeights,
    row_off: usize,
    len: usize,
    kv_len: usize,
    is_causal: bool,
    m_total: usize,
    kv_k: *const u16,
    kv_v: *const u16,
    block_table: *const i32,
    page_size: i32,
    blocks_per_session: i32,
    fa_rank: i32,
    total_pool_blocks: i32,
) -> Result<(), anyhow::Error> {
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let off = row_off * n_heads * head_dim;
    let n = (len * n_heads * head_dim) as i32;
    let fa_bf16 = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0")
        && m_total > 64
        // fa_q is bf16 only when the Q-side said so (type 143 / Hadamard
        // keeps an f32 fa_q at m_total > 64).
        && crate::model::layers::attention::FA_Q_BF16.with(|c| c.get());
    let alpha = buf.fa_alpha_ones.as_ref().unwrap().as_ptr();
    let (q, o): (*const u16, *mut u16) = if fa_bf16 {
        (
            unsafe { (buf.fa_q.as_ptr() as *const u16).add(off) },
            unsafe { (buf.fa_out.as_mut_ptr() as *mut u16).add(off) },
        )
    } else {
        let qb = unsafe { buf.fa_qbf16.as_ref().unwrap().as_mut_ptr().add(off) };
        unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16(buf.fa_q.as_ptr().add(off), qb, n);
        }
        (qb as *const u16, unsafe { buf.fa_obf16.as_ref().unwrap().as_mut_ptr().add(off) })
    };
    let rc = unsafe {
        laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_paged(
            q, o, alpha,
            len as i32, kv_len as i32,
            n_heads as i32, n_kv as i32,
            i32::from(is_causal),
            kv_k, kv_v, block_table,
            page_size, blocks_per_session, fa_rank, total_pool_blocks,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("prefill_multi paged SDP failed rc={rc}"));
    }
    if !fa_bf16 {
        unsafe {
            laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                buf.fa_obf16.as_ref().unwrap().as_ptr().add(off),
                buf.fa_out.as_mut_ptr().add(off),
                n,
            );
        }
    }
    Ok(())
}

/// Prefill N cold bidirectional sequences in one forward. Returns one
/// `ForwardResult` per sequence (same shape as `prefill_with_cache_qwen`'s).
/// Bails on a non-bidirectional model, a non-empty session, a compressed or
/// flat KV cache, M-RoPE tables, or non-resident layers.
pub fn prefill_multi_qwen(
    weights: &ModelWeights,
    seqs: &mut [MultiSeq<'_>],
    gpu: &GpuDevice,
) -> Result<Vec<ForwardResult>, anyhow::Error> {
    anyhow::ensure!(
        weights.config.prompt_bidirectional && !crate::model::arch_dispatch::is_gemma4(weights),
        "prefill_multi requires a bidirectional-prompt Qwen model"
    );
    let mut at: Vec<MultiSeqAt<'_>> = seqs
        .iter_mut()
        .map(|s| MultiSeqAt {
            input_ids: s.input_ids,
            start_pos: 0,
            session: &mut *s.session,
            gpu_cache: &mut *s.gpu_cache,
        })
        .collect();
    prefill_multi_impl(weights, &mut at, gpu, false)
}

/// Prefill N causal windows, each continuing its member's session at its own
/// `start_pos` (0 or > 0), in one forward. Same row-wise structure as
/// `prefill_multi_qwen`; per member: positions `start_pos..`, KV write at
/// `start_pos`, causal paged SDP with `kv_len = start_pos + len`, and the GDN
/// recurrent + conv state taken from (and left resident in) the member's
/// `gpu_cache`, exactly as `prefill_from_pos_qwen` does. Requires a causal-prompt
/// Qwen model (a bidirectional model cannot continue from a prefix).
pub fn prefill_multi_from_pos_qwen(
    weights: &ModelWeights,
    seqs: &mut [MultiSeqAt<'_>],
    gpu: &GpuDevice,
) -> Result<Vec<ForwardResult>, anyhow::Error> {
    anyhow::ensure!(
        !weights.config.prompt_bidirectional && !crate::model::arch_dispatch::is_gemma4(weights),
        "prefill_multi_from_pos requires a causal-prompt Qwen model"
    );
    anyhow::ensure!(
        std::env::var("LAIATH_GDN_BF16_STATE").ok().as_deref() != Some("1"),
        "prefill_multi_from_pos does not support LAIATH_GDN_BF16_STATE=1"
    );
    prefill_multi_impl(weights, seqs, gpu, true)
}

fn prefill_multi_impl(
    weights: &ModelWeights,
    seqs: &mut [MultiSeqAt<'_>],
    gpu: &GpuDevice,
    causal: bool,
) -> Result<Vec<ForwardResult>, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    anyhow::ensure!(!seqs.is_empty(), "prefill_multi: no sequences");
    anyhow::ensure!(
        weights.layers.len() == weights.n_layers
            && !weights.fold_mode
            && !crate::model::expert_ssd_store::moe_ssd_enabled(),
        "prefill_multi requires fully resident layers"
    );

    let hidden_size = weights.hidden_size;
    let n_seq = seqs.len();
    let mut lens = Vec::with_capacity(n_seq);
    let mut offs = Vec::with_capacity(n_seq);
    let mut m_total = 0usize;
    for (i, s) in seqs.iter().enumerate() {
        let len = s.input_ids.len();
        anyhow::ensure!(len > 0, "prefill_multi: sequence {i} is empty");
        anyhow::ensure!(
            causal || s.start_pos == 0,
            "prefill_multi: sequence {i} start_pos != 0"
        );
        anyhow::ensure!(
            s.session.pos == s.start_pos,
            "prefill_multi: sequence {i} session.pos {} != start_pos {}", s.session.pos, s.start_pos
        );
        anyhow::ensure!(
            s.start_pos + len <= s.session.max_context,
            "prefill_multi: sequence {i} end {} > max_context {}",
            s.start_pos + len, s.session.max_context
        );
        anyhow::ensure!(
            s.session.mrope_positions.is_none(),
            "prefill_multi: sequence {i} carries M-RoPE tables (images unsupported)"
        );
        let gc = &*s.gpu_cache;
        anyhow::ensure!(
            !gc.kv_format.is_turboquant()
                && gc.fa_backing_oscar.is_none()
                && gc.fa_backing.is_some()
                && gc.fa_block_tables_dev.is_some(),
            "prefill_multi: sequence {i} needs the plain bf16 paged KV cache"
        );
        offs.push(m_total);
        lens.push(len);
        m_total += len;
    }
    let n = m_total * hidden_size;

    let _fwd = laiath_kernels::trace::FwdScope::new(&format!("prefill_multi|b={n_seq}|m={m_total}"));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::PrefillWithCache);

    // ONE scratch for all rows (same Cold spare pool + bucket as the single path).
    // Issue 312 WP-MEM1: drop the decode-time SSD pool extension before scratch is allocated.
    weights.smoe_pool_decode_ext_shrink(gpu);
    let scratch_m = prefill_dense_m_bucket(m_total);
    let mut buf = match crate::model::session_cache::spare_scratch_take(
        crate::model::session_cache::SpareFlavor::Cold, |cap, _| cap == scratch_m,
    ) {
        Some((b, _)) => b,
        None => ScratchBuffers::alloc_soa(gpu, scratch_m, 1, weights)?,
    };

    // Positions [3 x m_total], axis-major, each member's 0..len run.
    {
        let mut pos_ids = Vec::with_capacity(3 * m_total);
        for _axis in 0..3 {
            for (&len, s) in lens.iter().zip(seqs.iter()) {
                pos_ids.extend(s.start_pos as i32..(s.start_pos + len) as i32);
            }
        }
        buf.positions.copy_from_host(&pos_ids)?;
    }
    // No image: every axis is 0..len, so the M-RoPE decode delta is 0.
    for s in seqs.iter_mut() {
        s.session.mrope_position_delta = 0;
    }

    // Embeddings of all members, concatenated.
    {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let all_ids: Vec<u32> = seqs.iter().flat_map(|s| s.input_ids.iter().copied()).collect();
        let hidden_host = embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, &all_ids, hidden_size, weights.config.embed_inverse_signs())?;
        debug_assert_eq!(hidden_host.len(), n);
        buf.hidden.copy_from_host(&hidden_host)?;
        bf16_act::maybe_roundtrip(&buf.hidden, n);
    }

    let eps = 1e-6_f32;
    let gdn_cfg = weights.config.gdn();
    let kv_stride = weights.n_kv_heads * weights.head_dim;

    for il in 0..weights.n_layers {
        let _s_layer = super::debug::layer_span(weights, il, "prefill");
        let layer: &LayerWeights = &weights.layers[il];

        // attn_norm over all rows
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                m_total as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("RMSNorm failed at layer {il}")); }
        if m_total <= 64 {
            bf16_act::maybe_roundtrip(&buf.scratch, n);
        }
        bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, n);

        match layer.layer_type {
            LayerType::Gdn => {
                let qkv_dim = gdn_cfg.qkv_dim();
                let conv_pad = gdn_cfg.conv_kernel - 1;
                // D2: every member long enough -> run the Instant forward directly on
                // the member's cache buffers (no D2D, no host D2H, no sync).
                let resident = !causal && crate::model::batched_trim_policy::resident_gdn_ok(&lens, conv_pad);
                for (i, s) in seqs.iter_mut().enumerate() {
                    let (r_i, len_i) = (offs[i], lens[i]);
                    let n_state = s.session.gdn_state(il).len();
                    let rw = RowWindow::enter(&mut buf, r_i, len_i, hidden_size);
                    if causal {
                        // Resident state, as `prefill_from_pos_qwen`: swap the
                        // member's cache buffers in, run, swap back. A cold
                        // member (start 0) begins from a zeroed recurrent state.
                        let gc = &mut *s.gpu_cache;
                        let gdn_idx = gc.sub_idx(il);
                        gc.flush_gdn_f32_shadow();
                        std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                        std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
                        // A cold member also starts from a zeroed conv history and
                        // runs the history arm (use_conv_history=true): zero
                        // history equals the zero-pad arm, and only the history
                        // arm leaves the new conv tail in the resident
                        // `conv_state_gpu`. The zero-pad arm writes it to
                        // `conv_state_new` (or not at all on the resident bf16
                        // path), which never reaches the member's cache, so the
                        // first decode step read an unset conv history.
                        let rc = if s.start_pos == 0 {
                            let n_conv = s.session.gdn_conv_state(il).len();
                            unsafe {
                                let a = laiath_kernels::elementwise::laiath_zero(buf.gdn_state.as_mut_ptr(), n_state as i32);
                                let b = laiath_kernels::elementwise::laiath_zero(buf.conv_state_gpu.as_mut_ptr(), n_conv as i32);
                                if a != 0 { a } else { b }
                            }
                        } else {
                            0
                        };
                        let res: Result<(), anyhow::Error> = if rc != 0 {
                            Err(anyhow::anyhow!("gdn state zero failed at layer {il}"))
                        } else {
                            crate::model::layers::gdn::gdn_forward(
                                layer.gdn.as_ref().unwrap(), weights, &mut buf, len_i, gpu, il,
                                None, true, /*use_conv_history=*/ true, /*skip_attn_out_f32_sync=*/ false,
                                /*scratch_bf16_live=*/ true,
                            )
                            .map(|()| bf16_act::maybe_roundtrip(&buf.attn_out, len_i * hidden_size))
                        };
                        std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                        std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
                        rw.leave(&mut buf);
                        res?;
                        if !gc.gdn_states_bf16.is_empty() {
                            let n_conv = s.session.gdn_conv_state(il).len();
                            unsafe {
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gc.gdn_states[gdn_idx].as_ptr(),
                                    gc.gdn_states_bf16[gdn_idx].as_mut_ptr(), n_state as i32);
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gc.gdn_conv_states[gdn_idx].as_ptr(),
                                    gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(), n_conv as i32);
                            }
                        }
                        gc.gdn_f32_shadow_dirty = false;
                        continue;
                    }
                    if resident {
                        // Swap the member's cache state/conv buffers into the scratch
                        // slots the Instant arm writes (state: buf.gdn_state; conv tail:
                        // buf.conv_state_new). Swapped back unconditionally below; no
                        // `?`/return between swap-in and swap-back. gpu_resident_state
                        // stays false so the conv-tail save still runs.
                        let gc = &mut *s.gpu_cache;
                        let gdn_idx = gc.sub_idx(il);
                        std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                        std::mem::swap(&mut buf.conv_state_new, &mut gc.gdn_conv_states[gdn_idx]);
                        let rc = unsafe {
                            laiath_kernels::elementwise::laiath_zero(buf.gdn_state.as_mut_ptr(), n_state as i32)
                        };
                        let res: Result<(), anyhow::Error> = if rc != 0 {
                            Err(anyhow::anyhow!("gdn state zero failed at layer {il}"))
                        } else {
                            crate::model::layers::gdn::gdn_forward(
                                layer.gdn.as_ref().unwrap(), weights, &mut buf, len_i, gpu, il,
                                None, false, false, /*skip_attn_out_f32_sync=*/ false,
                                /*scratch_bf16_live=*/ true,
                            )
                        };
                        let res = res.and_then(|()| {
                            bf16_act::maybe_roundtrip(&buf.attn_out, len_i * hidden_size);
                            if !super::phase_state::gdn_bf16_prefill_ran()
                                && !super::phase_state::gdn_prep_fused_saved_conv() {
                                let rc = unsafe {
                                    laiath_kernels::elementwise::laiath_gdn_save_conv_state(
                                        buf.qkv_conv.as_ptr(),
                                        buf.conv_state_new.as_mut_ptr(),
                                        qkv_dim as i32, len_i as i32, conv_pad as i32,
                                    )
                                };
                                if rc != 0 {
                                    return Err(anyhow::anyhow!("gdn_save_conv_state failed at layer {il}"));
                                }
                            }
                            Ok(())
                        });
                        std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                        std::mem::swap(&mut buf.conv_state_new, &mut gc.gdn_conv_states[gdn_idx]);
                        rw.leave(&mut buf);
                        res?;
                        if !gc.gdn_states_bf16.is_empty() {
                            let n_conv = s.session.gdn_conv_state(il).len();
                            unsafe {
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gc.gdn_states[gdn_idx].as_ptr(),
                                    gc.gdn_states_bf16[gdn_idx].as_mut_ptr(), n_state as i32);
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gc.gdn_conv_states[gdn_idx].as_ptr(),
                                    gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(), n_conv as i32);
                            }
                        }
                        continue;
                    }
                    // Cold member: zero state on the device (in order, no H2D).
                    let rc = unsafe {
                        laiath_kernels::elementwise::laiath_zero(buf.gdn_state.as_mut_ptr(), n_state as i32)
                    };
                    let res: Result<(), anyhow::Error> = if rc != 0 {
                        Err(anyhow::anyhow!("gdn state zero failed at layer {il}"))
                    } else {
                        crate::model::layers::gdn::gdn_forward(
                            layer.gdn.as_ref().unwrap(), weights, &mut buf, len_i, gpu, il,
                            None, false, false, /*skip_attn_out_f32_sync=*/ false,
                            /*scratch_bf16_live=*/ true,
                        )
                    };
                    let res = res.and_then(|()| {
                        bf16_act::maybe_roundtrip(&buf.attn_out, len_i * hidden_size);
                        if !super::phase_state::gdn_bf16_prefill_ran()
                            && !super::phase_state::gdn_prep_fused_saved_conv() {
                            let rc = unsafe {
                                laiath_kernels::elementwise::laiath_gdn_save_conv_state(
                                    buf.qkv_conv.as_ptr(),
                                    buf.conv_state_new.as_mut_ptr(),
                                    qkv_dim as i32, len_i as i32, conv_pad as i32,
                                )
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!("gdn_save_conv_state failed at layer {il}"));
                            }
                        }
                        Ok(())
                    });
                    rw.leave(&mut buf);
                    res?;

                    // Queue (no wait) the member's state: D2D into its GPU cache
                    // and D2H into its Session. The main queue is in order, so
                    // the next member's zero/gdn kernels run after these reads.
                    let n_state_b = (n_state * std::mem::size_of::<f32>()) as i64;
                    let n_conv = s.session.gdn_conv_state(il).len();
                    let n_conv_b = (n_conv * std::mem::size_of::<f32>()) as i64;
                    let gc = &mut *s.gpu_cache;
                    let gdn_idx = gc.sub_idx(il);
                    unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                            gc.gdn_states[gdn_idx].as_mut_ptr() as *mut u8,
                            buf.gdn_state.as_ptr() as *const u8, n_state_b);
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                            gc.gdn_conv_states[gdn_idx].as_mut_ptr() as *mut u8,
                            buf.conv_state_new.as_ptr() as *const u8, n_conv_b);
                        if !gc.gdn_states_bf16.is_empty() {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_states[gdn_idx].as_ptr(),
                                gc.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                                n_state as i32,
                            );
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_conv_states[gdn_idx].as_ptr(),
                                gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(),
                                n_conv as i32,
                            );
                        }
                        laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                            s.session.gdn_conv_state_mut(il).as_mut_ptr() as *mut u8,
                            buf.conv_state_new.as_ptr() as *const u8,
                            (qkv_dim * conv_pad * std::mem::size_of::<f32>()) as i64);
                        laiath_kernels::gpu::laiath_gpu_memcpy_async_raw(
                            s.session.gdn_state_mut(il).as_mut_ptr() as *mut u8,
                            buf.gdn_state.as_ptr() as *const u8, n_state_b);
                    }
                }
                // ONE host wait for all N members' queued state copies.
                if !resident {
                    gpu.sync();
                }
            }
            LayerType::FullAttention | LayerType::SlidingWindow => {
                let fa = layer.fa.as_ref().unwrap();
                crate::model::layers::attention::fa_forward_kv_only_qwen(
                    fa, weights, &mut buf, m_total, gpu,
                )?;
                bf16_act::maybe_roundtrip(&buf.fa_k, m_total * kv_stride);
                bf16_act::maybe_roundtrip(&buf.fa_v, m_total * kv_stride);
                buf.ensure_fa_bf16(gpu, m_total, weights)?;

                for (i, s) in seqs.iter().enumerate() {
                    let (r_i, len_i) = (offs[i], lens[i]);
                    let gc = &*s.gpu_cache;
                    let (_, fa_rank) = gc.layer_map[il];
                    let page_size_i32 = gc.page_size as i32;
                    let blocks_per_session = s.session.max_context.div_ceil(gc.page_size) as i32;
                    let bt_dev = gc.fa_block_tables_dev.as_ref().unwrap()[fa_rank].as_ptr();
                    let backing = gc.fa_backing.as_ref().unwrap();
                    let (k_dst, v_dst, total_pool_blocks) =
                        (backing.k_mut_ptr(fa_rank), backing.v_mut_ptr(fa_rank), backing.blocks_for(fa_rank) as i32);
                    let k_src = unsafe { buf.fa_k.as_ptr().add(r_i * kv_stride) };
                    let v_src = unsafe { buf.fa_v.as_ptr().add(r_i * kv_stride) };
                    let rc_k = unsafe {
                        laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                            k_dst, bt_dev, 0 /* per-layer pool pre-offset */,
                            blocks_per_session, page_size_i32,
                            s.start_pos as i32, kv_stride as i32, len_i as i32, k_src,
                        )
                    };
                    if rc_k != 0 {
                        return Err(anyhow::anyhow!("prefill_multi paged K write (layer {il} seq {i}) rc={rc_k}"));
                    }
                    let rc_v = unsafe {
                        laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                            v_dst, bt_dev, 0,
                            blocks_per_session, page_size_i32,
                            s.start_pos as i32, kv_stride as i32, len_i as i32, v_src,
                        )
                    };
                    if rc_v != 0 {
                        return Err(anyhow::anyhow!("prefill_multi paged V write (layer {il} seq {i}) rc={rc_v}"));
                    }
                    unsafe {
                        member_sdp(
                            &mut buf, weights, r_i, len_i, s.start_pos + len_i, causal, m_total,
                            k_dst as *const u16, v_dst as *const u16, bt_dev,
                            page_size_i32, blocks_per_session, fa_rank as i32, total_pool_blocks,
                        )?;
                    }
                }

                crate::model::layers::attention::fa_apply_gate_and_out_qwen(
                    fa, weights, &mut buf, m_total, gpu, /*propagate_to_f32=*/ true,
                )?;
                bf16_act::maybe_roundtrip(&buf.attn_out, n);
            }
        }

        // Residual: hidden += attn_out
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Attn residual failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.hidden, n);

        // post_attention_norm + FFN over all rows
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
                m_total as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN norm failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.scratch2, n);
        bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, n);

        ffn_forward(layer, weights, &mut buf, m_total, gpu, il)?;
        // m_total == 1 takes the fused MoE bf16-out arm; the residual reads f32.
        if super::phase_state::take_moe_bf16_out_ran() {
            bf16_act::sync_from_bf16(&buf.moe_accum_bf16, &buf.moe_accum, n);
        }
        bf16_act::maybe_roundtrip(&buf.moe_accum, n);

        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN residual failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.hidden, n);
    }

    // Final norm over all rows, then per-member read-out.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            m_total as i32, hidden_size as i32, 1e-6_f32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Final norm failed")); }
    bf16_act::maybe_roundtrip(&buf.scratch, n);

    // Causal callers (MTP accumulators) read every row; non-causal needs only
    // each member's last row, copied per member below.
    let all_hidden = if causal {
        let mut v = vec![0.0f32; n];
        buf.scratch.copy_to_host(&mut v)?;
        v
    } else {
        Vec::new()
    };

    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let mut results = Vec::with_capacity(n_seq);
    for i in 0..n_seq {
        let (r_i, len_i) = (offs[i], lens[i]);
        let last_row = r_i + len_i - 1;
        let last_hidden_ptr = unsafe { buf.scratch.as_ptr().add(last_row * hidden_size) };
        // C-ROT: lm head input R5120 (copy-then-rotate; `buf.scratch` keeps the unrotated hidden).
        let last_hidden_ptr = match weights.hadamard.as_ref() {
            Some(h) => crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, last_hidden_ptr, 1, hidden_size, None, gpu)?,
            None => last_hidden_ptr,
        };
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                weights.output_dtype,
                weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
                last_hidden_ptr, buf.logits.as_mut_ptr(),
                1, weights.vocab_size as i32, hidden_size as i32, gpu,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("LM head failed (seq {i})")); }
        let mut logits_host = vec![0.0f32; weights.vocab_size];
        buf.logits.copy_to_host(&mut logits_host)?;

        let (last_hidden_out, all_hidden_states) = if causal {
            let member_hidden = all_hidden[r_i * hidden_size..(r_i + len_i) * hidden_size].to_vec();
            (member_hidden[(len_i - 1) * hidden_size..].to_vec(), Some(member_hidden))
        } else {
            let mut last = vec![0.0f32; hidden_size];
            let src = unsafe {
                buf.scratch.as_ptr().add(crate::model::batched_trim_policy::last_row_elem_offset(r_i, len_i, hidden_size))
            };
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    last.as_mut_ptr() as *mut u8, src as *const u8, (hidden_size * 4) as i64,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("last-row hidden D2H failed (seq {i})")); }
            (last, None)
        };
        seqs[i].session.pos = seqs[i].start_pos + len_i;
        results.push(ForwardResult {
            logits: logits_host,
            all_logits: None,
            hidden_state: Some(last_hidden_out),
            all_hidden_states,
            next_token: None,
            logprobs: None,
        });
    }

    crate::model::session_cache::spare_scratch_offer(
        crate::model::session_cache::SpareFlavor::Cold, buf, scratch_m, 0);
    Ok(results)
}
