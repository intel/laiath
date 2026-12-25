// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sharded qwen4moe decode (WP4a, plan.md sections 1 and 4): a copy of the single-card decode layer loop
//! (`forward/qwen4moe.rs` `decode_step_qwen4moe`, :357-501) that calls the `pub` block functions of
//! laiath-engine-base on this card's rank weights, with
//!   - C_mix: all-reduce of the mixer output `buf.attn_out` between the mixer and the FFN `hc_mix` (:431 -> :437),
//!   - C_moe: all-reduce of `buf.moe_accum` after `mc_moe_decode` (:446),
//!   - the LM-head gather: rank 1 pushes its logits half, rank 0 stores it at `buf.logits[lm_rows..]` and runs the
//!     unchanged argmax over the full vocabulary (:494-501).
//! The `HC_MIX_DECODE_SHAPE` check (:297) is unchanged: hyper-connection is replicated. The lean decode path
//! (:321-352, :536-549) is not used (plain blocking copies), so there is no stage drain guard.
//!
//! Only the default decode behaviour exists (greedy argmax on rank 0, no logits / logprobs / hidden copies, no MTP
//! hook): the function takes no `DecodeOpts`, so no other option can be requested.
//!
//! Event drain and event reset of the call (plan 2.3f) belong to the backend that wraps this function (it owns
//! the `DeviceCtx` and the call boundary): this loop returns with the compute queue drained on both ranks.

use anyhow::{anyhow, bail, Result};
use laiath_engine_base::model::arch::qwen4moe_ple::{ple_row_ids, PleParams, PLE_N_HEADS};
use laiath_engine_base::model::bf16_act;
use laiath_engine_base::model::forward::qwen4moe::{
    check_rc, hc_combine_only, hc_mix, ple_block, ple_history_sync, HC,
};
use laiath_engine_base::model::forward::qwen4moe_dump::DumpWriter;
use laiath_engine_base::model::forward::qwen4moe_gdn::reclaim_conv_scratch;
use laiath_engine_base::model::forward_result::ForwardResult;
use laiath_engine_base::model::weights::LayerType;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::hc_mix as k5;
use laiath_kernels::qwen4moe as q4m_k;

use crate::blocks::mc_attn::mc_fa_indexer_decode;
use crate::blocks::mc_gdn::mc_gdn_decode_fused;
use crate::blocks::mc_moe::mc_moe_decode;
use crate::comm::{Collective, StepComm};
use crate::memory::{fnv64, IdxRow, McChecks, MoeRow, RankState};

/// Indexer group size in tokens (`KPOOL`): the selection holds `4 * min(n_vis, top_g) + (pos + 1) % 4` cells.
const GROUP: usize = 4;
/// Float offset of the selected-cell list (`sel` i32 [4096]) in the indexer decode scratch: byte 8192
/// (esimd_qwen4moe_idx_attn_decode.cpp `O_SEL`).
const IDX_SEL_F32_OFFSET: usize = 8192 / 4;

/// Result of one sharded decode step on one rank.
pub struct DecodeOut {
    /// Rank 0: `next_token` set (greedy argmax over the full vocabulary). Rank 1: empty result.
    pub result: ForwardResult,
    /// Session position after the step (the control thread asserts equality with the command position + 1).
    pub pos: usize,
    /// Present only with `check_replicated` (DA-4, EP imbalance record).
    pub checks: Option<McChecks>,
}

/// Host copy of `n` elements at device pointer `src` (drains the queue first).
fn d2h<T: Copy + Default>(src: *const T, n: usize, what: &str) -> Result<Vec<T>> {
    let mut host = vec![T::default(); n];
    // SAFETY: `src` points at >= n elements of device memory of the bound card (callers pass scratch they sized).
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_sync();
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(host.as_mut_ptr() as *mut u8, src as *const u8, (n * std::mem::size_of::<T>()) as i64)
    };
    if rc != 0 {
        bail!("multicard decode: {what} d2h failed rc={rc}");
    }
    Ok(host)
}

/// Row ids of the step that decodes `tok` after `hist` (same formation as `ple_block`; the single-card helper is private).
fn ple_ids_for(hist: &[u32], tok: u32, params: &PleParams) -> [i32; PLE_N_HEADS] {
    let mut h: Vec<u32> = hist.to_vec();
    h.push(tok);
    ple_row_ids(&h, params)
}

/// RT-37 owner check: every pointer a block function receives belongs to this rank's card. Under
/// `feature = "diagnostics"` only; once per layer on the first call.
#[cfg(feature = "diagnostics")]
fn assert_owner(l0: i32, ptrs: &[(&str, *const u8)], il: usize) -> Result<()> {
    for (what, p) in ptrs {
        let got = laiath_multicard_kernels::mc_peer::ptr_device(*p as *const core::ffi::c_void).map_err(|rc| anyhow!("ptr_device({what}) rc={rc}"))?;
        if got != l0 {
            bail!("multicard owner check: layer {il} {what} lives on L0 device {got}, rank card is {l0}");
        }
    }
    Ok(())
}

/// One decode step of `token` at `pos` for slot `slot` on this rank. Both ranks must call it with the same
/// `(slot, token, pos)` and the same collective order (`comm` / `sc` are this rank's link and per-call ids).
/// The slot is created on first use; a decode needs a prefilled slot (`pos > 0`, `session.pos == pos`).
pub fn decode_step_sharded(
    st: &mut RankState, gpu: &GpuDevice, comm: &dyn Collective, sc: &mut StepComm, slot: usize, token: u32, pos: usize,
    want_logits: bool,
) -> Result<DecodeOut> {
    let rank = st.init.rank;
    let check = st.init.check_replicated;
    let RankState { init, weights, mem, buf, s, moe, calls } = st;
    let weights = &*weights;
    anyhow::ensure!(pos > 0, "multicard decode requires a prefilled slot (pos > 0)");
    anyhow::ensure!(pos < init.max_ctx, "multicard decode: context overflow: {} > {}", pos + 1, init.max_ctx);
    let g4 = weights.qwen4moe.as_ref().ok_or_else(|| anyhow!("multicard decode: model has no qwen4moe globals"))?;
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let lm_rows = init.lm_rows;
    let low_rank = s.low_rank;
    let ple_layer = g4.ple_params.layer;
    if (HC, hidden, low_rank) != q4m_k::HC_MIX_DECODE_SHAPE {
        bail!("multicard decode hc mix: (hc, hidden, low_rank) = ({HC}, {hidden}, {low_rank}) is not the supported {:?}", q4m_k::HC_MIX_DECODE_SHAPE);
    }
    if lm_rows * 2 != vocab {
        bail!("multicard decode: lm head rows {lm_rows} x 2 != vocab {vocab}");
    }

    mem.open_slot(slot, weights, gpu)?;
    mem.ensure_blocks(slot, pos)?;
    let kv = mem.kv;
    let first_call = *calls == 0;
    let dump_call = *calls;
    *calls += 1;
    let slot_st = mem.slot_mut(slot).ok_or_else(|| anyhow!("multicard decode: slot {slot} vanished"))?;
    let (session, gc) = (&mut slot_st.session, &mut slot_st.gc);
    // the worker's Session is advanced by this forward and must equal the command position.
    anyhow::ensure!(session.pos == pos, "multicard decode rank {rank}: session.pos {} != command pos {pos}", session.pos);
    anyhow::ensure!(pos + 1 <= session.max_context, "context overflow: {} > {}", pos + 1, session.max_context);

    // Restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);
    // C-PF: issue the PLE row gather now (same ids ple_block forms), so it overlaps layer 0.
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
        pf.ensure_issued(vec![ple_ids_for(session.ple_history(), token, &g4.ple_params)]);
    }

    // Embedding (host dequant, replicated table) -> block_out; layer 0 INIT broadcasts it to every stream.
    let emb = {
        use laiath_engine_base::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        laiath_engine_base::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, &[token], hidden)?
    };
    buf.positions.copy_from_host(&[pos as i32; 3])?;
    s.block_out.copy_from_host(&emb)?;

    let mut p = 0usize; // inj[p] holds the inject logits of the previous mix
    let mut block_prev: *const f32 = s.block_out.as_ptr();
    // LAIATH_DUMP_HIDDEN (C-DUMP): rank 0 always, rank 1 only with check_replicated.
    let dump = DumpWriter::global().filter(|_| rank == 0 || check);
    let mut checks = McChecks { expert_counts: vec![0; weights.n_experts], ..Default::default() };

    for il in 0..weights.n_layers {
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4moe.as_ref() else {
            bail!("multicard decode layer {il}: no qwen4moe layer weights");
        };
        #[cfg(feature = "diagnostics")]
        if first_call {
            let mut ptrs: Vec<(&str, *const u8)> = vec![
                ("attn_norm", layer.attn_norm.as_ptr() as *const u8),
                ("post_attention_norm", layer.post_attention_norm.as_ptr() as *const u8),
                ("scratch", buf.scratch.as_ptr() as *const u8),
                ("attn_out", buf.attn_out.as_ptr() as *const u8),
                ("moe_accum", buf.moe_accum.as_ptr() as *const u8),
                ("res", s.res.as_ptr() as *const u8),
                ("topk_idx", moe.topk_idx.as_ptr() as *const u8),
                ("gate_inp", layer.moe.gate_inp.as_ptr() as *const u8),
                ("gate_exps", layer.moe.gate_exps.as_ptr() as *const u8),
            ];
            if layer.layer_type != LayerType::Gdn {
                if let Some(b) = gc.fa_backing.as_ref() {
                    ptrs.push(("kv_k", b.k_ptr(gc.sub_idx(il)) as *const u8));
                }
            }
            assert_owner(init.l0_index, &ptrs, il)?;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = first_call;

        // ---- mixer mix (A-E) ----
        let attn_out = buf.scratch.as_mut_ptr();
        let gamma = layer.attn_norm.as_ptr();
        unsafe {
            if il == 0 {
                hc_mix(s, k5::HC_MODE_INIT, block_prev, p, gamma, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up, attn_out, eps, il, "mixer")?;
            } else if il == ple_layer {
                // COMBINE (gamma null), PLE on the residual (replicated on both ranks), then NORM_ONLY + inject.
                hc_combine_only(s, block_prev, p, eps)?;
                if let Some(d) = dump {
                    d.write(dump_call, rank, il - 1, "res", pos, 1, s.res.as_ptr(), 4 * hidden)?;
                }
                ple_block(weights, g4, q4, token, session, gc, s, eps)?;
                hc_mix(
                    s, k5::HC_MODE_NORM_ONLY, std::ptr::null(), p, gamma, Some(&q4.hc_attn_inject), &q4.hc_attn_down,
                    &q4.hc_attn_up, attn_out, eps, il, "mixer",
                )?;
            } else {
                hc_mix(s, k5::HC_MODE_COMBINE, block_prev, p, gamma, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up, attn_out, eps, il, "mixer")?;
                if let Some(d) = dump {
                    d.write(dump_call, rank, il - 1, "res", pos, 1, s.res.as_ptr(), 4 * hidden)?;
                }
            }
            p = 1 - p;
        }

        // ---- mixer: this card's partial of the GDN / FA output ----
        if layer.layer_type == LayerType::Gdn {
            let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow!("multicard decode layer {il}: GDN layer without GdnWeights"))?;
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
            // The per-card shapes only run through the fused kernels (KD3); the generic `gdn_forward` fallback
            // cannot take them, so "not eligible" is an error here.
            let r = match mc_gdn_decode_fused(gdn, weights, buf, gpu, il) {
                Ok(true) => Ok(()),
                Ok(false) => Err(anyhow!("multicard decode layer {il}: fused GDN decode not eligible for the rank shape")),
                Err(e) => Err(e),
            };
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
            bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
            mc_fa_indexer_decode(weights, il, pos, session.max_context, &kv, buf, gpu, gc)?;
            if check {
                // Selected cells of this layer's indexer, identical on both ranks by construction (DA-4).
                let n_vis = (pos + 1) / GROUP;
                let top_g = kv.top_k / GROUP;
                let n_sel = GROUP * n_vis.min(top_g) + ((pos + 1) % GROUP);
                let a = buf.qwen4moe_attn.as_ref().ok_or_else(|| anyhow!("multicard decode layer {il}: no indexer scratch"))?;
                let sel = d2h::<i32>(unsafe { (a.ia_scratch.as_ptr() as *const i32).add(IDX_SEL_F32_OFFSET) }, n_sel, "indexer selection")?;
                let bytes: Vec<u8> = sel.iter().flat_map(|v| v.to_le_bytes()).collect();
                checks.idx.push(IdxRow { layer: il as u32, sparse: n_vis > top_g, hash: fnv64(&bytes) });
            }
        }

        // ---- C_mix: partial [1, hidden] -> sum, identical on both ranks (DA-1) ----
        comm.all_reduce2(sc, buf.attn_out.as_mut_ptr(), hidden)?;
        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden);
        let mixer_out: *const f32 = buf.attn_out.as_ptr();
        if let Some(d) = dump {
            d.write(dump_call, rank, il, "mixer", pos, 1, mixer_out, hidden)?;
        }

        // ---- FFN mix (A-E) + MoE (this card's experts + shared-expert partial) ----
        let moe_in = buf.scratch2.as_mut_ptr();
        unsafe {
            hc_mix(
                s, k5::HC_MODE_COMBINE, mixer_out, p, layer.post_attention_norm.as_ptr(),
                Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up, moe_in, eps, il, "ffn",
            )?;
            p = 1 - p;
        }
        let moe_out = buf.moe_accum.as_mut_ptr();
        mc_moe_decode(weights, il, moe_in as *const f32, moe_out, 1, moe, gpu)?;
        if check {
            let k = weights.n_experts_used;
            let ids = d2h::<i32>(moe.topk_idx.as_ptr(), k, "top-k ids")?;
            let wgt = d2h::<f32>(moe.topk_wgt.as_ptr(), k, "top-k weights")?;
            let mut bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            bytes.extend(wgt.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            checks.moe.push(MoeRow { layer: il as u32, hash: fnv64(&bytes) });
            let base = init.expert_base as i32;
            for id in ids {
                if id >= base && ((id - base) as usize) < checks.expert_counts.len() {
                    checks.expert_counts[(id - base) as usize] += 1;
                }
            }
        }
        // ---- C_moe: (local routed experts + shared partial) -> sum ----
        comm.all_reduce2(sc, buf.moe_accum.as_mut_ptr(), hidden)?;
        block_prev = buf.moe_accum.as_ptr();
        if let Some(d) = dump {
            d.write(dump_call, rank, il, "moe", pos, 1, block_prev, hidden)?;
        }
    }

    // ---- head: COMBINE with output_hc_norm, output_hc down/up, collapse (replicated) ----
    unsafe {
        hc_mix(
            s, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(), None,
            &g4.output_hc_down, &g4.output_hc_up, s.mixed.as_mut_ptr(), eps, weights.n_layers, "head",
        )?;
    }
    if let Some(d) = dump {
        d.write(dump_call, rank, weights.n_layers - 1, "res", pos, 1, s.res.as_ptr(), 4 * hidden)?;
    }

    // ---- LM head: this card's vocab rows into logits[0..lm_rows], then the gather ----
    let rc = unsafe {
        laiath_engine_base::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
            s.mixed.as_ptr(), buf.logits.as_mut_ptr(), 1, lm_rows as i32, hidden as i32, gpu,
        )
    };
    check_rc("LM head", rc)?;
    let half_bytes = lm_rows * std::mem::size_of::<f32>();
    let mut next_token = None;
    let mut logits: Vec<f32> = Vec::new();
    if rank == 0 {
        let hi = unsafe { buf.logits.as_mut_ptr().add(lm_rows) };
        comm.gather_rows(sc, std::ptr::null(), hi, half_bytes)?;
        let rc = unsafe { elementwise::laiath_argmax_f32(buf.logits.as_ptr(), vocab as i32, 0, 0, buf.argmax_out.as_mut_ptr()) };
        check_rc("argmax", rc)?;
        let mut a = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut a)?;
        next_token = Some(a[0] as u32);
        // Opt-in host copy of the gathered full-vocabulary row (no collective; the gather already completed above).
        if want_logits {
            logits = vec![0.0f32; vocab];
            buf.logits.copy_to_host(&mut logits)?;
        }
    } else {
        comm.gather_rows(sc, buf.logits.as_ptr(), std::ptr::null_mut(), half_bytes)?;
        check_rc("sync", unsafe { laiath_kernels::gpu::laiath_gpu_sync() })?;
    }

    // C-PF: issue the next step's ids now. `ple_block` already pushed `token`, so the history here is the next
    // entry's history. Rank 1 has no next token yet; it re-issues on its next step's `ensure_issued`.
    if let (Some(pf), Some(nt)) = (g4.ple_prefetch.as_ref().filter(|p| p.is_async()), next_token) {
        pf.issue_drain(vec![ple_ids_for(session.ple_history(), nt, &g4.ple_params)]);
    }

    // The rank scratch outlives this slot's cache: give its conv ping-pong buffer back (SlotFree drops the cache).
    reclaim_conv_scratch(buf, &mut gc.gdn_conv_states)?;
    session.pos += 1;
    let out_pos = session.pos;
    Ok(DecodeOut {
        result: ForwardResult {
            logits,
            all_logits: None,
            hidden_state: None,
            all_hidden_states: None,
            next_token,
            logprobs: None,
        },
        pos: out_pos,
        checks: check.then_some(checks),
    })
}
