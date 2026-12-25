// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Sharded qwen4moe prefill (WP4b, plan.md sections 1, 2.3 and 4): a copy of the single-card prefill call
//! (`forward/qwen4moe_prefill.rs` `prefill_qwen4moe_with` :942-1082 and `run_chunk` :724-907) that calls the
//! `pub` block functions of laiath-engine-base on this card's rank weights, with
//!   - C_mix: all-reduce of the mixer output `buf.attn_out` `[m, hidden]` between the mixer and the FFN mix
//!     (:876 -> :879),
//!   - C_moe: all-reduce of `s.block_out` `[m, hidden]` after `mc_moe_prefill` (:902; `block_out`, not `moe_accum`),
//!   - the last-row LM head: this card's vocab rows into `buf.logits[0..lm_rows]`, then one gather (rank 1 pushes,
//!     rank 0 stores at `buf.logits[lm_rows..]`), then the full-vocabulary logits are copied to the host on rank 0.
//! One call = `2 * n_layers` collectives per chunk of at most `DEFAULT_PREFILL_M` rows, plus one gather (80 x
//! ceil(T / 2048) + 1 at 40 layers); the ids restart per call (`StepComm::end_call` belongs to the backend).
//!
//! Not supported (refused with an error): the MTP verify hook / row snapshots and the
//! `m == 1` at `pos > 0` branch (:963-966; the decode step does that on the sharded path). Chunk-end GDN snapshot
//! capture is supported: with `snap_at = Some(p)` a chunk ends exactly at `p` and the GDN / conv / PLE state of that
//! position is copied into a [`GdnStash`], which the backend later writes into the pool slot the host chose.
//!
//! The sharded path keeps its own prefill scratch ([`PrefillScratch`]); the decode scratch of `RankState` and the
//! single-card `gc.chunked_scratch` are not touched.

use anyhow::{anyhow, bail, ensure, Result};
use laiath_cache::GdnSlotId;
use laiath_engine_base::model::arch::qwen4moe_ple::{ple_row_ids, PleParams, PLE_N_HEADS};
use laiath_engine_base::model::forward::qwen4moe::{check_rc, ple_history_sync};
use laiath_engine_base::model::forward::qwen4moe_dump::DumpWriter;
use laiath_engine_base::model::forward::qwen4moe_gdn::reclaim_conv_scratch;
use laiath_engine_base::model::forward::qwen4moe_prefill::{
    hc_a, hc_bcde, hc_group_bf16, ple_block, Qwen4MoePrefillScratch, DEFAULT_PREFILL_M, HC,
};
use laiath_engine_base::model::forward_result::ForwardResult;
use laiath_engine_base::model::gdn_state_pool::GdnStatePool;
use laiath_engine_base::model::scratch::ScratchBuffers;
use laiath_engine_base::model::session_cache::GpuSessionCache;
use laiath_engine_base::model::weights::LayerType;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix as k5;
use laiath_multicard_kernels::qwen4moe_mc as mck;

use crate::blocks::mc_attn::mc_fa_indexer_prefill;
use crate::blocks::mc_gdn::mc_gdn_prefill_rows;
use crate::blocks::mc_moe::{mc_moe_prefill, McMoeScratch};
use crate::comm::{Collective, StepComm};
use crate::memory::RankState;

/// The sharded prefill's scratch: the generic scratch buffers (chunk rows) and the qwen4moe prefill scratch with an
/// EP MoE scratch inside. Grown on demand to the largest chunk seen (at most `DEFAULT_PREFILL_M` rows).
#[derive(Default)]
pub struct PrefillScratch {
    buf: Option<ScratchBuffers>,
    pf: Option<Qwen4MoePrefillScratch>,
    /// EP MoE scratch of the rank (router width 256, the rank's expert range, per-card shared ffn; RT-30, KD3b).
    moe: Option<McMoeScratch>,
    m_cap: usize,
}

/// `prefill_dense_m_bucket` of the single card (`gemma4/mod.rs:135`, default settings: 256-row buckets above 64
/// rows, clamped to the chunk size; the helper is `pub(crate)`).
fn m_bucket(m: usize) -> usize {
    if m <= 64 {
        m
    } else {
        (m.div_ceil(256) * 256).min(DEFAULT_PREFILL_M.max(m))
    }
}

impl PrefillScratch {
    fn ensure(&mut self, gpu: &GpuDevice, st: &RankState, m_cap: usize) -> Result<()> {
        if self.buf.is_some() && self.m_cap >= m_cap {
            return Ok(());
        }
        // Release the old scratch before the larger one is allocated.
        self.buf = None;
        self.pf = None;
        self.moe = None;
        let w = &st.weights;
        let g4 = w.qwen4moe.as_ref().ok_or_else(|| anyhow!("multicard prefill: model has no qwen4moe globals"))?;
        let buf = ScratchBuffers::alloc_soa(gpu, m_bucket(m_cap), 1, w)?;
        let pf = Qwen4MoePrefillScratch::alloc(gpu, w, st.s.low_rank, &g4.ple_params, m_cap)?;
        // An EP rank routes over the router width and computes only its own experts (RT-30, KD3b `moe_ep_rows`).
        let ep = mck::MoeEp {
            n_router: st.init.n_router,
            expert_base: st.init.expert_base,
            n_local: w.n_experts,
            shared_ffn: w.config.moe().shared_intermediate,
        };
        let moe = McMoeScratch::alloc_ep(gpu, ep, w.n_experts_used, w.intermediate_size, w.hidden_size)?;
        self.moe = Some(moe);
        self.buf = Some(buf);
        self.pf = Some(pf);
        self.m_cap = m_cap;
        Ok(())
    }
}

/// GDN recurrent state, GDN conv state and PLE state (conv + history) of one position, copied out of the live slot
/// cache so a later `GdnSnapshot` command can write them into the pool slot the host assigned.
pub struct GdnStash {
    pub pos: usize,
    state: Vec<DeviceBuffer<f32>>,
    conv: Vec<DeviceBuffer<f32>>,
    ple: Option<DeviceBuffer<f32>>,
    pub ple_history: Vec<u32>,
}

fn d2d(dst: *mut f32, src: *const f32, elems: usize, what: &str) -> Result<()> {
    // SAFETY: both pointers address >= `elems` f32 of device memory of the bound card (callers size them).
    let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst as *mut u8, src as *const u8, (elems * 4) as i64) };
    ensure!(rc == 0, "multicard gdn state copy ({what}) failed rc={rc}");
    Ok(())
}

/// Copies the live GDN / conv / PLE-conv state of `gc` into fresh device buffers.
pub fn capture_stash(gc: &mut GpuSessionCache, gpu: &GpuDevice, pos: usize) -> Result<GdnStash> {
    gc.flush_gdn_f32_shadow();
    let mut state = Vec::with_capacity(gc.gdn_states.len());
    let mut conv = Vec::with_capacity(gc.gdn_conv_states.len());
    for (src, dst) in [(&gc.gdn_states, &mut state), (&gc.gdn_conv_states, &mut conv)] {
        for b in src.iter() {
            let c = gpu.alloc::<f32>(b.len())?;
            d2d(c.as_mut_ptr(), b.as_ptr(), b.len(), "stash")?;
            dst.push(c);
        }
    }
    let ple = match gc.ple_conv_state.as_ref() {
        Some(p) => {
            let c = gpu.alloc::<f32>(p.len())?;
            d2d(c.as_mut_ptr(), p.as_ptr(), p.len(), "stash ple")?;
            Some(c)
        }
        None => None,
    };
    Ok(GdnStash { pos, state, conv, ple, ple_history: gc.ple_history.clone() })
}

/// Writes a stash into pool slot `slot` (device copies, queue drained on return).
pub fn stash_to_pool(stash: &GdnStash, pool: &GdnStatePool, slot: GdnSlotId) -> Result<()> {
    ensure!(stash.state.len() == pool.num_gdn_layers(), "stash holds {} GDN layers, pool {}", stash.state.len(), pool.num_gdn_layers());
    for il in 0..stash.state.len() {
        d2d(pool.gdn_state_ptr(il, slot), stash.state[il].as_ptr(), pool.state_elems_per_layer(), "stash->pool state")?;
        d2d(pool.gdn_conv_state_ptr(il, slot), stash.conv[il].as_ptr(), pool.conv_elems_per_layer(), "stash->pool conv")?;
    }
    if pool.ple_elems() > 0 {
        let p = stash.ple.as_ref().ok_or_else(|| anyhow!("pool has a PLE slab but the stash has no PLE state"))?;
        d2d(pool.ple_state_ptr(slot), p.as_ptr(), pool.ple_elems(), "stash->pool ple")?;
    }
    sync("stash->pool")
}

/// Writes the live state of `gc` into pool slot `slot`.
pub fn live_to_pool(gc: &mut GpuSessionCache, pool: &GdnStatePool, slot: GdnSlotId) -> Result<()> {
    gc.flush_gdn_f32_shadow();
    ensure!(gc.gdn_states.len() == pool.num_gdn_layers(), "slot holds {} GDN layers, pool {}", gc.gdn_states.len(), pool.num_gdn_layers());
    for il in 0..gc.gdn_states.len() {
        d2d(pool.gdn_state_ptr(il, slot), gc.gdn_states[il].as_ptr(), pool.state_elems_per_layer(), "live->pool state")?;
        d2d(pool.gdn_conv_state_ptr(il, slot), gc.gdn_conv_states[il].as_ptr(), pool.conv_elems_per_layer(), "live->pool conv")?;
    }
    if pool.ple_elems() > 0 {
        let p = gc.ple_conv_state.as_ref().ok_or_else(|| anyhow!("pool has a PLE slab but the slot has no PLE state"))?;
        d2d(pool.ple_state_ptr(slot), p.as_ptr(), pool.ple_elems(), "live->pool ple")?;
    }
    sync("live->pool")
}

/// Restores the live state of `gc` from pool slot `slot` (and re-syncs the bf16 shadows as `restore_gdn` does).
pub fn pool_to_live(gc: &mut GpuSessionCache, pool: &GdnStatePool, slot: GdnSlotId) -> Result<()> {
    ensure!(gc.gdn_states.len() == pool.num_gdn_layers(), "slot holds {} GDN layers, pool {}", gc.gdn_states.len(), pool.num_gdn_layers());
    for il in 0..gc.gdn_states.len() {
        d2d(gc.gdn_states[il].as_mut_ptr(), pool.gdn_state_ptr(il, slot), pool.state_elems_per_layer(), "pool->live state")?;
        d2d(gc.gdn_conv_states[il].as_mut_ptr(), pool.gdn_conv_state_ptr(il, slot), pool.conv_elems_per_layer(), "pool->live conv")?;
    }
    if pool.ple_elems() > 0 {
        let p = gc.ple_conv_state.as_ref().ok_or_else(|| anyhow!("pool has a PLE slab but the slot has no PLE state"))?;
        d2d(p.as_mut_ptr(), pool.ple_state_ptr(slot), pool.ple_elems(), "pool->live ple")?;
    }
    sync("pool->live")?;
    if !gc.gdn_states_bf16.is_empty() {
        for (f, b) in gc.gdn_states.iter().zip(&gc.gdn_states_bf16).chain(gc.gdn_conv_states.iter().zip(&gc.gdn_conv_states_bf16)) {
            // SAFETY: `f` / `b` are same-length device buffers of this card.
            unsafe { laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(f.as_ptr(), b.as_mut_ptr(), f.len() as i32) };
        }
        sync("pool->live bf16")?;
    }
    Ok(())
}

fn sync(what: &str) -> Result<()> {
    // SAFETY: FFI sync of the bound card's queue.
    let rc = unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    ensure!(rc == 0, "multicard {what}: sync failed rc={rc}");
    Ok(())
}

/// Keep the last `keep` tokens (`Session::ple_history_push` rule; the single-card helper is `pub(crate)`).
fn push_keep(hist: &mut Vec<u32>, tok: u32, keep: usize) {
    hist.push(tok);
    if hist.len() > keep {
        let drop = hist.len() - keep;
        hist.drain(..drop);
    }
}

/// PLE row ids of a chunk, token by token in decode order (single-card `ple_chunk_row_ids`, private there).
fn ple_chunk_row_ids(sess_hist: &mut Vec<u32>, gc_hist: &mut Vec<u32>, tokens: &[u32], params: &PleParams) -> Vec<[i32; PLE_N_HEADS]> {
    let keep = params.ngram_size - 1;
    let mut out = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let mut h = sess_hist.clone();
        h.push(tok);
        out.push(ple_row_ids(&h, params));
        push_keep(sess_hist, tok, keep);
        push_keep(gc_hist, tok, keep);
    }
    out
}

/// Result of one sharded prefill call on one rank.
pub struct PrefillOut {
    /// Rank 0: `logits` = the last row's full-vocabulary logits. Rank 1: empty result.
    pub result: ForwardResult,
    /// Session position after the call.
    pub pos: usize,
    /// GDN state at `snap_at`, when the command asked for it and the call crossed it.
    pub stash: Option<GdnStash>,
}

/// Prefill `ids` at `[pos0, pos0 + ids.len())` for slot `slot` on this rank. Both ranks must call it with the same
/// arguments and the same collective order. `snap_at`: capture the GDN state at that absolute position (a chunk ends
/// exactly there); a value outside `(pos0, pos0 + ids.len()]` captures nothing.
pub fn prefill_step_sharded(
    st: &mut RankState, ps: &mut PrefillScratch, gpu: &GpuDevice, comm: &dyn Collective, sc: &mut StepComm, slot: usize, ids: &[u32],
    pos0: usize, snap_at: Option<usize>,
) -> Result<PrefillOut> {
    let rank = st.init.rank;
    let total = ids.len();
    ensure!(total > 0, "multicard prefill: ids must not be empty");
    // The m == 1 at pos > 0 branch is the decode step (and the MTP verify hook is not part of the sharded path).
    ensure!(!(total == 1 && pos0 > 0), "multicard prefill: a one-row prompt at pos {pos0} is a decode step (use decode)");
    ensure!(pos0 + total <= st.init.max_ctx, "multicard prefill: context overflow: {pos0} + {total} > {}", st.init.max_ctx);
    let m_cap = total.min(DEFAULT_PREFILL_M);
    ps.ensure(gpu, st, m_cap)?;

    let check_dump = st.init.check_replicated;
    let call0 = st.calls;
    let RankState { init, weights, mem, s: dec_s, calls, .. } = st;
    let weights = &*weights;
    let g4 = weights.qwen4moe.as_ref().ok_or_else(|| anyhow!("multicard prefill: model has no qwen4moe globals"))?;
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let lm_rows = init.lm_rows;
    let ple_layer = g4.ple_params.layer;
    ensure!(lm_rows * 2 == vocab, "multicard prefill: lm head rows {lm_rows} x 2 != vocab {vocab}");
    let _ = (dec_s, call0);

    mem.open_slot(slot, weights, gpu)?;
    mem.ensure_blocks(slot, pos0 + total - 1)?;
    let kv = mem.kv;
    let slot_st = mem.slot_mut(slot).ok_or_else(|| anyhow!("multicard prefill: slot {slot} vanished"))?;
    let (session, gc) = (&mut slot_st.session, &mut slot_st.gc);
    // this worker's Session is advanced by the call and must equal the command position.
    ensure!(session.pos == pos0, "multicard prefill rank {rank}: session.pos {} != command pos {pos0}", session.pos);
    ensure!(pos0 + total <= session.max_context, "context overflow: {pos0} + {total} > {}", session.max_context);

    // Restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);

    let PrefillScratch { buf, pf, moe, .. } = ps;
    let buf = buf.as_mut().expect("prefill scratch ensured");
    let s = pf.as_mut().expect("prefill scratch ensured");
    let moe = moe.as_mut().expect("prefill scratch ensured");
    let dump = DumpWriter::global().filter(|_| rank == 0 || check_dump);
    let snap_pos = snap_at.filter(|p| *p > pos0 && *p <= pos0 + total);
    let mut stash: Option<GdnStash> = None;
    let mut logits: Vec<f32> = Vec::new();

    let mut done = 0usize;
    while done < total {
        let mut m = (total - done).min(m_cap);
        // A chunk ends exactly at the snapshot position.
        if let Some(p) = snap_pos {
            if pos0 + done < p {
                m = m.min(p - (pos0 + done));
            }
        }
        let p0 = pos0 + done;
        let chunk = &ids[done..done + m];
        let is_last = done + m == total;
        let dump_call = *calls;
        *calls += 1;

        // ---- embedding (host dequant) -> block_out; layer 0 INIT broadcasts it to every stream ----
        {
            use laiath_engine_base::model::weights::tensor_dtype;
            let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
            let emb = laiath_engine_base::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, chunk, hidden)?;
            s.block_out.copy_from_host(&emb)?;
        }
        // C-PF: PLE row ids of the whole chunk are formed here and gathered in the background while the GPU runs layer 0.
        let ple_ids = ple_chunk_row_ids(&mut session.ple_history, &mut gc.ple_history, chunk, &g4.ple_params);
        if let Some(pfetch) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
            pfetch.issue(ple_ids.clone());
        }
        {
            let flat: Vec<i32> = (p0 as i32..(p0 + m) as i32).collect();
            buf.positions.copy_from_host(&[flat.clone(), flat.clone(), flat].concat())?;
        }

        // `p` is the same at layer start and end: the mixer mix writes `inj[1]`, the FFN mix reads it.
        let p = 0usize;
        let p1 = 1 - p;
        let mut block_prev: *const f32 = s.block_out.as_ptr();
        for il in 0..weights.n_layers {
            let layer = &weights.layers[il];
            let Some(q4) = layer.qwen4moe.as_ref() else {
                bail!("multicard prefill layer {il}: no qwen4moe layer weights");
            };
            let np = std::ptr::null();

            // ---- mixer mix (A-E); the PLE layer combines, runs PLE over all m rows (replicated), then norms ----
            let (w_inj_attn, w_down_attn, w_up_attn) = unsafe { hc_group_bf16(s, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up)? };
            unsafe {
                if il == 0 {
                    hc_a(s, k5::HC_MODE_INIT, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, 0, m)?;
                } else if il == ple_layer {
                    hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps, 0, m)?;
                    if let Some(d) = dump {
                        d.write(dump_call, rank, il - 1, "res", p0, m, s.res.as_ptr(), m * HC * hidden)?;
                    }
                    ple_block(weights, g4, q4, &ple_ids, gc, s, eps, None, None)?;
                    hc_a(s, k5::HC_MODE_NORM_ONLY, np, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, 0, m)?;
                } else {
                    hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, 0, m)?;
                    if let Some(d) = dump {
                        d.write(dump_call, rank, il - 1, "res", p0, m, s.res.as_ptr(), m * HC * hidden)?;
                    }
                }
                hc_bcde(s, w_down_attn, w_up_attn, buf.scratch.as_mut_ptr(), 0, m)?;
            }

            // ---- mixer: this card's partial of the GDN / FA output ----
            if layer.layer_type == LayerType::Gdn {
                let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow!("multicard prefill layer {il}: GDN layer without GdnWeights"))?;
                let gdn_idx = gc.sub_idx(il);
                gc.flush_gdn_f32_shadow();
                gdn_swap(buf, gc, gdn_idx);
                let r = mc_gdn_prefill_rows(gdn, weights, buf, m, gpu, il);
                gdn_swap(buf, gc, gdn_idx);
                r?;
            } else {
                // `fa_forward_kv_only` takes the bf16 route when the shadows exist and `fa_indexer_prefill` reads the f32
                // buffers only: hide both shadows for the call (as the single-card chunk does).
                let sb = buf.scratch_bf16.take();
                let ob = buf.attn_out_bf16.take();
                let r = mc_fa_indexer_prefill(weights, il, p0, m, session.max_context, &kv, buf, gpu, gc);
                buf.scratch_bf16 = sb;
                buf.attn_out_bf16 = ob;
                r?;
            }

            // ---- C_mix: partial [m, hidden] -> sum, identical on both ranks ----
            comm.all_reduce2(sc, buf.attn_out.as_mut_ptr(), m * hidden)?;
            let mixer_out: *const f32 = buf.attn_out.as_ptr();
            if let Some(d) = dump {
                d.write(dump_call, rank, il, "mixer", p0, m, mixer_out, m * hidden)?;
            }

            // ---- FFN mix (A-E): the collapsed rows go straight to `scratch2`, the MoE input ----
            let moe_in = buf.scratch2.as_mut_ptr();
            unsafe {
                let (w_inj_ffn, w_down_ffn, w_up_ffn) = hc_group_bf16(s, Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up)?;
                hc_a(s, k5::HC_MODE_COMBINE, mixer_out, p1, layer.post_attention_norm.as_ptr(), w_inj_ffn, true, true, eps, 0, m)?;
                hc_bcde(s, w_down_ffn, w_up_ffn, moe_in, 0, m)?;
            }
            // ---- MoE: this card's routed experts + shared-expert half into `block_out` ----
            mc_moe_prefill(weights, il, moe_in as *const f32, s.block_out.as_mut_ptr(), m, moe, gpu)?;
            // ---- C_moe: partial [m, hidden] -> sum ----
            comm.all_reduce2(sc, s.block_out.as_mut_ptr(), m * hidden)?;
            block_prev = s.block_out.as_ptr();
            if let Some(d) = dump {
                d.write(dump_call, rank, il, "moe", p0, m, block_prev, m * hidden)?;
            }
        }

        // With the dump on, one batched COMBINE brings every chunk row's stream to post-last-layer (the head COMBINE).
        let batched_head = dump.is_some();
        if batched_head {
            unsafe {
                hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(), std::ptr::null(), true, false, eps, 0, m)?;
            }
            if let Some(d) = dump {
                d.write(dump_call, rank, weights.n_layers - 1, "res", p0, m, s.res.as_ptr(), m * HC * hidden)?;
            }
        }

        if is_last {
            // ---- head on the last row only (replicated), LM head rows of this card, gather ----
            let r = m - 1;
            unsafe {
                if !batched_head {
                    hc_a(
                        s, k5::HC_MODE_COMBINE, block_prev.add(r * hidden), p, weights.output_norm.as_ptr(), std::ptr::null(), true,
                        false, eps, r, 1,
                    )?;
                }
                let (_, w_down_head, w_up_head) = hc_group_bf16(s, None, &g4.output_hc_down, &g4.output_hc_up)?;
                hc_bcde(s, w_down_head, w_up_head, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
            }
            let last_row = unsafe { s.mixed.as_ptr().add(r * hidden) };
            let rc = unsafe {
                laiath_engine_base::model::utils::quant_matvec_batched_soa_kq(
                    weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa, last_row,
                    buf.logits.as_mut_ptr(), 1, lm_rows as i32, hidden as i32, gpu,
                )
            };
            check_rc("LM head", rc)?;
            let half_bytes = lm_rows * std::mem::size_of::<f32>();
            if rank == 0 {
                let hi = unsafe { buf.logits.as_mut_ptr().add(lm_rows) };
                comm.gather_rows(sc, std::ptr::null(), hi, half_bytes)?;
                logits = vec![0.0f32; vocab];
                buf.logits.copy_to_host(&mut logits)?;
            } else {
                comm.gather_rows(sc, buf.logits.as_ptr(), std::ptr::null_mut(), half_bytes)?;
                check_rc("sync", unsafe { laiath_kernels::gpu::laiath_gpu_sync() })?;
            }
        }

        session.pos += m;
        done += m;
        if snap_pos == Some(pos0 + done) {
            stash = Some(capture_stash(gc, gpu, pos0 + done)?);
        }
    }

    // The prefill scratch outlives this slot's cache: give its conv ping-pong buffer back (SlotFree drops the cache).
    reclaim_conv_scratch(buf, &mut gc.gdn_conv_states)?;

    Ok(PrefillOut {
        result: ForwardResult { logits, all_logits: None, hidden_state: None, all_hidden_states: None, next_token: None, logprobs: None },
        pos: session.pos,
        stash,
    })
}

/// Swap the GDN state of layer `gdn_idx` between the cache and the scratch (an involution; single-card `gdn_swap`).
fn gdn_swap(buf: &mut ScratchBuffers, gc: &mut GpuSessionCache, gdn_idx: usize) {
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
}
