// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! C-ROTF: rotated N x M forward for a Hadamard-rotated Qwen3.5 dense model (Bonsai 27B, type 143).
//!
//! One batched forward over `rows = sum M_s` session-major rows (row = cumsum[s] + j), serving
//! N-session batched decode (AR, every M_s = 1) and the MTP verify (ragged M_s). Every row is
//! bit-equal to the solo / N=1 route (`fast_batched_verify_qwen` rotated branch): this file mirrors
//! its op and bf16-shadow sync sequence over the concatenated rows, inside `RowInvariantMultiM` +
//! `DecodeOrderM`, with one launch per op over all rows (C-LAUNCH; K1m splits only above 64 rows).
//!
//! KB3: the FA SDP is the existing fused verify SDP (`verify_order_sdp_ragged_plan` + `sdp_nsess_launch_dev`);
//! its Err for a width-2..4 verify past the Tier-0 ceiling is propagated, never replaced by a
//! per-session loop. [`rot_verify_ctx_check`] is the pure pre-check of the same ceiling.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use anyhow::{anyhow, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;

use crate::model::bf16_act;
use crate::model::config::{ModelArch, ModelConfig};
use crate::model::gdn_pertok_pool::GdnPertokPool;
use crate::model::layers::gdn::{gdn_forward_batched_n_m_rot, RotGdnBatch, RotGdnReplay};
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::{embed_lookup_rot, DecodeOrderM, RowInvariantMultiM};
use crate::model::weights::{LayerType, ModelWeights};

use super::layer_dispatch::{fa_apply_gate_and_out, fa_forward_kv_only_batched};

// ---------------------------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------------------------

/// K1m (the PTQ1_0 multi-row GEMV) serves at most this many rows per launch.
const ROT_K1M_MAX_ROWS: usize = 64;

/// Row chunks `(row0, n)` of a K1m-bound op over `rows` rows: ceil(rows / 64) chunks of <= 64.
pub fn rot_rows_chunks(rows: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(rows.div_ceil(ROT_K1M_MAX_ROWS));
    let mut row0 = 0;
    while row0 < rows {
        let n = ROT_K1M_MAX_ROWS.min(rows - row0);
        v.push((row0, n));
        row0 += n;
    }
    v
}

/// C-ADMIT: true for the Hadamard-rotated qwen35 dense layout only (GDN hybrid, dense FFN).
pub fn rot_batch_supported(config: &ModelConfig) -> bool {
    rot_batch_admit(
        config.hadamard.is_some(),
        config.arch_tag(),
        config.gdn.is_some(),
        config.moe.as_ref().map(|m| m.n_experts),
    )
}

/// Pure form of [`rot_batch_supported`]. A dense qwen35 config carries the single-expert
/// placeholder `MoeConfig { n_experts: 1, .. }` (`config.rs` ADR-007 §4.4), never `None`, so
/// "dense FFN" is `n_experts <= 1`, not `moe.is_none()`.
fn rot_batch_admit(has_hadamard: bool, arch: ModelArch, has_gdn: bool, moe_experts: Option<usize>) -> bool {
    has_hadamard && arch == ModelArch::Qwen35Dense && has_gdn && moe_experts.map_or(true, |n| n <= 1)
}

/// Tier-0 verify SDP context ceiling: `64 * cs_max` (cs_max 4096 for (24, 4, 256), else 2048).
pub fn rot_verify_ctx_ceiling(n_heads: usize, n_kv: usize, head_dim: usize) -> usize {
    let cs_max: usize = if n_heads == 24 && n_kv == 4 && head_dim == 256 { 4096 } else { 2048 };
    64 * cs_max
}

/// Pure pre-check of the split Err in `verify_order_sdp_split`: a width-2..4 verify whose largest
/// attend `max_ctx + width - 1` is past the ceiling has no nsess form. Widths 1 and >= 5 never err.
pub fn rot_verify_ctx_check(
    width: usize,
    max_ctx: usize,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<(), String> {
    let ceiling = rot_verify_ctx_ceiling(n_heads, n_kv, head_dim);
    if (2..=4).contains(&width) && max_ctx + width - 1 > ceiling {
        return Err(format!(
            "ROT_BATCH_REFUSED ctx-ceiling: a width-{width} verify at context {max_ctx} attends up to {} \
             tokens, past the {ceiling}-token Tier-0 verify SDP ceiling (64 * cs_max). Keep the context \
             at most {} or verify with width 1 or >= 5.",
            max_ctx + width - 1,
            ceiling - width + 1));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// C-LAUNCH tally (LAIATH_ROT_CB_TALLY=1, read once)
// ---------------------------------------------------------------------------------------------

/// Number of tallied ops.
pub const ROT_CB_OPS: usize = 6;
/// Op names in tally order.
pub const ROT_CB_OP_NAMES: [&str; ROT_CB_OPS] =
    ["gdn_conv", "gdn_rec", "fa_kv_write", "fa_sdp", "mlp", "lm_head"];
const OP_GDN_CONV: usize = 0;
const OP_GDN_REC: usize = 1;
const OP_FA_KV: usize = 2;
const OP_FA_SDP: usize = 3;
const OP_MLP: usize = 4;
const OP_LM_HEAD: usize = 5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RotCbTally {
    pub launches_per_op: [u32; ROT_CB_OPS],
    pub last_batch_n: u32,
    pub last_seq_q: u32,
}

const ZERO: AtomicU64 = AtomicU64::new(0);
static TALLY: [AtomicU64; ROT_CB_OPS] = [ZERO; ROT_CB_OPS];
static LAST_BATCH_N: AtomicU64 = AtomicU64::new(0);
static LAST_SEQ_Q: AtomicU64 = AtomicU64::new(0);

fn tally_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_ROT_CB_TALLY").is_ok_and(|v| v == "1"))
}

#[inline]
fn bump(op: usize) {
    if tally_on() {
        TALLY[op].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn note_batch(batch_n: usize, max_m: usize) {
    if tally_on() {
        LAST_BATCH_N.store(batch_n as u64, Ordering::Relaxed);
        LAST_SEQ_Q.store(max_m as u64, Ordering::Relaxed);
    }
}

pub fn rot_cb_tally_reset() {
    for t in TALLY.iter() {
        t.store(0, Ordering::Relaxed);
    }
    LAST_BATCH_N.store(0, Ordering::Relaxed);
    LAST_SEQ_Q.store(0, Ordering::Relaxed);
}

pub fn rot_cb_tally() -> RotCbTally {
    let mut t = RotCbTally::default();
    for (i, c) in TALLY.iter().enumerate() {
        t.launches_per_op[i] = c.load(Ordering::Relaxed) as u32;
    }
    t.last_batch_n = LAST_BATCH_N.load(Ordering::Relaxed) as u32;
    t.last_seq_q = LAST_SEQ_Q.load(Ordering::Relaxed) as u32;
    t
}

/// Expected launches per op for one forward of `rows <= 64` rows (any N, any M): constant in N
/// and M. The K1m-bound ops (`mlp`, `lm_head`) scale by `rot_rows_chunks(rows).len()` above 64 rows.
pub fn rot_cb_expected_tally(n_gdn: usize, n_fa: usize) -> [u32; ROT_CB_OPS] {
    let (g, f) = (n_gdn as u32, n_fa as u32);
    [g, g, f, f, g + f, 1]
}

// ---------------------------------------------------------------------------------------------
// C-ROTF forward
// ---------------------------------------------------------------------------------------------

/// How the GDN state of each session is carried.
pub enum RotGdnIo<'a> {
    /// AR (every M_s = 1): the committed state / conv of each `gpu_caches[s]` is updated in place.
    Ar,
    /// MTP verify: the live state / conv are read from `gpu_caches[s]`; the per-token f32 state and
    /// conv rows of session s are written to `pool` slot `slots[s]` (slots pairwise distinct).
    Verify { pool: &'a mut GdnPertokPool, slots: &'a [usize] },
}

/// Output of [`batched_rot_n_m_qwen`]. The device pointers live in the primary session's batch
/// buffers and are valid until the next call on `gpu_caches[0]`.
pub struct RotBatchOut {
    /// device f32 `[rows, vocab]`.
    pub logits: *mut f32,
    /// device f32 `[rows, n_embd]` (post output-norm, unrotated) when `want_hidden`.
    pub hidden: Option<*mut f32>,
    pub rows: usize,
    /// `cumsum[s]` = first row of session s; `cumsum[n] = rows`.
    pub cumsum: Vec<u32>,
}

/// N-session x ragged-M rotated forward. `tokens[s]` are session s's M_s tokens, `sessions[s]` its
/// start position (`pos_s`: the first token attends `pos_s + 1` tokens; M-RoPE delta 0, text only).
#[allow(clippy::too_many_arguments)]
pub fn batched_rot_n_m_qwen(
    weights: &ModelWeights,
    tokens: &[&[u32]],
    sessions: &[usize],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    gdn: RotGdnIo<'_>,
    want_hidden: bool,
) -> Result<RotBatchOut> {
    // The batch's rows go into the first cache's verify-logits buffer.
    if let Some(gc) = gpu_caches.first_mut() {
        gc.verify_rows_m = None;
    }
    let n = tokens.len();
    if n == 0 || sessions.len() != n || gpu_caches.len() != n {
        return Err(anyhow!(
            "batched_rot_n_m_qwen: n={n} tokens / {} sessions / {} caches must be equal and >= 1",
            sessions.len(), gpu_caches.len()));
    }
    if weights.hadamard.is_none() || !rot_batch_supported(&weights.config) {
        return Err(anyhow!("batched_rot_n_m_qwen: model is not a rotated qwen35 dense layout"));
    }
    let ms: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
    if ms.iter().any(|&m| m == 0) {
        return Err(anyhow!("batched_rot_n_m_qwen: every session needs at least one token"));
    }
    let rows: usize = ms.iter().sum();
    let max_m = *ms.iter().max().unwrap();
    let is_ar = matches!(gdn, RotGdnIo::Ar);
    if is_ar && max_m != 1 {
        return Err(anyhow!("batched_rot_n_m_qwen: RotGdnIo::Ar needs M = 1 per session (max M = {max_m})"));
    }
    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);

    // KB3: pure ctx pre-check (same ceiling as the split Err), then the shape gate.
    for (s, &m) in ms.iter().enumerate() {
        rot_verify_ctx_check(m, sessions[s] + 1, n_heads, n_kv, head_dim)
            .map_err(|e| anyhow!("{e} (session {s})"))?;
    }
    if !crate::model::layers::attention::decode_order_sdp_shape_ok(n_heads, n_kv, head_dim) {
        return Err(anyhow!(
            "batched_rot_n_m_qwen: unserved SDP shape n_heads={n_heads} n_kv={n_kv} head_dim={head_dim}"));
    }
    // KV layout: every session bf16-paged with one page size, no DropKV, no TQ / OSCAR.
    let page_size = gpu_caches[0].page_size;
    for (s, gc) in gpu_caches.iter().enumerate() {
        if gc.page_size == 0 || gc.fa_backing.is_none() || gc.fa_block_tables_dev.is_none() {
            return Err(anyhow!("batched_rot_n_m_qwen: session {s} has no bf16 paged KV backing"));
        }
        if gc.page_size != page_size {
            return Err(anyhow!("batched_rot_n_m_qwen: mixed page sizes in one co-batch"));
        }
        if gc.kv_format.is_turboquant()
            || gc.kv_format == laiath_cache::KvFormat::OscarInt2
            || gc.fa_backing_tq.is_some()
            || gc.fa_backing_oscar.is_some()
        {
            return Err(anyhow!("batched_rot_n_m_qwen: TQ / OSCAR KV formats are unsupported on the rotated batch route"));
        }
        if gc.dropkv_ring.is_some() {
            return Err(anyhow!("batched_rot_n_m_qwen: DropKV is unsupported on the rotated batch route"));
        }
    }
    let n_fa = gpu_caches[0].fa_block_tables_dev.as_ref().map_or(0, |v| v.len());
    let n_gdn = gpu_caches[0].gdn_states.len();
    for gc in gpu_caches.iter() {
        if gc.fa_block_tables_dev.as_ref().map_or(0, |v| v.len()) != n_fa || gc.gdn_states.len() != n_gdn {
            return Err(anyhow!("batched_rot_n_m_qwen: sessions disagree on the FA / GDN layer count"));
        }
    }

    // Verify: pool rows for every token, f32 carrier, distinct slots.
    let mut slot_list: Vec<usize> = Vec::new();
    let mut gdn = gdn;
    // LAIATH_GDN_LIVE_ROW (default off): skip-final verify iff the caller armed every session.
    let mut skip_final = false;
    // LAIATH_GDN_DEFERRED_REPLAY (default on): replay verify iff the caller armed every session;
    // supersedes the live row (skip_final stays false).
    let mut replay = false;
    if is_ar {
        // The AR route reads `gdn_states`: bring every live pool row home first.
        for gc in gpu_caches.iter_mut() {
            gc.materialize_gdn_deferred();
        }
    }
    if let RotGdnIo::Verify { pool, slots } = &mut gdn {
        if slots.len() != n {
            return Err(anyhow!("batched_rot_n_m_qwen: {} pool slots for {n} sessions", slots.len()));
        }
        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) || slots.iter().any(|&s| s >= pool.slots()) {
            return Err(anyhow!("batched_rot_n_m_qwen: pool slots must be distinct and in range, got {slots:?}"));
        }
        let armed_all = gpu_caches.iter().all(|gc| gc.gdn_live_row_armed);
        replay = crate::model::session_cache::gdn_deferred_replay_enabled() && armed_all;
        skip_final = !replay && crate::model::session_cache::gdn_live_row_enabled() && armed_all;
        for gc in gpu_caches.iter_mut() {
            gc.gdn_live_row_armed = false;
        }
        // A pool realloc destroys every row, and a row of another slot (or a non-skip round) is not
        // this round's input: materialize those sessions BEFORE `ensure_cap`.
        let grows = pool.m_cap() < max_m;
        for (s, gc) in gpu_caches.iter_mut().enumerate() {
            if replay {
                // Pending rows are session-owned and survive a pool grow; they are kept (that is the
                // point) unless the row buffers must grow, which drains them first.
                gc.materialize_gdn_live_row();
                if gc.gdn_replay_rows.as_ref().map_or(true, |r| r.cap() < max_m) {
                    gc.materialize_gdn_pending();
                    let gc_cfg = weights.config.gdn.as_ref()
                        .ok_or_else(|| anyhow!("batched_rot_n_m_qwen: replay needs a GDN config"))?;
                    gc.gdn_replay_rows = Some(crate::model::session_cache::GdnReplayRows::new(
                        gpu, n_gdn, max_m, (gc_cfg.n_v_heads, gc_cfg.n_qk_heads, gc_cfg.s_k, gc_cfg.s_v))?);
                }
                continue;
            }
            let keep = skip_final && !grows
                && gc.gdn_live_row.as_ref().is_some_and(|l| l.slot == slots[s]);
            if !keep {
                gc.materialize_gdn_deferred();
            }
        }
        let g = weights.config.gdn_geometry();
        pool.ensure_cap(
            gpu, &gpu_caches[0].gdn_states, &gpu_caches[0].gdn_conv_states, max_m, g.s_k, g.s_v)?;
        if pool.m_cap() < max_m || !pool.use_f32_state(n_gdn) {
            return Err(anyhow!(
                "batched_rot_n_m_qwen: verify needs the f32 per-token pool (m_cap {} < {max_m} or no f32 carrier)",
                pool.m_cap()));
        }
        slot_list = slots.to_vec();
    }

    let mut cumsum: Vec<u32> = Vec::with_capacity(n + 1);
    cumsum.push(0);
    for &m in &ms {
        cumsum.push(cumsum.last().unwrap() + m as u32);
    }

    // Batch scratch on the primary session (mirrors batched_verify_n_sessions_m_qwen).
    let primary = &mut *gpu_caches[0];
    if primary.multi_seq_len < rows
        || primary.multi_scratch.as_ref().map_or(false, |sc| sc.cascade_part_regions < n)
        || primary.multi_scratch.as_ref().map_or(false, |sc| {
            crate::model::layers::attention::scratch_vosdp_capacity(
                sc, rows, 64 * n_heads, head_dim).is_err()
        })
    {
        primary.multi_scratch = Some(ScratchBuffers::alloc_soa_verify(gpu, rows, n, weights)?);
        primary.multi_seq_len = rows;
    }
    if primary.verify_batch_cap < rows {
        let hb = gpu.alloc::<f32>(rows * hidden_size)?;
        let lb = gpu.alloc::<f32>(rows * vocab_size)?;
        primary.verify_hidden_batch = Some(hb);
        primary.verify_logits_batch = Some(lb);
        primary.verify_batch_cap = rows;
    }
    let logits_ptr = primary.verify_logits_batch.as_ref().expect("verify_logits_batch").as_mut_ptr();
    let hidden_ptr = primary.verify_hidden_batch.as_ref().expect("verify_hidden_batch").as_mut_ptr();
    let multi_seq_len_saved = primary.multi_seq_len;
    primary.multi_seq_len = 0;
    let mut buf = primary.multi_scratch.take().expect("multi_scratch ensured above");

    let res = forward_inner(
        weights, &mut buf, tokens, sessions, &ms, rows, max_m, n_fa, n_gdn, page_size,
        gpu_caches, gpu, &gdn, &slot_list, logits_ptr, hidden_ptr, want_hidden, skip_final, replay,
    );

    gpu_caches[0].multi_scratch = Some(buf);
    gpu_caches[0].multi_seq_len = multi_seq_len_saved.max(rows);
    res?;
    gpu_caches[0].verify_rows_m = Some(rows);
    // Deferred-replay verify: this round's raw rows sit in the other parity; assume full accept
    // (`n = m`), the caller narrows it on rejection. `gdn_states` lag by those rows until a funnel.
    if replay {
        for (s, gc) in gpu_caches.iter_mut().enumerate() {
            let parity = gc.gdn_pending.map_or(0, |p| 1 - p.parity);
            gc.gdn_pending = Some(crate::model::session_cache::GdnPending { parity, n: ms[s] as u32 });
        }
    }
    // Skip-final verify: the final state of session `s` is only in its pool row `m_s - 1`.
    if skip_final {
        if let RotGdnIo::Verify { pool, slots } = &gdn {
            for (s, gc) in gpu_caches.iter_mut().enumerate() {
                let src: Vec<usize> = (0..n_gdn)
                    .map(|g| {
                        let sz = gc.gdn_states[g].len();
                        unsafe { pool.state_f32_mut_ptr(g, slots[s]).add((ms[s] - 1) * sz) as usize }
                    })
                    .collect();
                gc.gdn_live_row = Some(crate::model::session_cache::GdnLiveRow {
                    slot: slots[s], row: ms[s] - 1, src,
                });
            }
        }
    }
    Ok(RotBatchOut {
        logits: logits_ptr,
        hidden: if want_hidden { Some(hidden_ptr) } else { None },
        rows,
        cumsum,
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_inner(
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    tokens: &[&[u32]],
    starts: &[usize],
    ms: &[usize],
    rows: usize,
    max_m: usize,
    n_fa: usize,
    n_gdn: usize,
    page_size: usize,
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    gdn_io: &RotGdnIo<'_>,
    slots: &[usize],
    logits_ptr: *mut f32,
    hidden_ptr: *mut f32,
    want_hidden: bool,
    skip_final: bool,
    replay: bool,
) -> Result<()> {
    let n_sess = ms.len();
    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let kv_stride = n_kv * head_dim;
    let fa_scale = 1.0 / (head_dim as f32).sqrt();
    let n = rows * hidden_size;
    let eps = 1e-6_f32;
    let h = weights.hadamard.as_ref().ok_or_else(|| anyhow!("batched_rot_n_m_qwen: no Hadamard"))?;

    let _ri = RowInvariantMultiM::enter();
    let _do = DecodeOrderM::enter();
    note_batch(n_sess, max_m);

    if buf.hidden_bf16.is_none() || buf.scratch_bf16.is_none() || buf.scratch2_bf16.is_none()
        || buf.attn_out_bf16.is_none() || buf.moe_accum_bf16.is_none()
    {
        return Err(anyhow!("batched_rot_n_m_qwen: bf16 shadow buffers missing"));
    }

    // Per-row positions (row = cumsum[s] + j -> pos_s + j; M-RoPE axes identical, delta 0).
    let mut flat: Vec<i32> = Vec::with_capacity(rows);
    let mut row_pos: Vec<u64> = Vec::with_capacity(rows);
    for (s, &m) in ms.iter().enumerate() {
        for j in 0..m {
            flat.push((starts[s] + j) as i32);
            row_pos.push((starts[s] + j) as u64);
        }
    }
    let positions: Vec<i32> = [flat.clone(), flat.clone(), flat].concat();
    buf.positions.copy_from_host(&positions)?;

    // Embeddings, session-major.
    let flat_tokens: Vec<u32> = tokens.iter().flat_map(|t| t.iter().copied()).collect();
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(
            &weights.token_embd_cpu, embd_dtype, &flat_tokens, hidden_size,
            weights.config.embed_inverse_signs())?
    };
    buf.hidden.copy_from_host(&hidden_host)?;

    // Device arrays (one H2D each): GDN seq_q + cumsum, GDN pointer bundle, FA write bundle.
    let seq_q_host: Vec<i32> = ms.iter().map(|&m| m as i32).collect();
    let mut cumsum_host: Vec<i32> = Vec::with_capacity(n_sess + 1);
    cumsum_host.push(0);
    for &m in ms {
        cumsum_host.push(cumsum_host.last().unwrap() + m as i32);
    }
    let seq_q_dev = gpu.alloc::<i32>(n_sess)?;
    let cumsum_dev = gpu.alloc::<i32>(n_sess + 1)?;
    seq_q_dev.copy_from_host(&seq_q_host)?;
    cumsum_dev.copy_from_host(&cumsum_host)?;

    // Replay layout per layer: [state | conv | pend_in | pend_out | pool conv_f32 slot ptrs].
    let arrays_per_gdn = if replay { 5 } else if matches!(gdn_io, RotGdnIo::Verify { .. }) { 4 } else { 2 };
    debug_assert!(!replay || matches!(gdn_io, RotGdnIo::Verify { .. }));
    let mut gdn_bundle: Vec<u64> = Vec::with_capacity(n_gdn * arrays_per_gdn * n_sess);
    for g in 0..n_gdn {
        for gc in gpu_caches.iter() {
            // Live row (skip-final verify): the state input is the session's own pool row.
            match gc.gdn_live_row.as_ref() {
                Some(l) if skip_final => gdn_bundle.push(l.src[g] as u64),
                _ => gdn_bundle.push(gc.gdn_states[g].as_mut_ptr() as u64),
            }
        }
        for gc in gpu_caches.iter() {
            gdn_bundle.push(gc.gdn_conv_states[g].as_mut_ptr() as u64);
        }
        if replay {
            // pend_in: the committed rows of the last round (0 when nothing is pending);
            // pend_out: the other parity. The two must never alias (parity alternates).
            let mut outs: Vec<u64> = Vec::with_capacity(n_sess);
            for gc in gpu_caches.iter() {
                let rows = gc.gdn_replay_rows.as_ref().expect("replay rows allocated in the prologue");
                let (pin, pout) = match gc.gdn_pending {
                    Some(p) => {
                        debug_assert!((p.n as usize) <= rows.cap() && p.n >= 1, "gdn_pending n {} vs cap {}", p.n, rows.cap());
                        (rows.layer_ptr(p.parity, g) as u64, rows.layer_ptr(1 - p.parity, g) as u64)
                    }
                    None => (0u64, rows.layer_ptr(0, g) as u64),
                };
                debug_assert!(pin != pout, "gdn replay: pend_in == pend_out (parity must alternate)");
                gdn_bundle.push(pin);
                outs.push(pout);
            }
            gdn_bundle.extend_from_slice(&outs);
        }
        if let RotGdnIo::Verify { pool, .. } = gdn_io {
            if !replay {
                for &slot in slots {
                    gdn_bundle.push(pool.state_f32_mut_ptr(g, slot) as u64);
                }
            }
            for &slot in slots {
                gdn_bundle.push(pool.conv_f32_mut_ptr(g, slot) as u64);
            }
        }
    }
    // Replay: one `pend_n[n_sess]` array shared by every layer (0 = nothing pending).
    let pend_n_dev = if replay {
        debug_assert!(ms.iter().zip(gpu_caches.iter()).all(|(&m, gc)| gc.gdn_replay_rows.as_ref().is_some_and(|r| m <= r.cap())),
            "gdn replay: seq_q exceeds the replay row cap");
        let d = gpu.alloc::<i32>(n_sess)?;
        let host: Vec<i32> = gpu_caches.iter().map(|gc| gc.gdn_pending.map_or(0, |p| p.n as i32)).collect();
        d.copy_from_host(&host)?;
        Some(d)
    } else { None };
    let gdn_bundle_dev = gpu.alloc::<u64>(gdn_bundle.len().max(1))?;
    if !gdn_bundle.is_empty() {
        gdn_bundle_dev.copy_from_host(&gdn_bundle)?;
    }

    // FA write bundle: per FA layer [k_pool rows | v_pool rows | bt rows], then [pos rows | n_blocks rows].
    // Each ROW is a one-row "session" of the N-session paged write (m = 1), so one launch covers
    // every row of every session whatever the per-session M.
    for (s, gc) in gpu_caches.iter().enumerate() {
        let nblk = gc.block_table_cap();
        if (starts[s] + ms[s] - 1) / page_size >= nblk {
            return Err(anyhow!(
                "batched_rot_n_m_qwen: KV write past the block table (s{s} pos={} m={} n_blocks={nblk})",
                starts[s], ms[s]));
        }
    }
    let mut fa_bundle: Vec<u64> = Vec::with_capacity(3 * n_fa * rows + 2 * rows);
    for f in 0..n_fa {
        for (s, gc) in gpu_caches.iter().enumerate() {
            let backing = gc.fa_backing.as_ref().expect("checked");
            for _ in 0..ms[s] { fa_bundle.push(backing.k_mut_ptr(f) as u64); }
        }
        for (s, gc) in gpu_caches.iter().enumerate() {
            let backing = gc.fa_backing.as_ref().expect("checked");
            for _ in 0..ms[s] { fa_bundle.push(backing.v_mut_ptr(f) as u64); }
        }
        for (s, gc) in gpu_caches.iter().enumerate() {
            let bt = gc.fa_block_tables_dev.as_ref().expect("checked")[f].as_ptr() as u64;
            for _ in 0..ms[s] { fa_bundle.push(bt); }
        }
    }
    fa_bundle.extend_from_slice(&row_pos);
    for (s, gc) in gpu_caches.iter().enumerate() {
        let nblk = gc.block_table_cap() as u64;
        for _ in 0..ms[s] { fa_bundle.push(nblk); }
    }
    let fa_bundle_dev = gpu.alloc::<u64>(fa_bundle.len().max(1))?;
    if !fa_bundle.is_empty() {
        fa_bundle_dev.copy_from_host(&fa_bundle)?;
    }

    let mut valid = false;
    let mut skip_next = false;
    let mut scratch_f32_ready = false;
    let pos_vec: Vec<usize> = starts.to_vec();

    // WP-S1p16: the SDP's attend / cs rows and launch args depend only on (pos, ms), so they are
    // planned and uploaded once per verify: [attend rows | cs rows]. k/v/bt come from `fa_bundle_dev`.
    let sdp_plan = if n_fa > 0 {
        Some(crate::model::layers::attention::verify_order_sdp_ragged_plan(
            &pos_vec, ms, n_heads, n_kv, head_dim, 64 * n_heads)?)
    } else {
        None
    };
    let sdp_meta_dev = match &sdp_plan {
        Some(plan) => {
            let mut meta: Vec<i32> = Vec::with_capacity(2 * rows);
            meta.extend_from_slice(&plan.attend);
            meta.extend_from_slice(&plan.split.cs);
            let d = gpu.alloc::<i32>(meta.len().max(1))?;
            d.copy_from_host(&meta)?;
            Some(d)
        }
        None => None,
    };

    for il in 0..weights.n_layers {
        let layer = weights.layers.get(il).ok_or_else(|| anyhow!(
            "batched_rot_n_m_qwen: layer {il} is not resident"))?;
        if layer.dense_mlp.is_none() {
            return Err(anyhow!("batched_rot_n_m_qwen: layer {il} has no dense MLP"));
        }

        // --- 1. attn_norm ---
        let rc = if skip_next {
            skip_next = false;
            0
        } else if valid {
            let (h_bf, s_bf) = (buf.hidden_bf16.as_ref().unwrap(), buf.scratch_bf16.as_ref().unwrap());
            unsafe {
                elementwise::laiath_esimd_rms_norm_bf16(
                    h_bf.as_ptr(), layer.attn_norm.as_ptr(), s_bf.as_mut_ptr(),
                    rows as i32, hidden_size as i32, eps)
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                    rows as i32, hidden_size as i32, eps)
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, n);
            }
            rc
        };
        if rc != 0 { return Err(anyhow!("batched_rot_n_m_qwen: attn_norm failed at layer {il}")); }
        // rot_batched: the f32 `scratch` is always the consumer's input. The cross-layer fused
        // kernel (step 5) already wrote it (bf16 << 16, same bits as the sync), so skip the copy.
        if !scratch_f32_ready {
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, n);
        }
        scratch_f32_ready = false;

        // true: f32 `attn_out` is the source and `attn_out_bf16` is not yet written (step 3 does it).
        let ao_f32: bool = match layer.layer_type {
            LayerType::Gdn => {
                let gdn_ref = layer.gdn.as_ref().ok_or_else(|| anyhow!("layer {il}: GDN weights missing"))?;
                let g = gpu_caches[0].sub_idx(il);
                for gc in gpu_caches.iter_mut() {
                    gc.flush_gdn_f32_shadow();
                }
                let base = g * arrays_per_gdn * n_sess;
                let bp = gdn_bundle_dev.as_ptr();
                let verify = matches!(gdn_io, RotGdnIo::Verify { .. });
                let batch = unsafe {
                    RotGdnBatch {
                        rows,
                        batch_n: n_sess,
                        max_m,
                        seq_q: seq_q_dev.as_ptr(),
                        cumsum: cumsum_dev.as_ptr(),
                        state_ptrs: bp.add(base) as *const *mut f32,
                        conv_ptrs: bp.add(base + n_sess) as *const *mut f32,
                        state_snap_ptrs: if verify && !replay { bp.add(base + 2 * n_sess) as *const *mut f32 } else { std::ptr::null() },
                        conv_snap_ptrs: if replay { bp.add(base + 4 * n_sess) as *const *mut f32 }
                            else if verify { bp.add(base + 3 * n_sess) as *const *mut f32 } else { std::ptr::null() },
                        skip_final: verify && skip_final,
                        replay: pend_n_dev.as_ref().map(|d| RotGdnReplay {
                            pend_in: bp.add(base + 2 * n_sess) as *const *const f32,
                            pend_out: bp.add(base + 3 * n_sess) as *const *mut f32,
                            pend_n: d.as_ptr(),
                        }),
                    }
                };
                let mut note = |op: &'static str, bn: usize, mq: usize| {
                    match op {
                        "gdn_conv" => bump(OP_GDN_CONV),
                        "gdn_rec" => bump(OP_GDN_REC),
                        _ => {}
                    }
                    note_batch(bn, mq);
                };
                gdn_forward_batched_n_m_rot(gdn_ref, weights, buf, &batch, gpu, il, &mut note)?;
                // The f32 state is canonical on the rotated route: the bf16 recurrent shadow is
                // re-derived lazily (`resync_gdn_bf16_shadow`), the f32 shadow is never back-synced.
                for gc in gpu_caches.iter_mut() {
                    gc.gdn_f32_shadow_dirty = false;
                    gc.gdn_bf16_state_stale = true;
                }
                true
            }
            LayerType::FullAttention | LayerType::SlidingWindow => {
                let fa_ref = layer.fa.as_ref().ok_or_else(|| anyhow!("layer {il}: FA weights missing"))?;
                let f = gpu_caches[0].sub_idx(il);

                fa_forward_kv_only_batched(fa_ref, weights, buf, rows, gpu)?;

                // ONE paged K and ONE paged V write over all rows (each row a one-row session).
                let bp = fa_bundle_dev.as_ptr();
                let tail = 3 * n_fa * rows;
                let off = 3 * f * rows;
                let rc = unsafe {
                    elementwise::laiath_kv_write_pos_bf16_paged_m_nsess(
                        bp.add(off) as *const u64,
                        bp.add(off + rows) as *const u64,
                        bp.add(off + 2 * rows) as *const u64,
                        bp.add(tail) as *const u64,
                        bp.add(tail + rows) as *const u64,
                        rows as i32, page_size as i32, kv_stride as i32, 1,
                        buf.fa_k.as_ptr(), buf.fa_v.as_ptr())
                };
                if rc != 0 { return Err(anyhow!("batched_rot_n_m_qwen: paged KV write rc={rc} at layer {il}")); }
                bump(OP_FA_KV);

                // Fused verify SDP over every row (ragged M), Err propagated (KB3). k/v/bt are the
                // same device slots the KV write reads; attend/cs are the per-verify meta upload.
                let q_ptr = buf.fa_q.as_ptr();
                let out_ptr = buf.fa_out.as_mut_ptr();
                let plan = sdp_plan.as_ref().expect("n_fa > 0");
                let meta = sdp_meta_dev.as_ref().expect("n_fa > 0").as_ptr();
                crate::model::layers::attention::sdp_nsess_launch_dev(
                    buf, q_ptr, out_ptr,
                    unsafe { bp.add(off) } as *const u64,
                    unsafe { bp.add(off + rows) } as *const u64,
                    unsafe { bp.add(off + 2 * rows) } as *const u64,
                    meta, unsafe { meta.add(rows) },
                    rows, plan.split.max_chunk_t0, plan.split.max_chunk_t3, plan.r_eff,
                    n_heads, n_kv, head_dim, fa_scale,
                    (64 * n_heads) as i32, page_size as i32, f)?;
                bump(OP_FA_SDP);

                let need_f32_attn_out = !valid
                    || buf.hidden_bf16.is_none() || buf.scratch2_bf16.is_none();
                let tier_a = fa_apply_gate_and_out(fa_ref, weights, buf, rows, gpu, need_f32_attn_out)?;
                // !tier_a: f32 attn_out is authoritative, step 3 mirrors it to bf16 itself.
                !tier_a
            }
        };

        // --- 3. attn residual + post-attention norm ---
        let was_valid = valid;
        // Fused add+norm+rotate (rows <= 32): also writes `buf.rot`, saving the dense MLP's rotate launch.
        let fuse_rot_a = valid && rows <= 32 && h.signs_for(hidden_size).is_some()
            && buf.ensure_rot(gpu, rows, hidden_size).is_ok();
        let rc = if valid {
            let (h_bf, ao_bf, s2_bf) = (
                buf.hidden_bf16.as_ref().unwrap(), buf.attn_out_bf16.as_ref().unwrap(),
                buf.scratch2_bf16.as_ref().unwrap());
            let mut r = -1;
            if fuse_rot_a {
                let rot_ptr = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
                let signs = h.signs_for(hidden_size).expect("checked").as_ptr();
                r = unsafe {
                    if ao_f32 {
                        elementwise::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(
                            h_bf.as_mut_ptr(), buf.attn_out.as_ptr(), layer.post_attention_norm.as_ptr(),
                            s2_bf.as_mut_ptr(), buf.scratch2.as_mut_ptr(), ao_bf.as_mut_ptr(), rot_ptr, signs,
                            rows as i32, hidden_size as i32, eps)
                    } else {
                        elementwise::laiath_fused_add_rms_norm_bf16_f32out_rot(
                            h_bf.as_mut_ptr(), ao_bf.as_ptr(), layer.post_attention_norm.as_ptr(),
                            s2_bf.as_mut_ptr(), buf.scratch2.as_mut_ptr(), rot_ptr, signs,
                            rows as i32, hidden_size as i32, eps)
                    }
                };
                if r == 0 {
                    // This launch rewrote `rot`: drop any stale seed, then record the pre-rotation.
                    crate::model::utils::clear_ptq1_0_seeded();
                    crate::model::layers::dense_mlp::set_prerotated(
                        buf.scratch2.as_ptr(), rot_ptr as *const f32, rows, hidden_size);
                }
            }
            if r == 0 {
                r
            } else {
                // f32out variant also writes scratch2 (f32) = bf16 << 16, the bits sync_from_bf16 gives.
                let mut r2 = -5;
                if ao_f32 {
                    r2 = unsafe {
                        elementwise::laiath_fused_add_rms_norm_f32add_bf16_f32out(
                            h_bf.as_mut_ptr(), buf.attn_out.as_ptr(), layer.post_attention_norm.as_ptr(),
                            s2_bf.as_mut_ptr(), buf.scratch2.as_mut_ptr(), ao_bf.as_mut_ptr(),
                            rows as i32, hidden_size as i32, eps)
                    };
                    if r2 == -5 {
                        // ncols % 64 != 0: mirror attn_out to bf16, then the old bf16 pair.
                        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, n);
                    }
                }
                if !ao_f32 || r2 == -5 {
                    r2 = unsafe {
                        elementwise::laiath_fused_add_rms_norm_bf16_f32out(
                            h_bf.as_mut_ptr(), ao_bf.as_ptr(), layer.post_attention_norm.as_ptr(),
                            s2_bf.as_mut_ptr(), buf.scratch2.as_mut_ptr(), rows as i32, hidden_size as i32, eps)
                    };
                }
                r2
            }
        } else {
            let r = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(), n as i32)
            };
            if r != 0 { return Err(anyhow!("batched_rot_n_m_qwen: attn residual failed at layer {il}")); }
            bf16_act::sync_to_bf16(&buf.hidden, &buf.hidden_bf16, n);
            valid = true;
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
                    rows as i32, hidden_size as i32, eps)
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, n);
            }
            rc
        };
        if rc != 0 { return Err(anyhow!("batched_rot_n_m_qwen: post-attn norm failed at layer {il}")); }
        // Dense FFN reads the f32 `scratch2`; nothing in this forward or its callers reads the f32
        // `hidden` mirror after the first layer (grep: layers/, batched_decode.rs, verify.rs), so
        // its back-copy is dropped. The valid path wrote `scratch2` f32 in the fused kernel above.
        if !was_valid {
            bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, n);
        }

        // --- 4. dense FFN, K1m-bound: chunks of <= 64 rows ---
        for (row0, nr) in rot_rows_chunks(rows) {
            crate::model::layers::dense_mlp::dense_mlp_forward_at(
                layer, weights, buf, nr, gpu, Some(il), row0)?;
            bump(OP_MLP);
        }

        // --- 5. FFN residual (cross-layer fused with the next attn_norm when possible) ---
        let try_fuse = valid && il + 1 < weights.n_layers && il + 1 < weights.layers.len();
        // Site B: the next layer's first consumer (GDN gdn.rs `rotate_into_scratch(buf.scratch, m, hidden)`
        // or FA `fa_qkv...` same call on `buf.scratch`) rotates exactly `buf.scratch`, so the fused
        // rotate output is its pre-rotation.
        let fuse_rot_b = try_fuse && rows <= 32 && h.signs_for(hidden_size).is_some()
            && buf.ensure_rot(gpu, rows, hidden_size).is_ok();
        let rc = if try_fuse {
            let (h_bf, m_bf, s_bf) = (
                buf.hidden_bf16.as_ref().unwrap(), buf.moe_accum_bf16.as_ref().unwrap(),
                buf.scratch_bf16.as_ref().unwrap());
            let next_norm = weights.layers[il + 1].attn_norm.as_ptr();
            let mut r = -1;
            if fuse_rot_b {
                let rot_ptr = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
                let signs = h.signs_for(hidden_size).expect("checked").as_ptr();
                r = unsafe {
                    elementwise::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(
                        h_bf.as_mut_ptr(), buf.moe_accum.as_ptr(), next_norm, s_bf.as_mut_ptr(),
                        buf.scratch.as_mut_ptr(), m_bf.as_mut_ptr(), rot_ptr, signs,
                        rows as i32, hidden_size as i32, eps)
                };
                if r == 0 {
                    crate::model::utils::clear_ptq1_0_seeded();
                    crate::model::layers::dense_mlp::set_prerotated(
                        buf.scratch.as_ptr(), rot_ptr as *const f32, rows, hidden_size);
                }
            }
            // One launch: f32->bf16 of moe_accum (into moe_accum_bf16), add, norm, and the f32
            // `scratch` mirror. rc == -5 (ncols % 64 != 0): keep the old copy + fused pair.
            if r != 0 {
                r = unsafe {
                    elementwise::laiath_fused_add_rms_norm_f32add_bf16_f32out(
                        h_bf.as_mut_ptr(), buf.moe_accum.as_ptr(), next_norm, s_bf.as_mut_ptr(),
                        buf.scratch.as_mut_ptr(), m_bf.as_mut_ptr(),
                        rows as i32, hidden_size as i32, eps)
                };
            }
            if r == 0 {
                scratch_f32_ready = true;
            } else if r == -5 {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, n);
                r = unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), m_bf.as_ptr(), next_norm, s_bf.as_mut_ptr(),
                        rows as i32, hidden_size as i32, eps)
                };
            }
            if r == 0 { skip_next = true; }
            r
        } else {
            bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, n);
            let (h_bf, m_bf) = (buf.hidden_bf16.as_ref().unwrap(), buf.moe_accum_bf16.as_ref().unwrap());
            unsafe { elementwise::laiath_esimd_add_bf16(h_bf.as_ptr(), m_bf.as_ptr(), h_bf.as_mut_ptr(), n as i32) }
        };
        if rc != 0 { return Err(anyhow!("batched_rot_n_m_qwen: FFN residual failed at layer {il}")); }
    }

    // --- 6. final output_norm + rotated LM head ---
    let rc = {
        let (h_bf, s_bf) = (buf.hidden_bf16.as_ref().unwrap(), buf.scratch_bf16.as_ref().unwrap());
        unsafe {
            elementwise::laiath_esimd_rms_norm_bf16(
                h_bf.as_ptr(), weights.output_norm.as_ptr(), s_bf.as_mut_ptr(),
                rows as i32, hidden_size as i32, 1e-6_f32)
        }
    };
    if rc != 0 { return Err(anyhow!("batched_rot_n_m_qwen: final norm failed")); }
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, n);

    if want_hidden {
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                hidden_ptr as *mut u8, buf.scratch.as_ptr() as *const u8,
                (n * std::mem::size_of::<f32>()) as i64)
        };
        if rc != 0 { return Err(anyhow!("batched_rot_n_m_qwen: hidden copy failed rc={rc}")); }
    }

    for (row0, nr) in rot_rows_chunks(rows) {
        let src = unsafe { buf.scratch.as_ptr().add(row0 * hidden_size) };
        let rot_ptr = crate::model::layers::dense_mlp::rotate_into_scratch(
            h, buf, src, nr, hidden_size, None, gpu)?;
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                weights.output_dtype,
                weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                rot_ptr, logits_ptr.add(row0 * vocab_size),
                nr as i32, vocab_size as i32, hidden_size as i32, gpu)
        };
        if rc != 0 {
            return Err(anyhow!("batched_rot_n_m_qwen: rotated LM head (rows {row0}..{}) failed", row0 + nr));
        }
        bump(OP_LM_HEAD);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// C-ADMIT: the dense qwen35 single-expert placeholder (n_experts 1) is admitted; a real MoE,
    /// a missing hadamard or GDN, or another arch is refused.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rot_batch_admit_table() {
        assert!(rot_batch_admit(true, ModelArch::Qwen35Dense, true, Some(1)));
        assert!(rot_batch_admit(true, ModelArch::Qwen35Dense, true, None));
        assert!(!rot_batch_admit(true, ModelArch::Qwen35Dense, true, Some(8)));
        assert!(!rot_batch_admit(false, ModelArch::Qwen35Dense, true, Some(1)));
        assert!(!rot_batch_admit(true, ModelArch::Qwen35Dense, false, Some(1)));
        assert!(!rot_batch_admit(true, ModelArch::Qwen35Moe, true, Some(1)));
    }

    /// C-LAUNCH: K1m row chunks at rows 1, 12, 18, 64, 65, 192 (and 0).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rot_rows_chunks_table() {
        assert!(rot_rows_chunks(0).is_empty());
        assert_eq!(rot_rows_chunks(1), vec![(0, 1)]);
        assert_eq!(rot_rows_chunks(12), vec![(0, 12)]);
        assert_eq!(rot_rows_chunks(18), vec![(0, 18)]);
        assert_eq!(rot_rows_chunks(64), vec![(0, 64)]);
        assert_eq!(rot_rows_chunks(65), vec![(0, 64), (64, 1)]);
        assert_eq!(rot_rows_chunks(192), vec![(0, 64), (64, 64), (128, 64)]);
        // Positive control: the chunks always tile 0..rows exactly, each <= 64.
        for rows in 1..=200usize {
            let c = rot_rows_chunks(rows);
            assert_eq!(c.iter().map(|&(_, n)| n).sum::<usize>(), rows);
            assert!(c.iter().all(|&(_, n)| (1..=64).contains(&n)));
            assert_eq!(c.len(), rows.div_ceil(64));
        }
    }

    /// C-LAUNCH: expected tally of one forward at 48 GDN + 16 FA layers (Bonsai 27B), rows <= 64.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rot_cb_expected_tally_table() {
        assert_eq!(rot_cb_expected_tally(48, 16), [48, 48, 16, 16, 64, 1]);
        assert_eq!(rot_cb_expected_tally(0, 1), [0, 0, 1, 1, 1, 1]);
        assert_eq!(rot_cb_expected_tally(3, 0), [3, 3, 0, 0, 3, 1]);
        assert_eq!(ROT_CB_OP_NAMES.len(), ROT_CB_OPS);
        // Reset leaves a zero tally and the counters are readable without the env gate.
        rot_cb_tally_reset();
        assert_eq!(rot_cb_tally(), RotCbTally::default());
    }

    /// KB3: the pure ctx pre-check just below / above the `64 * cs_max` ceiling.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rot_verify_ctx_check_ceiling() {
        assert_eq!(rot_verify_ctx_ceiling(24, 4, 256), 262_144);
        assert_eq!(rot_verify_ctx_ceiling(16, 2, 256), 131_072);
        for width in 2..=4usize {
            // max attend = ceiling exactly: ok; one more: Err.
            assert!(rot_verify_ctx_check(width, 262_144 - width + 1, 24, 4, 256).is_ok());
            let e = rot_verify_ctx_check(width, 262_144 - width + 2, 24, 4, 256).unwrap_err();
            assert!(!e.contains("--dspine-width"), "{e}");
            assert!(rot_verify_ctx_check(width, 131_072 - width + 1, 16, 2, 256).is_ok());
            assert!(rot_verify_ctx_check(width, 131_072 - width + 2, 16, 2, 256).is_err());
        }
        // Widths 1 and >= 5 never err (Tier-3 form past the ceiling).
        for width in [1usize, 5, 8] {
            assert!(rot_verify_ctx_check(width, 1_000_000, 24, 4, 256).is_ok());
        }
    }
}
