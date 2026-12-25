// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP draft attention in m-row launches (S2 perf r3 round 4, mtp2 track, `LAIATH_Q4M_MTP_BATCHED2`).
//!
//! The draft calls of the MTP block (m = 1..=5 rows) run their FA layer as the trunk's MTP verify does
//! (`qwen4moe_attn::fa_indexer_verify_mrow`), on the MTP block's own layer and KV slot:
//! - Q+gate / K / V projections (Q5_K SOA on block 40) in ONE `laiath_qwen4moe_q5k_mrow` launch, bit-identical per
//!   row to the per-row Q5_K SOA aosparity matvecs `fa_forward_kv_only` runs today;
//! - split + Q/K norm+RoPE + the two K/V pool writes in ONE `laiath_qwen4moe_fa_verify_glue` launch (bit-identical
//!   to the five launches it replaces);
//! - indexer q/k, index key write + pooling, q_prep, score, select and sparse FA in ONE `laiath_qwen4moe_idx_attn_mrow`
//!   call whose row t equals the AR decode indexer (`laiath_qwen4moe_idx_attn_decode`) at pos + t. This is the one
//!   numeric change against the prefill-shaped chain (bf16 GEMM indexer + `sparse_fa_m`): the trunk verify and AR
//!   decode use this kernel, the MTP KV / index pool stay compatible (same pool layout, same pooled keys);
//! - gate + output projection: `LAIATH_Q4M_MTP_TAIL` (default on) [`gate_out_tail`], bit-identical to the shared
//!   `fa_apply_gate_and_out` arm it replaces (sigmoid + mul + f32->bf16 copy -> one launch); else the shared path.
//! The MTP prefill (KvOnly slices up to 64 rows) keeps `fa_indexer_prefill_with`.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::qwen4moe as kd1;
use laiath_kernels::qwen4moe_mtp_rows::{laiath_qwen4moe_q5k_mrow, Q5kMrowMat, Q5K_MROW_M_MAX};

use crate::model::arch::qwen4moe_kv::{self, Qwen4MoeKv, KPOOL};
use crate::model::scratch::ScratchBuffers;
use crate::model::weights::{KQuantSoa, LayerWeights, ModelWeights};

use super::qwen::layer_dispatch::fa_apply_gate_and_out;
use super::qwen4moe_attn::{KvSlot, Qwen4MoeAttnScratch};
use super::qwen4moe_batched::{q4m_cb_row_cap, tally_draft};
use super::qwen4moe_mtp::q5k_mrow_rows;
use super::qwen4moe_prefill::RowsTmp;

const DTYPE_Q5_K: u32 = 13;
pub(crate) const KV_STRIDE: i32 = 512;
pub(crate) const IDX_N_ROT: i32 = 64;
pub(crate) const IDX_EPS: f32 = 1e-6;

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe MTP attn {op} failed rc={rc}");
    }
    Ok(())
}

pub(crate) fn q5k(dtype: u32, kq: &Option<KQuantSoa>, out: *mut f32, nrows: usize) -> Option<Q5kMrowMat> {
    match (dtype, kq) {
        (DTYPE_Q5_K, Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs })) => Some(Q5kMrowMat {
            d: d.as_ptr(), dmin: dmin.as_ptr(), sc: scales.as_ptr(), qh: qh.as_ptr(), qs: qs.as_ptr(), out,
            nrows: nrows as i32,
        }),
        _ => None,
    }
}

/// The FA layer of an MTP draft call over `m` (1..=5) rows at `[pos_start, pos_start + m)`. Input: `buf.scratch` =
/// collapsed rows `[m, hidden]` (f32 canonical: the caller hides the bf16 shadow), `buf.positions` set for the m rows.
/// Output: `buf.attn_out` as `fa_indexer_prefill_with`. Returns `Ok(false)` with nothing launched when the layer,
/// the shape or the context is outside these kernels (the caller then runs `fa_indexer_prefill_with`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_mtp_rows(
    weights: &ModelWeights,
    layer: &LayerWeights,
    blk: usize,
    slot: KvSlot<'_>,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &laiath_kernels::gpu::GpuDevice,
) -> Result<bool> {
    let m_max = kd1::IDX_ATTN_MROW_MAX.min(kd1::FA_VERIFY_GLUE_M_MAX).min(Q5K_MROW_M_MAX);
    if !(1..=m_max).contains(&m) || pos_start + m > max_ctx {
        return Ok(false);
    }
    let (Some(fa), Some(q4)) = (layer.fa.as_ref(), layer.qwen4moe.as_ref()) else {
        return Ok(false);
    };
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        return Ok(false);
    };
    if fa.attn_gate.is_some() || weights.hadamard.is_some() {
        return Ok(false);
    }
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let hidden = weights.hidden_size;
    let rope_fa = weights.config.rope.fa;
    let page = slot.page;
    if page == 0 || page % KPOOL != 0 || n_kv * head_dim != KV_STRIDE as usize
        || (head_dim, rope_fa.dim_count as usize) != kd1::FA_DECODE_GLUE_SHAPE
        || hidden % 256 != 0
        || kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim, kv.top_k / KPOOL)
            .is_some()
    {
        return Ok(false);
    }
    let (qg_dim, kv_dim) = (n_heads * head_dim * 2, n_kv * head_dim);
    if buf.fa_q_gate.len() < m * qg_dim || buf.fa_k.len() < m * kv_dim || buf.fa_v.len() < m * kv_dim
        || buf.scratch.len() < m * hidden
    {
        return Ok(false);
    }
    let (Some(wq), Some(wk), Some(wv)) = (
        q5k(fa.attn_q_dtype, &fa.attn_q_kq_soa, buf.fa_q_gate.as_mut_ptr(), qg_dim),
        q5k(fa.attn_k_dtype, &fa.attn_k_kq_soa, buf.fa_k.as_mut_ptr(), kv_dim),
        q5k(fa.attn_v_dtype, &fa.attn_v_kq_soa, buf.fa_v.as_mut_ptr(), kv_dim),
    ) else {
        return Ok(false);
    };
    let KvSlot { k_mut, v_mut, k_ro, v_ro, idx_mut, pool_rows, block_table: bt, .. } = slot;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    // (2) Q+gate / K / V, one launch (per-row bit-identical to the Q5_K SOA aosparity matvecs).
    check_rc("q5k_mrow q/k/v", unsafe { laiath_qwen4moe_q5k_mrow([wq, wk, wv], buf.scratch.as_ptr(), hidden as i32, m as i32) })?;
    {
        use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
        FA_Q_BF16.with(|c| c.set(false));
        FA_OUT_BF16.with(|c| c.set(false));
    }
    // (3) split + norm/RoPE Q, K + K/V pool rows, one launch.
    check_rc("fa_verify_glue", unsafe {
        kd1::laiath_qwen4moe_fa_verify_glue(
            m as i32, buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
            buf.fa_k.as_mut_ptr(), buf.fa_v.as_ptr(), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(),
            buf.positions.as_ptr(), buf.mrope_section.as_ptr(), k_mut, v_mut, bt, 0, n_blocks, page_i,
            pos_start as i32, n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32,
            rope_fa.theta_base, 1e-6)
    })?;

    // (4)-(5) indexer group + sparse FA of the m rows in one call (own m-row scratch of this ScratchBuffers).
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
    if base.mrow.is_none() {
        let (nf, nu) = kd1::idx_attn_mrow_scratch(base.max_ctx);
        let ctr = gpu.alloc::<u32>(nu)?;
        ctr.copy_from_host(&vec![0u32; nu])?;
        base.mrow = Some((gpu.alloc::<f32>(nf)?, ctr));
    }
    let ld_s = kd1::idx_attn_mrow_ld_s(base.max_ctx) as i32;
    let (scr, ctr) = base.mrow.as_ref().expect("mrow scratch");
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let rc = unsafe {
        kd1::laiath_qwen4moe_idx_attn_mrow(
            m as i32, buf.scratch.as_ptr(), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
            iq_norm.as_ptr(), ik_norm.as_ptr(), idx_mut, bt, 0, n_blocks, page_i, buf.fa_q.as_ptr(), k_ro, v_ro,
            KV_STRIDE, pool_rows, pos_start as i32, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32,
            IDX_N_ROT, freq_base, IDX_EPS, scale, buf.fa_out.as_mut_ptr(), scr.as_mut_ptr(), ld_s, ctr.as_mut_ptr())
    };
    if rc != 0 {
        bail!("qwen4moe MTP block {blk}: idx_attn_mrow failed rc={rc} (pos {pos_start}, m {m}, page {page})");
    }
    for p in pos_start..pos_start + m {
        qwen4moe_kv::note_query(p + 1, kv.top_k);
    }
    // (7) gate + output projection (shared path, as `fa_indexer_prefill_with`, unless the fused tail applies).
    if !(mtp_tail() && gate_out_tail(fa, weights, buf, m)?) {
        fa_apply_gate_and_out(fa, weights, buf, m, gpu, true)?;
    }
    Ok(true)
}

/// Pool pointers and geometry of the MTP KV backing (every set of the pool shares them; only the block tables differ).
#[derive(Clone, Copy)]
pub(crate) struct DraftPools {
    pub k_mut: *mut u16,
    pub v_mut: *mut u16,
    pub k_ro: *const u16,
    pub v_ro: *const u16,
    pub idx_mut: *mut u16,
    pub pool_rows: i32,
    pub page: usize,
    pub max_ctx: usize,
}

impl DraftPools {
    pub(crate) fn of(slot: KvSlot<'_>, max_ctx: usize) -> Self {
        Self {
            k_mut: slot.k_mut, v_mut: slot.v_mut, k_ro: slot.k_ro, v_ro: slot.v_ro, idx_mut: slot.idx_mut,
            pool_rows: slot.pool_rows, page: slot.page, max_ctx,
        }
    }
}

/// `n` consecutive sessions with `m` rows each, rows `[row0, row0 + n * m)` of the call (session-major), sessions
/// `[s0, s0 + n)` of the call's session arrays. The N-row FA kernels take one `m` per call.
#[derive(Clone, Copy)]
pub(crate) struct DraftGroup {
    pub row0: usize,
    pub s0: usize,
    pub n: usize,
    pub m: usize,
}

/// FA positions of a batched draft call: every (group, range) of [`fa_mtp_rows_batched`] laid out `[3][nr]`, each
/// range starting on a 64 B boundary (16 i32), in the order that function walks them. The caller uploads them into
/// `RowsTmp::pos` before the call (at the start of the draft, with no kernel of the call queued yet).
pub(crate) fn draft_fa_positions(groups: &[DraftGroup], sess_pos: &[i32]) -> Vec<i32> {
    let row_cap = q4m_cb_row_cap();
    let mut pos_host: Vec<i32> = Vec::new();
    for g in groups {
        let sp = &sess_pos[g.s0..g.s0 + g.n];
        for (r0, nr) in kd1::q4m_rows_ranges(g.n * g.m, row_cap) {
            let flat: Vec<i32> = (r0..r0 + nr).map(|j| sp[j / g.m] + (j % g.m) as i32).collect();
            pos_host.extend_from_slice(&[flat.clone(), flat.clone(), flat].concat());
            pos_host.resize(pos_host.len().div_ceil(16) * 16, 0);
        }
    }
    pos_host
}

/// The FA layer of the batched MTP draft (WP4b): the R-row twin of [`fa_mtp_rows`] over N sessions, each row at its
/// own position `sess_pos[s] + t` on its own set's block table `sess_bt[s]` of the one shared MTP KV backing.
/// Input: `buf.scratch` = collapsed rows `[rows, hidden]` (f32, the caller hides the bf16 shadows). Output:
/// `buf.attn_out` `[rows, hidden]`. Row for row the kernels the trunk verify runs per row (KD-FA no-write glue +
/// `laiath_q4m_kv_idx_write_rows` K/V-only + `laiath_q4m_idx_attn_rows`), with the MTP block's Q5_K projections
/// (`laiath_qwen4moe_q5k_mrow` over R rows) and [`gate_out_tail`] over R rows. Any gate that the solo `fa_mtp_rows`
/// answers `Ok(false)` to bails here (no chain fallback). Counts every FFI call site in the `draft` tally kind.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_mtp_rows_batched(
    weights: &ModelWeights,
    layer: &LayerWeights,
    blk: usize,
    pools: DraftPools,
    groups: &[DraftGroup],
    sess_pos: &[i32],
    sess_bt: &[u64],
    rows: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    tmp: &mut RowsTmp,
    gpu: &laiath_kernels::gpu::GpuDevice,
) -> Result<()> {
    let fail = |why: &str| -> Result<()> { bail!("qwen4moe batched draft FA block {blk}: {why}") };
    let (Some(fa), Some(q4)) = (layer.fa.as_ref(), layer.qwen4moe.as_ref()) else {
        return fail("layer has no FA / qwen4moe weights");
    };
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        return fail("missing indexer weights");
    };
    if fa.attn_gate.is_some() || weights.hadamard.is_some() {
        return fail("separate attn_gate / Hadamard unsupported");
    }
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let hidden = weights.hidden_size;
    let rope_fa = weights.config.rope.fa;
    let (page, max_ctx) = (pools.page, pools.max_ctx);
    let q_row = kv.n_q_heads * head_dim;
    let o_dim = n_heads * head_dim;
    if page == 0 || page % KPOOL != 0 || n_kv * head_dim != KV_STRIDE as usize || q_row != o_dim
        || (head_dim, rope_fa.dim_count as usize) != kd1::FA_DECODE_GLUE_SHAPE
        || hidden % 256 != 0
    {
        return fail(&format!("shape page {page} n_kv {n_kv} head_dim {head_dim} hidden {hidden} unsupported"));
    }
    if let Some(why) = kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim, kv.top_k / KPOOL) {
        return fail(&format!("idx_attn_rows cannot serve max_ctx {max_ctx}: {why}"));
    }
    let (qg_dim, kv_dim) = (n_heads * head_dim * 2, n_kv * head_dim);
    if buf.fa_q_gate.len() < rows * qg_dim || buf.fa_k.len() < rows * kv_dim || buf.fa_v.len() < rows * kv_dim
        || buf.fa_q.len() < rows * q_row || buf.fa_gate.len() < rows * o_dim || buf.fa_out.len() < rows * o_dim
        || buf.scratch.len() < rows * hidden
    {
        return fail(&format!("an FA scratch buffer is too small for {rows} rows"));
    }
    let (Some(wq), Some(wk), Some(wv)) = (
        q5k(fa.attn_q_dtype, &fa.attn_q_kq_soa, buf.fa_q_gate.as_mut_ptr(), qg_dim),
        q5k(fa.attn_k_dtype, &fa.attn_k_kq_soa, buf.fa_k.as_mut_ptr(), kv_dim),
        q5k(fa.attn_v_dtype, &fa.attn_v_kq_soa, buf.fa_v.as_mut_ptr(), kv_dim),
    ) else {
        return fail("Q / K / V are not Q5_K SOA");
    };
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let row_cap = q4m_cb_row_cap();

    // Row ranges of every group (C-CAP) and the call scratch of the fused indexer + sparse FA.
    let ranges: Vec<Vec<(usize, usize)>> =
        groups.iter().map(|g| kd1::q4m_rows_ranges(g.n * g.m, row_cap)).collect();
    let range_rows = ranges.iter().flatten().map(|r| r.1).max().unwrap_or(1);
    let pos_max = groups
        .iter()
        .flat_map(|g| (g.s0..g.s0 + g.n).map(move |s| (s, g.m)))
        .map(|(s, m)| sess_pos[s] as usize + m - 1)
        .max()
        .unwrap_or(0);
    // Grow-only call scratch (kept across calls): the stride is this call's, the buffer is sized for the MTP KV
    // max_ctx so it does not regrow as the positions advance; the tickets are zeroed once at allocation.
    let (stride, _, ctr_n) = kd1::q4m_idx_attn_rows_scratch(range_rows, pos_max + 1);
    let sc_cap = kd1::q4m_idx_attn_rows_scratch(range_rows, max_ctx.max(pos_max + 1)).1;
    RowsTmp::grow(&mut tmp.ia_scr, gpu, sc_cap, false)?;
    RowsTmp::grow(&mut tmp.ia_ctr, gpu, ctr_n, true)?;
    // Every range's positions, laid out by [`draft_fa_positions`] and uploaded by the caller before the first kernel.
    let pos_n: usize = ranges.iter().flatten().map(|&(_, nr)| (3 * nr).div_ceil(16) * 16).sum();
    let pos_buf = match tmp.pos.as_ref() {
        Some(b) if b.len() >= pos_n => b,
        _ => return fail("RowsTmp::pos not uploaded for this call"),
    };
    let (scr_p, ctr_p) = (RowsTmp::get(&tmp.ia_scr).as_mut_ptr(), RowsTmp::get(&tmp.ia_ctr).as_mut_ptr());
    let mut pos_off = 0usize;

    // (2) Q+gate / K / V of every row, Q5_K SOA, launches of at most Q5K_MROW_M_MAX rows.
    q5k_mrow_rows("draft FA q5k_mrow q/k/v", [wq, wk, wv], buf.scratch.as_ptr(), rows, hidden)?;
    for _ in 0..rows.div_ceil(kd1::q4m_cap(Q5K_MROW_M_MAX, kd1::dgpu_caps::Q5K_MROW_M_MAX)) {
        tally_draft();
    }
    {
        use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
        FA_Q_BF16.with(|c| c.set(false));
        FA_OUT_BF16.with(|c| c.set(false));
    }
    for (g, rs) in groups.iter().zip(ranges.iter()) {
        let sp = &sess_pos[g.s0..g.s0 + g.n];
        let sb = &sess_bt[g.s0..g.s0 + g.n];
        for &(r0, nr) in rs {
            let gr = g.row0 + r0;
            // Positions of this range's rows, laid out [3][nr] (uploaded above).
            let pos_ptr = unsafe { pos_buf.as_ptr().add(pos_off) };
            pos_off += (3 * nr).div_ceil(16) * 16;
            // (3) split + norm/RoPE Q, K (null pools: the K/V write is the next call).
            check_rc("fa_verify_glue", unsafe {
                kd1::laiath_qwen4moe_fa_verify_glue(
                    nr as i32, buf.fa_q_gate.as_ptr().add(gr * qg_dim), buf.fa_q.as_mut_ptr().add(gr * q_row),
                    buf.fa_gate.as_mut_ptr().add(gr * o_dim), buf.fa_k.as_mut_ptr().add(gr * kv_dim),
                    buf.fa_v.as_ptr().add(gr * kv_dim), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(), pos_ptr,
                    buf.mrope_section.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(), 0, 0, 0, 0,
                    n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32, rope_fa.theta_base, 1e-6)
            })?;
            tally_draft();
            check_rc("q4m kv_idx_write_rows", unsafe {
                kd1::laiath_q4m_kv_idx_write_rows(
                    pools.k_mut, pools.v_mut, std::ptr::null_mut(), sb, sp, g.m as i32, r0 as i32, nr as i32, n_blocks,
                    page_i, KV_STRIDE, KV_STRIDE, buf.fa_k.as_ptr().add(gr * kv_dim), buf.fa_v.as_ptr().add(gr * kv_dim),
                    std::ptr::null())
            })?;
            tally_draft();
            // (4)-(5) indexer group + sparse FA of the range's rows in one call.
            let rc = unsafe {
                kd1::laiath_q4m_idx_attn_rows(
                    buf.scratch.as_ptr().add(gr * hidden), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
                    iq_norm.as_ptr(), ik_norm.as_ptr(), pools.idx_mut, sb, sp, g.m as i32, r0 as i32, nr as i32,
                    n_blocks, page_i, buf.fa_q.as_ptr().add(gr * q_row), pools.k_ro, pools.v_ro, KV_STRIDE,
                    pools.pool_rows, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32, IDX_N_ROT, freq_base,
                    IDX_EPS, scale, buf.fa_out.as_mut_ptr().add(gr * q_row), scr_p, stride as i32, ctr_p)
            };
            if rc != 0 {
                bail!("qwen4moe batched draft block {blk}: idx_attn_rows failed rc={rc} (rows {gr}..{}, m {}, page {page})", gr + nr, g.m);
            }
            tally_draft();
        }
    }
    for g in groups {
        for s in g.s0..g.s0 + g.n {
            for t in 0..g.m {
                qwen4moe_kv::note_query(sess_pos[s] as usize + t + 1, kv.top_k);
            }
        }
    }
    // (7) gate + output projection of all rows (the fused tail; the solo path's other arm is not taken here).
    if !gate_out_tail(fa, weights, buf, rows)? {
        return fail(&format!("gate_out_tail does not apply at {rows} rows (no chain fallback)"));
    }
    tally_draft();
    Ok(())
}

/// `LAIATH_Q4M_MTP_TAIL` (read once; default on, `0` disables): see [`gate_out_tail`].
fn mtp_tail() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_MTP_TAIL").map_or(true, |v| v != "0"))
}

/// Gate + output projection of the m-row draft (m = 1..=`multi_m_dispatch_cap()`), a copy of the arm the shared
/// `fa_apply_gate_and_out_qwen` (attention_qwen.rs) takes for block 40 (no separate attn_gate, no Hadamard, grain 0,
/// no Tier A K-quant bf16io o_proj, a bf16-in attn_output kernel): there `laiath_esimd_sigmoid` (gate in place) +
/// `laiath_esimd_mul` (fa_out in place) + `laiath_esimd_f32_to_bf16_copy` (fa_out -> gate_bf16) feed
/// `quant_matvec_bf16in_kq_m` at m >= 2 and the per-row `quant_matvec_bf16in` loop at m = 1 (or when the m-row call
/// refuses). Here `laiath_esimd_sigmoid_mul_bf16out` writes the same gate_bf16 bytes in one launch (its bit contract:
/// same per-element expressions, same 64-element chunks; r2r_qwen4moe_fa_tail_sigmoid_mul_bf16out), then the same
/// projection calls. The trunk verify's `qwen4moe_attn::fa_gate_out_verify_bf16in` does the same for m >= 2.
/// `fa_gate` / `fa_out` keep their pre-gate values (no reader after this point). `Ok(false)`: nothing launched.
fn gate_out_tail(fa: &crate::model::weights::FaWeights, weights: &ModelWeights, buf: &mut ScratchBuffers, m: usize) -> Result<bool> {
    use crate::model::utils::{
        has_bf16_matvec_input, has_kquant_bf16io, iq_grain_for, multi_m_dispatch_cap, quant_matvec_bf16in,
        quant_matvec_bf16in_kq_m,
    };
    let (hidden, o_dim) = (weights.hidden_size, weights.n_heads * weights.head_dim);
    let gate_ok = buf.gate_bf16.as_ref().is_some_and(|b| b.len() >= m * o_dim);
    let tier_a = has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa) && buf.attn_out_bf16.is_some() && gate_ok;
    let enable_mm = std::env::var("LAIATH_MULTI_M_GEMV").ok().as_deref() != Some("0");
    if fa.attn_gate.is_some() || weights.hadamard.is_some()
        || iq_grain_for(weights.config.arch_tag()) != 0
        || !(1..=multi_m_dispatch_cap()).contains(&m)
        || tier_a
        || !has_bf16_matvec_input(fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa)
        || !gate_ok
        || (m * o_dim) % 64 != 0
        || buf.fa_gate.len() < m * o_dim || buf.fa_out.len() < m * o_dim || buf.attn_out.len() < m * hidden
    {
        return Ok(false);
    }
    // The shared path consumes the m = 1 SDP gate flag on every call (it is never set on this path).
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let gate_bf16 = buf.gate_bf16.as_ref().expect("checked").as_mut_ptr();
    check_rc("draft FA gate sigmoid-mul bf16out", unsafe {
        laiath_kernels::elementwise_q4_0::laiath_esimd_sigmoid_mul_bf16out(
            buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), gate_bf16, (m * o_dim) as i32)
    })?;
    let mm_rc = if fa.attn_output_kq_soa.is_some() && enable_mm && m >= 2 {
        unsafe {
            quant_matvec_bf16in_kq_m(
                fa.attn_output_dtype, &fa.attn_output_kq_soa, gate_bf16 as *const u16, buf.attn_out.as_mut_ptr(),
                hidden as i32, o_dim as i32, m as i32)
        }
    } else {
        -1
    };
    if mm_rc != 0 {
        for t in 0..m {
            check_rc("draft FA attn_output bf16in GEMV", unsafe {
                quant_matvec_bf16in(
                    fa.attn_output_dtype, fa.attn_output.as_ptr(), &fa.attn_output_soa, &fa.attn_output_kq_soa,
                    gate_bf16.add(t * o_dim) as *const u16, buf.attn_out.as_mut_ptr().add(t * hidden), hidden as i32,
                    o_dim as i32)
            })?;
        }
    }
    Ok(true)
}
