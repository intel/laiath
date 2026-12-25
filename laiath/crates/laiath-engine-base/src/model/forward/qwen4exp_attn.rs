// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp full-attention layer with the lightning indexer, one decoded position (WP5c2, plan C-ATTN).
//!
//! Order per step: qwen35 q/k/v projection + norm + RoPE, K/V write into the paged bf16 pool,
//! indexer q/k projection (K4, BF16 matvec), K6 kwrite/pool, q_prep, score, select, sparse FA,
//! then gate + output projection. No dense fallback (DA-5): a missing capability bails.

#![cfg(feature = "sycl")]

use anyhow::{bail, ensure, Result};
use laiath_kernels::gpu::{DeviceBuffer, DeviceView, GpuDevice, HostBuffer};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::qwen4exp_indexer as k6;
use laiath_kernels::qwen4moe::{self as kd1, fa_prefill_dense_rows, fa_prefill_mask_words};

use crate::model::arch::qwen4exp_kv::{self, attn_scratch_sizes, KPOOL, N_Q_HEADS, TOP_K};
use crate::model::bf16_act;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{FaWeights, ModelWeights};

use super::qwen::layer_dispatch::{fa_apply_gate_and_out, fa_forward_kv_only};

/// Indexer q width (4 heads x 128) and index-key width.
const IDX_Q_DIM: usize = 512;
const IDX_K_DIM: usize = 128;
/// BF16 GGUF dtype id (`quant_matvec(30, ..)`, K4).
const DTYPE_BF16: u32 = 30;
/// K6 caller constants (KD/K6): rotated dims, eps, KV heads, kv row stride.
const IDX_N_ROT: i32 = 64;
const IDX_EPS: f32 = 1e-6;
const SPARSE_N_KV: i32 = 2;
const KV_STRIDE: i32 = 512;
/// Slots of the m-row positions ring (see `FaRowsStage::positions`): one more than the ring writes between
/// two drained points (`K_MAX`; the ring advances only on a new `(pos0, m)` key).
pub(crate) const POS_RING: usize = crate::model::mtp_qwen4moe_policy::K_MAX + 1;
/// Test counter of ring writes (one per distinct consecutive `(pos0, m)` key).
#[cfg(test)]
pub(crate) static POS_RING_WRITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Device scratch of the indexer + sparse FA path (decode, m = 1).
pub struct Qwen4ExpAttnScratch {
    /// Indexer q `[4, 128]` f32.
    pub q: DeviceBuffer<f32>,
    /// Indexer raw k `[128]` f32.
    pub k_raw: DeviceBuffer<f32>,
    /// Pooled-group scores, `ld_s` f32.
    pub scores: DeviceBuffer<f32>,
    /// Selected-cell list, `ld_sel` i32.
    pub sel: DeviceBuffer<i32>,
    pub part_acc: DeviceBuffer<f32>,
    pub part_ml: DeviceBuffer<f32>,
    pub max_ctx: usize,
    pub ld_s: usize,
    pub ld_sel: usize,
    /// m-row scratch of `fa_indexer_prefill` (WP6b); decode never touches it.
    pub pf: Option<Qwen4ExpAttnPrefillScratch>,
    /// m-row staging of the verify rows path (`fa_indexer_rows_m`); decode and prefill never touch it.
    pub rows: Option<FaRowsStage>,
}

/// Device staging of [`fa_indexer_rows_m`] for up to `m_cap` verify rows at context `max_ctx`. Bytes at m_cap 5:
/// ~0.72 MB rows + 4.06 MB split-K partials + 0.04 MB sel + `5 * max_ctx` B scores (6.2 MB in all at 256K ctx);
/// allocated at the first MTP verify and counted in the fixed C-MRESERVE work margin (`Q4E_MTP_WORK_BYTES`).
pub struct FaRowsStage {
    /// `[m_cap, hidden]` input rows after the decode bf16 shadow round trip, and the bf16 shadow itself.
    x: DeviceBuffer<f32>,
    xb: DeviceBuffer<u16>,
    /// `[m_cap, 2 * q_dim]` interleaved q + gate projection, then `[m_cap, q_dim]` q / gate after the split.
    qg: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    /// `[m_cap, kv_dim]` raw k (then normed + roped) and v.
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    /// `[m_cap, q_dim]` sparse FA output, gated in place.
    out: DeviceBuffer<f32>,
    /// Indexer q `[m_cap, 512]` and raw k `[m_cap, 128]`.
    iq: DeviceBuffer<f32>,
    ik: DeviceBuffer<f32>,
    /// `[m_cap, ld_s]` scores, `[m_cap, ld_sel]` selected cells, sparse FA split-K partials.
    scores: DeviceBuffer<f32>,
    sel: DeviceBuffer<i32>,
    part_acc: DeviceBuffer<f32>,
    part_ml: DeviceBuffer<f32>,
    /// Device ring of `POS_RING` slots of `3 * m_cap` M-RoPE positions (axis-major, `slot[a * m + t]`).
    /// Ring reuse-safety (RT-296, DA-81): the ring advances only when `(pos0, m)` differs from `pos_key`, the key
    /// of the current slot; a key hit reads the current slot, whose device bytes are that key's positions (it is
    /// the last slot written, queue-ordered). Ring writes between two drained points: verify = 1 per verify call
    /// (all FA layers of one call share `(pos0, m)`; the call ends with the blocking argmax readback); head = at
    /// most K_MAX per round (one batch call + k - 1 chain calls at distinct pos0, k <= K_MAX; the round ends with
    /// a blocking readback). A slot is rewritten POS_RING = K_MAX + 1 writes later, so any K_MAX + 1 consecutive
    /// writes contain a drained point after the first, which retired that write's copy and every kernel that read
    /// its slot: the pinned rewrite and the new copy are WAR-safe with no host wait here.
    positions: DeviceBuffer<i32>,
    pos_host: HostBuffer,
    pos_slot: usize,
    /// Key `(pos0, m)` of the positions the current slot holds; None until the first write and while a write is in flight.
    pos_key: Option<(usize, usize)>,
    m_cap: usize,
    hidden: usize,
    q_dim: usize,
    kv_dim: usize,
}

impl FaRowsStage {
    fn alloc(gpu: &GpuDevice, base: &Qwen4ExpAttnScratch, m_cap: usize, hidden: usize, q_dim: usize, kv_dim: usize) -> Result<Self> {
        let (pa, pm) = k6::sparse_fa_scratch_floats(m_cap, N_Q_HEADS, TOP_K / KPOOL);
        Ok(Self {
            x: gpu.alloc::<f32>(m_cap * hidden)?,
            xb: gpu.alloc::<u16>(m_cap * hidden)?,
            qg: gpu.alloc::<f32>(m_cap * 2 * q_dim)?,
            q: gpu.alloc::<f32>(m_cap * q_dim)?,
            gate: gpu.alloc::<f32>(m_cap * q_dim)?,
            k: gpu.alloc::<f32>(m_cap * kv_dim)?,
            v: gpu.alloc::<f32>(m_cap * kv_dim)?,
            out: gpu.alloc::<f32>(m_cap * q_dim)?,
            iq: gpu.alloc::<f32>(m_cap * IDX_Q_DIM)?,
            ik: gpu.alloc::<f32>(m_cap * IDX_K_DIM)?,
            scores: gpu.alloc::<f32>(m_cap * base.ld_s)?,
            sel: gpu.alloc::<i32>(m_cap * base.ld_sel)?,
            part_acc: gpu.alloc::<f32>(pa)?,
            part_ml: gpu.alloc::<f32>(pm)?,
            positions: gpu.alloc::<i32>(POS_RING * 3 * m_cap)?,
            pos_host: HostBuffer::new(POS_RING * 3 * m_cap * std::mem::size_of::<i32>())?,
            pos_slot: POS_RING - 1,
            pos_key: None,
            m_cap,
            hidden,
            q_dim,
            kv_dim,
        })
    }
}

/// Device scratch of `fa_indexer_prefill`, sized for `rows` rows (= `idx_prefill_rows`, capped at m).
pub struct Qwen4ExpAttnPrefillScratch {
    /// Indexer q `[rows, 512]` f32 (all prompt rows of the chunk).
    pub q: DeviceBuffer<f32>,
    /// Indexer raw k `[rows, 128]` f32.
    pub k_raw: DeviceBuffer<f32>,
    /// `[sub_rows, ld_s]` f32 (one sub-batch).
    pub scores: DeviceBuffer<f32>,
    /// `[sub_rows, ld_sel]` i32.
    pub sel: DeviceBuffer<i32>,
    /// `[sub_rows, ld_mask]` u32 prefill group mask (one sub-batch).
    pub mask: DeviceBuffer<u32>,
    /// Chunk rows held by `q` / `k_raw`.
    pub m_cap: usize,
    /// Sub-batch rows held by `scores` / `sel` / `mask`.
    pub sub_rows: usize,
    /// Mask words per row: `fa_prefill_mask_words(max_ctx)`.
    pub ld_mask: usize,
}

impl Qwen4ExpAttnPrefillScratch {
    fn alloc(gpu: &GpuDevice, base: &Qwen4ExpAttnScratch, m_cap: usize, sub_rows: usize) -> Result<Self> {
        let ld_mask = fa_prefill_mask_words(base.max_ctx);
        Ok(Self {
            q: gpu.alloc::<f32>(m_cap * IDX_Q_DIM)?,
            k_raw: gpu.alloc::<f32>(m_cap * IDX_K_DIM)?,
            scores: gpu.alloc::<f32>(sub_rows * base.ld_s)?,
            sel: gpu.alloc::<i32>(sub_rows * base.ld_sel)?,
            mask: gpu.alloc::<u32>(sub_rows * ld_mask)?,
            m_cap,
            sub_rows,
            ld_mask,
        })
    }
}

/// Sub-batch scratch budget in bytes: `LAIATH_QWEN4EXP_IDX_SCRATCH_MB` (default 64 MiB).
pub(crate) fn idx_scratch_budget_bytes() -> usize {
    let mb = std::env::var("LAIATH_QWEN4EXP_IDX_SCRATCH_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(64);
    mb << 20
}

impl Qwen4ExpAttnScratch {
    fn alloc(gpu: &GpuDevice, max_ctx: usize) -> Result<Self> {
        let sz = attn_scratch_sizes(max_ctx);
        Ok(Self {
            q: gpu.alloc::<f32>(IDX_Q_DIM)?,
            k_raw: gpu.alloc::<f32>(IDX_K_DIM)?,
            scores: gpu.alloc::<f32>(sz.ld_s)?,
            sel: gpu.alloc::<i32>(sz.ld_sel)?,
            part_acc: gpu.alloc::<f32>(sz.part_acc)?,
            part_ml: gpu.alloc::<f32>(sz.part_ml)?,
            max_ctx,
            ld_s: sz.ld_s,
            ld_sel: sz.ld_sel,
            pf: None,
            rows: None,
        })
    }

    /// Allocate on first use; re-allocate when `max_ctx` grows.
    pub fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, max_ctx: usize) -> Result<()> {
        if slot.as_ref().is_some_and(|s| s.max_ctx >= max_ctx) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, max_ctx)?);
        Ok(())
    }
}

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp {op} failed rc={rc}");
    }
    Ok(())
}

/// C-FA-TARGET: the weights and KV pointers one FA-layer step reads. `trunk` is the trunk layer's own
/// (what `fa_indexer_decode` used to read inline); another owner of an FA layer (the MTP head) builds its own.
pub(crate) struct Q4eFaTarget<'a> {
    pub weights: &'a ModelWeights,
    pub layer_idx: usize,
    pub fa: &'a FaWeights,
    pub iq_w: &'a DeviceView<u8>,
    pub ik_w: &'a DeviceView<u8>,
    pub iq_norm: &'a DeviceView<f32>,
    pub ik_norm: &'a DeviceView<f32>,
    pub bt: *const i32,
    pub k_mut: *mut u16,
    pub v_mut: *mut u16,
    pub k_ro: *const u16,
    pub v_ro: *const u16,
    /// K/V rows addressable from `k_ro` / `v_ro` (`min(k.len, v.len) / KV_STRIDE`), read by the prefill FA core.
    pub pool_rows: i32,
    pub idx_mut: *mut u16,
    pub idx_ro: *const u16,
}

impl<'a> Q4eFaTarget<'a> {
    pub(crate) fn trunk(weights: &'a ModelWeights, gc: &GpuSessionCache, layer_idx: usize) -> Result<Self> {
        let layer = &weights.layers[layer_idx];
        let Some(fa) = layer.fa.as_ref() else {
            bail!("qwen4exp layer {layer_idx}: FA layer without FaWeights");
        };
        let Some(q4) = layer.qwen4exp.as_ref() else {
            bail!("qwen4exp layer {layer_idx}: no qwen4exp layer weights");
        };
        let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
            (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
        else {
            bail!("qwen4exp layer {layer_idx}: missing indexer weights on an FA layer");
        };
        if gc.page_size == 0 {
            bail!("qwen4exp layer {layer_idx}: paged KV required (page_size == 0), no dense fallback");
        }
        if gc.page_size % KPOOL != 0 {
            bail!("qwen4exp layer {layer_idx}: page_size {} is not a multiple of {KPOOL}", gc.page_size);
        }
        let fa_idx = gc.sub_idx(layer_idx);
        let Some(backing) = gc.fa_backing.as_ref() else {
            bail!("qwen4exp layer {layer_idx}: no shared KV backing");
        };
        if backing.idx.is_empty() {
            bail!("qwen4exp layer {layer_idx}: KV backing has no index pool");
        }
        let Some(bts) = gc.fa_block_tables_dev.as_ref() else {
            bail!("qwen4exp layer {layer_idx}: fa_block_tables_dev not set");
        };
        Ok(Self {
            weights,
            layer_idx,
            fa,
            iq_w,
            ik_w,
            iq_norm,
            ik_norm,
            bt: bts[fa_idx].as_ptr(),
            k_mut: backing.k_mut_ptr(fa_idx),
            v_mut: backing.v_mut_ptr(fa_idx),
            k_ro: backing.k_ptr(fa_idx),
            v_ro: backing.v_ptr(fa_idx),
            pool_rows: (backing.k[fa_idx].len().min(backing.v[fa_idx].len()) / KV_STRIDE as usize) as i32,
            idx_mut: backing.idx_mut_ptr(fa_idx),
            idx_ro: backing.idx_ptr(fa_idx),
        })
    }
}

/// One FA-layer step at position `pos` (see module doc). Input: `buf.scratch` = normed (hc-down)
/// hidden, `buf.positions` set. Output: `buf.attn_out` (and `attn_out_bf16` when the returned
/// `tier_a` is true; the caller syncs it otherwise, as the qwen35 decode FA arm does).
pub(crate) fn fa_indexer_decode(
    weights: &ModelWeights,
    layer_idx: usize,
    pos: usize,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
) -> Result<bool> {
    let target = Q4eFaTarget::trunk(weights, gc, layer_idx)?;
    fa_indexer_decode_on(&target, pos, max_ctx, buf, gpu, gc)
}

/// The body of [`fa_indexer_decode`] on an explicit target (same launches, same order).
pub(crate) fn fa_indexer_decode_on(
    target: &Q4eFaTarget<'_>,
    pos: usize,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
) -> Result<bool> {
    let weights = target.weights;
    let layer_idx = target.layer_idx;
    let fa = target.fa;
    let (iq_w, ik_w, iq_norm, ik_norm) = (target.iq_w, target.ik_w, target.iq_norm, target.ik_norm);
    let page = gc.page_size;
    if pos >= max_ctx {
        bail!("qwen4exp layer {layer_idx}: pos {pos} >= max_ctx {max_ctx}");
    }
    let (bt, k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro) =
        (target.bt, target.k_mut, target.v_mut, target.k_ro, target.v_ro, target.idx_mut, target.idx_ro);

    let hidden = weights.hidden_size;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let pos_i = pos as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    // (1) the q/k/v projections and K4 read f32 `scratch`; bf16 shadow is canonical when present.
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden);

    // (2) q/k/v + norm + RoPE.
    fa_forward_kv_only(fa, weights, buf, 1, gpu)?;

    // (3) K/V into the paged bf16 pool (per-layer pool pre-offset, fa_rank 0).
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged(k_mut, bt, 0, n_blocks, page_i, pos_i, KV_STRIDE, buf.fa_k.as_ptr())
    };
    check_rc("K write", rc)?;
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged(v_mut, bt, 0, n_blocks, page_i, pos_i, KV_STRIDE, buf.fa_v.as_ptr())
    };
    check_rc("V write", rc)?;

    Qwen4ExpAttnScratch::ensure(&mut buf.qwen4exp_attn, gpu, max_ctx)?;
    let s = buf.qwen4exp_attn.as_ref().expect("qwen4exp_attn ensured");

    // (4) K4: indexer q (512 x 2560) and k (128 x 2560), BF16 weights, from `buf.scratch`.
    let rc = unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_BF16, iq_w.as_ptr(), &None, buf.scratch.as_ptr(), s.q.as_mut_ptr(),
            IDX_Q_DIM as i32, hidden as i32)
    };
    check_rc("indexer q matvec", rc)?;
    let rc = unsafe {
        crate::model::utils::quant_matvec(
            DTYPE_BF16, ik_w.as_ptr(), &None, buf.scratch.as_ptr(), s.k_raw.as_mut_ptr(),
            IDX_K_DIM as i32, hidden as i32)
    };
    check_rc("indexer k matvec", rc)?;

    // (5) K6.
    let rc = unsafe {
        k6::laiath_qwen4exp_idx_kwrite_pool_m(
            idx_mut, bt, 0, n_blocks, page_i, pos_i, 1, s.k_raw.as_ptr(), ik_norm.as_ptr(),
            IDX_N_ROT, freq_base, IDX_EPS)
    };
    check_rc("idx_kwrite_pool", rc)?;
    let rc = unsafe {
        k6::laiath_qwen4exp_idx_q_prep_m(s.q.as_mut_ptr(), iq_norm.as_ptr(), pos_i, 1, IDX_N_ROT, freq_base, IDX_EPS)
    };
    check_rc("idx_q_prep", rc)?;
    let rc = unsafe {
        k6::laiath_qwen4exp_idx_score_m(
            s.q.as_ptr(), idx_ro, bt, 0, n_blocks, page_i, pos_i, 1, s.scores.as_mut_ptr(), s.ld_s as i32)
    };
    check_rc("idx_score", rc)?;
    let top_g = (TOP_K / KPOOL) as i32;
    let rc = unsafe {
        k6::laiath_qwen4exp_idx_select_m(
            s.scores.as_ptr(), s.ld_s as i32, pos_i, 1, top_g, s.sel.as_mut_ptr(), s.ld_sel as i32)
    };
    check_rc("idx_select", rc)?;
    let rc = unsafe {
        k6::laiath_qwen4exp_sparse_fa_m(
            buf.fa_q.as_ptr(), k_ro, v_ro, bt, 0, n_blocks, page_i, KV_STRIDE,
            s.sel.as_ptr(), s.ld_sel as i32, pos_i, 1, top_g, N_Q_HEADS as i32, SPARSE_N_KV, 1.0 / 16.0,
            buf.fa_out.as_mut_ptr(), s.part_acc.as_mut_ptr(), s.part_ml.as_mut_ptr())
    };
    check_rc("sparse_fa", rc)?;

    // (6) C-LOG once the pooled-group count exceeds top_k / KPOOL.
    qwen4exp_kv::note_query(pos + 1, TOP_K);

    // (7) gate + output projection; always propagate the f32 attn_out (the caller cannot tell the bf16 steady state here).
    fa_apply_gate_and_out(fa, weights, buf, 1, gpu, true)
}

/// Verify rows (S1q2a, plan 11d D-MIXER): `m` rows at `[pos0, pos0 + m)` as `m` decode steps. Per row the
/// decode FA site itself (`fa_indexer_decode_on`, reuse; no prefill kernel): positions written as decode does
/// (`forward/qwen4exp.rs:218`), the row copied into `buf.scratch`, the same bf16 syncs. `rows_in` / `rows_out`
/// are device `[m, hidden]` f32. Row r's K/V/index key are written before row r's score (rows < r visible).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_rows(
    target: &Q4eFaTarget<'_>,
    pos0: usize,
    m: usize,
    rows_in: *const f32,
    rows_out: *mut f32,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
) -> Result<()> {
    fa_indexer_rows_tap(target, pos0, m, rows_in, rows_out, max_ctx, buf, gpu, gc, |_, _, _| Ok(()))
}

/// IQ weight on the AOS route: the decode body runs it through `quant_matvec` (the m = 1 IQ GEMV), and
/// `proj_rows` (`laiath_dequant_matvec_iq_m`, KD2) gives every row the same bits.
fn iq_aos(dtype: u32, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>, kq: &Option<crate::model::weights::KQuantSoa>) -> bool {
    matches!(dtype, 20 | 21 | 23) && soa.is_none() && kq.is_none()
}

/// True when [`fa_indexer_rows_m`] reproduces the decode body (`fa_indexer_decode_on` at seq_len 1) for this
/// target: no Hadamard rotation, no separate attn_gate (qwen interleaved q + gate), the fused-norm-RoPE shape
/// (head_dim 256, n_rot 64, 24 / 2 heads), q / k / v on the f32-input decode route (`use_bf16in` false; then
/// every projection is the m = 1 `decode_matvec_f32` call and no fused K/V pair exists), and one of two arms:
/// head (BF16 q/k/v/o without SOA, m in 1..=VERIFY_M_MAX) or trunk (IQ AOS output projection, m in
/// 2..=VERIFY_M_MAX). No env selects the route: it is a pure function of the target's weights and m.
pub(crate) fn fa_rows_m_ok(target: &Q4eFaTarget<'_>, m: usize, buf: &ScratchBuffers) -> bool {
    use crate::model::utils::has_bf16_matvec_input;
    let (w, fa) = (target.weights, target.fa);
    let use_bf16in = buf.scratch_bf16.is_some()
        && has_bf16_matvec_input(fa.attn_q_dtype, &fa.attn_q_soa, &fa.attn_q_kq_soa)
        && has_bf16_matvec_input(fa.attn_k_dtype, &fa.attn_k_soa, &fa.attn_k_kq_soa)
        && has_bf16_matvec_input(fa.attn_v_dtype, &fa.attn_v_soa, &fa.attn_v_kq_soa);
    let m_max = super::qwen4exp_verify::VERIFY_M_MAX;
    // Head arm (WP-S1q26a): BF16 q/k/v/o without SOA, m = 1..=VERIFY_M_MAX; trunk arm: IQ AOS output, m >= 2
    // (the m = 1 trunk is the decode body itself).
    let bf16_plain = |dt: u32, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>, kq: &Option<crate::model::weights::KQuantSoa>| {
        dt == DTYPE_BF16 && soa.is_none() && kq.is_none()
    };
    let head_arm = (1..=m_max).contains(&m)
        && bf16_plain(fa.attn_q_dtype, &fa.attn_q_soa, &fa.attn_q_kq_soa)
        && bf16_plain(fa.attn_k_dtype, &fa.attn_k_soa, &fa.attn_k_kq_soa)
        && bf16_plain(fa.attn_v_dtype, &fa.attn_v_soa, &fa.attn_v_kq_soa)
        && bf16_plain(fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa);
    let trunk_arm = (2..=m_max).contains(&m) && iq_aos(fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa);
    (head_arm || trunk_arm)
        && fa.attn_gate.is_none()
        && w.hadamard.is_none()
        && w.head_dim == k6::SPARSE_FA_HEAD_DIM
        && w.n_heads == N_Q_HEADS
        && w.n_kv_heads * w.head_dim == KV_STRIDE as usize
        && w.config.rope.fa.dim_count == 64
        && !use_bf16in
}

/// One q / k / v projection of the m rows as the decode body makes it at seq_len 1: an IQ (AOS) weight as one
/// m-row launch (`proj_rows`), any other dtype as the decode `decode_matvec_f32` call once per row.
#[allow(clippy::too_many_arguments)]
unsafe fn fa_proj_rows(
    gpu: &GpuDevice,
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq: &Option<crate::model::weights::KQuantSoa>,
    x: *const f32,
    y: *mut f32,
    m: usize,
    nrows: usize,
    ncols: usize,
) -> Result<()> {
    if iq_aos(dtype, soa, kq) || (dtype == DTYPE_BF16 && soa.is_none() && kq.is_none()) {
        // BF16 (the head): `proj_rows(30)` = `bf16w_matvec_f32io_m`, the decode `quant_matvec(30)` at m rows.
        return unsafe {
            super::qwen4exp_rows::proj_rows(gpu, dtype, packed, &None, &None, x, y, m as i32, nrows as i32, ncols as i32)
        };
    }
    for r in 0..m {
        let (xr, yr) = unsafe { (x.add(r * ncols), y.add(r * nrows)) };
        let rc = unsafe {
            if kq.is_some() {
                crate::model::utils::quant_matvec_batched_soa_kq(dtype, packed, soa, kq, xr, yr, 1, nrows as i32, ncols as i32, gpu)
            } else {
                crate::model::utils::quant_matvec(dtype, packed, soa, xr, yr, nrows as i32, ncols as i32)
            }
        };
        check_rc("fa rows per-row projection", rc)?;
    }
    Ok(())
}

/// Verify rows as ONE pass over the m rows (perf K2): each row bitwise equal to the decode FA site
/// (`fa_indexer_decode_on`) run once per row in row order, see [`fa_rows_m_ok`] for when it applies.
/// - input rows take the decode bf16 shadow round trip (`sync_to_bf16` + `sync_from_bf16`) when the shadow exists;
/// - q / k / v, output and the BF16 indexer q / k projections run as m-row GEMVs (KD2: per-row bits of the
///   m = 1 decode GEMV; non-IQ q / k / v run the decode call per row);
/// - split, fused norm + RoPE, K/V write, sigmoid and mul are per-element / per-(row, head) kernels launched
///   once with m rows (same work-item body as at m = 1); positions go through the pinned ring (no host wait);
/// - the K6 chain (index write + pool, q prep, score, select, sparse FA) runs once for all m rows: every K6
///   kernel computes each row in its own work-items with the m = 1 arithmetic ("a token's output does not
///   depend on m", `esimd_attention_qwen4exp_indexer.cpp`), and causality holds because row r reads only
///   pooled groups whose last member is <= pos0 + r and cells <= pos0 + r (later rows' writes land past them),
///   exactly as `fa_indexer_prefill` relies on; the rows share the K/V and index reads in one launch.
/// `tap(r, buf, sel_r)` gets row r's selected-cell list.
#[allow(clippy::too_many_arguments)]
fn fa_indexer_rows_m(
    target: &Q4eFaTarget<'_>,
    pos0: usize,
    m: usize,
    rows_in: *const f32,
    rows_out: *mut f32,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
    tap: &mut impl FnMut(usize, &ScratchBuffers, *const i32) -> Result<()>,
) -> Result<()> {
    let weights = target.weights;
    let layer_idx = target.layer_idx;
    let fa = target.fa;
    let page = gc.page_size;
    if pos0 + m > max_ctx {
        bail!("qwen4exp layer {layer_idx}: rows [{pos0}, {}) exceed max_ctx {max_ctx}", pos0 + m);
    }
    let hidden = weights.hidden_size;
    let (n_heads, head_dim, n_kv) = (weights.n_heads, weights.head_dim, weights.n_kv_heads);
    let (q_dim, kv_dim) = (n_heads * head_dim, n_kv * head_dim);
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let (p0, m_i) = (pos0 as i32, m as i32);
    let rope_fa = weights.config.rope.fa;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;
    let shadow = buf.scratch_bf16.is_some();

    Qwen4ExpAttnScratch::ensure(&mut buf.qwen4exp_attn, gpu, max_ctx)?;
    let base = buf.qwen4exp_attn.as_mut().expect("qwen4exp_attn ensured");
    let (ld_s, ld_sel) = (base.ld_s, base.ld_sel);
    let m_cap = super::qwen4exp_verify::VERIFY_M_MAX;
    if !base.rows.as_ref().is_some_and(|s| s.m_cap >= m && s.hidden == hidden && s.q_dim == q_dim && s.kv_dim == kv_dim) {
        base.rows = None;
        base.rows = Some(FaRowsStage::alloc(gpu, base, m_cap, hidden, q_dim, kv_dim)?);
    }
    let s = base.rows.as_mut().expect("rows stage ensured");
    // Positions ring (reuse-safety argument at `FaRowsStage::positions`): the ring advances, fills the pinned slot
    // and queues the async copy only when `(pos0, m)` differs from the key of the current slot. The key is cleared
    // before the write and set after the copy is queued, so a failed copy never leaves a key naming an unwritten slot.
    if s.pos_key != Some((pos0, m)) {
        s.pos_key = None;
        s.pos_slot = (s.pos_slot + 1) % POS_RING;
        let slot_elems = 3 * s.m_cap;
        let mut pos = vec![0i32; 3 * m];
        for a in 0..3 {
            for t in 0..m {
                pos[a * m + t] = (pos0 + t) as i32;
            }
        }
        let pos_bytes = pos.len() * std::mem::size_of::<i32>();
        let slot_off = s.pos_slot * slot_elems;
        unsafe {
            s.pos_host.write(
                slot_off * std::mem::size_of::<i32>(),
                std::slice::from_raw_parts(pos.as_ptr() as *const u8, pos_bytes),
            );
        }
        s.pos_host.async_copy_to_device(
            unsafe { s.positions.as_mut_ptr().add(slot_off) } as *mut u8,
            slot_off * std::mem::size_of::<i32>(),
            pos_bytes,
        )?;
        s.pos_key = Some((pos0, m));
        #[cfg(test)]
        POS_RING_WRITES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    let s = base.rows.as_ref().expect("rows stage ensured");
    let pos_dev: *const i32 = unsafe { s.positions.as_ptr().add(s.pos_slot * 3 * s.m_cap) };
    let (bt, k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro) =
        (target.bt, target.k_mut, target.v_mut, target.k_ro, target.v_ro, target.idx_mut, target.idx_ro);

    unsafe {
        // (1) decode input: `buf.scratch` after the bf16 shadow round trip.
        let x: *const f32 = if shadow {
            let n = (m * hidden) as i32;
            check_rc("rows f32->bf16", elementwise::laiath_esimd_f32_to_bf16_copy(rows_in, s.xb.as_mut_ptr(), n))?;
            check_rc("rows bf16->f32", elementwise::laiath_esimd_bf16_to_f32_copy(s.xb.as_ptr(), s.x.as_mut_ptr(), n))?;
            s.x.as_ptr()
        } else {
            rows_in
        };

        // (2) q + gate / k / v projections, split, fused norm + RoPE (fa_forward_kv_only_qwen at seq_len 1).
        fa_proj_rows(gpu, fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa, x, s.qg.as_mut_ptr(), m, 2 * q_dim, hidden)?;
        check_rc("rows q/gate split", elementwise::laiath_interleaved_split(
            s.qg.as_ptr(), s.q.as_mut_ptr(), s.gate.as_mut_ptr(), (m * n_heads) as i32, head_dim as i32))?;
        fa_proj_rows(gpu, fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, &fa.attn_k_kq_soa, x, s.k.as_mut_ptr(), m, kv_dim, hidden)?;
        fa_proj_rows(gpu, fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, &fa.attn_v_kq_soa, x, s.v.as_mut_ptr(), m, kv_dim, hidden)?;
        let (n_rot, theta) = (rope_fa.dim_count as i32, rope_fa.theta_base);
        check_rc("rows q rms+rope", elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
            s.q.as_ptr(), fa.attn_q_norm.as_ptr(), pos_dev, buf.mrope_section.as_ptr(), s.q.as_mut_ptr(),
            m_i, n_heads as i32, head_dim as i32, n_rot, theta, 1e-6))?;
        check_rc("rows k rms+rope", elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
            s.k.as_ptr(), fa.attn_k_norm.as_ptr(), pos_dev, buf.mrope_section.as_ptr(), s.k.as_mut_ptr(),
            m_i, n_kv as i32, head_dim as i32, n_rot, theta, 1e-6))?;
        crate::model::layers::attention::FA_Q_BF16.with(|c| c.set(false));
        crate::model::layers::attention::FA_OUT_BF16.with(|c| c.set(false));

        // (3) K/V of the m rows into the paged bf16 pool.
        check_rc("rows K write", elementwise::laiath_kv_write_pos_bf16_paged_m(
            k_mut, bt, 0, n_blocks, page_i, p0, KV_STRIDE, m_i, s.k.as_ptr()))?;
        check_rc("rows V write", elementwise::laiath_kv_write_pos_bf16_paged_m(
            v_mut, bt, 0, n_blocks, page_i, p0, KV_STRIDE, m_i, s.v.as_ptr()))?;

        // (4) K4 indexer q / k (BF16, the decode `quant_matvec(30)` = `bf16w_matvec_f32io_m(1)`).
        super::qwen4exp_rows::proj_rows(gpu, DTYPE_BF16, target.iq_w.as_ptr(), &None, &None, x, s.iq.as_mut_ptr(), m_i, IDX_Q_DIM as i32, hidden as i32)?;
        super::qwen4exp_rows::proj_rows(gpu, DTYPE_BF16, target.ik_w.as_ptr(), &None, &None, x, s.ik.as_mut_ptr(), m_i, IDX_K_DIM as i32, hidden as i32)?;

        // (5) K6 over the m rows.
        check_rc("rows idx_kwrite_pool", k6::laiath_qwen4exp_idx_kwrite_pool_m(
            idx_mut, bt, 0, n_blocks, page_i, p0, m_i, s.ik.as_ptr(), target.ik_norm.as_ptr(), IDX_N_ROT, freq_base, IDX_EPS))?;
        check_rc("rows idx_q_prep", k6::laiath_qwen4exp_idx_q_prep_m(
            s.iq.as_mut_ptr(), target.iq_norm.as_ptr(), p0, m_i, IDX_N_ROT, freq_base, IDX_EPS))?;
        check_rc("rows idx_score", k6::laiath_qwen4exp_idx_score_m(
            s.iq.as_ptr(), idx_ro, bt, 0, n_blocks, page_i, p0, m_i, s.scores.as_mut_ptr(), ld_s as i32))?;
        let top_g = (TOP_K / KPOOL) as i32;
        check_rc("rows idx_select", k6::laiath_qwen4exp_idx_select_m(
            s.scores.as_ptr(), ld_s as i32, p0, m_i, top_g, s.sel.as_mut_ptr(), ld_sel as i32))?;
        check_rc("rows sparse_fa", k6::laiath_qwen4exp_sparse_fa_m(
            s.q.as_ptr(), k_ro, v_ro, bt, 0, n_blocks, page_i, KV_STRIDE,
            s.sel.as_ptr(), ld_sel as i32, p0, m_i, top_g, N_Q_HEADS as i32, SPARSE_N_KV, 1.0 / 16.0,
            s.out.as_mut_ptr(), s.part_acc.as_mut_ptr(), s.part_ml.as_mut_ptr()))?;

        // (6) C-LOG per row in order.
        for p in pos0..pos0 + m {
            qwen4exp_kv::note_query(p + 1, TOP_K);
        }

        // (7) gate (sigmoid, mul) + IQ output projection straight into the out rows.
        let total = (m * q_dim) as i32;
        check_rc("rows gate sigmoid", elementwise::laiath_esimd_sigmoid(s.gate.as_ptr(), s.gate.as_mut_ptr(), total))?;
        check_rc("rows gate mul", elementwise::laiath_esimd_mul(s.gate.as_ptr(), s.out.as_ptr(), s.out.as_mut_ptr(), total))?;
        super::qwen4exp_rows::proj_rows(
            gpu, fa.attn_output_dtype, fa.attn_output.as_ptr(), &None, &None, s.out.as_ptr(), rows_out,
            m_i, hidden as i32, q_dim as i32)?;
    }
    let sel0 = s.sel.as_ptr();
    for r in 0..m {
        tap(r, buf, unsafe { sel0.add(r * ld_sel) })?;
    }
    Ok(())
}

/// [`fa_indexer_rows`] with `tap(r, buf, sel_r)` called after row r (tests read per-row state; `sel_r` is
/// row r's selected-cell list). Takes [`fa_indexer_rows_m`] when [`fa_rows_m_ok`] (head m >= 1, trunk m >= 2),
/// else the decode FA site once per row (the trunk m = 1 path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_rows_tap(
    target: &Q4eFaTarget<'_>,
    pos0: usize,
    m: usize,
    rows_in: *const f32,
    rows_out: *mut f32,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
    mut tap: impl FnMut(usize, &ScratchBuffers, *const i32) -> Result<()>,
) -> Result<()> {
    if m == 0 {
        bail!("qwen4exp layer {}: fa_indexer_rows with m == 0", target.layer_idx);
    }
    if fa_rows_m_ok(target, m, buf) {
        return fa_indexer_rows_m(target, pos0, m, rows_in, rows_out, max_ctx, buf, gpu, gc, &mut tap);
    }
    fa_indexer_rows_rowwise(target, pos0, m, rows_in, rows_out, max_ctx, buf, gpu, gc, &mut tap)
}

/// The decode FA site once per row (the m = 1 trunk path, and the oracle of the head m-row tests).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_rows_rowwise(
    target: &Q4eFaTarget<'_>,
    pos0: usize,
    m: usize,
    rows_in: *const f32,
    rows_out: *mut f32,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
    tap: &mut impl FnMut(usize, &ScratchBuffers, *const i32) -> Result<()>,
) -> Result<()> {
    let hidden = target.weights.hidden_size;
    let row_bytes = (hidden * std::mem::size_of::<f32>()) as i64;
    for r in 0..m {
        buf.positions.copy_from_host(&[(pos0 + r) as i32; 3])?;
        // Device-to-device row copy, in queue order (memcpy_h2d stages through a host memcpy of `src` once the
        // engine reserves its pinned bounce arena, which reads device memory before the queued kernels finish).
        check_rc("fa row in", unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                buf.scratch.as_mut_ptr() as *mut u8, rows_in.add(r * hidden) as *const u8, row_bytes)
        })?;
        bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
        let tier_a = fa_indexer_decode_on(target, pos0 + r, max_ctx, buf, gpu, gc)?;
        if !tier_a {
            bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden);
        }
        check_rc("fa row out", unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                rows_out.add(r * hidden) as *mut u8, buf.attn_out.as_ptr() as *const u8, row_bytes)
        })?;
        let sel_r = buf.qwen4exp_attn.as_ref().map_or(std::ptr::null(), |s| s.sel.as_ptr());
        tap(r, buf, sel_r)?;
    }
    Ok(())
}

/// Batched twin of [`fa_indexer_decode`] for `m` prompt rows at `[pos_start, pos_start + m)` (WP6b, plan C-ATTN-PF).
/// Input: `buf.scratch` = normed hidden `[m, hidden]`, `buf.positions` set for the m rows. Output as the decode.
/// Raw K/V and the indexer q/k are produced and the indexer keys written for all m rows ([`fa_prefill_inputs`]); the
/// attention is the qwen4moe prefill shape ([`fa_prefill_core`], WP-S1q25b): rows `p <= 4 * top_g + 2` are dense causal
/// and run unmasked, the other rows run per sub-batch of `idx_prefill_rows` rows through q_prep, score, select, a group
/// mask and the masked DPAS prefill FA. Prefill rows are bf16-rounded in q and P, so they are no longer bit-equal to
/// the decode rows (DA-76 (b)); the old sparse route survives only as the test oracle `prefill_fa_sparse_oracle`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_prefill(
    weights: &ModelWeights,
    layer_idx: usize,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
) -> Result<bool> {
    let target = Q4eFaTarget::trunk(weights, gc, layer_idx)?;
    fa_indexer_prefill_on(&target, pos_start, m, max_ctx, buf, gpu, gc, true)
}

/// Everything the prefill attention core reads and writes besides the m-row scratch (plan.md 33.9 (a)): plain pointers
/// and sizes, no `ModelWeights`, so a test drives [`fa_prefill_core`] on synthetic pools.
#[derive(Clone, Copy)]
pub(crate) struct FaPrefillCore {
    /// f32 q `[m, 24, 256]` (rows of the call) and the f32 output `[m, 24, 256]`.
    pub fa_q: *const f32,
    pub fa_out: *mut f32,
    pub k_ro: *const u16,
    pub v_ro: *const u16,
    pub bt: *const i32,
    pub n_blocks: i32,
    pub page: i32,
    pub pool_rows: i32,
    pub idx_ro: *const u16,
    pub iq_norm: *const f32,
    pub freq_base: f32,
    pub pos_start: usize,
    pub m: usize,
    pub sub_rows: usize,
    pub ld_s: usize,
    pub ld_sel: usize,
    pub ld_mask: usize,
}

/// [`fa_indexer_prefill`] against any [`Q4eFaTarget`]. `out = false` is the K/V-only arm: it fills the raw K/V
/// and the pooled index keys of the m rows and runs no q/score/select/FA/gate/out; it never allocates
/// (a would-be regrow of the attn scratch or `pf` is an `Err` before the first launch).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_prefill_on(
    target: &Q4eFaTarget,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
    out: bool,
) -> Result<bool> {
    let core = fa_prefill_inputs(target, pos_start, m, max_ctx, buf, gpu, gc, out)?;
    if !out {
        return Ok(true);
    }
    let weights = target.weights;
    {
        let s = buf.qwen4exp_attn.as_ref().and_then(|b| b.pf.as_ref()).expect("pf ensured");
        fa_prefill_core(&core, s)?;
    }

    // (6) C-LOG per row in order.
    for p in pos_start..pos_start + m {
        qwen4exp_kv::note_query(p + 1, TOP_K);
    }

    // (7) gate + output projection for m rows; always propagate the f32 attn_out.
    fa_apply_gate_and_out(target.fa, weights, buf, m, gpu, true)
}

/// Steps (1)-(4) of the prefill attention plus the indexer key writes of all m rows (every later row and decode read
/// them; the pooling launch follows the raw-key launch on the in-order queue). Returns the [`FaPrefillCore`] of the call.
#[allow(clippy::too_many_arguments)]
fn fa_prefill_inputs(
    target: &Q4eFaTarget,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &GpuSessionCache,
    out: bool,
) -> Result<FaPrefillCore> {
    let layer_idx = target.layer_idx;
    if m == 0 {
        bail!("qwen4exp layer {layer_idx}: fa_indexer_prefill with m == 0");
    }
    let weights = target.weights;
    let (fa, iq_w, ik_w, iq_norm, ik_norm) = (target.fa, target.iq_w, target.ik_w, target.iq_norm, target.ik_norm);
    if gc.page_size == 0 {
        bail!("qwen4exp layer {layer_idx}: paged KV required (page_size == 0), no dense fallback");
    }
    let page = gc.page_size;
    if page % KPOOL != 0 {
        bail!("qwen4exp layer {layer_idx}: page_size {page} is not a multiple of {KPOOL}");
    }
    if pos_start + m > max_ctx {
        bail!("qwen4exp layer {layer_idx}: rows [{pos_start}, {}) exceed max_ctx {max_ctx}", pos_start + m);
    }
    let bt = target.bt;
    let (k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro) =
        (target.k_mut, target.v_mut, target.k_ro, target.v_ro, target.idx_mut, target.idx_ro);

    // K/V-only arm: never allocate. Check the scratch conditions before the first launch.
    if !out {
        let sub_rows_chk = qwen4exp_kv::idx_prefill_rows(max_ctx, idx_scratch_budget_bytes()).min(m);
        match buf.qwen4exp_attn.as_ref() {
            Some(b) if b.max_ctx >= max_ctx => {
                if !b.pf.as_ref().is_some_and(|p| p.m_cap >= m && p.sub_rows >= sub_rows_chk) {
                    bail!("kvfill would regrow the m-row prefill scratch (m={m}, sub_rows={sub_rows_chk})");
                }
            }
            _ => bail!("kvfill would regrow the attn scratch (max_ctx={max_ctx})"),
        }
    }

    let hidden = weights.hidden_size;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    // (1) bf16 shadow is canonical when present; the projections read f32 `scratch`.
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, m * hidden);

    // (2) q/k/v + norm + RoPE for m rows; the prefill FA kernel reads f32 q.
    fa_forward_kv_only(fa, weights, buf, m, gpu)?;
    if out && crate::model::layers::attention::FA_Q_BF16.with(|c| c.get()) {
        bail!("qwen4exp layer {layer_idx}: fa_forward_kv_only produced bf16 fa_q (m={m}); prefill FA needs f32 q");
    }

    // (3) raw K/V of the m rows into the paged bf16 pool.
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            k_mut, bt, 0, n_blocks, page_i, pos_start as i32, KV_STRIDE, m as i32, buf.fa_k.as_ptr())
    };
    check_rc("K write m", rc)?;
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            v_mut, bt, 0, n_blocks, page_i, pos_start as i32, KV_STRIDE, m as i32, buf.fa_v.as_ptr())
    };
    check_rc("V write m", rc)?;

    // Scratch: base as the decode, then the m-row `pf` (realloc only on a larger m / sub-batch).
    Qwen4ExpAttnScratch::ensure(&mut buf.qwen4exp_attn, gpu, max_ctx)?;
    let base = buf.qwen4exp_attn.as_mut().expect("qwen4exp_attn ensured");
    let sub_rows = qwen4exp_kv::idx_prefill_rows(max_ctx, idx_scratch_budget_bytes()).min(m);
    if !base.pf.as_ref().is_some_and(|p| p.m_cap >= m && p.sub_rows >= sub_rows) {
        let m_cap = base.pf.as_ref().map_or(m, |p| p.m_cap.max(m));
        let sub = base.pf.as_ref().map_or(sub_rows, |p| p.sub_rows.max(sub_rows));
        base.pf = None;
        base.pf = Some(Qwen4ExpAttnPrefillScratch::alloc(gpu, base, m_cap, sub)?);
    }
    let (ld_s, ld_sel) = (base.ld_s, base.ld_sel);
    let s = base.pf.as_ref().expect("pf ensured");

    // (4) K4: indexer q [m, 512] and k [m, 128] (BF16 weights) from the same input as decode.
    if out {
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_gq(
                DTYPE_BF16, iq_w.as_ptr(), &None, buf.scratch.as_ptr(), s.q.as_mut_ptr(),
                m as i32, IDX_Q_DIM as i32, hidden as i32, crate::model::utils::IQ_GEMM_GRAIN)
        };
        check_rc("indexer q matvec m", rc)?;
    }
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_gq(
            DTYPE_BF16, ik_w.as_ptr(), &None, buf.scratch.as_ptr(), s.k_raw.as_mut_ptr(),
            m as i32, IDX_K_DIM as i32, hidden as i32, crate::model::utils::IQ_GEMM_GRAIN)
    };
    check_rc("indexer k matvec m", rc)?;

    // (5a) indexer keys (raw + pooled) of all m rows, in position order.
    let mut r0 = 0usize;
    while r0 < m {
        let mi = sub_rows.min(m - r0);
        let k_raw = unsafe { s.k_raw.as_ptr().add(r0 * IDX_K_DIM) };
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_kwrite_pool_m(
                idx_mut, bt, 0, n_blocks, page_i, (pos_start + r0) as i32, mi as i32, k_raw, ik_norm.as_ptr(),
                IDX_N_ROT, freq_base, IDX_EPS)
        };
        check_rc("idx_kwrite_pool_m", rc)?;
        r0 += mi;
    }

    Ok(FaPrefillCore {
        fa_q: buf.fa_q.as_ptr(),
        fa_out: buf.fa_out.as_mut_ptr(),
        k_ro,
        v_ro,
        bt,
        n_blocks,
        page: page_i,
        pool_rows: target.pool_rows,
        idx_ro,
        iq_norm: iq_norm.as_ptr(),
        freq_base,
        pos_start,
        m,
        sub_rows,
        ld_s,
        ld_sel,
        ld_mask: s.ld_mask,
    })
}

/// Step (5) of the prefill attention (qwen4moe_attn.rs:724-841 without its env arms): rows `p <= 4 * top_g + 2` select
/// every cell and run dense causal FA with no score / select / mask; the other rows run per sub-batch q_prep -> score2
/// -> select2 -> group mask -> masked `fa_prefill2`. The dense rows' leftover (< 128 rows) rides in the first masked
/// launch as its unmasked leading rows (`mask_row0`); when the masked rows fit one sub-batch everything is one launch.
/// The indexer keys of all rows are already written ([`fa_prefill_inputs`]). Rotates `s.q` in place.
pub(crate) fn fa_prefill_core(c: &FaPrefillCore, s: &Qwen4ExpAttnPrefillScratch) -> Result<()> {
    let (pos_start, m) = (c.pos_start, c.m);
    let at = |op: &str, rc: i32| -> Result<()> {
        if rc != 0 {
            bail!("qwen4exp {op} failed rc={rc} (pos_start={pos_start}, m={m})");
        }
        Ok(())
    };
    // The prefill FA kernel needs 64 B aligned q / out / K / V bases (sdp_q4m_fa_prefill_lgrf.cpp:1401-1402);
    // nothing in the allocator guarantees it.
    for (name, p) in [
        ("fa_q", c.fa_q as usize),
        ("fa_out", c.fa_out as usize),
        ("k_ro", c.k_ro as usize),
        ("v_ro", c.v_ro as usize),
    ] {
        ensure!(p % 64 == 0, "qwen4exp prefill FA: {name} base {p:#x} is not 64 B aligned");
    }
    ensure!(
        c.ld_mask >= fa_prefill_mask_words(pos_start + m),
        "qwen4exp prefill FA: ld_mask {} < {} words for kv_len {}",
        c.ld_mask, fa_prefill_mask_words(pos_start + m), pos_start + m
    );
    ensure!(
        s.ld_mask == c.ld_mask && s.sub_rows >= c.sub_rows.min(m) && s.m_cap >= m,
        "qwen4exp prefill FA: scratch (m_cap {}, sub_rows {}, ld_mask {}) does not hold the call (m {m}, sub_rows {}, ld_mask {})",
        s.m_cap, s.sub_rows, s.ld_mask, c.sub_rows, c.ld_mask
    );
    let q_row = N_Q_HEADS * k6::SPARSE_FA_HEAD_DIM;
    let top_g = (TOP_K / KPOOL) as i32;
    let n_dense = fa_prefill_dense_rows(pos_start, m, top_g as usize);
    // All m rows in one launch when the masked rows fit one sub-batch; else the dense rows go to their own launch
    // in whole 128-row Q tiles.
    let one = m.saturating_sub(n_dense) <= c.sub_rows;
    let d0 = if one {
        0
    } else if n_dense < m {
        n_dense / 128 * 128
    } else {
        m
    };
    // FA over rows `[r, r + rows)` of the call (q and out offset by `r` rows).
    let fa2 = |r: usize, rows: usize, mask: *const u32, ld_mask: usize, mask_row0: usize| -> i32 {
        unsafe {
            kd1::laiath_qwen4moe_fa_prefill2(
                c.fa_q.add(r * q_row), c.k_ro, c.v_ro, c.bt, c.n_blocks, c.page, KV_STRIDE, c.pool_rows,
                (pos_start + r) as i32, rows as i32, N_Q_HEADS as i32, SPARSE_N_KV, 1.0 / 16.0,
                mask, ld_mask as i32, mask_row0 as i32, c.fa_out.add(r * q_row), std::ptr::null(), std::ptr::null_mut())
        }
    };
    if one && n_dense >= m {
        at("fa_prefill2 dense", fa2(0, m, std::ptr::null(), 0, 0))?;
    }
    if d0 > 0 {
        at("fa_prefill2 dense", fa2(0, d0, std::ptr::null(), 0, 0))?;
    }
    let mut r0 = n_dense;
    let mut fs = d0;
    while r0 < m {
        let mi = c.sub_rows.min(m - r0);
        let (mi_i, p0) = (mi as i32, (pos_start + r0) as i32);
        let q = unsafe { s.q.as_mut_ptr().add(r0 * IDX_Q_DIM) };
        let rc = unsafe { k6::laiath_qwen4exp_idx_q_prep_m(q, c.iq_norm, p0, mi_i, IDX_N_ROT, c.freq_base, IDX_EPS) };
        at("idx_q_prep_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_score2_m(
                q as *const f32, c.idx_ro, c.bt, 0, c.n_blocks, c.page, p0, mi_i, s.scores.as_mut_ptr(), c.ld_s as i32)
        };
        at("idx_score2_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_select2_m(
                s.scores.as_ptr(), c.ld_s as i32, p0, mi_i, top_g, s.sel.as_mut_ptr(), c.ld_sel as i32)
        };
        at("idx_select2_m", rc)?;
        let rc = unsafe {
            kd1::laiath_qwen4moe_sel_group_mask_m(
                s.sel.as_ptr(), c.ld_sel as i32, p0, mi_i, top_g, s.mask.as_mut_ptr(), c.ld_mask as i32)
        };
        at("sel_group_mask_m", rc)?;
        // FA rows [fs, r0 + mi): rows [fs, r0) are dense leftovers (unmasked), mask row 0 = row r0.
        at("fa_prefill2 masked", fa2(fs, r0 + mi - fs, s.mask.as_ptr(), c.ld_mask, r0 - fs))?;
        r0 += mi;
        fs = r0;
    }
    Ok(())
}

/// Test oracle: the pre-WP-S1q25b prefill step (5) (v1 score / select and `sparse_fa_m` per sub-batch), moved here
/// from `fa_indexer_prefill_on`. Same inputs as [`fa_prefill_core`] (indexer keys already written); rotates `s.q`
/// in place; `part_acc` / `part_ml` are test-owned (`sparse_fa_scratch_floats(sub_rows, ..)`).
#[cfg(test)]
pub(crate) fn prefill_fa_sparse_oracle(
    c: &FaPrefillCore,
    s: &Qwen4ExpAttnPrefillScratch,
    part_acc: &DeviceBuffer<f32>,
    part_ml: &DeviceBuffer<f32>,
) -> Result<()> {
    let q_row = N_Q_HEADS * k6::SPARSE_FA_HEAD_DIM;
    let top_g = (TOP_K / KPOOL) as i32;
    let mut r0 = 0usize;
    while r0 < c.m {
        let mi = c.sub_rows.min(c.m - r0);
        let (mi_i, p0) = (mi as i32, (c.pos_start + r0) as i32);
        let q = unsafe { s.q.as_mut_ptr().add(r0 * IDX_Q_DIM) };
        let rc = unsafe { k6::laiath_qwen4exp_idx_q_prep_m(q, c.iq_norm, p0, mi_i, IDX_N_ROT, c.freq_base, IDX_EPS) };
        check_rc("idx_q_prep_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_score_m(
                q as *const f32, c.idx_ro, c.bt, 0, c.n_blocks, c.page, p0, mi_i, s.scores.as_mut_ptr(), c.ld_s as i32)
        };
        check_rc("idx_score_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_select_m(
                s.scores.as_ptr(), c.ld_s as i32, p0, mi_i, top_g, s.sel.as_mut_ptr(), c.ld_sel as i32)
        };
        check_rc("idx_select_m", rc)?;
        let fa_q = unsafe { c.fa_q.add(r0 * q_row) };
        let fa_out = unsafe { c.fa_out.add(r0 * q_row) };
        let rc = unsafe {
            k6::laiath_qwen4exp_sparse_fa_m(
                fa_q, c.k_ro, c.v_ro, c.bt, 0, c.n_blocks, c.page, KV_STRIDE,
                s.sel.as_ptr(), c.ld_sel as i32, p0, mi_i, top_g, N_Q_HEADS as i32, SPARSE_N_KV, 1.0 / 16.0,
                fa_out, part_acc.as_mut_ptr(), part_ml.as_mut_ptr())
        };
        check_rc("sparse_fa_m", rc)?;
        r0 += mi;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::forward::qwen4exp_rows::tests::{d2h_bits, fresh, load_trunk, ndiff, rand_f32, up};

    const MAX_CTX: usize = 17408;
    const PAGE: usize = 64;
    /// Rows of synthetic K / V / indexer keys / q written once (the largest `pos_start + m` of the arms).
    const TOTAL: usize = 8192;
    const Q_ROW: usize = N_Q_HEADS * k6::SPARSE_FA_HEAD_DIM;
    const FREQ: f32 = 1_000_000.0;
    const MIB64: usize = 64 << 20;

    fn bf16_bits(f: f32) -> u16 {
        let b = f.to_bits();
        ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
    }

    fn sub_rows_of(m: usize) -> usize {
        qwen4exp_kv::idx_prefill_rows(MAX_CTX, MIB64).min(m)
    }

    /// Synthetic layer: paged bf16 K / V pools with an identity block table, an indexer pool written by
    /// `idx_kwrite_pool_m` for rows `[0, TOTAL)`, random f32 q rows and raw indexer q rows. No model.
    struct Synth {
        gpu: GpuDevice,
        base: Qwen4ExpAttnScratch,
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
        idx: DeviceBuffer<u16>,
        bt: DeviceBuffer<i32>,
        norm: DeviceBuffer<f32>,
        fa_q: DeviceBuffer<f32>,
        iq: Vec<f32>,
        n_blocks: usize,
    }

    impl Synth {
        fn new() -> Self {
            let gpu = GpuDevice::init().expect("GPU init");
            let n_blocks = MAX_CTX.div_ceil(PAGE);
            let pool = n_blocks * PAGE * KV_STRIDE as usize;
            let mk = |seed: u64| {
                let mut h = vec![0u16; pool];
                for (d, f) in h.iter_mut().zip(rand_f32(TOTAL * KV_STRIDE as usize, 1.0, seed)) {
                    *d = bf16_bits(f);
                }
                let b = gpu.alloc::<u16>(pool).unwrap();
                b.copy_from_host(&h).unwrap();
                b
            };
            let (k, v) = (mk(0x11), mk(0x22));
            let idx_n = qwen4exp_kv::idx_pool_elems(n_blocks, PAGE);
            let idx = gpu.alloc::<u16>(idx_n).unwrap();
            idx.copy_from_host(&vec![0u16; idx_n]).unwrap();
            let bt = gpu.alloc::<i32>(n_blocks).unwrap();
            bt.copy_from_host(&(0..n_blocks as i32).collect::<Vec<_>>()).unwrap();
            let norm_h: Vec<f32> = rand_f32(512, 0.1, 0x33).into_iter().map(|x| 1.0 + x).collect();
            let norm = up(&gpu, &norm_h);
            let raw_k = up(&gpu, &rand_f32(TOTAL * IDX_K_DIM, 1.0, 0x44));
            let mut r0 = 0usize;
            while r0 < TOTAL {
                let n = 2048.min(TOTAL - r0);
                let rc = unsafe {
                    k6::laiath_qwen4exp_idx_kwrite_pool_m(
                        idx.as_mut_ptr(), bt.as_ptr(), 0, n_blocks as i32, PAGE as i32, r0 as i32, n as i32,
                        raw_k.as_ptr().add(r0 * IDX_K_DIM), norm.as_ptr(), IDX_N_ROT, FREQ, IDX_EPS)
                };
                assert_eq!(rc, 0, "idx_kwrite_pool_m rc");
                r0 += n;
            }
            let fa_q = up(&gpu, &rand_f32(TOTAL * Q_ROW, 1.0, 0x55));
            let iq = rand_f32(TOTAL * IDX_Q_DIM, 1.0, 0x66);
            let base = Qwen4ExpAttnScratch::alloc(&gpu, MAX_CTX).unwrap();
            Self { gpu, base, k, v, idx, bt, norm, fa_q, iq, n_blocks }
        }

        /// A fresh prefill scratch holding the raw indexer q rows `[p0, p0 + m)` (q_prep rotates it in place).
        fn scratch(&self, p0: usize, m: usize) -> Qwen4ExpAttnPrefillScratch {
            let s = Qwen4ExpAttnPrefillScratch::alloc(&self.gpu, &self.base, m, sub_rows_of(m)).unwrap();
            s.q.copy_from_host(&self.iq[p0 * IDX_Q_DIM..(p0 + m) * IDX_Q_DIM]).unwrap();
            s
        }

        fn out_buf(&self) -> DeviceBuffer<f32> {
            up(&self.gpu, &vec![f32::NAN; TOTAL * Q_ROW])
        }

        /// The call `[p0, p0 + m)`, q and out addressed by absolute row (so chunked calls fill one buffer).
        fn core(&self, p0: usize, m: usize, out: &DeviceBuffer<f32>) -> FaPrefillCore {
            FaPrefillCore {
                fa_q: unsafe { self.fa_q.as_ptr().add(p0 * Q_ROW) },
                fa_out: unsafe { out.as_mut_ptr().add(p0 * Q_ROW) },
                k_ro: self.k.as_ptr(),
                v_ro: self.v.as_ptr(),
                bt: self.bt.as_ptr(),
                n_blocks: self.n_blocks as i32,
                page: PAGE as i32,
                pool_rows: (self.n_blocks * PAGE) as i32,
                idx_ro: self.idx.as_ptr(),
                iq_norm: self.norm.as_ptr(),
                freq_base: FREQ,
                pos_start: p0,
                m,
                sub_rows: sub_rows_of(m),
                ld_s: self.base.ld_s,
                ld_sel: self.base.ld_sel,
                ld_mask: fa_prefill_mask_words(MAX_CTX),
            }
        }

        fn run_core(&self, p0: usize, m: usize, out: &DeviceBuffer<f32>) {
            let s = self.scratch(p0, m);
            fa_prefill_core(&self.core(p0, m, out), &s).expect("fa_prefill_core");
        }
    }

    fn rows_bits(out: &DeviceBuffer<f32>, p0: usize, m: usize) -> Vec<u32> {
        d2h_bits(unsafe { out.as_ptr().add(p0 * Q_ROW) }, m * Q_ROW)
    }

    fn as_f32(b: &[u32]) -> Vec<f32> {
        b.iter().map(|&x| f32::from_bits(x)).collect()
    }

    fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let d = (*x - *y) as f64;
            num += d * d;
            den += (*y as f64) * (*y as f64);
        }
        (num / den.max(1e-30)).sqrt()
    }

    /// U1: the engine route equals the old sparse route (oracle) on a synthetic layer, per row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fa_prefill_route_vs_oracle() {
        let sy = Synth::new();
        let (mut subs, mut max_rel) = (Vec::new(), 0f64);
        let top_g = TOP_K / KPOOL;
        for (ai, (p0, m)) in [(0usize, 4096usize), (1100, 3000), (4096, 4096), (1100, 4096)].into_iter().enumerate() {
            let (out_a, out_b) = (sy.out_buf(), sy.out_buf());
            let (sa, sb) = (sy.scratch(p0, m), sy.scratch(p0, m));
            let (ca, cb) = (sy.core(p0, m, &out_a), sy.core(p0, m, &out_b));
            fa_prefill_core(&ca, &sa).expect("fa_prefill_core");
            let (pa, pm) = k6::sparse_fa_scratch_floats(cb.sub_rows, N_Q_HEADS, top_g);
            let (part_acc, part_ml) = (sy.gpu.alloc::<f32>(pa).unwrap(), sy.gpu.alloc::<f32>(pm).unwrap());
            prefill_fa_sparse_oracle(&cb, &sb, &part_acc, &part_ml).expect("oracle");
            let (a, b) = (as_f32(&rows_bits(&out_a, p0, m)), as_f32(&rows_bits(&out_b, p0, m)));
            // Positive control of "finite": both buffers start as NaN, so an unwritten row fails here.
            assert!(a.iter().all(|x| x.is_finite()), "arm {ai} (p0={p0}, m={m}): route output not finite");
            assert!(b.iter().all(|x| x.is_finite()), "arm {ai} (p0={p0}, m={m}): oracle output not finite");
            let mut arm_max = 0f64;
            for t in 0..m {
                let r = rel_rms(&a[t * Q_ROW..(t + 1) * Q_ROW], &b[t * Q_ROW..(t + 1) * Q_ROW]);
                assert!(r <= 1e-2, "arm {ai} (p0={p0}, m={m}) row {t}: rel-rms {r}");
                arm_max = arm_max.max(r);
            }
            // Positive control of the metric: a row against the next oracle row must exceed the bound by far.
            let shifted = rel_rms(&a[..Q_ROW], &b[Q_ROW..2 * Q_ROW]);
            assert!(shifted > 0.1, "arm {ai}: metric control, row 0 vs oracle row 1 rel-rms {shifted}");
            max_rel = max_rel.max(arm_max);
            let masked = m - fa_prefill_dense_rows(p0, m, top_g);
            let k = masked.div_ceil(ca.sub_rows);
            if ai >= 2 {
                assert!(k >= 2, "arm {ai} (p0={p0}, m={m}): {k} masked sub-batch(es), RT-291 needs >= 2");
            }
            subs.push(k);
        }
        println!("RAN q4e_fa_pf_route cases=4 subs={subs:?} max_relrms={max_rel:.3e}");
    }

    /// U2: chunk invariance through the engine function, byte-equal.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fa_prefill_route_chunk_invariant() {
        let sy = Synth::new();
        let mut total_nd = 0usize;
        // (lo, split, hi): one call over [lo, hi) vs the calls [lo, split) + [split, hi).
        for (ai, (lo, mid, hi)) in [(0usize, 1000usize, 4096usize), (4096, 5000, 8192)].into_iter().enumerate() {
            let (one, two) = (sy.out_buf(), sy.out_buf());
            sy.run_core(lo, hi - lo, &one);
            sy.run_core(lo, mid - lo, &two);
            sy.run_core(mid, hi - mid, &two);
            let (a, b) = (rows_bits(&one, lo, hi - lo), rows_bits(&two, lo, hi - lo));
            assert!(as_f32(&a).iter().all(|x| x.is_finite()), "arm {ai}: output not finite");
            let nd = ndiff(&a, &b);
            assert_eq!(nd, 0, "arm {ai}: rows [{lo}, {hi}) one call vs [{lo}, {mid}) + [{mid}, {hi}): {nd} words differ");
            total_nd += nd;
        }
        println!("RAN q4e_fa_pf_chunk arms=2 ndiff={total_nd}");
    }

    /// U4: real first FA layer, a 6000-row prompt as two calls, route vs oracle (RT-292).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn fa_prefill_real_layer_vs_oracle() {
        let Some((gpu, weights)) = load_trunk() else { return };
        let il = (0..weights.n_layers).find(|&l| weights.layers[l].fa.is_some()).expect("an FA layer");
        let max_ctx = MAX_CTX;
        let (_session, mut gc) = fresh(&weights, &gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut buf = ScratchBuffers::alloc_soa(&gpu, 4096, 1, &weights).expect("scratch");
        // As the prefill loop: the f32 buffers are canonical, hide both bf16 shadows.
        let _sb = buf.scratch_bf16.take();
        let _ob = buf.attn_out_bf16.take();
        let hidden = weights.hidden_size;
        let mut rels = Vec::new();
        for (p0, m) in [(0usize, 4096usize), (4096, 1904)] {
            buf.scratch.copy_from_host(&rand_f32(m * hidden, 1.0, 0xC3 + p0 as u64)).unwrap();
            let flat: Vec<i32> = (p0 as i32..(p0 + m) as i32).collect();
            buf.positions.copy_from_host(&[flat.clone(), flat.clone(), flat].concat()).unwrap();
            let target = Q4eFaTarget::trunk(&weights, &gc, il).unwrap();
            let core = fa_prefill_inputs(&target, p0, m, max_ctx, &mut buf, &gpu, &gc, true).expect("fa_prefill_inputs");
            buf.fa_out.copy_from_host(&vec![f32::NAN; m * Q_ROW]).unwrap();
            let base = buf.qwen4exp_attn.as_ref().expect("attn scratch");
            let s = base.pf.as_ref().expect("pf scratch");
            // The oracle arm on its own copy of the raw indexer q (q_prep rotates it in place).
            let s2 = Qwen4ExpAttnPrefillScratch::alloc(&gpu, base, m, core.sub_rows).unwrap();
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    s2.q.as_mut_ptr() as *mut u8, s.q.as_ptr() as *const u8, (m * IDX_Q_DIM * 4) as i64)
            };
            assert_eq!(rc, 0, "raw indexer q copy");
            let out2 = up(&gpu, &vec![f32::NAN; m * Q_ROW]);
            let core2 = FaPrefillCore { fa_out: out2.as_mut_ptr(), ..core };
            fa_prefill_core(&core, s).expect("fa_prefill_core");
            let (pa, pm) = k6::sparse_fa_scratch_floats(core.sub_rows, N_Q_HEADS, TOP_K / KPOOL);
            let (part_acc, part_ml) = (gpu.alloc::<f32>(pa).unwrap(), gpu.alloc::<f32>(pm).unwrap());
            prefill_fa_sparse_oracle(&core2, &s2, &part_acc, &part_ml).expect("oracle");
            let a = as_f32(&d2h_bits(buf.fa_out.as_ptr(), m * Q_ROW));
            let b = as_f32(&d2h_bits(out2.as_ptr(), m * Q_ROW));
            assert!(a.iter().all(|x| x.is_finite()), "call (p0={p0}, m={m}): route output not finite");
            assert!(b.iter().all(|x| x.is_finite()), "call (p0={p0}, m={m}): oracle output not finite");
            let rel = rel_rms(&a, &b);
            assert!(rel <= 2e-2, "call (p0={p0}, m={m}): rel L2 {rel} > 2e-2");
            rels.push(format!("{rel:.3e}"));
        }
        println!("RAN q4e_fa_pf_real calls=2 rel={}", rels.join(","));
    }
}
