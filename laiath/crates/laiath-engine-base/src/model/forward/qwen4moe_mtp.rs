// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP draft forward (S2 C-MTPFWD; plan section 3 step 1, section 4): the block-40 NextN layer over
//! `m <= 64` rows. Row `r` of a call sits at position `pos0 + r` and consumes the pair
//! `(h_{pos0 + r - 1}, e(t_{pos0 + r}))`: `h` = the main model's 8192 hc stream (post last-layer COMBINE, the
//! `ChunkRows.hc_rows` / `VerifyOut.hc_rows` rows), `e` = the main token embedding. It writes the MTP KV rows
//! `pos0 .. pos0 + m` (positional, so a later call at the same positions overwrites them), and optionally the last
//! row's draft argmax / logits and every row's 8192 output stream (for chained single-row drafts).
//!
//! Built from the S1 prefill helpers (`hc_a` / `hc_bcde` / `check_rc`, called not copied) and WP2's
//! `fa_indexer_prefill_with` / `moe_prefill_with` on the head's own layer and KV slot. Every call has m <= 64, so no
//! GEMM / MoE call takes a oneDNN arm that is not already grain-fixed (DA-21); the `eh_proj` GEMM is chunked to 64
//! rows for the 4m-row variant. No stop / eos logic (DA-4). Every rc != 0 is an `anyhow::bail!`.
//!
//! Op order (community references; llama.cpp qwen4exp.cpp:629-659, sglang
//! qwen4_exp_mtp.py:82-120): per hc stream s, `eh_proj([enorm(e) | hnorm(h)_s])` ([4096 -> 2048]); the 4-stream result
//! IS the layer's input residual (no INIT broadcast); the layer's hc sequence (hc mix, FA + indexer, combine, hc mix,
//! MoE + shared expert, combine); the block's own `hc_head_*` mixer (grouped RMS with `hc_head_norm` gamma, silu/sigmoid
//! gate, mean over streams: the mixer is the norm); LM head = main `weights.output`. `h` is the trunk's pre-mixer
//! 4-stream residual (post last-layer COMBINE); a chained step feeds back this layer's own pre-mixer output
//! ([`MtpOut::hc_out`], post FFN COMBINE). The shape-consistent readings of `eh_proj` are [`OpOrder`]; the shipped fn
//! uses [`SHIPPED_OP_ORDER`] (the `mtp_teacher_forced_agreement` test ranks them).

#![cfg(feature = "sycl")]

use anyhow::{bail, ensure, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::hc_mix as k5;
use laiath_kernels::qwen4moe_mtp_moe::{laiath_qwen4moe_mtp_moe_q5k, MtpMoeScratch, Q5View, MTP_MOE_SHAPE};
use laiath_kernels::qwen4moe_mtp_rows::{
    laiath_qwen4moe_mtp_cat_rows, laiath_qwen4moe_q5k_mrow, laiath_qwen4moe_router_gate_rows, laiath_qwen4moe_rows_bcast_f32,
    q5k_mrow_launch_rows, Q5kMrowMat, Q5K_MROW_ROWS_MAX, Q5K_MROW_ROW_GRAIN,
};

use crate::model::arch::qwen4moe_kv::Qwen4MoeKv;
use crate::model::arch::qwen4moe_mtp::Qwen4MoeMtpHead;
use crate::model::mtp_qwen4moe::{MtpParts, Qwen4MoeMtpMoeScratch, Qwen4MoeMtpScratch, MTP_M_MAX};
use crate::model::weights::{ModelWeights, MoeWeights};

use super::qwen4moe_attn::fa_indexer_prefill_with;
use super::qwen4moe_moe::moe_prefill_with;
use super::qwen4moe_prefill::{check_rc, hc_a, hc_bcde, hc_group_bf16, hc_mix_rows, RowsTmp, HC};

/// Where the `h` rows of a call come from.
pub enum HcIn<'a> {
    /// Device pointer to `[m, HC * hidden]` f32 (e.g. `ChunkRows.hc_rows`, or [`MtpOut::hc_out`] of a previous call).
    Device(*const f32),
    /// Host rows `[m, HC * hidden]`.
    Host(&'a [f32]),
}

/// What a call must produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpNeed {
    /// Only the MTP KV rows (MTP prefill): stops after the attention.
    KvOnly,
    /// KV plus every row's 8192 output stream.
    Stream,
    /// `Stream` plus the last row's draft argmax (and its host logits when asked).
    Draft { logits: bool },
}

/// Result of one call. `hc_out` is a device pointer to the `[m, HC * hidden]` output stream (null for `KvOnly`),
/// valid until the next call on the same scratch; feed row `r` of it as the next call's `HcIn::Device`.
pub struct MtpOut {
    pub argmax: Option<u32>,
    pub logits: Option<Vec<f32>>,
    pub hc_out: *const f32,
}

/// The shape-consistent readings of `eh_proj` (4096 inputs against an 8192-wide `hnorm`), see the module doc and
/// plan 11b. Test-visible, not an env knob.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpOrder {
    /// hnorm grouped norm of the 8192 row, collapse to 2048 with the `hc_head_*` weights, concat enorm(e),
    /// `eh_proj` -> 2048, `HC_MODE_INIT` broadcast into the layer.
    RA,
    /// Per stream s: row concat(enorm(e_t), hnorm_s(res[t, s])) over 4m rows -> `eh_proj` -> `[m, 4, 2048]`
    /// stream, first layer hc step `HC_MODE_NORM_ONLY`. hnorm = grouped RMS (one statistic per 2048-wide stream,
    /// the hc kernel's gamma `[hc * n_embd]` layout; llama.cpp qwen4exp.cpp:629). Community reference variant.
    RB,
    /// `RB` with hnorm = one full-width RMS statistic over all 8192 (sglang qwen4_exp_mtp.py:115-118, mlx
    /// mtp_ref.py:53, slotstream MTP.swift:268-272), gamma `[8192]`. Test-only comparison variant.
    RBF,
    /// `RA` with the main `output_hc_*` weights as the collapse.
    RA2,
}

/// The reading the shipped fn uses: RB (community head: per-stream
/// `fc_embedding(enorm(e)) + fc_hidden(hnorm(h)_s)`, stream kept at width 4 x 2048, grouped hnorm). The GGUF stores
/// `nextn.hnorm` as one flat 8192 vector (`arch/qwen4moe_mtp.rs:73`, len asserted 8192 at `:150`, no reshape on
/// load), index `s * 2048 + i`: that layout serves both statistics, so the statistic is decided by
/// `mtp_teacher_forced_agreement`, which asserts the shipped constant is the highest-rate variant (RB, RBF, RA, RA2)
/// and names the winner when it is not.
const SHIPPED_OP_ORDER: OpOrder = OpOrder::RB;

/// Positions of the head rows' RoPE: `Flat { delta }` is `slot + delta` on all 3 axes (draft rows, text prefill with
/// delta 0); `Rows` carries the trunk's own per-row positions for a vision prefill chunk (length m per axis).
#[derive(Clone, Copy, Debug)]
pub(crate) enum HeadPos<'a> {
    Flat { delta: i64 },
    Rows([&'a [i32]; 3]),
}

/// The `3 x m` position upload of a head call at KV slot `pos0`: `Rows` verbatim, `Flat` as `pos0 + delta + t`.
/// The KV slot stays `pos0`; only the rotation positions move.
pub(crate) fn q4m_head_positions(pos0: usize, m: usize, pos: HeadPos<'_>) -> Vec<i32> {
    match pos {
        HeadPos::Flat { delta } => {
            let flat: Vec<i32> = (0..m).map(|t| (pos0 as i64 + delta + t as i64) as i32).collect();
            [flat.clone(), flat.clone(), flat].concat()
        }
        HeadPos::Rows(rows) => {
            let mut out = Vec::with_capacity(3 * m);
            for axis in rows {
                assert_eq!(axis.len(), m, "head position rows: axis length {} != {m} rows", axis.len());
                out.extend_from_slice(axis);
            }
            out
        }
    }
}

/// Block-40 forward over `ids.len()` (1..=64) rows at `[pos0, pos0 + m)`. See the module doc. Positions are the
/// slot positions (`HeadPos::Flat { delta: 0 }`); a visual request uses [`mtp_forward_qwen4moe_at`].
#[allow(clippy::too_many_arguments)]
pub fn mtp_forward_qwen4moe(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    sc: &mut Qwen4MoeMtpScratch,
    h_in: HcIn<'_>,
    ids: &[u32],
    pos0: usize,
    need: MtpNeed,
    gpu: &GpuDevice,
) -> Result<MtpOut> {
    mtp_forward_qwen4moe_at(weights, head, sc, h_in, ids, pos0, HeadPos::Flat { delta: 0 }, need, gpu)
}

/// [`mtp_forward_qwen4moe`] with explicit head positions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mtp_forward_qwen4moe_at(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    sc: &mut Qwen4MoeMtpScratch,
    h_in: HcIn<'_>,
    ids: &[u32],
    pos0: usize,
    head_pos: HeadPos<'_>,
    need: MtpNeed,
    gpu: &GpuDevice,
) -> Result<MtpOut> {
    mtp_forward_parts_with(SHIPPED_OP_ORDER, B2::get(), weights, head, sc.parts(), h_in, ids, pos0, head_pos, need, gpu)
}

/// [`mtp_forward_qwen4moe`] over a borrowed KV + scratch ([`MtpParts`]): the batch engine's per-session head KV
/// with the shared row scratch. Same body, same shipped op order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mtp_forward_qwen4moe_parts(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    sc: MtpParts<'_>,
    h_in: HcIn<'_>,
    ids: &[u32],
    pos0: usize,
    head_pos: HeadPos<'_>,
    need: MtpNeed,
    gpu: &GpuDevice,
) -> Result<MtpOut> {
    mtp_forward_parts_with(SHIPPED_OP_ORDER, B2::get(), weights, head, sc, h_in, ids, pos0, head_pos, need, gpu)
}

/// `LAIATH_Q4M_MTP_BATCHED2` (read once; default on, `0` disables every part): the round-4 MTP draft route
/// (S2 perf r3, mtp2 track). Parts, each on with the master knob unless its own env is `0` (diagnostic A/B):
/// - `attn` (`LAIATH_Q4M_MTP_B2_ATTN`): draft-call FA layer in m-row launches ([`super::qwen4moe_mtp_attn`]);
/// - `hc` (`LAIATH_Q4M_MTP_B2_HC`): draft-call hc mixes as per-row AR decode mixes (`hc_mix_rows`, BF16 weights:
///   `laiath_qwen4moe_hc_mix_decode`, one launch per row instead of the 5-launch combine-norm + GEMM chain) and the
///   head mix of the last row as one AR decode mix;
/// - `upload` (`LAIATH_Q4M_MTP_B2_UPLOAD`): draft-call positions + embedding rows uploaded from a pinned staging
///   buffer without a queue drain;
/// - `dev` (`LAIATH_Q4M_MTP_B2_DEV`): the `h` rows stay on the device (verify stream rows, chained stream row) instead
///   of a d2h + h2d round trip ([`crate::model::mtp_qwen4moe`]);
/// - `ple` (`LAIATH_Q4M_MTP_B2_PLE`): the PLE table rows of the next verify's tokens are faulted in on a helper
///   thread as soon as each token is known ([`crate::model::mtp_qwen4moe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct B2 {
    pub(crate) attn: bool,
    pub(crate) hc: bool,
    pub(crate) upload: bool,
    pub(crate) dev: bool,
    pub(crate) ple: bool,
}

impl B2 {
    #[allow(dead_code)]
    pub(crate) const OFF: B2 = B2 { attn: false, hc: false, upload: false, dev: false, ple: false };

    pub(crate) fn get() -> B2 {
        static V: std::sync::OnceLock<B2> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            let on = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
            let all = on("LAIATH_Q4M_MTP_BATCHED2");
            let b = B2 {
                attn: all && on("LAIATH_Q4M_MTP_B2_ATTN"),
                hc: all && on("LAIATH_Q4M_MTP_B2_HC"),
                upload: all && on("LAIATH_Q4M_MTP_B2_UPLOAD"),
                dev: all && on("LAIATH_Q4M_MTP_B2_DEV"),
                ple: all && on("LAIATH_Q4M_MTP_B2_PLE"),
            };
            eprintln!("[q4m_mtp] batched2 {b:?}");
            b
        })
    }
}

/// Embedding rows of the pinned draft-call staging buffer: 20 = N x (K + 1) at the served max_concurrent 4 and
/// K <= 4 (a K = 2 catch-up has up to 12 rows; 8 sent it to the blocking copies).
pub(crate) const PIN_ROWS: usize = 20;

/// i32 positions of the pinned staging buffer: the batched draft lays them `[3][rows]` per m-group, each padded to 16
/// (`draft_fa_positions`), so 3 x 20 rows plus up to 4 groups x 15 padding = 120 <= 128.
pub(crate) const PIN_POS: usize = 128;

/// Byte size of the pinned staging buffer: `PIN_POS` i32 positions, then `PIN_ROWS * hidden` f32 rows.
pub(crate) fn pin_bytes(hidden: usize) -> usize {
    PIN_POS * 4 + PIN_ROWS * hidden * 4
}

#[allow(clippy::too_many_arguments)]
fn mtp_forward_with(
    order: OpOrder,
    b2: B2,
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    sc: &mut Qwen4MoeMtpScratch,
    h_in: HcIn<'_>,
    ids: &[u32],
    pos0: usize,
    need: MtpNeed,
    gpu: &GpuDevice,
) -> Result<MtpOut> {
    mtp_forward_parts_with(order, b2, weights, head, sc.parts(), h_in, ids, pos0, HeadPos::Flat { delta: 0 }, need, gpu)
}

#[allow(clippy::too_many_arguments)]
fn mtp_forward_parts_with(
    order: OpOrder,
    b2: B2,
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    mut sc: MtpParts<'_>,
    h_in: HcIn<'_>,
    ids: &[u32],
    pos0: usize,
    head_pos: HeadPos<'_>,
    need: MtpNeed,
    gpu: &GpuDevice,
) -> Result<MtpOut> {
    let m = ids.len();
    ensure!((1..=MTP_M_MAX).contains(&m), "qwen4moe MTP forward: {m} rows not in 1..={MTP_M_MAX}");
    ensure!(
        pos0 + m <= sc.kv.max_ctx,
        "qwen4moe MTP forward: rows [{pos0}, {}) exceed the MTP KV max_ctx {}", pos0 + m, sc.kv.max_ctx
    );
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe MTP forward: model has no qwen4moe globals");
    };
    let kvcfg = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;
    let Some(mut s) = sc.buf.qwen4moe_pf.take() else {
        bail!("qwen4moe MTP forward: scratch has no qwen4moe_pf");
    };
    let r = body(order, b2, weights, g4, head, &kvcfg, &mut sc, &mut s, h_in, ids, pos0, head_pos, need, gpu);
    sc.buf.qwen4moe_pf = Some(s);
    r
}

fn d2d(op: &str, dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst as *mut u8, src as *const u8, (n * std::mem::size_of::<f32>()) as i64)
    };
    check_rc(op, rc)
}

/// `LAIATH_Q4M_MTP_BATCHED` (read once, default on; `0` disables): the MTP block runs its row work without
/// blocking copies and with fewer launches, every result bit-identical to the per-row route (S2 perf r3, mtp
/// track): the `eh_proj` input rows (enorm + 4 streams x [enorm(e) | hnorm(h)_s]) in one launch instead of
/// `laiath_rms_norm` + 8m blocking d2d copies, the Q5_K `eh_proj` / shared-expert gate+up / down projections as
/// m-row launches (`laiath_qwen4moe_q5k_mrow`) instead of one aosparity matvec per row, the MoE per-(token, slot)
/// input rows by one broadcast launch instead of m*k blocking d2d copies, router + shared-expert gate logit in one
/// launch, and the device `h` copy in-queue.
fn mtp_batched() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_MTP_BATCHED").ok().as_deref() != Some("0"))
}

/// The m-row Q5_K kernel reproduces the per-row Q5_K SOA aosparity loop of `quant_matvec_batched_soa_kq` (utils.rs);
/// it is used only while that arm is the one the per-row call reaches (its env gates on, m <= 64: no oneDNN arm).
pub(crate) fn q5k_mrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env_on = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
        mtp_batched() && env_on("LAIATH_PREFILL_SOA_KQ") && env_on("LAIATH_PREFILL_SOA_KQ_Q5K")
    })
}

/// One Q5_K SOA matrix for `laiath_qwen4moe_q5k_mrow`, or `None` when the weight is not Q5_K SOA or its row count
/// does not fit the kernel.
pub(crate) fn q5k_mat(dtype: u32, kq: &Option<crate::model::weights::KQuantSoa>, out: *mut f32, nrows: usize) -> Option<Q5kMrowMat> {
    use crate::model::weights::KQuantSoa;
    match (dtype, kq) {
        (DTYPE_Q5_K, Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs })) if nrows % Q5K_MROW_ROW_GRAIN == 0 => {
            Some(Q5kMrowMat {
                d: d.as_ptr(), dmin: dmin.as_ptr(), sc: scales.as_ptr(), qh: qh.as_ptr(), qs: qs.as_ptr(), out,
                nrows: nrows as i32,
            })
        }
        _ => None,
    }
}

/// `mats[i].out[t * nrows_i ..] = W_i . x[t]` for t in `0..rows` (x `[rows, ncols]`) in ONE launch (KB8: the kernel
/// takes 1..=`Q5K_MROW_ROWS_MAX` rows, row t bit-identical to the m = 1 call). More rows is an error: there is no
/// tiled alternative. Unused slots have `nrows == 0`.
/// Every device but the PTL iGPU keeps main's form: launches of at most
/// `q5k_mrow_launch_rows()` (main's 20) rows.
pub(crate) fn q5k_mrow_rows(op: &str, mats: [Q5kMrowMat; 3], x: *const f32, rows: usize, ncols: usize) -> Result<()> {
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        let cap = q5k_mrow_launch_rows();
        let mut r = 0usize;
        while r < rows {
            let n = (rows - r).min(cap);
            let mut mm = mats;
            for w in mm.iter_mut().filter(|w| w.nrows > 0) {
                w.out = unsafe { w.out.add(r * w.nrows as usize) };
            }
            check_rc(op, unsafe { laiath_qwen4moe_q5k_mrow(mm, x.add(r * ncols), ncols as i32, n as i32) })?;
            r += n;
        }
        return Ok(());
    }
    anyhow::ensure!(
        (1..=Q5K_MROW_ROWS_MAX).contains(&rows),
        "{op}: {rows} rows not in 1..={Q5K_MROW_ROWS_MAX} (one launch, no row tiles)"
    );
    check_rc(op, unsafe { laiath_qwen4moe_q5k_mrow(mats, x, ncols as i32, rows as i32) })
}

/// `eh_proj` over `rows` rows of `cat` (`2 * hidden` wide) into `out` (`hidden` wide), in groups of at most 64 rows.
fn eh_proj(head: &Qwen4MoeMtpHead, hidden: usize, cat: *const f32, out: *mut f32, rows: usize, gpu: &GpuDevice) -> Result<()> {
    if q5k_mrow_on() {
        if let Some(w) = q5k_mat(head.eh_proj_dtype, &head.eh_proj_kq_soa, out, hidden) {
            return q5k_mrow_rows("mtp eh_proj q5k mrow", [w, Q5kMrowMat::NONE, Q5kMrowMat::NONE], cat, rows, 2 * hidden);
        }
    }
    let mut r = 0usize;
    while r < rows {
        let n = (rows - r).min(MTP_M_MAX);
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                head.eh_proj_dtype, head.eh_proj.as_ptr(), &None, &head.eh_proj_kq_soa,
                cat.add(r * 2 * hidden), out.add(r * hidden), n as i32, hidden as i32, (2 * hidden) as i32, gpu,
            )
        };
        check_rc("mtp eh_proj", rc)?;
        r += n;
    }
    Ok(())
}

const DTYPE_Q5_K: u32 = 13;

/// Rows the three-launch MoE takes: the draft calls (m <= K + 1 = 3). Measured on B70 (tests/gpu_qwen4moe_mtp_moe_test.rs
/// timing, 13 launches vs 3): m = 1 107 -> 89 us, m = 2 172 -> 156 us, m = 3 232 -> 234 us, m = 5 346 -> 401 us; the
/// kernel accepts m <= `MTP_MOE_M_MAX` (20 since KD-MOE; measured above at m <= 8) but is slower than the 13
/// launches above m = 3.
const MTP_MOE3_ROWS: usize = 3;

/// `LAIATH_Q4M_MTP_MOE3` (read once, default on; `0` disables): [`mtp_moe_q5k`] runs the block MoE as the three
/// launches of `laiath_qwen4moe_mtp_moe_q5k` (m <= `MTP_MOE3_ROWS`) instead of 13, bit-identical to the batched +
/// q5k-mrow route it replaces, so it is only taken while that route is the one in force.
fn mtp_moe3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| q5k_mrow_on() && std::env::var("LAIATH_Q4M_MTP_MOE3").ok().as_deref() != Some("0"))
}

/// True when the routed experts are Q5_K with their SOA views and the shared-expert trio is Q5_K with K-quant
/// SOA views (block 40 of the served GGUF).
pub(crate) fn mtp_moe_q5k_ok(moe: &MoeWeights) -> bool {
    use crate::model::weights::KQuantSoa;
    let q5 = |kq: &Option<KQuantSoa>| matches!(kq, Some(KQuantSoa::Q5K { .. }));
    [moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype, moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype]
        .iter()
        .all(|d| *d == DTYPE_Q5_K)
        && moe.gate_exps_q5k_soa.is_some()
        && moe.up_exps_q5k_soa.is_some()
        && moe.down_exps_q5k_soa.is_some()
        && q5(&moe.gate_shexp_kq_soa)
        && q5(&moe.up_shexp_kq_soa)
        && q5(&moe.down_shexp_kq_soa)
}

/// All-Q5_K MoE over `m` (<= 64) rows of `x` into `out` (routed weighted sum + sigmoid-gated shared expert, no
/// residual), the same op order as the IQ4_XS route (`qwen4moe_moe.rs` `moe_iq4xs_routed` + `moe_shexp_q8`):
/// router + softmax top-k, per (token, slot) row Q5_K SOA gate / up, SwiGLU, Q5_K SOA down, weighted sum; shared
/// expert through `quant_matvec_batched_soa_kq` on the trio's own dtype (m <= 64: no oneDNN arm, DA-21).
#[allow(clippy::too_many_arguments)]
fn mtp_moe_q5k(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    sc: &mut Qwen4MoeMtpMoeScratch, gpu: &GpuDevice, moe3_cap: usize,
) -> Result<()> {
    let hidden = weights.hidden_size;
    let (n_experts, k, ffn) = (weights.n_experts, weights.n_experts_used, weights.intermediate_size);
    ensure!((1..=MTP_M_MAX).contains(&m), "qwen4moe MTP moe layer={il}: m={m} not in 1..={MTP_M_MAX}");
    ensure!(sc.matches(n_experts, k, ffn, hidden), "qwen4moe MTP moe layer={il}: scratch dims do not match the model");
    let (Some(gq), Some(uq), Some(dq)) =
        (moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref(), moe.down_exps_q5k_soa.as_ref())
    else {
        bail!("qwen4moe MTP moe layer={il}: no Q5_K SOA routed views");
    };
    let rc = |op: &str, code: i32| check_rc(&format!("mtp moe layer={il} {op}"), code);
    let (mi, rows) = (m as i32, m * k);

    // LAIATH_Q4M_MTP_MOE3: the whole block in three launches, bit-identical to the batched + q5k-mrow route below.
    if mtp_moe3_on() && m <= moe3_cap && (hidden, ffn, n_experts, k) == MTP_MOE_SHAPE {
        use crate::model::weights::KQuantSoa;
        let kq = |v: &Option<KQuantSoa>| match v {
            Some(KQuantSoa::Q5K { d, dmin, scales, qh, qs }) => Some(Q5View {
                d: d.as_ptr(), dmin: dmin.as_ptr(), sc: scales.as_ptr(), qh: qh.as_ptr(), qs: qs.as_ptr(),
            }),
            _ => None,
        };
        let ex = |v: &crate::model::weights::Q5kSoaExperts| Q5View {
            d: v.d.as_ptr(), dmin: v.dmin.as_ptr(), sc: v.scales.as_ptr(), qh: v.qh.as_ptr(), qs: v.qs.as_ptr(),
        };
        if let (Some(sg), Some(su), Some(sd)) =
            (kq(&moe.gate_shexp_kq_soa), kq(&moe.up_shexp_kq_soa), kq(&moe.down_shexp_kq_soa))
        {
            let scr = MtpMoeScratch {
                logits: sc.logits.as_mut_ptr(), idx: sc.topk_idx.as_mut_ptr(), wgt: sc.topk_wgt.as_mut_ptr(),
                sh_gate: sc.sh_gate.as_mut_ptr(), sh_up: sc.sh_up.as_mut_ptr(), sh_act: sc.sh_act.as_mut_ptr(),
                sh_scalar: sc.sh_scalar.as_mut_ptr(), act: sc.act.as_mut_ptr(), ctr: sc.ctr.as_mut_ptr(),
            };
            let code = unsafe {
                laiath_qwen4moe_mtp_moe_q5k(
                    [ex(gq), ex(uq), ex(dq)], [sg, su, sd], moe.gate_inp.as_ptr() as *const f32,
                    moe.gate_inp_shexp.as_ptr() as *const f32, x, out, mi, scr, hidden as i32, ffn as i32,
                    n_experts as i32, k as i32)
            };
            if code != -4 {
                return rc("moe3", code);
            }
        }
    }

    // 1. router + softmax top-k (token-major rows r = t * k + j). Batched: the shared-expert gate logit (step 4)
    // comes from the same launch.
    let batched = mtp_batched();
    if batched {
        rc("router + shexp gate_inp", unsafe {
            laiath_qwen4moe_router_gate_rows(
                moe.gate_inp.as_ptr() as *const f32, sc.logits.as_mut_ptr(), n_experts as i32,
                moe.gate_inp_shexp.as_ptr() as *const f32, sc.sh_scalar.as_mut_ptr(), 1, x, mi, hidden as i32)
        })?;
    } else {
        rc("router matvec", unsafe {
            elementwise::laiath_matvec_f32_batched(
                moe.gate_inp.as_ptr() as *const f32, x, sc.logits.as_mut_ptr(), mi, n_experts as i32, hidden as i32)
        })?;
    }
    rc("top_k_softmax", unsafe {
        elementwise::laiath_top_k_softmax_batched(
            sc.logits.as_ptr(), sc.topk_idx.as_mut_ptr(), sc.topk_wgt.as_mut_ptr(), mi, n_experts as i32, k as i32)
    })?;

    // 2. per-row input: row r = t * k + j carries x[t].
    if batched && hidden % 4 == 0 {
        rc("x rows bcast", unsafe {
            laiath_qwen4moe_rows_bcast_f32(sc.xrep.as_mut_ptr(), x, rows as i32, k as i32, hidden as i32)
        })?;
    } else {
        for r in 0..rows {
            d2d("mtp moe x rows", unsafe { sc.xrep.as_mut_ptr().add(r * hidden) }, unsafe { x.add((r / k) * hidden) }, hidden)?;
        }
    }

    // 3. gate / up (Q5_K SOA, per row's expert), SwiGLU, down, weighted sum into `out`.
    let ids = sc.topk_idx.as_ptr();
    let mv = |v: &crate::model::weights::Q5kSoaExperts, input: *const f32, dst: *mut f32, nrows: usize, ncols: usize| unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch(
            v.d.as_ptr(), v.dmin.as_ptr(), v.scales.as_ptr(), v.qh.as_ptr(), v.qs.as_ptr(), ids, input, dst,
            nrows as i32, ncols as i32, rows as i32)
    };
    rc("gate q5_k soa", mv(gq, sc.xrep.as_ptr(), sc.gate.as_mut_ptr(), ffn, hidden))?;
    rc("up q5_k soa", mv(uq, sc.xrep.as_ptr(), sc.up.as_mut_ptr(), ffn, hidden))?;
    rc("swiglu", unsafe {
        elementwise::laiath_esimd_swiglu(sc.gate.as_ptr(), sc.up.as_ptr(), sc.act.as_mut_ptr(), (rows * ffn) as i32)
    })?;
    rc("down q5_k soa", mv(dq, sc.act.as_ptr(), sc.down.as_mut_ptr(), hidden, ffn))?;
    rc("weighted_sum", unsafe {
        elementwise::laiath_moe_weighted_sum_f32_m(
            sc.down.as_ptr(), sc.topk_wgt.as_ptr(), std::ptr::null(), out, std::ptr::null_mut(), mi, k as i32, hidden as i32)
    })?;

    // 4. shared expert with the sigmoid gate, added into `out`.
    let sh = |op: &str, dt: u32, packed: *const u8, kq: &Option<crate::model::weights::KQuantSoa>, input: *const f32,
              dst: *mut f32, nrows: usize, ncols: usize| {
        rc(op, unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(dt, packed, &None, kq, input, dst, mi, nrows as i32, ncols as i32, gpu)
        })
    };
    let q5 = q5k_mrow_on();
    let gu = (
        q5k_mat(moe.shexp_dtype, &moe.gate_shexp_kq_soa, sc.sh_gate.as_mut_ptr(), ffn),
        q5k_mat(moe.up_shexp_dtype, &moe.up_shexp_kq_soa, sc.sh_up.as_mut_ptr(), ffn),
    );
    match gu {
        (Some(g), Some(u)) if q5 => q5k_mrow_rows(
            &format!("mtp moe layer={il} shexp gate+up q5k mrow"), [g, u, Q5kMrowMat::NONE], x, m, hidden)?,
        _ => {
            sh("shexp gate", moe.shexp_dtype, moe.gate_shexp.as_ptr(), &moe.gate_shexp_kq_soa, x, sc.sh_gate.as_mut_ptr(), ffn, hidden)?;
            sh("shexp up", moe.up_shexp_dtype, moe.up_shexp.as_ptr(), &moe.up_shexp_kq_soa, x, sc.sh_up.as_mut_ptr(), ffn, hidden)?;
        }
    }
    rc("shexp swiglu", unsafe {
        elementwise::laiath_esimd_swiglu(sc.sh_gate.as_ptr(), sc.sh_up.as_ptr(), sc.sh_act.as_mut_ptr(), (m * ffn) as i32)
    })?;
    match q5k_mat(moe.down_shexp_dtype, &moe.down_shexp_kq_soa, sc.sh_down.as_mut_ptr(), hidden) {
        Some(dn) if q5 => q5k_mrow_rows(
            &format!("mtp moe layer={il} shexp down q5k mrow"), [dn, Q5kMrowMat::NONE, Q5kMrowMat::NONE], sc.sh_act.as_ptr(),
            m, ffn)?,
        _ => sh(
            "shexp down", moe.down_shexp_dtype, moe.down_shexp.as_ptr(), &moe.down_shexp_kq_soa, sc.sh_act.as_ptr(),
            sc.sh_down.as_mut_ptr(), hidden, ffn,
        )?,
    }
    if !batched {
        rc("shexp gate_inp", unsafe {
            elementwise::laiath_matvec_f32_batched(
                moe.gate_inp_shexp.as_ptr() as *const f32, x, sc.sh_scalar.as_mut_ptr(), mi, 1, hidden as i32)
        })?;
    }
    rc("shexp sigmoid", unsafe {
        elementwise::laiath_esimd_sigmoid(sc.sh_scalar.as_ptr(), sc.sh_scalar.as_mut_ptr(), mi)
    })?;
    rc("shexp scaled_add", unsafe {
        elementwise::laiath_scaled_add_ptr_m(out, sc.sh_down.as_ptr(), sc.sh_scalar.as_ptr(), mi, hidden as i32)
    })
}

#[allow(clippy::too_many_arguments)]
fn body(
    order: OpOrder,
    b2: B2,
    weights: &ModelWeights,
    g4: &crate::model::arch::qwen4moe::Qwen4MoeGlobals,
    head: &Qwen4MoeMtpHead,
    kvcfg: &Qwen4MoeKv,
    sc: &mut MtpParts<'_>,
    s: &mut crate::model::forward::qwen4moe_prefill::Qwen4MoePrefillScratch,
    h_in: HcIn<'_>,
    ids: &[u32],
    pos0: usize,
    head_pos: HeadPos<'_>,
    need: MtpNeed,
    gpu: &GpuDevice,
) -> Result<MtpOut> {
    let m = ids.len();
    let hidden = weights.hidden_size;
    let wide = HC * hidden;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let kv: &mut crate::model::mtp_qwen4moe::Qwen4MoeMtpKv = &mut *sc.kv;
    let buf = &mut *sc.buf;
    let (emb, en, cat) = (&mut *sc.emb, &mut *sc.en, &mut *sc.cat);
    let moe = &mut *sc.moe;
    let pin = &mut *sc.pin;
    let draft_q4 = &mut *sc.draft_q4;
    let layer = &head.layer;
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe MTP block {}: no qwen4moe layer weights", head.blk);
    };
    let np = std::ptr::null();
    let draft = matches!(need, MtpNeed::Draft { .. });

    // Positions [pos0 .. pos0 + m) on the 3 axes (text: flat), and the e(t) rows (the main token embedding, host
    // dequant as the trunk).
    let positions = q4m_head_positions(pos0, m, head_pos);
    let e = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, ids, hidden)?
    };
    // b2.upload: a draft call ends in a blocking argmax readback, so the pinned staging buffer is free again when
    // the next draft call writes it; the copies are queued without a drain. Prefill (KvOnly) calls keep the
    // blocking copies (back-to-back calls with no readback in between).
    if b2.upload && draft && m <= PIN_ROWS && positions.len() <= PIN_POS {
        if pin.is_none() {
            *pin = Some(laiath_kernels::gpu::HostBuffer::new(pin_bytes(hidden))?);
        }
        let p = pin.as_ref().expect("pin allocated");
        let pos_bytes = positions.len() * 4;
        let emb_off = PIN_POS * 4;
        unsafe {
            p.write(0, std::slice::from_raw_parts(positions.as_ptr() as *const u8, pos_bytes));
            p.write(emb_off, std::slice::from_raw_parts(e.as_ptr() as *const u8, e.len() * 4));
        }
        p.async_copy_to_device(buf.positions.as_mut_ptr() as *mut u8, 0, pos_bytes)?;
        p.async_copy_to_device(emb.as_mut_ptr() as *mut u8, emb_off, e.len() * 4)?;
    } else {
        buf.positions.copy_from_host(&positions)?;
        emb.copy_from_host(&e)?;
    }
    match h_in {
        HcIn::Host(h) => {
            ensure!(h.len() == m * wide, "qwen4moe MTP forward: host h rows {} != {m} x {wide}", h.len());
            s.res.copy_from_host(h)?;
        }
        HcIn::Device(p) => {
            let dst = s.res.as_ptr();
            if p != dst {
                let (ps, pe) = (p as usize, p as usize + m * wide * 4);
                let (ds, de) = (dst as usize, dst as usize + m * wide * 4);
                ensure!(pe <= ds || ps >= de, "qwen4moe MTP forward: device h rows overlap the scratch stream");
                if mtp_batched() {
                    check_rc("mtp h copy (async)", unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                            s.res.as_mut_ptr() as *mut u8, p as *const u8, (m * wide * std::mem::size_of::<f32>()) as i64)
                    })?;
                } else {
                    d2d("mtp h copy", s.res.as_mut_ptr(), p, m * wide)?;
                }
            }
        }
    }

    // enorm(e) rows (batched RB / RBF: fused into the cat-rows launch below).
    let batched_cat = mtp_batched() && hidden % 256 == 0 && matches!(order, OpOrder::RB | OpOrder::RBF);
    // b2.hc: the layer's two mixes (and the head mix of the last row) as per-row AR decode mixes; BF16 hc weights
    // (block 40) take `laiath_qwen4moe_hc_mix_decode` per row inside `hc_mix_rows` (its m-row arm is Q8_0 only).
    let hc_rows = b2.hc
        && draft
        && matches!(order, OpOrder::RB | OpOrder::RBF)
        && m <= laiath_kernels::qwen4moe::q4m_cap(
            laiath_kernels::qwen4moe::HC_MIX_MROW_MAX,
            laiath_kernels::qwen4moe::dgpu_caps::HC_MIX_MROW_MAX,
        )
        && (HC, hidden, s.low_rank) == laiath_kernels::qwen4moe::HC_MIX_DECODE_SHAPE
        && s.lo.len() >= s.low_rank + HC
        && {
            let ws = [&q4.hc_attn_inject, &q4.hc_attn_down, &q4.hc_attn_up, &q4.hc_ffn_inject, &q4.hc_ffn_down, &q4.hc_ffn_up];
            ws.iter().all(|w| w.bf16().is_some()) || ws.iter().all(|w| w.q8().is_some())
        };
    if !batched_cat {
        check_rc("mtp enorm", unsafe {
            elementwise::laiath_rms_norm(emb.as_ptr(), head.enorm.as_ptr(), en.as_mut_ptr(), m as i32, hidden as i32, eps)
        })?;
    }
    // hnorm of the 8192 stream rows into `xn` (res is read only): grouped per stream, or (RBF) one full-width statistic.
    if order == OpOrder::RBF {
        check_rc("mtp hnorm (full width)", unsafe {
            elementwise::laiath_rms_norm(s.res.as_ptr(), head.hnorm.as_ptr(), s.xn.as_mut_ptr(), m as i32, wide as i32, eps)
        })?;
    } else {
        unsafe {
            hc_a(s, k5::HC_MODE_NORM_ONLY, np, 0, head.hnorm.as_ptr(), std::ptr::null(), true, false, eps, 0, m)?;
        }
    }

    let (w_inj_attn, w_down_attn, w_up_attn) = match order {
        OpOrder::RA | OpOrder::RA2 => {
            let (wd, wu) = if order == OpOrder::RA2 {
                let (_, d, u) = unsafe { hc_group_bf16(s, None, &g4.output_hc_down, &g4.output_hc_up)? };
                (d, u)
            } else {
                let (_, d, u) = unsafe { hc_group_bf16(s, None, &head.hc_head_down, &head.hc_head_up)? };
                (d, u)
            };
            // collapse the normed stream to `mixed` [m, hidden]
            unsafe { hc_bcde(s, wd, wu, s.mixed.as_mut_ptr(), 0, m)? };
            for r in 0..m {
                d2d("mtp cat enorm", unsafe { cat.as_mut_ptr().add(r * 2 * hidden) }, unsafe { en.as_ptr().add(r * hidden) }, hidden)?;
                d2d("mtp cat h", unsafe { cat.as_mut_ptr().add(r * 2 * hidden + hidden) }, unsafe { s.mixed.as_ptr().add(r * hidden) }, hidden)?;
            }
            eh_proj(head, hidden, cat.as_ptr(), s.block_out.as_mut_ptr(), m, gpu)?;
            let w = unsafe { hc_group_bf16(s, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up)? };
            // layer start = trunk layer 0: INIT broadcast of the eh_proj row to every stream.
            unsafe {
                hc_a(s, k5::HC_MODE_INIT, s.block_out.as_ptr(), 0, layer.attn_norm.as_ptr(), w.0, true, true, eps, 0, m)?;
            }
            w
        }
        OpOrder::RB | OpOrder::RBF => {
            if batched_cat {
                check_rc("mtp cat rows", unsafe {
                    laiath_qwen4moe_mtp_cat_rows(
                        emb.as_ptr(), head.enorm.as_ptr(), s.xn.as_ptr(), cat.as_mut_ptr(), m as i32, HC as i32, hidden as i32, eps)
                })?;
            } else {
                for t in 0..m {
                    for st in 0..HC {
                        let row = t * HC + st;
                        d2d("mtp cat enorm", unsafe { cat.as_mut_ptr().add(row * 2 * hidden) }, unsafe { en.as_ptr().add(t * hidden) }, hidden)?;
                        d2d("mtp cat hnorm", unsafe { cat.as_mut_ptr().add(row * 2 * hidden + hidden) }, unsafe { s.xn.as_ptr().add(row * hidden) }, hidden)?;
                    }
                }
            }
            // 4m rows [t, s] -> eh_proj -> straight into `res` [m, 4, 2048]
            eh_proj(head, hidden, cat.as_ptr(), s.res.as_mut_ptr(), m * HC, gpu)?;
            if hc_rows {
                (np as *const u16, np as *const u16, np as *const u16)
            } else {
                let w = unsafe { hc_group_bf16(s, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up)? };
                unsafe {
                    hc_a(s, k5::HC_MODE_NORM_ONLY, np, 0, layer.attn_norm.as_ptr(), w.0, true, true, eps, 0, m)?;
                }
                w
            }
        }
    };

    // ---- mixer mix (B-E) then FA + indexer on the head's own layer and KV slot ----
    if hc_rows {
        unsafe {
            hc_mix_rows(
                s, k5::HC_MODE_NORM_ONLY, np, 0, layer.attn_norm.as_ptr(), Some(&q4.hc_attn_inject), &q4.hc_attn_down,
                &q4.hc_attn_up, buf.scratch.as_mut_ptr(), eps, m, head.blk, "mtp attn",
            )?;
        }
    } else {
        unsafe {
            hc_bcde(s, w_down_attn, w_up_attn, buf.scratch.as_mut_ptr(), 0, m)?;
        }
    }
    {
        // Same hazard as the trunk (`run_chunk`): the sparse FA reads the f32 buffers only; hide the bf16 shadows.
        let sb = buf.scratch_bf16.take();
        let ob = buf.attn_out_bf16.take();
        let r = (|| -> Result<()> {
            if b2.attn && draft
                && super::qwen4moe_mtp_attn::fa_mtp_rows(weights, layer, head.blk, kv.slot(), pos0, m, kv.max_ctx, kvcfg, buf, gpu)?
            {
                return Ok(());
            }
            fa_indexer_prefill_with(weights, layer, head.blk, kv.slot(), pos0, m, kv.max_ctx, kvcfg, buf, gpu).map(|_| ())
        })();
        buf.scratch_bf16 = sb;
        buf.attn_out_bf16 = ob;
        r?;
    }
    if need == MtpNeed::KvOnly {
        return Ok(MtpOut { argmax: None, logits: None, hc_out: std::ptr::null() });
    }

    // ---- FFN mix: collapsed rows to `scratch2`, MoE (routed + shared expert) into `block_out` ----
    let mixer_out: *const f32 = buf.attn_out.as_ptr();
    let moe_in = buf.scratch2.as_mut_ptr();
    if hc_rows {
        unsafe {
            hc_mix_rows(
                s, k5::HC_MODE_COMBINE, mixer_out, 1, layer.post_attention_norm.as_ptr(), Some(&q4.hc_ffn_inject),
                &q4.hc_ffn_down, &q4.hc_ffn_up, moe_in, eps, m, head.blk, "mtp ffn",
            )?;
        }
    } else {
        unsafe {
            let (w_inj_ffn, w_down_ffn, w_up_ffn) =
                hc_group_bf16(s, Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up)?;
            hc_a(
                s, k5::HC_MODE_COMBINE, mixer_out, 1, layer.post_attention_norm.as_ptr(),
                w_inj_ffn, true, true, eps, 0, m,
            )?;
            hc_bcde(s, w_down_ffn, w_up_ffn, moe_in, 0, m)?;
        }
    }
    // Block 40's MoE is Q5_K throughout (routed gate/up/down and the shared-expert trio). The shared
    // `moe_forward_qwen` fused kernel has no Q5_K shared-expert arm: shexp dtype 13 falls into its Q8_0 AOS
    // fallback (element_wise_int4.cpp:4806-4812) and reads the Q5_K bytes as Q8_0 (non-finite output). So an
    // all-Q5_K MoE runs the Qwen4Moe-owned `mtp_moe_q5k`; any other layout keeps `moe_prefill_with`.
    if mtp_moe_q5k_ok(&layer.moe) {
        mtp_moe_q5k(&layer.moe, weights, head.blk, moe_in as *const f32, s.block_out.as_mut_ptr(), m, moe, gpu, MTP_MOE3_ROWS)?;
    } else {
        // `il = head.blk` (40) is not an index into `weights.layers`: `moe_kquant` -> `moe_forward_qwen` use it
        // for log lines only below m = 65 (`moe_forward_prefill_kquant_hybrid`, which indexes
        // `layer_idx * n_experts`, is entered at m >= 65 and this fn has m <= 64).
        moe_prefill_with(layer, weights, head.blk, moe_in as *const f32, s.block_out.as_mut_ptr(), m, &mut s.moe, buf, gpu)?;
    }

    // ---- head COMBINE: adds the MoE output to the stream (the 8192-wide output rows), grouped norm into `xn` ----
    // b2.hc (draft calls): rows 0..m-1 as today, the last row's COMBINE + hc_head_* collapse as ONE AR decode mix.
    let r = m - 1;
    let head_rows = if hc_rows { r } else { m };
    if head_rows > 0 {
        unsafe {
            hc_a(
                s, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), 0, head.hc_head_norm.as_ptr(), std::ptr::null(), true,
                false, eps, 0, head_rows,
            )?;
        }
    }
    let hc_out = s.res.as_ptr();
    if hc_rows {
        let wide = HC * hidden;
        let (res, bo, inj) = unsafe {
            (s.res.as_mut_ptr().add(r * wide), s.block_out.as_ptr().add(r * hidden), s.inj[0].as_ptr().add(r * HC))
        };
        let o = unsafe { s.mixed.as_mut_ptr().add(r * hidden) };
        let (hd, hu) = (&head.hc_head_down, &head.hc_head_up);
        let np8 = std::ptr::null::<i8>();
        let rc = match (hd.q8(), hu.q8(), hd.bf16(), hu.bf16()) {
            // LAIATH_Q4M_MTP_HC_Q8: Q8_0 head weights, the AR Q8_0 mix (no inject).
            (Some(dn), Some(up), _, _) => unsafe {
                laiath_kernels::qwen4moe::laiath_qwen4moe_hc_mix_decode_q8(
                    k5::HC_MODE_COMBINE, res, bo, inj, head.hc_head_norm.as_ptr(), std::ptr::null(), np8, dn.0, dn.1,
                    up.0, up.1, s.lo.as_mut_ptr(), o, std::ptr::null_mut(), HC as i32, hidden as i32,
                    s.low_rank as i32, eps,
                )
            },
            (_, _, Some(dn), Some(up)) => unsafe {
                laiath_kernels::qwen4moe::laiath_qwen4moe_hc_mix_decode(
                    k5::HC_MODE_COMBINE, res, bo, inj, head.hc_head_norm.as_ptr(), std::ptr::null(), dn, up,
                    s.lo.as_mut_ptr(), o, std::ptr::null_mut(), HC as i32, hidden as i32, s.low_rank as i32, eps,
                )
            },
            _ => bail!("qwen4moe MTP block {}: hc_head down/up mix Q8_0 and BF16", head.blk),
        };
        check_rc("mtp head hc_mix_decode", rc)?;
    }
    let MtpNeed::Draft { logits: want_logits } = need else {
        return Ok(MtpOut { argmax: None, logits: None, hc_out });
    };

    // ---- hc_head_* collapse of the last row, LM head = main `weights.output` ----
    if !hc_rows {
        unsafe {
            let (_, wd, wu) = hc_group_bf16(s, None, &head.hc_head_down, &head.hc_head_up)?;
            hc_bcde(s, wd, wu, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
        }
    }
    let row = unsafe { s.mixed.as_ptr().add(r * hidden) };
    // dlm track: LM head + argmax in one m-row kernel launch (qwen4moe_draft_head.rs); per-row pair otherwise.
    let lp = if want_logits { buf.logits.as_mut_ptr() } else { std::ptr::null_mut() };
    // K-M11: without logits, the draft argmax runs over a vocabulary subset (qwen4moe_draft_head.rs).
    let subset = if want_logits {
        None
    } else {
        unsafe {
            super::qwen4moe_draft_head::draft_head_subset(
                weights, draft_q4.as_deref(), row, buf.argmax_out.as_mut_ptr(), vocab, hidden, head.special_tail_lo,
            )
        }
    };
    if let Some(rc) = subset {
        check_rc("mtp LM head subset", rc)?;
    } else if let Some(rc) = unsafe {
        super::qwen4moe_draft_head::draft_head_rows(weights, row, lp, buf.argmax_out.as_mut_ptr(), vocab, hidden)
    } {
        check_rc("mtp LM head rows", rc)?;
    } else {
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                row, buf.logits.as_mut_ptr(), 1, vocab as i32, hidden as i32, gpu,
            )
        };
        check_rc("mtp LM head", rc)?;
        let rc = unsafe {
            elementwise::laiath_argmax_f32(buf.logits.as_ptr(), vocab as i32, 0, 0, buf.argmax_out.as_mut_ptr())
        };
        check_rc("mtp argmax", rc)?;
    }
    let mut a = [0i32; 1];
    buf.argmax_out.copy_to_host(&mut a)?;
    let logits = if want_logits {
        let mut v = vec![0.0f32; vocab];
        buf.logits.copy_to_host(&mut v)?;
        Some(v)
    } else {
        None
    };
    Ok(MtpOut { argmax: Some(a[0] as u32), logits, hc_out })
}

// ---------------------------------------------------------------------------------------------------------
// WP4b: the batched MTP draft (cb_spec). One block-40 nextn pass over the rows of N sessions, every row on its own
// session's MTP KV set at its own position, as a composition of the row kernels the solo draft runs.
// ---------------------------------------------------------------------------------------------------------

/// One session of [`batched_draft_qwen4moe`]: the `h` rows (`[ids.len(), HC * hidden]`, the stream the solo call takes:
/// row r = `h_{pos0 + r - 1}`), the tokens `ids` (`ids[r]` = `t_{pos0 + r}`), and the position of the first row.
pub struct DraftSessionIn<'a> {
    pub h: HcIn<'a>,
    pub ids: &'a [u32],
    pub pos0: usize,
}

/// Per-session result: the draft argmax of the session's last row and that row's 8192-wide output stream (the next
/// chained step's `h`), host copies (the row scratch is shared by every session and rewritten by the next call).
pub struct DraftSessionOut {
    pub argmax: u32,
    pub stream: Vec<f32>,
    /// [`DraftStream::Device`]: the same row on the device, the session's own set buffer (valid until that set's
    /// next draft call; consume it from the in-order queue, e.g. as `HcIn::Device` of the next chain step).
    pub stream_dev: Option<*const f32>,
}

/// Where a batched draft call puts each session's last-row output stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftStream {
    /// Not kept (no later chain step reads it).
    None,
    /// Host copy in [`DraftSessionOut::stream`] (one blocking readback of every row).
    Host,
    /// In-queue device copy into each session's own set (`Qwen4MoeMtpScratch::draft_stream`), returned as
    /// [`DraftSessionOut::stream_dev`]: the same floats as `Host`, no readback.
    Device,
}

/// Knob guard of the batched draft (DA-36): the body runs the kernels of the default solo draft route only, so a
/// knob whose `0` moves the solo draft off them is refused before the first state write. Default-on knobs refuse `0`.
fn q4m_draft_knob_check(get: &dyn Fn(&str) -> Option<String>) -> Result<()> {
    const DEFAULT_ON: [&str; 10] = [
        "LAIATH_Q4M_MTP_BATCHED", "LAIATH_Q4M_MTP_MOE3", "LAIATH_Q4M_MTP_TAIL", "LAIATH_Q4M_DRAFT_HEAD_ROWS",
        "LAIATH_Q4M_MTP_BATCHED2", "LAIATH_Q4M_MTP_B2_ATTN", "LAIATH_Q4M_MTP_B2_HC", "LAIATH_PREFILL_SOA_KQ",
        "LAIATH_PREFILL_SOA_KQ_Q5K", "LAIATH_PREFILL_SOA_KQ_Q8_0",
    ];
    for k in DEFAULT_ON {
        if get(k).as_deref() == Some("0") {
            bail!("qwen4moe batched draft: {k}=0 unsupported (decode-equal kernels only)");
        }
    }
    Ok(())
}

/// [`q4m_draft_knob_check`] over the process environment, evaluated once.
fn q4m_draft_knob_guard() -> Result<()> {
    static RES: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match RES.get_or_init(|| q4m_draft_knob_check(&|k| std::env::var(k).ok()).err().map(|e| e.to_string())) {
        Some(msg) => bail!("{msg}"),
        None => Ok(()),
    }
}

/// The weights of one batched-draft hc mix, all one dtype (the block-40 / head hc load as BF16, or as Q8_0 SOA
/// with `LAIATH_Q4M_MTP_HC_Q8`, K-M20): `Bf16 { inject, down, up }` or `Q8 { .. }` with (scales, values) pairs.
#[derive(Clone, Copy)]
enum DraftHcW {
    Bf16 { inject: *const u16, down: *const u16, up: *const u16 },
    Q8 { inject: (*const u16, *const i8), down: (*const u16, *const i8), up: (*const u16, *const i8) },
}

/// [`DraftHcW`] of one mix (`inject` None = no inject); `None` when the weights mix BF16 and Q8_0.
fn draft_hc_w(
    inject: Option<&crate::model::arch::qwen4moe::HcWeight>, down: &crate::model::arch::qwen4moe::HcWeight,
    up: &crate::model::arch::qwen4moe::HcWeight,
) -> Option<DraftHcW> {
    let n16 = std::ptr::null::<u16>();
    if let (Some(d), Some(u)) = (down.bf16(), up.bf16()) {
        let i = match inject {
            None => n16,
            Some(w) => w.bf16()?,
        };
        return Some(DraftHcW::Bf16 { inject: i, down: d, up: u });
    }
    let (d, u) = (down.q8()?, up.q8()?);
    let i = match inject {
        None => (n16, std::ptr::null::<i8>()),
        Some(w) => w.q8()?,
    };
    Some(DraftHcW::Q8 { inject: i, down: d, up: u })
}

/// One hc mix over rows `[0, rows)` through `laiath_q4m_hc_mix_rows_bf16` (BF16 weights) or
/// `laiath_q4m_hc_mix_rows_q8` (Q8_0 SOA weights), one call per range of `Q4M_HC_ROWS_CAP` rows (never by session);
/// per row bit-equal to the solo draft's AR mix of that dtype (`laiath_qwen4moe_hc_mix_decode` /
/// `laiath_qwen4moe_hc_mix_decode_q8` in `hc_mix_rows`). Pointer arguments as `hc_mix_rows` (per-row offsets: `res`
/// row r = `r * HC * hidden`, `block_out` / `mixed` `r * hidden`, `inj_prev` / `inj_out` `r * HC`; null stays null).
#[allow(clippy::too_many_arguments)]
unsafe fn draft_hc_rows(
    s: &crate::model::forward::qwen4moe_prefill::Qwen4MoePrefillScratch, scr: *mut f32, stride: usize, mode: i32,
    block_out: *const f32, inj_prev: *const f32, gamma: *const f32, w: DraftHcW, inj_out: *mut f32, mixed: *mut f32,
    rows: usize, eps: f32, what: &str,
) -> Result<()> {
    use laiath_kernels::qwen4moe as q4m_k;
    let (hidden, wide) = (s.hidden, HC * s.hidden);
    for (r0, nr) in q4m_k::q4m_rows_ranges(rows, Some(q4m_k::Q4M_HC_ROWS_CAP)) {
        let off = |p: *const f32, per: usize| if p.is_null() { p } else { unsafe { p.add(r0 * per) } };
        let (res, bo, ip) = (unsafe { s.res.as_mut_ptr().add(r0 * wide) }, off(block_out, hidden), off(inj_prev, HC));
        let (mx, io) = (unsafe { mixed.add(r0 * hidden) }, off(inj_out as *const f32, HC) as *mut f32);
        let (rc, kname) = match w {
            DraftHcW::Bf16 { inject, down, up } => (
                unsafe {
                    q4m_k::laiath_q4m_hc_mix_rows_bf16(
                        mode, res, bo, ip, gamma, inject, down, up, scr, stride as i32, mx, io, nr as i32, HC as i32,
                        hidden as i32, s.low_rank as i32, eps,
                    )
                },
                "hc_mix_rows_bf16",
            ),
            DraftHcW::Q8 { inject, down, up } => (
                unsafe {
                    q4m_k::laiath_q4m_hc_mix_rows_q8(
                        mode, res, bo, ip, gamma, inject.0, inject.1, down.0, down.1, up.0, up.1, scr, stride as i32, mx,
                        io, nr as i32, HC as i32, hidden as i32, s.low_rank as i32, eps,
                    )
                },
                "hc_mix_rows_q8",
            ),
        };
        check_rc(&format!("batched draft {kname} ({what})"), rc)?;
        super::qwen4moe_batched::tally_draft();
    }
    Ok(())
}

/// Block-40 nextn draft over the rows of N sessions in one pass (cb_spec, plan.md 7.2 / 30.2 last row): session i
/// feeds `inputs[i]` (m_i = `ids.len()` rows at `[pos0, pos0 + m_i)`: a draft step is m_i = 1, the catch-up after a
/// verify is m_i = a_i + 1) and writes its MTP KV rows through set i's block table (`sets[i].kv`; all sets share ONE
/// backing, RT-181, never the identity table of set 0). Returns per session what the solo
/// `mtp_forward_qwen4moe(.., MtpNeed::Draft { logits: false })` returns for it: the argmax of its last row and that
/// row's output stream, row for row bit-equal (the kernels are the solo draft's row kernels over R = sum m_i rows).
///
/// Row-stateless ops (hnorm / cat rows, eh_proj, the three hc mixes, MoE, head) run once over all rows; the
/// row-stateful FA runs once per distinct row count m among the sessions (the N-row FA kernels take one m per call),
/// each in ranges of at most `Q4M_ROWS_FA_CAP` rows. Sessions are processed in chunks of at most `MTP_M_MAX` rows /
/// `Q4M_ROWS_MAX_SESS` sessions (one chunk at the served max_concurrent 4). The row scratch of the call is
/// `sets[0]`'s; every other set contributes its KV table only. Every refusal happens before the first state write;
/// there is no per-session fallback.
pub fn batched_draft_qwen4moe(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    sets: &mut [&mut Qwen4MoeMtpScratch],
    inputs: &[DraftSessionIn<'_>],
    gpu: &GpuDevice,
) -> Result<Vec<DraftSessionOut>> {
    batched_draft_qwen4moe_with(weights, head, sets, inputs, gpu, DraftStream::Host)
}

/// [`batched_draft_qwen4moe`] with the stream output chosen by `stream` ([`DraftStream`]): `None` skips it (a call
/// whose streams feed no later chain step), `Host` reads every row back, `Device` keeps each session's last row in
/// its own set (`stream_dev`). The argmax and every other device write are the same.
pub fn batched_draft_qwen4moe_with(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    sets: &mut [&mut Qwen4MoeMtpScratch],
    inputs: &[DraftSessionIn<'_>],
    gpu: &GpuDevice,
    stream: DraftStream,
) -> Result<Vec<DraftSessionOut>> {
    use laiath_kernels::qwen4moe::Q4M_ROWS_MAX_SESS;
    q4m_draft_knob_guard()?;
    let n = inputs.len();
    ensure!(n >= 1 && n == sets.len(), "qwen4moe batched draft: {n} inputs, {} MTP sets", sets.len());
    let hidden = weights.hidden_size;
    let wide = HC * hidden;
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe batched draft: model has no qwen4moe globals");
    };
    let b2 = B2::get();
    ensure!(b2.attn && b2.hc, "qwen4moe batched draft: LAIATH_Q4M_MTP_B2_ATTN / _B2_HC off (decode-equal kernels only)");
    let kvcfg = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;

    // Shared backing and per-set tables, checked before the first write.
    let pools = super::qwen4moe_mtp_attn::DraftPools::of(sets[0].kv.slot(), sets[0].kv.max_ctx);
    let sess_bt_all: Vec<u64> = sets.iter().map(|x| x.kv.table_ptr() as u64).collect();
    for (i, (inp, set)) in inputs.iter().zip(sets.iter()).enumerate() {
        let m = inp.ids.len();
        ensure!((1..=MTP_M_MAX).contains(&m), "qwen4moe batched draft: session {i} has {m} rows not in 1..={MTP_M_MAX}");
        ensure!(
            inp.pos0 + m <= set.kv.max_ctx,
            "qwen4moe batched draft: session {i} rows [{}, {}) exceed the MTP KV max_ctx {}", inp.pos0, inp.pos0 + m, set.kv.max_ctx
        );
        let sl = set.kv.slot();
        ensure!(
            set.kv.max_ctx == pools.max_ctx && sl.page == pools.page && sl.k_mut == pools.k_mut && sl.v_mut == pools.v_mut
                && sl.idx_mut == pools.idx_mut,
            "qwen4moe batched draft: set {i} does not share set 0's MTP KV backing"
        );
        ensure!(
            sess_bt_all[..i].iter().all(|&b| b != sess_bt_all[i]),
            "qwen4moe batched draft: two sessions share one MTP block table (set {i})"
        );
        if let HcIn::Host(h) = &inp.h {
            ensure!(h.len() == m * wide, "qwen4moe batched draft: session {i} host h rows {} != {m} x {wide}", h.len());
        }
    }

    // Sessions sorted by row count (stable), so equal-m sessions are adjacent; chunked by rows / sessions.
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&i| inputs[i].ids.len());
    let mut chunks: Vec<Vec<usize>> = Vec::new();
    let (mut cur, mut cur_rows) = (Vec::<usize>::new(), 0usize);
    for &i in &ord {
        let m = inputs[i].ids.len();
        if !cur.is_empty() && (cur_rows + m > MTP_M_MAX || cur.len() >= Q4M_ROWS_MAX_SESS) {
            chunks.push(std::mem::take(&mut cur));
            cur_rows = 0;
        }
        cur.push(i);
        cur_rows += m;
    }
    chunks.push(cur);

    static SEEN: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    let k_max = inputs.iter().map(|x| x.ids.len()).max().unwrap_or(1);
    let first = {
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if g.contains(&(n, k_max)) {
            false
        } else {
            g.push((n, k_max));
            true
        }
    };
    if first {
        eprintln!("[q4m_cb] draft n={n} k={k_max}");
    }
    let tally_before = super::qwen4moe_batched::q4m_cb_draft_tally();

    // Rows whose result must not depend on how many rows the K-quant GEMVs take (the FA tail at R > 15).
    let _ri = crate::model::utils::RowInvariantMultiM::enter();
    let mut out: Vec<Option<DraftSessionOut>> = (0..n).map(|_| None).collect();
    // DraftStream::Device: session i's last row goes to its own set (a buffer no call scratch aliases).
    let dst: Vec<*mut f32> = if stream == DraftStream::Device {
        sets.iter().map(|x| x.draft_stream.as_mut_ptr()).collect()
    } else {
        Vec::new()
    };
    for chunk in &chunks {
        let res = draft_chunk(weights, g4, head, &kvcfg, &mut *sets[0], pools, chunk, inputs, &sess_bt_all, gpu, stream, &dst)?;
        for (&i, r) in chunk.iter().zip(res) {
            out[i] = Some(r);
        }
    }
    if first && super::qwen4moe_batched::q4m_cb_tally_enabled() {
        eprintln!(
            "[q4m_cb] tally kind=draft n={n} m={k_max} draft={}",
            super::qwen4moe_batched::q4m_cb_draft_tally() - tally_before
        );
    }
    Ok(out.into_iter().map(|o| o.expect("every session is in one chunk")).collect())
}

/// One chunk of [`batched_draft_qwen4moe`] on `row_sc`'s row scratch; results in `chunk` order.
#[allow(clippy::too_many_arguments)]
fn draft_chunk(
    weights: &ModelWeights,
    g4: &crate::model::arch::qwen4moe::Qwen4MoeGlobals,
    head: &Qwen4MoeMtpHead,
    kvcfg: &Qwen4MoeKv,
    row_sc: &mut Qwen4MoeMtpScratch,
    pools: super::qwen4moe_mtp_attn::DraftPools,
    chunk: &[usize],
    inputs: &[DraftSessionIn<'_>],
    sess_bt_all: &[u64],
    gpu: &GpuDevice,
    stream: DraftStream,
    dst: &[*mut f32],
) -> Result<Vec<DraftSessionOut>> {
    let Some(mut s) = row_sc.buf.qwen4moe_pf.take() else {
        bail!("qwen4moe batched draft: scratch has no qwen4moe_pf");
    };
    // The grow-only call scratch of the row scratch (kept across calls), taken out for the call.
    let mut tmp = std::mem::take(&mut s.rows_tmp);
    let r = draft_chunk_body(weights, g4, head, kvcfg, row_sc, &mut s, &mut tmp, pools, chunk, inputs, sess_bt_all, gpu, stream, dst);
    s.rows_tmp = tmp;
    row_sc.buf.qwen4moe_pf = Some(s);
    r
}

#[allow(clippy::too_many_arguments)]
fn draft_chunk_body(
    weights: &ModelWeights,
    _g4: &crate::model::arch::qwen4moe::Qwen4MoeGlobals,
    head: &Qwen4MoeMtpHead,
    kvcfg: &Qwen4MoeKv,
    row_sc: &mut Qwen4MoeMtpScratch,
    s: &mut crate::model::forward::qwen4moe_prefill::Qwen4MoePrefillScratch,
    tmp: &mut RowsTmp,
    pools: super::qwen4moe_mtp_attn::DraftPools,
    chunk: &[usize],
    inputs: &[DraftSessionIn<'_>],
    sess_bt_all: &[u64],
    gpu: &GpuDevice,
    stream: DraftStream,
    dst: &[*mut f32],
) -> Result<Vec<DraftSessionOut>> {
    use super::qwen4moe_batched::tally_draft;
    use super::qwen4moe_mtp_attn::{fa_mtp_rows_batched, DraftGroup};
    use laiath_kernels::qwen4moe as q4m_k;
    let hidden = weights.hidden_size;
    let wide = HC * hidden;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let ns = chunk.len();
    let m_of = |j: usize| inputs[chunk[j]].ids.len();
    let rows: usize = (0..ns).map(m_of).sum();
    let layer = &head.layer;
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe batched draft: block {} has no qwen4moe layer weights", head.blk);
    };
    let np = std::ptr::null();

    // ---- gates (before the first write of the chunk) ----
    ensure!(hidden % 256 == 0, "qwen4moe batched draft: hidden {hidden} not a multiple of 256");
    ensure!(
        (HC, hidden, s.low_rank) == q4m_k::HC_MIX_DECODE_SHAPE,
        "qwen4moe batched draft: hc shape ({HC}, {hidden}, {}) is not the decode mix shape", s.low_rank
    );
    let hw = |w: Option<DraftHcW>, what: &str| -> Result<DraftHcW> {
        w.ok_or_else(|| anyhow::anyhow!("qwen4moe batched draft: block {} {what} hc weights mix BF16 and Q8_0", head.blk))
    };
    let w_attn = hw(draft_hc_w(Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up), "attn")?;
    let w_ffn = hw(draft_hc_w(Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up), "ffn")?;
    let w_head = hw(draft_hc_w(None, &head.hc_head_down, &head.hc_head_up), "head")?;
    ensure!(mtp_moe_q5k_ok(&layer.moe), "qwen4moe batched draft: block {} MoE is not all-Q5_K SOA", head.blk);
    ensure!(
        q5k_mrow_on() && q5k_mat(head.eh_proj_dtype, &head.eh_proj_kq_soa, std::ptr::null_mut(), hidden).is_some(),
        "qwen4moe batched draft: eh_proj is not a Q5_K SOA projection on the m-row kernel"
    );
    let head_w8 = match &weights.output_kq_soa {
        Some(crate::model::weights::KQuantSoa::Q8_0 { scales, values })
            if weights.output_dtype == 8 && scales.len() >= vocab * hidden / 32 * 2 =>
        {
            (scales.as_ptr() as *const u16, values.as_ptr() as *const i8)
        }
        _ => bail!("qwen4moe batched draft: output weight (dtype {}) is not a Q8_0 SOA projection", weights.output_dtype),
    };
    let Qwen4MoeMtpScratch { buf, emb, cat, moe, pin, .. } = row_sc;
    ensure!(
        buf.argmax_out.len() >= rows && s.res.len() >= rows * wide && emb.len() >= rows * hidden,
        "qwen4moe batched draft: scratch below {rows} rows"
    );

    // ---- per-chunk host data ----
    let mut ids_flat: Vec<u32> = Vec::with_capacity(rows);
    for j in 0..ns {
        ids_flat.extend_from_slice(inputs[chunk[j]].ids);
    }
    let sess_pos: Vec<i32> = chunk.iter().map(|&i| inputs[i].pos0 as i32).collect();
    let sess_bt: Vec<u64> = chunk.iter().map(|&i| sess_bt_all[i]).collect();
    let mut groups: Vec<DraftGroup> = Vec::new();
    {
        let mut row0 = 0usize;
        let mut j = 0usize;
        while j < ns {
            let m = m_of(j);
            let mut e = j;
            while e < ns && m_of(e) == m {
                e += 1;
            }
            groups.push(DraftGroup { row0, s0: j, n: e - j, m });
            row0 += (e - j) * m;
            j = e;
        }
    }
    let (hc_stride, hc_n) = {
        let range_rows = q4m_k::q4m_rows_ranges(rows, Some(q4m_k::Q4M_HC_ROWS_CAP)).iter().map(|r| r.1).max().unwrap_or(1);
        q4m_k::q4m_hc_mix_rows_scratch(range_rows)
    };
    RowsTmp::grow(&mut tmp.hc, gpu, hc_n, false)?;
    let hc_scr = RowsTmp::get(&tmp.hc).as_mut_ptr();

    // ---- embedding rows e(t), the FA positions and the h rows (all before the first kernel of the call) ----
    // b2.upload: e(t) and the positions go through the set's pinned staging (in-queue copies, no drain) when they fit
    // its regions; the call ends in a blocking argmax readback, so the staging is free again at the next draft call.
    {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let e = crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, &ids_flat, hidden)?;
        let pos_host = super::qwen4moe_mtp_attn::draft_fa_positions(&groups, &sess_pos);
        RowsTmp::grow(&mut tmp.pos, gpu, pos_host.len(), false)?;
        let pos_dev = RowsTmp::get(&tmp.pos);
        let up = B2::get().upload;
        let (pin_emb, pin_pos) = (up && rows <= PIN_ROWS, up && pos_host.len() <= PIN_POS);
        if (pin_emb || pin_pos) && pin.is_none() {
            *pin = Some(laiath_kernels::gpu::HostBuffer::new(pin_bytes(hidden))?);
        }
        let emb_off = PIN_POS * 4;
        if pin_pos {
            let p = pin.as_ref().expect("pin allocated");
            let bytes = pos_host.len() * 4;
            unsafe { p.write(0, std::slice::from_raw_parts(pos_host.as_ptr() as *const u8, bytes)) };
            p.async_copy_to_device(pos_dev.as_mut_ptr() as *mut u8, 0, bytes)?;
        } else {
            pos_dev.copy_from_host(&pos_host)?;
        }
        if pin_emb {
            let p = pin.as_ref().expect("pin allocated");
            unsafe { p.write(emb_off, std::slice::from_raw_parts(e.as_ptr() as *const u8, e.len() * 4)) };
            p.async_copy_to_device(emb.as_mut_ptr() as *mut u8, emb_off, e.len() * 4)?;
        } else {
            emb.copy_from_host(&e)?;
        }
    }
    if chunk.iter().any(|&i| matches!(inputs[i].h, HcIn::Host(_))) {
        let mut hbuf = vec![0.0f32; rows * wide];
        let mut r0 = 0usize;
        for j in 0..ns {
            let m = m_of(j);
            if let HcIn::Host(h) = &inputs[chunk[j]].h {
                hbuf[r0 * wide..(r0 + m) * wide].copy_from_slice(h);
            }
            r0 += m;
        }
        s.res.copy_from_host(&hbuf)?;
    }
    {
        let mut r0 = 0usize;
        let (ds, de) = (s.res.as_ptr() as usize, s.res.as_ptr() as usize + rows * wide * 4);
        for j in 0..ns {
            let m = m_of(j);
            if let HcIn::Device(p) = inputs[chunk[j]].h {
                let (ps, pe) = (p as usize, p as usize + m * wide * 4);
                ensure!(pe <= ds || ps >= de, "qwen4moe batched draft: device h rows overlap the scratch stream");
                check_rc("batched draft h copy (async)", unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        s.res.as_mut_ptr().add(r0 * wide) as *mut u8, p as *const u8, (m * wide * std::mem::size_of::<f32>()) as i64)
                })?;
            }
            r0 += m;
        }
    }

    // ---- hnorm, cat rows, eh_proj -> [rows, 4, hidden] stream in `res` ----
    // Host-trace mark (LAIATH_TRACE_KERNELS only): host prep of the chunk done, first draft kernel next.
    laiath_kernels::trace::record("q4m_draft_first_submit", "", "", "", laiath_kernels::trace::now_ns(), 0);
    unsafe {
        hc_a(s, k5::HC_MODE_NORM_ONLY, np, 0, head.hnorm.as_ptr(), std::ptr::null(), true, false, eps, 0, rows)?;
    }
    check_rc("mtp cat rows", unsafe {
        laiath_qwen4moe_mtp_cat_rows(emb.as_ptr(), head.enorm.as_ptr(), s.xn.as_ptr(), cat.as_mut_ptr(), rows as i32, HC as i32, hidden as i32, eps)
    })?;
    tally_draft();
    eh_proj(head, hidden, cat.as_ptr(), s.res.as_mut_ptr(), rows * HC, gpu)?;
    for _ in 0..(rows * HC).div_ceil(q5k_mrow_launch_rows()) {
        tally_draft();
    }

    // ---- mixer mix (NORM_ONLY: collapsed rows to `scratch`), then FA on every session's own MTP KV set ----
    unsafe {
        draft_hc_rows(
            s, hc_scr, hc_stride, k5::HC_MODE_NORM_ONLY, np, s.inj[0].as_ptr(), layer.attn_norm.as_ptr(), w_attn,
            s.inj[1].as_mut_ptr(), buf.scratch.as_mut_ptr(), rows, eps, "attn",
        )?;
    }
    {
        // Same hazard as the solo draft: the sparse FA reads the f32 buffers only; hide the bf16 shadows.
        let sb = buf.scratch_bf16.take();
        let ob = buf.attn_out_bf16.take();
        let r = fa_mtp_rows_batched(
            weights, layer, head.blk, pools, &groups, &sess_pos, &sess_bt, rows, kvcfg, buf, tmp, gpu,
        );
        buf.scratch_bf16 = sb;
        buf.attn_out_bf16 = ob;
        r?;
    }

    // ---- FFN mix (COMBINE), MoE over all rows (ONE call), head COMBINE + hc_head collapse of every row ----
    let mixer_out: *const f32 = buf.attn_out.as_ptr();
    let moe_in = buf.scratch2.as_mut_ptr();
    unsafe {
        draft_hc_rows(
            s, hc_scr, hc_stride, k5::HC_MODE_COMBINE, mixer_out, s.inj[1].as_ptr(), layer.post_attention_norm.as_ptr(),
            w_ffn, s.inj[0].as_mut_ptr(), moe_in, rows, eps, "ffn",
        )?;
    }
    mtp_moe_q5k(
        &layer.moe, weights, head.blk, moe_in as *const f32, s.block_out.as_mut_ptr(), rows, moe, gpu,
        laiath_kernels::qwen4moe_mtp_moe::mtp_moe_rows_cap(),
    )?;
    tally_draft();
    unsafe {
        draft_hc_rows(
            s, hc_scr, hc_stride, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), s.inj[0].as_ptr(), head.hc_head_norm.as_ptr(),
            w_head, std::ptr::null_mut(), s.mixed.as_mut_ptr(), rows, eps, "head",
        )?;
    }

    // ---- LM head + argmax over each session's LAST row only (the only argmax the caller reads; the solo B2 `hc`
    // draft does the same). When a session has m > 1 rows, its last collapsed row is copied in-queue to row j of
    // `s.mixed` (row j <= that last row, and every later session's source row lies above it, so no source is
    // overwritten before it is read); the LM head then runs over ns contiguous rows, each row bit-identical to the
    // same row in the all-rows launch (rows are independent in `lm_head_rows_q8_0`). ----
    {
        let row_bytes = (hidden * std::mem::size_of::<f32>()) as i64;
        let mut r0 = 0usize;
        for j in 0..ns {
            let last = r0 + m_of(j) - 1;
            if last != j {
                check_rc("batched draft last-row gather (async)", unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        s.mixed.as_mut_ptr().add(j * hidden) as *mut u8, s.mixed.as_ptr().add(last * hidden) as *const u8,
                        row_bytes,
                    )
                })?;
            }
            r0 += m_of(j);
        }
    }
    for (r0, nr) in q4m_k::q4m_rows_ranges(ns, Some(laiath_kernels::qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX)) {
        let rc = unsafe {
            laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(
                head_w8.0, head_w8.1, s.mixed.as_ptr().add(r0 * hidden), std::ptr::null_mut(),
                buf.argmax_out.as_mut_ptr().add(r0), vocab as i32, hidden as i32, nr as i32,
            )
        };
        check_rc("batched draft LM head rows", rc)?;
        tally_draft();
    }

    // ---- DraftStream::Device: each session's last stream row into its own set, in-queue (ordered before the
    // argmax readback below and before any later call on this row scratch; the same floats `Host` reads back) ----
    let row_bytes = (wide * std::mem::size_of::<f32>()) as i64;
    let mut devs: Vec<Option<*const f32>> = vec![None; ns];
    if stream == DraftStream::Device {
        ensure!(dst.len() == inputs.len(), "qwen4moe batched draft: {} stream buffers for {} sessions", dst.len(), inputs.len());
        let mut r0 = 0usize;
        for j in 0..ns {
            let last = r0 + m_of(j) - 1;
            let d = dst[chunk[j]];
            check_rc("batched draft stream row stash (async)", unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(d as *mut u8, s.res.as_ptr().add(last * wide) as *const u8, row_bytes)
            })?;
            devs[j] = Some(d as *const f32);
            r0 += m_of(j);
        }
    }
    let want_stream = stream == DraftStream::Host;
    // ---- read back: argmax of every session (row j) and the stream rows (one blocking readback each) ----
    let mut a = vec![0i32; ns];
    buf.argmax_out.copy_to_host(&mut a)?;
    let mut st = Vec::new();
    if want_stream {
        st = vec![0.0f32; rows * wide];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                st.as_mut_ptr() as *mut u8, s.res.as_ptr() as *const u8, (rows * wide * std::mem::size_of::<f32>()) as i64,
            );
        }
    }
    let mut out = Vec::with_capacity(ns);
    let mut r0 = 0usize;
    for j in 0..ns {
        let last = r0 + m_of(j) - 1;
        let stream = if want_stream { st[last * wide..(last + 1) * wide].to_vec() } else { Vec::new() };
        out.push(DraftSessionOut { argmax: a[j] as u32, stream, stream_dev: devs[j] });
        r0 += m_of(j);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Head position builder: `Flat` is `pos0 + delta + t` on 3 axes (delta 0 = the old flat table); `Rows` returns the
    /// trunk's per-row positions verbatim, including a chunk straddling a 2D image span and the tail after it.
    #[test]
    fn q4m_head_positions_table_and_delta() {
        let old: Vec<i32> = (5..9).collect();
        assert_eq!(q4m_head_positions(5, 4, HeadPos::Flat { delta: 0 }), [old.clone(), old.clone(), old].concat());
        let sh: Vec<i32> = (12..16).collect();
        assert_eq!(q4m_head_positions(5, 4, HeadPos::Flat { delta: 7 }), [sh.clone(), sh.clone(), sh].concat());
        // Text prefix 0..4, image span of 2x3 tokens at slots 4..10 (t = 4 fixed, h/w vary), text tail from slot 10 at
        // p + delta with delta = -3 (the span advances the position by max(h, w) = 3, not 6).
        let delta = -3i64;
        let n = 14usize;
        let (mut t, mut h, mut w) = (vec![], vec![], vec![]);
        for p in 0..n {
            if p < 4 {
                t.push(p as i32);
                h.push(p as i32);
                w.push(p as i32);
            } else if p < 10 {
                let k = (p - 4) as i32;
                t.push(4);
                h.push(4 + k / 3);
                w.push(4 + k % 3);
            } else {
                let v = (p as i64 + delta) as i32;
                t.push(v);
                h.push(v);
                w.push(v);
            }
        }
        assert_ne!(h, w, "the span axes differ");
        // Chunk [8, 12) straddles the span end.
        let got = q4m_head_positions(8, 4, HeadPos::Rows([&t[8..12], &h[8..12], &w[8..12]]));
        assert_eq!(got, [&t[8..12], &h[8..12], &w[8..12]].concat());
        assert_eq!(got[8..12], [5, 6, 7, 8], "w axis: span 5,6 then tail p + delta");
        // Tail chunk [10, 14): p + delta on all axes.
        let tail = q4m_head_positions(10, 4, HeadPos::Rows([&t[10..14], &h[10..14], &w[10..14]]));
        let exp: Vec<i32> = (7..11).collect();
        assert_eq!(tail, [exp.clone(), exp.clone(), exp].concat());
    }
    use crate::cache::Session;
    use crate::model::forward::qwen4moe_prefill::{prefill_qwen4moe_with, ChunkRows, QWEN4MOE_GPU_TEST_LOCK};
    use crate::model::forward::qwen4moe_verify::verify_qwen4moe;
    use crate::model::gguf::GgufFile;
    use crate::model::session_cache::GpuSessionCache;
    use crate::model::tokenizer::Tokenizer;

    const TEXT: &str = "The Great Barrier Reef is the world's largest coral reef system, composed of over 2,900 \
        individual reefs and 900 islands stretching for over 2,300 kilometres off the coast of Queensland, Australia. \
        It can be seen from outer space and is the world's biggest single structure made by living organisms. The reef \
        structure is composed of and built by billions of tiny organisms, known as coral polyps. It supports a wide \
        diversity of life and was selected as a World Heritage Site in 1981.";

    /// Field order = drop order: the weights go before the device.
    struct Fx {
        weights: ModelWeights,
        gpu: GpuDevice,
    }

    fn fixture() -> Fx {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        assert!(
            weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some()),
            "MTP head not loaded (LAIATH_NO_MTP set?)"
        );
        Fx { weights, gpu }
    }

    fn head(fx: &Fx) -> &Qwen4MoeMtpHead {
        fx.weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head")
    }

    fn prompt_ids(fx: &Fx, n: usize) -> Vec<u32> {
        let tok = Tokenizer::from_gguf(&fx.weights.gguf).expect("tokenizer");
        let ids = tok.encode(TEXT);
        assert!(ids.len() >= n, "prompt text encodes to {} < {n} tokens", ids.len());
        ids[..n].to_vec()
    }

    fn fresh(fx: &Fx, max_ctx: usize) -> (Session, GpuSessionCache) {
        let w = &fx.weights;
        let session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
        let gc = GpuSessionCache::from_session_standalone(&session, w, &fx.gpu).expect("gpu cache");
        (session, gc)
    }

    fn d2h(ptr: *const f32, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                v.as_mut_ptr() as *mut u8, ptr as *const u8, (n * std::mem::size_of::<f32>()) as i64,
            );
        }
        v
    }

    fn argmax_of(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()
    }

    /// Main model: hooked prefill of `prompt`, then `steps` greedy M=1 verify steps. Returns the token sequence
    /// `t_0 .. t_{n0 + steps}` (`t_{j+1}` = main argmax after `t_j`) and `h_j` for `j in 0..n0 + steps`
    /// (`[.., 8192]` host rows, the post-COMBINE stream after feeding `t_j`).
    fn main_trace(fx: &Fx, prompt: &[u32], steps: usize) -> (Vec<u32>, Vec<f32>) {
        let w = &fx.weights;
        let (mut session, mut gc) = fresh(fx, 1024);
        let wide = HC * w.hidden_size;
        gc.ensure_paged_block_capacity_self(prompt.len() - 1).expect("paged blocks");
        let mut h: Vec<f32> = Vec::new();
        let mut hook = |c: &ChunkRows<'_>| -> Result<()> {
            h.extend(d2h(c.hc_rows, c.m * wide));
            Ok(())
        };
        let r = prefill_qwen4moe_with(w, prompt, &mut session, &fx.gpu, Some(&mut gc), 0, Some(&mut hook)).expect("prefill");
        let mut toks = prompt.to_vec();
        toks.push(argmax_of(&r.logits) as u32);
        let n0 = prompt.len();
        for i in 0..steps {
            gc.ensure_paged_block_capacity_self(n0 + i).expect("paged blocks (step)");
            let v = verify_qwen4moe(w, &toks[n0 + i..n0 + i + 1], &mut session, &fx.gpu, &mut gc, false, true).expect("verify m=1");
            h.extend(v.hc_rows.expect("hc rows"));
            toks.push(v.argmax[0]);
        }
        assert_eq!(h.len(), (n0 + steps) * wide);
        (toks, h)
    }

    /// MTP prefill of positions `[0, n)` from host rows: position 0 pairs with a zero `h` (no `h_{-1}`).
    fn mtp_prefill_host(fx: &Fx, order: OpOrder, sc: &mut Qwen4MoeMtpScratch, toks: &[u32], h: &[f32], n: usize) {
        let wide = HC * fx.weights.hidden_size;
        let mut hprev = vec![0.0f32; wide];
        hprev.extend_from_slice(&h[..(n - 1) * wide]);
        let mut p = 0usize;
        while p < n {
            let m = (n - p).min(MTP_M_MAX);
            mtp_forward_with(
                order, B2::get(), &fx.weights, head(fx), sc, HcIn::Host(&hprev[p * wide..(p + m) * wide]), &toks[p..p + m], p,
                MtpNeed::KvOnly, &fx.gpu,
            )
            .expect("mtp prefill slice");
            p += m;
        }
    }

    /// U1 (R4): after a 64-token MTP prefill (through the prefill hook, device rows) one m=1 forward gives finite
    /// logits and an argmax below the vocab.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-forward", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn draft_step_finite() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let n = 64usize;
        let prompt = prompt_ids(&fx, n);
        let wide = HC * w.hidden_size;
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, 256).expect("mtp scratch");

        let (mut session, mut gc) = fresh(&fx, 256);
        gc.ensure_paged_block_capacity_self(n - 1).expect("paged blocks");
        let mut h_last: Vec<f32> = Vec::new();
        let mut hook_calls = 0usize;
        {
            let mut hook = |c: &ChunkRows<'_>| -> Result<()> {
                hook_calls += 1;
                // Position pos0 has no h_{pos0 - 1} in this slice here: row 0 pairs with zeros (Host), rows 1.. with
                // this slice's own rows 0..m-1 (Device).
                if c.pos0 == 0 {
                    let zeros = vec![0.0f32; wide];
                    mtp_forward_qwen4moe(w, head(&fx), &mut sc, HcIn::Host(&zeros), &c.ids[..1], 0, MtpNeed::KvOnly, &fx.gpu)?;
                }
                if c.m > 1 {
                    mtp_forward_qwen4moe(
                        w, head(&fx), &mut sc, HcIn::Device(c.hc_rows), &c.ids[1..], c.pos0 + 1, MtpNeed::KvOnly, &fx.gpu,
                    )?;
                }
                h_last = d2h(unsafe { c.hc_rows.add((c.m - 1) * wide) }, wide);
                Ok(())
            };
            let r = prefill_qwen4moe_with(w, &prompt, &mut session, &fx.gpu, Some(&mut gc), 0, Some(&mut hook)).expect("prefill");
            let t_next = argmax_of(&r.logits) as u32;
            println!("U1 prefill logits argmax (t_{n}) = {t_next}");
            drop(hook);
            let out = mtp_forward_qwen4moe(
                w, head(&fx), &mut sc, HcIn::Host(&h_last), &[t_next], n, MtpNeed::Draft { logits: true }, &fx.gpu,
            )
            .expect("draft step");
            let logits = out.logits.expect("logits");
            let tok = out.argmax.expect("argmax");
            let finite = logits.iter().all(|x| x.is_finite());
            let (lo, hi) = logits.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), x| (a.min(*x), b.max(*x)));
            println!("U1 draft argmax={tok} vocab={} finite={finite} logits range [{lo}, {hi}] hook_calls={hook_calls}", w.vocab_size);
            assert!(finite, "draft logits not finite");
            assert!((tok as usize) < w.vocab_size, "draft argmax {tok} >= vocab {}", w.vocab_size);
            assert!(hi > lo, "draft logits are constant");
            assert!(!out.hc_out.is_null());
            assert!(d2h(out.hc_out, wide).iter().all(|x| x.is_finite()), "draft output stream not finite");
        }
        assert_eq!(hook_calls, 1);
    }

    fn bf16_to_f32(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }

    /// Largest `|a - b| / max(1, |a|)` over two bf16 buffers.
    fn max_rel_diff(a: &[u16], b: &[u16]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| {
            let (x, y) = (bf16_to_f32(*x), bf16_to_f32(*y));
            (x - y).abs() / x.abs().max(1.0)
        }).fold(0.0f32, |m, d| if d.is_nan() || d > m { d } else { m })
    }

    /// U2 (R5 / DA-5): one batched m=8 call equals 8 single-row calls: same last-row argmax, same MTP KV rows
    /// (raw K/V and the indexer pool; the m=1 hc matvec and the m>1 grain-fixed GEMM may differ in the last bf16
    /// bit, so the KV bound is 2^-6 relative; the diff is printed).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-forward", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn batched_equals_chained_rows() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let wide = HC * w.hidden_size;
        let (n, k) = (32usize, 8usize);
        let prompt = prompt_ids(&fx, n + k);
        let (toks, h) = main_trace(&fx, &prompt, 0);
        let mut hprev = vec![0.0f32; wide];
        hprev.extend_from_slice(&h[..(n + k - 1) * wide]);

        let run = |batched: bool| -> (u32, (Vec<u16>, Vec<u16>, Vec<u16>)) {
            let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, 128).expect("mtp scratch");
            sc.kv.zero_for_test().expect("zero kv");
            mtp_prefill_host(&fx, SHIPPED_OP_ORDER, &mut sc, &toks, &h, n);
            let mut last = None;
            if batched {
                let o = mtp_forward_with(
                    SHIPPED_OP_ORDER, B2::get(), w, head(&fx), &mut sc, HcIn::Host(&hprev[n * wide..(n + k) * wide]), &toks[n..n + k], n,
                    MtpNeed::Draft { logits: false }, &fx.gpu,
                )
                .expect("batched call");
                last = o.argmax;
            } else {
                for r in 0..k {
                    let j = n + r;
                    let o = mtp_forward_with(
                        SHIPPED_OP_ORDER, B2::get(), w, head(&fx), &mut sc, HcIn::Host(&hprev[j * wide..(j + 1) * wide]), &toks[j..j + 1], j,
                        MtpNeed::Draft { logits: false }, &fx.gpu,
                    )
                    .expect("single-row call");
                    last = o.argmax;
                }
            }
            (last.expect("argmax"), sc.kv.read_back_for_test().expect("read kv"))
        };
        let (a_b, kv_b) = run(true);
        let (a_c, kv_c) = run(false);
        let (dk, dv, di) = (max_rel_diff(&kv_b.0, &kv_c.0), max_rel_diff(&kv_b.1, &kv_c.1), max_rel_diff(&kv_b.2, &kv_c.2));
        println!("U2 batched argmax={a_b} chained argmax={a_c} max_abs_diff(rel) K={dk:e} V={dv:e} idx={di:e}");
        assert_eq!(a_b, a_c, "batched m={k} last-row argmax differs from {k} single-row calls");
        let tol = 1.0 / 64.0;
        assert!(dk <= tol && dv <= tol && di <= tol, "MTP KV differs between batched and chained rows (K {dk}, V {dv}, idx {di} > {tol})");
    }

    /// U3 (R4 / RT-18): one prompt prefilled, then 256 greedy AR positions teacher-forced: the block-40 draft from
    /// row j = (h_{j-1}, t_j) predicts t_{j+1}, which is the main argmax after t_j. Prints `MTP_AGREE` per
    /// variant; asserts the shipped constant is the highest-rate variant and its rate >= 0.40.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-forward", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn mtp_teacher_forced_agreement() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let wide = HC * w.hidden_size;
        let steps = 256usize;
        let tok = Tokenizer::from_gguf(&w.gguf).expect("tokenizer");
        let prompt = tok.encode(TEXT);
        let n0 = prompt.len();
        let (toks, h) = main_trace(&fx, &prompt, steps);
        println!("U3 prompt_tokens={n0} steps={steps} continuation: {:?}", tok.decode(&toks[n0..n0 + 24usize.min(steps)]));
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, 1024).expect("mtp scratch");

        let mut rates: Vec<(OpOrder, f64)> = Vec::new();
        for order in [OpOrder::RB, OpOrder::RBF, OpOrder::RA, OpOrder::RA2] {
            mtp_prefill_host(&fx, order, &mut sc, &toks, &h, n0);
            let mut agree = 0usize;
            for j in n0..n0 + steps {
                let o = mtp_forward_with(
                    order, B2::get(), w, head(&fx), &mut sc, HcIn::Host(&h[(j - 1) * wide..j * wide]), &toks[j..j + 1], j,
                    MtpNeed::Draft { logits: false }, &fx.gpu,
                )
                .expect("draft step");
                if o.argmax.expect("argmax") == toks[j + 1] {
                    agree += 1;
                }
            }
            let rate = agree as f64 / steps as f64;
            println!("MTP_AGREE variant={order:?} rate={rate:.4}");
            rates.push((order, rate));
        }
        let shipped = rates.iter().find(|(o, _)| *o == SHIPPED_OP_ORDER).expect("shipped variant measured").1;
        let best = rates.iter().map(|(_, r)| *r).fold(0.0f64, f64::max);
        println!("MTP_SHIPPED variant={SHIPPED_OP_ORDER:?} rate={shipped:.4} best={best:.4}");
        let winner = rates.iter().fold(rates[0], |a, b| if b.1 > a.1 { *b } else { a });
        assert!(
            shipped >= best,
            "shipped variant {SHIPPED_OP_ORDER:?} (rate {shipped:.4}) is not the highest: winner {:?} (rate {:.4}); all rates {rates:?}; set SHIPPED_OP_ORDER to the winner",
            winner.0, winner.1
        );
        assert!(shipped >= 0.40, "shipped variant rate {shipped:.4} < 0.40");
    }

    /// U16 (scope A7, FIX3): depth-2 chain step, teacher-forced. For each j the depth-1 draft from (h_{j-1}, t_j)
    /// yields stream s1; the depth-2 draft from (input, t_{j+1}) at position j+1 is compared with t_{j+2} for
    /// input = s1 (shipped chain input), the main trunk row h_j (oracle) and zeros (negative control).
    /// Measure-only: asserts own > zero and own > 0.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-forward", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn mtp_chain_teacher_forced_agreement() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let wide = HC * w.hidden_size;
        let steps = 256usize;
        let tok = Tokenizer::from_gguf(&w.gguf).expect("tokenizer");
        let prompt = tok.encode(TEXT);
        let n0 = prompt.len();
        let (toks, h) = main_trace(&fx, &prompt, steps);
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, 1024).expect("mtp scratch");
        mtp_prefill_host(&fx, SHIPPED_OP_ORDER, &mut sc, &toks, &h, n0);

        let zero = vec![0.0f32; wide];
        let (mut a1, mut a_own, mut a_oracle, mut a_zero) = (0usize, 0usize, 0usize, 0usize);
        let n = steps - 1;
        for j in n0..n0 + n {
            let o1 = mtp_forward_with(
                SHIPPED_OP_ORDER, B2::get(), w, head(&fx), &mut sc, HcIn::Host(&h[(j - 1) * wide..j * wide]), &toks[j..j + 1], j,
                MtpNeed::Draft { logits: false }, &fx.gpu,
            )
            .expect("depth-1 draft");
            if o1.argmax.expect("argmax") == toks[j + 1] {
                a1 += 1;
            }
            let own = d2h(o1.hc_out, wide);
            for (name, input, cnt) in [
                ("own", &own, &mut a_own),
                ("oracle", &h[j * wide..(j + 1) * wide].to_vec(), &mut a_oracle),
                ("zero", &zero, &mut a_zero),
            ] {
                let o2 = mtp_forward_with(
                    SHIPPED_OP_ORDER, B2::get(), w, head(&fx), &mut sc, HcIn::Host(input), &toks[j + 1..j + 2], j + 1,
                    MtpNeed::Draft { logits: false }, &fx.gpu,
                )
                .unwrap_or_else(|e| panic!("depth-2 draft ({name}): {e:?}"));
                if o2.argmax.expect("argmax") == toks[j + 2] {
                    *cnt += 1;
                }
            }
        }
        let r = |a: usize| a as f64 / n as f64;
        println!("MTP_CHAIN_AGREE input=own rate={:.4} n={n}", r(a_own));
        println!("MTP_CHAIN_AGREE input=oracle rate={:.4} n={n}", r(a_oracle));
        println!("MTP_CHAIN_AGREE input=zero rate={:.4} n={n}", r(a_zero));
        println!("MTP_CHAIN depth1_rate={:.4}", r(a1));
        assert!(a_own > a_zero, "chain stream does no better than zeros: own {a_own} <= zero {a_zero} of {n}");
        assert!(a_own > 0, "depth-2 agreement of the shipped chain input is 0 of {n}");
    }

    /// U17 (mtp2 track, `LAIATH_Q4M_MTP_BATCHED2`): the round-4 draft route against the pre-round-4 route on the
    /// cycle shapes, teacher-forced: per step j a catch-up batch of m = 1 + (j % 3) rows ending at row j (as after
    /// a verify of m rows), then one chained row fed this route's own stream. Variants: attn only, hc only, all parts.
    /// Prints `MTP_B2 variant=.. agree_batch=.. agree_chain=.. max_logit_diff=.. max_stream_diff=..` (`=0` means
    /// bit-identical). Asserts each variant's draft argmax agrees with the old route on >= 97% of the calls.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-forward", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn mtp_batched2_matches_old_route() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let wide = HC * w.hidden_size;
        let steps = 96usize;
        let tok = Tokenizer::from_gguf(&w.gguf).expect("tokenizer");
        let prompt = tok.encode(TEXT);
        let n0 = prompt.len();
        let (toks, h) = main_trace(&fx, &prompt, steps + 4);
        let on = |attn: bool, hc: bool| B2 { attn, hc, upload: true, dev: false, ple: false };
        // One run: per step (argmax batch, argmax chain, last-row logits of both calls, chained stream).
        let run = |b2: B2| -> Vec<(u32, u32, Vec<f32>, Vec<f32>, Vec<f32>)> {
            let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, 1024).expect("mtp scratch");
            sc.kv.zero_for_test().expect("zero kv");
            mtp_prefill_host(&fx, SHIPPED_OP_ORDER, &mut sc, &toks, &h, n0);
            let mut out = Vec::new();
            for j in n0..n0 + steps {
                let m = 1 + (j % 3);
                let p0 = j + 1 - m;
                let ob = mtp_forward_with(
                    SHIPPED_OP_ORDER, b2, w, head(&fx), &mut sc, HcIn::Host(&h[(p0 - 1) * wide..j * wide]), &toks[p0..=j], p0,
                    MtpNeed::Draft { logits: true }, &fx.gpu,
                )
                .expect("batch call");
                let s1 = d2h(unsafe { ob.hc_out.add((m - 1) * wide) }, wide);
                let oc = mtp_forward_with(
                    SHIPPED_OP_ORDER, b2, w, head(&fx), &mut sc, HcIn::Host(&s1), &toks[j + 1..j + 2], j + 1,
                    MtpNeed::Draft { logits: true }, &fx.gpu,
                )
                .expect("chain call");
                let s2 = d2h(oc.hc_out, wide);
                out.push((ob.argmax.unwrap(), oc.argmax.unwrap(), ob.logits.unwrap(), oc.logits.unwrap(), s2));
            }
            out
        };
        let base = run(B2::OFF);
        let maxd = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0.0f32, |m, (x, y)| {
            if x.to_bits() == y.to_bits() { m } else if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) }
        });
        for (name, b2) in [("attn", on(true, false)), ("hc", on(false, true)), ("all", on(true, true))] {
            let v = run(b2);
            let (mut ab, mut ac, mut dl, mut ds) = (0usize, 0usize, 0.0f32, 0.0f32);
            for (x, y) in base.iter().zip(&v) {
                ab += (x.0 == y.0) as usize;
                ac += (x.1 == y.1) as usize;
                dl = dl.max(maxd(&x.2, &y.2)).max(maxd(&x.3, &y.3));
                ds = ds.max(maxd(&x.4, &y.4));
            }
            println!(
                "MTP_B2 variant={name} steps={steps} agree_batch={ab} agree_chain={ac} max_logit_diff={dl:e} max_stream_diff={ds:e}"
            );
            let floor = (steps as f64 * 0.97).ceil() as usize;
            assert!(ab >= floor && ac >= floor, "variant {name}: draft argmax agrees on {ab} / {ac} of {steps} (< {floor})");
        }
    }
}
