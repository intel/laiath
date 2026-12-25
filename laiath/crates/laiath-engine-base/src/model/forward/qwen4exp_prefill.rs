// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp prefill (WP6a; plan C-PREFILL, C-HC, C-PLE, C-KV, C-GDNGATE; DA-16, DA-18, DA-19, DA-20).
//!
//! The decode body (`qwen4exp.rs`) batched over prompt rows. The prompt runs in body chunks of at most
//! `LAIATH_QWEN4EXP_PREFILL_M` rows (default 2048). Layer-major (default, `LAIATH_QWEN4EXP_LAYER_MAJOR`, C-B1):
//! each layer runs its mixer over ascending body sub-tiles, then MoE once over the whole call (T_L rows);
//! chunk-major (knob 0 or no arena fit, C-B4) sends each body chunk through all 48 layers before the next.
//! Per-token residual state is not recurrent (layer 0 INIT re-seeds it), so rows batch; recurrent state is
//! GDN state, PLE conv/history and KV only. Attention and MoE go through `fa_indexer_prefill` / `moe_prefill`.
//! Every rc != 0 is an `anyhow::bail!` naming op + rc.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::bf16w;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::ple as k7;

use crate::model::arch::qwen4exp::QWEN4EXP_PLE_LAYER;
use crate::model::arch::qwen4exp_ple::{
    gather_rows, ple_row_ids, PleParams, PLE_CONV_CHANNELS, PLE_EMB_LEN, PLE_N_HEADS,
};
use crate::model::forward_result::{DecodeOpts, ForwardResult};
use crate::model::gdn_state_pool::{QWEN4EXP_PLE_HISTORY, QWEN4EXP_PLE_STATE_ELEMS};
use crate::model::kernels::kernel_tier_once;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{LayerType, ModelWeights};

use super::qwen::layer_dispatch::gdn_forward;
use super::qwen4exp::{decode_step_qwen4exp, ple_history_sync};
use super::qwen4exp_attn::fa_indexer_prefill;
use super::qwen4exp_moe::{moe_prefill, moe_prefill_preload, Qwen4ExpMoePrefillScratch};

const HC: usize = 4;
const HC_LOW_RANK: usize = 320;
/// BF16 GGUF dtype id (K4 `quant_matvec_batched(30, ..)`).
const DTYPE_BF16: u32 = 30;
/// IQ4_XS: `output.weight`.
const DTYPE_IQ4_XS: u32 = 23;
// 2048: twin run profiling/twin (S1-perf WP4) cut h2d_bytes 599 GB -> 380 GB, prefill 88.95 -> 94.97 tok/s.
const DEFAULT_PREFILL_M: usize = 2048;

/// Body chunk rows: `LAIATH_QWEN4EXP_PREFILL_M`, read once; unset, unparsable or < 1 gives 2048.
pub(crate) fn prefill_m_body() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LAIATH_QWEN4EXP_PREFILL_M")
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .filter(|&v| v >= 1)
            .map_or(DEFAULT_PREFILL_M, |v| v as usize)
    })
}

/// Staging bytes counted in the C-B4 fit sum (plan-approach-v2 B, "Scratch at T_L=4096").
const STAGING_BYTES: u64 = 96_665_600;
/// KD-6 tile rows used to bound the meta capacity (see `qwen4exp_moe.rs` `kd6_meta_capacity`); 1 = upper bound.
const META_TILE_UPPER_BOUND: usize = 1;

/// `prefill_arena_reserve_bytes` handed over by `lib.rs` after boot sizing (unset -> the fit check fails).
static ARENA_RESERVE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
/// Device bytes of the mixer `ScratchBuffers` measured at their allocation (tracker delta).
static MIXER_SCRATCH_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records the prefill arena reserve for the C-B4 fit check (first call wins).
pub fn set_prefill_arena_reserve(bytes: u64) {
    let _ = ARENA_RESERVE.set(bytes);
}

/// `LAIATH_QWEN4EXP_LAYER_MAJOR`: unset -> (true, "default"); "0" -> (false, "env"); anything else -> (true, "env").
fn parse_layer_major(v: Option<&str>) -> (bool, &'static str) {
    match v.map(str::trim) {
        None | Some("") => (true, "default"),
        Some("0") => (false, "env"),
        Some(_) => (true, "env"),
    }
}

/// Knob read once; prints the once-per-boot line.
fn layer_major_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let (on, source) = parse_layer_major(std::env::var("LAIATH_QWEN4EXP_LAYER_MAJOR").ok().as_deref());
        eprintln!("[qwen4exp_prefill] layer_major={} source={source}", on as u8);
        on
    })
}

/// Alignment of every union offset (WP9, C-B5).
const PF_UNION_ALIGN: usize = 4096;

/// `LAIATH_QWEN4EXP_PF_UNION`: same rules as `parse_layer_major` (unset/empty -> on/"default"; "0" -> off/"env").
fn parse_pf_union(v: Option<&str>) -> (bool, &'static str) {
    parse_layer_major(v)
}

/// Knob read once; prints the once-per-boot line.
fn pf_union_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let (on, source) = parse_pf_union(std::env::var("LAIATH_QWEN4EXP_PF_UNION").ok().as_deref());
        eprintln!("[qwen4exp_prefill] pf_union={} source={source}", on as u8);
        on
    })
}

/// Byte offsets of the prefill scratch union (WP9, C-B5). Phase A (`xn gate key emb val`) is dead during
/// `moe_prefill`; phase B (`down gu gu_bf16`) is live only inside it. Both phases start at 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PfUnion {
    pub xn: usize,
    pub gate: usize,
    pub key: usize,
    pub emb: usize,
    pub val: usize,
    pub down: usize,
    pub gu: usize,
    pub gu_bf16: usize,
    pub bytes: usize,
}

/// The one source of the union offsets and of the fit term.
pub(crate) fn pf_union_layout(t: usize, hidden: usize, k: usize, ffn: usize) -> PfUnion {
    let al = |n: usize| n.next_multiple_of(PF_UNION_ALIGN);
    let (f, h) = (std::mem::size_of::<f32>(), std::mem::size_of::<u16>());
    let mut a = 0usize;
    let mut place_a = |len: usize| {
        let off = a;
        a = al(a + len);
        off
    };
    let xn = place_a(t * HC * hidden * f);
    let gate = place_a(t * HC * hidden * f);
    let key = place_a(t * PLE_CONV_CHANNELS * f);
    let emb = place_a(t * PLE_EMB_LEN * f);
    let val = place_a(t * hidden * f);
    let mut b = 0usize;
    let mut place_b = |len: usize| {
        let off = b;
        b = al(b + len);
        off
    };
    let down = place_b(t * k * hidden * f);
    let gu = place_b(t * k * ffn * f);
    let gu_bf16 = place_b(t * k * ffn * h);
    PfUnion { xn, gate, key, emb, val, down, gu, gu_bf16, bytes: a.max(b) }
}

/// Non-owning `T` view of `count` elements at byte `off` of `union`; the range check holds in release builds
/// (`borrow_bytes` checks in debug builds only).
pub(crate) fn union_view<T: Copy>(union: &DeviceBuffer<u8>, off: usize, count: usize) -> Result<DeviceBuffer<T>> {
    let need = count * std::mem::size_of::<T>();
    anyhow::ensure!(
        off + need <= union.size_bytes(),
        "qwen4exp prefill union view out of range: off={off} bytes={need} union_bytes={}",
        union.size_bytes()
    );
    Ok(DeviceBuffer::<T>::borrow_bytes(union, off, count))
}

/// Device bytes of one call at `t_l` rows: persistent prefill scratch, MoE prefill scratch, staging, mixer scratch.
fn fit_bytes(t_l: usize, hidden: usize, n_experts: usize, k: usize, ffn: usize, mixer_bytes: u64) -> u64 {
    fit_bytes_for(t_l, hidden, n_experts, k, ffn, mixer_bytes, pf_union_enabled())
}

/// `fit_bytes` with the union path chosen by `union_on`: on, the 5 phase-A and 3 phase-B buffers are replaced by
/// the union region; off, the sum of the 8 buffers stays (pre-WP9).
fn fit_bytes_for(
    t_l: usize, hidden: usize, n_experts: usize, k: usize, ffn: usize, mixer_bytes: u64, union_on: bool,
) -> u64 {
    let f = std::mem::size_of::<f32>();
    let persistent = t_l
        * (3 * HC * hidden + 3 * hidden + 2 * HC + HC_LOW_RANK + PLE_EMB_LEN + PLE_CONV_CHANNELS + HC)
        * f;
    let mk = t_l * k;
    let meta = 24 * n_experts + 4 * mk + 8 + 12 * (n_experts + mk.div_ceil(META_TILE_UPPER_BOUND)) + 8 * mk
        + super::qwen4exp_moe::KD6_META_SLACK;
    let moe = f * (t_l * n_experts + mk * ffn + mk * hidden + 2 * t_l * ffn + t_l * hidden + t_l)
        + 28 * mk
        + 8 * mk // topk_idx (i32) + topk_w (f32), device top-k route (RT-235)
        + 4 * mk * std::mem::size_of::<i32>()
        + 2 * t_l * hidden
        + 2 * mk * ffn
        + meta;
    let owned = (persistent + moe) as u64;
    if !union_on {
        return owned + STAGING_BYTES + mixer_bytes;
    }
    // Drop the 8 union-held buffers from the owned sum, add the union region.
    let phase_a = f * t_l * (2 * HC * hidden + hidden + PLE_EMB_LEN + PLE_CONV_CHANNELS);
    let phase_b = f * mk * hidden + f * mk * ffn + std::mem::size_of::<u16>() * mk * ffn;
    owned - (phase_a + phase_b) as u64 + pf_union_layout(t_l, hidden, k, ffn).bytes as u64 + STAGING_BYTES + mixer_bytes
}

/// C-B4: the sum must fit in the reserve; an unset reserve never fits.
fn fit_ok(bytes: u64, reserve: Option<u64>) -> bool {
    reserve.is_some_and(|r| bytes <= r)
}

/// C-B4 rev. t137: T_L = `total` when it fits, else the largest multiple of `m_b` below `total` that fits.
fn pick_t_l(total: usize, m_b: usize, reserve: Option<u64>, fit: impl Fn(usize) -> u64) -> Option<usize> {
    if fit_ok(fit(total), reserve) {
        return Some(total);
    }
    let m_b = m_b.max(1);
    let mut k = (total.saturating_sub(1)) / m_b;
    while k >= 1 {
        let t = k * m_b;
        if fit_ok(fit(t), reserve) {
            return Some(t);
        }
        k -= 1;
    }
    None
}

/// (layer_major, reason): env 0 -> chunk_major/env; no fit -> chunk_major/fit; else layer_major/none.
fn decide_mode(knob_on: bool, fit: bool) -> (bool, &'static str) {
    if !knob_on {
        (false, "env")
    } else if !fit {
        (false, "fit")
    } else {
        (true, "none")
    }
}

/// Ascending `(r0, n)` sub-tiles of `t_l` rows with at most `m_b` rows each.
fn sub_tiles(t_l: usize, m_b: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..t_l).step_by(m_b.max(1)).map(move |r0| (r0, (t_l - r0).min(m_b.max(1))))
}

/// Device scratch of one qwen4exp prefill body chunk (up to `m_cap` rows), stored in `ScratchBuffers::qwen4exp_pf`.
pub struct Qwen4ExpPrefillScratch {
    /// `[m, hc, hidden]` residual streams, normed streams, up-projection gate.
    pub(crate) res: DeviceBuffer<f32>,
    /// With the union on, `xn`, `gate`, `val`, `emb`, `key` are non-owning phase-A views of `union` (WP9, C-B5).
    pub(crate) xn: DeviceBuffer<f32>,
    pub(crate) gate: DeviceBuffer<f32>,
    /// `[m, hc]` ping-pong inject logits.
    pub(crate) inj: [DeviceBuffer<f32>; 2],
    /// `[m, 320]` low-rank activation.
    pub(crate) lo: DeviceBuffer<f32>,
    /// `[m, hidden]` collapsed stream, block output (the embedding at layer 0), PLE value.
    pub(crate) mixed: DeviceBuffer<f32>,
    pub(crate) block_out: DeviceBuffer<f32>,
    /// WP-S1q26e: `[m]` device copy of the token ids of the embedding gather (trunk pass and head fill tile; blocking upload).
    pub(crate) ids_dev: DeviceBuffer<i32>,
    pub(crate) val: DeviceBuffer<f32>,
    /// PLE: gathered rows `[m, 2560]`, K4 key `[m, 10240]`, K7 gate `[m, 4]`.
    emb: DeviceBuffer<f32>,
    key: DeviceBuffer<f32>,
    ple_gate: DeviceBuffer<f32>,
    emb_host: Vec<f32>,
    /// The union region (None: knob 0, owned buffers) and its layout at `m_cap` rows.
    union: Option<DeviceBuffer<u8>>,
    layout: PfUnion,
    /// MoE prefill scratch (no `ScratchBuffers` slot exists for it).
    moe: Option<Qwen4ExpMoePrefillScratch>,
    pub(crate) hidden: usize,
    k: usize,
    ffn: usize,
    pub(crate) m_cap: usize,
}

impl Qwen4ExpPrefillScratch {
    fn alloc(gpu: &GpuDevice, hidden: usize, m: usize, k: usize, ffn: usize, union_on: bool) -> Result<Self> {
        let layout = pf_union_layout(m, hidden, k, ffn);
        let (union, xn, gate, key, emb, val) = if union_on {
            let u = gpu.alloc::<u8>(layout.bytes)?;
            let xn = union_view::<f32>(&u, layout.xn, m * HC * hidden)?;
            let gate = union_view::<f32>(&u, layout.gate, m * HC * hidden)?;
            let key = union_view::<f32>(&u, layout.key, m * PLE_CONV_CHANNELS)?;
            let emb = union_view::<f32>(&u, layout.emb, m * PLE_EMB_LEN)?;
            let val = union_view::<f32>(&u, layout.val, m * hidden)?;
            (Some(u), xn, gate, key, emb, val)
        } else {
            (
                None,
                gpu.alloc::<f32>(m * HC * hidden)?,
                gpu.alloc::<f32>(m * HC * hidden)?,
                gpu.alloc::<f32>(m * PLE_CONV_CHANNELS)?,
                gpu.alloc::<f32>(m * PLE_EMB_LEN)?,
                gpu.alloc::<f32>(m * hidden)?,
            )
        };
        Ok(Self {
            res: gpu.alloc::<f32>(m * HC * hidden)?,
            xn,
            gate,
            inj: [gpu.alloc::<f32>(m * HC)?, gpu.alloc::<f32>(m * HC)?],
            lo: gpu.alloc::<f32>(m * HC_LOW_RANK)?,
            mixed: gpu.alloc::<f32>(m * hidden)?,
            block_out: gpu.alloc::<f32>(m * hidden)?,
            ids_dev: gpu.alloc::<i32>(m)?,
            val,
            emb,
            key,
            ple_gate: gpu.alloc::<f32>(m * HC)?,
            emb_host: vec![0.0; m * PLE_EMB_LEN],
            union,
            layout,
            moe: None,
            hidden,
            k,
            ffn,
            m_cap: m,
        })
    }

    /// Reallocates on a larger `m_cap`, a different hidden size, k, ffn or union mode.
    pub fn ensure(
        slot: &mut Option<Self>, gpu: &GpuDevice, hidden: usize, m_cap: usize, k: usize, ffn: usize,
        union_on: bool,
    ) -> Result<()> {
        if slot.as_ref().is_some_and(|s| {
            s.hidden == hidden && s.m_cap >= m_cap && s.k == k && s.ffn == ffn && s.union.is_some() == union_on
        }) {
            return Ok(());
        }
        *slot = None;
        *slot = Some(Self::alloc(gpu, hidden, m_cap, k, ffn, union_on)?);
        Ok(())
    }
}

/// The per-call `[qwen4exp_prefill] mode=...` echo; prints `head plan_us=<n>` when dropped (end of the call or an error).
struct PrefillEchoLine {
    head: String,
    plan_us: u64,
}

impl Drop for PrefillEchoLine {
    fn drop(&mut self) {
        eprintln!("{} plan_us={}", self.head, self.plan_us);
    }
}

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp prefill {op} failed rc={rc}");
    }
    Ok(())
}

/// Push `tok` and keep the last `keep` tokens (same rule as `Session::ple_history_push`).
fn push_keep(hist: &mut Vec<u32>, tok: u32, keep: usize) {
    hist.push(tok);
    if hist.len() > keep {
        let drop = hist.len() - keep;
        hist.drain(..drop);
    }
}

/// DA-16 (host only): PLE row ids of a chunk, token by token in decode order: ids from `ple_row_ids(hist ++ tok)`,
/// then `tok` is pushed (keep 2) to both history carriers.
fn ple_chunk_row_ids(
    sess_hist: &mut Vec<u32>, gc_hist: &mut Vec<u32>, tokens: &[u32], params: &PleParams,
) -> Vec<[i32; PLE_N_HEADS]> {
    let mut out = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let mut h = sess_hist.clone();
        h.push(tok);
        out.push(ple_row_ids(&h, params));
        push_keep(sess_hist, tok, QWEN4EXP_PLE_HISTORY);
        push_keep(gc_hist, tok, QWEN4EXP_PLE_HISTORY);
    }
    out
}

/// K5 step A over rows `[r0, r0 + n)`: residual update + grouped norm + inject logits. `block_out` is already
/// offset to row `r0` by the caller (null in NORM_ONLY mode).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn hc_a(
    s: &Qwen4ExpPrefillScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, with_xn: bool, inj_out: bool, eps: f32, r0: usize, n: usize,
) -> Result<()> {
    let wide = r0 * HC * s.hidden;
    let rc = unsafe {
        k5::laiath_esimd_hc_combine_norm(
            mode,
            s.res.as_mut_ptr().add(wide),
            block_out,
            s.inj[p].as_ptr().add(r0 * HC),
            gamma,
            w_inject,
            if with_xn { s.xn.as_mut_ptr().add(wide) } else { std::ptr::null_mut() },
            std::ptr::null_mut(),
            if inj_out { s.inj[1 - p].as_mut_ptr().add(r0 * HC) } else { std::ptr::null_mut() },
            n as i32,
            HC as i32,
            s.hidden as i32,
            eps,
        )
    };
    check_rc("hc_combine_norm", rc)?;
    kernel_tier_once("hc_mix", "f32", "fast");
    Ok(())
}

/// K5 steps B-E over rows `[r0, r0 + n)`: down (BF16), low-rank act, up, collapse into `out` (offset to `r0`).
/// One row uses the decode matvec; several rows use the BF16 GEMM.
pub(crate) unsafe fn hc_bcde(
    s: &Qwen4ExpPrefillScratch, w_down: *const u16, w_up: *const u16, out: *mut f32, r0: usize, n: usize,
) -> Result<()> {
    let wide = HC * s.hidden;
    let xn = unsafe { s.xn.as_ptr().add(r0 * wide) };
    let lo = unsafe { s.lo.as_mut_ptr().add(r0 * HC_LOW_RANK) };
    let gate = unsafe { s.gate.as_mut_ptr().add(r0 * wide) };
    let (nr, wd, lr) = (HC_LOW_RANK as i32, wide as i32, HC_LOW_RANK as i32);
    check_rc("hc down", unsafe {
        if n == 1 {
            bf16w::laiath_bf16w_matvec_f32io_m(w_down, xn, lo, 1, nr, wd)
        } else {
            crate::model::utils::bf16w_gemm_dpas(w_down, xn, lo, n as i32, nr, wd)
        }
    })?;
    check_rc("hc lowrank_act", unsafe {
        k5::laiath_esimd_hc_lowrank_act(lo, std::ptr::null_mut(), (n * HC_LOW_RANK) as i32, HC as i32)
    })?;
    check_rc("hc up", unsafe {
        if n == 1 {
            bf16w::laiath_bf16w_matvec_f32io_m(w_up, lo, gate, 1, wd, lr)
        } else {
            crate::model::utils::bf16w_gemm_dpas(w_up, lo, gate, n as i32, wd, lr)
        }
    })?;
    check_rc("hc_pre", unsafe {
        k5::laiath_esimd_hc_pre(xn, gate, out, std::ptr::null_mut(), n as i32, HC as i32, s.hidden as i32)
    })
}

/// PLE at layer 1 over a chunk of `m` rows (C-PLE): host row ids and gather, K4 key/value, K7 on the residual.
#[allow(clippy::too_many_arguments)]
fn ple_block(
    weights: &ModelWeights,
    g4: &crate::model::arch::qwen4exp::Qwen4ExpGlobals,
    q4: &crate::model::arch::qwen4exp::Qwen4ExpLayerWeights,
    ple_ids: &[[i32; PLE_N_HEADS]],
    gc: &mut GpuSessionCache,
    s: &mut Qwen4ExpPrefillScratch,
    eps: f32,
) -> Result<()> {
    let m = ple_ids.len();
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

    // Row ids were formed at chunk entry (and issued to the prefetcher before layer 0).
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
        let rows = pf.collect_prefill(ple_ids).map_err(|e| anyhow::anyhow!("qwen4exp PLE prefetch: {e}"))?;
        s.emb_host[..m * PLE_EMB_LEN].copy_from_slice(&rows);
    } else {
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4exp PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        for (i, row_ids) in ple_ids.iter().enumerate() {
            gather_rows(table, g4.ple.row_bytes, row_ids, &mut s.emb_host[i * PLE_EMB_LEN..(i + 1) * PLE_EMB_LEN])
                .map_err(|e| anyhow::anyhow!("qwen4exp PLE gather: {e}"))?;
        }
    }
    s.emb.copy_from_host(&s.emb_host[..m * PLE_EMB_LEN])?;

    let hidden = s.hidden;
    check_rc("ple key gemm", unsafe {
        crate::model::utils::quant_matvec_batched_gq(
            DTYPE_BF16, ple_key.as_ptr(), &None, s.emb.as_ptr(), s.key.as_mut_ptr(),
            m as i32, (HC * hidden) as i32, PLE_EMB_LEN as i32,
            crate::model::utils::IQ_GEMM_GRAIN,
        )
    })?;
    check_rc("ple value gemm", unsafe {
        crate::model::utils::quant_matvec_batched_gq(
            DTYPE_BF16, ple_value.as_ptr(), &None, s.emb.as_ptr(), s.val.as_mut_ptr(),
            m as i32, hidden as i32, PLE_EMB_LEN as i32,
            crate::model::utils::IQ_GEMM_GRAIN,
        )
    })?;
    let rc = unsafe {
        k7::laiath_ple_mix_f32(
            s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
            conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr(),
            m as i32, HC as i32, hidden as i32, 4, 3, eps,
        )
    };
    check_rc("ple_mix", rc)?;
    kernel_tier_once("ple_mix", "f32", "fast");
    Ok(())
}

/// Whether the prefill tile at position `_tpos` runs the GDN conv with the resident history: always
/// (a tile at pos 0 must still write its tail back; V12, Q2). Position-independent by design.
#[inline]
fn gdn_conv_use_history(_tpos: usize) -> bool {
    true
}

/// Swap the GDN state of layer `gdn_idx` between the cache and the scratch (as decode does); an involution.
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

/// One hook call of [`prefill_qwen4exp_with`] (C-HOOK): `m` rows at `[pos0, pos0 + m)` of one prefill pass with
/// tokens `ids` and the post-last-layer residual rows after the head COMBINE (device pointer, `[m, 4 * hidden]`
/// f32, row 0 = position `pos0`; valid only during the call).
pub(crate) struct ChunkRowsE<'a> {
    pub(crate) pos0: usize,
    pub(crate) ids: &'a [u32],
    pub(crate) m: usize,
    pub(crate) hc_rows: *const f32,
}

/// Prefill `input_ids` at `start_pos` (== `session.pos`) and return the last-row logits / hidden.
pub fn prefill_qwen4exp(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
) -> Result<ForwardResult, anyhow::Error> {
    prefill_qwen4exp_with(weights, input_ids, session, gpu, gpu_cache, start_pos, None)
}

/// [`prefill_qwen4exp`] with the read-only per-pass hook (C-HOOK). With a hook, after the last layer of every pass
/// the head COMBINE runs over the pass's rows `[0, m)` and the hook receives them; the last pass's head then runs
/// `hc_bcde` + LM head on row m-1 of that COMBINE (no second COMBINE), so the last logits equal the unhooked ones.
/// `None` runs today's code unchanged. A hook with a single token at `start_pos > 0` (the decode step, which has no
/// rows to hand over) is an Err.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_qwen4exp_with(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    mut hook: Option<&mut dyn FnMut(ChunkRowsE<'_>) -> Result<()>>,
) -> Result<ForwardResult, anyhow::Error> {
    let Some(gc) = gpu_cache else {
        bail!("qwen4exp prefill needs a GpuSessionCache");
    };
    let total = input_ids.len();
    anyhow::ensure!(total > 0, "qwen4exp prefill: input_ids must not be empty");
    anyhow::ensure!(session.pos == start_pos, "qwen4exp prefill: session.pos {} != start_pos {start_pos}", session.pos);
    anyhow::ensure!(
        start_pos + total <= session.max_context,
        "context overflow: {} + {total} > {}", start_pos, session.max_context
    );

    // m == 1 at pos > 0 is the decode step (no second 1-row path).
    if total == 1 && start_pos > 0 {
        anyhow::ensure!(hook.is_none(), "qwen4exp prefill: a hook cannot take the one-row decode step (start_pos > 0)");
        let r = decode_step_qwen4exp(weights, input_ids[0], session, gpu, Some(gc), DecodeOpts::default())?;
        return Ok(ForwardResult { next_token: None, logprobs: None, ..r });
    }

    let Some(g4) = weights.qwen4exp.as_ref() else {
        bail!("qwen4exp prefill: model has no qwen4exp globals");
    };
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    // `m_cap` is the mixer sub-tile M_B (same value in both modes); `t_cap` rows are the T_L of one pass.
    let m_cap = total.min(prefill_m_body());

    // DA-16: restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);

    // Generic chunked scratch (prefill.rs `gc.chunked_scratch` pattern).
    let reuse = gc.chunked_scratch.is_some() && gc.chunked_scratch_seq_len >= m_cap;
    // dGPU 3-tier: a dropped cache hands its scratch to the engine-wide spare (`spare_scratch_offer`), and every
    // request here builds a new cache. Take that spare (only one this prefill allocated: `qwen4exp_pf` set, no
    // FA-donor shrink) or free it before a fresh alloc, so one prefill scratch stays resident, as the arena
    // reserve of the KV budget assumes; a second ~1.8 GB copy ran the device out of memory on the next prompt.
    let spare = if reuse {
        None
    } else {
        use crate::model::session_cache::{spare_scratch_take, SpareFlavor};
        let mtp_cap = gc.mtp_bp_reserve_cap;
        let fit = spare_scratch_take(SpareFlavor::Chunked, |cap, mcap| cap >= m_cap && mcap >= mtp_cap)
            .filter(|(b, _)| b.qwen4exp_pf.is_some());
        if fit.is_none() {
            drop(spare_scratch_take(SpareFlavor::Chunked, |_, _| true));
        }
        fit
    };
    let mut buf = if reuse {
        gc.chunked_scratch.take().expect("checked is_some")
    } else if let Some((b, cap)) = spare {
        gc.chunked_scratch_seq_len = cap.max(gc.chunked_scratch_seq_len);
        b
    } else {
        let mtp_bp_reserve = if gc.mtp_bp_reserve_cap > 0 {
            crate::model::scratch::mtp_bp_layout_for_weights(weights, gc.mtp_bp_reserve_cap).bytes
        } else {
            0
        };
        gc.chunked_scratch = None;
        let before = laiath_kernels::vram_tracker::snapshot().0;
        let b = ScratchBuffers::alloc_soa_opt(
            gpu, crate::model::forward::gemma4::prefill_dense_m_bucket(m_cap), 1, weights,
            /*allow_fadonor=*/ false, mtp_bp_reserve,
        )?;
        let grown = laiath_kernels::vram_tracker::snapshot().0.saturating_sub(before) as u64;
        MIXER_SCRATCH_BYTES.store(grown, std::sync::atomic::Ordering::Relaxed);
        b
    };

    // C-B4: layer-major over the whole call when the knob is on and the scratch fits the prefill arena.
    let knob_on = layer_major_enabled();
    let mixer_bytes = MIXER_SCRATCH_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    let fit_at = |t: usize| {
        fit_bytes(t, hidden, weights.n_experts, weights.n_experts_used, weights.intermediate_size, mixer_bytes)
    };
    let reserve = ARENA_RESERVE.get().copied();
    let m_b = prefill_m_body();
    let pick = pick_t_l(total, m_b, reserve, fit_at);
    let (layer_major, reason) = decide_mode(knob_on, pick.is_some());
    let t_cap = if layer_major { pick.expect("layer_major implies a T_L") } else { m_cap };
    let bytes = if layer_major { fit_at(t_cap) } else { fit_at(total) };
    // The line prints from the `PrefillEchoLine` drop guard on every exit, including an `ensure` Err.
    // `ensure` allocates the union path iff `pf_union_enabled()` (`s.union.is_some() == union_on`), so the value is the one allocated (DA-28).
    let union_on = pf_union_enabled();
    // WP11: the line ends with ` plan_us=<n>` (the plan builder's host time of this call), known only at the end, so the
    // guard prints on every exit: an allocation failure or error still emits it (plan_us=0 then).
    let mut echo = PrefillEchoLine {
        head: format!(
            "[qwen4exp_prefill] mode={} m={total} fit={} bytes={bytes} reserve={} reason={reason} t_l={t_cap} m_b={m_b} union={}",
            if layer_major { "layer_major" } else { "chunk_major" },
            pick.is_some() as u8,
            reserve.unwrap_or(0),
            union_on as u8,
        ),
        plan_us: 0,
    };
    Qwen4ExpPrefillScratch::ensure(
        &mut buf.qwen4exp_pf, gpu, hidden, t_cap, weights.n_experts_used, weights.intermediate_size,
        union_on,
    )?;
    let mut s = buf.qwen4exp_pf.take().expect("qwen4exp_pf ensured");
    // Phase B of the union at `s.m_cap >= t_cap` rows always holds the MoE views.
    let layout = s.layout;
    let donor = s.union.as_ref().map(|u| (u, &layout));
    Qwen4ExpMoePrefillScratch::ensure(
        &mut s.moe, gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden, t_cap,
        donor,
    )?;
    let mut ms = s.moe.take().expect("moe prefill scratch ensured");

    let mut last_logits: Vec<f32> = Vec::new();
    let mut last_hidden: Vec<f32> = Vec::new();
    let mut done = 0usize;
    while done < total {
        // One pass = T_L rows: the whole call (layer-major) or one body chunk (chunk-major).
        let m = (total - done).min(t_cap);
        let pos0 = start_pos + done;
        let ids = &input_ids[done..done + m];
        let is_last = done + m == total;

        // Embedding of the chunk (device gather, WP-S1q26e) -> block_out; layer 0 INIT broadcasts it to every stream.
        // The ids upload is a blocking 4 B/row copy into `s.ids_dev` (the previous pass's gather is ordered before it
        // on the in-order queue, like the block_out copy it replaces), so no pinned stage and no WAR hazard.
        {
            let mut staged = false;
            super::qwen4exp_verify::embed_gather_rows(weights, ids, &s.ids_dev, None, &mut staged, s.block_out.as_mut_ptr())?;
        }

        // C-PF: PLE row ids of the whole chunk are formed here and gathered in the background while
        // the GPU runs layer 0; the PLE layer collects them.
        let ple_ids = ple_chunk_row_ids(&mut session.ple_history, &mut gc.ple_history, ids, &g4.ple_params);
        if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
            pf.issue(ple_ids.clone());
        }

        let p = 0usize;
        let mut block_prev: *const f32 = s.block_out.as_ptr();
        for il in 0..weights.n_layers {
            let layer = &weights.layers[il];
            let Some(q4) = layer.qwen4exp.as_ref() else {
                bail!("qwen4exp layer {il}: no qwen4exp layer weights");
            };
            // C-B3 step 0 (layer-major only): copy this layer's routing-free first 2*G host-tier experts into the
            // staging sets before the mixer runs; the chunk-major fallback does no preload.
            if layer_major {
                moe_prefill_preload(weights, il, m, &mut ms, gpu)?;
            }
            let w_up_attn = q4.hc_attn_up.as_ptr() as *const u16;
            let w_down_attn = q4.hc_attn_down.as_ptr() as *const u16;
            let w_inj_attn = q4.hc_attn_inject.as_ptr() as *const u16;

            let np = std::ptr::null();
            // PLE layer: the combine runs over every sub-tile, then PLE over all T_L rows (conv state in row order).
            if il == QWEN4EXP_PLE_LAYER {
                for (r0, n) in sub_tiles(m, m_cap) {
                    unsafe {
                        hc_a(
                            &s, k5::HC_MODE_COMBINE, block_prev.add(r0 * hidden), p, np, std::ptr::null(),
                            false, false, eps, r0, n,
                        )?;
                    }
                }
                ple_block(weights, g4, q4, &ple_ids, gc, &mut s, eps)?;
            }
            let multi_tile = m > m_cap;
            // C-B1: mixer and FFN mix over ascending M_B sub-tiles; p is the same at layer start and end.
            let p1 = 1 - p;
            for (r0, n) in sub_tiles(m, m_cap) {
            let tpos = pos0 + r0;
            if r0 == 0 || multi_tile {
                // Positions [tpos .. tpos + n] on the 3 axes.
                let flat: Vec<i32> = (tpos as i32..(tpos + n) as i32).collect();
                buf.positions.copy_from_host(&[flat.clone(), flat.clone(), flat].concat())?;
            }

            // ---- mixer mix (A-E) ----
            unsafe {
                if il == 0 {
                    hc_a(&s, k5::HC_MODE_INIT, block_prev.add(r0 * hidden), p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, r0, n)?;
                } else if il == QWEN4EXP_PLE_LAYER {
                    hc_a(&s, k5::HC_MODE_NORM_ONLY, np, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, r0, n)?;
                } else {
                    hc_a(&s, k5::HC_MODE_COMBINE, block_prev.add(r0 * hidden), p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, r0, n)?;
                }
                hc_bcde(&s, w_down_attn, w_up_attn, buf.scratch.as_mut_ptr(), r0, n)?;
            }

            // ---- mixer ----
            if layer.layer_type == LayerType::Gdn {
                let gdn = layer
                    .gdn
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("qwen4exp layer {il}: GDN layer without GdnWeights"))?;
                let gdn_idx = gc.sub_idx(il);
                gc.flush_gdn_f32_shadow();
                gdn_swap(&mut buf, gc, gdn_idx);
                // f32 path (DA-18): no bf16 forcing; scratch_bf16_live false.
                // use_conv_history always true: the multi-row conv must read the resident conv tail and write
                // the new one back (zero at pos 0, like the recurrent state), else a tile at tpos = 0 leaves the
                // tail unwritten and the next tile / decode reads a stale history (V12, Q2).
                let r = gdn_forward(
                    gdn, weights, &mut buf, n, gpu, il, None, true, gdn_conv_use_history(tpos), false,
                );
                gdn_swap(&mut buf, gc, gdn_idx);
                r?;
            } else {
                // Hazard: `fa_forward_kv_only` takes the FA_Q_BF16 route (m > 64, bf16 shadow present, Q6_K/Q8_0
                // attn_q) and the gate-apply goes bf16 when `attn_out_bf16` exists; `fa_indexer_prefill` reads the
                // f32 buffers only. Hide both shadows for the call; the f32 buffers stay canonical.
                let sb = buf.scratch_bf16.take();
                let ob = buf.attn_out_bf16.take();
                let r = fa_indexer_prefill(weights, il, tpos, n, session.max_context, &mut buf, gpu, gc);
                buf.scratch_bf16 = sb;
                buf.attn_out_bf16 = ob;
                r?;
            }
            let mixer_out: *const f32 = buf.attn_out.as_ptr();

            // ---- FFN mix (A-E) + MoE ----
            unsafe {
                hc_a(
                    &s, k5::HC_MODE_COMBINE, mixer_out, p1, layer.post_attention_norm.as_ptr(),
                    q4.hc_ffn_inject.as_ptr() as *const u16, true, true, eps, r0, n,
                )?;
                hc_bcde(
                    &s, q4.hc_ffn_down.as_ptr() as *const u16, q4.hc_ffn_up.as_ptr() as *const u16,
                    s.mixed.as_mut_ptr().add(r0 * hidden), r0, n,
                )?;
            }
            }
            // Dense MoE row grain is the fixed default M_B, not the knob: a T_L pass then matches the default
            // chunk-major calls (C-B1, V18) and a pass's result does not depend on LAIATH_QWEN4EXP_PREFILL_M (V12).
            moe_prefill(weights, il, s.mixed.as_ptr(), s.block_out.as_mut_ptr(), m, DEFAULT_PREFILL_M, &mut ms, gpu)?;
            block_prev = s.block_out.as_ptr();
        }
        echo.plan_us += ms.take_plan_us();
        ms.echo_prefill_gather();

        // C-HOOK: the head COMBINE over every row of the pass, then the hook (read-only).
        let hooked = hook.is_some();
        if let Some(h) = hook.as_mut() {
            unsafe {
                hc_a(
                    &s, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(),
                    std::ptr::null(), true, false, eps, 0, m,
                )?;
            }
            (**h)(ChunkRowsE { pos0, ids, m, hc_rows: s.res.as_ptr() })?;
        }

        if is_last {
            // ---- head on the last row only (decode tail, m = 1) ----
            let r = m - 1;
            unsafe {
                // Hooked: row m-1 was already COMBINEd above (a second COMBINE would apply it twice).
                if !hooked {
                    hc_a(
                        &s, k5::HC_MODE_COMBINE, block_prev.add(r * hidden), p, weights.output_norm.as_ptr(),
                        std::ptr::null(), true, false, eps, r, 1,
                    )?;
                }
                hc_bcde(
                    &s, g4.output_hc_down.as_ptr() as *const u16, g4.output_hc_up.as_ptr() as *const u16,
                    s.mixed.as_mut_ptr().add(r * hidden), r, 1,
                )?;
            }
            let last_row = unsafe { s.mixed.as_ptr().add(r * hidden) };
            let rc = unsafe {
                crate::model::utils::quant_matvec(
                    DTYPE_IQ4_XS, weights.output.as_ptr(), &None, last_row, buf.logits.as_mut_ptr(),
                    vocab as i32, hidden as i32,
                )
            };
            check_rc("LM head", rc)?;
            last_logits = vec![0.0f32; vocab];
            buf.logits.copy_to_host(&mut last_logits)?;
            last_hidden = vec![0.0f32; hidden];
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                    last_hidden.as_mut_ptr() as *mut u8,
                    last_row as *const u8,
                    (hidden * std::mem::size_of::<f32>()) as i64,
                );
            }
        }

        session.pos += m;
        done += m;
    }

    s.moe = Some(ms);
    buf.qwen4exp_pf = Some(s);
    gc.chunked_scratch_seq_len = gc.chunked_scratch_seq_len.max(m_cap);
    gc.chunked_scratch = Some(buf);
    Ok(ForwardResult {
        logits: last_logits,
        all_logits: None,
        hidden_state: Some(last_hidden),
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WP-S1q26e U2 (REPORT, no asserted number): host cost of the prefill embedding per 2048-row pass, measured first.
    /// Old path (test-only helper: `embed_lookup` CPU dequant + blocking `copy_from_host` of the f32 rows) vs the new
    /// path (blocking 4 B/row ids upload + device gather), for 2048 rows (1 pass) and 4096 rows (2 passes); median of 5
    /// after one warm-up, each timed region ends with a device sync. Prints `EMBED-PF rows=.. passes=.. cpu_ms=..
    /// dev_ms=.. threads=..`. The only assertion is that the two paths leave equal block_out bits.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn embed_prefill_timing() {
        use crate::model::forward::qwen4exp_rows::tests::{d2h_bits, load_trunk, prompt};
        let Some((gpu, weights)) = load_trunk() else { return };
        let hidden = weights.hidden_size;
        let mut slot: Option<Qwen4ExpPrefillScratch> = None;
        Qwen4ExpPrefillScratch::ensure(&mut slot, &gpu, hidden, DEFAULT_PREFILL_M, 4, 64, false).unwrap();
        let s = slot.unwrap();
        let sync = || {
            let _ = unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        };
        let old_pass = |ids: &[u32]| {
            let emb = crate::model::utils::embed_lookup(&weights.token_embd_cpu, 23, ids, hidden).unwrap();
            s.block_out.copy_from_host(&emb).unwrap();
            sync();
        };
        let new_pass = |ids: &[u32]| {
            let mut staged = false;
            super::super::qwen4exp_verify::embed_gather_rows(
                &weights, ids, &s.ids_dev, None, &mut staged, s.block_out.as_mut_ptr()).unwrap();
            sync();
        };
        let median = |f: &dyn Fn(&[u32]), all: &[u32]| -> f64 {
            let run = || {
                let t = std::time::Instant::now();
                for p in all.chunks(DEFAULT_PREFILL_M) {
                    f(p);
                }
                t.elapsed().as_secs_f64() * 1e3
            };
            run();
            let mut v: Vec<f64> = (0..5).map(|_| run()).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[2]
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        for rows in [2048usize, 4096] {
            let ids = prompt(rows);
            let last = &ids[rows - DEFAULT_PREFILL_M..];
            old_pass(last);
            let a = d2h_bits(s.block_out.as_ptr(), DEFAULT_PREFILL_M * hidden);
            new_pass(last);
            let b = d2h_bits(s.block_out.as_ptr(), DEFAULT_PREFILL_M * hidden);
            assert_eq!(a, b, "old and new embedding paths must leave equal block_out bits");
            let cpu_ms = median(&old_pass, &ids);
            let dev_ms = median(&new_pass, &ids);
            println!(
                "EMBED-PF rows={rows} passes={} cpu_ms={cpu_ms:.3} dev_ms={dev_ms:.3} threads={threads}",
                rows / DEFAULT_PREFILL_M
            );
        }
        println!("RAN embed_prefill_timing");
    }

    fn params() -> PleParams {
        PleParams {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            eos_token_id: 2,
            image_token_id: 3,
            layer_multipliers: [3, 5, 7],
            head_offsets: std::array::from_fn(|i| 1000 * i as u64),
            head_vocab_sizes: std::array::from_fn(|i| 997 + i as u64),
        }
    }

    /// V12 / Q2: the GDN conv1d over ascending tiles with the resident state (zero at pos 0, `use_conv_history`
    /// always true, as `prefill_qwen4exp` now calls it) equals the one-shot zero-pad conv over all rows, and the
    /// state ends as the last `k-1` input columns (the decode history). Negative control: the old call pattern
    /// (zero-pad, no writeback, on the tile at pos 0) leaves the state zero and the next tile differs.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_conv_tiles_carry_tail_from_pos0() {
        use laiath_kernels::elementwise as ew;
        const C: usize = 8;
        const K: usize = 4;
        const T: usize = 10;
        const T0: usize = 4; // first tile rows; second tile T - T0
        let gpu = GpuDevice::init().expect("gdn_conv_tiles_carry_tail_from_pos0: GPU init failed");
        let mut st = 12345u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let x: Vec<f32> = (0..C * T).map(|_| rnd()).collect(); // channels-first [C, T]
        let w: Vec<f32> = (0..C * K).map(|_| rnd()).collect();
        let tile = |r0: usize, n: usize| -> Vec<f32> {
            (0..C).flat_map(|c| x[c * T + r0..c * T + r0 + n].to_vec()).collect()
        };
        let wd = gpu.alloc::<f32>(C * K).unwrap();
        wd.copy_from_host(&w).unwrap();
        // Reference: one-shot zero-pad conv over all T rows.
        let xd = gpu.alloc::<f32>(C * T).unwrap();
        xd.copy_from_host(&x).unwrap();
        let yd = gpu.alloc::<f32>(C * T).unwrap();
        let rc = unsafe { ew::laiath_conv1d_depthwise(xd.as_ptr(), wd.as_ptr(), yd.as_mut_ptr(), C as i32, T as i32, K as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        let mut want = vec![0f32; C * T];
        yd.copy_to_host(&mut want).unwrap();
        // Runs the two tiles; `pos0_with_state` selects the fixed (true) or the old (false) call at tile 0.
        let run = |pos0_with_state: bool| -> (Vec<f32>, Vec<f32>) {
            let sd = gpu.alloc::<f32>(C * (K - 1)).unwrap();
            sd.copy_from_host(&vec![0f32; C * (K - 1)]).unwrap();
            let mut out = vec![0f32; C * T];
            for (r0, n) in [(0usize, T0), (T0, T - T0)] {
                let xt = gpu.alloc::<f32>(C * n).unwrap();
                xt.copy_from_host(&tile(r0, n)).unwrap();
                let yt = gpu.alloc::<f32>(C * n).unwrap();
                let rc = unsafe {
                    if r0 == 0 && !pos0_with_state {
                        ew::laiath_conv1d_depthwise(xt.as_ptr(), wd.as_ptr(), yt.as_mut_ptr(), C as i32, n as i32, K as i32)
                    } else {
                        ew::laiath_conv1d_depthwise_with_state(
                            xt.as_ptr(), wd.as_ptr(), yt.as_mut_ptr(), C as i32, n as i32, K as i32, sd.as_mut_ptr(), 1,
                        )
                    }
                };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut y = vec![0f32; C * n];
                yt.copy_to_host(&mut y).unwrap();
                for c in 0..C {
                    out[c * T + r0..c * T + r0 + n].copy_from_slice(&y[c * n..(c + 1) * n]);
                }
            }
            let mut s = vec![0f32; C * (K - 1)];
            sd.copy_to_host(&mut s).unwrap();
            (out, s)
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(p, q)| (p - q).abs() <= 1e-6);
        // The call site's decision (a revert to `tpos > 0` makes the pos-0 tile fail here).
        assert!(super::gdn_conv_use_history(0) && super::gdn_conv_use_history(T0), "call site must keep the history at tpos 0");
        let (got, tail) = run(super::gdn_conv_use_history(0));
        assert!(close(&got, &want), "tiled conv with the resident state differs from the one-shot conv");
        let want_tail: Vec<f32> = (0..C).flat_map(|c| x[c * T + T - (K - 1)..c * T + T].to_vec()).collect();
        assert_eq!(tail, want_tail, "conv state is not the last k-1 input columns");
        let (old, _) = run(false);
        assert!(!close(&old, &want), "negative control: the old pos-0 zero-pad call must break the next tile");
    }

    /// C-B4 knob: unset -> layer_major (default); "0" -> chunk_major reason=env. Positive control: the default
    /// must not decide chunk_major.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn layer_major_knob() {
        assert_eq!(parse_layer_major(None), (true, "default"));
        assert_eq!(parse_layer_major(Some("0")), (false, "env"));
        assert_eq!(parse_layer_major(Some("1")), (true, "env"));
        assert_eq!(decide_mode(true, true), (true, "none"));
        assert_eq!(decide_mode(false, true), (false, "env"));
        assert_eq!(decide_mode(false, false), (false, "env"));
        assert_ne!(decide_mode(parse_layer_major(None).0, true), (false, "env"));
    }

    /// Risk 6: a reserve below the sum (and an unset reserve) gives chunk_major reason=fit; a reserve at the sum
    /// gives layer_major. At T_L=4096 the persistent part alone is 629145600 B plus staging.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn layer_major_fit_fallback() {
        let bytes = fit_bytes_for(4096, 2560, 512, 10, 512, 100_000_000, true);
        assert!(bytes > 629_145_600 + STAGING_BYTES + 100_000_000);
        assert!(!fit_ok(bytes, Some(bytes - 1)));
        assert!(!fit_ok(bytes, None));
        assert!(fit_ok(bytes, Some(bytes)));
        assert_eq!(decide_mode(true, fit_ok(bytes, Some(bytes - 1))), (false, "fit"));
        assert_eq!(decide_mode(true, fit_ok(bytes, Some(bytes))), (true, "none"));
        assert!(fit_bytes_for(2048, 2560, 512, 10, 512, 0, true) < bytes);

        // C-B4 rev. t137: T_L pick with a linear fit model.
        let fit = |t: usize| 370_140u64 * t as u64 + 782_700_812;
        let r = Some(1_933_574_144u64);
        assert_eq!(pick_t_l(4096, 1024, r, fit), Some(3072));
        assert_eq!(pick_t_l(1904, 1024, r, fit), Some(1904));
        assert_eq!(pick_t_l(4096, 1024, Some(fit(1024)), fit), Some(1024));
        assert_eq!(pick_t_l(4096, 1024, Some(fit(2048) - 1), fit), Some(1024));
        assert_eq!(pick_t_l(4096, 1024, Some(fit(1024) - 1), fit), None);
        assert_eq!(pick_t_l(4096, 1024, None, fit), None);
        // positive control: a reserve that fits the whole call keeps T_L = total.
        assert_eq!(pick_t_l(4096, 1024, Some(fit(4096)), fit), Some(4096));
    }

    /// WP9 U1 (C-B5, DA-27): the layout is aligned, disjoint per phase, inside `bytes`; `fit_bytes_for` pins the
    /// logged pre-WP9 sum and the union sum; `pick_t_l` gives T_L = 4096 with the union fit (control: 2048 without).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_union_layout_fit() {
        let (f, h) = (4usize, 2usize);
        for (t, hidden, k, ffn) in [(4096usize, 2560usize, 10usize, 640usize), (300, 256, 4, 64)] {
            let l = pf_union_layout(t, hidden, k, ffn);
            let a = [
                (l.xn, t * HC * hidden * f),
                (l.gate, t * HC * hidden * f),
                (l.key, t * PLE_CONV_CHANNELS * f),
                (l.emb, t * PLE_EMB_LEN * f),
                (l.val, t * hidden * f),
            ];
            let b = [(l.down, t * k * hidden * f), (l.gu, t * k * ffn * f), (l.gu_bf16, t * k * ffn * h)];
            for set in [&a[..], &b[..]] {
                for (i, &(o, n)) in set.iter().enumerate() {
                    assert_eq!(o % PF_UNION_ALIGN, 0, "offset {o} not aligned");
                    assert!(o + n <= l.bytes, "range {o}+{n} beyond bytes {}", l.bytes);
                    for &(o2, n2) in &set[i + 1..] {
                        assert!(o + n <= o2 || o2 + n2 <= o, "ranges overlap: {o}+{n} vs {o2}+{n2}");
                    }
                }
            }
            let end = |set: &[(usize, usize)]| set.iter().map(|&(o, n)| (o + n).next_multiple_of(PF_UNION_ALIGN)).max().unwrap();
            assert_eq!(l.bytes, end(&a).max(end(&b)));
            // Positive control: the same overlap predicate flags gate moved back by one alignment unit.
            let ov = |(o, n): (usize, usize), (o2, n2): (usize, usize)| !(o + n <= o2 || o2 + n2 <= o);
            assert!(ov(a[0], (a[1].0 - PF_UNION_ALIGN, a[1].1)), "control: a shifted gate must overlap xn");
            assert!(!ov(a[0], a[1]), "the real layout must not overlap");
        }
        let mixer = 686_016_772u64;
        let on = fit_bytes_for(4096, 2560, 512, 10, 640, mixer, true);
        let off = fit_bytes_for(4096, 2560, 512, 10, 640, mixer, false);
        // Logged sums + KD6_META_SLACK (65536, the meta pack slack the fit term had missed)
        // + 8 * mk (327680 = 8 * 4096 * 10: the prefill device top-k topk_idx i32 + topk_w f32, RT-235).
        assert_eq!(on, 1_722_077_452 + 65_536 + 327_680);
        assert_eq!(off, 2_298_794_252 + 65_536 + 327_680);
        let reserve = Some(1_933_574_144u64);
        let fit_on = |t: usize| fit_bytes_for(t, 2560, 512, 10, 640, mixer, true);
        let fit_off = |t: usize| fit_bytes_for(t, 2560, 512, 10, 640, mixer, false);
        assert_eq!(pick_t_l(4096, 2048, reserve, fit_on), Some(4096));
        assert_eq!(pick_t_l(4096, 2048, reserve, fit_off), Some(2048), "control: the knob-0 fit stays at 2048");
    }

    /// WP9 knob: `parse_pf_union` follows the `parse_layer_major` rules.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_union_knob() {
        assert_eq!(parse_pf_union(None), (true, "default"));
        assert_eq!(parse_pf_union(Some("")), (true, "default"));
        assert_eq!(parse_pf_union(Some("0")), (false, "env"));
        assert_eq!(parse_pf_union(Some("1")), (true, "env"));
        assert_ne!(parse_pf_union(Some("0")).0, parse_pf_union(None).0, "control: 0 differs from the default");
    }

    /// WP9 U3 (DA-26, DA-27): alloc <= fit (and owned-path control), view wiring and disjointness, realloc sequence
    /// 300 -> 600 -> 300 as the call site does it, and the release-mode range guards.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_scratch_alloc_within_fit() {
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (hidden, ne, k, ffn) = (256usize, 16usize, 4usize, 64usize);
        let snap = || laiath_kernels::vram_tracker::snapshot().0 as u64;
        let (f, h) = (4usize, 2usize);

        // One pair of ensures the way the call site does it; returns the pair.
        let build = |slot: &mut Option<Qwen4ExpPrefillScratch>, t: usize, union_on: bool| {
            Qwen4ExpPrefillScratch::ensure(slot, &gpu, hidden, t, k, ffn, union_on).unwrap();
            let mut s = slot.take().unwrap();
            let layout = s.layout;
            let donor = s.union.as_ref().map(|u| (u, &layout));
            Qwen4ExpMoePrefillScratch::ensure(&mut s.moe, &gpu, ne, k, ffn, hidden, t, donor).unwrap();
            s
        };

        // (a) Accounting.
        let t = 300usize;
        let measure = |union_on: bool| -> u64 {
            let before = snap();
            let mut slot = None;
            let s = build(&mut slot, t, union_on);
            let d = snap().saturating_sub(before);
            drop(s);
            d
        };
        let d_on = measure(true);
        let d_off = measure(false);
        let fit_on = fit_bytes_for(t, hidden, ne, k, ffn, 0, true) - STAGING_BYTES;
        let fit_off = fit_bytes_for(t, hidden, ne, k, ffn, 0, false) - STAGING_BYTES;
        eprintln!("U3-INFO fit_minus_delta={}", fit_on as i64 - d_on as i64);
        assert!(d_on <= fit_on, "union alloc {d_on} > fit {fit_on}");
        assert!(d_off <= fit_off, "owned alloc {d_off} > fit {fit_off}");
        assert!(d_on < d_off, "control: the union must allocate less than the owned pair ({d_on} vs {d_off})");

        // (b) wiring + (c) realloc sequence.
        let wire = |s: &Qwen4ExpPrefillScratch, ms: &Qwen4ExpMoePrefillScratch| {
            let l = s.layout;
            let m = s.m_cap;
            let base = s.union.as_ref().unwrap().as_ptr() as usize;
            assert_eq!(ms.donor_base, base, "donor_base != union ptr");
            let a = [
                (s.xn.as_ptr() as usize, s.xn.size_bytes(), l.xn, m * HC * hidden * f),
                (s.gate.as_ptr() as usize, s.gate.size_bytes(), l.gate, m * HC * hidden * f),
                (s.key.as_ptr() as usize, s.key.size_bytes(), l.key, m * PLE_CONV_CHANNELS * f),
                (s.emb.as_ptr() as usize, s.emb.size_bytes(), l.emb, m * PLE_EMB_LEN * f),
                (s.val.as_ptr() as usize, s.val.size_bytes(), l.val, m * hidden * f),
            ];
            let mk = ms.m_cap * k;
            let b = [
                (ms.down.as_ptr() as usize, ms.down.size_bytes(), l.down, mk * hidden * f),
                (ms.gu.as_ptr() as usize, ms.gu.size_bytes(), l.gu, mk * ffn * f),
                (ms.gu_bf16.as_ptr() as usize, ms.gu_bf16.size_bytes(), l.gu_bf16, mk * ffn * h),
            ];
            for set in [&a[..], &b[..]] {
                for (i, &(p, n, off, want_n)) in set.iter().enumerate() {
                    assert_eq!(p, base + off, "view ptr != union + offset");
                    assert_eq!(n, want_n, "view bytes != layout bytes");
                    assert!(p >= base && p + n <= base + l.bytes, "view outside the union");
                    for &(p2, n2, ..) in &set[i + 1..] {
                        assert!(p + n <= p2 || p2 + n2 <= p, "views overlap");
                    }
                }
            }
        };
        let mut slot: Option<Qwen4ExpPrefillScratch> = None;
        for (step, t) in [300usize, 600, 300].into_iter().enumerate() {
            let mut s = build(&mut slot, t, true);
            let ms = s.moe.take().unwrap();
            wire(&s, &ms);
            if step == 0 {
                let views = [&s.xn, &s.gate, &s.key, &s.emb, &s.val];
                for (i, v) in views.iter().enumerate() {
                    v.copy_from_host(&vec![(i + 1) as f32 * 1.5; v.len()]).unwrap();
                }
                gpu.sync();
                for (i, v) in views.iter().enumerate() {
                    let mut back = vec![0f32; v.len()];
                    v.copy_to_host(&mut back).unwrap();
                    assert!(back.iter().all(|&x| x == (i + 1) as f32 * 1.5), "phase-A view {i} was overwritten");
                }
            }
            s.moe = Some(ms);
            slot = Some(s);
        }
        assert_eq!(slot.as_ref().unwrap().m_cap, 600, "300 after 600 must not shrink");

        // (d) guards.
        let l = pf_union_layout(t, hidden, k, ffn);
        let b_end = l.gu_bf16 + t * k * ffn * h;
        let small = gpu.alloc::<u8>(b_end - 1).unwrap();
        let mut moe_slot = None;
        assert!(
            Qwen4ExpMoePrefillScratch::ensure(&mut moe_slot, &gpu, ne, k, ffn, hidden, t, Some((&small, &l))).is_err(),
            "a donor smaller than the phase-B end must be refused"
        );
        let ok = gpu.alloc::<u8>(b_end).unwrap();
        assert!(Qwen4ExpMoePrefillScratch::ensure(&mut moe_slot, &gpu, ne, k, ffn, hidden, t, Some((&ok, &l))).is_ok());
        assert!(union_view::<f32>(&small, small.size_bytes() - 4, 2).is_err());
        assert!(union_view::<f32>(&small, small.size_bytes() - 4, 1).is_ok());
    }

    /// WP11 U2 (goal 3): the scratch pair the call site ensures is reused: a call at m = 4096 then one at m = 3968 make
    /// no new device allocation (count and live bytes do not rise); the retained bytes after the first call are
    /// printed and stay within the RA-9 margin (RT-V4-7).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_scratch_no_realloc_same_m() {
        const RA9_MARGIN: u64 = 211_496_692;
        let gpu = GpuDevice::init().expect("GpuDevice::init failed");
        let (hidden, ne, k, ffn) = (256usize, 16usize, 4usize, 64usize);
        let live = || (laiath_kernels::vram_tracker::snapshot().0 as u64, laiath_kernels::vram_tracker::live_allocs());
        // One call's ensure pair exactly as the call site does it.
        let call = |slot: &mut Option<Qwen4ExpPrefillScratch>, t: usize| {
            Qwen4ExpPrefillScratch::ensure(slot, &gpu, hidden, t, k, ffn, true).unwrap();
            let mut s = slot.take().unwrap();
            let layout = s.layout;
            let donor = s.union.as_ref().map(|u| (u, &layout));
            Qwen4ExpMoePrefillScratch::ensure(&mut s.moe, &gpu, ne, k, ffn, hidden, t, donor).unwrap();
            *slot = Some(s);
        };
        let (b0, n0) = live();
        let mut slot: Option<Qwen4ExpPrefillScratch> = None;
        call(&mut slot, 4096);
        let (b1, n1) = live();
        let retained = b1.saturating_sub(b0);
        let fit_term = fit_bytes_for(4096, hidden, ne, k, ffn, 0, true) - STAGING_BYTES;
        eprintln!("U2-INFO retained_bytes={retained} allocs={} fit_term={fit_term} margin={RA9_MARGIN}", n1.saturating_sub(n0));
        assert!(retained > 0 && n1 > n0, "control: the first call must allocate");
        assert!(retained <= fit_term, "retained {retained} > RA-9 fit term {fit_term} (bytes beyond the reserved scratch)");
        call(&mut slot, 3968);
        let (b2, n2) = live();
        assert_eq!(n2, n1, "second call (m=3968) allocated: count {n1} -> {n2}");
        assert_eq!(b2, b1, "second call (m=3968) changed live device bytes: {b1} -> {b2}");
        assert_eq!(slot.as_ref().unwrap().m_cap, 4096, "scratch must stay at the larger m_cap");
    }

    /// C-B1 schedule: sub-tiles ascend and tile [0, m) exactly, at m=64 and m=300 with M_B=128. NOTE: the
    /// numeric layer-major == chunk-major equality on a synthetic model needs a tiny `ModelWeights` builder that
    /// does not exist in the crate; that part is covered by V18 end to end (see report).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn layer_major_equals_chunk_major() {
        let t: Vec<_> = sub_tiles(64, 128).collect();
        assert_eq!(t, vec![(0, 64)]);
        let t: Vec<_> = sub_tiles(300, 128).collect();
        assert_eq!(t, vec![(0, 128), (128, 128), (256, 44)]);
        // Chunk-major chunks of the same rows are the same tiles (one per chunk).
        let chunks: Vec<_> = (0..300usize).step_by(128).map(|r0| (r0, (300 - r0).min(128))).collect();
        assert_eq!(sub_tiles(300, 128).collect::<Vec<_>>(), chunks);
        // Positive control: a wrong tile size gives a different schedule.
        assert_ne!(sub_tiles(300, 100).collect::<Vec<_>>(), chunks);

        // Multi-pass: passes of T_L over total=4096 split by sub_tiles(.., 1024) equal chunk-major chunks of 1024.
        let passes = |t_l: usize| -> Vec<(usize, usize)> {
            let total = 4096usize;
            let mut out = Vec::new();
            let mut done = 0usize;
            while done < total {
                let m = (total - done).min(t_l);
                out.extend(sub_tiles(m, 1024).map(|(r0, n)| (done + r0, n)));
                done += m;
            }
            out
        };
        let chunk_major: Vec<_> = (0..4096usize).step_by(1024).map(|r0| (r0, 1024)).collect();
        assert_eq!(passes(3072), chunk_major);
        // Positive control: T_L=3000 (not a multiple of M_B) gives a different tile list.
        assert_ne!(passes(3000), chunk_major);
    }

    /// DA-16: a 7-token chunk from a 2-token restored history gives the row ids and both carriers of
    /// 7 calls of the decode order (`ple_row_ids(hist ++ tok)` then push). Positive control: the wrong
    /// order (push, then ids over `hist ++ tok`) must differ.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_chunk_row_ids_match_per_token() {
        let p = params();
        let restored = vec![11u32, 12];
        let toks = [21u32, 22, 23, 24, 25, 26, 27];

        // Reference: decode order, one token at a time.
        let (mut rs, mut rg) = (restored.clone(), restored.clone());
        let mut want = Vec::new();
        for &t in &toks {
            let mut h = rs.clone();
            h.push(t);
            want.push(ple_row_ids(&h, &p));
            push_keep(&mut rs, t, QWEN4EXP_PLE_HISTORY);
            push_keep(&mut rg, t, QWEN4EXP_PLE_HISTORY);
        }

        let (mut cs, mut cg) = (restored.clone(), restored.clone());
        let got = ple_chunk_row_ids(&mut cs, &mut cg, &toks, &p);
        assert_eq!(got.len(), 7);
        assert_eq!(got, want);
        assert_eq!(cs, rs);
        assert_eq!(cg, rg);
        assert_eq!(cs, vec![26, 27]);

        // Positive control: push before forming the ids.
        let mut ws = restored.clone();
        let mut wrong = Vec::new();
        for &t in &toks {
            push_keep(&mut ws, t, QWEN4EXP_PLE_HISTORY);
            let mut h = ws.clone();
            h.push(t);
            wrong.push(ple_row_ids(&h, &p));
        }
        assert_ne!(wrong, want, "the check must fail under the wrong push order");
    }

    /// U4 (C-HOOK): a prefill with a counting no-op hook gives the same last logits and the same next decode
    /// token logits as the plain prefill (ndiff 0), and the hook saw every prompt row exactly once, in order.
    /// Control: a prompt with one changed token gives different logits (the comparison can fail).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn hooked_prefill_equals_plain() {
        use crate::model::forward::qwen4exp_rows::tests::{d2h_bits, fresh, load_trunk, ndiff, prompt};
        let Some((gpu, weights)) = load_trunk() else { return };
        let n = prefill_m_body() + 52;
        let max_ctx = n + 8;
        let hidden = weights.hidden_size;
        let argmax = |l: &[f32]| -> u32 {
            let mut b = 0usize;
            for (i, &v) in l.iter().enumerate() {
                if v > l[b] {
                    b = i;
                }
            }
            b as u32
        };
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() };
        // Returns (last logits, next decode logits, hook calls (pos0, m), hook ids, hook row-0 nonzero).
        let run = |ids: &[u32], hooked: bool| -> (Vec<f32>, Vec<f32>, Vec<(usize, usize)>, Vec<u32>, bool) {
            let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
            gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
            let mut calls: Vec<(usize, usize)> = Vec::new();
            let mut seen: Vec<u32> = Vec::new();
            let mut nonzero = false;
            let r = if hooked {
                let mut f = |c: ChunkRowsE<'_>| -> Result<()> {
                    calls.push((c.pos0, c.m));
                    seen.extend_from_slice(c.ids);
                    nonzero |= d2h_bits(c.hc_rows, 4 * hidden).iter().any(|&v| v != 0);
                    Ok(())
                };
                prefill_qwen4exp_with(&weights, ids, &mut session, &gpu, Some(&mut gc), 0, Some(&mut f)).expect("hooked prefill")
            } else {
                prefill_qwen4exp(&weights, ids, &mut session, &gpu, Some(&mut gc), 0).expect("plain prefill")
            };
            let next = decode_step_qwen4exp(&weights, argmax(&r.logits), &mut session, &gpu, Some(&mut gc), DecodeOpts::default())
                .expect("decode")
                .logits;
            (r.logits, next, calls, seen, nonzero)
        };
        let ids = prompt(n);
        let (pl, pn, _, _, _) = run(&ids, false);
        let (hl, hn, calls, seen, nonzero) = run(&ids, true);
        assert_eq!(ndiff(&bits(&pl), &bits(&hl)), 0, "last logits differ with a hook");
        assert_eq!(ndiff(&bits(&pn), &bits(&hn)), 0, "next decode logits differ with a hook");
        assert_eq!(seen, ids, "the hook must see every prompt row once, in order");
        let mut pos = 0usize;
        for &(p0, m) in &calls {
            assert_eq!(p0, pos, "hook calls are contiguous");
            pos += m;
        }
        assert_eq!(pos, n);
        // F3: the per-pass hook path needs >= 2 passes (run under LAIATH_QWEN4EXP_LAYER_MAJOR=0: pass size m_cap).
        assert!(calls.len() >= 2, "F3: {n} rows ran in {} hook pass(es), need >= 2", calls.len());
        assert!(nonzero, "control: the hook's hc row 0 is all zero");
        let mut other = ids.clone();
        other[5] = other[5] + 1;
        let (ol, _, _, _, _) = run(&other, false);
        assert!(ndiff(&bits(&pl), &bits(&ol)) > 0, "control: a changed prompt must change the logits");
        println!("RAN q4e_hooked_prefill rows={n} passes={}", calls.len());
    }
}
