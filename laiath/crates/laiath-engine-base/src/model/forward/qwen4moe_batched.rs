// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe N-row batched host (S1 quality, cb_ar phase 1; plan.md 7.2, 7.5 C-ROWS / C-CAP / C-TALLY / C-HOST).
//!
//! One body, [`forward_rows_qwen4moe`], runs R = N x M rows (N sessions, M rows each, session-major, row t of
//! session s at `session.pos + t`) through every layer. Copy-and-adapt of `qwen4moe_prefill::run_chunk` (C-SEP):
//! the row-stateless ops (hc mixes, norms, projections, routed MoE, PLE key/value gemms, LM head, argmax, top-k)
//! run once over all R rows with the existing M-row kernels; the row-stateful ops (GDN recurrence + conv, FA K/V
//! + index write, lightning indexer, sparse FA, PLE conv) go through the KD-1 N-row entry points of
//! `laiath_kernels::qwen4moe` (`laiath_q4m_*_rows`), one host call per op per layer whatever N and M (the FA ops
//! split by ROW RANGES only above the cap, C-CAP). No per-session launch loop, no per-session fallback.
//!
//! [`batched_decode_n_sessions_qwen4moe`] is the AR wrapper (M = 1) with the contract of
//! `batched_decode_n_sessions_lp_qwen` (`qwen/batched_decode.rs:78`): `session.pos += 1` per session after the
//! call, `ensure_paged_block_capacity` is the caller's, EOS mask and logprobs per row.
//!
//! Requirements checked up front (an Err before any state write): all sessions' caches share ONE KV backing
//! (the engine pool; the KD-1 kernels take one pool pointer and per-session block tables), `page_size % KPOOL == 0`.
//! Every rc != 0 is an `anyhow` error naming the op. The qwen4moe batched path never falls back per session.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, DeviceView, GpuDevice};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::qwen4moe as q4m_k;

use crate::model::arch::qwen4moe::{HcWeight, Qwen4MoeGlobals, Qwen4MoeLayerWeights};
use crate::model::arch::qwen4moe_kv::{self, Qwen4MoeKv, KPOOL};
use crate::model::arch::qwen4moe_ple::{gather_rows, PLE_N_HEADS};
use crate::model::forward_result::{BatchedDecodeResult, TokenLogprobs, MAX_TOP_LOGPROBS_K};
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{GdnWeights, LayerType, ModelWeights};

use crate::model::kernels::kernel_tier_once;
use super::qwen4moe::ple_history_sync;
use super::qwen4moe_moe::{moe_rows_fused, MOE_M_MAX};
use super::qwen4moe_prefill::{
    check_rc, hc_a, hc_bcde, hc_group_bf16, hc_low_rank, ple_chunk_row_ids, upload, verify_hc_mrow, PinSlot, Qwen4MoePrefillScratch, RowsTmp,
    HC,
};
use super::qwen4moe_verify::{Qwen4MoeRowSnaps, VerifyOut, VERIFY_M_MAX};

/// Q8_0 GGUF dtype id.
const DTYPE_Q8_0: u32 = 8;
/// KD-2 item 3 landed: `laiath_q4m_ple_mix_rows_snap_f32` takes a per-session per-slot PLE conv snapshot table (wired
/// in `ple_rows`, WP4b scope addition). The verify wrapper with snapshots (m >= 2) is served.
const PLE_SNAP_FFI: bool = true;
/// Indexer rotated dims, eps, K/V row stride (2 x 256).
const IDX_N_ROT: i32 = 64;
const IDX_EPS: f32 = 1e-6;
const KV_STRIDE: i32 = 512;
/// GGUF dtype ids of the routed expert gate of the three MoE weight groups.
const DTYPE_Q4_K: u32 = 12;
const DTYPE_Q5_K: u32 = 13;
const DTYPE_IQ4_XS: u32 = 23;

/// MoE route of `rows_body` (decided per layer call, shared by the body and [`q4m_cb_expected_tally`], plan.md 30.2):
/// `Fused1` = the fused m = 1 decode symbol (rows == 1), `Rows` = the PR 297 rows symbol per row range (rows >= 2;
/// row t bit-equal to the m = 1 symbol). No route reaches `moe_prefill`, `moe_kquant` or `moe_iq4xs_rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoeRoute {
    Fused1,
    Rows,
}

fn moe_rows_route(rows: usize, gate_dtype: u32) -> Result<MoeRoute> {
    match gate_dtype {
        DTYPE_Q4_K | DTYPE_Q5_K | DTYPE_IQ4_XS if rows == 1 => Ok(MoeRoute::Fused1),
        DTYPE_Q4_K | DTYPE_Q5_K | DTYPE_IQ4_XS if rows >= 2 => Ok(MoeRoute::Rows),
        d => bail!("qwen4moe batched: MoE gate dtype {d} at {rows} rows has no decode-equal route"),
    }
}

/// MoE kernel calls of one layer over `rows` rows (one per `moe_rows_fused` range; rows == 1 is one call).
fn moe_calls(rows: usize) -> u64 {
    q4m_k::q4m_rows_ranges(rows, Some(q4m_k::MOE_Q4K_DECODE_ROWS_M_MAX)).len() as u64
}

/// Batched knob guard (plan.md 30.4, DA-36): the body runs the decode-equal kernels only, so a knob whose non-default
/// value moves solo decode or solo verify off them is refused before the first state write. `get` reads a knob's
/// value (`None` = unset). Default-on knobs refuse `0`; `LAIATH_Q4M_VERIFY_FA_AR` / `LAIATH_Q4M_VERIFY_IDXV` (default off) refuse `1`. Ignored
/// (same bits by contract): `VERIFY_IDX2`, `VERIFY_GDN_CORE1`, `VERIFY_GDN_COMMIT`, `VERIFY_MOE_MROW`.
fn q4m_cb_knob_check(get: &dyn Fn(&str) -> Option<String>) -> Result<()> {
    const DEFAULT_ON: [&str; 11] = [
        "LAIATH_QWEN4MOE_FA_GLUE_FUSED", "LAIATH_QWEN4MOE_GDN_INPROJ_FUSED", "LAIATH_QWEN4MOE_DECODE_LEAN",
        "LAIATH_Q4M_VERIFY_PERROW_MOE", "LAIATH_Q4M_VERIFY_PERROW_GDN", "LAIATH_Q4M_VERIFY_GDN_MROW",
        "LAIATH_Q4M_VERIFY_PERROW_HC", "LAIATH_Q4M_VERIFY_HC_MROW", "LAIATH_Q4M_VERIFY_PLE_ROWS",
        "LAIATH_Q4M_VERIFY_FA_DO", "LAIATH_Q4M_VERIFY_HEAD_ROWS",
    ];
    for k in DEFAULT_ON {
        if let Some(v) = get(k) {
            if v == "0" {
                bail!("qwen4moe batched: {k}={v} unsupported (decode-equal kernels only)");
            }
        }
    }
    for k in ["LAIATH_Q4M_VERIFY_FA_AR", "LAIATH_Q4M_VERIFY_IDXV"] {
        if let Some(v) = get(k) {
            if v == "1" {
                bail!("qwen4moe batched: {k}={v} unsupported (decode-equal kernels only)");
            }
        }
    }
    Ok(())
}

/// [`q4m_cb_knob_check`] over the process environment, evaluated once (the knobs are read once by their own fns).
fn q4m_cb_knob_guard() -> Result<()> {
    static RES: OnceLock<Option<String>> = OnceLock::new();
    match RES.get_or_init(|| q4m_cb_knob_check(&|k| std::env::var(k).ok()).err().map(|e| e.to_string())) {
        Some(msg) => bail!("{msg}"),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------------------
// C-ROW-CAP / C-TALLY / C-LINES
// ---------------------------------------------------------------------------------------------------------

/// `LAIATH_Q4M_CB_ROW_CAP=<c>` (test tunable, read once): caps the FA write / indexer / sparse-FA row ranges to
/// `c` rows; unset = the kernels' own cap (`Q4M_ROWS_FA_CAP`).
pub fn q4m_cb_row_cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| std::env::var("LAIATH_Q4M_CB_ROW_CAP").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&c| c > 0))
}

/// Tally kinds, in print order (`conv` is fused into `gdn`, KD-1 reports 0 FFI calls for it).
/// `fallback` counts any body path that reaches a prefill or chain route (none after phase 1: expected 0).
pub const Q4M_CB_TALLY_KINDS: [&str; 12] = [
    "gdn", "conv", "fa_write", "indexer", "sparse_fa", "moe_iq4xs", "moe_q4k", "moe_q5k6k", "hc", "ple", "head",
    "fallback",
];
const T_GDN: usize = 0;
const T_FA_WRITE: usize = 2;
const T_INDEXER: usize = 3;
/// Counts 0 since KD-IA-M: the sparse FA runs inside `laiath_q4m_idx_attn_rows` (kept for the print order).
#[allow(dead_code)]
const T_SPARSE_FA: usize = 4;
const T_MOE_IQ4XS: usize = 5;
const T_MOE_Q4K: usize = 6;
const T_MOE_Q5K6K: usize = 7;
const T_HC: usize = 8;
const T_PLE: usize = 9;
const T_HEAD: usize = 10;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static TALLY: [AtomicU64; 12] = [ZERO; 12];

/// `LAIATH_Q4M_CB_TALLY=1` (read once): count every kernel FFI call site of the body.
fn tally_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_CB_TALLY").is_ok_and(|v| v == "1"))
}

#[inline]
fn tally(kind: usize) {
    if tally_on() {
        TALLY[kind].fetch_add(1, Ordering::Relaxed);
    }
}

/// Draft-wrapper counter (WP4b, kind `draft`): every kernel FFI call site of the batched block-40 draft
/// (`forward::qwen4moe_mtp::batched_draft_qwen4moe`, its FA layer included). Kept apart from [`TALLY`] so the
/// verify / AR kind lists stay as they are.
static DRAFT_TALLY: AtomicU64 = AtomicU64::new(0);

/// Count one draft kernel FFI call site (`LAIATH_Q4M_CB_TALLY=1`).
#[inline]
pub(crate) fn tally_draft() {
    if tally_on() {
        DRAFT_TALLY.fetch_add(1, Ordering::Relaxed);
    }
}

/// Draft FFI calls counted since the last [`q4m_cb_tally_reset`].
pub fn q4m_cb_draft_tally() -> u64 {
    DRAFT_TALLY.load(Ordering::Relaxed)
}

/// Whether the tally is on (the draft wrapper prints its `[q4m_cb] tally kind=draft` line from it).
pub(crate) fn q4m_cb_tally_enabled() -> bool {
    tally_on()
}

/// Zero every counter (tests).
pub fn q4m_cb_tally_reset() {
    for t in TALLY.iter() {
        t.store(0, Ordering::Relaxed);
    }
    DRAFT_TALLY.store(0, Ordering::Relaxed);
}

/// The counters as `(kind, count)`, in [`Q4M_CB_TALLY_KINDS`] order.
pub fn q4m_cb_tally_snapshot() -> Vec<(&'static str, u64)> {
    Q4M_CB_TALLY_KINDS.iter().zip(TALLY.iter()).map(|(k, t)| (*k, t.load(Ordering::Relaxed))).collect()
}

/// FFI calls per layer of one tally kind. Every m reads the fused-indexer table (`Q4M_ROWS_FFI_PER_LAYER_M1`: indexer 1,
/// sparse_fa 0): the body runs `laiath_q4m_idx_attn_rows` at m 1..=5 (KD-IA-M); the m > 1 table
/// `Q4M_ROWS_FFI_PER_LAYER` in laiath-kernels still names the retired chain (indexer + sparse FA calls) and is not read here.
fn ffi_per_layer(kind: &str) -> u64 {
    let table: &[(&str, &str, usize)] = &q4m_k::Q4M_ROWS_FFI_PER_LAYER_M1;
    table.iter().find(|(k, _, _)| *k == kind).map_or(0, |(_, _, n)| *n as u64)
}

/// FFI launches one `laiath_q4m_hc_mix_rows_q8` call counts for in the hc tally: the kernel's default path is the
/// two-launch one (phase 0 + phase 1), constant in the row count.
const HC_ROWS_TALLY_PER_CALL: u64 = 2;

/// Whether an hc mix over `rows` rows takes the one-launch m-row kernel (`laiath_qwen4moe_hc_mix_mrow_q8`,
/// `LAIATH_Q4M_VERIFY_HC_MROW` on, 2..=HC_MIX_MROW_ROWS_MAX rows) instead of `laiath_q4m_hc_mix_rows_q8`; tallied 1 per
/// call.
fn hc_mrow_rows(rows: usize) -> bool {
    verify_hc_mrow() && (2..=q4m_k::HC_MIX_MROW_ROWS_MAX).contains(&rows)
}

/// The hc-rows branch (WP-HC, every m since WP4), decided once per call by the body and by [`q4m_cb_expected_tally`]:
/// every hc group of every layer plus the output hc pair are Q8_0 SOA (`HcWeight::q8()`). A mixed or bf16 model takes
/// the chain (`hc_a` + `hc_group_bf16` + `hc_bcde`) everywhere.
fn q4m_hc_rows_ok(weights: &ModelWeights, g4: &Qwen4MoeGlobals) -> bool {
    let q8 = |w: &HcWeight| w.q8().is_some();
    if !(q8(&g4.output_hc_down) && q8(&g4.output_hc_up)) {
        return false;
    }
    weights.layers.iter().take(weights.n_layers).all(|l| {
        l.qwen4moe.as_ref().is_some_and(|q| {
            q8(&q.hc_attn_inject) && q8(&q.hc_attn_down) && q8(&q.hc_attn_up)
                && q8(&q.hc_ffn_inject) && q8(&q.hc_ffn_down) && q8(&q.hc_ffn_up)
        })
    })
}

/// Expected tally of ONE body call over `rows` rows of `m` rows per session (C-TALLY; every m reads
/// `Q4M_ROWS_FFI_PER_LAYER_M1`: fused indexer + sparse FA, `sparse_fa` = 0): per kind (layers of that kind, from the model's
/// layer list) x (FFI ops per layer, `Q4M_ROWS_FFI_PER_LAYER[_M1]` for the KD-1 kinds, this host's own call sites for
/// the others) x (row ranges for the FA kinds). `head` is `laiath_qwen4moe_lm_head_rows_q8_0` calls, one per
/// range of `LM_HEAD_ROWS_M_MAX` rows; every other kind is independent of N and M at the default caps. `conv` is 0 (fused into `gdn`).
pub fn q4m_cb_expected_tally(weights: &ModelWeights, rows: usize, _m: usize) -> Result<Vec<(&'static str, u64)>> {
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("q4m_cb_expected_tally: model has no qwen4moe globals");
    };
    let ranges = q4m_k::q4m_rows_ranges(rows, q4m_cb_row_cap()).len() as u64;
    let (mut n_gdn, mut n_fa, mut n_iq4, mut n_q4k, mut n_q5k) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for l in weights.layers.iter().take(weights.n_layers) {
        if l.layer_type == LayerType::Gdn {
            n_gdn += 1;
        } else {
            n_fa += 1;
        }
        match l.moe.gate_exp_dtype {
            DTYPE_IQ4_XS => n_iq4 += 1,
            DTYPE_Q4_K => n_q4k += 1,
            DTYPE_Q5_K => n_q5k += 1,
            _ => {}
        }
    }
    // hc call sites. Chain: 4 per layer (mixer a + bcde, ffn a + bcde), +1 at the PLE layer (combine and norm-only a),
    // +1 head combine. Rows branch (Q8_0 hc, every m): 2 rows-entry calls per layer + 1 head, each
    // HC_ROWS_TALLY_PER_CALL launches, per hc range; +1 for the PLE layer's COMBINE-only step. At 2..=20 rows each
    // rows-entry call is one m-row launch instead (`hc_mrow_rows`).
    let hc = if q4m_hc_rows_ok(weights, g4) {
        let hc_ranges = q4m_k::q4m_rows_ranges(rows, Some(q4m_k::Q4M_HC_ROWS_CAP)).len() as u64;
        let per_call = if hc_mrow_rows(rows) { 1 } else { HC_ROWS_TALLY_PER_CALL * hc_ranges };
        (2 * weights.n_layers as u64 + 1) * per_call + 1
    } else {
        4 * weights.n_layers as u64 + 1 + 1
    };
    Ok(vec![
        ("gdn", n_gdn * ffi_per_layer("gdn")),
        ("conv", n_gdn * ffi_per_layer("conv")),
        // The KD-FA null-pool glue (`laiath_qwen4moe_fa_verify_glue`, 1 launch) per range is counted as fa_write too.
        ("fa_write", n_fa * (ffi_per_layer("fa_write") + 1) * ranges),
        ("indexer", n_fa * ffi_per_layer("indexer") * ranges),
        ("sparse_fa", n_fa * ffi_per_layer("sparse_fa") * ranges),
        ("moe_iq4xs", n_iq4 * moe_calls(rows)),
        ("moe_q4k", n_q4k * moe_calls(rows)),
        ("moe_q5k6k", n_q5k * moe_calls(rows)),
        ("hc", hc),
        ("ple", ffi_per_layer("ple")),
        ("head", q4m_k::q4m_rows_ranges(rows, Some(laiath_kernels::qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX)).len() as u64),
        ("fallback", 0),
    ])
}

fn once_per<T: PartialEq + Clone>(seen: &Mutex<Vec<T>>, key: T) -> bool {
    let mut g = seen.lock().unwrap_or_else(|e| e.into_inner());
    if g.contains(&key) {
        false
    } else {
        g.push(key);
        true
    }
}

// ---------------------------------------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------------------------------------

/// Head policy per row (R entries each, session-major).
pub struct RowsHead<'a> {
    pub eos_id: u32,
    pub mask_eos: &'a [bool],
    pub want_logprobs: &'a [bool],
    pub top_k: u8,
}

/// Per-row result of [`forward_rows_qwen4moe`]: the greedy next token of every row (a logprobs row: the top-1 of
/// the device top-k) and the logprobs of the rows that asked.
pub struct RowsOut {
    pub next_tokens: Vec<u32>,
    pub logprobs: Vec<Option<TokenLogprobs>>,
    /// `[rows, HC * hidden]` post-last-layer stream per row (session-major), when [`RowsExtra::want_hc_rows`].
    pub hc_rows: Option<Vec<f32>>,
}

/// Verify-only inputs of [`forward_rows_inner`] (the AR wrapper and `forward_rows_qwen4moe` pass the default).
#[derive(Default)]
pub struct RowsExtra<'a> {
    /// One [`Qwen4MoeRowSnaps`] per session: slots `0..m - 1` get the GDN state and conv state after row t (m >= 2).
    pub snaps: Option<&'a [&'a Qwen4MoeRowSnaps]>,
    pub want_hc_rows: bool,
    /// Keep the `[rows, vocab]` logits of every row in the call scratch, read with [`q4m_verify_logits_dev`].
    pub want_logits: bool,
}

/// Device scratch of the N-row FA / GDN ops of one call: views of the grow-only [`RowsTmp`] of the call's
/// `Qwen4MoePrefillScratch` (kept across calls, never freed per call). Strides are this call's (rows, highest
/// position); the buffers may be larger.
struct RowsScratch<'a> {
    gdn_conv: &'a DeviceBuffer<f32>,
    gdn_o: &'a DeviceBuffer<f32>,
    gdn_part: &'a DeviceBuffer<f32>,
    /// The fused `laiath_q4m_idx_attn_rows` scratch (every m).
    ia: IaScratch<'a>,
    /// The `laiath_q4m_hc_mix_rows_q8` scratch + its stride (hc-rows branch only), reused by every sequential call.
    hc: Option<(&'a DeviceBuffer<f32>, usize)>,
}

struct IaScratch<'a> {
    scratch: &'a DeviceBuffer<f32>,
    ctr: &'a DeviceBuffer<u32>,
    stride: usize,
}

/// One row-body call over `ids[s]` (M tokens of session s each, equal M) at `[session.pos, session.pos + M)`.
/// Writes the K/V + index rows and advances GDN / PLE state and the PLE histories of every session; does NOT
/// advance `session.pos` (the wrapper does). `advanced` is set before the first state write.
#[allow(clippy::too_many_arguments)]
pub fn forward_rows_qwen4moe(
    weights: &ModelWeights,
    ids: &[&[u32]],
    sessions: &mut [&mut crate::cache::Session],
    caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    head: &RowsHead<'_>,
    wrapper: &'static str,
    advanced: &std::cell::Cell<bool>,
) -> Result<RowsOut> {
    forward_rows_inner(weights, ids, sessions, caches, gpu, head, wrapper, advanced, &RowsExtra::default())
}

/// [`forward_rows_qwen4moe`] with the verify inputs (`extra`: per-session snapshots, hc rows readback).
#[allow(clippy::too_many_arguments)]
pub fn forward_rows_inner(
    weights: &ModelWeights,
    ids: &[&[u32]],
    sessions: &mut [&mut crate::cache::Session],
    caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    head: &RowsHead<'_>,
    wrapper: &'static str,
    advanced: &std::cell::Cell<bool>,
    extra: &RowsExtra<'_>,
) -> Result<RowsOut> {
    q4m_cb_knob_guard()?;
    let n = sessions.len();
    anyhow::ensure!(n >= 1 && n == caches.len() && n == ids.len(), "qwen4moe rows: {n} sessions, {} caches, {} id lists", caches.len(), ids.len());
    anyhow::ensure!(n <= q4m_k::Q4M_ROWS_MAX_SESS, "qwen4moe rows: {n} sessions > {}", q4m_k::Q4M_ROWS_MAX_SESS);
    let m = ids[0].len();
    anyhow::ensure!((1..=q4m_k::Q4M_ROWS_MAX_M.min(VERIFY_M_MAX)).contains(&m), "qwen4moe rows: m = {m} out of range");
    anyhow::ensure!(ids.iter().all(|i| i.len() == m), "qwen4moe rows: unequal rows per session");
    let rows = n * m;
    if let Some(sn) = extra.snaps {
        anyhow::ensure!(sn.len() == n, "qwen4moe rows: {} snapshot sets for {n} sessions", sn.len());
        anyhow::ensure!(
            m < 2 || sn.iter().all(|x| x.slots() + 1 >= m),
            "qwen4moe rows: {m} rows need {} snapshot slots per session", m - 1
        );
        // The PLE conv snapshot table (KD-2 item 3) rides `laiath_q4m_ple_mix_rows_snap_f32`; refuse before the first
        // state write if a build ever ships without it instead of rolling back with a stale PLE conv state.
        anyhow::ensure!(m < 2 || PLE_SNAP_FFI, "qwen4moe batched verify: PLE conv snapshots need KD-2 item 3 (not in laiath-kernels)");
    }
    anyhow::ensure!(
        head.mask_eos.len() == rows && head.want_logprobs.len() == rows,
        "qwen4moe rows: head flags {} / {} != {rows} rows", head.mask_eos.len(), head.want_logprobs.len()
    );
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe rows: model has no qwen4moe globals");
    };
    for (i, (s, c)) in sessions.iter().zip(caches.iter()).enumerate() {
        anyhow::ensure!(s.pos > 0, "qwen4moe rows: session {i} is not prefilled (pos 0)");
        anyhow::ensure!(s.pos + m <= s.max_context, "context overflow: session {i} {} + {m} > {}", s.pos, s.max_context);
        anyhow::ensure!(c.page_size > 0 && c.page_size % KPOOL == 0, "qwen4moe rows: page_size {} not a multiple of {KPOOL}", c.page_size);
        anyhow::ensure!(c.page_size == caches[0].page_size, "qwen4moe rows: page sizes differ across sessions");
        anyhow::ensure!(c.fa_block_tables_dev.is_some(), "qwen4moe rows: session {i} has no device block tables");
        match (c.fa_backing.as_ref(), caches[0].fa_backing.as_ref()) {
            (Some(a), Some(b)) if std::sync::Arc::ptr_eq(a, b) => {}
            _ => bail!("qwen4moe rows: session {i} does not share session 0's KV backing (the N-row kernels take one pool)"),
        }
        anyhow::ensure!(c.ple_conv_state.is_some(), "qwen4moe rows: session {i} has no ple_conv_state");
    }
    let kv = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow!(e))?;
    let low_rank = hc_low_rank(weights)?;
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;

    // [q4m_cb] caps: once, on the first call.
    static CAPS_PRINTED: AtomicBool = AtomicBool::new(false);
    if !CAPS_PRINTED.swap(true, Ordering::Relaxed) {
        let ov = q4m_cb_row_cap().map_or("none".to_string(), |c| c.to_string());
        eprintln!("[q4m_cb] caps fa={} idx={} override={ov}", q4m_k::Q4M_ROWS_FA_CAP, q4m_k::Q4M_ROWS_FA_CAP);
    }

    // Scratch from session 0's cache (decided, plan 19): grown for R rows, put back on every exit.
    let reuse = caches[0].chunked_scratch.is_some() && caches[0].chunked_scratch_seq_len >= rows;
    let mut buf = if reuse {
        caches[0].chunked_scratch.take().expect("checked is_some")
    } else {
        let mtp_bp_reserve = if caches[0].mtp_bp_reserve_cap > 0 {
            crate::model::scratch::mtp_bp_layout_for_weights(weights, caches[0].mtp_bp_reserve_cap).bytes
        } else {
            0
        };
        caches[0].chunked_scratch = None;
        ScratchBuffers::alloc_soa_opt(
            gpu, crate::model::forward::gemma4::prefill_dense_m_bucket(rows), 1, weights,
            /*allow_fadonor=*/ false, mtp_bp_reserve,
        )?
    };
    let before = tally_on().then(q4m_cb_tally_snapshot);
    let mut s_slot = buf.qwen4moe_pf.take();
    let result = (|| -> Result<RowsOut> {
        Qwen4MoePrefillScratch::ensure(&mut s_slot, gpu, weights, low_rank, &g4.ple_params, rows)?;
        let s = s_slot.as_mut().expect("qwen4moe_pf ensured");
        rows_body(weights, g4, &kv, ids, sessions, caches, gpu, &mut buf, s, head, hidden, eps, advanced, extra)
    })();
    buf.qwen4moe_pf = s_slot;
    caches[0].chunked_scratch_seq_len = caches[0].chunked_scratch_seq_len.max(rows);
    caches[0].chunked_scratch = Some(buf);
    let out = result?;

    if let Some(before) = before {
        static SEEN: Mutex<Vec<(&'static str, usize, usize)>> = Mutex::new(Vec::new());
        if once_per(&SEEN, (wrapper, n, m)) {
            let after = q4m_cb_tally_snapshot();
            let mut line = format!("[q4m_cb] tally kind={wrapper} n={n} m={m}");
            for ((k, a), (_, b)) in after.iter().zip(before.iter()) {
                line.push_str(&format!(" {k}={}", a - b));
            }
            eprintln!("{line}");
        }
    }
    Ok(out)
}

/// AR wrapper (M = 1) with the argument list and result of `batched_decode_n_sessions_lp_qwen`: one token per
/// session, `session.pos += 1` per session after the call. `batch_top_k` is the logprobs top-k.
#[allow(clippy::too_many_arguments)]
pub fn batched_decode_n_sessions_qwen4moe(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_logprobs_flags: &[bool],
    batch_top_k: u8,
) -> Result<BatchedDecodeResult> {
    let advanced = std::cell::Cell::new(false);
    inner_ar(
        weights, tokens, sessions, gpu_caches, gpu, eos_id, mask_eos_flags, want_logprobs_flags, batch_top_k, &advanced,
    )
    .map_err(|e| super::qwen::batched_err::attach_advanced(e, advanced.get()))
}

#[allow(clippy::too_many_arguments)]
fn inner_ar(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_logprobs_flags: &[bool],
    batch_top_k: u8,
    advanced: &std::cell::Cell<bool>,
) -> Result<BatchedDecodeResult> {
    let n = tokens.len();
    anyhow::ensure!(
        n == sessions.len() && n == gpu_caches.len() && n == mask_eos_flags.len() && n == want_logprobs_flags.len(),
        "qwen4moe batched decode: {n} tokens, {} sessions, {} caches, {} mask flags, {} logprobs flags",
        sessions.len(), gpu_caches.len(), mask_eos_flags.len(), want_logprobs_flags.len()
    );
    static SEEN_N: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    if once_per(&SEEN_N, n) {
        eprintln!("[q4m_cb] decode n={n}");
    }
    let ids: Vec<[u32; 1]> = tokens.iter().map(|&t| [t]).collect();
    let id_refs: Vec<&[u32]> = ids.iter().map(|a| a.as_slice()).collect();
    let head = RowsHead { eos_id, mask_eos: mask_eos_flags, want_logprobs: want_logprobs_flags, top_k: batch_top_k };
    let out = forward_rows_qwen4moe(weights, &id_refs, sessions, gpu_caches, gpu, &head, "ar", advanced)?;
    for s in sessions.iter_mut() {
        s.pos += 1;
    }
    Ok(BatchedDecodeResult { next_tokens: out.next_tokens, logprobs: out.logprobs })
}

/// Fused N x M verify wrapper (cb_spec, plan.md 7.2): `ids[s]` = M = k + 1 tokens of session s at
/// `[session.pos, session.pos + M)`, M in 1..=`VERIFY_M_MAX`, N >= 1. One body call through every layer (no per-session
/// loop). Per session a [`VerifyOut`] (`argmax` unmasked, `hc_rows` when asked) and `session.pos += M`; `snaps[s]` slots
/// `0..M - 1` hold the state after each row (the contract of `verify_qwen4moe_snap`; rollback is the caller's). The
/// caller made the paged KV cover every range. M == 1 runs the AR arithmetic (rows_body keys every route on m): the
/// served path sends a batch with no draft to the AR wrapper instead. `snaps` may be empty only at M == 1.
/// `want_logits` keeps every row's logits on the device ([`q4m_verify_logits_dev`]) for a sampled session's draw.
#[allow(clippy::too_many_arguments)]
pub fn batched_verify_n_sessions_m_qwen4moe(
    weights: &ModelWeights,
    ids: &[&[u32]],
    sessions: &mut [&mut crate::cache::Session],
    caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    snaps: &[&Qwen4MoeRowSnaps],
    want_hc_rows: bool,
    want_logits: bool,
) -> Result<Vec<VerifyOut>> {
    let advanced = std::cell::Cell::new(false);
    inner_verify(weights, ids, sessions, caches, gpu, snaps, want_hc_rows, want_logits, &advanced)
        .map_err(|e| super::qwen::batched_err::attach_advanced(e, advanced.get()))
}

/// Device copy of the `hc_rows` of the last [`batched_verify_n_sessions_m_qwen4moe`] call whose session 0 cache is
/// `cache0`: `(ptr, floats)` of the call scratch's residual stream, row `r = s * m + t` at `ptr + r * HC * hidden`
/// (the same floats `want_hc_rows` reads back). Valid until the next rows forward on `cache0`'s scratch or the
/// cache's drop; a caller that consumes it from the in-order queue (e.g. `HcIn::Device` of the batched draft) in the
/// same scheduler tick needs no readback. `None` when the cache holds no qwen4moe call scratch.
pub fn q4m_verify_hc_rows_dev(cache0: &GpuSessionCache) -> Option<(*const f32, usize)> {
    let s = cache0.chunked_scratch.as_ref()?.qwen4moe_pf.as_ref()?;
    Some((s.res.as_ptr() as *const f32, s.res.len()))
}

/// Device pointer of the verify logits rows `[row0, row0 + n)` (`vocab` f32 each, row `r = s * m + t`) of the last
/// [`batched_verify_n_sessions_m_qwen4moe`] call with `want_logits` whose session 0 cache is `cache0`. Valid until the
/// next such call on `cache0`'s scratch or the cache's drop. `None` when the buffer does not hold the range.
pub fn q4m_verify_logits_dev(cache0: &GpuSessionCache, row0: usize, n: usize, vocab: usize) -> Option<*const f32> {
    let s = cache0.chunked_scratch.as_ref()?.qwen4moe_pf.as_ref()?;
    let buf = s.rows_tmp.vlogits.as_ref()?;
    let end = row0.checked_add(n)?.checked_mul(vocab)?;
    if end > buf.len() {
        return None;
    }
    // SAFETY: `row0 * vocab <= end <= buf.len()`.
    Some(unsafe { buf.as_ptr().add(row0 * vocab) })
}

#[allow(clippy::too_many_arguments)]
fn inner_verify(
    weights: &ModelWeights,
    ids: &[&[u32]],
    sessions: &mut [&mut crate::cache::Session],
    caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    snaps: &[&Qwen4MoeRowSnaps],
    want_hc_rows: bool,
    want_logits: bool,
    advanced: &std::cell::Cell<bool>,
) -> Result<Vec<VerifyOut>> {
    let n = ids.len();
    anyhow::ensure!(n >= 1 && n == sessions.len() && n == caches.len(), "qwen4moe batched verify: {n} id lists, {} sessions, {} caches", sessions.len(), caches.len());
    let m = ids[0].len();
    anyhow::ensure!((1..=VERIFY_M_MAX).contains(&m), "qwen4moe batched verify: {m} rows not in 1..={VERIFY_M_MAX}");
    anyhow::ensure!(m == 1 || snaps.len() == n, "qwen4moe batched verify: {} snapshot sets for {n} sessions", snaps.len());
    static SEEN_NM: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    if once_per(&SEEN_NM, (n, m)) {
        eprintln!("[q4m_cb] verify n={n} m={m}");
    }
    let rows = n * m;
    let mask = vec![false; rows];
    let want_lp = vec![false; rows];
    let head = RowsHead { eos_id: 0, mask_eos: &mask, want_logprobs: &want_lp, top_k: 1 };
    let extra = RowsExtra { snaps: (m >= 2).then_some(snaps), want_hc_rows, want_logits };
    let out = forward_rows_inner(weights, ids, sessions, caches, gpu, &head, "verify", advanced, &extra)?;
    for s in sessions.iter_mut() {
        s.pos += m;
    }
    let wide = HC * weights.hidden_size;
    Ok((0..n)
        .map(|i| VerifyOut {
            argmax: out.next_tokens[i * m..(i + 1) * m].to_vec(),
            logits: None,
            hc_rows: out.hc_rows.as_ref().map(|h| h[i * m * wide..(i + 1) * m * wide].to_vec()),
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------------------
// the body
// ---------------------------------------------------------------------------------------------------------

/// SOA (scales, values) device pointers of a Q8_0 projection the GDN core can read (64 B aligned).
fn q8_0_soa(dtype: u32, soa: &Option<(DeviceView<u8>, DeviceView<u8>)>) -> Option<(*const u16, *const i8)> {
    if dtype != DTYPE_Q8_0 {
        return None;
    }
    let (sc, va) = soa.as_ref()?;
    let (sc, va) = (sc.as_ptr(), va.as_ptr());
    if (sc as usize | va as usize) & 63 != 0 {
        return None;
    }
    Some((sc as *const u16, va as *const i8))
}

/// [`rows_body_tmp`] on the grow-only call scratch of `s` (taken out for the call, put back on every exit).
#[allow(clippy::too_many_arguments)]
fn rows_body(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    kv: &Qwen4MoeKv,
    ids: &[&[u32]],
    sessions: &mut [&mut crate::cache::Session],
    caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    buf: &mut ScratchBuffers,
    s: &mut Qwen4MoePrefillScratch,
    head: &RowsHead<'_>,
    hidden: usize,
    eps: f32,
    advanced: &std::cell::Cell<bool>,
    extra: &RowsExtra<'_>,
) -> Result<RowsOut> {
    let mut tmp = std::mem::take(&mut s.rows_tmp);
    let r = rows_body_tmp(weights, g4, kv, ids, sessions, caches, gpu, buf, s, &mut tmp, head, hidden, eps, advanced, extra);
    s.rows_tmp = tmp;
    r
}

#[allow(clippy::too_many_arguments)]
fn rows_body_tmp(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    kv: &Qwen4MoeKv,
    ids: &[&[u32]],
    sessions: &mut [&mut crate::cache::Session],
    caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    buf: &mut ScratchBuffers,
    s: &mut Qwen4MoePrefillScratch,
    tmp: &mut RowsTmp,
    head: &RowsHead<'_>,
    hidden: usize,
    eps: f32,
    advanced: &std::cell::Cell<bool>,
    extra: &RowsExtra<'_>,
) -> Result<RowsOut> {
    let n = sessions.len();
    let m = ids[0].len();
    let rows = n * m;
    let vocab = weights.vocab_size;
    let ple_layer = g4.ple_params.layer;
    let page = caches[0].page_size;

    // Per-session start positions and the highest position of the call.
    let sess_pos: Vec<i32> = sessions.iter().map(|x| x.pos as i32).collect();
    let pos_max = sessions.iter().map(|x| x.pos + m - 1).max().unwrap_or(0);
    let n_blocks = sessions.iter().map(|x| x.max_context.div_ceil(page)).max().unwrap_or(0) as i32;
    let max_ctx = sessions.iter().map(|x| x.max_context).max().unwrap_or(0);

    // hc-rows branch (WP-HC): decided once, before the first state write; shared with the expected tally.
    let hc_rows = q4m_hc_rows_ok(weights, g4);

    // Up-front refusals (RT-101 / RT-105), before the first state write: a model shape or context the fused
    // entry cannot serve, and two sessions sharing one block table (the entry returns -4: they would race on the
    // index pool). The engine gives each session its own table; a violation bails here like any bad argument.
    {
        let n_kv = weights.config.n_kv_heads;
        if let Some(why) = q4m_k::idx_attn_decode_unsupported(
            max_ctx, page, hidden, kv.n_q_heads, n_kv, weights.config.head_dim, kv.top_k / KPOOL,
        ) {
            bail!("qwen4moe batched decode: idx_attn_rows cannot serve max_ctx {max_ctx}: {why}");
        }
        for (il, layer) in weights.layers.iter().enumerate().take(weights.n_layers) {
            if layer.layer_type == LayerType::Gdn {
                continue;
            }
            let mut seen: Vec<u64> = Vec::with_capacity(n);
            for c in caches.iter() {
                let bts = c.fa_block_tables_dev.as_ref().ok_or_else(|| anyhow!("qwen4moe layer {il}: fa_block_tables_dev not set"))?;
                let bt = bts[c.sub_idx(il)].as_ptr() as u64;
                if seen.contains(&bt) {
                    bail!("qwen4moe layer {il}: two sessions share one block table (idx_attn_rows would race on the index pool)");
                }
                seen.push(bt);
            }
        }
    }

    // Restore -> session history before the first row-id formation, then the first state write: PLE histories.
    for (sess, c) in sessions.iter_mut().zip(caches.iter()) {
        ple_history_sync(&c.ple_history, &mut sess.ple_history);
    }
    advanced.set(true);
    let mut ple_ids: Vec<[i32; PLE_N_HEADS]> = Vec::with_capacity(rows);
    for i in 0..n {
        let sess = &mut *sessions[i];
        let c = &mut *caches[i];
        ple_ids.extend(ple_chunk_row_ids(&mut sess.ple_history, &mut c.ple_history, ids[i], &g4.ple_params));
    }
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
        pf.issue(ple_ids.clone());
    }

    // Host inputs of a snapshot verify (m >= 2 with snapshots) go through the pinned staging of `s` with in-queue
    // copies (`upload`, as the solo snapshot verify): the call ends in a blocking argmax readback, so the staging is
    // free again at the next call. Other calls keep the blocking copies.
    let pinned = extra.snaps.is_some();
    let pin_sizes = s.pin_sizes();
    // Embedding of the R rows (host dequant) -> block_out; layer 0 INIT broadcasts it to every stream.
    {
        use crate::model::weights::tensor_dtype;
        let flat: Vec<u32> = ids.iter().flat_map(|a| a.iter().copied()).collect();
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let emb = crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, &flat, hidden)?;
        upload(&mut s.pin, pin_sizes, PinSlot::Emb, &s.block_out, &emb, pinned)?;
    }
    // Positions of row (s, t) on the 3 axes, laid out [3][R].
    {
        let mut flat = Vec::with_capacity(rows);
        for sp in &sess_pos {
            for t in 0..m {
                flat.push(*sp + t as i32);
            }
        }
        upload(&mut s.pin, pin_sizes, PinSlot::Pos, &buf.positions, &[flat.clone(), flat.clone(), flat].concat(), pinned)?;
    }

    // Row ranges of the FA ops (C-CAP) and the call scratch.
    let ranges = q4m_k::q4m_rows_ranges(rows, q4m_cb_row_cap());
    let range_rows = ranges.iter().map(|r| r.1).max().unwrap_or(1);
    let top_g = kv.top_k / KPOOL;
    let (g_conv, g_o, g_part) = q4m_k::q4m_gdn_core_rows_scratch(n, m);
    // The idx_attn stride is this call's (highest position); the buffer is sized for the sessions' max_context so it
    // does not regrow as the positions advance.
    let (ia_stride, _, ia_ctr_n) = q4m_k::q4m_idx_attn_rows_scratch(range_rows, pos_max + 1);
    let ia_cap = q4m_k::q4m_idx_attn_rows_scratch(range_rows, max_ctx.max(pos_max + 1)).1;
    RowsTmp::grow(&mut tmp.ia_scr, gpu, ia_cap, false)?;
    RowsTmp::grow(&mut tmp.ia_ctr, gpu, ia_ctr_n, true)?;
    RowsTmp::grow(&mut tmp.gdn_conv, gpu, g_conv, false)?;
    RowsTmp::grow(&mut tmp.gdn_o, gpu, g_o, false)?;
    RowsTmp::grow(&mut tmp.gdn_part, gpu, g_part, false)?;
    let hc_stride = if hc_rows {
        let hc_range_rows = q4m_k::q4m_rows_ranges(rows, Some(q4m_k::Q4M_HC_ROWS_CAP)).iter().map(|r| r.1).max().unwrap_or(1);
        let (stride, n_f32) = q4m_k::q4m_hc_mix_rows_scratch(hc_range_rows);
        RowsTmp::grow(&mut tmp.hc, gpu, n_f32, false)?;
        Some(stride)
    } else {
        None
    };
    // LM-head top-k outputs (sized below by the head's row ranges and k).
    let k = (head.top_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);
    let lm_cap = laiath_kernels::qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX;
    let lm_ranges = q4m_k::q4m_rows_ranges(rows, Some(lm_cap));
    let logits_rows = lm_ranges.iter().map(|r| r.1).max().unwrap_or(1);
    RowsTmp::grow(&mut tmp.lse, gpu, logits_rows, false)?;
    RowsTmp::grow(&mut tmp.ids, gpu, logits_rows * k, false)?;
    RowsTmp::grow(&mut tmp.tlg, gpu, logits_rows * k, false)?;
    if extra.want_logits {
        // Sized for the longest round of these sessions: a shorter or longer draft does not reallocate.
        RowsTmp::grow(&mut tmp.vlogits, gpu, n * VERIFY_M_MAX * vocab, false)?;
    }
    let tmp: &RowsTmp = tmp;
    let rs = RowsScratch {
        gdn_conv: RowsTmp::get(&tmp.gdn_conv),
        gdn_o: RowsTmp::get(&tmp.gdn_o),
        gdn_part: RowsTmp::get(&tmp.gdn_part),
        ia: IaScratch { scratch: RowsTmp::get(&tmp.ia_scr), ctr: RowsTmp::get(&tmp.ia_ctr), stride: ia_stride },
        hc: hc_stride.map(|st| (RowsTmp::get(&tmp.hc), st)),
    };
    let mut range_pos: Vec<DeviceBuffer<i32>> = Vec::new();
    if ranges.len() > 1 {
        // Row r (global) sits at `sess_pos[r / m] + r % m`; each range's positions are laid out `[3][nr]` for the glue.
        let row_pos: Vec<i32> = (0..rows).map(|r| sess_pos[r / m] + (r % m) as i32).collect();
        for &(r0, nr) in &ranges {
            let flat = &row_pos[r0..r0 + nr];
            let b = gpu.alloc::<i32>(3 * nr)?;
            b.copy_from_host(&[flat, flat, flat].concat())?;
            range_pos.push(b);
        }
    }
    let geo = FaGeo { sess_pos: &sess_pos, m, n_blocks, page: page as i32, top_g: top_g as i32, ranges: &ranges, range_pos };

    // `p` is the same at layer start and end: the mixer mix writes `inj[1]`, the FFN mix reads it.
    let p = 0usize;
    let p1 = 1 - p;
    let mut block_prev: *const f32 = s.block_out.as_ptr();
    for il in 0..weights.n_layers {
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4moe.as_ref() else {
            bail!("qwen4moe layer {il}: no qwen4moe layer weights");
        };
        let np = std::ptr::null();

        // ---- mixer mix (A-E); the PLE layer combines, runs PLE over all R rows, then norms ----
        if hc_rows {
            let inj_p = s.inj[p].as_ptr();
            unsafe {
                if il == 0 {
                    hc_rows_mix(
                        s, &rs, k5::HC_MODE_INIT, block_prev, inj_p, layer.attn_norm.as_ptr(), Some(&q4.hc_attn_inject),
                        &q4.hc_attn_down, &q4.hc_attn_up, s.inj[1 - p].as_mut_ptr(), buf.scratch.as_mut_ptr(), rows, eps,
                        il, "mixer",
                    )?;
                } else if il == ple_layer {
                    // COMBINE-only through hc_a directly (the chain's `hca` would print the fallback tier line).
                    hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps, 0, rows)?;
                    kernel_tier_once("q4m_cb_hc_combine", "f32", "fast");
                    tally(T_HC);
                    ple_rows(weights, g4, q4, &ple_ids, caches, s, eps, m, extra.snaps)?;
                    hc_rows_mix(
                        s, &rs, k5::HC_MODE_NORM_ONLY, np, np, layer.attn_norm.as_ptr(), Some(&q4.hc_attn_inject),
                        &q4.hc_attn_down, &q4.hc_attn_up, s.inj[1 - p].as_mut_ptr(), buf.scratch.as_mut_ptr(), rows, eps,
                        il, "mixer",
                    )?;
                } else {
                    hc_rows_mix(
                        s, &rs, k5::HC_MODE_COMBINE, block_prev, inj_p, layer.attn_norm.as_ptr(), Some(&q4.hc_attn_inject),
                        &q4.hc_attn_down, &q4.hc_attn_up, s.inj[1 - p].as_mut_ptr(), buf.scratch.as_mut_ptr(), rows, eps,
                        il, "mixer",
                    )?;
                }
            }
        } else {
        let (w_inj_attn, w_down_attn, w_up_attn) =
            unsafe { hc_group_bf16(s, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up)? };
        unsafe {
            if il == 0 {
                hca(s, k5::HC_MODE_INIT, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, rows)?;
            } else if il == ple_layer {
                hca(s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps, rows)?;
                ple_rows(weights, g4, q4, &ple_ids, caches, s, eps, m, extra.snaps)?;
                hca(s, k5::HC_MODE_NORM_ONLY, np, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, rows)?;
            } else {
                hca(s, k5::HC_MODE_COMBINE, block_prev, p, layer.attn_norm.as_ptr(), w_inj_attn, true, true, eps, rows)?;
            }
            hcb(s, w_down_attn, w_up_attn, buf.scratch.as_mut_ptr(), 0, rows)?;
        }
        }

        // ---- mixer ----
        if layer.layer_type == LayerType::Gdn {
            let gdn = layer
                .gdn
                .as_ref()
                .ok_or_else(|| anyhow!("qwen4moe layer {il}: GDN layer without GdnWeights"))?;
            gdn_rows(gdn, weights, buf, caches, &rs, il, n, m, gpu, extra.snaps)?;
        } else {
            // The FA-DO steps need the bf16 shadows present at every m (WP-FA2): they stay.
            fa_rows(weights, kv, layer, il, caches, buf, &rs, &geo, rows)?;
        }
        let mixer_out: *const f32 = buf.attn_out.as_ptr();

        // ---- FFN mix (A-E): the collapsed rows go straight to `scratch2`, the MoE input ----
        let moe_in = buf.scratch2.as_mut_ptr();
        if hc_rows {
            unsafe {
                hc_rows_mix(
                    s, &rs, k5::HC_MODE_COMBINE, mixer_out, s.inj[p1].as_ptr(), layer.post_attention_norm.as_ptr(),
                    Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up, s.inj[1 - p1].as_mut_ptr(), moe_in, rows,
                    eps, il, "ffn",
                )?;
            }
        } else {
        unsafe {
            let (w_inj_ffn, w_down_ffn, w_up_ffn) =
                hc_group_bf16(s, Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up)?;
            hca(s, k5::HC_MODE_COMBINE, mixer_out, p1, layer.post_attention_norm.as_ptr(), w_inj_ffn, true, true, eps, rows)?;
            hcb(s, w_down_ffn, w_up_ffn, moe_in, 0, rows)?;
        }
        }
        // ---- MoE over all R rows: result (routed + gated shared expert, no residual) into `block_out` ----
        // rows == 1: the fused m = 1 symbol; rows >= 2: one PR 297 rows call per range of at most
        // min(MOE_Q4K_DECODE_ROWS_M_MAX, scratch rows) rows (`moe_rows_fused`); this host's rows stay <= the FA cap.
        const _: () = assert!(q4m_k::Q4M_ROWS_FA_CAP <= MOE_M_MAX);
        let moe_dt = match layer.moe.gate_exp_dtype {
            DTYPE_IQ4_XS => "iq4_xs",
            DTYPE_Q4_K => "q4_k",
            DTYPE_Q5_K => "q5_k",
            _ => "other",
        };
        match moe_rows_route(rows, layer.moe.gate_exp_dtype)? {
            MoeRoute::Fused1 => {
                kernel_tier_once("q4m_cb_moe_decode", moe_dt, "fast");
            }
            MoeRoute::Rows => {
                kernel_tier_once("q4m_cb_moe_rows", moe_dt, "fast");
            }
        }
        moe_rows_fused(weights, il, moe_in as *const f32, s.block_out.as_mut_ptr(), rows, &mut s.moe)?;
        for _ in 0..moe_calls(rows) {
            match layer.moe.gate_exp_dtype {
                DTYPE_IQ4_XS => tally(T_MOE_IQ4XS),
                DTYPE_Q4_K => tally(T_MOE_Q4K),
                DTYPE_Q5_K => tally(T_MOE_Q5K6K),
                _ => {}
            }
        }
        block_prev = s.block_out.as_ptr();
    }

    // ---- head: one batched COMBINE (adds the last MoE output, writes `xn`), then per row hc down/up + LM head ----
    // hc-rows branch: ONE rows-entry call per range does combine + norm + down / act / up / collapse into `s.mixed`.
    let head_w = if hc_rows {
        unsafe {
            hc_rows_mix(
                s, &rs, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), s.inj[0].as_ptr(), weights.output_norm.as_ptr(), None,
                &g4.output_hc_down, &g4.output_hc_up, std::ptr::null_mut(), s.mixed.as_mut_ptr(), rows, eps,
                weights.n_layers, "head",
            )?;
        }
        None
    } else {
        unsafe {
            hca(s, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), 0, weights.output_norm.as_ptr(), std::ptr::null(), true, false, eps, rows)?;
        }
        let (_, w_down_head, w_up_head) = unsafe { hc_group_bf16(s, None, &g4.output_hc_down, &g4.output_hc_up)? };
        Some((w_down_head, w_up_head))
    };
    anyhow::ensure!(buf.argmax_out.len() >= rows, "qwen4moe rows: argmax_out {} < {rows} rows", buf.argmax_out.len());
    let mut next_tokens = vec![0u32; rows];
    let mut logprobs: Vec<Option<TokenLogprobs>> = (0..rows).map(|_| None).collect();
    let mut any_argmax = false;
    if let Some((w_down_head, w_up_head)) = head_w {
        for r in 0..rows {
            unsafe {
                hc_bcde(s, w_down_head, w_up_head, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
            }
        }
    }
    // LM head: Q8_0 SOA output only (DA-36, no matvec-loop fallback), same gates as the decode head's aosparity kernel.
    let soa_gate = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
    let head_w8 = match &weights.output_kq_soa {
        Some(crate::model::weights::KQuantSoa::Q8_0 { scales, values })
            if weights.output_dtype == DTYPE_Q8_0 && hidden % 256 == 0
                && soa_gate("LAIATH_PREFILL_SOA_KQ") && soa_gate("LAIATH_PREFILL_SOA_KQ_Q8_0")
                && scales.len() >= vocab * hidden / 32 * 2
                && (scales.as_ptr() as usize | values.as_ptr() as usize) & 15 == 0 =>
        {
            (scales.as_ptr() as *const u16, values.as_ptr() as *const i8)
        }
        _ => bail!("qwen4moe batched LM head op=lm_head_rows: output weight (dtype {}) is not a 16 B aligned Q8_0 SOA projection", weights.output_dtype),
    };
    let any_masked_or_lp = (0..rows).any(|r| head.want_logprobs[r] || head.mask_eos[r]);
    // `[range rows][vocab]` logits of one call, only when some row needs a top-k pass (else the kernel skips the write).
    // With `want_logits` the rows go to `vlogits`, which the top-k pass then reads.
    let head_logits = if any_masked_or_lp && !extra.want_logits { Some(gpu.alloc::<f32>(logits_rows * vocab)?) } else { None };
    let (lse_buf, ids_buf, tlg_buf) = (RowsTmp::get(&tmp.lse), RowsTmp::get(&tmp.ids), RowsTmp::get(&tmp.tlg));
    for &(r0, nr) in &lm_ranges {
        let rr = r0..r0 + nr;
        let need_logits = rr.clone().any(|r| head.want_logprobs[r] || head.mask_eos[r]);
        let lg_ptr = if extra.want_logits {
            // SAFETY: `vlogits` holds `rows * vocab` f32 or more, and `r0 + nr <= rows`.
            unsafe { RowsTmp::get(&tmp.vlogits).as_mut_ptr().add(r0 * vocab) }
        } else {
            match (&head_logits, need_logits) {
                (Some(b), true) => b.as_mut_ptr(),
                _ => std::ptr::null_mut(),
            }
        };
        let rc = unsafe {
            laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(
                head_w8.0, head_w8.1, s.mixed.as_ptr().add(r0 * hidden), lg_ptr, buf.argmax_out.as_mut_ptr().add(r0),
                vocab as i32, hidden as i32, nr as i32,
            )
        };
        check_rc("batched LM head rows", rc)?;
        kernel_tier_once("q4m_cb_head_rows", "q8_0", "fast");
        tally(T_HEAD);
        any_argmax |= rr.clone().any(|r| !head.want_logprobs[r] && !head.mask_eos[r]);
        if !need_logits {
            continue;
        }
        // One top-k + lse call per mask value used by the range's logprobs or masked greedy rows; its readback
        // completes before the next call reuses the output buffers.
        for mask in [0i32, 1] {
            let uses = |r: usize| {
                let rmask = i32::from(head.mask_eos[r]);
                rmask == mask && (head.want_logprobs[r] || head.mask_eos[r])
            };
            if !rr.clone().any(uses) {
                continue;
            }
            let rc = unsafe {
                elementwise::laiath_logprobs_topk_rows(
                    lg_ptr, vocab as i32, head.eos_id as i32, mask, k as i32,
                    lse_buf.as_mut_ptr(), ids_buf.as_mut_ptr(), tlg_buf.as_mut_ptr(), nr as i32,
                )
            };
            check_rc("batched logprobs_topk_rows", rc)?;
            let mut lse = vec![0.0f32; nr];
            let mut tid = vec![0i32; nr * k];
            let mut tlg = vec![0.0f32; nr * k];
            lse_buf.copy_to_host(&mut lse)?;
            ids_buf.copy_to_host(&mut tid)?;
            tlg_buf.copy_to_host(&mut tlg)?;
            for r in rr.clone().filter(|&r| uses(r)) {
                let i = r - r0;
                let (ids, lgs) = (&tid[i * k..(i + 1) * k], &tlg[i * k..(i + 1) * k]);
                next_tokens[r] = ids[0] as u32;
                if head.want_logprobs[r] {
                    let top: Vec<(u32, f32)> = ids
                        .iter()
                        .zip(lgs.iter())
                        .filter(|&(&id, _)| id >= 0)
                        .map(|(&id, &lg)| (id as u32, lg - lse[i]))
                        .collect();
                    logprobs[r] = Some(TokenLogprobs { chosen_logprob: lgs[0] - lse[i], top });
                }
            }
        }
    }
    if any_argmax {
        let mut a = vec![0i32; rows];
        buf.argmax_out.copy_to_host(&mut a)?;
        for r in 0..rows {
            // Rows with logprobs or a masked greedy row took their token from the top-k pass above.
            if !head.want_logprobs[r] && !head.mask_eos[r] {
                next_tokens[r] = a[r] as u32;
            }
        }
    }
    let hc_rows_out = if extra.want_hc_rows {
        // `s.res` holds the post-last-layer stream of every row (the head combine updated it in place).
        let nf = rows * HC * hidden;
        anyhow::ensure!(s.res.len() >= nf, "qwen4moe rows: res {} < {nf} floats", s.res.len());
        let mut v = vec![0.0f32; nf];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                v.as_mut_ptr() as *mut u8, s.res.as_ptr() as *const u8, (nf * std::mem::size_of::<f32>()) as i64,
            );
        }
        Some(v)
    } else {
        None
    };
    Ok(RowsOut { next_tokens, logprobs, hc_rows: hc_rows_out })
}

/// `hc_a` over rows `[0, rows)` with the hc tally.
#[allow(clippy::too_many_arguments)]
unsafe fn hca(
    s: &Qwen4MoePrefillScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, with_xn: bool, inj_out: bool, eps: f32, rows: usize,
) -> Result<()> {
    unsafe { hc_a(s, mode, block_out, p, gamma, w_inject, with_xn, inj_out, eps, 0, rows)? };
    kernel_tier_once("q4m_cb_hc_mix", "f32", "fallback");
    tally(T_HC);
    Ok(())
}

/// `hc_bcde` with the hc tally.
unsafe fn hcb(
    s: &Qwen4MoePrefillScratch, w_down: *const u16, w_up: *const u16, out: *mut f32, r0: usize, n: usize,
) -> Result<()> {
    unsafe { hc_bcde(s, w_down, w_up, out, r0, n)? };
    tally(T_HC);
    Ok(())
}

/// One hc mix (K5 steps A-E) over rows `[0, rows)` through `laiath_q4m_hc_mix_rows_q8`, one call per range of
/// `q4m_rows_ranges(rows, Some(Q4M_HC_ROWS_CAP))` (WP-HC, every m, Q8_0 hc only). Per-row pointers are offset to the
/// range start; a null `block_out` / `inj_prev` / `inj_out` stays null. `w_inject` `None` = both inject pointers null.
/// `il` / `what` name the mix in the error (`what`: mixer, ffn or head).
#[allow(clippy::too_many_arguments)]
unsafe fn hc_rows_mix(
    s: &Qwen4MoePrefillScratch, rs: &RowsScratch, mode: i32, block_out: *const f32, inj_prev: *const f32,
    gamma: *const f32, w_inject: Option<&HcWeight>, w_down: &HcWeight, w_up: &HcWeight, inj_out: *mut f32,
    mixed: *mut f32, rows: usize, eps: f32, il: usize, what: &str,
) -> Result<()> {
    let (Some(dn), Some(up)) = (w_down.q8(), w_up.q8()) else {
        bail!("qwen4moe batched layer {il} {what} hc_mix: down/up are not Q8_0");
    };
    let inj = match w_inject {
        None => (std::ptr::null(), std::ptr::null()),
        Some(w) => w.q8().ok_or_else(|| anyhow!("qwen4moe batched layer {il} {what} hc_mix: inject is not Q8_0"))?,
    };
    let Some((scratch, stride)) = rs.hc.as_ref() else {
        bail!("qwen4moe batched layer {il} {what} hc_mix: no hc rows scratch");
    };
    let (wide, hidden) = (HC * s.hidden, s.hidden);
    // 2..=HC_MIX_MROW_ROWS_MAX rows: one m-row launch (`laiath_qwen4moe_hc_mix_mrow_q8`, the solo verify's mix, weights read
    // once; each row bit-identical to `hc_mix_decode_q8`, as every row of `hc_mix_rows_q8` is). Scratch = the first
    // rows * low_rank floats of the rows scratch. -5 (grid not co-resident) falls through to the rows kernel below.
    if hc_mrow_rows(rows) && scratch.len() >= rows * s.low_rank {
        let rc = unsafe {
            q4m_k::laiath_qwen4moe_hc_mix_mrow_q8(
                mode, rows as i32, s.res.as_mut_ptr(), block_out, inj_prev, gamma, inj.0, inj.1, dn.0, dn.1, up.0,
                up.1, scratch.as_mut_ptr(), mixed, inj_out, HC as i32, hidden as i32, s.low_rank as i32, eps,
            )
        };
        if rc == 0 {
            kernel_tier_once("q4m_cb_hc_mix", "mrow_q8", "fast");
            tally(T_HC);
            return Ok(());
        }
        if rc != -5 {
            bail!("qwen4moe batched layer {il} {what} hc_mix m-row (rows={rows}) failed rc={rc}");
        }
    }
    for (r0, nr) in q4m_k::q4m_rows_ranges(rows, Some(q4m_k::Q4M_HC_ROWS_CAP)) {
        let off = |p: *const f32, per: usize| if p.is_null() { p } else { unsafe { p.add(r0 * per) } };
        let rc = unsafe {
            q4m_k::laiath_q4m_hc_mix_rows_q8(
                mode, s.res.as_mut_ptr().add(r0 * wide), off(block_out, hidden), off(inj_prev, HC), gamma,
                inj.0, inj.1, dn.0, dn.1, up.0, up.1, scratch.as_mut_ptr(), *stride as i32,
                mixed.add(r0 * hidden), off(inj_out as *const f32, HC) as *mut f32, nr as i32, HC as i32,
                s.hidden as i32, s.low_rank as i32, eps,
            )
        };
        if rc != 0 {
            bail!("qwen4moe batched layer {il} {what} hc_mix failed rc={rc}");
        }
        kernel_tier_once("q4m_cb_hc_mix", "q8_0", "fast");
        for _ in 0..HC_ROWS_TALLY_PER_CALL {
            tally(T_HC);
        }
    }
    Ok(())
}

/// PLE at the PLE layer over R rows (C-PLE): host gather of every row's ids, K4 key/value gemms over R rows, one
/// `laiath_q4m_ple_mix_rows_snap_f32` over all sessions (each session's own conv state; at m >= 2 with `snaps` the
/// per-session per-slot conv snapshot table `[s * (m - 1) + t]`, slot t = the PLE conv state after row t).
#[allow(clippy::too_many_arguments)]
fn ple_rows(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    q4: &Qwen4MoeLayerWeights,
    ple_ids: &[[i32; PLE_N_HEADS]],
    caches: &[&mut GpuSessionCache],
    s: &mut Qwen4MoePrefillScratch,
    eps: f32,
    m: usize,
    snaps: Option<&[&Qwen4MoeRowSnaps]>,
) -> Result<()> {
    let pp = &g4.ple_params;
    let rows = ple_ids.len();
    let (Some(ple_key), Some(ple_value), Some(conv1d), Some(nk), Some(nq), Some(nc)) = (
        q4.ple_key.as_ref(), q4.ple_value.as_ref(), q4.ple_conv1d.as_ref(),
        q4.ple_norm_key.as_ref(), q4.ple_norm_query.as_ref(), q4.ple_norm_conv.as_ref(),
    ) else {
        bail!("qwen4moe PLE layer {}: missing ple tensors", pp.layer);
    };
    let conv_elems = crate::model::arch::qwen4moe_ple::ple_state_elems(pp);
    let mut sess_state: Vec<u64> = Vec::with_capacity(caches.len());
    for c in caches.iter() {
        let st = c.ple_conv_state.as_ref().ok_or_else(|| anyhow!("qwen4moe PLE: GpuSessionCache has no ple_conv_state"))?;
        if st.len() < conv_elems {
            bail!("qwen4moe PLE: ple_conv_state len {} < {conv_elems}", st.len());
        }
        sess_state.push(st.as_mut_ptr() as u64);
    }

    let emb_len = s.emb_len;
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async() || p.is_ssd()) {
        let r = pf.collect_prefill(ple_ids).map_err(|e| anyhow!("qwen4moe PLE prefetch: {e}"))?;
        s.emb_host[..rows * emb_len].copy_from_slice(&r);
    } else {
        if g4.ple_source == crate::model::arch::qwen4moe_ple::PleSourceKind::Ssd {
            bail!("qwen4moe PLE: ple_source=ssd but no SSD prefetcher is attached");
        }
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4moe PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        for (i, row_ids) in ple_ids.iter().enumerate() {
            gather_rows(table, g4.ple.row_bytes, pp.head_dim, row_ids, &mut s.emb_host[i * emb_len..(i + 1) * emb_len])
                .map_err(|e| anyhow!("qwen4moe PLE gather: {e}"))?;
        }
    }
    // Snapshot verify: pinned in-queue copy (no queue drain in the middle of the layer loop), as the solo verify.
    let pin_sizes = s.pin_sizes();
    upload(&mut s.pin, pin_sizes, PinSlot::Ple, &s.emb, &s.emb_host[..rows * emb_len], snaps.is_some())?;

    let hidden = s.hidden;
    // KD-MV: ONE launch each for any row count, per row bit-equal to the m = 1 decode matvec (every m).
    kernel_tier_once("q4m_cb_ple_rows", "bf16", "fast");
    check_rc("ple key rows matvec", unsafe {
        q4m_k::laiath_q4m_bf16w_matvec_rows_f32io(
            ple_key.as_ptr() as *const u16, s.emb.as_ptr(), s.key.as_mut_ptr(),
            rows as i32, (HC * hidden) as i32, emb_len as i32,
        )
    })?;
    check_rc("ple value rows matvec", unsafe {
        q4m_k::laiath_q4m_bf16w_matvec_rows_f32io(
            ple_value.as_ptr() as *const u16, s.emb.as_ptr(), s.val.as_mut_ptr(),
            rows as i32, hidden as i32, emb_len as i32,
        )
    })?;
    let mut snap: Vec<u64> = Vec::new();
    if let Some(sn) = snaps.filter(|_| m >= 2) {
        for x in sn.iter() {
            for t in 0..m - 1 {
                snap.push(x.ple_slot_ptr(t)? as u64);
            }
        }
    }
    let rc = unsafe {
        q4m_k::laiath_q4m_ple_mix_rows_snap_f32(
            s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
            conv1d.as_ptr() as *const u16, &sess_state, &snap, s.ple_gate.as_mut_ptr(),
            m as i32, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps,
        )
    };
    check_rc("q4m ple_mix_rows", rc)?;
    tally(T_PLE);
    Ok(())
}

/// One GDN layer over R rows: the input projections over R rows (the batched matvecs of
/// `gdn_rows_device_conv`, steps 1 / 7+8 / 9), then ONE `laiath_q4m_gdn_core_rows` call that runs conv + SiLU,
/// the f32 recurrence, norm, output gate and `ssm_out` per row on each row's session state (in place).
#[allow(clippy::too_many_arguments)]
fn gdn_rows(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    caches: &mut [&mut GpuSessionCache],
    rs: &RowsScratch,
    il: usize,
    n: usize,
    m: usize,
    _gpu: &GpuDevice,
    snaps: Option<&[&Qwen4MoeRowSnaps]>,
) -> Result<()> {
    let rows = n * m;
    let hidden_size = weights.hidden_size;
    let gdn_cfg = weights.config.gdn();
    let (n_qk_heads, n_v_heads, s_k, s_v) = (gdn_cfg.n_qk_heads, gdn_cfg.n_v_heads, gdn_cfg.s_k, gdn_cfg.s_v);
    let (qkv_dim, v_dim) = (gdn_cfg.qkv_dim(), gdn_cfg.v_dim());
    let (c_qk, c_v, c_sk, c_hid) = q4m_k::GDN_CORE_DECODE_SHAPE;
    if (n_qk_heads, n_v_heads, s_k, s_v, hidden_size) != (c_qk, c_v, c_sk, c_sk, c_hid) || weights.hadamard.is_some() {
        bail!("qwen4moe layer {il} op=gdn_core_rows: shape (n_qk_heads {n_qk_heads}, n_v_heads {n_v_heads}, s_k {s_k}, s_v {s_v}, hidden {hidden_size}) unsupported");
    }
    let Some((out_sc, out_va)) = q8_0_soa(gdn.ssm_out_dtype, &gdn.ssm_out_soa) else {
        bail!("qwen4moe layer {il} dtype={} op=gdn_core_rows ssm_out: not a 64 B aligned Q8_0 SOA projection", gdn.ssm_out_dtype);
    };
    if buf.qkv.len() < rows * qkv_dim || buf.gate.len() < rows * v_dim || buf.attn_out.len() < rows * hidden_size {
        bail!("qwen4moe layer {il} op=gdn_core_rows: scratch below {rows} rows");
    }
    crate::model::forward::qwen::phase_state::set_gdn_bf16_prefill_ran(false);

    // 1-4. qkv / alpha / beta / gate projections of all rows through the fused in-proj kernels (Q8_0 SOA only, DA-36:
    // no fallback to the matvec loop): rows == 1 the decode symbol, rows 2..=GDN_INPROJ_ROWS_M_MAX (80 = BATCH_ROWS_MAX, KD-GDNIN) ONE rows call.
    let (n_qkv, n_ab, n_gate, k_in) = q4m_k::GDN_INPROJ_DECODE_SHAPE;
    if (qkv_dim, n_v_heads, v_dim, hidden_size) != (n_qkv, n_ab, n_gate, k_in) {
        bail!("qwen4moe layer {il} op=gdn_inproj_rows: shape (qkv {qkv_dim}, n_v_heads {n_v_heads}, v_dim {v_dim}, hidden {hidden_size}) unsupported");
    }
    let (Some(qkv_w), Some(alpha_w), Some(beta_w), Some(gate_w)) = (
        q8_0_soa(gdn.attn_qkv_dtype, &gdn.attn_qkv_soa),
        q8_0_soa(gdn.ssm_alpha_dtype, &gdn.ssm_alpha_soa),
        q8_0_soa(gdn.ssm_beta_dtype, &gdn.ssm_beta_soa),
        q8_0_soa(gdn.attn_gate_dtype, &gdn.attn_gate_soa),
    ) else {
        bail!("qwen4moe layer {il} op=gdn_inproj_rows: in-proj weights are not 64 B aligned Q8_0 SOA projections");
    };
    kernel_tier_once("q4m_cb_gdn_inproj_rows", "q8_0", "fast");
    for (r0, nr) in q4m_k::q4m_rows_ranges(rows, Some(q4m_k::GDN_INPROJ_ROWS_M_MAX)) {
        let rc = unsafe {
            let x = buf.scratch.as_ptr().add(r0 * hidden_size);
            let (qkv, alpha, beta, gate) = (
                buf.qkv.as_mut_ptr().add(r0 * n_qkv), buf.alpha.as_mut_ptr().add(r0 * n_ab),
                buf.beta.as_mut_ptr().add(r0 * n_ab), buf.gate.as_mut_ptr().add(r0 * n_gate),
            );
            if nr == 1 {
                q4m_k::laiath_qwen4moe_gdn_inproj_decode(
                    x, qkv_w.0, qkv_w.1, alpha_w.0, alpha_w.1, beta_w.0, beta_w.1, gate_w.0, gate_w.1,
                    qkv, alpha, beta, gate, n_qkv as i32, n_ab as i32, n_gate as i32, k_in as i32)
            } else {
                q4m_k::laiath_qwen4moe_gdn_inproj_rows(
                    x, qkv_w.0, qkv_w.1, alpha_w.0, alpha_w.1, beta_w.0, beta_w.1, gate_w.0, gate_w.1,
                    qkv, alpha, beta, gate, nr as i32, n_qkv as i32, n_ab as i32, n_gate as i32, k_in as i32)
            }
        };
        if rc != 0 {
            bail!("qwen4moe layer {il}: GDN in-proj (rows {r0}..{}) rc={rc}", r0 + nr);
        }
    }

    // 4. the core, one call: each session's f32 state and conv state are read at call time (the session cache
    // owns them; the kernel updates them in place, no ping-pong).
    let mut sess_conv: Vec<u64> = Vec::with_capacity(n);
    let mut sess_state: Vec<u64> = Vec::with_capacity(n);
    // Snapshot tables (KD-2): `[s * (m - 1) + t]` = the device pointer of session s's slot t of this layer (the f32 state /
    // conv state after row t, t in 0..m - 1); null tables = no snapshot (AR).
    let mut snap_state: Vec<u64> = Vec::new();
    let mut snap_conv: Vec<u64> = Vec::new();
    for (i, c) in caches.iter_mut().enumerate() {
        c.flush_gdn_f32_shadow();
        let idx = c.sub_idx(il);
        sess_conv.push(c.gdn_conv_states[idx].as_mut_ptr() as u64);
        sess_state.push(c.gdn_states[idx].as_mut_ptr() as u64);
        if let Some(sn) = snaps.filter(|_| m >= 2) {
            let l = sn[i].layer(idx);
            for t in 0..m - 1 {
                snap_state.push(l.gdn[t] as u64);
                snap_conv.push(l.conv[t] as u64);
            }
        }
    }
    let (snap_state_p, snap_conv_p) = if snap_state.is_empty() {
        (std::ptr::null(), std::ptr::null())
    } else {
        (snap_state.as_ptr(), snap_conv.as_ptr())
    };
    let rc = unsafe {
        q4m_k::laiath_q4m_gdn_core_rows(
            buf.qkv.as_ptr(), buf.alpha.as_ptr(), buf.beta.as_ptr(), buf.gate.as_ptr(),
            &sess_conv, &sess_state, snap_state_p, snap_conv_p,
            gdn.ssm_conv1d.as_ptr(), gdn.ssm_a.as_ptr(), gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(),
            out_sc, out_va,
            buf.attn_out.as_mut_ptr(), rs.gdn_conv.as_mut_ptr(), rs.gdn_o.as_mut_ptr(), rs.gdn_part.as_mut_ptr(),
            m as i32, n_qk_heads as i32, n_v_heads as i32, s_k as i32, hidden_size as i32)
    };
    if rc != 0 {
        bail!("qwen4moe layer {il}: GDN core rows (laiath_q4m_gdn_core_rows) rc={rc}");
    }
    tally(T_GDN);
    Ok(())
}

/// Row-range geometry shared by the FA layers of one call.
struct FaGeo<'a> {
    sess_pos: &'a [i32],
    m: usize,
    n_blocks: i32,
    page: i32,
    top_g: i32,
    ranges: &'a [(usize, usize)],
    /// More than one range: each range's positions laid out `[3][nr]` for the FA glue (empty at one range, which reads
    /// `buf.positions` `[3][R]`).
    range_pos: Vec<DeviceBuffer<i32>>,
}

/// One FA layer over R rows: K/V/q projection + norm + RoPE over R rows (`buf.positions` [3][R]), the indexer
/// projections over R rows, then per row range (one range at the default cap) the KD-1 FA write, indexer and
/// sparse FA at each row's own position in its session's paged pools, then gate + output projection over R rows.
#[allow(clippy::too_many_arguments)]
fn fa_rows(
    weights: &ModelWeights,
    kv: &Qwen4MoeKv,
    layer: &crate::model::weights::LayerWeights,
    il: usize,
    caches: &[&mut GpuSessionCache],
    buf: &mut ScratchBuffers,
    rs: &RowsScratch,
    geo: &FaGeo<'_>,
    rows: usize,
) -> Result<()> {
    let Some(fa) = layer.fa.as_ref() else {
        bail!("qwen4moe layer {il}: FA layer without FaWeights");
    };
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe layer {il}: no qwen4moe layer weights");
    };
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        bail!("qwen4moe layer {il}: missing indexer weights on an FA layer");
    };
    let n_kv = weights.config.n_kv_heads;
    let head_dim = weights.config.head_dim;
    if n_kv * head_dim != KV_STRIDE as usize {
        bail!("qwen4moe layer {il}: n_kv {n_kv} x head_dim {head_dim} != kv stride {KV_STRIDE}");
    }
    let hidden = weights.hidden_size;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;
    let q_row = kv.n_q_heads * head_dim;
    let kv_dim = KV_STRIDE as usize;

    // Pools (one backing for every session, checked at entry) and each session's block table of this layer.
    let fa_idx = caches[0].sub_idx(il);
    let Some(backing) = caches[0].fa_backing.as_ref() else {
        bail!("qwen4moe layer {il}: no shared KV backing");
    };
    if backing.idx.is_empty() {
        bail!("qwen4moe layer {il}: KV backing has no index pool");
    }
    let (k_mut, v_mut, k_ro, v_ro, idx_mut) =
        (backing.k_mut_ptr(fa_idx), backing.v_mut_ptr(fa_idx), backing.k_ptr(fa_idx), backing.v_ptr(fa_idx), backing.idx_mut_ptr(fa_idx));
    let mut sess_bt: Vec<u64> = Vec::with_capacity(caches.len());
    for c in caches.iter() {
        let bts = c.fa_block_tables_dev.as_ref().ok_or_else(|| anyhow!("qwen4moe layer {il}: fa_block_tables_dev not set"))?;
        sess_bt.push(bts[c.sub_idx(il)].as_ptr() as u64);
    }

    let sess_bt_s: &[u64] = &sess_bt;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    {
        // Every m (WP-FA2 at m == 1, KD-IA-M at m 2..=5): the FA-DO composition over R rows (as `fa_indexer_verify_do`,
        // row t equal to the solo AR decode FA step): bf16 input rounding, decode-order m-row Q8_0 projections, the
        // KD-FA null-pool glue, the per-row K/V write (KD-1), the fused indexer + sparse FA (`idx_attn_rows`, m rows per
        // session in row order), then gate + o_proj. No chain fallback (DA-36): a failed gate bails with its name.
        use crate::model::utils::has_kquant_bf16io;
        use crate::model::weights::KQuantSoa;
        use laiath_kernels::dequant as dq;
        let (n_heads, o_dim) = (weights.n_heads, kv.n_q_heads * head_dim);
        let qg_dim = o_dim * 2;
        if !(super::qwen4moe_attn::fa_glue_fused_on() && super::qwen4moe_attn::fa_glue_eligible(fa, weights, buf)) {
            bail!("qwen4moe layer {il}: batched FA rows: fa_glue_fused_on / fa_glue_eligible gate failed");
        }
        let (Some(KQuantSoa::Q8_0 { scales: q_sc, values: q_va }), Some((k_sc, k_va)), Some((v_sc, v_va))) =
            (fa.attn_q_kq_soa.as_ref(), fa.attn_k_soa.as_ref(), fa.attn_v_soa.as_ref())
        else {
            bail!("qwen4moe layer {il}: batched FA rows: Q/K/V weights are not Q8_0 SOA");
        };
        let Some(KQuantSoa::Q8_0 { scales: o_sc, values: o_va }) = fa.attn_output_kq_soa.as_ref() else {
            bail!("qwen4moe layer {il}: batched FA rows: o weights are not Q8_0 SOA");
        };
        if !has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa) {
            bail!("qwen4moe layer {il}: batched FA rows: o projection has no bf16io kernel");
        }
        if buf.attn_out_bf16.as_ref().is_none_or(|b| b.len() < rows * hidden)
            || buf.gate_bf16.as_ref().is_none_or(|b| b.len() < rows * o_dim)
            || buf.scratch_bf16.as_ref().is_none_or(|b| b.len() < rows * hidden)
            || buf.fa_q_gate.len() < rows * qg_dim || buf.fa_k.len() < rows * kv_dim || buf.fa_v.len() < rows * kv_dim
            || buf.fa_gate.len() < rows * o_dim || buf.fa_out.len() < rows * o_dim || buf.attn_out.len() < rows * hidden
        {
            bail!("qwen4moe layer {il}: batched FA rows: a bf16 shadow or FA scratch buffer is too small for {rows} rows");
        }
        if geo.page as usize % KPOOL != 0 {
            bail!("qwen4moe layer {il}: batched FA rows: page {} is not a multiple of KPOOL {KPOOL}", geo.page);
        }
        kernel_tier_once("q4m_cb_fa_rows", "q8_0", "fast");
        {
            use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
            FA_Q_BF16.with(|c| c.set(false));
            FA_OUT_BF16.with(|c| c.set(false));
        }
        // (1) the decode's bf16 input rounding over R rows: the bytes of sync_to_bf16 then sync_from_bf16, one launch.
        let rc = unsafe {
            elementwise::laiath_esimd_f32_bf16_roundtrip_dual(
                buf.scratch.as_mut_ptr(), buf.scratch_bf16.as_ref().expect("checked").as_mut_ptr(), (rows * hidden) as i32)
        };
        check_rc("batched FA input bf16 round trip", rc)?;
        let x16 = buf.scratch_bf16.as_ref().expect("checked").as_ptr();
        let rope_fa = weights.config.rope.fa;
        // Per range: projections, the glue, the K/V-only write (both idx pointers null), then the fused indexer + sparse
        // FA. No indexer q / k matvecs here: the fused entry projects them from the same input.
        kernel_tier_once("q4m_cb_idx_attn", "f32", "fast");
        let ia = &rs.ia;
        let pool_rows = (backing.k[fa_idx].len().min(backing.v[fa_idx].len()) / KV_STRIDE as usize) as i32;
        for (ri, &(r0, nr)) in geo.ranges.iter().enumerate() {
            let (r0_i, nr_i, m_i) = (r0 as i32, nr as i32, geo.m as i32);
            // (2) Q+gate and K/V projections of this range, decode-order m-row.
            let rc = unsafe {
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
                    q_sc.as_ptr() as *const u8, q_va.as_ptr() as *const u8, x16.add(r0 * hidden),
                    buf.fa_q_gate.as_mut_ptr().add(r0 * qg_dim), qg_dim as i32, hidden as i32, nr_i)
            };
            check_rc("batched FA Q+gate projection", rc)?;
            let rc = unsafe {
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                    k_sc.as_ptr(), k_va.as_ptr(), v_sc.as_ptr(), v_va.as_ptr(), x16.add(r0 * hidden),
                    buf.fa_k.as_mut_ptr().add(r0 * kv_dim), buf.fa_v.as_mut_ptr().add(r0 * kv_dim),
                    kv_dim as i32, hidden as i32, nr_i)
            };
            check_rc("batched FA K/V projection", rc)?;
            // (3) split + norm/RoPE Q, K (null pools: no K/V write here); positions laid out [3][nr] per range.
            let pos_ptr = if geo.ranges.len() == 1 { buf.positions.as_ptr() } else { geo.range_pos[ri].as_ptr() };
            let rc = unsafe {
                q4m_k::laiath_qwen4moe_fa_verify_glue(
                    nr_i, buf.fa_q_gate.as_ptr().add(r0 * qg_dim), buf.fa_q.as_mut_ptr().add(r0 * o_dim),
                    buf.fa_gate.as_mut_ptr().add(r0 * o_dim), buf.fa_k.as_mut_ptr().add(r0 * kv_dim),
                    buf.fa_v.as_ptr().add(r0 * kv_dim), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(),
                    pos_ptr, buf.mrope_section.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null(),
                    0, 0, 0, 0, n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32,
                    rope_fa.theta_base, 1e-6)
            };
            check_rc("batched FA verify glue", rc)?;
            tally(T_FA_WRITE);
            let rc = unsafe {
                q4m_k::laiath_q4m_kv_idx_write_rows(
                    k_mut, v_mut, std::ptr::null_mut(), sess_bt_s, geo.sess_pos, m_i, r0_i, nr_i,
                    geo.n_blocks, geo.page, KV_STRIDE, KV_STRIDE,
                    buf.fa_k.as_ptr().add(r0 * kv_dim), buf.fa_v.as_ptr().add(r0 * kv_dim), std::ptr::null())
            };
            check_rc("q4m kv_idx_write_rows", rc)?;
            tally(T_FA_WRITE);
            let rc = unsafe {
                q4m_k::laiath_q4m_idx_attn_rows(
                    buf.scratch.as_ptr().add(r0 * hidden), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
                    iq_norm.as_ptr(), ik_norm.as_ptr(),
                    idx_mut, sess_bt_s, geo.sess_pos, m_i, r0_i, nr_i, geo.n_blocks, geo.page,
                    buf.fa_q.as_ptr().add(r0 * q_row), k_ro, v_ro, KV_STRIDE, pool_rows, geo.top_g,
                    kv.n_q_heads as i32, n_kv as i32, hidden as i32, IDX_N_ROT, freq_base, IDX_EPS, scale,
                    buf.fa_out.as_mut_ptr().add(r0 * q_row), ia.scratch.as_mut_ptr(), ia.stride as i32, ia.ctr.as_mut_ptr())
            };
            check_rc("q4m idx_attn_rows", rc)?;
            tally(T_INDEXER);
        }
    }

    // (4) log per row in order, then gate + output projection for R rows (f32 attn_out).
    for sp in geo.sess_pos {
        for t in 0..geo.m {
            qwen4moe_kv::note_query(*sp as usize + t + 1, kv.top_k);
        }
    }
    // WP-FA2: gate (sigmoid, mul, f32->bf16 copy), decode-order o_proj, propagate to the f32 attn_out.
    use crate::model::weights::KQuantSoa;
    let Some(KQuantSoa::Q8_0 { scales: o_sc, values: o_va }) = fa.attn_output_kq_soa.as_ref() else {
        bail!("qwen4moe layer {il}: batched FA rows: o weights are not Q8_0 SOA");
    };
    let o_dim = kv.n_q_heads * head_dim;
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let nn = (rows * o_dim) as i32;
    // sigmoid, mul and the f32->bf16 copy in one launch (same per-element expressions and EPT-chunk rounding;
    // fa_gate / fa_out keep their pre-gate values, no later reader).
    let g16 = buf.gate_bf16.as_ref().ok_or_else(|| anyhow!("qwen4moe layer {il}: gate_bf16 missing"))?.as_mut_ptr();
    let rc = unsafe { elementwise::laiath_esimd_sigmoid_mul_bf16out(buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), g16, nn) };
    check_rc("batched FA gate sigmoid*mul->bf16", rc)?;
    let o16 = buf.attn_out_bf16.as_ref().ok_or_else(|| anyhow!("qwen4moe layer {il}: attn_out_bf16 missing"))?.as_mut_ptr();
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
            o_sc.as_ptr() as *const u8, o_va.as_ptr() as *const u8, g16 as *const u16, o16, hidden as i32,
            o_dim as i32, rows as i32)
    };
    check_rc("batched FA o_proj", rc)?;
    crate::model::bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, rows * hidden);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DA-32: the MoE route over rows 1..=80 and the three gate dtypes: `Fused1` iff rows == 1; other dtypes bail.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn moe_rows_decode_truth_table() {
        for rows in 1..=80usize {
            for d in [DTYPE_IQ4_XS, DTYPE_Q4_K, DTYPE_Q5_K] {
                let want = if rows == 1 { MoeRoute::Fused1 } else { MoeRoute::Rows };
                assert_eq!(moe_rows_route(rows, d).unwrap(), want, "rows={rows} dtype={d}");
            }
            assert!(moe_rows_route(rows, 14).is_err(), "rows={rows}: dtype 14 must bail");
        }
        // Calls per layer: one per range of MOE_Q4K_DECODE_ROWS_M_MAX (80, KD-MOE) rows.
        assert_eq!(moe_calls(1), 1);
        assert_eq!(moe_calls(4), 1);
        assert_eq!(moe_calls(5), 1);
        assert_eq!(moe_calls(6), 1);
        assert_eq!(moe_calls(20), 1);
        assert_eq!(moe_calls(21), 2);
    }

    /// DA-36: each guarded knob at its non-default value alone is refused naming the knob; defaults and the ignored
    /// knobs pass.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-moe", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_cb_knob_guard_table() {
        let none = |_: &str| None::<String>;
        assert!(q4m_cb_knob_check(&none).is_ok());
        let guarded: [(&str, &str); 13] = [
            ("LAIATH_QWEN4MOE_FA_GLUE_FUSED", "0"), ("LAIATH_QWEN4MOE_GDN_INPROJ_FUSED", "0"),
            ("LAIATH_QWEN4MOE_DECODE_LEAN", "0"), ("LAIATH_Q4M_VERIFY_PERROW_MOE", "0"),
            ("LAIATH_Q4M_VERIFY_PERROW_GDN", "0"), ("LAIATH_Q4M_VERIFY_GDN_MROW", "0"),
            ("LAIATH_Q4M_VERIFY_PERROW_HC", "0"), ("LAIATH_Q4M_VERIFY_HC_MROW", "0"),
            ("LAIATH_Q4M_VERIFY_PLE_ROWS", "0"), ("LAIATH_Q4M_VERIFY_FA_DO", "0"),
            ("LAIATH_Q4M_VERIFY_HEAD_ROWS", "0"), ("LAIATH_Q4M_VERIFY_FA_AR", "1"), ("LAIATH_Q4M_VERIFY_IDXV", "1"),
        ];
        for (knob, bad) in guarded {
            let one = |k: &str| (k == knob).then(|| bad.to_string());
            let e = q4m_cb_knob_check(&one).expect_err(knob).to_string();
            assert!(e.contains(knob) && e.contains("decode-equal kernels only"), "{knob}: {e}");
            // The default-valued setting of the same knob passes.
            let ok_v = if bad == "0" { "1" } else { "0" };
            let ok = |k: &str| (k == knob).then(|| ok_v.to_string());
            assert!(q4m_cb_knob_check(&ok).is_ok(), "{knob}={ok_v} must pass");
        }
        for knob in [
            "LAIATH_Q4M_VERIFY_IDX2", "LAIATH_Q4M_VERIFY_GDN_CORE1", "LAIATH_Q4M_VERIFY_GDN_COMMIT",
            "LAIATH_Q4M_VERIFY_MOE_MROW",
        ] {
            let ign = |k: &str| (k == knob).then(|| "0".to_string());
            assert!(q4m_cb_knob_check(&ign).is_ok(), "{knob}=0 is ignored");
        }
    }
}
