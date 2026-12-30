// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe batched verify forward: R rows of M sessions in ONE launch per kernel (plan C-ROWS, C-ROUND, C-REFUSE,
//! C-LINES; WP-S1q3).
//!
//! Multi-session copy of `verify_qwen4moe_snap` + `run_chunk` + `verify_body` (`qwen4moe_verify.rs`,
//! `qwen4moe_prefill.rs`). Every kernel of a stage is called once with all R rows of all M sessions (rows of session
//! s contiguous, `Q4mBatchRows`); session state (GDN states and logs, block tables, PLE conv states) reaches the
//! kernels through the per-round pointer bundle (`qwen4moe_batch_state::Bundle`, C-BUNDLE). There is no loop over
//! sessions, rows or row tiles around a kernel launch (DA-1), and no serial alternative: a shape or a kernel the
//! batched entries do not take is an `Err` (C-REFUSE), never a per-session / per-row run.
//!
//! The host loops in this file (per-session history / PLE-id preparation, the host embedding gather, the per-row
//! query log) launch nothing.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{bail, ensure, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::hc_mix as k5;
use laiath_kernels::ple as k7;
use laiath_kernels::qwen4moe as kd1;

use crate::cache::Session;
use crate::model::arch::qwen4moe::{HcWeight, Qwen4MoeGlobals, Qwen4MoeLayerWeights};
use crate::model::arch::qwen4moe_kv::{self, Qwen4MoeKv, KPOOL};
use crate::model::arch::qwen4moe_ple::{gather_rows, ple_state_elems, PLE_N_HEADS};
use crate::model::bf16_act;
use crate::model::layers::precision::{GdnPrecision, F32};
use crate::model::mtp_qwen4moe::{
    Df2CapStage, Q4mSessState, Q4mShared, DF2_CAP_LAYERS_MAX, Q4M_BATCH_ROWS_MAX, Q4M_BATCH_SESS_MAX,
};
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{KQuantSoa, LayerType, ModelWeights};

use super::qwen4moe::ple_history_sync;
use super::qwen4moe_attn::{
    fa_glue_eligible, fa_glue_fused_on, KvSlot, Qwen4MoeAttnScratch, IDX_EPS, IDX_N_ROT, KV_STRIDE,
};
use super::qwen4moe_batch_state::{AttnSessView, Bundle, GdnSessView, PleSessView};
use super::qwen4moe_gdn::fused_gdn;
use super::qwen4moe_moe::moe_verify_rows_batch;
use super::qwen4moe_prefill::{
    check_rc, hc_a, ple_chunk_row_ids, upload, PinSlot, Qwen4MoePrefillScratch, HC,
};
use super::qwen4moe_verify::VERIFY_M_MAX;

// ---------------------------------------------------------------------------------------------------------------
// C-S2-ROWS / C-S2-TIER: the DFlash2 serving bounds, the route and the tier list.
// ---------------------------------------------------------------------------------------------------------------

/// DFlash2 sessions per ragged round (N_max, plan sec. 9.1). Checked by [`q4m_df2_check_rows`] only; the shared MTP
/// batch gates keep `Q4M_BATCH_SESS_MAX` (16).
pub const Q4M_DF2_SESS_MAX: usize = 4;
/// DFlash2 rows per ragged round (`Q4M_DF2_SESS_MAX` x `VERIFY_M_MAX` = 4 x 8). Checked by [`q4m_df2_check_rows`] only;
/// the shared MTP batch gates keep `Q4M_BATCH_ROWS_MAX` (80). Equal to the row cap of every R-row kernel entry.
pub const R_SERVE_MAX: usize = Q4M_DF2_SESS_MAX * VERIFY_M_MAX;

/// Which kernels the shared forward body launches: `Mtp`, the m-row entries (the iGPU MTP batch and the iGPU
/// batched DFlash2 verify, no tier line), or `Df2`, the R-row entries of the B70 ragged DFlash2 verify (C-S2-TIER
/// lines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Mtp,
    Df2,
}

/// C-S2-TIER: (op, weight dtype) of every kernel the B70 ragged route launches. The forward in this file prints
/// `KERNEL-TIER op=<op> dtype=<dtype> tier=fast` right after the launch returns rc 0 (route `Df2` only); `capture` /
/// `capture_scatter` are printed by the capture code of the same forward (WP-S2q3b), `rollback` by the driver's
/// rollback (WP-S2q7) and `draft_attn` / `draft_head` by `spec_decode/dflash2.rs` (WP-S2q5). The driver keeps the same
/// list (`DF2B_OPS`, DA-21).
pub const DF2B_TIER_OPS: &[(&str, &str)] = &[
    ("q4m_df2b_hc_mixer", "q8_0"),
    ("q4m_df2b_hc_ffn", "q8_0"),
    ("q4m_df2b_hc_head", "q8_0"),
    ("q4m_df2b_ple", "f16"),
    ("q4m_df2b_gdn_inproj", "q8_0"),
    ("q4m_df2b_gdn_core", "q8_0"),
    ("q4m_df2b_fa_qgate", "q8_0"),
    ("q4m_df2b_fa_kv", "q8_0"),
    ("q4m_df2b_fa_glue", "f32"),
    ("q4m_df2b_idx_attn", "bf16"),
    ("q4m_df2b_fa_o", "q8_0"),
    ("q4m_df2b_moe", "iq4_xs"),
    ("q4m_df2b_moe", "q4_k"),
    ("q4m_df2b_moe", "q5_k"),
    ("q4m_df2b_lm_head", "q8_0"),
    ("q4m_df2b_capture", "bf16"),
    ("q4m_df2b_capture_scatter", "f32"),
    ("q4m_df2b_rollback", "f32"),
    ("q4m_df2b_draft_attn", "bf16"),
    ("q4m_df2b_draft_head", "q8_0"),
];

/// Tier line of an R-row (or `_sess`) entry of the ragged route: `fast`, only on route `Df2`, call it after the launch
/// returned rc 0. The route has no non-fast branch (a refusal is an `Err`), so the tier is a constant.
#[inline]
fn tier_fast(route: Route, op: &str, dtype: &str) {
    if route == Route::Df2 {
        debug_assert!(DF2B_TIER_OPS.iter().any(|&(o, d)| o == op && d == dtype), "tier op {op}/{dtype} not in DF2B_TIER_OPS");
        crate::model::kernels::kernel_tier_once(op, dtype, "fast");
    }
}

/// `rc` of an R-row entry: 0 ok, -4 refused (nothing launched), -5 the persistent grid is not co-resident (nothing
/// launched); the ragged route has no per-row alternative, so each is an error naming the entry.
fn check_df2(what: &str, rc: i32) -> Result<()> {
    match rc {
        0 => Ok(()),
        -4 => bail!("qwen4moe ragged verify {what}: the R-row entry refused its arguments (rc=-4, nothing launched)"),
        -5 => bail!("qwen4moe ragged verify {what}: the persistent grid is not co-resident on this device (rc=-5, nothing launched)"),
        rc => bail!("qwen4moe ragged verify {what} failed rc={rc}"),
    }
}

/// DFlash2 serving bound (C-S2-ROWS, RC-6): `1..=Q4M_DF2_SESS_MAX` sessions and `1..=R_SERVE_MAX` rows, else `Err`
/// naming the constant (never a split). Only the DFlash2 entry calls it; the shared gates keep 16 / 80.
pub fn q4m_df2_check_rows(n_sess: usize, rows: usize) -> Result<()> {
    ensure!(
        (1..=Q4M_DF2_SESS_MAX).contains(&n_sess),
        "qwen4moe ragged verify: {n_sess} sessions not in 1..={Q4M_DF2_SESS_MAX} (Q4M_DF2_SESS_MAX)"
    );
    ensure!(
        (1..=R_SERVE_MAX).contains(&rows),
        "qwen4moe ragged verify: {rows} rows not in 1..={R_SERVE_MAX} (R_SERVE_MAX)"
    );
    Ok(())
}


// ---------------------------------------------------------------------------------------------------------------
// C-LINES: kernel launches of one batched forward.
// ---------------------------------------------------------------------------------------------------------------

/// Kernel launches counted by the batch forward since its start (reset by [`reset_launches`]); incremented next to
/// every kernel call of `qwen4moe_batch.rs` and `qwen4moe_batch_state.rs` ([`count_launch`]).
pub(crate) static Q4M_BATCH_LAUNCHES: AtomicU32 = AtomicU32::new(0);

/// One kernel launch happened (call next to the FFI call).
#[inline]
pub(crate) fn count_launch() {
    Q4M_BATCH_LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

/// Reset at forward start.
#[inline]
pub(crate) fn reset_launches() {
    Q4M_BATCH_LAUNCHES.store(0, Ordering::Relaxed);
}

/// Launches counted so far.
#[inline]
pub(crate) fn launches() -> u32 {
    Q4M_BATCH_LAUNCHES.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------------------------------------------
// C-ROWS: the row descriptor.
// ---------------------------------------------------------------------------------------------------------------

/// Row descriptor of one batched forward: sessions in a fixed order, rows of session s contiguous.
/// Invariants: `1 <= M <= Q4M_BATCH_SESS_MAX`, `1 <= n_s <= VERIFY_M_MAX`, `R <= Q4M_BATCH_ROWS_MAX`.
#[derive(Debug, Clone)]
pub struct Q4mBatchRows {
    /// Sessions in the round.
    pub n_sess: usize,
    /// R = sum of the per-session row counts.
    pub rows: usize,
    /// `[M + 1]` prefix sums, `sess_row0[M] == R`.
    pub sess_row0: Vec<i32>,
    /// `[R]` session of each row.
    pub row_sess: Vec<i32>,
    /// `[R]` absolute position of each row (`pos0_s + t`).
    pub row_pos: Vec<i32>,
}

impl Q4mBatchRows {
    /// `spans[s] = (pos0_s, n_s)`.
    pub fn new(spans: &[(usize, usize)]) -> Result<Self> {
        ensure!(
            (1..=Q4M_BATCH_SESS_MAX).contains(&spans.len()),
            "qwen4moe batch rows: {} sessions not in 1..={Q4M_BATCH_SESS_MAX} (Q4M_BATCH_SESS_MAX)", spans.len()
        );
        let mut sess_row0 = Vec::with_capacity(spans.len() + 1);
        let (mut row_sess, mut row_pos) = (Vec::new(), Vec::new());
        sess_row0.push(0i32);
        for (s, &(pos0, n)) in spans.iter().enumerate() {
            ensure!((1..=VERIFY_M_MAX).contains(&n), "qwen4moe batch rows: session {s} has {n} rows not in 1..={VERIFY_M_MAX}");
            for t in 0..n {
                row_sess.push(s as i32);
                row_pos.push((pos0 + t) as i32);
            }
            sess_row0.push(row_sess.len() as i32);
        }
        let rows = row_sess.len();
        ensure!(rows <= Q4M_BATCH_ROWS_MAX, "qwen4moe batch rows: {rows} rows > Q4M_BATCH_ROWS_MAX {Q4M_BATCH_ROWS_MAX}");
        Ok(Self { n_sess: spans.len(), rows, sess_row0, row_sess, row_pos })
    }

    /// Rows of session `s`.
    pub fn n_of(&self, s: usize) -> usize {
        (self.sess_row0[s + 1] - self.sess_row0[s]) as usize
    }

    /// `[3R]` positions upload: `row_pos` on the 3 axes (the layout of `run_chunk`'s positions upload).
    pub fn positions_3r(&self) -> Vec<i32> {
        [self.row_pos.as_slice(), self.row_pos.as_slice(), self.row_pos.as_slice()].concat()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// C-ROUND: entry and result.
// ---------------------------------------------------------------------------------------------------------------

/// One session of a batched verify: its ids are `[pending, drafts..]` (1..=`VERIFY_M_MAX` = 8).
pub struct Q4mVerifyEntry<'a> {
    pub session: &'a mut Session,
    pub gc: &'a mut GpuSessionCache,
    pub st: &'a mut Q4mSessState,
    pub ids: &'a [u32],
}

/// Result of [`verify_qwen4moe_batch`].
#[derive(Debug, Clone)]
pub struct Q4mVerifyOut {
    /// Greedy next token after each row, per session (session order, row order).
    pub argmax: Vec<Vec<u32>>,
    /// Kernel launches of this forward (`Q4M_BATCH_LAUNCHES` delta, C-LINES).
    pub launches: u32,
    /// R of this forward (`sess_row0[M]`).
    pub rows: u32,
    /// The `[R, vocab]` logits rows of this forward when the caller asked for them (`want_logits`), else `None`
    /// (greedy: nothing extra is written). Row `sess_row0[s] + t` is row `t` of session `s`.
    pub logits_rows: Option<Q4mLogitsRows>,
}

/// The logits rows of a ragged verify: a device buffer of `Q4mShared` (valid until the next verify that asks for
/// logits; read it with `Q4mShared::df2_logits_host`).
#[derive(Debug, Clone, Copy)]
pub struct Q4mLogitsRows {
    /// Device pointer of row 0.
    pub ptr: *const f32,
    pub vocab: usize,
    pub rows: usize,
}

impl Q4mLogitsRows {
    /// Device pointer of row `r` (`sess_row0[s] + t`).
    pub fn row_ptr(&self, r: usize) -> *const f32 {
        debug_assert!(r < self.rows);
        unsafe { self.ptr.add(r * self.vocab) }
    }
}

/// DFlash2 capture of one ragged round (C-S2-CAPTURE v2): the target layers (the drafter's `target_layer_ids`, at most
/// `DF2_CAP_LAYERS_MAX`) and, index-aligned with the entries, each session's `thc_gpu` base (`[rows, layers.len() *
/// hidden]` bf16) with the row its first verify row lands on (`slot.start`, or 0 for a windowed buffer). The caller
/// keeps the buffers alive across the call and passes `None` when it needs no capture.
pub struct Df2Capture<'a> {
    pub layers: &'a [usize],
    pub targets: &'a [(*mut u16, usize)],
}

thread_local! {
    /// `Qwen4MoeKv` of the loaded model, parsed once per weights object (not per call).
    static KV_CACHE: std::cell::Cell<Option<(usize, Qwen4MoeKv)>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn kv_for(weights: &ModelWeights) -> Result<Qwen4MoeKv> {
    let key = weights as *const ModelWeights as usize;
    if let Some((k, kv)) = KV_CACHE.with(|c| c.get()) {
        if k == key {
            return Ok(kv);
        }
    }
    let kv = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;
    KV_CACHE.with(|c| c.set(Some((key, kv))));
    Ok(kv)
}

/// Verify the ids of M sessions in ONE forward: every kernel runs once over all R rows. Returns the argmax per row
/// per session; `session.pos += n_s` per entry; the h rows of the round stay in `sh` rows `sess_row0[s]..`
/// (`Q4mShared::h_rows_host`) until the next verify.
///
/// Gate (C-REFUSE): `entries.len()` in `1..=16`, each `ids.len()` in `1..=8`, sum <= 80, else `Err` (never a split into
/// smaller launches). The caller made every session's paged KV blocks cover `[pos, pos + n_s)`.
///
/// Host preparation per session (the `do_verify` preamble of the solo MTP loop, nothing launched): the previous
/// open lazy verify is resolved, `n_s - 1` (at least 1: the lazy final-state slot) snapshot slots exist, the PLE
/// histories are synced and saved (`pre_gc_ple` / `pre_sess_ple`), `pre_pos`, `last_ids` and `kept = n_s` recorded.
///
/// The iGPU MTP batch entry (route `Mtp`: m-row entries, no tier line, bounds 16 sessions / 80 rows). `want_logits`
/// as in [`verify_qwen4moe_df2`]: `true` when some session of the round samples.
pub fn verify_qwen4moe_batch(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    entries: &mut [Q4mVerifyEntry<'_>],
    sh: &mut Q4mShared,
    want_logits: bool,
) -> Result<Q4mVerifyOut> {
    verify_batch_body(weights, gpu, entries, sh, Route::Mtp, want_logits, None)
}

/// The ragged DFlash2 verify entry (C-S2-ROWS, t439 RT-S2D-3): the serving bound of [`q4m_df2_check_rows`]
/// (`Q4M_DF2_SESS_MAX` 4 sessions, `R_SERVE_MAX` 32 rows, `Err` never a split), then the shared body. Every op is ONE
/// launch over the R rows of all sessions. On a discrete GPU the route is `Df2`: the R-row entries
/// (`laiath_qwen4moe_df2b_*_rrow`, `*_rrow_dgpu` MoE, `hc_mix_rrow_q8`, `ple_mix_rrow_f32`) and the `_sess` entries,
/// with a C-S2-TIER line per entry. On an integrated GPU (`q4m_igpu_batch_kernels`) the route is `Mtp`: the m-row
/// entries the iGPU MTP batch runs, no tier line (the R-row entries are tuned for the discrete GPU). The DFlash2
/// driver calls only this entry.
///
/// `want_logits` (the logits seam, plan sec. 9.4): `true` also writes the `[R, vocab]` f32 logits rows into a buffer
/// of `Q4mShared` that `Q4mVerifyOut.logits_rows` names; greedy passes `false` (the head gets a null logits pointer).
/// `capture` (C-S2-CAPTURE v2): `Some` casts the tapped rows of every session into the staging buffer of `Q4mShared`
/// (one cast launch per target layer over all R rows) and scatters them to each session's `thc_gpu` with one
/// `multi_copy_tab_f32` launch before the round's blocking argmax readback; the tap stage follows `capture_value()`.
pub fn verify_qwen4moe_df2(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    entries: &mut [Q4mVerifyEntry<'_>],
    sh: &mut Q4mShared,
    want_logits: bool,
    capture: Option<&Df2Capture<'_>>,
) -> Result<Q4mVerifyOut> {
    q4m_df2_check_rows(entries.len(), entries.iter().map(|e| e.ids.len()).sum())?;
    let route = if laiath_kernels::gpu::q4m_igpu_batch_kernels() { Route::Mtp } else { Route::Df2 };
    verify_batch_body(weights, gpu, entries, sh, route, want_logits, capture)
}

fn verify_batch_body(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    entries: &mut [Q4mVerifyEntry<'_>],
    sh: &mut Q4mShared,
    route: Route,
    want_logits: bool,
    capture: Option<&Df2Capture<'_>>,
) -> Result<Q4mVerifyOut> {
    ensure!(
        (1..=Q4M_BATCH_SESS_MAX).contains(&entries.len()),
        "qwen4moe batch verify: {} sessions not in 1..={Q4M_BATCH_SESS_MAX}", entries.len()
    );
    let total: usize = entries.iter().map(|e| e.ids.len()).sum();
    ensure!(total <= Q4M_BATCH_ROWS_MAX, "qwen4moe batch verify: {total} rows > Q4M_BATCH_ROWS_MAX {Q4M_BATCH_ROWS_MAX}");
    // The scratch holds `sh.rows_max()` rows (80 for the iGPU engine, `R_SERVE_MAX` for the DFlash2 boot).
    ensure!(total <= sh.rows_max(), "qwen4moe batch verify: {total} rows > the shared scratch's {} rows", sh.rows_max());
    for (i, e) in entries.iter().enumerate() {
        let n = e.ids.len();
        ensure!((1..=VERIFY_M_MAX).contains(&n), "qwen4moe batch verify: session {i} has {n} ids not in 1..={VERIFY_M_MAX}");
        ensure!(
            e.session.pos + n <= e.session.max_context,
            "qwen4moe batch verify: session {i} context overflow: {} + {n} > {}", e.session.pos, e.session.max_context
        );
    }
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe batch verify: model has no qwen4moe globals");
    };
    let kv = kv_for(weights)?;

    // ---- DFlash2 options (checked before any session state is touched) ----
    let mut cap_value = None;
    if let Some(c) = capture {
        ensure!(
            c.targets.len() == entries.len(),
            "qwen4moe ragged capture: {} targets for {} sessions", c.targets.len(), entries.len()
        );
        ensure!(
            (1..=DF2_CAP_LAYERS_MAX).contains(&c.layers.len()),
            "qwen4moe ragged capture: {} target layers not in 1..={DF2_CAP_LAYERS_MAX} (DF2_CAP_LAYERS_MAX)", c.layers.len()
        );
        let Some(stage) = sh.df2_cap.as_ref() else {
            bail!("qwen4moe ragged capture: the shared scratch has no capture staging (built with rows_max != R_SERVE_MAX)");
        };
        ensure!(
            total * c.layers.len() * weights.hidden_size <= stage.stage_len(),
            "qwen4moe ragged capture: {total} rows x {} layers exceed the staging buffer", c.layers.len()
        );
        // Read once per forward, like `run_chunk`: an invalid value is the `Err`.
        cap_value = Some(super::qwen4moe::capture_value()?);
    }
    if want_logits {
        // Sized once for every round the scratch can serve: a later, wider round does not reallocate.
        let need = sh.rows_max() * weights.vocab_size;
        if sh.df2_logits.as_ref().is_none_or(|l| l.len() < need) {
            if sh.df2_logits.is_some() {
                gpu.sync();
            }
            sh.df2_logits = None;
            sh.df2_logits = Some(gpu.alloc::<f32>(need)?);
        }
    }
    reset_launches();

    // ---- host preparation per session (no launch) ----
    let mut per_sess_ple: Vec<Vec<[i32; PLE_N_HEADS]>> = Vec::with_capacity(entries.len());
    let mut spans = Vec::with_capacity(entries.len());
    let mut all_ids: Vec<u32> = Vec::with_capacity(total);
    for e in entries.iter_mut() {
        let n = e.ids.len();
        e.st.row_snaps.resolve_open(e.gc)?;
        e.st.row_snaps.ensure(gpu, e.gc, (n - 1).max(1))?;
        e.st.ensure_conv_twin(gpu, e.gc)?;
        e.gc.flush_gdn_f32_shadow();
        ple_history_sync(&e.gc.ple_history, &mut e.session.ple_history);
        e.st.pre_gc_ple.clone_from(&e.gc.ple_history);
        e.st.pre_sess_ple.clone_from(&e.session.ple_history);
        e.st.pre_pos = e.session.pos;
        e.st.last_ids.clear();
        e.st.last_ids.extend_from_slice(e.ids);
        e.st.kept = n;
        per_sess_ple.push(ple_chunk_row_ids(&mut e.session.ple_history, &mut e.gc.ple_history, e.ids, &g4.ple_params));
        spans.push((e.session.pos, n));
        all_ids.extend_from_slice(e.ids);
    }
    let max_ctx = entries.iter().map(|e| e.session.max_context).max().unwrap_or(0);
    let rows = Q4mBatchRows::new(&spans)?;

    let mut bundle = Bundle::build(entries, weights, sh, &rows)?;
    let Some(mut s) = sh.buf.qwen4moe_pf.take() else {
        bail!("qwen4moe batch verify: the shared batch scratch has no qwen4moe_pf");
    };
    let gcs: Vec<&GpuSessionCache> = entries.iter().map(|e| &*e.gc).collect();
    let rows_cap = sh.rows_max();
    let logits_out: Option<*mut f32> =
        if want_logits { sh.df2_logits.as_ref().map(|l| l.as_mut_ptr()) } else { None };
    let cap = match (capture, cap_value, sh.df2_cap.as_mut()) {
        (Some(c), Some(value), Some(stage)) => {
            let items = (0..entries.len())
                .map(|si| {
                    let (a, b) = (rows.sess_row0[si] as usize, rows.sess_row0[si + 1] as usize);
                    (a, b - a, c.targets[si].0, c.targets[si].1)
                })
                .collect();
            Some((CapCtx { value, layers: c.layers, stage: stage.stage_ptr(), items }, stage))
        }
        _ => None,
    };
    let out = run_batch(
        weights, g4, &kv, gpu, max_ctx, &rows, &all_ids, &per_sess_ple, &gcs, &mut bundle, &mut sh.buf, &mut s, route,
        rows_cap, logits_out, cap,
    );
    drop(gcs);
    sh.buf.qwen4moe_pf = Some(s);
    // Committed layers' conv twins become the live state, on Ok and on Err alike (their lazy verifies are recorded).
    let swapped = bundle.apply_conv_swaps(entries);
    if out.is_err() {
        // Launches of the failed forward may still be queued: drain them before `bundle` returns its pinned tables
        // to the pool for the next round to overwrite.
        gpu.sync();
    }
    let flat = out?;
    swapped?;

    let mut argmax = Vec::with_capacity(entries.len());
    for (si, e) in entries.iter_mut().enumerate() {
        let (a, b) = (rows.sess_row0[si] as usize, rows.sess_row0[si + 1] as usize);
        argmax.push(flat[a..b].iter().map(|&t| t as u32).collect::<Vec<u32>>());
        e.session.pos += b - a;
    }
    let logits_rows = logits_out.map(|p| Q4mLogitsRows { ptr: p as *const f32, vocab: weights.vocab_size, rows: rows.rows });
    Ok(Q4mVerifyOut { argmax, launches: launches(), rows: rows.rows as u32, logits_rows })
}

/// The staged capture of one ragged forward: the cast stage (value, layers, staging base) and the scatter items
/// `(row0, n, dst_base, dst_row0)` per session.
struct CapCtx<'a> {
    value: super::qwen4moe::CaptureValue,
    layers: &'a [usize],
    stage: *mut u16,
    items: Vec<(usize, usize, *mut u16, usize)>,
}

// ---------------------------------------------------------------------------------------------------------------
// The forward body.
// ---------------------------------------------------------------------------------------------------------------

/// K5 mix of `m` rows (INIT / COMBINE / NORM_ONLY) in ONE `laiath_qwen4moe_hc_mix_mrow_q8` launch (Q8_0 hc weights;
/// KB3 takes 1..=80 rows). A BF16 hc weight, a shape the kernel refuses or a grid that is not co-resident (-5) is an
/// error: the per-row mixes of `hc_mix_rows` are the serial alternative this path does not have.
/// Route `Df2` runs `laiath_qwen4moe_hc_mix_rrow_q8` (KR-K1c, R in 1..=32, one submission, -5 = grid not co-resident)
/// and prints `q4m_df2b_hc_<what>` (`what` = mixer / ffn / head).
#[allow(clippy::too_many_arguments)]
unsafe fn hc_mix_batch(
    s: &Qwen4MoePrefillScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: Option<&HcWeight>, w_down: &HcWeight, w_up: &HcWeight, out: *mut f32, eps: f32, m: usize, il: usize,
    what: &str, route: Route,
) -> Result<()> {
    let (Some(dn), Some(up)) = (w_down.q8(), w_up.q8()) else {
        bail!("qwen4moe batch layer {il} {what} hc_mix: the batched mix needs Q8_0 hc weights (LAIATH_QWEN4MOE_HC_Q8)");
    };
    let inj = match w_inject {
        None => (std::ptr::null(), std::ptr::null()),
        Some(w) => match w.q8() {
            Some(pair) => pair,
            None => bail!("qwen4moe batch layer {il} {what} hc_mix: inject is BF16 but down/up are Q8_0"),
        },
    };
    ensure!(s.lo.len() >= m * s.low_rank, "qwen4moe batch layer {il} {what} hc_mix: lo scratch {} < {m} rows", s.lo.len());
    let inj_out = if w_inject.is_none() { std::ptr::null_mut() } else { s.inj[1 - p].as_mut_ptr() };
    count_launch();
    if route == Route::Df2 {
        ensure!(m <= kd1::HC_MIX_RROW_ROWS_MAX, "qwen4moe ragged layer {il} {what} hc_mix: {m} rows > HC_MIX_RROW_ROWS_MAX");
        let rc = unsafe {
            kd1::laiath_qwen4moe_hc_mix_rrow_q8(
                mode, m as i32, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj.0, inj.1, dn.0, dn.1,
                up.0, up.1, s.lo.as_mut_ptr(), out, inj_out, HC as i32, s.hidden as i32, s.low_rank as i32, eps,
            )
        };
        check_df2(&format!("layer {il} {what} hc_mix rrow (R={m})"), rc)?;
        let op = match what {
            "mixer" => "q4m_df2b_hc_mixer",
            "ffn" => "q4m_df2b_hc_ffn",
            _ => "q4m_df2b_hc_head",
        };
        tier_fast(route, op, "q8_0");
        return Ok(());
    }
    let rc = unsafe {
        kd1::laiath_qwen4moe_hc_mix_mrow_q8(
            mode, m as i32, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj.0, inj.1, dn.0, dn.1, up.0,
            up.1, s.lo.as_mut_ptr(), out, inj_out, HC as i32, s.hidden as i32, s.low_rank as i32, eps,
        )
    };
    if rc != 0 {
        bail!("qwen4moe batch layer {il} {what} hc_mix m-row (m={m}) failed rc={rc} (no serial fallback)");
    }
    Ok(())
}

/// PLE at the PLE layer over all R rows of all sessions (C-PLE, one launch per stage): the ids of every session's rows
/// were issued as ONE union before layer 0, the gather result is uploaded once, the key / value projections run over
/// R rows, and `laiath_ple_mix_rows_snap_sess_f32` mixes every row against its own session's conv state (per-row
/// conv in / out pointers from the bundle).
#[allow(clippy::too_many_arguments)]
fn ple_block_batch(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    q4: &Qwen4MoeLayerWeights,
    ple_ids: &[[i32; PLE_N_HEADS]],
    view: &PleSessView,
    s: &mut Qwen4MoePrefillScratch,
    eps: f32,
    route: Route,
    rows_cap: usize,
) -> Result<()> {
    let pp = &g4.ple_params;
    let m = ple_ids.len();
    let (Some(ple_key), Some(ple_value), Some(conv1d), Some(nk), Some(nq), Some(nc)) = (
        q4.ple_key.as_ref(), q4.ple_value.as_ref(), q4.ple_conv1d.as_ref(),
        q4.ple_norm_key.as_ref(), q4.ple_norm_query.as_ref(), q4.ple_norm_conv.as_ref(),
    ) else {
        bail!("qwen4moe PLE layer {}: missing ple tensors", pp.layer);
    };
    let _ = ple_state_elems(pp);
    let (hidden, emb_len) = (s.hidden, s.emb_len);
    ensure!(m <= s.m_cap, "qwen4moe batch PLE: {m} rows > scratch {}", s.m_cap);

    // Gather: the rows of the one union issue, in session-then-row order (what `collect_prefill` returns).
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async() || p.is_ssd()) {
        let rows = pf.collect_prefill(ple_ids).map_err(|e| anyhow::anyhow!("qwen4moe batch PLE prefetch: {e}"))?;
        s.emb_host[..m * emb_len].copy_from_slice(&rows);
    } else {
        if g4.ple_source == crate::model::arch::qwen4moe_ple::PleSourceKind::Ssd {
            bail!("qwen4moe batch PLE: ple_source=ssd but no SSD prefetcher is attached");
        }
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4moe batch PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        for (i, row_ids) in ple_ids.iter().enumerate() {
            gather_rows(table, g4.ple.row_bytes, pp.head_dim, row_ids, &mut s.emb_host[i * emb_len..(i + 1) * emb_len])
                .map_err(|e| anyhow::anyhow!("qwen4moe batch PLE gather: {e}"))?;
        }
    }
    let sizes = s.pin_sizes_rows(rows_cap);
    upload(&mut s.pin, sizes, PinSlot::Ple, &s.emb, &s.emb_host[..m * emb_len], true)?;

    // Key / value projections over R rows, ONE m-row BF16 matvec each (KB7: 1..=80 rows per launch, row r bit-equal
    // to the solo verify's <= 5-row call on that row).
    let wide = HC * hidden;
    ensure!(
        m <= laiath_kernels::bf16w::BF16W_MATVEC_ROWS_MAX,
        "qwen4moe batch PLE: {m} rows > BF16W_MATVEC_ROWS_MAX {}", laiath_kernels::bf16w::BF16W_MATVEC_ROWS_MAX
    );
    count_launch();
    check_rc("ple key matvec rows", unsafe {
        laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m(
            ple_key.as_ptr() as *const u16, s.emb.as_ptr(), s.key.as_mut_ptr(), m as i32, wide as i32, emb_len as i32,
        )
    })?;
    count_launch();
    check_rc("ple value matvec rows", unsafe {
        laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m(
            ple_value.as_ptr() as *const u16, s.emb.as_ptr(), s.val.as_mut_ptr(), m as i32, hidden as i32,
            emb_len as i32,
        )
    })?;

    // One mix over R rows, each row on its own session's conv state (in / out pointer per row).
    count_launch();
    if route == Route::Df2 {
        // R-row entry: R <= 32, at most 8 rows per conv chain, grid residency checked (-5); the two tables are only
        // host-read (the pinned bundle tables are plain host memory to it).
        let rc = unsafe {
            k7::laiath_ple_mix_rrow_f32(
                s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
                conv1d.as_ptr() as *const u16, view.conv_in, view.conv_out, s.ple_gate.as_mut_ptr(),
                m as i32, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps,
            )
        };
        check_df2(&format!("PLE mix rrow (R={m})"), rc)?;
        tier_fast(route, "q4m_df2b_ple", "f16");
        return Ok(());
    }
    let rc = unsafe {
        k7::laiath_ple_mix_rows_snap_sess_f32(
            s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
            conv1d.as_ptr() as *const u16, view.conv_in, view.conv_out, s.ple_gate.as_mut_ptr(),
            m as i32, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps,
        )
    };
    check_rc("ple_mix rows snap sess", rc)
}

/// One FA layer over all R rows of all sessions: the layer of `fa_indexer_verify_do` with the session-state kernels
/// replaced by their `_sess` entries (each row normed / roped at its own position, K/V and index rows written and
/// read through its own session's block table). Returns `Err` for any part the decode arm would not take (no
/// per-session fallback).
#[allow(clippy::too_many_arguments)]
fn fa_layer_batch(
    weights: &ModelWeights,
    il: usize,
    m: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    view: &AttnSessView,
    slot: KvSlot<'_>,
    rows: &Q4mBatchRows,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    route: Route,
    rows_cap: usize,
) -> Result<()> {
    use crate::model::utils::has_kquant_bf16io;
    use laiath_kernels::dequant as dq;
    use laiath_kernels::qwen4moe_batch_attn as ba;
    let layer = &weights.layers[il];
    let (Some(fa), Some(q4)) = (layer.fa.as_ref(), layer.qwen4moe.as_ref()) else {
        bail!("qwen4moe batch layer {il}: FA layer without fa / qwen4moe weights");
    };
    ensure!(
        fa_glue_fused_on() && fa_glue_eligible(fa, weights, buf),
        "qwen4moe batch layer {il}: the FA layer is not the fused-glue decode arm the batched entries reproduce"
    );
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let hidden = weights.hidden_size;
    let (qg_dim, kv_dim, o_dim) = (n_heads * head_dim * 2, n_kv * head_dim, n_heads * head_dim);
    let (Some(KQuantSoa::Q8_0 { scales: q_sc, values: q_va }), Some((k_sc, k_va)), Some((v_sc, v_va))) =
        (fa.attn_q_kq_soa.as_ref(), fa.attn_k_soa.as_ref(), fa.attn_v_soa.as_ref())
    else {
        bail!("qwen4moe batch layer {il}: Q8_0 SOA q / k / v projections missing");
    };
    let Some(KQuantSoa::Q8_0 { scales: o_sc, values: o_va }) = fa.attn_output_kq_soa.as_ref() else {
        bail!("qwen4moe batch layer {il}: Q8_0 SOA o_proj missing");
    };
    ensure!(
        has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa)
            && buf.attn_out_bf16.as_ref().is_some_and(|b| b.len() >= m * hidden)
            && buf.gate_bf16.as_ref().is_some_and(|b| b.len() >= m * o_dim)
            && buf.scratch_bf16.as_ref().is_some_and(|b| b.len() >= m * hidden)
            && buf.fa_q_gate.len() >= m * qg_dim && buf.fa_k.len() >= m * kv_dim && buf.fa_v.len() >= m * kv_dim
            && buf.fa_gate.len() >= m * o_dim && buf.fa_out.len() >= m * o_dim && buf.attn_out.len() >= m * hidden
            && (m * o_dim) % 64 == 0,
        "qwen4moe batch layer {il}: batch scratch does not cover {m} FA rows"
    );
    let page = slot.page;
    ensure!(
        page % KPOOL == 0
            && kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim, kv.top_k / KPOOL)
                .is_none(),
        "qwen4moe batch layer {il}: indexer shape (max_ctx {max_ctx}, page {page}) unsupported"
    );
    let KvSlot { k_mut, v_mut, k_ro, v_ro, idx_mut, pool_rows, .. } = slot;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        bail!("qwen4moe batch layer {il}: missing indexer weights on an FA layer");
    };

    // (1) the decode's bf16 input rounding over R rows (K-M20 dual: both copies in one launch).
    let x16 = buf.scratch_bf16.as_ref().expect("checked").as_ptr();
    count_launch();
    check_rc("batch FA input bf16 round (dual)", unsafe {
        elementwise::laiath_esimd_f32_bf16_round_dual(buf.scratch.as_mut_ptr(), x16 as *mut u16, (m * hidden) as i32)
    })?;
    // (2) Q+gate and K/V projections, decode-order m-row (any m >= 1).
    {
        use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
        FA_Q_BF16.with(|c| c.set(false));
        FA_OUT_BF16.with(|c| c.set(false));
    }
    if route == Route::Df2 {
        // ONE R-row launch for Q+gate, K and V (x = the dual-rounded f32 `scratch`, the widened bf16 rows of `x16`).
        use laiath_kernels::qwen4moe_df2b_rrow as rr;
        ensure!(m <= rr::DF2B_RROW_R_MAX, "qwen4moe ragged layer {il}: {m} FA rows > DF2B_RROW_R_MAX");
        count_launch();
        let rc = unsafe {
            rr::laiath_qwen4moe_df2b_fa_qkv_rrow(
                buf.scratch.as_ptr(), q_sc.as_ptr() as *const u16, q_va.as_ptr() as *const i8, buf.fa_q_gate.as_mut_ptr(),
                qg_dim as i32, k_sc.as_ptr() as *const u16, k_va.as_ptr() as *const i8, buf.fa_k.as_mut_ptr(),
                v_sc.as_ptr() as *const u16, v_va.as_ptr() as *const i8, buf.fa_v.as_mut_ptr(), kv_dim as i32,
                m as i32, 0,
            )
        };
        check_df2(&format!("layer {il} FA Q+gate/K/V rrow (R={m})"), rc)?;
        tier_fast(route, "q4m_df2b_fa_qgate", "q8_0");
        tier_fast(route, "q4m_df2b_fa_kv", "q8_0");
    } else {
        count_launch();
        check_rc("batch FA Q+gate projection", unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
                q_sc.as_ptr() as *const u8, q_va.as_ptr() as *const u8, x16, buf.fa_q_gate.as_mut_ptr(), qg_dim as i32,
                hidden as i32, m as i32,
            )
        })?;
        count_launch();
        check_rc("batch FA K/V projection", unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                k_sc.as_ptr(), k_va.as_ptr(), v_sc.as_ptr(), v_va.as_ptr(), x16, buf.fa_k.as_mut_ptr(),
                buf.fa_v.as_mut_ptr(), kv_dim as i32, hidden as i32, m as i32,
            )
        })?;
    }
    // (3) split + norm / RoPE at each row's own position + K/V writes through each row's session block table.
    let rope_fa = weights.config.rope.fa;
    count_launch();
    check_rc("batch FA glue sess", unsafe {
        ba::laiath_qwen4moe_fa_verify_glue_sess(
            m as i32, buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(), buf.fa_k.as_mut_ptr(),
            buf.fa_v.as_ptr(), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(),
            buf.mrope_section.as_ptr(), k_mut, v_mut, view.block_tables, view.n_blocks, view.row_sess, 0, page as i32,
            n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32, rope_fa.theta_base, 1e-6,
        )
    })?;
    tier_fast(route, "q4m_df2b_fa_glue", "f32");
    // (4)-(6) indexer + sparse FA over R rows, each against its own session's pool rows up to its own position.
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
    let (nf, nu) = ba::idx_attn_mrow2_sess_scratch(base.max_ctx, rows_cap);
    if base.mrow.as_ref().is_none_or(|(f, c)| f.len() < nf || c.len() < nu) {
        if base.mrow.is_some() {
            gpu.sync();
        }
        base.mrow = None;
        let ctr = gpu.alloc::<u32>(nu)?;
        ctr.copy_from_host(&vec![0u32; nu])?;
        base.mrow = Some((gpu.alloc::<f32>(nf)?, ctr));
    }
    let ld_s = ba::idx_attn_mrow2_sess_ld_s(base.max_ctx) as i32;
    let (scr, ctr) = base.mrow.as_ref().expect("mrow scratch");
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    count_launch();
    let rc = unsafe {
        use laiath_kernels::qwen4moe_idx_attn_mrow2::{IDX_MROW2_RPT, IDX_MROW2_SPLIT};
        ba::laiath_qwen4moe_idx_attn_mrow2_sess(
            m as i32, buf.scratch.as_ptr(), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
            iq_norm.as_ptr(), ik_norm.as_ptr(), idx_mut, view.block_tables, view.n_blocks, view.row_sess,
            view.row_pos, view.sess_row0, view.n_sess, 0, page as i32, buf.fa_q.as_ptr(), k_ro, v_ro, KV_STRIDE,
            pool_rows, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32, IDX_N_ROT, freq_base, IDX_EPS, scale,
            buf.fa_out.as_mut_ptr(), scr.as_mut_ptr(), ld_s, ctr.as_mut_ptr(), IDX_MROW2_RPT, IDX_MROW2_SPLIT,
        )
    };
    check_rc("batch FA idx_attn_mrow2 sess", rc)?;
    tier_fast(route, "q4m_df2b_idx_attn", "bf16");
    // (6) the per-row query log (host only).
    for &p in &rows.row_pos {
        qwen4moe_kv::note_query(p as usize + 1, kv.top_k);
    }
    // (7) gate (sigmoid-mul -> gate_bf16), Tier A o_proj with the f32 propagate, in two launches.
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let g16 = buf.gate_bf16.as_ref().expect("checked").as_mut_ptr();
    count_launch();
    check_rc("batch FA gate sigmoid-mul bf16out", unsafe {
        elementwise::laiath_esimd_sigmoid_mul_bf16out(buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), g16, (m * o_dim) as i32)
    })?;
    let o16 = buf.attn_out_bf16.as_ref().expect("checked").as_mut_ptr();
    count_launch();
    if route == Route::Df2 {
        let rc = unsafe {
            laiath_kernels::qwen4moe_df2b_rrow::laiath_qwen4moe_df2b_fa_o_rrow(
                g16 as *const u16, o_sc.as_ptr() as *const u16, o_va.as_ptr() as *const i8, o16, buf.attn_out.as_mut_ptr(),
                hidden as i32, m as i32, 0,
            )
        };
        check_df2(&format!("layer {il} FA o_proj rrow (R={m})"), rc)?;
        tier_fast(route, "q4m_df2b_fa_o", "q8_0");
        return Ok(());
    }
    check_rc("batch FA o_proj (dual)", unsafe {
        dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
            o_sc.as_ptr() as *const u8, o_va.as_ptr() as *const u8, g16 as *const u16, o16, buf.attn_out.as_mut_ptr(),
            hidden as i32, o_dim as i32, m as i32,
        )
    })
}

/// One GDN layer over all R rows of all sessions: ONE m-row in-projection, then ONE session-state lazy core (each
/// session replays its pending log rows on its own base state, walks its own rows, stores its own final state and
/// log rows). `commit_lazy` applies the per-session lazy bookkeeping on success (the conv twin swaps follow the forward).
fn gdn_layer_batch(
    weights: &ModelWeights,
    il: usize,
    m: usize,
    view: &GdnSessView,
    buf: &mut ScratchBuffers,
    route: Route,
) -> Result<()> {
    use laiath_kernels::qwen4moe_batch_gdn as bg;
    let layer = &weights.layers[il];
    let gdn = layer.gdn.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4moe batch layer {il}: GDN layer without GdnWeights"))?;
    let Some(fz) = fused_gdn(gdn, weights, buf, il)? else {
        bail!("qwen4moe batch layer {il}: the GDN layer is not fused-eligible (Q8_0 SOA at the fused shape)");
    };
    let (n_qkv, n_ab, n_gate, k) = kd1::GDN_INPROJ_DECODE_SHAPE;
    let (n_o, n_part) = kd1::GDN_CORE_DECODE_SCRATCH;
    ensure!(
        buf.qkv.len() >= m * n_qkv && buf.alpha.len() >= m * n_ab && buf.beta.len() >= m * n_ab
            && buf.gate.len() >= m * n_gate && buf.gdn_out.len() >= m * n_o && buf.norm_buf.len() >= m * n_part
            && buf.attn_out.len() >= m * weights.hidden_size && buf.scratch.len() >= m * k,
        "qwen4moe batch layer {il}: batch scratch does not cover {m} GDN rows"
    );
    count_launch();
    if route == Route::Df2 {
        // R-row in-projection (KR-K1b): row t equals the solo `gdn_inproj_rows` on row t; R in 1..=32.
        ensure!(
            m <= laiath_kernels::qwen4moe_df2b_rrow::DF2B_RROW_R_MAX,
            "qwen4moe ragged layer {il}: {m} GDN rows > DF2B_RROW_R_MAX"
        );
        let rc = unsafe {
            laiath_kernels::qwen4moe_df2b_rrow::laiath_qwen4moe_df2b_gdn_inproj_rrow(
                buf.scratch.as_ptr(), fz.qkv.0, fz.qkv.1, fz.alpha.0, fz.alpha.1, fz.beta.0, fz.beta.1, fz.gate.0,
                fz.gate.1, buf.qkv.as_mut_ptr(), buf.alpha.as_mut_ptr(), buf.beta.as_mut_ptr(),
                buf.gate.as_mut_ptr(), m as i32, 0,
            )
        };
        check_df2(&format!("layer {il} GDN in-proj rrow (R={m})"), rc)?;
        tier_fast(route, "q4m_df2b_gdn_inproj", "q8_0");
    } else {
        let rc = unsafe {
            kd1::laiath_qwen4moe_gdn_inproj_rows(
                buf.scratch.as_ptr(), fz.qkv.0, fz.qkv.1, fz.alpha.0, fz.alpha.1, fz.beta.0, fz.beta.1, fz.gate.0,
                fz.gate.1, buf.qkv.as_mut_ptr(), buf.alpha.as_mut_ptr(), buf.beta.as_mut_ptr(),
                buf.gate.as_mut_ptr(), m as i32, n_qkv as i32, n_ab as i32, n_gate as i32, k as i32,
            )
        };
        check_rc("batch GDN in-proj rows", rc)?;
    }
    let (n_qk, n_v, sk, hid) = kd1::GDN_CORE_DECODE_SHAPE;
    count_launch();
    let rc = unsafe {
        bg::laiath_qwen4moe_gdn_core1_rows_lazy_sess(
            F32::qkv_ptr(buf), F32::alpha_ptr(buf), F32::beta_ptr(buf), F32::gate_ptr(buf), view.conv_in,
            view.conv_out, view.state_base, view.state_final, view.log_rd, view.log_wr, view.n_rep, view.log_off,
            view.write_base, view.sess_row0, view.n_sess, gdn.ssm_conv1d.as_ptr(), gdn.ssm_a.as_ptr(),
            gdn.ssm_dt_bias.as_ptr(), gdn.ssm_norm.as_ptr(), fz.out.0, fz.out.1, buf.attn_out.as_mut_ptr(),
            F32::gdn_out_mut_ptr(buf), F32::norm_buf_mut_ptr(buf), m as i32, n_qk as i32, n_v as i32, sk as i32,
            hid as i32,
        )
    };
    check_rc("batch GDN core1 lazy sess", rc)?;
    tier_fast(route, "q4m_df2b_gdn_core", "q8_0");
    Ok(())
}

/// MoE of layer `il` over the `m` rows (1..=`MOE_RROW_R_MAX` = 32) of the ragged DFlash2 verify in ONE entry call of
/// the layer's dtype (`laiath_qwen4moe_moe_{q4k,iq4xs,q5k}_rrow_dgpu`: a fixed submission count at every `m`, each
/// distinct routed expert of the union of all rows read once; row t bit-equal to the AR m = 1 entry). Arguments as the
/// solo `moe_*_decode_rows_fused` of `qwen4moe_moe.rs`; a dtype, shape or SOA view the entries do not take is an `Err`
/// (no per-row alternative). `xr` is `[m, hidden]` f32 scratch for the Q4_K / Q5_K bf16(x) copy (the solo rows entry
/// takes `s.sh_down`, private to `qwen4moe_moe.rs`; the ragged body passes the idle mixer-norm `buf.scratch`, which is
/// rewritten by the next layer's mix before any read). The `mtp_moe_q5k` entry is not called (the verify runs no MTP block).
fn moe_rrow_df2(
    weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut super::qwen4moe_moe::Qwen4MoeMoeScratch, xr: *mut f32,
) -> Result<()> {
    use super::qwen4moe_moe::{DTYPE_IQ4_XS, DTYPE_Q4_K, DTYPE_Q5_K};
    use laiath_kernels::qwen4moe_moe_rrow as mr;
    const DTYPE_Q6_K: u32 = 14;
    const DTYPE_Q8_0: u32 = 8;
    let Some(layer) = weights.layers.get(il) else {
        bail!("qwen4moe ragged moe layer={il}: no such layer");
    };
    let moe = &layer.moe;
    if weights.config.expert_gating_sigmoid {
        bail!("qwen4moe ragged moe layer={il}: sigmoid expert gating set, a softmax router is expected");
    }
    ensure!(
        (1..=mr::MOE_RROW_R_MAX).contains(&m),
        "qwen4moe ragged moe layer={il}: m={m} outside 1..={} (MOE_RROW_R_MAX)", mr::MOE_RROW_R_MAX
    );
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe ragged moe layer={il}: MoE scratch dims do not match the model");
    }
    // The kernels decode the legacy (verbatim) Q5_K SOA qh plane only (LAIATH_Q5K_SHUFFLE selects the shuffled layout).
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe ragged moe layer={il} dtype={dtype}: LAIATH_Q5K_SHUFFLE set, the R-row entries read the legacy Q5_K qh layout only");
    }
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe ragged moe layer={il} dtype={dtype}: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe ragged moe layer={il} dtype={dtype}: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    let (gsc, gva, usc, uva, dsc, dva) = (
        gs.as_ptr() as *const u16, gv.as_ptr() as *const i8, us.as_ptr() as *const u16, uv.as_ptr() as *const i8,
        ds.as_ptr() as *const u16, dv.as_ptr() as *const i8,
    );
    let gate_shexp = moe.gate_inp_shexp.as_ptr() as *const f32;
    let (logits, idx, wgt, act, sha, ssc) = (
        s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.act.as_mut_ptr(),
        s.sh_act.as_mut_ptr(), s.sh_scalar.as_mut_ptr(),
    );
    let (hi, fi, ni, ki, mi) = (hidden as i32, ffn as i32, n_experts as i32, k as i32, m as i32);
    let (op, dt, rc) = match dtype {
        DTYPE_Q4_K => {
            if (hidden, ffn, n_experts, k) != kd1::MOE_Q4K_DECODE_SHAPE
                || moe.up_exp_dtype != DTYPE_Q4_K || moe.down_exp_dtype != DTYPE_Q5_K
            {
                bail!("qwen4moe ragged moe layer={il} dtype={dtype} op=moe_q4k_rrow: shape / up / down dtype unsupported");
            }
            let (Some(gq), Some(uq), Some(dq), Some(router)) = (
                moe.gate_exps_q4k_soa.as_ref(), moe.up_exps_q4k_soa.as_ref(), moe.down_exps_q5k_soa.as_ref(),
                moe.gate_inp_bf16.as_ref(),
            ) else {
                bail!("qwen4moe ragged moe layer={il} dtype={dtype} op=moe_q4k_rrow: missing Q4_K / Q5_K SOA view or bf16 router");
            };
            let rc = unsafe {
                mr::laiath_qwen4moe_moe_q4k_rrow_dgpu(
                    x, router.as_ptr(),
                    gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qs.as_ptr(),
                    uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qs.as_ptr(),
                    dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(),
                    dq.qs.as_ptr(), gsc, gva, usc, uva, dsc, dva, gate_shexp, out, logits, idx, wgt, act, sha, ssc, xr,
                    hi, fi, ni, ki, mi,
                )
            };
            ("moe_q4k_rrow", "q4_k", rc)
        }
        DTYPE_IQ4_XS => {
            if (hidden, ffn, n_experts, k) != kd1::MOE_IQ4XS_DECODE_SHAPE
                || moe.up_exp_dtype != DTYPE_IQ4_XS || moe.down_exp_dtype != DTYPE_Q5_K
            {
                bail!("qwen4moe ragged moe layer={il} dtype={dtype} op=moe_iq4xs_rrow: shape / up / down dtype unsupported");
            }
            let Some(dq) = moe.down_exps_q5k_soa.as_ref() else {
                bail!("qwen4moe ragged moe layer={il} dtype={dtype} op=moe_iq4xs_rrow: no Q5_K SOA down view");
            };
            let rc = unsafe {
                mr::laiath_qwen4moe_moe_iq4xs_rrow_dgpu(
                    x, moe.gate_inp.as_ptr() as *const f32, moe.gate_exps.as_ptr(), moe.up_exps.as_ptr(),
                    dq.d.as_ptr() as *const u16, dq.dmin.as_ptr() as *const u16, dq.scales.as_ptr(), dq.qh.as_ptr(),
                    dq.qs.as_ptr(), gsc, gva, usc, uva, dsc, dva, gate_shexp, out, logits, idx, wgt, act, sha, ssc,
                    hi, fi, ni, ki, mi,
                )
            };
            ("moe_iq4xs_rrow", "iq4_xs", rc)
        }
        DTYPE_Q5_K => {
            if (hidden, ffn, n_experts, k) != kd1::MOE_Q5K_DECODE_SHAPE
                || moe.up_exp_dtype != DTYPE_Q5_K || moe.down_exp_dtype != DTYPE_Q6_K
            {
                bail!("qwen4moe ragged moe layer={il} dtype={dtype} op=moe_q5k_rrow: shape / up / down dtype unsupported");
            }
            let (Some(gq), Some(uq), Some(dq), Some(router)) = (
                moe.gate_exps_q5k_soa.as_ref(), moe.up_exps_q5k_soa.as_ref(), moe.down_exps_q6k_soa.as_ref(),
                moe.gate_inp_bf16.as_ref(),
            ) else {
                bail!("qwen4moe ragged moe layer={il} dtype={dtype} op=moe_q5k_rrow: missing Q5_K / Q6_K SOA view or bf16 router");
            };
            let rc = unsafe {
                mr::laiath_qwen4moe_moe_q5k_rrow_dgpu(
                    x, router.as_ptr(),
                    gq.d.as_ptr() as *const u16, gq.dmin.as_ptr() as *const u16, gq.scales.as_ptr(), gq.qh.as_ptr(),
                    gq.qs.as_ptr(),
                    uq.d.as_ptr() as *const u16, uq.dmin.as_ptr() as *const u16, uq.scales.as_ptr(), uq.qh.as_ptr(),
                    uq.qs.as_ptr(),
                    dq.ql.as_ptr(), dq.qh.as_ptr(), dq.scales.as_ptr() as *const i8, dq.d.as_ptr() as *const u16,
                    gsc, gva, usc, uva, dsc, dva, gate_shexp, out, logits, idx, wgt, act, sha, ssc, xr,
                    s.sh_gate.as_mut_ptr(), s.q5k_ctr.as_mut_ptr(), hi, fi, ni, ki, mi,
                )
            };
            ("moe_q5k_rrow", "q5_k", rc)
        }
        d => bail!("qwen4moe ragged moe layer={il} dtype={d} op=route: gate/up dtype has no R-row route"),
    };
    check_df2(&format!("layer {il} {op} (R={m})"), rc)?;
    tier_fast(Route::Df2, "q4m_df2b_moe", dt);
    Ok(())
}

/// The Q8_0 SOA of the output weight for the one-pass head (`verify_head_rows_weight` without the row cap, which is
/// the kernel's: KB1 takes 1..=80). `None` -> the batch refuses (the per-row head is the serial alternative).
fn head_weight(weights: &ModelWeights, vocab: usize, hidden: usize) -> Option<(*const u16, *const i8)> {
    if weights.output_dtype != 8 || hidden % 256 != 0 {
        return None;
    }
    match &weights.output_kq_soa {
        Some(KQuantSoa::Q8_0 { scales, values }) if scales.len() >= vocab * hidden / 32 * 2 => {
            Some((scales.as_ptr() as *const u16, values.as_ptr() as *const i8))
        }
        _ => None,
    }
}

/// The batched forward (embedding, PLE ids, positions, layer loop, head). Returns the flat `[R]` argmax.
#[allow(clippy::too_many_arguments)]
fn run_batch(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    kv: &Qwen4MoeKv,
    gpu: &GpuDevice,
    max_ctx: usize,
    rows: &Q4mBatchRows,
    all_ids: &[u32],
    per_sess_ple: &[Vec<[i32; PLE_N_HEADS]>],
    gcs: &[&GpuSessionCache],
    bundle: &mut Bundle,
    buf: &mut ScratchBuffers,
    s: &mut Qwen4MoePrefillScratch,
    route: Route,
    rows_cap: usize,
    logits_out: Option<*mut f32>,
    mut cap: Option<(CapCtx<'_>, &mut Df2CapStage)>,
) -> Result<Vec<i32>> {
    let m = rows.rows;
    let hidden = weights.hidden_size;
    let vocab = weights.vocab_size;
    let eps = weights.config.rms_eps;
    let logits_ptr = logits_out.unwrap_or(std::ptr::null_mut());
    // One tap site (C-S2-CAPTURE v2): the cast of all R rows into the staging buffer when `il - 1` is a target layer.
    let tap = |res_stage: bool, il: usize, res: *const f32, hcin: *const f32| -> Result<()> {
        if let Some((c, _)) = cap.as_ref() {
            if super::qwen4moe::capture_tap_q4m_staged(c.value, res_stage, il, c.layers, c.stage, m, hidden, res, hcin)? {
                count_launch();
                tier_fast(route, "q4m_df2b_capture", "bf16");
            }
        }
        Ok(())
    };
    let ple_layer = g4.ple_params.layer;
    ensure!(s.m_cap >= m && buf.positions.len() >= 3 * m, "qwen4moe batch verify: scratch rows below {m}");
    ensure!(buf.argmax_out.len() >= m, "qwen4moe batch verify: argmax_out {} < {m} rows", buf.argmax_out.len());

    // Pinned staging for up to `rows_cap` rows (a smaller buffer from the 5-row layout is replaced).
    {
        let need: usize = s.pin_sizes_rows(rows_cap).iter().sum();
        if s.pin.as_ref().map_or(true, |p| p.size() < need) {
            if s.pin.is_some() {
                gpu.sync();
            }
            s.pin = Some(laiath_kernels::gpu::HostBuffer::new(need)?);
        }
    }
    let sizes = s.pin_sizes_rows(rows_cap);

    // Embeddings of all R rows (host dequant) -> block_out; layer 0 INIT broadcasts them to every stream.
    {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let emb = crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, all_ids, hidden)?;
        upload(&mut s.pin, sizes, PinSlot::Emb, &s.block_out, &emb, true)?;
    }
    // C-PF: ONE union issue of every session's PLE row ids; the worker gathers while the GPU runs layer 0.
    let ple_rows: Vec<[i32; PLE_N_HEADS]> = per_sess_ple.iter().flatten().copied().collect();
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async()) {
        pf.issue_union(per_sess_ple);
    }
    // Positions [3R]: every row's own absolute position.
    upload(&mut s.pin, sizes, PinSlot::Pos, &buf.positions, &rows.positions_3r(), true)?;

    let p = 0usize;
    let p1 = 1 - p;
    let np = std::ptr::null();
    let mut block_prev: *const f32 = s.block_out.as_ptr();
    for il in 0..weights.n_layers {
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4moe.as_ref() else {
            bail!("qwen4moe batch layer {il}: no qwen4moe layer weights");
        };

        // ---- mixer mix; the PLE layer combines, runs PLE over all R rows, then norms ----
        {
            let (inj, dn, up, gamma) = (Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up, layer.attn_norm.as_ptr());
            let out = buf.scratch.as_mut_ptr();
            unsafe {
                if il == 0 {
                    hc_mix_batch(s, k5::HC_MODE_INIT, block_prev, p, gamma, inj, dn, up, out, eps, m, il, "mixer", route)?;
                } else if il == ple_layer {
                    count_launch();
                    hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps, 0, m)?;
                    tap(true, il, s.res.as_ptr(), out as *const f32)?;
                    ple_block_batch(weights, g4, q4, &ple_rows, &bundle.ple(), s, eps, route, rows_cap)?;
                    hc_mix_batch(s, k5::HC_MODE_NORM_ONLY, np, p, gamma, inj, dn, up, out, eps, m, il, "mixer", route)?;
                } else {
                    hc_mix_batch(s, k5::HC_MODE_COMBINE, block_prev, p, gamma, inj, dn, up, out, eps, m, il, "mixer", route)?;
                    // The combine+collapse left the combined residual in `s.res`.
                    tap(true, il, s.res.as_ptr(), out as *const f32)?;
                }
                // `hcin` taps the mixer-mix output (as `run_chunk` does after the whole mix chain).
                tap(false, il, s.res.as_ptr(), out as *const f32)?;
            }
        }

        // ---- mixer ----
        if layer.layer_type == LayerType::Gdn {
            let view = bundle.gdn(il);
            let r = gdn_layer_batch(weights, il, m, &view, buf, route);
            let c = bundle.commit_lazy(il, r.is_ok());
            r?;
            c?;
        } else {
            let view = bundle.attn(il);
            // The KV pools are the engine-shared backing: every session's slot must name the same pool rows and
            // page (only the block tables differ, and those come from the bundle). Host check, no launch.
            let slot = KvSlot::from_gc(il, gcs[0])?;
            for gc in &gcs[1..] {
                let o = KvSlot::from_gc(il, gc)?;
                ensure!(
                    o.k_mut == slot.k_mut && o.v_mut == slot.v_mut && o.idx_mut == slot.idx_mut
                        && o.page == slot.page && o.pool_rows == slot.pool_rows,
                    "qwen4moe batch layer {il}: sessions do not share one KV backing"
                );
            }
            fa_layer_batch(weights, il, m, max_ctx, kv, &view, slot, rows, buf, gpu, route, rows_cap)?;
        }
        let mixer_out: *const f32 = buf.attn_out.as_ptr();

        // ---- FFN mix: the collapsed rows go straight to `scratch2`, the MoE input ----
        let moe_in = buf.scratch2.as_mut_ptr();
        unsafe {
            hc_mix_batch(
                s, k5::HC_MODE_COMBINE, mixer_out, p1, layer.post_attention_norm.as_ptr(), Some(&q4.hc_ffn_inject),
                &q4.hc_ffn_down, &q4.hc_ffn_up, moe_in, eps, m, il, "ffn", route,
            )?;
        }
        // ---- MoE: ONE m-row call over all R rows (expert union read once) ----
        count_launch();
        if route == Route::Df2 {
            moe_rrow_df2(weights, il, moe_in as *const f32, s.block_out.as_mut_ptr(), m, &mut s.moe, buf.scratch.as_mut_ptr())?;
        } else {
            moe_verify_rows_batch(weights, il, moe_in as *const f32, s.block_out.as_mut_ptr(), m, &mut s.moe)?;
        }
        block_prev = s.block_out.as_ptr();
    }

    // ---- head: ONE COMBINE + collapse over R rows, ONE lm_head + argmax over R rows, ONE readback ----
    unsafe {
        hc_mix_batch(
            s, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), 0, weights.output_norm.as_ptr(), None, &g4.output_hc_down,
            &g4.output_hc_up, s.mixed.as_mut_ptr(), eps, m, weights.n_layers, "head", route,
        )?;
    }
    let Some((sc, va)) = head_weight(weights, vocab, hidden) else {
        bail!("qwen4moe batch verify: the output weight is not a Q8_0 SOA the one-pass head takes (no per-row head)");
    };
    count_launch();
    if route == Route::Df2 {
        // R-row head + per-row argmax (3 submissions at every R); logits stay null unless `logits_out` (greedy: None).
        let rc = unsafe {
            laiath_kernels::qwen4moe_df2b_rrow::laiath_qwen4moe_df2b_lm_head_rrow_q8_0(
                sc, va, s.mixed.as_ptr(), logits_ptr, buf.argmax_out.as_mut_ptr(), vocab as i32,
                hidden as i32, m as i32, 0,
            )
        };
        check_df2(&format!("LM head rrow (R={m})"), rc)?;
        tier_fast(route, "q4m_df2b_lm_head", "q8_0");
    } else {
        // q4m-dec-E: greedy (no logits) goes through `verify_head_rows_call` (XMX head when LAIATH_Q4M_VERIFY_HEAD_DPAS=1).
        let rc = unsafe {
            if logits_ptr.is_null() {
                super::qwen4moe_verify::verify_head_rows_call(
                    sc, va, s.mixed.as_ptr(), buf.argmax_out.as_mut_ptr(), vocab as i32, hidden as i32, m as i32,
                )
            } else {
                laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(
                    sc, va, s.mixed.as_ptr(), logits_ptr, buf.argmax_out.as_mut_ptr(), vocab as i32,
                    hidden as i32, m as i32,
                )
            }
        };
        check_rc("batch LM head rows", rc)?;
    }
    // C-S2-CAPTURE v2: ONE scatter launch of the staged rows to every session's `thc_gpu`, queued before the blocking
    // argmax readback below (the in-order queue has run it when the readback returns).
    if let Some((c, stage)) = cap.as_mut() {
        count_launch();
        stage.scatter(&c.items, c.layers.len(), hidden)?;
        tier_fast(route, "q4m_df2b_capture_scatter", "f32");
    }
    let mut a = vec![0i32; m];
    buf.argmax_out.copy_to_host(&mut a)?;
    Ok(a)
}

#[cfg(test)]
mod df2b_tests {
    use super::*;

    fn err_text<T>(r: Result<T>) -> String {
        match r {
            Ok(_) => String::new(),
            Err(e) => format!("{e}"),
        }
    }

    /// U1 (RC-6, RT-S2D-3): the DFlash2 bound refuses 5 sessions and R 33 and accepts 4 x 8 = 32 and n_s 8; the shared MTP
    /// batch gate is unchanged (16 spans of 5 rows = R 80 is `Ok`, 17 sessions and R 81 are `Err` naming the shared
    /// constants). Host only, no GPU launch. Each refusal is its own mutated-input control of the accepting call next to it.
    #[test]
    fn q4m_df2_serve_rows() {
        assert_eq!((Q4M_DF2_SESS_MAX, R_SERVE_MAX), (4, 32));
        // accepted shapes
        q4m_df2_check_rows(4, 32).expect("4 sessions x 8 rows = 32");
        q4m_df2_check_rows(1, 8).expect("one session with n_s 8");
        q4m_df2_check_rows(1, 1).expect("one session, one row");
        let spans8: Vec<(usize, usize)> = (0..4).map(|s| (100 * s, 8)).collect();
        assert_eq!(Q4mBatchRows::new(&spans8).expect("4 x 8 rows").rows, 32);
        assert_eq!(Q4mBatchRows::new(&[(5, 8)]).expect("n_s 8").rows, 8);
        // refused shapes name the constant
        let e = err_text(q4m_df2_check_rows(5, 5));
        assert!(e.contains("Q4M_DF2_SESS_MAX"), "5 sessions: {e}");
        let e = err_text(q4m_df2_check_rows(4, 33));
        assert!(e.contains("R_SERVE_MAX"), "R 33: {e}");
        assert!(q4m_df2_check_rows(0, 0).is_err(), "no session");
        assert!(q4m_df2_check_rows(1, 0).is_err(), "no row");
        // the shared gate keeps 16 sessions / 80 rows
        let spans16: Vec<(usize, usize)> = (0..Q4M_BATCH_SESS_MAX).map(|s| (7 * s, 5)).collect();
        assert_eq!(Q4mBatchRows::new(&spans16).expect("16 x 5 = R 80").rows, Q4M_BATCH_ROWS_MAX);
        let mut spans17 = spans16.clone();
        spans17.push((0, 1));
        let e = err_text(Q4mBatchRows::new(&spans17));
        assert!(e.contains("Q4M_BATCH_SESS_MAX"), "17 sessions: {e}");
        let mut spans81 = spans16[..15].to_vec();
        spans81.push((0, 6));
        let e = err_text(Q4mBatchRows::new(&spans81));
        assert!(e.contains("Q4M_BATCH_ROWS_MAX"), "R 81: {e}");
        // the same R 33 .. 80 shapes the DFlash2 entry refuses are accepted by the shared gate
        assert!(Q4mBatchRows::new(&spans16[..8]).is_ok() && q4m_df2_check_rows(8, 40).is_err());
    }

    /// The tier list has no duplicate (op, dtype) pair (a duplicate would hide a missing line in DA-21).
    #[test]
    fn df2b_tier_ops_unique() {
        for (i, a) in DF2B_TIER_OPS.iter().enumerate() {
            assert!(a.0.starts_with("q4m_df2b_"), "{a:?}");
            assert!(!DF2B_TIER_OPS[..i].contains(a), "duplicate {a:?}");
        }
    }
}
