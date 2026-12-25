// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Round driver of the batched DFlash2 route of a Qwen4Moe target (12-11 S2/quality, WP-S2q7; plan sec. 9.3, 9.4,
//! 9.5, 9.8; DA-7, DA-8, DA-9, DA-16, DA-24).
//!
//! A child module of `state.rs` `mod driver`, so the driver's private `RequestSlot`, `emit_token_text`, `q4m_line`
//! and `is_gpu_device_fault` are reachable through `super::` (as `q4m_batch_round`).
//!
//! One scheduler tick = [`step`]:
//!   1. VERIFY every `ReadyToVerify` DFlash2 slot with ONE `verify_qwen4moe_df2` over all rows (ragged: session `s`
//!      verifies its own width `M_s`, N = 1 included, never a solo call, RT-S2-8 / DA-24), the DFlash2 capture of the
//!      round written by the same call; then `dflash2_q4m_accept` per session, ONE `commit_many`, and the stop / EOS /
//!      max_tokens cut with the slot release done by the caller's `to_complete` (`finalize`);
//!   2. DRAFT every `ReadyToDraft` slot (the scheduler's list plus the sessions just verified) with ONE batched draft
//!      (`dflash2_draft_step_batched_widths`) at each session's own width (`SlotWidth`, the max_tokens tail and the
//!      context room clamp it), so the next tick's verify finds every live slot ready and shares one forward.
//!
//! Error policy (C-S2-ERR, borrowed from `q4m_batch_round`): a verify, commit or draft `Err` finishes every session of
//! the round with `finish_reason = Error` and an `error_detail`, drains the queue (`gpu.sync`, or the device recovery on
//! a device fault) and returns; the slots go back to their pools in `finalize`. No serial retry exists.
//!
//! The round logic proper ([`verify_core`]) runs over the small [`Df2Fwd`] trait, so the host unit tests
//! (`df2b_tests`) drive it with a fake forward; the GPU implementation is [`GpuFwd`].

use laiath_engine_base::model::drafts::dflash::DFlashScratchHandle;
use laiath_engine_base::model::forward::qwen4moe_batch::{
    verify_qwen4moe_df2, Df2Capture, Q4mVerifyEntry, Q4M_DF2_SESS_MAX,
};
use laiath_engine_base::model::mtp_qwen4moe::{commit_many, Q4mBatch, Q4mCommitEntry, Q4mSessState};
use laiath_engine_base::model::mtp_qwen4moe_policy::{df2b_tier_fast, q4m_dflash2_bypass_reason};
use laiath_engine_base::spec_decode::dflash2::{
    df2_accept_hist_line, dflash2_draft_step_batched_widths, dflash2_q4m_accept, effective_verify_width, DFlash2Phase,
    DFlash2RoundCtx, DFlash2SessionScratch, DFlash2SlotState,
};
use laiath_engine_base::spec_decode::dflash2_adapt::{SlotWidth, WidthCtl};

use super::*;

/// Round counter (the `round=` of the error line).
static ROUND_NO: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------------------------------------------
// C-S2-ROUTE: the route predicate (pure) and the per-request route state.
// ---------------------------------------------------------------------------------------------------------------

/// Inputs of the route decision of one Qwen4Moe request on a `max_concurrent > 1` DFlash2 server.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteIn {
    pub greedy: bool,
    pub logprobs: bool,
    pub stop_strings: bool,
    pub eos_mask_min: usize,
    pub needs_grammar: bool,
    pub disable_mtp: bool,
    pub n_images: usize,
    /// The ragged engine (`EngineState.q4m_df2`) exists.
    pub engine: bool,
    /// A DFlash2 slot (pool state and scratch handle) is free.
    pub free_slot: bool,
}

/// `None` = the request takes the batched DFlash2 route (`route=df2_batch reason=ok`); `Some(reason)` = the AR arm
/// with that `reason=` of the `DF2-ROUTE` line. Precedence: `no_engine`, `disable_mtp`, `grammar`, `images`, then the
/// policy terms (`sampling`, `logprobs`, `stop_strings`, `eos_mask`), then `pool_full`.
pub(crate) fn df2_route_reason(i: &RouteIn) -> Option<&'static str> {
    if !i.engine {
        return Some("no_engine");
    }
    if i.disable_mtp {
        return Some("disable_mtp");
    }
    if i.needs_grammar {
        return Some("grammar");
    }
    if i.n_images > 0 {
        return Some("images");
    }
    if let Some(r) = q4m_dflash2_bypass_reason(i.greedy, i.logprobs, i.stop_strings, i.eos_mask_min) {
        return Some(r);
    }
    if !i.free_slot {
        return Some("pool_full");
    }
    None
}

/// Per-request DFlash2 route state of a Qwen4Moe request (`RequestSlot.df2b`): set at admission for every request the
/// `DF2-ROUTE` line names, so `finalize` prints the matching `DF2-FINISH`.
pub(super) struct Df2bSlot {
    /// Client request id (`engine.lineage_request_id`), else the engine request id.
    lineage: String,
    route: &'static str,
    /// The pool state of a batched request (`None` for an AR request, and once released in `finalize`).
    st: Option<Q4mSessState>,
    /// Per-session verify-width state of a batched request.
    width: Option<SlotWidth>,
    /// The width of the session's last draft was cut by the max_tokens tail (the `clamped=` count of the round line).
    clamped: bool,
}

impl Df2bSlot {
    /// A batched request: it holds a `Q4mSessState` (an AR route or a released slot returns false).
    pub(super) fn is_batched(&self) -> bool {
        self.st.is_some()
    }
}

/// Admission of one Qwen4Moe request on the DFlash2 scheduler path: [`Admit::begin`] before the scratch-handle
/// acquisition of `handle_open`, [`Admit::finish`] after it.
pub(super) struct Admit {
    in_scope: bool,
    reason: Option<&'static str>,
    st: Option<Q4mSessState>,
}

impl Admit {
    /// Decide the route and, for a batched request, take a `Q4mSessState` from the engine pool. Not in scope (another
    /// arch, no DFlash2 draft, or the N=1 bypass server): nothing happens and no line is printed.
    pub(super) fn begin(
        state: &Arc<EngineState>,
        request: &REngineRequest,
        needs_grammar: bool,
        disable_mtp: bool,
        n_images: usize,
        force_scheduler: bool,
    ) -> Admit {
        let in_scope = (state.max_concurrent > 1 || force_scheduler)
            && state.dflash2_weights.is_some()
            && state.weights.config.arch_tag() == laiath_engine_base::model::config::ModelArch::Qwen4Moe;
        if !in_scope {
            return Admit { in_scope: false, reason: None, st: None };
        }
        let inp = RouteIn {
            greedy: request.temperature <= 0.0 || request.top_k == 1,
            logprobs: extras_get_flag(&request.extras, "engine.logprobs"),
            // The API enforces stop strings itself and sends `stop` empty (laiath-api engine.rs `merge_request_extras`);
            // `engine.stop_strings` carries the fact, so a stop-string request takes AR deterministically.
            stop_strings: !request.stop.is_empty() || extras_get_flag(&request.extras, "engine.stop_strings"),
            eos_mask_min: laiath_engine_base::model::eos_mask::eos_mask_min_tokens_for_model(
                &state.weights.config.arch_tag(),
                &state.weights.model_name,
            ),
            needs_grammar,
            disable_mtp,
            n_images,
            engine: state.q4m_df2.is_some(),
            free_slot: true,
        };
        if let Some(r) = df2_route_reason(&inp) {
            return Admit { in_scope, reason: Some(r), st: None };
        }
        // SAFETY: the driver thread is the sole consumer of `q4m_df2` (same invariant as `q4m_batch`).
        let st = unsafe {
            let state_ptr = Arc::as_ptr(state) as *mut EngineState;
            (*state_ptr).q4m_df2.as_mut().and_then(|b| b.pool.acquire())
        };
        match st {
            Some(st) => Admit { in_scope, reason: None, st: Some(st) },
            None => Admit { in_scope, reason: Some("pool_full"), st: None },
        }
    }

    /// `true` when the existing scheduler-slot acquisition of `handle_open` may run for this request.
    pub(super) fn open(&self) -> bool {
        !self.in_scope || self.reason.is_none()
    }

    /// Print the one `DF2-ROUTE` line and build the request's route state. `acquired` = the scratch handle and `thc_gpu`
    /// of the existing gate were obtained. A batched request that lost the scratch pool race goes to AR with
    /// `pool_full` and returns its pool state; `miss` is the reason the caller's acquisition missed (`pool_full`, or
    /// `thc_alloc` / `ineligible` when the scratch pool was not the cause).
    pub(super) fn finish(
        self, state: &Arc<EngineState>, request: &REngineRequest, req_id: ReqId, acquired: bool, miss: &'static str,
    ) -> Option<Df2bSlot> {
        if !self.in_scope {
            return None;
        }
        let lineage = extras_get_string(&request.extras, "engine.lineage_request_id").unwrap_or("").to_string();
        let req = if lineage.is_empty() { req_id.to_string() } else { lineage.clone() };
        let mut pool_st = self.st;
        if acquired && pool_st.is_some() {
            let st = pool_st.take().expect("checked is_some");
            let width = state
                .dflash2_scratch
                .as_ref()
                .zip(state.dflash2_weights.as_ref())
                .map(|(p, d)| p.round().ctl.begin_slot(d.block_size));
            q4m_line(&format!("DF2-ROUTE req={req} route=df2_batch reason=ok"));
            return Some(Df2bSlot { lineage, route: "df2_batch", st: Some(st), width, clamped: false });
        }
        if let Some(st) = pool_st {
            // The scratch pool had no slot: give the state back untouched.
            // SAFETY: as in `begin`.
            unsafe {
                let state_ptr = Arc::as_ptr(state) as *mut EngineState;
                if let Some(b) = (*state_ptr).q4m_df2.as_mut() {
                    b.pool.release(st);
                }
            }
        }
        let reason = self.reason.unwrap_or(miss);
        q4m_line(&format!("DF2-ROUTE req={req} route=ar reason={reason}"));
        Some(Df2bSlot { lineage, route: "ar", st: None, width: None, clamped: false })
    }
}

/// Terminal release of the pool state (`finalize`, every terminal path, before the generic radix block reads the
/// cache): settle the session's lazy GDN rows, drop its head-KV binding, return the state to the pool. The pool
/// handle of the scratch pool is released by the existing `finalize` block.
pub(super) fn release_slot(state: &Arc<EngineState>, slot: &mut RequestSlot) {
    let Some(mut st) = slot.df2b.as_mut().and_then(|d| d.st.take()) else { return };
    match slot.gpu_cache.as_mut() {
        Some(gc) => {
            if let Err(e) = st.release(gc) {
                tracing::warn!("[q4m_df2] release: lazy GDN settle failed: {e:#}");
            }
        }
        None => st.kv.unbind_shared(),
    }
    // SAFETY: the driver thread is the sole consumer of `q4m_df2`.
    unsafe {
        let state_ptr = Arc::as_ptr(state) as *mut EngineState;
        if let Some(b) = (*state_ptr).q4m_df2.as_mut() {
            b.pool.release(st);
        }
    }
}

/// `DF2-ACCEPT-HIST` (one per batched request, the S1 `HIST_RE` form; it carries no request id, so it is printed
/// directly before its `DF2-FINISH route=df2_batch` line) and `DF2-FINISH req=<id> route=<..> reason=<..>` (every request
/// that printed a `DF2-ROUTE` line). Called by `finalize` once the finish reason is final.
pub(super) fn finish_lines(slot: &RequestSlot, req_id: ReqId) {
    let Some(d) = slot.df2b.as_ref() else { return };
    let reason = match slot.finish_reason {
        RFinishReasonVariant::Stop => "stop",
        RFinishReasonVariant::Length => "length",
        RFinishReasonVariant::Cancelled => "cancelled",
        _ => "error",
    };
    let req = if d.lineage.is_empty() { req_id.to_string() } else { d.lineage.clone() };
    if d.route == "df2_batch" {
        let lens: &[usize] = slot.dflash2_state.as_ref().map_or(&[], |ds| ds.acceptance_lengths.as_slice());
        q4m_line(&df2_accept_hist_line(lens));
    }
    q4m_line(&format!("DF2-FINISH req={req} route={} reason={reason}", d.route));
}

// ---------------------------------------------------------------------------------------------------------------
// R11: the stop / EOS / max_tokens cut and the tail width clamp (pure).
// ---------------------------------------------------------------------------------------------------------------

/// Why a session ends in the round that cut it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    Stop,
    Length,
}

/// Cut of the tokens a round committed (`accept_len + 1` of them, in order): the output keeps the first stop / EOS id
/// (inclusive) and at most `remaining` tokens, whichever comes first; every token after the cut is dropped and the
/// session finishes (no rollback to the cut point: its state is freed). Returns `(kept, Some(cut))` when the session
/// ends this round, `(len, None)` otherwise. A stop id exactly at the budget is a `Stop`.
pub(crate) fn q4m_df2_stop_cut(round_ids: &[u32], is_stop: &dyn Fn(u32) -> bool, remaining: usize) -> (usize, Option<Cut>) {
    if remaining == 0 {
        return (0, Some(Cut::Length));
    }
    if let Some(i) = round_ids.iter().position(|&t| is_stop(t)) {
        if i + 1 <= remaining {
            return (i + 1, Some(Cut::Stop));
        }
    }
    if round_ids.len() >= remaining {
        return (remaining, Some(Cut::Length));
    }
    (round_ids.len(), None)
}

/// Verify width of a session's next round: the controller's pick, cut by the tokens still allowed (`remaining`, so the
/// last round verifies no row it cannot emit) and by the context room. Returns `(width, clamped_by_the_tail)`.
pub(crate) fn q4m_df2_width(pick: usize, remaining: usize, room: usize) -> (usize, bool) {
    let by_tail = pick.min(remaining.max(1));
    (by_tail.min(room.max(1)), by_tail < pick)
}

// ---------------------------------------------------------------------------------------------------------------
// The round core, over an injectable forward.
// ---------------------------------------------------------------------------------------------------------------

/// The device side of the verify half of a round.
pub(crate) trait Df2Fwd {
    /// ONE ragged verify (capture of the round included): `ids[i]` = `[anchor, drafts..]` of session `i`; returns the
    /// posterior (argmax) rows, `ids[i].len()` each.
    fn verify(&mut self, ids: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<u32>>>;
    /// ONE commit of every session: `keeps[i] = (accept_len, keep)`.
    fn commit(&mut self, keeps: &[(usize, usize)]) -> anyhow::Result<()>;
}

/// A forward error of a round: the op that failed, its text and whether it is a device fault.
pub(crate) struct Df2Err {
    pub op: &'static str,
    pub detail: String,
    pub fault: bool,
}

impl Df2Err {
    fn new(op: &'static str, e: &anyhow::Error) -> Self {
        // A typed pool exhaustion carries the `KV_POOL_EXHAUSTED_PREFIX` detail (see `fail_all`); any
        // other error keeps its plain chain text.
        let detail = if is_pool_exhausted(e) {
            decode_error_detail(&format!("q4m_df2 {op}"), e)
        } else {
            format!("{e:#}")
        };
        Df2Err { op, detail, fault: is_gpu_device_fault(e) }
    }
}

/// C-S2-ERR: every session of a failed round finishes with this detail (`finish_reason = Error`).
pub(crate) fn fail_round<K: Copy>(ids: &[K], op: &str, detail: &str) -> Vec<(K, String)> {
    ids.iter().map(|&k| (k, format!("q4m_df2 {op}: {detail}"))).collect()
}

/// One session of the verify half, as the core sees it.
pub(crate) struct VSess<'a> {
    pub ds: &'a mut DFlash2SlotState,
    pub width: &'a mut SlotWidth,
}

/// Outcome of one session of a verified round.
#[derive(Debug)]
pub(crate) struct VOut {
    /// Verify width `M_s` of the round.
    pub w: usize,
    pub accept_len: usize,
    /// Tokens of the round kept after the cut (`accept_len + 1` at most).
    pub emitted: Vec<u32>,
    /// `Some` = the session ends this round.
    pub end: Option<Cut>,
}

/// Verify half of a round over `sess` (all `ReadyToVerify`): one `fwd.verify`, per-session accept
/// (`dflash2_q4m_accept`, the only accept), width observation, stop / max_tokens cut, then one `fwd.commit`. An `Err`
/// of either forward returns at once; no second forward call is made (no serial retry).
pub(crate) fn verify_core(sess: &mut [VSess<'_>], fwd: &mut dyn Df2Fwd, ctl: &mut WidthCtl) -> Result<Vec<VOut>, Df2Err> {
    let ids: Vec<Vec<u32>> = sess.iter().map(|s| s.ds.block_ids_final.clone()).collect();
    if ids.iter().any(Vec::is_empty) {
        return Err(Df2Err { op: "verify", detail: "a ready session has no draft block".to_string(), fault: false });
    }
    let post = fwd.verify(&ids).map_err(|e| Df2Err::new("verify", &e))?;
    if post.len() != sess.len() || post.iter().zip(&ids).any(|(p, v)| p.len() != v.len()) {
        let e = anyhow::anyhow!("posterior rows do not match the verified widths");
        return Err(Df2Err::new("verify", &e));
    }
    let mut outs: Vec<VOut> = Vec::with_capacity(sess.len());
    let mut keeps: Vec<(usize, usize)> = Vec::with_capacity(sess.len());
    for (i, s) in sess.iter_mut().enumerate() {
        let w = ids[i].len();
        let old_start = s.ds.start;
        let acc = dflash2_q4m_accept(s.ds, &post[i], w);
        ctl.observe_slot(s.width, w, acc.accept_len);
        keeps.push((acc.accept_len, acc.keep));
        let round_ids: Vec<u32> = s.ds.output_ids[old_start + 1..=s.ds.start].to_vec();
        // Index of the last token the request may still emit is `prompt_len + max_new_tokens - 1`.
        let cap_idx = (s.ds.prompt_len + s.ds.max_new_tokens).saturating_sub(1);
        let remaining = cap_idx.saturating_sub(old_start);
        let stops = s.ds.stop_token_ids.clone();
        let (kept, cut) = q4m_df2_stop_cut(&round_ids, &|t| stops.contains(&t), remaining);
        let end = cut.or(if s.ds.phase == DFlash2Phase::Done { Some(Cut::Length) } else { None });
        outs.push(VOut { w, accept_len: acc.accept_len, emitted: round_ids[..kept].to_vec(), end });
    }
    fwd.commit(&keeps).map_err(|e| Df2Err::new("commit", &e))?;
    Ok(outs)
}

// ---------------------------------------------------------------------------------------------------------------
// GPU glue.
// ---------------------------------------------------------------------------------------------------------------

/// One slot of the tick.
#[derive(Clone, Copy)]
struct Row {
    rid: ReqId,
    p: *mut RequestSlot,
}

/// The three disjoint device parts of a batched slot.
///
/// # Safety
/// `p` points into the driver's `slots` map, which does not grow or shrink during the tick; every row of a round has a
/// distinct request id; `gpu_cache` and the pool state were checked to be present when the row was collected. The
/// returned references borrow distinct fields of the slot.
unsafe fn parts<'a>(p: *mut RequestSlot) -> (&'a mut Session, &'a mut GpuSessionCache, &'a mut Q4mSessState) {
    let session = unsafe { &mut (*p).session };
    let gc = unsafe { (*p).gpu_cache.as_mut() }.expect("q4m_df2 round: gpu_cache checked at collection");
    let st = unsafe { (*p).df2b.as_mut() }
        .and_then(|d| d.st.as_mut())
        .expect("q4m_df2 round: pool state checked at collection");
    (session, gc, st)
}

fn slot_of<'a>(r: &Row) -> &'a mut RequestSlot {
    // SAFETY: see `parts`; called only when no other reference into the slot is live.
    unsafe { &mut *r.p }
}

/// The GPU forwards of the verify half.
struct GpuFwd<'a> {
    state: &'a Arc<EngineState>,
    batch: &'a mut Q4mBatch,
    ptrs: Vec<*mut RequestSlot>,
    layers: &'a [usize],
    /// Verify widths of the last `verify` (the rollback tier line needs to know whether a session rejected).
    widths: Vec<usize>,
}

impl Df2Fwd for GpuFwd<'_> {
    fn verify(&mut self, ids: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<u32>>> {
        self.widths = ids.iter().map(Vec::len).collect();
        for (i, &p) in self.ptrs.iter().enumerate() {
            // SAFETY: see `parts`.
            let (session, gc, _) = unsafe { parts(p) };
            gc.ensure_paged_block_capacity_self(session.pos + ids[i].len() - 1)
                .map_err(|e| {
                    if is_pool_exhausted(&e) {
                        e.context("kv_capacity")
                    } else {
                        anyhow::anyhow!("kv_capacity: {e:#}")
                    }
                })?;
        }
        // The DFlash2 capture: every session's rows land in its windowed `thc_gpu` at local row 0 (an absolute buffer
        // at `start`), the same destination as the solo verify.
        let targets: Vec<(*mut u16, usize)> = self
            .ptrs
            .iter()
            .map(|&p| {
                // SAFETY: see `parts`; read-only projections of distinct fields.
                let ds = unsafe { (*p).dflash2_state.as_ref() }.expect("q4m_df2 round: dflash2_state checked");
                let thc = unsafe { (*p).dflash2_thc_gpu.as_ref() }.expect("q4m_df2 round: thc_gpu checked");
                (thc.as_mut_ptr(), if ds.windowed_thc { 0 } else { ds.start })
            })
            .collect();
        let cap = Df2Capture { layers: self.layers, targets: &targets };
        let out = {
            let mut entries: Vec<Q4mVerifyEntry<'_>> = Vec::with_capacity(self.ptrs.len());
            for (i, &p) in self.ptrs.iter().enumerate() {
                // SAFETY: see `parts`.
                let (session, gc, st) = unsafe { parts(p) };
                entries.push(Q4mVerifyEntry { session, gc, st, ids: &ids[i] });
            }
            verify_qwen4moe_df2(&self.state.weights, &self.state.gpu, &mut entries, &mut self.batch.shared, false, Some(&cap))?
        };
        anyhow::ensure!(out.argmax.len() == ids.len(), "ragged verify returned {} rows for {} sessions", out.argmax.len(), ids.len());
        Ok(out.argmax)
    }

    fn commit(&mut self, keeps: &[(usize, usize)]) -> anyhow::Result<()> {
        {
            let mut ce: Vec<Q4mCommitEntry<'_>> = Vec::with_capacity(self.ptrs.len());
            for (i, &p) in self.ptrs.iter().enumerate() {
                // SAFETY: see `parts`.
                let (session, gc, st) = unsafe { parts(p) };
                ce.push(Q4mCommitEntry { session, gc, st, a: keeps[i].0, kept: keeps[i].1 });
            }
            commit_many(&mut ce, &mut self.batch.shared)?;
        }
        // C-S2-TIER: the rollback copy ran (rc 0) only when some session kept fewer rows than it verified.
        if keeps.iter().zip(&self.widths).any(|(&(_, keep), &w)| keep < w) {
            df2b_tier_fast("q4m_df2b_rollback", "f32");
        }
        Ok(())
    }
}

/// C-S2-ERR: a forward `Err` finishes every session of the round with the error detail, drains the queue and returns
/// the slots (to their pools in `finalize`); a device fault runs the device recovery instead of a sync.
fn fail_all(state: &Arc<EngineState>, rows: &[Row], round: u64, e: &Df2Err, to_complete: &mut Vec<ReqId>) {
    q4m_line(&format!("[q4m_df2] error round={round} op={} sessions={} detail={}", e.op, rows.len(), e.detail.replace('\n', " ")));
    tracing::error!("[q4m_df2] round {round} {} failed: {}", e.op, e.detail);
    let ids: Vec<ReqId> = rows.iter().map(|r| r.rid).collect();
    for ((rid, detail), r) in fail_round(&ids, e.op, &e.detail).into_iter().zip(rows) {
        let s = slot_of(r);
        s.finish_reason = RFinishReasonVariant::Error;
        // A pool exhaustion keeps its prefixed detail as is (no `q4m_df2 {op}:` in front).
        s.error_detail = Some(if e.detail.starts_with(crate::state::KV_POOL_EXHAUSTED_PREFIX) {
            e.detail.clone()
        } else {
            detail
        });
        to_complete.push(rid);
    }
    if e.fault {
        recover_device_after_fault(state, "q4m_df2_round");
    } else {
        state.gpu.sync();
    }
}

/// One tick of the batched DFlash2 route: `verify_ids` / `draft_ids` are the scheduler's `SpecVerify` / `SpecDraft`
/// actions. Finished sessions are pushed to `to_complete` with their finish reason; the scheduler callbacks are made
/// here.
pub(super) fn step(
    state: &Arc<EngineState>,
    slots: &mut HashMap<ReqId, RequestSlot>,
    verify_ids: &[ReqId],
    draft_ids: &[ReqId],
    to_complete: &mut Vec<ReqId>,
) {
    // Sticky sync-fault chokepoint (see `run_prefill_chunk`).
    if state.gpu.take_fault() {
        recover_device_after_fault(state, "q4m_df2_round");
        for &r in verify_ids.iter().chain(draft_ids) {
            to_complete.push(r);
        }
        return;
    }
    let verified = verify_phase(state, slots, verify_ids, to_complete);
    // A session verified this tick is drafted in the same tick (as DSpine), so every live slot is `ReadyToVerify` at the
    // next tick and they share one verify forward.
    let mut dids: Vec<ReqId> = Vec::with_capacity(draft_ids.len() + verified.len());
    for &r in draft_ids.iter().chain(verified.iter()) {
        if !dids.contains(&r) && !to_complete.contains(&r) {
            dids.push(r);
        }
    }
    draft_phase(state, slots, &dids, to_complete);
}

/// Mark a not-ready / broken session of the tick as failed before any forward.
fn refuse(slot: &mut RequestSlot, why: &str) {
    slot.finish_reason = RFinishReasonVariant::Error;
    slot.error_detail = Some(format!("q4m_df2 admit: {why}"));
}

fn verify_phase(
    state: &Arc<EngineState>,
    slots: &mut HashMap<ReqId, RequestSlot>,
    verify_ids: &[ReqId],
    to_complete: &mut Vec<ReqId>,
) -> Vec<ReqId> {
    let t_step = Instant::now();
    let tokenizer = &state.tokenizer;
    let mut rows: Vec<Row> = Vec::new();
    for &rid in verify_ids {
        let Some(slot) = slots.get_mut(&rid) else { continue };
        if slot.cancel.load(Ordering::Acquire) {
            slot.finish_reason = RFinishReasonVariant::Cancelled;
            to_complete.push(rid);
            continue;
        }
        let ready = slot.dflash2_state.as_ref().is_some_and(|ds| ds.phase == DFlash2Phase::ReadyToVerify);
        if !ready {
            continue;
        }
        let complete = slot.gpu_cache.is_some()
            && slot.dflash2_thc_gpu.is_some()
            && slot.dflash2_scratch_handle.is_some()
            && slot.df2b.as_ref().is_some_and(|d| d.st.is_some() && d.width.is_some());
        if !complete {
            refuse(slot, "session has no cache or batch state");
            to_complete.push(rid);
            continue;
        }
        if rows.len() == Q4M_DF2_SESS_MAX {
            // More sessions than one launch takes (never with the boot pool): the rest verify next tick.
            break;
        }
        rows.push(Row { rid, p: slot as *mut RequestSlot });
    }
    if rows.is_empty() {
        return Vec::new();
    }
    let round_no = ROUND_NO.fetch_add(1, Ordering::Relaxed) + 1;
    // SAFETY: the driver thread is the sole consumer of `q4m_df2` and `dflash2_scratch`.
    let (batch, pool) = unsafe {
        let state_ptr = Arc::as_ptr(state) as *mut EngineState;
        ((*state_ptr).q4m_df2.as_mut(), (*state_ptr).dflash2_scratch.as_mut())
    };
    let (Some(batch), Some(pool), Some(draft)) = (batch, pool, state.dflash2_weights.as_ref()) else {
        let e = Df2Err { op: "verify", detail: "no ragged DFlash2 engine".to_string(), fault: false };
        fail_all(state, &rows, round_no, &e, to_complete);
        return Vec::new();
    };
    let scratch0 = slot_of(&rows[0]).dflash2_scratch_handle.expect("checked at collection");
    let (_, round) = pool.split_mut(&DFlashScratchHandle { index: scratch0 });

    let m_s: Vec<usize>;
    let n_clamped: usize;
    let result = {
        // SAFETY: see `parts`; each reference below is a projection of a distinct field.
        let mut sess: Vec<VSess<'_>> = rows
            .iter()
            .map(|r| VSess {
                ds: unsafe { (*r.p).dflash2_state.as_mut() }.expect("checked at collection"),
                width: unsafe { (*r.p).df2b.as_mut() }.and_then(|d| d.width.as_mut()).expect("checked at collection"),
            })
            .collect();
        m_s = sess.iter().map(|s| s.ds.block_ids_final.len()).collect();
        n_clamped = rows
            .iter()
            .filter(|r| unsafe { (*r.p).df2b.as_ref() }.is_some_and(|d| d.clamped))
            .count();
        let mut fwd = GpuFwd {
            state,
            batch,
            ptrs: rows.iter().map(|r| r.p).collect(),
            layers: &draft.target_layer_ids,
            widths: Vec::new(),
        };
        verify_core(&mut sess, &mut fwd, &mut round.ctl)
    };
    let outs = match result {
        Ok(o) => o,
        Err(e) => {
            fail_all(state, &rows, round_no, &e, to_complete);
            return Vec::new();
        }
    };

    // ---- emit, scheduler callback, finish ----
    let n = rows.len();
    let total_rows: usize = m_s.iter().sum();
    let acc: Vec<String> = outs.iter().map(|o| (o.accept_len + 1).to_string()).collect();
    q4m_line(&format!(
        "Q4M-DF2-BATCH sessions={n} rows={total_rows} m_s={} clamped={n_clamped} forwards=1 acc={}",
        m_s.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
        acc.join(","),
    ));
    let mut cont: Vec<ReqId> = Vec::new();
    let mut total_emitted = 0u64;
    for (r, o) in rows.iter().zip(&outs) {
        let slot = slot_of(r);
        slot.cb_decode_steps_total = slot.cb_decode_steps_total.saturating_add(1);
        if n >= 2 {
            slot.cb_batched_decode_steps = slot.cb_batched_decode_steps.saturating_add(1);
        }
        for &tok in &o.emitted {
            if !tokenizer.is_eos_like(tok) {
                emit_token_text(tokenizer, slot, tok);
            }
            slot.generated_history.push(tok);
        }
        total_emitted += o.emitted.len() as u64;
        let done = state.scheduler.lock().expect("scheduler poisoned").on_spec_verify_complete(r.rid, &o.emitted);
        if done || o.end.is_some() {
            slot.finish_reason = match o.end {
                Some(Cut::Stop) => RFinishReasonVariant::Stop,
                Some(Cut::Length) => RFinishReasonVariant::Length,
                None if o.emitted.last().is_some_and(|&t| tokenizer.is_eos_like(t)) => RFinishReasonVariant::Stop,
                None => RFinishReasonVariant::Length,
            };
            to_complete.push(r.rid);
        } else {
            cont.push(r.rid);
        }
    }

    // Timing: charge the verify wall to every participating slot once (a zero here would zero the per-session tps).
    let dt_us = t_step.elapsed().as_micros() as u64;
    let sys_a_before = state.sys_decode_active_us.fetch_add(dt_us, Ordering::Relaxed);
    let sys_t_before = state.sys_decode_tokens.fetch_add(total_emitted, Ordering::Relaxed);
    for r in &rows {
        let s = slot_of(r);
        s.m5_verify_ms_total = s.m5_verify_ms_total.saturating_add((dt_us / 1000) as u32);
        s.m5_cycles = s.m5_cycles.saturating_add(1);
        s.decode_active_us = s.decode_active_us.saturating_add(dt_us);
        if s.sys_decode_active_us_at_start.is_none() {
            s.sys_decode_active_us_at_start = Some(sys_a_before);
            s.sys_decode_tokens_at_start = Some(sys_t_before);
        }
    }
    cont
}

fn draft_phase(
    state: &Arc<EngineState>,
    slots: &mut HashMap<ReqId, RequestSlot>,
    ids: &[ReqId],
    to_complete: &mut Vec<ReqId>,
) {
    let t_step = Instant::now();
    let weights = &state.weights;
    let gpu = &state.gpu;
    let Some(draft) = state.dflash2_weights.as_ref() else {
        for &r in ids {
            to_complete.push(r);
        }
        return;
    };
    let rctx = match DFlash2RoundCtx::from_weights(draft, weights, state.tokenizer.eos_token_id) {
        Ok(r) => r,
        Err(e) => {
            tracing::error!(error = %e, "q4m_df2 draft: DFlash2RoundCtx::from_weights failed");
            for &r in ids {
                if let Some(s) = slots.get_mut(&r) {
                    refuse(s, &format!("{e:#}"));
                }
                to_complete.push(r);
            }
            return;
        }
    };
    let Some(shared_scratch) = state.dflash2_shared_scratch.as_ref() else {
        for &r in ids {
            to_complete.push(r);
        }
        return;
    };
    // Eligible `ReadyToDraft` slots (the admission checks first, so a mid-group failure never leaves a `thc_gpu` taken).
    let mut eligible: Vec<ReqId> = Vec::new();
    for &rid in ids {
        let Some(slot) = slots.get_mut(&rid) else { continue };
        if slot.cancel.load(Ordering::Acquire) {
            slot.finish_reason = RFinishReasonVariant::Cancelled;
            to_complete.push(rid);
            continue;
        }
        if !slot.dflash2_state.as_ref().is_some_and(|ds| ds.phase == DFlash2Phase::ReadyToDraft) {
            continue;
        }
        let complete = slot.dflash2_scratch_handle.is_some()
            && slot.dflash2_thc_gpu.is_some()
            && slot.gpu_cache.is_some()
            && slot.df2b.as_ref().is_some_and(|d| d.width.is_some());
        if !complete {
            refuse(slot, "session has no cache or batch state");
            to_complete.push(rid);
            continue;
        }
        // No room for even one verify row: the request ends at its context limit.
        if slot.session.max_context.saturating_sub(slot.session.pos) == 0 {
            slot.finish_reason = RFinishReasonVariant::Length;
            to_complete.push(rid);
            continue;
        }
        eligible.push(rid);
    }
    if eligible.is_empty() {
        return;
    }
    let adaptive = laiath_engine_base::spec_decode::dflash2_adapt::parse_adaptive(
        std::env::var("LAIATH_DFLASH2_ADAPTIVE").ok().as_deref(),
    )
    .unwrap_or(true);
    // SAFETY: the driver thread is the sole consumer of `dflash2_scratch`.
    let Some(pool) = (unsafe {
        let state_ptr = Arc::as_ptr(state) as *mut EngineState;
        (*state_ptr).dflash2_scratch.as_mut()
    }) else {
        for &r in &eligible {
            to_complete.push(r);
        }
        return;
    };
    let round_slots = pool.round_slots().max(1);
    let max_w = draft.block_size;
    let mut device_fault = false;
    for group in eligible.chunks(round_slots) {
        if device_fault {
            for &r in group {
                to_complete.push(r);
            }
            continue;
        }
        let scratch_indices: Vec<usize> =
            group.iter().map(|r| slots[r].dflash2_scratch_handle.expect("checked above")).collect();
        let (mut ctxs, round) = pool.split_many_mut(&scratch_indices);

        // Widths: each session's own pick, cut by the max_tokens tail and the context room.
        let mut widths: Vec<usize> = Vec::with_capacity(group.len());
        for r in group {
            let slot = slots.get_mut(r).expect("checked above");
            let (start, cap_idx) = {
                let ds = slot.dflash2_state.as_ref().expect("checked above");
                (ds.start, (ds.prompt_len + ds.max_new_tokens).saturating_sub(1))
            };
            let room = slot.session.max_context.saturating_sub(slot.session.pos);
            let d = slot.df2b.as_mut().expect("checked above");
            let sw = d.width.as_mut().expect("checked above");
            let pick = if adaptive { round.ctl.pick_slot(sw, max_w) } else { max_w };
            let vw = effective_verify_width(weights.config.arch_tag(), true, max_w, None, Some(pick)).unwrap_or(max_w);
            let (w, clamped) = q4m_df2_width(vw, cap_idx.saturating_sub(start), room);
            d.clamped = clamped;
            widths.push(w);
        }

        let mut session_scratches: Vec<DFlash2SessionScratch> = Vec::with_capacity(group.len());
        for r in group {
            let thc_gpu = slots.get_mut(r).and_then(|s| s.dflash2_thc_gpu.take()).expect("checked above");
            session_scratches.push(DFlash2SessionScratch { thc_gpu });
        }
        let mut dstate_raw: Vec<*mut DFlash2SlotState> = Vec::with_capacity(group.len());
        for r in group {
            dstate_raw.push(slots.get_mut(r).and_then(|s| s.dflash2_state.as_mut()).expect("checked above") as *mut _);
        }
        // SAFETY: N distinct `HashMap` entries' disjoint fields (the convention of `step_dflash2_draft`).
        let mut dstate_refs: Vec<&mut DFlash2SlotState> = dstate_raw.iter().map(|p| unsafe { &mut **p }).collect();
        let sc_refs: Vec<&DFlash2SessionScratch> = session_scratches.iter().collect();
        let result = dflash2_draft_step_batched_widths(
            draft, weights, &rctx, &sc_refs, shared_scratch, &mut ctxs, round, gpu, &mut dstate_refs, Some(&widths),
        );
        drop(dstate_refs);
        for (r, sc) in group.iter().zip(session_scratches) {
            if let Some(slot) = slots.get_mut(r) {
                slot.dflash2_thc_gpu = Some(sc.thc_gpu);
            }
        }
        match result {
            Ok(()) => {
                // C-S2-TIER: the batched draft attention ran (rc 0), and its head when some session drafted a row.
                df2b_tier_fast("q4m_df2b_draft_attn", "bf16");
                if widths.iter().any(|&w| w >= 2) {
                    df2b_tier_fast("q4m_df2b_draft_head", "q8_0");
                }
                let mut sched = state.scheduler.lock().expect("scheduler poisoned");
                for &r in group {
                    sched.on_spec_draft_complete(r);
                }
            }
            Err(e) => {
                let round_no = ROUND_NO.fetch_add(1, Ordering::Relaxed) + 1;
                let rows: Vec<Row> =
                    group.iter().filter_map(|r| slots.get_mut(r).map(|s| Row { rid: *r, p: s as *mut RequestSlot })).collect();
                let err = Df2Err::new("draft", &e);
                device_fault = err.fault;
                // A device fault recovers once, in `fail_all` (no queue drain on the faulted device; the later
                // groups are only finished, no GPU work); any other error drains the queue there.
                fail_all(state, &rows, round_no, &err, to_complete);
            }
        }
    }
    let elapsed_ms = (t_step.elapsed().as_micros() as u64 / 1000) as u32;
    for r in &eligible {
        if let Some(s) = slots.get_mut(r) {
            s.m5_draft_ms_total = s.m5_draft_ms_total.saturating_add(elapsed_ms);
        }
    }
}

#[cfg(test)]
mod df2b_tests {
    use super::*;
    use laiath_engine_base::spec_decode::dflash2_adapt::Tune;

    const STOP: u32 = 4242;
    const EOS: u32 = 4243;

    /// R12 (C-S2-ROUTE): the route predicate table. Greedy plain requests take `df2_batch`; each unsupported feature
    /// and a missing slot names its AR reason. Positive control: the same table through a predicate that ignores the
    /// feature flags would route everything to `df2_batch`.
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn df2_route_reason() {
        let ok = RouteIn {
            greedy: true,
            logprobs: false,
            stop_strings: false,
            eos_mask_min: 0,
            needs_grammar: false,
            disable_mtp: false,
            n_images: 0,
            engine: true,
            free_slot: true,
        };
        assert_eq!(super::df2_route_reason(&ok), None, "a greedy plain request takes df2_batch");
        let table: Vec<(RouteIn, &str)> = vec![
            (RouteIn { greedy: false, ..ok }, "sampling"),
            (RouteIn { logprobs: true, ..ok }, "logprobs"),
            (RouteIn { stop_strings: true, ..ok }, "stop_strings"),
            (RouteIn { eos_mask_min: 3, ..ok }, "eos_mask"),
            (RouteIn { needs_grammar: true, ..ok }, "grammar"),
            (RouteIn { disable_mtp: true, ..ok }, "disable_mtp"),
            (RouteIn { n_images: 1, ..ok }, "images"),
            (RouteIn { engine: false, ..ok }, "no_engine"),
            (RouteIn { free_slot: false, ..ok }, "pool_full"),
        ];
        for (i, want) in &table {
            assert_eq!(super::df2_route_reason(i), Some(*want), "{i:?}");
        }
        // Precedence: a sampled request with no free slot names the feature, not the pool.
        assert_eq!(super::df2_route_reason(&RouteIn { greedy: false, free_slot: false, ..ok }), Some("sampling"));
        assert_eq!(super::df2_route_reason(&RouteIn { needs_grammar: true, greedy: false, ..ok }), Some("grammar"));
        // Control: every non-ok row of the table differs from the ok row's answer.
        assert!(table.iter().all(|(i, _)| super::df2_route_reason(i) != super::df2_route_reason(&ok)));
    }

    /// A drafted `ReadyToVerify` slot: prompt of `prompt_len` tokens, first token at index `prompt_len`, block `[anchor,
    /// d1, d2, d3]` whose drafts the fake forward accepts in full.
    fn drafted(prompt_len: usize, max_new: usize) -> DFlash2SlotState {
        let mut out = vec![7u32; prompt_len];
        out.push(100); // first generated token = anchor
        DFlash2SlotState {
            scratch_index: 0,
            phase: DFlash2Phase::ReadyToVerify,
            chosen: vec![101, 102, 103],
            block_ids_final: vec![100, 101, 102, 103],
            pos_start: 0,
            ctx_len: 0,
            output_ids: out,
            start: prompt_len,
            rounds: 1,
            acceptance_lengths: Vec::new(),
            stop_hit: None,
            max_new_tokens: max_new,
            max_length: prompt_len + max_new,
            prompt_len,
            stop_token_ids: vec![STOP, EOS],
            windowed_thc: true,
            snap_host_chain: Vec::new(),
            snap_host_chain_pending: None,
        }
    }

    /// Re-draft a slot the way the draft step does: `[anchor, 3 drafts]` from the last committed token.
    fn redraft(ds: &mut DFlash2SlotState) {
        let a = ds.output_ids[ds.start];
        ds.block_ids_final = vec![a, a + 1, a + 2, a + 3];
        ds.chosen = vec![a + 1, a + 2, a + 3];
        ds.phase = DFlash2Phase::ReadyToVerify;
    }

    struct FakeFwd {
        fail_on_verify: Option<usize>,
        verify_calls: usize,
        commit_calls: usize,
    }

    impl Df2Fwd for FakeFwd {
        fn verify(&mut self, ids: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<u32>>> {
            self.verify_calls += 1;
            if self.fail_on_verify == Some(self.verify_calls) {
                anyhow::bail!("injected forward failure rc=-3");
            }
            // Full accept: the argmax after row t is the draft of row t + 1, the bonus token follows the last row.
            Ok(ids.iter().map(|v| (1..=v.len()).map(|t| if t < v.len() { v[t] } else { 900 }).collect()).collect())
        }

        fn commit(&mut self, keeps: &[(usize, usize)]) -> anyhow::Result<()> {
            self.commit_calls += 1;
            anyhow::ensure!(keeps.iter().all(|&(a, k)| k == a + 1), "keep != accept_len + 1");
            Ok(())
        }
    }

    /// R8 (RT-S2-14, C-S2-ERR): an injected forward `Err` in round k fails the whole round at once (one verify call,
    /// no commit, no retry) with the detail on every session; a new session then runs round k + 1 on the freed slots
    /// and gets `Ok`. There is no product fault knob: the fault is the fake forward's.
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn q4m_df2_round_err_all() {
        let mut ctl = WidthCtl::new(3, Tune::default());
        let mut fwd = FakeFwd { fail_on_verify: Some(2), verify_calls: 0, commit_calls: 0 };
        let (mut a, mut b) = (drafted(10, 64), drafted(20, 64));
        let (mut wa, mut wb) = (ctl.begin_slot(8), ctl.begin_slot(8));
        // Round 1: Ok, both sessions accept in full (4 tokens each).
        {
            let mut sess = [VSess { ds: &mut a, width: &mut wa }, VSess { ds: &mut b, width: &mut wb }];
            let o = verify_core(&mut sess, &mut fwd, &mut ctl).ok().expect("round 1 is Ok");
            assert!(o.iter().all(|x| x.emitted.len() == 4 && x.end.is_none() && x.accept_len == 3), "{o:?}");
        }
        assert_eq!((fwd.verify_calls, fwd.commit_calls), (1, 1));
        redraft(&mut a);
        redraft(&mut b);
        // Round 2: the injected Err.
        let err = {
            let mut sess = [VSess { ds: &mut a, width: &mut wa }, VSess { ds: &mut b, width: &mut wb }];
            verify_core(&mut sess, &mut fwd, &mut ctl).err().expect("round 2 fails")
        };
        assert_eq!(err.op, "verify");
        assert!(err.detail.contains("rc=-3"), "{}", err.detail);
        assert_eq!((fwd.verify_calls, fwd.commit_calls), (2, 1), "no second forward call, no commit after the Err");
        let failed = fail_round(&[11u64, 12u64], err.op, &err.detail);
        assert_eq!(failed.len(), 2, "every session of the round is finished");
        assert!(failed.iter().all(|(_, d)| d.starts_with("q4m_df2 verify: ") && d.contains("rc=-3")), "{failed:?}");
        // Round 3: a new session (fresh state, the freed slot) runs and gets Ok; one more verify call, one commit.
        let mut c = drafted(5, 64);
        let mut wc = ctl.begin_slot(8);
        let o = {
            let mut sess = [VSess { ds: &mut c, width: &mut wc }];
            verify_core(&mut sess, &mut fwd, &mut ctl).ok().expect("round k+1 is Ok")
        };
        assert_eq!(o[0].emitted, vec![101, 102, 103, 900]);
        assert_eq!((fwd.verify_calls, fwd.commit_calls), (3, 2));
        // Control: without the injected fault the same two sessions would not have failed.
        let mut ok_fwd = FakeFwd { fail_on_verify: None, verify_calls: 0, commit_calls: 0 };
        let (mut a2, mut b2) = (drafted(10, 64), drafted(20, 64));
        let mut sess = [VSess { ds: &mut a2, width: &mut wa }, VSess { ds: &mut b2, width: &mut wb }];
        assert!(verify_core(&mut sess, &mut ok_fwd, &mut ctl).is_ok());
    }

    /// R11: the stop / EOS / max_tokens cut. Positive control: with a predicate that never matches, the same round
    /// keeps every token (the cut is what shortens it).
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn q4m_df2_stop_cut() {
        let is_stop = |t: u32| t == STOP || t == EOS;
        // A stop id mid-run: kept through the stop id, finish Stop.
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6, STOP, 8, 9], &is_stop, 10), (3, Some(Cut::Stop)));
        // EOS mid-run.
        assert_eq!(super::q4m_df2_stop_cut(&[5, EOS, 7], &is_stop, 10), (2, Some(Cut::Stop)));
        // max_tokens mid-run: cut at the budget, finish Length.
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6, 7, 8, 9], &is_stop, 3), (3, Some(Cut::Length)));
        // A stop id past the budget is dropped with the rest: Length.
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6, STOP], &is_stop, 2), (2, Some(Cut::Length)));
        // A stop id exactly at the budget wins.
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6, STOP], &is_stop, 3), (3, Some(Cut::Stop)));
        // The budget reached exactly with the last token of the round.
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6, 7], &is_stop, 3), (3, Some(Cut::Length)));
        // Nothing to cut: the session continues.
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6], &is_stop, 5), (2, None));
        // Control: no stop predicate and a large budget keep the whole round (so the cases above were cut by the rule).
        assert_eq!(super::q4m_df2_stop_cut(&[5, 6, STOP, 8, 9], &|_| false, 10), (5, None));
        // Tail width clamp (feeds `clamped=`): a pick of 8 with 3 tokens left verifies 3 rows; none clamped otherwise.
        assert_eq!(q4m_df2_width(8, 3, 100), (3, true));
        assert_eq!(q4m_df2_width(5, 40, 100), (5, false));
        assert_eq!(q4m_df2_width(8, 0, 100), (1, true));
        assert_eq!(q4m_df2_width(8, 40, 2), (2, false));
    }
}
