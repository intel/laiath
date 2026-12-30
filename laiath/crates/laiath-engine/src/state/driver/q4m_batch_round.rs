// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Round driver of the concurrent Qwen4Moe batch engine (plan C-ROUND / C-REFUSE / C-LINES, WP-S1q8; D13-D17, D23,
//! D24, D28, D29).
//!
//! A child module of `state.rs` `mod driver`, so the driver's private `RequestSlot`, `Q4mSlot`, `emit_token_text`,
//! `take_forced_think_close` and `q4m_line` are reachable through `super::`.
//!
//! One scheduler tick = one call of [`step`] over every batch-eligible Qwen4Moe session: MTP slots (`ReadyToDraft`)
//! and greedy AR rows (n_s = 1). The tick is
//!   1. newcomers only (a slot seeded after its prefill, no drafts yet): K batched draft steps from the prefill tail
//!      row (`draft_phase`), at most `K_MAX` calls of `draft_qwen4moe_batch`;
//!   2. ONE `verify_qwen4moe_batch` over all rows of all sessions (`[pending, drafts..]`, AR rows `[input]`);
//!   3. per-session accept (`accept_round`, the solo stop rule; a sampled session first draws its targets on the GPU
//!      from its logits rows), emit through `emit_token_text`, the scheduler callback, then ONE `commit_many` for
//!      every session;
//!   4. the K batched draft steps of every continuing session for the NEXT verify (`draft_phase`), plus the
//!      decode-end head-row flush of the sessions that just finished (their rows ride step 1 of the same call).
//!
//! Step 4 runs right after the verify, in the same tick, because the h rows it reads live in the shared stream
//! scratch (`Q4mHcSrc::Batch`) that a prefill chunk of a joining session (the hook, later in the same tick) overwrites;
//! the drafts it produces are plain tokens kept on the slot. A session's draft steps therefore precede its verify,
//! as in the solo loop, and every session sees K_eff,s draft calls per verify.
//!
//! No loop in this file encloses a call of `verify_qwen4moe_batch` or `draft_qwen4moe_batch` (DA-1): the verify is
//! called once, the draft call sits in [`draft_step`], which `draft_phase` calls from `K_MAX` explicit guarded sites.
//! No serial alternative exists: an `Err` from any forward finishes every session of the round with Error
//! (`[q4m_batch] error ...`), never a per-session retry (C-REFUSE).

use std::sync::atomic::AtomicU32;

use laiath_engine_base::model::forward::qwen4moe_batch::{verify_qwen4moe_batch, Q4mVerifyEntry};
use laiath_engine_base::model::forward::qwen4moe_mtp_batch::{draft_qwen4moe_batch, Q4mDraftEntry};
use laiath_engine_base::model::mtp_qwen4moe::{
    commit_many, Q4mBatch, Q4mCommitEntry, Q4mHcSrc, Q4mSessState, Q4M_BATCH_SESS_MAX,
};
use laiath_engine_base::model::mtp_qwen4moe_policy::{
    accept_round, draw_targets, prefix_hash, settle_keep, Finish, K_MAX,
};
use laiath_engine_base::spec_decode::dspark::DSparkSampling;
use laiath_engine_base::spec_decode::verify_rows::sampled_rows_device;

use super::*;

/// `draft_phase` has one guarded call site per chain step: it must cover every draft length.
const _: () = assert!(K_MAX == 4, "draft_phase unrolls the steps 1..=K_MAX");

/// Round counter (the `round=` of the error line) and the draft launch count of the last draft call of the engine
/// (the `draft_launches_*` of a request that never took a draft step, so the line stays constant across requests).
static ROUND_NO: AtomicU64 = AtomicU64::new(0);
static LAST_DRAFT_LAUNCHES: AtomicU32 = AtomicU32::new(0);

/// Counters of one request for the `[q4m_batch] done` line (C-LINES).
#[derive(Default)]
struct Stats {
    rounds: u32,
    drafted: u32,
    accepted: u32,
    min_sessions: u32,
    max_sessions: u32,
    launches_min: u32,
    launches_max: u32,
    ragged_rounds: u32,
    ple_union_issues: u32,
    verify_forwards_max: u32,
    draft_forwards_max: u32,
    verify_rows_max: u32,
    have_draft: bool,
    draft_launches_min: u32,
    draft_launches_max: u32,
}

/// Per-request round state kept in `Q4mSlot::rt`.
#[derive(Default)]
pub(super) struct Rt {
    /// Draft tokens produced for the next verify (empty for an AR row, or when K_eff = 0).
    drafts: Vec<u32>,
    /// The slot has had its first draft phase (newcomers are primed before their first verify).
    primed: bool,
    /// Draft calls this session took part in since its last verify (`draft_forwards_max`).
    draft_calls: u32,
    stats: Stats,
}

impl Rt {
    /// Rounds the request has run (`Stats.rounds`), read by the park log.
    pub(super) fn rounds(&self) -> u32 {
        self.stats.rounds
    }

    /// Draft tokens drafted and accepted so far (`Stats.drafted`, `Stats.accepted`), reported in the request outcome.
    pub(super) fn counts(&self) -> (u32, u32) {
        (self.stats.drafted, self.stats.accepted)
    }

    /// Draft tokens pending for the next verify (dropped at a park).
    pub(super) fn drafts_len(&self) -> usize {
        self.drafts.len()
    }
}

/// One session of the tick.
#[derive(Clone, Copy)]
struct Row {
    rid: ReqId,
    p: *mut RequestSlot,
    /// A greedy AR row (n_s = 1, no head).
    ar: bool,
    /// AR rows: the scheduler's input token.
    input: u32,
}

/// The three disjoint parts of a round session.
///
/// # Safety
/// `p` points into the driver's `slots` map, which does not grow or shrink during the tick; every row of the tick has a
/// distinct request id; `gpu_cache` and `q4m` were checked to be `Some` when the row was collected.
unsafe fn parts<'a>(p: *mut RequestSlot) -> (&'a mut Session, &'a mut GpuSessionCache, &'a mut Q4mSessState) {
    let s = unsafe { &mut *p };
    let gc = s.gpu_cache.as_mut().expect("q4m round: gpu_cache checked at collection");
    let st = &mut s.q4m.as_mut().expect("q4m round: q4m checked at collection").st;
    (&mut s.session, gc, st)
}

fn slot_of<'a>(r: &Row) -> &'a mut RequestSlot {
    // SAFETY: see `parts`.
    unsafe { &mut *r.p }
}

fn rt_of<'a>(r: &Row) -> &'a mut Rt {
    &mut slot_of(r).q4m.as_mut().expect("q4m round: q4m checked at collection").rt
}

/// Draft length of one round: `min(K, room - 1, budget - 1)` (C-REFUSE 3; the solo `run_rounds` rule).
fn k_eff_of(k: usize, room: usize, budget: usize) -> usize {
    k.min(room.saturating_sub(1)).min(budget.saturating_sub(1))
}

/// Shared inputs of the forwards of one tick.
struct Env<'a> {
    state: &'a Arc<EngineState>,
    head: Option<&'a laiath_engine_base::model::arch::qwen4moe_mtp::Qwen4MoeMtpHead>,
    batch: &'a mut Q4mBatch,
    /// SSD PLE prefetcher + params when a warm is useful (async SSD source), as `GpuSpec::warm_target`.
    warm: Option<(&'a laiath_engine_base::model::arch::qwen4moe_ple::PlePrefetcher, &'a laiath_engine_base::model::arch::qwen4moe_ple::PleParams)>,
}

/// One member of a draft phase.
struct Dm {
    /// Index into the tick's rows.
    ri: usize,
    /// Step-1 input tokens (catch-up rows, or the pending token of a newcomer).
    toks: Vec<u32>,
    /// Head position of `toks[0]`.
    pos0: usize,
    /// Draft tokens wanted (K_eff); 0 = step 1 only (catch-up / flush, its argmax is unused).
    depth: usize,
    /// A finishing session writing its decode-end head rows (no draft is kept, no stats).
    flush: bool,
    /// PLE history the next draft token follows (advisory warm only).
    hist: Vec<u32>,
}

fn push_keep(h: &mut Vec<u32>, t: u32, keep: usize) {
    h.push(t);
    if h.len() > keep {
        let d = h.len() - keep;
        h.drain(..d);
    }
}

/// Warm the PLE rows of `toks[i]` (one id set per member) with ONE `warm_union`, then extend each history.
fn warm_tokens(env: &Env<'_>, dms: &mut [Dm], idx: &[usize], toks: &[u32]) {
    let Some((pf, pp)) = env.warm else { return };
    let keep = pp.ngram_size.saturating_sub(1);
    let mut sets: Vec<Vec<[i32; laiath_engine_base::model::arch::qwen4moe_ple::PLE_N_HEADS]>> = Vec::with_capacity(idx.len());
    for (j, &i) in idx.iter().enumerate() {
        let mut h = dms[i].hist.clone();
        h.push(toks[j]);
        sets.push(vec![laiath_engine_base::model::arch::qwen4moe_ple::ple_row_ids(&h, pp)]);
        push_keep(&mut dms[i].hist, toks[j], keep);
    }
    pf.warm_union(&sets);
}

/// One batched draft call (step `step` of the phase) over the members that take part in it: every member at step 1,
/// the members with `depth >= step` at a chain step. The only call site of `draft_qwen4moe_batch` (not in a loop).
fn draft_step(env: &mut Env<'_>, rows: &[Row], dms: &mut [Dm], step: usize) -> anyhow::Result<()> {
    let head = env.head.ok_or_else(|| anyhow::anyhow!("no MTP head loaded"))?;
    let act: Vec<usize> = (0..dms.len()).filter(|&i| step == 1 || dms[i].depth >= step).collect();
    let toks: Vec<Vec<u32>> = act
        .iter()
        .map(|&i| {
            if step == 1 {
                dms[i].toks.clone()
            } else {
                vec![*rt_of(&rows[dms[i].ri]).drafts.last().expect("a chain step follows a draft token")]
            }
        })
        .collect();
    if step == 1 {
        // The pending token's rows are the first of the coming verify.
        let wi: Vec<usize> = act.iter().copied().filter(|&i| !dms[i].flush).collect();
        let wt: Vec<u32> = wi.iter().map(|&i| *dms[i].toks.last().expect("a draft member has input tokens")).collect();
        warm_tokens(env, dms, &wi, &wt);
    }
    let out = {
        let mut entries: Vec<Q4mDraftEntry<'_>> = Vec::with_capacity(act.len());
        for (j, &i) in act.iter().enumerate() {
            // SAFETY: see `parts`.
            let (_, gc, st) = unsafe { parts(rows[dms[i].ri].p) };
            let pos0 = if step == 1 { dms[i].pos0 } else { dms[i].pos0 + dms[i].toks.len() + (step - 2) };
            entries.push(Q4mDraftEntry { gc, st, toks: &toks[j], pos0 });
        }
        draft_qwen4moe_batch(&env.state.weights, head, &env.state.gpu, &mut entries, &mut env.batch.shared)?
    };
    anyhow::ensure!(out.argmax.len() == act.len(), "batch draft returned {} argmax for {} sessions", out.argmax.len(), act.len());
    LAST_DRAFT_LAUNCHES.store(out.launches, Ordering::Relaxed);
    let mut wi: Vec<usize> = Vec::new();
    let mut wt: Vec<u32> = Vec::new();
    for (j, &i) in act.iter().enumerate() {
        if dms[i].flush {
            continue;
        }
        let rt = rt_of(&rows[dms[i].ri]);
        rt.draft_calls += 1;
        let s = &mut rt.stats;
        if s.have_draft {
            s.draft_launches_min = s.draft_launches_min.min(out.launches);
            s.draft_launches_max = s.draft_launches_max.max(out.launches);
        } else {
            s.have_draft = true;
            s.draft_launches_min = out.launches;
            s.draft_launches_max = out.launches;
        }
        if dms[i].depth >= step {
            rt.drafts.push(out.argmax[j]);
            wi.push(i);
            wt.push(out.argmax[j]);
        }
    }
    warm_tokens(env, dms, &wi, &wt);
    Ok(())
}

/// The K batched draft steps of the members (step 1 for all, then the chain steps of the members that still want
/// tokens): `draft_step` from `K_MAX` explicit guarded sites, never from a loop.
fn draft_phase(env: &mut Env<'_>, rows: &[Row], dms: &mut [Dm]) -> anyhow::Result<()> {
    anyhow::ensure!(!dms.is_empty(), "draft phase without members");
    draft_step(env, rows, dms, 1)?;
    let dmax = dms.iter().map(|d| d.depth).max().unwrap_or(0);
    if dmax >= 2 {
        draft_step(env, rows, dms, 2)?;
    }
    if dmax >= 3 {
        draft_step(env, rows, dms, 3)?;
    }
    if dmax >= 4 {
        draft_step(env, rows, dms, 4)?;
    }
    Ok(())
}

/// C-REFUSE (2): a forward error finishes every session of the round with Error; no retry, no per-session path.
fn fail_all(rows: &[Row], round: u64, op: &str, e: &anyhow::Error, to_complete: &mut Vec<ReqId>) {
    let msg = format!("{e:#}");
    let rc = msg
        .split("rc=")
        .nth(1)
        .map(|t| t.chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect::<String>())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "na".to_string());
    q4m_line(&format!("[q4m_batch] error round={round} op={op} rc={rc} sessions={}", rows.len()));
    tracing::error!("[q4m_batch] round {round} {op} failed: {msg}");
    for r in rows {
        let s = slot_of(r);
        s.finish_reason = RFinishReasonVariant::Error;
        s.error_detail = Some(decode_error_detail(&format!("q4m_batch {op}"), e));
        to_complete.push(r.rid);
    }
}

/// The per-request `[q4m_batch] done` line (C-LINES; `req=` is the lineage request id when the client sent one).
fn done_line(rid: ReqId, lineage: &str, st: &Stats) -> String {
    let (dmin, dmax) = if st.have_draft {
        (st.draft_launches_min, st.draft_launches_max)
    } else {
        let l = LAST_DRAFT_LAUNCHES.load(Ordering::Relaxed);
        (l, l)
    };
    let req = if lineage.is_empty() { rid.to_string() } else { lineage.to_string() };
    format!(
        "[q4m_batch] done req={req} rounds={} drafted={} accepted={} min_sessions={} max_sessions={} launches_min={} \
         launches_max={} ragged_rounds={} ple_union_issues={} verify_forwards_max={} draft_forwards_max={} \
         verify_rows_max={} draft_launches_min={dmin} draft_launches_max={dmax}",
        st.rounds, st.drafted, st.accepted, st.min_sessions, st.max_sessions, st.launches_min, st.launches_max,
        st.ragged_rounds, st.ple_union_issues, st.verify_forwards_max, st.draft_forwards_max, st.verify_rows_max,
    )
}

/// Outcome of one session in the accept / emit step.
struct Res {
    /// First batch row of the session (`sess_row0`).
    row0: usize,
    /// Accepted drafts and ids kept in the trunk.
    a: usize,
    keep: usize,
    finished: bool,
    reason: RFinishReasonVariant,
}

/// One round over the batch-eligible Qwen4Moe sessions of this tick. `mtp_ids` are the slots in `ReadyToDraft`
/// (`SpecDraft` actions), `ar_rows` the greedy AR rows of the decode batch with their input tokens. Finished sessions
/// are pushed to `to_complete` with their finish reason; the scheduler callbacks are made here.
pub(super) fn step(
    state: &Arc<EngineState>,
    slots: &mut HashMap<ReqId, RequestSlot>,
    mtp_ids: &[ReqId],
    ar_rows: &[(ReqId, u32)],
    to_complete: &mut Vec<ReqId>,
) -> Option<ReqId> {
    let t_step = Instant::now();
    // SAFETY: the driver thread is the sole consumer of `q4m_batch` (same invariant as `q4m_mtp`).
    let Some(batch) = (unsafe {
        let state_ptr = Arc::as_ptr(state) as *mut EngineState;
        (*state_ptr).q4m_batch.as_mut()
    }) else {
        for &rid in mtp_ids.iter().chain(ar_rows.iter().map(|(r, _)| r)) {
            if let Some(s) = slots.get_mut(&rid) {
                s.finish_reason = RFinishReasonVariant::Error;
                s.error_detail = Some("q4m_batch: no batch engine".to_string());
                to_complete.push(rid);
            }
        }
        return None;
    };
    let weights = &state.weights;
    let tok = &state.tokenizer;
    let is_stop = |t: u32| tok.is_stop_token(t) || tok.is_eos_like(t);

    // ---- collect the rows of the tick ----
    let mut rows: Vec<Row> = Vec::new();
    let cand = mtp_ids.iter().map(|&r| (r, false, 0u32)).chain(ar_rows.iter().map(|&(r, t)| (r, true, t)));
    for (rid, ar, input) in cand {
        let Some(slot) = slots.get_mut(&rid) else { continue };
        if slot.cancel.load(Ordering::Acquire) {
            slot.finish_reason = RFinishReasonVariant::Cancelled;
            to_complete.push(rid);
            continue;
        }
        if slot.gpu_cache.is_none() || slot.q4m.is_none() {
            slot.finish_reason = RFinishReasonVariant::Error;
            slot.error_detail = Some("q4m_batch: session has no cache or no batch state".to_string());
            to_complete.push(rid);
            continue;
        }
        if rows.len() == Q4M_BATCH_SESS_MAX {
            // More sessions than one launch takes (never with the boot gate): the rest run next tick.
            break;
        }
        rows.push(Row { rid, p: slot as *mut RequestSlot, ar, input });
    }
    // Budget left after the tokens already generated (the first token counts).
    let budgets: Vec<usize> = {
        let sched = state.scheduler.lock().expect("scheduler poisoned");
        rows.iter()
            .map(|r| {
                sched
                    .get_request(r.rid)
                    .map(|q| q.max_new_tokens.saturating_sub(q.generated_tokens.len()))
                    .unwrap_or(0)
            })
            .collect()
    };
    // A session with no room or no budget ends Length without a forward (the solo loop's top-of-loop rule).
    let mut live: Vec<(Row, usize)> = Vec::with_capacity(rows.len());
    for (r, &b) in rows.iter().zip(budgets.iter()) {
        let s = slot_of(r);
        let room = s.session.max_context.saturating_sub(s.session.pos);
        if b == 0 || room == 0 {
            s.finish_reason = RFinishReasonVariant::Length;
            to_complete.push(r.rid);
        } else {
            live.push((*r, b));
        }
    }
    if live.is_empty() {
        return None;
    }
    let rows: Vec<Row> = live.iter().map(|(r, _)| *r).collect();
    let budgets: Vec<usize> = live.iter().map(|(_, b)| *b).collect();
    let round_no = ROUND_NO.fetch_add(1, Ordering::Relaxed) + 1;
    let head = weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref());
    let warm = weights
        .qwen4moe
        .as_ref()
        .and_then(|g| g.ple_prefetch.as_ref().filter(|p| p.is_async() && p.is_ssd()).map(|p| (p, &g.ple_params)));
    let ple_union = weights.qwen4moe.as_ref().is_some_and(|g| g.ple_prefetch.as_ref().is_some_and(|p| p.is_async()));
    let mut env = Env { state, head, batch, warm };

    let new_dm = |i: usize, rows: &[Row], budget: usize| -> Dm {
        let k = slot_of(&rows[i]).q4m.as_ref().map_or(0, |q| q.k);
        // SAFETY: see `parts`.
        let (session, _, st) = unsafe { parts(rows[i].p) };
        let room = session.max_context.saturating_sub(session.pos);
        Dm {
            ri: i,
            toks: vec![st.pending],
            pos0: session.pos,
            depth: k_eff_of(k, room, budget),
            flush: false,
            hist: session.ple_history.clone(),
        }
    };

    // ---- 1. newcomers: their first K draft steps (from the prefill tail row) ----
    let newcomers: Vec<usize> = (0..rows.len()).filter(|&i| !rows[i].ar && !rt_of(&rows[i]).primed).collect();
    if !newcomers.is_empty() {
        let mut dms: Vec<Dm> = Vec::with_capacity(newcomers.len());
        for &i in &newcomers {
            rt_of(&rows[i]).drafts.clear();
            dms.push(new_dm(i, &rows, budgets[i]));
        }
        if let Err(e) = draft_phase(&mut env, &rows, &mut dms) {
            fail_all(&rows, round_no, "draft", &e, to_complete);
            return None;
        }
        for &i in &newcomers {
            rt_of(&rows[i]).primed = true;
        }
    }

    // ---- 2. ONE batched verify over all rows of all sessions ----
    let ids: Vec<Vec<u32>> = rows
        .iter()
        .map(|r| {
            if r.ar {
                vec![r.input]
            } else {
                // SAFETY: see `parts`.
                let pending = unsafe { parts(r.p).2.pending };
                let mut v = Vec::with_capacity(1 + rt_of(r).drafts.len());
                v.push(pending);
                v.extend_from_slice(&rt_of(r).drafts);
                v
            }
        })
        .collect();
    for (r, v) in rows.iter().zip(ids.iter()) {
        // SAFETY: see `parts`.
        let (session, gc, _) = unsafe { parts(r.p) };
        if let Err(e) = gc.ensure_paged_block_capacity_self(session.pos + v.len() - 1) {
            // V: with priority scheduling a pool-exhausted growth parks a victim instead of ending the round
            // (nothing of this round was mutated: the drafts stay primed, the inputs are rebuilt next tick).
            if let Some(victim) = kv_decode_victim(state, r.rid, "q4m_batch", &e) {
                slot_of(r).kv_hold = true;
                return Some(victim);
            }
            fail_all(&rows, round_no, "kv_capacity", &e, to_complete);
            return None;
        }
    }
    // The sampler of each sampled MTP row (an AR row of this engine is greedy only). A round without one writes no
    // logits rows.
    let samps: Vec<Option<DSparkSampling>> = rows
        .iter()
        .map(|r| if r.ar { None } else { slot_spec_sampling(state, slot_of(r)).filter(|s| s.params.is_some()) })
        .collect();
    let want_logits = samps.iter().any(Option::is_some);
    let vout = {
        let mut entries: Vec<Q4mVerifyEntry<'_>> = Vec::with_capacity(rows.len());
        for (i, r) in rows.iter().enumerate() {
            // SAFETY: see `parts`.
            let (session, gc, st) = unsafe { parts(r.p) };
            entries.push(Q4mVerifyEntry { session, gc, st, ids: &ids[i] });
        }
        verify_qwen4moe_batch(weights, &state.gpu, &mut entries, &mut env.batch.shared, want_logits)
    };
    let vout = match vout {
        Ok(o) => o,
        Err(e) => {
            fail_all(&rows, round_no, "verify", &e, to_complete);
            return None;
        }
    };

    // ---- 2b. every sampled session draws from its own logits rows on the device, before anything of the round is
    // emitted or committed; `targets[i]` then stands for the argmax rows in the accept ----
    let mut targets: Vec<Option<Vec<u32>>> = Vec::with_capacity(rows.len());
    let mut draw_row0 = 0usize;
    for (i, (r, samp)) in rows.iter().zip(samps).enumerate() {
        let n_ids = ids[i].len();
        let drafts = &ids[i][1..];
        let drawn = samp.map(|mut samp| -> anyhow::Result<Vec<u32>> {
            let vocab = weights.vocab_size;
            let ptr = env.batch.shared.df2_logits_dev(draw_row0, n_ids, vocab)?;
            let s = slot_of(r);
            let (a, bonus, _) = sampled_rows_device(&state.gpu, ptr, vocab, drafts, &mut samp, &s.generated_history)?;
            slot_spec_sampling_put(s, samp);
            Ok(draw_targets(drafts, a, bonus))
        });
        match drawn.transpose() {
            Ok(t) => targets.push(t),
            Err(e) => {
                fail_all(&rows, round_no, "draw", &e, to_complete);
                return None;
            }
        }
        draw_row0 += n_ids;
    }

    // ---- 3. per-session accept / emit / scheduler callback ----
    let m = rows.len();
    let ragged = ids.iter().any(|v| v.len() != ids[0].len());
    let mut res: Vec<Res> = Vec::with_capacity(m);
    let mut row0 = 0usize;
    let mut total_emitted = 0u64;
    for (i, r) in rows.iter().enumerate() {
        let s = slot_of(r);
        let n_ids = ids[i].len();
        let drafts = &ids[i][1..];
        let rr = accept_round(drafts, targets[i].as_deref().unwrap_or(&vout.argmax[i]), budgets[i], &is_stop);
        let a = rr.n_accepted;
        let mut emit = rr.emit.clone();
        let mut fin = rr.finish;
        let mut keep = match fin {
            Some(Finish::Stop) => settle_keep(n_ids, a, emit.len() - 1, true),
            Some(Finish::Length) => settle_keep(n_ids, a, emit.len(), false),
            _ => a + 1,
        };
        keep = keep.clamp(1, n_ids);
        if fin.is_none() {
            // The bonus token is the only one of the round without KV: the forced `</think>` replaces it here.
            if let Some(t) = take_forced_think_close(s) {
                *emit.last_mut().expect("a round with no finish emits a + 1 tokens") = t;
            }
        }
        s.cb_decode_steps_total = s.cb_decode_steps_total.saturating_add(1);
        if n_ids >= 2 || m >= 2 {
            s.cb_batched_decode_steps = s.cb_batched_decode_steps.saturating_add(1);
        }
        for &t in &emit {
            s.generated_history.push(t);
            if !is_stop(t) {
                emit_token_text(tok, s, t);
            }
        }
        total_emitted += emit.len() as u64;
        let sched_done = {
            let mut sched = state.scheduler.lock().expect("scheduler poisoned");
            if r.ar {
                sched.on_decode_complete(r.rid, emit[0])
            } else {
                sched.on_spec_verify_complete(r.rid, &emit)
            }
        };
        let hit_stop = matches!(fin, Some(Finish::Stop)) || emit.last().is_some_and(|&t| is_stop(t));
        let mut finished = fin.is_some() || sched_done;
        if fin.is_none() && sched_done {
            fin = Some(if hit_stop { Finish::Stop } else { Finish::Length });
        }
        // The next verify needs `pos + 1` positions at least (the solo loop's `room == 0` end).
        let pos_after = s.session.pos - n_ids + keep;
        if !finished && pos_after >= s.session.max_context {
            finished = true;
            fin = Some(Finish::Length);
        }
        let reason = if matches!(fin, Some(Finish::Stop)) || hit_stop { RFinishReasonVariant::Stop } else { RFinishReasonVariant::Length };
        if !r.ar && !finished {
            // SAFETY: see `parts`.
            let (_, _, st) = unsafe { parts(r.p) };
            st.pending = *emit.last().expect("a continuing round emitted tokens");
        }
        let rt = rt_of(r);
        rt.drafts.clear();
        let stt = &mut rt.stats;
        stt.rounds += 1;
        stt.drafted += drafts.len() as u32;
        stt.accepted += a as u32;
        stt.min_sessions = if stt.rounds == 1 { m as u32 } else { stt.min_sessions.min(m as u32) };
        stt.max_sessions = stt.max_sessions.max(m as u32);
        if stt.rounds == 1 {
            stt.launches_min = vout.launches;
            stt.launches_max = vout.launches;
        } else {
            stt.launches_min = stt.launches_min.min(vout.launches);
            stt.launches_max = stt.launches_max.max(vout.launches);
        }
        stt.ragged_rounds += ragged as u32;
        stt.ple_union_issues += (ple_union && m >= 2) as u32;
        stt.verify_forwards_max = stt.verify_forwards_max.max(1);
        stt.draft_forwards_max = stt.draft_forwards_max.max(rt.draft_calls);
        stt.verify_rows_max = stt.verify_rows_max.max(vout.rows);
        rt.draft_calls = 0;
        res.push(Res { row0, a, keep, finished, reason });
        row0 += n_ids;
    }

    // ---- 3b. ONE batched commit of every session (accepted prefix only) ----
    let committed = {
        let mut ce: Vec<Q4mCommitEntry<'_>> = Vec::with_capacity(m);
        for (i, r) in rows.iter().enumerate() {
            // SAFETY: see `parts`.
            let (session, gc, st) = unsafe { parts(r.p) };
            ce.push(Q4mCommitEntry { session, gc, st, a: res[i].a, kept: res[i].keep });
        }
        commit_many(&mut ce, &mut env.batch.shared)
    };
    if let Err(e) = committed {
        fail_all(&rows, round_no, "commit", &e, to_complete);
        return None;
    }

    // ---- 3c. decode end of the finished MTP sessions (before the next forward overwrites the stream rows):
    // carry row h_{F-1}, GDN settle and the decode-end rung (the solo `decode_end` + `on_decode_end`) ----
    for (i, r) in rows.iter().enumerate() {
        if r.ar || !res[i].finished || !matches!(res[i].reason, RFinishReasonVariant::Stop | RFinishReasonVariant::Length) {
            continue;
        }
        let s = slot_of(r);
        let f = s.session.pos;
        let pn = s.prompt_len;
        let carry_puts = s.q4m.as_ref().is_some_and(|q| q.st.carry_puts);
        if carry_puts && f >= pn {
            let mut key: Vec<u32> = s.radix_insert_tokens.clone();
            key.extend_from_slice(&s.generated_history);
            key.truncate(f);
            match env.batch.shared.h_rows_host(res[i].row0 + res[i].keep - 1, 1) {
                Ok(row) => env.batch.shared.carry.put(prefix_hash(&key), f, row),
                Err(e) => tracing::warn!("[q4m_batch] carry row read failed: {e:#}"),
            }
        }
        let cap = s.q4m.as_ref().and_then(|q| q.capture_tree.clone().map(|t| (t, q.gdn_policy, q.k_eff)));
        // SAFETY: see `parts`.
        let (_, gc, st) = unsafe { parts(r.p) };
        if let Err(e) = st.row_snaps.settle(gc) {
            tracing::warn!("[q4m_batch] decode-end settle failed: {e:#}");
            continue;
        }
        if f > pn {
            if let Some((tree, policy, k_eff)) = cap {
                gc.capture_snapshot_at_chunk_end(f, pn, Some(&*tree), policy, Some(f), k_eff);
            }
        }
    }

    // ---- 4. the draft steps for the next verify of every continuing MTP session, and the decode-end head rows
    // of the sessions that just finished (rows of the verify just done; batch rows `row0 ..` of each session) ----
    let mut dms: Vec<Dm> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        if r.ar {
            continue;
        }
        let (k, opt_out) = slot_of(r).q4m.as_ref().map_or((0, true), |q| (q.k, q.opt_out));
        // SAFETY: see `parts`.
        let (session, _, st) = unsafe { parts(r.p) };
        let q = session.pos; // trunk positions after the commit; `pending` sits at position q
        let keep = res[i].keep;
        if res[i].finished {
            let ok = matches!(res[i].reason, RFinishReasonVariant::Stop | RFinishReasonVariant::Length);
            if ok && !opt_out && keep > 1 {
                // The head rows of the committed ids [1, keep): h rows 0..keep-1 of this verify, at head positions pre + 1 ..
                st.hc_src = Q4mHcSrc::Batch(res[i].row0);
                dms.push(Dm {
                    ri: i,
                    toks: st.last_ids[1..keep].to_vec(),
                    pos0: st.pre_pos + 1,
                    depth: 0,
                    flush: true,
                    hist: Vec::new(),
                });
            }
            continue;
        }
        let mut feed: Vec<u32> = st.last_ids[1..keep].to_vec();
        feed.push(st.pending);
        st.hc_src = Q4mHcSrc::Batch(res[i].row0);
        let budget_after = budgets[i].saturating_sub(res[i].a + 1);
        let room = session.max_context.saturating_sub(q);
        dms.push(Dm {
            ri: i,
            pos0: q + 1 - feed.len(),
            toks: feed,
            depth: k_eff_of(k, room, budget_after),
            flush: false,
            hist: session.ple_history.clone(),
        });
    }
    let mut round_err: Option<anyhow::Error> = None;
    if !dms.is_empty() {
        if let Err(e) = draft_phase(&mut env, &rows, &mut dms) {
            round_err = Some(e);
        }
    }
    if let Some(e) = round_err {
        fail_all(&rows, round_no, "draft", &e, to_complete);
        return None;
    }

    // ---- 5. finish: reasons, done lines, timing ----
    let dt_us = t_step.elapsed().as_micros() as u64;
    let sys_active_before = state.sys_decode_active_us.fetch_add(dt_us, Ordering::Relaxed);
    let sys_tokens_before = state.sys_decode_tokens.fetch_add(total_emitted, Ordering::Relaxed);
    for (i, r) in rows.iter().enumerate() {
        let s = slot_of(r);
        s.decode_active_us = s.decode_active_us.saturating_add(dt_us);
        if s.sys_decode_active_us_at_start.is_none() {
            s.sys_decode_active_us_at_start = Some(sys_active_before);
            s.sys_decode_tokens_at_start = Some(sys_tokens_before);
        }
        if res[i].finished {
            s.finish_reason = res[i].reason;
            if let Some(q) = s.q4m.as_ref() {
                q4m_line(&done_line(r.rid, &q.lineage, &q.rt.stats));
            }
            to_complete.push(r.rid);
        }
    }
    None
}
