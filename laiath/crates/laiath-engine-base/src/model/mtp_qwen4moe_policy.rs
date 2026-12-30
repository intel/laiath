// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B MTP speculative-decoding policy (S2 WP6: C-ACCEPT, C-ROUTE, C-LOOP host logic).
//!
//! Host only (no `sycl` cfg): the accept rule, the route predicate, the `LAIATH_Q4M_MTP_K` parser and the round loop
//! over a model trait, so stop / accept / budget behaviour is tested without a GPU. The GPU implementation of
//! [`Q4mSpecModel`] and `generate_mtp_qwen4moe` live in `mtp_qwen4moe.rs`.
//!
//! Stop handling: every emitted token goes through the caller's `is_stop` closure (the caller passes
//! `is_stop_token || is_eos_like`); this module never inspects a token id itself. A stop id is emitted (it is the
//! last token of the list) and nothing is emitted after it.

use super::config::ModelArch;
use super::eos_mask::{apply_stop_mask, masked_stop_ids};
use crate::spec_decode::request_kind::request_kind_ar_reason;
use laiath_sampling::{sample_row, SamplingParams};

/// Why a request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop id was emitted.
    Stop,
    /// The new-token budget (or the context) is used up.
    Length,
    /// `on_token` returned false.
    Cancel,
}

impl Finish {
    /// The `finish=<..>` word of the `[q4m_mtp] done` line (C-TRACE).
    pub fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::Cancel => "cancel",
        }
    }
}

/// Outcome of one accept step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Round {
    /// Tokens to emit, in order: accepted drafts then the bonus, cut at the first stop id and at the budget.
    pub emit: Vec<u32>,
    /// Leading drafts that equalled the verify argmax (before any stop / budget cut).
    pub n_accepted: usize,
    /// `Some` when the request ends with this round.
    pub finish: Option<Finish>,
}

/// C-ACCEPT. `argmax[i]` is the greedy next token after verify row `i` (row 0 = the pending token), so
/// `argmax.len() == drafts.len() + 1`; draft `d_{i+1}` is accepted while it equals `argmax[i]`. Emits `d_1..d_a`
/// then the bonus `argmax[a]`; the first stop id ends the list and is its last element; at most `budget` tokens.
pub fn accept_round(drafts: &[u32], argmax: &[u32], budget: usize, is_stop: &dyn Fn(u32) -> bool) -> Round {
    assert!(argmax.len() == drafts.len() + 1, "accept_round: {} drafts need {} argmax rows, got {}", drafts.len(), drafts.len() + 1, argmax.len());
    let a = drafts.iter().zip(argmax).take_while(|(d, y)| d == y).count();
    let mut emit = Vec::with_capacity(a + 1);
    let mut finish = None;
    if budget == 0 {
        return Round { emit, n_accepted: a, finish: Some(Finish::Length) };
    }
    for t in drafts.iter().take(a).copied().chain(std::iter::once(argmax[a])) {
        emit.push(t);
        if is_stop(t) {
            finish = Some(Finish::Stop);
            break;
        }
        if emit.len() == budget {
            finish = Some(Finish::Length);
            break;
        }
    }
    Round { emit, n_accepted: a, finish }
}

/// Verify targets of a sampled round that make [`accept_round`] emit the draw result: `drafts[..accepted]` then
/// `bonus` up to length `drafts.len() + 1`. A draw keeps the drafts up to the first draw that differs, so
/// `bonus != drafts[accepted]` when `accepted < drafts.len()`.
pub fn draw_targets(drafts: &[u32], accepted: usize, bonus: u32) -> Vec<u32> {
    let mut targets = vec![bonus; drafts.len() + 1];
    targets[..accepted].copy_from_slice(&drafts[..accepted]);
    targets
}

/// Which MTP route a qwen4moe request takes: the single-session solo loop (`max_concurrent == 1`, flag off), the MTP batch
/// engine round (`max_concurrent > 1` with `EngineState.q4m_batch`, D13) or, without that engine, the scheduler
/// SpecDraft / SpecVerify route (`max_concurrent > 1`, main's cb_spec, per-session MTP pool `EngineState.q4m_mtp`).
/// The batch engine is allocated only on integrated GPUs (`q4m_igpu_batch_kernels()`, engine-base `lib.rs`), so
/// `Scheduler` is the `max_concurrent > 1` route on discrete GPUs (B70); on an integrated GPU a boot with
/// `max_concurrent > 1` and an MTP head always has `q4m_batch` (or refuses), so `Scheduler` is unreachable there.
/// With `--priority-scheduling` on, `max_concurrent == 1` also takes `Scheduler` (one-set `q4m_mtp` pool, on both
/// kernel families); flag off it stays `Solo`. Solo-vs-scheduler output equality outside a near-tie is measured
/// per kernel family, not assumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4mRoute {
    Solo,
    Batch,
    Scheduler,
}

/// C-ROUTE. `Ok(route)` = take the MTP route; `Err(code)` = the AR fallback reason, first match in the precedence
/// `no_head`, `disable_mtp`, `needs_grammar`, `sampling`, `logprobs`, `images`, `eos_mask`.
/// `eos_mask_min` is `eos_mask_min_tokens_for_model(arch, model_name)`: a model whose AR path masks the stop ids for
/// the first tokens goes AR rather than emitting an unmasked stop id.
/// `batch_engine` = the concurrent batch engine exists (`EngineState.q4m_batch`): at `max_concurrent > 1` the route
/// is then `Batch` (D13), else `Scheduler` (the discrete-GPU case: the engine exists only on integrated GPUs).
/// `priority_on` = `--priority-scheduling`: it routes `max_concurrent == 1` to `Scheduler` instead of `Solo`.
#[allow(clippy::too_many_arguments)]
pub fn q4m_mtp_route(
    head: bool,
    max_concurrent: usize,
    batch_engine: bool,
    priority_on: bool,
    needs_grammar: bool,
    disable_mtp: bool,
    greedy: bool,
    want_logprobs: bool,
    n_images: usize,
    eos_mask_min: usize,
) -> Result<Q4mRoute, &'static str> {
    q4m_mtp_route_ex(
        head, max_concurrent, batch_engine, priority_on, needs_grammar, disable_mtp, greedy, false, want_logprobs,
        n_images, eos_mask_min,
    )
}

/// [`q4m_mtp_route`] with `sampled`: when set, a non-greedy request is not refused for `sampling` on any route (each
/// route draws its verify targets from the verify logits rows); the later terms still apply.
#[allow(clippy::too_many_arguments)]
pub fn q4m_mtp_route_ex(
    head: bool,
    max_concurrent: usize,
    batch_engine: bool,
    priority_on: bool,
    needs_grammar: bool,
    disable_mtp: bool,
    greedy: bool,
    sampled: bool,
    want_logprobs: bool,
    n_images: usize,
    eos_mask_min: usize,
) -> Result<Q4mRoute, &'static str> {
    if !head {
        return Err("no_head");
    }
    if disable_mtp {
        return Err("disable_mtp");
    }
    if needs_grammar {
        return Err("needs_grammar");
    }
    let route = match (max_concurrent > 1, batch_engine) {
        // `max_concurrent == 1` with `--priority-scheduling`: the one-set `q4m_mtp` pool and the S3 `Q4mSched`
        // park/resume make the request queue by level and preemptible (C-ROUTE-S1); flag off stays Solo.
        (false, _) if priority_on => Q4mRoute::Scheduler,
        (false, _) => Q4mRoute::Solo,
        (true, true) => Q4mRoute::Batch,
        (true, false) => Q4mRoute::Scheduler,
    };
    if !greedy && !sampled {
        return Err("sampling");
    }
    if want_logprobs {
        return Err("logprobs");
    }
    // A visual row opens MTP only at max_concurrent 1 (solo route with the vision prefill); at more slots it stays AR.
    if n_images > 0 && max_concurrent > 1 {
        return Err("images");
    }
    if eos_mask_min > 0 {
        return Err("eos_mask");
    }
    Ok(route)
}

/// DFlash2 N=1 bypass predicate for a Qwen4Moe target: greedy verify only, no logprobs, no stop strings, and a model
/// whose AR path does not mask the stop ids for the first tokens (`eos_mask_min == 0`; mirrors `q4m_mtp_route`).
pub fn q4m_dflash2_bypass_ok(greedy: bool, want_logprobs: bool, has_stop_strings: bool, eos_mask_min: usize) -> bool {
    q4m_dflash2_bypass_reason(greedy, want_logprobs, has_stop_strings, eos_mask_min).is_none()
}

/// The `reason=` of the `DF2-ROUTE` line (12-11 S2, C-S2-ROUTE) for a request [`q4m_dflash2_bypass_ok`] refuses: the
/// first failing term in the order `sampling`, `logprobs`, `stop_strings`, `eos_mask`; `None` when the request may take
/// the DFlash2 greedy verify.
pub fn q4m_dflash2_bypass_reason(
    greedy: bool,
    want_logprobs: bool,
    has_stop_strings: bool,
    eos_mask_min: usize,
) -> Option<&'static str> {
    request_kind_ar_reason(greedy, want_logprobs)
        .or_else(|| has_stop_strings.then_some("stop_strings"))
        .or_else(|| (eos_mask_min > 0).then_some("eos_mask"))
}

/// C-S2-TIER line of an op the batched DFlash2 driver (`laiath-engine` `q4m_df2_round`) launches through the shared
/// `qwen4moe_batch` route tables, not through a launch site of its own (`rollback`, `draft_attn`, `draft_head`): the
/// caller prints it only after the launch returned rc 0. `(op, dtype)` must be a pair of `DF2B_TIER_OPS` (checked in
/// debug builds); the once-per-pair dedup is `kernel_tier_once`'s.
#[cfg(feature = "sycl")]
pub fn df2b_tier_fast(op: &str, dtype: &str) {
    debug_assert!(
        crate::model::forward::qwen4moe_batch::DF2B_TIER_OPS.iter().any(|&(o, d)| o == op && d == dtype),
        "tier op {op}/{dtype} not in DF2B_TIER_OPS"
    );
    crate::model::kernels::kernel_tier_once(op, dtype, "fast");
}

/// qwen4exp C-ROUTE (plan 34.20.3a): `q4m_mtp_route` with `greedy = true`. A sampled
/// request takes the MTP route too: the loop picks the verify targets with a [`SampledPicker`] instead of the
/// device argmax. qwen4exp keeps the single-session rule: `max_concurrent != 1` is the `concurrency` fallback (after
/// `no_head`), since `q4m_mtp_route` no longer refuses it (its `Batch` / `Scheduler` routes are qwen4moe's).
pub fn q4e_mtp_route(
    head: bool,
    max_concurrent: usize,
    needs_grammar: bool,
    disable_mtp: bool,
    want_logprobs: bool,
    n_images: usize,
    eos_mask_min: usize,
) -> Result<(), &'static str> {
    if head && max_concurrent != 1 {
        return Err("concurrency");
    }
    // qwen4exp has no vision prefill on its MTP route: images stay a fallback reason (before `eos_mask`).
    q4m_mtp_route(head, max_concurrent, false, false, needs_grammar, disable_mtp, true, want_logprobs, 0, 0)?;
    if n_images > 0 {
        return Err("images");
    }
    if eos_mask_min > 0 {
        return Err("eos_mask");
    }
    Ok(())
}

/// Largest draft length (verify scratch is sized for M <= 5).
pub const K_MAX: usize = 4;

/// Parses the value of `LAIATH_Q4M_MTP_K`: `None` -> 2 (PR #297 measured K=2 best), `1..=4` ok, anything else `Err(value)`.
pub fn parse_k_value(v: Option<&str>) -> Result<usize, String> {
    match v {
        None => Ok(2),
        Some(s) => match s.trim().parse::<usize>() {
            Ok(k) if (1..=K_MAX).contains(&k) => Ok(k),
            _ => Err(s.to_string()),
        },
    }
}

/// The single reader of env `LAIATH_Q4M_MTP_K` (DA-8).
pub fn parse_k() -> Result<usize, String> {
    parse_k_value(std::env::var("LAIATH_Q4M_MTP_K").ok().as_deref())
}

/// Counters of one request (C-TRACE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpRunStats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Longest accepted run in one round (written only, read by tests; plan.md 11b-r7).
    pub max_run: usize,
    /// Rounds per accepted count (written only, read by tests; plan.md 11b-r7).
    pub accept_hist: [usize; K_MAX + 1],
    pub finish: Finish,
}

/// What the round loop needs from the model. The model owns the trunk state, the MTP state and the hidden rows
/// between calls; the loop only passes tokens.
///
/// Per round the loop calls (in this order): `mtp_drafts(feed, k)` (skipped when K_eff = 0),
/// `verify([pending, d_1..d_K])`, `on_emit` per emitted token, and `rollback_replay(accepted)` when a < K.
pub trait Q4mSpecModel {
    /// Positions still free in the trunk and the MTP KV (`max_ctx - session.pos`).
    fn room(&self) -> usize;
    /// The `k >= 1` drafts of one round: the catch-up batch of `feed`, then `k - 1` steps each fed with the
    /// previous draft; a host-chaining model returns `host_chain_drafts(self, feed, k)`.
    fn mtp_drafts(&mut self, feed: &[u32], k: usize) -> Vec<u32>;
    /// Verify `ids` (pending token then the drafts) through the trunk: advances it by `ids.len()` positions and
    /// returns the greedy next token after each row.
    fn verify(&mut self, ids: &[u32]) -> Vec<u32>;
    /// Reject: restore the pre-verify state and replay `accepted` (pending token then the accepted drafts).
    fn rollback_replay(&mut self, accepted: &[u32]);
    /// Called for each emitted token before `on_token`, with the verify row it came from (observation only).
    fn on_emit(&mut self, _row: usize, _tok: u32) {}
    /// Head KV rows of `toks` (the feed) without a draft: used when a round drafts nothing, so the head rows
    /// `<= session.pos` stay trunk-derived before every verify (invariant I1).
    fn catch_up(&mut self, _toks: &[u32]) {}
    /// Decode end: keep only the first `keep` ids of the last verify in the trunk (roll the rest back).
    fn settle(&mut self, _keep: usize) {}
    /// True once the model latched an error; the loop then emits nothing more and ends with `Length` (the caller
    /// turns the latched error into `Err`).
    fn failed(&self) -> bool {
        false
    }
}

/// A model that drafts with one host hand-off per draft (qwen4moe `GpuSpec`, the policy test mocks).
pub trait HostDraftChain {
    /// Catch-up batch: the MTP rows of `toks` (accepted drafts of the previous round, then the pending token; the
    /// pending token sits at position `pos`). Returns draft d_1.
    fn mtp_batch(&mut self, toks: &[u32]) -> u32;
    /// One chained draft step fed with the previous draft token `tok`. Returns the next draft.
    fn mtp_chain(&mut self, tok: u32) -> u32;
}

/// The `k >= 1` drafts of one round on the host: the catch-up batch of `feed`, then `k - 1` chained steps, each fed
/// with the previous draft.
pub fn host_chain_drafts<M: HostDraftChain + ?Sized>(m: &mut M, feed: &[u32], k: usize) -> Vec<u32> {
    let mut drafts: Vec<u32> = Vec::with_capacity(k);
    drafts.push(m.mtp_batch(feed));
    for j in 1..k {
        let prev = drafts[j - 1];
        drafts.push(m.mtp_chain(prev));
    }
    drafts
}

/// Outcome of emitting one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emit {
    Continue,
    Stop,
    Cancel,
}

/// The single emit site (D10, DA-3): stop decision first, then the token callback.
pub fn emit_one(t: u32, is_stop: &dyn Fn(u32) -> bool, on_token: &mut dyn FnMut(u32) -> bool) -> Emit {
    let stop = is_stop(t);
    if !on_token(t) {
        return Emit::Cancel;
    }
    if stop {
        Emit::Stop
    } else {
        Emit::Continue
    }
}

/// C-LOOP host logic. `first_token` is the already emitted pending token (not yet in the trunk) and `max_new` the
/// number of tokens still to emit after it. Each round drafts `K_eff = min(k, remaining - 1, room - 1, draft_cap())` tokens,
/// verifies, accepts and emits through `is_stop` then `on_token` (false = cancel).
pub fn run_rounds<M: Q4mSpecModel>(
    model: &mut M,
    first_token: u32,
    k: usize,
    max_new: usize,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> bool,
    bonus_hook: &mut dyn FnMut(u32) -> u32,
    draft_cap: &mut dyn FnMut() -> usize,
) -> MtpRunStats {
    let mut stats = MtpRunStats { rounds: 0, drafted: 0, accepted: 0, max_run: 0, accept_hist: [0; K_MAX + 1], finish: Finish::Length };
    let mut remaining = max_new;
    let mut round_bonus: u32 = first_token;
    let mut pending = first_token;
    let mut feed: Vec<u32> = vec![first_token];
    loop {
        let room = model.room();
        if remaining == 0 || room == 0 {
            stats.finish = Finish::Length;
            return stats;
        }
        // `draft_cap()`: thinking-budget close cap (issue 387, C5), read once per round before drafting.
        let k_eff = k.min(remaining - 1).min(room - 1).min(draft_cap());
        let drafts: Vec<u32> = if k_eff > 0 {
            model.mtp_drafts(&feed, k_eff)
        } else {
            model.catch_up(&feed);
            Vec::new()
        };
        let mut ids = Vec::with_capacity(k_eff + 1);
        ids.push(pending);
        ids.extend_from_slice(&drafts);
        let argmax = model.verify(&ids);
        let r = accept_round(&drafts, &argmax, remaining, is_stop);
        stats.rounds += 1;
        stats.drafted += drafts.len();
        stats.accepted += r.n_accepted;
        stats.max_run = stats.max_run.max(r.n_accepted);
        stats.accept_hist[r.n_accepted] += 1;
        for (row, &t) in r.emit.iter().enumerate() {
            if model.failed() {
                stats.finish = Finish::Length;
                return stats;
            }
            // The bonus is the only committed token whose KV is not written yet: the hook may replace it.
            let t = if r.finish.is_none() && row == r.n_accepted { bonus_hook(t) } else { t };
            round_bonus = t;
            model.on_emit(row, t);
            match emit_one(t, is_stop, on_token) {
                Emit::Continue => {}
                Emit::Stop => {
                    stats.finish = Finish::Stop;
                    model.settle(settle_keep(ids.len(), r.n_accepted, row, true));
                    return stats;
                }
                Emit::Cancel => {
                    stats.finish = Finish::Cancel;
                    return stats;
                }
            }
        }
        if let Some(f) = r.finish {
            stats.finish = f;
            model.settle(settle_keep(ids.len(), r.n_accepted, r.emit.len(), false));
            return stats;
        }
        remaining -= r.emit.len();
        let a = r.n_accepted;
        if a < drafts.len() {
            model.rollback_replay(&ids[..=a]);
        }
        let bonus = round_bonus;
        feed.clear();
        feed.extend_from_slice(&drafts[..a]);
        feed.push(bonus);
        pending = bonus;
    }
}

/// qwen4exp H12: rows (of the `n_rows` of one verify round) that exclude `eos`. Row r produces the token with
/// emitted index `emitted_before + r`, masked while that index is `< min`.
pub fn q4e_eos_mask_rows(emitted_before: usize, min: usize, n_rows: usize) -> usize {
    min.saturating_sub(emitted_before).min(n_rows)
}

/// qwen4exp C-EOSARGS (RT-24): `(route_min, loop_min)`. The route passes `route_min` to `q4m_mtp_route` (0 when the
/// device mask covers the masked ids, so the loop applies the mask itself), the loop gets `loop_min = policy_min`.
pub fn q4e_mtp_eos_args(policy_min: usize, covers: bool) -> (usize, usize) {
    (if covers { 0 } else { policy_min }, policy_min)
}

/// The qwen4exp MTP page (`mtp_qwen4moe::MTP_PAGE`); this module also builds without `sycl`, where that module is absent.
pub const Q4E_MTP_PAGE: usize = 64;
#[cfg(feature = "sycl")]
const _: () = assert!(Q4E_MTP_PAGE == super::mtp_qwen4moe::MTP_PAGE);

/// qwen4exp prefill cut points of a `p`-token prompt (the runtime formula with `MTP_PAGE`; one formula, no copy).
pub fn q4e_prefill_splits(p: usize, c: usize) -> Vec<usize> {
    laiath_runtime::scheduler::prefill_splits(p, c, Q4E_MTP_PAGE)
}

/// The prompt-end rung r(P) of `q4e_prefill_splits` (the runtime fn with `MTP_PAGE`).
pub fn q4e_prompt_end_rung(p: usize) -> usize {
    laiath_runtime::scheduler::prompt_end_rung(p, Q4E_MTP_PAGE)
}

/// End of the next q4m solo prefill chunk starting at `start`: `min(start + step, p)`, cut once at the prompt-end rung
/// `rung` when it lies strictly inside the chunk (the q4e cut of `mtp_qwen4exp.rs`, so the chunk-end hooks see r(P)).
pub fn q4m_prefill_chunk_end(start: usize, step: usize, p: usize, rung: Option<usize>) -> usize {
    let end = (start + step).min(p);
    match rung {
        Some(r) if start < r && r < end => r,
        _ => end,
    }
}

/// The stop-id mask of the AR path (`masked_stop_ids` + `apply_stop_mask`, eos_mask.rs) as a value the picker owns.
#[derive(Clone, Debug)]
pub struct StopMask {
    pub arch: ModelArch,
    pub model_name: String,
    pub eos: u32,
    pub extra: Vec<u32>,
}

impl StopMask {
    /// Masks, in `row`, the stop ids that AR masks for the token with generated index `generated`.
    fn apply(&self, row: &mut [f32], generated: usize) {
        apply_stop_mask(row, &masked_stop_ids(&self.arch, &self.model_name, generated, self.eos, &self.extra));
    }
}

/// qwen4exp sampled verify (plan 34.20.3a): picks the verify targets by sampling each row with the request's
/// sampler, so one MTP round emits tokens that are true draws from the AR distribution (sample-match acceptance).
/// `history` holds every emitted token (the pending one included): the caller calls [`SampledPicker::push`] for each
/// emitted token (from `Q4mSpecModel::on_emit` and for the first token). One RNG draw per sampled row, in row order,
/// so a seeded request consumes the same stream as the AR loop.
#[derive(Clone, Debug)]
pub struct SampledPicker {
    params: SamplingParams,
    history: Vec<u32>,
    rng_state: u64,
    stop: StopMask,
}

impl SampledPicker {
    /// `rng_state` 0 = unseeded (thread-local RNG), else the seeded xorshift state (AR's `rng_state`).
    pub fn new(params: SamplingParams, history: Vec<u32>, rng_state: u64, stop: StopMask) -> Self {
        Self { params, history, rng_state, stop }
    }

    /// The first token after prefill: stop mask at generated 0, then the shared row sampler (one draw).
    pub fn first(&mut self, row: &mut [f32]) -> u32 {
        self.stop.apply(row, 0);
        sample_row(&self.params, row, &self.history, &mut self.rng_state)
    }

    /// Records an emitted token (penalty history).
    pub fn push(&mut self, tok: u32) {
        self.history.push(tok);
    }

    /// The seeded RNG state (0 = unseeded).
    pub fn rng_state(&self) -> u64 {
        self.rng_state
    }

    /// The verify targets for `drafts.len() + 1` rows of `vocab` f32 each (`rows`, modified in place). Row i scores the
    /// token after `ids[i]` (`ids = [pending, drafts..]`); it is sampled with the stop mask of generated index
    /// `emitted + i` (`emitted` = tokens emitted so far, the pending one included) and the history picker history +
    /// `drafts[..i]`. Rows are sampled in order up to the first row whose sample differs from `drafts[i]`; the
    /// targets after it are `u32::MAX` (never equal to a draft, never emitted). Feeds `accept_round` unchanged.
    /// The host oracle of [`SampledPicker::pick_device`].
    pub fn pick(&mut self, rows: &mut [f32], vocab: usize, drafts: &[u32], emitted: usize) -> Vec<u32> {
        let m = drafts.len() + 1;
        assert!(vocab > 0 && rows.len() >= m * vocab, "pick: {} drafts need {} rows of {}, got {} floats", drafts.len(), m, vocab, rows.len());
        let mut targets = vec![u32::MAX; m];
        let mut hist = self.history.clone();
        for i in 0..m {
            if i > 0 {
                hist.push(drafts[i - 1]);
            }
            let row = &mut rows[i * vocab..(i + 1) * vocab];
            self.stop.apply(row, emitted + i);
            let y = sample_row(&self.params, row, &hist, &mut self.rng_state);
            targets[i] = y;
            if i < drafts.len() && y != drafts[i] {
                break;
            }
        }
        targets
    }

    /// [`SampledPicker::pick`] with the draw on the device (`sampled_draw_device`): the same stop mask per row, penalty
    /// history, RNG stream and target shape. `rows` points to `drafts.len() + 1` device rows of `vocab` f32 each,
    /// which are not modified.
    #[cfg(feature = "sycl")]
    pub fn pick_device(
        &mut self,
        gpu: &laiath_kernels::gpu::GpuDevice,
        rows: *const f32,
        vocab: usize,
        drafts: &[u32],
        emitted: usize,
    ) -> anyhow::Result<Vec<u32>> {
        let m = drafts.len() + 1;
        let masked: Vec<Vec<u32>> = (0..m)
            .map(|i| masked_stop_ids(&self.stop.arch, &self.stop.model_name, emitted + i, self.stop.eos, &self.stop.extra))
            .collect();
        let (accepted, bonus, _) = crate::spec_decode::verify_rows::sampled_draw_device(
            gpu, rows, vocab, drafts, &self.params, &mut self.rng_state, None, &self.history, &masked,
        )?;
        let mut targets = vec![u32::MAX; m];
        targets[..accepted].copy_from_slice(&drafts[..accepted]);
        targets[accepted] = bonus;
        Ok(targets)
    }
}

/// Stop walk of one scheduler verify round (cb_spec, D30 / D31): walks `accepted ++ [bonus]` (`accepted` = the drafts
/// that equalled the verify argmax, `bonus` = the argmax after them) and returns `(emit_len, stopped)`. `emit_len` is
/// the index of the first token with `is_stop` plus 1 (a stop id is the last committed token, as in `accept_round`),
/// else `accepted.len() + 1`; `stopped` says a stop id was found. Nothing after the stop id is committed.
pub fn q4m_accept_emit_len(accepted: &[u32], bonus: u32, is_stop: &dyn Fn(u32) -> bool) -> (usize, bool) {
    for (i, &t) in accepted.iter().chain(std::iter::once(&bonus)).enumerate() {
        if is_stop(t) {
            return (i + 1, true);
        }
    }
    (accepted.len() + 1, false)
}

/// The last field of the `[q4m_mtp] done` line (C-S2-HIST): `accept_hist=` + the per-position counts joined by `,`
/// (index = drafts accepted in a round). The caller passes the first `k + 1` entries of `MtpRunStats.accept_hist`.
pub fn accept_hist_field(h: &[usize]) -> String {
    let v: Vec<String> = h.iter().map(|n| n.to_string()).collect();
    format!("accept_hist={}", v.join(","))
}

/// Round end of one scheduler verify round (cb_spec): a stop id ends the request with `Stop`; else the scheduler's
/// `done` or `generated >= max_new` (the engine's own count, which includes the seed token) ends it with `Length`.
pub fn q4m_round_end(stopped: bool, sched_done: bool, generated: usize, max_new: usize) -> Option<Finish> {
    if stopped {
        Some(Finish::Stop)
    } else if sched_done || generated >= max_new {
        Some(Finish::Length)
    } else {
        None
    }
}

/// FNV-1a 64 over the little-endian bytes of `ids`: the key of the carry row of a prompt prefix.
pub fn prefix_hash(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// A radix hit at `snap_pos` has exact head KV rows below it only when the entry's head rows were published
/// (`mtp_filled`), the trunk hc row h_{snap_pos-1} is still held (`carry_present`) and the rows of the rung's
/// block are exact: `snap_pos` is a block boundary, or the block stays shared and is rewritten in place
/// (`reuse_len > snap_pos`), or the head tail rows were copied into the new tail block (`tail_copied`).
pub fn head_exact(mtp_filled: bool, carry_present: bool, snap_pos: usize, reuse_len: usize, page: usize, tail_copied: bool) -> bool {
    mtp_filled && carry_present && snap_pos > 0 && page > 0 && (snap_pos % page == 0 || reuse_len > snap_pos || tail_copied)
}

/// Reuse length of a hit at max_concurrent 1 (Qwen3.6 `state.rs`, mc=1 arm): the page-floored match, at least the rung.
pub fn reuse_len(aligned_matched: usize, snap_pos: usize) -> usize {
    aligned_matched.max(snap_pos)
}

/// Number of ids of the last verify (`ids = [pending, drafts..]`) that stay in the trunk at decode end.
/// `pending` always stays; `emit[j] = drafts[j]` for `j < a`, `emit[a]` is the bonus (not in the trunk).
/// Stop at emit index i (`ended_on_stop`, `emitted_before_end = i`): keep `1 + i`. Length end after `e` tokens of
/// this round: keep `1 + min(e, a)`. The result is at most `n_ids`.
pub fn settle_keep(n_ids: usize, n_accepted: usize, emitted_before_end: usize, ended_on_stop: bool) -> usize {
    let k = if ended_on_stop { 1 + emitted_before_end } else { 1 + emitted_before_end.min(n_accepted) };
    k.min(n_ids)
}

/// Host LRU of trunk hc rows h_{p-1} (`HC * hidden` f32), keyed by `(prefix_hash(prompt[..p]), p)`; one row per
/// prefill chunk end, capped at the GDN pool's slot count.
#[derive(Default)]
pub struct Q4mCarry {
    cap: usize,
    /// Least recently used first.
    rows: Vec<(u64, usize, Vec<f32>)>,
}

impl Q4mCarry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the capacity; the oldest rows beyond it are dropped.
    pub fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
        self.trim();
    }

    fn trim(&mut self) {
        if self.rows.len() > self.cap {
            let drop = self.rows.len() - self.cap;
            self.rows.drain(..drop);
        }
    }

    /// Stores (or refreshes) the row of `(hash, pos)` as the most recent one.
    pub fn put(&mut self, hash: u64, pos: usize, row: Vec<f32>) {
        self.rows.retain(|(h, p, _)| !(*h == hash && *p == pos));
        self.rows.push((hash, pos, row));
        self.trim();
    }

    /// The row of `(hash, pos)`, refreshed as the most recent one.
    pub fn get(&mut self, hash: u64, pos: usize) -> Option<Vec<f32>> {
        let i = self.rows.iter().position(|(h, p, _)| *h == hash && *p == pos)?;
        let e = self.rows.remove(i);
        let row = e.2.clone();
        self.rows.push(e);
        Some(row)
    }

    /// Presence test that does not refresh the order.
    pub fn contains(&self, hash: u64, pos: usize) -> bool {
        self.rows.iter().any(|(h, p, _)| *h == hash && *p == pos)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

#[cfg(test)]
mod tests {
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4m_prefill_chunk_end_cuts_at_the_rung() {
        use super::q4m_prefill_chunk_end as f;
        assert_eq!(f(0, 4096, 405, None), 405);
        assert_eq!(f(0, 256, 405, None), 256);
        assert_eq!(f(0, 4096, 405, Some(384)), 384);
        assert_eq!(f(384, 4096, 405, Some(384)), 405);
        assert_eq!(f(0, 256, 405, Some(384)), 256);
        assert_eq!(f(256, 256, 405, Some(384)), 384);
        // rung at or beyond the chunk end never cuts
        assert_eq!(f(0, 256, 405, Some(256)), 256);
        assert_eq!(f(0, 256, 405, Some(405)), 256);
        assert_eq!(f(256, 256, 405, Some(405)), 405);
    }

    use super::*;

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4m_dflash2_bypass_ok_table() {
        assert!(q4m_dflash2_bypass_ok(true, false, false, 0));
        assert!(!q4m_dflash2_bypass_ok(true, false, false, 4));
        assert!(!q4m_dflash2_bypass_ok(false, false, false, 0));
        assert!(!q4m_dflash2_bypass_ok(true, true, false, 0));
        assert!(!q4m_dflash2_bypass_ok(true, false, true, 0));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn accept_hist_field_formats_counts() {
        assert_eq!(accept_hist_field(&[3, 1, 4]), "accept_hist=3,1,4");
        assert_eq!(accept_hist_field(&[]), "accept_hist=");
        // the round loop's hist sums to `rounds` (asserted per fixture in the run_rounds tests, "accept_hist sum")
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn round_end_length_at_max_new() {
        assert_eq!(q4m_round_end(false, false, 5, 5), Some(Finish::Length));
        assert_eq!(q4m_round_end(false, false, 4, 5), None);
        assert_eq!(q4m_round_end(false, true, 1, 5), Some(Finish::Length));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn round_end_stop_first() {
        assert_eq!(q4m_round_end(true, true, 9, 5), Some(Finish::Stop));
        assert_eq!(q4m_round_end(true, false, 1, 5), Some(Finish::Stop));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn round_end_seed_then_rounds_exact() {
        let max_new = 3;
        // k = 1 full accept: seed counts 1, one round commits 2 -> 3 = max_new -> Length, no 4th token.
        let after_seed = 1;
        assert_eq!(q4m_round_end(false, false, after_seed, max_new), None);
        assert_eq!(q4m_round_end(false, false, after_seed + 2, max_new), Some(Finish::Length));
        // partial accept: the round commits 1 -> 2 -> None; the next round (k = 0) commits 1 -> 3 -> Length.
        assert_eq!(q4m_round_end(false, false, after_seed + 1, max_new), None);
        assert_eq!(q4m_round_end(false, false, after_seed + 2, max_new), Some(Finish::Length));
    }

    const STOPS: [u32; 2] = [2, 3];
    fn is_stop(t: u32) -> bool {
        STOPS.contains(&t)
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn accept_emit_len_stops_at_first_stop() {
        // A stop id at every accepted position 0..4 (k up to 4 accepted drafts) cuts the walk there.
        for a in 1..=4usize {
            for p in 0..a {
                for &s in &STOPS {
                    let mut acc: Vec<u32> = (0..a as u32).map(|i| 100 + i).collect();
                    acc[p] = s;
                    // a later stop id and the bonus never move the cut
                    if p + 1 < a {
                        acc[a - 1] = 3;
                    }
                    let (len, stopped) = q4m_accept_emit_len(&acc, 3, &is_stop);
                    assert_eq!((len, stopped), (p + 1, true), "a={a} stop {s} at {p}");
                    // positive control: a walk that ignored the stop would commit everything
                    assert_ne!(len, acc.len() + 1, "control: the cut must matter");
                }
            }
            // stop id as the bonus only
            let acc: Vec<u32> = (0..a as u32).map(|i| 100 + i).collect();
            assert_eq!(q4m_accept_emit_len(&acc, 2, &is_stop), (a + 1, true), "bonus stop a={a}");
        }
        // zero accepted drafts: the bonus is the only token
        assert_eq!(q4m_accept_emit_len(&[], 3, &is_stop), (1, true));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn accept_emit_len_after_reject() {
        // After a rejection (accepted shorter than the drafts) the bonus is the walk's last token: a stop id
        // there ends the sequence, a non-stop bonus commits accepted.len() + 1 tokens.
        let (len, stopped) = q4m_accept_emit_len(&[100], 2, &is_stop);
        assert_eq!((len, stopped), (2, true));
        let (len, stopped) = q4m_accept_emit_len(&[100], 901, &is_stop);
        assert_eq!((len, stopped), (2, false));
        let (len, stopped) = q4m_accept_emit_len(&[], 901, &is_stop);
        assert_eq!((len, stopped), (1, false));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn accept_emit_len_no_stop() {
        for a in 0..=4usize {
            let acc: Vec<u32> = (0..a as u32).map(|i| 100 + i).collect();
            assert_eq!(q4m_accept_emit_len(&acc, 900, &is_stop), (a + 1, false), "a={a}");
        }
    }

    /// AR list `d_1..d_a, y_a` and the verify row set for K drafts accepted to depth a (`rej` is the rejected draft).
    fn build(k: usize, a: usize) -> (Vec<u32>, Vec<u32>) {
        let mut drafts: Vec<u32> = (0..k as u32).map(|i| 100 + i).collect();
        let mut argmax: Vec<u32> = (0..=k as u32).map(|i| 700 + i).collect();
        argmax[..a].copy_from_slice(&drafts[..a]);
        argmax[a] = 900;
        if a < k {
            drafts[a] = 901; // rejected draft != y_a
        }
        (drafts, argmax)
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn accept_round_stop_every_position() {
        let big = 1000;
        let mut stop_cases = 0usize;
        for k in 1..=4usize {
            for a in 0..=k {
                let (drafts, argmax) = build(k, a);
                let ar: Vec<u32> = drafts[..a].iter().copied().chain([argmax[a]]).collect();
                // No stop: whole list, no finish; budget cuts give Length.
                let r = accept_round(&drafts, &argmax, big, &is_stop);
                assert_eq!((r.emit.clone(), r.n_accepted, r.finish), (ar.clone(), a, None), "k={k} a={a} plain");
                for b in 1..=ar.len() {
                    let r = accept_round(&drafts, &argmax, b, &is_stop);
                    assert_eq!(r.emit, ar[..b].to_vec(), "k={k} a={a} budget={b}");
                    assert_eq!(r.finish, Some(Finish::Length), "k={k} a={a} budget={b}");
                }
                let r = accept_round(&drafts, &argmax, 0, &is_stop);
                assert_eq!((r.emit.len(), r.finish), (0, Some(Finish::Length)), "budget 0");
                // Stop id (each of the set) at every emitted position (draft positions and the bonus).
                for &s in &STOPS {
                    for p in 0..=a {
                        let (mut d2, mut y2) = (drafts.clone(), argmax.clone());
                        if p < a {
                            d2[p] = s;
                            y2[p] = s;
                        } else {
                            y2[a] = s;
                        }
                        let want: Vec<u32> = d2[..a].iter().copied().chain([y2[a]]).take(p + 1).collect();
                        assert_eq!(*want.last().unwrap(), s);
                        let r = accept_round(&d2, &y2, big, &is_stop);
                        assert_eq!(r.emit, want, "k={k} a={a} stop {s} at {p}");
                        assert_eq!(r.finish, Some(Finish::Stop));
                        assert_eq!(r.n_accepted, a);
                        // a stop at the last allowed token wins over Length
                        let r = accept_round(&d2, &y2, p + 1, &is_stop);
                        assert_eq!((r.emit.clone(), r.finish), (want.clone(), Some(Finish::Stop)));
                        // positive control: the untruncated list differs when the stop is not last
                        if p < a {
                            let naive: Vec<u32> = d2[..a].iter().copied().chain([y2[a]]).collect();
                            assert_ne!(naive, r.emit, "control: truncation must matter");
                            stop_cases += 1;
                        }
                    }
                    // Stop ids after the rejection point (rejected draft, rows past a) are never emitted.
                    if a < k {
                        let (mut d2, mut y2) = (drafts.clone(), argmax.clone());
                        d2[a] = s;
                        for y in y2.iter_mut().skip(a + 1) {
                            *y = s;
                        }
                        let r = accept_round(&d2, &y2, big, &is_stop);
                        assert_eq!((r.emit, r.finish), (ar.clone(), None), "k={k} a={a} stop after rejection");
                    }
                }
            }
        }
        assert!(stop_cases > 0);
    }

    // ---- scripted model: the AR sequence and the draft errors are table-driven ----

    struct Script {
        ar: Vec<u32>,
        bad: Vec<bool>,
        max_ctx: usize,
        fed: usize,
        before: usize,
        draft_at: usize,
        replays: usize,
    }

    impl Script {
        fn new(ar: Vec<u32>, bad: Vec<bool>, max_ctx: usize) -> Self {
            Script { ar, bad, max_ctx, fed: 0, before: 0, draft_at: 0, replays: 0 }
        }
        fn draft(&mut self) -> u32 {
            let i = self.draft_at;
            self.draft_at += 1;
            let t = self.ar[i];
            if self.bad[i] {
                t ^ 0x8000
            } else {
                t
            }
        }
    }

    impl HostDraftChain for Script {
        fn mtp_batch(&mut self, toks: &[u32]) -> u32 {
            let q = self.fed;
            assert!(toks.len() <= q + 1);
            assert_eq!(toks, &self.ar[q + 1 - toks.len()..=q], "feed != the committed tokens ending at the pending one");
            self.draft_at = q + 1;
            self.draft()
        }
        fn mtp_chain(&mut self, tok: u32) -> u32 {
            let prev = self.draft_at - 1;
            assert_eq!(tok, self.ar[prev] ^ if self.bad[prev] { 0x8000 } else { 0 }, "chain fed a token that is not the last draft");
            self.draft()
        }
    }

    impl Q4mSpecModel for Script {
        fn room(&self) -> usize {
            self.max_ctx.saturating_sub(self.fed)
        }
        fn mtp_drafts(&mut self, f: &[u32], k: usize) -> Vec<u32> {
            host_chain_drafts(self, f, k)
        }
        fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
            let q = self.fed;
            assert_eq!(ids[0], self.ar[q], "verify must start at the pending token");
            self.before = q;
            self.fed += ids.len();
            (0..ids.len()).map(|i| self.ar[q + i + 1]).collect()
        }
        fn rollback_replay(&mut self, accepted: &[u32]) {
            self.replays += 1;
            assert_eq!(accepted, &self.ar[self.before..self.before + accepted.len()], "replay tokens are not the accepted prefix");
            self.fed = self.before + accepted.len();
        }
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    /// Independent expectation: (emitted tokens after the first, drafted, accepted, rounds, finish).
    fn expect(ar: &[u32], bad: &[bool], k: usize, max_new: usize, max_ctx: usize, stop: &dyn Fn(u32) -> bool)
        -> (Vec<u32>, usize, usize, usize, Finish, Vec<usize>)
    {
        let (mut out, mut dr, mut ac, mut rounds) = (Vec::new(), 0, 0, 0);
        let mut runs: Vec<usize> = Vec::new(); // per-round accepted count `a`
        let mut q = 0usize; // trunk count
        let mut rem = max_new;
        loop {
            let room = max_ctx.saturating_sub(q);
            if rem == 0 || room == 0 {
                return (out, dr, ac, rounds, Finish::Length, runs);
            }
            let ke = k.min(rem - 1).min(room - 1);
            let a = (0..ke).take_while(|&j| !bad[q + 1 + j]).count();
            rounds += 1;
            dr += ke;
            ac += a;
            runs.push(a);
            for i in 0..=a {
                let t = ar[q + 1 + i];
                out.push(t);
                if stop(t) {
                    return (out, dr, ac, rounds, Finish::Stop, runs);
                }
                if out.len() == max_new {
                    return (out, dr, ac, rounds, Finish::Length, runs);
                }
            }
            rem -= a + 1;
            q += a + 1;
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn scripted_loop_equals_ar() {
        let n = 400usize;
        let mut seed = 7u64;
        // AR tokens never collide with the stop ids except where a case plants one.
        let base: Vec<u32> = (0..n).map(|i| 10 + (i as u32 * 37) % 5000).collect();
        let patterns: Vec<(&str, Vec<bool>)> = {
            let mut v: Vec<(&str, Vec<bool>)> = vec![
                ("none", vec![false; n]),
                ("all", vec![true; n]),
                ("every2", (0..n).map(|i| i % 2 == 0).collect()),
                ("every3", (0..n).map(|i| i % 3 == 0).collect()),
                ("every5", (0..n).map(|i| i % 5 == 4).collect()),
            ];
            v.push(("rand", (0..n).map(|_| lcg(&mut seed) % 3 == 0).collect()));
            v
        };
        let mut checked = 0usize;
        for k in 1..=4usize {
            for (name, bad) in &patterns {
                for (max_new, stop_at, max_ctx) in [(60usize, None, 10_000usize), (1, None, 10_000), (2, None, 10_000), (57, Some(23usize), 10_000), (60, Some(1), 10_000), (60, None, 31), (100, Some(50), 17)] {
                    let mut ar = base.clone();
                    if let Some(s) = stop_at {
                        ar[s] = STOPS[s % 2];
                    }
                    let mut m = Script::new(ar.clone(), bad.clone(), max_ctx);
                    // the first token ar[0] is the pending one; the trunk has not seen it yet
                    let mut got = Vec::new();
                    let st = run_rounds(&mut m, ar[0], k, max_new, &is_stop, &mut |t| {
                        got.push(t);
                        true
                    }, &mut |t| t, &mut || usize::MAX);
                    let (want, dr, ac, rounds, fin, runs) = expect(&ar, bad, k, max_new, max_ctx, &is_stop);
                    assert_eq!(got, want, "k={k} {name} max_new={max_new} stop_at={stop_at:?} ctx={max_ctx}");
                    assert_eq!((st.drafted, st.accepted, st.rounds, st.finish), (dr, ac, rounds, fin), "k={k} {name} stats");
                    assert_eq!(st.max_run, runs.iter().copied().max().unwrap_or(0), "k={k} {name} max_run");
                    assert_eq!(st.accept_hist.iter().sum::<usize>(), rounds, "k={k} {name} accept_hist sum");
                    let mut want_hist = [0usize; K_MAX + 1];
                    for &a in &runs {
                        want_hist[a] += 1;
                    }
                    assert_eq!(st.accept_hist, want_hist, "k={k} {name} accept_hist");
                    // emitted == the AR sequence, cut at the first stop and the budget
                    let mut cut = Vec::new();
                    for &t in &ar[1..] {
                        if cut.len() == got.len() {
                            break;
                        }
                        cut.push(t);
                        if is_stop(t) {
                            break;
                        }
                    }
                    assert_eq!(got, cut, "k={k} {name}: output is not the AR prefix");
                    if *name == "all" && m.replays > 0 {
                        assert_eq!(st.accepted, 0);
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 100);
        // Positive controls: an all-good table accepts everything, an all-bad table nothing (counts really move);
        // a mutated AR table breaks the equality the test asserts.
        let ar = base.clone();
        let (_, dg, ag, _, _, _) = expect(&ar, &vec![false; n], 3, 60, 10_000, &is_stop);
        let (_, db, ab, _, _, _) = expect(&ar, &vec![true; n], 3, 60, 10_000, &is_stop);
        assert!(dg > 0 && ag == dg && db > 0 && ab == 0);
        let mut m = Script::new(ar.clone(), vec![false; n], 10_000);
        let mut got = Vec::new();
        run_rounds(&mut m, ar[0], 3, 20, &is_stop, &mut |t| {
            got.push(t);
            true
        }, &mut |t| t, &mut || usize::MAX);
        let mut mutated = ar.clone();
        mutated[5] ^= 1;
        assert_ne!(got, mutated[1..=20].to_vec(), "control: mutated AR must not equal the loop output");
        // cancel: on_token false ends the loop at that token
        let mut m = Script::new(ar.clone(), vec![false; n], 10_000);
        let mut cnt = 0;
        let st = run_rounds(&mut m, ar[0], 3, 50, &is_stop, &mut |_| {
            cnt += 1;
            cnt < 3
        }, &mut |t| t, &mut || usize::MAX);
        assert_eq!((cnt, st.finish), (3, Finish::Cancel));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn emit_one_order() {
        let mut calls = Vec::new();
        assert_eq!(emit_one(2, &is_stop, &mut |t| { calls.push(t); true }), Emit::Stop);
        assert_eq!(calls, vec![2], "a stop id is delivered before Stop");
        assert_eq!(emit_one(2, &is_stop, &mut |_| false), Emit::Cancel);
        assert_eq!(emit_one(50, &is_stop, &mut |_| true), Emit::Continue);
        assert_eq!(emit_one(50, &is_stop, &mut |_| false), Emit::Cancel);
    }

    /// A model that latches an error after its first verify: nothing is emitted after the latch.
    struct Latch(Script, bool);
    impl Q4mSpecModel for Latch {
        fn room(&self) -> usize {
            self.0.room()
        }
        fn mtp_drafts(&mut self, f: &[u32], k: usize) -> Vec<u32> {
            host_chain_drafts(&mut self.0, f, k)
        }
        fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
            self.1 = true;
            self.0.verify(ids)
        }
        fn rollback_replay(&mut self, accepted: &[u32]) {
            self.0.rollback_replay(accepted)
        }
        fn failed(&self) -> bool {
            self.1
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn failed_model_emits_nothing_more() {
        let ar: Vec<u32> = (0..50).map(|i| 10 + i as u32).collect();
        let mut m = Latch(Script::new(ar.clone(), vec![false; 50], 10_000), false);
        let mut got = Vec::new();
        let st = run_rounds(&mut m, ar[0], 3, 20, &is_stop, &mut |t| {
            got.push(t);
            true
        }, &mut |t| t, &mut || usize::MAX);
        assert!(got.is_empty(), "latched error: no token emitted, got {got:?}");
        assert_eq!(st.finish, Finish::Length);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4e_stop_at_each_accepted_position() {
        // Round 1 (k drafts, a accepted): a stop id planted at emitted position p <= a ends emission there with
        // `Stop`; a budget of b tokens ends with `Length` after b; `on_token` false at p+1 ends with `Cancel`.
        let n = 40usize;
        let base: Vec<u32> = (0..n).map(|i| 10 + i as u32 * 7).collect();
        let mut stop_runs = 0usize;
        for k in 1..=K_MAX {
            for a in 0..=k {
                let mut bad = vec![false; n];
                if a < k {
                    bad[1 + a] = true;
                }
                // Positive control source: no stop planted, the run emits the whole budget.
                let mut full = Vec::new();
                let mut m0 = Script::new(base.clone(), bad.clone(), 10_000);
                let st0 = run_rounds(&mut m0, base[0], k, 30, &is_stop, &mut |t| {
                    full.push(t);
                    true
                }, &mut |t| t, &mut || usize::MAX);
                assert_eq!((full.clone(), st0.finish), (base[1..=30].to_vec(), Finish::Length), "k={k} a={a} plain");
                for b in 1..=a + 1 {
                    let mut got = Vec::new();
                    let mut m = Script::new(base.clone(), bad.clone(), 10_000);
                    let st = run_rounds(&mut m, base[0], k, b, &is_stop, &mut |t| {
                        got.push(t);
                        true
                    }, &mut |t| t, &mut || usize::MAX);
                    assert_eq!((got, st.finish), (base[1..=b].to_vec(), Finish::Length), "k={k} a={a} budget={b}");
                }
                for p in 0..=a {
                    let mut ar = base.clone();
                    ar[1 + p] = 2;
                    let mut got = Vec::new();
                    let mut m = Script::new(ar.clone(), bad.clone(), 10_000);
                    let st = run_rounds(&mut m, ar[0], k, 30, &is_stop, &mut |t| {
                        got.push(t);
                        true
                    }, &mut |t| t, &mut || usize::MAX);
                    assert_eq!(got, ar[1..=1 + p].to_vec(), "k={k} a={a} stop at {p}");
                    assert_eq!(st.finish, Finish::Stop, "k={k} a={a} stop at {p}");
                    assert!(got.len() < full.len(), "control: the stop run must be shorter than the plain run");
                    stop_runs += 1;
                    // Cancel at the same position.
                    let mut cnt = 0usize;
                    let mut m = Script::new(base.clone(), bad.clone(), 10_000);
                    let st = run_rounds(&mut m, base[0], k, 30, &is_stop, &mut |_| {
                        cnt += 1;
                        cnt != p + 1
                    }, &mut |t| t, &mut || usize::MAX);
                    assert_eq!((cnt, st.finish), (p + 1, Finish::Cancel), "k={k} a={a} cancel at {p}");
                }
            }
        }
        assert!(stop_runs > 0);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4e_eos_mask_rows() {
        // (emitted_before 0..=5) x (min 0, 4) with n_rows 3: rows with emitted_before + r < min.
        let table_min4_n3 = [3usize, 3, 2, 1, 0, 0];
        for e in 0..=5usize {
            assert_eq!(super::q4e_eos_mask_rows(e, 0, 3), 0, "min 0, e={e}");
            assert_eq!(super::q4e_eos_mask_rows(e, 4, 3), table_min4_n3[e], "min 4, e={e}");
        }
        // Independent count over a grid; n_rows caps the result.
        for e in 0..=8usize {
            for min in [0usize, 1, 4, 7] {
                for n in 1..=5usize {
                    let want = (0..n).filter(|r| e + r < min).count();
                    assert_eq!(super::q4e_eos_mask_rows(e, min, n), want, "e={e} min={min} n={n}");
                }
            }
        }
        // Positive control: an off-by-one rule (`<=`) differs from the table at e=3.
        let wrong = |e: usize, min: usize, n: usize| (0..n).filter(|r| e + r <= min).count();
        assert_ne!(wrong(3, 4, 3), super::q4e_eos_mask_rows(3, 4, 3));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4e_eos_args_split() {
        // C-EOSARGS: (route_min, loop_min).
        assert_eq!(q4e_mtp_eos_args(4, true), (0, 4));
        assert_eq!(q4e_mtp_eos_args(4, false), (4, 4));
        assert_eq!(q4e_mtp_eos_args(0, true), (0, 0));
        assert_eq!(q4e_mtp_eos_args(0, false), (0, 0));
        // Positive control: a swapped pair is not the contract value.
        let (route, lp) = q4e_mtp_eos_args(4, true);
        assert_ne!((lp, route), q4e_mtp_eos_args(4, true));
        // `q4m_mtp_route` accepts route_min 0 (the loop applies the mask) and rejects the policy value.
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, true, false, 0, route), Ok(Q4mRoute::Solo));
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, true, false, 0, q4e_mtp_eos_args(4, false).0), Err("eos_mask"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn route_reasons_table() {
        // (head, conc, grammar, disable, greedy, logprobs, images, eos_mask_min) with one bit per reason, in
        // precedence order; `bad(i)` flips reason i from clear to firing.
        const CODES: [&str; 7] = ["no_head", "disable_mtp", "needs_grammar", "sampling", "logprobs", "images", "eos_mask"];
        let call = |bits: u32| {
            let f = |i: usize| bits & (1 << i) != 0;
            // max_concurrent 2: a visual row is an `images` fallback only above one slot
            q4m_mtp_route(!f(0), 2, false, false, f(2), f(1), !f(3), f(4), usize::from(f(5)), usize::from(f(6)))
        };
        assert_eq!(call(0), Ok(Q4mRoute::Scheduler));
        for (i, ci) in CODES.iter().enumerate() {
            assert_eq!(call(1 << i), Err(*ci), "reason {ci} alone");
            for (j, cj) in CODES.iter().enumerate().skip(i + 1) {
                assert_eq!(call((1 << i) | (1 << j)), Err(*ci), "{ci} paired with later {cj}");
            }
        }
        // every subset: the lowest set bit wins
        for bits in 1u32..128 {
            assert_eq!(call(bits), Err(CODES[bits.trailing_zeros() as usize]), "bits {bits:07b}");
        }
        // with the batch engine at max_concurrent > 1 the route is Batch, at 1 still Solo
        assert_eq!(q4m_mtp_route(true, 4, true, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Batch));
        assert_eq!(q4m_mtp_route(true, 1, true, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Solo));
        // control: a swapped precedence (later code first) would disagree with the table
        assert_ne!(call(0b11), Err(CODES[1]));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn route_ex_sampled_table() {
        let mut changed = [0usize; 3];
        for prio in [false, true] {
            for mc in [1usize, 2, 4] {
                for be in [false, true] {
                    for bits in 0u32..128 {
                        let f = |i: usize| bits & (1 << i) != 0;
                        let (head, gram, dis, greedy) = (!f(0), f(2), f(1), !f(3));
                        let (lp, imgs, eosm) = (f(4), usize::from(f(5)), usize::from(f(6)));
                        let old = q4m_mtp_route(head, mc, be, prio, gram, dis, greedy, lp, imgs, eosm);
                        let ex = |s| q4m_mtp_route_ex(head, mc, be, prio, gram, dis, greedy, s, lp, imgs, eosm);
                        assert_eq!(ex(false), old, "sampled off: prio {prio} mc {mc} be {be} bits {bits:07b}");
                        let got = ex(true);
                        if !greedy && old == Err("sampling") {
                            // The result is the one the same request gets when it is greedy: the route or the next term's.
                            let want = q4m_mtp_route(head, mc, be, prio, gram, dis, true, lp, imgs, eosm);
                            assert_eq!(got, want, "sampled: prio {prio} mc {mc} be {be} bits {bits:07b}");
                            if let Ok(route) = got {
                                changed[route as usize] += 1;
                            }
                        } else {
                            assert_eq!(got, old, "other term or greedy: prio {prio} mc {mc} be {be} bits {bits:07b}");
                        }
                    }
                }
            }
        }
        assert!(changed.iter().all(|&c| c > 0), "a route got no sampled row: {changed:?}");
        assert_eq!(q4m_mtp_route_ex(true, 1, false, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Solo));
        assert_eq!(q4m_mtp_route_ex(true, 4, true, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Batch));
        assert_eq!(q4m_mtp_route_ex(true, 4, false, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Scheduler));
        assert_eq!(q4m_mtp_route_ex(true, 4, true, false, false, false, false, true, true, 0, 0), Err("logprobs"));
        assert_eq!(q4m_mtp_route_ex(true, 1, false, false, false, false, false, true, true, 0, 0), Err("logprobs"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn draw_targets_feed_accept_round() {
        let no_stop = |_: u32| false;
        for k in 0..=K_MAX {
            let drafts: Vec<u32> = (0..k as u32).map(|i| 100 + i).collect();
            for a in 0..=k {
                let bonus = 900;
                let targets = draw_targets(&drafts, a, bonus);
                assert_eq!(targets.len(), k + 1, "k={k} a={a}");
                let r = accept_round(&drafts, &targets, 1000, &no_stop);
                let want: Vec<u32> = drafts[..a].iter().copied().chain([bonus]).collect();
                assert_eq!((r.n_accepted, r.emit, r.finish), (a, want, None), "k={k} a={a}");
                // positive control: a different accept length is visible in the targets
                if a < k {
                    assert_ne!(accept_round(&drafts, &draw_targets(&drafts, a + 1, bonus), 1000, &no_stop).n_accepted, a);
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn route_prio_mc1_table() {
        // copy of the pre-change body (no `priority_on`), with the image rule of the visual solo route
        #[allow(clippy::too_many_arguments)]
        fn pre_change(
            head: bool,
            max_concurrent: usize,
            batch_engine: bool,
            needs_grammar: bool,
            disable_mtp: bool,
            greedy: bool,
            want_logprobs: bool,
            n_images: usize,
            eos_mask_min: usize,
        ) -> Result<Q4mRoute, &'static str> {
            if !head {
                return Err("no_head");
            }
            if disable_mtp {
                return Err("disable_mtp");
            }
            if needs_grammar {
                return Err("needs_grammar");
            }
            if !greedy {
                return Err("sampling");
            }
            if want_logprobs {
                return Err("logprobs");
            }
            if n_images > 0 && max_concurrent > 1 {
                return Err("images");
            }
            if eos_mask_min > 0 {
                return Err("eos_mask");
            }
            Ok(match (max_concurrent > 1, batch_engine) {
                (false, _) => Q4mRoute::Solo,
                (true, true) => Q4mRoute::Batch,
                (true, false) => Q4mRoute::Scheduler,
            })
        }
        for prio in [false, true] {
            for mc in [1usize, 2, 4] {
                for be in [false, true] {
                    for bits in 0u32..128 {
                        let f = |i: usize| bits & (1 << i) != 0;
                        let got = q4m_mtp_route(!f(0), mc, be, prio, f(2), f(1), !f(3), f(4), usize::from(f(5)), usize::from(f(6)));
                        let old = pre_change(!f(0), mc, be, f(2), f(1), !f(3), f(4), usize::from(f(5)), usize::from(f(6)));
                        if !prio {
                            assert_eq!(got, old, "flag off must equal pre-change: mc {mc} be {be} bits {bits:07b}");
                        }
                        if bits == 0 {
                            let want = match (mc, prio) {
                                (1, true) => Q4mRoute::Scheduler,
                                (1, false) => Q4mRoute::Solo,
                                (_, _) if be => Q4mRoute::Batch,
                                _ => Q4mRoute::Scheduler,
                            };
                            assert_eq!(got, Ok(want), "prio {prio} mc {mc} be {be}");
                        } else {
                            // Err codes are unchanged by the flag. A visual row at mc 1 is the one Ok case besides bits 0
                            // (Solo without the flag); with the flag the policy answers Scheduler and the engine's route
                            // match keeps the visual row on AR (no vision prefill on the scheduler MTP route).
                            let want = match old {
                                Ok(Q4mRoute::Solo) if prio && mc == 1 => Ok(Q4mRoute::Scheduler),
                                other => other,
                            };
                            assert_eq!(got, want, "Err codes unchanged by the flag: prio {prio} mc {mc} be {be} bits {bits:07b}");
                        }
                    }
                }
            }
        }
        // control: the flag changes the mc 1 answer (a predicate ignoring it would fail here)
        assert_ne!(
            q4m_mtp_route(true, 1, false, true, false, false, true, false, 0, 0),
            q4m_mtp_route(true, 1, false, false, false, false, true, false, 0, 0)
        );
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn route_sched_at_mc_gt_1() {
        for mc in [2usize, 3, 4, 16] {
            assert_eq!(q4m_mtp_route(true, mc, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Scheduler), "mc {mc}");
        }
        // control: the solo answer differs, and a firing reason still wins over the Scheduler route
        assert_ne!(q4m_mtp_route(true, 2, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Solo));
        assert_eq!(q4m_mtp_route(true, 4, false, false, false, false, false, false, 0, 0), Err("sampling"));
        assert_eq!(q4m_mtp_route(false, 4, false, false, false, false, true, false, 0, 0), Err("no_head"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn route_solo_at_mc_1() {
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Solo));
        assert_ne!(q4m_mtp_route(true, 1, false, false, false, false, true, false, 0, 0), Ok(Q4mRoute::Scheduler));
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, true, true, false, 0, 0), Err("disable_mtp"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn route_reason_precedence() {
        // at mc > 1 the same seven codes apply in the same order; `concurrency` no longer exists
        let all = q4m_mtp_route(false, 4, false, false, true, true, false, true, 1, 1);
        assert_eq!(all, Err("no_head"));
        assert_eq!(q4m_mtp_route(true, 4, false, false, true, true, false, true, 1, 1), Err("disable_mtp"));
        assert_eq!(q4m_mtp_route(true, 4, false, false, true, false, false, true, 1, 1), Err("needs_grammar"));
        assert_eq!(q4m_mtp_route(true, 4, false, false, false, false, false, true, 1, 1), Err("sampling"));
        assert_eq!(q4m_mtp_route(true, 4, false, false, false, false, true, true, 1, 1), Err("logprobs"));
        assert_eq!(q4m_mtp_route(true, 4, false, false, false, false, true, false, 1, 1), Err("images"));
        assert_eq!(q4m_mtp_route(true, 4, false, false, false, false, true, false, 0, 1), Err("eos_mask"));
        assert_ne!(all, Err("concurrency"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4m_mtp_route_accepts_greedy_image() {
        // greedy, no logprobs, one image at max_concurrent 1 opens the solo MTP route
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, true, false, 1, 0), Ok(Q4mRoute::Solo));
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, true, false, 3, 0), Ok(Q4mRoute::Solo));
        // a logprobs image request stays AR
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, true, true, 1, 0), Err("logprobs"));
        // control: a sampled image request stays AR
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, false, false, 1, 0), Err("sampling"));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4m_mtp_route_visual_mc_gt1_stays_ar() {
        for mc in [2usize, 4] {
            for be in [false, true] {
                assert_eq!(q4m_mtp_route(true, mc, be, false, false, false, true, false, 1, 0), Err("images"), "mc {mc} be {be}");
            }
        }
        // control: the same request without an image takes an MTP route at mc 2
        assert!(q4m_mtp_route(true, 2, true, false, false, false, true, false, 0, 0).is_ok());
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn k_parse() {
        assert_eq!(parse_k_value(None), Ok(2));
        assert_eq!(parse_k_value(Some("1")), Ok(1));
        assert_eq!(parse_k_value(Some("2")), Ok(2));
        assert_eq!(parse_k_value(Some("4")), Ok(4));
        for bad in ["0", "5", "x", "", "-1", "1.5", "99"] {
            assert_eq!(parse_k_value(Some(bad)), Err(bad.to_string()), "{bad:?}");
        }
        // control: a parser that accepted 5 would break the K_MAX bound the verify scratch relies on
        assert_eq!(K_MAX, 4);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn prefix_hash_rows() {
        assert_eq!(prefix_hash(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(prefix_hash(&[1, 2, 3]), prefix_hash(&[1, 2, 3]));
        assert_ne!(prefix_hash(&[1, 2, 3]), prefix_hash(&[1, 2, 4]));
        assert_ne!(prefix_hash(&[1, 2]), prefix_hash(&[2, 1]));
        // control: FNV-1a 64 of the single byte 0x61 is 0xaf63dc4c8601ec8c (one u32 = 4 bytes, so check the byte loop)
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h ^= 0x61;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        assert_eq!(h, 0xaf63_dc4c_8601_ec8c);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn head_exact_rows() {
        assert!(head_exact(true, true, 128, 128, 64, false), "aligned");
        assert!(head_exact(true, true, 100, 128, 64, false), "unaligned, block shared (reuse > snap)");
        assert!(head_exact(true, true, 100, 100, 64, true), "unaligned, tail copied");
        assert!(!head_exact(true, true, 100, 100, 64, false), "unaligned, neither");
        assert!(!head_exact(false, true, 128, 128, 64, false), "head rows not published");
        assert!(!head_exact(true, false, 128, 128, 64, false), "no carry row");
        assert!(!head_exact(true, true, 0, 0, 64, false), "snap 0");
        assert!(!head_exact(true, true, 128, 128, 0, false), "page 0");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn reuse_len_rows() {
        assert_eq!(reuse_len(5120, 4096), 5120);
        assert_eq!(reuse_len(5120, 5290), 5290);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn settle_keep_rows() {
        assert_eq!(settle_keep(2, 1, 1, true), 2, "K=1 stop at the bonus");
        assert_eq!(settle_keep(2, 0, 0, true), 1, "K=1 d1 rejected, bonus is the stop");
        assert_eq!(settle_keep(3, 2, 1, true), 2, "K=2 stop at d2");
        assert_eq!(settle_keep(3, 2, 1, false), 2, "Length after e=1 of a=2");
        assert_eq!(settle_keep(3, 2, 3, false), 3, "Length after e=3 (bonus) of a=2");
        // control: ignoring the cap by `a` would keep the bonus too
        assert_ne!(settle_keep(3, 2, 3, false), 4);
    }

    /// Records the order of `mtp_batch` / `mtp_chain` calls and the tokens they got.
    struct CallLog {
        calls: Vec<(char, Vec<u32>)>,
    }
    impl HostDraftChain for CallLog {
        fn mtp_batch(&mut self, toks: &[u32]) -> u32 {
            self.calls.push(('b', toks.to_vec()));
            100
        }
        fn mtp_chain(&mut self, tok: u32) -> u32 {
            self.calls.push(('c', vec![tok]));
            tok + 1
        }
    }
    impl Q4mSpecModel for CallLog {
        fn room(&self) -> usize {
            usize::MAX
        }
        fn mtp_drafts(&mut self, f: &[u32], k: usize) -> Vec<u32> {
            host_chain_drafts(self, f, k)
        }
        fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
            vec![0; ids.len()]
        }
        fn rollback_replay(&mut self, _accepted: &[u32]) {}
    }

    /// WP-S1q26b U1: `host_chain_drafts` is the old batch-then-chain host loop (same calls, same drafts).
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn host_chain_drafts_equals_loop() {
        let feed = vec![7u32, 8, 9];
        for k in 1..=4usize {
            let mut m = CallLog { calls: Vec::new() };
            let got = host_chain_drafts(&mut m, &feed, k);
            let mut want_calls = vec![('b', feed.clone())];
            let mut want = vec![100u32];
            for j in 1..k {
                want_calls.push(('c', vec![want[j - 1]]));
                want.push(want[j - 1] + 1);
            }
            assert_eq!(got, want, "k={k}: drafts");
            assert_eq!(m.calls, want_calls, "k={k}: call sequence");
            assert_eq!(got.len(), k);
        }
        println!("RAN host_chain_drafts k=1..4");
    }

    /// Records catch_up / settle calls on top of the scripted model.
    struct Rec {
        inner: Script,
        catch_ups: Vec<Vec<u32>>,
        settles: Vec<usize>,
    }
    impl Q4mSpecModel for Rec {
        fn room(&self) -> usize {
            self.inner.room()
        }
        fn mtp_drafts(&mut self, f: &[u32], k: usize) -> Vec<u32> {
            host_chain_drafts(&mut self.inner, f, k)
        }
        fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
            self.inner.verify(ids)
        }
        fn rollback_replay(&mut self, accepted: &[u32]) {
            self.inner.rollback_replay(accepted)
        }
        fn catch_up(&mut self, toks: &[u32]) {
            self.catch_ups.push(toks.to_vec());
        }
        fn settle(&mut self, keep: usize) {
            self.settles.push(keep);
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn run_rounds_settle_and_catch_up() {
        let n = 50usize;
        let base: Vec<u32> = (0..n).map(|i| 10 + i as u32).collect();
        let mk = |ar: &Vec<u32>| Rec { inner: Script::new(ar.clone(), vec![false; n], 10_000), catch_ups: vec![], settles: vec![] };
        // K=2, stop on the second draft (ar index 2): settle(2)
        let mut ar = base.clone();
        ar[2] = STOPS[0];
        let mut m = mk(&ar);
        let st = run_rounds(&mut m, ar[0], 2, 20, &is_stop, &mut |_| true, &mut |t| t, &mut || usize::MAX);
        assert_eq!((st.finish, m.settles.clone()), (Finish::Stop, vec![2]));
        // control: a stop on the first draft keeps the pending token only
        let mut ar2 = base.clone();
        ar2[1] = STOPS[0];
        let mut m = mk(&ar2);
        run_rounds(&mut m, ar2[0], 2, 20, &is_stop, &mut |_| true, &mut |t| t, &mut || usize::MAX);
        assert_eq!(m.settles, vec![1], "stop at d1: keep the pending token only");
        // max_new == 1: k_eff = 0, one catch_up call with the feed, the Length end keeps the pending token only
        let mut m = mk(&base);
        let st = run_rounds(&mut m, base[0], 2, 1, &is_stop, &mut |_| true, &mut |t| t, &mut || usize::MAX);
        assert_eq!((st.finish, m.catch_ups.clone()), (Finish::Length, vec![vec![base[0]]]));
        assert_eq!(m.settles, vec![1]);
        // cancel: no settle
        let mut m = mk(&base);
        let mut cnt = 0;
        let st = run_rounds(&mut m, base[0], 2, 20, &is_stop, &mut |_| {
            cnt += 1;
            cnt < 2
        }, &mut |t| t, &mut || usize::MAX);
        assert_eq!(st.finish, Finish::Cancel);
        assert!(m.settles.is_empty(), "cancel publishes nothing, so nothing settles");
    }

    /// Model that accepts every draft (AR[i] = 10 + i) and records the verify ids and the mtp_batch feeds.
    struct SubModel {
        fed: usize,
        verify_ids: Vec<Vec<u32>>,
        feeds: Vec<Vec<u32>>,
        catch_ups: usize,
    }
    impl HostDraftChain for SubModel {
        fn mtp_batch(&mut self, toks: &[u32]) -> u32 {
            self.feeds.push(toks.to_vec());
            10 + self.fed as u32 + 1
        }
        fn mtp_chain(&mut self, tok: u32) -> u32 {
            tok + 1
        }
    }
    impl Q4mSpecModel for SubModel {
        fn room(&self) -> usize {
            10_000
        }
        fn catch_up(&mut self, _toks: &[u32]) {
            self.catch_ups += 1;
        }
        fn mtp_drafts(&mut self, f: &[u32], k: usize) -> Vec<u32> {
            host_chain_drafts(self, f, k)
        }
        fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
            self.verify_ids.push(ids.to_vec());
            let q = self.fed;
            self.fed += ids.len();
            (0..ids.len()).map(|i| 10 + (q + i + 1) as u32).collect()
        }
        fn rollback_replay(&mut self, _accepted: &[u32]) {}
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn run_rounds_bonus_hook_feeds_substituted_bonus() {
        const CLOSE: u32 = 7777;
        let mk = || SubModel { fed: 0, verify_ids: vec![], feeds: vec![], catch_ups: 0 };
        // K=2, max_new 9 = three full rounds of 3 tokens; the hook maps the round-2 bonus to CLOSE.
        let mut m = mk();
        let mut got = Vec::new();
        let mut calls = Vec::new();
        let st = run_rounds(&mut m, 10, 2, 9, &is_stop, &mut |t| { got.push(t); true }, &mut |t| {
            calls.push(t);
            if calls.len() == 2 { CLOSE } else { t }
        }, &mut || usize::MAX);
        assert_eq!(st.finish, Finish::Length);
        assert_eq!(got, vec![11, 12, 13, 14, 15, CLOSE, 17, 18, 19], "emitted sequence carries CLOSE at the round-2 bonus");
        assert_eq!(calls, vec![13, 16], "the hook sees only the bonus of rounds that do not finish (round 3 ends with Length)");
        assert_eq!(m.verify_ids[2][0], CLOSE, "next round verifies the substituted anchor");
        assert_eq!(m.feeds[2].last(), Some(&CLOSE), "next mtp_batch feed ends with the substituted bonus");
        // positive control: the identity hook leaves the original bonus in place
        let mut m = mk();
        run_rounds(&mut m, 10, 2, 9, &is_stop, &mut |_| true, &mut |t| t, &mut || usize::MAX);
        assert_eq!(m.verify_ids[2][0], 16);
        assert_ne!(m.verify_ids[2][0], CLOSE, "control: without the hook the anchor is not CLOSE");
        // a round that ends with Stop does not call the hook for the bonus
        let mut m = mk();
        let mut n = 0;
        let st = run_rounds(&mut m, 10, 2, 20, &|t| t == 12, &mut |_| true, &mut |t| { n += 1; t }, &mut || usize::MAX);
        assert_eq!((st.finish, n), (Finish::Stop, 0));
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn run_rounds_draft_cap_bounds_k_eff() {
        const CLOSE: u32 = 7777;
        let mk = || SubModel { fed: 0, verify_ids: vec![], feeds: vec![], catch_ups: 0 };
        // k=3: cap closure yields 1, then 0, then MAX; max_new 7 = 2 + 1 + 4 tokens.
        let mut m = mk();
        let mut caps = vec![usize::MAX, 0, 1].into_iter().collect::<Vec<_>>();
        let mut calls = Vec::new();
        let st = run_rounds(&mut m, 10, 3, 7, &is_stop, &mut |_| true, &mut |t| {
            calls.push(t);
            if calls.len() == 2 { CLOSE } else { t }
        }, &mut || caps.pop().unwrap_or(usize::MAX));
        assert_eq!(st.finish, Finish::Length);
        let lens: Vec<usize> = m.verify_ids.iter().map(Vec::len).collect();
        assert_eq!(lens, vec![2, 1, 4], "round verify widths follow the cap: 1 draft, 0 drafts, full k");
        assert_eq!(m.feeds.len(), 2, "round 2 (cap 0) makes no mtp_batch call");
        assert_eq!(m.catch_ups, 1, "round 2 (cap 0) takes the catch_up branch");
        assert_eq!(m.verify_ids[2][0], CLOSE, "the cap-0 round's bonus goes through the hook and is the next anchor");
        // positive control: with no cap round 1 verifies the full k
        let mut m = mk();
        run_rounds(&mut m, 10, 3, 7, &is_stop, &mut |_| true, &mut |t| t, &mut || usize::MAX);
        assert_eq!(m.verify_ids[0].len(), 4, "control: uncapped round 1 has k + 1 ids");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn carry_lru() {
        let mut c = Q4mCarry::new();
        c.put(1, 64, vec![1.0]);
        assert!(c.is_empty(), "cap 0 stores nothing");
        c.set_cap(2);
        c.put(1, 64, vec![1.0]);
        c.put(2, 128, vec![2.0]);
        assert_eq!(c.get(1, 64), Some(vec![1.0])); // refreshes (1, 64)
        c.put(3, 192, vec![3.0]); // evicts the oldest: (2, 128)
        assert_eq!(c.len(), 2);
        assert_eq!(c.get(2, 128), None);
        assert!(c.contains(1, 64) && c.contains(3, 192));
        // same hash, other position is another key
        assert_eq!(c.get(1, 128), None);
        // put on an existing key replaces the row
        c.put(1, 64, vec![9.0]);
        assert_eq!(c.get(1, 64), Some(vec![9.0]));
        assert_eq!(c.len(), 2);
        c.set_cap(1);
        assert_eq!(c.len(), 1);
        assert!(c.contains(1, 64), "the most recent row survives a shrink");
    }

    // ---- WP-S1q32h: sampled picker (U1 lossless, U2 seed parity) and the q4e route (U3) ----

    use super::super::eos_mask::{apply_stop_mask as t_apply_stop_mask, eos_mask_min_tokens_for_model, masked_stop_ids as t_masked_stop_ids};
    use laiath_sampling::{argmax, row_prob, sample_row as t_sample_row};

    fn mix(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Row logits as a pure function of the prefix: a peak on a prefix-dependent id plus noise; `bias` adds to one id.
    fn ctx_logits(ctx: &[u32], vocab: usize, bias: Option<(u32, f32)>) -> Vec<f32> {
        let n = ctx.len();
        let a = ctx[n - 1] as u64;
        let b = if n > 1 { ctx[n - 2] as u64 } else { 0 };
        let h = mix(a * 1_000_003 + b * 131 + 7);
        let peak = (h % vocab as u64) as usize;
        let mut l: Vec<f32> = (0..vocab).map(|v| (mix(h ^ ((v as u64) << 17)) % 1000) as f32 / 1000.0 * 2.0).collect();
        l[peak] += 4.0;
        if let Some((id, d)) = bias {
            l[id as usize] += d;
        }
        l
    }

    fn pick_stop(arch: ModelArch, name: &str, eos: u32, extra: Vec<u32>) -> StopMask {
        StopMask { arch, model_name: name.to_string(), eos, extra }
    }

    use super::super::config::ModelArch;

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn sampled_pick_lossless() {
        const VOC: usize = 64;
        const N: usize = 200_000;
        let params = SamplingParams { temperature: 0.9, top_p: 0.9, top_k: 0, presence_penalty: 0.3, frequency_penalty: 0.2 };
        let history = vec![5u32, 7, 7, 9];
        let emitted = 5usize;
        // three fixed rows, peaked enough that a draft is accepted a good share of the time
        let mut rows0: Vec<f32> = Vec::new();
        for i in 0..3u64 {
            rows0.extend(ctx_logits(&[3 + i as u32, 11, 20 + i as u32], VOC, None));
        }
        // drafts: the most probable id of row i given history + drafts[..i]
        let mut drafts: Vec<u32> = Vec::new();
        for i in 0..2usize {
            let mut h = history.clone();
            h.extend_from_slice(&drafts);
            let row = &rows0[i * VOC..(i + 1) * VOC];
            let best = (0..VOC as u32).max_by(|&a, &b| row_prob(&params, row, &h, a).partial_cmp(&row_prob(&params, row, &h, b)).unwrap()).unwrap();
            drafts.push(best);
        }
        let hist_of = |i: usize| -> Vec<u32> {
            let mut h = history.clone();
            h.extend_from_slice(&drafts[..i]);
            h
        };
        let expect = |i: usize| -> Vec<f64> { (0..VOC as u32).map(|t| row_prob(&params, &rows0[i * VOC..(i + 1) * VOC], &hist_of(i), t)).collect() };
        let exp: Vec<Vec<f64>> = (0..3).map(expect).collect();
        for e in &exp {
            assert!((e.iter().sum::<f64>() - 1.0).abs() < 1e-3);
        }

        let mut picker = SampledPicker::new(params, history.clone(), 0xDEAD_BEEF_1234_5678, pick_stop(ModelArch::Qwen4Moe, "", 63, vec![]));
        let mut hist = vec![vec![0usize; VOC]; 3];
        let mut reached = [0usize; 3];
        for _ in 0..N {
            let mut rows = rows0.clone();
            let t = picker.pick(&mut rows, VOC, &drafts, emitted);
            assert_eq!(t.len(), 3);
            for i in 0..3 {
                if t[i] != u32::MAX {
                    reached[i] += 1;
                    hist[i][t[i] as usize] += 1;
                    if i < 2 && t[i] != drafts[i] {
                        assert!(t[i + 1..].iter().all(|&x| x == u32::MAX), "targets after the first mismatch are MAX: {t:?}");
                    }
                } else {
                    assert!(i > 0 && t[i - 1] != drafts[i - 1], "MAX only after a mismatch: {t:?}");
                }
            }
        }
        assert_eq!(reached[0], N);
        // per-position emitted histogram == the exact distribution, and == a direct sample_row histogram (4 sigma)
        let mut st = 0x1357_9BDF_2468_ACE0u64;
        for i in 0..3 {
            let n = reached[i] as f64;
            let mut direct = vec![0usize; VOC];
            for _ in 0..reached[i] {
                let mut l = rows0[i * VOC..(i + 1) * VOC].to_vec();
                direct[t_sample_row(&params, &mut l, &hist_of(i), &mut st) as usize] += 1;
            }
            for tok in 0..VOC {
                let p = exp[i][tok];
                let sd = (n * p * (1.0 - p)).sqrt();
                assert!((hist[i][tok] as f64 - n * p).abs() <= 4.0 * sd + 1.0, "pos {i} tok {tok}: picker {} vs expected {:.1} (sd {sd:.1})", hist[i][tok], n * p);
                assert!((direct[tok] as f64 - n * p).abs() <= 4.0 * sd + 1.0, "pos {i} tok {tok}: direct {} vs expected {:.1}", direct[tok], n * p);
                let (a, b) = (hist[i][tok] as f64, direct[tok] as f64);
                assert!((a - b).abs() <= 4.0 * (a + b).sqrt() + 1.0, "pos {i} tok {tok}: picker {a} vs direct {b}");
            }
        }
        // accept rate of d_1 == row_prob(d_1) (4 sigma)
        let acc0 = hist[0][drafts[0] as usize] as f64;
        let p0 = row_prob(&params, &rows0[..VOC], &hist_of(0), drafts[0]);
        let sd0 = (N as f64 * p0 * (1.0 - p0)).sqrt();
        assert!((acc0 - N as f64 * p0).abs() <= 4.0 * sd0 + 1.0, "accept d_1: {acc0} vs {:.1}", N as f64 * p0);
        // the second draft is reached exactly when d_1 was accepted
        assert_eq!(reached[1] as f64, acc0);
        assert!(p0 > 0.05 && p0 < 0.95, "control: a non-degenerate accept rate, got {p0}");
        println!("RAN sampled_pick_lossless accept_d1={:.4} reached={reached:?}", acc0 / N as f64);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn sampled_pick_masked_row_never_yields_masked_id() {
        const VOC: usize = 48;
        let eos = 3u32;
        let params = SamplingParams { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, frequency_penalty: 0.0 };
        let stop = pick_stop(ModelArch::Qwen4Exp, "q", eos, vec![]);
        let min = eos_mask_min_tokens_for_model(&ModelArch::Qwen4Exp, "q");
        let mut rows0: Vec<f32> = Vec::new();
        for i in 0..3u32 {
            rows0.extend(ctx_logits(&[1 + i, 2], VOC, Some((eos, 6.0)))); // eos is the top-mass id of every row
        }
        let drafts = [10u32, 11];
        let mut picker = SampledPicker::new(params, vec![], 99, stop.clone());
        let mut masked_rows = 0usize;
        let mut eos_seen_unmasked = 0usize;
        for round in 0..20_000usize {
            // emitted 0: rows 0..3 have generated index 0..2; later rounds: past the mask
            let emitted = if round % 2 == 0 { 0 } else { min + 10 };
            let mut rows = rows0.clone();
            let t = picker.pick(&mut rows, VOC, &drafts, emitted);
            for (i, &y) in t.iter().enumerate() {
                if y == u32::MAX {
                    continue;
                }
                if t_masked_stop_ids(&ModelArch::Qwen4Exp, "q", emitted + i, eos, &[]).contains(&y) {
                    panic!("row {i} at emitted {emitted} yielded the masked id {y}");
                }
                if emitted + i < min {
                    masked_rows += 1;
                    assert_ne!(y, eos);
                } else if y == eos {
                    eos_seen_unmasked += 1;
                }
            }
        }
        // positive control: with no mask (generated index past min) the same rows do yield eos, and masked rows were exercised
        assert!(min > 0 && masked_rows > 0, "the mask policy of the arch is active (min {min})");
        assert!(eos_seen_unmasked > 0, "control: eos is the top-mass id and appears when unmasked");
        // the first token: mask at generated 0
        let mut l = rows0[..VOC].to_vec();
        let mut p0 = SampledPicker::new(params, vec![], 5, stop);
        for _ in 0..200 {
            l.copy_from_slice(&rows0[..VOC]);
            assert_ne!(p0.first(&mut l), eos);
        }
        println!("RAN sampled_pick_masked masked_rows={masked_rows} eos_unmasked={eos_seen_unmasked}");
    }

    /// A model whose verify rows are a pure function of the prefix, owning a `SampledPicker` (the Q4eSpec shape).
    struct SpecMock {
        vocab: usize,
        trunk: Vec<u32>,
        before: usize,
        emitted: usize,
        picker: SampledPicker,
        bias: Option<(u32, f32)>,
    }

    impl Q4mSpecModel for SpecMock {
        fn room(&self) -> usize {
            usize::MAX / 2
        }
        fn mtp_drafts(&mut self, feed: &[u32], k: usize) -> Vec<u32> {
            let mut ctx = self.trunk.clone();
            ctx.push(*feed.last().unwrap());
            let mut drafts = Vec::new();
            for j in 0..k {
                let mut d = argmax(&ctx_logits(&ctx, self.vocab, self.bias));
                if (ctx.len() + j) % 5 == 2 {
                    d = (d + 1) % self.vocab as u32; // periodic perturbation: some drafts are not the argmax
                }
                drafts.push(d);
                ctx.push(d);
            }
            drafts
        }
        fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
            self.before = self.trunk.len();
            let mut rows = Vec::with_capacity(ids.len() * self.vocab);
            let mut ctx = self.trunk.clone();
            for &t in ids {
                ctx.push(t);
                rows.extend(ctx_logits(&ctx, self.vocab, self.bias));
            }
            let targets = self.picker.pick(&mut rows, self.vocab, &ids[1..], self.emitted);
            self.trunk.extend_from_slice(ids);
            targets
        }
        fn rollback_replay(&mut self, accepted: &[u32]) {
            self.trunk.truncate(self.before);
            self.trunk.extend_from_slice(accepted);
        }
        fn on_emit(&mut self, _row: usize, tok: u32) {
            self.picker.push(tok);
            self.emitted += 1;
        }
    }

    struct ParityCfg {
        name: &'static str,
        arch: ModelArch,
        model: &'static str,
        params: SamplingParams,
        eos: u32,
        extra: Vec<u32>,
        bias: Option<(u32, f32)>,
    }

    const PVOC: usize = 48;
    const PTOTAL: usize = 40;

    fn parity_prompt() -> Vec<u32> {
        vec![5, 9, 2, 17]
    }

    fn parity_is_stop(c: &ParityCfg, t: u32) -> bool {
        t == c.eos || c.extra.contains(&t)
    }

    /// The AR loop: row sampler + the same stop mask per step, same seed.
    fn parity_ar(c: &ParityCfg, seed: u64) -> Vec<u32> {
        let mut ctx = parity_prompt();
        let (mut hist, mut out, mut st) = (Vec::new(), Vec::new(), seed);
        for n in 0..PTOTAL {
            let mut row = ctx_logits(&ctx, PVOC, c.bias);
            t_apply_stop_mask(&mut row, &t_masked_stop_ids(&c.arch, c.model, n, c.eos, &c.extra));
            let t = t_sample_row(&c.params, &mut row, &hist, &mut st);
            out.push(t);
            hist.push(t);
            ctx.push(t);
            if parity_is_stop(c, t) {
                break;
            }
        }
        out
    }

    fn parity_mtp(c: &ParityCfg, seed: u64, k: usize) -> (Vec<u32>, MtpRunStats) {
        let mut picker = SampledPicker::new(c.params, Vec::new(), seed, pick_stop(c.arch, c.model, c.eos, c.extra.clone()));
        let mut row = ctx_logits(&parity_prompt(), PVOC, c.bias);
        let first = picker.first(&mut row);
        picker.push(first);
        let mut out = vec![first];
        let mut stats = MtpRunStats { rounds: 0, drafted: 0, accepted: 0, max_run: 0, accept_hist: [0; K_MAX + 1], finish: Finish::Length };
        if !parity_is_stop(c, first) {
            let mut m = SpecMock { vocab: PVOC, trunk: parity_prompt(), before: 0, emitted: 1, picker, bias: c.bias };
            stats = run_rounds(&mut m, first, k, PTOTAL - 1, &|t| parity_is_stop(c, t), &mut |t| {
                out.push(t);
                true
            }, &mut |t| t, &mut || usize::MAX);
        }
        (out, stats)
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn sampled_seed_parity() {
        let p = |t: f32, tp: f32, tk: usize, pr: f32, fr: f32| SamplingParams { temperature: t, top_p: tp, top_k: tk, presence_penalty: pr, frequency_penalty: fr };
        let cfgs = vec![
            ParityCfg { name: "pen", arch: ModelArch::Qwen4Moe, model: "x", params: p(0.8, 0.9, 0, 0.3, 0.2), eos: 47, extra: vec![], bias: None },
            ParityCfg { name: "stop", arch: ModelArch::Qwen4Moe, model: "x", params: p(0.9, 1.0, 20, 0.0, 0.0), eos: 1, extra: vec![6], bias: Some((6, 2.5)) },
            ParityCfg { name: "eosmask", arch: ModelArch::Qwen4Exp, model: "q", params: p(0.8, 0.95, 0, 0.0, 0.0), eos: 3, extra: vec![], bias: Some((3, 9.0)) },
            ParityCfg { name: "topk1pen", arch: ModelArch::Qwen4Moe, model: "x", params: p(0.7, 1.0, 1, 1.0, 0.0), eos: 47, extra: vec![], bias: None },
        ];
        let (mut drafted, mut accepted, mut stops, mut runs, mut masked_ok) = (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut diff_seed_differs = false;
        for c in &cfgs {
            for k in 1..=4usize {
                for seed in 1..=10u64 {
                    let seed = seed * 0x1_0000_0001 + 7;
                    let ar = parity_ar(c, seed);
                    let (mtp, st) = parity_mtp(c, seed, k);
                    assert_eq!(mtp, ar, "cfg {} k={k} seed={seed}: MTP != AR", c.name);
                    drafted += st.drafted;
                    accepted += st.accepted;
                    runs += 1;
                    if st.finish == Finish::Stop || (st.rounds == 0 && ar.len() < PTOTAL) {
                        stops += 1;
                    }
                    // the EOS mask: no stop id inside the masked window of a 4-min arch
                    let min = eos_mask_min_tokens_for_model(&c.arch, c.model);
                    if c.name == "eosmask" && min > 0 {
                        assert!(ar.iter().take(min).all(|&t| t != c.eos), "eos inside the mask window: {ar:?}");
                        masked_ok += 1;
                    }
                    // positive control: another seed gives other tokens (the equality is not vacuous)
                    if parity_mtp(c, seed + 1, k).0 != ar {
                        diff_seed_differs = true;
                    }
                }
            }
        }
        assert!(runs == cfgs.len() * 4 * 10);
        assert!(drafted > 0 && accepted > 0 && accepted < drafted, "both accepted and rejected drafts occur ({accepted}/{drafted})");
        assert!(stops > 0, "some run ends on a stop id");
        assert!(masked_ok > 0, "the eos mask window was checked");
        assert!(diff_seed_differs, "control: a different seed changes the tokens");
        println!("RAN sampled_seed_parity runs={runs} accepted={accepted}/{drafted} stops={stops}");
    }

    /// The device draw gives the host pick's targets and leaves the same RNG state, over rows whose top-mass id is a
    /// stop id (masked at generated 0, drawable past the mask window), with penalties on.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn sampled_picker_pick_device_matches_pick() {
        const VOC: usize = 4096;
        let gpu = laiath_kernels::gpu::GpuDevice::init().expect("this test needs a GPU");
        let eos = 3u32;
        let params = SamplingParams { temperature: 0.3, top_p: 0.95, top_k: 0, presence_penalty: 0.4, frequency_penalty: 0.2 };
        let min = eos_mask_min_tokens_for_model(&ModelArch::Qwen4Exp, "q");
        assert!(min > 0, "the mask policy of the arch is active");
        let mut rows0: Vec<f32> = Vec::new();
        for i in 0..3u32 {
            rows0.extend(ctx_logits(&[1 + i, 2], VOC, Some((eos, 6.0))));
        }
        // drafts: the best unmasked id of rows 0 and 1, so that some rounds accept them
        let best = |i: usize| -> u32 {
            let mut row = rows0[i * VOC..(i + 1) * VOC].to_vec();
            row[eos as usize] = f32::NEG_INFINITY;
            argmax(&row)
        };
        let drafts = [best(0), best(1)];
        let dev = crate::spec_decode::verify_rows::upload_rows(&gpu, &rows0).expect("upload rows");
        let history = vec![5u32, 7, 7, drafts[0]];
        let (mut accepted_rounds, mut rejected_rounds, mut eos_drawn) = (0usize, 0usize, 0usize);
        for seed in 1..=16u64 {
            for emitted in [0, min + 10] {
                let stop = pick_stop(ModelArch::Qwen4Exp, "q", eos, vec![]);
                let mut host = SampledPicker::new(params, history.clone(), seed, stop);
                let mut device = host.clone();
                // two rounds, so that the second one starts from the advanced RNG state
                for round in 0..2 {
                    let want = host.pick(&mut rows0.clone(), VOC, &drafts, emitted);
                    let got = device.pick_device(&gpu, dev.as_ptr(), VOC, &drafts, emitted).expect("device draw");
                    assert_eq!(got, want, "seed {seed} emitted {emitted} round {round}");
                    assert_eq!(device.rng_state(), host.rng_state(), "seed {seed} emitted {emitted} round {round}");
                    accepted_rounds += usize::from(got[0] == drafts[0]);
                    rejected_rounds += usize::from(got[0] != drafts[0]);
                    eos_drawn += got.iter().filter(|&&t| t == eos).count();
                    assert!(
                        got.iter().enumerate().all(|(i, &t)| emitted + i >= min || t != eos),
                        "masked stop id drawn at emitted {emitted}: {got:?}"
                    );
                }
            }
        }
        // controls: both accept outcomes occur, and the masked id is drawn once the mask window is over
        assert!(accepted_rounds > 0 && rejected_rounds > 0, "accepted {accepted_rounds}, rejected {rejected_rounds}");
        assert!(eos_drawn > 0, "eos is the top-mass id and appears when unmasked");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn q4e_route_equals_q4m_greedy() {
        // 2^7 combinations of the seven q4e route inputs
        for bits in 0u32..128 {
            let f = |i: usize| bits & (1 << i) != 0;
            let (head, mc, gram, dis, lp, imgs, eosm) = (!f(0), if f(1) { 2 } else { 1 }, f(2), f(3), f(4), usize::from(f(5)), usize::from(f(6)));
            // the pre-merge q4m predicate: `concurrency` (after `no_head`) refused every mc != 1
            let want = if head && mc != 1 {
                Err("concurrency")
            } else {
                // qwen4exp keeps `images` a fallback reason (before `eos_mask`) at every width
                match q4m_mtp_route(head, mc, false, false, gram, dis, true, lp, 0, 0) {
                    Ok(_) if imgs > 0 => Err("images"),
                    Ok(_) if eosm > 0 => Err("eos_mask"),
                    other => other.map(|_| ()),
                }
            };
            assert_eq!(q4e_mtp_route(head, mc, gram, dis, lp, imgs, eosm), want, "bits {bits:07b}");
        }
        // sampling is never a fallback reason on the q4e route; control: the q4m predicate with greedy=false is
        assert_eq!(q4e_mtp_route(true, 1, false, false, false, 0, 0), Ok(()));
        assert_eq!(q4m_mtp_route(true, 1, false, false, false, false, false, false, 0, 0), Err("sampling"));
        assert_eq!(q4e_mtp_route(true, 2, false, false, false, 0, 0), Err("concurrency"));
    }
}
