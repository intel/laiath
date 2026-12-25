// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 speculative round loop (S3 WP5, R7-R11 / R15, plan.md C-DRAFT, C-VERIFY, C-ROLLBACK, C-LOG, C-ROUTE).
//!
//! One round from the committed anchor `a0` (the last emitted token, not yet forwarded):
//!
//! 1. draft: the DSpark Inkling draft proposes `d1..d7` from the taps of the rows committed since the
//!    last round and the anchor;
//! 2. verify: one chunk forward of `[a0, d1..d7]`; row `i` gives the target greedy argmax `t_i` of the
//!    token after position `i`;
//! 3. accept `a` = the leading count of `d_{i+1} == t_i`; the round commits `d1..da` and the bonus `t_a`
//!    (`t_7` when all seven match), exactly the greedy AR continuation;
//! 4. every committed token passes `commit_round` (DA-4): nothing after a stop id is emitted;
//! 5. rollback: a partial accept restores the conv snapshot and re-forwards `[a0, d1..da]`.
//!
//! The round loop is generic over [`RoundOps`] so the host tests drive it with a scripted oracle; the GPU
//! implementation is [`gpu`] (sycl only).

use anyhow::Result;

use crate::model::config::dspark_route_eligible;
use crate::spec_decode::dspark::commit_round;

/// Draft ids per round (the draft block is the anchor plus seven mask slots).
pub const N_DRAFT: usize = 7;
/// Rows of one verify chunk: the anchor and the drafts.
pub const VERIFY_ROWS: usize = N_DRAFT + 1;

/// How a request ended (`finish_reason` is an exhaustive match on this, no `_` arm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecEnd {
    Stop,
    Length,
    Cancelled,
}

impl SpecEnd {
    pub const ALL: [SpecEnd; 3] = [SpecEnd::Stop, SpecEnd::Length, SpecEnd::Cancelled];

    /// The OpenAI-style finish reason word; total over the enum.
    pub fn finish_reason(self) -> &'static str {
        match self {
            SpecEnd::Stop => "stop",
            SpecEnd::Length => "length",
            SpecEnd::Cancelled => "cancelled",
        }
    }
}

/// Why a request takes the AR route although a draft is loaded (the `reason=` of the C-LOG route line).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArReason {
    Grammar,
    Logprobs,
    Temperature,
    Images,
    DisableMtp,
    Penalty,
    LogitBias,
    MinTokens,
}

impl ArReason {
    pub fn as_str(self) -> &'static str {
        match self {
            ArReason::Grammar => "grammar",
            ArReason::Logprobs => "logprobs",
            ArReason::Temperature => "temperature",
            ArReason::Images => "images",
            ArReason::DisableMtp => "disable_mtp",
            ArReason::Penalty => "penalty",
            ArReason::LogitBias => "logit_bias",
            ArReason::MinTokens => "min_tokens",
        }
    }
}

/// Route of one request on an inkling2_loop target (C-ROUTE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inkling2Route {
    /// No Inkling draft loaded: the arm is skipped and no `INKLING2-SPEC` line is printed (RT-29).
    NoDraft,
    /// Speculative round loop.
    Spec,
    /// S1 AR with a `INKLING2-SPEC route=ar reason=<r>` line.
    Ar(ArReason),
}

/// Request facts the route reads.
#[derive(Debug, Clone, Copy)]
pub struct RouteInputs {
    pub draft_loaded: bool,
    pub needs_grammar: bool,
    pub disable_mtp: bool,
    pub has_images: bool,
    pub temperature: f32,
    pub want_logprobs: bool,
    pub has_penalty: bool,
    pub has_logit_bias: bool,
    pub has_min_tokens: bool,
}

/// `dspark_route_eligible` (unchanged) AND no per-token sampler state (the spec loop applies none).
pub fn inkling2_route(i: &RouteInputs) -> Inkling2Route {
    if !i.draft_loaded {
        return Inkling2Route::NoDraft;
    }
    if !dspark_route_eligible(true, i.needs_grammar, i.disable_mtp, i.has_images, i.temperature, i.want_logprobs) {
        let r = if i.needs_grammar {
            ArReason::Grammar
        } else if i.want_logprobs {
            ArReason::Logprobs
        } else if i.temperature > 0.0 {
            ArReason::Temperature
        } else if i.has_images {
            ArReason::Images
        } else {
            ArReason::DisableMtp
        };
        return Inkling2Route::Ar(r);
    }
    if i.has_penalty {
        return Inkling2Route::Ar(ArReason::Penalty);
    }
    if i.has_logit_bias {
        return Inkling2Route::Ar(ArReason::LogitBias);
    }
    if i.has_min_tokens {
        return Inkling2Route::Ar(ArReason::MinTokens);
    }
    Inkling2Route::Spec
}

/// The model side of a round (scripted on the host, GPU in [`gpu`]).
pub trait RoundOps {
    /// Draft ids for the anchor (the ops own the tap rows committed since the last round).
    fn draft(&mut self, anchor: u32) -> Result<[u32; N_DRAFT]>;
    /// Verify `[anchor, drafts]`: the target greedy argmax of every row.
    fn verify(&mut self, anchor: u32, drafts: &[u32; N_DRAFT]) -> Result<[u32; VERIFY_ROWS]>;
    /// Commit `accepted` drafts: `kept` = `[anchor, d1..d_accepted]`. A partial accept rolls back and re-forwards.
    fn commit(&mut self, accepted: usize, kept: &[u32]) -> Result<()>;
    /// Whether one more verify chunk fits the context.
    fn room(&self) -> bool;
}

/// Result of [`spec_rounds`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecRun {
    pub end: SpecEnd,
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Tokens handed to `on_chunk` (a stop id included).
    pub emitted: usize,
    pub stopped_on: Option<u32>,
}

/// Leading matches of `drafts[i]` against `target[i]` (the target argmax after the row that fed `drafts[i]`'s slot).
pub fn accepted_len(drafts: &[u32; N_DRAFT], target: &[u32; VERIFY_ROWS]) -> usize {
    drafts.iter().zip(target.iter()).take_while(|(d, t)| d == t).count()
}

/// The round loop. `first_token` is the prefill's greedy token. `on_chunk` receives each round's committed
/// prefix (up to and including a stop id) as one slice and returns `false` to cancel; `log` receives the
/// C-LOG lines.
pub fn spec_rounds<O: RoundOps>(
    ops: &mut O, first_token: u32, max_new_tokens: usize, is_stop: &dyn Fn(u32) -> bool,
    on_chunk: &mut dyn FnMut(&[u32]) -> bool, log: &mut dyn FnMut(String),
) -> Result<SpecRun> {
    let mut seq = SpecSeq::start(first_token, max_new_tokens, is_stop, on_chunk);
    while seq.wants_round() {
        if !ops.room() {
            break;
        }
        let drafts = ops.draft(seq.anchor)?;
        let target = ops.verify(seq.anchor, &drafts)?;
        spec_round_apply(&mut seq, ops, &drafts, &target, is_stop, on_chunk, log)?;
    }
    Ok(seq.run)
}

/// Per-session state of the round loop (the part of `spec_rounds` that outlives one round), so the solo loop
/// and the batched step share the per-round step [`spec_round_apply`] (S4 WP4).
#[derive(Debug, Clone)]
pub struct SpecSeq {
    pub run: SpecRun,
    /// Committed anchor of the next round (the last emitted token, not yet forwarded).
    pub anchor: u32,
    pub max_new_tokens: usize,
    /// The request ended (stop id, cancel, or `max_new_tokens == 0`).
    pub finished: bool,
}

impl SpecSeq {
    /// Emit the prefill's greedy token and set up the loop.
    pub fn start(
        first_token: u32, max_new_tokens: usize, is_stop: &dyn Fn(u32) -> bool, on_chunk: &mut dyn FnMut(&[u32]) -> bool,
    ) -> SpecSeq {
        let run = SpecRun { end: SpecEnd::Length, rounds: 0, drafted: 0, accepted: 0, emitted: 0, stopped_on: None };
        let mut s = SpecSeq { run, anchor: first_token, max_new_tokens, finished: false };
        if max_new_tokens == 0 {
            s.finished = true;
            return s;
        }
        let first = [first_token];
        let (n, stop) = commit_round(&first, is_stop);
        s.run.emitted += n;
        if !on_chunk(&first[..n]) {
            s.run.end = SpecEnd::Cancelled;
            s.finished = true;
        } else if stop.is_some() {
            s.run.end = SpecEnd::Stop;
            s.run.stopped_on = Some(first_token);
            s.finished = true;
        }
        s
    }

    /// Whether another round is owed (not finished, token budget left); the caller still checks `room`.
    pub fn wants_round(&self) -> bool {
        !self.finished && self.run.emitted < self.max_new_tokens
    }
}

/// Segments of one verify step that must restore: only a partial accept rolls back (S3 C-ROLLBACK).
pub fn needs_restore(accepted: usize) -> bool {
    accepted < N_DRAFT
}

/// Indices of the segments that run `restore_and_commit` for the accept vector `accepted`.
pub fn restore_segments(accepted: &[usize]) -> Vec<usize> {
    accepted.iter().enumerate().filter(|&(_, &a)| needs_restore(a)).map(|(i, _)| i).collect()
}

/// C-VERIFY-N: row `r` of segment `s` (committed position `pos0[s]`) predicts position `pos0[s] + r + 1`.
/// Returns `(segment, row, predicted position)` for every row of every segment, segment-major.
pub fn verify_n_row_positions(pos0: &[usize]) -> Vec<(usize, usize, usize)> {
    pos0.iter()
        .enumerate()
        .flat_map(|(s, &p)| (0..VERIFY_ROWS).map(move |r| (s, r, p + r + 1)))
        .collect()
}

/// One round's accept / commit / emit for one session, after its drafts and the verify rows exist. Prints the
/// `INKLING2-SPEC round=` line and, when a stop id lands in the run, the `INKLING2-SPEC-STOP` line (format
/// unchanged from S3; it prints for every session of a batched round). Returns the accepted draft count.
pub fn spec_round_apply<O: RoundOps>(
    seq: &mut SpecSeq, ops: &mut O, drafts: &[u32; N_DRAFT], target: &[u32; VERIFY_ROWS], is_stop: &dyn Fn(u32) -> bool,
    on_chunk: &mut dyn FnMut(&[u32]) -> bool, log: &mut dyn FnMut(String),
) -> Result<usize> {
    let run = &mut seq.run;
    let a = accepted_len(drafts, target);
    let mut kept = Vec::with_capacity(a + 1);
    kept.push(seq.anchor);
    kept.extend_from_slice(&drafts[..a]);
    ops.commit(a, &kept)?;
    let mut committed: Vec<u32> = drafts[..a].to_vec();
    committed.push(target[a]);
    run.rounds += 1;
    run.drafted += N_DRAFT;
    run.accepted += a;
    log(format!("INKLING2-SPEC round={} drafted={} accepted={}", run.rounds, N_DRAFT, a));
    let take = committed.len().min(seq.max_new_tokens - run.emitted);
    let (n, stop) = commit_round(&committed[..take], is_stop);
    run.emitted += n;
    if let Some(i) = stop {
        log(format!(
            "INKLING2-SPEC-STOP pos={} run_len={} after_reject={} id={}",
            i, take, (i == a && a < N_DRAFT) as u8, committed[i]
        ));
    }
    if !on_chunk(&committed[..n]) {
        run.end = SpecEnd::Cancelled;
        seq.finished = true;
        return Ok(a);
    }
    if let Some(i) = stop {
        run.end = SpecEnd::Stop;
        run.stopped_on = Some(committed[i]);
        seq.finished = true;
        return Ok(a);
    }
    seq.anchor = committed[committed.len() - 1];
    Ok(a)
}

/// One session of a batched round.
pub struct BatchItem<'a, O: RoundOps> {
    pub ops: &'a mut O,
    pub seq: &'a mut SpecSeq,
    pub is_stop: &'a dyn Fn(u32) -> bool,
    pub on_chunk: &'a mut dyn FnMut(&[u32]) -> bool,
}

/// One batched speculative step over the greedy spec-eligible sessions (S4 WP4): every live session drafts
/// (the one engine draft serves them one after another, each re-seeded from its own taps), all segments are
/// verified in the step, then each session accepts / commits / rolls back on its own. Logs
/// `INKLING2-SPEC-BATCH n=<N> accepted=<a1,..,aN>` for a round of two or more live sessions. Returns the
/// per-item results (one entry per item, in order): an error of one item's draft, verify or commit marks only
/// that item finished and returns its error; the other items continue (FIX1 LOW 3(b)).
pub fn spec_batch_round<O: RoundOps>(items: &mut [BatchItem<'_, O>], log: &mut dyn FnMut(String)) -> Vec<Result<()>> {
    let mut errs: Vec<Option<anyhow::Error>> = (0..items.len()).map(|_| None).collect();
    let live: Vec<usize> = (0..items.len()).filter(|&i| items[i].seq.wants_round() && items[i].ops.room()).collect();
    let mut drafts: Vec<Option<[u32; N_DRAFT]>> = Vec::with_capacity(live.len());
    for &i in &live {
        let it = &mut items[i];
        match it.ops.draft(it.seq.anchor) {
            Ok(d) => drafts.push(Some(d)),
            Err(e) => {
                it.seq.finished = true;
                errs[i] = Some(e);
                drafts.push(None);
            }
        }
    }
    let mut targets: Vec<Option<[u32; VERIFY_ROWS]>> = Vec::with_capacity(live.len());
    for (k, &i) in live.iter().enumerate() {
        let (Some(d), it) = (drafts[k].as_ref(), &mut items[i]) else {
            targets.push(None);
            continue;
        };
        match it.ops.verify(it.seq.anchor, d) {
            Ok(t) => targets.push(Some(t)),
            Err(e) => {
                it.seq.finished = true;
                errs[i] = Some(e);
                targets.push(None);
            }
        }
    }
    let mut accepted: Vec<usize> = Vec::with_capacity(live.len());
    for (k, &i) in live.iter().enumerate() {
        let (Some(d), Some(t)) = (drafts[k].as_ref(), targets[k].as_ref()) else {
            continue;
        };
        let it = &mut items[i];
        match spec_round_apply(it.seq, it.ops, d, t, it.is_stop, it.on_chunk, log) {
            Ok(a) => accepted.push(a),
            Err(e) => {
                it.seq.finished = true;
                errs[i] = Some(e);
            }
        }
    }
    if accepted.len() >= 2 {
        let list: Vec<String> = accepted.iter().map(|a| a.to_string()).collect();
        log(format!("INKLING2-SPEC-BATCH n={} accepted={}", accepted.len(), list.join(",")));
    }
    errs.into_iter().map(|e| e.map_or(Ok(()), Err)).collect()
}

/// One matched radix entry as the spec arm sees it: the deepest conv snapshot position it can restore
/// (`snap_pos`, `0 < snap_pos <= matched`, `< prompt_len`; 0 when none) and whether the entry carries
/// draft sub-pool rows (`mtp_filled`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixCand {
    pub snap_pos: usize,
    pub drafted: bool,
}

/// Where the spec prefill starts and how many draft ctx rows are seeded from the sub-pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadixStart {
    pub start: usize,
    pub seed: usize,
}

impl RadixStart {
    pub const COLD: RadixStart = RadixStart { start: 0, seed: 0 };
}

/// The usable rungs of one matched entry, deepest first (`start == seed`: the draft ctx must hold exactly the
/// rows the target restored). A candidate without draft rows (published by an AR request) or without a
/// snapshot is skipped; the caller tries the rungs in order and goes cold after every one failed (empty -> cold).
pub fn radix_start_order(cands: &[RadixCand]) -> Vec<RadixStart> {
    let mut v: Vec<usize> = cands.iter().filter(|c| c.drafted && c.snap_pos > 0).map(|c| c.snap_pos).collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.dedup();
    v.into_iter().map(|p| RadixStart { start: p, seed: p }).collect()
}

#[cfg(feature = "sycl")]
pub use gpu::{prefill_with_taps, tap_capacity, GpuRound};

#[cfg(feature = "sycl")]
mod gpu {
    use anyhow::{anyhow, ensure, Result};
    use laiath_kernels::gpu::GpuDevice;

    use super::{RoundOps, N_DRAFT, VERIFY_ROWS};
    use crate::cache::Session;
    use crate::model::arch::inkling2_loop::kv;
    use crate::model::arch::inkling2_loop::prefill::{prefill_chunk_inkling2_ex, verify_rows_inkling2_hist, ChunkExtra};
    use crate::model::arch::inkling2_loop::rollback::Inkling2Snapshot;
    use crate::model::arch::inkling2_loop::taps::Inkling2Taps;
    use crate::model::drafts::dspark_inkling::{DSparkInklingDraft, N_DRAFT as DRAFT_N};
    use crate::model::session_cache::GpuSessionCache;
    use crate::model::weights::ModelWeights;

    /// Tap buffer rows: one prefill chunk, never fewer than one verify chunk.
    pub fn tap_capacity() -> usize {
        kv::effective_chunk().max(VERIFY_ROWS)
    }

    /// Chunked prefill of `prompt[start..]` (`start` = the restored radix position, 0 when cold; the session
    /// and the draft ctx already hold `[0, start)`). A chunk boundary is forced at `split_at` (the publish
    /// boundary) when it lies inside `(start, len)`. `on_chunk_end(gc, pos, prev)` runs after every chunk
    /// (radix conv/SWA capture). Every chunk writes its taps to `taps` row 0.. and all but the last are
    /// ingested into the draft at once (their draft ids are discarded). Returns the greedy first token and
    /// the tap rows of the last chunk (ingested by the first round's draft call).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_taps(
        weights: &ModelWeights, prompt: &[u32], start: usize, split_at: usize, session: &mut Session,
        gpu: &GpuDevice, gc: &mut GpuSessionCache, draft: &mut DSparkInklingDraft, taps: &mut Inkling2Taps,
        on_chunk_end: &mut dyn FnMut(&mut GpuSessionCache, usize, usize),
    ) -> Result<(u32, usize)> {
        ensure!(!prompt.is_empty(), "inkling2_spec: empty prompt");
        ensure!(start < prompt.len(), "inkling2_spec: radix start {start} >= prompt {}", prompt.len());
        ensure!(N_DRAFT == DRAFT_N, "inkling2_spec: draft count {DRAFT_N} != {N_DRAFT}");
        kv::ensure_live_conv_with_snapshot(gc, gpu)?;
        let cap = taps.rows();
        let chunk = kv::effective_chunk().max(1).min(cap);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut segs = vec![(start, prompt.len())];
        if split_at > start && split_at < prompt.len() {
            segs = vec![(start, split_at), (split_at, prompt.len())];
        }
        for (a, b) in segs {
            let mut p = a;
            while p < b {
                let e = (p + chunk).min(b);
                spans.push((p, e));
                p = e;
            }
        }
        let mut first = None;
        let mut last_rows = 0usize;
        for (k, &(a, b)) in spans.iter().enumerate() {
            let piece = &prompt[a..b];
            let ex = ChunkExtra { taps: Some((&*taps, 0)), ..ChunkExtra::default() };
            let r = prefill_chunk_inkling2_ex(weights, piece, session, gpu, gc, a, ex)?;
            on_chunk_end(gc, b, a);
            if k + 1 == spans.len() {
                first = Some(r.next_token.ok_or_else(|| anyhow!("inkling2_spec: prefill produced no token"))?);
                last_rows = piece.len();
            } else {
                taps.rows = piece.len();
                let res = draft.draft(taps, prompt[0], gpu);
                taps.rows = cap;
                res?;
            }
        }
        Ok((first.ok_or_else(|| anyhow!("inkling2_spec: prefill produced no chunk"))?, last_rows))
    }

    /// GPU round ops: the draft, the verify chunk with taps, the conv snapshot rollback.
    pub struct GpuRound<'a> {
        pub weights: &'a ModelWeights,
        pub gpu: &'a GpuDevice,
        pub session: &'a mut Session,
        pub gc: &'a mut GpuSessionCache,
        pub draft: &'a mut DSparkInklingDraft,
        pub taps: Inkling2Taps,
        snap: Inkling2Snapshot,
        /// Committed position of the anchor (the next verify's `pos0`).
        pos: usize,
        /// Tap rows the next draft call ingests.
        tap_rows: usize,
        logits: Vec<f32>,
    }

    impl<'a> GpuRound<'a> {
        pub fn new(
            weights: &'a ModelWeights, gpu: &'a GpuDevice, session: &'a mut Session, gc: &'a mut GpuSessionCache,
            draft: &'a mut DSparkInklingDraft, taps: Inkling2Taps, first_rows: usize,
        ) -> Result<Self> {
            let snap = Inkling2Snapshot::new_with_history(gc, gpu)?;
            let pos = session.pos;
            Ok(Self { weights, gpu, session, gc, draft, taps, snap, pos, tap_rows: first_rows, logits: Vec::new() })
        }

        /// Hands the tap buffer back after the rounds (engine scratch recycle, `Inkling2Recycle`).
        pub fn into_taps(self) -> Inkling2Taps {
            self.taps
        }
    }

    impl RoundOps for GpuRound<'_> {
        fn draft(&mut self, anchor: u32) -> Result<[u32; N_DRAFT]> {
            let cap = self.taps.rows();
            self.taps.rows = self.tap_rows;
            let r = self.draft.draft(&self.taps, anchor, self.gpu);
            self.taps.rows = cap;
            r
        }

        fn verify(&mut self, anchor: u32, drafts: &[u32; N_DRAFT]) -> Result<[u32; VERIFY_ROWS]> {
            let mut tokens = [0u32; VERIFY_ROWS];
            tokens[0] = anchor;
            tokens[1..].copy_from_slice(drafts);
            self.snap.take(self.pos);
            let hist = self.snap.hist_target(VERIFY_ROWS);
            verify_rows_inkling2_hist(self.weights, self.session, self.gpu, self.gc, self.pos, &tokens, &mut self.logits, Some(&self.taps), hist)?;
            ensure!(self.logits.len() % VERIFY_ROWS == 0 && !self.logits.is_empty(), "inkling2_spec: verify logits {} not {VERIFY_ROWS} rows", self.logits.len());
            let w = self.logits.len() / VERIFY_ROWS;
            let mut out = [0u32; VERIFY_ROWS];
            for (r, row) in self.logits.chunks(w).enumerate() {
                let mut best = (0usize, f32::NEG_INFINITY);
                for (i, &v) in row.iter().enumerate() {
                    if v > best.1 {
                        best = (i, v);
                    }
                }
                out[r] = best.0 as u32;
            }
            Ok(out)
        }

        fn commit(&mut self, accepted: usize, kept: &[u32]) -> Result<()> {
            if super::needs_restore(accepted) {
                // Exact skip-replay: the verify wrote every application's conv history, so the kept rows'
                // state is a copy (same bytes as restore + re-forward; K/V rows were written by the verify).
                // One kept row re-forwards on the m=1 matvec route, a different numeric route from the
                // 8-row verify (kq_grain_arm needs m>1), so kept==1 keeps the replay for token parity.
                if self.snap.has_history() && kept.len() >= 2 {
                    self.snap.commit_from_verify(self.session, kept.len())?;
                } else {
                    self.snap.restore_and_commit(self.weights, self.session, self.gpu, self.gc, kept)?;
                }
            }
            self.pos += accepted + 1;
            ensure!(self.session.pos == self.pos, "inkling2_spec: session.pos {} != committed {}", self.session.pos, self.pos);
            self.tap_rows = accepted + 1;
            Ok(())
        }

        fn room(&self) -> bool {
            self.pos + VERIFY_ROWS <= self.session.max_context
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STOP_IDS: [u32; 3] = [200006, 2, 3];

    /// Scripted oracle: the greedy AR stream `s`; the anchor is `s[k]`; round `r` drafts `correct[r]` right ids
    /// then wrong ones (`s + 100000`).
    struct Scripted {
        s: Vec<u32>,
        k: usize,
        correct: Vec<usize>,
        round: usize,
        commits: Vec<usize>,
    }

    impl Scripted {
        fn new(s: Vec<u32>, correct: Vec<usize>) -> Self {
            Self { s, k: 0, correct, round: 0, commits: Vec::new() }
        }
        fn at(&self, i: usize) -> u32 {
            self.s.get(i).copied().unwrap_or(7)
        }
    }

    impl RoundOps for Scripted {
        fn draft(&mut self, _anchor: u32) -> Result<[u32; N_DRAFT]> {
            let c = self.correct[self.round % self.correct.len()];
            let mut d = [0u32; N_DRAFT];
            for (i, slot) in d.iter_mut().enumerate() {
                *slot = if i < c { self.at(self.k + 1 + i) } else { self.at(self.k + 1 + i) + 100000 };
            }
            Ok(d)
        }
        fn verify(&mut self, _anchor: u32, _d: &[u32; N_DRAFT]) -> Result<[u32; VERIFY_ROWS]> {
            let mut t = [0u32; VERIFY_ROWS];
            for (j, slot) in t.iter_mut().enumerate() {
                *slot = self.at(self.k + 1 + j);
            }
            Ok(t)
        }
        fn commit(&mut self, accepted: usize, kept: &[u32]) -> Result<()> {
            assert_eq!(kept.len(), accepted + 1);
            assert_eq!(kept[0], self.at(self.k), "kept starts at the anchor");
            self.k += accepted + 1;
            self.round += 1;
            self.commits.push(accepted);
            Ok(())
        }
        fn room(&self) -> bool {
            true
        }
    }

    fn stream(len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| 1000 + i).collect()
    }

    fn run(s: &[u32], correct: &[usize], max_new: usize, is_stop: &dyn Fn(u32) -> bool) -> (SpecRun, Vec<u32>, Vec<String>) {
        let mut ops = Scripted::new(s.to_vec(), correct.to_vec());
        let mut out = Vec::new();
        let mut logs = Vec::new();
        let r = spec_rounds(&mut ops, s[0], max_new, is_stop, &mut |c| {
            out.extend_from_slice(c);
            true
        }, &mut |l| logs.push(l))
        .unwrap();
        (r, out, logs)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stop_at_every_accepted_position_every_stop_id() {
        for &id in &STOP_IDS {
            let is_stop = |t: u32| STOP_IDS.contains(&t);
            for p in 0..VERIFY_ROWS {
                // All seven drafts right: round 1 commits s[1..=8]; the stop id sits at committed index p.
                let mut s = stream(40);
                s[1 + p] = id;
                let (r, out, logs) = run(&s, &[7], 30, &is_stop);
                assert_eq!(out, s[..=1 + p].to_vec(), "stop {id} at committed position {p}: nothing after it is emitted");
                assert_eq!(r.end, SpecEnd::Stop);
                assert_eq!(r.stopped_on, Some(id));
                assert!(logs.iter().any(|l| l.starts_with(&format!("INKLING2-SPEC-STOP pos={p} run_len=8 after_reject=0 id={id}"))), "{logs:?}");
                // Positive control: a predicate that never fires runs past the stop position.
                let (_, out_free, _) = run(&s, &[7], 30, &|_| false);
                assert!(out_free.len() > 1 + p + 1, "control: without the stop predicate the run goes on");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stop_on_bonus_after_rejection() {
        for &id in &STOP_IDS {
            let is_stop = |t: u32| STOP_IDS.contains(&t);
            for a in 0..N_DRAFT {
                // `a` drafts right, then a rejection: the bonus t_a = s[1 + a] is the stop id.
                let mut s = stream(40);
                s[1 + a] = id;
                let (r, out, logs) = run(&s, &[a], 30, &is_stop);
                assert_eq!(out, s[..=1 + a].to_vec());
                assert_eq!(r.end, SpecEnd::Stop);
                assert!(
                    logs.iter().any(|l| l.contains(&format!("pos={a} ")) && l.contains("after_reject=1") && l.ends_with(&format!("id={id}"))),
                    "{logs:?}"
                );
                let (_, out_free, _) = run(&s, &[a], 30, &|_| false);
                assert!(out_free.len() > out.len(), "control: without the stop predicate the bonus does not end the run");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn accept_prefix_equals_greedy_ar() {
        let s = stream(80);
        let pattern = [7, 0, 3, 7, 1, 5, 0, 2, 6];
        let (r, out, logs) = run(&s, &pattern, 50, &|_| false);
        assert_eq!(out, s[..50].to_vec(), "speculative output equals the greedy AR stream");
        assert_eq!(r.end, SpecEnd::Length);
        assert_eq!(r.emitted, 50);
        assert!(r.accepted + r.rounds + 1 >= r.emitted, "emitted = first token + accepted drafts + one bonus per round, minus the length cut");
        assert!(logs[0].starts_with("INKLING2-SPEC round=1 drafted=7 accepted=7"), "{logs:?}");
        // Positive control: an AR stream that differs at one accepted position is detected.
        let mut s2 = s.clone();
        s2[20] += 1;
        assert_ne!(out, s2[..50].to_vec());
        // `accepted_len` leading-match semantics.
        assert_eq!(accepted_len(&[1, 2, 3, 4, 5, 6, 7], &[1, 2, 9, 4, 5, 6, 7, 8]), 2);
        assert_eq!(accepted_len(&[1, 2, 3, 4, 5, 6, 7], &[1, 2, 3, 4, 5, 6, 7, 8]), 7);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_every_split_assembles_equal() {
        // Byte fragments of "h\u{e9}llo\u{2713}!": two- and three-byte characters split across tokens.
        let frags: [&[u8]; 10] = [b"h", &[0xc3], &[0xa9], b"l", b"lo", &[0xe2], &[0x9c], &[0x93], b"!", b"?"];
        let whole: Vec<u8> = frags.iter().flat_map(|f| f.iter().copied()).collect();
        let want = String::from_utf8(whole).unwrap();
        // One chunk -> one text piece: valid prefix flushed, partial tail kept for the next chunk.
        fn assemble(frags: &[&[u8]], cuts: u32, carry: bool) -> String {
            let (mut buf, mut out) = (Vec::<u8>::new(), String::new());
            for (i, f) in frags.iter().enumerate() {
                buf.extend_from_slice(f);
                let end_of_chunk = i + 1 == frags.len() || cuts & (1 << i) != 0;
                if !end_of_chunk {
                    continue;
                }
                match std::str::from_utf8(&buf) {
                    Ok(t) => {
                        out.push_str(t);
                        buf.clear();
                    }
                    Err(e) if carry => {
                        let n = e.valid_up_to();
                        out.push_str(std::str::from_utf8(&buf[..n]).unwrap());
                        buf.drain(..n);
                    }
                    Err(_) => {
                        out.push_str(&String::from_utf8_lossy(&buf));
                        buf.clear();
                    }
                }
            }
            out
        }
        let mut naive_differs = false;
        for cuts in 0..(1u32 << (frags.len() - 1)) {
            assert_eq!(assemble(&frags, cuts, true), want, "split mask {cuts:#b}");
            naive_differs |= assemble(&frags, cuts, false) != want;
        }
        assert!(naive_differs, "control: a chunker that decodes each chunk alone breaks some split");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finish_reason_total_over_outcome() {
        let names: Vec<&str> = SpecEnd::ALL.iter().map(|e| e.finish_reason()).collect();
        assert_eq!(names, ["stop", "length", "cancelled"]);
        // Injective over the outcomes (a collapsed mapping is caught).
        let distinct = |v: &[&str]| v.iter().enumerate().all(|(i, a)| v.iter().skip(i + 1).all(|b| a != b));
        assert!(distinct(&names));
        assert!(!distinct(&["stop", "stop", "cancelled"]), "control: the check fails on a collapsed mapping");
        // The loop ends in each outcome.
        let s = stream(40);
        assert_eq!(run(&s, &[7], 5, &|_| false).0.end, SpecEnd::Length);
        assert_eq!(run(&s, &[7], 30, &|t| t == s[3]).0.end, SpecEnd::Stop);
        let mut ops = Scripted::new(s.clone(), vec![7]);
        let r = spec_rounds(&mut ops, s[0], 30, &|_| false, &mut |_| false, &mut |_| {}).unwrap();
        assert_eq!(r.end, SpecEnd::Cancelled);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_n_segment_row_positions() {
        // C-VERIFY-N: row i of segment s predicts pos0_s + i + 1.
        let pos0 = [100usize, 37, 5000];
        let rows = verify_n_row_positions(&pos0);
        assert_eq!(rows.len(), pos0.len() * VERIFY_ROWS);
        for (s, r, p) in &rows {
            assert_eq!(*p, pos0[*s] + *r + 1);
        }
        assert_eq!(rows[0], (0, 0, 101));
        assert_eq!(rows[VERIFY_ROWS], (1, 0, 38));
        assert_eq!(rows[rows.len() - 1], (2, VERIFY_ROWS - 1, 5000 + VERIFY_ROWS));
        // Positive control: a segment-index-offset (rows numbered across segments) would differ.
        let wrong = (1usize * VERIFY_ROWS) + 1;
        assert_ne!(rows[VERIFY_ROWS].2, pos0[1] + wrong);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_n_segment_restore_only_rejecting() {
        use crate::model::arch::inkling2_loop::rollback::plan_restore;
        // Accept vector (7, 0): segment 1 accepted every draft, segment 2 none; only segment 2 restores.
        let acc = [N_DRAFT, 0];
        assert_eq!(restore_segments(&acc), vec![1]);
        // The planner a restoring segment runs: reset to pos0, re-forward the accepted prefix (anchor + 0 drafts).
        let pos0 = [40usize, 90];
        for s in restore_segments(&acc) {
            let plan = plan_restore(pos0[s], pos0[s] + VERIFY_ROWS, acc[s] + 1).unwrap();
            assert_eq!((plan.reset_pos, plan.reforward_start, plan.reforward_len), (90, 90, 1));
        }
        // Control: a segment that accepted all is not restored; flipping the vector flips the segment.
        assert!(!needs_restore(N_DRAFT));
        assert_eq!(restore_segments(&[0, N_DRAFT]), vec![0]);
        assert_eq!(restore_segments(&[3, 6, 7, 0]), vec![0, 1, 3]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn batched_round_equals_solo_per_session() {
        let sa = stream(60);
        let sb: Vec<u32> = (0..60u32).map(|i| 5000 + i).collect();
        let pat_a = [7usize, 2, 7, 0];
        let pat_b = [0usize, 7, 4];
        let (_, solo_a, _) = run(&sa, &pat_a, 30, &|_| false);
        let (_, solo_b, _) = run(&sb, &pat_b, 30, &|_| false);
        let mut oa = Scripted::new(sa.clone(), pat_a.to_vec());
        let mut ob = Scripted::new(sb.clone(), pat_b.to_vec());
        let (mut outa, mut outb) = (Vec::new(), Vec::new());
        let mut logs = Vec::new();
        let never = |_: u32| false;
        let mut ca = |c: &[u32]| {
            outa.extend_from_slice(c);
            true
        };
        let mut cb = |c: &[u32]| {
            outb.extend_from_slice(c);
            true
        };
        let mut seq_a = SpecSeq::start(sa[0], 30, &never, &mut ca);
        let mut seq_b = SpecSeq::start(sb[0], 30, &never, &mut cb);
        let mut rounds = 0;
        while seq_a.wants_round() || seq_b.wants_round() {
            let mut items = [
                BatchItem { ops: &mut oa, seq: &mut seq_a, is_stop: &never, on_chunk: &mut ca },
                BatchItem { ops: &mut ob, seq: &mut seq_b, is_stop: &never, on_chunk: &mut cb },
            ];
            assert!(spec_batch_round(&mut items, &mut |l| logs.push(l)).iter().all(|r| r.is_ok()));
            rounds += 1;
            assert!(rounds < 100);
        }
        drop((ca, cb));
        assert_eq!(outa, solo_a, "session A equals its solo run");
        assert_eq!(outb, solo_b, "session B equals its solo run");
        assert!(logs.iter().any(|l| l.starts_with("INKLING2-SPEC-BATCH n=2 accepted=7,0")), "{logs:?}");
        assert!(!logs.iter().any(|l| l.starts_with("INKLING2-SPEC-STOP")), "no stop id in this stream");
    }

    /// FIX1 LOW 3(b): session B's verify errs in its second round; only B ends (finished, error returned),
    /// session A keeps running and still equals its solo run. Control: B's error is returned, not swallowed.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn batched_round_isolates_session_error() {
        struct FailVerify {
            inner: Scripted,
            fail_at_round: usize,
        }
        impl RoundOps for FailVerify {
            fn draft(&mut self, a: u32) -> Result<[u32; N_DRAFT]> {
                self.inner.draft(a)
            }
            fn verify(&mut self, a: u32, d: &[u32; N_DRAFT]) -> Result<[u32; VERIFY_ROWS]> {
                if self.inner.round == self.fail_at_round {
                    anyhow::bail!("scripted verify failure");
                }
                self.inner.verify(a, d)
            }
            fn commit(&mut self, acc: usize, kept: &[u32]) -> Result<()> {
                self.inner.commit(acc, kept)
            }
            fn room(&self) -> bool {
                true
            }
        }
        // Both sessions share one ops type through an enum-free wrapper: A never fails.
        let sa = stream(60);
        let sb: Vec<u32> = (0..60u32).map(|i| 5000 + i).collect();
        let pat_a = [7usize, 2, 7, 0];
        let pat_b = [0usize, 7, 4];
        let (_, solo_a, _) = run(&sa, &pat_a, 30, &|_| false);
        let mut oa = FailVerify { inner: Scripted::new(sa.clone(), pat_a.to_vec()), fail_at_round: usize::MAX };
        let mut ob = FailVerify { inner: Scripted::new(sb.clone(), pat_b.to_vec()), fail_at_round: 1 };
        let (mut outa, mut outb) = (Vec::new(), Vec::new());
        let never = |_: u32| false;
        let mut ca = |c: &[u32]| {
            outa.extend_from_slice(c);
            true
        };
        let mut cb = |c: &[u32]| {
            outb.extend_from_slice(c);
            true
        };
        let mut seq_a = SpecSeq::start(sa[0], 30, &never, &mut ca);
        let mut seq_b = SpecSeq::start(sb[0], 30, &never, &mut cb);
        let mut b_errs = 0;
        let mut rounds = 0;
        while seq_a.wants_round() {
            let mut items = [
                BatchItem { ops: &mut oa, seq: &mut seq_a, is_stop: &never, on_chunk: &mut ca },
                BatchItem { ops: &mut ob, seq: &mut seq_b, is_stop: &never, on_chunk: &mut cb },
            ];
            let res = spec_batch_round(&mut items, &mut |_| {});
            assert!(res[0].is_ok(), "session A is not failed by B's error");
            if res[1].is_err() {
                b_errs += 1;
            }
            rounds += 1;
            assert!(rounds < 100);
        }
        drop((ca, cb));
        assert_eq!(b_errs, 1, "B's error is returned exactly once, then B is finished");
        assert!(seq_b.finished, "B ended alone");
        assert_eq!(outa, solo_a, "session A equals its solo run");
        assert!(!outb.is_empty() && outb.len() < 30, "B emitted its first round only: {}", outb.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_start_order_deepest_first_drafted_only() {
        let c = |snap_pos, drafted| RadixCand { snap_pos, drafted };
        let st = |p| RadixStart { start: p, seed: p };
        // A hit with draft rows: start = seed = the snapshot position.
        assert_eq!(radix_start_order(&[c(512, true)]), vec![st(512)]);
        // An entry without draft rows (AR-published) is skipped for a drafted one.
        assert_eq!(radix_start_order(&[c(1024, false), c(512, true)]), vec![st(512)]);
        // Several drafted rungs: deepest first, whatever the order, so a failed rung falls back to the next.
        assert_eq!(radix_start_order(&[c(256, true), c(768, true), c(512, true)]), vec![st(768), st(512), st(256)]);
        // No drafted rung, no rung, or no snapshot: empty (cold).
        assert!(radix_start_order(&[c(1024, false), c(512, false)]).is_empty());
        assert!(radix_start_order(&[]).is_empty());
        assert!(radix_start_order(&[c(0, true)]).is_empty());
        // Positive control: ignoring the drafted flag would pick the deeper AR rung first.
        let any_depth = [c(1024, false), c(512, true)].iter().map(|x| x.snap_pos).max().unwrap();
        assert_ne!(any_depth, radix_start_order(&[c(1024, false), c(512, true)])[0].start);
        assert_eq!(RadixStart::COLD, RadixStart { start: 0, seed: 0 });
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn route_ineligible_on_penalty_logit_bias_min_tokens() {
        let ok = RouteInputs {
            draft_loaded: true, needs_grammar: false, disable_mtp: false, has_images: false, temperature: 0.0,
            want_logprobs: false, has_penalty: false, has_logit_bias: false, has_min_tokens: false,
        };
        assert_eq!(inkling2_route(&ok), Inkling2Route::Spec);
        assert_eq!(inkling2_route(&RouteInputs { has_penalty: true, ..ok }), Inkling2Route::Ar(ArReason::Penalty));
        assert_eq!(inkling2_route(&RouteInputs { has_logit_bias: true, ..ok }), Inkling2Route::Ar(ArReason::LogitBias));
        assert_eq!(inkling2_route(&RouteInputs { has_min_tokens: true, ..ok }), Inkling2Route::Ar(ArReason::MinTokens));
        assert_eq!(inkling2_route(&RouteInputs { needs_grammar: true, ..ok }), Inkling2Route::Ar(ArReason::Grammar));
        assert_eq!(inkling2_route(&RouteInputs { want_logprobs: true, ..ok }), Inkling2Route::Ar(ArReason::Logprobs));
        assert_eq!(inkling2_route(&RouteInputs { temperature: 0.7, ..ok }), Inkling2Route::Ar(ArReason::Temperature));
        assert_eq!(inkling2_route(&RouteInputs { has_images: true, ..ok }), Inkling2Route::Ar(ArReason::Images));
        assert_eq!(inkling2_route(&RouteInputs { disable_mtp: true, ..ok }), Inkling2Route::Ar(ArReason::DisableMtp));
        // No draft: a distinct outcome, never `Ar(_)`, so no log line (RT-29), whatever else the request asks.
        assert_eq!(inkling2_route(&RouteInputs { draft_loaded: false, ..ok }), Inkling2Route::NoDraft);
        assert_eq!(inkling2_route(&RouteInputs { draft_loaded: false, has_penalty: true, needs_grammar: true, ..ok }), Inkling2Route::NoDraft);
        // Reason words are the C-LOG set.
        let words: Vec<&str> = [
            ArReason::Grammar, ArReason::Logprobs, ArReason::Temperature, ArReason::Images,
            ArReason::DisableMtp, ArReason::Penalty, ArReason::LogitBias, ArReason::MinTokens,
        ]
        .iter()
        .map(|r| r.as_str())
        .collect();
        assert_eq!(words, ["grammar", "logprobs", "temperature", "images", "disable_mtp", "penalty", "logit_bias", "min_tokens"]);
    }
}
