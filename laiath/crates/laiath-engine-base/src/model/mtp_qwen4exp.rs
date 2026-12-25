// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp MTP speculative loop (C-LOOP, WP-S1q4): the GPU model of the shared round loop
//! (`mtp_qwen4moe_policy::run_rounds`) for the trunk (`verify_qwen4exp_ex` + snapshot / replay) and the MTP head
//! (`mtp_forward_qwen4exp`), and the prefill that fills the head KV through the C-HOOK hook.
//!
//! Cold single session only: no resume, no dump, no radix carry rows. Precedent: `mtp_qwen4moe.rs`.
//!
//! Every emitted token (first token, accepted drafts, bonus) goes through `emit_one` with the caller's `is_stop`
//! (the single emit site in `run_rounds`); a stop id is emitted and ends the request, `on_token` false cancels.

use anyhow::Result;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

use crate::cache::Session;
use crate::model::eos_mask::apply_stop_mask;
use crate::model::expert_host_pool::maint_overlap_on;
use crate::model::forward::qwen4exp_mtp::{
    fill_tile_rows, kv_draft_pass, mtp_forward_dev, mtp_forward_qwen4exp, DraftIn, MtpNeedE, Qwen4ExpMtpKv,
};
use crate::model::mtp_qwen4exp_check::fill_tiles;
use crate::model::forward::qwen4exp_prefill::{prefill_qwen4exp_with, ChunkRowsE};
use crate::model::forward::qwen4exp_verify::{verify_qwen4exp_ex_maint, Qwen4ExpRowCkpt, Qwen4ExpVerifyScratch, VERIFY_M_MAX};
use crate::model::arch::qwen4exp_mtp::Qwen4ExpMtpHead;
pub use crate::model::mtp_qwen4moe_policy::MtpRunStats;
use crate::model::mtp_qwen4moe_policy::{
    accept_round, emit_one, prefix_hash, q4e_eos_mask_rows, q4e_prompt_end_rung, run_rounds, Emit, Finish, Q4mCarry, Q4mSpecModel, SampledPicker,
    K_MAX,
};
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::ModelWeights;

/// Hyper-connection streams (rows of the residual are `HC * hidden` f32).
pub(crate) const HC: usize = 4;
/// Rows a verify can carry (`VERIFY_M_MAX`): `k + 1` with `k <= K_MAX`.
const FEED_ROWS_MAX: usize = K_MAX + 1;
// `hc_dev` is the verify's `hc_dev` destination and the head's feed rows: both hold `VERIFY_M_MAX` rows.
const _: () = assert!(FEED_ROWS_MAX == VERIFY_M_MAX);

fn d2d_f32(op: &str, dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst as *mut u8, src as *const u8, (n * std::mem::size_of::<f32>()) as i64)
    };
    anyhow::ensure!(rc == 0, "qwen4exp mtp loop {op}: device copy rc={rc}");
    Ok(())
}

/// Lowest index of the maximum, NaN never chosen (strict `>`, as the GPU argmax and the AR host argmax).
fn host_argmax(logits: &[f32]) -> u32 {
    let (mut best, mut best_v) = (0u32, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best = i as u32;
            best_v = v;
        }
    }
    best
}

/// H13: owns the head KV (`Qwen4ExpMtpKv`, which holds the head's rows / MoE work scratch), the per-row rollback
/// checkpoints (WP-S1q13) and the verify scratch. WP-S1q5 only allocates it (`new`); the fields fill on first use.
#[derive(Default)]
pub struct Qwen4ExpMtpScratch {
    kv: Option<Qwen4ExpMtpKv>,
    ckpt: Qwen4ExpRowCkpt,
    vs: Option<Qwen4ExpVerifyScratch>,
    /// Host LRU of trunk hc rows h_{p-1} at the prefill rungs (cap 0 = off; the route sets the cap per request and
    /// reads it for `head_exact`, as the q4m scratch does).
    pub carry: Q4mCarry,
}

impl Qwen4ExpMtpScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// `generate_mtp_qwen4exp_ex` result: the shared counters plus `eos_masked` (C-LOOP).
#[derive(Clone, Copy, Debug)]
pub struct Q4eRunInfo {
    pub stats: MtpRunStats,
    pub eos_masked: u32,
    /// Rounds with `n_accepted < K_eff` (printed as `rejected_rounds`).
    pub rejected_rounds: usize,
    /// Prompt rows `hooked_prefill` actually prefilled (the sum of `e - call_start`) and its prefill calls (RT-144).
    pub prefill_rows: usize,
    pub prefill_calls: usize,
}

/// What a radix-hit start hands the generate fn (the q4m `Q4mResume` form): start position, carry row, chunk-end
/// callback and carry puts. `cold()` is a fresh session from position 0.
pub struct Q4eResume<'a> {
    /// First prompt position to prefill (`session.pos` must equal it).
    pub start: usize,
    /// Trunk residual row h_{start-1} (`HC * hidden` f32); `None` or a wrong length = head absent (zero row).
    pub carry: Option<Vec<f32>>,
    /// Called after each prefill call that ends on a rung: `(gc, pos after, pos before)`.
    pub on_chunk_end: Option<&'a mut dyn FnMut(&mut GpuSessionCache, usize, usize)>,
    /// Put h_{e-1} into `scratch.carry` at every rung `e`.
    pub carry_puts: bool,
    /// The prompt (the key of `prefix_hash` for the carry puts).
    pub carry_key: &'a [u32],
    /// Rungs only at `e % chunk_rung == 0` (0 = none).
    pub chunk_rung: usize,
    /// The engine pool block count the head pool is indexed by (0 = none; `head_blocks` still covers a standalone cache).
    pub head_blocks: usize,
    /// Capacity to re-arm the carry LRU with after a head-pool re-alloc.
    pub carry_cap: usize,
    /// Sampled request (plan 34.20.3a): the picker that samples the first token and every verify row. `None` = greedy
    /// (the device-argmax path, no row copy).
    pub sampler: Option<SampledPicker>,
}

impl Q4eResume<'_> {
    pub fn cold() -> Self {
        Q4eResume {
            start: 0,
            carry: None,
            on_chunk_end: None,
            carry_puts: false,
            carry_key: &[],
            chunk_rung: 0,
            head_blocks: 0,
            carry_cap: 0,
            sampler: None,
        }
    }
}

/// The hook side of `hooked_prefill`: rung callback, carry puts, the carry row to start from, and the measured
/// counters (`rows`, `calls`) it fills.
pub(crate) struct HookState<'a> {
    pub on_chunk_end: Option<&'a mut dyn FnMut(&mut GpuSessionCache, usize, usize)>,
    pub carry: Option<&'a mut Q4mCarry>,
    pub key: &'a [u32],
    pub chunk_rung: usize,
    /// h_{start-1} when `start > 0` (None = zero row, head absent).
    pub carry_row: Option<Vec<f32>>,
    pub rows: usize,
    pub calls: usize,
}

impl HookState<'_> {
    pub(crate) fn none() -> Self {
        HookState { on_chunk_end: None, carry: None, key: &[], chunk_rung: 0, carry_row: None, rows: 0, calls: 0 }
    }
}

/// The prefill call cuts of `[start, n_all)` (RT-142): the cuts of `q4e_prefill_splits(n_all, chunk)` above `start`,
/// then `n_all`; a cut one row past the previous end is merged away (a hook cannot take the one-row decode step).
/// Same fn as the AR scheduler cuts (`replay_window_ends`, one formula). Returns `(call_start, e)` pairs.
pub(crate) fn call_ends(start: usize, n_all: usize, chunk: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut s = start;
    for end in laiath_runtime::scheduler::replay_window_ends(start, n_all, chunk, Some(crate::model::mtp_qwen4moe::MTP_PAGE)) {
        out.push((s, end));
        s = end;
    }
    out
}

/// Test-only count of hook passes (F3: a multi-pass prefill must be observed).
#[cfg(test)]
static HOOK_PASSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Prefill `prompt` with the head hook (C-HOOK) and fill the head KV: row r pairs `e(t_r)` with the trunk residual
/// row of position r-1 (H9: a zero row at position 0). The hook copies the pass rows device-to-device into a call
/// buffer (a hook runs inside `prefill_qwen4exp_with`, which holds `gc`, and the head call needs `gc`); after each
/// prefill call ONE batched K/V-only draft pass (`kv_draft_pass`) writes the call's head rows. `h_prev` ends holding the residual
/// row of the last prompt position. Returns the last prefill logits (host).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hooked_prefill(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    kv: &mut Qwen4ExpMtpKv,
    prompt: &[u32],
    start: usize,
    chunk: usize,
    h_prev: &DeviceBuffer<f32>,
    hs: &mut HookState<'_>,
) -> Result<Vec<f32>> {
    let wide = HC * weights.hidden_size;
    let n_all = prompt.len();
    // H9: a zero row at position 0 (or at `start` without a usable carry row = head absent).
    let h0 = match hs.carry_row.as_deref() {
        Some(row) if start > 0 && row.len() == wide => row.to_vec(),
        _ => vec![0.0f32; wide],
    };
    h_prev.copy_from_host(&h0)?;
    let profile_prefill = laiath_diag::diag_env!("LAIATH_PROFILE_PREFILL").is_ok();
    let mut rows_buf: Option<DeviceBuffer<f32>> = None;
    let mut logits: Vec<f32> = Vec::new();
    for (call_start, end) in call_ends(start, n_all, chunk) {
        let ids = &prompt[call_start..end];
        let n = ids.len();
        gc.ensure_paged_block_capacity_self(end - 1)?;
        if rows_buf.as_ref().map_or(true, |b| b.len() < n * wide) {
            rows_buf = Some(gpu.alloc::<f32>(n * wide)?);
        }
        let rb = rows_buf.as_ref().expect("rows buffer ensured");
        let mut seen = 0usize;
        {
            let mut hook = |c: ChunkRowsE<'_>| -> Result<()> {
                anyhow::ensure!(
                    c.pos0 == call_start + seen && c.ids == &ids[seen..seen + c.m],
                    "qwen4exp mtp hook: pass at {} (ids {}) is not the next rows after {seen}", c.pos0, c.ids.len()
                );
                #[cfg(test)]
                HOOK_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                d2d_f32("hook rows", unsafe { rb.as_mut_ptr().add(seen * wide) }, c.hc_rows, c.m * wide)?;
                seen += c.m;
                Ok(())
            };
            let r = prefill_qwen4exp_with(weights, ids, session, gpu, Some(&mut *gc), call_start, Some(&mut hook))?;
            logits = r.logits;
        }
        anyhow::ensure!(seen == n, "qwen4exp mtp hook saw {seen} of {n} rows");
        hs.rows += n;
        hs.calls += 1;
        #[cfg(test)]
        if let Some(cap) = crate::model::forward::qwen4exp_mtp::KV_PASS_CAPTURE.lock().unwrap().as_mut() {
            let (mut rows_h, mut hp) = (vec![0.0f32; n * wide], vec![0.0f32; wide]);
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                    rows_h.as_mut_ptr() as *mut u8, rb.as_ptr() as *const u8, (n * wide * std::mem::size_of::<f32>()) as i64)
            };
            h_prev.copy_to_host(&mut hp)?;
            cap.push(crate::model::forward::qwen4exp_mtp::KvPassCall {
                ids: ids.to_vec(), rows: rows_h, h_prev: hp, call_start,
            });
        }
        let t_pass = std::time::Instant::now();
        kv_draft_pass(weights, head, kv, gc, ids, h_prev.as_ptr(), rb.as_ptr(), call_start, session.max_context, gpu)?;
        if profile_prefill {
            let tiles = fill_tiles(n, fill_tile_rows());
            crate::eprint_line(&format!(
                "[q4e_mtp] kvpass calls={} rows={n} ms={:.1} tiles={tiles:?}", hs.calls, t_pass.elapsed().as_secs_f64() * 1e3
            ));
        }
        d2d_f32("carry row", h_prev.as_mut_ptr(), unsafe { rb.as_ptr().add((n - 1) * wide) }, wide)?;
        // A rung: trunk state is at `end` (the head pass above does not touch it), h_prev = h_{end-1}.
        if hs.chunk_rung > 0 && (end % hs.chunk_rung == 0 || end == q4e_prompt_end_rung(n_all)) {
            if let Some(cb) = hs.on_chunk_end.as_mut() {
                cb(&mut *gc, end, call_start);
            }
            if let Some(c) = hs.carry.as_mut() {
                anyhow::ensure!(hs.key.len() >= end, "qwen4exp mtp carry put: key {} shorter than rung {end}", hs.key.len());
                let mut row = vec![0.0f32; wide];
                h_prev.copy_to_host(&mut row)?;
                c.put(prefix_hash(&hs.key[..end]), end, row);
            }
        }
    }
    Ok(logits)
}

/// GPU model of the round loop: trunk (verify + snapshot / replay) and the MTP head.
struct Q4eSpec<'a> {
    weights: &'a ModelWeights,
    head: &'a Qwen4ExpMtpHead,
    gpu: &'a GpuDevice,
    gc: &'a mut GpuSessionCache,
    session: &'a mut Session,
    kv: &'a mut Qwen4ExpMtpKv,
    ckpt: &'a mut Qwen4ExpRowCkpt,
    vs: &'a mut Qwen4ExpVerifyScratch,
    /// Checkpoint slots (`q4e_mtp_slots(Ok(k))`).
    slots: usize,
    max_ctx: usize,
    eos: u32,
    /// `eos_mask_min` (H12): the AR mask covers emitted indices `< min`.
    min: usize,
    /// Tokens emitted so far (the first token included): the emitted index of the next verify row 0.
    emitted: usize,
    /// Rows held by `hc_dev`: the last verify's row count; after the prefill the single row h_{P-1} (H4).
    hc_len: usize,
    /// Device trunk residual rows `[FEED_ROWS_MAX, wide]` of the last verify (written by `verify_qwen4exp_ex`
    /// through its `hc_dev` argument; after the prefill row 0 is the carry row), read by the head feed calls.
    hc_dev: DeviceBuffer<f32>,
    /// Slot of `kv.hc_pp` holding the last draft call's one residual row (row 0), which the next chained step reads.
    chain: Option<usize>,
    chain_pos: usize,
    /// Draft index inside the current round (the emitted index of draft j is `emitted + j`).
    draft_j: usize,
    /// `session.pos` before the last verify (the replay target).
    pre_pos: usize,
    last_ids: Vec<u32>,
    kept: usize,
    eos_masked: u32,
    /// Bitmask of the last `do_verify` (bit r: masked row r whose unmasked argmax was `eos`); cleared by `do_replay`.
    eos_bits: u32,
    /// Rounds with `n_accepted < K_eff`, computed by `q4e_round_rejected` (DA-7; independent of rows emitted).
    rejects: usize,
    /// Verify calls so far (the round index of the test draft log).
    round: u32,
    /// WP-S1q42 (diag only, idle unless `LAIATH_Q4E_ROUND_HITS=1`): host stamps of the current round.
    rc: RoundClock,
    /// Sampled request: samples the verify targets (`None` = greedy: the device argmax, no row copy).
    picker: Option<SampledPicker>,
    /// Host copy of the first m rows of the verify logits (`VERIFY_M_MAX x vocab`, allocated once; empty when greedy).
    rows_host: Vec<f32>,
    err: Option<anyhow::Error>,
}

/// DA-7: a round is rejected iff `n_accepted < K_eff`, computed from the verify ids and argmax exactly as
/// `accept_round` does (independent of how many rows a stop or cancel let through).
pub(crate) fn q4e_round_rejected(ids: &[u32], argmax: &[u32]) -> bool {
    let drafts = &ids[1..];
    accept_round(drafts, argmax, usize::MAX, &|_| false).n_accepted < drafts.len()
}

/// A request-exit guard: every swapped GDN handle goes home, whatever the exit (Cancel, `model.err`, a panic in
/// `on_token`). `home` empty (the normal exit already ran `home_back`) makes this a no-op.
impl Drop for Q4eSpec<'_> {
    fn drop(&mut self) {
        self.rc_flush();
        if let Err(e) = self.ckpt.home_back(&mut *self.gc) {
            crate::eprint_line(&format!("[q4e_mtp] home_back in drop failed: {e:#}"));
        }
    }
}

/// Test-only: make the next `do_verify` that follows a restore fail.
#[cfg(test)]
static INJECT_VERIFY_ERR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test-only: per-round draft log `(round index, drafts of that round)`, appended in `do_verify` once the round's
/// drafts are known (U8, RT-100).
#[cfg(test)]
pub(crate) static DRAFT_LOG: std::sync::Mutex<Vec<(u32, Vec<u32>)>> = std::sync::Mutex::new(Vec::new());

/// Test-only: one sampled verify round as the round observer saw it (WP-S1q32w U4, RT-416).
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct SampledRound {
    /// Tokens emitted before the round (the emitted index of row 0).
    pub emitted: usize,
    pub ids: Vec<u32>,
    /// `ids.len() x vocab` f32 exactly as copied from the verify scratch (before the stop mask and the sampler).
    pub rows: Vec<f32>,
    /// The device `out.argmax` (flags false: masked on rows `< mask_rows`).
    pub dev_argmax: Vec<u32>,
    /// The picked targets (`u32::MAX` after the first mismatch).
    pub targets: Vec<u32>,
    pub mask_rows: usize,
    /// Wall time of the logits copy to the host and of `SampledPicker::pick` (the `Q32A-HOST` line).
    pub d2h: std::time::Duration,
    pub pick: std::time::Duration,
}

/// Test-only round observer: `Some(f)` = `f` runs after every sampled pick with that round's [`SampledRound`]
/// (rows exactly as copied, so the test computes its own checks); `None` = not observed.
#[cfg(test)]
pub(crate) static SAMPLED_OBS: std::sync::Mutex<Option<Box<dyn FnMut(&SampledRound) + Send>>> = std::sync::Mutex::new(None);

/// Test-only: run the per-draft host hand-off (`mtp_batch` / `mtp_chain` with a readback per draft) instead of the
/// device chain; the oracle arm of `device_chain_equals_host_chain` (WP-S1q26b U2).
#[cfg(test)]
static HOST_CHAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test-only: make the next chain step of `do_drafts` fail before its draft call (draft_chain_error_drains).
#[cfg(test)]
static INJECT_CHAIN_ERR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test-only (WP-S1q78): make a chain step of `do_drafts` fail when the round index (`Q4eSpec::round`, the number of
/// verifies done) is >= this value; `usize::MAX` = off. Fires once (the value is reset to `usize::MAX` when it fires).
#[cfg(test)]
static INJECT_CHAIN_ERR_ROUND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Test-only: number of round-level drains `do_drafts` ran on its error path.
#[cfg(test)]
pub(crate) static DRAFT_ERR_DRAINS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test-only: sum of `eos_bits.count_ones()` over verify calls (what the pre-FIX1 code counted).
#[cfg(test)]
static EOS_TOP_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Q4eSpec<'_> {
    fn fail(&mut self, e: anyhow::Error) {
        if self.err.is_none() {
            self.err = Some(e);
        }
    }

    /// The feed rows are already on the device (`hc_dev`, H4): a length check only.
    fn upload_feed_rows(&mut self, len: usize) -> Result<()> {
        anyhow::ensure!(
            len >= 1 && len <= FEED_ROWS_MAX && len <= self.hc_len,
            "qwen4exp mtp: feed of {len} rows but {} hc rows held", self.hc_len
        );
        Ok(())
    }

    fn draft_mask(&self) -> MtpNeedE {
        MtpNeedE::Draft { eos_mask: self.emitted + self.draft_j < self.min, eos: self.eos }
    }

    /// One round's `k` drafts as one device chain (WP-S1q26b, RD4): the batch call (tail on its last row) writes its
    /// argmax into the device slot `kv.tok[0]`, chain call `j` gathers its input row from slot `j - 1` and writes slot
    /// `j`, and the host reads the `k` ids with one d2h after the last call.
    ///
    /// WAR (RT-296): the `k <= K_MAX` position writes of the batch and chain calls have no drain between them; the
    /// positions ring of WP-S1q26a has `K_MAX + 1` slots, so no slot is rewritten before the round's one draft readback
    /// (the drained point). The batch call's pinned ids stage is written once per round before the batch call and is
    /// retired by the same readback. `kv.tok` holds `M_CHUNK = 8 >= K_MAX` slots.
    fn do_drafts(&mut self, toks: &[u32], k: usize) -> Result<Vec<u32>> {
        anyhow::ensure!(k >= 1 && k <= K_MAX, "qwen4exp mtp: {k} drafts per round outside 1..={K_MAX}");
        let (q, len) = (self.session.pos, toks.len());
        self.upload_feed_rows(len)?;
        self.chain_pos = q + 1;
        self.draft_j = 0;
        let need = self.draft_mask();
        let out = mtp_forward_dev(
            self.weights, self.head, self.kv, self.gc, DraftIn::Host(toks), self.hc_dev.as_ptr(), q + 1 - len, need, 0,
            self.gpu,
        )?;
        self.chain = out.hc_slot;
        self.draft_j = 1;
        let rest = (|| -> Result<Vec<u32>> {
            for j in 1..k {
                #[cfg(test)]
                if self.round as usize >= INJECT_CHAIN_ERR_ROUND.load(std::sync::atomic::Ordering::Relaxed) {
                    INJECT_CHAIN_ERR_ROUND.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
                    anyhow::bail!("qwen4exp mtp: injected chain error at round (test)");
                }
                #[cfg(test)]
                if INJECT_CHAIN_ERR.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    anyhow::bail!("qwen4exp mtp: injected chain error (test)");
                }
                let slot =
                    self.chain.take().ok_or_else(|| anyhow::anyhow!("qwen4exp mtp chain without a previous draft call"))?;
                // The call below writes the other slot (`hc_next` is the flip of `slot`), so this read is never overwritten.
                let h = self.kv.hc_rows_ptr(slot);
                let pos = self.chain_pos;
                self.chain_pos += 1;
                let need = self.draft_mask();
                let out = mtp_forward_dev(
                    self.weights, self.head, self.kv, self.gc, DraftIn::Slot(j - 1), h, pos, need, j, self.gpu,
                )?;
                self.chain = out.hc_slot;
                self.draft_j += 1;
            }
            // WP-S1q78: the draft chain is submitted; the owed maintenance `post` (its host scan, selection and tier
            // copy submits) overlaps the draft kernels, before the readback below. The queue is drained as of the
            // verify argmax readback (`drained = true`). A post error fails this draft call, as a verify error would.
            if maint_overlap_on() {
                self.weights.with_decode_ssd_pool(|pool| pool.table_maintain_post(true))?;
            }
            self.kv.read_tok(k)
        })();
        if rest.is_err() {
            // RT-108 at round level: the batch call's ids stage copy is retired only by the round's readback; a
            // round that fails after the batch call drains the queue so a later `HostBuffer` drop never frees
            // pinned memory a DMA still reads.
            let _ = unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            // WP-S1q78 (RT-q78-5): a failed draft does not end the round (`run_rounds` still verifies), and serial
            // ran this step inside verify r: the owed post runs now with a full device sync, never discarded. Its
            // own error is ignored here (`step` rolled an IO error back and counted it); the draft error is returned.
            if maint_overlap_on() {
                let _ = self.weights.with_decode_ssd_pool(|pool| pool.table_maintain_post_err());
            }
            #[cfg(test)]
            DRAFT_ERR_DRAINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        rest
    }

    /// Test oracle: the per-draft host hand-off (one blocking readback and one host id per draft).
    #[cfg(test)]
    fn do_batch(&mut self, toks: &[u32]) -> Result<u32> {
        let (q, len) = (self.session.pos, toks.len());
        self.upload_feed_rows(len)?;
        self.chain_pos = q + 1;
        self.draft_j = 0;
        let need = self.draft_mask();
        let out = mtp_forward_qwen4exp(
            self.weights, self.head, self.kv, self.gc, toks, self.hc_dev.as_ptr(), q + 1 - len, need, self.gpu,
        )?;
        let d = *out.draft.last().ok_or_else(|| anyhow::anyhow!("qwen4exp mtp draft call returned no draft"))?;
        anyhow::ensure!(out.draft.len() == 1, "qwen4exp mtp draft call returned {} drafts, expected one", out.draft.len());
        self.chain = out.hc_slot;
        self.draft_j = 1;
        Ok(d)
    }

    #[cfg(test)]
    fn do_chain(&mut self, tok: u32) -> Result<u32> {
        let slot = self.chain.take().ok_or_else(|| anyhow::anyhow!("qwen4exp mtp chain without a previous draft call"))?;
        // The call below writes the other slot (`hc_next` is the flip of `slot`), so this read is never overwritten.
        let h = self.kv.hc_rows_ptr(slot);
        let pos = self.chain_pos;
        self.chain_pos += 1;
        let need = self.draft_mask();
        let out = mtp_forward_qwen4exp(self.weights, self.head, self.kv, self.gc, &[tok], h, pos, need, self.gpu)?;
        let d = *out.draft.last().ok_or_else(|| anyhow::anyhow!("qwen4exp mtp draft call returned no draft"))?;
        self.chain = out.hc_slot;
        self.draft_j += 1;
        Ok(d)
    }

    fn do_verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        let end = self.session.pos + ids.len();
        anyhow::ensure!(end <= self.max_ctx, "qwen4exp verify: {end} positions exceed max_ctx {}", self.max_ctx);
        // WP-S1q78 (RT-q78-6): a post still owed (the round's draft failed before its post call) runs serially here,
        // so this verify's forward never runs without the previous step's applies.
        self.maint_flush()?;
        self.gc.ensure_paged_block_capacity_self(end - 1)?;
        if ids.len() > 1 {
            // A reject is possible only when drafts ride along: allocate the row checkpoints (first verify only)
            // and take the host copies of both PLE histories and the position. No pre-verify device copy.
            self.ckpt.ensure(self.gpu, self.gc, self.slots)?;
            self.ckpt.begin(self.gc, self.session);
        }
        #[cfg(test)]
        {
            if self.ckpt.home_pending() && INJECT_VERIFY_ERR.swap(false, std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!("qwen4exp mtp: injected verify error after a restore (test)");
            }
        }
        self.pre_pos = self.session.pos;
        self.last_ids.clear();
        self.last_ids.extend_from_slice(ids);
        self.kept = ids.len();
        let mask_rows = q4e_eos_mask_rows(self.emitted, self.min, ids.len());
        let (out, eos_bits) = verify_qwen4exp_ex_maint(
            self.weights, ids, self.session, self.gpu, self.gc, self.vs, false, false, mask_rows, self.eos,
            if ids.len() > 1 { Some(&mut *self.ckpt) } else { None }, Some(&self.hc_dev), true,
        )?;
        #[cfg(test)]
        {
            if ids.len() > 1 {
                DRAFT_LOG.lock().unwrap().push((self.round, ids[1..].to_vec()));
            }
        }
        self.round += 1;
        // Sampled request (plan 34.20.3a): the targets are drawn from the copied rows; the device argmax and its
        // `eos_bits` do not describe a sampled pick. Greedy: HEAD code (no row copy).
        let targets = if self.picker.is_some() {
            self.eos_bits = 0;
            self.pick_targets(ids, &out.argmax, mask_rows)?
        } else {
            self.eos_bits = eos_bits;
            #[cfg(test)]
            EOS_TOP_ROWS.fetch_add(eos_bits.count_ones() as usize, std::sync::atomic::Ordering::Relaxed);
            out.argmax
        };
        if q4e_round_rejected(ids, &targets) {
            self.rejects += 1;
        }
        self.hc_len = ids.len();
        Ok(targets)
    }

    /// Sampled verify targets: copy the first `ids.len()` rows of the verify scratch logits (written before the
    /// argmax readback that synced the queue) into the once-allocated host buffer and let the picker draw them.
    fn pick_targets(&mut self, ids: &[u32], dev_argmax: &[u32], mask_rows: usize) -> Result<Vec<u32>> {
        let (m, vocab) = (ids.len(), self.weights.vocab_size);
        anyhow::ensure!(
            m <= VERIFY_M_MAX && self.rows_host.len() >= m * vocab,
            "qwen4exp sampled verify: {m} rows of {vocab} exceed the host row buffer ({} floats)", self.rows_host.len()
        );
        let buf = &mut self.rows_host[..m * vocab];
        #[cfg(test)]
        let t0 = std::time::Instant::now();
        self.vs.logits_dev().copy_to_host(buf)?;
        #[cfg(test)]
        let d2h = t0.elapsed();
        #[cfg(test)]
        let observed = SAMPLED_OBS.lock().unwrap().is_some().then(|| buf.to_vec());
        #[cfg(test)]
        let t1 = std::time::Instant::now();
        let picker = self.picker.as_mut().expect("pick_targets runs with a picker");
        let targets = picker.pick(buf, vocab, &ids[1..], self.emitted);
        #[cfg(test)]
        let pick = t1.elapsed();
        #[cfg(test)]
        if let (Some(rows), Some(obs)) = (observed, SAMPLED_OBS.lock().unwrap().as_mut()) {
            obs(&SampledRound {
                emitted: self.emitted, ids: ids.to_vec(), rows, dev_argmax: dev_argmax.to_vec(), targets: targets.clone(), mask_rows,
                d2h, pick,
            });
        }
        #[cfg(not(test))]
        let _ = (dev_argmax, mask_rows);
        Ok(targets)
    }

    /// Make the state after the `accepted` rows of the last verify the live state (the per-row checkpoint of row
    /// `keep - 1`; no trunk pass, bitwise equal to a replay of `accepted`; the hc rows of the first verify stay
    /// valid for the next catch-up batch).
    fn do_replay(&mut self, accepted: &[u32]) -> Result<()> {
        let keep = accepted.len();
        anyhow::ensure!(
            keep >= 1 && keep < self.last_ids.len(),
            "qwen4exp restore: keep {keep} of {} rows", self.last_ids.len()
        );
        self.ckpt.restore(keep - 1, accepted, self.gc, self.session)?;
        anyhow::ensure!(
            self.session.pos == self.pre_pos + keep,
            "qwen4exp restore left session.pos {} != {}", self.session.pos, self.pre_pos + keep
        );
        self.eos_bits = 0;
        self.kept = accepted.len();
        Ok(())
    }
}

impl Q4mSpecModel for Q4eSpec<'_> {
    fn room(&self) -> usize {
        if self.err.is_some() {
            return 0;
        }
        self.max_ctx.saturating_sub(self.session.pos)
    }

    fn mtp_drafts(&mut self, feed: &[u32], k: usize) -> Vec<u32> {
        let t_draft = self.rc_begin();
        // Test oracle of `device_chain_equals_host_chain`: the per-draft host hand-off (`do_batch` / `do_chain`).
        #[cfg(test)]
        if HOST_CHAIN.load(std::sync::atomic::Ordering::Relaxed) {
            // WP-S1q78: this path has no `post` call site; a pending post runs serially before the loop.
            if let Err(e) = self.maint_flush() {
                self.fail(e);
            }
            let mut drafts: Vec<u32> = Vec::with_capacity(k);
            for j in 0..k {
                let r = if j == 0 { self.do_batch(feed) } else { self.do_chain(drafts[j - 1]) };
                match r {
                    Ok(d) => drafts.push(d),
                    Err(e) => {
                        self.fail(e);
                        drafts.push(0);
                    }
                }
            }
            return drafts;
        }
        let r = match self.do_drafts(feed, k) {
            Ok(d) => d,
            Err(e) => {
                self.fail(e);
                vec![0; k]
            }
        };
        self.rc_draft_done(t_draft);
        r
    }

    fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
        let t_verify = round_hits_trace().then(std::time::Instant::now);
        match self.do_verify(ids) {
            Ok(a) => {
                // WP-S1q42: the verify span ends here, before every diag print and the `hits` copy below.
                self.rc_verify_done(t_verify);
                let t_diag = t_verify.map(|_| std::time::Instant::now());
                if win_trace() {
                    crate::eprint_line(&q4e_win_line(self.emitted, ids, &a));
                }
                if round_hits_trace() {
                    if let Some(l) = q4e_round_line(self.weights, self.round.saturating_sub(1) as usize, ids, &a) {
                        // Held until the round ends (`rc_flush`), then printed with the `ms_*` fields appended.
                        self.rc.held = Some(l);
                    }
                }
                if let Some(t) = t_diag {
                    self.rc.diag_ms = ms(t.elapsed());
                }
                a
            }
            Err(e) => {
                self.fail(e);
                vec![0; ids.len()]
            }
        }
    }

    fn rollback_replay(&mut self, accepted: &[u32]) {
        if let Err(e) = self.do_replay(accepted) {
            self.fail(e);
        }
    }

    fn on_emit(&mut self, row: usize, tok: u32) {
        self.emitted += 1;
        if let Some(p) = self.picker.as_mut() {
            p.push(tok);
        }
        if row < 32 && (self.eos_bits >> row) & 1 == 1 {
            self.eos_masked += 1;
        }
    }

    /// k_eff = 0 round: head KV rows of the feed, no draft read.
    fn catch_up(&mut self, toks: &[u32]) {
        let t_draft = self.rc_begin();
        let (q, len) = (self.session.pos, toks.len());
        // WP-S1q78: a pending post runs serially before this forward.
        let r = self.maint_flush().and_then(|()| self.upload_feed_rows(len)).and_then(|()| {
            mtp_forward_qwen4exp(
                self.weights, self.head, self.kv, self.gc, toks, self.hc_dev.as_ptr(), q + 1 - len, MtpNeedE::KvOnly, self.gpu,
            )
            .map(|_| ())
        });
        if let Err(e) = r {
            self.fail(e);
        }
        self.rc_draft_done(t_draft);
    }

    /// Decode end: keep the first `keep` ids of the last verify; the rest is rolled back.
    fn settle(&mut self, keep: usize) {
        if self.err.is_some() || keep >= self.last_ids.len() {
            return;
        }
        let ids = self.last_ids[..keep].to_vec();
        if let Err(e) = self.do_replay(&ids) {
            self.fail(e);
        }
    }

    fn failed(&self) -> bool {
        self.err.is_some()
    }
}

/// Greedy MTP-speculative generation (C-LOOP): hooked prefill (head KV), first token, then rounds of draft ->
/// verify -> accept -> rollback / replay -> emit. `max_new` counts every emitted token including the first.
/// `eos` / `eos_mask_min` carry the H12 mask (C-EOSARGS `loop_min`): the first token, every verify row and every
/// draft argmax with emitted index `< eos_mask_min` exclude `eos`. `session.pos` must equal `resume.start` (0 when
/// cold; WP-S1q16 resume: a rung start, carry row, chunk-end callback and carry puts).
/// `chunk` = prompt tokens per prefill call. Prints the `[q4e_mtp] done ...` line.
#[allow(clippy::too_many_arguments)]
pub fn generate_mtp_qwen4exp(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    prompt: &[u32],
    chunk: usize,
    max_new: usize,
    k: usize,
    eos: u32,
    eos_mask_min: usize,
    scratch: &mut Qwen4ExpMtpScratch,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<MtpRunStats> {
    Ok(generate_mtp_qwen4exp_ex(
        weights, gpu, gc, session, prompt, chunk, max_new, k, eos, eos_mask_min, scratch, Q4eResume::cold(), is_stop, on_token,
    )?
    .stats)
}

/// [`generate_mtp_qwen4exp`] that also returns `eos_masked`.
#[allow(clippy::too_many_arguments)]
pub fn generate_mtp_qwen4exp_ex(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    prompt: &[u32],
    chunk: usize,
    max_new: usize,
    k: usize,
    eos: u32,
    eos_mask_min: usize,
    scratch: &mut Qwen4ExpMtpScratch,
    resume: Q4eResume<'_>,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<Q4eRunInfo> {
    anyhow::ensure!(!prompt.is_empty(), "qwen4exp MTP generate: empty prompt");
    anyhow::ensure!((1..=K_MAX).contains(&k), "qwen4exp MTP generate: k={k} not in 1..={K_MAX}");
    anyhow::ensure!(
        session.pos == resume.start,
        "qwen4exp MTP generate: session.pos {} != resume start {}", session.pos, resume.start
    );
    // The `pick_replay_snap_pos` guard: a hook cannot take a one-row call, so a start one row short of the end is refused.
    anyhow::ensure!(
        resume.start < prompt.len() && prompt.len() - resume.start != 1,
        "qwen4exp MTP generate: resume start {} with prompt {}", resume.start, prompt.len()
    );
    anyhow::ensure!(
        !resume.carry_puts || resume.carry_key.len() == prompt.len(),
        "qwen4exp MTP generate: carry_key {} != prompt {}", resume.carry_key.len(), prompt.len()
    );
    let head = weights
        .qwen4exp
        .as_ref()
        .and_then(|g| g.mtp.as_ref())
        .ok_or_else(|| anyhow::anyhow!("qwen4exp MTP generate: no MTP head loaded"))?;
    let max_ctx = session.max_context;
    anyhow::ensure!(prompt.len() <= max_ctx, "qwen4exp MTP generate: prompt {} exceeds max_ctx {max_ctx}", prompt.len());
    let mut info = Q4eRunInfo {
        stats: MtpRunStats { rounds: 0, drafted: 0, accepted: 0, max_run: 0, accept_hist: [0; K_MAX + 1], finish: Finish::Length },
        eos_masked: 0,
        rejected_rounds: 0,
        prefill_rows: 0,
        prefill_calls: 0,
    };
    if max_new == 0 {
        return Ok(info);
    }

    let Q4eResume { start, carry: carry_row, on_chunk_end, carry_puts, carry_key, chunk_rung, head_blocks, carry_cap, sampler } = resume;
    let mut sampler = sampler;
    let sampled = sampler.is_some();
    let Qwen4ExpMtpScratch { kv, ckpt, vs, carry } = scratch;
    if ckpt.home_pending() {
        // Cannot occur (every exit runs `home_back`); never a permanent outage: rebuild the checkpoints.
        ckpt.reset();
    }
    // DA-44: the head pool is indexed by trunk block ids; `n_blocks` is the same on every call of a process.
    let n_blocks = Qwen4ExpMtpKv::head_blocks(head_blocks, max_ctx, gc.page_size);
    let realloc = Qwen4ExpMtpKv::ensure(kv, gpu, weights, max_ctx, gc.page_size, n_blocks)?;
    // RT-123: a re-allocated head pool lost the head rows of every published entry, so no carry row may later
    // claim `head=exact`; this call starts head=absent too.
    let carry_row = if realloc {
        carry.set_cap(0);
        carry.set_cap(carry_cap);
        None
    } else {
        carry_row
    };
    Qwen4ExpVerifyScratch::ensure(vs, gpu, weights)?;
    let kv = kv.as_mut().expect("kv ensured");
    let vs = vs.as_mut().expect("verify scratch ensured");
    let wide = HC * weights.hidden_size;
    let h_prev = gpu.alloc::<f32>(wide)?;

    let mut hs = HookState {
        // reborrow so the callback's object lifetime shortens to this struct's (invariant behind `&mut`)
        on_chunk_end: match on_chunk_end {
            Some(f) => Some(&mut *f),
            None => None,
        },
        carry: if carry_puts { Some(&mut *carry) } else { None },
        key: carry_key,
        chunk_rung,
        carry_row,
        rows: 0,
        calls: 0,
    };
    let mut logits = hooked_prefill(weights, head, gpu, gc, session, kv, prompt, start, chunk, &h_prev, &mut hs)?;
    info.prefill_rows = hs.rows;
    info.prefill_calls = hs.calls;
    drop(hs);
    anyhow::ensure!(session.pos == prompt.len(), "qwen4exp MTP prefill ended at pos {} != {}", session.pos, prompt.len());

    // P1 (DA-54): seed the expert tier from the prefill heat once per request, before the first-token emit so the
    // cost lands in time-to-first-token, not decode time. Rollback: LAIATH_MOE_TABLE_SEED_MAX=0.
    weights.warm_start_decode_pool_from_heat();

    // First token: host argmax of the last prefill logits after the AR mask (H12), through the stop path.
    // Sampled request: the picker's own stop mask (generated 0) and the shared row sampler draw it (one draw, as AR).
    let first = if let Some(p) = sampler.as_mut() {
        let t = p.first(&mut logits);
        p.push(t);
        t
    } else {
        let masked_first = eos_mask_min > 0;
        if masked_first {
            if host_argmax(&logits) == eos {
                info.eos_masked += 1;
            }
            apply_stop_mask(&mut logits, &[eos]);
        }
        host_argmax(&logits)
    };
    match emit_one(first, is_stop, on_token) {
        Emit::Continue => {}
        Emit::Stop => {
            info.stats.finish = Finish::Stop;
            print_done(&info, k, sampled);
            return Ok(info);
        }
        Emit::Cancel => {
            info.stats.finish = Finish::Cancel;
            print_done(&info, k, sampled);
            return Ok(info);
        }
    }

    // Prefill carry row h_{P-1}: device-to-device into row 0 of `hc_dev` (no host round trip, H4).
    let hc_dev = gpu.alloc::<f32>(FEED_ROWS_MAX * wide)?;
    d2d_f32("prefill carry to hc_dev", hc_dev.as_mut_ptr(), h_prev.as_ptr(), wide)?;
    if round_hits_trace() {
        crate::model::expert_host_pool::arm_tier_timing();
        // Diag only: baseline of the per-round `hits` diff (prefill and seed hits are excluded).
        let _ = weights.with_decode_ssd_pool(|pool| {
            pool.table_round_hits_baseline();
            Ok(())
        });
    }
    let mut model = Q4eSpec {
        weights, head, gpu, gc, session, kv, ckpt, vs, slots: crate::model::mem_budget::q4e_mtp_slots(Ok(k)), max_ctx, eos, min: eos_mask_min, emitted: 1, hc_len: 1,
        hc_dev, chain: None, chain_pos: 0, draft_j: 0,
        pre_pos: 0, last_ids: Vec::new(), kept: 0, eos_masked: 0, eos_bits: 0, rejects: 0, round: 0, rc: RoundClock::default(),
        rows_host: if sampled { vec![0.0f32; VERIFY_M_MAX * weights.vocab_size] } else { Vec::new() },
        picker: sampler,
        err: None,
    };
    let stats = run_rounds(&mut model, first, k, max_new - 1, is_stop, on_token, &mut |t| t, &mut || usize::MAX);
    // WP-S1q78: the last verify's post is still owed (no further draft ran): run it serially now.
    if let Err(e) = model.maint_flush() {
        model.fail(e);
    }
    model.rc_flush();
    // Every swapped handle goes home before `gc` is used again (Cancel exits `run_rounds` without a settle).
    let home = model.ckpt.home_back(&mut *model.gc);
    if let Some(e) = model.err.take() {
        return Err(e);
    }
    home?;
    info.stats = stats;
    info.eos_masked += model.eos_masked;
    info.rejected_rounds = model.rejects;
    print_done_rejects(&info, k, model.rejects, sampled);
    Ok(info)
}

/// `LAIATH_Q4E_MTP_TRACE=1`: one `[q4e_mtp] win` line per verify window (read once; off by default).
fn win_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4E_MTP_TRACE").ok().as_deref() == Some("1"))
}

/// `LAIATH_Q4E_ROUND_HITS=1` (diag only, WP-S1q40): one `[q4e_round]` line per MTP round with a blocking D2H of the
/// table `hits` array (read once; off by default, always false without the `diagnostics` feature).
fn round_hits_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4E_ROUND_HITS").ok().as_deref() == Some("1"))
}

/// WP-S1q42 (diag only): host stamps of one MTP round, all in ms. A round runs from its draft entry
/// (`mtp_drafts` / `catch_up`) to the next round's draft entry (or the end of the run), so `run_rounds`'s accept,
/// emit (`on_token` callback included) and `rollback_replay` fall into `ms_other`. No device sync is added.
#[derive(Default)]
struct RoundClock {
    start: Option<std::time::Instant>,
    draft_ms: f64,
    verify_ms: f64,
    tier_ms: f64,
    diag_ms: f64,
    /// WP-S1q45: host ms inside `tier_copies_barrier` and the calls with tier copies pending (nested in verify).
    barrier_ms: f64,
    barrier_waits: u64,
    /// WP-S1q78 (knob on only): host ms of the overlapped maintenance `post`, nested in `draft_ms`.
    tier_post_ms: f64,
    /// The `[q4e_round]` line of the finished verify, waiting for the round end.
    held: Option<String>,
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// `ms_total=<f> ms_draft=<f> ms_verify=<f> ms_tier=<f> ms_other=<f> ms_diag=<f>` (WP-S1q42, appended to the
/// `[q4e_round]` line). `total` excludes `diag`; `verify` excludes `tier` (maintenance runs inside the verify forward);
/// `other = total - draft - verify - tier` (never negative). WP-S1q45: `ms_barrier=<f> barrier_waits=<n>` follow
/// `ms_diag`; `ms_barrier` is host time inside `tier_copies_barrier` and is NESTED in `ms_verify` (not additive).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn q4e_round_ms_suffix(total: f64, draft: f64, verify: f64, tier: f64, diag: f64, barrier: f64, waits: u64) -> String {
    let other = (total - draft - verify - tier).max(0.0);
    format!(
        "ms_total={total:.3} ms_draft={draft:.3} ms_verify={verify:.3} ms_tier={tier:.3} ms_other={other:.3} ms_diag={diag:.3} ms_barrier={barrier:.3} barrier_waits={waits}"
    )
}

impl Q4eSpec<'_> {
    /// Round start: print the previous round, reset the spans and zero the tier accumulator. Returns the draft
    /// stamp (`None` unless `LAIATH_Q4E_ROUND_HITS=1` in a diagnostics build: no clock read otherwise).
    fn rc_begin(&mut self) -> Option<std::time::Instant> {
        if !round_hits_trace() {
            return None;
        }
        self.rc_flush();
        let now = std::time::Instant::now();
        self.rc = RoundClock { start: Some(now), ..RoundClock::default() };
        let _ = crate::model::expert_host_pool::take_tier_ms();
        let _ = crate::model::expert_host_pool::take_barrier();
        if maint_overlap_on() {
            let _ = crate::model::expert_host_pool::take_tier_post_ms();
        }
        Some(now)
    }

    /// Draft span: from the round start to here (the MTP head steps and their argmax readback).
    fn rc_draft_done(&mut self, t: Option<std::time::Instant>) {
        if let Some(t) = t {
            self.rc.draft_ms = ms(t.elapsed());
            if maint_overlap_on() {
                self.rc.tier_post_ms = crate::model::expert_host_pool::take_tier_post_ms();
            }
        }
    }

    /// WP-S1q78: run a pending overlapped-maintenance `post` serially (full `device_sync`); no lock and no work when
    /// the knob is off.
    fn maint_flush(&self) -> Result<()> {
        if maint_overlap_on() {
            self.weights.with_decode_ssd_pool(|pool| pool.table_maintain_flush())?;
        }
        Ok(())
    }

    /// Verify span: `do_verify` (forward, tier maintenance inside it, argmax readback) minus the tier step.
    fn rc_verify_done(&mut self, t: Option<std::time::Instant>) {
        if let Some(t) = t {
            let all = ms(t.elapsed());
            self.rc.tier_ms = crate::model::expert_host_pool::take_tier_ms().min(all);
            self.rc.verify_ms = all - self.rc.tier_ms;
            (self.rc.barrier_ms, self.rc.barrier_waits) = crate::model::expert_host_pool::take_barrier();
            self.rc.start.get_or_insert(t);
        }
    }

    /// Round end: print the held `[q4e_round]` line with the `ms_*` fields (the `hits` copy and diag prints are
    /// excluded from `ms_total`).
    fn rc_flush(&mut self) {
        let Some(line) = self.rc.held.take() else { return };
        let total = self.rc.start.map_or(0.0, |t| ms(t.elapsed())) - self.rc.diag_ms;
        let c = &self.rc;
        let suffix = q4e_round_ms_suffix(total.max(0.0), c.draft_ms, c.verify_ms, c.tier_ms, c.diag_ms, c.barrier_ms, c.barrier_waits);
        if maint_overlap_on() {
            crate::eprint_line(&format!("{line} {suffix} ms_tier_post={:.3}", c.tier_post_ms));
        } else {
            crate::eprint_line(&format!("{line} {suffix}"));
        }
    }
}

/// Per-round `[q4e_round]` line (diag only): the verify argmax readback has synced the queue; one more blocking copy
/// of `hits` is diffed against the previous round. `commit` = `acc + 1` (the loop's `emit.len()` before any
/// stop / length truncation; `run_rounds` owns the exact value). `None` when the table is off or no baseline exists.
fn q4e_round_line(weights: &ModelWeights,round: usize, ids: &[u32], argmax: &[u32]) -> Option<String> {
    let acc = q4e_accepted(ids, argmax);
    let h = weights.with_decode_ssd_pool(|pool| Ok(pool.table_round_hits())).ok().flatten()?;
    Some(crate::model::expert_host_pool::round_hits_line(round, ids.len(), acc, acc + 1, &h))
}

/// Leading drafts equal to the argmax rows (Strata `draftdbg` rule).
fn q4e_accepted(ids: &[u32], argmax: &[u32]) -> usize {
    let mut n = 0;
    while n + 1 < ids.len() && n < argmax.len() && ids[n + 1] == argmax[n] {
        n += 1;
    }
    n
}

/// The window trace line: `ids[0]` = last emitted token, `ids[1..]` = drafts, `argmax` = the verify rows;
/// `accepted` = leading drafts equal to the argmax (Strata `draftdbg` rule).
pub(crate) fn q4e_win_line(emitted: usize, ids: &[u32], argmax: &[u32]) -> String {
    let join = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let mut n = 0;
    while n + 1 < ids.len() && n < argmax.len() && ids[n + 1] == argmax[n] {
        n += 1;
    }
    format!("[q4e_mtp] win emitted={} ids={} argmax={} accepted={}", emitted, join(ids), join(argmax), n)
}

fn print_done(info: &Q4eRunInfo, k: usize, sampled: bool) {
    print_done_rejects(info, k, 0, sampled);
}

/// `[q4e_mtp] done` line (C-LOOP): `accept_pos[i]` = rounds whose draft i+1 was accepted. A sampled run (plan
/// 34.20.3a, RT-411) prints `eos_masked=n/a` (the argmax `eos_bits` do not describe a sampled pick) and `sampled=1`;
/// `rejected_rounds` then counts rounds with `n_accepted < drafts` from the picked targets.
fn print_done_rejects(info: &Q4eRunInfo, k: usize, rejected_rounds: usize, sampled: bool) {
    let s = &info.stats;
    let pos: Vec<String> = (0..k).map(|i| s.accept_hist[i + 1..=K_MAX].iter().sum::<usize>().to_string()).collect();
    let eos_masked = if sampled { "n/a".to_string() } else { info.eos_masked.to_string() };
    crate::eprint_line(&format!(
        "[q4e_mtp] done rounds={} drafted={} accepted={} accept_pos={} rejected_rounds={} eos_masked={} finish={} sampled={}",
        s.rounds, s.drafted, s.accepted, pos.join(","), rejected_rounds, eos_masked, s.finish.as_str(), sampled as u8
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::forward::qwen4exp_verify::verify_qwen4exp_ex;
    use crate::model::forward::qwen4exp::decode_step_qwen4exp;
    use crate::model::forward::qwen4exp_prefill::{prefill_m_body, prefill_qwen4exp};
    use crate::model::forward::qwen4exp_rows::tests::{
        d2h_bits, fresh, init_tiers, load_trunk_no_tiers, ndiff, prompt, rand_f32, up,
    };
    use crate::model::forward_result::DecodeOpts;

    #[test]
    fn q4e_win_line_format() {
        assert_eq!(q4e_win_line(3, &[5, 7, 9], &[7, 8, 1]), "[q4e_mtp] win emitted=3 ids=5,7,9 argmax=7,8,1 accepted=1");
        assert_eq!(q4e_win_line(0, &[5, 7, 8], &[7, 8, 2]), "[q4e_mtp] win emitted=0 ids=5,7,8 argmax=7,8,2 accepted=2");
        assert_eq!(q4e_win_line(9, &[5, 1, 2], &[7, 8, 2]), "[q4e_mtp] win emitted=9 ids=5,1,2 argmax=7,8,2 accepted=0");
    }

    /// Trunk + head in `weights.qwen4exp.mtp`; `None` = skip (an env var is missing, printed as `SKIP`).
    fn fixture() -> Option<(GpuDevice, ModelWeights)> {
        let (gpu, mut weights) = load_trunk_no_tiers()?;
        let Ok(head_path) = std::env::var("LAIATH_Q4E_MTP_GGUF") else {
            println!("SKIP: LAIATH_Q4E_MTP_GGUF unset");
            return None;
        };
        let head = Qwen4ExpMtpHead::load(&head_path, &gpu, &weights.config).expect("head load");
        weights.qwen4exp.as_mut().expect("qwen4exp globals").mtp = Some(head);
        // Server order: head load before the tiered pool, so the budget counts the head's VRAM.
        init_tiers(&weights, &gpu);
        Some((gpu, weights))
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// AR reference: plain prefill (one call), then `n` tokens, the host argmax of `mask`-ed logits for emitted
    /// index `< min` excluding `eos`.
    fn ar_tokens(weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, eos: u32, min: usize, max_ctx: usize) -> Vec<u32> {
        ar_run(weights, gpu, ids, n, eos, min, max_ctx).0
    }

    /// [`ar_tokens`] plus the number of emitted indices `< min` whose UNMASKED argmax was `eos` (the exact
    /// `eos_masked` the MTP run must report).
    fn ar_run(
        weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, eos: u32, min: usize, max_ctx: usize,
    ) -> (Vec<u32>, u32) {
        let mut hits = 0u32;
        let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut l = prefill_qwen4exp(weights, ids, &mut session, gpu, Some(&mut gc), 0).expect("prefill").logits;
        let mut out: Vec<u32> = Vec::new();
        for i in 0..n {
            if i < min {
                if host_argmax(&l) == eos {
                    hits += 1;
                }
                apply_stop_mask(&mut l, &[eos]);
            }
            let t = host_argmax(&l);
            out.push(t);
            if i + 1 < n {
                l = decode_step_qwen4exp(weights, t, &mut session, gpu, Some(&mut gc), DecodeOpts::default())
                    .expect("decode")
                    .logits;
            }
        }
        (out, hits)
    }

    /// One greedy MTP run; also hands back the scratch and the cache so a test can read what they hold.
    #[allow(clippy::too_many_arguments)]
    fn mtp_run(
        weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, k: usize, eos: u32, min: usize, max_ctx: usize,
    ) -> (Vec<u32>, Q4eRunInfo, Qwen4ExpMtpScratch, GpuSessionCache) {
        let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut scratch = Qwen4ExpMtpScratch::new();
        let mut got: Vec<u32> = Vec::new();
        let info = generate_mtp_qwen4exp_ex(
            weights, gpu, &mut gc, &mut session, ids, ids.len(), n, k, eos, min, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |t| {
                got.push(t);
                true
            },
        )
        .expect("generate_mtp_qwen4exp");
        (got, info, scratch, gc)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_tokens(
        weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, k: usize, eos: u32, min: usize, max_ctx: usize,
    ) -> (Vec<u32>, Q4eRunInfo) {
        let (got, info, _, _) = mtp_run(weights, gpu, ids, n, k, eos, min, max_ctx);
        (got, info)
    }

    /// U2 (R1) + U3(a) (WP-S1q13): 64-token greedy MTP generation (k = 1, 2 and 4) equals AR decode on a 300-token
    /// prompt, restores ran (no replay), and the checkpoint bytes held stay within the reserve term.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn mtp_equals_ar() {
        let Some((gpu, weights)) = fixture() else { return };
        let ids = prompt(300);
        let (n, max_ctx) = (64usize, 300 + 80);
        let ar = ar_tokens(&weights, &gpu, &ids, n, 0, 0, max_ctx);
        let table = crate::model::expert_ssd_store::table_active() as u8;
        for k in [1usize, 2, 4] {
            use crate::model::forward::qwen4exp_verify::{VERIFY_ARGMAX_READBACKS, VERIFY_CALLS};
            use std::sync::atomic::Ordering::Relaxed;
            let before = crate::model::forward::qwen4exp_verify::CKPT_RESTORES.load(std::sync::atomic::Ordering::Relaxed);
            let (grows0, rb0, vc0) = (
                crate::model::forward::qwen4exp_mtp::DRAFT_HC_GROWS.load(Relaxed),
                VERIFY_ARGMAX_READBACKS.load(Relaxed),
                VERIFY_CALLS.load(Relaxed),
            );
            let (got, info, scratch, gc) = mtp_run(&weights, &gpu, &ids, n, k, 0, 0, max_ctx);
            // U3 (WP-S1q14, RT-99): one kv per k: two first-use residual-slot allocations at FEED_ROWS_MAX rows, one
            // argmax readback per verify (smoke; the whole-process d2h count per cycle is M3's, RT-109).
            let grows = crate::model::forward::qwen4exp_mtp::DRAFT_HC_GROWS.load(Relaxed) - grows0;
            let (readbacks, verifies) = (VERIFY_ARGMAX_READBACKS.load(Relaxed) - rb0, VERIFY_CALLS.load(Relaxed) - vc0);
            let wide = HC * weights.hidden_size;
            let cap_rows = scratch.kv.as_ref().expect("kv").hc_cap_rows(wide);
            assert!(grows <= 2, "k={k}: {grows} residual-slot allocations (> 2: a per-step alloc is back)");
            assert!(cap_rows.iter().all(|&r| r == FEED_ROWS_MAX || r == 0), "k={k}: slot capacity rows {cap_rows:?}");
            assert_eq!(readbacks, verifies, "k={k}: {readbacks} argmax readbacks for {verifies} verify calls");
            assert!(verifies >= 1, "control: no verify call ran");
            if k == 2 {
                let kv_b = scratch.kv.as_ref().expect("kv").work_bytes();
                let vs_b = scratch.vs.as_ref().expect("verify scratch").work_bytes();
                let attn_b = 0usize; // H6 NOT-DONE: the trunk attention scratch is not an MTP work term
                let sum = kv_b + vs_b + attn_b;
                let cap = crate::model::mem_budget::Q4E_MTP_WORK_BYTES as usize;
                println!("Q4E-WORK kv={kv_b} verify={vs_b} attn={attn_b} sum={sum} cap={cap}");
                assert!(sum <= cap, "Q4E-WORK sum {sum} > Q4E_MTP_WORK_BYTES {cap} (reserve defect, scope D6)");
            }
            println!(
                "RAN q4e_round_host k={k} grows={grows} cap_rows={},{} readbacks={readbacks} verifies={verifies}",
                cap_rows[0], cap_rows[1]
            );
            assert_eq!(got.len(), n, "k={k}: emitted token count");
            assert_eq!(got, ar, "k={k}: MTP tokens differ from AR decode");
            assert!(info.stats.accepted >= 1, "k={k}: no draft was accepted (accepted=0, rounds={})", info.stats.rounds);
            assert_ne!(ar, vec![ar[0]; n], "control: the AR run is degenerate (one repeated token)");
            let restores =
                crate::model::forward::qwen4exp_verify::CKPT_RESTORES.load(std::sync::atomic::Ordering::Relaxed) - before;
            assert!(restores >= 1, "k={k}: no row-checkpoint restore ran (rejected_rounds={})", info.rejected_rounds);
            // The scratch holds no `Qwen4ExpSnapshot` (the field is gone); its checkpoint bytes are bounded by the
            // reserve term the server counts, and cover at least `slots` f32 GDN sets.
            let gdn_set = ((gc.gdn_states.iter().map(|b| b.len()).sum::<usize>()
                + gc.gdn_conv_states.iter().map(|b| b.len()).sum::<usize>())
                * std::mem::size_of::<f32>()) as u64;
            let ple = gc.ple_conv_state.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>()) as u64;
            let slots = crate::model::mem_budget::q4e_mtp_slots(Ok(k));
            let reserve = crate::model::mem_budget::q4e_mtp_reserve(
                0, gdn_set, 0, 0, slots, ple, crate::model::bf16_act::is_enabled(),
            )
            .snapshot;
            let ck = scratch.ckpt.bytes();
            assert!(ck <= reserve, "k={k}: ckpt bytes {ck} > reserve snapshot term {reserve}");
            assert!(ck >= slots as u64 * gdn_set, "k={k}: ckpt bytes {ck} < {slots} x gdn_set {gdn_set}");
            assert!(!scratch.ckpt.home_pending(), "k={k}: a swap is still pending after generate");
            println!("RAN q4e_ckpt_bytes k={k} ckpt={ck} reserve={reserve} snap=0 table_active={table}");
        }

        // WP-S1q16 U2 (I2): a chunked cold start (chunk 512, 1300-token prompt: calls 0-512, 512-1024, 1024-1300)
        // equals AR decode that prefilled with the same cuts, and the run reports what it prefilled (RT-144).
        let ids = prompt(1300);
        let (n, max_ctx, chunk, k) = (32usize, 1300 + 80, 512usize, 2usize);
        let ar = ar_tokens_cut(&weights, &gpu, &ids, n, max_ctx, chunk);
        let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut scratch = Qwen4ExpMtpScratch::new();
        let mut got: Vec<u32> = Vec::new();
        let info = generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, chunk, n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |t| {
                got.push(t);
                true
            },
        )
        .expect("chunked generate");
        assert_eq!(got, ar, "chunk {chunk}: MTP tokens differ from AR decode with the same prefill cuts");
        assert_eq!((info.prefill_calls, info.prefill_rows), (3, 1300), "chunk {chunk}: measured prefill calls / rows");
        assert_ne!(ar, vec![ar[0]; n], "control: the chunked AR run is degenerate (one repeated token)");
        println!("RAN q4e_mtp_equals_ar k=1,2,4 chunked={chunk} prefill_calls={}", info.prefill_calls);
    }

    // ---- WP-S1q32w U4: sampled verify on the Q4eSpec path (plan 34.20.3a) ----------------------------------------

    use crate::model::config::ModelArch;
    use crate::model::eos_mask::{eos_mask_min_tokens_for_model, masked_stop_ids};
    use crate::model::mtp_qwen4moe_policy::StopMask;
    use laiath_sampling::{row_prob, sample_row, SamplingParams};
    use std::sync::{Arc, Mutex};

    const Q32A_ARCH: ModelArch = ModelArch::Qwen4Exp;
    const Q32A_NAME: &str = "";

    fn q32a_params(top_p: f32, top_k: usize) -> SamplingParams {
        SamplingParams { temperature: 0.6, top_p, top_k, presence_penalty: 1.0, frequency_penalty: 0.0 }
    }

    /// What one observed MTP run adds up to; every number comes from the test's own emitted list and the copied rows.
    #[derive(Default)]
    struct Q32aAcc {
        rounds: usize,
        /// Rows whose host argmax (eos masked on rows `< mask_rows`) differs from the device `out.argmax[i]`.
        mismatches: usize,
        /// Positive control: rows whose host argmax differs from the device argmax of the NEXT row (must be > 0, else
        /// the ARGX comparison could not tell rows apart).
        ctrl_diff: usize,
        /// Drafted rows that were sampled, the sum of the draft's target probability, the accepted count, sum p(1-p).
        rows: usize,
        sum_p: f64,
        accepted: usize,
        var: f64,
        /// Rows the picker drew, and the time it and the logits copy took.
        sampled_rows: usize,
        pick_ns: u128,
        d2h_ns: u128,
        emitted: Vec<u32>,
    }

    impl Q32aAcc {
        fn fold(&mut self, o: &Q32aAcc) {
            self.rounds += o.rounds;
            self.mismatches += o.mismatches;
            self.ctrl_diff += o.ctrl_diff;
            self.rows += o.rows;
            self.sum_p += o.sum_p;
            self.accepted += o.accepted;
            self.var += o.var;
            self.sampled_rows += o.sampled_rows;
            self.pick_ns += o.pick_ns;
            self.d2h_ns += o.d2h_ns;
        }
    }

    /// The test AR loop: prefill, then for index i the AR stop mask, `sample_row` with the history of the tokens emitted
    /// so far and one seeded RNG, then one `decode_step_qwen4exp`.
    #[allow(clippy::too_many_arguments)]
    fn q32a_ar(
        weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, params: &SamplingParams, seed: u64, eos: u32, max_ctx: usize,
    ) -> Vec<u32> {
        let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut l = prefill_qwen4exp(weights, ids, &mut session, gpu, Some(&mut gc), 0).expect("prefill").logits;
        let (mut rng, mut out) = (seed, Vec::<u32>::new());
        for i in 0..n {
            apply_stop_mask(&mut l, &masked_stop_ids(&Q32A_ARCH, Q32A_NAME, i, eos, &[]));
            let t = sample_row(params, &mut l, &out, &mut rng);
            out.push(t);
            if i + 1 < n {
                l = decode_step_qwen4exp(weights, t, &mut session, gpu, Some(&mut gc), DecodeOpts::default()).expect("decode").logits;
            }
        }
        out
    }

    /// One sampled MTP run through `generate_mtp_qwen4exp_ex` (the Q4eSpec path), observed per round. `want_acc` adds
    /// the `row_prob` sums (slow: one nucleus pass per drafted row).
    #[allow(clippy::too_many_arguments)]
    fn q32a_mtp(
        weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, k: usize, params: &SamplingParams, seed: u64, eos: u32,
        max_ctx: usize, want_acc: bool,
    ) -> (Vec<u32>, Q32aAcc, Q4eRunInfo) {
        let acc = Arc::new(Mutex::new(Q32aAcc::default()));
        let (obs_acc, p) = (acc.clone(), *params);
        *SAMPLED_OBS.lock().unwrap() = Some(Box::new(move |r: &SampledRound| {
            let mut a = obs_acc.lock().unwrap();
            let (m, vocab) = (r.ids.len(), r.rows.len() / r.ids.len());
            a.rounds += 1;
            a.pick_ns += r.pick.as_nanos();
            a.d2h_ns += r.d2h.as_nanos();
            a.sampled_rows += r.targets.iter().filter(|&&t| t != u32::MAX).count();
            if a.emitted.is_empty() {
                a.emitted.push(r.ids[0]); // the first token (emitted before the first round)
            }
            assert_eq!(a.emitted.len(), r.emitted, "observer emitted list {} != Q4eSpec.emitted {}", a.emitted.len(), r.emitted);
            assert_eq!(*a.emitted.last().unwrap(), r.ids[0], "pending token != last emitted token");
            // (c) host argmax of the copied row == the device argmax, every row.
            for i in 0..m {
                let mut row = r.rows[i * vocab..(i + 1) * vocab].to_vec();
                if i < r.mask_rows {
                    apply_stop_mask(&mut row, &[eos]);
                }
                let h = host_argmax(&row);
                a.mismatches += (h != r.dev_argmax[i]) as usize;
                a.ctrl_diff += (h != r.dev_argmax[(i + 1) % m]) as usize;
            }
            // (d) acceptance accounting from the test's own list: row i scores the token after ids[i], the mask is at
            // emitted + i, the history is emitted + drafts[..i]; rows after the first mismatch were never drawn.
            let drafts = &r.ids[1..];
            let mut acc_n = 0usize;
            while acc_n < drafts.len() && r.targets[acc_n] == drafts[acc_n] {
                acc_n += 1;
            }
            if want_acc {
                for i in 0..drafts.len() {
                    if r.targets[i] == u32::MAX {
                        break;
                    }
                    let mut row = r.rows[i * vocab..(i + 1) * vocab].to_vec();
                    apply_stop_mask(&mut row, &masked_stop_ids(&Q32A_ARCH, Q32A_NAME, r.emitted + i, eos, &[]));
                    let mut hist = a.emitted.clone();
                    hist.extend_from_slice(&drafts[..i]);
                    let pr = row_prob(&p, &row, &hist, drafts[i]);
                    a.rows += 1;
                    a.sum_p += pr;
                    a.var += pr * (1.0 - pr);
                    a.accepted += (r.targets[i] == drafts[i]) as usize;
                    if r.targets[i] != drafts[i] {
                        break;
                    }
                }
            }
            let bonus = r.targets[acc_n];
            assert_ne!(bonus, u32::MAX, "the bonus row was not drawn");
            a.emitted.extend_from_slice(&drafts[..acc_n]);
            a.emitted.push(bonus);
        }));
        let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut scratch = Qwen4ExpMtpScratch::new();
        let stop = StopMask { arch: Q32A_ARCH, model_name: Q32A_NAME.to_string(), eos, extra: vec![] };
        let picker = SampledPicker::new(*params, Vec::new(), seed, stop);
        let min = eos_mask_min_tokens_for_model(&Q32A_ARCH, Q32A_NAME);
        let mut got: Vec<u32> = Vec::new();
        let r = generate_mtp_qwen4exp_ex(
            weights, gpu, &mut gc, &mut session, ids, ids.len(), n, k, eos, min, &mut scratch,
            Q4eResume { sampler: Some(picker), ..Q4eResume::cold() }, &|_| false,
            &mut |t| {
                got.push(t);
                true
            },
        );
        *SAMPLED_OBS.lock().unwrap() = None;
        let info = r.expect("sampled generate_mtp_qwen4exp");
        let a = std::mem::take(&mut *acc.lock().unwrap());
        (got, a, info)
    }

    fn first_diff_idx(a: &[u32], b: &[u32]) -> String {
        match a.iter().zip(b).position(|(x, y)| x != y) {
            Some(i) => i.to_string(),
            None if a.len() != b.len() => a.len().min(b.len()).to_string(),
            None => "-".to_string(),
        }
    }

    /// WP-S1q32w U4 (R-B1 on GPU, plan 34.20.3a): (a) verify row vs decode logits bitwise; (b) seeded sampled MTP loop vs a
    /// test AR loop (gate when (a) is exact, REPORT otherwise); (c) host argmax of every copied row == device argmax;
    /// (d) acceptance within 4 sigma of sum p(draft); (e) host cost line.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn sampled_verify_gpu() {
        let Some((gpu, weights)) = fixture() else { return };
        let (vocab, eos) = (weights.vocab_size, 0u32);
        let ids = prompt(300);
        let (n, max_ctx) = (256usize, 300 + 300);

        // (a) Q32A-ROWBITS: the first 4 verify rows (read through the same scratch copy the sampled path uses) vs
        // `decode_step_qwen4exp` logits on the same prefix.
        let (max_abs, nd) = {
            let (mut sa, mut ga) = fresh(&weights, &gpu, max_ctx);
            ga.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
            let pl = prefill_qwen4exp(&weights, &ids, &mut sa, &gpu, Some(&mut ga), 0).expect("prefill").logits;
            let mut c = vec![host_argmax(&pl)];
            let mut dec: Vec<Vec<f32>> = Vec::new();
            for j in 0..4 {
                let l = decode_step_qwen4exp(&weights, c[j], &mut sa, &gpu, Some(&mut ga), DecodeOpts::default()).expect("decode").logits;
                c.push(host_argmax(&l));
                dec.push(l);
            }
            let (mut sb, mut gb) = fresh(&weights, &gpu, max_ctx);
            gb.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
            prefill_qwen4exp(&weights, &ids, &mut sb, &gpu, Some(&mut gb), 0).expect("prefill b");
            let mut vs = Qwen4ExpVerifyScratch::new(&gpu, &weights).expect("verify scratch");
            verify_qwen4exp_ex(&weights, &c[..4], &mut sb, &gpu, &mut gb, &mut vs, false, false, 0, 0, None, None).expect("verify");
            let mut host = vec![0.0f32; 4 * vocab];
            vs.logits_dev().copy_to_host(&mut host).expect("copy rows");
            let (mut mx, mut nd) = (0.0f32, 0usize);
            for (j, d) in dec.iter().enumerate() {
                let v = &host[j * vocab..(j + 1) * vocab];
                nd += ndiff(&bits(d), &bits(v));
                mx = d.iter().zip(v).fold(mx, |m, (x, y)| m.max((x - y).abs()));
            }
            assert_ne!(bits(&host[..vocab]), bits(&host[vocab..2 * vocab]), "control: verify rows 0 and 1 equal");
            (mx, nd)
        };
        println!("Q32A-ROWBITS max_abs={max_abs} ndiff={nd} rows=4");
        let rows_exact = max_abs == 0.0;

        let mut total = Q32aAcc::default();

        // (b) Q32A-SEED: seeded picker, k = 1..4, 4 (top_p, top_k) settings, presence_penalty 1.0.
        let mut first_ar: Option<Vec<u32>> = None;
        let mut first_run: Option<Vec<u32>> = None;
        for (ci, (top_p, top_k)) in [(0.95f32, 0usize), (1.0, 0), (0.95, 20), (1.0, 20)].into_iter().enumerate() {
            let params = q32a_params(top_p, top_k);
            let seed = 0xC0FF_EE00_D15E_A5E5u64.wrapping_add(ci as u64);
            let ar = q32a_ar(&weights, &gpu, &ids, n, &params, seed, eos, max_ctx);
            assert_ne!(ar, vec![ar[0]; n], "control: the sampled AR run is degenerate (one repeated token)");
            if first_ar.is_none() {
                // Positive control: another seed must give another token list, else equality proves nothing.
                let other = q32a_ar(&weights, &gpu, &ids, n, &params, seed ^ 1, eos, max_ctx);
                assert_ne!(other, ar, "control: two seeds gave the same sampled AR tokens");
                first_ar = Some(ar.clone());
            }
            for k in 1..=4usize {
                let (got, acc, _) = q32a_mtp(&weights, &gpu, &ids, n, k, &params, seed, eos, max_ctx, false);
                let eq = got == ar;
                println!(
                    "Q32A-SEED k={k} mtp_ar_equal={} first_diff={} top_p={top_p} top_k={top_k} rounds={}",
                    eq as u8, first_diff_idx(&got, &ar), acc.rounds
                );
                assert_eq!(got.len(), n, "k={k}: emitted token count");
                if rows_exact {
                    assert!(eq, "k={k} top_p={top_p} top_k={top_k}: seeded MTP tokens differ from the AR loop (ROWBITS max_abs=0)");
                }
                if ci == 0 && k == 2 {
                    first_run = Some(got);
                }
                total.fold(&acc);
            }
        }
        // Seeded twice: the same seed gives the same MTP tokens (RT-409 a).
        {
            let params = q32a_params(0.95, 0);
            let seed = 0xC0FF_EE00_D15E_A5E5u64;
            let (again, acc, _) = q32a_mtp(&weights, &gpu, &ids, n, 2, &params, seed, eos, max_ctx, false);
            println!("Q32A-TWICE k=2 equal={}", (Some(&again) == first_run.as_ref()) as u8);
            assert_eq!(Some(again), first_run, "the same seed gave different MTP tokens");
            total.fold(&acc);
        }

        // (d) Q32A-ACC: >= 2000 drafted rows per top_k at k = 4; accepted within 4 sigma of sum p(draft).
        for top_k in [0usize, 20] {
            let params = q32a_params(0.95, top_k);
            let mut acc = Q32aAcc::default();
            let mut s = 0u64;
            while acc.rows < 2000 {
                assert!(s < 24, "top_k={top_k}: {} drafted rows after {s} runs", acc.rows);
                let (_, a, _) = q32a_mtp(&weights, &gpu, &ids, n, 4, &params, 0xACC0_0000_0000_0001 + s, eos, max_ctx, true);
                acc.fold(&a);
                s += 1;
            }
            let sigma = acc.var.sqrt();
            let z = if sigma > 0.0 { (acc.accepted as f64 - acc.sum_p) / sigma } else { 0.0 };
            println!(
                "Q32A-ACC rows={} sum_p_draft={:.2} accepted={} top_k={top_k} sigma={sigma:.2} z={z:.2} runs={s}",
                acc.rows, acc.sum_p, acc.accepted
            );
            assert!(acc.accepted > 0 && acc.accepted < acc.rows, "control: acceptance is degenerate ({} of {})", acc.accepted, acc.rows);
            assert!(
                (acc.accepted as f64 - acc.sum_p).abs() <= 4.0 * sigma,
                "top_k={top_k}: accepted {} vs sum p {:.2} beyond 4 sigma ({sigma:.2})", acc.accepted, acc.sum_p
            );
            total.fold(&acc);
        }

        // (c) Q32A-ARGX over every observed round of (b) and (d).
        println!("Q32A-ARGX rounds={} mismatches={}", total.rounds, total.mismatches);
        assert!(total.rounds > 0, "no sampled round was observed");
        assert!(total.ctrl_diff > 0, "control: the ARGX comparison cannot tell rows apart");
        assert_eq!(total.mismatches, 0, "host argmax of a copied row != the device argmax");

        // (e) Q32A-HOST: host cost per setting (k = 2, 128 tokens).
        for (top_p, top_k) in [(1.0f32, 0usize), (0.95, 0), (0.95, 20)] {
            let params = q32a_params(top_p, top_k);
            let (_, a, _) = q32a_mtp(&weights, &gpu, &ids, 128, 2, &params, 0x4057_0000_0000_0001, eos, max_ctx, false);
            let (rounds, rows) = (a.rounds.max(1) as f64, a.sampled_rows.max(1) as f64);
            let (sample_us, d2h_us) = (a.pick_ns as f64 / 1e3 / rows, a.d2h_ns as f64 / 1e3 / rounds);
            println!(
                "Q32A-HOST top_p={top_p} top_k={top_k} sample_us_per_row={sample_us:.0} d2h_us_per_round={d2h_us:.0} rounds={} \
                 sample_plus_copy_us_per_round={:.0}",
                a.rounds, a.pick_ns as f64 / 1e3 / rounds + d2h_us
            );
        }
    }

    /// WP-S1q26b U2: the device draft chain equals the per-draft host hand-off chain bitwise (64+ rounds each at
    /// k = 2, 3, 4; k = 4 = K_MAX is the most position writes per drained interval, RT-296), and the device chain
    /// does one draft readback per round (the host arm one per draft).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn device_chain_equals_host_chain() {
        use crate::model::forward::qwen4exp_mtp::DRAFT_READBACKS;
        use std::sync::atomic::Ordering::{Relaxed, SeqCst};
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                HOST_CHAIN.store(false, SeqCst);
            }
        }
        let Some((gpu, weights)) = fixture() else { return };
        let _reset = Reset;
        let ids = prompt(300);
        for k in [2usize, 3, 4] {
            // Each round yields at least one token, so n = 64 * (k + 1) gives at least 64 rounds when drafts are accepted
            // and more when they are not; the first 64 rounds' drafts are compared.
            let (n, max_ctx) = (64 * (k + 1), 300 + 64 * (k + 1) + 16);
            let arm = |host: bool| -> (Vec<u32>, Vec<(u32, Vec<u32>)>, usize) {
                HOST_CHAIN.store(host, SeqCst);
                DRAFT_LOG.lock().unwrap().clear();
                let rb0 = DRAFT_READBACKS.load(Relaxed);
                let (got, _) = mtp_tokens(&weights, &gpu, &ids, n, k, 0, 0, max_ctx);
                let rb = DRAFT_READBACKS.load(Relaxed) - rb0;
                (got, DRAFT_LOG.lock().unwrap().clone(), rb)
            };
            let (dev_tok, dev_log, dev_rb) = arm(false);
            let (host_tok, host_log, host_rb) = arm(true);
            let rounds = dev_log.len();
            assert!(rounds >= 64, "k={k}: only {rounds} rounds with drafts (need 64)");
            assert_eq!(dev_tok, host_tok, "k={k}: emitted tokens differ between the device and the host chain");
            assert_eq!(dev_log, host_log, "k={k}: per-round drafts differ between the device and the host chain");
            // A round with drafts has k_eff >= 1 drafts: the device chain reads once per such round; the host arm reads
            // once per draft (control: the readback counter counts, host_rb == sum of the drafts per round).
            assert_eq!(dev_rb, rounds, "k={k}: {dev_rb} draft readbacks for {rounds} rounds (want 1 per round)");
            let drafted: usize = host_log.iter().map(|(_, d)| d.len()).sum();
            assert_eq!(host_rb, drafted, "k={k}: control: host arm readbacks {host_rb} != drafts {drafted}");
            assert!(drafted > rounds, "k={k}: control: the host arm chained no draft (drafts {drafted}, rounds {rounds})");
        }
        println!("RAN device_chain rounds=64 k=2,3,4 d2h_per_round=1 {}", maint_tag(&weights));
    }

    /// FIX10 U4 (RT-108 at round level): an error after the batch call of a draft round drains the queue once and
    /// the injected error is the one the run returns; a run without injection drains zero times and equals AR.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn draft_chain_error_drains() {
        use std::sync::atomic::Ordering::SeqCst;
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                INJECT_CHAIN_ERR.store(false, SeqCst);
            }
        }
        let Some((gpu, weights)) = fixture() else { return };
        let _reset = Reset;
        let ids = prompt(300);
        let (n, k, max_ctx) = (32usize, 3usize, 300 + 32 + 16);
        let ar = ar_tokens(&weights, &gpu, &ids, n, 0, 0, max_ctx);
        // Control: no injection, no drain, output equals AR.
        let d0 = DRAFT_ERR_DRAINS.load(SeqCst);
        let (got, _) = mtp_tokens(&weights, &gpu, &ids, n, k, 0, 0, max_ctx);
        let ctrl = DRAFT_ERR_DRAINS.load(SeqCst) - d0;
        assert_eq!(ctrl, 0, "control: {ctrl} drains without an injected error");
        assert_eq!(got, ar, "control: MTP tokens differ from AR decode");
        // Injected chain error: latched, drained once.
        let d1 = DRAFT_ERR_DRAINS.load(SeqCst);
        INJECT_CHAIN_ERR.store(true, SeqCst);
        let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut scratch = Qwen4ExpMtpScratch::new();
        let r = generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |_| true,
        );
        let drains = DRAFT_ERR_DRAINS.load(SeqCst) - d1;
        let err = r.err().expect("the injected chain error must be returned");
        assert!(format!("{err:#}").contains("injected chain error"), "latched error is not the injected one: {err:#}");
        assert_eq!(drains, 1, "drains after one injected chain error");
        println!("RAN draft_chain_error drains={drains} ctrl_drains={ctrl} {}", maint_tag(&weights));
    }

    /// WP-S1q78 `table_active=<0|1> maint_posts=<n>` (cumulative `post(drained = true)` count of the pool).
    fn maint_tag(weights: &ModelWeights) -> String {
        let posts = weights.with_decode_ssd_pool(|p| Ok(p.maint_post_counts().1)).unwrap_or(0);
        format!("table_active={} maint_posts={posts}", crate::model::expert_ssd_store::table_active() as u8)
    }

    /// WP-S1q78 (RT-q78-5): with the maintenance overlap on, a draft error in round 2 (a `pre` has set the pending
    /// post) runs the owed post serially (`post(drained = false)`, counted in `maint_post_err`): the injected error is
    /// the one returned, no maintenance step is lost versus serial (one `maint.step` per verify) and nothing stays
    /// pending after the run.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn draft_chain_error_post_serial() {
        use std::sync::atomic::Ordering::SeqCst;
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                INJECT_CHAIN_ERR_ROUND.store(usize::MAX, SeqCst);
            }
        }
        let Some((gpu, weights)) = fixture() else { return };
        let _reset = Reset;
        if !crate::model::expert_ssd_store::table_active() {
            println!("SKIP: dGPU tiers off (table route inactive)");
            return;
        }
        assert!(maint_overlap_on(), "LAIATH_Q4E_MAINT_OVERLAP must not be 0 for this test");
        let ids = prompt(300);
        let (n, k, max_ctx) = (32usize, 3usize, 300 + 32 + 16);
        let counts = |w: &ModelWeights| {
            w.with_decode_ssd_pool(|p| Ok((p.maint_post_counts(), p.maint_steps(), p.maint_post_pending())))
                .expect("pool")
        };
        let (c0, s0, _) = counts(&weights);
        INJECT_CHAIN_ERR_ROUND.store(2, SeqCst);
        let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut scratch = Qwen4ExpMtpScratch::new();
        let r = generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |_| true,
        );
        let err = r.err().expect("the injected chain error must be returned");
        assert!(format!("{err:#}").contains("injected chain error"), "latched error is not the injected one: {err:#}");
        let (c1, s1, pending) = counts(&weights);
        let d = (c1.0 - c0.0, c1.1 - c0.1, c1.2 - c0.2, c1.3 - c0.3);
        assert_eq!(d.3, 1, "maint_post_err delta (pres/posts/flush/err = {d:?})");
        assert_eq!(s1 - s0, d.0, "a maintenance step was lost: steps delta {} != maint_pres delta {}", s1 - s0, d.0);
        assert_eq!(d.1 + d.2 + d.3, d.0, "posts + flushes + errs != pres ({d:?})");
        assert!(!pending, "a post is still pending after the run");
        println!("RAN draft_chain_error_post_serial deltas={d:?} {}", maint_tag(&weights));
    }

    /// WP-S1q26a U3: acceptance of the m-row head FA vs the per-row oracle head (same build, k = 2, 4 prompts).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn head_accept_vs_oracle() {
        use crate::model::forward::qwen4exp_mtp::HEAD_FA_ROWWISE;
        use std::sync::atomic::Ordering::SeqCst;
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                HEAD_FA_ROWWISE.store(false, SeqCst);
            }
        }
        let Some((gpu, weights)) = fixture() else { return };
        let _reset = Reset;
        let k = 2usize;
        // ~64 rounds per prompt at ~2 tokens per round.
        let n = 130usize;
        let tally = |oracle: bool| -> (usize, usize, usize) {
            HEAD_FA_ROWWISE.store(oracle, SeqCst);
            let (mut acc, mut drafted, mut rounds) = (0usize, 0usize, 0usize);
            for plen in [200usize, 260, 300, 340] {
                let ids = prompt(plen);
                let (got, info) = mtp_tokens(&weights, &gpu, &ids, n, k, 0, 0, plen + n + 16);
                assert_eq!(got.len(), n, "oracle={oracle} prompt {plen}: emitted count");
                acc += info.stats.accepted as usize;
                drafted += info.stats.drafted as usize;
                rounds += info.stats.rounds as usize;
            }
            (acc, drafted, rounds)
        };
        let (na, nd, nr) = tally(false);
        let (oa, od, or) = tally(true);
        assert!(nd > 0 && od > 0, "control: no draft was made (new {nd}, oracle {od})");
        let (new_rate, oracle_rate) = (na as f64 / nd as f64, oa as f64 / od as f64);
        println!("HEAD-ACCEPT new={new_rate:.4} oracle={oracle_rate:.4} rounds_new={nr} rounds_oracle={or}");
        assert!(new_rate >= oracle_rate - 0.01, "acceptance {new_rate:.4} < oracle {oracle_rate:.4} - 0.01");
        println!("RAN head_accept");
    }

    /// WP-S1q18 U2 (DA-53/54): a 600-token MTP request on the table route tallies prefill heat and the seed call
    /// changes the table placement (stats line differs); with no host keys to promote it prints `SKIP: no host keys`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn seed_after_hooked_prefill() {
        let Some((gpu, weights)) = fixture() else { return };
        if !crate::model::expert_ssd_store::table_active() {
            println!("SKIP: no host keys (table route inactive)");
            return;
        }
        let stats = |w: &ModelWeights| w.with_decode_ssd_pool(|p| Ok(p.table_stats_lines())).unwrap_or_default();
        let before = stats(&weights);
        let ids = prompt(600);
        let (got, _info) = mtp_tokens(&weights, &gpu, &ids, 4, 2, 0, 0, 600 + 80);
        assert_eq!(got.len(), 4, "emitted token count");
        let heat: u64 = weights.with_prefill_expert_heat(|h| h.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).sum());
        assert!(heat > 0, "prefill heat is empty after a 600-token prefill (tally not wired)");
        let after = stats(&weights);
        if before == after {
            println!("SKIP: no host keys");
            return;
        }
        println!("RAN q4e_seed heat_sum={heat}");
    }

    /// AR reference whose prefill uses the `call_ends` cuts of `chunk` (the cuts the MTP hooked prefill runs).
    fn ar_tokens_cut(weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32], n: usize, max_ctx: usize, chunk: usize) -> Vec<u32> {
        let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let mut l: Vec<f32> = Vec::new();
        for (s, e) in call_ends(0, ids.len(), chunk) {
            l = prefill_qwen4exp(weights, &ids[s..e], &mut session, gpu, Some(&mut gc), s).expect("prefill").logits;
        }
        let mut out: Vec<u32> = Vec::new();
        for i in 0..n {
            let t = host_argmax(&l);
            out.push(t);
            if i + 1 < n {
                l = decode_step_qwen4exp(weights, t, &mut session, gpu, Some(&mut gc), DecodeOpts::default())
                    .expect("decode")
                    .logits;
            }
        }
        out
    }

    /// WP-S1q16 U4 (RT-142): the cut / rung rule on `call_ends` itself, the fn `hooked_prefill` iterates (no device).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rung_positions() {
        // rung = a C multiple or r(P) (the `hooked_prefill` rung test).
        let rungs = |v: &[(usize, usize)], p: usize| -> Vec<usize> {
            v.iter().map(|x| x.1).filter(|e| e % 4096 == 0 || *e == q4e_prompt_end_rung(p)).collect()
        };
        let cases: [(usize, Vec<(usize, usize)>, Vec<usize>); 7] = [
            (4095, vec![(0, 4032), (4032, 4095)], vec![4032]),
            (4096, vec![(0, 4032), (4032, 4096)], vec![4032, 4096]),
            (4097, vec![(0, 4032), (4032, 4097)], vec![4032]),
            (8192, vec![(0, 4096), (4096, 8128), (8128, 8192)], vec![4096, 8128, 8192]),
            (8193, vec![(0, 4096), (4096, 8128), (8128, 8193)], vec![4096, 8128]),
            (
                16384,
                vec![(0, 4096), (4096, 8192), (8192, 12288), (12288, 16320), (16320, 16384)],
                vec![4096, 8192, 12288, 16320, 16384],
            ),
            (5200, vec![(0, 4096), (4096, 5184), (5184, 5200)], vec![4096, 5184]),
        ];
        for (p, want, want_rungs) in &cases {
            let got = call_ends(0, *p, 4096);
            assert_eq!(&got, want, "call_ends(0, {p}, 4096)");
            assert_eq!(&rungs(&got, *p), want_rungs, "rungs for P={p}");
            // the cuts are exactly the splits plus the prompt end
            let mut cuts = crate::model::mtp_qwen4moe_policy::q4e_prefill_splits(*p, 4096);
            cuts.push(*p);
            assert_eq!(got.iter().map(|x| x.1).collect::<Vec<_>>(), cuts, "cuts == splits for P={p}");
        }
        let warm = call_ends(4096, 10192, 4096);
        assert_eq!(warm, vec![(4096, 8192), (8192, 10176), (10176, 10192)], "call_ends(4096, 10192, 4096)");
        assert_eq!(rungs(&warm, 10192), vec![8192, 10176], "warm start rungs");
        let warm2 = call_ends(5184, 5900, 4096);
        assert_eq!(warm2, vec![(5184, 5888), (5888, 5900)], "call_ends(5184, 5900, 4096)");
        // chunk 0 / 1 behave as 2 (the hook cannot take a one-row call); no call is a single row past the start.
        for chunk in [0usize, 1, 2, 3] {
            let v = call_ends(5, 40, chunk);
            assert!(v.iter().all(|(s, e)| e - s >= 2), "chunk {chunk}: a one-row call in {v:?}");
            assert_eq!(v.first().map(|p| p.0), Some(5));
            assert_eq!(v.last().map(|p| p.1), Some(40));
        }
        println!("RAN q4e_rung_positions cases={}", cases.len() + 2);
    }

    /// WP-S1q14 U8 (RT-100): the draft side is deterministic in steady state (MTP == AR cannot see a draft-side
    /// race). (a) ONE kv / scratch, the U3 prompt, k = 2 and k = 4: three back-to-back generates on the same kv
    /// (staging, slots, `head_tab` reused) log the same per-round drafts and the same `accepted` / `rounds`;
    /// (b) on the kv left by (a): `mtp_forward_qwen4exp` Draft twice (n = 3 at pos 0, then n = 1 chained from call
    /// 1's `hc_slot`), then the same two calls on a fresh kv: call 2 drafts and its `hc_rows_ptr` rows equal
    /// bitwise; a perturbed-input fresh run is the positive control.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn draft_steady_state_deterministic() {
        let Some((gpu, weights)) = fixture() else { return };
        let ids = prompt(300);
        let (n, max_ctx) = (64usize, 300 + 80);
        let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
        let wide = HC * hidden;
        let mut scratch = Qwen4ExpMtpScratch::new();
        for k in [2usize, 4] {
            let mut logs: Vec<Vec<(u32, Vec<u32>)>> = Vec::new();
            let mut runs: Vec<(usize, usize, Vec<u32>)> = Vec::new();
            for _ in 0..3 {
                DRAFT_LOG.lock().unwrap().clear();
                let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
                gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
                let mut got: Vec<u32> = Vec::new();
                let info = generate_mtp_qwen4exp_ex(
                    &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
                    &mut |t| {
                        got.push(t);
                        true
                    },
                )
                .expect("generate_mtp_qwen4exp");
                logs.push(DRAFT_LOG.lock().unwrap().clone());
                runs.push((info.stats.accepted, info.stats.rounds, got));
            }
            assert!(!logs[0].is_empty(), "k={k}: control: the draft log is empty (no round carried drafts)");
            assert_eq!(logs[0], logs[1], "k={k}: run 2 drafts differ from run 1 (steady-state draft race)");
            assert_eq!(logs[1], logs[2], "k={k}: run 3 drafts differ from run 2 (steady-state draft race)");
            assert_eq!(runs[0], runs[1], "k={k}: run 2 accepted / rounds / tokens differ from run 1");
            assert_eq!(runs[1], runs[2], "k={k}: run 3 accepted / rounds / tokens differ from run 2");
            println!("RAN q4e_draft_steady runs=3 k={k} drafts_equal=1");
        }

        // (b) the kv left by (a) vs a fresh kv: two chained Draft calls.
        let head = weights.qwen4exp.as_ref().and_then(|g| g.mtp.as_ref()).expect("head");
        let (_session, mut gc) = fresh(&weights, &gpu, max_ctx);
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let toks = prompt(3);
        let need = MtpNeedE::Draft { eos_mask: false, eos: 0 };
        let h1 = up(&gpu, &rand_f32(3 * wide, 1.0, 0x8801));
        let h1_perturbed = up(&gpu, &rand_f32(3 * wide, 1.0, 0x8802));
        let two_calls = |kv: &mut Qwen4ExpMtpKv, gc: &mut GpuSessionCache, h: &DeviceBuffer<f32>| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let o1 = mtp_forward_qwen4exp(&weights, head, kv, gc, &toks, h.as_ptr(), 0, need, &gpu).expect("draft call 1");
            let slot = o1.hc_slot.expect("call 1 hc_slot");
            let tok2 = *o1.draft.last().expect("call 1 draft");
            let h_row = kv.hc_rows_ptr(slot); // the one residual row of call 1 (its last input row)
            let o2 = mtp_forward_qwen4exp(&weights, head, kv, gc, &[tok2], h_row, 3, need, &gpu).expect("draft call 2");
            let rows2 = d2h_bits(kv.hc_rows_ptr(o2.hc_slot.expect("call 2 hc_slot")), wide);
            (o1.draft, o2.draft, rows2)
        };
        let steady = {
            let kv = scratch.kv.as_mut().expect("kv left by (a)");
            two_calls(kv, &mut gc, &h1)
        };
        let mut kv_f = Qwen4ExpMtpKv::alloc(&gpu, &weights, max_ctx, gc.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, gc.page_size)).expect("fresh kv");
        let fresh_run = two_calls(&mut kv_f, &mut gc, &h1);
        assert_eq!(steady.0, fresh_run.0, "call 1 drafts differ (steady vs fresh kv)");
        assert_eq!(steady.1, fresh_run.1, "call 2 drafts differ (steady vs fresh kv)");
        let nd = ndiff(&steady.2, &fresh_run.2);
        assert_eq!(nd, 0, "call 2 hc rows differ between the steady and the fresh kv ({nd} words)");
        let mut kv_p = Qwen4ExpMtpKv::alloc(&gpu, &weights, max_ctx, gc.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, gc.page_size)).expect("perturbed kv");
        let perturbed = two_calls(&mut kv_p, &mut gc, &h1_perturbed);
        assert!(
            ndiff(&steady.2, &perturbed.2) > 0 || steady.1 != perturbed.1,
            "control: perturbed feed rows left call 2 unchanged"
        );
        assert!(steady.2.iter().any(|&b| f32::from_bits(b) != 0.0), "control: call 2 hc rows are all zero (vocab {vocab})");
        println!("RAN q4e_draft_chain_fresh equal=1");
    }

    /// U3(b) (WP-S1q13, RT-88): every exit gives the swapped GDN handles back: Cancel after a restore, an Err after
    /// a restore, a normal finish, and a stale non-empty `home` at the start (reset, no outage).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn home_back_every_exit() {
        use crate::model::forward::qwen4exp_verify::CKPT_RESTORES;
        use std::sync::atomic::Ordering::Relaxed;
        let Some((gpu, weights)) = fixture() else { return };
        let ids = prompt(300);
        let (n, max_ctx, k) = (64usize, 300 + 80, 2usize);
        let ar = ar_tokens(&weights, &gpu, &ids, n, 0, 0, max_ctx);
        let mut scratch = Qwen4ExpMtpScratch::new();
        let ptrs = |gc: &GpuSessionCache| gc.gdn_states.iter().map(|b| b.as_ptr() as usize).collect::<Vec<_>>();
        let new_gc = || {
            let (session, mut gc) = fresh(&weights, &gpu, max_ctx);
            gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
            (session, gc)
        };

        // Call 1: Cancel at the first emit after a restore.
        let (mut session, mut gc) = new_gc();
        let before_ptrs = ptrs(&gc);
        let base = CKPT_RESTORES.load(Relaxed);
        let info = generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |_| CKPT_RESTORES.load(Relaxed) == base,
        )
        .expect("cancel exit returns Ok");
        assert!(CKPT_RESTORES.load(Relaxed) > base, "call 1: no restore happened, so the Cancel exit was not exercised");
        assert_eq!(info.stats.finish, Finish::Cancel, "call 1: finish");
        assert!(!scratch.ckpt.home_pending(), "call 1: home not empty after Cancel");
        assert_eq!(ptrs(&gc), before_ptrs, "call 1: gc.gdn_states handles are not the recorded arena aliases");
        drop(gc);

        // Call 2: an Err in the verify right after a restore.
        let (mut session, mut gc) = new_gc();
        let before_ptrs = ptrs(&gc);
        INJECT_VERIFY_ERR.store(true, Relaxed);
        let r = generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false, &mut |_| true,
        );
        let injected_left = INJECT_VERIFY_ERR.swap(false, Relaxed);
        assert!(!injected_left, "call 2: the injected error never fired (no verify after a restore)");
        assert!(r.is_err(), "call 2: the injected verify error was not returned");
        assert!(!scratch.ckpt.home_pending(), "call 2: home not empty after the Err exit");
        assert_eq!(ptrs(&gc), before_ptrs, "call 2: gc.gdn_states handles are not the recorded arena aliases");
        drop(gc);

        // Call 3: a normal generate on a new gc equals AR.
        let (mut session, mut gc) = new_gc();
        let mut got: Vec<u32> = Vec::new();
        generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |t| {
                got.push(t);
                true
            },
        )
        .expect("normal exit");
        assert_eq!(got, ar, "call 3: tokens differ from AR");
        assert!(!scratch.ckpt.home_pending(), "call 3: home not empty after a normal exit");
        drop(gc);

        // Call 4: a stale non-empty `home` -> reset, the request continues on MTP.
        scratch.ckpt.test_set_home(vec![1usize]);
        let (mut session, mut gc) = new_gc();
        let mut got: Vec<u32> = Vec::new();
        generate_mtp_qwen4exp_ex(
            &weights, &gpu, &mut gc, &mut session, &ids, ids.len(), n, k, 0, 0, &mut scratch, Q4eResume::cold(), &|_| false,
            &mut |t| {
                got.push(t);
                true
            },
        )
        .expect("reset path continues");
        assert_eq!(got, ar, "call 4: tokens differ from AR after the reset");
        assert!(!scratch.ckpt.home_pending(), "call 4: home not empty");
        println!("RAN q4e_home_back exits=cancel,err,ok,reset");
    }

    /// WP-S1q16 U1 (I1): a warm start from a rung equals the cold run, bitwise on what the run exposes. The cold run
    /// (chunk 512, 1300 tokens, rungs 512 / 1024, carry puts on) takes a state snapshot at e = 1024 in its
    /// `on_chunk_end` (the callback has no `Session`, so `Qwen4ExpSnapshot::take` gets a throwaway one and the
    /// session fields are restored by hand); the SAME session + cache is then rewound to 1024 and run warm from the
    /// carry row the LRU holds (head exact), then again without a carry row (head absent). Compared: tokens, drafted /
    /// accepted counts (exact head only) and the last prefill logits of `hooked_prefill` (cold from 0 vs warm from
    /// 1024), with a control that the logits differ when the trunk state is NOT restored. `from_radix_hit` is V17's.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn warm_start_equals_cold() {
        use crate::model::forward::qwen4exp_verify::Qwen4ExpSnapshot;
        let Some((gpu, weights)) = fixture() else { return };
        let w = &weights;
        let ids = prompt(1300);
        let (n, max_ctx, chunk, k) = (48usize, 1300 + 80, 512usize, 2usize);
        let wide = HC * w.hidden_size;
        // WP-S1q34c U2 (I1 at a page rung): the cold cuts of 1300 at chunk 512 are 512, 1024 and the page rung
        // r(1300) = 1280 (not a chunk multiple), so a snapshot is taken at 1024 (existing arm) and at 1280.
        let rungs = [1024usize, q4e_prompt_end_rung(1300)];
        assert_eq!(rungs[1], 1280, "r(1300)");
        assert_eq!(
            call_ends(0, 1300, chunk),
            vec![(0, 512), (512, 1024), (1024, 1280), (1280, 1300)],
            "cold call cuts of 1300 at chunk 512"
        );
        let (mut session, mut gc) = fresh(w, &gpu, max_ctx);
        let mut snaps = [Qwen4ExpSnapshot::new(), Qwen4ExpSnapshot::new()];
        for s in snaps.iter_mut() {
            s.ensure(&gpu, &gc).expect("snapshot ensure");
        }
        let dummy = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
        let mut held_hists: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        let mut taken = [0usize; 2];
        let mut scratch = Qwen4ExpMtpScratch::new();
        scratch.carry.set_cap(8);
        let mut cold: Vec<u32> = Vec::new();
        let info_c = {
            let mut cb = |g: &mut GpuSessionCache, e: usize, _before: usize| {
                if let Some(i) = rungs.iter().position(|&r| r == e) {
                    snaps[i].take(g, &dummy).expect("snapshot take");
                    held_hists[i] = g.ple_history.clone();
                    taken[i] += 1;
                }
            };
            generate_mtp_qwen4exp_ex(
                w, &gpu, &mut gc, &mut session, &ids, chunk, n, k, 0, 0, &mut scratch,
                // `carry_cap` re-arms the LRU: the first call allocates the head pool, which clears the carry (RT-123).
                Q4eResume {
                    carry_puts: true, carry_key: &ids, chunk_rung: chunk, carry_cap: 8, on_chunk_end: Some(&mut cb),
                    ..Q4eResume::cold()
                },
                &|_| false,
                &mut |t| {
                    cold.push(t);
                    true
                },
            )
            .expect("cold generate")
        };
        assert_eq!(taken, [1, 1], "the rung callback must fire once at e=1024 and once at e=1280");
        assert_eq!((info_c.prefill_calls, info_c.prefill_rows), (4, 1300), "cold prefill calls / rows");
        assert_eq!(scratch.carry.len(), 3, "carry rows at the rungs 512, 1024 and 1280 only (1300 is no rung)");
        let rows: Vec<Vec<f32>> = rungs
            .iter()
            .map(|&r| scratch.carry.get(prefix_hash(&ids[..r]), r).expect("carry row at the rung"))
            .collect();
        for row in &rows {
            assert!(row.iter().any(|&v| v != 0.0), "control: the carry row is all zero");
        }

        // Last prefill logits, cold from 0 on a second cache (shared by the rung arms below).
        let head = w.qwen4exp.as_ref().and_then(|g| g.mtp.as_ref()).expect("head");
        let (mut s2, mut gc2) = fresh(w, &gpu, max_ctx);
        let mut kv2 = Qwen4ExpMtpKv::alloc(&gpu, w, max_ctx, gc2.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, gc2.page_size))
            .expect("kv2");
        let h2 = gpu.alloc::<f32>(wide).expect("h2");
        let lc = hooked_prefill(w, head, &gpu, &mut gc2, &mut s2, &mut kv2, &ids, 0, chunk, &h2, &mut HookState::none())
            .expect("cold hooked prefill");

        // Highest rung first: FA / head K/V are positional (no snapshot), and each arm's not-restored control rewrites
        // the rows from its rung on with wrong values; a later arm at a lower rung rewrites them from a restored state,
        // while an arm at a higher rung would read the control's rows below it.
        for (ri, &rung_at) in rungs.iter().enumerate().rev() {
            let (snap, held_hist, row) = (&snaps[ri], &held_hists[ri], &rows[ri]);
            let rewind = |snap: &Qwen4ExpSnapshot, gc: &mut GpuSessionCache, session: &mut Session, hist: &[u32]| {
                snap.restore(gc, session).expect("restore");
                session.pos = rung_at;
                session.ple_history = hist.to_vec();
            };

            // Warm, head exact.
            rewind(snap, &mut gc, &mut session, held_hist);
            let mut warm: Vec<u32> = Vec::new();
            let info_w = generate_mtp_qwen4exp_ex(
                w, &gpu, &mut gc, &mut session, &ids, chunk, n, k, 0, 0, &mut scratch,
                Q4eResume { start: rung_at, carry: Some(row.clone()), ..Q4eResume::cold() },
                &|_| false,
                &mut |t| {
                    warm.push(t);
                    true
                },
            )
            .expect("warm generate");
            assert_eq!(warm, cold, "warm (carry row) tokens differ from cold");
            assert_eq!(
                (info_w.stats.drafted, info_w.stats.accepted, info_w.stats.rounds),
                (info_c.stats.drafted, info_c.stats.accepted, info_c.stats.rounds),
                "warm (carry row) drafted / accepted / rounds differ from cold"
            );
            assert_eq!(
                (info_w.prefill_calls, info_w.prefill_rows),
                (call_ends(rung_at, 1300, chunk).len(), 1300 - rung_at),
                "warm prefill calls / rows at {rung_at}"
            );

            // Warm, head absent: the trunk still verifies every token, so the tokens equal.
            rewind(snap, &mut gc, &mut session, held_hist);
            let mut absent: Vec<u32> = Vec::new();
            generate_mtp_qwen4exp_ex(
                w, &gpu, &mut gc, &mut session, &ids, chunk, n, k, 0, 0, &mut scratch,
                Q4eResume { start: rung_at, carry: None, ..Q4eResume::cold() },
                &|_| false,
                &mut |t| {
                    absent.push(t);
                    true
                },
            )
            .expect("warm generate, head absent");
            assert_eq!(absent, cold, "warm (head absent) tokens differ from cold");

            // Last prefill logits: cold (above) vs warm from the rung on the rewound cache.
            let warm_logits = |gc: &mut GpuSessionCache, session: &mut Session, kv: &mut Qwen4ExpMtpKv| -> Vec<f32> {
                let h = gpu.alloc::<f32>(wide).expect("h");
                let mut hs = HookState { carry_row: Some(row.clone()), ..HookState::none() };
                hooked_prefill(w, head, &gpu, gc, session, kv, &ids, rung_at, chunk, &h, &mut hs).expect("warm hooked prefill")
            };
            rewind(snap, &mut gc, &mut session, held_hist);
            let lw = warm_logits(&mut gc, &mut session, scratch.kv.as_mut().expect("kv"));
            let nd = ndiff(&bits(&lc), &bits(&lw));
            assert_eq!(nd, 0, "first-token logits differ between cold and warm ({nd} words)");
            // Control: without restoring the trunk state the same warm call gives other logits.
            session.pos = rung_at;
            session.ple_history = held_hist.clone();
            let ln = warm_logits(&mut gc, &mut session, scratch.kv.as_mut().expect("kv"));
            assert!(ndiff(&bits(&lc), &bits(&ln)) > 0, "control: an un-restored trunk state must change the logits");
            println!("RAN q4e_warm_start_equals_cold tokens={n} start={rung_at} logits_ndiff=0 head_absent_equal=1");
            println!("Q32B-WARM rung={rung_at} tokens_equal=1 logits_equal=1");
        }
    }

    /// The O-1 gate. For each
    /// prompt pair P_n -> P_n+1, arm H (extension hit: the P_n cuts up to r(P_n), then the P_n+1 cuts above r(P_n)),
    /// arm C (cold cuts of P_n+1) and the baseline arm B (cold at C = 2048 and C = 1024, the per-pair max) each run
    /// 128 one-row trunk decode steps fed arm C's greedy tokens. PASS iff `mism_H <= mism_B + 2` and
    /// `max_relrms_H <= max(2 * max_relrms_B, 1e-3)`. The call starts `hooked_prefill` really ran are read from the
    /// K/V pass capture and must equal the plan lists, with `cuts_H != cuts_C`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn extension_hit_teacher_forced() {
        use crate::model::forward::qwen4exp_mtp::KV_PASS_CAPTURE;
        use crate::model::mtp_qwen4moe_policy::q4e_prefill_splits;
        let Some((gpu, weights)) = fixture() else { return };
        let w = &weights;
        let head = w.qwen4exp.as_ref().and_then(|g| g.mtp.as_ref()).expect("head");
        let wide = HC * w.hidden_size;
        const STEPS: usize = 128;
        const C: usize = 4096;
        let mut gate_pass = true;
        for (p0, p1) in [(5200usize, 5900usize), (2994, 3148)] {
            let ids = prompt(p1);
            let r = q4e_prompt_end_rung(p0);
            let max_ctx = p1 + STEPS + 8;
            // The plan lists (no hand-written numbers): starts = 0 plus every interior cut.
            let mut cuts_h: Vec<usize> = q4e_prefill_splits(p0, C).into_iter().filter(|&c| c <= r).collect();
            cuts_h.extend(q4e_prefill_splits(p1, C).into_iter().filter(|&c| c > r));
            let plan_h: Vec<usize> = std::iter::once(0).chain(cuts_h).collect();
            let plan_of = |chunk: usize| -> Vec<usize> { std::iter::once(0).chain(q4e_prefill_splits(p1, chunk)).collect() };
            let new_cache = || {
                let (s, mut g) = fresh(w, &gpu, max_ctx);
                g.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
                (s, g)
            };
            // `hooked_prefill` from `start` with the call-start capture armed: (logits, call starts it ran).
            let run_hooked = |s: &mut Session, g: &mut GpuSessionCache, start: usize, chunk: usize| -> (Vec<f32>, Vec<usize>) {
                let mut kv = Qwen4ExpMtpKv::alloc(&gpu, w, max_ctx, g.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, g.page_size))
                    .expect("kv");
                let h = gpu.alloc::<f32>(wide).expect("h");
                let mut hs = HookState::none();
                *KV_PASS_CAPTURE.lock().unwrap() = Some(Vec::new());
                let l = hooked_prefill(w, head, &gpu, g, s, &mut kv, &ids, start, chunk, &h, &mut hs).expect("hooked prefill");
                let calls = KV_PASS_CAPTURE.lock().unwrap().take().expect("capture armed");
                let starts: Vec<usize> = calls.iter().map(|c| c.call_start).collect();
                assert_eq!(starts.len(), hs.calls, "captured calls vs hook calls");
                (l, starts)
            };
            // 128 one-row decode steps; `forced = None` feeds the arm's own greedy token (arm C).
            let steps = |s: &mut Session, g: &mut GpuSessionCache, mut l: Vec<f32>, forced: Option<&[u32]>| -> (Vec<u32>, Vec<Vec<f32>>) {
                let (mut toks, mut outs) = (Vec::new(), Vec::new());
                for i in 0..STEPS {
                    let t = match forced {
                        Some(f) => f[i],
                        None => host_argmax(&l),
                    };
                    toks.push(t);
                    l = decode_step_qwen4exp(w, t, &mut *s, &gpu, Some(&mut *g), DecodeOpts::default()).expect("decode").logits;
                    outs.push(l.clone());
                }
                (toks, outs)
            };
            // (argmax mismatches, max relrms) of an arm against arm C over the 128 positions.
            let stats = |x: &[Vec<f32>], c: &[Vec<f32>]| -> (usize, f64) {
                let (mut mism, mut mx) = (0usize, 0f64);
                for (lx, lc) in x.iter().zip(c) {
                    if host_argmax(lx) != host_argmax(lc) {
                        mism += 1;
                    }
                    let (mut num, mut den) = (0f64, 0f64);
                    for (a, b) in lx.iter().zip(lc) {
                        let d = (*a - *b) as f64;
                        num += d * d;
                        den += (*b as f64) * (*b as f64);
                    }
                    let v = (num / den).sqrt();
                    if !(v <= mx) {
                        mx = v; // NaN propagates (f64::max would drop it)
                    }
                }
                (mism, mx)
            };

            // Arm C.
            let (toks_c, outs_c, starts_c) = {
                let (mut s, mut g) = new_cache();
                let (l, starts) = run_hooked(&mut s, &mut g, 0, C);
                let (t, o) = steps(&mut s, &mut g, l, None);
                (t, o, starts)
            };
            // Arm H: the P_n cuts up to r(P_n) (the state a hit at r(P_n) restores), then `hooked_prefill` from r.
            let (starts_h, outs_h) = {
                let (mut s, mut g) = new_cache();
                let mut starts: Vec<usize> = Vec::new();
                for (cs, ce) in call_ends(0, p0, C) {
                    if ce > r {
                        break;
                    }
                    starts.push(cs);
                    prefill_qwen4exp(w, &ids[cs..ce], &mut s, &gpu, Some(&mut g), cs).expect("hit prefix prefill");
                }
                assert_eq!(s.pos, r, "the hit prefix ends at r(P_n)");
                let (l, tail) = run_hooked(&mut s, &mut g, r, C);
                starts.extend(tail);
                let (_, o) = steps(&mut s, &mut g, l, Some(&toks_c));
                (starts, o)
            };
            println!("Q32B-TF-CUTS arm=H starts={starts_h:?}");
            println!("Q32B-TF-CUTS arm=C starts={starts_c:?}");
            assert_eq!(starts_c, plan_of(C), "arm C call starts vs q4e_prefill_splits");
            assert_eq!(starts_h, plan_h, "arm H call starts vs the plan list");
            assert_ne!(starts_h, starts_c, "RT-420: the hit cuts must differ from the cold cuts");
            let (mism_h, rel_h) = stats(&outs_h, &outs_c);
            drop(outs_h);
            // Arm B: the per-pair max over cold C = 2048 and C = 1024.
            let (mut mism_b, mut rel_b) = (0usize, 0f64);
            for chunk in [2048usize, 1024] {
                let (mut s, mut g) = new_cache();
                let (l, starts_b) = run_hooked(&mut s, &mut g, 0, chunk);
                assert_eq!(starts_b, plan_of(chunk), "arm B (C {chunk}) call starts vs q4e_prefill_splits");
                let (_, o) = steps(&mut s, &mut g, l, Some(&toks_c));
                let (m, x) = stats(&o, &outs_c);
                mism_b = mism_b.max(m);
                if !(x <= rel_b) {
                    rel_b = x; // NaN propagates
                }
            }
            let pass = mism_h <= mism_b + 2 && rel_h <= (2.0 * rel_b).max(1e-3);
            println!(
                "Q32B-TF pair={p0}->{p1} rung={r} mism_H={mism_h} mism_B={mism_b} relrms_H={rel_h:.3e} relrms_B={rel_b:.3e} pass={}",
                pass as u8
            );
            gate_pass &= pass;
        }
        println!("Q32B-TF-GATE pass={}", gate_pass as u8);
        assert!(gate_pass, "the O-1 gate failed (see the Q32B-TF lines)");
        println!("RAN q4e_extension_hit_teacher_forced pairs=2 steps={STEPS}");
    }

    // ---- WP-S1q35g (V27): q4e SMOE teacher-forced quality gate (plan.md 35.5, 35.11.9, 38.5 row 5) ----

    /// Fraction of positions whose argmax is equal; `e` and `s` are `positions * vocab` flat.
    fn top1_agree(e: &[f32], s: &[f32], vocab: usize) -> f64 {
        let n = e.len() / vocab;
        let hit = (0..n)
            .filter(|&i| host_argmax(&e[i * vocab..(i + 1) * vocab]) == host_argmax(&s[i * vocab..(i + 1) * vocab]))
            .count();
        hit as f64 / n as f64
    }

    fn log_softmax_f64(row: &[f32]) -> Vec<f64> {
        let mx = row.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x as f64));
        let lse = row.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln() + mx;
        row.iter().map(|&x| x as f64 - lse).collect()
    }

    /// `(mean, max)` over positions of KL(E || S) = sum p_E (log p_E - log p_S), full-vocab softmax of each arm.
    fn kl_mean_full_vocab(e: &[f32], s: &[f32], vocab: usize) -> (f64, f64) {
        let n = e.len() / vocab;
        let (mut sum, mut mx) = (0f64, 0f64);
        for i in 0..n {
            let le = log_softmax_f64(&e[i * vocab..(i + 1) * vocab]);
            let ls = log_softmax_f64(&s[i * vocab..(i + 1) * vocab]);
            let kl: f64 = le.iter().zip(&ls).map(|(a, b)| a.exp() * (a - b)).sum();
            sum += kl;
            mx = mx.max(kl);
        }
        (sum / n as f64, mx)
    }

    fn q35a_pass(agree: f64, kl: f64, subs: u64, hd_pos: f64, floor: f64) -> bool {
        agree >= 0.95 && kl <= 0.019 && subs > 0 && hd_pos >= floor
    }

    /// Which of the two quality bounds a control arm breaks: `agree`, `kl`, `agree+kl` or `none`.
    fn q35a_ctl(agree: f64, kl: f64) -> &'static str {
        match (agree < 0.95, kl > 0.019) {
            (true, true) => "agree+kl",
            (true, false) => "agree",
            (false, true) => "kl",
            (false, false) => "none",
        }
    }

    /// Dose response of the alpha-0.99 arm over the production alpha arm on the same prompt.
    fn q35a_dose(subs: u64, rate_x: f64, rate_s1: f64, kl_x: f64, kl_s1: f64) -> bool {
        subs > 0 && rate_x > rate_s1 && kl_x > kl_s1
    }

    /// U1 (RT-465): the gate maths on the host. KL(E||S) != KL(S||E) in the hand-computed case.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q35a_gate_maths() {
        // Position 0: p_E = [4,2,1,1]/8, p_S = [2,1,1,4]/8. KL(E||S) = 0.5 ln 2, KL(S||E) = 0.625 ln 2. Position 1: E == S.
        let l = |v: [f32; 4]| v.map(|x| x.ln());
        let e: Vec<f32> = [l([4.0, 2.0, 1.0, 1.0]), l([4.0, 2.0, 1.0, 1.0])].concat();
        let s: Vec<f32> = [l([2.0, 1.0, 1.0, 4.0]), l([4.0, 2.0, 1.0, 1.0])].concat();
        let ln2 = std::f64::consts::LN_2;
        let (mean, mx) = kl_mean_full_vocab(&e, &s, 4);
        assert!((mx - 0.5 * ln2).abs() < 1e-6, "max KL(E||S) {mx} vs {}", 0.5 * ln2);
        assert!((mean - 0.25 * ln2).abs() < 1e-6, "mean KL(E||S) {mean} vs {}", 0.25 * ln2);
        let (rev_mean, _) = kl_mean_full_vocab(&s, &e, 4);
        assert!((rev_mean - 0.3125 * ln2).abs() < 1e-6, "mean KL(S||E) {rev_mean}");
        assert!((rev_mean - mean).abs() > 0.01, "the case must be asymmetric");
        assert_eq!(top1_agree(&e, &s, 4), 0.5);
        assert_eq!(top1_agree(&e, &e, 4), 1.0);
        // q35a_pass boundaries: agree 0.95, kl 0.019, subs > 0, hd_pos >= floor.
        assert!(q35a_pass(0.95, 0.019, 1, 6.6, 6.6));
        assert!(!q35a_pass(0.9499, 0.019, 1, 6.6, 6.6));
        assert!(!q35a_pass(0.95, 0.0191, 1, 6.6, 6.6));
        assert!(!q35a_pass(0.95, 0.019, 0, 6.6, 6.6));
        assert!(!q35a_pass(0.95, 0.019, 1, 6.59, 6.6));
        // q35a_ctl returns each label.
        assert_eq!(q35a_ctl(0.9, 0.001), "agree");
        assert_eq!(q35a_ctl(0.99, 0.5), "kl");
        assert_eq!(q35a_ctl(0.9, 0.5), "agree+kl");
        assert_eq!(q35a_ctl(0.99, 0.001), "none");
        // q35a_dose: the alpha-0.99 arm substitutes more and diverges more than the production alpha arm.
        assert!(q35a_dose(1, 2.0, 1.0, 0.02, 0.01));
        assert!(!q35a_dose(0, 2.0, 1.0, 0.02, 0.01));
        assert!(!q35a_dose(1, 1.0, 1.0, 0.02, 0.01));
        assert!(!q35a_dose(1, 2.0, 1.0, 0.01, 0.01));
        assert!(!q35a_dose(1, 2.0, 1.0, 0.005, 0.01));
        // Shift control on the fixture: s row 0 against e row 1 (one pair) disagrees and fails the bound.
        let (e_sh, s_sh) = (&e[4..8], &s[..4]);
        assert_eq!(top1_agree(e_sh, s_sh, 4), 0.0);
        assert_ne!(q35a_ctl(top1_agree(e_sh, s_sh, 4), kl_mean_full_vocab(e_sh, s_sh, 4).0), "none");
    }

    /// `m` teacher tokens per `verify_qwen4exp_ex(.., want_logits = true, ..)` call; returns the `teacher.len()`
    /// logits rows (the session position advances by `m` per call).
    fn verify_m_teacher(
        weights: &ModelWeights, gpu: &GpuDevice, session: &mut Session, gc: &mut GpuSessionCache,
        vs: &mut Qwen4ExpVerifyScratch, teacher: &[u32], m: usize,
    ) -> Vec<Vec<f32>> {
        assert!(m >= 1 && teacher.len() % m == 0, "teacher.len() {} % m {m} != 0", teacher.len());
        let vocab = weights.vocab_size;
        let mut host = vec![0.0f32; m * vocab];
        let mut out = Vec::with_capacity(teacher.len());
        for chunk in teacher.chunks(m) {
            verify_qwen4exp_ex(weights, chunk, session, gpu, gc, vs, true, false, 0, 0, None, None).expect("verify");
            vs.logits_dev().copy_to_host(&mut host).expect("copy rows");
            for j in 0..m {
                out.push(host[j * vocab..(j + 1) * vocab].to_vec());
            }
        }
        out
    }

    /// Cumulative `(smoe_subs, host_demand)` of the table stats line.
    fn smoe_counts(w: &ModelWeights) -> (u64, u64) {
        let lines = w.with_decode_ssd_pool(|p| Ok(p.table_stats_lines())).unwrap_or_default();
        let get = |key: &str| -> u64 {
            lines.iter().flat_map(|l| l.split_whitespace()).find_map(|t| t.strip_prefix(key).and_then(|v| v.parse::<u64>().ok())).unwrap_or(0)
        };
        (get("smoe_subs="), get("host_demand="))
    }

    fn set_smoe_flag(w: &ModelWeights, on: bool) {
        crate::model::expert_ssd_store::set_q4e_smoe_for_test(Some(on));
        w.with_decode_ssd_pool(|p| {
            p.set_q4e_smoe(on);
            Ok(())
        })
        .expect("pool");
    }

    struct SmoeArm {
        rows: Vec<f32>,
        subs: u64,
        host_demand: u64,
        chk: crate::model::expert_host_pool::SmoeCheck,
        calls: usize,
    }

    /// One arm: plain prefill with the flag off, then `n_pos` teacher-forced positions with the flag `flag`.
    /// `m == 0`: decode (one row per call); else verify rows `m` per call. `teacher = None` (E1 only): greedy
    /// ids are generated (t0 = the prefill argmax) and returned. Returns the arm and the ids fed.
    #[allow(clippy::too_many_arguments)]
    fn smoe_arm(
        w: &ModelWeights, gpu: &GpuDevice, ids: &[u32], teacher: Option<&[u32]>, n_pos: usize, m: usize, flag: bool,
        alpha: Option<f32>, expect_rr: &[usize], max_ctx: usize,
    ) -> (SmoeArm, Vec<u32>) {
        set_smoe_flag(w, false);
        let (mut s, mut g) = fresh(w, gpu, max_ctx);
        g.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let pl = prefill_qwen4exp(w, ids, &mut s, gpu, Some(&mut g), 0).expect("prefill").logits;
        set_smoe_flag(w, flag);
        w.with_decode_ssd_pool(|p| {
            p.set_smoe_check_for_test(expect_rr.to_vec());
            p.set_max_alpha_for_test(alpha);
            p.table_fold_counters_for_test();
            Ok(())
        })
        .expect("pool");
        let (s0, h0) = smoe_counts(w);
        let mut used: Vec<u32> = Vec::new();
        let mut rows: Vec<f32> = Vec::new();
        let calls;
        if m == 0 {
            let mut tok = teacher.map_or_else(|| host_argmax(&pl), |t| t[0]);
            for i in 0..n_pos {
                used.push(tok);
                let l = decode_step_qwen4exp(w, tok, &mut s, gpu, Some(&mut g), DecodeOpts::default()).expect("decode").logits;
                rows.extend_from_slice(&l);
                if i + 1 < n_pos {
                    tok = teacher.map_or_else(|| host_argmax(&l), |t| t[i + 1]);
                }
            }
            calls = n_pos;
        } else {
            let t = &teacher.expect("verify arm needs a teacher")[..n_pos];
            let mut vs = Qwen4ExpVerifyScratch::new(gpu, w).expect("verify scratch");
            for r in verify_m_teacher(w, gpu, &mut s, &mut g, &mut vs, t, m) {
                rows.extend_from_slice(&r);
            }
            used = t.to_vec();
            calls = n_pos / m;
        }
        w.with_decode_ssd_pool(|p| {
            p.table_fold_counters_for_test();
            Ok(())
        })
        .expect("pool");
        let (s1, h1) = smoe_counts(w);
        let chk = w.with_decode_ssd_pool(|p| Ok(p.smoe_check_for_test())).expect("pool").expect("smoe_check installed");
        w.with_decode_ssd_pool(|p| {
            p.set_max_alpha_for_test(None);
            Ok(())
        })
        .expect("pool");
        set_smoe_flag(w, false);
        (SmoeArm { rows, subs: s1 - s0, host_demand: h1 - h0, chk, calls }, used)
    }

    /// V27: teacher-forced exact vs substituted arms on frozen residency, the stride recompute check, the served
    /// rate floor, a synthetic shift control that must fail the bound and an alpha-0.99 arm that must substitute and
    /// diverge more than the production alpha (plan.md 38.10). The test sets `LAIATH_Q4E_MAINT_OVERLAP=0` itself: the
    /// residency freeze does not cover the overlapped maintenance path.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn smoe_teacher_forced() {
        const POS: usize = 256;
        const TEACHER: usize = 258;
        const M: usize = 3;
        const CTL_POS: usize = 128;
        const FLOOR: f64 = 6.6;
        // R1 is default on; V27/V26 need serial maintenance (residency freeze), set before the OnceLock is read
        unsafe { std::env::set_var("LAIATH_Q4E_MAINT_OVERLAP", "0") }
        let Some((gpu, weights)) = fixture() else { return };
        let w = &weights;
        assert!(!maint_overlap_on(), "V27 needs LAIATH_Q4E_MAINT_OVERLAP=0 (the residency freeze skips the overlapped path)");
        assert!(crate::model::expert_ssd_store::table_active(), "V27 needs the table mode active");
        let vocab = w.vocab_size;
        let expect_rr: Vec<usize> =
            (0..w.n_layers).map(|l| crate::model::forward::qwen4exp_moe::q4e_router_rows_for_test(w, l)).collect();
        w.with_decode_ssd_pool(|p| {
            p.set_freeze_residency_for_test(true);
            Ok(())
        })
        .expect("pool");
        let rr_str = {
            let (lo, hi) = (*expect_rr.iter().min().unwrap(), *expect_rr.iter().max().unwrap());
            if lo == hi { lo.to_string() } else { format!("{lo}..{hi}") }
        };
        let served_rr = expect_rr.iter().all(|&r| r == w.n_experts + 1);
        let mut gate = true;
        let mut subs_t12_s3 = 0u64;
        let mut e1_eq_e3 = true;
        let mut s1_rate_2994 = 0f64;
        let mut s1_kl_2994 = 0f64;
        for p in [5200usize, 2994] {
            let ids = prompt(p);
            let max_ctx = p + TEACHER + 16;
            let (e1, teacher) = smoe_arm(w, &gpu, &ids, None, TEACHER, 0, false, None, &expect_rr, max_ctx);
            assert_eq!(teacher.len(), TEACHER);
            let (e3, _) = smoe_arm(w, &gpu, &ids, Some(&teacher), TEACHER, M, false, None, &expect_rr, max_ctx);
            if bits(&e1.rows) != bits(&e3.rows) {
                e1_eq_e3 = false;
                let (mut first, mut mx, mut nd) = (usize::MAX, 0f32, 0usize);
                for i in 0..TEACHER {
                    let (a, b) = (&e1.rows[i * vocab..(i + 1) * vocab], &e3.rows[i * vocab..(i + 1) * vocab]);
                    if bits(a) != bits(b) {
                        nd += 1;
                        first = first.min(i);
                        mx = a.iter().zip(b).fold(mx, |m, (x, y)| m.max((x - y).abs()));
                    }
                }
                println!("Q35A-E1E3 prompt={p} first_pos={first} max_abs_dlogit={mx} ndiff={nd}");
            }
            // (arm label, S arm, exact rows to compare against, positions, verify?)
            let (s1, _) = smoe_arm(w, &gpu, &ids, Some(&teacher), POS, 0, true, None, &expect_rr, max_ctx);
            let (s3, _) = smoe_arm(w, &gpu, &ids, Some(&teacher), TEACHER, M, true, None, &expect_rr, max_ctx);
            for (label, arm, e_rows, positions, is_s3) in
                [("S1", &s1, &e1.rows[..POS * vocab], POS, false), ("S3", &s3, &e3.rows[..], TEACHER, true)]
            {
                let agree = top1_agree(e_rows, &arm.rows, vocab);
                let (kl_mean, kl_max) = kl_mean_full_vocab(e_rows, &arm.rows, vocab);
                let hd_pos = arm.host_demand as f64 / positions as f64;
                let sub_rate = arm.subs as f64 / positions as f64;
                let pass = q35a_pass(agree, kl_mean, arm.subs, hd_pos, FLOOR);
                println!(
                    "Q35A-TF prompt={p} arm={label} agree={agree:.4} kl_mean={kl_mean:.6} kl_max={kl_max:.6} subs={} host_demand={} \
                     positions={positions} hd_pos={hd_pos:.3} sub_rate={sub_rate:.3} pass={}",
                    arm.subs, arm.host_demand, pass as u8
                );
                // The passed stride is not stored by the accumulator: stride_mism == 0 on m > 1 calls means it equalled rr.
                let stride = if is_s3 && arm.chk.stride_mism == 0 && arm.chk.calls > 0 { rr_str.clone() } else { "-".to_string() };
                println!(
                    "Q35A-REF prompt={p} arm={label} calls={} stride={stride} rr={rr_str} stride_mism={} mism={} subs_t12={}",
                    arm.calls, arm.chk.stride_mism, arm.chk.mism, arm.chk.subs_t12
                );
                gate &= pass && arm.chk.mism == 0 && arm.chk.stride_mism == 0;
                if is_s3 {
                    subs_t12_s3 += arm.chk.subs_t12;
                    gate &= stride == (w.n_experts + 1).to_string() && served_rr;
                } else if p == 2994 {
                    s1_rate_2994 = sub_rate;
                    s1_kl_2994 = kl_mean;
                }
            }
            // Synthetic shift control: S1 row i against exact row i + 1 must fail the bound (calibrates the gate).
            {
                let (e_sh, s_sh) = (&e1.rows[vocab..POS * vocab], &s1.rows[..(POS - 1) * vocab]);
                let agree = top1_agree(e_sh, s_sh, vocab);
                let (kl, _) = kl_mean_full_vocab(e_sh, s_sh, vocab);
                let ctl = q35a_ctl(agree, kl);
                let pass = ctl == "none";
                println!(
                    "Q35A-CTLS prompt={p} n={} agree={agree:.4} kl_mean={kl:.6} ctl_fail={ctl} pass={}",
                    POS - 1,
                    pass as u8
                );
                gate &= !pass;
            }
            drop((s1, s3));
            if p == 2994 {
                let (sx, _) = smoe_arm(w, &gpu, &ids, Some(&teacher), CTL_POS, 0, true, Some(0.99), &expect_rr, max_ctx);
                let e_rows = &e1.rows[..CTL_POS * vocab];
                let agree = top1_agree(e_rows, &sx.rows, vocab);
                let (kl_mean, _) = kl_mean_full_vocab(e_rows, &sx.rows, vocab);
                let sub_rate = sx.subs as f64 / CTL_POS as f64;
                let hd_pos = sx.host_demand as f64 / CTL_POS as f64;
                let ctl_fail = q35a_ctl(agree, kl_mean);
                let dose = q35a_dose(sx.subs, sub_rate, s1_rate_2994, kl_mean, s1_kl_2994);
                let pass = dose && sx.chk.mism == 0 && sx.chk.stride_mism == 0;
                println!(
                    "Q35A-REF prompt={p} arm=S1x calls={} stride=- rr={rr_str} stride_mism={} mism={} subs_t12={}",
                    sx.calls, sx.chk.stride_mism, sx.chk.mism, sx.chk.subs_t12
                );
                println!(
                    "Q35A-CTL prompt=2994 arm=S1x agree={agree:.4} kl_mean={kl_mean:.6} kl_s1={s1_kl_2994:.6} subs={} positions={CTL_POS} \
                     sub_rate={sub_rate:.3} sub_rate_s1={s1_rate_2994:.3} hd_pos={hd_pos:.3} ctl_fail={ctl_fail} pass={}",
                    sx.subs, pass as u8
                );
                gate &= pass;
            }
        }
        crate::model::expert_ssd_store::set_q4e_smoe_for_test(None);
        gate &= subs_t12_s3 > 0 && e1_eq_e3;
        println!("Q35A-TF-GATE pass={} subs_t12_s3={subs_t12_s3} e1_eq_e3={}", gate as u8, e1_eq_e3 as u8);
        assert!(e1_eq_e3, "control: E1 (decode) != E3 (verify) bitwise, see Q35A-E1E3");
        assert!(gate, "the V27 gate failed (see the Q35A lines)");
        println!("RAN smoe_teacher_forced prompts=2 pos={POS} teacher={TEACHER} m={M}");
    }

    /// `([issued, useful, late, wasted] folded totals, host_reads)` after a counter fold (WP-S1q35c, V26).
    fn pf_snap(w: &ModelWeights) -> ([u64; 4], u64) {
        w.with_decode_ssd_pool(|p| {
            p.table_fold_counters_for_test();
            let t = p.table_pf_totals_for_test();
            let hr = p
                .table_stats_lines()
                .iter()
                .flat_map(|l| l.split_whitespace())
                .find_map(|tok| tok.strip_prefix("host_reads=").and_then(|v| v.parse::<u64>().ok()))
                .unwrap_or(0);
            Ok((t, hr))
        })
        .expect("pool")
    }

    struct PfArm {
        rows: Vec<f32>,
        used: Vec<u32>,
        before: [u64; 4],
        after: [u64; 4],
        host_reads: u64,
        ring_t12: u64,
        live_end: bool,
    }

    /// One V26 arm on a fresh session: plain prefill, then `n_pos` positions with the table prefetch suspended
    /// (`off`) or live. `m == 0`: decode (greedy ids when `teacher` is None); else verify rows `m` per call over
    /// the teacher. `ring`: arm the ring_t12 accumulator with k = `n_experts_used`.
    #[allow(clippy::too_many_arguments)]
    fn pf_arm(
        w: &ModelWeights, gpu: &GpuDevice, ids: &[u32], teacher: Option<&[u32]>, n_pos: usize, m: usize, off: bool, ring: bool,
        max_ctx: usize,
    ) -> PfArm {
        w.with_decode_ssd_pool(|p| {
            p.set_table_prefetch_suspend_for_test(true);
            Ok(())
        })
        .expect("pool");
        let (mut s, mut g) = fresh(w, gpu, max_ctx);
        g.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        let pl = prefill_qwen4exp(w, ids, &mut s, gpu, Some(&mut g), 0).expect("prefill").logits;
        let k = w.n_experts_used;
        w.with_decode_ssd_pool(|p| {
            p.set_table_prefetch_suspend_for_test(off);
            p.set_table_pf_ring_t12_for_test(ring.then_some(k));
            Ok(())
        })
        .expect("pool");
        let (before, hr0) = pf_snap(w);
        let mut used: Vec<u32> = Vec::new();
        let mut rows: Vec<f32> = Vec::new();
        if m == 0 {
            let mut tok = teacher.map_or_else(|| host_argmax(&pl), |t| t[0]);
            for i in 0..n_pos {
                used.push(tok);
                let l = decode_step_qwen4exp(w, tok, &mut s, gpu, Some(&mut g), DecodeOpts::default()).expect("decode").logits;
                rows.extend_from_slice(&l);
                if i + 1 < n_pos {
                    tok = teacher.map_or_else(|| host_argmax(&l), |t| t[i + 1]);
                }
            }
        } else {
            let t = &teacher.expect("verify arm needs a teacher")[..n_pos];
            let mut vs = Qwen4ExpVerifyScratch::new(gpu, w).expect("verify scratch");
            for r in verify_m_teacher(w, gpu, &mut s, &mut g, &mut vs, t, m) {
                rows.extend_from_slice(&r);
            }
            used = t.to_vec();
        }
        let (after, hr1) = pf_snap(w);
        let (ring_t12, live_end) = w
            .with_decode_ssd_pool(|p| {
                let live = p.table_prefetch_live() && crate::model::expert_ssd_store::table_prefetch_enabled();
                let c = p.table_pf_ring_t12_for_test();
                p.set_table_pf_ring_t12_for_test(None);
                Ok((c, live))
            })
            .expect("pool");
        PfArm { rows, used, before, after, host_reads: hr1 - hr0, ring_t12, live_end }
    }

    /// Positions (rows of `vocab`) whose logits differ bitwise between `a` and `b` over the shorter length.
    fn pf_ndiff(a: &[f32], b: &[f32], vocab: usize) -> usize {
        let n = a.len().min(b.len()) / vocab;
        (0..n).filter(|&i| bits(&a[i * vocab..(i + 1) * vocab]) != bits(&b[i * vocab..(i + 1) * vocab])).count()
    }

    /// V26 (R35-B): the q4e table prefetch (`LAIATH_MOE_TABLE_PREFETCH=1` at boot) gives bit-identical logits to
    /// the same run with the prefetch suspended, on decode and on verify rows (m = 3), while it really stages,
    /// patches (pf_useful > 0) and the ring pointers reach the resolved planes (rows_ring arm). Residency is
    /// frozen for every arm (as V27); the test sets `LAIATH_Q4E_MAINT_OVERLAP=0` itself, run with `LAIATH_Q4E_SMOE` unset.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF, LAIATH_MOE_TABLE_PREFETCH=1 and a GPU"]
    fn prefetch_equals_off() {
        const POS: usize = 256;
        const TEACHER: usize = 258;
        const M: usize = 3;
        const RING_CALLS: usize = 32;
        // R1 is default on; V27/V26 need serial maintenance (residency freeze), set before the OnceLock is read
        unsafe { std::env::set_var("LAIATH_Q4E_MAINT_OVERLAP", "0") }
        let Some((gpu, weights)) = fixture() else { return };
        let w = &weights;
        assert!(crate::model::expert_ssd_store::table_active(), "V26 needs the table mode active");
        assert!(crate::model::expert_ssd_store::table_prefetch_enabled(), "V26 needs LAIATH_MOE_TABLE_PREFETCH=1");
        assert!(!maint_overlap_on(), "V26 needs LAIATH_Q4E_MAINT_OVERLAP=0 (B is not proven combined with it)");
        assert!(!crate::model::expert_ssd_store::q4e_smoe_enabled(), "V26 needs LAIATH_Q4E_SMOE unset");
        let vocab = w.vocab_size;
        w.with_decode_ssd_pool(|p| {
            p.set_freeze_residency_for_test(true);
            Ok(())
        })
        .expect("pool");
        let mut gate = true;
        let mut init_done = false;
        for p in [5200usize, 2994] {
            let ids = prompt(p);
            let max_ctx = p + TEACHER + 16;
            // The decode-off run is the teacher (t0 = the prefill argmax) and the decode reference.
            let d_off = pf_arm(w, &gpu, &ids, None, TEACHER, 0, true, false, max_ctx);
            let teacher = d_off.used.clone();
            assert_eq!(teacher.len(), TEACHER);
            if !init_done {
                init_done = true;
                let (ov, live) = w
                    .with_decode_ssd_pool(|pool| {
                        pool.set_table_prefetch_suspend_for_test(false);
                        Ok((pool.table_prefetch_overlay_present_for_test(), pool.table_prefetch_live()))
                    })
                    .expect("pool");
                println!("Q35B-INIT overlay={} live={}", ov as u8, live as u8);
                assert!(ov && live, "Q35B-INIT: the prefetch overlay must exist and be live (overlay={ov} live={live})");
            }
            let d_on = pf_arm(w, &gpu, &ids, Some(&teacher), POS, 0, false, false, max_ctx);
            let r_off = pf_arm(w, &gpu, &ids, Some(&teacher), TEACHER, M, true, false, max_ctx);
            let r_on = pf_arm(w, &gpu, &ids, Some(&teacher), TEACHER, M, false, false, max_ctx);
            let ring = (p == 2994).then(|| pf_arm(w, &gpu, &ids, Some(&teacher), RING_CALLS * M, M, false, true, max_ctx));
            let mut arms: Vec<(&str, usize, usize, &PfArm)> = vec![
                ("decode", POS, pf_ndiff(&d_on.rows, &d_off.rows[..POS * vocab], vocab), &d_on),
                ("rows", TEACHER / M, pf_ndiff(&r_on.rows, &r_off.rows, vocab), &r_on),
            ];
            if let Some(r) = ring.as_ref() {
                arms.push(("rows_ring", RING_CALLS, pf_ndiff(&r.rows, &r_off.rows[..RING_CALLS * M * vocab], vocab), r));
            }
            for (name, steps, nd, a) in arms {
                let (di, du, dl) = (a.after[0] - a.before[0], a.after[1] - a.before[1], a.after[2] - a.before[2]);
                println!(
                    "Q35B-EQ prompt={p} arm={name} steps={steps} ndiff={nd} pf_issued={di} pf_useful={du} late={dl} host_reads={} \
                     ring_t12={} pf_before={},{},{},{} pf_after={},{},{},{} live_end={}",
                    a.host_reads, a.ring_t12,
                    a.before[0], a.before[1], a.before[2], a.before[3], a.after[0], a.after[1], a.after[2], a.after[3],
                    a.live_end as u8
                );
                if name == "rows_ring" {
                    // REPORT only: the per-patch sync serialises the queue, so ndiff proves nothing here.
                    println!("REPORT Q35B-RING prompt={p} ndiff_vs_rows_off={nd}");
                    gate &= a.ring_t12 > 0 && a.live_end;
                } else {
                    gate &= nd == 0
                        && di > 0
                        && a.host_reads > 0
                        && du > 0
                        && du as f64 >= 0.01 * a.host_reads as f64
                        && a.live_end;
                }
            }
        }
        println!("Q35B-EQ-GATE pass={}", gate as u8);
        assert!(gate, "the V26 gate failed (see the Q35B-EQ lines)");
        println!("RAN prefetch_equals_off prompts=2 pos={POS} teacher={TEACHER} m={M}");
    }

    /// U3 (RT-38, C-HOOK): the real head hook (H9 pairing + KvOnly slices) leaves the prompt's last logits and the
    /// next decode token's logits bitwise equal to a hook-free prefill, on a prompt longer than one prefill pass.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn real_hook_prefill_equals_plain() {
        let Some((gpu, weights)) = fixture() else { return };
        let n = prefill_m_body() + 52;
        let max_ctx = n + 8;
        let wide = HC * weights.hidden_size;
        let head = weights.qwen4exp.as_ref().and_then(|g| g.mtp.as_ref()).expect("head");
        let run = |ids: &[u32], hooked: bool| -> (Vec<f32>, Vec<f32>, bool) {
            let (mut session, mut gc) = fresh(&weights, &gpu, max_ctx);
            gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
            let (logits, carry_nonzero) = if hooked {
                let mut kv = Qwen4ExpMtpKv::alloc(&gpu, &weights, max_ctx, gc.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, gc.page_size)).expect("head kv");
                let h_prev = gpu.alloc::<f32>(wide).expect("h_prev");
                let l = hooked_prefill(&weights, head, &gpu, &mut gc, &mut session, &mut kv, ids, 0, ids.len(), &h_prev, &mut HookState::none())
                    .expect("hooked prefill");
                let mut row = vec![0.0f32; wide];
                h_prev.copy_to_host(&mut row).expect("h_prev d2h");
                (l, row.iter().any(|&v| v != 0.0))
            } else {
                (prefill_qwen4exp(&weights, ids, &mut session, &gpu, Some(&mut gc), 0).expect("plain prefill").logits, false)
            };
            let next = decode_step_qwen4exp(&weights, host_argmax(&logits), &mut session, &gpu, Some(&mut gc), DecodeOpts::default())
                .expect("decode")
                .logits;
            (logits, next, carry_nonzero)
        };
        let ids = prompt(n);
        let (pl, pn, _) = run(&ids, false);
        HOOK_PASSES.store(0, std::sync::atomic::Ordering::Relaxed);
        let (hl, hn, nonzero) = run(&ids, true);
        let passes = HOOK_PASSES.load(std::sync::atomic::Ordering::Relaxed);
        assert!(passes >= 2, "F3: the hooked prefill ran {passes} pass(es) for {n} rows (need >= 2; run with LAIATH_QWEN4EXP_LAYER_MAJOR=0)");
        let (d_last, d_next) = (ndiff(&bits(&pl), &bits(&hl)), ndiff(&bits(&pn), &bits(&hn)));
        assert_eq!(d_last, 0, "last logits differ with the real head hook ({d_last})");
        assert_eq!(d_next, 0, "next decode logits differ with the real head hook ({d_next})");
        assert!(nonzero, "control: the hook's carry row (residual of the last position) is all zero");
        // Positive control: a changed prompt changes the logits, so the comparison can fail.
        let mut other = ids.clone();
        other[5] += 1;
        let (ol, _, _) = run(&other, false);
        assert!(ndiff(&bits(&pl), &bits(&ol)) > 0, "control: a changed prompt must change the logits");
        println!("RAN q4e_real_hook_prefill rows={n} passes={passes} ndiff=0");
    }

    /// U4 (R12, RA-14, D-EOSMASK2): the H12 mask fires at its call site. t* = the token AR emits unmasked at index 1;
    /// MTP with `eos = t*`, `eos_mask_min = 4`, k = 2 equals an AR decode whose host argmax excludes t* for emitted
    /// index < 4, differs from the unmasked AR run at index 1, and counts `eos_masked >= 1`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn eos_mask_call_site() {
        let Some((gpu, weights)) = fixture() else { return };
        let ids = prompt(300);
        let (n, min, max_ctx) = (12usize, 4usize, 300 + 40);
        let a = ar_tokens(&weights, &gpu, &ids, n, 0, 0, max_ctx);
        let t_star = a[1];
        let (c, want_masked) = ar_run(&weights, &gpu, &ids, n, t_star, min, max_ctx);
        assert!(want_masked >= 1, "control: the unmasked argmax never hit t* below index {min}");
        let mut last = 0u32;
        let mut all_rows = 0usize;
        for k in [2usize, 4] {
            EOS_TOP_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            let (b, info) = mtp_tokens(&weights, &gpu, &ids, n, k, t_star, min, max_ctx);
            assert_eq!(b, c, "k={k}: MTP with the H12 mask != masked AR (eos={t_star})");
            assert_ne!(b[1], a[1], "k={k}: the mask did not fire: B[1] == unmasked A[1] ({})", a[1]);
            // F1: exact, emitted rows only (masked rows after a rejected draft are never counted).
            assert_eq!(info.eos_masked, want_masked, "k={k}: eos_masked != emitted indices < {min} with unmasked argmax == t*");
            // F2: a round is rejected iff n_accepted < K_eff. K_eff == k except a final max_new-shortened round,
            // so the count is `rounds - accept_hist[k]` minus at most that one round.
            let s = &info.stats;
            let upper = s.rounds - s.accept_hist[k];
            assert!(
                info.rejected_rounds <= upper && info.rejected_rounds + 1 >= upper,
                "k={k}: rejected_rounds {} vs rounds {} - full-accept rounds {} = {upper}",
                info.rejected_rounds, s.rounds, s.accept_hist[k]
            );
            last = info.eos_masked;
            all_rows = EOS_TOP_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        }
        println!("RAN q4e_eos_mask_call_site masked={last} all_rows={all_rows} equal=1 exact=1");
    }

    /// U9 (DA-7): the rejected-round rule is `n_accepted < K_eff`, not "emitted fewer rows than verified".
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_round_rejected_rule() {
        let mut cases = 0usize;
        for k in 1..=4usize {
            for a in 0..=k {
                let ids: Vec<u32> = (0..=k as u32).map(|i| 100 + i).collect();
                // argmax[i] == ids[i + 1] for i < a (draft accepted), then a mismatch; the last row is the bonus.
                let argmax: Vec<u32> = (0..=k).map(|i| if i < a { ids[i + 1] } else { 9000 + i as u32 }).collect();
                assert_eq!(q4e_round_rejected(&ids, &argmax), a < k, "k={k} a={a}");
                cases += 1;
            }
        }
        // Stop-truncated full accept: k=2, a=2, d_2 is a stop id -> 2 emitted rows < 3 verify rows, not rejected.
        let ids = [100u32, 101, 102];
        let argmax = [101u32, 102, 7000];
        let r = accept_round(&ids[1..], &argmax, usize::MAX, &|t| t == 102);
        assert_eq!(r.emit.len(), 2, "stop truncates the full-accept round to 2 rows");
        assert!(r.emit.len() < ids.len());
        assert!(!q4e_round_rejected(&ids, &argmax), "a stop-truncated full-accept round is not rejected");
        cases += 1;
        // K_eff = 0.
        assert!(!q4e_round_rejected(&[100], &[5]));
        cases += 1;
        println!("RAN q4e_round_rejected_rule cases={cases}");
    }
}

#[cfg(test)]
mod q4e_timing_tests {
    use super::q4e_round_ms_suffix;

    #[test]
    fn q4e_timing_round_suffix_format() {
        assert_eq!(
            q4e_round_ms_suffix(10.0, 3.0, 5.0, 1.0, 0.25, 0.5, 7),
            "ms_total=10.000 ms_draft=3.000 ms_verify=5.000 ms_tier=1.000 ms_other=1.000 ms_diag=0.250 ms_barrier=0.500 barrier_waits=7"
        );
    }

    #[test]
    fn q4e_timing_round_other_clamped() {
        let s = q4e_round_ms_suffix(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0);
        assert!(s.contains("ms_other=0.000"), "{s}");
        // Positive control: a non-clamped residual shows up as a non-zero ms_other.
        let s = q4e_round_ms_suffix(9.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0);
        assert!(s.contains("ms_other=3.000") && !s.contains("ms_other=0.000"), "{s}");
    }
}
