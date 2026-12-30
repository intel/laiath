// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine solo speculative round (task 11-09-dspine-qwen38-27b-s2-quality, WP4, C-ROUND).
//!
//! Round layout (per request, N=1):
//!   * `dspine_draft_step`: anchor embed + 15 mask rows -> `dspine_forward` (WP3)
//!     -> draft logits through the target Q6_K head -> device top-16 per row (ids
//!     sorted ascending by token id) -> KB device refinement scores (`idx [15,16]`)
//!     -> host chain -> 15 draft tokens.
//!   * `dspine_verify_step`: causal verify of `[anchor, chosen[..m-1]]` at
//!     `m = dspine_round_width(width, remaining)` (taps captured into the windowed
//!     `thc` buffer at local row 0), longest-prefix accept, commit, GDN rollback,
//!     eager draft-ctx ingest of the accept+1 rows only (F10), stop/max cut,
//!     per-position accept counters, logprobs rows of the emitted tokens read from
//!     `gpu_cache.verify_logits_batch` (DA-10; no `BatchedVerifyResult` change).
//!
//! Index convention (same as DFlash2): `output_ids[start]` is the anchor (the last
//! committed token, already emitted, not yet in the target KV); `session.pos ==
//! start` between rounds; the windowed `thc` holds the taps of the rows not yet
//! ingested into the draft ctx, at local row 0.
//!
//! The host-only state (`DSpineSlotState`, `finalize`) is outside the `sycl` gate so
//! its test runs without a GPU build.

/// Why a spec request ended (C-ECHO `finish=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSpineFinish {
    Stop,
    Length,
    Cancelled,
}

impl DSpineFinish {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Phase of one `DSpineSlotState`'s round state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DSpinePhase {
    ReadyToDraft,
    ReadyToVerify,
    Done,
}

/// Trace span names of the DSpine round (C-SPAN); each span uses its entry of this const.
pub const DSPINE_SPAN_NAMES: [&str; 6] = [
    "dspine.draft_fwd", "dspine.head_topk", "dspine.refine",
    "dspine.verify", "dspine.ingest_round", "dspine.ingest_chunk",
];

/// Open a trace span; the `args` string is built only when tracing is enabled
/// (`trace_span!` would format it eagerly).
pub fn span_enter(name: &'static str, args: impl FnOnce() -> String) -> laiath_kernels::trace::Span {
    let args = if laiath_kernels::trace::enabled() { args() } else { String::new() };
    laiath_kernels::trace::Span::enter(name, args)
}

/// Co-batch group of a tick (S3 C-PADW, DA-1): the indices of every ready slot, one group,
/// never split by `remaining` (every session is verified at `width` and cut afterwards).
pub fn dspine_cobatch_group(ready: &[bool]) -> Vec<usize> {
    ready.iter().enumerate().filter(|&(_, &r)| r).map(|(i, _)| i).collect()
}

/// Host-side top-k id scrub before the refine (FIX5, KF-OOB-1 host half): for each session
/// (chunk of `rows_per_session * k` ids) holding an id `< 0` or `>= vocab`, overwrite EVERY
/// row of that session with the ascending in-range fill `0..k` and report the session index.
/// Other sessions are untouched; in-range input is never written.
pub fn scrub_bad_topk(ids: &mut [i32], rows_per_session: usize, k: usize, vocab: usize) -> Vec<usize> {
    let mut bad = Vec::new();
    let chunk = rows_per_session * k;
    if chunk == 0 {
        return bad;
    }
    let v = vocab as i32;
    for (s, sess) in ids.chunks_mut(chunk).enumerate() {
        if sess.iter().any(|&id| id < 0 || id >= v) {
            for row in sess.chunks_mut(k) {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = j as i32;
                }
            }
            bad.push(s);
        }
    }
    bad
}

/// Accept step of a padded-width round (S3 C-PADW): the block was verified at `width`
/// whatever `remaining`; the S2 solo round verified `dspine_round_width(width, remaining)`
/// rows. Returns `(accept_len, run)` with `accept_len` limited to the S2 round's
/// `m - 1` drafts (the padded rows past it are never committed), and
/// `run = chosen[..accept_len] + posterior[accept_len]`; the caller cuts `run` with
/// `dspine_cut(run, stop_ids, remaining)`. Equals the S2 accept path in `run`.
pub fn dspine_padded_accept(
    chosen: &[u32],
    posterior: &[u32],
    width: usize,
    remaining: usize,
) -> (usize, Vec<u32>) {
    use crate::spec_decode::dspine_ref::{dspine_accept, dspine_round_width};
    let m_s = dspine_round_width(width, remaining);
    let accept_len = dspine_accept(&chosen[..width - 1], &posterior[..width - 1]).min(m_s - 1);
    let mut run = chosen[..accept_len].to_vec();
    run.push(posterior[accept_len]);
    (accept_len, run)
}

/// Number of draft positions per round (`block_size - 1`).
pub const DSPINE_DRAFTS: usize = 15;

/// Per-request state carried across `dspine_draft_step` / `dspine_verify_step`.
#[derive(Debug, Clone)]
pub struct DSpineSlotState {
    pub phase: DSpinePhase,
    /// Draft step output: the 15 chosen ids and the verify block `[anchor, chosen..]` (16).
    pub chosen: Vec<u32>,
    pub block_ids_final: Vec<u32>,
    /// `session.pos` at verify entry.
    pub pos_start: usize,
    /// Context length (`start`) of the last draft step (`ctx=` of the accept line).
    pub ctx_len: usize,
    /// Prompt + generated ids; the last element is the anchor while a round is open.
    pub output_ids: Vec<u32>,
    /// Index of the anchor in `output_ids`.
    pub start: usize,
    pub prompt_len: usize,
    pub max_new_tokens: usize,
    pub stop_token_ids: Vec<u32>,
    /// Completed (verified) rounds.
    pub rounds: usize,
    /// Per round `accept_len + 1` (bonus inclusive).
    pub acceptance_lengths: Vec<usize>,
    /// `accept_pos[i]` = rounds in which draft position `i + 1` was accepted.
    pub accept_pos: [u32; DSPINE_DRAFTS],
    /// Draft tokens offered to the verify, and those of them that were kept (`SPEC-DONE`, m5 trace).
    pub drafted: usize,
    pub accepted: usize,
    pub want_logprobs: bool,
    /// Alternatives per emitted token (0 = chosen logprob only), capped at 20.
    pub top_k: usize,
    pub finish: Option<DSpineFinish>,
    /// `(kept, a)`: tokens kept of the last round's accept+1 run `a` when a
    /// stop / max / budget cut fell inside it (`cut=` of the accept line, DA-24).
    pub cut: Option<(usize, usize)>,
    /// `LAIATH_DSPINE_STATE_CHECK=1` result: every checked round consistent.
    pub state_ok: bool,
    pub state_checked: usize,
    /// `win_start` of the last draft step (`win_start=` of the accept line).
    pub win_start: usize,
}

/// Result of `DSpineSlotState::finalize` (DA-9: the one place the accept log is encoded).
#[derive(Debug, Clone)]
pub struct DSpineFinal {
    pub output_ids: Vec<u32>,
    pub rounds: usize,
    pub acceptance_lengths: Vec<usize>,
    /// `sum(accept + 1) / rounds`.
    pub mean_accept: f64,
    /// `p_i` = rounds with draft position `i + 1` accepted / rounds.
    pub p: [f64; DSPINE_DRAFTS],
    pub finish: DSpineFinish,
    pub cut: Option<(usize, usize)>,
    pub ctx_len: usize,
    pub win_start: usize,
    pub state_ok: bool,
    pub state_checked: usize,
}

impl DSpineSlotState {
    /// `output_ids` = prompt + the first generated token (the anchor of round 1).
    pub fn new(
        output_ids: Vec<u32>,
        prompt_len: usize,
        max_new_tokens: usize,
        stop_token_ids: Vec<u32>,
        want_logprobs: bool,
        top_k: usize,
    ) -> Self {
        let start = output_ids.len().saturating_sub(1);
        Self {
            phase: DSpinePhase::ReadyToDraft,
            chosen: Vec::new(),
            block_ids_final: Vec::new(),
            pos_start: 0,
            ctx_len: start,
            output_ids,
            start,
            prompt_len,
            max_new_tokens,
            stop_token_ids,
            rounds: 0,
            acceptance_lengths: Vec::new(),
            accept_pos: [0; DSPINE_DRAFTS],
            drafted: 0,
            accepted: 0,
            want_logprobs,
            top_k: top_k.min(20),
            finish: None,
            cut: None,
            state_ok: true,
            state_checked: 0,
            win_start: 0,
        }
    }

    /// Tokens still to emit after the anchor: `prompt_len + max_new - (start + 1)`.
    pub fn remaining(&self) -> usize {
        (self.prompt_len + self.max_new_tokens).saturating_sub(self.start + 1)
    }

    /// Record one verified round (`accept_len` draft tokens accepted).
    pub fn record_round(&mut self, accept_len: usize) {
        for i in 0..accept_len.min(DSPINE_DRAFTS) {
            self.accept_pos[i] += 1;
        }
        self.acceptance_lengths.push(accept_len + 1);
        self.rounds += 1;
    }

    pub fn finalize(self) -> DSpineFinal {
        let rounds = self.rounds;
        let total: usize = self.acceptance_lengths.iter().sum();
        let mean_accept = if rounds > 0 { total as f64 / rounds as f64 } else { 0.0 };
        let mut p = [0f64; DSPINE_DRAFTS];
        if rounds > 0 {
            for (pi, &a) in p.iter_mut().zip(self.accept_pos.iter()) {
                *pi = a as f64 / rounds as f64;
            }
        }
        DSpineFinal {
            output_ids: self.output_ids,
            rounds,
            acceptance_lengths: self.acceptance_lengths,
            mean_accept,
            p,
            finish: self.finish.unwrap_or(DSpineFinish::Cancelled),
            cut: self.cut,
            ctx_len: self.ctx_len,
            win_start: self.win_start,
            state_ok: self.state_ok,
            state_checked: self.state_checked,
        }
    }
}

#[cfg(feature = "sycl")]
mod gpu_round {
    use super::*;
    use anyhow::{anyhow, bail, Result};
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    use crate::model::drafts::dflash::DFlashCtxCache;
    use crate::model::drafts::dflash::ThcRef;
    use crate::model::drafts::dspine::{
        dspine_forward, dspine_forward_batched, dspine_ingest_ctx, ri_grid_shape_ok, DSpineBatchScratch,
        DSpineRoundScratch,
    };
    use crate::model::forward::qwen::phase_state::{
        clear_extract_layers, set_extract_layers_gpu_bf16, set_extract_layers_gpu_bf16_batched,
    };
    use crate::model::forward_result::TokenLogprobs;
    use crate::model::gdn_pertok_pool::GdnPertokPool;
    use crate::model::session_cache::GpuSessionCache;
    use crate::model::weights::{KQuantSoa, ModelWeights};
    use crate::model::weights_dspine::DSpineWeights;
    use crate::spec_decode::dflash2::gather_embed_row;
    use crate::spec_decode::dspine_ref::{
        dspine_accept, dspine_argmax_excluding, dspine_cut, dspine_eos_masked_rows, dspine_round_width,
    };
    use laiath_kernels::dspine as kb;

    const K: usize = kb::DSPINE_REFINE_K;
    /// Rows the logprobs scratch is sized for (max verify width).
    const MAX_ROWS: usize = 16;
    const MAX_TOPK: usize = 20;

    /// Device sync that runs only when tracing is enabled, so the enclosing span covers
    /// device time (not host launch time). `trace::sync_if_enabled` is not used: it needs
    /// `LAIATH_TRACE_SYNC`.
    pub fn trace_sync() {
        if laiath_kernels::trace::enabled() { let _ = unsafe { laiath_kernels::gpu::laiath_gpu_sync() }; }
    }

    fn state_check_enabled() -> bool {
        static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CACHED.get_or_init(|| laiath_diag::diag_env!("LAIATH_DSPINE_STATE_CHECK").ok().as_deref() == Some("1"))
    }

    /// Target Q6_K head planes `(ql, qh, scales, d)`; any other dtype is an init error.
    fn q6k_head(weights: &ModelWeights) -> Result<(*const u8, *const u8, *const i8, *const u16)> {
        match &weights.output_kq_soa {
            Some(KQuantSoa::Q6K { ql, qh, scales, d }) => Ok((
                ql.as_ptr(),
                qh.as_ptr(),
                scales.as_ptr() as *const i8,
                d.as_ptr() as *const u16,
            )),
            _ => bail!(
                "DSpine: target output.weight must be Q6_K (got dtype {})",
                weights.output_dtype
            ),
        }
    }

    /// Vocabulary-wide refinement tables TG `[V,R]` / TSV `[V,2R]` (bf16), built once at init.
    pub struct DSpineTables {
        tg: DeviceBuffer<u16>,
        tsv: DeviceBuffer<u16>,
        build_ms: f64,
    }

    impl DSpineTables {
        /// Runs the KB table build (chunk 8192) and syncs once. Prints nothing;
        /// the caller prints `DSPINE_SPEC` with `bytes()` and `build_ms()`.
        pub fn build(draft: &DSpineWeights, weights: &ModelWeights, gpu: &GpuDevice) -> Result<Self> {
            let cfg = &draft.config;
            let (v, h, c, r) = (weights.vocab_size, cfg.hidden_size, cfg.code_size, cfg.bridge_rank);
            let (ql, qh, sc, d) = q6k_head(weights)?;
            let last = draft.layers.last().ok_or_else(|| anyhow!("DSpine tables: draft has no layers"))?;
            const CHUNK: i32 = 8192;
            let t0 = std::time::Instant::now();
            let tg = gpu.alloc::<u16>(v * r).map_err(|e| anyhow!("dspine TG alloc: {e:?}"))?;
            let tsv = gpu.alloc::<u16>(v * 2 * r).map_err(|e| anyhow!("dspine TSV alloc: {e:?}"))?;
            let scratch_bytes = kb::laiath_dspine_tables_scratch_bytes(CHUNK, h as i32, c as i32, r as i32);
            let scratch = gpu.alloc::<u8>(scratch_bytes).map_err(|e| anyhow!("dspine tables scratch alloc: {e:?}"))?;
            let rc = unsafe {
                kb::laiath_dspine_build_tables(
                    ql, qh, sc, d,
                    draft.output_norm.as_ptr(),
                    last.write.as_ptr(),
                    draft.packed_w.as_ptr().add(r * c),
                    draft.codebook.as_ptr(), draft.codebook.dtype() as i32,
                    v as i32, h as i32, c as i32, r as i32, CHUNK,
                    tg.as_mut_ptr(), tsv.as_mut_ptr(), scratch.as_mut_ptr(),
                )
            };
            if rc != 0 {
                bail!("DSpine: laiath_dspine_build_tables failed (rc={rc})");
            }
            gpu.sync();
            drop(scratch);
            Ok(Self { tg, tsv, build_ms: t0.elapsed().as_secs_f64() * 1e3 })
        }

        /// Device bytes of TG + TSV.
        pub fn bytes(&self) -> usize {
            (self.tg.len() + self.tsv.len()) * std::mem::size_of::<u16>()
        }

        pub fn build_ms(&self) -> f64 {
            self.build_ms
        }
    }

    /// Config/weight refs constant for the whole call.
    pub struct DSpineRoundCtx<'a> {
        pub draft: &'a DSpineWeights,
        pub tables: &'a DSpineTables,
        /// Verify width (`dspine_width`: 4, 8, 12 or 16).
        pub width: usize,
        /// Block rows of the draft forward (anchor + masks) = `block_size` = 16.
        block: usize,
        hidden: usize,
        vocab: usize,
        embd_dtype: u32,
        mask_token_id: u32,
        eos_token_id: u32,
        state_check: bool,
    }

    impl<'a> DSpineRoundCtx<'a> {
        pub fn new(
            draft: &'a DSpineWeights,
            tables: &'a DSpineTables,
            weights: &ModelWeights,
            eos_token_id: u32,
            width: usize,
        ) -> Result<Self> {
            let cfg = &draft.config;
            if cfg.block_size != DSPINE_DRAFTS + 1 || cfg.head_topk != K {
                bail!(
                    "DSpine round: block_size {} / head_topk {} must be {} / {K}",
                    cfg.block_size, cfg.head_topk, DSPINE_DRAFTS + 1
                );
            }
            if width < 2 || width > cfg.block_size {
                bail!("DSpine round: width {width} outside 2..={}", cfg.block_size);
            }
            if cfg.hidden_size != weights.hidden_size {
                bail!("DSpine round: draft hidden {} != target hidden {}", cfg.hidden_size, weights.hidden_size);
            }
            if cfg.pinned.first_exact + 1 != cfg.n_layers {
                bail!(
                    "DSpine round: first_exact {} must equal n_layers-1 ({})",
                    cfg.pinned.first_exact, cfg.n_layers.saturating_sub(1)
                );
            }
            q6k_head(weights)?;
            let embd_dtype = crate::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
            Ok(Self {
                draft,
                tables,
                width,
                block: cfg.block_size,
                hidden: weights.hidden_size,
                vocab: weights.vocab_size,
                embd_dtype,
                mask_token_id: cfg.mask_token_id,
                eos_token_id,
                state_check: state_check_enabled(),
            })
        }
    }

    /// Shared device scratch of the draft / verify steps, sized for `n_slots` co-batched
    /// sessions (S3 C-BDRAFT); session `s` owns row block `s` of every `[n*..]` buffer. The S2
    /// N=1 steps use block 0 only. Holds the batched-forward scratch (`batch`), so the batched
    /// draft step takes `&mut DSpineScratch` (the forward borrows it mutably).
    pub struct DSpineScratch {
        n_slots: usize,
        /// `[n_slots*block, hidden]` f32: row 0 of each session block = anchor embedding
        /// (rewritten per round), rows 1.. = mask embedding.
        noise_f32: DeviceBuffer<f32>,
        /// S2 anchor id / mask id upload cell (`[1]`).
        accepted_id_dev: DeviceBuffer<i32>,
        /// `[n_slots]` i32 anchor ids of the batched step (device copy for the embed gather and refine).
        anchor_dev: DeviceBuffer<i32>,
        /// `[n_slots*15, vocab]` f32 draft logits.
        draft_logits: DeviceBuffer<f32>,
        /// `[n_slots*15, hidden]` bf16: the normed rows 1..16 of every session, compacted
        /// (the forward output interleaves the anchor rows `s*16`).
        head_in: DeviceBuffer<u16>,
        topk_ids: DeviceBuffer<i32>,
        topk_val: DeviceBuffer<f32>,
        topk_lse: DeviceBuffer<f32>,
        /// `[n_slots*15, 16]` i32 candidates (ascending ids per row) and refinement argmax.
        cand_dev: DeviceBuffer<i32>,
        idx_dev: DeviceBuffer<i32>,
        /// Verify-logit logprob rows per session: lse `[n_slots*16]`, ids/vals `[n_slots*16, 20]`.
        lp_lse: DeviceBuffer<f32>,
        lp_ids: DeviceBuffer<i32>,
        lp_val: DeviceBuffer<f32>,
        /// Batched draft forward scratch (WP2).
        batch: DSpineBatchScratch,
        /// The head GEMV shape guard (`ri_grid_shape_ok`) ran once.
        head_ri_checked: bool,
    }

    impl DSpineScratch {
        /// Allocates the buffers for `n_slots` sessions and does the one-time mask-embedding fan-out.
        pub fn alloc(
            rctx: &DSpineRoundCtx,
            weights: &ModelWeights,
            n_slots: usize,
            gpu: &GpuDevice,
        ) -> Result<Self> {
            if n_slots == 0 {
                bail!("DSpineScratch::alloc: n_slots must be >= 1");
            }
            let (t, hidden, vocab) = (rctx.block, rctx.hidden, rctx.vocab);
            let n = t - 1;
            let ns = n_slots;
            let mk = |what: &str, e: String| anyhow!("dspine scratch {what}: {e}");
            let noise_f32 = gpu.alloc::<f32>(ns * t * hidden).map_err(|e| mk("noise", format!("{e:?}")))?;
            let mask_embed = gpu.alloc::<f32>(hidden).map_err(|e| mk("mask_embed", format!("{e:?}")))?;
            let accepted_id_dev = gpu.alloc::<i32>(1).map_err(|e| mk("accepted_id", format!("{e:?}")))?;
            accepted_id_dev
                .copy_from_host(&[rctx.mask_token_id as i32])
                .map_err(|e| mk("mask id upload", format!("{e:?}")))?;
            gather_embed_row(
                rctx.embd_dtype, weights.token_embd.as_ptr(), accepted_id_dev.as_ptr(),
                mask_embed.as_mut_ptr(), hidden as i32,
            )?;
            for s in 0..ns {
                for row in 1..t {
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            noise_f32.as_mut_ptr().add((s * t + row) * hidden) as *mut u8,
                            mask_embed.as_ptr() as *const u8,
                            (hidden * std::mem::size_of::<f32>()) as i64,
                        )
                    };
                    if rc != 0 {
                        bail!("dspine: mask_embed D2D fan-out to noise row {s}/{row} failed (rc={rc})");
                    }
                }
            }
            Ok(Self {
                n_slots: ns,
                noise_f32,
                accepted_id_dev,
                anchor_dev: gpu.alloc::<i32>(ns).map_err(|e| mk("anchor_dev", format!("{e:?}")))?,
                draft_logits: gpu.alloc::<f32>(ns * n * vocab).map_err(|e| mk("draft_logits", format!("{e:?}")))?,
                head_in: gpu.alloc::<u16>(ns * n * hidden).map_err(|e| mk("head_in", format!("{e:?}")))?,
                topk_ids: gpu.alloc::<i32>(ns * n * K).map_err(|e| mk("topk_ids", format!("{e:?}")))?,
                topk_val: gpu.alloc::<f32>(ns * n * K).map_err(|e| mk("topk_val", format!("{e:?}")))?,
                topk_lse: gpu.alloc::<f32>(ns * n).map_err(|e| mk("topk_lse", format!("{e:?}")))?,
                cand_dev: gpu.alloc::<i32>(ns * n * K).map_err(|e| mk("cand", format!("{e:?}")))?,
                idx_dev: gpu.alloc::<i32>(ns * n * K).map_err(|e| mk("idx", format!("{e:?}")))?,
                lp_lse: gpu.alloc::<f32>(ns * MAX_ROWS).map_err(|e| mk("lp_lse", format!("{e:?}")))?,
                lp_ids: gpu.alloc::<i32>(ns * MAX_ROWS * MAX_TOPK).map_err(|e| mk("lp_ids", format!("{e:?}")))?,
                lp_val: gpu.alloc::<f32>(ns * MAX_ROWS * MAX_TOPK).map_err(|e| mk("lp_val", format!("{e:?}")))?,
                batch: DSpineBatchScratch::alloc(rctx.draft, ns, gpu)?,
                head_ri_checked: false,
            })
        }

        /// Sessions this scratch was sized for.
        pub fn n_slots(&self) -> usize {
            self.n_slots
        }

        /// D2H of the first `rows` rows of the draft top-16 logits (`[rows, 16]`, row `g` = draft
        /// position `g` of session block 0 after an S2 step): diagnostic readback of the V04 S2 report.
        pub fn read_topk_val(&self, rows: usize) -> Result<Vec<f32>> {
            let mut v = vec![0f32; rows * K];
            self.topk_val.copy_to_host(&mut v).map_err(|e| anyhow!("topk_val d2h: {e:?}"))?;
            Ok(v)
        }
    }

    /// What one verify step emits.
    pub struct DSpineEmit {
        /// New tokens of this round after the stop / max cut (anchor excluded).
        pub tokens: Vec<u32>,
        /// One entry per token when `slot.want_logprobs`, else empty.
        pub logprobs: Vec<TokenLogprobs>,
        pub done: bool,
        pub finish: Option<DSpineFinish>,
    }

    /// Draft step: anchor + masks -> forward -> head logits -> top-16 -> refinement -> 15 ids.
    /// `thc` is the windowed BF16 tap buffer (not-yet-ingested rows at local row 0).
    #[allow(clippy::too_many_arguments)]
    pub fn dspine_draft_step(
        weights: &ModelWeights,
        rctx: &DSpineRoundCtx,
        thc: &DeviceBuffer<u16>,
        scratch: &DSpineScratch,
        ctx: &mut DFlashCtxCache,
        round: &mut DSpineRoundScratch,
        gpu: &GpuDevice,
        slot: &mut DSpineSlotState,
    ) -> Result<()> {
        use laiath_kernels::elementwise_q4_0;
        if slot.phase != DSpinePhase::ReadyToDraft {
            bail!("dspine draft step: slot phase {:?}", slot.phase);
        }
        let draft = rctx.draft;
        let cfg = &draft.config;
        let (t, hidden, vocab) = (rctx.block, rctx.hidden, rctx.vocab);
        let n = t - 1;
        let round_no = slot.rounds + 1;
        let ctx_len = slot.start;
        slot.ctx_len = ctx_len;
        slot.win_start = crate::model::drafts::dspine::dspine_win_start(ctx_len, cfg.sliding_window);
        let anchor_id = slot.output_ids[slot.start];

        // 1.+2. anchor embedding -> noise row 0, then the draft forward (ingests any
        // missing ctx rows from `thc` first). Span `dspine.draft_fwd` (C-SPAN).
        let out = {
            let _span = span_enter(DSPINE_SPAN_NAMES[0], || format!("round={round_no}"));
            scratch
                .accepted_id_dev
                .copy_from_host(&[anchor_id as i32])
                .map_err(|e| anyhow!("round {round_no}: anchor id h2d: {e:?}"))?;
            gather_embed_row(
                rctx.embd_dtype, weights.token_embd.as_ptr(), scratch.accepted_id_dev.as_ptr(),
                scratch.noise_f32.as_mut_ptr(), hidden as i32,
            )
            .map_err(|e| anyhow!("round {round_no}: anchor embed gather: {e:?}"))?;
            let out = dspine_forward(
                draft, &scratch.noise_f32, anchor_id, thc, t, ctx_len, ctx, round, gpu,
            )?;
            trace_sync();
            out
        };

        // 3.-4. draft logits of rows 1..t through the target head, device top-16, ids d2h.
        // Span `dspine.head_topk` (ends on the blocking `topk_ids` d2h).
        let head_span = span_enter(DSPINE_SPAN_NAMES[1], || format!("round={round_no}"));
        let rc = unsafe {
            crate::model::utils::quant_matvec_bf16in_kq_m(
                weights.output_dtype,
                &weights.output_kq_soa,
                out.normed.as_ptr().add(hidden),
                scratch.draft_logits.as_mut_ptr(),
                vocab as i32, hidden as i32, n as i32,
            )
        };
        if rc != 0 {
            bail!("round {round_no}: draft lm_head (quant_matvec_bf16in_kq_m) failed (rc={rc})");
        }

        // 4. device top-16 per row; ids sorted ascending by token id (KB candidate contract).
        let rc = unsafe {
            elementwise_q4_0::laiath_logprobs_topk_rows(
                scratch.draft_logits.as_ptr(), vocab as i32, 0, 0, K as i32,
                scratch.topk_lse.as_mut_ptr(), scratch.topk_ids.as_mut_ptr(),
                scratch.topk_val.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 {
            bail!("round {round_no}: device top-k (laiath_logprobs_topk_rows) failed (rc={rc})");
        }
        let mut ids_host = vec![0i32; n * K];
        scratch
            .topk_ids
            .copy_to_host(&mut ids_host)
            .map_err(|e| anyhow!("round {round_no}: topk_ids d2h: {e:?}"))?;
        if !scrub_bad_topk(&mut ids_host, n, K, vocab).is_empty() {
            tracing::warn!("DSPINE_DRAFT_REJECTED round={round_no} session=0 reason=topk_id_out_of_range");
        }
        drop(head_span);
        // Span `dspine.refine`: cand h2d through `dspine_chain` (ends on the blocking idx d2h).
        let _refine_span = span_enter(DSPINE_SPAN_NAMES[2], || format!("round={round_no}"));
        for row in ids_host.chunks_mut(K) {
            row.sort_unstable();
        }
        scratch
            .cand_dev
            .copy_from_host(&ids_host)
            .map_err(|e| anyhow!("round {round_no}: cand h2d: {e:?}"))?;

        // 5. KB refinement scores + per-sender argmax; host chain.
        let (ql, qh, sc, d) = q6k_head(weights)?;
        let rc = unsafe {
            kb::laiath_dspine_refine_idx(
                out.raw.as_ptr(), out.rms.as_ptr(), out.packed.as_ptr(), t as i32,
                scratch.cand_dev.as_ptr(), anchor_id as i32,
                ql, qh, sc, d,
                draft.output_norm.as_ptr(), rctx.tables.tg.as_ptr(), rctx.tables.tsv.as_ptr(),
                draft.gate_b.as_ptr(),
                hidden as i32, cfg.bridge_rank as i32, vocab as i32,
                scratch.idx_dev.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            bail!("round {round_no}: laiath_dspine_refine_idx failed (rc={rc})");
        }
        let mut idx_host = vec![0i32; n * K];
        scratch
            .idx_dev
            .copy_to_host(&mut idx_host)
            .map_err(|e| anyhow!("round {round_no}: idx d2h: {e:?}"))?;
        let cand: Vec<u32> = ids_host.iter().map(|&x| x as u32).collect();
        let chosen = kb::dspine_chain(&idx_host, &cand, K);
        drop(_refine_span);

        let mut block = vec![0u32; t];
        block[0] = anchor_id;
        block[1..].copy_from_slice(&chosen);
        slot.chosen = chosen;
        slot.block_ids_final = block;
        slot.phase = DSpinePhase::ReadyToVerify;
        Ok(())
    }

    /// Batched draft step (S3 C-BDRAFT, D14/D52): ONE `dspine_forward_batched` over the `n`
    /// co-batched sessions, ONE target-head GEMV over the `n*15` block rows (inside a
    /// `RowInvariantMultiM` scope, whole sessions per chunk), ONE device top-16, ONE KF refine
    /// call; then the host chain per session. All slices are index-aligned. `thcs[s]` is
    /// session s's windowed tap buffer (not-yet-ingested rows at local row 0).
    ///
    /// Per-session pieces (not launch-count constant, by design): the ctx ingest inside the
    /// forward (D51) and the anchor embed gather (the target embed gather kernels take one
    /// token id; no multi-row quantized gather exists).
    #[allow(clippy::too_many_arguments)]
    pub fn dspine_draft_step_batched(
        weights: &ModelWeights,
        rctx: &DSpineRoundCtx,
        thcs: &[&DeviceBuffer<u16>],
        scratch: &mut DSpineScratch,
        ctxs: &mut [&mut DFlashCtxCache],
        rounds: &mut [&mut DSpineRoundScratch],
        gpu: &GpuDevice,
        slots: &mut [&mut DSpineSlotState],
    ) -> Result<()> {
        use crate::model::utils::{quant_matvec_bf16in_kq_m, RowInvariantMultiM};
        use laiath_kernels::elementwise_q4_0;
        let n = slots.len();
        if n == 0 || n > scratch.n_slots {
            bail!("dspine batched draft step: n {n} outside 1..={} (scratch.n_slots)", scratch.n_slots);
        }
        if thcs.len() != n || ctxs.len() != n || rounds.len() != n {
            bail!(
                "dspine batched draft step: per-session slices disagree (slots {n}, thcs {}, ctxs {}, rounds {})",
                thcs.len(), ctxs.len(), rounds.len()
            );
        }
        for (i, slot) in slots.iter().enumerate() {
            if slot.phase != DSpinePhase::ReadyToDraft {
                bail!("dspine batched draft step: session {i} slot phase {:?}", slot.phase);
            }
        }
        let draft = rctx.draft;
        let cfg = &draft.config;
        let (t, hidden, vocab) = (rctx.block, rctx.hidden, rctx.vocab);
        let nd = t - 1;
        let rows = n * nd;
        let round_no = slots[0].rounds + 1;

        // Head GEMV shape guard, once: a declined grid arm falls to the balanced split whose
        // launch count grows with m (t41).
        if !scratch.head_ri_checked {
            use crate::model::weights::KQuantSoa;
            let soa_id = match &weights.output_kq_soa {
                Some(KQuantSoa::Q4K { .. }) => Some(12u32),
                Some(KQuantSoa::Q5K { .. }) => Some(13),
                Some(KQuantSoa::Q6K { .. }) => Some(14),
                _ => None,
            };
            if !ri_grid_shape_ok(weights.output_dtype, soa_id, hidden) {
                bail!(
                    "DSPINE_RI_PROJ_UNSUPPORTED proj=head layer=0 dtype={} ncols={hidden} soa={}",
                    weights.output_dtype,
                    soa_id.map(|v| v.to_string()).unwrap_or_else(|| "none".into())
                );
            }
            scratch.head_ri_checked = true;
        }

        let mut anchors: Vec<u32> = Vec::with_capacity(n);
        let mut ctx_lens: Vec<usize> = Vec::with_capacity(n);
        for slot in slots.iter_mut() {
            let ctx_len = slot.start;
            slot.ctx_len = ctx_len;
            slot.win_start = crate::model::drafts::dspine::dspine_win_start(ctx_len, cfg.sliding_window);
            anchors.push(slot.output_ids[slot.start]);
            ctx_lens.push(ctx_len);
        }

        // 1.+2. anchor embeddings -> row 0 of each session block, then the batched forward
        // (per-session ctx ingest first). Span `dspine.draft_fwd`.
        let out = {
            let _span = span_enter(DSPINE_SPAN_NAMES[0], || format!("round={round_no} n={n}"));
            let ids: Vec<i32> = anchors.iter().map(|&a| a as i32).collect();
            scratch
                .anchor_dev
                .copy_from_host(&ids)
                .map_err(|e| anyhow!("round {round_no}: anchor ids h2d: {e:?}"))?;
            for s in 0..n {
                gather_embed_row(
                    rctx.embd_dtype,
                    weights.token_embd.as_ptr(),
                    unsafe { scratch.anchor_dev.as_ptr().add(s) },
                    unsafe { scratch.noise_f32.as_mut_ptr().add(s * t * hidden) },
                    hidden as i32,
                )
                .map_err(|e| anyhow!("round {round_no}: session {s} anchor embed gather: {e:?}"))?;
            }
            let thc_refs: Vec<ThcRef> = thcs.iter().map(|b| ThcRef::Bf16(*b)).collect();
            let out = dspine_forward_batched(
                draft, &scratch.noise_f32, &anchors, &thc_refs, t, &ctx_lens, ctxs, rounds,
                &mut scratch.batch, gpu,
            )?;
            trace_sync();
            out
        };

        // 3.-4. compact the normed rows 1..16 of every session, ONE head GEMV over n*15 rows
        // (row-invariant scope, one launch for any n), ONE device top-16, cand ids d2h.
        let head_span = span_enter(DSPINE_SPAN_NAMES[1], || format!("round={round_no} n={n}"));
        let row_bytes = (nd * hidden * std::mem::size_of::<u16>()) as i64;
        for s in 0..n {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    scratch.head_in.as_mut_ptr().add(s * nd * hidden) as *mut u8,
                    out.normed.as_ptr().add((s * t + 1) * hidden) as *const u8,
                    row_bytes,
                )
            };
            if rc != 0 {
                bail!("round {round_no}: session {s} head input compaction d2d failed (rc={rc})");
            }
        }
        {
            // FIX16-K (C-RILIFT): ONE call for all n*15 rows (was chunks of
            // ROW_INVARIANT_MAX_M = 128 whole sessions); the RI grid arm has no
            // m bound, so the head launch count is constant in n.
            let _ri = RowInvariantMultiM::enter();
            let rc = unsafe {
                quant_matvec_bf16in_kq_m(
                    weights.output_dtype,
                    &weights.output_kq_soa,
                    scratch.head_in.as_ptr(),
                    scratch.draft_logits.as_mut_ptr(),
                    vocab as i32, hidden as i32, rows as i32,
                )
            };
            if rc != 0 {
                bail!("round {round_no}: draft lm_head (ri grid, rows={rows}) failed (rc={rc})");
            }
        }
        let rc = unsafe {
            elementwise_q4_0::laiath_logprobs_topk_rows(
                scratch.draft_logits.as_ptr(), vocab as i32, 0, 0, K as i32,
                scratch.topk_lse.as_mut_ptr(), scratch.topk_ids.as_mut_ptr(),
                scratch.topk_val.as_mut_ptr(), rows as i32,
            )
        };
        if rc != 0 {
            bail!("round {round_no}: device top-k (laiath_logprobs_topk_rows) failed (rc={rc})");
        }
        let mut ids_host = vec![0i32; rows * K];
        scratch
            .topk_ids
            .copy_to_host(&mut ids_host)
            .map_err(|e| anyhow!("round {round_no}: topk_ids d2h: {e:?}"))?;
        for s in scrub_bad_topk(&mut ids_host, nd, K, vocab) {
            tracing::warn!("DSPINE_DRAFT_REJECTED round={round_no} session={s} reason=topk_id_out_of_range");
        }
        drop(head_span);

        // 5. KF refinement over the n*15 rows (cand compacted `[n*15,16]`, ascending per row),
        // then the host chain per session. Span `dspine.refine`.
        let _refine_span = span_enter(DSPINE_SPAN_NAMES[2], || format!("round={round_no} n={n}"));
        for row in ids_host.chunks_mut(K) {
            row.sort_unstable();
        }
        scratch
            .cand_dev
            .copy_from_host(&ids_host)
            .map_err(|e| anyhow!("round {round_no}: cand h2d: {e:?}"))?;
        let (ql, qh, sc, d) = q6k_head(weights)?;
        let rc = unsafe {
            kb::laiath_dspine_refine_idx_n(
                out.raw.as_ptr(), out.rms.as_ptr(), out.packed.as_ptr(), n as i32, t as i32,
                scratch.cand_dev.as_ptr(), scratch.anchor_dev.as_ptr(),
                ql, qh, sc, d,
                draft.output_norm.as_ptr(), rctx.tables.tg.as_ptr(), rctx.tables.tsv.as_ptr(),
                draft.gate_b.as_ptr(),
                hidden as i32, cfg.bridge_rank as i32, vocab as i32,
                scratch.idx_dev.as_mut_ptr(), std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            bail!("round {round_no}: laiath_dspine_refine_idx_n failed (rc={rc})");
        }
        let mut idx_host = vec![0i32; rows * K];
        scratch
            .idx_dev
            .copy_to_host(&mut idx_host)
            .map_err(|e| anyhow!("round {round_no}: idx d2h: {e:?}"))?;
        let cand: Vec<u32> = ids_host.iter().map(|&x| x as u32).collect();
        for (s, slot) in slots.iter_mut().enumerate() {
            let r = s * nd * K..(s + 1) * nd * K;
            let chosen = kb::dspine_chain(&idx_host[r.clone()], &cand[r], K);
            let mut block = vec![0u32; t];
            block[0] = anchors[s];
            block[1..].copy_from_slice(&chosen);
            slot.chosen = chosen;
            slot.block_ids_final = block;
            slot.phase = DSpinePhase::ReadyToVerify;
        }
        drop(_refine_span);
        Ok(())
    }

    /// Verify step: causal verify at `m`, accept, commit, rollback, ingest, cut, logprobs.
    #[allow(clippy::too_many_arguments)]
    pub fn dspine_verify_step(
        weights: &ModelWeights,
        rctx: &DSpineRoundCtx,
        thc: &DeviceBuffer<u16>,
        scratch: &DSpineScratch,
        session: &mut crate::cache::Session,
        gpu: &GpuDevice,
        gpu_cache: &mut GpuSessionCache,
        gdn_pool: &mut GdnPertokPool,
        ctx: &mut DFlashCtxCache,
        round: &mut DSpineRoundScratch,
        slot: &mut DSpineSlotState,
    ) -> Result<DSpineEmit> {
        use laiath_kernels::elementwise_q4_0;
        // N=1: the pool slot is written and read within this call on one in-order queue.
        const GDN_POOL_SLOT: usize = 0;
        if slot.phase != DSpinePhase::ReadyToVerify {
            bail!("dspine verify step: slot phase {:?}", slot.phase);
        }
        let draft = rctx.draft;
        let cfg = &draft.config;
        let vocab = rctx.vocab;
        let round_no = slot.rounds + 1;
        let remaining = slot.remaining();
        let m = dspine_round_width(rctx.width, remaining);
        if m < 1 || m > slot.block_ids_final.len() {
            bail!("round {round_no}: verify width {m} outside 1..={}", slot.block_ids_final.len());
        }
        let n_extract = cfg.target_layer_ids.len();
        if thc.len() < m * n_extract * rctx.hidden {
            bail!("round {round_no}: thc buffer holds {} elems, verify needs {}", thc.len(), m * n_extract * rctx.hidden);
        }

        // ---- verify at M = m ----
        let pos_start = session.pos;
        slot.pos_start = pos_start;
        if pos_start != slot.start {
            bail!("round {round_no}: session.pos {pos_start} != slot.start {}", slot.start);
        }
        // Span `dspine.verify` (C-SPAN): capacity check through the posterior length check;
        // ends on the host-returned posterior.
        let verify_span = span_enter(DSPINE_SPAN_NAMES[3], || format!("round={round_no} m={m}"));
        gpu_cache.ensure_paged_block_capacity_self(pos_start + m - 1)?;
        set_extract_layers_gpu_bf16(&cfg.target_layer_ids, thc.as_mut_ptr(), 0);
        // Byte equality with AR (D8): at m = 16 the wide m>15 DPAS GEMV arm moves every
        // verify row's logits; this scope keeps the row-invariant (m<=15, = decode) math.
        let row_invariant = crate::model::utils::RowInvariantMultiM::enter();
        let verify = crate::model::forward::qwen::verify::fast_batched_verify_qwen(
            weights, &slot.block_ids_final[..m], session, gpu, gpu_cache, gdn_pool, GDN_POOL_SLOT,
            rctx.eos_token_id, false, false,
        );
        drop(row_invariant);
        clear_extract_layers();
        let verify = verify?;
        let mut posterior = verify.next_tokens;
        if posterior.len() != m {
            bail!("round {round_no}: posterior has {} tokens, expected {m}", posterior.len());
        }
        drop(verify_span);
        // AR parity: the greedy AR decode (the path a spec request must equal) masks EOS
        // while fewer than `LAIATH_EOS_MASK_MIN_TOKENS` (default 4) tokens are generated.
        // The verify argmax is unmasked, so a masked row that picked EOS is re-picked
        // from its logits row with EOS excluded. m == 1 only when remaining == 0 (nothing
        // is kept) and that path does not fill `verify_logits_batch`, so it is skipped.
        let eos_mask_min = std::env::var("LAIATH_EOS_MASK_MIN_TOKENS")
            .ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(4);
        let generated = (slot.start + 1).saturating_sub(slot.prompt_len);
        let masked = dspine_eos_masked_rows(generated, eos_mask_min, m);
        let eos = rctx.eos_token_id;
        if m >= 2 {
            if let Some(last) = (0..masked).rev().find(|&j| posterior[j] == eos) {
                let logits = gpu_cache
                    .verify_logits_batch
                    .as_ref()
                    .ok_or_else(|| anyhow!("round {round_no}: verify_logits_batch missing after verify"))?;
                let mut rows = vec![0f32; (last + 1) * vocab];
                logits
                    .copy_to_host(&mut rows)
                    .map_err(|e| anyhow!("round {round_no}: eos-mask logits d2h: {e:?}"))?;
                for j in 0..=last {
                    if posterior[j] == eos {
                        posterior[j] = dspine_argmax_excluding(&rows[j * vocab..(j + 1) * vocab], eos);
                    }
                }
            }
        }

        // ---- accept: longest common prefix of chosen[..m-1] vs posterior[..m-1] ----
        let accept_len = dspine_accept(&slot.chosen[..m - 1], &posterior[..m - 1]);
        let mut run: Vec<u32> = slot.chosen[..accept_len].to_vec();
        run.push(posterior[accept_len]);
        let a = run.len();
        let (kept, stop_hit) = dspine_cut(&run, &slot.stop_token_ids, remaining);
        slot.record_round(accept_len);
        slot.cut = if kept < a { Some((kept, a)) } else { None };

        // ---- commit + rollback to accept_len (KV/GDN keep anchor + accepted drafts) ----
        let old_start = slot.start;
        slot.output_ids.truncate(old_start + 1);
        slot.output_ids.extend_from_slice(&run[..kept]);
        let rolled = gpu_cache.rollback_gdn_to_committed(gdn_pool, GDN_POOL_SLOT, session, pos_start, accept_len);
        if rolled == 0 {
            bail!("round {round_no}: GDN rollback unavailable (no bf16 shadows / pertok pool)");
        }
        let new_start = old_start + accept_len + 1;
        slot.start = new_start;

        let done = stop_hit || kept == remaining || kept < a;
        let finish = if stop_hit {
            Some(DSpineFinish::Stop)
        } else if done {
            Some(DSpineFinish::Length)
        } else {
            None
        };

        // ---- draft ctx: ingest only the accept+1 committed rows (F10) ----
        if !done {
            let _span = span_enter(DSPINE_SPAN_NAMES[4], || format!("round={round_no}"));
            dspine_ingest_ctx(draft, thc, new_start, ctx, round)?;
            trace_sync();
        }

        // ---- state check (C-ECHO DSPINE_STATE) ----
        if rctx.state_check {
            // KV length is `session.pos` in this engine; GDN committed position is
            // set by the same rollback (it returns 0 when nothing was restored).
            let ok = session.pos == new_start
                && rolled != 0
                && (done || ctx.valid_ctx_len() == new_start);
            slot.state_checked += 1;
            slot.state_ok &= ok;
        }

        // ---- logprobs rows of the emitted tokens from the verify logits (DA-10) ----
        let mut logprobs = Vec::new();
        if slot.want_logprobs && kept > 0 {
            // Always the full MAX_TOPK row so an exact top-1 tie cannot drop the emitted
            // token out of a short row; `top` is truncated to the requested top_k below.
            let k = MAX_TOPK;
            let logits = gpu_cache
                .verify_logits_batch
                .as_ref()
                .ok_or_else(|| anyhow!("round {round_no}: verify_logits_batch missing after verify"))?;
            // AR parity: rows that predict the first masked tokens exclude EOS from the
            // top-k and the logsumexp (AR fast logprobs path, `mask_eos`).
            let mk = masked.min(kept);
            for (r0, r1, mask) in [(0usize, mk, 1i32), (mk, kept, 0i32)] {
                if r1 <= r0 {
                    continue;
                }
                let rc = unsafe {
                    elementwise_q4_0::laiath_logprobs_topk_rows(
                        logits.as_ptr().add(r0 * vocab), vocab as i32,
                        if mask == 1 { rctx.eos_token_id as i32 } else { 0 }, mask, k as i32,
                        scratch.lp_lse.as_mut_ptr().add(r0), scratch.lp_ids.as_mut_ptr().add(r0 * k),
                        scratch.lp_val.as_mut_ptr().add(r0 * k), (r1 - r0) as i32,
                    )
                };
                if rc != 0 {
                    bail!("round {round_no}: logprobs top-k over verify logits failed (rc={rc})");
                }
            }
            let mut lse = vec![0f32; MAX_ROWS];
            let mut ids = vec![0i32; MAX_ROWS * MAX_TOPK];
            let mut vals = vec![0f32; MAX_ROWS * MAX_TOPK];
            scratch.lp_lse.copy_to_host(&mut lse).map_err(|e| anyhow!("lp lse d2h: {e:?}"))?;
            scratch.lp_ids.copy_to_host(&mut ids).map_err(|e| anyhow!("lp ids d2h: {e:?}"))?;
            scratch.lp_val.copy_to_host(&mut vals).map_err(|e| anyhow!("lp vals d2h: {e:?}"))?;
            // The kernel lays rows out with stride k (not MAX_TOPK).
            for j in 0..kept {
                let row_ids = &ids[j * k..(j + 1) * k];
                let row_vals = &vals[j * k..(j + 1) * k];
                let tok = run[j];
                let chosen_logit = row_ids
                    .iter()
                    .position(|&id| id as u32 == tok)
                    .map(|p| row_vals[p])
                    .ok_or_else(|| anyhow!("round {round_no}: emitted token {tok} not in verify top-{k} of row {j}"))?;
                let top_n = slot.top_k.min(k);
                logprobs.push(TokenLogprobs {
                    chosen_logprob: chosen_logit - lse[j],
                    top: row_ids
                        .iter()
                        .zip(row_vals)
                        .take(top_n)
                        .map(|(&id, &v)| (id as u32, v - lse[j]))
                        .collect(),
                });
            }
        }

        if laiath_diag::diag_env!("LAIATH_DSPINE_VERBOSE").ok().as_deref() == Some("1") {
            eprintln!(
                "[dspine] round {}: accept={accept_len}/{} m={m} ctx={} win_start={} anchor={} kept={kept}",
                slot.rounds, m - 1, slot.ctx_len, slot.win_start, slot.block_ids_final[0],
            );
        }

        if done {
            slot.phase = DSpinePhase::Done;
            slot.finish = finish;
        } else {
            slot.phase = DSpinePhase::ReadyToDraft;
        }
        Ok(DSpineEmit { tokens: run[..kept].to_vec(), logprobs, done, finish })
    }

    /// D2H of `dst.len()` elements starting at a device pointer (a `DeviceBuffer::copy_to_host`
    /// reads only from the start of the buffer).
    fn d2h_at<T: Copy>(dst: &mut [T], src: *const T, what: &str) -> Result<()> {
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                dst.as_mut_ptr() as *mut u8,
                src as *const u8,
                std::mem::size_of_val(dst) as i64,
            )
        };
        if rc != 0 {
            bail!("{what} d2h failed (rc={rc})");
        }
        Ok(())
    }

    /// Request state of a sampled session in a verify round; a greedy session passes none.
    pub struct DSpineSampling<'a> {
        pub params: laiath_sampling::SamplingParams,
        /// The request's own xorshift state (0 = unseeded, thread RNG).
        pub rng: &'a mut u64,
        /// Generated token ids so far: penalty history, and the position of the stop mask.
        pub history: &'a [u32],
        /// `Some(k)`: report the chosen logprob and the top `k` alternatives.
        pub logprobs: Option<usize>,
    }

    /// Fused verify step over `n` co-batched sessions (S3 C-BVERIFY / C-PADW, D15/D59): every
    /// session is verified at the common `M = rctx.width` through ONE
    /// `batched_verify_n_sessions_m_qwen` inside `RowInvariantMultiM::enter()` (GDN slots
    /// `0..n`, each session's taps at row 0 of its own `thc`), then the S2 per-session tail runs
    /// for each session i: EOS-mask re-pick from session i's logit rows, accept (limited to the
    /// S2 round's drafts, `dspine_padded_accept`), `dspine_cut` with its own `remaining`,
    /// commit, GDN rollback of slot i, ingest of its accept+1 rows, logprobs, state check.
    /// Session i, row j logits sit at element `(i*m + j)*vocab` of
    /// `gpu_caches[0].verify_logits_batch` (the verify result carries no logits).
    ///
    /// `sampling[i]` is `Some` for a sampled session: its own rows are copied to the host and
    /// `sampled_accept` gives the accept length, the tokens and the logprobs (the EOS re-pick,
    /// the argmax accept and the device logprobs are the greedy sessions' only).
    ///
    /// C-PADW headroom (RT-1) buffer list: the padded rows of a session reach position
    /// `pos_i + m - 1`. `ensure_paged_block_capacity_self` bails when that needs more blocks than
    /// the device block table `fa_block_tables_dev` holds
    /// (`ceil(max_context / page_size)`, `session_cache.rs:2197`, `:2225`, check at `:2830`),
    /// i.e. no headroom past `max_context` is allocated there (reported as contract-wrong).
    #[allow(clippy::too_many_arguments)]
    pub fn dspine_verify_step_batched(
        weights: &ModelWeights,
        rctx: &DSpineRoundCtx,
        thcs: &[&DeviceBuffer<u16>],
        scratch: &DSpineScratch,
        sessions: &mut [&mut crate::cache::Session],
        gpu: &GpuDevice,
        gpu_caches: &mut [&mut GpuSessionCache],
        gdn_pool: &mut GdnPertokPool,
        ctxs: &mut [&mut DFlashCtxCache],
        rounds: &mut [&mut DSpineRoundScratch],
        slots: &mut [&mut DSpineSlotState],
        sampling: &mut [Option<DSpineSampling<'_>>],
    ) -> Result<Vec<DSpineEmit>> {
        use crate::model::utils::RowInvariantMultiM;
        use laiath_kernels::elementwise_q4_0;
        let n = slots.len();
        if n == 0 || n > scratch.n_slots {
            bail!("dspine batched verify step: n {n} outside 1..={} (scratch.n_slots)", scratch.n_slots);
        }
        if thcs.len() != n || sessions.len() != n || gpu_caches.len() != n || ctxs.len() != n || rounds.len() != n
            || sampling.len() != n
        {
            bail!(
                "dspine batched verify step: per-session slices disagree (slots {n}, thcs {}, sessions {}, caches {}, ctxs {}, rounds {}, sampling {})",
                thcs.len(), sessions.len(), gpu_caches.len(), ctxs.len(), rounds.len(), sampling.len()
            );
        }
        let draft = rctx.draft;
        let cfg = &draft.config;
        let vocab = rctx.vocab;
        let m = rctx.width;
        let n_extract = cfg.target_layer_ids.len();
        for i in 0..n {
            let slot = &*slots[i];
            if slot.phase != DSpinePhase::ReadyToVerify {
                bail!("dspine batched verify step: session {i} slot phase {:?}", slot.phase);
            }
            if slot.block_ids_final.len() < m || slot.chosen.len() < m - 1 {
                bail!(
                    "dspine batched verify step: session {i} block holds {} ids, width {m}",
                    slot.block_ids_final.len()
                );
            }
            if thcs[i].len() < m * n_extract * rctx.hidden {
                bail!(
                    "dspine batched verify step: session {i} thc holds {} elems, verify needs {}",
                    thcs[i].len(), m * n_extract * rctx.hidden
                );
            }
            if sessions[i].pos != slot.start {
                bail!("dspine batched verify step: session {i} pos {} != slot.start {}", sessions[i].pos, slot.start);
            }
        }

        // ---- ONE fused verify at M = width over all sessions ----
        let verify_span = span_enter(DSPINE_SPAN_NAMES[3], || format!("n={n} m={m}"));
        let mut pos_starts: Vec<usize> = Vec::with_capacity(n);
        let mut tokens_per_session: Vec<Vec<u32>> = Vec::with_capacity(n);
        let mut targets: Vec<(*mut u16, usize)> = Vec::with_capacity(n);
        for i in 0..n {
            let pos_start = sessions[i].pos;
            slots[i].pos_start = pos_start;
            pos_starts.push(pos_start);
            gpu_caches[i].ensure_paged_block_capacity_padded_self(pos_start + m - 1)?;
            tokens_per_session.push(slots[i].block_ids_final[..m].to_vec());
            targets.push((thcs[i].as_mut_ptr(), 0));
        }
        set_extract_layers_gpu_bf16_batched(&cfg.target_layer_ids, &targets);
        let mask_eos_flags = vec![false; n];
        // Pool slot == position in this co-batch; written by the verify and read by the
        // rollback below in this one call on one in-order queue.
        let gdn_slots: Vec<usize> = (0..n).collect();
        let row_invariant = RowInvariantMultiM::enter();
        let verify = crate::model::forward::qwen::verify::batched_verify_n_sessions_m_qwen(
            weights, &tokens_per_session, sessions, gpu_caches, gpu, gdn_pool, &gdn_slots,
            rctx.eos_token_id, &mask_eos_flags, false,
        );
        drop(row_invariant);
        clear_extract_layers();
        let results = verify?;
        if results.len() != n {
            bail!("dspine batched verify step: {} results for {n} sessions", results.len());
        }
        drop(verify_span);

        let eos_mask_min = std::env::var("LAIATH_EOS_MASK_MIN_TOKENS")
            .ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(4);
        let eos = rctx.eos_token_id;
        let mut emits: Vec<DSpineEmit> = Vec::with_capacity(n);
        for i in 0..n {
            let slot = &mut *slots[i];
            let round_no = slot.rounds + 1;
            let remaining = slot.remaining();
            // Rows the S2 solo round would have verified: the padded rows past it are never kept.
            let m_s = dspine_round_width(m, remaining);
            let pos_start = pos_starts[i];
            let mut posterior = results[i].next_tokens.clone();
            if posterior.len() != m {
                bail!("round {round_no} (session {i}): posterior has {} tokens, expected {m}", posterior.len());
            }
            let row_base = i * m * vocab;
            let generated = (slot.start + 1).saturating_sub(slot.prompt_len);
            let masked = dspine_eos_masked_rows(generated, eos_mask_min, m_s);
            // Sampled session: draw row by row over its own `m_s` rows under the AR stop mask of
            // each position. The accept cap of this path is `m_s - 1`, so all `m_s` rows go in.
            let sampled = match sampling[i].as_mut() {
                None => None,
                Some(req) => {
                    let mut rows = Vec::new();
                    crate::spec_decode::verify_rows::verify_rows_to_host(
                        &*gpu_caches[0], i * m, m_s, vocab, &mut rows,
                    )?;
                    let arch = weights.config.arch_tag();
                    let history = req.history;
                    let stops = &slot.stop_token_ids;
                    Some(laiath_sampling::sampled_accept(
                        &mut rows, vocab, &slot.chosen[..m_s - 1], &req.params, history, &mut *req.rng,
                        req.logprobs,
                        &mut |j, row| {
                            let ids = crate::model::eos_mask::masked_stop_ids(
                                &arch, &weights.model_name, history.len() + j, eos, stops,
                            );
                            crate::model::eos_mask::apply_stop_mask(row, &ids);
                        },
                    ))
                }
            };
            if sampled.is_none() && m_s >= 2 {
                if let Some(last) = (0..masked).rev().find(|&j| posterior[j] == eos) {
                    let logits = gpu_caches[0]
                        .verify_logits_batch
                        .as_ref()
                        .ok_or_else(|| anyhow!("round {round_no}: verify_logits_batch missing after verify"))?;
                    let mut rows = vec![0f32; (last + 1) * vocab];
                    d2h_at(&mut rows, unsafe { logits.as_ptr().add(row_base) }, "eos-mask logits")?;
                    for j in 0..=last {
                        if posterior[j] == eos {
                            posterior[j] = dspine_argmax_excluding(&rows[j * vocab..(j + 1) * vocab], eos);
                        }
                    }
                }
            }

            // ---- accept / cut / commit / rollback ----
            let (accept_len, run) = match &sampled {
                None => dspine_padded_accept(&slot.chosen, &posterior, m, remaining),
                Some(s) => {
                    let Some((accept_len, _)) = s.accepted_bonus() else {
                        bail!("round {round_no} (session {i}): sampled accept drew no bonus token");
                    };
                    (accept_len, s.tokens[..=accept_len].to_vec())
                }
            };
            let a = run.len();
            let (kept, stop_hit) = dspine_cut(&run, &slot.stop_token_ids, remaining);
            slot.record_round(accept_len);
            slot.drafted += m_s - 1;
            slot.accepted += accept_len.min(kept);
            slot.cut = if kept < a { Some((kept, a)) } else { None };
            let old_start = slot.start;
            slot.output_ids.truncate(old_start + 1);
            slot.output_ids.extend_from_slice(&run[..kept]);
            let rolled = gpu_caches[i].rollback_gdn_to_committed(gdn_pool, i, &mut *sessions[i], pos_start, accept_len);
            if rolled == 0 {
                bail!("round {round_no} (session {i}): GDN rollback unavailable (no bf16 shadows / pertok pool)");
            }
            let new_start = old_start + accept_len + 1;
            slot.start = new_start;
            let done = stop_hit || kept == remaining || kept < a;
            let finish = if stop_hit {
                Some(DSpineFinish::Stop)
            } else if done {
                Some(DSpineFinish::Length)
            } else {
                None
            };

            // ---- draft ctx: ingest only the accept+1 committed rows ----
            if !done {
                let _span = span_enter(DSPINE_SPAN_NAMES[4], || format!("round={round_no} session={i}"));
                dspine_ingest_ctx(draft, thcs[i], new_start, &mut *ctxs[i], &mut *rounds[i])?;
                trace_sync();
            }

            // ---- state check (C-ECHO DSPINE_STATE) ----
            if rctx.state_check {
                let ok = sessions[i].pos == new_start
                    && rolled != 0
                    && (done || ctxs[i].valid_ctx_len() == new_start);
                slot.state_checked += 1;
                slot.state_ok &= ok;
            }

            // ---- logprobs rows of the emitted tokens from session i's verify rows ----
            let mut logprobs = Vec::new();
            if let Some(s) = sampled {
                // Already computed from the drawn rows (empty when not asked for).
                logprobs.extend(s.logprobs.into_iter().take(kept).map(|l| TokenLogprobs {
                    chosen_logprob: l.chosen_logprob,
                    top: l.top,
                }));
            } else if slot.want_logprobs && kept > 0 {
                let k = MAX_TOPK;
                let logits = gpu_caches[0]
                    .verify_logits_batch
                    .as_ref()
                    .ok_or_else(|| anyhow!("round {round_no}: verify_logits_batch missing after verify"))?;
                let lp_row = i * MAX_ROWS;
                let mk = masked.min(kept);
                for (r0, r1, mask) in [(0usize, mk, 1i32), (mk, kept, 0i32)] {
                    if r1 <= r0 {
                        continue;
                    }
                    let rc = unsafe {
                        elementwise_q4_0::laiath_logprobs_topk_rows(
                            logits.as_ptr().add(row_base + r0 * vocab), vocab as i32,
                            if mask == 1 { eos as i32 } else { 0 }, mask, k as i32,
                            scratch.lp_lse.as_mut_ptr().add(lp_row + r0),
                            scratch.lp_ids.as_mut_ptr().add((lp_row + r0) * k),
                            scratch.lp_val.as_mut_ptr().add((lp_row + r0) * k), (r1 - r0) as i32,
                        )
                    };
                    if rc != 0 {
                        bail!("round {round_no} (session {i}): logprobs top-k over verify logits failed (rc={rc})");
                    }
                }
                let mut lse = vec![0f32; MAX_ROWS];
                let mut ids = vec![0i32; MAX_ROWS * MAX_TOPK];
                let mut vals = vec![0f32; MAX_ROWS * MAX_TOPK];
                d2h_at(&mut lse, unsafe { scratch.lp_lse.as_ptr().add(lp_row) }, "lp lse")?;
                d2h_at(&mut ids, unsafe { scratch.lp_ids.as_ptr().add(lp_row * k) }, "lp ids")?;
                d2h_at(&mut vals, unsafe { scratch.lp_val.as_ptr().add(lp_row * k) }, "lp vals")?;
                for j in 0..kept {
                    let row_ids = &ids[j * k..(j + 1) * k];
                    let row_vals = &vals[j * k..(j + 1) * k];
                    let tok = run[j];
                    let chosen_logit = row_ids
                        .iter()
                        .position(|&id| id as u32 == tok)
                        .map(|p| row_vals[p])
                        .ok_or_else(|| anyhow!(
                            "round {round_no} (session {i}): emitted token {tok} not in verify top-{k} of row {j}"
                        ))?;
                    let top_n = slot.top_k.min(k);
                    logprobs.push(TokenLogprobs {
                        chosen_logprob: chosen_logit - lse[j],
                        top: row_ids
                            .iter()
                            .zip(row_vals)
                            .take(top_n)
                            .map(|(&id, &v)| (id as u32, v - lse[j]))
                            .collect(),
                    });
                }
            }

            if laiath_diag::diag_env!("LAIATH_DSPINE_VERBOSE").ok().as_deref() == Some("1") {
                eprintln!(
                    "[dspine] (n={n}) round {}: session={i} accept={accept_len}/{} m={m} ctx={} win_start={} anchor={} kept={kept}",
                    slot.rounds, m - 1, slot.ctx_len, slot.win_start, slot.block_ids_final[0],
                );
            }

            if done {
                slot.phase = DSpinePhase::Done;
                slot.finish = finish;
            } else {
                slot.phase = DSpinePhase::ReadyToDraft;
            }
            emits.push(DSpineEmit { tokens: run[..kept].to_vec(), logprobs, done, finish });
        }
        Ok(emits)
    }
}

#[cfg(feature = "sycl")]
pub use gpu_round::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn scrub_bad_topk_rows() {
        let (k, vocab) = (16usize, 100usize);
        let mut ids: Vec<i32> = (0..2 * 3 * k).map(|i| (i % 90) as i32).collect();
        let s0 = ids[..3 * k].to_vec();
        ids[3 * k + 2 * k] = -1;
        ids[3 * k + 2 * k + 1] = 100;
        assert_eq!(scrub_bad_topk(&mut ids, 3, k, vocab), vec![1]);
        assert_eq!(&ids[..3 * k], &s0[..]);
        for row in ids[3 * k..].chunks(k) {
            assert_eq!(row, (0..k as i32).collect::<Vec<_>>().as_slice());
        }
        let mut ok: Vec<i32> = (0..100).collect();
        let before = ok.clone();
        assert_eq!(scrub_bad_topk(&mut ok, 1, 50, vocab), Vec::<usize>::new());
        assert_eq!(ok, before);
        let mut one = vec![i32::MIN; k];
        assert_eq!(scrub_bad_topk(&mut one, 1, k, vocab), vec![0]);
        assert_eq!(one, (0..k as i32).collect::<Vec<_>>());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_span_names() {
        let expect = [
            "dspine.draft_fwd", "dspine.head_topk", "dspine.refine",
            "dspine.verify", "dspine.ingest_round", "dspine.ingest_chunk",
        ];
        assert_eq!(DSPINE_SPAN_NAMES, expect);
        for n in DSPINE_SPAN_NAMES {
            assert!(n.starts_with("dspine."), "{n}");
            assert!(
                !n.is_empty() && n.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'.'),
                "{n}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn dspine_spans_inert_trace_off() {
        assert!(!laiath_kernels::trace::enabled(), "run with LAIATH_TRACE_KERNELS unset or 0");
        let d0 = laiath_kernels::trace::depth();
        for name in DSPINE_SPAN_NAMES {
            {
                let _span = span_enter(name, || panic!("args built with tracing off"));
                assert_eq!(laiath_kernels::trace::depth(), d0, "{name}");
            }
            assert_eq!(laiath_kernels::trace::depth(), d0, "{name} after drop");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn finalize_rows() {
        let mk = |cut: Option<(usize, usize)>, finish: Option<DSpineFinish>| {
            let mut s = DSpineSlotState::new(vec![1, 2, 3], 2, 64, vec![99], false, 0);
            // rounds with accept 0, 1, 3 (acceptance lengths 1, 2, 4).
            for a in [0usize, 1, 3] {
                s.record_round(a);
            }
            s.cut = cut;
            s.finish = finish;
            s.ctx_len = 40;
            s.win_start = 7;
            s.finalize()
        };
        let f = mk(Some((2, 4)), Some(DSpineFinish::Stop));
        assert_eq!(f.rounds, 3);
        assert_eq!(f.acceptance_lengths, vec![1, 2, 4]);
        assert!((f.mean_accept - 7.0 / 3.0).abs() < 1e-12);
        assert!((f.p[0] - 2.0 / 3.0).abs() < 1e-12); // position 1 accepted in rounds 2, 3
        assert!((f.p[1] - 1.0 / 3.0).abs() < 1e-12); // position 2 only in round 3
        assert!((f.p[2] - 1.0 / 3.0).abs() < 1e-12);
        assert!(f.p[3..].iter().all(|&x| x == 0.0));
        assert_eq!(f.cut, Some((2, 4)));
        assert_eq!(f.finish, DSpineFinish::Stop);
        assert_eq!((f.ctx_len, f.win_start), (40, 7));

        let g = mk(None, Some(DSpineFinish::Length));
        assert_eq!(g.cut, None);
        assert_eq!(g.finish.as_str(), "length");
        // No rounds: zeros, finish defaults to cancelled.
        let z = DSpineSlotState::new(vec![5], 0, 8, vec![], false, 0).finalize();
        assert_eq!(z.rounds, 0);
        assert_eq!(z.mean_accept, 0.0);
        assert!(z.p.iter().all(|&x| x == 0.0));
        assert_eq!(z.finish, DSpineFinish::Cancelled);
        // remaining: prompt 2 + max 64, anchor index 2 -> 63 left.
        assert_eq!(DSpineSlotState::new(vec![1, 2, 3], 2, 64, vec![], false, 0).remaining(), 63);
    }

    /// U2 (S3 C-PADW, DA-1): the co-batch group is every ready slot, whatever its `remaining`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn cobatch_group_rows() {
        assert_eq!(dspine_cobatch_group(&[]), Vec::<usize>::new());
        assert_eq!(dspine_cobatch_group(&[false, false]), Vec::<usize>::new());
        assert_eq!(dspine_cobatch_group(&[true, false, true, true]), vec![0, 2, 3]);
        // Ragged remaining (1, 15, 16, 200 tokens left): one group of all four.
        let slots: Vec<DSpineSlotState> = [2usize, 16, 17, 201]
            .iter()
            .map(|&max_new| DSpineSlotState::new(vec![1, 2, 3], 2, max_new, vec![], false, 0))
            .collect();
        let rem: Vec<usize> = slots.iter().map(|s| s.remaining()).collect();
        assert_eq!(rem, vec![1, 15, 16, 200]);
        let ready: Vec<bool> = slots.iter().map(|s| s.phase != DSpinePhase::Done).collect();
        let group = dspine_cobatch_group(&ready);
        assert_eq!(group, vec![0, 1, 2, 3]);
        // Positive control: a grouping split by `remaining >= width` (the rejected design)
        // differs from the group, so the assertion above distinguishes it.
        let split: Vec<usize> = (0..4).filter(|&i| rem[i] >= 16).collect();
        assert_ne!(split, group);
    }

    /// U1 (S3 C-PADW): verify at the padded width keeps `min(accept + 1, remaining)` tokens and
    /// the same stop cut per session as the S2 `dspine_round_width` path, for every remaining
    /// 0..=16 and the context-boundary rows (RT-1).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn padded_width_cut_rows() {
        use crate::spec_decode::dspine_ref::{dspine_accept, dspine_cut, dspine_round_width};
        let width = 16usize;
        let chosen: Vec<u32> = (100..100 + 15).collect();
        let max_ctx = 1000usize;
        let mut clamp_exercised = false;
        for remaining in 0..=16usize {
            for accept_target in [0usize, 3, 14, 15] {
                // posterior agrees with the draft up to `accept_target`, then differs; the
                // padded rows past the S2 width carry values that would extend the accept.
                let mut posterior: Vec<u32> = chosen.clone();
                posterior.push(900);
                if accept_target < 15 {
                    posterior[accept_target] = 800 + accept_target as u32;
                }
                for stops in [vec![], vec![chosen[1]], vec![posterior[accept_target]]] {
                    // S2 path: width = round_width, accept over its own m - 1 drafts.
                    let m_s = dspine_round_width(width, remaining);
                    let acc_s = dspine_accept(&chosen[..m_s - 1], &posterior[..m_s - 1]);
                    let mut run_s = chosen[..acc_s].to_vec();
                    run_s.push(posterior[acc_s]);
                    let cut_s = dspine_cut(&run_s, &stops, remaining);
                    // Padded path.
                    let (acc_p, run_p) = dspine_padded_accept(&chosen, &posterior, width, remaining);
                    let cut_p = dspine_cut(&run_p, &stops, remaining);
                    assert_eq!(acc_p, acc_s, "remaining={remaining} accept_target={accept_target}");
                    assert_eq!(run_p, run_s, "remaining={remaining} accept_target={accept_target}");
                    assert_eq!(cut_p, cut_s, "remaining={remaining} accept_target={accept_target} stops={stops:?}");
                    assert!(cut_p.0 <= remaining);
                    if stops.is_empty() {
                        assert_eq!(cut_p.0, (acc_p + 1).min(remaining));
                    }
                    // Control: without the clamp the padded accept would run past the S2 width.
                    if dspine_accept(&chosen[..width - 1], &posterior[..width - 1]) != acc_s {
                        clamp_exercised = true;
                    }
                    // RT-1: session ends exactly at max_ctx; padded rows reach past it, kept ones do not.
                    let pos_start = max_ctx - 1 - remaining.min(max_ctx - 1);
                    if remaining < width - 1 {
                        assert!(pos_start + width - 1 > max_ctx - 1, "boundary precondition");
                    }
                    assert!(pos_start + cut_p.0 <= max_ctx - 1);
                }
            }
        }
        assert!(clamp_exercised, "no row distinguished the padded accept from the S2 accept");
    }
}
