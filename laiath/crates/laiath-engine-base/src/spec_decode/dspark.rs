// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpark speculative decode driver — production version.
//!
//! ADR-008 (`008-dspark-qwen38-27b-speculative-decoding.md` (removed))
//! §5.5. Structurally mirrors `spec_decode/dflash.rs`'s round layout
//! (build noise block -> draft forward -> target verify -> accept/reject
//! -> commit) but swaps the *target* side for the production GDN-hybrid
//! Qwen path (`prefill_with_cache_qwen` / `fast_batched_verify_qwen` /
//! `GpuSessionCache` / `GpuGdnCheckpoint`), while reusing the
//! target-agnostic draft forward (`dflash_forward`) and the DFlash weight
//! loader (`DFlashWeights`) unchanged. The correctness bar is equality with
//! what the target AR path would have produced: a greedy request accepts the
//! draft prefix that matches the verify argmax; a sampled request draws every
//! verify row as AR would (`DSparkSampling`).
//!
//! ## Draft KV "cache" (ADR §5.4) — implementation note / trade-off
//!
//! §5.4 describes a persistent, flat, per-layer draft K/V cache.
//! `dflash_forward` (`model/drafts/dflash.rs`) now HAS one (the "#83
//! family" perf follow-up): with `reuse_ctx=true` (this driver's only
//! caller passes `true`), it persists, per draft layer, the post-`k_norm`/
//! post-RoPE K and post-projection V in fixed-stride device buffers on
//! `DFlashCtxCache`, and each call only recomputes the row range newly
//! appended since the previous call (a `valid_ctx_len` watermark that only
//! ever advances — DSpark's `ctx_len` is strictly monotonic round to
//! round, so no rollback bookkeeping is needed for the cache itself).
//! `repeat_kv` and the attention step remain O(ctx) per call (they need
//! packed, non-strided K/V input) — a further incremental win there needs
//! a GQA-native/strided attention kernel and is `kernel-design-impl`-owned
//! future work, not implemented here.
//!
//! **Precondition, load-bearing**: `DFlashCtxCache` is engine-global and
//! reused across requests, but the cache's watermark is only valid for the
//! `target_hidden_cat` buffer it was built against (guarded by a pointer
//! compare, `dflash_forward` falls back to a full recompute on mismatch).
//! This driver calls `dflash_scratch.invalidate_ctx_cache()` once per
//! request, right before the round loop, to clear any stale cross-request
//! state. **This cache is NOT safe if DSpark is ever run with
//! `--max-concurrent > 1`** — interleaved requests sharing one
//! `DFlashCtxCache` would corrupt each other's cached rows, not merely race
//! on temporaries. DSpark is single-session-only today (see the call site
//! in `laiath-engine/src/state.rs`); revisit this precondition before ever
//! relaxing that.
//!
//! What this driver DOES implement, matching §5.4's actual invariants
//! (append-only, derived from tap hiddens not target KV, pointer-only
//! rollback, never in the paged pool / `Mtp*SideChannel`): a GPU-resident,
//! growing `[max_ctx, n_extract*hidden]` buffer (`thc_gpu`, allocated by
//! `alloc_thc_gpu` and owned by this driver's caller for the whole
//! `dspark_generate` call), written DIRECTLY by the target's multi-tap
//! `EXTRACT_LAYERS`/`EXTRACT_GPU_TARGET` capture hook
//! (`phase_state::capture_tap_gpu`) via device-to-device copy — no host
//! round trip. Each round's verify call captures all `width` rows starting
//! at the round's `start` position, but only the first `accept_len + 1` of
//! them are ever READ again: the next round's draft forward only reads
//! rows `0..new_start` (`new_start = start + accept_len + 1`), so the
//! rejected draft rows' tap hiddens, though physically written, are
//! provably dead — and get overwritten by the next round that reaches
//! that position anyway. That IS the "truncate the write head to
//! `ctx_start + a + 1`, no data movement" semantics from §5.4, just
//! enforced by the read-bound (`ctx_len`) rather than by only writing a
//! prefix. This mirrors `spec_decode/dflash.rs`'s existing (dense-target)
//! driver's append-only invariant, minus the host bounce.
//!
//! See `008-dspark-qwen38-27b-speculative-decoding.md` (removed) for
//! the full round-layout derivation and risk register (R1/R2/R5 in
//! particular — tap-index off-by-one, unscaled RoPE, missed GDN rollback).

#[cfg(feature = "sycl")]
use anyhow::{anyhow, bail, Result};

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

#[cfg(feature = "sycl")]
use laiath_sampling::{RowLogprobs, SamplingParams};

#[cfg(feature = "sycl")]
use crate::model::config::ModelArch;
#[cfg(feature = "sycl")]
use crate::model::drafts::dflash::{dflash_forward, DFlashCtxCache, DFlashRoundScratch};
#[cfg(feature = "sycl")]
use crate::model::forward::qwen::phase_state::{set_extract_layers_gpu, clear_extract_layers};
#[cfg(feature = "sycl")]
use crate::model::session_cache::GpuSessionCache;
#[cfg(feature = "sycl")]
use crate::model::gdn_pertok_pool::GdnPertokPool;
#[cfg(feature = "sycl")]
use crate::model::weights::ModelWeights;
#[cfg(feature = "sycl")]
use crate::model::weights_dflash::DFlashWeights;
#[cfg(feature = "sycl")]
use crate::model::eos_mask::apply_stop_mask;
#[cfg(feature = "sycl")]
use crate::spec_decode::verify_rows::{greedy_rows_logprobs, verify_rows_to_host};

/// DSpark radix draft seed (WP-DR3, C-DR-SEED). `Some` iff the radix predicate holds:
/// the ingest then runs in absolute-aligned slab mode (C-DR-ALIGN). A warm hit
/// (`snap_pos > 0`) also gathers draft rows `[0, snap_pos)` from the draft sub-pool
/// (`pool`, blocks `block_refs`) into the ctx cache; a cold run passes `snap_pos == 0`.
#[cfg(feature = "sycl")]
pub struct DraftSeed {
    pub snap_pos: usize,
    pub block_refs: Vec<u32>,
    /// Draft sub-pool backing (`EngineState.shared_mtp_kv_backing`); required iff `snap_pos > 0`.
    pub pool: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
}

// ---------------------------------------------------------------------------
// Config + result
// ---------------------------------------------------------------------------

/// Configuration for a single `dspark_generate` invocation.
///
/// `block_size` is the DRAFT count (ADR §5.6's `--dspark-block-size`,
/// up to 15) — NOT the total verify width. Verify width is
/// always `block_size + 1` (the anchor/bonus token + `block_size` drafts),
/// asserted `<= DSPARK_MAX_VERIFY_WIDTH` (16) at construction: DSpark's own
/// budget (plan.md §1.4), independent of MTP's `qwen_mtp_draft_size()` clamp.
#[cfg(feature = "sycl")]
#[derive(Clone, Debug)]
pub struct DSparkGenerateConfig {
    pub block_size: usize,
    pub max_new_tokens: usize,
    /// Mask-token id to splat into the (block_size) draft slots of each
    /// round's noise block. Taken from `DFlashWeights::mask_token_id`
    /// (the config-declared mask token id — a real, in-bounds, trained
    /// row of the target's embedding table; falls back to the target
    /// vocab size, a reserved row past the real vocab, only when the
    /// config doesn't declare one — see `weights_dflash.rs`'s loader).
    pub mask_token_id: u32,
    /// If set, cap session KV growth at this many positions. Defaults to
    /// `prompt_len + max_new_tokens + block_size + 1` when `None`.
    pub max_context: Option<usize>,
    /// EOS token id — passed straight through to `fast_batched_verify_qwen`'s
    /// `eos_id` argument (masked only when `mask_eos` below is set).
    pub eos_token_id: u32,
    /// Confidence-head survival threshold (`--dspark-confidence-threshold`).
    /// `None` (the default) disables confidence-based verify-width
    /// truncation entirely — `chosen_len` is always `block_size`, matching
    /// the reference implementation's own `spec_generate`, which never
    /// invokes the confidence head (see ADR-008 follow-up, issue #1247).
    /// Originally justified by comparing LAIATH's OWN measurements with
    /// truncation off (~1.94 tok/round) vs its confidence-on default
    /// (~1.70) at `--dspark-block-size 7` — that comparison correctly
    /// showed truncation-on was a net regression, but "~1.94" is NOT the
    /// real reference's number (a since-corrected mislabel, issue #1264):
    /// SGLang's actual reference implementation measures ~2.22-2.45
    /// tok/round on the same prompt depending on regime/block_size. The
    /// remaining gap between LAIATH and the true reference is root-caused
    /// in #1264 as target-quantization noise in the draft's input taps
    /// (smooth, depth-correlated degradation, not a driver bug) — the
    /// `None` default itself is still correct, only this number was wrong.
    ///
    /// `Some(threshold)` opts into the truncation heuristic: once the
    /// running `survival` product (cumulative product of per-step
    /// confidences, see the round loop) drops below `threshold` at step
    /// `k`, drafting stops including step `k` — i.e. `chosen_len` (drafted
    /// tokens actually sent to verify) is the number of steps whose
    /// survival was still `>= threshold`. Only consulted when the
    /// markov/confidence heads are resident (`draft.markov_w1.is_some()`);
    /// ignored on the fallback single-batched-argmax path. See this
    /// module's round loop for the `width >= 2` safety floor this
    /// interacts with.
    pub confidence_threshold: Option<f32>,
    /// Verify depth K: only the first K draft tokens (after the anchor) are
    /// verified (round width K+1) and the markov chain runs K steps. The draft
    /// forward still runs at `block_size` rows. Refused outside `1..=block_size`.
    pub verify_k: usize,
}

#[cfg(feature = "sycl")]
pub struct DSparkGenerateResult {
    /// Full output stream: prompt prefix followed by generated tokens.
    pub output_ids: Vec<u32>,
    /// Per-round count of accepted tokens (`accept_len + 1` each).
    pub acceptance_lengths: Vec<usize>,
    /// Per-round ACTUAL verify width used (`chosen_len + 1`) — varies
    /// round-to-round once the confidence-head dynamic-length control is
    /// active (always `block_size + 1` on the fallback path). Observability
    /// only, not a correctness gate.
    pub chosen_widths: Vec<usize>,
    pub rounds: usize,
    /// The stop id that ended generation (C-STOP), `None` on length cap or cancel.
    pub stopped_on: Option<u32>,
    /// `on_token` returned `false` (caller cancel).
    pub cancelled: bool,
}

/// Inputs of the AR stop mask, so a drawn or reported row is masked as AR masks its position.
#[cfg(feature = "sycl")]
pub struct DSparkStopMask {
    pub arch_tag: ModelArch,
    pub model_name: String,
    pub eos: u32,
    /// The tokenizer's extra stop ids.
    pub extra: Vec<u32>,
}

#[cfg(feature = "sycl")]
impl DSparkStopMask {
    /// The masked ids after `generated` tokens.
    pub fn ids(&self, generated: usize) -> Vec<u32> {
        crate::model::eos_mask::masked_stop_ids(&self.arch_tag, &self.model_name, generated, self.eos, &self.extra)
    }
}

/// Request state of a sampled or logprobs request. A greedy request without logprobs passes none.
#[cfg(feature = "sycl")]
pub struct DSparkSampling {
    /// `None` = greedy (the request is here for its logprobs).
    pub params: Option<SamplingParams>,
    /// Per-request xorshift state (0 = unseeded, thread RNG).
    pub rng: u64,
    /// `Some(k)`: report the chosen logprob and the top `k` alternatives.
    pub logprobs: Option<usize>,
    /// The entry of the prefill's first token, which the caller chose.
    pub first_logprobs: Option<RowLogprobs>,
    pub stop_mask: DSparkStopMask,
}

/// C-COMMIT: scan the tokens one round commits (accepted draft rows, then the
/// bonus/correction token; or the single prefill first token) in order.
/// Returns `(n_emit, stop_at)`: the count of tokens to emit, up to and
/// including the first stop id, and that stop id's index in `committed`.
/// The stop set is whatever `is_stop` says; no id list lives here.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn commit_round(
    committed: &[u32],
    is_stop: &dyn Fn(u32) -> bool,
) -> (usize, Option<usize>) {
    match committed.iter().position(|&t| is_stop(t)) {
        Some(i) => (i + 1, Some(i)),
        None => (committed.len(), None),
    }
}

// ---------------------------------------------------------------------------
// Per-call scratch — reused across every round
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
struct DSparkDriverScratch {
    /// `[max_ctx, n_extract * hidden]` F32 on GPU — target_hidden_cat.
    /// Pre-allocated by the caller (`alloc_thc_gpu`) BEFORE the cold
    /// prefill runs, because the prefill's own tap capture
    /// (`run_dspark_speculative_qwen` in `laiath-engine/src/state.rs`)
    /// writes directly into it via `set_extract_layers_gpu` — see the
    /// module doc above. Owned here (moved in) for the rest of the
    /// call's round loop.
    thc_gpu: DeviceBuffer<f32>,
    /// `[block_size, hidden]` F32 on GPU — the noise block's embedding.
    /// Row 0 (the last-committed/anchor token) is rewritten every round via
    /// a device-side dequant-gather (`laiath_dequant_gather_row_q4_k` et
    /// al., same kernel MTP's chained draft uses for its `prev_token_device`
    /// path). Rows `1..block_size` (the MASK slots) are written EXACTLY
    /// ONCE, at setup, from `mask_embed` below, and never touched again —
    /// the mask token id is a compile-time-known constant for the whole
    /// call, so there is nothing to refresh.
    noise_f32: DeviceBuffer<f32>,
    /// `[hidden]` F32 on GPU — the MASK token's embedding row, gathered
    /// ONCE at setup (device-side dequant-gather) and D2D-copied into
    /// `noise_f32`'s mask rows. No host round trip, no per-round re-gather.
    mask_embed: DeviceBuffer<f32>,
    /// `[1]` i32 on GPU — the last-committed/anchor token id for the
    /// CURRENT round, re-uploaded each round via a tiny (4-byte) H2D (the
    /// accept-length decision that produces this id is host-side — see
    /// `dspark_generate`'s round loop — so there is no way to avoid this
    /// single scalar upload without moving that decision on-device, which
    /// mirrors what MTP itself does NOT do either; negligible next to the
    /// full-embedding-vector H2D this replaces).
    accepted_id_dev: DeviceBuffer<i32>,
    /// `[block_size, hidden]` BF16 on GPU — last `block_size` rows of
    /// draft_hidden cast to BF16 for the target lm_head matmul.
    draft_hidden_bf16: DeviceBuffer<u16>,
    /// `[block_size, vocab]` F32 on GPU — draft_logits via target lm_head.
    draft_logits_gpu: DeviceBuffer<f32>,
    /// `[block_size]` i32 on GPU — batched on-device argmax output over
    /// `draft_logits_gpu`'s `block_size` rows (`laiath_argmax_f32_m`,
    /// same batched-argmax kernel `fast_batched_verify_qwen` uses for its
    /// own `M`-row posterior argmax). Replaces the old full `[block_size,
    /// vocab]` logits D2H + host `argmax_row` loop with one on-device
    /// argmax launch + a `block_size`-int D2H.
    draft_argmax_dev: DeviceBuffer<i32>,
    /// `[vocab]` F32 on GPU — per-step markov bias (`w2 @ w1[prev_id]`),
    /// reused across every sequential step of every round (overwritten each
    /// step, never read cross-step). Only allocated/used on the markov path
    /// (`draft.markov_w1.is_some()`); harmless unused alloc otherwise.
    markov_bias: DeviceBuffer<f32>,
    /// `[2]` F32 on GPU — confidence head's two dot-product halves
    /// (`raw_a` at index 0, `raw_b` at index 1), reused every step. Only
    /// used on the markov path.
    confidence_raw: DeviceBuffer<f32>,
    /// `[markov_rank]` BF16 on GPU — step k's `markov_w1[prev_id]` row,
    /// gathered ON-DEVICE (`laiath_gather_rows_bf16`) from step (k-1)'s
    /// argmax slot in `draft_argmax_dev`. This is what removes the per-step
    /// 4-byte argmax D2H: the row select used to be host pointer arithmetic
    /// (`markov_w1_ptr.add(prev_id * rank)`), which forced `prev_id` back to
    /// the host before the next step's matvec could be launched. Only used
    /// for steps `k >= 1`; step 0's `prev_id` is the round anchor
    /// (`output_ids[start]`), already host-known, so step 0 keeps the free
    /// host-pointer-arithmetic path and pays no gather.
    markov_w1_row: DeviceBuffer<u16>,
    /// Scratch for `laiath_markov_pruned_argmax` (WP-P16c); size is
    /// `laiath_markov_pruned_scratch_bytes(vocab, cap)`.
    markov_prune_scratch: DeviceBuffer<u8>,
}

/// Candidate cap for the pruned markov argmax (P16a table: 16384).
#[cfg(feature = "sycl")]
const MARKOV_PRUNE_CAP: i32 = 16384;

/// Allocate the `[max_ctx, n_extract*hidden]` F32 GPU buffer that backs
/// `target_hidden_cat` for a whole `dspark_generate` call. Callers MUST
/// allocate this and install it via `set_extract_layers_gpu` (with
/// `dst_row_start = 0`) around the initial cold-prefill call BEFORE
/// `dspark_generate` runs — the prefill's own tap capture writes the
/// prompt's rows directly into it (see the module doc above and
/// `laiath-engine/src/state.rs::run_dspark_speculative_qwen`). The
/// resulting buffer is then moved into `dspark_generate` unchanged.
#[cfg(feature = "sycl")]
pub fn alloc_thc_gpu(
    n_extract: usize,
    hidden: usize,
    max_ctx: usize,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<f32>> {
    let buf = gpu.alloc::<f32>(max_ctx * n_extract * hidden)
        .map_err(|e| anyhow!("dspark thc_gpu alloc: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dspark.thc_gpu_f32", bytes = buf.size_bytes(), device = "gpu");
    Ok(buf)
}

/// ADR-016 Change 1: BF16 sibling of `alloc_thc_gpu`, for DFlash2's
/// `target_hidden_cat` buffer — DFlash2 consumes `thc_gpu` as `ThcRef::Bf16`
/// directly (`model/drafts/dflash.rs`), skipping the old `tcat_bf16`
/// per-call F32→BF16 cast entirely. DSpark/DFlash1 keep the F32
/// `alloc_thc_gpu` above unchanged — byte-identical.
#[cfg(feature = "sycl")]
pub fn alloc_thc_gpu_bf16(
    n_extract: usize,
    hidden: usize,
    max_ctx: usize,
    gpu: &GpuDevice,
) -> Result<DeviceBuffer<u16>> {
    let buf = gpu.alloc::<u16>(max_ctx * n_extract * hidden)
        .map_err(|e| anyhow!("dflash2 thc_gpu (bf16) alloc: {e:?}"))?;
    crate::memtrace_alloc!(scope = "dspark.thc_gpu_bf16", bytes = buf.size_bytes(), device = "gpu");
    Ok(buf)
}

#[cfg(feature = "sycl")]
impl DSparkDriverScratch {
    fn alloc(
        thc_gpu: DeviceBuffer<f32>,
        block_size: usize,
        hidden: usize,
        vocab: usize,
        markov_rank: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let noise_f32 = gpu.alloc::<f32>(block_size.max(1) * hidden)
            .map_err(|e| anyhow!("dspark noise_f32 alloc: {e:?}"))?;
        let mask_embed = gpu.alloc::<f32>(hidden)
            .map_err(|e| anyhow!("dspark mask_embed alloc: {e:?}"))?;
        let accepted_id_dev = gpu.alloc::<i32>(1)
            .map_err(|e| anyhow!("dspark accepted_id_dev alloc: {e:?}"))?;
        let draft_hidden_bf16 = gpu.alloc::<u16>(block_size.max(1) * hidden)
            .map_err(|e| anyhow!("dspark draft_hidden_bf16 alloc: {e:?}"))?;
        let draft_logits_gpu = gpu.alloc::<f32>(block_size.max(1) * vocab)
            .map_err(|e| anyhow!("dspark draft_logits_gpu alloc: {e:?}"))?;
        let draft_argmax_dev = gpu.alloc::<i32>(block_size.max(1))
            .map_err(|e| anyhow!("dspark draft_argmax_dev alloc: {e:?}"))?;
        let markov_bias = gpu.alloc::<f32>(vocab)
            .map_err(|e| anyhow!("dspark markov_bias alloc: {e:?}"))?;
        let confidence_raw = gpu.alloc::<f32>(2)
            .map_err(|e| anyhow!("dspark confidence_raw alloc: {e:?}"))?;
        let markov_w1_row = gpu.alloc::<u16>(markov_rank.max(1))
            .map_err(|e| anyhow!("dspark markov_w1_row alloc: {e:?}"))?;
        let markov_prune_scratch = gpu.alloc::<u8>(
            laiath_kernels::elementwise_q4_0::laiath_markov_pruned_scratch_bytes(vocab as i32, MARKOV_PRUNE_CAP),
        ).map_err(|e| anyhow!("dspark markov_prune_scratch alloc: {e:?}"))?;

        // ADR-018 §7 (018-2 follow-up): DSparkDriverScratch is not reachable
        // from the DFlash2 driver path (`run_dflash2_speculative_qwen` never
        // calls `dspark_generate`), so this scope will read 0 in a DFlash2-only
        // measurement — instrumented anyway per the team-lead's request for
        // completeness/future DSpark measurements.
        let total_bytes = noise_f32.size_bytes() + mask_embed.size_bytes()
            + accepted_id_dev.size_bytes() + draft_hidden_bf16.size_bytes()
            + draft_logits_gpu.size_bytes() + draft_argmax_dev.size_bytes()
            + markov_bias.size_bytes() + confidence_raw.size_bytes()
            + markov_w1_row.size_bytes() + markov_prune_scratch.size_bytes();
        crate::memtrace_alloc!(scope = "dspark_scratch.driver", bytes = total_bytes, device = "gpu");

        Ok(Self {
            thc_gpu, noise_f32, mask_embed, accepted_id_dev,
            draft_hidden_bf16, draft_logits_gpu, draft_argmax_dev, markov_bias,
            confidence_raw, markov_w1_row, markov_prune_scratch,
        })
    }
}

/// Device-side dequant-gather dispatch for `token_embd.weight`, matching
/// the dtype switch MTP's chained draft uses
/// (`mtp_qwen.rs::mtp_draft_step_inner_opt`) for its own
/// `prev_token_device` path — same kernels, same dtype coverage
/// (Q4_0/Q8_0/Q4_K). `tok_ptr` is a device-resident `*const i32` holding
/// the token id to gather; `dst` receives the dequantized `[hidden]` F32
/// row. No host round trip.
#[cfg(feature = "sycl")]
fn gather_embed_row(
    embd_dtype: u32,
    token_embd_base: *const u8,
    tok_ptr: *const i32,
    dst: *mut f32,
    hidden: i32,
) -> Result<()> {
    use laiath_kernels::dequant_q4_0 as klr_dequant;
    let rc = unsafe {
        match embd_dtype {
            2 => klr_dequant::laiath_dequant_gather_row_q4_0(token_embd_base, tok_ptr, dst, hidden),
            8 => klr_dequant::laiath_dequant_gather_row_q8_0(token_embd_base, tok_ptr, dst, hidden),
            12 => klr_dequant::laiath_dequant_gather_row_q4_k(token_embd_base, tok_ptr, dst, hidden),
            _ => bail!("dspark: dequant_gather not implemented for token_embd dtype {embd_dtype}"),
        }
    };
    if rc != 0 {
        bail!("dspark: dequant_gather_row failed (dtype={embd_dtype}, rc={rc})");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// TEMP DEBUG INSTRUMENTATION - env-gated, added for model-match verification,
// safe to revert. Gated behind `LAIATH_DSPARK_HEAD_DUMP=<dir>` (unset => every
// helper below is a no-op and no code path changes). `LAIATH_DSPARK_HEAD_DUMP_ROUNDS`
// (default 2) caps how many rounds are dumped. Writes raw little-endian binary
// files (read with `np.fromfile(path, dtype=...)`) plus one JSON-ish meta line
// per step, so no new crate dependency and no npy writer is needed here.
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
fn head_dump_dir() -> Option<String> {
    laiath_diag::diag_env!("LAIATH_DSPARK_HEAD_DUMP").ok()
}

#[cfg(feature = "sycl")]
fn head_dump_max_rounds() -> usize {
    laiath_diag::diag_env!("LAIATH_DSPARK_HEAD_DUMP_ROUNDS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
}

#[cfg(feature = "sycl")]
fn head_dump_f32(dir: &str, name: &str, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let _ = std::fs::write(std::path::Path::new(dir).join(name), &bytes);
}

#[cfg(feature = "sycl")]
fn head_dump_u32(dir: &str, name: &str, data: &[u32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let _ = std::fs::write(std::path::Path::new(dir).join(name), &bytes);
}

#[cfg(feature = "sycl")]
fn head_dump_text(dir: &str, name: &str, text: &str) {
    let _ = std::fs::write(std::path::Path::new(dir).join(name), text.as_bytes());
}

// ---------------------------------------------------------------------------
// dspark_generate — the main driver
// ---------------------------------------------------------------------------

/// Run DSpark speculative generation for a single greedy prompt against
/// the production GDN-hybrid Qwen target. The caller owns the target
/// `Session` / `GpuSessionCache` (KV residence across calls) and the
/// `DFlashCtxCache`/`DFlashRoundScratch` (draft per-session/per-round
/// buffers, 018-3b Change C'-1 split). All are in/out-borrowed.
///
/// Preconditions: `session` must already be COLD-PREFILLED for
/// `prompt_ids` (via `prefill_with_cache_qwen` with
/// `set_extract_layers_gpu(&draft.target_layer_ids, thc_gpu.as_mut_ptr(), 0)`
/// active around the call, so the prompt's tap hiddens land directly in
/// `thc_gpu`'s rows `0..prompt_len` — see `alloc_thc_gpu`'s doc comment and
/// this module's header doc) — this driver owns only the ROUND LOOP, not
/// admission/prefill (that lives in the engine driver,
/// `laiath-engine/src/state.rs::run_dspark_speculative_qwen`, mirroring
/// how `run_mtp_speculative_qwen` owns admission for MTP). `thc_gpu` is
/// moved in and becomes this call's persistent `target_hidden_cat` buffer.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dspark_generate(
    weights: &ModelWeights,
    draft: &DFlashWeights,
    prompt_ids: &[u32],
    first_token: u32,
    thc_gpu: DeviceBuffer<f32>,
    cfg: &DSparkGenerateConfig,
    // C-STOP: the caller's shared stop predicate (tokenizer stop OR eos-like).
    is_stop: &dyn Fn(u32) -> bool,
    // C-EMIT: called once per committed token in order, with its logprob entry when asked for; `false` = cancel.
    on_token: &mut dyn FnMut(u32, Option<RowLogprobs>) -> bool,
    // Bonus hook (issue 387): called once per round on the bonus token only, when no stop ends the round at or
    // before it; the returned id replaces the bonus (emitted and next round's anchor). Identity = unchanged.
    bonus_hook: &mut dyn FnMut(u32) -> u32,
    // Thinking-budget close cap (issue 387, C5): read once per round after the verify; the accepted run is
    // clamped to it before the commit. `|| usize::MAX` = no clamp.
    accept_cap: &mut dyn FnMut() -> usize,
    session: &mut crate::cache::Session,
    gpu_cache: &mut GpuSessionCache,
    // ADR-018 Change B: DSpark's round loop is single-in-flight-verify
    // (one round at a time, one session) — always pool slot 0.
    gdn_pool: &mut GdnPertokPool,
    dflash_ctx: &mut DFlashCtxCache,
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
    // WP-DR3: `Some` iff the radix predicate holds (see `DraftSeed`); `None` = unchanged path.
    seed: Option<DraftSeed>,
    // `Some` for a sampled or logprobs request only; `None` = greedy without logprobs.
    mut sampling: Option<&mut DSparkSampling>,
) -> Result<DSparkGenerateResult> {
    const GDN_POOL_SLOT: usize = 0;
    use laiath_kernels::{elementwise, elementwise_q4_0};

    let block_size = cfg.block_size;
    if block_size < 1 {
        bail!("dspark block_size must be >= 1 (got {block_size})");
    }
    let width = block_size + 1; // anchor + block_size drafts
    if width > crate::model::config::DSPARK_MAX_VERIFY_WIDTH {
        bail!(
            "dspark verify width {width} (block_size {block_size} + 1) exceeds the \
             DSpark verify-width budget of {} (plan.md §1.4) — \
             refusing rather than silently truncating (ADR-008 §5.5)",
            crate::model::config::DSPARK_MAX_VERIFY_WIDTH
        );
    }

    let hidden = weights.hidden_size;
    let vocab = weights.vocab_size;
    let prompt_len = prompt_ids.len();
    let target_layers: Vec<usize> = draft.target_layer_ids.clone();
    let n_extract = target_layers.len();
    let max_ctx = cfg.max_context.unwrap_or(prompt_len + cfg.max_new_tokens + width);
    debug_assert_eq!(
        thc_gpu.len(), max_ctx * n_extract * hidden,
        "dspark: thc_gpu was sized for a different max_ctx than this call's cfg implies \
         (alloc_thc_gpu and dspark_generate must agree — pass cfg.max_context explicitly)",
    );

    let scratch = DSparkDriverScratch::alloc(
        thc_gpu, block_size, hidden, vocab, draft.markov_rank, gpu,
    )?;

    // WP-DR3 (C-DR-SEED, C-DR-ALIGN, DA-DR4): the identity is taken from the buffer's
    // device pointer inside the scratch, after the move. Radix on -> aligned slabs; a
    // warm hit additionally seeds ctx rows [0, snap_pos) from the draft sub-pool.
    let radix_on = seed.is_some();
    dflash_ctx.set_aligned_slabs(radix_on);
    let mut seeded = false;
    if let Some(sd) = seed.as_ref() {
        if sd.snap_pos > 0 {
            let pool = sd.pool.as_ref().ok_or_else(|| anyhow!("draft seed: snap_pos>0 without a draft pool"))?;
            let (n_kv, hd) = (draft.config.n_kv_heads, draft.config.head_dim);
            dflash_ctx.seed_from_pool(
                &|l| pool.k_ptr(l),
                &|l| pool.v_ptr(l),
                &sd.block_refs,
                pool.page_size,
                n_kv,
                hd,
                sd.snap_pos,
                scratch.thc_gpu.as_ptr() as *const u8,
                gpu,
            )?;
            seeded = true;
        }
    }

    // target_hidden_cat's prompt rows (0..prompt_len) are already resident
    // in `scratch.thc_gpu` — the caller's cold-prefill call wrote them
    // directly via `set_extract_layers_gpu` (see this fn's doc comment
    // above and the module header doc). No host buffer, no H2D here.

    // ---- ONE-TIME setup: MASK-token embedding, device-resident, gathered
    //      exactly once for the whole call (ADR-008 driver-side data-path
    //      optimization — mirrors MTP's `prev_token_device` chained-draft
    //      gather, `mtp_qwen.rs::mtp_draft_step_inner_opt`). ----
    //
    // `cfg.mask_token_id` is `DFlashWeights::mask_token_id`, which now
    // prefers the config-declared value (`dspark_config.json`'s
    // `dflash_config.mask_token_id` / the GGUF's `dspark.mask_token_id`
    // KV — 248077 for the DSpark Qwen3.8-27B pairing) — a REAL, in-bounds,
    // trained row of the target's `token_embd.weight` tensor. The
    // `id >= vocab` branch below is only a defensive fallback for a
    // hypothetical future DFlash-family config that doesn't declare a mask
    // token id and falls back to `DFlashWeights::mask_token_id`'s old
    // `target_vocab_size` (one-past-the-end) sentinel; that (never
    // exercised by the current config) path keeps a tiny one-time host
    // zero-fill since there's no device-side memset kernel to reuse.
    let embd_dtype = crate::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    if (cfg.mask_token_id as usize) < vocab {
        let mask_id_host = [cfg.mask_token_id as i32];
        scratch.accepted_id_dev.copy_from_host(&mask_id_host)
            .map_err(|e| anyhow!("dspark mask id upload: {e:?}"))?;
        gather_embed_row(
            embd_dtype, weights.token_embd.as_ptr(), scratch.accepted_id_dev.as_ptr(),
            scratch.mask_embed.as_mut_ptr(), hidden as i32,
        )?;
    } else {
        let zero_row = vec![0f32; hidden];
        scratch.mask_embed.copy_from_host(&zero_row)
            .map_err(|e| anyhow!("dspark mask_embed zero-fill: {e:?}"))?;
    }
    // Fan the mask embedding out to `noise_f32`'s rows `1..block_size` ONCE
    // — those rows are never written again (only row 0, the anchor, is
    // rewritten every round below).
    for row in 1..block_size {
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                scratch.noise_f32.as_mut_ptr().add(row * hidden) as *mut u8,
                scratch.mask_embed.as_ptr() as *const u8,
                (hidden * std::mem::size_of::<f32>()) as i64,
            )
        };
        if rc != 0 { bail!("dspark: mask_embed D2D fan-out to noise row {row} failed (rc={rc})"); }
    }

    let mut output_ids: Vec<u32> = prompt_ids.to_vec();
    output_ids.push(first_token);
    let mut start = prompt_len;
    let mut acceptance_lengths: Vec<usize> = Vec::new();
    let mut chosen_widths: Vec<usize> = Vec::new();
    let (mut gdn_swaps, mut gdn_replays, mut gdn_fallbacks) = (0usize, 0usize, 0usize);
    let max_length = (prompt_len + cfg.max_new_tokens).min(max_ctx - width);
    let mut stop_hit: Option<usize> = None;
    let mut stopped_on: Option<u32> = None;
    let mut cancelled = false;
    // Generated tokens handed to the caller so far (cancel truncation point).
    let mut emitted = 0usize;
    let mut rounds = 0usize;
    let gdn_replay_enabled = std::env::var("LAIATH_DSPARK_GDN_REPLAY").ok().as_deref() != Some("0");
    let verify_k = cfg.verify_k;
    if verify_k == 0 || verify_k > block_size {
        bail!("dspark: verify_k={verify_k} must be in 1..=block_size ({block_size})");
    }

    eprintln!(
        "[dspark] start: prompt_len={prompt_len} block_size={block_size} verify_k={verify_k} width={width} \
         first_token={first_token} max_length={max_length} mask_token_id={}",
        cfg.mask_token_id,
    );

    // C-COMMIT: the prefill's first token goes through the same helper before round 1.
    {
        let (_, stop_at) = commit_round(&[first_token], is_stop);
        emitted = 1;
        let first_lp = sampling.as_deref_mut().and_then(|s| s.first_logprobs.take());
        if !on_token(first_token, first_lp) {
            cancelled = true;
        }
        if stop_at.is_some() {
            eprintln!("[dspark] stop round=0 idx=0 kind=first id={first_token}");
            stop_hit = Some(prompt_len);
            stopped_on = Some(first_token);
        }
    }

    // WP6 route capture: opt-in `LAIATH_ROUTE_CAPTURE_DUMP=<file>` (default unset = no
    // buffering, no file). One sequence marker per call; every verify round flushes only the
    // committed rows `0..=accept_len` (accepted rows plus the bonus row). Capture is async D2D
    // copies only and changes no logits. MiniCPM5 layout only (28 layers).
    struct RowsGuard;
    impl Drop for RowsGuard {
        fn drop(&mut self) {
            crate::model::forward::qwen::router_capture::disable_rows();
        }
    }
    let mut _rows_guard = None;
    if crate::model::forward::qwen::router_capture::dump_path().is_some() {
        use crate::model::forward::qwen::router_capture as rc;
        if weights.n_experts == 0 || !rc::dump_layout_matches(weights.n_layers, weights.hidden_size, weights.n_experts_used) {
            eprintln!(
                "[route-capture] skipped: model has n_layers={} n_embd={} n_expert_used={}, dump layout needs {}/{}/{}",
                weights.n_layers, weights.hidden_size, weights.n_experts_used,
                rc::DUMP_LAYERS, rc::DUMP_EMBD, rc::DUMP_K
            );
        } else {
            rc::enable_rows(gpu, width)?;
            rc::dump_begin_sequence()?;
            _rows_guard = Some(RowsGuard);
        }
    }

    // TEMP DEBUG INSTRUMENTATION - env-gated, safe to revert.
    let hd_dir = head_dump_dir();
    let hd_max_rounds = head_dump_max_rounds();
    if let Some(ref d) = hd_dir {
        let _ = std::fs::create_dir_all(d);
        head_dump_u32(d, "prompt_ids.bin", prompt_ids);
        head_dump_text(d, "run_meta.txt", &format!(
            "prompt_len={prompt_len}\nblock_size={block_size}\nwidth={width}\n\
             first_token={first_token}\nmask_token_id={}\nhidden={hidden}\nvocab={vocab}\n\
             markov_rank={}\nconfidence_bias={:.8e}\ntarget_layer_ids={:?}\n\
             confidence_threshold={:?}\n",
            cfg.mask_token_id, draft.markov_rank, draft.confidence_bias,
            target_layers, cfg.confidence_threshold,
        ));
    }

    // `dflash_scratch` is engine-global and reused across requests, but its
    // incremental context cache (`reuse_ctx=true` above) is only valid
    // within THIS request's `thc_gpu` lifetime -- clear any stale watermark
    // left over from a prior request before the round loop can populate it
    // fresh (see `dflash.rs`'s `invalidate_ctx_cache` doc).
    if !seeded {
        dflash_ctx.invalidate_ctx_cache();
    }

    // Host source for the per-round async anchor-id H2D; must outlive the copy.
    let mut anchor_id_host = [0i32; 1];
    // Host copy of the verify rows of a sampled round.
    let mut rows_host: Vec<f32> = Vec::new();

    while start < max_length && stop_hit.is_none() && !cancelled {
        rounds += 1;
        // Draft context = target hiddens for positions 0..start-1 ONLY.
        //
        // This mirrors `dflash.py::spec_generate`'s draft KV bookkeeping
        // exactly: it calls `past_key_values_draft.crop(start)` at the top
        // of each round, so the draft's context holds positions
        // `0..start-1`, and the `block_size` noise rows then occupy real
        // positions `start..start+block_size-1` (their RoPE offset inside
        // `dflash_forward` is `pos_offset = ctx_len`). The token at
        // position `start` enters the draft as noise ROW 0 (the anchor
        // embedding), NOT as a context row — including its tap hidden here
        // as well would both double-count it and shift every noise row's
        // RoPE position one slot too far.
        let ctx_len = start; // thc rows = positions 0..start-1

        // ---- 1+2. Noise block row 0 (anchor = last-committed token):
        //          upload just the ONE token id (4-byte H2D — the
        //          accept-length decision that produces it is host-side,
        //          see step 7 below; MTP doesn't move that decision
        //          on-device either) and gather its embedding directly on
        //          GPU via the same device-side dequant-gather kernel
        //          MTP's chained draft uses (`gather_embed_row` above).
        //          Rows `1..block_size` (MASK) were written ONCE at setup
        //          (see above) and are not touched here — `block_size`
        //          rows total, NOT `width`: the reference embeds
        //          `block_output_ids[:, :block_size]` and drops the final
        //          mask slot. Draft output row `j` (whose own input sits
        //          at position `start + j`) predicts position
        //          `start + j + 1`, so `block_size` rows cover exactly the
        //          `block_size` draft slots. `output_ids[start]` is always
        //          a real, already-produced token (prompt or prior-round
        //          argmax output), so always `< vocab` — no fallback
        //          needed here (unlike the mask id's defensive branch). ----
        // Async H2D (no queue drain): the source slot `anchor_id_host` lives
        // across the whole loop; each round's blocking verify D2H drains the
        // copy before the slot is overwritten next round.
        anchor_id_host[0] = output_ids[start] as i32;
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d_async(
                scratch.accepted_id_dev.as_mut_ptr() as *mut u8,
                anchor_id_host.as_ptr() as *const u8,
                4,
            )
        };
        if rc != 0 {
            bail!("round {rounds}: anchor id h2d_async rc={rc}");
        }
        gather_embed_row(
            embd_dtype, weights.token_embd.as_ptr(), scratch.accepted_id_dev.as_ptr(),
            scratch.noise_f32.as_mut_ptr(), hidden as i32,
        ).map_err(|e| anyhow!("round {rounds}: anchor embed gather: {e:?}"))?;

        // ---- 3. (removed) target_hidden_cat's rows `0..ctx_len` are
        //          already resident in `scratch.thc_gpu` — either from the
        //          initial cold-prefill's direct tap-capture write, or from
        //          the PREVIOUS round's verify tap-capture write (step 6
        //          below), which lands at the correct row offset the
        //          moment the forward pass computes it. No H2D upload step
        //          remains on this path at all (ADR-008 §3.2 G3 fixed the
        //          O(ctx_len) H2D; this change removes the H2D entirely). ----

        // TEMP DEBUG INSTRUMENTATION - env-gated, safe to revert. Dumps the
        // anchor row (position ctx_len-1) of `target_hidden_cat` -- the
        // draft's ONLY input describing the target's context -- so it can
        // be compared directly against an independently-captured ground
        // truth (e.g. SGLang's own tap dump) to isolate whether a
        // LAIATH-vs-reference draft-hidden gap originates in these input
        // taps or in the backbone's own computation. No prior LAIATH
        // instrumentation dumped this tensor at all.
        let hd_active_thc = hd_dir.is_some() && rounds <= hd_max_rounds;
        if let (Some(d), true) = (&hd_dir, hd_active_thc) {
            let mut row = vec![0f32; n_extract * hidden];
            let row_off = (ctx_len - 1) * n_extract * hidden;
            let src = unsafe { scratch.thc_gpu.as_ptr().add(row_off) };
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    row.as_mut_ptr() as *mut u8,
                    src as *const u8,
                    (row.len() * std::mem::size_of::<f32>()) as i64,
                )
            };
            if rc == 0 {
                head_dump_f32(d, &format!("r{rounds}_thc_anchor_row.bin"), &row);
                head_dump_text(d, &format!("r{rounds}_thc_anchor_meta.txt"), &format!(
                    "ctx_len={ctx_len}\nanchor_pos={}\nn_extract={n_extract}\nhidden={hidden}\ntarget_layer_ids={:?}\n",
                    ctx_len - 1, target_layers,
                ));
            }
        }

        // ---- 4. Draft forward: dflash_forward -> [block_size, hidden] F32 ----
        let draft_hidden_gpu = dflash_forward(
            draft, &scratch.noise_f32, &scratch.thc_gpu,
            block_size, ctx_len, /*reuse_ctx=*/ true, /*thc_relative_to_valid=*/ false,
            dflash_ctx, dflash_round, gpu,
        )?;
        if radix_on && rounds == 1 {
            eprintln!(
                "[dspark_radix] round0 ingest_from={} rows={}",
                dflash_ctx.last_ingest_from(),
                ctx_len.saturating_sub(dflash_ctx.last_ingest_from()),
            );
        }

        // ---- 5. Draft logits: ALL block_size rows through the TARGET's
        //          output.weight (quantized) batched GEMM — the same
        //          bf16-in KQ-SOA path `fast_batched_verify_qwen`'s LM
        //          head uses (`quant_matvec_bf16in_kq_m`, m<=32).
        //
        //          No row-0 skip: the reference's `[:, -block_size:, :]`
        //          slice is a no-op when exactly `block_size` rows were
        //          fed. Row `k` -> `draft_ids[k]` (position start+1+k). ----
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                draft_hidden_gpu.as_ptr(),
                scratch.draft_hidden_bf16.as_mut_ptr(),
                (block_size * hidden) as i32,
            )
        };
        if rc != 0 { bail!("round {rounds}: draft_hidden f32->bf16 failed"); }

        let rc = unsafe {
            crate::model::utils::quant_matvec_bf16in_kq_m(
                weights.output_dtype,
                &weights.output_kq_soa,
                scratch.draft_hidden_bf16.as_ptr(),
                scratch.draft_logits_gpu.as_mut_ptr(),
                vocab as i32, hidden as i32, block_size as i32,
            )
        };
        if rc != 0 {
            bail!(
                "round {rounds}: draft lm_head (quant_matvec_bf16in_kq_m) failed \
                 (rc={rc}) — target's output.weight may lack a KQuantSoa shadow \
                 for dtype {}", weights.output_dtype,
            );
        }

        // ---- 5b. Markov head (sequential) + confidence head, OR the
        //          original batched-argmax fallback.
        //
        //          Markov path (gated on `draft.markov_w1.is_some()` — true
        //          for every real DSpark checkpoint; the `else` branch is
        //          kept as dead-but-correct code for a hypothetical future
        //          non-DSpark DFlash-family draft): per SGLang production
        //          `models/dspark.py::run_markov_block`, each step's actual
        //          logits are `base_logits[k] + markov_bias(prev_token)`,
        //          chained SEQUENTIALLY — step k's bias depends on step
        //          (k-1)'s ARGMAX OUTPUT, not the anchor. `base_logits`
        //          (all `block_size` rows, computed above in ONE parallel
        //          draft forward + lm_head matmul) is unchanged from the
        //          MVP; only the per-step bias+argmax is now sequential. ----
        let use_markov = draft.markov_w1.is_some();
        // Both paths now produce all `block_size` ids in ONE bulk D2H from
        // `draft_argmax_dev` (the markov path used to push them one per step,
        // each behind its own blocking 4-byte D2H), so this is assigned
        // exactly once per round by whichever branch runs.
        let draft_ids: Vec<u32>;
        // Per-step confidence + running (cumulative-product) survival —
        // only populated on the markov path; empty on the fallback path
        // (dynamic-length control degenerates to "always chosen_len =
        // block_size", i.e. today's fixed-width MVP behavior).
        let mut confidences: Vec<f32> = Vec::with_capacity(block_size);
        let mut survival: Vec<f32> = Vec::with_capacity(block_size);

        if use_markov {
            let markov_w1_ptr = draft.markov_w1.as_ref().unwrap().as_ptr();
            let markov_w2_ptr = draft.markov_w2.as_ref().unwrap().as_ptr();
            let markov_w2_bound_opt = draft.markov_w2_bound.as_ref().map(|b| b.as_ptr());
            let confidence_proj_ptr = draft.confidence_proj.as_ref()
                .ok_or_else(|| anyhow!(
                    "round {rounds}: markov_w1 present but confidence_proj missing — \
                     weights_dflash.rs's loader guarantees these load together"
                ))?
                .as_ptr();
            let rank = draft.markov_rank;
            // P16b kernel domain (returns -1 / needs 16B-aligned rows otherwise);
            // outside it fall back to the legacy 3-launch path.
            let markov_pruned_ok = rank == 256 && vocab <= 524288 && vocab % 4 == 0
                && markov_w2_bound_opt.is_some();
            let markov_w2_bound_ptr = markov_w2_bound_opt.unwrap_or(std::ptr::null());

            let _fwd = laiath_kernels::trace::FwdScope::new(
                &format!("dspark_markov_chain|b=1|m={verify_k}"),
            );
            let t_markov = std::time::Instant::now();

            // Step 0's input is the round's anchor token (`output_ids[start]`,
            // already uploaded/gathered above as noise row 0) — same value
            // the reference's `first_prev_tokens = block_ids_final[0]` uses.
            // It is host-known BEFORE the chain starts (no GPU round-trip
            // produced it), so step 0's `w1` row select stays free host
            // pointer arithmetic; only steps >= 1 need the device path.
            let anchor_prev_id: i32 = output_ids[start] as i32;
            let mut running_survival = 1.0f32;

            for k in 0..verify_k {
                // markov bias: w2 @ w1[prev_id] -> bias[vocab]. `w1` is a
                // row-major `[vocab, rank]` embedding table.
                //
                //  k == 0 : `prev_id` is the round anchor (host-known above)
                //           → plain host pointer arithmetic, no kernel.
                //  k >= 1 : `prev_id` is step (k-1)'s ON-DEVICE argmax,
                //           already sitting in `draft_argmax_dev[k-1]`. Select
                //           the row ON-DEVICE from that device-resident index
                //           (`laiath_gather_rows_bf16`, a raw bit-exact u16
                //           copy) instead of D2H-ing the id and redoing the
                //           pointer arithmetic host-side. That D2H used to
                //           block the next matvec launch every step; the
                //           gather runs on the SAME in-order main queue as
                //           the argmax that wrote the index and the matvec
                //           that reads the row, so the dependency holds with
                //           no host sync at all.
                let w1_row_ptr: *const u16 = if k == 0 {
                    unsafe { markov_w1_ptr.add(anchor_prev_id as usize * rank) }
                } else {
                    let rc = unsafe {
                        laiath_kernels::dequant_q4_0::laiath_gather_rows_bf16(
                            markov_w1_ptr,
                            scratch.draft_argmax_dev.as_ptr().add(k - 1),
                            scratch.markov_w1_row.as_mut_ptr(),
                            1, rank as i32,
                        )
                    };
                    if rc != 0 {
                        bail!("round {rounds} step {k}: markov w1 device row gather failed (rc={rc})");
                    }
                    scratch.markov_w1_row.as_ptr()
                };
                let hd_active = hd_dir.is_some() && rounds <= hd_max_rounds;
                if !hd_active && markov_pruned_ok {
                    // WP-P16c: fused pruned bias+argmax (P16b). Does not modify
                    // the base row; ids are bit-identical to the 3-launch path.
                    // Writes draft_argmax_dev[k] directly.
                    let rc = unsafe {
                        elementwise_q4_0::laiath_markov_pruned_argmax(
                            scratch.draft_logits_gpu.as_ptr().add(k * vocab),
                            markov_w2_ptr,
                            markov_w2_bound_ptr,
                            w1_row_ptr,
                            vocab as i32, rank as i32,
                            /*bound_kind=*/ 0, MARKOV_PRUNE_CAP,
                            scratch.draft_argmax_dev.as_mut_ptr().add(k),
                            scratch.markov_prune_scratch.as_mut_ptr(),
                        )
                    };
                    if rc != 0 {
                        bail!("round {rounds} step {k}: markov pruned argmax failed (rc={rc})");
                    }
                } else {
                let rc = unsafe {
                    elementwise_q4_0::laiath_esimd_matvec_bf16(
                        markov_w2_ptr, w1_row_ptr, scratch.markov_bias.as_mut_ptr(),
                        vocab as i32, rank as i32,
                    )
                };
                if rc != 0 {
                    bail!("round {rounds} step {k}: markov w2@w1[prev_id] matvec failed (rc={rc})");
                }

                // TEMP DEBUG INSTRUMENTATION - env-gated, safe to revert.
                // Capture the PRE-bias base logits row + the markov bias vector
                // for this step, before the in-place `scaled_add` below.
                if let (Some(d), true) = (&hd_dir, hd_active) {
                    let mut all = vec![0f32; block_size * vocab];
                    if scratch.draft_logits_gpu.copy_to_host(&mut all).is_ok() {
                        head_dump_f32(d, &format!("r{rounds}_step{k}_base_logits.bin"),
                            &all[k * vocab..(k + 1) * vocab]);
                    }
                    let mut bias_h = vec![0f32; vocab];
                    if scratch.markov_bias.copy_to_host(&mut bias_h).is_ok() {
                        head_dump_f32(d, &format!("r{rounds}_step{k}_markov_bias.bin"), &bias_h);
                    }
                    let mut hb = vec![0u16; block_size * hidden];
                    if scratch.draft_hidden_bf16.copy_to_host(&mut hb).is_ok() {
                        let row: Vec<f32> = hb[k * hidden..(k + 1) * hidden].iter()
                            .map(|&b| f32::from_bits((b as u32) << 16)).collect();
                        head_dump_f32(d, &format!("r{rounds}_step{k}_draft_hidden.bin"), &row);
                    }
                }

                // logits[k] += bias, in-place on this step's base-logits row.
                let row_ptr = unsafe { scratch.draft_logits_gpu.as_mut_ptr().add(k * vocab) };
                let rc = unsafe {
                    elementwise::laiath_scaled_add(
                        row_ptr, scratch.markov_bias.as_ptr(), 1.0, vocab as i32,
                    )
                };
                if rc != 0 { bail!("round {rounds} step {k}: markov scaled_add failed (rc={rc})"); }

                // argmax this one row on-device (m=1), writing into THIS
                // step's own slot of the per-round `draft_argmax_dev[block_size]`
                // array (the same buffer the batched fallback path below
                // fills in one launch). Slot `k` is (a) the device-resident
                // index the NEXT step's `w1` row gather reads directly, and
                // (b) part of the single bulk id D2H done once after the
                // chain — so no id ever round-trips through the host inside
                // the loop.
                let rc = unsafe {
                    elementwise_q4_0::laiath_argmax_f32_m(
                        row_ptr, vocab as i32,
                        /*eos_id=*/ 0, /*mask_eos=*/ 0,
                        scratch.draft_argmax_dev.as_mut_ptr().add(k), 1,
                    )
                };
                if rc != 0 { bail!("round {rounds} step {k}: markov argmax failed (rc={rc})"); }
                } // end hd_active (legacy 3-launch) path

                // ---- Confidence head (same step k, using THIS step's
                //      input `prev_id` — the token that fed step k's
                //      markov bias, NOT `step_output_id`).
                //
                //      Skipped entirely (no matvec launches, no D2H) unless
                //      confidence-based truncation was explicitly requested
                //      (`cfg.confidence_threshold.is_some()`, opt-in since
                //      #1247's fix) or a head-dump capture is active: with
                //      the default `None`, `chosen_len` is unconditionally
                //      `block_size` regardless of what this would compute,
                //      so running it would be pure wasted latency on this
                //      round's sequential critical path (D2H/H2D audit,
                //      issue #1247 follow-up). ----
                let need_confidence = cfg.confidence_threshold.is_some() || hd_active;
                if need_confidence {
                    let hidden_row_ptr = unsafe { scratch.draft_hidden_bf16.as_ptr().add(k * hidden) };
                    let rc = unsafe {
                        elementwise_q4_0::laiath_esimd_matvec_bf16(
                            confidence_proj_ptr, hidden_row_ptr,
                            scratch.confidence_raw.as_mut_ptr(), 1, hidden as i32,
                        )
                    };
                    if rc != 0 { bail!("round {rounds} step {k}: confidence raw_a matvec failed (rc={rc})"); }
                    let rc = unsafe {
                        elementwise_q4_0::laiath_esimd_matvec_bf16(
                            confidence_proj_ptr.add(hidden), w1_row_ptr,
                            scratch.confidence_raw.as_mut_ptr().add(1), 1, rank as i32,
                        )
                    };
                    if rc != 0 { bail!("round {rounds} step {k}: confidence raw_b matvec failed (rc={rc})"); }

                    let mut raw_host = [0f32; 2];
                    scratch.confidence_raw.copy_to_host(&mut raw_host)
                        .map_err(|e| anyhow!("round {rounds} step {k}: confidence raw d2h: {e:?}"))?;
                    let raw_k = raw_host[0] + raw_host[1] + draft.confidence_bias;
                    let confidence_k = 1.0 / (1.0 + (-raw_k).exp()); // sigmoid, temperature=1.0
                    running_survival *= confidence_k;
                    confidences.push(confidence_k);
                    survival.push(running_survival);

                    // TEMP DEBUG INSTRUMENTATION - env-gated, safe to revert.
                    if let (Some(d), true) = (&hd_dir, hd_active) {
                        let mut all = vec![0f32; block_size * vocab];
                        if scratch.draft_logits_gpu.copy_to_host(&mut all).is_ok() {
                            head_dump_f32(d, &format!("r{rounds}_step{k}_corrected_logits.bin"),
                                &all[k * vocab..(k + 1) * vocab]);
                        }
                        // `prev_id`/`step_output_id` are deliberately NOT
                        // dumped here any more (they used to require a
                        // debug-only D2H of this step's id, purely to keep
                        // this text file's contents unchanged) — every id
                        // is still recoverable from `chain_ids`/`draft_ids`
                        // logged once, in bulk, after the chain below.
                        head_dump_text(d, &format!("r{rounds}_step{k}_meta.txt"), &format!(
                            "round={rounds}\nstep={k}\nraw_a={:.8e}\nraw_b={:.8e}\n\
                             conf_bias={:.8e}\nraw_k={:.8e}\nconfidence={:.8e}\nsurvival={:.8e}\n",
                            raw_host[0], raw_host[1], draft.confidence_bias,
                            raw_k, confidence_k, running_survival,
                        ));
                    }
                } // need_confidence
            }

            // ONE bulk D2H of every step's chosen id, AFTER the chain is
            // complete — off the sequential critical path (nothing inside the
            // loop needs them host-side any more). Replaces the previous
            // `block_size` separate blocking 4-byte D2Hs, one per step.
            let mut chain_ids = vec![0i32; block_size];
            scratch.draft_argmax_dev.copy_to_host(&mut chain_ids)
                .map_err(|e| anyhow!("round {rounds}: markov chain ids d2h: {e:?}"))?;
            // Only steps [0..verify_k) were written; the rest is stale.
            chain_ids.truncate(verify_k);
            draft_ids = chain_ids.into_iter().map(|x| x as u32).collect();

            eprintln!(
                "[dspark] round {rounds}: markov chain took {:.2}ms confidence={:?} survival={:?}",
                t_markov.elapsed().as_secs_f64() * 1000.0, confidences, survival,
            );
        } else {
            // ---- Fallback: original batched on-device argmax over all
            //      `block_size` rows in ONE launch — kept alive (not
            //      deleted) for a hypothetical future non-DSpark
            //      DFlash-family draft that has no markov/confidence
            //      heads. Never exercised by a real DSpark checkpoint,
            //      since `weights_dflash.rs`'s loader always loads both
            //      heads together when either is present. ----
            let rc = unsafe {
                elementwise_q4_0::laiath_argmax_f32_m(
                    scratch.draft_logits_gpu.as_ptr(),
                    vocab as i32,
                    /*eos_id=*/ 0, // unused — draft argmax doesn't mask EOS
                    /*mask_eos=*/ 0,
                    scratch.draft_argmax_dev.as_mut_ptr(),
                    block_size as i32,
                )
            };
            if rc != 0 { bail!("round {rounds}: draft argmax_f32_m failed (rc={rc})"); }

            let mut draft_ids_i32 = vec![0i32; block_size];
            scratch.draft_argmax_dev.copy_to_host(&mut draft_ids_i32)
                .map_err(|e| anyhow!("round {rounds}: draft_argmax d2h: {e:?}"))?;
            draft_ids = draft_ids_i32.into_iter().map(|x| x as u32).collect();
        }

        // ---- Dynamic verify width (ADR-008 markov/confidence design
        //      pass), OPT-IN ONLY (`cfg.confidence_threshold.is_some()`):
        //      stop including drafted tokens once the running survival
        //      first drops below the threshold. `chosen_len` = number of
        //      leading draft tokens still trusted; degenerates to
        //      `block_size` (matches the reference `spec_generate`, which
        //      never truncates) whenever `confidence_threshold` is `None`
        //      (the default) OR on the fallback (no-confidence-data) path.
        //
        //      SAFETY FLOOR: `chosen_len` must NEVER be 0 — verify width
        //      1 (anchor-only) makes `fast_batched_verify_qwen` short-
        //      circuit to `decode_step_fast`, which does NOT write the
        //      per-token GDN snapshots `rollback_gdn_to_committed` depends
        //      on; using width 1 would silently corrupt GDN state on the
        //      NEXT round via a stale snapshot slot. So `chosen_len >= 1`
        //      always, making `round_width = chosen_len + 1 >= 2`. ----
        let mut chosen_len = verify_k;
        if let Some(threshold) = cfg.confidence_threshold {
            for (k, &s) in survival.iter().enumerate() {
                if s < threshold {
                    chosen_len = k;
                    break;
                }
            }
        }
        chosen_len = chosen_len.max(1);
        let round_width = chosen_len + 1;
        assert!(
            round_width >= 2,
            "dspark round {rounds}: round_width={round_width} < 2 — the chosen_len.max(1) \
             floor above must have failed; refusing to risk decode_step_fast's missing \
             GDN snapshot corruption (see the safety-floor comment just above)."
        );

        let mut block_ids_final: Vec<u32> = vec![0; round_width];
        block_ids_final[0] = output_ids[start];
        block_ids_final[1..].copy_from_slice(&draft_ids[..chosen_len]);

        // ---- 6. Causal batched verify at M=width. The EXTRACT_LAYERS hook
        //          already wired into fast_batched_verify_qwen writes this
        //          round's `width` tap rows DIRECTLY into `scratch.thc_gpu`
        //          at rows `start..start+width` (D2D, no host round trip)
        //          — see `set_extract_layers_gpu`'s doc comment. Only the
        //          first `accept_len + 1` of them will ever be read (see
        //          module doc); the rest are dead but harmless. ----
        let pos_start = session.pos;
        // Grow the paged block-table to cover this round's M=width verify
        // write [pos_start .. pos_start+width) BEFORE calling
        // `fast_batched_verify_qwen` — mirrors the Gemma-4 MTP verify
        // precedent (`laiath-engine/src/state.rs::run_mtp_speculative_qwen`,
        // `cache.ensure_paged_block_capacity(&state.coord, prev_pos + m - 1)`)
        // and Gemma-4's own paged-forward bodies
        // (`verify_seq_gemma4`: `gc.ensure_paged_block_capacity_self(total_seq_k - 1)`).
        // Without this, once `width` crosses an unallocated page boundary the
        // device block-table entry for that page defaults to 0, silently
        // aliasing physical block 0 for both the paged KV write and the SDP
        // read (#668 class) — this driver's own missing counterpart, since
        // `fast_batched_verify_qwen` (unlike the Gemma-4 forward bodies)
        // does not self-grow the table internally.
        gpu_cache.ensure_paged_block_capacity_self(pos_start + round_width - 1)?;
        set_extract_layers_gpu(&target_layers, scratch.thc_gpu.as_mut_ptr(), start);
        // WP-P3/P9: the bf16 GDN shadow is re-derived once after the round loop
        // (`resync_gdn_bf16_shadow`); no bf16 state reader runs inside the loop.
        gpu_cache.skip_next_verify_bf16_state_resync = true;
        // WP-P5b2: no-snapshot verify + swap/replay commit (default ON;
        // `LAIATH_DSPARK_GDN_REPLAY=0` disables it).
        gpu_cache.gdn_replay_next_verify = gdn_replay_enabled;
        // WP3 (C-VPF): name this verify forward's position for the opt-in verify prefetch hook.
        if crate::model::expert_prefetch::mc5_vpf_on() {
            crate::model::expert_prefetch::mc5_verify_set_pos(pos_start);
        }
        let verify = crate::model::forward::qwen::verify::fast_batched_verify_qwen(
            weights, &block_ids_final, session, gpu, gpu_cache, gdn_pool, GDN_POOL_SLOT,
            cfg.eos_token_id, false, false,
        );
        // Clear before propagating an Err: `thc_gpu` is freed when the request
        // ends, and a still-installed EXTRACT_LAYERS would make the next AR
        // request on this driver thread write taps into freed memory (K10).
        clear_extract_layers();
        let verify = verify?;
        if verify.next_tokens.len() != round_width {
            bail!(
                "round {rounds}: posterior has {} tokens, expected {round_width}",
                verify.next_tokens.len(),
            );
        }

        // ---- 7 (sampled). Each verify row is drawn as AR draws it until a draw leaves its draft; the accept length
        //          and the bonus are the run's. The close cap limits the rows, so the RNG steps equal AR's.
        let cap = accept_cap();
        // One entry per kept row `0..=accept_len`; empty when no logprobs are asked for.
        let mut kept_lps: Vec<Option<RowLogprobs>> = Vec::new();
        let mut sampled: Option<(usize, Vec<u32>)> = None;
        if let Some(DSparkSampling { params: Some(params), rng, logprobs, stop_mask, .. }) = sampling.as_deref_mut() {
            let n_rows = cap.saturating_add(1).min(round_width);
            verify_rows_to_host(gpu_cache, 0, n_rows, vocab, &mut rows_host)?;
            // The generated tokens so far: the prefill's first token up to this round's anchor.
            let history = &output_ids[prompt_len..=start];
            let run = laiath_sampling::sampled_accept(
                &mut rows_host, vocab, &draft_ids[..n_rows - 1], params, history, rng, *logprobs,
                &mut |i, row| apply_stop_mask(row, &stop_mask.ids(history.len() + i)),
            );
            let Some((accepted, bonus)) = run.accepted_bonus() else {
                bail!("round {rounds}: sampled run has no bonus (accepted {}, {} tokens)", run.accepted, run.tokens.len());
            };
            debug_assert!(accepted <= cap);
            let mut posterior = run.tokens;
            posterior[accepted] = bonus;
            // Padding is never a token id and never read as one.
            posterior.resize(round_width, u32::MAX);
            kept_lps = run.logprobs.into_iter().map(Some).collect();
            sampled = Some((accepted, posterior));
        }

        // ---- 7 (greedy). Accept = longest common prefix (greedy argmax-equality,
        //          matching dflash.py::spec_generate / LAIATH's MTP accept
        //          logic). Bound is `chosen_len` (the ACTUAL number of
        //          draft tokens sent to verify this round), not
        //          `block_size` — `posterior` only has `round_width =
        //          chosen_len + 1` entries. ----
        let (accept_len, posterior) = match sampled {
            Some(run) => run,
            None => {
                let posterior = verify.next_tokens.clone();
                let mut accept_len = 0usize;
                for i in 0..chosen_len {
                    if draft_ids[i] == posterior[i] {
                        accept_len += 1;
                    } else {
                        break;
                    }
                }
                // Close cap: identical to a natural rejection at row `cap` (`posterior[cap]` is the target's own
                // argmax and equals `draft_ids[cap]` here), applied before the flush, emit and GDN commit below.
                if accept_len > cap {
                    accept_len = cap;
                }
                // Greedy + logprobs: the kept rows, each under its position's AR stop mask.
                if let Some(DSparkSampling { params: None, logprobs: Some(k), stop_mask, .. }) = sampling.as_deref() {
                    let generated = start + 1 - prompt_len;
                    let masked: Vec<Vec<u32>> = (0..=accept_len).map(|i| stop_mask.ids(generated + i)).collect();
                    kept_lps = greedy_rows_logprobs(
                        gpu, gpu_cache, 0, accept_len + 1, vocab, &posterior[..=accept_len], *k, stop_mask.eos, &masked,
                    )?;
                }
                (accept_len, posterior)
            }
        };

        // WP6: flush the committed rows (rows 0..=accept_len at pos_start + i).
        if _rows_guard.is_some() {
            let rows = crate::model::forward::qwen::router_capture::read_rows(gpu, round_width)?;
            crate::model::forward::qwen::router_capture::dump_write_round(&rows, pos_start as u32, accept_len)?;
        }

        // ---- 8. Emit: block[..accept_len+1] + posterior[accept_len] bonus ----
        let new_len = start + accept_len + 2;
        if new_len > output_ids.len() {
            output_ids.resize(new_len, 0);
        }
        for i in 0..accept_len {
            output_ids[start + 1 + i] = block_ids_final[1 + i];
        }
        output_ids[start + accept_len + 1] = posterior[accept_len];

        // ---- 9. Rollback (R5 — must happen together, both target GDN
        //          state AND the thc_gpu append boundary): reuse
        //          `rollback_gdn_to_committed` verbatim (sets session.pos
        //          = pos_start + accept_len + 1 AND restores GDN/conv
        //          state from the per-token snapshots captured during this
        //          verify call). thc_gpu's append boundary is enforced by
        //          construction (see module doc): the next round's draft
        //          forward only reads rows `0..start` (updated below), so
        //          the rejected draft rows' already-written-but-dead tap
        //          hiddens (rows `start+accept_len+1..start+width`) are
        //          never read as context — they get overwritten the next
        //          time a round's capture reaches that row. ----
        gpu_cache.skip_next_rollback_bf16_state_resync = true;
        let armed = gpu_cache.gdn_replay_armed;
        if gdn_replay_enabled && !armed {
            gdn_fallbacks += 1;
            if gdn_fallbacks == 1 {
                eprintln!("[dspark] gdn-replay requested but not armed (round {rounds}, width {round_width}); using rollback");
            }
        } else if armed {
            if accept_len + 1 == round_width {
                gdn_swaps += 1;
            } else {
                gdn_replays += 1;
            }
        }
        gpu_cache.commit_gdn_replay(gdn_pool, GDN_POOL_SLOT, session, pos_start, accept_len, round_width);
        debug_assert_eq!(session.pos, pos_start + accept_len + 1);

        start += accept_len + 1;
        acceptance_lengths.push(accept_len + 1);
        chosen_widths.push(round_width);

        // TEMP DEBUG INSTRUMENTATION - env-gated, safe to revert. Round-level
        // record: everything needed to reconstruct this round's verify call
        // (absolute positions + exact token ids) on a reference engine.
        if let (Some(d), true) = (&hd_dir, rounds <= hd_max_rounds) {
            head_dump_text(d, &format!("r{rounds}_round_meta.txt"), &format!(
                "round={rounds}\nstart={start}\npos_start={pos_start}\nctx_len={ctx_len}\n\
                 chosen_len={chosen_len}\nround_width={round_width}\naccept_len={accept_len}\n\
                 anchor_id={}\nblock_ids_final={:?}\ndraft_ids={:?}\nposterior={:?}\n\
                 confidences={:?}\nsurvival={:?}\n",
                block_ids_final[0], block_ids_final, draft_ids, posterior,
                confidences, survival,
            ));
            head_dump_u32(d, &format!("r{rounds}_output_ids_so_far.bin"),
                &output_ids[..(start + accept_len + 2).min(output_ids.len())]);
        }

        eprintln!(
            "[dspark] round {rounds}: accept={accept_len}/{chosen_len} (block_size={block_size}) \
             width={round_width} bonus={} start->{start} draft_ids={:?} posterior={:?}",
            posterior[accept_len], draft_ids, posterior,
        );

        // C-COMMIT / C-EMIT: this round committed output_ids[start-accept_len..=start]
        // (accepted drafts, then the bonus). Emit only within the length budget.
        let lo = start - accept_len;
        let budget = cfg.max_new_tokens.saturating_sub(lo - prompt_len);
        let committed_all: Vec<u32> = output_ids[lo..start + 1].to_vec();
        let committed = &committed_all[..committed_all.len().min(budget)];
        let (n_emit, stop_at) = commit_round(committed, is_stop);
        // WP3 (C-VPF): only the n_emit committed rows reach the predictor RowState; the rest are dropped.
        crate::model::expert_prefetch::mc5_vpf_commit(n_emit);
        for (i, &tok) in committed[..n_emit].iter().enumerate() {
            // The bonus (`output_ids[start]`) is the only committed token whose KV is not written yet and the
            // next round's anchor: the hook may replace it before it is emitted and read back.
            let mut lp = kept_lps.get_mut(i).and_then(Option::take);
            let tok = if i == accept_len && stop_at.is_none() {
                let b = bonus_hook(tok);
                output_ids[start] = b;
                if b != tok {
                    // The entry belongs to the drawn id; a substituted token carries none.
                    lp = None;
                }
                b
            } else {
                tok
            };
            emitted += 1;
            if !on_token(tok, lp) {
                cancelled = true;
                break;
            }
        }
        if let Some(i) = stop_at {
            let kind = if i == accept_len { "bonus" } else { "accepted" };
            eprintln!("[dspark] stop round={rounds} idx={i} kind={kind} id={}", committed[i]);
            stop_hit = Some(lo + i);
            stopped_on = Some(committed[i]);
            break;
        }
        if cancelled { break; }
    }

    // WP-P9: rounds skipped the per-round f32->bf16 GDN state re-derive; do it once.
    gpu_cache.resync_gdn_bf16_shadow();

    let length_cap = (prompt_len + cfg.max_new_tokens).min(output_ids.len());
    output_ids.truncate(length_cap);
    if let Some(stop_idx) = stop_hit {
        output_ids.truncate(stop_idx + 1);
    } else if cancelled {
        output_ids.truncate(prompt_len + emitted);
    }

    eprintln!(
        "[dspark] done: rounds={rounds} acceptance_lengths={:?} chosen_widths={:?} out_len={} gdn_replay={} swaps={gdn_swaps} replays={gdn_replays} fallbacks={gdn_fallbacks}",
        acceptance_lengths, chosen_widths, output_ids.len(),
        if gdn_replay_enabled { "on" } else { "off" },
    );

    Ok(DSparkGenerateResult {
        output_ids, acceptance_lengths, chosen_widths, rounds, stopped_on, cancelled,
    })
}

// ---------------------------------------------------------------------------
// Non-SYCL stub so the module compiles with `--no-default-features`
// ---------------------------------------------------------------------------

#[cfg(not(feature = "sycl"))]
pub fn dspark_generate_requires_sycl() -> ! {
    panic!("dspark_generate requires the `sycl` feature")
}

#[cfg(test)]
mod tests {
    use super::commit_round;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn dspark_commit_round_table() {
        // Generic predicate rows: stop set {7, 9}.
        let g = |t: u32| t == 7 || t == 9;
        // (committed, expected (n_emit, stop_at))
        #[allow(clippy::type_complexity)] // inline test table (input, expected)
        let rows: Vec<(Vec<u32>, (usize, Option<usize>))> = vec![
            (vec![7], (1, Some(0))),                      // stop id as first token
            (vec![1, 2, 7, 4, 5], (3, Some(2))),          // middle accepted
            (vec![1, 2, 3, 7, 5], (4, Some(3))),          // last accepted (bonus follows)
            (vec![1, 2, 3, 4, 9], (5, Some(4))),          // bonus
            (vec![1, 2, 3, 4, 5], (5, None)),             // none
            (vec![1, 9, 3, 7, 5], (2, Some(1))),          // two stop ids: first wins
            (vec![], (0, None)),
        ];
        for (committed, want) in &rows {
            assert_eq!(commit_round(committed, &g), *want, "committed={committed:?}");
        }

        // Level-2 rows: the minicpm5 stop set (tokenizer.rs:424) {1, 130073}.
        let mc5 = |t: u32| t == 1 || t == 130073;
        // 130073 inside an accepted run at idx 3 of width 8: emit 4, nothing after.
        let w8 = [10u32, 11, 12, 130073, 14, 15, 16, 17];
        assert_eq!(commit_round(&w8, &mc5), (4, Some(3)));
        // 1 as the bonus token.
        assert_eq!(commit_round(&[10, 11, 12, 1], &mc5), (4, Some(3)));
        // 130073 as the first token.
        assert_eq!(commit_round(&[130073], &mc5), (1, Some(0)));
        // 1 and 130073 both in one round: first wins.
        assert_eq!(commit_round(&[10, 130073, 12, 1], &mc5), (2, Some(1)));
        assert_eq!(commit_round(&[10, 1, 12, 130073], &mc5), (2, Some(1)));
        // A non-stop id equal to 130072: no stop.
        assert_eq!(commit_round(&[130072, 130072], &mc5), (2, None));

        // Positive control: a mutated predicate (130072 treated as stop) must change the result.
        let mutated = |t: u32| t == 1 || t == 130073 || t == 130072;
        assert_ne!(commit_round(&[130072, 5], &mutated), commit_round(&[130072, 5], &mc5));
        println!("dspark_commit_round_table: all rows ok");
    }
}
