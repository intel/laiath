// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DFlash2 speculative decode driver — production version.
//!
//! ADR-009 (`009-dflash2-qwen38-27b-speculative-decoding.md` (removed))
//! §4.6/§12 task 11. Structurally clones `spec_decode/dspark.rs`'s round
//! layout and target-side calls (`prefill_with_cache_qwen` /
//! `fast_batched_verify_qwen` / `GpuSessionCache` / `GpuGdnCheckpoint` via
//! `rollback_gdn_to_committed`) — Qwen3.8-27B is a GDN-hybrid target
//! regardless of which draft (DSpark or DFlash2) proposes tokens (ADR-009
//! A1/A2, §4.1). What differs from `dspark.rs` is entirely on the propose
//! side:
//!
//!   - `block_size` (8) IS the verify WIDTH here, not a draft count —
//!     `dflash_forward` is called with `q_len = width` (NOT `width - 1` /
//!     `block_size + 1` the way DSpark's `q_len = block_size` convention
//!     works). See ADR-009 A14/R2 — do not "fix" this to look like DSpark.
//!   - Draft token selection is NOT argmax. The draft's last `width - 1`
//!     output rows are projected through the target's `lm_head` (top-k
//!     harvested host-side) AND through `selector_hidden_proj`, then a
//!     7-step sequential greedy path trace (`candidate_selector_select`,
//!     ADR-009 §4.5/A18, bit-for-bit with
//!     `skills/pipeline/scripts/verify_dflash2_conv_selector_numpy.py`'s
//!     `candidate_selector_select_np`) picks the actual draft ids.
//!   - No markov/confidence heads, no dynamic verify-width truncation —
//!     `DFlashWeights::load_from_gguf_dflash2` never populates
//!     `markov_w1`/`markov_w2`/`confidence_proj` (see
//!     `dflash2_gguf_load_test.rs`), so there is no per-round dynamic
//!     truncation. The solo qwen4moe and muse-glimmer round verifies `LAIATH_DFLASH2_VERIFY_WIDTH`
//!     rows (2..=block_size, default `DF2_VERIFY_WIDTH_DEFAULT` = 3; draft still
//!     runs the full block); qwen35 and the batched path stay at `block_size`.
//!   - The +/-2048 sliding-window band (ADR-009 §4.3) and the
//!     `GroupedDynamicCausalConv` (ADR-009 §4.4) are both already
//!     transparent inside `dflash_forward` (tasks 9/10) — this driver
//!     does not need to do anything special to get either; it just calls
//!     `dflash_forward` normally with the DFlash2 draft's weights.
//!
//! GDN rollback is load-bearing exactly as in `dspark.rs`: verify advances
//! GDN recurrent + conv state over all `width` rows, and on accept length
//! `a` must roll back to `a + 1`. Reuses `gc.rollback_gdn_to_committed(..)`
//! verbatim (ADR-009 §4.1, ADR-008 R5).
//!
//! **Precondition, load-bearing (ADR-009 §4.2/§4.7, not enforced here)**:
//! `DFlashCtxCache`'s incremental context-K/V cache is engine-global and
//! NOT safe across concurrently in-flight requests — see `dflash.rs`'s
//! module doc for the full explanation. This driver calls
//! `dflash_ctx.invalidate_ctx_cache()` once per request, before the
//! round loop, exactly as `dspark.rs` does. The `--max-concurrent > 1`
//! refusal and the mutual-exclusion-with-DSpark/MTP refusal belong at the
//! central refusal site (`laiath-engine-base/src/lib.rs:829-852`) and the
//! CLI-wiring layer (ADR-009 §12 task 12, a separate agent/files) — NOT
//! here.

#[cfg(feature = "sycl")]
use anyhow::{anyhow, bail, Result};

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

#[cfg(feature = "sycl")]
use crate::model::drafts::dflash::{
    dflash_forward, dflash_forward_batched, DFlashCtxCache, DFlashRoundScratch, ThcRef,
};
#[cfg(feature = "sycl")]
use crate::model::forward::qwen::phase_state::{
    set_extract_layers_gpu_bf16, set_extract_layers_gpu_bf16_batched, clear_extract_layers,
};
#[cfg(feature = "sycl")]
use crate::model::session_cache::GpuSessionCache;
#[cfg(feature = "sycl")]
use crate::model::gdn_pertok_pool::GdnPertokPool;
#[cfg(feature = "sycl")]
use crate::model::weights::ModelWeights;
#[cfg(feature = "sycl")]
use crate::model::weights_dflash::DFlashWeights;

// ---------------------------------------------------------------------------
// Diagnostic instrumentation (opt-in, off by default) — non-determinism
// root-causing for `mean_accept_len` run-to-run drift. See `dflash.rs`'s
// `dflash_forward` (trace point 1, context-cache control flow) and this
// file's `dflash2_draft_step`/`dflash2_verify_step` (trace points 2/3).
// Zero cost when `LAIATH_DFLASH2_TRACE_HASH` is unset: `df2_trace_level()`
// caches the parsed env var in a `OnceLock`, and every call site gates ALL
// work (D2H copies, hashing, formatting) behind the level check.
// ---------------------------------------------------------------------------

/// Trace verbosity, read once from `LAIATH_DFLASH2_TRACE_HASH` (0 = off,
/// 1 = cheap/host-side hashes, 2 = also hash larger GPU-resident buffers
/// that need an extra D2H copy).
#[cfg(feature = "sycl")]
pub(crate) fn df2_trace_level() -> u32 {
    static CACHED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_DFLASH2_TRACE_HASH")
            .ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// Diagnostic-only snapshot instrumentation gate, read once from
/// `LAIATH_DFLASH2_SNAP`. Kept as a SEPARATE env var from
/// `LAIATH_DFLASH2_TRACE_HASH` — the existing level-1 trace path
/// (`dflash2_draft_step` below) contains a `gpu.sync()` call, and this
/// feature's whole point is a zero-synchronization observer, so it must not
/// be reachable via any `>=`-style level check that could also enable that
/// synchronous path.
#[cfg(feature = "sycl")]
pub(crate) fn df2_snap_enabled() -> bool {
    df2_snap_level() >= 1
}

/// Diagnostic-only snapshot instrumentation LEVEL, read once from
/// `LAIATH_DFLASH2_SNAP` (0 = off). Level 1 (`=1`) enables the host-chain
/// trace (`[df2host]`) plus the two device-side taps immediately upstream of
/// it (`draft_hidden_gpu`/`sel_hidden_bf16` hashes, `dh`/`selh` in the print
/// line) — everything `df2_snap_enabled()` used to gate. Level 2 (`=2`)
/// additionally enables the older, heavier per-layer `snap_buf` D2D
/// snapshot (`[df2snap]` lines), which needs its own extra GPU-resident
/// arena and end-of-request D2H.
#[cfg(feature = "sycl")]
pub(crate) fn df2_snap_level() -> u32 {
    static CACHED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_DFLASH2_SNAP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// FNV-1a over the RAW BYTES of `v` — hash bytes, never format floats, so a
/// 1-ULP change is visible instead of being rounded away by float formatting.
#[cfg(feature = "sycl")]
pub(crate) fn fnv1a<T: Copy>(v: &[T]) -> u64 {
    let bytes = unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}

// ---------------------------------------------------------------------------
// Long-context decode capability ceiling
// ---------------------------------------------------------------------------

/// Largest `attend_len` (= `session.pos + verify_width`) the FA decode SDP
/// dispatch ladder serves on its FAST path.
///
/// NOTE (#1359): this is a **performance** ceiling, no longer a capability
/// ceiling. Before #1359 it was both, and the distinction did not exist.
///
/// `fa_decode_sdp_with_paging` (`model/layers/attention_qwen.rs`) tops its CS
/// ladder out at `cs = 4096` for the GQA-6 shape and the v2 LGRF kernel
/// refuses `chunk_num > 64` (`sycl/sdp_decode_multiq_v2_lgrf.cpp`, "Guard the
/// LAUNCHED count"), so Tier 0 / Tier 2 cover
/// `attend_len <= 64 * 4096 = 262144`. #1359 raised this from the previous
/// `64 * 2048 = 131072` by adding cs=4096 dispatch rows for
/// `(HEADQ=24, HD=256, NKV=4)`; the guard itself is unchanged (it is a
/// part-buffer capacity bound, not a register/SLM one — see that guard's
/// comment).
///
/// Past this ceiling the call no longer fails. #1359 Part 2 also removed the
/// `heads_per_kv != 8` restriction from the per-token Tier-3 kernels
/// (`sycl/esimd_attention_int4.cpp`), which previously left the GQA-6 shape
/// (Qwen3.8-27B FA is 24 Q / 4 KV / HD 256, ratio 6) with no length-unbounded
/// fallback at all and produced a hard `Err("FA decode SDP bf16 failed")`
/// mid-generation. Today the dispatch chain past 262144 is:
/// Tier 0 / Tier 2 decline (`chunk_num > 64`) → Tier 1 declines (still
/// GQA-8-only, `esimd_attention_int4.cpp`) → **Tier 3 per-token accepts it**,
/// with the caller's `cs` formula holding `chunk_num` near 64 at any length.
/// So the real behavior past the ceiling is a silent drop to a path that
/// re-reads K/V once per q_head — roughly **6x the KV traffic** at GQA-6 —
/// not an error.
///
/// That is precisely why this stays a hard cap rather than being deleted: a
/// ~6x perf cliff with no admission signal to the caller is worse than a
/// clean, explained stop. DFlash2's round loop is budgeted against this
/// ceiling (see `dflash2_capped_max_length`) so a request that fits
/// `--max-ctx` but not the fast path stops cleanly at the ceiling with the
/// tokens it did produce, rather than sliding onto the slow tier unannounced.
///
/// Shape caveat: the cs=4096 rows exist only for the GQA-6 ladder, so this
/// constant describes Qwen3.8-27B's shape specifically. A DFlash2 draft
/// paired with a non-GQA-6 target would have a true fast-path ceiling of
/// `64 * 2048` and would cross onto the slow tier earlier than this constant
/// implies. That costs throughput, not correctness (the Tier-3 net accepts
/// every ratio now), but revisit this constant if such a pairing ships.
pub const FA_DECODE_MAX_ATTEND_LEN: usize = 64 * 4096;

/// `max_length` (absolute output position at which the round loop stops) for
/// a DFlash2 request, capped so no verify round can ever ask the FA decode
/// SDP ladder for an `attend_len` beyond [`FA_DECODE_MAX_ATTEND_LEN`].
///
/// A verify round is entered with `start <= max_length - 1` (the loop's
/// `start >= max_length` guard) and asks for `attend_len = start + width`, so
/// capping `max_length` at `FA_DECODE_MAX_ATTEND_LEN - width` keeps every
/// round's `attend_len <= FA_DECODE_MAX_ATTEND_LEN - 1`.
///
/// `uncapped` is the caller's own two-step derivation
/// (`(prompt_len + max_new_tokens).min(max_ctx - width)`) — this only ever
/// lowers it.
///
/// When it does lower it, the request silently stops with fewer tokens than
/// `max_tokens` and `finish_reason: "length"` — indistinguishable on the wire
/// from an ordinary max-tokens stop. That ambiguity is exactly what cost a
/// full debugging session to localize before this cap existed (#1354), so
/// log every time it actually bites.
pub fn dflash2_capped_max_length(uncapped: usize, width: usize) -> usize {
    let ceiling = FA_DECODE_MAX_ATTEND_LEN;
    let capped = uncapped.min(ceiling.saturating_sub(width));
    if capped < uncapped {
        tracing::warn!(
            event = "dflash2_max_length_capped_at_attend_ceiling",
            uncapped = uncapped,
            capped = capped,
            width = width,
            ceiling = ceiling,
            "DFlash2 round-loop max_length capped from {uncapped} to {capped} by the \
             FA-decode attend_len ceiling ({ceiling}) — this request will stop early \
             with finish_reason: \"length\" and fewer tokens than requested",
        );
    }
    capped
}

// ---------------------------------------------------------------------------
// Config + result
// ---------------------------------------------------------------------------

/// Configuration for a single `dflash2_generate` invocation. Mirrors
/// `DSparkGenerateConfig`'s shape (`spec_decode/dspark.rs`), minus the
/// markov/confidence-head fields DFlash2 has no equivalent of.
#[cfg(feature = "sycl")]
#[derive(Clone, Debug)]
pub struct DFlash2GenerateConfig {
    pub max_new_tokens: usize,
    /// Mask-token id to splat into the `width - 1` draft slots of each
    /// round's noise block (`DFlashWeights::mask_token_id` — ADR-009 A7,
    /// always the GGUF's `tokenizer.ggml.mask_token_id`, a real in-bounds
    /// row, never a `target_vocab_size` sentinel for a real DFlash2
    /// checkpoint; see the hard guard in `dflash2_generate` below).
    pub mask_token_id: u32,
    pub stop_token_ids: Vec<u32>,
    /// If set, cap session KV growth at this many positions. Defaults to
    /// `prompt_len + max_new_tokens + block_size` when `None`.
    pub max_context: Option<usize>,
    /// EOS token id — passed straight through to `fast_batched_verify_qwen`.
    pub eos_token_id: u32,
    /// ADR-016 Change 5: `true` when the caller's `thc_gpu` is a small,
    /// reused, WINDOWED buffer (local row 0 == `dflash_scratch`'s current
    /// `valid_ctx_len`, freshly written every round/priming-chunk) instead
    /// of the pre-Change-5 absolute-addressed buffer sized to hold the
    /// whole `max_ctx`. Threads straight through to every
    /// `dflash_forward(..., thc_relative_to_valid, ...)` call in the round
    /// loop below, and switches the per-round capture-write's
    /// `dst_row_start` from absolute (`start`) to local (`0`). Defaults
    /// `false` (existing/smoke-test callers, unchanged absolute `thc_gpu`).
    pub windowed_thc: bool,
}

#[cfg(feature = "sycl")]
pub struct DFlash2GenerateResult {
    /// Full output stream: prompt prefix followed by generated tokens.
    pub output_ids: Vec<u32>,
    /// Per-round count of accepted tokens, bonus-token-inclusive
    /// (`accept_len + 1` each) — same convention as `dspark.rs`'s
    /// `acceptance_lengths`. ADR-009 §8.2/R11: `mean_accept_len` MUST be
    /// derived from this vector's sum divided by `rounds`, never from
    /// `mean(accept_len)` (which would be off by exactly 1.0).
    pub acceptance_lengths: Vec<usize>,
    pub rounds: usize,
    /// ADR-017 018-3b R11: computed once, by `DFlash2SlotState::finalize`
    /// — the single implementation of the `sum(acceptance_lengths) / rounds`
    /// formula. Callers should read this field rather than re-deriving it.
    pub mean_accept_len: f64,
    /// The `on_round` hook returned `false`: the caller cancelled between rounds.
    pub cancelled: bool,
}

/// Length kept of an output of `output_len` ids: at most `prompt_len + max_new_tokens`, then cut after the stop id at
/// `stop_idx`. `DFlash2SlotState::finalize` and the per-round emission (`round_emit_range`) both cut with it, so the
/// ids emitted round by round are the ids of the final result.
pub fn dflash2_kept_len(
    output_len: usize,
    prompt_len: usize,
    max_new_tokens: usize,
    stop_idx: Option<usize>,
) -> usize {
    let len = (prompt_len + max_new_tokens).min(output_len);
    stop_idx.map_or(len, |i| len.min(i + 1))
}

/// Indices in the output of the ids one round commits, clipped to `kept_len`. `round_start` is the anchor's index
/// before the verify, `round_end` the bonus token's index after it.
pub fn round_emit_range(round_start: usize, round_end: usize, kept_len: usize) -> std::ops::Range<usize> {
    (round_start + 1).min(kept_len)..(round_end + 1).min(kept_len)
}

// ---------------------------------------------------------------------------
// Per-call scratch — reused across every round
//
// 018-3b Change C'-2: split into a per-session term (`thc_gpu`, the only
// field that must NOT be shared across concurrently in-flight requests —
// it holds one request's own target_hidden_cat capture) and a shared term
// (everything else: every field below is written and fully consumed inside
// a single round, so at N=1 sharing it changes nothing, and it's what a
// later pooling step needs pre-separated to share one instance across
// sessions). Still constructed together, in the same place, on every
// `dflash2_generate` call — this split does not yet make `DFlash2SharedScratch`
// engine-global/pooled (that's a later step); it is a pure type-level
// reorganization, byte-identical behavior at N=1.
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
pub struct DFlash2SessionScratch {
    /// `[max_ctx, n_extract * hidden]` BF16 on GPU — target_hidden_cat.
    /// Pre-allocated by the caller (`dspark::alloc_thc_gpu_bf16` — generic,
    /// not DSpark-specific despite the module it lives in) BEFORE the cold
    /// prefill runs, exactly as `dspark.rs`'s scratch documents. ADR-016
    /// Change 1: BF16, not F32 — DFlash2's `dflash_forward` call consumes
    /// this directly as `ThcRef::Bf16`, skipping the old per-call
    /// `tcat_bf16` cast entirely. This is the one field that carries this
    /// request's own private data (as opposed to `DFlash2SharedScratch`'s
    /// fields, each of which is written and fully consumed within a single
    /// round step) — it must stay per-session even once pooling lands.
    pub thc_gpu: DeviceBuffer<u16>,
}

#[cfg(feature = "sycl")]
pub struct DFlash2SharedScratch {
    /// `[width, hidden]` F32 on GPU — the noise block's embedding. Row 0
    /// (anchor) is rewritten every round via a device-side dequant-gather;
    /// rows `1..width` (the `width - 1` MASK slots) are written exactly
    /// once at setup and never touched again (ADR-009 A14: `width` rows
    /// total is what `dflash_forward` consumes as `q_len`, NOT `drafts`).
    noise_f32: DeviceBuffer<f32>,
    /// `[1]` i32 on GPU — the current round's anchor/mask token id, reused
    /// as the upload target for both the one-time mask gather and every
    /// round's anchor gather.
    accepted_id_dev: DeviceBuffer<i32>,
    /// `[drafts, hidden]` BF16 on GPU — `draft_hidden[1..width]` (the last
    /// `drafts = width - 1` rows) cast to BF16, feeding BOTH the target
    /// lm_head GEMM and the `selector_hidden_proj` GEMM below.
    sel_hidden_bf16: DeviceBuffer<u16>,
    /// `[drafts, vocab]` F32 on GPU — draft logits via the target's
    /// `output.weight` (quantized) batched GEMM, D2H'd once per round for
    /// host top-k harvesting (ADR-009 §4.5).
    draft_logits_gpu: DeviceBuffer<f32>,
    /// `[drafts, selector_rank]` F32 on GPU — `hidden_projection(sel_hidden)`
    /// (`hp` in ADR-009 §4.5/A18), D2H'd once per round for the host
    /// selector loop.
    hp_gpu: DeviceBuffer<f32>,
    /// ADR-010 §2.1 (task 1b) — device top-k output, `[drafts, selector_top_k]`.
    /// Replaces the 6.95 MB `draft_logits_gpu` D2H + host sort with
    /// `laiath_logprobs_topk_rows`. D2H'd once per round (448 B each).
    topk_ids_gpu: DeviceBuffer<i32>,
    topk_val_gpu: DeviceBuffer<f32>,
    /// `[drafts]` F32 on GPU — `laiath_logprobs_topk_rows`'s full-vocab
    /// log-sum-exp output. Computed unconditionally by the shared kernel;
    /// unused here (ADR-010 §2.1: do not fork the kernel to drop it).
    topk_lse_gpu: DeviceBuffer<f32>,
    /// R4-3b: one 4-byte-element region `[rows * (2*top_k + rank)]` for the solo non-oracle draft step: top-k ids at
    /// offset 0, values at `sel*k`, hp at `2*sel*k` (packed by `sel`), so one blocking D2H of
    /// `sel*(2*k + rank)` elements replaces three. The batched path and the host top-k oracle keep their own buffers.
    stage_gpu: DeviceBuffer<u32>,
    /// WP-S2q5 (RT-S2D-5): one `[width, hidden]` f32 noise block per co-batch slot position
    /// (`max_n_sessions` of them), allocated once here instead of per call by
    /// `dflash2_draft_step_batched`. Rows `1..width` carry the MASK fan-out (written once in `alloc`);
    /// row 0 (the anchor) is rewritten every call by `df2b_fill_noise`.
    slot_noise: Vec<DeviceBuffer<f32>>,
}

/// Per-call noise preparation of the batched draft for group position `i`: anchor embedding gather into row 0 of
/// `scratch.slot_noise[i]` (rows `1..` already hold the MASK fan-out). Allocates no device buffer.
#[cfg(feature = "sycl")]
fn df2b_fill_noise(
    scratch: &DFlash2SharedScratch, i: usize, anchor_id: u32, embd_dtype: u32, token_embd_base: *const u8, hidden: usize,
) -> Result<()> {
    let noise = scratch.slot_noise.get(i)
        .ok_or_else(|| anyhow!("dflash2 (batched): group position {i} >= {} slot noise buffers", scratch.slot_noise.len()))?;
    scratch.accepted_id_dev.copy_from_host(&[anchor_id as i32])
        .map_err(|e| anyhow!("dflash2 (batched) session {i}: anchor id h2d: {e:?}"))?;
    gather_embed_row(embd_dtype, token_embd_base, scratch.accepted_id_dev.as_ptr(), noise.as_mut_ptr(), hidden as i32)
        .map_err(|e| anyhow!("dflash2 (batched) session {i}: anchor embed gather: {e:?}"))
}

#[cfg(feature = "sycl")]
impl DFlash2SharedScratch {
    /// Allocates every shared-tier buffer AND performs the one-time MASK
    /// setup (embedding gather + D2D fan-out to `noise_f32` rows
    /// `1..width`) that `dflash2_generate` used to do inline right after
    /// constructing the (pre-split) scratch. Hoisting it into the
    /// constructor is behavior-identical today (both call sites run this
    /// exactly once, immediately after allocation, before the round loop)
    /// but means a later step that hoists this `alloc()` call itself to
    /// engine-init time (making this truly engine-global/shared across
    /// requests) carries the MASK setup along automatically, with no
    /// further logic change needed there.
    ///
    /// `max_n_sessions` (ADR-018 real-batching): the drafts-tier buffers
    /// (`sel_hidden_bf16`/`draft_logits_gpu`/`hp_gpu`/`topk_*`) are sized
    /// for `max_n_sessions * drafts` rows instead of just `drafts`, so
    /// `dflash2_draft_step_batched`'s co-batch group can run the lm_head
    /// GEMM/top-k as ONE call across all `n` sessions' rows. `1` (every
    /// non-batched caller — `dflash2_generate`'s single-session bypass,
    /// `step_dflash2_draft`'s per-session sequential loop before this task)
    /// is byte-identical to the pre-batching sizing.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc(
        width: usize,
        drafts: usize,
        max_n_sessions: usize,
        hidden: usize,
        vocab: usize,
        selector_rank: usize,
        selector_top_k: usize,
        embd_dtype: u32,
        token_embd_base: *const u8,
        mask_token_id: u32,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let max_n_sessions = max_n_sessions.max(1);
        let noise_f32 = gpu.alloc::<f32>(width * hidden)
            .map_err(|e| anyhow!("dflash2 noise_f32 alloc: {e:?}"))?;
        let mask_embed = gpu.alloc::<f32>(hidden)
            .map_err(|e| anyhow!("dflash2 mask_embed alloc: {e:?}"))?;
        let accepted_id_dev = gpu.alloc::<i32>(1)
            .map_err(|e| anyhow!("dflash2 accepted_id_dev alloc: {e:?}"))?;
        let max_rows = max_n_sessions * drafts.max(1);
        let sel_hidden_bf16 = gpu.alloc::<u16>(max_rows * hidden)
            .map_err(|e| anyhow!("dflash2 sel_hidden_bf16 alloc: {e:?}"))?;
        let draft_logits_gpu = gpu.alloc::<f32>(max_rows * vocab)
            .map_err(|e| anyhow!("dflash2 draft_logits_gpu alloc: {e:?}"))?;
        let hp_gpu = gpu.alloc::<f32>(max_rows * selector_rank)
            .map_err(|e| anyhow!("dflash2 hp_gpu alloc: {e:?}"))?;
        let topk_ids_gpu = gpu.alloc::<i32>(max_rows * selector_top_k)
            .map_err(|e| anyhow!("dflash2 topk_ids_gpu alloc: {e:?}"))?;
        let topk_val_gpu = gpu.alloc::<f32>(max_rows * selector_top_k)
            .map_err(|e| anyhow!("dflash2 topk_val_gpu alloc: {e:?}"))?;
        let topk_lse_gpu = gpu.alloc::<f32>(max_rows)
            .map_err(|e| anyhow!("dflash2 topk_lse_gpu alloc: {e:?}"))?;
        let stage_gpu = gpu.alloc::<u32>(max_rows * (2 * selector_top_k + selector_rank))
            .map_err(|e| anyhow!("dflash2 stage_gpu alloc: {e:?}"))?;

        // ---- ONE-TIME setup: MASK-token embedding, device-resident,
        //      gathered exactly once for the whole call (same pattern as
        //      dspark.rs). ----
        {
            let mask_id_host = [mask_token_id as i32];
            accepted_id_dev.copy_from_host(&mask_id_host)
                .map_err(|e| anyhow!("dflash2 mask id upload: {e:?}"))?;
            gather_embed_row(
                embd_dtype, token_embd_base, accepted_id_dev.as_ptr(),
                mask_embed.as_mut_ptr(), hidden as i32,
            )?;
        }
        // Fan the mask embedding out to `noise_f32`'s rows `1..width`
        // (`drafts` rows) ONCE — never touched again (only row 0, the
        // anchor, is rewritten every round in `dflash2_generate`'s loop).
        // ADR-009 A14: `width` rows total, not `drafts` — row 0 is the
        // anchor, rows `1..width` are the `drafts` mask slots
        // `dflash_forward`'s `q_len=width` call expects.
        for row in 1..width {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    noise_f32.as_mut_ptr().add(row * hidden) as *mut u8,
                    mask_embed.as_ptr() as *const u8,
                    (hidden * std::mem::size_of::<f32>()) as i64,
                )
            };
            if rc != 0 { bail!("dflash2: mask_embed D2D fan-out to noise row {row} failed (rc={rc})"); }
        }

        // Per-slot noise blocks of the batched draft (WP-S2q5): MASK rows copied once from `noise_f32`.
        let mut slot_noise: Vec<DeviceBuffer<f32>> = Vec::with_capacity(max_n_sessions);
        for s in 0..max_n_sessions {
            let b = gpu.alloc::<f32>(width * hidden)
                .map_err(|e| anyhow!("dflash2 slot_noise[{s}] alloc: {e:?}"))?;
            if width > 1 {
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                        b.as_mut_ptr().add(hidden) as *mut u8,
                        noise_f32.as_ptr().add(hidden) as *const u8,
                        ((width - 1) * hidden * std::mem::size_of::<f32>()) as i64,
                    )
                };
                if rc != 0 { bail!("dflash2: slot_noise[{s}] mask rows D2D failed (rc={rc})"); }
            }
            slot_noise.push(b);
        }

        // `mask_embed` is only needed for the fan-out above; not stored,
        // drops here at end of scope.
        Ok(Self {
            noise_f32, accepted_id_dev,
            sel_hidden_bf16, draft_logits_gpu, hp_gpu,
            topk_ids_gpu, topk_val_gpu, topk_lse_gpu, stage_gpu, slot_noise,
        })
    }
}

/// Device-side dequant-gather dispatch for `token_embd.weight`. Duplicated
/// from `dspark.rs`'s private helper of the same name/shape rather than
/// exported+shared, matching this ADR's own "near-duplicate round
/// scaffolding" call (§4.6) for the sibling driver as a whole.
#[cfg(feature = "sycl")]
pub(crate) fn gather_embed_row(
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
            13 => klr_dequant::laiath_dequant_gather_row_q5_k(token_embd_base, tok_ptr, dst, hidden),
            _ => bail!("dflash2: dequant_gather not implemented for token_embd dtype {embd_dtype}"),
        }
    };
    if rc != 0 {
        bail!("dflash2: dequant_gather_row failed (dtype={embd_dtype}, rc={rc})");
    }
    if embd_dtype == 13 {
        crate::model::kernels::kernel_tier_once("df2_embed_gather", "q5_k", "fast");
    }
    Ok(())
}

/// Device top-k of `draft_logits_gpu` rows into the `ids_out` / `vals_out` device pointers (`rows * k` elements each:
/// `topk_ids_gpu`/`topk_val_gpu` on the batched path, `stage_gpu` slices on the solo path, R4-3b / RT-113).
/// q4m_dec D (12-22): DF2 subset-vocabulary draft head. `LAIATH_DF2_DRAFT_VOCAB=<file>` (u32 LE token ids, any order;
/// default unset = full head) makes the draft lm_head GEMM + top-k run over those rows of the target `output.weight`
/// only, gathered ONCE into a compact Q8_0 SOA copy (same per-row bytes, same SOA kernel, so each kept row's logit is
/// bit-identical to the full head's). The top-k returns compact indices; they are mapped back to token ids on the host
/// before `candidate_selector_select`. Draft-only: the verify decides every emitted token, so output is unchanged and
/// only acceptance can move (tokens outside the subset can no longer be proposed). The EOS id and the trailing
/// special-token block are always added. Solo (non-batched, non-oracle) path, Q8_0 SOA output weight only.
#[cfg(feature = "sycl")]
pub(crate) struct Df2SubsetHead {
    scales: DeviceBuffer<u8>,
    values: DeviceBuffer<u8>,
    ids: Vec<u32>,
}

#[cfg(feature = "sycl")]
static DF2_SUBSET_HEAD: std::sync::Mutex<Option<Option<Df2SubsetHead>>> = std::sync::Mutex::new(None);

/// q4m-dec-H `LAIATH_H_DRAFT_HEAD_DPAS=1` (read once; default off): the subset draft head (`LAIATH_DF2_DRAFT_VOCAB`)
/// runs the dGPU XMX m-row Q8_0 kernel (`laiath_q8_0_dpas_rows_bf16in`, one pass over the weight, m-flat cost; row r
/// independent of `sel`) instead of the SOA matvec, whose cost grows with `sel` (verify width 6-8). Draft logits only
/// (proposal side; the verify decides the output): tolerance vs the SOA head, accept checked e2e. Falls back on -5.
#[cfg(feature = "sycl")]
fn df2_head_dpas() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_H_DRAFT_HEAD_DPAS").is_ok_and(|v| v == "1"))
}

#[cfg(feature = "sycl")]
fn df2_subset_build(weights: &ModelWeights, eos: u32, gpu: &GpuDevice) -> Option<Df2SubsetHead> {
    let path = std::env::var("LAIATH_DF2_DRAFT_VOCAB").ok().filter(|p| !p.is_empty() && p != "0")?;
    let (vocab, hidden) = (weights.vocab_size, weights.hidden_size);
    let (sc, va) = match &weights.output_kq_soa {
        Some(crate::model::weights::KQuantSoa::Q8_0 { scales, values })
            if weights.output_dtype == 8 && hidden % 32 == 0 && values.len() >= vocab * hidden => (scales, values),
        _ => { eprintln!("[dflash2] LAIATH_DF2_DRAFT_VOCAB ignored: output weight is not Q8_0 SOA"); return None; }
    };
    let raw = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => { eprintln!("[dflash2] LAIATH_DF2_DRAFT_VOCAB {path}: {e}"); return None; }
    };
    let mut ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .filter(|&t| (t as usize) < vocab).collect();
    ids.push(eos);
    let tail_lo = std::env::var("LAIATH_DF2_DRAFT_VOCAB_TAIL").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(248044);
    ids.extend((tail_lo.min(vocab)..vocab).map(|t| t as u32));
    ids.sort_unstable();
    ids.dedup();
    if df2_head_dpas() {
        // q4m-dec-H: the XMX m-row Q8_0 kernel needs nrows % 64 == 0 -> pad the subset with the lowest ids not in it
        // (real vocabulary rows, mapped back through `ids` like every other row; at most 63 extra candidates).
        let set: std::collections::HashSet<u32> = ids.iter().copied().collect();
        let need = (64 - ids.len() % 64) % 64;
        let extra: Vec<u32> = (0..vocab as u32).filter(|t| !set.contains(t)).take(need).collect();
        ids.extend(extra);
        ids.sort_unstable();
    }
    let n = ids.len();
    if n == 0 || n >= vocab { return None; }
    let (sb, vb) = (hidden / 32 * 2, hidden);
    let mut hs = vec![0u8; vocab * sb];
    let mut hv = vec![0u8; vocab * vb];
    if sc.copy_to_host(&mut hs).is_err() || va.copy_to_host(&mut hv).is_err() { return None; }
    let mut gs = Vec::with_capacity(n * sb);
    let mut gv = Vec::with_capacity(n * vb);
    for &t in &ids {
        let t = t as usize;
        gs.extend_from_slice(&hs[t * sb..(t + 1) * sb]);
        gv.extend_from_slice(&hv[t * vb..(t + 1) * vb]);
    }
    let scales = gpu.alloc::<u8>(gs.len()).ok()?;
    let values = gpu.alloc::<u8>(gv.len()).ok()?;
    if scales.copy_from_host(&gs).is_err() || values.copy_from_host(&gv).is_err() { return None; }
    eprintln!("[dflash2] subset draft head: {n} of {vocab} rows ({} MB) from {path}", (gs.len() + gv.len()) >> 20);
    Some(Df2SubsetHead { scales, values, ids })
}

/// S1/perf t267: `k == 16` (the Qwen4-35B-A3B drafter's `selector_top_k`)
/// takes `laiath_topk_rows_k16` (multi-WG per row, no unused log-sum-exp),
/// whose ids/values are bit-identical to `laiath_logprobs_topk_rows`; any other
/// `k` keeps `laiath_logprobs_topk_rows`. Both arms write the given pointers. Returns the kernel rc.
#[cfg(feature = "sycl")]
unsafe fn draft_topk(
    scratch: &DFlash2SharedScratch, vocab: usize, k: usize, rows: usize, ids_out: *mut i32, vals_out: *mut f32,
) -> i32 {
    if k == 16 {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_topk_rows_k16(
                scratch.draft_logits_gpu.as_ptr(), vocab as i32, k as i32,
                ids_out, vals_out,
                rows as i32,
            )
        };
        if rc != 1 {
            return rc;
        }
    }
    unsafe {
        laiath_kernels::elementwise_q4_0::laiath_logprobs_topk_rows(
            scratch.draft_logits_gpu.as_ptr(), vocab as i32,
            /*eos_id=*/ 0, /*mask_eos=*/ 0,
            k as i32,
            scratch.topk_lse_gpu.as_mut_ptr(),
            ids_out,
            vals_out,
            rows as i32,
        )
    }
}

// ---------------------------------------------------------------------------
// Host top-k harvesting (ADR-009 §4.5) — plain sort-and-take per row.
// ---------------------------------------------------------------------------

/// Per-row top-`k` (value, id) harvest over `[rows, vocab]` host logits.
/// Order among the `k` results is irrelevant to `candidate_selector_select`
/// (it scans all `k` candidates for the max score), so a plain full sort
/// per row is used rather than a partial-select — `rows` is `drafts` (7),
/// so this is 7 sorts of `vocab` (~248k) elements per round, matching the
/// ADR's own "correctness over micro-optimization" Phase-1 call.
#[cfg(feature = "sycl")]
fn host_topk(logits: &[f32], rows: usize, vocab: usize, k: usize) -> (Vec<f32>, Vec<u32>) {
    let mut unary = vec![0f32; rows * k];
    let mut candidates = vec![0u32; rows * k];
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut idx: Vec<u32> = (0..vocab as u32).collect();
        idx.sort_unstable_by(|&a, &b| {
            row[b as usize].partial_cmp(&row[a as usize]).unwrap().then(a.cmp(&b))
        });
        for j in 0..k {
            let id = idx[j];
            unary[r * k + j] = row[id as usize];
            candidates[r * k + j] = id;
        }
    }
    (unary, candidates)
}

// ---------------------------------------------------------------------------
// CandidateSelector (ADR-009 §4.5/A18) — host-side sequential greedy path.
// ---------------------------------------------------------------------------

/// `verify_dflash2_conv_selector_numpy.py::candidate_selector_select_np`
/// (bit-exact against the real trained codebooks + torch reference, ADR-009
/// §7 stage 6). `hp` is `[t, rank]` (`hidden_projection(sel_hidden)`,
/// already computed on-device and D2H'd — NOT recomputed here from raw
/// `hidden`, since the caller already has the device GEMM result; this is
/// the one deliberate signature deviation from the ADR's illustrative Rust
/// sketch, see this task's report). `unary`/`candidates` are `[t, top_k]`
/// from `host_topk`. `pred_cb`/`succ_cb` are `[vocab, rank]` host f32
/// (`DFlashWeights::selector_pred_cb`/`selector_succ_cb`).
fn g_sel_prefetch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G_SEL_PF").is_ok_and(|v| v == "1"))
}

fn g4_sel_ilp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G4_SEL_ILP").is_ok_and(|v| v == "1"))
}

/// `dots[k] = sum_r succ_cb[cands[k]][r] * pred[r]`, every k summed in r order from -0.0 (== `Iterator::sum`), 8
/// candidates' chains interleaved per pass.
fn sel_dots_ilp(cands: &[u32], succ_cb: &[f32], pred: &[f32], rank: usize, dots: &mut [f32]) {
    const W: usize = 8;
    let mut k0 = 0usize;
    while k0 < cands.len() {
        let n = (cands.len() - k0).min(W);
        let mut rows: [&[f32]; W] = [&[]; W];
        for j in 0..W {
            let c = cands[k0 + j.min(n - 1)] as usize;
            rows[j] = &succ_cb[c * rank..(c + 1) * rank];
        }
        let mut acc = [-0.0f32; W];
        for r in 0..rank {
            let p = pred[r];
            for j in 0..W {
                acc[j] += rows[j][r] * p;
            }
        }
        dots[k0..k0 + n].copy_from_slice(&acc[..n]);
        k0 += n;
    }
}

#[cfg(feature = "sycl")]
fn candidate_selector_select(
    hp: &[f32],
    unary: &[f32],
    candidates: &[u32],
    anchor_id: u32,
    pred_cb: &[f32],
    succ_cb: &[f32],
    rank: usize,
    top_k: usize,
    t: usize,
) -> Vec<u32> {
    let mut predecessor = anchor_id as usize;
    let mut path = vec![0u32; t];
    let mut pred_vec = vec![0f32; rank];
    // q4m_dec G (`LAIATH_G_SEL_PF=1`, default off): the t * top_k successor rows (random rows of a [vocab, rank] f32
    // codebook, mostly cache misses) are prefetched up front, so their misses overlap instead of serialising in the
    // chain below; same arithmetic, same result.
    #[cfg(target_arch = "x86_64")]
    if g_sel_prefetch() {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        for &c in candidates.iter().take(t * top_k) {
            let row = &succ_cb[c as usize * rank..(c as usize + 1) * rank];
            for off in (0..rank).step_by(16) {
                // SAFETY: prefetch of an in-bounds address; no memory is read architecturally.
                unsafe { _mm_prefetch(row.as_ptr().add(off) as *const i8, _MM_HINT_T0) };
            }
        }
    }
    // q4m_dec G4 (`LAIATH_G4_SEL_ILP=1`, default off): the top_k dot products of one step run as 8 interleaved
    // accumulator chains (lane j = candidate j, each chain still sums r = 0..rank in order starting at -0.0, exactly
    // what `Iterator::sum` does) instead of one dependent add chain after another (~4 cycles per add). Same IEEE ops
    // per candidate in the same order -> bit-identical scores and path.
    let ilp = g4_sel_ilp();
    let mut dots = vec![0f32; top_k];
    for ti in 0..t {
        let hp_row = &hp[ti * rank..(ti + 1) * rank];
        let pred_row = &pred_cb[predecessor * rank..(predecessor + 1) * rank];
        for r in 0..rank {
            pred_vec[r] = pred_row[r] * hp_row[r];
        }
        if ilp {
            let cands = &candidates[ti * top_k..(ti + 1) * top_k];
            sel_dots_ilp(cands, succ_cb, &pred_vec, rank, &mut dots);
            let mut best_idx = 0usize;
            let mut best_score = f32::MIN;
            for k in 0..top_k {
                let score = unary[ti * top_k + k] + dots[k];
                if score > best_score {
                    best_score = score;
                    best_idx = k;
                }
            }
            predecessor = candidates[ti * top_k + best_idx] as usize;
            path[ti] = predecessor as u32;
            continue;
        }
        let mut best_idx = 0usize;
        let mut best_score = f32::MIN;
        for k in 0..top_k {
            let cand = candidates[ti * top_k + k] as usize;
            let succ_row = &succ_cb[cand * rank..(cand + 1) * rank];
            let dot: f32 = (0..rank).map(|r| succ_row[r] * pred_vec[r]).sum();
            let score = unary[ti * top_k + k] + dot;
            if score > best_score {
                best_score = score;
                best_idx = k;
            }
        }
        predecessor = candidates[ti * top_k + best_idx] as usize;
        path[ti] = predecessor as u32;
    }
    path
}

// ---------------------------------------------------------------------------
// 018-3b Step 2 — scheduler round-interleaving.
//
// `dflash2_generate`'s round loop is split at the host-selector boundary
// (ADR-017 018-3b design, R1): `dflash2_draft_step` runs everything from the
// top of a round through `candidate_selector_select`, producing `chosen`/
// `block_ids_final` as host `Vec`s stored on `DFlash2SlotState`; that is the
// only point at which the round can be interrupted, because `dflash_forward`
// returns a borrow tied to `DFlashRoundScratch`'s lifetime that must not
// survive past the draft step. `dflash2_verify_step` runs everything from
// `pos_start` through commit/rollback/stop-scan and decides the next phase.
// Still N=1 here (`max_concurrent == 1` unchanged) — this is purely an
// internal state-machine restructuring of the existing loop body, driven by
// a `while`-style stepper in `dflash2_generate` below instead of one inline
// loop, so the shape matches what a future multi-session scheduler needs
// without yet doing anything about concurrency.
// ---------------------------------------------------------------------------

/// Phase of one `DFlash2SlotState`'s round state machine.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2Phase {
    /// Ready to run `dflash2_draft_step` for the next round (or, if
    /// `start >= max_length`, generation is already complete).
    ReadyToDraft,
    /// Draft step produced `chosen`/`block_ids_final`; ready to run
    /// `dflash2_verify_step`.
    ReadyToVerify,
    /// Generation finished (stop token hit or `start >= max_length`).
    Done,
}

/// Per-request state carried across `dflash2_draft_step`/`dflash2_verify_step`
/// calls. Modeled on `MtpSlotState` (`mtp_scratch_pool.rs`), adapted to
/// DFlash2's round shape (draft-forward -> lm_head+hp -> topk -> host select
/// -> verify -> accept/rollback -> commit) instead of MTP's.
#[cfg(feature = "sycl")]
pub struct DFlash2SlotState {
    /// Pool slot index into `DFlashScratchPool` (`018-3b Step 3a`). A real
    /// per-session pool index now that `state.rs`'s scheduler-slot admission
    /// path (018-3b Step 3b-i) acquires a handle and threads it through —
    /// no longer hardcoded to 0 (that was accurate only for the synchronous
    /// N=1 bypass's own solo-slot-0 usage in `dflash2_generate`).
    pub scratch_index: usize,
    pub phase: DFlash2Phase,
    /// Host state carried across the draft -> verify boundary (R1's split
    /// point): the draft's chosen candidate ids and the resulting verify
    /// block (`[anchor, chosen...]`).
    pub chosen: Vec<u32>,
    pub block_ids_final: Vec<u32>,
    /// `session.pos` at verify entry, needed by `rollback_gdn_to_committed`.
    pub pos_start: usize,
    /// `start` as of this round's draft step (`thc` row count / context
    /// length fed to `dflash_forward`) — carried to the verify step purely
    /// for the diagnostic `[dflash2] round ...` print's `ctx=`/`win_start=`
    /// fields, matching the pre-split loop's use of the same local.
    pub ctx_len: usize,
    /// Persistent across the whole generation.
    pub output_ids: Vec<u32>,
    pub start: usize,
    pub rounds: usize,
    pub acceptance_lengths: Vec<usize>,
    pub stop_hit: Option<usize>,
    /// Per-request config (split out of the old `DFlash2GenerateConfig` per
    /// ADR-017 018-3b R7 — these are genuinely per-request; engine-wide
    /// constants like `mask_token_id`/`eos_token_id` stay off this struct,
    /// threaded through `DFlash2RoundCtx` instead).
    pub max_new_tokens: usize,
    pub max_length: usize,
    pub prompt_len: usize,
    pub stop_token_ids: Vec<u32>,
    pub windowed_thc: bool,
    /// Diagnostic (LAIATH_DFLASH2_SNAP). Pure host-side per-round hashes of
    /// the host-side candidate-selection chain (hp/unary/candidates/chosen/
    /// posterior) plus accept_len. Zero GPU cost — no dispatches, no D2H,
    /// cannot mask. Tests an assumption never previously checked: that the
    /// HOST-side candidate-selection code is itself deterministic, not just
    /// the GPU kernels.
    /// (round, hp_hash, unary_hash, cand_hash, chosen_hash, posterior_hash, accept_len)
    pub snap_host_chain: Vec<(usize, u64, u64, u64, u64, u64, usize)>,
    /// Draft-step half of one round's `snap_host_chain` entry — set by
    /// `dflash2_draft_step`, completed and drained into `snap_host_chain` by
    /// `dflash2_verify_step` once `posterior`/`accept_len` are known
    /// (`dflash2_draft_step` and `dflash2_verify_step` are not naturally
    /// co-located, so the single entry per round is assembled across the two
    /// step functions rather than in one place).
    pub snap_host_chain_pending: Option<(usize, u64, u64, u64, u64)>,
}

#[cfg(feature = "sycl")]
impl DFlash2SlotState {
    /// ADR-017 018-3b R11: the single implementation of the accept-length
    /// output truncation + `mean_accept_len` formula. `mean_accept_len =
    /// sum(acceptance_lengths) / rounds` (bonus-token-inclusive), NEVER
    /// `mean(accept_len)` — that would be off by exactly 1.0. Called from
    /// both `dflash2_generate`'s synchronous bypass and (once a scheduler
    /// completion path exists) the multi-session driver, so there is
    /// exactly one place this formula and the output-truncation logic can
    /// drift.
    pub fn finalize(self) -> DFlash2GenerateResult {
        let DFlash2SlotState {
            mut output_ids, rounds, acceptance_lengths, stop_hit, max_new_tokens, prompt_len, ..
        } = self;
        let kept_len = dflash2_kept_len(output_ids.len(), prompt_len, max_new_tokens, stop_hit);
        output_ids.truncate(kept_len);
        let total_produced: usize = acceptance_lengths.iter().sum();
        let mean_accept_len = if rounds > 0 { total_produced as f64 / rounds as f64 } else { 0.0 };
        DFlash2GenerateResult { output_ids, acceptance_lengths, rounds, mean_accept_len, cancelled: false }
    }
}

/// Config/weight refs constant for the whole call, shared by both step
/// functions. Not part of `DFlash2SlotState` because none of it is
/// per-request-mutable state — it's `dflash2_generate`'s locals re-packaged
/// so the two step functions don't need a dozen individual parameters each.
#[cfg(feature = "sycl")]
pub struct DFlash2RoundCtx<'a> {
    width: usize,
    /// Rows the qwen4moe solo verify runs (C-WIDTH); the draft keeps `width`/`drafts`. Equals `width` elsewhere.
    /// `pub` for the adaptive-width tests (t290 U19 sets it from outside the crate); the round loop owns it otherwise.
    pub verify_width: usize,
    drafts: usize,
    hidden: usize,
    vocab: usize,
    selector_rank: usize,
    selector_top_k: usize,
    embd_dtype: u32,
    host_topk_oracle: bool,
    eos_token_id: u32,
    sliding_window: Option<usize>,
    target_layers: &'a [usize],
    selector_hidden_proj: &'a DeviceBuffer<u16>,
    pred_cb: &'a [f32],
    succ_cb: &'a [f32],
    /// WP-S1p12: `dflash2_draft_step` fills `chain_conf` only when set (the confidence cut or `LAIATH_DFLASH2_CONF_DIAG`).
    /// `dflash2_generate` sets it after the controller tune is known; `from_weights` leaves it off.
    conf_on: bool,
    /// Chain confidence `c_j` of the draft step's `chosen` (see `dflash2_adapt::chain_conf`), written by the solo draft
    /// step when `conf_on`; cleared by the lookup branch (RT-114). Held here, not on `DFlash2SlotState`, so no
    /// out-of-crate `DFlash2SlotState` literal changes.
    chain_conf: std::sync::Mutex<Vec<f32>>,
    /// Device logits rows of the solo qwen4moe verify of a sampled or logprobs request, grow-only; `None` until the
    /// first such round. Held here for the same reason as `chain_conf`.
    q4m_rows_dev: std::sync::Mutex<Option<DeviceBuffer<f32>>>,
    /// Verbose-log only (`LAIATH_DFLASH2_VERBOSE`): the draft ctx's `win_floor` per `scratch_index`, written by the
    /// draft steps (the verify steps have no ctx), read by the `[dflash2] round` prints.
    win_floors: std::sync::Mutex<std::collections::HashMap<usize, usize>>,
}

#[cfg(feature = "sycl")]
impl<'a> DFlash2RoundCtx<'a> {
    /// ADR-017 018-3b R8: bundles the same validation
    /// `dflash2_generate` performs inline (verify-width range,
    /// `target_layer_ids` shape, selector fields present) behind one
    /// constructor, so a caller in a different crate (`laiath-engine`'s
    /// `state.rs`, once the scheduler wiring lands) never has to duplicate
    /// that validation or reach into `DFlashWeights`'s borrow-heavy fields
    /// itself. `eos_token_id` is the only field not derivable from
    /// `draft`/`weights` alone (it's a tokenizer property, not a draft/target
    /// weights property), so it's taken as a parameter.
    pub fn from_weights(
        draft: &'a DFlashWeights,
        weights: &ModelWeights,
        eos_token_id: u32,
    ) -> Result<Self> {
        let width = draft.block_size; // ADR-009 A14: block_size IS the verify width.
        if !dflash2_width_admitted(weights.config.arch_tag(), width) {
            let max_w = dflash2_max_block_size(weights.config.arch_tag());
            bail!(
                "dflash2 verify width {width} (draft.block_size) must be in [2, {max_w}] — 8 is this \
                 codebase's existing MTP/DSpark verify-width ceiling (qwen_mtp_draft_size clamp, \
                 laiath-engine/src/state.rs; a muse-glimmer target admits up to 16); ADR-009 §4.7/R2 \
                 forbids reusing DSpark's `+1` convention here"
            );
        }
        let drafts = width - 1;
        let target_layers: &'a [usize] = &draft.target_layer_ids;
        if target_layers.len() != 5 || target_layers.iter().any(|&il| il >= 64) {
            bail!(
                "dflash2: target_layer_ids {target_layers:?} must have exactly 5 entries, all < 64 \
                 (ADR-009 §4.7)"
            );
        }
        let selector_rank = draft.config.selector_rank
            .ok_or_else(|| anyhow!("dflash2: draft.config.selector_rank missing"))?;
        let selector_top_k = draft.config.selector_top_k
            .ok_or_else(|| anyhow!("dflash2: draft.config.selector_top_k missing"))?;
        let selector_hidden_proj = draft.selector_hidden_proj.as_ref()
            .ok_or_else(|| anyhow!("dflash2: draft.selector_hidden_proj missing — not a DFlash2 draft?"))?;
        let pred_cb = draft.selector_pred_cb.as_ref()
            .ok_or_else(|| anyhow!("dflash2: draft.selector_pred_cb missing — not a DFlash2 draft?"))?;
        let succ_cb = draft.selector_succ_cb.as_ref()
            .ok_or_else(|| anyhow!("dflash2: draft.selector_succ_cb missing — not a DFlash2 draft?"))?;
        let embd_dtype = crate::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
        let host_topk_oracle = laiath_diag::diag_env!("LAIATH_DFLASH2_HOST_TOPK").ok().as_deref() == Some("1");
        Ok(Self {
            width, verify_width: width, drafts, hidden: weights.hidden_size, vocab: weights.vocab_size,
            selector_rank, selector_top_k, embd_dtype, host_topk_oracle, eos_token_id,
            sliding_window: draft.config.sliding_window,
            target_layers, selector_hidden_proj, pred_cb, succ_cb,
            conf_on: false, chain_conf: std::sync::Mutex::new(Vec::new()), win_floors: Default::default(),
            q4m_rows_dev: std::sync::Mutex::new(None),
        })
    }
}

/// Everything from the top of one round through `candidate_selector_select`
/// (ADR-017 018-3b design). Ends with `chosen`/`block_ids_final` stored on
/// `slot`, phase advanced to `ReadyToVerify`. Never called when
/// `slot.start >= slot.max_length` (the driver checks that before calling).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_draft_step(
    draft: &DFlashWeights,
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratch: &DFlash2SessionScratch,
    scratch: &DFlash2SharedScratch,
    dflash_ctx: &mut DFlashCtxCache,
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
    slot: &mut DFlash2SlotState,
) -> Result<()> {
    use laiath_kernels::{elementwise, elementwise_q4_0, onednn};

    slot.rounds += 1;
    laiath_kernels::trace::g_set_phase(1);
    let ctx_len = slot.start; // thc rows = positions 0..start-1
    slot.ctx_len = ctx_len;
    rctx.win_floors.lock().unwrap().insert(slot.scratch_index, dflash_ctx.win_floor());

    // ---- 1+2. Noise block row 0 (anchor = last-committed token) ----
    let anchor_id_host = [slot.output_ids[slot.start] as i32];
    if !g_anchor_async(&scratch.accepted_id_dev, anchor_id_host[0]) {
        scratch.accepted_id_dev.copy_from_host(&anchor_id_host)
            .map_err(|e| anyhow!("round {}: anchor id h2d: {e:?}", slot.rounds))?;
    }
    gather_embed_row(
        rctx.embd_dtype, weights.token_embd.as_ptr(), scratch.accepted_id_dev.as_ptr(),
        scratch.noise_f32.as_mut_ptr(), rctx.hidden as i32,
    ).map_err(|e| anyhow!("round {}: anchor embed gather: {e:?}", slot.rounds))?;

    // Diagnostic (LAIATH_DFLASH2_SNAP): rounds 1-2 pre-norm input chain,
    // tap P1 (`noise`) — hash the noise block's embedding right after the
    // anchor gather writes it. See `DFlashRoundScratch::snap_prenorm`'s doc.
    // Async only (`dev_hash_u16`) — no sync, no D2H.
    if df2_snap_enabled() && slot.rounds <= 2 {
        if let Some(pbuf) = dflash_round.snap_prenorm.as_ref() {
            let base = ((slot.rounds - 1) * 6) as i32;
            laiath_kernels::gpu::dev_hash_u16(
                scratch.noise_f32.as_ptr() as *const u16,
                (rctx.width * rctx.hidden * 2) as i64,
                pbuf.as_mut_ptr(), base,
            );
        }
    }

    // ---- 3+4. Draft forward: dflash_forward(q_len=width) -> [width, hidden].
    //          The +/-2048 window slice and GroupedDynamicCausalConv are
    //          both transparent inside dflash_forward (ADR-009 tasks 9/10).
    //
    //          R1: this borrow is tied to `dflash_round`'s lifetime and MUST
    //          be fully consumed before this function returns — it cannot be
    //          stored on `slot` across a scheduler tick. ----

    // Diagnostic (LAIATH_DFLASH2_SNAP): snapshot the `thc` rows the draft is
    // about to consume this round, BEFORE `dflash_forward` touches anything
    // — zero synchronization, see `DFlashRoundScratch::snap_thc`'s doc. In
    // windowed-thc mode (`slot.windowed_thc`) `session_scratch.thc_gpu` only
    // ever holds this round's not-yet-ingested rows at local offset 0 (see
    // `dflash_forward`'s `thc_relative_to_valid` doc), clamped to the
    // buffer's actual allocated row capacity; in absolute mode it holds
    // every row `[0, ctx_len)` so the last `DF2_SNAP_ROWS` valid rows are
    // captured instead.
    if df2_snap_enabled() {
        let n_extract = rctx.target_layers.len();
        let row_stride = n_extract * rctx.hidden;
        let (src_row0, nrows) = if slot.windowed_thc {
            let cap_rows = session_scratch.thc_gpu.len() / row_stride;
            (0, crate::model::drafts::dflash::DF2_SNAP_ROWS.min(cap_rows))
        } else {
            (
                ctx_len.saturating_sub(crate::model::drafts::dflash::DF2_SNAP_ROWS),
                crate::model::drafts::dflash::DF2_SNAP_ROWS.min(ctx_len),
            )
        };
        let r = slot.rounds;
        if nrows > 0 && r >= 1 && r <= crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS {
            if dflash_round.snap_thc.is_none() {
                let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS
                    * crate::model::drafts::dflash::DF2_SNAP_ROWS * row_stride;
                dflash_round.snap_thc = Some(
                    gpu.alloc::<u16>(elems)
                        .map_err(|e| anyhow!("dflash snap_thc alloc ({elems} elems): {e:?}"))?,
                );
            }
            let bytes = (nrows * row_stride * std::mem::size_of::<u16>()) as i64;
            let dst_slot_stride = crate::model::drafts::dflash::DF2_SNAP_ROWS * row_stride;
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    (dflash_round.snap_thc.as_mut().unwrap().as_mut_ptr())
                        .add((r - 1) * dst_slot_stride) as *mut u8,
                    session_scratch.thc_gpu.as_ptr().add(src_row0 * row_stride) as *const u8,
                    bytes,
                )
            };
        }
    }

    // Gated with the snapshot blocks above/below: `snap_round` is ONLY ever
    // read from inside a `df2_snap_enabled()` block in `dflash_forward`, so
    // writing it unconditionally would be a production-path store that
    // exists purely for diagnostics. Keep the disabled path byte-for-byte
    // free of diagnostic side effects.
    if df2_snap_enabled() {
        dflash_round.snap_round = slot.rounds;
    }
    // Diagnostic (LAIATH_DFLASH2_SNAP, level >= 1): grab the `snap_chain`
    // buffer's raw pointer BEFORE calling `dflash_forward` — its return
    // value (`draft_hidden_gpu`) borrows `dflash_round` for the rest of this
    // function (R1, see this function's earlier module-doc reference), so
    // `dflash_round.snap_chain` cannot be re-borrowed after that point.
    // `snap_chain` is allocated once per request in `dflash2_generate`
    // before the round loop, so it is already `Some` here whenever
    // `df2_snap_enabled()` is true.
    let snap_chain_ptr: Option<*mut u64> = if df2_snap_enabled() {
        dflash_round.snap_chain.as_ref().map(|b| b.as_mut_ptr())
    } else {
        None
    };
    // Muse-Glimmer target only: the drafter's Q4_K projections take the muse-only entry (`run_proj_mg_q4k`); every
    // other target keeps the shared route.
    dflash_round.mg_draft_q4k = weights.config.arch_tag() == crate::model::config::ModelArch::MuseGlimmer;
    let draft_hidden_gpu = dflash_forward(
        draft, &scratch.noise_f32, &session_scratch.thc_gpu,
        rctx.width, ctx_len, /*reuse_ctx=*/ true, /*thc_relative_to_valid=*/ slot.windowed_thc,
        dflash_ctx, dflash_round, gpu,
    )?;

    // Diagnostic (LAIATH_DFLASH2_SNAP, level >= 1): hash the raw
    // `draft_hidden_gpu` output of `dflash_forward`, the GPU-side value
    // immediately upstream of everything the `[df2host]` chain measures.
    // Async only (`dev_hash_u16`) — no sync, no D2H. See
    // `DFlashRoundScratch::snap_chain`'s doc.
    if let Some(cptr) = snap_chain_ptr {
        if slot.rounds <= crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS {
            laiath_kernels::gpu::dev_hash_u16(
                draft_hidden_gpu.as_ptr() as *const u16,
                (rctx.width * rctx.hidden * 2) as i64,
                cptr,
                ((slot.rounds - 1) * 2) as i32,
            );
        }
    }

    // ---- 5. sel_hidden = draft_hidden[1..1 + sel] ----
    // C-WIDTH (t279): the verify reads only `chosen[..verify_width - 1]`, and the sequential greedy
    // selector's step t depends only on rows 0..=t, so the head / selector / top-k run on the first
    // `sel` draft rows only (`sel == drafts` whenever verify_width == width: every non-solo caller).
    let sel = rctx.verify_width.saturating_sub(1).clamp(1, rctx.drafts);
    let sel_off = rctx.hidden; // row 1 starts at element offset `hidden`.
    let rc = unsafe {
        elementwise::laiath_f32_to_bf16(
            draft_hidden_gpu.as_ptr().add(sel_off),
            scratch.sel_hidden_bf16.as_mut_ptr(),
            (sel * rctx.hidden) as i32,
        )
    };
    if rc != 0 { bail!("round {}: sel_hidden f32->bf16 failed", slot.rounds); }

    // Diagnostic (LAIATH_DFLASH2_SNAP, level >= 1): hash the bf16-cast
    // selector-input version of `draft_hidden_gpu` — the other GPU-side
    // value immediately upstream of the `[df2host]` chain. Extent is the
    // actually-written `drafts * hidden` region, NOT `sel_hidden_bf16`'s
    // full allocated (batched-path) capacity. Async only (`dev_hash_u16`) —
    // no sync, no D2H.
    if let Some(cptr) = snap_chain_ptr {
        if slot.rounds <= crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS {
            laiath_kernels::gpu::dev_hash_u16(
                scratch.sel_hidden_bf16.as_ptr(),
                (sel * rctx.hidden) as i64,
                cptr,
                (((slot.rounds - 1) * 2) + 1) as i32,
            );
        }
    }

    // ---- 6. logits = target lm_head(sel_hidden) -> [sel, vocab];
    //          hp = hidden_projection(sel_hidden) -> [sel, rank] ----
    // q4m_dec D: subset-vocabulary draft head (`LAIATH_DF2_DRAFT_VOCAB`, default off), built once per process.
    let subset_guard = if rctx.host_topk_oracle {
        None
    } else {
        let mut g = DF2_SUBSET_HEAD.lock().unwrap();
        if g.is_none() {
            *g = Some(df2_subset_build(weights, rctx.eos_token_id, gpu));
        }
        if matches!(&*g, Some(Some(_))) { Some(g) } else { None }
    };
    let subset: Option<&Df2SubsetHead> = match subset_guard.as_deref() { Some(Some(Some(h))) => Some(h), _ => None };
    let head_vocab = subset.map_or(rctx.vocab, |h| h.ids.len());
    let rc = if let Some(h) = subset {
        let dp = if df2_head_dpas() && sel <= laiath_kernels::q8_0_dpas_rows::Q8_DPAS_ROWS_M_MAX {
            unsafe {
                laiath_kernels::q8_0_dpas_rows::laiath_q8_0_dpas_rows_bf16in(
                    h.scales.as_ptr(), h.values.as_ptr(), scratch.sel_hidden_bf16.as_ptr(),
                    scratch.draft_logits_gpu.as_mut_ptr(), head_vocab as i32, rctx.hidden as i32, sel as i32,
                )
            }
        } else { -5 };
        if dp != -5 { dp } else { unsafe {
            // Same SOA kernel the full head reaches at sel <= 7 (no DPAS): per-row logits identical to the full head.
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                h.scales.as_ptr(), h.values.as_ptr(),
                scratch.sel_hidden_bf16.as_ptr(),
                scratch.draft_logits_gpu.as_mut_ptr(),
                head_vocab as i32, rctx.hidden as i32, sel as i32,
            )
        } }
    } else { unsafe {
        // RT-96: SOA-only entry, so `chosen` does not depend on `sel` (the DPAS switch at m >= 6 is skipped).
        crate::model::utils::quant_matvec_bf16in_kq_m_soa(
            weights.output_dtype,
            &weights.output_kq_soa,
            scratch.sel_hidden_bf16.as_ptr(),
            scratch.draft_logits_gpu.as_mut_ptr(),
            rctx.vocab as i32, rctx.hidden as i32, sel as i32,
        )
    } };
    if rc != 0 {
        bail!(
            "round {}: draft lm_head (quant_matvec_bf16in_kq_m_soa) failed (rc={rc})",
            slot.rounds,
        );
    }
    // `LAIATH_DF2_DRAFT_VOCAB_CHECK=1`: for the first 3 rounds, compare every subset logit bitwise with the full head's.
    if let Some(h) = subset {
        if slot.rounds <= 3 && laiath_diag::diag_env!("LAIATH_DF2_DRAFT_VOCAB_CHECK").is_ok_and(|v| v == "1") {
            let mut sub = vec![0f32; sel * head_vocab];
            let mut full = vec![0f32; sel * rctx.vocab];
            let r1 = scratch.draft_logits_gpu.copy_to_host(&mut full);
            sub.copy_from_slice(&full[..sel * head_vocab]);
            let rc2 = unsafe {
                crate::model::utils::quant_matvec_bf16in_kq_m_soa(
                    weights.output_dtype, &weights.output_kq_soa, scratch.sel_hidden_bf16.as_ptr(),
                    scratch.draft_logits_gpu.as_mut_ptr(), rctx.vocab as i32, rctx.hidden as i32, sel as i32,
                )
            };
            let r2 = scratch.draft_logits_gpu.copy_to_host(&mut full);
            let mut diff = 0usize;
            for r in 0..sel {
                for (j, &t) in h.ids.iter().enumerate() {
                    if sub[r * head_vocab + j].to_bits() != full[r * rctx.vocab + t as usize].to_bits() { diff += 1; }
                }
            }
            eprintln!("[dflash2] subset head check round {}: sel={sel} rows={head_vocab} diff={diff} (rc {rc2}, d2h {} {})",
                      slot.rounds, r1.is_ok(), r2.is_ok());
            // Restore the subset logits for the top-k below.
            let _ = unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                    h.scales.as_ptr(), h.values.as_ptr(), scratch.sel_hidden_bf16.as_ptr(),
                    scratch.draft_logits_gpu.as_mut_ptr(), head_vocab as i32, rctx.hidden as i32, sel as i32,
                )
            };
        }
    }
    // The selector unary is the raw lm_head output for every target, muse-glimmer included: the target's
    // `logit_scale` and final softcap are NOT applied to the draft logits. The selector adds its codebook term to
    // these values, so a scaled unary over-weights that term (measured on the muse drafter: accept length 2.19 ->
    // 2.39 and 2.79 -> 2.92 with raw logits). Same rule as the z-lab reference (plain linear head) and llama.cpp
    // (raw logits; its softcap wraps the summed selector score, which leaves the greedy walk unchanged).
    // R4-3b: on the solo non-oracle path the hp matmul writes into `stage_gpu` at element `2*sel*k` (packed by `sel`,
    // after the top-k ids at 0 and values at `sel*k`), so one D2H below brings all three; the oracle path keeps `hp_gpu`.
    let stage_k = rctx.selector_top_k;
    let hp_out: *mut f32 = if rctx.host_topk_oracle {
        scratch.hp_gpu.as_mut_ptr()
    } else {
        unsafe { scratch.stage_gpu.as_mut_ptr().add(2 * sel * stage_k) as *mut f32 }
    };
    let rc = unsafe {
        onednn::laiath_onednn_matmul_bf16_batched_bt_det(
            scratch.sel_hidden_bf16.as_ptr(), rctx.selector_hidden_proj.as_ptr(),
            hp_out,
            1, sel as i32, rctx.hidden as i32, rctx.selector_rank as i32,
        )
    };
    if rc != 0 { bail!("round {}: selector_hidden_proj matmul failed", slot.rounds); }

    // ---- 7. top-k harvest + hp D2H; host selector -> chosen ids ----
    // ADR-010 §2.1/task 1b: default path runs the existing device top-k
    // kernel over `draft_logits_gpu` and D2Hs only the small `[sel,
    // selector_top_k]` results, eliminating the 6.95 MB `draft_logits_gpu`
    // D2H + host sort. `LAIATH_DFLASH2_HOST_TOPK=1` keeps the pre-
    // optimization host path available as a bit-exact oracle.
    let (unary, candidates, hp_host) = if rctx.host_topk_oracle {
        let mut logits_host = vec![0f32; sel * rctx.vocab];
        scratch.draft_logits_gpu.copy_to_host(&mut logits_host)
            .map_err(|e| anyhow!("round {}: draft_logits d2h: {e:?}", slot.rounds))?;
        let (unary, candidates) = host_topk(&logits_host, sel, rctx.vocab, rctx.selector_top_k);
        let mut hp_host = vec![0f32; sel * rctx.selector_rank];
        scratch.hp_gpu.copy_to_host(&mut hp_host)
            .map_err(|e| anyhow!("round {}: hp d2h: {e:?}", slot.rounds))?;
        (unary, candidates, hp_host)
    } else {
        // Both top-k arms (k16 kernel and the logprobs fallback) write ids at `stage_gpu[0..]` and values at
        // `stage_gpu[sel*k..]` (RT-113); the hp matmul above wrote at `2*sel*k`.
        let stage_ids = scratch.stage_gpu.as_mut_ptr() as *mut i32;
        let stage_vals = unsafe { scratch.stage_gpu.as_mut_ptr().add(sel * stage_k) as *mut f32 };
        let rc = unsafe { draft_topk(scratch, head_vocab, stage_k, sel, stage_ids, stage_vals) };
        if rc != 0 { bail!("round {}: device top-k (draft_topk: laiath_topk_rows_k16 or laiath_logprobs_topk_rows) failed (rc={rc})", slot.rounds); }
        let mut stage_host = vec![0u32; sel * (2 * stage_k + rctx.selector_rank)];
        g_mark(1);
        laiath_kernels::trace::g_set_phase(0);
        scratch.stage_gpu.copy_to_host(&mut stage_host)
            .map_err(|e| anyhow!("round {}: stage (topk ids, values, hp) d2h: {e:?}", slot.rounds))?;
        g_mark(2);
        let (ids_host, val_host, hp_host) = df2_stage_split(&stage_host, sel, stage_k, rctx.selector_rank);
        let candidates: Vec<u32> = match subset {
            Some(h) => ids_host.iter().map(|&id| h.ids[id as usize]).collect(),
            None => ids_host.iter().map(|&id| id as u32).collect(),
        };
        (val_host, candidates, hp_host)
    };
    let anchor_id = slot.output_ids[slot.start];
    let chosen: Vec<u32> = candidate_selector_select(
        &hp_host, &unary, &candidates, anchor_id, rctx.pred_cb, rctx.succ_cb,
        rctx.selector_rank, rctx.selector_top_k, sel,
    );
    // R4-1 / R4-2 diagnostics: the chain confidence of `chosen` (host math on the host Vecs, no GPU work), only when the
    // confidence cut or `LAIATH_DFLASH2_CONF_DIAG` asked for it.
    if rctx.conf_on {
        *rctx.chain_conf.lock().unwrap() = crate::spec_decode::dflash2_adapt::chain_conf(
            &unary, &candidates, &chosen, rctx.selector_top_k,
        );
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): pure host-side hashes of the
    // candidate-selection chain, zero GPU cost (no dispatches, no D2H — all
    // four of `hp_host`/`unary`/`candidates`/`chosen` are already plain
    // host `Vec`s at this point). Stashed as the pending half of this
    // round's `snap_host_chain` entry; `dflash2_verify_step` drains it once
    // `posterior`/`accept_len` are known. See `DFlash2SlotState::
    // snap_host_chain`'s doc.
    if df2_snap_enabled() {
        slot.snap_host_chain_pending = Some((
            slot.rounds, fnv1a(&hp_host), fnv1a(&unary), fnv1a(&candidates), fnv1a(&chosen),
        ));
    }

    // Diagnostic trace point 2 (LAIATH_DFLASH2_TRACE_HASH — see this file's
    // module doc): draft numeric chain, hashed while `draft_hidden_gpu` and
    // the shared-scratch buffers are still valid/alive. NOTE: `unary`/
    // `candidates` are the actual in-scope variable names (bound from the
    // `if rctx.host_topk_oracle {...} else {...}` tuple above) — there is no
    // separate `ids_host`/`val_host` binding outside that `if`'s non-oracle
    // branch, so those are hashed under the `unary`/`candidates` names
    // instead.
    if df2_trace_level() >= 1 {
        gpu.sync();
        let mut noise_host = vec![0f32; rctx.width * rctx.hidden];
        scratch.noise_f32.copy_to_host(&mut noise_host)
            .map_err(|e| anyhow!("round {}: trace noise d2h: {e:?}", slot.rounds))?;
        let mut dh_host = vec![0f32; rctx.width * rctx.hidden];
        draft_hidden_gpu.copy_to_host(&mut dh_host)
            .map_err(|e| anyhow!("round {}: trace draft_hidden d2h: {e:?}", slot.rounds))?;
        let mut selh_host = vec![0u16; sel * rctx.hidden];
        scratch.sel_hidden_bf16.copy_to_host(&mut selh_host)
            .map_err(|e| anyhow!("round {}: trace sel_hidden d2h: {e:?}", slot.rounds))?;
        // WP-S1p12 (RT-111): `LAIATH_DFLASH2_DUMP_SELH=<dir>` writes the real `sel_hidden` rows raw bf16 little-endian as
        // `selh-r<round>-s<sel>.bin` (sel x hidden u16) for the WP-S1p13 real-weight bench; diag-only, capped at 2048
        // files, a count run, never a timing run.
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DFLASH2_DUMP_SELH") {
            static DUMPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if !dir.is_empty() && DUMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2048 {
                let bytes: Vec<u8> = selh_host.iter().flat_map(|x| x.to_le_bytes()).collect();
                let path = std::path::Path::new(&dir).join(format!("selh-r{}-s{}.bin", slot.rounds, sel));
                if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, &bytes)) {
                    eprintln!("[df2hash] selh dump {} failed: {e}", path.display());
                }
            }
        }
        eprintln!(
            "[df2hash] d r={} ctx={} noise={:016x} dh={:016x} selh={:016x} hp={:016x} \
             unary={:016x} cand={:016x} chosen={:?}",
            slot.rounds, ctx_len, fnv1a(&noise_host), fnv1a(&dh_host), fnv1a(&selh_host),
            fnv1a(&hp_host), fnv1a(&unary), fnv1a(&candidates), chosen,
        );
        if df2_trace_level() >= 2 {
            // Clamp to the buffer's actual length: in windowed-thc mode
            // (`slot.windowed_thc`) `session_scratch.thc_gpu` only holds the
            // not-yet-ingested rows, not the full `[0, ctx_len)` range, so
            // `ctx_len * n_extract * hidden` can exceed it.
            let thc_n = (ctx_len * rctx.target_layers.len() * rctx.hidden)
                .min(session_scratch.thc_gpu.len());
            let mut thc_host = vec![0u16; thc_n];
            session_scratch.thc_gpu.copy_to_host(&mut thc_host)
                .map_err(|e| anyhow!("round {}: trace thc d2h: {e:?}", slot.rounds))?;
            let mut logits_host = vec![0f32; sel * rctx.vocab];
            scratch.draft_logits_gpu.copy_to_host(&mut logits_host)
                .map_err(|e| anyhow!("round {}: trace logits d2h: {e:?}", slot.rounds))?;
            eprintln!(
                "[df2hash] d r={} thc={:016x} logits={:016x}",
                slot.rounds, fnv1a(&thc_host), fnv1a(&logits_host),
            );
        }
    }

    // `[anchor, chosen...]`: `1 + sel` ids (== width when the whole block is verified).
    let mut block_ids_final: Vec<u32> = vec![0; 1 + sel];
    block_ids_final[0] = anchor_id;
    block_ids_final[1..].copy_from_slice(&chosen);

    slot.chosen = chosen;
    slot.block_ids_final = block_ids_final;
    slot.phase = DFlash2Phase::ReadyToVerify;
    g_mark(3);
    Ok(())
}

/// N-session batched sibling of `dflash2_draft_step` (ADR-018 real-batching,
/// draft-side). Runs ONE `dflash_forward_batched` call for the whole group
/// instead of `n` sequential `dflash_forward` calls, and batches the
/// lm_head/`selector_hidden_proj`/top-k GEMMs across all `n` sessions' rows
/// (`m = n * drafts`) — everything past that (the host `candidate_selector_
/// select` sequential-greedy trace) stays a per-session loop, per the task
/// brief (cheap host arithmetic, not worth batching).
///
/// All slices are index-aligned: session `i`'s `session_scratches[i]`/
/// `ctxs[i]`/`slots[i]` all share index `i`. `dflash_ctxs` must be in the
/// SAME order every call for a given group of sessions if the caller wants
/// `dflash_forward_batched`'s pooled-buffer addresses to stay stable across
/// rounds (only an optimization concern — the N-session attention kernel's
/// `ptr_sig` upload cache re-uploads on any change; never a correctness
/// requirement).
///
/// `scratch`'s drafts-tier buffers (`sel_hidden_bf16`/`draft_logits_gpu`/
/// `hp_gpu`/`topk_*`) MUST have been allocated with `max_n_sessions >= n`
/// (`DFlash2SharedScratch::alloc`'s new param) — this function does not
/// itself re-check that beyond the `DeviceBuffer::copy_from_host`/kernel
/// calls' own capacity checks.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_draft_step_batched(
    draft: &DFlashWeights,
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratches: &[&DFlash2SessionScratch],
    scratch: &DFlash2SharedScratch,
    dflash_ctxs: &mut [&mut DFlashCtxCache],
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
    slots: &mut [&mut DFlash2SlotState],
) -> Result<()> {
    dflash2_draft_step_batched_widths(
        draft, weights, rctx, session_scratches, scratch, dflash_ctxs, dflash_round, gpu, slots, None,
    )
}

/// `dflash2_draft_step_batched` with per-session verify widths (WP-S2q5, plan sec. 9.7; the caller passes each
/// slot's `SlotWidth` pick, WP-S2q6). `widths[i]` is session `i`'s verify width; `None` means `rctx.width` for every
/// session. Only the block-causal qwen4moe drafter (`draft.config.is_causal == Some(true)`) honours widths: its head
/// runs `sel_i = widths[i] - 1` rows per session (the solo step's `sel`, dflash2.rs:933, but 0 allowed), packed
/// session-major, through the solo SOA entry `quant_matvec_bf16in_kq_m_soa`. The qwen35 drafter keeps the
/// uniform `drafts`-row path unchanged and ignores `widths`.
///
/// Batched == solo per session (behavioural rule 9): the draft forward is the same per-row function (the KR-D1
/// attention entry is session-independent and bit-identical to its n=1 call; every other op is row-generic or
/// per-session), the head is the same SOA kernel (m-invariant `chosen`, RT-96) over the full vocabulary, the top-k and
/// hp matmul are the solo calls over `m_total` rows, and `candidate_selector_select` runs per session on its own
/// `sel_i` rows, exactly as the solo step.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_draft_step_batched_widths(
    draft: &DFlashWeights,
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratches: &[&DFlash2SessionScratch],
    scratch: &DFlash2SharedScratch,
    dflash_ctxs: &mut [&mut DFlashCtxCache],
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
    slots: &mut [&mut DFlash2SlotState],
    widths: Option<&[usize]>,
) -> Result<()> {
    use laiath_kernels::{elementwise, elementwise_q4_0, onednn};

    let n = dflash_ctxs.len();
    if n == 0 {
        bail!("dflash2_draft_step_batched: n_sessions == 0");
    }
    if let Some(w) = widths {
        if w.len() != n {
            bail!("dflash2_draft_step_batched: widths.len() {} != n_sessions {n}", w.len());
        }
    }
    if session_scratches.len() != n || slots.len() != n {
        bail!(
            "dflash2_draft_step_batched: mismatched per-session slice lengths (ctxs={n}, \
             session_scratches={}, slots={})",
            session_scratches.len(), slots.len(),
        );
    }

    // ---- Per-session: bump round counter, anchor gather (tiny, stays
    //      per-session — a single-scalar embed gather per session). ----
    let mut ctx_lens: Vec<usize> = Vec::with_capacity(n);
    for (slot, dctx) in slots.iter_mut().zip(dflash_ctxs.iter()) {
        slot.rounds += 1;
        let ctx_len = slot.start;
        slot.ctx_len = ctx_len;
        rctx.win_floors.lock().unwrap().insert(slot.scratch_index, dctx.win_floor());
        ctx_lens.push(ctx_len);
    }

    // NOTE: unlike `dflash2_draft_step`, the batched path cannot reuse
    // `scratch.noise_f32`/`scratch.accepted_id_dev` as a single shared
    // one-row scratch for the anchor gather — `dflash_forward_batched`
    // needs `n` independent `noise_embedding` buffers (one per session,
    // each already carrying that session's `width-1` MASK rows fanned out
    // by `DFlash2SharedScratch::alloc`). Since `DFlash2SharedScratch` is a
    // single engine-owned instance (not itself pooled per session), the
    // batched path allocates its own small per-session noise buffers here,
    // gathers each session's anchor embedding directly into row 0, and
    // fans the SAME engine-owned MASK embedding (re-derived once per call,
    // cheap) into rows `1..width` of each — mirroring `DFlash2SharedScratch
    // ::alloc`'s one-time setup, just repeated per session instead of once
    // globally.
    let width = rctx.width;
    let hidden = rctx.hidden;
    // WP-S2q5 (RT-S2D-5): the per-slot noise blocks are allocated once in `DFlash2SharedScratch::alloc` (MASK rows
    // already in place); each call only gathers the anchor row, no device allocation.
    if scratch.slot_noise.len() < n {
        bail!(
            "dflash2_draft_step_batched: scratch holds {} slot noise buffers, group needs {n} \
             (allocate DFlash2SharedScratch with max_n_sessions >= n)", scratch.slot_noise.len(),
        );
    }
    for (i, slot) in slots.iter().enumerate() {
        df2b_fill_noise(
            scratch, i, slot.output_ids[slot.start], rctx.embd_dtype, weights.token_embd.as_ptr(), hidden,
        ).map_err(|e| anyhow!("round {} (batched): {e}", slot.rounds))?;
    }
    let noise_refs: Vec<&DeviceBuffer<f32>> = scratch.slot_noise[..n].iter().collect();
    let thc_refs: Vec<ThcRef<'_>> = session_scratches.iter()
        .map(|s| ThcRef::Bf16(&s.thc_gpu))
        .collect();

    // `windowed_thc` is per-request config but must be uniform across a
    // co-batch group for `thc_relative_to_valid` to be a single scalar —
    // assert rather than silently pick the majority/first value.
    if !slots.iter().all(|s| s.windowed_thc == slots[0].windowed_thc) {
        bail!("dflash2_draft_step_batched: co-batched sessions have mismatched windowed_thc config");
    }

    let max_q_len = dflash_round.max_q_len();

    // ---- ONE batched draft forward for the whole group. ----
    let draft_hidden_gpu = dflash_forward_batched(
        draft, &noise_refs, &thc_refs, width, &ctx_lens,
        /*reuse_ctx=*/ true,
        /*thc_relative_to_valid=*/ slots[0].windowed_thc,
        dflash_ctxs, dflash_round, gpu,
    )?;

    if draft.config.is_causal == Some(true) {
        return dflash2_batched_head_q4m(
            weights, rctx, scratch, slots, draft_hidden_gpu, max_q_len, widths,
        );
    }

    // ---- Per-session: sel_hidden = draft_hidden[slot i, 1..width] cast to
    //      BF16, written into the pooled sel_hidden_bf16 at row i*drafts
    //      (contiguous across sessions, feeding the batched GEMMs below). ----
    let drafts = rctx.drafts;
    for i in 0..n {
        let src_off = i * max_q_len * hidden + hidden; // slot i, row 1
        let dst_off = i * drafts * hidden;
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                draft_hidden_gpu.as_ptr().add(src_off),
                scratch.sel_hidden_bf16.as_mut_ptr().add(dst_off),
                (drafts * hidden) as i32,
            )
        };
        if rc != 0 { bail!("dflash2 (batched) session {i}: sel_hidden f32->bf16 failed"); }
    }

    // ---- ONE batched lm_head + selector_hidden_proj + top-k across all
    //      n*drafts rows. ----
    let m_total = n * drafts;
    let rc = unsafe {
        crate::model::utils::quant_matvec_bf16in_kq_m(
            weights.output_dtype, &weights.output_kq_soa,
            scratch.sel_hidden_bf16.as_ptr(), scratch.draft_logits_gpu.as_mut_ptr(),
            rctx.vocab as i32, rctx.hidden as i32, m_total as i32,
        )
    };
    if rc != 0 { bail!("dflash2 (batched): draft lm_head failed (rc={rc}, m_total={m_total})"); }
    let rc = unsafe {
        onednn::laiath_onednn_matmul_bf16_batched_bt_det(
            scratch.sel_hidden_bf16.as_ptr(), rctx.selector_hidden_proj.as_ptr(),
            scratch.hp_gpu.as_mut_ptr(),
            1, m_total as i32, rctx.hidden as i32, rctx.selector_rank as i32,
        )
    };
    if rc != 0 { bail!("dflash2 (batched): selector_hidden_proj matmul failed"); }

    let (unary, candidates) = if rctx.host_topk_oracle {
        let mut logits_host = vec![0f32; m_total * rctx.vocab];
        scratch.draft_logits_gpu.copy_to_host(&mut logits_host)
            .map_err(|e| anyhow!("dflash2 (batched): draft_logits d2h: {e:?}"))?;
        host_topk(&logits_host, m_total, rctx.vocab, rctx.selector_top_k)
    } else {
        let rc = unsafe {
            draft_topk(
                scratch, rctx.vocab, rctx.selector_top_k, m_total,
                scratch.topk_ids_gpu.as_mut_ptr(), scratch.topk_val_gpu.as_mut_ptr(),
            )
        };
        if rc != 0 { bail!("dflash2 (batched): device top-k failed (rc={rc})"); }
        let mut ids_host = vec![0i32; m_total * rctx.selector_top_k];
        scratch.topk_ids_gpu.copy_to_host(&mut ids_host)
            .map_err(|e| anyhow!("dflash2 (batched): topk_ids d2h: {e:?}"))?;
        let mut val_host = vec![0f32; m_total * rctx.selector_top_k];
        scratch.topk_val_gpu.copy_to_host(&mut val_host)
            .map_err(|e| anyhow!("dflash2 (batched): topk_val d2h: {e:?}"))?;
        let candidates: Vec<u32> = ids_host.iter().map(|&id| id as u32).collect();
        (val_host, candidates)
    };
    let mut hp_host = vec![0f32; m_total * rctx.selector_rank];
    scratch.hp_gpu.copy_to_host(&mut hp_host)
        .map_err(|e| anyhow!("dflash2 (batched): hp d2h: {e:?}"))?;

    // ---- Per-session: host sequential-greedy selector trace (cheap host
    //      arithmetic over top_k candidates, not worth batching). ----
    for (i, slot) in slots.iter_mut().enumerate() {
        let row0 = i * drafts;
        let anchor_id = slot.output_ids[slot.start];
        let hp_slice = &hp_host[row0 * rctx.selector_rank..(row0 + drafts) * rctx.selector_rank];
        let unary_slice = &unary[row0 * rctx.selector_top_k..(row0 + drafts) * rctx.selector_top_k];
        let candidates_slice = &candidates[row0 * rctx.selector_top_k..(row0 + drafts) * rctx.selector_top_k];
        let chosen: Vec<u32> = candidate_selector_select(
            hp_slice, unary_slice, candidates_slice, anchor_id, rctx.pred_cb, rctx.succ_cb,
            rctx.selector_rank, rctx.selector_top_k, drafts,
        );

        let mut block_ids_final: Vec<u32> = vec![0; width];
        block_ids_final[0] = anchor_id;
        block_ids_final[1..].copy_from_slice(&chosen);

        slot.chosen = chosen;
        slot.block_ids_final = block_ids_final;
        slot.phase = DFlash2Phase::ReadyToVerify;
    }
    Ok(())
}

/// Batched head of the block-causal (qwen4moe) drafter: per session `i`, `sel_i =
/// width_i - 1` rows (clamped to `drafts`; 0 allowed: that session contributes no row) packed session-major,
/// `m_total = sum sel_i` (<= 32, the m cap of the SOA entry), through the solo SOA entry `quant_matvec_bf16in_kq_m_soa`
/// (never the DPAS-allowed sibling). hp, top-k and the single stage D2H follow the same packing as the solo step
/// (`stage_gpu`: ids at 0, values at `m_total*k`, hp at `2*m_total*k`). The host selector runs per session on its own
/// rows. `draft_hidden_gpu` is the pooled `[n_slots, max_q_len, hidden]` forward output (session `i` at row `i*max_q_len`).
#[cfg(feature = "sycl")]
fn dflash2_batched_head_q4m(
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    scratch: &DFlash2SharedScratch,
    slots: &mut [&mut DFlash2SlotState],
    draft_hidden_gpu: &DeviceBuffer<f32>,
    max_q_len: usize,
    widths: Option<&[usize]>,
) -> Result<()> {
    use laiath_kernels::{elementwise, onednn};
    let n = slots.len();
    let hidden = rctx.hidden;
    let k = rctx.selector_top_k;
    let rank = rctx.selector_rank;
    let sels: Vec<usize> = (0..n)
        .map(|i| widths.map_or(rctx.width, |w| w[i]).saturating_sub(1).min(rctx.drafts))
        .collect();
    let mut offs: Vec<usize> = Vec::with_capacity(n + 1);
    offs.push(0);
    for &s in &sels {
        offs.push(offs.last().unwrap() + s);
    }
    let m_total = offs[n];
    if m_total > 32 {
        bail!("dflash2 (batched q4m head): m_total {m_total} exceeds the SOA head's m cap 32 (n={n}, sels={sels:?})");
    }

    let (unary, candidates, hp_host) = if m_total == 0 {
        (Vec::new(), Vec::new(), Vec::new())
    } else {
        for i in 0..n {
            if sels[i] == 0 { continue; }
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16(
                    draft_hidden_gpu.as_ptr().add(i * max_q_len * hidden + hidden),
                    scratch.sel_hidden_bf16.as_mut_ptr().add(offs[i] * hidden),
                    (sels[i] * hidden) as i32,
                )
            };
            if rc != 0 { bail!("dflash2 (batched q4m) session {i}: sel_hidden f32->bf16 failed"); }
        }
        let rc = unsafe {
            crate::model::utils::quant_matvec_bf16in_kq_m_soa(
                weights.output_dtype, &weights.output_kq_soa,
                scratch.sel_hidden_bf16.as_ptr(), scratch.draft_logits_gpu.as_mut_ptr(),
                rctx.vocab as i32, rctx.hidden as i32, m_total as i32,
            )
        };
        if rc != 0 {
            bail!("dflash2 (batched q4m): draft lm_head (quant_matvec_bf16in_kq_m_soa) failed (rc={rc}, m_total={m_total})");
        }
        let hp_out: *mut f32 = if rctx.host_topk_oracle {
            scratch.hp_gpu.as_mut_ptr()
        } else {
            unsafe { scratch.stage_gpu.as_mut_ptr().add(2 * m_total * k) as *mut f32 }
        };
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt_det(
                scratch.sel_hidden_bf16.as_ptr(), rctx.selector_hidden_proj.as_ptr(), hp_out,
                1, m_total as i32, rctx.hidden as i32, rank as i32,
            )
        };
        if rc != 0 { bail!("dflash2 (batched q4m): selector_hidden_proj matmul failed"); }
        if rctx.host_topk_oracle {
            let mut logits_host = vec![0f32; m_total * rctx.vocab];
            scratch.draft_logits_gpu.copy_to_host(&mut logits_host)
                .map_err(|e| anyhow!("dflash2 (batched q4m): draft_logits d2h: {e:?}"))?;
            let (unary, candidates) = host_topk(&logits_host, m_total, rctx.vocab, k);
            let mut hp_host = vec![0f32; m_total * rank];
            scratch.hp_gpu.copy_to_host(&mut hp_host)
                .map_err(|e| anyhow!("dflash2 (batched q4m): hp d2h: {e:?}"))?;
            (unary, candidates, hp_host)
        } else {
            let stage_ids = scratch.stage_gpu.as_mut_ptr() as *mut i32;
            let stage_vals = unsafe { scratch.stage_gpu.as_mut_ptr().add(m_total * k) as *mut f32 };
            let rc = unsafe { draft_topk(scratch, rctx.vocab, k, m_total, stage_ids, stage_vals) };
            if rc != 0 { bail!("dflash2 (batched q4m): device top-k failed (rc={rc})"); }
            let mut stage_host = vec![0u32; m_total * (2 * k + rank)];
            scratch.stage_gpu.copy_to_host(&mut stage_host)
                .map_err(|e| anyhow!("dflash2 (batched q4m): stage (topk ids, values, hp) d2h: {e:?}"))?;
            let (ids_host, val_host, hp_host) = df2_stage_split(&stage_host, m_total, k, rank);
            let candidates: Vec<u32> = ids_host.iter().map(|&id| id as u32).collect();
            (val_host, candidates, hp_host)
        }
    };

    for (i, slot) in slots.iter_mut().enumerate() {
        let (r0, sel) = (offs[i], sels[i]);
        let anchor_id = slot.output_ids[slot.start];
        let chosen: Vec<u32> = if sel == 0 {
            Vec::new()
        } else {
            candidate_selector_select(
                &hp_host[r0 * rank..(r0 + sel) * rank],
                &unary[r0 * k..(r0 + sel) * k],
                &candidates[r0 * k..(r0 + sel) * k],
                anchor_id, rctx.pred_cb, rctx.succ_cb, rank, k, sel,
            )
        };
        let mut block_ids_final: Vec<u32> = vec![0; 1 + sel];
        block_ids_final[0] = anchor_id;
        block_ids_final[1..].copy_from_slice(&chosen);
        slot.chosen = chosen;
        slot.block_ids_final = block_ids_final;
        slot.phase = DFlash2Phase::ReadyToVerify;
    }
    Ok(())
}

/// Everything from `pos_start` through commit/rollback/stop-scan (ADR-017
/// 018-3b design). Advances `slot.start`, decides the next phase
/// (`ReadyToDraft` for another round, or `Done`).
///
/// `samp` = a sampled or logprobs request (`None` = greedy without logprobs). A sampled request draws each verify row
/// as AR does until a draw leaves its draft. Returns one logprob entry per committed id (accepted drafts, then the
/// bonus) when the request asked for them, else an empty vector; a masked eos-like greedy id has `None`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_verify_step(
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratch: &DFlash2SessionScratch,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: &mut GpuSessionCache,
    gdn_pool: &mut GdnPertokPool,
    slot: &mut DFlash2SlotState,
    samp: Option<&mut crate::spec_decode::dspark::DSparkSampling>,
) -> Result<Vec<Option<laiath_sampling::RowLogprobs>>> {
    // N=1 solo path: GDN pool slot lifetime is intra-call only (write below,
    // read once immediately after by `rollback_gdn_to_committed`, same call,
    // same in-order GPU queue), so a fixed constant is fine here — there is
    // no other concurrent caller of this function to collide with.
    const GDN_POOL_SLOT: usize = 0;
    // ---- 8. Causal batched verify at M=width ----
    let pos_start = session.pos;
    slot.pos_start = pos_start;
    gpu_cache.ensure_paged_block_capacity_self(pos_start + rctx.width - 1)?;
    // ADR-016 Change 5: a windowed `thc_gpu` only ever holds this
    // round's not-yet-ingested rows, freshly written at LOCAL row 0
    // every round (the matching `dflash_forward(thc_relative_to_valid)`
    // call above/next-round reads it back at `thc_row_base = valid`,
    // which after THIS call's commit equals `start`). The pre-Change-5
    // absolute buffer keeps writing at `start` (unchanged).
    let thc_dst_row_start = if slot.windowed_thc { 0 } else { slot.start };
    set_extract_layers_gpu_bf16(rctx.target_layers, session_scratch.thc_gpu.as_mut_ptr(), thc_dst_row_start);
    let verify = crate::model::forward::qwen::verify::fast_batched_verify_qwen(
        weights, &slot.block_ids_final, session, gpu, gpu_cache, gdn_pool, GDN_POOL_SLOT,
        rctx.eos_token_id, false, false,
    )?;
    clear_extract_layers();
    let posterior = &verify.next_tokens;
    if posterior.len() != rctx.width {
        bail!(
            "round {}: posterior has {} tokens, expected {}",
            slot.rounds, posterior.len(), rctx.width,
        );
    }

    // ---- 9. Accept ----
    // The generated ids up to and including this round's anchor: the AR penalty history and stop-mask position.
    let history = &slot.output_ids[slot.prompt_len..=slot.start];
    let vocab = weights.vocab_size;
    let (accept_len, bonus, round_lps) = match samp {
        // Sampled: the accept length and the bonus come from the run only (`posterior` holds argmaxes). The drafts
        // include a planted `</think>`; a natural close there lets the run go on past the close cap.
        Some(s) if s.params.is_some() => crate::spec_decode::verify_rows::sampled_round(
            gpu,
            &crate::spec_decode::verify_rows::RowsSrc::Cache(&*gpu_cache),
            0, vocab, &slot.chosen, s, history,
        )?,
        // Greedy: longest common prefix of the drafts and the verify argmaxes.
        greedy => {
            let mut accept_len = 0usize;
            for i in 0..rctx.drafts {
                if slot.chosen[i] == posterior[i] {
                    accept_len += 1;
                } else {
                    break;
                }
            }
            let lps = match greedy {
                Some(crate::spec_decode::dspark::DSparkSampling { logprobs: Some(top_k), stop_mask, .. }) => {
                    let masked: Vec<Vec<u32>> =
                        (0..=accept_len).map(|i| stop_mask.ids(history.len() + i)).collect();
                    crate::spec_decode::verify_rows::greedy_rows_logprobs(
                        gpu, gpu_cache, 0, accept_len + 1, vocab, &posterior[..=accept_len], *top_k,
                        stop_mask.eos, &masked,
                    )?
                }
                _ => Vec::new(),
            };
            (accept_len, posterior[accept_len], lps)
        }
    };

    // Diagnostic (LAIATH_DFLASH2_SNAP): complete this round's
    // `snap_host_chain` entry with the verify-side hashes — `posterior` is
    // already a plain host `Vec<u32>` (`&verify.next_tokens`) and
    // `accept_len` is already a plain integer, so this is zero GPU cost (no
    // dispatches, no D2H, no sync). See `DFlash2SlotState::snap_host_chain`'s
    // doc.
    if df2_snap_enabled() {
        if let Some((r, hp_hash, unary_hash, cand_hash, chosen_hash)) =
            slot.snap_host_chain_pending.take()
        {
            slot.snap_host_chain.push((
                r, hp_hash, unary_hash, cand_hash, chosen_hash, fnv1a(posterior), accept_len,
            ));
        }
    }

    // Diagnostic trace point 3 (LAIATH_DFLASH2_TRACE_HASH — see this file's
    // module doc): the most important line — lets us tell whether a
    // divergence originated on the draft side (draft hashes differ but
    // posterior/accept still match) or actually reached the target side
    // (posterior itself differs).
    if df2_trace_level() >= 1 {
        eprintln!(
            "[df2hash] v r={} posterior={:016x} accept={accept_len}",
            slot.rounds, fnv1a(posterior),
        );
    }

    // ---- 10. Commit + rollback ----
    let new_len = slot.start + accept_len + 2;
    if new_len > slot.output_ids.len() {
        slot.output_ids.resize(new_len, 0);
    }
    for i in 0..accept_len {
        slot.output_ids[slot.start + 1 + i] = slot.block_ids_final[1 + i];
    }
    slot.output_ids[slot.start + accept_len + 1] = bonus;

    gpu_cache.rollback_gdn_to_committed(gdn_pool, GDN_POOL_SLOT, session, pos_start, accept_len);

    slot.start += accept_len + 1;
    slot.acceptance_lengths.push(accept_len + 1);

    // DFlash2 real-batching follow-on: gated behind an env var rather than
    // unconditional. At N>1 (co-batched verify) this becomes a synchronous
    // per-session-per-round stderr write on the shared driver thread — a
    // known hazard class for wedging that thread (see `verify.rs`'s #964
    // driver-thread-wedge note). Off by default; `LAIATH_DFLASH2_VERBOSE=1`
    // restores the old unconditional per-round print for debugging.
    if laiath_diag::diag_env!("LAIATH_DFLASH2_VERBOSE").ok().as_deref() == Some("1") {
        let win_floor = rctx.win_floors.lock().unwrap().get(&slot.scratch_index).copied().unwrap_or(0);
        let win_eff = match rctx.sliding_window {
            Some(w) if w > 0 => slot.ctx_len.saturating_sub(w - 1),
            _ => 0,
        }
        .max(win_floor);
        eprintln!(
            "[dflash2] round {}: accept={accept_len}/{} (block_size={}) \
             ctx={} win_start={win_eff} floor={win_floor} anchor={} chosen={:?}",
            slot.rounds, rctx.drafts, rctx.width, slot.ctx_len, slot.block_ids_final[0], slot.chosen,
        );
    }

    if !slot.stop_token_ids.is_empty() {
        for (i, &tok) in slot.output_ids[slot.prompt_len..slot.start + 1].iter().enumerate() {
            if slot.stop_token_ids.contains(&tok) {
                slot.stop_hit = Some(slot.prompt_len + i);
                break;
            }
        }
    }

    slot.phase = if slot.stop_hit.is_some() || slot.start >= slot.max_length {
        DFlash2Phase::Done
    } else {
        DFlash2Phase::ReadyToDraft
    };
    Ok(round_lps)
}

/// Default solo qwen4moe verify width (`LAIATH_DFLASH2_VERIFY_WIDTH` unset); clamped to the draft block size.
/// Source (C-DEF v5, WP-S1p2): V14 run log `.laiath/tasks/12-11-qwen4-35b-a3b-dflash2/runs/V14-20261212T220435Z.log`,
/// V14 record sha 3a0b7d87b4f2f01f5257a576456449aa2035d108 (verify path unchanged since):
///   PERF_WIDTH_BEST w=3 rule=none
///   PERF_WIDTH_SCORE w=3 geomean=95.2488 spread=0.0802 ratio_lo_min=0.6900 pct_min=0.3396 ratio_med_min=0.7101
///   PERF_WIDTH_SCORE w=4 geomean=96.2295 spread=0.0476 ratio_lo_min=0.6467 pct_min=0.3336 ratio_med_min=0.6763
///   PERF_WIDTH_SCORE w=5 geomean=93.3490 spread=0.1854 ratio_lo_min=0.5612 pct_min=0.3046 ratio_med_min=0.6331
///   PERF_WIDTH_SCORE w=6 geomean=91.2194 spread=0.1514 ratio_lo_min=0.5537 pct_min=0.3101 ratio_med_min=0.5720
///   PERF_WIDTH_SCORE w=7 geomean=89.6926 spread=0.1465 ratio_lo_min=0.5344 pct_min=0.2980 ratio_med_min=0.5800
///   PERF_WIDTH_SCORE w=8 geomean=86.6977 spread=0.1169 ratio_lo_min=0.5052 pct_min=0.3059 ratio_med_min=0.5214
/// A default of the tunable, never a hard cap.
/// It is also the adaptive controller's start width and the width of `LAIATH_DFLASH2_ADAPTIVE=0`.
/// With the adaptive route on (solo qwen4moe, `LAIATH_DFLASH2_VERIFY_WIDTH` unset) the width of a round is chosen per
/// request in `2..=block_size` (`dflash2_adapt`), so "default verify width" in V11/V12 means adaptive; the records
/// above were measured at fixed widths.
pub const DF2_VERIFY_WIDTH_DEFAULT: usize = 3;

/// Parses `LAIATH_DFLASH2_VERIFY_WIDTH` (C-WIDTH): unset -> `DF2_VERIFY_WIDTH_DEFAULT` (at most `block_size`), else an
/// integer in `2..=block_size`; anything else is an error.
pub fn parse_verify_width(raw: Option<&str>, block_size: usize) -> anyhow::Result<usize> {
    let Some(raw) = raw else {
        return Ok(DF2_VERIFY_WIDTH_DEFAULT.min(block_size));
    };
    let w: usize = raw.trim().parse().map_err(|_| {
        anyhow::anyhow!("LAIATH_DFLASH2_VERIFY_WIDTH={raw:?} is not an integer in [2, {block_size}]")
    })?;
    if w < 2 || w > block_size {
        anyhow::bail!("LAIATH_DFLASH2_VERIFY_WIDTH={w} must be in [2, {block_size}] (the draft block size)");
    }
    Ok(w)
}

/// Largest drafter `block_size` a DFlash2 target admits: 16 for a muse-glimmer target, 8 (the MTP/DSpark verify-width
/// ceiling) for every other arch.
pub fn dflash2_max_block_size(arch: crate::model::config::ModelArch) -> usize {
    if arch == crate::model::config::ModelArch::MuseGlimmer { 16 } else { 8 }
}

/// Whether a drafter `block_size` is admitted for the target arch: `2..=dflash2_max_block_size(arch)`.
pub fn dflash2_width_admitted(arch: crate::model::config::ModelArch, block_size: usize) -> bool {
    block_size >= 2 && block_size <= dflash2_max_block_size(arch)
}

/// The verify width of a round: only the solo qwen4moe and muse-glimmer routes honour (and parse) the knob; qwen35
/// DFlash2 returns `block_size` without looking at `raw`. The batched qwen4moe route (S2, Q-S2-3 a) returns the session's own
/// width `slot_w` (picked by `WidthCtl::pick_slot`, clamped to `[2, block_size]`), `block_size` when none is given;
/// it never reads `raw`. The solo route ignores `slot_w`.
pub fn effective_verify_width(
    arch: crate::model::config::ModelArch,
    batched: bool,
    block_size: usize,
    raw: Option<&str>,
    slot_w: Option<usize>,
) -> anyhow::Result<usize> {
    if arch == crate::model::config::ModelArch::Qwen4Moe && batched {
        Ok(slot_w.map_or(block_size, |w| w.clamp(2, block_size.max(2))))
    } else if !batched
        && (arch == crate::model::config::ModelArch::Qwen4Moe
            || arch == crate::model::config::ModelArch::MuseGlimmer)
    {
        parse_verify_width(raw, block_size)
    } else {
        Ok(block_size)
    }
}

/// Thinking-budget close cap on one DFlash2 round (issue 387, C5), applied before the verify. Precedents: the R4-1
/// confidence cut (`ReadyToVerify`'s draft arm, same three writes) and `dspine_budget_steer` (state.rs, armed ->
/// draft 0 is the `</think>` id). `cap >= 1` keeps the first `cap` drafts; `cap == 0` keeps one draft steered to
/// `close_id` (the verify then accepts it as a natural close, or rejects it and the bonus hook substitutes).
/// `block_ids_final` is `[anchor, drafts..]`. Returns true when `chosen` changed (the caller shrinks the verify
/// width); an empty `chosen` or `cap >= chosen.len()` changes nothing.
pub fn df2_think_cap_steer(
    chosen: &mut Vec<u32>,
    block_ids_final: &mut Vec<u32>,
    cap: usize,
    close_id: u32,
) -> bool {
    if chosen.is_empty() || cap >= chosen.len() {
        return false;
    }
    if cap >= 1 {
        chosen.truncate(cap);
        block_ids_final.truncate(1 + cap);
    } else {
        chosen.truncate(1);
        block_ids_final.truncate(2);
        chosen[0] = close_id;
        block_ids_final[1] = close_id;
    }
    true
}

/// The only accept/restore rule of the qwen4moe round (DA-20). `chosen` are the drafts, `posterior` the verify argmax
/// rows (`w` of them); the accept is the longest common prefix over `0..w-1` and never reads `posterior[w..]`.
/// Returns `(accept_len, restore_slot)`: restore is `Some(accept_len)` iff `accept_len + 1 < w`, a full accept
/// (`accept_len == w - 1`) needs no restore.
pub fn accept_plan(chosen: &[u32], posterior: &[u32], w: usize) -> (usize, Option<usize>) {
    let mut accept_len = 0usize;
    for i in 0..w.saturating_sub(1) {
        if chosen[i] == posterior[i] {
            accept_len += 1;
        } else {
            break;
        }
    }
    let restore = if accept_len + 1 < w { Some(accept_len) } else { None };
    (accept_len, restore)
}

/// `DF2-ACCEPT-HIST` line of one request (plan C-DISPATCH, DA-5): `acceptance_lengths` entries are
/// `accept_len + 1`; `per_pos[i]` is the share of rounds whose draft `i` was accepted (7 entries, drafts only), so
/// `accept_len_mean = 1 + sum(per_pos)`.
pub fn df2_accept_hist_line(acceptance_lengths: &[usize]) -> String {
    const N_POS: usize = 7;
    let n = acceptance_lengths.len();
    let per_pos: Vec<f64> = (0..N_POS)
        .map(|i| {
            if n == 0 {
                0.0
            } else {
                acceptance_lengths.iter().filter(|&&l| l >= i + 2).count() as f64 / n as f64
            }
        })
        .collect();
    let mean = 1.0 + per_pos.iter().sum::<f64>();
    let cols: Vec<String> = per_pos.iter().map(|p| format!("{p:.3}")).collect();
    format!("DF2-ACCEPT-HIST n_rounds={n} accept_len_mean={mean:.3} per_pos={}", cols.join(","))
}

/// R4-3b: splits the one staged D2H buffer of the solo draft step, laid out as `sel*k` top-k ids, `sel*k` top-k values,
/// `sel*rank` selector hp values (4-byte elements, packed by `sel`), into `(ids, values, hp)` by bit casts (no value
/// conversion, so NaN, -inf and -0.0 keep their bits). Outside every sycl cfg item so a host test runs it.
pub fn df2_stage_split(buf: &[u32], sel: usize, k: usize, rank: usize) -> (Vec<i32>, Vec<f32>, Vec<f32>) {
    let n = sel * k;
    assert!(buf.len() >= 2 * n + sel * rank, "df2_stage_split: buffer {} < {}", buf.len(), 2 * n + sel * rank);
    let ids = buf[..n].iter().map(|&b| b as i32).collect();
    let vals = buf[n..2 * n].iter().map(|&b| f32::from_bits(b)).collect();
    let hp = buf[2 * n..2 * n + sel * rank].iter().map(|&b| f32::from_bits(b)).collect();
    (ids, vals, hp)
}

/// `DF2-ADAPT` stats line of one request (t290): rounds per verify width m = 2..=8, explore rounds, the final `cur`, and
/// the engine-wide kept mean ms per m (`-` for an m with no kept sample).
pub fn df2_adapt_line(
    prefix: &str,
    m_hist: &[u32; 9],
    explore: u32,
    ctl: &crate::spec_decode::dflash2_adapt::WidthCtl,
) -> String {
    let hist: Vec<String> = (2..=8).map(|m| m_hist[m].to_string()).collect();
    let ms: Vec<String> = (2..=8)
        .map(|m| if ctl.n_ms[m] > 0 { format!("{:.2}", ctl.ms[m]) } else { "-".to_string() })
        .collect();
    format!(
        "{prefix} m_hist={} explore={explore} cur={} ms={}",
        hist.join(","), ctl.cur, ms.join(","),
    )
}

/// `DF2-LOOKUP` stats line of one request (t290 plan 4): all rounds, lookup rounds taken, drafts accepted in them, the
/// final scored yield.
pub fn df2_lookup_line(rounds: usize, st: &crate::spec_decode::dflash2_adapt::LookupStats) -> String {
    format!(
        "DF2-LOOKUP rounds={rounds} used={} accepted={} yield={:.3}",
        st.used, st.accepted, st.yield_final,
    )
}

/// Result of [`dflash2_q4m_accept`]: accepted drafts and the number of verify rows the session keeps
/// (`accept_len + 1`; a rollback is needed iff `keep < vw`).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4mAccept {
    pub accept_len: usize,
    pub keep: usize,
}

/// The one accept/commit/stop-scan step of a qwen4moe DFlash2 round, called by the solo verify step and the batched
/// round (nothing else accepts). Takes the session's `vw` posterior rows only (`posterior_row.len() == vw`): the
/// greedy rule is `accept_plan`; the sampled rule of issue #375 replaces that one call and nothing else. Writes the
/// accepted drafts and the bonus token into `output_ids`, advances `start`, pushes `accept_len + 1` onto
/// `acceptance_lengths`, marks `stop_hit` at the first stop id in the committed range, and sets the phase. The
/// truncation at the stop id / max tokens and the release of the session are WP-S2q7's; the GPU rollback is the
/// caller's, driven by `keep`.
#[cfg(feature = "sycl")]
pub fn dflash2_q4m_accept(slot: &mut DFlash2SlotState, posterior_row: &[u32], vw: usize) -> Q4mAccept {
    let (accept_len, _restore) = accept_plan(&slot.chosen, posterior_row, vw);

    let new_len = slot.start + accept_len + 2;
    if new_len > slot.output_ids.len() {
        slot.output_ids.resize(new_len, 0);
    }
    for i in 0..accept_len {
        slot.output_ids[slot.start + 1 + i] = slot.block_ids_final[1 + i];
    }
    slot.output_ids[slot.start + accept_len + 1] = posterior_row[accept_len];

    slot.start += accept_len + 1;
    slot.acceptance_lengths.push(accept_len + 1);

    if !slot.stop_token_ids.is_empty() {
        for (i, &tok) in slot.output_ids[slot.prompt_len..slot.start + 1].iter().enumerate() {
            if slot.stop_token_ids.contains(&tok) {
                slot.stop_hit = Some(slot.prompt_len + i);
                break;
            }
        }
    }

    slot.phase = if slot.stop_hit.is_some() || slot.start >= slot.max_length {
        DFlash2Phase::Done
    } else {
        DFlash2Phase::ReadyToDraft
    };
    Q4mAccept { accept_len, keep: accept_len + 1 }
}

/// Verify width of a solo qwen4moe round: the picked width, narrowed to the rows the request can still emit
/// (`remaining`, the max_tokens tail) and to the session's context `room`; never below 1. Same formula as the
/// batched route's `q4m_df2_width` (laiath-engine `state/driver/q4m_df2_round.rs`); the two must agree
/// (solo/batched agreement, DA-27).
pub fn q4m_verify_width(pick: usize, remaining: usize, room: usize) -> usize {
    pick.min(remaining.max(1)).min(room.max(1))
}

/// Qwen4Moe sibling of `dflash2_verify_step` (C-DISPATCH): verify through `verify_qwen4moe_snap_rows` with per-row
/// recurrent-state snapshots, rollback by `q4m_rollback_session` (snapshot restore + PLE history + `session.pos`);
/// no GDN pool. Accept rule, commit and stop scan are the qwen35 arm's.
///
/// `samp` makes the request sampled and/or report logprobs: the verify then leaves its `vw` logits rows on the device
/// (discrete and integrated GPUs alike). A sampled round takes accept length and bonus from the draws of
/// `verify_rows::sampled_rows_device` over those rows; a greedy one keeps the argmaxes and, for logprobs, copies the
/// rows to the host. Returns the verified width and one logprob entry or `None` per kept token (empty without
/// logprobs).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_verify_step_qwen4moe(
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratch: &DFlash2SessionScratch,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: &mut GpuSessionCache,
    snaps: &mut crate::model::forward::qwen4moe_verify::Qwen4MoeRowSnaps,
    slot: &mut DFlash2SlotState,
    samp: Option<&mut crate::spec_decode::dspark::DSparkSampling>,
) -> Result<(usize, Vec<Option<laiath_sampling::RowLogprobs>>)> {
    let pos_start = session.pos;
    slot.pos_start = pos_start;
    // C-WIDTH: only the first `vw` rows (anchor + vw-1 drafts) are verified. As the batched route's `q4m_df2_width`,
    // the round verifies no row it cannot emit (the max_tokens tail) and none past the session's context, so a
    // request whose prompt + max_tokens reaches --max-ctx keeps its last rounds inside the block table (V23 w0:
    // 8189 + 1024 at --max-ctx 9216 failed `ensure_paged_block_capacity` at pos 9216 with the full-block reserve).
    let cap_idx = (slot.prompt_len + slot.max_new_tokens).saturating_sub(1);
    let room = session.max_context.saturating_sub(pos_start);
    let vw = q4m_verify_width(rctx.verify_width, cap_idx.saturating_sub(slot.start), room);
    g_ts_set_m(vw);
    g_mark(4);
    laiath_kernels::trace::g_set_phase(2);
    gpu_cache.ensure_paged_block_capacity_self(pos_start + vw - 1)?;
    // A previous lazy verify with every row kept takes its final state now.
    snaps.resolve_open(gpu_cache)?;
    let pre = crate::model::mtp_qwen4moe::q4m_pre_verify(gpu_cache, session);
    g_mark(5);
    // Greedy without logprobs asks for no rows; a sampled or logprobs round has the verify leave its `vw` rows on the
    // device.
    let vocab = weights.vocab_size;
    let mut rows_buf = rctx.q4m_rows_dev.lock().unwrap_or_else(|e| e.into_inner());
    let rows_dev = if samp.is_some() {
        if rows_buf.as_ref().is_none_or(|b| b.len() < vw * vocab) {
            gpu.sync();
            *rows_buf = None;
            let n = rctx.verify_width.max(vw) * vocab;
            *rows_buf = Some(gpu.alloc::<f32>(n).map_err(|e| anyhow!("dflash2 verify rows alloc ({n}): {e:?}"))?);
        }
        rows_buf.as_ref()
    } else {
        None
    };
    let thc_dst_row_start = if slot.windowed_thc { 0 } else { slot.start };
    set_extract_layers_gpu_bf16(rctx.target_layers, session_scratch.thc_gpu.as_mut_ptr(), thc_dst_row_start);
    let verify = crate::model::forward::qwen4moe_verify::verify_qwen4moe_snap_rows(
        weights, &slot.block_ids_final[..vw], session, gpu, gpu_cache, false, false, Some(&*snaps), rows_dev,
    );
    clear_extract_layers();
    let verify = verify?;
    let argmax = verify.argmax;
    g_mark(13);
    laiath_kernels::trace::g_set_phase(0);
    if argmax.len() != vw {
        bail!(
            "round {}: posterior has {} tokens, expected {}",
            slot.rounds, argmax.len(), vw,
        );
    }

    // The generated ids up to and including this round's anchor: the AR penalty history and stop-mask position.
    let history = &slot.output_ids[slot.prompt_len..=slot.start];
    let (posterior, round_lps) = match samp.zip(rows_dev) {
        None => (argmax, Vec::new()),
        Some((s, rows_dev)) => {
            match s.params.is_some() {
                // Sampled: accept length and bonus come from the device draws only. The posterior handed to the
                // shared accept is the accepted drafts, the bonus, then padding that the accept never reads as a token.
                true => {
                    let (accept_len, bonus, lps) = crate::spec_decode::verify_rows::sampled_rows_device(
                        gpu, rows_dev.as_ptr(), vocab, &slot.chosen[..vw - 1], s, history,
                    )?;
                    let mut posterior = vec![u32::MAX; vw];
                    posterior[..accept_len].copy_from_slice(&slot.chosen[..accept_len]);
                    posterior[accept_len] = bonus;
                    debug_assert_eq!(accept_plan(&slot.chosen, &posterior, vw).0, accept_len);
                    (posterior, lps)
                }
                // Greedy + logprobs: the kept rows, each under its position's AR stop mask; a masked (eos-like)
                // argmax ends the request and carries no entry.
                false => {
                    let stop_mask = &s.stop_mask;
                    let lps = match s.logprobs {
                        Some(k) => {
                            // Host copy of the `vw` rows for the logprob entries (the draw-free greedy round).
                            let mut rows = vec![0.0f32; vw * vocab];
                            rows_dev.copy_to_host(&mut rows)
                                .map_err(|e| anyhow!("dflash2 verify rows D2H: {e:?}"))?;
                            (0..=accept_plan(&slot.chosen, &argmax, vw).0)
                                .map(|i| {
                                    let masked = stop_mask.ids(history.len() + i);
                                    (!masked.contains(&argmax[i])).then(|| {
                                        let row = &mut rows[i * vocab..(i + 1) * vocab];
                                        crate::model::eos_mask::apply_stop_mask(row, &masked);
                                        laiath_sampling::row_logprobs(row, argmax[i], k)
                                    })
                                })
                                .collect()
                        }
                        None => Vec::new(),
                    };
                    (argmax, lps)
                }
            }
        }
    };

    let Q4mAccept { accept_len, keep } = dflash2_q4m_accept(slot, &posterior, vw);

    // Keep rows 0..keep (= 0..=accept_len): a full accept (keep == vw) needs no restore (the live state is already
    // after the last row).
    if keep < vw {
        crate::model::mtp_qwen4moe::q4m_rollback_session(
            weights, snaps, gpu_cache, session, &pre, &slot.block_ids_final[..keep],
        )?;
    }

    if laiath_diag::diag_env!("LAIATH_DFLASH2_VERBOSE").ok().as_deref() == Some("1") {
        // Same window fields as `dflash2_verify_step`'s print: this is the Qwen4 solo route, where the
        // short-prompt radix floor applies.
        let win_floor = rctx.win_floors.lock().unwrap().get(&slot.scratch_index).copied().unwrap_or(0);
        let win_eff = match rctx.sliding_window {
            Some(w) if w > 0 => slot.ctx_len.saturating_sub(w - 1),
            _ => 0,
        }
        .max(win_floor);
        eprintln!(
            "[dflash2] round {}: accept={accept_len}/{} (block_size={} verify_width={vw}) \
             ctx={} win_start={win_eff} floor={win_floor} anchor={} chosen={:?}",
            slot.rounds, rctx.drafts, rctx.width, slot.ctx_len, slot.block_ids_final[0], slot.chosen,
        );
    }
    Ok((vw, round_lps))
}

/// Clears the tap-capture target (`EXTRACT_LAYERS` and the GPU target) on drop, so every exit of a muse-glimmer
/// round (an error exit included) leaves no stale capture target for the next forward. Create it right after
/// `set_extract_layers_gpu_bf16`.
#[cfg(feature = "sycl")]
pub struct ExtractLayersGuard(());

#[cfg(feature = "sycl")]
impl ExtractLayersGuard {
    pub fn armed() -> Self {
        ExtractLayersGuard(())
    }
}

#[cfg(feature = "sycl")]
impl Drop for ExtractLayersGuard {
    fn drop(&mut self) {
        clear_extract_layers();
    }
}

/// True while a tap-capture target is installed on this thread (`EXTRACT_LAYERS` is set).
#[cfg(feature = "sycl")]
pub fn extract_layers_installed() -> bool {
    crate::model::forward::qwen::phase_state::EXTRACT_LAYERS.with(|el| el.borrow().is_some())
}

/// `Some((op, m, rc))` when `e` is (or wraps) a typed muse-glimmer verify decline; the caller continues the request
/// on the single-token decode. Any other error is not a decline.
pub fn mg_is_verify_declined(e: &anyhow::Error) -> Option<(&'static str, usize, i32)> {
    e.downcast_ref::<crate::model::forward::muse_glimmer::MgVerifyDeclined>().map(|d| (d.op, d.m, d.rc))
}

/// Generated-token index of verify row `r` in a round whose anchor sits at `slot_start`: the first token (index 0)
/// is `output_ids[prompt_len]`, so row `r` predicts index `(slot_start - prompt_len) + 1 + r`. The AR decode masks
/// at the same index (`generated_history.len()` before the token is appended).
pub fn mg_row_generated_index(slot_start: usize, prompt_len: usize, r: usize) -> usize {
    slot_start.saturating_sub(prompt_len) + 1 + r
}

/// Session length after a verify of `vw` rows (which advanced `pos` by `vw`) of which `keep` rows are committed.
pub fn mg_pos_after_verify(pos_start: usize, keep: usize, vw: usize) -> usize {
    if keep < vw { pos_start + keep } else { pos_start + vw }
}

/// The stop ids masked in each of the `vw` rows of a round (`masked_stop_ids` at the row's generated index).
pub fn mg_masked_rows(
    arch: &crate::model::config::ModelArch,
    model_name: &str,
    slot_start: usize,
    prompt_len: usize,
    vw: usize,
    eos: u32,
    extra: &[u32],
) -> Vec<Vec<u32>> {
    (0..vw)
        .map(|r| {
            crate::model::eos_mask::masked_stop_ids(
                arch, model_name, mg_row_generated_index(slot_start, prompt_len, r), eos, extra,
            )
        })
        .collect()
}

/// Host argmax per row of `logits` (`masked.len()` rows of `vocab`): the stop mask of the row
/// (`apply_stop_mask`), then the lowest index of the maximum. Used when the device mask cannot express the row's
/// masked ids (`device_mask_covers` false).
pub fn mg_host_mask_rows(logits: &[f32], vocab: usize, masked: &[Vec<u32>]) -> Vec<u32> {
    masked
        .iter()
        .enumerate()
        .map(|(r, ids)| {
            let mut row = logits[r * vocab..(r + 1) * vocab].to_vec();
            crate::model::eos_mask::apply_stop_mask(&mut row, ids);
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = i;
                }
            }
            best as u32
        })
        .collect()
}

/// muse-glimmer sibling of `dflash2_verify_step_qwen4moe`: verify through `verify_muse_glimmer` (taps installed
/// under `ExtractLayersGuard`, EOS masked per row at its generated index), accept by `dflash2_q4m_accept`, and
/// roll back by resetting `session.pos` (paged K/V rows past `pos` are rewritten before any read; no recurrent
/// state). A typed `MgVerifyDeclined` commits nothing (`session.pos` stays, the taps are cleared) and is returned
/// unchanged so the caller can continue on AR (`mg_is_verify_declined`). Returns the verified width.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_verify_step_muse_glimmer(
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratch: &DFlash2SessionScratch,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: &mut GpuSessionCache,
    slot: &mut DFlash2SlotState,
    opts: crate::model::forward::muse_glimmer::MgVerifyOpts,
) -> Result<usize> {
    use crate::model::eos_mask::device_mask_covers;
    let pos_start = session.pos;
    slot.pos_start = pos_start;
    let cap_idx = (slot.prompt_len + slot.max_new_tokens).saturating_sub(1);
    let room = session.max_context.saturating_sub(pos_start);
    let vw = q4m_verify_width(rctx.verify_width, cap_idx.saturating_sub(slot.start), room);
    gpu_cache.ensure_paged_block_capacity_self(pos_start + vw - 1)?;
    let eos = rctx.eos_token_id;
    let arch = weights.config.arch_tag();
    let masked = mg_masked_rows(&arch, &weights.model_name, slot.start, slot.prompt_len, vw, eos, &slot.stop_token_ids);
    let thc_dst_row_start = if slot.windowed_thc { 0 } else { slot.start };
    set_extract_layers_gpu_bf16(rctx.target_layers, session_scratch.thc_gpu.as_mut_ptr(), thc_dst_row_start);
    let taps = ExtractLayersGuard::armed();
    let ids = &slot.block_ids_final[..vw];
    let verified = if masked.iter().all(|m| device_mask_covers(m, eos)) {
        let mask_eos: Vec<bool> = masked.iter().map(|m| !m.is_empty()).collect();
        crate::model::forward::muse_glimmer::verify_muse_glimmer(
            weights, ids, &mask_eos, eos, session, gpu, gpu_cache, opts,
        )
    } else {
        // A forced `LAIATH_EOS_MASK_MIN_TOKENS` above 64 masks the extra stop ids too: the device mask carries one
        // id, so the rows come back and the host masks and takes the argmax.
        crate::model::forward::muse_glimmer::verify_muse_glimmer_logits(
            weights, ids, session, gpu, gpu_cache, opts,
        ).and_then(
            |rows| {
                anyhow::ensure!(
                    rows.len() == vw * weights.vocab_size,
                    "muse-glimmer verify logits: {} values for {vw} rows x vocab {}", rows.len(), weights.vocab_size,
                );
                Ok(mg_host_mask_rows(&rows, weights.vocab_size, &masked))
            },
        )
    };
    drop(taps);
    let posterior = match verified {
        Ok(p) => p,
        Err(e) => return Err(e),
    };
    if posterior.len() != vw {
        bail!("round {}: posterior has {} tokens, expected {}", slot.rounds, posterior.len(), vw);
    }

    let old_start = slot.start;
    let Q4mAccept { accept_len, keep } = dflash2_q4m_accept(slot, &posterior, vw);
    session.pos = mg_pos_after_verify(pos_start, keep, vw);

    if laiath_diag::diag_env!("LAIATH_DFLASH2_VERBOSE").ok().as_deref() == Some("1") {
        if let Some(idx) = slot.stop_hit {
            // Row r of the committed run is `output_ids[old_start + 1 + r]`; a stop before the run was reported by an
            // earlier round.
            if idx > old_start {
                let row = idx - old_start - 1;
                let kind = if row == accept_len { "bonus" } else { "draft" };
                eprintln!("MG-SPEC-STOP req=- row={row} vw={vw} kind={kind}");
            }
        }
    }
    Ok(vw)
}

/// N-session batched sibling of `dflash2_verify_step` (DFlash2 real-batching
/// follow-on, routing through the now-unblocked real
/// `batched_verify_n_sessions_m_qwen` N-session cascade path instead of the
/// N=1-only `fast_batched_verify_qwen`). Runs ONE batched forward pass for
/// every co-batched session sharing the same verify width, then applies the
/// EXACT same per-session accept/commit/rollback/stop-scan logic
/// `dflash2_verify_step` applies for a single session — lifted verbatim,
/// just looped over `i in 0..n`. `dflash2_verify_step` itself stays the
/// N=1 bit-exactness oracle (`batched_verify_n_sessions_m_qwen` asserts
/// `n >= 1` for exactly this reason — N=1 through this function must be
/// byte-identical to `dflash2_verify_step`'s own N=1 solo path).
///
/// All slices are index-aligned: session `i`'s scratch/session/cache/gdn
/// slot/slot-state all share index `i`.
///
/// `samps` and `histories` (the generated ids up to each round's anchor) are
/// index-aligned too, or both empty (every session greedy without logprobs).
/// Session `i`'s verify rows start at row `i * width` of `gpu_caches[0]`. This
/// arm applies no think cap: the drafts are the session's `chosen` as is.
/// Returns, per session, one logprob entry per committed id (empty without
/// logprobs).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_verify_step_batched(
    weights: &ModelWeights,
    rctx: &DFlash2RoundCtx,
    session_scratches: &[&DFlash2SessionScratch],
    sessions: &mut [&mut crate::cache::Session],
    gpu: &GpuDevice,
    gpu_caches: &mut [&mut GpuSessionCache],
    gdn_pool: &mut GdnPertokPool,
    slots: &mut [&mut DFlash2SlotState],
    samps: &mut [Option<&mut crate::spec_decode::dspark::DSparkSampling>],
    histories: &[&[u32]],
) -> Result<Vec<Vec<Option<laiath_sampling::RowLogprobs>>>> {
    let n = sessions.len();
    assert!(n >= 1, "dflash2_verify_step_batched requires n >= 1");
    assert_eq!(n, session_scratches.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, slots.len());
    assert!(samps.is_empty() || (samps.len() == n && histories.len() == n));
    // Defensive: all co-batched sessions must share the same verify width
    // (should hold globally already — `width` is derived once from the
    // engine's loaded DFlash2 draft config — but assert rather than assume,
    // per this task's brief).
    for s in slots.iter() {
        assert_eq!(
            s.block_ids_final.len(), rctx.width,
            "dflash2_verify_step_batched: co-batched session width mismatch \
             ({} vs rctx.width={})", s.block_ids_final.len(), rctx.width,
        );
    }

    // ---- 8. Causal batched verify at M=width, N sessions at once ----
    let mut pos_starts: Vec<usize> = Vec::with_capacity(n);
    let mut tokens_per_session: Vec<Vec<u32>> = Vec::with_capacity(n);
    let mut targets: Vec<(*mut u16, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let pos_start = sessions[i].pos;
        slots[i].pos_start = pos_start;
        pos_starts.push(pos_start);
        gpu_caches[i].ensure_paged_block_capacity_self(pos_start + rctx.width - 1)?;
        tokens_per_session.push(slots[i].block_ids_final.clone());
        // ADR-016 Change 5: see `dflash2_verify_step`'s identical comment —
        // a windowed `thc_gpu` writes at local row 0 every round; the
        // pre-Change-5 absolute buffer keeps writing at `start`.
        let thc_dst_row_start = if slots[i].windowed_thc { 0 } else { slots[i].start };
        targets.push((session_scratches[i].thc_gpu.as_mut_ptr(), thc_dst_row_start));
    }
    set_extract_layers_gpu_bf16_batched(rctx.target_layers, &targets);
    let mask_eos_flags = vec![false; n];
    // GDN pool position-based indexing: slot == position within THIS
    // co-batch group, not a persistent per-session identity. Lifetime is
    // intra-call only — written by `batched_verify_n_sessions_m_qwen` just
    // below, then read once immediately after by `rollback_gdn_to_committed`
    // in this same function, on the same in-order GPU queue. Safe to reuse
    // slot `i` for whichever session happens to occupy position `i` in this
    // round's group, even if that differs from the previous round's group
    // membership (see `lib.rs`'s `gdn_pertok_pool_slots` sizing comment and
    // ADR-017 §9 Gate G3-c for the empirical proof).
    let gdn_slots: Vec<usize> = (0..n).collect();
    let results = crate::model::forward::qwen::verify::batched_verify_n_sessions_m_qwen(
        weights, &tokens_per_session, sessions, gpu_caches, gpu, gdn_pool, &gdn_slots,
        rctx.eos_token_id, &mask_eos_flags, /*want_hidden=*/ false,
    )?;
    clear_extract_layers();

    let vocab = weights.vocab_size;
    let mut round_lps = Vec::with_capacity(n);
    for i in 0..n {
        let posterior = &results[i].next_tokens;
        if posterior.len() != rctx.width {
            bail!(
                "round {} (co-batched, session {i}): posterior has {} tokens, expected {}",
                slots[i].rounds, posterior.len(), rctx.width,
            );
        }

        // ---- 9. Accept ----
        // All sessions' rows are in cache 0 (the only one the batched verify marks as written).
        let row0 = i * rctx.width;
        let (accept_len, bonus, lps) = match samps.get_mut(i).and_then(Option::as_mut) {
            // Sampled: the accept length and the bonus come from the run only (`posterior` holds argmaxes).
            Some(samp) if samp.params.is_some() => crate::spec_decode::verify_rows::sampled_round(
                gpu,
                &crate::spec_decode::verify_rows::RowsSrc::Cache(&*gpu_caches[0]),
                row0, vocab, &slots[i].chosen, samp, histories[i],
            )?,
            // Greedy: longest common prefix of the drafts and the verify argmaxes.
            greedy => {
                let mut accept_len = 0usize;
                for j in 0..rctx.drafts {
                    if slots[i].chosen[j] == posterior[j] {
                        accept_len += 1;
                    } else {
                        break;
                    }
                }
                let lps = match greedy {
                    Some(samp) => crate::spec_decode::verify_rows::greedy_round_logprobs(
                        gpu,
                        &crate::spec_decode::verify_rows::RowsSrc::Cache(&*gpu_caches[0]),
                        row0, vocab, &posterior[..=accept_len], samp, histories[i].len(),
                    )?,
                    None => Vec::new(),
                };
                (accept_len, posterior[accept_len], lps)
            }
        };
        round_lps.push(lps);

        // ---- 10. Commit + rollback ----
        let slot = &mut slots[i];
        let new_len = slot.start + accept_len + 2;
        if new_len > slot.output_ids.len() {
            slot.output_ids.resize(new_len, 0);
        }
        for j in 0..accept_len {
            slot.output_ids[slot.start + 1 + j] = slot.block_ids_final[1 + j];
        }
        slot.output_ids[slot.start + accept_len + 1] = bonus;

        gpu_caches[i].rollback_gdn_to_committed(
            gdn_pool, i, sessions[i], pos_starts[i], accept_len,
        );

        let slot = &mut slots[i];
        slot.start += accept_len + 1;
        slot.acceptance_lengths.push(accept_len + 1);

        // See `dflash2_verify_step`'s identical gate: co-batched (N>1) verify
        // makes this a synchronous per-session-per-round stderr write on the
        // shared driver thread — a known hazard class (#964 driver-thread-
        // wedge note in `verify.rs`). Off by default.
        if laiath_diag::diag_env!("LAIATH_DFLASH2_VERBOSE").ok().as_deref() == Some("1") {
            let win_floor = rctx.win_floors.lock().unwrap().get(&slot.scratch_index).copied().unwrap_or(0);
            let win_eff = match rctx.sliding_window {
                Some(w) if w > 0 => slot.ctx_len.saturating_sub(w - 1),
                _ => 0,
            }
            .max(win_floor);
            eprintln!(
                "[dflash2] (n={n}) round {}: session={i} accept={accept_len}/{} (block_size={}) \
                 ctx={} win_start={win_eff} floor={win_floor} anchor={} chosen={:?}",
                slot.rounds, rctx.drafts, rctx.width, slot.ctx_len, slot.block_ids_final[0], slot.chosen,
            );
        }

        if !slot.stop_token_ids.is_empty() {
            for (j, &tok) in slot.output_ids[slot.prompt_len..slot.start + 1].iter().enumerate() {
                if slot.stop_token_ids.contains(&tok) {
                    slot.stop_hit = Some(slot.prompt_len + j);
                    break;
                }
            }
        }

        slot.phase = if slot.stop_hit.is_some() || slot.start >= slot.max_length {
            DFlash2Phase::Done
        } else {
            DFlash2Phase::ReadyToDraft
        };
    }
    Ok(round_lps)
}

// ---------------------------------------------------------------------------
// dflash2_generate — the main driver
// ---------------------------------------------------------------------------

/// Run DFlash2 speculative generation for a single greedy prompt against
/// the production GDN-hybrid Qwen3.8-27B target. Mirrors `dspark_generate`'s
/// contract exactly (see `spec_decode/dspark.rs`'s doc comment): the caller
/// owns admission/cold-prefill (writing prompt rows `0..prompt_len` of
/// `thc_gpu` via `set_extract_layers_gpu_bf16` around a `prefill_with_cache_qwen`
/// call) and hands this function the resulting `thc_gpu` + `first_token`;
/// this function owns only the round loop.
///
/// 018-3b Step 2: the round loop below is now a scheduler-style stepper
/// (`DFlash2SlotState` + `dflash2_draft_step`/`dflash2_verify_step`) running
/// synchronously on this same call/thread — still N=1, still byte-identical
/// to the pre-Step-2 inline loop; this is purely internal restructuring in
/// preparation for Step 3's multi-session interleaving.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_generate(
    weights: &ModelWeights,
    draft: &DFlashWeights,
    prompt_ids: &[u32],
    first_token: u32,
    thc_gpu: DeviceBuffer<u16>,
    cfg: &DFlash2GenerateConfig,
    scratch: &DFlash2SharedScratch,
    session: &mut crate::cache::Session,
    gpu_cache: &mut GpuSessionCache,
    gdn_pool: &mut GdnPertokPool,
    dflash_ctx: &mut DFlashCtxCache,
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
) -> Result<DFlash2GenerateResult> {
    dflash2_generate_with_bonus_hook(
        weights, draft, prompt_ids, first_token, thc_gpu, cfg, scratch, session, gpu_cache, gdn_pool,
        dflash_ctx, dflash_round, gpu, None, None, None, None,
    )
}

/// `dflash2_generate` plus an optional bonus hook (issue 387). After each verify step that did not hit a stop, the
/// hook gets the round's accepted drafts and the bonus and returns the id that replaces the bonus in
/// `output_ids[start]` (the next round's anchor). `None` = identical to `dflash2_generate`.
///
/// `samp` makes the request sampled and/or report logprobs. `on_round` is called once per round,
/// after the bonus hook, with exactly the ids the round commits to the result (after the stop and length cuts; the
/// prefill's `first_token` is in no round) and one logprob entry or `None` per id; `false` cancels the generation.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash2_generate_with_bonus_hook(
    weights: &ModelWeights,
    draft: &DFlashWeights,
    prompt_ids: &[u32],
    first_token: u32,
    thc_gpu: DeviceBuffer<u16>,
    cfg: &DFlash2GenerateConfig,
    // ADR-017 018-3b R9: hoisted to engine-init (was allocated fresh on
    // every call). All fields are per-round scratch, fully written and
    // consumed inside a single round step — a single engine-owned instance
    // is behavior-identical at N=1 (only the ONE-TIME MASK setup inside
    // `alloc` now runs once per engine lifetime instead of once per
    // request).
    scratch: &DFlash2SharedScratch,
    session: &mut crate::cache::Session,
    gpu_cache: &mut GpuSessionCache,
    // ADR-018 Change B: DFlash2's round loop is single-in-flight-verify
    // (one round at a time, one session) — always pool slot 0.
    gdn_pool: &mut GdnPertokPool,
    dflash_ctx: &mut DFlashCtxCache,
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
    mut bonus_hook: Option<&mut dyn FnMut(&[u32], u32) -> u32>,
    // Thinking-budget close cap (issue 387, C5): `(cap fn, </think> id)`, read once per round before the verify
    // (`df2_think_cap_steer`). `None` = no cap.
    think_cap: Option<(&dyn Fn() -> usize, u32)>,
    mut samp: Option<&mut crate::spec_decode::dspark::DSparkSampling>,
    mut on_round: Option<&mut dyn FnMut(&[u32], &[Option<laiath_sampling::RowLogprobs>]) -> bool>,
) -> Result<DFlash2GenerateResult> {
    // ---- §4.7 init-time guards ----
    let width = draft.block_size; // ADR-009 A14: block_size IS the verify width.
    if !dflash2_width_admitted(weights.config.arch_tag(), width) {
        let max_w = dflash2_max_block_size(weights.config.arch_tag());
        bail!(
            "dflash2 verify width {width} (draft.block_size) must be in [2, {max_w}] — 8 is this \
             codebase's existing MTP/DSpark verify-width ceiling (qwen_mtp_draft_size clamp, \
             laiath-engine/src/state.rs; a muse-glimmer target admits up to 16); ADR-009 §4.7/R2 \
             forbids reusing DSpark's `+1` convention here"
        );
    }
    let drafts = width - 1;
    let target_layers: Vec<usize> = draft.target_layer_ids.clone();
    if target_layers.len() != 5 || target_layers.iter().any(|&il| il >= 64) {
        bail!(
            "dflash2: target_layer_ids {target_layers:?} must have exactly 5 entries, all < 64 \
             (ADR-009 §4.7)"
        );
    }
    let vocab = weights.vocab_size;
    if (cfg.mask_token_id as usize) >= vocab {
        bail!(
            "dflash2: mask_token_id {} is >= vocab {vocab} — this is the loader's \
             `unwrap_or(target_vocab_size)` fallback sentinel, not a real trained embedding \
             row; refusing per ADR-009 §4.7 rather than silently halving the accept length",
            cfg.mask_token_id,
        );
    }
    let selector_rank = draft.config.selector_rank
        .ok_or_else(|| anyhow!("dflash2: draft.config.selector_rank missing"))?;
    let selector_top_k = draft.config.selector_top_k
        .ok_or_else(|| anyhow!("dflash2: draft.config.selector_top_k missing"))?;
    let selector_hidden_proj = draft.selector_hidden_proj.as_ref()
        .ok_or_else(|| anyhow!("dflash2: draft.selector_hidden_proj missing — not a DFlash2 draft?"))?;
    let pred_cb = draft.selector_pred_cb.as_ref()
        .ok_or_else(|| anyhow!("dflash2: draft.selector_pred_cb missing — not a DFlash2 draft?"))?;
    let succ_cb = draft.selector_succ_cb.as_ref()
        .ok_or_else(|| anyhow!("dflash2: draft.selector_succ_cb missing — not a DFlash2 draft?"))?;

    let hidden = weights.hidden_size;
    let prompt_len = prompt_ids.len();
    let n_extract = target_layers.len();
    let max_ctx = cfg.max_context.unwrap_or(prompt_len + cfg.max_new_tokens + width);
    // ADR-016 Change 5: a `windowed_thc` buffer is deliberately NOT sized to
    // `max_ctx` (that's the whole memory-saving point) — just check it's
    // large enough to hold one round's capture (`width` rows).
    if cfg.windowed_thc {
        debug_assert!(
            thc_gpu.len() >= width * n_extract * hidden,
            "dflash2: windowed thc_gpu ({} elems) is smaller than one round's capture \
             (width={width} * n_extract={n_extract} * hidden={hidden})",
            thc_gpu.len(),
        );
    } else {
        debug_assert_eq!(
            thc_gpu.len(), max_ctx * n_extract * hidden,
            "dflash2: thc_gpu was sized for a different max_ctx than this call's cfg implies \
             (alloc_thc_gpu_bf16 and dflash2_generate must agree — pass cfg.max_context explicitly)",
        );
    }

    let session_scratch = DFlash2SessionScratch { thc_gpu };
    let embd_dtype = crate::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    // ADR-010 §2.1/task 1b: keep the pre-optimization host top-k path
    // available as a bit-exact oracle behind an env kill-switch.
    let host_topk_oracle = laiath_diag::diag_env!("LAIATH_DFLASH2_HOST_TOPK").ok().as_deref() == Some("1");

    let mut output_ids: Vec<u32> = prompt_ids.to_vec();
    output_ids.push(first_token);
    let start = prompt_len;
    // Capped by the FA-decode ladder's fast-path attend_len ceiling — see
    // `dflash2_capped_max_length`. Originally this prevented a hard mid-round
    // `FA decode SDP bf16 failed` that discarded every token produced before
    // it (HTTP 200 + empty content). Post-#1359 the ceiling is 64*4096 and
    // crossing it no longer errors — it drops to the ~6x-slower per-token
    // Tier-3 path — so the cap's job is now to stop cleanly at the fast-path
    // edge rather than slide onto that cliff unannounced.
    let max_length = dflash2_capped_max_length(
        (prompt_len + cfg.max_new_tokens).min(max_ctx - width),
        width,
    );

    let raw_gguf_target_layers: Vec<usize> = target_layers.iter().map(|&il| il + 1).collect();
    let sliding_window = draft.config.sliding_window;
    // C-WIDTH: solo qwen4moe verifies `verify_width` rows (LAIATH_DFLASH2_VERIFY_WIDTH); the draft stays at `width`.
    let verify_width = effective_verify_width(
        weights.config.arch_tag(),
        false,
        width,
        std::env::var("LAIATH_DFLASH2_VERIFY_WIDTH").ok().as_deref(),
        None,
    )?;
    // C-ADAPT (t290): adaptive width only on the solo qwen4moe route with no explicit width knob and ADAPTIVE != 0.
    // The muse-glimmer arm is opt-in (`LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE=1`, off by default).
    use crate::spec_decode::dflash2_adapt::AdaptArm;
    let arm = crate::spec_decode::dflash2_adapt::spec_adapt_arm(
        weights.config.arch_tag(),
        std::env::var("LAIATH_DFLASH2_VERIFY_WIDTH").is_ok(),
        std::env::var("LAIATH_DFLASH2_ADAPTIVE").ok().as_deref(),
        std::env::var("LAIATH_MUSE_GLIMMER_SPEC_ADAPTIVE").ok().as_deref(),
    )?;
    let adaptive = arm != AdaptArm::Off;
    let mg_adaptive = arm == AdaptArm::MuseGlimmer;
    let adapt_max_w = arm.max_w(width);
    eprintln!(
        "[dflash2] start: prompt_len={prompt_len} block_size={} width={verify_width} drafts={drafts} \
         ctx={prompt_len} sliding_window={sliding_window:?} target_layers={target_layers:?} \
         (raw gguf {raw_gguf_target_layers:?}) mask_token_id={} adaptive={}",
        draft.block_size, cfg.mask_token_id, adaptive as u8,
    );

    // `dflash_scratch` is engine-global and reused across requests; clear
    // any stale incremental-context-cache watermark before this request's
    // round loop populates it fresh (same precondition as dspark.rs).
    //
    // ADR-016 Change 5: when `cfg.windowed_thc` is set, the caller
    // (`state.rs`'s chunked-prefill priming loop) already called
    // `invalidate_ctx_cache()` once, BEFORE priming the persistent K/V
    // cache chunk-by-chunk via `dflash_ingest_ctx` — invalidating again
    // here would wipe out everything that priming just built.
    if !cfg.windowed_thc {
        dflash_ctx.invalidate_ctx_cache();
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): lazily allocate (once, engine-owned
    // like the other snap_* buffers) and zero the full-window KV-integrity
    // hash buffer, once per request, BEFORE the round loop's first
    // `dev_hash_u16` accumulate call in `dflash_forward`. The zero is async
    // (enqueued on the in-order queue), so it orders itself ahead of every
    // later accumulate on that same queue with no explicit wait needed. See
    // `DFlashRoundScratch::snap_kvhash`'s doc.
    if df2_snap_enabled() {
        let n_draft_layers = draft.layers.len();
        let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS * n_draft_layers * 2;
        if dflash_round.snap_kvhash.is_none() {
            dflash_round.snap_kvhash = Some(
                gpu.alloc::<u64>(elems)
                    .map_err(|e| anyhow!("dflash snap_kvhash alloc ({elems} elems): {e:?}"))?,
            );
        }
        let ptr = dflash_round.snap_kvhash.as_ref().unwrap().as_mut_ptr();
        laiath_kernels::gpu::dev_hash_zero(ptr, elems as i32);
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): lazily allocate (once, engine-owned)
    // and zero the layer-entry input-hash buffer, once per request, BEFORE
    // the round loop's first `dev_hash_u16` accumulate call in
    // `dflash_forward`. Same async-zero-orders-itself reasoning as
    // `snap_kvhash` above. See `DFlashRoundScratch::snap_inhash`'s doc.
    if df2_snap_enabled() {
        let n_draft_layers = draft.layers.len();
        let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS * n_draft_layers
                * crate::model::drafts::dflash::DF2_SNAP_INHASH_SLOTS;
        if dflash_round.snap_inhash.is_none() {
            dflash_round.snap_inhash = Some(
                gpu.alloc::<u64>(elems)
                    .map_err(|e| anyhow!("dflash snap_inhash alloc ({elems} elems): {e:?}"))?,
            );
        }
        // Reset every request, mirroring the GPU-side zero above — this is a
        // pure host-side counter, so it doesn't need to survive across
        // requests any more than `snap_inhash` itself does.
        dflash_round.snap_tap_writes = vec![0u32; elems];
        let ptr = dflash_round.snap_inhash.as_ref().unwrap().as_mut_ptr();
        laiath_kernels::gpu::dev_hash_zero(ptr, elems as i32);
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): lazily allocate (once, engine-owned)
    // and zero the layer-0-norm-output hash buffer, once per request, BEFORE
    // the round loop's first `dev_hash_u16` accumulate call in
    // `dflash_forward`. Same async-zero-orders-itself reasoning as
    // `snap_kvhash`/`snap_inhash` above. See `DFlashRoundScratch::
    // snap_altout`'s doc.
    if df2_snap_enabled() {
        let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS;
        if dflash_round.snap_altout.is_none() {
            dflash_round.snap_altout = Some(
                gpu.alloc::<u64>(elems)
                    .map_err(|e| anyhow!("dflash snap_altout alloc ({elems} elems): {e:?}"))?,
            );
        }
        let ptr = dflash_round.snap_altout.as_ref().unwrap().as_mut_ptr();
        laiath_kernels::gpu::dev_hash_zero(ptr, elems as i32);
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP, level >= 1): lazily allocate (once,
    // engine-owned) and zero the draft_hidden_gpu/sel_hidden_bf16 hash-pair
    // buffer, once per request, BEFORE the round loop's first `dev_hash_u16`
    // accumulate call in `dflash2_draft_step`. Same async-zero-orders-itself
    // reasoning as `snap_kvhash`/`snap_inhash`/`snap_altout` above. See
    // `DFlashRoundScratch::snap_chain`'s doc.
    if df2_snap_enabled() {
        let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS * 2;
        if dflash_round.snap_chain.is_none() {
            dflash_round.snap_chain = Some(
                gpu.alloc::<u64>(elems)
                    .map_err(|e| anyhow!("dflash snap_chain alloc ({elems} elems): {e:?}"))?,
            );
        }
        let ptr = dflash_round.snap_chain.as_ref().unwrap().as_mut_ptr();
        laiath_kernels::gpu::dev_hash_zero(ptr, elems as i32);
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): lazily allocate (once, engine-owned)
    // and zero the rounds-1-2 pre-norm input chain buffer, once per
    // request, BEFORE round 1's taps in `dflash2_draft_step`/`dflash_forward`.
    // Same async-zero-orders-itself reasoning as `snap_kvhash`/`snap_inhash`/
    // `snap_altout`/`snap_chain` above. See `DFlashRoundScratch::
    // snap_prenorm`'s doc.
    if df2_snap_enabled() {
        let elems = 13usize;
        if dflash_round.snap_prenorm.is_none() {
            dflash_round.snap_prenorm = Some(
                gpu.alloc::<u64>(elems)
                    .map_err(|e| anyhow!("dflash snap_prenorm alloc ({elems} elems): {e:?}"))?,
            );
        }
        let ptr = dflash_round.snap_prenorm.as_ref().unwrap().as_mut_ptr();
        laiath_kernels::gpu::dev_hash_zero(ptr, elems as i32);
    }

    let mut rctx = DFlash2RoundCtx {
        width, verify_width, drafts, hidden, vocab, selector_rank, selector_top_k,
        embd_dtype, host_topk_oracle, eos_token_id: cfg.eos_token_id, sliding_window,
        target_layers: &target_layers,
        selector_hidden_proj, pred_cb, succ_cb,
        conf_on: false, chain_conf: std::sync::Mutex::new(Vec::new()), win_floors: Default::default(),
        q4m_rows_dev: std::sync::Mutex::new(None),
    };

    // C-DISPATCH: the target arch picks the verify/rollback functions; round loop, selector and accept rule
    // are shared. A qwen4moe target keeps its per-row recurrent-state snapshots here (no GDN pool).
    let is_q4m = weights.config.arch_tag() == crate::model::config::ModelArch::Qwen4Moe;
    // muse-glimmer: verify through `verify_muse_glimmer`, rollback by `session.pos` (no recurrent state, no snapshots).
    let is_mg = weights.config.arch_tag() == crate::model::config::ModelArch::MuseGlimmer;
    // Matrix-unit verify threshold of this request, resolved once from the adaptive arm (0 on any non-muse arch).
    let mg_opts = crate::model::forward::muse_glimmer::MgVerifyOpts {
        dpas_min_m: crate::spec_decode::dflash2_adapt::mg_dpas_min_m(
            is_mg,
            std::env::var("LAIATH_MUSE_GLIMMER_VERIFY_DPAS_MIN_M").ok().as_deref(),
            arm,
        )?,
    };
    // The `MG-SPEC` line of the last verified round, printed once the drafter context has taken that round's rows
    // (the next draft step) or the request is done: (round, vw, accept).
    let mut mg_pending: Option<(usize, usize, usize)> = None;
    let mg_verbose = is_mg && laiath_diag::diag_env!("LAIATH_DFLASH2_VERBOSE").ok().as_deref() == Some("1");
    // S1/perf (setup hotspot): the snapshot set is engine-owned (`dflash_round.q4m_snaps`) and reused across requests
    // instead of 487 allocations after the first token plus as many frees at the end of every request.
    let mut q4m_snaps = std::mem::take(&mut dflash_round.q4m_snaps);
    if is_q4m {
        // Per-request re-read of LAIATH_DFLASH2_CAPTURE (the engine-init check in lib.rs is the start-up validation);
        // also logs the KERNEL-TIER line.
        crate::model::forward::qwen4moe::capture_value()?;
        if !q4m_snaps.recycle(gpu_cache) {
            q4m_snaps = crate::model::forward::qwen4moe_verify::Qwen4MoeRowSnaps::new();
        }
        q4m_snaps.ensure(gpu, gpu_cache, width - 1)?;
    }

    // t290: per-request accept state; the cost table in `dflash_round.ctl` persists across requests.
    let mut req_acc = crate::spec_decode::dflash2_adapt::ReqAccept::new(&dflash_round.ctl);
    let mut adapt_m_hist = [0u32; 9];
    let mut adapt_explore = 0u32;
    let mut adapt_t0 = std::time::Instant::now();
    // q4m-dec F: per-round width trace (`LAIATH_DFLASH2_ADAPT_TRACE=1`, adaptive route, stderr; diagnostics only).
    let adapt_trace = laiath_diag::diag_env!("LAIATH_DFLASH2_ADAPT_TRACE").ok().as_deref() == Some("1");
    // t290 lookup (plan 4): n-gram length of the per-request index; 0 = off. Only the adaptive route takes lookup
    // rounds, so a fixed width and `LAIATH_DFLASH2_ADAPTIVE=0` never do.
    let lookup_n = if adaptive && !mg_adaptive {
        crate::spec_decode::dflash2_adapt::parse_lookup(std::env::var("LAIATH_DFLASH2_LOOKUP").ok().as_deref())?
    } else {
        0
    };
    let mut lk = crate::spec_decode::dflash2_adapt::Lookup::new(lookup_n);
    // The previous round was a lookup round (RT-104 counter) / this round is one.
    let mut prev_lookup = false;
    #[allow(unused_assignments)]
    let mut round_lookup = false;
    if mg_adaptive {
        // Muse-glimmer arm: fixed muse tune (no lookup, no confidence cut), no env tune, no platform tune.
        dflash_round.ctl.tune = if mg_opts.dpas_min_m != 0 {
            crate::spec_decode::dflash2_adapt::Tune::muse_glimmer_dpas(mg_opts.dpas_min_m)
        } else {
            crate::spec_decode::dflash2_adapt::Tune::muse_glimmer()
        };
        dflash_round.ctl.mg.explore_period = crate::spec_decode::dflash2_adapt::parse_mg_explore(
            std::env::var("LAIATH_MUSE_GLIMMER_SPEC_EXPLORE").ok().as_deref(),
        )?;
        dflash_round.ctl.begin_request(&req_acc, adapt_max_w);
    } else if adaptive {
        // A set env var is parsed and replaces the tune; unset keeps the controller's tune, which is the default
        // unless a caller (the U17 test) set `dflash_round.ctl.tune` in-process.
        // iGPU calibration (plan.md 19.14.9): a qwen4moe target on an integrated GPU starts from the measured cost
        // shape; a set env var is parsed on top of it, an unset one installs it once (a tune already set is kept).
        let q4m_igpu = is_q4m && laiath_kernels::gpu::q4m_igpu_batch_kernels();
        if let Ok(raw) = std::env::var("LAIATH_DFLASH2_ADAPT_TUNE") {
            dflash_round.ctl.tune = crate::spec_decode::dflash2_adapt::parse_adapt_tune_on(
                Some(&raw),
                crate::spec_decode::dflash2_adapt::Tune::for_platform(q4m_igpu),
            )?;
        } else if let Some(t) = crate::spec_decode::dflash2_adapt::platform_tune(&dflash_round.ctl.tune, q4m_igpu) {
            dflash_round.ctl.tune = t;
            eprintln!("[dflash2] adapt tune platform=igpu c0={}:{} free={}", t.c0_base, t.c0_slope, t.free_max);
        }
        // q4m-dec F: width rule. `LAIATH_DFLASH2_ADAPT_POLICY` (rate|legacy) wins; unset keeps a `policy=` tune key, else
        // the default `DEF_POLICY_RATE`.
        let tune_has_policy = std::env::var("LAIATH_DFLASH2_ADAPT_TUNE").map(|t| t.contains("policy=")).unwrap_or(false);
        match std::env::var("LAIATH_DFLASH2_ADAPT_POLICY") {
            Ok(raw) => dflash_round.ctl.tune.rate = crate::spec_decode::dflash2_adapt::parse_policy(Some(&raw))?,
            Err(_) if !tune_has_policy => {
                dflash_round.ctl.tune.rate = crate::spec_decode::dflash2_adapt::parse_policy(None)?
            }
            Err(_) => {}
        }
        crate::spec_decode::dflash2_adapt::apply_rate_conf_default(
            &mut dflash_round.ctl.tune,
            std::env::var("LAIATH_DFLASH2_ADAPT_TUNE").ok().as_deref(),
        );
        dflash_round.ctl.begin_request(&req_acc, adapt_max_w);
    }
    // WP-S1p12: the draft step computes the chain confidence only for the cut (adaptive route, `conf=` set) or the
    // calibration diagnostic; the cut is on by default on the adaptive route (`conf=0.3`, `conf=off` disables it);
    // the calibration diagnostic is off by default.
    let conf_diag = laiath_diag::diag_env!("LAIATH_DFLASH2_CONF_DIAG").ok().as_deref() == Some("1");
    let conf_tau = if adaptive { dflash_round.ctl.tune.conf } else { None };
    // The muse-glimmer per-round width reads the chain confidence of every drafter round.
    rctx.conf_on = conf_tau.is_some() || conf_diag || mg_adaptive;
    // Drafter rounds of this request whose chain confidence at draft position 4 sits in a bin with accept rate >= 0.5.
    let mut mg_past4 = 0u32;
    // Drafter rounds where the policy itself verified a width of 5 or more.
    let mut mg_chosen_wide = 0u32;
    let mut conf_cal = crate::spec_decode::dflash2_adapt::ConfCal::default();
    let mut adapt_cut = 0u32;
    #[allow(unused_assignments)]
    let mut round_cut = false;
    #[allow(unused_assignments)]
    let mut round_explore = false;
    // The width the muse policy picked this round (`None` for a lookup round or a round without chain confidence).
    #[allow(unused_assignments)]
    let mut round_mg_decided: Option<(usize, bool)> = None;
    crate::model::forward::qwen4moe_moe::expert_union_reset();

    let mut slot = DFlash2SlotState {
        scratch_index: 0,
        phase: DFlash2Phase::ReadyToDraft,
        chosen: Vec::new(),
        block_ids_final: Vec::new(),
        pos_start: 0,
        ctx_len: 0,
        output_ids,
        start,
        rounds: 0,
        acceptance_lengths: Vec::new(),
        stop_hit: None,
        max_new_tokens: cfg.max_new_tokens,
        max_length,
        prompt_len,
        stop_token_ids: cfg.stop_token_ids.clone(),
        windowed_thc: cfg.windowed_thc,
        snap_host_chain: Vec::new(),
        snap_host_chain_pending: None,
    };

    // 018-3b Step 2: scheduler-style stepper, still driven synchronously to
    // completion on this same call/thread (still N=1) — draft/verify are
    // interleaved on ONE slot here; a future multi-session scheduler would
    // instead round-robin `dflash2_draft_step`/`dflash2_verify_step` across
    // many `DFlash2SlotState`s on this same driver thread.
    let mut cancelled = false;
    loop {
        match slot.phase {
            DFlash2Phase::ReadyToDraft => {
                if slot.start >= slot.max_length {
                    slot.phase = DFlash2Phase::Done;
                    continue;
                }
                round_lookup = false;
                round_cut = false;
                round_explore = false;
                round_mg_decided = None;
                if lookup_n > 0 {
                    // t290 lookup round (plan 4.2-4.3). Score the proposals the committed tokens now decide, index
                    // the new tokens, propose from the latest earlier match of the last `n` tokens.
                    let toks = &slot.output_ids[..=slot.start];
                    lk.score(toks);
                    lk.index(toks);
                    let prop = lk.propose(toks, adapt_max_w - 1);
                    // m* = the width the drafter round would run (current hold); `pick` is not called for a
                    // lookup round so the drafter-round counters stay untouched (RT-104).
                    let m_star = dflash_round.ctl.cur.clamp(2, adapt_max_w);
                    if lk.wins(&dflash_round.ctl, &req_acc, prop.len(), adapt_max_w, m_star) {
                        adapt_t0 = std::time::Instant::now(); // DA-29: from before the pre-ingest
                        if slot.windowed_thc {
                            // RT-92: this verify writes its rows at local row 0 of the windowed buffer, so the rows
                            // the previous verify left there are ingested NOW (the range `dflash_forward` would
                            // ingest at the top of a draft step), nothing after this round's verify.
                            if dflash_ctx.valid_ctx_len() < slot.start {
                                crate::model::drafts::dflash::dflash_ingest_ctx(
                                    draft, &session_scratch.thc_gpu, slot.start, dflash_ctx, dflash_round,
                                )?;
                            }
                            if dflash_ctx.valid_ctx_len() != slot.start {
                                bail!(
                                    "dflash2 lookup round {}: draft ctx watermark {} != slot.start {} after the \
                                     pre-verify ingest",
                                    slot.rounds + 1, dflash_ctx.valid_ctx_len(), slot.start,
                                );
                            }
                        }
                        slot.rounds += 1;
                        slot.ctx_len = slot.start;
                        let mut block = Vec::with_capacity(1 + prop.len());
                        block.push(slot.output_ids[slot.start]);
                        block.extend_from_slice(&prop);
                        rctx.verify_width = prop.len() + 1;
                        // RT-114: a lookup round has no chain confidence; the cut and `ConfCal` read it on drafter rounds only.
                        rctx.chain_conf.lock().unwrap().clear();
                        slot.chosen = prop;
                        slot.block_ids_final = block;
                        slot.phase = DFlash2Phase::ReadyToVerify;
                        round_lookup = true;
                        prev_lookup = true;
                        continue;
                    }
                }
                if prev_lookup {
                    dflash_round.ctl.lk_stats.draft_after_lookup += 1;
                    prev_lookup = false;
                }
                if adaptive {
                    if mg_adaptive {
                        // Muse-glimmer: the draft always runs at the widest width; the verify width is chosen after
                        // the draft from its chain confidence (below).
                        rctx.verify_width = adapt_max_w;
                    } else {
                        // The round width is carried by the local round ctx; the draft `sel` and the verify
                        // `vw` both read it.
                        rctx.verify_width = dflash_round.ctl.pick(&req_acc, adapt_max_w);
                        // An explore round is one `pick` sent above `cur`; explores are taken only when they can
                        // win.
                        if rctx.verify_width > dflash_round.ctl.cur {
                            adapt_explore += 1;
                            round_explore = true;
                        }
                    }
                    // RT-95: round timer, adaptive route only.
                    adapt_t0 = std::time::Instant::now();
                }
                dflash2_draft_step(
                    draft, weights, &rctx, &session_scratch, &scratch,
                    dflash_ctx, dflash_round, gpu, &mut slot,
                )?;
                if let Some((round, vw, accept)) = mg_pending.take() {
                    // The draft step above ingested the previous round's committed rows into the drafter context.
                    eprintln!(
                        "MG-SPEC round={round} vw={vw} accept={accept} pos={} start={} ctx_end={}",
                        session.pos, slot.start, dflash_ctx.valid_ctx_len(),
                    );
                }
                if mg_adaptive {
                    // Muse-glimmer per-round width: expected tokens per ms over the chain confidence and the measured
                    // per-width cost; only the number of verified draft positions changes. The draft is not re-run
                    // (`chosen` does not depend on the width). The round keeps its cost sample (`round_cut` unset).
                    let decided = {
                        let cc = rctx.chain_conf.lock().unwrap();
                        if cc.len() == slot.chosen.len() {
                            if dflash_round.ctl.mg.past4(&cc) {
                                mg_past4 += 1;
                            }
                            Some(crate::spec_decode::dflash2_adapt::mg_round_width(&cc, &mut dflash_round.ctl, adapt_max_w))
                        } else {
                            None
                        }
                    };
                    round_mg_decided = decided;
                    if let Some((m, explore)) = decided {
                        rctx.verify_width = crate::spec_decode::dflash2_adapt::mg_cut(
                            &mut slot.chosen, &mut slot.block_ids_final, m,
                        );
                        if explore {
                            adapt_explore += 1;
                            round_explore = true;
                        }
                    }
                }
                // R4-1 confidence cut (adaptive route, `conf=` set, drafter rounds only; a fixed width and lookup
                // rounds never cut). The draft pass is not re-run: `chosen` does not depend on `sel` (RT-96 / DA-33), so
                // its prefix equals a narrower draft's chain. An explore round is never cut, so an explore always
                // measures `min(cur+2, max_w)`. A cut round records no cost sample (RT-115): the draft head ran at the
                // picked `sel` and the verify at `1 + n`, so `observe` takes the cut flag.
                if let Some(tau) = conf_tau {
                    if !round_explore {
                        let n = {
                            let cc = rctx.chain_conf.lock().unwrap();
                            if cc.len() == slot.chosen.len() {
                                if dflash_round.ctl.tune.rate && dflash_round.ctl.tune.cut_cost {
                                    // q4m-dec F: cost-aware cut (`cut=cost`): the threshold follows the round cost.
                                    dflash_round.ctl.cost_cut_len(&req_acc, &cc)
                                } else {
                                    crate::spec_decode::dflash2_adapt::conf_cut_len(&cc, Some(tau))
                                }
                            } else {
                                slot.chosen.len()
                            }
                        };
                        if n < slot.chosen.len() {
                            slot.chosen.truncate(n);
                            slot.block_ids_final.truncate(1 + n);
                            rctx.verify_width = 1 + n;
                            adapt_cut += 1;
                            round_cut = true;
                        }
                    }
                }
            }
            DFlash2Phase::ReadyToVerify => {
                // ADR-018 Change B: DFlash2's synchronous N=1 bypass is
                // single-in-flight-verify (one round at a time, one
                // session) — always pool slot 0.
                if let Some((cap_fn, close_id)) = think_cap {
                    let cap = cap_fn();
                    if is_q4m || is_mg {
                        // Only the q4m and muse verifies read `rctx.verify_width`; a cap at or past the verified drafts
                        // (`verify_width - 1`) does not bind and must not widen the verify.
                        // `round_cut` keeps the adaptive cost model from sampling this round (RT-115).
                        if cap < rctx.verify_width.saturating_sub(1)
                            && df2_think_cap_steer(&mut slot.chosen, &mut slot.block_ids_final, cap, close_id)
                        {
                            rctx.verify_width = 1 + slot.chosen.len();
                            round_cut = true;
                        }
                    } else if cap < slot.chosen.len() {
                        // The dense verify is fixed at `rctx.width` rows (it bails on any other posterior length),
                        // so it cannot narrow: plant `</think>` at draft `cap` instead. Rows past it are discarded
                        // by the rollback; the accept stops at `cap` unless the target itself predicts `</think>`
                        // there (a natural close, which disarms the pending close in the emitter).
                        slot.chosen[cap] = close_id;
                        slot.block_ids_final[1 + cap] = close_id;
                    }
                }
                // `vw` = the width the round verified: the picked width, or narrower on the max_tokens tail / the
                // context edge (qwen4moe only; the qwen35 arm verifies the picked width).
                let round_start = slot.start;
                let mut round_lps;
                let vw = if is_q4m {
                    let (vw, lps) = dflash2_verify_step_qwen4moe(
                        weights, &rctx, &session_scratch, session, gpu, gpu_cache,
                        &mut q4m_snaps, &mut slot, samp.as_deref_mut(),
                    )?;
                    round_lps = lps;
                    vw
                } else if is_mg {
                    let vw = dflash2_verify_step_muse_glimmer(
                        weights, &rctx, &session_scratch, session, gpu, gpu_cache, &mut slot, mg_opts,
                    )?;
                    if mg_verbose {
                        let accept = slot.acceptance_lengths.last().copied().unwrap_or(1).saturating_sub(1);
                        mg_pending = Some((slot.rounds, vw, accept));
                    }
                    round_lps = Vec::new();
                    vw
                } else {
                    round_lps = dflash2_verify_step(
                        weights, &rctx, &session_scratch, session, gpu, gpu_cache, gdn_pool,
                        &mut slot, samp.as_deref_mut(),
                    )?;
                    rctx.verify_width
                };
                if let Some(hook) = bonus_hook.as_mut() {
                    if slot.stop_hit.is_none() {
                        // After the step `start` indexes the bonus and the last `acceptance_lengths` entry is
                        // `accept_len + 1`, so the accepted drafts are `output_ids[start + 1 - n .. start]`.
                        let n = *slot.acceptance_lengths.last().unwrap();
                        let accepted: Vec<u32> = slot.output_ids[slot.start + 1 - n..slot.start].to_vec();
                        let bonus = slot.output_ids[slot.start];
                        let replaced = hook(&accepted, bonus);
                        slot.output_ids[slot.start] = replaced;
                        if replaced != bonus {
                            // A forced close was not drawn from a row: it carries no logprob entry.
                            if let Some(lp) = round_lps.get_mut(n - 1) {
                                *lp = None;
                            }
                        }
                    }
                }
                if let Some(emit) = on_round.as_mut() {
                    let kept_len = dflash2_kept_len(
                        slot.output_ids.len(), slot.prompt_len, slot.max_new_tokens, slot.stop_hit,
                    );
                    let ids = &slot.output_ids[round_emit_range(round_start, slot.start, kept_len)];
                    round_lps.resize(ids.len(), None);
                    if !emit(ids, &round_lps) {
                        cancelled = true;
                        slot.phase = DFlash2Phase::Done;
                    }
                }
                // RT-115: a round clamped by the tail or the context edge is observed at its verified width with
                // the cut flag (no cost sample), like a confidence-cut round.
                let narrowed = vw < rctx.verify_width;
                if adaptive {
                    // One sync after the verify (covers the q4m_rollback_session enqueue): the round is charged
                    // its own rollback (RT-95, DA-29).
                    // q4m_dec G (`LAIATH_G_ADAPT_NOSYNC=1`, default off): no drain here; the verify argmax readback
                    // already waited for the verify, so the sample covers draft + verify of this round and the
                    // rollback enqueued at its end is charged to the NEXT round (it runs on the GPU while the host
                    // launches that round's draft). Cost-sample semantics shift by one rollback; documented in G/STATUS.
                    if !g_adapt_nosync() {
                        gpu.sync();
                    }
                    g_mark(14);
                    let ms = adapt_t0.elapsed().as_secs_f64() * 1000.0;
                    let m = vw;
                    let accepted = slot.acceptance_lengths.last().copied().unwrap_or(1).saturating_sub(1);
                    if round_lookup {
                        // Lookup rounds feed `c_lk(m)` and the counters only, never `p[j]` or `c(m)` (RT-104).
                        dflash_round.ctl.lookup_observe(m, accepted, ms);
                    } else {
                        dflash_round.ctl.observe(&mut req_acc, m, accepted, ms, round_cut || narrowed);
                        adapt_m_hist[m] += 1;
                        if dflash_round.ctl.tune.cut_cost {
                            let cc = rctx.chain_conf.lock().unwrap();
                            if cc.len() + 1 >= m {
                                let v: Vec<f32> = cc.clone();
                                drop(cc);
                                dflash_round.ctl.cal_record(&v, m - 1, accepted);
                            }
                        }
                        if adapt_trace {
                            let c = &dflash_round.ctl;
                            let r: Vec<String> = (2..=width).map(|w| format!("{:.4}", c.rate_at(&req_acc, w))).collect();
                            eprintln!(
                                "DF2-RTRACE r={} m={m} cur={} acc={accepted} ms={ms:.3} cut={} exp={} rate={}",
                                slot.rounds, c.cur, round_cut as u8, round_explore as u8, r.join(","),
                            );
                        }
                        if mg_adaptive {
                            if crate::spec_decode::dflash2_adapt::mg_wide_pick(round_mg_decided, m) {
                                mg_chosen_wide += 1;
                            }
                            // The accept rate by confidence bin learns from the positions this round verified.
                            let cc = rctx.chain_conf.lock().unwrap();
                            if cc.len() + 1 >= m {
                                dflash_round.ctl.mg.rate.record(&cc, m - 1, accepted);
                            }
                        }
                    }
                } else {
                    g_mark(14);
                    // Fixed route: the histogram only feeds `CutStats` (the `DF2-ADAPT` line is adaptive-only).
                    // The histogram holds widths up to 8; a muse verify is up to 16 wide and has no slot above 8.
                    if let Some(c) = adapt_m_hist.get_mut(vw) {
                        *c += 1;
                    }
                }
                // `DF2-CONF-CAL`: drafter rounds only (a lookup round adds nothing, RT-114); positions cut off are not
                // counted because only the `m - 1` verified ones are.
                if conf_diag && !round_lookup {
                    let accepted = slot.acceptance_lengths.last().copied().unwrap_or(1).saturating_sub(1);
                    let cc = rctx.chain_conf.lock().unwrap();
                    conf_cal.record(&cc, vw - 1, accepted);
                }
            }
            DFlash2Phase::Done => {
                if let Some((round, vw, accept)) = mg_pending.take() {
                    // The request ends here, so no later draft step ingests the last round's rows. The round line is
                    // defined as printed after the drafter-context ingest of the round, so (verbose only; the drafter
                    // context is invalidated before the next request) ingest the committed rows the next draft step
                    // would have ingested, the same windowed ingest as the lookup round's pre-verify ingest. A failed
                    // ingest is reported and leaves the watermark short, which the round line then shows.
                    if slot.windowed_thc && dflash_ctx.valid_ctx_len() < slot.start {
                        if let Err(e) = crate::model::drafts::dflash::dflash_ingest_ctx(
                            draft, &session_scratch.thc_gpu, slot.start, dflash_ctx, dflash_round,
                        ) {
                            eprintln!("MG-SPEC final-round ingest failed: {e:#}");
                        }
                    }
                    eprintln!(
                        "MG-SPEC round={round} vw={vw} accept={accept} pos={} start={} ctx_end={}",
                        session.pos, slot.start, dflash_ctx.valid_ctx_len(),
                    );
                }
                break;
            }
        }
    }
    dflash_round.ctl.lk_stats.yield_final = lk.yield_;
    dflash_round.ctl.cut_stats = crate::spec_decode::dflash2_adapt::CutStats { cut: adapt_cut, m_hist: adapt_m_hist };
    // R4-2: the expert-union probe records of this request's verify calls (empty unless `LAIATH_Q4M_EXPERT_UNION=1`).
    let mut expert_union = crate::spec_decode::dflash2_adapt::ExpertUnionStats::default();
    for (il, dtype, distinct, m) in crate::model::forward::qwen4moe_moe::expert_union_drain() {
        expert_union.add(il, dtype, distinct, m);
    }
    if is_q4m {
        // Lazy-commit / flip modes of the row snapshots: hand every handle back to the cache before the request ends.
        q4m_snaps.settle(gpu_cache)?;
        // Settled: every slot holds its own allocation again; keep the set for the next request.
        dflash_round.q4m_snaps = q4m_snaps;
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): pull the host-side candidate-chain
    // hash log out before `slot.finalize()` consumes `slot` — see
    // `DFlash2SlotState::snap_host_chain`'s doc.
    let snap_host_chain = std::mem::take(&mut slot.snap_host_chain);

    // ADR-017 018-3b R11: single implementation of the output-truncation +
    // `mean_accept_len` formula, shared with the (future) scheduler
    // completion path.
    let mut result = slot.finalize();
    result.cancelled = cancelled;

    eprintln!(
        "[dflash2] done: rounds={} acceptance_lengths={:?} mean_accept_len={:.3} out_len={}",
        result.rounds, result.acceptance_lengths, result.mean_accept_len, result.output_ids.len(),
    );
    if mg_adaptive {
        eprintln!(
            "{}{}",
            df2_adapt_line("MG-SPEC-ADAPT", &adapt_m_hist, adapt_explore, &dflash_round.ctl),
            dflash_round.ctl.mg.line_suffix(mg_past4, result.rounds, mg_chosen_wide),
        );
    }
    // R18 verify counters (process-cumulative); iGPU only, so the B70 log is unchanged.
    {
        use crate::model::forward::qwen4moe_verify_rule as rule;
        if laiath_kernels::gpu::q4m_igpu_batch_kernels() && rule::verify_totals().calls > 0 {
            eprintln!("{}", rule::verify_totals_line());
        }
    }
    // One line per request, both arches (consumed by df2_cases.py).
    if laiath_diag::diag_env!("LAIATH_DFLASH2_STATS").ok().as_deref() == Some("1") {
        eprintln!("{}", df2_accept_hist_line(&result.acceptance_lengths));
        if adaptive {
            let mut line = df2_adapt_line("DF2-ADAPT", &adapt_m_hist, adapt_explore, &dflash_round.ctl);
            if conf_tau.is_some() {
                line.push_str(&format!(" cut={adapt_cut}"));
            }
            line.push_str(if dflash_round.ctl.tune.rate { " policy=rate" } else { " policy=legacy" });
            eprintln!("{line}");
            eprintln!("{}", df2_lookup_line(result.rounds, &dflash_round.ctl.lk_stats));
        }
        if conf_diag {
            eprintln!("{}", conf_cal.line());
        }
        for l in expert_union.lines() {
            eprintln!("{l}");
        }
    }

    // Diagnostic only (LAIATH_DFLASH2_SNAP): one blocking D2H readback of the
    // per-layer snapshot arena, AFTER the round loop has fully completed —
    // the only place in this call a blocking D2H is allowed for this
    // feature. See `DFlashRoundScratch::snap_buf`'s doc / this module's
    // `df2_snap_enabled` doc for why the measured region itself stays
    // synchronization-free.
    if df2_snap_enabled() {
        // Pure host-side candidate-selection-chain hash log (Task per
        // LAIATH_DFLASH2_SNAP host-chain instrument) — zero GPU cost, no
        // copy_to_host/sync, just formatting already-in-memory host data.
        // See `DFlash2SlotState::snap_host_chain`'s doc.
        //
        // Merged in here (LAIATH_DFLASH2_SNAP level >= 1): the GPU-side
        // draft_hidden_gpu/sel_hidden_bf16 hash pair from `snap_chain`, one
        // blocking D2H readback (same "only blocking D2H site" as the rest
        // of this diagnostic block). See `DFlashRoundScratch::snap_chain`'s
        // doc.
        let snap_chain_host: Vec<u64> = if let Some(buf) = dflash_round.snap_chain.as_ref() {
            let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS * 2;
            let mut host = vec![0u64; elems];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap chain readback d2h: {e:?}"))?;
            host
        } else {
            Vec::new()
        };
        for (r, hp_hash, unary_hash, cand_hash, chosen_hash, post_hash, accept) in &snap_host_chain {
            let (dh_hash, selh_hash) = if *r >= 1
                && *r <= crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS
                && !snap_chain_host.is_empty()
            {
                (snap_chain_host[(*r - 1) * 2], snap_chain_host[(*r - 1) * 2 + 1])
            } else {
                (0u64, 0u64)
            };
            eprintln!(
                "[df2host] r={r} dh={dh_hash:016x} selh={selh_hash:016x} hp={hp_hash:016x} \
                 unary={unary_hash:016x} cand={cand_hash:016x} chosen={chosen_hash:016x} \
                 post={post_hash:016x} accept={accept}",
            );
        }

        let n_draft_layers = draft.layers.len();
        let stride = dflash_round.max_q_len() * hidden;
        let captured_rounds = result.rounds.min(
            crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS,
        );
        if let Some(buf) = dflash_round.snap_buf.as_ref() {
            let n = captured_rounds * n_draft_layers;
            let mut host = vec![0f32; n * stride];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap readback d2h: {e:?}"))?;
            eprintln!(
                "[df2snap] begin rounds={captured_rounds} layers={n_draft_layers} qlen={width} hidden={hidden}",
            );
            for r in 1..=captured_rounds {
                for l in 0..n_draft_layers {
                    let slot = (r - 1) * n_draft_layers + l;
                    let off = slot * stride;
                    let h = fnv1a(&host[off..off + width * hidden]);
                    eprintln!("[df2snap] r={r} l={l} h={h:016x}");
                }
            }
            eprintln!(
                "[df2snap] end captured={n} truncated={}",
                dflash_round.snap_truncated,
            );
        }

        // thc snapshot (candidate: target-side numeric divergence) — see
        // `dflash2_draft_step`'s snapshot site / `DFlashRoundScratch::
        // snap_thc`'s doc.
        if let Some(buf) = dflash_round.snap_thc.as_ref() {
            let row_stride = n_extract * hidden;
            let dst_slot_stride = crate::model::drafts::dflash::DF2_SNAP_ROWS * row_stride;
            let n = captured_rounds * dst_slot_stride;
            let mut host = vec![0u16; n];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap thc readback d2h: {e:?}"))?;
            for r in 1..=captured_rounds {
                let off = (r - 1) * dst_slot_stride;
                let h = fnv1a(&host[off..off + dst_slot_stride]);
                eprintln!("[df2snap] t r={r} thc={h:016x}");
            }
        }

        // KV cache-carry snapshot (candidate: draft-side ingest divergence) —
        // see `dflash_forward`'s snapshot site / `DFlashRoundScratch::
        // snap_kv`'s doc.
        if let Some(buf) = dflash_round.snap_kv.as_ref() {
            let n_kv_heads = draft.config.n_kv_heads;
            let head_dim = draft.config.head_dim;
            let slot_size = crate::model::drafts::dflash::DF2_SNAP_ROWS * head_dim;
            let round_stride = n_draft_layers * 2 * n_kv_heads * slot_size;
            let n = captured_rounds * round_stride;
            let mut host = vec![0u16; n];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap kv readback d2h: {e:?}"))?;
            for r in 1..=captured_rounds {
                for l in 0..n_draft_layers {
                    for kv in 0..2usize {
                        for h in 0..n_kv_heads {
                            let off = (r - 1) * round_stride
                                + (l * 2 * n_kv_heads + kv * n_kv_heads + h) * slot_size;
                            let hash = fnv1a(&host[off..off + slot_size]);
                            eprintln!("[df2snap] k r={r} l={l} kv={kv} h={h} hash={hash:016x}");
                        }
                    }
                }
            }
        }

        // Full-live-attention-window KV integrity hash (candidate: corruption
        // of older ctx-cache rows outside `snap_kv`'s narrower newly-written
        // range) — see `dflash_forward`'s snapshot site / `DFlashRoundScratch::
        // snap_kvhash`'s doc.
        if let Some(buf) = dflash_round.snap_kvhash.as_ref() {
            let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS * n_draft_layers * 2;
            let mut host = vec![0u64; elems];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap kvhash readback d2h: {e:?}"))?;
            for r in 1..=captured_rounds {
                for l in 0..n_draft_layers {
                    for kv in 0..2usize {
                        let idx = (r - 1) * n_draft_layers * 2 + l * 2 + kv;
                        eprintln!("[df2snap] w r={r} l={l} kv={kv} hash={:016x}", host[idx]);
                    }
                }
            }
        }

        // Layer-entry input snapshot (candidate: closes the coverage gap
        // where `snap_buf` only ever captures state AFTER a layer finishes)
        // — see `dflash_forward`'s two snapshot sites (pre-loop + top of
        // loop body) / `DFlashRoundScratch::snap_inhash`'s doc.
        if let Some(buf) = dflash_round.snap_inhash.as_ref() {
            let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS * n_draft_layers
                * crate::model::drafts::dflash::DF2_SNAP_INHASH_SLOTS;
            let mut host = vec![0u64; elems];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap inhash readback d2h: {e:?}"))?;
            for r in 1..=captured_rounds {
                for l in 0..n_draft_layers {
                    let base = ((r - 1) * n_draft_layers + l)
                        * crate::model::drafts::dflash::DF2_SNAP_INHASH_SLOTS;
                    let hid = host[base];
                    let n1 = host[base + 1];
                    let w = host[base + 2];
                    eprintln!("[df2snap] i r={r} l={l} hid={hid:016x} n1={n1:016x} w={w:016x}");
                }
            }
        }

        // Layer-0 actual-norm-output hash — see `dflash_forward`'s snapshot
        // site / `DFlashRoundScratch::snap_altout`'s doc. `dev_hash_u16`'s
        // output is already a hash, printed directly (matching the
        // `[df2snap] w` convention above, not re-hashed).
        if let Some(buf) = dflash_round.snap_altout.as_ref() {
            let elems = crate::model::drafts::dflash::DF2_SNAP_MAX_ROUNDS;
            let mut host = vec![0u64; elems];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap altout readback d2h: {e:?}"))?;
            for r in 1..=captured_rounds {
                eprintln!("[df2snap] a r={r} altout={:016x}", host[r - 1]);
            }
        }

        // Round-1-only pre-norm input chain (candidate: verifies the layer-0
        // input-norm kernel's INPUTS are bit-identical before concluding the
        // kernel itself diverges) — see `dflash2_draft_step`'s tap P1 /
        // `dflash_forward`'s taps P2/P3 / `DFlashRoundScratch::
        // snap_prenorm`'s doc.
        if let Some(buf) = dflash_round.snap_prenorm.as_ref() {
            let mut host = [0u64; 13];
            buf.copy_to_host(&mut host)
                .map_err(|e| anyhow!("df2snap prenorm readback d2h: {e:?}"))?;
            for r in 1..=2usize {
                let base = (r - 1) * 6;
                let thc = if r == 2 { host[12] } else { 0u64 };
                eprintln!(
                    "[df2snap] p r={r} noise={:016x} hidpre={:016x} w={:016x} n1={:016x} \
                     kvk={:016x} kvv={:016x} thc={:016x}",
                    host[base], host[base + 1], host[base + 2], host[base + 3],
                    host[base + 4], host[base + 5], thc,
                );
            }
        }

        // Diagnostic (LAIATH_DFLASH2_SNAP): host-side write-count self-check
        // for `snap_inhash` — see `DFlashRoundScratch::snap_tap_writes`'s doc.
        // Every slot should read exactly 1 write.
        {
            let writes = &dflash_round.snap_tap_writes;
            let total = writes.len();
            let slots_ne1 = writes.iter().filter(|v| **v != 1).count();
            eprintln!("[df2snap] taps written={total} slots_ne1={slots_ne1}");
        }

        // Control-flow ints logged per round by `dflash_forward` — see
        // `DFlashRoundScratch::snap_ctx_log`'s doc.
        for (r, ctx_len, valid, cache_base, cwstart, windowed, rebase) in
            dflash_round.snap_ctx_log.drain(..)
        {
            eprintln!(
                "[df2snap] c r={r} ctx_len={ctx_len} valid={valid} cache_base={cache_base} \
                 cwstart={cwstart} windowed={} rebase={}",
                windowed as u8, rebase as u8,
            );
        }
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// Non-SYCL stub so the module compiles with `--no-default-features`
// ---------------------------------------------------------------------------

#[cfg(not(feature = "sycl"))]
pub fn dflash2_generate_requires_sycl() -> ! {
    panic!("dflash2_generate requires the `sycl` feature")
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// R4-3b: `df2_stage_split` returns bit-identical ids / values / hp for sel 1..=7 (k 16, rank 64), NaN, -inf and
    /// -0.0 bits included; positive control: a one-element-shifted layout does not round-trip.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_d2h_stage_split_bit_round_trip() {
        let (k, rank) = (16usize, 64usize);
        let specials = [f32::NAN, f32::NEG_INFINITY, -0.0f32, f32::INFINITY, 1.0e-45, f32::MAX];
        for sel in 1..=7usize {
            let ids: Vec<i32> = (0..sel * k).map(|i| (i as i32) * 37 - 5).collect();
            let vals: Vec<f32> = (0..sel * k)
                .map(|i| if i % 5 == 0 { specials[i % specials.len()] } else { i as f32 * 0.37 - 4.0 })
                .collect();
            let hp: Vec<f32> = (0..sel * rank)
                .map(|i| if i % 7 == 0 { specials[(i / 7) % specials.len()] } else { -(i as f32) * 1.25 })
                .collect();
            let mut buf: Vec<u32> = Vec::new();
            buf.extend(ids.iter().map(|&x| x as u32));
            buf.extend(vals.iter().map(|x| x.to_bits()));
            buf.extend(hp.iter().map(|x| x.to_bits()));
            assert_eq!(buf.len(), sel * (2 * k + rank));
            let (i2, v2, h2) = df2_stage_split(&buf, sel, k, rank);
            assert_eq!(i2, ids, "sel {sel} ids");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&v2), bits(&vals), "sel {sel} vals");
            assert_eq!(bits(&h2), bits(&hp), "sel {sel} hp");
            // Control: a split at the wrong `sel` (layout shifted) must not reproduce the values.
            if sel > 1 {
                let (_, v3, _) = df2_stage_split(&buf, sel - 1, k, rank);
                assert_ne!(bits(&v3), bits(&vals[..(sel - 1) * k]), "sel {sel}: control split must differ");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_vw_parse() {
        assert_eq!(parse_verify_width(None, 8).unwrap(), DF2_VERIFY_WIDTH_DEFAULT);
        assert_eq!(DF2_VERIFY_WIDTH_DEFAULT, 3);
        for w in 2..=8usize {
            assert_eq!(parse_verify_width(Some(&w.to_string()), 8).unwrap(), w);
        }
        for bad in ["1", "9", "abc", "", "0", "-3"] {
            assert!(parse_verify_width(Some(bad), 8).is_err(), "{bad:?} must be rejected");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_vw_effective() {
        use crate::model::config::ModelArch;
        for raw in [Some("1"), Some("9"), Some("abc"), None] {
            assert_eq!(effective_verify_width(ModelArch::Qwen35Dense, false, 8, raw, None).unwrap(), 8);
        }
        // S2 (Q-S2-3 a): batched qwen4moe returns the session's width; no slot width -> block_size; raw never read.
        assert_eq!(effective_verify_width(ModelArch::Qwen4Moe, true, 8, Some("1"), None).unwrap(), 8);
        assert_eq!(effective_verify_width(ModelArch::Qwen4Moe, true, 8, Some("1"), Some(3)).unwrap(), 3);
        assert_eq!(effective_verify_width(ModelArch::Qwen4Moe, true, 8, None, Some(20)).unwrap(), 8);
        assert_eq!(effective_verify_width(ModelArch::Qwen35Dense, true, 8, None, Some(3)).unwrap(), 8);
        assert_eq!(effective_verify_width(ModelArch::Qwen4Moe, false, 8, Some("4"), Some(6)).unwrap(), 4);
        assert!(effective_verify_width(ModelArch::Qwen4Moe, false, 8, Some("1"), None).is_err());
        assert_eq!(effective_verify_width(ModelArch::Qwen4Moe, false, 8, None, None).unwrap(), 3);
        assert!(effective_verify_width(ModelArch::Qwen4Moe, false, 4, Some("6"), None).is_err());
        assert_eq!(effective_verify_width(ModelArch::Qwen4Moe, false, 4, None, None).unwrap(), 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_vw_accept_plan() {
        for w in 2..=8usize {
            // chosen has 7 drafts; posterior has exactly w rows (a read past posterior[w-1] would panic).
            let chosen: Vec<u32> = (100..107).collect();
            for a in [0usize, 1, w - 2, w - 1] {
                let a = a.min(w - 1);
                let mut posterior: Vec<u32> = vec![999; w];
                for i in 0..a {
                    posterior[i] = chosen[i];
                }
                if a < w - 1 {
                    posterior[a] = 5; // mismatch at draft a
                }
                let (got, restore) = accept_plan(&chosen, &posterior, w);
                assert_eq!(got, a, "w={w} a={a}");
                if a == w - 1 {
                    assert_eq!(restore, None, "w={w} full accept needs no restore");
                } else {
                    assert_eq!(restore, Some(a), "w={w} a={a}");
                }
                assert!(got < w);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_think_cap_steer_cuts_and_steers() {
        use super::df2_think_cap_steer;
        let fresh = || (vec![5u32, 6, 7], vec![9u32, 5, 6, 7]);
        // cap at or past the drafts: no change
        let (mut c, mut b) = fresh();
        assert!(!df2_think_cap_steer(&mut c, &mut b, 3, 42));
        assert_eq!((c, b), fresh());
        // cap 2: keep two drafts
        let (mut c, mut b) = fresh();
        assert!(df2_think_cap_steer(&mut c, &mut b, 2, 42));
        assert_eq!((c, b), (vec![5, 6], vec![9, 5, 6]));
        // cap 0: one draft, steered to the close id
        let (mut c, mut b) = fresh();
        assert!(df2_think_cap_steer(&mut c, &mut b, 0, 42));
        assert_eq!((c, b), (vec![42], vec![9, 42]));
        // empty chosen: no change
        let (mut c, mut b) = (Vec::new(), vec![9u32]);
        assert!(!df2_think_cap_steer(&mut c, &mut b, 0, 42));
        assert_eq!((c, b), (Vec::new(), vec![9]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_accept_hist_line() {
        let cases: [(&[usize], &str); 3] = [
            (&[], "DF2-ACCEPT-HIST n_rounds=0 accept_len_mean=1.000 per_pos=0.000,0.000,0.000,0.000,0.000,0.000,0.000"),
            (&[1, 1], "DF2-ACCEPT-HIST n_rounds=2 accept_len_mean=1.000 per_pos=0.000,0.000,0.000,0.000,0.000,0.000,0.000"),
            (&[8, 3, 1], "DF2-ACCEPT-HIST n_rounds=3 accept_len_mean=4.000 per_pos=0.667,0.667,0.333,0.333,0.333,0.333,0.333"),
        ];
        for (lens, want) in cases {
            let got = super::df2_accept_hist_line(lens);
            assert_eq!(got, want);
            let per_pos = got.rsplit("per_pos=").next().unwrap();
            assert_eq!(per_pos.split(',').count(), 7);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capped_max_length_cases() {
        assert_eq!(dflash2_capped_max_length(100, 8), 100);
        assert_eq!(dflash2_capped_max_length(FA_DECODE_MAX_ATTEND_LEN - 8, 8), FA_DECODE_MAX_ATTEND_LEN - 8);
        assert_eq!(dflash2_capped_max_length(FA_DECODE_MAX_ATTEND_LEN, 8), FA_DECODE_MAX_ATTEND_LEN - 8);
        assert_eq!(dflash2_capped_max_length(usize::MAX, 1), FA_DECODE_MAX_ATTEND_LEN - 1);
        assert_eq!(dflash2_capped_max_length(10, FA_DECODE_MAX_ATTEND_LEN + 5), 0, "width past ceiling saturates");
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_topk_orders() {
        let logits = [0.1f32, 0.9, 0.5, 0.9, 3.0, 1.0, 2.0, 0.0];
        let (unary, cands) = host_topk(&logits, 2, 4, 2);
        assert_eq!(cands, vec![1, 3, 0, 2], "descending, ties by lower id");
        assert_eq!(unary, vec![0.9, 0.9, 3.0, 2.0]);
        let (u, c) = host_topk(&logits, 2, 4, 4);
        assert_eq!(c[..4], [1, 3, 2, 0]);
        assert_eq!(u[3], 0.1);
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn candidate_selector_select_cases() {
        let (rank, top_k) = (2usize, 2usize);
        let pred_cb = [1.0f32, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let succ_cb = [0.0f32, 0.0, 1.0, 0.0, 0.0, 3.0, 2.0, 0.0];
        let hp = [1.0f32, 1.0, 1.0, 1.0];
        // step 0: pred_vec=[1,1]; cand 2 scores 3 beats cand 1 (1).
        // step 1: predecessor 2 -> pred_vec=[1,0]; cand 3 scores 2.5 beats cand 1 (1).
        let path = candidate_selector_select(&hp, &[0.0, 0.0, 0.5, 0.0], &[1, 2, 3, 1], 0, &pred_cb, &succ_cb, rank, top_k, 2);
        assert_eq!(path, vec![2, 3]);
        // all scores equal: strict `>` keeps the first candidate.
        let zero_succ = [0.0f32; 8];
        let path = candidate_selector_select(&hp, &[0.0; 4], &[3, 1, 2, 0], 0, &pred_cb, &zero_succ, rank, top_k, 2);
        assert_eq!(path, vec![3, 2]);
        // t = 0 yields an empty path.
        assert!(candidate_selector_select(&hp, &[], &[], 0, &pred_cb, &succ_cb, rank, top_k, 0).is_empty());
    }

}

#[cfg(test)]
mod cov_tests_w2 {
    // The only test here is sycl-gated; without sycl the glob is unused.
    #[cfg(feature = "sycl")]
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[cfg(feature = "sycl")]
    fn wp22d1_fnv1a_known_vectors() {
        // FNV-1a 64-bit reference vectors fixed by the algorithm.
        assert_eq!(fnv1a::<u8>(&[]), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
        // hashes raw bytes: one u32 == its four LE bytes.
        assert_eq!(fnv1a(&[0x0000_0061u32]), fnv1a(&[b'a', 0, 0, 0]));
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Counts WARN events emitted while it is the thread-local default subscriber.
    struct WarnCounter(Arc<AtomicUsize>);

    impl tracing::Subscriber for WarnCounter {
        fn enabled(&self, _m: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _a: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _s: &tracing::span::Id, _v: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _s: &tracing::span::Id, _f: &tracing::span::Id) {}
        fn event(&self, e: &tracing::Event<'_>) {
            if *e.metadata().level() == tracing::Level::WARN {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn enter(&self, _s: &tracing::span::Id) {}
        fn exit(&self, _s: &tracing::span::Id) {}
    }

    /// The cap branch of `dflash2_capped_max_length` logs one WARN event, the uncapped branch none.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28i1_capped_max_length_warns_only_when_capped() {
        let hits = Arc::new(AtomicUsize::new(0));
        let sub = WarnCounter(hits.clone());
        let (capped, uncapped) = tracing::subscriber::with_default(sub, || {
            let capped = dflash2_capped_max_length(FA_DECODE_MAX_ATTEND_LEN + 100, 8);
            let after_capped = hits.load(Ordering::SeqCst);
            let uncapped = dflash2_capped_max_length(100, 8);
            (capped, (uncapped, hits.load(Ordering::SeqCst) - after_capped, after_capped))
        });
        assert_eq!(capped, FA_DECODE_MAX_ATTEND_LEN - 8);
        assert_eq!(uncapped, (100, 0, 1), "uncapped call adds no WARN, capped call adds one");
    }

    /// An unsupported token_embd dtype bails before any pointer is read.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28i1_gather_embed_row_unsupported_dtype_errors() {
        let err = gather_embed_row(
            99, std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 32,
        )
        .expect_err("dtype 99 has no gather kernel");
        let msg = format!("{err}");
        assert!(msg.contains("not implemented for token_embd dtype 99"), "{msg}");
    }
}

/// q4m_dec G (`LAIATH_G_ANCHOR_ASYNC=1`, default off): the draft step's anchor id goes up through a pinned host word
/// and an in-queue copy instead of the blocking `copy_from_host` (which waits for the whole queue: in the fixed route
/// the previous round's rollback, so the GPU idles while the host returns and issues the first draft kernel). Reuse:
/// the word is rewritten one round later, after that round's blocking stage readback, so the earlier copy is done.
/// Returns false (caller does the blocking copy) when off or the pinned alloc failed.
#[cfg(feature = "sycl")]
fn g_anchor_async(dst: &laiath_kernels::gpu::DeviceBuffer<i32>, id: i32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("LAIATH_G_ANCHOR_ASYNC").is_ok_and(|v| v == "1")) {
        return false;
    }
    thread_local! {
        static PIN: std::cell::RefCell<Option<laiath_kernels::gpu::HostBuffer>> = const { std::cell::RefCell::new(None) };
    }
    PIN.with(|p| {
        let mut p = p.borrow_mut();
        if p.is_none() {
            match laiath_kernels::gpu::HostBuffer::new(64) {
                Ok(b) => *p = Some(b),
                Err(_) => return false,
            }
        }
        let b = p.as_ref().unwrap();
        // SAFETY: 4 bytes into a 64-byte pinned buffer; see the reuse rule above.
        unsafe { b.write(0, &id.to_ne_bytes()) };
        b.async_copy_to_device(dst.as_mut_ptr() as *mut u8, 0, 4).is_ok()
    })
}

/// q4m_dec G: `LAIATH_G_ADAPT_NOSYNC=1` drops the adaptive route's post-verify `gpu.sync()` (see the round loop).
fn g_adapt_nosync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G_ADAPT_NOSYNC").is_ok_and(|v| v == "1"))
}

/// q4m_dec G host-phase profiler (`LAIATH_G_HOSTPROF=1`, diagnostic only; extends the C2 `c2_mark`): `g_mark(i)` stamps
/// phase i (1..=G_N) of one DF2 round's host path: 1 draft launches done (before the readback), 2 draft readback done,
/// 3 draft step end, 4 verify step start, 5 pre-verify done, 6 kv desc, 7 ple_history_sync, 8 scratch ready, 9 PLE ids,
/// 10 PLE prefetch issued, 11 embedding issued, 12 first verify layer, 13 verify argmax read back, 14 round end.
/// Phase "0->1" is the previous round end to this round's last draft launch (the draft's host launch time). Per-phase means (us) are printed every 200 complete rounds.
/// q4m_dec G3 segment timestamps (`LAIATH_G_TS=1`, diagnostic only): `g_ts(id)` enqueues an in-order device
/// profiling tag (device time when the queue reaches it). Every `g_mark(i)` also tags id `i`; the verify layer loop
/// tags `100 + layer` on a few layers; the drafter tags 20 (after ingest) and 21 (after the 5 layers). At round end
/// (`g_mark(14)`) the tags are collected and per-transition device-time medians over 200 rounds are printed
/// (`[g_ts]` line, us). A tag on an idle queue reads the submission time, so a transition = device busy + idle.
pub fn g_ts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G_TS").is_ok_and(|v| v == "1"))
}
#[cfg(feature = "sycl")]
thread_local! {
    // (ids of the current round in stamp order, per-round id lists of the window, host Instant at mark 14 per round)
    static G_TS: std::cell::RefCell<(Vec<i32>, Vec<Vec<i32>>, Vec<std::time::Instant>)> =
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()));
}
#[cfg(feature = "sycl")]
const G_TS_PER_ROUND: usize = 64;
#[cfg(feature = "sycl")]
const G_TS_WINDOW: usize = 200;
#[cfg(feature = "sycl")]
pub fn g_ts(id: i32) {
    if !g_ts_on() { return; }
    G_TS.with(|t| {
        let mut t = t.borrow_mut();
        let r = t.1.len();
        let k = t.0.len();
        if k < G_TS_PER_ROUND && r < G_TS_WINDOW {
            unsafe { laiath_kernels::gpu::laiath_g_ts_tag((r * G_TS_PER_ROUND + k) as i32) };
            t.0.push(id);
        }
    });
}
#[cfg(not(feature = "sycl"))]
pub fn g_ts(_id: i32) {}
static G_TS_M: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn g_ts_set_m(m: usize) { G_TS_M.store(m, std::sync::atomic::Ordering::Relaxed); }
#[cfg(feature = "sycl")]
fn g_ts_round_end() {
    // Called right after the round's stamp 14 (enqueued after the round-end sync, so it runs at once).
    let done = G_TS.with(|t| {
        let mut t = t.borrow_mut();
        let mut ids = std::mem::take(&mut t.0);
        ids.push(-(G_TS_M.load(std::sync::atomic::Ordering::Relaxed) as i32) - 1000); // width marker (no stamp)
        t.1.push(ids);
        t.2.push(std::time::Instant::now());
        t.1.len() == G_TS_WINDOW
    });
    if !done { return; }
    let mut ring = vec![0u64; G_TS_WINDOW * G_TS_PER_ROUND];
    let n = unsafe { laiath_kernels::gpu::laiath_g_ts_collect(ring.as_mut_ptr(), ring.len() as i32) };
    G_TS.with(|t| {
        let mut t = t.borrow_mut();
        let rounds = std::mem::take(&mut t.1);
        let hosts = std::mem::take(&mut t.2);
        if n <= 0 { eprintln!("[g_ts] collect failed {n}"); return; }
        // stamp of id 14 per round (last stamp before the width marker)
        let st = |r: usize, id: i32| -> Option<u64> {
            rounds[r].iter().position(|&x| x == id).map(|k| ring[r * G_TS_PER_ROUND + k])
        };
        // calibration: ticks per us from (stamp 14, host instant 14) over the window
        let (mut dt, mut dh) = (0f64, 0f64);
        for r in 1..rounds.len() {
            if let (Some(a), Some(b)) = (st(r - 1, 14), st(r, 14)) {
                if b > a { dt += (b - a) as f64; dh += hosts[r].duration_since(hosts[r - 1]).as_secs_f64() * 1e6; }
            }
        }
        let tpu = if dh > 0.0 { dt / dh } else { f64::NAN };
        let mut agg: std::collections::BTreeMap<String, Vec<f64>> = std::collections::BTreeMap::new();
        for r in 1..rounds.len() {
            let ids = &rounds[r];
            let m = ids.last().map(|&x| -(x + 1000)).unwrap_or(0);
            let ns = ids.len() - 1;
            let p14 = st(r - 1, 14);
            let mut prev: Option<(i32, u64)> = p14.map(|v| (14, v));
            for k in 0..ns {
                let v = ring[r * G_TS_PER_ROUND + k];
                if let Some((pid, pv)) = prev {
                    if v >= pv { agg.entry(format!("{pid}->{}", ids[k])).or_default().push((v - pv) as f64 / tpu); }
                }
                prev = Some((ids[k], v));
            }
            if let (Some(a), Some(b)) = (p14, st(r, 14)) { if b > a { agg.entry(format!("ROUND_m{m}")).or_default().push((b - a) as f64 / tpu); } }
            if let (Some(a), Some(b)) = (st(r, 12), st(r, 15)) { if b > a { agg.entry(format!("V12-15_m{m}")).or_default().push((b - a) as f64 / tpu); } }
            if let (Some(a), Some(b)) = (p14, st(r, 1)) { if b > a { agg.entry(format!("D14-1_m{m}")).or_default().push((b - a) as f64 / tpu); } }
        }
        let mut parts = Vec::new();
        for (k, v) in agg.iter_mut() {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            parts.push(format!("{k}={:.1}/{:.1}(n{})", v[v.len() / 2], mean, v.len()));
        }
        eprintln!("[g_ts] {} rounds, ticks/us {tpu:.1}, us median/mean: {}", rounds.len(), parts.join(" "));
    });
}
#[cfg(not(feature = "sycl"))]
fn g_ts_round_end() {}

pub fn g_mark(i: usize) {
    if g_ts_on() && matches!(i, 1 | 2 | 12 | 13 | 14 | 15) {
        g_ts(i as i32);
        if i == 14 { g_ts_round_end(); }
    }
    const G_N: usize = 14;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G_HOSTPROF").is_ok_and(|v| v == "1")) {
        return;
    }
    thread_local! {
        // (stamps of this round, per-phase samples of the current window)
        static ST: std::cell::RefCell<(Vec<Option<std::time::Instant>>, Vec<Vec<f64>>)> =
            std::cell::RefCell::new((vec![None; G_N + 2], vec![Vec::new(); G_N + 3]));
    }
    ST.with(|st| {
        let mut st = st.borrow_mut();
        let now = std::time::Instant::now();
        if i == 1 {
            let prev_end = st.0[G_N];
            for t in st.0.iter_mut() { *t = None; }
            st.0[0] = prev_end;
        }
        st.0[i] = Some(now);
        if i == G_N {
            if st.0.iter().take(G_N + 1).skip(1).all(|t| t.is_some()) {
                // aux stamp 15 = last verify launch issued (before the argmax readback): 12->15 verify host launch
                // time, 15->13 host wait for the GPU.
                if let (Some(a), Some(l), Some(b)) = (st.0[12], st.0[G_N + 1], st.0[13]) {
                    let x = l.duration_since(a).as_secs_f64() * 1e6;
                    let y = b.duration_since(l).as_secs_f64() * 1e6;
                    st.1[G_N + 1].push(x);
                    st.1[G_N + 2].push(y);
                }
                for k in 1..=G_N {
                    let d = match (st.0[k - 1], st.0[k]) {
                        (Some(a), Some(b)) => b.duration_since(a).as_secs_f64() * 1e6,
                        _ => f64::NAN,
                    };
                    st.1[k].push(d);
                }
                if st.1[G_N].len() == 200 {
                    // Median and mean of each phase over the last 200 complete rounds (median: robust to the first
                    // verify's allocations and to request boundaries in phase 0->1).
                    let mut parts = Vec::new();
                    let (mut med_sum, mut mean_sum) = (0.0, 0.0);
                    for k in 1..=G_N {
                        let mut v: Vec<f64> = st.1[k].iter().copied().filter(|x| x.is_finite()).collect();
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let med = if v.is_empty() { f64::NAN } else { v[v.len() / 2] };
                        let mean = if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
                        if k > 1 { med_sum += med; mean_sum += mean; }
                        parts.push(format!("{}->{}={:.1}/{:.1}", k - 1, k, med, mean));
                        st.1[k].clear();
                    }
                    for (k, nm) in [(G_N + 1, "12->L"), (G_N + 2, "L->13")] {
                        let mut v: Vec<f64> = std::mem::take(&mut st.1[k]);
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        if !v.is_empty() {
                            parts.push(format!("{nm}={:.1}/{:.1}", v[v.len() / 2], v.iter().sum::<f64>() / v.len() as f64));
                        }
                    }
                    eprintln!("[g_hostprof] 200 rounds, us median/mean: {} | sum(1..14) med={:.1} mean={:.1}",
                              parts.join(" "), med_sum, mean_sum);
                }
            }
        }
    });
}

/// S2 batched-decode tests (WP-S2q6, plan 9.4).
#[cfg(test)]
mod df2b_tests {
    #[cfg(feature = "sycl")]
    use super::*;

    /// Per-round emission (`round_emit_range`) gives the ids of the final result, which `finalize` cuts with
    /// `dflash2_kept_len`. Each row drives the round loop's bookkeeping over a fixed commit sequence: prompt of 2 ids,
    /// `first` then the rounds' ids, loop end at `max_length`, the stop scan, an optional cancel after round `cancel`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_round_emit_equals_finalize() {
        use super::{dflash2_kept_len, round_emit_range};
        const STOP: u32 = 99;
        const PROMPT: usize = 2;
        type Row = (u32, &'static [&'static [u32]], usize, usize, Option<usize>, &'static [u32]);
        // (first token, ids each round commits, max_new_tokens, max_length, cancel round, emitted by the rounds)
        let table: [Row; 7] = [
            (10, &[&[11, 12, 13], &[14]], 16, 18, None, &[11, 12, 13, 14]),
            // The last round commits past `max_length`: the loop ends, the cut keeps the ids.
            (10, &[&[11, 12], &[13, 14, 15], &[16]], 16, 5, None, &[11, 12, 13, 14, 15]),
            // The last round commits past `max_new_tokens`.
            (10, &[&[11, 12], &[13, 14, 15]], 4, 6, None, &[11, 12, 13]),
            // Stop id in the middle of a round.
            (10, &[&[11], &[12, STOP, 13], &[14]], 16, 18, None, &[11, 12, STOP]),
            // Stop first token: found after the first round, which then emits nothing.
            (STOP, &[&[11, 12], &[13]], 16, 18, None, &[]),
            // Cancelled after the second round.
            (10, &[&[11], &[12, 13], &[14]], 16, 18, Some(1), &[11, 12, 13]),
            (10, &[&[11, 12]], 1, 3, None, &[]),
        ];
        for (row, (first, rounds, max_new, max_length, cancel, want)) in table.into_iter().enumerate() {
            let mut output = vec![1u32, 2, first];
            let mut start = PROMPT;
            let mut stop_hit = None;
            let mut emitted: Vec<u32> = Vec::new();
            for (r, ids) in rounds.iter().enumerate() {
                if stop_hit.is_some() || start >= max_length {
                    break;
                }
                let round_start = start;
                output.extend_from_slice(ids);
                start += ids.len();
                stop_hit = output[PROMPT..=start].iter().position(|&t| t == STOP).map(|i| PROMPT + i);
                let kept = dflash2_kept_len(output.len(), PROMPT, max_new, stop_hit);
                emitted.extend_from_slice(&output[round_emit_range(round_start, start, kept)]);
                if cancel == Some(r) {
                    break;
                }
            }
            output.truncate(dflash2_kept_len(output.len(), PROMPT, max_new, stop_hit));
            // Token 0 is emitted by the caller before the loop.
            let after_first = output.get(PROMPT + 1..).unwrap_or_default();
            assert_eq!(emitted, after_first, "row {row}: rounds vs final ids");
            assert_eq!(emitted, want, "row {row}");
        }
    }

    /// Sampled accept over the verify width the think-cap steer leaves: cap 0 keeps the draft `</think>`, so a draw of
    /// the close id is accepted and row 1 is drawn, any other draw is the bonus.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_round_emit_think_cap_sampled() {
        use super::df2_think_cap_steer;
        const VOCAB: usize = 64;
        const CLOSE: u32 = 42;
        let params = laiath_sampling::SamplingParams {
            temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, frequency_penalty: 0.0,
        };
        // (cap, the token each row puts its mass on, accepted, bonus)
        let table: [(usize, [u32; 2], usize, u32); 4] = [
            (0, [CLOSE, 7], 1, 7),
            (0, [8, 7], 0, 8),
            (1, [20, 7], 1, 7),
            (1, [9, 7], 0, 9),
        ];
        for (cap, mass, accepted, bonus) in table {
            let mut chosen: Vec<u32> = (20..27).collect();
            let mut block: Vec<u32> = std::iter::once(5).chain(chosen.iter().copied()).collect();
            assert!(df2_think_cap_steer(&mut chosen, &mut block, cap, CLOSE));
            let mut rows = vec![0.0f32; (chosen.len() + 1) * VOCAB];
            for (row, &tok) in rows.chunks_exact_mut(VOCAB).zip(&mass) {
                row[tok as usize] = 100.0;
            }
            let mut rng = 0x9E37_79B9_7F4A_7C15u64;
            let run = laiath_sampling::sampled_accept(
                &mut rows, VOCAB, &chosen, &params, &[], &mut rng, None, &mut |_, _| {},
            );
            assert_eq!(run.accepted_bonus(), Some((accepted, bonus)), "cap={cap} mass={mass:?}");
            assert!(run.accepted <= cap.max(1), "cap={cap} mass={mass:?}");
        }
    }

    /// FIX5: `q4m_verify_width` rows (mirror of the batched `q4m_df2_width` rows plus zero-room and equal rows).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_verify_width_rows() {
        use super::q4m_verify_width;
        for (pick, remaining, room, want) in [
            (8, 3, 100, 3),
            (5, 40, 100, 5),
            (8, 0, 100, 1),
            (8, 40, 2, 2),
            (8, 0, 0, 1),
            (3, 3, 3, 3),
        ] {
            assert_eq!(q4m_verify_width(pick, remaining, room), want, "({pick},{remaining},{room})");
        }
    }

    /// R11: `dflash2_q4m_accept` table: (full accept, reject at 0, reject mid, stop id inside the accepted run,
    /// max_length inside it) give the accept_len, keep, output_ids, stop_hit and phase of the pre-lift code
    /// (`reference` below is the code of dflash2.rs:1622-1663 before the lift, over plain vectors). Positive control:
    /// the stop-id case with the stop id removed from the slot has `stop_hit == None`, so the stop columns are live.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_q4m_accept() {
        const VW: usize = 4;
        let (a, d1, d2, d3, bonus, x, y) = (10u32, 11u32, 12u32, 13u32, 14u32, 91u32, 92u32);
        let mk = |stops: Vec<u32>, max_length: usize| DFlash2SlotState {
            scratch_index: 0,
            phase: DFlash2Phase::ReadyToVerify,
            chosen: vec![d1, d2, d3],
            block_ids_final: vec![a, d1, d2, d3],
            pos_start: 0,
            ctx_len: 0,
            output_ids: vec![1, 2, a],
            start: 2,
            rounds: 0,
            acceptance_lengths: Vec::new(),
            stop_hit: None,
            max_new_tokens: 64,
            max_length,
            prompt_len: 2,
            stop_token_ids: stops,
            windowed_thc: false,
            snap_host_chain: Vec::new(),
            snap_host_chain_pending: None,
        };
        // Pre-lift code over plain values: (accept_len, output_ids, start, stop_hit, done).
        let reference = |stops: &[u32], max_length: usize, posterior: &[u32]| {
            let chosen = [d1, d2, d3];
            let block = [a, d1, d2, d3];
            let mut out: Vec<u32> = vec![1, 2, a];
            let (mut start, prompt_len) = (2usize, 2usize);
            let (accept_len, _) = accept_plan(&chosen, posterior, VW);
            if start + accept_len + 2 > out.len() {
                out.resize(start + accept_len + 2, 0);
            }
            for i in 0..accept_len {
                out[start + 1 + i] = block[1 + i];
            }
            out[start + accept_len + 1] = posterior[accept_len];
            start += accept_len + 1;
            let mut stop_hit = None;
            if !stops.is_empty() {
                for (i, &tok) in out[prompt_len..start + 1].iter().enumerate() {
                    if stops.contains(&tok) {
                        stop_hit = Some(prompt_len + i);
                        break;
                    }
                }
            }
            (accept_len, out, start, stop_hit, stop_hit.is_some() || start >= max_length)
        };
        // (stops, max_length, posterior, want accept_len, want stop_hit, want done)
        let table: [(Vec<u32>, usize, [u32; VW], usize, Option<usize>, bool); 5] = [
            (vec![], 100, [d1, d2, d3, bonus], 3, None, false),
            (vec![], 100, [x, y, y, y], 0, None, false),
            (vec![], 100, [d1, y, y, y], 1, None, false),
            (vec![d2], 100, [d1, d2, d3, bonus], 3, Some(4), true),
            (vec![], 5, [d1, d2, d3, bonus], 3, None, true),
        ];
        for (n, (stops, max_length, posterior, want_acc, want_stop, want_done)) in table.into_iter().enumerate() {
            let mut slot = mk(stops.clone(), max_length);
            let got = dflash2_q4m_accept(&mut slot, &posterior, VW);
            let (r_acc, r_out, r_start, r_stop, r_done) = reference(&stops, max_length, &posterior);
            assert_eq!(got, Q4mAccept { accept_len: want_acc, keep: want_acc + 1 }, "case {n}");
            assert_eq!(got.accept_len, r_acc, "case {n} accept_len vs pre-lift");
            assert_eq!(slot.output_ids, r_out, "case {n} output_ids vs pre-lift");
            assert_eq!(slot.start, r_start, "case {n} start vs pre-lift");
            assert_eq!(slot.acceptance_lengths, vec![want_acc + 1], "case {n}");
            assert_eq!(slot.stop_hit, want_stop, "case {n} stop_hit");
            assert_eq!(slot.stop_hit, r_stop, "case {n} stop_hit vs pre-lift");
            let want_phase = if want_done { DFlash2Phase::Done } else { DFlash2Phase::ReadyToDraft };
            assert_eq!(slot.phase, want_phase, "case {n} phase");
            assert_eq!(slot.phase == DFlash2Phase::Done, r_done, "case {n} phase vs pre-lift");
        }
        // Control: no stop id in the slot -> the stop-case run has no stop_hit.
        let mut slot = mk(vec![], 100);
        dflash2_q4m_accept(&mut slot, &[d1, d2, d3, bonus], VW);
        assert_eq!(slot.stop_hit, None, "control: stop_hit must follow stop_token_ids");
    }

    /// WP-S2q5 U2 (RT-S2D-5): the batched draft's noise preparation allocates no device buffer per call.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn df2_batched_noise_alloc_once() {
        const HIDDEN: usize = 64; // 2 Q8_0 blocks per row
        const WIDTH: usize = 8;
        const N: usize = 4;
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("df2_batched_noise_alloc_once: GPU init failed: {e:?}"));
        eprintln!("GPU_RAN=df2_batched_noise_alloc_once");
        // Q8_0 embedding table, 4 token rows: per 32-weight block 2 bytes f16 scale (1.0 = 0x3C00) + 32 i8.
        let mut table: Vec<u8> = Vec::new();
        for tok in 0..4i32 {
            for blk in 0..(HIDDEN / 32) as i32 {
                table.extend_from_slice(&0x3C00u16.to_le_bytes());
                for j in 0..32i32 { table.push(((tok * 7 + blk * 3 + j) % 50 - 20) as i8 as u8); }
            }
        }
        let embd = gpu.alloc::<u8>(table.len()).expect("alloc embd");
        embd.copy_from_host(&table).expect("h2d embd");
        let scratch = DFlash2SharedScratch::alloc(
            WIDTH, WIDTH - 1, N, HIDDEN, 4, 16, 16, 8, embd.as_ptr(), 3, &gpu,
        ).expect("scratch alloc");
        assert_eq!(scratch.slot_noise.len(), N, "one noise buffer per slot");

        // One warm-up call, then every further call must leave the allocation counter unchanged.
        for i in 0..N {
            df2b_fill_noise(&scratch, i, (i % 4) as u32, 8, embd.as_ptr(), HIDDEN).expect("warm-up fill");
        }
        gpu.sync();
        let (a0, _) = laiath_kernels::vram_tracker::event_counts();
        for round in 0..3u32 {
            for i in 0..N {
                df2b_fill_noise(&scratch, i, (round + i as u32) % 4, 8, embd.as_ptr(), HIDDEN).expect("fill");
            }
        }
        gpu.sync();
        let (a1, _) = laiath_kernels::vram_tracker::event_counts();
        assert_eq!(a1, a0, "df2b_fill_noise allocated a device buffer per call");

        // Positive control: an allocating call moves the counter (the check above is not vacuous).
        let _probe = gpu.alloc::<f32>(WIDTH * HIDDEN).expect("control alloc");
        let (a2, _) = laiath_kernels::vram_tracker::event_counts();
        assert!(a2 > a1, "control: a device allocation must move the counter ({a1} -> {a2})");

        // The filled block keeps the MASK rows and carries the anchor embedding in row 0 (anchor token 2 = last fill, slot 3).
        let mut got = vec![0f32; WIDTH * HIDDEN];
        scratch.slot_noise[3].copy_to_host(&mut got).expect("d2h noise");
        let mut mask = vec![0f32; WIDTH * HIDDEN];
        scratch.noise_f32.copy_to_host(&mut mask).expect("d2h mask");
        assert_eq!(&got[HIDDEN..], &mask[HIDDEN..], "rows 1.. must carry the MASK fan-out");
        let anchor = (2 + 3) % 4; // round 2, slot 3
        let want: Vec<f32> = (0..HIDDEN).map(|c| {
            let (blk, j) = ((c / 32) as i32, (c % 32) as i32);
            (((anchor * 7 + blk * 3 + j) % 50 - 20) as i8) as f32
        }).collect();
        assert_eq!(&got[..HIDDEN], &want[..], "row 0 must be the anchor token's dequantised embedding");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod mg_tests {
    use super::*;
    use crate::model::config::ModelArch;

    /// The adaptive stats line takes its prefix as a parameter: the muse arm prints `MG-SPEC-ADAPT`, the qwen route
    /// keeps the `DF2-ADAPT` text.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_adapt_line_prefix() {
        use crate::spec_decode::dflash2_adapt::{Tune, WidthCtl};
        let ctl = WidthCtl::new(3, Tune::muse_glimmer());
        let mut h = [0u32; 9];
        h[2] = 4;
        h[3] = 7;
        h[5] = 2;
        let mg = df2_adapt_line("MG-SPEC-ADAPT", &h, 1, &ctl);
        assert!(mg.starts_with("MG-SPEC-ADAPT m_hist=4,7,0,2,0,0,0 explore=1 cur="), "{mg}");
        let df = df2_adapt_line("DF2-ADAPT", &h, 1, &ctl);
        assert_eq!(df, mg.replacen("MG-SPEC-ADAPT", "DF2-ADAPT", 1));
        assert!(df.starts_with("DF2-ADAPT m_hist=4,7,0,2,0,0,0 explore=1 cur="), "{df}");
    }

    /// A muse-glimmer target admits block_size 2..=16; every other arch keeps [2, 8].
    /// Positive control: 17 is refused for muse and 9 is refused for the Qwen arms.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_width_admission_by_arch() {
        for w in 2..=16 {
            assert!(dflash2_width_admitted(ModelArch::MuseGlimmer, w), "muse w={w}");
        }
        assert!(!dflash2_width_admitted(ModelArch::MuseGlimmer, 1));
        assert!(!dflash2_width_admitted(ModelArch::MuseGlimmer, 17));
        for arch in [ModelArch::Qwen35Dense, ModelArch::Qwen4Moe] {
            for w in 2..=8 {
                assert!(dflash2_width_admitted(arch, w), "{arch:?} w={w}");
            }
            assert!(!dflash2_width_admitted(arch, 1));
            assert!(!dflash2_width_admitted(arch, 9));
        }
    }

    /// `parse_verify_width` over a muse block of 16: unset -> 3, 2 and 16 accepted, 1 / 17 / text refused.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_verify_width_muse_range() {
        assert_eq!(parse_verify_width(None, 16).unwrap(), DF2_VERIFY_WIDTH_DEFAULT);
        assert_eq!(parse_verify_width(Some("2"), 16).unwrap(), 2);
        assert_eq!(parse_verify_width(Some("16"), 16).unwrap(), 16);
        assert!(parse_verify_width(Some("1"), 16).is_err());
        assert!(parse_verify_width(Some("17"), 16).is_err());
        assert!(parse_verify_width(Some("x"), 16).is_err());
    }

    /// Solo muse reads the knob (default 3); batched muse and a Qwen35 target return `block_size`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn effective_verify_width_muse_solo() {
        let m = ModelArch::MuseGlimmer;
        assert_eq!(effective_verify_width(m, false, 16, None, None).unwrap(), 3);
        assert_eq!(effective_verify_width(m, false, 16, Some("9"), None).unwrap(), 9);
        assert!(effective_verify_width(m, false, 16, Some("17"), None).is_err());
        assert_eq!(effective_verify_width(m, true, 16, Some("9"), None).unwrap(), 16);
        assert_eq!(effective_verify_width(ModelArch::Qwen35Dense, false, 8, Some("5"), None).unwrap(), 8);
    }

    const MG_ENV: &str = "LAIATH_EOS_MASK_MIN_TOKENS";
    static MG_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Runs `f` with `LAIATH_EOS_MASK_MIN_TOKENS` set (or removed) under a module lock, restoring the old value.
    fn with_mask_min<T>(val: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _g = MG_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var(MG_ENV).ok();
        match val {
            Some(v) => unsafe { std::env::set_var(MG_ENV, v) },
            None => unsafe { std::env::remove_var(MG_ENV) },
        }
        let out = f();
        match prev {
            Some(v) => unsafe { std::env::set_var(MG_ENV, v) },
            None => unsafe { std::env::remove_var(MG_ENV) },
        }
        out
    }

    /// Stop ids of the muse target: the primary eos plus two eos-like ids (the real set is
    /// `tokenizer.eos_like_ids()`; a tokenizer needs a loaded vocabulary, so the ids are synthetic here).
    const MG_STOPS: [u32; 3] = [201, 202, 203];
    const MG_PROMPT: usize = 4;

    fn mg_slot(stops: Vec<u32>, chosen: Vec<u32>) -> DFlash2SlotState {
        let mut block = vec![10u32];
        block.extend_from_slice(&chosen);
        DFlash2SlotState {
            scratch_index: 0,
            phase: DFlash2Phase::ReadyToVerify,
            chosen,
            block_ids_final: block,
            pos_start: 0,
            ctx_len: 0,
            output_ids: vec![1, 2, 3, 4, 10],
            start: MG_PROMPT,
            rounds: 0,
            acceptance_lengths: Vec::new(),
            stop_hit: None,
            max_new_tokens: 64,
            max_length: 1000,
            prompt_len: MG_PROMPT,
            stop_token_ids: stops,
            windowed_thc: false,
            snap_host_chain: Vec::new(),
            snap_host_chain_pending: None,
        }
    }

    /// For vw 2..=16 and every stop id: a stop id at every accepted draft position, and as the bonus after every
    /// accept length, makes `stop_hit` that position (phase Done, the run ends there after `finalize`). Positive
    /// control: the same round with the id removed from the slot's stop set has no stop_hit.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_accept_stop_every_position() {
        for vw in 2..=16usize {
            for &stop in &MG_STOPS {
                let plain: Vec<u32> = (0..vw - 1).map(|i| 1000 + i as u32).collect();
                // (a) the stop id is accepted draft `j`.
                for j in 0..vw - 1 {
                    let mut chosen = plain.clone();
                    chosen[j] = stop;
                    let mut posterior = chosen.clone();
                    posterior.push(999); // bonus, not a stop id
                    let mut slot = mg_slot(MG_STOPS.to_vec(), chosen.clone());
                    let acc = dflash2_q4m_accept(&mut slot, &posterior, vw);
                    assert_eq!(acc.accept_len, vw - 1, "vw={vw} stop={stop} j={j}");
                    assert_eq!(slot.stop_hit, Some(MG_PROMPT + 1 + j), "vw={vw} stop={stop} draft j={j}");
                    assert_eq!(slot.phase, DFlash2Phase::Done, "vw={vw} stop={stop} j={j}");
                    let res = slot.finalize();
                    assert_eq!(res.output_ids.len(), MG_PROMPT + 2 + j, "nothing after the stop: vw={vw} j={j}");
                    assert_eq!(*res.output_ids.last().unwrap(), stop);
                    // Control: no stop ids in the slot, the same round does not stop.
                    let mut ctl = mg_slot(Vec::new(), chosen);
                    dflash2_q4m_accept(&mut ctl, &posterior, vw);
                    assert_eq!(ctl.stop_hit, None, "control vw={vw} stop={stop} j={j}");
                }
                // (b) the stop id is the bonus after accepting `a` drafts (a == vw - 1 is the full-accept bonus).
                for a in 0..vw {
                    let mut posterior: Vec<u32> = plain.iter().copied().take(a).collect();
                    posterior.resize(vw, 998);
                    posterior[a] = stop;
                    let mut slot = mg_slot(MG_STOPS.to_vec(), plain.clone());
                    let acc = dflash2_q4m_accept(&mut slot, &posterior, vw);
                    assert_eq!(acc.accept_len, a, "vw={vw} stop={stop} a={a}");
                    assert_eq!(slot.stop_hit, Some(MG_PROMPT + 1 + a), "vw={vw} stop={stop} bonus a={a}");
                    assert_eq!(slot.phase, DFlash2Phase::Done);
                    let res = slot.finalize();
                    assert_eq!(res.output_ids.len(), MG_PROMPT + 2 + a);
                    assert_eq!(*res.output_ids.last().unwrap(), stop);
                }
            }
        }
    }

    /// `keep < vw` sets the committed length to `pos_start + keep` for every vw and accept length; a full accept
    /// keeps the verify's own advance. The committed length equals what the accept added to `slot.start`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_rollback_len() {
        for vw in 2..=16usize {
            for a in 0..vw {
                let plain: Vec<u32> = (0..vw - 1).map(|i| 1000 + i as u32).collect();
                let mut posterior: Vec<u32> = plain.iter().copied().take(a).collect();
                posterior.resize(vw, 998);
                let mut slot = mg_slot(Vec::new(), plain);
                let (pos_start, old_start) = (500usize, slot.start);
                let acc = dflash2_q4m_accept(&mut slot, &posterior, vw);
                let pos = mg_pos_after_verify(pos_start, acc.keep, vw);
                assert_eq!(pos, pos_start + acc.keep, "vw={vw} a={a}");
                assert_eq!(pos - pos_start, slot.start - old_start, "committed length follows start, vw={vw} a={a}");
                if acc.keep < vw {
                    assert!(pos < pos_start + vw, "a rollback shortens the verify's advance, vw={vw} a={a}");
                }
            }
        }
    }

    /// C-MASK: row r of a round has generated index `(start - prompt_len) + 1 + r`; round 1 row 0 has g = 1. Each
    /// row equals `masked_stop_ids` at the AR history length. With the knob at 100 the mask boundary sits at g = 100
    /// (position 99 masked, 100 not), so an off-by-one in the index shows as a differing row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_mask_rows_rule() {
        assert_eq!(mg_row_generated_index(MG_PROMPT, MG_PROMPT, 0), 1, "round 1 row 0 is the second generated token");
        let (arch, name) = (ModelArch::MuseGlimmer, "muse-glimmer");
        with_mask_min(Some("100"), || {
            for gen_before in [0usize, 1, 5, 96, 97, 98, 99, 120] {
                let start = MG_PROMPT + gen_before;
                let vw = 5;
                let rows = mg_masked_rows(&arch, name, start, MG_PROMPT, vw, 201, &MG_STOPS);
                // AR history: first token + `gen_before` more + the r rows already emitted by this round.
                for (r, row) in rows.iter().enumerate() {
                    let history: Vec<u32> = vec![0; 1 + gen_before + r];
                    let want = crate::model::eos_mask::masked_stop_ids(&arch, name, history.len(), 201, &MG_STOPS);
                    assert_eq!(row, &want, "gen_before={gen_before} row={r}");
                    assert_eq!(!row.is_empty(), history.len() < 100, "gen_before={gen_before} row={r}");
                }
            }
        });
    }

    /// An error exit of a round that took the tap guard leaves no capture target installed.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_verify_error_clears_extract() {
        clear_extract_layers();
        assert!(!extract_layers_installed());
        let round = || -> Result<()> {
            set_extract_layers_gpu_bf16(&[1, 13, 25, 37, 49], std::ptr::null_mut(), 0);
            let _taps = ExtractLayersGuard::armed();
            assert!(extract_layers_installed(), "control: installed while the guard is alive");
            bail!("verify failed")
        };
        assert!(round().is_err());
        assert!(!extract_layers_installed(), "the guard must clear the capture target on the error exit");
    }

    /// The host mask fallback (`LAIATH_EOS_MASK_MIN_TOKENS` above 64 masks the extra stop ids too) returns the
    /// second-best id where the top id is a masked extra stop id, and eos where eos is unmasked; it equals the
    /// device-rule expectation built from `masked_stop_ids`. `mg_is_verify_declined` classifies a wrapped decline.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mg_host_mask_rows_fallback() {
        const VOCAB: usize = 8;
        let (eos, extra) = (7u32, 5u32);
        #[rustfmt::skip]
        let logits: Vec<f32> = vec![
            // row 0: top = extra stop id 5, then id 2, eos lowest of the three
            0.0, 1.0, 5.0, 0.5, 0.0, 9.0, 0.0, 4.0,
            // row 1: top = 3
            0.0, 0.0, 0.0, 8.0, 0.0, 1.0, 0.0, 2.0,
            // row 2: top = eos
            0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 9.0,
        ];
        let arch = ModelArch::MuseGlimmer;
        let (masked, got) = with_mask_min(Some("80"), || {
            // start - prompt_len = 77 -> rows g = 78, 79, 80: rows 0 and 1 masked, row 2 past the mask.
            let masked = mg_masked_rows(&arch, "muse-glimmer", MG_PROMPT + 77, MG_PROMPT, 3, eos, &[eos, extra]);
            let got = mg_host_mask_rows(&logits, VOCAB, &masked);
            (masked, got)
        });
        assert_eq!(masked[0], vec![eos, extra]);
        assert_eq!(masked[1], vec![eos, extra]);
        assert!(masked[2].is_empty());
        assert!(!crate::model::eos_mask::device_mask_covers(&masked[0], eos), "the device mask cannot express row 0");
        assert_eq!(got, vec![2, 3, 7], "row 0 second-best (top is the masked extra id), row 2 eos past the mask");
        // Device-rule expectation: argmax over the row with the masked ids at -inf, from an independent scan.
        for (r, row_masked) in masked.iter().enumerate() {
            let want = (0..VOCAB as u32)
                .filter(|id| !row_masked.contains(id))
                .max_by(|&a, &b| {
                    logits[r * VOCAB + a as usize]
                        .partial_cmp(&logits[r * VOCAB + b as usize])
                        .unwrap()
                        .then(b.cmp(&a))
                })
                .unwrap();
            assert_eq!(got[r], want, "row {r}");
        }
        // Control: without the mask row 0 takes the extra stop id.
        assert_eq!(mg_host_mask_rows(&logits, VOCAB, &[vec![], vec![], vec![]])[0], extra);

        let declined = anyhow::Error::new(crate::model::forward::muse_glimmer::MgVerifyDeclined {
            op: "attn_out", m: 3, rc: -1,
        })
        .context("verify round");
        assert_eq!(mg_is_verify_declined(&declined), Some(("attn_out", 3, -1)));
        assert_eq!(mg_is_verify_declined(&anyhow::anyhow!("another error")), None);
    }
}
