// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DFlash draft model forward pass — 5-layer non-causal cross-attention.
//!
//! Contract (from `modeling_dflash.py::DFlashDraftModel.forward`):
//!
//! ```text
//!   inputs:
//!     noise_embedding    [q_len, hidden]                  F32
//!     target_hidden_cat  [ctx_len, n_extract * hidden]    F32
//!   preamble (once per call, shared by all 5 layers):
//!     t_fused = hidden_norm(fc(target_hidden_cat))        F32 [ctx_len, hidden]
//!   per layer i in 0..5:
//!     normed  = input_norm(hidden)                        F32 [q_len, hidden]
//!     q = q_proj(normed)                                  F32 [q_len, n_h*hd]
//!     k_ctx = k_proj(t_fused);  k_noise = k_proj(normed)
//!     v_ctx = v_proj(t_fused);  v_noise = v_proj(normed)
//!     k = concat([k_ctx, k_noise])                        F32 [ctx+q_len, n_kv*hd]
//!     v = concat([v_ctx, v_noise])                        F32 [ctx+q_len, n_kv*hd]
//!     q, k = q_norm(q), k_norm(k)
//!     q: rope(asym, pos_offset=ctx_len)                   (last q_len positions)
//!     k: rope(asym, pos_offset=0)                         (all ctx+q_len positions)
//!     // non-causal GQA cross-attention:
//!     attn = gqa_noncausal(q[n_h,q_len,hd], k_exp[n_h,ctx+q_len,hd], v_exp[...])
//!     hidden += o_proj(attn)
//!     hidden += mlp(post_attn_norm(hidden))  // SwiGLU
//!   return norm(hidden)                                   F32 [q_len, hidden]
//! ```
//!
//! ## Incremental context cache (perf, "#83 family" follow-up)
//!
//! `k_ctx`/`v_ctx` (the context-side K/V, derived from `target_hidden_cat`)
//! used to be fully recomputed from `target_hidden_cat` on EVERY call, even
//! though for a monotonically-growing context (DSpark's actual round loop)
//! almost all of those rows were already computed identically last round.
//! `dflash_forward` now takes an opt-in `reuse_ctx: bool` parameter: when
//! `true`, `DFlashCtxCache` (018-3b Change C'-1 split this out of the old
//! monolithic `DFlashScratch`) keeps a persistent, per-layer, head-major BF16
//! K/V cache (`k_ctx_cache`/`v_ctx_cache`, fixed head stride
//! `max_kv_len*hd`) plus a `valid_ctx_len` watermark, and each call only
//! recomputes (`k_proj`/`v_proj`/`k_norm`/RoPE/transpose) the newly
//! appended rows `[valid_ctx_len, ctx_len)` before appending them into the
//! cache at the same fixed stride. `repeat_kv` and the attention itself
//! remain O(ctx) per call (they need packed, non-strided input) — a known,
//! accepted Phase-2-deferred limitation, not addressed here.
//!
//! The watermark is invalidated (forcing a full recompute) whenever: the
//! caller passes `reuse_ctx=false` (e.g. `spec_decode/dflash.rs`'s
//! DFlash-family driver, whose per-round `ctx_len` semantics don't match
//! DSpark's append-only growth); the cached `target_hidden_cat` pointer
//! doesn't match the current call's (a different request's `thc_gpu`); or
//! `valid_ctx_len > ctx_len` (would only happen on a caller bug, since
//! `ctx_len` is supposed to be monotonically non-decreasing for a given
//! `thc_gpu`/scratch pairing).
//!
//! `DFlashCtxCache` is engine-global and reused across requests, so callers
//! that want incremental reuse MUST call `invalidate_ctx_cache()` once per
//! fresh `dspark_generate`-style call (before the round loop) to clear any
//! stale state left by a previous, unrelated request. This cache is NOT
//! safe to share across concurrently in-flight requests — running DSpark
//! with `--max-concurrent > 1` while `reuse_ctx=true` would let one
//! request's rows leak into another's watermark/cache; this precondition
//! is not currently enforced in code, only documented here.

#[cfg(feature = "sycl")]
use anyhow::{anyhow, bail, Context, Result};

#[cfg(not(feature = "sycl"))]
use anyhow::{bail, Result};

#[cfg(feature = "sycl")]
use super::super::weights_dflash::{DFlashProjWeight, DFlashWeights};

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

#[cfg(feature = "sycl")]
use super::yarn_rope::{rope_asymmetric_maybe_yarn, YarnRopeTable};

// ---------------------------------------------------------------------------
// Scratch — per-session, reused across every dflash_forward call
// ---------------------------------------------------------------------------

/// ADR-018 §7 (018-2) / 018-3b Change C'-1: the true persistent per-session
/// term split out of the old monolithic `DFlashScratch` — the incremental
/// context-K/V cache (see this module's doc comment). Will be pooled N-way
/// (one per concurrent session) in a later continuous-batching step; for now
/// this is still a single engine-global instance, exactly as the old
/// `DFlashScratch` was.
#[cfg(feature = "sycl")]
pub struct DFlashCtxCache {
    // --- Incremental context K/V cache (perf, see module doc) --------------
    // Persistent, per-layer, head-major BF16 K/V at a FIXED head stride of
    // `kv_head_stride`, so each round can append only the newly-computed
    // rows via pure pointer arithmetic — no reallocation, no stride drift.
    //
    // ADR-016 Change 4 (rebase-on-overflow): when `cfg.sliding_window =
    // Some(w)`, this cache is sized `2w + max_q_len` rows (constant, NOT
    // `max_kv_len`) and every absolute row index `abs` is addressed via
    // `abs - cache_base` — see `cache_base` below. `sliding_window = None`
    // (DSpark/DFlash1) keeps the old `max_kv_len`-sized, `cache_base`-always-0
    // behavior byte-identical.
    pub(super) k_ctx_cache: Vec<DeviceBuffer<u16>>, // one per draft layer: [n_kv, cache_rows, hd]
    pub(super) v_ctx_cache: Vec<DeviceBuffer<u16>>,
    /// Fixed per-head stride (elements). Every touch of `k_ctx_cache`/
    /// `v_ctx_cache` MUST go through this field — never a locally
    /// recomputed stride, which would silently corrupt rows.
    pub(super) kv_head_stride: usize,
    /// ADR-016 Change 4: rebase point for `k_ctx_cache`/`v_ctx_cache`
    /// indexing — every touch site computes its LOCAL buffer offset as
    /// `(abs_row - cache_base) * hd`, never `abs_row * hd` directly. Always
    /// 0 when `cfg.sliding_window` is `None` (rebase never triggers).
    /// Reset to 0 by `invalidate_ctx_cache()`.
    pub(super) cache_base: usize,
    /// Replay base of a short-prompt radix hit: the lowest absolute row the
    /// drafter window may reference. Set only by `seed_radix_replay_floor`,
    /// reset to 0 together with `cache_base` by every other seed and by
    /// `invalidate_ctx_cache`. Invariant `win_floor <= cache_base`. A forward
    /// that finds `valid_ctx_len == 0` with a floor set errors instead of
    /// resetting (the seeded cache was forwarded before ingest).
    pub(super) win_floor: usize,
    /// Watermark: rows `[0, valid_ctx_len)` of every `k_ctx_cache`/
    /// `v_ctx_cache` entry are current for the `target_hidden_cat` buffer
    /// identified by `cached_thc_ptr`.
    pub(super) valid_ctx_len: usize,
    /// Pointer identity of the `target_hidden_cat` buffer the cache was
    /// last built against. A mismatch forces a full recompute rather than
    /// risking stale-buffer reuse across requests. `*const u8` (ADR-016
    /// Change 1) since `target_hidden_cat` may now be either an F32 or a
    /// BF16 buffer (`ThcRef`) — only used for pointer-identity comparison,
    /// never dereferenced.
    pub(super) cached_thc_ptr: *const u8,
    /// DSpark radix (C-DR-ALIGN): `valid` after the gate of the last `dflash_forward`
    /// (rows `[0, last_ingest_from)` were trusted, `[last_ingest_from, ctx_len)` computed).
    pub(super) last_ingest_from: usize,
    /// DSpark radix (C-DR-ALIGN): cut ingest slabs at absolute multiples of
    /// `round.chunk_t` and skip the last-two-slab rebalance. Off by default (path unchanged).
    pub(super) aligned_slabs: bool,
}

/// ADR-018 §7 (018-2) / 018-3b Change C'-1: per-round forward scratch —
/// every buffer consumed within a single `dflash_forward` call, none of it
/// persistent across calls. Still a single engine-global instance shared by
/// every round (018-3b Step 1 does not pool this; that is a later step).
#[cfg(feature = "sycl")]
pub struct DFlashRoundScratch {
    pub(super) max_q_len: usize,
    pub(super) max_ctx_len: usize,
    /// ADR-018 real-batching: number of co-batched draft-round "slots" this
    /// scratch's `max_q_len`/`chunk_t`/`kv_exp_len`-sized buffers are pooled
    /// for (row-major, slot as the OUTERMOST dimension — slot `s`'s rows
    /// start at `s * <per-slot-row-count>`). `1` for every pre-existing
    /// caller (`alloc`/`alloc_bf16_thc`'s single-session entry points,
    /// DSpark/DFlash1/tests) — byte-identical single-session addressing.
    /// `DFlashScratchPool::new`'s `n_round_slots` param sizes this for
    /// DFlash2's batched-draft path (`dflash_forward_batched`).
    n_slots: usize,

    // Target-side preamble
    // ADR-016 Change 1: only needed when `target_hidden_cat` arrives as F32
    // (DSpark/DFlash1's `ThcRef::F32` arm) and must be cast to BF16 before
    // the `fc` matmul. `None` for DFlash2 (`ThcRef::Bf16` arm feeds
    // `run_proj_quant` directly from the caller's already-BF16 `thc_gpu`,
    // ADR-016 §Change 1) — saves the whole `[max_ctx, n_extract*hidden]`
    // BF16 allocation for that config.
    pub(super) tcat_bf16: Option<DeviceBuffer<u16>>, // [chunk_t, n_extract*hidden] (one ingest slab)
    pub(super) tfused_f32: DeviceBuffer<f32>,  // [max_ctx, hidden]
    pub(super) tfused_bf16: DeviceBuffer<u16>, // [max_ctx, hidden]

    // Residual stream (F32) and fused-BF16 norm outputs. The pre-#83
    // code kept a separate norm*_f32 buffer that fed `laiath_f32_to_bf16`
    // into norm*_bf16; with `rms_norm_bf16_out` the BF16 target is the
    // only destination — the F32 scratch is gone.
    pub(super) hidden_f32: DeviceBuffer<f32>,  // [max_q_len, hidden]
    pub(super) norm1_bf16: DeviceBuffer<u16>,
    pub(super) norm2_bf16: DeviceBuffer<u16>,

    // Q/K/V projection outputs (F32, token-major).
    pub(super) q_f32: DeviceBuffer<f32>,       // [max_q_len, n_h*hd]
    // ADR-016 Change 3: rebased to slab-local indexing. Rows `[0, chunk_t)`
    // hold the CURRENT ctx-ingest slab (reused/overwritten every slab of the
    // ingest loop, see `ingest_ctx_rows`); rows `[chunk_t, chunk_t+max_q_len)`
    // hold this call's noise (`K_noise`/`V_noise`) rows at a FIXED local
    // offset (`noise_local_off` in `dflash_forward`) — no longer at the
    // ctx_len-dependent absolute offset the pre-Change-3 code used. Sized
    // `(chunk_t+max_q_len)*n_kv*hd`, NOT `(max_ctx+max_q_len)*n_kv*hd` — see
    // `chunk_t` below. `chunk_t == max_ctx_len` (the `alloc()`/F32-arm entry
    // point) degenerates this to exactly the old size/addressing in spirit
    // (a single "slab" covering the whole call), so DSpark/DFlash1 pay zero
    // memory cost for this change.
    pub(super) k_full_f32: DeviceBuffer<f32>,  // [(chunk_t+max_q_len), n_kv*hd]
    pub(super) v_full_f32: DeviceBuffer<f32>,

    // Attention-time head-major BF16 scratch
    pub(super) q_bf16: DeviceBuffer<u16>,      // [n_h, max_q_len, hd]
    pub(super) k_exp: DeviceBuffer<u16>,       // [n_h, max_ctx+max_q_len, hd]  GQA-expanded
    pub(super) v_exp: DeviceBuffer<u16>,

    /// ADR-016 Change 3: ctx-ingest slab size (rows). `tfused_f32`/
    /// `tfused_bf16`/`k_full_f32`/`v_full_f32` are all sized off this
    /// (`chunk_t+max_q_len` rows), and `ingest_ctx_rows` processes
    /// `[valid, ctx_len)` in slabs of this many rows, reusing the same small
    /// scratch each slab instead of a `max_ctx_len`-sized buffer. `alloc()`
    /// (F32-arm/DSpark/DFlash1 entry point) passes `chunk_t = max_ctx_len` —
    /// the slab loop then always takes exactly one iteration, byte-identical
    /// in spirit to the pre-Change-3 one-shot ingest. `alloc_bf16_thc()`
    /// (DFlash2 production entry point) passes a real chunk size (default
    /// `--prefill-chunk-size`, see `lib.rs`).
    pub(super) chunk_t: usize,

    // Attention output
    pub(super) attn_out_htd: DeviceBuffer<f32>,  // [n_h, max_q_len, hd]
    pub(super) attn_out_bf16: DeviceBuffer<u16>, // [max_q_len, n_h*hd]  post-transpose for o_proj
    pub(super) o_proj_out_f32: DeviceBuffer<f32>, // [max_q_len, hidden]

    // MLP scratch. `act_f32` is gone — `esimd_swiglu_bf16_out` writes
    // directly into `act_bf16`.
    pub(super) gate_f32: DeviceBuffer<f32>,    // [max_q_len, intermediate]
    pub(super) up_f32: DeviceBuffer<f32>,
    pub(super) act_bf16: DeviceBuffer<u16>,
    pub(super) mlp_out_f32: DeviceBuffer<f32>, // [max_q_len, hidden]

    // Final output after top-level `norm`
    pub(super) out_f32: DeviceBuffer<f32>,     // [max_q_len, hidden]

    // Debug: per-layer post-MLP-residual hidden states. Populated by
    // `dflash_forward` when `capture_per_layer` is true.
    debug_layer_hidden: Vec<DeviceBuffer<f32>>,  // one per draft layer, [max_q_len, hidden]
    /// Debug: per-layer post-ATTN-residual hidden (before MLP).
    debug_layer_post_attn: Vec<DeviceBuffer<f32>>,

    // --- ADR-008 §5.7-1 / R2: YaRN-scaled RoPE -----------------------------
    // Device-resident YaRN inv-freq table (64 f32 = 256 B for DSpark) plus its
    // attention scaling. `None` for drafts whose config declares no RoPE
    // scaling (Qwen3-8B / 35B-A3B), which keep the plain scalar-theta path.
    // See `drafts/yarn_rope.rs`.
    pub(super) yarn: Option<YarnRopeTable>,

    // --- ADR-009 §12 task 9: GroupedDynamicCausalConv (host Phase-1) ------
    // `Some` only when the draft is DFlash2 (`layers[i].attn_conv_base.is_some()`
    // for every layer); `None` for DFlash1/DSpark, so those forwards never
    // allocate this and take an identical no-op path through `dflash_forward`.
    conv_scratch: Option<ConvScratch>,

    // --- ADR-018 real-batching: `dflash_forward_batched`-only scratch -----
    // Unused (allocated but never touched) by the single-session
    // `dflash_forward` path — kept off that function's existing buffers so
    // `dflash_forward`/`ingest_ctx_rows` needed zero addressing changes
    // beyond the `slot`/`n_slots` plumbing already threaded through.
    //
    // `k_noise_f32`/`v_noise_f32`: `[n_slots, max_q_len, n_kv*hd]`, pooled
    // CONTIGUOUSLY across slots (unlike `k_full_f32`/`v_full_f32`, whose
    // per-slot region interleaves a `chunk_t`-sized ctx-ingest slab before
    // each slot's noise segment — see `noise_local_off`). The batched
    // noise-side k_proj/v_proj GEMM needs one flat `n*max_q_len`-row output
    // range to stay a single dispatch (ADR-018's `PROJ_SOA_MAX_M_PER_
    // DISPATCH` raise only pays off if the destination rows are
    // contiguous), so it gets its own small dedicated buffer instead.
    k_noise_f32: DeviceBuffer<f32>,
    v_noise_f32: DeviceBuffer<f32>,
    /// Per-slot row CAPACITY of `k_exp`/`v_exp` (the `kv_exp_len` this
    /// scratch was allocated with) — `dflash_forward_batched` needs this to
    /// compute each slot's byte offset into the pooled `k_exp`/`v_exp`
    /// buffers; stored explicitly rather than re-derived from
    /// `k_exp.len() / (n_slots * n_h * hd)` at every call site.
    pub(super) kv_exp_len: usize,
    /// Device pointer-array upload cache for the N-session GQA attention
    /// kernel (`laiath_esimd_gqa_noncausal_nsess_lgrf`). Mirrors
    /// `mtp_qwen.rs`'s `ptr_sig`-hashed upload cache (`:4195-4239`): the
    /// `k_exp`/`v_exp` region addresses are stable across rounds for a
    /// fixed slot assignment (pool-allocated once, never reallocated), so
    /// re-uploading them every call would be a pure blocking-H2D waste.
    /// `kv_len_win` is NOT covered by this cache — see `attn_ptr_cache`'s
    /// own doc.
    attn_ptr_cache: DFlashAttnPtrCache,

    /// Diagnostic only (LAIATH_DFLASH2_SNAP). Lazily allocated per-layer
    /// snapshot arena; None in production. Slot stride is max_q_len*hidden.
    pub(crate) snap_buf: Option<DeviceBuffer<f32>>,
    /// Round index (1-based, mirrors DFlash2SlotState::rounds) for the
    /// snapshot currently being taken. Set by the caller before dflash_forward.
    pub(crate) snap_round: usize,
    /// Diagnostic only: set once if `snap_round` is ever seen beyond
    /// `DF2_SNAP_MAX_ROUNDS` — snapshotting is skipped silently for that
    /// round rather than wrapping the ring.
    pub(crate) snap_truncated: bool,

    /// Diagnostic only (LAIATH_DFLASH2_SNAP). `thc` rows the draft receives
    /// right before its round-N forward — see `dflash2_draft_step`'s
    /// snapshot site. Lazily allocated; `None` in production. Slot stride is
    /// `DF2_SNAP_ROWS * n_extract * hidden`.
    pub(crate) snap_thc: Option<DeviceBuffer<u16>>,
    /// Diagnostic only (LAIATH_DFLASH2_SNAP). Newly-ingested K/V ctx-cache
    /// rows `[cache_write_start, ctx_len)` per round, one slot per
    /// `(round, layer, kv, head)`. Lazily allocated; `None` in production.
    /// Slot stride is `DF2_SNAP_ROWS * head_dim`.
    pub(crate) snap_kv: Option<DeviceBuffer<u16>>,
    /// Diagnostic only (LAIATH_DFLASH2_SNAP). Per-round control-flow ints,
    /// drained + printed at the end of the request. Tuple:
    /// `(round, ctx_len, valid, cache_base, cache_write_start, windowed,
    /// rebase_fired)`.
    pub(crate) snap_ctx_log: Vec<(usize, usize, usize, usize, usize, bool, bool)>,
    /// Diagnostic only (LAIATH_DFLASH2_SNAP). Order-independent integer hash
    /// of the FULL live attention window `[win_start, ctx_len)` per
    /// `(round, layer, kv)`, `[DF2_SNAP_MAX_ROUNDS * n_draft_layers * 2]` u64.
    /// Superset of `snap_kv`'s narrower `[cache_write_start, ctx_len)` range —
    /// added to catch corruption of older rows that `snap_kv` misses. Lazily
    /// allocated (and zeroed once per request, see `dflash2_generate`);
    /// `None` in production.
    pub(crate) snap_kvhash: Option<DeviceBuffer<u64>>,
    /// Diagnostic only (LAIATH_DFLASH2_SNAP). Hash of `hidden_f32`/`norm1_bf16`/
    /// `input_norm` weight at LAYER ENTRY (before the layer
    /// runs), per `(round, layer)`. `[DF2_SNAP_MAX_ROUNDS * n_draft_layers *
    /// 3]` u64 — `DF2_SNAP_INHASH_SLOTS` sub-slots per `(round, layer)`:
    ///
    /// | + | name  | written for |
    /// |---|-------|-------------|
    /// | 0 | `hid` | every `li`  |
    /// | 1 | `n1`  | every `li`  |
    /// | 2 | `w`   | every `li`  |
    ///
    /// `snap_tap_writes` encodes the same expectation as a runtime self-check
    /// — keep the two in sync if the layout changes. Closes the coverage gap
    /// in `snap_buf`, which only ever captures state AFTER each layer
    /// finishes. Lazily allocated (and zeroed once per request, mirroring
    /// `snap_kvhash`); `None` in production.
    pub(crate) snap_inhash: Option<DeviceBuffer<u64>>,
    /// Diagnostic (LAIATH_DFLASH2_SNAP). Per-slot write counter for
    /// `snap_inhash`, incremented in Rust (not on the GPU) each time a
    /// `dev_hash_u16` call targets that slot. Lets end-of-request readback
    /// flag double-writes automatically.
    pub(crate) snap_tap_writes: Vec<u32>,

    /// Diagnostic (LAIATH_DFLASH2_SNAP). One hash per round of layer 0's
    /// `norm1_bf16` output — resolves whether layer-0 divergence is present
    /// at the point the norm is written.
    pub(crate) snap_altout: Option<DeviceBuffer<u64>>,

    /// Diagnostic (LAIATH_DFLASH2_SNAP, level >= 1). `[DF2_SNAP_MAX_ROUNDS *
    /// 2]` u64: per round, `(hash of draft_hidden_gpu, hash of
    /// sel_hidden_bf16)` — the two GPU-side values immediately upstream of
    /// the host-chain trace (`hp`/`unary`/`cand`/`chosen`/`post` in
    /// `[df2host]`), closing the last host/GPU measurement seam. Written by
    /// `dflash2_draft_step` (`spec_decode/dflash2.rs`), read back once at
    /// end-of-request and merged into the `[df2host]` print line. Lazily
    /// allocated (and zeroed once per request, mirroring `snap_kvhash`);
    /// `None` in production.
    pub(crate) snap_chain: Option<DeviceBuffer<u64>>,

    /// Diagnostic (LAIATH_DFLASH2_SNAP). Round-<=2 pre-norm input chain:
    /// `[13]` u64 — 6 slots per round (`base = (round-1)*6`, rounds 1 and 2)
    /// plus one shared slot 12:
    ///   base+0 = noise embedding (`scratch.noise_f32`, hashed in
    ///     `dflash2_draft_step` right after the anchor gather)
    ///   base+1 = `round.hidden_f32` immediately after the residual-init D2D
    ///     copy and BEFORE the layer-0 `input_norm` kernel reads it
    ///   base+2 = the layer-0 `input_norm` weight
    ///   base+3 = layer-0 `input_norm`'s OUTPUT (`round.norm1_bf16`)
    ///   base+4/5 (round 2 only, `df2_snap_level() >= 4`) = order-independent
    ///     hash of the FULL live K/V attention window across all layers/heads
    ///   12 (round 2 only, `df2_snap_level() >= 4`) = hash of the `thc` rows
    ///     `ingest_ctx_rows` just newly consumed this round
    /// Verifies the norm kernel's INPUTS/OUTPUT are bit-identical, plus the
    /// K/V context cache and target-hidden ingest, before concluding
    /// round-2 divergence lives elsewhere. Lazily allocated (and zeroed once
    /// per request, mirroring `snap_chain`); `None` in production.
    pub(crate) snap_prenorm: Option<DeviceBuffer<u64>>,
    /// S1/perf (setup hotspot): the qwen4moe per-row snapshot set of `dflash2_generate`, kept across requests (one
    /// solo generation at a time on this driver thread). It was allocated (487 buffers, ~475 MB) after the first
    /// token and freed at the end of every request. `dflash2_generate` takes it at the start, recycles or replaces
    /// it, and puts it back only after a successful settle; an error drops it, as before. Empty for qwen35 targets.
    pub(crate) q4m_snaps: crate::model::forward::qwen4moe_verify::Qwen4MoeRowSnaps,
    /// t290: the solo qwen4moe adaptive verify-width controller; its cost table persists across requests (engine-wide,
    /// plan 3.2), the per-request accept state lives in `dflash2_generate`.
    pub ctl: crate::spec_decode::dflash2_adapt::WidthCtl,
    /// Muse-Glimmer drafter route: `true` sends the per-layer Q4_K projections of `dflash_forward` that would take the
    /// shared wide DPAS entry to the muse-only entry (`run_proj_mg_q4k`). Set per round by `dflash2_draft_step` from
    /// the target arch (true only for a muse-glimmer target); `false` for every other target and caller, which keep the
    /// shared route.
    pub(crate) mg_draft_q4k: bool,
    /// fp16 packed copy of the current projection input for that route (`16 * max K` u16), allocated on first use.
    pub(crate) mg_draft_pk: Option<DeviceBuffer<u16>>,
}

/// Diagnostic only (LAIATH_DFLASH2_SNAP): max rounds the per-layer snapshot
/// arena has capacity for. Rounds beyond this are skipped, not wrapped.
#[cfg(feature = "sycl")]
pub(crate) const DF2_SNAP_MAX_ROUNDS: usize = 32;

/// Diagnostic only (LAIATH_DFLASH2_SNAP): number of rows captured per round
/// by the `snap_thc`/`snap_kv` diagnostics.
#[cfg(feature = "sycl")]
pub(crate) const DF2_SNAP_ROWS: usize = 16;

/// Diagnostic only (LAIATH_DFLASH2_SNAP): `snap_inhash` sub-slots per
/// `(round, layer)`. See `DFlashRoundScratch::snap_inhash`'s doc for the
/// slot-by-slot layout — the allocation in `dflash2_generate`, the tap sites
/// below and the end-of-request readback all derive their strides from this.
#[cfg(feature = "sycl")]
pub(crate) const DF2_SNAP_INHASH_SLOTS: usize = 3;

/// DFlash2 block-causal draft attention, split-KV (S1/perf t276):
/// `laiath_esimd_df2_draft_attn_splitkv`'s output-column split `nsplit`
/// (1, 2 or 4) and minimum ctx tiles (16 rows each) per KV chunk. Picked by
/// measurement on card 1 (`df2_draft_attn_splitkv_bench`). The split-KV output
/// is deterministic but not bit-identical to the unsplit kernel; the draft is a
/// proposal that verify checks, so only accept length can move (measured).
#[cfg(feature = "sycl")]
const DF2_DRAFT_ATTN_NSPLIT: i32 = 2;
#[cfg(feature = "sycl")]
const DF2_DRAFT_ATTN_KV_CHUNK_TILES: i32 = 4;

/// See `DFlashRoundScratch::attn_ptr_cache`'s doc. `kv_len_win_arr` is
/// re-uploaded on EVERY `dflash_forward_batched` call regardless of
/// `ptr_sig` — unlike MTP's fixed-window ptr-array case, DFlash2's
/// `kv_len_win_s = kv_len - win_start` genuinely changes value every round
/// as `ctx_len` grows, even when every session's `k_exp`/`v_exp` addresses
/// (and thus `ptr_sig`) stay the same. Caching it under `ptr_sig` would
/// silently serve a stale window length to the kernel — a correctness bug,
/// not just a missed optimization.
#[cfg(feature = "sycl")]
struct DFlashAttnPtrCache {
    k_exp_ptrs: DeviceBuffer<u64>,
    v_exp_ptrs: DeviceBuffer<u64>,
    kv_len_win: DeviceBuffer<i32>,
    ptr_sig: Option<u64>,
    /// DFlash2 block-causal draft attention (S1/perf t267): device table of the
    /// per-layer ctx-cache bases, `[k_ctx_cache[0..L], v_ctx_cache[0..L]]`.
    /// The bases are fixed for a ctx-cache allocation, so the table is uploaded
    /// only when `df2_ctx_sig` (the host copy of what was uploaded) differs —
    /// was two blocking 8-byte H2D copies per layer per round.
    df2_ctx_ptrs: DeviceBuffer<u64>,
    df2_ctx_sig: Vec<u64>,
    /// DFlash2 batched block-causal draft attention (task 12-11 WP-S2q5): per-layer
    /// session pointer tables `[k: layer-major x session | v: layer-major x session]`
    /// (`2 * n_ctx_layers * n_sessions` u64), re-uploaded only when `df2b_ctx_sig`
    /// differs, and the per-session `params_dev` `[n][4]` i32
    /// `{ctx_len, win_start, cache_base, kv_head_stride}`, uploaded every call.
    df2b_ctx_ptrs: DeviceBuffer<u64>,
    df2b_ctx_sig: Vec<u64>,
    df2b_params: DeviceBuffer<i32>,
}

/// ADR-009 §4.4/A16 GroupedDynamicCausalConv scratch. Kept out of the main
/// `DFlashRoundScratch` fields list above because it is entirely optional
/// (DFlash1/DSpark never populate it).
///
/// ADR-010 §2.2/task 3: the conv now runs on-device via
/// `laiath_dflash2_grouped_dyn_conv_{bf16,f32}`, reading `layer.attn_conv_base`/
/// `ffn_conv_base` directly (device-resident, no host copy needed). The Phase-1
/// host implementation (`grouped_dynamic_convolve` below) is kept as a
/// bit-exact oracle behind `LAIATH_DFLASH2_HOST_CONV=1`.
#[cfg(feature = "sycl")]
struct ConvScratch {
    kernel_size: usize,
    group_size: usize,
    /// `[max_q_len, 2*kernel_size*groups]` — the `kernel_projection` GEMM
    /// output, reused sequentially for the attn-conv and mlp-conv sites
    /// within a layer (never live at the same time). Stays device-resident
    /// between a `conv_prepare` call and the matching `conv_finish` call
    /// later in the same layer — no host round-trip.
    dyn_f32: DeviceBuffer<f32>,
    /// `[max_q_len, hidden]` — `conv_prepare`'s output. Distinct from the
    /// `norm1_bf16`/`norm2_bf16` input buffer (the device kernel reads
    /// `h[t-1,c]`, so in-place write would race across work-items). Reused
    /// sequentially across the attn-conv and mlp-conv sites within a layer.
    prep_out_bf16: DeviceBuffer<u16>,
    /// `[max_q_len, hidden]` — `conv_finish`'s output. Distinct from the
    /// `o_proj_out_f32`/`mlp_out_f32` input buffer for the same reason.
    /// Reused sequentially across the attn-conv and mlp-conv sites.
    fin_out_f32: DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
impl DFlashCtxCache {
    /// Absolute number of ctx rows ingested so far (read-only; DropKV DFlash2 reporting).
    pub fn valid_ctx_len(&self) -> usize {
        self.valid_ctx_len
    }

    /// Replay floor of a short-prompt radix hit (0 unless seeded by `seed_radix_replay_floor`); verbose logs only.
    pub fn win_floor(&self) -> usize {
        self.win_floor
    }

    /// Test accessor (U17): the ctx K rows `[lo, hi)` of draft layer 0 as host bf16 bits, row-major
    /// `[row][head][hd]`. Rows are addressed `abs - cache_base`; an out-of-cache range is an error.
    #[doc(hidden)]
    pub fn ctx_k_rows_layer0_host(&self, lo: usize, hi: usize, n_kv: usize, hd: usize) -> Result<Vec<u16>> {
        let buf = self.k_ctx_cache.first().ok_or_else(|| anyhow!("ctx_k_rows_layer0_host: no draft layer"))?;
        if hi < lo || lo < self.cache_base {
            bail!("ctx_k_rows_layer0_host: rows [{lo},{hi}) below cache_base {}", self.cache_base);
        }
        let mut host = vec![0u16; buf.len()];
        buf.copy_to_host(&mut host).map_err(|e| anyhow!("ctx_k_rows_layer0_host d2h: {e:?}"))?;
        let mut out = Vec::with_capacity((hi - lo) * n_kv * hd);
        for abs in lo..hi {
            let local = abs - self.cache_base;
            for h in 0..n_kv {
                let off = h * self.kv_head_stride + local * hd;
                if off + hd > host.len() {
                    bail!("ctx_k_rows_layer0_host: row {abs} head {h} is past the cache");
                }
                out.extend_from_slice(&host[off..off + hd]);
            }
        }
        Ok(out)
    }

    /// Bytes held by the per-layer K/V ctx cache buffers (u16 elements).
    pub fn alloc_bytes(&self) -> usize {
        self.k_ctx_cache.iter().chain(self.v_ctx_cache.iter()).map(|b| b.len() * 2).sum()
    }

    /// Drop any persistent incremental-context-cache state. MUST be called
    /// once per fresh multi-round call (e.g. at the top of
    /// `dspark_generate`, before its round loop) when that call intends to
    /// pass `reuse_ctx=true` to `dflash_forward` — the ctx cache is
    /// engine-global and reused across requests, so without this a new
    /// request could spuriously "reuse" a previous, unrelated request's
    /// cached rows (the `cached_thc_ptr` guard in `dflash_forward` catches
    /// a different `thc_gpu` buffer, but a same-address reuse across
    /// requests — e.g. an allocator handing back a freed buffer at the same
    /// address — would not be caught without this explicit reset).
    ///
    /// 018-3b Change C'-1: this is now structurally a `DFlashCtxCache`-only
    /// method — it cannot be called on the round-scratch tier (which holds
    /// no cache state to wipe), so a future N-way pooling step cannot
    /// accidentally invalidate every session's cache through a shared/
    /// round-tier handle.
    pub fn invalidate_ctx_cache(&mut self) {
        self.valid_ctx_len = 0;
        self.cached_thc_ptr = std::ptr::null();
        // ADR-016 Change 4: a fresh request must also start rebased at 0 —
        // otherwise a stale `cache_base` from a PREVIOUS request would
        // silently offset every absolute-row computation this request
        // makes, corrupting data (same silent-wrong-state failure class as
        // the radix snapshot-inherit bug).
        self.cache_base = 0;
        self.win_floor = 0;
    }

    /// 018-3b radix activation: seed a fresh ctx cache as if it had already
    /// ingested absolute rows [0, base) — the radix-hit case, where the
    /// target's KV for [0, base) is served from shared blocks and no thc
    /// exists for those rows. Caller MUST guarantee base <= ctx_len - (w-1)
    /// for every subsequent ctx_len (guaranteed by the snap_pos cap in Change 2).
    pub fn seed_radix_replay_base(&mut self, base: usize) {
        self.valid_ctx_len = base;
        self.cache_base = base;
        self.win_floor = 0;
        self.cached_thc_ptr = std::ptr::null();
    }

    /// Floored variant of `seed_radix_replay_base`: also pins `win_floor = base`
    /// so the drafter window never reads rows below the replay base. Only
    /// callers that hold `dflash2_short_prompt_floor(..)` (state.rs) call
    /// this; DSpine and non-Qwen4 DFlash2 use the plain seed.
    pub fn seed_radix_replay_floor(&mut self, base: usize) {
        self.seed_radix_replay_base(base);
        self.win_floor = base;
    }

    /// DSpark radix (C-DR-SEED): treat rows `[0, valid)` as already ingested for the
    /// `target_hidden_cat` buffer identified by `thc_identity`, without nulling the
    /// pointer (unlike `seed_radix_replay_base`), so the gate in `dflash_forward` keeps
    /// `valid`. Precondition `valid <= cache_rows`; sets `cache_base = 0`.
    pub fn seed_prefix_rows(&mut self, valid: usize, thc_identity: *const u8) {
        self.valid_ctx_len = valid;
        self.cache_base = 0;
        self.win_floor = 0;
        self.cached_thc_ptr = thc_identity;
    }

    /// Absolute-aligned ingest slabs (C-DR-ALIGN); see `aligned_slabs`.
    pub fn set_aligned_slabs(&mut self, on: bool) {
        self.aligned_slabs = on;
    }

    /// `valid` the last `dflash_forward` trusted (C-DR-ALIGN echo / U2).
    pub fn last_ingest_from(&self) -> usize {
        self.last_ingest_from
    }

    /// Raw K / V ctx-cache base pointers of draft layer `l` (`[n_kv, cache_rows, hd]`).
    pub fn k_ctx_ptr(&self, l: usize) -> *mut u16 {
        self.k_ctx_cache[l].as_mut_ptr()
    }
    pub fn v_ctx_ptr(&self, l: usize) -> *mut u16 {
        self.v_ctx_cache[l].as_mut_ptr()
    }
    /// Per-head element stride of the ctx cache (`cache_rows * hd`).
    pub fn kv_head_stride(&self) -> usize {
        self.kv_head_stride
    }

    /// DSpark radix seed (C-DR-SEED, C-DR-IDX, plan §3.4/§4.3): gather draft-pool rows
    /// `[0, len)` of every layer and K/V into the ctx cache, then `seed_prefix_rows`.
    /// `pool_k(l)` / `pool_v(l)` are the draft sub-pool layer base pointers viewed as rows
    /// of `hd` u16. One launch per (layer, K/V, head); one index buffer per head.
    pub fn seed_from_pool(
        &mut self,
        pool_k: &dyn Fn(usize) -> *const u16,
        pool_v: &dyn Fn(usize) -> *const u16,
        block_refs: &[u32],
        page: usize,
        n_kv: usize,
        hd: usize,
        len: usize,
        thc_identity: *const u8,
        gpu: &GpuDevice,
    ) -> Result<()> {
        if len == 0 {
            self.seed_prefix_rows(0, thc_identity);
            return Ok(());
        }
        if block_refs.len() * page < len {
            bail!("seed_from_pool: {} blocks x page {page} < len {len}", block_refs.len());
        }
        if len * hd > self.kv_head_stride {
            bail!("seed_from_pool: len {len} exceeds ctx cache rows");
        }
        let mut idx_dev = Vec::with_capacity(n_kv);
        for h in 0..n_kv {
            let host = super::draft_rows::draft_row_indices(block_refs, page, n_kv, h, len);
            let dev = gpu
                .alloc::<i32>(len)
                .map_err(|e| anyhow!("seed_from_pool: index alloc: {e:?}"))?;
            dev.copy_from_host(&host)
                .map_err(|e| anyhow!("seed_from_pool: index h2d: {e:?}"))?;
            idx_dev.push(dev);
        }
        for l in 0..self.k_ctx_cache.len() {
            for (is_k, src) in [(true, pool_k(l)), (false, pool_v(l))] {
                let dst_base = if is_k { self.k_ctx_cache[l].as_mut_ptr() } else { self.v_ctx_cache[l].as_mut_ptr() };
                for (h, idx) in idx_dev.iter().enumerate() {
                    let rc = unsafe {
                        laiath_kernels::dequant_q4_0::laiath_gather_rows_bf16(
                            src,
                            idx.as_ptr(),
                            dst_base.add(h * self.kv_head_stride),
                            len as i32,
                            hd as i32,
                        )
                    };
                    if rc != 0 {
                        bail!("seed_from_pool: gather rc={rc} layer={l} k={is_k} head={h}");
                    }
                }
            }
        }
        // Index buffers are freed on drop; the gathers are stream-ordered with the
        // allocator-free (same queue), but sync once so the frees never race the reads.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        self.seed_prefix_rows(len, thc_identity);
        Ok(())
    }

    /// DSpark radix publish (WP-DR4, C-DR-IDX, plan §3.6): scatter ctx-cache draft rows
    /// `[0, len)` of every layer and K/V into the draft sub-pool through the block table, one
    /// `laiath_scatter_rows_bf16` launch per (layer, K/V, head). Inverse of `seed_from_pool`.
    /// `dst_rows = total_blocks * page * n_kv` (pool layer buffer as rows of `hd`). The kernel
    /// skips an out-of-range index, so the host asserts every index `< dst_rows` first (a
    /// skipped row would publish garbage). `Err` carries `scatter_rc<rc>` for a kernel failure
    /// so the caller can print `publish=skip reason=scatter_rc<rc>`.
    pub fn publish_to_pool(
        &self,
        pool_k: &dyn Fn(usize) -> *mut u16,
        pool_v: &dyn Fn(usize) -> *mut u16,
        block_refs: &[u32],
        page: usize,
        n_kv: usize,
        hd: usize,
        len: usize,
        dst_rows: usize,
        gpu: &GpuDevice,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if block_refs.len() * page < len {
            bail!("publish_to_pool: {} blocks x page {page} < len {len}", block_refs.len());
        }
        if len * hd > self.kv_head_stride {
            bail!("publish_to_pool: len {len} exceeds ctx cache rows");
        }
        let mut idx_dev = Vec::with_capacity(n_kv);
        for h in 0..n_kv {
            let host = super::draft_rows::draft_row_indices(block_refs, page, n_kv, h, len);
            if let Some(bad) = host.iter().find(|&&i| i < 0 || (i as usize) >= dst_rows) {
                bail!("publish_to_pool: index {bad} outside pool rows {dst_rows} (head {h})");
            }
            let dev = gpu
                .alloc::<i32>(len)
                .map_err(|e| anyhow!("publish_to_pool: index alloc: {e:?}"))?;
            dev.copy_from_host(&host)
                .map_err(|e| anyhow!("publish_to_pool: index h2d: {e:?}"))?;
            idx_dev.push(dev);
        }
        for l in 0..self.k_ctx_cache.len() {
            for (is_k, dst) in [(true, pool_k(l)), (false, pool_v(l))] {
                let src_base = if is_k { self.k_ctx_cache[l].as_ptr() } else { self.v_ctx_cache[l].as_ptr() };
                for (h, idx) in idx_dev.iter().enumerate() {
                    let rc = unsafe {
                        laiath_kernels::dequant_q4_0::laiath_scatter_rows_bf16(
                            src_base.add(h * self.kv_head_stride) as *const u16,
                            idx.as_ptr(),
                            dst,
                            len as i32,
                            hd as i32,
                            dst_rows as i32,
                        )
                    };
                    if rc != 0 {
                        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
                        bail!("scatter_rc{rc}");
                    }
                }
            }
        }
        // Index buffers drop at return: sync so the frees never race the scatters.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        Ok(())
    }

    /// Standalone constructor, factored out of `DFlashRoundScratch::alloc_impl`
    /// (which used to build both tiers inline and hand back a tuple). Depends
    /// only on `weights`/`max_q_len`/`max_ctx_len`/`gpu` — none of
    /// `DFlashRoundScratch`'s fields — so it can be called on its own, which
    /// a future N-way `DFlashCtxCache` pool needs (each pooled slot allocates
    /// its own `DFlashCtxCache` independently of the single shared
    /// `DFlashRoundScratch`). `alloc_impl` below now delegates here instead of
    /// duplicating this logic.
    pub fn alloc(
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let cfg = &weights.config;
        Self::alloc_dims(
            cfg.n_kv_heads, cfg.head_dim, cfg.n_hidden_layers, cfg.sliding_window,
            max_q_len, max_ctx_len, gpu,
        )
    }

    /// Dims-based constructor behind `alloc` (and `DSpineRoundScratch::alloc`):
    /// the same sizing, from explicit dims instead of a `DFlashWeights`.
    pub(super) fn alloc_dims(
        n_kv: usize,
        hd: usize,
        n_layers: usize,
        sliding_window: Option<usize>,
        max_q_len: usize,
        max_ctx_len: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let max_kv_len = max_ctx_len + max_q_len;

        // ADR-016 Change 4: `k_ctx_cache`/`v_ctx_cache` need only ever hold
        // `2w + max_q_len` rows per head (rebase-on-overflow, see
        // `cache_base`/`dflash_forward`'s rebase check) once
        // `cfg.sliding_window = Some(w)` — a CONSTANT independent of
        // `max_ctx_len`. `sliding_window = None` (DSpark/DFlash1) keeps
        // `max_kv_len`-sized caches unchanged (`cache_base` never rebases).
        let cache_rows = match sliding_window {
            Some(w) if w > 0 => 2 * w + max_q_len,
            _ => max_kv_len,
        };
        let kv_head_stride = cache_rows * hd;
        let cache_bytes = 2 * n_layers * n_kv * cache_rows * hd * std::mem::size_of::<u16>();
        eprintln!(
            "[dflash] incremental K/V context cache: {n_layers} layers x 2 (K+V) x \
             {n_kv} kv_heads x {cache_rows} cache_rows x {hd} head_dim (BF16) = {:.1} MB",
            cache_bytes as f64 / 1e6,
        );

        let mk_u16 = |n: usize, name: &str| {
            gpu.alloc::<u16>(n)
                .map_err(|e| anyhow!("dflash scratch u16 {name} ({n} elems): {e:?}"))
        };
        let k_ctx_cache = (0..n_layers)
            .map(|i| mk_u16(n_kv * cache_rows * hd, &format!("k_ctx_cache_layer{i}")))
            .collect::<Result<_>>()?;
        let v_ctx_cache = (0..n_layers)
            .map(|i| mk_u16(n_kv * cache_rows * hd, &format!("v_ctx_cache_layer{i}")))
            .collect::<Result<_>>()?;

        // ADR-018 §7 (018-2) / 018-3b Change C'-1: scope name kept
        // byte-identical to 018-2's instrumentation so the memory gate keeps
        // comparing like-for-like.
        crate::memtrace_alloc!(
            scope = "dflash_scratch.ctx_cache",
            bytes = cache_bytes,
            device = "gpu"
        );

        Ok(Self {
            k_ctx_cache,
            v_ctx_cache,
            kv_head_stride,
            cache_base: 0,
            win_floor: 0,
            valid_ctx_len: 0,
            cached_thc_ptr: std::ptr::null(),
            last_ingest_from: 0,
            aligned_slabs: false,
        })
    }
}

#[cfg(feature = "sycl")]
impl DFlashRoundScratch {
    /// Pre-existing entry point — always allocates the `tcat_bf16` cast
    /// scratch, so `dflash_forward` may be called with EITHER an F32 or a
    /// BF16 `target_hidden_cat` against the resulting scratch (all
    /// existing DSpark/DFlash1/test call sites; unchanged behavior).
    ///
    /// 018-3b Change C'-1: returns both tiers — the persistent ctx cache and
    /// this per-round scratch — since a single `dflash_forward` call needs
    /// both.
    pub fn alloc(
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        gpu: &GpuDevice,
    ) -> Result<(DFlashCtxCache, Self)> {
        // ADR-016 Change 3: `chunk_t = max_ctx_len` for this entry point —
        // the ctx-ingest slab loop then always takes exactly one iteration
        // (`[valid, ctx_len)` always fits in one slab since `ctx_len <=
        // max_ctx_len`), so DSpark/DFlash1 (and every existing test using
        // this constructor) see no buffer-size or behavior change.
        Self::alloc_impl(weights, max_q_len, max_ctx_len, max_ctx_len, /*n_slots=*/ 1, gpu, /*use_bf16_thc=*/ false)
    }

    /// DSpark production entry point: F32 `thc_gpu` (keeps `tcat_bf16`) but
    /// with the ctx-ingest slab sized off `chunk_t` instead of `max_ctx_len`
    /// (ADR-016 Change 3 applied to the F32 arm). At max_ctx 37888 this is
    /// ~1.2 GB less engine-resident scratch than `alloc` (tcat_bf16 +
    /// tfused_* + k/v_full_f32), which the GDN per-token rollback pool needs
    /// on a 26 GB UMA device. A prompt that fits one slab is byte-identical.
    pub fn alloc_f32_thc_chunked(
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        chunk_t: usize,
        gpu: &GpuDevice,
    ) -> Result<(DFlashCtxCache, Self)> {
        Self::alloc_impl(weights, max_q_len, max_ctx_len, chunk_t, /*n_slots=*/ 1, gpu, /*use_bf16_thc=*/ false)
    }

    /// ADR-016 Change 1: DFlash2 production entry point. Skips the
    /// `tcat_bf16` cast buffer (−1589MB @16K) entirely — the caller commits
    /// to always invoking `dflash_forward` with `ThcRef::Bf16` (a `thc_gpu`
    /// allocated via `spec_decode::dspark::alloc_thc_gpu_bf16`) against the
    /// resulting scratch; `dflash_forward` bails if that contract is
    /// violated (F32 thc against a `tcat_bf16=None` scratch, or vice
    /// versa). Only `laiath-engine-base::lib.rs`'s DFlash2 engine-init path
    /// uses this — DSpark/DFlash1/tests keep calling `alloc` above.
    ///
    /// ADR-016 Change 3: `chunk_t` sizes the ctx-ingest slab (and
    /// `tfused_f32`/`tfused_bf16`/`k_full_f32`/`v_full_f32`) — pass the
    /// resolved `--prefill-chunk-size` (env override else per-arch default),
    /// NOT `max_ctx_len`, to realize the `O(sliding_window + chunk)` memory
    /// target instead of `O(max_ctx)`.
    pub fn alloc_bf16_thc(
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        chunk_t: usize,
        gpu: &GpuDevice,
    ) -> Result<(DFlashCtxCache, Self)> {
        Self::alloc_impl(weights, max_q_len, max_ctx_len, chunk_t, /*n_slots=*/ 1, gpu, /*use_bf16_thc=*/ true)
    }

    /// ADR-018 real-batching: same as `alloc_bf16_thc`, but the per-round
    /// scratch's `max_q_len`/`chunk_t`/`kv_exp_len`-sized buffers are pooled
    /// for `n_slots` co-batched sessions (see the `n_slots` field doc) —
    /// used only by `DFlashScratchPool::new`. `n_slots = 1` is
    /// byte-identical to `alloc_bf16_thc`.
    pub fn alloc_bf16_thc_pooled(
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        chunk_t: usize,
        n_slots: usize,
        gpu: &GpuDevice,
    ) -> Result<(DFlashCtxCache, Self)> {
        Self::alloc_impl(weights, max_q_len, max_ctx_len, chunk_t, n_slots.max(1), gpu, /*use_bf16_thc=*/ true)
    }

    fn alloc_impl(
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        chunk_t: usize,
        n_slots: usize,
        gpu: &GpuDevice,
        use_bf16_thc: bool,
    ) -> Result<(DFlashCtxCache, Self)> {
        let cfg = &weights.config;
        // ADR-009 §12 task 9: only DFlash2 layers carry `attn_conv_base`.
        // Gate the whole conv scratch allocation on that so DFlash1/DSpark
        // (all `None`) pay zero extra VRAM/host-RAM for this feature.
        let conv = if weights.layers.first().is_some_and(|l| l.attn_conv_base.is_some()) {
            let conv_kernel_size = cfg.conv_kernel_size.ok_or_else(|| {
                anyhow!("dflash scratch: attn_conv_base present but conv_kernel_size missing from config")
            })?;
            let conv_group_size = cfg.conv_group_size.ok_or_else(|| {
                anyhow!("dflash scratch: attn_conv_base present but conv_group_size missing from config")
            })?;
            Some((conv_kernel_size, conv_group_size))
        } else {
            None
        };
        let dims = DraftDims {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            n_layers: cfg.n_hidden_layers,
            n_extract: weights.target_layer_ids.len(),
            sliding_window: cfg.sliding_window,
            conv,
        };
        // ADR-008 §5.7-1: build + upload the YaRN inv-freq table once, iff
        // the config declares `rope_type: "yarn"`. Errors (never silently
        // falls back to unscaled RoPE) on a declared-but-unsupported type.
        let yarn = YarnRopeTable::from_config(cfg, gpu)?;
        Self::alloc_impl_dims(&dims, yarn, max_q_len, max_ctx_len, chunk_t, n_slots, gpu, use_bf16_thc)
    }

    /// Dims-based body of `alloc_impl` (also used by `DSpineRoundScratch`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn alloc_impl_dims(
        dims: &DraftDims,
        yarn: Option<YarnRopeTable>,
        max_q_len: usize,
        max_ctx_len: usize,
        chunk_t: usize,
        n_slots: usize,
        gpu: &GpuDevice,
        use_bf16_thc: bool,
    ) -> Result<(DFlashCtxCache, Self)> {
        let hidden = dims.hidden_size;
        let intermediate = dims.intermediate_size;
        let n_h = dims.n_heads;
        let n_kv = dims.n_kv_heads;
        let hd = dims.head_dim;
        let n_extract = dims.n_extract;
        let max_kv_len = max_ctx_len + max_q_len;
        let n_layers = dims.n_layers;
        // ADR-016 Change 3: clamp so a caller-supplied `chunk_t` (e.g. an
        // over-large `--prefill-chunk-size`) never exceeds `max_ctx_len`
        // (the slab loop only ever needs to cover `[valid, ctx_len) <=
        // max_ctx_len` rows) and is never 0 (would infinite-loop the slab
        // `while` below).
        let chunk_t = chunk_t.clamp(1, max_ctx_len.max(1));

        let mk_f32 = |n: usize, name: &str| {
            gpu.alloc::<f32>(n)
                .map_err(|e| anyhow!("dflash scratch f32 {name} ({n} elems): {e:?}"))
        };
        let mk_u16 = |n: usize, name: &str| {
            gpu.alloc::<u16>(n)
                .map_err(|e| anyhow!("dflash scratch u16 {name} ({n} elems): {e:?}"))
        };

        // ADR-016 Change 2: `k_exp`/`v_exp` only ever hold the windowed
        // range the attention actually reads, `kv_len_win = kv_len -
        // win_start` (`dflash_forward`'s union-slice, `:1165-1191` below).
        // For `cfg.sliding_window = Some(w)`, `kv_len_win` is bounded by
        // `w - 1 + max_q_len` once `ctx_len >= w - 1` (the steady-state
        // regime); before that it's `<= max_kv_len` anyway, so `min(...)`
        // is exact in both regimes. `sliding_window = None` (DSpark/
        // DFlash1) keeps `max_kv_len` unchanged — zero behavior change for
        // those callers.
        let kv_exp_len = match dims.sliding_window {
            Some(w) if w > 0 => max_kv_len.min(w - 1 + max_q_len),
            _ => max_kv_len,
        };
        // 018-3b: ctx-cache construction is factored out into
        // `DFlashCtxCache::alloc` (its own memtrace scope + eprintln live
        // there now) — this call is behavior-identical to the inline
        // construction it replaces.
        let ctx_cache = DFlashCtxCache::alloc_dims(
            n_kv, hd, n_layers, dims.sliding_window, max_q_len, max_ctx_len, gpu,
        )?;

        // Conv scratch only when the dims say conv (DFlash2); see `alloc_impl`.
        let conv_scratch = if let Some((conv_kernel_size, conv_group_size)) = dims.conv {
            let groups = hidden / conv_group_size;
            let dyn_width = 2 * conv_kernel_size * groups;

            Some(ConvScratch {
                kernel_size: conv_kernel_size,
                group_size: conv_group_size,
                dyn_f32: mk_f32(n_slots * max_q_len * dyn_width, "conv_dyn_f32")?,
                prep_out_bf16: mk_u16(n_slots * max_q_len * hidden, "conv_prep_out_bf16")?,
                fin_out_f32: mk_f32(n_slots * max_q_len * hidden, "conv_fin_out_f32")?,
            })
        } else {
            None
        };

        // ADR-018 real-batching: every `max_q_len`/`chunk_t`-sized buffer
        // below is pooled row-major with `n_slots` as the OUTERMOST
        // dimension (slot `s`'s rows start at `s * <per-slot-row-count>`).
        // `n_slots == 1` (every pre-existing caller) makes every multiply
        // below a no-op, so this is byte-identical single-session sizing
        // for DSpark/DFlash1/tests/the non-pooled DFlash2 constructor.
        let this = Self {
            max_q_len,
            max_ctx_len,
            n_slots,
            tcat_bf16: if use_bf16_thc {
                None
            } else {
                // Slab-local (one ingest slab of `chunk_t` rows), see
                // `ingest_ctx_rows`; == max_ctx_len rows for `alloc()`.
                Some(mk_u16(chunk_t * n_extract * hidden, "tcat_bf16")?)
            },
            // ADR-016 Change 3: sized off `chunk_t`, not `max_ctx_len` —
            // `chunk_t + max_q_len` rows: `[0, chunk_t)` is the ctx-ingest
            // slab (reused every slab of `ingest_ctx_rows`), `[chunk_t,
            // chunk_t+max_q_len)` is this call's noise segment (see
            // `dflash_forward`'s `noise_local_off`). ADR-018: `n_slots` such
            // `(chunk_t+max_q_len)`-row slabs, one per co-batched session.
            tfused_f32:     mk_f32(n_slots * (chunk_t + max_q_len) * hidden, "tfused_f32")?,
            tfused_bf16:    mk_u16(n_slots * (chunk_t + max_q_len) * hidden, "tfused_bf16")?,
            hidden_f32:     mk_f32(n_slots * max_q_len * hidden, "hidden_f32")?,
            norm1_bf16:     mk_u16(n_slots * max_q_len * hidden, "norm1_bf16")?,
            norm2_bf16:     mk_u16(n_slots * max_q_len * hidden, "norm2_bf16")?,
            q_f32:          mk_f32(n_slots * max_q_len * n_h * hd, "q_f32")?,
            // ADR-016 Change 3: `(chunk_t+max_q_len)` rows, not
            // `(max_ctx_len+max_q_len)` — see the struct field doc.
            k_full_f32:     mk_f32(n_slots * (chunk_t + max_q_len) * n_kv * hd, "k_full_f32")?,
            v_full_f32:     mk_f32(n_slots * (chunk_t + max_q_len) * n_kv * hd, "v_full_f32")?,
            // ADR-018: pooled [n_slots, n_h, max_q_len, hd] (slot outermost)
            // — matches `laiath_esimd_gqa_noncausal_nsess_lgrf`'s fixed
            // per-session stride `n_q_heads*seq_q*head_dim` exactly, since
            // every DFlash2 batched-draft call site has `q_len == max_q_len`
            // (== `width`, see `DFlashScratchPool::new`'s caller in `lib.rs`).
            q_bf16:         mk_u16(n_slots * n_h * max_q_len * hd, "q_bf16")?,
            // ADR-018: pooled [n_slots, n_h, kv_exp_len, hd] (slot outermost)
            // — each session's region is addressed independently via the
            // new kernel's per-session K/V pointer array, so `kv_exp_len`
            // stays this scratch's fixed per-slot CAPACITY (each session
            // only uses its own `kv_len_win_s <= kv_exp_len` valid rows).
            k_exp:          mk_u16(n_slots * n_h * kv_exp_len * hd, "k_exp")?,
            v_exp:          mk_u16(n_slots * n_h * kv_exp_len * hd, "v_exp")?,
            chunk_t,
            attn_out_htd:   mk_f32(n_slots * n_h * max_q_len * hd, "attn_out_htd")?,
            attn_out_bf16:  mk_u16(n_slots * max_q_len * n_h * hd, "attn_out_bf16")?,
            o_proj_out_f32: mk_f32(n_slots * max_q_len * hidden, "o_proj_out_f32")?,
            gate_f32:       mk_f32(n_slots * max_q_len * intermediate, "gate_f32")?,
            up_f32:         mk_f32(n_slots * max_q_len * intermediate, "up_f32")?,
            act_bf16:       mk_u16(n_slots * max_q_len * intermediate, "act_bf16")?,
            mlp_out_f32:    mk_f32(n_slots * max_q_len * hidden, "mlp_out_f32")?,
            out_f32:        mk_f32(n_slots * max_q_len * hidden, "out_f32")?,
            debug_layer_hidden: (0..n_layers)
                .map(|i| mk_f32(n_slots * max_q_len * hidden, &format!("debug_layer{i}_hidden")))
                .collect::<Result<_>>()?,
            debug_layer_post_attn: (0..n_layers)
                .map(|i| mk_f32(n_slots * max_q_len * hidden, &format!("debug_layer{i}_post_attn")))
                .collect::<Result<_>>()?,
            // Built by the caller (`alloc_impl`: from the config's rope scaling).
            yarn,
            conv_scratch,
            // ADR-018 real-batching: `dflash_forward_batched`-only, see the
            // field docs. `n_slots.max(1)` capacity for the ptr arrays
            // (never 0-sized, even though `n_slots` here is already always
            // >= 1 via `alloc_bf16_thc_pooled`'s `.max(1)` clamp).
            k_noise_f32: mk_f32(n_slots * max_q_len * n_kv * hd, "k_noise_f32")?,
            v_noise_f32: mk_f32(n_slots * max_q_len * n_kv * hd, "v_noise_f32")?,
            kv_exp_len,
            attn_ptr_cache: DFlashAttnPtrCache {
                k_exp_ptrs: gpu.alloc::<u64>(n_slots.max(1))
                    .map_err(|e| anyhow!("dflash scratch u64 attn_k_exp_ptrs ({n_slots} elems): {e:?}"))?,
                v_exp_ptrs: gpu.alloc::<u64>(n_slots.max(1))
                    .map_err(|e| anyhow!("dflash scratch u64 attn_v_exp_ptrs ({n_slots} elems): {e:?}"))?,
                kv_len_win: gpu.alloc::<i32>(n_slots.max(1))
                    .map_err(|e| anyhow!("dflash scratch i32 attn_kv_len_win ({n_slots} elems): {e:?}"))?,
                ptr_sig: None,
                df2_ctx_ptrs: gpu.alloc::<u64>((2 * n_layers).max(1))
                    .map_err(|e| anyhow!("dflash scratch u64 df2_ctx_ptrs ({n_layers} layers): {e:?}"))?,
                df2_ctx_sig: Vec::new(),
                df2b_ctx_ptrs: gpu.alloc::<u64>((2 * n_layers * n_slots).max(1))
                    .map_err(|e| anyhow!("dflash scratch u64 df2b_ctx_ptrs ({n_layers} layers x {n_slots} slots): {e:?}"))?,
                df2b_ctx_sig: Vec::new(),
                df2b_params: gpu.alloc::<i32>((4 * n_slots).max(1))
                    .map_err(|e| anyhow!("dflash scratch i32 df2b_params ({n_slots} slots): {e:?}"))?,
            },
            snap_buf: None,
            snap_round: 0,
            snap_truncated: false,
            snap_thc: None,
            snap_kv: None,
            snap_ctx_log: Vec::new(),
            snap_kvhash: None,
            snap_inhash: None,
            snap_tap_writes: Vec::new(),
            snap_altout: None,
            snap_chain: None,
            snap_prenorm: None,
            q4m_snaps: crate::model::forward::qwen4moe_verify::Qwen4MoeRowSnaps::new(),
            ctl: crate::spec_decode::dflash2_adapt::WidthCtl::new(
                crate::spec_decode::dflash2::DF2_VERIFY_WIDTH_DEFAULT,
                crate::spec_decode::dflash2_adapt::Tune::default(),
            ),
            mg_draft_q4k: false,
            mg_draft_pk: None,
        };

        // ADR-018 §7 (018-2) / 018-3b Change C'-1: split the true persistent
        // per-session term (`k_ctx_cache`/`v_ctx_cache`, now `DFlashCtxCache`,
        // constructed+memtrace'd above via `DFlashCtxCache::alloc`) from the
        // rest of what was `DFlashScratch` (now `DFlashRoundScratch`), which
        // is per-round forward scratch. Scope names kept byte-identical to
        // 018-2's instrumentation so the memory gate keeps comparing
        // like-for-like.
        let non_ctx_cache_bytes: usize = this.tcat_bf16.as_ref().map(|b| b.size_bytes()).unwrap_or(0)
            + this.tfused_f32.size_bytes()
            + this.tfused_bf16.size_bytes()
            + this.hidden_f32.size_bytes()
            + this.norm1_bf16.size_bytes()
            + this.norm2_bf16.size_bytes()
            + this.q_f32.size_bytes()
            + this.k_full_f32.size_bytes()
            + this.v_full_f32.size_bytes()
            + this.q_bf16.size_bytes()
            + this.k_exp.size_bytes()
            + this.v_exp.size_bytes()
            + this.attn_out_htd.size_bytes()
            + this.attn_out_bf16.size_bytes()
            + this.o_proj_out_f32.size_bytes()
            + this.gate_f32.size_bytes()
            + this.up_f32.size_bytes()
            + this.act_bf16.size_bytes()
            + this.mlp_out_f32.size_bytes()
            + this.out_f32.size_bytes()
            + this.debug_layer_hidden.iter().map(|b| b.size_bytes()).sum::<usize>()
            + this.debug_layer_post_attn.iter().map(|b| b.size_bytes()).sum::<usize>()
            + this.conv_scratch.as_ref().map(|c| {
                c.dyn_f32.size_bytes() + c.prep_out_bf16.size_bytes() + c.fin_out_f32.size_bytes()
            }).unwrap_or(0);
        // ADR-018: `k_noise_f32`/`v_noise_f32`/`attn_ptr_cache` (new,
        // `dflash_forward_batched`-only fields) are deliberately NOT added
        // to this sum, to keep the memtrace scope byte-identical to 018-2's
        // for existing DSpark/DFlash1 callers (the comment above — "memory
        // gate keeps comparing like-for-like"). Their footprint is trivial
        // (`n_slots * max_q_len * n_kv * hd * 4` bytes each, e.g. ~32 KB at
        // `n_slots=1`) — an intentional, documented undercount, not an
        // oversight.
        crate::memtrace_alloc!(
            scope = "dflash_scratch.round_scratch",
            bytes = non_ctx_cache_bytes,
            device = "gpu"
        );

        Ok((ctx_cache, this))
    }

    /// Test-only peek at the "fused" target_hidden (after fc + hidden_norm).
    /// Populated during `dflash_forward`'s preamble. Useful for isolating
    /// the preamble from the 5-layer loop when debugging.
    #[doc(hidden)]
    pub fn debug_tfused(&self) -> &DeviceBuffer<f32> { &self.tfused_f32 }

    /// Test-only peek at the hidden state after each draft layer's MLP
    /// residual. Populated during `dflash_forward`. Length = n_draft_layers.
    #[doc(hidden)]
    pub fn debug_layer_hidden(&self, layer_idx: usize) -> &DeviceBuffer<f32> {
        &self.debug_layer_hidden[layer_idx]
    }

    /// Test-only peek at the hidden state after each draft layer's ATTN
    /// residual (before MLP).
    #[doc(hidden)]
    pub fn debug_layer_post_attn(&self, layer_idx: usize) -> &DeviceBuffer<f32> {
        &self.debug_layer_post_attn[layer_idx]
    }

    /// Test-only peek at the o_proj output of the LAST-executed layer.
    /// Used to validate the attention path end-to-end in isolation.
    /// (`o_proj_out_f32` is overwritten every layer — only useful
    /// immediately after running one layer or at the end.)
    #[doc(hidden)]
    pub fn debug_o_proj_out(&self) -> &DeviceBuffer<f32> { &self.o_proj_out_f32 }

    /// The YaRN RoPE table this scratch was built with, if any. `None` means
    /// the draft's config declared no RoPE scaling and the plain scalar-theta
    /// RoPE path is in use. Exposed for the ADR-008 §7 stage-3 oracle
    /// comparison (host-side inv-freq vs the HF reference).
    #[doc(hidden)]
    pub fn debug_yarn(&self) -> Option<&YarnRopeTable> { self.yarn.as_ref() }

    /// ADR-016 decision (2026-08-25, round-2 gate): the ctx-ingest slab size
    /// this scratch was actually built with — the single source of truth for
    /// `[valid, ctx_len)` chunking. Callers (e.g.
    /// `state.rs::run_dflash2_speculative_qwen`) MUST consume this value
    /// directly instead of independently re-deriving a chunk size from
    /// `LAIATH_PREFILL_CHUNK_SIZE`/the arch default — two independent
    /// derivations that merely happen to agree is exactly the coincidence
    /// this accessor closes.
    pub fn chunk_t(&self) -> usize { self.chunk_t }

    /// The `max_q_len` (== `width` for DFlash2's production draft call site)
    /// this scratch was allocated with. Needed by
    /// `dflash2_draft_step_batched` to slice `out_f32`/pooled buffers by
    /// slot without re-deriving the value independently.
    pub fn max_q_len(&self) -> usize { self.max_q_len }

    /// Number of co-batched session slots the pooled buffers were sized
    /// for (`n_slots` at construction). See `DFlashScratchPool::round_slots`.
    pub fn n_slots(&self) -> usize { self.n_slots }

    /// Size summary in bytes, for sanity / budgeting. Takes the matching
    /// `DFlashCtxCache` too (018-3b Change C'-1 split it out of this struct)
    /// since the persistent K/V cache is part of the total.
    pub fn total_bytes(&self, ctx: &DFlashCtxCache) -> usize {
        let cache_u16_total: usize = ctx.k_ctx_cache.iter().map(|b| b.len()).sum::<usize>()
            + ctx.v_ctx_cache.iter().map(|b| b.len()).sum::<usize>();
        let tcat_bf16_len = self.tcat_bf16.as_ref().map(|b| b.len()).unwrap_or(0);
        (tcat_bf16_len + self.tfused_bf16.len()
         + self.norm1_bf16.len() + self.norm2_bf16.len()
         + self.q_bf16.len() + cache_u16_total
         + self.k_exp.len() + self.v_exp.len()
         + self.attn_out_bf16.len() + self.act_bf16.len()) * 2
        + (self.tfused_f32.len() + self.hidden_f32.len()
           + self.q_f32.len()
           + self.k_full_f32.len() + self.v_full_f32.len()
           + self.attn_out_htd.len() + self.o_proj_out_f32.len()
           + self.gate_f32.len() + self.up_f32.len()
           + self.mlp_out_f32.len() + self.out_f32.len()) * 4
    }
}

// ---------------------------------------------------------------------------
// DFlashScratchPool — 018-3b Step 3a: N-way pool of `DFlashCtxCache` slots
// sharing one `DFlashRoundScratch`. Per-round scratch has no cross-round or
// cross-session lifetime (ADR-018 §2), so it stays a single shared instance;
// only the persistent ctx cache needs one copy per concurrent session.
// Mirrors `MtpScratchPool` (`mtp_scratch_pool.rs`).
// ---------------------------------------------------------------------------

/// Handle returned by `DFlashScratchPool::acquire`. Holds the pool index for
/// release.
#[cfg(feature = "sycl")]
pub struct DFlashScratchHandle {
    pub index: usize,
}

/// Pool of N pre-allocated `DFlashCtxCache` slots sharing one
/// `DFlashRoundScratch`. Sized at engine init to `max_concurrent`.
///
/// Thread safety: same single-driver-thread invariant as `MtpScratchPool` —
/// only ever touched from the single driver thread, no `Mutex` needed.
#[cfg(feature = "sycl")]
pub struct DFlashScratchPool {
    ctx: Vec<DFlashCtxCache>,
    in_use: Vec<bool>,
    round: DFlashRoundScratch,
}

#[cfg(feature = "sycl")]
impl DFlashScratchPool {
    /// Allocate `n` `DFlashCtxCache` slots plus one shared `DFlashRoundScratch`
    /// (built via `alloc_bf16_thc`, the DFlash2 production entry point — its
    /// own `DFlashCtxCache` return value is discarded here since this pool
    /// builds its N ctx caches independently via the standalone
    /// `DFlashCtxCache::alloc` constructor).
    ///
    /// `n` sizes the `ctx` tier (one `DFlashCtxCache` per admittable
    /// session, typically `max_concurrent`). `n_round_slots` (ADR-018 real
    /// batching) separately sizes the shared `DFlashRoundScratch` tier for
    /// that many co-batched sessions (typically
    /// `dflash2_verify_cobatch_width`, capped at `n`) — see
    /// `DFlashRoundScratch`'s `n_slots` field doc. `n_round_slots = 1` is
    /// byte-identical to the pre-batching single-session round scratch.
    pub fn new(
        n: usize,
        n_round_slots: usize,
        weights: &DFlashWeights,
        max_q_len: usize,
        max_ctx_len: usize,
        chunk_t: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let (_discarded_ctx, round) = DFlashRoundScratch::alloc_bf16_thc_pooled(
            weights, max_q_len, max_ctx_len, chunk_t, n_round_slots, gpu,
        )?;
        let ctx = (0..n)
            .map(|_| DFlashCtxCache::alloc(weights, max_q_len, max_ctx_len, gpu))
            .collect::<Result<_>>()?;
        let in_use = vec![false; n];
        Ok(Self { ctx, in_use, round })
    }

    /// Acquire a free ctx-cache slot. Returns `None` if all slots are in use.
    pub fn acquire(&mut self) -> Option<DFlashScratchHandle> {
        for (i, used) in self.in_use.iter_mut().enumerate() {
            if !*used {
                *used = true;
                return Some(DFlashScratchHandle { index: i });
            }
        }
        None
    }

    /// Release a slot back to the pool. Structural correctness property:
    /// this ALWAYS invalidates the slot's ctx cache, so the next acquirer
    /// never sees a previous session's cached rows (same failure class as
    /// the radix snapshot-inherit bug — see this module's doc comment).
    pub fn release(&mut self, handle: DFlashScratchHandle) {
        debug_assert!(self.in_use[handle.index], "double-release of DFlashScratchPool handle");
        self.ctx[handle.index].invalidate_ctx_cache();
        self.in_use[handle.index] = false;
    }

    /// Borrow the slot's `DFlashCtxCache` AND the shared `DFlashRoundScratch`
    /// in one call. No `unsafe` needed — `ctx` and `round` are distinct
    /// fields on `self`, so a plain destructure suffices (unlike
    /// `MtpScratchPool::get_many_mut`, which solves aliasing WITHIN one
    /// `Vec` and genuinely needs raw pointers — that is a different problem
    /// that does not apply here).
    pub fn split_mut(
        &mut self,
        handle: &DFlashScratchHandle,
    ) -> (&mut DFlashCtxCache, &mut DFlashRoundScratch) {
        debug_assert!(self.in_use[handle.index], "accessing released DFlashScratchPool handle");
        let Self { ctx, round, .. } = self;
        (&mut ctx[handle.index], round)
    }

    /// ADR-018 real-batching: borrow `n` distinct `DFlashCtxCache`s (by pool
    /// index) AND the shared `DFlashRoundScratch` in one call, for
    /// `dflash_forward_batched`'s co-batch group. Mirrors
    /// `MtpScratchPool::get_many_mut`'s raw-pointer pattern for the aliasing
    /// WITHIN `self.ctx` (a `Vec`, so plain destructuring can't hand out N
    /// simultaneous distinct `&mut` elements) — `round` needs no such trick
    /// since it is a distinct field from `ctx` (same reasoning `split_mut`'s
    /// doc already gives for the single-handle case).
    ///
    /// # Panics
    /// Debug-only: panics if `indices` are not pairwise distinct, any index
    /// is out of bounds, or any indexed slot is not currently in-use.
    pub fn split_many_mut(
        &mut self,
        indices: &[usize],
    ) -> (Vec<&mut DFlashCtxCache>, &mut DFlashRoundScratch) {
        debug_assert!(
            {
                let mut sorted: Vec<usize> = indices.to_vec();
                sorted.sort_unstable();
                sorted.windows(2).all(|w| w[0] != w[1])
            },
            "split_many_mut: indices must be pairwise distinct, got {indices:?}"
        );
        for &i in indices {
            debug_assert!(self.in_use[i], "split_many_mut: ctx slot {i} is not in_use");
        }
        let base = self.ctx.as_mut_ptr();
        let len = self.ctx.len();
        let mut out = Vec::with_capacity(indices.len());
        for &i in indices {
            assert!(i < len, "ctx index {i} out of bounds (pool size {len})");
            // SAFETY: indices verified pairwise-distinct above, so the
            // resulting `&mut DFlashCtxCache`s don't alias each other; each
            // is tied to the `&mut self` borrow via the function signature,
            // so the borrow checker prevents a concurrent reborrow of `self`.
            let r: &mut DFlashCtxCache = unsafe { &mut *base.add(i) };
            out.push(r);
        }
        (out, &mut self.round)
    }

    /// Read-only view of one slot's ctx cache (DropKV DFlash2 accessors).
    pub fn ctx_ref(&self, handle: &DFlashScratchHandle) -> &DFlashCtxCache {
        &self.ctx[handle.index]
    }

    /// The shared round-scratch tier, e.g. for `chunk_t()` access before any
    /// handle has been acquired.
    pub fn round(&self) -> &DFlashRoundScratch {
        &self.round
    }

    /// Number of co-batched session slots the shared `DFlashRoundScratch`
    /// tier was sized for (`n_round_slots` at construction) — the ceiling
    /// on how many sessions `dflash_forward_batched` may process in one
    /// call against this pool's `round` tier.
    pub fn round_slots(&self) -> usize {
        self.round.n_slots
    }

    /// Number of available (not-in-use) slots.
    pub fn available(&self) -> usize {
        self.in_use.iter().filter(|&&u| !u).count()
    }

    /// Total pool capacity.
    pub fn capacity(&self) -> usize {
        self.ctx.len()
    }
}

// ---------------------------------------------------------------------------
// GroupedDynamicCausalConv (ADR-009 §4.4/A16) — Phase-1 host implementation
// ---------------------------------------------------------------------------

/// `out[t,c] = sum_{offset in 0..kernel_size} (base[offset,c] + dyn[t,offset,g(c)]) * h[t-offset,c]`,
/// `h[t<0,:] = 0`, `g(c) = c/group_size`. Operates on plain host slices
/// (ADR-009 A16).
///
/// `dynamic_full` is the raw `[t, 2*kernel_size*groups]` `kernel_projection`
/// GEMM output (phase-major: reshape as `[t,2,kernel_size,groups]`, matching
/// the reference's `.view(...)`); `phase` selects which half to read (0 =
/// `prepare`, 1 = `finish`). `base` is `[kernel_size, hidden_size]` — already
/// phase-sliced from the GGUF's `[2,kernel_size,hidden_size]` `*_conv_base`.
#[cfg(feature = "sycl")]
fn grouped_dynamic_convolve(
    hidden: &[f32],
    dynamic_full: &[f32],
    phase: usize,
    base: &[f32],
    t: usize,
    hidden_size: usize,
    group_size: usize,
    kernel_size: usize,
) -> Vec<f32> {
    let groups = hidden_size / group_size;
    let dyn_row_stride = 2 * kernel_size * groups;
    let phase_off = phase * kernel_size * groups;
    let mut out = vec![0f32; t * hidden_size];
    for ti in 0..t {
        for offset in 0..kernel_size {
            if offset > ti {
                continue; // causal zero-pad: h[ti-offset < 0] = 0
            }
            let src_row = ti - offset;
            let dyn_row = &dynamic_full[ti * dyn_row_stride + phase_off + offset * groups
                ..ti * dyn_row_stride + phase_off + (offset + 1) * groups];
            let base_row = &base[offset * hidden_size..(offset + 1) * hidden_size];
            let h_row = &hidden[src_row * hidden_size..(src_row + 1) * hidden_size];
            let out_row = &mut out[ti * hidden_size..(ti + 1) * hidden_size];
            for c in 0..hidden_size {
                let g = c / group_size;
                out_row[c] += (base_row[c] + dyn_row[g]) * h_row[c];
            }
        }
    }
    out
}

/// ADR-010 §2.2 conv "prepare" half: run the `kernel_projection` GEMM into
/// `conv.dyn_f32` (device-resident, read again by the matching `conv_finish`
/// call later in this layer for phase 1), then compute phase 0 of the conv
/// into `out_bf16` — a buffer DISTINCT from `hidden_bf16` (the device kernel
/// reads `h[t-1,c]`, so in-place would race across work-items).
///
/// `host_oracle=true` takes the pre-ADR-010 host path (D2H + host convolve +
/// H2D) instead of the device kernel, bit-exact vs it by construction — kept
/// as the `LAIATH_DFLASH2_HOST_CONV=1` verification oracle.
#[cfg(feature = "sycl")]
fn conv_prepare(
    conv: &ConvScratch,
    conv_proj: &DeviceBuffer<u16>,
    base: &DeviceBuffer<f32>,
    hidden_bf16: &DeviceBuffer<u16>,
    out_bf16: &DeviceBuffer<u16>,
    q_len: usize,
    hidden_size: usize,
    host_oracle: bool,
    gpu: &GpuDevice,
) -> Result<()> {
    use laiath_kernels::{elementwise, onednn};

    let groups = hidden_size / conv.group_size;
    let dyn_width = 2 * conv.kernel_size * groups;

    // q4m_dec G3 (`LAIATH_G3_CONV_DYN=1`): projection + phase-0 conv in one launch (draft-only numerics).
    if !host_oracle && g3_conv_dyn() {
        let rc = unsafe {
            elementwise::df2_fuse::conv_dyn_prepare(
                hidden_bf16.as_ptr(), conv_proj.as_ptr(), conv.dyn_f32.as_mut_ptr(), base.as_ptr(),
                out_bf16.as_mut_ptr(), q_len as i32, hidden_size as i32, conv.group_size as i32, conv.kernel_size as i32,
            )
        };
        if rc == 0 {
            // `LAIATH_G3_CHECK=1` (diagnostic): first 20 calls also run the two-launch path into scratch copies and
            // print the max |diff| of dyn and of the bf16 conv output.
            static NCHK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if laiath_diag::diag_env!("LAIATH_G3_CHECK").is_ok_and(|v| v == "1") && NCHK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                let n_dyn = q_len * dyn_width;
                let n_out = q_len * hidden_size;
                let mut dyn_a = vec![0f32; conv.dyn_f32.len()];
                let mut out_a = vec![0u16; out_bf16.len()];
                conv.dyn_f32.copy_to_host(&mut dyn_a).map_err(|e| anyhow!("g3 chk: {e:?}"))?;
                out_bf16.copy_to_host(&mut out_a).map_err(|e| anyhow!("g3 chk: {e:?}"))?;
                let dyn_b = gpu.alloc::<f32>(conv.dyn_f32.len()).map_err(|e| anyhow!("g3 chk: {e:?}"))?;
                let out_b = gpu.alloc::<u16>(out_bf16.len()).map_err(|e| anyhow!("g3 chk: {e:?}"))?;
                unsafe {
                    onednn::laiath_onednn_matmul_bf16_batched_bt_det(
                        hidden_bf16.as_ptr(), conv_proj.as_ptr(), dyn_b.as_mut_ptr(),
                        1, q_len as i32, hidden_size as i32, dyn_width as i32,
                    );
                    elementwise::laiath_dflash2_grouped_dyn_conv_bf16(
                        hidden_bf16.as_ptr() as *const core::ffi::c_void, dyn_b.as_ptr(), base.as_ptr(),
                        out_b.as_mut_ptr() as *mut core::ffi::c_void,
                        q_len as i32, hidden_size as i32, conv.group_size as i32, conv.kernel_size as i32, 0,
                    );
                }
                let mut dyn_bh = vec![0f32; conv.dyn_f32.len()];
                let mut out_bh = vec![0u16; out_bf16.len()];
                dyn_b.copy_to_host(&mut dyn_bh).map_err(|e| anyhow!("g3 chk: {e:?}"))?;
                out_b.copy_to_host(&mut out_bh).map_err(|e| anyhow!("g3 chk: {e:?}"))?;
                let bf = |x: u16| f32::from_bits((x as u32) << 16);
                let (mut md, mut mo, mut mref) = (0f32, 0f32, 0f32);
                for i in 0..n_dyn { md = md.max((dyn_a[i] - dyn_bh[i]).abs()); mref = mref.max(dyn_bh[i].abs()); }
                let mut neq = 0usize;
                for i in 0..n_out { let d = (bf(out_a[i]) - bf(out_bh[i])).abs(); mo = mo.max(d); if out_a[i] != out_bh[i] { neq += 1; } }
                eprintln!("[g3_check] conv_dyn q_len={q_len} dyn max|diff|={md:.3e} (max|ref| {mref:.3e}) out max|diff|={mo:.3e} out_bits_differ={neq}/{n_out}");
            }
            return Ok(());
        }
    }

    // dynamic = hidden_bf16 @ conv_proj^T  ->  [q_len, dyn_width] F32.
    // Shared by both paths below, and read again (phase 1) by conv_finish.
    let rc = unsafe {
        onednn::laiath_onednn_matmul_bf16_batched_bt_det(
            hidden_bf16.as_ptr(), conv_proj.as_ptr(), conv.dyn_f32.as_mut_ptr(),
            1, q_len as i32, hidden_size as i32, dyn_width as i32,
        )
    };
    if rc != 0 { bail!("conv kernel_projection matmul failed"); }

    if host_oracle {
        let mut dyn_host = vec![0f32; q_len * dyn_width];
        conv.dyn_f32.copy_to_host(&mut dyn_host).map_err(|e| anyhow!("conv dyn d2h: {e:?}"))?;

        // hidden_bf16 -> f32: plain bit-widen on the host (lossless — BF16
        // IS the top 16 bits of an F32).
        let mut hidden_bf16_raw = vec![0u16; q_len * hidden_size];
        hidden_bf16.copy_to_host(&mut hidden_bf16_raw).map_err(|e| anyhow!("conv hidden d2h: {e:?}"))?;
        let hidden_f32: Vec<f32> = hidden_bf16_raw.iter()
            .map(|&b| f32::from_bits((b as u32) << 16))
            .collect();

        let mut base_host = vec![0f32; 2 * conv.kernel_size * hidden_size];
        base.copy_to_host(&mut base_host).map_err(|e| anyhow!("conv base d2h: {e:?}"))?;
        let prepare_base = &base_host[0..conv.kernel_size * hidden_size];

        let conv_out = grouped_dynamic_convolve(
            &hidden_f32, &dyn_host, 0, prepare_base,
            q_len, hidden_size, conv.group_size, conv.kernel_size,
        );

        // Cast via the existing f32->bf16 kernel (same rounding the device
        // conv kernel reuses), through a throwaway staging buffer since
        // `stage_f32` no longer lives in `ConvScratch` on the fast path.
        let stage = gpu.alloc::<f32>(q_len * hidden_size)
            .map_err(|e| anyhow!("conv host oracle stage alloc: {e:?}"))?;
        stage.copy_from_host(&conv_out).map_err(|e| anyhow!("conv stage h2d: {e:?}"))?;
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                stage.as_ptr(), out_bf16.as_mut_ptr(),
                (q_len * hidden_size) as i32,
            )
        };
        if rc != 0 { bail!("conv prepare host-oracle f32_to_bf16 failed"); }
    } else {
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_bf16(
                hidden_bf16.as_ptr() as *const core::ffi::c_void,
                conv.dyn_f32.as_ptr(), base.as_ptr(),
                out_bf16.as_mut_ptr() as *mut core::ffi::c_void,
                q_len as i32, hidden_size as i32, conv.group_size as i32, conv.kernel_size as i32,
                0,
            )
        };
        if rc != 0 { bail!("conv prepare device kernel failed"); }
    }

    Ok(())
}

/// ADR-010 §2.2 conv "finish" half: compute phase 1 of the conv over
/// `sub_out` (the o_proj/down_proj output) into `fin_out` — a buffer
/// DISTINCT from `sub_out` for the same aliasing reason as `conv_prepare`.
/// Reads `conv.dyn_f32`'s phase-1 half, still device-resident from the
/// matching `conv_prepare` call earlier in this layer.
///
/// `host_oracle=true` mirrors `conv_prepare`'s oracle path.
#[cfg(feature = "sycl")]
fn conv_finish(
    conv: &ConvScratch,
    base: &DeviceBuffer<f32>,
    sub_out: &DeviceBuffer<f32>,
    fin_out: &DeviceBuffer<f32>,
    q_len: usize,
    hidden_size: usize,
    host_oracle: bool,
) -> Result<()> {
    use laiath_kernels::elementwise;

    if host_oracle {
        let mut sub_host = vec![0f32; q_len * hidden_size];
        sub_out.copy_to_host(&mut sub_host).map_err(|e| anyhow!("conv finish d2h: {e:?}"))?;

        let mut base_host = vec![0f32; 2 * conv.kernel_size * hidden_size];
        base.copy_to_host(&mut base_host).map_err(|e| anyhow!("conv base d2h: {e:?}"))?;
        let finish_base = &base_host[conv.kernel_size * hidden_size..2 * conv.kernel_size * hidden_size];

        let groups = hidden_size / conv.group_size;
        let dyn_width = 2 * conv.kernel_size * groups;
        let mut dyn_host = vec![0f32; q_len * dyn_width];
        conv.dyn_f32.copy_to_host(&mut dyn_host).map_err(|e| anyhow!("conv dyn d2h (finish): {e:?}"))?;

        let out = grouped_dynamic_convolve(
            &sub_host, &dyn_host, 1, finish_base,
            q_len, hidden_size, conv.group_size, conv.kernel_size,
        );

        fin_out.copy_from_host(&out).map_err(|e| anyhow!("conv finish h2d: {e:?}"))?;
    } else {
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_f32(
                sub_out.as_ptr(), conv.dyn_f32.as_ptr(), base.as_ptr(), fin_out.as_mut_ptr(),
                q_len as i32, hidden_size as i32, conv.group_size as i32, conv.kernel_size as i32,
                1,
            )
        };
        if rc != 0 { bail!("conv finish device kernel failed"); }
    }

    Ok(())
}

/// ADR-018 real-batching sibling of `conv_prepare`, used ONLY by
/// `dflash_forward_batched`. Splits the two sub-steps `conv_prepare`
/// couples: the `kernel_projection` GEMM is row-generic and batches over
/// ALL `n * q_len` rows in ONE dispatch (into `conv.dyn_f32`'s pooled,
/// per-slot-contiguous region — safe because `q_len == round.max_q_len` is
/// enforced by the caller, so slot regions abut with no gap); the CAUSAL
/// convolution device kernel is NOT row-generic (it reads `h[t-offset]`)
/// and MUST stay a `for i in 0..n` loop, one session's `q_len` rows at a
/// time, each addressing its own slot region of `conv.dyn_f32`/
/// `hidden_bf16`/`out_bf16`. No host-oracle arm (see
/// `dflash_forward_batched`'s guard, which refuses `LAIATH_DFLASH2_HOST_CONV=1`
/// before this is ever called).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn conv_prepare_batched(
    conv: &ConvScratch,
    conv_proj: &DeviceBuffer<u16>,
    base: &DeviceBuffer<f32>,
    hidden_bf16: &DeviceBuffer<u16>,
    out_bf16: &DeviceBuffer<u16>,
    n: usize,
    q_len: usize,
    hidden_size: usize,
) -> Result<()> {
    use laiath_kernels::{elementwise, onednn};

    let groups = hidden_size / conv.group_size;
    let dyn_width = 2 * conv.kernel_size * groups;
    let m_total = n * q_len;

    let rc = unsafe {
        onednn::laiath_onednn_matmul_bf16_batched_bt_det(
            hidden_bf16.as_ptr(), conv_proj.as_ptr(), conv.dyn_f32.as_mut_ptr(),
            1, m_total as i32, hidden_size as i32, dyn_width as i32,
        )
    };
    if rc != 0 { bail!("conv_prepare_batched kernel_projection matmul failed"); }

    for i in 0..n {
        let row_off = i * q_len;
        let dyn_off = (row_off * dyn_width) as isize;
        let h_off = (row_off * hidden_size) as isize;
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_bf16(
                hidden_bf16.as_ptr().offset(h_off) as *const core::ffi::c_void,
                conv.dyn_f32.as_ptr().offset(dyn_off), base.as_ptr(),
                out_bf16.as_mut_ptr().offset(h_off) as *mut core::ffi::c_void,
                q_len as i32, hidden_size as i32, conv.group_size as i32, conv.kernel_size as i32,
                0,
            )
        };
        if rc != 0 { bail!("conv_prepare_batched session {i} device kernel failed"); }
    }
    Ok(())
}

/// ADR-018 real-batching sibling of `conv_finish`, used ONLY by
/// `dflash_forward_batched`. The causal convolution device kernel stays a
/// per-session loop (same reasoning as `conv_prepare_batched`'s doc);
/// unlike `conv_prepare_batched` there is no batchable GEMM half here —
/// `conv_finish` is entirely the causal-conv read of `conv.dyn_f32`'s
/// phase-1 half (already populated, per-slot, by the matching
/// `conv_prepare_batched` call earlier in this layer).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn conv_finish_batched(
    conv: &ConvScratch,
    base: &DeviceBuffer<f32>,
    sub_out: &DeviceBuffer<f32>,
    fin_out: &DeviceBuffer<f32>,
    n: usize,
    q_len: usize,
    hidden_size: usize,
) -> Result<()> {
    use laiath_kernels::elementwise;

    let groups = hidden_size / conv.group_size;
    let dyn_width = 2 * conv.kernel_size * groups;

    for i in 0..n {
        let row_off = i * q_len;
        let dyn_off = (row_off * dyn_width) as isize;
        let h_off = (row_off * hidden_size) as isize;
        let rc = unsafe {
            elementwise::laiath_dflash2_grouped_dyn_conv_f32(
                sub_out.as_ptr().offset(h_off), conv.dyn_f32.as_ptr().offset(dyn_off), base.as_ptr(),
                fin_out.as_mut_ptr().offset(h_off),
                q_len as i32, hidden_size as i32, conv.group_size as i32, conv.kernel_size as i32,
                1,
            )
        };
        if rc != 0 { bail!("conv_finish_batched session {i} device kernel failed"); }
    }
    Ok(())
}

#[cfg(all(test, feature = "sycl"))]
mod conv_tests {
    use super::grouped_dynamic_convolve;

    /// Hand-computed, independent check of `grouped_dynamic_convolve`
    /// against ADR-009 A16's formula (mirrors
    /// `verify_dflash2_conv_selector_numpy.py::grouped_dynamic_convolve_np`),
    /// using small synthetic values with no GPU / model weights involved.
    ///
    /// `t=2, hidden_size=4, group_size=2 (groups=2), kernel_size=2`, phase 0
    /// only (phase 1 left zero and unused).
    #[test]
    fn matches_hand_computed_a16_formula() {
        let hidden: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        // dynamic_full: [t, 2*kernel_size*groups=8], phase-major
        // (phase 0 = first 4 of each row: [offset0_g0, offset0_g1, offset1_g0, offset1_g1]).
        let dynamic_full: Vec<f32> = vec![
            0.1, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0, // t=0
            0.5, 0.6, 0.7, 0.8, 0.0, 0.0, 0.0, 0.0, // t=1
        ];

        // base, phase 0 slice: [kernel_size=2, hidden_size=4].
        let base0: Vec<f32> = vec![
            1.0, 1.0, 1.0, 1.0, // offset 0
            2.0, 2.0, 2.0, 2.0, // offset 1
        ];

        let out = grouped_dynamic_convolve(&hidden, &dynamic_full, 0, &base0, 2, 4, 2, 2);

        // t=0: offset 1 is causally zeroed (t-1 < 0).
        //   c0: (1+0.1)*1=1.1  c1: (1+0.1)*2=2.2  c2: (1+0.2)*3=3.6  c3: (1+0.2)*4=4.8
        // t=1: both offsets contribute.
        //   c0: (1+0.5)*5 + (2+0.7)*1 = 7.5+2.7=10.2
        //   c1: (1+0.5)*6 + (2+0.7)*2 = 9.0+5.4=14.4
        //   c2: (1+0.6)*7 + (2+0.8)*3 = 11.2+8.4=19.6
        //   c3: (1+0.6)*8 + (2+0.8)*4 = 12.8+11.2=24.0
        let expected: Vec<f32> = vec![1.1, 2.2, 3.6, 4.8, 10.2, 14.4, 19.6, 24.0];

        for (i, (got, want)) in out.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "index {i}: got {got}, want {want}"
            );
        }
    }
}

/// Above this M, a Q4_K/Q6_K SOA projection goes to the oneDNN dense-GEMM arm
/// instead of the m-batched SOA GEMV. 64 is the same threshold the target
/// model's own prefill dispatcher uses (`utils.rs::quant_matvec_batched_soa_kq`,
/// "M > 64 oneDNN prefill-GEMM arm"): below it the SOA GEMV reads the weight
/// once and is at the DRAM roofline, above it the GEMV goes ALU-bound while
/// oneDNN's batched compute amortizes its full-weight bf16 dequant staging.
#[cfg(feature = "sycl")]
const PROJ_ONEDNN_M_THRESHOLD: usize = 64;

/// Rows per SOA GEMV dispatch below `PROJ_ONEDNN_M_THRESHOLD`, chunked by the
/// caller exactly as the target's own verify path does with
/// `MAX_M_PER_DISPATCH`.
///
/// 15, not the dispatcher's nominal 32 ceiling: the Q4_K/Q5_K SOA `_bf16in_m`
/// kernels hard-cap at m<=15 (they have no DPAS arm), and
/// `quant_matvec_bf16in_kq_m` serves m in (15,32] by recursively halving into
/// <=15-row sub-calls. Each of those sub-calls re-reads the ENTIRE weight from
/// DRAM, so asking for 32 buys nothing and costs launches: m=32 becomes
/// 32->16+16->8+8,8+8 = 4 weight reads, where chunking at 15 needs 3. Staying
/// at 15 keeps one dispatch == one weight read, with no hidden recursion.
/// DFlash2's dominant M (q_len=8, and small `new_rows` on warm rounds) is a
/// single dispatch either way.
/// ADR-018 real-batching: raised from 15 to 32 so a co-batched draft group
/// at the DFlash2 production shape (`n_slots <= dflash2_verify_cobatch_width
/// <= 4` sessions x `q_len = width <= 8`, e.g. 4x8=32) stays ONE logical
/// dispatch instead of recursing into 15-row sub-calls (same self-splitting
/// convention `verify.rs`'s multi-M K-quant/Q8_0/Q6_K helpers already use at
/// M<=32 — see `verify.rs:417-430`). Single-session M (<=8, DSpark/DFlash1's
/// `PROJ_ONEDNN_M_THRESHOLD`-bounded regime) is unaffected: it never
/// exceeded 15 to begin with, so this raise is a no-op for every
/// pre-batching caller.
#[cfg(feature = "sycl")]
const PROJ_SOA_MAX_M_PER_DISPATCH: usize = 32;

/// Dispatch one draft projection `c[m, n_out] = a[m, k] @ w[n_out, k]^T`,
/// for either a BF16-resident or a Q4_K/Q6_K SOA-resident weight (ADR-011).
///
/// - `Bf16` — the pre-ADR-011 generic oneDNN BF16 GEMM, untouched. This is the
///   only arm DFlash1/DSpark ever take, so their numerics are bit-identical.
/// - `Quant`, `m <= 64` — the m-batched SOA GEMV (`quant_matvec_bf16in_kq_m`),
///   chunked at `PROJ_SOA_MAX_M_PER_DISPATCH` rows/dispatch. Phase A's five
///   fixed-M=8 tensors always land here in a single dispatch, unchanged from
///   Phase A.
/// - `Quant`, `m > 64` — the oneDNN dense-GEMM arm the target model's own
///   prefill path already uses for these same dtypes
///   (`laiath_onednn_prefill_dense_q4_k`/`_q6_k`, bf16-in/f32-out). This is
///   what makes Phase B's unbounded-M tensors (k_proj/v_proj on the ctx side,
///   `fc`) viable without a new kernel: `new_rows = ctx_len - valid` is the
///   full prompt on a cold request and only the accepted-token count
///   thereafter, so M here is bimodal and each mode gets its right kernel.
/// df2-drafter: `LAIATH_DF2_GEMV_DP=1` routes the drafter's m <= 8 Q4_K / Q6_K projections (and the gate/up pair +
/// SwiGLU) to the XMX exact-operand kernels in `dgpu_esimd_df2_draft_gemv_dp.cpp` (bf16 rows as the DPAS A
/// operand, the raw quant code as an exact bf16 B operand, f32 accumulate, fixed-order K reduce: R2R bit-exact and
/// row r independent of the other rows). Default off. Any rc != 0 falls back to the FMA kernels.
/// Serving A/B (card 1, PROF0): w5/w3 -0.2..-0.5 ms/round with accept held; df2ad prose -4% tok/s in the one
/// completed pair and one unexplained mid-request stall with the flag on, so it stays opt-in (`=1`).
#[cfg(feature = "sycl")]
pub(super) fn df2_gemv_dp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_DF2_GEMV_DP").ok().as_deref() == Some("1"))
}

/// One SOA Q4_K / Q6_K projection on the dp kernel; `None` when not applicable (caller runs the FMA path).
#[cfg(feature = "sycl")]
fn run_proj_dp(a: *const u16, w: &DFlashProjWeight, c: *mut f32, m: usize, k: usize, n_out: usize) -> Option<i32> {
    use crate::model::weights::KQuantSoa;
    if !df2_gemv_dp_enabled() || m == 0 || m > 8 { return None; }
    let (dtype, soa) = match w { DFlashProjWeight::Quant { dtype, soa: Some(soa), .. } => (*dtype, soa), _ => return None };
    let (n, kk, mm) = (n_out as i32, k as i32, m as i32);
    let rc = match soa {
        KQuantSoa::Q4K { d, dmin, scales, qs } if dtype == 12 => unsafe {
            laiath_kernels::dequant::df2_dp::q4k(d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(), a, c, n, kk, mm)
        },
        KQuantSoa::Q6K { ql, qh, scales, d } if dtype == 14 => unsafe {
            laiath_kernels::dequant::df2_dp::q6k(ql.as_ptr(), qh.as_ptr(), scales.as_ptr() as *const u8, d.as_ptr(), a, c, n, kk, mm)
        },
        _ => return None,
    };
    if rc == 0 { Some(0) } else { None }
}

/// q4m_dec G4 (`LAIATH_G4_QKV_JT=1`, default off): the per-layer q projection and the k/v pair run as ONE job-table
/// DP launch (same input), bit-identical to the two launches.
pub(crate) fn g4_qkv_jt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G4_QKV_JT").is_ok_and(|v| v == "1"))
}
/// q4m_dec G4 (`LAIATH_G4_INGEST_BATCH=1`, default off): the ctx ingest's per-layer k/v projection, k_norm and
/// rope/cache stores run for all draft layers in one launch each (3 launches instead of 3 x n_layers), bit-identical.
pub(crate) fn g4_ingest_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G4_INGEST_BATCH").is_ok_and(|v| v == "1"))
}

/// DP job-table operand of one SOA projection `[n_out, k]`: (is_q6k, pointers). `None` when not SOA Q4_K / Q6_K.
#[cfg(feature = "sycl")]
fn g4_jt_mat(w: &DFlashProjWeight, n_out: usize, k: usize) -> Option<(i32, [*const u8; 4])> {
    use crate::model::weights::KQuantSoa;
    match w {
        DFlashProjWeight::Quant { dtype: 12, soa: Some(KQuantSoa::Q4K { d, dmin, scales, qs }), nrows, ncols, .. }
            if *nrows == n_out && *ncols == k =>
            Some((0, [d.as_ptr() as *const u8, dmin.as_ptr() as *const u8, scales.as_ptr() as *const u8, qs.as_ptr() as *const u8])),
        DFlashProjWeight::Quant { dtype: 14, soa: Some(KQuantSoa::Q6K { ql, qh, scales, d }), nrows, ncols, .. }
            if *nrows == n_out && *ncols == k =>
            Some((1, [ql.as_ptr() as *const u8, qh.as_ptr() as *const u8, scales.as_ptr() as *const u8, d.as_ptr() as *const u8])),
        _ => None,
    }
}

/// Job of a k/v-style pair that `run_proj_pair_quant` would run on the DP pair kernel (a Q4_K, b Q4_K or Q6_K).
#[cfg(feature = "sycl")]
fn g4_jt_pair(wa: &DFlashProjWeight, wb: &DFlashProjWeight, ca: *mut f32, cb: *mut f32, n_out: usize, k: usize)
    -> Option<laiath_kernels::dequant::df2_dp::JtJob> {
    let (a6, a) = g4_jt_mat(wa, n_out, k)?;
    let (b6, b) = g4_jt_mat(wb, n_out, k)?;
    if a6 != 0 { return None; }
    Some(laiath_kernels::dequant::df2_dp::JtJob { kind: 0, a_is6: 0, b_is6: b6, n: n_out as i32, a, b, oa: ca, ob: cb })
}

/// Job of a single projection that `run_proj_quant` would run on the DP kernel (Q4_K or Q6_K).
#[cfg(feature = "sycl")]
fn g4_jt_single(w: &DFlashProjWeight, c: *mut f32, n_out: usize, k: usize) -> Option<laiath_kernels::dequant::df2_dp::JtJob> {
    let (a6, a) = g4_jt_mat(w, n_out, k)?;
    Some(laiath_kernels::dequant::df2_dp::JtJob { kind: 1, a_is6: a6, b_is6: 0, n: n_out as i32, a, b: [std::ptr::null(); 4], oa: c, ob: std::ptr::null_mut() })
}

/// Runs the jobs (all sharing `a` [m x k] bf16) in one launch; false when not applicable (caller runs the old path).
#[cfg(feature = "sycl")]
fn g4_jt_run(jobs: &[laiath_kernels::dequant::df2_dp::JtJob], a: *const u16, m: usize, k: usize) -> bool {
    if !df2_gemv_dp_enabled() || m == 0 || m > 8 || m > PROJ_ONEDNN_M_THRESHOLD || jobs.is_empty()
        || jobs.len() > laiath_kernels::dequant::df2_dp::JT_MAX { return false; }
    unsafe { laiath_kernels::dequant::df2_dp::jt(jobs, a, k as i32, m as i32) == 0 }
}

/// gate / up SOA Q4_K pair + SwiGLU -> bf16 on the dp kernel; false when not applicable.
#[cfg(feature = "sycl")]
pub(super) fn run_gate_up_swiglu_dp(
    a: *const u16, wg: &DFlashProjWeight, wu: &DFlashProjWeight, out_bf16: *mut u16, m: usize, k: usize, n_out: usize,
) -> bool {
    use crate::model::weights::KQuantSoa;
    if !df2_gemv_dp_enabled() || m == 0 || m > 8 { return false; }
    match (wg, wu) {
        (
            DFlashProjWeight::Quant { dtype: 12, soa: Some(KQuantSoa::Q4K { d: gd, dmin: gm, scales: gs, qs: gq }), nrows: ng, ncols: kg, .. },
            DFlashProjWeight::Quant { dtype: 12, soa: Some(KQuantSoa::Q4K { d: ud, dmin: um, scales: us, qs: uq }), nrows: nu, ncols: ku, .. },
        ) if *ng == n_out && *nu == n_out && *kg == k && *ku == k => unsafe {
            laiath_kernels::dequant::df2_dp::q4k_swiglu(
                gd.as_ptr(), gm.as_ptr(), gs.as_ptr(), gq.as_ptr(), ud.as_ptr(), um.as_ptr(), us.as_ptr(), uq.as_ptr(),
                a, out_bf16, n_out as i32, k as i32, m as i32,
            ) == 0
        },
        _ => false,
    }
}

#[cfg(feature = "sycl")]
pub(super) fn run_proj_quant(
    a: *const u16,
    w: &DFlashProjWeight,
    c: *mut f32,
    m: usize, k: usize, n_out: usize,
    name: &str,
) -> Result<()> {
    use laiath_kernels::onednn;
    use crate::model::weights::KQuantSoa;

    match w {
        DFlashProjWeight::Bf16(buf) => {
            let rc = unsafe {
                onednn::laiath_onednn_matmul_bf16_batched_bt(
                    a, buf.as_ptr(), c,
                    1, m as i32, k as i32, n_out as i32,
                )
            };
            if rc != 0 { bail!("{name} failed"); }
        }
        DFlashProjWeight::Quant { dtype, soa, .. } if m > PROJ_ONEDNN_M_THRESHOLD => {
            let rc = match soa {
                Some(KQuantSoa::Q4K { d, dmin, scales, qs }) if *dtype == 12 => unsafe {
                    onednn::laiath_onednn_prefill_dense_q4_k(
                        d.as_ptr() as *const u16, dmin.as_ptr() as *const u16,
                        scales.as_ptr(), qs.as_ptr(),
                        a, c, m as i32, n_out as i32, k as i32,
                    )
                },
                Some(KQuantSoa::Q6K { ql, qh, scales, d }) if *dtype == 14 => unsafe {
                    onednn::laiath_onednn_prefill_dense_q6_k(
                        ql.as_ptr(), qh.as_ptr(),
                        scales.as_ptr() as *const i8, d.as_ptr() as *const u16,
                        a, c, m as i32, n_out as i32, k as i32, 0,
                    )
                },
                _ => bail!("{name} (quant, m={m}) unsupported dtype {dtype} for the large-M arm"),
            };
            if rc != 0 { bail!("{name} (quant large-M, m={m}) failed (rc={rc})"); }
            // Tier site: oneDNN dense K-quant arm taken (dtype is 12 or 14 here).
            crate::model::kernels::kernel_tier_once(
                "df2_draft_gemm", if *dtype == 12 { "q4_k" } else { "q6_k" }, "fast",
            );
        }
        DFlashProjWeight::Quant { .. } if run_proj_dp(a, w, c, m, k, n_out).is_some() => {
            crate::model::kernels::kernel_tier_once("df2_draft_gemm", "kq_dp", "fast");
        }
        DFlashProjWeight::Quant { dtype, soa, .. } => {
            // Tier site: SOA GEMV arm (fast) when SOA-resident, else the generic
            // path in `quant_matvec_bf16in_kq_m` (fallback).
            crate::model::kernels::kernel_tier_once(
                "df2_draft_gemm",
                match *dtype { 12 => "q4_k", 13 => "q5_k", 14 => "q6_k", _ => "other" },
                if soa.is_some() { "fast" } else { "fallback" },
            );
            let mut row = 0usize;
            while row < m {
                let chunk = (m - row).min(PROJ_SOA_MAX_M_PER_DISPATCH);
                let rc = unsafe {
                    crate::model::utils::quant_matvec_bf16in_kq_m(
                        *dtype, soa,
                        a.add(row * k), c.add(row * n_out),
                        n_out as i32, k as i32, chunk as i32,
                    )
                };
                if rc != 0 { bail!("{name} (quant, m={m} chunk={chunk}) failed (rc={rc})"); }
                row += chunk;
            }
        }
    }
    Ok(())
}

/// ADR-014 P1: fused sibling of `run_proj_quant` for a pair of same-shape
/// SOA-resident projections that share one input activation (k_ctx/v_ctx,
/// k_noise/v_noise, gate/up_proj) — one launch computes both via
/// `quant_matvec_bf16in_kv_fused_m` instead of two independent
/// `run_proj_quant` calls, halving launch/dispatch overhead for these pairs.
///
/// Only attempts the fused path in the SOA-GEMV regime (`m <=
/// PROJ_ONEDNN_M_THRESHOLD`, both weights `Quant`+SOA-resident, matching
/// `[n_out, k]` shapes) — mirrors `run_proj_quant`'s own large-M gate.
/// Falls back to two independent `run_proj_quant` calls, per-chunk, on any
/// shape/dtype mismatch, the `Bf16` arm, `m > 64`, or a non-zero fused rc
/// (e.g. an unsupported dtype pair or `m` outside the fused kernel's
/// `[2,32]` range) — never silently wrong output, never a panic.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_proj_pair_quant(
    a: *const u16,
    wa: &DFlashProjWeight, wb: &DFlashProjWeight,
    ca: *mut f32, cb: *mut f32,
    m: usize, k: usize, n_out: usize,
    name_a: &str, name_b: &str,
) -> Result<()> {
    let fusable = m <= PROJ_ONEDNN_M_THRESHOLD
        && matches!(
            (wa, wb),
            (
                DFlashProjWeight::Quant { nrows: nra, ncols: nca, soa: Some(_), .. },
                DFlashProjWeight::Quant { nrows: nrb, ncols: ncb, soa: Some(_), .. },
            ) if *nra == n_out && *nca == k && *nrb == n_out && *ncb == k
        );

    if fusable && df2_gemv_dp_enabled() && m <= 8 {
        use crate::model::weights::KQuantSoa;
        let (n, kk, mm) = (n_out as i32, k as i32, m as i32);
        let rc = match (wa, wb) {
            (
                DFlashProjWeight::Quant { dtype: 12, soa: Some(KQuantSoa::Q4K { d: ad, dmin: am, scales: asc, qs: aq }), .. },
                DFlashProjWeight::Quant { dtype: 12, soa: Some(KQuantSoa::Q4K { d: bd, dmin: bm, scales: bsc, qs: bq }), .. },
            ) => unsafe {
                laiath_kernels::dequant::df2_dp::q4k_pair(
                    ad.as_ptr(), am.as_ptr(), asc.as_ptr(), aq.as_ptr(), bd.as_ptr(), bm.as_ptr(), bsc.as_ptr(), bq.as_ptr(),
                    a, ca, cb, n, kk, mm,
                )
            },
            (
                DFlashProjWeight::Quant { dtype: 12, soa: Some(KQuantSoa::Q4K { d: ad, dmin: am, scales: asc, qs: aq }), .. },
                DFlashProjWeight::Quant { dtype: 14, soa: Some(KQuantSoa::Q6K { ql, qh, scales: bsc, d: bd }), .. },
            ) => unsafe {
                laiath_kernels::dequant::df2_dp::q4k_q6k_pair(
                    ad.as_ptr(), am.as_ptr(), asc.as_ptr(), aq.as_ptr(), ql.as_ptr(), qh.as_ptr(), bsc.as_ptr() as *const u8, bd.as_ptr(),
                    a, ca, cb, n, kk, mm,
                )
            },
            _ => -1,
        };
        if rc == 0 { return Ok(()); }
    }
    if fusable {
        if let (
            DFlashProjWeight::Quant { dtype: da, soa: soa_a, .. },
            DFlashProjWeight::Quant { dtype: db, soa: soa_b, .. },
        ) = (wa, wb) {
            let mut row = 0usize;
            while row < m {
                let chunk = (m - row).min(PROJ_SOA_MAX_M_PER_DISPATCH);
                let rc = unsafe {
                    crate::model::utils::quant_matvec_bf16in_kv_fused_m(
                        *da, soa_a, *db, soa_b,
                        a.add(row * k),
                        ca.add(row * n_out), cb.add(row * n_out),
                        n_out as i32, k as i32, chunk as i32,
                    )
                };
                if rc == 0 {
                    row += chunk;
                    continue;
                }
                // Fused kernel declined/failed for this chunk (dtype combo
                // not covered, m outside [2,32], or a runtime rc) -- fall
                // back to two independent SOA GEMV calls for just this
                // chunk. `run_proj_quant` either fully succeeds or bails,
                // so this never produces a partial write.
                run_proj_quant(
                    unsafe { a.add(row * k) }, wa, unsafe { ca.add(row * n_out) }, chunk, k, n_out, name_a,
                )?;
                run_proj_quant(
                    unsafe { a.add(row * k) }, wb, unsafe { cb.add(row * n_out) }, chunk, k, n_out, name_b,
                )?;
                row += chunk;
            }
            return Ok(());
        }
    }

    run_proj_quant(a, wa, ca, m, k, n_out, name_a)?;
    run_proj_quant(a, wb, cb, m, k, n_out, name_b)?;
    Ok(())
}

/// Muse-Glimmer drafter route (`DFlashRoundScratch::mg_draft_q4k`) for the projections `c_i[m, n_i] = a[m, k] @
/// w_i[n_i, k]^T` of one input `a`, in the order given. A weight whose shared route is the wide fp16-DPAS Q4_K entry
/// (`utils::q4k_wide_dpas_route`: Q4_K SOA, m in (15, 32]) runs the muse-only entry
/// `laiath_muse_glimmer_draft_q4k_m16_lgrf` instead (m <= 16, the five drafter shapes), reading one packed copy of `a`
/// made once for all such weights. A weight the entry declines (rc != 0, nothing launched) and every other weight run
/// `run_proj_quant`, which is also what `run_proj_pair_quant` runs for these weights (its fused K/V kernel declines
/// wherever the reference takes the DPAS entry). The muse entry's rows are within f32 rounding of the shared entry and
/// byte-identical across runs; with the flag off nothing here runs.
#[cfg(feature = "sycl")]
fn run_proj_mg_q4k(
    pk: Option<&DeviceBuffer<u16>>,
    a: *const u16,
    outs: &[(&DFlashProjWeight, *mut f32, usize, &str)],
    m: usize, k: usize,
) -> Result<()> {
    use crate::model::weights::KQuantSoa;
    let fast = |w: &DFlashProjWeight, n_out: usize| -> bool {
        matches!(
            w,
            DFlashProjWeight::Quant { dtype: 12, nrows, ncols, soa: Some(KQuantSoa::Q4K { .. }), .. }
                if *nrows == n_out && *ncols == k
        ) && m <= 16
            && crate::model::utils::q4k_wide_dpas_route(n_out as i32, k as i32, m as i32)
    };
    let mut packed: *const u16 = std::ptr::null();
    if let Some(buf) = pk {
        if buf.len() >= 16 * k && outs.iter().any(|&(w, _, n, _)| fast(w, n)) {
            let rc = unsafe {
                laiath_kernels::dequant::laiath_muse_glimmer_draft_q4k_m16_pack_lgrf(
                    a, buf.as_mut_ptr(), k as i32, m as i32,
                )
            };
            if rc == 0 {
                packed = buf.as_ptr();
            }
        }
    }
    for &(w, c, n_out, name) in outs {
        if fast(w, n_out) {
            if let DFlashProjWeight::Quant { soa: Some(KQuantSoa::Q4K { d, dmin, scales, qs }), .. } = w {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_draft_q4k_m16_lgrf(
                        d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                        a, packed, c, n_out as i32, k as i32, m as i32,
                    )
                };
                if rc == 0 {
                    crate::model::kernels::kernel_tier_once("df2_draft_gemm", "q4_k_mg_m16", "fast");
                    continue;
                }
            }
        }
        run_proj_quant(a, w, c, m, k, n_out, name)?;
    }
    Ok(())
}

/// `run_proj_quant` over the sessions' row blocks of `rows[i]` rows each (rows contiguous, session-major), one
/// call per session at the solo forward's own call shape (`m = rows[i] = q_len`). The batched draft forward must
/// compute the solo function per row (rule 9, `draft_batched_matches_solo`): one call over `sum(rows)` rows through
/// `run_proj_quant` takes the wide m > 15 fp16 DPAS arm of `quant_matvec_bf16in_kq_m` (utils.rs, m in (15, 32]) or
/// the oneDNN arm (m > 64), whose rows differ from the solo m = 8 route, and a 15-row chunk would end in a short
/// remainder chunk that changes the m <= 15 route (DPAS needs m >= 6) and splits a session.
/// This is the reference route of [`run_proj_quant_rows`] (and its fallback when the one-launch route declines).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn run_proj_quant_sessions(
    a: *const u16, w: &DFlashProjWeight, c: *mut f32,
    rows: &[usize], k: usize, n_out: usize, name: &str,
) -> Result<()> {
    let mut r0 = 0usize;
    for &r in rows {
        run_proj_quant(unsafe { a.add(r0 * k) }, w, unsafe { c.add(r0 * n_out) }, r, k, n_out, name)?;
        r0 += r;
    }
    Ok(())
}

/// Pair sibling of [`run_proj_quant_sessions`] (`run_proj_pair_quant` per session block, same reason).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn run_proj_pair_quant_sessions(
    a: *const u16, wa: &DFlashProjWeight, wb: &DFlashProjWeight, ca: *mut f32, cb: *mut f32,
    rows: &[usize], k: usize, n_out: usize, name_a: &str, name_b: &str,
) -> Result<()> {
    let mut r0 = 0usize;
    for &r in rows {
        run_proj_pair_quant(
            unsafe { a.add(r0 * k) }, wa, wb, unsafe { ca.add(r0 * n_out) }, unsafe { cb.add(r0 * n_out) },
            r, k, n_out, name_a, name_b,
        )?;
        r0 += r;
    }
    Ok(())
}

/// KR-P1 (S2/perf C2, PF-4): true when ONE launch of the grid-split
/// SOA kernel `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m` (Q4_K) / `..._q6_k_soa_bf16in_m` (Q6_K) over all
/// `sum(rows)` rows gives every row bit-equal to [`run_proj_quant_sessions`] / [`run_proj_pair_quant_sessions`].
/// Why that holds, and only here:
/// - the per-session route for a Q4_K SOA weight at 2 <= r <= 15 rows is that same kernel (`quant_matvec_bf16in_kq_m`
///   has no m <= 15 DPAS arm for Q4_K), or the fused K/V clones `..._q4_k_q4_k_soa_bf16in_kv_m` /
///   `..._q4_k_q6_k_soa_bf16in_kv_m` for a pair (copies of the per-(row, m) bodies, esimd_dequant_matvec.cpp "Fused
///   multi-M Q4_K K+V" / "Q4_K(K) + Q6_K(V)"); at r == 1 it is the seq=1 kernel (or its B70 `_batched_meta` port),
///   which the `_m` kernel equals bit for bit (q4k_multi_m_bitexact.rs, q4k_batched_meta_bit_identity.rs);
/// - a Q6_K weight qualifies only where its m >= 6 DPAS gate (utils.rs, `nrows >= 1024 && ncols <= 2048 &&
///   nrows % 8 == 0`) is false by shape, so the per-session route is the SOA `_m` kernel whatever the env;
/// - inside that kernel the m axis is only a grid dimension (M_SUB slices, one accumulator per row, the seq=1 block
///   order and reduction tree, esimd_dequant_matvec.cpp `submit_q4_k_soa_bf16in_m`), so a row's chain does not depend
///   on how many rows share the launch or where its session starts;
/// - a session block of r > 15 rows would take the wide DPAS arm per session (not this kernel), so any r > 15 declines;
///   Q8_0, Q5_K, a DPAS-shaped Q6_K and the Bf16 arm decline. `rows.len() < 2` declines (nothing to
///   share; for a pair the fused launch stays cheaper).
/// Existing entry considered: the per-session route itself; it needs no row-table parameter, because the rows are
/// already contiguous session-major and the kernel's per-row math is row-count invariant, so no kernel source changes.
#[cfg(feature = "sycl")]
fn proj_rows_one_launch_ok(w: &DFlashProjWeight, rows: &[usize], k: usize, n_out: usize) -> bool {
    use crate::model::weights::KQuantSoa;
    rows.len() >= 2
        && rows.iter().all(|&r| (1..=15).contains(&r))
        && match w {
            DFlashProjWeight::Quant { dtype: 12, nrows, ncols, soa: Some(KQuantSoa::Q4K { .. }), .. } => {
                *nrows == n_out && *ncols == k && k % 256 == 0
            }
            DFlashProjWeight::Quant { dtype: 14, nrows, ncols, soa: Some(KQuantSoa::Q6K { .. }), .. } => {
                *nrows == n_out && *ncols == k && k % 256 == 0
                    && !(n_out >= 1024 && k <= 2048 && n_out % 8 == 0)
            }
            _ => false,
        }
}

/// One launch of the grid-split Q4_K / Q6_K SOA kernel over `m_total` rows (caller checked
/// [`proj_rows_one_launch_ok`]).
#[cfg(feature = "sycl")]
fn run_proj_kq_one_launch(
    a: *const u16, w: &DFlashProjWeight, c: *mut f32, m_total: usize, k: usize, n_out: usize, name: &str,
) -> Result<()> {
    use crate::model::weights::KQuantSoa;
    let (rc, dt) = match w {
        DFlashProjWeight::Quant { soa: Some(KQuantSoa::Q4K { d, dmin, scales, qs }), .. } => (unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(),
                a, c, n_out as i32, k as i32, m_total as i32,
            )
        }, "q4_k"),
        DFlashProjWeight::Quant { soa: Some(KQuantSoa::Q6K { ql, qh, scales, d }), .. } => (unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                a, c, n_out as i32, k as i32, m_total as i32,
            )
        }, "q6_k"),
        _ => bail!("{name}: one-launch draft projection needs a Q4_K / Q6_K SOA weight"),
    };
    if rc != 0 { bail!("{name} (one-launch {dt}, m={m_total}) failed (rc={rc})"); }
    crate::model::kernels::kernel_tier_once("df2_draft_gemm", dt, "fast");
    Ok(())
}

/// KR-P1: the batched draft projection over all sessions' rows. One launch (drafter weight read once per round)
/// when [`proj_rows_one_launch_ok`] holds, else the per-session reference route. Rows bit-equal either way.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn run_proj_quant_rows(
    a: *const u16, w: &DFlashProjWeight, c: *mut f32,
    rows: &[usize], k: usize, n_out: usize, name: &str,
) -> Result<()> {
    if proj_rows_one_launch_ok(w, rows, k, n_out) {
        return run_proj_kq_one_launch(a, w, c, rows.iter().sum(), k, n_out, name);
    }
    run_proj_quant_sessions(a, w, c, rows, k, n_out, name)
}

/// Pair sibling of [`run_proj_quant_rows`]: two one-launch calls (one per weight) when both weights qualify,
/// else the per-session fused-pair reference route.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn run_proj_pair_quant_rows(
    a: *const u16, wa: &DFlashProjWeight, wb: &DFlashProjWeight, ca: *mut f32, cb: *mut f32,
    rows: &[usize], k: usize, n_out: usize, name_a: &str, name_b: &str,
) -> Result<()> {
    if proj_rows_one_launch_ok(wa, rows, k, n_out) && proj_rows_one_launch_ok(wb, rows, k, n_out) {
        let m_total: usize = rows.iter().sum();
        run_proj_kq_one_launch(a, wa, ca, m_total, k, n_out, name_a)?;
        return run_proj_kq_one_launch(a, wb, cb, m_total, k, n_out, name_b);
    }
    run_proj_pair_quant_sessions(a, wa, wb, ca, cb, rows, k, n_out, name_a, name_b)
}

// ---------------------------------------------------------------------------
// ADR-016 Change 1: `target_hidden_cat` dtype-polymorphic reference
// ---------------------------------------------------------------------------

/// `dflash_forward`'s `target_hidden_cat` input, either F32 (DSpark/DFlash1
/// — the pre-existing path, byte-identical) or BF16 (DFlash2, whose
/// `thc_gpu` is written directly in BF16 by `capture_tap_gpu`'s BF16 mode —
/// see `phase_state.rs::set_extract_layers_gpu_bf16`). The `From` impls
/// below let every existing call site keep passing a plain
/// `&DeviceBuffer<f32>` unchanged (auto-converts via `Into`).
#[cfg(feature = "sycl")]
pub enum ThcRef<'a> {
    F32(&'a DeviceBuffer<f32>),
    Bf16(&'a DeviceBuffer<u16>),
}

#[cfg(feature = "sycl")]
impl<'a> From<&'a DeviceBuffer<f32>> for ThcRef<'a> {
    fn from(b: &'a DeviceBuffer<f32>) -> Self { ThcRef::F32(b) }
}

#[cfg(feature = "sycl")]
impl<'a> From<&'a DeviceBuffer<u16>> for ThcRef<'a> {
    fn from(b: &'a DeviceBuffer<u16>) -> Self { ThcRef::Bf16(b) }
}

#[cfg(feature = "sycl")]
impl<'a> ThcRef<'a> {
    pub(super) fn len(&self) -> usize {
        match self {
            ThcRef::F32(b) => b.len(),
            ThcRef::Bf16(b) => b.len(),
        }
    }

    /// Pointer identity for the incremental-cache watermark guard — never
    /// dereferenced as a `u8`.
    pub(super) fn identity_ptr(&self) -> *const u8 {
        match self {
            ThcRef::F32(b) => b.as_ptr() as *const u8,
            ThcRef::Bf16(b) => b.as_ptr() as *const u8,
        }
    }
}

/// Explicit dims for `DFlashRoundScratch::alloc_impl_dims` (what `alloc_impl`
/// reads from a `DFlashWeights`). `conv = Some((kernel_size, group_size))`
/// only for a DFlash2 draft.
#[cfg(feature = "sycl")]
pub(super) struct DraftDims {
    pub(super) hidden_size: usize,
    pub(super) intermediate_size: usize,
    pub(super) n_heads: usize,
    pub(super) n_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) n_layers: usize,
    pub(super) n_extract: usize,
    pub(super) sliding_window: Option<usize>,
    pub(super) conv: Option<(usize, usize)>,
}

/// Per-layer borrow of the ctx-side projections `ingest_ctx_rows` reads.
#[cfg(feature = "sycl")]
pub(super) struct DraftCtxLayer<'a> {
    pub(super) k_proj: &'a DFlashProjWeight,
    pub(super) v_proj: &'a DFlashProjWeight,
    pub(super) k_norm: &'a DeviceBuffer<f32>,
}

/// Borrowed view of the draft fields the context ingest reads (plan Design 2,
/// C-FWD): fc, hidden_norm, per-layer k_proj / v_proj / k_norm and the dims.
/// Built by `DFlashWeights::ctx_view()` and `DSpineWeights::ctx_view()`;
/// `ingest_ctx_rows` / `ingest_ctx_view` take it so both drafts share one
/// ingest and one window rebase. The YaRN table is not here: it is a
/// `DFlashRoundScratch` field (`round.yarn`, `None` for DFlash2 / DSpine).
#[cfg(feature = "sycl")]
pub(crate) struct DraftCtxView<'a> {
    pub(super) fc: &'a DFlashProjWeight,
    pub(super) hidden_norm: &'a DeviceBuffer<f32>,
    pub(super) layers: Vec<DraftCtxLayer<'a>>,
    pub(super) hidden: usize,
    pub(super) n_kv: usize,
    pub(super) head_dim: usize,
    pub(super) rms_eps: f32,
    pub(super) rope_theta: f32,
    pub(super) rope_dim: usize,
    pub(super) sliding_window: Option<usize>,
    pub(super) n_extract: usize,
}

#[cfg(feature = "sycl")]
impl DFlashWeights {
    /// Borrowed ctx-ingest view (no arithmetic change vs reading `self` directly).
    pub(crate) fn ctx_view(&self) -> DraftCtxView<'_> {
        let cfg = &self.config;
        DraftCtxView {
            fc: &self.fc,
            hidden_norm: &self.hidden_norm,
            layers: self
                .layers
                .iter()
                .map(|l| DraftCtxLayer { k_proj: &l.k_proj, v_proj: &l.v_proj, k_norm: &l.k_norm })
                .collect(),
            hidden: cfg.hidden_size,
            n_kv: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta,
            rope_dim: cfg.rope_dim,
            sliding_window: cfg.sliding_window,
            n_extract: self.target_layer_ids.len(),
        }
    }
}

// ---------------------------------------------------------------------------
// ADR-016 Change 3: chunked ctx ingest (shared by `dflash_forward`'s
// internal ingest step and the standalone `dflash_ingest_ctx` entry point
// Change 5 uses to prime the persistent K/V cache interleaved with the
// target's own chunked prefill, BEFORE the round loop starts).
// ---------------------------------------------------------------------------

/// Process ctx rows `[valid, ctx_len)` in slabs of `scratch.chunk_t` rows:
/// for each slab, run the shared preamble (`fc` + `hidden_norm` + cast to
/// BF16) at LOCAL buffer offset 0, then for every draft layer run
/// `k_proj`/`v_proj` + `k_norm` + RoPE (also LOCAL offset 0, reused every
/// slab — `scratch.k_full_f32`/`v_full_f32` are sized `(chunk_t+max_q_len)`
/// rows, not `(max_ctx_len+max_q_len)`, see the struct doc) and append only
/// the still-window-relevant sub-range `[max(slab_start, cache_write_start),
/// slab_end)` into the persistent, rebased `k_ctx_cache`/`v_ctx_cache`
/// (ADR-016 Change 4 — `cache_dst_off` below is identical to the pre-
/// Change-3 formula; only the SOURCE side is now slab-local instead of
/// absolute, which is this task's required Change-3-into-Change-4 coupling
/// fix).
///
/// `target_hidden_cat`'s row `thc_row_base + r` must hold absolute ctx row
/// `thc_row_base + r` for every `r` this call reads — i.e. `thc_row_base` is
/// the absolute row that `target_hidden_cat`'s LOCAL row 0 represents.
/// Existing (pre-Change-5) callers keep `thc_row_base = 0` (an
/// absolute-addressed, `max_ctx_len`-or-more-sized buffer, unchanged
/// behavior). Change 5's windowed-`thc_gpu` caller passes `thc_row_base =
/// valid` (the ingest range's own start) since its `thc_gpu` only ever
/// holds the not-yet-ingested rows, freshly written at local row 0 each
/// priming/round cycle.
///
/// Chunking here is compute/buffer-size restructuring only — every op is
/// per-row independent (RMSNorm reduces over `hd` within a row; RoPE is
/// per-row; `run_proj_quant` reduces over K for a fixed row) — so slabbing
/// is *semantically* equivalent. It is **NOT bit-exact in general**, and
/// must not be documented as such (measured by `dflash_ingest_chunking_
/// matches_unchunked_dflash2` in `tests/dspark_oracle_forward_test.rs`).
/// **Root-caused by a `debug` pass, 2026-08-25, after the user correctly
/// challenged the original two-mechanisms-are-co-equal framing below as
/// unvalidated** — isolated at the GEMM output in f32, before any BF16
/// requantization:
///   1. a slab of `<= PROJ_ONEDNN_M_THRESHOLD` (64) rows — which the FINAL
///      slab of an ingest can easily be — drops out of the oneDNN dense
///      Q4_K/Q6_K arm into the SOA-GEMV arm, i.e. a different kernel. This
///      is the DOMINANT mechanism, measured at 1.66e-3 relative at the GEMM
///      output — confirmed spatially localized to exactly the small tail
///      slab's rows.
///   2. the GEMM `M` handed to `run_proj_quant` otherwise changes, which
///      changes BF16 accumulation order — measured at 0 to 3e-7 relative
///      (bit-exact for most `M`), i.e. ~5,400x SMALLER than mechanism 1 and
///      consistent with ordinary f32 reassociation over the K-reduction.
///      This was previously (incorrectly) presented as the primary cause;
///      it is not.
/// Both isolated numbers are far smaller than the 1e-2..4e-2 seen at the
/// final draft hidden state — the amplification is two serial BF16
/// requantization steps (K/V-cache write, MLP dequant) acting as
/// discontinuous maps on the perturbed rows, then 5 layers of network
/// amplification. Confirmed NOT a logic/race bug: bit-exact across 8 slabs
/// including a non-dividing boundary, divergence tracks `M` not boundary
/// position, a forced full-sync between every slab changed nothing, and
/// divergence originates inside the first slab itself (not a cross-slab
/// handoff).
///
/// **ADR-016 decision (2026-08-26): tail-slab rebalance, multi-slab
/// re-enabled.** Since mechanism 1 above is by far the dominant contributor
/// and is entirely a function of one slab landing at `<= PROJ_ONEDNN_M_
/// THRESHOLD` rows, this function now computes all slab boundaries over
/// `[valid, ctx_len)` up front and, if the naive final slab would be that
/// small AND there is more than one slab total, **redistributes rows
/// between the last two slabs evenly** instead of running the tiny tail as
/// its own slab. This keeps every slab's `M` far above the kernel-arm-flip
/// threshold (halving `chunk_t + remainder` leaves each half >>
/// `PROJ_ONEDNN_M_THRESHOLD` for any realistic `chunk_t`), eliminating
/// mechanism 1 while requiring no buffer resize: both resulting slabs stay
/// `<= chunk_t`, so they fit the existing `(chunk_t+max_q_len)`-sized
/// `tfused_f32`/`k_full_f32`/`v_full_f32` scratch and never collide with
/// the fixed `noise_local_off = chunk_t * n_kv * hd` offset `dflash_forward`
/// uses for this call's noise rows. (The ADR text also floated "merge the
/// tail into the previous slab, becoming up to `chunk_t +
/// PROJ_ONEDNN_M_THRESHOLD` rows" — that alternative was NOT taken: a merged
/// slab of up to `chunk_t + 64` rows would overrun the ingest region of
/// `k_full_f32`/`v_full_f32`/`tfused_*` and collide with the noise segment
/// at `noise_local_off`, since those buffers and that offset are sized/fixed
/// at exactly `chunk_t`. The even-split alternative avoids this without
/// touching buffer allocation or `noise_local_off`.) A single slab (either
/// because `ctx_len - valid <= chunk_t`, or because it's naturally `<=
/// PROJ_ONEDNN_M_THRESHOLD` by construction) is left alone in both cases —
/// there's no "previous slab" to redistribute with, and the dominant
/// mechanism only matters when a slab *boundary* artificially creates a
/// too-small slab that wouldn't otherwise exist. Only mechanism 2's ~3e-7
/// residue remains reachable; the acceptance bar for multi-slab is
/// therefore an accept-rate guard (`mean_accept_len >= 7.0`, ADR-013's
/// existing tolerance), not bit-exactness — DFlash2 is verified speculative
/// decoding, so a perturbed draft can only shift accept-rate, never emit a
/// wrong token.
///
/// **No shipped path needs more than one slab today**: `DFlashRoundScratch::
/// alloc` (DSpark/DFlash1/tests) sets `chunk_t = max_ctx_len`, and the
/// DFlash2 production driver (`state.rs`) consumes `DFlashRoundScratch::
/// chunk_t()` directly instead of independently re-deriving a chunk size —
/// so `ctx_len - valid <= chunk_t` holds by construction there. Multi-slab
/// is exercised by tests and by any future/different `--prefill-chunk-size`
/// vs `chunk_t` configuration; it is no longer hard-blocked (the `bail!`
/// that used to fire on `ctx_len - valid > chunk_t` was removed — this is
/// now a fully supported path, not a defense-in-depth invariant violation).
/// q4m_dec D: `LAIATH_DF2_FUSE` (read once; `1` enables, default off until the A/B): the drafter's q/k norm, rope and
/// bf16 thd->htd stores run as 2 launches per layer (noise path) and the ctx-ingest k rope + k/v cache stores as 1
/// (`laiath_kernels::elementwise::df2_fuse`), bit-identical to the unfused chains.
#[cfg(feature = "sycl")]
fn df2_trace_level_ingest() -> u32 { crate::spec_decode::dflash2::df2_trace_level() }

/// q4m_dec G3 (`LAIATH_G3_ATTN_THD=1`, default off): the draft split-KV attention merge stores bf16 [T, H*D]
/// directly (one-shot output pointer), removing the per-layer htd->thd transpose launch; bitwise identical.
/// q4m_dec G3 (`LAIATH_G3_NORM_MT=1`, default off): the drafter's two single-thread-per-row norms (ingest
/// hidden_norm + cast, layer-0 input_norm) run as one 8-thread-per-row launch each; draft-only, deterministic.
/// q4m_dec G3 (`LAIATH_G3_CONV_DYN=1`, default off): conv dyn projection + conv prepare in one launch (draft-only).
pub(crate) fn g3_conv_dyn() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G3_CONV_DYN").is_ok_and(|v| v == "1"))
}

pub(crate) fn g3_norm_mt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G3_NORM_MT").is_ok_and(|v| v == "1"))
}

pub(crate) fn g3_attn_thd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G3_ATTN_THD").is_ok_and(|v| v == "1"))
}

pub(crate) fn df2_fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_DF2_FUSE").is_ok_and(|v| v == "1"))
}

/// Kernel scalars for one causal DFlash2 draft-attention call, translated by the short-prompt
/// floor `win_floor` (`f`). `win_eff` is the floor-clamped absolute window start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WinScalars {
    pub ctx_len_t: usize,
    pub win_start_t: usize,
    pub cache_base_t: usize,
    pub win_start_nat: usize,
    pub win_eff: usize,
}

/// Turns `(ctx_len, cache_base, win_floor)` into the kernel scalars translated by the floor.
///
/// The kernel uses `ctx_len`, `win_start` and `cache_base` only as differences
/// (`sdp_gqa_noncausal_nsess_lgrf.cpp:617, 651, 1010, 1042, 1104`) and RoPE is applied on the
/// host, so subtracting the same `f` from all three keeps the output. Revisit when the kernel
/// gains in-kernel RoPE or an absolute-position mask. A non-causal drafter that needs the floor
/// must also translate the non-causal arms (guard only today: check 1).
/// With `win_floor == 0` the scalars equal the untranslated triple.
pub(crate) fn dflash_win_scalars(
    is_causal: Option<bool>,
    sliding_window: Option<usize>,
    ctx_len: usize,
    cache_base: usize,
    win_floor: usize,
) -> Result<WinScalars> {
    if win_floor > 0 && is_causal != Some(true) {
        bail!("dflash ctx: win_floor={win_floor} on a non-causal drafter; the short-prompt floor is causal-only");
    }
    let win_start_nat = match sliding_window {
        Some(w) if w > 0 => ctx_len.saturating_sub(w - 1),
        _ => 0,
    };
    let win_eff = win_start_nat.max(win_floor);
    if win_eff < cache_base || win_eff > ctx_len || cache_base < win_floor {
        bail!(
            "dflash ctx: window out of range: ctx_len={ctx_len} cache_base={cache_base} win_floor={win_floor} win_eff={win_eff}"
        );
    }
    Ok(WinScalars {
        ctx_len_t: ctx_len - win_floor,
        win_start_t: win_eff - win_floor,
        cache_base_t: cache_base - win_floor,
        win_start_nat,
        win_eff,
    })
}

#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn ingest_ctx_rows(
    weights: &DraftCtxView<'_>,
    target_hidden_cat: &ThcRef<'_>,
    thc_row_base: usize,
    valid: usize,
    ctx_len: usize,
    cache_write_start: usize,
    ctx: &mut DFlashCtxCache,
    round: &mut DFlashRoundScratch,
    slot: usize,
) -> Result<()> {
    use laiath_kernels::elementwise;

    if ctx_len <= valid {
        return Ok(());
    }
    let chunk_t = round.chunk_t;
    // ADR-018 real-batching: `slot`'s row base into the pooled
    // `(chunk_t+max_q_len)`-row-per-slot `tfused_*`/`k_full_f32`/
    // `v_full_f32` buffers. `0` for every single-session caller
    // (`dflash_forward`/`dflash_ingest_ctx`, `slot` always 0) — byte-
    // identical addressing to the pre-batching code.
    let slot_row_base = slot * (chunk_t + round.max_q_len);

    // ADR-016 decision (2026-08-26): compute slab boundaries over
    // `[valid, ctx_len)` up front, then rebalance the last two slabs if the
    // naive final slab would land at `<= PROJ_ONEDNN_M_THRESHOLD` rows (the
    // dominant kernel-arm-flip mechanism, see the doc comment above). Only
    // meaningful with >= 2 naive slabs — a single (possibly small) slab is
    // not a rebalancing case, it's just the whole ingest range in one shot.
    let mut slabs: Vec<(usize, usize)> = Vec::new();
    {
        let mut s = valid;
        while s < ctx_len {
            // C-DR-ALIGN: under the DSpark radix predicate cut at absolute multiples of
            // `chunk_t`, so a warm run's slabs are a suffix of the cold run's slabs.
            let next = if ctx.aligned_slabs { (s / chunk_t + 1) * chunk_t } else { s + chunk_t };
            let e = next.min(ctx_len);
            slabs.push((s, e));
            s = e;
        }
    }
    if slabs.len() > 1 && !ctx.aligned_slabs {
        let last_idx = slabs.len() - 1;
        let (last_start, last_end) = slabs[last_idx];
        if last_end - last_start <= PROJ_ONEDNN_M_THRESHOLD {
            let (prev_start, _prev_end) = slabs[last_idx - 1];
            let combined = last_end - prev_start;
            let mid = prev_start + combined / 2;
            slabs[last_idx - 1] = (prev_start, mid);
            slabs[last_idx] = (mid, last_end);
        }
    }

    let hidden = weights.hidden;
    let n_kv = weights.n_kv;
    let hd = weights.head_dim;
    let n_extract = weights.n_extract;
    let eps = weights.rms_eps;
    let rope_theta = weights.rope_theta;
    let rope_dim = weights.rope_dim;

    for (slab_start, slab_end) in slabs {
        let slab_len = slab_end - slab_start;
        // R10 defense-in-depth: `slab_len` is bounded by `chunk_t` by
        // construction (slab boundaries are computed from `chunk_t` above,
        // and the >1-slab rebalance step only ever redistributes rows
        // between two adjacent slabs' combined span). This scratch is sized
        // `(chunk_t + max_q_len)` rows (`DFlashRoundScratch::alloc_impl`) —
        // a slab that ever exceeded `chunk_t` would silently overflow it.
        // Assert rather than trust the two derivations continue to agree.
        assert!(
            slab_len <= chunk_t,
            "dflash ctx-ingest slab_len {slab_len} exceeds chunk_t {chunk_t} — would overflow \
             DFlashRoundScratch's (chunk_t+max_q_len)-sized ingest buffers"
        );

        // --- preamble: fc + hidden_norm + f32->bf16, LOCAL slab offset 0
        //     WITHIN this slot's region (`tfused_off`/`kv_off` below add the
        //     slot's base into the pooled buffer; `0` for `slot=0`, the only
        //     value every single-session caller passes). ---
        // `target_hidden_cat`'s local row for absolute row `slab_start` is
        // `slab_start - thc_row_base` (never underflows: callers guarantee
        // `thc_row_base <= valid <= slab_start`). Never slot-shifted:
        // `target_hidden_cat` is the caller's own per-session buffer, not a
        // shared pooled scratch.
        let thc_local_off = ((slab_start - thc_row_base) * n_extract * hidden) as isize;
        let tfused_off = (slot_row_base * hidden) as isize;
        let kv_off = (slot_row_base * n_kv * hd) as isize;
        let fc_input_ptr: *const u16 = match target_hidden_cat {
            ThcRef::F32(buf) => {
                // `tcat_bf16` holds ONE slab (`chunk_t` rows), so the cast
                // lands at its row 0; `slab_len <= chunk_t` is asserted above.
                let tcat_bf16 = round.tcat_bf16.as_mut()
                    .ok_or_else(|| anyhow!("dflash ingest: F32 thc but no tcat_bf16 scratch"))?;
                let rc = unsafe {
                    elementwise::laiath_f32_to_bf16(
                        buf.as_ptr().offset(thc_local_off),
                        tcat_bf16.as_mut_ptr(),
                        (slab_len * n_extract * hidden) as i32,
                    )
                };
                if rc != 0 { bail!("tcat f32_to_bf16 failed"); }
                tcat_bf16.as_ptr()
            }
            ThcRef::Bf16(buf) => unsafe { buf.as_ptr().offset(thc_local_off) },
        };

        run_proj_quant(
            fc_input_ptr, weights.fc, unsafe { round.tfused_f32.as_mut_ptr().offset(tfused_off) },
            slab_len, n_extract * hidden, hidden, "fc matmul",
        )?;
        // q4m_dec G3 (`LAIATH_G3_NORM_MT=1`): hidden_norm with 8 threads per row writing f32 + bf16 in one launch
        // (was a 1-thread-per-row norm, ~19 us, + a cast launch). Draft-only numerics change, deterministic.
        let mt_done = g3_norm_mt() && unsafe {
            elementwise::df2_fuse::rms_norm_mt(
                round.tfused_f32.as_ptr().offset(tfused_off), weights.hidden_norm.as_ptr(),
                round.tfused_f32.as_mut_ptr().offset(tfused_off), round.tfused_bf16.as_mut_ptr().offset(tfused_off),
                slab_len as i32, hidden as i32, eps,
            )
        } == 0;
        if !mt_done {
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                round.tfused_f32.as_ptr().offset(tfused_off), weights.hidden_norm.as_ptr(),
                round.tfused_f32.as_mut_ptr().offset(tfused_off),
                slab_len as i32, hidden as i32, eps,
            )
        };
        if rc != 0 { bail!("hidden_norm failed"); }
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                round.tfused_f32.as_ptr().offset(tfused_off), round.tfused_bf16.as_mut_ptr().offset(tfused_off),
                (slab_len * hidden) as i32,
            )
        };
        if rc != 0 { bail!("tfused f32_to_bf16 failed"); }
        }

        // q4m_dec G4 (`LAIATH_G4_INGEST_BATCH=1`): all layers' k/v projections (one job-table launch, layer li's
        // rows at slab-local region li of k_full_f32/v_full_f32), k_norms (one launch) and rope + cache stores (one
        // launch); per element bit-identical to the per-layer chain below. Decode-size slabs only (m <= 8).
        let nl = weights.layers.len();
        let write_lo_b = slab_start.max(cache_write_start);
        if g4_ingest_batch() && df2_fuse_on() && round.yarn.is_none() && rope_dim == hd
            && df2_trace_level_ingest() == 0 && slab_len <= 8 && nl >= 1
            && nl <= laiath_kernels::elementwise::df2_fuse::MULTI_MAX && nl * slab_len <= chunk_t
        {
            let reg = |li: usize| kv_off + (li * slab_len * n_kv * hd) as isize;
            let mut jobs = Vec::with_capacity(nl);
            for (li, layer) in weights.layers.iter().enumerate() {
                let kp = unsafe { round.k_full_f32.as_mut_ptr().offset(reg(li)) };
                let vp = unsafe { round.v_full_f32.as_mut_ptr().offset(reg(li)) };
                match g4_jt_pair(layer.k_proj, layer.v_proj, kp, vp, n_kv * hd, hidden) {
                    Some(j) => jobs.push(j),
                    None => break,
                }
            }
            if jobs.len() == nl
                && g4_jt_run(&jobs, unsafe { round.tfused_bf16.as_ptr().offset(tfused_off) }, slab_len, hidden)
            {
                use laiath_kernels::elementwise::df2_fuse::{NormRegions, RopeLayers, MULTI_MAX};
                let mut nr = NormRegions { x: [std::ptr::null_mut(); MULTI_MAX], w: [std::ptr::null(); MULTI_MAX], rows: [0; MULTI_MAX], n: nl as i32 };
                for (li, layer) in weights.layers.iter().enumerate() {
                    nr.x[li] = unsafe { round.k_full_f32.as_mut_ptr().offset(reg(li)) };
                    nr.w[li] = layer.k_norm.as_ptr();
                    nr.rows[li] = (slab_len * n_kv) as i32;
                }
                let rc = unsafe { elementwise::df2_fuse::rms_norm_multi(&nr, hd as i32, eps) };
                if rc != 0 { bail!("g4 ingest batched k_norm failed (rc={rc})"); }
                if slab_end > write_lo_b {
                    let rows = slab_end - write_lo_b;
                    let src_skip = ((write_lo_b - slab_start) * n_kv * hd) as isize;
                    let cache_dst_off = ((write_lo_b - ctx.cache_base) * hd) as isize;
                    let mut rl = RopeLayers { k: [std::ptr::null(); MULTI_MAX], v: [std::ptr::null(); MULTI_MAX],
                        kd: [std::ptr::null_mut(); MULTI_MAX], vd: [std::ptr::null_mut(); MULTI_MAX], n: nl as i32 };
                    for li in 0..nl {
                        rl.k[li] = unsafe { round.k_full_f32.as_ptr().offset(reg(li) + src_skip) };
                        rl.v[li] = unsafe { round.v_full_f32.as_ptr().offset(reg(li) + src_skip) };
                        rl.kd[li] = unsafe { ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off) };
                        rl.vd[li] = unsafe { ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off) };
                    }
                    let rc = unsafe {
                        elementwise::df2_fuse::rope_tr_multi(&rl, n_kv as i32, rows as i32, hd as i32, rope_dim as i32,
                            ctx.kv_head_stride as i32, rope_theta, write_lo_b as i32)
                    };
                    if rc != 0 { bail!("g4 ingest batched rope/cache store failed (rc={rc})"); }
                }
                continue;
            }
        }

        // --- per layer: k_proj/v_proj -> local slab buffer, norm, rope,
        //     cache-append (clamped to the still-window-relevant range) ---
        for (li, layer) in weights.layers.iter().enumerate() {
            run_proj_pair_quant(
                unsafe { round.tfused_bf16.as_ptr().offset(tfused_off) },
                layer.k_proj, layer.v_proj,
                unsafe { round.k_full_f32.as_mut_ptr().offset(kv_off) },
                unsafe { round.v_full_f32.as_mut_ptr().offset(kv_off) },
                slab_len, hidden, n_kv * hd, "k_proj ctx", "v_proj ctx",
            ).with_context(|| format!("layer {li} (ingest slab [{slab_start},{slab_end}))"))?;

            // Diagnostic trace point 4 (LAIATH_DFLASH2_TRACE_HASH — see
            // `spec_decode/dflash2.rs`'s module doc), level 3 only: raw
            // `k_full_f32`/`v_full_f32` output of this slab's
            // `run_proj_pair_quant` ctx-ingest projection, hashed BEFORE
            // k_norm/RoPE mutate it in place below. No `gpu.sync()` call
            // here (unlike the level>=1/2 trace points in `dflash2.rs`):
            // `ingest_ctx_rows` has no `gpu: &GpuDevice` in scope, and
            // `raw_memcpy_d2h`'s underlying `laiath_gpu_memcpy_d2h` already
            // does a blocking `.wait()` on the same in-order queue every
            // kernel above was submitted on, so it is already ordered after
            // `run_proj_pair_quant`'s writes without a separate sync call.
            if crate::spec_decode::dflash2::df2_trace_level() >= 3 {
                let n = slab_len * n_kv * hd;
                let mut k_full_host = vec![0f32; n];
                let mut v_full_host = vec![0f32; n];
                let rc = laiath_kernels::gpu::raw_memcpy_d2h(
                    k_full_host.as_mut_ptr() as *mut u8,
                    unsafe { round.k_full_f32.as_ptr().offset(kv_off) } as *const u8,
                    n * std::mem::size_of::<f32>(),
                );
                if rc != 0 { bail!("layer {li} trace k_full d2h failed"); }
                let rc = laiath_kernels::gpu::raw_memcpy_d2h(
                    v_full_host.as_mut_ptr() as *mut u8,
                    unsafe { round.v_full_f32.as_ptr().offset(kv_off) } as *const u8,
                    n * std::mem::size_of::<f32>(),
                );
                if rc != 0 { bail!("layer {li} trace v_full d2h failed"); }
                eprintln!(
                    "[df2hash] ingest layer={li} slab=[{slab_start},{slab_end}) \
                     k_full={:016x} v_full={:016x}",
                    crate::spec_decode::dflash2::fnv1a(&k_full_host),
                    crate::spec_decode::dflash2::fnv1a(&v_full_host),
                );
            }

            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    round.k_full_f32.as_ptr().offset(kv_off), layer.k_norm.as_ptr(),
                    round.k_full_f32.as_mut_ptr().offset(kv_off),
                    (slab_len * n_kv) as i32, hd as i32, eps,
                )
            };
            if rc != 0 { bail!("layer {li} ctx k_norm failed"); }

            // q4m_dec D (`LAIATH_DF2_FUSE`): rope of the cache-appended rows + both bf16 cache stores in ONE launch
            // (bit-identical; the rotated f32 rows have no other reader).
            if df2_fuse_on() && round.yarn.is_none() && rope_dim == hd
                && df2_trace_level_ingest() < 3
            {
                let write_lo = slab_start.max(cache_write_start);
                if slab_end > write_lo {
                    let rows = slab_end - write_lo;
                    let local_src_row_off = kv_off + ((write_lo - slab_start) * n_kv * hd) as isize;
                    let cache_dst_off = ((write_lo - ctx.cache_base) * hd) as isize;
                    let rc = unsafe {
                        elementwise::df2_fuse::rope_tr(
                            std::ptr::null(), std::ptr::null_mut(), 0, 0,
                            round.k_full_f32.as_ptr().offset(local_src_row_off),
                            ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off), std::ptr::null_mut(),
                            round.v_full_f32.as_ptr().offset(local_src_row_off),
                            ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off), std::ptr::null_mut(),
                            n_kv as i32, rows as i32, hd as i32, rope_dim as i32,
                            ctx.kv_head_stride as i32, 0, rope_theta, write_lo as i32,
                        )
                    };
                    if rc != 0 { bail!("layer {li} df2 fused ctx rope/cache store failed (rc={rc})"); }
                }
                continue;
            }
            unsafe {
                rope_asymmetric_maybe_yarn(
                    round.yarn.as_ref(), round.k_full_f32.as_mut_ptr().offset(kv_off),
                    slab_len, n_kv, hd, rope_dim, rope_theta, slab_start,
                )
            }.map_err(|e| anyhow!("layer {li} ctx k rope failed: {e}"))?;

            // ADR-016 Change 3-into-Change-4 coupling fix: the SOURCE side
            // (`k_full_f32`/`v_full_f32`) is now slab-local — `write_lo`'s
            // local offset is measured from `slab_start`, NOT from 0 or from
            // an absolute row number the (now much smaller) buffer could
            // never actually hold. The DESTINATION side (persistent
            // `k_ctx_cache`, `cache_dst_off`) is untouched: still
            // `(write_lo - ctx.cache_base) * hd`, exactly the pre-
            // Change-3 formula. ADR-018: `kv_off` additionally shifts the
            // SOURCE side to this call's slot within the pooled buffer.
            let write_lo = slab_start.max(cache_write_start);
            if slab_end > write_lo {
                let rows = slab_end - write_lo;
                let local_src_row_off = kv_off + ((write_lo - slab_start) * n_kv * hd) as isize;
                let cache_dst_off = ((write_lo - ctx.cache_base) * hd) as isize;
                let rc = unsafe {
                    elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                        round.k_full_f32.as_ptr().offset(local_src_row_off),
                        ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                        rows as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
                    )
                };
                if rc != 0 { bail!("layer {li} ctx k cache-append transpose failed"); }
                let rc = unsafe {
                    elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                        round.v_full_f32.as_ptr().offset(local_src_row_off),
                        ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                        rows as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
                    )
                };
                if rc != 0 { bail!("layer {li} ctx v cache-append transpose failed"); }

                // Diagnostic trace point 5 (LAIATH_DFLASH2_TRACE_HASH — see
                // `spec_decode/dflash2.rs`'s module doc), level 3 only: full
                // persistent `k_ctx_cache[li]`/`v_ctx_cache[li]` buffers,
                // hashed immediately after this slab's cache-append copy
                // lands, so a per-round diff against trace point 4's
                // pre-cache-append hash (or against another run's same
                // point) localizes whether a divergence originates in the
                // ingest kernel's output or is introduced by the cache-
                // append transpose/copy itself. Same no-`gpu.sync()`
                // reasoning as trace point 4 (`raw_memcpy_d2h` is a
                // blocking, in-order-queue-ordered copy).
                if crate::spec_decode::dflash2::df2_trace_level() >= 3 {
                    let mut k_cache_host = vec![0u16; ctx.k_ctx_cache[li].len()];
                    let rc = laiath_kernels::gpu::raw_memcpy_d2h(
                        k_cache_host.as_mut_ptr() as *mut u8,
                        ctx.k_ctx_cache[li].as_ptr() as *const u8,
                        k_cache_host.len() * std::mem::size_of::<u16>(),
                    );
                    if rc != 0 { bail!("layer {li} trace k_ctx_cache d2h failed"); }
                    let mut v_cache_host = vec![0u16; ctx.v_ctx_cache[li].len()];
                    let rc = laiath_kernels::gpu::raw_memcpy_d2h(
                        v_cache_host.as_mut_ptr() as *mut u8,
                        ctx.v_ctx_cache[li].as_ptr() as *const u8,
                        v_cache_host.len() * std::mem::size_of::<u16>(),
                    );
                    if rc != 0 { bail!("layer {li} trace v_ctx_cache d2h failed"); }
                    eprintln!(
                        "[df2hash] cache layer={li} rows=[{write_lo},{slab_end}) \
                         k_cache={:016x} v_cache={:016x}",
                        crate::spec_decode::dflash2::fnv1a(&k_cache_host),
                        crate::spec_decode::dflash2::fnv1a(&v_cache_host),
                    );
                }
            }
        }
    }
    Ok(())
}

/// ADR-016 Change 5: standalone ctx-ingest entry point, for interleaving the
/// draft's ctx ingest with the TARGET's own chunked prefill loop (called
/// once per target-prefill-chunk, BEFORE `dflash2_generate`'s round loop
/// starts) instead of waiting for the whole prompt to land in one big
/// `thc_gpu` and ingesting it all in `dflash_forward`'s first round-0 call.
///
/// Always uses `thc_row_base = scratch.valid_ctx_len` (the caller's `thc_gpu`
/// is expected to hold ONLY the not-yet-ingested rows `[valid, ctx_len)` at
/// local offset 0 — see `ingest_ctx_rows`'s doc) and unconditionally commits
/// the watermark on success (there is no `reuse_ctx` toggle here; this
/// entry point exists specifically to grow the persistent cache
/// incrementally). Caller MUST have called `invalidate_ctx_cache()` once,
/// before the first `dflash_ingest_ctx` call of a fresh request, exactly as
/// required before `dflash_forward(reuse_ctx=true)`.
#[cfg(feature = "sycl")]
pub fn dflash_ingest_ctx<'t>(
    weights: &DFlashWeights,
    target_hidden_cat: impl Into<ThcRef<'t>>,
    ctx_len: usize,
    ctx: &mut DFlashCtxCache,
    round: &mut DFlashRoundScratch,
) -> Result<()> {
    ingest_ctx_view_causal(
        &weights.ctx_view(),
        weights.config.is_causal,
        target_hidden_cat.into(),
        ctx_len,
        ctx,
        round,
    )
}

/// Body of `dflash_ingest_ctx` over a `DraftCtxView` (shared with
/// `dspine::dspine_ingest_ctx`): same window rule, same rebase, same watermark.
#[cfg(feature = "sycl")]
pub(super) fn ingest_ctx_view<'t>(
    weights: &DraftCtxView<'_>,
    target_hidden_cat: ThcRef<'t>,
    ctx_len: usize,
    ctx: &mut DFlashCtxCache,
    round: &mut DFlashRoundScratch,
) -> Result<()> {
    // DSpine caller: `DraftCtxView` carries no `is_causal`, and a DSpine cache never has a
    // floor (`win_floor == 0`); a floored cache reaching here errors in the window helper.
    ingest_ctx_view_causal(weights, None, target_hidden_cat, ctx_len, ctx, round)
}

/// `ingest_ctx_view` with the drafter's `is_causal`, needed by the floor check of
/// `dflash_win_scalars` (a floor is causal-only).
#[cfg(feature = "sycl")]
pub(super) fn ingest_ctx_view_causal<'t>(
    weights: &DraftCtxView<'_>,
    is_causal: Option<bool>,
    target_hidden_cat: ThcRef<'t>,
    ctx_len: usize,
    ctx: &mut DFlashCtxCache,
    round: &mut DFlashRoundScratch,
) -> Result<()> {
    if ctx_len > round.max_ctx_len {
        bail!("dflash_ingest_ctx: ctx_len {ctx_len} exceeds scratch.max_ctx_len {}", round.max_ctx_len);
    }
    let valid = ctx.valid_ctx_len;
    if ctx_len < valid {
        bail!("dflash_ingest_ctx: ctx_len {ctx_len} < scratch.valid_ctx_len {valid} (non-monotone)");
    }

    // `target_hidden_cat` is ALWAYS windowed here (`thc_row_base = valid`,
    // see this function's doc), so its required length is the ingest range,
    // not `ctx_len`. Checked explicitly — `ingest_ctx_rows` itself has no
    // way to bounds-check the caller's buffer, and an under-sized one would
    // read past the allocation silently (`check` gate, 2026-08-25).
    let need_thc_elems = (ctx_len - valid) * weights.n_extract * weights.hidden;
    if target_hidden_cat.len() < need_thc_elems {
        bail!(
            "dflash_ingest_ctx: target_hidden_cat holds {} elems but rows [{valid},{ctx_len}) \
             need {need_thc_elems} (local row 0 must be absolute row {valid})",
            target_hidden_cat.len(),
        );
    }
    // Poison the watermark for the call's duration (same discipline, and
    // same ordering, as `dflash_forward`: BEFORE the rebase block below, not
    // after) so an early `?`-return from a mid-rebase D2D failure doesn't
    // leave a too-optimistic watermark — and a `cache_base` half-updated by
    // the rebase loop — for the next call to trust.
    ctx.valid_ctx_len = 0;
    ctx.cached_thc_ptr = std::ptr::null();
    if valid == 0 {
        if ctx.win_floor > 0 {
            bail!(
                "dflash ctx: valid_ctx_len collapsed to 0 with win_floor={} (seeded cache forwarded before ingest)",
                ctx.win_floor
            );
        }
        // Same hardening as `dflash_forward`'s `valid == 0` arm: nothing in
        // the persistent cache is trusted, so a `cache_base` left over from
        // an earlier (possibly failed) request would make `abs - cache_base`
        // underflow below. Reachable only via a mid-request ingest failure
        // that rebased before erroring; a no-op on the normal path (the
        // caller's mandatory `invalidate_ctx_cache()` already zeroed it).
        ctx.cache_base = 0;
    }
    let win_start = match weights.sliding_window {
        Some(w) if w > 0 => ctx_len.saturating_sub(w - 1),
        _ => 0,
    };
    // Mirror `dflash_forward`'s Change-4 rebase-on-overflow check exactly
    // (same trigger, same D2D-copy-down/rebase logic) — ingest-only calls
    // still need the persistent cache rebased at the same `2w` cadence.
    if let Some(w) = weights.sliding_window {
        if w > 0 && ctx_len >= ctx.cache_base + 2 * w {
            let old_base = ctx.cache_base;
            let live_rows = valid.saturating_sub(win_start);
            if live_rows > 0 {
                let n_kv = weights.n_kv;
                let hd = weights.head_dim;
                let src_row_off = win_start - old_base;
                let bytes = (live_rows * hd * std::mem::size_of::<u16>()) as i64;
                for li in 0..ctx.k_ctx_cache.len() {
                    for h in 0..n_kv {
                        let head_off = (h * ctx.kv_head_stride) as isize;
                        let src_off = head_off + (src_row_off * hd) as isize;
                        let rc = unsafe {
                            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                ctx.k_ctx_cache[li].as_mut_ptr().offset(head_off) as *mut u8,
                                ctx.k_ctx_cache[li].as_ptr().offset(src_off) as *const u8,
                                bytes,
                            )
                        };
                        if rc != 0 { bail!("layer {li} k_ctx_cache rebase copy failed"); }
                        let rc = unsafe {
                            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                ctx.v_ctx_cache[li].as_mut_ptr().offset(head_off) as *mut u8,
                                ctx.v_ctx_cache[li].as_ptr().offset(src_off) as *const u8,
                                bytes,
                            )
                        };
                        if rc != 0 { bail!("layer {li} v_ctx_cache rebase copy failed"); }
                    }
                }
            }
            ctx.cache_base = win_start;
            debug_assert!(ctx.win_floor <= ctx.cache_base);
        }
    }
    let cache_write_start = valid
        .max(dflash_win_scalars(is_causal, weights.sliding_window, ctx_len, ctx.cache_base, ctx.win_floor)
            .context("dflash_ingest_ctx")?
            .win_eff);

    let thc_identity = target_hidden_cat.identity_ptr();
    ingest_ctx_rows(weights, &target_hidden_cat, /*thc_row_base=*/ valid, valid, ctx_len, cache_write_start, ctx, round, /*slot=*/ 0)?;
    ctx.valid_ctx_len = ctx_len;
    // ADR-016 Change 5: record THIS call's `thc_gpu` identity so the
    // following `dflash_forward(reuse_ctx=true)` round-loop call (same
    // reused small `thc_gpu` buffer, same pointer) passes the pointer-
    // identity gate and trusts `valid_ctx_len` instead of forcing a full
    // (and, for a windowed `thc_gpu`, out-of-bounds) recompute.
    ctx.cached_thc_ptr = thc_identity;
    Ok(())
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

/// Run the DFlash draft's full 5-layer non-causal cross-attention forward.
///
/// `noise_embedding` and `target_hidden_cat` must both be GPU-resident F32.
/// `target_hidden_cat` is the target model's hidden states at the draft's
/// 5 extract layers, concatenated along the feature dim to `[ctx_len,
/// n_extract * hidden]` (layout matches `DFlashDraftModel.fc`'s weight).
///
/// `reuse_ctx` opts into the incremental context-K/V cache (see this
/// module's doc comment): when `true`, and the scratch's watermark +
/// cached-buffer-identity guard both check out, only the newly-appended
/// context rows `[valid_ctx_len, ctx_len)` are recomputed this call — the
/// rest are served from `scratch`'s persistent per-layer cache. Pass
/// `false` for any caller whose `ctx_len` does not grow monotonically for a
/// fixed `target_hidden_cat`/`scratch` pairing (e.g.
/// `spec_decode/dflash.rs`'s driver, which re-uploads a host buffer with
/// `ctx_len = start + 1` every round) — this always fully recomputes,
/// identical to the pre-cache behavior.
///
/// Returns a borrow of the final output buffer inside `scratch`, shape
/// `[q_len, hidden]` F32. The caller must consume it before the next
/// `dflash_forward` call (Rust's borrow checker enforces this).
///
/// `thc_relative_to_valid` (ADR-016 Change 5): `false` (every pre-Change-5
/// caller) means `target_hidden_cat` is absolute-addressed — row `r` of the
/// buffer holds absolute ctx row `r`, and the buffer must be at least
/// `ctx_len * n_extract * hidden` long (the pre-existing contract). `true`
/// means `target_hidden_cat` is a small, reused, windowed buffer whose
/// LOCAL row 0 holds absolute ctx row `scratch.valid_ctx_len` (i.e. it only
/// ever holds the not-yet-ingested rows `[valid, ctx_len)`) — the caller
/// (DFlash2's production round loop) is responsible for writing this
/// round's newly-captured rows at that local offset before calling this
/// function. See `dflash_ingest_ctx`'s doc for the matching invariant on
/// the standalone-ingest side.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash_forward<'s, 't>(
    weights: &DFlashWeights,
    noise_embedding: &DeviceBuffer<f32>,
    target_hidden_cat: impl Into<ThcRef<'t>>,
    q_len: usize,
    ctx_len: usize,
    reuse_ctx: bool,
    thc_relative_to_valid: bool,
    ctx: &mut DFlashCtxCache,
    round: &'s mut DFlashRoundScratch,
    _gpu: &GpuDevice,
) -> Result<&'s DeviceBuffer<f32>> {
    use laiath_kernels::elementwise;

    let target_hidden_cat: ThcRef<'t> = target_hidden_cat.into();

    let cfg = &weights.config;
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let n_h = cfg.n_heads;
    let n_kv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let n_extract = weights.target_layer_ids.len();
    let eps = cfg.rms_eps;
    let rope_theta = cfg.rope_theta;
    let rope_dim = cfg.rope_dim;
    let kv_len = ctx_len + q_len;

    // ADR-009 §4.3/§12 task 10: union-slice sliding-window approximation.
    // `None` (DFlash1/DSpark) => `win_start` is always 0, i.e. today's
    // unwindowed behavior, byte-for-byte. Positions stay ABSOLUTE — this
    // only narrows which rows of the (already absolute-RoPE'd) K/V cache
    // are read by repeat_kv/attention below; it does not change what gets
    // computed/cached in the preamble or per-layer K/V projection sections
    // above, preserving the append-only cache-reuse contract (ADR-009 §4.2).
    let win_start = match cfg.sliding_window {
        Some(w) if w > 0 => ctx_len.saturating_sub(w - 1),
        _ => 0,
    };
    if let Some(w) = cfg.sliding_window {
        if ctx_len + q_len > w {
            static WARNED_BEYOND_WINDOW: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED_BEYOND_WINDOW.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "[dflash2] warning: ctx_len {ctx_len} + q_len {q_len} > sliding_window {w} — \
                     leaving the exactness-validated ctx_len < sliding_window regime; the union-slice \
                     approximation (win_start={win_start}) is now active (ADR-009 §4.3/§4.7)"
                );
            }
        }
    }

    // Env-gated debug captures (post-attn + post-MLP per layer) for the
    // fixture-comparison tests. Off by default so production callers don't
    // pay for D2H roundtrips.
    let debug_enabled = laiath_diag::diag_env!("LAIATH_DFLASH_DEBUG").is_ok();

    // ADR-010 §2.2/task 3: keep the pre-optimization host conv path
    // available as a bit-exact oracle behind an env kill-switch, mirroring
    // `LAIATH_DFLASH2_HOST_TOPK` (`spec_decode/dflash2.rs`).
    let host_conv_oracle = laiath_diag::diag_env!("LAIATH_DFLASH2_HOST_CONV").ok().as_deref() == Some("1");

    if q_len > round.max_q_len {
        bail!("q_len {q_len} exceeds round.max_q_len {}", round.max_q_len);
    }
    if ctx_len > round.max_ctx_len {
        bail!("ctx_len {ctx_len} exceeds round.max_ctx_len {}", round.max_ctx_len);
    }
    if noise_embedding.len() < q_len * hidden {
        bail!("noise_embedding buffer too small for q_len*hidden");
    }
    // ADR-016 Change 5: a `thc_relative_to_valid` buffer only ever holds the
    // not-yet-ingested rows, so its required length is bounded by
    // `round.chunk_t` (one ingest slab), not `ctx_len` — the ABSOLUTE-mode
    // check below would reject a legitimately small windowed buffer. The
    // precise "does it hold enough rows for THIS call's ingest" check
    // happens naturally inside `ingest_ctx_rows` (an out-of-bounds slab
    // length would already have to fit `round.k_full_f32`'s BF16-source
    // read, which `run_proj_pair_quant` sizes from `slab_len` — no separate
    // bounds check needed here for that mode).
    if !thc_relative_to_valid && target_hidden_cat.len() < ctx_len * n_extract * hidden {
        bail!("target_hidden_cat buffer too small for ctx_len*n_extract*hidden");
    }
    if matches!(target_hidden_cat, ThcRef::Bf16(_)) && round.tcat_bf16.is_some() {
        bail!(
            "dflash_forward: target_hidden_cat is BF16 but scratch was allocated with a \
             tcat_bf16 cast buffer (F32-thc config) — scratch/caller mismatch"
        );
    }
    if matches!(target_hidden_cat, ThcRef::F32(_)) && round.tcat_bf16.is_none() {
        bail!(
            "dflash_forward: target_hidden_cat is F32 but scratch has no tcat_bf16 cast \
             buffer (BF16-thc config) — scratch/caller mismatch"
        );
    }

    // -----------------------------------------------------------------------
    // Incremental-context-cache bookkeeping (see module doc). `valid` is the
    // number of context rows this call can trust from `scratch`'s persistent
    // per-layer K/V cache; only `new_rows = ctx_len - valid` need recomputing.
    // -----------------------------------------------------------------------
    let valid = if reuse_ctx
        && !ctx.cached_thc_ptr.is_null()
        && ctx.cached_thc_ptr == target_hidden_cat.identity_ptr()
        && ctx.valid_ctx_len <= ctx_len
    {
        ctx.valid_ctx_len
    } else {
        0
    };
    ctx.last_ingest_from = valid;
    if valid == 0 {
        if ctx.win_floor > 0 {
            bail!(
                "dflash ctx: valid_ctx_len collapsed to 0 with win_floor={} (seeded cache forwarded before ingest)",
                ctx.win_floor
            );
        }
        // ADR-016 Change 4 hardening: `valid == 0` means NOTHING in the
        // persistent cache is trusted this call (fresh buffer, pointer
        // mismatch, `reuse_ctx=false`, or a non-monotone/shrinking
        // `ctx_len`). A `cache_base` left over from a previous, longer
        // context would then be `> win_start`, and every
        // `abs - cache_base` below would underflow `usize` (debug: panic;
        // release: a wild multi-GB device offset) — the same silent
        // wrong-state class `invalidate_ctx_cache()` resets it for.
        // Resetting to 0 here is safe in both regimes: if
        // `ctx_len >= 2w` the rebase check immediately below re-derives
        // `cache_base = win_start`, and if `ctx_len < 2w` then
        // `kv_len - 0 < 2w + max_q_len == cache_rows`, so the flat
        // indexing still fits the buffer.
        ctx.cache_base = 0;
    }
    // ADR-016 Change 5 hardening (`check` gate, 2026-08-25): in
    // `thc_relative_to_valid` mode the up-front absolute-length check above
    // is deliberately skipped, so THIS is the only place the windowed
    // buffer's size is validated — and it can only be done once `valid` is
    // known. `ingest_ctx_rows` reads `target_hidden_cat` local rows
    // `[0, ctx_len - valid)`; if `valid` collapsed to 0 (pointer mismatch,
    // `reuse_ctx=false`, non-monotone `ctx_len`) while the caller still
    // passed a small windowed buffer, that read would silently run off the
    // end of the allocation — exactly the silent stale/OOB-read class this
    // module's history is full of. Fail loudly instead.
    if thc_relative_to_valid
        && target_hidden_cat.len() < (ctx_len - valid) * n_extract * hidden
    {
        bail!(
            "dflash_forward: windowed target_hidden_cat holds {} elems but this call must ingest \
             rows [{valid},{ctx_len}) ({} elems needed). A windowed thc_gpu is only valid while \
             the incremental ctx cache stays warm (`reuse_ctx=true`, same buffer pointer, \
             monotone ctx_len) — `valid` collapsed, so the requested ingest range no longer fits.",
            target_hidden_cat.len(),
            (ctx_len - valid) * n_extract * hidden,
        );
    }
    // Poison the watermark for the duration of this call: only commit it
    // back (below, on the success path) once every per-layer cache entry is
    // actually consistent with `ctx_len` — an early `?`-return partway
    // through the layer loop must not leave a stale, too-optimistic
    // watermark in place for the NEXT call to trust.
    ctx.valid_ctx_len = 0;
    ctx.cached_thc_ptr = std::ptr::null();

    // -----------------------------------------------------------------------
    // ADR-016 Change 4: rebase-on-overflow for the persistent
    // `k_ctx_cache`/`v_ctx_cache`. Only engages when `cfg.sliding_window` is
    // `Some` (those caches are sized `2w + max_q_len` rows, constant — see
    // `DFlashRoundScratch::alloc_impl`); `None` (DSpark/DFlash1) never triggers
    // this, `cache_base` stays 0 forever, byte-identical to pre-Change-4
    // behavior.
    //
    // Trigger: the local write cursor (`ctx_len - cache_base`) would
    // overflow the `2w`-row live region. Shift the still-needed window
    // `[win_start, valid)` — the rows this call's cache actually holds
    // valid data for AND that the union-slice attention will still read —
    // down to local index 0, then rebase `cache_base = win_start`. Rows
    // `[cache_base, win_start)` are outside the new window and are
    // correctly dropped. `live_rows` is 0 (a no-op preserve, correctly) on
    // a COLD request (`valid=0`, e.g. the very first round after a large
    // prompt — `win_start` is typically already `>> valid` there, so there
    // is nothing old to preserve) — the write step below is what actually
    // populates the cache in that case, starting at `cache_write_start =
    // max(valid, win_start)` rather than blindly at `valid`, so it never
    // attempts to address a negative/underflowed local offset. This
    // "clamp the write start to the window, don't chunk the GEMMs" design
    // deliberately avoids ADR-016 Change 3's chunked cold-ingest
    // restructuring (and its bit-exactness risk) — see this task's report.
    //
    // Non-overlap proof (so plain forward D2D copy is safe regardless of
    // implementation-defined overlap semantics): at the trigger,
    // `win_start - cache_base >= (2w) - (w-1) = w+1` while
    // `live_rows = valid - win_start <= ctx_len - win_start = w-1`, so the
    // source range `[win_start-cache_base, win_start-cache_base+live_rows)`
    // starts at `>= w+1`, strictly past the destination range's end at
    // `<= w-1`. No overlap for any valid `(valid, ctx_len, win_start)`.
    let mut rebase_fired = false;
    if let Some(w) = cfg.sliding_window {
        if w > 0 && ctx_len >= ctx.cache_base + 2 * w {
            rebase_fired = true;
            let old_base = ctx.cache_base;
            let live_rows = valid.saturating_sub(win_start);
            if live_rows > 0 {
                let src_row_off = win_start - old_base;
                let bytes = (live_rows * hd * std::mem::size_of::<u16>()) as i64;
                for li in 0..ctx.k_ctx_cache.len() {
                    for h in 0..n_kv {
                        let head_off = (h * ctx.kv_head_stride) as isize;
                        let src_off = head_off + (src_row_off * hd) as isize;
                        let rc = unsafe {
                            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                ctx.k_ctx_cache[li].as_mut_ptr().offset(head_off) as *mut u8,
                                ctx.k_ctx_cache[li].as_ptr().offset(src_off) as *const u8,
                                bytes,
                            )
                        };
                        if rc != 0 { bail!("layer {li} k_ctx_cache rebase copy failed"); }
                        let rc = unsafe {
                            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                ctx.v_ctx_cache[li].as_mut_ptr().offset(head_off) as *mut u8,
                                ctx.v_ctx_cache[li].as_ptr().offset(src_off) as *const u8,
                                bytes,
                            )
                        };
                        if rc != 0 { bail!("layer {li} v_ctx_cache rebase copy failed"); }
                    }
                }
            }
            ctx.cache_base = win_start;
            debug_assert!(ctx.win_floor <= ctx.cache_base);
            eprintln!(
                "[dflash2] ctx cache rebase: cache_base {old_base} -> {win_start} \
                 (ctx_len={ctx_len} valid={valid} live_rows={live_rows})"
            );
        }
    }
    // Rows below `win_start` are outside the union-slice window and are
    // provably never read (see this module's doc comment) — writing them
    // into the small rebased cache would just waste its limited capacity
    // (and, on a cold request where `valid=0 < win_start`, would underflow
    // the `local = abs - cache_base` computation below). Clamp the
    // persistent-cache write to start at `max(valid, win_start)`; the
    // per-call `k_full_f32`/`v_full_f32` scratch (unaffected — still holds
    // the FULL `[valid, kv_len)` range for k_norm/RoPE above) is what
    // supplies these rows regardless of which sub-range gets cached.
    // Checked after the rebase above so `cache_base` is the value the kernel will see.
    let sc = dflash_win_scalars(cfg.is_causal, cfg.sliding_window, ctx_len, ctx.cache_base, ctx.win_floor)
        .context("dflash_forward")?;
    let cache_write_start = valid.max(sc.win_eff);

    // Diagnostic trace point 1 (LAIATH_DFLASH2_TRACE_HASH — see
    // `spec_decode/dflash2.rs`'s module doc): context-cache control-flow
    // observation, covering both the cache-validity check above (`valid`,
    // `thc_ptr`) and the sliding-window rebase decision (`rebase`). Pure
    // integers/a pointer — cheap, always safe to emit at level 1.
    if crate::spec_decode::dflash2::df2_trace_level() >= 1 {
        eprintln!(
            "[df1ctx] ctx_len={ctx_len} valid={valid} cache_write_start={cache_write_start} \
             win_start={win_start} thc_ptr={:p} rebase={rebase_fired}",
            target_hidden_cat.identity_ptr(),
        );
    }

    // -----------------------------------------------------------------------
    // ADR-016 Change 3: ctx ingest, chunked into `round.chunk_t`-row slabs
    // (`ingest_ctx_rows`, shared with the standalone `dflash_ingest_ctx`
    // entry point). Replaces the old one-shot "fc + hidden_norm on
    // `[valid,ctx_len)`, then per-layer k_proj/v_proj/k_norm/RoPE on the
    // SAME combined `[valid,kv_len)` range as the noise rows" preamble+loop
    // structure — ctx ingest and the per-round noise/query/attention/MLP
    // path below are now fully decoupled (ctx k/v never depended on the
    // evolving `hidden` residual stream to begin with, only on
    // `target_hidden_cat`/`tfused`, so this reordering changes call
    // structure, not what's computed). `thc_row_base` is `valid` when the
    // caller opted into Change 5's windowed `thc_gpu` addressing, else `0`
    // (absolute, pre-Change-5 behavior).
    // -----------------------------------------------------------------------
    let thc_row_base = if thc_relative_to_valid { valid } else { 0 };
    ingest_ctx_rows(
        &weights.ctx_view(), &target_hidden_cat, thc_row_base, valid, ctx_len, cache_write_start, ctx, round,
        /*slot=*/ 0,
    )?;
    crate::spec_decode::dflash2::g_ts(20);

    // Diagnostic (LAIATH_DFLASH2_SNAP): snapshot the K/V ctx-cache rows this
    // call just wrote (`[cache_write_start, ctx_len)`), zero synchronization
    // — see `DFlashRoundScratch::snap_kv`'s doc. Must run AFTER
    // `ingest_ctx_rows` (which performs the actual cache writes above) and
    // BEFORE the watermark commit (`ctx.valid_ctx_len = ctx_len` on the
    // success path, far below) so it observes this round's fresh write.
    if crate::spec_decode::dflash2::df2_snap_enabled() {
        let r = round.snap_round;
        if r >= 1 && r <= DF2_SNAP_MAX_ROUNDS {
            let n_draft_layers = ctx.k_ctx_cache.len();
            if round.snap_kv.is_none() {
                let elems = DF2_SNAP_MAX_ROUNDS * n_draft_layers * 2 * n_kv * DF2_SNAP_ROWS * hd;
                round.snap_kv = Some(
                    _gpu.alloc::<u16>(elems)
                        .map_err(|e| anyhow!("dflash snap_kv alloc ({elems} elems): {e:?}"))?,
                );
            }
            let new_rows = ctx_len.saturating_sub(cache_write_start).min(DF2_SNAP_ROWS);
            if new_rows > 0 {
                let row_lo = cache_write_start.saturating_sub(ctx.cache_base);
                let slot_size = DF2_SNAP_ROWS * hd;
                let round_stride = n_draft_layers * 2 * n_kv * slot_size;
                let bytes = (new_rows * hd * std::mem::size_of::<u16>()) as i64;
                let snap_kv_ptr = round.snap_kv.as_mut().unwrap().as_mut_ptr();
                for li in 0..n_draft_layers {
                    for h in 0..n_kv {
                        let src_off = (h * ctx.kv_head_stride + row_lo * hd) as isize;
                        for (kv, cache) in [(0usize, &ctx.k_ctx_cache[li]), (1usize, &ctx.v_ctx_cache[li])] {
                            let dst_off = (r - 1) * round_stride + (li * 2 * n_kv + kv * n_kv + h) * slot_size;
                            unsafe {
                                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                    snap_kv_ptr.add(dst_off) as *mut u8,
                                    cache.as_ptr().offset(src_off) as *const u8,
                                    bytes,
                                )
                            };
                        }
                    }
                }
            }
            round.snap_ctx_log.push((
                r, ctx_len, valid, ctx.cache_base, cache_write_start,
                cfg.sliding_window.is_some(), rebase_fired,
            ));
        }
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): order-independent integer hash of the
    // FULL live attention window `[win_start, ctx_len)` per (round, layer,
    // kv) — see `DFlashRoundScratch::snap_kvhash`'s doc. Superset of the
    // `snap_kv` snapshot above (which only covers the newly written
    // `[cache_write_start, ctx_len)` extent); this catches corruption of
    // older rows that `snap_kv`'s narrower range misses. Same
    // after-ingest / before-watermark-commit placement as `snap_kv` above.
    // Async only (`dev_hash_u16`) — no sync, no D2H, no D2D copy.
    if crate::spec_decode::dflash2::df2_snap_enabled() {
        let r = round.snap_round;
        if r >= 1 && r <= DF2_SNAP_MAX_ROUNDS {
            let n_draft_layers = ctx.k_ctx_cache.len();
            let row_lo = sc.win_eff.saturating_sub(ctx.cache_base);
            let win_rows = ctx_len.saturating_sub(sc.win_eff);
            if win_rows > 0 && round.snap_kvhash.is_some() {
                let snap_kvhash_ptr = round.snap_kvhash.as_mut().unwrap().as_mut_ptr();
                for li in 0..n_draft_layers {
                    let slot_k = (((r - 1) * n_draft_layers + li) * 2) as i32;
                    let slot_v = slot_k + 1;
                    for h in 0..n_kv {
                        let off = h * ctx.kv_head_stride + row_lo * hd;
                        unsafe {
                            laiath_kernels::gpu::dev_hash_u16(
                                ctx.k_ctx_cache[li].as_ptr().add(off), (win_rows * hd) as i64,
                                snap_kvhash_ptr, slot_k,
                            );
                            laiath_kernels::gpu::dev_hash_u16(
                                ctx.v_ctx_cache[li].as_ptr().add(off), (win_rows * hd) as i64,
                                snap_kvhash_ptr, slot_v,
                            );
                        }
                    }
                }
            }
        }
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP, level >= 4): round-2-only full-window
    // K/V hash, folded into `snap_prenorm` slots +4/+5 (additive — does NOT
    // replace `snap_kvhash` above). Same site/extent/accumulation pattern as
    // `snap_kvhash`: order-independent `dev_hash_u16` accumulation into the
    // SAME two slots across every layer/head. See
    // `DFlashRoundScratch::snap_prenorm`'s doc. Async only — no sync, no D2H.
    if crate::spec_decode::dflash2::df2_snap_level() >= 4 && round.snap_round == 2 {
        if let Some(pbuf) = round.snap_prenorm.as_ref() {
            let n_draft_layers = ctx.k_ctx_cache.len();
            let row_lo = sc.win_eff.saturating_sub(ctx.cache_base);
            let win_rows = ctx_len.saturating_sub(sc.win_eff);
            let base = ((round.snap_round - 1) * 6) as i32; // = 6 for round 2
            if win_rows > 0 {
                let pptr = pbuf.as_mut_ptr();
                for li in 0..n_draft_layers {
                    for h in 0..n_kv {
                        let off = h * ctx.kv_head_stride + row_lo * hd;
                        unsafe {
                            laiath_kernels::gpu::dev_hash_u16(
                                ctx.k_ctx_cache[li].as_ptr().add(off), (win_rows * hd) as i64,
                                pptr, base + 4,
                            );
                            laiath_kernels::gpu::dev_hash_u16(
                                ctx.v_ctx_cache[li].as_ptr().add(off), (win_rows * hd) as i64,
                                pptr, base + 5,
                            );
                        }
                    }
                }
            }
        }
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP, level >= 4): round-2-only hash of the
    // `thc` rows `ingest_ctx_rows` (above) just newly consumed
    // (`[valid, ctx_len)`), folded into `snap_prenorm` slot 12. Addressing
    // mirrors `ingest_ctx_rows`'s own `thc_local_off` computation exactly:
    // local row 0 for the newly-ingested range is `valid - thc_row_base` —
    // 0 in windowed mode (`thc_row_base == valid`), `valid` in absolute mode
    // (`thc_row_base == 0`). Only supported for `ThcRef::Bf16` (DFlash2's
    // production windowed-thc path, the only caller that ever runs with
    // `snap_round == 2` and level >= 4); `ThcRef::F32` (DSpark/DFlash1) is
    // silently skipped rather than adding an F32->u16 cast path no caller
    // needs. See `DFlashRoundScratch::snap_prenorm`'s doc. Async only — no
    // sync, no D2H.
    if crate::spec_decode::dflash2::df2_snap_level() >= 4 && round.snap_round == 2 {
        if let Some(pbuf) = round.snap_prenorm.as_ref() {
            let new_rows = ctx_len.saturating_sub(valid);
            if new_rows > 0 {
                if let ThcRef::Bf16(buf) = &target_hidden_cat {
                    let local_row0 = valid - thc_row_base;
                    let off = local_row0 * n_extract * hidden;
                    let extent = (new_rows * n_extract * hidden) as i64;
                    unsafe {
                        laiath_kernels::gpu::dev_hash_u16(
                            buf.as_ptr().add(off), extent, pbuf.as_mut_ptr(), 12,
                        );
                    }
                }
            }
        }
    }

    // Initialise the residual stream with the input embedding via a
    // direct USM device-to-device copy — no host bounce.
    //
    // The layer-0 `input_norm` below reads `hidden_f32` with nothing but this
    // copy in between, so it depends on `_async` genuinely ordering the copy
    // before the next kernel on the in-order queue. That holds because
    // `laiath_gpu_memcpy_d2d_async` enqueues an ordered copy KERNEL rather
    // than a raw `queue.memcpy` — see its comment in `gpu_runtime.cpp`. A raw
    // discarded-event `memcpy` did NOT order correctly on Linux / B70, which
    // made the norm silently normalise the previous round's leftover residual
    // and collapsed DFlash2 accept length; `LAIATH_ASYNC_MEMCPY_RAW=1`
    // restores that broken behaviour and reproduces the collapse here.
    {
        let bytes = (q_len * hidden * std::mem::size_of::<f32>()) as i64;
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                round.hidden_f32.as_mut_ptr() as *mut u8,
                noise_embedding.as_ptr() as *const u8,
                bytes,
            )
        };
        if rc != 0 { bail!("init residual d2d memcpy failed"); }
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): rounds 1-2 pre-norm input chain,
    // taps P2 (`hid_pre`) and P3 (`weight`) — hash `round.hidden_f32`
    // immediately after the residual-init D2D copy above completes (is
    // enqueued) and BEFORE the layer-0 `input_norm` kernel
    // (`laiath_esimd_rms_norm_bf16_out`, below) reads it, plus the layer-0
    // `input_norm` weight itself. See `DFlashRoundScratch::snap_prenorm`'s
    // doc. Async only (`dev_hash_u16`) — no sync, no D2H.
    if crate::spec_decode::dflash2::df2_snap_enabled() && round.snap_round <= 2 {
        if let Some(pbuf) = round.snap_prenorm.as_ref() {
            let base = ((round.snap_round - 1) * 6) as i32;
            laiath_kernels::gpu::dev_hash_u16(
                round.hidden_f32.as_ptr() as *const u16,
                (q_len * hidden * 2) as i64,
                pbuf.as_mut_ptr(), base + 1,
            );
            laiath_kernels::gpu::dev_hash_u16(
                weights.layers[0].input_norm.as_ptr() as *const u16,
                (hidden * 2) as i64,
                pbuf.as_mut_ptr(), base + 2,
            );
        }
    }

    // -----------------------------------------------------------------------
    // Per-layer loop (noise/query/attention/MLP only — ctx ingest is done
    // above via `ingest_ctx_rows`)
    // -----------------------------------------------------------------------

    // ADR-016 Change 3: `k_full_f32`/`v_full_f32` are sized
    // `(chunk_t+max_q_len)` rows; this round's noise (`K_noise`/`V_noise`)
    // rows live at the FIXED local offset `chunk_t` (past the ctx-ingest
    // slab region), not at the old ctx_len-dependent absolute offset.
    let noise_local_off = (round.chunk_t * n_kv * hd) as isize;

    // ADR-015: layer 0's `input_norm` is the ONLY norm left standalone. Every
    // other norm in this forward is now the second half of a fused
    // residual-add + RMSNorm launch (see the two fuse sites in the loop
    // below), so layers >=1 have their `input_norm` computed at the END of
    // the PREVIOUS iteration, together with that iteration's MLP residual
    // add. This mirrors the shipped Qwen decode/verify pattern
    // (`forward/qwen/decode.rs`, "layers >=1 is done by
    // laiath_fused_add_rms_norm_bf16").
    let n_draft_layers = weights.layers.len();
    if n_draft_layers == 0 {
        bail!("dflash_forward: draft has zero layers");
    }
    // Diagnostic only (LAIATH_DFLASH2_SNAP): lazily allocate the per-layer
    // snapshot arena on first use. See `DFlashRoundScratch::snap_buf`'s doc.
    if crate::spec_decode::dflash2::df2_snap_level() >= 2 && round.snap_buf.is_none() {
        let elems = DF2_SNAP_MAX_ROUNDS * n_draft_layers * round.max_q_len * hidden;
        round.snap_buf = Some(
            _gpu.alloc::<f32>(elems)
                .map_err(|e| anyhow!("dflash snap_buf alloc ({elems} elems): {e:?}"))?,
        );
    }

    // q4m_dec G3 (`LAIATH_G3_NORM_MT=1`): 8-thread-per-row norm (was ~19 us at 1 thread per row); draft-only.
    let mt_done = g3_norm_mt() && unsafe {
        elementwise::df2_fuse::rms_norm_mt(
            round.hidden_f32.as_ptr(), weights.layers[0].input_norm.as_ptr(), std::ptr::null_mut(),
            round.norm1_bf16.as_mut_ptr(), q_len as i32, hidden as i32, eps,
        )
    } == 0;
    if !mt_done {
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_bf16_out(
                round.hidden_f32.as_ptr(), weights.layers[0].input_norm.as_ptr(),
                round.norm1_bf16.as_mut_ptr(), q_len as i32, hidden as i32, eps,
            )
        };
        if rc != 0 { bail!("layer 0 input_norm_bf16_out failed"); }
    }

    // Diagnostic (LAIATH_DFLASH2_SNAP): rounds 1-2 pre-norm chain, tap P4
    // (`n1`) — hash layer-0 `input_norm`'s OUTPUT (`round.norm1_bf16`),
    // immediately after it is written above. See
    // `DFlashRoundScratch::snap_prenorm`'s doc. Async only (`dev_hash_u16`)
    // — no sync, no D2H.
    if crate::spec_decode::dflash2::df2_snap_enabled() && round.snap_round <= 2 {
        if let Some(pbuf) = round.snap_prenorm.as_ref() {
            let base = ((round.snap_round - 1) * 6) as i32;
            laiath_kernels::gpu::dev_hash_u16(
                round.norm1_bf16.as_ptr(), (q_len * hidden) as i64,
                pbuf.as_mut_ptr(), base + 3,
            );
        }
    }

    // Muse-Glimmer drafter route (`run_proj_mg_q4k`): the packed-input scratch, allocated on first use.
    if round.mg_draft_q4k && round.mg_draft_pk.is_none() {
        let elems = 16 * hidden.max(intermediate).max(n_h * hd);
        round.mg_draft_pk = Some(
            _gpu.alloc::<u16>(elems).map_err(|e| anyhow!("dflash mg_draft_pk alloc ({elems} elems): {e:?}"))?,
        );
    }

    for (li, layer) in weights.layers.iter().enumerate() {
        // --- 1. input_norm: already in `round.norm1_bf16` — written by the
        //     hoisted launch above (layer 0) or by the previous iteration's
        //     fused MLP-residual-add + next-input_norm launch (layers >=1).

        // Diagnostic (LAIATH_DFLASH2_SNAP): layer-entry input snapshot — hash
        // of `hidden_f32`/`norm1_bf16`/`input_norm` weight at the TOP of this
        // iteration, before `conv_prepare`/the q/k/v projections run for
        // layer `li`. Async only (`dev_hash_u16`) — no sync, no D2H.
        //
        // READ THIS BEFORE TRUSTING `hid` AT `li == 0`. For layer 0 the
        // `input_norm` launch is HOISTED above this loop (see the ADR-015
        // comment and the `laiath_esimd_rms_norm_bf16_out` call before the
        // loop), so at `li == 0` this tap reads `hidden_f32` AFTER the norm
        // has already consumed it — it is NOT a witness of what the norm
        // actually read. During the accept-collapse investigation this tap
        // reported a bit-identical `hid` while `n1` took five different
        // values across nine runs, which looks like a nondeterministic
        // RMSNorm kernel and is not: the copy feeding `hidden_f32` had not
        // landed when the norm ran, and had landed by the time this tap ran.
        // The genuinely pre-norm witness is tap P2 (`hidpre`) above, which is
        // why P2 exists separately. For `li >= 1` there is no hoisting and
        // `hid` is an honest layer-entry reading.
        if crate::spec_decode::dflash2::df2_snap_enabled() {
            if let Some(ibuf) = round.snap_inhash.as_ref() {
                let r = round.snap_round;
                if r >= 1 && r <= DF2_SNAP_MAX_ROUNDS {
                    let base = (((r - 1) * n_draft_layers + li) * DF2_SNAP_INHASH_SLOTS) as i32;
                    // +0 hid : hidden_f32 at this tap (every li)
                    // +1 n1  : round.norm1_bf16 at this tap (every li)
                    // +2 w   : weights.layers[li].input_norm (f32 -> u16, count x2)
                    laiath_kernels::gpu::dev_hash_u16(
                        round.hidden_f32.as_ptr() as *const u16, (q_len * hidden * 2) as i64,
                        ibuf.as_mut_ptr(), base,
                    );
                    round.snap_tap_writes[base as usize] += 1;
                    laiath_kernels::gpu::dev_hash_u16(
                        round.norm1_bf16.as_ptr(), (q_len * hidden) as i64,
                        ibuf.as_mut_ptr(), base + 1,
                    );
                    round.snap_tap_writes[(base + 1) as usize] += 1;
                    laiath_kernels::gpu::dev_hash_u16(
                        layer.input_norm.as_ptr() as *const u16, (hidden * 2) as i64,
                        ibuf.as_mut_ptr(), base + 2,
                    );
                    round.snap_tap_writes[(base + 2) as usize] += 1;
                }
            }
        }

        // Diagnostic (LAIATH_DFLASH2_SNAP): one hash of layer 0's norm output
        // buffer (`norm1_bf16`). See `DFlashRoundScratch::snap_altout`'s doc.
        if li == 0 && crate::spec_decode::dflash2::df2_snap_enabled() {
            if let Some(abuf) = round.snap_altout.as_ref() {
                let r = round.snap_round;
                if r >= 1 && r <= DF2_SNAP_MAX_ROUNDS {
                    laiath_kernels::gpu::dev_hash_u16(
                        round.norm1_bf16.as_ptr(), (q_len * hidden) as i64, abuf.as_mut_ptr(), (r - 1) as i32,
                    );
                }
            }
        }

        let norm1_in: &DeviceBuffer<u16> = &round.norm1_bf16;

        // --- ADR-009 §12 task 9, site 1: GroupedDynamicCausalConv "prepare"
        //     on the input_norm output, BEFORE it feeds the noise-side q/k/v
        //     projections below. `None` for DFlash1/DSpark — no-op. Only the
        //     noise-side `norm1_bf16` is touched here; `tfused_bf16` (the
        //     ctx-side k_ctx/v_ctx source) is never conv'd (ADR-009 A17/R5).
        //     ADR-010 §2.2: writes into `conv.prep_out_bf16` (distinct buffer,
        //     never in-place) — `noise_src_ptr` below picks it up for the
        //     downstream projections.
        if let Some(conv) = round.conv_scratch.as_ref() {
            let conv_proj = layer.attn_conv_proj.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_proj missing"))?;
            let base = layer.attn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_base missing"))?;
            conv_prepare(
                conv, conv_proj, base,
                norm1_in, &conv.prep_out_bf16, q_len, hidden,
                host_conv_oracle, _gpu,
            )?;
        }
        let noise_src_ptr: *const u16 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.prep_out_bf16.as_ptr(),
            None => norm1_in.as_ptr(),
        };

        // --- 2. Q / K_ctx / K_noise / V_ctx / V_noise projections (BF16 × BF16 → F32) ---
        // All HF weights are stored `[out, in]` — use `_bt` matmul. `k` is the
        // input width of `a`/`w`, explicit per call site because it is NOT
        // always `hidden`: `o_proj`'s input is the attention output at width
        // `n_h*hd`, which only happens to equal `hidden` for DSpark/DFlash1
        // (40*128==5120) and diverges for DFlash2 (32*128=4096 != 5120). See
        // ADR-009 §5.5 / R1.
        // ADR-011: every projection may be Q4_K/Q6_K SOA-resident (DFlash2)
        // or BF16-resident (DFlash1/DSpark, always) -- `run_proj_quant`
        // handles both, plus the large-M arm the ctx-side k/v projections
        // need (Phase B).
        let run_proj_kq = |a: *const u16, w: &DFlashProjWeight, c: *mut f32,
                           m: usize, k: usize, n_out: usize, name: &str| -> Result<()> {
            // `with_context` (not a formatted `name`) so the per-layer prefix
            // costs no host allocation on the success path -- ADR-010 removed
            // all per-round host work from this loop and this runs 8x/layer.
            run_proj_quant(a, w, c, m, k, n_out, name)
                .with_context(|| format!("layer {li}"))
        };

        // q4m_dec G4 (`LAIATH_G4_QKV_JT=1`): q + k/v noise projections in one job-table launch (bit-identical).
        let qkv_done = !round.mg_draft_q4k && g4_qkv_jt() && {
            let kp = unsafe { round.k_full_f32.as_mut_ptr().offset(noise_local_off) };
            let vp = unsafe { round.v_full_f32.as_mut_ptr().offset(noise_local_off) };
            match (g4_jt_single(&layer.q_proj, round.q_f32.as_mut_ptr(), n_h * hd, hidden),
                   g4_jt_pair(&layer.k_proj, &layer.v_proj, kp, vp, n_kv * hd, hidden)) {
                (Some(jq), Some(jkv)) => g4_jt_run(&[jq, jkv], noise_src_ptr, q_len, hidden),
                _ => false,
            }
        };
        if round.mg_draft_q4k {
            // Muse-Glimmer drafter: Q, K_noise, V_noise from one packed copy of the noise input (same outputs and
            // offsets as the shared route below).
            run_proj_mg_q4k(
                round.mg_draft_pk.as_ref(), noise_src_ptr,
                &[
                    (&layer.q_proj, round.q_f32.as_mut_ptr(), n_h * hd, "q_proj"),
                    (&layer.k_proj, unsafe { round.k_full_f32.as_mut_ptr().offset(noise_local_off) }, n_kv * hd, "k_proj noise"),
                    (&layer.v_proj, unsafe { round.v_full_f32.as_mut_ptr().offset(noise_local_off) }, n_kv * hd, "v_proj noise"),
                ],
                q_len, hidden,
            ).with_context(|| format!("layer {li}"))?;
        } else if !qkv_done {
        // Q — just the noise path.
        run_proj_kq(
            noise_src_ptr,
            &layer.q_proj,
            round.q_f32.as_mut_ptr(),
            q_len, hidden, n_h * hd, "q_proj",
        )?;

        // K_noise / V_noise: written at the FIXED local offset
        // `noise_local_off` (ADR-016 Change 3 — was the ctx_len-dependent
        // absolute `ctx_len * n_kv * hd` offset pre-Change-3; ctx ingest is
        // now handled entirely above by `ingest_ctx_rows`, so this is the
        // ONLY k_full_f32/v_full_f32 write left in the per-layer loop).
        run_proj_pair_quant(
            noise_src_ptr,
            &layer.k_proj, &layer.v_proj,
            unsafe { round.k_full_f32.as_mut_ptr().offset(noise_local_off) },
            unsafe { round.v_full_f32.as_mut_ptr().offset(noise_local_off) },
            q_len, hidden, n_kv * hd, "k_proj noise", "v_proj noise",
        ).with_context(|| format!("layer {li}"))?;
        }

        // q4m_dec D (`LAIATH_DF2_FUSE`): q/k norm in ONE launch + rope and every bf16 store (q, k/v -> ctx cache, and
        // k/v -> block scratch on the block-causal path) in ONE launch; bit-identical to the 9-launch chain below.
        let cache_dst_off = ((ctx_len - ctx.cache_base) * hd) as isize;
        let fused_noise = df2_fuse_on() && round.yarn.is_none() && rope_dim == hd && {
            let causal = cfg.is_causal == Some(true);
            let blk_stride = (q_len * hd) as i32;
            let rc = unsafe {
                elementwise::df2_fuse::rms_norm2(
                    round.q_f32.as_mut_ptr(), layer.q_norm.as_ptr(), (q_len * n_h) as i32,
                    round.k_full_f32.as_mut_ptr().offset(noise_local_off), layer.k_norm.as_ptr(), (q_len * n_kv) as i32,
                    hd as i32, eps,
                )
            };
            if rc != 0 { bail!("layer {li} df2 fused q/k norm failed (rc={rc})"); }
            let rc = unsafe {
                elementwise::df2_fuse::rope_tr(
                    round.q_f32.as_ptr(), round.q_bf16.as_mut_ptr(), n_h as i32, (q_len * hd) as i32,
                    round.k_full_f32.as_ptr().offset(noise_local_off),
                    ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                    if causal { round.k_exp.as_mut_ptr() } else { std::ptr::null_mut() },
                    round.v_full_f32.as_ptr().offset(noise_local_off),
                    ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                    if causal { round.v_exp.as_mut_ptr() } else { std::ptr::null_mut() },
                    n_kv as i32, q_len as i32, hd as i32, rope_dim as i32,
                    ctx.kv_head_stride as i32, blk_stride, rope_theta, ctx_len as i32,
                )
            };
            if rc != 0 { bail!("layer {li} df2 fused rope/transpose failed (rc={rc})"); }
            true
        };
        if !fused_noise {
            // --- 3. Per-head q_norm and k_norm (RMSNorm on head_dim) ---
            // Q: [q_len, n_h, hd] treated as [q_len*n_h, hd] for RMSNorm.
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    round.q_f32.as_ptr(), layer.q_norm.as_ptr(),
                    round.q_f32.as_mut_ptr(),
                    (q_len * n_h) as i32, hd as i32, eps,
                )
            };
            if rc != 0 { bail!("layer {li} q_norm failed"); }

            // K: restricted to this call's noise segment (`q_len` rows at
            // `noise_local_off`) — ctx rows were already normed inside
            // `ingest_ctx_rows` above. ADR-016 Change 3: this is a SEPARATE
            // launch from the ctx k_norm (was one combined launch over
            // `[valid, kv_len)` pre-Change-3); RMSNorm is a per-row-independent
            // op (the reduction is over `hd` within a row, not across rows), so
            // splitting the combined range into two disjoint-range launches is
            // expected to produce bit-identical results per row.
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    round.k_full_f32.as_ptr().offset(noise_local_off), layer.k_norm.as_ptr(),
                    round.k_full_f32.as_mut_ptr().offset(noise_local_off),
                    (q_len * n_kv) as i32, hd as i32, eps,
                )
            };
            if rc != 0 { bail!("layer {li} k_norm failed"); }

            // --- 4. Asymmetric RoPE on Q (pos_offset = ctx_len) and K
            //         (pos_offset = ctx_len, this call's noise rows only). ---
            // Takes the YaRN inv-freq-table kernel when `round.yarn` is Some
            // (DSpark draft: rope_type=yarn, factor=32, orig_max_pos=8192), else
            // the plain scalar-theta kernel. ADR-008 §5.7-1 / risk R2.
            unsafe {
                rope_asymmetric_maybe_yarn(
                    round.yarn.as_ref(), round.q_f32.as_mut_ptr(),
                    q_len, n_h, hd, rope_dim, rope_theta, ctx_len,
                )
            }.map_err(|e| anyhow!("layer {li} q rope failed: {e}"))?;
            unsafe {
                rope_asymmetric_maybe_yarn(
                    round.yarn.as_ref(), round.k_full_f32.as_mut_ptr().offset(noise_local_off),
                    q_len, n_kv, hd, rope_dim, rope_theta, ctx_len,
                )
            }.map_err(|e| anyhow!("layer {li} k rope failed: {e}"))?;

            // --- 5. Transpose + cast F32 [T, H, D] → BF16 [H, T, D] ---
            // Q → round.q_bf16 [n_h, q_len, hd]
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.q_f32.as_ptr(), round.q_bf16.as_mut_ptr(),
                    q_len as i32, n_h as i32, hd as i32, (q_len * hd) as i32,
                )
            };
            if rc != 0 { bail!("layer {li} q transpose failed"); }

            // K/V (noise rows only — ctx rows were already appended by
            // `ingest_ctx_rows` above, clamped to `[cache_write_start,
            // ctx_len)`) → persistent per-layer cache [n_kv, cache_rows (FIXED
            // stride), hd], at absolute rows `[ctx_len, kv_len)` = this call's
            // `q_len` noise rows. `dst` is offset by `(ctx_len -
            // cache_base)*hd`; `src` reads `k_full_f32`/`v_full_f32` at the
            // FIXED local `noise_local_off` (ADR-016 Change 3-into-Change-4
            // coupling fix: was `cache_src_row_off = cache_write_start * n_kv *
            // hd`, an ABSOLUTE offset into what was then a `max_ctx_len`-sized
            // buffer — now local, since the noise segment always lives at
            // `noise_local_off` regardless of `ctx_len`).
                let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.k_full_f32.as_ptr().offset(noise_local_off),
                    ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                    q_len as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
                )
            };
            if rc != 0 { bail!("layer {li} k transpose failed"); }

            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.v_full_f32.as_ptr().offset(noise_local_off),
                    ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                    q_len as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
                )
            };
            if rc != 0 { bail!("layer {li} v transpose failed"); }
        }

        // --- 6. GQA expansion n_kv → n_h. Reads the windowed range
        //         `[win_start, kv_len)` from the fixed-stride cache — the
        //         `win_start*hd` pointer offset lands on absolute row
        //         `win_start` in every head's fixed-stride segment (ADR-009
        //         §4.3 union slice). This step stays O(kv_len_win) per call
        //         by design (repeat_kv needs packed, non-strided output; a
        //         known, accepted Phase-2-deferred limitation). ---
        // `win_eff` (floor-clamped window start) keeps both lines non-negative for the causal
        // arm too: the helper already checked `cache_base <= win_eff <= ctx_len`.
        let kv_len_win = kv_len - sc.win_eff;
        // ADR-016 Change 4: local-indexed the same way as `cache_dst_off`.
        let cache_src_off = ((sc.win_eff - ctx.cache_base) * hd) as isize;
        let mut attn_thd_done = false;
        // DFlash2 block-causal drafter (task 12-11 C-ATTN): ONE fast-kernel launch
        // (hd128, 16/2 heads, q_len 8, exact 2048 window). No fallback on rc != 0.
        if cfg.is_causal == Some(true) {
            if cfg.sliding_window != Some(2048) {
                bail!("layer {li} block-causal draft attention supports only sliding_window == Some(2048) \
                       (got {:?})", cfg.sliding_window);
            }
            if !(hd == 128 && n_h == 16 && n_kv == 2 && q_len == 8) {
                bail!("layer {li} block-causal draft attention supports only hd128 16/2 heads q_len 8 \
                       (got hd={hd} n_h={n_h} n_kv={n_kv} q_len={q_len})");
            }
            let scale = 1.0f32 / (hd as f32).sqrt();
            // Block K/V as [n_kv, q_len, hd] bf16 (kernel's k_blk/v_blk layout); k_exp/v_exp
            // are unused scratch in this branch and are large enough.
            let blk_stride = (q_len * hd) as i32;
            if !fused_noise {
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.k_full_f32.as_ptr().offset(noise_local_off),
                    round.k_exp.as_mut_ptr(),
                    q_len as i32, n_kv as i32, hd as i32, blk_stride,
                )
            };
            if rc != 0 { bail!("layer {li} k block transpose failed"); }
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.v_full_f32.as_ptr().offset(noise_local_off),
                    round.v_exp.as_mut_ptr(),
                    q_len as i32, n_kv as i32, hd as i32, blk_stride,
                )
            };
            if rc != 0 { bail!("layer {li} v block transpose failed"); }
            }
            // One-session device pointer arrays: entry `li` / `n_layers + li` of the
            // per-layer ctx-base table, uploaded only when a base changed (t267).
            let n_ctx_layers = ctx.k_ctx_cache.len();
            if round.attn_ptr_cache.df2_ctx_ptrs.len() < 2 * n_ctx_layers || li >= n_ctx_layers {
                bail!("layer {li} df2 ctx ptr table holds {} entries, need {}",
                      round.attn_ptr_cache.df2_ctx_ptrs.len(), 2 * n_ctx_layers);
            }
            let want_sig: Vec<u64> = ctx.k_ctx_cache.iter().map(|b| b.as_ptr() as u64)
                .chain(ctx.v_ctx_cache.iter().map(|b| b.as_ptr() as u64))
                .collect();
            if round.attn_ptr_cache.df2_ctx_sig != want_sig {
                round.attn_ptr_cache.df2_ctx_ptrs.copy_from_host(&want_sig)
                    .map_err(|e| anyhow!("layer {li} df2 ctx ptr table upload: {e:?}"))?;
                round.attn_ptr_cache.df2_ctx_sig = want_sig;
            }
            let ptr_base = round.attn_ptr_cache.df2_ctx_ptrs.as_ptr() as *const *const u16;
            if g3_attn_thd() && !debug_enabled {
                unsafe { laiath_kernels::attention::laiath_df2_attn_set_thd_out(round.attn_out_bf16.as_mut_ptr()) };
                attn_thd_done = true;
            }
            let rc = unsafe {
                laiath_kernels::attention::laiath_esimd_df2_draft_attn_splitkv(
                    round.q_bf16.as_ptr(), round.attn_out_htd.as_mut_ptr(),
                    round.k_exp.as_ptr(), round.v_exp.as_ptr(),
                    1, q_len as i32, n_h as i32, n_kv as i32, hd as i32, scale,
                    ptr_base.add(li),
                    ptr_base.add(n_ctx_layers + li),
                    std::ptr::null(),
                    sc.ctx_len_t as i32, sc.win_start_t as i32, sc.cache_base_t as i32, ctx.kv_head_stride as i32,
                    DF2_DRAFT_ATTN_NSPLIT, DF2_DRAFT_ATTN_KV_CHUNK_TILES,
                )
            };
            if rc != 0 {
                bail!("layer {li} df2_draft_attn_splitkv (block-causal draft) failed (rc={rc})");
            }
            crate::model::kernels::kernel_tier_once("df2_draft_attn", "bf16", "fast");
        } else {
        // DSpark GQA-native path: one split-KV flash kernel reads the n_kv-head cache directly
        // (no repeat_kv, no f32 score round-trip). Shape-gated; any other shape (or rc != 0,
        // or LAIATH_DSPARK_GQA_NATIVE=0) falls through to the repeat_kv + oneDNN chain below.
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut gqa_native_done = false;
        if hd == 256 && n_kv > 0 && n_h % n_kv == 0 && (n_h / n_kv) * q_len <= 64
            && kv_len_win > 0 && dflash_gqa_native_enabled()
        {
            let rc = unsafe {
                laiath_kernels::attention::laiath_esimd_gqa_nc_native(
                    round.q_bf16.as_ptr(),
                    ctx.k_ctx_cache[li].as_ptr().offset(cache_src_off),
                    ctx.v_ctx_cache[li].as_ptr().offset(cache_src_off),
                    round.attn_out_htd.as_mut_ptr(),
                    q_len as i32, kv_len_win as i32,
                    n_h as i32, n_kv as i32, hd as i32,
                    scale, ctx.kv_head_stride as i64,
                )
            };
            gqa_native_done = rc == 0;
        } else if hd == 128 && ((n_h == 32 && n_kv == 2) || (n_h == 24 && n_kv == 8))
            && q_len >= 1 && q_len <= 8
            && kv_len_win > 0 && dflash_gqa_native_enabled()
        {
            // MiniCPM5 DSpark draft (hd128, group 16): hd128 sibling of the native kernel.
            // rc != 0 (unsupported shape / failure) falls through to the chain below.
            let rc = unsafe {
                laiath_kernels::attention::laiath_esimd_gqa_nc_native_hd128(
                    round.q_bf16.as_ptr(),
                    ctx.k_ctx_cache[li].as_ptr().offset(cache_src_off),
                    ctx.v_ctx_cache[li].as_ptr().offset(cache_src_off),
                    round.attn_out_htd.as_mut_ptr(),
                    q_len as i32, kv_len_win as i32,
                    n_h as i32, n_kv as i32, hd as i32,
                    scale, ctx.kv_head_stride as i64,
                )
            };
            gqa_native_done = rc == 0;
            crate::model::kernels::kernel_tier_once("df2_draft_attn", "bf16", if rc == 0 { "fast" } else { "fallback" });
        }
        if !gqa_native_done {
        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                ctx.k_ctx_cache[li].as_ptr().offset(cache_src_off), round.k_exp.as_mut_ptr(),
                n_kv as i32, n_h as i32, kv_len_win as i32, hd as i32, ctx.kv_head_stride as i32,
            )
        };
        if rc != 0 { bail!("layer {li} k gqa expand failed"); }
        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                ctx.v_ctx_cache[li].as_ptr().offset(cache_src_off), round.v_exp.as_mut_ptr(),
                n_kv as i32, n_h as i32, kv_len_win as i32, hd as i32, ctx.kv_head_stride as i32,
            )
        };
        if rc != 0 { bail!("layer {li} v gqa expand failed"); }

        // --- 7. Non-causal GQA cross-attention ---
        // Output: round.attn_out_htd [n_h, q_len, hd] F32
        let rc = unsafe {
            laiath_kernels::attention::laiath_gqa_attention_noncausal(
                round.q_bf16.as_ptr(),
                round.k_exp.as_ptr(),
                round.v_exp.as_ptr(),
                round.attn_out_htd.as_mut_ptr(),
                q_len as i32, kv_len_win as i32,
                n_h as i32, n_kv as i32, hd as i32,
                scale,
            )
        };
        if rc != 0 { bail!("layer {li} gqa_attention_noncausal failed"); }
        }
        }

        // --- 8. Transpose back [H, T, D] → [T, H*D] BF16 + o_proj ---
        // q4m_dec G3 (`LAIATH_G3_ATTN_THD=1`): the split-KV merge already stored bf16 [T, H*D] (bitwise).
        if !attn_thd_done {
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                round.attn_out_htd.as_ptr(), round.attn_out_bf16.as_mut_ptr(),
                n_h as i32, q_len as i32, hd as i32,
            )
        };
        if rc != 0 { bail!("layer {li} attn out transpose failed"); }
        }

        // o_proj's input is the attention output at width `n_h*hd`, NOT
        // `hidden` — the two only coincide for DSpark/DFlash1 (ADR-009 R1).
        if round.mg_draft_q4k {
            run_proj_mg_q4k(
                round.mg_draft_pk.as_ref(), round.attn_out_bf16.as_ptr(),
                &[(&layer.o_proj, round.o_proj_out_f32.as_mut_ptr(), hidden, "o_proj")],
                q_len, n_h * hd,
            ).with_context(|| format!("layer {li}"))?;
        } else {
        run_proj_kq(
            round.attn_out_bf16.as_ptr(),
            &layer.o_proj,
            round.o_proj_out_f32.as_mut_ptr(),
            q_len, n_h * hd, hidden, "o_proj",
        )?;
        }

        // --- ADR-009 §12 task 9, site 2: GroupedDynamicCausalConv "finish"
        //     on the o_proj output, using `conv.dyn_f32`'s phase-1 half
        //     (still device-resident from site 1's `prepare()` call) —
        //     writes into `conv.fin_out_f32` (distinct buffer). `None` for
        //     DFlash1/DSpark — no-op.
        // q4m_dec D (`LAIATH_DF2_FUSE`): conv finish + residual add + post_attn_norm in ONE launch (bit-identical).
        // NOT bit-identical yet (ULT 12-22: hidden off by a few ulp on rows t >= 1) and only ~1.3 us/site faster: separate
        // opt-in `LAIATH_DF2_FUSE_CONV=1`, default off.
        let fuse_conv = df2_fuse_on() && laiath_diag::diag_env!("LAIATH_DF2_FUSE_CONV").is_ok_and(|v| v == "1")
            && !host_conv_oracle && !debug_enabled && round.conv_scratch.is_some();
        let mut attn_fused = false;
        if fuse_conv {
            let conv = round.conv_scratch.as_ref().unwrap();
            let base = layer.attn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_base missing"))?;
            let rc = unsafe {
                elementwise::df2_fuse::conv_add_rms_norm_bf16out(
                    round.hidden_f32.as_mut_ptr(), round.o_proj_out_f32.as_ptr(), conv.dyn_f32.as_ptr(), base.as_ptr(),
                    layer.post_attn_norm.as_ptr(), round.norm2_bf16.as_mut_ptr(),
                    q_len as i32, hidden as i32, conv.group_size as i32, conv.kernel_size as i32, eps,
                )
            };
            attn_fused = rc == 0;
        }
        if !attn_fused {
        if let Some(conv) = round.conv_scratch.as_ref() {
            let base = layer.attn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_base missing"))?;
            conv_finish(
                conv, base, &round.o_proj_out_f32, &conv.fin_out_f32, q_len, hidden,
                host_conv_oracle,
            )?;
        }
        let attn_residual_src_ptr: *const f32 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.fin_out_f32.as_ptr(),
            None => round.o_proj_out_f32.as_ptr(),
        };

        // --- 9. ADR-015 fuse site A: attn residual (`hidden += o_proj_out`,
        //     or the conv-finished replacement) + `post_attn_norm` -> BF16,
        //     in ONE launch. Replaces `laiath_esimd_add` followed by
        //     `laiath_esimd_rms_norm_bf16_out`: the separate add wrote the
        //     whole f32 `hidden` to DRAM and the norm immediately re-read it.
        //     `hidden_f32` still receives the post-add value (bit-identical to
        //     the separate add), so the debug capture below and the next fuse
        //     site both see exactly what they saw pre-fuse.
        let rc = unsafe {
            elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                round.hidden_f32.as_mut_ptr(), attn_residual_src_ptr,
                layer.post_attn_norm.as_ptr(),
                round.norm2_bf16.as_mut_ptr(),
                q_len as i32, hidden as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {li} fused attn-residual + post_attn_norm failed"); }
        }

        // Debug: snapshot post-attn hidden. Gated on `LAIATH_DFLASH_DEBUG`
        // to keep the fast path free of D2H roundtrips in production.
        if debug_enabled {
            let mut host = vec![0f32; q_len * hidden];
            round.hidden_f32.copy_to_host(&mut host)
                .map_err(|e| anyhow!("layer {li} post_attn d2h: {e:?}"))?;
            round.debug_layer_post_attn[li].copy_from_host(&host)
                .map_err(|e| anyhow!("layer {li} post_attn h2d: {e:?}"))?;
        }

        // --- ADR-009 §12 task 9, site 3: GroupedDynamicCausalConv "prepare"
        //     on the post_attn_norm output, BEFORE it feeds gate/up_proj
        //     below. `None` for DFlash1/DSpark — no-op. ADR-010 §2.2: writes
        //     into `conv.prep_out_bf16`, reusing the same buffer site 1
        //     used earlier in this layer — safe because site 1's noise
        //     projections above have already fully consumed it.
        if let Some(conv) = round.conv_scratch.as_ref() {
            let conv_proj = layer.ffn_conv_proj.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_proj missing"))?;
            let base = layer.ffn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_base missing"))?;
            conv_prepare(
                conv, conv_proj, base,
                &round.norm2_bf16, &conv.prep_out_bf16, q_len, hidden,
                host_conv_oracle, _gpu,
            )?;
        }
        let mlp_src_ptr: *const u16 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.prep_out_bf16.as_ptr(),
            None => round.norm2_bf16.as_ptr(),
        };

        // df2-drafter (LAIATH_DF2_GEMV_DP=1): gate/up + SwiGLU in one XMX launch writing act_bf16 directly
        // (same f32 SwiGLU formula and bf16 RNE rounding as laiath_esimd_swiglu_bf16_out). The Muse-Glimmer drafter
        // route (`mg_draft_q4k`) keeps its K-split gate/up entry and the separate SwiGLU launch.
        let gate_up_dp = !round.mg_draft_q4k && run_gate_up_swiglu_dp(
            mlp_src_ptr, &layer.gate_proj, &layer.up_proj, round.act_bf16.as_mut_ptr(), q_len, hidden, intermediate,
        );
        if !gate_up_dp {
            if round.mg_draft_q4k {
                run_proj_mg_q4k(
                    round.mg_draft_pk.as_ref(), mlp_src_ptr,
                    &[
                        (&layer.gate_proj, round.gate_f32.as_mut_ptr(), intermediate, "gate_proj"),
                        (&layer.up_proj, round.up_f32.as_mut_ptr(), intermediate, "up_proj"),
                    ],
                    q_len, hidden,
                ).with_context(|| format!("layer {li}"))?;
            } else {
                run_proj_pair_quant(
                    mlp_src_ptr,
                    &layer.gate_proj, &layer.up_proj,
                    round.gate_f32.as_mut_ptr(), round.up_f32.as_mut_ptr(),
                    q_len, hidden, intermediate, "gate_proj", "up_proj",
                ).with_context(|| format!("layer {li}"))?;
            }

            // Fused SwiGLU → BF16 (one launch, no act_f32 scratch).
            let rc = unsafe {
                elementwise::laiath_esimd_swiglu_bf16_out(
                    round.gate_f32.as_ptr(), round.up_f32.as_ptr(),
                    round.act_bf16.as_mut_ptr(),
                    (q_len * intermediate) as i32,
                )
            };
            if rc != 0 { bail!("layer {li} swiglu_bf16_out failed"); }
        }

        // down_proj maps `intermediate -> hidden`, so its K is `intermediate`,
        // not `hidden` — the same asymmetric-K situation `o_proj` has above.
        if round.mg_draft_q4k {
            run_proj_mg_q4k(
                round.mg_draft_pk.as_ref(), round.act_bf16.as_ptr(),
                &[(&layer.down_proj, round.mlp_out_f32.as_mut_ptr(), hidden, "down_proj")],
                q_len, intermediate,
            ).with_context(|| format!("layer {li}"))?;
        } else {
        run_proj_kq(
            round.act_bf16.as_ptr(),
            &layer.down_proj,
            round.mlp_out_f32.as_mut_ptr(),
            q_len, intermediate, hidden, "down_proj",
        )?;
        }

        // --- ADR-009 §12 task 9, site 4: GroupedDynamicCausalConv "finish"
        //     on the down_proj output, using `conv.dyn_f32`'s phase-1 half
        //     (still device-resident from site 3's `prepare()` call) —
        //     writes into `conv.fin_out_f32`, reusing the buffer site 2 used
        //     earlier in this layer — safe because site 2's residual add
        //     above has already fully consumed it. `None` for DFlash1/
        //     DSpark — no-op.
        // q4m_dec D (`LAIATH_DF2_FUSE`): conv finish + residual add + next input_norm in ONE launch (layers < last).
        let mut mlp_fused = false;
        if fuse_conv && li + 1 < n_draft_layers {
            let conv = round.conv_scratch.as_ref().unwrap();
            let base = layer.ffn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_base missing"))?;
            let rc = unsafe {
                elementwise::df2_fuse::conv_add_rms_norm_bf16out(
                    round.hidden_f32.as_mut_ptr(), round.mlp_out_f32.as_ptr(), conv.dyn_f32.as_ptr(), base.as_ptr(),
                    weights.layers[li + 1].input_norm.as_ptr(), round.norm1_bf16.as_mut_ptr(),
                    q_len as i32, hidden as i32, conv.group_size as i32, conv.kernel_size as i32, eps,
                )
            };
            mlp_fused = rc == 0;
        }
        if !mlp_fused {
        if let Some(conv) = round.conv_scratch.as_ref() {
            let base = layer.ffn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_base missing"))?;
            conv_finish(
                conv, base, &round.mlp_out_f32, &conv.fin_out_f32, q_len, hidden,
                host_conv_oracle,
            )?;
        }
        let mlp_residual_src_ptr: *const f32 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.fin_out_f32.as_ptr(),
            None => round.mlp_out_f32.as_ptr(),
        };

        // --- ADR-015 fuse site B: MLP residual (`hidden += mlp_out`) + the
        //     NEXT consumer's RMSNorm, in ONE launch. Two arms:
        //       * li+1 < n: the next layer's `input_norm` -> BF16
        //         `norm1_bf16` (the loop-carried fuse; the next iteration's
        //         site-1 comment above explains the hand-off).
        //       * last layer: the top-level `weights.norm` -> F32 `out_f32`,
        //         which stays F32 because `out_f32` IS this function's public
        //         return buffer (DFlash1/DSpark callers and three integration
        //         tests read it as F32). That arm uses the existing
        //         `laiath_esimd_fused_add_rms_norm_f32`, so the post-loop
        //         standalone final norm is gone.
        if li + 1 < n_draft_layers {
            let rc = unsafe {
                elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                    round.hidden_f32.as_mut_ptr(), mlp_residual_src_ptr,
                    weights.layers[li + 1].input_norm.as_ptr(),
                    round.norm1_bf16.as_mut_ptr(),
                    q_len as i32, hidden as i32, eps,
                )
            };
            if rc != 0 {
                bail!("layer {li} fused mlp-residual + layer {} input_norm failed", li + 1);
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_fused_add_rms_norm_f32(
                    round.hidden_f32.as_mut_ptr(), mlp_residual_src_ptr,
                    weights.norm.as_ptr(),
                    round.out_f32.as_mut_ptr(),
                    q_len as i32, hidden as i32, eps,
                )
            };
            if rc != 0 { bail!("layer {li} fused mlp-residual + final norm failed"); }
        }
        }

        // Diagnostic only (LAIATH_DFLASH2_SNAP): async D2D snapshot of the
        // post-residual hidden state into the per-round/per-layer arena. Zero
        // synchronization — see `spec_decode/dflash2.rs`'s module doc for the
        // non-determinism investigation this supports.
        if crate::spec_decode::dflash2::df2_snap_level() >= 2 && round.snap_buf.is_some() {
            let r = round.snap_round;
            if r >= 1 && r <= DF2_SNAP_MAX_ROUNDS {
                let buf = round.snap_buf.as_ref().unwrap();
                let slot = (r - 1) * n_draft_layers + li;
                let stride = round.max_q_len * hidden;
                let bytes = (q_len * hidden * std::mem::size_of::<f32>()) as i64;
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        buf.as_mut_ptr().add(slot * stride) as *mut u8,
                        round.hidden_f32.as_ptr() as *const u8,
                        bytes,
                    )
                };
                if rc != 0 { bail!("layer {li} snapshot d2d failed"); }
            } else if r > DF2_SNAP_MAX_ROUNDS {
                round.snap_truncated = true;
            }
        }

        // Debug: snapshot post-MLP hidden. Same gate as post-attn capture.
        if debug_enabled {
            let mut host = vec![0f32; q_len * hidden];
            round.hidden_f32.copy_to_host(&mut host)
                .map_err(|e| anyhow!("layer {li} debug d2h: {e:?}"))?;
            round.debug_layer_hidden[li].copy_from_host(&host)
                .map_err(|e| anyhow!("layer {li} debug h2d: {e:?}"))?;
        }

    }

    // The final top-level norm is no longer a standalone launch: ADR-015
    // fuse site B's last-layer arm already wrote `round.out_f32` together
    // with that layer's MLP residual add.
    crate::spec_decode::dflash2::g_ts(21);

    // Success path only: commit the watermark so the NEXT `reuse_ctx=true`
    // call can trust rows `[0, ctx_len)`. Note this commits `ctx_len`, NOT
    // `kv_len` — the noise rows above it get overwritten next round per the
    // append-only/monotonic invariant, so they must never be cached as if
    // confirmed.
    if reuse_ctx {
        ctx.valid_ctx_len = ctx_len;
        ctx.cached_thc_ptr = target_hidden_cat.identity_ptr();
    }

    Ok(&round.out_f32)
}

// ---------------------------------------------------------------------------
// ADR-018 real-batching: N-session batched draft forward.
// ---------------------------------------------------------------------------

/// N-session batched sibling of `dflash_forward`, for DFlash2's co-batched
/// draft (`dflash2_draft_step_batched`). Every session shares ONE
/// `DFlashRoundScratch` (pooled `n_slots >= n` slots — see
/// `DFlashScratchPool::split_many_mut`) but keeps its OWN `DFlashCtxCache`
/// (`ctxs`, one per session, in GROUP ORDER — session `i`'s "slot" for this
/// call's pooled-buffer addressing is its position `i` in `ctxs`/
/// `noise_embeddings`/`target_hidden_cats`/`ctx_lens`, NOT its
/// `DFlashScratchPool` ctx-tier index, which may differ round to round).
///
/// Row-generic ops (projections, RMSNorm, SwiGLU) run ONCE across all `n`
/// sessions' rows (`m_total = n * q_len`); ops that are inherently
/// per-session (RoPE's `pos_offset`, the K/V transpose into each session's
/// own `k_ctx_cache`, `repeat_kv` into that session's own `k_exp` region,
/// `GroupedDynamicCausalConv`, `ingest_ctx_rows`) stay a `for i in 0..n`
/// loop over the shared scratch's per-slot regions. Attention is ONE call to
/// the N-session kernel (`laiath_esimd_gqa_noncausal_nsess_lgrf`) instead of
/// `n` per-session oneDNN calls.
///
/// **Constraints beyond `dflash_forward`'s own** (bail loudly, never
/// silently degrade):
///   - `q_len` MUST equal `round.max_q_len` — the pooled `q_bf16`/
///     `attn_out_htd` buffers and the attention kernel's fixed per-session
///     stride (`n_q_heads*seq_q*head_dim`) both assume this. True for every
///     DFlash2 production draft call (`q_len = width = max_q_len`, see
///     `DFlashScratchPool::new`'s caller in `lib.rs`).
///   - `n <= round.n_slots()`.
///   - shape must be exactly the attention kernel's DFlash2-only gate
///     (`n_heads=32, n_kv_heads=8, head_dim=128`) — no batched-attention
///     fallback exists for other shapes.
///   - `LAIATH_DFLASH_DEBUG` per-layer capture is NOT supported here (bails
///     rather than silently skipping the capture a caller might expect).
///
/// Returns a borrow of the pooled `out_f32` buffer; session `i`'s output row
/// range is `[i * round.max_q_len() * hidden, (i+1) * round.max_q_len() * hidden)`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dflash_forward_batched<'s, 't>(
    weights: &DFlashWeights,
    noise_embeddings: &[&DeviceBuffer<f32>],
    target_hidden_cats: &[ThcRef<'t>],
    q_len: usize,
    ctx_lens: &[usize],
    reuse_ctx: bool,
    thc_relative_to_valid: bool,
    ctxs: &mut [&mut DFlashCtxCache],
    round: &'s mut DFlashRoundScratch,
    _gpu: &GpuDevice,
) -> Result<&'s DeviceBuffer<f32>> {
    use laiath_kernels::elementwise;

    let n = ctxs.len();
    if n == 0 {
        bail!("dflash_forward_batched: n_sessions == 0");
    }
    if noise_embeddings.len() != n || target_hidden_cats.len() != n || ctx_lens.len() != n {
        bail!(
            "dflash_forward_batched: mismatched per-session slice lengths (ctxs={n}, \
             noise={}, thc={}, ctx_lens={})",
            noise_embeddings.len(), target_hidden_cats.len(), ctx_lens.len(),
        );
    }
    if n > round.n_slots {
        bail!("dflash_forward_batched: n_sessions {n} exceeds round.n_slots {}", round.n_slots);
    }
    if q_len != round.max_q_len {
        bail!(
            "dflash_forward_batched: q_len {q_len} must equal round.max_q_len {} — the pooled \
             q_bf16/attn_out_htd buffers and the N-session attention kernel's fixed per-session \
             stride both assume every batched call uses q_len == max_q_len (true for DFlash2's \
             production draft call site, q_len = width = max_q_len)",
            round.max_q_len,
        );
    }
    if laiath_diag::diag_env!("LAIATH_DFLASH_DEBUG").is_ok() {
        bail!("dflash_forward_batched: LAIATH_DFLASH_DEBUG per-layer capture is not supported on the batched path");
    }

    let cfg = &weights.config;
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let n_h = cfg.n_heads;
    let n_kv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let n_extract = weights.target_layer_ids.len();
    let eps = cfg.rms_eps;
    let rope_theta = cfg.rope_theta;
    let rope_dim = cfg.rope_dim;
    let max_q_len = round.max_q_len;
    let kv_exp_len = round.kv_exp_len;

    // The N-session attention kernel's hard shape gate (ADR-018/DFlash2
    // draft shape only) — see `sdp_gqa_noncausal_nsess_lgrf.cpp`'s doc.
    // Block-causal drafter (qwen4moe DFlash2, task 12-11): the KR-D1 n-session
    // `laiath_esimd_df2_draft_attn_splitkv` entry, shape (16, 2, 128), q_len 8,
    // exact 2048 window — the same gates as the solo causal branch of `dflash_forward`.
    let causal = cfg.is_causal == Some(true);
    if causal {
        if cfg.sliding_window != Some(2048) {
            bail!(
                "dflash_forward_batched: block-causal draft attention supports only \
                 sliding_window == Some(2048) (got {:?})", cfg.sliding_window
            );
        }
        if !(hd == 128 && n_h == 16 && n_kv == 2 && q_len == 8) {
            bail!(
                "dflash_forward_batched: block-causal draft attention supports only hd128 16/2 \
                 heads q_len 8 (got hd={hd} n_h={n_h} n_kv={n_kv} q_len={q_len})"
            );
        }
    } else {
        if n_h != 32 || n_kv != 8 || hd != 128 {
            bail!(
                "dflash_forward_batched: shape (n_h={n_h}, n_kv={n_kv}, hd={hd}) doesn't match the \
                 N-session attention kernel's DFlash2-only gate (32, 8, 128) — no batched-attention \
                 fallback exists for other shapes"
            );
        }
        if q_len < 1 || q_len > 8 {
            bail!("dflash_forward_batched: q_len {q_len} outside the attention kernel's seq_q gate [1,8]");
        }
    }

    for (i, &ctx_len) in ctx_lens.iter().enumerate() {
        if ctx_len > round.max_ctx_len {
            bail!(
                "dflash_forward_batched: session {i} ctx_len {ctx_len} exceeds round.max_ctx_len {}",
                round.max_ctx_len,
            );
        }
        if noise_embeddings[i].len() < q_len * hidden {
            bail!("dflash_forward_batched: session {i} noise_embedding buffer too small for q_len*hidden");
        }
        if matches!(target_hidden_cats[i], ThcRef::F32(_)) {
            bail!(
                "dflash_forward_batched: session {i} target_hidden_cat is F32 — the batched path \
                 only supports DFlash2's BF16 thc contract (round.tcat_bf16 is never pooled)"
            );
        }
    }
    if round.tcat_bf16.is_some() {
        bail!(
            "dflash_forward_batched: scratch was allocated with a tcat_bf16 cast buffer \
             (F32-thc config) — the batched path requires the DFlash2 BF16-thc scratch \
             (`alloc_bf16_thc_pooled`)"
        );
    }

    // `conv_prepare`/`conv_finish` (the single-session helpers) are NOT
    // reused here: their device-kernel arm calls the CAUSAL convolution
    // kernel directly over however many rows they're told, with no session
    // axis — batching them naively over `m_total` rows would let the causal
    // window read across a session boundary (session i+1's row 0 would see
    // session i's tail row as its own "t-1" context), corrupting every
    // session but the first in the group. `conv_prepare_batched`/
    // `conv_finish_batched` below split this correctly: the
    // `kernel_projection` GEMM batches over `m_total` (row-generic, no
    // causal window), but the causal conv itself stays a `for i in 0..n`
    // loop, one session's `q_len` rows at a time. The host-oracle path
    // (`LAIATH_DFLASH2_HOST_CONV=1`) only exists on the single-session
    // helpers — bail here rather than silently running the (uncorrected)
    // device path when the caller asked for the oracle.
    if laiath_diag::diag_env!("LAIATH_DFLASH2_HOST_CONV").ok().as_deref() == Some("1")
        && round.conv_scratch.is_some()
    {
        bail!(
            "dflash_forward_batched: LAIATH_DFLASH2_HOST_CONV=1 (host conv oracle) is not \
             supported on the batched path — the oracle path in `conv_prepare`/`conv_finish` \
             is single-session-shaped only"
        );
    }

    // -------------------------------------------------------------------
    // Per-session bookkeeping — mirrors `dflash_forward`'s single-session
    // block (valid-ctx watermark, sliding-window rebase-on-overflow,
    // cache_write_start/win_start) verbatim, just looped per session with
    // that session's own `DFlashCtxCache`.
    // -------------------------------------------------------------------
    struct SessBook {
        valid: usize,
        win_start: usize,
        cache_write_start: usize,
        thc_row_base: usize,
        kv_len: usize,
        /// Floor-translated kernel scalars (`dflash_win_scalars`).
        ctx_len_t: usize,
        win_start_t: usize,
        cache_base_t: usize,
    }
    let mut books: Vec<SessBook> = Vec::with_capacity(n);
    for i in 0..n {
        let ctx_len = ctx_lens[i];
        let kv_len = ctx_len + q_len;
        let win_start = match cfg.sliding_window {
            Some(w) if w > 0 => ctx_len.saturating_sub(w - 1),
            _ => 0,
        };
        let ctx = &mut ctxs[i];
        let valid = if reuse_ctx
            && !ctx.cached_thc_ptr.is_null()
            && ctx.cached_thc_ptr == target_hidden_cats[i].identity_ptr()
            && ctx.valid_ctx_len <= ctx_len
        {
            ctx.valid_ctx_len
        } else {
            0
        };
        if valid == 0 {
            if ctx.win_floor > 0 {
                bail!(
                    "dflash ctx: valid_ctx_len collapsed to 0 with win_floor={} (seeded cache forwarded before ingest; session {i})",
                    ctx.win_floor
                );
            }
            ctx.cache_base = 0;
        }
        if thc_relative_to_valid
            && target_hidden_cats[i].len() < (ctx_len - valid) * n_extract * hidden
        {
            bail!(
                "dflash_forward_batched: session {i} windowed target_hidden_cat holds {} elems \
                 but this call must ingest rows [{valid},{ctx_len}) ({} elems needed)",
                target_hidden_cats[i].len(), (ctx_len - valid) * n_extract * hidden,
            );
        }
        ctx.valid_ctx_len = 0;
        ctx.cached_thc_ptr = std::ptr::null();

        if let Some(w) = cfg.sliding_window {
            if w > 0 && ctx_len >= ctx.cache_base + 2 * w {
                let old_base = ctx.cache_base;
                let live_rows = valid.saturating_sub(win_start);
                if live_rows > 0 {
                    let src_row_off = win_start - old_base;
                    let bytes = (live_rows * hd * std::mem::size_of::<u16>()) as i64;
                    for li in 0..ctx.k_ctx_cache.len() {
                        for h in 0..n_kv {
                            let head_off = (h * ctx.kv_head_stride) as isize;
                            let src_off = head_off + (src_row_off * hd) as isize;
                            let rc = unsafe {
                                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                    ctx.k_ctx_cache[li].as_mut_ptr().offset(head_off) as *mut u8,
                                    ctx.k_ctx_cache[li].as_ptr().offset(src_off) as *const u8,
                                    bytes,
                                )
                            };
                            if rc != 0 { bail!("session {i} layer {li} k_ctx_cache rebase copy failed"); }
                            let rc = unsafe {
                                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                                    ctx.v_ctx_cache[li].as_mut_ptr().offset(head_off) as *mut u8,
                                    ctx.v_ctx_cache[li].as_ptr().offset(src_off) as *const u8,
                                    bytes,
                                )
                            };
                            if rc != 0 { bail!("session {i} layer {li} v_ctx_cache rebase copy failed"); }
                        }
                    }
                }
                ctx.cache_base = win_start;
                debug_assert!(ctx.win_floor <= ctx.cache_base);
            }
        }
        let sc = dflash_win_scalars(cfg.is_causal, cfg.sliding_window, ctx_len, ctx.cache_base, ctx.win_floor)
            .with_context(|| format!("dflash_forward_batched: session {i}"))?;
        let win_start = sc.win_eff;
        let cache_write_start = valid.max(win_start);
        let thc_row_base = if thc_relative_to_valid { valid } else { 0 };
        books.push(SessBook {
            valid, win_start, cache_write_start, thc_row_base, kv_len,
            ctx_len_t: sc.ctx_len_t, win_start_t: sc.win_start_t, cache_base_t: sc.cache_base_t,
        });
    }

    // -------------------------------------------------------------------
    // Ctx ingest — inherently per-session/sequential (causal slab loop
    // against each session's own `DFlashCtxCache`); reuses the existing
    // `ingest_ctx_rows` helper via its `slot` parameter to address this
    // call's slot region of the pooled `tfused_*`/`k_full_f32`/`v_full_f32`
    // buffers.
    // -------------------------------------------------------------------
    for i in 0..n {
        ingest_ctx_rows(
            &weights.ctx_view(), &target_hidden_cats[i], books[i].thc_row_base, books[i].valid,
            ctx_lens[i], books[i].cache_write_start, ctxs[i], round, i,
        )?;
    }

    // -------------------------------------------------------------------
    // Init residual stream per session (plain D2D copy — cheap, and the
    // source buffers are `n` independent caller-owned `DeviceBuffer`s, not
    // a poolable contiguous range).
    // -------------------------------------------------------------------
    for i in 0..n {
        let dst_row = i * max_q_len;
        let bytes = (q_len * hidden * std::mem::size_of::<f32>()) as i64;
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                round.hidden_f32.as_mut_ptr().add(dst_row * hidden) as *mut u8,
                noise_embeddings[i].as_ptr() as *const u8,
                bytes,
            )
        };
        if rc != 0 { bail!("dflash_forward_batched: session {i} init residual d2d memcpy failed"); }
    }

    let m_total = n * q_len;
    // KR-P1: per-session draft row counts of the projection calls (every session runs q_len rows here). Block-causal
    // drafter (qwen4moe DFlash2) only; the non-causal drafter keeps one projection call over all m_total rows (one
    // block of m_total rows = `run_proj_quant(.., m_total, ..)`, the pre-KR-P1 route).
    let sess_rows = if causal { vec![q_len; n] } else { vec![m_total] };
    let n_draft_layers = weights.layers.len();
    if n_draft_layers == 0 {
        bail!("dflash_forward_batched: draft has zero layers");
    }

    // Block-causal path: per-layer session pointer tables + `params_dev` [n][4]
    // for the n-session KR-D1 attention entry (one table set per call, shared by
    // every layer: the ctx-cache bases and the per-session scalars do not change
    // across layers).
    let n_ctx_layers = ctxs[0].k_ctx_cache.len();
    if causal {
        for (i, c) in ctxs.iter().enumerate() {
            if c.k_ctx_cache.len() != n_ctx_layers || c.v_ctx_cache.len() != n_ctx_layers {
                bail!("dflash_forward_batched: session {i} ctx cache layer count differs from session 0");
            }
        }
        if n_ctx_layers < n_draft_layers {
            bail!("dflash_forward_batched: ctx cache holds {n_ctx_layers} layers, draft has {n_draft_layers}");
        }
        if round.attn_ptr_cache.df2b_ctx_ptrs.len() < 2 * n_ctx_layers * n
            || round.attn_ptr_cache.df2b_params.len() < 4 * n
        {
            bail!(
                "dflash_forward_batched: df2b pointer tables hold {} / {} entries, need {} / {}",
                round.attn_ptr_cache.df2b_ctx_ptrs.len(), round.attn_ptr_cache.df2b_params.len(),
                2 * n_ctx_layers * n, 4 * n,
            );
        }
        let mut want_sig: Vec<u64> = Vec::with_capacity(2 * n_ctx_layers * n);
        for li in 0..n_ctx_layers {
            for c in ctxs.iter() { want_sig.push(c.k_ctx_cache[li].as_ptr() as u64); }
        }
        for li in 0..n_ctx_layers {
            for c in ctxs.iter() { want_sig.push(c.v_ctx_cache[li].as_ptr() as u64); }
        }
        if round.attn_ptr_cache.df2b_ctx_sig != want_sig {
            round.attn_ptr_cache.df2b_ctx_ptrs.copy_from_host(&want_sig)
                .map_err(|e| anyhow!("df2b ctx ptr table upload: {e:?}"))?;
            round.attn_ptr_cache.df2b_ctx_sig = want_sig;
        }
        let mut params: Vec<i32> = Vec::with_capacity(4 * n);
        for i in 0..n {
            params.extend([
                books[i].ctx_len_t as i32, books[i].win_start_t as i32,
                books[i].cache_base_t as i32, ctxs[i].kv_head_stride as i32,
            ]);
        }
        round.attn_ptr_cache.df2b_params.copy_from_host(&params)
            .map_err(|e| anyhow!("df2b params_dev upload: {e:?}"))?;
    }

    // Layer 0's input_norm, batched across all `n` sessions' rows in one
    // launch (see `dflash_forward`'s ADR-015 doc for why this is hoisted
    // out of the loop).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_bf16_out(
            round.hidden_f32.as_ptr(), weights.layers[0].input_norm.as_ptr(),
            round.norm1_bf16.as_mut_ptr(),
            m_total as i32, hidden as i32, eps,
        )
    };
    if rc != 0 { bail!("dflash_forward_batched: layer 0 input_norm_bf16_out failed"); }

    for (li, layer) in weights.layers.iter().enumerate() {
        // --- conv "prepare" (attn side): kernel_projection GEMM batched
        //     over m_total rows, causal conv itself per-session. ---
        if let Some(conv) = round.conv_scratch.as_ref() {
            let conv_proj = layer.attn_conv_proj.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_proj missing"))?;
            let base = layer.attn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_base missing"))?;
            conv_prepare_batched(
                conv, conv_proj, base,
                &round.norm1_bf16, &conv.prep_out_bf16, n, q_len, hidden,
            )?;
        }
        let noise_src_ptr: *const u16 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.prep_out_bf16.as_ptr(),
            None => round.norm1_bf16.as_ptr(),
        };

        // --- Q / K_noise / V_noise projections over all sessions' rows (run_proj_quant_rows, KR-P1: one launch, rows = solo).
        //     K/V noise write into the DEDICATED `k_noise_f32`/`v_noise_f32`
        //     buffers (contiguous across slots — see their field doc), not
        //     the ctx-ingest-interleaved `k_full_f32`/`v_full_f32`. ---
        run_proj_quant_rows(
            noise_src_ptr, &layer.q_proj, round.q_f32.as_mut_ptr(),
            &sess_rows, hidden, n_h * hd, "q_proj",
        ).with_context(|| format!("layer {li} (batched)"))?;
        run_proj_pair_quant_rows(
            noise_src_ptr, &layer.k_proj, &layer.v_proj,
            round.k_noise_f32.as_mut_ptr(), round.v_noise_f32.as_mut_ptr(),
            &sess_rows, hidden, n_kv * hd, "k_proj noise", "v_proj noise",
        ).with_context(|| format!("layer {li} (batched)"))?;

        // --- q_norm / k_norm, batched over m_total*n_h / m_total*n_kv rows ---
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                round.q_f32.as_ptr(), layer.q_norm.as_ptr(), round.q_f32.as_mut_ptr(),
                (m_total * n_h) as i32, hd as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {li} q_norm failed (batched)"); }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                round.k_noise_f32.as_ptr(), layer.k_norm.as_ptr(), round.k_noise_f32.as_mut_ptr(),
                (m_total * n_kv) as i32, hd as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {li} k_norm failed (batched)"); }

        // --- Per-session: RoPE (pos_offset=ctx_len differs), Q transpose
        //     into pooled q_bf16, K/V transpose into THIS session's own
        //     ctx cache, GQA expand into THIS session's own k_exp/v_exp
        //     region. ---
        for i in 0..n {
            let q_off = (i * q_len * n_h * hd) as isize;
            unsafe {
                rope_asymmetric_maybe_yarn(
                    round.yarn.as_ref(), round.q_f32.as_mut_ptr().offset(q_off),
                    q_len, n_h, hd, rope_dim, rope_theta, ctx_lens[i],
                )
            }.map_err(|e| anyhow!("session {i} layer {li} q rope failed: {e}"))?;

            let k_off = (i * q_len * n_kv * hd) as isize;
            unsafe {
                rope_asymmetric_maybe_yarn(
                    round.yarn.as_ref(), round.k_noise_f32.as_mut_ptr().offset(k_off),
                    q_len, n_kv, hd, rope_dim, rope_theta, ctx_lens[i],
                )
            }.map_err(|e| anyhow!("session {i} layer {li} k rope failed: {e}"))?;

            // Block-causal draft: no per-session ctx-cache write / GQA expand; the
            // batched Q and block K/V transposes follow this loop.
            if causal { continue; }

            // Q -> pooled q_bf16 [n_slots, n_h, max_q_len, hd]; slot i's
            // region starts at `i * n_h * max_q_len * hd`, head stride
            // within it is `max_q_len * hd` (== `q_len * hd`, enforced
            // equal above).
            let q_bf16_dst_off = (i * n_h * max_q_len * hd) as isize;
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.q_f32.as_ptr().offset(q_off),
                    round.q_bf16.as_mut_ptr().offset(q_bf16_dst_off),
                    q_len as i32, n_h as i32, hd as i32, (max_q_len * hd) as i32,
                )
            };
            if rc != 0 { bail!("session {i} layer {li} q transpose failed"); }

            // K/V noise -> session i's own persistent ctx cache, at absolute
            // row `ctx_lens[i]` (this call's noise rows), exactly the
            // single-session `cache_dst_off` formula.
            let ctx = &mut ctxs[i];
            let cache_dst_off = ((ctx_lens[i] - ctx.cache_base) * hd) as isize;
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.k_noise_f32.as_ptr().offset(k_off),
                    ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                    q_len as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
                )
            };
            if rc != 0 { bail!("session {i} layer {li} k cache transpose failed"); }
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.v_noise_f32.as_ptr().offset(k_off),
                    ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                    q_len as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
                )
            };
            if rc != 0 { bail!("session {i} layer {li} v cache transpose failed"); }

            // GQA expand n_kv -> n_h into THIS session's own k_exp/v_exp
            // region of the pooled buffer (`i * n_h * kv_exp_len * hd`).
            // Non-causal arm: guarded by `dflash_win_scalars` check 1, so `win_start == win_eff`
            // here (no floor translation).
            let kv_len_win_i = books[i].kv_len - books[i].win_start;
            let cache_src_off = ((books[i].win_start - ctx.cache_base) * hd) as isize;
            let exp_dst_off = (i * n_h * kv_exp_len * hd) as isize;
            let rc = unsafe {
                elementwise::laiath_repeat_kv_bf16(
                    ctx.k_ctx_cache[li].as_ptr().offset(cache_src_off),
                    round.k_exp.as_mut_ptr().offset(exp_dst_off),
                    n_kv as i32, n_h as i32, kv_len_win_i as i32, hd as i32, ctx.kv_head_stride as i32,
                )
            };
            if rc != 0 { bail!("session {i} layer {li} k gqa expand failed"); }
            let rc = unsafe {
                elementwise::laiath_repeat_kv_bf16(
                    ctx.v_ctx_cache[li].as_ptr().offset(cache_src_off),
                    round.v_exp.as_mut_ptr().offset(exp_dst_off),
                    n_kv as i32, n_h as i32, kv_len_win_i as i32, hd as i32, ctx.kv_head_stride as i32,
                )
            };
            if rc != 0 { bail!("session {i} layer {li} v gqa expand failed"); }
        }

        // --- ONE N-session block-causal draft attention call (KR-D1). Layouts are
        //     head-major over nT = n * q_len rows: q [n_h, nT, hd], block K/V
        //     [n_kv, nT, hd] (session s owns rows s*q_len..), dst [n_h, nT, hd] f32.
        //     Each (session, row-tile, head) thread reads only its own session's
        //     rows, ctx cache and params, so session s's output is bit-identical
        //     to an n_sessions=1 call on s alone (kernel contract). ---
        let scale = 1.0f32 / (hd as f32).sqrt();
        if causal {
            let n_t = (n * q_len) as i32;
            let head_stride = (n * q_len * hd) as i32;
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.q_f32.as_ptr(), round.q_bf16.as_mut_ptr(),
                    n_t, n_h as i32, hd as i32, head_stride,
                )
            };
            if rc != 0 { bail!("layer {li} batched q transpose failed"); }
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.k_noise_f32.as_ptr(), round.k_exp.as_mut_ptr(),
                    n_t, n_kv as i32, hd as i32, head_stride,
                )
            };
            if rc != 0 { bail!("layer {li} batched k block transpose failed"); }
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    round.v_noise_f32.as_ptr(), round.v_exp.as_mut_ptr(),
                    n_t, n_kv as i32, hd as i32, head_stride,
                )
            };
            if rc != 0 { bail!("layer {li} batched v block transpose failed"); }
            let ptr_base = round.attn_ptr_cache.df2b_ctx_ptrs.as_ptr() as *const *const u16;
            let rc = unsafe {
                laiath_kernels::attention::laiath_esimd_df2_draft_attn_splitkv(
                    round.q_bf16.as_ptr(), round.attn_out_htd.as_mut_ptr(),
                    round.k_exp.as_ptr(), round.v_exp.as_ptr(),
                    n as i32, q_len as i32, n_h as i32, n_kv as i32, hd as i32, scale,
                    ptr_base.add(li * n),
                    ptr_base.add((n_ctx_layers + li) * n),
                    round.attn_ptr_cache.df2b_params.as_ptr(),
                    books[0].ctx_len_t as i32, books[0].win_start_t as i32,
                    books[0].cache_base_t as i32, ctxs[0].kv_head_stride as i32,
                    DF2_DRAFT_ATTN_NSPLIT, DF2_DRAFT_ATTN_KV_CHUNK_TILES,
                )
            };
            if rc != 0 {
                bail!("layer {li} df2_draft_attn_splitkv (batched block-causal draft, n={n}) failed (rc={rc})");
            }
            crate::model::kernels::kernel_tier_once("df2_draft_attn", "bf16", "fast");
        } else {
            use std::hash::{Hash, Hasher};
            let k_ptrs: Vec<u64> = (0..n)
                .map(|i| unsafe { round.k_exp.as_ptr().add(i * n_h * kv_exp_len * hd) } as u64)
                .collect();
            let v_ptrs: Vec<u64> = (0..n)
                .map(|i| unsafe { round.v_exp.as_ptr().add(i * n_h * kv_exp_len * hd) } as u64)
                .collect();
            let mut hsh = std::collections::hash_map::DefaultHasher::new();
            n.hash(&mut hsh);
            k_ptrs.hash(&mut hsh);
            v_ptrs.hash(&mut hsh);
            let sig = hsh.finish();
            if round.attn_ptr_cache.ptr_sig != Some(sig) {
                round.attn_ptr_cache.k_exp_ptrs.copy_from_host(&k_ptrs)
                    .map_err(|e| anyhow!("layer {li} attn k_exp_ptrs upload: {e:?}"))?;
                round.attn_ptr_cache.v_exp_ptrs.copy_from_host(&v_ptrs)
                    .map_err(|e| anyhow!("layer {li} attn v_exp_ptrs upload: {e:?}"))?;
                round.attn_ptr_cache.ptr_sig = Some(sig);
            }
            // `kv_len_win` genuinely changes every round even when the
            // pointer set doesn't — see `DFlashAttnPtrCache`'s doc. Always
            // re-uploaded, never gated by `ptr_sig`.
            // Non-causal arm: guarded by `dflash_win_scalars` check 1 (no floor translation).
            let kv_len_win_host: Vec<i32> = (0..n)
                .map(|i| (books[i].kv_len - books[i].win_start) as i32)
                .collect();
            round.attn_ptr_cache.kv_len_win.copy_from_host(&kv_len_win_host)
                .map_err(|e| anyhow!("layer {li} attn kv_len_win upload: {e:?}"))?;

            let kv_len_win_single = if n == 1 { kv_len_win_host[0] } else { 0 };
            let rc = unsafe {
                laiath_kernels::attention::laiath_esimd_gqa_noncausal_nsess_lgrf(
                    round.q_bf16.as_ptr(),
                    round.attn_out_htd.as_mut_ptr(),
                    n as i32, q_len as i32, n_h as i32, n_kv as i32, hd as i32,
                    scale,
                    round.attn_ptr_cache.k_exp_ptrs.as_ptr() as *const *const u16,
                    round.attn_ptr_cache.v_exp_ptrs.as_ptr() as *const *const u16,
                    round.attn_ptr_cache.kv_len_win.as_ptr(),
                    kv_len_win_single,
                )
            };
            if rc != 0 {
                bail!("layer {li} laiath_esimd_gqa_noncausal_nsess_lgrf failed (rc={rc})");
            }
        }

        // --- Per-session: transpose attn_out_htd -> pooled attn_out_bf16
        //     (contiguous m_total rows — the attention kernel's own output
        //     layout is per-slot [n_h, max_q_len, hd], no cross-slot
        //     batched-transpose kernel exists, so this stays a small
        //     per-session dispatch; ADR-018's "no new kernel needed"
        //     batching contract does not cover this transpose). ---
        if causal {
            // dst is [n_h, nT, hd]: one transpose over nT rows (session-major rows).
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                    round.attn_out_htd.as_ptr(), round.attn_out_bf16.as_mut_ptr(),
                    n_h as i32, (n * q_len) as i32, hd as i32,
                )
            };
            if rc != 0 { bail!("layer {li} batched attn out transpose failed"); }
        }
        for i in 0..n {
            if causal { break; }
            let htd_src_off = (i * n_h * max_q_len * hd) as isize;
            let bf16_dst_off = (i * q_len * n_h * hd) as isize;
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                    round.attn_out_htd.as_ptr().offset(htd_src_off),
                    round.attn_out_bf16.as_mut_ptr().offset(bf16_dst_off),
                    n_h as i32, q_len as i32, hd as i32,
                )
            };
            if rc != 0 { bail!("session {i} layer {li} attn out transpose failed"); }
        }

        // --- o_proj over all sessions' rows (run_proj_quant_rows, KR-P1) ---
        run_proj_quant_rows(
            round.attn_out_bf16.as_ptr(), &layer.o_proj, round.o_proj_out_f32.as_mut_ptr(),
            &sess_rows, n_h * hd, hidden, "o_proj",
        ).with_context(|| format!("layer {li} (batched)"))?;

        // --- conv "finish" (attn side): causal conv per-session ---
        if let Some(conv) = round.conv_scratch.as_ref() {
            let base = layer.attn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but attn_conv_base missing"))?;
            conv_finish_batched(
                conv, base, &round.o_proj_out_f32, &conv.fin_out_f32, n, q_len, hidden,
            )?;
        }
        let attn_residual_src_ptr: *const f32 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.fin_out_f32.as_ptr(),
            None => round.o_proj_out_f32.as_ptr(),
        };

        // --- fuse site A: attn residual + post_attn_norm, batched ---
        let rc = unsafe {
            elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                round.hidden_f32.as_mut_ptr(), attn_residual_src_ptr,
                layer.post_attn_norm.as_ptr(),
                round.norm2_bf16.as_mut_ptr(),
                m_total as i32, hidden as i32, eps,
            )
        };
        if rc != 0 { bail!("layer {li} fused attn-residual + post_attn_norm failed (batched)"); }

        // --- conv "prepare" (mlp side): kernel_projection GEMM batched,
        //     causal conv per-session ---
        if let Some(conv) = round.conv_scratch.as_ref() {
            let conv_proj = layer.ffn_conv_proj.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_proj missing"))?;
            let base = layer.ffn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_base missing"))?;
            conv_prepare_batched(
                conv, conv_proj, base,
                &round.norm2_bf16, &conv.prep_out_bf16, n, q_len, hidden,
            )?;
        }
        let mlp_src_ptr: *const u16 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.prep_out_bf16.as_ptr(),
            None => round.norm2_bf16.as_ptr(),
        };

        run_proj_pair_quant_rows(
            mlp_src_ptr, &layer.gate_proj, &layer.up_proj,
            round.gate_f32.as_mut_ptr(), round.up_f32.as_mut_ptr(),
            &sess_rows, hidden, intermediate, "gate_proj", "up_proj",
        ).with_context(|| format!("layer {li} (batched)"))?;

        let rc = unsafe {
            elementwise::laiath_esimd_swiglu_bf16_out(
                round.gate_f32.as_ptr(), round.up_f32.as_ptr(), round.act_bf16.as_mut_ptr(),
                (m_total * intermediate) as i32,
            )
        };
        if rc != 0 { bail!("layer {li} swiglu_bf16_out failed (batched)"); }

        run_proj_quant_rows(
            round.act_bf16.as_ptr(), &layer.down_proj, round.mlp_out_f32.as_mut_ptr(),
            &sess_rows, intermediate, hidden, "down_proj",
        ).with_context(|| format!("layer {li} (batched)"))?;

        // --- conv "finish" (mlp side): causal conv per-session ---
        if let Some(conv) = round.conv_scratch.as_ref() {
            let base = layer.ffn_conv_base.as_ref()
                .ok_or_else(|| anyhow!("layer {li} conv_scratch present but ffn_conv_base missing"))?;
            conv_finish_batched(
                conv, base, &round.mlp_out_f32, &conv.fin_out_f32, n, q_len, hidden,
            )?;
        }
        let mlp_residual_src_ptr: *const f32 = match round.conv_scratch.as_ref() {
            Some(conv) => conv.fin_out_f32.as_ptr(),
            None => round.mlp_out_f32.as_ptr(),
        };

        // --- fuse site B: MLP residual + next input_norm (or final norm),
        //     batched ---
        if li + 1 < n_draft_layers {
            let rc = unsafe {
                elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                    round.hidden_f32.as_mut_ptr(), mlp_residual_src_ptr,
                    weights.layers[li + 1].input_norm.as_ptr(),
                    round.norm1_bf16.as_mut_ptr(),
                    m_total as i32, hidden as i32, eps,
                )
            };
            if rc != 0 {
                bail!("layer {li} fused mlp-residual + layer {} input_norm failed (batched)", li + 1);
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_fused_add_rms_norm_f32(
                    round.hidden_f32.as_mut_ptr(), mlp_residual_src_ptr,
                    weights.norm.as_ptr(),
                    round.out_f32.as_mut_ptr(),
                    m_total as i32, hidden as i32, eps,
                )
            };
            if rc != 0 { bail!("layer {li} fused mlp-residual + final norm failed (batched)"); }
        }
    }

    // Success path only: commit each session's watermark (mirrors
    // `dflash_forward`'s own end-of-call commit, per session).
    if reuse_ctx {
        for i in 0..n {
            ctxs[i].valid_ctx_len = ctx_lens[i];
            ctxs[i].cached_thc_ptr = target_hidden_cats[i].identity_ptr();
        }
    }

    Ok(&round.out_f32)
}

/// DSpark GQA-native attention kill-switch: on by default, `LAIATH_DSPARK_GQA_NATIVE=0` disables.
#[cfg(feature = "sycl")]
fn dflash_gqa_native_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_DSPARK_GQA_NATIVE").map(|v| v != "0").unwrap_or(true))
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;

    fn gpu_required(test: &str) -> GpuDevice {
        match GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                g
            }
            Err(e) => panic!("{test}: GPU init failed (dflash cov tests never skip): {e:?}"),
        }
    }

    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static M: std::sync::Mutex<()> = std::sync::Mutex::new(());
        M.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    fn unbf16(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn dims(conv: Option<(usize, usize)>) -> DraftDims {
        DraftDims {
            hidden_size: 8,
            intermediate_size: 16,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            n_layers: 2,
            n_extract: 2,
            sliding_window: Some(8),
            conv,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dflash_ctx_cache_alloc_dims_accessors() {
        let _g = gpu_serial();
        let gpu = gpu_required("cov_dflash_ctx_cache_alloc_dims_accessors");
        // n_kv=2, hd=8, 3 layers, window Some(4), q=4, ctx=16 -> cache_rows = 2*4+4 = 12.
        let mut c = DFlashCtxCache::alloc_dims(2, 8, 3, Some(4), 4, 16, &gpu).expect("alloc_dims");
        assert_eq!(c.valid_ctx_len(), 0);
        assert_eq!(c.alloc_bytes(), 2 * 3 * (2 * 12 * 8) * 2);
        assert_eq!(c.kv_head_stride, 12 * 8);
        c.seed_radix_replay_base(5);
        assert_eq!(c.valid_ctx_len(), 5);
        assert_eq!(c.cache_base, 5);
        c.invalidate_ctx_cache();
        assert_eq!(c.valid_ctx_len(), 0);
        assert_eq!(c.cache_base, 0);
        // window None arm: cache_rows = max_ctx_len + max_q_len = 20.
        let c2 = DFlashCtxCache::alloc_dims(1, 4, 1, None, 4, 16, &gpu).expect("alloc_dims none");
        assert_eq!(c2.alloc_bytes(), 2 * (1 * 20 * 4) * 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dflash_scratch_alloc_impl_dims_conv_arm() {
        let _g = gpu_serial();
        let gpu = gpu_required("cov_dflash_scratch_alloc_impl_dims_conv_arm");
        let (q, ctx_len, n_slots) = (4usize, 16usize, 2usize);
        // conv arm: hidden=8, group=4 -> groups=2, dyn_width = 2*kernel(2)*2 = 8.
        let (ctx, round) = DFlashRoundScratch::alloc_impl_dims(
            &dims(Some((2, 4))), None, q, ctx_len, 8, n_slots, &gpu, false,
        )
        .expect("alloc_impl_dims conv");
        let cs = round.conv_scratch.as_ref().expect("conv scratch present");
        assert_eq!(cs.kernel_size, 2);
        assert_eq!(cs.group_size, 4);
        assert_eq!(cs.dyn_f32.len(), n_slots * q * 8);
        assert_eq!(cs.prep_out_bf16.len(), n_slots * q * 8);
        assert_eq!(cs.fin_out_f32.len(), n_slots * q * 8);
        assert!(round.tcat_bf16.is_some());
        assert_eq!(round.n_slots(), n_slots);
        assert_eq!(round.max_q_len(), q);
        assert_eq!(ctx.valid_ctx_len(), 0);
        assert!(round.total_bytes(&ctx) > ctx.alloc_bytes());
        // no-conv arm with bf16 thc: no conv scratch, no tcat.
        let (_c2, r2) = DFlashRoundScratch::alloc_impl_dims(
            &dims(None), None, q, ctx_len, 8, 1, &gpu, true,
        )
        .expect("alloc_impl_dims no conv");
        assert!(r2.conv_scratch.is_none());
        assert!(r2.tcat_bf16.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dflash_scratch_pool_n_slots_total_bytes_ctx_ref() {
        let _g = gpu_serial();
        let gpu = gpu_required("cov_dflash_scratch_pool_n_slots_total_bytes_ctx_ref");
        let (q, ctx_len) = (4usize, 16usize);
        let d = dims(None);
        let (c0, round) =
            DFlashRoundScratch::alloc_impl_dims(&d, None, q, ctx_len, 8, 3, &gpu, true).expect("round");
        let c1 = DFlashCtxCache::alloc_dims(d.n_kv_heads, d.head_dim, d.n_layers, d.sliding_window, q, ctx_len, &gpu)
            .expect("ctx1");
        let mut pool = DFlashScratchPool { ctx: vec![c0, c1], in_use: vec![false; 2], round };
        assert_eq!(pool.capacity(), 2);
        assert_eq!(pool.round_slots(), 3);
        assert_eq!(pool.round().n_slots(), 3);
        assert_eq!(pool.available(), 2);
        let h0 = pool.acquire().expect("h0");
        let h1 = pool.acquire().expect("h1");
        assert!(pool.acquire().is_none());
        assert_eq!(pool.available(), 0);
        assert_eq!(pool.ctx_ref(&h1).valid_ctx_len(), 0);
        let expect_total = pool.round().total_bytes(pool.ctx_ref(&h0));
        assert!(expect_total > 0);
        {
            let (ctxs, rd) = pool.split_many_mut(&[h0.index, h1.index]);
            assert_eq!(ctxs.len(), 2);
            assert_eq!(rd.n_slots(), 3);
        }
        pool.release(h0);
        pool.release(h1);
        assert_eq!(pool.available(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dflash_conv_prepare_finish_host_oracle() {
        let _g = gpu_serial();
        let gpu = gpu_required("cov_dflash_conv_prepare_finish_host_oracle");
        let (q, hidden, group, kernel) = (3usize, 8usize, 4usize, 2usize);
        let dyn_width = 2 * kernel * (hidden / group);
        let cs = ConvScratch {
            kernel_size: kernel,
            group_size: group,
            dyn_f32: gpu.alloc::<f32>(q * dyn_width).unwrap(),
            prep_out_bf16: gpu.alloc::<u16>(q * hidden).unwrap(),
            fin_out_f32: gpu.alloc::<f32>(q * hidden).unwrap(),
        };
        // conv_proj [dyn_width, hidden] bf16 (B transposed); small exact values.
        let proj_h: Vec<u16> = (0..dyn_width * hidden)
            .map(|i| bf16(((i % 5) as f32 - 2.0) * 0.125))
            .collect();
        let conv_proj = gpu.alloc::<u16>(proj_h.len()).unwrap();
        conv_proj.copy_from_host(&proj_h).unwrap();
        let base_h: Vec<f32> = (0..2 * kernel * hidden).map(|i| 0.5 + (i % 3) as f32 * 0.25).collect();
        let base = gpu.alloc::<f32>(base_h.len()).unwrap();
        base.copy_from_host(&base_h).unwrap();
        let hid_h: Vec<u16> = (0..q * hidden).map(|i| bf16(1.0 + (i % 4) as f32)).collect();
        let hidden_bf16 = gpu.alloc::<u16>(hid_h.len()).unwrap();
        hidden_bf16.copy_from_host(&hid_h).unwrap();

        let run_prep = |oracle: bool| -> Vec<f32> {
            let out = gpu.alloc::<u16>(q * hidden).unwrap();
            conv_prepare(&cs, &conv_proj, &base, &hidden_bf16, &out, q, hidden, oracle, &gpu)
                .expect("conv_prepare");
            let mut h = vec![0u16; q * hidden];
            out.copy_to_host(&mut h).unwrap();
            h.into_iter().map(unbf16).collect()
        };
        let p_oracle = run_prep(true);
        let p_dev = run_prep(false);
        assert!(p_oracle.iter().any(|v| *v != 0.0), "oracle prepare output all zero");
        for (i, (a, b)) in p_oracle.iter().zip(&p_dev).enumerate() {
            assert!((a - b).abs() <= 2e-2 * a.abs().max(b.abs()) + 1e-3, "prepare[{i}]: oracle {a} dev {b}");
        }

        // dyn_f32 now holds the projection; finish both paths on the same input.
        let sub_h: Vec<f32> = (0..q * hidden).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        let sub = gpu.alloc::<f32>(sub_h.len()).unwrap();
        sub.copy_from_host(&sub_h).unwrap();
        let run_fin = |oracle: bool| -> Vec<f32> {
            let out = gpu.alloc::<f32>(q * hidden).unwrap();
            conv_finish(&cs, &base, &sub, &out, q, hidden, oracle).expect("conv_finish");
            let mut h = vec![0f32; q * hidden];
            out.copy_to_host(&mut h).unwrap();
            h
        };
        let f_oracle = run_fin(true);
        let f_dev = run_fin(false);
        assert!(f_oracle.iter().any(|v| *v != 0.0), "oracle finish output all zero");
        for (i, (a, b)) in f_oracle.iter().zip(&f_dev).enumerate() {
            assert!((a - b).abs() <= 1e-3 * a.abs().max(b.abs()) + 1e-4, "finish[{i}]: oracle {a} dev {b}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dflash_thcref_from_device_buffer() {
        let _g = gpu_serial();
        let gpu = gpu_required("cov_dflash_thcref_from_device_buffer");
        let f = gpu.alloc::<f32>(12).unwrap();
        let r: ThcRef = (&f).into();
        assert!(matches!(r, ThcRef::F32(_)));
        assert_eq!(r.len(), 12);
        assert_eq!(r.identity_ptr(), f.as_ptr() as *const u8);
        let u = gpu.alloc::<u16>(6).unwrap();
        let r2: ThcRef = (&u).into();
        assert!(matches!(r2, ThcRef::Bf16(_)));
        assert_eq!(r2.len(), 6);
        assert_eq!(r2.identity_ptr(), u.as_ptr() as *const u8);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="no",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_dflash_gqa_native_enabled_default() {
        // OnceLock: assert only what this process's env yields.
        let expect = std::env::var("LAIATH_DSPARK_GQA_NATIVE").map(|v| v != "0").unwrap_or(true);
        assert_eq!(dflash_gqa_native_enabled(), expect);
        assert_eq!(dflash_gqa_native_enabled(), expect);
    }

    /// PF-5 (S2/perf): `conv_prepare_batched` runs ONE `_det` matmul at M = 4 * 8 = 32 where solo
    /// `conv_prepare` runs M = 8 per session. Rows [8s, 8s+8) of the batched `dyn_f32` and of the
    /// bf16 output must equal the solo outputs of session s, bit for bit.
    ///   DFLASH2_DRAFT_GGUF=<dflash2 draft gguf> ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    ///   cargo test -p laiath-engine-base --features sycl --release --lib -- \
    ///   model::drafts::dflash::cov_tests::conv_prepare_batched_rows_match_solo --exact --ignored --nocapture
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
        model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore] // requires DFLASH2_DRAFT_GGUF (dflash2 drafter) + a real GPU
    fn conv_prepare_batched_rows_match_solo() {
        let _g = gpu_serial();
        let gpu = gpu_required("conv_prepare_batched_rows_match_solo");
        let path = std::env::var("DFLASH2_DRAFT_GGUF").unwrap_or_else(|_| panic!("DFLASH2_DRAFT_GGUF must name a GGUF file"));
        assert!(std::path::Path::new(&path).exists(), "DFLASH2_DRAFT_GGUF={path:?} does not exist");
        // vocab of the selector codebooks = dims[1] of `selector_predecessor.weight` ([rank, vocab]).
        let vocab = {
            let g = crate::model::gguf::GgufFile::open(&path).expect("open draft gguf");
            let ti = g.tensor_info("selector_predecessor.weight").expect("selector_predecessor.weight");
            assert!(ti.dims.len() == 2 && ti.dims[0] % 256 == 0, "selector dims {:?}", ti.dims);
            ti.dims[1] as usize
        };
        let draft = crate::model::weights_dflash::DFlashWeights::load(&path, vocab, &gpu).expect("load DFlash2 draft");
        let hidden = draft.hidden_size;
        let kernel = draft.config.conv_kernel_size.expect("conv_kernel_size");
        let group = draft.config.conv_group_size.expect("conv_group_size");
        let l0 = &draft.layers[0];
        let conv_proj = l0.attn_conv_proj.as_ref().expect("layer 0 attn_conv_proj");
        let base = l0.attn_conv_base.as_ref().expect("layer 0 attn_conv_base");
        let (n, q) = (4usize, 8usize);
        let dyn_width = 2 * kernel * (hidden / group);

        // Fixed-seed bf16 hidden rows (LCG), magnitude ~1.
        let mut s: u32 = 0x1234_5678;
        let hid_h: Vec<u16> = (0..n * q * hidden)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16(((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0)
            })
            .collect();
        let hidden_all = gpu.alloc::<u16>(hid_h.len()).unwrap();
        hidden_all.copy_from_host(&hid_h).unwrap();

        let mk_scratch = |rows: usize| ConvScratch {
            kernel_size: kernel,
            group_size: group,
            dyn_f32: gpu.alloc::<f32>(rows * dyn_width).unwrap(),
            prep_out_bf16: gpu.alloc::<u16>(rows * hidden).unwrap(),
            fin_out_f32: gpu.alloc::<f32>(rows * hidden).unwrap(),
        };
        let rd_f32 = |b: &DeviceBuffer<f32>| -> Vec<f32> {
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            let mut v = vec![0f32; b.len()];
            b.copy_to_host(&mut v).unwrap();
            v
        };
        let rd_u16 = |b: &DeviceBuffer<u16>| -> Vec<u16> {
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            let mut v = vec![0u16; b.len()];
            b.copy_to_host(&mut v).unwrap();
            v
        };

        // Batched: one call over all 32 rows.
        let cs_b = mk_scratch(n * q);
        let out_b = gpu.alloc::<u16>(n * q * hidden).unwrap();
        conv_prepare_batched(&cs_b, conv_proj, base, &hidden_all, &out_b, n, q, hidden).expect("conv_prepare_batched");
        let dyn_b = rd_f32(&cs_b.dyn_f32);
        let out_b_h = rd_u16(&out_b);
        assert!(dyn_b.iter().any(|v| *v != 0.0), "batched dyn_f32 all zero");

        // Solo: one M=8 `conv_prepare` per session, each on its own copy of that session's rows.
        for si in 0..n {
            let hid_s = gpu.alloc::<u16>(q * hidden).unwrap();
            hid_s.copy_from_host(&hid_h[si * q * hidden..(si + 1) * q * hidden]).unwrap();
            let cs_s = mk_scratch(q);
            let out_s = gpu.alloc::<u16>(q * hidden).unwrap();
            conv_prepare(&cs_s, conv_proj, base, &hid_s, &out_s, q, hidden, false, &gpu).expect("conv_prepare");
            let dyn_s = rd_f32(&cs_s.dyn_f32);
            let out_s_h = rd_u16(&out_s);
            for r in 0..q {
                for c in 0..dyn_width {
                    let (a, b) = (dyn_s[r * dyn_width + c], dyn_b[(si * q + r) * dyn_width + c]);
                    assert!(
                        a.to_bits() == b.to_bits(),
                        "dyn_f32 session {si} row {r} col {c}: solo {:#010x} ({a:e}) vs batched {:#010x} ({b:e})",
                        a.to_bits(), b.to_bits()
                    );
                }
                for c in 0..hidden {
                    let (a, b) = (out_s_h[r * hidden + c], out_b_h[(si * q + r) * hidden + c]);
                    assert!(
                        a == b,
                        "prep_out session {si} row {r} col {c}: solo {a:#06x} ({:e}) vs batched {b:#06x} ({:e})",
                        unbf16(a), unbf16(b)
                    );
                }
            }
        }
    }

    /// KR-P1 (S2/perf C2, RT-S2P-16): the batched draft projections `run_proj_quant_rows` /
    /// `run_proj_pair_quant_rows` (one grid-split Q4_K launch over all sessions' rows) give every output row
    /// bit-equal (f32 bits) to the per-session reference route `run_proj_quant_sessions` /
    /// `run_proj_pair_quant_sessions` (one `run_proj_quant` / `run_proj_pair_quant` call per session, the solo
    /// call shape), on every real drafter layer's weights (q, k/v pair, o, gate/up pair, down; Q4_K and the Q6_K
    /// v / ffn_down of layers 2 and 4), over
    /// N in {1,2,3,4} x ragged per-session row tables (1 and 16 included; session offsets not a multiple of
    /// the kernel's M_SUB = 8 row slice). A table with a 16-row session must take the per-session route
    /// (declined), every other table with N >= 2 the one-launch route. Each one-launch output is computed twice
    /// in-process and must be bit-identical (R2R).
    ///   DFLASH2_DRAFT_GGUF=<dflash2 draft gguf> ONEAPI_DEVICE_SELECTOR=level_zero:0 \
    ///   cargo test -p laiath-engine-base --features sycl --release --lib -- \
    ///   model::drafts::dflash::cov_tests::proj_rows_one_launch_match_per_session --exact --ignored --nocapture
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
        model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore] // requires DFLASH2_DRAFT_GGUF (dflash2 drafter) + a real GPU
    fn proj_rows_one_launch_match_per_session() {
        let _g = gpu_serial();
        let gpu = gpu_required("proj_rows_one_launch_match_per_session");
        let path = std::env::var("DFLASH2_DRAFT_GGUF").unwrap_or_else(|_| panic!("DFLASH2_DRAFT_GGUF must name a GGUF file"));
        assert!(std::path::Path::new(&path).exists(), "DFLASH2_DRAFT_GGUF={path:?} does not exist");
        let vocab = {
            let g = crate::model::gguf::GgufFile::open(&path).expect("open draft gguf");
            let ti = g.tensor_info("selector_predecessor.weight").expect("selector_predecessor.weight");
            ti.dims[1] as usize
        };
        let draft = crate::model::weights_dflash::DFlashWeights::load(&path, vocab, &gpu).expect("load DFlash2 draft");
        let cfg = &draft.config;
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let (qo, kvo) = (cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);

        let tables: &[&[usize]] = &[
            &[8], &[1], &[16],
            &[8, 8], &[1, 15], &[16, 3], &[2, 1],
            &[8, 8, 8], &[3, 1, 7], &[5, 16, 2],
            &[8, 8, 8, 8], &[1, 7, 13, 3], &[16, 1, 9, 5], &[15, 15, 15, 15], &[1, 1, 1, 1],
        ];
        let max_rows = tables.iter().map(|t| t.iter().sum::<usize>()).max().unwrap();
        let max_k = hidden.max(qo).max(inter);
        let mut s: u32 = 0x2468_ace1;
        let act_h: Vec<u16> = (0..max_rows * max_k)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16(((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0)
            })
            .collect();
        let act = gpu.alloc::<u16>(act_h.len()).unwrap();
        act.copy_from_host(&act_h).unwrap();
        let rd = |b: &DeviceBuffer<f32>, len: usize| -> Vec<u32> {
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            let mut v = vec![0f32; b.len()];
            b.copy_to_host(&mut v).unwrap();
            v[..len].iter().map(|x| x.to_bits()).collect()
        };
        let cmp = |what: &str, t: &[usize], n_out: usize, refv: &[u32], got: &[u32]| {
            let mut r0 = 0usize;
            for (si, &r) in t.iter().enumerate() {
                for row in 0..r {
                    for c in 0..n_out {
                        let i = (r0 + row) * n_out + c;
                        assert!(
                            refv[i] == got[i],
                            "{what} table {t:?} session {si} row {row} col {c}: per-session {:#010x} vs rows {:#010x}",
                            refv[i], got[i]
                        );
                    }
                }
                r0 += r;
            }
        };

        let (mut one_launch, mut declined) = (0usize, 0usize);
        for (li, lw) in draft.layers.iter().enumerate() {
        for &t in tables {
            let m: usize = t.iter().sum();
            let expect_one = t.len() >= 2 && t.iter().all(|&r| r <= 15);
            // single projections: (name, weight, k, n_out)
            let singles: [(&str, &DFlashProjWeight, usize, usize); 3] = [
                ("q_proj", &lw.q_proj, hidden, qo),
                ("o_proj", &lw.o_proj, qo, hidden),
                ("down_proj", &lw.down_proj, inter, hidden),
            ];
            for (name, w, k, n_out) in singles {
                assert_eq!(proj_rows_one_launch_ok(w, t, k, n_out), expect_one, "layer {li} {name} route for {t:?}");
                let o_ref = gpu.alloc::<f32>(m * n_out).unwrap();
                let o_a = gpu.alloc::<f32>(m * n_out).unwrap();
                let o_b = gpu.alloc::<f32>(m * n_out).unwrap();
                run_proj_quant_sessions(act.as_ptr(), w, o_ref.as_mut_ptr(), t, k, n_out, name).expect("ref");
                run_proj_quant_rows(act.as_ptr(), w, o_a.as_mut_ptr(), t, k, n_out, name).expect("rows a");
                run_proj_quant_rows(act.as_ptr(), w, o_b.as_mut_ptr(), t, k, n_out, name).expect("rows b");
                let (vr, va, vb) = (rd(&o_ref, m * n_out), rd(&o_a, m * n_out), rd(&o_b, m * n_out));
                assert!(va.iter().any(|&x| x != 0), "{name} {t:?} output all zero");
                cmp(&format!("layer {li} {name}"), t, n_out, &vr, &va);
                assert!(va == vb, "{name} {t:?}: run-to-run bits differ");
                if expect_one { one_launch += 1 } else { declined += 1 }
            }
            // pairs: (names, wa, wb, k, n_out)
            let pairs: [(&str, &str, &DFlashProjWeight, &DFlashProjWeight, usize, usize); 2] = [
                ("k_proj", "v_proj", &lw.k_proj, &lw.v_proj, hidden, kvo),
                ("gate_proj", "up_proj", &lw.gate_proj, &lw.up_proj, hidden, inter),
            ];
            for (na, nb, wa, wb, k, n_out) in pairs {
                let ok = proj_rows_one_launch_ok(wa, t, k, n_out) && proj_rows_one_launch_ok(wb, t, k, n_out);
                assert_eq!(ok, expect_one, "layer {li} {na}/{nb} route for {t:?}");
                let bufs: Vec<DeviceBuffer<f32>> = (0..6).map(|_| gpu.alloc::<f32>(m * n_out).unwrap()).collect();
                run_proj_pair_quant_sessions(
                    act.as_ptr(), wa, wb, bufs[0].as_mut_ptr(), bufs[1].as_mut_ptr(), t, k, n_out, na, nb,
                ).expect("pair ref");
                run_proj_pair_quant_rows(
                    act.as_ptr(), wa, wb, bufs[2].as_mut_ptr(), bufs[3].as_mut_ptr(), t, k, n_out, na, nb,
                ).expect("pair rows a");
                run_proj_pair_quant_rows(
                    act.as_ptr(), wa, wb, bufs[4].as_mut_ptr(), bufs[5].as_mut_ptr(), t, k, n_out, na, nb,
                ).expect("pair rows b");
                let v: Vec<Vec<u32>> = bufs.iter().map(|b| rd(b, m * n_out)).collect();
                assert!(v[2].iter().any(|&x| x != 0) && v[3].iter().any(|&x| x != 0), "{na}/{nb} {t:?} output all zero");
                cmp(&format!("layer {li} {na}"), t, n_out, &v[0], &v[2]);
                cmp(&format!("layer {li} {nb}"), t, n_out, &v[1], &v[3]);
                assert!(v[2] == v[4] && v[3] == v[5], "{na}/{nb} {t:?}: run-to-run bits differ");
                if expect_one { one_launch += 1 } else { declined += 1 }
            }
        }
        }
        eprintln!(
            "KR-P1-ROWS layers={} tables={} projections_per_table=5 one_launch={one_launch} per_session={declined} bit_equal=1 r2r=1",
            draft.layers.len(), tables.len()
        );

        // Report-only budget line (warm, back-to-back, no assert): the 5 projection calls of every drafter layer at
        // N=4 x 8 rows (the production draft shape), per-session route vs one-launch route.
        let t: &[usize] = &[8, 8, 8, 8];
        let m: usize = t.iter().sum();
        let ob: Vec<DeviceBuffer<f32>> = (0..7).map(|_| gpu.alloc::<f32>(m * max_k.max(qo)).unwrap()).collect();
        let layer_calls = |one: bool| {
            let (single, pair): (
                fn(*const u16, &DFlashProjWeight, *mut f32, &[usize], usize, usize, &str) -> Result<()>,
                fn(*const u16, &DFlashProjWeight, &DFlashProjWeight, *mut f32, *mut f32, &[usize], usize, usize, &str, &str) -> Result<()>,
            ) = if one {
                (run_proj_quant_rows, run_proj_pair_quant_rows)
            } else {
                (run_proj_quant_sessions, run_proj_pair_quant_sessions)
            };
            for l in draft.layers.iter() {
                single(act.as_ptr(), &l.q_proj, ob[0].as_mut_ptr(), t, hidden, qo, "q").unwrap();
                pair(act.as_ptr(), &l.k_proj, &l.v_proj, ob[1].as_mut_ptr(), ob[2].as_mut_ptr(), t, hidden, kvo, "k", "v").unwrap();
                single(act.as_ptr(), &l.o_proj, ob[3].as_mut_ptr(), t, qo, hidden, "o").unwrap();
                pair(act.as_ptr(), &l.gate_proj, &l.up_proj, ob[4].as_mut_ptr(), ob[5].as_mut_ptr(), t, hidden, inter, "g", "u").unwrap();
                single(act.as_ptr(), &l.down_proj, ob[6].as_mut_ptr(), t, inter, hidden, "d").unwrap();
            }
        };
        let time_ms = |one: bool| -> f64 {
            for _ in 0..5 { layer_calls(one); }
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            let iters = 50;
            let t0 = std::time::Instant::now();
            for _ in 0..iters { layer_calls(one); }
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            t0.elapsed().as_secs_f64() * 1e3 / iters as f64
        };
        let (sess_ms, one_ms) = (time_ms(false), time_ms(true));
        eprintln!(
            "KR-P1-BUDGET n=4 rows=8 layers={} per_session_ms={sess_ms:.3} one_launch_ms={one_ms:.3} saved_ms={:.3} launches_per_layer=20->7",
            draft.layers.len(), sess_ms - one_ms
        );
    }

    // ---- dflash_win_scalars: host-only helper table ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_win_scalars_table() {
        for &ctx_len in &[1usize, 65, 1025, 2047, 2048, 4095] {
            for &f in &[0usize, 64, 1024] {
                let nat = ctx_len.saturating_sub(2047);
                // cache_base values the engine can hold: the floor itself, or the natural window start.
                for &cb in &[f, nat.max(f)] {
                    if cb > ctx_len { continue; }
                    let r = dflash_win_scalars(Some(true), Some(2048), ctx_len, cb, f);
                    let win_eff = nat.max(f);
                    if win_eff < cb || win_eff > ctx_len {
                        assert!(r.is_err(), "ctx_len={ctx_len} f={f} cb={cb}");
                        continue;
                    }
                    let sc = r.expect("in-range row");
                    assert_eq!(sc.win_start_nat, nat);
                    assert_eq!(sc.win_eff, win_eff);
                    assert_eq!(sc.ctx_len_t, ctx_len - f);
                    assert_eq!(sc.win_start_t, win_eff - f);
                    assert_eq!(sc.cache_base_t, cb - f);
                    // translated window start never exceeds the tight start of the translated length.
                    assert!(sc.win_start_t <= sc.ctx_len_t.saturating_sub(2047).max(sc.win_start_t));
                    assert!(sc.win_start_t <= sc.ctx_len_t);
                    if f == 0 {
                        assert_eq!((sc.ctx_len_t, sc.win_start_t, sc.cache_base_t), (ctx_len, nat, cb));
                    }
                }
            }
        }
        // Bound-check Err rows (no subtraction precedes them).
        assert!(dflash_win_scalars(Some(true), Some(2048), 100, 200, 0).is_err()); // cache_base > ctx_len
        assert!(dflash_win_scalars(Some(true), Some(2048), 1200, 10, 64).is_err()); // cache_base < win_floor
        assert!(dflash_win_scalars(Some(true), Some(2048), 3000, 1000, 0).is_err()); // win_eff 953 < cache_base
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_win_scalars_noncausal_guard() {
        for causal in [Some(false), None] {
            let e = dflash_win_scalars(causal, Some(2048), 1200, 1024, 1024).expect_err("floor on non-causal");
            let m = format!("{e}");
            assert!(m.contains("win_floor") && m.contains("non-causal"), "{m}");
            let sc = dflash_win_scalars(causal, Some(2048), 1200, 0, 0).expect("floor 0 ok");
            assert_eq!((sc.ctx_len_t, sc.win_start_t, sc.cache_base_t), (1200, 0, 0));
        }
        // Causal short prompt under the floor (P=1200, b=1024, natural start 0): the old underflow case.
        let sc = dflash_win_scalars(Some(true), Some(2048), 1200, 1024, 1024).expect("floored");
        assert_eq!((sc.win_eff, sc.ctx_len_t, sc.win_start_t, sc.cache_base_t), (1024, 176, 0, 0));
    }

    // ---- floor translation on the causal split-KV draft attention kernel ----

    fn floor_fill(n: usize, seed: u32) -> Vec<u16> {
        let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..n).map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            bf16(((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5)
        }).collect()
    }

    const FL_NH: usize = 16;
    const FL_NKV: usize = 2;
    const FL_HD: usize = 128;
    const FL_Q: usize = 8;

    /// Session cache: `rows` local rows per head, local row r = absolute row `cache_base + r`.
    struct FlSess { k: DeviceBuffer<u16>, v: DeviceBuffer<u16>, k_h: Vec<u16>, v_h: Vec<u16>, rows: usize }

    fn fl_sess(gpu: &GpuDevice, rows: usize, seed: u32, live_rows: usize) -> FlSess {
        let mut k_h = floor_fill(FL_NKV * rows * FL_HD, seed);
        let mut v_h = floor_fill(FL_NKV * rows * FL_HD, seed + 1);
        // rows past the live range hold NaN: a kernel that reads them poisons the output.
        let nan = 0x7fc0u16;
        for h in 0..FL_NKV {
            for r in live_rows..rows {
                for d in 0..FL_HD {
                    k_h[(h * rows + r) * FL_HD + d] = nan;
                    v_h[(h * rows + r) * FL_HD + d] = nan;
                }
            }
        }
        let k = gpu.alloc::<u16>(k_h.len()).expect("k");
        let v = gpu.alloc::<u16>(v_h.len()).expect("v");
        k.copy_from_host(&k_h).expect("k h2d");
        v.copy_from_host(&v_h).expect("v h2d");
        FlSess { k, v, k_h, v_h, rows }
    }

    /// One causal split-KV call over `sess` with per-session `(ctx_len, win_start, cache_base)`.
    /// Returns dst `[n_h, n*q, hd]` f32.
    fn fl_run(gpu: &GpuDevice, sess: &[&FlSess], q: &[u16], kb: &[u16], vb: &[u16], sc: &[(usize, usize, usize)]) -> Vec<f32> {
        let n = sess.len();
        let n_t = n * FL_Q;
        let qd = gpu.alloc::<u16>(q.len()).expect("q");
        let kd = gpu.alloc::<u16>(kb.len()).expect("kb");
        let vd = gpu.alloc::<u16>(vb.len()).expect("vb");
        qd.copy_from_host(q).unwrap();
        kd.copy_from_host(kb).unwrap();
        vd.copy_from_host(vb).unwrap();
        let dst = gpu.alloc::<f32>(FL_NH * n_t * FL_HD).expect("dst");
        let mut ptrs: Vec<u64> = sess.iter().map(|s| s.k.as_ptr() as u64).collect();
        ptrs.extend(sess.iter().map(|s| s.v.as_ptr() as u64));
        let pd = gpu.alloc::<u64>(ptrs.len()).expect("ptrs");
        pd.copy_from_host(&ptrs).unwrap();
        let mut params: Vec<i32> = Vec::new();
        for (i, s) in sess.iter().enumerate() {
            params.extend([sc[i].0 as i32, sc[i].1 as i32, sc[i].2 as i32, (s.rows * FL_HD) as i32]);
        }
        let prm = gpu.alloc::<i32>(params.len()).expect("params");
        prm.copy_from_host(&params).unwrap();
        let base = pd.as_ptr() as *const *const u16;
        let rc = unsafe {
            laiath_kernels::attention::laiath_esimd_df2_draft_attn_splitkv(
                qd.as_ptr(), dst.as_mut_ptr(), kd.as_ptr(), vd.as_ptr(),
                n as i32, FL_Q as i32, FL_NH as i32, FL_NKV as i32, FL_HD as i32,
                1.0f32 / (FL_HD as f32).sqrt(),
                base, base.add(n), prm.as_ptr(),
                sc[0].0 as i32, sc[0].1 as i32, sc[0].2 as i32, (sess[0].rows * FL_HD) as i32,
                DF2_DRAFT_ATTN_NSPLIT, DF2_DRAFT_ATTN_KV_CHUNK_TILES,
            )
        };
        assert_eq!(rc, 0, "df2_draft_attn_splitkv rc");
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let mut out = vec![0f32; FL_NH * n_t * FL_HD];
        dst.copy_to_host(&mut out).unwrap();
        out
    }

    fn fl_block(n: usize, seed: u32) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let n_t = n * FL_Q;
        (floor_fill(FL_NH * n_t * FL_HD, seed), floor_fill(FL_NKV * n_t * FL_HD, seed + 7), floor_fill(FL_NKV * n_t * FL_HD, seed + 9))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_floor_translation_invariance() {
        let _g = gpu_serial();
        let gpu = gpu_required("dflash_floor_translation_invariance");
        // The n == 1 kernel guard rejects an untranslated win_start above max(0, ctx_len - 2047)
        // (sdp_gqa_noncausal_nsess_lgrf.cpp:1201-1202), so a floor above the natural start cannot
        // run untranslated (that case is dflash_floor_vs_host_reference). Here f equals the natural
        // start, so both arms pass the guard: physical window [f, ctx_len) of 2047 rows.
        let (ctx_len, f) = (1200usize + 2047, 1200usize);
        let live = ctx_len - f;
        let s = fl_sess(&gpu, live + FL_Q + 8, 11, live);
        let (q, kb, vb) = fl_block(1, 21);
        // Same cache bytes, same physical window: untranslated (cache_base = f) vs translated.
        let a = fl_run(&gpu, &[&s], &q, &kb, &vb, &[(ctx_len, f, f)]);
        let sc = dflash_win_scalars(Some(true), Some(2048), ctx_len, f, f).expect("scalars");
        let b = fl_run(&gpu, &[&s], &q, &kb, &vb, &[(sc.ctx_len_t, sc.win_start_t, sc.cache_base_t)]);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().all(|x| x.is_finite()), "NaN in untranslated output");
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "translated output differs");
    }

    /// Host reference for session `si` of `n`: window `[win, ctx_len)` in absolute rows, cache base `cb`,
    /// block rows causal. Returns `[n_h, q, hd]`.
    #[allow(clippy::too_many_arguments)]
    fn fl_reference(s: &FlSess, q: &[u16], kb: &[u16], vb: &[u16], n: usize, si: usize, ctx_len: usize, win: usize, cb: usize) -> Vec<f32> {
        let n_t = n * FL_Q;
        let grp = FL_NH / FL_NKV;
        let scale = 1.0f32 / (FL_HD as f32).sqrt();
        let mut out = vec![0f32; FL_NH * FL_Q * FL_HD];
        for h in 0..FL_NH {
            let kvh = h / grp;
            for r in 0..FL_Q {
                let qrow = &q[(h * n_t + si * FL_Q + r) * FL_HD..][..FL_HD];
                let mut keys: Vec<(&[u16], &[u16])> = Vec::new();
                for abs in win..ctx_len {
                    let l = abs - cb;
                    keys.push((&s.k_h[(kvh * s.rows + l) * FL_HD..][..FL_HD], &s.v_h[(kvh * s.rows + l) * FL_HD..][..FL_HD]));
                }
                for j in 0..=r {
                    let o = (kvh * n_t + si * FL_Q + j) * FL_HD;
                    keys.push((&kb[o..o + FL_HD], &vb[o..o + FL_HD]));
                }
                let sc: Vec<f32> = keys.iter()
                    .map(|(k, _)| qrow.iter().zip(*k).map(|(a, b)| unbf16(*a) * unbf16(*b)).sum::<f32>() * scale)
                    .collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                for d in 0..FL_HD {
                    out[(h * FL_Q + r) * FL_HD + d] =
                        keys.iter().zip(&e).map(|((_, v), w)| w * unbf16(v[d])).sum::<f32>() / z;
                }
            }
        }
        out
    }

    fn fl_assert_close(got: &[f32], si: usize, n: usize, want: &[f32]) {
        let n_t = n * FL_Q;
        for h in 0..FL_NH {
            for r in 0..FL_Q {
                for d in 0..FL_HD {
                    let g = got[(h * n_t + si * FL_Q + r) * FL_HD + d];
                    let w = want[(h * FL_Q + r) * FL_HD + d];
                    assert!(g.is_finite(), "non-finite out h={h} r={r} d={d}");
                    assert!((g - w).abs() <= 2e-2 + 2e-2 * w.abs(), "h={h} r={r} d={d}: got {g} want {w}");
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_floor_vs_host_reference() {
        let _g = gpu_serial();
        let gpu = gpu_required("dflash_floor_vs_host_reference");
        let (ctx_len, f) = (1200usize, 1024usize);
        let live = ctx_len - f;
        // The cache holds absolute rows [f, ctx_len) (nothing exists below f); later rows are NaN.
        let s = fl_sess(&gpu, live + FL_Q + 8, 31, live);
        let (q, kb, vb) = fl_block(1, 41);
        let sc = dflash_win_scalars(Some(true), Some(2048), ctx_len, f, f).expect("scalars");
        let got = fl_run(&gpu, &[&s], &q, &kb, &vb, &[(sc.ctx_len_t, sc.win_start_t, sc.cache_base_t)]);
        let want = fl_reference(&s, &q, &kb, &vb, 1, 0, ctx_len, sc.win_eff, f);
        fl_assert_close(&got, 0, 1, &want);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_floor_batched_mix() {
        let _g = gpu_serial();
        let gpu = gpu_required("dflash_floor_batched_mix");
        // Session 0 floored (f = 1024), session 1 unfloored (f = 0, cache_base = 0).
        let (ctx0, f0) = (1200usize, 1024usize);
        let ctx1 = 300usize;
        let s0 = fl_sess(&gpu, (ctx0 - f0) + FL_Q + 8, 51, ctx0 - f0);
        let s1 = fl_sess(&gpu, ctx1 + FL_Q + 8, 61, ctx1);
        let (q, kb, vb) = fl_block(2, 71);
        let a = dflash_win_scalars(Some(true), Some(2048), ctx0, f0, f0).expect("s0");
        let b = dflash_win_scalars(Some(true), Some(2048), ctx1, 0, 0).expect("s1");
        // The f = 0 session's params equal today's untranslated triple.
        assert_eq!((b.ctx_len_t, b.win_start_t, b.cache_base_t), (ctx1, 0, 0));
        let got = fl_run(&gpu, &[&s0, &s1], &q, &kb, &vb, &[
            (a.ctx_len_t, a.win_start_t, a.cache_base_t),
            (b.ctx_len_t, b.win_start_t, b.cache_base_t),
        ]);
        fl_assert_close(&got, 0, 2, &fl_reference(&s0, &q, &kb, &vb, 2, 0, ctx0, a.win_eff, f0));
        fl_assert_close(&got, 1, 2, &fl_reference(&s1, &q, &kb, &vb, 2, 1, ctx1, b.win_eff, 0));
    }

    // ---- win_floor: seed / reset table and the floor-collapse bail ----

    /// `win_floor` is set only by `seed_radix_replay_floor`; every other seed and
    /// `invalidate_ctx_cache` clear it; the helper rejects `cache_base < win_floor`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_floor_reset_table() {
        let _g = gpu_serial();
        let gpu = gpu_required("dflash_floor_reset_table");
        let mut c = DFlashCtxCache::alloc_dims(2, 8, 3, Some(4), 4, 16, &gpu).expect("alloc_dims");
        assert_eq!(c.win_floor, 0, "fresh cache has no floor");
        // Floored seed: floor == cache_base == valid == b.
        c.seed_radix_replay_floor(5);
        assert_eq!((c.win_floor, c.cache_base, c.valid_ctx_len()), (5, 5, 5));
        // Plain seed (DSpine and non-Qwen4 DFlash2 caller): floor stays 0, and it clears a prior floor.
        c.seed_radix_replay_base(7);
        assert_eq!((c.win_floor, c.cache_base, c.valid_ctx_len()), (0, 7, 7));
        let mut d = DFlashCtxCache::alloc_dims(2, 8, 3, Some(4), 4, 16, &gpu).expect("alloc_dims");
        d.seed_radix_replay_base(6);
        assert_eq!(d.win_floor, 0, "plain seed on a fresh cache leaves the floor at 0");
        // invalidate clears.
        c.seed_radix_replay_floor(5);
        c.invalidate_ctx_cache();
        assert_eq!((c.win_floor, c.cache_base, c.valid_ctx_len()), (0, 0, 0));
        // prefix-row seed clears.
        c.seed_radix_replay_floor(5);
        c.seed_prefix_rows(3, std::ptr::null());
        assert_eq!((c.win_floor, c.cache_base, c.valid_ctx_len()), (0, 0, 3));
        // Rebase keeps `win_floor <= cache_base`: the helper accepts a raised base and rejects a lowered one.
        assert!(dflash_win_scalars(Some(true), Some(4), 20, 8, 5).is_ok(), "raised cache_base under the floor");
        assert!(dflash_win_scalars(Some(true), Some(4), 20, 4, 5).is_err(), "cache_base below the floor");
        // Positive control for the table: a mutated seed that forgot to clear would fail the first assert pair.
        c.seed_radix_replay_floor(9);
        assert_ne!(c.win_floor, 0, "positive control: floored seed does set a non-zero floor");
    }

    /// Needs the DFlash2 drafter GGUF (`DFLASH2_DRAFT_GGUF`, a causal drafter): never skips, panics when unset.
    ///   Seeded-then-not-ingested cache with a floor: `dflash_forward` and `dflash_forward_batched` error naming
    ///   `win_floor` (absolute and windowed thc); positive control seed -> ingest -> both forwards succeed;
    ///   a floor-0 plain seed without ingest resets as before and succeeds.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen4-35b-a3b", feature="dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash_floor_collapse_bail() {
        let _g = gpu_serial();
        let gpu = gpu_required("dflash_floor_collapse_bail");
        let path = std::env::var("DFLASH2_DRAFT_GGUF")
            .unwrap_or_else(|_| panic!("DFLASH2_DRAFT_GGUF must name a causal DFlash2 drafter GGUF"));
        assert!(std::path::Path::new(&path).exists(), "DFLASH2_DRAFT_GGUF={path:?} does not exist");
        let vocab = {
            let g = crate::model::gguf::GgufFile::open(&path).expect("open draft gguf");
            let ti = g.tensor_info("selector_predecessor.weight").expect("selector_predecessor.weight");
            ti.dims[1] as usize
        };
        let draft = DFlashWeights::load(&path, vocab, &gpu).expect("load DFlash2 draft");
        let cfg = &draft.config;
        assert_eq!(cfg.is_causal, Some(true), "the floor is causal-only: use the Qwen4 causal drafter");
        let (hidden, n_extract, q) = (cfg.hidden_size, draft.target_layer_ids.len(), cfg.block_size);
        let (ctx_len, b) = (96usize, 64usize);
        let (mut ctx, mut round) = DFlashRoundScratch::alloc_bf16_thc(&draft, q, 128, 128, &gpu).expect("scratch");

        let thc_abs_h = vec![0u16; ctx_len * n_extract * hidden];
        let thc_abs = gpu.alloc::<u16>(thc_abs_h.len()).expect("thc abs");
        thc_abs.copy_from_host(&thc_abs_h).unwrap();
        let thc_win_h = vec![0u16; (ctx_len - b) * n_extract * hidden];
        let thc_win = gpu.alloc::<u16>(thc_win_h.len()).expect("thc win");
        thc_win.copy_from_host(&thc_win_h).unwrap();
        let noise_h = vec![0f32; q * hidden];
        let noise = gpu.alloc::<f32>(noise_h.len()).expect("noise");
        noise.copy_from_host(&noise_h).unwrap();

        let want = |e: anyhow::Error, what: &str| {
            let m = format!("{e:#}");
            assert!(m.contains("win_floor"), "{what}: error must name win_floor: {m}");
        };

        // (1) 4 bail calls: seeded floor, no ingest.
        for (thc, rel, what) in [(&thc_abs, false, "absolute"), (&thc_win, true, "windowed")] {
            ctx.seed_radix_replay_floor(b);
            let e = dflash_forward(&draft, &noise, thc, q, ctx_len, true, rel, &mut ctx, &mut round, &gpu)
                .err().expect("forward must fail on a collapsed floor");
            want(e, &format!("dflash_forward {what}"));
            ctx.seed_radix_replay_floor(b);
            let e = dflash_forward_batched(
                &draft, &[&noise], &[ThcRef::Bf16(thc)], q, &[ctx_len], true, rel, &mut [&mut ctx], &mut round, &gpu,
            ).err().expect("batched forward must fail on a collapsed floor");
            want(e, &format!("dflash_forward_batched {what}"));
        }

        // (2) Positive control: seed -> ingest -> both forwards Ok.
        ctx.seed_radix_replay_floor(b);
        dflash_ingest_ctx(&draft, &thc_win, ctx_len, &mut ctx, &mut round).expect("floored ingest");
        assert_eq!(ctx.win_floor, b);
        dflash_forward(&draft, &noise, &thc_win, q, ctx_len, true, true, &mut ctx, &mut round, &gpu)
            .map(|_| ()).expect("forward after ingest");
        ctx.seed_radix_replay_floor(b);
        dflash_ingest_ctx(&draft, &thc_win, ctx_len, &mut ctx, &mut round).expect("floored ingest");
        dflash_forward_batched(
            &draft, &[&noise], &[ThcRef::Bf16(&thc_win)], q, &[ctx_len], true, true, &mut [&mut ctx], &mut round, &gpu,
        ).map(|_| ()).expect("batched forward after ingest");

        // (3) Floor 0: a plain seed without ingest resets exactly as before (cache_base cleared, full re-ingest).
        ctx.seed_radix_replay_base(b);
        dflash_forward(&draft, &noise, &thc_abs, q, ctx_len, true, false, &mut ctx, &mut round, &gpu)
            .map(|_| ()).expect("floor-0 forward resets and succeeds");
        assert_eq!(ctx.win_floor, 0);
    }
}
