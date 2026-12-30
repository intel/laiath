// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-session GPU cache (peer-shared, arch-neutral).
//!
//! Issue #643. GpuSessionCache is the runtime cache type held by every
//! engine session: GDN bf16 shadows (Qwen), FA paged backings (both
//! arches), Gemma 4 batched MoE scratch, multi-N decode/verify scratch.
//! Both arches construct, populate, sync, snapshot, and rollback this
//! type; lifting it out of the int4-mod historic location into its own
//! file makes the runtime-cache concept independent of the forward
//! prefix.

#[cfg(feature = "sycl")]
use anyhow::Result;
#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
#[cfg(feature = "sycl")]
use crate::model::weights::{LayerType, ModelWeights};
#[cfg(feature = "sycl")]
use crate::model::scratch::ScratchBuffers;
#[cfg(feature = "sycl")]
use crate::model::batched_trim_policy::{gdn_init_plan, GdnInit};
#[cfg(feature = "sycl")]
use crate::model::forward_qwen::int4::GpuGdnCheckpoint;


/// Extra pages in every paged per-session FA block table, past
/// `ceil(max_context / page_size)` (C-PADW). The DSpine N-session padded
/// verify emits rows up to `pos + width - 1 <= max_ctx + width - 2`; these
/// rows are never emitted, committed or radix-inserted. `width <= 64` is what
/// one page covers. Only `GpuSessionCache::ensure_paged_block_capacity_padded_self`
/// grows into this page; prompt admission and every other grow caller stay at
/// `ceil(max_context / page_size)`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const PAD_HEADROOM_BLOCKS: usize = 1;

/// Blocks covering `max_context` tokens (the admission / growth ceiling).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn paged_ctx_blocks(max_context: usize, page_size: usize) -> usize {
    max_context.div_ceil(page_size)
}

/// Device block-table capacity: the ceiling plus the padded-verify headroom.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn paged_table_blocks(max_context: usize, page_size: usize) -> usize {
    paged_ctx_blocks(max_context, page_size) + PAD_HEADROOM_BLOCKS
}

/// Per-rank host block tables of a cold allocation: SWA ranks get the ring slots
/// `slot * S + (p % S)` (`S` = that rank's `swa_ring_modulus`), every other rank the shared pool ids.
/// `swa_s` may be empty when no rank is SWA. Inkling-2 passes 48 ranks (8 global, 40 SWA).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn cold_rank_tables(swa: &[bool], swa_s: &[usize], slot: usize, blocks_needed: usize, fa_ids: &[i32]) -> Vec<Vec<i32>> {
    swa.iter()
        .enumerate()
        .map(|(rank, &is_swa)| {
            if is_swa {
                let s = swa_s[rank].max(1);
                (0..blocks_needed).map(|p| (slot * s + (p % s)) as i32).collect()
            } else {
                fa_ids.to_vec()
            }
        })
        .collect()
}

/// Blocks a write at absolute position `abs_pos_after` needs.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn paged_blocks_needed(abs_pos_after: usize, page_size: usize) -> usize {
    (abs_pos_after + 1).div_ceil(page_size)
}

/// Prompt-admission guard: the headroom page is not available to prompts.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn paged_admit_ok(blocks_needed: usize, dev_cap: usize) -> bool {
    dev_cap == 0 || blocks_needed <= dev_cap.saturating_sub(PAD_HEADROOM_BLOCKS)
}

/// Growth guard: only a `padded` caller may use the headroom page.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn paged_grow_ok(blocks_needed: usize, dev_cap: usize, padded: bool) -> bool {
    dev_cap == 0
        || blocks_needed
            <= if padded { dev_cap } else { dev_cap.saturating_sub(PAD_HEADROOM_BLOCKS) }
}

/// Device bytes of the per-session GDN arenas: `layers` holds the (state, conv) element lengths of each GDN layer;
/// f32 arenas are 4 bytes per element, and `kv_is_bf16` adds the u16 twins (2 more bytes per element).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn session_gdn_arena_bytes(layers: &[(usize, usize)], kv_is_bf16: bool) -> u64 {
    let elems: u64 = layers.iter().map(|&(s, c)| s as u64 + c as u64).sum();
    elems * 4 + if kv_is_bf16 { elems * 2 } else { 0 }
}

#[cfg(test)]
mod gdn_arena_bytes_tests {
    use super::session_gdn_arena_bytes;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn session_gdn_arena_bytes_dims() {
        let qwen4 = vec![(524_288usize, 24_576usize); 30];
        assert_eq!(session_gdn_arena_bytes(&qwen4, false), 30 * (524_288 + 24_576) * 4);
        assert_eq!(session_gdn_arena_bytes(&qwen4, true), 30 * (524_288 + 24_576) * 4 * 3 / 2);
        let mixed = [(100usize, 10usize), (200, 20), (50, 0)];
        assert_eq!(session_gdn_arena_bytes(&mixed, false), (100 + 10 + 200 + 20 + 50) * 4);
        assert_eq!(session_gdn_arena_bytes(&mixed, true), (100 + 10 + 200 + 20 + 50) * 6);
        assert_eq!(session_gdn_arena_bytes(&[], true), 0);
    }
}

/// Resolve the `mtp_bp_reserve_cap` value shared by every `GpuSessionCache`
/// constructor: the upper-bound chunk-cap (positions) that MTP prefill will
/// ever request on this session's `chunked_scratch`, or 0 when this session
/// has no live MTP backing at all.
///
/// `has_mtp_backing` is the RUNTIME MTP-presence signal (e.g.
/// `mtp_backing.is_some()` in [`GpuSessionCache::from_session_with_paged`],
/// or `state.shared_mtp_kv_backing.is_some()` for non-paged callers in
/// `laiath-engine::state.rs`) — NOT architecture capability. Using the
/// arch's GDN-hybrid-ness instead would inflate every AR-only (`--no-mtp`)
/// session's arena for no reason.
///
/// Mirrors the SAME chunk-size resolution `mtp_prefill_soa_batched` uses
/// for its own `alloc_cap` (`LAIATH_PREFILL_CHUNK_SIZE` env, else the arch
/// default) — an upper bound on what that call will ever request, since it
/// further `.min(m)`s against the actual per-request suffix length.
#[cfg(feature = "sycl")]
pub fn resolve_mtp_bp_reserve_cap(has_mtp_backing: bool, arch: &str) -> usize {
    resolve_mtp_bp_reserve_cap_from(
        has_mtp_backing, arch, std::env::var("LAIATH_PREFILL_CHUNK_SIZE").ok(),
    )
}

/// Pure core of [`resolve_mtp_bp_reserve_cap`], taking the already-read
/// `LAIATH_PREFILL_CHUNK_SIZE` value as a parameter instead of reading the
/// process-global env var itself — same pattern as
/// `mtp_qwen::parse_positive_chunk_size_env`, so it's unit-testable without
/// racing on env state across parallel test threads.
#[cfg(feature = "sycl")]
fn resolve_mtp_bp_reserve_cap_from(
    has_mtp_backing: bool,
    arch: &str,
    chunk_size_env: Option<String>,
) -> usize {
    if !has_mtp_backing {
        return 0;
    }
    chunk_size_env
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| laiath_model::arches::default_prefill_chunk_size(arch))
}

// =========================================================================
// 12-11 S2: one engine-owned paged FA pool for the batched DFlash2 sessions
// =========================================================================

/// The FA block pool + device backing every batched DFlash2 session of a Qwen4Moe target pages into
/// ([`GpuSessionCache::from_shared_paged`]). The engine-wide `shared_fa_kv_backing` is skipped in DFlash2 mode
/// (ADR-016 Change 0) and a private standalone cache per session gives each session its own backing, which the
/// one-forward batched verify refuses; this pool is that route's own, sized like the engine pool line.
#[cfg(feature = "sycl")]
pub struct SharedPagedKv {
    pub coord: std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
    pub backing: std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>,
}

#[cfg(feature = "sycl")]
impl SharedPagedKv {
    /// `total_blocks` FA blocks of 64 positions over every FA layer (plus the Qwen4Moe index pool), as
    /// `from_session_standalone` builds per session, but one pool for all sessions.
    pub fn alloc(gpu: &GpuDevice, weights: &ModelWeights, total_blocks: usize) -> Result<Self, anyhow::Error> {
        use std::sync::Arc;
        let stride = weights.n_kv_heads * weights.head_dim;
        let n_fa_layers = weights.layer_types.iter().filter(|lt| matches!(lt, LayerType::FullAttention)).count();
        let page_size = 64usize;
        let total_blocks = total_blocks.max(64);
        let shared_fa = Arc::new(laiath_cache::SharedBlockPool::new(0, n_fa_layers, total_blocks, page_size, stride));
        let backend = laiath_cache::KvCacheBackend::new(shared_fa, None, Arc::new(laiath_cache::radix::RadixTree::new()));
        let pool = laiath_cache::memory::BlockPool::with_blocks(total_blocks, page_size, page_size);
        let coord = laiath_cache::cache::KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
        let b = crate::model::shared_kv_backing::SharedKvBacking::alloc(gpu, n_fa_layers, total_blocks, page_size, stride)?;
        let b = if matches!(weights.config.arch_tag(), crate::model::config::ModelArch::Qwen4Moe) {
            b.with_qwen4moe_idx(gpu)?
        } else {
            b
        };
        Ok(Self { coord: Arc::new(std::sync::Mutex::new(coord)), backing: Arc::new(b) })
    }
}

// =========================================================================
// dGPU 3-tier: one engine-wide spare chunked-prefill scratch (task 10-10 r2)
// =========================================================================

/// `(scratch, seq_len capacity, mtp_bp_reserve_cap)` released by the last request on dGPU 3-tier.
#[cfg(feature = "sycl")]
struct SpareScratch(ScratchBuffers, usize, usize);
// SAFETY: device allocations only; offered/taken under the mutex by the engine driver thread at the
// prefill -> decode transition and at the next prefill (no kernel reads a released scratch).
#[cfg(feature = "sycl")]
unsafe impl Send for SpareScratch {}

/// Scratch flavours (their arenas differ): the cold first-chunk scratch (`alloc_soa`: no FA-donor shrink,
/// no MTP reserve) and the resident-cache chunked scratch (`alloc_soa_opt(.., fadonor, mtp_reserve)`).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub enum SpareFlavor {
    Cold = 0,
    Chunked = 1,
}

#[cfg(feature = "sycl")]
static SPARE_SCRATCH: std::sync::Mutex<[Option<SpareScratch>; 2]> = std::sync::Mutex::new([None, None]);

/// Set by an arch whose prefill takes the spare chunk scratch (llama / MiniCPM5): keep the released scratch
/// even without dGPU 3-tier, so the next request does not re-allocate (and re-populate) ~1 GB of shared USM
/// (~100 ms before the first kernel of chunk 1 at chunk 4096).
#[cfg(feature = "sycl")]
static SPARE_SCRATCH_KEEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Default ON for the arches that call it; `LAIATH_SPARE_SCRATCH_KEEP=0` opts out (the released prefill scratch is
/// freed after each request outside dGPU 3-tier, as for every other arch).
#[cfg(feature = "sycl")]
pub fn set_spare_scratch_keep() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| !matches!(std::env::var("LAIATH_SPARE_SCRATCH_KEEP").as_deref(), Ok("0"))) {
        SPARE_SCRATCH_KEEP.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// dGPU 3-tier: keep a released prefill scratch for the next request instead of freeing it.
/// `ScratchBuffers` live in shared USM, so every fresh prefill scratch (656 MiB + 484 MiB arenas at an
/// 8K prompt) populated new system-memory TT pages: the TTM pool's order-10 page attempts in
/// `xe_vm_bind` woke kswapd for high-order reclaim on every request (B70 ftrace
/// `mm_vmscan_wakeup_kswapd` order=10 from the engine thread, 55-63 per 8K leg; fdinfo gtt/vram0
/// +0.9 GB per prefill), which swapped the server's idle anon pages with 12-15 GB free (V13/V14/V23-V25
/// HOST_SWAP). The KV / headroom budget already covers the peak scratch. Elsewhere (iGPU, resident) the
/// scratch is freed as before. Keeps the larger one per flavour.
#[cfg(feature = "sycl")]
pub fn spare_scratch_offer(flavor: SpareFlavor, buf: ScratchBuffers, seq_len: usize, mtp_cap: usize) {
    if !(crate::model::expert_ssd_store::dgpu_tiers_active() || SPARE_SCRATCH_KEEP.load(std::sync::atomic::Ordering::Relaxed))
        || seq_len == 0
    {
        return;
    }
    let mut g = SPARE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let slot = &mut g[flavor as usize];
    if slot.as_ref().map_or(true, |s| s.1 <= seq_len && s.2 <= mtp_cap) {
        *slot = Some(SpareScratch(buf, seq_len, mtp_cap));
    }
}

/// GDN state / conv arenas (f32, f32, bf16, bf16) of one `GpuSessionCache`.
#[cfg(feature = "sycl")]
type GdnArenas = (Option<DeviceBuffer<f32>>, Option<DeviceBuffer<f32>>, Option<DeviceBuffer<u16>>, Option<DeviceBuffer<u16>>);
/// `(total_gdn_state, total_gdn_conv, kv_is_bf16)` -> arenas released by the last dropped cache (dGPU 3-tier).
#[cfg(feature = "sycl")]
struct SpareGdn((usize, usize, bool), GdnArenas);
// SAFETY: device allocations only; offered when a cache drops, taken by the next `from_session` (engine thread).
#[cfg(feature = "sycl")]
unsafe impl Send for SpareGdn {}
#[cfg(feature = "sycl")]
static SPARE_GDN: std::sync::Mutex<Option<SpareGdn>> = std::sync::Mutex::new(None);

/// dGPU 3-tier: like [`spare_scratch_offer`], for the per-cache GDN arenas (~90 MiB on Qwen3.6, allocated by
/// every `from_session`, i.e. twice per request); `from_session` re-uploads every byte of them.
#[cfg(feature = "sycl")]
fn spare_gdn_arenas_offer(key: (usize, usize, bool), a: GdnArenas) {
    // LAIATH_GDN_SPARE (default 1): keep one spare set on any device (fresh ~150 MB USM allocs cost ~7 ms per
    // cold prefill on B70 even when dgpu tiers are off); 0 = only with dgpu tiers (old behaviour).
    let keep = crate::model::expert_ssd_store::dgpu_tiers_active()
        || std::env::var("LAIATH_GDN_SPARE").map_or(true, |v| v != "0");
    if keep && (a.0.is_some() || a.1.is_some()) {
        *SPARE_GDN.lock().unwrap_or_else(|e| e.into_inner()) = Some(SpareGdn(key, a));
    }
}

#[cfg(feature = "sycl")]
fn spare_gdn_arenas_take(key: (usize, usize, bool)) -> Option<GdnArenas> {
    let mut g = SPARE_GDN.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().map_or(false, |s| s.0 == key) {
        return g.take().map(|s| s.1);
    }
    None
}

/// Take the spare scratch of `flavor` when `fits(capacity, mtp_cap)`; returns it with its seq_len capacity.
#[cfg(feature = "sycl")]
pub fn spare_scratch_take(flavor: SpareFlavor, fits: impl Fn(usize, usize) -> bool) -> Option<(ScratchBuffers, usize)> {
    let mut g = SPARE_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    let slot = &mut g[flavor as usize];
    if slot.as_ref().map_or(false, |s| fits(s.1, s.2)) {
        return slot.take().map(|s| (s.0, s.1));
    }
    None
}

// =========================================================================
// pub struct GpuSessionCache
// =========================================================================

/// How a no-snapshot (replay-mode) verify is committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnCommit {
    /// Full accept: the verify's final state (`gdn_states_next`) is the answer.
    Swap,
    /// Partial accept: replay `n_tokens` from the untouched pre-verify state.
    Replay { n_tokens: usize },
}

/// Commit action for a replay-mode verify of `width` tokens with `accept_len`
/// accepted draft tokens (`accept_len + 1` tokens are committed).
pub fn gdn_commit_action(accept_len: usize, width: usize) -> GdnCommit {
    assert!(accept_len < width, "accept_len {accept_len} >= width {width}");
    if accept_len + 1 == width {
        GdnCommit::Swap
    } else {
        GdnCommit::Replay { n_tokens: accept_len + 1 }
    }
}

/// Per-GDN-layer retention of the verify's q/k/v/g/beta (bf16), plus a shared
/// replay `dst` scratch. Rows are `[t, ..]` contiguous, capacity `m_cap` rows.
#[cfg(feature = "sycl")]
pub struct GdnReplayBufs {
    pub m_cap: usize,
    pub n_v_heads: usize,
    pub n_qk_heads: usize,
    pub s_k: usize,
    pub s_v: usize,
    pub q: Vec<DeviceBuffer<u16>>,
    pub k: Vec<DeviceBuffer<u16>>,
    pub v: Vec<DeviceBuffer<u16>>,
    pub g: Vec<DeviceBuffer<u16>>,
    pub beta: Vec<DeviceBuffer<u16>>,
    pub dst: DeviceBuffer<u16>,
    memtrace_bytes: usize,
}

/// Last 2 tokens of `history`, oldest first, padded on the left with `u32::MAX` (never a valid id,
/// so a restore sees a missing predecessor instead of token 0) (C-PLE history pair).
#[cfg(feature = "sycl")]
fn ple_history_pair(history: &[u32]) -> [u32; 2] {
    let mut out = [u32::MAX; 2];
    let n = history.len().min(2);
    out[2 - n..].copy_from_slice(&history[history.len() - n..]);
    out
}

/// Inverse of `ple_history_pair`: the history with the `u32::MAX` padding entries dropped.
#[cfg(feature = "sycl")]
fn ple_history_from_pair(pair: [u32; 2]) -> Vec<u32> {
    pair.iter().copied().filter(|&t| t != u32::MAX).collect()
}

/// `LAIATH_GDN_LIVE_ROW=1` (read once; default on, `0` disables).
pub fn gdn_live_row_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_GDN_LIVE_ROW").map_or(true, |v| v != "0"))
}

/// Where a session's authoritative f32 GDN state lives while `LAIATH_GDN_LIVE_ROW` is on: row `row` of
/// the `GdnPertokPool` region of `slot`. `src[i]` is the device address of GDN layer `i`'s row
/// (valid until the pool reallocates; every grow is preceded by `materialize_gdn_live_row`).
#[cfg(feature = "sycl")]
#[derive(Clone, Debug)]
pub struct GdnLiveRow {
    pub slot: usize,
    pub row: usize,
    pub src: Vec<usize>,
}

/// `LAIATH_GDN_DEFERRED_REPLAY=0` disables (read once; default ON). Supersedes `LAIATH_GDN_LIVE_ROW` on the
/// batched rotated verify (kernel-design/gdn-deferred-replay.md s7).
pub fn gdn_deferred_replay_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_GDN_DEFERRED_REPLAY").map_or(true, |v| v != "0"))
}

/// `LAIATH_GDN_DEFERRED_REPLAY`: the session's `gdn_states` lag the true recurrent state by `n`
/// committed rows (n >= 1) held in parity `parity` of `GdnReplayRows`. Every reader of `gdn_states`
/// goes through `materialize_gdn_deferred` (which drains this, then the live row) first.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy, Debug)]
pub struct GdnPending {
    pub parity: u8,
    pub n: u32,
}

/// Per-session packed raw q/k/v/g/beta rows of the last verify round: `[parity][layer][cap][ROW]`
/// f32, `ROW = gdn_replay_row_floats(n_v_heads)`. Session-owned (not pool-owned).
#[cfg(feature = "sycl")]
pub struct GdnReplayRows {
    buf: [DeviceBuffer<f32>; 2],
    cap: usize,
    n_layers: usize,
    row_floats: usize,
    /// kernel geometry of the materialize launch: (n_v_heads, n_qk_heads, s_k, s_v).
    geom: (usize, usize, usize, usize),
    /// materialize arrays: `[state_ptrs L | pend_in L]` (rewritten per materialize).
    mat_ptrs: DeviceBuffer<u64>,
    /// `[n - 1][L]`: every entry is `n` (the `pend_n` array of a materialize launch).
    mat_n: DeviceBuffer<i32>,
    /// `2L + 1` zeros: `seq_q` (L) and `cumsum` (L + 1) of a materialize launch.
    mat_zero: DeviceBuffer<i32>,
}

#[cfg(feature = "sycl")]
impl GdnReplayRows {
    pub fn new(gpu: &GpuDevice, n_layers: usize, cap: usize, geom: (usize, usize, usize, usize)) -> Result<Self> {
        let n_v_heads = geom.0;
        let row_floats = laiath_kernels::gated_delta_net::gdn_replay_row_floats(n_v_heads);
        let per_parity = n_layers * cap * row_floats;
        let buf = [gpu.alloc::<f32>(per_parity)?, gpu.alloc::<f32>(per_parity)?];
        let mat_ptrs = gpu.alloc::<u64>(2 * n_layers)?;
        let mat_n = gpu.alloc::<i32>(cap * n_layers)?;
        let tab: Vec<i32> = (0..cap).flat_map(|r| std::iter::repeat((r + 1) as i32).take(n_layers)).collect();
        mat_n.copy_from_host(&tab)?;
        let mat_zero = gpu.alloc::<i32>(2 * n_layers + 1)?;
        mat_zero.copy_from_host(&vec![0i32; 2 * n_layers + 1])?;
        Ok(Self { buf, cap, n_layers, row_floats, geom, mat_ptrs, mat_n, mat_zero })
    }

    pub fn cap(&self) -> usize { self.cap }

    /// Device address of GDN layer `layer`'s `cap` rows in `parity`.
    pub fn layer_ptr(&self, parity: u8, layer: usize) -> *mut f32 {
        debug_assert!(parity < 2 && layer < self.n_layers);
        unsafe { self.buf[parity as usize].as_mut_ptr().add(layer * self.cap * self.row_floats) }
    }
}

#[cfg(feature = "sycl")]
pub struct GpuSessionCache {
    /// Per-GDN-layer recurrent state [32,128,128] — indexed by GDN layer count (0..29)
    pub gdn_states: Vec<DeviceBuffer<f32>>,
    /// Per-GDN-layer conv1d state [8192,3] — indexed by GDN layer count
    pub gdn_conv_states: Vec<DeviceBuffer<f32>>,
    /// qwen4exp PLE conv state `[10240, 9]` f32 (C-PLE), the live device state beside the GDN
    /// conv state; `None` for every other arch.
    pub ple_conv_state: Option<DeviceBuffer<f32>>,
    /// inkling2_loop device decode state (KV pools, conv state, scratch), lazily allocated by
    /// `driver::decode_step_inkling2`; `None` for every other arch.
    pub inkling2: Option<(super::arch::inkling2_loop::kv::Inkling2State, super::arch::inkling2_loop::driver::DecodeScratch)>,
    /// PLE token history (last 2 input tokens, oldest first) that snapshot captures inside this
    /// cache read. Mirror of `Session.ple_history`: `from_radix_hit` (which only has `&Session`)
    /// writes it from the restored slot, and the qwen4exp forward (WP5b/WP6) must keep it equal to
    /// `Session.ple_history` after each input token; a caller restoring from a radix hit copies it
    /// into `Session.ple_history`.
    pub ple_history: Vec<u32>,
    /// bf16 GDN state + conv state shadows (allocated when kv_is_bf16)
    pub gdn_states_bf16: Vec<DeviceBuffer<u16>>,
    pub gdn_conv_states_bf16: Vec<DeviceBuffer<u16>>,
    /// Owning arenas backing the per-layer GDN buffers above (H1 fix: kernels
    /// capture raw USM pointers, so L0 marks "indirect access to all USM" and
    /// makes EVERY live allocation resident at each submit — one arena per
    /// state/conv (and per bf16 shadow) collapses 2–4*N_GDN separate USM
    /// allocations to 2–4, keeping the per-submit resident COUNT under the
    /// driver cap). The `gdn_states*` / `gdn_conv_states*` entries are
    /// non-owning `borrow_bytes` aliases into these; `None` when the session
    /// has no GDN layers, and the bf16 arenas are `None` off the bf16 KV path.
    pub _gdn_state_arena: Option<DeviceBuffer<f32>>,
    pub _gdn_conv_arena: Option<DeviceBuffer<f32>>,
    pub _gdn_state_bf16_arena: Option<DeviceBuffer<u16>>,
    pub _gdn_conv_bf16_arena: Option<DeviceBuffer<u16>>,
    /// CB Phase 3 (lazy back-sync, 2026-05-20): bf16-shadow → f32 sync was
    /// firing every GDN layer × every decode step (8 launches per layer
    /// = 240/step at N_GDN=30) just to keep `gdn_states` / `gdn_conv_states`
    /// f32 valid for radix snapshot capture. The bf16 shadow IS the
    /// canonical storage on the bf16 path; the f32 buffers are read only
    /// at radix snapshot capture time. Set this flag when the batched-N
    /// decode kernel writes bf16 state and skip the per-layer back-sync.
    /// Read by `flush_gdn_f32_shadow` before any consumer of the f32
    /// buffers (e.g. `pool.capture_from_buffers*`).
    pub gdn_f32_shadow_dirty: bool,
    /// One-shot; the caller guarantees `rollback_gdn_to_committed` runs before
    /// any bf16 GDN reader, which re-derives the shadow (session_cache.rs
    /// `rollback_gdn_to_committed`). Taken by `fast_batched_verify_qwen` at entry.
    pub skip_next_verify_bf16_state_resync: bool,
    /// One-shot; caller guarantees no bf16 GDN state reader runs before
    /// `resync_gdn_bf16_shadow` (DSpark round loop only).
    pub skip_next_rollback_bf16_state_resync: bool,
    /// Set when rollback skipped the f32->bf16 state re-derive; cleared only
    /// by `resync_gdn_bf16_shadow`.
    pub gdn_bf16_state_stale: bool,
    /// Set by the solo AR decode when its bf16 GDN path (`gdn_forward_batched_decode`, m=1)
    /// advanced only `gdn_conv_states_bf16`, so the f32 `gdn_conv_states` lag. Acted on only by
    /// the snapshot capture (`sync_gdn_conv_f32_for_capture`); no decode reader looks at it.
    pub gdn_conv_f32_lags: bool,
    /// `LAIATH_GDN_LIVE_ROW` (default on; `0` disables): the authoritative f32 GDN state lives in a pool row
    /// (`GdnLiveRow`) instead of `gdn_states`. `None` = `gdn_states` is authoritative. Set only by the
    /// batched rotated verify; every other reader goes through `materialize_gdn_deferred` (drains pending, then the live row) first.
    pub gdn_live_row: Option<GdnLiveRow>,
    /// One-shot, set by the batched MTP verify caller for every co-batched session just before the
    /// forward: lets the rotated verify use the skip-final kernel and publish `gdn_live_row`.
    pub gdn_live_row_armed: bool,
    /// `LAIATH_GDN_DEFERRED_REPLAY` (default on): `gdn_states` lag the true state by `n` rows held in
    /// `gdn_replay_rows`. `None` = `gdn_states` is authoritative. Mutually exclusive with `gdn_live_row`.
    pub gdn_pending: Option<GdnPending>,
    /// Lazily allocated by the first armed replay verify.
    pub gdn_replay_rows: Option<GdnReplayRows>,
    /// One-shot request (DSpark solo loop): the next verify runs in replay mode
    /// (no f32 per-token state snapshots; final state -> `gdn_states_next`).
    pub gdn_replay_next_verify: bool,
    /// Set by verify iff replay mode actually ran in the last call; consumed
    /// (cleared) by `commit_gdn_replay`.
    pub gdn_replay_armed: bool,
    /// C-RB: set by the sequential rotated verify route (only when it broke
    /// early) to the index of the last executed step; consumed (take) by
    /// `rollback_gdn_to_committed`. The batched route never sets it.
    pub seq_verify_executed: Option<usize>,
    /// Per-GDN-layer f32 buffer receiving the no-snapshot verify's final state.
    /// Lazily sized (replay mode only); swapped with `gdn_states` on full accept.
    pub gdn_states_next: Vec<DeviceBuffer<f32>>,
    /// Retention buffers for the replayed commit (lazy, replay mode only).
    pub gdn_replay_buf: Option<GdnReplayBufs>,
    /// Per-FA-layer K cache [max_ctx, kv_stride] — indexed by FA layer count (0..9).
    /// Used when `kv_is_bf16` is false. Empty otherwise.
    pub fa_kv_k: Vec<DeviceBuffer<f32>>,
    /// Per-FA-layer V cache [max_ctx, kv_stride]. Paired with `fa_kv_k`.
    pub fa_kv_v: Vec<DeviceBuffer<f32>>,
    /// Step-2.1 bf16 K cache [max_ctx, kv_stride] as packed u16. Used when
    /// `kv_is_bf16` is true. Empty otherwise. Halves KV-cache bandwidth on
    /// the decode hot path.
    pub fa_kv_k_bf16: Vec<DeviceBuffer<u16>>,
    /// Step-2.1 bf16 V cache [max_ctx, kv_stride]. Paired with `fa_kv_k_bf16`.
    pub fa_kv_v_bf16: Vec<DeviceBuffer<u16>>,
    /// True when the KV cache is bf16-packed (allocated from LAIATH_BF16_ACT
    /// at `from_session` time). Immutable for the life of the cache.
    pub kv_is_bf16: bool,
    /// Persistent scratch buffers (reused across steps)
    pub scratch: Option<ScratchBuffers>,
    /// Batched-verify scratch sized for seq_len = `batched_seq_len`. Lazily
    /// allocated on the first `fast_batched_verify` call; reused thereafter.
    pub scratch_batched: Option<ScratchBuffers>,
    /// The seq_len the batched scratch was allocated for. When a call arrives
    /// with a different M the scratch is reallocated.
    pub batched_seq_len: usize,
    /// Persistent [M_max, hidden_size] f32 buffer that `fast_batched_verify`
    /// uses to stash each step's post-output_norm hidden before the batched
    /// LM head. Avoids allocating on every verify round (`gpu.alloc` is
    /// ~15ms per call on UMA with the current runtime). Sized for the largest
    /// M we've seen; grows monotonically.
    pub verify_hidden_batch: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    /// Persistent [M_max, vocab_size] f32 logit buffer paired with
    /// `verify_hidden_batch`. Reused across verify rounds.
    pub verify_logits_batch: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    /// Rows of `verify_logits_batch` the last multi-row forward on this cache wrote; `None` when it left none. Every
    /// writer of the buffer resets it on entry and sets it after the rows are written (readers:
    /// `spec_decode::verify_rows`).
    pub verify_rows_m: Option<usize>,
    /// The M the above two buffers are sized for.
    pub verify_batch_cap: usize,
    /// CB Phase 3: dedicated `[N, hidden]` scratch for the multi-session
    /// batched decode path. Kept SEPARATE from `scratch_batched` to avoid
    /// thrashing realloc when a session toggles between MTP verify (uses
    /// `scratch_batched` at M=k+1) and AR multi-session decode (uses
    /// `multi_scratch` at N=max_concurrent). Lazily allocated on the first
    /// `batched_decode_n_sessions` call; sized for the current N.
    pub multi_scratch: Option<ScratchBuffers>,
    /// The N the above multi-session scratch is sized for.
    pub multi_seq_len: usize,
    /// R97: persistent ScratchBuffers for `prefill_from_pos` chunked
    /// prefill. Sized for the chunk_size; reused across all chunks of
    /// a single chunked-prefill call. Without this, every chunk
    /// allocates ~50 GPU buffers (alloc_soa) and frees them at scope
    /// end — at chunk_size=512, 16K prompt = 32 chunks × ~50 allocs =
    /// 1600 allocs/free per prefill, ~10s pure malloc overhead on UMA.
    pub chunked_scratch: Option<ScratchBuffers>,
    /// The chunk size the above scratch is sized for. Reallocated on
    /// growth.
    pub chunked_scratch_seq_len: usize,
    /// P3 (MTP-scratch unified arena): the chunk capacity (POSITIONS, not
    /// bytes) `chunked_scratch`'s allocator should reserve, within its own
    /// contiguous arena, for MTP's own bp_* per-chunk prefill scratch to
    /// borrow (`mtp_qwen.rs::acquire_bp_scratch`). `0` unless a live MTP
    /// session is actually attached to THIS session (gated on RUNTIME MTP
    /// presence — `mtp_backing.is_some()` at the point this cache was
    /// constructed in `from_session_with_paged` — NOT architecture
    /// capability; getting this wrong would inflate every AR-only
    /// (`--no-mtp`) session's arena for no reason). Set once at
    /// construction; the ONE consumer is the chunked-prefill call site in
    /// `forward/qwen/prefill.rs`, which multiplies this by
    /// `mtp_bp_layout`'s per-position byte cost to get the actual
    /// `mtp_bp_reserve` byte argument for `ScratchBuffers::alloc_soa_opt`.
    pub mtp_bp_reserve_cap: usize,
    /// CB Phase 3: persistent USM `[N]` u64 pointer arrays for the batch-N
    /// GDN kernels. The `_batch_n` kernels dereference `state_ptrs[b]`
    /// from device code, so the array itself must live in USM-accessible
    /// memory. Allocating them per layer per step (3 allocs × 30 GDN
    /// layers = 90 USM allocs/step) is bandwidth-bound on UMA; this
    /// caches them on the primary `GpuSessionCache` and reuses across
    /// layers and steps. Lazily grown when N increases.
    pub gdn_ptr_arr_state: Option<laiath_kernels::gpu::DeviceBuffer<u64>>,
    pub gdn_ptr_arr_conv: Option<laiath_kernels::gpu::DeviceBuffer<u64>>,
    pub gdn_ptr_arr_conv_new: Option<laiath_kernels::gpu::DeviceBuffer<u64>>,
    /// Capacity (in N) of the three pointer arrays above; grows monotonically.
    pub gdn_ptr_arr_cap: usize,
    /// CB Phase 3: persistent `[N]` i32 argmax output buffer for the
    /// final batched argmax. Replaces a per-step `gpu.alloc::<i32>(n)`.
    pub multi_argmax_dev: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    pub multi_argmax_cap: usize,
    /// Perf (I4): persistent GDN seq_q[N] + cumsum[N+1] i32 buffers for the
    /// batched verify. Their contents (seq_q[i]=M, cumsum=[0,M,2M,..]) depend
    /// only on (n, m), constant in steady state — caching avoids a per-round
    /// `gpu.alloc` (L0 sync) + 2 blocking copy_from_host. `seq_cumsum_nm` is
    /// the cached (n, m) the current contents were built for; rebuild on change.
    pub verify_seq_q_dev: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    pub verify_cumsum_dev: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    pub verify_seq_cumsum_nm: Option<(usize, usize)>,
    /// FIX7 2a-c1b: batched AR GDN `[seq_q n (=1) | cumsum n+1]` i32 buffer and its n.
    pub ar_seq_cumsum_dev: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    pub ar_seq_cumsum_n: usize,
    /// Map: layer_idx → (type, sub_idx). GDN layer 0 → (Gdn, 0), FA layer 3 → (Fa, 0), etc.
    pub(crate) layer_map: Vec<(LayerType, usize)>,

    // --- TurboQuant KV cache compression (Phase 3) ---
    /// KV storage format for this session. `Bf16` = existing path unchanged.
    /// `TurboQuantK3V4` = compressed packed storage + bf16 scratch for SDP.
    pub kv_format: laiath_cache::KvFormat,
    /// Per-FA-layer packed key buffer: [max_ctx, n_kv_heads, 96] u8.
    /// Only populated when `kv_format == TurboQuantK3V4`.
    pub fa_kv_k_tq: Vec<laiath_kernels::gpu::DeviceBuffer<u8>>,
    /// Per-FA-layer packed value buffer: [max_ctx, n_kv_heads, 64] u8.
    pub fa_kv_v_tq: Vec<laiath_kernels::gpu::DeviceBuffer<u8>>,
    /// Per-FA-layer per-vector fp16 K scale: [max_ctx, n_kv_heads] uint16.
    /// Issue #481 adaptive variant — written by compress_keys, read by
    /// decompress_keys. Stores `rms(rotated)/(1/16)` per (head, position).
    pub fa_kv_k_tq_scale: Vec<laiath_kernels::gpu::DeviceBuffer<u16>>,
    /// Per-FA-layer per-vector fp16 V scale: [max_ctx, n_kv_heads] uint16.
    pub fa_kv_v_tq_scale: Vec<laiath_kernels::gpu::DeviceBuffer<u16>>,
    /// Shared bf16 scratch buffer for decompressing K+V before SDP.
    /// Sized for 1 layer × max_ctx × kv_stride × 2 (K + V).
    pub tq_scratch_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
    /// Device-side 3-bit key centroids [8] f32 (for K dequant).
    /// V no longer has a centroid table — k3v4 V is uniform 4-bit affine
    /// (`val = idx * v_scale + v_zero`), with `(v_scale, v_zero)` stored
    /// in the per-vector V scale pool of the paged backing.
    pub tq_key_centroids: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    /// FA layer indices that skip TQ (remain bf16). Empty = all FA layers use TQ.
    pub tq_skip_layers: Vec<usize>,
    /// Single-element `[0]` i32 device block-table for feeding the *decompressed*
    /// contiguous bf16 scratch through the paged decode SDP kernel, used by the
    /// k8v4 (FP8-key) read path which decompresses → scratch → bf16 SDP instead
    /// of fusing (the fused LGRF kernel is 3-bit-key-only). With `page_size =
    /// seq_k`, position p maps to block 0 slot p, so the paged kernel reads
    /// `scratch + p*kv_stride` contiguously. Built in `enable_turboquant` only
    /// for the FP8-key preset; `None` for k3v4 (which always fuses). Mirrors
    /// `oscar_sdp_block_table`.
    pub tq_sdp_block_table: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,

    // --- OSCAR INT2 fields (#528). All empty/None unless kv_format ==
    // OscarInt2 (set only by enable_oscar, gated on LAIATH_KV_FORMAT=
    // oscar_int2). When OSCAR is off these are never read — the bf16 / TQ
    // hot paths do not touch them. Packed INT2 K and V pools (64 bytes/
    // (token,head)) + (scale,zero) fp16 pairs + per-FA-layer rotation
    // matrices (head_dim*head_dim f32). ---
    pub fa_kv_k_oscar: Vec<laiath_kernels::gpu::DeviceBuffer<u8>>,
    pub fa_kv_v_oscar: Vec<laiath_kernels::gpu::DeviceBuffer<u8>>,
    pub fa_kv_k_oscar_scale: Vec<laiath_kernels::gpu::DeviceBuffer<u16>>,
    pub fa_kv_v_oscar_scale: Vec<laiath_kernels::gpu::DeviceBuffer<u16>>,
    /// Per-FA-layer rotation matrices, [head_dim*head_dim] f32, on device.
    pub fa_oscar_rot_k: Vec<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub fa_oscar_rot_v: Vec<laiath_kernels::gpu::DeviceBuffer<f32>>,
    pub oscar_scratch_bf16: Option<laiath_kernels::gpu::DeviceBuffer<u16>>,
    /// Single-element `[0]` i32 device block-table for feeding the OSCAR/TQ
    /// *decompressed* contiguous bf16 scratch through the paged decode SDP
    /// kernel (the only bf16 decode kernel family on main after Flat removal).
    /// With `page_size = seq_k`, position p maps to block 0, slot p — so the
    /// paged kernel reads `scratch + p*kv_stride`, i.e. contiguous. Built in
    /// `enable_oscar`. (#528 merge: main's fa_decode_sdp_with_paging no longer
    /// has a non-paged bf16 path, so OSCAR's decompress-to-scratch must go
    /// through the paged kernel via this synthetic single-block table.)
    pub oscar_sdp_block_table: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,

    // --- ADR-13 paged-KV fields ---
    //
    /// Per-FA-layer block-table, CPU side: `[n_fa_layers][ceil(max_ctx/page_size)]`.
    /// Translates token position → `BlockId` into the shared FA pool.
    /// Populated on session construction; refilled on `from_radix_hit`.
    pub fa_block_tables: Option<Vec<Vec<i32>>>,
    /// Device-side mirror of `fa_block_tables`. One DeviceBuffer<i32> per
    /// FA layer, uploaded once when the table changes.
    pub fa_block_tables_dev: Option<Vec<laiath_kernels::gpu::DeviceBuffer<i32>>>,
    /// LAIATH_Q4M_PF_SMALL: one owning allocation behind the `fa_block_tables_dev` views (stride
    /// `fa_table_blocks` rounded up to 16 entries), instead of one device allocation per FA layer per request.
    pub fa_block_tables_arena: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    /// MTP block-table, CPU side: `[ceil(max_ctx/page_size)]`. Same
    /// `BlockId` sequence as `fa_block_tables[0]` (index-aliased dual-pool
    /// per ADR-12 Q1) — but stored separately so the MTP-kernel call sites
    /// can hand a single contiguous slice to the paged FFI. `None` when
    /// the model has no MTP head.
    pub mtp_block_table: Option<Vec<i32>>,
    /// Device-side mirror of `mtp_block_table`. `None` when
    /// `mtp_block_table` is `None`.
    pub mtp_block_table_dev: Option<laiath_kernels::gpu::DeviceBuffer<i32>>,
    /// `SharedBlockPool.handle_id` for the FA pool — a token used to look
    /// up the engine-side backing `DeviceBuffer<u16>` K+V pair via the
    /// engine-owned pool registry.
    pub shared_fa_pool_handle: Option<u64>,
    /// `SharedBlockPool.handle_id` for the MTP pool. `None` when MTP is
    /// off.
    pub shared_mtp_pool_handle: Option<u64>,
    /// Per-FA-layer page_size cached from `SharedBlockPool.page_size()`.
    /// Passed to paged kernels verbatim. Cached to avoid re-reading via
    /// coordinator handle on every step.
    pub page_size: usize,

    // --- P2 (Gemma4 SWA modulo-ring small slab, §5.6/§5.6a) ---
    //
    // The mark-free machinery (swa_pad_id / swa_evicted_upto /
    // evict_out_of_window_swa / reserve_swa_pad_id) was REMOVED 2026-06-16:
    // mark-free never shrank the physical slab (§4d), so it delivered zero
    // memory relief. P2 is now a modulo ring — SWA layers get a SMALL physical
    // slab (S blocks) and the block-table maps logical page `P -> P % S`; the
    // write naturally overwrites the oldest (provably out-of-window) page. No
    // pad block, no watermark scan, no eviction call sites — see
    // `allocate_paged_blocks` / `ensure_paged_block_capacity`.

    // --- P4 (Gemma4 SWA PER-SESSION ring, §6 P4) ---
    //
    /// This session's SWA ring slot in `[0, swa_max_concurrent)`. The SWA
    /// physical slab is `swa_max_concurrent * S` blocks (sized in lib.rs); this
    /// session writes logical page `P` to physical slot
    /// `swa_ring_slot * S + (P % S)`, so two concurrent Gemma4 sessions never
    /// collide on the shared `P % S` slot (the P4 cross-session corruption fix).
    /// Claimed from `fa_backing`'s per-engine slot free-list at construction
    /// (`from_session_with_paged` / `from_radix_hit`) and returned on Drop.
    /// Always `0` when there is no SWA class (Qwen) or `swa_max_concurrent <= 1`
    /// (single session) → offset is a no-op → byte-identical to P3.
    pub swa_ring_slot: usize,

    // Phase 2.6-f (ADR-12 Q3 + ADR-2) — snapshot + GDN pool wiring.
    //
    /// Engine-side Arc to the GDN snapshot pool. `Some(_)` under Paged
    /// backend when EngineState successfully constructed one. Radix's
    /// `capture_snapshot_if_crossed` calls `pool.fork_from(live_slot)`
    /// here; radix insert at finalize drains `pending_snapshots` and
    /// transfers ownership of those slot refcounts to the PrefixEntry.
    pub gdn_state_pool: Option<std::sync::Arc<crate::model::gdn_state_pool::GdnStatePool>>,
    /// Current live GDN slot allocated from `gdn_state_pool` for this
    /// session. `None` for cold start (will be allocated on first GDN
    /// layer's `gdn_forward` call); `Some(_)` after `from_radix_hit`
    /// fork or first cold prefill's GDN alloc. Distinct from
    /// `pending_snapshots`: the live slot is the session's mutable
    /// rolling state; snapshots are immutable forks queued for radix
    /// ownership.
    pub live_gdn_slot: Option<laiath_cache::GdnSlotId>,
    /// Sparse GDN-state snapshots captured during this session. Pair of
    /// (pos, slot) — see `PrefixEntry.gdn_slot_ids` for the semantic;
    /// drained into the inserted entry at finalize time.
    pub pending_snapshots: Vec<(usize, laiath_cache::GdnSlotId)>,
    /// Snapshot position the ladder must never evict (prefill-group split,
    /// CT-A5). `None` = historical behaviour.
    pub protect_snap_pos: Option<usize>,
    /// Snapshot position pinned by a prompt-offset hint: protected from every
    /// session-side ladder thinning like `protect_snap_pos`. `None` = no hint.
    pub pin_snap_pos: Option<usize>,
    /// Unpinned prompt-hint boundaries (`prompt_offset_hints`, `pin: none`):
    /// protected from the session-side ladder like `pin_snap_pos`, for this
    /// request only. Empty = none.
    pub extra_snap_pos: Vec<usize>,
    /// GDN snapshots that have been SPILLED to NVMe (pool-redesign §6.2). At
    /// decode start the resident ladder in `pending_snapshots` is trimmed to a
    /// small cap (the geometric bucket selects which survive resident); the
    /// trimmed slots are spilled via `RadixTree::spill_gdn_slot` and recorded
    /// here as `(pos, DiskId)`. At finalize these merge into the inserted
    /// entry's `gdn_disk_ids` so a future-turn match can restore them from disk
    /// (`restore_gdn_snapshot_from_disk`). Distinct from `pending_snapshots`:
    /// these hold NO pool refcount (the slot was already released after the
    /// synchronous host copy), only an on-disk handle.
    pub pending_disk_snaps: Vec<(usize, laiath_cache::radix::DiskId)>,

    // Phase 2.3-d — engine-side Arc to the shared K+V DeviceBuffers
    // whose shape is described by `laiath_cache::SharedBlockPool`.
    // Populated by `from_session_with_paged`. The
    // hot-path paged write/read kernels fetch pointers via
    // `fa_backing.k_mut_ptr(fa_layer_rank)` /
    // `fa_backing.v_ptr(fa_layer_rank)` + `block_table + page_size`
    // from `fa_block_tables_dev`.
    pub fa_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
    /// TQ variant of `fa_backing`. Stores packed u8 KV data in the same
    /// block-table-addressed layout. `Some(_)` when Paged + TQ are both
    /// active. The paged TQ write path uses this instead of fa_backing.
    pub fa_backing_tq: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingTq>>,
    /// OSCAR INT2 variant of `fa_backing` (#528). Stores packed INT2 KV +
    /// (scale,zero) in the block-table-addressed layout. `Some(_)` when
    /// Paged + OSCAR are both active; the paged OSCAR compress/decompress
    /// path uses this instead of fa_backing.
    pub fa_backing_oscar: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingOscar>>,
    /// MTP variant of `fa_backing`. `Some(_)` when the Paged backend has an
    /// MTP sub-pool AND engine-init constructed its backing. Shape is
    /// `num_layers=1` (ADR-12 Q1); consumed by MTP kernel call sites in
    /// Phase 2.7.
    pub mtp_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,

    /// 2026-05-14 — coordinator handle retained for `Drop` so the session
    /// can release its `fa_block_tables` / `mtp_block_table` BlockIds
    /// back to the pool when it goes out of scope. Without this the
    /// pool leaks one `BlockPool.ref_count` per unique BlockId per
    /// session (bug #4 success path + bug #5 cancel path — see
    /// `pool_conservation_test.rs`).
    ///
    /// `Some(_)` when backend is attached; `None` for test coordinators (no BlockPool
    /// involvement). Mirrors the existing `gdn_state_pool` field's
    /// shape — `GpuSessionCache` owns its cleanup path via Drop.
    ///
    /// Ownership invariant for FA block refs under Paged:
    ///   1. `allocate_paged_blocks` / `from_radix_hit` puts refcount=1
    ///      per unique BlockId into the pool (session's +1).
    ///   2. Finalize's `pool.inc_ref` transfers a +1 to the radix entry
    ///      (refcount 1→2 for AR, 1→3 for MTP).
    ///   3. Drop releases the session's +1 unconditionally via
    ///      `pool.free` (refcount 2→1 for AR, 3→2 for MTP, 1→0 for
    ///      cancel path). This is the release arm that was missing
    ///      pre-2026-05-14 (doc-comment referred to a non-existent
    ///      `free_paged_blocks` function at the time).
    pub coord: Option<std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>>,
    /// Per-tag GPU bytes tracked at construction (for retag-on-drop).
    /// Split into FA (KV cache + block tables) / GDN (states + pertok
    /// scratch) / MTP (block table) so the symmetric `memtrace_free!`
    /// at drop emits the right per-tag retag and gdn / mtp gauges
    /// stay accurate. Previously a single `memtrace_bytes` counter
    /// pooled all three under `session_cache.drop` → Tag::Kv,
    /// silently leaking GDN/MTP bytes into Kv (and onto Other on
    /// drop) — see /v1/metrics gdn=0 / mtp=0 observation.
    pub memtrace_bytes_fa: usize,
    pub memtrace_bytes_gdn: usize,
    pub memtrace_bytes_mtp: usize,
    /// Bytes from the paged-mode `fa_block_tables_dev` overlay alloc
    /// (`from_session_with_paged`). Tracked SEPARATELY from
    /// `memtrace_bytes_fa` (rather than accumulated into it) so `Drop`
    /// can fire one `memtrace_free!` per `memtrace_alloc!` call site —
    /// folding it into `memtrace_bytes_fa` would leave 2 Kv-tagged
    /// allocs but only 1 Kv-tagged free per session, permanently
    /// inflating `vram_tracker`'s per-tag `live_allocs` counter for
    /// `Tag::Kv` even though bytes stay balanced. `0` in non-paged mode
    /// (this overlay never runs), matching `memtrace_bytes_mtp`'s gating.
    pub memtrace_bytes_fa_block_tables: usize,
    /// DropKV (plan.md C-7): per-FA-rank window ring of the last <= 8 Q / a rows.
    /// `None` = feature off: no allocation, every tap is one `is_some()` branch.
    pub dropkv_ring: Option<DropKvRing>,
    /// DropKV round buffers (plan.md "C-3/C-4 landed"): lazily allocated by the first `dropkv_round`.
    #[cfg(feature = "sycl")]
    pub dropkv_bufs: Option<DropKvRoundBufs>,
}

// =========================================================================
// Snapshot retention policy (selectable)
// =========================================================================

/// GDN snapshot-retention strategy used when the boundary ladder must drop
/// snapshots to stay within the per-entry cap.
///
/// Different workloads want OPPOSITE distributions:
///   - `Geometric` (default): spread snaps across deep/mid/tip buckets so a
///     partial-prefix hit at ANY matched_len finds a nearby snapshot. Optimal
///     for single-turn RAG / variable-depth reuse. Byte-identical to the
///     historical ladder when selected.
///   - `Recent`: keep the `keep` HIGHEST positions (evict the lowest). Optimal
///     for MULTI-TURN conversation (WL-11 s4t10): each turn resumes from the
///     previous turn's end, so the next lookup's matched_len lands near the
///     tip; keeping the highest snaps lets the next turn fork from ~prompt-end
///     and replay only a few hundred tokens instead of collapsing to a deep
///     anchor (which forces a ~50K-token GDN replay → a cold-prefill-sized
///     block alloc → premature PoolExhausted, shrinking the multi-turn ceiling).
///   - `UniformPrefix`: spread the retained snapshots evenly over `[0, tip]`
///     (minimise the largest gap; see `uniform_evict_one`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum GdnSnapshotPolicy {
    Geometric,
    Recent,
    UniformPrefix,
}

impl GdnSnapshotPolicy {
    /// Lower-case name used in the `radix_snapshot_evicted` trace event.
    pub fn as_str(self) -> &'static str {
        match self {
            GdnSnapshotPolicy::Geometric => "geometric",
            GdnSnapshotPolicy::Recent => "recent",
            GdnSnapshotPolicy::UniformPrefix => "uniform_prefix",
        }
    }
}

/// Resolve the active snapshot policy from `LAIATH_GDN_SNAPSHOT_POLICY`
/// (set by the api's `--gdn-snapshot-policy` CLI flag). Default `Geometric`
/// preserves the historical ladder exactly.
pub fn snapshot_policy() -> GdnSnapshotPolicy {
    match std::env::var("LAIATH_GDN_SNAPSHOT_POLICY").ok().as_deref() {
        Some("recent") | Some("Recent") => GdnSnapshotPolicy::Recent,
        _ => GdnSnapshotPolicy::Geometric,
    }
}

/// Select which of `positions` to EVICT so that `keep` survive, under `policy`.
/// Returns evict indices sorted DESCENDING (caller can `remove` without shift).
/// `tip` is the current session position (largest pos); used by Geometric.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn select_snapshot_evictions(
    positions: &[usize],
    keep: usize,
    tip: usize,
    policy: GdnSnapshotPolicy,
) -> Vec<usize> {
    match policy {
        GdnSnapshotPolicy::Geometric => select_ladder_evictions(positions, keep, tip),
        GdnSnapshotPolicy::Recent => select_recent_evictions(positions, keep),
        GdnSnapshotPolicy::UniformPrefix => select_uniform_evictions(positions, keep, tip),
    }
}

/// Decode-start trim selection: `select_snapshot_evictions` when nothing is protected (unchanged
/// behaviour); else `select_cap_evictions`, which never picks a protected position.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn select_trim_evictions(
    positions: &[usize],
    keep: usize,
    tip: usize,
    policy: GdnSnapshotPolicy,
    protected: &[usize],
) -> Vec<usize> {
    if protected.iter().any(|p| positions.contains(p)) {
        select_cap_evictions(positions, keep, policy, protected)
    } else {
        select_snapshot_evictions(positions, keep, tip, policy)
    }
}

/// `UniformPrefix` single eviction: index into `existing` to evict when the
/// candidate `tip` (always kept) is added. Survivors are measured as gaps over
/// the sorted sequence `0, survivors..., tip`. Pick the non-protected element
/// whose removal gives (1) the smallest resulting maximum gap; ties -> (2) the
/// smallest merged gap `next - prev`; ties -> (3) the lowest position.
/// `None` when every element is protected (or `existing` is empty).
fn uniform_evict_one(existing: &[usize], tip: usize, protected: Option<usize>) -> Option<usize> {
    let tip = tip.max(existing.iter().copied().max().unwrap_or(0));
    let mut best: Option<(usize, usize, usize, usize)> = None; // (max_gap, merged, pos, idx)
    for i in 0..existing.len() {
        if protected == Some(i) {
            continue;
        }
        let pos = existing[i];
        let mut seq: Vec<usize> = Vec::with_capacity(existing.len() + 2);
        seq.push(0);
        seq.extend(existing.iter().copied());
        seq.push(tip);
        seq.sort_unstable();
        // Merged gap around `pos` in the full sequence (first occurrence).
        let at = seq.iter().position(|&p| p == pos).unwrap_or(0).max(1);
        let merged = seq[at + 1].saturating_sub(seq[at - 1]);
        seq.remove(at);
        let max_gap = seq.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        let key = (max_gap, merged, pos, i);
        if best.is_none_or(|b| (key.0, key.1, key.2) < (b.0, b.1, b.2)) {
            best = Some(key);
        }
    }
    best.map(|b| b.3)
}

/// `UniformPrefix` batch selector (trim path): repeat `uniform_evict_one` on the
/// non-tip set until `keep` survive in total (the max position is the tip and is
/// never evicted). Returns evict indices sorted descending.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn select_uniform_evictions(positions: &[usize], keep: usize, _tip: usize) -> Vec<usize> {
    let n = positions.len();
    if keep == 0 {
        return (0..n).rev().collect();
    }
    if n <= keep {
        return Vec::new();
    }
    let tip_idx = (0..n).fold(0, |b, i| if positions[i] > positions[b] { i } else { b });
    let tip = positions[tip_idx];
    let mut alive: Vec<usize> = (0..n).filter(|&i| i != tip_idx).collect();
    let mut evicted: Vec<usize> = Vec::with_capacity(n - keep);
    while alive.len() + 1 > keep {
        let vals: Vec<usize> = alive.iter().map(|&i| positions[i]).collect();
        match uniform_evict_one(&vals, tip, None) {
            Some(j) => evicted.push(alive.remove(j)),
            None => break,
        }
    }
    evicted.sort_unstable_by(|a, b| b.cmp(a));
    evicted
}

/// `Recent` policy: keep the `keep` highest positions; evict the rest (the
/// lowest-pos ones). Returns evict indices sorted descending.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn select_recent_evictions(positions: &[usize], keep: usize) -> Vec<usize> {
    let n = positions.len();
    if keep == 0 {
        return (0..n).rev().collect();
    }
    if n <= keep {
        return Vec::new();
    }
    // Rank indices by position descending; the first `keep` survive, rest evict.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| positions[b].cmp(&positions[a]));
    let mut evict: Vec<usize> = idx.into_iter().skip(keep).collect();
    evict.sort_unstable_by(|a, b| b.cmp(a)); // descending for safe removal
    evict
}

// =========================================================================
// Geometric-bucket snapshot ladder (shared selector)
// =========================================================================

/// Classify a snapshot position into one of `k` geometric buckets by distance
/// from `tip` (pool-redesign §6.2). Bucket `k-1` is the tip bucket
/// (`dist ∈ [0, tip/2^(k-1))`); each lower index doubles the distance
/// threshold; bucket 0 is the deepest (`dist ∈ [tip/2, ∞)`). The retained set
/// converges to one snap per bucket — approximately `{≤tip/2, ~3tip/4,
/// ~7tip/8, tip}` for k=4 — matching the tip-skewed `matched_len` distribution
/// while still anchoring a deep snapshot for partial-prefix reuse.
///
/// This is the single source of truth for the ladder shape: both the
/// incremental capture path (`capture_snapshot_at_chunk_end`, one new candidate
/// at a time) and the batch decode-start trim (`trim_snapshot_ladder_to`, many
/// at once) classify through this identical function so the resident set is
/// deterministic and consistent across the two cap tiers.
fn gdn_bucket_of(pos: usize, tip: usize, k: usize) -> usize {
    if k <= 1 || tip == 0 || pos >= tip {
        return k.saturating_sub(1);
    }
    let dist = tip - pos;
    let mut b = k - 1;
    let shift = (k - 1) as u32;
    let mut threshold = tip >> shift;
    while b > 0 && threshold > 0 && dist >= threshold {
        b -= 1;
        threshold <<= 1;
    }
    b
}

/// Select which `keep` snapshots of `positions` (paired with arbitrary payload
/// indices) survive a geometric-bucket trim to a SMALLER cap, returning the
/// indices into `positions` to EVICT (NOT keep). This is the batch counterpart
/// to the incremental single-evict loop in `capture_snapshot_at_chunk_end`:
/// instead of removing one element per inserted candidate, it removes
/// `len - keep` elements in one pass so the survivors are one-per-bucket spread
/// the same way the incremental path converges to.
///
/// Algorithm: classify all positions into `keep` buckets (k = keep), then
/// repeatedly evict the smallest-pos element from the most-overfull bucket
/// (ties broken toward the deepest bucket, lowest index — same rotation bias as
/// the incremental path: deep snaps churn, tip bucket is protected) until
/// `len - keep` evictions are done. Deterministic: same input → same eviction
/// set, preserving harness reproducibility.
///
/// `tip` is the current session position (largest pos). Returns evict indices
/// sorted descending so the caller can `remove` them without shifting.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn select_ladder_evictions(positions: &[usize], keep: usize, tip: usize) -> Vec<usize> {
    let n = positions.len();
    if keep == 0 {
        return (0..n).rev().collect();
    }
    if n <= keep {
        return Vec::new();
    }
    let k = keep;
    // bucket index per element.
    let buckets: Vec<usize> = positions.iter().map(|&p| gdn_bucket_of(p, tip, k)).collect();
    let mut alive: Vec<bool> = vec![true; n];
    let mut to_evict = n - keep;
    let mut evicted: Vec<usize> = Vec::with_capacity(to_evict);
    while to_evict > 0 {
        // Count live elements per bucket; find the bucket whose live count
        // most exceeds 1 (overfull), ties → lowest bucket index (deepest).
        let mut counts = vec![0usize; k];
        for i in 0..n {
            if alive[i] {
                counts[buckets[i]] += 1;
            }
        }
        let mut target_bucket: Option<usize> = None;
        let mut best_excess: isize = 0;
        for (b, &count) in counts.iter().enumerate().take(k) {
            let excess = count as isize - 1;
            if excess > best_excess {
                best_excess = excess;
                target_bucket = Some(b);
            }
        }
        // No bucket has >1 live element but we still must evict (more buckets
        // than survivors should hold): fall back to evicting the smallest-pos
        // live element overall (deepest position rotates out first).
        let victim = match target_bucket {
            Some(b) => {
                // smallest-pos live element in bucket b.
                let mut pick: Option<usize> = None;
                for i in 0..n {
                    if alive[i] && buckets[i] == b {
                        match pick {
                            None => pick = Some(i),
                            Some(j) if positions[i] < positions[j] => pick = Some(i),
                            _ => {}
                        }
                    }
                }
                pick
            }
            None => {
                let mut pick: Option<usize> = None;
                for i in 0..n {
                    if alive[i] {
                        match pick {
                            None => pick = Some(i),
                            Some(j) if positions[i] < positions[j] => pick = Some(i),
                            _ => {}
                        }
                    }
                }
                pick
            }
        };
        match victim {
            Some(i) => {
                alive[i] = false;
                evicted.push(i);
                to_evict -= 1;
            }
            None => break, // defensive: nothing live (unreachable for n>keep)
        }
    }
    evicted.sort_unstable_by(|a, b| b.cmp(a)); // descending for safe removal
    evicted
}

/// Non-aligned radix reuse isolation diagnostic (task 10-28-radix-nonaligned-reuse,
/// WP2). `LAIATH_RADIX_TAIL_DIAG` set (and not "0") enables `radix_tail_diag`
/// lines on stderr (one `eprint!` per line); unset = zero work, zero output.
/// Points: P1 publish of the cold session, P2 entry block re-hashed at hit
/// time (before the COW copy), P3 destination after the COW copy, P4 after
/// replay, P5 publish of the hit session. Hit numbering is a process-wide
/// counter (serial requests assumed). The hash helpers take NO lock; each
/// call site notes which lock it runs under.
pub mod radix_tail_diag {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

    static CUR_HIT: AtomicU64 = AtomicU64::new(0);
    static CUR_REQ: AtomicU64 = AtomicU64::new(0);
    static CUR_SNAP: AtomicUsize = AtomicUsize::new(0);
    static CUR_HNF: AtomicUsize = AtomicUsize::new(0);
    static CUR_TAIL: AtomicUsize = AtomicUsize::new(0);
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    static P1_DONE: AtomicBool = AtomicBool::new(false);
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    static P4_DONE_HIT: AtomicU64 = AtomicU64::new(0);
    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    static P5_DONE_HIT: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn enabled() -> bool {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            laiath_diag::diag_env!("LAIATH_RADIX_TAIL_DIAG")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false)
        })
    }

    /// Record which request the following diag lines belong to.
    pub fn set_req(req: u64) {
        CUR_REQ.store(req, Ordering::Relaxed);
    }

    /// Start a new hit: bumps the hit counter and remembers its geometry.
    pub fn begin_hit(snap_pos: usize, head_n_full: usize, tail: usize) -> u64 {
        CUR_SNAP.store(snap_pos, Ordering::Relaxed);
        CUR_HNF.store(head_n_full, Ordering::Relaxed);
        CUR_TAIL.store(tail, Ordering::Relaxed);
        CUR_HIT.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn cur_hit() -> u64 {
        CUR_HIT.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(feature = "sycl"), allow(dead_code))]
    fn line(s: String) {
        eprintln!("{s}");
    }

    #[cfg(feature = "sycl")]
    mod imp {
        use super::*;
        use crate::model::session_cache::GpuSessionCache;

        const FNV0: u64 = 0xcbf29ce484222325;

        fn fnv(mut h: u64, b: &[u8]) -> u64 {
            for &x in b {
                h ^= x as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h
        }

        fn d2h(src: *const u8, n: usize, buf: &mut Vec<u8>) -> bool {
            buf.clear();
            buf.resize(n, 0);
            if n == 0 {
                return true;
            }
            unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(buf.as_mut_ptr(), src, n as i64) == 0 }
        }

        /// (K base, K bytes/position, V base, V bytes/position) of FA layer `layer`.
        fn geom(gc: &GpuSessionCache, layer: usize) -> Option<(*const u8, usize, *const u8, usize)> {
            if let Some(tq) = gc.fa_backing_tq.as_ref() {
                let n_kv = tq.n_kv_heads;
                Some((tq.k_mut_ptr(layer) as *const u8, n_kv * 96, tq.v_mut_ptr(layer) as *const u8, n_kv * 64))
            } else if let Some(b) = gc.fa_backing.as_ref() {
                let s = b.kv_stride_for(layer) * std::mem::size_of::<u16>();
                Some((b.k_mut_ptr(layer) as *const u8, s, b.v_mut_ptr(layer) as *const u8, s))
            } else {
                None
            }
        }

        /// One `radix_tail_diag` line per FA layer. `refs[layer]` = block ids
        /// (shared blocks 0..head_n_full, then the block holding the tail).
        pub fn emit_kv(
            gc: &GpuSessionCache,
            point: &str,
            hit: u64,
            refs: &[Vec<u32>],
            head_n_full: usize,
            tail: usize,
            snap_pos: usize,
        ) {
            let req = CUR_REQ.load(Ordering::Relaxed);
            let page = gc.page_size;
            let mut buf: Vec<u8> = Vec::new();
            for (layer, ids) in refs.iter().enumerate() {
                let Some((kb, kp, vb, vp)) = geom(gc, layer) else {
                    line(format!("radix_tail_diag point={point} hit={hit} req={req} layer={layer} unsupported_backing"));
                    return;
                };
                let mut shared = FNV0;
                let mut ok = true;
                for &bid in ids.iter().take(head_n_full) {
                    let bid = bid as usize;
                    ok &= d2h(unsafe { kb.add(bid * page * kp) }, page * kp, &mut buf);
                    shared = fnv(shared, &buf);
                    ok &= d2h(unsafe { vb.add(bid * page * vp) }, page * vp, &mut buf);
                    shared = fnv(shared, &buf);
                }
                let head_id = if head_n_full < ids.len() { Some(ids[head_n_full] as usize) } else { None };
                let (mut kh, mut kt, mut vh, mut vt) = (FNV0, FNV0, FNV0, FNV0);
                if let Some(bid) = head_id {
                    ok &= d2h(unsafe { kb.add(bid * page * kp) }, page * kp, &mut buf);
                    let t = tail.min(page) * kp;
                    kh = fnv(kh, &buf[..t]);
                    kt = fnv(kt, &buf[t..]);
                    ok &= d2h(unsafe { vb.add(bid * page * vp) }, page * vp, &mut buf);
                    let t = tail.min(page) * vp;
                    vh = fnv(vh, &buf[..t]);
                    vt = fnv(vt, &buf[t..]);
                }
                let bid_s = head_id.map(|b| b as i64).unwrap_or(-1);
                line(format!(
                    "radix_tail_diag point={point} hit={hit} req={req} layer={layer} block_id={bid_s} \
                     shared={shared:016x} k_head={kh:016x} k_tail={kt:016x} v_head={vh:016x} v_tail={vt:016x} \
                     tail={tail} hnf={head_n_full} snap_pos={snap_pos} d2h_ok={}",
                    ok as u8
                ));
            }
        }

        /// GDN slot digest line (P1 / P2 only).
        pub fn emit_gdn(
            pool: &crate::model::gdn_state_pool::GdnStatePool,
            point: &str,
            hit: u64,
            slot: laiath_cache::GdnSlotId,
            gdn_pos: usize,
            snap_pos: usize,
        ) {
            let req = CUR_REQ.load(Ordering::Relaxed);
            let sb = pool.state_elems_per_layer() * std::mem::size_of::<f32>();
            let cb = pool.conv_elems_per_layer() * std::mem::size_of::<f32>();
            let mut h = FNV0;
            let mut ok = true;
            let mut buf: Vec<u8> = Vec::new();
            for il in 0..pool.num_gdn_layers() {
                ok &= d2h(pool.gdn_state_ptr(il, slot) as *const u8, sb, &mut buf);
                h = fnv(h, &buf);
                ok &= d2h(pool.gdn_conv_state_ptr(il, slot) as *const u8, cb, &mut buf);
                h = fnv(h, &buf);
            }
            line(format!(
                "radix_tail_diag point={point} hit={hit} req={req} gdn={h:016x} gdn_pos={gdn_pos} snap_pos={snap_pos} d2h_ok={}",
                ok as u8
            ));
        }

        /// P1 / P5 at a radix publish. `refs` = per-layer block ids the
        /// session publishes; `snaps` = GDN snapshots published with them.
        /// hit==0 -> P1 (once, one geometry per snapshot pos); hit>0 -> P5
        /// (once per hit, the hit's geometry).
        pub fn emit_publish(
            gc: &GpuSessionCache,
            pool: Option<&crate::model::gdn_state_pool::GdnStatePool>,
            refs: &[Vec<u32>],
            snaps: &[(usize, laiath_cache::GdnSlotId)],
            fallback_len: usize,
        ) {
            let hit = cur_hit();
            let page = gc.page_size.max(1);
            if hit == 0 {
                if P1_DONE.swap(true, Ordering::Relaxed) {
                    return;
                }
                let mut pos_list: Vec<usize> = snaps.iter().map(|(p, _)| *p).collect();
                if pos_list.is_empty() {
                    pos_list.push(fallback_len);
                }
                for pos in pos_list {
                    emit_kv(gc, "P1", 0, refs, pos / page, pos % page, pos);
                    if let (Some(pool), Some((_, sid))) = (pool, snaps.iter().find(|(p, _)| *p == pos)) {
                        emit_gdn(pool, "P1", 0, *sid, pos, pos);
                    }
                }
            } else {
                if P5_DONE_HIT.swap(hit, Ordering::Relaxed) == hit {
                    return;
                }
                emit_kv(
                    gc, "P5", hit, refs,
                    CUR_HNF.load(Ordering::Relaxed),
                    CUR_TAIL.load(Ordering::Relaxed),
                    CUR_SNAP.load(Ordering::Relaxed),
                );
            }
        }

        /// P4: after replay of the hit session (once per hit).
        pub fn emit_replay_done(gc: &GpuSessionCache) {
            let hit = cur_hit();
            if hit == 0 || P4_DONE_HIT.swap(hit, Ordering::Relaxed) == hit {
                return;
            }
            let refs: Vec<Vec<u32>> = gc
                .fa_block_tables
                .as_ref()
                .map(|t| t.iter().map(|l| l.iter().map(|&b| b as u32).collect()).collect())
                .unwrap_or_default();
            emit_kv(
                gc, "P4", hit, &refs,
                CUR_HNF.load(Ordering::Relaxed),
                CUR_TAIL.load(Ordering::Relaxed),
                CUR_SNAP.load(Ordering::Relaxed),
            );
        }

        /// Convert published `block_refs` (already u32 BlockIds).
        pub fn to_refs(br: &[Vec<laiath_cache::memory::BlockId>]) -> Vec<Vec<u32>> {
            br.iter().map(|l| l.iter().map(|&b| b as u32).collect()).collect()
        }
    }
    #[cfg(feature = "sycl")]
    pub use imp::*;
}

// =========================================================================
// Rev R1 retention core (plan.md §12.3: C-REFS, C-KCAP, C-PROT, C-CAP, C-SEED)
// =========================================================================

/// Refcount operations on GDN pool slots (C-REFS). Implemented by
/// `GdnStatePool` (sycl) and by a test fake whose `inc_ref` panics at ref 0.
pub trait GdnSlotRefs {
    fn inc_ref(&self, s: laiath_cache::GdnSlotId);
    /// `true` iff the slot hit 0 (went back to the free list).
    fn dec_ref(&self, s: laiath_cache::GdnSlotId) -> bool;
    fn ref_count(&self, s: laiath_cache::GdnSlotId) -> u32;
}

/// Default retained boundary snapshots per radix entry.
const BOUNDARY_CAP_PER_ENTRY: usize = 4;

/// Default boundary cap (C-S1PCAP, plan.md 16.13): `min(4, cache_region /
/// max_concurrent)`, at least 1. Uses the configured `max_concurrent`, not
/// `active_warm`, so the cap holds under serial prewarm (`k_warm` counts only
/// in-flight warm turns).
pub fn default_boundary_cap(cache_region: usize, max_concurrent: usize) -> usize {
    BOUNDARY_CAP_PER_ENTRY
        .min(cache_region / max_concurrent.max(1))
        .max(1)
}

/// Pure form of [`boundary_cap`]: a parsable `env` value wins, else the default.
pub fn boundary_cap_from(env: Option<&str>, cache_region: usize, max_concurrent: usize) -> usize {
    env.and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| default_boundary_cap(cache_region, max_concurrent))
}

/// `LAIATH_GDN_BOUNDARY_CAP` when set, else `min(4, region / max_concurrent)`
/// (C-KCAP, C-S1PCAP).
pub fn boundary_cap(cache_region: usize, max_concurrent: usize) -> usize {
    boundary_cap_from(
        std::env::var("LAIATH_GDN_BOUNDARY_CAP").ok().as_deref(),
        cache_region,
        max_concurrent,
    )
}

/// K = total snapshots one session's entry retains (C-KCAP):
/// `min(slots - 2, cap, region).max(1)`. `cache_region` is the usable cache
/// region (`num_slots - reserved_live`). One formula for capture, seed, finalize.
pub fn max_boundary_snaps_for(num_slots: usize, cache_region: usize, boundary_cap: usize) -> usize {
    num_slots
        .saturating_sub(2)
        .min(boundary_cap)
        .min(cache_region)
        .max(1)
}

/// Concurrency-scaled warm clamp (C-CLAMP, D4): a warm turn's K shrinks so
/// `active_warm` concurrent warm sessions fit in half the cache region.
pub fn k_warm(k: usize, region: usize, active_warm: usize) -> usize {
    k.min(region / (2 * active_warm.max(1))).max(1)
}

/// Per-session share of the cache region for a cold session on a server with `sessions` concurrent sessions: with
/// the full-region K, one finishing session's extra rung evicts another session's only published rung
/// (`alloc_with_evict_kind` -> LRU leaf).
pub fn k_share(k: usize, region: usize, sessions: usize) -> usize {
    k.min(region / sessions.max(1)).max(1)
}

/// Pool-level count of in-flight warm turns plus the last logged `k_warm`.
#[derive(Clone, Debug)]
pub struct WarmCounter {
    active: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    last_k_warm: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Default for WarmCounter {
    fn default() -> Self {
        Self {
            active: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            last_k_warm: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX)),
        }
    }
}

impl WarmCounter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one warm turn until the returned guard drops.
    pub fn enter(&self) -> WarmTurnGuard {
        self.active.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        WarmTurnGuard { active: self.active.clone() }
    }

    pub fn active(&self) -> usize {
        self.active.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// `k_warm` for the current `active` (read after this slot's `enter()`);
    /// logs `gdn_warm_clamp` on the first evaluation and on each change.
    pub fn eval(&self, k: usize, region: usize) -> usize {
        let active = self.active();
        let v = k_warm(k, region, active);
        if self.last_k_warm.swap(v, std::sync::atomic::Ordering::SeqCst) != v {
            tracing::info!(
                event = "gdn_warm_clamp",
                k,
                k_warm = v,
                region,
                active_warm = active,
            );
        }
        v
    }
}

/// RAII warm-turn registration; decrements the counter on drop.
#[derive(Debug)]
pub struct WarmTurnGuard {
    active: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Drop for WarmTurnGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Positions the finalize cap must never drop (C-PROT): the highest rung
/// `<= persist` plus, when `k >= 2` and `dflash2_w = Some(w > 1)`, the highest
/// rung `<= persist - (w - 1)`. Empty when `k < 2` (only the tip is kept then).
pub fn finalize_protected(
    positions: &[usize],
    persist: usize,
    dflash2_w: Option<usize>,
    k: usize,
) -> Vec<usize> {
    if k < 2 {
        return Vec::new();
    }
    let mut out: Vec<usize> = Vec::new();
    if let Some(p) = positions.iter().copied().filter(|&p| p > 0 && p <= persist).max() {
        out.push(p);
    }
    if let Some(w) = dflash2_w {
        if w > 1 {
            let horizon = persist.saturating_sub(w - 1);
            if let Some(p) = positions.iter().copied().filter(|&p| p > 0 && p <= horizon).max() {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// One eviction step (hoisted from `capture_snapshot_at_chunk_end`; plan §12.11
/// SPLIT-1). `existing` = resident positions WITHOUT the candidate `tip`, which
/// is added virtually. Returns the index into `existing` to evict, or `None`.
/// `protected_positions` are never returned; the (highest) non-tip protected
/// position maps onto the selectors' single anchor index.
fn cap_evict_one(
    existing: &[usize],
    tip: usize,
    k: usize,
    policy: GdnSnapshotPolicy,
    protected_positions: &[usize],
) -> Option<usize> {
    let is_prot = |p: usize| p != tip && protected_positions.contains(&p);
    let anchor_idx: Option<usize> = existing
        .iter()
        .enumerate()
        .filter(|(_, p)| is_prot(**p))
        .max_by_key(|(_, p)| **p)
        .map(|(i, _)| i);
    let k = k.max(1);
    let picked: Option<usize> = match policy {
        GdnSnapshotPolicy::Geometric => {
            let mut ev: Option<usize> = None;
            for b in 0..k {
                let mut min_in_b: Option<(usize, usize)> = None; // (idx, pos)
                let mut count_in_b: usize = 0;
                for (idx, p) in existing.iter().enumerate() {
                    if gdn_bucket_of(*p, tip, k) == b {
                        count_in_b += 1;
                        // The anchor occupies its bucket but is never the target.
                        if anchor_idx == Some(idx) {
                            continue;
                        }
                        match min_in_b {
                            None => min_in_b = Some((idx, *p)),
                            Some((_, mp)) if *p < mp => min_in_b = Some((idx, *p)),
                            _ => {}
                        }
                    }
                }
                // New candidate adds +1 to bucket k-1 only.
                let effective = if b == k - 1 { count_in_b + 1 } else { count_in_b };
                if effective >= 2 {
                    if let Some((idx, _)) = min_in_b {
                        ev = Some(idx);
                        break;
                    }
                }
            }
            ev
        }
        GdnSnapshotPolicy::UniformPrefix => uniform_evict_one(existing, tip, anchor_idx),
        GdnSnapshotPolicy::Recent => existing
            .iter()
            .enumerate()
            .filter(|(idx, _)| anchor_idx != Some(*idx))
            .min_by_key(|(_, p)| **p)
            .map(|(idx, _)| idx),
    };
    match picked {
        // A selector can only skip one anchor; fall back to the lowest
        // unprotected index if it returned another protected element.
        Some(i) if is_prot(existing[i]) => existing
            .iter()
            .enumerate()
            .filter(|(_, p)| !is_prot(**p))
            .min_by_key(|(_, p)| **p)
            .map(|(i, _)| i),
        other => other,
    }
}

/// Outcome of one chunk-end capture decision (C-STEP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureStep {
    /// Rule P: `session_pos` is above the persist cap; nothing evicted or allocated.
    SkippedAbovePersist,
    /// No-op: position already pending, or `session_pos` is 0 / not past `prev_pos`.
    Dedup,
    /// New rung pushed; `evicted` is the position of the victim dropped for it.
    Captured { evicted: Option<usize> },
    /// Alloc failed; `restored` = the shared victim was pushed back (rule E).
    Failed { restored: bool },
}

/// Decision core of `capture_snapshot_at_chunk_end` (C-STEP). Order: guard,
/// rule P, dedup, victim selection with cap `k_eff`, alloc. A shared victim
/// (ref > 1) has its `dec_ref` deferred until the alloc result is known, so a
/// failed alloc can restore it with no `inc_ref` (rule E); an unshared victim is
/// released before the alloc to free its slot. `anchor_w = Some(w)` is the
/// DFlash2 reuse window (protects the highest rung `<= tip - (w - 1)`).
#[allow(clippy::too_many_arguments)] // pub API; a params struct would change every caller
pub fn ladder_capture_step<R: GdnSlotRefs, E: std::fmt::Display>(
    pending: &mut Vec<(usize, laiath_cache::GdnSlotId)>,
    refs: &R,
    session_pos: usize,
    prev_pos: usize,
    k_eff: usize,
    policy: GdnSnapshotPolicy,
    persist_cap: Option<usize>,
    anchor_w: Option<usize>,
    alloc: impl FnOnce() -> Result<laiath_cache::GdnSlotId, E>,
) -> CaptureStep {
    ladder_capture_step_protecting(pending, refs, session_pos, prev_pos, k_eff, policy, persist_cap, anchor_w, &[], alloc)
}

/// Protected rungs of a chunk-end capture: `protect_snap_pos` and `pin`, then `extras`
/// (hint boundaries) while the list and the DFlash2 `anchor` stay below `k - 1`, so the
/// ladder always has a victim even when the live pin count drifted after admission.
pub fn ladder_protect_list(
    protect_snap_pos: Option<usize>,
    pin: Option<usize>,
    extras: &[usize],
    k: usize,
    anchor: bool,
) -> Vec<usize> {
    let mut list: Vec<usize> = protect_snap_pos.into_iter().chain(pin).collect();
    for &p in extras {
        if list.len() + anchor as usize >= k.max(1) - 1 {
            break;
        }
        if !list.contains(&p) {
            list.push(p);
        }
    }
    list
}

/// `ladder_capture_step` with more protected rungs: every position in `protect` is never chosen as
/// the victim (the prefill-group split snapshot of an AutoThink group, CT-A5, and the hint pin; they
/// join the DFlash2 anchor in the protected set of `cap_evict_one`). `&[]` is `ladder_capture_step`.
#[allow(clippy::too_many_arguments)] // pub API; a params struct would change every caller
pub fn ladder_capture_step_protecting<R: GdnSlotRefs, E: std::fmt::Display>(
    pending: &mut Vec<(usize, laiath_cache::GdnSlotId)>,
    refs: &R,
    session_pos: usize,
    prev_pos: usize,
    k_eff: usize,
    policy: GdnSnapshotPolicy,
    persist_cap: Option<usize>,
    anchor_w: Option<usize>,
    protect: &[usize],
    alloc: impl FnOnce() -> Result<laiath_cache::GdnSlotId, E>,
) -> CaptureStep {
    if session_pos == 0 || session_pos <= prev_pos {
        return CaptureStep::Dedup;
    }
    if let Some(c) = persist_cap {
        if session_pos > c {
            tracing::info!(
                event = "radix_snapshot_capture_skipped",
                pos = session_pos,
                persist_cap = c,
                src = "chunk_end",
            );
            return CaptureStep::SkippedAbovePersist;
        }
    }
    // Dedup BEFORE eviction (a decode-path capture may already hold this position).
    if pending.iter().any(|(p, _)| *p == session_pos) {
        return CaptureStep::Dedup;
    }
    let k = k_eff.max(1);
    let tip = session_pos;
    let mut evicted: Option<usize> = None;
    // (pos, slot) of a shared victim whose dec_ref is deferred.
    let mut deferred: Option<(usize, laiath_cache::GdnSlotId)> = None;
    if pending.len() >= k {
        // DFlash2 REUSE ANCHOR: protect the largest retained boundary inside the
        // reuse horizon so one DFlash2-forkable snapshot survives. Needs `k >= 2`.
        let positions: Vec<usize> = pending.iter().map(|(p, _)| *p).collect();
        let mut protected: Vec<usize> = match anchor_w {
            Some(w) if w > 1 && k >= 2 => {
                let horizon = tip.saturating_sub(w - 1);
                positions
                    .iter()
                    .copied()
                    .filter(|p| *p > 0 && *p <= horizon)
                    .max()
                    .into_iter()
                    .collect()
            }
            _ => Vec::new(),
        };
        for &p in protect {
            if !protected.contains(&p) {
                protected.push(p);
            }
        }
        if let Some(idx) = cap_evict_one(&positions, tip, k, policy, &protected) {
            let (pos, slot) = pending.remove(idx);
            if refs.ref_count(slot) > 1 {
                deferred = Some((pos, slot));
            } else {
                refs.dec_ref(slot);
            }
            evicted = Some(pos);
            tracing::info!(
                event = "radix_snapshot_evicted",
                pos = pos,
                tip = tip,
                cap = k,
                policy = policy.as_str(),
            );
        }
        // No-collision branch is unreachable by pigeonhole; the non-evict
        // fallthrough is safe (the next insertion resolves the over-cap state).
    }
    match alloc() {
        Ok(slot) => {
            pending.push((session_pos, slot));
            if let Some((_, v)) = deferred {
                refs.dec_ref(v);
            }
            tracing::info!(
                event = "radix_snapshot_captured",
                pos = session_pos,
                slot_id = slot.0,
                src = "chunk_end",
            );
            CaptureStep::Captured { evicted }
        }
        Err(e) => {
            tracing::warn!(
                event = "radix_snapshot_capture_err",
                pos = session_pos,
                error = %e,
            );
            match deferred {
                Some((pos, slot)) if pending.is_empty() => {
                    pending.push((pos, slot));
                    tracing::info!(
                        event = "radix_snapshot_victim_restored",
                        pos = pos,
                        slot_id = slot.0,
                    );
                    CaptureStep::Failed { restored: true }
                }
                Some((_, slot)) => {
                    refs.dec_ref(slot);
                    CaptureStep::Failed { restored: false }
                }
                None => CaptureStep::Failed { restored: false },
            }
        }
    }
}

/// Indices (descending) of `positions` (sorted ascending, last = tip) to evict
/// so at most `k` survive (C-CAP). Never the tip, never a protected position;
/// the result exceeds `k` only if every non-tip element is protected.
pub fn select_cap_evictions(
    positions: &[usize],
    k: usize,
    policy: GdnSnapshotPolicy,
    protected: &[usize],
) -> Vec<usize> {
    let n = positions.len();
    let k = k.max(1);
    if n <= k {
        return Vec::new();
    }
    let tip = positions[n - 1];
    let mut alive: Vec<usize> = (0..n - 1).collect();
    let mut evicted: Vec<usize> = Vec::with_capacity(n - k);
    while alive.len() + 1 > k {
        let vals: Vec<usize> = alive.iter().map(|&i| positions[i]).collect();
        let j = cap_evict_one(&vals, tip, k, policy, protected).or_else(|| {
            vals.iter()
                .enumerate()
                .filter(|(_, p)| !protected.contains(p))
                .min_by_key(|(_, p)| **p)
                .map(|(j, _)| j)
        });
        match j {
            Some(j) => evicted.push(alive.remove(j)),
            None => break,
        }
    }
    evicted.sort_unstable_by(|a, b| b.cmp(a));
    evicted
}

/// Apply `select_cap_evictions` to `rungs` (sorted ascending by position),
/// `dec_ref`ing each dropped slot exactly once. Returns the dropped indices.
pub fn cap_rungs_to_k<R: GdnSlotRefs>(
    rungs: &mut Vec<(usize, laiath_cache::GdnSlotId)>,
    refs: &R,
    k: usize,
    policy: GdnSnapshotPolicy,
    protected: &[usize],
) -> Vec<usize> {
    let positions: Vec<usize> = rungs.iter().map(|(p, _)| *p).collect();
    let evict = select_cap_evictions(&positions, k, policy, protected);
    for &i in &evict {
        let (_, slot) = rungs.remove(i);
        refs.dec_ref(slot);
    }
    evict
}

/// Offload cap (C-TIER): K bounds resident + disk rungs together. Selection runs
/// over the union of positions (a position in both tiers counts once and is
/// dropped from both). Returns `(resident_idx, disk_idx)` to drop, each
/// descending for safe removal. The caller `dec_ref`s resident drops and passes
/// disk drops to `RadixTree::release_disk_objects`.
pub fn cap_tiers_to_k(
    resident: &[(usize, laiath_cache::GdnSlotId)],
    disk: &[(usize, laiath_cache::radix::DiskId)],
    k: usize,
    policy: GdnSnapshotPolicy,
    protected: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let mut union: Vec<usize> = resident
        .iter()
        .map(|(p, _)| *p)
        .chain(disk.iter().map(|(p, _)| *p))
        .collect();
    union.sort_unstable();
    union.dedup();
    let dropped: Vec<usize> = select_cap_evictions(&union, k, policy, protected)
        .into_iter()
        .map(|i| union[i])
        .collect();
    let pick = |pos: usize| dropped.contains(&pos);
    let mut r: Vec<usize> = (0..resident.len()).filter(|&i| pick(resident[i].0)).collect();
    let mut d: Vec<usize> = (0..disk.len()).filter(|&i| pick(disk[i].0)).collect();
    r.sort_unstable_by(|a, b| b.cmp(a));
    d.sort_unstable_by(|a, b| b.cmp(a));
    (r, d)
}

/// Fork-time seed (C-SEED): select first over `{p in entry : 0 < p <= matched_len}`
/// (snap_pos included and protected; rungs above `matched_len` never seeded),
/// then `inc_ref` only the kept slots that are still live (ref > 0). Returns the
/// seeded rungs, ascending; the caller owns one ref on each.
pub fn seed_from_matched<R: GdnSlotRefs>(
    entry: &[(usize, laiath_cache::GdnSlotId)],
    refs: &R,
    matched_len: usize,
    snap_pos: usize,
    k: usize,
    policy: GdnSnapshotPolicy,
    protected: &[usize],
) -> Vec<(usize, laiath_cache::GdnSlotId)> {
    let mut cand: Vec<(usize, laiath_cache::GdnSlotId)> = entry
        .iter()
        .copied()
        .filter(|(p, _)| *p > 0 && *p <= matched_len)
        .collect();
    cand.sort_by_key(|(p, _)| *p);
    let mut prot: Vec<usize> = protected.to_vec();
    prot.push(snap_pos);
    let positions: Vec<usize> = cand.iter().map(|(p, _)| *p).collect();
    let evict = select_cap_evictions(&positions, k, policy, &prot);
    for &i in &evict {
        cand.remove(i);
    }
    cand.retain(|(_, s)| refs.ref_count(*s) > 0);
    for (_, s) in &cand {
        refs.inc_ref(*s);
    }
    cand
}

// =========================================================================
// impl GpuSessionCache
// =========================================================================

/// C-RB: the sequential rotated verify stops after the step whose output
/// mismatched the next draft, so the commit index must equal the executed one.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn seq_rollback_matches(executed: usize, commit_idx: usize) -> bool {
    executed == commit_idx
}

#[cfg(feature = "sycl")]
impl GpuSessionCache {
    /// C-RB: true while the sequential rotated verify route has an unconsumed
    /// early-break marker (WP-S1q3 relaxes the pool precondition on it).
    pub fn seq_verify_pending(&self) -> bool {
        self.seq_verify_executed.is_some()
    }

    /// Mem-fit reuse (2026-06-14): ensure this (primary) cache's
    /// `multi_scratch` exists and is sized for the batched cascade, then
    /// return its `sdp_part_*` device pointers so the batched MTP DRAFT
    /// cascade can REUSE the VERIFY cascade's partials (no separate draft
    /// allocation). Draft runs before verify within a scheduler round and
    /// both fully sync (argmax D→H) before the other starts, so the single
    /// buffer is never accessed concurrently.
    ///
    /// Sized at `seq_len = n * CASCADE_VERIFY_M` (≤ MAX_CASCADE_N *
    /// CASCADE_VERIFY_M = 12) → the cascade-instance gate in `alloc_soa`
    /// allocates the full MAX_CASCADE_N-region partials, exactly what the
    /// verify path (M ≤ CASCADE_VERIFY_M) reuses without realloc. The draft
    /// (m=1) writes ¼ of that, so it always fits.
    ///
    /// Returns `(null, null, null)`-equivalent `None` only on alloc failure.
    pub fn ensure_cascade_draft_part_ptrs(
        &mut self,
        gpu: &GpuDevice,
        weights: &ModelWeights,
        n: usize,
    ) -> Result<(*mut f32, *mut f32, *mut f32), anyhow::Error> {
        let seq_len = n * crate::model::utils::CASCADE_VERIFY_M;
        if self.multi_seq_len < seq_len || self.multi_scratch.is_none() {
            self.multi_scratch = Some(ScratchBuffers::alloc_soa(gpu, seq_len, n, weights)?);
            self.multi_seq_len = seq_len;
        }
        let buf = self.multi_scratch.as_mut().expect("multi_scratch ensured above");
        buf.cascade_part_ptrs(n).ok_or_else(|| {
            anyhow::anyhow!(
                "ensure_cascade_draft_part_ptrs: multi_scratch lacks cascade regions for n={n}"
            )
        })
    }

    /// Release the persistent chunked-prefill `ScratchBuffers` once a
    /// request's prefill is fully complete and it is about to enter steady-
    /// state decode. `chunked_scratch` is grown (never shrunk) to the
    /// largest prefill chunk seen this session — e.g. ~2.1 GiB at
    /// chunk=4096 — and without this call it stays resident for the entire
    /// rest of the session, including pure autoregressive decode where only
    /// a seq_len=1-sized scratch buffer is ever needed. Freeing it here
    /// reclaims that headroom (VRAM-budget fix on 32K-context configs
    /// running close to the device memory limit).
    ///
    /// Safe / transparent: every call site that reuses `chunked_scratch`
    /// (`prefill_from_pos_qwen`, the Gemma 4 chunked-prefill/verify paths)
    /// already gates on `chunked_scratch.is_some() && chunked_scratch_seq_len
    /// >= new_len` before reusing it, falling back to a fresh
    /// `ScratchBuffers::alloc_soa_opt` otherwise — so setting this to `None`
    /// simply makes the NEXT prefill chunk (of a future request in this
    /// session) take that existing realloc path instead of reusing a stale
    /// buffer. No new size-check gate is needed; the existing one already
    /// covers the `None` case correctly.
    ///
    /// Caller contract: only call this AFTER anything that still needs to
    /// read `chunked_scratch` this request has run — in particular, MTP
    /// prefill's `mtp_donor` overlay (`mtp_prefill_soa`'s `main_scratch`
    /// argument, `mtp_qwen.rs::acquire_bp_scratch`) borrows INTO this
    /// buffer's dead arena f32 region and MUST run first. Calling this before
    /// that overlay runs would free the buffer out from under the donor
    /// borrow (dangling aliases). It is called once, at the prefill→decode
    /// transition, from `laiath-engine::state.rs` (both the plain-AR
    /// `RequestState::Decoding` transition and the tail of
    /// `step_spec_mtp_prefill`, after `mtp_prefill_soa` returns).
    pub fn release_chunked_scratch(&mut self) {
        if let Some(buf) = self.chunked_scratch.take() {
            spare_scratch_offer(SpareFlavor::Chunked, buf, self.chunked_scratch_seq_len, self.mtp_bp_reserve_cap);
        }
        self.chunked_scratch_seq_len = 0;
    }

    /// [`Self::release_chunked_scratch`] plus issue 312 WP-MEM1: measure the device bytes the release
    /// freed (VRAM tracker delta) and hand them to the SSD expert pool as decode-time slots
    /// (`ModelWeights::smoe_pool_decode_ext_grow`). Call sites are the prefill-to-decode transitions only.
    /// Behaviour equals `release_chunked_scratch` when the extension is off or its trigger does not hold.
    pub fn release_chunked_scratch_grow_pool(&mut self, weights: &ModelWeights, gpu: &GpuDevice) {
        let before = laiath_kernels::vram_tracker::snapshot().0 as u64;
        let had_scratch = self.chunked_scratch.is_some();
        self.release_chunked_scratch();
        let after = laiath_kernels::vram_tracker::snapshot().0 as u64;
        let freed = before.saturating_sub(after);
        eprintln!("[ssd_pool] decode_ext transition had_chunked_scratch={had_scratch} tracker_before={before} tracker_after={after} freed={freed}");
        weights.smoe_pool_decode_ext_grow(gpu, freed);
    }

    /// Lightweight constructor for decode-only paths (cache-hit, fallback).
    /// Allocates GDN state on GPU but skips FA KV buffers (KV lives in
    /// the engine's SharedKvBacking or is not needed for cache-hit decode).
    ///
    /// `mtp_bp_reserve_cap` defaults to 0 here (no MTP `chunked_scratch`
    /// reserve) — bench/test callers and any non-paged production call site
    /// that provably never carries a live MTP backing should use this.
    /// Non-paged production call sites that CAN go through MTP prefill
    /// (`laiath-engine::state.rs`) must use
    /// [`Self::from_session_with_mtp_reserve`] instead, passing the same
    /// "does this engine have a live MTP backing" signal
    /// (`state.shared_mtp_kv_backing.is_some()`) that
    /// [`Self::from_session_with_paged`] uses via its `mtp_backing` param —
    /// see that function's own resolution of `mtp_bp_reserve_cap` for the
    /// paged path.
    pub fn from_session(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        Self::from_session_inner(session, weights, gpu, true, GdnInit::Upload)
    }

    /// Same as [`Self::from_session`], but explicitly sets
    /// `mtp_bp_reserve_cap` to `mtp_bp_reserve_cap` instead of defaulting it
    /// to 0. Use this at any non-paged call site whose session CAN go
    /// through MTP prefill later, so `acquire_bp_scratch`'s later
    /// `mtp_bp_layout` sizing matches what this cache's `chunked_scratch`
    /// was actually built with (mirrors `from_session_with_paged`'s own
    /// `mtp_backing.is_some()`-gated resolution, generalized for callers
    /// that don't carry a per-call `mtp_backing: Option<Arc<..>>` param).
    pub fn from_session_with_mtp_reserve(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        mtp_bp_reserve_cap: usize,
    ) -> Result<Self, anyhow::Error> {
        let mut cache = Self::from_session_inner(session, weights, gpu, true, GdnInit::Upload)?;
        cache.mtp_bp_reserve_cap = mtp_bp_reserve_cap;
        Ok(cache)
    }

    /// Standalone paged constructor for bench/test use. Creates an internal
    /// SharedBlockPool + SharedKvBacking + RadixTree. No cross-session
    /// sharing is possible since the pool is private to this cache.
    pub fn from_session_standalone(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        Self::from_session_standalone_impl(session, weights, gpu, GdnInit::Upload)
    }

    /// [`Self::from_session_standalone`] with GDN state left uninitialised on
    /// the device. Caller contract: a cold non-causal `prefill_multi_qwen`
    /// must run before any read of GDN state / conv state / bf16 shadows.
    pub fn from_session_standalone_gdn_overwritten(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
    ) -> Result<Self, anyhow::Error> {
        Self::from_session_standalone_impl(session, weights, gpu, GdnInit::DeviceOverwritten)
    }

    fn from_session_standalone_impl(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        gdn_init: GdnInit,
    ) -> Result<Self, anyhow::Error> {
        use std::sync::Arc;

        // Gemma 4 has hybrid SWA+FA layers with DIFFERENT head shapes
        // per type (FA: n_kv=2 head_dim=512; SWA: n_kv=8 head_dim=256).
        // Allocate ONE paged-KV slot per attention layer (FA + SWA),
        // sized to that layer's actual kv_stride.
        // Qwen3.5/3.6 has only FA layers and a single global kv_stride;
        // shape unchanged for them.
        let is_gemma4 = weights.config.is_gemma4();
        // Inkling2Loop: 48 application ranks (8 global, 40 SWA) on one engine backing (WP6).
        let inkling2_slots: Option<Vec<bool>> = if weights.config.is_inkling2_loop() {
            use crate::model::arch::inkling2_loop::forward as i2f;
            let cfg = weights.config.inkling2.as_ref()
                .ok_or_else(|| anyhow::anyhow!("inkling2_loop: config has no inkling2 section"))?;
            Some(i2f::slot_globals(&i2f::build_apps(cfg)?))
        } else {
            None
        };
        let per_layer_kv_strides: Vec<usize> = if let Some(slots) = inkling2_slots.as_ref() {
            vec![8 * 128; slots.len()]
        } else if is_gemma4 {
            weights.layers.iter()
                .filter(|l| matches!(l.layer_type,
                    LayerType::FullAttention | LayerType::SlidingWindow))
                .map(|l| l.n_kv_heads * l.head_dim)
                .collect()
        } else {
            let stride = weights.n_kv_heads * weights.head_dim;
            let n = weights.layer_types.iter()
                .filter(|lt| matches!(lt, LayerType::FullAttention))
                .count();
            vec![stride; n]
        };
        let n_fa_layers = per_layer_kv_strides.len();
        // For SharedBlockPool descriptor (max stride covers the
        // worst-case slot width — the radix path doesn't need
        // per-layer precision since paged writes go through the
        // backing pointer directly).
        let pool_kv_stride = *per_layer_kv_strides.iter().max().unwrap_or(&0);
        let page_size = 64usize;
        let blocks_per_session = session.max_context.div_ceil(page_size);
        // +8 headroom for the internal pool
        let total_blocks = blocks_per_session + 8;

        let shared_fa = Arc::new(laiath_cache::SharedBlockPool::new(
            0, n_fa_layers, total_blocks, page_size, pool_kv_stride,
        ));
        let radix = Arc::new(laiath_cache::radix::RadixTree::new());
        let backend = laiath_cache::KvCacheBackend::new(
            shared_fa, None, radix,
        );

        let pool = laiath_cache::memory::BlockPool::with_blocks(
            total_blocks.max(64), page_size, page_size,
        );
        let coord_layer_types = match inkling2_slots.as_ref() {
            Some(slots) => crate::model::arch::inkling2_loop::kv::rank_layer_types(slots),
            None => weights.layer_types.clone(),
        };
        let coord = laiath_cache::cache::KVCacheCoordinator::new(
            pool, coord_layer_types,
        ).with_backend(backend);
        let coord_arc = Arc::new(std::sync::Mutex::new(coord));

        // Allocate backing — heterogeneous shapes for Gemma 4. Standalone
        // bench/test path keeps SWA at full `total_blocks` (homogeneous
        // per_layer_blocks) → the modulo ring degenerates to identity
        // (`P % total_blocks == P` for P < total_blocks), i.e. full-ctx SWA.
        let fa_backing = Some(Arc::new(if let Some(slots) = inkling2_slots.as_ref() {
            let ring_blocks = crate::model::arch::inkling2_loop::kv::ring_rows_for_chunk(
                crate::model::arch::inkling2_loop::kv::effective_chunk(),
            ) / page_size;
            crate::model::arch::inkling2_loop::kv::alloc_backing(gpu, slots, total_blocks, ring_blocks, 1)?
        } else if is_gemma4 {
            let per_layer_blocks = vec![total_blocks; per_layer_kv_strides.len()];
            crate::model::shared_kv_backing::SharedKvBacking::alloc_per_layer(
                gpu, &per_layer_kv_strides, &per_layer_blocks, page_size,
            )?
        } else {
            let b = crate::model::shared_kv_backing::SharedKvBacking::alloc(
                gpu, n_fa_layers, total_blocks, page_size, pool_kv_stride,
            )?;
            // qwen4moe: per-FA-layer index pool, as the engine pool attaches it (lib.rs KV-pool arm).
            if matches!(weights.config.arch_tag(), crate::model::config::ModelArch::Qwen4Moe) {
                b.with_qwen4moe_idx(gpu)?
            } else if matches!(weights.config.arch_tag(), crate::model::config::ModelArch::Qwen4Exp) {
                // qwen4exp: same index pool, as the engine pool attaches it (lib.rs KV-pool arm).
                b.with_qwen4exp_idx(gpu)?
            } else {
                b
            }
        }));

        // Hold the lock while calling from_session_with_paged — the function
        // does NOT lock coord internally, it only stores the Arc.
        let guard = coord_arc.lock().unwrap();
        let backend_ref = guard.backend()
            .ok_or_else(|| anyhow::anyhow!("from_session: backend missing"))?;
        Self::from_session_with_paged_impl(
            session, weights, gpu,
            backend_ref,
            None, // gdn_pool
            fa_backing,
            None, // fa_backing_tq
            None, // fa_backing_oscar (#528)
            None, // mtp_backing
            coord_arc.clone(),
            gdn_init,
        )
    }

    /// A paged cache whose FA blocks come from the engine-owned pool `kv` (12-11 S2, the batched DFlash2 route of a
    /// Qwen4Moe target): every session built here names the same K/V/index backing and only its block table differs,
    /// which the one-forward batched verify requires (`qwen4moe_batch.rs` "share one KV backing"). Blocks return to
    /// the pool when the cache drops. No GDN pool, no MTP backing, no radix use (the route keeps radix off).
    pub fn from_shared_paged(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        kv: &SharedPagedKv,
    ) -> Result<Self, anyhow::Error> {
        let guard = kv.coord.lock().map_err(|_| anyhow::anyhow!("shared paged KV: coord poisoned"))?;
        let backend_ref = guard.backend()
            .ok_or_else(|| anyhow::anyhow!("shared paged KV: backend missing"))?;
        Self::from_session_with_paged_impl(
            session, weights, gpu,
            backend_ref,
            None, // gdn_pool
            Some(kv.backing.clone()),
            None, // fa_backing_tq
            None, // fa_backing_oscar
            None, // mtp_backing
            kv.coord.clone(),
            GdnInit::Upload,
        )
    }

    fn from_session_inner(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        skip_flat_fa: bool,
        gdn_init: GdnInit,
    ) -> Result<Self, anyhow::Error> {
        let mut gdn_states = Vec::new();
        let mut gdn_conv_states = Vec::new();
        let mut gdn_states_bf16 = Vec::new();
        let mut gdn_conv_states_bf16 = Vec::new();
        let mut fa_kv_k = Vec::new();
        let mut fa_kv_v = Vec::new();
        let mut fa_kv_k_bf16 = Vec::new();
        let mut fa_kv_v_bf16 = Vec::new();
        let mut layer_map = Vec::new();

        let kv_stride = weights.n_kv_heads * weights.head_dim;
        // Step-2.1: pick KV cache dtype from LAIATH_BF16_ACT at session-start.
        // The choice is sticky for the life of the cache — see `kv_is_bf16`.
        let kv_is_bf16 = crate::model::bf16_act::is_enabled();
        let init_plan = gdn_init_plan(gdn_init, kv_is_bf16);
        let sct = laiath_diag::diag_env!("LAIATH_PF_LAYER_TIMING").is_ok_and(|v| v == "1");
        let sct0 = std::time::Instant::now();
        let scm = |tag: &str| if sct { eprintln!("[pf_pre]   sc.{tag} ms={:.2}", sct0.elapsed().as_secs_f64() * 1e3); };

        // H1 fix (192-expert pruned OOM): back all per-GDN-layer buffers with
        // ONE arena per state/conv (and per bf16 shadow) instead of a fresh USM
        // allocation per layer. Kernels capture raw USM pointers → L0 marks
        // "indirect access to all USM" and makes every live allocation resident
        // per submit; N separate per-layer buffers inflate that per-submit
        // resident COUNT past the driver cap. The per-layer aliases below carry
        // the identical pointers/sizes downstream — only the owning allocation
        // count drops. Running element offsets slice each layer's sub-region
        // (no fixed-stride assumption — handles any per-layer size variance).
        let gdn_layer_elems: Vec<(usize, usize)> = weights.layer_types.iter().enumerate()
            .filter(|(_, lt)| matches!(lt, LayerType::Gdn))
            .map(|(il, _)| (session.gdn_state(il).len(), session.gdn_conv_state(il).len()))
            .collect();
        let total_gdn_state: usize = gdn_layer_elems.iter().map(|&(s, _)| s).sum();
        let total_gdn_conv: usize = gdn_layer_elems.iter().map(|&(_, c)| c).sum();
        // The budget (`q4m_offload_pool_slots` work term) sizes the same arenas through the shared helper.
        debug_assert_eq!(
            session_gdn_arena_bytes(&gdn_layer_elems, kv_is_bf16),
            (total_gdn_state as u64 + total_gdn_conv as u64) * if kv_is_bf16 { 6 } else { 4 }
        );
        // dGPU 3-tier: the previous cache's arenas of the same shape (fully re-initialised below).
        scm("enter");
        let spare = spare_gdn_arenas_take((total_gdn_state, total_gdn_conv, kv_is_bf16));
        if sct { eprintln!("[pf_pre]   sc.spare_hit={}", spare.is_some()); }
        let (gdn_state_arena, gdn_conv_arena, gdn_state_bf16_arena, gdn_conv_bf16_arena) = match spare {
            Some(a) => a,
            None => (
                if total_gdn_state > 0 { Some(gpu.alloc::<f32>(total_gdn_state)?) } else { None },
                if total_gdn_conv > 0 { Some(gpu.alloc::<f32>(total_gdn_conv)?) } else { None },
                if kv_is_bf16 && total_gdn_state > 0 { Some(gpu.alloc::<u16>(total_gdn_state)?) } else { None },
                if kv_is_bf16 && total_gdn_conv > 0 { Some(gpu.alloc::<u16>(total_gdn_conv)?) } else { None },
            ),
        };
        let mut gdn_state_off = 0usize;
        let mut gdn_conv_off = 0usize;

        scm("arenas");
        // Cold session (pos 0, zero host state): zero the arenas on the device instead of ~63 MB of pageable
        // H2D uploads + per-layer bf16 converts (~26 ms per cold prefill). LAIATH_GDN_ZERO_INIT=0 restores uploads.
        let mut init_plan = init_plan;
        if init_plan.upload_state && session.pos == 0
            && std::env::var("LAIATH_GDN_ZERO_INIT").map_or(true, |v| v != "0")
            && total_gdn_state % 2 == 0 && total_gdn_conv % 2 == 0
            && weights.layer_types.iter().enumerate().filter(|(_, lt)| matches!(lt, LayerType::Gdn)).all(|(il, _)| {
                let st = session.gdn_state(il); let cv = session.gdn_conv_state(il);
                if q4m_pf_small_enabled() {
                    f32_all_zero(&st[..st.len().min(4096)]) && f32_all_zero(&st[st.len().saturating_sub(4096)..])
                        && f32_all_zero(cv)
                } else {
                    st.iter().take(4096).all(|&x| x == 0.0) && st.iter().rev().take(4096).all(|&x| x == 0.0)
                        && cv.iter().all(|&x| x == 0.0)
                }
            })
        {
            unsafe {
                if let Some(a) = gdn_state_arena.as_ref() { laiath_kernels::elementwise::laiath_zero(a.as_ptr() as *mut f32, total_gdn_state as i32); }
                if let Some(a) = gdn_conv_arena.as_ref() { laiath_kernels::elementwise::laiath_zero(a.as_ptr() as *mut f32, total_gdn_conv as i32); }
                if let Some(a) = gdn_state_bf16_arena.as_ref() { laiath_kernels::elementwise::laiath_zero(a.as_ptr() as *mut f32, (total_gdn_state / 2) as i32); }
                if let Some(a) = gdn_conv_bf16_arena.as_ref() { laiath_kernels::elementwise::laiath_zero(a.as_ptr() as *mut f32, (total_gdn_conv / 2) as i32); }
            }
            init_plan.upload_state = false;
            init_plan.upload_conv = false;
            init_plan.convert_bf16 = false;
        }

        scm("zero_init");
        for (il, lt) in weights.layer_types.iter().enumerate() {
            match lt {
                LayerType::Gdn => {
                    let gdn_idx = gdn_states.len();
                    let n_state = session.gdn_state(il).len();
                    let n_conv = session.gdn_conv_state(il).len();
                    // Upload GDN recurrent state (H1 fix: alias into the shared
                    // arena instead of a fresh per-layer USM allocation).
                    let state_buf = DeviceBuffer::<f32>::borrow_bytes(
                        gdn_state_arena.as_ref().unwrap(),
                        gdn_state_off * std::mem::size_of::<f32>(), n_state);
                    if init_plan.upload_state { state_buf.copy_from_host(session.gdn_state(il))?; }
                    gdn_states.push(state_buf);
                    // Upload conv1d state
                    let conv_buf = DeviceBuffer::<f32>::borrow_bytes(
                        gdn_conv_arena.as_ref().unwrap(),
                        gdn_conv_off * std::mem::size_of::<f32>(), n_conv);
                    if init_plan.upload_conv { conv_buf.copy_from_host(session.gdn_conv_state(il))?; }
                    gdn_conv_states.push(conv_buf);
                    // bf16 shadows for GDN state (aliased into the bf16 arenas
                    // at the SAME element offsets as the f32 buffers above).
                    if kv_is_bf16 {
                        let state_bf16 = DeviceBuffer::<u16>::borrow_bytes(
                            gdn_state_bf16_arena.as_ref().unwrap(),
                            gdn_state_off * std::mem::size_of::<u16>(), n_state);
                        let conv_bf16 = DeviceBuffer::<u16>::borrow_bytes(
                            gdn_conv_bf16_arena.as_ref().unwrap(),
                            gdn_conv_off * std::mem::size_of::<u16>(), n_conv);
                        // Convert f32 state → bf16
                        if init_plan.convert_bf16 { unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gdn_states.last().unwrap().as_ptr(), state_bf16.as_mut_ptr(), n_state as i32);
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gdn_conv_states.last().unwrap().as_ptr(), conv_bf16.as_mut_ptr(), n_conv as i32);
                        } }
                        gdn_states_bf16.push(state_bf16);
                        gdn_conv_states_bf16.push(conv_bf16);
                    }
                    gdn_state_off += n_state;
                    gdn_conv_off += n_conv;
                    layer_map.push((*lt, gdn_idx));
                }
                LayerType::FullAttention | LayerType::SlidingWindow => {
                    // For Gemma 4 (hybrid SWA+FA), every attention layer
                    // — FA OR SWA — gets its own paged-KV slot, so the
                    // rank counts BOTH types. For Qwen3.6 (pure FA only),
                    // SWA layers don't exist; behavior unchanged.
                    let is_gemma4 = weights.config.is_gemma4();
                    let fa_idx = if skip_flat_fa {
                        if is_gemma4 {
                            layer_map.iter().filter(|(t, _)|
                                *t == LayerType::FullAttention
                                || *t == LayerType::SlidingWindow).count()
                        } else {
                            layer_map.iter().filter(|(t, _)| *t == LayerType::FullAttention).count()
                        }
                    } else if kv_is_bf16 { fa_kv_k_bf16.len() } else { fa_kv_k.len() };
                    if !skip_flat_fa {
                        if kv_is_bf16 {
                            let k_buf = gpu.alloc::<u16>(session.max_context * kv_stride)?;
                            let v_buf = gpu.alloc::<u16>(session.max_context * kv_stride)?;
                            if session.pos > 0 {
                                let n = session.pos * kv_stride;
                                let k_stage = gpu.alloc::<f32>(n)?;
                                let v_stage = gpu.alloc::<f32>(n)?;
                                k_stage.copy_from_host(&session.fa_k_slice(il, session.pos)[..n])?;
                                v_stage.copy_from_host(&session.fa_v_slice(il, session.pos)[..n])?;
                                let rc = unsafe {
                                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                        k_stage.as_ptr(), k_buf.as_mut_ptr(), n as i32)
                                };
                                if rc != 0 { return Err(anyhow::anyhow!("f32_to_bf16_copy K failed")); }
                                let rc = unsafe {
                                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                        v_stage.as_ptr(), v_buf.as_mut_ptr(), n as i32)
                                };
                                if rc != 0 { return Err(anyhow::anyhow!("f32_to_bf16_copy V failed")); }
                            }
                            fa_kv_k_bf16.push(k_buf);
                            fa_kv_v_bf16.push(v_buf);
                        } else {
                            let k_buf = gpu.alloc::<f32>(session.max_context * kv_stride)?;
                            let v_buf = gpu.alloc::<f32>(session.max_context * kv_stride)?;
                            if session.pos > 0 {
                                let k_slice = session.fa_k_slice(il, session.pos);
                                let v_slice = session.fa_v_slice(il, session.pos);
                                let k_host = &k_slice[..session.pos * kv_stride];
                                let v_host = &v_slice[..session.pos * kv_stride];
                                unsafe {
                                    let bytes = (session.pos * kv_stride * 4) as i64;
                                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(
                                        k_buf.as_mut_ptr() as *mut u8,
                                        k_host.as_ptr() as *const u8,
                                        bytes,
                                    );
                                    laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(
                                        v_buf.as_mut_ptr() as *mut u8,
                                        v_host.as_ptr() as *const u8,
                                        bytes,
                                    );
                                }
                            }
                            fa_kv_k.push(k_buf);
                            fa_kv_v.push(v_buf);
                        }
                    }
                    layer_map.push((*lt, fa_idx));
                }
            }
        }

        // memtrace: split FA-side and GDN-side bytes so per-tag
        // gauges (Kv / Gdn) survive into the symmetric drop. See
        // `memtrace_bytes_{fa,gdn,mtp}` doc on the struct fields.
        scm("layers");
        let _mt_fa: usize = {
            let fa_f32: usize = fa_kv_k.iter().map(|b| b.len() * 4).sum::<usize>()
                + fa_kv_v.iter().map(|b| b.len() * 4).sum::<usize>();
            let fa_bf16: usize = fa_kv_k_bf16.iter().map(|b| b.len() * 2).sum::<usize>()
                + fa_kv_v_bf16.iter().map(|b| b.len() * 2).sum::<usize>();
            fa_f32 + fa_bf16
        };
        let _mt_gdn: usize = {
            let gdn_f32: usize = gdn_states.iter().map(|b| b.len() * 4).sum::<usize>()
                + gdn_conv_states.iter().map(|b| b.len() * 4).sum::<usize>();
            let gdn_bf16: usize = gdn_states_bf16.iter().map(|b| b.len() * 2).sum::<usize>()
                + gdn_conv_states_bf16.iter().map(|b| b.len() * 2).sum::<usize>();
            gdn_f32 + gdn_bf16
        };
        memtrace_alloc!(scope = "session_cache.fa_kv_init", bytes = _mt_fa, device = "gpu");
        memtrace_alloc!(scope = "session_cache.gdn_init", bytes = _mt_gdn, device = "gpu");

        // qwen4exp: live PLE conv state beside the GDN conv state, seeded from the host twin.
        // qwen4moe: same slab, sized from its own PleParams (`ple_state_elems`).
        let q4moe_ple_elems = if matches!(
            weights.config.arch_tag(),
            crate::model::config::ModelArch::Qwen4Moe
        ) {
            weights.qwen4moe.as_ref().map(|g| {
                crate::model::arch::qwen4moe_ple::ple_state_elems(&g.ple_params)
            })
        } else {
            None
        };
        let ple_conv_state = if matches!(
            weights.config.arch_tag(),
            crate::model::config::ModelArch::Qwen4Exp
        ) || q4moe_ple_elems.is_some()
        {
            let n = q4moe_ple_elems
                .unwrap_or(crate::model::gdn_state_pool::QWEN4EXP_PLE_STATE_ELEMS);
            let buf = gpu.alloc::<f32>(n)?;
            // LAIATH_Q4M_PF_SMALL: an all-zero-bits host twin (or none) -> device memset, same bytes, no blocking
            // upload of a zero vector.
            let memset = q4m_pf_small_enabled() && n <= i32::MAX as usize && match session.ple_conv_state() {
                Some(h) if h.len() == n => h.chunks(64).all(|c| c.iter().fold(0u32, |a, &v| a | v.to_bits()) == 0),
                _ => true,
            };
            if memset {
                let rc = unsafe { laiath_kernels::elementwise::laiath_zero(buf.as_ptr() as *mut f32, n as i32) };
                if rc != 0 { anyhow::bail!("ple conv state zero rc={rc}"); }
            } else {
                match session.ple_conv_state() {
                    Some(h) if h.len() == n => buf.copy_from_host(h)?,
                    _ => buf.copy_from_host(&vec![0.0f32; n])?,
                }
            }
            Some(buf)
        } else {
            None
        };

        scm("ple");
        Ok(Self {
            gdn_states,
            gdn_conv_states,
            ple_conv_state,
            ple_history: Vec::new(),
            inkling2: None,
            gdn_states_bf16,
            gdn_conv_states_bf16,
            _gdn_state_arena: gdn_state_arena,
            _gdn_conv_arena: gdn_conv_arena,
            _gdn_state_bf16_arena: gdn_state_bf16_arena,
            _gdn_conv_bf16_arena: gdn_conv_bf16_arena,
            fa_kv_k,
            fa_kv_v,
            fa_kv_k_bf16,
            fa_kv_v_bf16,
            kv_is_bf16,
            gdn_f32_shadow_dirty: false,
            skip_next_verify_bf16_state_resync: false,
            skip_next_rollback_bf16_state_resync: false,
            gdn_bf16_state_stale: false,
            gdn_conv_f32_lags: false,
            gdn_live_row: None,
            gdn_live_row_armed: false,
            gdn_pending: None,
            gdn_replay_rows: None,
            gdn_replay_next_verify: false,
            gdn_replay_armed: false,
            seq_verify_executed: None,
            gdn_states_next: Vec::new(),
            gdn_replay_buf: None,
            scratch: None,
            scratch_batched: None,
            batched_seq_len: 0,
            verify_hidden_batch: None,
            verify_logits_batch: None,
            verify_rows_m: None,
            verify_batch_cap: 0,
            multi_scratch: None,
            multi_seq_len: 0,
            chunked_scratch: None,
            chunked_scratch_seq_len: 0,
            // Base value for every constructor path (`from_session`,
            // `from_session_standalone`, ...). `from_session_with_paged`
            // (the only path that actually attaches a live MTP backing)
            // overrides this AFTER calling `from_session_inner`, based on
            // `mtp_backing.is_some()` — see its own comment.
            mtp_bp_reserve_cap: 0,
            gdn_ptr_arr_state: None,
            gdn_ptr_arr_conv: None,
            gdn_ptr_arr_conv_new: None,
            gdn_ptr_arr_cap: 0,
            multi_argmax_dev: None,
            multi_argmax_cap: 0,
            verify_seq_q_dev: None,
            ar_seq_cumsum_dev: None,
            ar_seq_cumsum_n: 0,
            verify_cumsum_dev: None,
            verify_seq_cumsum_nm: None,
            layer_map,
            // TurboQuant: default to Bf16 (existing behavior). Enabled
            // via LAIATH_KV_FORMAT=turboquant_k3v4 env var.
            kv_format: laiath_cache::KvFormat::Bf16,
            fa_kv_k_tq: Vec::new(),
            fa_kv_v_tq: Vec::new(),
            fa_kv_k_tq_scale: Vec::new(),
            fa_kv_v_tq_scale: Vec::new(),
            tq_scratch_bf16: None,
            tq_key_centroids: None,
            tq_skip_layers: Vec::new(),
            tq_sdp_block_table: None,
            // `from_session` yields a non-paged cache (bench/test use).
            // Production path uses `from_session_with_paged`.
            // OSCAR INT2 (#528): default-empty; populated only by enable_oscar.
            fa_kv_k_oscar: Vec::new(),
            fa_kv_v_oscar: Vec::new(),
            fa_kv_k_oscar_scale: Vec::new(),
            fa_kv_v_oscar_scale: Vec::new(),
            fa_oscar_rot_k: Vec::new(),
            fa_oscar_rot_v: Vec::new(),
            oscar_scratch_bf16: None,
            oscar_sdp_block_table: None,
            fa_block_tables: None,
            fa_block_tables_dev: None,
            fa_block_tables_arena: None,
            mtp_block_table: None,
            mtp_block_table_dev: None,
            shared_fa_pool_handle: None,
            shared_mtp_pool_handle: None,
            page_size: 0,
            // P4: default to slot 0 (single-session / no SWA). The paged
            // constructors overlay the claimed slot from `fa_backing` below.
            swa_ring_slot: 0,
            // Phase 2.6-f snapshot + GDN-pool fields: default-empty.
            gdn_state_pool: None,
            live_gdn_slot: None,
            pending_snapshots: Vec::new(),
            protect_snap_pos: None,
            pin_snap_pos: None,
            extra_snap_pos: Vec::new(),
            pending_disk_snaps: Vec::new(),
            // No shared pool backing in non-paged mode.
            fa_backing: None,
            fa_backing_tq: None,
            fa_backing_oscar: None,
            mtp_backing: None,
            // No BlockPool involvement in non-paged mode.
            coord: None,
            memtrace_bytes_fa: _mt_fa,
            memtrace_bytes_gdn: _mt_gdn,
            memtrace_bytes_mtp: 0,
            memtrace_bytes_fa_block_tables: 0,
            dropkv_ring: None,
            #[cfg(feature = "sycl")]
            dropkv_bufs: None,
        })
    }

    /// ADR-13 — Paged constructor with shared pool backing.
    ///
    /// Mirrors `from_session` for the GDN / FA / bf16 / scratch fields
    /// (same upload, same `kv_is_bf16` pinning, same `layer_map`), then
    /// overlays paged fields from the supplied `KvCacheBackend`.
    ///
    /// Invariants asserted:
    /// - `page_size * total_blocks_per_layer >= session.max_context`
    ///   on the FA pool — otherwise the block_table can't cover the
    ///   full context the session was configured for.
    /// - If the pool has an MTP sub-pool (`shared_mtp_pool.is_some()`),
    ///   its `total_blocks_per_layer` MUST equal the FA pool's
    ///   (ADR-12 Q4 strict parity).
    ///
    /// The actual `BlockId` allocation + `block_table` population is
    /// NOT done here — that happens on first prefill or on radix hit
    /// (Phase 2.6 driver). This constructor leaves
    /// `fa_block_tables` / `mtp_block_table` as empty `Vec`s of the
    /// right outer length so subsequent population finds the slots
    /// ready to index.
    pub fn from_session_with_paged(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        backend: &laiath_cache::KvCacheBackend,
        gdn_pool: Option<std::sync::Arc<crate::model::gdn_state_pool::GdnStatePool>>,
        fa_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        fa_backing_tq: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingTq>>,
        fa_backing_oscar: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingOscar>>,
        mtp_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        coord: std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
    ) -> Result<Self, anyhow::Error> {
        Self::from_session_with_paged_impl(
            session, weights, gpu, backend, gdn_pool, fa_backing, fa_backing_tq,
            fa_backing_oscar, mtp_backing, coord, GdnInit::Upload)
    }

    /// Same as [`Self::from_session_with_paged`], but the GDN recurrent
    /// state, conv state and their bf16 shadows are left UNINITIALISED on the
    /// device (no host upload, no shadow convert).
    ///
    /// Caller contract: a cold (start_pos 0), non-causal `prefill_multi_qwen`
    /// must run on this cache before ANY read of its GDN state / conv state /
    /// bf16 shadows; that forward overwrites all of them.
    pub fn from_session_with_paged_gdn_overwritten(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        backend: &laiath_cache::KvCacheBackend,
        gdn_pool: Option<std::sync::Arc<crate::model::gdn_state_pool::GdnStatePool>>,
        fa_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        fa_backing_tq: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingTq>>,
        fa_backing_oscar: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingOscar>>,
        mtp_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        coord: std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
    ) -> Result<Self, anyhow::Error> {
        Self::from_session_with_paged_impl(
            session, weights, gpu, backend, gdn_pool, fa_backing, fa_backing_tq,
            fa_backing_oscar, mtp_backing, coord, GdnInit::DeviceOverwritten)
    }

    fn from_session_with_paged_impl(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        backend: &laiath_cache::KvCacheBackend,
        gdn_pool: Option<std::sync::Arc<crate::model::gdn_state_pool::GdnStatePool>>,
        fa_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        fa_backing_tq: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingTq>>,
        fa_backing_oscar: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingOscar>>,
        mtp_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        coord: std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
        gdn_init: GdnInit,
    ) -> Result<Self, anyhow::Error> {
        let page_size = backend.shared_fa_pool.page_size();
        let total_blocks = backend.shared_fa_pool.total_blocks_per_layer();
        if page_size == 0 {
            anyhow::bail!("SharedBlockPool.page_size() must be > 0");
        }
        // FA ranks need full max_context coverage (no window), so the pool must
        // hold at least `ceil(max_context / page_size)` blocks. This is the
        // single (1x) FA-full requirement — there is intentionally NO 2x check.
        //
        // P2 (Gemma4 SWA modulo-ring small slab, §5.6): the SWA class no longer
        // draws from the shared pool — its physical slab is a SMALL ring of `S`
        // slots addressed directly by `P % S`, sized by `lib.rs` independent of
        // max_ctx. So the pool + this guard are about the FA class ONLY: the
        // descriptor's `total_blocks` (= `total_blocks_per_layer()`) is
        // `fa_blocks = ctx_blocks` (lib.rs sizes BlockPool / SharedBlockPool to
        // FA), and `backing.total_blocks` = `max(per_layer_blocks)` = fa_blocks.
        // The guard therefore correctly requires only `page_size * fa_blocks >=
        // max_context` — SWA intentionally has FEWER physical blocks, which is
        // fine because the ring keeps the live window mapped.
        if page_size * total_blocks < session.max_context {
            anyhow::bail!(
                "FA pool capacity {}*{}={} < max_context {}",
                page_size, total_blocks, page_size * total_blocks, session.max_context,
            );
        }
        if let Some(mtp_pool) = backend.shared_mtp_pool.as_ref() {
            if mtp_pool.total_blocks_per_layer() != total_blocks {
                anyhow::bail!(
                    "MTP pool total_blocks {} != FA pool total_blocks {} (ADR-12 Q4)",
                    mtp_pool.total_blocks_per_layer(), total_blocks,
                );
            }
            if mtp_backing.is_none() {
                anyhow::bail!(
                    "backend has shared_mtp_pool but no mtp_backing supplied"
                );
            }
        }

        // Invariant: the caller's backing must match the pool descriptor.
        if let Some(ref backing) = fa_backing {
            if backing.total_blocks != total_blocks
                || backing.page_size != page_size
            {
                anyhow::bail!(
                    "fa_backing shape mismatch: backing {}*{} vs descriptor {}*{}",
                    backing.total_blocks, backing.page_size,
                    total_blocks, page_size,
                );
            }
        }

        // Build cache with GDN state only — skip flat FA-KV alloc (paged
        // mode uses SharedKvBacking / SharedKvBackingTq exclusively).
        // Passing skip_flat_fa=true avoids a 640 MB transient peak that
        // caused OOM on B390 with TQ bf16-skip.
        let mut cache = Self::from_session_inner(session, weights, gpu, true, gdn_init)?;

        // P3 (MTP-scratch unified arena): reserve MTP's own chunk-cap
        // (positions) on this session's `chunked_scratch` ONLY when a live
        // MTP backing is actually attached to THIS session — gated on
        // `mtp_backing.is_some()` (RUNTIME MTP presence, set once at engine
        // init from `state.mtp_weights.is_some()` / `--no-mtp`), NOT
        // architecture capability. Using the arch's GDN-hybrid-ness instead
        // would inflate every AR-only (`--no-mtp`) session's arena for no
        // reason. Value mirrors the SAME chunk-size resolution
        // `mtp_prefill_soa_batched` uses for its own `alloc_cap`
        // (`LAIATH_PREFILL_CHUNK_SIZE` env, else the arch default) — an
        // upper bound on what that call will ever request, since it further
        // `.min(m)`s against the actual per-request suffix length.
        cache.mtp_bp_reserve_cap =
            resolve_mtp_bp_reserve_cap(mtp_backing.is_some(), &weights.config.arch);

        // Now overlay the paged fields.
        let blocks_per_session = session.max_context.div_ceil(page_size);
        // Count attention layers that need their own paged-KV slot.
        // For Qwen3.5/3.6 only FullAttention layers do (the rest are
        // GDN with their own state). For Gemma 4 BOTH FullAttention
        // (5 layers) AND SlidingWindow (25 layers) hit the paged pool —
        // each layer keeps its own K/V cache for the duration of the
        // session, since SWA's lower-bound mask is applied at SDP time
        // rather than by evicting the cache. Without this guard, the
        // SWA layers all end up sharing rank-0's slot and the decode
        // attention reads garbage from non-existent K/V positions.
        let is_gemma4 = weights.config.is_gemma4();
        let n_fa_layers = if weights.config.is_inkling2_loop() {
            // One table per application rank (24 physical layers x loop passes = 48); the
            // 24 physical `layer_types` do not count the loop re-applications.
            crate::model::arch::inkling2_loop::kv::N_SLOTS
        } else if is_gemma4 {
            weights.layer_types.iter()
                .filter(|lt| matches!(lt,
                    laiath_cache::LayerType::FullAttention
                    | laiath_cache::LayerType::SlidingWindow))
                .count()
        } else {
            weights.layer_types.iter()
                .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
                .count()
        };

        // FA tables carry one headroom page (C-PADW); the MTP table below does not.
        let fa_table_blocks = paged_table_blocks(session.max_context, page_size);
        cache.fa_block_tables = Some(vec![Vec::with_capacity(fa_table_blocks); n_fa_layers]);
        // Device-side mirror: allocate once at max size. BlockId=-1 (sentinel)
        // until the table is populated on first prefill or radix hit.
        let mut fa_tables_dev = Vec::with_capacity(n_fa_layers);
        if q4m_pf_small_enabled() && n_fa_layers > 0 && fa_table_blocks > 0 {
            // Rank stride rounded up to 64 B: kernels require 16 B-aligned tables (idx_attn_decode rc -4 otherwise).
            let stride = fa_table_blocks.next_multiple_of(16);
            let arena = gpu.alloc::<i32>(n_fa_layers * stride)?;
            for r in 0..n_fa_layers {
                fa_tables_dev.push(laiath_kernels::gpu::DeviceBuffer::<i32>::borrow_bytes(
                    &arena, r * stride * std::mem::size_of::<i32>(), fa_table_blocks));
            }
            cache.fa_block_tables_arena = Some(arena);
        } else {
            for _ in 0..n_fa_layers {
                let buf = gpu.alloc::<i32>(fa_table_blocks)?;
                fa_tables_dev.push(buf);
            }
        }
        cache.fa_block_tables_dev = Some(fa_tables_dev);
        memtrace_alloc!(scope = "session_cache.fa_block_tables_dev", bytes = n_fa_layers * fa_table_blocks * 4, device = "gpu");
        // Tracked in its OWN field (not accumulated into `memtrace_bytes_fa`)
        // so `Drop` can emit a symmetric second free for this second Kv-tagged
        // alloc — see field doc on `memtrace_bytes_fa_block_tables`.
        // `from_session_with_paged` runs exactly once per `cache` (called
        // once by each of its two callers, always on a freshly-constructed
        // `cache` from `from_session_inner` above), so plain `=` is correct.
        cache.memtrace_bytes_fa_block_tables = n_fa_layers * fa_table_blocks * 4;

        if backend.shared_mtp_pool.is_some() {
            cache.mtp_block_table = Some(Vec::with_capacity(blocks_per_session));
            cache.mtp_block_table_dev = Some(gpu.alloc::<i32>(blocks_per_session)?);
            memtrace_alloc!(scope = "session_cache.mtp_block_table_dev", bytes = blocks_per_session * 4, device = "gpu");
            cache.memtrace_bytes_mtp += blocks_per_session * 4;
            cache.shared_mtp_pool_handle =
                backend.shared_mtp_pool.as_ref().map(|p| p.handle_id());
        }
        cache.shared_fa_pool_handle = Some(backend.shared_fa_pool.handle_id());
        cache.page_size = page_size;
        // P2.6-f: inherit GDN snapshot pool handle. `live_gdn_slot` stays
        // None — it's allocated by the first GDN layer call OR forked in
        // `from_radix_hit` when coming from a radix entry.
        cache.gdn_state_pool = gdn_pool;
        // P2.3-d: engine-side Arc to the actual K+V DeviceBuffers.
        // P4 (per-session SWA ring): claim this session's ring slot from the
        // backing's per-engine free-list BEFORE moving the Arc into the cache.
        // Returns 0 when there is no SWA class / swa_max_concurrent <= 1, so the
        // ring-fill offset (`slot*S`) is a no-op for Qwen / single-session →
        // byte-identical to P3. Released on Drop.
        cache.swa_ring_slot = fa_backing.as_ref().map(|b| b.claim_swa_slot()).unwrap_or(0);
        cache.fa_backing = fa_backing;
        cache.fa_backing_tq = fa_backing_tq;
        cache.fa_backing_oscar = fa_backing_oscar;
        cache.mtp_backing = mtp_backing;
        // P2 (§5.6a modulo ring): no pad block / no eviction state to seed —
        // the SWA small slab + `P % S` block-table is established directly in
        // `allocate_paged_blocks` / `ensure_paged_block_capacity`.
        // 2026-05-14 — coord handle retained so Drop can release
        // `fa_block_tables` BlockIds on session teardown.
        cache.coord = Some(coord);

        Ok(cache)
    }

    /// Enable TurboQuant KV cache compression on this session.
    /// Allocates packed storage and (for k3v4) uploads key centroids to device.
    /// Called once after construction if `LAIATH_KV_FORMAT` names a TurboQuant
    /// preset; `key_mode` is the resolved `KvFormat` (k3v4 or k8v4) and selects
    /// the key encoding:
    ///   - k3v4: 3-bit MSE Lloyd-Max keys (96 B/head) + 8-entry centroid table.
    ///   - k8v4: FP8 E4M3 keys (256 B/head), NO centroid table; the decode read
    ///     uses decompress→bf16-SDP via `tq_sdp_block_table` (no fused kernel).
    /// The VALUE path (4-bit uniform, 128 B/head) and both scale buffers are
    /// identical across presets.
    pub fn enable_turboquant(
        &mut self,
        gpu: &GpuDevice,
        max_context: usize,
        n_kv_heads: usize,
        head_dim: usize,
        skip_layers: &[usize],
        key_mode: laiath_cache::KvFormat,
    ) -> Result<(), anyhow::Error> {
        if head_dim != 256 {
            anyhow::bail!("TurboQuant requires head_dim=256, got {head_dim}");
        }
        if !key_mode.is_turboquant() {
            anyhow::bail!("enable_turboquant called with non-TQ key_mode {key_mode:?}");
        }
        let key_fp8 = key_mode.tq_key_is_fp8();

        let n_fa_layers = self.fa_kv_k_bf16.len().max(self.fa_kv_k.len());
        // Packed layout (must match SharedKvBackingTq sizing in
        // shared_kv_backing.rs and the SYCL kernel `*_PACKED_BYTES`
        // constants in turboquant_paged.cpp / turboquant_fp8.cpp):
        //   K (k3v4): 96 bytes/(token, head) — 3-bit MSE, packed.
        //   K (k8v4): 256 bytes/(token, head) — FP8 E4M3, 1 byte/elem.
        //   V: 128 bytes/(token, head) — 4-bit uniform, 2 idx/byte (both presets).
        // Per-vector scales (both presets):
        //   K scale: 1 fp16 per (token, head) — RMS (k3v4) / maxabs (k8v4).
        //   V scale: 2 fp16 per (token, head) — (vscale, vzero) pair
        //            for uniform-affine dequant `idx * vscale + vzero`.
        let key_packed_bytes_per_pos = n_kv_heads * if key_fp8 { 256 } else { 96 };
        let val_packed_bytes_per_pos = n_kv_heads * 128;
        let kv_stride = n_kv_heads * head_dim;

        // Allocate packed KV buffers (one per FA layer, skipped layers get 1-byte placeholder).
        // Under paged mode with fa_backing_tq, the shared pool owns the storage —
        // allocate only 1-byte placeholders to satisfy Vec indexing.
        let paged_tq = self.fa_backing_tq.is_some();
        let mut fa_kv_k_tq = Vec::with_capacity(n_fa_layers);
        let mut fa_kv_v_tq = Vec::with_capacity(n_fa_layers);
        let mut fa_kv_k_tq_scale = Vec::with_capacity(n_fa_layers);
        let mut fa_kv_v_tq_scale = Vec::with_capacity(n_fa_layers);
        for i in 0..n_fa_layers {
            if paged_tq || skip_layers.contains(&i) {
                fa_kv_k_tq.push(gpu.alloc::<u8>(1)?);
                fa_kv_v_tq.push(gpu.alloc::<u8>(1)?);
                fa_kv_k_tq_scale.push(gpu.alloc::<u16>(1)?);
                fa_kv_v_tq_scale.push(gpu.alloc::<u16>(1)?);
            } else {
                fa_kv_k_tq.push(gpu.alloc::<u8>(max_context * key_packed_bytes_per_pos)?);
                fa_kv_v_tq.push(gpu.alloc::<u8>(max_context * val_packed_bytes_per_pos)?);
                fa_kv_k_tq_scale.push(gpu.alloc::<u16>(max_context * n_kv_heads)?);
                // V scale is 2 fp16 per (token, head): (vscale, vzero) pair.
                fa_kv_v_tq_scale.push(gpu.alloc::<u16>(max_context * n_kv_heads * 2)?);
            }
        }

        // Scratch for decompression: K + V for one layer, max_context positions
        let scratch_size = 2 * max_context * kv_stride;
        let scratch = gpu.alloc::<u16>(scratch_size)?;

        // Key centroids: only k3v4 uses an 8-entry Lloyd-Max table (V is uniform
        // 4-bit affine, no centroid table — see laiath-model::reference::turboquant
        // for K-only centroid math). k8v4 keys are FP8 E4M3 (no centroids).
        let kc_dev = if key_fp8 {
            None
        } else {
            let key_centroids: [f32; 8] = [
                -1.34396847e-01, -8.39487508e-02, -4.72278442e-02, -1.53114747e-02,
                 1.53114747e-02,  4.72278442e-02,  8.39487508e-02,  1.34396847e-01,
            ];
            let kc = gpu.alloc::<f32>(8)?;
            kc.copy_from_host(&key_centroids)?;
            Some(kc)
        };

        // k8v4 decode read uses decompress→bf16-scratch→paged-bf16-SDP (the
        // fused LGRF kernel is 3-bit-key-only). Build the synthetic single-block
        // table `[0]` that feeds the contiguous scratch through the paged SDP
        // kernel (page_size = seq_k at call time). k3v4 always fuses, so it
        // never needs this.
        let tq_sdp_bt = if key_fp8 {
            let bt = gpu.alloc::<i32>(1)?;
            bt.copy_from_host(&[0i32])?;
            Some(bt)
        } else {
            None
        };

        self.kv_format = key_mode;
        self.fa_kv_k_tq = fa_kv_k_tq;
        self.fa_kv_v_tq = fa_kv_v_tq;
        self.fa_kv_k_tq_scale = fa_kv_k_tq_scale;
        self.fa_kv_v_tq_scale = fa_kv_v_tq_scale;
        self.tq_scratch_bf16 = Some(scratch);
        self.tq_key_centroids = kc_dev;
        self.tq_skip_layers = skip_layers.to_vec();
        self.tq_sdp_block_table = tq_sdp_bt;
        Ok(())
    }

    /// Enable OSCAR INT2 KV cache compression on this session (#528).
    /// Mirror of `enable_turboquant` with two deltas: (1) per-FA-layer
    /// rotation matrices are loaded from `rot_k_path` / `rot_v_path`
    /// (`.oscar_rot` files) and uploaded to device; (2) packed layout is
    /// INT2 (64 bytes/(token,head)) + (scale,zero) fp16 pair for BOTH K
    /// and V. Called once after construction iff
    /// `LAIATH_KV_FORMAT=oscar_int2`.
    ///
    /// The rotation files must carry one orthogonal `head_dim x head_dim`
    /// matrix per FA layer index (validated on load). A missing layer or a
    /// non-orthogonal matrix fails loudly here rather than silently
    /// producing garbage KV.
    #[cfg(feature = "sycl")]
    pub fn enable_oscar(
        &mut self,
        gpu: &GpuDevice,
        max_context: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rot_k_path: &std::path::Path,
        rot_v_path: &std::path::Path,
    ) -> Result<(), anyhow::Error> {
        use laiath_cache::KvFormat;
        use laiath_model::reference::oscar_rotation_io::OscarRotations;
        if head_dim != 256 {
            anyhow::bail!("OSCAR requires head_dim=256, got {head_dim}");
        }

        // FA-layer count. In flat mode this equals the per-layer KV Vec
        // lengths; in PAGED mode those Vecs are empty (KV lives in the
        // shared pool), so fall back to counting FA layers in layer_map.
        // Getting this wrong in paged mode left fa_oscar_rot_k empty and
        // the paged compress indexed an empty Vec — the live-run "!!!!"
        // garbage bug (#528).
        let n_fa_from_kv = self.fa_kv_k_bf16.len().max(self.fa_kv_k.len());
        let n_fa_from_map = self.layer_map.iter()
            .filter(|(t, _)| *t == laiath_cache::LayerType::FullAttention)
            .count();
        let n_fa_layers = n_fa_from_kv.max(n_fa_from_map);
        // INT2 packed layout (must match the SYCL kernel INT2_PACKED_BYTES
        // = 64 in oscar_compress.cpp / oscar_paged.cpp):
        //   K and V: 64 bytes/(token, head) — 2-bit, 4 idx/byte.
        //   scale: 2 fp16 per (token, head) — (scale, zero) pair.
        let packed_bytes_per_pos = n_kv_heads * 64;
        let kv_stride = n_kv_heads * head_dim;

        // Load + validate the offline rotation matrices.
        let rot_k = OscarRotations::load(rot_k_path)
            .map_err(|e| anyhow::anyhow!("OSCAR rot_k load {}: {e}", rot_k_path.display()))?;
        let rot_v = OscarRotations::load(rot_v_path)
            .map_err(|e| anyhow::anyhow!("OSCAR rot_v load {}: {e}", rot_v_path.display()))?;
        rot_k.assert_all_orthogonal(1e-2)
            .map_err(|e| anyhow::anyhow!("OSCAR rot_k not orthogonal: {e}"))?;
        rot_v.assert_all_orthogonal(1e-2)
            .map_err(|e| anyhow::anyhow!("OSCAR rot_v not orthogonal: {e}"))?;
        if rot_k.head_dim != head_dim || rot_v.head_dim != head_dim {
            anyhow::bail!(
                "OSCAR rotation head_dim mismatch: rot_k={} rot_v={} model={}",
                rot_k.head_dim, rot_v.head_dim, head_dim
            );
        }

        let paged = self.fa_backing.is_some();
        let mut fa_kv_k_oscar = Vec::with_capacity(n_fa_layers);
        let mut fa_kv_v_oscar = Vec::with_capacity(n_fa_layers);
        let mut fa_kv_k_oscar_scale = Vec::with_capacity(n_fa_layers);
        let mut fa_kv_v_oscar_scale = Vec::with_capacity(n_fa_layers);
        let mut fa_oscar_rot_k = Vec::with_capacity(n_fa_layers);
        let mut fa_oscar_rot_v = Vec::with_capacity(n_fa_layers);

        for i in 0..n_fa_layers {
            // Packed pools: paged mode lets the shared pool own storage, so
            // allocate 1-byte placeholders to satisfy Vec indexing (mirrors
            // the TQ `paged_tq` branch).
            if paged {
                fa_kv_k_oscar.push(gpu.alloc::<u8>(1)?);
                fa_kv_v_oscar.push(gpu.alloc::<u8>(1)?);
                fa_kv_k_oscar_scale.push(gpu.alloc::<u16>(1)?);
                fa_kv_v_oscar_scale.push(gpu.alloc::<u16>(1)?);
            } else {
                fa_kv_k_oscar.push(gpu.alloc::<u8>(max_context * packed_bytes_per_pos)?);
                fa_kv_v_oscar.push(gpu.alloc::<u8>(max_context * packed_bytes_per_pos)?);
                fa_kv_k_oscar_scale.push(gpu.alloc::<u16>(max_context * n_kv_heads * 2)?);
                fa_kv_v_oscar_scale.push(gpu.alloc::<u16>(max_context * n_kv_heads * 2)?);
            }
            // Rotation matrices: one per FA layer index. The rotation file
            // keys by global layer id; FA layer i maps to the i-th FA layer
            // index in the schedule. The driver passes FA-layer-indexed
            // rotations (the .oscar_rot is built per FA layer), so layer id
            // here is `i`.
            let rk = rot_k.layer(i as u32)
                .map_err(|e| anyhow::anyhow!("OSCAR rot_k layer {i}: {e}"))?;
            let rv = rot_v.layer(i as u32)
                .map_err(|e| anyhow::anyhow!("OSCAR rot_v layer {i}: {e}"))?;
            let dk = gpu.alloc::<f32>(head_dim * head_dim)?;
            dk.copy_from_host(rk)?;
            fa_oscar_rot_k.push(dk);
            let dv = gpu.alloc::<f32>(head_dim * head_dim)?;
            dv.copy_from_host(rv)?;
            fa_oscar_rot_v.push(dv);
        }

        // Decompress scratch: K + V for one layer, max_context positions.
        let scratch = gpu.alloc::<u16>(2 * max_context * kv_stride)?;

        // Single-block `[0]` table for feeding the contiguous decompressed
        // scratch through the paged decode SDP (see field docs).
        let sdp_bt = gpu.alloc::<i32>(1)?;
        sdp_bt.copy_from_host(&[0i32])?;

        self.kv_format = KvFormat::OscarInt2;
        self.fa_kv_k_oscar = fa_kv_k_oscar;
        self.fa_kv_v_oscar = fa_kv_v_oscar;
        self.fa_kv_k_oscar_scale = fa_kv_k_oscar_scale;
        self.fa_kv_v_oscar_scale = fa_kv_v_oscar_scale;
        self.fa_oscar_rot_k = fa_oscar_rot_k;
        self.fa_oscar_rot_v = fa_oscar_rot_v;
        self.oscar_scratch_bf16 = Some(scratch);
        self.oscar_sdp_block_table = Some(sdp_bt);
        Ok(())
    }

    /// Compress already-resident prefilled KV (`fa_kv_k`/`fa_kv_v`, the f32
    /// flat slabs populated by `from_session`) into the OSCAR INT2 store for
    /// positions `[0, n_pos)`. Needed when OSCAR is enabled AFTER a cold
    /// prefill (the cold-prefill flat path writes the f32 slabs, not the
    /// OSCAR store), so decode reads valid INT2 KV for the prompt. No-op
    /// unless `kv_format == OscarInt2`. `n_kv_heads`/`head_dim` are the model
    /// dims; `n_pos` is the prefilled length.
    #[cfg(feature = "sycl")]
    pub fn oscar_ingest_prefill(
        &mut self, gpu: &GpuDevice, n_pos: usize, n_kv_heads: usize, head_dim: usize,
    ) -> Result<(), anyhow::Error> {
        if self.kv_format != laiath_cache::KvFormat::OscarInt2 { return Ok(()); }
        let kv_stride = n_kv_heads * head_dim;
        let n_el = n_pos * kv_stride;
        // OSCAR compress consumes f32. KV in the cache is bf16 (the default
        // `bf16_act`) or f32. For bf16, widen [0..n_pos) to a temp f32 buffer
        // first; for f32, compress the slab directly.
        let bf16 = self.kv_is_bf16;
        let n_fa = if bf16 { self.fa_kv_k_bf16.len() } else { self.fa_kv_k.len() };
        let tmp_k = if bf16 { Some(gpu.alloc::<f32>(n_el)?) } else { None };
        let tmp_v = if bf16 { Some(gpu.alloc::<f32>(n_el)?) } else { None };
        for fa_idx in 0..n_fa {
            let (k_src, v_src): (*const f32, *const f32) = if bf16 {
                let tk = tmp_k.as_ref().unwrap();
                let tv = tmp_v.as_ref().unwrap();
                unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                        self.fa_kv_k_bf16[fa_idx].as_ptr(), tk.as_mut_ptr(), n_el as i32);
                    laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                        self.fa_kv_v_bf16[fa_idx].as_ptr(), tv.as_mut_ptr(), n_el as i32);
                }
                (tk.as_ptr(), tv.as_ptr())
            } else {
                (self.fa_kv_k[fa_idx].as_ptr(), self.fa_kv_v[fa_idx].as_ptr())
            };
            let rc = unsafe {
                laiath_kernels::oscar::laiath_oscar_compress(
                    k_src, self.fa_oscar_rot_k[fa_idx].as_ptr(),
                    self.fa_kv_k_oscar[fa_idx].as_mut_ptr(),
                    self.fa_kv_k_oscar_scale[fa_idx].as_mut_ptr(),
                    0, n_pos as i32, n_kv_heads as i32, head_dim as i32, kv_stride as i32,
                )
            };
            if rc != 0 { anyhow::bail!("oscar_ingest_prefill K compress failed (fa_idx={fa_idx})"); }
            let rc = unsafe {
                laiath_kernels::oscar::laiath_oscar_compress(
                    v_src, self.fa_oscar_rot_v[fa_idx].as_ptr(),
                    self.fa_kv_v_oscar[fa_idx].as_mut_ptr(),
                    self.fa_kv_v_oscar_scale[fa_idx].as_mut_ptr(),
                    0, n_pos as i32, n_kv_heads as i32, head_dim as i32, kv_stride as i32,
                )
            };
            if rc != 0 { anyhow::bail!("oscar_ingest_prefill V compress failed (fa_idx={fa_idx})"); }
        }
        gpu.sync();
        Ok(())
    }

    /// P1 (Gemma4 SWA resident-window evict, §5.1): is layer `rank` an SWA
    /// layer? Consults the FA backing's per-layer SWA flag. Returns `false`
    /// when there is no backing (e.g. Qwen / homogeneous pools) so the
    /// SWA/FA table-split is a strict no-op there (every rank is FA).
    #[inline]
    pub fn is_swa_rank(&self, rank: usize) -> bool {
        self.fa_backing
            .as_ref()
            .map(|b| b.is_swa_layer(rank))
            .unwrap_or(false)
    }

    /// P1 (§5.1): index of the FIRST non-SWA (FA-class) layer rank, or 0 when
    /// none is SWA (Qwen all-FA → rank 0, unchanged) / no backing. Used to
    /// alias the MTP table and the radix block_refs onto the FULL-length FA
    /// sequence rather than the now-distinct (and in P2 shorter) SWA sequence
    /// that lives in `fa_block_tables[0]` for Gemma4 (il=0 is SWA).
    #[inline]
    pub fn first_fa_rank(&self) -> usize {
        let n = self
            .fa_block_tables
            .as_ref()
            .map(|t| t.len())
            .unwrap_or(0);
        (0..n).find(|&r| !self.is_swa_rank(r)).unwrap_or(0)
    }

    /// Real FA-class bytes of one pool block on a heterogeneous (SWA + FA)
    /// pool; `None` without a backing / block tables or when no rank is SWA.
    pub fn fa_class_block_bytes(&self) -> Option<usize> {
        let backing = self.fa_backing.as_ref()?;
        let n = self.fa_block_tables.as_ref()?.len();
        let strides: Vec<usize> = (0..n).map(|r| backing.kv_stride_for(r)).collect();
        let swa: Vec<bool> = (0..n).map(|r| self.is_swa_rank(r)).collect();
        fa_class_charge_bytes(fa_class_block_bytes(&strides, &swa, self.page_size), backing.pool_block_bytes)
    }

    /// Phase 2.6-f — allocate BlockIds from the coordinator's BlockPool
    /// for this session's FA (and optional MTP) block tables, and upload
    /// the tables to their device mirrors.
    ///
    /// Called once by the driver after `from_session_with_paged` when
    /// doing a cold (radix-miss) prefill, BEFORE calling `int4::prefill`.
    /// `num_tokens` = prompt length; rounds up to `ceil(num_tokens /
    /// page_size)` blocks per FA layer.
    ///
    /// Ownership: each allocated BlockId has `refcount=1` from
    /// `BlockPool::alloc_n`. That refcount stays with the session until:
    ///   (a) session drops — `free_paged_blocks` decrements to 0 + frees
    ///   (b) `finalize_into_entry` transfers the refcount to a radix
    ///       `PrefixEntry` by calling `inc_ref` once then dropping the
    ///       session reference (net +1 to +0 transfer).
    ///
    /// Allocate paged blocks for the given number of tokens.
    /// Kept as a method on GpuSessionCache so the hot-path write
    /// kernel finds `fa_block_tables` ready to index.
    pub fn allocate_paged_blocks(
        &mut self,
        coord: &std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
        num_tokens: usize,
    ) -> Result<(), anyhow::Error> {
        let apt = laiath_diag::diag_env!("LAIATH_PF_LAYER_TIMING").is_ok_and(|v| v == "1");
        let apt0 = std::time::Instant::now();
        let apm = |tag: &str| if apt { eprintln!("[pf_pre]   pb.{tag} ms={:.2}", apt0.elapsed().as_secs_f64() * 1e3); };
        let page_size = self.page_size;
        if page_size == 0 {
            anyhow::bail!("allocate_paged_blocks: page_size is 0 — cache is not paged");
        }
        let blocks_needed = num_tokens.div_ceil(page_size);

        // Device-side block-table capacity is fixed at session-cache
        // construction (`from_session_with_paged` / `from_radix_hit`)
        // to `ceil(max_context / page_size)` plus `PAD_HEADROOM_BLOCKS`
        // (the headroom page is not available to prompts). A request whose prompt
        // length exceeds that ceiling cannot be served. Bail before
        // mutating host tables and uploading — without this guard the
        // copy_from_host below would panic with a generic
        // "source data exceeds buffer capacity", killing the driver
        // thread (see PR #436 / WL-04 high-context regression).
        let dev_cap = self.fa_block_tables_dev.as_ref()
            .and_then(|v| v.first())
            .map(|b| b.len())
            .unwrap_or(0);
        if !paged_admit_ok(blocks_needed, dev_cap) {
            let admit_cap = dev_cap.saturating_sub(PAD_HEADROOM_BLOCKS);
            anyhow::bail!(
                "allocate_paged_blocks: prompt needs {blocks_needed} blocks ({} tokens) \
                 but session block-table capacity is {admit_cap} blocks ({} tokens, \
                 i.e. max_context). Raise --max-ctx or shorten the prompt.",
                num_tokens,
                admit_cap * page_size,
            );
        }

        // P1 (§5.1) SWA/FA index-aliased split. Snapshot the per-rank SWA
        // flag BEFORE taking the `&mut fa_block_tables` borrow (is_swa_rank
        // borrows `&self`). Qwen / homogeneous → all-false → single FA class.
        let n_ranks = self.fa_block_tables.as_ref().map(|t| t.len()).unwrap_or(0);
        let swa: Vec<bool> = (0..n_ranks).map(|r| self.is_swa_rank(r)).collect();
        let any_swa = swa.iter().any(|&b| b);

        let fa_tables = self.fa_block_tables.as_mut()
            .ok_or_else(|| anyhow::anyhow!("allocate_paged_blocks: fa_block_tables is None"))?;

        // Index-aliased dual-pool (SGLang DFlash, ADR-12 Q1):
        // all FA layers share ONE BlockId sequence. The paged
        // write kernel locates a layer's slice via pre-offset
        // pointers `k_dst = backing.k_mut_ptr(fa_rank)`, so the
        // same BlockId maps to independent physical storage per
        // layer. Allocating `blocks_needed` once (not
        // `* n_fa_layers`) keeps the BlockPool from being
        // exhausted by a single long prompt across turns —
        // observed 2026-05-09 on WL-02 Turn 5 where per-layer
        // alloc pinned 4× the BlockPool in finalized radix entries.
        //
        // P2 (§5.6a modulo ring): FA-class layers draw REAL BlockIds from the
        // shared pool (`fa_ids`). SWA-class layers (Gemma4) DO NOT draw from
        // the pool at all — their physical slab is a SMALL ring of
        // `S = swa_ring_modulus(swa_rank)` slots per session, and the
        // block-table value for logical page `P` is `slot*S + (P % S)`. Writing
        // page `P` lands on slot `P % S` (within the session's band), which
        // physically held page `P - S` (provably out of window because
        // `S >= Wp + 1 + ceil(C_eff/page)`), so the oldest page is overwritten
        // in place — no free-list, no pad, no watermark scan. These ring values
        // are physical slot indices into the per-layer SWA slab, NOT pool
        // BlockIds (they numerically collide with real FA ids — see Drop, which
        // skips SWA ranks).
        //
        // P4 (per-session ring): `S = swa_ring_modulus(rank)` is the PER-SESSION
        // window ring size (= `blocks_for(rank)` at swa_max_concurrent==1); the
        // physical slab is `swa_max_concurrent * S`, and this session's band is
        // `[swa_ring_slot*S, (swa_ring_slot+1)*S)`. At swa_ring_slot==0 the
        // offset vanishes → byte-identical to P3.
        let swa_s = if any_swa {
            self.fa_backing.as_ref()
                .map(|b| (0..n_ranks).map(|r| b.swa_ring_modulus(r)).collect::<Vec<_>>())
                .unwrap_or_else(|| vec![0usize; n_ranks])
        } else {
            Vec::new()
        };
        let slot = self.swa_ring_slot;
        {
            let mut coord_guard = coord.lock()
                .map_err(|_| anyhow::anyhow!("coord mutex poisoned"))?;
            // FR-4 reactive: under pool pressure, `alloc_n_with_evict`
            // drives `RadixTree::evict_one_lru_inline(FaBlocks)` in
            // an outer loop, freeing BlockIds back into the pool
            // under the guard we already hold (no re-entrant lock).
            // Passes `None` for the tree when no radix tree is attached,
            // which preserves the pre-FR-4 `Err(PoolExhausted)`
            // propagation.
            let tree_opt = coord_guard.radix_tree().cloned();
            // TEMPORARY (issue #1063 round-3 bisection, task-force
            // tf-debug-20260728-164446): eviction-fired detection. The fast
            // path in `alloc_n_with_evict` only reaches the reactive
            // eviction loop when `pool.alloc_n(n)` fails on the FIRST try —
            // i.e. iff `free_count() < blocks_needed` right now. This is a
            // read-only proxy (no re-entrant lock, no behavior change).
            let verbose = laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok();
            let would_evict = verbose && coord_guard.pool().free_count() < blocks_needed;
            let fa_ids = coord_guard
                .alloc_n_with_evict(blocks_needed, tree_opt.as_deref())
                .map_err(|e| anyhow::Error::new(e)
                    .context(format!("BlockPool.alloc_n_with_evict({blocks_needed}) failed")))?;
            let fa_ids_i32: Vec<i32> = fa_ids.into_iter().map(|b| b as i32).collect();
            if verbose {
                let show = fa_ids_i32.len().min(64);
                eprintln!(
                    "[radix/allocate_paged_blocks] COLD blocks_needed={blocks_needed} \
                     would_evict={would_evict} fa_ids[0..{show}]={:?} fa_ids_len={}",
                    &fa_ids_i32[..show], fa_ids_i32.len(),
                );
            }
            *fa_tables = cold_rank_tables(&swa, &swa_s, slot, blocks_needed, &fa_ids_i32);
        }

        // Change 4a (issue #1063 async-capture race): a FRESH session's cold
        // allocation lands on SWA ring slots `[base, base+blocks_needed)`,
        // which — under the resident SwaWindowStager (mc=1 shares band 0 via
        // `claim_swa_slot`, see `shared_kv_backing.rs`) — may still be the
        // target of an in-flight async capture from a PRIOR session's publish
        // (the capture reads live USM off-thread; see
        // `model::swa_snapshot::SwaWindowStager`). Without this gate this
        // cold write can race that read and the async worker would return
        // partially-overwritten bytes. Mirror `ensure_paged_block_capacity`'s
        // notify-gate pre-pass verbatim: wait AFTER the coord lock above is
        // released, BEFORE the device-mirror upload below. No-op on Qwen /
        // homogeneous pools / offload config (`swa_inflight_spill` / the wait
        // hook are absent there → `gate_and_wait` returns immediately).
        if any_swa {
            if let Some(backing) = self.fa_backing.as_ref() {
                let first_swa = swa.iter().position(|&b| b);
                if let Some(fr) = first_swa {
                    let s = swa_s[fr].max(1);
                    let base = slot * s;
                    for p in 0..blocks_needed {
                        let phys = base + (p % s);
                        backing.gate_and_wait(phys, p);
                    }
                }
            }
        }

        // Upload device mirrors. Paged write kernel reads the i32 block
        // table via `block_table: *const i32` (see
        // laiath_kv_write_pos_bf16_paged_m FFI signature).
        if let Some(ref mut fa_dev) = self.fa_block_tables_dev {
            for (rank, host_table) in fa_tables.iter().enumerate() {
                // Table may be shorter than the device buffer allocated in
                // `from_session_with_paged` (which sized for max_context);
                // only the first `blocks_needed` slots are used this round.
                fa_dev[rank].copy_from_host(host_table)?;
                if rank == 0 { apm("dev_table0"); }
            }
        }
        apm("dev_tables");

        // Paired MTP allocation: same BlockId sequence as the FA-CLASS
        // sequence so mtp_block_table is identical across FA layers (ADR-12
        // Q1 index-aliased dual-pool). We reuse the FA-class block_ids rather
        // than calling alloc_n again (which would consume extra pool).
        //
        // P1 (§5.1 Step 4): Gemma4 il=0 is SWA, so `fa_tables.first()` is now
        // the DISTINCT SWA sequence. MTP must alias the FA-class sequence —
        // index `first_fa` (first non-SWA rank; Qwen all-FA → 0 → unchanged).
        let first_fa = swa.iter().position(|&b| !b).unwrap_or(0);
        if let Some(mtp_tbl) = self.mtp_block_table.as_mut() {
            if let Some(fa0) = fa_tables.get(first_fa) {
                *mtp_tbl = fa0.clone();
                if let Some(ref mut mtp_dev) = self.mtp_block_table_dev {
                    mtp_dev.copy_from_host(mtp_tbl)?;
                }
            }
        }

        Ok(())
    }

    /// Phase 2.3-d — ensure the per-FA-layer block-tables cover enough
    /// pages for the given absolute position. Called by the decode hot
    /// path BEFORE the paged KV write when a token crosses a page
    /// boundary (pos % page_size == 0).
    ///
    /// Ensure the per-FA-layer block-tables cover enough
    /// pages for the given absolute position. Called by the decode hot
    /// path BEFORE the paged KV write when a token crosses a page
    /// boundary (pos % page_size == 0).
    ///
    /// Allocation is strictly additive: we call
    /// `BlockPool::alloc_n(extra_needed)` under a short coord-lock
    /// critical section and append the new BlockIds to every FA layer's
    /// table. MTP table follows FA[0] by the index-aliased dual-pool
    /// rule (ADR-12 Q1).
    ///
    /// `abs_pos_after` is the next write's absolute position — after
    /// allocation the table MUST have at least
    /// `ceil((abs_pos_after + 1) / page_size)` entries per FA layer.
    pub fn ensure_paged_block_capacity(
        &mut self,
        coord: &std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
        abs_pos_after: usize,
    ) -> Result<(), anyhow::Error> {
        self.grow_paged_blocks(coord, abs_pos_after, false)
    }

    /// Body of `ensure_paged_block_capacity`. `padded` lets the caller grow
    /// into the `PAD_HEADROOM_BLOCKS` page (C-PADW); every public caller but
    /// `ensure_paged_block_capacity_padded_self` passes `false`.
    fn grow_paged_blocks(
        &mut self,
        coord: &std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
        abs_pos_after: usize,
        padded: bool,
    ) -> Result<(), anyhow::Error> {
        let page_size = self.page_size;
        if page_size == 0 {
            anyhow::bail!("ensure_paged_block_capacity: page_size is 0 — cache is not paged");
        }
        let blocks_needed = paged_blocks_needed(abs_pos_after, page_size);

        // Same capacity check as allocate_paged_blocks: bail with a
        // clear error before the host-side grow + copy_from_host that
        // would otherwise panic with "source data exceeds buffer capacity"
        // and take down the driver thread.
        let dev_cap = self.fa_block_tables_dev.as_ref()
            .and_then(|v| v.first())
            .map(|b| b.len())
            .unwrap_or(0);
        if !paged_grow_ok(blocks_needed, dev_cap, padded) {
            let cap = if padded { dev_cap } else { dev_cap.saturating_sub(PAD_HEADROOM_BLOCKS) };
            anyhow::bail!(
                "ensure_paged_block_capacity: pos {abs_pos_after} needs {blocks_needed} blocks \
                 but session block-table capacity is {cap} blocks ({} tokens, \
                 i.e. max_context). Raise --max-ctx or shorten the prompt.",
                cap * page_size,
            );
        }

        // P1 (§5.1) SWA/FA split — snapshot the per-rank SWA flag BEFORE the
        // `&mut fa_block_tables` borrow (mirror `allocate_paged_blocks`).
        let n_ranks = self.fa_block_tables.as_ref().map(|t| t.len()).unwrap_or(0);
        let swa: Vec<bool> = (0..n_ranks).map(|r| self.is_swa_rank(r)).collect();
        let any_swa = swa.iter().any(|&b| b);

        let fa_tables = self.fa_block_tables.as_mut()
            .ok_or_else(|| anyhow::anyhow!("ensure_paged_block_capacity: fa_block_tables is None"))?;
        let current_len = fa_tables.first().map(|t| t.len()).unwrap_or(0);
        if blocks_needed <= current_len {
            return Ok(());
        }
        let extra = blocks_needed - current_len;

        // Index-aliased: extend each layer-class with that class's new pages.
        // P2 (§5.6a modulo ring): FA-class layers extend with REAL pool ids
        // (`fa_extra`); SWA-class layers (Gemma4) extend the ring with the
        // physical slot `slot*S + (P % S)` for each new logical page P (NO pool
        // draw — the ring overwrites the oldest, out-of-window page in place).
        // Qwen / homogeneous → no SWA rank → single FA class (unchanged).
        // P4 (per-session ring): `S = swa_ring_modulus(rank)`; this session's
        // band is offset by `swa_ring_slot*S`. slot==0 → no-op (P3).
        let swa_s = if any_swa {
            self.fa_backing.as_ref()
                .map(|b| (0..n_ranks).map(|r| b.swa_ring_modulus(r)).collect::<Vec<_>>())
                .unwrap_or_else(|| vec![0usize; n_ranks])
        } else {
            Vec::new()
        };
        let slot = self.swa_ring_slot;
        {
            let mut coord_guard = coord.lock()
                .map_err(|_| anyhow::anyhow!("coord mutex poisoned"))?;
            // FR-4 reactive — see allocate_paged_blocks above.
            let tree_opt = coord_guard.radix_tree().cloned();
            let fa_extra = coord_guard
                .alloc_n_with_evict(extra, tree_opt.as_deref())
                .map_err(|e| anyhow::Error::new(e)
                    .context(format!("BlockPool.alloc_n_with_evict({extra}) failed")))?;
            let fa_extra_i32: Vec<i32> = fa_extra.into_iter().map(|b| b as i32).collect();
            for (rank, layer_tokens) in fa_tables.iter_mut().enumerate() {
                if swa[rank] {
                    // Ring: append `slot*S + (P % S)` for new pages [current_len, blocks_needed).
                    let s = swa_s[rank].max(1);
                    let base = slot * s;
                    layer_tokens.extend((current_len..blocks_needed).map(|p| (base + (p % s)) as i32));
                } else {
                    layer_tokens.extend_from_slice(&fa_extra_i32);
                }
            }
        }

        // P7.3 NOTIFY-GATE before the chunk's KV-write overwrites the SWA ring
        // slots [current_len, blocks_needed) will land on. Each new logical page
        // `p` overwrites physical ring slot `base + (p % S)`, which currently
        // holds page `p - S`; if `p - S`'s SWA-window spill (issued at publish
        // time) is STILL in-flight, block on it BEFORE the device-mirror upload
        // (which precedes the KV-write) so the async writer never reads a
        // half-overwritten slot. One pre-pass for ALL SWA ranks (they share the
        // per-session ring slot mapping `(slot, S)`). Done OUTSIDE the coord lock
        // (released above) — mirror P6's free-gate: wait under no lock so the
        // condvar wait can't pin coord. No-op on Qwen / no-offload (the backing's
        // `swa_inflight_spill` / wait hook are absent → `gate_and_wait` returns
        // immediately). Normally already complete (issued ~S pages earlier) → no
        // stall in steady state.
        if any_swa {
            if let Some(backing) = self.fa_backing.as_ref() {
                // First SWA rank's modulus is shared by all SWA ranks per session.
                let first_swa = swa.iter().position(|&b| b);
                if let Some(fr) = first_swa {
                    let s = swa_s[fr].max(1);
                    let base = slot * s;
                    for p in current_len..blocks_needed {
                        let phys = base + (p % s);
                        backing.gate_and_wait(phys, p);
                    }
                }
            }
        }

        // Re-upload device mirrors.
        if let Some(ref mut fa_dev) = self.fa_block_tables_dev {
            for (rank, host_table) in fa_tables.iter().enumerate() {
                fa_dev[rank].copy_from_host(host_table)?;
            }
        }

        // MTP table follows the FA-CLASS sequence verbatim (same BlockId
        // sequence). P1 (§5.1 Step 4): Gemma4 il=0 is SWA, so use the first
        // non-SWA rank (Qwen all-FA → 0 → unchanged).
        let first_fa = swa.iter().position(|&b| !b).unwrap_or(0);
        if let Some(mtp_tbl) = self.mtp_block_table.as_mut() {
            if let Some(fa0) = fa_tables.get(first_fa) {
                *mtp_tbl = fa0.clone();
                if let Some(ref mut mtp_dev) = self.mtp_block_table_dev {
                    mtp_dev.copy_from_host(mtp_tbl)?;
                }
            }
        }

        Ok(())
    }

    /// Self-sufficient paged block-table growth using the cache's own
    /// retained `coord` handle (#668). Grows the table to cover a write at
    /// absolute position `abs_pos_after`, so the paged forward bodies
    /// (`decode_step_gemma4`, `prefill_from_pos_gemma4`, `verify_seq_gemma4`)
    /// don't alias an earlier page's physical block when the caller hasn't
    /// pre-allocated enough pages (standalone / tests / radix-replay suffix).
    ///
    /// Gated to a true no-op in the hosted path: when the engine driver has
    /// already grown the table to cover `abs_pos_after` (it calls
    /// `ensure_paged_block_capacity` per step), the cheap length check below
    /// returns `Ok(())` WITHOUT cloning the `coord` Arc or taking its lock.
    /// Returns `Ok(())` (not an error) when no coordinator is attached — a
    /// non-paged or externally-managed cache simply opts out.
    pub fn ensure_paged_block_capacity_self(
        &mut self,
        abs_pos_after: usize,
    ) -> Result<(), anyhow::Error> {
        // Cheap pre-check (no Arc clone, no lock): if the host table already
        // covers `abs_pos_after`, nothing to do. This is the hosted-path
        // fast exit — the driver pre-grew the table, so this is a few
        // integer ops per token, no synchronization.
        let page_size = self.page_size;
        if page_size == 0 {
            return Ok(()); // not a paged cache
        }
        let blocks_needed = (abs_pos_after + 1).div_ceil(page_size);
        let current_len = self.fa_block_tables.as_ref()
            .and_then(|t| t.first())
            .map(|t| t.len())
            .unwrap_or(0);
        if blocks_needed <= current_len {
            return Ok(());
        }
        // Genuinely need to grow — now pay for the coord handle + lock.
        let Some(coord) = self.coord.clone() else {
            // No coordinator: a non-paged or externally-managed cache. The
            // caller is responsible for capacity; opt out silently.
            return Ok(());
        };
        self.ensure_paged_block_capacity(&coord, abs_pos_after)
    }

    /// Padded-verify variant of `ensure_paged_block_capacity_self` (C-PADW):
    /// may grow into the `PAD_HEADROOM_BLOCKS` page past
    /// `ceil(max_context / page_size)`. Only the DSpine N-session padded
    /// verify calls it. An MTP-carrying cache keeps the old ceiling because
    /// its MTP table has no headroom page (DSpine refuses MTP).
    pub fn ensure_paged_block_capacity_padded_self(
        &mut self,
        abs_pos_after: usize,
    ) -> Result<(), anyhow::Error> {
        let page_size = self.page_size;
        if page_size == 0 {
            return Ok(()); // not a paged cache
        }
        let blocks_needed = paged_blocks_needed(abs_pos_after, page_size);
        let current_len = self.fa_block_tables.as_ref()
            .and_then(|t| t.first())
            .map(|t| t.len())
            .unwrap_or(0);
        if blocks_needed <= current_len {
            return Ok(());
        }
        let Some(coord) = self.coord.clone() else {
            return Ok(());
        };
        let padded = self.mtp_block_table_dev.is_none();
        self.grow_paged_blocks(&coord, abs_pos_after, padded)
    }

    /// Capacity (entries) of the device FA block table, headroom page
    /// included; 0 when the cache is not paged.
    pub fn block_table_cap(&self) -> usize {
        self.fa_block_tables_dev
            .as_ref()
            .and_then(|v| v.first())
            .map(|b| b.len())
            .unwrap_or(0)
    }

    /// Phase 2.6-f (C2, 2026-05-08 un-aligned variant) — construct a
    /// paged `GpuSessionCache` for a session resuming from a radix
    /// prefix cache hit at an arbitrary `snap_pos` (not necessarily
    /// page-aligned).
    ///
    /// Inputs:
    ///   * `session` must have `pos = 0` at entry. Caller sets
    ///     `session.pos = snap_pos` AFTER this returns (so the next
    ///     `prefill_from_pos(..., snap_pos)` call finds the expected
    ///     invariant `session.pos == snap_pos`).
    ///   * `snap_pos` — token count covered by the radix entry's
    ///     snapshot (= `entry.token_len` when caller picks the entry's
    ///     top-of-tree GDN snapshot). MUST be <= number of tokens
    ///     the entry's `block_refs` actually cover (= head_block_refs
    ///     layer length × page_size).
    ///   * `head_block_refs[layer]` — full per-FA-layer BlockId
    ///     sequence that the radix entry owns. Function slices this
    ///     per `snap_pos` (shares `head_n_full = snap_pos / page_size`
    ///     blocks wholesale and may COW-copy a partial block when
    ///     `snap_pos % page_size > 0`).
    ///   * `entry_gdn_slot` — the picked GDN snapshot slot from the
    ///     radix entry's `gdn_slot_ids` (SGLang parity: one slot at
    ///     `snap_pos == entry.token_len`). `None` is allowed for
    ///     models with no GDN layers or if the radix entry has no
    ///     snapshot populated yet — in that case we don't fork and
    ///     the caller's follow-up `prefill_from_pos` MUST start from
    ///     `snap_pos = 0`.
    ///
    /// Mechanism:
    ///   1. Build a baseline cache with `from_session_with_paged`.
    ///   2. Install the first `head_n_full` block ids into the
    ///      block-table with `pool.inc_ref` each (SGLang
    ///      `cache_hit_prefix` pattern — zero alloc_n calls).
    ///   3. If `tail = snap_pos % page_size > 0`: alloc ONE new block
    ///      per FA layer for session ownership, d2d-copy the first
    ///      `tail` tokens of the entry's head_n_full'th block into
    ///      the new block's low slots (K and V separately, all bf16).
    ///      Append this new block id to the block table. Session now
    ///      owns the partial block and can continue writing at
    ///      positions `head_n_full * page_size + tail` onwards.
    ///   4. Fork the GDN slot (if provided) so the new session gets
    ///      an independently-mutable slot.
    ///
    /// Rationale for this shape (vs pre-C2 aligned-only): finalize
    /// captures exactly one GDN snapshot at `entry.token_len` (SGLang-
    /// aligned, one-per-entry), so `snap_pos` is almost never page-
    /// aligned. Rejecting un-aligned snap_pos forced per-boundary
    /// capture (every `LAIATH_GDN_SNAPSHOT_INTERVAL` tokens), which
    /// wasted GDN slot VRAM in multi-turn. This un-aligned path
    /// unlocks SGLang's one-snapshot-per-entry cadence.
    #[allow(clippy::too_many_arguments)]
    pub fn from_radix_hit(
        session: &crate::cache::Session,
        weights: &ModelWeights,
        gpu: &GpuDevice,
        gdn_pool: Option<std::sync::Arc<crate::model::gdn_state_pool::GdnStatePool>>,
        fa_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        fa_backing_tq: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingTq>>,
        fa_backing_oscar: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBackingOscar>>,
        mtp_backing: Option<std::sync::Arc<crate::model::shared_kv_backing::SharedKvBacking>>,
        coord: &std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
        head_block_refs: &[Vec<laiath_cache::memory::BlockId>],
        snap_pos: usize,
        reuse_matched_len: usize,
        entry_gdn_slot: Option<laiath_cache::GdnSlotId>,
        // mc=1 direct-restore (Option A, GDN over-subscription fix): when true,
        // `entry_gdn_slot` is a CALLER-OWNED, un-tree-recorded slot restored from
        // disk for THIS turn only. Adopt it DIRECTLY as `live_gdn_slot` instead of
        // forking a fresh slot from it — folding the restore+fork 2-slot peak
        // demand into 1. Safe only at mc=1 (no concurrent reader of the slot). When
        // false (all other callers / mc>=2 / resident-hit), keep the fork.
        own_live_slot: bool,
    ) -> Result<Self, anyhow::Error> {
        let head_n_entry = head_block_refs.first().map(|v| v.len()).unwrap_or(0);
        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!(
                "[radix/from_radix_hit] ENTER snap_pos={snap_pos} head_n_entry={head_n_entry} entry_gdn_slot={:?} n_fa_layers={}",
                entry_gdn_slot.map(|s| s.0),
                head_block_refs.len(),
            );
        }

        // 1. Baseline paged cache. We briefly lock the coord to get a
        //    backend reference, call from_session_with_paged (which does
        //    not re-lock coord), and release. Subsequent steps acquire
        //    the coord lock again for their own scoped critical sections.
        let mut gc = {
            let coord_guard = coord.lock()
                .map_err(|_| anyhow::anyhow!("coord mutex poisoned in from_radix_hit"))?;
            let backend = coord_guard.backend().ok_or_else(|| {
                anyhow::anyhow!("from_radix_hit: coordinator has no backend installed")
            })?;
            Self::from_session_with_paged(
                session, weights, gpu, backend,
                gdn_pool.clone(),
                fa_backing,
                fa_backing_tq,
                fa_backing_oscar,
                mtp_backing,
                coord.clone(),
            )?
        };

        // mc=1 direct-restore leak safety: adopt the caller-owned unrecorded slot
        // into `gc.live_gdn_slot` NOW, before the fallible FA-install steps below.
        // Any subsequent `?` error drops `gc`, whose Drop `dec_ref`s live_gdn_slot
        // exactly once — so the restored slot is freed on error instead of leaking
        // (in the fork path the slot is tree-owned, so early errors never leak it).
        // The GDN block below reads it back from `gc.live_gdn_slot` for the d2d
        // download and skips the fork.
        if own_live_slot {
            debug_assert!(
                entry_gdn_slot.is_some(),
                "own_live_slot=true requires entry_gdn_slot Some (the restored slot)"
            );
            gc.live_gdn_slot = entry_gdn_slot;
        }

        if head_block_refs.is_empty() || snap_pos == 0 {
            return Ok(gc);
        }

        // Compute aligned head count + partial-block tail.
        //
        // Reuse the entry's shared FA blocks over the FULL matched prefix
        // `reuse_matched_len` (page-aligned `aligned_matched_len`), not just the
        // GDN snapshot boundary `snap_pos`. FA KV is positional, so every block
        // in `[0..reuse_matched_len)` is identical to the entry's — installing
        // them here avoids re-allocating the `[snap_pos..reuse_matched_len)`
        // region as fresh blocks (the offload replay-window pool spike → 503).
        // The GDN replay still starts at `snap_pos` (recurrent state); its FA
        // writes over `[snap_pos..reuse_matched_len)` overwrite these reused
        // blocks bit-exactly. `.max(snap_pos)` is a correctness floor: the
        // replay only covers `[snap_pos..prompt_len]`, so blocks below snap_pos
        // MUST come from reuse (never from replay) — reuse can only grow, never
        // shrink below, the snapshot. Legacy callers pass `reuse_matched_len ==
        // snap_pos`, preserving the original snap-boundary behavior exactly.
        //
        // SCOPE (issue #1063 fix): `reuse_matched_len` / `entry.block_refs`
        // govern the FA-CLASS layers ONLY. `entry.block_refs` never carries
        // SWA KV — Gemma 4's SWA layers live in a per-session modulo ring
        // buffer (see `allocate_paged_blocks`), not the shared block pool FA
        // draws from, so there is nothing in `block_refs` to reuse for them.
        // The SWA block-table below is filled with synthetic `P % S` ring
        // values (`swa_ring_slot * S + (P % S)`), which are only numerically
        // correct if the physical ring slots ACTUALLY hold that boundary's
        // window bytes — the caller must restore those bytes separately (see
        // `state.rs`'s SWA-window restore, gated by the reuse-eligibility
        // check) before replay continues past `snap_pos`.
        let page_size = gc.page_size;
        let reuse_len = reuse_matched_len.max(snap_pos);
        let head_n_full = reuse_len / page_size;
        let tail = reuse_len % page_size;
        // Step (3) Gemma 4 SWA radix-offload — `head_block_refs` per-layer
        // lengths can be HETEROGENEOUS when the entry was restored window-
        // only: FA layers carry the full N matched blocks; SWA layers carry
        // only the most-recent W blocks. The bound below is the max across
        // layers (== FA's full N when any FA layer is present, or W on a
        // pure-SWA model). SWA layers with length < head_n_full are still
        // handled correctly downstream:
        //   - inc_ref iterates each layer's own slice (`take(head_n_full)`
        //     just truncates SWA at its W),
        //   - fa_block_tables fills the kernel-required head_n_full entries
        //     by repeating the first window-tail block in the [0..N-W)
        //     prefix (SDP step (1) clip masks those tokens off → kernel
        //     never dereferences these pad entries' data, only the
        //     prefetch-clamped block_table read fires; design.md §3),
        //   - COW partial-tail copies the head_n_full'th block source from
        //     the layer's own slice — the SWA branch falls back to the
        //     window-tail's first block when head_n_full is outside SWA's
        //     resident range (kernel won't read that partial block under
        //     window clip; safe filler).
        let head_n_max = head_block_refs
            .iter()
            .map(|v| v.len())
            .max()
            .unwrap_or(0);
        if head_n_full > head_n_max {
            anyhow::bail!(
                "from_radix_hit: reuse_len={reuse_len} (snap_pos={snap_pos}) requires \
                 head_n_full={head_n_full} blocks but the longest layer has {head_n_max}"
            );
        }
        if tail > 0 && head_n_full == head_n_max {
            anyhow::bail!(
                "from_radix_hit: reuse_len={reuse_len} (snap_pos={snap_pos}) has tail={tail} \
                 but entry.block_refs has no block covering positions [{}..{reuse_len}) \
                 (entry.token_len <= reuse_len-tail)",
                head_n_full * page_size
            );
        }

        // radix_tail_diag (env-gated): new hit; geometry shared with P4/P5.
        let diag_hit: Option<u64> = if radix_tail_diag::enabled() {
            Some(radix_tail_diag::begin_hit(snap_pos, head_n_full, tail))
        } else {
            None
        };

        // 2. Direct install of shared block ids + inc_ref (C3 pattern —
        //    zero alloc_n for the full-block prefix).
        //    Index-aliased: layers all reference the same BlockId
        //    sequence, so inc_ref ONCE per unique id to match the
        //    dedup'd release in the radix eviction hook. Step (3): under
        //    heterogeneous (window-only) restore the union of layers'
        //    slices is still ⊆ FA's full N (FA holds the superset of ids
        //    the SWA window-tail contains); dedup-by-HashSet collapses
        //    these to one inc_ref per unique BlockId — symmetric with the
        //    FA-keyed eviction free.
        {
            let mut coord_guard = coord.lock()
                .map_err(|_| anyhow::anyhow!("coord mutex poisoned during from_radix_hit"))?;
            let pool = coord_guard.pool_mut();
            let mut unique: std::collections::HashSet<
                laiath_cache::memory::BlockId,
            > = std::collections::HashSet::new();
            for layer in head_block_refs.iter() {
                // Per-layer slice: SWA layers contribute their up-to-W ids,
                // FA layers contribute up-to-head_n_full ids — union = the
                // unique BlockIds reused at this hit.
                let take_n = head_n_full.min(layer.len());
                for &bid in layer.iter().take(take_n) {
                    unique.insert(bid);
                }
            }
            for &bid in &unique {
                pool.inc_ref(bid).map_err(|e| {
                    anyhow::anyhow!(
                        "from_radix_hit: inc_ref shared head id {bid}: {e:?}"
                    )
                })?;
            }
        }

        // 3. COW partial block when tail > 0. Alloc one new block per
        //    FA layer, d2d-copy the first `tail` tokens from the
        //    entry's head_n_full'th block into the new block's low
        //    slots (K and V, bf16). Session writes the rest of this
        //    block + subsequent blocks on its own.
        //
        // FR-4 2026-05-13: use `alloc_n_with_evict(n_fa_layers, tree)`
        // for the full batch. Under pool pressure the wrapper runs
        // LRU eviction against the tree BEFORE failing. Rollback
        // still unwinds shared head refs on Err.
        let partial_block_ids: Option<Vec<laiath_cache::memory::BlockId>> = if tail > 0 {
            let n_fa_layers = head_block_refs.len();
            let mut coord_guard = coord.lock()
                .map_err(|_| anyhow::anyhow!("coord mutex poisoned in partial-block alloc"))?;
            let tree_opt = coord_guard.radix_tree().cloned();
            // TEMPORARY (issue #1063 round-3 bisection, task-force
            // tf-debug-20260728-164446): eviction-fired proxy — see the
            // matching comment at the cold-path call site above. H1
            // (ownership/eviction race) requires real pool pressure; if
            // eviction never fires in the repro, H1 is refuted by
            // construction.
            if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
                let would_evict = coord_guard.pool().free_count() < n_fa_layers;
                eprintln!(
                    "[radix/from_radix_hit] partial-block alloc n_fa_layers={n_fa_layers} \
                     would_evict={would_evict}",
                );
            }
            // ONE pool block, shared by every FA layer: block ids are
            // layer-uniform (cold `allocate_paged_blocks` clones one id list
            // into every rank; radix publish clones the first FA rank's list
            // into every layer of the entry). A distinct id per layer put
            // layer L>0's tail rows at an id the published entry never names,
            // so a later hit on the re-published entry read zeros there.
            match coord_guard.alloc_n_with_evict(1, tree_opt.as_deref()) {
                Ok(ids) => Some(vec![ids[0]; n_fa_layers]),
                Err(e) => {
                    // Rollback shared head refs installed in step 2.
                    // Step (3): mirror the heterogeneous-aware union from the
                    // inc_ref loop above (`take(head_n_full.min(layer.len()))`)
                    // so window-only entries roll back exactly the dedup'd set.
                    let pool = coord_guard.pool_mut();
                    let mut freed_shared: std::collections::HashSet<
                        laiath_cache::memory::BlockId,
                    > = std::collections::HashSet::new();
                    for layer in head_block_refs.iter() {
                        let take_n = head_n_full.min(layer.len());
                        for &bid in layer.iter().take(take_n) {
                            if freed_shared.insert(bid) {
                                let _ = pool.free(bid);
                            }
                        }
                    }
                    anyhow::bail!(
                        "from_radix_hit: partial-block alloc failed \
                         (tail={tail}, need=1 new block): {e:?}"
                    );
                }
            }
        } else { None };

        // Install shared ids + partial block id (if any) into
        // fa_block_tables. Table length per layer = head_n_full +
        // (1 if tail > 0 else 0).
        //
        // P3 (§5.6a modulo ring) Gemma 4 SWA radix-offload: SWA layers no longer
        // pad with `shared[0]` real ids — they live in a private modulo ring
        // (P2). The kernel still needs every layer's table to be `head_n_full`
        // (+ optional partial) entries long for its block-table indexing, but an
        // SWA layer's table value for logical page `P` is the physical ring slot
        // `slot*S + (P % S)` (`S = swa_ring_modulus(rank)`), for ALL pages
        // `P in [0, head_n_full)` — EXACTLY the cold-prefill ring fill
        // (allocate_paged_blocks). Step (3) of this restore scattered ONLY the
        // window pages `[N - W, N)` into B's ring slots; the out-of-window pages
        // map to ring slots B will overwrite as it prefills forward (and the SDP
        // band-mask masks them off until then), so filling them with `P % S` is
        // correct and aliasing-safe (the ring's `S >= Wp + 1 + ceil(C_eff/page)`
        // guarantees in-window pages are never aliased). FA layers (and
        // homogeneous Qwen) keep the real restored ids from `shared` —
        // byte-identical to the pre-P3 path.
        //
        // P4 (per-session ring): `S = swa_ring_modulus(rank)` is the per-session
        // window ring size; this session's band is offset by `swa_ring_slot*S`
        // (`gc.swa_ring_slot` was claimed in `from_session_with_paged` above).
        // At slot==0 the offset vanishes → byte-identical to P3. NOTE: the
        // restore SCATTER (state.rs OnDisk→Resident, P3 step 4) does NOT yet
        // thread this slot, so radix RESTORE at max_concurrent>=2 + offload is
        // hard-rejected at engine init (lib.rs P4 guard). At max_concurrent=1
        // (the offload-supported config) slot==0, so this fill and the scatter
        // agree.
        //
        // CORRECTNESS PRECONDITION (issue #1063 fix, corrected 2026-07):
        // filling with `P % S` is ONLY numerically correct if a window-restore
        // scatter has ALREADY reconstructed the boundary's actual window bytes
        // `[N-W, N)` into those exact physical ring slots BEFORE the suffix
        // replay resumes past `snap_pos` — see the SWA-window restore call in
        // `state.rs`, now gated by a reuse-eligibility check (a snapshot must
        // actually exist to restore from: resident host-RAM stager entry, or a
        // disk `KvSwaWindow` object under NVMe offload). Filling the table
        // here proves nothing about the slot CONTENTS on its own; an earlier
        // revision of this comment asserted the fill was unconditionally
        // "correct and aliasing-safe", which was true only for the ring-slot
        // ARITHMETIC, not for the bytes physically resident there — the
        // caller must independently guarantee those bytes are the right
        // boundary's window (issue #1063: previously nothing did, for the
        // plain AR driver).
        //
        // Snapshot the per-rank SWA flag + ring size S BEFORE the `&mut
        // fa_block_tables` borrow (is_swa_rank / fa_backing borrow `&gc`).
        let n_ranks_fill = gc.fa_block_tables.as_ref().map(|t| t.len()).unwrap_or(0);
        let swa_fill: Vec<bool> = (0..n_ranks_fill).map(|r| gc.is_swa_rank(r)).collect();
        let swa_s_fill: Vec<usize> = if swa_fill.iter().any(|&b| b) {
            gc.fa_backing.as_ref()
                .map(|b| (0..n_ranks_fill).map(|r| b.swa_ring_modulus(r)).collect::<Vec<_>>())
                .unwrap_or_else(|| vec![0usize; n_ranks_fill])
        } else {
            Vec::new()
        };
        let slot_fill = gc.swa_ring_slot;
        if let Some(ref mut fa_tables) = gc.fa_block_tables {
            for (fa_idx, layer) in fa_tables.iter_mut().enumerate() {
                layer.clear();
                if swa_fill.get(fa_idx).copied().unwrap_or(false) {
                    // SWA ring: physical slot `slot*S + (P % S)` for every logical page P.
                    let s = swa_s_fill.get(fa_idx).copied().unwrap_or(0).max(1);
                    let base = slot_fill * s;
                    layer.extend((0..head_n_full).map(|p| (base + (p % s)) as i32));
                    // Partial page (tail>0): logical page head_n_full → ring
                    // slot slot*S + (head_n_full % S). Gemma4's snap_pos is
                    // page-aligned (tail==0); Inkling reuses at GDN chunk ends,
                    // which may be unaligned (tail>0). The ONE partial pool
                    // block is layer-uniform: the FA ranks install it and Drop
                    // frees it once through them (dedup over FA ranks), so the
                    // SWA rank installs only its ring slot and leaks nothing.
                    // Its tail rows come from the SWA window restore scatter
                    // (state.rs restore_swa_window_for_reuse, ceil page count
                    // for an unaligned boundary), not from the COW copy (3b
                    // skips SWA ranks). Only a pool with NO FA rank would leak
                    // the block: that stays a hard error.
                    if partial_block_ids.is_some()
                        && cow_tail_copy_ranks(n_ranks_fill, &swa_fill).is_empty()
                    {
                        anyhow::bail!(
                            "from_radix_hit: tail>0 partial block on a pool with no \
                             FA rank — the allocated pool block would be installed \
                             nowhere and leak (Drop skips SWA ranks). \
                             snap_pos={snap_pos} tail={tail}",
                        );
                    }
                    if partial_block_ids.is_some() {
                        // Same table length as the FA ranks (head_n_full + 1):
                        // grow_paged_blocks reads rank 0's length as the session's
                        // page count.
                        layer.push((base + (head_n_full % s)) as i32);
                    }
                } else {
                    // FA / non-SWA / homogeneous: real restored ids.
                    let shared = head_block_refs.get(fa_idx)
                        .unwrap_or(&head_block_refs[0]);
                    let layer_n = shared.len();
                    if layer_n >= head_n_full {
                        layer.extend(shared.iter().take(head_n_full).map(|&b| b as i32));
                    } else {
                        // Defensive (should not occur for FA layers — they hold
                        // the full N): repeat shared[0] to reach head_n_full.
                        debug_assert!(!shared.is_empty(),
                            "from_radix_hit: FA layer with empty matched_blocks but \
                             head_n_full>0");
                        let pad_id = shared[0] as i32;
                        for _ in 0..(head_n_full - layer_n) {
                            layer.push(pad_id);
                        }
                        layer.extend(shared.iter().map(|&b| b as i32));
                    }
                    if let Some(ref part_ids) = partial_block_ids {
                        layer.push(part_ids[fa_idx] as i32);
                    }
                }
            }
        }
        if let Some(fa_dev) = gc.fa_block_tables_dev.as_mut() {
            if let Some(fa_tables) = gc.fa_block_tables.as_ref() {
                for (rank, host_table) in fa_tables.iter().enumerate() {
                    fa_dev[rank].copy_from_host(host_table)?;
                }
            }
        }

        // radix_tail_diag P2: the entry's blocks re-hashed at hit time, before
        // the COW copy. Lock: none held (coord guards above are scoped; the
        // matched chain is pinned by match_prefix_and_lock, not a mutex).
        if let Some(h) = diag_hit {
            let refs = radix_tail_diag::to_refs(head_block_refs);
            radix_tail_diag::emit_kv(&gc, "P2", h, &refs, head_n_full, tail, snap_pos);
        }

        // 3b. D2D copy: for each FA layer, copy the first `tail`
        //     tokens of entry's head_n_full'th block into the new
        //     partial block. K and V separately.
        //     BF16 layout: [page_size × kv_stride × u16].
        //     TQ layout: K=[page_size × n_kv_heads × 96], V=[page_size × n_kv_heads × 64].
        if let Some(ref part_ids) = partial_block_ids {
            // SWA ranks hold ring slots in a per-session slab (not pool ids):
            // the pool block id would index past that slab. Their partial page
            // is restored by the SWA window scatter, so copy FA ranks only.
            let copy_ranks = cow_tail_copy_ranks(head_block_refs.len(), &swa_fill);
            if let Some(ref tq_backing) = gc.fa_backing_tq {
                let n_kv = tq_backing.n_kv_heads;
                // R2 scope limit: the TQ COW tail copy assumes a UNIFORM
                // per-layer n_kv (single `tq_backing.n_kv_heads`). That holds
                // for Qwen (all FA layers share n_kv) but NOT for a
                // heterogeneous Gemma 4 pool (SWA n_kv=8 vs FA n_kv=2). gemma4
                // runs bf16 KV (--kv-cache-dtype bf16), never TQ, so this path
                // is not exercised by gemma4 today. If a future gemma4+TQ config
                // hits it, this assert fires loudly rather than silently
                // corrupting the narrow FA layers (mirror the bf16 per-layer
                // fix below). Tracked as a deferred gap, not fixed here.
                debug_assert!(
                    !weights.config.is_gemma4(),
                    "from_radix_hit: TQ COW partial-tail uses uniform n_kv \
                     ({n_kv}); gemma4 heterogeneous SWA/FA strides need a \
                     per-layer TQ copy (not implemented — gemma4 is bf16-only). \
                     See R2 scope note."
                );
                let k_stride = n_kv * 96; // bytes per position
                let v_stride = n_kv * 64;
                let k_block_elems = page_size * k_stride;
                let v_block_elems = page_size * v_stride;
                let k_tail_bytes = (tail * k_stride) as i64;
                let v_tail_bytes = (tail * v_stride) as i64;
                for &layer_ix in &copy_ranks {
                    // Step (3) per-layer source: the layer's own block list
                    // may be shorter than head_n_full under window-only restore
                    // (SWA layers). When the head_n_full'th slot is outside
                    // the layer's resident range, fall back to the first
                    // window-tail block — the SDP kernel's step (1) clip
                    // masks this token range off so the partial-block contents
                    // are never read; safe filler.
                    let layer_refs = &head_block_refs[layer_ix];
                    let src_block_id = if head_n_full < layer_refs.len() {
                        layer_refs[head_n_full] as usize
                    } else {
                        layer_refs[0] as usize
                    };
                    let dst_block_id = part_ids[layer_ix] as usize;
                    let k_base = tq_backing.k_mut_ptr(layer_ix);
                    let src_k = unsafe { k_base.add(src_block_id * k_block_elems) };
                    let dst_k = unsafe { k_base.add(dst_block_id * k_block_elems) };
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            dst_k as *mut u8, src_k as *const u8, k_tail_bytes,
                        )
                    };
                    if rc != 0 {
                        anyhow::bail!("from_radix_hit: TQ partial K copy failed layer={layer_ix}");
                    }
                    let v_base = tq_backing.v_mut_ptr(layer_ix);
                    let src_v = unsafe { v_base.add(src_block_id * v_block_elems) };
                    let dst_v = unsafe { v_base.add(dst_block_id * v_block_elems) };
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            dst_v as *mut u8, src_v as *const u8, v_tail_bytes,
                        )
                    };
                    if rc != 0 {
                        anyhow::bail!("from_radix_hit: TQ partial V copy failed layer={layer_ix}");
                    }
                }
            } else if let Some(ref backing_ref) = gc.fa_backing {
                for &layer_ix in &copy_ranks {
                    // R2 (gemma4 heterogeneous strides): use the REAL per-layer
                    // kv_stride, not the pool's max. For Gemma 4 the 5 FA layers
                    // have stride 1024 (n_kv=2, hd=512) while the 25 SWA layers
                    // have 2048 (n_kv=8, hd=256); their backing buffers are sized
                    // tight per-layer (shared_kv_backing.rs alloc_per_layer). Using
                    // the max (2048) for an FA layer mis-offsets the block index
                    // (2x too large → wrong-location copy, OOB near the buffer end)
                    // and over-copies tail_bytes. Homogeneous pools return the
                    // uniform stride here, so this is a no-op for Qwen.
                    let kv_stride = backing_ref.kv_stride_for(layer_ix);
                    let tail_bytes = (tail * kv_stride * std::mem::size_of::<u16>()) as i64;
                    // Step (3) per-layer source (mirrors the TQ branch above).
                    let layer_refs = &head_block_refs[layer_ix];
                    let src_block_id = if head_n_full < layer_refs.len() {
                        layer_refs[head_n_full] as usize
                    } else {
                        layer_refs[0] as usize
                    };
                    let dst_block_id = part_ids[layer_ix] as usize;
                    let k_base = backing_ref.k_mut_ptr(layer_ix);
                    let src_k = unsafe { k_base.add(src_block_id * page_size * kv_stride) };
                    let dst_k = unsafe { k_base.add(dst_block_id * page_size * kv_stride) };
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            dst_k as *mut u8, src_k as *const u8, tail_bytes,
                        )
                    };
                    if rc != 0 {
                        anyhow::bail!("from_radix_hit: partial K d2d copy failed layer={layer_ix}");
                    }
                    let v_base = backing_ref.v_mut_ptr(layer_ix);
                    let src_v = unsafe { v_base.add(src_block_id * page_size * kv_stride) };
                    let dst_v = unsafe { v_base.add(dst_block_id * page_size * kv_stride) };
                    let rc = unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            dst_v as *mut u8, src_v as *const u8, tail_bytes,
                        )
                    };
                    if rc != 0 {
                        anyhow::bail!("from_radix_hit: partial V d2d copy failed layer={layer_ix}");
                    }
                    // qwen4exp: the index rows of the tail tokens follow the K/V tail.
                    if !backing_ref.idx.is_empty() {
                        let idx_row = backing_ref.idx_row;
                        let idx_tail_bytes = (tail * idx_row * std::mem::size_of::<u16>()) as i64;
                        let idx_base = backing_ref.idx_mut_ptr(layer_ix);
                        let src_i = unsafe { idx_base.add(src_block_id * page_size * idx_row) };
                        let dst_i = unsafe { idx_base.add(dst_block_id * page_size * idx_row) };
                        let rc = unsafe {
                            laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                                dst_i as *mut u8, src_i as *const u8, idx_tail_bytes,
                            )
                        };
                        if rc != 0 {
                            anyhow::bail!("from_radix_hit: partial idx d2d copy failed layer={layer_ix}");
                        }
                    }
                }
            } else {
                anyhow::bail!("from_radix_hit: neither fa_backing nor fa_backing_tq set");
            }
        }

        // radix_tail_diag P3: destination block(s) after the COW d2d copy
        // (no lock held).
        if let Some(h) = diag_hit {
            let refs: Vec<Vec<u32>> = gc
                .fa_block_tables
                .as_ref()
                .map(|t| t.iter().map(|l| l.iter().map(|&b| b as u32).collect()).collect())
                .unwrap_or_default();
            radix_tail_diag::emit_kv(&gc, "P3", h, &refs, head_n_full, tail, snap_pos);
        }

        // Keep MTP block-table aligned with the FA-CLASS sequence under
        // ADR-12 Q1.
        //
        // P1 (§5.1 Step 6): SWA ranks keep aliasing the restored shared
        // sequence here — there is NO distinct-SWA-restore in P1 (that is P3;
        // until then eviction MUST be off on restored sessions). Gemma4 il=0
        // is SWA, so `fa_block_tables.first()` is the restored shared (SWA-
        // class) sequence; MTP must instead alias the FIRST NON-SWA rank's
        // table so it tracks the FA full-length sequence (Qwen all-FA → first
        // non-SWA rank = 0 → unchanged).
        let first_fa = gc.first_fa_rank();
        if let Some(mtp_tbl) = gc.mtp_block_table.as_mut() {
            if let Some(fa0) = gc.fa_block_tables.as_ref().and_then(|t| t.get(first_fa)) {
                *mtp_tbl = fa0.clone();
                if let Some(ref mut mtp_dev) = gc.mtp_block_table_dev {
                    mtp_dev.copy_from_host(mtp_tbl)?;
                }
            }
        }

        // 5. GDN slot: fork the radix entry's snapshot slot into a
        //    fresh live slot for this session, THEN d2d-copy that
        //    slot's per-layer state into `gc.gdn_states[gdn_idx]` /
        //    `gc.gdn_conv_states[gdn_idx]`. The hot path (prefill +
        //    decode) reads GDN state from those session-level buffers,
        //    NOT from the pool slot directly — so without this copy
        //    the fast path runs GDN with zero-initialised recurrent
        //    state. If no gdn_pool or no snapshot, skip (caller must
        //    fall back to cold prefill with snap_pos=0).
        let pool_clone = gc.gdn_state_pool.clone();
        if let (Some(pool), Some(entry_slot)) = (pool_clone, entry_gdn_slot) {
            // mc=1 direct-restore: adopt the caller-owned unrecorded slot as the
            // live slot directly (no fork → no second pool slot allocated). It was
            // already installed into `gc.live_gdn_slot` above (leak safety), so
            // `entry_slot == gc.live_gdn_slot`; the reassignment at the end of this
            // block is a no-op. The slot is refcount 1 and never entered into the
            // tree, so it is this session's private mutable recurrent state.
            // Otherwise fork a fresh live slot from the (tree-owned, shared) entry
            // snapshot.
            let forked = if own_live_slot {
                entry_slot
            } else {
                // FR-4 reactive: if the GDN pool is exhausted the wrapper
                // calls `tree.evict_one_lru(GdnSlots)` to free a slot
                // before retrying. Fetch the tree handle from coord; no
                // re-entrancy issue because `fork_from_with_evict` uses
                // the hook-firing `alloc_with_evict`, and all
                // `from_radix_hit` call sites run OUTSIDE the coord
                // mutex (researcher-alpha Q3 lock-layout trace).
                let tree_for_fork = {
                    let g = coord.lock()
                        .map_err(|_| anyhow::anyhow!("coord mutex poisoned in from_radix_hit"))?;
                    g.radix_tree().cloned()
                };
                pool.fork_from_with_evict(entry_slot, tree_for_fork.as_deref())
                    .map_err(|e| anyhow::anyhow!("from_radix_hit: gdn fork_from failed: {e:?}"))?
            };
            let trace = laiath_diag::diag_env!("LAIATH_LAYER_TRACE").ok().as_deref() == Some("1");
            let tag = laiath_diag::diag_env!("LAIATH_LAYER_TRACE_TAG").unwrap_or_else(|_| "?".to_string());
            // Download forked slot's per-layer state into gc.
            let mut gdn_il_idx = 0usize;
            for (il, lt) in weights.layer_types.iter().enumerate() {
                if matches!(lt, LayerType::Gdn) {
                    let state_bytes = (gc.gdn_states[gdn_il_idx].len()
                        * std::mem::size_of::<f32>()) as i64;
                    let conv_bytes = (gc.gdn_conv_states[gdn_il_idx].len()
                        * std::mem::size_of::<f32>()) as i64;
                    if trace && gdn_il_idx < 3 {
                        let mut h = vec![0f32; 4];
                        let _ = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                            h.as_mut_ptr() as *mut u8,
                            pool.gdn_state_ptr(gdn_il_idx, forked) as *const u8, 16) };
                        eprintln!("[trace/{tag}/from_radix_hit/GDN{gdn_il_idx}/state] forked_slot={} POOL first4={:.4},{:.4},{:.4},{:.4}",
                            forked.0, h[0], h[1], h[2], h[3]);
                    }
                    // #1070 — BOTH pointers are device USM, so this MUST use
                    // the d2d primitive, not the h2d one. `memcpy_h2d` routes
                    // any transfer <= the 4 MB bounce threshold through the
                    // pinned host staging arena, i.e. it does a HOST
                    // `std::memcpy` out of `src` BEFORE the queue is drained.
                    // With a device `src` that host read races the still-queued
                    // async d2d copies that `fork_from_with_evict` /
                    // `capture_from_buffers_with_evict` just enqueued to
                    // populate this very slot (and, on the mc=1 direct-restore
                    // path, the capture copies of the publishing request), so
                    // the session's GDN recurrent state was intermittently
                    // filled from a stale/partially-written slot — the
                    // cold != hit divergence. Qwen's per-layer GDN state is
                    // exactly 2 MiB and the reserved arena is exactly 2 MiB, so
                    // every one of these copies took the bounce path; each
                    // bounce call drains the queue at its END, so in practice
                    // the corruption landed on the FIRST copy of the loop (GDN
                    // layer 0's recurrent state) — enough to diverge the whole
                    // completion. `memcpy_d2d` enqueues on the same in-order
                    // queue and waits, so it is ordered after those copies by
                    // construction, with no host read at all.
                    unsafe {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            gc.gdn_states[gdn_il_idx].as_mut_ptr() as *mut u8,
                            pool.gdn_state_ptr(gdn_il_idx, forked) as *const u8,
                            state_bytes,
                        );
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            gc.gdn_conv_states[gdn_il_idx].as_mut_ptr() as *mut u8,
                            pool.gdn_conv_state_ptr(gdn_il_idx, forked) as *const u8,
                            conv_bytes,
                        );
                    }
                    if trace && gdn_il_idx < 3 {
                        let mut h = vec![0f32; 4];
                        let _ = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                            h.as_mut_ptr() as *mut u8,
                            gc.gdn_states[gdn_il_idx].as_ptr() as *const u8, 16) };
                        eprintln!("[trace/{tag}/from_radix_hit/GDN{gdn_il_idx}/state] forked_slot={} GC first4={:.4},{:.4},{:.4},{:.4}",
                            forked.0, h[0], h[1], h[2], h[3]);
                    }
                    // Bf16 shadow sync, if the cache has one.
                    if !gc.gdn_states_bf16.is_empty() {
                        let n_state = gc.gdn_states[gdn_il_idx].len() as i32;
                        let n_conv = gc.gdn_conv_states[gdn_il_idx].len() as i32;
                        unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_states[gdn_il_idx].as_ptr(),
                                gc.gdn_states_bf16[gdn_il_idx].as_mut_ptr(),
                                n_state,
                            );
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_conv_states[gdn_il_idx].as_ptr(),
                                gc.gdn_conv_states_bf16[gdn_il_idx].as_mut_ptr(),
                                n_conv,
                            );
                        }
                    }
                    gdn_il_idx += 1;
                }
                let _ = il;
            }
            // radix_tail_diag P2 (GDN): hash of the slot just restored
            // (no lock held). gdn_pos = snap_pos (from_radix_hit is not told
            // the entry's recorded snapshot position).
            if let Some(h) = diag_hit {
                radix_tail_diag::emit_gdn(&pool, "P2", h, forked, snap_pos, snap_pos);
            }
            // qwen4exp (DA-14): PLE conv state and token history come back with the GDN state.
            // d2d for the same #1070 reason as above.
            if pool.ple_elems() > 0 {
                let Some(ple) = gc.ple_conv_state.as_ref() else {
                    anyhow::bail!("from_radix_hit: pool has a PLE slab but the session cache has no PLE conv state");
                };
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                        ple.as_mut_ptr() as *mut u8,
                        pool.ple_state_ptr(forked) as *const u8,
                        (pool.ple_elems() * std::mem::size_of::<f32>()) as i64,
                    );
                }
                // `session` is `&` here: the history is handed to the caller through `gc.ple_history`.
                gc.ple_history = ple_history_from_pair(pool.ple_history(forked));
            }
            gc.live_gdn_slot = Some(forked);
        }
        let _ = gdn_pool;

        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            // BUG FIX (issue #1063 round-3 bisection, task-force
            // tf-debug-20260728-164446): this log line previously read
            // `fa_block_tables.first()` — rank 0, which for Gemma4 is an
            // SWA rank, not FA. It has ALWAYS reported the SWA ring
            // table's length, not the real FA table. Use `first_fa`
            // (already computed above via `gc.first_fa_rank()`).
            let real_fa_table = gc.fa_block_tables.as_ref().and_then(|t| t.get(first_fa));
            let installed_len = real_fa_table.map(|l| l.len()).unwrap_or(0);
            let show = real_fa_table.map(|l| l.len().min(64)).unwrap_or(0);
            eprintln!(
                "[radix/from_radix_hit] EXIT fa_table_len={installed_len} \
                 real_fa_ids[0..{show}]={:?} reuse_len={reuse_len} \
                 head_n_full={head_n_full} tail={tail} live_gdn_slot={:?}",
                real_fa_table.map(|l| &l[..show]),
                gc.live_gdn_slot.map(|s| s.0),
            );
        }

        Ok(gc)
    }

    /// Phase 2.4-b — sparse per-boundary GDN snapshot hook.
    ///
    /// Captures one GDN snapshot per chunk end (prefill path).
    ///
    /// The snapshot's CONTENT is the live `gdn_states` /
    /// `gdn_conv_states` buffer at the moment of capture, i.e. state
    /// @ `session_pos`. The label is `session_pos` so (label, content)
    /// match (label/state consistency fix, 2026-05-15).
    ///
    /// `interval` is now an enable/disable toggle: 0 disables snapshot
    /// capture entirely. Caller controls cadence via
    /// `prefill_chunk_size` — one snapshot per call (= one per chunk
    /// end). The decode-path call site uses
    /// `capture_snapshot_if_decode_crossed_interval` instead, which
    /// gates on stride distance to avoid one snapshot per decoded
    /// token.
    ///
    /// Architecture note vs source repo: the source stored live GDN in
    /// a pool slot and used `fork_from(live_slot)` to capture. The
    /// target keeps live GDN in the session's own `DeviceBuffer<f32>`
    /// so we capture via `capture_from_buffers`, which d2d's the live
    /// state into a fresh pool slot.
    pub fn capture_snapshot_at_chunk_end(
        &mut self,
        session_pos: usize,
        prev_pos: usize,
        tree: Option<&laiath_cache::radix::RadixTree>,
        policy: GdnSnapshotPolicy,
        persist_cap: Option<usize>,
        k_eff: Option<usize>,
    ) {
        // PR #317: prefill-path capture is unconditional — boundedness
        // is enforced by `BOUNDARY_CAP_PER_ENTRY = 4` + the
        // geometric-bucket eviction below (the `interval` argument is
        // retained for ABI compatibility and ignored). A prior
        // `if interval == 0 { return; }` early-return contradicted the
        // PR-#317 comment at line 1745 and was the root cause of
        // empty `gdn_slot_ids` on radix entries when the env var
        // `LAIATH_GDN_SNAPSHOT_INTERVAL` was unset (its default is 0).
        // That default left WL-07 hit_arm followers without any
        // mid-prompt snapshot to warm-replay against — the lookup
        // filter `pos < prompt_len` rejected every tail-only
        // AR-finalize snap.
        let Some(pool) = self.gdn_state_pool.as_ref().cloned() else {
            return;
        };
        // Per-cache boundary-snap cap. The historical formula
        // (pool.num_slots() - 2) lets ONE warmup entry consume nearly
        // the whole pool (e.g. 14 of 16 slots), starving any
        // concurrent `from_radix_hit` fork attempt on the warm
        // batch. We instead cap at a SMALL fixed value:
        // BOUNDARY_CAP_PER_ENTRY = 4 retained snapshots per radix
        // entry, leaving the remaining pool slots free for (a) the
        // per-entry final-state snapshot, (b) the warm batch's
        // `from_radix_hit` forks (one slot per warm session), and
        // (c) the warm batch's own boundary captures during replay.
        // Default min(4, cache region / max_concurrent), at least 1
        // (C-S1PCAP). Overrideable via LAIATH_GDN_BOUNDARY_CAP for
        // single-session multi-turn setups with a larger pool (e.g. 24
        // slots): a higher cap retains a deeper snapshot ladder so the
        // next turn's matched_len (which lands just below the prior
        // finalize) still finds a usable mid-prefix snap instead of
        // degrading one geometric bucket per turn. Capped at pool_cap so
        // a tiny/misconfigured pool can't exhaust itself on snaps.
        // Also bound by the ACTUAL usable cache region (`num_slots -
        // reserved_live`): the pool refuses `Cache` allocs that would drop the
        // free count to/below `reserved_live`, so a radix entry can hold at most
        // `cache_capacity()` resident boundary snapshots. When that region is
        // smaller than `boundary_cap` (e.g. GDN=8, max_concurrent=1 →
        // reserved_live=5 → region=3 < cap 4) the geometric ladder's
        // `pending.len() >= max_boundary_snaps` trigger could never be reached —
        // snapshots freeze on the first few prefill chunks and long-shared-prefix
        // followers reuse only that head (the WL-11 1536-of-102K cap). Sizing the
        // ladder by the real region makes it fire at `pending.len() >= region`
        // and keep `region` well-spread snapshots (incl. the deepest prefill
        // boundary the followers need). When the region is >= `boundary_cap`
        // (the well-provisioned common case) this `.min` is a no-op — behavior
        // is byte-identical to before. Lower-bound at 1 to give the dedup/append
        // path a sane minimum even on absurd configs.
        // Slots held by hint pins (WP4 `gdn_pin_count`) are not available to the
        // ladder (D9): subtract them from the region.
        let pins = tree.map_or(0, |t| t.gdn_pin_count());
        let cache_region = (pool.cache_capacity() as usize).saturating_sub(pins).max(1);
        let max_boundary_snaps = max_boundary_snaps_for(
            pool.num_slots() as usize,
            cache_region,
            boundary_cap(
                pool.cache_capacity() as usize,
                pool.max_concurrent() as usize,
            ),
        );

        // PR #317: no interval gate on the prefill path — capture one
        // snap per chunk end. Decode path still uses the interval-gated
        // `capture_snapshot_if_crossed` separately.
        // DFlash2 reuse-anchor window (only on a DFlash2-radix server with a draft
        // sliding window); every other configuration keeps byte-identical behaviour.
        let anchor_w = crate::draft_reuse_window();
        let k_eff = k_eff.unwrap_or(max_boundary_snaps);
        // FR-4 reactive: under pool pressure the wrapper calls
        // `tree.evict_one_lru(GdnSlots)` before failing. The alloc closure borrows
        // the live-state buffers while `pending_snapshots` is passed mutably
        // (disjoint fields).
        let gdn_states = &self.gdn_states;
        let gdn_conv_states = &self.gdn_conv_states;
        let ple_hist = self.ple_history.clone();
        let ple_conv = self.ple_conv_state.as_ref();
        let protect = ladder_protect_list(
            self.protect_snap_pos,
            self.pin_snap_pos,
            &self.extra_snap_pos,
            k_eff,
            anchor_w.is_some_and(|w| w > 1) && k_eff >= 2,
        );
        let _ = ladder_capture_step_protecting(
            &mut self.pending_snapshots,
            &*pool,
            session_pos,
            prev_pos,
            k_eff,
            policy,
            persist_cap,
            anchor_w,
            &protect,
            || pool.capture_with_ple_evict(
                gdn_states,
                gdn_conv_states,
                ple_conv.map(|c| crate::model::gdn_state_pool::PleLive {
                    conv: c,
                    history: ple_history_pair(&ple_hist),
                }),
                tree,
            ),
        );
    }

    /// Decode-start NVMe trim (pool-redesign §6.2). At the prefill→decode
    /// transition the session holds up to the prefill cap (e.g. 12) of resident
    /// GDN snapshots in `pending_snapshots`. Decode does not need them resident
    /// — the session's live recurrent state rolls forward in `live_gdn_slot` —
    /// so we trim the resident ladder to `keep` (e.g. 6) and SPILL the rest to
    /// NVMe so they survive for a future-turn restore instead of being dropped.
    ///
    /// **Which `keep` survive is chosen by the geometric bucket, NOT by raw
    /// position.** `select_ladder_evictions` runs the identical classifier the
    /// incremental capture path uses, so the resident survivors are one-per-
    /// bucket (≈`{≤tip/2, ~3tip/4, ~7tip/8, tip}` for keep=4) — the bucket skews
    /// toward the tip so high positions usually win, but the selector is the
    /// bucket, not a position sort.
    ///
    /// The spill is effectively synchronous-restorable: `spill_gdn_slot` copies
    /// the slot to host (lands in the store's `pending` map → restorable at
    /// once) and only the disk write is async, so we release the trimmed pool
    /// slot immediately after a successful spill. A declined spill (no hook /
    /// copy failure) keeps the snapshot RESIDENT (we do not drop it) so we never
    /// silently lose ladder coverage.
    ///
    /// `full_prefix` is the session's token prefix `[0..tip]` (content-addressed
    /// filename + on-disk verify); `tip` is the current `session.pos`.
    pub fn trim_resident_snapshots_to(
        &mut self,
        keep: usize,
        full_prefix: &[laiath_cache::radix::TokenId],
        tip: usize,
        tree: &laiath_cache::radix::RadixTree,
        policy: GdnSnapshotPolicy,
        protected: &[usize],
    ) {
        if self.pending_snapshots.len() <= keep {
            return;
        }
        let Some(pool) = self.gdn_state_pool.as_ref().cloned() else {
            return;
        };
        let positions: Vec<usize> =
            self.pending_snapshots.iter().map(|(p, _)| *p).collect();
        // Indices to evict (spill), sorted descending for safe removal.
        // Policy-selectable: Geometric (default, spread) vs Recent (keep tip).
        let evict_idx = select_trim_evictions(&positions, keep, tip, policy, protected);
        let mut spilled = 0usize;
        let mut declined = 0usize;
        for idx in evict_idx {
            let (pos, slot) = self.pending_snapshots[idx];
            // Spill the slot's prefix `[0..pos]` (the snapshot's recurrent
            // state covers tokens [0, pos)). Guard pos against the prefix len.
            let path_len = pos.min(full_prefix.len());
            match tree.spill_gdn_slot(slot, &full_prefix[..path_len], pos) {
                Some(disk_id) => {
                    // Host copy is done (restorable from `pending`); release the
                    // resident slot and remember the on-disk handle.
                    self.pending_snapshots.remove(idx);
                    pool.dec_ref(slot);
                    self.pending_disk_snaps.push((pos, disk_id));
                    spilled += 1;
                }
                None => {
                    // Hook declined — keep resident (never silently drop).
                    declined += 1;
                }
            }
        }
        tracing::info!(
            event = "gdn_decode_start_trim",
            keep,
            tip,
            spilled,
            declined,
            resident_after = self.pending_snapshots.len(),
            on_disk = self.pending_disk_snaps.len(),
        );
        if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
            eprintln!(
                "[laiath/offload] gdn_decode_start_trim keep={keep} tip={tip} \
                 spilled={spilled} declined={declined} resident_after={} on_disk={}",
                self.pending_snapshots.len(),
                self.pending_disk_snaps.len(),
            );
        }
    }

    /// Decode-path snapshot capture: stride-driven (one snapshot per
    /// `interval` decoded tokens). Decode advances `session.pos` by 1
    /// per call, so without the interval-distance gate we would snap
    /// every single decoded token and exhaust the GDN slot pool.
    ///
    /// This is also the legacy entry point used by bench / one-shot
    /// generate paths (`capture_snapshot_if_crossed` alias below).
    pub fn capture_snapshot_if_decode_crossed_interval(
        &mut self,
        session_pos: usize,
        prev_pos: usize,
        interval: usize,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) {
        if interval == 0 {
            return;
        }
        let Some(pool) = self.gdn_state_pool.as_ref().cloned() else {
            return;
        };
        if session_pos == 0 || session_pos <= prev_pos {
            return;
        }
        if session_pos - prev_pos < interval {
            return;
        }
        if self.pending_snapshots.iter().any(|(p, _)| *p == session_pos) {
            return;
        }
        match pool.capture_with_ple_evict(
            &self.gdn_states,
            &self.gdn_conv_states,
            self.ple_live(&self.ple_history),
            tree,
        ) {
            Ok(slot) => {
                self.pending_snapshots.push((session_pos, slot));
                tracing::info!(
                    event = "radix_snapshot_captured",
                    pos = session_pos,
                    slot_id = slot.0,
                    src = "decode_stride",
                );
            }
            Err(e) => {
                tracing::warn!(
                    event = "radix_snapshot_capture_err",
                    pos = session_pos,
                    error = %e,
                );
            }
        }
    }

    /// Legacy alias preserving pre-2026-05-15 semantics (interval gate
    /// applied). Used by bench / one-shot generate paths that capture
    /// post-prefill on a single full-prompt pass — there the gate is
    /// inert (one call, prev_pos=0). Kept as a back-compat shim so we
    /// don't have to rewire the bench crate. New code on the paged
    /// engine path uses `capture_snapshot_at_chunk_end` (no gate, one
    /// snap per chunk end) or
    /// `capture_snapshot_if_decode_crossed_interval` directly.
    pub fn capture_snapshot_if_crossed(
        &mut self,
        session_pos: usize,
        prev_pos: usize,
        interval: usize,
        tree: Option<&laiath_cache::radix::RadixTree>,
    ) {
        self.capture_snapshot_if_decode_crossed_interval(
            session_pos, prev_pos, interval, tree,
        );
    }

    /// Phase 2.4-d — release any pending snapshots that will not be
    /// drained into a radix entry (cancel path, pre-insert error
    /// paths). Idempotent: safe to call multiple times and safe to
    /// call when `pending_snapshots` is empty.
    pub fn release_pending_snapshots(&mut self) {
        if let Some(pool) = self.gdn_state_pool.as_ref().cloned() {
            for (_, slot) in self.pending_snapshots.drain(..) {
                pool.dec_ref(slot);
            }
        } else {
            self.pending_snapshots.clear();
        }
        // Spilled snaps hold no pool refcount (the slot was released after the
        // host copy at trim time). On a non-finalized session they would orphan
        // their on-disk objects; the caller (decode-start trim site) owns the
        // tree handle and unlinks them when this is reached via cancel. Here we
        // only drop the handles — see `take_pending_disk_snaps` for the
        // unlink-aware drain used by the cancel path.
        self.pending_disk_snaps.clear();
    }

    /// Release every pending disk handle through the tree's disk-release hook.
    /// Covers fork-retained (seeded) ids as well as decode-trim spills; call it
    /// on every path that drops a session without a finalize insert (R3: the
    /// handle-only `.clear()` above would otherwise leak a store ref per id).
    pub fn release_pending_disk_snaps(&mut self, tree: &laiath_cache::radix::RadixTree) {
        let ids: Vec<laiath_cache::radix::DiskId> =
            self.pending_disk_snaps.drain(..).map(|(_, d)| d).collect();
        tree.release_disk_objects(&ids);
    }

    /// Drain the spilled-snapshot handles (`pending_disk_snaps`), transferring
    /// ownership to the caller. Used at finalize to merge them into the entry's
    /// `gdn_disk_ids`, and at cancel to hand them to the tree's disk-release
    /// hook for unlink (orphan prevention, §7.5).
    pub fn take_pending_disk_snaps(&mut self) -> Vec<(usize, laiath_cache::radix::DiskId)> {
        std::mem::take(&mut self.pending_disk_snaps)
    }

    /// Live PLE state for `GdnStatePool::capture_with_ple_evict`: the device conv buffer plus the
    /// last 2 tokens of `history` (oldest first, zero-padded on the left when shorter). `None`
    /// for every arch without a PLE conv state.
    pub fn ple_live(&self, history: &[u32]) -> Option<crate::model::gdn_state_pool::PleLive<'_>> {
        self.ple_conv_state.as_ref().map(|conv| crate::model::gdn_state_pool::PleLive {
            conv,
            history: ple_history_pair(history),
        })
    }

    /// Download GPU state back to Session (for multi-turn continuity).
    pub fn sync_to_session(
        &self,
        session: &mut crate::cache::Session,
        weights: &ModelWeights,
    ) -> Result<(), anyhow::Error> {
        for (il, lt) in weights.layer_types.iter().enumerate() {
            let (_, sub_idx) = self.layer_map[il];
            match lt {
                LayerType::Gdn => {
                    self.gdn_states[sub_idx].copy_to_host(session.gdn_state_mut(il))?;
                    self.gdn_conv_states[sub_idx].copy_to_host(session.gdn_conv_state_mut(il))?;
                }
                LayerType::FullAttention | LayerType::SlidingWindow => {
                    // KV lives in the block pool.
                    continue;
                }
            }
        }
        if let Some(ple) = self.ple_conv_state.as_ref() {
            ple.copy_to_host(session.ple_conv_state_mut(ple.len()))?;
        }
        Ok(())
    }

    /// Paged-variant counterpart to `sync_to_session`: download FA K/V
    /// from the shared paged pool back into `session.fa_k/v` host slabs
    /// so that `Session::to_bytes_quantized` produces a complete snapshot.
    ///
    /// Why this exists: the prefill kernels write
    /// K/V directly into `fa_backing.k/v` (per-layer paged pool) via the
    /// block table — `session.fa_k/v` stays uninitialised. Without this
    /// helper, finalize's `to_bytes_quantized` serialises empty KV slabs
    /// into tier-2/3 cache, and warm FULL-SKIP hits feed garbage KV to
    /// decode (manifests as decoder loops on certain prompt patterns).
    ///
    /// Walks every FA layer, reads each populated paged slot for token
    /// positions `0..session.pos`, converts bf16→f32, writes into
    /// `session.fa_k[il]` / `session.fa_v[il]`. GDN layers are skipped
    /// (their state already mirrors via `sync_to_session` at finalize).
    pub fn sync_paged_to_session(
        &self,
        session: &mut crate::cache::Session,
        weights: &ModelWeights,
    ) -> Result<(), anyhow::Error> {
        if session.pos == 0 {
            return Ok(());
        }
        let backing = self.fa_backing.as_ref().ok_or_else(|| {
            anyhow::anyhow!("sync_paged_to_session: fa_backing is None")
        })?;
        let block_tables = self.fa_block_tables.as_ref().ok_or_else(|| {
            anyhow::anyhow!("sync_paged_to_session: fa_block_tables is None")
        })?;
        let kv_stride = weights.n_kv_heads * weights.head_dim;
        let page_size = self.page_size;
        let pos = session.pos;

        for (il, lt) in weights.layer_types.iter().enumerate() {
            if !matches!(lt, LayerType::FullAttention) {
                continue;
            }
            let (_, fa_rank) = self.layer_map[il];
            let bt = &block_tables[fa_rank];
            let n_blocks_needed = pos.div_ceil(page_size);
            if bt.len() < n_blocks_needed {
                anyhow::bail!(
                    "sync_paged_to_session: layer {il} block_table has {} entries, \
                     need {} for pos={}",
                    bt.len(), n_blocks_needed, pos
                );
            }

            let k_buf = session.fa_k[il].as_mut().ok_or_else(|| {
                anyhow::anyhow!("sync_paged_to_session: session.fa_k[{il}] is None")
            })?;
            let v_buf = session.fa_v[il].as_mut().ok_or_else(|| {
                anyhow::anyhow!("sync_paged_to_session: session.fa_v[{il}] is None")
            })?;

            // For each populated block, copy `n_in_block * kv_stride` u16
            // words from the paged pool into a host stage, expand bf16→f32
            // and write into the session host slab.
            let k_pool_base = backing.k_ptr(fa_rank);
            let v_pool_base = backing.v_ptr(fa_rank);
            for blk_idx in 0..n_blocks_needed {
                let block_id = bt[blk_idx] as usize;
                let n_in_block = if blk_idx + 1 == n_blocks_needed {
                    pos - blk_idx * page_size
                } else {
                    page_size
                };
                let n_words = n_in_block * kv_stride;
                let block_offset_words = block_id * page_size * kv_stride;

                let mut k_u16 = vec![0u16; n_words];
                let mut v_u16 = vec![0u16; n_words];
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                        k_u16.as_mut_ptr() as *mut u8,
                        k_pool_base.add(block_offset_words) as *const u8,
                        (n_words * 2) as i64,
                    );
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                        v_u16.as_mut_ptr() as *mut u8,
                        v_pool_base.add(block_offset_words) as *const u8,
                        (n_words * 2) as i64,
                    );
                }

                let session_offset = blk_idx * page_size * kv_stride;
                for (i, &u) in k_u16.iter().enumerate() {
                    // bf16 → f32: shift the bf16 bits into the high 16 bits
                    // of an f32. Matches the inverse of f32_to_bf16_copy.
                    k_buf[session_offset + i] = f32::from_bits((u as u32) << 16);
                }
                for (i, &u) in v_u16.iter().enumerate() {
                    v_buf[session_offset + i] = f32::from_bits((u as u32) << 16);
                }
            }
        }
        Ok(())
    }

    /// DropKV: allocate the per-FA-rank window ring (called by WP5 when the flag is on).
    /// Rows are `n_heads * head_dim` f32 (the 27B: 24 * 256).
    pub fn enable_dropkv_ring(&mut self, gpu: &GpuDevice, n_heads: usize, head_dim: usize) -> Result<()> {
        let n_fa = self.layer_map.iter().filter(|(t, _)| *t == LayerType::FullAttention).count();
        self.dropkv_ring = Some(DropKvRing::new(gpu, n_fa, n_heads * head_dim)?);
        Ok(())
    }

    /// Get sub-index for a layer
    pub fn sub_idx(&self, layer_idx: usize) -> usize {
        self.layer_map[layer_idx].1
    }

    /// `LAIATH_GDN_LIVE_ROW`: copy the live pool row back into `gdn_states` (the d2d of
    /// `rollback_gdn_to_committed`), mark the bf16 shadow stale and clear the row. No-op when `None`.
    /// Conv state is never deferred.
    pub fn materialize_gdn_live_row(&mut self) {
        let Some(live) = self.gdn_live_row.take() else { return; };
        debug_assert_eq!(live.src.len(), self.gdn_states.len());
        for (i, &src) in live.src.iter().enumerate() {
            let bytes = (self.gdn_states[i].len() * 4) as i64;
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    self.gdn_states[i].as_mut_ptr() as *mut u8,
                    src as *const u8,
                    bytes,
                );
            }
        }
        self.gdn_bf16_state_stale = true;
    }

    /// `LAIATH_GDN_DEFERRED_REPLAY`: replay the `gdn_pending` rows into `gdn_states` (ONE launch over
    /// all layers: the kernel's batch axis stands for layers), mark the bf16 shadow stale and clear the
    /// pending state. No-op when `None`. Conv state is never deferred.
    pub fn materialize_gdn_pending(&mut self) {
        let Some(p) = self.gdn_pending.take() else { return; };
        let rows = self.gdn_replay_rows.as_ref().expect("gdn_pending without replay rows");
        let l = self.gdn_states.len();
        debug_assert!(p.n >= 1 && (p.n as usize) <= rows.cap, "gdn_pending n {} outside 1..={}", p.n, rows.cap);
        debug_assert_eq!(l, rows.n_layers);
        let mut host: Vec<u64> = Vec::with_capacity(2 * l);
        host.extend(self.gdn_states.iter().map(|b| b.as_mut_ptr() as u64));
        host.extend((0..l).map(|i| rows.layer_ptr(p.parity, i) as u64));
        rows.mat_ptrs.copy_from_host(&host).expect("gdn materialize: ptr upload");
        let (nv, nqk, sk, sv) = rows.geom;
        let rc = unsafe {
            let bp = rows.mat_ptrs.as_ptr();
            let zp = rows.mat_zero.as_ptr();
            laiath_kernels::gated_delta_net::gdn_verify_f32_batch_n_replay(
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                bp as *const *mut f32,
                bp.add(l) as *const *const f32,
                rows.mat_n.as_ptr().add((p.n as usize - 1) * l),
                std::ptr::null(),
                std::ptr::null_mut(),
                zp, zp.add(l),
                l as i32, nv as i32, nqk as i32, sk as i32, sv as i32,
                1.0 / (sk as f32).sqrt(),
                0, None,
            )
        };
        assert_eq!(rc, 0, "gdn deferred-replay materialize failed (rc={rc})");
        self.gdn_bf16_state_stale = true;
    }

    /// `LAIATH_GDN_LIVE_ROW` + `LAIATH_GDN_DEFERRED_REPLAY` funnel: every reader of `gdn_states` calls
    /// this first. Drains the pending replay rows, then the live pool row (at most one is set).
    pub fn materialize_gdn_deferred(&mut self) {
        self.materialize_gdn_pending();
        self.materialize_gdn_live_row();
    }

    /// Conv half of `rollback_gdn_to_committed` (live-row batched accept): restore the conv rows of
    /// `commit_idx` and move the write head. The recurrent state stays in `gdn_live_row`.
    pub fn rollback_conv_only(
        &mut self,
        pool: &super::gdn_pertok_pool::GdnPertokPool,
        slot: usize,
        session: &mut crate::cache::Session,
        verify_start_pos: usize,
        commit_idx: usize,
    ) {
        session.pos = verify_start_pos + commit_idx + 1;
        if self.gdn_states_bf16.is_empty() || pool.m_cap() == 0 {
            return;
        }
        assert!(commit_idx < pool.m_cap(),
            "commit_idx {} >= pool.m_cap {}", commit_idx, pool.m_cap());
        let use_f32_state = pool.use_f32_state(self.gdn_states.len());
        let conv_f32_rows = pool.take_f32_rows_written(slot) && use_f32_state;
        for gdn_idx in 0..self.gdn_states_bf16.len() {
            let conv_sz = self.gdn_conv_states_bf16[gdn_idx].len();
            if conv_f32_rows {
                unsafe {
                    let src_conv = pool.conv_f32_ptr(gdn_idx, slot)
                        .offset((commit_idx * conv_sz) as isize);
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        self.gdn_conv_states[gdn_idx].as_mut_ptr() as *mut u8,
                        src_conv as *const u8,
                        (conv_sz * 4) as i64,
                    );
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        self.gdn_conv_states[gdn_idx].as_ptr(),
                        self.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(),
                        conv_sz as i32,
                    );
                }
            } else {
                self.restore_conv_from_pool(pool, gdn_idx, slot, commit_idx);
            }
        }
    }

    /// Re-derive the bf16 GDN state shadow from the f32 state after rollbacks
    /// that skipped it (`skip_next_rollback_bf16_state_resync`). No-op unless
    /// `gdn_bf16_state_stale`. Same call as the per-round copy in
    /// `rollback_gdn_to_committed`; conv state is untouched.
    pub fn resync_gdn_bf16_shadow(&mut self) {
        if !self.gdn_bf16_state_stale { return; }
        for gdn_idx in 0..self.gdn_states_bf16.len() {
            let n = self.gdn_states[gdn_idx].len();
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                    self.gdn_states[gdn_idx].as_ptr(),
                    self.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                    n as i32,
                );
            }
        }
        self.gdn_bf16_state_stale = false;
    }

    /// Sync the bf16 GDN state shadow back to f32 if it has drifted
    /// since the last sync. The CB-Phase-3 batched-N decode kernel
    /// writes ONLY into `gdn_states_bf16` / `gdn_conv_states_bf16`;
    /// the f32 mirror lags until something needs to read it (radix
    /// snapshot capture, fallback to scalar/AOS prefill). Callers that
    /// touch `gdn_states` / `gdn_conv_states` must call this first.
    /// No-op when the flag is clean or when the bf16 shadow does not
    /// exist (kv_is_bf16=false legacy mode).
    ///
    /// FIX7 2a-c1b split (`gdn_flush_plan`): when the recurrent state is
    /// f32-canonical (`gdn_bf16_state_stale`, set by the f32-carrier batched AR
    /// round or a skipped rollback re-derive) only the conv mirror is copied
    /// bf16 -> f32, and the stale bf16 recurrent shadow is re-derived from f32
    /// (`resync_gdn_bf16_shadow`) so every flush caller sees both coherent.
    pub fn flush_gdn_f32_shadow(&mut self) {
        if !self.gdn_f32_shadow_dirty { return; }
        if self.gdn_states_bf16.is_empty() || self.gdn_conv_states_bf16.is_empty() {
            self.gdn_f32_shadow_dirty = false;
            return;
        }
        let plan = gdn_flush_plan(true, self.gdn_bf16_state_stale);
        for gdn_idx in 0..self.gdn_states_bf16.len() {
            let n_state = self.gdn_states[gdn_idx].len();
            let n_conv = self.gdn_conv_states[gdn_idx].len();
            unsafe {
                if plan.state_bf16_to_f32 {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_bf16_to_f32_copy(
                        self.gdn_states_bf16[gdn_idx].as_ptr(),
                        self.gdn_states[gdn_idx].as_mut_ptr(),
                        n_state as i32,
                    );
                }
                if plan.conv_bf16_to_f32 {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_bf16_to_f32_copy(
                        self.gdn_conv_states_bf16[gdn_idx].as_ptr(),
                        self.gdn_conv_states[gdn_idx].as_mut_ptr(),
                        n_conv as i32,
                    );
                }
            }
        }
        self.gdn_f32_shadow_dirty = false;
        if plan.state_f32_to_bf16 {
            self.resync_gdn_bf16_shadow();
        }
    }

    /// Snapshot capture only: when the solo AR decode left the f32 conv mirror behind its
    /// bf16 conv (`gdn_conv_f32_lags`), copy conv bf16 -> f32 for every GDN layer and clear
    /// the flag. The recurrent state is f32-canonical on that path and is not touched.
    pub fn sync_gdn_conv_f32_for_capture(&mut self) {
        if !gdn_conv_copy_needed(self.gdn_conv_f32_lags, !self.gdn_conv_states_bf16.is_empty()) {
            self.gdn_conv_f32_lags = false;
            return;
        }
        for gdn_idx in 0..self.gdn_conv_states_bf16.len() {
            let n_conv = self.gdn_conv_states[gdn_idx].len();
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_esimd_bf16_to_f32_copy(
                    self.gdn_conv_states_bf16[gdn_idx].as_ptr(),
                    self.gdn_conv_states[gdn_idx].as_mut_ptr(),
                    n_conv as i32,
                );
            }
        }
        self.gdn_conv_f32_lags = false;
    }

    /// Cheap rollback: restore GDN + conv state from per-token snapshots
    /// captured during the most recent `fast_batched_verify`. Replaces the
    /// heavyweight `restore_gdn(checkpoint) + fast_batched_verify(prefix)`
    /// commit path for speculative decoding. Must be called with
    /// `commit_idx` in `[0, m_last_verify)` where `m_last_verify` is the M
    /// passed to the most recent verify. `session.pos` is set to
    /// `verify_start_pos + commit_idx + 1`.
    ///
    /// ADR-018 Change B: the per-token snapshots now live in a
    /// driver-owned `GdnPertokPool` (sized `slots * m_cap` rows per GDN
    /// layer) instead of one full-size copy per `GpuSessionCache`. `slot`
    /// identifies which pool row-block belongs to THIS session for the
    /// round — callers MUST pass the same slot used by the verify call
    /// that populated the snapshots being rolled back (for MTP, this is
    /// the session's persistent `MtpSlotState::scratch_index`; for
    /// DFlash2/DSpark's single-in-flight-verify solo path, `slot` is
    /// always 0).
    ///
    /// Per-token snapshot layout: state_per_tok[t] = state AFTER committing
    /// verify token `t`. So to commit the prefix [verify_tok[0..=commit_idx]]
    /// we copy snapshot t=commit_idx.
    ///
    /// Returns the number of bytes copied (for diag); 0 if no bf16 shadows
    /// available (fast path disabled).
    pub fn rollback_gdn_to_committed(
        &mut self,
        pool: &super::gdn_pertok_pool::GdnPertokPool,
        slot: usize,
        session: &mut crate::cache::Session,
        verify_start_pos: usize,
        commit_idx: usize,
    ) -> usize {
        debug_assert!(self.gdn_live_row.is_none(), "rollback_gdn_to_committed with a live GDN pool row");
        debug_assert!(self.gdn_pending.is_none(), "rollback_gdn_to_committed with pending GDN replay rows");
        // C-RB: sequential rotated verify route. Its in-place decode steps are
        // exactly AR's writes for the committed prefix, so rewinding the write
        // head is the whole rollback (no pool rows exist on this route).
        if let Some(executed) = self.seq_verify_executed.take() {
            if !seq_rollback_matches(executed, commit_idx) {
                eprintln!(
                    "[LAIATH] ERROR seq rotated verify rollback: commit_idx {commit_idx} != executed {executed}"
                );
            }
            session.pos = verify_start_pos + commit_idx + 1;
            return 0;
        }
        let skip_bf16 = std::mem::take(&mut self.skip_next_rollback_bf16_state_resync);
        // The write head moves back to the committed prefix for every model,
        // GDN or not: the verify advanced `session.pos` by the full width, and
        // an all-full-attention model (no GDN state) must not keep the
        // rejected rows' positions (MiniCPM5 DSpark round 2+ drift).
        session.pos = verify_start_pos + commit_idx + 1;
        // Requires the bf16 shadows + pertok snapshots (fast rollback path).
        if self.gdn_states_bf16.is_empty() || pool.m_cap() == 0 {
            return 0;
        }
        assert!(commit_idx < pool.m_cap(),
            "commit_idx {} >= pool.m_cap {}", commit_idx, pool.m_cap());
        // #819 parity: when the f32-carrier verify kernel populated f32 per-token
        // snapshots, restore the recurrent GDN state into the f32 `gdn_states`
        // shadow BIT-EXACTLY (no bf16 truncation at the rollback boundary), then
        // re-derive the bf16 shadow so any bf16 consumer stays coherent. The
        // next verify/decode step reads the f32 shadow via the f32-state kernel.
        // The conv state is not the recurrent carrier (#819 unchanged) and is
        // always restored from the bf16 snapshot.
        let use_f32_state = pool.use_f32_state(self.gdn_states.len());
        if skip_bf16 && use_f32_state {
            self.gdn_bf16_state_stale = true;
        }
        let mut total_bytes: usize = 0;
        // C-PCONV (RT-37/RT-38): a rotated verify wrote f32 conv rows; restore the
        // f32 conv from them and re-derive the bf16 shadow (not gated by skip_bf16).
        // C-POOLF: the flag is per slot, so each of N co-batched sessions restores its own rows.
        let conv_f32_rows = pool.take_f32_rows_written(slot) && use_f32_state;
        for gdn_idx in 0..self.gdn_states_bf16.len() {
            let state_sz = self.gdn_states_bf16[gdn_idx].len(); // u16 slots
            let conv_sz = self.gdn_conv_states_bf16[gdn_idx].len();
            let conv_bytes = (conv_sz * 2) as i64;

            if use_f32_state {
                let state_f32_sz = self.gdn_states[gdn_idx].len(); // f32 slots
                let state_f32_bytes = (state_f32_sz * 4) as i64;
                unsafe {
                    let src_state = pool.state_f32_ptr(gdn_idx, slot)
                        .offset((commit_idx * state_f32_sz) as isize);
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        self.gdn_states[gdn_idx].as_mut_ptr() as *mut u8,
                        src_state as *const u8,
                        state_f32_bytes,
                    );
                    // Keep the bf16 shadow coherent (bf16 consumers / diag);
                    // skipped when the caller defers it to `resync_gdn_bf16_shadow`.
                    if !skip_bf16 {
                        laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                            self.gdn_states[gdn_idx].as_ptr(),
                            self.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                            state_f32_sz as i32,
                        );
                    }
                }
                total_bytes += state_f32_bytes as usize;
            } else {
                let state_bytes = (state_sz * 2) as i64;
                unsafe {
                    let src_state = pool.state_bf16_ptr(gdn_idx, slot)
                        .offset((commit_idx * state_sz) as isize);
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        self.gdn_states_bf16[gdn_idx].as_mut_ptr() as *mut u8,
                        src_state as *const u8,
                        state_bytes,
                    );
                }
                total_bytes += state_bytes as usize;
            }

            if conv_f32_rows {
                unsafe {
                    let src_conv = pool.conv_f32_ptr(gdn_idx, slot)
                        .offset((commit_idx * conv_sz) as isize);
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        self.gdn_conv_states[gdn_idx].as_mut_ptr() as *mut u8,
                        src_conv as *const u8,
                        (conv_sz * 4) as i64,
                    );
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        self.gdn_conv_states[gdn_idx].as_ptr(),
                        self.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(),
                        conv_sz as i32,
                    );
                }
                total_bytes += conv_sz * 4 + conv_sz * 2;
            } else {
                self.restore_conv_from_pool(pool, gdn_idx, slot, commit_idx);
                total_bytes += conv_bytes as usize;
            }
        }
        total_bytes
    }

    /// Restore one GDN layer's bf16 conv state from the pool snapshot row
    /// `commit_idx` (shared by rollback and the replay commit).
    fn restore_conv_from_pool(
        &mut self,
        pool: &super::gdn_pertok_pool::GdnPertokPool,
        gdn_idx: usize,
        slot: usize,
        commit_idx: usize,
    ) {
        let conv_sz = self.gdn_conv_states_bf16[gdn_idx].len();
        unsafe {
            let src_conv = pool.conv_bf16_ptr(gdn_idx, slot)
                .offset((commit_idx * conv_sz) as isize);
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                self.gdn_conv_states_bf16[gdn_idx].as_mut_ptr() as *mut u8,
                src_conv as *const u8,
                (conv_sz * 2) as i64,
            );
        }
    }

    /// Lazily allocate the replay-mode buffers (`gdn_states_next` + retention).
    /// No-op when already large enough for `m_cap` rows.
    pub fn ensure_gdn_replay_bufs(
        &mut self,
        gpu: &GpuDevice,
        m_cap: usize,
        n_v_heads: usize,
        n_qk_heads: usize,
        s_k: usize,
        s_v: usize,
    ) -> Result<()> {
        if self.gdn_states_next.len() != self.gdn_states.len() {
            self.gdn_states_next.clear();
            for s in &self.gdn_states {
                self.gdn_states_next.push(gpu.alloc::<f32>(s.len())?);
            }
        }
        if let Some(b) = &self.gdn_replay_buf {
            if b.m_cap >= m_cap && b.q.len() == self.gdn_states.len()
                && (b.n_v_heads, b.n_qk_heads, b.s_k, b.s_v) == (n_v_heads, n_qk_heads, s_k, s_v)
            {
                return Ok(());
            }
            memtrace_free!(scope = "session_cache.gdn_replay", bytes = b.memtrace_bytes, device = "gpu");
        }
        self.gdn_replay_buf = None;
        let n = self.gdn_states.len();
        let v_dim = n_v_heads * s_v;
        let (mut q, mut k, mut v, mut g, mut beta) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            q.push(gpu.alloc::<u16>(m_cap * n_v_heads * s_k)?);
            k.push(gpu.alloc::<u16>(m_cap * n_v_heads * s_k)?);
            v.push(gpu.alloc::<u16>(m_cap * v_dim)?);
            g.push(gpu.alloc::<u16>(m_cap * n_v_heads)?);
            beta.push(gpu.alloc::<u16>(m_cap * n_v_heads)?);
        }
        let dst = gpu.alloc::<u16>(m_cap * v_dim)?;
        let next_bytes: usize = self.gdn_states_next.iter().map(|s| s.len() * 4).sum();
        let bytes = next_bytes
            + n * m_cap * (2 * n_v_heads * s_k + v_dim + 2 * n_v_heads) * 2
            + m_cap * v_dim * 2;
        memtrace_alloc!(scope = "session_cache.gdn_replay", bytes = bytes, device = "gpu");
        self.gdn_replay_buf = Some(GdnReplayBufs {
            m_cap, n_v_heads, n_qk_heads, s_k, s_v, q, k, v, g, beta, dst, memtrace_bytes: bytes,
        });
        Ok(())
    }

    /// Commit a verify round for the DSpark solo loop. If the verify ran in
    /// replay mode (`gdn_replay_armed`), either swap the state buffers (full
    /// accept) or replay `accept_len + 1` tokens per GDN layer from the untouched
    /// pre-verify state; otherwise identical to `rollback_gdn_to_committed`.
    /// Returns the number of bytes copied (0 for swap).
    pub fn commit_gdn_replay(
        &mut self,
        pool: &super::gdn_pertok_pool::GdnPertokPool,
        slot: usize,
        session: &mut crate::cache::Session,
        pos_start: usize,
        accept_len: usize,
        width: usize,
    ) -> usize {
        debug_assert!(self.gdn_live_row.is_none(), "commit_gdn_replay with a live GDN pool row");
        debug_assert!(self.gdn_pending.is_none(), "commit_gdn_replay with pending GDN replay rows");
        if !std::mem::take(&mut self.gdn_replay_armed) {
            return self.rollback_gdn_to_committed(pool, slot, session, pos_start, accept_len);
        }
        let skip_bf16 = std::mem::take(&mut self.skip_next_rollback_bf16_state_resync);
        assert!(accept_len < pool.m_cap(),
            "commit_idx {} >= pool.m_cap {}", accept_len, pool.m_cap());
        session.pos = pos_start + accept_len + 1;
        // Armed implies the f32 carrier is present (checked at verify).
        if skip_bf16 {
            self.gdn_bf16_state_stale = true;
        }
        let action = gdn_commit_action(accept_len, width);
        let mut total_bytes: usize = 0;
        for gdn_idx in 0..self.gdn_states.len() {
            match action {
                GdnCommit::Swap => {
                    std::mem::swap(&mut self.gdn_states[gdn_idx], &mut self.gdn_states_next[gdn_idx]);
                }
                GdnCommit::Replay { n_tokens } => {
                    let b = self.gdn_replay_buf.as_ref().expect("replay armed without retention bufs");
                    let rc = unsafe {
                        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify_f32state_io(
                            b.q[gdn_idx].as_ptr(), b.k[gdn_idx].as_ptr(), b.v[gdn_idx].as_ptr(),
                            b.g[gdn_idx].as_ptr(), b.beta[gdn_idx].as_ptr(),
                            self.gdn_states[gdn_idx].as_ptr(), self.gdn_states[gdn_idx].as_mut_ptr(),
                            std::ptr::null_mut(), b.dst.as_mut_ptr(),
                            n_tokens as i32, b.n_v_heads as i32, b.n_qk_heads as i32,
                            b.s_k as i32, b.s_v as i32, 1.0 / (b.s_k as f32).sqrt(),
                        )
                    };
                    assert!(rc == 0, "gdn replay launch failed rc={rc} (layer {gdn_idx})");
                    total_bytes += self.gdn_states[gdn_idx].len() * 4;
                }
            }
            if !skip_bf16 {
                let n = self.gdn_states[gdn_idx].len();
                unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        self.gdn_states[gdn_idx].as_ptr(),
                        self.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                        n as i32,
                    );
                }
            }
            self.restore_conv_from_pool(pool, gdn_idx, slot, accept_len);
            total_bytes += self.gdn_conv_states_bf16[gdn_idx].len() * 2;
        }
        if laiath_diag::diag_env_os!("LAIATH_DSPARK_GDN_REPLAY_LOG").is_some() {
            eprintln!("[gdn-replay] commit action={action:?} accept={accept_len} width={width} layers={} replay_launches={}",
                self.gdn_states.len(),
                if matches!(action, GdnCommit::Replay { .. }) { self.gdn_states.len() } else { 0 });
        }
        total_bytes
    }

    /// Snapshot all GPU-resident GDN state for speculative decoding rollback.
    /// Uses SYCL queue memcpy (D→D on UMA shared memory, ~0.3ms for 63MB).
    ///
    /// SAFETY (async write, ADR-012): the D→D copies below use
    /// `laiath_gpu_memcpy_d2d_async`, which returns immediately — the writes
    /// land later via the in-order queue. Caller MUST NOT let `restore_gdn`
    /// (or anything else) read these checkpoint buffers until an intervening
    /// queue sync point has occurred. Today this is satisfied because both
    /// call sites (`generate.rs`'s legacy-rollback path,
    /// `laiath-engine/src/state.rs`'s `LAIATH_DUMP_MTP_VS_AR` probe) always
    /// run one or more `decode_step_fast` calls between `checkpoint_gdn` and
    /// `restore_gdn`, and `decode_step_fast`'s on-device argmax readback ends
    /// in a blocking `.wait()` (`laiath_gpu_memcpy_d2h` →
    /// `gpu_runtime.cpp`'s `g_queue->memcpy(...).wait()`), which drains the
    /// queue and provides that sync point. If the calling pattern ever
    /// changes such that `restore_gdn` can run without an intervening
    /// blocking op, this async write needs an explicit sync before the read.
    pub fn checkpoint_gdn(
        &self,
        session: &crate::cache::Session,
        gpu: &GpuDevice,
    ) -> Result<GpuGdnCheckpoint, anyhow::Error> {
        let mut gdn_states = Vec::with_capacity(self.gdn_states.len());
        let mut gdn_conv_states = Vec::with_capacity(self.gdn_conv_states.len());

        for src in &self.gdn_states {
            let dst = gpu.alloc::<f32>(src.len())?;
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    dst.as_mut_ptr() as *mut u8,
                    src.as_ptr() as *const u8,
                    (src.len() * 4) as i64,
                );
            }
            gdn_states.push(dst);
        }
        for src in &self.gdn_conv_states {
            let dst = gpu.alloc::<f32>(src.len())?;
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    dst.as_mut_ptr() as *mut u8,
                    src.as_ptr() as *const u8,
                    (src.len() * 4) as i64,
                );
            }
            gdn_conv_states.push(dst);
        }

        // DEBUG (default-off): also snapshot the LIVE bf16 shadows so restore_gdn
        // can reproduce them exactly (real verify reads live bf16, not trunc(f32)).
        let mut gdn_states_bf16 = Vec::new();
        let mut gdn_conv_states_bf16 = Vec::new();
        if std::env::var("LAIATH_GDN_CKPT_BF16").ok().as_deref() == Some("1") {
            for src in &self.gdn_states_bf16 {
                let dst = gpu.alloc::<u16>(src.len())?;
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8,
                        (src.len() * 2) as i64,
                    );
                }
                gdn_states_bf16.push(dst);
            }
            for src in &self.gdn_conv_states_bf16 {
                let dst = gpu.alloc::<u16>(src.len())?;
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8,
                        (src.len() * 2) as i64,
                    );
                }
                gdn_conv_states_bf16.push(dst);
            }
        }

        Ok(GpuGdnCheckpoint {
            pos: session.pos,
            gdn_states,
            gdn_conv_states,
            gdn_states_bf16,
            gdn_conv_states_bf16,
        })
    }

    /// Restore GDN state from a checkpoint. Copies D→D on UMA (~0.3ms for 63MB).
    /// Also resets session.pos to the checkpoint position.
    ///
    /// IMPORTANT: also re-syncs the bf16 GDN state shadow from the restored
    /// f32 state. The bf16 GDN fast path (decode_step_fast @ seq_len=1) reads
    /// `gdn_states_bf16` directly — if we only restored f32, the next step
    /// would read a stale shadow (from whatever speculative branch was rolled
    /// back), producing divergent output.
    ///
    /// Both ends of every copy are GPU buffers (`gpu.alloc`: the checkpoint in
    /// `checkpoint_gdn`, the cache arenas in `from_session`), so the copies use
    /// the d2d entry: the h2d entry's pinned bounce CPU-reads the GPU-resident
    /// shared-USM source, a page fault that deadlocks libze against a concurrent
    /// copy from another thread (#507). On `Err` the GDN state is partly restored
    /// and must not be used or published.
    pub fn restore_gdn(
        &mut self,
        checkpoint: &GpuGdnCheckpoint,
        session: &mut crate::cache::Session,
    ) -> Result<(), anyhow::Error> {
        session.pos = checkpoint.pos;
        let d2d = |what: &str, i: usize, dst: *mut u8, src: *const u8, bytes: i64| -> Result<(), anyhow::Error> {
            let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst, src, bytes) };
            if rc != 0 {
                return Err(anyhow::anyhow!("restore_gdn: {what} d2d failed at gdn layer {i} rc={rc}"));
            }
            Ok(())
        };
        for (i, (dst, src)) in self.gdn_states.iter().zip(&checkpoint.gdn_states).enumerate() {
            d2d("state", i, dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * 4) as i64)?;
        }
        for (i, (dst, src)) in self.gdn_conv_states.iter().zip(&checkpoint.gdn_conv_states).enumerate() {
            d2d("conv state", i, dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * 4) as i64)?;
        }
        // DEBUG (default-off): when the checkpoint captured the LIVE bf16 shadows
        // (LAIATH_GDN_CKPT_BF16=1), restore them DIRECTLY (D→D) so the probe feeds
        // verify the same live bf16 conv state real verify reads — instead of the
        // truncate(f32) below. This is the A/B that proves the measured
        // MTP-verify≠AR conv-state divergence is a restore-resync artifact.
        if !checkpoint.gdn_conv_states_bf16.is_empty() {
            for (i, (dst, src)) in self.gdn_states_bf16.iter().zip(&checkpoint.gdn_states_bf16).enumerate() {
                d2d("bf16 state", i, dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * 2) as i64)?;
            }
            for (i, (dst, src)) in self.gdn_conv_states_bf16.iter().zip(&checkpoint.gdn_conv_states_bf16).enumerate() {
                d2d("bf16 conv state", i, dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * 2) as i64)?;
            }
            return Ok(());
        }
        // Re-sync bf16 shadows to keep the bf16-fast-path state coherent.
        if !self.gdn_states_bf16.is_empty() {
            for (f32_buf, bf16_buf) in self.gdn_states.iter().zip(&self.gdn_states_bf16) {
                unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        f32_buf.as_ptr(), bf16_buf.as_mut_ptr(), f32_buf.len() as i32,
                    );
                }
            }
            for (f32_buf, bf16_buf) in self.gdn_conv_states.iter().zip(&self.gdn_conv_states_bf16) {
                unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                        f32_buf.as_ptr(), bf16_buf.as_mut_ptr(), f32_buf.len() as i32,
                    );
                }
            }
        }
        Ok(())
    }
}

// =========================================================================
// impl Drop for GpuSessionCache
// =========================================================================

#[cfg(feature = "sycl")]
impl Drop for GpuSessionCache {
    fn drop(&mut self) {
        // dGPU 3-tier: a cache dropped with its chunked scratch (e.g. the cold-chunk-1 cache of a
        // chunked prefill) hands it to the engine-wide spare instead of freeing it; same for the GDN
        // arenas (the per-layer views into them are non-owning).
        self.release_chunked_scratch();
        // (GDN arenas: offered / freed at the END of this body, after the
        // `session_cache.gdn_drop` retag; see the comment there.)
        // --- P4 SWA ring-slot release (per-session ring hygiene) ---
        // Return this session's SWA ring slot to the backing's per-engine
        // free-list so a future concurrent session can reuse the band. No-op
        // when there is no SWA class / swa_max_concurrent <= 1 (the free-list is
        // None → release_swa_slot is a no-op), so Qwen / single-session is
        // unchanged.
        if let Some(backing) = self.fa_backing.as_ref() {
            // Change 4b (issue #1063 async-capture race): before this band
            // returns to the free list for a future session to claim (at
            // swa_max_concurrent >= 2 — no-op at mc=1, where the free list is
            // `None` and Change 4a is what covers the shared band-0 case),
            // drain any in-flight async SWA-window capture still reading a
            // physical slot in this session's band. `usize::MAX` as the
            // "new page" unconditionally matches whatever logical page is
            // currently recorded for each slot (we don't know or care what
            // page a FUTURE claimant will write there next).
            let n_ranks = self.fa_block_tables.as_ref().map(|t| t.len()).unwrap_or(0);
            if let Some(first_swa) = (0..n_ranks).find(|&r| self.is_swa_rank(r)) {
                let s = backing.swa_ring_modulus(first_swa).max(1);
                let base = self.swa_ring_slot * s;
                for phys in base..base + s {
                    backing.gate_and_wait(phys, usize::MAX);
                }
            }
            backing.release_swa_slot(self.swa_ring_slot);
        }

        // --- GDN slot releases (FR-4 hygiene, 2026-05-14 initial) ---
        if let Some(pool) = self.gdn_state_pool.as_ref() {
            if let Some(slot) = self.live_gdn_slot.take() {
                pool.dec_ref(slot);
            }
            for (_, slot) in self.pending_snapshots.drain(..) {
                pool.dec_ref(slot);
            }
        }

        // --- FA / MTP block releases (bug #4 + #5 fix, 2026-05-14) ---
        //
        // Release the session's +1 refcount on every unique BlockId
        // held in `fa_block_tables`. This is the session-side arm of
        // the ownership invariant documented on
        // `allocate_paged_blocks`: finalize's `pool.inc_ref` transfers
        // a +1 to the radix entry and Drop releases the session's +1.
        //
        // Symmetry with the radix `block_release` hook
        // (lib.rs:~656-674): dedup across ALL layers into a HashSet, then
        // `pool.free` once per unique id.
        //
        // P2 (§5.6a modulo ring): SWA-class layers (Gemma4) hold RING VALUES
        // (`P % S`, in `[0, S)`) — physical slot indices into the small SWA
        // slab, NOT pool BlockIds. They numerically COLLIDE with real FA ids,
        // so freeing them would corrupt the pool's refcounts (free an id the
        // session never owned). FIX: skip SWA-class ranks in the free loop —
        // only free FA-class real ids (MTP aliases the FA-class seq, so it is
        // covered by the FA ranks and intentionally NOT iterated separately to
        // avoid double-free).
        //
        // Sessions without a coord skip
        // this block entirely.
        if let Some(ref coord_arc) = self.coord {
            // Snapshot the per-rank SWA flag BEFORE borrowing `fa_block_tables`
            // (is_swa_rank borrows `&self`). Qwen / homogeneous → all-false →
            // every rank is FA → every id freed (unchanged).
            let n_ranks = self.fa_block_tables.as_ref().map(|t| t.len()).unwrap_or(0);
            let swa: Vec<bool> = (0..n_ranks).map(|r| self.is_swa_rank(r)).collect();
            if let Some(ref fa_tables) = self.fa_block_tables {
                if let Ok(mut g) = coord_arc.lock() {
                    let pool = g.pool_mut();
                    let mut seen: std::collections::HashSet<
                        laiath_cache::memory::BlockId,
                    > = std::collections::HashSet::new();
                    for (rank, layer) in fa_tables.iter().enumerate() {
                        // SWA ranks hold ring slot indices, not pool ids → skip.
                        if swa.get(rank).copied().unwrap_or(false) {
                            continue;
                        }
                        for &raw in layer {
                            let id = raw as laiath_cache::memory::BlockId;
                            if seen.insert(id) {
                                // Ignore error — `free` on a block
                                // whose refcount underflows would
                                // signal a caller-side double-release
                                // (orthogonal bug, not this path).
                                let _ = pool.free(id);
                            }
                        }
                    }
                } else {
                    tracing::warn!(
                        event = "session_drop_coord_poisoned",
                        "GpuSessionCache::drop could not acquire coord lock \
                         (poisoned); FA block refs will not be released"
                    );
                }
            }
        }

        // Dump the vram_tracker summary BEFORE the teardown `memtrace_free!`
        // calls below retag this session's bytes (Kv/Gdn/Mtp → Other).
        // Rust drop-glue runs this `Drop::drop` body before the struct's
        // own `DeviceBuffer` fields actually free, so a dump placed AFTER
        // the retags below would capture a mid-teardown snapshot: bytes
        // already reclassified into `Other` but not yet actually freed,
        // inflating `other` and under-reporting `Kv`/`Gdn`/`Mtp` at exactly
        // that instant. Dumping here instead captures the last steady-state
        // view where the per-tag classification is still faithful.
        crate::memtrace::install_summary_sink();
        crate::memtrace::summary();
        laiath_kernels::vram_tracker::dump_summary();

        // Symmetric frees so per-tag retag (Tag → Other) at drop matches
        // the per-tag retags issued at alloc time (fa_kv_init → Kv,
        // fa_block_tables_dev → Kv (paged mode only), gdn_init /
        // gdn_pertok_bf16 → Gdn, mtp_block_table_dev → Mtp, gated on the
        // MTP sub-pool actually having been present). Using a single
        // pooled `session_cache.drop` scope would route everything back
        // through Tag::Kv (catch-all) and leak gdn / mtp bytes — see
        // field doc on `memtrace_bytes_*`.
        memtrace_free!(scope = "session_cache.drop", bytes = self.memtrace_bytes_fa, device = "gpu");
        // Second Kv-tagged free, mirroring the paged-overlay's SECOND
        // Kv-tagged alloc (`fa_block_tables_dev`). Gated like the mtp
        // free below: `bump_per_tag_alloc`/`_free` bump `live_allocs`
        // unconditionally regardless of the byte count, so an
        // unconditional free here would fire even for caches built via
        // the non-paged `GpuSessionCache::from_session` (still reachable
        // in production — see `state.rs`'s non-paged fallback chunk-1
        // path), which never runs the paged overlay and so never fired
        // the matching alloc. That would falsely retag Kv → Other on
        // every non-paged drop, permanently inflating Kv's `live_allocs`
        // undercount by 1 per non-paged session — the same class of bug
        // this task fixes for Mtp.
        if self.memtrace_bytes_fa_block_tables > 0 {
            memtrace_free!(scope = "session_cache.fa_block_tables_dev", bytes = self.memtrace_bytes_fa_block_tables, device = "gpu");
        }
        memtrace_free!(scope = "session_cache.gdn_drop", bytes = self.memtrace_bytes_gdn, device = "gpu");
        // Gated: the paired alloc only fires when `backend.shared_mtp_pool`
        // is `Some` (MTP enabled). An unconditional free here would retag
        // Mtp → Other on EVERY drop, including MTP-disabled sessions that
        // never allocated — driving the Mtp tag's `live_allocs` counter
        // negative (unguarded `fetch_sub` wraps) over many sessions.
        if self.memtrace_bytes_mtp > 0 {
            memtrace_free!(scope = "session_cache.mtp_drop", bytes = self.memtrace_bytes_mtp, device = "gpu");
        }
        if let Some(b) = &self.gdn_replay_buf {
            memtrace_free!(scope = "session_cache.gdn_replay", bytes = b.memtrace_bytes, device = "gpu");
        }
        // GDN arenas leave only AFTER the `session_cache.gdn_drop` retag above:
        // when no spare is kept (iGPU: `dgpu_tiers_active()` false) the offer
        // drops them here, and the low-level free subtracts from Tag::Other.
        // Freed before the retag, that subtraction saturated Other at 0 (or
        // borrowed another owner's Other bytes) and the retag then left a
        // phantom of the arena size in Other (task 11-09 V03 DRAFT_RESIDENT).
        let key = (
            self._gdn_state_arena.as_ref().map_or(0, |b| b.len()),
            self._gdn_conv_arena.as_ref().map_or(0, |b| b.len()),
            self._gdn_state_bf16_arena.is_some(),
        );
        spare_gdn_arenas_offer(key, (
            self._gdn_state_arena.take(), self._gdn_conv_arena.take(),
            self._gdn_state_bf16_arena.take(), self._gdn_conv_bf16_arena.take(),
        ));
    }
}

/// DropKV window-ring index math (host-testable, no device). Keeps the last
/// `cap` rows pushed; `head` is the next slot to write.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct DropKvRingIdx {
    pub(crate) cap: usize,
    pub(crate) len: usize,
    pub(crate) head: usize,
    /// Rows offered to `push_rows` since the last `reset` (RT-32; counts offered rows, not retained).
    pub(crate) pushed: usize,
    /// Rows currently staged (verify rows awaiting `commit_staged` / `discard_staged`).
    pub(crate) staged: usize,
}

#[allow(dead_code)]
impl DropKvRingIdx {
    /// Staging capacity: k <= 8 per the `qwen_mtp_draft_size` clamp (state.rs:34-39) -> k + 1 verify rows (RT-04).
    pub(crate) const MAX_STAGE_ROWS: usize = 9;

    pub(crate) fn new(cap: usize) -> Self { Self { cap, len: 0, head: 0, pushed: 0, staged: 0 } }

    /// Account one `push_rows(rows)` call: returns the first retained source row and the slots for rows `[first, rows)`.
    pub(crate) fn offer(&mut self, rows: usize) -> (usize, Vec<usize>) {
        let take = rows.min(self.cap);
        self.pushed += rows;
        (rows - take, (0..take).map(|_| self.push_slot()).collect())
    }

    pub(crate) fn stage(&mut self, rows: usize) -> Result<(), String> {
        if rows > Self::MAX_STAGE_ROWS { return Err(format!("dropkv stage_rows rows={rows} > {}", Self::MAX_STAGE_ROWS)); }
        self.staged = rows;
        Ok(())
    }

    /// Validate `n <= staged` (the caller then pushes rows `[0, n)` of the staging buffer and clears `staged`).
    pub(crate) fn take_staged(&mut self, n: usize) -> Result<(), String> {
        if n > self.staged { return Err(format!("dropkv commit_staged n={n} > staged={}", self.staged)); }
        Ok(())
    }

    /// Slot for the next row; advances head and len (saturating at cap).
    pub(crate) fn push_slot(&mut self) -> usize {
        let s = self.head;
        self.head = (self.head + 1) % self.cap;
        if self.len < self.cap { self.len += 1; }
        s
    }

    /// Slot of the i-th oldest retained row (0 = oldest), i < len.
    pub(crate) fn chrono_slot(&self, i: usize) -> usize {
        (self.head + self.cap - self.len + i) % self.cap
    }

    pub(crate) fn reset(&mut self) { self.len = 0; self.head = 0; self.pushed = 0; self.staged = 0; }
}

/// DropKV window ring (plan.md C-7): per FA rank, the last <= 8 rows of Q (post-norm,
/// post-RoPE; SDP input) and a (SDP output before the gate), f32 `[8, n_heads*head_dim]`.
#[cfg(feature = "sycl")]
pub struct DropKvRing {
    q: Vec<DeviceBuffer<f32>>,
    a: Vec<DeviceBuffer<f32>>,
    /// Verify-row staging `[MAX_STAGE_ROWS, row]` f32 per rank.
    sq: Vec<DeviceBuffer<f32>>,
    sa: Vec<DeviceBuffer<f32>>,
    idx: Vec<DropKvRingIdx>,
    row: usize,
}

#[cfg(feature = "sycl")]
impl DropKvRing {
    pub const WINDOW: usize = 8;
    /// k <= 8 per the `qwen_mtp_draft_size` clamp (state.rs:34-39) -> up to 9 verify rows (RT-04).
    pub const MAX_STAGE_ROWS: usize = DropKvRingIdx::MAX_STAGE_ROWS;

    pub fn new(gpu: &GpuDevice, n_fa_ranks: usize, row_elems: usize) -> Result<Self> {
        let mut q = Vec::with_capacity(n_fa_ranks);
        let mut a = Vec::with_capacity(n_fa_ranks);
        let mut sq = Vec::with_capacity(n_fa_ranks);
        let mut sa = Vec::with_capacity(n_fa_ranks);
        for _ in 0..n_fa_ranks {
            q.push(gpu.alloc::<f32>(Self::WINDOW * row_elems)?);
            a.push(gpu.alloc::<f32>(Self::WINDOW * row_elems)?);
            sq.push(gpu.alloc::<f32>(Self::MAX_STAGE_ROWS * row_elems)?);
            sa.push(gpu.alloc::<f32>(Self::MAX_STAGE_ROWS * row_elems)?);
        }
        Ok(Self { q, a, sq, sa, idx: vec![DropKvRingIdx::new(Self::WINDOW); n_fa_ranks], row: row_elems })
    }

    /// Push the last `min(WINDOW, rows)` rows of the `[rows, row]` buffers `src_q` / `src_a`
    /// into rank `rank`'s ring. `*_bf16` = the buffer holds bf16 (u16) rows, widened to f32.
    pub fn push_rows(
        &mut self, rank: usize, src_q: *const u8, q_bf16: bool, src_a: *const u8, a_bf16: bool, rows: usize,
    ) -> Result<()> {
        let (first, slots) = self.idx[rank].offer(rows);
        for (r, slot) in (first..rows).zip(slots) {
            let off = slot * self.row;
            for (src, bf16, dst) in [(src_q, q_bf16, &mut self.q[rank]), (src_a, a_bf16, &mut self.a[rank])] {
                let rc = unsafe {
                    if bf16 {
                        laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                            (src as *const u16).add(r * self.row), dst.as_mut_ptr().add(off), self.row as i32)
                    } else {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            dst.as_mut_ptr().add(off) as *mut u8,
                            (src as *const f32).add(r * self.row) as *const u8, (self.row * 4) as i64)
                    }
                };
                if rc != 0 { anyhow::bail!("dropkv ring push failed rank={rank} row={r} rc={rc}"); }
            }
        }
        Ok(())
    }

    /// Stage `rows` (<= MAX_STAGE_ROWS) verify rows of the `[rows, row]` buffers into rank `rank`'s
    /// staging buffers without touching the ring.
    pub fn stage_rows(
        &mut self, rank: usize, src_q: *const u8, q_bf16: bool, src_a: *const u8, a_bf16: bool, rows: usize,
    ) -> Result<()> {
        self.idx[rank].stage(rows).map_err(|e| anyhow::anyhow!(e))?;
        for r in 0..rows {
            let off = r * self.row;
            for (src, bf16, dst) in [(src_q, q_bf16, &mut self.sq[rank]), (src_a, a_bf16, &mut self.sa[rank])] {
                let rc = unsafe {
                    if bf16 {
                        laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                            (src as *const u16).add(off), dst.as_mut_ptr().add(off), self.row as i32)
                    } else {
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            dst.as_mut_ptr().add(off) as *mut u8,
                            (src as *const f32).add(off) as *const u8, (self.row * 4) as i64)
                    }
                };
                if rc != 0 { self.idx[rank].staged = 0; anyhow::bail!("dropkv ring stage failed rank={rank} row={r} rc={rc}"); }
            }
        }
        Ok(())
    }

    /// Push the first `n` staged rows (the committed ones) of every rank into the ring (keeps the newest
    /// min(8, n)); Err if any rank staged fewer than `n`. Staged count is 0 afterwards.
    pub fn commit_staged(&mut self, n: usize) -> Result<()> {
        for (rank, i) in self.idx.iter_mut().enumerate() {
            i.take_staged(n).map_err(|e| anyhow::anyhow!("rank {rank}: {e}"))?;
        }
        for rank in 0..self.idx.len() {
            let (pq, pa) = (self.sq[rank].as_ptr() as *const u8, self.sa[rank].as_ptr() as *const u8);
            self.push_rows(rank, pq, false, pa, false, n)?;
            self.idx[rank].staged = 0;
        }
        Ok(())
    }

    /// Drop the staged rows of every rank (ring and `pushed` unchanged).
    pub fn discard_staged(&mut self) { for i in &mut self.idx { i.staged = 0; } }

    /// Rows offered to `push_rows` for `rank` since the last reset (RT-32).
    pub fn pushed(&self, rank: usize) -> usize { self.idx[rank].pushed }

    /// Rows currently held for `rank`.
    pub fn len(&self, rank: usize) -> usize { self.idx[rank].len }

    /// Slot of the i-th oldest row of `rank` (0 = oldest) in `q_buf` / `a_buf`.
    pub fn chrono_slot(&self, rank: usize, i: usize) -> usize { self.idx[rank].chrono_slot(i) }

    pub fn q_buf(&self, rank: usize) -> &DeviceBuffer<f32> { &self.q[rank] }
    pub fn a_buf(&self, rank: usize) -> &DeviceBuffer<f32> { &self.a[rank] }

    /// Empty every rank (new request / after eviction rounds as the caller decides).
    pub fn reset(&mut self) { for i in &mut self.idx { i.reset(); } }
}

/// DropKV per-round device buffers (plan.md "C-3/C-4 landed"), allocated once per cache with
/// `cap = session.max_context` and reused by every rank and every round.
#[cfg(feature = "sycl")]
pub struct DropKvRoundBufs {
    /// KD1 output `[n_kv, cap]` (row g at `g * kv_len`).
    pub scores: DeviceBuffer<f32>,
    /// KD1 scratch, `ceil(laiath_dropkv_score_scratch_bytes(cap, n_kv) / 4)` f32.
    pub scratch: DeviceBuffer<f32>,
    /// KD2 moves `[n_kv * cap, 3]` i32 `(kv_head, src, dst)`.
    pub moves: DeviceBuffer<i32>,
    /// Chronological window staging `[8, n_heads * head_dim]` f32.
    pub q_stage: DeviceBuffer<f32>,
    pub a_stage: DeviceBuffer<f32>,
    pub cap: usize,
}

#[cfg(feature = "sycl")]
impl DropKvRoundBufs {
    pub fn new(gpu: &GpuDevice, cap: usize, n_kv: usize, n_heads: usize, head_dim: usize) -> Result<Self> {
        let scratch_bytes = laiath_kernels::elementwise_q4_0::laiath_dropkv_score_scratch_bytes(cap as i32, n_kv as i32);
        Ok(Self {
            scores: gpu.alloc::<f32>(n_kv * cap)?,
            scratch: gpu.alloc::<f32>(scratch_bytes.div_ceil(4).max(1))?,
            moves: gpu.alloc::<i32>(3 * n_kv * cap)?,
            q_stage: gpu.alloc::<f32>(DropKvRing::WINDOW * n_heads * head_dim)?,
            a_stage: gpu.alloc::<f32>(DropKvRing::WINDOW * n_heads * head_dim)?,
            cap,
        })
    }
}

/// Real FA-class bytes of one pool block on a heterogeneous (SWA + FA) pool; None when no rank is SWA.
/// K+V, bf16 (`DeviceBuffer<u16>` backing): `stride * page_size * 2 * 2` per FA rank.
pub fn fa_class_block_bytes(per_layer_kv_strides: &[usize], is_swa: &[bool], page_size: usize) -> Option<usize> {
    if page_size == 0 || !is_swa.iter().any(|&s| s) {
        return None;
    }
    Some(
        per_layer_kv_strides
            .iter()
            .zip(is_swa.iter())
            .filter(|&(_, &swa)| !swa)
            .map(|(&stride, _)| stride * page_size * 2 * 2)
            .sum(),
    )
}

/// Ranks that take the radix-hit COW partial-tail copy into the shared pool block: the FA
/// (non-SWA) ranks of the `n` block-table ranks. SWA ranks hold ring slots in a per-session
/// slab, and their partial page comes from the SWA window restore. Empty = no rank installs
/// the partial pool block (it would leak).
pub fn cow_tail_copy_ranks(n: usize, is_swa: &[bool]) -> Vec<usize> {
    (0..n).filter(|&r| !is_swa.get(r).copied().unwrap_or(false)).collect()
}

/// FA-class block bytes of a shared KV backing; None when no layer is SWA (same rule as the GpuSessionCache method).
#[cfg(feature = "sycl")]
pub fn backing_fa_class_block_bytes(backing: &crate::model::shared_kv_backing::SharedKvBacking) -> Option<usize> {
    let strides: Vec<usize> = (0..backing.num_layers).map(|r| backing.kv_stride_for(r)).collect();
    let swa: Vec<bool> = (0..backing.num_layers).map(|r| backing.is_swa_layer(r)).collect();
    fa_class_charge_bytes(fa_class_block_bytes(&strides, &swa, backing.page_size), backing.pool_block_bytes)
}

/// Per-block radix charge on an SWA pool (RV-4): the KV pool's real per-block bytes
/// (`BlockPool::block_size_bytes`, the pin budget unit, which carries the MTP / draft
/// factor) when installed, else the bf16 K+V FA-class formula. `None` (no SWA rank)
/// stays `None`, so a homogeneous pool keeps the legacy charge.
pub fn fa_class_charge_bytes(fa_formula: Option<usize>, pool_block_bytes: Option<usize>) -> Option<usize> {
    fa_formula.map(|formula| pool_block_bytes.unwrap_or(formula))
}

/// Charge of a radix entry: legacy when fa_block_bytes is None, else distinct ids over all block_refs x bytes.
pub fn radix_entry_kv_bytes(
    block_refs: &[Vec<laiath_cache::memory::BlockId>],
    fa_block_bytes: Option<usize>,
    legacy: usize,
) -> usize {
    match fa_block_bytes {
        None => legacy,
        Some(bytes) => {
            let distinct: std::collections::HashSet<laiath_cache::memory::BlockId> =
                block_refs.iter().flatten().copied().collect();
            distinct.len() * bytes
        }
    }
}

#[cfg(test)]
mod ladder_tests {
    use super::{
        DropKvRingIdx, gdn_bucket_of, gdn_commit_action, select_ladder_evictions, select_recent_evictions,
        select_snapshot_evictions, select_uniform_evictions, uniform_evict_one, GdnCommit,
        GdnSnapshotPolicy,
    };

    /// Mirror of the capture-time ladder step: returns the evicted position.
    fn ladder_step(
        pending: &mut Vec<usize>,
        cap: usize,
        tip: usize,
        policy: GdnSnapshotPolicy,
        protected: Option<usize>,
    ) -> Option<usize> {
        let mut ev = None;
        if pending.len() >= cap {
            let idx = match policy {
                GdnSnapshotPolicy::UniformPrefix => uniform_evict_one(pending, tip, protected),
                GdnSnapshotPolicy::Recent => (0..pending.len())
                    .filter(|i| protected != Some(*i))
                    .min_by_key(|&i| pending[i]),
                GdnSnapshotPolicy::Geometric => {
                    let mut all = pending.clone();
                    all.push(tip);
                    select_snapshot_evictions(&all, cap, tip, policy)
                        .into_iter()
                        .filter(|&i| i < pending.len() && protected != Some(i))
                        .next_back()
                }
            };
            if let Some(i) = idx {
                ev = Some(pending.remove(i));
            }
        }
        pending.push(tip);
        ev
    }

    fn run_captures(
        tips: &[usize],
        cap: usize,
        policy: GdnSnapshotPolicy,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut pending = Vec::new();
        let mut evicted = Vec::new();
        for &t in tips {
            if let Some(e) = ladder_step(&mut pending, cap, t, policy, None) {
                evicted.push(e);
            }
        }
        (pending, evicted)
    }

    fn chunk_tips(p: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (1..).map(|i| i * 4096).take_while(|&t| t < p).collect();
        v.push(p);
        v
    }

    #[test]
    fn uniform_worked_table() {
        let (r, e) = run_captures(&chunk_tips(20800), 4, GdnSnapshotPolicy::UniformPrefix);
        assert_eq!(r, vec![8192, 12288, 16384, 20800]);
        assert_eq!(e, vec![4096, 20480]);
        let (r, e) = run_captures(&chunk_tips(44500), 4, GdnSnapshotPolicy::UniformPrefix);
        assert_eq!(e, vec![4096, 12288, 20480, 28672, 32768, 8192, 40960]);
        let mut r = r;
        r.sort();
        assert_eq!(r, vec![16384, 24576, 36864, 44500]);
        let pos: Vec<usize> = (1..=32).map(|i| i * 4096).collect();
        let ev = select_uniform_evictions(&pos, 4, 131072);
        let mut kept: Vec<usize> = (0..pos.len()).filter(|i| !ev.contains(i)).map(|i| pos[i]).collect();
        kept.sort();
        assert_eq!(kept, vec![32768, 65536, 98304, 131072]);
    }

    #[test]
    fn recent_worked_table() {
        let (mut r, _) = run_captures(&chunk_tips(44500), 4, GdnSnapshotPolicy::Recent);
        r.sort();
        assert_eq!(r, vec![32768, 36864, 40960, 44500]);
    }

    #[test]
    fn uniform_batch_equals_repeated() {
        let pos: Vec<usize> = vec![4096, 8192, 12288, 16384, 20480, 24576, 28672, 44500];
        for keep in 1..=7 {
            let batch = select_uniform_evictions(&pos, keep, 44500);
            let mut alive: Vec<usize> = (0..pos.len() - 1).collect();
            let mut rep = Vec::new();
            while alive.len() + 1 > keep {
                let vals: Vec<usize> = alive.iter().map(|&i| pos[i]).collect();
                rep.push(alive.remove(uniform_evict_one(&vals, 44500, None).unwrap()));
            }
            rep.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(batch, rep, "keep={keep}");
            assert!(batch.windows(2).all(|w| w[0] > w[1]));
        }
    }

    #[test]
    fn uniform_protects_tip_and_anchor() {
        let pos = vec![4096usize, 8192, 12288, 16384, 20480];
        // anchor = idx 0 (would otherwise be evicted first)
        assert_eq!(uniform_evict_one(&pos[..4], 20480, Some(0)).map(|i| pos[i]), Some(8192));
        assert_ne!(uniform_evict_one(&pos[..4], 20480, None), Some(4));
        assert_eq!(uniform_evict_one(&[4096], 8192, Some(0)), None);
        // position beyond tip must not panic
        assert!(uniform_evict_one(&[4096, 9000], 8192, None).is_some());
        let ev = select_uniform_evictions(&pos, 2, 20480);
        assert!(!ev.contains(&4), "tip index evicted");
    }

    #[test]
    fn mixed_policy_sequence() {
        let pols = [
            GdnSnapshotPolicy::Geometric,
            GdnSnapshotPolicy::Recent,
            GdnSnapshotPolicy::UniformPrefix,
        ];
        let cap = 4;
        let mut pending = Vec::new();
        for (n, t) in (1..=24usize).map(|i| i * 4096).enumerate() {
            let pol = pols[n % 3];
            let before = pending.len();
            let ev = ladder_step(&mut pending, cap, t, pol, None);
            assert!(pending.len() <= cap, "step {n}");
            assert_eq!(ev.is_some(), before >= cap, "step {n}");
            if pol == GdnSnapshotPolicy::Recent {
                if let Some(e) = ev {
                    assert!(pending.iter().all(|&p| p >= e), "recent evicts lowest");
                }
            }
            assert!(pending.contains(&t));
        }
    }

    #[test]
    fn uniform_cap_rows() {
        for k in [1usize, 2, 4] {
            for anchored in [false, true] {
                let mut pending: Vec<usize> = Vec::new();
                let (mut captures, mut evicted) = (0usize, 0usize);
                for t in (1..=20usize).map(|i| i * 4096) {
                    // anchor = the lowest retained element (needs k >= 2)
                    let prot = if anchored && k >= 2 && !pending.is_empty() {
                        (0..pending.len()).min_by_key(|&i| pending[i])
                    } else {
                        None
                    };
                    if ladder_step(&mut pending, k, t, GdnSnapshotPolicy::UniformPrefix, prot).is_some() {
                        evicted += 1;
                    }
                    captures += 1;
                    assert!(pending.len() <= k.max(1), "k={k} anchored={anchored}");
                }
                assert_eq!(evicted, captures - pending.len(), "k={k} anchored={anchored}");
                if anchored && k >= 2 {
                    assert!(pending.contains(&4096), "anchor kept k={k}");
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cow_tail_copy_ranks_skips_swa() {
        // Inkling-like mixed pool: SWA ranks take no COW copy, FA ranks do.
        let swa = [true, true, false, true, false];
        assert_eq!(super::cow_tail_copy_ranks(5, &swa), vec![2, 4]);
        // Homogeneous (no flags, e.g. Qwen): every rank copies, as before.
        assert_eq!(super::cow_tail_copy_ranks(3, &[]), vec![0, 1, 2]);
        // All-SWA pool: nobody installs the partial pool block -> caller must refuse.
        assert!(super::cow_tail_copy_ranks(2, &[true, true]).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_ring_stage_commit() {
        // Host mirror of DropKvRing: slot contents are row ids (prior live rows 0..5, committed rows 100 + r).
        const W: usize = 8;
        for m in 1..=DropKvRingIdx::MAX_STAGE_ROWS {
            for n in 1..=m {
                let mut ring = DropKvRingIdx::new(W);
                let mut slots = [usize::MAX; W];
                let (first, sl) = ring.offer(5);
                for (r, s) in (first..5).zip(sl) { slots[s] = r; }
                assert_eq!(ring.pushed, 5);
                ring.stage(m).unwrap();
                assert_eq!(ring.staged, m);
                // staging alone leaves ring and pushed unchanged
                assert_eq!((ring.len, ring.pushed), (5, 5));
                ring.take_staged(n).unwrap();
                let (first, sl) = ring.offer(n);
                ring.staged = 0;
                for (r, s) in (first..n).zip(sl) { slots[s] = 100 + r; }
                assert_eq!(ring.pushed, 5 + n);
                assert_eq!(ring.len, (5 + n.min(W)).min(W));
                let got: Vec<usize> = (0..ring.len).map(|i| slots[ring.chrono_slot(i)]).collect();
                let mut want: Vec<usize> = (0..5).chain((n - n.min(W)..n).map(|r| 100 + r)).collect();
                let skip = want.len().saturating_sub(W);
                want.drain(..skip);
                assert_eq!(got, want, "m={m} n={n}");
                assert_eq!(ring.staged, 0);
                assert!(ring.take_staged(1).is_err(), "commit without restage must fail");
                ring.reset();
                assert_eq!((ring.pushed, ring.len, ring.staged), (0, 0, 0));
            }
        }
        // over-capacity stage and over-commit are errors; discard leaves ring and pushed unchanged
        let mut ring = DropKvRingIdx::new(W);
        assert!(ring.stage(10).is_err());
        ring.offer(3);
        ring.stage(4).unwrap();
        assert!(ring.take_staged(5).is_err());
        ring.staged = 0; // discard_staged
        assert_eq!((ring.len, ring.pushed, ring.staged), (3, 3, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_tables_48_ranks() {
        // Inkling-2 application order: 8 global ranks (every 6th), 40 SWA ranks; S = 24 ring blocks, 2 ring slots.
        let n = crate::model::arch::inkling2_loop::kv::N_SLOTS;
        let swa: Vec<bool> = (0..n).map(|r| r % 6 != 5).collect();
        let n_swa = swa.iter().filter(|&&b| b).count();
        assert_eq!((n, n_swa), (48, 40), "48 ranks, 40 SWA");
        let s = 24usize;
        let swa_s: Vec<usize> = vec![s; n];
        let max_ctx = 8192usize;
        let page = 64usize;
        let table_len = super::paged_table_blocks(max_ctx, page);
        assert_eq!(table_len, max_ctx / page + 1, "ceil(max_ctx/64) + 1 headroom page");
        let fa_ids: Vec<i32> = (100..100 + 70).collect();
        for slot in [0usize, 1] {
            let t = super::cold_rank_tables(&swa, &swa_s, slot, fa_ids.len(), &fa_ids);
            assert_eq!(t.len(), 48);
            for (rank, tab) in t.iter().enumerate() {
                if swa[rank] {
                    let want: Vec<i32> = (0..fa_ids.len()).map(|p| (slot * s + p % s) as i32).collect();
                    assert_eq!(tab, &want, "SWA rank {rank} slot {slot}: slot*24 + p%24");
                } else {
                    assert_eq!(tab, &fa_ids, "global rank {rank} shares the fa id set");
                }
            }
            let globals: Vec<&Vec<i32>> = t.iter().zip(&swa).filter(|(_, w)| !**w).map(|(x, _)| x).collect();
            assert_eq!(globals.len(), 8);
            assert!(globals.windows(2).all(|w| w[0] == w[1]), "the 8 global ranks hold one id set");
        }
        // Positive control: with a wrong modulus the SWA expectation above fails.
        let bad = super::cold_rank_tables(&swa, &vec![s + 1; n], 1, 70, &fa_ids);
        let want: Vec<i32> = (0..70).map(|p| (s + p % s) as i32).collect();
        assert_ne!(bad[0], want, "control: a modulus of 25 differs from the 24-ring table");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="dropkv", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dropkv_ring_push_reset() {
        let mut r = DropKvRingIdx::new(8);
        let mut total = 0usize;
        // chunked pushes keep the last min(8, n) rows; row ids are written to slots
        let mut slots = [usize::MAX; 8];
        let mut next_id = 0usize;
        for chunk in [5usize, 3, 20, 1, 8] {
            let take = chunk.min(8);
            next_id += chunk - take; // rows skipped by push_rows
            for _ in 0..take { let s = r.push_slot(); slots[s] = next_id; next_id += 1; }
            total += chunk;
            assert_eq!(r.len, total.min(8));
            let got: Vec<usize> = (0..r.len).map(|i| slots[r.chrono_slot(i)]).collect();
            let want: Vec<usize> = (total - r.len..total).collect();
            assert_eq!(got, want, "after chunk {chunk}");
        }
        r.reset();
        assert_eq!((r.len, r.head), (0, 0));
        let s = r.push_slot();
        assert_eq!((s, r.len, r.chrono_slot(0)), (0, 1, 0));
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_history_pair_short_restore() {
        use super::{ple_history_from_pair, ple_history_pair};
        use crate::model::arch::qwen4exp_ple::{ple_row_ids, PleParams, PLE_N_HEADS};
        let mut offs = [0u64; PLE_N_HEADS];
        let mut vocab = [0u64; PLE_N_HEADS];
        for h in 0..PLE_N_HEADS {
            vocab[h] = 20_000_003 + 10 * h as u64;
            offs[h] = if h == 0 { 0 } else { offs[h - 1] + vocab[h - 1] };
        }
        let p = PleParams {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            eos_token_id: 248044,
            image_token_id: 248056,
            layer_multipliers: [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9],
            head_offsets: offs,
            head_vocab_sizes: vocab,
        };
        // a one-token history restores as one token, not [0, 7]
        let short = ple_history_from_pair(ple_history_pair(&[7]));
        assert_eq!(short, vec![7]);
        assert_eq!(ple_row_ids(&short, &p), ple_row_ids(&[7], &p));
        // positive control: the old zero padding would read token 0 as a real predecessor
        assert_ne!(ple_row_ids(&[0, 7], &p), ple_row_ids(&[7], &p));
        // empty history and a full pair
        assert!(ple_history_from_pair(ple_history_pair(&[])).is_empty());
        assert_eq!(ple_history_from_pair(ple_history_pair(&[5, 7])), vec![5, 7]);
        assert_eq!(ple_history_from_pair(ple_history_pair(&[1, 5, 7])), vec![5, 7]);
    }

    /// C-D / R5: a radix hit that lands inside or after an image span restores the 2-token PLE history as the RAW
    /// token ids (the image pad id keeps its own PLE row), so the replayed tail gets the PLE rows of the cold prefill.
    /// Positive control: a history carrying the radix key view's synthetic image ids gives different rows.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_radix_replay_ple_history_across_image() {
        use super::{ple_history_from_pair, ple_history_pair};
        use crate::model::arch::qwen4exp_ple::{ple_row_ids, PleParams, PLE_N_HEADS};
        let mut offs = [0u64; PLE_N_HEADS];
        let mut vocab = [0u64; PLE_N_HEADS];
        for h in 0..PLE_N_HEADS {
            vocab[h] = 20_000_003 + 10 * h as u64;
            offs[h] = if h == 0 { 0 } else { offs[h - 1] + vocab[h - 1] };
        }
        let p = PleParams {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            eos_token_id: 248044,
            image_token_id: 248056,
            layer_multipliers: [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9],
            head_offsets: offs,
            head_vocab_sizes: vocab,
        };
        const PAD: u32 = 248056;
        // text, an 8-row image span, text
        let mut toks: Vec<u32> = vec![10, 11, 12];
        toks.extend(std::iter::repeat(PAD).take(8));
        toks.extend([20, 21, 22]);
        // snap positions: inside the span past the 4 synthetic rows, right after the span, after the trailer
        for snap in [3 + 6, 3 + 8, 3 + 9] {
            let restored = ple_history_from_pair(ple_history_pair(&toks[..snap]));
            assert_eq!(restored, toks[snap - 2..snap].to_vec(), "snap={snap}");
            for i in snap..toks.len() {
                let mut ids = restored.clone();
                ids.extend_from_slice(&toks[snap..=i]);
                assert_eq!(ple_row_ids(&ids, &p), ple_row_ids(&toks[..=i], &p), "snap={snap} i={i}");
            }
        }
        // positive control: the radix key view's synthetic id in the history changes the rows after the snap
        let snap = 3 + 6;
        let mut bad = ple_history_from_pair(ple_history_pair(&toks[..snap]));
        bad[1] = (1u32 << 31) | 0x1234;
        let mut ids = bad;
        ids.push(toks[snap]);
        assert_ne!(ple_row_ids(&ids, &p), ple_row_ids(&toks[..=snap], &p));
    }

    #[test]
    fn gdn_commit_action_table() {
        for (width, last) in [(6usize, 5usize), (2, 1)] {
            for accept in 0..=last {
                let a = gdn_commit_action(accept, width);
                println!("GDN_COMMIT accept={accept} width={width} -> {a:?}");
                if accept < last {
                    assert_eq!(a, GdnCommit::Replay { n_tokens: accept + 1 });
                } else {
                    assert_eq!(a, GdnCommit::Swap);
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn gdn_commit_action_accept_ge_width_panics() {
        let _ = gdn_commit_action(6, 6);
    }

    // Apply a descending-sorted evict-index list to a position vector,
    // returning the surviving positions (sorted ascending) — mirrors how
    // `trim_resident_snapshots_to` removes by index.
    fn survivors(positions: &[usize], keep: usize, tip: usize) -> Vec<usize> {
        let ev = select_ladder_evictions(positions, keep, tip);
        // descending order so removal is shift-safe
        for w in ev.windows(2) {
            assert!(w[0] > w[1], "evict indices must be strictly descending: {ev:?}");
        }
        let mut v = positions.to_vec();
        for &i in &ev {
            v.remove(i);
        }
        v.sort_unstable();
        v
    }

    #[test]
    fn evicts_down_to_keep() {
        let positions = vec![4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768];
        let tip = 32768;
        for keep in [1usize, 2, 4, 6] {
            let s = survivors(&positions, keep, tip);
            assert_eq!(s.len(), keep, "keep={keep} → survivors {s:?}");
        }
    }

    #[test]
    fn noop_when_already_at_or_below_cap() {
        let positions = vec![4096, 8192, 12288];
        assert!(select_ladder_evictions(&positions, 6, 12288).is_empty());
        assert!(select_ladder_evictions(&positions, 3, 12288).is_empty());
    }

    #[test]
    fn keep_is_geometric_not_top_n() {
        // 8 uniform snaps, keep 4. A naive "keep highest 4" would retain
        // {20480, 24576, 28672, 32768} (only the last 37%). The geometric
        // bucket must instead spread survivors across the prefix, anchoring
        // at least one DEEP snap (pos <= tip/2) for partial-prefix reuse.
        let positions = vec![4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768];
        let tip = 32768;
        let s = survivors(&positions, 4, tip);
        assert_eq!(s.len(), 4);
        // The tip must always survive (bucket k-1, largest pos).
        assert!(s.contains(&32768), "tip must survive: {s:?}");
        // At least one deep snap (<= tip/2 = 16384) must survive — this is
        // the property a top-N sort would violate.
        assert!(
            s.iter().any(|&p| p <= tip / 2),
            "a deep snap (<= {}) must survive geometric trim, got {s:?}",
            tip / 2,
        );
        // Survivors must straddle more than just the tip quarter.
        let spread = s.iter().max().unwrap() - s.iter().min().unwrap();
        assert!(spread >= tip / 2, "survivors too clustered: {s:?} spread={spread}");
    }

    #[test]
    fn bucket_classifier_tip_skewed() {
        // k=4: tip bucket is 3, deepest is 0. Distances double per step.
        let tip = 32768;
        assert_eq!(gdn_bucket_of(32768, tip, 4), 3); // dist 0 → tip bucket
        assert_eq!(gdn_bucket_of(4096, tip, 4), 0); // dist 28672 > tip/2 → deepest
        // Monotonic: deeper position → lower-or-equal bucket index.
        let mut last = 4;
        for &p in &[32768usize, 28672, 24576, 20480, 16384, 8192, 4096] {
            let b = gdn_bucket_of(p, tip, 4);
            assert!(b <= last, "bucket must be non-increasing as pos drops");
            last = b;
        }
    }

    #[test]
    fn deterministic() {
        let positions = vec![4096, 8192, 12288, 16384, 20480, 24576];
        let a = select_ladder_evictions(&positions, 3, 24576);
        let b = select_ladder_evictions(&positions, 3, 24576);
        assert_eq!(a, b, "selection must be deterministic");
    }

    // ---- `recent` policy (select_recent_evictions) ----
    // Multi-turn retention: keep the `keep` HIGHEST positions, evict the
    // lowest. Returns evict indices DESCENDING (safe `remove` order).

    #[test]
    fn recent_keeps_highest_evicts_lowest() {
        let pos = [7168usize, 56320, 56832]; // keep=2 → survive 56320,56832
        assert_eq!(select_recent_evictions(&pos, 2), vec![0],
            "recent must evict the lowest pos (7168 at idx0)");
    }

    #[test]
    fn recent_unsorted_input_picks_lowest_by_value() {
        let pos = [56832usize, 7168, 56320]; // keep=2 → evict 7168 at idx1
        assert_eq!(select_recent_evictions(&pos, 2), vec![1],
            "lowest-pos element is idx1 regardless of input order");
    }

    #[test]
    fn recent_evict_indices_descending() {
        let pos = [1000usize, 4000, 2000, 3000]; // keep=1 → survive 4000(idx1)
        assert_eq!(select_recent_evictions(&pos, 1), vec![3, 2, 0],
            "evict idx of {{1000,2000,3000}} returned descending");
    }

    #[test]
    fn recent_boundary_keep_zero_and_full() {
        let pos = [10usize, 20, 30];
        assert_eq!(select_recent_evictions(&pos, 0), vec![2, 1, 0]); // evict all
        assert!(select_recent_evictions(&pos, 3).is_empty());        // keep==n
        assert!(select_recent_evictions(&pos, 5).is_empty());        // keep>n
    }

    #[test]
    fn recent_vs_geometric_diverge_on_multiturn_shape() {
        // The WL-11 multi-turn shape: deep anchor + tip cluster. `recent` must
        // KEEP the tip (56832); the geometric ladder is free to keep the deep
        // anchor. This is the exact divergence that deepens the s4t10 ceiling.
        let pos = [7168usize, 56320, 56832];
        let recent_ev = select_recent_evictions(&pos, 1); // keep 1
        assert!(!recent_ev.contains(&2), "recent must KEEP the tip snapshot (idx2=56832)");
        assert_eq!(recent_ev, vec![1, 0]);
    }
}

// red-team review (blocking issue 1): regression coverage for
// `resolve_mtp_bp_reserve_cap`'s wiring — no live MTP backing must always
// yield 0 regardless of env/arch, a live backing must resolve the same
// `LAIATH_PREFILL_CHUNK_SIZE`-else-arch-default chunk cap that
// `from_session_with_paged` and `mtp_prefill_soa_batched` already use, and a
// non-positive/unparseable env override must fall through to the arch
// default rather than being taken literally (mirrors
// `mtp_qwen::parse_positive_chunk_size_env`'s own zero/garbage handling).
#[cfg(test)]
mod retention_tests {
    use super::{
        cap_rungs_to_k, finalize_protected, ladder_capture_step, max_boundary_snaps_for,
        seed_from_matched, select_cap_evictions, CaptureStep, GdnSlotRefs, GdnSnapshotPolicy,
    };
    use super::{boundary_cap_from, k_share, k_warm, WarmCounter};
    use laiath_cache::GdnSlotId;
    use std::cell::RefCell;
    use std::collections::HashMap;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn k_warm_rows() {
        assert_eq!(k_warm(4, 14, 1), 4);
        assert_eq!(k_warm(4, 6, 1), 3);
        assert_eq!(k_warm(10, 10, 3), 1);
        assert_eq!(k_warm(4, 14, 8), 1);
        assert_eq!(k_warm(4, 14, 0), 4);
        // Cold share (V07: 7 slots, reserved 5 -> region 2 at mc = 4: one rung per session).
        assert_eq!(k_share(2, 2, 4), 1);
        assert_eq!(k_share(4, 11, 4), 2);
        assert_eq!(k_share(4, 14, 1), 4);
        assert_eq!(k_share(4, 14, 0), 4);
        let c = WarmCounter::new();
        let _g = c.enter();
        assert_eq!(c.eval(4, 6), 3);
        assert_eq!(c.eval(4, 6), 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn warm_guard_balanced_on_drop() {
        let c = WarmCounter::new();
        // finalize / cancel: guard dropped normally.
        let g1 = c.enter();
        let g2 = c.enter();
        assert_eq!(c.active(), 2);
        drop(g1);
        drop(g2);
        assert_eq!(c.active(), 0);
        // panic unwind drop.
        let c2 = c.clone();
        let r = std::panic::catch_unwind(move || {
            let _g = c2.enter();
            panic!("unwind");
        });
        assert!(r.is_err());
        assert_eq!(c.active(), 0);
    }

    const POLICIES: [GdnSnapshotPolicy; 3] = [
        GdnSnapshotPolicy::Geometric,
        GdnSnapshotPolicy::Recent,
        GdnSnapshotPolicy::UniformPrefix,
    ];

    /// Ledger keyed on `GdnSlotId.0`; `inc_ref` / `dec_ref` panic at ref 0 (#1468 class).
    #[derive(Default)]
    pub(super) struct FakeRefs {
        refs: RefCell<HashMap<u32, u32>>,
        incs: RefCell<Vec<u32>>,
        decs: RefCell<Vec<u32>>,
    }

    impl FakeRefs {
        pub(super) fn set(&self, s: u32, n: u32) {
            self.refs.borrow_mut().insert(s, n);
        }
        fn get(&self, s: u32) -> u32 {
            *self.refs.borrow().get(&s).unwrap_or(&0)
        }
        /// Rungs at `positions`, slot id = position, ref 1 each.
        fn rungs(&self, positions: &[usize]) -> Vec<(usize, GdnSlotId)> {
            positions
                .iter()
                .map(|&p| {
                    let id = p as u32;
                    self.set(id, 1);
                    (p, GdnSlotId(id))
                })
                .collect()
        }
    }

    impl GdnSlotRefs for FakeRefs {
        fn inc_ref(&self, s: GdnSlotId) {
            let mut m = self.refs.borrow_mut();
            let r = m.entry(s.0).or_insert(0);
            assert!(*r > 0, "inc_ref on slot {} at ref 0", s.0);
            *r += 1;
            self.incs.borrow_mut().push(s.0);
        }
        fn dec_ref(&self, s: GdnSlotId) -> bool {
            let mut m = self.refs.borrow_mut();
            let r = m.entry(s.0).or_insert(0);
            assert!(*r > 0, "dec_ref on slot {} at ref 0", s.0);
            *r -= 1;
            self.decs.borrow_mut().push(s.0);
            *r == 0
        }
        fn ref_count(&self, s: GdnSlotId) -> u32 {
            self.get(s.0)
        }
    }

    fn pos_of(r: &[(usize, GdnSlotId)]) -> Vec<usize> {
        r.iter().map(|(p, _)| *p).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cap_keeps_tip_and_persist_rung() {
        for policy in POLICIES {
            // finalize shape: rungs already trimmed to <= persist, so the tip IS the persist rung.
            let refs = FakeRefs::default();
            let all: Vec<usize> = (1..=13).map(|i| i * 4096).collect();
            let mut rungs = refs.rungs(&all);
            let persist = 13 * 4096;
            let prot = finalize_protected(&all, persist, None, 4);
            cap_rungs_to_k(&mut rungs, &refs, 4, policy, &prot);
            let kept = pos_of(&rungs);
            assert!(kept.len() <= 4, "{policy:?} {kept:?}");
            assert!(kept.contains(&persist), "{policy:?} {kept:?}");

            // persist rung below the tip: both must survive.
            let refs = FakeRefs::default();
            let all: Vec<usize> = (1..=16).map(|i| i * 4096).collect();
            let mut rungs = refs.rungs(&all);
            let persist = 13 * 4096;
            let prot = finalize_protected(&all, persist, None, 4);
            assert_eq!(prot, vec![persist]);
            cap_rungs_to_k(&mut rungs, &refs, 4, policy, &prot);
            let kept = pos_of(&rungs);
            assert!(kept.len() <= 4, "{policy:?} {kept:?}");
            assert!(kept.contains(&persist) && kept.contains(&(16 * 4096)), "{policy:?} {kept:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cap_keeps_dflash2_anchor() {
        let all: Vec<usize> = (1..=19).map(|i| i * 512).chain([10000]).collect();
        let persist = 10000;
        let w = 2048;
        // highest rung <= persist - (w - 1) = 7953
        let anchor = 7680;
        let prot = finalize_protected(&all, persist, Some(w), 4);
        assert_eq!(prot, vec![anchor, persist]);
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let mut rungs = refs.rungs(&all);
            cap_rungs_to_k(&mut rungs, &refs, 4, policy, &prot);
            let kept = pos_of(&rungs);
            assert!(kept.len() <= 4, "{policy:?} {kept:?}");
            assert!(kept.contains(&anchor) && kept.contains(&persist), "{policy:?} {kept:?}");
        }
        // protection is what keeps it: RECENT unprotected drops the anchor.
        let refs = FakeRefs::default();
        let mut rungs = refs.rungs(&all);
        cap_rungs_to_k(&mut rungs, &refs, 4, GdnSnapshotPolicy::Recent, &[]);
        assert!(!pos_of(&rungs).contains(&anchor));
        // k = 1: empty protected set, tip only.
        assert!(finalize_protected(&all, persist, Some(w), 1).is_empty());
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let mut rungs = refs.rungs(&all);
            cap_rungs_to_k(&mut rungs, &refs, 1, policy, &[]);
            assert_eq!(pos_of(&rungs), vec![persist], "{policy:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cap_refcount_conserved() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let all: Vec<usize> = (1..=12).map(|i| i * 4096).collect();
            let mut rungs = refs.rungs(&all);
            let before = rungs.clone();
            let prot = finalize_protected(&all, 12 * 4096, Some(2048), 4);
            let dropped = cap_rungs_to_k(&mut rungs, &refs, 4, policy, &prot);
            assert_eq!(dropped.len(), before.len() - rungs.len());
            let decs = refs.decs.borrow();
            assert_eq!(decs.len(), dropped.len(), "{policy:?}: one dec per dropped slot");
            let mut sorted = decs.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), decs.len(), "{policy:?}: no slot dec'd twice");
            for (_, s) in &rungs {
                assert_eq!(refs.get(s.0), 1, "{policy:?}: kept slot untouched");
            }
            for (_, s) in &before {
                if decs.contains(&s.0) {
                    assert_eq!(refs.get(s.0), 0);
                }
            }
            assert!(refs.incs.borrow().is_empty());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn max_boundary_snaps_rows() {
        assert_eq!(max_boundary_snaps_for(16, 14, 4), 4);
        assert_eq!(max_boundary_snaps_for(8, 6, 4), 4);
        assert_eq!(max_boundary_snaps_for(12, 10, 12), 10);
        assert_eq!(max_boundary_snaps_for(3, 1, 4), 1);
        assert_eq!(max_boundary_snaps_for(0, 0, 0), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn boundary_cap_default_rows() {
        // (slots, region, max_concurrent, env) -> (cap, K)  (C-S1PCAP, plan.md 16.13)
        let rows: &[(usize, usize, usize, Option<&str>, usize, usize)] = &[
            (16, 11, 4, None, 2, 2),
            (16, 14, 1, None, 4, 4),
            (16, 13, 2, None, 4, 4),
            (16, 12, 3, None, 4, 4),
            (16, 7, 8, None, 1, 1),
            (5, 3, 1, None, 3, 3),
            (16, 11, 4, Some("1"), 1, 1),
            (16, 11, 4, Some("12"), 12, 11),
            (16, 11, 4, Some("x"), 2, 2),
            (16, 11, 0, None, 4, 4),
        ];
        for &(slots, region, mc, env, want_cap, want_k) in rows {
            let cap = boundary_cap_from(env, region, mc);
            assert_eq!(cap, want_cap, "cap row ({slots},{region},{mc},{env:?})");
            assert_eq!(
                max_boundary_snaps_for(slots, region, cap),
                want_k,
                "K row ({slots},{region},{mc},{env:?})"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn seed_inc_ref_only_live_slots() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let all: Vec<usize> = (1..=8).map(|i| i * 4096).collect();
            let entry = refs.rungs(&all);
            let matched = 5 * 4096 + 100;
            let snap = 5 * 4096;
            let seeded = seed_from_matched(&entry, &refs, matched, snap, 3, policy, &[]);
            assert!(seeded.len() <= 3, "{policy:?}");
            assert!(seeded.iter().all(|(p, _)| *p <= snap), "{policy:?}");
            let incs = refs.incs.borrow();
            let mut want: Vec<u32> = seeded.iter().map(|(_, s)| s.0).collect();
            want.sort_unstable();
            let mut got = incs.clone();
            got.sort_unstable();
            assert_eq!(got, want, "{policy:?}: exactly the kept slots inc_ref'd");
            for (p, s) in &entry {
                let kept = seeded.iter().any(|(_, k)| k.0 == s.0);
                assert_eq!(refs.get(s.0), if kept { 2 } else { 1 }, "{policy:?} p={p}");
            }
        }
        // a dead (ref 0) slot is never inc_ref'd (the fake would panic) nor returned.
        let refs = FakeRefs::default();
        let entry = refs.rungs(&[4096, 8192, 12288]);
        refs.set(entry[1].1 .0, 0);
        let seeded =
            seed_from_matched(&entry, &refs, 12288, 12288, 8, GdnSnapshotPolicy::Geometric, &[]);
        assert_eq!(pos_of(&seeded), vec![4096, 12288]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn seed_keeps_fork_rung() {
        for policy in POLICIES {
            for k in [1usize, 2, 4] {
                let refs = FakeRefs::default();
                let all: Vec<usize> = (1..=6).map(|i| i * 4096).collect();
                let entry = refs.rungs(&all);
                let snap = 4 * 4096;
                let seeded = seed_from_matched(&entry, &refs, snap, snap, k, policy, &[]);
                assert!(seeded.iter().any(|(p, _)| *p == snap), "{policy:?} k={k} {seeded:?}");
                let slot = seeded.iter().find(|(p, _)| *p == snap).unwrap().1;
                assert_eq!(refs.incs.borrow().iter().filter(|&&s| s == slot.0).count(), 1);
                assert_eq!(refs.get(slot.0), 2);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn seed_ignores_rungs_above_matched() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let all: Vec<usize> = (1..=8).map(|i| i * 4096).collect();
            let entry = refs.rungs(&all);
            let matched = 4 * 4096 + 1;
            let seeded = seed_from_matched(&entry, &refs, matched, 4 * 4096, 4, policy, &[]);
            assert!(seeded.iter().all(|(p, _)| *p <= matched), "{policy:?}");
            for (p, s) in &entry {
                if *p > matched {
                    assert_eq!(refs.get(s.0), 1, "{policy:?} p={p} untouched");
                }
            }
            assert!(refs
                .incs
                .borrow()
                .iter()
                .all(|id| { entry.iter().any(|(p, s)| s.0 == *id && *p <= matched) }));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn seed_then_drain_conserves_refs() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let all: Vec<usize> = (1..=8).map(|i| i * 4096).collect();
            let entry = refs.rungs(&all);
            let seeded = seed_from_matched(&entry, &refs, 6 * 4096, 6 * 4096, 4, policy, &[]);
            // drain (cold fallback / no insert): release every seeded ref.
            for (_, s) in &seeded {
                refs.dec_ref(*s);
            }
            for (p, s) in &entry {
                assert_eq!(refs.get(s.0), 1, "{policy:?} p={p} back to baseline");
            }
            // seed, then finalize cap on seeded + new rungs, then the old entry releases.
            let mut seeded = seed_from_matched(&entry, &refs, 6 * 4096, 6 * 4096, 4, policy, &[]);
            let fresh = refs.rungs(&[7 * 4096 + 7, 8 * 4096 + 7]);
            seeded.extend(fresh);
            seeded.sort_by_key(|(p, _)| *p);
            let prot = finalize_protected(&pos_of(&seeded), 8 * 4096 + 7, None, 4);
            cap_rungs_to_k(&mut seeded, &refs, 4, policy, &prot);
            for (_, s) in &entry {
                refs.dec_ref(*s);
            }
            assert!(seeded.len() <= 4);
            for (_, s) in &seeded {
                assert_eq!(refs.get(s.0), 1, "{policy:?}: one ref per retained slot");
            }
            let live: u32 = refs.refs.borrow().values().sum();
            assert_eq!(live as usize, seeded.len(), "{policy:?}: no leaked refs");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multiturn_short_replay_no_regress() {
        // Each turn replays < 1 chunk past the fork rung: no capture fires at the
        // fork rung, so it must come from the seed or the snap regresses.
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let start: Vec<usize> = (1..=4).map(|i| i * 4096).collect();
            let mut entry = refs.rungs(&start);
            let mut last_snap = *start.last().unwrap();
            for t in 0..10usize {
                let matched = pos_of(&entry).last().copied().unwrap() + 100;
                let snap = pos_of(&entry).into_iter().filter(|&p| p <= matched).max().unwrap();
                assert!(snap >= last_snap, "{policy:?} t={t}: snap regressed {snap} < {last_snap}");
                let mut next = seed_from_matched(&entry, &refs, matched, snap, 4, policy, &[]);
                assert!(next.iter().any(|(p, _)| *p == snap), "{policy:?} t={t}");
                // the new turn's tip is captured at the (short) prompt end
                let tip = matched + 100;
                next.extend(refs.rungs(&[tip]));
                let prot = finalize_protected(&pos_of(&next), tip, None, 4);
                cap_rungs_to_k(&mut next, &refs, 4, policy, &prot);
                for (_, s) in &entry {
                    refs.dec_ref(*s);
                }
                assert!(next.len() <= 4);
                last_snap = snap;
                entry = next;
            }
            let live: u32 = refs.refs.borrow().values().sum();
            assert_eq!(live as usize, entry.len(), "{policy:?}: no leaked refs");
        }
    }

    // ---- C-STEP (ladder_capture_step): rule P and rule E ----

    type Alloc = Result<GdnSlotId, String>;

    fn step_err<R: GdnSlotRefs>(
        pending: &mut Vec<(usize, GdnSlotId)>,
        refs: &R,
        pos: usize,
        k: usize,
        policy: GdnSnapshotPolicy,
        persist_cap: Option<usize>,
    ) -> CaptureStep {
        ladder_capture_step(pending, refs, pos, 0, k, policy, persist_cap, None, || -> Alloc {
            Err("pool exhausted".to_string())
        })
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_p_skip_above_persist_noop() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let mut pending = refs.rungs(&[4096, 8192]);
            let before = pending.clone();
            let called = std::cell::Cell::new(false);
            // k = 2 so the pending list is full: an unskipped capture would evict.
            let r = ladder_capture_step(
                &mut pending, &refs, 10_000, 8192, 2, policy, Some(9_000), None,
                || -> Alloc {
                    called.set(true);
                    Ok(GdnSlotId(99))
                },
            );
            assert_eq!(r, CaptureStep::SkippedAbovePersist, "{policy:?}");
            assert!(!called.get(), "{policy:?}: alloc must not run");
            assert_eq!(pending, before, "{policy:?}");
            assert!(refs.incs.borrow().is_empty() && refs.decs.borrow().is_empty(), "{policy:?}");
            assert_eq!(refs.get(4096), 1);
            assert_eq!(refs.get(8192), 1);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_p_none_is_today() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let mut pending = refs.rungs(&[4096, 8192]);
            let positions = pos_of(&pending);
            let want = super::cap_evict_one(&positions, 10_000, 2, policy, &[]).map(|i| positions[i]);
            assert!(want.is_some(), "{policy:?}");
            let r = ladder_capture_step(
                &mut pending, &refs, 10_000, 8192, 2, policy, None, None,
                || -> Alloc { Ok(GdnSlotId(10_000)) },
            );
            assert_eq!(r, CaptureStep::Captured { evicted: want }, "{policy:?}");
            let kept = pos_of(&pending);
            assert_eq!(kept.len(), 2, "{policy:?} {kept:?}");
            assert!(kept.contains(&10_000) && !kept.contains(&want.unwrap()), "{policy:?} {kept:?}");
            // unshared victim released once, before the alloc
            assert_eq!(*refs.decs.borrow(), vec![want.unwrap() as u32], "{policy:?}");
            // under the cap: no eviction, no dec_ref
            let refs = FakeRefs::default();
            let mut pending = refs.rungs(&[4096]);
            let r = ladder_capture_step(
                &mut pending, &refs, 8192, 4096, 2, policy, None, None,
                || -> Alloc { Ok(GdnSlotId(8192)) },
            );
            assert_eq!(r, CaptureStep::Captured { evicted: None }, "{policy:?}");
            assert!(refs.decs.borrow().is_empty());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_p_at_persist_captures() {
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let mut pending = refs.rungs(&[4096]);
            let calls = std::cell::Cell::new(0u32);
            let r = ladder_capture_step(
                &mut pending, &refs, 9_000, 4096, 4, policy, Some(9_000), None,
                || -> Alloc {
                    calls.set(calls.get() + 1);
                    Ok(GdnSlotId(9_000))
                },
            );
            assert_eq!(r, CaptureStep::Captured { evicted: None }, "{policy:?}");
            assert_eq!(calls.get(), 1, "{policy:?}");
            assert_eq!(pos_of(&pending), vec![4096, 9_000]);
        }
    }

    /// 30 turns of the S1 4096/16 K=4 schedule (design doc section 2; each turn adds
    /// 2000/3000/4000 user tokens + 300 output + scaffold 8; persist = P - 8; warm turns
    /// fork at the highest kept rung and seed the rest). Selection runs through the real
    /// C-STEP / C-CAP / C-SEED functions; the published sim kept@t30 rows pin the result.
    fn run_s1(policy: GdnSnapshotPolicy) -> Vec<usize> {
        const K: usize = 4;
        const CHUNK: usize = 4096;
        let refs = FakeRefs::default();
        let next_id = std::cell::Cell::new(1_000_000u32);
        let mut entry: Vec<(usize, GdnSlotId)> = Vec::new();
        let mut entry_len = 0usize;
        let mut p_len = 4000usize;
        let deltas = [2000usize, 3000, 4000];
        for t in 1..=30usize {
            let persist = p_len - 8;
            // fork: highest rung p with 0 < p <= matched, p < P, P - p != 1
            let matched = entry_len.min(p_len);
            let snap = entry
                .iter()
                .map(|(p, _)| *p)
                .filter(|&p| p > 0 && p <= matched && p < p_len && p_len - p != 1)
                .max();
            let mut pending = match snap {
                Some(sp) => seed_from_matched(&entry, &refs, matched, sp, K, policy, &[]),
                None => Vec::new(),
            };
            let start = snap.unwrap_or(0);
            let mut prev = start;
            let mut e = start;
            while e < p_len {
                e = (e + CHUNK).min(p_len);
                let r = ladder_capture_step(
                    &mut pending, &refs, e, prev, K, policy, Some(persist), None,
                    || -> Alloc {
                        let id = next_id.get();
                        next_id.set(id + 1);
                        refs.set(id, 1);
                        Ok(GdnSlotId(id))
                    },
                );
                assert!(
                    matches!(r, CaptureStep::Captured { .. })
                        || (e > persist && r == CaptureStep::SkippedAbovePersist),
                    "{policy:?} t={t} e={e} {r:?}"
                );
                prev = e;
            }
            // finalize: trim to persist, cap to K with C-PROT
            let mut kept: Vec<(usize, GdnSlotId)> = Vec::new();
            for (p, s) in pending.drain(..) {
                if p <= persist {
                    kept.push((p, s));
                } else {
                    refs.dec_ref(s);
                }
            }
            kept.sort_by_key(|(p, _)| *p);
            let prot = finalize_protected(&pos_of(&kept), persist, None, K);
            cap_rungs_to_k(&mut kept, &refs, K, policy, &prot);
            for (_, s) in entry.drain(..) {
                refs.dec_ref(s);
            }
            assert!(kept.len() <= K, "{policy:?} t={t}");
            entry = kept;
            entry_len = persist;
            p_len = persist + 300 + deltas[t % 3];
        }
        let live: u32 = refs.refs.borrow().values().sum();
        assert_eq!(live as usize, entry.len(), "{policy:?}: no leaked refs");
        pos_of(&entry)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_p_retained_set_pinned() {
        // Hand-written capture list with k = 4: C-CAP evicts exactly one rung, the tip kept.
        //  Recent: drops the lowest non-protected position (idx 0).
        //  UniformPrefix: gaps over 0, survivors, tip. Removing 90112 -> max gap 45056, merged
        //    gap 36864; removing 94208 -> max gap 45056, merged gap 8192 (others give 57344 and
        //    77824), so idx 3 goes.
        //  Geometric: gdn_bucket_of(p, 98304, 4) with base 12288: 12288->0, 57344->1,
        //    90112->3, 94208->3. Bucket 3 holds 2 + the candidate; evict its minimum (idx 2).
        let list = [12288usize, 57344, 90112, 94208, 98304];
        let exact: [(GdnSnapshotPolicy, usize, [usize; 4]); 3] = [
            (GdnSnapshotPolicy::Recent, 0, [57344, 90112, 94208, 98304]),
            (GdnSnapshotPolicy::UniformPrefix, 3, [12288, 57344, 90112, 98304]),
            (GdnSnapshotPolicy::Geometric, 2, [12288, 57344, 94208, 98304]),
        ];
        for (policy, idx, kept) in exact {
            let prot = finalize_protected(&list, 98304, None, 4);
            let ev = select_cap_evictions(&list, 4, policy, &prot);
            assert_eq!(ev, vec![idx], "{policy:?}");
            let got: Vec<usize> = list
                .iter()
                .enumerate()
                .filter(|(i, _)| !ev.contains(i))
                .map(|(_, p)| *p)
                .collect();
            assert_eq!(got, kept.to_vec(), "{policy:?}");
        }
        // The 30-turn run, per policy, against the sim's published kept@t30 (sim_retention_v3.out S1 NEWE).
        let want: [(GdnSnapshotPolicy, [usize; 4]); 3] = [
            (GdnSnapshotPolicy::Recent, [86016, 90112, 94208, 98304]),
            (GdnSnapshotPolicy::UniformPrefix, [36864, 53248, 86016, 98304]),
            (GdnSnapshotPolicy::Geometric, [12288, 57344, 94208, 98304]),
        ];
        for (policy, kept) in want {
            assert_eq!(run_s1(policy), kept.to_vec(), "{policy:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_e_restores_shared_victim() {
        let refs = FakeRefs::default();
        let mut pending = refs.rungs(&[4096]);
        refs.set(4096, 2); // another holder (the radix entry)
        let r = step_err(&mut pending, &refs, 8192, 1, GdnSnapshotPolicy::Recent, None);
        assert_eq!(r, CaptureStep::Failed { restored: true });
        assert_eq!(pos_of(&pending), vec![4096]);
        assert_eq!(refs.get(4096), 2);
        assert!(refs.incs.borrow().is_empty(), "no inc_ref on the restore path");
        assert!(refs.decs.borrow().is_empty(), "dec_ref deferred, then never run");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_e_unshared_unchanged() {
        let refs = FakeRefs::default();
        let mut pending = refs.rungs(&[4096]);
        let r = step_err(&mut pending, &refs, 8192, 1, GdnSnapshotPolicy::Recent, None);
        assert_eq!(r, CaptureStep::Failed { restored: false });
        assert!(pending.is_empty());
        assert_eq!(refs.get(4096), 0);
        // shared victim but a non-empty pending list: released, not restored
        let refs = FakeRefs::default();
        let mut pending = refs.rungs(&[4096, 8192]);
        refs.set(4096, 2);
        let r = step_err(&mut pending, &refs, 12288, 2, GdnSnapshotPolicy::Recent, None);
        assert_eq!(r, CaptureStep::Failed { restored: false });
        assert_eq!(pos_of(&pending), vec![8192]);
        assert_eq!(refs.get(4096), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rule_e_victim_freed_during_alloc() {
        // Err arm: the alloc's internal evict drops the other holder (2 -> 1); the victim
        // is restored with our ref intact and no inc_ref (the fake panics on inc at 0).
        let refs = FakeRefs::default();
        let mut pending = refs.rungs(&[4096]);
        refs.set(4096, 2);
        let r = ladder_capture_step(
            &mut pending, &refs, 8192, 0, 1, GdnSnapshotPolicy::Recent, None, None,
            || -> Alloc {
                refs.dec_ref(GdnSlotId(4096));
                Err("exhausted".to_string())
            },
        );
        assert_eq!(r, CaptureStep::Failed { restored: true });
        assert_eq!(pos_of(&pending), vec![4096]);
        assert_eq!(refs.get(4096), 1);
        assert!(refs.incs.borrow().is_empty());
        // Ok arm: the other holder drops during the alloc; the deferred dec_ref takes the
        // victim to 0 exactly once (a second dec would panic at ref 0).
        let refs = FakeRefs::default();
        let mut pending = refs.rungs(&[4096]);
        refs.set(4096, 2);
        let r = ladder_capture_step(
            &mut pending, &refs, 8192, 0, 1, GdnSnapshotPolicy::Recent, None, None,
            || -> Alloc {
                refs.dec_ref(GdnSlotId(4096));
                refs.set(8192, 1);
                Ok(GdnSlotId(8192))
            },
        );
        assert_eq!(r, CaptureStep::Captured { evicted: Some(4096) });
        assert_eq!(pos_of(&pending), vec![8192]);
        assert_eq!(refs.get(4096), 0);
        assert_eq!(refs.decs.borrow().iter().filter(|&&s| s == 4096).count(), 2);
    }

    // ---- WP-R3 (C-TIER): fake disk ledger, DiskId(n) names the object at position n ----

    use super::{cap_tiers_to_k, select_snapshot_evictions};
    use laiath_cache::radix::DiskId;

    #[derive(Default)]
    struct FakeDisk {
        refs: RefCell<HashMap<u64, u32>>,
    }

    impl FakeDisk {
        /// Spill (own ref; content-addressed, so a re-spill of a live object adds one ref).
        fn spill(&self, pos: usize) -> DiskId {
            *self.refs.borrow_mut().entry(pos as u64).or_insert(0) += 1;
            DiskId(pos as u64)
        }
        /// `retain_disk_object`: false = stale (already unlinked).
        fn retain(&self, id: u64) -> bool {
            let mut m = self.refs.borrow_mut();
            match m.get_mut(&id) {
                Some(r) if *r > 0 => {
                    *r += 1;
                    true
                }
                _ => false,
            }
        }
        /// `release_disk_objects`: a release at ref 0 is a double release.
        fn release(&self, ids: &[DiskId]) {
            let mut m = self.refs.borrow_mut();
            for d in ids {
                let r = m.entry(d.0).or_insert(0);
                assert!(*r > 0, "double release of disk object {}", d.0);
                *r -= 1;
            }
        }
        fn total(&self) -> u32 {
            self.refs.borrow().values().sum()
        }
    }

    struct Entry {
        res: Vec<(usize, GdnSlotId)>,
        disk: Vec<(usize, DiskId)>,
    }

    fn union_of(res: &[(usize, GdnSlotId)], disk: &[(usize, DiskId)]) -> Vec<usize> {
        let mut u: Vec<usize> = res.iter().map(|(p, _)| *p).chain(disk.iter().map(|(p, _)| *p)).collect();
        u.sort_unstable();
        u.dedup();
        u
    }

    /// Finalize cap over both tiers (C-TIER); returns nothing, mutates in place.
    fn finalize_cap(
        refs: &FakeRefs,
        disk: &FakeDisk,
        res: &mut Vec<(usize, GdnSlotId)>,
        gd: &mut Vec<(usize, DiskId)>,
        k: usize,
        persist: usize,
        policy: GdnSnapshotPolicy,
    ) {
        let u = union_of(res, gd);
        let prot = finalize_protected(&u, persist, None, k);
        let (dr, dd) = cap_tiers_to_k(res, gd, k, policy, &prot);
        for i in dr {
            refs.dec_ref(res.remove(i).1);
        }
        let rel: Vec<DiskId> = dd.into_iter().map(|i| gd.remove(i).1).collect();
        disk.release(&rel);
    }

    /// Finalize spill keep-1: every resident except the top `keep` goes to disk.
    fn finalize_spill(
        refs: &FakeRefs,
        disk: &FakeDisk,
        res: &mut Vec<(usize, GdnSlotId)>,
        gd: &mut Vec<(usize, DiskId)>,
        keep: usize,
    ) {
        res.sort_by_key(|(p, _)| *p);
        let upto = res.len().saturating_sub(keep);
        let spilled: Vec<(usize, GdnSlotId)> = res.drain(..upto).collect();
        for (pos, sid) in spilled {
            if !gd.iter().any(|(p, _)| *p == pos) {
                gd.push((pos, disk.spill(pos)));
            }
            refs.dec_ref(sid);
        }
        gd.sort_by_key(|(p, _)| *p);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cap_tiers_three_turns_k10() {
        const K: usize = 10;
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let disk = FakeDisk::default();
            let mut entry: Option<Entry> = None;
            for turn in 0..3usize {
                // Fork: select over the matched entry's disk rungs, retain each kept id.
                let mut pend_disk: Vec<(usize, DiskId)> = Vec::new();
                let base = turn * 6 * 4096;
                if let Some(e) = entry.as_ref() {
                    let snap = e.disk.last().map(|(p, _)| *p).unwrap_or(0);
                    let (_, dd) = cap_tiers_to_k(&[], &e.disk, K, policy, &[snap]);
                    for (i, (pos, d)) in e.disk.iter().enumerate() {
                        if !dd.contains(&i) {
                            assert!(disk.retain(d.0), "fresh id must retain");
                            pend_disk.push((*pos, *d));
                        }
                    }
                }
                // The session captures 6 resident rungs; on turn >= 1 the first one lands on
                // a position that is also a seeded disk rung (a position in both tiers).
                let mut positions: Vec<usize> = (1..=6).map(|i| base + i * 4096).collect();
                if turn >= 1 {
                    positions[0] = pend_disk[pend_disk.len() - 1].0;
                    positions.sort_unstable();
                    positions.dedup();
                }
                let mut res = refs.rungs(&positions);
                let persist = *positions.last().unwrap();
                finalize_cap(&refs, &disk, &mut res, &mut pend_disk, K, persist, policy);
                let u = union_of(&res, &pend_disk);
                assert!(u.len() <= K, "{policy:?} turn {turn}: {u:?}");
                assert!(u.contains(&persist), "{policy:?} turn {turn}: persist kept");
                finalize_spill(&refs, &disk, &mut res, &mut pend_disk, 1);
                assert!(res.len() <= 1);
                assert_eq!(union_of(&res, &pend_disk), u, "spill moves tiers, never positions");
                // The old entry is reclaimed once the new one is stored.
                if let Some(old) = entry.take() {
                    for (_, s) in old.res {
                        refs.dec_ref(s);
                    }
                    let ids: Vec<DiskId> = old.disk.iter().map(|(_, d)| *d).collect();
                    disk.release(&ids);
                }
                // One store ref per listed disk id.
                assert_eq!(disk.total() as usize, pend_disk.len(), "{policy:?} turn {turn}");
                entry = Some(Entry { res, disk: pend_disk });
            }
            // Reclaim the last entry: ledger and slot refs back at baseline.
            let last = entry.take().unwrap();
            for (_, s) in last.res {
                refs.dec_ref(s);
            }
            let ids: Vec<DiskId> = last.disk.iter().map(|(_, d)| *d).collect();
            disk.release(&ids);
            assert_eq!(disk.total(), 0, "{policy:?}: disk ledger leak");
            assert!(refs.refs.borrow().values().all(|&r| r == 0), "{policy:?}: slot ref leak");
            // Stale id at fork: skipped, no ref taken.
            assert!(!disk.retain(4096));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tier_trim_after_rule_p() {
        const K: usize = 10;
        for policy in POLICIES {
            let refs = FakeRefs::default();
            let disk = FakeDisk::default();
            let persist = 14 * 4096;
            // Rule P: chunk-end captures above persist are skipped; below it they fill to K.
            let mut pending: Vec<(usize, GdnSlotId)> = Vec::new();
            for i in 1..=16usize {
                let pos = i * 4096;
                let r = ladder_capture_step(
                    &mut pending, &refs, pos, pos - 4096, K, policy, Some(persist), None,
                    || -> Result<GdnSlotId, String> {
                        refs.set(pos as u32, 1);
                        Ok(GdnSlotId(pos as u32))
                    },
                );
                if pos > persist {
                    assert_eq!(r, CaptureStep::SkippedAbovePersist);
                }
            }
            assert!(pending.iter().all(|(p, _)| *p <= persist), "{policy:?}");
            assert!(pending.len() <= K);
            let after_p = pos_of(&pending);
            // Decode-start trim keep 6 (tip = session pos): victims spill to disk.
            let tip = *after_p.last().unwrap() + 100;
            let mut gd: Vec<(usize, DiskId)> = Vec::new();
            let ev = select_snapshot_evictions(&after_p, 6, tip, policy);
            let mut res = pending.clone();
            for i in ev {
                let (pos, sid) = res.remove(i);
                gd.push((pos, disk.spill(pos)));
                refs.dec_ref(sid);
            }
            assert!(res.len() <= 6, "{policy:?}");
            // The trim moved rungs between tiers only.
            assert_eq!(union_of(&res, &gd), after_p, "{policy:?}");
            // Finalize: C-TIER cap over both tiers, then the keep-1 spill.
            finalize_cap(&refs, &disk, &mut res, &mut gd, K, persist, policy);
            let u = union_of(&res, &gd);
            assert!(u.len() <= K && u.contains(&after_p.last().copied().unwrap()), "{policy:?} {u:?}");
            finalize_spill(&refs, &disk, &mut res, &mut gd, 1);
            assert!(res.len() <= 1);
            assert_eq!(union_of(&res, &gd), u, "{policy:?}");
            // No leak: one store ref per disk rung, one slot ref per resident rung.
            assert_eq!(disk.total() as usize, gd.len(), "{policy:?}");
            let live: u32 = refs.refs.borrow().values().sum();
            assert_eq!(live as usize, res.len(), "{policy:?}");
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod mtp_bp_reserve_cap_tests {
    use super::resolve_mtp_bp_reserve_cap_from;

    #[test]
    fn no_mtp_backing_is_always_zero_even_with_env_override() {
        assert_eq!(
            resolve_mtp_bp_reserve_cap_from(false, "qwen35moe", Some("2048".to_string())),
            0,
        );
    }

    #[test]
    fn mtp_backing_with_no_env_uses_arch_default() {
        let expected = laiath_model::arches::default_prefill_chunk_size("qwen35moe");
        assert_eq!(
            resolve_mtp_bp_reserve_cap_from(true, "qwen35moe", None),
            expected,
        );
    }

    #[test]
    fn mtp_backing_with_positive_env_override_wins() {
        assert_eq!(
            resolve_mtp_bp_reserve_cap_from(true, "qwen35moe", Some("2048".to_string())),
            2048,
        );
    }

    #[test]
    fn mtp_backing_with_zero_env_falls_back_to_arch_default() {
        let expected = laiath_model::arches::default_prefill_chunk_size("qwen35moe");
        assert_eq!(
            resolve_mtp_bp_reserve_cap_from(true, "qwen35moe", Some("0".to_string())),
            expected,
        );
    }

    #[test]
    fn mtp_backing_with_unparseable_env_falls_back_to_arch_default() {
        let expected = laiath_model::arches::default_prefill_chunk_size("qwen35moe");
        assert_eq!(
            resolve_mtp_bp_reserve_cap_from(true, "qwen35moe", Some("not_a_number".to_string())),
            expected,
        );
    }
}

/// Hint boundaries on the prefill chunk grid: retention through ladder thinning and tier trim.
#[cfg(test)]
mod tests {
    use super::retention_tests::FakeRefs;
    use super::{
        cap_tiers_to_k, ladder_capture_step_protecting, ladder_protect_list, CaptureStep,
        GdnSnapshotPolicy,
    };
    use laiath_cache::GdnSlotId;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn hint_boundary_grid_ladder_rows() {
        for (extras, kept) in [
            (&[8192, 12288][..], &[8192, 12288][..]),
            (&[4096, 8192, 12288, 16384][..], &[4096, 8192, 12288][..]),
        ] {
            let protect = ladder_protect_list(None, None, extras, 4, false);
            assert_eq!(protect, kept);
            let refs = FakeRefs::default();
            let mut pending = Vec::new();
            let mut prev = 0;
            for pos in (1..=10).map(|i| i * 4096) {
                let step = ladder_capture_step_protecting(
                    &mut pending,
                    &refs,
                    pos,
                    prev,
                    4,
                    GdnSnapshotPolicy::Geometric,
                    None,
                    None,
                    &protect,
                    || {
                        refs.set(pos as u32, 1);
                        Ok::<_, String>(GdnSlotId(pos as u32))
                    },
                );
                assert!(matches!(step, CaptureStep::Captured { .. }), "pos={pos} {step:?}");
                prev = pos;
                let positions: Vec<usize> = pending.iter().map(|(p, _)| *p).collect();
                assert!(positions.len() <= 4, "pos={pos} {positions:?}");
                assert!(positions.iter().all(|p| p % 4096 == 0), "{positions:?}");
                assert!(kept.iter().filter(|p| **p <= pos).all(|p| positions.contains(p)), "pos={pos} {positions:?}");
            }
        }
        // Finalize / disk-tier thinning keeps the boundaries too.
        let resident: Vec<(usize, GdnSlotId)> =
            (1..=5).map(|i| (i * 4096, GdnSlotId(i as u32 * 4096))).collect();
        let (drop, disk) = cap_tiers_to_k(&resident, &[], 3, GdnSnapshotPolicy::Geometric, &[8192, 12288]);
        assert!(disk.is_empty());
        let left: Vec<usize> = (0..resident.len()).filter(|i| !drop.contains(i)).map(|i| resident[i].0).collect();
        assert!(left.contains(&8192) && left.contains(&12288), "{left:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn ladder_protect_list_rows() {
        for protect in [None, Some(4096)] {
            for pin in [None, Some(8192)] {
                let base: Vec<usize> = protect.into_iter().chain(pin).collect();
                assert_eq!(ladder_protect_list(protect, pin, &[], 4, false), base);
                assert_eq!(ladder_protect_list(protect, pin, &[12288], 1, false), base);
            }
        }
        assert_eq!(ladder_protect_list(Some(8192), None, &[8192, 4096], 4, false), vec![8192, 4096]);
        assert_eq!(ladder_protect_list(None, None, &[4096, 8192, 12288], 4, true), vec![4096, 8192]);
    }
}

/// Prefill-group split protection (AutoThink CT-A5): `protect_snap_pos` is an extra protected rung of
/// `cap_evict_one`, so the split snapshot survives the ladder at any cap.
#[cfg(test)]
mod ladder_protect_tests {
    use super::{
        cap_evict_one, gdn_bucket_of, select_cap_evictions, select_trim_evictions, GdnSnapshotPolicy,
    };

    /// Like `sim_ladder` with a list of protected rungs.
    fn sim_ladder_list(caps: &[usize], k: usize, prot: &[usize]) -> Vec<usize> {
        let mut v: Vec<usize> = Vec::new();
        for &tip in caps {
            if v.len() >= k {
                if let Some(i) = cap_evict_one(&v, tip, k, GdnSnapshotPolicy::Geometric, prot) {
                    v.remove(i);
                }
            }
            v.push(tip);
        }
        v
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn ladder_protect_pin_and_split() {
        // Pin at 2048 and the AutoThink split at 5380 are both kept at every k.
        let (pin, split, tip) = (2048usize, 5380usize, 5425usize);
        for k in 2usize..=13 {
            let caps = caps_for(split, tip);
            let v = sim_ladder_list(&caps, k, &[split, pin]);
            assert!(v.contains(&pin), "pin lost at k={k}: {v:?}");
            assert!(v.contains(&split), "split lost at k={k}: {v:?}");
            assert!(v.contains(&tip), "tip lost at k={k}: {v:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn seed_keeps_pinned() {
        // Finalize/seed thinning (`select_cap_evictions`) never evicts a protected rung.
        let positions: Vec<usize> = (1..=12).map(|i| i * 512).collect();
        let pin = 1024usize;
        for k in 2usize..=6 {
            let ev = select_cap_evictions(&positions, k, GdnSnapshotPolicy::Geometric, &[pin]);
            let kept: Vec<usize> = positions
                .iter()
                .enumerate()
                .filter(|(i, _)| !ev.contains(i))
                .map(|(_, p)| *p)
                .collect();
            assert!(kept.contains(&pin), "pin evicted at k={k}: {kept:?}");
            assert!(kept.contains(positions.last().unwrap()));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn decode_trim_keeps_pin() {
        let positions: Vec<usize> = (1..=12).map(|i| i * 512).collect();
        let tip = *positions.last().unwrap();
        let pin = 1024usize;
        for keep in 2usize..=6 {
            for pol in [GdnSnapshotPolicy::Geometric, GdnSnapshotPolicy::Recent] {
                let ev = select_trim_evictions(&positions, keep, tip, pol, &[pin]);
                let pin_idx = positions.iter().position(|p| *p == pin).unwrap();
                assert!(!ev.contains(&pin_idx), "pin evicted keep={keep}");
                assert!(!ev.contains(&(positions.len() - 1)), "tip evicted keep={keep}");
                assert!(!ev.is_empty());
            }
        }
    }

    /// Simulate the incremental ladder: capture `caps` in order (tip = the capture position), evicting via
    /// `cap_evict_one` at cap `k`.
    fn sim_ladder(caps: &[usize], k: usize, protect: Option<usize>) -> Vec<usize> {
        let prot: Vec<usize> = protect.into_iter().collect();
        let mut v: Vec<usize> = Vec::new();
        for &tip in caps {
            if v.len() >= k {
                if let Some(i) = cap_evict_one(&v, tip, k, GdnSnapshotPolicy::Geometric, &prot) {
                    v.remove(i);
                }
            }
            v.push(tip);
        }
        v
    }

    fn caps_for(split: usize, tip: usize) -> Vec<usize> {
        let mut c: Vec<usize> = (1..).map(|i| i * 512).take_while(|p| *p < split).collect();
        c.push(split);
        c.push(tip);
        c
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn ladder_protect_k3_k13() {
        let mut unprotected_evicts = 0;
        for (tip, split) in [(1341usize, 1300usize), (5425, 5380)] {
            for k in [2usize, 3, 4, 13] {
                let caps = caps_for(split, tip);
                let base = sim_ladder(&caps, k, None);
                let prot = sim_ladder(&caps, k, Some(split));
                println!("LADDER tip={tip} split={split} k={k} none={base:?} protect={prot:?}");
                if !base.contains(&split) {
                    unprotected_evicts += 1;
                }
                assert!(prot.contains(&split), "split {split} evicted (k={k}): {prot:?}");
                assert!(prot.contains(&tip));
                assert!(prot.len() <= k + 1);
            }
        }
        assert!(unprotected_evicts >= 1, "unprotected ladder never evicted a split");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn ladder_protect_k_rows() {
        for k in [2usize, 3, 4] {
            for (tip, split) in [(1341usize, 1300usize), (5425, 5380)] {
                let caps = caps_for(split, tip);
                let prot = sim_ladder(&caps, k, Some(split));
                assert!(prot.len() <= k + 1, "k={k} unbounded: {prot:?}");
                assert!(prot.contains(&split), "k={k} split lost: {prot:?}");
                // Capture of the split failing: it is never in the ladder; no
                // panic and no snapshot at the split is reported.
                let no_split: Vec<usize> = caps.iter().copied().filter(|p| *p != split).collect();
                let r = sim_ladder(&no_split, k, Some(split));
                assert!(!r.contains(&split), "k={k} phantom split: {r:?}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn ladder_none_unchanged() {
        // protect=None must equal the historical in-line pick (reference copy).
        fn reference(v: &[usize], tip: usize, k: usize) -> Option<usize> {
            let mut ev = None;
            for b in 0..k {
                let mut m: Option<(usize, usize)> = None;
                let mut c = 0;
                for (i, p) in v.iter().enumerate() {
                    if gdn_bucket_of(*p, tip, k) == b {
                        c += 1;
                        if m.is_none_or(|(_, mp)| *p < mp) {
                            m = Some((i, *p));
                        }
                    }
                }
                let eff = if b == k - 1 { c + 1 } else { c };
                if eff >= 2 {
                    if let Some((i, _)) = m {
                        ev = Some(i);
                        break;
                    }
                }
            }
            ev
        }
        let mut n = 0;
        for k in [2usize, 3, 4, 6] {
            for tip in [700usize, 1341, 3023, 5425, 20000, 65536] {
                for step in [128usize, 512, 1000] {
                    let caps: Vec<usize> = (1..).map(|i| i * step).take_while(|p| *p < tip).chain([tip]).collect();
                    let mut v: Vec<usize> = Vec::new();
                    for &t in &caps {
                        if v.len() >= k {
                            let a = cap_evict_one(&v, t, k, GdnSnapshotPolicy::Geometric, &[]);
                            assert_eq!(a, reference(&v, t, k));
                            n += 1;
                            if let Some(i) = a {
                                v.remove(i);
                            }
                        }
                        v.push(t);
                    }
                }
            }
        }
        assert!(n >= 24);
    }
}

/// C-PADW headroom arithmetic and guard predicates (host, no sycl).
#[cfg(test)]
mod padw_headroom_tests {
    use super::{
        paged_admit_ok, paged_blocks_needed, paged_ctx_blocks, paged_grow_ok, paged_table_blocks,
    };

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn paged_table_headroom_rows() {
        assert_eq!(paged_ctx_blocks(16384, 64), 256);
        assert_eq!(paged_table_blocks(16384, 64), 257);
        assert_eq!(paged_blocks_needed(16383 + 15, 64), 257);
        assert_eq!(paged_blocks_needed(16385 - 1, 64), 257); // 16385-token prompt
        assert_eq!(paged_blocks_needed(16384 + 64 - 1, 64), 257);
        assert_eq!(paged_blocks_needed(16384 + 64, 64), 258);
        assert_eq!(paged_ctx_blocks(1000, 64), 16);
        assert_eq!(paged_table_blocks(1000, 64), 17);
        assert_eq!(paged_blocks_needed(999 + 15, 64), 16);

        let cap = 257;
        assert!(paged_admit_ok(256, cap));
        assert!(!paged_admit_ok(257, cap));
        assert!(paged_grow_ok(256, cap, false));
        assert!(!paged_grow_ok(257, cap, false));
        assert!(paged_grow_ok(257, cap, true));
        assert!(!paged_grow_ok(258, cap, true));
        assert!(paged_admit_ok(10_000, 0));
        assert!(paged_grow_ok(10_000, 0, false));
        assert!(paged_grow_ok(10_000, 0, true));
    }
}

/// FIX7 2a-c1b: (`gdn_f32_shadow_dirty`, `gdn_bf16_state_stale`) after a
/// batched-N AR round on the f32 carrier: the f32 recurrent state is canonical
/// (bf16 recurrent shadow stale) and the conv f32 mirror lags the bf16 conv.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const fn gdn_flags_after_batched_ar() -> (bool, bool) {
    (true, true)
}

/// FIX7 2a-c1b (F1): flags after a batched N x M verify. f32 carrier: the f32
/// recurrent state is canonical (stale = true, so a flush copies conv only and
/// re-derives bf16 from f32, never bf16 -> f32 state). bf16 carrier
/// (`LAIATH_GDN_VERIFY_F32STATE=0`): the kernel wrote bf16, f32 lags (dirty).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const fn gdn_flags_after_batched_verify(f32_carrier: bool) -> (bool, bool) {
    (true, f32_carrier)
}

/// FIX7 2a-c1b: what `flush_gdn_f32_shadow` copies for the given flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) struct GdnFlushPlan {
    pub state_bf16_to_f32: bool,
    pub conv_bf16_to_f32: bool,
    pub state_f32_to_bf16: bool,
}

/// FIX7 2a-c1b: flush plan. Nothing unless the f32 mirror is dirty; a stale
/// bf16 recurrent shadow means f32 is canonical, so the recurrent state is
/// never copied bf16 -> f32 then (it is re-derived f32 -> bf16 instead).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const fn gdn_flush_plan(f32_dirty: bool, bf16_stale: bool) -> GdnFlushPlan {
    GdnFlushPlan {
        state_bf16_to_f32: f32_dirty && !bf16_stale,
        conv_bf16_to_f32: f32_dirty,
        state_f32_to_bf16: f32_dirty && bf16_stale,
    }
}

/// `gdn_conv_f32_lags` after one solo AR decode GDN layer: set when the bf16 path
/// (`gdn_forward_batched_decode`, m=1) ran with a bf16 conv shadow in the cache, which it
/// advances alone; otherwise unchanged (the f32 path advances the f32 conv itself).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const fn gdn_conv_f32_lags_after_ar(prev: bool, bf16_path_ran: bool, has_bf16_conv: bool) -> bool {
    prev || (bf16_path_ran && has_bf16_conv)
}

/// Whether `sync_gdn_conv_f32_for_capture` copies the conv bf16 -> f32.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) const fn gdn_conv_copy_needed(lags: bool, has_bf16_conv: bool) -> bool {
    lags && has_bf16_conv
}

#[cfg(test)]
mod conv_lag_tests {
    use super::{gdn_conv_copy_needed, gdn_conv_f32_lags_after_ar};

    /// H1: the bf16 AR decode sets the conv-lag flag; the capture copy runs only then.
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn conv_lag_set_by_bf16_decode_and_cleared_by_capture_copy() {
        assert!(gdn_conv_f32_lags_after_ar(false, true, true), "bf16 decode path sets it");
        assert!(!gdn_conv_f32_lags_after_ar(false, false, true), "f32 decode path leaves it clear");
        assert!(!gdn_conv_f32_lags_after_ar(false, true, false), "no bf16 conv in the cache");
        assert!(gdn_conv_f32_lags_after_ar(true, false, true), "an f32 step does not clear it");
        assert!(gdn_conv_copy_needed(true, true));
        assert!(!gdn_conv_copy_needed(false, true));
        assert!(!gdn_conv_copy_needed(true, false));
        // The capture copy clears the flag; the next capture copies nothing.
        let mut lags = gdn_conv_f32_lags_after_ar(false, true, true);
        if gdn_conv_copy_needed(lags, true) { lags = false; }
        assert!(!gdn_conv_copy_needed(lags, true));
    }
}

/// FIX10 F10-5 (DA-22): what a GDN recurrence kernel rc means for an
/// f32-carrier call (used by `layers::gdn::gdn_recurrence_dispatch`; ungated so
/// its host table runs without the `sycl` feature).
/// `f32_carrier == false` -> `Ok(None)` (caller runs the bf16 opt-in kernel);
/// `f32_carrier == true` and `rc == -1` -> `Err` (no bf16-carrier fallback on
/// the f32 path); otherwise `Ok(Some(rc))`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn gdn_f32_carrier_rc(rc: i32, f32_carrier: bool, what: &str) -> Result<Option<i32>, anyhow::Error> {
    if !f32_carrier {
        return Ok(None);
    }
    if rc == -1 {
        return Err(anyhow::anyhow!(
            "{what} unavailable (rc == -1): no bf16-carrier fallback on the f32 path \
             (GDN state must stay f32; the bf16 carrier is an opt-in debug path: \
             LAIATH_GDN_BF16_STATE=1 prefill, LAIATH_GDN_VERIFY_F32STATE=0 verify)"));
    }
    Ok(Some(rc))
}

#[cfg(test)]
mod f32_rc_tests {
    use super::gdn_f32_carrier_rc;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_f32_rc_rows() {
        let rows: [(i32, bool, Option<Option<i32>>); 5] = [
            (-1, true, None),
            (0, true, Some(Some(0))),
            (3, true, Some(Some(3))),
            (-1, false, Some(None)),
            (0, false, Some(None)),
        ];
        for (rc, f32c, want) in rows {
            let got = gdn_f32_carrier_rc(rc, f32c, "k");
            match want {
                None => {
                    let e = got.expect_err("row must be Err").to_string();
                    assert!(e.contains("k") && e.contains("no bf16-carrier fallback on the f32 path"));
                }
                Some(w) => assert_eq!(got.unwrap(), w, "row ({rc},{f32c})"),
            }
        }
    }
}

#[cfg(test)]
mod gdn_carrier_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn gdn_carrier_flags_rows() {
        const NONE: GdnFlushPlan = GdnFlushPlan {
            state_bf16_to_f32: false, conv_bf16_to_f32: false, state_f32_to_bf16: false };
        // (row, flags (dirty, stale), expected flush plan)
        let (d, s) = gdn_flags_after_batched_ar();
        let rows: [(&str, (bool, bool), GdnFlushPlan); 5] = [
            // After a batched AR round: bf16 recurrent shadow stale, flush copies conv only
            // (and re-derives the bf16 recurrent shadow from f32).
            ("batched_ar", (d, s), GdnFlushPlan {
                state_bf16_to_f32: false, conv_bf16_to_f32: true, state_f32_to_bf16: true }),
            // After a fused verify on the f32 carrier (F1): f32 state canonical, flush copies
            // conv only and re-derives bf16; the f32 state is never overwritten by bf16.
            ("fused_verify_f32", gdn_flags_after_batched_verify(true), GdnFlushPlan {
                state_bf16_to_f32: false, conv_bf16_to_f32: true, state_f32_to_bf16: true }),
            // After a fused verify on the bf16 carrier (LAIATH_GDN_VERIFY_F32STATE=0): the
            // kernel wrote bf16, both copied bf16 -> f32.
            ("fused_verify_bf16", gdn_flags_after_batched_verify(false), GdnFlushPlan {
                state_bf16_to_f32: true, conv_bf16_to_f32: true, state_f32_to_bf16: false }),
            // After a solo decode (its flush cleared dirty, it sets no flag): nothing.
            ("solo_decode", (false, false), NONE),
            // DSpark skipped rollback re-derive (stale, not dirty): flush does nothing,
            // the caller's resync_gdn_bf16_shadow re-derives (unchanged).
            ("rollback_skip", (false, true), NONE),
        ];
        assert_eq!((d, s), (true, true), "batched AR flags");
        for (name, (dirty, stale), want) in rows {
            assert_eq!(gdn_flush_plan(dirty, stale), want, "row {name}");
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use laiath_cache::GdnSlotId;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Refcount ledger keyed on `GdnSlotId.0` (the in-file `retention_tests::FakeRefs` is private).
    #[derive(Default)]
    struct Refs {
        refs: RefCell<HashMap<u32, u32>>,
        decs: RefCell<Vec<u32>>,
    }

    impl Refs {
        fn set(&self, s: u32, n: u32) {
            self.refs.borrow_mut().insert(s, n);
        }
        fn rungs(&self, positions: &[usize]) -> Vec<(usize, GdnSlotId)> {
            positions
                .iter()
                .map(|&p| {
                    self.set(p as u32, 1);
                    (p, GdnSlotId(p as u32))
                })
                .collect()
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn seq_rollback_matches() {
        // C-RB: executed index must equal the commit index.
        assert!(super::seq_rollback_matches(0, 0));
        assert!(super::seq_rollback_matches(2, 2));
        assert!(!super::seq_rollback_matches(1, 0));
        assert!(!super::seq_rollback_matches(0, 3));
    }

    impl GdnSlotRefs for Refs {
        fn inc_ref(&self, s: GdnSlotId) {
            *self.refs.borrow_mut().entry(s.0).or_insert(0) += 1;
        }
        fn dec_ref(&self, s: GdnSlotId) -> bool {
            let mut m = self.refs.borrow_mut();
            let r = m.entry(s.0).or_insert(0);
            assert!(*r > 0, "dec_ref on slot {} at ref 0", s.0);
            *r -= 1;
            self.decs.borrow_mut().push(s.0);
            *r == 0
        }
        fn ref_count(&self, s: GdnSlotId) -> u32 {
            *self.refs.borrow().get(&s.0).unwrap_or(&0)
        }
    }

    fn positions(r: &[(usize, GdnSlotId)]) -> Vec<usize> {
        r.iter().map(|(p, _)| *p).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl = "WL-04", suite = "none", tier = "T2", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn warm_counter_new_enter_eval() {
        let w = WarmCounter::new();
        assert_eq!(w.active(), 0);
        let g1 = w.enter();
        assert_eq!(w.active(), 1);
        assert_eq!(w.eval(8, 16), k_warm(8, 16, 1));
        assert_eq!(w.eval(8, 16), 8);
        let g2 = w.enter();
        assert_eq!(w.active(), 2);
        assert_eq!(w.eval(8, 16), 4);
        drop(g2);
        assert_eq!(w.active(), 1);
        drop(g1);
        assert_eq!(w.active(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl = "WL-04", suite = "none", tier = "T2", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn dropkv_ring_idx_cpu_rows() {
        let mut i = DropKvRingIdx::new(4);
        // rows > cap: only the last `cap` rows are retained, first retained source row = 2.
        let (first, slots) = i.offer(6);
        assert_eq!((first, slots), (2, vec![0, 1, 2, 3]));
        assert_eq!((i.len, i.head, i.pushed), (4, 0, 6));
        assert_eq!(i.chrono_slot(0), 0);
        // wrap-around: two more rows overwrite slots 0 and 1.
        let (first, slots) = i.offer(2);
        assert_eq!((first, slots), (0, vec![0, 1]));
        assert_eq!((i.len, i.head, i.pushed), (4, 2, 8));
        let chrono: Vec<usize> = (0..4).map(|k| i.chrono_slot(k)).collect();
        assert_eq!(chrono, vec![2, 3, 0, 1]);
        // staging.
        let e = i.stage(10).unwrap_err();
        assert_eq!(e, "dropkv stage_rows rows=10 > 9");
        assert_eq!(i.staged, 0);
        i.stage(3).unwrap();
        assert_eq!(i.staged, 3);
        let e = i.take_staged(4).unwrap_err();
        assert_eq!(e, "dropkv commit_staged n=4 > staged=3");
        i.take_staged(3).unwrap();
        i.reset();
        assert_eq!((i.len, i.head, i.pushed, i.staged), (0, 0, 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl = "WL-04", suite = "none", tier = "T2", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn ladder_capture_step_cap_and_anchor() {
        // Anchor path: k_eff=2, pending full, anchor_w=Some(15) protects the highest rung <= 40-14=26 (pos 20).
        let refs = Refs::default();
        let mut pending = refs.rungs(&[10, 20, 30]);
        let step = ladder_capture_step(
            &mut pending, &refs, 40, 30, 2, GdnSnapshotPolicy::Recent, None, Some(15),
            || Ok::<_, String>(GdnSlotId(40)),
        );
        assert_eq!(step, CaptureStep::Captured { evicted: Some(10) });
        assert_eq!(positions(&pending), vec![20, 30, 40]);
        assert_eq!(*refs.decs.borrow(), vec![10]);

        // Dedup: position already pending, and session_pos not past prev_pos.
        let step = ladder_capture_step(
            &mut pending, &refs, 40, 30, 2, GdnSnapshotPolicy::Recent, None, None,
            || Ok::<_, String>(GdnSlotId(99)),
        );
        assert_eq!(step, CaptureStep::Dedup);
        let step = ladder_capture_step(
            &mut pending, &refs, 30, 30, 2, GdnSnapshotPolicy::Recent, None, None,
            || Ok::<_, String>(GdnSlotId(99)),
        );
        assert_eq!(step, CaptureStep::Dedup);

        // Rule P: above the persist cap.
        let step = ladder_capture_step(
            &mut pending, &refs, 50, 40, 2, GdnSnapshotPolicy::Recent, Some(45), None,
            || Ok::<_, String>(GdnSlotId(99)),
        );
        assert_eq!(step, CaptureStep::SkippedAbovePersist);

        // Failed, no victim.
        let refs = Refs::default();
        let mut pending = refs.rungs(&[10]);
        let step = ladder_capture_step(
            &mut pending, &refs, 20, 10, 4, GdnSnapshotPolicy::Recent, None, None,
            || Err::<GdnSlotId, _>("boom".to_string()),
        );
        assert_eq!(step, CaptureStep::Failed { restored: false });

        // Failed, shared victim, pending empty after eviction: victim restored without inc_ref.
        let refs = Refs::default();
        let mut pending = refs.rungs(&[10]);
        refs.set(10, 2);
        let step = ladder_capture_step(
            &mut pending, &refs, 20, 10, 1, GdnSnapshotPolicy::Recent, None, None,
            || Err::<GdnSlotId, _>("boom".to_string()),
        );
        assert_eq!(step, CaptureStep::Failed { restored: true });
        assert_eq!(positions(&pending), vec![10]);
        assert!(refs.decs.borrow().is_empty());

        // Failed, shared victim, pending not empty: deferred dec_ref released.
        let refs = Refs::default();
        let mut pending = refs.rungs(&[10, 20]);
        refs.set(10, 2);
        let step = ladder_capture_step(
            &mut pending, &refs, 30, 20, 2, GdnSnapshotPolicy::Recent, None, None,
            || Err::<GdnSlotId, _>("boom".to_string()),
        );
        assert_eq!(step, CaptureStep::Failed { restored: false });
        assert_eq!(positions(&pending), vec![20]);
        assert_eq!(*refs.decs.borrow(), vec![10]);
    }

    /// A 2-slot GDN pool over `Refs`: `free` slots, `tree` = published slots (LRU at the front), `evicted_other` =
    /// published slots the alloc closure had to evict (another session's rung).
    #[derive(Default)]
    struct PoolRefs {
        refs: Refs,
        free: RefCell<Vec<u32>>,
        tree: RefCell<std::collections::VecDeque<u32>>,
        evicted_other: RefCell<Vec<u32>>,
    }

    impl GdnSlotRefs for PoolRefs {
        fn inc_ref(&self, s: GdnSlotId) {
            self.refs.inc_ref(s);
        }
        fn dec_ref(&self, s: GdnSlotId) -> bool {
            let zero = self.refs.dec_ref(s);
            if zero {
                self.free.borrow_mut().push(s.0);
            }
            zero
        }
        fn ref_count(&self, s: GdnSlotId) -> u32 {
            self.refs.ref_count(s)
        }
    }

    impl PoolRefs {
        fn new(slots: &[u32]) -> Self {
            let p = PoolRefs::default();
            *p.free.borrow_mut() = slots.iter().rev().copied().collect();
            p
        }
        /// The alloc closure body: a free slot, else evict the tree's LRU slot (another session's rung), else Err.
        fn alloc(&self) -> Result<GdnSlotId, String> {
            let free = self.free.borrow_mut().pop();
            if let Some(s) = free {
                self.refs.set(s, 1);
                return Ok(GdnSlotId(s));
            }
            let front = self.tree.borrow_mut().pop_front();
            if let Some(t) = front {
                self.dec_ref(GdnSlotId(t));
                self.evicted_other.borrow_mut().push(t);
                let free = self.free.borrow_mut().pop();
                if let Some(s) = free {
                    self.refs.set(s, 1);
                    return Ok(GdnSlotId(s));
                }
            }
            Err("pool exhausted".to_string())
        }
        fn capture(&self, pending: &mut Vec<(usize, GdnSlotId)>, pos: usize, prev: usize, k: usize) -> CaptureStep {
            ladder_capture_step(
                pending, self, pos, prev, k, GdnSnapshotPolicy::Recent, None, None, || self.alloc(),
            )
        }
        /// Publish the ladder: its last rung goes to the tree (own ref), the session drops all its refs.
        fn publish(&self, pending: &mut Vec<(usize, GdnSlotId)>) {
            let last = pending.last().expect("pending rung").1;
            self.inc_ref(last);
            self.tree.borrow_mut().push_back(last.0);
            for (_, s) in pending.drain(..) {
                self.dec_ref(s);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl = "WL-04", suite = "none", tier = "T2", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn k_share_decode_end_replaces_own_rung() {
        // V07: 7 slots, region 2, mc 4 -> one rung per cold session.
        let k = k_share(max_boundary_snaps_for(7, 2, boundary_cap(2, 4)), 2, 4);
        assert_eq!(k, 1);

        // (a) Cold route: each session's decode-end rung (704) replaces its own prompt-end rung (641).
        let p = PoolRefs::new(&[0, 1]);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        assert_eq!(p.capture(&mut a, 641, 0, k), CaptureStep::Captured { evicted: None });
        assert_eq!(p.capture(&mut b, 641, 0, k), CaptureStep::Captured { evicted: None });
        assert_eq!(p.capture(&mut a, 704, 641, k), CaptureStep::Captured { evicted: Some(641) });
        let a_tree = a[0].1;
        p.publish(&mut a);
        assert_eq!(p.capture(&mut b, 704, 641, k), CaptureStep::Captured { evicted: Some(641) });
        assert!(p.evicted_other.borrow().is_empty());
        assert_eq!(p.tree.borrow().len(), 1);
        assert_eq!(p.ref_count(a_tree), 1, "A's published rung stays alive");

        // (b) Shared own victim (B's 641 slot at ref 2): the deferred dec_ref needs a free slot, so A's rung is
        // evicted. Does not occur on the cold route: a cold row's pending rungs are captured by that session alone
        // and published only after its decode-end capture (state/driver/q4m_batch_round.rs:574 before state.rs:12513;
        // solo state.rs:13015 before :13099).
        let p = PoolRefs::new(&[0, 1]);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        p.capture(&mut a, 641, 0, k);
        p.capture(&mut b, 641, 0, k);
        p.capture(&mut a, 704, 641, k);
        let a_tree = a[0].1;
        p.publish(&mut a);
        p.refs.set(b[0].1 .0, 2);
        assert_eq!(p.capture(&mut b, 704, 641, k), CaptureStep::Captured { evicted: Some(641) });
        assert_eq!(*p.evicted_other.borrow(), vec![a_tree.0]);

        // (c) RT-66 capacity limit: at most `region` cold sessions keep a published rung (plan.md section 8
        // revision 3 (h)). Four ladders A-D at k = 1 in the 2-slot pool.
        let p = PoolRefs::new(&[0, 1]);
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        p.capture(&mut a, 641, 0, k);
        p.capture(&mut b, 641, 0, k);
        assert!(matches!(p.capture(&mut c, 641, 0, k), CaptureStep::Failed { .. }));
        p.capture(&mut a, 704, 641, k);
        let a_tree = a[0].1;
        p.publish(&mut a);
        assert!(matches!(p.capture(&mut c, 641, 0, k), CaptureStep::Captured { .. }));
        assert_eq!(*p.evicted_other.borrow(), vec![a_tree.0]);
    }

    #[laiath_test_macros::laiath_test(
        wl = "WL-04", suite = "none", tier = "T2", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn cap_rungs_and_tiers_to_k() {
        // Recent selector picks protected pos 10 (not the anchor 30): fallback drops the lowest unprotected (20).
        let refs = Refs::default();
        let mut rungs = refs.rungs(&[10, 20, 30, 40]);
        let dropped = cap_rungs_to_k(&mut rungs, &refs, 3, GdnSnapshotPolicy::Recent, &[10, 30]);
        assert_eq!(dropped, vec![1]);
        assert_eq!(positions(&rungs), vec![10, 30, 40]);
        assert_eq!(*refs.decs.borrow(), vec![20]);

        // cap_tiers_to_k: union {10,20,30,40}, k=2, 10 protected -> drops 30 and 20 from both tiers.
        let resident = [(10, GdnSlotId(10)), (20, GdnSlotId(20)), (30, GdnSlotId(30))];
        let disk = [
            (20, laiath_cache::radix::DiskId(1)),
            (30, laiath_cache::radix::DiskId(2)),
            (40, laiath_cache::radix::DiskId(3)),
        ];
        let (r, d) = cap_tiers_to_k(&resident, &disk, 2, GdnSnapshotPolicy::Recent, &[10]);
        assert_eq!(r, vec![2, 1]);
        assert_eq!(d, vec![1, 0]);
    }

    #[cfg(feature = "sycl")]
    static GPU_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl = "WL-04", suite = "none", tier = "T2", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn spare_scratch_take_empty_returns_none() {
        assert!(spare_scratch_take(SpareFlavor::Cold, |_, _| true).is_none());
        assert!(spare_scratch_take(SpareFlavor::Chunked, |_, _| true).is_none());
    }

    #[cfg(feature = "sycl")]
    fn read_f32(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).expect("copy_to_host");
        v
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "CI", tier = "T2", status = "active", needs_gpu = "inference",
        model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn dropkv_ring_push_stage_commit() {
        let _g = GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GpuDevice::init");
        const ROW: usize = 4;
        let mut ring = DropKvRing::new(&gpu, 1, ROW).expect("DropKvRing::new");
        let rows = 10usize;
        let hq: Vec<f32> = (0..rows * ROW).map(|i| i as f32).collect();
        let ha: Vec<f32> = hq.iter().map(|v| v + 1000.0).collect();
        let sq = gpu.alloc::<f32>(rows * ROW).expect("alloc");
        let sa = gpu.alloc::<f32>(rows * ROW).expect("alloc");
        sq.copy_from_host(&hq).unwrap();
        sa.copy_from_host(&ha).unwrap();
        let (pq, pa) = (sq.as_ptr() as *const u8, sa.as_ptr() as *const u8);

        // f32 path: the last 8 of 10 rows are retained, slot s holds source row 2 + s.
        ring.push_rows(0, pq, false, pa, false, rows).unwrap();
        gpu.sync();
        assert_eq!((ring.pushed(0), ring.len(0)), (10, 8));
        assert_eq!(ring.chrono_slot(0, 0), 0);
        let q = read_f32(ring.q_buf(0), 8 * ROW);
        let a = read_f32(ring.a_buf(0), 8 * ROW);
        for s in 0..8 {
            for c in 0..ROW {
                assert_eq!(q[s * ROW + c], ((2 + s) * ROW + c) as f32, "q slot {s}");
                assert_eq!(a[s * ROW + c], ((2 + s) * ROW + c) as f32 + 1000.0, "a slot {s}");
            }
        }

        // staging: too many rows -> Err; 3 staged then commit_staged(4) -> Err; commit 2 overwrites slots 0, 1.
        assert!(ring.stage_rows(0, pq, false, pa, false, 10).is_err());
        ring.stage_rows(0, pq, false, pa, false, 3).unwrap();
        assert!(ring.commit_staged(4).is_err());
        ring.commit_staged(2).unwrap();
        gpu.sync();
        assert_eq!((ring.pushed(0), ring.len(0)), (12, 8));
        assert_eq!(ring.chrono_slot(0, 0), 2);
        let q = read_f32(ring.q_buf(0), 8 * ROW);
        assert_eq!(&q[0..ROW], &hq[0..ROW]);
        assert_eq!(&q[ROW..2 * ROW], &hq[ROW..2 * ROW]);
        assert_eq!(q[2 * ROW], (4 * ROW) as f32);

        // discard_staged leaves the ring unchanged and empties staging.
        ring.stage_rows(0, pq, false, pa, false, 2).unwrap();
        ring.discard_staged();
        assert!(ring.commit_staged(1).is_err());
        assert_eq!((ring.pushed(0), ring.len(0)), (12, 8));

        // reset, then the bf16 path: 0x3F80 = 1.0, 0x4000 = 2.0 widened to f32.
        ring.reset();
        assert_eq!((ring.pushed(0), ring.len(0)), (0, 0));
        let bq = gpu.alloc::<u16>(2 * ROW).expect("alloc");
        let ba = gpu.alloc::<u16>(2 * ROW).expect("alloc");
        bq.copy_from_host(&[0x3F80u16; 2 * ROW]).unwrap();
        ba.copy_from_host(&[0x4000u16; 2 * ROW]).unwrap();
        ring.push_rows(0, bq.as_ptr() as *const u8, true, ba.as_ptr() as *const u8, true, 2).unwrap();
        gpu.sync();
        assert_eq!((ring.pushed(0), ring.len(0)), (2, 2));
        let q = read_f32(ring.q_buf(0), 2 * ROW);
        let a = read_f32(ring.a_buf(0), 2 * ROW);
        assert!(q.iter().all(|&v| v == 1.0), "bf16 q widened: {q:?}");
        assert!(a.iter().all(|&v| v == 2.0), "bf16 a widened: {a:?}");
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "CI", tier = "T2", status = "active", needs_gpu = "inference",
        model = "model-agnostic", feature = "M3-batching", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn dropkv_round_bufs_new_sizes() {
        let _g = GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GpuDevice::init");
        let (cap, n_kv, n_heads, head_dim) = (64usize, 2usize, 4usize, 8usize);
        let b = DropKvRoundBufs::new(&gpu, cap, n_kv, n_heads, head_dim).expect("DropKvRoundBufs::new");
        assert_eq!(b.cap, cap);
        assert_eq!(b.scores.len(), n_kv * cap);
        assert_eq!(b.moves.len(), 3 * n_kv * cap);
        assert_eq!(b.q_stage.len(), DropKvRing::WINDOW * n_heads * head_dim);
        assert_eq!(b.a_stage.len(), DropKvRing::WINDOW * n_heads * head_dim);
        assert!(b.scratch.len() >= 1);
    }
}

#[cfg(test)]
mod radix_kv_bytes_tests {
    use super::{fa_class_block_bytes, fa_class_charge_bytes, radix_entry_kv_bytes};
    use laiath_cache::memory::BlockId;
    use laiath_cache::radix::{PathRefOutcome, PrefixEntry, PrefixMeta, RadixTree, Tier, TokenId};

    /// 30 ranks: (5 x SWA 2048, 1 x FA 1024) repeated 5 times.
    fn gemma_shape() -> (Vec<usize>, Vec<bool>) {
        let mut strides = Vec::new();
        let mut swa = Vec::new();
        for _ in 0..5 {
            for _ in 0..5 {
                strides.push(2048);
                swa.push(true);
            }
            strides.push(1024);
            swa.push(false);
        }
        (strides, swa)
    }

    fn gemma_refs() -> Vec<Vec<BlockId>> {
        (0..30).map(|_| (0..217u32).collect()).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_kv_bytes_gemma_shape() {
        let (strides, swa) = gemma_shape();
        let fa = fa_class_block_bytes(&strides, &swa, 64);
        assert_eq!(fa, Some(1_310_720));
        assert_eq!(radix_entry_kv_bytes(&gemma_refs(), fa, 12345), 217 * 1_310_720);
        assert_eq!(217 * 1_310_720, 284_426_240);
        assert_eq!(radix_entry_kv_bytes(&[], fa, 12345), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_kv_bytes_gemma_mtp_uses_pool_block_bytes() {
        // RV-4 / V08 CL4-MTP: with MTP weights the pool block costs 2 x the FA-class
        // formula (`[kv_pool] block_bytes=2621440` vs 1310720); the charge must use the
        // pool's bytes, the pin budget's unit, not the formula.
        let (strides, swa) = gemma_shape();
        let formula = fa_class_block_bytes(&strides, &swa, 64);
        assert_eq!(formula, Some(1_310_720));
        let pool_mtp = 2 * 1_310_720;
        let fa = fa_class_charge_bytes(formula, Some(pool_mtp));
        assert_eq!(fa, Some(2_621_440));
        // V08 bind: blocks=156 must be charged 156 pool blocks, never half of them.
        let refs: Vec<Vec<BlockId>> = (0..30).map(|_| (0..156u32).collect()).collect();
        let charge = radix_entry_kv_bytes(&refs, fa, 12345);
        assert_eq!(charge, 156 * 2_621_440);
        assert_eq!(charge / pool_mtp, 156, "pinned_blocks in pool units == blocks");
        // A pin of 30% of a 1032-block MTP pool fits at most floor(0.3 * 1032) blocks.
        let budget = (0.3 * (1032 * pool_mtp) as f64) as usize;
        assert!(radix_entry_kv_bytes(&refs, fa, 0) <= budget);
        let over: Vec<Vec<BlockId>> = (0..30).map(|_| (0..310u32).collect()).collect();
        assert!(radix_entry_kv_bytes(&over, fa, 0) > budget, "310 blocks exceed the 30% budget");
        // No pool bytes installed: the formula; no SWA rank: still None (legacy charge).
        assert_eq!(fa_class_charge_bytes(formula, None), formula);
        assert_eq!(fa_class_charge_bytes(None, Some(pool_mtp)), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_kv_bytes_non_swa_is_legacy() {
        let strides = vec![1024usize; 40];
        assert_eq!(fa_class_block_bytes(&strides, &vec![false; 40], 64), None);
        assert_eq!(fa_class_block_bytes(&[], &[], 64), None);
        let refs: Vec<Vec<BlockId>> = (0..40).map(|_| (0..100u32).collect()).collect();
        let blocks_per_layer_sum: usize = refs.iter().map(|v| v.len()).sum();
        let kv_stride = 1024usize;
        let kv_stride_bytes_per_layer = 2 * 2 * 64usize;
        let legacy = blocks_per_layer_sum * kv_stride * kv_stride_bytes_per_layer / (2 * 2) * (2 * 2);
        assert_eq!(radix_entry_kv_bytes(&refs, None, legacy), legacy);
        assert_eq!(radix_entry_kv_bytes(&refs, fa_class_block_bytes(&strides, &vec![false; 40], 64), legacy), legacy);
    }

    /// AR finalize order (state.rs finalize): the legacy charge is computed from the
    /// UNtrimmed refs before the persist trim (main's value) and passed with the trimmed
    /// refs; a non-SWA pool keeps main's untrimmed charge, a Gemma 4 pool charges the
    /// trimmed FA-class blocks.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_kv_bytes_finalize_trim_keeps_main_legacy() {
        let (kv_stride, kv_stride_bytes_per_layer) = (1024usize, 2 * 2 * 64usize);
        let main_formula = |refs: &[Vec<BlockId>]| {
            let sum: usize = refs.iter().map(|v| v.len()).sum();
            sum * kv_stride * kv_stride_bytes_per_layer / (2 * 2) * (2 * 2)
        };
        let untrimmed: Vec<Vec<BlockId>> = (0..40).map(|_| (0..100u32).collect()).collect();
        let legacy = main_formula(&untrimmed);
        let trimmed: Vec<Vec<BlockId>> = untrimmed.iter().map(|l| l[..60].to_vec()).collect();
        assert_ne!(main_formula(&trimmed), legacy, "the trim must change the per-ref sum");
        let fa_none = fa_class_block_bytes(&vec![1024usize; 40], &vec![false; 40], 64);
        assert_eq!(radix_entry_kv_bytes(&trimmed, fa_none, legacy), legacy);

        let (strides, swa) = gemma_shape();
        let fa = fa_class_block_bytes(&strides, &swa, 64);
        let g_untrimmed = gemma_refs();
        let g_trimmed: Vec<Vec<BlockId>> = g_untrimmed.iter().map(|l| l[..200].to_vec()).collect();
        assert_eq!(radix_entry_kv_bytes(&g_trimmed, fa, main_formula(&g_untrimmed)), 200 * 1_310_720);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_kv_bytes_gemma_p3_pin_applied() {
        let (strides, swa) = gemma_shape();
        let fa = fa_class_block_bytes(&strides, &swa, 64);
        let tokens: Vec<TokenId> = (0..13885u32).collect();
        let entry = |kv_bytes: usize| PrefixEntry {
            token_len: tokens.len(),
            meta: PrefixMeta { kv_bytes, tier: Tier::Resident, ..Default::default() },
            block_refs: gemma_refs(),
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        };
        let budget = 1500 * 1_310_720;
        let old = 30 * 217 * 2048 * 256;

        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(budget);
        let inserted = radix_entry_kv_bytes(&gemma_refs(), fa, old);
        assert_eq!(inserted, 284_426_240, "helper must charge FA-class bytes, not the legacy value");
        tree.insert(&tokens, entry(inserted));
        let (out, _hold) = tree.acquire_path_refs_held(&tokens, 3);
        assert!(matches!(out, PathRefOutcome::Applied { .. }), "got {out:?}");

        // Positive control: the old over-charge degrades.
        let tree2 = RadixTree::new();
        tree2.set_pin_budget_bytes(budget);
        tree2.insert(&tokens, entry(old));
        let (out2, _hold2) = tree2.acquire_path_refs_held(&tokens, 3);
        assert!(!matches!(out2, PathRefOutcome::Applied { .. }), "got {out2:?}");
    }
}

/// `LAIATH_Q4M_PF_SMALL=0`: the old host pre-prefill steps (scalar GDN zero check, per-layer block-table
/// allocations, blocking PLE zero upload) and the old qwen4moe prefill PLE GEMM staging. All exact.
pub(crate) fn q4m_pf_small_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_PF_SMALL").map_or(true, |v| v != "0"))
}

/// `x.iter().all(|&v| v == 0.0)` (+0.0 and -0.0 count as zero, NaN does not), branch-free per 64-lane chunk.
fn f32_all_zero(x: &[f32]) -> bool {
    x.chunks(64).all(|c| c.iter().fold(0u32, |a, &v| a | v.to_bits()) & 0x7fff_ffff == 0)
}
