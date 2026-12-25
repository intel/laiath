// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::KvCacheBackend;
use crate::memory::{BlockId, BlockPool, MemoryError};
use crate::radix::RadixTree;
use crate::shared_block_pool::SharedBlockPool;
use crate::LayerType;

/// Real GDN state geometry, threaded in by the caller from the model's
/// actual config. laiath-cache has no dependency on laiath-engine-base (the
/// crate that owns `ModelConfig`/`GdnConfig`), so this is a plain data
/// mirror — engine-side callers build it via
/// `laiath_engine_base::model::config::ModelConfig::gdn_geometry()`.
#[derive(Debug, Clone, Copy)]
pub struct GdnGeometry {
    pub n_v_heads: usize,
    pub s_k: usize,
    pub s_v: usize,
    pub qkv_dim: usize,
    pub conv_kernel_size: usize,
}

impl GdnGeometry {
    /// Sentinel for architectures with no GDN layers (e.g. Gemma 4).
    /// Safe: `new_inner` only reads these fields inside the
    /// `LayerType::Gdn` match arm, which never executes when `layer_types`
    /// contains no `Gdn` entries.
    pub const NONE: GdnGeometry = GdnGeometry {
        n_v_heads: 0,
        s_k: 0,
        s_v: 0,
        qkv_dim: 0,
        conv_kernel_size: 0,
    };
}

/// KV cache state for a single inference session.
///
/// Holds:
///   - FA layers: K and V for all past tokens (CPU Vec, uploaded to GPU per step)
///   - GDN layers: recurrent state S after the last processed token
///
/// All storage is CPU-side Vec<f32>. On Intel UMA (shared memory), uploading to
/// GPU is essentially free — same physical memory, no PCIe.
pub struct Session {
    /// Number of tokens processed so far (prompt + generated).
    pub pos: usize,
    /// M-RoPE (multi-axis RoPE) position delta (Phase 3, image-support
    /// epic). Mirrors transformers' per-session `rope_deltas`
    /// (`Qwen3_5MoeModel.get_rope_index`, `modeling_qwen3_5_moe.py:1600`):
    /// after a prefill, `mrope_position_delta = (max_axis_value_after_prefill
    /// + 1) - seq_len`. Decode computes each new token's M-RoPE position
    /// (all 3 axes identical — decode never introduces new image tokens)
    /// as `session.pos + mrope_position_delta`. Does NOT change `pos`'s
    /// existing role (KV-cache slice length, attention span, physical
    /// token count) — `pos` stays driven by the physical token count
    /// exactly as before this field was added. When no image was in the
    /// prefill this is exactly `0`, making decode position == `pos`
    /// exactly as today (regression guard — every current prefill call
    /// site has no image, so this is always `0` today).
    pub mrope_position_delta: i64,
    /// Precomputed 3-axis M-RoPE position ids for the FULL (fully
    /// expanded) prompt, computed once at admission time (Phase B,
    /// chunk-straddling image splice epic) via
    /// `compute_mrope_position_ids`. `Some` for any VL request whose
    /// prompt contains at least one image; `None` for text-only requests
    /// (and any session predating this feature). Chunk 2+ prefill slices
    /// the axis-0 (temporal) range `[start_pos, start_pos+chunk_len)` out
    /// of this instead of recomputing M-RoPE per chunk, which is what
    /// makes it safe for an image's splice span to straddle a
    /// prefill-chunk boundary.
    pub mrope_positions: Option<[Vec<i32>; 3]>,
    /// Maximum context length. FA KV is pre-allocated to this size.
    pub max_context: usize,

    /// Per-layer FA K cache: `[max_context, n_kv_heads, head_dim]`.
    /// `None` for GDN layers.
    pub fa_k: Vec<Option<Vec<f32>>>,
    /// Per-layer FA V cache: `[max_context, n_kv_heads, head_dim]`.
    /// `None` for GDN layers.
    pub fa_v: Vec<Option<Vec<f32>>>,

    /// Per-layer GDN recurrent state: `[n_v_heads, s_k, s_v]` (sized from the
    /// real model config, see `GdnGeometry`; 32/128/128 = 524,288 floats for
    /// Qwen3.5-35B-A3B, but this varies per architecture).
    /// `None` for FA layers.
    pub gdn_states: Vec<Option<Vec<f32>>>,

    /// Per-layer GDN conv1d state: last (kernel_size-1) tokens of QKV projection output.
    /// Shape: `[qkv_dim, kernel_size-1]` in channels-first layout (matches conv1d input format;
    /// sized from the real model config, see `GdnGeometry`).
    /// `None` for FA layers.
    pub gdn_conv_states: Vec<Option<Vec<f32>>>,

    /// qwen4exp PLE conv1d history `[10240, 9]` (channels-first, 9 = (conv_kernel-1) * ngram_size),
    /// beside the GDN conv state. `None` for every other arch; allocated by the qwen4exp decode on first use.
    pub ple_conv_state: Option<Vec<f32>>,

    /// qwen4exp PLE n-gram hash history: the last `ngram_size - 1` input tokens, oldest first.
    /// Empty until `ple_history_push`; never touched by other arches.
    pub ple_history: Vec<u32>,

    // Model dimension constants (cached to avoid passing weights everywhere)
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub gdn_n_v_heads: usize,
    pub gdn_s_k: usize,
    pub gdn_s_v: usize,
    pub gdn_qkv_dim: usize,
    pub gdn_conv_kernel_size: usize,

}

impl Session {
    /// Create a new empty session.
    ///
    /// Pre-allocates host-side f32 KV buffers for all FA layers (sized
    /// `max_context × n_kv_heads × head_dim`). Use this for the chat
    /// utility / CLI / test paths that own their own KV state.
    ///
    /// On the engine **paged** hot path, prefer
    /// [`Session::new_paged`]: K/V live in the USM-resident
    /// `SharedKvBacking` pool, so the per-session host slabs are never
    /// read or written and represent ~`16 MB × N_FA` of pure DDR waste
    /// per cold session.
    pub fn new(
        layer_types: &[LayerType],
        n_kv_heads: usize,
        head_dim: usize,
        max_context: usize,
        gdn: GdnGeometry,
    ) -> Self {
        Self::new_inner(layer_types, n_kv_heads, head_dim, max_context, gdn, true)
    }

    /// Create a new empty session for the engine **paged** path: K/V are
    /// owned by `SharedKvBacking` (USM-resident), so the host-side
    /// `fa_k`/`fa_v` slabs are skipped (the per-FA-layer slot stays
    /// `None`). GDN host states + conv states are still allocated since
    /// the engine D↔H copies them on every step.
    ///
    /// Calling `write_fa_k` / `fa_k_slice` / etc. on a session built via
    /// this constructor will panic — they assume a backing `Some(Vec)`.
    /// This matches the historical contract: those methods are flat-
    /// path-only, and the paged hot path doesn't touch them.
    pub fn new_paged(
        layer_types: &[LayerType],
        n_kv_heads: usize,
        head_dim: usize,
        max_context: usize,
        gdn: GdnGeometry,
    ) -> Self {
        Self::new_inner(layer_types, n_kv_heads, head_dim, max_context, gdn, false)
    }

    fn new_inner(
        layer_types: &[LayerType],
        n_kv_heads: usize,
        head_dim: usize,
        max_context: usize,
        gdn: GdnGeometry,
        host_fa_kv: bool,
    ) -> Self {
        let n_layers = layer_types.len();

        let gdn_n_v_heads = gdn.n_v_heads;
        let gdn_s_k = gdn.s_k;
        let gdn_s_v = gdn.s_v;
        let gdn_qkv_dim = gdn.qkv_dim;
        let gdn_conv_kernel_size = gdn.conv_kernel_size;

        let kv_stride = n_kv_heads * head_dim; // floats per token per layer
        let state_size = gdn_n_v_heads * gdn_s_k * gdn_s_v;
        let conv_state_size = gdn_qkv_dim * gdn_conv_kernel_size.saturating_sub(1);

        let mut fa_k = Vec::with_capacity(n_layers);
        let mut fa_v = Vec::with_capacity(n_layers);
        let mut gdn_states = Vec::with_capacity(n_layers);
        let mut gdn_conv_states = Vec::with_capacity(n_layers);

        for lt in layer_types {
            match lt {
                // SWA layers store KV with the same paged layout as FA;
                // only the read kernel is windowed. Allocation is identical.
                LayerType::FullAttention | LayerType::SlidingWindow => {
                    if host_fa_kv {
                        fa_k.push(Some(vec![0.0f32; max_context * kv_stride]));
                        fa_v.push(Some(vec![0.0f32; max_context * kv_stride]));
                    } else {
                        // Paged path: KV lives in SharedKvBacking on the
                        // device. Skip the host mirror.
                        fa_k.push(None);
                        fa_v.push(None);
                    }
                    gdn_states.push(None);
                    gdn_conv_states.push(None);
                }
                LayerType::Gdn => {
                    fa_k.push(None);
                    fa_v.push(None);
                    gdn_states.push(Some(vec![0.0f32; state_size]));
                    gdn_conv_states.push(Some(vec![0.0f32; conv_state_size]));
                }
            }
        }

        Self {
            pos: 0,
            mrope_position_delta: 0,
            mrope_positions: None,
            max_context,
            fa_k,
            fa_v,
            gdn_states,
            gdn_conv_states,
            ple_conv_state: None,
            ple_history: Vec::new(),
            n_kv_heads,
            head_dim,
            gdn_n_v_heads,
            gdn_s_k,
            gdn_s_v,
            gdn_qkv_dim,
            gdn_conv_kernel_size,
        }
    }

    /// Reset session state (clear KV cache, reset position to 0).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.mrope_position_delta = 0;
        self.mrope_positions = None;
        for v in self.fa_k.iter_mut().flatten() { v.fill(0.0); }
        for v in self.fa_v.iter_mut().flatten() { v.fill(0.0); }
        for v in self.gdn_states.iter_mut().flatten() { v.fill(0.0); }
        for v in self.gdn_conv_states.iter_mut().flatten() { v.fill(0.0); }
        if let Some(v) = self.ple_conv_state.as_mut() { v.fill(0.0); }
        self.ple_history.clear();
    }

    /// qwen4exp PLE token history (read): last `keep` input tokens, oldest first.
    pub fn ple_history(&self) -> &[u32] {
        &self.ple_history
    }

    /// Append one input token and keep only the last `keep` (oldest first).
    pub fn ple_history_push(&mut self, tok: u32, keep: usize) {
        self.ple_history.push(tok);
        if self.ple_history.len() > keep {
            let drop = self.ple_history.len() - keep;
            self.ple_history.drain(..drop);
        }
    }

    /// qwen4exp PLE conv state (read); `None` until the qwen4exp decode allocates it.
    pub fn ple_conv_state(&self) -> Option<&[f32]> {
        self.ple_conv_state.as_deref()
    }

    /// qwen4exp PLE conv state (write), allocated zeroed to `len` floats on first call.
    pub fn ple_conv_state_mut(&mut self, len: usize) -> &mut [f32] {
        self.ple_conv_state.get_or_insert_with(|| vec![0.0f32; len])
    }

    /// Get conv1d state for a GDN layer (read).
    /// Shape: `[qkv_dim, kernel_size-1]` in channels-first layout.
    pub fn gdn_conv_state(&self, layer_idx: usize) -> &[f32] {
        self.gdn_conv_states[layer_idx].as_ref().expect("layer is not GDN")
    }

    /// Get conv1d state for a GDN layer (write).
    pub fn gdn_conv_state_mut(&mut self, layer_idx: usize) -> &mut [f32] {
        self.gdn_conv_states[layer_idx].as_mut().expect("layer is not GDN")
    }

    /// Write K for a FA layer at a specific token position.
    pub fn write_fa_k(&mut self, layer_idx: usize, token_pos: usize, k: &[f32]) {
        let stride = self.n_kv_heads * self.head_dim;
        debug_assert_eq!(k.len(), stride);
        let buf = self.fa_k[layer_idx].as_mut().expect("layer is not FA");
        buf[token_pos * stride..(token_pos + 1) * stride].copy_from_slice(k);
    }

    /// Write V for a FA layer at a specific token position.
    pub fn write_fa_v(&mut self, layer_idx: usize, token_pos: usize, v: &[f32]) {
        let stride = self.n_kv_heads * self.head_dim;
        debug_assert_eq!(v.len(), stride);
        let buf = self.fa_v[layer_idx].as_mut().expect("layer is not FA");
        buf[token_pos * stride..(token_pos + 1) * stride].copy_from_slice(v);
    }

    /// Get K slice for a FA layer: all tokens 0..len.
    pub fn fa_k_slice(&self, layer_idx: usize, len: usize) -> &[f32] {
        let stride = self.n_kv_heads * self.head_dim;
        let buf = self.fa_k[layer_idx].as_ref().expect("layer is not FA");
        &buf[..len * stride]
    }

    /// Get V slice for a FA layer: all tokens 0..len.
    pub fn fa_v_slice(&self, layer_idx: usize, len: usize) -> &[f32] {
        let stride = self.n_kv_heads * self.head_dim;
        let buf = self.fa_v[layer_idx].as_ref().expect("layer is not FA");
        &buf[..len * stride]
    }

    /// Get GDN state for a layer (read).
    pub fn gdn_state(&self, layer_idx: usize) -> &[f32] {
        self.gdn_states[layer_idx].as_ref().expect("layer is not GDN")
    }

    /// Get GDN state for a layer (write).
    pub fn gdn_state_mut(&mut self, layer_idx: usize) -> &mut [f32] {
        self.gdn_states[layer_idx].as_mut().expect("layer is not GDN")
    }
}

// ---------------------------------------------------------------------------
// Hybrid KV Cache Coordinator (multi-session paged management)
// ---------------------------------------------------------------------------

/// Request identifier (maps to session/agent).
pub type ReqId = u64;

/// Per-request block table: tracks which physical blocks hold this request's KV data.
pub struct RequestBlockTable {
    /// FA layers: paged KV blocks in sequence order.
    /// Indexed by global layer index. `None` for GDN layers.
    pub fa_blocks: Vec<Option<Vec<BlockId>>>,

    /// GDN layers: single state block per layer.
    /// Indexed by global layer index. `None` for FA layers.
    pub gdn_blocks: Vec<Option<BlockId>>,

    /// Number of tokens currently cached for this request.
    pub num_tokens: usize,
}

/// Error types for cache operations.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),

    #[error("unknown request: {0}")]
    UnknownRequest(ReqId),

    #[error("request already exists: {0}")]
    DuplicateRequest(ReqId),
}

/// Hybrid KV Cache Coordinator.
///
/// Manages both Full Attention KV blocks and GDN recurrent state blocks
/// using a shared BlockPool. Supports multiple concurrent requests.
///
/// Architecture (from kv-cache.md §1):
/// ```text
/// KVCacheCoordinator
///   ├── BlockPool (shared, type-agnostic)
///   ├── FullAttentionManager (10 FA layers — paged KV blocks)
///   └── RecurrentStateManager (30 GDN layers — fixed state blocks)
/// ```
pub struct KVCacheCoordinator {
    pool: BlockPool,
    layer_types: Vec<LayerType>,
    n_layers: usize,
    /// Active requests.
    requests: HashMap<ReqId, RequestBlockTable>,
    /// Backend (ADR-13). `None` = not configured (test coordinators).
    /// `Some(...)` = SharedBlockPool + RadixTree. Engine-init sets this once
    /// via `with_backend()`; never mutates after.
    backend: Option<KvCacheBackend>,
}

impl KVCacheCoordinator {
    /// Create a new coordinator.
    ///
    /// `pool`: shared block pool for all allocations.
    /// `layer_types`: per-layer type (FA or GDN), length = n_layers.
    ///
    /// The resulting coordinator has no `KvCacheBackend` attached. Call
    /// `with_backend()` to install one (ADR-13) or leave it `None` for
    /// backward-compat test paths that don't exercise the new backend.
    pub fn new(pool: BlockPool, layer_types: Vec<LayerType>) -> Self {
        let n_layers = layer_types.len();
        Self {
            pool,
            layer_types,
            n_layers,
            requests: HashMap::new(),
            backend: None,
        }
    }

    /// Install a `KvCacheBackend` on this coordinator (ADR-13).
    /// Engine-init calls this exactly once. Must be called before any
    /// radix-dependent operation.
    pub fn with_backend(mut self, backend: KvCacheBackend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Borrow the backend if attached. Returns `None` for test coordinators
    /// constructed via bare `::new()`.
    pub fn backend(&self) -> Option<&KvCacheBackend> {
        self.backend.as_ref()
    }

    /// Borrow the `Arc<RadixTree>` iff a backend is attached.
    pub fn radix_tree(&self) -> Option<&Arc<RadixTree>> {
        self.backend.as_ref().map(|b| b.radix_tree())
    }

    /// Borrow the shared FA pool iff a backend is attached.
    pub fn shared_fa_pool(&self) -> Option<&Arc<SharedBlockPool>> {
        self.backend.as_ref().map(|b| &b.shared_fa_pool)
    }

    /// Borrow the shared MTP pool iff the backend is attached *and* the model
    /// has an MTP head (engine init left `shared_mtp_pool = Some(_)`).
    pub fn shared_mtp_pool(&self) -> Option<&Arc<SharedBlockPool>> {
        self.backend.as_ref()
            .and_then(|b| b.shared_mtp_pool.as_ref())
    }

    /// FR-4 reactive alloc wrapper (2026-05-13).
    ///
    /// Tries `self.pool.alloc_n(n)`. On `PoolExhausted`, if a radix
    /// tree is attached, calls `tree.evict_one_lru_inline(ResourceKind::FaBlocks)`
    /// in an outer loop until `pool.free_count() >= n` or the tree
    /// reports no more progress.
    ///
    /// # Lock discipline (BLOCKER #2 fix)
    ///
    /// The caller MUST already hold the coordinator's outer
    /// `Mutex<KVCacheCoordinator>` guard. The normal
    /// `block_release_hook` installed at engine init (`lib.rs`)
    /// re-enters that same `coord.lock()` on the `std::sync::Mutex`,
    /// which would deadlock. To avoid this we use
    /// `evict_one_lru_inline` which returns the freed BlockIds + gdn
    /// slot ids directly. We free them ourselves against `&mut self.pool`
    /// without any re-entrant lock acquisition, AND we honor the
    /// `mtp_filled` contract (two `pool.free` calls for MTP-filled
    /// entries, matching the normal hook).
    ///
    /// Bounded: each iteration evicts at most one leaf OR exits. Worst
    /// case is O(N_leaves) iterations under total exhaustion + all
    /// leaves locked, at which point `evict_one_lru_inline` returns
    /// `None` and we propagate `PoolExhausted`.
    pub fn alloc_n_with_evict(
        &mut self,
        n: usize,
        tree: Option<&RadixTree>,
    ) -> Result<Vec<BlockId>, MemoryError> {
        // Fast path.
        match self.pool.alloc_n(n) {
            Ok(ids) => return Ok(ids),
            Err(MemoryError::PoolExhausted { .. }) => {}
            Err(e) => return Err(e),
        }
        // Reactive path — need tree, otherwise propagate.
        let Some(tree) = tree else {
            return Err(MemoryError::PoolExhausted {
                total: self.pool.total_blocks(),
            });
        };
        // Evict while free_count < n and tree made progress.
        let mut no_victim = false;
        loop {
            // FIX9 C5: skip a victim whose blocks a live session still holds
            // (evicting it would free nothing). `ref_count` is a lock-free load.
            let Some(released) = tree.evict_one_lru_inline_freeing(
                crate::radix::ResourceKind::FaBlocks,
                &|ids, mtp| {
                    let r = if mtp { 2 } else { 1 };
                    ids.iter().any(|&id| matches!(self.pool.ref_count(id), Ok(c) if c == r))
                },
            ) else {
                no_victim = true;
                break; // No more evictable leaves.
            };
            // Honor mtp_filled contract: MTP entries hold 2 refs per id.
            let repeats = if released.mtp_filled { 2 } else { 1 };
            for &id in &released.block_ids {
                for _ in 0..repeats {
                    let _ = self.pool.free(id);
                }
            }
            // GDN slot release is handled inside `evict_one_lru_inline`
            // itself (2026-05-14): `gdn_release_hook` fires on the
            // inline path because it does not acquire `coord.lock()`
            // and is therefore deadlock-safe even under the outer
            // guard. `released.gdn_slots` here is observability-only —
            // the slots have already been returned to the GDN pool via
            // the hook. We intentionally do not re-release.
            if self.pool.free_count() >= n {
                break;
            }
        }
        // Final attempt.
        let result = self.pool.alloc_n(n);
        // placement_hints: no victim left and pinned entries hold part
        // of the hierarchy -> name the cause; the existing error is returned.
        if no_victim && result.is_err() && tree.pinned_bytes() > 0 {
            tracing::warn!(
                event = "alloc_blocked_by_pins",
                pinned_bytes = tree.pinned_bytes(),
                budget = tree.pin_budget(),
            );
        }
        result
    }

    /// Blocks `alloc_n_with_evict` could return to the free list right now
    /// by evicting radix entries: a block counts only when every pool ref it
    /// carries is held by an entry `RadixTree::fa_reclaimable_block_refs`
    /// counts (so blocks also held by an active request, a locked match path
    /// or `exclude_prefix`'s own match are not counted). 0 with no tree. A
    /// lower bound on what an eviction drain frees (see the tree fn: 0 when
    /// an offload demote could decline and stop the drain).
    pub fn fa_evictable_blocks(&self, exclude_prefix: &[crate::radix::TokenId]) -> usize {
        let Some(tree) = self.radix_tree() else {
            return 0;
        };
        tree.fa_reclaimable_block_refs(exclude_prefix)
            .into_iter()
            .filter(|&(id, refs)| self.pool.ref_count(id).is_ok_and(|rc| rc > 0 && rc <= refs))
            .count()
    }

    /// W5 — proactively demote the coldest tree-owned (cache) KV blocks so
    /// the pool keeps at least `reserved_live` blocks free for active-session
    /// working allocations. Call this AFTER cache grows (e.g. right after a
    /// finalize transfers a session's blocks to the radix tree).
    ///
    /// Rationale (the live↔cache thrash, defect 5): without a reserve, a
    /// session that finalizes a large prefix can fill the pool with cache;
    /// the next session's working `alloc_n_with_evict` then has to *reactively*
    /// evict that cache — and if offload is on, the eviction is a leaf demote
    /// that SPILLS (writes the snapshot to disk on the prefill-busy path).
    /// Keeping the live reserve free moves that spill OFF the latency-critical
    /// alloc path: it happens here, proactively, after the cache grew.
    ///
    /// Each iteration demotes the LRU leaf via the same inline path
    /// `alloc_n_with_evict` uses (so a GDN-bearing leaf spills KV+GDN and
    /// survives as an OnDisk router when the spill hook is installed; absent
    /// the hook it is removed). Bounded by tree progress. No-op when
    /// `reserved_live == 0` or the pool already has enough free blocks.
    pub fn enforce_kv_reserve(&mut self, tree: Option<&RadixTree>) {
        let reserve = self.pool.reserved_live();
        if reserve == 0 || self.pool.free_count() >= reserve {
            return;
        }
        let Some(tree) = tree else { return };
        loop {
            if self.pool.free_count() >= reserve {
                break;
            }
            let Some(released) = tree.evict_one_lru_inline_freeing(
                crate::radix::ResourceKind::FaBlocks,
                &|ids, mtp| {
                    let r = if mtp { 2 } else { 1 };
                    ids.iter().any(|&id| matches!(self.pool.ref_count(id), Ok(c) if c == r))
                },
            ) else {
                break; // No more evictable cache.
            };
            let repeats = if released.mtp_filled { 2 } else { 1 };
            for &id in &released.block_ids {
                for _ in 0..repeats {
                    let _ = self.pool.free(id);
                }
            }
        }
    }

    /// Allocate cache for a new request.
    ///
    /// Allocates:
    ///   - FA layers: `ceil(num_tokens / tokens_per_block)` blocks per FA layer
    ///   - GDN layers: 1 state block per GDN layer
    pub fn allocate(&mut self, req_id: ReqId, num_tokens: usize) -> Result<(), CacheError> {
        if self.requests.contains_key(&req_id) {
            return Err(CacheError::DuplicateRequest(req_id));
        }

        let tpb = self.pool.tokens_per_block;
        let fa_blocks_needed = num_tokens.div_ceil(tpb);

        let mut table = RequestBlockTable {
            fa_blocks: vec![None; self.n_layers],
            gdn_blocks: vec![None; self.n_layers],
            num_tokens,
        };

        // FR-4 reactive: if a radix tree is attached, route through
        // `alloc_n_with_evict` so pool pressure triggers LRU eviction
        // before propagating `PoolExhausted` to the caller. We clone
        // the Arc here to avoid borrow-checker conflicts with
        // `&mut self.pool` below.
        let tree_opt = self.radix_tree().cloned();
        let tree_deref = tree_opt.as_deref();
        for il in 0..self.n_layers {
            match self.layer_types[il] {
                // SWA shares FA's paged-block allocation; the read kernel is
                // what differs. Same `fa_blocks_needed` count.
                LayerType::FullAttention | LayerType::SlidingWindow => {
                    let blocks = self.alloc_n_with_evict(fa_blocks_needed, tree_deref)?;
                    table.fa_blocks[il] = Some(blocks);
                }
                LayerType::Gdn => {
                    let block = match self.alloc_n_with_evict(1, tree_deref) {
                        Ok(mut v) => v.pop().expect("alloc_n_with_evict(1) returns 1 id on Ok"),
                        Err(e) => return Err(e.into()),
                    };
                    table.gdn_blocks[il] = Some(block);
                }
            }
        }

        self.requests.insert(req_id, table);
        Ok(())
    }

    /// Free all cache blocks for a request.
    pub fn free(&mut self, req_id: ReqId) -> Result<(), CacheError> {
        let table = self.requests.remove(&req_id)
            .ok_or(CacheError::UnknownRequest(req_id))?;

        for blocks in table.fa_blocks.into_iter().flatten() {
            for bid in blocks {
                self.pool.free(bid)?;
            }
        }
        for bid in table.gdn_blocks.into_iter().flatten() {
            self.pool.free(bid)?;
        }

        Ok(())
    }

    /// Append tokens to an existing request's cache.
    ///
    /// Allocates additional FA blocks if the existing blocks are full.
    /// GDN state blocks don't grow (fixed size).
    pub fn append(&mut self, req_id: ReqId, num_new_tokens: usize) -> Result<(), CacheError> {
        let tpb = self.pool.tokens_per_block;
        // Phase 1: read-only inspect the table to compute `extra_blocks`.
        let (old_tokens, new_tokens, extra_blocks) = {
            let table = self.requests.get(&req_id)
                .ok_or(CacheError::UnknownRequest(req_id))?;
            let old_tokens = table.num_tokens;
            let new_tokens = old_tokens + num_new_tokens;
            let old_blocks = old_tokens.div_ceil(tpb);
            let new_blocks = new_tokens.div_ceil(tpb);
            (old_tokens, new_tokens, new_blocks - old_blocks)
        };
        let _ = old_tokens; // silence unused

        if extra_blocks > 0 {
            let tree_opt = self.radix_tree().cloned();
            let tree_deref = tree_opt.as_deref();
            // Collect new ids per FA layer first (needs &mut self for
            // the evict retry); then apply to the table.
            let mut per_layer_new: Vec<(usize, Vec<BlockId>)> = Vec::new();
            for il in 0..self.n_layers {
                if self.layer_types[il] == LayerType::FullAttention {
                    let new = self.alloc_n_with_evict(extra_blocks, tree_deref)?;
                    per_layer_new.push((il, new));
                }
            }
            // Now apply under a single mut borrow of the table.
            let table = self.requests.get_mut(&req_id)
                .ok_or(CacheError::UnknownRequest(req_id))?;
            for (il, new) in per_layer_new {
                if let Some(ref mut blocks) = table.fa_blocks[il] {
                    blocks.extend(new);
                }
            }
            table.num_tokens = new_tokens;
        } else {
            let table = self.requests.get_mut(&req_id)
                .ok_or(CacheError::UnknownRequest(req_id))?;
            table.num_tokens = new_tokens;
        }
        Ok(())
    }

    /// Get the block table for a request (read-only).
    pub fn block_table(&self, req_id: ReqId) -> Result<&RequestBlockTable, CacheError> {
        self.requests.get(&req_id)
            .ok_or(CacheError::UnknownRequest(req_id))
    }

    /// Get number of active requests.
    pub fn active_requests(&self) -> usize {
        self.requests.len()
    }

    /// Get the shared block pool (for monitoring).
    pub fn pool(&self) -> &BlockPool {
        &self.pool
    }

    /// Phase 2.5 — mutable access to the block pool for eviction hooks.
    /// Used by `BlockReleaseCallback` installed at engine-init to call
    /// `pool.free(block_id)` when RadixTree evicts an entry. `&mut self`
    /// because `BlockPool::free` takes `&mut self` for the free-list push
    /// (the CAS-guarded refcount itself is lock-free).
    pub fn pool_mut(&mut self) -> &mut BlockPool {
        &mut self.pool
    }
}

#[cfg(test)]
mod coord_tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M1-cache-l1,M2-cache-l2
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;

    fn make_layer_types() -> Vec<LayerType> {
        // Simplified: 4 layers (3 GDN + 1 FA), like a mini Qwen3.5
        vec![
            LayerType::Gdn,
            LayerType::Gdn,
            LayerType::Gdn,
            LayerType::FullAttention,
        ]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_coordinator_allocate_and_free() {
        let pool = BlockPool::with_blocks(64, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, make_layer_types());

        // Allocate for 32 tokens → 2 FA blocks (16 tokens/block), 3 GDN blocks
        coord.allocate(1, 32).unwrap();
        assert_eq!(coord.active_requests(), 1);

        let table = coord.block_table(1).unwrap();
        assert_eq!(table.num_tokens, 32);
        // FA layer (index 3): 2 blocks
        assert_eq!(table.fa_blocks[3].as_ref().unwrap().len(), 2);
        // GDN layers (indices 0,1,2): 1 block each
        assert!(table.gdn_blocks[0].is_some());
        assert!(table.gdn_blocks[1].is_some());
        assert!(table.gdn_blocks[2].is_some());

        // Total allocated: 2 (FA) + 3 (GDN) = 5
        assert_eq!(coord.pool().allocated_count(), 5);

        // Free
        coord.free(1).unwrap();
        assert_eq!(coord.active_requests(), 0);
        assert_eq!(coord.pool().allocated_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_coordinator_append() {
        let pool = BlockPool::with_blocks(64, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, make_layer_types());

        coord.allocate(1, 10).unwrap(); // 10 tokens → 1 FA block
        assert_eq!(coord.block_table(1).unwrap().fa_blocks[3].as_ref().unwrap().len(), 1);

        // Append 10 more → 20 tokens → needs 2 FA blocks
        coord.append(1, 10).unwrap();
        let table = coord.block_table(1).unwrap();
        assert_eq!(table.num_tokens, 20);
        assert_eq!(table.fa_blocks[3].as_ref().unwrap().len(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_coordinator_multi_request() {
        let pool = BlockPool::with_blocks(128, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, make_layer_types());

        coord.allocate(1, 16).unwrap();
        coord.allocate(2, 32).unwrap();
        assert_eq!(coord.active_requests(), 2);

        // Req 1: 1 FA block + 3 GDN = 4
        // Req 2: 2 FA blocks + 3 GDN = 5
        assert_eq!(coord.pool().allocated_count(), 9);

        coord.free(1).unwrap();
        assert_eq!(coord.active_requests(), 1);
        assert_eq!(coord.pool().allocated_count(), 5);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_coordinator_duplicate_request() {
        let pool = BlockPool::with_blocks(64, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, make_layer_types());

        coord.allocate(1, 16).unwrap();
        assert!(coord.allocate(1, 16).is_err());
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LayerType;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_history_keeps_last_two() {
        let mut s = Session::new_paged(&[LayerType::FullAttention], 1, 8, 16, GdnGeometry::NONE);
        assert!(s.ple_history().is_empty());
        assert!(s.ple_conv_state().is_none());
        for t in 1..=5u32 {
            s.ple_history_push(t, 2);
        }
        assert_eq!(s.ple_history(), &[4, 5]);
        s.ple_conv_state_mut(92160).fill(1.0);
        s.reset();
        assert!(s.ple_history().is_empty());
        let c = s.ple_conv_state().expect("slot stays allocated");
        assert_eq!(c.len(), 92160);
        assert!(c.iter().all(|&x| x == 0.0));
    }
}

#[cfg(test)]
mod session_serde_tests {
    use super::*;
    use crate::LayerType;

    // ADR-13 Phase 2.3-a — KvCacheBackend install point on KVCacheCoordinator.
    // (Module previously also held Session serialize/deserialize roundtrip
    // tests; those went away with the to_bytes_quantized helpers.)

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn coordinator_has_no_backend_after_bare_new() {
        let pool = BlockPool::with_blocks(64, 4096, 16);
        let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        assert!(coord.backend().is_none());
        assert!(coord.radix_tree().is_none());
        assert!(coord.shared_fa_pool().is_none());
        assert!(coord.shared_mtp_pool().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn coordinator_with_backend_exposes_pools_and_radix() {
        use crate::radix::RadixTree;

        let pool = BlockPool::with_blocks(64, 4096, 16);
        let shared_fa = Arc::new(SharedBlockPool::new(0, 10, 64, 64, 2048));
        let shared_mtp = Arc::new(SharedBlockPool::new(1, 1, 64, 64, 2048));
        let radix = Arc::new(RadixTree::new());

        let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
            .with_backend(KvCacheBackend::new(
                Arc::clone(&shared_fa),
                Some(Arc::clone(&shared_mtp)),
                Arc::clone(&radix),
            ));

        assert!(coord.backend().is_some());
        assert!(Arc::ptr_eq(coord.radix_tree().unwrap(), &radix));
        assert!(Arc::ptr_eq(coord.shared_fa_pool().unwrap(), &shared_fa));
        assert!(Arc::ptr_eq(coord.shared_mtp_pool().unwrap(), &shared_mtp));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn coordinator_backend_without_mtp_pool() {
        use crate::radix::RadixTree;

        let pool = BlockPool::with_blocks(64, 4096, 16);
        let shared_fa = Arc::new(SharedBlockPool::new(0, 10, 64, 64, 2048));
        let radix = Arc::new(RadixTree::new());

        let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
            .with_backend(KvCacheBackend::new(
                Arc::clone(&shared_fa),
                None,
                Arc::clone(&radix),
            ));

        assert!(coord.shared_fa_pool().is_some());
        assert!(coord.shared_mtp_pool().is_none(), "MTP-less model");
        assert!(coord.radix_tree().is_some());
    }

    // ADR-12 Q4 (P2.7-a, 2026-05-08) — strict parity invariant.
    //
    // When the coordinator has both FA and MTP shared pools installed,
    // the MTP pool's `total_blocks_per_layer` MUST equal the FA pool's.
    // They are index-aliased in a single `BlockPool` allocator per
    // ADR-12 Q1; any divergence would cause OOB BlockId lookups on the
    // side with the smaller total_blocks. `page_size` must also match
    // so a BlockId resolves to the same absolute token range in both
    // pools.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mtp_pool_strict_parity_with_fa_pool() {
        use crate::radix::RadixTree;

        let pool = BlockPool::with_blocks(128, 4096, 64);
        // ADR-12 Q4 strict parity: FA has num_layers=10 (Qwen3.6 FA count),
        // MTP has num_layers=1; total_blocks_per_layer MUST be identical.
        let shared_fa = Arc::new(SharedBlockPool::new(0, 10, 128, 64, 2048));
        let shared_mtp = Arc::new(SharedBlockPool::new(1, 1, 128, 64, 2048));
        let radix = Arc::new(RadixTree::new());

        let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
            .with_backend(KvCacheBackend::new(
                Arc::clone(&shared_fa),
                Some(Arc::clone(&shared_mtp)),
                Arc::clone(&radix),
            ));

        let fa = coord.shared_fa_pool().expect("FA pool must be present");
        let mtp = coord.shared_mtp_pool().expect("MTP pool must be present");

        assert_eq!(
            fa.total_blocks_per_layer(), mtp.total_blocks_per_layer(),
            "ADR-12 Q4: MTP total_blocks_per_layer must equal FA (index-aliased dual-pool)",
        );
        assert_eq!(
            fa.page_size(), mtp.page_size(),
            "ADR-12 Q1: page_size parity required for BlockId aliasing",
        );
        // num_layers is the only legitimate difference — FA covers all FA
        // transformer layers, MTP covers the single MTP head layer.
        assert_ne!(fa.num_layers(), mtp.num_layers(),
            "sanity: FA and MTP num_layers must differ (10 vs 1 here)");
        assert_eq!(mtp.num_layers(), 1, "MTP pool must be num_layers=1");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::LayerType;

    fn geom() -> GdnGeometry {
        GdnGeometry { n_v_heads: 2, s_k: 2, s_v: 3, qkv_dim: 4, conv_kernel_size: 3 }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23b1_state_fa_write_read_roundtrip() {
        let lts = [LayerType::FullAttention, LayerType::Gdn];
        let mut s = Session::new(&lts, 2, 2, 4, geom());
        let k = [1.0f32, 2.0, 3.0, 4.0];
        let v = [5.0f32, 6.0, 7.0, 8.0];
        s.write_fa_k(0, 1, &k);
        s.write_fa_v(0, 1, &v);
        let ks = s.fa_k_slice(0, 2);
        let vs = s.fa_v_slice(0, 2);
        assert_eq!(ks.len(), 8);
        assert_eq!(vs.len(), 8);
        assert_eq!(&ks[..4], &[0.0; 4]);
        assert_eq!(&ks[4..], &k);
        assert_eq!(&vs[4..], &v);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23b1_state_reset_clears_state() {
        let lts = [LayerType::FullAttention, LayerType::Gdn];
        let mut s = Session::new(&lts, 2, 2, 4, geom());
        s.pos = 3;
        s.mrope_position_delta = 7;
        s.mrope_positions = Some(Default::default());
        s.write_fa_k(0, 0, &[1.0; 4]);
        s.write_fa_v(0, 0, &[1.0; 4]);
        s.gdn_state_mut(1).fill(2.0);
        s.gdn_conv_state_mut(1).fill(3.0);
        s.reset();
        assert_eq!(s.pos, 0);
        assert_eq!(s.mrope_position_delta, 0);
        assert!(s.mrope_positions.is_none());
        assert!(s.fa_k_slice(0, 4).iter().all(|x| *x == 0.0));
        assert!(s.fa_v_slice(0, 4).iter().all(|x| *x == 0.0));
        assert!(s.gdn_state(1).iter().all(|x| *x == 0.0));
        assert!(s.gdn_conv_state(1).iter().all(|x| *x == 0.0));
        assert_eq!(s.gdn_state(1).len(), 12);
        assert_eq!(s.gdn_conv_state(1).len(), 8);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use crate::radix::{PinOutcome, PrefixEntry, PrefixMeta};

    const WP28C_TPB: usize = 16;

    /// Allocate `nblk` blocks from `pool` and publish them into `tree` as one
    /// leaf entry (the tree owns the single pool ref; `mtp` entries own two).
    fn wp28c_publish(
        pool: &mut BlockPool,
        tree: &RadixTree,
        first_tok: u32,
        nblk: usize,
        mtp: bool,
    ) -> (Vec<BlockId>, Vec<u32>) {
        let ids = pool.alloc_n(nblk).unwrap();
        if mtp {
            for id in &ids {
                pool.inc_ref(*id).unwrap();
            }
        }
        let toks: Vec<u32> = (0..(nblk * WP28C_TPB) as u32).map(|i| first_tok * 1000 + i).collect();
        tree.insert(
            &toks,
            PrefixEntry {
                token_len: toks.len(),
                meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
                block_refs: vec![ids.clone()],
                gdn_slot_ids: Vec::new(),
                page_size: WP28C_TPB as u32,
                mtp_filled: mtp,
                gdn_disk_ids: Vec::new(),
                gdn_host_ids: Vec::new(),
                kv_disk_id: None,
                kv_host_id: None,
                swa_window_ids: Vec::new(),
                mtp_block_refs: Vec::new(),
            },
        );
        (ids, toks)
    }

    fn wp28c_coord_with_tree(nblocks: usize, layers: Vec<LayerType>) -> (KVCacheCoordinator, Arc<RadixTree>) {
        let pool = BlockPool::with_blocks(nblocks, 4096, WP28C_TPB);
        let radix = Arc::new(RadixTree::new());
        let shared_fa = Arc::new(SharedBlockPool::new(0, 1, nblocks, WP28C_TPB, 2048));
        let coord = KVCacheCoordinator::new(pool, layers).with_backend(KvCacheBackend::new(
            shared_fa,
            None,
            Arc::clone(&radix),
        ));
        (coord, radix)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_alloc_evict_single_victim_satisfies_request() {
        let mut pool = BlockPool::with_blocks(8, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        let (a, _) = wp28c_publish(&mut pool, &tree, 1, 4, false);
        let (b, _) = wp28c_publish(&mut pool, &tree, 2, 4, false);
        assert_eq!(pool.free_count(), 0);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let got = coord.alloc_n_with_evict(4, Some(&tree)).unwrap();
        assert_eq!(got.len(), 4);
        // Exactly one leaf was evicted: the new blocks come from one entry.
        assert!(got.iter().all(|g| a.contains(g)) || got.iter().all(|g| b.contains(g)));
        assert_eq!(coord.pool().free_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_alloc_evict_loops_until_enough_free() {
        let mut pool = BlockPool::with_blocks(8, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        wp28c_publish(&mut pool, &tree, 1, 4, false);
        wp28c_publish(&mut pool, &tree, 2, 4, false);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        // One eviction frees 4 < 6, so the loop must evict a second leaf.
        let got = coord.alloc_n_with_evict(6, Some(&tree)).unwrap();
        assert_eq!(got.len(), 6);
        assert_eq!(coord.pool().free_count(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_alloc_evict_mtp_entry_frees_two_refs_per_block() {
        let mut pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        wp28c_publish(&mut pool, &tree, 1, 4, true);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let got = coord.alloc_n_with_evict(4, Some(&tree)).unwrap();
        assert_eq!(got.len(), 4);
        // Both refs were released, so the blocks returned to the free list and
        // the fresh allocation starts at refcount 1.
        for id in &got {
            assert_eq!(coord.pool().ref_count(*id).unwrap(), 1);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_alloc_evict_no_tree_and_no_victim_report_exhausted() {
        let mut pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        pool.alloc_n(4).unwrap();
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let e = coord.alloc_n_with_evict(1, None).unwrap_err();
        assert!(matches!(e, MemoryError::PoolExhausted { total: 4 }));
        // Empty tree: no victim, no pins -> same error, no pin warning path.
        let tree = RadixTree::new();
        let e = coord.alloc_n_with_evict(1, Some(&tree)).unwrap_err();
        assert!(matches!(e, MemoryError::PoolExhausted { total: 4 }));
        assert_eq!(tree.pinned_bytes(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_alloc_evict_pinned_entry_blocks_eviction() {
        let mut pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1000);
        let (_ids, toks) = wp28c_publish(&mut pool, &tree, 1, 4, false);
        assert_eq!(tree.pin_with_ttl(&toks, std::time::Duration::from_secs(60)), PinOutcome::Pinned);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let e = coord.alloc_n_with_evict(1, Some(&tree)).unwrap_err();
        assert!(matches!(e, MemoryError::PoolExhausted { total: 4 }));
        assert!(tree.pinned_bytes() > 0, "pinned bytes name the cause of the blocked alloc");
        assert_eq!(coord.pool().free_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_enforce_reserve_noop_cases() {
        let mut pool = BlockPool::with_blocks(8, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        wp28c_publish(&mut pool, &tree, 1, 4, false);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        // reserve == 0: disabled.
        coord.enforce_kv_reserve(Some(&tree));
        assert_eq!(coord.pool().free_count(), 4);
        // free >= reserve.
        coord.pool_mut().set_reserved_live(4);
        coord.enforce_kv_reserve(Some(&tree));
        assert_eq!(coord.pool().free_count(), 4);
        // free < reserve but no tree attached.
        coord.pool_mut().set_reserved_live(6);
        coord.enforce_kv_reserve(None);
        assert_eq!(coord.pool().free_count(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_enforce_reserve_evicts_until_reserve_met() {
        let mut pool = BlockPool::with_blocks(8, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        wp28c_publish(&mut pool, &tree, 1, 4, false);
        wp28c_publish(&mut pool, &tree, 2, 3, false);
        pool.set_reserved_live(4);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        assert_eq!(coord.pool().free_count(), 1);
        coord.enforce_kv_reserve(Some(&tree));
        // One victim frees 3 or 4 blocks -> free is 4 or 5, never both gone.
        let f = coord.pool().free_count();
        assert!((4..=5).contains(&f), "free_count {f}");

        // A reserve of 7 needs both entries gone (loop iterates twice).
        let mut pool2 = BlockPool::with_blocks(8, 4096, WP28C_TPB);
        let tree2 = RadixTree::new();
        wp28c_publish(&mut pool2, &tree2, 1, 4, false);
        wp28c_publish(&mut pool2, &tree2, 2, 3, false);
        pool2.set_reserved_live(7);
        let mut coord2 = KVCacheCoordinator::new(pool2, vec![LayerType::FullAttention]);
        coord2.enforce_kv_reserve(Some(&tree2));
        assert_eq!(coord2.pool().free_count(), 8);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_enforce_reserve_stops_when_no_victim() {
        let mut pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1000);
        let (_ids, toks) = wp28c_publish(&mut pool, &tree, 1, 4, false);
        assert_eq!(tree.pin_with_ttl(&toks, std::time::Duration::from_secs(60)), PinOutcome::Pinned);
        pool.set_reserved_live(3);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        coord.enforce_kv_reserve(Some(&tree));
        assert_eq!(coord.pool().free_count(), 0, "pinned entry is not evictable");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_enforce_reserve_mtp_entry_releases_both_refs() {
        let mut pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let tree = RadixTree::new();
        wp28c_publish(&mut pool, &tree, 1, 4, true);
        pool.set_reserved_live(3);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        coord.enforce_kv_reserve(Some(&tree));
        assert_eq!(coord.pool().free_count(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_append_unknown_request_errors() {
        let pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        assert!(matches!(coord.append(9, 1), Err(CacheError::UnknownRequest(9))));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_append_within_block_allocates_nothing() {
        let pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        coord.allocate(1, 10).unwrap();
        let used = coord.pool().allocated_count();
        coord.append(1, 3).unwrap();
        assert_eq!(coord.block_table(1).unwrap().num_tokens, 13);
        assert_eq!(coord.pool().allocated_count(), used);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_append_pool_exhausted_keeps_token_count() {
        let pool = BlockPool::with_blocks(4, 4096, WP28C_TPB);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        coord.allocate(1, 4 * WP28C_TPB).unwrap();
        let e = coord.append(1, 1).unwrap_err();
        assert!(matches!(e, CacheError::Memory(MemoryError::PoolExhausted { total: 4 })));
        assert_eq!(coord.block_table(1).unwrap().num_tokens, 4 * WP28C_TPB);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28c_append_evicts_tree_entry_to_grow() {
        let (mut coord, radix) = wp28c_coord_with_tree(8, vec![LayerType::FullAttention]);
        wp28c_publish(coord.pool_mut(), &radix, 1, 4, false);
        coord.allocate(1, 4 * WP28C_TPB).unwrap();
        assert_eq!(coord.pool().free_count(), 0);
        coord.append(1, WP28C_TPB).unwrap();
        let t = coord.block_table(1).unwrap();
        assert_eq!(t.num_tokens, 5 * WP28C_TPB);
        assert_eq!(t.fa_blocks[0].as_ref().unwrap().len(), 5);
    }
}

/// WP-S1q33a (plan 34.20.8 (b), (e)): a q4e hit keeps the matched chain locked until it releases it; after the
/// release the chain's private blocks drain under `alloc_n_with_evict`.
#[cfg(test)]
mod hit_chain_lock_tests {
    use super::*;
    use crate::radix::{PrefixEntry, PrefixMeta};

    const PG: usize = 4;

    /// Publish `ids` as one entry at `toks` (the tree takes `r` refs per id: 1, or 2 for an `mtp_filled` entry).
    fn put(coord: &KVCacheCoordinator, tree: &RadixTree, toks: &[u32], ids: &[BlockId], mtp: bool) {
        let r = if mtp { 2 } else { 1 };
        for &id in ids {
            for _ in 0..r {
                coord.pool().inc_ref(id).unwrap();
            }
        }
        tree.insert(
            toks,
            PrefixEntry {
                token_len: toks.len(),
                meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
                block_refs: vec![ids.to_vec()],
                gdn_slot_ids: Vec::new(),
                page_size: PG as u32,
                mtp_filled: mtp,
                gdn_disk_ids: Vec::new(),
                gdn_host_ids: Vec::new(),
                kv_disk_id: None,
                kv_host_id: None,
                swa_window_ids: Vec::new(),
                mtp_block_refs: Vec::new(),
            },
        );
    }

    /// Fresh blocks (one alloc ref each, dropped by `release_alloc_refs` once the entry holds its own refs).
    fn fresh(coord: &mut KVCacheCoordinator, n: usize) -> Vec<BlockId> {
        coord.pool_mut().alloc_n(n).unwrap()
    }

    fn release_alloc_refs(coord: &mut KVCacheCoordinator, ids: &[BlockId]) {
        for &id in ids {
            coord.pool_mut().free(id).unwrap();
        }
    }

    fn toks(first: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| first * 1000 + i).collect()
    }

    /// True iff an entry of exactly `t.len()` tokens is in the tree (match + unlock; touches the LRU clock).
    fn entry_present(tree: &RadixTree, t: &[u32]) -> bool {
        let m = tree.match_prefix_and_lock(t);
        let present = m.matched_len == t.len() && m.entry.as_ref().is_some_and(|e| e.token_len == t.len());
        tree.unlock(&m);
        present
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hit_chain_lock_blocks_tail_alloc() {
        for mtp in [false, true] {
            let mut coord = KVCacheCoordinator::new(BlockPool::with_blocks(40, 4096, PG), vec![LayerType::FullAttention]);
            let tree = RadixTree::new();
            // Older sibling branch: 10 blocks.
            let sib_t = toks(9, 10 * PG);
            let sib = fresh(&mut coord, 10);
            put(&coord, &tree, &sib_t, &sib, mtp);
            release_alloc_refs(&mut coord, &sib);
            // Parent: 8 pages, P0..P7. Leaf: 12 pages = P0..P3 (the parent's) + 8 own (L4..L11).
            let par_t = toks(1, 8 * PG);
            let par = fresh(&mut coord, 8);
            put(&coord, &tree, &par_t, &par, mtp);
            release_alloc_refs(&mut coord, &par);
            let mut leaf_t = par_t.clone();
            leaf_t.extend((0..(4 * PG) as u32).map(|i| 500_000 + i));
            let own = fresh(&mut coord, 8);
            let mut leaf_ids: Vec<BlockId> = par[..4].to_vec();
            leaf_ids.extend_from_slice(&own);
            assert_eq!(leaf_ids.len(), 12);
            put(&coord, &tree, &leaf_t, &leaf_ids, mtp);
            release_alloc_refs(&mut coord, &own);
            // Live filler: the pool is full (free 0).
            let _filler = fresh(&mut coord, 14);
            assert_eq!(coord.pool().free_count(), 0, "mtp={mtp}");

            // The hit: the match lock on the chain, then one request ref per shared id of `[0, snap)`, snap = 8 pages.
            let m = tree.match_prefix_and_lock(&leaf_t);
            assert_eq!(m.matched_len, leaf_t.len(), "mtp={mtp}: the query matches the leaf");
            let shared: Vec<BlockId> = leaf_ids[..8].to_vec();
            for &id in &shared {
                coord.pool().inc_ref(id).unwrap();
            }

            // Control (HEAD shape): the lock held, the tail alloc fails after evicting the sibling.
            let e = coord.alloc_n_with_evict(16, Some(&tree));
            assert!(matches!(e, Err(MemoryError::PoolExhausted { .. })), "mtp={mtp}: locked chain must block");
            assert_eq!(coord.pool().free_count(), 10, "mtp={mtp}: only the sibling drained");
            assert!(!entry_present(&tree, &sib_t), "mtp={mtp}: sibling evicted");
            assert!(entry_present(&tree, &leaf_t), "mtp={mtp}: locked leaf kept");

            // After the early release the chain drains: sibling -> leaf (frees L8..L11) -> parent (frees P4..P7).
            tree.unlock(&m);
            let got = coord.alloc_n_with_evict(16, Some(&tree)).expect("unlocked chain drains");
            assert_eq!(got.len(), 16, "mtp={mtp}");
            assert_eq!(coord.pool().free_count(), 2, "mtp={mtp}: 10 + 4 + 4 freed, 16 taken");
            assert!(!entry_present(&tree, &leaf_t), "mtp={mtp}: leaf drained");
            assert!(!entry_present(&tree, &par_t), "mtp={mtp}: parent drained");
            for &id in &shared {
                let rc = coord.pool().ref_count(id).unwrap();
                assert!(rc >= 1, "mtp={mtp}: shared block {id} lost its request ref");
                if mtp {
                    assert_eq!(rc, 1, "mtp={mtp}: only the request's ref is left on {id}");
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
    fn hit_snap_equals_leaf_not_evictable() {
        let mut coord = KVCacheCoordinator::new(BlockPool::with_blocks(40, 4096, PG), vec![LayerType::FullAttention]);
        let tree = RadixTree::new();
        // Parent: 8 pages P0..P7. Leaf: 10 pages = P0..P3 + 6 own, wholly shared with the request (snap == leaf pages).
        let par_t = toks(1, 8 * PG);
        let par = fresh(&mut coord, 8);
        put(&coord, &tree, &par_t, &par, false);
        release_alloc_refs(&mut coord, &par);
        let mut leaf_t = par_t.clone();
        leaf_t.extend((0..(2 * PG) as u32).map(|i| 500_000 + i));
        let own = fresh(&mut coord, 6);
        let mut leaf_ids: Vec<BlockId> = par[..4].to_vec();
        leaf_ids.extend_from_slice(&own);
        assert_eq!(leaf_ids.len(), 10);
        put(&coord, &tree, &leaf_t, &leaf_ids, false);
        release_alloc_refs(&mut coord, &own);
        // 8 + 6 used; the filler leaves 0 free.
        let _filler = fresh(&mut coord, 26);
        assert_eq!(coord.pool().free_count(), 0);

        let m = tree.match_prefix_and_lock(&leaf_t);
        assert_eq!(m.matched_len, leaf_t.len());
        for &id in &leaf_ids {
            coord.pool().inc_ref(id).unwrap();
        }
        tree.unlock(&m);
        let evictable = coord.fa_evictable_blocks(&[]);
        eprintln!("U1b fa_evictable_blocks(&[]) = {evictable}");

        // The parent's private P4..P7 (4 blocks) are what the request needs, but the leaf, wholly shared with the
        // request, frees nothing: C5 skips it, so the parent never becomes a leaf.
        let e = coord.alloc_n_with_evict(4, Some(&tree));
        assert!(matches!(e, Err(MemoryError::PoolExhausted { .. })), "C5 keeps the chain unreachable");
        assert!(entry_present(&tree, &leaf_t), "the leaf is still in the tree: C5 skipped it, no empty pool");
        assert!(entry_present(&tree, &par_t), "the parent never became a leaf");
        assert_eq!(coord.pool().free_count(), 0);
    }
}
