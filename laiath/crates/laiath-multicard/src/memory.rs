// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card memory (WP4a, plan.md section 5): per-card KV / GDN pools and per-slot session caches from the
//! per-card geometry, one block / slot id space for both cards.
//!
//! The first half is host-only (geometry numbers, the cross-rank check records) so `tests/forward_unit.rs` can
//! include this file with `#[path]` without the `sycl` feature: nothing in it names a SYCL type, and the device
//! half (`cfg(feature = "sycl")`) uses external crate paths only (no `crate::`; `laiath_multicard::` resolves through `extern crate self` in lib.rs), so the include compiles either way.
//! The module itself is declared by `lib.rs` (WP1a) behind `feature = "sycl"`.

// ------------------------------------------------------------------------------------------------------------
// Host half: pool geometry (U2) and the cross-rank check records (DA-4).
// ------------------------------------------------------------------------------------------------------------

/// KV page size in tokens (single card: 64, `lib.rs` `page_size`).
pub const PAGE: usize = 64;
/// Bytes of one indexer row of one token of one FA layer: `IDX_ROW` = 256 u16 (raw key [0, 128) and pooled key
/// [128, 256)); the device half asserts `laiath_kernels::qwen4exp_indexer::IDX_ROW * 2 == IDX_ROW_BYTES`.
pub const IDX_ROW_BYTES: usize = 512;

/// GDN geometry of one card (rank config: 8 qk / 16 v heads of 128 on a 2-card split).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnGeom {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub s_k: usize,
    pub s_v: usize,
    pub conv_kernel: usize,
}

impl GdnGeom {
    /// `GdnConfig::qkv_dim` of the single-card code: `2 * n_qk * s_k + n_v * s_v`.
    pub fn qkv_dim(&self) -> usize {
        2 * self.n_qk_heads * self.s_k + self.n_v_heads * self.s_v
    }
    /// `GdnConfig::state_size`: recurrent state elements of one GDN layer.
    pub fn state_elems(&self) -> usize {
        self.n_v_heads * self.s_k * self.s_v
    }
    /// Conv state elements of one GDN layer (`qkv_dim * (conv_kernel - 1)`, `GdnStatePool::new`).
    pub fn conv_elems(&self) -> usize {
        self.qkv_dim() * (self.conv_kernel - 1)
    }
}

/// Sizes of one card's pools. The helper `qwen4moe_kv::block_bytes` assumes 2048 B per token per layer (single
/// card) and gives 1,638,400; this computes the per-card bytes itself (983,040).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolGeometry {
    pub fa_layers: usize,
    pub page: usize,
    /// `n_kv_heads * head_dim` of the rank config (256 per card).
    pub kv_stride: usize,
    /// K + V bf16 bytes of one token of one layer.
    pub kv_bytes_per_token_layer: usize,
    pub idx_bytes_per_token_layer: usize,
    /// Bytes of one 64-token block over all FA layers (K, V and index rows).
    pub block_bytes: usize,
    pub gdn_layers: usize,
    pub gdn_state_elems: usize,
    pub gdn_conv_elems: usize,
    /// f32 bytes of one GDN slot (all GDN layers, state + conv, plus the PLE slab).
    pub gdn_slot_bytes: usize,
}

/// Geometry of one card's pools. `ple_elems` is the PLE conv-state slab every slot carries (replicated).
pub fn pool_geometry(
    fa_layers: usize, page: usize, n_kv_heads: usize, head_dim: usize, gdn_layers: usize, gdn: GdnGeom, ple_elems: usize,
) -> PoolGeometry {
    let kv_stride = n_kv_heads * head_dim;
    let kv_bytes_per_token_layer = 2 * kv_stride * 2; // K and V, bf16
    let idx_bytes_per_token_layer = IDX_ROW_BYTES;
    let block_bytes = page * fa_layers * (kv_bytes_per_token_layer + idx_bytes_per_token_layer);
    let gdn_slot_bytes = 4 * (gdn_layers * (gdn.state_elems() + gdn.conv_elems()) + ple_elems);
    PoolGeometry {
        fa_layers,
        page,
        kv_stride,
        kv_bytes_per_token_layer,
        idx_bytes_per_token_layer,
        block_bytes,
        gdn_layers,
        gdn_state_elems: gdn.state_elems(),
        gdn_conv_elems: gdn.conv_elems(),
        gdn_slot_bytes,
    }
}

/// 64-bit FNV-1a over `bytes` (the hash of the `MC-IDX` / `MC-MOE-IDS` records; any fixed function works, both
/// ranks use this one).
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Indexer selection of one FA layer of one decode step (DA-4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdxRow {
    pub layer: u32,
    /// `n_vis > top_g`: the sparse regime (top_g of the groups selected).
    pub sparse: bool,
    pub hash: u64,
}

/// Top-8 ids + weights of one MoE layer of one decode step (DA-4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeRow {
    pub layer: u32,
    pub hash: u64,
}

/// What one rank records during a decode step with `check_replicated` (plan 6.6): the per-layer indexer
/// selection hash, the per-layer top-8 hash, and the local-expert hit counts (EP imbalance record).
/// The harness joins both ranks' records (`join_idx_lines` / `join_moe_lines`) and prints the summaries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McChecks {
    pub idx: Vec<IdxRow>,
    pub moe: Vec<MoeRow>,
    /// Selections of each local expert (index = id - expert_base), accumulated over steps with `merge`.
    pub expert_counts: Vec<u32>,
}

impl McChecks {
    /// Appends another step's records; counts add up.
    pub fn merge(&mut self, other: McChecks) {
        self.idx.extend(other.idx);
        self.moe.extend(other.moe);
        if self.expert_counts.len() < other.expert_counts.len() {
            self.expert_counts.resize(other.expert_counts.len(), 0);
        }
        for (a, b) in self.expert_counts.iter_mut().zip(other.expert_counts) {
            *a += b;
        }
    }

    /// Packs the record into u32 words (`RankOut::tokens` carries them to the control thread):
    /// `[n_idx, n_moe, n_counts, (layer, sparse, lo, hi) * n_idx, (layer, lo, hi) * n_moe, counts...]`.
    pub fn to_words(&self) -> Vec<u32> {
        let mut w = vec![self.idx.len() as u32, self.moe.len() as u32, self.expert_counts.len() as u32];
        for r in &self.idx {
            w.extend([r.layer, r.sparse as u32, r.hash as u32, (r.hash >> 32) as u32]);
        }
        for r in &self.moe {
            w.extend([r.layer, r.hash as u32, (r.hash >> 32) as u32]);
        }
        w.extend(&self.expert_counts);
        w
    }

    /// Inverse of [`Self::to_words`]; `None` for a malformed word list.
    pub fn from_words(w: &[u32]) -> Option<McChecks> {
        let (ni, nm, nc) = (*w.first()? as usize, *w.get(1)? as usize, *w.get(2)? as usize);
        if w.len() != 3 + 4 * ni + 3 * nm + nc {
            return None;
        }
        let mut at = 3;
        let mut out = McChecks::default();
        for _ in 0..ni {
            out.idx.push(IdxRow { layer: w[at], sparse: w[at + 1] != 0, hash: w[at + 2] as u64 | ((w[at + 3] as u64) << 32) });
            at += 4;
        }
        for _ in 0..nm {
            out.moe.push(MoeRow { layer: w[at], hash: w[at + 1] as u64 | ((w[at + 2] as u64) << 32) });
            at += 3;
        }
        out.expert_counts = w[at..].to_vec();
        Some(out)
    }
}

/// Per FA layer line `MC-IDX layer=<l> sparse=<0|1> hash0=<h> hash1=<h>` for every row both ranks recorded, and
/// the counts of `MC-IDX-HASH-SUMMARY equal=<n> sparse=<s>` (`equal` = rows whose two hashes match, `sparse` =
/// rows in the sparse regime). The harness prints the lines and the summary.
pub fn join_idx_lines(a: &McChecks, b: &McChecks) -> (Vec<String>, usize, usize) {
    let (mut lines, mut equal, mut sparse) = (Vec::new(), 0, 0);
    for (x, y) in a.idx.iter().zip(&b.idx) {
        lines.push(format!("MC-IDX layer={} sparse={} hash0={:016x} hash1={:016x}", x.layer, x.sparse as u8, x.hash, y.hash));
        equal += (x.layer == y.layer && x.hash == y.hash) as usize;
        sparse += x.sparse as usize;
    }
    (lines, equal, sparse)
}

/// Per MoE layer line `MC-MOE-IDS layer=<l> hash0=<h> hash1=<h>` and the count of `MC-MOE-IDS-SUMMARY equal=<n>`.
pub fn join_moe_lines(a: &McChecks, b: &McChecks) -> (Vec<String>, usize) {
    let (mut lines, mut equal) = (Vec::new(), 0);
    for (x, y) in a.moe.iter().zip(&b.moe) {
        lines.push(format!("MC-MOE-IDS layer={} hash0={:016x} hash1={:016x}", x.layer, x.hash, y.hash));
        equal += (x.layer == y.layer && x.hash == y.hash) as usize;
    }
    (lines, equal)
}

/// Max over mean of the local-expert hit counts (1.0 = even; 0.0 when nothing was counted).
pub fn max_over_mean(counts: &[u32]) -> f64 {
    let sum: u64 = counts.iter().map(|&c| c as u64).sum();
    if counts.is_empty() || sum == 0 {
        return 0.0;
    }
    let max = *counts.iter().max().unwrap() as f64;
    max / (sum as f64 / counts.len() as f64)
}

/// `MC-EXPERT-HIST rank=<r> max_over_mean=<v>` (printed once per rank by the harness).
pub fn expert_hist_line(rank: usize, counts: &[u32]) -> String {
    format!("MC-EXPERT-HIST rank={rank} max_over_mean={:.3}", max_over_mean(counts))
}

// ------------------------------------------------------------------------------------------------------------
// Device half.
// ------------------------------------------------------------------------------------------------------------

#[cfg(feature = "sycl")]
pub use dev::*;

#[cfg(feature = "sycl")]
mod dev {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use anyhow::{anyhow, bail, Context, Result};
    use laiath_cache::memory::BlockId;
    use laiath_engine_base::cache::{KVCacheCoordinator, Session};
    use laiath_engine_base::model::arch::qwen4moe_kv::Qwen4MoeKv;
    use laiath_engine_base::model::arch::qwen4moe_ple::ple_state_elems;
    use laiath_engine_base::model::forward::qwen4moe::Qwen4MoeDecodeScratch;
    use laiath_engine_base::model::gdn_state_pool::GdnStatePool;
    use laiath_engine_base::model::scratch::ScratchBuffers;
    use laiath_engine_base::model::session_cache::GpuSessionCache;
    use laiath_engine_base::model::shared_kv_backing::SharedKvBacking;
    use laiath_engine_base::model::weights::{LayerType, ModelWeights};
    use laiath_kernels::gpu::GpuDevice;
    use laiath_multicard_kernels::qwen4moe_mc as mck;

    use laiath_multicard::blocks::mc_moe::McMoeScratch;

    struct SlotIdsEntry {
        epoch: u64,
        ids: Vec<BlockId>,
        /// Seeded by the driver: the driver owns the ids, `release` does not free them.
        driver_owned: bool,
    }

    /// One block id space for both cards (plan 5.1). Both workers ask for "the first `n` ids of
    /// slot `s`"; the first asker draws the missing ids from the shared coordinator, the second reads the same list,
    /// so a block table is identical on both cards. `epoch` counts the slot's releases: the card that processes
    /// `SlotFree` second finds the entry already released and frees nothing (a peer that has moved on to a new
    /// use of the slot is never hit by a late free).
    pub struct SlotBlockIds {
        coord: Arc<Mutex<KVCacheCoordinator>>,
        map: Mutex<HashMap<usize, SlotIdsEntry>>,
    }

    impl SlotBlockIds {
        pub fn new(coord: Arc<Mutex<KVCacheCoordinator>>) -> Self {
            Self { coord, map: Mutex::new(HashMap::new()) }
        }

        /// The driver already allocated the slot's block ids from its own coordinator (served mode): both cards use them.
        pub fn seed(&self, slot: usize, epoch: u64, ids: Vec<BlockId>) {
            self.map.lock().expect("slot ids").insert(slot, SlotIdsEntry { epoch, ids, driver_owned: true });
        }

        /// A radix hit (WP7c): the driver took one coordinator reference on each of `ids` for this session (shared
        /// head blocks `inc_ref`'d, the copy-on-write tail block allocated), so the slot owns them and `release`
        /// frees one reference each, exactly like ids drawn by `ensure`. Both cards then use the same list;
        /// `ensure` appends the blocks the suffix and decode need. `epoch` is the slot's release epoch (the number of
        /// `SlotFree` commands both workers completed for it since the runtime was built).
        pub fn seed_owned(&self, slot: usize, epoch: u64, ids: Vec<BlockId>) {
            self.map.lock().expect("slot ids").insert(slot, SlotIdsEntry { epoch, ids, driver_owned: false });
        }

        /// The first `n` ids of `slot` when the slot already holds at least `n` at `epoch`; never allocates (the
        /// radix insert at finalize must not invent blocks for a slot whose ids belong to a dead runtime).
        pub fn peek(&self, slot: usize, epoch: u64, n: usize) -> Option<Vec<BlockId>> {
            let map = self.map.lock().ok()?;
            let e = map.get(&slot)?;
            (e.epoch == epoch && e.ids.len() >= n).then(|| e.ids[..n].to_vec())
        }

        /// First `n` ids of `slot` at release epoch `epoch`, allocating the missing ones (coordinator lock held
        /// only for the allocation, as `grow_paged_blocks`).
        pub fn ensure(&self, slot: usize, epoch: u64, n: usize) -> Result<Vec<BlockId>> {
            let mut map = self.map.lock().map_err(|_| anyhow!("slot ids mutex poisoned"))?;
            let e = map.entry(slot).or_insert(SlotIdsEntry { epoch, ids: Vec::new(), driver_owned: false });
            if e.epoch != epoch {
                bail!("slot {slot}: block ids at epoch {} asked at epoch {epoch}", e.epoch);
            }
            if e.ids.len() < n {
                let extra = n - e.ids.len();
                let mut guard = self.coord.lock().map_err(|_| anyhow!("coord mutex poisoned"))?;
                let tree = guard.radix_tree().cloned();
                let more = guard
                    .alloc_n_with_evict(extra, tree.as_deref())
                    .map_err(|err| anyhow::Error::new(err).context(format!("BlockPool.alloc_n_with_evict({extra}) failed")))?;
                e.ids.extend(more);
            }
            Ok(e.ids[..n].to_vec())
        }

        /// Frees the slot's ids once (the first of the two cards to release at `epoch`); a no-op for the second.
        pub fn release(&self, slot: usize, epoch: u64) -> Result<()> {
            let mut map = self.map.lock().map_err(|_| anyhow!("slot ids mutex poisoned"))?;
            let Some(e) = map.get_mut(&slot) else { return Ok(()) };
            if e.epoch != epoch {
                return Ok(());
            }
            e.epoch += 1;
            let ids = std::mem::take(&mut e.ids);
            if e.driver_owned {
                e.driver_owned = false;
                return Ok(());
            }
            let mut guard = self.coord.lock().map_err(|_| anyhow!("coord mutex poisoned"))?;
            for id in ids {
                guard.pool_mut().free(id).map_err(|err| anyhow!("slot {slot}: free block {id}: {err:?}"))?;
            }
            Ok(())
        }
    }

    /// Returns a dead runtime's references: every entry the driver does not own frees each id once. Never panics
    /// (a poisoned lock is logged and skipped). The last `Arc<RankShared>` is dropped in `mc_build_runtime` /
    /// `mc_drop_runtime` under `MC_RT` / `MC_SESS`, never under `state.coord`, so taking the coordinator lock here
    /// cannot deadlock.
    impl Drop for SlotBlockIds {
        fn drop(&mut self) {
            let Ok(map) = self.map.get_mut() else {
                eprintln!("[multicard] SlotBlockIds drop: slot map poisoned, block ids not returned");
                return;
            };
            let Ok(mut guard) = self.coord.lock() else {
                eprintln!("[multicard] SlotBlockIds drop: coordinator poisoned, block ids not returned");
                return;
            };
            for (slot, e) in map.iter_mut() {
                let ids = std::mem::take(&mut e.ids);
                if e.driver_owned {
                    continue;
                }
                for id in ids {
                    if let Err(err) = guard.pool_mut().free(id) {
                        eprintln!("[multicard] SlotBlockIds drop: slot {slot}: free block {id}: {err:?}");
                    }
                }
            }
        }
    }

    /// Empties every per-layer host block table so the cache's own `Drop` (which frees the table's ids into the
    /// coordinator) frees nothing from the shared id space: `SlotBlockIds` is the only owner of those references.
    pub(crate) fn detach_shared_block_tables(tables: &mut Option<Vec<Vec<i32>>>) {
        if let Some(t) = tables.as_mut() {
            for layer in t.iter_mut() {
                layer.clear();
            }
        }
    }

    /// The host `Session` and device cache of one slot on one card.
    pub struct SlotState {
        pub session: Session,
        pub gc: GpuSessionCache,
    }

    /// Everything the multi-card layer allocates for one card's KV and GDN state.
    pub struct CardMemory {
        pub geo: PoolGeometry,
        pub total_blocks: usize,
        pub max_ctx: usize,
        pub backing: Arc<SharedKvBacking>,
        pub backend: laiath_cache::KvCacheBackend,
        pub gdn_pool: Arc<GdnStatePool>,
        /// `Qwen4MoeKv::new(10, config.n_heads, top_k)`: `n_q_heads` is the FA query head count the sparse FA, the
        /// fa_q row stride and the idx_attn kernels read (8 on a rank, with n_kv 1); the indexer heads are fixed in
        /// the kernels (`IDX_Q_DIM`) and replicated on every card.
        pub kv: Qwen4MoeKv,
        pub coord: Arc<Mutex<KVCacheCoordinator>>,
        pub ids: Arc<SlotBlockIds>,
        slots: HashMap<usize, SlotState>,
        epochs: HashMap<usize, u64>,
    }

    impl CardMemory {
        /// Allocates this card's KV backing (stride 256, with index pools), its GDN snapshot pool and the pool
        /// descriptor backend. `total_blocks` and `gdn_slots` are the same on both cards.
        pub fn new(
            gpu: &GpuDevice, weights: &ModelWeights, total_blocks: usize, max_ctx: usize, gdn_slots: u32,
            coord: Arc<Mutex<KVCacheCoordinator>>, ids: Arc<SlotBlockIds>,
        ) -> Result<Self> {
            let g4 = weights.qwen4moe.as_ref().ok_or_else(|| anyhow!("multicard memory: model has no qwen4moe globals"))?;
            let fa_layers = weights.layer_types.iter().filter(|t| matches!(t, LayerType::FullAttention)).count();
            let gdn_layers = weights.layer_types.iter().filter(|t| matches!(t, LayerType::Gdn)).count();
            let gc = weights.config.gdn();
            let gdn = GdnGeom { n_qk_heads: gc.n_qk_heads, n_v_heads: gc.n_v_heads, s_k: gc.s_k, s_v: gc.s_v, conv_kernel: gc.conv_kernel };
            // The pool sizes below are the host numbers; the single-card config helpers must agree with them.
            if gdn.qkv_dim() != gc.qkv_dim() || gdn.state_elems() != gc.state_size() {
                bail!("multicard memory: GDN geometry {gdn:?} disagrees with the config helpers");
            }
            let ple_elems = ple_state_elems(&g4.ple_params);
            let geo = pool_geometry(fa_layers, PAGE, weights.n_kv_heads, weights.head_dim, gdn_layers, gdn, ple_elems);
            if geo.kv_stride != 256 {
                bail!("multicard memory: per-card kv stride {} (n_kv {} x head_dim {}) is not 256", geo.kv_stride, weights.n_kv_heads, weights.head_dim);
            }
            if laiath_kernels::qwen4exp_indexer::IDX_ROW * 2 != IDX_ROW_BYTES {
                bail!("multicard memory: indexer row is {} B, expected {IDX_ROW_BYTES}", laiath_kernels::qwen4exp_indexer::IDX_ROW * 2);
            }
            if total_blocks * PAGE < max_ctx {
                bail!("multicard memory: {total_blocks} blocks of {PAGE} cannot hold max_ctx {max_ctx}");
            }
            let key = format!("{}.attention.indexer.top_k", weights.config.arch);
            let top_k = weights.gguf.get_u32(&key).map_err(|e| anyhow!("multicard memory: {e}"))? as usize;

            let backing = Arc::new(
                SharedKvBacking::alloc(gpu, fa_layers, total_blocks, PAGE, geo.kv_stride)
                    .context("multicard memory: KV backing")?
                    .with_qwen4moe_idx(gpu)
                    .context("multicard memory: index pool")?,
            );
            let shared_fa = Arc::new(laiath_cache::SharedBlockPool::new(0, fa_layers, total_blocks, PAGE, geo.kv_stride));
            let radix = Arc::new(laiath_cache::radix::RadixTree::new());
            let backend = laiath_cache::KvCacheBackend::new(shared_fa, None, radix);
            let gdn_pool = Arc::new(
                GdnStatePool::with_geometry(gpu, gdn_layers, geo.gdn_state_elems, geo.gdn_conv_elems, gdn_slots, ple_elems)
                    .context("multicard memory: GDN pool")?,
            );
            println!(
                "MC-MEM block_bytes={} total_blocks={} kv_bytes={} gdn_slot_bytes={} gdn_slots={gdn_slots}",
                geo.block_bytes, total_blocks, geo.block_bytes * total_blocks, geo.gdn_slot_bytes
            );
            Ok(Self {
                geo,
                total_blocks,
                max_ctx,
                backing,
                backend,
                gdn_pool,
                kv: Qwen4MoeKv::new(fa_layers, weights.config.n_heads, top_k),
                coord,
                ids,
                slots: HashMap::new(),
                epochs: HashMap::new(),
            })
        }

        /// The slot's `Session` and cache, created on first use (cold state; a prefill at pos 0 initialises it).
        pub fn open_slot(&mut self, slot: usize, weights: &ModelWeights, gpu: &GpuDevice) -> Result<&mut SlotState> {
            if !self.slots.contains_key(&slot) {
                let session = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, self.max_ctx, weights.config.gdn_geometry());
                let gc = GpuSessionCache::from_session_with_paged(
                    &session, weights, gpu, &self.backend, Some(self.gdn_pool.clone()), Some(self.backing.clone()),
                    None, None, None, self.coord.clone(),
                )
                .with_context(|| format!("multicard memory: session cache of slot {slot}"))?;
                self.slots.insert(slot, SlotState { session, gc });
            }
            Ok(self.slots.get_mut(&slot).expect("slot just inserted"))
        }

        pub fn slot_mut(&mut self, slot: usize) -> Option<&mut SlotState> {
            self.slots.get_mut(&slot)
        }

        /// Block-table growth so a write at `abs_pos_after` has a page, from the shared id space (never from the
        /// cache's own `ensure_paged_block_capacity*`, which would draw different ids on each card).
        pub fn ensure_blocks(&mut self, slot: usize, abs_pos_after: usize) -> Result<()> {
            let epoch = *self.epochs.get(&slot).unwrap_or(&0);
            let need = (abs_pos_after + 1).div_ceil(PAGE);
            let st = self.slots.get_mut(&slot).ok_or_else(|| anyhow!("ensure_blocks: slot {slot} is not open"))?;
            let have = st.gc.fa_block_tables.as_ref().and_then(|t| t.first()).map(|t| t.len()).unwrap_or(0);
            if need <= have {
                return Ok(());
            }
            let cap = st.gc.fa_block_tables_dev.as_ref().and_then(|v| v.first()).map(|b| b.len()).unwrap_or(0);
            if need > cap {
                bail!("ensure_blocks: pos {abs_pos_after} needs {need} blocks, the block table holds {cap}");
            }
            let ids: Vec<i32> = self.ids.ensure(slot, epoch, need)?.into_iter().map(|b| b as i32).collect();
            if let Some(tables) = st.gc.fa_block_tables.as_mut() {
                for t in tables.iter_mut() {
                    t.clear();
                    t.extend_from_slice(&ids);
                }
            }
            if let (Some(host), Some(dev)) = (st.gc.fa_block_tables.as_ref(), st.gc.fa_block_tables_dev.as_mut()) {
                for (h, d) in host.iter().zip(dev.iter_mut()) {
                    d.copy_from_host(h)?;
                }
            }
            Ok(())
        }

        /// `CardCmd::SlotFree`: drops the slot's session and cache and returns its block ids (once for both cards).
        pub fn free_slot(&mut self, slot: usize) -> Result<()> {
            if let Some(mut st) = self.slots.remove(&slot) {
                // The shared ids belong to `SlotBlockIds`; the cache must not free them in its Drop.
                detach_shared_block_tables(&mut st.gc.fa_block_tables);
            }
            let epoch = self.epochs.entry(slot).or_insert(0);
            self.ids.release(slot, *epoch)?;
            *epoch += 1;
            Ok(())
        }
    }

    impl Drop for CardMemory {
        /// Runtime teardown: the slots' caches must not free the shared ids (`SlotBlockIds::drop` returns them).
        fn drop(&mut self) {
            for st in self.slots.values_mut() {
                detach_shared_block_tables(&mut st.gc.fa_block_tables);
            }
        }
    }

    /// What `RankState::new` needs from the shard spec and the runtime configuration (primitives only).
    #[derive(Debug, Clone, Copy)]
    pub struct RankInit {
        pub rank: usize,
        /// Level Zero index of this card (the RT-37 owner check).
        pub l0_index: i32,
        /// First global expert owned by this rank (`ShardSpec::experts.start`) and the router width (256).
        pub expert_base: usize,
        pub n_router: usize,
        /// Rows of the LM-head slice (`ShardSpec::vocab_rows.len()`, 124160).
        pub lm_rows: usize,
        pub total_blocks: usize,
        pub max_ctx: usize,
        pub gdn_slots: u32,
        pub check_replicated: bool,
    }

    /// One card's whole forward state: the rank weights, its pools and the decode scratch. Lives on the worker
    /// thread (raw USM pointers inside never leave it).
    pub struct RankState {
        pub init: RankInit,
        pub weights: ModelWeights,
        pub mem: CardMemory,
        /// Decode scratch shared by all slots (one step at a time per card).
        pub buf: ScratchBuffers,
        pub s: Qwen4MoeDecodeScratch,
        /// EP MoE scratch (router width 256, the rank's expert range, per-card shared ffn), built by `McMoeScratch::alloc_ep`.
        pub moe: McMoeScratch,
        /// Command counter used as the `call` id of the dump writer (equal on both ranks, they run the same commands).
        pub calls: u64,
    }

    // Raw USM pointers belong to the card of the worker thread that builds and uses this state.
    unsafe impl Send for RankState {}

    impl RankState {
        /// Builds pools and scratch on the bound view `gpu`. The MoE scratch is an EP scratch (router width 256, the
        /// rank's expert range, per-card shared ffn) held in `moe` (RT-30; the engine-base `ScratchBuffers` router
        /// sizing from `weights.n_experts` = 128 only over-reads nothing: the fused EP kernels write `moe.logits`, not `buf`).
        pub fn new(
            gpu: &GpuDevice, weights: ModelWeights, init: RankInit, coord: Arc<Mutex<KVCacheCoordinator>>, ids: Arc<SlotBlockIds>,
        ) -> Result<Self> {
            let mem = CardMemory::new(gpu, &weights, init.total_blocks, init.max_ctx, init.gdn_slots, coord, ids)?;
            let g4 = weights.qwen4moe.as_ref().ok_or_else(|| anyhow!("multicard: model has no qwen4moe globals"))?;
            let key = format!("{}.hyper_connection.low_rank", weights.config.arch);
            let low_rank = weights.gguf.get_u32(&key).map_err(|e| anyhow!("multicard: {e}"))? as usize;
            let buf = ScratchBuffers::alloc_soa(gpu, 1, 1, &weights).context("multicard: scratch")?;
            let s = Qwen4MoeDecodeScratch::alloc(gpu, &weights, low_rank, &g4.ple_params).context("multicard: decode scratch")?;
            let ep = mck::MoeEp {
                n_router: init.n_router,
                expert_base: init.expert_base,
                n_local: weights.n_experts,
                shared_ffn: weights.config.moe().shared_intermediate,
            };
            let moe = McMoeScratch::alloc_ep(gpu, ep, weights.n_experts_used, weights.intermediate_size, weights.hidden_size)
                .context("multicard: EP MoE scratch")?;
            Ok(Self { init, weights, mem, buf, s, moe, calls: 0 })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use laiath_cache::memory::BlockPool;
        use laiath_cache::LayerType;

        fn coord16() -> Arc<Mutex<KVCacheCoordinator>> {
            let pool = BlockPool::with_blocks(16, 4096, 16);
            Arc::new(Mutex::new(KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])))
        }

        fn free_count(c: &Arc<Mutex<KVCacheCoordinator>>) -> usize {
            c.lock().unwrap().pool().free_count()
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn slot_ids_release_once_and_drop_frees_owned() {
            let coord = coord16();
            let ids = SlotBlockIds::new(coord.clone());
            assert_eq!(ids.ensure(0, 0, 3).unwrap().len(), 3);
            assert_eq!(free_count(&coord), 13);
            ids.release(0, 0).unwrap();
            assert_eq!(free_count(&coord), 16);
            // the second card's release at the same epoch frees nothing
            ids.release(0, 0).unwrap();
            assert_eq!(free_count(&coord), 16);

            // Drop returns an owned entry
            ids.ensure(0, 1, 2).unwrap();
            assert_eq!(free_count(&coord), 14);
            drop(ids);
            assert_eq!(free_count(&coord), 16);

            // driver-owned ids are not freed at Drop, seed_owned ids are
            let owned = coord.lock().unwrap().alloc_n_with_evict(2, None).unwrap();
            let s = SlotBlockIds::new(coord.clone());
            s.seed(0, 0, owned.clone());
            drop(s);
            assert_eq!(free_count(&coord), 14);
            let s = SlotBlockIds::new(coord.clone());
            s.seed_owned(0, 0, owned);
            drop(s);
            assert_eq!(free_count(&coord), 16);

            // negative control: an id with a second reference (radix share) stays allocated at refcount 1
            let s = SlotBlockIds::new(coord.clone());
            let id = s.ensure(0, 0, 1).unwrap()[0];
            coord.lock().unwrap().pool().inc_ref(id).unwrap();
            drop(s);
            assert_eq!(free_count(&coord), 15);
            assert_eq!(coord.lock().unwrap().pool().ref_count(id).unwrap(), 1);
        }

        #[laiath_test_macros::laiath_test(
            wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
            model="model-agnostic", feature="none", exe="none", api="none",
            judgment="deterministic-assert",
        )]
        #[test]
        fn detach_shared_block_tables_empties_layers() {
            let mut t = Some(vec![vec![1, 2, 3], vec![1, 2, 3]]);
            detach_shared_block_tables(&mut t);
            let v = t.as_ref().expect("outer Option unchanged");
            assert_eq!(v.len(), 2);
            assert!(v.iter().all(|l| l.is_empty()));
            let mut none: Option<Vec<Vec<i32>>> = None;
            detach_shared_block_tables(&mut none);
            assert!(none.is_none());
        }
    }
}
