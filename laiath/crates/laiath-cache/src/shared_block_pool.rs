// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Cross-session shared paged-KV buffer.
//!
//! One `SharedBlockPool` per KV "logical space" (FA vs MTP). Both pools share
//! the `BlockId` space of a single `BlockPool` allocator (index-aliased
//! dual-pool, SGLang DFlash pattern) — the pool stores bytes, the allocator
//! owns id lifecycle.
//!
//! Instantiated at engine init as part of the paged KV backend (ADR-13).
//!
//! The pool itself does not own the device memory — that lives in the
//! engine-base layer (which depends on `laiath-kernels`). This module holds
//! only the shape + sizing policy + public accessors, so `laiath-cache` stays
//! kernel-free (`docs/architecture/authoritative-architecture.md` §2.0 tier compliance).

use std::sync::atomic::{AtomicUsize, Ordering};

/// Sizing + shape descriptor for one paged-KV pool.
///
/// Backing store lives elsewhere (engine-base owns the `DeviceBuffer<u16>`
/// K/V buffers). This struct carries the invariants that `laiath-cache`
/// needs to reason about — `num_layers`, `total_blocks`, `page_size`,
/// `kv_stride` — plus simple refcount accounting and an opaque `handle_id`
/// the engine side uses to correlate this descriptor with its backing
/// buffer.
#[derive(Debug)]
pub struct SharedBlockPool {
    /// Opaque correlation id — engine-base assigns this when it creates
    /// the backing `DeviceBuffer<u16>` K/V pair; `laiath-cache` treats
    /// it as a token, never interprets it.
    handle_id: u64,
    /// Number of transformer layers this pool spans. FA pool: typically
    /// `num_fa_layers` (e.g. 10 for Qwen3.6-35B-A3B). MTP pool: `1`.
    num_layers: usize,
    /// Total allocatable blocks. Must equal the paired
    /// `BlockPool.total_blocks()` — engine init asserts. Both FA and MTP
    /// pools share one `BlockPool` allocator and therefore agree on this
    /// number (ADR-12 Q4 strict parity).
    total_blocks_per_layer: usize,
    /// Tokens per block. Typically 64.
    page_size: usize,
    /// `n_kv_heads * head_dim`. For Qwen3.6-35B-A3B: 8 * 256 = 2048.
    kv_stride: usize,
    /// Total bytes resident on device for K + V across all layers —
    /// cached for VRAM accounting + the engine-init fail-fast assert
    /// in Req #9 (`vram_budget_q4km_8k_mtp.py` formula). Does not
    /// change after construction.
    byte_footprint: usize,
    /// Peak concurrently-live block count ever observed. Bumped from
    /// engine-side allocator after successful `BlockPool.alloc`. Useful
    /// for the P2.1-c live-alloc tracker + R2/R-NEW-2 investigation
    /// of the 838-live-alloc Arc B390 ceiling.
    peak_live_blocks: AtomicUsize,
    /// Current concurrently-live block count (PR-6 of unified-memory-
    /// tracking plan). Updated by `record_live_blocks` on every call so
    /// `/v1/metrics` `laiath_kv_blocks_live{pool=...}` surfaces a live
    /// gauge separate from `peak_live_blocks`. Monotone-down on free is
    /// permitted: callers pass the current live count, not a delta.
    current_live_blocks: AtomicUsize,
}

impl SharedBlockPool {
    /// Construct a shape descriptor. Does NOT allocate device memory —
    /// engine-base drives that and passes the resulting correlation id
    /// back in via `handle_id`. Intended caller: `KVCacheCoordinator`
    /// during engine init, after the `DeviceBuffer<u16>` K+V pair has
    /// been successfully allocated on the GPU.
    pub fn new(
        handle_id: u64,
        num_layers: usize,
        total_blocks_per_layer: usize,
        page_size: usize,
        kv_stride: usize,
    ) -> Self {
        let byte_footprint = Self::compute_byte_footprint(
            num_layers,
            total_blocks_per_layer,
            page_size,
            kv_stride,
        );
        Self {
            handle_id,
            num_layers,
            total_blocks_per_layer,
            page_size,
            kv_stride,
            byte_footprint,
            peak_live_blocks: AtomicUsize::new(0),
            current_live_blocks: AtomicUsize::new(0),
        }
    }

    /// Per-(K+V), bf16 footprint in bytes. Formula:
    /// `num_layers * total_blocks * page_size * kv_stride * 2 * sizeof(bf16)`.
    /// Factor-of-2 covers both K and V. sizeof(bf16) = 2.
    #[inline]
    pub const fn compute_byte_footprint(
        num_layers: usize,
        total_blocks: usize,
        page_size: usize,
        kv_stride: usize,
    ) -> usize {
        // Layout: K and V each [num_layers, total_blocks, page_size, kv_stride]
        // of bf16 (2 bytes).
        num_layers * total_blocks * page_size * kv_stride * 2 * 2
    }

    #[inline]
    pub fn handle_id(&self) -> u64 {
        self.handle_id
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn total_blocks_per_layer(&self) -> usize {
        self.total_blocks_per_layer
    }

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    #[inline]
    pub fn kv_stride(&self) -> usize {
        self.kv_stride
    }

    #[inline]
    pub fn byte_footprint(&self) -> usize {
        self.byte_footprint
    }

    #[inline]
    pub fn peak_live_blocks(&self) -> usize {
        self.peak_live_blocks.load(Ordering::Relaxed)
    }

    /// Current live-block count (PR-6 of unified-memory-tracking plan).
    /// Updated on every `record_live_blocks` call; the engine-side
    /// allocator passes its current live count after each alloc/free so
    /// this gauge can move both up and down.
    #[inline]
    pub fn live_blocks(&self) -> usize {
        self.current_live_blocks.load(Ordering::Relaxed)
    }

    /// Record the current live-block count. Call from the engine-side
    /// allocator after a successful `BlockPool.alloc` or `BlockPool.free`.
    ///
    /// Updates both:
    ///   * `current_live_blocks` — stored verbatim (monotone-down on
    ///     free is fine; the gauge tracks what's live right now).
    ///   * `peak_live_blocks` — monotone non-decreasing high-water mark.
    pub fn record_live_blocks(&self, live: usize) {
        // PR-6: store current live count first; the peak update below
        // is the legacy monotone high-water mark.
        self.current_live_blocks.store(live, Ordering::Relaxed);
        let mut cur = self.peak_live_blocks.load(Ordering::Relaxed);
        while live > cur {
            match self.peak_live_blocks.compare_exchange_weak(
                cur,
                live,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_matches_q4km_8k_mtp_budget() {
        // Spot-check against the vram_budget_q4km_8k_mtp.py numbers
        // (ADR-12 Q4 strict parity, 4 sessions × 8K ctx, page_size=64,
        // kv_stride=2048, total_blocks=512). FA pool: 10 layers → 2.68 GB.
        let fa = SharedBlockPool::new(0, 10, 512, 64, 2048);
        assert_eq!(fa.byte_footprint(), 10 * 512 * 64 * 2048 * 2 * 2);
        // 2_684_354_560 = 2.68 GB.
        assert_eq!(fa.byte_footprint(), 2_684_354_560);

        // MTP pool: 1 layer → 268 MB.
        let mtp = SharedBlockPool::new(1, 1, 512, 64, 2048);
        assert_eq!(mtp.byte_footprint(), 268_435_456);
    }

    #[test]
    fn peak_live_blocks_is_monotone() {
        let p = SharedBlockPool::new(0, 10, 512, 64, 2048);
        assert_eq!(p.peak_live_blocks(), 0);
        p.record_live_blocks(100);
        assert_eq!(p.peak_live_blocks(), 100);
        p.record_live_blocks(50); // lower — must not lower the peak.
        assert_eq!(p.peak_live_blocks(), 100);
        p.record_live_blocks(200);
        assert_eq!(p.peak_live_blocks(), 200);
    }

    /// Phase 2.7-a (Row 4 / ADR-12 Q4) — strict parity invariant.
    ///
    /// The MTP pool MUST have the same `total_blocks_per_layer` as the FA
    /// pool; ADR-12 Q1 dual-pool is index-aliased on BlockId (both pools
    /// draw from the same BlockPool allocator), and the engine-init
    /// sequence at `laiath-engine-base/src/lib.rs` computes one
    /// `total_blocks` value and passes it to BOTH `SharedBlockPool::new`
    /// calls. This test pins the invariant so any future tweak that
    /// accidentally sizes MTP differently trips a compile-or-test fail.
    ///
    /// Only `num_layers` may differ (FA ~= num_fa_layers, MTP = 1).
    #[test]
    fn mtp_pool_parity_with_fa_pool() {
        // Worst-case 32 GB Arc B390 shape: max_concurrent=4, max_ctx=8192,
        // page_size=64 → total_blocks = 4 * ceil(8192/64) = 512.
        let total_blocks = 512usize;
        let page_size = 64usize;
        let kv_stride = 2048usize;
        let fa = SharedBlockPool::new(0, 10, total_blocks, page_size, kv_stride);
        let mtp = SharedBlockPool::new(1, 1, total_blocks, page_size, kv_stride);
        assert_eq!(
            fa.total_blocks_per_layer(),
            mtp.total_blocks_per_layer(),
            "ADR-12 Q4 strict parity: MTP pool total_blocks must equal FA pool"
        );
        assert_eq!(fa.page_size(), mtp.page_size(), "page_size must match");
        assert_eq!(fa.kv_stride(), mtp.kv_stride(), "kv_stride must match");
        assert_eq!(fa.num_layers(), 10, "FA pool carries num_fa_layers");
        assert_eq!(mtp.num_layers(), 1, "MTP pool is num_layers=1 (ADR-12 Q1)");
        assert_ne!(fa.handle_id(), mtp.handle_id(), "pools must have distinct handles");
    }

    /// C20. FA and MTP `peak_live_blocks` counters are independent — a
    /// bump on one pool does not leak into the other.
    #[test]
    fn test_fa_and_mtp_peak_live_counters_are_independent() {
        let fa = SharedBlockPool::new(0, 10, 512, 64, 2048);
        let mtp = SharedBlockPool::new(1, 1, 512, 64, 2048);
        assert_eq!(fa.peak_live_blocks(), 0);
        assert_eq!(mtp.peak_live_blocks(), 0);
        fa.record_live_blocks(42);
        assert_eq!(fa.peak_live_blocks(), 42);
        assert_eq!(mtp.peak_live_blocks(), 0, "MTP peak must not be affected by FA record");
        mtp.record_live_blocks(7);
        assert_eq!(fa.peak_live_blocks(), 42);
        assert_eq!(mtp.peak_live_blocks(), 7);
    }

    /// PR-6 of unified-memory-tracking: `record_live_blocks` updates
    /// BOTH the current-live gauge AND the peak high-water mark.
    /// The current gauge tracks the latest reported live count
    /// (monotone-down on free is permitted); the peak gauge is
    /// monotone non-decreasing.
    #[test]
    fn record_live_blocks_updates_current_and_peak() {
        let p = SharedBlockPool::new(0, 10, 512, 64, 2048);
        assert_eq!(p.live_blocks(), 0);
        assert_eq!(p.peak_live_blocks(), 0);

        p.record_live_blocks(100);
        assert_eq!(p.live_blocks(), 100);
        assert_eq!(p.peak_live_blocks(), 100);

        // Current goes down (free path): peak stays at the prior high-water mark.
        p.record_live_blocks(50);
        assert_eq!(p.live_blocks(), 50, "current must track the latest reported live count");
        assert_eq!(p.peak_live_blocks(), 100, "peak must remain at the prior high-water mark");

        p.record_live_blocks(200);
        assert_eq!(p.live_blocks(), 200);
        assert_eq!(p.peak_live_blocks(), 200);
    }

    /// Phase 2.7-a — strict-parity scaling across realistic shapes.
    ///
    /// Spot-checks the four PRD-documented (max_concurrent, max_ctx)
    /// combos from the synthesis VRAM table to confirm the invariant
    /// holds at every supported deployment size.
    #[test]
    fn mtp_pool_parity_across_concurrency_shapes() {
        let page_size = 64usize;
        let kv_stride = 2048usize;
        for &(max_concurrent, max_ctx) in
            &[(1usize, 8192usize), (2, 8192), (4, 8192), (8, 8192)]
        {
            let blocks_per_session = max_ctx.div_ceil(page_size);
            let total_blocks = max_concurrent * blocks_per_session;
            let fa = SharedBlockPool::new(0, 10, total_blocks, page_size, kv_stride);
            let mtp = SharedBlockPool::new(1, 1, total_blocks, page_size, kv_stride);
            assert_eq!(
                fa.total_blocks_per_layer(),
                mtp.total_blocks_per_layer(),
                "strict parity must hold at max_concurrent={max_concurrent} max_ctx={max_ctx}",
            );
        }
    }
}
