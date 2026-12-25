// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Memory subsystem: BlockPool for paged KV cache allocation.
//
// Implements the paged memory allocator (former memory-subsystem spec, §2).
// Fixed-size blocks eliminate external fragmentation. Reference counting supports
// prefix sharing (Phase 4). Free list provides O(1) alloc/free.
//
// Phase 3: BlockPool only (KV Paged Pool).
// Phase 5: Weight Arena + Activation Arena.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};

/// Block identifier (index into the block pool).
pub type BlockId = u32;

/// Error types for memory operations.
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    #[error("block pool exhausted: all {total} blocks allocated")]
    PoolExhausted { total: usize },

    #[error("invalid block id: {0} (max: {1})")]
    InvalidBlockId(BlockId, usize),

    #[error("double free: block {0} already has ref_count 0")]
    DoubleFree(BlockId),
}

/// Memory allocation snapshot for monitoring.
#[derive(Debug, Clone)]
pub struct MemorySnapshot {
    pub total_blocks: usize,
    pub allocated_blocks: usize,
    pub free_blocks: usize,
    pub fragmentation_ratio: f32,
}

/// Fixed-size block pool allocator.
///
/// Design (from spec):
///   - Free list: `VecDeque<BlockId>` — O(1) push/pop
///   - Ref count: `Vec<u32>` — indexed by BlockId, supports prefix sharing
///   - Block size: configurable (default 16 tokens/block for KV cache)
///
/// All blocks are type-agnostic: the semantic meaning (FA KV block vs GDN state
/// block) is determined by the manager that allocates them.
pub struct BlockPool {
    /// Total number of blocks in the pool.
    total_blocks: usize,

    /// Free block IDs, available for allocation.
    free_list: VecDeque<BlockId>,

    /// Reference count per block. 0 = free, >=1 = allocated.
    ///
    /// C.3a / C.3b (task 05-05-paged-attention-kernel):
    ///   - C.3a promoted from `Vec<u32>` → `Vec<AtomicU32>`.
    ///   - C.3b upgrades the decrement path to `compare_exchange` CAS so
    ///     cross-session `inc_ref` / `free` interleavings cannot lose a
    ///     free (two threads both observing `ref_count_before == 1` could
    ///     previously both push the block to the free list).
    ///   - Ordering: `inc_ref` uses `Release` so K/V bytes written before
    ///     the publish become visible to any future thread that does an
    ///     `Acquire` load of the refcount (SGLang-style cross-session
    ///     reader). The `ref_count()` getter uses `Acquire`. `free()` uses
    ///     AcqRel on the CAS so consumers see the publish AND the previous
    ///     decrement's effect.
    ///     Precedent: `radix.rs` `RadixNode.ref_count` / `lock_ref` use the
    ///     same `AtomicU32` primitive (the ordering is stricter here because
    ///     the BlockPool refcount gates K/V visibility, not just liveness).
    ref_counts: Vec<AtomicU32>,

    /// Block size in bytes.
    pub block_size_bytes: usize,

    /// Block size in number of tokens (for KV cache blocks).
    pub tokens_per_block: usize,

    /// W5 — live/cache reserve floor. The coordinator's `enforce_kv_reserve`
    /// proactively demotes the coldest tree-owned (cache) blocks to keep
    /// `free_count() >= reserved_live`, so an active session's working-block
    /// alloc draws from free blocks rather than evicting a retained cache
    /// entry (the live↔cache thrash, defect 5).
    ///
    /// Unlike GDN — where live (`fork`) and cache (`capture`) are distinct
    /// allocations — every KV `alloc_n` is a live working alloc; blocks
    /// become cache only by ownership transfer at finalize (session frees
    /// its ref, the radix entry inc_refs). So the reserve cannot be a second
    /// free-list; it is a high-water cap on how much cache may accumulate,
    /// enforced after cache grows. 0 (default) disables the partition.
    pub reserved_live: usize,
}

impl BlockPool {
    /// Create a new block pool.
    ///
    /// `total_bytes`: total memory available for the pool.
    /// `block_size_bytes`: size of each block in bytes.
    /// `tokens_per_block`: number of tokens each block can hold.
    pub fn new(total_bytes: usize, block_size_bytes: usize, tokens_per_block: usize) -> Self {
        let total_blocks = total_bytes / block_size_bytes;

        let mut free_list = VecDeque::with_capacity(total_blocks);
        for i in 0..total_blocks {
            free_list.push_back(i as BlockId);
        }

        let ref_counts: Vec<AtomicU32> =
            (0..total_blocks).map(|_| AtomicU32::new(0)).collect();

        Self {
            total_blocks,
            free_list,
            ref_counts,
            block_size_bytes,
            tokens_per_block,
            reserved_live: 0,
        }
    }

    /// Create a block pool with a specified number of blocks.
    pub fn with_blocks(num_blocks: usize, block_size_bytes: usize, tokens_per_block: usize) -> Self {
        Self::new(num_blocks * block_size_bytes, block_size_bytes, tokens_per_block)
    }

    /// W5 — set the live/cache reserve floor (the count of blocks
    /// `enforce_kv_reserve` keeps free for active-session allocs). Clamped to
    /// `< total_blocks` so the cache region is never zero. 0 disables it.
    pub fn set_reserved_live(&mut self, reserved_live: usize) {
        self.reserved_live = reserved_live.min(self.total_blocks.saturating_sub(1));
    }

    /// W5 — the live/cache reserve floor (diagnostics / tests).
    #[inline]
    pub fn reserved_live(&self) -> usize {
        self.reserved_live
    }

    /// Allocate a single block. O(1).
    ///
    /// Returns a BlockId. The block starts with ref_count = 1.
    pub fn alloc(&mut self) -> Result<BlockId, MemoryError> {
        let id = self.free_list.pop_front()
            .ok_or(MemoryError::PoolExhausted { total: self.total_blocks })?;
        self.ref_counts[id as usize].store(1, Ordering::Relaxed);
        // K-086 (deleted, no replacement, issue #1177) `block_alloc` event — TRACE per spec §"events that must be recorded".
        // Lazy-formatted via tracing's structured fields (no string
        // concat on the hot path).
        tracing::trace!(
            event = "block_alloc",
            block_id = id,
            size_bytes = self.block_size_bytes,
            caller = module_path!(),
        );
        Ok(id)
    }

    /// Allocate `n` contiguous-in-allocation-order blocks.
    /// Returns them as a Vec. All start with ref_count = 1.
    pub fn alloc_n(&mut self, n: usize) -> Result<Vec<BlockId>, MemoryError> {
        if self.free_list.len() < n {
            return Err(MemoryError::PoolExhausted { total: self.total_blocks });
        }
        let mut blocks = Vec::with_capacity(n);
        for _ in 0..n {
            blocks.push(self.alloc()?);
        }
        Ok(blocks)
    }

    /// Free a block. Decrements ref_count; reclaims when it reaches 0.
    ///
    /// C.3b: CAS loop on the decrement so that a concurrent `inc_ref`
    /// racing with the `free` cannot cause a lost free (two threads
    /// both observing `ref_count == 1` under the pre-`fetch_sub` pattern).
    /// Under CAS, the thread whose decrement drives the refcount to 0 is
    /// unique, so `push_back` to `free_list` is dominated by the `&mut self`
    /// serialization (KVCacheCoordinator holds the outer lock; concurrent
    /// `inc_ref` callers only ever raise the refcount, never free).
    /// `AcqRel` on the CAS pairs with `Release` in `inc_ref`.
    pub fn free(&mut self, id: BlockId) -> Result<(), MemoryError> {
        self.validate_id(id)?;
        let rc = &self.ref_counts[id as usize];
        let mut cur = rc.load(Ordering::Acquire);
        let (prev, became_zero) = loop {
            if cur == 0 {
                return Err(MemoryError::DoubleFree(id));
            }
            match rc.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break (cur, cur == 1),
                Err(observed) => cur = observed,
            }
        };
        if became_zero {
            self.free_list.push_back(id);
        }
        // K-086 (deleted, no replacement, issue #1177) `block_free` event — TRACE.
        tracing::trace!(
            event = "block_free",
            block_id = id,
            ref_count_before = prev,
            caller = module_path!(),
        );
        Ok(())
    }

    /// Increment reference count (for prefix sharing / CoW).
    ///
    /// C.3b: `Release` ordering publishes any K/V bytes written before this
    /// inc_ref to any thread that subsequently does an `Acquire` load on
    /// the refcount (the cross-session reader pattern). `&self` (not
    /// `&mut self`) so RadixTree hits from other sessions can inc without
    /// the pool's outer mutex.
    pub fn inc_ref(&self, id: BlockId) -> Result<(), MemoryError> {
        self.validate_id(id)?;
        self.ref_counts[id as usize].fetch_add(1, Ordering::Release);
        Ok(())
    }

    /// Get reference count for a block. `Acquire` pairs with the `Release`
    /// in `inc_ref` so data written before the publish is visible.
    pub fn ref_count(&self, id: BlockId) -> Result<u32, MemoryError> {
        self.validate_id(id)?;
        Ok(self.ref_counts[id as usize].load(Ordering::Acquire))
    }

    /// Number of free blocks available.
    pub fn free_count(&self) -> usize {
        self.free_list.len()
    }

    /// Number of allocated blocks.
    pub fn allocated_count(&self) -> usize {
        self.total_blocks - self.free_list.len()
    }

    /// Total number of blocks in the pool.
    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    /// Get a memory snapshot for monitoring.
    pub fn snapshot(&self) -> MemorySnapshot {
        let allocated = self.allocated_count();
        MemorySnapshot {
            total_blocks: self.total_blocks,
            allocated_blocks: allocated,
            free_blocks: self.free_count(),
            fragmentation_ratio: 0.0, // No external fragmentation with fixed blocks
        }
    }

    fn validate_id(&self, id: BlockId) -> Result<(), MemoryError> {
        if (id as usize) >= self.total_blocks {
            return Err(MemoryError::InvalidBlockId(id, self.total_blocks));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// CacheStats / PagedStats impls (K-084 (cache-observability — deleted, no replacement, issue #1177))
// ---------------------------------------------------------------------------

impl crate::stats::CacheStats for BlockPool {
    // The pool itself is stateless w.r.t. hits/misses/evictions — those are
    // observed at the coordinator level. Reporting zeros here keeps the
    // trait surface uniform so callers can use PagedStats on BlockPool for
    // utilization without special-casing.
    fn hits(&self) -> u64 {
        0
    }
    fn misses(&self) -> u64 {
        0
    }
    fn evictions(&self) -> u64 {
        0
    }
}

impl crate::stats::PagedStats for BlockPool {
    fn total_blocks(&self) -> u64 {
        self.total_blocks as u64
    }
    fn allocated_blocks(&self) -> u64 {
        self.allocated_count() as u64
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M1-cache-l1,M2-cache-l2
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;
    use crate::stats::PagedStats;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_pool_basic() {
        let mut pool = BlockPool::with_blocks(8, 4096, 16);
        assert_eq!(pool.total_blocks(), 8);
        assert_eq!(pool.free_count(), 8);

        // Alloc
        let b0 = pool.alloc().unwrap();
        assert_eq!(pool.free_count(), 7);
        assert_eq!(pool.ref_count(b0).unwrap(), 1);

        // Free
        pool.free(b0).unwrap();
        assert_eq!(pool.free_count(), 8);
        assert_eq!(pool.ref_count(b0).unwrap(), 0);

        // Double free
        assert!(pool.free(b0).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_pool_exhaust() {
        let mut pool = BlockPool::with_blocks(2, 4096, 16);
        let _b0 = pool.alloc().unwrap();
        let _b1 = pool.alloc().unwrap();
        assert!(pool.alloc().is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_pool_ref_counting() {
        let mut pool = BlockPool::with_blocks(4, 4096, 16);
        let b0 = pool.alloc().unwrap();

        // Increment ref (prefix sharing)
        pool.inc_ref(b0).unwrap();
        assert_eq!(pool.ref_count(b0).unwrap(), 2);

        // First free: ref_count 2 → 1, block still allocated
        pool.free(b0).unwrap();
        assert_eq!(pool.ref_count(b0).unwrap(), 1);
        assert_eq!(pool.free_count(), 3); // not returned to free list yet

        // Second free: ref_count 1 → 0, block reclaimed
        pool.free(b0).unwrap();
        assert_eq!(pool.ref_count(b0).unwrap(), 0);
        assert_eq!(pool.free_count(), 4); // back in free list
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_pool_alloc_n() {
        let mut pool = BlockPool::with_blocks(8, 4096, 16);
        let blocks = pool.alloc_n(4).unwrap();
        assert_eq!(blocks.len(), 4);
        assert_eq!(pool.free_count(), 4);

        // Can't alloc 5 more
        assert!(pool.alloc_n(5).is_err());

        // Can alloc 4 more
        let more = pool.alloc_n(4).unwrap();
        assert_eq!(more.len(), 4);
        assert_eq!(pool.free_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_pool_snapshot() {
        let mut pool = BlockPool::with_blocks(16, 4096, 16);
        let _blocks = pool.alloc_n(6).unwrap();
        let snap = pool.snapshot();
        assert_eq!(snap.total_blocks, 16);
        assert_eq!(snap.allocated_blocks, 6);
        assert_eq!(snap.free_blocks, 10);
        assert_eq!(snap.fragmentation_ratio, 0.0);
    }

    /// K-086 (deleted, no replacement, issue #1177) structured-logging: `BlockPool::alloc` must emit a
    /// `block_alloc` TRACE event with `block_id` + `size_bytes`. Uses a
    /// local subscriber so this test doesn't race the global one (which
    /// other tests in the same binary may install at different levels).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_pool_emits_alloc_trace_event() {
        use std::sync::{Arc, Mutex};
        use tracing::Level;
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::Layer as _;

        #[derive(Default, Clone)]
        struct Capture {
            events: Arc<Mutex<Vec<String>>>,
        }

        impl<S> tracing_subscriber::Layer<S> for Capture
        where
            S: tracing::Subscriber,
        {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _ctx: tracing_subscriber::layer::Context<'_, S>,
            ) {
                struct V(String);
                impl tracing::field::Visit for V {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        use std::fmt::Write;
                        let _ = write!(self.0, " {}={:?}", field.name(), value);
                    }
                }
                let mut v = V(String::new());
                event.record(&mut v);
                self.events.lock().unwrap().push(v.0);
            }
        }

        let cap = Capture::default();
        let subscriber = tracing_subscriber::registry().with(
            cap.clone().with_filter(
                tracing_subscriber::filter::LevelFilter::from_level(Level::TRACE),
            ),
        );

        tracing::subscriber::with_default(subscriber, || {
            // `tracing` caches each callsite's `Interest` PROCESS-WIDE, and
            // `Rebuilder::JustOne` resolves it against the *registering
            // thread's* default dispatcher. A sibling test thread that reaches
            // `alloc()` first (with no subscriber) therefore pins the
            // `block_alloc` callsite to `Interest::never` for the whole test
            // binary, and this test then captures nothing. Force the callsite
            // to register, then recompute the cache from *this* thread, where
            // the TRACE subscriber above is the active default.
            let mut warm = BlockPool::with_blocks(1, 4096, 16);
            let _ = warm.alloc();
            tracing::callsite::rebuild_interest_cache();
            cap.events.lock().unwrap().clear();

            let mut pool = BlockPool::with_blocks(4, 4096, 16);
            let _ = pool.alloc().unwrap();
        });

        let events = cap.events.lock().unwrap();
        let alloc_event = events.iter().find(|e| e.contains(r#"event="block_alloc""#));
        assert!(
            alloc_event.is_some(),
            "expected `block_alloc` event, captured: {events:?}"
        );
        let body = alloc_event.unwrap();
        assert!(body.contains("block_id=0"), "missing block_id: {body}");
        assert!(body.contains("size_bytes=4096"), "missing size_bytes: {body}");
    }

    /// C16. `alloc_n(N)` must return N distinct BlockIds (no aliasing).
    #[test]
    fn test_alloc_n_returns_distinct_ids() {
        let mut pool = BlockPool::with_blocks(8, 4096, 16);
        let ids = pool.alloc_n(6).expect("alloc 6");
        assert_eq!(ids.len(), 6);
        let uniq: std::collections::HashSet<_> = ids.iter().copied().collect();
        assert_eq!(uniq.len(), ids.len(), "alloc_n returned duplicate ids: {ids:?}");
    }

    /// C17. `alloc_n(N)` must be all-or-nothing: a partial failure must
    /// not leak any allocated blocks into an unrecoverable state.
    #[test]
    fn test_alloc_n_no_partial_alloc_leak() {
        let mut pool = BlockPool::with_blocks(4, 4096, 16);
        // Pool has 4 blocks; request 5 -> Err.
        let free_before = pool.free_count();
        let res = pool.alloc_n(5);
        assert!(res.is_err(), "5 > 4 must error");
        assert_eq!(pool.free_count(), free_before,
            "partial-alloc on failure must roll back: free_count pre={} post={}",
            free_before, pool.free_count());
    }

    /// C18. Double-free must error but not corrupt the free list.
    #[test]
    fn test_double_free_does_not_corrupt_free_list() {
        let mut pool = BlockPool::with_blocks(4, 4096, 16);
        let id = pool.alloc().unwrap();
        pool.free(id).unwrap();
        // Second free is an error (ref_count already 0).
        assert!(matches!(pool.free(id), Err(MemoryError::DoubleFree(_))));
        // Free list still consistent.
        assert_eq!(pool.free_count(), 4);
        // Can still alloc all 4.
        let ids = pool.alloc_n(4).unwrap();
        assert_eq!(ids.len(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_paged_stats_utilization() {
        let mut pool = BlockPool::with_blocks(10, 4096, 16);
        assert_eq!(pool.total_blocks(), 10);
        assert_eq!(pool.allocated_blocks(), 0);
        assert_eq!(pool.utilization(), 0.0);
        assert_eq!(pool.free_blocks(), 10);

        let _blocks = pool.alloc_n(3).unwrap();
        assert_eq!(pool.allocated_blocks(), 3);
        assert!((pool.utilization() - 0.3).abs() < 1e-9);
        assert_eq!(pool.free_blocks(), 7);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::stats::CacheStats;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23b1_block_pool_cache_stats_zero() {
        let mut pool = BlockPool::with_blocks(4, 1024, 16);
        let _ = pool.alloc().unwrap();
        assert_eq!(pool.hits(), 0);
        assert_eq!(pool.misses(), 0);
        assert_eq!(pool.evictions(), 0);
    }
}
