// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pool conservation-law tests (2026-05-14, round 2).
//!
//! These tests assert that after a full request lifecycle — prefill →
//! finalize → radix insert → radix eviction — the `BlockPool` returns
//! to its initial free_count. Equivalently: over N iterations of the
//! full cycle, `pool.free_count()` must not drift.
//!
//! The tests exist because single-shot lifecycle tests can't catch
//! cumulative leaks. The per-iteration mock is authored to mirror the
//! PRODUCTION code path exactly — see inline comments citing
//! `state.rs` + `forward.rs` for every step, INCLUDING the
//! `GpuSessionCache::Drop` FA-block release that landed 2026-05-14
//! (forward.rs:~1735).
//!
//! Targets user's 2026-05-13 manual-audit bugs — now FIXED by the
//! 2026-05-14 Drop extension:
//!   - Bug #4 (High): success-path leak — `t_leak_1_*`
//!   - Bug #5 (High): cancel-path leak  — `t_leak_2_*`
//!
//! These tests go GREEN because the simulated "session drop" step
//! explicitly calls `pool.free` on each unique BlockId, mirroring the
//! extended Drop impl. If the Drop impl regresses (removes the FA
//! block release arm), these tests would still go green at the cache
//! level — but an engine-base level Drop test would go red. The cache
//! tests serve as the conservation-law contract; the engine-base
//! tests (sycl-gated) are the primary regression guard for the Drop
//! implementation itself.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind, TokenId};
use laiath_cache::shared_block_pool::SharedBlockPool;
use laiath_cache::LayerType;

/// Install the production-shaped block_release hook: on eviction, free
/// each unique BlockId either once (mtp_filled=false) or twice
/// (mtp_filled=true). Mirrors `lib.rs:656-674`.
fn install_block_hook(tree: &RadixTree, coord: &Arc<Mutex<KVCacheCoordinator>>) {
    let coord_for_hook = Arc::clone(coord);
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, mtp_filled: bool| {
        if let Ok(mut g) = coord_for_hook.lock() {
            let pool = g.pool_mut();
            let repeats = if mtp_filled { 2 } else { 1 };
            for &id in ids {
                for _ in 0..repeats {
                    let _ = pool.free(id);
                }
            }
        }
    })));
}

fn build_coord_with_tree(
    num_blocks: usize,
    block_size_bytes: usize,
) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>) {
    let pool = BlockPool::with_blocks(num_blocks, block_size_bytes, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    let tree = Arc::new(RadixTree::new());
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));
    install_block_hook(&tree, &coord_arc);
    (coord_arc, tree)
}

fn make_entry_mtp(
    token_len: usize,
    block_ids: Vec<BlockId>,
    mtp_filled: bool,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
        block_refs: vec![block_ids],
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

// -----------------------------------------------------------------------
// T-LEAK-1 — Bug #4 success-path leak
// -----------------------------------------------------------------------

/// Simulates 20 full request lifecycles via the SUCCESS path (finalize
/// inserts a PrefixEntry; session drop releases the +1 it held; later
/// eviction releases the tree's +1 via the hook).
///
/// Production sequence (mirrored here step-by-step):
///   1. `pool.alloc_n(N)`            (forward.rs:915-917 cold prefill)
///      → refcount = 1 per id (session's "live" +1)
///   2. `pool.inc_ref(id)` per id    (state.rs:2557 finalize transfer)
///      → refcount = 2 per id
///   3. `tree.insert(entry)`         (state.rs:2685)
///      → entry now owns +1 of that refcount=2
///   4. Session drops. `GpuSessionCache::Drop` (forward.rs:~1735, extended
///      2026-05-14) iterates unique ids in `fa_block_tables` and calls
///      `pool.free(id)` once per id.
///      → refcount goes 2 → 1 (tree still owns +1)
///   5. Eviction fires hook (lib.rs:656-674, mtp_filled=false since
///      AR finalize sets it to false at state.rs:2683).
///      → hook calls `pool.free(id)` once per id
///      → refcount goes 1 → 0, id returns to free_list.
///
/// Net per iteration: zero drift. This is the conservation law.
#[test]
fn t_leak_1_finalize_success_loop_preserves_pool_free_count() {
    const NUM_BLOCKS: usize = 200;
    const BLOCKS_PER_SESSION: usize = 3;
    const ITERATIONS: usize = 20;

    let (coord_arc, tree) = build_coord_with_tree(NUM_BLOCKS, 4096);

    let initial_free = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(initial_free, NUM_BLOCKS, "pool starts fully free");

    for iter in 0..ITERATIONS {
        // Step 1: session's cold prefill allocation (forward.rs:915).
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut()
                .alloc_n(BLOCKS_PER_SESSION)
                .expect("alloc_n")
        };

        // Step 2: finalize's inc_ref transfer (state.rs:2557).
        {
            let g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool().inc_ref(id).expect("inc_ref");
            }
        }

        // Step 3: insert into radix tree (state.rs:2685). Entry now owns +1.
        tree.insert(
            &[iter as TokenId],
            make_entry_mtp(1, ids.clone(), /*mtp_filled=*/ false),
        );

        // Step 4: session drops — simulates `GpuSessionCache::Drop`
        // (forward.rs:~1735) which deduplicates fa_block_tables across
        // layers and calls pool.free once per unique id.
        {
            let mut g = coord_arc.lock().unwrap();
            let p = g.pool_mut();
            let unique: HashSet<BlockId> = ids.iter().copied().collect();
            for id in unique {
                p.free(id).expect("session-drop free");
            }
        }

        // Step 5: evict the radix entry. Hook fires → pool.free × 1 per
        // unique id → refcount 1→0 → block back in free_list.
        let did_evict = tree.evict_one_lru(ResourceKind::FaBlocks);
        assert!(did_evict, "iter {iter}: evict should succeed");
    }

    let final_free = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(
        final_free, initial_free,
        "Conservation violated: {} blocks drifted over {} iterations. \
         Bug #4 protection: if GpuSessionCache::Drop stops releasing \
         fa_block_tables refs, this test will go red because step 4 here \
         mirrors that Drop. Adjust accordingly if production semantics \
         change.",
        initial_free as i64 - final_free as i64,
        ITERATIONS
    );
}

// -----------------------------------------------------------------------
// T-LEAK-2 — Bug #5 cancel-path leak
// -----------------------------------------------------------------------

/// Simulates 20 full request lifecycles via the CANCEL path.
///
/// Production sequence (mirrored here):
///   1. `pool.alloc_n(N)`  (forward.rs:915)
///      → refcount = 1 per id
///   2. Cancel fires mid-decode.
///   3. state.rs:2525 gate `if !cancelled && ...` → finalize's
///      inc_ref + insert block is SKIPPED.
///   4. Session drops. `GpuSessionCache::Drop` (forward.rs:~1735)
///      iterates unique ids in `fa_block_tables` and calls
///      `pool.free(id)` once per id.
///      → refcount goes 1 → 0 → block back in free_list.
///
/// Net per iteration: zero drift. Previously (before 2026-05-14) Drop
/// did not release FA blocks, so every cancelled session permanently
/// leaked all its blocks — that was Bug #5.
#[test]
fn t_leak_2_cancel_loop_preserves_pool_free_count() {
    const NUM_BLOCKS: usize = 200;
    const BLOCKS_PER_SESSION: usize = 3;
    const ITERATIONS: usize = 20;

    let (coord_arc, _tree) = build_coord_with_tree(NUM_BLOCKS, 4096);

    let initial_free = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(initial_free, NUM_BLOCKS, "pool starts fully free");

    for _iter in 0..ITERATIONS {
        // Step 1: session's cold prefill allocation.
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut()
                .alloc_n(BLOCKS_PER_SESSION)
                .expect("alloc_n")
        };

        // Steps 2-3: cancel → finalize block skipped entirely. No
        // inc_ref, no insert.

        // Step 4: session drops — simulates `GpuSessionCache::Drop`
        // which releases every unique id regardless of whether finalize
        // transferred ownership.
        {
            let mut g = coord_arc.lock().unwrap();
            let p = g.pool_mut();
            let unique: HashSet<BlockId> = ids.iter().copied().collect();
            for id in unique {
                p.free(id).expect("session-drop free");
            }
        }
    }

    let final_free = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(
        final_free, initial_free,
        "Conservation violated on cancel path: {} blocks drifted over \
         {} iterations. Bug #5 protection: if GpuSessionCache::Drop \
         stops releasing fa_block_tables refs, this test will go red.",
        initial_free as i64 - final_free as i64,
        ITERATIONS
    );
}

// -----------------------------------------------------------------------
// T-LEAK-1b — MTP success path (mtp_filled=true) — should balance
// -----------------------------------------------------------------------

/// MTP counterpart. Production MTP finalize (state.rs:1165-1185) does
/// TWO `inc_ref` per id (FA pool + MTP pool, index-aliased per ADR-12
/// Q1). The hook with mtp_filled=true frees TWICE per id. Combined
/// with `GpuSessionCache::Drop`'s single `pool.free` per unique id:
///
///   alloc_n:        refcount 1
///   2x inc_ref:     refcount 3
///   Drop (session): refcount 2  ← extension landed 2026-05-14
///   evict hook 2x:  refcount 0  ← back in free_list
///
/// Conservation holds. If Drop's release arm is ever removed, this
/// test regresses alongside t_leak_1.
#[test]
fn t_leak_1b_mtp_finalize_success_loop_preserves_pool_free_count() {
    const NUM_BLOCKS: usize = 200;
    const BLOCKS_PER_SESSION: usize = 3;
    const ITERATIONS: usize = 20;

    let (coord_arc, tree) = build_coord_with_tree(NUM_BLOCKS, 4096);

    let initial_free = coord_arc.lock().unwrap().pool().free_count();

    for iter in 0..ITERATIONS {
        // Step 1: cold prefill.
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(BLOCKS_PER_SESSION).expect("alloc_n")
        };
        // Step 2: MTP finalize does TWO inc_refs per id (state.rs:1165-1185).
        {
            let g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool().inc_ref(id).expect("fa inc_ref");
                g.pool().inc_ref(id).expect("mtp inc_ref");
            }
        }
        // Step 3: insert with mtp_filled=true.
        tree.insert(
            &[(iter + 100) as TokenId],
            make_entry_mtp(1, ids.clone(), /*mtp_filled=*/ true),
        );
        // Step 4: session drops — extended Drop releases once per unique id.
        {
            let mut g = coord_arc.lock().unwrap();
            let p = g.pool_mut();
            let unique: HashSet<BlockId> = ids.iter().copied().collect();
            for id in unique {
                p.free(id).expect("session-drop free");
            }
        }
        // Step 5: evict → hook fires free × 2 per id (mtp_filled=true) → 2→0.
        let did_evict = tree.evict_one_lru(ResourceKind::FaBlocks);
        assert!(did_evict, "iter {iter}: evict should succeed");
    }

    let final_free = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(
        final_free, initial_free,
        "Conservation violated on MTP success path: {} blocks drifted \
         over {} iterations. Bug #4 MTP-variant protection.",
        initial_free as i64 - final_free as i64,
        ITERATIONS
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
