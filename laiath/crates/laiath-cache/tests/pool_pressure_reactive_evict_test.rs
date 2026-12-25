// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FR-4 reactive-eviction integration test (2026-05-13).
//!
//! These tests drive `KVCacheCoordinator::alloc_n_with_evict` against a
//! real `BlockPool` + `RadixTree` wired with the engine-style release
//! hook that re-enters a `Mutex<KVCacheCoordinator>`. They close three
//! gaps flagged in the Task Force Phase 1 reports:
//!
//!   - BLOCKER #2 (red-team): inline eviction path must NOT deadlock
//!     on `std::sync::Mutex` re-entry when the caller holds the coord
//!     guard. The test installs the same `try_lock`-shaped hook the
//!     engine uses and asserts the retry path succeeds.
//!
//!   - HIGH #1 (red-team): eviction must be bounded — at most one LRU
//!     pass per `alloc_n_with_evict` call, with termination on the
//!     first unsuccessful `pick_lru_path`.
//!
//!   - Spec correctness claim `radix-alloc-failure-reactive-eviction`
//!     (new): prove that pool exhaustion retries via tree eviction
//!     rather than surfacing PoolExhausted immediately.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, TokenId};
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::{GdnSlotId, LayerType};
use laiath_cache::backend::KvCacheBackend;
use laiath_cache::shared_block_pool::SharedBlockPool;

fn make_fa_entry(token_len: usize, blocks_per_layer: Vec<BlockId>, kv_bytes: usize) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, ..Default::default() },
        block_refs: vec![blocks_per_layer],
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

/// Mixed entry: both FA blocks AND GDN slots. Mirrors the production
/// PrefixEntry shape for paged hybrid (FA + GDN) models after finalize.
fn make_mixed_entry(
    token_len: usize,
    blocks_per_layer: Vec<BlockId>,
    gdn_slots: Vec<(usize, GdnSlotId)>,
    kv_bytes: usize,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, gdn_bytes: 1, ..Default::default() }, // non-zero gdn_bytes for observability
        block_refs: vec![blocks_per_layer],
        gdn_slot_ids: gdn_slots,
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

/// Build an engine-style coordinator:
///   - BlockPool with N blocks
///   - Paged backend with RadixTree
///   - block_release_hook that uses `try_lock` on the outer coord
///     mutex, mirroring the shape of the hook installed in
///     `laiath-engine-base/src/lib.rs`.
fn build_coord(num_blocks: usize, block_size_bytes: usize) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>) {
    let pool = BlockPool::with_blocks(num_blocks, block_size_bytes, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    let tree = Arc::new(RadixTree::new());
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));
    (coord_arc, tree)
}

#[test]
fn test_fa_alloc_failure_triggers_radix_eviction() {
    // Pool with 8 blocks. Insert 3 radix entries that each hold 3
    // unique block refs (pool inc_ref'd). After inserts, free_count
    // should be ~0 (8 allocated, 9 wanted if we alloc the 3 radix
    // entries — but radix_ref'd ones are NOT in free list because
    // they carry refcount via inc_ref, so we manually reproduce that
    // shape: alloc+inc_ref to simulate a finalized session handing
    // its blocks to radix).
    let (coord_arc, tree) = build_coord(8, 4096);

    let mut owned_ids: Vec<Vec<BlockId>> = Vec::new();
    for _ in 0..2 {
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(3).expect("alloc 3")
        };
        // Simulate finalize: inc_ref per id so radix owns a share.
        {
            let g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool().ref_count(id).unwrap(); // noop; ensure api visible
            }
            let p = g.pool();
            for &id in &ids {
                p.inc_ref(id).unwrap();
            }
        }
        owned_ids.push(ids);
    }
    // Drop the live ref (simulates session drop). Free each allocated
    // id once — after this, pool.ref_count per id is 1 (the radix
    // entry's share).
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for ids in &owned_ids {
            for &id in ids {
                p.free(id).unwrap();
            }
        }
    }
    // Insert the entries into radix. From now on the tree owns the +1
    // refcount; the pool's free_list has zero blocks.
    for (i, ids) in owned_ids.iter().enumerate() {
        let tokens: Vec<TokenId> = vec![(100 + i) as TokenId];
        tree.insert(&tokens, make_fa_entry(1, ids.clone(), 10));
    }

    // At this point pool is fully allocated (ref_count=1 per block
    // via radix).
    let free_before = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(free_before, 2, "2 unallocated blocks remain out of 8");

    // Try to alloc 4 blocks — must fail without eviction (only 2
    // free), then succeed after reactive eviction frees the first
    // radix entry (3 blocks → 2 + 3 = 5 ≥ 4).
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(4, tree_opt.as_deref())
            .expect("alloc after reactive evict")
    };
    assert_eq!(ids.len(), 4);

    // Verify: tree lost one entry; exactly one survives.
    let r = tree.match_prefix_and_lock(&[100]);
    let r2 = tree.match_prefix_and_lock(&[101]);
    let hits = [r.entry.is_some(), r2.entry.is_some()]
        .iter()
        .filter(|x| **x)
        .count();
    assert_eq!(hits, 1, "exactly one radix entry survived after LRU eviction");
    tree.unlock(&r);
    tree.unlock(&r2);
}

#[test]
fn test_alloc_n_with_evict_propagates_exhaustion_when_all_locked() {
    // All radix leaves locked → eviction yields false → propagate
    // PoolExhausted. Red-team HIGH #3.
    let (coord_arc, tree) = build_coord(4, 4096);
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(4).expect("alloc 4")
    };
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            p.inc_ref(id).unwrap();
        }
    }
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for &id in &ids {
            p.free(id).unwrap();
        }
    }
    tree.insert(&[1], make_fa_entry(1, ids, 10));

    // Lock the radix entry so it becomes un-evictable.
    let locked = tree.match_prefix_and_lock(&[1]);

    // Alloc 1 block must fail (0 free + locked radix entry).
    let res = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(1, tree_opt.as_deref())
    };
    assert!(res.is_err(), "must surface PoolExhausted when tree is locked");

    tree.unlock(&locked);

    // After unlock, same call succeeds via reactive eviction.
    let ok = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(1, tree_opt.as_deref())
    };
    assert!(ok.is_ok(), "after unlock, reactive eviction frees and alloc succeeds");
}

#[test]
fn test_alloc_n_with_evict_no_deadlock_when_caller_holds_coord_lock() {
    // BLOCKER #2 regression guard: the coord lock is held across the
    // eviction call chain. Under the naive (hook-based) design this
    // would deadlock on std::sync::Mutex. We prove here that the
    // wrapper completes (no hang; CI timeout would catch a hang).
    let (coord_arc, tree) = build_coord(4, 4096);
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(4).expect("alloc 4")
    };
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            p.inc_ref(id).unwrap();
        }
    }
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for &id in &ids {
            p.free(id).unwrap();
        }
    }
    tree.insert(&[1], make_fa_entry(1, ids, 10));

    // Install a pathological hook that takes the OUTER coord mutex
    // (shape identical to engine install at lib.rs:656). If our
    // wrapper ever calls this hook while holding the outer guard,
    // we deadlock. Pass: wrapper uses the inline path and never
    // fires the hook.
    let coord_for_hook = Arc::clone(&coord_arc);
    tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {
        // If this runs under the caller's outer lock, try_lock fails
        // silently — but the normal engine impl uses `.lock()` which
        // would block forever. We emulate the blocking form here to
        // flush out any path that still fires the hook synchronously
        // under outer guard.
        //
        // NOTE: using `try_lock` so this test doesn't hang the CI
        // runner if our guarantees slip. A `lock()` version would
        // serve as an even stricter assertion; in a worktree we'd
        // use a dedicated thread + timeout.
        match coord_for_hook.try_lock() {
            Ok(_g) => panic!(
                "HOOK FIRED UNDER OUTER LOCK — FR-4 deadlock-safety \
                 invariant violated; alloc_n_with_evict must use the \
                 inline eviction variant"
            ),
            Err(_) => {
                // Outer is held — our wrapper's inline path SKIPS the
                // hook. If we even reached this callback under outer
                // lock, our wrapper is firing the hook somewhere it
                // shouldn't. Assertion: this callback MUST NOT be
                // invoked by alloc_n_with_evict at all.
                panic!(
                    "HOOK FIRED — alloc_n_with_evict must use \
                     evict_one_lru_inline, which does not fire the \
                     block_release_hook"
                );
            }
        }
    })));

    // This call must succeed without invoking the hook.
    let out = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(1, tree_opt.as_deref())
    };
    assert!(out.is_ok(), "alloc_n_with_evict succeeded via inline path");
}

/// Exactly-once retry: a single `alloc_n_with_evict` call must not
/// evict more leaves than needed. Inserting three entries with 2
/// blocks each, freeing all live refs so the pool has 0 free blocks,
/// then calling `alloc_n_with_evict(2)` must evict at most one leaf
/// (freeing 2 blocks is enough).
#[test]
fn test_alloc_n_with_evict_is_minimal_eviction() {
    let (coord_arc, tree) = build_coord(6, 4096);
    let mut owned_ids: Vec<Vec<BlockId>> = Vec::new();
    for _ in 0..3 {
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(2).expect("alloc 2")
        };
        {
            let g = coord_arc.lock().unwrap();
            let p = g.pool();
            for &id in &ids {
                p.inc_ref(id).unwrap();
            }
        }
        owned_ids.push(ids);
    }
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for ids in &owned_ids {
            for &id in ids {
                p.free(id).unwrap();
            }
        }
    }
    for (i, ids) in owned_ids.iter().enumerate() {
        tree.insert(&[(i as TokenId)], make_fa_entry(1, ids.clone(), 10));
    }
    // All 6 blocks in pool are refcounted=1 via radix; free_list empty.
    assert_eq!(coord_arc.lock().unwrap().pool().free_count(), 0);

    // Alloc 2 — one eviction (releasing 2 blocks) is sufficient.
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(2, tree_opt.as_deref()).expect("alloc")
    };
    assert_eq!(ids.len(), 2);

    // Count surviving radix entries: must be 2 (we evicted only 1).
    let mut seen: HashSet<TokenId> = HashSet::new();
    for i in 0..3u32 {
        let r = tree.match_prefix_and_lock(&[i]);
        if r.entry.is_some() {
            seen.insert(i);
        }
        tree.unlock(&r);
    }
    assert_eq!(seen.len(), 2, "minimal eviction: only one leaf gone");
}

/// Regression test (2026-05-14): FA-pressure reactive eviction must
/// release the evicted entry's GDN slots, not leak them.
///
/// Bug surfaced by post-FR-4 review: `KVCacheCoordinator::alloc_n_with_evict`
/// drives `evict_one_lru_inline(FaBlocks)`, which returns an `EvictedEntry`
/// whose `gdn_slots` field is populated but whose hooks are deliberately
/// suppressed (to avoid `coord.lock()` re-entrancy — the fix for BLOCKER #2).
/// The coordinator then frees the `block_ids` itself but drops
/// `released.gdn_slots` on the floor, so whatever owns those slots (the
/// engine-side `GdnStatePool`) never learns they are evictable. Each
/// evicted mixed-resource leaf leaks its slots — a silent, production-
/// dominant leak (any paged hybrid model's finalized entries carry both).
///
/// Assertion: after `alloc_n_with_evict` evicts a mixed entry, the
/// union (observed gdn-release events) ∪ (slots currently tracked as
/// leaked by any other mechanism) MUST equal the set of slots the
/// evicted entry owned. We capture "released slots" via a gdn-release
/// tracker — a fresh shared `Vec<GdnSlotId>` that any correct fix
/// (fire-hook, inline-drain via registered callback, etc.) would push
/// into. Today no such path fires, so the tracker stays empty and the
/// test fails — which is the point.
#[test]
fn test_alloc_n_with_evict_releases_gdn_slots_from_mixed_entry() {
    let (coord_arc, tree) = build_coord(4, 4096);

    // Install a gdn-release tracker. A correct implementation of the
    // FA-pressure reactive path MUST route evicted entries' gdn_slots
    // through this callback (or through a coordinator-held Arc<GdnStatePool>
    // that decrements refcounts — but the observable effect from this
    // test's vantage point is the same: the slots stop being "owned" by
    // the radix entry and start being accounted for by the release
    // mechanism).
    let released_slots: Arc<Mutex<Vec<GdnSlotId>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let recorder = Arc::clone(&released_slots);
        tree.set_gdn_release_hook(Some(Box::new(move |slots| {
            let mut g = recorder.lock().unwrap();
            for &s in slots {
                g.push(s);
            }
        })));
    }

    // Set up: one mixed entry owning 4 blocks + 2 gdn slots. Pool fully
    // allocated via radix +1 (free_count=0 before the trigger).
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(4).expect("alloc 4")
    };
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            p.inc_ref(id).unwrap();
        }
    }
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for &id in &ids {
            p.free(id).unwrap();
        }
    }
    let entry_slots = vec![
        (0usize, GdnSlotId(7)),
        (128usize, GdnSlotId(11)),
    ];
    tree.insert(&[42], make_mixed_entry(1, ids, entry_slots.clone(), 10));
    assert_eq!(coord_arc.lock().unwrap().pool().free_count(), 0);

    // Trigger FA-pressure reactive eviction. Only one entry exists →
    // it will be the evicted leaf.
    let _ = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(1, tree_opt.as_deref())
            .expect("alloc after reactive evict")
    };

    // INVARIANT: every slot the evicted entry owned must have been
    // released (surfaced to the gdn-release mechanism). The entry's
    // `gdn_slot_ids` contained slot 7 and slot 11; both must appear in
    // the released tracker.
    let mut got: Vec<u32> =
        released_slots.lock().unwrap().iter().map(|s| s.0).collect();
    got.sort();
    let mut want: Vec<u32> = entry_slots.iter().map(|(_, s)| s.0).collect();
    want.sort();
    assert_eq!(
        got, want,
        "GDN-SLOT LEAK: FA-pressure reactive eviction dropped an entry with \
         gdn_slot_ids={want:?} but only {got:?} were surfaced to the release mechanism. \
         alloc_n_with_evict must forward EvictedEntry.gdn_slots (by firing \
         gdn_release_hook or by draining through a coordinator-held \
         Arc<GdnStatePool>) or it silently leaks slots whenever FA pressure \
         evicts a mixed-resource leaf."
    );
}

/// R4 (Batch A — bug hunter). cache.rs:787-793 `repeats = if released.mtp_filled { 2 }
/// else { 1 }` drives the pool's inline double-release on eviction. This test
/// proves the double-free happens exactly once per block for an MTP-filled
/// entry, exercising the P2.7-b dual-pool inc_ref-twice invariant.
///
/// Setup: alloc N blocks, `inc_ref` each TWICE (simulating MTP finalize: one
/// share for FA pool, one for MTP pool), drop live refs (one `pool.free` per
/// id -> refcount settles at 2 per block), insert an `mtp_filled=true` entry
/// holding those block ids, then trigger `alloc_n_with_evict(1)` under FA
/// pressure. After eviction the pool's refcount for each evicted block must
/// be 0 -- both refs released.
#[test]
fn test_alloc_n_with_evict_double_frees_mtp_filled_entry() {
    let (coord_arc, tree) = build_coord(4, 4096);

    // Alloc 4 blocks. ref_count=1 each (from alloc_n).
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(4).expect("alloc 4")
    };
    // MTP finalize shape: inc_ref EACH id twice (FA pool + MTP pool share).
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            p.inc_ref(id).unwrap();
            p.inc_ref(id).unwrap();
        }
    }
    // Release live session's single share. After this each id has
    // ref_count = 2 (both MTP/FA entry shares).
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for &id in &ids {
            p.free(id).unwrap();
        }
    }
    // Verify: 2 refs per block pre-eviction.
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            assert_eq!(p.ref_count(id).unwrap(), 2,
                "MTP finalize shape: each id owned by 2 pool shares before eviction");
        }
    }
    // Pool has 0 free, all 4 blocks at rc=2 held by radix (via mtp_filled=true).
    let mut mtp_entry = make_fa_entry(1, ids.clone(), 10);
    mtp_entry.mtp_filled = true;
    tree.insert(&[42u32], mtp_entry);
    assert_eq!(coord_arc.lock().unwrap().pool().free_count(), 0);

    // Trigger reactive eviction. Only one entry; must be evicted, all blocks
    // must have both shares released.
    let _ = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(1, tree_opt.as_deref())
            .expect("alloc succeeds after mtp eviction")
    };
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        // At least one id should be fully freed (that one was alloc'd out
        // again by alloc_n_with_evict). For the rest, rc must be 0.
        let mut fully_freed = 0;
        for &id in &ids {
            let rc = p.ref_count(id).unwrap();
            // rc is either 0 (pure freed) or 1 (alloc'd again by wrapper).
            assert!(rc <= 1,
                "MTP double-free contract: block {id} still holds rc={rc} > 1 after eviction; \
                 one of the 2 shares leaked");
            if rc == 0 { fully_freed += 1; }
        }
        assert!(fully_freed >= 3,
            "expected >=3 fully-freed blocks after eviction (1 re-alloc'd), got {fully_freed}");
    }
}

/// R5 (Batch A — bug hunter). Engine-style hook fires the double-free loop
/// on `mtp_filled=true`: lib.rs:680-698. The hook-firing path (plain
/// `evict_one_lru`, NOT the inline variant) must call `pool.free(id)` twice
/// per unique BlockId when the evicted entry is `mtp_filled`.
#[test]
fn test_engine_style_hook_double_frees_on_mtp_filled() {
    let (coord_arc, tree) = build_coord(4, 4096);

    // Pre-seed pool + radix shape: alloc 4 blocks, inc_ref each twice (MTP
    // finalize), drop the session's live share. Post: rc=2 per id, 0 free.
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(4).expect("alloc 4")
    };
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            p.inc_ref(id).unwrap();
            p.inc_ref(id).unwrap();
        }
    }
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for &id in &ids {
            p.free(id).unwrap();
        }
    }
    let mut e = make_fa_entry(1, ids.clone(), 10);
    e.mtp_filled = true;
    tree.insert(&[99u32], e);

    // Install engine-style hook with the double-release loop.
    let coord_for_hook = Arc::clone(&coord_arc);
    tree.set_block_release_hook(Some(Box::new(move |ids, mtp_filled| {
        if let Ok(mut guard) = coord_for_hook.lock() {
            let p = guard.pool_mut();
            let releases = if mtp_filled { 2 } else { 1 };
            for &id in ids {
                for _ in 0..releases {
                    let _ = p.free(id);
                }
            }
        }
    })));

    // Trigger hook-firing eviction (plain evict_one_lru, not inline).
    assert!(tree.evict_one_lru(laiath_cache::radix::ResourceKind::FaBlocks));

    // Every id must be fully released (rc=0). If the `releases=2` loop were
    // missing, each id would have rc=1 after eviction (leak).
    {
        let g = coord_arc.lock().unwrap();
        let p = g.pool();
        for &id in &ids {
            assert_eq!(p.ref_count(id).unwrap(), 0,
                "engine-hook must double-release mtp_filled entry; id {id} leaked rc=1");
        }
        // And the blocks must be back in the free list.
        assert_eq!(p.free_count(), 4,
            "all 4 blocks back in free list after mtp double-release");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
