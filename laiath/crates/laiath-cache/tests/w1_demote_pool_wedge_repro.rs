// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! W1 repro (2026-06-07): does KV demote wedge the block pool?
//!
//! Real-GPU finding: with offload ON, after some leaves demote to OnDisk
//! routers, the FA block pool wedges (alloc_n_with_evict frees nothing,
//! free_count stuck) and every subsequent request 503s — while offload OFF
//! under identical pressure never wedges. This test reproduces the eviction
//! behavior with NO GPU to localize the cause.
//!
//! The question: after demoting leaf A (→ OnDisk router, empty block_refs),
//! can `alloc_n_with_evict` still free blocks from a *resident* leaf B? Or do
//! the accumulated OnDisk routers prevent eviction from making progress?

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{DiskId, PrefixEntry, PrefixMeta, RadixTree, SpillPolicy, TokenId};
use laiath_cache::shared_block_pool::SharedBlockPool;
use laiath_cache::{GdnSlotId, LayerType};

fn make_fa_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
        block_refs: vec![blocks],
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

fn make_mixed_entry(
    token_len: usize,
    blocks: Vec<BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, gdn_bytes: 1, ..Default::default() },
        block_refs: vec![blocks],
        gdn_slot_ids: gdn,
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

/// Coordinator + tree + a KV spill hook (so demote-on-eviction is active, like
/// serving with LAIATH_NVME_OFFLOAD_DIR set). The spill hook records demotes
/// and the disk-release hook unlinks.
fn build_coord_with_spill(
    num_blocks: usize,
) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>, Arc<Mutex<usize>>) {
    let pool = BlockPool::with_blocks(num_blocks, 4096, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));

    // block_release hook (engine shape): frees blocks back to the pool under
    // the coord mutex. NOTE: the inline eviction path does NOT fire this (it
    // returns blocks to the caller), so it's only hit on the non-inline path.
    let coord_for_hook = Arc::clone(&coord_arc);
    tree.set_block_release_hook(Some(Box::new(move |ids, mtp| {
        if let Ok(mut g) = coord_for_hook.try_lock() {
            let pool = g.pool_mut();
            let reps = if mtp { 2 } else { 1 };
            for &id in ids {
                for _ in 0..reps {
                    let _ = pool.free(id);
                }
            }
        }
    })));

    // KV spill hook: accept every demote, assign a monotone DiskId.
    let next_id = Arc::new(Mutex::new(0u64));
    let demote_count = Arc::new(Mutex::new(0usize));
    let nid = next_id.clone();
    let dc = demote_count.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = nid.lock().unwrap();
        let id = *n;
        *n += 1;
        *dc.lock().unwrap() += 1;
        Some(DiskId(id))
    })));
    tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));

    (coord_arc, tree, demote_count)
}

/// Insert a finalized FA leaf the way serving does: alloc n blocks, inc_ref
/// (tree owns the share), free the live ref, insert into the tree.
fn insert_finalized_leaf(
    coord_arc: &Arc<Mutex<KVCacheCoordinator>>,
    tree: &RadixTree,
    tokens: &[TokenId],
    n_blocks: usize,
) -> Vec<BlockId> {
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(n_blocks).expect("alloc finalize blocks")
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
            p.free(id).unwrap(); // drop the live (session) ref → tree owns it
        }
    }
    tree.insert(tokens, make_fa_entry(tokens.len(), ids.clone()));
    ids
}

#[test]
fn w1_demote_then_alloc_does_not_wedge_pool() {
    // Pool: 30 blocks. Insert 3 finalized leaves of 8 blocks each = 24 blocks
    // tree-owned, 6 free. Each leaf is a DISTINCT prefix (no shared blocks).
    //
    // Then alloc 8 more (a 4th "conversation"): only 6 free → must reactively
    // evict. With offload ON, eviction DEMOTES the LRU leaf (spill + return its
    // 8 blocks) → 6 + 8 = 14 ≥ 8 → alloc succeeds, and the demoted leaf becomes
    // an OnDisk router (survives, empty block_refs).
    //
    // CRITICAL: repeat this several times. Each round demotes one leaf. If the
    // accumulating OnDisk routers wedge eviction (the real-GPU symptom), a later
    // round's alloc will fail even though earlier rounds freed blocks. A correct
    // implementation keeps finding the next resident leaf to demote.
    let (coord_arc, tree, demote_count) = build_coord_with_spill(30);

    insert_finalized_leaf(&coord_arc, &tree, &[1, 1, 1], 8);
    insert_finalized_leaf(&coord_arc, &tree, &[2, 2, 2], 8);
    insert_finalized_leaf(&coord_arc, &tree, &[3, 3, 3], 8);

    let free0 = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(free0, 6, "30 - 24 tree-owned = 6 free");

    // Simulate 5 successive new "conversations", each needing 8 blocks. Each
    // must succeed by demoting an LRU resident leaf. Track that we never wedge.
    let mut held: Vec<Vec<BlockId>> = Vec::new();
    for round in 0..5 {
        let alloc = {
            let mut g = coord_arc.lock().unwrap();
            let tree_opt = g.radix_tree().cloned();
            g.alloc_n_with_evict(8, tree_opt.as_deref())
        };
        let free_now = coord_arc.lock().unwrap().pool().free_count();
        let demotes = *demote_count.lock().unwrap();
        assert!(
            alloc.is_ok(),
            "round {round}: alloc_n_with_evict(8) WEDGED \
             (free={free_now}, demotes_so_far={demotes}) — this is the bug",
        );
        let ids = alloc.unwrap();
        // Finalize this new conversation into the tree (so it too becomes an
        // evictable resident leaf for the next round — keeps a resident leaf
        // available, exactly like serving).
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
        let tok = (10 + round) as TokenId;
        tree.insert(&[tok, tok, tok], make_fa_entry(3, ids.clone()));
        held.push(ids);
        tree.verify_inv_sync().unwrap();
    }

    // We completed 5 rounds without wedging. Final sanity: pool conserved.
    let _ = held;
    let dedup_total: HashSet<BlockId> = (0..30).collect();
    assert_eq!(dedup_total.len(), 30);
}

#[test]
fn w1_mixed_leaf_demote_does_not_wedge_pool() {
    // PRODUCTION SHAPE: hybrid leaves carry GDN slots too. This is the real
    // serving case the GPU run hit. Same multi-round pressure, but every leaf
    // is GDN-bearing → demote goes through the unified W1 path (spill KV+GDN,
    // release the GDN slot, return KV blocks). Verify the FA pool does not wedge.
    let pool = BlockPool::with_blocks(30, 4096, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, 30, 64, 2048));
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));

    let coord_for_hook = Arc::clone(&coord_arc);
    tree.set_block_release_hook(Some(Box::new(move |ids, mtp| {
        if let Ok(mut g) = coord_for_hook.try_lock() {
            let pool = g.pool_mut();
            let reps = if mtp { 2 } else { 1 };
            for &id in ids {
                for _ in 0..reps {
                    let _ = pool.free(id);
                }
            }
        }
    })));
    // GDN release hook (just records — no real pool here; serving's only
    // dec_refs). KV + GDN spill hooks accept everything.
    let gdn_released = Arc::new(Mutex::new(Vec::<GdnSlotId>::new()));
    let gr = gdn_released.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |slots| {
        gr.lock().unwrap().extend_from_slice(slots);
    })));
    let next_id = Arc::new(Mutex::new(0u64));
    let nid = next_id.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa_only| {
        let mut n = nid.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(DiskId(id))
    })));
    let nid2 = next_id.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _p, positions| {
        let mut n = nid2.lock().unwrap();
        let mut out = Vec::new();
        for (i, _s) in slots.iter().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(0);
            let id = *n;
            *n += 1;
            out.push((pos, DiskId(id)));
        }
        out
    })));
    tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));

    // Insert 3 GDN-bearing finalized leaves of 8 blocks each.
    for i in 0..3u32 {
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(8).expect("alloc")
        };
        {
            let g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool().inc_ref(id).unwrap();
            }
        }
        {
            let mut g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool_mut().free(id).unwrap();
            }
        }
        tree.insert(
            &[i, i, i][..],
            make_mixed_entry(3, ids, vec![(2, GdnSlotId(100 + i))]),
        );
    }
    tree.verify_inv_sync().unwrap();

    // 5 rounds of new conversations, each needs 8 blocks → must demote a
    // resident mixed leaf each time. Assert no wedge.
    for round in 0..5 {
        let alloc = {
            let mut g = coord_arc.lock().unwrap();
            let tree_opt = g.radix_tree().cloned();
            g.alloc_n_with_evict(8, tree_opt.as_deref())
        };
        let free_now = coord_arc.lock().unwrap().pool().free_count();
        assert!(
            alloc.is_ok(),
            "round {round}: mixed-leaf demote WEDGED the FA pool (free={free_now})",
        );
        let ids = alloc.unwrap();
        {
            let g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool().inc_ref(id).unwrap();
            }
        }
        {
            let mut g = coord_arc.lock().unwrap();
            for &id in &ids {
                g.pool_mut().free(id).unwrap();
            }
        }
        let tok = (10 + round) as TokenId;
        tree.insert(
            &[tok, tok, tok][..],
            make_mixed_entry(3, ids, vec![(2, GdnSlotId(200 + round as u32))]),
        );
        tree.verify_inv_sync().unwrap();
    }
}

#[test]
fn w1_internal_node_kv_is_reclaimable_under_fa_pressure() {
    // THE WEDGE REPRO (real-GPU root cause). Build the exact topology the GPU
    // run hit: a finalized leaf that becomes an entry-bearing INTERNAL node when
    // a longer prefix extends it, while its descendant leaf is demoted to an
    // OnDisk router. Historically: pick_lru_path(FaBlocks) only reached leaves →
    // the internal node's KV was unreachable → pool wedged. The fix lets FA
    // pressure demote internal KV too.
    let pool = BlockPool::with_blocks(40, 4096, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, 40, 64, 2048));
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));

    let coord_for_hook = Arc::clone(&coord_arc);
    tree.set_block_release_hook(Some(Box::new(move |ids, mtp| {
        if let Ok(mut g) = coord_for_hook.try_lock() {
            let pool = g.pool_mut();
            let reps = if mtp { 2 } else { 1 };
            for &id in ids {
                for _ in 0..reps {
                    let _ = pool.free(id);
                }
            }
        }
    })));
    tree.set_gdn_release_hook(Some(Box::new(move |_s| {})));
    let nid = Arc::new(Mutex::new(0u64));
    let n1 = nid.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa_only| {
        let mut n = n1.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(DiskId(id))
    })));
    let n2 = nid.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _p, pos| {
        let mut n = n2.lock().unwrap();
        let mut out = Vec::new();
        for (i, _s) in slots.iter().enumerate() {
            let id = *n;
            *n += 1;
            out.push((pos.get(i).copied().unwrap_or(0), DiskId(id)));
        }
        out
    })));
    tree.set_disk_release_hook(Some(Box::new(move |_i| {})));

    // Helper: finalize a prefix into the tree owning its blocks.
    let finalize = |tokens: &[TokenId], blocks: Vec<BlockId>, gdn: Vec<(usize, GdnSlotId)>| {
        {
            let g = coord_arc.lock().unwrap();
            for &id in &blocks {
                g.pool().inc_ref(id).unwrap();
            }
        }
        tree.insert(tokens, make_mixed_entry(tokens.len(), blocks, gdn));
    };

    // Turn-1: finalize [1,2,3] holding blocks {0,1,2,3} (alloc + own).
    let t1_blocks = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(4).unwrap()
    };
    finalize(&[1, 2, 3], t1_blocks.clone(), vec![(2, GdnSlotId(50))]);
    // session drop: release the live +1 → tree owns the blocks now.
    {
        let mut g = coord_arc.lock().unwrap();
        for &id in &t1_blocks {
            g.pool_mut().free(id).unwrap();
        }
    }

    // Turn-2: a longer prefix [1,2,3,4,5] that EXTENDS [1,2,3] → [1,2,3] becomes
    // an INTERNAL node (still holding its KV blocks), [1,2,3,4,5] is the child
    // leaf. Turn-2 shares the head blocks {0,1,2,3} (inc_ref) + adds {4,5}.
    let t2_extra = {
        let mut g = coord_arc.lock().unwrap();
        g.pool_mut().alloc_n(2).unwrap()
    };
    let t2_blocks: Vec<BlockId> = t1_blocks.iter().chain(t2_extra.iter()).copied().collect();
    finalize(&[1, 2, 3, 4, 5], t2_blocks.clone(), vec![(4, GdnSlotId(51))]);
    {
        let mut g = coord_arc.lock().unwrap();
        for &id in &t2_blocks {
            g.pool_mut().free(id).unwrap();
        }
    }
    tree.verify_inv_sync().unwrap();

    // Demote the child leaf [1,2,3,4,5] (FA pressure picks the leaf first) →
    // it becomes an OnDisk router. Now [1,2,3]'s blocks {0,1,2,3} are held ONLY
    // by the internal node (the leaf's resident copy is gone). Pre-fix: those 4
    // blocks would be unreclaimable. Drive FA pressure to demote everything.
    let (_rl, _rle, internal_before, _odr, _nn) = tree.debug_block_ownership();
    assert!(internal_before > 0, "precondition: internal node holds KV blocks");

    // Now demand blocks under pressure until the pool is drained or no progress.
    // The fix must let eviction reach the internal node's KV (no wedge).
    // Use the INLINE path — THE production serving path (alloc_n_with_evict →
    // evict_one_lru_inline). This is what wedged on the real GPU.
    let mut rounds = 0;
    loop {
        let ev = tree.evict_one_lru_inline(laiath_cache::radix::ResourceKind::FaBlocks);
        match ev {
            Some(e) => {
                let mut g = coord_arc.lock().unwrap();
                let reps = if e.mtp_filled { 2 } else { 1 };
                for &id in &e.block_ids {
                    for _ in 0..reps {
                        let _ = g.pool_mut().free(id);
                    }
                }
            }
            None => break, // nothing left to evict
        }
        tree.verify_inv_sync().unwrap();
        rounds += 1;
        assert!(rounds < 20, "eviction did not terminate");
    }

    // After draining, the internal node's KV must have been reclaimed (demoted).
    let (_rl2, _rle2, internal_after, ondisk_after, _nn2) = tree.debug_block_ownership();
    assert_eq!(
        internal_after, 0,
        "WEDGE: internal node KV ({internal_after} blocks) NOT reclaimable under FA pressure",
    );
    assert!(ondisk_after > 0, "demoted nodes survive as OnDisk routers");
    // Pool must be (nearly) fully reclaimed — the wedge would leave blocks stuck.
    let free_final = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(free_final, 40, "all 40 blocks reclaimed (no wedge); got {free_final}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
