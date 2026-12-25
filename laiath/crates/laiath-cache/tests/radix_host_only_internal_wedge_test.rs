// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-only FA wedge repro (task 11-22-laiath-prefill-nondet, exp-12).
//!
//! Serving box: host KV tier on (2 GiB budget), no disk hook. A multi-turn
//! prefix makes `[1,2]` an internal node holding KV with child `[1,2,3]`.
//! FA pressure host-demotes the child, which stays as a KV-less
//! `HostResident` router, so the parent never becomes a leaf. Before the fix
//! the parent's KV was not an FA candidate without a DISK hook, and the next
//! `alloc_n_with_evict` failed with `PoolExhausted` (exp-12 wedge_diag:
//! resident_leaf_blocks=0 internal_blocks=1012 fa_free=26/1550).
//!
//! The host hook below models a full budget: it accepts one blob and declines
//! further offers until a blob is released.

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{
    HostBlobId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy, TokenId,
};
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

fn build_coord(num_blocks: usize) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>) {
    let pool = BlockPool::with_blocks(num_blocks, 4096, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    (Arc::new(Mutex::new(coord)), tree)
}

/// Host hook with a budget of `cap` blobs; release frees budget.
fn install_host_budget(tree: &RadixTree, cap: usize) -> Arc<Mutex<usize>> {
    let used = Arc::new(Mutex::new(0usize));
    let next = Arc::new(Mutex::new(0u64));
    {
        let used = used.clone();
        tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
            let mut u = used.lock().unwrap();
            if *u >= cap {
                return None;
            }
            *u += 1;
            let mut n = next.lock().unwrap();
            *n += 1;
            Some(HostBlobId(*n))
        })));
    }
    {
        let used = used.clone();
        tree.set_host_release_hook(Some(Box::new(move |ids| {
            let mut u = used.lock().unwrap();
            *u = u.saturating_sub(ids.len());
        })));
    }
    tree.set_gdn_release_hook(Some(Box::new(|_| {})));
    used
}

/// Allocate `n` blocks and hand one ref to the tree (the engine pattern).
fn tree_owned_blocks(coord: &Arc<Mutex<KVCacheCoordinator>>, n: usize) -> Vec<BlockId> {
    let mut g = coord.lock().unwrap();
    let ids = g.pool_mut().alloc_n(n).expect("alloc");
    for &id in &ids {
        g.pool().inc_ref(id).unwrap();
    }
    for &id in &ids {
        g.pool_mut().free(id).unwrap();
    }
    ids
}

fn alloc_with_evict(coord: &Arc<Mutex<KVCacheCoordinator>>, n: usize) -> Vec<BlockId> {
    let mut g = coord.lock().unwrap();
    let tree = g.radix_tree().cloned();
    g.alloc_n_with_evict(n, tree.as_deref())
        .unwrap_or_else(|e| panic!("alloc_n_with_evict({n}) wedged: {e:?}"))
}

fn run_wedge_case(parent_first: bool) {
    // 8 blocks: parent 3 + child 3 tree-owned, 2 free.
    let (coord, tree) = build_coord(8);
    let _used = install_host_budget(&tree, 1);
    let parent_blocks = tree_owned_blocks(&coord, 3);
    let child_blocks = tree_owned_blocks(&coord, 3);
    let parent: Vec<TokenId> = vec![1, 2];
    let child: Vec<TokenId> = vec![1, 2, 3];
    if parent_first {
        tree.insert(&parent, make_fa_entry(2, parent_blocks));
        tree.insert(&child, make_fa_entry(3, child_blocks));
    } else {
        tree.insert(&child, make_fa_entry(3, child_blocks));
        tree.insert(&parent, make_fa_entry(2, parent_blocks));
    }
    assert_eq!(coord.lock().unwrap().pool().free_count(), 2);

    // Turn N: needs 3, evicts one entry (host budget now full).
    let held = alloc_with_evict(&coord, 3);
    assert_eq!(held.len(), 3);
    // Turn N+1: needs 3 more with 2 free. Pre-fix: PoolExhausted.
    let more = alloc_with_evict(&coord, 3);
    assert_eq!(more.len(), 3);
    let (res_leaf, _, internal, _, _) = tree.debug_block_ownership();
    assert_eq!(res_leaf + internal, 0, "all tree KV left the device pool");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_only_internal_kv_is_reclaimable_parent_inserted_first() {
    run_wedge_case(true);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_only_internal_kv_is_reclaimable_child_inserted_first() {
    run_wedge_case(false);
}

/// Audit item 1: with every tree entry already host-resident (no GPU victim),
/// `enforce_kv_reserve` must not reclaim host routers: that frees no pool
/// block and only loses host cache.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_reserve_does_not_drain_host_routers_without_gpu_victims() {
    // 8 blocks: two leaves of 3 tree-owned blocks, 2 free.
    let (coord, tree) = build_coord(8);
    let used = install_host_budget(&tree, 10);
    let a = tree_owned_blocks(&coord, 3);
    let b = tree_owned_blocks(&coord, 3);
    tree.insert(&[1, 2, 3], make_fa_entry(3, a));
    tree.insert(&[7, 8, 9], make_fa_entry(3, b));
    // Needs 8 with 2 free: host-demotes both leaves into KV-less routers.
    let held = alloc_with_evict(&coord, 8);
    assert_eq!(held.len(), 8);
    assert_eq!(*used.lock().unwrap(), 2, "both leaves host-resident");
    let (res_leaf, _, internal, _, n_nodes) = tree.debug_block_ownership();
    assert_eq!(res_leaf + internal, 0, "no GPU victim left");
    assert_eq!(n_nodes, 3, "RT-D3: root + two host routers after the alloc");

    let mut g = coord.lock().unwrap();
    g.pool_mut().set_reserved_live(4);
    assert_eq!(g.pool().free_count(), 0);
    let t = g.radix_tree().cloned();
    g.enforce_kv_reserve(t.as_deref());
    assert_eq!(g.pool().free_count(), 0);
    drop(g);
    assert_eq!(*used.lock().unwrap(), 2, "host routers kept: reclaim frees no pool block");
    let (_, _, _, _, n_nodes) = tree.debug_block_ownership();
    assert_eq!(n_nodes, 3, "RT-D3: root + two host routers kept in the tree after enforce_kv_reserve");
}

/// Audit item 2: disk hook only. A declined internal disk demote falls back to
/// the LRU leaf (deleted when its own demote also declines) instead of
/// returning `None`; before the fix the allocation failed with
/// `PoolExhausted` while the leaf's blocks were still reclaimable.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn disk_only_declined_internal_falls_back_to_lru_leaf() {
    let (coord, tree) = build_coord(8);
    let offers: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let offers = offers.clone();
        // Disk store full: record each offer (path length) and decline it.
        tree.set_kv_spill_hook(Some(Box::new(move |_b, path, _mtp, _swa| {
            offers.lock().unwrap().push(path.len());
            None
        })));
    }
    tree.set_disk_release_hook(Some(Box::new(|_| {})));
    tree.set_gdn_release_hook(Some(Box::new(|_| {})));
    let parent_blocks = tree_owned_blocks(&coord, 3);
    let child_blocks = tree_owned_blocks(&coord, 3);
    // Parent first: it is the LRU candidate and is internal.
    tree.insert(&[1, 2], make_fa_entry(2, parent_blocks));
    tree.insert(&[1, 2, 3], make_fa_entry(3, child_blocks));

    let got = alloc_with_evict(&coord, 3);
    assert_eq!(got.len(), 3);
    let offers = offers.lock().unwrap().clone();
    // Two declined offers: the internal parent, then the LRU leaf.
    assert_eq!(offers.len(), 2, "internal then leaf offered: {offers:?}");
    let (res_leaf, _, internal, _, _) = tree.debug_block_ownership();
    // Child deleted (3 blocks freed, 5 free >= 3); the parent keeps its KV
    // and is now a leaf.
    assert_eq!((res_leaf, internal), (3, 0), "child deleted, parent KV kept as a leaf");
}

// ---------------------------------------------------------------------------
// Non-FaBlocks kinds with a host hook and NO disk hook: behavior pinned to
// 276251746 (before internal KV became an FA candidate on host-only boxes).
// ---------------------------------------------------------------------------

/// Host hook with a budget of `cap` blobs that records each offer as
/// `(path_len, swa_window_only)`; release frees budget.
fn install_host_recorder(tree: &RadixTree, cap: usize) -> Arc<Mutex<Vec<(usize, bool)>>> {
    let used = Arc::new(Mutex::new(0usize));
    let next = Arc::new(Mutex::new(0u64));
    let offers: Arc<Mutex<Vec<(usize, bool)>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let used = used.clone();
        let offers = offers.clone();
        tree.set_kv_host_spill_hook(Some(Box::new(move |_b, path, _mtp, swa| {
            offers.lock().unwrap().push((path.len(), swa));
            let mut u = used.lock().unwrap();
            if *u >= cap {
                return None;
            }
            *u += 1;
            let mut n = next.lock().unwrap();
            *n += 1;
            Some(HostBlobId(*n))
        })));
    }
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        let mut u = used.lock().unwrap();
        *u = u.saturating_sub(ids.len());
    })));
    tree.set_gdn_release_hook(Some(Box::new(|_| {})));
    offers
}

/// Parent `[1,2]` (internal, 3 blocks) inserted first (LRU), child `[1,2,3]`
/// (leaf, 3 blocks). `slots` adds one GDN slot to each entry.
fn build_parent_child(
    coord: &Arc<Mutex<KVCacheCoordinator>>,
    tree: &RadixTree,
    slots: bool,
) -> (Vec<BlockId>, Vec<BlockId>) {
    let pb = tree_owned_blocks(coord, 3);
    let cb = tree_owned_blocks(coord, 3);
    let mut pe = make_fa_entry(2, pb.clone());
    let mut ce = make_fa_entry(3, cb.clone());
    if slots {
        pe.gdn_slot_ids = vec![(0, GdnSlotId(1))];
        pe.meta.gdn_bytes = 8;
        ce.gdn_slot_ids = vec![(0, GdnSlotId(2))];
        ce.meta.gdn_bytes = 8;
    }
    tree.insert(&[1, 2], pe);
    tree.insert(&[1, 2, 3], ce);
    (pb, cb)
}

fn sorted(mut v: Vec<BlockId>) -> Vec<BlockId> {
    v.sort();
    v
}

/// AnyEvictable (inline): the internal parent is NOT a candidate without a
/// disk hook, so the LRU pick is the child leaf, host-demoted (one offer,
/// path length 3). With the host-hook widening applied to AnyEvictable the
/// parent was picked and host-demoted instead (offer path length 2).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_only_any_evictable_inline_stays_leaf_only() {
    let (coord, tree) = build_coord(8);
    let offers = install_host_recorder(&tree, 10);
    let (_pb, cb) = build_parent_child(&coord, &tree, false);
    let ev = tree
        .evict_one_lru_inline(ResourceKind::AnyEvictable)
        .expect("child leaf is evictable");
    assert_eq!(sorted(ev.block_ids), sorted(cb), "the child leaf is the victim");
    assert_eq!(*offers.lock().unwrap(), vec![(3, false)], "leaf offered, parent never");
    let (res_leaf, _, internal, _, _) = tree.debug_block_ownership();
    assert_eq!(internal, 3, "parent KV untouched");
    assert_eq!(res_leaf, 0);
}

/// FaBlocks and AnyEvictable (non-inline `evict_one_lru`): no internal
/// host-demote exists there, so without a disk hook the pick stays leaf-only:
/// the child is deleted and the call returns `true`. With internal KV as a
/// candidate the parent was picked, its disk demote declined and the call
/// returned `false` with nothing freed.
fn non_inline_case(kind: ResourceKind) {
    let (coord, tree) = build_coord(8);
    let offers = install_host_recorder(&tree, 10);
    build_parent_child(&coord, &tree, false);
    assert!(tree.evict_one_lru(kind), "{kind:?}: leaf evicted");
    assert!(offers.lock().unwrap().is_empty(), "{kind:?}: non-inline never host-demotes");
    let (res_leaf, _, internal, _, _) = tree.debug_block_ownership();
    assert_eq!((res_leaf, internal), (3, 0), "{kind:?}: child deleted, parent now a leaf");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_only_non_inline_evict_stays_leaf_only() {
    non_inline_case(ResourceKind::FaBlocks);
    non_inline_case(ResourceKind::AnyEvictable);
}

/// GdnSlots (inline): the internal parent carries a GDN slot, so it is the
/// LRU pick (as at 276251746). Its host demote declines (budget 0) and there
/// is no disk hook: the call returns `None` and the tree is unchanged. The
/// FA-only decline fallback (router reclaim, then LRU leaf) must not run for
/// GdnSlots; it would have deleted the child leaf.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_only_gdn_slots_inline_declined_internal_returns_none() {
    let (coord, tree) = build_coord(8);
    let offers = install_host_recorder(&tree, 0);
    build_parent_child(&coord, &tree, true);
    assert!(tree.evict_one_lru_inline(ResourceKind::GdnSlots).is_none());
    assert_eq!(*offers.lock().unwrap(), vec![(2, false)], "only the internal parent offered");
    let (res_leaf, _, internal, _, _) = tree.debug_block_ownership();
    assert_eq!((res_leaf, internal), (3, 3), "tree unchanged");
}

/// SWA window: FA-pressure eviction (including the host-router reclaim and
/// leaf fallback) only ever offers the FA-full blob (`swa_window_only` is
/// false on every offer); window-only blobs come from the explicit
/// `request_backup_swa_window_forced` path, which this change does not touch.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_only_fa_eviction_never_offers_window_only() {
    let (coord, tree) = build_coord(8);
    let offers = install_host_recorder(&tree, 1);
    build_parent_child(&coord, &tree, false);
    assert_eq!(alloc_with_evict(&coord, 3).len(), 3);
    assert_eq!(alloc_with_evict(&coord, 3).len(), 3);
    let offers = offers.lock().unwrap().clone();
    assert!(!offers.is_empty());
    assert!(offers.iter().all(|&(_, swa)| !swa), "window-only offer: {offers:?}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
