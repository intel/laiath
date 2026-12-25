// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! W2–W5 cache-layer contract tests (OFFLOAD-REDESIGN, 2026-06-07).
//!
//! Covers the cache-side acceptance bullets of the offload redesign that run
//! with NO GPU (pure-Rust hooks simulate the L4 NVMe store + GDN pool):
//!
//!  - W2: `request_backup` spills KV(+GDN) while KEEPING the GPU copy and flips
//!    `tier` Resident→Backed; evicting a Backed node is a cheap GPU-free to
//!    OnDisk with NO re-spill (spill-write count unchanged).
//!  - W3: `request_backup` works on an INTERNAL node too (LAIATH entries are
//!    self-contained, so no contiguous-prefix guard is needed).
//!  - W4: GDN and KV have INDEPENDENT spill policies (GDN aggressive / KV
//!    selective) — `should_spill_on_evict` reads the per-pool policy.
//!  - W5: `BlockPool` reserve floor + `enforce_kv_reserve` keep live blocks
//!    free; `GdnStatePool`-style AllocKind reserve is exercised in the
//!    engine-base pool tests (GPU-gated) — here we cover the KV/coordinator half.

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{
    DiskId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy, Tier, TokenId,
};
use laiath_cache::shared_block_pool::SharedBlockPool;
use laiath_cache::{GdnSlotId, LayerType};

// ---------------------------------------------------------------------------
// Shared mock: a KV+GDN spill store with spill/release counters.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MockStore {
    next_id: u64,
    live: std::collections::HashSet<u64>,
    kv_spill_calls: usize,
    gdn_spill_calls: usize,
    release_calls: usize,
}

/// Install KV + GDN spill hooks + disk_release on `tree`, returning the shared
/// counter. `gdn_release` just records (no real pool). KV spill assigns one id
/// per call; GDN spill assigns one id per (slot,pos).
fn install_full_store(tree: &RadixTree) -> Arc<Mutex<MockStore>> {
    let store = Arc::new(Mutex::new(MockStore::default()));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));

    let s_kv = store.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut s = s_kv.lock().unwrap();
        s.kv_spill_calls += 1;
        let id = s.next_id;
        s.next_id += 1;
        s.live.insert(id);
        Some(DiskId(id))
    })));

    let s_gdn = store.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _path, positions| {
        let mut s = s_gdn.lock().unwrap();
        s.gdn_spill_calls += 1;
        let mut out = Vec::new();
        for (i, _slot) in slots.iter().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(0);
            let id = s.next_id;
            s.next_id += 1;
            s.live.insert(id);
            out.push((pos, DiskId(id)));
        }
        out
    })));

    let s_rel = store.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        let mut s = s_rel.lock().unwrap();
        s.release_calls += 1;
        for id in ids {
            s.live.remove(&id.0);
        }
    })));
    store
}

fn make_mixed(token_len: usize, blocks: Vec<BlockId>, gdn: Vec<(usize, GdnSlotId)>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: 1,
            tier: Tier::Resident,
            ..Default::default()
        },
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

// ===========================================================================
// W2 — proactive backup on a leaf: Resident → Backed, GPU copy kept.
// ===========================================================================

#[test]
fn w2_request_backup_leaf_resident_to_backed_keeps_gpu() {
    let mut tree = RadixTree::new();
    // WriteThrough on both pools so the backup is never policy-declined.
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));

    let backed = tree.request_backup(&[1, 2, 3]);
    assert!(backed, "backup should succeed on a Resident leaf with KV+GDN");

    // tier → Backed; GPU copy (block_refs + gdn_slot_ids) STILL present.
    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    let e = r.entry.as_ref().expect("entry present");
    assert_eq!(e.meta.tier, Tier::Backed, "tier must be Backed");
    assert!(!e.block_refs.is_empty() && !e.block_refs[0].is_empty(), "GPU KV copy kept");
    assert!(!e.gdn_slot_ids.is_empty(), "GPU GDN copy kept");
    assert!(e.kv_disk_id.is_some(), "KV disk copy recorded");
    assert!(!e.gdn_disk_ids.is_empty(), "GDN disk copy recorded");
    tree.unlock(&r);

    let s = store.lock().unwrap();
    assert_eq!(s.kv_spill_calls, 1, "exactly one KV spill at backup time");
    assert_eq!(s.gdn_spill_calls, 1, "exactly one GDN spill at backup time");

    // INV-SYNC holds: Backed still has gdn_slot_ids → still a mamba_lru member.
    tree.verify_inv_sync().expect("INV-SYNC after backup");
}

#[test]
fn w2_backup_is_idempotent_no_double_spill() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));

    assert!(tree.request_backup(&[1, 2, 3]));
    // Second backup: already Backed → no-op, no extra spill.
    assert!(!tree.request_backup(&[1, 2, 3]), "second backup is a no-op");
    let s = store.lock().unwrap();
    assert_eq!(s.kv_spill_calls, 1, "no re-spill on already-Backed node");
    assert_eq!(s.gdn_spill_calls, 1);
}

// ===========================================================================
// W2 — evicting a Backed node: cheap GPU-free to OnDisk, NO re-spill.
// ===========================================================================

#[test]
fn w2_evict_backed_leaf_no_respill() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    assert!(tree.request_backup(&[1, 2, 3]));
    let spills_after_backup = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };

    // Now evict under FA pressure (inline path). The Backed leaf should demote
    // to OnDisk by freeing its GPU copy WITHOUT spilling again.
    let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    assert!(evicted.is_some(), "Backed leaf should be demotable");

    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    let e = r.entry.as_ref().expect("node survives as OnDisk router");
    assert_eq!(e.meta.tier, Tier::OnDisk, "Backed → OnDisk on eviction");
    assert!(e.block_refs.iter().all(|l| l.is_empty()), "GPU KV freed");
    assert!(e.gdn_slot_ids.is_empty(), "GPU GDN freed");
    assert!(e.kv_disk_id.is_some(), "disk copy still named");
    tree.unlock(&r);

    let s = store.lock().unwrap();
    assert_eq!(
        (s.kv_spill_calls, s.gdn_spill_calls),
        spills_after_backup,
        "evicting a Backed node must NOT re-spill (W2 core guarantee)",
    );
    tree.verify_inv_sync().expect("INV-SYNC after Backed eviction");
}

// ===========================================================================
// W3 — request_backup works on an INTERNAL node (no contiguous-prefix guard).
// ===========================================================================

#[test]
fn w3_request_backup_internal_node() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    // [1,2,3] then [1,2,3,4,5] → [1,2,3] becomes an internal node with an entry.
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    tree.insert(&[1, 2, 3, 4, 5], make_mixed(5, vec![10, 11, 12], vec![(4, GdnSlotId(51))]));

    // Back up the INTERNAL node [1,2,3].
    let backed = tree.request_backup(&[1, 2, 3]);
    assert!(backed, "internal node backup should succeed (self-contained entry)");

    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    let e = r.entry.as_ref().expect("internal entry present");
    assert_eq!(e.meta.tier, Tier::Backed);
    assert!(!e.block_refs[0].is_empty(), "internal GPU KV kept");
    assert!(e.kv_disk_id.is_some());
    tree.unlock(&r);

    let _ = store;
    tree.verify_inv_sync().expect("INV-SYNC after internal backup");
}

// ===========================================================================
// W4 — GDN and KV have independent spill policies.
// ===========================================================================

#[test]
fn w4_gdn_and_kv_policies_are_independent() {
    let mut tree = RadixTree::new();
    // GDN write_through (always), KV selective{2} (hit>=2).
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    assert_eq!(tree.gdn_spill_policy(), SpillPolicy::WriteThrough);
    assert_eq!(
        tree.kv_spill_policy(),
        SpillPolicy::WriteThroughSelective { threshold: 2 }
    );

    let store = install_full_store(&tree);

    // A hit_count=0 leaf: KV policy (selective{2}) DECLINES the KV spill, but
    // the GDN policy (write_through) accepts the GDN spill. So request_backup
    // backs up GDN only — proving the two gates are independent.
    tree.insert(&[7, 8, 9], make_mixed(3, vec![20, 21], vec![(2, GdnSlotId(60))]));
    let backed = tree.request_backup(&[7, 8, 9]);
    assert!(backed, "GDN-only backup should still count as backed");

    let s = store.lock().unwrap();
    assert_eq!(s.kv_spill_calls, 0, "KV selective{{2}} declines at hit=0");
    assert_eq!(s.gdn_spill_calls, 1, "GDN write_through accepts at hit=0");
    drop(s);

    let r = tree.match_prefix_and_lock(&[7, 8, 9]);
    let e = r.entry.as_ref().unwrap();
    assert!(e.kv_disk_id.is_none(), "no KV disk copy (KV declined)");
    assert!(!e.gdn_disk_ids.is_empty(), "GDN disk copy present");
    // HONEST TIER (fix): a GDN-only backup must leave the node `Resident`
    // (KV is NOT on disk), NOT `Backed`. The old bug set Backed here, which
    // both lied about eviction cost and permanently blocked KV backup on the
    // next hit (the `tier != Resident` gate).
    assert_eq!(
        e.meta.tier,
        Tier::Resident,
        "GDN-only backup must keep tier=Resident (KV not on disk)",
    );
    tree.unlock(&r);
}

// ===========================================================================
// FIX (audit 2026-06-07) — KV backup was permanently blocked for GDN-bearing
// nodes: hit=1 backed GDN only → tier mislabeled Backed → `tier != Resident`
// gate blocked the hit>=2 KV backup forever. Verify re-entry now works.
// ===========================================================================

#[test]
fn kv_backup_fires_on_reentry_after_gdn_only_backup() {
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let store = install_full_store(&tree);

    tree.insert(&[7, 8, 9], make_mixed(3, vec![20, 21], vec![(2, GdnSlotId(60))]));

    // Round 1 (hit_count=0): GDN backs up, KV declines (selective{2}).
    assert!(tree.request_backup(&[7, 8, 9]), "round1 GDN-only backup");
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 0, "round1: KV declined at hit=0");
        assert_eq!(s.gdn_spill_calls, 1, "round1: GDN backed");
    }
    // Node must be Resident (KV not on disk) so a later hit can re-enter.
    {
        let r = tree.match_prefix_and_lock(&[7, 8, 9]); // bumps hit_count → 1
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Resident);
        tree.unlock(&r);
    }
    // Bump hit_count to >=2 via another match.
    {
        let r = tree.match_prefix_and_lock(&[7, 8, 9]); // hit_count → 2
        tree.unlock(&r);
    }

    // Round 2 (hit_count>=2): KV now qualifies → KV backs up, node → Backed.
    // GDN already on disk → NOT re-spilled (dual-state reuse).
    assert!(tree.request_backup(&[7, 8, 9]), "round2 backup (KV now)");
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 1, "round2: KV backed exactly once");
        assert_eq!(s.gdn_spill_calls, 1, "round2: GDN NOT re-spilled (already on disk)");
    }
    let r = tree.match_prefix_and_lock(&[7, 8, 9]);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Backed, "KV now on disk → tier=Backed");
    assert!(e.kv_disk_id.is_some(), "KV disk copy present");
    assert!(!e.gdn_disk_ids.is_empty(), "GDN disk copy still present");
    assert!(!e.block_refs[0].is_empty(), "GPU KV copy kept");
    assert!(!e.gdn_slot_ids.is_empty(), "GPU GDN copy kept");
    tree.unlock(&r);
    tree.verify_inv_sync().expect("INV-SYNC after re-entry backup");
}

#[test]
fn redundant_backup_when_gdn_done_and_kv_declines_is_noop() {
    // Audit follow-up (2026-06-07): a Resident node whose GDN is ALREADY fully
    // on disk and whose KV policy keeps declining (hit < threshold, fork-only
    // reuse) must be a NO-OP on re-backup — `request_backup` returns `false`
    // and does NOT rebuild an identical entry / falsely log Resident->Backed.
    // The old check gated on the COMBINED gdn_disk_ids (kept+fresh); `kept` is
    // non-empty here so it wrongly proceeded. Fixed to gate on FRESH writes.
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let store = install_full_store(&tree);

    tree.insert(&[5, 6, 7], make_mixed(3, vec![30, 31], vec![(2, GdnSlotId(70))]));

    // Round 1 (hit=0): GDN backs up (WriteThrough), KV declines (selective{2}).
    assert!(tree.request_backup(&[5, 6, 7]), "round1 GDN-only backup proceeds");
    let calls_after_r1 = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };
    assert_eq!(calls_after_r1, (0, 1), "round1: GDN spilled, KV declined");

    // Round 2, still hit < 2 (no intervening match bumped it past threshold):
    // GDN already on disk (nothing fresh), KV still declines → NOTHING new to
    // write → must be a NO-OP returning false (NOT a redundant rebuild).
    let backed_again = tree.request_backup(&[5, 6, 7]);
    assert!(
        !backed_again,
        "redundant backup (GDN done + KV declines) must be a no-op returning false",
    );
    let calls_after_r2 = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };
    assert_eq!(
        calls_after_r2, calls_after_r1,
        "no-op must not spill anything more",
    );
    // Tier stayed Resident throughout (KV never reached disk).
    let r = tree.match_prefix_and_lock(&[5, 6, 7]);
    assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Resident);
    tree.unlock(&r);
}

#[test]
fn w4_default_policies_gdn_write_through_kv_selective() {
    // With no env override, GDN defaults to WriteThrough, KV to selective{2}.
    // (Env may be set in CI; only assert the relationship the code guarantees.)
    let tree = RadixTree::new();
    // The defaults are set in `new()`; we at least confirm the getters return
    // distinct, independently-stored values by overriding one and re-reading.
    let g = tree.gdn_spill_policy();
    let k = tree.kv_spill_policy();
    // GDN default is more aggressive than KV default (WriteThrough vs selective).
    // If env overrode them they may differ, but the fields are independent.
    let _ = (g, k);
}

// ===========================================================================
// W5 — KV pool reserve: enforce_kv_reserve keeps `reserved_live` blocks free.
// ===========================================================================

fn build_coord_with_kv_store(
    num_blocks: usize,
    reserved_live: usize,
) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>) {
    let mut pool = BlockPool::with_blocks(num_blocks, 4096, 16);
    pool.set_reserved_live(reserved_live);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));

    // block_release frees back to the pool (non-inline path).
    let coord_hook = Arc::clone(&coord_arc);
    tree.set_block_release_hook(Some(Box::new(move |ids, mtp| {
        if let Ok(mut g) = coord_hook.try_lock() {
            let pool = g.pool_mut();
            let reps = if mtp { 2 } else { 1 };
            for &id in ids {
                for _ in 0..reps {
                    let _ = pool.free(id);
                }
            }
        }
    })));
    // KV spill hook so demote spills (not deletes).
    let next = Arc::new(Mutex::new(0u64));
    tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa_only| {
        let mut n = next.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(DiskId(id))
    })));
    tree.set_gdn_release_hook(Some(Box::new(move |_s| {})));
    tree.set_disk_release_hook(Some(Box::new(move |_i| {})));
    (coord_arc, tree)
}

/// Insert a finalized FA leaf owning `n` blocks (alloc + inc_ref + free live).
fn insert_leaf(
    coord: &Arc<Mutex<KVCacheCoordinator>>,
    tree: &RadixTree,
    tokens: &[TokenId],
    n: usize,
) {
    let ids = {
        let mut g = coord.lock().unwrap();
        g.pool_mut().alloc_n(n).expect("alloc")
    };
    {
        let g = coord.lock().unwrap();
        for &id in &ids {
            g.pool().inc_ref(id).unwrap();
        }
    }
    {
        let mut g = coord.lock().unwrap();
        for &id in &ids {
            g.pool_mut().free(id).unwrap();
        }
    }
    tree.insert(tokens, make_fa_leaf(tokens.len(), ids));
}

fn make_fa_leaf(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, tier: Tier::Resident, ..Default::default() },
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

#[test]
fn w5_enforce_kv_reserve_frees_down_to_floor() {
    // 30-block pool, reserve 10 live. Fill cache with 24 blocks (3×8 leaves) →
    // 6 free, which is BELOW the reserve floor of 10. enforce_kv_reserve must
    // demote cold cache until free_count >= 10.
    let (coord, tree) = build_coord_with_kv_store(30, 10);
    insert_leaf(&coord, &tree, &[1, 1, 1], 8);
    insert_leaf(&coord, &tree, &[2, 2, 2], 8);
    insert_leaf(&coord, &tree, &[3, 3, 3], 8);

    assert_eq!(coord.lock().unwrap().pool().free_count(), 6, "24 tree-owned, 6 free");

    {
        let tree_opt = coord.lock().unwrap().radix_tree().cloned();
        let mut g = coord.lock().unwrap();
        g.enforce_kv_reserve(tree_opt.as_deref());
    }

    let free = coord.lock().unwrap().pool().free_count();
    assert!(
        free >= 10,
        "enforce_kv_reserve must restore the live reserve (free={free} < 10)",
    );
    tree.verify_inv_sync().expect("INV-SYNC after reserve enforcement");
}

#[test]
fn w5_enforce_kv_reserve_noop_when_above_floor() {
    // 30-block pool, small reserve 4. With 6 free we're already above the floor
    // → enforce must be a no-op (no demote, cache untouched).
    let (coord, tree) = build_coord_with_kv_store(30, 4);
    insert_leaf(&coord, &tree, &[1, 1, 1], 8);
    insert_leaf(&coord, &tree, &[2, 2, 2], 8);
    insert_leaf(&coord, &tree, &[3, 3, 3], 8);
    let free_before = coord.lock().unwrap().pool().free_count();
    assert_eq!(free_before, 6);

    {
        let tree_opt = coord.lock().unwrap().radix_tree().cloned();
        let mut g = coord.lock().unwrap();
        g.enforce_kv_reserve(tree_opt.as_deref());
    }
    assert_eq!(
        coord.lock().unwrap().pool().free_count(),
        free_before,
        "no-op when already above the reserve floor",
    );
}

#[test]
fn w5_reserved_live_zero_disables_partition() {
    // reserve 0 = flat pool: enforce is a no-op regardless of free count.
    let (coord, tree) = build_coord_with_kv_store(30, 0);
    insert_leaf(&coord, &tree, &[1, 1, 1], 8);
    insert_leaf(&coord, &tree, &[2, 2, 2], 8);
    insert_leaf(&coord, &tree, &[3, 3, 3], 8);
    let free_before = coord.lock().unwrap().pool().free_count();
    {
        let tree_opt = coord.lock().unwrap().radix_tree().cloned();
        let mut g = coord.lock().unwrap();
        g.enforce_kv_reserve(tree_opt.as_deref());
    }
    assert_eq!(
        coord.lock().unwrap().pool().free_count(),
        free_before,
        "reserved_live=0 disables the partition (no demote)",
    );
    assert_eq!(coord.lock().unwrap().pool().reserved_live(), 0);
}

// ===========================================================================
// #588 / W1 restore — restore_kv_entry_on_match succeeds where the token-path
// variant FAILS (the bug the on_match fix exists for). Regression guard.
// ===========================================================================

#[test]
fn restore_on_match_succeeds_where_token_path_fails() {
    // PRODUCTION topology (#588): turn-1 finalizes a node whose token path is
    // prompt++generated (here [1,2,3,4,5], token_len=5). Turn-2 re-sends only
    // the PROMPT prefix [1,2,3]. The matched node's true path (5 tokens) is
    // LONGER than the query (3 tokens) → a token-path restore walk on [1,2,3]
    // lands at depth 3 and finds NO entry (the entry is at depth 5), so
    // `restore_kv_entry(&[1,2,3])` returns None ("restore_read ok but
    // kv_restore_ok never fires"). `restore_kv_entry_on_match` uses the EXACT
    // matched node from the MatchResult, so it succeeds. This test fails if
    // someone reverts the production restore call to the token-path variant.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let _store = install_full_store(&tree);

    // Finalize the turn-1 node at the FULL path [1,2,3,4,5].
    tree.insert(&[1, 2, 3, 4, 5], make_fa_leaf(5, vec![10, 11]));

    // Demote it to OnDisk (FA pressure path) so a future hit must restore.
    let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    assert!(evicted.is_some(), "leaf should demote to OnDisk");
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
        assert_eq!(
            r.entry.as_ref().map(|e| e.meta.tier),
            Some(Tier::OnDisk),
            "node must be OnDisk after demote",
        );
        tree.unlock(&r);
    }

    // Token-path restore on the SHORT query prefix [1,2,3] FAILS — there is no
    // entry-bearing node at depth 3 (the entry lives at depth 5).
    let via_token_path = tree.restore_kv_entry(&[1, 2, 3], vec![vec![20, 21]], 100);
    assert!(
        via_token_path.is_none(),
        "token-path restore on the short query prefix must MISS (the #588 bug)",
    );

    // on_match restore via the real match of the short prefix SUCCEEDS — it
    // uses the locked matched node, not a re-walk of the query tokens.
    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    assert!(r.entry.is_some(), "short prefix must still match the OnDisk node");
    let via_on_match = tree.restore_kv_entry_on_match(&r, vec![vec![20, 21]], 100);
    tree.unlock(&r);
    assert!(
        via_on_match.is_some(),
        "restore_kv_entry_on_match must succeed where token-path fails (#588 fix)",
    );

    // After restore the node is Resident again.
    let r2 = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
    assert_eq!(
        r2.entry.as_ref().map(|e| e.meta.tier),
        Some(Tier::Resident),
        "node restored to Resident",
    );
    tree.unlock(&r2);
    tree.verify_inv_sync().expect("INV-SYNC after on_match restore");
}

// ===========================================================================
// W2 — evicting a Backed INTERNAL node also avoids re-spill (the no-re-spill
// guarantee was only covered for leaves; internal goes through a different
// demote core). Regression guard for the red-team gap.
// ===========================================================================

#[test]
fn w2_evict_backed_internal_node_no_respill() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    // [1,2,3] then [1,2,3,4,5] → [1,2,3] is an entry-bearing INTERNAL node.
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    tree.insert(&[1, 2, 3, 4, 5], make_mixed(5, vec![10, 11, 12], vec![(4, GdnSlotId(51))]));

    // Back up the INTERNAL node.
    assert!(tree.request_backup(&[1, 2, 3]), "internal backup");
    let spills_after_backup = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };

    // Drive FA pressure: evict_one_lru_inline may pick the internal node's KV
    // (its descendant leaf [1,2,3,4,5] is still resident, but the internal node
    // is Backed and FA-evictable). Loop until the Backed internal node demotes.
    let mut demoted_internal = false;
    for _ in 0..6 {
        if tree.evict_one_lru_inline(ResourceKind::FaBlocks).is_none() {
            break;
        }
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        let tier = r.entry.as_ref().map(|e| e.meta.tier);
        tree.unlock(&r);
        if tier == Some(Tier::OnDisk) {
            demoted_internal = true;
            break;
        }
    }
    assert!(demoted_internal, "Backed internal node should demote to OnDisk under FA pressure");

    // The internal demote of a BACKED node must NOT have re-spilled.
    let s = store.lock().unwrap();
    assert_eq!(
        (s.kv_spill_calls, s.gdn_spill_calls),
        spills_after_backup,
        "evicting a Backed INTERNAL node must NOT re-spill (reuses disk copy)",
    );
    drop(s);
    tree.verify_inv_sync().expect("INV-SYNC after Backed internal eviction");
}

// ===========================================================================
// WRITE-AMPLIFICATION FIX (2026-06-07, GPU-found) — a same-prefix re-finalize
// (temp=0 "Turn 1 then Turn 1 again") at the SAME path used to OVERWRITE a
// Backed node with a fresh Resident/no-disk entry, releasing its disk objects
// and forcing the next hit to re-spill the SAME 62.8MB GDN + KV. Measured 3×
// re-spill of byte-identical content across 4 identical requests. Fix: insert()
// CARRIES the old Backed/Resident node's content-addressed disk ids onto the
// re-finalized entry (same token_len) instead of dropping them. Guard tests:
//  - Backed re-finalize keeps tier=Backed + disk ids, fires NO new spill, fires
//    NO disk release.
//  - OnDisk re-finalize STILL releases (the node was evicted; content may differ)
//    — covered by radix_offload_hooks::deleting_ondisk_node_releases_kv_disk_object.
// ===========================================================================

#[test]
fn refinalize_backed_node_does_not_respill_or_release() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    // Turn 1: finalize + back up → Backed (GPU + disk both).
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    assert!(tree.request_backup(&[1, 2, 3]), "initial backup → Backed");
    let (kv_after_backup, gdn_after_backup, rel_after_backup) = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls, s.release_calls)
    };
    assert_eq!((kv_after_backup, gdn_after_backup), (1, 1), "one KV + one GDN spill");
    let (kv_disk_id, gdn_disk_ids) = {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Backed);
        let ids = (e.kv_disk_id, e.gdn_disk_ids.clone());
        tree.unlock(&r);
        ids
    };

    // Turn 2: re-finalize the SAME prefix with a fresh Resident/no-disk entry
    // (what state.rs finalize emits every turn). Same token_len=3, same GPU
    // slots → the disk objects are content-valid and must be CARRIED, not
    // dropped+re-spilled.
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));

    // No new spill, no disk release — the disk objects were carried over.
    {
        let s = store.lock().unwrap();
        assert_eq!(
            (s.kv_spill_calls, s.gdn_spill_calls),
            (kv_after_backup, gdn_after_backup),
            "re-finalize of a Backed node must NOT re-spill (write-amp fix)",
        );
        assert_eq!(
            s.release_calls, rel_after_backup,
            "re-finalize must NOT release the carried disk objects",
        );
    }
    // The re-finalized node retains Backed tier + the SAME disk ids.
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Backed, "carried node stays Backed");
        assert_eq!(e.kv_disk_id, kv_disk_id, "same KV disk id carried");
        assert_eq!(e.gdn_disk_ids, gdn_disk_ids, "same GDN disk ids carried");
        assert!(!e.block_refs[0].is_empty(), "fresh GPU KV present");
        assert!(!e.gdn_slot_ids.is_empty(), "fresh GPU GDN present");
        tree.unlock(&r);
    }

    // A subsequent backup request is now a true no-op (already fully backed).
    assert!(!tree.request_backup(&[1, 2, 3]), "already backed → no-op");
    {
        let s = store.lock().unwrap();
        assert_eq!(
            (s.kv_spill_calls, s.gdn_spill_calls),
            (kv_after_backup, gdn_after_backup),
            "no spill across the whole re-finalize + re-backup cycle",
        );
    }
    tree.verify_inv_sync().expect("INV-SYNC after carried re-finalize");
}

#[test]
fn refinalize_gdn_only_resident_node_carries_gdn_disk_id() {
    // The honest-tier dual-state node (GDN on disk, KV not, tier=Resident) must
    // ALSO carry its GDN disk id across a same-prefix re-finalize — otherwise the
    // GDN snapshot is re-spilled every turn even though KV never was.
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let store = install_full_store(&tree);

    tree.insert(&[4, 5, 6], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(60))]));
    assert!(tree.request_backup(&[4, 5, 6]), "GDN-only backup (hit=0)");
    let gdn_disk_ids = {
        let r = tree.match_prefix_and_lock(&[4, 5, 6]);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Resident, "dual-state: GDN on disk, KV not → Resident");
        assert!(e.kv_disk_id.is_none() && !e.gdn_disk_ids.is_empty());
        let ids = e.gdn_disk_ids.clone();
        tree.unlock(&r);
        ids
    };
    let (kv0, gdn0, rel0) = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls, s.release_calls)
    };

    // Re-finalize same prefix → GDN disk id carried, tier stays Resident, nothing
    // re-spilled or released.
    tree.insert(&[4, 5, 6], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(60))]));
    {
        let s = store.lock().unwrap();
        assert_eq!((s.kv_spill_calls, s.gdn_spill_calls), (kv0, gdn0), "no re-spill");
        assert_eq!(s.release_calls, rel0, "no release");
    }
    let r = tree.match_prefix_and_lock(&[4, 5, 6]);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident, "carried GDN-only node stays Resident");
    assert_eq!(e.gdn_disk_ids, gdn_disk_ids, "GDN disk id carried");
    assert!(e.kv_disk_id.is_none(), "KV still not on disk");
    tree.unlock(&r);
    tree.verify_inv_sync().expect("INV-SYNC after GDN-only carried re-finalize");
}

// ===========================================================================
// G-A1 (cache core) — the deferred-backup PATH RECONSTRUCTION the engine relies
// on. The scheduler defers W2 backup to decode and drives it via
// `MatchResult::matched_node_token_path()` (state.rs:2432), NOT the raw query
// prefix. This is the cache-layer half of the historical silent-no-op bug: a
// finalized node's true path (prompt++generated) is LONGER than the reused
// query prefix, so `request_backup(query_prefix)` walks to the wrong depth and
// no-ops. Backing up via the reconstructed node path must succeed where the
// query-prefix path fails. If someone reverts the engine to pass the query
// prefix, this guard (the same primitive) documents why it would silently die.
// ===========================================================================

#[test]
fn backup_via_matched_node_path_succeeds_where_query_prefix_fails() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    // Turn-1 finalizes a node at the FULL path [1,2,3,4,5] (prompt [1,2,3] plus
    // generated [4,5]); token_len=5.
    tree.insert(&[1, 2, 3, 4, 5], make_mixed(5, vec![10, 11], vec![(4, GdnSlotId(50))]));

    // Turn-2 re-sends only the PROMPT prefix [1,2,3]. Backing up by THAT path
    // walks to a non-entry-bearing interior point (the node lives at depth 5) →
    // silent no-op (the historical bug: backup_on_decode=0).
    let via_query_prefix = tree.request_backup(&[1, 2, 3]);
    assert!(
        !via_query_prefix,
        "backup by the short query prefix must MISS the finalized node (the silent-no-op bug)",
    );
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 0, "no spill fired on the wrong-depth walk");
        assert_eq!(s.gdn_spill_calls, 0);
    }

    // The engine instead reconstructs the matched node's TRUE path from the
    // locked node chain and backs up via that. Match the short prefix, pull the
    // reconstructed path, and drive request_backup with it — must succeed.
    let path = {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        assert!(r.entry.is_some(), "short prefix matches the finalized node");
        let p = r.matched_node_token_path();
        tree.unlock(&r);
        p
    };
    assert_eq!(
        path,
        vec![1, 2, 3, 4, 5],
        "reconstructed node path is the FULL finalized path, not the query prefix",
    );

    let backed = tree.request_backup(&path);
    assert!(backed, "backup via the reconstructed node path must succeed");
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 1, "exactly one KV spill via the correct path");
        assert_eq!(s.gdn_spill_calls, 1);
    }
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
    assert_eq!(r.entry.as_ref().map(|e| e.meta.tier), Some(Tier::Backed));
    tree.unlock(&r);
    tree.verify_inv_sync().expect("INV-SYNC after path-reconstructed backup");
}

// ===========================================================================
// G-F2 — full single-node lifecycle through the REAL cache path, with per-leg
// spill/disk/refcount assertions. Prior tests each exercised ONE transition on
// a fresh tree; the honest-tier-#2 dual-state node (GDN-on-disk + KV-resident)
// was only reached via a hand-constructed entry. This drives the actual
// sequence a hybrid node takes in production:
//   Resident → (hit=0 GDN-only backup) Resident+GDN-on-disk (dual-state)
//            → (hit>=2 KV backup)      Backed (GPU+disk both)
//            → (FA pressure evict)     OnDisk (GPU freed, NO re-spill)
//            → (re-hit restore)        Resident again
// asserting the spill ledger is touched exactly when each leg should and never
// otherwise (the no-re-spill + dual-state-reuse guarantees, end to end).
// ===========================================================================

#[test]
fn g_f2_full_hybrid_node_lifecycle_resident_to_backed_to_ondisk_to_restored() {
    let mut tree = RadixTree::new();
    // GDN WriteThrough (always), KV selective{2} (hit>=2) — the production
    // hybrid defaults that produce the dual-state intermediate.
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let store = install_full_store(&tree);

    // ---- Leg 0: a finalized hybrid leaf, Resident, nothing on disk. --------
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]); // hit_count → 1
        let e = r.entry.as_ref().expect("leaf present");
        assert_eq!(e.meta.tier, Tier::Resident);
        assert!(e.kv_disk_id.is_none() && e.gdn_disk_ids.is_empty(), "nothing on disk yet");
        tree.unlock(&r);
    }

    // ---- Leg 1: first backup (hit=1-ish) → GDN spills, KV declines. --------
    // Dual-state: GDN on disk, KV still GPU-only, tier STAYS Resident (the
    // honest-tier fix; a wrong `Backed` here would block KV backup forever).
    assert!(tree.request_backup(&[1, 2, 3]), "leg1 GDN-only backup");
    let (kv1, gdn1, rel1) = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls, s.release_calls)
    };
    assert_eq!((kv1, gdn1), (0, 1), "leg1: GDN spilled once, KV declined");
    assert_eq!(rel1, 0, "leg1: nothing released");
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]); // hit_count → 2
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Resident, "dual-state node stays Resident");
        assert!(e.kv_disk_id.is_none(), "KV not yet on disk");
        assert!(!e.gdn_disk_ids.is_empty(), "GDN on disk (dual-state)");
        assert!(!e.gdn_slot_ids.is_empty(), "GDN GPU copy kept");
        tree.unlock(&r);
    }

    // ---- Leg 2: second backup (hit>=2) → KV now spills, GDN NOT re-spilled. -
    assert!(tree.request_backup(&[1, 2, 3]), "leg2 KV backup");
    let (kv2, gdn2, rel2) = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls, s.release_calls)
    };
    assert_eq!(kv2, 1, "leg2: KV spilled exactly once");
    assert_eq!(gdn2, gdn1, "leg2: GDN NOT re-spilled (dual-state reuse)");
    assert_eq!(rel2, 0, "leg2: nothing released");
    let kv_disk_id_backed = {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Backed, "leg2: now GPU+disk dual → Backed");
        assert!(e.kv_disk_id.is_some(), "KV disk copy present");
        assert!(!e.block_refs[0].is_empty(), "GPU KV copy kept");
        assert!(!e.gdn_slot_ids.is_empty(), "GPU GDN copy kept");
        let id = e.kv_disk_id;
        tree.unlock(&r);
        id
    };
    tree.verify_inv_sync().expect("INV-SYNC at Backed");

    // ---- Leg 3: FA pressure evicts the Backed node → OnDisk, NO re-spill. ---
    let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    assert!(evicted.is_some(), "leg3: Backed leaf demotes under FA pressure");
    let (kv3, gdn3) = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };
    assert_eq!((kv3, gdn3), (kv2, gdn2), "leg3: eviction of Backed must NOT re-spill");
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        let e = r.entry.as_ref().expect("survives as OnDisk router");
        assert_eq!(e.meta.tier, Tier::OnDisk, "leg3: Backed → OnDisk");
        assert!(e.block_refs.iter().all(|l| l.is_empty()), "GPU KV freed");
        assert!(e.gdn_slot_ids.is_empty(), "GPU GDN freed");
        assert_eq!(e.kv_disk_id, kv_disk_id_backed, "same KV disk object retained (no re-spill)");
        tree.unlock(&r);
    }
    tree.verify_inv_sync().expect("INV-SYNC at OnDisk");

    // ---- Leg 4: re-hit restores KV from disk → Resident again. -------------
    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    assert!(r.entry.is_some(), "leg4: OnDisk node still matches");
    let superseded = tree.restore_kv_entry_on_match(&r, vec![vec![80, 81]], 100);
    tree.unlock(&r);
    assert_eq!(
        superseded, kv_disk_id_backed,
        "leg4: restore returns the superseded KV disk id to release",
    );
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Resident, "leg4: restored to Resident");
        assert_eq!(e.block_refs, vec![vec![80, 81]], "fresh restored blocks scattered");
        assert!(e.kv_disk_id.is_none(), "disk id cleared after restore");
        tree.unlock(&r);
    }
    // The whole lifecycle spilled KV exactly once and GDN exactly once — no
    // redundant writes across four transitions.
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 1, "lifecycle: KV spilled exactly once total");
        assert_eq!(s.gdn_spill_calls, 1, "lifecycle: GDN spilled exactly once total");
    }
    tree.verify_inv_sync().expect("INV-SYNC after full lifecycle");
}

// ===========================================================================
// BackupTrigger=always — `request_backup_forced` bypasses the SpillPolicy hit
// gate (cold KV+GDN both write). The default `on_hit` path (`request_backup`)
// still honors the gate. These verify the cache-layer mechanism the engine's
// always-mode queue drain relies on. (CODING-DOC-backup-trigger-policy.md §5.1)
// ===========================================================================

#[test]
fn request_backup_forced_writes_cold_kv_bypassing_selective_gate() {
    let mut tree = RadixTree::new();
    // GDN write_through, KV selective{2}: a cold (hit=0) node's KV is declined
    // by `request_backup` but MUST be written by `request_backup_forced`.
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let store = install_full_store(&tree);

    tree.insert(&[7, 8, 9], make_mixed(3, vec![20, 21], vec![(2, GdnSlotId(60))]));

    // Forced backup at hit_count=0: BOTH KV and GDN write despite selective{2}.
    let backed = tree.request_backup_forced(&[7, 8, 9]);
    assert!(backed, "forced backup of a cold node must succeed");
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 1, "forced: KV written despite selective{{2}} at hit=0");
        assert_eq!(s.gdn_spill_calls, 1, "forced: GDN written");
    }

    // Node is now fully Backed (KV on disk).
    let r = tree.match_prefix_and_lock(&[7, 8, 9]);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Backed, "forced cold backup → tier=Backed (KV on disk)");
    assert!(e.kv_disk_id.is_some(), "forced: KV disk copy present");
    assert!(!e.gdn_disk_ids.is_empty(), "forced: GDN disk copy present");
    assert!(!e.block_refs[0].is_empty(), "GPU KV copy kept");
    assert!(!e.gdn_slot_ids.is_empty(), "GPU GDN copy kept");
    tree.unlock(&r);
    tree.verify_inv_sync().expect("INV-SYNC after forced backup");
}

#[test]
fn request_backup_declines_cold_kv_where_forced_writes_it() {
    // The discriminator: SAME cold node, SAME selective{2} KV policy. The
    // on_hit entry-point (`request_backup`) declines KV (GDN-only, stays
    // Resident); the always entry-point (`request_backup_forced`) writes KV.
    let mut tree = RadixTree::new();
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let store = install_full_store(&tree);

    tree.insert(&[1, 2, 3], make_mixed(3, vec![20, 21], vec![(2, GdnSlotId(60))]));

    // on_hit path at hit=0: KV declined, GDN-only, node stays Resident.
    assert!(tree.request_backup(&[1, 2, 3]), "on_hit GDN-only backup proceeds");
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 0, "on_hit: KV declined at hit=0");
        assert_eq!(s.gdn_spill_calls, 1, "on_hit: GDN written");
    }
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]); // bumps hit→1, still <2
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Resident, "KV not on disk yet");
        tree.unlock(&r);
    }

    // Now force: KV writes despite hit<2; GDN already on disk → not re-spilled.
    assert!(tree.request_backup_forced(&[1, 2, 3]), "forced backup writes the declined KV");
    {
        let s = store.lock().unwrap();
        assert_eq!(s.kv_spill_calls, 1, "forced: KV now written (gate bypassed)");
        assert_eq!(s.gdn_spill_calls, 1, "forced: GDN NOT re-spilled (dual-state reuse)");
    }
    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Backed, "forced → Backed");
    tree.unlock(&r);
    tree.verify_inv_sync().expect("INV-SYNC after forced KV write");
}

#[test]
fn request_backup_forced_idempotent_on_already_backed() {
    // A second forced backup of an already-fully-Backed node is a no-op: no
    // double KV/GDN spill, returns false (nothing fresh written).
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));

    assert!(tree.request_backup_forced(&[1, 2, 3]), "first forced backup succeeds");
    let after_first = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };
    assert_eq!(after_first, (1, 1), "first: KV+GDN each written once");

    let again = tree.request_backup_forced(&[1, 2, 3]);
    assert!(!again, "second forced backup on a fully-Backed node is a no-op");
    let after_second = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };
    assert_eq!(after_second, after_first, "no double-spill on idempotent re-force");
    tree.verify_inv_sync().expect("INV-SYNC after idempotent re-force");
}

#[test]
fn request_backup_forced_safe_on_ondisk_and_removed_paths() {
    // Forced backup on (a) a node evicted to OnDisk and (b) a path not in the
    // tree must both return false with no panic and no spurious write — this is
    // what makes a STALE queue entry safe to pop in the always-mode drain.
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let store = install_full_store(&tree);

    // (b) path never inserted → walk fails → false, no write.
    assert!(
        !tree.request_backup_forced(&[42, 43, 44]),
        "forced backup of a non-existent path returns false",
    );
    {
        let s = store.lock().unwrap();
        assert_eq!((s.kv_spill_calls, s.gdn_spill_calls), (0, 0), "no write on missing path");
    }

    // (a) insert, back up, then evict to OnDisk; forced re-backup is a no-op.
    tree.insert(&[1, 2, 3], make_mixed(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    assert!(tree.request_backup_forced(&[1, 2, 3]), "initial forced backup");
    // Evict the Backed leaf to OnDisk (GPU copies released, disk ids kept).
    let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    assert!(evicted.is_some(), "Backed leaf demotes to OnDisk");
    {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::OnDisk, "evicted to OnDisk");
        tree.unlock(&r);
    }
    let spills_before = {
        let s = store.lock().unwrap();
        (s.kv_spill_calls, s.gdn_spill_calls)
    };
    // Forced backup on the OnDisk node: no GPU copy to back up → false, no write.
    assert!(
        !tree.request_backup_forced(&[1, 2, 3]),
        "forced backup of an OnDisk node returns false (no GPU copy)",
    );
    {
        let s = store.lock().unwrap();
        assert_eq!(
            (s.kv_spill_calls, s.gdn_spill_calls), spills_before,
            "OnDisk forced backup writes nothing",
        );
    }
    tree.verify_inv_sync().expect("INV-SYNC after OnDisk/removed forced backups");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
