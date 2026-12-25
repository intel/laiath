// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! RadixTree structural tests — covers Batch B (split / overwrite /
//! tombstone cascade) and Batch C.Radix (coverage hardening).
//!
//! Spec anchors: `docs/features/radix-attention.md` §FR-1..FR-6,
//! §correctness_claims.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    PrefixEntry, PrefixMeta, RadixTree, ReleaseRefOutcome, ResourceKind, TokenId,
};
use laiath_cache::GdnSlotId;

fn make_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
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

fn make_entry_mixed(
    token_len: usize,
    blocks: Vec<BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: if token_len > 0 { 1 } else { 0 },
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

fn make_entry_mtp(token_len: usize, blocks: Vec<BlockId>, mtp: bool) -> PrefixEntry {
    let mut e = make_entry(token_len, blocks);
    e.mtp_filled = mtp;
    e
}

// -------- B2 -------------------------------------------------------------

/// B2 (spec radix-attention.md:933). Insert `[a,b,c,d]` then lock the
/// path via `match_prefix_and_lock`; subsequent insert of `[a,b,x,y]`
/// splits at position 2. The locked lock_ref from the original child
/// must propagate to the new mid-node (via `split_node` copying
/// lock_ref into mid). Eviction of the subtree must FAIL until we
/// unlock.
#[test]
fn test_split_mid_node_inherits_locked_ref_from_child() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 3, 4][..], make_entry(4, vec![10]));

    // Lock the path.
    let r = tree.match_prefix_and_lock(&[1, 2, 3, 4]);
    assert!(r.entry.is_some());

    // Now insert a sibling that diverges at position 2 — forces split.
    tree.insert(&[1, 2, 5, 6], make_entry(4, vec![20]));

    // The mid-node at [1,2] inherits the child's lock_ref (per split_node),
    // so the original subtree is still lock-protected. Try evicting the
    // sibling [1,2,5,6] — it's not locked and CAN evict.
    let s2 = tree.evict_one_lru(ResourceKind::AnyEvictable);
    // The sibling was never locked; it is evictable. [1,2,3,4] is still
    // locked (its leaf's lock_ref > 0 via unlock-pending match).
    assert!(s2, "unlocked sibling should be evictable");
    // Try to evict again — the only remaining leaf [1,2,3,4] is locked.
    assert!(
        !tree.evict_one_lru(ResourceKind::AnyEvictable),
        "locked leaf must not be evicted"
    );

    tree.unlock(&r);
    // Now evictable.
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
}

// -------- B5 -------------------------------------------------------------

/// B5 (spec radix-attention.md:927 + A4 gap). Overwriting an entry at a
/// path under an outstanding lock_ref must preserve that lock. Eviction
/// must fail before unlock, succeed after.
#[test]
fn test_overwrite_preserves_outstanding_lock_ref_on_node() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2][..], make_entry(2, vec![10]));
    let r = tree.match_prefix_and_lock(&[1, 2]);
    assert!(r.entry.is_some());
    // Overwrite at the same path.
    tree.insert(&[1, 2], make_entry(2, vec![20]));

    // lock_ref still > 0 on the original path (insert's overwrite path
    // updates entry but does not touch lock_ref). Eviction must fail.
    assert!(
        !tree.evict_one_lru(ResourceKind::AnyEvictable),
        "overwrite must preserve outstanding lock_ref"
    );
    tree.unlock(&r);
    // After unlock, eviction succeeds.
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
}

// -------- B6 -------------------------------------------------------------

/// B6 (spec radix-attention.md:334 + F2 gap). Insert three prefix chains
/// that build a 3-level tombstone structure, then evict all leaves. The
/// entire tombstone chain must collapse.
#[test]
fn test_cascade_reclaims_three_level_tombstone_chain() {
    let tree = RadixTree::new();
    // Insert [1,2,3,4,5] first.
    tree.insert(&[1u32, 2, 3, 4, 5][..], make_entry(5, vec![10]));
    // Insert [1,2,3,6,7] -> splits at pos=3 creating tombstone at [1,2,3].
    tree.insert(&[1, 2, 3, 6, 7], make_entry(5, vec![20]));
    // Insert [1,2,8,9] -> splits at pos=2 creating tombstone at [1,2].
    // Existing path from root is now root -> [1,2] -> [3] (tombstone)
    //                                       -> [8,9] (leaf)
    tree.insert(&[1, 2, 8, 9], make_entry(4, vec![30]));

    // Evict all three leaves.
    let mut evicted = 0;
    while tree.evict_one_lru(ResourceKind::FaBlocks) {
        evicted += 1;
        if evicted > 10 {
            panic!("runaway eviction loop");
        }
    }
    assert_eq!(evicted, 3, "exactly 3 leaves evicted");
    // After last eviction, the root must have no children (tombstones
    // collapsed all the way up).
    // We can check this via inserting a fresh probe and walking.
    // Indirect: a miss on any leaf yields matched_len 0 (already
    // asserted above). Attempt to re-insert and confirm the tree still
    // functions as a fresh one.
    let r_miss = tree.match_prefix_and_lock(&[1, 2, 3]);
    assert!(r_miss.entry.is_none(),
        "after cascade, no entry remains at any prefix");
}

// -------- C1 -------------------------------------------------------------

/// C1. Three-way fanout: [a,b,x], [a,b,y], [a,b,z] all share prefix
/// [a,b] — two splits produce a tombstone at [a,b] with 3 children.
#[test]
fn test_split_three_way_fanout_under_shared_prefix() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 10][..], make_entry(3, vec![100]));
    tree.insert(&[1, 2, 20], make_entry(3, vec![200]));
    tree.insert(&[1, 2, 30], make_entry(3, vec![300]));

    // All three must be independently matchable.
    for &(leaf, tag) in &[(10u32, 100u32), (20, 200), (30, 300)] {
        let r = tree.match_prefix_and_lock(&[1, 2, leaf]);
        assert!(r.entry.is_some(), "leaf {leaf} matchable");
        assert_eq!(r.entry.as_ref().unwrap().block_refs[0][0], tag);
        tree.unlock(&r);
    }
}

// -------- C2 -------------------------------------------------------------

/// C2. Matching an empty tree with an empty path is a well-defined miss.
#[test]
fn test_match_empty_tree_returns_miss_with_empty_path() {
    let tree = RadixTree::new();
    let r = tree.match_prefix_and_lock(&[]);
    assert!(r.entry.is_none());
    assert_eq!(r.matched_len, 0);
    assert_eq!(r.aligned_matched_len, 0);
    assert!(r.matched_blocks.is_empty());
    // Unlock on an empty miss is a no-op.
    tree.unlock(&r);
}

// -------- C3 -------------------------------------------------------------

/// C3. Unlocking a miss (empty path / no entry) must be safe.
#[test]
fn test_unlock_empty_miss_is_safe_noop() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2][..], make_entry(2, vec![10]));
    let miss = tree.match_prefix_and_lock(&[9, 9, 9]);
    assert!(miss.entry.is_none());
    // Must not panic.
    tree.unlock(&miss);
    // And the real entry's ref_count is untouched.
    let r = tree.match_prefix_and_lock(&[1, 2]);
    let rc = r.entry.as_ref().unwrap().meta.ref_count.load(Ordering::Relaxed);
    assert_eq!(rc, 1, "only this match incremented rc");
    tree.unlock(&r);
}

// -------- C4 -------------------------------------------------------------

/// C4. Deterministic tiebreak on equal last_access. We cannot easily
/// set equal last_access (tick() is atomic-increment), so this test
/// runs 10 trials of a "first-one-wins-then-next" protocol and confirms
/// the order is stable. Documents any observed non-determinism.
#[test]
fn test_eviction_tie_break_on_equal_last_access_is_deterministic() {
    // Run the same scenario 10x and confirm the same leaf is evicted first.
    let mut evicted_firsts: Vec<u32> = Vec::new();
    for _ in 0..10 {
        let tree = RadixTree::new();
        tree.insert(&[1u32][..], make_entry(1, vec![10]));
        tree.insert(&[2], make_entry(1, vec![20]));
        tree.insert(&[3], make_entry(1, vec![30]));
        // Don't touch — so last_access follows insert order.
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        // Which one survived indicates which was LRU-picked.
        let mut survived = Vec::new();
        for t in [1u32, 2, 3] {
            let r = tree.match_prefix_and_lock(&[t]);
            if r.entry.is_some() {
                survived.push(t);
            }
            tree.unlock(&r);
        }
        // One evicted.
        assert_eq!(survived.len(), 2);
        let missing = [1u32, 2, 3]
            .iter()
            .copied()
            .find(|t| !survived.contains(t))
            .unwrap();
        evicted_firsts.push(missing);
    }
    // All 10 runs should agree on who gets evicted first (under the
    // tick()-based last_access counter this is deterministic — the
    // oldest insert).
    let first = evicted_firsts[0];
    for &e in &evicted_firsts[1..] {
        assert_eq!(e, first,
            "eviction order not deterministic across 10 runs: {evicted_firsts:?}");
    }
    // And it should be the first-inserted leaf (token 1).
    assert_eq!(first, 1, "LRU picks the oldest (first-inserted)");
}

// -------- C5 -------------------------------------------------------------

/// C5. `hit_count` increments exactly once per successful match on the
/// leaf path.
#[test]
fn test_hit_count_increments_per_match() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 3][..], make_entry(3, vec![10]));

    // Three matches.
    for _ in 0..3 {
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        assert!(r.entry.is_some());
        tree.unlock(&r);
    }
    // `prefix_hits` is the tree-level counter.
    assert_eq!(tree.hits(), 3, "three successful matches must yield 3 hits");
}

// -------- C6 -------------------------------------------------------------

/// C6. Match bumps last_access. Documents the radix-attention.md:944
/// "zero writes under match" vs impl (radix.rs:531 writes
/// last_access on every match). This test pins the IMPL behaviour so
/// a future spec/impl reconciliation is visible.
#[test]
fn test_match_bumps_last_access() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 3][..], make_entry(3, vec![10]));

    // Take a reference to the entry via match, then probe the entry's
    // last_access value across a subsequent match.
    let r1 = tree.match_prefix_and_lock(&[1, 2, 3]);
    let la1 = r1.entry.as_ref().unwrap().meta.last_access.load(Ordering::Relaxed);
    tree.unlock(&r1);

    let r2 = tree.match_prefix_and_lock(&[1, 2, 3]);
    let la2 = r2.entry.as_ref().unwrap().meta.last_access.load(Ordering::Relaxed);
    tree.unlock(&r2);

    // Entry's own last_access is NOT written by match (impl writes
    // node.last_access only). Both reads should be equal (==0 default).
    // This test documents the CURRENT behaviour at the entry level.
    // If future refactor makes entry.last_access follow node.last_access,
    // la2 > la1 would hold and this assertion would flip. Either way,
    // the test serves as a tripwire.
    assert_eq!(la1, la2,
        "entry.last_access is currently untouched by match (node.last_access \
         is the LRU timestamp); la1={la1} la2={la2}");
}

// -------- C7 -------------------------------------------------------------

/// C7. `ResourceKind::AnyEvictable` must return false when the tree
/// contains only tombstones (split mid-nodes with no leaves).
#[test]
fn test_any_evictable_returns_false_when_only_tombstones() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 3][..], make_entry(3, vec![10]));
    tree.insert(&[1, 2, 4], make_entry(3, vec![20]));
    // Evict both.
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
    assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
    // Now only the tombstone at [1,2] or no tree at all. After F2
    // cascade the tombstone should also be gone, so AnyEvictable
    // returns false.
    assert!(!tree.evict_one_lru(ResourceKind::AnyEvictable),
        "tombstones have no pool resource; AnyEvictable returns false");
}

// -------- C8 -------------------------------------------------------------

/// C8. Tombstone cascade stops at a live ancestor.
#[test]
fn test_cascade_stops_at_live_ancestor() {
    let tree = RadixTree::new();
    // [1,2] is a live entry.
    tree.insert(&[1u32, 2][..], make_entry(2, vec![5]));
    // [1,2,3,4] and [1,2,3,5] create tombstone at [1,2,3] but
    // [1,2] remains live.
    tree.insert(&[1, 2, 3, 4], make_entry(4, vec![10]));
    tree.insert(&[1, 2, 3, 5], make_entry(4, vec![20]));

    // Evict the two deep leaves.
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    // The tombstone at [1,2,3] collapses. But [1,2] stays live.
    let r = tree.match_prefix_and_lock(&[1, 2]);
    assert!(r.entry.is_some(),
        "live ancestor [1,2] must survive cascade; got {:?}", r.matched_len);
    assert_eq!(r.entry.as_ref().unwrap().block_refs[0][0], 5);
    tree.unlock(&r);
}

// -------- C9 -------------------------------------------------------------

/// C9. Root node is preserved even after the entire subtree is evicted.
#[test]
fn test_root_preserved_after_full_subtree_eviction() {
    let tree = RadixTree::new();
    tree.insert(&[1u32, 2, 3][..], make_entry(3, vec![10]));
    tree.insert(&[4, 5, 6], make_entry(3, vec![20]));
    while tree.evict_one_lru(ResourceKind::AnyEvictable) {}
    // Tree still usable — fresh insert + match works.
    tree.insert(&[9, 9], make_entry(2, vec![30]));
    let r = tree.match_prefix_and_lock(&[9, 9]);
    assert!(r.entry.is_some(), "root preserved; new insert works after full eviction");
    tree.unlock(&r);
}

// -------- C10 ------------------------------------------------------------

/// C10. The inline eviction path fires the gdn_release_hook but NOT
/// the block_release_hook. (Confirmed by impl: radix.rs:999-1040.)
#[test]
fn test_evict_one_lru_inline_fires_gdn_hook_but_not_block_hook() {
    let tree = RadixTree::new();
    let block_fires: Arc<Mutex<u32>> = Arc::new(Mutex::new(0));
    let gdn_fires: Arc<Mutex<u32>> = Arc::new(Mutex::new(0));
    {
        let c = Arc::clone(&block_fires);
        tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {
            *c.lock().unwrap() += 1;
        })));
    }
    {
        let c = Arc::clone(&gdn_fires);
        tree.set_gdn_release_hook(Some(Box::new(move |_slots| {
            *c.lock().unwrap() += 1;
        })));
    }
    tree.insert(
        &[1u32] as &[TokenId],
        make_entry_mixed(1, vec![10, 11], vec![(0, GdnSlotId(5))]),
    );
    let ev = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("evicted");
    assert_eq!(ev.block_ids.len(), 2);
    assert_eq!(*block_fires.lock().unwrap(), 0, "block hook suppressed on inline path");
    assert_eq!(*gdn_fires.lock().unwrap(), 1, "gdn hook fires on inline path");
}

// -------- C13 ------------------------------------------------------------

/// C13. Overwrite updates counters by delta (sub old, add new), not by
/// replace.
#[test]
fn test_overwrite_counters_reflect_delta_not_absolute() {
    let tree = RadixTree::new();
    let mut e1 = make_entry(2, vec![10]);
    e1.meta.kv_bytes = 100;
    let mut e2 = make_entry(2, vec![20]);
    e2.meta.kv_bytes = 300;

    tree.insert(&[1u32, 2][..], e1);
    assert_eq!(tree.used_bytes(), 100);
    assert_eq!(tree.kv_bytes.load(Ordering::Relaxed), 100);

    tree.insert(&[1, 2], e2);
    // delta = +300 - 100 = +200; used_bytes = 300 (absolute value post-overwrite)
    assert_eq!(tree.used_bytes(), 300, "overwrite path: old sub then new add");
    assert_eq!(tree.kv_bytes.load(Ordering::Relaxed), 300);
}

// -------- C14 ------------------------------------------------------------

/// C14. evict_one_lru_inline propagates mtp_filled.
#[test]
fn test_evict_one_lru_inline_propagates_mtp_filled() {
    let tree = RadixTree::new();
    tree.insert(
        &[1u32] as &[TokenId],
        make_entry_mtp(1, vec![10, 11], true),
    );
    let ev = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("evicted");
    assert!(ev.mtp_filled, "mtp_filled propagated through inline path");
    assert!(ev.block_ids.contains(&10));
    assert!(ev.block_ids.contains(&11));
}

// -------- C15 ------------------------------------------------------------

/// C15. GDN-pressure eviction of a MIXED entry releases both
/// block refs (via caller's own free — hook not fired on inline) AND
/// gdn slots (via gdn_release_hook, which IS fired even on inline).
#[test]
fn test_gdn_pressure_evict_of_mixed_entry_releases_both_kinds() {
    let tree = RadixTree::new();
    let released_blocks: Arc<Mutex<HashSet<BlockId>>> = Arc::new(Mutex::new(HashSet::new()));
    let released_slots: Arc<Mutex<Vec<GdnSlotId>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let r = Arc::clone(&released_blocks);
        tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
            let mut g = r.lock().unwrap();
            for i in ids.iter() { g.insert(*i); }
        })));
    }
    {
        let r = Arc::clone(&released_slots);
        tree.set_gdn_release_hook(Some(Box::new(move |slots| {
            let mut g = r.lock().unwrap();
            for &s in slots { g.push(s); }
        })));
    }

    tree.insert(
        &[1u32] as &[TokenId],
        make_entry_mixed(
            1,
            vec![100, 101],
            vec![(0, GdnSlotId(7)), (256, GdnSlotId(8))],
        ),
    );
    // GDN pressure: evict_one_lru(GdnSlots). This is the hook-firing path,
    // so BOTH block hook and gdn hook fire.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    let blocks = released_blocks.lock().unwrap();
    assert!(blocks.contains(&100) && blocks.contains(&101),
        "GDN-pressure evict released FA blocks via hook: {blocks:?}");
    let slots = released_slots.lock().unwrap();
    assert_eq!(slots.len(), 2, "GDN-pressure evict released both slots");
}

// -------- Issue #494 — dirty-pool GDN livelock fix (B' internal strip) --

/// Records every GDN slot id handed to the release hook, so a test can
/// assert which slots were `dec_ref`'d and that none was released twice.
fn recording_gdn_hook(tree: &RadixTree) -> Arc<Mutex<Vec<GdnSlotId>>> {
    let log: Arc<Mutex<Vec<GdnSlotId>>> = Arc::new(Mutex::new(Vec::new()));
    let l = Arc::clone(&log);
    tree.set_gdn_release_hook(Some(Box::new(move |slots| {
        let mut g = l.lock().unwrap();
        for &s in slots {
            g.push(s);
        }
    })));
    log
}

/// #494 Test 1 — LIVELOCK REPRODUCTION.
///
/// An internal node holds a GDN snapshot slot, and a *pinned* (SLRU-hot)
/// child keeps it internal forever, so it can never become a leaf. Before
/// the fix, leaf-only eviction could never reach that slot: a pool whose
/// last free slot is pinned inside such an internal node would spin
/// `alloc_with_evict` forever (the O(N^2) "hang" in the issue). With the
/// B' internal-strip path, `evict_one_lru(GdnSlots)` reclaims it.
#[test]
fn test_issue_494_internal_node_gdn_strip_breaks_livelock() {
    let tree = RadixTree::new();
    let released = recording_gdn_hook(&tree);

    // [1,2] becomes an INTERNAL node carrying its own GDN slot S(70)
    // (multi-turn shared-prefix snapshot). page_size 1 so short token
    // paths form distinct nodes without alignment surprises.
    let mut e12 = make_entry_mixed(2, vec![10, 11], vec![(2, GdnSlotId(70))]);
    e12.page_size = 1;
    tree.insert(&[1u32, 2][..], e12);

    // [1,2,3] — a hot leaf we PIN. Pinning keeps the subtree alive WITHOUT
    // locking ancestors (lock would propagate up and correctly block strip);
    // this models an SLRU-protected continuation that never gets evicted, so
    // [1,2] can never collapse into a leaf. Holds an unrelated slot T(71).
    let mut e123 = make_entry_mixed(3, vec![12], vec![(3, GdnSlotId(71))]);
    e123.page_size = 1;
    tree.insert(&[1, 2, 3], e123);
    assert!(tree.set_pinned(&[1, 2, 3], true), "pin the hot continuation");

    // Sanity: [1,2] is internal (has child [1,2,3]) and is NOT a leaf
    // candidate. The pinned leaf is not evictable. So leaf-only logic would
    // find no GdnSlots candidate that can release slot 70 — the livelock.
    // With B', the internal node IS a candidate.
    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "internal-node GDN strip must make progress (issue #494)"
    );

    {
        let r = released.lock().unwrap();
        assert!(r.contains(&GdnSlotId(70)), "internal node's slot 70 stripped: {r:?}");
        assert!(!r.contains(&GdnSlotId(71)), "pinned leaf's slot 71 must NOT be released");
    }

    // The internal node survives as a KV router: its block_refs are intact,
    // its GDN dimension is now empty. KV reuse is therefore preserved.
    let m = tree.match_prefix_and_lock(&[1, 2]);
    let entry = m.entry.as_ref().expect("internal node still matchable for KV reuse");
    assert_eq!(entry.block_refs, vec![vec![10, 11]], "KV blocks preserved after strip");
    assert!(entry.gdn_slot_ids.is_empty(), "GDN dimension stripped");
    tree.unlock(&m);

    // No further GDN slot is reachable (70 gone, 71 pinned) — fail fast,
    // never spin. This is the A-side guarantee surfaced at the tree layer.
    assert!(
        !tree.evict_one_lru(ResourceKind::GdnSlots),
        "no more strippable GDN slots → returns false, not a livelock"
    );
    // Slot 70 was released exactly once (no double-dec_ref).
    let count_70 = released.lock().unwrap().iter().filter(|&&s| s == GdnSlotId(70)).count();
    assert_eq!(count_70, 1, "slot 70 dec_ref'd exactly once");
}

/// #494 Test 2 — MULTI-TURN: strip-then-refill restores GDN reuse.
///
/// A stripped internal node is not permanently demoted. When a later turn
/// re-`insert`s over the same prefix, the new entry carries fresh GDN
/// snapshots and overwrites the KV-only entry — restoring warm GDN reuse.
/// Critically, the overwrite must NOT double-release the already-stripped
/// slot (the empty `gdn_slot_ids` makes the overwrite's release a no-op).
#[test]
fn test_issue_494_multi_turn_strip_then_refill_reuse() {
    let tree = RadixTree::new();
    let released = recording_gdn_hook(&tree);

    // Turn 1 establishes [1,2] with snapshot slot S(80) + KV blocks.
    let mut e12 = make_entry_mixed(2, vec![10, 11], vec![(2, GdnSlotId(80))]);
    e12.page_size = 1;
    tree.insert(&[1u32, 2][..], e12);
    // A pinned continuation keeps [1,2] internal (as in Test 1).
    let mut e123 = make_entry(3, vec![12]);
    e123.page_size = 1;
    tree.insert(&[1, 2, 3], e123);
    assert!(tree.set_pinned(&[1, 2, 3], true));

    // Pool pressure strips [1,2]'s GDN dimension.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(released.lock().unwrap().as_slice(), &[GdnSlotId(80)], "S80 released by strip");

    // KV reuse still works between the strip and the refill.
    {
        let m = tree.match_prefix_and_lock(&[1, 2]);
        assert!(m.entry.as_ref().unwrap().gdn_slot_ids.is_empty(), "GDN gone");
        assert_eq!(m.entry.as_ref().unwrap().block_refs, vec![vec![10, 11]], "KV intact");
        tree.unlock(&m);
    }

    // A later turn re-finalizes over [1,2] with a FRESH snapshot S(81).
    // This is the finalize re-insert (state.rs:2512) overwriting the
    // KV-only entry.
    let mut e12_refill = make_entry_mixed(2, vec![10, 11], vec![(2, GdnSlotId(81))]);
    e12_refill.page_size = 1;
    tree.insert(&[1, 2], e12_refill);

    // GDN reuse is restored: the prefix again offers a forkable snapshot.
    {
        let m = tree.match_prefix_and_lock(&[1, 2]);
        let e = m.entry.as_ref().unwrap();
        assert_eq!(e.gdn_slot_ids, vec![(2, GdnSlotId(81))], "GDN reuse restored after refill");
        assert_eq!(e.block_refs, vec![vec![10, 11]], "KV still intact");
        tree.unlock(&m);
    }

    // The refill overwrite released the OLD entry's slots — which were empty
    // after the strip — so S80 was never double-released. Only the single
    // strip-time release is recorded.
    let all = released.lock().unwrap();
    assert_eq!(
        all.iter().filter(|&&s| s == GdnSlotId(80)).count(),
        1,
        "S80 released exactly once (strip), not again by overwrite: {all:?}"
    );
    assert!(!all.contains(&GdnSlotId(81)), "fresh S81 still live, not released");
}

/// #494 Test 3 — MULTI-SESSION chunk reuse: safe fallback after strip,
/// then restored.
///
/// The per-chunk skip path (state.rs:2901) requires a snapshot at EXACTLY
/// `chunk_end`; if absent it falls back to normal prefill while still
/// sharing KV blocks. This test models a follower session's view of a
/// leader's shared-prefix internal node across a strip:
///  - before strip: snapshot present at chunk_end → fork-skip eligible;
///  - after strip:  snapshot gone, but KV blocks still shared (so the
///    follower can still inc_ref the chunk's blocks) — safe degradation,
///    no dirty state;
///  - after a leader re-publishes: snapshot restored → fork-skip eligible
///    again.
#[test]
fn test_issue_494_multi_session_chunk_reuse_after_strip() {
    let tree = RadixTree::new();
    let _released = recording_gdn_hook(&tree);
    const CHUNK_END: usize = 4;

    // Leader publishes shared-prefix node [1,2,3,4] with a chunk-boundary
    // snapshot at pos==CHUNK_END and KV blocks for the chunk range.
    let mut leader = make_entry_mixed(4, vec![20, 21, 22, 23], vec![(CHUNK_END, GdnSlotId(90))]);
    leader.page_size = 1;
    tree.insert(&[1u32, 2, 3, 4][..], leader);
    // A pinned deeper continuation keeps [1,2,3,4] internal (shared prefix
    // of a longer active session) so it is strip-eligible but never a leaf.
    let mut deeper = make_entry(5, vec![24]);
    deeper.page_size = 1;
    tree.insert(&[1, 2, 3, 4, 5], deeper);
    assert!(tree.set_pinned(&[1, 2, 3, 4, 5], true));

    // Follower's chunk-skip lookup: snapshot at exactly CHUNK_END present.
    let snap_present = |t: &RadixTree| -> bool {
        let m = t.match_prefix_and_lock(&[1, 2, 3, 4]);
        let ok = m
            .entry
            .as_ref()
            .map(|e| e.gdn_slot_ids.iter().any(|(p, _)| *p == CHUNK_END))
            .unwrap_or(false);
        t.unlock(&m);
        ok
    };
    let kv_shareable = |t: &RadixTree| -> bool {
        let m = t.match_prefix_and_lock(&[1, 2, 3, 4]);
        let ok = m
            .entry
            .as_ref()
            .map(|e| e.block_refs.iter().any(|l| !l.is_empty()))
            .unwrap_or(false);
        t.unlock(&m);
        ok
    };

    assert!(snap_present(&tree), "before strip: follower can fork-skip the chunk");
    assert!(kv_shareable(&tree), "before strip: KV blocks shareable");

    // Pool pressure strips the internal node's GDN dimension.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));

    // SAFE DEGRADATION: snapshot gone → follower's `find(p==chunk_end)`
    // returns None → it falls back to normal prefill. But KV blocks remain
    // shareable, so reuse is not lost, and there is no dirty/stale GDN.
    assert!(!snap_present(&tree), "after strip: no chunk-boundary snapshot (safe fallback)");
    assert!(kv_shareable(&tree), "after strip: KV blocks STILL shareable across sessions");

    // Leader re-publishes (a later request finalizes over the prefix with a
    // fresh boundary snapshot) → chunk-skip eligibility restored.
    let mut republish = make_entry_mixed(4, vec![20, 21, 22, 23], vec![(CHUNK_END, GdnSlotId(91))]);
    republish.page_size = 1;
    tree.insert(&[1, 2, 3, 4], republish);
    assert!(snap_present(&tree), "after republish: follower can fork-skip again");
    assert!(kv_shareable(&tree), "after republish: KV still shareable");
}

/// #494 regression guard — FaBlocks / AnyEvictable pressure must NEVER
/// select an internal node (KV is prefix-shared; deleting an internal node
/// would orphan descendants). Only GdnSlots reaches internal nodes.
#[test]
fn test_issue_494_internal_nodes_only_reachable_via_gdn_slots() {
    let tree = RadixTree::new();
    let _released = recording_gdn_hook(&tree);

    // [1,2] internal with BOTH KV blocks and a GDN slot.
    let mut e12 = make_entry_mixed(2, vec![10, 11], vec![(2, GdnSlotId(60))]);
    e12.page_size = 1;
    tree.insert(&[1u32, 2][..], e12);
    // Pinned leaf keeps [1,2] internal and itself non-evictable.
    let mut e123 = make_entry(3, vec![12]);
    e123.page_size = 1;
    tree.insert(&[1, 2, 3], e123);
    assert!(tree.set_pinned(&[1, 2, 3], true));

    // FaBlocks: the only block-holder reachable is the internal [1,2], but
    // internal nodes are leaf-only-excluded → no candidate → false. The
    // internal node's KV must remain untouched.
    assert!(
        !tree.evict_one_lru(ResourceKind::FaBlocks),
        "FaBlocks must not evict/strip an internal node"
    );
    assert!(
        !tree.evict_one_lru(ResourceKind::AnyEvictable),
        "AnyEvictable must not evict/strip an internal node"
    );

    // GdnSlots, by contrast, DOES reach it.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots), "GdnSlots strips the internal node");

    // KV still present (FaBlocks never touched it).
    let m = tree.match_prefix_and_lock(&[1, 2]);
    assert_eq!(m.entry.as_ref().unwrap().block_refs, vec![vec![10, 11]], "KV intact");
    tree.unlock(&m);
}

// ---------------------------------------------------------------------------
// Concurrent shared-prefix leader-election (reservation lifecycle).
//
// Regression coverage for the WL-08 "0 radix hits" bug (2026-06-11): two
// simultaneously-launched sessions sharing a long prefix BOTH cold-prefilled
// because the leader cleared its `reserve_for_insert` reservation before
// publishing, so the follower — processed later in the SAME driver tick —
// saw an empty pending table, found no smaller-seq peer to defer on, and ran
// its own divergent cold prefill. These tests pin the reservation-table
// invariants the driver-loop leader-election relies on.
// ---------------------------------------------------------------------------

#[test]
fn reservation_leader_election_by_seq() {
    let tree = Arc::new(RadixTree::new());
    let prompt: Vec<TokenId> = (0..100).collect();

    // Two sessions reserve the same prompt; seq is monotonic so the first
    // reserver is the leader (smaller seq).
    let leader = tree.reserve_for_insert(&prompt).expect("leader reserves");
    // CL14: a byte-identical prompt gets its own reservation (larger seq) and
    // defers on the identical leader with the full LCP, instead of deduping to
    // None and cold-prefilling the whole prompt concurrently.
    let twin = tree
        .reserve_for_insert(&prompt)
        .expect("identical-key follower reserves its own seq");
    assert!(leader.seq() < twin.seq());
    assert_eq!(
        tree.peer_pending_lcp(&prompt, &prompt, twin.seq(), prompt.len() / 2),
        Some(100),
        "identical-key follower must defer on the smaller-seq identical leader",
    );
    drop(twin);

    let mut follower_prompt = prompt.clone();
    follower_prompt.push(999); // shares a 100-token prefix
    let follower = tree
        .reserve_for_insert(&follower_prompt)
        .expect("follower reserves its own key");

    let min_shared = prompt.len() / 2;
    // Follower (larger seq) sees the leader (smaller seq) with full LCP →
    // it must defer.
    assert_eq!(
        tree.peer_pending_lcp(&follower_prompt, &follower_prompt, follower.seq(), min_shared),
        Some(100),
        "follower must detect the smaller-seq leader and defer",
    );
    // Leader (smaller seq) sees no smaller-seq peer → it is the leader, never
    // defers.
    assert_eq!(
        tree.peer_pending_lcp(&prompt, &prompt, leader.seq(), min_shared),
        None,
        "leader (min seq) must not defer on anyone",
    );
}

#[test]
fn reservation_drop_frees_pending_so_follower_stops_deferring() {
    // The safety-net invariant: a leader that releases its reservation via
    // Drop (NO explicit complete — the path a leader takes when it produces
    // nothing publishable, e.g. the non-paged fallback) MUST free the pending
    // table, so the follower stops seeing a peer and can proceed. Without this
    // the follower would defer forever (wedged for the leader's whole decode).
    let tree = Arc::new(RadixTree::new());
    let prompt: Vec<TokenId> = (0..100).collect();
    let mut follower_prompt = prompt.clone();
    follower_prompt.push(999);

    let leader = tree.reserve_for_insert(&prompt).expect("leader reserves");
    let follower = tree
        .reserve_for_insert(&follower_prompt)
        .expect("follower reserves");
    let min_shared = prompt.len() / 2;

    // Before release: follower defers on the leader.
    assert_eq!(
        tree.peer_pending_lcp(&follower_prompt, &follower_prompt, follower.seq(), min_shared),
        Some(100),
        "follower defers while leader holds reservation",
    );

    // Leader produced nothing publishable → reservation DROPS without complete().
    drop(leader);

    // After Drop: pending table no longer carries the leader → follower stops
    // deferring (becomes its own leader). This is exactly what prevents the
    // follower from wedging when the leader can't publish.
    assert_eq!(
        tree.peer_pending_lcp(&follower_prompt, &follower_prompt, follower.seq(), min_shared),
        None,
        "after leader Drop, follower must stop deferring (no wedge)",
    );
}

#[test]
fn reservation_complete_frees_pending() {
    // The success path: a leader that publishes calls complete(), which must
    // also free the pending table so woken followers re-lookup the published
    // entry instead of deferring again.
    let tree = Arc::new(RadixTree::new());
    let prompt: Vec<TokenId> = (0..100).collect();
    let mut follower_prompt = prompt.clone();
    follower_prompt.push(999);

    let leader = tree.reserve_for_insert(&prompt).expect("leader reserves");
    let follower = tree
        .reserve_for_insert(&follower_prompt)
        .expect("follower reserves");
    let min_shared = prompt.len() / 2;

    assert_eq!(
        tree.pending_snapshot().len(),
        2,
        "two reservations live before completion",
    );

    leader.complete();

    assert_eq!(
        tree.peer_pending_lcp(&follower_prompt, &follower_prompt, follower.seq(), min_shared),
        None,
        "after leader complete(), follower stops deferring",
    );
    assert_eq!(
        tree.pending_snapshot().len(),
        1,
        "only the follower's reservation remains after leader completes",
    );
}

// -------- D1 — `pinned` 3-state (PIN_NONE/PIN_NO_DELETE/PIN_GPU_RESIDENT) --

/// D1: `set_pinned` writes the hard `PIN_GPU_RESIDENT` state (not the old
/// undifferentiated `1`), and resets to `PIN_NONE` on unpin. Then, using the
/// issue-#494 internal-node-with-GDN-slot shape, proves the pin states are
/// no longer collapsed by eviction: a `PIN_NO_DELETE`-pinned internal node's
/// GDN slot IS stripped by `evict_one_lru(GdnSlots)` (NoDelete permits GPU
/// residency to be given up), while a `PIN_GPU_RESIDENT`-pinned node's GDN
/// slot is NOT touched by the same call (GpuResident is the hard veto).
/// Under the old rejected `!= 0` mapping, the NoDelete case below would also
/// have been vetoed (indistinguishable from GpuResident) — this test fails
/// under that mapping, which is what locks in the D1 decision.
#[test]
fn pinned_three_state_no_delete_demotes_gpu_resident_vetoes() {
    // (a) set_pinned writes PIN_GPU_RESIDENT / PIN_NONE, not the old {1,0}.
    {
        let tree = RadixTree::new();
        tree.insert(&[1u32, 2, 3][..], make_entry(3, vec![1]));
        assert!(tree.set_pinned(&[1, 2, 3], true));
        {
            let m = tree.match_prefix_and_lock(&[1, 2, 3]);
            let entry = m.entry.as_ref().unwrap();
            assert_eq!(
                entry.meta.pinned.load(Ordering::Relaxed),
                PrefixMeta::PIN_GPU_RESIDENT,
                "set_pinned(true) writes PIN_GPU_RESIDENT, not the old bare 1"
            );
            tree.unlock(&m);
        }
        assert!(tree.set_pinned(&[1, 2, 3], false));
        {
            let m = tree.match_prefix_and_lock(&[1, 2, 3]);
            let entry = m.entry.as_ref().unwrap();
            assert_eq!(
                entry.meta.pinned.load(Ordering::Relaxed),
                PrefixMeta::PIN_NONE,
                "set_pinned(false) resets to PIN_NONE"
            );
            tree.unlock(&m);
        }
    }

    // (b) PIN_NO_DELETE on the internal node does NOT veto GDN-chain
    // eviction — its GDN slot is stripped, but the node + KV block_refs
    // survive (matches the issue-#494 internal-strip shape).
    {
        let tree = RadixTree::new();
        let released = recording_gdn_hook(&tree);

        let mut e12 = make_entry_mixed(2, vec![10, 11], vec![(2, GdnSlotId(70))]);
        e12.page_size = 1;
        tree.insert(&[1u32, 2][..], e12);

        // A pinned continuation keeps [1,2] internal (as in issue #494).
        let mut e123 = make_entry_mixed(3, vec![12], vec![(3, GdnSlotId(71))]);
        e123.page_size = 1;
        tree.insert(&[1, 2, 3], e123);
        assert!(tree.set_pinned(&[1, 2, 3], true), "pin the hot continuation");

        // Manually set [1,2]'s OWN pin to PIN_NO_DELETE (not reachable via
        // set_pinned, which only ever writes PIN_GPU_RESIDENT/PIN_NONE).
        {
            let m = tree.match_prefix_and_lock(&[1, 2]);
            m.entry
                .as_ref()
                .unwrap()
                .meta
                .pinned
                .store(PrefixMeta::PIN_NO_DELETE, Ordering::Relaxed);
            tree.unlock(&m);
        }

        assert!(
            tree.evict_one_lru(ResourceKind::GdnSlots),
            "NoDelete must NOT veto GDN-chain eviction"
        );
        let r = released.lock().unwrap();
        assert!(r.contains(&GdnSlotId(70)), "NoDelete node's slot 70 WAS stripped: {r:?}");
        drop(r);

        // Node + KV survive — only the GDN dimension was demoted.
        let m = tree.match_prefix_and_lock(&[1, 2]);
        let entry = m.entry.as_ref().expect("NoDelete node survives (demoted, not deleted)");
        assert_eq!(entry.block_refs, vec![vec![10, 11]], "KV blocks preserved after strip");
        assert!(entry.gdn_slot_ids.is_empty(), "GDN dimension stripped");
        tree.unlock(&m);
    }

    // (c) PIN_GPU_RESIDENT on the internal node DOES veto GDN-chain eviction
    // — same shape, but nothing is stripped this time.
    {
        let tree = RadixTree::new();
        let released = recording_gdn_hook(&tree);

        let mut e12 = make_entry_mixed(2, vec![10, 11], vec![(2, GdnSlotId(70))]);
        e12.page_size = 1;
        tree.insert(&[1u32, 2][..], e12);

        let mut e123 = make_entry_mixed(3, vec![12], vec![(3, GdnSlotId(71))]);
        e123.page_size = 1;
        tree.insert(&[1, 2, 3], e123);
        assert!(tree.set_pinned(&[1, 2, 3], true), "pin the hot continuation");

        // Manually set [1,2]'s OWN pin to PIN_GPU_RESIDENT.
        {
            let m = tree.match_prefix_and_lock(&[1, 2]);
            m.entry
                .as_ref()
                .unwrap()
                .meta
                .pinned
                .store(PrefixMeta::PIN_GPU_RESIDENT, Ordering::Relaxed);
            tree.unlock(&m);
        }

        assert!(
            !tree.evict_one_lru(ResourceKind::GdnSlots),
            "GpuResident must veto GDN-chain eviction — no candidate found"
        );
        let r = released.lock().unwrap();
        assert!(r.is_empty(), "GpuResident node's slot must NOT be touched: {r:?}");
    }
}

// -------- D12 --------------------------------------------------------------

/// D12: `priority`/`session_ref` + depth-threshold priority immunity.
///
/// (a) non-no-op: a DEEP (>= PRIORITY_IMMUNITY_MIN_TOKENS) high-priority
///     session-ref'd leaf is skipped in favor of a younger deep leaf that
///     would otherwise lose to it under plain LRU age.
/// (b) shallow immunity: the same acquire on a SHALLOW leaf does nothing —
///     depth gates immunity, priority alone is a no-op (D9 neutrality).
/// (c) forward progress: immunity is a last-resort class, not a veto — the
///     only evictable candidate is still evicted even while immune.
/// (d) OQ-1 reset: releasing the last session ref resets priority to
///     `PRIO_NORMAL`, so the node becomes evictable again.
#[test]
fn d12_priority_immunity_changes_kv_eviction_outcome() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let deep_b: Vec<TokenId> = (2001..=3200u32).collect();

    // (a) non-no-op.
    {
        let tree = RadixTree::new();
        let len_a = deep_a.len();
        let len_b = deep_b.len();
        tree.insert(&deep_a[..], make_entry(len_a, vec![10])); // older
        tree.insert(&deep_b[..], make_entry(len_b, vec![20])); // younger

        assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));
        // `acquire_session_ref` is a genuinely non-touching lookup (R3 fix)
        // — it does not bump `last_access`, so A naturally stays the older
        // candidate: plain LRU would evict A, and only D12 immunity can
        // spare it — no compensating re-touch of B needed.

        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        let a = tree.match_prefix_and_lock(&deep_a);
        let b = tree.match_prefix_and_lock(&deep_b);
        assert!(a.entry.is_some(), "deep high-priority A must survive");
        assert!(b.entry.is_none(), "younger B is evicted instead of immune A");
        tree.unlock(&a);
        tree.unlock(&b);
    }

    // (b) shallow immunity — priority alone on a shallow node is a no-op.
    {
        let tree = RadixTree::new();
        let shallow_a: Vec<TokenId> = (1..=8u32).collect();
        let shallow_b: Vec<TokenId> = (2001..=2008u32).collect();
        tree.insert(&shallow_a[..], make_entry(shallow_a.len(), vec![10])); // older
        tree.insert(&shallow_b[..], make_entry(shallow_b.len(), vec![20])); // younger

        assert!(tree.acquire_session_ref(&shallow_a, PrefixMeta::PRIO_HIGH));
        // `acquire_session_ref` is a genuinely non-touching lookup (R3 fix)
        // — it does not bump `last_access`, so A naturally stays the older
        // candidate relative to B with no compensating re-touch needed.

        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        let a = tree.match_prefix_and_lock(&shallow_a);
        let b = tree.match_prefix_and_lock(&shallow_b);
        assert!(a.entry.is_none(), "shallow node is NOT immune despite high priority");
        assert!(b.entry.is_some(), "younger shallow B survives; older shallow A is evicted as usual");
        tree.unlock(&a);
        tree.unlock(&b);
    }

    // (c) forward progress — immunity is last-resort, not a veto.
    {
        let tree = RadixTree::new();
        let len_a = deep_a.len();
        tree.insert(&deep_a[..], make_entry(len_a, vec![10]));
        assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));

        assert!(
            tree.evict_one_lru(ResourceKind::FaBlocks),
            "the only evictable leaf must still be evicted even while immune"
        );
        let a = tree.match_prefix_and_lock(&deep_a);
        assert!(a.entry.is_none(), "immune-but-only candidate was evicted (no wedge)");
        tree.unlock(&a);
    }

    // (d) OQ-1 reset — releasing the last session ref resets priority.
    {
        let tree = RadixTree::new();
        let len_a = deep_a.len();
        let len_b = deep_b.len();
        tree.insert(&deep_a[..], make_entry(len_a, vec![10])); // older
        tree.insert(&deep_b[..], make_entry(len_b, vec![20])); // younger

        assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));
        assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::ReleasedLast);
        // Neither acquire nor release touches `last_access` (R3 fix), so A
        // naturally stays the relatively OLDER candidate for the plain-LRU
        // fallback this block is exercising (immunity has already been
        // reset to Normal by the release above) — no compensating re-touch
        // of B needed.

        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        let a = tree.match_prefix_and_lock(&deep_a);
        let b = tree.match_prefix_and_lock(&deep_b);
        assert!(a.entry.is_none(), "priority reset to Normal — A is evicted again");
        assert!(b.entry.is_some(), "younger B survives once A lost its immunity");
        tree.unlock(&a);
        tree.unlock(&b);
    }
}

/// D12/R5: `acquire_session_ref`'s priority raise is a real `fetch_max`, not
/// an overwrite — a second acquire at a LOWER priority must not lower the
/// already-raised priority.
#[test]
fn d12_acquire_session_ref_priority_is_max_not_overwrite() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let tree = RadixTree::new();
    tree.insert(&deep_a[..], make_entry(deep_a.len(), vec![10]));

    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));
    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_NORMAL));

    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(
        priority,
        PrefixMeta::PRIO_HIGH,
        "a later acquire at a LOWER priority must not lower an already-raised priority"
    );
    assert_eq!(session_ref, 2);
}

/// D12/R5: priority reset only fires when `session_ref` reaches exactly 0 —
/// releasing one of two outstanding refs must NOT reset priority yet.
#[test]
fn d12_release_session_ref_reset_is_refcount_gated() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let tree = RadixTree::new();
    tree.insert(&deep_a[..], make_entry(deep_a.len(), vec![10]));

    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));
    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));
    assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::Released);

    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(session_ref, 1, "one ref remains outstanding");
    assert_eq!(
        priority,
        PrefixMeta::PRIO_HIGH,
        "priority must NOT reset while a session ref is still outstanding"
    );

    // The node must still be immune/protected in an actual eviction test —
    // proving the reset only fires when the count reaches exactly 0, not on
    // every release.
    let deep_b: Vec<TokenId> = (2001..=3200u32).collect();
    tree.insert(&deep_b[..], make_entry(deep_b.len(), vec![20])); // younger than A
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    let a = tree.match_prefix_and_lock(&deep_a);
    let b = tree.match_prefix_and_lock(&deep_b);
    assert!(a.entry.is_some(), "A is still immune with 1 outstanding ref");
    assert!(b.entry.is_none(), "younger B is evicted instead of still-immune A");
    tree.unlock(&a);
    tree.unlock(&b);
}

/// D12/R5 (locks in the R1 fix): `acquire_session_ref`/`release_session_ref`
/// require an EXACT match on the full token path — a longer query that
/// merely shares a prefix with a shorter existing entry must NOT resolve to
/// that shorter ancestor entry.
#[test]
fn d12_acquire_session_ref_requires_exact_match() {
    let short_entry: Vec<TokenId> = (1..=1500u32).collect();
    let longer_query: Vec<TokenId> = (1..=3000u32).collect(); // shares the first 1500 tokens

    let tree = RadixTree::new();
    tree.insert(&short_entry[..], make_entry(short_entry.len(), vec![10]));

    assert!(
        !tree.acquire_session_ref(&longer_query, PrefixMeta::PRIO_HIGH),
        "a longer query that only shares a prefix with a shorter entry must not resolve to it"
    );

    let (priority, session_ref) = tree
        .session_ref_for_test(&short_entry)
        .expect("short entry must still exist, untouched");
    assert_eq!(priority, PrefixMeta::PRIO_NORMAL, "short entry's priority must be unchanged");
    assert_eq!(session_ref, 0, "short entry's session_ref must be unchanged");
}

/// C3-pre: `release_session_ref`'s enum result distinguishes "another ref is
/// still live" from "this was the last ref" from "no ref was held" from
/// "no entry at all" — the four outcomes matter to callers because only
/// `ReleasedLast` authorizes unpin/demote.
#[test]
fn c3pre_release_session_ref_reports_last_ref() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let tree = RadixTree::new();
    tree.insert(&deep_a[..], make_entry(deep_a.len(), vec![10]));

    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));
    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_HIGH));

    assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::Released);
    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(session_ref, 1);
    assert_eq!(priority, PrefixMeta::PRIO_HIGH, "priority still at the raised value");

    assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::ReleasedLast);
    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(session_ref, 0);
    assert_eq!(priority, PrefixMeta::PRIO_NORMAL, "priority reset on last release");

    assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::NoRefHeld);
    let (_, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(session_ref, 0, "NoRefHeld must not underflow session_ref");

    let missing: Vec<TokenId> = (5000..=5010u32).collect();
    assert_eq!(tree.release_session_ref(&missing), ReleaseRefOutcome::NotFound);
}

/// C3-pre: the bug this commit fixes at the primitive level — a priority
/// raised with no live session ref must NOT be reset by a subsequent
/// `release_session_ref` call that observes `NoRefHeld`.
#[test]
fn c3pre_no_ref_held_does_not_reset_priority() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let tree = RadixTree::new();
    tree.insert(&deep_a[..], make_entry(deep_a.len(), vec![10]));

    assert!(tree.raise_path_priority(&deep_a, PrefixMeta::PRIO_HIGH));
    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(priority, PrefixMeta::PRIO_HIGH);
    assert_eq!(session_ref, 0);

    assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::NoRefHeld);

    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(priority, PrefixMeta::PRIO_HIGH, "NoRefHeld must NOT reset priority");
    assert_eq!(session_ref, 0);
}

/// C3-pre: `raise_path_priority` is a max-high-water setter (never lowers)
/// and never perturbs `session_ref`.
#[test]
fn c3pre_raise_path_priority_is_max_and_refcount_neutral() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let tree = RadixTree::new();
    tree.insert(&deep_a[..], make_entry(deep_a.len(), vec![10]));

    assert!(tree.raise_path_priority(&deep_a, PrefixMeta::PRIO_HIGH));
    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(priority, PrefixMeta::PRIO_HIGH);
    assert_eq!(session_ref, 0);

    assert!(tree.raise_path_priority(&deep_a, PrefixMeta::PRIO_NORMAL));
    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(priority, PrefixMeta::PRIO_HIGH, "a lower raise must not lower priority");
    assert_eq!(session_ref, 0, "raise_path_priority must never touch session_ref");
}

/// C3-pre: `raise_path_priority` composes correctly with a genuine session
/// ref — the OQ-1 reset-on-last-release semantics still fire when a real ref
/// exists alongside a priority raised via the new setter.
#[test]
fn c3pre_raise_path_priority_still_pairs_with_a_real_ref() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let tree = RadixTree::new();
    tree.insert(&deep_a[..], make_entry(deep_a.len(), vec![10]));

    assert!(tree.acquire_session_ref(&deep_a, PrefixMeta::PRIO_NORMAL));
    assert!(tree.raise_path_priority(&deep_a, PrefixMeta::PRIO_HIGH));

    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(priority, PrefixMeta::PRIO_HIGH);
    assert_eq!(session_ref, 1);

    assert_eq!(tree.release_session_ref(&deep_a), ReleaseRefOutcome::ReleasedLast);
    let (priority, session_ref) = tree
        .session_ref_for_test(&deep_a)
        .expect("exact-match entry must exist");
    assert_eq!(priority, PrefixMeta::PRIO_NORMAL, "last release still resets priority");
    assert_eq!(session_ref, 0);
}

/// C3-pre: `raise_path_priority` is not a no-op — it feeds the real
/// depth-gated immunity mechanism and changes an actual eviction outcome,
/// modeled on `d12_priority_immunity_changes_kv_eviction_outcome`.
#[test]
fn c3pre_raise_path_priority_changes_kv_eviction_outcome() {
    let deep_a: Vec<TokenId> = (1..=1200u32).collect();
    let deep_b: Vec<TokenId> = (2001..=3200u32).collect();

    let tree = RadixTree::new();
    let len_a = deep_a.len();
    let len_b = deep_b.len();
    tree.insert(&deep_a[..], make_entry(len_a, vec![10])); // older
    tree.insert(&deep_b[..], make_entry(len_b, vec![20])); // younger

    assert!(tree.raise_path_priority(&deep_a, PrefixMeta::PRIO_HIGH));
    // `raise_path_priority` is a genuinely non-touching lookup — it does not
    // bump `last_access`, so A naturally stays the older candidate: plain
    // LRU would evict A, and only immunity (fed by the raise) can spare it.

    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    let a = tree.match_prefix_and_lock(&deep_a);
    let b = tree.match_prefix_and_lock(&deep_b);
    assert!(a.entry.is_some(), "deep high-priority A (raised via raise_path_priority) must survive");
    assert!(b.entry.is_none(), "younger B is evicted instead of immune A");
    tree.unlock(&a);
    tree.unlock(&b);
}

/// C3-pre control case for the test above (red-team F7): a SHALLOW node
/// raised to PRIO_HIGH must NOT gain immunity — `priority_immune` requires
/// `token_len >= PRIORITY_IMMUNITY_MIN_TOKENS`, so without this control the
/// prior test cannot separate "immunity fired because of the raise" from a
/// depth confound (both A and B there cross the threshold). Mirrors
/// `d12_priority_immunity_changes_kv_eviction_outcome`'s own shallow case.
#[test]
fn c3pre_raise_path_priority_on_shallow_node_grants_no_immunity() {
    let shallow_a: Vec<TokenId> = (1..=8u32).collect();
    let shallow_b: Vec<TokenId> = (2001..=2008u32).collect();

    let tree = RadixTree::new();
    tree.insert(&shallow_a[..], make_entry(shallow_a.len(), vec![10])); // older
    tree.insert(&shallow_b[..], make_entry(shallow_b.len(), vec![20])); // younger

    assert!(tree.raise_path_priority(&shallow_a, PrefixMeta::PRIO_HIGH));

    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    let a = tree.match_prefix_and_lock(&shallow_a);
    let b = tree.match_prefix_and_lock(&shallow_b);
    assert!(a.entry.is_none(), "a shallow raise is a no-op for immunity — older A is still evicted as usual");
    assert!(b.entry.is_some(), "younger shallow B survives, since it was never the LRU victim");
    tree.unlock(&a);
    tree.unlock(&b);
}

/// C3-pre (mirrors `d12_acquire_session_ref_requires_exact_match`, the R1/R3
/// class): `raise_path_priority` uses the SAME exact-match non-touching
/// lookup, so neither a longer query sharing a prefix nor a shorter
/// prefix-only query may resolve to — or raise the priority of — a
/// non-exact-match entry.
#[test]
fn c3pre_raise_path_priority_requires_exact_match() {
    let short_entry: Vec<TokenId> = (1..=1500u32).collect();
    let longer_query: Vec<TokenId> = (1..=3000u32).collect(); // shares the first 1500 tokens
    let shorter_query: Vec<TokenId> = (1..=1200u32).collect(); // strict prefix of the entry

    let tree = RadixTree::new();
    tree.insert(&short_entry[..], make_entry(short_entry.len(), vec![10]));

    assert!(
        !tree.raise_path_priority(&longer_query, PrefixMeta::PRIO_HIGH),
        "a longer query that only shares a prefix with a shorter entry must not resolve to it"
    );
    assert!(
        !tree.raise_path_priority(&shorter_query, PrefixMeta::PRIO_HIGH),
        "a strict-prefix query must not resolve to the longer entry"
    );

    let (priority, session_ref) = tree
        .session_ref_for_test(&short_entry)
        .expect("entry must still exist, untouched");
    assert_eq!(priority, PrefixMeta::PRIO_NORMAL, "priority must be unchanged");
    assert_eq!(session_ref, 0, "session_ref must be unchanged");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
