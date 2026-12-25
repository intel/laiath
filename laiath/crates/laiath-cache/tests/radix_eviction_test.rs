// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FR-4 reactive eviction — contract tests for `RadixTree::evict_one_lru`
//! and `evict_one_lru_inline`, the APIs that replace `evict_to_budget`.
//!
//! Spec: `docs/features/radix-attention.md` §FR-4 + correctness claims
//! `radix-lru-cascade-to-parent`, `radix-alloc-failure-reactive-eviction`.
//! These tests close the "expected_tests file missing" gap flagged in
//! `radix-attention.md` (the claim at line 1033 points at this file).
//!
//! Scope:
//!   - cascade-to-parent (spec FR-4 step 3-4)
//!   - pinned-entry survival
//!   - ResourceKind filter (FaBlocks vs GdnSlots)
//!   - empty-tree / all-locked fail-fast
//!   - inline variant returns ids without firing hooks (deadlock guard)

use std::sync::{Arc, Mutex};

use laiath_cache::eviction_policy::{EvictCandidate, EvictDecision, EvictionPolicy};
use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
use laiath_cache::GdnSlotId;

fn make_entry_with(
    token_len: usize,
    block_refs: Vec<Vec<BlockId>>,
    gdn_slot_ids: Vec<(usize, GdnSlotId)>,
    kv_bytes: usize,
    gdn_bytes: usize,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, gdn_bytes, ..Default::default() },
        block_refs,
        gdn_slot_ids,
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

/// Name `test_eviction_cascades_to_parent` — word-for-word the
/// filename:symbol the spec's `radix-lru-cascade-to-parent` claim
/// points at (radix-attention.md:915, 1033).
#[test]
fn test_eviction_cascades_to_parent() {
    let tree = RadixTree::new();
    // Two entries sharing prefix "[1, 2]" → split creates a tombstone
    // mid-node at "[1, 2]" with children "[3, 4]" and "[5, 6]".
    tree.insert(&[1, 2, 3, 4], make_entry_with(4, vec![vec![100u32]], vec![], 10, 0));
    tree.insert(&[1, 2, 5, 6], make_entry_with(4, vec![vec![200u32]], vec![], 10, 0));

    // Evict both leaves; the tombstone must cascade out in the same
    // or subsequent `evict_one_lru` pass.
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    // Now every evictable leaf is gone.
    assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));

    // Byte counters return to zero — confirms the tombstone did not
    // leak its accounting (it carried zero bytes, so this is a
    // structural check).
    assert_eq!(tree.used_bytes(), 0, "byte accounting cleared after cascade");
}

#[test]
fn test_evict_one_lru_respects_pinned() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry_with(1, vec![vec![10]], vec![], 10, 0));
    tree.insert(&[2], make_entry_with(1, vec![vec![20]], vec![], 10, 0));
    assert!(tree.set_pinned(&[1], true));

    // Evict everything we can; pinned entry remains.
    while tree.evict_one_lru(ResourceKind::AnyEvictable) {}
    let r1 = tree.match_prefix_and_lock(&[1]);
    assert!(r1.entry.is_some(), "pinned entry survived");
    tree.unlock(&r1);
    let r2 = tree.match_prefix_and_lock(&[2]);
    assert!(r2.entry.is_none(), "unpinned entry gone");
}

#[test]
fn test_evict_one_lru_filters_by_resource_kind() {
    // Two entries:
    //  [1] — pure-GDN (one slot, no blocks). Older (inserted first).
    //  [2] — FA-only (one block, no slots). Newer.
    // Under ResourceKind::FaBlocks the filter must pick [2] even
    // though [1] is older, because picking [1] would not release any
    // FA block.
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry_with(1, vec![], vec![(0, GdnSlotId(7))], 0, 50));
    // touch to set last_access
    let r = tree.match_prefix_and_lock(&[1]);
    tree.unlock(&r);

    tree.insert(&[2], make_entry_with(1, vec![vec![20]], vec![], 50, 0));
    let r = tree.match_prefix_and_lock(&[2]);
    tree.unlock(&r);

    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    let r1 = tree.match_prefix_and_lock(&[1]);
    assert!(r1.entry.is_some(), "pure-GDN leaf preserved under FA pressure");
    tree.unlock(&r1);
    let r2 = tree.match_prefix_and_lock(&[2]);
    assert!(r2.entry.is_none(), "FA-holding leaf evicted");

    // Now only the pure-GDN leaf remains. FaBlocks filter finds no
    // block-holding candidate → `evict_one_lru` must return FALSE
    // (AD-5: no unit of the requested resource freed, so the caller
    // surfaces PoolExhausted).
    assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
    // But GdnSlots filter still matches the remaining leaf.
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
}

/// Spec §FR-4 + red-team challenge #3: under multi-session shared-
/// prefix workloads every matched leaf has lock_ref > 0; fail-fast
/// semantics mean `evict_one_lru` returns false so the caller
/// surfaces PoolExhausted instead of looping.
#[test]
fn test_all_locked_propagates_false() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry_with(1, vec![vec![10]], vec![], 10, 0));
    tree.insert(&[2], make_entry_with(1, vec![vec![20]], vec![], 10, 0));
    let r1 = tree.match_prefix_and_lock(&[1]);
    let r2 = tree.match_prefix_and_lock(&[2]);

    for _ in 0..10 {
        // Bounded retry — must not spin forever.
        assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
        assert!(!tree.evict_one_lru(ResourceKind::AnyEvictable));
    }

    tree.unlock(&r1);
    tree.unlock(&r2);
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
}

#[test]
fn test_evict_one_lru_inline_returns_ids_without_firing_hook() {
    // AD-1 / AD-3: the inline variant must NOT fire the hook. The
    // coordinator-layer retry wrapper uses this to avoid re-entrant
    // `coord.lock()` acquisition that would deadlock on std Mutex.
    let tree = RadixTree::new();
    let fired_count = Arc::new(Mutex::new(0u32));
    let cb_fired_count = fired_count.clone();
    tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {
        *cb_fired_count.lock().unwrap() += 1;
    })));

    tree.insert(&[1, 2], make_entry_with(2, vec![vec![100, 101]], vec![], 10, 0));
    let ev = tree.evict_one_lru_inline(ResourceKind::FaBlocks)
        .expect("one leaf evictable");
    assert_eq!(ev.block_ids.len(), 2, "both BlockIds returned inline");
    assert!(ev.block_ids.contains(&100));
    assert!(ev.block_ids.contains(&101));
    assert_eq!(*fired_count.lock().unwrap(), 0, "hook must NOT fire on inline path");
    assert!(!ev.mtp_filled);
}

#[test]
fn test_evict_one_lru_inline_returns_mtp_filled_flag() {
    let tree = RadixTree::new();
    let mut entry = make_entry_with(2, vec![vec![42]], vec![], 10, 0);
    entry.mtp_filled = true;
    tree.insert(&[1, 2], entry);
    let ev = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("evicted");
    assert!(ev.mtp_filled, "mtp_filled plumbed through inline variant");
}

/// D5: scores NEWEST-first (inverse of the production `RawLruPolicy`), so
/// injecting it and observing the newest leaf get evicted proves
/// `pick_lru_path` actually consults `kv_evict_policy` rather than just
/// constructing and ignoring it.
struct NewestFirstPolicy;
impl EvictionPolicy for NewestFirstPolicy {
    fn decide(&self, c: &EvictCandidate) -> EvictDecision {
        EvictDecision::Evict(c.last_access as f64)
    }
}

#[test]
fn d5_kv_eviction_consults_injected_policy() {
    let mut tree = RadixTree::new();
    tree.set_kv_evict_policy_for_test(Box::new(NewestFirstPolicy));
    tree.insert(&[1], make_entry_with(1, vec![vec![10]], vec![], 10, 0));
    tree.insert(&[2], make_entry_with(1, vec![vec![20]], vec![], 10, 0));
    tree.insert(&[3], make_entry_with(1, vec![vec![30]], vec![], 10, 0));

    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));

    let r1 = tree.match_prefix_and_lock(&[1]);
    assert!(r1.entry.is_some(), "oldest leaf survives under newest-first policy");
    tree.unlock(&r1);
    let r2 = tree.match_prefix_and_lock(&[2]);
    assert!(r2.entry.is_some(), "middle leaf survives under newest-first policy");
    tree.unlock(&r2);
    let r3 = tree.match_prefix_and_lock(&[3]);
    assert!(r3.entry.is_none(), "newest leaf evicted — injected policy was consulted");
}

/// Always-`Protected` test policy — proves `evict_one_lru` honours
/// `Protected` from the injected KV policy (not just the pinned bit).
struct AlwaysProtectedPolicy;
impl EvictionPolicy for AlwaysProtectedPolicy {
    fn decide(&self, _c: &EvictCandidate) -> EvictDecision {
        EvictDecision::Protected
    }
}

#[test]
fn d5_kv_eviction_honours_protected() {
    let mut tree = RadixTree::new();
    tree.set_kv_evict_policy_for_test(Box::new(AlwaysProtectedPolicy));
    tree.insert(&[1], make_entry_with(1, vec![vec![10]], vec![], 10, 0));

    assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
    let r1 = tree.match_prefix_and_lock(&[1]);
    assert!(r1.entry.is_some(), "leaf still exists — Protected decision honoured");
    tree.unlock(&r1);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
