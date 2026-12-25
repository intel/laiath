// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R17 (D3) GDN strip scope: the GDN snapshot strip may take a locked
//! (`lock_ref > 0`) INTERNAL node's GDN slots when that node is not the matched
//! entry (`ref_count == 0`), never its KV, never the matched entry, a pinned
//! node or a leaf. KV eviction (`is_evictable`) is unchanged.

use std::sync::Arc;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
use laiath_cache::GdnSlotId;

fn make_entry(
    token_len: usize,
    blocks: Vec<BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    let gdn_bytes = if gdn.is_empty() { 0 } else { 1 };
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, gdn_bytes, ..Default::default() },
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

/// [9,9] (GDN slot 7, KV [10,11]) becomes internal once [9,9,9,9] exists.
fn build_tree(leaf_gdn: Vec<(usize, GdnSlotId)>) -> Arc<RadixTree> {
    let tree = RadixTree::new();
    tree.set_gdn_release_hook(Some(Box::new(|_ids| {})));
    let tree = Arc::new(tree);
    tree.insert(&[9u32, 9][..], make_entry(2, vec![10, 11], vec![(0, GdnSlotId(7))]));
    tree.insert(&[9u32, 9, 9, 9][..], make_entry(4, vec![12], leaf_gdn));
    tree
}

fn ancestor_entry(tree: &RadixTree) -> Arc<PrefixEntry> {
    let r = tree.match_prefix_and_lock(&[9u32, 9][..]);
    let e = r.entry.clone().expect("ancestor entry present");
    tree.unlock(&r);
    e
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn strip_refuses_matched_entry() {
    let tree = build_tree(Vec::new());
    // Matching [9,9] exactly: that node is the matched entry (ref_count == 1).
    let r = tree.match_prefix_and_lock(&[9u32, 9][..]);
    assert!(r.entry.is_some());
    assert!(
        !tree.evict_one_lru(ResourceKind::GdnSlots),
        "the matched entry's GDN slots must not be stripped"
    );
    tree.unlock(&r);
    assert_eq!(ancestor_entry(&tree).gdn_slot_ids, vec![(0, GdnSlotId(7))]);
    assert_eq!(tree.lock_ref_violations(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn strips_locked_unmatched_ancestor() {
    let tree = build_tree(Vec::new());
    // Matching the child path locks [9,9] (lock_ref 1, ref_count 0).
    let r = tree.match_prefix_and_lock(&[9u32, 9, 9, 9][..]);
    assert!(r.entry.is_some());
    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "locked, unmatched internal node must be GDN-stripped"
    );
    tree.unlock(&r);
    let e = ancestor_entry(&tree);
    assert!(e.gdn_slot_ids.is_empty(), "GDN slots stripped");
    assert_eq!(e.block_refs, vec![vec![10, 11]], "KV blocks intact");
    assert_eq!(tree.lock_ref_violations(), 0, "lock_ref untouched by the strip");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn strip_never_takes_leaf() {
    // Ancestor has no GDN slots here; the locked leaf carries them.
    let tree = RadixTree::new();
    tree.set_gdn_release_hook(Some(Box::new(|_ids| {})));
    let tree = Arc::new(tree);
    tree.insert(&[9u32, 9][..], make_entry(2, vec![10, 11], Vec::new()));
    tree.insert(&[9u32, 9, 9, 9][..], make_entry(4, vec![12], vec![(0, GdnSlotId(8))]));
    let r = tree.match_prefix_and_lock(&[9u32, 9, 9, 9][..]);
    assert!(
        !tree.evict_one_lru(ResourceKind::GdnSlots),
        "a locked leaf's GDN slots must not be taken"
    );
    assert_eq!(r.entry.as_ref().unwrap().gdn_slot_ids, vec![(0, GdnSlotId(8))]);
    tree.unlock(&r);
    assert_eq!(tree.lock_ref_violations(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn chain_evict_strips_locked_ancestor() {
    // Leaf also has a GDN slot but is locked + matched; only the ancestor can go.
    let tree = build_tree(vec![(0, GdnSlotId(8))]);
    let r = tree.match_prefix_and_lock(&[9u32, 9, 9, 9][..]);
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    assert_eq!(
        r.entry.as_ref().unwrap().gdn_slot_ids,
        vec![(0, GdnSlotId(8))],
        "matched leaf keeps its slots"
    );
    tree.unlock(&r);
    let e = ancestor_entry(&tree);
    assert!(e.gdn_slot_ids.is_empty());
    assert_eq!(e.block_refs, vec![vec![10, 11]]);
    assert_eq!(tree.lock_ref_violations(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_evictable_unchanged() {
    let tree = build_tree(Vec::new());
    let r = tree.match_prefix_and_lock(&[9u32, 9, 9, 9][..]);
    // KV eviction still refuses locked nodes (ancestor locked, leaf matched).
    assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
    tree.unlock(&r);
    assert_eq!(ancestor_entry(&tree).block_refs, vec![vec![10, 11]]);
    assert_eq!(tree.lock_ref_violations(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn short_head_match_ladder_vs_stripped_ladder() {
    // #361 / #822 signal (`matched_entry_gdn_depleted` in laiath-engine): a
    // query sharing only a short head of an entry claims that entry on a
    // partial edge. Healthy: the ladder is non-empty although no rung lies at
    // or below the match. Stripped by GDN pressure: the same match returns an
    // entry with an empty ladder (no resident, disk or host snapshot).
    let tree = RadixTree::new();
    tree.set_gdn_release_hook(Some(Box::new(|_ids| {})));
    let tree = Arc::new(tree);
    tree.insert(&[9u32, 9][..], make_entry(2, vec![10, 11], vec![(2, GdnSlotId(7))]));
    tree.insert(&[9u32, 9, 9, 9][..], make_entry(4, vec![12], Vec::new()));
    let short = [9u32, 5];
    let r = tree.match_prefix_and_lock(&short[..]);
    assert_eq!(r.matched_len, 1);
    let e = r.entry.clone().expect("partial-edge match claims the entry");
    assert!(!e.gdn_slot_ids.is_empty(), "healthy ladder present");
    assert!(e.gdn_slot_ids.iter().all(|(p, _)| *p > r.matched_len), "no usable rung");
    tree.unlock(&r);
    // Strip the internal node (matched child locks it, ref_count 0).
    let child = tree.match_prefix_and_lock(&[9u32, 9, 9, 9][..]);
    assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
    tree.unlock(&child);
    let r = tree.match_prefix_and_lock(&short[..]);
    let e = r.entry.clone().expect("KV router entry stays");
    assert!(e.gdn_slot_ids.is_empty() && e.gdn_disk_ids.is_empty() && e.gdn_host_ids.is_empty());
    tree.unlock(&r);
    assert_eq!(tree.lock_ref_violations(), 0);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
