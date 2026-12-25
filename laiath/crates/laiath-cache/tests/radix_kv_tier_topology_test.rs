// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KV tier topology (task 11-22-laiath-prefill-nondet, WP4): with only the disk
//! spill hook (2-tier default, GPU->SSD) a demote lands on disk and restores;
//! with both hooks (3-tier) host is preferred and a host decline falls to disk.

use std::sync::{Arc, Mutex};

use laiath_cache::radix::{
    DiskId, HostBlobId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy, Tier,
    TokenId,
};

fn make_fa_entry(token_len: usize, blocks: Vec<u32>) -> PrefixEntry {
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

fn new_tree() -> RadixTree {
    let mut t = RadixTree::new();
    t.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    t
}

fn install_disk_only(tree: &RadixTree) {
    tree.set_kv_spill_hook(Some(Box::new(|_b, _p, _m, _s| Some(DiskId(42)))));
    tree.set_disk_release_hook(Some(Box::new(|_| {})));
    tree.set_gdn_release_hook(Some(Box::new(|_| {})));
}

/// Host hook that accepts while `accept` is true, else declines.
fn install_host(tree: &RadixTree, accept: Arc<Mutex<bool>>) {
    tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
        if *accept.lock().unwrap() { Some(HostBlobId(7)) } else { None }
    })));
    tree.set_host_release_hook(Some(Box::new(|_| {})));
}

fn tier_of(tree: &RadixTree, path: &[TokenId]) -> Option<Tier> {
    let r = tree.match_prefix_and_lock(path);
    let t = r.entry.as_ref().map(|e| e.meta.tier);
    tree.unlock(&r);
    t
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn two_tier_leaf_demotes_to_disk_and_restores() {
    let tree = new_tree();
    install_disk_only(&tree);
    tree.insert(&[1, 2, 3], make_fa_entry(3, vec![10, 11]));

    let ev = tree
        .evict_one_lru_inline(ResourceKind::FaBlocks)
        .expect("leaf demotes to disk");
    assert!(!ev.block_ids.is_empty(), "GPU blocks freed");
    assert_eq!(tree.kv_disk_id_at(&[1, 2, 3]), Some(DiskId(42)));
    assert_eq!(tier_of(&tree, &[1, 2, 3]), Some(Tier::OnDisk));
    assert_eq!(tree.kv_host_id_at(&[1, 2, 3]), None, "no host-resident node");

    let m = tree.match_prefix_and_lock(&[1, 2, 3]);
    assert!(m.entry.is_some(), "match reports the disk entry");
    let released = tree.restore_kv_entry_on_match(&m, vec![vec![20, 21]], 10);
    tree.unlock(&m);
    assert_eq!(released, Some(DiskId(42)));
    assert_eq!(tier_of(&tree, &[1, 2, 3]), Some(Tier::Resident), "GPU-resident again");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn two_tier_internal_node_demotes_to_disk() {
    let tree = new_tree();
    install_disk_only(&tree);
    // Parent first: it is the LRU FaBlocks pick and is internal.
    tree.insert(&[1, 2], make_fa_entry(2, vec![10, 11]));
    tree.insert(&[1, 2, 3], make_fa_entry(3, vec![12, 13]));

    let ev = tree
        .evict_one_lru_inline(ResourceKind::FaBlocks)
        .expect("internal node demotes to disk");
    assert!(!ev.block_ids.is_empty());
    assert_eq!(tree.kv_disk_id_at(&[1, 2]), Some(DiskId(42)), "parent on disk");
    assert_eq!(tier_of(&tree, &[1, 2, 3]), Some(Tier::Resident), "child intact");
    assert_eq!(tree.kv_host_id_at(&[1, 2]), None);
    assert_eq!(tree.kv_host_id_at(&[1, 2, 3]), None);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn three_tier_prefers_host_then_disk() {
    let tree = new_tree();
    install_disk_only(&tree);
    let accept = Arc::new(Mutex::new(true));
    install_host(&tree, accept.clone());
    tree.insert(&[1, 2, 3], make_fa_entry(3, vec![10, 11]));
    tree.insert(&[7, 8, 9], make_fa_entry(3, vec![12, 13]));

    // First demote: host accepts.
    tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("host demote");
    assert_eq!(tier_of(&tree, &[1, 2, 3]), Some(Tier::HostResident));
    assert_eq!(tree.kv_host_id_at(&[1, 2, 3]), Some(HostBlobId(7)));
    assert_eq!(tree.kv_disk_id_at(&[1, 2, 3]), None);

    // Host declines: the next demote lands on disk.
    *accept.lock().unwrap() = false;
    tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("disk demote");
    assert_eq!(tree.kv_disk_id_at(&[7, 8, 9]), Some(DiskId(42)));
    assert_eq!(tier_of(&tree, &[7, 8, 9]), Some(Tier::OnDisk));
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
