// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! V11 (task 11-22-laiath-prefill-nondet, debug t210): a pinned `Backed`
//! internal node must not be offered as an FA eviction victim. Before the fix
//! `collect_evictable_leaves`' locked-backed branch offered it, it won the
//! LRU pick (oldest), the internal demote core refused it (pinned), the
//! fallbacks found nothing, and `evict_one_lru_inline` returned `None` while
//! an unpinned `Backed` internal node with GPU blocks was still demotable.
//! In `alloc_n_with_evict` that `None` ends the loop (PoolExhausted).

use std::collections::HashSet;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DiskId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, Tier, TokenId,
};

fn entry(tier: Tier, pinned: u32, blocks: Vec<BlockId>, disk: u64, len: usize) -> PrefixEntry {
    PrefixEntry {
        token_len: len,
        meta: PrefixMeta {
            kv_bytes: if blocks.is_empty() { 0 } else { 10 },
            tier,
            pinned: AtomicU32::new(pinned),
            ..Default::default()
        },
        block_refs: if blocks.is_empty() { Vec::new() } else { vec![blocks] },
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: Some(DiskId(disk)),
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

fn install_hooks(tree: &RadixTree) -> Arc<Mutex<Vec<BlockId>>> {
    let released = Arc::new(Mutex::new(Vec::<BlockId>::new()));
    let rb = released.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp| {
        rb.lock().unwrap().extend(ids.iter().copied());
    })));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    let next = Arc::new(Mutex::new(5000u64));
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = next.lock().unwrap();
        *n += 1;
        Some(DiskId(*n))
    })));
    tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));
    released
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pinned_backed_internal_node_is_not_the_fa_victim_when_an_unpinned_one_exists() {
    let tree = RadixTree::new();
    let released = install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);

    // Oldest: pinned Backed internal node P under an OnDisk (block-less) leaf.
    let p: Vec<TokenId> = vec![1, 1, 1];
    tree.insert(&p, entry(Tier::Backed, PrefixMeta::PIN_GPU_RESIDENT, vec![10, 11], 1000, 3));
    tree.insert(&[1, 1, 1, 2, 2], entry(Tier::OnDisk, PrefixMeta::PIN_NONE, Vec::new(), 1001, 5));
    // Newer: unpinned Backed internal node Q under an OnDisk leaf.
    let q: Vec<TokenId> = vec![5, 5, 5];
    tree.insert(&q, entry(Tier::Backed, PrefixMeta::PIN_NONE, vec![20, 21], 1002, 3));
    tree.insert(&[5, 5, 5, 6, 6], entry(Tier::OnDisk, PrefixMeta::PIN_NONE, Vec::new(), 1003, 5));
    tree.verify_inv_sync().unwrap();

    // The inline path hands the freed block ids to the caller (EvictedEntry,
    // radix.rs `pub struct EvictedEntry`) instead of firing the release hook.
    let out = tree
        .evict_one_lru_inline(ResourceKind::FaBlocks)
        .expect("an unpinned Backed internal node with GPU blocks exists; FA eviction must free it");
    let freed = out.block_ids;
    assert!(freed.contains(&20) && freed.contains(&21), "Q's blocks freed: {freed:?}");
    assert!(!freed.contains(&10) && !freed.contains(&11), "pinned P untouched: {freed:?}");
    assert!(released.lock().unwrap().is_empty(), "inline eviction fires no release hook");

    let r = tree.match_prefix_and_lock(&p);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Backed, "pinned P stays Backed");
    assert_eq!(e.block_refs, vec![vec![10, 11]]);
    tree.unlock(&r);
    tree.verify_inv_sync().unwrap();
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
