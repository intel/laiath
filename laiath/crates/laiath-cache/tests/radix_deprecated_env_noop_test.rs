// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FR-4 (2026-05-13): `LAIATH_RADIX_CACHE_MB` deprecation — operational
//! test that asserts the env var no longer drives eviction.
//!
//! Pre-FR-4 semantics: setting `LAIATH_RADIX_CACHE_MB=1` (1 MB budget)
//! would force the tree to evict after every insert exceeding 1 MB.
//! Under FR-4 the env is ignored — `RadixTree::new()` takes no args.
//! This test constructs a tree, inserts a multi-MB-sized entry, and
//! verifies the entry is retained until a reactive eviction is
//! explicitly triggered.

use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};

fn make_entry(kv_bytes: usize) -> PrefixEntry {
    PrefixEntry {
        token_len: 2048,
        meta: PrefixMeta { kv_bytes, ..Default::default() },
        block_refs: vec![vec![0u32, 1, 2]],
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

/// Even with an insanely-small 1-MB "budget" set via the deprecated
/// env, `RadixTree::new()` ignores it. Multi-MB entries stay.
#[test]
fn laiath_radix_cache_mb_env_is_ignored() {
    // Simulate the user setting the legacy knob. The env read used to
    // live in engine init (`lib.rs`); FR-4 moved it to a deprecation
    // warning. Here we exercise the post-FR-4 RadixTree directly — its
    // constructor takes no budget, so we can't pass the 1 MB through.
    unsafe { std::env::set_var("LAIATH_RADIX_CACHE_MB", "1"); }

    let tree = RadixTree::new();
    // Entry ~5 MB — would have been immediately evicted under the
    // legacy 1-MB budget.
    tree.insert(&[1, 2, 3], make_entry(5 * 1024 * 1024));
    tree.insert(&[4, 5, 6], make_entry(5 * 1024 * 1024));
    tree.insert(&[7, 8, 9], make_entry(5 * 1024 * 1024));

    // All three entries present — pool-pressure-driven (not byte-
    // pressure-driven) eviction means they stay until the caller
    // explicitly asks.
    let entries: usize = [[1, 2, 3u32], [4, 5, 6], [7, 8, 9]]
        .iter()
        .filter(|toks| {
            let r = tree.match_prefix_and_lock(*toks);
            let has = r.entry.is_some();
            tree.unlock(&r);
            has
        })
        .count();
    assert_eq!(entries, 3, "all 3 multi-MB entries retained despite LAIATH_RADIX_CACHE_MB=1");

    // Proof that the tree still evicts on request.
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));

    unsafe { std::env::remove_var("LAIATH_RADIX_CACHE_MB"); }
}

/// `used_bytes` gauge still reflects retained content for observability,
/// even though the tree no longer makes decisions on byte count.
#[test]
fn used_bytes_gauge_still_emits_under_fr4() {
    let tree = RadixTree::new();
    assert_eq!(tree.used_bytes(), 0);
    tree.insert(&[1], make_entry(42));
    tree.insert(&[2], make_entry(58));
    assert_eq!(tree.used_bytes(), 100, "used_bytes accounted for observability");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
