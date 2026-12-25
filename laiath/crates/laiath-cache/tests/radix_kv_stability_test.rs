// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! B4 (spec radix-attention.md:998-1004, claim `radix-kv-indices-stable`).
//! An outstanding Arc<PrefixEntry> obtained via `match_prefix_and_lock`
//! must continue to point at the original `block_refs` even if the tree
//! is subsequently overwritten at the same prefix. `Arc` stability
//! invariant — the old entry stays alive via the held Arc.

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, TokenId};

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

#[test]
fn test_kv_indices_stable_under_overwrite_with_active_lock() {
    let tree = RadixTree::new();
    tree.insert(
        &[1u32, 2] as &[TokenId],
        make_entry(2, vec![10, 11, 12]),
    );
    // Obtain the first matcher's Arc<PrefixEntry>.
    let r1 = tree.match_prefix_and_lock(&[1, 2]);
    let entry_arc_old = r1.entry.as_ref().unwrap().clone();
    let old_blocks = entry_arc_old.block_refs.clone();
    assert_eq!(old_blocks, vec![vec![10, 11, 12]]);

    // Overwrite.
    tree.insert(&[1, 2], make_entry(2, vec![20, 21, 22]));

    // OLD arc still points at the original block_refs (Arc stability).
    assert_eq!(
        entry_arc_old.block_refs, old_blocks,
        "held Arc<PrefixEntry> must retain old block_refs after overwrite"
    );

    // Unlock the first matcher.
    tree.unlock(&r1);

    // A fresh match picks up the NEW entry.
    let r2 = tree.match_prefix_and_lock(&[1, 2]);
    assert_eq!(
        r2.entry.as_ref().unwrap().block_refs,
        vec![vec![20, 21, 22]],
        "new match returns the overwritten block_refs"
    );
    tree.unlock(&r2);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
