// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-U regression guard: `remove_leaf` / `remove_leaf_inline` used to
//! decide a doomed leaf should be detached from its parent, then later do an
//! UNCONDITIONAL `parent.children.remove(&key)` with no re-check that the
//! child still there is the same node/state examined. A concurrent `insert`
//! on the same path can re-finalize that exact node IN PLACE (the `entry`
//! field is mutated, the `Arc` in the parent's map is NOT replaced) between
//! the eviction decision and the detach — a pure `Arc::ptr_eq` identity check
//! is insufficient (same `Arc`, entry now `Some`), so the unconditional
//! keyed-remove would silently detach-and-leak the freshly-populated node.
//!
//! The fix (`RadixTree::detach_child_if_still_reclaimable`) re-checks STATE
//! (entry-less, childless, evictable), not just identity, under the parent's
//! write lock + a `try_write` on the child, immediately before the detach.
//!
//! Both tests below inject the racing `insert` from inside a release hook —
//! the release hooks fire in a window with no node lock held (the write lock
//! that computed the release set is already dropped), which makes them a
//! reliable *synchronous* injection point: no thread racing is needed, same
//! pattern as `radix_remove_leaf_identity_test.rs`.

use laiath_cache::GdnSlotId;
use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
use std::sync::Arc;

fn make_entry_kv_only(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            ..Default::default()
        },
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

/// Drives `remove_leaf` via the public `evict_one_lru(FaBlocks)`. The
/// `block_release` hook fires AFTER the doomed leaf's entry has been
/// `take()`n (and the node's write lock dropped) but BEFORE the leaf is
/// unlinked from its parent — exactly the window `detach_child_if_still_
/// reclaimable` must guard. From inside the hook we insert a fresh,
/// distinguishably-tagged entry at the SAME path, simulating a concurrent
/// re-finalize racing the eviction.
#[test]
fn remove_leaf_detach_declines_after_concurrent_refinalize() {
    let tree = Arc::new(RadixTree::new());
    let full_path = vec![81u32, 82, 83, 84];
    tree.insert(&full_path[..], make_entry_kv_only(4, vec![90, 91]));

    let racer_tree = tree.clone();
    let racer_path = full_path.clone();
    tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {
        racer_tree.insert(&racer_path[..], make_entry_kv_only(4, vec![777]));
    })));

    assert!(
        tree.evict_one_lru(ResourceKind::FaBlocks),
        "precondition: the leaf must actually be evicted via remove_leaf"
    );

    let r = tree.match_prefix_and_lock(&full_path[..]);
    let entry = r.entry.clone();
    tree.unlock(&r);
    let entry = entry.expect(
        "the racer's fresh insert must have survived — remove_leaf must NOT \
         unconditionally detach-and-leak a node a concurrent insert just \
         re-finalized in place (G-NEW-U)",
    );
    assert_eq!(
        entry.block_refs,
        vec![vec![777]],
        "surviving entry must be the racer's fresh tag, not the original \
         (which would mean the tree silently reverted the racer's write)"
    );
}

/// Same proof for `remove_leaf_inline`, driven via the public
/// `evict_one_lru_inline(FaBlocks)` — the production KV-pressure path. The
/// inline variant suppresses `block_release` but still fires `gdn_release`,
/// so a mixed KV+GDN leaf is used to inject the racer through that hook.
#[test]
fn remove_leaf_inline_detach_declines_after_concurrent_refinalize() {
    let tree = Arc::new(RadixTree::new());
    let full_path = vec![91u32, 92, 93, 94];
    let mut entry = make_entry_kv_only(4, vec![100, 101]);
    entry.gdn_slot_ids = vec![(0, GdnSlotId(55))];
    entry.meta.gdn_bytes = 1;
    tree.insert(&full_path[..], entry);

    let racer_tree = tree.clone();
    let racer_path = full_path.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |_ids| {
        let mut fresh = make_entry_kv_only(4, vec![888]);
        fresh.gdn_slot_ids = vec![(0, GdnSlotId(66))];
        fresh.meta.gdn_bytes = 1;
        racer_tree.insert(&racer_path[..], fresh);
    })));

    let out = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    assert!(
        out.is_some(),
        "precondition: the leaf must actually be evicted via remove_leaf_inline"
    );

    let r = tree.match_prefix_and_lock(&full_path[..]);
    let entry = r.entry.clone();
    tree.unlock(&r);
    let entry = entry.expect(
        "the racer's fresh insert must have survived — remove_leaf_inline \
         must NOT unconditionally detach-and-leak a node a concurrent insert \
         just re-finalized in place (G-NEW-U)",
    );
    assert_eq!(
        entry.block_refs,
        vec![vec![888]],
        "surviving entry must be the racer's fresh tag, not the original"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
