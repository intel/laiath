// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Regression guard for the missing GDN dedupe in `RadixTree::insert`'s
//! overwrite path. `gdn_slot_ids: Vec<(usize, GdnSlotId)>` can carry the same
//! logical `GdnSlotId` at multiple snapshot positions (e.g. chunked prefill
//! captured the same live slot twice). Every other GDN-release site in
//! `radix.rs` (`remove_leaf`, `remove_leaf_inline`, `strip_gdn_from_node`,
//! `demote_leaf_kv_to_disk_core`) dedupes the ids before forwarding them to
//! the `gdn_release` hook, because the hook `dec_ref`s once per forwarded id
//! — passing duplicates over-releases a still-live slot. `insert`'s overwrite
//! branch was the one site that forwarded the raw (non-deduped) list.
//!
//! This test installs a recording `gdn_release` hook, inserts an entry whose
//! `gdn_slot_ids` names the same `GdnSlotId` at two different positions, then
//! overwrites that path with a new entry (triggering the release of the old
//! one), and asserts the hook receives each id at most once.

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree};
use laiath_cache::GdnSlotId;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

fn make_entry(blocks: Vec<BlockId>, gdn_slot_ids: Vec<(usize, GdnSlotId)>) -> PrefixEntry {
    PrefixEntry {
        token_len: blocks.len(),
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: if gdn_slot_ids.is_empty() { 0 } else { 1 },
            ..Default::default()
        },
        block_refs: vec![blocks],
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

#[test]
fn insert_overwrite_dedupes_gdn_release_ids() {
    let tree = Arc::new(RadixTree::new());

    let path = [81u32, 82, 83, 84];

    // Same logical slot (id 5) named at two different snapshot positions.
    let old_entry = make_entry(
        vec![90, 91],
        vec![(0, GdnSlotId(5)), (1, GdnSlotId(5))],
    );
    tree.insert(&path[..], old_entry);

    let recorded: Arc<Mutex<Vec<GdnSlotId>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = recorded.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |ids| {
        recorded_clone.lock().unwrap().extend_from_slice(ids);
    })));

    // Overwrite the same path with a new entry — this should release the old
    // entry's GDN slots exactly once each (not once per snapshot position).
    let new_entry = make_entry(vec![92, 93], Vec::new());
    tree.insert(&path[..], new_entry);

    let recorded = recorded.lock().unwrap();
    assert_eq!(
        recorded.as_slice(),
        &[GdnSlotId(5)],
        "gdn_release hook must receive each logical slot id at most once, \
         even when the old entry's gdn_slot_ids named it at multiple \
         snapshot positions (over-release/premature-free of a still-live \
         slot otherwise)"
    );

    let mut seen = HashSet::new();
    for id in recorded.iter() {
        assert!(
            seen.insert(id.0),
            "gdn_release hook received duplicate id {id:?}"
        );
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
