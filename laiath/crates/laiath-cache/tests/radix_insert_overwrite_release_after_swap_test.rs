// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FIX E (C1) regression guard: `RadixTree::insert`'s overwrite path must
//! install the NEW entry under the node's write lock BEFORE releasing the
//! OLD entry's blocks/GDN slots/disk objects. Pre-fix, the release hooks
//! fired first (while the node still held the OLD entry, not yet swapped);
//! a concurrent reader in that window could observe the OLD entry with its
//! resources already released — the double-release/double-free class bug
//! this fix closes.
//!
//! This test rendezvous with the `block_release` hook (which fires for the
//! superseded entry's KV blocks) and, from a helper thread, takes a
//! `match_prefix_and_lock` read on the SAME path while the hook is paused.
//! Post-fix, the write-lock swap has already completed by the time the hook
//! runs, so the helper always observes the NEW entry's blocks. Pre-fix (this
//! ordering reverted), the helper would observe the OLD entry's blocks
//! instead — proving the release-before-swap window existed.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree};

fn make_entry(token_len: usize, blocks: Vec<laiath_cache::memory::BlockId>) -> PrefixEntry {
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

#[test]
fn overwrite_swaps_new_entry_before_releasing_old_entry_resources() {
    let tree = Arc::new(RadixTree::new());

    let full_path = vec![41u32, 42, 43, 44];
    // First insert: OLD entry, uniquely identifiable by block id 100.
    tree.insert(&full_path[..], make_entry(4, vec![100]));

    let (signal_tx, signal_rx) = mpsc::channel::<()>();
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    let signal_tx = Mutex::new(signal_tx);
    let reply_rx = Mutex::new(reply_rx);

    tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {
        // Signal the helper to probe, then wait (bounded) for its report.
        assert!(signal_tx.lock().unwrap().send(()).is_ok(), "send failed: receiver dropped");
        reply_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or(false);
    })));

    let helper_tree = tree.clone();
    let helper_path = full_path.clone();
    let (observed_tx, observed_rx) = mpsc::channel::<Vec<laiath_cache::memory::BlockId>>();
    let helper = std::thread::spawn(move || {
        signal_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("block_release hook never fired");
        let r = helper_tree.match_prefix_and_lock(&helper_path);
        let seen_blocks: Vec<laiath_cache::memory::BlockId> = r
            .entry
            .as_ref()
            .map(|e| e.block_refs.iter().flatten().copied().collect())
            .unwrap_or_default();
        helper_tree.unlock(&r);
        assert!(observed_tx.send(seen_blocks).is_ok(), "send failed: receiver dropped");
        assert!(reply_tx.send(true).is_ok(), "send failed: receiver dropped");
    });

    // Overwrite: NEW entry, uniquely identifiable by block id 200.
    tree.insert(&full_path[..], make_entry(4, vec![200]));

    let seen = observed_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("helper never reported its observation");
    assert!(helper.join().is_ok(), "joined thread panicked");

    assert_eq!(
        seen,
        vec![200],
        "FIX E regression: a concurrent read during the old entry's \
         block_release hook observed the OLD entry's blocks ({seen:?}) instead \
         of the NEW entry's — the write-lock swap has not yet happened by \
         the time the old entry's resources are released."
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
