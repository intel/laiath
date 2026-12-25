// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-Q ROUND 6 regression guard: `remove_leaf` / `remove_leaf_inline`
//! used to snapshot the doomed leaf's entry under a READ lock, drop it, and
//! only then fire the block/gdn/disk release hooks with NO write lock and
//! (critically, unlike sites A-D) NO identity guard at all, because
//! `node.entry` was never cleared — the entry stayed published on the node
//! for the entire unlocked release window. A concurrent reader
//! (`match_prefix_and_lock`) or a racing evictor at another site could
//! therefore still observe and act on an entry whose blocks/slots/disk
//! objects were already back in their pools.
//!
//! The fix eliminates the window (not guards it): the eligibility
//! recheck-and-take is now done under a WRITE lock, and `node.entry.take()`
//! un-publishes the entry from the node BEFORE any release hook runs. This
//! test proves that: it installs a `block_release` hook that, from inside
//! the callback (i.e. AFTER the write lock has already been taken and
//! dropped, but BEFORE the leaf is unlinked from its parent), probes
//! `match_prefix_and_lock` on the just-evicted path and asserts the node's
//! entry is already gone.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};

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

/// Drives `remove_leaf` via the public `evict_one_lru(FaBlocks)`. No
/// `kv_spill` hook is installed, so `demote_leaf_kv_to_disk` declines
/// immediately and `evict_one_lru` falls through to `remove_leaf`.
#[test]
fn remove_leaf_unpublishes_entry_before_releasing_resources() {
    let tree = Arc::new(RadixTree::new());

    let full_path = vec![41u32, 42, 43, 44];
    tree.insert(&full_path[..], make_entry_kv_only(4, vec![50, 51]));

    let (signal_tx, signal_rx) = mpsc::channel::<()>();
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    let signal_tx = Mutex::new(signal_tx);
    let reply_rx = Mutex::new(reply_rx);

    let probe_tree = tree.clone();
    let probe_path = full_path.clone();
    tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {
        // Probe the SAME node from inside the release hook. If the write
        // lock taken to compute this release set is still held (pre-fix:
        // no write lock was ever taken here, so this always succeeded even
        // when it shouldn't have), this read would block. Post-fix the
        // write lock is already dropped and `entry` is already `None`.
        let r = probe_tree.match_prefix_and_lock(&probe_path[..]);
        let entry_still_present = r.entry.is_some();
        probe_tree.unlock(&r);
        assert!(signal_tx.lock().unwrap().send(()).is_ok(), "send failed: receiver dropped");
        let got_reply = reply_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or(false);
        assert!(got_reply, "probe thread rendezvous failed");
        assert!(
            !entry_still_present,
            "block_release hook fired while the evicted leaf's entry was \
             still published on the node (G-NEW-Q round 6 regression) — \
             remove_leaf must node.entry.take() under a write lock BEFORE \
             firing any release hook"
        );
    })));

    let helper = std::thread::spawn(move || {
        signal_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("block_release hook never fired");
        assert!(reply_tx.send(true).is_ok(), "send failed: receiver dropped");
    });

    assert!(
        tree.evict_one_lru(ResourceKind::FaBlocks),
        "precondition: the leaf must actually be evicted via remove_leaf"
    );

    assert!(helper.join().is_ok(), "joined thread panicked");
}

/// Same proof for `remove_leaf_inline`, driven via the public
/// `evict_one_lru_inline(FaBlocks)` — the production KV-pressure path. The
/// inline variant suppresses `block_release` (deadlock-avoidance, per its
/// doc comment) but still fires `gdn_release`, so a mixed KV+GDN leaf is
/// used to exercise the same probe via that hook instead.
#[test]
fn remove_leaf_inline_unpublishes_entry_before_releasing_resources() {
    let tree = Arc::new(RadixTree::new());

    let full_path = vec![61u32, 62, 63, 64];
    let mut entry = make_entry_kv_only(4, vec![70, 71]);
    entry.gdn_slot_ids = vec![(0, laiath_cache::GdnSlotId(9))];
    entry.meta.gdn_bytes = 1;
    tree.insert(&full_path[..], entry);

    let (signal_tx, signal_rx) = mpsc::channel::<()>();
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    let signal_tx = Mutex::new(signal_tx);
    let reply_rx = Mutex::new(reply_rx);

    let probe_tree = tree.clone();
    let probe_path = full_path.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |_ids| {
        let r = probe_tree.match_prefix_and_lock(&probe_path[..]);
        let entry_still_present = r.entry.is_some();
        probe_tree.unlock(&r);
        assert!(signal_tx.lock().unwrap().send(()).is_ok(), "send failed: receiver dropped");
        let got_reply = reply_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or(false);
        assert!(got_reply, "probe thread rendezvous failed");
        assert!(
            !entry_still_present,
            "gdn_release hook fired while the evicted leaf's entry was \
             still published on the node (G-NEW-Q round 6 regression) — \
             remove_leaf_inline must node.entry.take() under a write lock \
             BEFORE firing any release hook"
        );
    })));

    let helper = std::thread::spawn(move || {
        signal_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("gdn_release hook never fired");
        assert!(reply_tx.send(true).is_ok(), "send failed: receiver dropped");
    });

    let out = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
    assert!(
        out.is_some(),
        "precondition: the leaf must actually be evicted via remove_leaf_inline"
    );

    assert!(helper.join().is_ok(), "joined thread panicked");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
