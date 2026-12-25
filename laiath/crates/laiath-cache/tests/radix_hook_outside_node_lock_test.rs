// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-Q regression guard: `fire_manifest_node` must fire AFTER the radix
//! node's write lock is dropped, not while it is held. Pre-fix, the hook ran
//! inside the `current.write().unwrap()` block in `demote_leaf_kv_to_disk_core`
//! (and the two sibling sites); this test proves the fix by rendezvousing with
//! the hook callback on an mpsc channel and, from a helper thread, taking a
//! blocking `.read()` on the SAME node via `match_prefix_and_lock` — if the
//! hook still fired under the write lock, that read would block until the
//! demoting thread finished (it never would, since it's itself blocked waiting
//! on the channel reply — a genuine deadlock pre-fix). Post-fix the read
//! proceeds immediately because the write lock is already released by the time
//! the hook runs.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::radix::{
    DiskId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy,
};
use laiath_cache::GdnSlotId;

fn make_entry_kv_only(token_len: usize, blocks: Vec<laiath_cache::memory::BlockId>) -> PrefixEntry {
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

fn make_entry_mixed(
    token_len: usize,
    blocks: Vec<laiath_cache::memory::BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        gdn_slot_ids: gdn,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: 1,
            ..Default::default()
        },
        ..make_entry_kv_only(token_len, blocks)
    }
}

#[test]
fn manifest_node_hook_fires_after_node_write_lock_released() {
    let tree = Arc::new(RadixTree::new());
    // Minimal KV spill hook so `demote_path_kv_to_disk` doesn't bail early.
    tree.set_kv_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| {
        Some(laiath_cache::radix::DiskId(1))
    })));

    let full_path = vec![1u32, 2, 3, 4];
    tree.insert(&full_path[..], make_entry_kv_only(4, vec![10, 11]));

    // Rendezvous channels: hook -> helper (signal), helper -> hook (reply).
    let (signal_tx, signal_rx) = mpsc::channel::<()>();
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    let signal_tx = Mutex::new(signal_tx);
    let reply_rx = Mutex::new(reply_rx);

    tree.set_manifest_node_hook(Some(Box::new(move |_toks, _tl, _mtp, _kv, _gdn| {
        // Tell the helper thread to attempt its read-lock probe, then wait
        // (bounded) for it to report back whether the probe succeeded
        // promptly. If this hook is still running INSIDE the node's write
        // lock (pre-fix), the helper's read attempt on the same node blocks
        // forever (the demoting thread — running THIS closure — never
        // releases the write lock because it's stuck here waiting on
        // `reply_rx`), so `recv_timeout` will fire.
        assert!(signal_tx.lock().unwrap().send(()).is_ok(), "send failed: receiver dropped");
        let got_reply = reply_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or(false);
        assert!(
            got_reply,
            "helper's read-lock probe did not complete promptly — the \
             manifest_node hook is firing while the node write lock is still \
             held (G-NEW-Q regression)"
        );
    })));

    let helper_tree = tree.clone();
    let helper_path = full_path.clone();
    let helper = std::thread::spawn(move || {
        // Wait for the hook to signal it has fired.
        signal_rx.recv_timeout(Duration::from_secs(5)).expect("hook never fired");
        // Blocking read-lock probe on the SAME node the demote just wrote to.
        // `match_prefix_and_lock` takes a real `.read().unwrap()` on each node
        // along the path, including the leaf — this blocks if that node's
        // write lock is still held.
        let r = helper_tree.match_prefix_and_lock(&helper_path);
        helper_tree.unlock(&r);
        assert!(reply_tx.send(true).is_ok(), "send failed: receiver dropped");
    });

    let outcome = tree.demote_path_kv_to_disk(&full_path);
    assert_eq!(
        outcome,
        laiath_cache::radix::DemoteOutcome::Demoted,
        "precondition: the leaf must actually demote for the hook to fire"
    );

    assert!(helper.join().is_ok(), "joined thread panicked");
}

/// G-NEW-Q regression guard, site C (`request_backup_node`, driven via the
/// public `request_backup_forced`): same rendezvous-deadlock proof as
/// `manifest_node_hook_fires_after_node_write_lock_released` above, but for
/// the backup (Resident -> Backed) path instead of the leaf-demote path.
#[test]
fn manifest_node_hook_fires_after_node_write_lock_released_on_backup() {
    let tree = Arc::new(RadixTree::new());
    // Minimal KV spill hook so `request_backup_forced` doesn't bail early.
    tree.set_kv_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| {
        Some(laiath_cache::radix::DiskId(1))
    })));

    let full_path = vec![5u32, 6, 7, 8];
    tree.insert(&full_path[..], make_entry_kv_only(4, vec![20, 21]));

    let (signal_tx, signal_rx) = mpsc::channel::<()>();
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    let signal_tx = Mutex::new(signal_tx);
    let reply_rx = Mutex::new(reply_rx);

    tree.set_manifest_node_hook(Some(Box::new(move |_toks, _tl, _mtp, _kv, _gdn| {
        assert!(signal_tx.lock().unwrap().send(()).is_ok(), "send failed: receiver dropped");
        let got_reply = reply_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or(false);
        assert!(
            got_reply,
            "helper's read-lock probe did not complete promptly — the \
             manifest_node hook is firing while the node write lock is still \
             held (G-NEW-Q regression, backup path)"
        );
    })));

    let helper_tree = tree.clone();
    let helper_path = full_path.clone();
    let helper = std::thread::spawn(move || {
        signal_rx.recv_timeout(Duration::from_secs(5)).expect("hook never fired");
        let r = helper_tree.match_prefix_and_lock(&helper_path);
        helper_tree.unlock(&r);
        assert!(reply_tx.send(true).is_ok(), "send failed: receiver dropped");
    });

    let backed_up = tree.request_backup_forced(&full_path);
    assert!(
        backed_up,
        "precondition: the leaf must actually back up for the hook to fire"
    );

    assert!(helper.join().is_ok(), "joined thread panicked");
}

/// G-NEW-Q regression guard, site D (`strip_gdn_from_node`, driven via
/// `evict_one_lru(ResourceKind::GdnSlots)` on an INTERNAL node): the GDN spill
/// hook (`maybe_spill_gdn`) must run OUTSIDE the node write lock. Pre-fix the
/// whole gather+spill+swap ran inside one `current.write().unwrap()` block, so
/// the hook — which in production enqueues into `DiskBackingStore` and can
/// block on I/O — held the radix node's write lock for its full duration.
/// Same rendezvous-deadlock proof as the two tests above.
#[test]
fn gdn_spill_hook_fires_outside_node_write_lock_on_strip() {
    let mut tree = RadixTree::new();
    // Always spill on evict, so `maybe_spill_gdn` actually invokes the hook.
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
    // Deliberately NO kv spill hook: `evict_one_lru` tries the internal-node KV
    // demote first and must decline, so it falls through to the GDN strip.
    tree.set_gdn_release_hook(Some(Box::new(|_ids| {})));
    let tree = Arc::new(tree);

    // [9,9] carries the GDN slots and becomes INTERNAL once [9,9,9,9] is
    // inserted beneath it. The leaf is KV-only so the strip target is
    // unambiguous.
    let internal_path = vec![9u32, 9];
    tree.insert(&internal_path[..], make_entry_mixed(2, vec![30], vec![(0, GdnSlotId(7))]));
    tree.insert(&[9u32, 9, 9, 9][..], make_entry_kv_only(4, vec![31]));

    let (signal_tx, signal_rx) = mpsc::channel::<()>();
    let (reply_tx, reply_rx) = mpsc::channel::<bool>();
    let signal_tx = Mutex::new(signal_tx);
    let reply_rx = Mutex::new(reply_rx);

    tree.set_gdn_spill_hook(Some(Box::new(move |_slots, _path, positions| {
        assert!(signal_tx.lock().unwrap().send(()).is_ok(), "send failed: receiver dropped");
        let got_reply = reply_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or(false);
        assert!(
            got_reply,
            "helper's read-lock probe did not complete promptly — the gdn_spill \
             hook is firing while the node write lock is still held (G-NEW-Q \
             regression, strip path)"
        );
        positions.iter().map(|p| (*p, DiskId(100))).collect()
    })));

    let helper_tree = tree.clone();
    let helper_path = internal_path.clone();
    let helper = std::thread::spawn(move || {
        signal_rx.recv_timeout(Duration::from_secs(5)).expect("hook never fired");
        // Blocking read-lock probe on the node being stripped. Note the probe
        // also bumps/drops `lock_ref`; it is fully released before the reply is
        // sent, so the strip's write-lock `is_evictable()` re-check still sees
        // an unlocked node (the assert below would otherwise catch it).
        let r = helper_tree.match_prefix_and_lock(&helper_path);
        helper_tree.unlock(&r);
        assert!(reply_tx.send(true).is_ok(), "send failed: receiver dropped");
    });

    assert!(
        tree.evict_one_lru(ResourceKind::GdnSlots),
        "precondition: the internal node must actually be GDN-stripped for the \
         spill hook to fire"
    );

    assert!(helper.join().is_ok(), "joined thread panicked");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
