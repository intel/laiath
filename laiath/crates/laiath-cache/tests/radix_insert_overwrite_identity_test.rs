// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-Q/G-NEW-T residual close: `RadixTree::insert`'s overwrite branch used
//! to snapshot the old entry under a READ lock, compute the (unlocked)
//! release-set, and only THEN take the WRITE lock that installs the new
//! entry — an unlocked window with no identity re-check of its own (unlike
//! sites A-D, which guard their unlocked gather with `Arc::ptr_eq`). A
//! concurrent demote that swapped the SAME node's entry to an `OnDisk`
//! router (releasing the old entry's KV blocks itself) inside that window
//! would leave `insert` holding a STALE snapshot: `insert` later re-releases
//! the same block ids the demote already released — a double-release, silent
//! in release builds for the GDN-slot dual (a `debug_assert`-only guard) and
//! merely double-freeing pool blocks for the KV case.
//!
//! The fix collapses the old-entry snapshot, the release-set computation,
//! and the new-entry install into ONE continuous write-lock hold, so there
//! is no window left for a concurrent demote to land in between snapshot and
//! swap: either the demote's write-lock swap fully completes before
//! `insert`'s single write-lock section starts (in which case `insert`
//! snapshots the ALREADY-demoted `OnDisk` entry, not the original one), or
//! `insert`'s section fully completes first (in which case the demote's own
//! `Arc::ptr_eq` re-check against its pre-hook gather correctly fails and it
//! declines, releasing only the disk object it freshly minted). Either way,
//! nothing is released twice.
//!
//! Harness: install a blocking `kv_spill` hook so a `demote_path_kv_to_disk`
//! call parks partway through (immediately before its own write-lock
//! swap-and-release), release it a short delay after confirming it reached
//! the hook, and race that against a same-path `insert` overwrite whose
//! release-set computation is made artificially slow (a large `block_refs`)
//! so the old (pre-fix) unlocked window would have measurable width to land
//! in.

use std::collections::HashSet;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{DiskId, PrefixEntry, PrefixMeta, RadixTree};

const NUM_LAYERS: usize = 300;
const LAYER_LEN: u32 = 4000;

fn make_slow_entry(token_len: usize) -> (PrefixEntry, Vec<BlockId>) {
    // All layers repeat the SAME `LAYER_LEN` block ids — the unique-id
    // HashSet ends up small (`LAYER_LEN` entries) but building it still
    // costs `NUM_LAYERS * LAYER_LEN` iterate+hash+lookup operations, giving
    // the old (pre-fix) unlocked release-set-computation window measurable
    // width.
    let layer: Vec<BlockId> = (1..=LAYER_LEN).collect();
    let block_refs: Vec<Vec<BlockId>> = (0..NUM_LAYERS).map(|_| layer.clone()).collect();
    let entry = PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
        block_refs,
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    };
    (entry, layer)
}

fn make_small_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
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
fn insert_overwrite_does_not_double_release_racing_demote() {
    let tree = Arc::new(RadixTree::new());

    let full_path: Vec<u32> = vec![71, 72, 73, 74];
    let (e1, e1_block_ids) = make_slow_entry(full_path.len());
    tree.insert(&full_path[..], e1);

    // block_release log: every id released, in call order (duplicates are
    // exactly the bug this test falsifies).
    let released_blocks: Arc<Mutex<Vec<BlockId>>> = Arc::new(Mutex::new(Vec::new()));
    let rb = released_blocks.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp| {
        rb.lock().unwrap().extend(ids.iter().copied());
    })));

    let released_disk: Arc<Mutex<Vec<DiskId>>> = Arc::new(Mutex::new(Vec::new()));
    let rd = released_disk.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids: &[DiskId]| {
        rd.lock().unwrap().extend(ids.iter().copied());
    })));

    // kv_spill hook: signal once reached, then park (bounded) until the test
    // releases it — this is the "demote parks immediately before its own
    // write-lock swap-and-release" rendezvous point.
    let (reached_tx, reached_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        assert!(reached_tx.send(()).is_ok(), "send failed: receiver dropped");
        let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(5));
        Some(DiskId(999))
    })));

    let demote_tree = tree.clone();
    let demote_path = full_path.clone();
    let demote_handle =
        std::thread::spawn(move || demote_tree.demote_path_kv_to_disk(&demote_path));

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("demote thread never reached the kv_spill hook");

    // Release the demote thread a short delay later, so its (cheap,
    // post-hook) write-lock swap-and-release lands inside the insert's
    // release-set-computation window IF that window still exists (pre-fix).
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1));
        let _ = release_tx.send(());
    });

    // Concurrently: overwrite the SAME path with a fresh, distinctly-
    // identifiable entry.
    let e2_ids: Vec<BlockId> = vec![900_001, 900_002, 900_003];
    tree.insert(&full_path[..], make_small_entry(full_path.len(), e2_ids.clone()));

    let _demote_outcome = match demote_handle.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };

    // Invariant 1: none of E1's original block ids were released more than
    // once (pre-fix: released once by the racing demote and a second time
    // by insert's stale snapshot).
    let released = released_blocks.lock().unwrap().clone();
    let mut counts: std::collections::HashMap<BlockId, usize> = std::collections::HashMap::new();
    for id in &released {
        *counts.entry(*id).or_insert(0) += 1;
    }
    for id in &e1_block_ids {
        let n = counts.get(id).copied().unwrap_or(0);
        assert!(
            n <= 1,
            "block id {id} released {n} times (expected at most once) — \
             G-NEW-T residual: insert's overwrite path double-released a \
             block id already released by a racing demote"
        );
    }

    // Invariant 2: any disk id the demote thread minted (DiskId(999)) is
    // released exactly once if it was never installed into a surviving
    // entry, never orphaned (i.e. it must show up in the release log
    // exactly as many times as it was actually superseded — here either 0
    // times, if 999 ended up NOT being minted because the race outcome
    // means `Declined` before it even got a chance, or handled below).
    let disk_released = released_disk.lock().unwrap().clone();
    let disk_999_count = disk_released.iter().filter(|d| **d == DiskId(999)).count();
    assert!(
        disk_999_count <= 1,
        "DiskId(999) released {disk_999_count} times (expected at most once)"
    );

    // Invariant 3: insert must still succeed — the node now holds E2, not a
    // dropped/missing entry.
    let r = tree.match_prefix_and_lock(&full_path[..]);
    let seen_blocks: Vec<BlockId> = r
        .entry
        .as_ref()
        .map(|e| e.block_refs.iter().flatten().copied().collect())
        .unwrap_or_default();
    tree.unlock(&r);
    assert_eq!(
        seen_blocks, e2_ids,
        "insert's overwrite must still install the new entry (E2) even when \
         racing a concurrent demote"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
