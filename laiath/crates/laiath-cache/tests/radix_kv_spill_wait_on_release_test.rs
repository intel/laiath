// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-P falsifying guard: EVERY path that returns a `Backed` entry's KV
//! blocks to the pool must first fire the event-gated-free hook
//! (`kv_spill_wait`) for the entry's `kv_disk_id` — REVISED DESIGN principle 3.
//!
//! WHY (the window these tests close): `request_backup_node` spills the node's
//! KV via the ZERO-COPY path (`enqueue_spill_descriptor` hands the async writer
//! raw LIVE block USM pointers) and leaves the node `Backed` — GPU copy still
//! resident, write still in the writer queue, id still in `writing_ids`. It
//! does NOT wait (that is the whole point of async backup). Every later path
//! that frees those same blocks is therefore the one that must wait:
//!
//!   * `demote_*_kv_to_disk_core` when `was_backed` — it REUSES the backup's
//!     `kv_disk_id` (`kv_freshly_spilled == false`), and the surviving
//!     `tier=OnDisk` entry keeps that id as its ONLY copy of the KV. Freeing
//!     the blocks before the writer is done lets the writer stream REUSED
//!     block contents into the entry's own restore source → CRC-valid,
//!     wrong-content blob → silently wrong KV on the next restore.
//!   * `RadixTree::insert`'s overwrite path — its `carry_kv` branch hands the
//!     OLD entry's `kv_disk_id` to the NEW entry (the same-prefix re-finalize
//!     write-amplification fix), so the object is NOT unlinked and survives as
//!     the new entry's restorable backup while the old blocks are freed.
//!   * `remove_leaf` / `remove_leaf_inline` — free the blocks with the write
//!     still in flight (the object is unlinked afterwards, but the writer
//!     still reads pool blocks that another session already owns, and the
//!     unlink is declined whenever the content-addressed path is still
//!     referenced).
//!
//! Each test drives the real path and asserts the ORDER of hook fires:
//! `kv_spill_wait(id)` must come BEFORE the block release. Pre-fix every
//! assertion fails with `kv_spill_wait` absent from the log entirely.

use std::sync::{Arc, Mutex};

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DiskId, PrefixEntry, PrefixMeta, RadixTree, ResourceKind, SpillPolicy, TokenId,
};

/// The mock L4's disk id for the backup object (all tests use one node).
const BACKUP_ID: u64 = 7;

type Log = Arc<Mutex<Vec<String>>>;

fn entry_kv(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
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

/// Mock L4 store: the KV spill hook mints `BACKUP_ID` (modelling the zero-copy
/// `enqueue_spill_descriptor`), and every lifecycle hook appends to an ordered
/// log so a test can assert wait-before-free.
fn install_hooks(tree: &RadixTree) -> Log {
    let log: Log = Arc::new(Mutex::new(Vec::new()));

    let l = log.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa| {
        l.lock().unwrap().push("kv_spill".to_string());
        Some(DiskId(BACKUP_ID))
    })));

    let l = log.clone();
    tree.set_kv_spill_wait_hook(Some(Box::new(move |id: DiskId| {
        l.lock().unwrap().push(format!("kv_spill_wait({})", id.0));
    })));

    let l = log.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
        l.lock()
            .unwrap()
            .push(format!("block_release({})", ids.len()));
    })));

    let l = log.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |slots| {
        l.lock()
            .unwrap()
            .push(format!("gdn_release({})", slots.len()));
    })));

    let l = log.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        for id in ids {
            l.lock().unwrap().push(format!("disk_release({})", id.0));
        }
    })));

    log
}

fn snapshot(log: &Log) -> Vec<String> {
    log.lock().unwrap().clone()
}

fn index_of(events: &[String], prefix: &str) -> Option<usize> {
    events.iter().position(|e| e.starts_with(prefix))
}

/// Shared setup: one leaf holding block 100, backed up (zero-copy spill
/// in flight, `kv_disk_id = BACKUP_ID`, blocks STILL resident).
fn backed_leaf(path: &[TokenId]) -> (RadixTree, Log) {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let log = install_hooks(&tree);
    tree.insert(path, entry_kv(path.len(), vec![100]));
    assert!(
        tree.request_backup_forced(path),
        "setup: backup must transition the node to Backed"
    );
    let r = tree.match_prefix_and_lock(path);
    let e = r.entry.clone().expect("setup: entry present after backup");
    assert_eq!(
        e.kv_disk_id,
        Some(DiskId(BACKUP_ID)),
        "setup: node must carry the backup's disk id"
    );
    assert!(
        e.block_refs.iter().any(|l| !l.is_empty()),
        "setup: a Backed node keeps its GPU blocks resident — that is the \
         whole hazard window"
    );
    tree.unlock(&r);
    log.lock().unwrap().clear();
    (tree, log)
}

// ===== site 1: demote of an ALREADY-Backed node (reuses the backup id) =====

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn demote_of_backed_node_waits_for_inflight_backup_spill_before_freeing_blocks() {
    let path: Vec<TokenId> = vec![11, 12, 13, 14];
    let (tree, log) = backed_leaf(&path);

    assert!(
        tree.evict_one_lru(ResourceKind::FaBlocks),
        "the Backed leaf must demote (W2: reuse the disk object, free the GPU copy)"
    );

    let ev = snapshot(&log);
    assert!(
        !ev.iter().any(|e| e == "kv_spill"),
        "sanity (W2): the demote must REUSE the backup object, not re-spill a \
         Backed node — that reuse is exactly why the wait below is required \
         ({ev:?})"
    );
    let wait = index_of(&ev, &format!("kv_spill_wait({BACKUP_ID})"));
    let free = index_of(&ev, "block_release");
    assert!(
        free.is_some(),
        "the demote must free the GPU blocks ({ev:?})"
    );
    let wait = wait.unwrap_or_else(|| {
        panic!(
            "kv_spill_wait({BACKUP_ID}) never fired: the demote reused the \
             backup's (possibly still in-flight) zero-copy object and freed \
             its live blocks unguarded — events: {ev:?}"
        )
    });
    assert!(
        wait < free.unwrap(),
        "kv_spill_wait must precede the block release ({ev:?})"
    );
}

// ===== site 2: `insert`'s overwrite path (carry_kv keeps the object live) =====

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn insert_overwrite_waits_for_inflight_kv_spill_before_releasing_old_blocks() {
    let path: Vec<TokenId> = vec![21, 22, 23, 24];
    let (tree, log) = backed_leaf(&path);

    // Same-prefix re-finalize (temp=0 "Turn 1 then Turn 1 again"): fresh
    // entry, same token_len, no disk ids of its own → the carry_kv branch
    // hands it the OLD entry's kv_disk_id while the old blocks are freed.
    tree.insert(&path, entry_kv(path.len(), vec![200]));

    let r = tree.match_prefix_and_lock(&path);
    let carried = r.entry.clone().expect("entry present after overwrite");
    tree.unlock(&r);
    assert_eq!(
        carried.kv_disk_id,
        Some(DiskId(BACKUP_ID)),
        "precondition for this test's severity: the overwrite CARRIES the old \
         disk id onto the new entry, so the object is not unlinked and its \
         (possibly corrupt) bytes stay restorable"
    );

    let ev = snapshot(&log);
    let free = index_of(&ev, "block_release").unwrap_or_else(|| {
        panic!("the overwrite must release the old entry's blocks — events: {ev:?}")
    });
    let wait = index_of(&ev, &format!("kv_spill_wait({BACKUP_ID})")).unwrap_or_else(|| {
        panic!(
            "kv_spill_wait({BACKUP_ID}) never fired: the overwrite freed the \
             old blocks while the zero-copy writer may still be reading them, \
             and CARRIED the object onto the new entry — events: {ev:?}"
        )
    });
    assert!(
        wait < free,
        "kv_spill_wait must precede the old-block release ({ev:?})"
    );
}

// ===== site 3: `remove_leaf` (hook-firing eviction, demote declined) =====

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn remove_leaf_waits_for_inflight_kv_spill_before_releasing_blocks() {
    let path: Vec<TokenId> = vec![31, 32, 33, 34];
    let (tree, log) = backed_leaf(&path);

    // Make the demote decline so eviction falls through to `remove_leaf`
    // (production analogue: hook declines / spill failed).
    tree.set_kv_spill_hook(None);
    assert!(
        tree.evict_one_lru(ResourceKind::FaBlocks),
        "eviction must reclaim the leaf via remove_leaf"
    );

    let ev = snapshot(&log);
    let free = index_of(&ev, "block_release")
        .unwrap_or_else(|| panic!("remove_leaf must release the blocks — events: {ev:?}"));
    let wait = index_of(&ev, &format!("kv_spill_wait({BACKUP_ID})")).unwrap_or_else(|| {
        panic!(
            "kv_spill_wait({BACKUP_ID}) never fired: remove_leaf returned the \
             blocks to the pool with the zero-copy write still in flight — \
             events: {ev:?}"
        )
    });
    assert!(
        wait < free,
        "kv_spill_wait must precede the block release ({ev:?})"
    );
}

// ===== site 4: `remove_leaf_inline` (blocks handed back to the caller) =====

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn remove_leaf_inline_waits_for_inflight_kv_spill_before_returning_blocks() {
    let path: Vec<TokenId> = vec![41, 42, 43, 44];
    let (tree, log) = backed_leaf(&path);

    tree.set_kv_spill_hook(None);
    let evicted = tree
        .evict_one_lru_inline(ResourceKind::FaBlocks)
        .expect("inline eviction must reclaim the leaf via remove_leaf_inline");
    assert!(
        !evicted.block_ids.is_empty(),
        "the inline path hands the freed blocks back to the caller"
    );

    let ev = snapshot(&log);
    // The inline path fires NO block_release (the caller frees under its own
    // coord lock), so the guarantee is that the wait happened before this
    // function returned the ids the caller is about to free.
    assert!(
        index_of(&ev, &format!("kv_spill_wait({BACKUP_ID})")).is_some(),
        "kv_spill_wait({BACKUP_ID}) never fired: remove_leaf_inline handed the \
         caller blocks the zero-copy writer may still be reading — events: {ev:?}"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
