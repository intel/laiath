// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Issue 507: with the off-thread spill deferral on (the engine turns it on
//! for a discrete GPU), no copying spill hook (GDN host/disk spill, KV
//! host/disk spill) runs on a thread other than the bound device-op thread.
//! Off-thread callers (plan-hint release, cache-session demote, backup) only
//! queue the spill; the device-op thread runs it in
//! `RadixTree::drain_deferred_device_ops`. Every hook records the thread it
//! ran on, so the tests assert the thread id directly.

use std::collections::HashSet;
use std::sync::{mpsc, Arc, Mutex};
use std::thread::ThreadId;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DemoteOutcome, DiskId, HostBlobId, PathRefOutcome, PrefixEntry, PrefixMeta, RadixTree, TokenId,
};
use laiath_cache::GdnSlotId;

type Seen = Arc<Mutex<Vec<(&'static str, ThreadId)>>>;
type Released = Arc<Mutex<HashSet<u32>>>;

fn entry(token_len: usize, blocks: Vec<BlockId>, gdn: &[(usize, u32)]) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, gdn_bytes: gdn.len() * 90, ..Default::default() },
        block_refs: vec![blocks],
        gdn_slot_ids: gdn.iter().map(|&(p, s)| (p, GdnSlotId(s))).collect(),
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

/// Release hooks (no copy) plus the four copying spill hooks, each recording
/// `(hook, thread)`. `kv_host` decides whether the KV host-spill hook is set.
fn install(tree: &RadixTree, kv_host: bool) -> (Seen, Released) {
    let seen: Seen = Default::default();
    let released: Released = Default::default();
    tree.set_block_release_hook(Some(Box::new(|_ids, _mtp| {})));
    let r = released.clone();
    tree.set_gdn_release_hook(Some(Box::new(move |ids| {
        r.lock().unwrap().extend(ids.iter().map(|s| s.0));
    })));
    tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
    tree.set_host_release_hook(Some(Box::new(|_ids| {})));
    let s = seen.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
        s.lock().unwrap().push(("kv_disk", std::thread::current().id()));
        Some(DiskId(1))
    })));
    if kv_host {
        let s = seen.clone();
        tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
            s.lock().unwrap().push(("kv_host", std::thread::current().id()));
            Some(HostBlobId(1))
        })));
    }
    let s = seen.clone();
    tree.set_gdn_host_spill_hook(Some(Box::new(move |slots, _p, positions| {
        s.lock().unwrap().push(("gdn_host", std::thread::current().id()));
        positions.iter().zip(slots).map(|(&p, sl)| (p, HostBlobId(100 + u64::from(sl.0)))).collect()
    })));
    let s = seen.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _p, positions| {
        s.lock().unwrap().push(("gdn_disk", std::thread::current().id()));
        positions.iter().zip(slots).map(|(&p, sl)| (p, DiskId(100 + u64::from(sl.0)))).collect()
    })));
    (seen, released)
}

/// Binds a second thread as the device-op thread, runs `off_thread` on the
/// test thread while that thread waits, then lets the bound thread drain.
/// Returns the bound thread's id and the number of ops it drained.
fn with_device_thread(tree: &RadixTree, off_thread: impl FnOnce()) -> (ThreadId, usize) {
    std::thread::scope(|sc| {
        let (bound_tx, bound_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let h = sc.spawn(move || {
            assert!(tree.bind_device_op_thread());
            bound_tx.send(std::thread::current().id()).unwrap();
            go_rx.recv().unwrap();
            tree.drain_deferred_device_ops()
        });
        let id = bound_rx.recv().unwrap();
        off_thread();
        go_tx.send(()).unwrap();
        (id, h.join().unwrap())
    })
}

/// `[1,2]` is an internal node (two children) holding GDN slot 100; the
/// plan's leaf `[1,2,3,4]` holds slot 200.
fn internal_node_tree(tree: &RadixTree) -> Vec<TokenId> {
    tree.insert(&[1, 2], entry(2, vec![10], &[(2, 100)]));
    tree.insert(&[1, 2, 3, 4], entry(4, vec![20], &[(4, 200)]));
    tree.insert(&[1, 2, 5, 6], entry(4, vec![30], &[(4, 300)]));
    let path: Vec<TokenId> = vec![1, 2, 3, 4];
    assert_eq!(tree.acquire_path_refs(&path, 1), PathRefOutcome::Applied { nodes: 2 });
    path
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn offthread_release_strip_runs_on_device_thread() {
    let tree = RadixTree::new();
    tree.set_defer_offthread_device_ops(true);
    let (seen, released) = install(&tree, true);
    let path = internal_node_tree(&tree);
    let me = std::thread::current().id();

    let (dev, ran) = with_device_thread(&tree, || {
        let r = tree.release_path_refs(&path, 1);
        assert_eq!((r.nodes, r.freed, r.gdn_stripped, r.gdn_strip_deferred), (2, 1, 0, 1));
        assert!(seen.lock().unwrap().is_empty(), "no spill hook ran off the device thread");
        assert_eq!(tree.deferred_device_ops_len(), 1);
        let rel = released.lock().unwrap();
        assert!(rel.contains(&200), "the leaf is freed now (no copy)");
        assert!(!rel.contains(&100), "the internal node keeps its slot until the drain");
    });

    assert_eq!(ran, 1);
    assert_ne!(dev, me);
    let s = seen.lock().unwrap();
    assert!(s.iter().any(|(h, _)| *h == "gdn_host"), "the strip spilled on the drain: {s:?}");
    assert!(s.iter().all(|(_, t)| *t == dev), "every spill ran on the device thread: {s:?}");
    assert!(released.lock().unwrap().contains(&100), "slot released after the swap");
    assert_eq!(tree.deferred_device_ops_len(), 0);
    assert_eq!(tree.offthread_device_op_entries(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn stale_deferred_strip_is_a_noop() {
    let tree = RadixTree::new();
    tree.set_defer_offthread_device_ops(true);
    tree.set_pin_budget_bytes(1 << 20);
    let (seen, released) = install(&tree, true);
    let path = internal_node_tree(&tree);

    let (_dev, ran) = with_device_thread(&tree, || {
        let r = tree.release_path_refs(&path, 1);
        assert_eq!(r.gdn_strip_deferred, 1);
        // The internal node is referenced again before the driver drains.
        assert_eq!(tree.acquire_path_refs(&[1, 2], 3), PathRefOutcome::Applied { nodes: 1 });
    });

    assert_eq!(ran, 1);
    assert!(seen.lock().unwrap().is_empty(), "re-referenced node: no spill");
    assert!(!released.lock().unwrap().contains(&100), "slot kept");
}

/// A plan hint that takes the internal node again between the deferred release
/// and the drain (tier 1: session ref; tier 2: session ref plus p2 hint) keeps
/// its GDN snapshot: the drain runs the op but strips nothing.
fn stale_hint_reacquire_keeps_snapshot(tier: u8) {
    let tree = RadixTree::new();
    tree.set_defer_offthread_device_ops(true);
    tree.set_pin_budget_bytes(1 << 20);
    let (seen, released) = install(&tree, true);
    let path = internal_node_tree(&tree);

    let (_dev, ran) = with_device_thread(&tree, || {
        let r = tree.release_path_refs(&path, 1);
        assert_eq!(r.gdn_strip_deferred, 1);
        assert_eq!(tree.acquire_path_refs(&[1, 2], tier), PathRefOutcome::Applied { nodes: 1 });
    });

    assert_eq!(ran, 1);
    assert!(seen.lock().unwrap().is_empty(), "tier {tier} hint holds the node: no spill");
    assert!(!released.lock().unwrap().contains(&100), "slot kept");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn stale_deferred_strip_skipped_when_tier1_hint_reacquires() {
    stale_hint_reacquire_keeps_snapshot(1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn stale_deferred_strip_skipped_when_tier2_hint_reacquires() {
    stale_hint_reacquire_keeps_snapshot(2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn offthread_demote_and_backup_run_on_device_thread() {
    let tree = RadixTree::new();
    tree.set_defer_offthread_device_ops(true);
    let (seen, _released) = install(&tree, true);
    tree.insert(&[7, 8, 9], entry(3, vec![40, 41], &[]));
    tree.insert(&[20, 21], entry(2, vec![50], &[]));

    let (dev, ran) = with_device_thread(&tree, || {
        assert_eq!(tree.demote_path_kv_to_host(&[7, 8, 9], false), DemoteOutcome::Deferred);
        assert!(!tree.request_backup_forced(&[20, 21]), "nothing backed off the device thread");
        assert!(seen.lock().unwrap().is_empty());
        assert_eq!(tree.deferred_device_ops_len(), 2);
    });

    assert_eq!(ran, 2);
    let s = seen.lock().unwrap();
    assert!(s.iter().any(|(h, _)| *h == "kv_host"), "host demote ran: {s:?}");
    assert!(s.iter().any(|(h, _)| *h == "kv_disk"), "backup ran: {s:?}");
    assert!(s.iter().all(|(_, t)| *t == dev), "every spill ran on the device thread: {s:?}");
    assert_eq!(tree.offthread_device_op_entries(), 0);

    // Disk-only tree (no KV host hook): the disk demote defers the same way.
    let disk = RadixTree::new();
    disk.set_defer_offthread_device_ops(true);
    let (dseen, _r) = install(&disk, false);
    disk.insert(&[7, 8, 9], entry(3, vec![40, 41], &[]));
    let (ddev, dran) = with_device_thread(&disk, || {
        assert_eq!(disk.demote_path_kv_to_host(&[7, 8, 9], false), DemoteOutcome::Deferred);
        assert!(dseen.lock().unwrap().is_empty());
    });
    assert_eq!(dran, 1);
    let ds = dseen.lock().unwrap();
    assert!(ds.iter().any(|(h, _)| *h == "kv_disk"), "disk demote ran: {ds:?}");
    assert!(ds.iter().all(|(_, t)| *t == ddev));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn deferral_off_keeps_the_inline_spill() {
    // Default (integrated GPU, or no engine): a bound thread changes nothing.
    let tree = RadixTree::new();
    let (seen, released) = install(&tree, true);
    let path = internal_node_tree(&tree);
    let me = std::thread::current().id();

    let (_dev, ran) = with_device_thread(&tree, || {
        let r = tree.release_path_refs(&path, 1);
        assert_eq!((r.freed, r.gdn_stripped, r.gdn_strip_deferred), (1, 1, 0));
        assert_eq!(tree.demote_path_kv_to_host(&[1, 2, 5, 6], false), DemoteOutcome::Demoted);
    });

    assert_eq!(ran, 0);
    assert!(released.lock().unwrap().contains(&100));
    let s = seen.lock().unwrap();
    assert!(!s.is_empty() && s.iter().all(|(_, t)| *t == me), "inline on the caller: {s:?}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
