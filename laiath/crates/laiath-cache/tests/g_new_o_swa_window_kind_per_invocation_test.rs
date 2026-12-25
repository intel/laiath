// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! G-NEW-O regression guard: the SWA-window-only selector handed to the KV
//! spill hook must be PER-INVOCATION, not ambient process-global state.
//!
//! Pre-fix, `RadixTree` carried a process-global `kv_spill_swa_window_only:
//! Arc<AtomicBool>` that `request_backup_swa_window_forced` `store(true)`'d for
//! the duration of its call and `store(false)`'d on return, and the installed
//! hook `load(Acquire)`'d it. Because the hook is invoked from more than one
//! thread in production (the `laiath-standalone-backup-drain` detached thread
//! and the Wave-C `cache_session_verbs::ensure_demote_worker` demote-queue
//! thread both reach it, and F-1's clone-Arc-out-then-drop-guard change means
//! the hook no longer runs under the radix hook mutex, WIDENING the window),
//! any concurrent non-SWA spill landing inside that window read `true` and
//! produced a `DiskKind::KvSwaWindow` SWA-only blob where the FA-full
//! `gather_window_slices` blob was intended — a wasted spill plus a guaranteed
//! restore MISS (cold recompute) via the reader's `want_kind` check.
//!
//! The fix threads the kind as the 4th `KvSpillCallback` argument and deletes
//! the flag. Note the fix is TYPE-LEVEL: with no shared flag left to read,
//! there is no longer any expressible way for one call's kind to leak into
//! another's, and reverting it cannot compile against this test. This test
//! pins the *behavior* (which value each concurrent invocation observes) on top
//! of that; it is the direct post-fix translation of the pre-fix repro, which
//! failed with `observed = [([1,2,3], true), ([4,5,6], true)]`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DemoteOutcome, DiskId, PrefixEntry, PrefixMeta, RadixTree, SpillPolicy, Tier, TokenId,
};

/// KV-only Resident entry (no GDN) — the shape the P7 SWA publish backs up.
/// `(token path, swa_window_only)` observed per hook invocation.
type Observed = Vec<(Vec<TokenId>, bool)>;

fn kv_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta {
            kv_bytes: 10,
            gdn_bytes: 0,
            tier: Tier::Resident,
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

/// The SWA driver path (`[1,2,3]`) and a concurrent background forced backup
/// (`[4,5,6]`) overlap in time; each hook invocation must see its OWN kind.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn g_new_o_concurrent_spill_sees_own_swa_window_kind() {
    let mut tree = RadixTree::new();
    // WriteThrough on both pools so neither backup is policy-declined.
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);

    // (token path, swa_window_only observed by the hook) per invocation.
    let observed: Arc<Mutex<Observed>> = Arc::new(Mutex::new(Vec::new()));
    // Rendezvous: the background thread only starts its backup once the driver
    // thread is INSIDE the SWA hook (i.e. mid-publish). Pre-fix this is exactly
    // the interval in which the global flag read `true`.
    let gate = Arc::new(Barrier::new(2));

    let obs_hook = Arc::clone(&observed);
    let gate_hook = Arc::clone(&gate);
    let next_id = AtomicU64::new(1);
    tree.set_kv_spill_hook(Some(Box::new(
        move |_blocks, path, _mtp, swa_window_only| {
            obs_hook
                .lock()
                .unwrap()
                .push((path.to_vec(), swa_window_only));
            if path == [1, 2, 3] {
                // Driver's SWA publish: release the background thread, then stay
                // inside the hook so its spill is guaranteed to overlap.
                gate_hook.wait();
                std::thread::sleep(Duration::from_millis(300));
            }
            Some(DiskId(next_id.fetch_add(1, Ordering::Relaxed)))
        },
    )));

    tree.insert(&[1, 2, 3], kv_entry(3, vec![10, 11]));
    tree.insert(&[4, 5, 6], kv_entry(3, vec![20, 21]));

    let tree = Arc::new(tree);

    let driver = {
        let tree = Arc::clone(&tree);
        std::thread::spawn(move || tree.request_backup_swa_window_forced(&[1, 2, 3]))
    };
    let background = {
        let tree = Arc::clone(&tree);
        let gate = Arc::clone(&gate);
        std::thread::spawn(move || {
            gate.wait();
            tree.request_backup_forced(&[4, 5, 6])
        })
    };
    assert!(driver.join().unwrap_or_else(|_| panic!("joined thread panicked")), "driver SWA-window backup must succeed");
    assert!(
        background.join().unwrap_or_else(|_| panic!("joined thread panicked")),
        "concurrent background forced backup must succeed"
    );

    let obs = observed.lock().unwrap().clone();
    assert_eq!(obs.len(), 2, "both backups must have reached the hook: {obs:?}");

    let driver_obs = obs
        .iter()
        .find(|(p, _)| p.as_slice() == [1, 2, 3])
        .expect("driver invocation missing");
    assert!(
        driver_obs.1,
        "request_backup_swa_window_forced must pass swa_window_only=true"
    );

    let bg_obs = obs
        .iter()
        .find(|(p, _)| p.as_slice() == [4, 5, 6])
        .expect("background invocation missing");
    assert!(
        !bg_obs.1,
        "G-NEW-O: a concurrent non-SWA spill observed swa_window_only=true \
         (leaked from the overlapping SWA publish) -> it would emit a \
         DiskKind::KvSwaWindow blob where FA-full was intended, guaranteeing a \
         restore miss. Observed: {obs:?}"
    );
}

/// The eviction/demote path is the other production hook caller; it must always
/// request the FA-full blob, never SWA-window-only.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn g_new_o_demote_path_requests_fa_full_blob() {
    let mut tree = RadixTree::new();
    tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);

    let observed: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
    let obs_hook = Arc::clone(&observed);
    let next_id = AtomicU64::new(1);
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, swa_window_only| {
        obs_hook.lock().unwrap().push(swa_window_only);
        Some(DiskId(next_id.fetch_add(1, Ordering::Relaxed)))
    })));
    tree.set_block_release_hook(Some(Box::new(move |_ids, _mtp| {})));

    tree.insert(&[7, 8, 9], kv_entry(3, vec![30, 31]));

    // Demote the (never-backed) leaf's KV to disk — the eviction-side hook call.
    let outcome = tree.demote_path_kv_to_disk(&[7, 8, 9]);
    assert_eq!(
        outcome,
        DemoteOutcome::Demoted,
        "expected a KV demote to fire the spill hook"
    );

    let obs = observed.lock().unwrap().clone();
    assert!(!obs.is_empty(), "demote must have reached the KV spill hook");
    assert!(
        obs.iter().all(|&swa| !swa),
        "demote/eviction must pass swa_window_only=false (FA-full blob): {obs:?}"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
