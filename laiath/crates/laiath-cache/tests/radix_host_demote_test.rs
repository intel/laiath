// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR `docs/architecture/adr-host-kv-tier.md` §3.3/§8 Wave 3 — tests for the
//! new T1 host-spill path: `RadixTree::demote_path_kv_to_host` /
//! `demote_leaf_kv_to_host_core`, `KvHostSpillCallback`/`HostReleaseCallback`
//! hook wiring, and `kv_host_id_at`.
//!
//! Harness modeled on `radix_demote_path_test.rs` (full hook set), extended
//! with the host-spill/host-release pair.

use std::collections::HashSet;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DemoteOutcome, DiskId, HostBlobId, PinOutcome, PrefixEntry, PrefixMeta, RadixTree, Tier,
    TokenId,
};

fn make_fa_entry(token_len: usize, blocks: Vec<BlockId>) -> PrefixEntry {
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

/// Standard hook set: block_release (records released ids), disk_release
/// (counts fires — should stay 0 in every host-success test), kv_spill (disk
/// fallback, so a declined host spill still resolves), kv_host_spill (fake
/// store: accepts everything unless `host_declines` is set, monotone
/// `HostBlobId`), host_release (counts fires).
struct Hooks {
    released_blocks: Arc<Mutex<Vec<BlockId>>>,
    disk_release_count: Arc<Mutex<usize>>,
    host_release_count: Arc<Mutex<usize>>,
    host_spill_count: Arc<Mutex<usize>>,
    disk_spill_count: Arc<Mutex<usize>>,
    host_declines: Arc<Mutex<bool>>,
}

fn install_hooks(tree: &RadixTree) -> Hooks {
    let released_blocks = Arc::new(Mutex::new(Vec::<BlockId>::new()));
    let rb = released_blocks.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp| {
        rb.lock().unwrap().extend(ids.iter().copied());
    })));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));

    let disk_release_count = Arc::new(Mutex::new(0usize));
    let drc = disk_release_count.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        if !ids.is_empty() {
            *drc.lock().unwrap() += 1;
        }
    })));

    let disk_spill_count = Arc::new(Mutex::new(0usize));
    let dsc = disk_spill_count.clone();
    let next_disk_id = Arc::new(Mutex::new(0u64));
    let ndi = next_disk_id.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = ndi.lock().unwrap();
        let id = *n;
        *n += 1;
        *dsc.lock().unwrap() += 1;
        Some(DiskId(id))
    })));

    let host_release_count = Arc::new(Mutex::new(0usize));
    let hrc = host_release_count.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        if !ids.is_empty() {
            *hrc.lock().unwrap() += 1;
        }
    })));

    let host_spill_count = Arc::new(Mutex::new(0usize));
    let hsc = host_spill_count.clone();
    let next_host_id = Arc::new(Mutex::new(0u64));
    let nhi = next_host_id.clone();
    let host_declines = Arc::new(Mutex::new(false));
    let hd = host_declines.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        *hsc.lock().unwrap() += 1;
        if *hd.lock().unwrap() {
            return None;
        }
        let mut n = nhi.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(HostBlobId(id))
    })));

    Hooks {
        released_blocks,
        disk_release_count,
        host_release_count,
        host_spill_count,
        disk_spill_count,
        host_declines,
    }
}

// -----------------------------------------------------------------------
// 1. Basic success: leaf demotes to HostResident, block_refs freed,
//    kv_host_bytes charged, kv_host_id set, disk path never touched.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn leaf_demotes_to_host_resident_with_host_bytes_and_freed_blocks() {
    let tree = RadixTree::new();
    let hooks = install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![1, 2, 3];
    tree.insert(&tokens, make_fa_entry(3, vec![100, 101]));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    assert_eq!(*hooks.host_spill_count.lock().unwrap(), 1);
    assert_eq!(*hooks.disk_spill_count.lock().unwrap(), 0, "disk path must not fire on host success");
    assert_eq!(*hooks.disk_release_count.lock().unwrap(), 0, "no disk object was ever written");
    assert_eq!(*hooks.host_release_count.lock().unwrap(), 0, "the host blob is live, not released");

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().expect("node must survive as a host-resident router");
    assert_eq!(e.meta.tier, Tier::HostResident);
    assert!(e.block_refs.is_empty(), "device blocks freed");
    assert!(e.mtp_block_refs.is_empty());
    assert_eq!(e.kv_host_id, Some(HostBlobId(0)));
    assert_eq!(e.meta.kv_host_bytes, 10, "kv_bytes moved to kv_host_bytes");
    assert_eq!(e.meta.kv_bytes, 0);
    tree.unlock(&r);

    let released: HashSet<BlockId> = hooks.released_blocks.lock().unwrap().iter().copied().collect();
    assert_eq!(released, [100, 101].into_iter().collect());
}

// -----------------------------------------------------------------------
// 2. No host hook installed -> falls through to the existing direct
//    disk-demote path unchanged.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn no_host_hook_falls_through_to_disk_demote_unchanged() {
    let tree = RadixTree::new();
    // Install everything EXCEPT the host hooks.
    let released_blocks = Arc::new(Mutex::new(Vec::<BlockId>::new()));
    let rb = released_blocks.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp| {
        rb.lock().unwrap().extend(ids.iter().copied());
    })));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| Some(DiskId(42)))));

    let tokens: Vec<TokenId> = vec![9, 8, 7];
    tree.insert(&tokens, make_fa_entry(3, vec![200, 201]));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk, "no host hook -> falls to disk tier, not host");
    assert!(e.kv_host_id.is_none());
    assert_eq!(e.kv_disk_id, Some(DiskId(42)));
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 3. Host store declines (budget refused, hook returns None) -> falls
//    through to the disk path; the entry ends up OnDisk, not HostResident.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_store_decline_falls_through_to_disk_demote() {
    let tree = RadixTree::new();
    let hooks = install_hooks(&tree);
    *hooks.host_declines.lock().unwrap() = true;

    let tokens: Vec<TokenId> = vec![4, 5, 6];
    tree.insert(&tokens, make_fa_entry(3, vec![300, 301]));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    assert_eq!(*hooks.host_spill_count.lock().unwrap(), 1, "host hook was tried");
    assert_eq!(*hooks.disk_spill_count.lock().unwrap(), 1, "and then fell through to disk");

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.kv_host_id.is_none());
    assert!(e.kv_disk_id.is_some());
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 4. §5.3(c): T1 is NOT vetoed by PIN_GPU_RESIDENT, and the pin SURVIVES the
//    rewrite (§6.4/R4 — the opposite discipline from ref_count, which must
//    reset).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pinned_entry_still_host_demotes_and_pin_survives_the_rewrite() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![1, 1, 1];
    tree.insert(&tokens, make_fa_entry(3, vec![400, 401]));

    let pin_outcome = tree.pin_with_ttl(&tokens, Duration::from_secs(60));
    assert_eq!(pin_outcome, PinOutcome::Pinned);

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(
        outcome,
        DemoteOutcome::Demoted,
        "PIN_GPU_RESIDENT must NOT veto T1 host demote (ADR §5.3(c))"
    );

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::HostResident);
    assert!(e.block_refs.is_empty());
    assert!(e.kv_host_id.is_some());
    assert!(e.meta.is_gpu_pinned(), "pin must survive the T1 entry rewrite");
    assert!(e.meta.kv_host_bytes > 0, "kv_host_bytes must be charged");
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 5. ref_count is reset to 0 on the swap (R4's OTHER half — must NOT be
//    carried through, unlike `pinned`).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ref_count_resets_to_zero_on_host_demote() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![2, 2, 2];
    let mut entry = make_fa_entry(3, vec![500, 501]);
    entry.meta.ref_count = AtomicU32::new(0);
    tree.insert(&tokens, entry);

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    // `match_prefix_and_lock` itself bumps `ref_count` by 1 (it IS the lock),
    // so the post-demote baseline observable through the public API is 1,
    // not 0 — the assertion this test actually cares about is that the
    // OLD entry's ref_count was NOT carried into the swap (it would show up
    // as an inflated count here if it had been).
    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.ref_count.load(std::sync::atomic::Ordering::Relaxed), 1);
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 5b. Lost race at the write-lock re-check: a concurrent lock lands DURING
//     the host-spill hook (which runs with no node lock held, mirroring the
//     disk core's F-2 TOCTOU window). The freshly-written host blob must be
//     released via `HostReleaseCallback`, not orphaned, and the entry must
//     stay untouched (Resident, no `kv_host_id`).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn lock_landing_inside_the_host_spill_hook_declines_and_releases_the_fresh_blob() {
    let tree = Arc::new(RadixTree::new());
    let hooks = install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![6, 6, 7];
    tree.insert(&tokens, make_fa_entry(3, vec![950, 951]));

    let weak = Arc::downgrade(&tree);
    let racer_tokens = tokens.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        // Stands in for a concurrent `match_prefix_and_lock` landing mid-spill
        // (bumps `ref_count`, which the write-lock re-check consults).
        let t = weak.upgrade().expect("tree alive on the calling thread");
        let locked = t.match_prefix_and_lock(&racer_tokens);
        assert!(locked.entry.is_some());
        std::mem::forget(locked); // deliberately leave it locked for this call
        Some(HostBlobId(999))
    })));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    // The leaked lock (ref_count/lock_ref both now 1) also fails the disk
    // path's own `is_evictable()` gate, so the fallthrough correctly
    // declines too — this test is about the host write-lock re-check firing
    // `HostReleaseCallback`, not about which outcome the disk fallback picks.
    assert_eq!(
        outcome,
        DemoteOutcome::Declined,
        "host write-lock re-check must lose the race, and the disk fallback \
         must independently decline on the same now-locked node"
    );

    assert_eq!(
        *hooks.host_release_count.lock().unwrap(),
        1,
        "the freshly-written host blob must be released on a lost race, not orphaned"
    );
}

// -----------------------------------------------------------------------
// 6. INV-H2: a `Backed` entry keeps its `kv_disk_id` across the host demote
//    (free metadata flip later, per §7.2).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn backed_entry_keeps_kv_disk_id_across_host_demote() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![3, 3, 3];
    tree.insert(
        &tokens,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta { kv_bytes: 10, tier: Tier::Backed, ..Default::default() },
            block_refs: vec![vec![600, 601]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: Some(DiskId(77)),
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        },
    );

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::HostResident);
    assert_eq!(e.kv_disk_id, Some(DiskId(77)), "INV-H2: disk copy survives host demote");
    assert!(e.kv_host_id.is_some());
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 6b. `mtp_block_refs` is NOT emptied by the host demote when the entry is
//     `mtp_filled` — it mirrors the disk core's identical conditional
//     verbatim (`radix.rs:3965-3969`): a load-bearing FA block-count/layout
//     record for restore, not a live device reference (which is what
//     `block_refs` is, and which correctly IS emptied). A non-MTP entry
//     still ends up with an empty `mtp_block_refs`, same as before.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mtp_block_refs_preserved_when_mtp_filled_and_empty_otherwise() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    let mtp_tokens: Vec<TokenId> = vec![4, 4, 4];
    tree.insert(
        &mtp_tokens,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
            block_refs: vec![vec![10, 11]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: true,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: vec![10, 11],
        },
    );

    let outcome = tree.demote_path_kv_to_host(&mtp_tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let r = tree.match_prefix_and_lock(&mtp_tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::HostResident);
    assert!(e.block_refs.is_empty(), "INV-H1: live device blocks are freed");
    assert_eq!(
        e.mtp_block_refs,
        vec![10, 11],
        "mtp_block_refs must be PRESERVED (load-bearing restore layout record), not emptied"
    );
    tree.unlock(&r);

    // Non-MTP entry: mtp_block_refs stays empty (unchanged from before).
    let non_mtp_tokens: Vec<TokenId> = vec![5, 4, 4];
    tree.insert(&non_mtp_tokens, make_fa_entry(3, vec![20, 21]));
    let outcome2 = tree.demote_path_kv_to_host(&non_mtp_tokens, false);
    assert_eq!(outcome2, DemoteOutcome::Demoted);
    let r2 = tree.match_prefix_and_lock(&non_mtp_tokens);
    let e2 = r2.entry.as_ref().unwrap();
    assert!(e2.mtp_block_refs.is_empty(), "non-MTP entry: mtp_block_refs stays empty");
    tree.unlock(&r2);
}

// -----------------------------------------------------------------------
// 7. `kv_host_id_at` resolves the exact boundary node, mirroring
//    `kv_disk_id_at` (§6.5(4) boundary-keying prerequisite for Wave 4).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kv_host_id_at_resolves_the_boundary_node() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![8, 8, 8];
    tree.insert(&tokens, make_fa_entry(3, vec![700, 701]));

    assert_eq!(tree.kv_host_id_at(&tokens), None, "not yet host-resident");
    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let id = tree.kv_host_id_at(&tokens).expect("host id must resolve at the exact node");
    let r = tree.match_prefix_and_lock(&tokens);
    assert_eq!(Some(id), r.entry.as_ref().unwrap().kv_host_id);
    tree.unlock(&r);

    assert_eq!(tree.kv_host_id_at(&[9, 9, 9]), None, "unrelated path resolves to nothing");
}

// -----------------------------------------------------------------------
// 8. No hooks at all -> DemoteOutcome::NoOffload (byte-identical to
//    pre-Wave-3, since `demote_path_kv_to_disk` itself declines).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn no_hooks_at_all_returns_no_offload() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = vec![5, 5, 5];
    tree.insert(&tokens, make_fa_entry(3, vec![800, 801]));

    let outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(outcome, DemoteOutcome::NoOffload);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident);
    tree.unlock(&r);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
