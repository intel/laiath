// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR `docs/architecture/adr-host-kv-tier.md` — internal-node (non-leaf)
//! host-demote support. Closes the "internal-node case remains open" gap the
//! F-3 fix (`radix_host_tier_pressure_test.rs`) deliberately deferred: until
//! now, `demote_leaf_kv_to_host_core` was the ONLY host-tier T1 core, so an
//! internal node holding KV blocks unreachable via any leaf (the W1-wedge
//! scenario — see `demote_internal_kv_to_disk_core`'s doc) could only ever
//! be host-demoted through the leaf core declining (`!node.is_leaf()`) and
//! falling straight to the disk tier, never reaching `HostResident`.
//!
//! Harness modeled on `radix_demote_path_test.rs`'s
//! `internal_node_demotes_preserving_children_and_gdn` (the existing
//! disk-tier internal-node test) — same two-insert setup that turns a
//! finalized leaf into an internal node still holding its own KV+GDN entry
//! — extended with a `KvHostSpillCallback` and driven through
//! `demote_path_kv_to_host` exactly as the disk test drives
//! `demote_path_kv_to_disk`.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::radix::{
    DemoteOutcome, HostBlobId, PinOutcome, PrefixEntry, PrefixMeta, RadixTree, Tier, TokenId,
};
use laiath_cache::memory::BlockId;
use laiath_cache::GdnSlotId;

fn make_mixed_entry(
    token_len: usize,
    blocks: Vec<BlockId>,
    gdn: Vec<(usize, GdnSlotId)>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes: 10, gdn_bytes: 1, ..Default::default() },
        block_refs: vec![blocks],
        gdn_slot_ids: gdn,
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

/// Installs a `KvHostSpillCallback` that accepts every offer with a monotone
/// `HostBlobId`, mirroring `radix_host_tier_pressure_test.rs`'s hook.
fn install_host_spill_hook(tree: &RadixTree) -> Arc<Mutex<usize>> {
    let next_id = Arc::new(Mutex::new(0u64));
    let calls = Arc::new(Mutex::new(0usize));
    let n = next_id.clone();
    let c = calls.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        *c.lock().unwrap() += 1;
        let mut g = n.lock().unwrap();
        let id = *g;
        *g += 1;
        Some(HostBlobId(id))
    })));
    calls
}

// -----------------------------------------------------------------------
// 1. W1-wedge internal node -> host-demoted (Tier::HostResident); children
//    and GDN preserved. The core correctness assertion for this feature.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn internal_node_host_demotes_preserving_children_and_gdn() {
    let tree = RadixTree::new();
    let host_calls = install_host_spill_hook(&tree);

    // Turn-1: finalize [1,2,3] holding KV + a GDN snapshot.
    tree.insert(&[1, 2, 3], make_mixed_entry(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    // Turn-2: extend with [1,2,3,4,5] -> [1,2,3] becomes an internal node
    // (still holding its own KV+GDN entry, no leaf anywhere else reaches
    // ITS block ids), [1,2,3,4,5] is the child leaf. This is exactly the
    // W1-wedge shape: [1,2,3]'s KV (blocks 10,11) is unreachable via any
    // leaf once this node is internal.
    tree.insert(
        &[1, 2, 3, 4, 5],
        make_mixed_entry(5, vec![10, 11, 12, 13], vec![(4, GdnSlotId(51))]),
    );
    tree.verify_inv_sync().unwrap();

    let outcome = tree.demote_path_kv_to_host(&[1, 2, 3], /* swa_window_only */ false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    assert_eq!(*host_calls.lock().unwrap(), 1, "host spill hook must fire exactly once");

    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    let e = r.entry.as_ref().expect("internal node entry must survive as a host-KV router");
    assert_eq!(e.meta.tier, Tier::HostResident);
    assert!(e.block_refs.is_empty(), "device KV freed");
    assert!(e.kv_host_id.is_some(), "kv_host_id must be recorded");
    assert!(e.kv_disk_id.is_none(), "no disk write for a fresh (non-Backed) host demote");
    // GDN dimension is completely untouched by a KV-only internal
    // host-demote (this feature's defining property).
    assert_eq!(e.gdn_slot_ids, vec![(2, GdnSlotId(50))]);
    tree.unlock(&r);

    // The node still has children — it stays internal, not a leaf.
    let r2 = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
    let e2 = r2.entry.as_ref().expect("child leaf must survive, untouched");
    assert_eq!(e2.meta.tier, Tier::Resident);
    assert_eq!(e2.block_refs, vec![vec![10, 11, 12, 13]]);
    tree.unlock(&r2);
    tree.verify_inv_sync().unwrap();
}

// -----------------------------------------------------------------------
// 2. Pin divergence (ADR §5.3(c)): a PIN_GPU_RESIDENT internal Backed node
//    is NOT vetoed by T1 host-demote — unlike `demote_path_kv_to_disk`,
//    which returns `Pinned` for the identical setup (see
//    `radix_demote_path_test.rs::pinned_internal_backed_node_via_production_sequence_returns_pinned`).
//    This is the deliberate structural divergence from the disk-tier
//    internal core this task's brief calls out explicitly.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pinned_internal_backed_node_host_demote_is_not_vetoed() {
    let tree = RadixTree::new();
    let host_calls = install_host_spill_hook(&tree);
    // `request_backup_forced` (Resident -> Backed) below needs the DISK
    // spill hook, not the host one -- a "backup" always writes to durable
    // NVMe (§7.2), independent of this test's host-demote feature under
    // test.
    let next_disk_id = Arc::new(Mutex::new(0u64));
    {
        let n = next_disk_id.clone();
        tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            let mut g = n.lock().unwrap();
            let id = *g;
            *g += 1;
            Some(laiath_cache::radix::DiskId(id))
        })));
    }
    tree.set_pin_budget_bytes(1_000_000);

    let p: Vec<TokenId> = vec![9, 9, 9];
    tree.insert(&p, make_mixed_entry(3, vec![500, 501], Vec::new()));

    // Pin while Resident.
    let pin_outcome = tree.pin_with_ttl(&p, Duration::from_secs(60));
    assert_eq!(pin_outcome, PinOutcome::Pinned);

    // Force a backup -> Resident -> Backed. Pin state must survive the
    // metadata copy.
    assert!(tree.request_backup_forced(&p), "forced backup must succeed");
    {
        let r = tree.match_prefix_and_lock(&p);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Backed);
        assert!(e.meta.is_gpu_pinned(), "pin must survive Resident->Backed copy");
        tree.unlock(&r);
    }

    // Extend the prefix so P becomes an internal node.
    tree.insert(&[9, 9, 9, 8, 8], make_mixed_entry(5, vec![500, 501, 502, 503], Vec::new()));
    tree.verify_inv_sync().unwrap();
    {
        let rc = tree.match_prefix_and_lock(&[9, 9, 9, 8, 8]);
        let ec = rc.entry.as_ref().expect("descendant must exist -> P is internal");
        assert_eq!(ec.token_len, 5, "descendant is a distinct, deeper node");
        tree.unlock(&rc);
    }

    // T1 host-demote of a PINNED internal Backed node must SUCCEED
    // (§5.3(c) divergence) -- the disk-tier sibling would return `Pinned`
    // here (see the disk-only counterpart test).
    let outcome = tree.demote_path_kv_to_host(&p, /* swa_window_only */ false);
    assert_eq!(
        outcome,
        DemoteOutcome::Demoted,
        "T1 host-demote must NOT be vetoed by PIN_GPU_RESIDENT (ADR §5.3(c))"
    );
    assert_eq!(*host_calls.lock().unwrap(), 1);

    let r = tree.match_prefix_and_lock(&p);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::HostResident);
    assert!(e.block_refs.is_empty(), "device KV freed");
    assert!(e.kv_host_id.is_some());
    // INV-H2: the Backed entry's durable disk copy survives the host
    // demote (a `Backed` node already had a `kv_disk_id` from the forced
    // backup above).
    assert!(e.kv_disk_id.is_some(), "Backed entry's disk copy must survive (INV-H2)");
    // R4 (radix.rs's flagged most-likely bug class): `pinned` must be
    // carried through this transition, exactly like every other T1/T2
    // rewrite in the ADR.
    assert!(e.meta.is_gpu_pinned(), "pin must survive the Backed->HostResident copy");
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 3. Fall-through guard: with NO host hook installed, an internal-node
//    demote behaves byte-identically to before this fix -- falls through
//    to the disk-tier internal core unchanged.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn internal_node_falls_through_to_disk_when_no_host_hook_installed() {
    let tree = RadixTree::new();
    // Deliberately do NOT install a host hook; install only a disk hook.
    let next_disk_id = Arc::new(Mutex::new(0u64));
    let disk_calls = Arc::new(Mutex::new(0usize));
    {
        let n = next_disk_id.clone();
        let c = disk_calls.clone();
        tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            *c.lock().unwrap() += 1;
            let mut g = n.lock().unwrap();
            let id = *g;
            *g += 1;
            Some(laiath_cache::radix::DiskId(id))
        })));
    }
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));

    tree.insert(&[1, 2, 3], make_mixed_entry(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    tree.insert(
        &[1, 2, 3, 4, 5],
        make_mixed_entry(5, vec![10, 11, 12, 13], vec![(4, GdnSlotId(51))]),
    );
    tree.verify_inv_sync().unwrap();

    let outcome = tree.demote_path_kv_to_host(&[1, 2, 3], /* swa_window_only */ false);
    assert_eq!(outcome, DemoteOutcome::Demoted);
    assert_eq!(*disk_calls.lock().unwrap(), 1, "no host hook -> falls through to the disk hook");

    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    let e = r.entry.as_ref().expect("internal node entry must survive as a disk-KV router");
    assert_eq!(e.meta.tier, Tier::OnDisk, "no host hook installed -> falls through to disk tier");
    assert!(e.block_refs.is_empty());
    assert!(e.kv_disk_id.is_some());
    assert_eq!(e.gdn_slot_ids, vec![(2, GdnSlotId(50))]);
    tree.unlock(&r);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
