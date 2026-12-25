// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR `docs/architecture/adr-host-kv-tier.md` §6.1/§5.3/§5.2/§8 Wave 4 —
//! tests for the T2 KV-object restore-from-host swap
//! (`RadixTree::restore_kv_entry_on_match_from_host`), the widened pin gate
//! (`pin_with_ttl` admitting `Tier::HostResident`), and the T3 host-pressure
//! selector (`RadixTree::demote_coldest_host_kv_to_disk`).
//!
//! Harness modeled on `radix_host_demote_test.rs` (Wave 3) and
//! `radix_pin_ttl_budget_test.rs` (D2 pin primitive) — no GPU required, this
//! crate is pure metadata/bookkeeping.

use std::time::Duration;

use laiath_cache::radix::{
    DemoteOutcome, DiskId, HostBlobId, HostKvBlobKind, PinOutcome, PrefixEntry, PrefixMeta,
    RadixTree, SwaWindowId, Tier, TokenId,
};

fn make_entry(
    token_len: usize,
    tier: Tier,
    kv_bytes: usize,
    kv_host_bytes: usize,
    kv_disk_id: Option<DiskId>,
    kv_host_id: Option<HostBlobId>,
) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, kv_host_bytes, tier, ..Default::default() },
        block_refs: Vec::new(),
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        gdn_host_ids: Vec::new(),
        kv_disk_id,
        kv_host_id,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    }
}

// ---------------------------------------------------------------------
// T2: restore_kv_entry_on_match_from_host
// ---------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn restore_from_host_swaps_to_resident_and_returns_host_id_to_release() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = vec![1, 2, 3];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 42, None, Some(HostBlobId(7))),
    );

    let r = tree.match_prefix_and_lock(&tokens);
    let released = tree.restore_kv_entry_on_match_from_host(&r, vec![vec![900, 901]], 55);
    tree.unlock(&r);
    assert_eq!(
        released,
        Some(HostBlobId(7)),
        "must return the superseded host id for the caller to release"
    );

    let r2 = tree.match_prefix_and_lock(&tokens);
    let e = r2.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident, "no surviving kv_disk_id -> plain Resident");
    assert_eq!(e.block_refs, vec![vec![900, 901]], "freshly scattered blocks installed");
    assert_eq!(e.meta.kv_bytes, 55);
    assert_eq!(e.meta.kv_host_bytes, 0, "kv_host_bytes must go back to 0 (device KV bytes now)");
    assert!(e.kv_host_id.is_none(), "host blob consumed");
    tree.unlock(&r2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn restore_from_host_with_surviving_disk_id_lands_backed_and_keeps_it() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = vec![4, 5, 6];
    // INV-H2: a Backed-then-host-demoted entry keeps its kv_disk_id.
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 42, Some(DiskId(99)), Some(HostBlobId(8))),
    );

    let r = tree.match_prefix_and_lock(&tokens);
    let released = tree.restore_kv_entry_on_match_from_host(&r, vec![vec![10, 11]], 20);
    tree.unlock(&r);
    assert_eq!(released, Some(HostBlobId(8)));

    let r2 = tree.match_prefix_and_lock(&tokens);
    let e = r2.entry.as_ref().unwrap();
    assert_eq!(
        e.meta.tier,
        Tier::Backed,
        "surviving kv_disk_id -> Backed (GPU + disk both hold KV), not plain Resident"
    );
    assert_eq!(e.kv_disk_id, Some(DiskId(99)), "disk copy must NOT be dropped/released here");
    assert!(e.kv_host_id.is_none());
    tree.unlock(&r2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn restore_from_host_wrong_tier_declines() {
    let tree = RadixTree::new();
    let tokens: Vec<TokenId> = vec![7, 7, 7];
    tree.insert(&tokens, make_entry(3, Tier::Resident, 10, 0, None, None));

    let r = tree.match_prefix_and_lock(&tokens);
    let released = tree.restore_kv_entry_on_match_from_host(&r, vec![vec![1, 2]], 5);
    tree.unlock(&r);
    assert_eq!(released, None, "a Resident entry is not a valid host-restore source");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn restore_from_host_pin_survives_the_swap() {
    let tree = RadixTree::new();
    tree.set_pin_budget_bytes(1_000_000);
    let tokens: Vec<TokenId> = vec![8, 8, 8];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 30, None, Some(HostBlobId(3))),
    );
    // Pin the HostResident entry directly via the meta bit (pin_with_ttl
    // itself is exercised separately below; this test isolates the T2 swap's
    // OWN carry-through behavior).
    {
        let r = tree.match_prefix_and_lock(&tokens);
        r.entry
            .as_ref()
            .unwrap()
            .meta
            .pinned
            .store(PrefixMeta::PIN_GPU_RESIDENT, std::sync::atomic::Ordering::Relaxed);
        tree.unlock(&r);
    }

    let r = tree.match_prefix_and_lock(&tokens);
    let _ = tree.restore_kv_entry_on_match_from_host(&r, vec![vec![1]], 5);
    tree.unlock(&r);

    let r2 = tree.match_prefix_and_lock(&tokens);
    assert!(
        r2.entry.as_ref().unwrap().meta.is_gpu_pinned(),
        "pin must survive the T1-then-T2 round trip (§5.3(a) F2 carry-through)"
    );
    tree.unlock(&r2);
}

// ---------------------------------------------------------------------
// Gap register (adr-host-kv-tier.md, "Gap-register entries carried forward
// from round 5", entry 2): the host-source restore path (`state.rs`'s
// `restore_kv_entry_from_host` -> `restore_kv_entry_node_common`'s
// `from_host` branch) carries an UNSTATED assumption that a `HostResident`
// entry's `kv_host_bytes` field exactly equals what `kv_bytes` should
// become once restored to `Resident` — i.e. the entire `kv_host_bytes`
// charge is attributable to the KV dimension being restored, with no
// possibility of a mismatch. Round 5 found this is the "same exposure
// that existed before the `host_bytes` split, not newly introduced by
// it" — true by construction (every producer of `kv_host_bytes` sets it
// to exactly the KV blob's byte size, nothing else ever writes that
// field) but never had a test PROVING the invariant holds across an
// actual T1-then-T2 round trip.
//
// This test drives the REAL T1 demote (`demote_path_kv_to_host`, not a
// hand-built `HostResident` fixture) with a distinctive, non-round
// `kv_bytes` value so a mismatch would be detectable, then restores (T2)
// and asserts the round trip is byte-EXACT. It also carries a separate,
// distinct `gdn_host_bytes`/`gdn_host_ids` charge on the same entry
// (mirroring `radix_wave5_gdn_host_tier_test.rs`'s
// `mixed_charge_entry_gdn_then_kv_demote_each_touch_only_their_own_dimension`
// pattern) to prove the KV-only restore never reads or corrupts the GDN
// dimension's charge — the thing that makes the unstated assumption safe
// post-split.
// ---------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn host_restore_round_trip_is_byte_exact_and_leaves_gdn_dimension_untouched() {
    let tree = RadixTree::new();
    let next_host_id = std::sync::Arc::new(std::sync::Mutex::new(0u64));
    let nhi = next_host_id.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = nhi.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(HostBlobId(id))
    })));

    let tokens: Vec<TokenId> = vec![50, 51, 52];
    let original_kv_bytes = 12345usize; // distinctive, non-round -> a mismatch is detectable
    let gdn_host_bytes = 777usize; // distinct value on a separate dimension
    let mut entry = PrefixEntry {
        token_len: 3,
        meta: PrefixMeta { kv_bytes: original_kv_bytes, ..Default::default() },
        block_refs: vec![vec![1, 2]],
        gdn_slot_ids: Vec::new(),
        page_size: 64,
        mtp_filled: false,
        gdn_disk_ids: Vec::new(),
        // Hand-set (bypassing the not-yet-relevant GDN host-spill path,
        // same discipline as `radix_wave3_audit_gaps_test.rs`'s G-3 test)
        // purely to prove the KV-only restore leaves this dimension alone.
        gdn_host_ids: vec![(0usize, HostBlobId(999))],
        kv_disk_id: None,
        kv_host_id: None,
        swa_window_ids: Vec::new(),
        mtp_block_refs: Vec::new(),
    };
    entry.meta.gdn_host_bytes = gdn_host_bytes;
    tree.insert(&tokens, entry);

    // T1: real host-demote, not a hand-built HostResident fixture.
    let t1_outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(t1_outcome, DemoteOutcome::Demoted);
    {
        let r = tree.match_prefix_and_lock(&tokens);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::HostResident);
        assert_eq!(e.meta.kv_bytes, 0, "device kv_bytes zeroed by the demote");
        assert_eq!(
            e.meta.kv_host_bytes, original_kv_bytes,
            "T1 must set kv_host_bytes to exactly the original kv_bytes"
        );
        assert_eq!(
            e.meta.gdn_host_bytes, gdn_host_bytes,
            "T1 (KV-only demote) must carry the GDN dimension's host charge through unchanged"
        );
        assert_eq!(e.gdn_host_ids, vec![(0usize, HostBlobId(999))], "GDN host ids untouched");
        tree.unlock(&r);
    }

    // T2: restore from host, passing `kv_bytes` explicitly (mirrors
    // `state.rs::restore_kv_entry_from_host`'s `bytes.len()` of the actual
    // fetched blob) — under the invariant this test locks in, that value
    // must equal the pre-restore entry's `kv_host_bytes`.
    let r = tree.match_prefix_and_lock(&tokens);
    let released = tree.restore_kv_entry_on_match_from_host(&r, vec![vec![10, 11]], original_kv_bytes);
    tree.unlock(&r);
    assert!(released.is_some(), "T2 must succeed and return the superseded host id");

    let r2 = tree.match_prefix_and_lock(&tokens);
    let e = r2.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident);
    assert_eq!(
        e.meta.kv_bytes, original_kv_bytes,
        "Gap-register #2: the T1-then-T2 round trip must be byte-EXACT — kv_bytes must \
         come back to precisely its original value, not merely some non-zero value"
    );
    assert_eq!(e.meta.kv_host_bytes, 0, "kv_host_bytes must go back to 0 (device KV bytes now)");
    assert_eq!(
        e.meta.gdn_host_bytes, gdn_host_bytes,
        "Gap-register #2: the KV-only restore must leave the GDN dimension's host charge \
         COMPLETELY untouched — proving the two dimensions are independent post-split, which \
         is what makes the unstated kv_bytes==kv_host_bytes assumption safe"
    );
    assert_eq!(
        e.gdn_host_ids,
        vec![(0usize, HostBlobId(999))],
        "GDN host ids must survive the KV-only restore unchanged"
    );
    tree.unlock(&r2);
}

// ---------------------------------------------------------------------
// Pin semantics (§5.3(a)): pin_with_ttl admits HostResident.
// ---------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pin_with_ttl_succeeds_on_host_resident_and_charges_kv_host_bytes() {
    let tree = RadixTree::new();
    tree.set_pin_budget_bytes(1_000_000);
    let tokens: Vec<TokenId> = vec![9, 9, 9];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 123, None, Some(HostBlobId(1))),
    );

    let before = tree.pinned_bytes_for_test();
    let outcome = tree.pin_with_ttl(&tokens, Duration::from_secs(60));
    assert_eq!(outcome, PinOutcome::Pinned, "HostResident must be pinnable (ADR §5.3(a))");
    assert_eq!(
        tree.pinned_bytes_for_test() - before,
        123,
        "pin budget must charge kv_host_bytes, not zero (the free-pin gap §3.2 closes)"
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pin_with_ttl_still_rejects_ondisk_as_not_resident() {
    let tree = RadixTree::new();
    tree.set_pin_budget_bytes(1_000_000);
    let tokens: Vec<TokenId> = vec![10, 10, 10];
    tree.insert(
        &tokens,
        make_entry(3, Tier::OnDisk, 0, 0, Some(DiskId(1)), None),
    );
    let outcome = tree.pin_with_ttl(&tokens, Duration::from_secs(60));
    assert_eq!(
        outcome,
        PinOutcome::NotResident,
        "OnDisk must stay unpinnable — only Resident/HostResident satisfy F3"
    );
}

// ---------------------------------------------------------------------
// T3: demote_coldest_host_kv_to_disk
// ---------------------------------------------------------------------

/// `(blob id, kind, path)` per host-to-disk hook call.
type HookCalls = Vec<(u64, HostKvBlobKind, Vec<TokenId>)>;

fn install_host_to_disk_hook(
    tree: &RadixTree,
) -> std::sync::Arc<std::sync::Mutex<HookCalls>> {
    let calls =
        std::sync::Arc::new(std::sync::Mutex::new(HookCalls::new()));
    let c = calls.clone();
    let next_id = std::sync::Arc::new(std::sync::Mutex::new(1000u64));
    tree.set_host_kv_to_disk_hook(Some(Box::new(move |host_id, kind, full_path| {
        c.lock().unwrap().push((host_id.0, kind, full_path.to_vec()));
        let mut n = next_id.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(DiskId(id))
    })));
    calls
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_declines_when_no_host_resident_candidates() {
    let tree = RadixTree::new();
    install_host_to_disk_hook(&tree);
    assert!(!tree.demote_coldest_host_kv_to_disk(), "empty tree -> nothing to demote");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_free_metadata_flip_when_disk_id_survives() {
    let tree = RadixTree::new();
    let host_release_count = std::sync::Arc::new(std::sync::Mutex::new(0usize));
    let hrc = host_release_count.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        if !ids.is_empty() {
            *hrc.lock().unwrap() += 1;
        }
    })));
    let write_calls = install_host_to_disk_hook(&tree);

    let tokens: Vec<TokenId> = vec![1, 2, 3];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 10, Some(DiskId(55)), Some(HostBlobId(1))),
    );
    // G-5 fix: mirror `radix_wave3_audit_gaps_test.rs`'s
    // `t3_host_to_disk_demote_decrements_used_bytes` byte-accounting
    // assertion here too — `used_bytes()` must charge the entry's
    // `kv_host_bytes` while `HostResident` and drop it to 0 once T3 lands the
    // entry on `OnDisk` (an `OnDisk` entry is always zero-charged).
    assert_eq!(tree.used_bytes(), 10, "HostResident entry charges kv_host_bytes to used_bytes()");

    let demoted = tree.demote_coldest_host_kv_to_disk();
    assert!(demoted, "one evictable HostResident candidate must be found and demoted");
    assert_eq!(
        tree.used_bytes(),
        0,
        "T3 (HostResident -> OnDisk) must decrement used_bytes() by the vacating kv_host_bytes"
    );
    assert_eq!(
        write_calls.lock().unwrap().len(),
        0,
        "INV-H2 flip: kv_disk_id already survives -> no disk write, hook never called"
    );
    assert_eq!(*host_release_count.lock().unwrap(), 1, "host blob released either way");

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert_eq!(e.kv_disk_id, Some(DiskId(55)), "kept the SAME disk id (no re-write)");
    assert!(e.kv_host_id.is_none());
    assert_eq!(e.meta.kv_host_bytes, 0);
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_real_write_when_no_disk_id_survives() {
    let tree = RadixTree::new();
    let host_release_count = std::sync::Arc::new(std::sync::Mutex::new(0usize));
    let hrc = host_release_count.clone();
    tree.set_host_release_hook(Some(Box::new(move |ids| {
        if !ids.is_empty() {
            *hrc.lock().unwrap() += 1;
        }
    })));
    let write_calls = install_host_to_disk_hook(&tree);

    let tokens: Vec<TokenId> = vec![4, 5, 6];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 10, None, Some(HostBlobId(2))),
    );
    // G-5 fix: same used_bytes() pattern as the free-flip test above.
    assert_eq!(tree.used_bytes(), 10, "HostResident entry charges kv_host_bytes to used_bytes()");

    let demoted = tree.demote_coldest_host_kv_to_disk();
    assert!(demoted);
    assert_eq!(
        tree.used_bytes(),
        0,
        "T3 (HostResident -> OnDisk) must decrement used_bytes() by the vacating kv_host_bytes"
    );
    let calls = write_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "no surviving disk id -> the write hook must fire exactly once");
    assert_eq!(calls[0].0, 2, "the correct host id was forwarded");
    assert_eq!(
        calls[0].1,
        HostKvBlobKind::KvObject,
        "F-7: a plain (non-window) HostResident entry must forward KvObject, not KvSwaWindow"
    );
    assert_eq!(calls[0].2, tokens, "the full path was forwarded (content-address correctness)");
    assert_eq!(*host_release_count.lock().unwrap(), 1);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.kv_disk_id.is_some(), "the freshly written disk id was installed");
    assert!(e.kv_host_id.is_none());
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_declines_when_write_hook_absent() {
    let tree = RadixTree::new();
    // No `set_host_kv_to_disk_hook` installed at all.
    let tokens: Vec<TokenId> = vec![7, 8, 9];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 10, None, Some(HostBlobId(3))),
    );
    assert!(
        !tree.demote_coldest_host_kv_to_disk(),
        "no disk id survives AND no write hook -> must decline, not corrupt the entry"
    );
    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::HostResident, "entry must be left untouched on decline");
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_declines_pinned_candidate() {
    let tree = RadixTree::new();
    tree.set_pin_budget_bytes(1_000_000);
    install_host_to_disk_hook(&tree);

    let tokens: Vec<TokenId> = vec![1, 1, 2];
    tree.insert(
        &tokens,
        make_entry(3, Tier::HostResident, 0, 10, None, Some(HostBlobId(4))),
    );
    let pin_outcome = tree.pin_with_ttl(&tokens, Duration::from_secs(60));
    assert_eq!(pin_outcome, PinOutcome::Pinned);

    assert!(
        !tree.demote_coldest_host_kv_to_disk(),
        "T3 MUST veto a PIN_GPU_RESIDENT candidate (ADR §5.3(b), opposite of T1)"
    );
    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::HostResident, "pinned entry must be left untouched");
    tree.unlock(&r);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_picks_the_coldest_of_two_candidates() {
    let tree = RadixTree::new();
    install_host_to_disk_hook(&tree);

    let cold: Vec<TokenId> = vec![1, 1, 1];
    let warm: Vec<TokenId> = vec![2, 2, 2];
    tree.insert(&cold, make_entry(3, Tier::HostResident, 0, 10, None, Some(HostBlobId(10))));
    tree.insert(&warm, make_entry(3, Tier::HostResident, 0, 10, None, Some(HostBlobId(20))));

    // Touch `warm` (bumps last_access / hit_count) so it is strictly more
    // recently used than `cold` under the default RawLruPolicy scoring.
    let r = tree.match_prefix_and_lock(&warm);
    tree.unlock(&r);

    let demoted = tree.demote_coldest_host_kv_to_disk();
    assert!(demoted);

    let r_cold = tree.match_prefix_and_lock(&cold);
    let cold_tier = r_cold.entry.as_ref().unwrap().meta.tier;
    tree.unlock(&r_cold);
    let r_warm = tree.match_prefix_and_lock(&warm);
    let warm_tier = r_warm.entry.as_ref().unwrap().meta.tier;
    tree.unlock(&r_warm);

    assert_eq!(cold_tier, Tier::OnDisk, "the COLDER candidate must be the one selected");
    assert_eq!(warm_tier, Tier::HostResident, "the warmer candidate must survive untouched");
}

// ---------------------------------------------------------------------
// G-2 fix regression: a T3 disk-write-back of a WINDOW-ONLY host entry
// (fresh write, not the free-metadata-flip case) must populate the
// resulting `OnDisk` entry's `swa_window_ids` to name the new disk id,
// not silently drop the index the way a stale "this selector never
// requests a window-only write" invariant used to claim was impossible.
// ---------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_fresh_window_only_write_populates_swa_window_ids() {
    let tree = RadixTree::new();
    // T1: accept every host-spill request with a monotone id (models the L4
    // store always having room).
    let next_host_id = std::sync::Arc::new(std::sync::Mutex::new(0u64));
    let nhi = next_host_id.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = nhi.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(HostBlobId(id))
    })));
    // T3's disk-write-back hook — the assertion this test cares about is that
    // the RESULT correctly threads through as a window object, not that this
    // hook itself is told the kind (that is covered by the closure-level
    // wiring in `laiath-engine-base`; this hook just mimics "always write
    // successfully").
    let write_calls = install_host_to_disk_hook(&tree);

    let tokens: Vec<TokenId> = vec![20, 21, 22];
    tree.insert(
        &tokens,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta { kv_bytes: 64, ..Default::default() },
            block_refs: vec![vec![900, 901]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        },
    );

    // T1: host-spill this leaf as a WINDOW-ONLY blob (swa_window_only=true),
    // NOT the FA-full blob.
    let t1_outcome = tree.demote_path_kv_to_host(&tokens, true);
    assert_eq!(t1_outcome, DemoteOutcome::Demoted);
    {
        let r = tree.match_prefix_and_lock(&tokens);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::HostResident);
        assert!(e.kv_disk_id.is_none(), "no surviving disk copy -> T3 below does a FRESH write");
        tree.unlock(&r);
    }

    // T3: no surviving kv_disk_id -> the disk-write-back hook fires a fresh
    // write for a KvSwaWindow-kind blob (G-2 fix: correctly resolved via the
    // `host_kv_blob_kind` side-table populated at the T1 spill above, not
    // guessed).
    let demoted = tree.demote_coldest_host_kv_to_disk();
    assert!(demoted, "the window-only host-resident candidate must be demoted");
    let calls = write_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "the disk-write hook fired exactly once");
    assert_eq!(
        calls[0].1,
        HostKvBlobKind::KvSwaWindow,
        "F-7: a window-only T1 spill must forward KvSwaWindow, not KvObject"
    );

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    let new_disk_id = e.kv_disk_id.expect("the freshly written disk id was installed");
    assert_eq!(
        e.swa_window_ids,
        vec![(tokens.len(), SwaWindowId(new_disk_id.0))],
        "G-2 fix: a fresh window-only disk write must populate swa_window_ids \
         naming the NEW disk id, not silently drop the index"
    );
    tree.unlock(&r);
}

// ---------------------------------------------------------------------
// F-7 negative case (task-done-audit round 3): the mirror image of the
// window-only test above. A fresh KvObject-kind T3 write (T1 spilled with
// `swa_window_only=false`) must leave `swa_window_ids` EMPTY on the
// resulting `OnDisk` entry — the window index is only ever populated when
// the T3-written blob is actually a `KvSwaWindow`.
// ---------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t3_fresh_plain_write_leaves_swa_window_ids_empty() {
    let tree = RadixTree::new();
    let next_host_id = std::sync::Arc::new(std::sync::Mutex::new(0u64));
    let nhi = next_host_id.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = nhi.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(HostBlobId(id))
    })));
    let write_calls = install_host_to_disk_hook(&tree);

    let tokens: Vec<TokenId> = vec![30, 31, 32];
    tree.insert(
        &tokens,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta { kv_bytes: 64, ..Default::default() },
            block_refs: vec![vec![910, 911]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        },
    );

    // T1: host-spill this leaf as the FA-full (NOT window-only) blob.
    let t1_outcome = tree.demote_path_kv_to_host(&tokens, false);
    assert_eq!(t1_outcome, DemoteOutcome::Demoted);

    let demoted = tree.demote_coldest_host_kv_to_disk();
    assert!(demoted, "the plain host-resident candidate must be demoted");
    let calls = write_calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 1, "the disk-write hook fired exactly once");
    assert_eq!(
        calls[0].1,
        HostKvBlobKind::KvObject,
        "F-7: a plain (non-window) T1 spill must forward KvObject, not KvSwaWindow"
    );

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.kv_disk_id.is_some(), "the freshly written disk id was installed");
    assert!(
        e.swa_window_ids.is_empty(),
        "F-7: a KvObject-kind T3 write must NOT populate swa_window_ids, got {:?}",
        e.swa_window_ids
    );
    tree.unlock(&r);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
