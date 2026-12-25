// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D2 (Wave B, commit B4) — TTL-mandatory, budget-capped pin primitive.
//!
//! Covers `RadixTree::pin_with_ttl`/`unpin`/`expire_pins` and the lazy
//! sweep hook wired into `pick_lru_path`/`evict_one_gdn_from_chain`.
//!
//! Scope note: this wave lands the `laiath-cache` primitive ONLY. No
//! `laiath-engine` caller exists yet (Wave C wires session verbs on top
//! once a handle→token-path mapping exists), so `d2_no_pin_registered_
//! leaves_eviction_untouched` is the D9 neutrality proof for the
//! zero-caller case that is the only one reachable in production today.

use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{PinOutcome, PrefixEntry, PrefixMeta, RadixTree, ResourceKind};

fn make_entry(token_len: usize, blocks: Vec<BlockId>, kv_bytes: usize) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, ..Default::default() },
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

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_pin_expiry_downgrades_to_pin_none_without_evicting() {
    let tree = RadixTree::new();
    tree.insert(&[1, 2], make_entry(2, vec![10], 100));
    tree.set_pin_budget_bytes(1000);

    let bytes_before = tree.pinned_bytes_for_test();
    let outcome = tree.pin_with_ttl(&[1, 2], Duration::from_millis(10));
    assert_eq!(outcome, PinOutcome::Pinned);
    assert_eq!(
        tree.pin_state_for_test(&[1, 2]),
        Some(PrefixMeta::PIN_GPU_RESIDENT)
    );

    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(tree.expire_pins(), 1);

    assert_eq!(tree.pin_state_for_test(&[1, 2]), Some(PrefixMeta::PIN_NONE));
    // Entry still exists in the tree (downgrade, not eviction).
    let r = tree.match_prefix_and_lock(&[1, 2]);
    assert!(r.entry.is_some(), "expiry must not evict the entry");
    tree.unlock(&r);
    assert_eq!(tree.pinned_bytes_for_test(), bytes_before);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_over_budget_pin_is_rejected_not_partially_applied() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    tree.insert(&[2], make_entry(1, vec![20], 100));
    // Budget covers exactly one 100-byte entry, not two.
    tree.set_pin_budget_bytes(150);

    let outcome1 = tree.pin_with_ttl(&[1], Duration::from_secs(10));
    assert_eq!(outcome1, PinOutcome::Pinned);
    let bytes_after_first = tree.pinned_bytes_for_test();
    assert_eq!(bytes_after_first, 100);

    let outcome2 = tree.pin_with_ttl(&[2], Duration::from_secs(10));
    assert_eq!(
        outcome2,
        PinOutcome::OverBudget { requested: 100, pinned: 100, budget: 150 }
    );

    // Second entry's pin state must be untouched.
    assert_eq!(tree.pin_state_for_test(&[2]), Some(PrefixMeta::PIN_NONE));
    // Accounting unchanged from after the first pin (no partial charge).
    assert_eq!(tree.pinned_bytes_for_test(), bytes_after_first);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_unconfigured_budget_rejects_every_pin() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    // A ZERO-byte entry: `0 + 0 > 0` is false, so a comparison-only budget
    // check would let this one sneak past the fail-closed guarantee.
    tree.insert(&[2], make_entry(1, vec![20], 0));
    // No `set_pin_budget_bytes` call — budget stays 0.

    let outcome = tree.pin_with_ttl(&[1], Duration::from_secs(10));
    assert_eq!(
        outcome,
        PinOutcome::OverBudget { requested: 100, pinned: 0, budget: 0 }
    );
    assert_eq!(tree.pin_state_for_test(&[1]), Some(PrefixMeta::PIN_NONE));

    let zero = tree.pin_with_ttl(&[2], Duration::from_secs(10));
    assert_eq!(
        zero,
        PinOutcome::OverBudget { requested: 0, pinned: 0, budget: 0 },
        "unconfigured budget must reject even a zero-byte entry"
    );
    assert_eq!(tree.pin_state_for_test(&[2]), Some(PrefixMeta::PIN_NONE));

    assert_eq!(tree.pinned_bytes_for_test(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_repin_refreshes_ttl_without_double_charging() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    tree.set_pin_budget_bytes(1000);

    let outcome1 = tree.pin_with_ttl(&[1], Duration::from_millis(20));
    assert_eq!(outcome1, PinOutcome::Pinned);
    let bytes_after_first = tree.pinned_bytes_for_test();

    let outcome2 = tree.pin_with_ttl(&[1], Duration::from_secs(10));
    assert_eq!(outcome2, PinOutcome::Refreshed);
    assert_eq!(tree.pinned_bytes_for_test(), bytes_after_first, "must not double-charge");

    // The refreshed (longer) TTL must survive past the original short one.
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(tree.expire_pins(), 0, "refreshed TTL must not have expired");
    assert_eq!(
        tree.pin_state_for_test(&[1]),
        Some(PrefixMeta::PIN_GPU_RESIDENT)
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_refresh_reconciles_byte_charge_on_a_real_grow_and_shrink_delta() {
    // Locks in the F2 reconcile arithmetic (radix.rs pin_with_ttl refresh
    // branch) with an ACTUAL non-zero delta in both directions -- the two
    // other refresh tests hold byte size constant at 100->100, so a sign
    // inversion in the fetch_add/fetch_sub delta logic would not fail them.
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    tree.set_pin_budget_bytes(1000);
    assert_eq!(tree.pin_with_ttl(&[1], Duration::from_secs(10)), PinOutcome::Pinned);
    assert_eq!(tree.pinned_bytes_for_test(), 100);

    // Re-finalize at the same exact path with a LARGER entry (simulating
    // the insert-overwrite drift F2 self-heals), then refresh: the charge
    // must grow by the delta (250 - 100 = 150), not stay at 100 or jump to
    // 250 + 100.
    tree.insert(&[1], make_entry(1, vec![20], 250));
    assert_eq!(tree.pin_with_ttl(&[1], Duration::from_secs(10)), PinOutcome::Refreshed);
    assert_eq!(tree.pinned_bytes_for_test(), 250, "grow delta must be reconciled exactly");

    // Re-finalize again with a SMALLER entry, refresh again: the charge
    // must shrink by the delta (250 - 40 = 210), not underflow or stick at
    // the old value.
    tree.insert(&[1], make_entry(1, vec![30], 40));
    assert_eq!(tree.pin_with_ttl(&[1], Duration::from_secs(10)), PinOutcome::Refreshed);
    assert_eq!(tree.pinned_bytes_for_test(), 40, "shrink delta must be reconciled exactly");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_expired_pin_becomes_evictable_again() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    tree.set_pin_budget_bytes(1000);

    // TTL long enough that the negative control below is safely inside it
    // even on a loaded CI box; the post-expiry sleep is 4x the TTL.
    let outcome = tree.pin_with_ttl(&[1], Duration::from_millis(50));
    assert_eq!(outcome, PinOutcome::Pinned);

    // Negative control: while the pin is LIVE, eviction must find no
    // victim. Without this the post-expiry assert below would also pass
    // if `pin_with_ttl` did nothing at all.
    assert!(
        !tree.evict_one_lru(ResourceKind::FaBlocks),
        "a live GPU-resident pin must veto eviction"
    );
    let r = tree.match_prefix_and_lock(&[1]);
    assert!(r.entry.is_some(), "live pin must not have been evicted");
    tree.unlock(&r);

    std::thread::sleep(Duration::from_millis(200));

    // Do NOT call expire_pins() directly — prove the lazy sweep hook
    // inside the eviction path itself fires.
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));

    let r = tree.match_prefix_and_lock(&[1]);
    assert!(r.entry.is_none(), "expired pin must have become evictable");
    tree.unlock(&r);
}

/// F1: `pin_with_ttl` self-sweeps expired pins before checking the budget,
/// so an idle system (no eviction pressure, so no other `expire_pins`
/// caller ever fires) still reclaims budget from a TTL that has already
/// lapsed.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_pin_with_ttl_self_sweeps_expired_pins_on_idle_system() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    tree.insert(&[2], make_entry(1, vec![20], 100));
    // Budget covers exactly one 100-byte entry at a time.
    tree.set_pin_budget_bytes(100);

    let outcome1 = tree.pin_with_ttl(&[1], Duration::from_millis(30));
    assert_eq!(outcome1, PinOutcome::Pinned);

    std::thread::sleep(Duration::from_millis(150));

    // No expire_pins() or eviction attempt here -- idle system, zero
    // memory pressure. Without the F1 self-sweep, this would return
    // OverBudget forever even though [1]'s pin has long since expired.
    let outcome2 = tree.pin_with_ttl(&[2], Duration::from_secs(10));
    assert_eq!(
        outcome2,
        PinOutcome::Pinned,
        "pin_with_ttl must self-sweep the expired pin on [1] before checking budget"
    );
    assert_eq!(tree.pinned_bytes_for_test(), 100);
    assert_eq!(tree.pin_state_for_test(&[1]), Some(PrefixMeta::PIN_NONE));
    assert_eq!(
        tree.pin_state_for_test(&[2]),
        Some(PrefixMeta::PIN_GPU_RESIDENT)
    );
}

/// F2: an insert-overwrite re-finalize at the same token path silently
/// resets `meta.pinned` to `PIN_NONE` on the new `PrefixEntry` (the
/// `PinRecord` still exists and still charges budget). A subsequent
/// `pin_with_ttl` refresh call must self-heal this drift: it must
/// re-assert `PIN_GPU_RESIDENT` and the entry must genuinely survive a
/// later eviction attempt, not merely report `Refreshed`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_refresh_self_heals_pin_state_lost_to_insert_overwrite() {
    let tree = RadixTree::new();
    tree.insert(&[1, 2], make_entry(2, vec![10], 100));
    tree.set_pin_budget_bytes(1000);

    let outcome1 = tree.pin_with_ttl(&[1, 2], Duration::from_secs(10));
    assert_eq!(outcome1, PinOutcome::Pinned);
    assert_eq!(
        tree.pin_state_for_test(&[1, 2]),
        Some(PrefixMeta::PIN_GPU_RESIDENT)
    );

    // Simulate a routine re-finalize at the SAME exact token path: this
    // installs a brand-new PrefixEntry whose meta.pinned defaults to
    // PIN_NONE, even though the PinRecord for [1, 2] still exists.
    tree.insert(&[1, 2], make_entry(2, vec![20], 100));
    assert_eq!(
        tree.pin_state_for_test(&[1, 2]),
        Some(PrefixMeta::PIN_NONE),
        "insert-overwrite drops pin state on the fresh entry (the bug this test guards against)"
    );

    // The caller, believing the pin is still active, refreshes it.
    let outcome2 = tree.pin_with_ttl(&[1, 2], Duration::from_secs(10));
    assert_eq!(outcome2, PinOutcome::Refreshed);
    assert_eq!(
        tree.pin_state_for_test(&[1, 2]),
        Some(PrefixMeta::PIN_GPU_RESIDENT),
        "Refreshed must self-heal meta.pinned back to PIN_GPU_RESIDENT"
    );

    // Real proof: the entry must not be evictable after the self-heal.
    assert!(
        !tree.evict_one_lru(ResourceKind::FaBlocks),
        "self-healed pin must genuinely veto eviction"
    );
    let r = tree.match_prefix_and_lock(&[1, 2]);
    assert!(r.entry.is_some(), "self-healed pin must not have been evicted");
    tree.unlock(&r);
}

/// F3: a non-`Tier::Resident` entry (e.g. `kv_bytes == gdn_bytes == 0`)
/// must be rejected with `NotResident` even under a real, nonzero budget
/// -- it must not be pinnable for free.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_non_resident_entry_rejected_even_under_real_budget() {
    let tree = RadixTree::new();
    tree.insert(
        &[1],
        PrefixEntry {
            token_len: 1,
            meta: PrefixMeta {
                kv_bytes: 0,
                gdn_bytes: 0,
                tier: laiath_cache::radix::Tier::OnDisk,
                ..Default::default()
            },
            block_refs: vec![Vec::new()],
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
    tree.set_pin_budget_bytes(1000);

    let outcome = tree.pin_with_ttl(&[1], Duration::from_secs(10));
    assert_eq!(outcome, PinOutcome::NotResident);
    assert_eq!(tree.pin_state_for_test(&[1]), Some(PrefixMeta::PIN_NONE));
    assert_eq!(tree.pinned_bytes_for_test(), 0);
    assert_eq!(tree.pin_count_for_test(), 0);
}

/// F4: `unpin` must recover budget for a `PinRecord` whose underlying
/// entry has since been evicted out from under it (e.g. a race between
/// `pin_with_ttl` returning `Pinned` and an eviction path removing the
/// entry) -- it must not require the entry to still exist.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_unpin_recovers_budget_after_entry_evicted_out_from_under_pin() {
    let tree = RadixTree::new();
    tree.insert(&[1], make_entry(1, vec![10], 100));
    tree.set_pin_budget_bytes(1000);
    let bytes_before_pin = tree.pinned_bytes_for_test();
    assert_eq!(bytes_before_pin, 0);

    let outcome = tree.pin_with_ttl(&[1], Duration::from_secs(10));
    assert_eq!(outcome, PinOutcome::Pinned);
    assert_eq!(tree.pinned_bytes_for_test(), 100);

    // Simulate the F4 race: the entry is removed from the tree via a
    // direct tree operation WITHOUT going through `unpin`/`expire_pins`
    // (which would otherwise keep the `pins` registry in sync). Dropping
    // `meta.pinned` directly mirrors what an eviction path does to an
    // entry right before removing its node, bypassing the `pins`
    // registry entirely -- exactly the race F4 guards against.
    assert!(tree.set_pinned(&[1], false));
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    let r = tree.match_prefix_and_lock(&[1]);
    assert!(r.entry.is_none(), "entry must actually be gone from the tree");
    tree.unlock(&r);

    // The PinRecord for [1] is now stale (its entry no longer exists),
    // but unpin must still find + remove it and recover the budget.
    assert!(
        tree.unpin(&[1]),
        "unpin must find & remove the stale PinRecord even though the entry is gone"
    );
    assert_eq!(tree.pinned_bytes_for_test(), bytes_before_pin);
    assert_eq!(tree.pin_count_for_test(), 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d2_no_pin_registered_leaves_eviction_untouched() {
    let tree = RadixTree::new();
    // Two leaves, [1] inserted first (older) then [2] (newer). Zero pins
    // ever registered anywhere in this test — D9 neutrality guard.
    tree.insert(&[1], make_entry(1, vec![10], 100));
    let r = tree.match_prefix_and_lock(&[1]);
    tree.unlock(&r);
    tree.insert(&[2], make_entry(1, vec![20], 100));
    let r = tree.match_prefix_and_lock(&[2]);
    tree.unlock(&r);

    // Same behavior as plain B1 RawLruPolicy: LRU-oldest ([1]) evicted first.
    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    let r1 = tree.match_prefix_and_lock(&[1]);
    assert!(r1.entry.is_none(), "LRU-oldest entry must be evicted first");
    tree.unlock(&r1);
    let r2 = tree.match_prefix_and_lock(&[2]);
    assert!(r2.entry.is_some(), "newer entry must survive");
    tree.unlock(&r2);

    assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
