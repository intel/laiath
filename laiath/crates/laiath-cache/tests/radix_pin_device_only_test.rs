// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! docs/architecture/adr-pin-device-only.md — `PinMode::DeviceOnly` (hard
//! pin): the entry must stay `Tier::Resident`, vetoing T1 (device -> host
//! demote) IN ADDITION to T3/delete (which `PinMode::FastHierarchy` already
//! vetoes today, unchanged — see `radix_pin_ttl_budget_test.rs` /
//! `radix_host_demote_test.rs` for that existing coverage).
//!
//! Harness modeled on `radix_host_demote_test.rs` (host-hook set) and
//! `radix_pin_ttl_budget_test.rs` (pin/budget accessors).

use std::collections::HashSet;
use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DemoteOutcome, DiskId, HostBlobId, PinMode, PinOutcome, PrefixEntry, PrefixMeta, RadixTree,
    Tier, TokenId,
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

/// Same shape as `radix_host_demote_test.rs::install_hooks`, minus the
/// counters this file doesn't need: block_release, disk_release, kv_spill
/// (disk fallback), kv_host_spill (fake host store, always accepts).
fn install_hooks(tree: &RadixTree) {
    tree.set_block_release_hook(Some(Box::new(move |_ids: &HashSet<BlockId>, _mtp| {})));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));
    let next_disk_id = std::sync::Mutex::new(0u64);
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = next_disk_id.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(DiskId(id))
    })));
    tree.set_host_release_hook(Some(Box::new(move |_ids| {})));
    let next_host_id = std::sync::Mutex::new(0u64);
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = next_host_id.lock().unwrap();
        let id = *n;
        *n += 1;
        Some(HostBlobId(id))
    })));
}

// -----------------------------------------------------------------------
// 1. A device-only pin request on a HostResident entry is refused with
//    NotResident, not silently accepted (§3).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn device_only_pin_declines_on_hostresident_entry() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![1, 2, 3];
    tree.insert(&tokens, make_fa_entry(3, vec![100, 101]));
    assert_eq!(
        tree.demote_path_kv_to_host(&tokens, false),
        DemoteOutcome::Demoted
    );
    {
        let r = tree.match_prefix_and_lock(&tokens);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::HostResident);
        tree.unlock(&r);
    }

    let outcome = tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly);
    assert_eq!(outcome, PinOutcome::NotResident);
}

// -----------------------------------------------------------------------
// 2. Contrast test: a soft (FastHierarchy) pin still lets T1 succeed
//    (regression guard, unchanged pre-existing behavior); a hard
//    (DeviceOnly) pin on a Resident entry vetoes T1 and the entry stays
//    Resident.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn fast_hierarchy_pin_allows_t1_device_only_pin_vetoes_t1() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let soft_tokens: Vec<TokenId> = vec![1, 1, 1];
    tree.insert(&soft_tokens, make_fa_entry(3, vec![10, 11]));
    assert_eq!(
        tree.pin_with_ttl_mode(&soft_tokens, Duration::from_secs(60), PinMode::FastHierarchy),
        PinOutcome::Pinned
    );
    assert_eq!(
        tree.demote_path_kv_to_host(&soft_tokens, false),
        DemoteOutcome::Demoted,
        "soft pin must not veto T1 (pre-existing §5.3(c) behavior, unchanged)"
    );
    {
        let r = tree.match_prefix_and_lock(&soft_tokens);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::HostResident);
        tree.unlock(&r);
    }

    let hard_tokens: Vec<TokenId> = vec![2, 2, 2];
    tree.insert(&hard_tokens, make_fa_entry(3, vec![20, 21]));
    assert_eq!(
        tree.pin_with_ttl_mode(&hard_tokens, Duration::from_secs(60), PinMode::DeviceOnly),
        PinOutcome::Pinned
    );
    assert_eq!(
        tree.demote_path_kv_to_host(&hard_tokens, false),
        DemoteOutcome::Pinned,
        "device-only pin MUST veto T1"
    );
    {
        let r = tree.match_prefix_and_lock(&hard_tokens);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Resident, "hard-pinned entry must never leave Resident");
        assert!(!e.block_refs.is_empty());
        tree.unlock(&r);
    }
}

// -----------------------------------------------------------------------
// 3. The two pin-budget caps are separate: a generous combined budget
//    with a tight device-only budget still refuses the device-only
//    request while a same-size soft pin succeeds.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn device_only_budget_enforced_separately_from_combined_budget() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(5); // smaller than the 10-byte entry

    let tokens: Vec<TokenId> = vec![3, 3, 3];
    tree.insert(&tokens, make_fa_entry(3, vec![30, 31]));

    let outcome = tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly);
    assert!(
        matches!(outcome, PinOutcome::OverBudget { .. }),
        "device-only pin must respect its own separate budget: {outcome:?}"
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 0);
    // The combined budget must be untouched by the rejected device-only
    // attempt (no partial charge).
    assert_eq!(tree.pinned_bytes_for_test(), 0);

    // A same-size soft pin on a DIFFERENT entry succeeds under the
    // generous combined budget (it never touches device_pin_budget_bytes).
    let soft_tokens: Vec<TokenId> = vec![4, 4, 4];
    tree.insert(&soft_tokens, make_fa_entry(3, vec![40, 41]));
    assert_eq!(
        tree.pin_with_ttl_mode(&soft_tokens, Duration::from_secs(60), PinMode::FastHierarchy),
        PinOutcome::Pinned
    );
}

// -----------------------------------------------------------------------
// 4. `set_device_pin_budget_bytes` defaults to 0 (fail-closed): even a
//    trivially small entry is refused until an operator opts in.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn device_only_pin_fails_closed_when_budget_unconfigured() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    // set_device_pin_budget_bytes deliberately NOT called -> stays 0.

    let tokens: Vec<TokenId> = vec![5, 5, 5];
    tree.insert(&tokens, make_fa_entry(3, vec![50, 51]));

    let outcome = tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly);
    assert!(matches!(outcome, PinOutcome::OverBudget { budget: 0, .. }));
}

// -----------------------------------------------------------------------
// 5. TTL expiry reverts a device-only pin to PIN_NONE (not silently to the
//    soft PIN_GPU_RESIDENT state), and uncharges device_pinned_bytes.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn device_only_pin_ttl_expiry_reverts_to_none_and_uncharges_device_budget() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![6, 6, 6];
    tree.insert(&tokens, make_fa_entry(3, vec![60, 61]));

    assert_eq!(
        tree.pin_with_ttl_mode(&tokens, Duration::from_millis(10), PinMode::DeviceOnly),
        PinOutcome::Pinned
    );
    assert_eq!(
        tree.pin_state_for_test(&tokens),
        Some(PrefixMeta::PIN_DEVICE_ONLY)
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 10);

    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(tree.expire_pins(), 1);

    assert_eq!(tree.pin_state_for_test(&tokens), Some(PrefixMeta::PIN_NONE));
    assert_eq!(tree.device_pinned_bytes_for_test(), 0);
    assert_eq!(tree.pinned_bytes_for_test(), 0);

    // Downgrade, not eviction: the entry still exists and T1 now succeeds.
    assert_eq!(
        tree.demote_path_kv_to_host(&tokens, false),
        DemoteOutcome::Demoted
    );
}

// -----------------------------------------------------------------------
// 6. `unpin` uncharges device_pinned_bytes too.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn unpin_uncharges_device_budget() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![7, 7, 7];
    tree.insert(&tokens, make_fa_entry(3, vec![70, 71]));
    assert_eq!(
        tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly),
        PinOutcome::Pinned
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 10);

    assert!(tree.unpin(&tokens));
    assert_eq!(tree.device_pinned_bytes_for_test(), 0);
    assert_eq!(tree.pin_state_for_test(&tokens), Some(PrefixMeta::PIN_NONE));
}

// -----------------------------------------------------------------------
// 7. G-1 regression: re-pinning an already soft-pinned path with
//    PinMode::DeviceOnly must actually upgrade it (charge the device
//    budget, flip meta.pinned to PIN_DEVICE_ONLY) — not silently
//    `Refreshed` while leaving it soft-pinned and T1-demotable.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn repin_upgrades_soft_pin_to_device_only_and_charges_device_budget() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![8, 8, 8];
    tree.insert(&tokens, make_fa_entry(3, vec![80, 81]));

    assert_eq!(
        tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::FastHierarchy),
        PinOutcome::Pinned
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 0);

    assert_eq!(
        tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly),
        PinOutcome::Refreshed
    );
    assert_eq!(
        tree.pin_state_for_test(&tokens),
        Some(PrefixMeta::PIN_DEVICE_ONLY),
        "re-pin with a different mode must actually take effect, not silently keep the old mode"
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 10, "upgrade must charge the device budget");
    assert_eq!(tree.pinned_bytes_for_test(), 10, "combined budget charge must not double-count");

    // The upgrade must be real: T1 is now vetoed.
    assert_eq!(
        tree.demote_path_kv_to_host(&tokens, false),
        DemoteOutcome::Pinned,
        "after the upgrade, T1 must be vetoed like any other device-only pin"
    );

    // Downgrade back to soft: device budget uncharged, T1 allowed again.
    assert_eq!(
        tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::FastHierarchy),
        PinOutcome::Refreshed
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 0);
    assert_eq!(
        tree.demote_path_kv_to_host(&tokens, false),
        DemoteOutcome::Demoted
    );
}

// -----------------------------------------------------------------------
// 8. G-1: an upgrade attempt that would exceed the device budget is
//    refused with OverBudget, and the entry stays soft-pinned (no partial
//    charge, no silent downgrade of the request).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn repin_upgrade_over_device_budget_is_refused_and_leaves_soft_pin_intact() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(5); // smaller than the 10-byte entry

    let tokens: Vec<TokenId> = vec![9, 9, 9];
    tree.insert(&tokens, make_fa_entry(3, vec![90, 91]));

    assert_eq!(
        tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::FastHierarchy),
        PinOutcome::Pinned
    );

    let outcome = tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly);
    assert!(matches!(outcome, PinOutcome::OverBudget { .. }), "{outcome:?}");
    assert_eq!(
        tree.pin_state_for_test(&tokens),
        Some(PrefixMeta::PIN_GPU_RESIDENT),
        "a refused upgrade must leave the pre-existing soft pin untouched"
    );
    assert_eq!(tree.device_pinned_bytes_for_test(), 0);
}

// -----------------------------------------------------------------------
// 9. Internal-node device-only veto: mirrors test 2 but for an internal
//    (has-children) node, exercising demote_internal_kv_to_host_core's
//    gather-stage + write-lock re-check device-only veto directly.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn device_only_pin_vetoes_t1_on_internal_node() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    // W1-wedge shape: insert a parent then a child so the parent's own
    // entry becomes an internal (has-children) node.
    let parent: Vec<TokenId> = vec![10, 10];
    let child: Vec<TokenId> = vec![10, 10, 11];
    tree.insert(&parent, make_fa_entry(2, vec![100, 101]));
    tree.insert(&child, make_fa_entry(3, vec![110]));

    assert_eq!(
        tree.pin_with_ttl_mode(&parent, Duration::from_secs(60), PinMode::DeviceOnly),
        PinOutcome::Pinned
    );

    assert_eq!(
        tree.demote_path_kv_to_host(&parent, false),
        DemoteOutcome::Pinned,
        "device-only pin must veto T1 on an internal node too"
    );

    let r = tree.match_prefix_and_lock(&parent);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident, "hard-pinned internal node must never leave Resident");
    assert!(!e.block_refs.is_empty());
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 10. G-2 regression: `Tier::Backed` is device-resident too (live GPU
//     copy + a durable disk copy) and must be accepted for a device-only
//     pin, not rejected as `NotResident` the way `OnDisk`/`HostResident`
//     correctly are.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn device_only_pin_accepts_backed_tier() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![11, 11, 11];
    tree.insert(&tokens, make_fa_entry(3, vec![120, 121]));
    assert!(tree.request_backup_forced(&tokens), "forced backup must succeed");
    {
        let r = tree.match_prefix_and_lock(&tokens);
        assert_eq!(r.entry.as_ref().unwrap().meta.tier, Tier::Backed);
        tree.unlock(&r);
    }

    let outcome = tree.pin_with_ttl_mode(&tokens, Duration::from_secs(60), PinMode::DeviceOnly);
    assert_eq!(
        outcome,
        PinOutcome::Pinned,
        "a Backed (still device-resident) entry must be accepted for a device-only pin: {outcome:?}"
    );

    // And T1 is still vetoed for a Backed device-only-pinned entry.
    assert_eq!(
        tree.demote_path_kv_to_host(&tokens, false),
        DemoteOutcome::Pinned
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
