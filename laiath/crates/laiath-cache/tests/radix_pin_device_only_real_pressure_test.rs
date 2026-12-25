// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! docs/architecture/adr-pin-device-only.md — real, multi-session,
//! production-pressure validation of `PinMode::DeviceOnly`. Every other
//! device-only pin test in this crate (`radix_pin_device_only_test.rs`)
//! calls `demote_path_kv_to_host` directly, or drives a single entry's T1
//! core in isolation. That proves the veto exists, but NOT that it survives
//! contact with the actual production eviction path multiple concurrent
//! sessions' KV competes over, the way `radix_host_tier_pressure_test.rs`
//! proved the host tier itself does (its own header note: a direct-call
//! test can pass while the real `alloc_n_with_evict -> evict_one_lru_inline`
//! path silently never reaches the code under test — this is exactly the
//! F-3 gap that feature shipped with initially).
//!
//! Harness modeled on `radix_host_tier_pressure_test.rs`'s `build_coord`
//! (real `BlockPool` + paged `RadixTree`, wired the way the engine wires
//! it) — extended with THREE simulated sessions (not two) so the pressure
//! scenario has a genuine choice among multiple real candidates, and one
//! of them is hard-pinned.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{
    DemoteOutcome, HostBlobId, PinMode, PinOutcome, PrefixEntry, PrefixMeta, RadixTree,
    SpillPolicy, Tier, TokenId,
};
use laiath_cache::shared_block_pool::SharedBlockPool;
use laiath_cache::LayerType;

fn make_fa_entry(token_len: usize, blocks_per_layer: Vec<BlockId>, kv_bytes: usize) -> PrefixEntry {
    PrefixEntry {
        token_len,
        meta: PrefixMeta { kv_bytes, ..Default::default() },
        block_refs: vec![blocks_per_layer],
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

/// Identical shape to `radix_host_tier_pressure_test.rs::build_coord`.
fn build_coord(num_blocks: usize, block_size_bytes: usize) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>) {
    let pool = BlockPool::with_blocks(num_blocks, block_size_bytes, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));
    (coord_arc, tree)
}

/// Allocates+refs+frees `n_blocks_each` blocks for each of THREE simulated
/// sessions, inserting each as its own finalized radix leaf (path `[200+i]`)
/// IN ASCENDING AGE ORDER — session 0 is inserted first, so it gets the
/// LOWEST `last_access` tick and is therefore the coldest / highest-scoring
/// `RawLruPolicy` (KV default: `now - last_access`, `eviction_policy.rs`)
/// candidate of the three. Returns the coordinator, tree, and each
/// session's owned block ids (for post-hoc tier assertions).
fn seed_three_sessions(
    coord_arc: &Arc<Mutex<KVCacheCoordinator>>,
    tree: &RadixTree,
    n_blocks_each: usize,
) -> Vec<Vec<BlockId>> {
    let mut owned_ids: Vec<Vec<BlockId>> = Vec::new();
    for _ in 0..3 {
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(n_blocks_each).expect("alloc per-session blocks")
        };
        {
            let g = coord_arc.lock().unwrap();
            let p = g.pool();
            for &id in &ids {
                p.inc_ref(id).unwrap();
            }
        }
        owned_ids.push(ids);
    }
    // Release the coordinator's own refs (mirrors the disk/host pressure
    // tests' setup) so `ref_count == 0` and each entry is otherwise
    // evictable once inserted, save for session 0's pin.
    {
        let mut g = coord_arc.lock().unwrap();
        let p = g.pool_mut();
        for ids in &owned_ids {
            for &id in ids {
                p.free(id).unwrap();
            }
        }
    }
    for (i, ids) in owned_ids.iter().enumerate() {
        let tokens: Vec<TokenId> = vec![(200 + i) as TokenId];
        tree.insert(&tokens, make_fa_entry(1, ids.clone(), 10));
    }
    owned_ids
}

fn install_host_hook(tree: &RadixTree) -> Arc<Mutex<usize>> {
    let next_host_id = Arc::new(Mutex::new(0u64));
    let host_spill_calls = Arc::new(Mutex::new(0usize));
    let n = next_host_id.clone();
    let c = host_spill_calls.clone();
    tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        *c.lock().unwrap() += 1;
        let mut g = n.lock().unwrap();
        let id = *g;
        *g += 1;
        Some(HostBlobId(id))
    })));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    // Also install a disk hook (unlike production's default — no
    // `--nvme-offload-dir` — this is deliberately more complete than the
    // live B70 validation run had): without one,
    // `demote_path_kv_to_host`'s disk-tier fallback for a DECLINED host
    // attempt (e.g. the device-only veto) short-circuits on
    // `!has_kv_spill_hook()` and returns the generic `NoOffload` BEFORE
    // ever reaching its own pin check — masking the specific `Pinned`
    // outcome this test wants to assert. `host_spill_calls`'s callers
    // never actually need this fallback to fire (the host hook above
    // always succeeds first), so its presence changes no other test's
    // assertions in this file.
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        None // never expected to be reached; a real disk id would work too
    })));
    host_spill_calls
}

/// THE core validation: three real sessions compete for a genuinely
/// exhausted `BlockPool`. Session 0 is the coldest by construction — under
/// the KV-default `RawLruPolicy`, an UNPINNED tree would pick it FIRST
/// (highest `now - last_access` score). It is hard-pinned instead. The
/// real production path (`alloc_n_with_evict` -> `evict_one_lru_inline`,
/// the exact entry point serving traffic uses — NOT a direct call to any
/// demote core) must skip it and evict one of the two fresher, unpinned
/// sessions to satisfy the same shortfall.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hard_pinned_coldest_session_survives_real_multi_session_pool_pressure() {
    let (coord_arc, tree) = build_coord(8, 4096);
    let host_spill_calls = install_host_hook(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    // 3 sessions x 2 blocks = 6 of 8 blocks used, 2 free.
    let owned_ids = seed_three_sessions(&coord_arc, &tree, 2);
    let free_before = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(free_before, 2, "2 unallocated blocks remain out of 8");

    // Hard-pin session 0 (path [200], the coldest) BEFORE the pressure hits.
    let outcome = tree.pin_with_ttl_mode(&[200], Duration::from_secs(60), PinMode::DeviceOnly);
    assert_eq!(outcome, PinOutcome::Pinned, "setup: session 0 must be pinnable while Resident");
    assert_eq!(
        tree.pin_state_for_test(&[200]),
        Some(PrefixMeta::PIN_DEVICE_ONLY)
    );

    // Drive REAL pressure through the same production entry point serving
    // traffic uses. Only 2 blocks are free; requesting 4 forces a real
    // reactive eviction of exactly ONE 2-block session to cover the
    // 2-block shortfall — a genuine choice among real candidates, not a
    // contrived single-victim setup.
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(4, tree_opt.as_deref())
            .expect("alloc must succeed by evicting one of the two UNPINNED sessions")
    };
    assert_eq!(ids.len(), 4);

    // Exactly one eviction attempt should have reached the host tier.
    assert_eq!(
        *host_spill_calls.lock().unwrap(),
        1,
        "exactly one session's worth of blocks needed to be reclaimed"
    );

    // Session 0 (hard-pinned, coldest) MUST be untouched: still Resident,
    // still owns its original 2 device blocks.
    let r0 = tree.match_prefix_and_lock(&[200]);
    let e0 = r0.entry.as_ref().expect("pinned session must still be present");
    assert_eq!(
        e0.meta.tier,
        Tier::Resident,
        "the hard-pinned COLDEST session must survive real multi-session pool pressure \
         untouched, even though it would have been the RawLruPolicy's first choice"
    );
    assert_eq!(e0.block_refs, vec![owned_ids[0].clone()], "pinned session's device blocks must be exactly as before");
    assert_eq!(
        tree.pin_state_for_test(&[200]),
        Some(PrefixMeta::PIN_DEVICE_ONLY),
        "pin state itself must also survive untouched"
    );
    tree.unlock(&r0);

    // Exactly one of the two UNPINNED, fresher sessions (1 or 2) must have
    // been demoted to HostResident to cover the shortfall; the other stays
    // Resident. Proves eviction genuinely happened against real
    // candidates, not that pressure silently failed to fire.
    let r1 = tree.match_prefix_and_lock(&[201]);
    let r2 = tree.match_prefix_and_lock(&[202]);
    let tiers: Vec<Tier> = [&r1, &r2]
        .iter()
        .filter_map(|r| r.entry.as_ref().map(|e| e.meta.tier))
        .collect();
    assert_eq!(tiers.len(), 2, "both unpinned sessions still present (host-demote keeps the node as a router)");
    let host_resident_count = tiers.iter().filter(|&&t| t == Tier::HostResident).count();
    assert_eq!(
        host_resident_count, 1,
        "exactly one UNPINNED session must have been demoted to HostResident \
         under the same pressure that spared the pinned one; got tiers={tiers:?}"
    );
    assert!(tiers.contains(&Tier::Resident), "the non-evicted unpinned session must remain untouched");
    tree.unlock(&r1);
    tree.unlock(&r2);
}

/// Negative control for the test above: WITHOUT the pin, the same 3-session
/// setup under the same pressure evicts session 0 (the coldest) — proving
/// the prior test's assertions are actually discriminating (the pin is
/// what changes the outcome), not an artifact of session 0 being
/// structurally unreachable by the eviction path for some other reason.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn unpinned_coldest_session_is_the_one_evicted_under_identical_pressure() {
    let (coord_arc, tree) = build_coord(8, 4096);
    let host_spill_calls = install_host_hook(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    let owned_ids = seed_three_sessions(&coord_arc, &tree, 2);
    // Deliberately NOT pinning session 0 this time.

    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(4, tree_opt.as_deref())
            .expect("alloc must succeed by evicting the coldest session")
    };
    assert_eq!(ids.len(), 4);
    assert_eq!(*host_spill_calls.lock().unwrap(), 1);

    let r0 = tree.match_prefix_and_lock(&[200]);
    let e0 = r0.entry.as_ref().expect("session 0 must still be present as a host-KV router");
    assert_eq!(
        e0.meta.tier,
        Tier::HostResident,
        "without a pin, RawLruPolicy's coldest candidate (session 0) is exactly \
         the one that gets evicted under this pressure — confirms the paired \
         test's outcome is caused by the pin, not by some other structural reason \
         session 0 could never be picked"
    );
    tree.unlock(&r0);
    assert_ne!(owned_ids[0].len(), 0);
}

// -----------------------------------------------------------------------
// "Pin at the start, run under real pressure, replay the original prompt"
// (user-directed live-B70 validation, mirrored here as a permanent,
// deterministic regression test): after REAL multi-session pool pressure
// has already run, a caller explicitly requests each session be demoted
// (mirrors `cache_session_verbs::demote_session` -> `demote_path_kv_to_host`,
// the ONLY path that ever reaches a pinned entry — `pick_lru_path`'s
// candidate collection filters through `is_evictable()`, which excludes
// ANY pinned entry, soft or hard, from the passive/reactive pressure scan
// entirely; that's a separate, pre-existing characteristic, confirmed live
// on B70 during this test's own design — not something this test is about).
//
// Device-only (hard) pin: the explicit demote must be REFUSED and a
// subsequent match ("replay the beginning prompt") must find the entry
// exactly where it started — `Tier::Resident`, blocks intact, never
// touched by the host tier at any point.
//
// Soft (fast_hierarchy) pin: the explicit demote must SUCCEED (this is
// the legitimate way a soft-pinned entry enters "system memory" in this
// engine), and a subsequent match must find it `Tier::HostResident` with
// `kv_host_id` set — the exact structural precondition
// `restore_kv_entry_from_host` (`laiath-engine/src/state.rs`) needs to
// complete the "replay recalls it from host RAM" restore; live validation
// on the real B70 traced the matching real `radix_kv_restore{from_host:
// true}` event firing inside the replay request's own processing window.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pin_at_start_survives_real_pressure_then_replay_finds_correct_tier_for_each_pin_mode() {
    let (coord_arc, tree) = build_coord(8, 4096);
    let host_spill_calls = install_host_hook(&tree);
    tree.set_pin_budget_bytes(1_000_000);
    tree.set_device_pin_budget_bytes(1_000_000);

    // 3 sessions x 2 blocks = 6 of 8 blocks used, 2 free (same shape as
    // the test above). Session 0 (coldest) is hard-pinned; session 1 is
    // soft-pinned; session 2 is the unpinned control.
    let _owned_ids = seed_three_sessions(&coord_arc, &tree, 2);

    assert_eq!(
        tree.pin_with_ttl_mode(&[200], Duration::from_secs(60), PinMode::DeviceOnly),
        PinOutcome::Pinned
    );
    assert_eq!(
        tree.pin_with_ttl_mode(&[201], Duration::from_secs(60), PinMode::FastHierarchy),
        PinOutcome::Pinned
    );

    // Real multi-session pressure: only 2 blocks free, request 4 forces a
    // real reactive eviction. Both pinned sessions are excluded from the
    // passive scan (is_evictable() vetoes any pin) — only the UNPINNED
    // session 2 is a real candidate, so it is the one that gets evicted.
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(4, tree_opt.as_deref())
            .expect("alloc must succeed by evicting the only unpinned, evictable session")
    };
    assert_eq!(ids.len(), 4);
    assert_eq!(*host_spill_calls.lock().unwrap(), 1, "only the unpinned session 2 was reachable by real pressure");

    // Both pinned sessions must still be exactly where they started —
    // pressure alone never touches them (confirms they are unaffected
    // BEFORE the explicit-demote step below changes that for one of them).
    for path in [[200u32].as_slice(), [201u32].as_slice()] {
        let r = tree.match_prefix_and_lock(path);
        assert_eq!(
            r.entry.as_ref().unwrap().meta.tier,
            Tier::Resident,
            "pinned session at {path:?} must survive real pressure untouched, regardless of pin flavor"
        );
        tree.unlock(&r);
    }

    // "The beginning prompt is replayed" step 1: explicit demote request
    // against EACH session (mirrors `demote_session`, the only real path
    // that ever reaches a pinned entry).
    let outcome_hard = tree.demote_path_kv_to_host(&[200], false);
    let outcome_soft = tree.demote_path_kv_to_host(&[201], false);

    assert_eq!(
        outcome_hard,
        DemoteOutcome::Pinned,
        "device-only pin must refuse even an EXPLICIT demote request"
    );
    assert_eq!(
        outcome_soft,
        DemoteOutcome::Demoted,
        "a soft pin must ALLOW an explicit demote to host RAM — this is the \
         legitimate way it becomes system-memory-resident"
    );

    // "Replay the beginning prompt" step 2: match again and check tier.
    let r_hard = tree.match_prefix_and_lock(&[200]);
    let e_hard = r_hard.entry.as_ref().expect("hard-pinned session must still be present");
    assert_eq!(
        e_hard.meta.tier,
        Tier::Resident,
        "replaying the device-only-pinned prompt must find it EXACTLY where it \
         started — still in device memory, never demoted"
    );
    assert!(!e_hard.block_refs.is_empty(), "device blocks must still be held");
    tree.unlock(&r_hard);

    let r_soft = tree.match_prefix_and_lock(&[201]);
    let e_soft = r_soft.entry.as_ref().expect("soft-pinned session must still be present as a host-KV router");
    assert_eq!(
        e_soft.meta.tier,
        Tier::HostResident,
        "replaying the soft-pinned prompt must find it in system (host) memory \
         after the explicit demote — the structural precondition for a real \
         restore_kv_entry_from_host to recall it (traced live on B70 as a real \
         radix_kv_restore{{from_host:true}} event during this exact scenario)"
    );
    assert!(e_soft.kv_host_id.is_some(), "must carry a live host blob id, ready to be restored");
    assert!(e_soft.block_refs.is_empty(), "device blocks must have been freed by the demote");
    tree.unlock(&r_soft);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
