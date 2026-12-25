// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Wave C commit C2: tests for `RadixTree::demote_path_kv_to_disk` — the
//! public, path-targeted, on-demand KV-to-OnDisk demote primitive that a
//! future commit (C3) will call from a `demote_session` verb.
//!
//! Harness modeled on `w1_demote_pool_wedge_repro.rs` (full hook set:
//! block_release + kv_spill + gdn_release + disk_release).

use std::collections::HashSet;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use laiath_cache::memory::BlockId;
use laiath_cache::radix::{
    DemoteOutcome, DiskId, PinOutcome, PrefixEntry, PrefixMeta, RadixTree, SpillPolicy, Tier,
    TokenId,
};
use laiath_cache::GdnSlotId;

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

/// Standard hook set: KV spill (accepts everything, monotone DiskId), GDN
/// spill (accepts everything), block_release (records released ids into
/// `released`), gdn_release (records released slots), disk_release (counts
/// fires into `disk_release_count`).
struct Hooks {
    released_blocks: Arc<Mutex<Vec<BlockId>>>,
    disk_release_count: Arc<Mutex<usize>>,
    spill_count: Arc<Mutex<usize>>,
    /// One entry per kv_spill fire: the exact block-id slice the core handed
    /// the hook, in gather order. This is the on-disk logical layout, so it
    /// is what a restore-order regression would corrupt.
    spilled_blocks: Arc<Mutex<Vec<Vec<BlockId>>>>,
}

fn install_hooks(tree: &RadixTree) -> Hooks {
    let released_blocks = Arc::new(Mutex::new(Vec::<BlockId>::new()));
    let rb = released_blocks.clone();
    tree.set_block_release_hook(Some(Box::new(move |ids: &HashSet<BlockId>, _mtp| {
        rb.lock().unwrap().extend(ids.iter().copied());
    })));

    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));

    let next_id = Arc::new(Mutex::new(0u64));
    let spill_count = Arc::new(Mutex::new(0usize));
    let nid = next_id.clone();
    let sc = spill_count.clone();
    let spilled_blocks = Arc::new(Mutex::new(Vec::<Vec<BlockId>>::new()));
    let sb = spilled_blocks.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |blocks, _path, _mtp, _swa_only| {
        let mut n = nid.lock().unwrap();
        let id = *n;
        *n += 1;
        *sc.lock().unwrap() += 1;
        sb.lock().unwrap().push(blocks.to_vec());
        Some(DiskId(id))
    })));

    let nid2 = next_id.clone();
    tree.set_gdn_spill_hook(Some(Box::new(move |slots, _p, positions| {
        let mut n = nid2.lock().unwrap();
        let mut out = Vec::new();
        for (i, _s) in slots.iter().enumerate() {
            let pos = positions.get(i).copied().unwrap_or(0);
            let id = *n;
            *n += 1;
            out.push((pos, DiskId(id)));
        }
        out
    })));

    let disk_release_count = Arc::new(Mutex::new(0usize));
    let drc = disk_release_count.clone();
    tree.set_disk_release_hook(Some(Box::new(move |ids| {
        if !ids.is_empty() {
            *drc.lock().unwrap() += 1;
        }
    })));

    Hooks { released_blocks, disk_release_count, spill_count, spilled_blocks }
}

// -----------------------------------------------------------------------
// 1. Leaf, hit_count==0, default policy -> Demoted (force bypasses the
//    spill-policy gate that the UNFORCED reactive path would decline on:
//    default kv_spill_policy is WriteThroughSelective{2}, and hit_count==0
//    < 2).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn leaf_hit_count_zero_under_default_policy_demotes() {
    let mut tree = RadixTree::new();
    // Pin the policy to the PRODUCTION DEFAULT explicitly. `RadixTree::new()`
    // reads `LAIATH_KV_SPILL_POLICY` from the environment, so relying on the
    // implicit default would let a dev/CI box exporting `writethrough` turn
    // this into a tautology (every hit_count would pass the gate and the test
    // would go green with `force` completely ignored). With
    // `WriteThroughSelective{2}` and hit_count==0, `should_spill_on_evict`
    // returns false — so an unforced demote MUST decline here, and a
    // `Demoted` outcome is attributable to `force=true` alone.
    tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThroughSelective { threshold: 2 });
    let tree = tree;
    install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![1, 2, 3];
    tree.insert(&tokens, make_fa_entry(3, vec![100, 101]));

    let outcome = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().expect("node must still exist as a router");
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.block_refs.is_empty());
    assert!(e.kv_disk_id.is_some());
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 2. Internal node -> Demoted; children and GDN slots preserved.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn internal_node_demotes_preserving_children_and_gdn() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    // Turn-1: finalize [1,2,3] holding KV + a GDN snapshot.
    tree.insert(&[1, 2, 3], make_mixed_entry(3, vec![10, 11], vec![(2, GdnSlotId(50))]));
    // Turn-2: extend with [1,2,3,4,5] -> [1,2,3] becomes an internal node
    // (still holding its own KV+GDN entry), [1,2,3,4,5] is the child leaf.
    tree.insert(
        &[1, 2, 3, 4, 5],
        make_mixed_entry(5, vec![10, 11, 12, 13], vec![(4, GdnSlotId(51))]),
    );
    tree.verify_inv_sync().unwrap();

    let outcome = tree.demote_path_kv_to_disk(&[1, 2, 3]);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let r = tree.match_prefix_and_lock(&[1, 2, 3]);
    let e = r.entry.as_ref().expect("internal node entry must survive");
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.block_refs.is_empty(), "KV freed");
    assert!(e.kv_disk_id.is_some());
    // GDN dimension is untouched by a KV-only internal demote.
    assert_eq!(e.gdn_slot_ids, vec![(2, GdnSlotId(50))]);
    tree.unlock(&r);

    // Child leaf still reachable, its own KV untouched.
    let r2 = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
    let e2 = r2.entry.as_ref().expect("child leaf must survive");
    assert_eq!(e2.meta.tier, Tier::Resident);
    assert_eq!(e2.block_refs, vec![vec![10, 11, 12, 13]]);
    tree.unlock(&r2);
    tree.verify_inv_sync().unwrap();
}

// -----------------------------------------------------------------------
// 3. No kv_spill hook -> NoOffload; tree untouched.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn no_kv_spill_hook_returns_no_offload_and_leaves_tree_untouched() {
    let tree = RadixTree::new();
    // Deliberately do NOT install any hooks.

    let tokens: Vec<TokenId> = vec![7, 8, 9];
    tree.insert(&tokens, make_fa_entry(3, vec![200, 201]));

    let outcome = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(outcome, DemoteOutcome::NoOffload);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().expect("entry must be unchanged");
    assert_eq!(e.meta.tier, Tier::Resident);
    assert_eq!(e.block_refs, vec![vec![200, 201]]);
    assert!(e.kv_disk_id.is_none());
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 4. lock_ref > 0 -> Declined; nothing mutated.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn locked_node_declines_and_mutates_nothing() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![4, 5, 6];
    tree.insert(&tokens, make_fa_entry(3, vec![300, 301]));

    // Lock the path without unlocking -> lock_ref > 0 on the leaf.
    let r = tree.match_prefix_and_lock(&tokens);
    assert!(r.entry.is_some());

    let outcome = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(outcome, DemoteOutcome::Declined);

    tree.unlock(&r);

    let r2 = tree.match_prefix_and_lock(&tokens);
    let e = r2.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident);
    assert_eq!(e.block_refs, vec![vec![300, 301]]);
    tree.unlock(&r2);
}

// -----------------------------------------------------------------------
// 5. PIN_GPU_RESIDENT leaf -> Pinned (via the real pin_with_ttl path).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pinned_leaf_via_pin_with_ttl_returns_pinned() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![1, 1, 1];
    tree.insert(&tokens, make_fa_entry(3, vec![400, 401]));

    let pin_outcome = tree.pin_with_ttl(&tokens, Duration::from_secs(60));
    assert_eq!(pin_outcome, PinOutcome::Pinned);

    let outcome = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(outcome, DemoteOutcome::Pinned);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Resident, "pinned node must not be demoted");
    assert_eq!(e.block_refs, vec![vec![400, 401]]);
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 6. Pinned internal Backed node -> Pinned (the most important test in this
//    file — pins are a blanket veto for BOTH leaf and internal nodes, and
//    the pin state must survive the Resident->Backed metadata copy).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pinned_internal_backed_node_via_production_sequence_returns_pinned() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);

    let p: Vec<TokenId> = vec![9, 9, 9];
    tree.insert(&p, make_fa_entry(3, vec![500, 501]));

    // Pin while Resident.
    let pin_outcome = tree.pin_with_ttl(&p, Duration::from_secs(60));
    assert_eq!(pin_outcome, PinOutcome::Pinned);

    // Force a backup -> Resident -> Backed. Pin state must survive the
    // metadata copy (`PrefixMeta::copy_of`).
    assert!(tree.request_backup_forced(&p), "forced backup must succeed");
    {
        let r = tree.match_prefix_and_lock(&p);
        let e = r.entry.as_ref().unwrap();
        assert_eq!(e.meta.tier, Tier::Backed);
        assert!(e.meta.is_gpu_pinned(), "pin must survive Resident->Backed copy");
        tree.unlock(&r);
    }

    // Extend the prefix so P becomes an internal node.
    tree.insert(&[9, 9, 9, 8, 8], make_fa_entry(5, vec![500, 501, 502, 503]));
    tree.verify_inv_sync().unwrap();

    // Prove P is genuinely INTERNAL (not just "we inserted a longer path"):
    // a descendant node resolves below it. Without this, a regression that
    // failed to attach the child would leave P a leaf, and the test would
    // silently degrade into a duplicate of test 5 (pinned LEAF) — which is
    // vetoed by `is_evictable()` inside the leaf core and therefore would
    // NOT exercise the `locked_backed` internal bypass this test exists for.
    {
        let rc = tree.match_prefix_and_lock(&[9, 9, 9, 8, 8]);
        let ec = rc.entry.as_ref().expect("descendant must exist -> P is internal");
        assert_eq!(ec.token_len, 5, "descendant is a distinct, deeper node");
        tree.unlock(&rc);
    }

    let before_blocks = {
        let r = tree.match_prefix_and_lock(&p);
        let b = r.entry.as_ref().unwrap().block_refs.clone();
        tree.unlock(&r);
        b
    };

    let outcome = tree.demote_path_kv_to_disk(&p);
    assert_eq!(outcome, DemoteOutcome::Pinned);

    let r = tree.match_prefix_and_lock(&p);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Backed, "no tier change");
    assert_eq!(e.block_refs, before_blocks, "block_refs unchanged; nothing freed");
    assert!(e.meta.is_gpu_pinned(), "still pinned");
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 7. Already Tier::OnDisk -> Declined; no second spill, no double
//    disk-release.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn already_on_disk_declines_with_no_second_spill_or_release() {
    let tree = RadixTree::new();
    let hooks = install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![2, 2, 2];
    tree.insert(&tokens, make_fa_entry(3, vec![600, 601]));

    let first = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(first, DemoteOutcome::Demoted);
    let spill_count_after_first = *hooks.spill_count.lock().unwrap();
    let disk_release_after_first = *hooks.disk_release_count.lock().unwrap();

    let second = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(second, DemoteOutcome::Declined);

    assert_eq!(
        *hooks.spill_count.lock().unwrap(),
        spill_count_after_first,
        "no second spill"
    );
    assert_eq!(
        *hooks.disk_release_count.lock().unwrap(),
        disk_release_after_first,
        "no double disk-release"
    );
}

// -----------------------------------------------------------------------
// 8. Block accounting: the ids handed to kv_spill are the ORDER-PRESERVING
//    dedup of the multi-layer `block_refs`, and exactly that set is
//    released.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn released_block_ids_equal_unique_gathered_set() {
    let tree = RadixTree::new();
    let hooks = install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![3, 3, 3];
    // THREE FA layers over the ADR-12 index-alias (every layer references the
    // same BlockId sequence). A single-layer entry would make the core's
    // order-preserving dedup unobservable — the whole point of the "CRITICAL
    // (audit): gather in LOGICAL block order, NOT HashSet order" comment in
    // `demote_leaf_kv_to_disk_core` is cross-layer repetition.
    let logical = vec![700 as BlockId, 701, 702];
    tree.insert(
        &tokens,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta { kv_bytes: 10, ..Default::default() },
            block_refs: vec![logical.clone(), logical.clone(), logical.clone()],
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

    let outcome = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    // The on-disk object was written with the deduped LOGICAL order exactly
    // once — not 9 ids (dedup broken) and not a reordered set (restore would
    // scatter segment `bi` into the wrong block -> silently scrambled KV,
    // which the byte-count check cannot catch).
    let spilled = hooks.spilled_blocks.lock().unwrap().clone();
    assert_eq!(spilled, vec![logical.clone()], "gather order + dedup");

    // Every gathered block is released back to the pool, and nothing else.
    let released: HashSet<BlockId> = hooks.released_blocks.lock().unwrap().iter().copied().collect();
    let expected: HashSet<BlockId> = logical.into_iter().collect();
    assert_eq!(released, expected);
}

// -----------------------------------------------------------------------
// 10. REGRESSION: a caller-supplied path that is NOT in the tree but shares
//     an edge's first token (the `children` map key) must resolve to
//     nothing -> Declined, and must not touch the real node that shares
//     that key.
//
//     `demote_path_kv_to_disk` is public and takes an arbitrary token path,
//     unlike the two reactive core callers which only ever pass paths read
//     back out of the tree. The cores' own walks key on the edge's first
//     token and then skip `edge_len` WITHOUT comparing the rest, so with
//     [1,2,3] resident, [1,9,9] resolved to the [1,2,3] node: its KV was
//     spilled + freed, and both the on-disk object and the
//     `fire_manifest_node` record were keyed by the BOGUS path (so a
//     cross-restart rehydrate would reinstate that KV under the wrong
//     prefix). `find_node_at_path_no_touch` compares the full edge label to
//     close this.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bogus_path_sharing_an_edge_key_declines_without_touching_the_real_node() {
    let tree = RadixTree::new();
    let hooks = install_hooks(&tree);

    let real: Vec<TokenId> = vec![1, 2, 3];
    tree.insert(&real, make_fa_entry(3, vec![100, 101]));

    // Shares only the first token (the children-map key) of the [1,2,3] edge.
    assert_eq!(tree.demote_path_kv_to_disk(&[1, 9, 9]), DemoteOutcome::Declined);
    // Ends inside the edge.
    assert_eq!(tree.demote_path_kv_to_disk(&[1, 2]), DemoteOutcome::Declined);
    // Runs past the edge into a child that does not exist.
    assert_eq!(tree.demote_path_kv_to_disk(&[1, 2, 3, 4]), DemoteOutcome::Declined);

    // Nothing was spilled, nothing was released, and the real node is intact.
    assert_eq!(*hooks.spill_count.lock().unwrap(), 0, "no spill on a bogus path");
    assert!(hooks.released_blocks.lock().unwrap().is_empty(), "no blocks freed");
    assert_eq!(*hooks.disk_release_count.lock().unwrap(), 0);

    let r = tree.match_prefix_and_lock(&real);
    let e = r.entry.as_ref().expect("real node untouched");
    assert_eq!(e.meta.tier, Tier::Resident);
    assert_eq!(e.block_refs, vec![vec![100, 101]]);
    assert!(e.kv_disk_id.is_none());
    tree.unlock(&r);

    // Sanity: the REAL path still demotes, so the guard is not just a
    // blanket "always Declined".
    assert_eq!(tree.demote_path_kv_to_disk(&real), DemoteOutcome::Demoted);
}

// -----------------------------------------------------------------------
// 9. Concurrency: demote_path_kv_to_disk on one thread vs
//    match_prefix_and_lock/insert on another; verify_inv_sync + zero
//    lock-ref-violations afterward.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn concurrent_demote_vs_match_and_insert_preserves_invariants() {
    let tree = Arc::new(RadixTree::new());
    install_hooks(&tree);

    // Seed several distinct finalized leaves the demoter thread will target.
    for i in 0..20u32 {
        tree.insert(&[i, i, i], make_fa_entry(3, vec![i as BlockId * 10, i as BlockId * 10 + 1]));
    }

    let demoter_tree = Arc::clone(&tree);
    let demoter = std::thread::spawn(move || {
        for i in 0..20u32 {
            let _ = demoter_tree.demote_path_kv_to_disk(&[i, i, i]);
        }
    });

    let driver_tree = Arc::clone(&tree);
    let driver = std::thread::spawn(move || {
        for round in 0..200u32 {
            let i = round % 20;
            let r = driver_tree.match_prefix_and_lock(&[i, i, i]);
            driver_tree.unlock(&r);
            // Concurrent inserts on disjoint new prefixes (no interaction
            // with the demoter's targets).
            let tok = 1000 + round;
            driver_tree.insert(&[tok, tok, tok], make_fa_entry(3, vec![]));
        }
    });

    assert!(demoter.join().is_ok(), "joined thread panicked");
    assert!(driver.join().is_ok(), "joined thread panicked");

    tree.verify_inv_sync().expect("INV-SYNC must hold after concurrent demote+match+insert");
    assert_eq!(tree.lock_ref_violations(), 0, "no lock-ref violations");

    // The race outcome per target is nondeterministic (a demote that collided
    // with the driver's `match_prefix_and_lock` legitimately returns
    // `Declined` on `lock_ref != 0`), so asserting a demoted COUNT would be
    // flaky. Assert the deterministic property instead: with the race over
    // and no concurrent locker, a second sequential pass must leave EVERY
    // target `OnDisk`. This fails if the concurrent pass left a node wedged
    // (e.g. a leaked `lock_ref`, or an entry stuck mid-transition) — i.e. it
    // checks real post-conditions, not merely "no panic / no deadlock".
    for i in 0..20u32 {
        let outcome = tree.demote_path_kv_to_disk(&[i, i, i]);
        assert!(
            matches!(outcome, DemoteOutcome::Demoted | DemoteOutcome::Declined),
            "target {i}: unexpected {outcome:?} (hooks are installed and nothing is pinned)"
        );
        let r = tree.match_prefix_and_lock(&[i, i, i]);
        let e = r.entry.as_ref().expect("target must survive as a router");
        assert_eq!(e.meta.tier, Tier::OnDisk, "target {i} must end up demoted");
        assert!(e.block_refs.is_empty(), "target {i} KV must be freed");
        tree.unlock(&r);
    }
    tree.verify_inv_sync().expect("INV-SYNC must hold after the sequential drain");
}

// -----------------------------------------------------------------------
// 11. F-3: `force=true` must reach the GDN spill hook too, not just KV.
//     Under a `WriteBack` GDN policy (spill only if `hit_count > 0`), a
//     fresh (hit_count==0) leaf's GDN snapshots would normally be DROPPED
//     on eviction. A forced control-plane demote must NOT silently lose
//     them: every slot the demote releases must have a matching
//     `gdn_disk_ids` entry.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn forced_leaf_demote_forces_gdn_spill_under_writeback_policy_at_zero_hits() {
    let mut tree = RadixTree::new();
    // WriteBack declines any snapshot with hit_count==0 (never reused) — the
    // exact policy shape F-3 is about: `force` must override it for GDN the
    // same way it already overrides it for KV.
    tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteBack);
    let tree = tree;
    install_hooks(&tree);

    let tokens: Vec<TokenId> = vec![5, 5, 5];
    tree.insert(
        &tokens,
        make_mixed_entry(3, vec![800, 801], vec![(2, GdnSlotId(60)), (3, GdnSlotId(61))]),
    );

    let outcome = tree.demote_path_kv_to_disk(&tokens);
    assert_eq!(outcome, DemoteOutcome::Demoted);

    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().expect("router must survive");
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.gdn_slot_ids.is_empty(), "GDN slots released from the resident pool");
    // F-3: every released slot must have been spilled first — pre-fix,
    // `maybe_spill_gdn` was always called with a hardcoded `force=false`, so
    // under `WriteBack`@hit=0 it declined and this list came back empty while
    // the slots were still released — silent loss of recurrent state.
    assert_eq!(
        e.gdn_disk_ids.len(),
        2,
        "both GDN snapshots must be spilled under force, not dropped"
    );
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 12. F-4 (corrected): the internal core's `locked_backed` carve-out exists
//     specifically so a node that is merely LOCKED (`lock_ref>0`, held by an
//     in-flight request's active match path) but already `Backed` CAN still
//     have its GPU copy freed — the §6.2 "W1-wedge fix" (locked-chain wedge:
//     an entire locked history would otherwise deadlock the pool). The
//     write-lock re-check must NOT re-impose `lock_ref==0` (that would
//     silently disable the wedge fix on every call, not just close a race);
//     it must re-check ONLY the pin bit, since pinning is the state that can
//     actually change out from under the gather stage in a way that matters
//     (F-2). So: locked-but-unpinned demotes successfully (this test), while
//     locked-AND-pinned is refused (next test).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn locked_but_unpinned_backed_internal_node_still_demotes_preserving_wedge_fix() {
    let tree = RadixTree::new();
    install_hooks(&tree);

    let p: Vec<TokenId> = vec![7, 7, 7];
    // Directly construct an already-`Backed` entry (tier=Backed, kv_disk_id
    // already set) so the internal core's `was_backed` branch reuses the
    // existing disk id with NO fresh spill-hook call — isolates the
    // write-lock re-check from any spill-hook timing (this test is about the
    // carve-out's gate logic, not a race).
    tree.insert(
        &p,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta {
                kv_bytes: 10,
                tier: Tier::Backed,
                ..Default::default()
            },
            block_refs: vec![vec![900, 901]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: Some(DiskId(999)),
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        },
    );
    // Extend so P becomes an internal node (has a child).
    tree.insert(&[7, 7, 7, 6, 6], make_fa_entry(5, vec![900, 901, 902, 903]));
    tree.verify_inv_sync().unwrap();

    // Lock P WITHOUT unlocking: lock_ref > 0 for the whole call below. P is
    // `Backed`, so the internal core's `locked_backed` carve-out
    // (`!is_evictable() && tier==Backed`) ADMITS it at the read-lock gather
    // stage despite the lock — exactly the carve-out this test protects.
    let locked = tree.match_prefix_and_lock(&p);
    assert!(locked.entry.is_some());

    let outcome = tree.demote_path_kv_to_disk(&p);
    assert_eq!(
        outcome,
        DemoteOutcome::Demoted,
        "a merely-locked (unpinned) Backed internal node must still demote — \
         this is the W1-wedge fix's whole point, not a bug the pin-race fix \
         should have disabled"
    );

    tree.unlock(&locked);

    // Node survives as an OnDisk router; the still-Backed disk id is reused
    // (no re-spill), and the lock (now released) never blocked anything.
    let r = tree.match_prefix_and_lock(&p);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::OnDisk);
    assert!(e.block_refs.is_empty());
    assert_eq!(e.kv_disk_id, Some(DiskId(999)));
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 12b. F-4: the same `locked_backed`-admitted node, but ALSO pinned, must be
//     refused. The wrapper's advisory pre-check catches this before either
//     core is even called (the node is pinned at call time, no race needed
//     here) — proving the pin veto applies even to a node the carve-out
//     would otherwise admit through the lock alone.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn locked_and_pinned_backed_internal_node_declines_despite_locked_backed_carve_out() {
    let tree = RadixTree::new();
    install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);

    let p: Vec<TokenId> = vec![7, 7, 8];
    tree.insert(
        &p,
        PrefixEntry {
            token_len: 3,
            meta: PrefixMeta {
                kv_bytes: 10,
                tier: Tier::Backed,
                pinned: AtomicU32::new(PrefixMeta::PIN_GPU_RESIDENT),
                ..Default::default()
            },
            block_refs: vec![vec![910, 911]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: Some(DiskId(1000)),
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        },
    );
    tree.insert(&[7, 7, 8, 6, 6], make_fa_entry(5, vec![910, 911, 912, 913]));
    tree.verify_inv_sync().unwrap();

    let locked = tree.match_prefix_and_lock(&p);
    assert!(locked.entry.is_some());

    let outcome = tree.demote_path_kv_to_disk(&p);
    assert_eq!(
        outcome,
        DemoteOutcome::Pinned,
        "pinned must be refused even though locked_backed would admit this \
         node through the lock alone"
    );

    tree.unlock(&locked);

    let r = tree.match_prefix_and_lock(&p);
    let e = r.entry.as_ref().unwrap();
    assert_eq!(e.meta.tier, Tier::Backed);
    assert_eq!(e.block_refs, vec![vec![910, 911]]);
    tree.unlock(&r);
}

// -----------------------------------------------------------------------
// 12c. F-4 COVERAGE GAP (found by mutation testing at the final check gate):
//     tests 6 and 12b are both short-circuited by the wrapper's advisory
//     entry pre-check, so NEITHER of them actually executes
//     `demote_internal_kv_to_disk_core`'s write-lock `still_ok` pin check.
//     With that check deleted outright the whole suite stayed green — i.e.
//     the internal core's half of the F-2 pin race was untested. This test
//     is the one that fails if it is removed.
//
//     It drives the real race deterministically instead of by sleep/timing:
//     the `kv_spill` hook (which the internal core calls with NO node lock
//     held, precisely the TOCTOU window) pins the node re-entrantly, exactly
//     as a concurrent `pin_with_ttl` would. The node must therefore be
//     unpinned at the wrapper pre-check (-> not `Pinned`) and pinned by the
//     time the write lock is taken (-> `Declined`, KV intact, and the
//     freshly-written disk object released rather than orphaned).
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pin_landing_inside_the_spill_hook_declines_internal_demote_and_releases_the_fresh_object() {
    let tree = Arc::new(RadixTree::new());
    let hooks = install_hooks(&tree);
    tree.set_pin_budget_bytes(1_000_000);

    let p: Vec<TokenId> = vec![7, 7, 9];
    // Resident (NOT Backed): forces the internal core down the fresh-spill
    // branch so the hook — and hence the pin — actually runs. `pin_with_ttl`
    // also requires `Tier::Resident`, so this is the only tier that can
    // exercise the race at all.
    tree.insert(&p, make_fa_entry(3, vec![920, 921]));
    // Extend so P is INTERNAL: the leaf core rejects it on `!is_leaf()`
    // BEFORE calling any hook, so the single spill fire below is the
    // internal core's.
    tree.insert(&[7, 7, 9, 6, 6], make_fa_entry(5, vec![920, 921, 922, 923]));
    tree.verify_inv_sync().unwrap();

    let weak = Arc::downgrade(&tree);
    let pin_path = p.clone();
    let spill_fires = Arc::new(Mutex::new(0usize));
    let sf = spill_fires.clone();
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        let mut n = sf.lock().unwrap();
        *n += 1;
        if *n == 1 {
            let t = weak.upgrade().expect("tree alive on the calling thread");
            // Stands in for a concurrent `pin_with_ttl` landing mid-spill.
            assert_eq!(
                t.pin_with_ttl(&pin_path, Duration::from_secs(60)),
                PinOutcome::Pinned,
                "the node must be pinnable here — i.e. still Resident and \
                 unpinned when the wrapper's pre-check ran"
            );
        }
        Some(DiskId(1))
    })));

    let outcome = tree.demote_path_kv_to_disk(&p);
    assert_eq!(*spill_fires.lock().unwrap(), 1, "the spill hook must have run once");
    assert_eq!(
        outcome,
        DemoteOutcome::Declined,
        "a pin that lands during the spill must lose the node its demote at \
         the write-lock re-check (Declined, not Pinned — the pre-check saw it \
         unpinned)"
    );

    // Nothing was freed and the pin stands.
    let r = tree.match_prefix_and_lock(&p);
    let e = r.entry.as_ref().expect("node must be untouched");
    assert_eq!(e.meta.tier, Tier::Resident, "KV must NOT have been demoted");
    assert_eq!(e.block_refs, vec![vec![920, 921]], "no blocks freed");
    assert!(e.kv_disk_id.is_none(), "no disk id installed on the live entry");
    assert!(e.meta.is_gpu_pinned(), "the racing pin is still in force");
    tree.unlock(&r);

    // The object we freshly wrote before losing the race must be released,
    // not orphaned on disk.
    assert_eq!(
        *hooks.disk_release_count.lock().unwrap(),
        1,
        "the freshly-spilled disk object must be released on a lost race"
    );
    tree.verify_inv_sync().unwrap();
}

// -----------------------------------------------------------------------
// 13. F-5: deterministic (not scheduling-luck) race test for the F-2 TOCTOU
//     window. A `kv_spill` hook that sleeps widens the gap between the
//     wrapper's read-lock pin pre-check and the core's write-lock re-check.
//     While the demoter thread blocks inside that sleep, a second thread
//     pins the SAME node via the real `pin_with_ttl` path. The two outcomes
//     must never BOTH hold: pin granted AND node demoted. Either the pin
//     wins (demote loses the race under F-2's re-check) or — impossible
//     here since pin_with_ttl only touches metadata, not the demote's own
//     lock — some other consistent resolution.
// -----------------------------------------------------------------------
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn concurrent_pin_during_slow_spill_never_grants_pin_and_demotes_same_node() {
    let tree = Arc::new(RadixTree::new());
    tree.set_block_release_hook(Some(Box::new(move |_ids: &HashSet<BlockId>, _mtp| {})));
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    tree.set_disk_release_hook(Some(Box::new(move |_ids| {})));
    // Sleeps for 50ms inside the closure — reliably widens the TOCTOU window
    // between the wrapper's read-lock pin check (before this hook runs) and
    // the core's write-lock re-check (after this hook returns).
    tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
        std::thread::sleep(Duration::from_millis(50));
        Some(DiskId(1))
    })));
    tree.set_pin_budget_bytes(1_000_000);

    let tokens: Vec<TokenId> = vec![6, 6, 6];
    tree.insert(&tokens, make_fa_entry(3, vec![950, 951]));

    let demoter_tree = Arc::clone(&tree);
    let demoter_tokens = tokens.clone();
    let demoter = std::thread::spawn(move || demoter_tree.demote_path_kv_to_disk(&demoter_tokens));

    // Give the demoter a head start so it is very likely inside the sleeping
    // spill hook (past the wrapper's pin pre-check, which ran BEFORE the
    // hook) when the pin below fires.
    std::thread::sleep(Duration::from_millis(10));
    let pin_tree = Arc::clone(&tree);
    let pin_tokens = tokens.clone();
    let pinner = std::thread::spawn(move || pin_tree.pin_with_ttl(&pin_tokens, Duration::from_secs(60)));

    let demote_outcome = match demoter.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
    let pin_outcome = match pinner.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };

    // The forbidden combination: pin granted AND the node demoted.
    let pin_granted = pin_outcome == PinOutcome::Pinned;
    let demoted = demote_outcome == DemoteOutcome::Demoted;
    assert!(
        !(pin_granted && demoted),
        "pin={pin_outcome:?} demote={demote_outcome:?}: pin must never be granted \
         on a node that was ALSO demoted out from under it"
    );

    // Budget consistency: if the pin was granted, its bytes are charged and
    // the node must still be Resident (F-2's re-check must have declined the
    // demote). If the pin was rejected (raced the demote's write-lock swap
    // and lost — `NotResident`/etc.), nothing is charged.
    let r = tree.match_prefix_and_lock(&tokens);
    let e = r.entry.as_ref().expect("node must survive either way (demote keeps it as a router)");
    if pin_granted {
        assert_eq!(e.meta.tier, Tier::Resident, "pin winning means demote must have lost the race");
        assert!(e.meta.is_gpu_pinned());
        assert_eq!(tree.pinned_bytes_for_test(), e.byte_size(), "pin budget charged exactly once");
    } else {
        assert_eq!(tree.pinned_bytes_for_test(), 0, "no pin charge when the pin was not granted");
    }
    tree.unlock(&r);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
