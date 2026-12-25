// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR `docs/architecture/adr-host-kv-tier.md` F-3 fix regression guard
//! (2026-09-18): proves the production KV-PRESSURE path
//! (`KVCacheCoordinator::alloc_n_with_evict` -> `RadixTree::evict_one_lru_inline`)
//! now genuinely reaches the T1 host tier, not just the explicit
//! `demote_path_kv_to_host` verb.
//!
//! A live e2e run on real B70 hardware found the host tier never fired under
//! real serving pressure: `evict_one_lru_inline`'s leaf branch only ever
//! tried `demote_leaf_kv_to_disk_inline`. This test drives REAL device-pool
//! pressure (fills a `BlockPool` until `alloc_n_with_evict` is forced to
//! evict) with a `KvHostSpillCallback` installed, and asserts the evicted
//! entry lands `Tier::HostResident` — the direct proof the pressure path
//! reaches the host tier, not a call straight to
//! `demote_leaf_kv_to_host_inline`/`demote_path_kv_to_host`.
//!
//! Harness modeled on `pool_pressure_reactive_evict_test.rs`'s
//! `build_coord`/`test_fa_alloc_failure_triggers_radix_eviction` (the
//! existing disk-tier pressure test), extended with a host-spill hook.

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::{BlockId, BlockPool};
use laiath_cache::radix::{HostBlobId, PrefixEntry, PrefixMeta, RadixTree, SpillPolicy, Tier, TokenId};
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

/// Same shape as `pool_pressure_reactive_evict_test.rs::build_coord`: a real
/// `BlockPool` + paged `RadixTree` backend, wired the way the engine wires it.
fn build_coord(num_blocks: usize, block_size_bytes: usize) -> (Arc<Mutex<KVCacheCoordinator>>, Arc<RadixTree>) {
    let pool = BlockPool::with_blocks(num_blocks, block_size_bytes, 16);
    let shared_fa = Arc::new(SharedBlockPool::new(0, 1, num_blocks, 64, 2048));
    // WriteThrough so the disk-tier's `should_spill_on_evict` hit_count gate
    // (default WriteThroughSelective{threshold:2}) never declines a spill for
    // these freshly-inserted, never-touched (hit_count=0) entries — both
    // tests below need the spill hook that's actually installed (host or
    // disk) to genuinely fire under pressure, not silently decline into a
    // delete.
    let mut tree_owned = RadixTree::new();
    tree_owned.set_spill_policy_for_test(SpillPolicy::WriteThrough);
    let tree = Arc::new(tree_owned);
    let coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention])
        .with_backend(KvCacheBackend::new(shared_fa, None, Arc::clone(&tree)));
    let coord_arc = Arc::new(Mutex::new(coord));
    (coord_arc, tree)
}

/// The direct regression guard: real device-pool pressure must reach the
/// host tier (`HostResident`), not just the disk tier, when a host hook is
/// installed.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn real_pool_pressure_demotes_to_host_resident_when_host_hook_installed() {
    let (coord_arc, tree) = build_coord(8, 4096);

    // Install a real `KvHostSpillCallback` hook — mirrors the engine's L4
    // host-RAM store, accepting every offer with a monotone `HostBlobId`.
    let next_host_id = Arc::new(Mutex::new(0u64));
    let host_spill_calls = Arc::new(Mutex::new(0usize));
    {
        let n = next_host_id.clone();
        let c = host_spill_calls.clone();
        tree.set_kv_host_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            *c.lock().unwrap() += 1;
            let mut g = n.lock().unwrap();
            let id = *g;
            *g += 1;
            Some(HostBlobId(id))
        })));
    }
    // No disk hook installed: if the host tier were somehow skipped, the
    // fallback to disk would fail (declines -> `remove_leaf_inline` deletes
    // instead of demoting) — sharpens the assertion below, since a
    // `HostResident` tier can ONLY come from the host path firing.
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));

    // Exact setup as `test_fa_alloc_failure_triggers_radix_eviction`: 2
    // finalized radix entries (3 blocks each) out of an 8-block pool, so the
    // pool is fully allocated and a request for 4 blocks forces a real
    // reactive eviction.
    let mut owned_ids: Vec<Vec<BlockId>> = Vec::new();
    for _ in 0..2 {
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(3).expect("alloc 3")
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
        let tokens: Vec<TokenId> = vec![(100 + i) as TokenId];
        tree.insert(&tokens, make_fa_entry(1, ids.clone(), 10));
    }
    let free_before = coord_arc.lock().unwrap().pool().free_count();
    assert_eq!(free_before, 2, "2 unallocated blocks remain out of 8");

    // Drive REAL pressure through the same production entry point serving
    // traffic uses: `alloc_n_with_evict`, which internally calls
    // `evict_one_lru_inline` on shortfall. This is NOT a direct call to
    // `demote_leaf_kv_to_host_inline` / `demote_path_kv_to_host`.
    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(4, tree_opt.as_deref())
            .expect("alloc after reactive eviction reaches the host tier")
    };
    assert_eq!(ids.len(), 4);

    // The host hook must have been tried exactly once (one leaf evicted).
    assert_eq!(*host_spill_calls.lock().unwrap(), 1, "host spill hook must fire under real pressure");

    // A host-demote KEEPS the node (as a `Tier::HostResident` router, per
    // `demote_leaf_kv_to_host_core`'s contract — unlike a plain delete),
    // so BOTH root-level nodes are still present; exactly one of them must
    // have flipped to `HostResident` while the other stays untouched
    // (`Resident`) — proof the pressure path reached T1.
    let r = tree.match_prefix_and_lock(&[100]);
    let r2 = tree.match_prefix_and_lock(&[101]);
    let tiers: Vec<Tier> = [&r, &r2]
        .iter()
        .filter_map(|r| r.entry.as_ref().map(|e| e.meta.tier))
        .collect();
    assert_eq!(tiers.len(), 2, "both entries still present (host-demote keeps the node as a router)");
    let host_resident_count = tiers.iter().filter(|&&t| t == Tier::HostResident).count();
    assert_eq!(
        host_resident_count, 1,
        "exactly one entry must have been demoted to HostResident — proof the real \
         pressure path (alloc_n_with_evict -> evict_one_lru_inline) reaches the \
         T1 host tier, not just the explicit demote_path_kv_to_host verb; got tiers={tiers:?}"
    );
    assert!(
        tiers.contains(&Tier::Resident),
        "the non-evicted entry must remain untouched (Resident); got tiers={tiers:?}"
    );
    tree.unlock(&r);
    tree.unlock(&r2);
}

/// Fall-through guard: with NO host hook installed, real pool pressure must
/// behave byte-identically to before this fix — demoting to disk (when a
/// disk hook is installed), exactly as `pool_pressure_reactive_evict_test.rs`
/// already exercises without a disk hook (delete). Here we add a disk hook
/// to prove the disk tier is what fires, not silently nothing.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="host-kv-tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn real_pool_pressure_falls_through_to_disk_when_no_host_hook_installed() {
    let (coord_arc, tree) = build_coord(8, 4096);

    let disk_spill_calls = Arc::new(Mutex::new(0usize));
    let next_disk_id = Arc::new(Mutex::new(0u64));
    {
        let c = disk_spill_calls.clone();
        let n = next_disk_id.clone();
        tree.set_kv_spill_hook(Some(Box::new(move |_blocks, _path, _mtp, _swa_only| {
            *c.lock().unwrap() += 1;
            let mut g = n.lock().unwrap();
            let id = *g;
            *g += 1;
            Some(laiath_cache::radix::DiskId(id))
        })));
    }
    tree.set_gdn_release_hook(Some(Box::new(move |_slots| {})));
    // Deliberately no `set_kv_host_spill_hook` call.

    let mut owned_ids: Vec<Vec<BlockId>> = Vec::new();
    for _ in 0..2 {
        let ids = {
            let mut g = coord_arc.lock().unwrap();
            g.pool_mut().alloc_n(3).expect("alloc 3")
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

    let ids = {
        let mut g = coord_arc.lock().unwrap();
        let tree_opt = g.radix_tree().cloned();
        g.alloc_n_with_evict(4, tree_opt.as_deref())
            .expect("alloc after reactive eviction (disk fallback)")
    };
    assert_eq!(ids.len(), 4);
    assert_eq!(*disk_spill_calls.lock().unwrap(), 1, "disk hook fires when no host hook is installed");

    let r = tree.match_prefix_and_lock(&[200]);
    let r2 = tree.match_prefix_and_lock(&[201]);
    let tiers: Vec<Tier> = [&r, &r2]
        .iter()
        .filter_map(|r| r.entry.as_ref().map(|e| e.meta.tier))
        .collect();
    assert_eq!(tiers.len(), 2, "both entries still present (disk-demote keeps the node as a router)");
    let on_disk_count = tiers.iter().filter(|&&t| t == Tier::OnDisk).count();
    assert_eq!(
        on_disk_count, 1,
        "no host hook installed -> falls through unchanged to the disk tier; got tiers={tiers:?}"
    );
    assert!(
        tiers.contains(&Tier::Resident),
        "the non-evicted entry must remain untouched (Resident); got tiers={tiers:?}"
    );
    tree.unlock(&r);
    tree.unlock(&r2);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
