// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase 1 (task #12) — GdnStatePool skeleton acceptance tests.
//!
//! Structured into three groups:
//! (a) Host-only refcount/free-list discipline (no GPU kernels, but the pool
//!     itself allocates a DeviceBuffer so `sycl` feature is required).
//! (b) Pointer arithmetic — ensure slot-k pointers are exactly
//!     `base + k * per_slot_bytes` apart.
//! (c) GPU data isolation — h2d into slot A and slot B with different
//!     patterns; d2h both; confirm no cross-contamination.
//!
//! Gated on LAIATH_TEST_GGUF_PATH so the pool can be constructed from real
//! Qwen3.6 dims. If unset, the test is a no-op — acceptance is "passes when
//! the GGUF is available and fails if any of the invariants above break".
//!
//! Run:
//!   set LAIATH_TEST_GGUF_PATH=$LAIATH_MODEL_DIR/qwen3.6-35b-Q4_0-pure.gguf
//!   cargo test -p laiath-engine-base --features sycl,int4-pure --release ^
//!     --test gdn_state_pool_test -- --nocapture --test-threads=1

// Target has a single unified path — no `int4-pure` feature gate (pre-port
// already collapsed int4-pure into the main forward.rs). GdnStatePool is
// sycl-only.
#![cfg(feature = "sycl")]

use laiath_cache::GdnSlotId;
use laiath_engine_base::model::gdn_state_pool::{AllocKind, GdnStatePool};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

fn gguf_path() -> Option<String> { std::env::var("LAIATH_TEST_GGUF_PATH").ok() }

fn with_model<F: FnOnce(&GpuDevice, &ModelWeights)>(f: F) {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GGUF_PATH not set — skipping");
        return;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("GgufFile::open");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("ModelWeights::load");
    // For this test we DON'T need convert_layers_q8_to_soa — we only read
    // weights.config and weights.layer_types. Skipping saves ~14s per test.
    let _ = &mut weights; // silence unused_mut
    f(&gpu, &weights);
}

// ===== (a) host-only refcount / free-list discipline =====================

#[test]
fn pool_alloc_exhaust_and_release() {
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 4).expect("pool new");
        assert_eq!(pool.num_slots(), 4);

        // Alloc 4: all should succeed, refcount=1 each.
        let slots: Vec<GdnSlotId> = (0..4).map(|i| {
            let s = pool.alloc().expect(&format!("alloc {} failed", i));
            assert_eq!(pool.ref_count(s), 1);
            s
        }).collect();

        // Slot ids must be unique.
        let mut ids: Vec<u32> = slots.iter().map(|s| s.0).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 4, "alloc returned duplicate slots: {:?}", slots);

        // 5th alloc must fail.
        assert!(pool.alloc().is_none(), "pool exhaustion not enforced");

        // Release one — refcount → 0, free list gets it back.
        let released = slots[2];
        assert!(pool.dec_ref(released));
        assert_eq!(pool.ref_count(released), 0);

        // Next alloc should return the released slot (LIFO).
        let reused = pool.alloc().expect("realloc after release failed");
        assert_eq!(reused, released, "LIFO discipline violated");
        assert_eq!(pool.ref_count(reused), 1);

        // Release everything: pool back to fully free.
        pool.dec_ref(reused);
        for s in &slots {
            if *s != released {
                pool.dec_ref(*s);
            }
        }
        // Confirm by re-allocing 4x again.
        let mut re: Vec<GdnSlotId> = Vec::new();
        for _ in 0..4 { re.push(pool.alloc().expect("realloc full")); }
        assert!(pool.alloc().is_none());
        // Clean up.
        for s in re { pool.dec_ref(s); }
    });
}

// ===== W5 — live/cache physical partition (reserved_live) ================

#[test]
fn w5_cache_alloc_refuses_live_reserve() {
    // 4-slot pool, reserve 2 live. Cache allocs may use only the 2 slots ABOVE
    // the reserve; Live allocs may use all 4. This proves the partition floor.
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 4)
            .expect("pool new")
            .with_reserved_live(2);
        assert_eq!(pool.reserved_live(), 2);

        // Two Cache allocs succeed (free 4→2, never below the floor).
        let c0 = pool.alloc_kind(AllocKind::Cache).expect("cache alloc 0");
        let c1 = pool.alloc_kind(AllocKind::Cache).expect("cache alloc 1");
        // Third Cache alloc must FAIL — it would drop free to 1 < reserve 2.
        assert!(
            pool.alloc_kind(AllocKind::Cache).is_none(),
            "Cache must not dip into the live reserve",
        );
        // But Live allocs CAN consume the reserve: two more succeed.
        let l0 = pool.alloc_kind(AllocKind::Live).expect("live alloc 0");
        let l1 = pool.alloc_kind(AllocKind::Live).expect("live alloc 1");
        // Now fully exhausted: even Live fails.
        assert!(pool.alloc_kind(AllocKind::Live).is_none(), "pool exhausted");

        for s in [c0, c1, l0, l1] {
            pool.dec_ref(s);
        }
    });
}

#[test]
fn w5_reserved_live_clamped_below_num_slots() {
    // A reserve >= num_slots would starve the cache region entirely; it must be
    // clamped to num_slots-1 so at least one Cache slot always exists.
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 4)
            .expect("pool new")
            .with_reserved_live(99);
        assert_eq!(pool.reserved_live(), 3, "clamped to num_slots-1");
        // Exactly one Cache alloc is possible (free 4 → 3 == reserve floor).
        let c = pool.alloc_kind(AllocKind::Cache).expect("one cache slot");
        assert!(pool.alloc_kind(AllocKind::Cache).is_none());
        pool.dec_ref(c);
    });
}

#[test]
fn w5_reserved_live_zero_is_flat_pool() {
    // reserve 0 = pre-W5 behavior: Cache and Live are interchangeable.
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 3).expect("pool new");
        assert_eq!(pool.reserved_live(), 0);
        let a = pool.alloc_kind(AllocKind::Cache).expect("cache 0");
        let b = pool.alloc_kind(AllocKind::Cache).expect("cache 1");
        let c = pool.alloc_kind(AllocKind::Cache).expect("cache 2 (no floor)");
        assert!(pool.alloc_kind(AllocKind::Cache).is_none());
        for s in [a, b, c] {
            pool.dec_ref(s);
        }
    });
}

#[test]
fn pool_inc_dec_ref_balance() {
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 2).expect("pool new");
        let s = pool.alloc().expect("alloc");
        assert_eq!(pool.ref_count(s), 1);

        pool.inc_ref(s);
        pool.inc_ref(s);
        assert_eq!(pool.ref_count(s), 3);

        // Two dec_refs don't free.
        assert!(!pool.dec_ref(s));
        assert_eq!(pool.ref_count(s), 2);
        assert!(!pool.dec_ref(s));
        assert_eq!(pool.ref_count(s), 1);
        // Final dec_ref frees.
        assert!(pool.dec_ref(s));
        assert_eq!(pool.ref_count(s), 0);

        // Slot should be re-alloc-able.
        let s2 = pool.alloc().expect("realloc after full drop");
        assert_eq!(s2, s);
        pool.dec_ref(s2);
    });
}

#[test]
fn pool_zero_slots_always_none() {
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 0).expect("zero-slot pool");
        assert_eq!(pool.num_slots(), 0);
        assert!(pool.alloc().is_none());
        assert!(pool.alloc().is_none());
    });
}

// ===== (b) pointer arithmetic ===========================================

#[test]
fn pool_slot_ptr_stride() {
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 4).expect("pool new");
        let state_elems = pool.state_elems_per_layer();
        let conv_elems = pool.conv_elems_per_layer();
        assert!(state_elems > 0 && conv_elems > 0);

        // Allocate all 4 slots so we can compute pointers to each.
        let slots: Vec<GdnSlotId> = (0..4).map(|_| pool.alloc().unwrap()).collect();

        // For layer 0, check stride exactness on state + conv.
        let il = 0usize;
        let p0_state = pool.gdn_state_ptr(il, slots[0]) as usize;
        let p1_state = pool.gdn_state_ptr(il, slots[1]) as usize;
        let p2_state = pool.gdn_state_ptr(il, slots[2]) as usize;
        let p3_state = pool.gdn_state_ptr(il, slots[3]) as usize;

        // Slots may come back in any order; diff to slot-0 should equal slot.0 * stride.
        let stride_state_bytes = state_elems * std::mem::size_of::<f32>();
        for &(p, s) in &[
            (p1_state, slots[1]),
            (p2_state, slots[2]),
            (p3_state, slots[3]),
        ] {
            let expected = p0_state as i64 + (s.0 as i64 - slots[0].0 as i64) * stride_state_bytes as i64;
            assert_eq!(p as i64, expected,
                "gdn_state_ptr stride mismatch: slot0={} slot={} p0={:#x} p={:#x} stride={}",
                slots[0].0, s.0, p0_state, p, stride_state_bytes);
        }

        let stride_conv_bytes = conv_elems * std::mem::size_of::<f32>();
        let pc0 = pool.gdn_conv_state_ptr(il, slots[0]) as usize;
        for i in 1..4 {
            let pc = pool.gdn_conv_state_ptr(il, slots[i]) as usize;
            let expected = pc0 as i64 + (slots[i].0 as i64 - slots[0].0 as i64) * stride_conv_bytes as i64;
            assert_eq!(pc as i64, expected, "conv stride mismatch at slot {}", slots[i].0);
        }

        for s in slots { pool.dec_ref(s); }
    });
}

// ===== (c) GPU data isolation ===========================================

#[test]
fn pool_slot_data_isolation() {
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 4).expect("pool new");
        let state_elems = pool.state_elems_per_layer();
        let conv_elems = pool.conv_elems_per_layer();

        // Grab 2 distinct slots (the test needs distinct slot ids).
        let s_a = pool.alloc().unwrap();
        let s_b = pool.alloc().unwrap();
        assert_ne!(s_a, s_b);

        // Fill slot A's state on layer 0 with a pattern; slot B's state with another.
        let il = 0usize;
        let pat_a: Vec<f32> = (0..state_elems).map(|i| (i as f32) * 0.001 + 1.0).collect();
        let pat_b: Vec<f32> = (0..state_elems).map(|i| (i as f32) * -0.002 - 2.0).collect();

        // Use laiath_gpu_memcpy_h2d to write straight into each slot.
        let dst_a = pool.gdn_state_ptr(il, s_a) as *mut u8;
        let dst_b = pool.gdn_state_ptr(il, s_b) as *mut u8;
        let bytes = (state_elems * std::mem::size_of::<f32>()) as i64;
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d(dst_a, pat_a.as_ptr() as *const u8, bytes)
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d(dst_b, pat_b.as_ptr() as *const u8, bytes)
        };
        assert_eq!(rc, 0);

        // Read back via a DeviceBuffer<f32> view of each slot's address range
        // is awkward because the pool owns the backing. Instead use a
        // host-side readback via laiath_gpu_memcpy_d2h (available via the
        // public DeviceBuffer API uses d2h under the hood, but we can call
        // the FFI directly if needed). Using GpuDevice::sync + manual d2h:
        gpu.sync();

        let mut got_a = vec![0.0f32; state_elems];
        let mut got_b = vec![0.0f32; state_elems];
        // SAFETY: pool slots point into a live DeviceBuffer; d2h copies
        // `bytes` bytes starting at the slot's device address.
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                got_a.as_mut_ptr() as *mut u8,
                pool.gdn_state_ptr(il, s_a) as *const u8,
                bytes,
            )
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                got_b.as_mut_ptr() as *mut u8,
                pool.gdn_state_ptr(il, s_b) as *const u8,
                bytes,
            )
        };
        assert_eq!(rc, 0);

        // Bit-exact equality (f32 memcpy, no rounding).
        assert_eq!(got_a, pat_a, "slot A data corrupted");
        assert_eq!(got_b, pat_b, "slot B data corrupted");

        // Silence the conv_elems warning.
        let _ = conv_elems;

        pool.dec_ref(s_a);
        pool.dec_ref(s_b);
    });
}

// ===== (d) FR-4 reactive eviction (2026-05-13) ============================

/// Spec R5: `test_gdn_slot_exhaustion_triggers_radix_eviction`.
///
/// `num_slots=2` so the third `alloc` must fail without a tree attached;
/// with a tree holding evictable entries that carry GDN slots, the
/// reactive wrapper `alloc_with_evict` evicts one radix leaf to free a
/// slot and the third alloc succeeds.
#[test]
fn pool_alloc_with_evict_frees_slot_from_radix_lru() {
    use laiath_cache::radix::{PrefixEntry, PrefixMeta, RadixTree, ResourceKind};
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 2).expect("pool new");
        assert_eq!(pool.num_slots(), 2);

        // Alloc both slots, then simulate session-finalize: entries in
        // the radix tree carry these slots. Sessions drop → we dec_ref
        // our live reference; tree holds +1 via gdn_slot_ids.
        let s0 = pool.alloc().expect("alloc 0");
        let s1 = pool.alloc().expect("alloc 1");
        pool.inc_ref(s0); // one for the radix entry we're about to insert
        pool.inc_ref(s1); // ditto
        // Release our "live session" share.
        pool.dec_ref(s0);
        pool.dec_ref(s1);

        let tree = RadixTree::new();
        // Install gdn_release hook that dec_refs slot ids when tree evicts
        // an entry — mirrors the production hook installed in lib.rs.
        let pool_for_hook: &'static GdnStatePool =
            unsafe { std::mem::transmute(&pool as &GdnStatePool) };
        tree.set_gdn_release_hook(Some(Box::new(move |slots| {
            for &s in slots { pool_for_hook.dec_ref(s); }
        })));

        // Insert two entries, one per slot.
        let mk = |slot| PrefixEntry {
            token_len: 128,
            meta: PrefixMeta { gdn_bytes: 1, ..Default::default() }, // non-zero so kv_bytes/gdn_bytes accounting is real
            block_refs: Vec::new(),
            gdn_slot_ids: vec![(0, slot)],
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        };
        tree.insert(&[1u32], mk(s0));
        tree.insert(&[2u32], mk(s1));

        // Pool is fully allocated via radix. alloc() returns None.
        assert!(pool.alloc().is_none(), "pool full via radix");

        // alloc_with_evict(tree) must trigger eviction and return a slot.
        let s2 = pool.alloc_with_evict(Some(&tree))
            .expect("alloc_with_evict must free a slot via LRU eviction");

        // One radix entry survives, one is gone.
        let alive: usize = [1u32, 2]
            .iter()
            .filter(|&&t| {
                let r = tree.match_prefix_and_lock(&[t]);
                let has = r.entry.is_some();
                tree.unlock(&r);
                has
            })
            .count();
        assert_eq!(alive, 1, "exactly one radix entry survived after reactive eviction");

        pool.dec_ref(s2);

        // After dropping the remaining radix entry (via another eviction),
        // both slots return. Run one more eviction.
        let _ = tree.evict_one_lru(ResourceKind::GdnSlots);
        // All slots should now be free — realloc 2 must succeed.
        let re0 = pool.alloc().expect("realloc 0");
        let re1 = pool.alloc().expect("realloc 1");
        assert!(pool.alloc().is_none(), "pool back to capacity=2");
        pool.dec_ref(re0);
        pool.dec_ref(re1);
    });
}

/// C21. Concurrent inc_ref/dec_ref on a single slot must balance —
/// N threads each do inc+dec; the slot's refcount returns to the
/// initial value.
#[test]
fn test_gdn_pool_concurrent_inc_dec_balanced() {
    use std::sync::Arc;
    with_model(|gpu, weights| {
        let pool = Arc::new(GdnStatePool::new(gpu, weights, 1).expect("pool"));
        let slot = pool.alloc().expect("alloc");
        assert_eq!(pool.ref_count(slot), 1);

        const THREADS: usize = 6;
        const PAIRS_PER_THREAD: u32 = 500;
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let p = Arc::clone(&pool);
                std::thread::spawn(move || {
                    for _ in 0..PAIRS_PER_THREAD {
                        p.inc_ref(slot);
                        p.dec_ref(slot);
                    }
                })
            })
            .collect();
        for h in handles { h.join().unwrap_or_else(|_| panic!("joined thread panicked")); }
        assert_eq!(pool.ref_count(slot), 1,
            "balanced inc/dec must leave refcount at its pre-test value");
        pool.dec_ref(slot);
        assert_eq!(pool.ref_count(slot), 0);
    });
}

/// C22. `capture_from_buffers` must error cleanly on layer-count
/// mismatch rather than allocating a slot and leaking it.
#[test]
fn test_capture_from_buffers_layer_count_mismatch_errors_cleanly() {
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 4).expect("pool");
        let free_before = {
            let mut n = 0u32;
            // Attempt alloc-all to count free slots.
            let mut slots = Vec::new();
            while let Some(s) = pool.alloc() {
                slots.push(s);
                n += 1;
            }
            for s in slots { pool.dec_ref(s); }
            n
        };

        // Construct empty buffer slices (layer count mismatch).
        let empty_states: Vec<laiath_kernels::gpu::DeviceBuffer<f32>> = Vec::new();
        let empty_conv: Vec<laiath_kernels::gpu::DeviceBuffer<f32>> = Vec::new();
        let res = pool.capture_from_buffers(&empty_states, &empty_conv);
        assert!(res.is_err(), "layer-count mismatch must error");

        // No slot leaked — we should still be able to alloc the full
        // complement.
        let mut n_free = 0;
        let mut slots = Vec::new();
        while let Some(s) = pool.alloc() {
            slots.push(s);
            n_free += 1;
        }
        assert_eq!(n_free, free_before,
            "error path must not have leaked a slot: free_before={} free_after={}",
            free_before, n_free);
        for s in slots { pool.dec_ref(s); }
    });
}

/// Spec R5: `alloc_with_evict` returns None when no radix entry holds
/// a slot AND the pool is empty. Models the "all leaves locked" /
/// "tree empty" fail-fast protocol required by design AD-4.
#[test]
fn pool_alloc_with_evict_returns_none_when_nothing_evictable() {
    use laiath_cache::radix::RadixTree;
    with_model(|gpu, weights| {
        let pool = GdnStatePool::new(gpu, weights, 1).expect("pool new");
        let tree = RadixTree::new(); // empty tree
        let _live = pool.alloc().expect("alloc 1");
        // Tree has no entries → evict_one_lru returns false → None.
        assert!(
            pool.alloc_with_evict(Some(&tree)).is_none(),
            "no evictable leaf → None, not infinite loop"
        );
        pool.dec_ref(_live);
    });
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
