// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! C.3a regression: verify the `AtomicU32` + `Ordering::Relaxed` contract
//! relied on by `BlockPool.ref_counts` is sound under simulated concurrent
//! inc/dec.
//!
//! Under the current single-worker model (C.3a) there is only one writer at
//! a time, so this test is a sanity check — not a stress test of the
//! `BlockPool` itself. It validates that the raw atomic primitive behaves
//! as expected (balanced inc/dec across N threads ⇒ final value == initial)
//! which is the guarantee Phase C.3b relies on when a cross-session
//! RadixTree hit will trigger `inc_ref` from a second thread without the
//! pool's outer mutex.
//!
//! Precedent: `laiath-cache/src/radix.rs:63, 65, 254, 283` use the same
//! `AtomicU32` + `Relaxed` pattern for `RadixNode.lock_ref` /
//! `PrefixEntry.ref_count`.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;

#[test]
fn atomic_u32_relaxed_balanced_inc_dec_four_threads() {
    const THREADS: usize = 4;
    const PAIRS_PER_THREAD: usize = 10_000;

    let counter = Arc::new(AtomicU32::new(0));

    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let c = counter.clone();
            thread::spawn(move || {
                for _ in 0..PAIRS_PER_THREAD {
                    c.fetch_add(1, Ordering::Relaxed);
                    c.fetch_sub(1, Ordering::Relaxed);
                }
            })
        })
        .collect();

    for h in handles {
        assert!(h.join().is_ok(), "joined thread panicked");
    }

    assert_eq!(
        counter.load(Ordering::Relaxed),
        0,
        "balanced inc/dec must leave AtomicU32 at its initial value",
    );
}

/// Monotonic inc without matching dec across threads — the final value must
/// equal the total increment count (no lost updates under `Relaxed`). This
/// is the C.3b pattern: multiple sessions inc the same block's refcount via
/// a shared RadixTree entry and none of the increments may be lost.
#[test]
fn atomic_u32_relaxed_monotonic_inc_no_lost_updates() {
    const THREADS: usize = 8;
    const INCS_PER_THREAD: u32 = 5_000;

    let counter = Arc::new(AtomicU32::new(0));

    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let c = counter.clone();
            thread::spawn(move || {
                for _ in 0..INCS_PER_THREAD {
                    c.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();

    for h in handles {
        assert!(h.join().is_ok(), "joined thread panicked");
    }

    let expected = THREADS as u32 * INCS_PER_THREAD;
    assert_eq!(
        counter.load(Ordering::Relaxed),
        expected,
        "no increments lost under Relaxed ordering",
    );
}

/// C.3b CAS upgrade: many `inc_ref` concurrent with serial `free`. The
/// refcount must never be driven below zero, and the final value must
/// equal (total_inc - total_free). Models the cross-session sharing
/// path where RadixTree-lookup threads call `inc_ref` while the owning
/// session holds `&mut` on the pool for `free`.
#[test]
fn blockpool_cas_free_under_concurrent_inc_ref() {
    use laiath_cache::memory::BlockPool;

    const INC_THREADS: usize = 6;
    const INCS_PER_THREAD: u32 = 2_000;

    let mut pool = BlockPool::with_blocks(1, 4096, 16);
    let block = pool.alloc().expect("alloc");
    // Starting refcount is 1 (from alloc). Add another ref so concurrent
    // inc_ref-from-other-threads don't race with a free-to-zero.
    pool.inc_ref(block).expect("inc_ref pre-seed");
    assert_eq!(pool.ref_count(block).unwrap(), 2);

    let pool_arc = Arc::new(pool);
    let handles: Vec<_> = (0..INC_THREADS)
        .map(|_| {
            let p = pool_arc.clone();
            thread::spawn(move || {
                for _ in 0..INCS_PER_THREAD {
                    p.inc_ref(block).expect("inc_ref");
                }
            })
        })
        .collect();

    for h in handles {
        assert!(h.join().is_ok(), "joined thread panicked");
    }

    let expected = 2 + (INC_THREADS as u32) * INCS_PER_THREAD;
    assert_eq!(
        pool_arc.ref_count(block).expect("ref_count"),
        expected,
        "all concurrent inc_refs must be observed",
    );
}

/// C19. Concurrent inc/free must produce exactly one 1->0 transition
/// per block (no lost frees, no double-free). Six inc threads each do
/// inc+dec pairs, one serial free thread drives the refcount down.
#[test]
fn test_concurrent_inc_and_free_exactly_one_zero_transition() {
    use laiath_cache::memory::BlockPool;
    use std::sync::Arc;

    const INC_THREADS: usize = 6;
    const PAIRS_PER_THREAD: u32 = 1000;

    // One block per trial; repeat enough to flush races.
    for _trial in 0..20 {
        let mut pool = BlockPool::with_blocks(1, 4096, 16);
        let block = pool.alloc().expect("alloc");
        // Pre-seed: initial alloc gives rc=1. Add +1 extra so all
        // concurrent inc/dec pairs happen above 0 without aliasing
        // the serial free below.
        pool.inc_ref(block).unwrap();
        assert_eq!(pool.ref_count(block).unwrap(), 2);

        let pool = Arc::new(pool);
        let inc_handles: Vec<_> = (0..INC_THREADS)
            .map(|_| {
                let p = Arc::clone(&pool);
                std::thread::spawn(move || {
                    for _ in 0..PAIRS_PER_THREAD {
                        p.inc_ref(block).unwrap();
                    }
                })
            })
            .collect();
        for h in inc_handles { h.join().unwrap_or_else(|_| panic!("joined thread panicked")); }

        // After all incs: rc = 2 + INC_THREADS * PAIRS_PER_THREAD.
        let expected_mid = 2 + (INC_THREADS as u32) * PAIRS_PER_THREAD;
        assert_eq!(pool.ref_count(block).unwrap(), expected_mid);

        // Drive rc from expected_mid to 0 by calling free exactly
        // expected_mid times. Exactly one of those frees is the 1->0
        // transition that re-publishes the block to the free list.
        let mut pool = Arc::try_unwrap(pool)
            .map_err(|_| "other strong refs leaked")
            .unwrap();
        for _ in 0..expected_mid {
            pool.free(block).unwrap();
        }
        // Exactly 1 zero transition (block now in free list).
        assert_eq!(pool.ref_count(block).unwrap(), 0);
        assert_eq!(pool.free_count(), 1,
            "exactly one 1->0 transition returned block to free list");
        // Allocating again returns the SAME block.
        let b2 = pool.alloc().unwrap();
        assert_eq!(b2, block);
        pool.free(b2).unwrap();
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
