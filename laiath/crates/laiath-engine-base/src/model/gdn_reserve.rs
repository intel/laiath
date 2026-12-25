// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! W5 — GDN pool live/cache reserve ARITHMETIC, extracted GPU-free.
//!
//! `GdnStatePool` is `#[cfg(feature = "sycl")]` because it owns
//! `DeviceBuffer`s, which transitively GPU-gates ALL its logic — including the
//! live/cache reserve math, which is pure host integer arithmetic with no GPU
//! dependency. That gating wrongly excluded the reserve/clamp decision from
//! standard parallel CI (the symmetric KV-side `enforce_kv_reserve` math runs
//! in `laiath-cache` CI; the GDN side could only be exercised single-threaded
//! behind a real model load — see the offload test-gap register G-B1).
//!
//! This module holds the two pure decisions so they can be unit-tested in
//! parallel CI without a GPU. `GdnStatePool` calls into these; the GPU-gated
//! tests in `gdn_state_pool_test.rs` still exercise them end-to-end through a
//! real pool, but the arithmetic itself is now guarded here too.

/// W5 — clamp a requested live reserve to a value the pool can honor.
///
/// A reserve `>= num_slots` would starve the cache region entirely (a 0-cache
/// pool could never retain a snapshot), so the value is clamped to
/// `num_slots - 1` — at least one Cache slot always exists. A zero-slot pool
/// (disabled / no GDN layers) always returns 0.
#[inline]
pub fn clamp_reserved_live(num_slots: u32, requested: u32) -> u32 {
    if num_slots == 0 {
        0
    } else {
        requested.min(num_slots.saturating_sub(1))
    }
}

/// W5 — which operator warning (if any) a clamp decision should emit. Pure
/// classification so it can be asserted without capturing `tracing` output.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ReserveWarn {
    /// No signal — the reserve left a healthy cache region.
    None,
    /// The requested reserve was clamped down (it exceeded `num_slots - 1`):
    /// the cache region collapsed (≤1 slot at the limit) and prefix reuse is
    /// effectively defeated. Operator should raise `LAIATH_GDN_SNAPSHOT_SLOTS`.
    Clamped,
    /// The reserve was honored as-is but leaves a small cache region (≤2
    /// slots) — prefix reuse may thrash. Softer signal than `Clamped`.
    CacheSmall,
}

/// W5 — classify the warning for a `(num_slots, requested, clamped)` triple.
/// `clamped` is the output of [`clamp_reserved_live`]. The number of cache
/// slots after the reserve is `num_slots - clamped`.
///
/// `Clamped` takes precedence over `CacheSmall` (a clamp is the stronger
/// signal and already implies a small/collapsed cache region).
#[inline]
pub fn reserve_warning(num_slots: u32, requested: u32, clamped: u32) -> ReserveWarn {
    if num_slots == 0 {
        return ReserveWarn::None;
    }
    if clamped < requested {
        ReserveWarn::Clamped
    } else {
        let cache_slots = num_slots.saturating_sub(clamped);
        if cache_slots <= 2 {
            ReserveWarn::CacheSmall
        } else {
            ReserveWarn::None
        }
    }
}

/// W5 — may a `Cache` allocation proceed given the current free-slot count and
/// the live reserve? A `Cache` alloc must NOT drop the free count to or below
/// `reserved_live` (that floor is held for `Live` allocs — an active session's
/// fork/restore must always find a slot). `Live` allocs ignore this and may
/// consume any free slot.
///
/// `free_len` is the free-list length BEFORE the prospective pop.
#[inline]
pub fn cache_alloc_allowed(free_len: usize, reserved_live: u32) -> bool {
    free_len > reserved_live as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- clamp_reserved_live -------------------------------------------

    #[test]
    fn clamp_zero_slot_pool_is_always_zero() {
        assert_eq!(clamp_reserved_live(0, 0), 0);
        assert_eq!(clamp_reserved_live(0, 99), 0, "disabled pool ignores any request");
    }

    #[test]
    fn clamp_below_capacity_is_unchanged() {
        assert_eq!(clamp_reserved_live(16, 12), 12);
        assert_eq!(clamp_reserved_live(4, 2), 2);
        assert_eq!(clamp_reserved_live(4, 0), 0, "zero reserve = flat pool");
    }

    #[test]
    fn clamp_at_or_above_capacity_leaves_one_cache_slot() {
        // The exact production hazard: reserve = max_concurrent+4 >= num_slots.
        assert_eq!(clamp_reserved_live(4, 4), 3, "==num_slots clamps to n-1");
        assert_eq!(clamp_reserved_live(4, 99), 3, ">num_slots clamps to n-1");
        assert_eq!(clamp_reserved_live(16, 16), 15);
        assert_eq!(clamp_reserved_live(1, 5), 0, "1-slot pool: reserve clamps to 0");
    }

    // ---- reserve_warning -----------------------------------------------

    #[test]
    fn warn_none_when_cache_region_is_healthy() {
        // 16 slots, reserve 8 → 8 cache slots: plenty.
        assert_eq!(reserve_warning(16, 8, 8), ReserveWarn::None);
        // exactly 3 cache slots is still fine (> 2).
        assert_eq!(reserve_warning(16, 13, 13), ReserveWarn::None);
    }

    #[test]
    fn warn_clamped_when_request_exceeds_capacity() {
        // requested 99 > num_slots-1 → clamped to 3 → Clamped signal.
        assert_eq!(reserve_warning(4, 99, 3), ReserveWarn::Clamped);
        // requested == num_slots also clamps.
        assert_eq!(reserve_warning(16, 16, 15), ReserveWarn::Clamped);
    }

    #[test]
    fn warn_cache_small_when_honored_but_tight() {
        // 16 slots, reserve 14 honored as-is → 2 cache slots → CacheSmall.
        assert_eq!(reserve_warning(16, 14, 14), ReserveWarn::CacheSmall);
        // 4 slots, reserve 2 → 2 cache slots → CacheSmall.
        assert_eq!(reserve_warning(4, 2, 2), ReserveWarn::CacheSmall);
    }

    #[test]
    fn warn_clamped_takes_precedence_over_small() {
        // A clamp leaves 1 cache slot (small) but must report Clamped, the
        // stronger signal, not CacheSmall.
        assert_eq!(reserve_warning(4, 4, 3), ReserveWarn::Clamped);
    }

    #[test]
    fn warn_zero_slot_pool_is_silent() {
        assert_eq!(reserve_warning(0, 8, 0), ReserveWarn::None);
    }

    // ---- cache_alloc_allowed -------------------------------------------

    #[test]
    fn cache_alloc_refused_at_and_below_floor() {
        // reserve 2: free must be STRICTLY above 2 for a Cache alloc.
        assert!(cache_alloc_allowed(3, 2), "free 3 > reserve 2 → allowed");
        assert!(!cache_alloc_allowed(2, 2), "free 2 == reserve 2 → refused");
        assert!(!cache_alloc_allowed(1, 2), "free 1 < reserve 2 → refused");
        assert!(!cache_alloc_allowed(0, 2), "empty → refused");
    }

    #[test]
    fn cache_alloc_flat_pool_only_blocks_when_empty() {
        // reserve 0 (flat pool): Cache may take any slot, refused only when empty.
        assert!(cache_alloc_allowed(1, 0));
        assert!(cache_alloc_allowed(5, 0));
        assert!(!cache_alloc_allowed(0, 0), "empty pool: nothing to pop");
    }

    /// The full W5 partition, modeled purely: a 4-slot pool, reserve 2. Two
    /// Cache allocs succeed (free 4→2), the third is refused (would breach the
    /// floor); two Live allocs then consume the reserve down to empty. Mirrors
    /// the GPU test `w5_cache_alloc_refuses_live_reserve` with zero GPU.
    #[test]
    fn partition_model_matches_gpu_test_semantics() {
        let reserve = clamp_reserved_live(4, 2);
        assert_eq!(reserve, 2);
        let mut free = 4usize;
        // Cache alloc 0.
        assert!(cache_alloc_allowed(free, reserve));
        free -= 1; // 3
        // Cache alloc 1.
        assert!(cache_alloc_allowed(free, reserve));
        free -= 1; // 2
        // Cache alloc 2 must be refused (free == floor).
        assert!(!cache_alloc_allowed(free, reserve));
        // Live allocs ignore the floor (modeled: caller does not gate on it).
        free -= 1; // 1 (live 0)
        free -= 1; // 0 (live 1)
        assert_eq!(free, 0, "pool exhausted after 2 cache + 2 live");
    }
}
