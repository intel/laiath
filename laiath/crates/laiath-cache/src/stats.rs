// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Cache observability traits (K-084 (cache-observability — deleted, no replacement, issue #1177)).
//
// `CacheStats` is the minimal hit/miss/eviction contract every cache in
// LAIATH implements. `PagedStats` extends it for paged caches that own
// block pools (BlockPool, future RadixTree-backed caches).
//
// Provided methods (`hit_rate`, `total_accesses`, `free_blocks`,
// `utilization`) centralise the arithmetic so callers don't re-derive it.
// Defaults on `total_tokens_cached`, `shared_blocks`, and `cow_copies`
// return 0 — shared_blocks/cow_copies are blocked on `docs/architecture/authoritative-architecture.md` G-4 (CoW via
// RadixTree); total_tokens_cached is optional per-impl.

/// Minimal hit/miss/eviction contract for any cache.
pub trait CacheStats {
    /// Cumulative cache hits since construction (or last reset).
    fn hits(&self) -> u64;

    /// Cumulative cache misses since construction (or last reset).
    fn misses(&self) -> u64;

    /// Cumulative evictions since construction. Implementations should
    /// sum reactive + proactive eviction paths where both exist.
    fn evictions(&self) -> u64;

    /// Ratio of hits to total accesses in `[0.0, 1.0]`. Returns `0.0`
    /// when there have been no accesses yet (avoids division by zero and
    /// gives a well-defined initial state for dashboards).
    fn hit_rate(&self) -> f64 {
        let total = self.hits() + self.misses();
        if total == 0 {
            0.0
        } else {
            self.hits() as f64 / total as f64
        }
    }

    /// Sum of hits and misses. Convenience accessor so callers can avoid
    /// hand-rolling the sum.
    fn total_accesses(&self) -> u64 {
        self.hits() + self.misses()
    }
}

/// Extension of `CacheStats` for caches that expose block-level paging.
pub trait PagedStats: CacheStats {
    /// Total number of blocks in the backing pool.
    fn total_blocks(&self) -> u64;

    /// Currently allocated (in-use) blocks.
    fn allocated_blocks(&self) -> u64;

    /// Total number of cached tokens across all blocks. Default `0` for
    /// impls that don't yet track per-block token counts.
    fn total_tokens_cached(&self) -> u64 {
        0
    }

    /// Number of blocks currently shared via prefix CoW. Default `0` —
    /// non-zero values are blocked on `docs/architecture/authoritative-architecture.md` G-4 (RadixTree).
    fn shared_blocks(&self) -> u64 {
        0
    }

    /// Cumulative copy-on-write copies issued. Default `0` — non-zero
    /// values are blocked on `docs/architecture/authoritative-architecture.md` G-4 (RadixTree).
    fn cow_copies(&self) -> u64 {
        0
    }

    /// Number of free blocks. Uses `saturating_sub` so a bookkeeping
    /// error (allocated > total) cannot underflow into `u64::MAX`.
    fn free_blocks(&self) -> u64 {
        self.total_blocks().saturating_sub(self.allocated_blocks())
    }

    /// Fraction of blocks allocated in `[0.0, 1.0]`. Returns `0.0` for
    /// an empty pool (`total_blocks == 0`) rather than NaN.
    fn utilization(&self) -> f64 {
        if self.total_blocks() == 0 {
            0.0
        } else {
            self.allocated_blocks() as f64 / self.total_blocks() as f64
        }
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M1/M2 cache
    // traits -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention.
    use super::*;

    struct MockCache {
        h: u64,
        m: u64,
        e: u64,
    }

    impl CacheStats for MockCache {
        fn hits(&self) -> u64 {
            self.h
        }
        fn misses(&self) -> u64 {
            self.m
        }
        fn evictions(&self) -> u64 {
            self.e
        }
    }

    struct MockPaged {
        base: MockCache,
        total: u64,
        allocated: u64,
    }

    impl CacheStats for MockPaged {
        fn hits(&self) -> u64 {
            self.base.hits()
        }
        fn misses(&self) -> u64 {
            self.base.misses()
        }
        fn evictions(&self) -> u64 {
            self.base.evictions()
        }
    }

    impl PagedStats for MockPaged {
        fn total_blocks(&self) -> u64 {
            self.total
        }
        fn allocated_blocks(&self) -> u64 {
            self.allocated
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hit_rate_zero_when_no_accesses() {
        let c = MockCache { h: 0, m: 0, e: 0 };
        assert_eq!(c.hit_rate(), 0.0);
        assert_eq!(c.total_accesses(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hit_rate_standard_ratio() {
        let c = MockCache { h: 3, m: 1, e: 0 };
        assert!((c.hit_rate() - 0.75).abs() < 1e-9);
        assert_eq!(c.total_accesses(), 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn utilization_zero_when_empty_pool() {
        let p = MockPaged {
            base: MockCache { h: 0, m: 0, e: 0 },
            total: 0,
            allocated: 0,
        };
        assert_eq!(p.utilization(), 0.0);
        assert_eq!(p.free_blocks(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn utilization_standard_ratio() {
        let p = MockPaged {
            base: MockCache { h: 0, m: 0, e: 0 },
            total: 10,
            allocated: 4,
        };
        assert!((p.utilization() - 0.4).abs() < 1e-9);
        assert_eq!(p.free_blocks(), 6);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn free_blocks_saturates_on_overflow() {
        // If a bookkeeping bug reports allocated > total, free_blocks
        // must saturate at 0 rather than wrap into u64::MAX.
        let p = MockPaged {
            base: MockCache { h: 0, m: 0, e: 0 },
            total: 5,
            allocated: 10,
        };
        assert_eq!(p.free_blocks(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn paged_defaults_are_zero() {
        let p = MockPaged {
            base: MockCache { h: 0, m: 0, e: 0 },
            total: 16,
            allocated: 0,
        };
        assert_eq!(p.total_tokens_cached(), 0);
        assert_eq!(p.shared_blocks(), 0);
        assert_eq!(p.cow_copies(), 0);
    }

    mod __laiath_dump {
        laiath_test_meta::dump_meta_test!();
    }
}
