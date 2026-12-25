// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Unit tests for ExpertCache LRU logic (CPU-only, no GPU required).
//
// Tests the cache eviction and keying behavior using a MockLruCache
// that mirrors ExpertCache's slot/key/eviction logic without GPU pointers.

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::collections::HashMap;

/// Minimal mock of ExpertCache's LRU behavior.
struct MockLruCache {
    slots: Vec<Option<(u32, u32)>>,  // (layer, expert)
    key_to_slot: HashMap<(u32, u32), usize>,
    tick: u64,
    lru_ticks: Vec<u64>,
    /// Capacity stash kept for invariants in tests below; some test
    /// builds end up not consulting it. Suppressed at the field level.
    #[allow(dead_code)]
    n_slots: usize,
    hits: u64,
    misses: u64,
}

impl MockLruCache {
    fn new(n_slots: usize) -> Self {
        Self {
            slots: vec![None; n_slots],
            key_to_slot: HashMap::new(),
            tick: 0,
            lru_ticks: vec![0; n_slots],
            n_slots,
            hits: 0,
            misses: 0,
        }
    }

    /// Returns true if cache hit, false if miss.
    fn access(&mut self, layer: u32, expert: u32) -> bool {
        let key = (layer, expert);
        self.tick += 1;

        if let Some(&slot_idx) = self.key_to_slot.get(&key) {
            self.lru_ticks[slot_idx] = self.tick;
            self.hits += 1;
            return true;
        }

        self.misses += 1;
        let slot_idx = self.find_evict_slot();

        if let Some(old_key) = self.slots[slot_idx].take() {
            self.key_to_slot.remove(&old_key);
        }

        self.slots[slot_idx] = Some(key);
        self.lru_ticks[slot_idx] = self.tick;
        self.key_to_slot.insert(key, slot_idx);
        false
    }

    fn find_evict_slot(&self) -> usize {
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.is_none() {
                return i;
            }
        }
        self.lru_ticks.iter().enumerate()
            .min_by_key(|&(_, t)| t)
            .map(|(i, _)| i)
            .unwrap()
    }

    fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_hit_miss() {
    let mut cache = MockLruCache::new(4);

    // First access: always miss
    assert!(!cache.access(0, 5));
    assert_eq!(cache.misses, 1);
    assert_eq!(cache.hits, 0);

    // Second access to same: hit
    assert!(cache.access(0, 5));
    assert_eq!(cache.hits, 1);

    // Different expert: miss
    assert!(!cache.access(0, 10));
    assert_eq!(cache.misses, 2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_lru_eviction() {
    let mut cache = MockLruCache::new(3);

    // Fill 3 slots
    cache.access(0, 0);
    cache.access(0, 1);
    cache.access(0, 2);
    assert_eq!(cache.key_to_slot.len(), 3);

    // Access slot 0 again to make it most recent
    cache.access(0, 0);

    // Add a 4th: should evict slot 1 (LRU)
    cache.access(0, 3);
    assert_eq!(cache.key_to_slot.len(), 3);
    assert!(!cache.key_to_slot.contains_key(&(0, 1))); // evicted
    assert!(cache.key_to_slot.contains_key(&(0, 0)));   // still present (was re-accessed)
    assert!(cache.key_to_slot.contains_key(&(0, 2)));   // still present
    assert!(cache.key_to_slot.contains_key(&(0, 3)));   // newly added
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_cross_layer_keying() {
    let mut cache = MockLruCache::new(4);

    // Same expert ID in different layers should be separate entries
    cache.access(0, 5);
    cache.access(1, 5);
    assert_eq!(cache.key_to_slot.len(), 2);

    // Each should hit independently
    assert!(cache.access(0, 5));
    assert!(cache.access(1, 5));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_budget_sizing() {
    // Simulates the slot calculation from ExpertCacheConfig
    let gate_bytes = 288usize;
    let up_bytes = 288;
    let down_bytes = 352;
    let raw_slot = gate_bytes + up_bytes + down_bytes;
    let slot_bytes = (raw_slot + 255) & !255; // 256-byte aligned
    assert_eq!(slot_bytes, 1024); // 928 -> 1024 after alignment

    // 512 MB budget
    let budget = 512 * 1024 * 1024;
    let n_slots = budget / slot_bytes;
    assert_eq!(n_slots, 524288);

    // 5 GB budget (typical dGPU)
    let budget_5gb = 5 * 1024 * 1024 * 1024usize;
    let n_slots_5gb = budget_5gb / slot_bytes;
    // Coverage: n_slots / (256 experts * 40 layers)
    let total_instances = 256 * 40;
    let coverage = n_slots_5gb as f64 / total_instances as f64;
    assert!(coverage > 1.0, "5GB should cover more than all expert instances");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_lru_order_preserved() {
    let mut cache = MockLruCache::new(3);

    // Access in order: 0, 1, 2
    cache.access(0, 0);
    cache.access(0, 1);
    cache.access(0, 2);

    // Re-access 0 (most recent), then 1 (second most recent)
    cache.access(0, 0);
    cache.access(0, 1);

    // Next miss should evict 2 (least recently used)
    cache.access(0, 99);
    assert!(!cache.key_to_slot.contains_key(&(0, 2)));
    assert!(cache.key_to_slot.contains_key(&(0, 0)));
    assert!(cache.key_to_slot.contains_key(&(0, 1)));
    assert!(cache.key_to_slot.contains_key(&(0, 99)));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_hit_rate_after_warmup() {
    let mut cache = MockLruCache::new(16);

    // Simulate a workload with some locality:
    // 8 "hot" experts accessed repeatedly + occasional cold access
    let hot_experts: Vec<u32> = (0..8).collect();

    // Warmup: access each hot expert once
    for &e in &hot_experts {
        cache.access(0, e);
    }
    cache.hits = 0;
    cache.misses = 0;

    // Workload: mostly hot experts (90% hit pattern)
    for i in 0..100 {
        if i % 10 == 0 {
            // Cold access
            cache.access(0, 100 + i);
        } else {
            // Hot access
            cache.access(0, hot_experts[i as usize % hot_experts.len()]);
        }
    }

    let rate = cache.hit_rate();
    assert!(rate > 0.8, "Expected >80% hit rate with locality, got {:.1}%", rate * 100.0);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
