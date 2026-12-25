// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for `MetricsLayer` — K-086 (deleted, no replacement, issue #1177) event aggregation into
//! `ServerMetrics` (unified-memory-tracking PR-5).
//!
//! These tests drive a LOCAL subscriber via
//! `tracing::subscriber::with_default` so they don't fight other tests
//! in the same binary over the process-global subscriber. Each test
//! emits synthetic K-086 (deleted, no replacement, issue #1177) events with the exact field shape produced by
//! `laiath-cache/src/memory.rs:121-126,174-180` and asserts the
//! aggregated counters match.

use std::sync::Arc;

use tracing_subscriber::layer::{Layer, SubscriberExt};

use laiath_api::metrics::ServerMetrics;
use laiath_api::metrics_layer::{k086_targets_filter, MetricsLayer};

/// `block_alloc` events must each bump `kv_block_alloc_total` by one.
/// `block_free` events with `ref_count_before > 1` must NOT bump
/// `kv_block_reclaim_total` (they only bump `kv_block_free_total`).
#[test]
fn block_alloc_increments_counter() {
    let metrics = Arc::new(ServerMetrics::new(None));
    let layer = MetricsLayer::new(metrics.clone()).with_filter(k086_targets_filter());
    let subscriber = tracing_subscriber::registry().with(layer);
    tracing::subscriber::with_default(subscriber, || {
        // Match the producer's field shape verbatim (memory.rs:121-126).
        // `block_id` is u32 and `size_bytes` is usize in the producer.
        tracing::trace!(
            target: "laiath_cache::memory",
            event = "block_alloc",
            block_id = 42u32,
            size_bytes = 65536u64,
            caller = "test",
        );
        tracing::trace!(
            target: "laiath_cache::memory",
            event = "block_alloc",
            block_id = 43u32,
            size_bytes = 65536u64,
            caller = "test",
        );
    });
    assert_eq!(metrics.kv_block_alloc_total(), 2);
    assert_eq!(metrics.kv_block_free_total(), 0);
    assert_eq!(metrics.kv_block_reclaim_total(), 0);
}

/// `block_free` with `ref_count_before == 1` must bump both
/// `kv_block_free_total` AND `kv_block_reclaim_total`. With `> 1`, only
/// the free counter advances.
#[test]
fn block_free_with_rc_one_increments_reclaim() {
    let metrics = Arc::new(ServerMetrics::new(None));
    let layer = MetricsLayer::new(metrics.clone()).with_filter(k086_targets_filter());
    let subscriber = tracing_subscriber::registry().with(layer);
    tracing::subscriber::with_default(subscriber, || {
        // Reclaim: refcount went from 1 to 0, block returned to pool.
        tracing::trace!(
            target: "laiath_cache::memory",
            event = "block_free",
            block_id = 1u32,
            ref_count_before = 1u64,
            caller = "test",
        );
        // Shared-block decrement: refcount went from 2 to 1, block stays.
        tracing::trace!(
            target: "laiath_cache::memory",
            event = "block_free",
            block_id = 2u32,
            ref_count_before = 2u64,
            caller = "test",
        );
    });
    assert_eq!(metrics.kv_block_free_total(), 2);
    assert_eq!(metrics.kv_block_reclaim_total(), 1);
    assert_eq!(metrics.kv_block_alloc_total(), 0);
}

/// Events on unrelated targets must NOT increment any K-086 (deleted, no replacement, issue #1177) counter.
/// Guards against the layer accidentally observing every TRACE event
/// in the process (which would be a 4-order-of-magnitude blast radius).
#[test]
fn unrelated_target_does_not_affect_counters() {
    let metrics = Arc::new(ServerMetrics::new(None));
    let layer = MetricsLayer::new(metrics.clone()).with_filter(k086_targets_filter());
    let subscriber = tracing_subscriber::registry().with(layer);
    tracing::subscriber::with_default(subscriber, || {
        tracing::trace!(
            target: "some::other::module",
            event = "block_alloc",
            block_id = 42u32,
            size_bytes = 65536u64,
        );
        tracing::info!(
            target: "laiath::api",
            event = "block_free",
            ref_count_before = 1u64,
        );
    });
    assert_eq!(metrics.kv_block_alloc_total(), 0);
    assert_eq!(metrics.kv_block_free_total(), 0);
    assert_eq!(metrics.kv_block_reclaim_total(), 0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
