// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Engine-level latency histograms (Plan v3, C5b / Policy P4).
//!
//! TTFT (time-to-first-token) and ITL (inter-token latency) histograms
//! live in `laiath-api` because they depend on per-request timing fields
//! owned by the engine's `RequestCtx`. Scheduler-level counters live in
//! `laiath-runtime::scheduler::SchedulerStats` (C5a). See `docs/architecture/authoritative-architecture.md` §7.1.
//!
//! `EngineMetrics` is process-wide. The engine thread records into it
//! at request-completion sites; HTTP handlers expose a snapshot on the
//! per-response `LaiathMetrics.histograms` field.

use hdrhistogram::Histogram;
use std::sync::Mutex;

use crate::metrics::{BucketHistogram, ITL_BUCKETS_MS, TTFT_BUCKETS_MS};

/// Process-wide latency histograms for the engine.
pub struct EngineMetrics {
    ttft_hist: Mutex<Histogram<u64>>,
    itl_hist: Mutex<Histogram<u64>>,

    // ---- MS6 parity (issue #1470): fixed-bucket Prometheus histograms ----
    // Additive to the hdrhistograms above (unchanged, still serve the
    // per-response quantile snapshot). These feed `/v1/metrics`
    // `engine:ttft_seconds_bucket` / `engine:itl_seconds_bucket` — data that
    // was previously computed here but never exposed on the Prometheus
    // surface at all.
    ttft_buckets: BucketHistogram,
    itl_buckets: BucketHistogram,
}

impl EngineMetrics {
    pub fn new() -> Self {
        Self {
            ttft_hist: Mutex::new(Histogram::new(3).expect("hdrhistogram::new(3) must succeed")),
            itl_hist: Mutex::new(Histogram::new(3).expect("hdrhistogram::new(3) must succeed")),
            ttft_buckets: BucketHistogram::new(TTFT_BUCKETS_MS),
            itl_buckets: BucketHistogram::new(ITL_BUCKETS_MS),
        }
    }

    /// Record one TTFT sample (milliseconds). Values < 1 are clamped to 1
    /// because `hdrhistogram` rejects 0.
    pub fn record_ttft(&self, ms: u64) {
        if let Ok(mut h) = self.ttft_hist.lock() {
            let _ = h.record(ms.max(1));
        }
        self.ttft_buckets.observe_ms(ms);
    }

    /// Record one ITL sample (milliseconds). Values < 1 are clamped to 1.
    pub fn record_itl(&self, ms: u64) {
        if let Ok(mut h) = self.itl_hist.lock() {
            let _ = h.record(ms.max(1));
        }
        self.itl_buckets.observe_ms(ms);
    }

    /// MS6 parity: cumulative `_bucket{le=}` counts + sum/count for TTFT.
    pub fn ttft_buckets(&self) -> &BucketHistogram {
        &self.ttft_buckets
    }

    /// MS6 parity: same, for inter-token latency.
    pub fn itl_buckets(&self) -> &BucketHistogram {
        &self.itl_buckets
    }

    /// Snapshot both histograms. Cheap; clones a handful of u64 values.
    pub fn snapshot(&self) -> HistogramSnapshot {
        let ttft = self
            .ttft_hist
            .lock()
            .map(|h| snapshot_hist(&h))
            .unwrap_or_default();
        let itl = self
            .itl_hist
            .lock()
            .map(|h| snapshot_hist(&h))
            .unwrap_or_default();
        HistogramSnapshot {
            ttft_ms: ttft,
            itl_ms: itl,
        }
    }
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct HistogramSnapshot {
    pub ttft_ms: HistogramValues,
    pub itl_ms: HistogramValues,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct HistogramValues {
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
    pub count: u64,
}

fn snapshot_hist(h: &Histogram<u64>) -> HistogramValues {
    HistogramValues {
        p50: h.value_at_quantile(0.50),
        p95: h.value_at_quantile(0.95),
        p99: h.value_at_quantile(0.99),
        max: h.max(),
        count: h.len(),
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn empty_snapshot_is_zero() {
        let m = EngineMetrics::new();
        let s = m.snapshot();
        assert_eq!(s.ttft_ms.count, 0);
        assert_eq!(s.itl_ms.count, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_and_snapshot_ttft() {
        let m = EngineMetrics::new();
        m.record_ttft(100);
        m.record_ttft(200);
        m.record_ttft(150);
        let s = m.snapshot();
        assert_eq!(s.ttft_ms.count, 3);
        assert!(s.ttft_ms.max >= 200);
        assert_eq!(s.itl_ms.count, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn zero_ms_clamped_to_one() {
        let m = EngineMetrics::new();
        m.record_ttft(0);
        let s = m.snapshot();
        assert_eq!(s.ttft_ms.count, 1);
        assert!(s.ttft_ms.max >= 1);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24d1_bucket_accessors_and_default() {
        // `Default` delegates to `new`; accessors expose the Prometheus bucket histograms.
        let m = EngineMetrics::default();
        assert_eq!(m.ttft_buckets().count(), 0);
        assert_eq!(m.itl_buckets().count(), 0);
        m.record_ttft(100);
        m.record_itl(50);
        m.record_itl(60);
        assert_eq!(m.ttft_buckets().count(), 1);
        assert_eq!(m.itl_buckets().count(), 2);
        assert!((m.itl_buckets().sum_seconds() - 0.110).abs() < 1e-9);
        assert_eq!(m.ttft_buckets().cumulative_counts_seconds().len(), TTFT_BUCKETS_MS.len());
    }
}
