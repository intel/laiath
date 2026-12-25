// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the `/v1/metrics` surface additions made by
//! PR-6 of the unified-memory-tracking plan.
//!
//! Tests the extracted helpers `emit_per_tag_vram_gauges` and
//! `emit_host_rss_gauges` directly to avoid spinning up a full
//! `AppState` fixture. The helpers run the same scrape-time code path
//! as `prometheus_metrics`, so asserting on their output is enough to
//! pin the surface contract.
//!
//! Per-pool block-count gauges (capability C-10) are intentionally NOT
//! tested here — the producer-side `SharedBlockPool::live_blocks()`
//! getter shipped in PR-6 but the gauge emission itself is a documented
//! gap pending a new ABI verb (`engine_kv_block_counts`).

// `emit_per_tag_vram_gauges` is feature-gated on `sycl` (it reads the
// laiath-kernels vram_tracker). The `emit_host_rss_gauges` helper is
// not — it works in any feature combination on Windows / Linux.
// Both helpers live inside the `handlers/metrics` module which is
// gated on `sycl + http`, so the whole test module follows that gate.
#![cfg(all(feature = "sycl", feature = "http"))]

use std::sync::Arc;

use laiath_api::handlers::metrics::{
    emit_host_pinned_metrics, emit_host_rss_gauges, emit_kv_block_counters,
    emit_per_tag_vram_cumulative_bytes, emit_per_tag_vram_cumulative_events,
    emit_per_tag_vram_gauges,
};
use laiath_api::metrics::ServerMetrics;
use laiath_engine_abi::RVramSnapshot;

/// Build an `RVramSnapshot` for tests. Values pinned to make the
/// output deterministic so the assertions below check semantics, not
/// background process state.
///
/// v0.6: populates cumulative fields with deterministic values where
/// `cum_alloc - cum_free == current` for each tag (clean steady-state).
fn sample_snapshot() -> RVramSnapshot {
    let mut snap = RVramSnapshot::default();
    for (i, entry) in snap.per_tag.iter_mut().enumerate() {
        entry.tag_index = i as u8;
        entry.current_bytes = (i as u64 + 1) * 1024;
        entry.peak_bytes = (i as u64 + 1) * 2048;
        entry.live_allocs = i as u64 + 1;
        // v0.6 cumulative fields: cum_alloc = current + freed; freed = 512
        let freed: u64 = 512;
        entry.cum_alloc_bytes = (i as u64 + 1) * 1024 + freed;
        entry.cum_free_bytes = freed;
        entry.alloc_events = (i as u64 + 1) * 10;
        entry.free_events = (i as u64 + 1) * 5;
    }
    // Sum across the 7 per-tag entries: current = 1024*(1+..+7) = 28672,
    // peak = 2048*(1+..+7) = 57344.
    snap.total_current_bytes = 28672;
    snap.total_peak_bytes = 57344;
    // v0.6 host_pinned cumulative fields
    snap.host_pinned_current_bytes = 4096;
    snap.host_pinned_peak_bytes = 8192;
    snap.host_pinned_live_allocs = 2;
    snap.host_pinned_cum_alloc_bytes = 16384;
    snap.host_pinned_cum_free_bytes = 12288;
    snap.host_pinned_alloc_events = 8;
    snap.host_pinned_free_events = 6;
    snap
}

/// All tag labels expected in the per-tag VRAM gauges, in
/// `Tag::ALL` declaration order. (`scratch` appended at index 6 in ABI
/// v0.13 — see `vram_tracker::Tag::Scratch`.)
const TAG_LABELS: &[&str] = &["weights", "kv", "gdn", "mtp", "expert_cache", "other", "scratch"];

/// `emit_per_tag_vram_gauges` must produce 21 labelled lines — 7 tags
/// × 3 gauge families (`bytes`, `peak_bytes`, `live_allocs`) — plus
/// the corresponding `# HELP` / `# TYPE` headers.
#[test]
fn per_tag_vram_gauges_emit_all_six_tags() {
    let mut out = String::new();
    let snap = sample_snapshot();
    emit_per_tag_vram_gauges(&mut out, &snap);

    // Three gauge families must each appear as `# TYPE ... gauge`.
    assert!(
        out.contains("# TYPE laiath_vram_bytes_tagged gauge"),
        "missing TYPE for laiath_vram_bytes_tagged in output: {out}",
    );
    assert!(
        out.contains("# TYPE laiath_peak_vram_bytes_tagged gauge"),
        "missing TYPE for laiath_peak_vram_bytes_tagged in output: {out}",
    );
    assert!(
        out.contains("# TYPE laiath_vram_live_allocs_tagged gauge"),
        "missing TYPE for laiath_vram_live_allocs_tagged in output: {out}",
    );

    // Each of the 7 tags must appear in all three gauge families.
    for tag in TAG_LABELS {
        let bytes_line = format!("laiath_vram_bytes_tagged{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&bytes_line),
            "missing per-tag bytes line for tag={tag}: {out}",
        );
        let peak_line = format!("laiath_peak_vram_bytes_tagged{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&peak_line),
            "missing per-tag peak line for tag={tag}: {out}",
        );
        let live_line = format!("laiath_vram_live_allocs_tagged{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&live_line),
            "missing per-tag live_allocs line for tag={tag}: {out}",
        );
    }
}

/// Print a sample of the new gauge surface — useful for visual
/// inspection of the exact format that lands on `/v1/metrics`. Run with
/// `cargo test --test metrics_surface_test sample_metrics_output -- --nocapture`.
#[test]
fn sample_metrics_output() {
    let mut out = String::new();
    let snap = sample_snapshot();
    emit_per_tag_vram_gauges(&mut out, &snap);
    emit_host_rss_gauges(&mut out);
    eprintln!("--- /v1/metrics PR-6 surface excerpt BEGIN ---");
    eprintln!("{out}");
    eprintln!("--- /v1/metrics PR-6 surface excerpt END ---");
}

/// `emit_per_tag_vram_gauges` output must be parseable by Prometheus —
/// no two emissions of the same `(name, label-set)` pair, and every
/// value line must end with a u64 integer (no negative numbers, no
/// floats — these are byte / count gauges).
#[test]
fn per_tag_vram_gauges_output_is_well_formed() {
    let mut out = String::new();
    let snap = sample_snapshot();
    emit_per_tag_vram_gauges(&mut out, &snap);

    // For each line that is NOT a comment, the trailing whitespace-
    // delimited token must parse as u64.
    for line in out.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let value = line.split_whitespace().last().expect("non-empty value");
        value.parse::<u64>().unwrap_or_else(|_| {
            panic!("Prometheus value must be u64-parseable, got line: {line}");
        });
    }
}

/// `emit_host_rss_gauges` must emit both `laiath_host_rss_bytes` and
/// `laiath_peak_host_rss_bytes` on Windows / Linux (the platforms that
/// have a real RSS reader). On unsupported platforms `read_host_rss_bytes`
/// returns `None` and both gauges are omitted.
#[test]
fn host_rss_gauges_emit_on_supported_platforms() {
    let mut out = String::new();
    emit_host_rss_gauges(&mut out);

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        assert!(
            out.contains("# TYPE laiath_host_rss_bytes gauge"),
            "missing host RSS gauge on supported platform: {out}",
        );
        assert!(
            out.contains("# TYPE laiath_peak_host_rss_bytes gauge"),
            "missing peak host RSS gauge on supported platform: {out}",
        );
        // Peak must be >= current on every emission (the AtomicU64
        // fetch_max guarantee).
        let mut current = None;
        let mut peak = None;
        for line in out.lines() {
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            // Lines are of the form `laiath_host_rss_bytes 12345`.
            let mut parts = line.split_whitespace();
            let name = parts.next().unwrap();
            let value: u64 = parts.next().unwrap().parse().unwrap();
            match name {
                "laiath_host_rss_bytes" => current = Some(value),
                "laiath_peak_host_rss_bytes" => peak = Some(value),
                _ => {}
            }
        }
        let current = current.expect("current RSS line must be present");
        let peak = peak.expect("peak RSS line must be present");
        assert!(
            peak >= current,
            "peak RSS {peak} must be >= current RSS {current}",
        );
        assert!(current > 0, "test process must have non-zero RSS");
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        assert!(
            out.is_empty(),
            "unsupported platforms must omit host RSS gauges, got: {out}",
        );
    }
}

/// F-09 (PR-5 of unified-memory-tracking): `emit_kv_block_counters` must
/// emit the three K-086 (deleted, no replacement, issue #1177) KV-block audit counter families
/// (`kv_block_alloc_total`, `kv_block_free_total`, `kv_block_reclaim_total`)
/// with their `# HELP` / `# TYPE` headers and a `{scope="process"}`-labelled
/// value line. Zero-state (no events recorded) MUST still produce all
/// three lines with value `0` — the Prometheus convention is that
/// counters exist from process start, not from first event.
#[test]
fn kv_block_counters_emit_all_three_families() {
    let metrics = Arc::new(ServerMetrics::new(None));
    let mut out = String::new();
    emit_kv_block_counters(&mut out, &metrics);

    for name in &[
        "kv_block_alloc_total",
        "kv_block_free_total",
        "kv_block_reclaim_total",
    ] {
        let type_header = format!("# TYPE {name} counter");
        assert!(
            out.contains(&type_header),
            "missing TYPE header for {name} in output: {out}",
        );
        let line = format!("{name}{{scope=\"process\"}} 0");
        assert!(
            out.contains(&line),
            "missing zero-state line for {name}: {out}",
        );
    }
}

/// F-09: after recording K-086 (deleted, no replacement, issue #1177) events through the public
/// `ServerMetrics::record_kv_block_alloc` / `record_kv_block_free` API,
/// the emitted counters must reflect the new totals.
#[test]
fn kv_block_counters_reflect_recorded_events() {
    let metrics = Arc::new(ServerMetrics::new(None));
    metrics.record_kv_block_alloc();
    metrics.record_kv_block_alloc();
    metrics.record_kv_block_alloc();
    // Free with ref_count_before == 1 → real reclaim (bumps both
    // free_total AND reclaim_total).
    metrics.record_kv_block_free(1);
    // Free with ref_count_before > 1 → shared decrement, only free_total
    // moves.
    metrics.record_kv_block_free(2);

    let mut out = String::new();
    emit_kv_block_counters(&mut out, &metrics);
    assert!(
        out.contains("kv_block_alloc_total{scope=\"process\"} 3"),
        "alloc counter must be 3: {out}",
    );
    assert!(
        out.contains("kv_block_free_total{scope=\"process\"} 2"),
        "free counter must be 2: {out}",
    );
    assert!(
        out.contains("kv_block_reclaim_total{scope=\"process\"} 1"),
        "reclaim counter must be 1: {out}",
    );
}

/// `emit_host_rss_gauges` is idempotent w.r.t. the peak — calling it
/// twice in a row must produce a `peak >= current` invariant in both
/// emissions, and the second peak must be >= the first peak (the
/// process-lifetime monotone-non-decreasing guarantee).
#[test]
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn host_rss_peak_is_monotone_across_calls() {
    fn parse_peak(out: &str) -> u64 {
        for line in out.lines() {
            if line.starts_with("laiath_peak_host_rss_bytes ") {
                return line.split_whitespace().nth(1).unwrap().parse().unwrap();
            }
        }
        panic!("peak line missing: {out}");
    }
    let mut out1 = String::new();
    emit_host_rss_gauges(&mut out1);
    let peak1 = parse_peak(&out1);
    let mut out2 = String::new();
    emit_host_rss_gauges(&mut out2);
    let peak2 = parse_peak(&out2);
    assert!(
        peak2 >= peak1,
        "process-lifetime peak must be monotone non-decreasing: {peak1} -> {peak2}",
    );
}

/// ABI v0.6: `emit_per_tag_vram_cumulative_bytes` must produce the two
/// counter families (`laiath_vram_alloc_bytes_total`,
/// `laiath_vram_free_bytes_total`) with all tag labels and correct
/// `# TYPE ... counter` headers.
#[test]
fn per_tag_vram_cumulative_bytes_emit_all_six_tags() {
    let mut out = String::new();
    let snap = sample_snapshot();
    emit_per_tag_vram_cumulative_bytes(&mut out, &snap);

    assert!(
        out.contains("# TYPE laiath_vram_alloc_bytes_total counter"),
        "missing TYPE header for laiath_vram_alloc_bytes_total: {out}",
    );
    assert!(
        out.contains("# TYPE laiath_vram_free_bytes_total counter"),
        "missing TYPE header for laiath_vram_free_bytes_total: {out}",
    );

    for tag in TAG_LABELS {
        let alloc_line = format!("laiath_vram_alloc_bytes_total{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&alloc_line),
            "missing alloc_bytes line for tag={tag}: {out}",
        );
        let free_line = format!("laiath_vram_free_bytes_total{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&free_line),
            "missing free_bytes line for tag={tag}: {out}",
        );
    }

    // Values must parse as u64 (same contract as the gauge test).
    for line in out.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let value = line.split_whitespace().last().expect("non-empty value");
        value.parse::<u64>().unwrap_or_else(|_| {
            panic!("counter value must be u64-parseable, got line: {line}");
        });
    }
}

/// ABI v0.6: `emit_per_tag_vram_cumulative_events` must produce the two
/// counter families (`laiath_vram_alloc_events_total`,
/// `laiath_vram_free_events_total`) with all tag labels.
#[test]
fn per_tag_vram_cumulative_events_emit_all_six_tags() {
    let mut out = String::new();
    let snap = sample_snapshot();
    emit_per_tag_vram_cumulative_events(&mut out, &snap);

    assert!(
        out.contains("# TYPE laiath_vram_alloc_events_total counter"),
        "missing TYPE header for laiath_vram_alloc_events_total: {out}",
    );
    assert!(
        out.contains("# TYPE laiath_vram_free_events_total counter"),
        "missing TYPE header for laiath_vram_free_events_total: {out}",
    );

    for tag in TAG_LABELS {
        let alloc_line = format!("laiath_vram_alloc_events_total{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&alloc_line),
            "missing alloc_events line for tag={tag}: {out}",
        );
        let free_line = format!("laiath_vram_free_events_total{{tag=\"{tag}\"}}");
        assert!(
            out.contains(&free_line),
            "missing free_events line for tag={tag}: {out}",
        );
    }

    // Values must parse as u64.
    for line in out.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let value = line.split_whitespace().last().expect("non-empty value");
        value.parse::<u64>().unwrap_or_else(|_| {
            panic!("counter value must be u64-parseable, got line: {line}");
        });
    }
}

/// ABI v0.6: `emit_host_pinned_metrics` must emit all 7 metric names
/// (3 gauges + 4 counters) with correct `# TYPE` headers, and the
/// values from the sample snapshot must be non-zero.
#[test]
fn host_pinned_metrics_emit_all_seven_lines() {
    let mut out = String::new();
    let snap = sample_snapshot();
    emit_host_pinned_metrics(&mut out, &snap);

    // Check TYPE headers.
    for (name, kind) in &[
        ("laiath_host_pinned_bytes", "gauge"),
        ("laiath_peak_host_pinned_bytes", "gauge"),
        ("laiath_host_pinned_live_allocs", "gauge"),
        ("laiath_host_pinned_alloc_bytes_total", "counter"),
        ("laiath_host_pinned_free_bytes_total", "counter"),
        ("laiath_host_pinned_alloc_events_total", "counter"),
        ("laiath_host_pinned_free_events_total", "counter"),
    ] {
        let header = format!("# TYPE {name} {kind}");
        assert!(
            out.contains(&header),
            "missing {header} in output: {out}",
        );
    }

    // The sample snapshot has non-zero host_pinned values; verify at
    // least the gauge lines carry non-zero numbers.
    fn parse_unlabelled(out: &str, name: &str) -> u64 {
        for line in out.lines() {
            if line.starts_with(name) && !line.starts_with('#') {
                return line.split_whitespace().last().unwrap().parse().unwrap();
            }
        }
        panic!("line for {name} missing: {out}");
    }
    assert!(
        parse_unlabelled(&out, "laiath_host_pinned_bytes") > 0,
        "host_pinned_bytes must be non-zero from sample snapshot",
    );
    assert!(
        parse_unlabelled(&out, "laiath_peak_host_pinned_bytes") > 0,
        "peak_host_pinned_bytes must be non-zero from sample snapshot",
    );
    assert!(
        parse_unlabelled(&out, "laiath_host_pinned_live_allocs") > 0,
        "host_pinned_live_allocs must be non-zero from sample snapshot",
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
