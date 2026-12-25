// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Capability degrade reporting (plan C-9, L2-2).
//!
//! A degrade is a static per-model fact (`laiath_model::arches::degraded_capabilities`),
//! decided once per request at handler entry by `report_request_degrades`.
//! No engine event is involved.

use std::collections::BTreeSet;
use std::sync::Mutex;

use crate::metrics::ServerMetrics;
use crate::protocol::capability_gate::CapId;

/// Level of the degrade marker log line (user-confirmed: warn).
pub const DEGRADE_LOG_LEVEL: tracing::Level = tracing::Level::WARN;

/// Per-request set of degraded capability ids.
#[derive(Default)]
pub struct DegradeSink {
    ids: Mutex<BTreeSet<&'static str>>,
}

impl DegradeSink {
    pub fn new() -> Self {
        Self::default()
    }

    fn insert(&self, id: CapId) {
        self.ids.lock().unwrap().insert(id.as_str());
    }

    /// Degraded ids, sorted.
    pub fn ids(&self) -> Vec<&'static str> {
        self.ids.lock().unwrap().iter().copied().collect()
    }
}

/// Report one degraded capability: log the marker once per (model,id), count
/// the request, and record the id in the sink. Returns the marker line when it
/// was logged by this call.
pub fn report_degrade(
    metrics: &ServerMetrics,
    sink: &DegradeSink,
    model: &str,
    id: CapId,
    reason: &str,
) -> Option<String> {
    let marker = if metrics.first_capability_degrade_log(model, id.as_str()) {
        let line = format!("[capability] id={} state=degraded reason={}", id.as_str(), reason);
        // `tracing::warn!` needs a const level; keep it in step with DEGRADE_LOG_LEVEL.
        tracing::warn!(model = model, "{}", line);
        Some(line)
    } else {
        None
    };
    metrics.record_capability_degraded(id.as_str());
    sink.insert(id);
    marker
}

/// Run `report_degrade` for each id in `ids` (reason `server_fallback`).
pub fn report_degrades_for(metrics: &ServerMetrics, sink: &DegradeSink, model: &str, ids: &[&str]) {
    for name in ids {
        if let Some(id) = CapId::from_id(name) {
            report_degrade(metrics, sink, model, id, "server_fallback");
        }
    }
}

/// `report_degrades_for` over the ids `table` lists for `arch`.
pub fn report_request_degrades_with(
    table: &'static [(&'static str, &'static [&'static str])],
    metrics: &ServerMetrics,
    sink: &DegradeSink,
    model: &str,
    arch: &str,
) {
    report_degrades_for(metrics, sink, model, laiath_model::arches::degraded_in(table, arch));
}

/// Single handler entry: report the production table's degrades for `arch`.
/// Call once per request (never per decode step).
pub fn report_request_degrades(metrics: &ServerMetrics, sink: &DegradeSink, model: &str, arch: &str) {
    report_request_degrades_with(laiath_model::arches::degraded_table(), metrics, sink, model, arch);
}

/// Value of `x-laiath-capability-degraded` (ids sorted, comma-joined); `None`
/// when the sink is empty. Handlers wrap it in a header.
pub fn degrade_header(sink: &DegradeSink) -> Option<String> {
    let ids = sink.ids();
    if ids.is_empty() {
        None
    } else {
        Some(ids.join(","))
    }
}

/// Header name carrying the degraded capability ids (fixed by the user, OQ-4).
pub const DEGRADE_HEADER: &str = "x-laiath-capability-degraded";

/// Set `x-laiath-capability-degraded` on `resp` when the sink is non-empty.
#[cfg(feature = "http")]
pub fn apply_degrade_header(sink: &DegradeSink, mut resp: axum::response::Response) -> axum::response::Response {
    if let Some(v) = degrade_header(sink) {
        if let Ok(v) = axum::http::HeaderValue::from_str(&v) {
            resp.headers_mut()
                .insert(axum::http::HeaderName::from_static(DEGRADE_HEADER), v);
        }
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_degrade_header_present() {
        let m = ServerMetrics::new(None);
        let s = DegradeSink::new();
        report_degrade(&m, &s, "m", CapId::RadixCache, "r");
        report_degrade(&m, &s, "m", CapId::BatchedDecode, "r");
        assert_eq!(degrade_header(&s).as_deref(), Some("batched_decode,radix_cache"));
        for (name, src) in [
            ("openai", include_str!("openai/handler.rs")),
            ("anthropic", include_str!("anthropic/handler.rs")),
            ("responses", include_str!("responses/handler.rs")),
        ] {
            let body = src.split("#[cfg(test)]").next().unwrap();
            let count = |pat: &str| {
                body.lines()
                    .filter(|l| !l.trim().starts_with("//") && l.contains(pat))
                    .count()
            };
            assert!(count("report_request_degrades(") >= 1, "{name}: no entry report");
            assert!(
                count("apply_degrade_header(") >= 2,
                "{name}: stream head and non-stream response must both apply the header"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_degrade_header_absent() {
        let s = DegradeSink::new();
        assert!(degrade_header(&s).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[cfg(feature = "http")]
    fn capability_degrade_header_http_set() {
        use axum::response::IntoResponse;
        let m = ServerMetrics::new(None);
        let s = DegradeSink::new();
        report_degrade(&m, &s, "m", CapId::RadixCache, "r");
        report_degrade(&m, &s, "m", CapId::BatchedDecode, "r");
        let resp = apply_degrade_header(&s, "x".into_response());
        assert_eq!(
            resp.headers().get(DEGRADE_HEADER).unwrap(),
            "batched_decode,radix_cache"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[cfg(feature = "http")]
    fn capability_degrade_header_http_absent() {
        use axum::response::IntoResponse;
        let resp = apply_degrade_header(&DegradeSink::new(), "x".into_response());
        assert!(resp.headers().get(DEGRADE_HEADER).is_none());
    }

    fn counts(m: &ServerMetrics) -> Vec<(&'static str, u64)> {
        m.capability_degraded_counts()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_degrade_marker() {
        let m = ServerMetrics::new(None);
        let s = DegradeSink::new();
        let a = report_degrade(&m, &s, "m1", CapId::RadixCache, "r").unwrap();
        assert_eq!(a, "[capability] id=radix_cache state=degraded reason=r");
        let b = report_degrade(&m, &s, "m1", CapId::BatchedDecode, "r").unwrap();
        assert!(b.starts_with("[capability] id=batched_decode state=degraded reason="));
        assert!(report_degrade(&m, &s, "m1", CapId::RadixCache, "r").is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_degrade_counter() {
        let m = ServerMetrics::new(None);
        assert!(counts(&m).is_empty());
        for _ in 0..2 {
            report_degrade(&m, &DegradeSink::new(), "m1", CapId::RadixCache, "r");
        }
        assert_eq!(counts(&m), vec![("radix_cache", 2)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_degrade_log_once() {
        let m = ServerMetrics::new(None);
        let first = report_degrade(&m, &DegradeSink::new(), "m1", CapId::RadixCache, "r");
        let second = report_degrade(&m, &DegradeSink::new(), "m1", CapId::RadixCache, "r");
        assert!(first.is_some() && second.is_none());
        assert_eq!(counts(&m), vec![("radix_cache", 2)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capability_degrade_request_entry() {
        static TABLE: &[(&str, &[&str])] = &[("synthetic_arch_x", &["batched_decode", "radix_cache"])];
        let m = ServerMetrics::new(None);
        for n in 1..=2u64 {
            let s = DegradeSink::new();
            report_request_degrades_with(TABLE, &m, &s, "some_model", "synthetic_arch_x");
            assert_eq!(s.ids(), vec!["batched_decode", "radix_cache"]);
            assert_eq!(degrade_header(&s).as_deref(), Some("batched_decode,radix_cache"));
            assert_eq!(counts(&m), vec![("batched_decode", n), ("radix_cache", n)]);
        }
        let s = DegradeSink::new();
        report_request_degrades_with(TABLE, &m, &s, "q", "qwen35moe");
        assert!(s.ids().is_empty() && degrade_header(&s).is_none());
        let s = DegradeSink::new();
        report_request_degrades(&m, &s, "q", "qwen35moe");
        assert!(s.ids().is_empty() && degrade_header(&s).is_none());
    }
}
