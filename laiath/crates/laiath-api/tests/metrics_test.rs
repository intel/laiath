// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level
// (Prometheus metric shape / stats endpoints) and have no workload
// coupling — `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! Integration tests for `ServerMetrics` + the `/v1/metrics`, `/v1/stats`,
//! and `/v1/stats/reset-session` endpoints (issue #74).
//!
//! Structure:
//!   - §A: unit-level tests on `ServerMetrics` directly (no HTTP).
//!   - §B: integration tests against the axum router (need sycl+http+anthropic).
//!
//! The §A lane only requires the default feature set — useful when oneAPI
//! isn't available (e.g. CI without Intel SDK).

// ---------------------------------------------------------------------------
// §A — ServerMetrics unit tests (no HTTP, no GPU)
// ---------------------------------------------------------------------------

use std::path::PathBuf;

use laiath_api::metrics::ServerMetrics;

fn tmp_path(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    p.push(format!("laiath_metrics_test_{name}_{nanos}"));
    std::fs::create_dir_all(&p).unwrap();
    p.join("metrics.json")
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_record_request_complete_bumps_counters() {
    let sm = ServerMetrics::new(None);
    sm.record_request_complete("qwen", 100, 50, 10, 2_000, 8_000, 75, 12);

    let session = sm.snapshot_session();
    let alltime = sm.snapshot_alltime();
    assert_eq!(session.total_requests, 1);
    assert_eq!(alltime.total_requests, 1);
    assert_eq!(session.total_prompt_tokens, 100);
    assert_eq!(session.total_completion_tokens, 50);
    assert_eq!(session.total_cached_tokens, 10);
    assert_eq!(session.total_prefill_duration_us, 2_000);
    assert_eq!(session.total_generation_duration_us, 8_000);
    // Per-model bucket populated on both scopes.
    let s_pm = session.per_model.get("qwen").expect("per-model bucket");
    assert_eq!(s_pm.total_requests, 1);
    assert_eq!(s_pm.total_prompt_tokens, 100);
    let a_pm = alltime.per_model.get("qwen").expect("per-model bucket");
    assert_eq!(a_pm.total_requests, 1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_reset_session_preserves_alltime() {
    let sm = ServerMetrics::new(None);
    sm.record_request_complete("m1", 10, 5, 2, 100, 500, 12, 5);
    sm.record_request_complete("m1", 20, 10, 4, 200, 1_000, 24, 10);

    sm.reset_session();

    let session = sm.snapshot_session();
    let alltime = sm.snapshot_alltime();
    assert_eq!(session.total_requests, 0);
    assert_eq!(session.total_prompt_tokens, 0);
    assert!(session.per_model.is_empty());
    assert_eq!(alltime.total_requests, 2);
    assert_eq!(alltime.total_prompt_tokens, 30);

    // Histograms should also be reset.
    let hist = sm.snapshot_histograms();
    assert_eq!(hist.sample_count, 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_atomic_persist_no_partial_file() {
    // Simulate: write persists cleanly, and no _tmp file is left behind.
    let path = tmp_path("atomic_persist");
    let sm = ServerMetrics::new(Some(path.clone()));
    sm.record_request_complete("qwen", 100, 50, 10, 1_000, 5_000, 50, 20);
    sm.persist_alltime().expect("persist_alltime should succeed");
    assert!(path.exists(), "metrics.json must exist after persist");

    let dir = path.parent().unwrap();
    let has_tmp = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().ends_with("_tmp.json"));
    assert!(!has_tmp, "no _tmp.json files should remain after atomic persist");
    let _ = std::fs::remove_dir_all(dir);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_orphan_tmp_json_swept_on_init() {
    // Plant a metrics_tmp.json, then construct a ServerMetrics — orphan
    // must be swept.
    let path = tmp_path("orphan_sweep");
    let dir = path.parent().unwrap();
    let tmp = dir.join("metrics_tmp.json");
    std::fs::write(&tmp, b"partial garbage from a crashed writer").unwrap();
    assert!(tmp.exists());

    let _sm = ServerMetrics::new(Some(path.clone()));

    assert!(!tmp.exists(), "orphan metrics_tmp.json must be swept");
    let _ = std::fs::remove_dir_all(dir);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_cross_session_persistence() {
    // Record N requests, drop server, re-instantiate — alltime survives.
    let path = tmp_path("cross_session");

    {
        let sm = ServerMetrics::new(Some(path.clone()));
        for _ in 0..3 {
            sm.record_request_complete("model-a", 50, 25, 0, 500, 2_500, 30, 10);
        }
        sm.persist_alltime().expect("persist");
    }

    // Re-open.
    let sm2 = ServerMetrics::new(Some(path.clone()));
    let alltime = sm2.snapshot_alltime();
    assert_eq!(alltime.total_requests, 3, "alltime must survive restart");
    assert_eq!(alltime.total_prompt_tokens, 150);
    assert_eq!(alltime.total_completion_tokens, 75);
    // Session is fresh on restart.
    let session = sm2.snapshot_session();
    assert_eq!(session.total_requests, 0);

    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_histogram_quantiles_within_tolerance() {
    // Inject 1000 TTFT samples uniformly in [1, 1000]ms. Expected quantiles:
    //   p50  ≈ 500  (±3%)
    //   p95  ≈ 950  (±3%)
    //   p99  ≈ 990  (±3%)
    let sm = ServerMetrics::new(None);
    for i in 1..=1000u64 {
        // Vary ttft and tpot so both histograms fill.
        sm.record_request_complete("m", 10, 5, 0, 100, 500, i, i / 10);
    }
    let h = sm.snapshot_histograms();
    assert_eq!(h.sample_count, 1000);

    // HDR histogram quantiles are bucketed — use generous tolerance.
    assert!(
        (480..=520).contains(&h.ttft_p50),
        "ttft_p50 expected ~500, got {}",
        h.ttft_p50
    );
    assert!(
        (930..=970).contains(&h.ttft_p95),
        "ttft_p95 expected ~950, got {}",
        h.ttft_p95
    );
    assert!(
        (980..=1000).contains(&h.ttft_p99),
        "ttft_p99 expected ~990, got {}",
        h.ttft_p99
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_model_specific_counters() {
    let sm = ServerMetrics::new(None);
    sm.record_request_complete("model-a", 10, 5, 0, 100, 500, 12, 5);
    sm.record_request_complete("model-b", 20, 10, 2, 200, 1_000, 24, 10);
    sm.record_request_complete("model-a", 30, 15, 5, 300, 1_500, 36, 15);

    let session = sm.snapshot_session();
    // Global counters aggregate all models.
    assert_eq!(session.total_requests, 3);
    assert_eq!(session.total_prompt_tokens, 60);

    // Per-model buckets split correctly.
    let a = session.per_model.get("model-a").unwrap();
    assert_eq!(a.total_requests, 2);
    assert_eq!(a.total_prompt_tokens, 40);

    let b = session.per_model.get("model-b").unwrap();
    assert_eq!(b.total_requests, 1);
    assert_eq!(b.total_prompt_tokens, 20);
}


#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_mirror_replaces_counts() {
    let sm = ServerMetrics::new(None);
    sm.record_expert_cache(100, 5);
    let s = sm.snapshot_session();
    assert_eq!(s.expert_cache_hits, 100);
    assert_eq!(s.expert_cache_misses, 5);
    // Subsequent calls mirror, not add.
    sm.record_expert_cache(150, 7);
    let s = sm.snapshot_session();
    assert_eq!(s.expert_cache_hits, 150);
    assert_eq!(s.expert_cache_misses, 7);
}

/// Issue #75: simulate two requests' worth of ExpertCache activity being
/// mirrored into the aggregator. The ExpertCache counters are cumulative
/// monotonic — the aggregator mirrors them, so the final snapshot should
/// reflect the last record call, and the derived hit-rate should match
/// `hits / (hits + misses)`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_expert_cache_hit_rate_aggregates_across_requests() {
    let sm = ServerMetrics::new(None);

    // Request 1: ExpertCache reports 100 hits, 25 misses cumulatively.
    sm.record_expert_cache(100, 25);
    let s = sm.snapshot_session();
    assert_eq!(s.expert_cache_hits, 100);
    assert_eq!(s.expert_cache_misses, 25);
    let rate1 = s.expert_cache_hits as f32
        / (s.expert_cache_hits + s.expert_cache_misses) as f32;
    assert!(
        (rate1 - 0.8).abs() < 1e-6,
        "hit_rate after req1 must be 0.8, got {rate1}"
    );

    // Request 2: ExpertCache now reports 200 hits, 50 misses cumulatively.
    // (The aggregator mirrors — it does NOT add 100+25 to the stored value.)
    sm.record_expert_cache(200, 50);
    let s = sm.snapshot_session();
    assert_eq!(s.expert_cache_hits, 200, "must mirror, not add");
    assert_eq!(s.expert_cache_misses, 50);
    let rate2 = s.expert_cache_hits as f32
        / (s.expert_cache_hits + s.expert_cache_misses) as f32;
    assert!(
        (rate2 - 0.8).abs() < 1e-6,
        "hit_rate after req2 must be 0.8, got {rate2}"
    );
    assert!(rate2 > 0.0, "hit_rate must be non-zero after mirror");

    // Alltime scope mirrors too.
    let a = sm.snapshot_alltime();
    assert_eq!(a.expert_cache_hits, 200);
    assert_eq!(a.expert_cache_misses, 50);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_scheduler_event_tracks_admitted_rejected_and_p95() {
    let sm = ServerMetrics::new(None);
    sm.record_scheduler_event(1, 0, 3);
    sm.record_scheduler_event(1, 0, 8);
    sm.record_scheduler_event(0, 1, 5);
    let s = sm.snapshot_session();
    assert_eq!(s.scheduler_admitted, 2);
    assert_eq!(s.scheduler_rejected, 1);
    // High-water-mark of 8.
    assert_eq!(s.scheduler_queue_depth_p95, 8);
}

// ---------------------------------------------------------------------------
// §B — HTTP integration tests (require sycl+http+anthropic to compile).
// ---------------------------------------------------------------------------

#[cfg(all(feature = "sycl", feature = "http"))]
mod http_tests {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc, OnceLock};
    use std::thread;

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use serde_json::Value;
    use tower::ServiceExt;

    use laiath_api::engine::{Job, Outcome, TokenEvent};
    use laiath_api::metrics::ServerMetrics;
    use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
    use laiath_api::server::build_router;
    use laiath_api::state::{AppState, EngineHandles};

    // `pub(crate)` so §C's negative-control test can reuse the
    // succeeding mock engine instead of duplicating it.
    pub(crate) fn build_state_with_metrics(metrics: Arc<ServerMetrics>) -> AppState {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        let metrics_for_engine = metrics.clone();
        thread::spawn(move || {
            while let Ok(Job::Chat(job)) = job_rx.recv() {
                let n = 10u32;
                let _ = job.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: n });
                let _ = job.tok_tx.try_send(TokenEvent::Content("ok".into()));
                // Emit a request-complete sample so §B tests can observe
                // non-zero counters without needing a real engine thread.
                metrics_for_engine.record_request_complete(
                    "test-model", n, 1, 0, 1_000, 2_000, 5, 2,
                );
                let _ = job.done.send(Ok(Outcome {
                    prompt_tokens: n,
                    completion_tokens: 1,
                    reasoning_tokens: 0,
                    content_tokens: 1,
                    prefill_ms: 1,
                    decode_ms: 2,
                    server_ttft_ms: 1,
                    sys_decode_active_ms: 0,
                    sys_decode_tokens: 0,
                    finish_reason: FinishReason::Stop,
                    actual_prefill_tokens: n,
                    cache_efficiency: 0.0,
                    expert_cache_hit_rate: 0.0,
                    histograms: None,
                    features: laiath_api::engine::FeatureTrace::default(),
                    error_detail: None,
                    session_slot: 0,
                    matched_stop_sequence: None,
                }));
            }
        });

        let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
        let _ = engine_arc.set(EngineHandles {
            job_tx,
            model_card: Arc::new(ModelCard {
                id: "test-model".to_string(),
                object: "model",
                created: 0,
                owned_by: "laiath",
            }),
            arch: "qwen35moe".to_string(),
            engine_metrics: Arc::new(laiath_api::engine_metrics::EngineMetrics::new()),
        });
        let mut aliases = HashMap::new();
        aliases.insert("claude-sonnet-4-6".to_string(), "test-model".to_string());
        AppState {
            engine: engine_arc,
            ready: Arc::new(AtomicBool::new(true)),
            default_max_tokens: 256,
            default_system: Arc::new("You are a helpful assistant.".to_string()),
            model_aliases: Arc::new(aliases),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics,
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            max_ctx: 4096,
            request_log: None,
            response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(laiath_api::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    async fn body_bytes(resp: axum::response::Response) -> Vec<u8> {
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec()
    }

    fn get(uri: &str) -> Request<Body> {
        Request::builder()
            .method("GET")
            .uri(uri)
            .body(Body::empty())
            .unwrap()
    }

    fn post_empty(uri: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .body(Body::empty())
            .unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_prometheus_endpoint_valid_format() {
        let metrics = Arc::new(ServerMetrics::new(None));
        // Seed with a couple of requests so counters + histograms are non-empty.
        for _ in 0..3 {
            metrics.record_request_complete("test-model", 20, 5, 2, 500, 1_500, 18, 7);
        }
        let state = build_state_with_metrics(metrics);
        let app = build_router(state);

        let resp = app.oneshot(get("/v1/metrics")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get("content-type")
            .map(|v| v.to_str().unwrap().to_string())
            .unwrap_or_default();
        assert!(
            ct.contains("text/plain"),
            "Prometheus content-type must be text/plain (got {ct})"
        );

        let bytes = body_bytes(resp).await;
        let text = String::from_utf8(bytes).unwrap();

        // Sanity: essential metric names are present.
        assert!(text.contains("laiath_requests_total"));
        assert!(text.contains("laiath_ttft_milliseconds"));
        assert!(text.contains("laiath_prefill_milliseconds"));
        assert!(text.contains("laiath_tpot_milliseconds"));
        assert!(text.contains("laiath_expert_cache_hits_total"));

        // Count counter-value lines (exclude `# HELP`/`# TYPE` meta lines and
        // histogram buckets). Must have ≥ 20 counter rows per spec.
        let counter_lines = text
            .lines()
            .filter(|l| !l.starts_with('#') && l.contains("{scope="))
            .count();
        assert!(
            counter_lines >= 20,
            "expected ≥ 20 counter lines, got {counter_lines}\n---\n{text}"
        );

        // Must have ≥ 3 summary metric families (ttft / tpot / prefill).
        // Issue #75 follow-up: these emit `# TYPE <name> summary` now —
        // `quantile=` labels on a `histogram` type is a Prometheus format
        // error.
        let summary_families = text
            .lines()
            .filter(|l| l.starts_with("# TYPE ") && l.ends_with(" summary"))
            .count();
        assert!(
            summary_families >= 3,
            "expected ≥ 3 summary families, got {summary_families}"
        );

        // Histogram-type declaration must NOT appear for the quantile-based
        // `*_milliseconds` latency metrics. The `*_seconds` families
        // (laiath_prefill_seconds / laiath_ttft_seconds, #1470) are real
        // `_bucket{le=}` histograms by design and are not covered here.
        let legacy_histogram = text
            .lines()
            .any(|l| {
                l.starts_with("# TYPE laiath_")
                    && l.ends_with(" histogram")
                    && l.contains("_milliseconds")
            });
        assert!(
            !legacy_histogram,
            "latency metric declared as `histogram` — must be `summary` (Prometheus format fix)"
        );

        // `_bucket{quantile="..."}` lines are invalid (that's the old
        // malformed histogram output). The summary format drops `_bucket`.
        assert!(
            !text.contains("_bucket{quantile="),
            "summary format must not emit `_bucket{{quantile=`"
        );

        // Each summary family must ship `{quantile="0.5"}`, `_count`, `_sum`.
        for name in [
            "laiath_ttft_milliseconds",
            "laiath_tpot_milliseconds",
            "laiath_prefill_milliseconds",
        ] {
            let q50 = format!("{name}{{quantile=\"0.5\"}}");
            let q95 = format!("{name}{{quantile=\"0.95\"}}");
            let q99 = format!("{name}{{quantile=\"0.99\"}}");
            let count = format!("{name}_count");
            let sum = format!("{name}_sum");
            assert!(text.contains(&q50), "missing {q50}\n---\n{text}");
            assert!(text.contains(&q95), "missing {q95}");
            assert!(text.contains(&q99), "missing {q99}");
            assert!(text.contains(&count), "missing {count}");
            assert!(text.contains(&sum), "missing {sum}");
        }
    }

    /// Issue #75 follow-up: exhaustive validator for the summary format.
    /// Feeds 1000 samples and verifies the 5 required lines per family
    /// (3 × quantile + count + sum) parse cleanly as `u64`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_prometheus_summary_format_valid() {
        use regex::Regex;

        let metrics = Arc::new(ServerMetrics::new(None));
        for i in 1..=1000u64 {
            metrics.record_request_complete("m", 10, 5, 0, 100, 500, i, i / 10);
        }
        let state = build_state_with_metrics(metrics);
        let app = build_router(state);

        let resp = app.oneshot(get("/v1/metrics")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let text = String::from_utf8(body_bytes(resp).await).unwrap();

        // Compose per-family regex set and check each required line parses.
        // Values are u64 — the regex enforces that (no `.`, no `NaN`).
        let quantile_re = Regex::new(r#"^(?P<name>laiath_[a-z_]+)\{quantile="(?P<q>0\.5|0\.95|0\.99)"\} (?P<v>\d+)$"#).unwrap();
        let count_re = Regex::new(r"^(?P<name>laiath_[a-z_]+)_count (?P<v>\d+)$").unwrap();
        let sum_re = Regex::new(r"^(?P<name>laiath_[a-z_]+)_sum (?P<v>\d+)$").unwrap();

        let mut by_name: HashMap<String, (u32, u32, u32)> = HashMap::new();
        for line in text.lines() {
            if let Some(caps) = quantile_re.captures(line) {
                let name = caps.name("name").unwrap().as_str().to_string();
                by_name.entry(name).or_default().0 += 1;
            } else if let Some(caps) = count_re.captures(line) {
                let name = caps.name("name").unwrap().as_str().to_string();
                by_name.entry(name).or_default().1 += 1;
            } else if let Some(caps) = sum_re.captures(line) {
                let name = caps.name("name").unwrap().as_str().to_string();
                by_name.entry(name).or_default().2 += 1;
            }
        }

        for family in [
            "laiath_ttft_milliseconds",
            "laiath_tpot_milliseconds",
            "laiath_prefill_milliseconds",
        ] {
            let entry = by_name
                .get(family)
                .unwrap_or_else(|| panic!("summary family {family} missing"));
            assert_eq!(entry.0, 3, "{family}: expected 3 quantile lines, got {}", entry.0);
            assert_eq!(entry.1, 1, "{family}: expected 1 _count line, got {}", entry.1);
            assert_eq!(entry.2, 1, "{family}: expected 1 _sum line, got {}", entry.2);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_json_stats_schema() {
        let metrics = Arc::new(ServerMetrics::new(None));
        metrics.record_request_complete("test-model", 10, 5, 1, 100, 500, 20, 5);
        let state = build_state_with_metrics(metrics);
        let app = build_router(state);

        let resp = app.oneshot(get("/v1/stats")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = body_bytes(resp).await;
        let v: Value = serde_json::from_slice(&bytes).expect("response must be JSON");

        let obj = v.as_object().expect("top-level must be object");
        // Required top-level keys.
        for key in ["session", "alltime", "histograms", "saved_at"] {
            assert!(obj.contains_key(key), "missing top-level key `{key}`");
        }
        let session = obj.get("session").unwrap().as_object().unwrap();
        assert!(session.contains_key("total_requests"));
        assert!(session.contains_key("per_model"));
        let alltime = obj.get("alltime").unwrap().as_object().unwrap();
        assert_eq!(alltime.get("total_requests").unwrap().as_u64().unwrap(), 1);
        let hist = obj.get("histograms").unwrap().as_object().unwrap();
        for key in [
            "ttft_p50",
            "ttft_p95",
            "ttft_p99",
            "tpot_p50",
            "prefill_p50",
            "sample_count",
        ] {
            assert!(hist.contains_key(key), "missing histogram field `{key}`");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_reset_session_preserves_alltime_http() {
        let metrics = Arc::new(ServerMetrics::new(None));
        metrics.record_request_complete("test-model", 10, 5, 0, 100, 500, 10, 5);
        metrics.record_request_complete("test-model", 20, 8, 0, 200, 800, 20, 8);
        let state = build_state_with_metrics(metrics.clone());
        let app = build_router(state);

        let resp = app.oneshot(post_empty("/v1/stats/reset-session")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);

        let session = metrics.snapshot_session();
        let alltime = metrics.snapshot_alltime();
        assert_eq!(session.total_requests, 0);
        assert_eq!(alltime.total_requests, 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_concurrent_requests_non_decreasing() {
        // Fire 4 concurrent requests through the mock engine; verify
        // `total_requests` counter sees ≥ 4 by the time they all settle.
        let metrics = Arc::new(ServerMetrics::new(None));
        let state = build_state_with_metrics(metrics.clone());
        let app = build_router(state);

        let payload = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
            "max_tokens": 4
        });

        let mut handles = Vec::new();
        for _ in 0..4 {
            let app = app.clone();
            let body = serde_json::to_vec(&payload).unwrap();
            handles.push(tokio::spawn(async move {
                let req = Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap();
                let resp = app.oneshot(req).await.unwrap();
                resp.status()
            }));
        }
        for h in handles {
            let st = h.await.unwrap();
            assert_eq!(st, StatusCode::OK);
        }

        // Counter must have observed ≥ 4 requests (mock engine calls
        // record_request_complete once per request).
        let alltime = metrics.snapshot_alltime();
        assert!(
            alltime.total_requests >= 4,
            "expected >= 4 requests, got {}",
            alltime.total_requests
        );
    }
}

// ---------------------------------------------------------------------------
// §C — `requests_failed` (N6) failure-path tests.
//
// §A already covers `ServerMetrics::record_request_failed()` in isolation
// (`record_request_failed_bumps_both_scopes`, in `src/metrics.rs`). What
// these tests cover instead is that the REAL handler code actually reaches
// that call on each of its failure branches — i.e. they drive
// `chat_completions` / `messages` end-to-end through a mock engine that
// fails, and assert the counter moved by exactly 1.
//
// Branches exercised (see `src/protocol/openai/handler.rs` and
// `src/protocol/anthropic/handler.rs`):
//   - `engine.job_tx.send(..).is_err()`        — dispatch failure
//   - `done_rx.await == Ok(Err(e))`            — engine returned an error
//   - `done_rx.await == Err(_)`                — engine dropped the oneshot
// in both the non-streaming and the streaming response assemblers.
// ---------------------------------------------------------------------------

#[cfg(all(feature = "sycl", feature = "http"))]
mod requests_failed_tests {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc, OnceLock};
    use std::thread;

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    use laiath_api::engine::Job;
    use laiath_api::error::ApiError;
    use laiath_api::metrics::ServerMetrics;
    use laiath_api::protocol::openai::schema::ModelCard;
    use laiath_api::server::build_router;
    use laiath_api::state::{AppState, EngineHandles};

    /// Wrap a (possibly already-dead) `job_tx` into a ready `AppState`
    /// carrying `metrics`, so every failure branch below observes the same
    /// counter instance the handler bumps.
    fn state_with(job_tx: mpsc::Sender<Job>, metrics: Arc<ServerMetrics>) -> AppState {
        let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
        let _ = engine_arc.set(EngineHandles {
            job_tx,
            model_card: Arc::new(ModelCard {
                id: "test-model".to_string(),
                object: "model",
                created: 0,
                owned_by: "laiath",
            }),
            arch: "qwen35moe".to_string(),
            engine_metrics: Arc::new(laiath_api::engine_metrics::EngineMetrics::new()),
        });
        let mut aliases = HashMap::new();
        aliases.insert("claude-sonnet-4-6".to_string(), "test-model".to_string());
        AppState {
            engine: engine_arc,
            ready: Arc::new(AtomicBool::new(true)),
            default_max_tokens: 256,
            default_system: Arc::new("You are a helpful assistant.".to_string()),
            model_aliases: Arc::new(aliases),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics,
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            max_ctx: 4096,
            request_log: None,
            response_store: Arc::new(
                laiath_api::protocol::responses::store::ResponseStore::new(),
            ),
            decisions: Arc::new(laiath_api::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    /// Engine channel whose receiver is already gone — `job_tx.send()` fails,
    /// driving the dispatch-failure branch.
    fn state_dispatch_fails(metrics: Arc<ServerMetrics>) -> AppState {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        drop(job_rx);
        state_with(job_tx, metrics)
    }

    /// Engine that accepts the job then reports an error on the oneshot,
    /// driving the `Ok(Err(e))` branch.
    fn state_engine_errors(metrics: Arc<ServerMetrics>) -> AppState {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        thread::spawn(move || {
            while let Ok(Job::Chat(job)) = job_rx.recv() {
                // `tok_tx` is dropped with `job` at end of iteration, which
                // closes the token stream the handler is draining.
                let _ = job.done.send(Err(ApiError::internal("synthetic engine failure")));
            }
        });
        state_with(job_tx, metrics)
    }

    /// Engine that accepts the job and then dies without answering, driving
    /// the `Err(_)` (oneshot dropped) branch.
    fn state_engine_drops_oneshot(metrics: Arc<ServerMetrics>) -> AppState {
        let (job_tx, job_rx) = mpsc::channel::<Job>();
        thread::spawn(move || {
            while let Ok(job) = job_rx.recv() {
                drop(job);
            }
        });
        state_with(job_tx, metrics)
    }

    fn post_json(uri: &str, body: &serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(body).unwrap()))
            .unwrap()
    }

    fn chat_body(stream: bool) -> serde_json::Value {
        serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
            "max_tokens": 4
        })
    }

    /// Drain the whole response body. Required for streaming: the
    /// `record_request_failed()` call lives inside the SSE generator, so it
    /// only runs once the stream has been consumed to completion.
    async fn drain(resp: axum::response::Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// Assert both metric scopes moved by exactly `n`.
    fn assert_failed(metrics: &ServerMetrics, n: u64, what: &str) {
        assert_eq!(
            metrics.snapshot_session().requests_failed, n,
            "{what}: session-scope requests_failed"
        );
        assert_eq!(
            metrics.snapshot_alltime().requests_failed, n,
            "{what}: alltime-scope requests_failed"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_dispatch_failure() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_dispatch_fails(metrics.clone()));
        assert_failed(&metrics, 0, "before request");

        let resp = app.oneshot(post_json("/v1/chat/completions", &chat_body(false)))
            .await
            .unwrap();
        // `ApiError::engine_dead()` renders as 500.
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after dispatch failure");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_non_streaming_engine_error() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/chat/completions", &chat_body(false)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = drain(resp).await;
        assert!(
            body.contains("synthetic engine failure"),
            "engine error must reach the client envelope: {body}"
        );

        assert_failed(&metrics, 1, "after non-streaming engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_non_streaming_oneshot_drop() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_drops_oneshot(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/chat/completions", &chat_body(false)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after non-streaming oneshot drop");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_streaming_engine_error() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/chat/completions", &chat_body(true)))
            .await
            .unwrap();
        // SSE headers were already flushed, so the engine error is reported
        // inside the stream rather than as an HTTP error status.
        assert_eq!(resp.status(), StatusCode::OK);
        let body = drain(resp).await;
        assert!(
            body.contains("server_internal_error"),
            "streaming error frame must be tagged server_internal_error: {body}"
        );

        assert_failed(&metrics, 1, "after streaming engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_streaming_oneshot_drop() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_drops_oneshot(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/chat/completions", &chat_body(true)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after streaming oneshot drop");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_anthropic_non_streaming_engine_error() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        let body = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after anthropic non-streaming engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_anthropic_streaming_engine_error() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        let body = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = drain(resp).await;
        assert!(
            body.contains("overloaded_error"),
            "anthropic stream must emit a terminal error event: {body}"
        );

        assert_failed(&metrics, 1, "after anthropic streaming engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_anthropic_dispatch_failure() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_dispatch_fails(metrics.clone()));

        let body = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let resp = app.oneshot(post_json("/v1/messages", &body)).await.unwrap();
        // The Anthropic surface reports dispatch failure as 503 overloaded_error.
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after anthropic dispatch failure");
    }

    fn responses_body(stream: bool) -> serde_json::Value {
        serde_json::json!({
            "model": "test-model",
            "input": "hi",
            "stream": stream,
            "max_output_tokens": 4
        })
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_responses_dispatch_failure() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_dispatch_fails(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/responses", &responses_body(false)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after responses dispatch failure");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_responses_non_streaming_engine_error() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/responses", &responses_body(false)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after responses non-streaming engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_responses_non_streaming_oneshot_drop() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_drops_oneshot(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/responses", &responses_body(false)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after responses non-streaming oneshot drop");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_responses_streaming_engine_error() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/responses", &responses_body(true)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = drain(resp).await;
        assert!(
            body.contains("response.failed"),
            "responses stream must terminate with response.failed: {body}"
        );

        assert_failed(&metrics, 1, "after responses streaming engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_on_responses_streaming_oneshot_drop() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_drops_oneshot(metrics.clone()));

        let resp = app.oneshot(post_json("/v1/responses", &responses_body(true)))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = drain(resp).await;

        assert_failed(&metrics, 1, "after responses streaming oneshot drop");
    }

    /// Negative control: a successful request must NOT touch the counter.
    /// Pairs with the live smoke test (which saw 0/0 across 3 completions)
    /// but pins it deterministically in CI.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_stays_zero_on_success() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let state = super::http_tests::build_state_with_metrics(metrics.clone());
        let app = build_router(state);

        for _ in 0..3 {
            let resp = app
                .clone()
                .oneshot(post_json("/v1/chat/completions", &chat_body(false)))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = drain(resp).await;
        }
        assert_failed(&metrics, 0, "after 3 successful completions");
    }

    /// The counter must also be visible on the Prometheus surface — a bump
    /// that never reaches `/v1/metrics` is not observable by an operator.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/metrics",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn requests_failed_rendered_in_prometheus_output() {
        let metrics = Arc::new(ServerMetrics::new(None));
        let app = build_router(state_engine_errors(metrics.clone()));

        // Baseline: both scopes render 0 before any failure.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = drain(resp).await;
        assert!(
            text.contains("laiath_requests_failed_total{scope=\"session\"} 0"),
            "baseline session counter must render 0:\n{text}"
        );

        // Two failures.
        for _ in 0..2 {
            let resp = app
                .clone()
                .oneshot(post_json("/v1/chat/completions", &chat_body(false)))
                .await
                .unwrap();
            let _ = drain(resp).await;
        }
        assert_failed(&metrics, 2, "after two engine errors");

        let resp = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = drain(resp).await;
        assert!(
            text.contains("laiath_requests_failed_total{scope=\"session\"} 2"),
            "session-scope counter must render 2:\n{text}"
        );
        assert!(
            text.contains("laiath_requests_failed_total{scope=\"alltime\"} 2"),
            "alltime-scope counter must render 2:\n{text}"
        );
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
