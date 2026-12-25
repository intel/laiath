// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: CORS header shape is server-configuration level
// (no workload coupling). `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

//! CORS preflight and response-header tests for the read-only/mutation split.
//!
//! Tests run against the axum router in-process (no real engine or GPU).
//!
//! Gating: `#[cfg(all(feature = "sycl", feature = "http"))]`. Ideally the
//! header assertions should run on `--features http` alone, but the crate
//! gates `pub mod state;` and `pub mod server;` themselves behind
//! `feature = "sycl"` (see `src/lib.rs:36-49`) because `AppState::engine`
//! carries an `OnceLock<Engine>` and `Engine` is a sycl-only type. Lifting
//! that requires either trait-object'ing `Engine` or splitting `AppState`
//! into a sycl-independent header — a separate task. Until then, CORS
//! header assertions are dual-gated.

#[cfg(all(feature = "sycl", feature = "http"))]
mod inner {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    use laiath_api::server::{build_router, build_router_with_cors};

    // Re-use the test state helper from mock_engine_test (same crate).
    // We define a minimal one here to avoid coupling to that module's internals.
    use std::sync::{Arc, OnceLock};
    use std::sync::atomic::AtomicBool;
    use laiath_api::state::AppState;
    use laiath_api::metrics::ServerMetrics;

    fn test_state_for_cors() -> AppState {
        use std::collections::HashMap;
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            default_max_tokens: 256,
            default_system: Arc::new("You are helpful.".to_string()),
            model_aliases: Arc::new(HashMap::new()),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics: Arc::new(ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            max_ctx: 4096,
            request_log: None,
            response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(laiath_api::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    /// GET /v1/metrics with Origin header should get ACAO: * back (default policy).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_cors_get_metrics_default_star() {
        let app = build_router_with_cors(test_state_for_cors(), "*");
        let req = Request::builder()
            .method("GET")
            .uri("/v1/metrics")
            .header("Origin", "http://example.com")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let acao = resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert_eq!(acao, "*", "GET /v1/metrics should return ACAO: *");
    }

    /// OPTIONS preflight on /v1/metrics should return 200 with CORS headers.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_cors_options_preflight_metrics() {
        let app = build_router_with_cors(test_state_for_cors(), "*");
        let req = Request::builder()
            .method("OPTIONS")
            .uri("/v1/metrics")
            .header("Origin", "http://example.com")
            .header("Access-Control-Request-Method", "GET")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert!(
            resp.status() == StatusCode::OK || resp.status() == StatusCode::NO_CONTENT,
            "OPTIONS preflight should return 200 or 204, got {}",
            resp.status()
        );
        let acao = resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert_eq!(acao, "*", "OPTIONS preflight should have ACAO: *");
        let acam = resp.headers()
            .get("access-control-allow-methods")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            acam.contains("GET"),
            "Allow-Methods should contain GET, got: {acam}"
        );
    }

    /// POST /v1/chat/completions should NOT receive CORS headers (mutation route).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_cors_post_chat_no_cors_headers() {
        let app = build_router_with_cors(test_state_for_cors(), "*");
        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("Origin", "http://example.com")
            .header("Content-Type", "application/json")
            .body(Body::from(r#"{"model":"x","messages":[]}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let acao = resp.headers().get("access-control-allow-origin");
        assert!(
            acao.is_none(),
            "POST /v1/chat/completions must NOT have Access-Control-Allow-Origin"
        );
    }

    /// With cors_origin="off", read-only routes also get no CORS headers.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_cors_off_disables_cors() {
        let app = build_router_with_cors(test_state_for_cors(), "off");
        let req = Request::builder()
            .method("GET")
            .uri("/v1/stats")
            .header("Origin", "http://example.com")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let acao = resp.headers().get("access-control-allow-origin");
        assert!(
            acao.is_none(),
            "cors_origin=off should produce no ACAO header on GET /v1/stats"
        );
    }

    /// With a specific origin, that origin is reflected back.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_cors_specific_origin_reflected() {
        let app = build_router_with_cors(test_state_for_cors(), "http://127.0.0.1:8090");
        let req = Request::builder()
            .method("GET")
            .uri("/v1/stats")
            .header("Origin", "http://127.0.0.1:8090")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        let acao = resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert_eq!(
            acao, "http://127.0.0.1:8090",
            "Specific origin should be reflected in ACAO"
        );
    }

    /// The default router (`build_router`) sends no CORS headers, even for a loopback origin.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_default_router_sends_no_cors_headers() {
        let app = build_router(test_state_for_cors());
        let req = Request::builder()
            .method("GET")
            .uri("/v1/stats")
            .header("Origin", "http://127.0.0.1:3000")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers().get("access-control-allow-origin").is_none(),
            "default router must not send ACAO"
        );
    }

    /// A loopback browser origin may POST (the guard only blocks foreign origins).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_loopback_origin_post_allowed() {
        let app = build_router(test_state_for_cors());
        let req = Request::builder()
            .method("POST")
            .uri("/v1/stats/reset-session")
            .header("Origin", "http://localhost:5173")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_ne!(resp.status(), StatusCode::FORBIDDEN);
    }
}

#[cfg(not(all(feature = "sycl", feature = "http")))]
#[test]
fn cors_test_requires_sycl_http() {
    // No-op placeholder so `cargo test` still sees a test file.
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
