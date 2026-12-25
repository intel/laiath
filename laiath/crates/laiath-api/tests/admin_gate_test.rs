// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: admin-route mounting is server-configuration level
// (no workload coupling). `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

//! Admin-route gating tests: the admin routes (`/shutdown`, `/v1/admin/*`)
//! control the process and the cache and the server has no authentication, so
//! they are mounted only when `RouterOptions::enable_admin` is set and never
//! accept a browser `Origin`.
//!
//! Tests run against the axum router in-process (no real engine or GPU).
//! Gating matches `cors_test.rs`: `sycl` + `http`.

#[cfg(all(feature = "sycl", feature = "http"))]
mod inner {
    use std::collections::HashMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, OnceLock};

    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    use laiath_api::metrics::ServerMetrics;
    use laiath_api::request_guard::HostCheck;
    use laiath_api::server::{build_router_with_options, RouterOptions};
    use laiath_api::state::AppState;

    const ADMIN_GET: &[&str] = &["/v1/admin/sysman/status", "/v1/admin/debug/dump"];
    const ADMIN_POST: &[&str] = &[
        "/v1/admin/decisions/preflight",
        "/v1/admin/decisions/cache/flush",
        "/v1/admin/sysman/enable",
        "/v1/admin/sysman/disable",
        "/v1/admin/gpu/bw-profile",
        "/v1/admin/cache/open_session",
        "/v1/admin/cache/set_priority",
        "/v1/admin/cache/pin",
        "/v1/admin/cache/demote",
        "/v1/admin/cache/release",
        "/shutdown",
    ];

    fn test_state() -> AppState {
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

    fn router(cors_origin: &str, enable_admin: bool) -> axum::Router {
        build_router_with_options(
            test_state(),
            &RouterOptions {
                cors_origin: cors_origin.to_string(),
                enable_admin,
                host_check: HostCheck::for_bind("127.0.0.1", &[]),
            },
        )
    }

    fn request(method: &str, uri: &str, origin: Option<&str>) -> Request<Body> {
        let mut b = Request::builder().method(method).uri(uri);
        if method == "POST" {
            b = b.header("Content-Type", "application/json");
        }
        if let Some(o) = origin {
            b = b.header("Origin", o);
        }
        let body = if method == "POST" { Body::from("{}") } else { Body::empty() };
        b.body(body).unwrap()
    }

    async fn body_text(resp: axum::response::Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn admin_routes() -> Vec<(&'static str, &'static str)> {
        ADMIN_GET
            .iter()
            .map(|p| ("GET", *p))
            .chain(ADMIN_POST.iter().map(|p| ("POST", *p)))
            .collect()
    }

    /// Admin disabled: every admin path is a 404 that names `--enable-admin`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_admin_disabled_returns_404_with_hint() {
        for (method, uri) in admin_routes() {
            let resp = router("off", false)
                .oneshot(request(method, uri, None))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{method} {uri}");
            let body = body_text(resp).await;
            assert!(body.contains("--enable-admin"), "{method} {uri}: body was {body:?}");
        }
    }

    /// Admin disabled: the public routes stay mounted.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_admin_disabled_keeps_public_routes() {
        let public: &[(&str, &str)] = &[
            ("POST", "/v1/stats/reset-session"),
            ("GET", "/v1/metrics"),
            ("GET", "/v1/stats"),
            ("GET", "/health"),
            ("GET", "/ready"),
            ("GET", "/version"),
            ("GET", "/v1/models"),
        ];
        for (method, uri) in public {
            let resp = router("off", false)
                .oneshot(request(method, uri, None))
                .await
                .unwrap();
            assert_ne!(resp.status(), StatusCode::NOT_FOUND, "{method} {uri} must stay mounted");
        }
    }

    /// Admin enabled: every admin path is mounted.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_admin_enabled_mounts_admin_routes() {
        for (method, uri) in admin_routes() {
            // `/shutdown` is mounted too, but calling it would fire the shutdown
            // notify; probe it with a foreign Origin so the guard refuses it first.
            let origin = if uri == "/shutdown" { Some("http://example.com") } else { None };
            let resp = router("off", true)
                .oneshot(request(method, uri, origin))
                .await
                .unwrap();
            assert_ne!(resp.status(), StatusCode::NOT_FOUND, "{method} {uri} must be mounted");
        }
    }

    /// Admin enabled: a request with an Origin header to `/shutdown` is refused and does not shut down.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_admin_shutdown_refuses_origin_and_does_not_shut_down() {
        let state = test_state();
        let shutdown = state.shutdown.clone();
        let app = build_router_with_options(
            state,
            &RouterOptions {
                cors_origin: "off".to_string(),
                enable_admin: true,
                host_check: HostCheck::for_bind("127.0.0.1", &[]),
            },
        );
        // Loopback origin is allowed by the request guard but not by the admin guard.
        let resp = app
            .oneshot(request("POST", "/shutdown", Some("http://localhost:5173")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let notified = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            shutdown.notified(),
        )
        .await;
        assert!(notified.is_err(), "shutdown must not be triggered by a request with an Origin");
    }

    /// Admin enabled under `--cors-origin *`: an admin GET with an Origin is 403 and carries no ACAO.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_admin_get_with_origin_under_star_is_forbidden() {
        for uri in ADMIN_GET {
            let resp = router("*", true)
                .oneshot(request("GET", uri, Some("http://example.com")))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{uri}");
            assert!(
                resp.headers().get("access-control-allow-origin").is_none(),
                "{uri} must not carry ACAO"
            );
        }
    }
}

#[cfg(not(all(feature = "sycl", feature = "http")))]
#[test]
fn admin_gate_test_requires_sycl_http() {
    // No-op placeholder so `cargo test` still sees a test file.
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
