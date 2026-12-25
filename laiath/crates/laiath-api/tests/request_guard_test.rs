// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: request-guard rules are server-configuration level
// (no workload coupling). `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.
#![cfg(feature = "http")]

//! Host / Origin guard rules, middleware behaviour and the exposure warning.
//! CPU only: the module does not use `AppState`.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::middleware::{from_fn, from_fn_with_state};
use axum::routing::{get, post};
use axum::Router;
use tower::ServiceExt;

use laiath_api::request_guard::{
    admin_origin_guard, is_loopback_host, network_exposure_warning, origin_allowed, request_guard,
    GuardConfig, HostCheck, OriginPolicy,
};

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn loopback_host_matrix() {
    let cases: &[(&str, bool)] = &[
        ("localhost", true),
        ("LocalHost", true),
        ("127.0.0.1", true),
        ("127.1.2.3", true),
        ("::1", true),
        ("[::1]", true),
        ("0.0.0.0", false),
        ("::", false),
        ("192.168.1.5", false),
        ("evil.example", false),
        ("localhost.evil.example", false),
        ("", false),
    ];
    for (h, want) in cases {
        assert_eq!(is_loopback_host(h), *want, "host {h:?}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn for_bind_matrix() {
    let loop_list = |extra: &[&str]| {
        let mut v: Vec<String> = vec!["localhost".into(), "127.0.0.1".into(), "::1".into()];
        v.extend(extra.iter().map(|s| s.to_string()));
        HostCheck::AllowList(v)
    };
    for b in ["127.0.0.1", "::1", "localhost"] {
        assert_eq!(HostCheck::for_bind(b, &[]), loop_list(&[]), "bind {b}");
    }
    assert_eq!(HostCheck::for_bind("192.168.1.5", &[]), loop_list(&["192.168.1.5"]));
    assert_eq!(HostCheck::for_bind("0.0.0.0", &[]), HostCheck::Off);
    assert_eq!(HostCheck::for_bind("::", &[]), HostCheck::Off);
    assert_eq!(
        HostCheck::for_bind("0.0.0.0", &["proxy.example".to_string()]),
        loop_list(&["proxy.example"])
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn allows_matrix() {
    let hc = HostCheck::for_bind("192.168.1.5", &[]);
    let cases: &[(&str, bool)] = &[
        ("localhost:8080", true),
        ("127.0.0.1:8080", true),
        ("[::1]:8080", true),
        ("LOCALHOST", true),
        ("evil.example", false),
        ("evil.example:8080", false),
        ("192.168.1.5:8080", true),
        ("192.168.1.6:8080", false),
    ];
    for (h, want) in cases {
        assert_eq!(hc.allows(h), *want, "host header {h:?}");
    }
    assert!(HostCheck::Off.allows("evil.example"));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn origin_allowed_matrix() {
    let specific = OriginPolicy::Specific("https://App.Example:8443".to_string());
    let pols = [
        ("off", OriginPolicy::from_cors("off")),
        ("any", OriginPolicy::from_cors("*")),
        ("specific", specific.clone()),
    ];
    assert_eq!(OriginPolicy::from_cors("https://App.Example:8443"), specific);
    // (origin, [off read, off write, any read, any write, specific read, specific write])
    let cases: &[(&str, [bool; 6])] = &[
        ("http://127.0.0.1:8090", [true; 6]),
        ("http://localhost", [true; 6]),
        ("https://[::1]:3000", [true; 6]),
        ("http://example.com", [false, false, true, false, false, false]),
        ("null", [false; 6]),
        ("https://app.example:8443", [false, false, true, false, true, true]),
        ("https://app.example", [false, false, true, false, false, false]),
        ("http://app.example:8443", [false, false, true, false, false, false]),
    ];
    for (o, want) in cases {
        for (i, (name, pol)) in pols.iter().enumerate() {
            for (j, read) in [true, false].into_iter().enumerate() {
                assert_eq!(
                    origin_allowed(pol, o, read),
                    want[i * 2 + j],
                    "origin {o:?} policy {name} read={read}"
                );
            }
        }
    }
}

fn guarded(host_check: HostCheck, origin_policy: OriginPolicy) -> Router {
    let cfg = Arc::new(GuardConfig { host_check, origin_policy });
    Router::new()
        .route("/r", get(|| async { "ok" }))
        .route("/w", post(|| async { "ok" }))
        .layer(from_fn_with_state(cfg, request_guard))
}

async fn status(app: &Router, method: &str, uri: &str, headers: &[(&str, &str)]) -> StatusCode {
    let mut b = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    app.clone().oneshot(b.body(Body::empty()).unwrap()).await.unwrap().status()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn middleware_matrix() {
    let app = guarded(HostCheck::for_bind("127.0.0.1", &[]), OriginPolicy::from_cors("*"));
    assert_eq!(status(&app, "GET", "/r", &[]).await, StatusCode::OK);
    assert_eq!(status(&app, "POST", "/w", &[]).await, StatusCode::OK);
    assert_eq!(status(&app, "GET", "/r", &[("host", "localhost:8080")]).await, StatusCode::OK);
    assert_eq!(status(&app, "GET", "/r", &[("host", "evil.example")]).await, StatusCode::FORBIDDEN);
    assert_eq!(
        status(&app, "POST", "/w", &[("origin", "http://example.com")]).await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        status(&app, "GET", "/r", &[("origin", "http://example.com")]).await,
        StatusCode::OK
    );
    assert_eq!(
        status(&app, "POST", "/w", &[("origin", "http://127.0.0.1:8090")]).await,
        StatusCode::OK
    );
    // Rejection body names the header value.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/r")
                .header("host", "evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
    assert_eq!(&body[..], b"forbidden: Host evil.example not allowed\n");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn h2_authority_is_host_checked() {
    // HTTP/2 requests carry no Host header; the URI authority (`:authority`) is checked instead.
    let app = guarded(HostCheck::for_bind("127.0.0.1", &[]), OriginPolicy::from_cors("*"));
    assert_eq!(
        status(&app, "GET", "http://evil.example:8080/r", &[]).await,
        StatusCode::FORBIDDEN
    );
    assert_eq!(status(&app, "GET", "http://localhost:8080/r", &[]).await, StatusCode::OK);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn admin_origin_guard_matrix() {
    let app = Router::new()
        .route("/a", post(|| async { "ok" }))
        .layer(from_fn(admin_origin_guard));
    assert_eq!(status(&app, "POST", "/a", &[]).await, StatusCode::OK);
    for o in ["http://example.com", "http://127.0.0.1:8090", "null"] {
        assert_eq!(status(&app, "POST", "/a", &[("origin", o)]).await, StatusCode::FORBIDDEN, "{o}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn exposure_warning() {
    assert_eq!(network_exposure_warning("127.0.0.1", 8080, true), None);
    assert_eq!(network_exposure_warning("localhost", 8080, false), None);
    assert_eq!(network_exposure_warning("::1", 8080, true), None);
    let w = network_exposure_warning("0.0.0.0", 8080, false).expect("warning");
    assert!(w.contains("0.0.0.0:8080"), "{w}");
    assert!(w.contains("no authentication"), "{w}");
    assert!(!w.contains("admin routes"), "{w}");
    let w = network_exposure_warning("0.0.0.0", 8080, true).expect("warning");
    assert!(w.contains("The admin routes (--enable-admin: /shutdown, /v1/admin/*) are reachable too."), "{w}");
}
