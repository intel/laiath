// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! `POST /v1/admin/decisions/preflight` through the real router (V04, DA-3, DA-4).
//! Run with `--features "sycl,http"`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use laiath_api::decisions::config::test_support::{config_json, gguf_fixture_bytes, ready_gate};
use laiath_api::decisions::config::CHECK_NAMES;
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

const URI: &str = "/v1/admin/decisions/preflight";

fn state(roots: Vec<PathBuf>) -> AppState {
    let engine: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
    AppState {
        engine,
        ready: Arc::new(AtomicBool::new(true)),
        default_max_tokens: 256,
        default_system: Arc::new("You are a helpful assistant.".to_string()),
        model_aliases: Arc::new(HashMap::new()),
        virtual_profiles: Arc::new(HashMap::new()),
        metrics: Arc::new(laiath_api::metrics::ServerMetrics::new(None)),
        engine_root: None,
        shutdown: Arc::new(tokio::sync::Notify::new()),
        max_ctx: 4096,
        request_log: None,
        response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
        decisions: Arc::new(ready_gate()),
        model_roots: Arc::from(roots),
    }
}

/// A canonical tempdir root holding `model.gguf` (+ sibling `decision_config.json`).
fn root_with(causal: Option<bool>) -> (tempfile::TempDir, PathBuf) {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().canonicalize().unwrap();
    std::fs::write(root.join("model.gguf"), gguf_fixture_bytes("qwen35", causal)).unwrap();
    std::fs::write(root.join("decision_config.json"), config_json()).unwrap();
    (d, root)
}

async fn post(roots: Vec<PathBuf>, ctype: &str, body: Vec<u8>) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(URI)
        .header("content-type", ctype)
        .body(Body::from(body))
        .unwrap();
    let resp = build_router(state(roots)).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

async fn post_json(roots: Vec<PathBuf>, v: Value) -> (StatusCode, Value) {
    post(roots, "application/json", v.to_string().into_bytes()).await
}

fn gguf_of(root: &Path) -> String {
    root.join("model.gguf").to_str().unwrap().to_string()
}

fn assert_envelope(v: &Value, code: Option<&str>) {
    let e = v["error"].as_object().unwrap_or_else(|| panic!("no error envelope: {v}"));
    for k in ["message", "type", "param", "code"] {
        assert!(e.contains_key(k), "envelope missing {k}: {v}");
    }
    if let Some(c) = code {
        assert_eq!(e["code"], c, "{v}");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn preflight_http_200_shape() {
    let (_d, root) = root_with(Some(false));
    let (st, v) = post_json(vec![root.clone()], json!({"gguf_path": gguf_of(&root)})).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["checks", "mode", "model_id", "reason", "supported"]);
    assert_eq!(v["supported"], true, "{v}");
    assert_eq!(v["reason"], "ok");
    let names: Vec<&str> =
        v["checks"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
    assert_eq!(names, CHECK_NAMES);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn preflight_http_400_table() {
    let (_d, root) = root_with(Some(false));
    let roots = vec![root.clone()];
    let g = gguf_of(&root);

    let json_ct = "application/json";
    let cases: Vec<(&str, &str, Vec<u8>)> = vec![
        ("non-json", "body", b"not json".to_vec()),
        ("array", "body", b"[]".to_vec()),
        ("gguf_path not string", "gguf_path", json!({"gguf_path": 5}).to_string().into_bytes()),
        ("missing gguf_path", "gguf_path", json!({}).to_string().into_bytes()),
        ("relative gguf_path", "gguf_path", json!({"gguf_path": "model.gguf"}).to_string().into_bytes()),
        (
            "relative decision_config_path",
            "decision_config_path",
            json!({"gguf_path": g, "decision_config_path": "decision_config.json"})
                .to_string()
                .into_bytes(),
        ),
    ];
    for (name, param, body) in cases {
        let (st, v) = post(roots.clone(), json_ct, body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{name}: {v}");
        assert_envelope(&v, None);
        assert_eq!(v["error"]["param"], param, "{name}: {v}");
    }

    // Content-Type independence: a valid body under text/plain is still served.
    let body = json!({"gguf_path": g}).to_string().into_bytes();
    let (st, v) = post(roots.clone(), "text/plain", body).await;
    assert_eq!(st, StatusCode::OK, "text/plain: {v}");
    assert_eq!(v["supported"], true);

    // Body cap: 64 MiB + 1 byte -> 413.
    let big = vec![b' '; (64 << 20) + 1];
    let (st, _) = post(roots, json_ct, big).await;
    assert_eq!(st, StatusCode::PAYLOAD_TOO_LARGE);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn preflight_http_403_outside() {
    let (_d, root) = root_with(Some(false));
    let (_other, other_root) = root_with(Some(false));
    let (st, v) =
        post_json(vec![root], json!({"gguf_path": gguf_of(&other_root)})).await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{v}");
    assert_envelope(&v, Some("path_outside_model_root"));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn preflight_no_roots_403() {
    let (_d, root) = root_with(Some(false));
    let (st, v) = post_json(vec![], json!({"gguf_path": gguf_of(&root)})).await;
    assert_eq!(st, StatusCode::FORBIDDEN, "{v}");
    assert_envelope(&v, Some("model_root_not_configured"));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn preflight_unsupported_is_200() {
    let (_d, root) = root_with(Some(false));
    std::fs::remove_file(root.join("decision_config.json")).unwrap();
    let (st, v) = post_json(vec![root.clone()], json!({"gguf_path": gguf_of(&root)})).await;
    assert_eq!(st, StatusCode::OK, "{v}");
    assert_eq!(v["supported"], false);
    assert!(v.get("mode").is_none(), "{v}");
    let failing = v["checks"].as_array().unwrap().iter().find(|c| c["ok"] == false).unwrap();
    assert_eq!(failing["name"], "decision_config_valid");
    assert_eq!(v["reason"], failing["detail"]);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn preflight_reports_the_mode() {
    for (causal, mode) in [(Some(false), "instant"), (Some(true), "autothink"), (None, "autothink")] {
        let (_d, root) = root_with(causal);
        let (st, v) = post_json(vec![root.clone()], json!({"gguf_path": gguf_of(&root)})).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["supported"], true, "{v}");
        assert_eq!(v["mode"], mode, "{v}");
    }
}

mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
