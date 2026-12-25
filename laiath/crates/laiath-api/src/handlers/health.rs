// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `GET /health` (always 200) and `GET /ready` (gated on engine ready).

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::state::AppState;

pub async fn health() -> &'static str {
    "ok"
}

pub async fn ready(State(state): State<AppState>) -> Response {
    if state.is_ready() {
        let body = serde_json::json!({
            "ready": true,
            "model": state.engine().map(|e| e.model_card.id.clone()),
        });
        (StatusCode::OK, Json(body)).into_response()
    } else {
        let body = serde_json::json!({
            "ready": false,
            "stage": "loading_weights",
        });
        (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
    }
}

/// `POST /shutdown` triggers the same graceful-shutdown path that
/// Ctrl-C / SIGTERM take: axum stops accepting new connections, in-flight
/// requests drain, then `serve()` returns and the process exits cleanly
/// (metrics flushed, engine handles dropped, KV caches closed). Required
/// on Windows where Bash background tasks have no TTY signal channel —
/// the per-WL teardown step in the release-notes pipeline depends on it.
pub async fn shutdown(State(state): State<AppState>) -> &'static str {
    state.shutdown.notify_one();
    "shutting_down"
}
