// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Error envelope matching OpenAI's error shape.
//!
//! OpenAI returns errors as:
//! `{"error": {"message": "...", "type": "...", "code": "...", "param": null}}`
//! — we mirror that so `openai-python` renders it without surprises.
//!
//! The plain `ApiError` enum is always compiled so non-HTTP consumers (and
//! default-feature builds that can't pull the HTTP stack) can use it. The
//! `IntoResponse` implementation is gated behind the `sycl` feature because
//! only the axum-based handlers need it.
//!
//! # Two wire-format renderers — must stay in lock-step
//!
//! Each `ApiError` variant is rendered in two places:
//!
//! 1. **OpenAI envelope** — [`ApiError::envelope`] in this file, surfaced
//!    via the `IntoResponse` impl in `axum_impl` below
//!    (cfg: `sycl + http`). Every variant must map to a non-empty `code`
//!    and a 4xx/5xx status code.
//! 2. **Anthropic envelope** — `api_error_to_anthropic` in
//!    `protocol/anthropic/handler.rs` (cfg: `sycl + http`). The same
//!    set of variants must map to a non-empty `error_type` string and a
//!    4xx/5xx status code.
//!
//! Adding a new `ApiError` variant **requires** updating both renderers
//! (Policy P6).  The exhaustive parity test in
//! `crates/laiath-api/tests/error_parity.rs` enforces this at build time:
//! it `match`es over every variant under `cfg(all(sycl, http))`, so a
//! missing arm fails compilation.

use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ApiError {
    #[error("server is still loading the model")]
    NotReady,
    #[error("model `{0}` not found; server is serving `{1}`")]
    ModelNotFound(String, String),
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("engine worker is not running")]
    EngineDead,
    #[error("internal error: {0}")]
    Internal(String),
    /// Grammar compilation (Lark or JSON-schema) failed — returned as HTTP 422.
    #[error("grammar compile failed: {0}")]
    GrammarCompileFailed(String),
    /// Named function in `tool_choice` is not present in `tools[]` — HTTP 422.
    #[error("tool `{0}` not present in tools[]")]
    ToolNotFound(String),
    /// `tool_choice` and `response_format:json_schema` both active — HTTP 422.
    #[error("tool_choice and response_format:json_schema are mutually exclusive")]
    GrammarConflict,
    /// Engine could not allocate KV/GDN pool resources to run the request
    /// (pool exhausted under load). #494 follow-up — HTTP 503, retryable.
    /// Distinct from `NotReady` (model still loading): the server is up but
    /// momentarily at capacity. Clients should back off and retry.
    #[error("server at capacity: KV/GDN pool exhausted, retry shortly")]
    Overloaded,
    /// I11 K1: a prefill failure that is not a typed pool exhaustion, surfaced as the same
    /// retryable 503 with the engine's cause (`server_overloaded` / `overloaded`).
    #[error("server could not serve the request: {0}")]
    CapacityFailed(String),
    /// Request opted into a capability the served model lacks, HTTP 400
    /// (plan C-8). Raised by `protocol::capability_gate::require_capability`.
    #[error("capability_unsupported_for_model: model '{model}' capability '{cap}'")]
    CapabilityUnsupported { cap: &'static str, model: String },
}

#[derive(Debug, Serialize)]
pub struct ErrorEnvelope {
    pub error: ErrorBody,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub code: &'static str,
    pub param: Option<&'static str>,
}

impl ApiError {
    pub fn not_ready() -> Self {
        Self::NotReady
    }
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::BadRequest(msg.into())
    }
    pub fn engine_dead() -> Self {
        Self::EngineDead
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::Internal(msg.into())
    }
    pub fn overloaded() -> Self {
        Self::Overloaded
    }
    pub fn model_not_found(requested: &str) -> Self {
        Self::ModelNotFound(requested.to_string(), "unknown".to_string())
    }

    pub fn status_code(&self) -> u16 {
        match self {
            Self::NotReady => 503,
            Self::ModelNotFound(..) => 404,
            Self::BadRequest(_) | Self::CapabilityUnsupported { .. } => 400,
            Self::EngineDead => 500,
            Self::Internal(_) => 500,
            Self::GrammarCompileFailed(_) => 422,
            Self::ToolNotFound(_) => 422,
            Self::GrammarConflict => 422,
            Self::Overloaded | Self::CapacityFailed(_) => 503,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::NotReady => "server_not_ready",
            Self::ModelNotFound(..) => "model_not_found",
            Self::BadRequest(_) | Self::CapabilityUnsupported { .. } => "invalid_request_error",
            Self::EngineDead => "server_error",
            Self::Internal(_) => "server_error",
            Self::GrammarCompileFailed(_)
            | Self::ToolNotFound(_)
            | Self::GrammarConflict => "invalid_request_error",
            Self::Overloaded | Self::CapacityFailed(_) => "server_overloaded",
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::NotReady => "not_ready",
            Self::ModelNotFound(..) => "model_not_found",
            Self::BadRequest(_) => "invalid_value",
            Self::EngineDead => "engine_dead",
            Self::Internal(_) => "internal_error",
            Self::GrammarCompileFailed(_) => "grammar_compile_failed",
            Self::ToolNotFound(_) => "tool_not_found",
            Self::GrammarConflict => "grammar_conflict",
            Self::Overloaded | Self::CapacityFailed(_) => "overloaded",
            Self::CapabilityUnsupported { .. } => "capability_unsupported_for_model",
        }
    }

    pub fn envelope(&self) -> ErrorEnvelope {
        ErrorEnvelope {
            error: ErrorBody {
                message: self.to_string(),
                kind: self.kind(),
                code: self.code(),
                param: None,
            },
        }
    }
}

#[cfg(all(feature = "sycl", feature = "http"))]
mod axum_impl {
    use super::{ApiError, ErrorEnvelope};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use axum::Json;

    impl IntoResponse for ApiError {
        fn into_response(self) -> Response {
            let status = StatusCode::from_u16(self.status_code())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let env: ErrorEnvelope = self.envelope();
            (status, Json(env)).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn error_envelope_json_shape() {
        let e = ApiError::ModelNotFound("foo".into(), "bar".into());
        let env = e.envelope();
        let json = serde_json::to_string(&env).unwrap();
        assert!(json.contains("\"error\":"));
        assert!(json.contains("\"message\":"));
        assert!(json.contains("\"type\":\"model_not_found\""));
        assert!(json.contains("\"code\":\"model_not_found\""));
        assert!(json.contains("\"param\":null"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn status_codes() {
        assert_eq!(ApiError::NotReady.status_code(), 503);
        assert_eq!(
            ApiError::ModelNotFound("a".into(), "b".into()).status_code(),
            404
        );
        assert_eq!(ApiError::BadRequest("x".into()).status_code(), 400);
        assert_eq!(ApiError::EngineDead.status_code(), 500);
        assert_eq!(ApiError::Internal("boom".into()).status_code(), 500);
        assert_eq!(
            ApiError::GrammarCompileFailed("oops".into()).status_code(),
            422
        );
        assert_eq!(ApiError::ToolNotFound("f".into()).status_code(), 422);
        assert_eq!(ApiError::GrammarConflict.status_code(), 422);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn grammar_error_codes_and_kinds() {
        let e = ApiError::GrammarCompileFailed("lark bad".into());
        assert_eq!(e.code(), "grammar_compile_failed");
        assert_eq!(e.kind(), "invalid_request_error");
        assert_eq!(e.status_code(), 422);

        let e = ApiError::ToolNotFound("getx".into());
        assert_eq!(e.code(), "tool_not_found");
        assert_eq!(e.kind(), "invalid_request_error");

        let e = ApiError::GrammarConflict;
        assert_eq!(e.code(), "grammar_conflict");
        assert_eq!(e.kind(), "invalid_request_error");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn capacity_failed_is_503_overloaded_with_cause() {
        let e = ApiError::CapacityFailed("x".into());
        assert_eq!(e.status_code(), 503);
        assert_eq!(e.kind(), "server_overloaded");
        assert_eq!(e.code(), "overloaded");
        assert!(e.to_string().contains('x'), "{e}");
        assert_eq!(
            ApiError::overloaded().to_string(),
            "server at capacity: KV/GDN pool exhausted, retry shortly"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24e_model_not_found_ctor_fields() {
        let e = ApiError::model_not_found("foo");
        assert_eq!(e.status_code(), 404);
        match e {
            ApiError::ModelNotFound(req, avail) => {
                assert_eq!(req, "foo");
                assert_eq!(avail, "unknown");
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }
}
