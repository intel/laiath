// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Exhaustive parity test for `ApiError` renderers (Policy P6).
//!
//! Every variant of `crate::error::ApiError` is rendered into TWO wire
//! formats:
//!
//! 1. OpenAI envelope — `ApiError::envelope()` + `IntoResponse`
//!    (in `src/error.rs`, cfg `sycl + http`).
//! 2. Anthropic envelope — `api_error_to_anthropic` (in
//!    `src/handlers/anthropic.rs`, cfg `sycl + http + anthropic`).
//!
//! The two renderers MUST stay in lock-step. This test exercises an
//! *exhaustive* `match` over every variant: if a new variant is added
//! without updating either renderer, the match becomes non-exhaustive and
//! the build fails. Each arm asserts:
//!
//!   * non-empty `code` / `error_type` string
//!   * 4xx or 5xx status code
//!
//! Run with:
//!   cargo test -p laiath-api --features "sycl,http" --test error_parity

#![cfg(all(feature = "sycl", feature = "http"))]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::error::ApiError;

/// Constructs one instance of every `ApiError` variant. Adding a new
/// variant without updating this helper causes a compile-time failure
/// (the trailing `_` arm intentionally rejected).
fn all_variants() -> Vec<ApiError> {
    let mut out: Vec<ApiError> = Vec::new();
    // Walk every variant via an exhaustive match wrapped in a closure that
    // forces compile-time exhaustiveness.
    let _force_exhaustive = |e: &ApiError| match e {
        ApiError::NotReady => (),
        ApiError::ModelNotFound(_, _) => (),
        ApiError::BadRequest(_) => (),
        ApiError::EngineDead => (),
        ApiError::Internal(_) => (),
        ApiError::GrammarCompileFailed(_) => (),
        ApiError::ToolNotFound(_) => (),
        ApiError::GrammarConflict => (),
        ApiError::Overloaded => (),
        ApiError::CapabilityUnsupported { .. } => (),
    };
    out.push(ApiError::NotReady);
    out.push(ApiError::ModelNotFound(
        "requested-model".into(),
        "served-model".into(),
    ));
    out.push(ApiError::BadRequest("bad input".into()));
    out.push(ApiError::EngineDead);
    out.push(ApiError::Internal("boom".into()));
    out.push(ApiError::GrammarCompileFailed("lark bad".into()));
    out.push(ApiError::ToolNotFound("missing".into()));
    out.push(ApiError::GrammarConflict);
    out.push(ApiError::Overloaded);
    out.push(ApiError::CapabilityUnsupported {
        cap: "logprobs",
        model: "served-model".into(),
    });
    out
}

/// OpenAI parity: every variant maps to a non-empty `code`/`kind` and a
/// 4xx/5xx status code.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn openai_envelope_covers_every_variant() {
    for e in all_variants() {
        let env = e.envelope();
        let status = e.status_code();
        let code = env.error.code;
        let kind = env.error.kind;
        assert!(
            (400..600).contains(&status),
            "status code {status} for {e:?} must be 4xx/5xx"
        );
        assert!(!code.is_empty(), "code must be non-empty for {e:?}");
        assert!(!kind.is_empty(), "kind must be non-empty for {e:?}");
    }
}

/// Anthropic parity: every variant maps to a non-empty `error_type` and a
/// 4xx/5xx status code.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn anthropic_envelope_covers_every_variant() {
    use laiath_api::protocol::anthropic::handler::api_error_to_anthropic;
    for e in all_variants() {
        let (status, error_type, message) = api_error_to_anthropic(&e);
        let s: u16 = status.as_u16();
        assert!(
            (400..600).contains(&s),
            "Anthropic status {s} for {e:?} must be 4xx/5xx"
        );
        assert!(
            !error_type.is_empty(),
            "Anthropic error_type must be non-empty for {e:?}"
        );
        assert!(
            !message.is_empty(),
            "Anthropic message must be non-empty for {e:?}"
        );
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
