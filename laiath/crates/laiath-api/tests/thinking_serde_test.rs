// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level
// (serde round-trip / enum validation) and have no workload coupling —
// `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! Phase-5 serde round-trip + validation tests for the `Thinking` enum.
//!
//! Exit criteria covered: N-P5.1, N-P5.2, R-P5.7
//!
//! Validates that `ChatCompletionRequest::thinking` correctly deserializes
//! all four wire shapes (bool, string level, integer budget, null/absent)
//! and rejects invalid inputs at the deserializer level.

use laiath_api::protocol::openai::schema::{ChatCompletionRequest, Thinking, ThinkingBudget};

fn parse_req(json: &str) -> Result<ChatCompletionRequest, serde_json::Error> {
    serde_json::from_str(json)
}

fn base_req(thinking_field: &str) -> String {
    if thinking_field.is_empty() {
        r#"{"model":"q","messages":[{"role":"user","content":"hi"}]}"#.to_string()
    } else {
        format!(
            r#"{{"model":"q","messages":[{{"role":"user","content":"hi"}}],{thinking_field}}}"#
        )
    }
}

/// R-P5.7: `{"thinking": true}` -> Some(Thinking::On)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_true() {
    let req = parse_req(&base_req(r#""thinking":true"#)).unwrap();
    assert_eq!(req.thinking, Some(Thinking::On));
}

/// R-P5.7: `{"thinking": false}` -> Some(Thinking::Off)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_false() {
    let req = parse_req(&base_req(r#""thinking":false"#)).unwrap();
    assert_eq!(req.thinking, Some(Thinking::Off));
}

/// R-P5.7: `{"thinking": null}` -> None
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_null() {
    let req = parse_req(&base_req(r#""thinking":null"#)).unwrap();
    assert!(req.thinking.is_none());
}

/// R-P5.7: absent `thinking` field -> None
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_absent() {
    let req = parse_req(&base_req("")).unwrap();
    assert!(req.thinking.is_none());
}

/// `{"thinking": "high"}` -> Some(Budget(High))
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_high() {
    let req = parse_req(&base_req(r#""thinking":"high""#)).unwrap();
    assert_eq!(req.thinking, Some(Thinking::Budget(ThinkingBudget::High)));
}

/// `{"thinking": "medium"}` -> Some(Budget(Medium))
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_medium() {
    let req = parse_req(&base_req(r#""thinking":"medium""#)).unwrap();
    assert_eq!(req.thinking, Some(Thinking::Budget(ThinkingBudget::Medium)));
}

/// `{"thinking": "low"}` -> Some(Budget(Low))
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_low() {
    let req = parse_req(&base_req(r#""thinking":"low""#)).unwrap();
    assert_eq!(req.thinking, Some(Thinking::Budget(ThinkingBudget::Low)));
}

/// `{"thinking": 100}` -> Some(Budget(Tokens(100)))
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_tokens_100() {
    let req = parse_req(&base_req(r#""thinking":100"#)).unwrap();
    assert_eq!(
        req.thinking,
        Some(Thinking::Budget(ThinkingBudget::Tokens(100)))
    );
}

/// N-P5.1: `{"thinking": 0}` -> deserialization error
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_tokens_zero_rejected() {
    let result = parse_req(&base_req(r#""thinking":0"#));
    assert!(result.is_err(), "thinking=0 must be rejected");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("zero tokens"),
        "error should mention zero tokens, got: {err}"
    );
}

/// N-P5.2: `{"thinking": 999999}` -> deserialization error (above max)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_tokens_above_max_rejected() {
    let result = parse_req(&base_req(r#""thinking":999999"#));
    assert!(result.is_err(), "thinking above max must be rejected");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("exceeds maximum"),
        "error should mention exceeds maximum, got: {err}"
    );
}

/// `{"thinking": -1}` -> deserialization error (negative)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_negative_rejected() {
    let result = parse_req(&base_req(r#""thinking":-1"#));
    assert!(result.is_err(), "thinking=-1 must be rejected");
}

/// `{"thinking": "foo"}` -> deserialization error (invalid string)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn serde_thinking_invalid_string_rejected() {
    let result = parse_req(&base_req(r#""thinking":"foo""#));
    assert!(result.is_err(), "thinking=\"foo\" must be rejected");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("invalid thinking value"),
        "error should mention invalid thinking value, got: {err}"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
