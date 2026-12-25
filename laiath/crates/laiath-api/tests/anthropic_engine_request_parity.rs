// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Anthropic → `EngineRequest` field-carrying parity test (Plan v3 PR-2a /
//! Policy P7).
//!
//! This test asserts *field-carrying*, not field-honoring: the Anthropic
//! translator must hand the engine the data the spec says it should,
//! independent of whether the engine acts on it yet. The documented
//! mappings under test are:
//!
//! - `thinking.budget_tokens > 0` → `Thinking::Budget(Tokens(N))`
//! - `thinking.budget_tokens == 0` → `Thinking::On` (Anthropic spec:
//!   "0 means unlimited"; ADR-ANTH-5 / K-043 (no successor doc — issue #1192) — must not be reversed).
//! - `thinking == None` → `EngineRequest.thinking == None`
//! - `tool_choice = {type: "tool", name: X}` → `parallel_tool_calls`
//!   defaults to `Some(false)` (singular call) per
//!   `schema_anthropic.rs:359-368`.
//! - `tool_choice = {type: "any"}` → `parallel_tool_calls` defaults to
//!   `Some(true)`.
//! - `stop_sequences` is intentionally NOT carried into `EngineRequest`
//!   today (engine-honoring is Phase 2 / Policy P2). The translator
//!   surfaces them via `laiath_metrics.warnings[]`. We pin the current
//!   behaviour: `EngineRequest.stop` stays `None`.
//! - `presence_penalty` / `frequency_penalty` are dropped because
//!   Anthropic's API does not expose them.
//! - `seed`, `user`, `n` fields do not exist on `MessagesRequest` and
//!   therefore cannot leak through.
//!
//! Run with:
//!   cargo test -p laiath-api --features "sycl,http" \
//!     --test anthropic_engine_request_parity

#![cfg(all(feature = "sycl", feature = "http"))]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::engine_request::EngineRequest;
use laiath_api::protocol::openai::schema::{Thinking, ThinkingBudget, ToolChoice};
use laiath_api::protocol::anthropic::schema::{
    AnthropicMessage, MessageContent, MessagesRequest, ThinkingConfig,
};

/// Local shim mirroring the now-removed `translate_to_engine_request`
/// free function. The production translation is `From<MessagesRequest>
/// for EngineRequest` (peer to OpenAI's `From<ChatCompletionRequest>`),
/// which expects `req.model` to be the local physical id. Tests
/// continue to pass a model string directly for ergonomics.
fn translate_to_engine_request(mut req: MessagesRequest, model: String) -> EngineRequest {
    req.model = model;
    EngineRequest::from(req)
}

fn req_with(messages: Vec<AnthropicMessage>) -> MessagesRequest {
    MessagesRequest {
        model: "claude-test".into(),
        messages,
        max_tokens: 256,
        system: None,
        stream: None,
        temperature: None,
        top_p: None,
        top_k: None,
        thinking: None,
        stop_sequences: None,
        tools: None,
        tool_choice: None,
        metadata: None,
        prompt_offset_hint: None,
        priority: None,
    }
}

fn user_msg(text: &str) -> AnthropicMessage {
    AnthropicMessage {
        role: "user".into(),
        content: MessageContent::Text(text.into()),
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn thinking_budget_positive_maps_to_budget_tokens() {
    let mut req = req_with(vec![user_msg("hi")]);
    req.thinking = Some(ThinkingConfig {
        r#type: "enabled".into(),
        budget_tokens: Some(512),
        display: None,
    });
    let er = translate_to_engine_request(req, "m".into());
    assert_eq!(
        er.thinking,
        Some(Thinking::Budget(ThinkingBudget::Tokens(512)))
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn thinking_budget_zero_maps_to_thinking_on() {
    // Per Anthropic spec: budget_tokens=0 means "unlimited", which on
    // LAIATH is `Thinking::On` (no per-request budget override). This
    // mapping is normative — do NOT reverse to `Thinking::Off`.
    let mut req = req_with(vec![user_msg("hi")]);
    req.thinking = Some(ThinkingConfig {
        r#type: "enabled".into(),
        budget_tokens: Some(0),
        display: None,
    });
    let er = translate_to_engine_request(req, "m".into());
    assert_eq!(er.thinking, Some(Thinking::On));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn thinking_absent_carries_as_none() {
    let req = req_with(vec![user_msg("hi")]);
    let er = translate_to_engine_request(req, "m".into());
    assert_eq!(er.thinking, None);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn tool_choice_named_defaults_parallel_false() {
    let mut req = req_with(vec![user_msg("call x")]);
    req.tool_choice = Some(serde_json::json!({"type": "tool", "name": "get_weather"}));
    req.tools = Some(serde_json::json!([{
        "name": "get_weather",
        "description": "weather",
        "input_schema": {"type": "object", "properties": {}}
    }]));
    let er = translate_to_engine_request(req, "m".into());
    match er.tool_choice {
        Some(ToolChoice::Function { ref name }) => assert_eq!(name, "get_weather"),
        other => panic!("expected ToolChoice::Function, got {other:?}"),
    }
    // Anthropic `type=tool` without explicit disable_parallel_tool_use
    // must default to singular semantics.
    assert_eq!(er.parallel_tool_calls, Some(false));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn tool_choice_any_defaults_parallel_true() {
    let mut req = req_with(vec![user_msg("call something")]);
    req.tool_choice = Some(serde_json::json!({"type": "any"}));
    req.tools = Some(serde_json::json!([{
        "name": "f",
        "description": "f",
        "input_schema": {"type": "object", "properties": {}}
    }]));
    let er = translate_to_engine_request(req, "m".into());
    assert!(matches!(er.tool_choice, Some(ToolChoice::Required)));
    assert_eq!(er.parallel_tool_calls, Some(true));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn stop_sequences_carried_to_engine_request() {
    // This test previously asserted `er.stop == None` under the name
    // `stop_sequences_not_carried_today`, because Phase 1 deferred
    // engine-side stop_strings (Policy P2) and its own comment said "when
    // R4b lands, this test flips." R4b has landed: issue #1100 gap #4
    // (commit 4598225b1) made `stop_sequences[]` enforced API-side and
    // retired the `stop_sequences_ignored` warning (see
    // `collect_request_warnings` and `Outcome::matched_stop_sequence`).
    // So the assertion is flipped to pin the CURRENT contract: the
    // translator must carry every entry, in order, onto
    // `EngineRequest.stop`.
    let mut req = req_with(vec![user_msg("hi")]);
    req.stop_sequences = Some(vec!["END".into(), "STOP".into()]);
    let er = translate_to_engine_request(req, "m".into());
    assert_eq!(er.stop, Some(serde_json::json!(["END", "STOP"])));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn penalties_not_present_on_anthropic_surface() {
    // Anthropic's MessagesRequest has no presence/frequency penalty
    // fields. EngineRequest.{presence,frequency}_penalty must therefore
    // be None on every Anthropic-translated request.
    let req = req_with(vec![user_msg("hi")]);
    let er = translate_to_engine_request(req, "m".into());
    assert_eq!(er.presence_penalty, None);
    assert_eq!(er.frequency_penalty, None);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn basic_fields_carry() {
    let mut req = req_with(vec![user_msg("hello")]);
    req.max_tokens = 1024;
    req.temperature = Some(0.5);
    req.top_p = Some(0.9);
    req.top_k = Some(40);
    req.stream = Some(true);
    let er = translate_to_engine_request(req, "served-model".into());
    assert_eq!(er.model, "served-model");
    assert_eq!(er.max_tokens, Some(1024));
    assert_eq!(er.temperature, Some(0.5));
    assert_eq!(er.top_p, Some(0.9));
    assert_eq!(er.top_k, Some(40));
    assert!(er.stream);
    assert!(!er.messages.is_empty());
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
